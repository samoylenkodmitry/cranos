//! Headless isolated Ring-3 worker process runner (Track F Stage 1, extends #2).
//!
//! Shares `process::Space` private PML4 page tables and LAPIC preemption with GUI processes,
//! adding `INT 0x81` host syscalls, dynamic anonymous `mmap`/`munmap`, `FS_BASE` TLS,
//! scoped workspace file I/O, bounded recursive child spawning, and leak-free drop cancellation.

use alloc::{boxed::Box, string::String, vec, vec::Vec};
use core::arch::asm;

use cranos_runtime::cranos_abi::{UI_IPC_HEADER_LEN, UI_IPC_MAX_FRAME};
use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::kernel_aux_hotpath::{
    WorkerCompletedView, WorkerStatsView, encode_environ_into, format_cwd_stack,
    write_worker_completed_status_json_into, write_worker_error_status_json_into,
    write_worker_stats_json_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    WorkerRequestSpans, WorkerSourceSpec, scan_worker_start_json,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::fill_worker_input_pattern;
use cranos_runtime::process::BASE;
use cranos_runtime::service_ipc::{
    AuthorizedTlsHttp, SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_storage_text_parts_into, write_worker_cancelled_json_into,
    write_worker_cancelled_status_json_into, write_worker_mem_limit_err_into,
    write_worker_read_elf_err_into, write_worker_running_json_into, write_worker_seed_err_into,
    write_worker_seed_inline_err_into, write_worker_started_json_into,
    write_worker_unknown_id_json_into,
};
use cranos_runtime::worker::{
    COMPACT_SERVICE_STACK_LEN, DEFAULT_MEMORY_LIMIT, EACCES, EAGAIN, EBADF, EFAULT, EINVAL, ELOOP,
    ENAMETOOLONG, ENOENT, ENOMEM, ENOSPC, ENOSYS, FD_STDERR, FD_STDIN, FD_STDOUT, FdTable,
    MAX_SPAWN_DEPTH, MAX_STDIO_BYTES, O_APPEND, O_CREAT, O_EXCL, O_RDONLY, O_TRUNC,
    SPAWN_REPLY_HEADER, SYS_ARGC, SYS_ARGV, SYS_CHDIR, SYS_CLOCK_NANOS, SYS_CLOSE, SYS_DRV_OP,
    SYS_ENVIRON, SYS_EXIT, SYS_FSTAT, SYS_GETCWD, SYS_GETENV, SYS_LIST, SYS_METADATA, SYS_MKDIR,
    SYS_MMAP, SYS_MUNMAP, SYS_OPEN, SYS_RANDOM, SYS_READ, SYS_READDIR, SYS_REMOVE, SYS_RENAME,
    SYS_RMDIR, SYS_SEEK, SYS_SERVICE_IPC, SYS_SET_TLS, SYS_SPAWN_WAIT, SYS_STAT, SYS_UI_IPC,
    SYS_WRITE, WORKER_ABI_VERSION, WORKER_IMAGE_LIMIT, WORKER_MMAP_BASE, WORKER_MMAP_END,
    WORKER_PAGE, WORKER_STACK_LEN, WORKER_STACK_MAX_LEN, WORKER_STACK_TOP, Workspace,
    append_bounded_stdio, compact_service_image_min_bytes, decode_spawn_request_ref,
    encode_spawn_reply, is_valid_rel_path, is_valid_tls_base, resolve_scoped_path_into,
    worker_image, worker_image_min_bytes_with_stack,
};

use crate::idt::{self, SliceStop};
use crate::process::{self, NX, PAGE, Space, WRITE};
use crate::{cpu, sandbox, smp};

const EXIT_TRAMPOLINE_VA: u64 = BASE + PAGE as u64;
const MAX_IO_CHUNK: usize = 1024 * 1024;
const IO_SCRATCH_RETAIN_CAP: usize = 64 * 1024;
const STACK_READ_BUF_LEN: usize = 4096;
const STACK_RANDOM_BUF_LEN: usize = 256;
const MAX_SPAWN_REQ_BYTES: usize = 64 * 1024;
const DEFAULT_TIME_BUDGET_NS: u64 = 15_000_000_000;
const WORKER_SLICE_MS: u64 = 5;
const MAX_SYSCALLS_PER_SLICE: usize = 256;
const MACRO_CHILD_MEMORY_LIMIT: usize = 128 << 20;
const MACRO_CHILD_TIME_BUDGET_NS: u64 = 60_000_000_000;

pub(crate) fn write_sized_reply(space: &mut Space, data: &[u8], out_ptr: u64, out_cap: u64) -> i64 {
    if out_ptr == 0 && out_cap == 0 {
        return data.len() as i64;
    }
    let Ok(cap) = usize::try_from(out_cap) else {
        return EINVAL;
    };
    if cap < data.len() {
        return ENOSPC;
    }
    if !space.write_user(out_ptr, data) {
        return EFAULT;
    }
    data.len() as i64
}

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub stdin: Vec<u8>,
    pub memory_limit: usize,
    pub stack_len: usize,
    pub time_budget_ns: u64,
    pub depth: u8,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: DEFAULT_MEMORY_LIMIT,
            stack_len: WORKER_STACK_LEN,
            time_budget_ns: DEFAULT_TIME_BUDGET_NS,
            depth: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkerOutcome {
    pub exit_code: i32,
    pub fault_vector: Option<u64>,
    pub fault_rip: u64,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub cpu_ns: u64,
    pub slices: u64,
    pub syscalls: u64,
    pub peak_bytes: usize,
}

struct PendingChild {
    process: Box<HeadlessProcess>,
    out_ptr: u64,
    out_cap: usize,
}

#[derive(Clone, Copy, Debug)]
enum ExecutionBudget {
    BoundedNs(u64),
    PersistentService,
}

impl ExecutionBudget {
    fn exhausted(self, cpu_ns: u64) -> bool {
        match self {
            Self::BoundedNs(limit) => cpu_ns >= limit,
            Self::PersistentService => false,
        }
    }
}

/// Outcome of one bounded cooperative CPU slice of a persistent Ring-3 driver service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceStepOutcome {
    Running,
    IdleYielded,
    Exited {
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
    },
}

pub struct HeadlessProcess {
    space: Space,
    context: idt::UserContext,
    fds: FdTable,
    cwd: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    stdin: Vec<u8>,
    stdin_cursor: usize,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    io_scratch: Vec<u8>,
    path_scratch: String,
    rename_scratch: String,
    next_mmap_va: u64,
    memory_limit: usize,
    budget: ExecutionBudget,
    depth: u8,
    cpu_ns: u64,
    slices: u64,
    syscalls: u64,
    peak_bytes: usize,
    child: Option<PendingChild>,
    driver_grants: Option<GrantTable>,
    pci_binding: Option<crate::driver_host::PciDriverBinding>,
    service_ipc: Option<ServiceChannel>,
    service_proc_id: u64,
    pending_tls: Option<(AuthorizedTlsHttp, u64, usize)>,
    yield_slice: bool,
    readonly: bool,
}

impl Drop for HeadlessProcess {
    fn drop(&mut self) {
        if let Some(grants) = self.driver_grants.as_mut() {
            grants.revoke_all();
        }
        let _ = crate::services::revoke_process_ipc(self.service_proc_id);
        let _ = crate::ring3_ui_host::revoke_process_ui_sessions(self.service_proc_id);
        if let Some(mut pci) = self.pci_binding.take() {
            // Drop without `finish_driver` occurs on async cancellation or early unwind.
            let _ = pci.teardown(true);
        }
    }
}

/// Aggregated outcome of an isolated Ring-3 driver execution, including final grant-table telemetry,
/// hardware IOMMU/PCI teardown status, and driver-owned page teardown verification sampled after
/// mandatory grant revocation.
#[derive(Clone, Debug)]
pub struct DriverRunOutcome {
    pub worker: WorkerOutcome,
    pub granted_ops: u64,
    pub unauthorized_attempts: u64,
    pub total_revoked: u64,
    pub active_grants_after: usize,
    pub leaked_bytes: usize,
    pub pci_teardown: crate::driver_host::PciTeardownTelemetry,
}

impl HeadlessProcess {
    pub fn load(elf: &[u8], cfg: WorkerConfig) -> Result<Self, String> {
        Self::load_inner(elf, cfg, WORKER_STACK_LEN, process::PagePool::User)
    }

    fn load_inner(
        elf: &[u8],
        cfg: WorkerConfig,
        min_stack_len: usize,
        pool: process::PagePool,
    ) -> Result<Self, String> {
        if !smp::lapic_timer_ready() || !sandbox::process_ready() {
            return Err("worker requires NX and the preemption timer".into());
        }
        if cfg.depth >= MAX_SPAWN_DEPTH {
            return Err("worker spawn depth limit exceeded".into());
        }
        let image = worker_image(elf)?;
        let stack_len = cfg.stack_len;
        if !(min_stack_len..=WORKER_STACK_MAX_LEN).contains(&stack_len)
            || !stack_len.is_multiple_of(WORKER_PAGE)
        {
            return Err(String::from("worker stack size out of range or unaligned"));
        }
        let stack_base = WORKER_STACK_TOP - stack_len as u64;
        let required = if min_stack_len < WORKER_STACK_LEN {
            compact_service_image_min_bytes(&image, stack_len)
        } else {
            worker_image_min_bytes_with_stack(&image, stack_len)
        }
        .ok_or_else(|| String::from("worker initial image size overflow"))?;
        if required > cfg.memory_limit {
            let mut msg = String::new();
            write_worker_mem_limit_err_into(required, cfg.memory_limit, &mut msg);
            return Err(msg);
        }
        let mut space = match pool {
            process::PagePool::User => Space::new()?,
            process::PagePool::CoreService => Space::new_core_service()?,
        };
        let exit = space.map(EXIT_TRAMPOLINE_VA, PAGE, 0)?;
        space.region_bytes_mut(exit)[..4].copy_from_slice(&[0xcd, 0x80, 0x0f, 0x0b]);
        for s in &image.segments {
            let protection = if s.executable {
                0
            } else if s.writable {
                WRITE | NX
            } else {
                NX
            };
            let idx = space.map(s.start, s.len, protection)?;
            space.region_bytes_mut(idx)[..s.file_len]
                .copy_from_slice(&elf[s.file..s.file + s.file_len]);
        }
        let stack = space.map(stack_base, stack_len, WRITE | NX)?;
        space.region_bytes_mut(stack)[stack_len - 8..]
            .copy_from_slice(&EXIT_TRAMPOLINE_VA.to_ne_bytes());
        let peak_bytes = space.bytes();
        if peak_bytes > cfg.memory_limit {
            return Err("worker initial image exceeds memory limit".into());
        }
        let context = idt::UserContext::new(
            image.entry,
            WORKER_STACK_TOP - 8,
            [WORKER_ABI_VERSION, 0, 0, 0, 0, 0],
        );
        Ok(Self {
            space,
            context,
            fds: FdTable::default(),
            cwd: String::new(),
            args: cfg.args,
            env: cfg.env,
            stdin: cfg.stdin,
            stdin_cursor: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            io_scratch: Vec::new(),
            path_scratch: String::new(),
            rename_scratch: String::new(),
            next_mmap_va: WORKER_MMAP_BASE,
            memory_limit: cfg.memory_limit,
            budget: ExecutionBudget::BoundedNs(cfg.time_budget_ns),
            depth: cfg.depth,
            cpu_ns: 0,
            slices: 0,
            syscalls: 0,
            peak_bytes,
            child: None,
            driver_grants: None,
            pci_binding: None,
            service_ipc: None,
            service_proc_id: crate::services::allocate_ipc_proc_id(),
            pending_tls: None,
            yield_slice: false,
            readonly: false,
        })
    }

    /// Loads an isolated Ring-3 driver process with an explicit kernel-validated [`GrantTable`].
    /// Grants are never inherited by child processes and are unconditionally revoked on exit,
    /// fault, timeout, or drop.
    pub fn load_with_grants(
        elf: &[u8],
        cfg: WorkerConfig,
        grants: GrantTable,
    ) -> Result<Self, String> {
        let mut proc = Self::load(elf, cfg)?;
        proc.driver_grants = Some(grants);
        Ok(proc)
    }

    /// Loads a persistent isolated Ring-3 driver service daemon with a kernel-owned IPC mailbox
    /// and unbounded lifetime (still preempted per slice by the LAPIC timer).
    pub fn load_driver_service(
        elf: &[u8],
        cfg: WorkerConfig,
        grants: GrantTable,
        service_ipc: ServiceChannel,
    ) -> Result<Self, String> {
        let mut proc = Self::load_with_grants(elf, cfg, grants)?;
        proc.budget = ExecutionBudget::PersistentService;
        proc.service_ipc = Some(service_ipc);
        Ok(proc)
    }

    pub fn load_compact_service(
        elf: &[u8],
        cfg: WorkerConfig,
        grants: GrantTable,
        service_ipc: ServiceChannel,
        readonly: bool,
    ) -> Result<Self, String> {
        let mut proc = Self::load_inner(
            elf,
            cfg,
            COMPACT_SERVICE_STACK_LEN,
            process::PagePool::CoreService,
        )?;
        proc.driver_grants = Some(grants);
        proc.budget = ExecutionBudget::PersistentService;
        proc.service_ipc = Some(service_ipc);
        proc.readonly = readonly;
        Ok(proc)
    }

    #[inline]
    pub fn root_cr3(&self) -> u64 {
        self.space.root_cr3()
    }

    pub fn attach_pci_binding(&mut self, binding: Option<crate::driver_host::PciDriverBinding>) {
        self.pci_binding = binding;
    }

    pub fn service_ipc(&self) -> Option<&ServiceChannel> {
        self.service_ipc.as_ref()
    }

    pub fn service_ipc_mut(&mut self) -> Option<&mut ServiceChannel> {
        self.service_ipc.as_mut()
    }

    pub fn pci_has_pending_irq(&self) -> bool {
        self.pci_binding
            .as_ref()
            .is_some_and(crate::driver_host::PciDriverBinding::has_pending_irq)
    }

    pub fn pci_active_iommu(&self) -> bool {
        self.pci_binding
            .as_ref()
            .is_some_and(crate::driver_host::PciDriverBinding::has_active_iommu)
    }

    pub fn pci_has_iommu_fault(&self) -> bool {
        self.pci_binding
            .as_ref()
            .is_some_and(crate::driver_host::PciDriverBinding::has_iommu_fault)
    }

    pub fn active_grant_count(&self) -> usize {
        self.driver_grants
            .as_ref()
            .map_or(0, GrantTable::active_count)
    }

    pub fn granted_ops(&self) -> u64 {
        self.driver_grants.as_ref().map_or(0, |g| g.granted_ops)
    }

    pub fn unauthorized_attempts(&self) -> u64 {
        self.driver_grants
            .as_ref()
            .map_or(0, |g| g.unauthorized_attempts)
    }

    pub fn cpu_ns(&self) -> u64 {
        self.cpu_ns
    }

    pub fn slices(&self) -> u64 {
        self.slices
    }

    pub fn finish_driver_service(
        self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
    ) -> DriverRunOutcome {
        self.finish_driver(exit_code, fault_vector, fault_rip)
    }

    /// Runs one bounded cooperative slice of a persistent Ring-3 driver service.
    /// Returns [`ServiceStepOutcome::IdleYielded`] immediately when the daemon polls
    /// `DRV_OP_SVC_POLL_REQ` with no queued work, avoiding wasted spin time on desktop ticks.
    pub fn step_service_slice(
        &mut self,
        workspace: &mut Workspace,
        slice_ms: u64,
    ) -> Result<ServiceStepOutcome, String> {
        self.yield_slice = false;
        match self.step(workspace, slice_ms)? {
            Some((exit_code, fault_vector, fault_rip)) => Ok(ServiceStepOutcome::Exited {
                exit_code,
                fault_vector,
                fault_rip,
            }),
            None if self.yield_slice => Ok(ServiceStepOutcome::IdleYielded),
            None => Ok(ServiceStepOutcome::Running),
        }
    }

    pub fn revoke_all_grants(&mut self) -> usize {
        let _ = crate::services::revoke_process_ipc(self.service_proc_id);
        let _ = crate::ring3_ui_host::revoke_process_ui_sessions(self.service_proc_id);
        self.driver_grants
            .as_mut()
            .map_or(0, GrantTable::revoke_all)
    }

    #[allow(dead_code)]
    pub fn service_proc_id(&self) -> u64 {
        self.service_proc_id
    }

    fn take_pending_tls(&mut self) -> Option<(AuthorizedTlsHttp, u64, usize)> {
        self.pending_tls.take()
    }

    fn write_user_reply(&mut self, out_ptr: u64, bytes: &[u8]) -> bool {
        self.space.write_user(out_ptr, bytes)
    }

    fn complete_pending_tls(&mut self, ret: i64) {
        self.context.set_syscall_return(ret);
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes() + self.child.as_ref().map_or(0, |c| c.process.bytes())
    }

    fn finish(
        mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
    ) -> WorkerOutcome {
        let _ = self.revoke_all_grants();
        WorkerOutcome {
            exit_code,
            fault_vector,
            fault_rip,
            stdout: core::mem::take(&mut self.stdout),
            stderr: core::mem::take(&mut self.stderr),
            cpu_ns: self.cpu_ns,
            slices: self.slices,
            syscalls: self.syscalls,
            peak_bytes: self.peak_bytes,
        }
    }

    fn finish_driver(
        mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
    ) -> DriverRunOutcome {
        let _ = self.revoke_all_grants();
        let abnormal_termination = fault_vector.is_some() || exit_code != 0;
        let pci_teardown = self
            .pci_binding
            .take()
            .map(|mut pci| pci.teardown(abnormal_termination))
            .unwrap_or_default();
        let (granted_ops, unauthorized_attempts, total_revoked, active_grants_after) =
            self.driver_grants.as_ref().map_or((0, 0, 0, 0), |g| {
                (
                    g.granted_ops,
                    g.unauthorized_attempts,
                    g.total_revoked,
                    g.active_count(),
                )
            });
        let owned_bytes = self.bytes();
        let is_core_service = self.space.pool() == process::PagePool::CoreService;
        let global_before = if is_core_service {
            process::core_service_allocated()
        } else {
            process::allocated()
        };
        let worker = self.finish(exit_code, fault_vector, fault_rip);
        let global_after = if is_core_service {
            process::core_service_allocated()
        } else {
            process::allocated()
        };
        let released_bytes = global_before.saturating_sub(global_after);
        let leaked_bytes = owned_bytes.saturating_sub(released_bytes);
        DriverRunOutcome {
            worker,
            granted_ops,
            unauthorized_attempts,
            total_revoked,
            active_grants_after,
            leaked_bytes,
            pci_teardown,
        }
    }

    fn read_path_into_io_scratch(&mut self, ptr: u64, len: u64) -> Result<(), i64> {
        let len = cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::validate_worker_path_len(
            len,
            240,
            ENAMETOOLONG,
        )?;
        if !self.space.read_user_into(ptr, len, &mut self.io_scratch) {
            return Err(EFAULT);
        }
        Ok(())
    }

    #[inline]
    fn trim_io_scratch(&mut self) {
        if self.io_scratch.capacity() > IO_SCRATCH_RETAIN_CAP {
            self.io_scratch = Vec::new();
        } else {
            self.io_scratch.clear();
        }
    }

    fn read_scoped_path_into_scratch(
        &mut self,
        ptr: u64,
        len: u64,
        secondary: bool,
    ) -> Result<(), i64> {
        self.read_path_into_io_scratch(ptr, len)?;
        let res = match core::str::from_utf8(&self.io_scratch) {
            Ok(raw_str) => {
                let dst = if secondary {
                    &mut self.rename_scratch
                } else {
                    &mut self.path_scratch
                };
                resolve_scoped_path_into(&self.cwd, raw_str, dst)
            }
            Err(_) => Err(EINVAL),
        };
        self.trim_io_scratch();
        res
    }

    /// Runs one bounded slice of the worker (or its active child). Fast syscalls batch inside the
    /// slice deadline so syscall-heavy tools do not stall one desktop frame per syscall. Returns
    /// `Some(outcome)` on exit, fault, or time-budget exhaustion; `None` yields back to the desktop.
    pub fn step(
        &mut self,
        workspace: &mut Workspace,
        slice_ms: u64,
    ) -> Result<Option<(i32, Option<u64>, u64)>, String> {
        if let Some(child_state) = self.child.as_mut() {
            let child_step = child_state.process.step(workspace, slice_ms)?;
            if let Some((exit_code, fault_vector, fault_rip)) = child_step {
                let completed = self.child.take().expect("active child");
                let child_out = completed.process.finish(exit_code, fault_vector, fault_rip);
                self.cpu_ns = self.cpu_ns.saturating_add(child_out.cpu_ns);
                self.slices = self.slices.saturating_add(child_out.slices);
                self.syscalls = self.syscalls.saturating_add(child_out.syscalls);
                self.peak_bytes = self
                    .peak_bytes
                    .max(self.space.bytes().saturating_add(child_out.peak_bytes));
                let reply = if completed.out_cap < SPAWN_REPLY_HEADER {
                    ENOSPC
                } else {
                    let needed = SPAWN_REPLY_HEADER
                        .saturating_add(child_out.stdout.len())
                        .saturating_add(child_out.stderr.len());
                    let buf_len = completed.out_cap.min(needed);
                    self.io_scratch.resize(buf_len, 0);
                    let res = match encode_spawn_reply(
                        child_out.exit_code,
                        child_out.fault_vector.unwrap_or(0) as u32,
                        &child_out.stdout,
                        &child_out.stderr,
                        &mut self.io_scratch,
                    ) {
                        Ok(n) => {
                            if self
                                .space
                                .write_user(completed.out_ptr, &self.io_scratch[..n])
                            {
                                n as i64
                            } else {
                                EFAULT
                            }
                        }
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                };
                self.context.set_syscall_return(reply);
            }
            return Ok(None);
        }

        let _owner = sandbox::Invocation::acquire().map_err(|_| "runner unavailable")?;
        let host_root = process::current_root();
        let slice_deadline = cpu::now_nanos().saturating_add(slice_ms.saturating_mul(1_000_000));
        self.yield_slice = false;
        self.slices += 1;

        for _ in 0..MAX_SYSCALLS_PER_SLICE {
            let start = cpu::now_nanos();
            let rem_ms = slice_deadline
                .saturating_sub(start)
                .div_ceil(1_000_000)
                .max(1);
            let stop = unsafe {
                asm!("mov cr3, {}", in(reg) self.space.root_address(), options(nostack, preserves_flags));
                let res = self.context.step_worker(rem_ms);
                asm!("mov cr3, {}", in(reg) host_root, options(nostack, preserves_flags));
                res
            };
            let now = cpu::now_nanos();
            self.cpu_ns = self.cpu_ns.saturating_add(now.saturating_sub(start));

            match stop {
                Err(fault) => {
                    crate::kprintln!(
                        "[worker] fault={} rip={:#x} cr2={:#x} err={:#x} rsp={:#x}",
                        fault.vector,
                        fault.rip,
                        fault.cr2,
                        fault.error_code,
                        fault.rsp
                    );
                    return Ok(Some((-1, Some(fault.vector), fault.rip)));
                }
                Ok(SliceStop::Exited(code)) => return Ok(Some(((code & 0xff) as i32, None, 0))),
                Ok(SliceStop::Preempted) => {
                    return if self.budget.exhausted(self.cpu_ns) {
                        Ok(Some((-1, Some(0x40), self.context.instruction())))
                    } else {
                        Ok(None)
                    };
                }
                Ok(SliceStop::Syscall) => {
                    self.syscalls += 1;
                    let exited = self.handle_syscall(workspace);
                    let after_sys = cpu::now_nanos();
                    self.cpu_ns = self.cpu_ns.saturating_add(after_sys.saturating_sub(now));
                    if let Some(code) = exited {
                        return Ok(Some((code, None, 0)));
                    }
                    if self.budget.exhausted(self.cpu_ns) {
                        return Ok(Some((-1, Some(0x40), self.context.instruction())));
                    }
                    if self.yield_slice || self.child.is_some() || after_sys >= slice_deadline {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(None)
    }

    fn handle_syscall(&mut self, workspace: &mut Workspace) -> Option<i32> {
        let regs = *self.context.regs();
        let nr = regs.rax;
        let a0 = regs.rdi;
        let a1 = regs.rsi;
        let a2 = regs.rdx;
        let a3 = regs.r10;

        let reply: i64 = match nr {
            SYS_EXIT => return Some((a0 & 0xff) as i32),
            SYS_WRITE => {
                let len = match usize::try_from(a2) {
                    Ok(n) => n.min(MAX_IO_CHUNK),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                if !self.space.read_user_into(a1, len, &mut self.io_scratch) {
                    EFAULT
                } else {
                    let res = match a0 {
                        FD_STDOUT => append_bounded_stdio(
                            &mut self.stdout,
                            &self.io_scratch,
                            MAX_STDIO_BYTES,
                        ) as i64,
                        FD_STDERR => append_bounded_stdio(
                            &mut self.stderr,
                            &self.io_scratch,
                            MAX_STDIO_BYTES,
                        ) as i64,
                        FD_STDIN => EBADF,
                        fd => match self.fds.write(workspace, fd, &self.io_scratch) {
                            Ok(n) => n as i64,
                            Err(e) => e,
                        },
                    };
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_READ => {
                let cap = match usize::try_from(a2) {
                    Ok(n) => n.min(MAX_IO_CHUNK),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                match a0 {
                    FD_STDIN => {
                        let avail = self.stdin.get(self.stdin_cursor..).unwrap_or(&[]);
                        let take = avail.len().min(cap);
                        if self.space.write_user(a1, &avail[..take]) {
                            self.stdin_cursor += take;
                            take as i64
                        } else {
                            EFAULT
                        }
                    }
                    FD_STDOUT | FD_STDERR => EBADF,
                    fd => {
                        if cap <= STACK_READ_BUF_LEN {
                            let mut tmp = [0u8; STACK_READ_BUF_LEN];
                            match self.fds.read(workspace, fd, &mut tmp[..cap]) {
                                Ok(n) => {
                                    if self.space.write_user(a1, &tmp[..n]) {
                                        n as i64
                                    } else {
                                        EFAULT
                                    }
                                }
                                Err(e) => e,
                            }
                        } else {
                            self.io_scratch.resize(cap, 0);
                            let res = match self.fds.read(workspace, fd, &mut self.io_scratch) {
                                Ok(n) => {
                                    if self.space.write_user(a1, &self.io_scratch[..n]) {
                                        n as i64
                                    } else {
                                        EFAULT
                                    }
                                }
                                Err(e) => e,
                            };
                            self.trim_io_scratch();
                            res
                        }
                    }
                }
            }
            SYS_OPEN => {
                if self.readonly
                    && ((a2 & 3) != O_RDONLY || (a2 & (O_CREAT | O_EXCL | O_TRUNC | O_APPEND)) != 0)
                {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match self.fds.open(workspace, &self.path_scratch, a2) {
                            Ok(fd) => fd as i64,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_CLOSE => match self.fds.close(a0) {
                Ok(()) => 0,
                Err(e) => e,
            },
            SYS_SEEK => match self.fds.seek(workspace, a0, a1 as i64, a2) {
                Ok(pos) => pos as i64,
                Err(e) => e,
            },
            SYS_STAT => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) if is_valid_rel_path(&self.path_scratch) => {
                    match workspace.get(&self.path_scratch) {
                        Some(data) => data.len() as i64,
                        None => ENOENT,
                    }
                }
                Ok(()) => EINVAL,
                Err(e) => e,
            },
            SYS_REMOVE => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.remove(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_LIST => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    self.io_scratch.clear();
                    let res = match workspace
                        .list_matching_into(&self.path_scratch, &mut self.io_scratch)
                    {
                        Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            SYS_ARGC => self.args.len() as i64,
            SYS_ARGV => match usize::try_from(a0).ok().and_then(|i| self.args.get(i)) {
                Some(arg) => write_sized_reply(&mut self.space, arg.as_bytes(), a1, a2),
                None => ENOENT,
            },
            SYS_GETENV => match self.read_path_into_io_scratch(a0, a1) {
                Ok(()) => {
                    let res = match core::str::from_utf8(&self.io_scratch) {
                        Ok(key) => match self.env.iter().find(|(k, _)| k == key) {
                            Some((_, val)) => {
                                write_sized_reply(&mut self.space, val.as_bytes(), a2, a3)
                            }
                            None => ENOENT,
                        },
                        Err(_) => EINVAL,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            SYS_CLOCK_NANOS => cpu::now_nanos() as i64,
            SYS_MMAP => self.handle_mmap(a0),
            SYS_MUNMAP => match usize::try_from(a1) {
                Ok(pages) => match self.space.unmap_dynamic(a0, pages) {
                    Ok(()) => {
                        if let Some(end) = pages
                            .checked_mul(WORKER_PAGE)
                            .and_then(|len| a0.checked_add(len as u64))
                            && end == self.next_mmap_va
                        {
                            self.next_mmap_va = a0;
                        }
                        0
                    }
                    Err(()) => EINVAL,
                },
                Err(_) => EINVAL,
            },
            SYS_SET_TLS => {
                if is_valid_tls_base(a0) {
                    self.context.set_fs_base(a0);
                    0
                } else {
                    EINVAL
                }
            }
            SYS_SPAWN_WAIT => {
                // Child is now active on `None`; parent `rax` will be populated when child completes.
                self.start_child(workspace, a0, a1, a2, a3)?
            }
            SYS_DRV_OP => match self.driver_grants.as_mut() {
                Some(grants) => crate::driver_host::handle_syscall(
                    grants,
                    self.pci_binding.as_mut(),
                    self.service_ipc.as_mut(),
                    &mut self.yield_slice,
                    &mut self.space,
                    a0,
                    a1,
                    a2,
                    a3,
                ),
                None => EACCES,
            },
            SYS_SERVICE_IPC => self.handle_service_ipc(a0, a1, a2, a3)?,
            SYS_UI_IPC => self.handle_ui_ipc(a0, a1, a2, a3),
            SYS_FSTAT => match self.fds.fstat(workspace, a0) {
                Ok(info) => {
                    if self.space.write_user(a1, &info.encode()) {
                        0
                    } else {
                        EFAULT
                    }
                }
                Err(e) => e,
            },
            SYS_METADATA => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => match workspace.metadata(&self.path_scratch) {
                    Ok(info) => {
                        if self.space.write_user(a2, &info.encode()) {
                            0
                        } else {
                            EFAULT
                        }
                    }
                    Err(e) => e,
                },
                Err(e) => e,
            },
            SYS_MKDIR => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.mkdir(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_RMDIR => {
                if self.readonly {
                    EACCES
                } else {
                    match self.read_scoped_path_into_scratch(a0, a1, false) {
                        Ok(()) => match workspace.rmdir(&self.path_scratch) {
                            Ok(()) => 0,
                            Err(e) => e,
                        },
                        Err(e) => e,
                    }
                }
            }
            SYS_RENAME => {
                if self.readonly {
                    EACCES
                } else {
                    match (
                        self.read_scoped_path_into_scratch(a0, a1, false),
                        self.read_scoped_path_into_scratch(a2, a3, true),
                    ) {
                        (Ok(()), Ok(())) => {
                            match workspace.rename(&self.path_scratch, &self.rename_scratch) {
                                Ok(()) => 0,
                                Err(e) => e,
                            }
                        }
                        (Err(e), _) | (_, Err(e)) => e,
                    }
                }
            }
            SYS_GETCWD => {
                let mut stack_buf = [0u8; 256];
                if let Some(cwd_wire) = format_cwd_stack(&self.cwd, &mut stack_buf) {
                    write_sized_reply(&mut self.space, cwd_wire, a0, a1)
                } else {
                    self.io_scratch.clear();
                    self.io_scratch.reserve(1 + self.cwd.len());
                    self.io_scratch.push(b'/');
                    self.io_scratch.extend_from_slice(self.cwd.as_bytes());
                    let res = write_sized_reply(&mut self.space, &self.io_scratch, a0, a1);
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_CHDIR => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    if workspace.is_dir(&self.path_scratch) {
                        self.cwd.clear();
                        self.cwd.push_str(&self.path_scratch);
                        0
                    } else if workspace.get(&self.path_scratch).is_some() {
                        cranos_runtime::worker::ENOTDIR
                    } else {
                        ENOENT
                    }
                }
                Err(e) => e,
            },
            SYS_ENVIRON => {
                let total: usize = self.env.iter().map(|(k, v)| k.len() + v.len() + 2).sum();
                self.io_scratch.clear();
                self.io_scratch.reserve(total);
                encode_environ_into(
                    self.env.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                    &mut self.io_scratch,
                );
                let res = write_sized_reply(&mut self.space, &self.io_scratch, a0, a1);
                self.trim_io_scratch();
                res
            }
            SYS_RANDOM => {
                let len = match usize::try_from(a1) {
                    Ok(n) => n.min(64 * 1024),
                    Err(_) => {
                        self.context.set_syscall_return(EINVAL);
                        return None;
                    }
                };
                if len <= STACK_RANDOM_BUF_LEN {
                    let mut buf = [0u8; STACK_RANDOM_BUF_LEN];
                    match crate::pal::fill_random(&mut buf[..len]) {
                        Err(_) => EAGAIN,
                        Ok(()) if self.space.write_user(a0, &buf[..len]) => len as i64,
                        Ok(()) => EFAULT,
                    }
                } else {
                    self.io_scratch.resize(len, 0);
                    let res = match crate::pal::fill_random(&mut self.io_scratch) {
                        Err(_) => EAGAIN,
                        Ok(()) if self.space.write_user(a0, &self.io_scratch) => len as i64,
                        Ok(()) => EFAULT,
                    };
                    self.trim_io_scratch();
                    res
                }
            }
            SYS_READDIR => match self.read_scoped_path_into_scratch(a0, a1, false) {
                Ok(()) => {
                    self.io_scratch.clear();
                    let res = match workspace.readdir_into(&self.path_scratch, &mut self.io_scratch)
                    {
                        Ok(()) => write_sized_reply(&mut self.space, &self.io_scratch, a2, a3),
                        Err(e) => e,
                    };
                    self.trim_io_scratch();
                    res
                }
                Err(e) => e,
            },
            _ => ENOSYS,
        };
        self.context.set_syscall_return(reply);
        None
    }

    fn handle_service_ipc(
        &mut self,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> Option<i64> {
        let Ok(req_len) = usize::try_from(req_len) else {
            return Some(EINVAL);
        };
        if !(SERVICE_IPC_HEADER_LEN..=SERVICE_IPC_MAX_FRAME).contains(&req_len) {
            return Some(EINVAL);
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return Some(EINVAL);
        };
        if out_ptr == 0 || out_cap < SERVICE_IPC_HEADER_LEN {
            return Some(ENOSPC);
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(SERVICE_IPC_MAX_FRAME))
        {
            return Some(EFAULT);
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return Some(EFAULT);
        }
        let step = match crate::services::dispatch_ring3_ipc_step(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(step) => {
                self.trim_io_scratch();
                step
            }
            Err(err) => {
                self.trim_io_scratch();
                return Some(err.as_errno());
            }
        };
        match step {
            crate::services::Ring3IpcStep::Reply(reply) => {
                if reply.len() > out_cap {
                    return Some(ENOSPC);
                }
                if !self.space.write_user(out_ptr, &reply) {
                    return Some(EFAULT);
                }
                Some(reply.len() as i64)
            }
            crate::services::Ring3IpcStep::PendingTls(auth) => {
                self.pending_tls = Some((auth, out_ptr, out_cap));
                self.yield_slice = true;
                None
            }
        }
    }

    fn handle_ui_ipc(&mut self, req_ptr: u64, req_len: u64, out_ptr: u64, out_cap: u64) -> i64 {
        let Ok(req_len) = usize::try_from(req_len) else {
            return EINVAL;
        };
        if !(UI_IPC_HEADER_LEN..=UI_IPC_MAX_FRAME).contains(&req_len) {
            return EINVAL;
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return EINVAL;
        };
        if out_ptr == 0 || out_cap < UI_IPC_HEADER_LEN {
            return ENOSPC;
        }
        if !self
            .space
            .user_writable(out_ptr, out_cap.min(UI_IPC_MAX_FRAME))
        {
            return EFAULT;
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return EFAULT;
        }
        let reply = match crate::ring3_ui_host::dispatch_ring3_ui_ipc(
            self.service_proc_id,
            &self.io_scratch,
        ) {
            Ok(reply) => {
                self.trim_io_scratch();
                reply
            }
            Err(errno) => {
                self.trim_io_scratch();
                return errno;
            }
        };
        if reply.len() > out_cap {
            return ENOSPC;
        }
        if !self.space.write_user(out_ptr, &reply) {
            return EFAULT;
        }
        reply.len() as i64
    }

    fn handle_mmap(&mut self, pages: u64) -> i64 {
        let Ok(pages) = usize::try_from(pages) else {
            return EINVAL;
        };
        let Some(len) = pages.checked_mul(WORKER_PAGE).filter(|&n| n > 0) else {
            return EINVAL;
        };
        let va = self.next_mmap_va;
        let Some(next) = va.checked_add(len as u64) else {
            return ENOMEM;
        };
        if next > WORKER_MMAP_END {
            return ENOMEM;
        }
        match self.space.map_dynamic(va, pages, self.memory_limit) {
            Ok(()) => {
                self.next_mmap_va = next;
                self.peak_bytes = self.peak_bytes.max(self.bytes());
                va as i64
            }
            Err(_) => ENOMEM,
        }
    }

    fn start_child(
        &mut self,
        workspace: &Workspace,
        req_ptr: u64,
        req_len: u64,
        out_ptr: u64,
        out_cap: u64,
    ) -> Option<i64> {
        let Ok(req_len) = usize::try_from(req_len) else {
            return Some(EINVAL);
        };
        if req_len == 0 || req_len > MAX_SPAWN_REQ_BYTES {
            return Some(EINVAL);
        }
        let Ok(out_cap) = usize::try_from(out_cap) else {
            return Some(EINVAL);
        };
        if out_cap < SPAWN_REPLY_HEADER {
            return Some(ENOSPC);
        }
        if !self
            .space
            .read_user_into(req_ptr, req_len, &mut self.io_scratch)
        {
            return Some(EFAULT);
        }
        struct ChildSpawnParams {
            args: Vec<String>,
            envs: Vec<(String, String)>,
            is_macro_worker: bool,
        }
        // Validate spawn request, depth, workspace ELF, and remaining budgets zero-copy BEFORE
        // allocating any owned args/env vectors or strings.
        let spawn_result: Result<ChildSpawnParams, i64> = (|| {
            let req = decode_spawn_request_ref(&self.io_scratch)?;
            if self.depth + 1 >= MAX_SPAWN_DEPTH {
                return Err(ELOOP);
            }
            if workspace.get(req.elf_path).is_none() {
                return Err(ENOENT);
            }
            let ExecutionBudget::BoundedNs(limit_ns) = self.budget else {
                return Err(EACCES);
            };
            if limit_ns.saturating_sub(self.cpu_ns) == 0 {
                return Err(EACCES);
            }
            let is_macro_worker = req.elf_path.starts_with("macros/");
            let mut args = Vec::with_capacity(req.iter_args().count());
            for a in req.iter_args() {
                args.push(String::from(a));
            }
            let mut envs = Vec::with_capacity(req.iter_envs().count());
            for (k, v) in req.iter_envs() {
                envs.push((String::from(k), String::from(v)));
            }
            self.path_scratch.clear();
            self.path_scratch.push_str(req.elf_path);
            Ok(ChildSpawnParams {
                args,
                envs,
                is_macro_worker,
            })
        })();
        self.trim_io_scratch();
        let ChildSpawnParams {
            args,
            envs,
            is_macro_worker,
        } = match spawn_result {
            Ok(v) => v,
            Err(e) => return Some(e),
        };
        let Some(elf_bytes) = workspace.get(&self.path_scratch) else {
            return Some(ENOENT);
        };
        let remaining_mem = self.memory_limit.saturating_sub(self.space.bytes());
        let ExecutionBudget::BoundedNs(limit_ns) = self.budget else {
            return Some(EACCES);
        };
        let remaining_time = limit_ns.saturating_sub(self.cpu_ns);
        let child_cfg = WorkerConfig {
            args,
            env: envs,
            stdin: Vec::new(),
            memory_limit: if is_macro_worker {
                remaining_mem.min(MACRO_CHILD_MEMORY_LIMIT)
            } else {
                remaining_mem
            },
            stack_len: WORKER_STACK_LEN,
            time_budget_ns: if is_macro_worker {
                remaining_time.min(MACRO_CHILD_TIME_BUDGET_NS)
            } else {
                remaining_time
            },
            depth: if is_macro_worker {
                MAX_SPAWN_DEPTH - 1
            } else {
                self.depth + 1
            },
        };
        let mut child = match HeadlessProcess::load(elf_bytes, child_cfg) {
            Ok(proc) => proc,
            Err(msg) => {
                crate::kprintln!("[worker] child load '{}' failed: {msg}", self.path_scratch);
                return Some(if msg.contains("memory") {
                    ENOMEM
                } else {
                    EINVAL
                });
            }
        };
        child.readonly = is_macro_worker;
        self.peak_bytes = self
            .peak_bytes
            .max(self.space.bytes().saturating_add(child.bytes()));
        self.child = Some(PendingChild {
            process: Box::new(child),
            out_ptr,
            out_cap,
        });
        None
    }
}

/// Runs an already-loaded headless native worker asynchronously, yielding between bounded
/// CPU slices so the desktop stays responsive. Dropping the future frees the entire tree.
pub async fn run_loaded_worker(
    mut proc: HeadlessProcess,
    mut workspace: Workspace,
) -> Result<(WorkerOutcome, Workspace), String> {
    loop {
        if let Some((auth, out_ptr, out_cap)) = proc.take_pending_tls() {
            let ret = match crate::services::execute_pending_tls_http(auth) {
                Ok(reply) if reply.len() <= out_cap => {
                    if proc.write_user_reply(out_ptr, &reply) {
                        reply.len() as i64
                    } else {
                        EFAULT
                    }
                }
                Ok(_) => ENOSPC,
                Err(err) => err.as_errno(),
            };
            proc.complete_pending_tls(ret);
        }
        if let Some((exit_code, fault_vector, fault_rip)) =
            proc.step(&mut workspace, WORKER_SLICE_MS)?
        {
            let outcome = proc.finish(exit_code, fault_vector, fault_rip);
            return Ok((outcome, workspace));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Runs an already-loaded isolated Ring-3 driver process asynchronously, revoking every capability
/// grant before returning (and on drop/cancellation).
pub async fn run_loaded_driver(
    mut proc: HeadlessProcess,
    mut workspace: Workspace,
) -> Result<DriverRunOutcome, String> {
    loop {
        if let Some((exit_code, fault_vector, fault_rip)) =
            proc.step(&mut workspace, WORKER_SLICE_MS)?
        {
            return Ok(proc.finish_driver(exit_code, fault_vector, fault_rip));
        }
        cranos_runtime::checkpoint().await;
    }
}

struct WorkerJobReport {
    cancelled: bool,
    error: Option<String>,
    outcome: Option<WorkerOutcome>,
    workspace_files: Vec<(String, usize)>,
    child_preview: Option<String>,
}

static WORKER_SLOT: std::sync::Mutex<crate::build_job::Slot<WorkerJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static NEXT_WORKER_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

fn worker_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<WorkerJobReport>> {
    WORKER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Polls the active headless worker slot for one bounded CPU slice between desktop frames.
pub fn poll_worker() -> bool {
    let mut slot = worker_slot();
    if !slot.busy() {
        return false;
    }
    slot.tick(cpu::now_nanos);
    true
}

pub fn stats_json() -> String {
    let slot = worker_slot();
    let mut out = String::with_capacity(96);
    write_worker_stats_json_into(
        &mut out,
        &WorkerStatsView {
            busy: slot.busy(),
            running_id: slot.running_id(),
            allocated_bytes: process::allocated(),
            page_allocs: process::page_alloc_count(),
        },
    );
    out
}

async fn read_worker_elf(elf_name: &str) -> Result<Vec<u8>, String> {
    let mut path = String::with_capacity(16 + elf_name.len());
    write_storage_text_parts_into("/esp/EFI/cranos/", elf_name, "", &mut path);
    crate::fat32::read_complete_later(&path, WORKER_IMAGE_LIMIT)
        .await
        .map_err(|e| {
            let mut msg = String::with_capacity(48 + path.len());
            write_worker_read_elf_err_into(&path, e, &mut msg);
            msg
        })
}

enum WorkerSource {
    Esp(String),
    Tool(&'static str),
    Artifact(Vec<u8>),
}

impl WorkerSource {
    fn resolve(request: &WorkerRequestSpans<'_>, has_toolchain: bool) -> Result<Self, String> {
        match request.resolve_source(has_toolchain)? {
            WorkerSourceSpec::Artifact { build_id, artifact } => {
                // Snapshot the exact non-kernel output before queueing. A later build
                // or unpin must not change which executable this request runs.
                let (_, bytes) = crate::build_service::build_output(
                    Some(build_id),
                    Some(artifact.as_ref()),
                    false,
                )?;
                Ok(Self::Artifact(bytes))
            }
            WorkerSourceSpec::Tool(name) => Ok(Self::Tool(name)),
            WorkerSourceSpec::Esp(name) => Ok(Self::Esp(name.into_owned())),
        }
    }
}

fn push_u64_ascii(out: &mut String, mut val: u64) {
    let mut digits = [0u8; 20];
    let mut idx = digits.len();
    loop {
        idx -= 1;
        digits[idx] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
        out.push_str(s);
    }
}

pub fn start_json(body: &str) -> Result<String, String> {
    let parsed = scan_worker_start_json(body)?;
    let service_grants = crate::services::parse_worker_service_grants(body)?;
    let inputs = parsed
        .toolchain_raw
        .map(crate::toolchain::Selection::parse_json)
        .transpose()?;
    let source = WorkerSource::resolve(&parsed, inputs.is_some())?;
    let mut slot = worker_slot();
    if slot.busy() {
        return Err(String::from("worker slot busy"));
    }
    let mut args = Vec::new();
    parsed.decode_args_into(&mut args);
    let mut env = Vec::new();
    parsed.decode_env_into(&mut env);
    let input_bytes = parsed.input_bytes;
    let seed_self = parsed.seed_self;
    let memory_limit = parsed.memory_limit;
    let time_budget_ns = parsed.time_budget_ns;
    let mut inline_files = Vec::new();
    parsed.decode_inline_files_into(&mut inline_files)?;
    let id = NEXT_WORKER_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let receipt = slot
        .start(|| {
            (id, async move {
                let run_result: Result<(WorkerOutcome, Workspace), String> = async {
                    let mut workspace = Workspace::default();
                    let volume_elf = if let Some(inputs) = inputs {
                        let exec_name = match &source {
                            WorkerSource::Tool(name) => Some(*name),
                            _ => None,
                        };
                        let (ws, elf) = inputs.grant_with_executable(workspace, exec_name).await?;
                        workspace = ws;
                        elf
                    } else {
                        None
                    };
                    let elf = match source {
                        WorkerSource::Tool(_) => {
                            volume_elf.ok_or("missing toolchain executable grant")?
                        }
                        WorkerSource::Esp(name) => read_worker_elf(&name).await?,
                        WorkerSource::Artifact(bytes) => bytes,
                    };
                    for (ws_path, data) in inline_files {
                        workspace.insert(&ws_path, data).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_inline_err_into(&ws_path, e, &mut msg);
                            msg
                        })?;
                    }
                    if input_bytes > 0 {
                        let mut buf = vec![0u8; input_bytes];
                        fill_worker_input_pattern(&mut buf);
                        workspace.insert("input.bin", buf).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_err_into("input.bin", e, &mut msg);
                            msg
                        })?;
                    }
                    let cfg = WorkerConfig {
                        args,
                        env,
                        stdin: Vec::new(),
                        memory_limit,
                        stack_len: WORKER_STACK_LEN,
                        time_budget_ns,
                        depth: 0,
                    };
                    let mut proc = if seed_self {
                        workspace.insert("bin/worker.elf", elf).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_err_into("bin/worker.elf", e, &mut msg);
                            msg
                        })?;
                        let seeded = workspace
                            .get("bin/worker.elf")
                            .ok_or_else(|| String::from("seeded worker ELF missing"))?;
                        HeadlessProcess::load(seeded, cfg)?
                    } else {
                        HeadlessProcess::load(&elf, cfg)?
                    };
                    crate::services::set_active_worker_ipc_proc(proc.service_proc_id());
                    if let Some(ref grant_spec) = service_grants {
                        let storage_handle = crate::services::apply_worker_service_grants(
                            proc.service_proc_id(),
                            grant_spec,
                        )?;
                        let mut proc_id_str = String::new();
                        push_u64_ascii(&mut proc_id_str, proc.service_proc_id());
                        proc.env
                            .push((String::from("CRANOS_IPC_PROC_ID"), proc_id_str));
                        if let Some(hid) = storage_handle {
                            let mut hid_str = String::new();
                            push_u64_ascii(&mut hid_str, hid);
                            proc.env
                                .push((String::from("CRANOS_STORAGE_HANDLE"), hid_str));
                        }
                    }
                    run_loaded_worker(proc, workspace).await
                }
                .await;
                match run_result {
                    Ok((outcome, ws)) => {
                        let child_preview = ws
                            .get("out/child.txt")
                            .and_then(|b| core::str::from_utf8(b).ok())
                            .map(String::from);
                        let mut workspace_files = Vec::with_capacity(ws.file_count());
                        for (p, b) in ws.iter() {
                            workspace_files.push((String::from(p), b.len()));
                        }
                        WorkerJobReport {
                            cancelled: false,
                            error: None,
                            outcome: Some(outcome),
                            workspace_files,
                            child_preview,
                        }
                    }
                    Err(err) => WorkerJobReport {
                        cancelled: false,
                        error: Some(err),
                        outcome: None,
                        workspace_files: Vec::new(),
                        child_preview: None,
                    },
                }
            })
        })
        .map_err(String::from)?;
    let mut out = String::with_capacity(72);
    write_worker_started_json_into(receipt.id, process::allocated(), &mut out);
    Ok(out)
}

pub fn cancel_json(id: u64) -> String {
    let mut slot = worker_slot();
    let cancelled = slot.cancel(id, || WorkerJobReport {
        cancelled: true,
        error: None,
        outcome: None,
        workspace_files: Vec::new(),
        child_preview: None,
    });
    let mut out = String::with_capacity(96);
    write_worker_cancelled_json_into(id, cancelled, process::allocated(), &mut out);
    out
}

pub fn status_json(id: u64) -> String {
    let slot = worker_slot();
    let allocated = process::allocated();
    let Some(ticket) = slot.lookup(id) else {
        let mut out = String::with_capacity(96);
        write_worker_unknown_id_json_into(allocated, &mut out);
        return out;
    };
    let Some(report) = ticket.result() else {
        let mut out = String::with_capacity(128);
        write_worker_running_json_into(id, slot.polls, slot.longest_ns / 1000, allocated, &mut out);
        return out;
    };
    if let Some(err) = report.error.as_deref() {
        let mut out = String::with_capacity(128 + err.len());
        write_worker_error_status_json_into(&mut out, id, err, allocated);
        return out;
    }
    if report.cancelled {
        let mut out = String::with_capacity(96);
        write_worker_cancelled_status_json_into(id, allocated, &mut out);
        return out;
    }
    let out_res = report.outcome.as_ref().expect("completed worker outcome");
    let files_cap: usize = report
        .workspace_files
        .iter()
        .map(|(p, _)| p.len() + 16)
        .sum();
    let child_cap = report.child_preview.as_deref().map_or(4, |s| s.len() + 8);
    let mut out = String::with_capacity(
        256 + out_res.stdout.len() + out_res.stderr.len() + files_cap + child_cap,
    );
    write_worker_completed_status_json_into(
        &mut out,
        &WorkerCompletedView {
            id,
            exit_code: out_res.exit_code,
            fault_vector: out_res.fault_vector,
            fault_rip: out_res.fault_rip,
            stdout: &out_res.stdout,
            stderr: &out_res.stderr,
            cpu_ns: out_res.cpu_ns,
            slices: out_res.slices,
            syscalls: out_res.syscalls,
            peak_bytes: out_res.peak_bytes,
            child_preview: report.child_preview.as_deref(),
            allocated_bytes: allocated,
        },
        report.workspace_files.iter().map(|(p, n)| (p.as_str(), *n)),
    );
    out
}
