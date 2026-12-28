use alloc::{boxed::Box, string::String, vec::Vec};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::process::BASE;
use cranos_runtime::service_ipc::AuthorizedTlsHttp;
use cranos_runtime::stbridge_vfs_iommu_hotpath::write_worker_mem_limit_err_into;
use cranos_runtime::worker::{
    COMPACT_SERVICE_STACK_LEN, DEFAULT_MEMORY_LIMIT, EFAULT, EINVAL, ENAMETOOLONG, ENOSPC, FdTable,
    MAX_SPAWN_DEPTH, WORKER_ABI_VERSION, WORKER_MMAP_BASE, WORKER_PAGE, WORKER_STACK_LEN,
    WORKER_STACK_MAX_LEN, WORKER_STACK_TOP, Workspace, compact_service_image_min_bytes,
    resolve_scoped_path_into, worker_image, worker_image_min_bytes_with_stack,
};

use crate::idt;
use crate::process::{self, NX, PAGE, Space, WRITE};
use crate::{sandbox, smp};

const EXIT_TRAMPOLINE_VA: u64 = BASE + PAGE as u64;
pub(super) const MAX_IO_CHUNK: usize = 1024 * 1024;
const IO_SCRATCH_RETAIN_CAP: usize = 64 * 1024;
pub(super) const STACK_READ_BUF_LEN: usize = 4096;
pub(super) const STACK_RANDOM_BUF_LEN: usize = 256;
pub(super) const MAX_SPAWN_REQ_BYTES: usize = 64 * 1024;
const DEFAULT_TIME_BUDGET_NS: u64 = 15_000_000_000;
pub(super) const WORKER_SLICE_MS: u64 = 5;
pub(super) const MAX_SYSCALLS_PER_SLICE: usize = 256;
pub(super) const MACRO_CHILD_MEMORY_LIMIT: usize = 128 << 20;
pub(super) const MACRO_CHILD_TIME_BUDGET_NS: u64 = 60_000_000_000;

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

pub(super) struct PendingChild {
    pub(super) process: Box<HeadlessProcess>,
    pub(super) out_ptr: u64,
    pub(super) out_cap: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ExecutionBudget {
    BoundedNs(u64),
    PersistentService,
}

impl ExecutionBudget {
    pub(super) fn exhausted(self, cpu_ns: u64) -> bool {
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
    pub(super) space: Space,
    pub(super) context: idt::UserContext,
    pub(super) fds: FdTable,
    pub(super) cwd: String,
    pub(super) args: Vec<String>,
    pub(super) env: Vec<(String, String)>,
    pub(super) stdin: Vec<u8>,
    pub(super) stdin_cursor: usize,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) io_scratch: Vec<u8>,
    pub(super) path_scratch: String,
    pub(super) rename_scratch: String,
    pub(super) next_mmap_va: u64,
    pub(super) memory_limit: usize,
    pub(super) budget: ExecutionBudget,
    pub(super) depth: u8,
    pub(super) cpu_ns: u64,
    pub(super) slices: u64,
    pub(super) syscalls: u64,
    pub(super) peak_bytes: usize,
    pub(super) child: Option<PendingChild>,
    pub(super) driver_grants: Option<GrantTable>,
    pub(super) pci_binding: Option<crate::driver_host::PciDriverBinding>,
    pub(super) service_ipc: Option<ServiceChannel>,
    pub(super) service_proc_id: u64,
    pub(super) pending_tls: Option<(AuthorizedTlsHttp, u64, usize)>,
    pub(super) yield_slice: bool,
    pub(super) readonly: bool,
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

    pub(super) fn take_pending_tls(&mut self) -> Option<(AuthorizedTlsHttp, u64, usize)> {
        self.pending_tls.take()
    }

    pub(super) fn write_user_reply(&mut self, out_ptr: u64, bytes: &[u8]) -> bool {
        self.space.write_user(out_ptr, bytes)
    }

    pub(super) fn complete_pending_tls(&mut self, ret: i64) {
        self.context.set_syscall_return(ret);
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes() + self.child.as_ref().map_or(0, |c| c.process.bytes())
    }

    pub(super) fn finish(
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

    pub(super) fn finish_driver(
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

    pub(super) fn read_path_into_io_scratch(&mut self, ptr: u64, len: u64) -> Result<(), i64> {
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
    pub(super) fn trim_io_scratch(&mut self) {
        if self.io_scratch.capacity() > IO_SCRATCH_RETAIN_CAP {
            self.io_scratch = Vec::new();
        } else {
            self.io_scratch.clear();
        }
    }

    pub(super) fn read_scoped_path_into_scratch(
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
}
