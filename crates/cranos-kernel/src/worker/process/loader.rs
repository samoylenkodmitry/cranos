use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::process::BASE;
use cranos_runtime::stbridge_vfs_iommu_hotpath::write_worker_mem_limit_err_into;
use cranos_runtime::worker::{
    COMPACT_SERVICE_STACK_LEN, FdTable, MAX_SPAWN_DEPTH, WORKER_ABI_VERSION, WORKER_MMAP_BASE,
    WORKER_PAGE, WORKER_STACK_LEN, WORKER_STACK_MAX_LEN, WORKER_STACK_TOP,
    compact_service_image_min_bytes, worker_image, worker_image_min_bytes_with_stack,
};

use crate::idt;
use crate::process::{self, NX, PAGE, Space, WRITE};
use crate::{sandbox, smp};

use super::types::{ExecutionBudget, HeadlessProcess, WorkerConfig};

const EXIT_TRAMPOLINE_VA: u64 = BASE + PAGE as u64;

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
}
