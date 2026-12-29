use alloc::{boxed::Box, string::String, vec::Vec};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::service_ipc::AuthorizedTlsHttp;
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, FdTable, WORKER_STACK_LEN};

use crate::idt;
use crate::process::Space;

pub(in crate::worker) const MAX_IO_CHUNK: usize = 1024 * 1024;
pub(in crate::worker) const STACK_READ_BUF_LEN: usize = 4096;
pub(in crate::worker) const STACK_RANDOM_BUF_LEN: usize = 256;
pub(in crate::worker) const MAX_SPAWN_REQ_BYTES: usize = 64 * 1024;
const DEFAULT_TIME_BUDGET_NS: u64 = 15_000_000_000;
pub(in crate::worker) const WORKER_SLICE_MS: u64 = 5;
pub(in crate::worker) const MAX_SYSCALLS_PER_SLICE: usize = 256;
pub(in crate::worker) const MACRO_CHILD_MEMORY_LIMIT: usize = 128 << 20;
pub(in crate::worker) const MACRO_CHILD_TIME_BUDGET_NS: u64 = 60_000_000_000;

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

pub(in crate::worker) struct PendingChild {
    pub(in crate::worker) process: Box<HeadlessProcess>,
    pub(in crate::worker) out_ptr: u64,
    pub(in crate::worker) out_cap: usize,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::worker) enum ExecutionBudget {
    BoundedNs(u64),
    PersistentService,
}

impl ExecutionBudget {
    pub(in crate::worker) fn exhausted(self, cpu_ns: u64) -> bool {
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
    pub(in crate::worker) space: Space,
    pub(in crate::worker) context: idt::UserContext,
    pub(in crate::worker) fds: FdTable,
    pub(in crate::worker) cwd: String,
    pub(in crate::worker) args: Vec<String>,
    pub(in crate::worker) env: Vec<(String, String)>,
    pub(in crate::worker) stdin: Vec<u8>,
    pub(in crate::worker) stdin_cursor: usize,
    pub(in crate::worker) stdout: Vec<u8>,
    pub(in crate::worker) stderr: Vec<u8>,
    pub(in crate::worker) io_scratch: Vec<u8>,
    pub(in crate::worker) path_scratch: String,
    pub(in crate::worker) rename_scratch: String,
    pub(in crate::worker) next_mmap_va: u64,
    pub(in crate::worker) memory_limit: usize,
    pub(in crate::worker) budget: ExecutionBudget,
    pub(in crate::worker) depth: u8,
    pub(in crate::worker) cpu_ns: u64,
    pub(in crate::worker) slices: u64,
    pub(in crate::worker) syscalls: u64,
    pub(in crate::worker) peak_bytes: usize,
    pub(in crate::worker) child: Option<PendingChild>,
    pub(in crate::worker) driver_grants: Option<GrantTable>,
    pub(in crate::worker) pci_binding: Option<crate::driver_host::PciDriverBinding>,
    pub(in crate::worker) service_ipc: Option<ServiceChannel>,
    pub(in crate::worker) service_proc_id: u64,
    pub(in crate::worker) pending_tls: Option<(AuthorizedTlsHttp, u64, usize)>,
    pub(in crate::worker) yield_slice: bool,
    pub(in crate::worker) readonly: bool,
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
