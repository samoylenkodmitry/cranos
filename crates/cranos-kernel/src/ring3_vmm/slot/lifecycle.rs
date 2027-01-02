use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::ring3_vmm::{
    RING3_VMM_NO_SPAWN_DEPTH, Ring3VmmStatusView, Ring3VmmSupervisor, build_ring3_vmm_service_elf,
    default_vmm_service_budget,
};
use cranos_runtime::worker::Workspace;

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, WorkerConfig};
use crate::{process, sandbox, smp};

use super::types::{RunningVmmService, VmmServiceSlot};

static NEXT_VMM_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static VMM_PERSISTENT_ACTIVE: AtomicBool = AtomicBool::new(false);

impl VmmServiceSlot {
    const fn new() -> Self {
        Self {
            elf: None,
            persistent: false,
            running: None,
            sup: Ring3VmmSupervisor::new(),
            req_scratch: Vec::new(),
        }
    }

    fn elf_bytes(&mut self) -> &[u8] {
        self.elf.get_or_insert_with(build_ring3_vmm_service_elf)
    }

    pub(super) fn spawn_instance(&mut self, is_restart: bool) -> Result<RunningVmmService, String> {
        let budget = default_vmm_service_budget();
        let instance_id = NEXT_VMM_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: budget.memory_limit,
            stack_len: budget.stack_len,
            time_budget_ns: budget.timeout_ns,
            depth: RING3_VMM_NO_SPAWN_DEPTH,
        };
        // Empty GrantTable: the Ring-3 VMM has zero direct PCI/MMIO/DMA/IOMMU/VMCB authority.
        let grants = GrantTable::default();
        let channel = ServiceChannel::new(instance_id);
        let elf = self.elf_bytes().to_vec();
        let proc = HeadlessProcess::load_compact_service(
            &elf,
            cfg,
            grants,
            channel,
            budget.readonly_workspace,
        )?;
        let cr3 = proc.root_cr3();
        self.sup.on_started(instance_id, cr3, is_restart);
        Ok(RunningVmmService {
            instance_id,
            cr3,
            proc,
            workspace: Workspace::new(4, 64 * 1024),
        })
    }

    pub(in super::super) fn ensure_persistent_started(&mut self) -> Result<(u64, u64), String> {
        self.persistent = true;
        if let Some(ref run) = self.running {
            VMM_PERSISTENT_ACTIVE.store(true, Ordering::Release);
            return Ok((run.instance_id, run.cr3));
        }
        let run = self.spawn_instance(false)?;
        let info = (run.instance_id, run.cr3);
        self.running = Some(run);
        VMM_PERSISTENT_ACTIVE.store(true, Ordering::Release);
        Ok(info)
    }

    pub(in super::super) fn stop_persistent(&mut self) -> (usize, usize) {
        self.persistent = false;
        VMM_PERSISTENT_ACTIVE.store(false, Ordering::Release);
        let Some(run) = self.running.take() else {
            return (0, 0);
        };
        let out = run.proc.finish_driver_service(0, None, 0);
        self.sup
            .on_stopped(out.leaked_bytes, out.active_grants_after);
        (out.leaked_bytes, out.active_grants_after)
    }

    pub(in super::super) fn status_view(&self) -> Ring3VmmStatusView {
        let budget = default_vmm_service_budget();
        let (vmm_cr3, bytes) = match self.running.as_ref() {
            Some(run) => (run.cr3, run.proc.bytes()),
            None => (self.sup.last_cr3, 0),
        };
        Ring3VmmStatusView {
            ring3_ready: ring3_ready(),
            persistent: self.persistent,
            state: self.sup.state,
            instance_id: self.sup.instance_id,
            kernel_cr3: process::current_root(),
            vmm_cr3,
            cpl_verified: self.sup.cpl_verified,
            memory_limit: budget.memory_limit,
            bytes,
            peak_bytes: self.sup.peak_bytes,
            ring3_allocated_bytes: process::allocated(),
            core_service_allocated_bytes: process::core_service_allocated(),
            requests_served: self.sup.requests_served,
            boot_params_calls: self.sup.boot_params_calls,
            virtio_calls: self.sup.virtio_calls,
            gva_walk_calls: self.sup.gva_walk_calls,
            window_transport_calls: self.sup.window_transport_calls,
            faults_trapped: self.sup.faults_trapped,
            timeouts_trapped: self.sup.timeouts_trapped,
            oversized_rejected: self.sup.oversized_rejected,
            unauthorized_denied: self.sup.unauthorized_denied,
            restarts_completed: self.sup.restarts_completed,
            last_fault_vector: self.sup.last_fault_vector,
            leaked_bytes_total: self.sup.leaked_bytes_total,
            active_grants_after: self.sup.active_grants_after_last_teardown,
            last_cpu_ns: self.sup.last_cpu_ns,
        }
    }
}

pub(in super::super) static VMM_SVC: SpinMutex<VmmServiceSlot> =
    SpinMutex::new(VmmServiceSlot::new());

#[inline]
pub(in super::super) fn ring3_ready() -> bool {
    smp::lapic_timer_ready() && sandbox::process_ready() && smp::current_physical_slot() == 0
}

#[inline]
pub(in super::super) fn is_persistent_ready_on_bsp() -> bool {
    VMM_PERSISTENT_ACTIVE.load(Ordering::Acquire) && ring3_ready()
}
