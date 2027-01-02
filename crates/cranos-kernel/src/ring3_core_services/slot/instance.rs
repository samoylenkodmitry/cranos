use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::ring3_services::{
    CoreRing3ServiceKind, CoreServiceStatusView, RING3_CORE_NO_SPAWN_DEPTH,
    build_ring3_http_service_elf, build_ring3_qwen_service_elf, build_ring3_xapian_service_elf,
};
use cranos_runtime::worker::Workspace;

use crate::worker::{HeadlessProcess, WorkerConfig};

use super::globals::{GPU_SUBMITTER, NEXT_INSTANCE_ID};
use super::types::{RunningCoreService, ServiceSlot};

impl ServiceSlot {
    fn elf_bytes(&mut self) -> &[u8] {
        let kind = self.kind;
        self.elf.get_or_insert_with(|| match kind {
            CoreRing3ServiceKind::Http => build_ring3_http_service_elf(),
            CoreRing3ServiceKind::Xapian => build_ring3_xapian_service_elf(),
            CoreRing3ServiceKind::Qwen => build_ring3_qwen_service_elf(),
        })
    }

    pub(super) fn spawn_instance(
        &mut self,
        is_restart: bool,
    ) -> Result<RunningCoreService, String> {
        let budget = self.kind.default_budget();
        let instance_id = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: budget.memory_limit,
            stack_len: budget.stack_len,
            time_budget_ns: budget.timeout_ns,
            depth: RING3_CORE_NO_SPAWN_DEPTH,
        };
        // Empty GrantTable: core services have zero direct PCI/USB/DMA/MMIO authority.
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
        Ok(RunningCoreService {
            instance_id,
            cr3,
            proc,
            workspace: Workspace::new(4, 64 * 1024),
        })
    }

    pub(in crate::ring3_core_services) fn ensure_persistent_started(
        &mut self,
    ) -> Result<(u64, u64), String> {
        self.persistent = true;
        if let Some(ref run) = self.running {
            return Ok((run.instance_id, run.cr3));
        }
        let run = self.spawn_instance(false)?;
        let info = (run.instance_id, run.cr3);
        self.running = Some(run);
        Ok(info)
    }

    pub(in crate::ring3_core_services) fn stop_persistent(&mut self) -> (usize, usize) {
        self.persistent = false;
        let Some(run) = self.running.take() else {
            return (0, 0);
        };
        let old_id = run.instance_id;
        let out = run.proc.finish_driver_service(0, None, 0);
        if self.kind == CoreRing3ServiceKind::Qwen {
            let _ = GPU_SUBMITTER.lock().revoke_owner_instance(old_id);
        }
        self.sup
            .on_stopped(out.leaked_bytes, out.active_grants_after);
        (out.leaked_bytes, out.active_grants_after)
    }

    pub(in crate::ring3_core_services) fn status_view(&self) -> CoreServiceStatusView {
        let budget = self.kind.default_budget();
        let (cr3, bytes) = match self.running.as_ref() {
            Some(run) => (run.cr3, run.proc.bytes()),
            None => (self.sup.last_cr3, 0),
        };
        CoreServiceStatusView {
            kind: self.kind,
            state: self.sup.state,
            persistent: self.persistent,
            instance_id: self.sup.instance_id,
            cr3,
            cpl_verified: self.sup.cpl_verified,
            memory_limit: budget.memory_limit,
            bytes,
            peak_bytes: self.sup.peak_bytes,
            requests_served: self.sup.requests_served,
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
