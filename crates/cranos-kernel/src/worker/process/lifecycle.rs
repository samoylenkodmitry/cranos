use alloc::string::String;

use cranos_runtime::driver_sdk::GrantTable;
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::service_ipc::AuthorizedTlsHttp;
use cranos_runtime::worker::Workspace;

use crate::process;

use super::types::{DriverRunOutcome, HeadlessProcess, ServiceStepOutcome, WorkerOutcome};

impl HeadlessProcess {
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

    pub(in crate::worker) fn take_pending_tls(
        &mut self,
    ) -> Option<(AuthorizedTlsHttp, u64, usize)> {
        self.pending_tls.take()
    }

    pub(in crate::worker) fn write_user_reply(&mut self, out_ptr: u64, bytes: &[u8]) -> bool {
        self.space.write_user(out_ptr, bytes)
    }

    pub(in crate::worker) fn complete_pending_tls(&mut self, ret: i64) {
        self.context.set_syscall_return(ret);
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes() + self.child.as_ref().map_or(0, |c| c.process.bytes())
    }

    pub(in crate::worker) fn finish(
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

    pub(in crate::worker) fn finish_driver(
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
}
