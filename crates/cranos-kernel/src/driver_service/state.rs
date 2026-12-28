use alloc::{collections::VecDeque, string::String, sync::Arc, vec::Vec};
use core::sync::atomic::AtomicU64;

use cranos_runtime::driver_sdk::{DriverManifest, MAX_INSTALLED_DRIVERS};
use cranos_runtime::driver_service::{
    MAX_DRIVER_SERVICES, MAX_SERVICE_RESTARTS, SVC_MAX_COMPLETED_REPLIES, ServiceChannel,
    ServiceReply, ServiceRestartPolicy, ServiceRunState,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_max_driver_services_err, format_usb_iface_claimed_err,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    find_retired_reply_shared, retire_replies_shared,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::worker::Workspace;

use crate::driver_host::UsbInterfaceQuiesceGuard;
use crate::worker::{DriverRunOutcome, HeadlessProcess};

pub(super) const SERVICE_SLICE_MS: u64 = 1;
pub(super) const SERVICE_IDLE_POLL_NS: u64 = 10_000_000; // 100 Hz background hardware poll when idle
pub(super) const SERVICE_STARTUP_BURST_SLICES: u32 = 8;
const MAX_RETIRED_REPLIES: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct BootServiceTarget {
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) elf_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ServiceTeardownSnapshot {
    pub(super) exit_code: i32,
    pub(super) fault_vector: Option<u64>,
    pub(super) granted_ops: u64,
    pub(super) unauthorized_attempts: u64,
    pub(super) total_revoked: u64,
    pub(super) active_grants_after: usize,
    pub(super) leaked_bytes: usize,
    pub(super) iommu_had_domain: bool,
    pub(super) iommu_evt_count: u32,
    pub(super) iommu_io_page_fault: bool,
    pub(super) iommu_quarantined: bool,
    pub(super) iommu_ram_reusable: bool,
    pub(super) iommu_flr_attempted: usize,
    pub(super) iommu_flr_ok: bool,
}

impl ServiceTeardownSnapshot {
    pub(super) fn from_outcome(out: &DriverRunOutcome) -> Self {
        Self {
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            leaked_bytes: out.leaked_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
        }
    }

    pub(super) fn hardware_quarantined(&self) -> bool {
        self.iommu_quarantined
            || self.iommu_io_page_fault
            || self.iommu_evt_count > 0
            || (self.iommu_had_domain && !self.iommu_ram_reusable)
    }
}

pub(super) struct RunningService {
    pub(super) instance_id: u64,
    pub(super) proc: HeadlessProcess,
    pub(super) workspace: Workspace,
    pub(super) usb_quiesce: UsbInterfaceQuiesceGuard,
    pub(super) pinned_usb: Vec<(u64, u8)>,
    pub(super) idle_yielded: bool,
    pub(super) last_step_ns: u64,
    pub(super) startup_slices: u32,
}

pub(super) struct ManagedService {
    pub(super) name: String,
    pub(super) revision: u32,
    pub(super) elf_sha256: [u8; 32],
    pub(super) args: Vec<String>,
    pub(super) policy: ServiceRestartPolicy,
    pub(super) running: Option<RunningService>,
    pub(super) last_instance_id: u64,
    pub(super) total_requests_handled: u64,
    pub(super) last_error: Option<String>,
    pub(super) last_teardown: ServiceTeardownSnapshot,
    pub(super) archived_replies: VecDeque<ServiceReply>,
    pub(super) watchdog_ns: u64,
    pub(super) auto_rollback: bool,
    pub(super) in_flight_started: Option<(u64, u64)>,
}

impl ManagedService {
    pub(super) fn new(manifest: &DriverManifest, args: Vec<String>) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            args,
            policy: ServiceRestartPolicy::new(MAX_SERVICE_RESTARTS),
            running: None,
            last_instance_id: 0,
            total_requests_handled: 0,
            last_error: None,
            last_teardown: ServiceTeardownSnapshot::default(),
            archived_replies: VecDeque::new(),
            watchdog_ns: 0,
            auto_rollback: false,
            in_flight_started: None,
        }
    }

    fn push_archived_reply(&mut self, reply: ServiceReply) {
        while self.archived_replies.len() >= SVC_MAX_COMPLETED_REPLIES {
            let _ = self.archived_replies.pop_front();
        }
        self.archived_replies.push_back(reply);
    }

    pub(super) fn find_reply(&self, req_id: u64) -> Option<&ServiceReply> {
        if let Some(ref run) = self.running
            && let Some(ch) = run.proc.service_ipc()
            && let Some(rep) = ch.peek_reply(req_id)
        {
            return Some(rep);
        }
        self.archived_replies
            .iter()
            .rev()
            .find(|r| r.req_id == req_id)
    }

    pub(super) fn is_req_pending(&self, req_id: u64) -> bool {
        self.running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .is_some_and(|ch| ch.is_pending(req_id))
    }

    pub(super) fn current_requests_handled(&self) -> u64 {
        let live = self
            .running
            .as_ref()
            .and_then(|r| r.proc.service_ipc())
            .map_or(0, ServiceChannel::requests_handled);
        self.total_requests_handled.saturating_add(live)
    }

    // Unconditionally aborts IPC callers, revokes every capability grant, tears down
    // PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page before returning.
    pub(super) fn teardown_running(
        &mut self,
        exit_code: i32,
        fault_vector: Option<u64>,
        fault_rip: u64,
        abort_reason: &str,
        scratch: &mut Vec<ServiceReply>,
    ) -> Option<ServiceTeardownSnapshot> {
        let mut run = self.running.take()?;
        let forced_mid_op = run
            .proc
            .service_ipc()
            .is_some_and(|ch| ch.in_flight_id().is_some());
        if let Some(ch) = run.proc.service_ipc_mut() {
            self.total_requests_handled = self
                .total_requests_handled
                .saturating_add(ch.requests_handled());
            scratch.clear();
            ch.abort_all_into(abort_reason, scratch);
            ch.drain_completed_into(scratch);
            for rep in scratch.drain(..) {
                self.push_archived_reply(rep);
            }
        }
        let effective_exit = if exit_code == 0 && fault_vector.is_none() && forced_mid_op {
            -1
        } else {
            exit_code
        };
        let outcome = run
            .proc
            .finish_driver_service(effective_exit, fault_vector, fault_rip);
        drop(run.usb_quiesce);
        let snap = ServiceTeardownSnapshot::from_outcome(&outcome);
        self.last_teardown = snap;
        Some(snap)
    }
}

pub(super) fn validate_can_start(sup: &ServiceSupervisor, name: &str) -> Result<(), String> {
    if let Some(existing) = sup.get_service(name) {
        if existing.running.is_some() {
            return Err(join3("driver service '", name, "' is already running"));
        }
        if existing.policy.state == ServiceRunState::Quarantined {
            return Err(join3(
                "driver service '",
                name,
                "' is hardware-quarantined until reboot",
            ));
        }
    }
    if sup.active_or_reserved_count(Some(name)) >= MAX_DRIVER_SERVICES {
        return Err(format_max_driver_services_err(MAX_DRIVER_SERVICES));
    }
    Ok(())
}

pub(super) struct ServiceSupervisor {
    pub(super) services: Vec<ManagedService>,
    pub(super) boot_queue: VecDeque<BootServiceTarget>,
    retired_replies: VecDeque<(Arc<str>, ServiceReply)>,
    pub(super) hex_scratch: Vec<u8>,
    pub(super) due_scratch: Vec<usize>,
    pub(super) teardown_scratch: Vec<ServiceReply>,
    pub(super) rr_cursor: usize,
}

impl ServiceSupervisor {
    const fn new() -> Self {
        Self {
            services: Vec::new(),
            boot_queue: VecDeque::new(),
            retired_replies: VecDeque::new(),
            hex_scratch: Vec::new(),
            due_scratch: Vec::new(),
            teardown_scratch: Vec::new(),
            rr_cursor: 0,
        }
    }

    pub(super) fn find_service_idx(&self, name: &str) -> Result<usize, usize> {
        self.services
            .binary_search_by(|s| s.name.as_str().cmp(name))
    }

    pub(super) fn get_service(&self, name: &str) -> Option<&ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&self.services[idx])
    }

    pub(super) fn get_service_mut(&mut self, name: &str) -> Option<&mut ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&mut self.services[idx])
    }

    pub(super) fn get_or_insert_service_mut(
        &mut self,
        manifest: &DriverManifest,
    ) -> &mut ManagedService {
        match self.find_service_idx(&manifest.name) {
            Ok(idx) => &mut self.services[idx],
            Err(pos) => {
                self.services
                    .insert(pos, ManagedService::new(manifest, Vec::new()));
                &mut self.services[pos]
            }
        }
    }

    pub(super) fn retire_replies(
        &mut self,
        name: &str,
        replies: impl IntoIterator<Item = ServiceReply>,
    ) {
        retire_replies_shared(
            &mut self.retired_replies,
            MAX_RETIRED_REPLIES,
            name,
            replies,
        );
    }

    pub(super) fn find_retired_reply(&self, name: &str, req_id: u64) -> Option<&ServiceReply> {
        find_retired_reply_shared(&self.retired_replies, name, |r| r.req_id == req_id)
    }

    pub(super) fn prune_inactive_history(&mut self, preserve_name: Option<&str>) {
        while self.services.len() >= MAX_INSTALLED_DRIVERS {
            let evict_idx = self.services.iter().position(|s| {
                preserve_name != Some(s.name.as_str())
                    && s.running.is_none()
                    && matches!(
                        s.policy.state,
                        ServiceRunState::Stopped | ServiceRunState::Faulted
                    )
            });
            let Some(idx) = evict_idx else {
                break;
            };
            let old = self.services.remove(idx);
            self.retire_replies(&old.name, old.archived_replies);
        }
    }

    pub(super) fn active_or_reserved_count(&self, exclude_name: Option<&str>) -> usize {
        self.services
            .iter()
            .filter(|s| {
                exclude_name != Some(s.name.as_str())
                    && (s.running.is_some() || s.policy.state == ServiceRunState::Backoff)
            })
            .count()
    }

    pub(super) fn check_usb_free(
        &self,
        requested: &[(u64, u8)],
        exclude_service: Option<&str>,
    ) -> Result<(), String> {
        for svc in &self.services {
            if exclude_service == Some(svc.name.as_str()) {
                continue;
            }
            let Some(ref run) = svc.running else {
                continue;
            };
            for &(inst, iface) in requested {
                if run.pinned_usb.contains(&(inst, iface)) {
                    return Err(format_usb_iface_claimed_err(inst, iface, Some(&svc.name)));
                }
            }
        }
        Ok(())
    }

    pub(super) fn running_count(&self) -> usize {
        self.services.iter().filter(|s| s.running.is_some()).count()
    }
}

static SERVICES: std::sync::Mutex<ServiceSupervisor> =
    std::sync::Mutex::new(ServiceSupervisor::new());
pub(super) static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static NEXT_SERVICE_REQ_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn supervisor() -> std::sync::MutexGuard<'static, ServiceSupervisor> {
    SERVICES.lock().unwrap_or_else(|e| e.into_inner())
}
