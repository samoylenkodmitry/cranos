use alloc::{collections::VecDeque, string::String, sync::Arc, vec::Vec};
use core::sync::atomic::AtomicU64;

use cranos_runtime::driver_sdk::{DriverManifest, MAX_INSTALLED_DRIVERS};
use cranos_runtime::driver_service::{MAX_DRIVER_SERVICES, ServiceReply, ServiceRunState};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_max_driver_services_err, format_usb_iface_claimed_err,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    find_retired_reply_shared, retire_replies_shared,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;

use super::service::ManagedService;
use super::types::BootServiceTarget;

const MAX_RETIRED_REPLIES: usize = 64;

pub(in crate::driver_service) fn validate_can_start(
    sup: &ServiceSupervisor,
    name: &str,
) -> Result<(), String> {
    if let Some(existing) = sup.service(name) {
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

pub(in crate::driver_service) struct ServiceSupervisor {
    pub(in crate::driver_service) services: Vec<ManagedService>,
    pub(in crate::driver_service) boot_queue: VecDeque<BootServiceTarget>,
    retired_replies: VecDeque<(Arc<str>, ServiceReply)>,
    pub(in crate::driver_service) hex_scratch: Vec<u8>,
    pub(in crate::driver_service) due_scratch: Vec<usize>,
    pub(in crate::driver_service) teardown_scratch: Vec<ServiceReply>,
    pub(in crate::driver_service) rr_cursor: usize,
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

    pub(in crate::driver_service) fn find_service_idx(&self, name: &str) -> Result<usize, usize> {
        self.services
            .binary_search_by(|s| s.name.as_str().cmp(name))
    }

    pub(in crate::driver_service) fn service(&self, name: &str) -> Option<&ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&self.services[idx])
    }

    pub(in crate::driver_service) fn service_mut(
        &mut self,
        name: &str,
    ) -> Option<&mut ManagedService> {
        let idx = self.find_service_idx(name).ok()?;
        Some(&mut self.services[idx])
    }

    pub(in crate::driver_service) fn service_or_insert_mut(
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

    pub(in crate::driver_service) fn retire_replies(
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

    pub(in crate::driver_service) fn find_retired_reply(
        &self,
        name: &str,
        req_id: u64,
    ) -> Option<&ServiceReply> {
        find_retired_reply_shared(&self.retired_replies, name, |r| r.req_id == req_id)
    }

    pub(in crate::driver_service) fn prune_inactive_history(
        &mut self,
        preserve_name: Option<&str>,
    ) {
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

    pub(in crate::driver_service) fn active_or_reserved_count(
        &self,
        exclude_name: Option<&str>,
    ) -> usize {
        self.services
            .iter()
            .filter(|s| {
                exclude_name != Some(s.name.as_str())
                    && (s.running.is_some() || s.policy.state == ServiceRunState::Backoff)
            })
            .count()
    }

    pub(in crate::driver_service) fn check_usb_free(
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

    pub(in crate::driver_service) fn running_count(&self) -> usize {
        self.services.iter().filter(|s| s.running.is_some()).count()
    }
}

static SERVICES: std::sync::Mutex<ServiceSupervisor> =
    std::sync::Mutex::new(ServiceSupervisor::new());
pub(in crate::driver_service) static NEXT_SERVICE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
pub(in crate::driver_service) static NEXT_SERVICE_REQ_ID: AtomicU64 = AtomicU64::new(1);

pub(in crate::driver_service) fn supervisor() -> std::sync::MutexGuard<'static, ServiceSupervisor> {
    SERVICES.lock().unwrap_or_else(|e| e.into_inner())
}
