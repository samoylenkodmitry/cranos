use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::storage_fs_hotpath::NvmeControllerHealthRef;

use super::super::background;
use super::super::state::{nvme_ctrls, nvme_ctrls_mut};
use super::admin_log::{read_sync_admin_log, read_sync_admin_log_into};

/// Health and error-log snapshot for one NVMe controller, shared by sync and async triage paths.
pub struct ControllerHealth {
    index: usize,
    pci_loc: (u8, u8, u8),
    model: String,
    firmware: String,
    serial: String,
    unavailable_state: Option<(&'static str, bool)>,
    smart: Option<[u8; 512]>,
    error_log: Option<Vec<u8>>,
}

impl ControllerHealth {
    pub(super) fn as_ref(&self) -> NvmeControllerHealthRef<'_> {
        NvmeControllerHealthRef {
            index: self.index,
            pci_loc: self.pci_loc,
            model: &self.model,
            firmware: &self.firmware,
            serial: &self.serial,
            unavailable_state: self.unavailable_state,
            smart: self.smart.as_ref(),
            error_log: self.error_log.as_deref(),
        }
    }

    pub(super) fn model(&self) -> &str {
        &self.model
    }
}

/// Collects NVMe SMART (`LID 0x02`) and optionally Error Information Log (`LID 0x01`) synchronously.
pub fn collect_health(
    include_error_log: bool,
    ctrl_filter: Option<usize>,
) -> Vec<ControllerHealth> {
    let ctrls = nvme_ctrls_mut();
    let cap = if ctrl_filter.is_some() {
        1
    } else {
        ctrls.len()
    };
    let mut entries = Vec::with_capacity(cap);
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        if c.prepare_sync_admin().is_err() {
            entries.push(ControllerHealth {
                index: ci,
                pci_loc: c.pci_loc,
                model: c.model.clone(),
                firmware: c.firmware.clone(),
                serial: c.serial.clone(),
                unavailable_state: Some((c.recovery.health().label(), c.recovery.is_ready())),
                smart: None,
                error_log: None,
            });
            continue;
        }
        let mut smart_buf = [0u8; 512];
        let smart = read_sync_admin_log_into(c, 0x02, &mut smart_buf).then_some(smart_buf);
        let error_log = if include_error_log {
            read_sync_admin_log(c, 0x01, 1024)
        } else {
            None
        };
        entries.push(ControllerHealth {
            index: ci,
            pci_loc: c.pci_loc,
            model: c.model.clone(),
            firmware: c.firmware.clone(),
            serial: c.serial.clone(),
            unavailable_state: None,
            smart,
            error_log,
        });
    }
    entries
}

/// Collects NVMe SMART (`LID 0x02`) and Error Information Log (`LID 0x01`) across all controllers
/// cooperatively without blocking the desktop core.
pub async fn health_later() -> Vec<ControllerHealth> {
    let count = nvme_ctrls().len();
    let mut entries = Vec::with_capacity(count);
    for ci in 0..count {
        let (pci_loc, model, firmware, serial, ready_now, state_label, can_try) = {
            let ctrls = nvme_ctrls_mut();
            let Some(c) = ctrls.get_mut(ci) else {
                continue;
            };
            let ready = c.recovery.is_ready();
            let can_try = ready
                && !c.is_recovering()
                && (c.background.has_admin() || c.admin_q.prepare().is_ok());
            (
                c.pci_loc,
                c.model.clone(),
                c.firmware.clone(),
                c.serial.clone(),
                ready,
                c.recovery.health().label(),
                can_try,
            )
        };
        if !can_try {
            entries.push(ControllerHealth {
                index: ci,
                pci_loc,
                model,
                firmware,
                serial,
                unavailable_state: Some((state_label, ready_now)),
                smart: None,
                error_log: None,
            });
            continue;
        }
        let smart = background::admin_log(ci, 0x02, 512)
            .await
            .ok()
            .and_then(|bytes| <[u8; 512]>::try_from(bytes).ok());
        let error_log = background::admin_log(ci, 0x01, 1024).await.ok();
        entries.push(ControllerHealth {
            index: ci,
            pci_loc,
            model,
            firmware,
            serial,
            unavailable_state: None,
            smart,
            error_log,
        });
    }
    entries
}
