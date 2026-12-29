use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    append_nvme_ctrl_banner_into, write_nvme_self_test_started_into,
};
use cranos_runtime::storage_fs_hotpath::{
    NvmeControllerHealthRef, write_nvme_error_log_entries_into, write_nvme_error_log_into,
    write_nvme_self_test_log_body_into, write_nvme_smart_alert_into, write_nvme_smart_and_gpt_into,
};

use super::background;
use super::controller::NvmeController;
use super::partitions::gpt_report;
use super::queue::NvmeCmd;
use super::state::{nvme_ctrls, nvme_ctrls_mut, nvme_disks};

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
    fn as_ref(&self) -> NvmeControllerHealthRef<'_> {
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
}

// Reads one controller-level NVMe Admin `Get Log Page` directly into `dst` without heap
// allocation after preparing the queue.
fn read_sync_admin_log_into(c: &mut NvmeController, lid: u8, dst: &mut [u8]) -> bool {
    let len = dst.len();
    if !c.admin_ready() || !(4..=4096).contains(&len) || !len.is_multiple_of(4) {
        return false;
    }
    unsafe {
        core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, len);
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x02; // Admin Get Log Page
        cmd.nsid = 0xFFFF_FFFF;
        cmd.prp1 = c.admin_buf_phys;
        cmd.cdw10 = (((len / 4 - 1) as u32) << 16) | lid as u32;
        if c.admin_q.submit_and_wait(cmd, 2_000).is_ok() {
            dst.copy_from_slice(core::slice::from_raw_parts(
                c.admin_buf_phys as *const u8,
                len,
            ));
            true
        } else {
            false
        }
    }
}

// Reads one controller-level NVMe Admin `Get Log Page` synchronously after preparing the queue.
fn read_sync_admin_log(c: &mut NvmeController, lid: u8, len: usize) -> Option<Vec<u8>> {
    if len <= 1024 {
        let mut stack = [0u8; 1024];
        if read_sync_admin_log_into(c, lid, &mut stack[..len]) {
            return Some(stack[..len].to_vec());
        }
        return None;
    }
    let mut out = vec![0u8; len];
    if read_sync_admin_log_into(c, lid, &mut out) {
        Some(out)
    } else {
        None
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

/// Formats the NVMe SMART & Storage Audit section from a pre-fetched health snapshot and GPT text.
pub fn format_smart_and_gpt(entries: &[ControllerHealth], gpt: &str) -> String {
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let disk_count = nvme_disks().len();
    let mut out = String::with_capacity(96 + entries.len() * 256 + gpt.len());
    if entries.len() <= 16 {
        let mut stack = [entries[0].as_ref(); 16];
        for (dst, c) in stack.iter_mut().zip(entries.iter()).skip(1) {
            *dst = c.as_ref();
        }
        write_nvme_smart_and_gpt_into(&stack[..entries.len()], disk_count, gpt, &mut out);
    } else {
        let mut refs = Vec::with_capacity(entries.len());
        for c in entries {
            refs.push(c.as_ref());
        }
        write_nvme_smart_and_gpt_into(&refs, disk_count, gpt, &mut out);
    }
    out
}

/// Formats concise prioritized SMART triage alerts from a pre-fetched health snapshot.
pub fn format_smart_alerts(entries: &[ControllerHealth]) -> Vec<String> {
    let mut alerts = Vec::with_capacity(entries.len());
    for c in entries {
        let mut line = String::with_capacity(112 + c.model.len());
        write_nvme_smart_alert_into(&c.as_ref(), &mut line);
        alerts.push(line);
    }
    alerts
}

/// Formats NVMe Admin Log Page `0x01` (Error Information Log) from a pre-fetched health snapshot.
pub fn format_error_log(entries: &[ControllerHealth]) -> String {
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + entries.len() * 192);
    if entries.len() <= 16 {
        let mut stack = [entries[0].as_ref(); 16];
        for (dst, c) in stack.iter_mut().zip(entries.iter()).skip(1) {
            *dst = c.as_ref();
        }
        write_nvme_error_log_into(&stack[..entries.len()], &mut out);
    } else {
        let mut refs = Vec::with_capacity(entries.len());
        for c in entries {
            refs.push(c.as_ref());
        }
        write_nvme_error_log_into(&refs, &mut out);
    }
    out
}

/// Sends NVMe Admin Command `0x02` (`Get Log Page`, LID `0x02` SMART / Health Information)
/// directly to every NVMe controller and reads GPT partition tables across all namespaces.
pub fn smart_and_gpt_report() -> String {
    let health = collect_health(false, None);
    if health.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let gpt = gpt_report();
    format_smart_and_gpt(&health, &gpt)
}

/// Reads NVMe Admin Log Page `0x01` (Error Information Log) across one or all controllers,
/// decoding exact failing LBAs, command IDs, namespaces, and NVMe status codes.
pub fn error_log_report(ctrl_filter: Option<usize>) -> String {
    let ctrls = nvme_ctrls_mut();
    if ctrls.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + ctrls.len() * 192);
    out.push_str("NVMe Error Information Log (Admin Log Page 0x01):\n");
    let mut raw = [0u8; 1024];
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        if c.prepare_sync_admin().is_err() {
            continue;
        }
        append_nvme_ctrl_banner_into(ci, &c.model, &mut out);
        if read_sync_admin_log_into(c, 0x01, &mut raw) {
            write_nvme_error_log_entries_into(&raw, &mut out);
        } else {
            out.push_str("    error log page 0x01 unavailable\n");
        }
    }
    out
}

/// Triggers an NVMe Admin `Device Self-Test` command (`0x14`, Short=1 or Extended=2).
pub fn run_device_self_test(ctrl_idx: usize, extended: bool) -> Result<String, &'static str> {
    let ctrls = nvme_ctrls_mut();
    let c = ctrls
        .get_mut(ctrl_idx)
        .ok_or("invalid NVMe controller index")?;
    c.prepare_sync_admin()?;
    let mut cmd = NvmeCmd::ZERO;
    cmd.cdw0 = 0x14; // Device Self-Test
    cmd.nsid = 0xFFFF_FFFF;
    cmd.cdw10 = if extended { 2 } else { 1 };
    c.admin_q.submit_and_wait(cmd, 3_000)?;
    let mut msg = String::with_capacity(68 + c.model.len());
    write_nvme_self_test_started_into(extended, ctrl_idx, &c.model, &mut msg);
    Ok(msg)
}

/// Reads NVMe Admin Log Page `0x06` (Device Self-Test Log) for one or all controllers.
pub fn self_test_log_report(ctrl_filter: Option<usize>) -> String {
    let ctrls = nvme_ctrls_mut();
    if ctrls.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + ctrls.len() * 192);
    out.push_str("NVMe Device Self-Test Log (Admin Log Page 0x06):\n");
    let mut b = [0u8; 564];
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        // Device Self-Test Log is 564 bytes (141 dwords -> NUMDL = 140)
        if c.prepare_sync_admin().is_err() {
            continue;
        }
        append_nvme_ctrl_banner_into(ci, &c.model, &mut out);
        if !read_sync_admin_log_into(c, 0x06, &mut b) {
            out.push_str("    self-test log page 0x06 unsupported or unavailable\n");
            continue;
        }
        write_nvme_self_test_log_body_into(&b, &mut out);
    }
    out
}
