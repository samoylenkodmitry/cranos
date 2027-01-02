use alloc::string::String;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    append_nvme_ctrl_banner_into, write_nvme_self_test_started_into,
};
use cranos_runtime::storage_fs_hotpath::{
    write_nvme_error_log_entries_into, write_nvme_self_test_log_body_into,
};

use super::super::partitions::gpt_report;
use super::super::queue::NvmeCmd;
use super::super::state::nvme_ctrls_mut;
use super::admin_log::read_sync_admin_log_into;
use super::collect::collect_health;
use super::format::format_smart_and_gpt;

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
