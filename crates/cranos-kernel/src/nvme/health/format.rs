use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::storage_fs_hotpath::{
    NvmeControllerHealthRef, write_nvme_error_log_into, write_nvme_smart_alert_into,
    write_nvme_smart_and_gpt_into,
};

use super::super::state::nvme_disks;
use super::collect::ControllerHealth;

fn with_health_refs<R>(
    entries: &[ControllerHealth],
    f: impl FnOnce(&[NvmeControllerHealthRef<'_>]) -> R,
) -> R {
    if entries.len() <= 16 {
        let mut stack = [entries[0].as_ref(); 16];
        for (dst, c) in stack.iter_mut().zip(entries.iter()).skip(1) {
            *dst = c.as_ref();
        }
        f(&stack[..entries.len()])
    } else {
        let mut refs = Vec::with_capacity(entries.len());
        for c in entries {
            refs.push(c.as_ref());
        }
        f(&refs)
    }
}

/// Formats the NVMe SMART & Storage Audit section from a pre-fetched health snapshot and GPT text.
pub fn format_smart_and_gpt(entries: &[ControllerHealth], gpt: &str) -> String {
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let disk_count = nvme_disks().len();
    let mut out = String::with_capacity(96 + entries.len() * 256 + gpt.len());
    with_health_refs(entries, |refs| {
        write_nvme_smart_and_gpt_into(refs, disk_count, gpt, &mut out);
    });
    out
}

/// Formats concise prioritized SMART triage alerts from a pre-fetched health snapshot.
pub fn format_smart_alerts(entries: &[ControllerHealth]) -> Vec<String> {
    let mut alerts = Vec::with_capacity(entries.len());
    for c in entries {
        let mut line = String::with_capacity(112 + c.model().len());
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
    with_health_refs(entries, |refs| {
        write_nvme_error_log_into(refs, &mut out);
    });
    out
}
