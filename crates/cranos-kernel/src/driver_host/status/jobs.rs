use alloc::string::String;

use cranos_runtime::ui_apps_drvhost_hotpath::{
    DriverJobDoneView, push_driver_receipt_json_into, write_driver_job_done_json_into,
    write_driver_job_running_json_into, write_driver_job_unknown_json_into,
};

use crate::driver_host::state::{HOST, driver_slot};
use crate::process;

pub fn job_status_json(id: u64) -> String {
    let slot = driver_slot();
    let Some(ticket) = slot.lookup(id) else {
        let mut out = String::with_capacity(96);
        write_driver_job_unknown_json_into(&mut out, process::allocated());
        return out;
    };
    let Some(report) = ticket.result() else {
        let mut out = String::with_capacity(112);
        write_driver_job_running_json_into(
            &mut out,
            id,
            slot.polls,
            slot.longest_ns / 1000,
            process::allocated(),
        );
        return out;
    };
    let mut out = String::with_capacity(
        768 + report.name.len()
            + report.elf_sha256.len()
            + report.stdout.len()
            + report.stderr.len()
            + report.error.as_deref().map_or(0, str::len),
    );
    write_driver_job_done_json_into(
        &mut out,
        &DriverJobDoneView {
            id,
            cancelled: report.cancelled,
            passed: report.passed,
            name: &report.name,
            revision: report.revision,
            elf_sha256: &report.elf_sha256,
            exit_code: report.exit_code,
            fault_vector: report.fault_vector,
            fault_rip: report.fault_rip,
            granted_ops: report.granted_ops,
            unauthorized_attempts: report.unauthorized_attempts,
            total_revoked: report.total_revoked,
            active_grants_after: report.active_grants_after,
            leaked_bytes: report.leaked_bytes,
            fault_rounds_completed: report.fault_rounds_completed,
            crash_recoveries: report.crash_recoveries,
            sim_resets: report.sim_resets,
            iommu_had_domain: report.iommu_had_domain,
            iommu_evt_count: report.iommu_evt_count,
            iommu_io_page_fault: report.iommu_io_page_fault,
            iommu_quarantined: report.iommu_quarantined,
            iommu_ram_reusable: report.iommu_ram_reusable,
            iommu_cmd_restored: report.iommu_cmd_restored,
            iommu_flr_attempted: report.iommu_flr_attempted,
            iommu_flr_ok: report.iommu_flr_ok,
            stdout: &report.stdout,
            stderr: &report.stderr,
            error: report.error.as_deref(),
            cpu_ns: report.cpu_ns,
            syscalls: report.syscalls,
            peak_bytes: report.peak_bytes,
            allocated_bytes: process::allocated(),
        },
    );
    out
}

pub fn receipts_json() -> String {
    let host = HOST.lock();
    let receipts = host.registry.receipts();
    let mut out = String::with_capacity(32 + receipts.len() * 192);
    out.push_str("{\"ok\":true,\"receipts\":[");
    for (i, r) in receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_driver_receipt_json_into(&mut out, r);
    }
    out.push_str("]}\n");
    out
}
