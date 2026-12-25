//! Kernel status and selftest endpoints for the USB BadUSB authorization, camera/microphone
//! privacy kill-switch, and container passthrough lease policy (`GET /usb/policy/status` and
//! `POST /usb/policy/selftest`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::usb_device_policy::{
    MAX_ACTIVE_LEASES, MAX_TRUSTED_DEVICES, MAX_USB_DEVICES, UsbDeviceClass,
    UsbPolicySelftestSummary, run_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct UsbPolicyKernelReport {
    selftest_runs: u64,
    last_summary: Option<UsbPolicySelftestSummary>,
}

static USB_POLICY_REPORT: SpinMutex<UsbPolicyKernelReport> =
    SpinMutex::new(UsbPolicyKernelReport {
        selftest_runs: 0,
        last_summary: None,
    });

// Returns read-only JSON summary of USB policy classes, bounds, lock/privacy enforcement,
// and the latest recorded `POST /usb/policy/selftest` telemetry.
pub(crate) fn status_json() -> String {
    let classes: Vec<String> = UsbDeviceClass::ALL
        .iter()
        .map(|c| {
            format!(
                "{{\"class\":\"{}\",\"host_exclusive\":{},\"revocable_on_lock\":{}}}",
                c.as_str(),
                c.is_host_exclusive(),
                c.revocable_on_lock(),
            )
        })
        .collect();
    let report = *USB_POLICY_REPORT.lock();
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"badusb_quarantined_count\":{},\"prelock_preserved_count\":{},\"lease_contention_blocked\":{},\"host_exclusive_blocked\":{},\"privacy_revocations\":{},\"ledger_checks\":{}}}",
            report.selftest_runs,
            s.badusb_quarantined_count,
            s.prelock_preserved_count,
            s.lease_contention_blocked,
            s.host_exclusive_blocked,
            s.privacy_revocations,
            s.ledger_checks,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"ledger_format\":\"CRNUSB01\",\"lock_guard\":\"block_all_new\",\"zero_hotpath_allocations\":true,\"bounds\":{{\"max_usb_devices\":{},\"max_trusted_devices\":{},\"max_active_leases\":{}}},\"classes\":[{}],\"selftest\":{}}}\n",
        MAX_USB_DEVICES,
        MAX_TRUSTED_DEVICES,
        MAX_ACTIVE_LEASES,
        classes.join(","),
        selftest_json,
    )
}

// Runs [`cranos_runtime::usb_device_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /usb/policy/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = USB_POLICY_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"badusb_quarantined_count\":{},\"prelock_preserved_count\":{},\"lease_contention_blocked\":{},\"host_exclusive_blocked\":{},\"privacy_revocations\":{},\"ledger_checks\":{}}}\n",
        runs,
        summary.badusb_quarantined_count,
        summary.prelock_preserved_count,
        summary.lease_contention_blocked,
        summary.host_exclusive_blocked,
        summary.privacy_revocations,
        summary.ledger_checks,
    ))
}
