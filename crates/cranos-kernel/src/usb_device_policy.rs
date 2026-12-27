//! Kernel status and selftest endpoints for the USB BadUSB authorization, camera/microphone
//! privacy kill-switch, and container passthrough lease policy (`GET /usb/policy/status` and
//! `POST /usb/policy/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_policy_tail_hotpath::{
    write_usb_policy_selftest_json, write_usb_policy_status_json,
};
use cranos_runtime::usb_device_policy::{UsbPolicySelftestSummary, run_selftest};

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
    let report = *USB_POLICY_REPORT.lock();
    let mut out = String::with_capacity(512);
    write_usb_policy_status_json(&mut out, report.selftest_runs, report.last_summary);
    out
}

// Runs [`cranos_runtime::usb_device_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /usb/policy/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = USB_POLICY_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(256);
    write_usb_policy_selftest_json(&mut out, runs, summary);
    Ok(out)
}
