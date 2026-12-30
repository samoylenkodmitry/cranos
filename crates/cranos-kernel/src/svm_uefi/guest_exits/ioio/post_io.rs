use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_warm_reset_limit_err_into;
use cranos_runtime::win_platform::WarmResetOutcome;

use crate::cpu;
use crate::svm_uefi::api::{Boot, Guest, Role, Slice, UEFI_PENDING_TOAST_ERR, UEFI_STOP_REQ};
use crate::svm_uefi::platform::record_fatal_cow_stop;

impl Guest<'_> {
    pub(super) fn finish_ioio(&mut self, b: &mut Boot) -> Result<Option<Slice>, String> {
        let exec = &mut *b.exec;
        if let Some(source) = exec.legacy.take_reset_request() {
            let stop_req = UEFI_STOP_REQ.load(Ordering::Acquire);
            let fatal_cow = self.disk.fatal_cow_reject();
            let timed_out = self.deadline_ns.is_some_and(|dl| cpu::now_nanos() >= dl);
            match self
                .warm_resets
                .decide(source, stop_req, fatal_cow.is_some(), timed_out)
            {
                WarmResetOutcome::StopRequested => {
                    b.shutdown_reason = String::from("stopped by user");
                    return Ok(Some(Slice::Ended));
                }
                WarmResetOutcome::FatalCow => {
                    if let Some(reject) = fatal_cow {
                        let (reason, diag) =
                            record_fatal_cow_stop(self.overlay_id, reject, &self.disk);
                        b.shutdown_reason = reason;
                        self.last_error = diag;
                    } else {
                        b.shutdown_reason = String::from("cow_overlay_full");
                    }
                    return Ok(Some(Slice::Ended));
                }
                WarmResetOutcome::TimedOut => {
                    b.shutdown_reason = String::from("timeout");
                    return Ok(Some(Slice::Ended));
                }
                WarmResetOutcome::ResetInPlace { .. } => {
                    b.reset_req = Some(source);
                    return Ok(Some(Slice::Ended));
                }
                WarmResetOutcome::LimitReached { limit, source } => {
                    write_uefi_warm_reset_limit_err_into(
                        &mut self.last_error,
                        limit,
                        source.as_str(),
                    );
                    if self.cfg.role != Role::Programs {
                        *UEFI_PENDING_TOAST_ERR.lock() = Some(self.last_error.clone());
                    }
                    b.shutdown_reason = String::from("warm_reset_limit");
                    return Ok(Some(Slice::Ended));
                }
            }
        }
        if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
            && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
        {
            b.apics.from_ioapic(deliv);
        }
        if exec.acpi_pm.shutdown_requested {
            b.shutdown_reason = String::from("ACPI S5 shutdown");
            return Ok(Some(Slice::Ended));
        }
        Ok(None)
    }
}
