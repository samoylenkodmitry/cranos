use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::gpu_startup_policy::{GpuStartupDecision, evaluate_gpu_startup};

use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::kprintln;
use crate::nvgpu::GspInitJob;
use crate::read_later::Look;
use crate::ui::UiShared;
use crate::vr_host;

use super::controller::{AutoStartPhase, GspAutoStart};
use super::probe::{
    CRASH_MARK_PATH, StartupPollContext, build_inputs, gpu_service_image_available,
};

impl GspAutoStart {
    pub(super) fn poll_writing_crash_mark(
        &mut self,
        mut look: Look<Result<(), &'static str>>,
        cancelled_reason: Option<&'static str>,
        ctx: &StartupPollContext,
    ) -> bool {
        let Some(res) = look.poll() else {
            self.phase = AutoStartPhase::WritingCrashMark {
                look,
                cancelled_reason,
            };
            return false;
        };
        if let Err(err) = res {
            kprintln!(
                "[nvgpu] auto-start skipped: crash mark write failed ({}): {}",
                CRASH_MARK_PATH,
                err
            );
            self.phase =
                AutoStartPhase::Done(cancelled_reason.unwrap_or("crash_mark_write_failed"));
            return false;
        }
        if let Some(reason) = cancelled_reason {
            self.begin_clear_crash_mark(reason);
            return false;
        }
        // Re-check live preconditions before touching GPU hardware in case a graphics
        // program or model load started during the ESP flush.
        let avail = gpu_service_image_available().unwrap_or(false);
        let recheck_ctx = StartupPollContext {
            core_volumes_ready: true,
            startup_done: true,
            user_unloaded: ctx.user_unloaded,
            model_loading: ctx.model_loading,
            boot_autostart_gpu_pending: ctx.boot_autostart_gpu_pending,
        };
        let inputs = build_inputs(0, avail, &recheck_ctx, false, true);
        match evaluate_gpu_startup(&inputs) {
            GpuStartupDecision::StartNativeGsp => {
                kprintln!("[nvgpu] auto-starting native GSP at rest for idle P8");
                let job = GspInitJob::start();
                self.phase = AutoStartPhase::StartingGsp(job);
            }
            GpuStartupDecision::StartSharedGpuService
            | GpuStartupDecision::Skip(_)
            | GpuStartupDecision::Wait => {
                // Never touched GPU hardware; remove the armed mark cleanly.
                self.begin_clear_crash_mark("preempted");
            }
        }
        false
    }

    pub(super) fn poll_starting_gsp(
        &mut self,
        mut job: GspInitJob,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        let preempted = !matches!(
            gpu_bridge::desktop_status(),
            GpuStatus::Idle | GpuStatus::Failed
        ) || iommu::is_gpu_assigned()
            || vr_host::is_busy();
        if preempted && job.cancel_if_not_touching_hw() {
            kprintln!(
                "[nvgpu] auto-start cancelled before hardware touch (graphics service starting)"
            );
            self.begin_clear_crash_mark("preempted");
            return false;
        }
        let Some(res) = job.poll() else {
            self.phase = AutoStartPhase::StartingGsp(job);
            return false;
        };
        match res {
            Ok(msg) => {
                #[cfg(feature = "wgpu-custom")]
                crate::wgpu_custom::reset_gr_fault();
                kprintln!("[nvgpu] auto-start ready: {}", msg);
                {
                    let mut s = shared.borrow_mut();
                    s.gpu_ready = true;
                    s.gpu_status = crate::effective_gpu_status(true, gpu_bridge::desktop_status());
                    s.notify();
                }
                self.begin_clear_crash_mark("ready");
                true
            }
            Err(err) => {
                // Leave crash mark on disk so subsequent boots skip auto-start cleanly.
                kprintln!("[nvgpu] auto-start failed (crash mark retained): {}", err);
                self.phase = AutoStartPhase::Done("init_failed");
                false
            }
        }
    }

    pub(super) fn poll_clearing_crash_mark(
        &mut self,
        mut look: Look<Result<(), &'static str>>,
    ) -> bool {
        if let Some(res) = look.poll() {
            if let Err(err) = res {
                kprintln!(
                    "[nvgpu] warn: could not remove crash mark {}: {}",
                    CRASH_MARK_PATH,
                    err
                );
            }
            self.phase = AutoStartPhase::Done("ready");
        } else {
            self.phase = AutoStartPhase::ClearingCrashMark(look);
        }
        false
    }
}
