//! Delayed native GSP auto-start with ESP crash-mark protection (`#415` point 128).
//!
//! Brings up the bare-metal TU106M GSP driver a few seconds after the desktop becomes interactive
//! so the card drops into cool idle P8 without taking AP cores or guest RAM. Writes a durable
//! readback-verified crash mark (`/esp/EFI/cranos/GSP.TRY`) before touching hardware and removes
//! it on success; if a previous start crashed or failed, subsequent boots skip auto-start cleanly.

use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::RefCell;

use cranos_runtime::model_load::{
    GspAutoStartDecision, GspAutoStartInputs, evaluate_gsp_autostart,
};

use crate::cpu;
use crate::fat32;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::kprintln;
use crate::nvgpu::{self, GspInitJob};
use crate::power;
use crate::read_later::Look;
use crate::ui::UiShared;
use crate::vr_host;

/// ESP crash-mark path written before auto-start touches GSP hardware and removed on success.
pub const CRASH_MARK_PATH: &str = "/esp/EFI/cranos/GSP.TRY";

enum AutoStartPhase {
    Waiting {
        desktop_ready_ns: u64,
        crash_mark_checked: bool,
        crash_mark_present: bool,
    },
    WritingCrashMark {
        look: Look<Result<(), &'static str>>,
        cancelled_reason: Option<&'static str>,
    },
    StartingGsp(GspInitJob),
    ClearingCrashMark(Look<Result<(), &'static str>>),
    Done(&'static str),
}

/// Cooperative main-loop controller for delayed idle native GSP bring-up.
pub struct GspAutoStart {
    phase: AutoStartPhase,
}

impl GspAutoStart {
    pub fn new(desktop_ready_ns: u64) -> Self {
        Self {
            phase: AutoStartPhase::Waiting {
                desktop_ready_ns,
                crash_mark_checked: false,
                crash_mark_present: false,
            },
        }
    }

    /// Cancels any pending auto-start before hardware bring-up begins (e.g. when a user explicitly
    /// unloads the GPU or opens a graphics service / model).
    pub fn cancel_pending(&mut self, reason: &'static str) {
        match &mut self.phase {
            AutoStartPhase::Waiting { .. } => {
                self.phase = AutoStartPhase::Done(reason);
            }
            AutoStartPhase::WritingCrashMark {
                cancelled_reason, ..
            } => {
                // Keep polling the ESP write so we remove GSP.TRY once it lands instead of
                // leaving a false crash mark for the next boot.
                if cancelled_reason.is_none() {
                    *cancelled_reason = Some(reason);
                }
            }
            AutoStartPhase::StartingGsp(_)
            | AutoStartPhase::ClearingCrashMark(_)
            | AutoStartPhase::Done(_) => {}
        }
    }

    /// Advances delayed native GSP auto-start by one non-blocking desktop pass.
    /// Returns `true` if desktop UI GPU status changed and should redraw.
    #[allow(clippy::too_many_arguments)]
    pub fn poll(
        &mut self,
        startup_done: bool,
        user_unloaded: bool,
        model_loading: bool,
        boot_autostart_gpu_pending: bool,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        let phase = core::mem::replace(&mut self.phase, AutoStartPhase::Done("stopped"));
        match phase {
            AutoStartPhase::Done(reason) => {
                if matches!(reason, "previous_crash_mark" | "init_failed") && nvgpu::is_ready() {
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut look = Look::new();
                        look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(look);
                        return false;
                    }
                }
                self.phase = AutoStartPhase::Done(reason);
                false
            }
            AutoStartPhase::Waiting {
                desktop_ready_ns,
                mut crash_mark_checked,
                mut crash_mark_present,
            } => {
                if !crash_mark_checked && startup_done {
                    crash_mark_checked = true;
                    crash_mark_present = fat32::read_file(CRASH_MARK_PATH, 16)
                        .is_ok_and(|bytes| !bytes.is_empty());
                    if crash_mark_present {
                        kprintln!(
                            "[nvgpu] auto-start skipped: previous attempt left crash mark {}",
                            CRASH_MARK_PATH
                        );
                    }
                }
                let inputs = build_inputs(
                    desktop_ready_ns,
                    startup_done,
                    user_unloaded,
                    model_loading,
                    boot_autostart_gpu_pending,
                    crash_mark_present,
                );
                match evaluate_gsp_autostart(&inputs) {
                    GspAutoStartDecision::Wait => {
                        self.phase = AutoStartPhase::Waiting {
                            desktop_ready_ns,
                            crash_mark_checked,
                            crash_mark_present,
                        };
                        false
                    }
                    GspAutoStartDecision::Skip(reason) => {
                        self.phase = AutoStartPhase::Done(reason);
                        false
                    }
                    GspAutoStartDecision::Start => {
                        match fat32::replace_verified_later(
                            CRASH_MARK_PATH,
                            Arc::new(b"1\n".to_vec()),
                            64,
                        ) {
                            Ok(num) => {
                                let mut look = Look::new();
                                look.start(async move { fat32::wait_result(num).await });
                                self.phase = AutoStartPhase::WritingCrashMark {
                                    look,
                                    cancelled_reason: None,
                                };
                            }
                            Err(err) => {
                                kprintln!(
                                    "[nvgpu] auto-start skipped: could not arm crash mark {}: {}",
                                    CRASH_MARK_PATH,
                                    err
                                );
                                self.phase = AutoStartPhase::Done("crash_mark_write_failed");
                            }
                        }
                        false
                    }
                }
            }
            AutoStartPhase::WritingCrashMark {
                mut look,
                cancelled_reason,
            } => {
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
                    self.phase = AutoStartPhase::Done(
                        cancelled_reason.unwrap_or("crash_mark_write_failed"),
                    );
                    return false;
                }
                if let Some(reason) = cancelled_reason {
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut clear_look = Look::new();
                        clear_look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                    } else {
                        self.phase = AutoStartPhase::Done(reason);
                    }
                    return false;
                }
                // Re-check live preconditions before touching GPU hardware in case a graphics
                // program or model load started during the ESP flush.
                let inputs = build_inputs(
                    0,
                    true,
                    user_unloaded,
                    model_loading,
                    boot_autostart_gpu_pending,
                    false,
                );
                match evaluate_gsp_autostart(&inputs) {
                    GspAutoStartDecision::Start => {
                        kprintln!("[nvgpu] auto-starting native GSP at rest for idle P8");
                        let job = GspInitJob::start();
                        self.phase = AutoStartPhase::StartingGsp(job);
                    }
                    GspAutoStartDecision::Skip(_) | GspAutoStartDecision::Wait => {
                        // Never touched GPU hardware; remove the armed mark cleanly.
                        if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                            let mut clear_look = Look::new();
                            clear_look.start(async move { fat32::wait_result(num).await });
                            self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                        } else {
                            self.phase = AutoStartPhase::Done("preempted");
                        }
                    }
                }
                false
            }
            AutoStartPhase::StartingGsp(mut job) => {
                let preempted = !matches!(
                    gpu_bridge::desktop_status(),
                    GpuStatus::Idle | GpuStatus::Failed
                ) || iommu::is_gpu_assigned()
                    || vr_host::is_busy();
                if preempted && job.cancel_if_not_touching_hw() {
                    kprintln!(
                        "[nvgpu] auto-start cancelled before hardware touch (graphics service starting)"
                    );
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut clear_look = Look::new();
                        clear_look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                    } else {
                        self.phase = AutoStartPhase::Done("preempted");
                    }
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
                            s.gpu_status =
                                crate::effective_gpu_status(true, gpu_bridge::desktop_status());
                            s.notify();
                        }
                        if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                            let mut clear_look = Look::new();
                            clear_look.start(async move { fat32::wait_result(num).await });
                            self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                        } else {
                            self.phase = AutoStartPhase::Done("ready");
                        }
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
            AutoStartPhase::ClearingCrashMark(mut look) => {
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
    }
}

fn build_inputs(
    desktop_ready_ns: u64,
    startup_done: bool,
    user_unloaded: bool,
    model_loading: bool,
    boot_autostart_gpu_pending: bool,
    crash_mark_present: bool,
) -> GspAutoStartInputs {
    let now = cpu::now_nanos();
    let gpu_status = gpu_bridge::desktop_status();
    let gpu_service_or_direct_active =
        !matches!(gpu_status, GpuStatus::Idle | GpuStatus::Failed);
    GspAutoStartInputs {
        elapsed_since_interactive_ns: now.saturating_sub(desktop_ready_ns),
        startup_done,
        has_supported_gpu: nvgpu::has_supported_gpu(),
        is_hypervisor: power::snapshot().is_hypervisor,
        gsp_ready_or_initializing: nvgpu::is_ready() || nvgpu::is_initializing(),
        user_unloaded,
        iommu_assigned_or_quarantined: iommu::is_gpu_assigned() || iommu::is_quarantined(),
        gpu_service_or_direct_active,
        vr_active: vr_host::is_busy(),
        model_loading,
        boot_autostart_gpu_pending,
        crash_mark_present,
    }
}
