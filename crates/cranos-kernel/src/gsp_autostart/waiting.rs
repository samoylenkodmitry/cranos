use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::RefCell;

use cranos_runtime::gpu_startup_policy::{
    GpuStartupDecision, GpuStartupMode, evaluate_gpu_startup, select_gpu_startup_mode,
};

use crate::fat32;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::kprintln;
use crate::nvgpu;
use crate::power;
use crate::read_later::Look;
use crate::ui::UiShared;
use crate::vram_arbiter;

use super::controller::{AutoStartPhase, GspAutoStart, SharedServiceWait, WaitingState};
use super::probe::{
    CRASH_MARK_PATH, StartupPollContext, build_inputs, gpu_service_image_available,
    host_capabilities, probe_gpu_service_assets_later, set_gpu_service_image_available,
};

impl GspAutoStart {
    pub(super) fn poll_waiting(
        &mut self,
        mut state: WaitingState,
        ctx: &StartupPollContext,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        // Fast zero-I/O skip checks before probing storage.
        if !ctx.core_volumes_ready {
            let early = build_inputs(
                state.desktop_ready_ns,
                false,
                ctx,
                false,
                state.shared_service_failed,
            );
            match evaluate_gpu_startup(&early) {
                GpuStartupDecision::Skip(reason) => {
                    self.phase = AutoStartPhase::Done(reason);
                }
                _ => {
                    self.phase = AutoStartPhase::Waiting(state);
                }
            }
            return false;
        }

        // Skip disk probing completely on hypervisors or hosts without a supported GPU.
        if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
            vram_arbiter::set_startup_gpu_mode(GpuStartupMode::None);
            self.phase = AutoStartPhase::Done("no_supported_gpu");
            return false;
        }

        if state.image_available.is_none() {
            if let Some(cached) = gpu_service_image_available() {
                state.image_available = Some(cached);
            } else {
                if !state.image_probe_started {
                    state.image_probe_started = true;
                    state
                        .image_probe_look
                        .start(probe_gpu_service_assets_later());
                }
                if let Some(avail) = state.image_probe_look.poll() {
                    set_gpu_service_image_available(avail);
                    state.image_available = Some(avail);
                } else {
                    self.phase = AutoStartPhase::Waiting(state);
                    return false;
                }
            }
        }

        let avail = state.image_available.unwrap_or(false);
        let caps = host_capabilities(avail);
        let mode = select_gpu_startup_mode(&caps);
        vram_arbiter::set_startup_gpu_mode(mode);

        let need_native_path =
            !matches!(mode, GpuStartupMode::SharedGpuService) || state.shared_service_failed;
        if need_native_path && !state.crash_mark_checked && ctx.startup_done {
            state.crash_mark_checked = true;
            state.crash_mark_present =
                fat32::read_file(CRASH_MARK_PATH, 16).is_ok_and(|bytes| !bytes.is_empty());
            if state.crash_mark_present {
                kprintln!(
                    "[nvgpu] auto-start skipped: previous attempt left crash mark {}",
                    CRASH_MARK_PATH
                );
            }
        }

        let inputs = build_inputs(
            state.desktop_ready_ns,
            avail,
            ctx,
            state.crash_mark_present,
            state.shared_service_failed,
        );
        match evaluate_gpu_startup(&inputs) {
            GpuStartupDecision::Wait => {
                self.phase = AutoStartPhase::Waiting(state);
                false
            }
            GpuStartupDecision::Skip(reason) => {
                self.phase = AutoStartPhase::Done(reason);
                false
            }
            GpuStartupDecision::StartSharedGpuService => {
                if gpu_bridge::prewarm_service_if_idle() {
                    kprintln!(
                        "[gpu-startup] policy=shared_gpu_service (ram_mib={}) starting gpu-service asynchronously",
                        caps.total_ram_bytes >> 20
                    );
                    {
                        let mut s = shared.borrow_mut();
                        s.gpu_status = crate::effective_gpu_status(
                            crate::model_has_gpu(),
                            gpu_bridge::desktop_status(),
                        );
                        s.notify();
                    }
                    self.phase = AutoStartPhase::StartingSharedService(SharedServiceWait {
                        desktop_ready_ns: state.desktop_ready_ns,
                        crash_mark_checked: state.crash_mark_checked,
                        crash_mark_present: state.crash_mark_present,
                    });
                    true
                } else if matches!(
                    gpu_bridge::desktop_status(),
                    GpuStatus::Starting | GpuStatus::Venus(_)
                ) {
                    self.phase = AutoStartPhase::Done("shared_gpu_active");
                    false
                } else {
                    kprintln!(
                        "[gpu-startup] shared gpu-service prewarm unavailable; falling back to native GSP policy"
                    );
                    state.shared_service_failed = true;
                    self.phase = AutoStartPhase::Waiting(state);
                    false
                }
            }
            GpuStartupDecision::StartNativeGsp => {
                match fat32::replace_verified_later(CRASH_MARK_PATH, Arc::new(b"1\n".to_vec()), 64)
                {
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

    pub(super) fn poll_starting_shared_service(
        &mut self,
        state: SharedServiceWait,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        let status = gpu_bridge::desktop_status();
        match status {
            GpuStatus::Starting => {
                self.phase = AutoStartPhase::StartingSharedService(state);
                false
            }
            GpuStatus::Venus(_) => {
                kprintln!("[gpu-startup] shared gpu-service ready for Venus apps and offline LLM");
                {
                    let mut s = shared.borrow_mut();
                    s.gpu_status = crate::effective_gpu_status(crate::model_has_gpu(), status);
                    s.notify();
                }
                self.phase = AutoStartPhase::Done("shared_gpu_ready");
                true
            }
            GpuStatus::Native => {
                self.phase = AutoStartPhase::Done("already_active");
                false
            }
            GpuStatus::Stopping | GpuStatus::Quarantined => {
                self.phase = AutoStartPhase::Done("gpu_in_use");
                false
            }
            GpuStatus::Idle | GpuStatus::Failed => {
                kprintln!(
                    "[gpu-startup] shared gpu-service exited before ready; falling back to native GSP policy"
                );
                self.phase = AutoStartPhase::Waiting(WaitingState {
                    desktop_ready_ns: state.desktop_ready_ns,
                    image_probe_started: true,
                    image_probe_look: Look::new(),
                    image_available: gpu_service_image_available(),
                    crash_mark_checked: state.crash_mark_checked,
                    crash_mark_present: state.crash_mark_present,
                    shared_service_failed: true,
                });
                false
            }
        }
    }
}
