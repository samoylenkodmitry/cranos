use alloc::rc::Rc;
use core::cell::RefCell;

use crate::fat32;
use crate::nvgpu::{self, GspInitJob};
use crate::read_later::Look;
use crate::ui::UiShared;

use super::probe::{CRASH_MARK_PATH, StartupPollContext};

pub(super) struct WaitingState {
    pub(super) desktop_ready_ns: u64,
    pub(super) image_probe_started: bool,
    pub(super) image_probe_look: Look<bool>,
    pub(super) image_available: Option<bool>,
    pub(super) crash_mark_checked: bool,
    pub(super) crash_mark_present: bool,
    pub(super) shared_service_failed: bool,
}

pub(super) struct SharedServiceWait {
    pub(super) desktop_ready_ns: u64,
    pub(super) crash_mark_checked: bool,
    pub(super) crash_mark_present: bool,
}

pub(super) enum AutoStartPhase {
    Waiting(WaitingState),
    StartingSharedService(SharedServiceWait),
    WritingCrashMark {
        look: Look<Result<(), &'static str>>,
        cancelled_reason: Option<&'static str>,
    },
    StartingGsp(GspInitJob),
    ClearingCrashMark(Look<Result<(), &'static str>>),
    Done(&'static str),
}

/// Cooperative main-loop controller for capability-based asynchronous GPU startup.
pub struct GspAutoStart {
    pub(super) phase: AutoStartPhase,
}

impl GspAutoStart {
    pub fn new(desktop_ready_ns: u64) -> Self {
        Self {
            phase: AutoStartPhase::Waiting(WaitingState {
                desktop_ready_ns,
                image_probe_started: false,
                image_probe_look: Look::new(),
                image_available: None,
                crash_mark_checked: false,
                crash_mark_present: false,
                shared_service_failed: false,
            }),
        }
    }

    /// Cancels any pending auto-start before hardware bring-up begins (e.g. when a user explicitly
    /// unloads the GPU).
    pub fn cancel_pending(&mut self, reason: &'static str) {
        match &mut self.phase {
            AutoStartPhase::Waiting(_) | AutoStartPhase::StartingSharedService(_) => {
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

    pub(super) fn begin_clear_crash_mark(&mut self, fallback_done: &'static str) {
        if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
            let mut look = Look::new();
            look.start(async move { fat32::wait_result(num).await });
            self.phase = AutoStartPhase::ClearingCrashMark(look);
        } else {
            self.phase = AutoStartPhase::Done(fallback_done);
        }
    }

    /// Advances asynchronous post-desktop GPU startup by one non-blocking desktop pass.
    /// Returns `true` if desktop UI GPU status changed and should redraw.
    #[allow(clippy::too_many_arguments)]
    pub fn poll(
        &mut self,
        core_volumes_ready: bool,
        startup_done: bool,
        user_unloaded: bool,
        model_loading: bool,
        boot_autostart_gpu_pending: bool,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        // Fast path for steady-state desktop frames: avoid moving the large AutoStartPhase enum
        // twice per tick once startup has reached its terminal Done state.
        if let AutoStartPhase::Done(reason) = self.phase {
            if matches!(reason, "previous_crash_mark" | "init_failed") && nvgpu::is_ready() {
                self.begin_clear_crash_mark(reason);
            }
            return false;
        }
        let ctx = StartupPollContext {
            core_volumes_ready,
            startup_done,
            user_unloaded,
            model_loading,
            boot_autostart_gpu_pending,
        };
        let phase = core::mem::replace(&mut self.phase, AutoStartPhase::Done("stopped"));
        match phase {
            AutoStartPhase::Done(reason) => {
                self.phase = AutoStartPhase::Done(reason);
                false
            }
            AutoStartPhase::Waiting(state) => self.poll_waiting(state, &ctx, shared),
            AutoStartPhase::StartingSharedService(state) => {
                self.poll_starting_shared_service(state, shared)
            }
            AutoStartPhase::WritingCrashMark {
                look,
                cancelled_reason,
            } => self.poll_writing_crash_mark(look, cancelled_reason, &ctx),
            AutoStartPhase::StartingGsp(job) => self.poll_starting_gsp(job, shared),
            AutoStartPhase::ClearingCrashMark(look) => self.poll_clearing_crash_mark(look),
        }
    }
}
