// Kernel status and selftest endpoints for the unified system media-session broker,
// hardware media-key router, and audio-focus arbiter (`GET /media/sessions/status` and
// `POST /media/sessions/selftest`, #274 / #279 / #1).

use alloc::string::String;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    append_media_session_selftest_json_into, append_media_session_status_json_into,
};
use cranos_runtime::media_session_policy::{MediaBroker, MediaSessionSelftestReport, run_selftest};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct MediaSessionKernelState {
    runs: u64,
    last_report: Option<MediaSessionSelftestReport>,
}

static MEDIA_SESSION_STATE: SpinMutex<MediaSessionKernelState> =
    SpinMutex::new(MediaSessionKernelState {
        runs: 0,
        last_report: None,
    });

// Returns read-only live broker policy snapshot for `GET /media/sessions/status`.
pub(crate) fn status_json() -> String {
    let mut broker = MediaBroker::new();
    let locked = crate::lock_screen::is_locked();
    let _ = broker.on_lock_screen(locked);
    let snap = broker.snapshot();
    let vr_attached = crate::vr_runtime::is_connected();

    let (runs, last_report) = {
        let guard = MEDIA_SESSION_STATE.lock();
        (guard.runs, guard.last_report)
    };

    let mut out = String::with_capacity(512);
    append_media_session_status_json_into(&mut out, &snap, vr_attached, runs, last_report.as_ref());
    out
}

// Runs `cranos_runtime::media_session_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let runs = {
        let mut guard = MEDIA_SESSION_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let mut out = String::with_capacity(176);
    append_media_session_selftest_json_into(&mut out, &report, Some(runs), true);
    if ok { Ok(out) } else { Err(out) }
}
