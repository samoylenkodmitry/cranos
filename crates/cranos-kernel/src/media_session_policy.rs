// Kernel status and selftest endpoints for the unified system media-session broker,
// hardware media-key router, and audio-focus arbiter (`GET /media/sessions/status` and
// `POST /media/sessions/selftest`, #274 / #279 / #1).

use alloc::{format, string::String};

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

    let guard = MEDIA_SESSION_STATE.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"screen_locked\":{},\"vr_attached\":{},\"total_sessions\":{},\"active_sessions\":{},\"pause_on_output_unplug\":{},\"pause_on_lock\":{},\"redact_metadata_on_lock\":{},\"auto_resume_after_transient_call\":{},\"exclusive_media_focus\":{},\"transient_duck_pct\":{},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        snap.screen_locked,
        vr_attached,
        snap.total_sessions,
        snap.active_sessions,
        snap.policy.pause_on_output_unplug,
        snap.policy.pause_on_lock,
        snap.policy.redact_metadata_on_lock,
        snap.policy.auto_resume_after_transient_call,
        snap.policy.exclusive_media_focus,
        snap.policy.transient_duck_pct,
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::media_session_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = MEDIA_SESSION_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    };
    if ok { Ok(with_runs) } else { Err(with_runs) }
}
