#![forbid(unsafe_code)]

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::notification_dnd_policy::{
    DND_POLICY_WIRE_BYTES, NotificationDndEngine, NotificationDndSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct NotificationDndKernelState {
    engine: Option<NotificationDndEngine>,
    last_selftest: Option<NotificationDndSelftestReport>,
    selftest_runs: u64,
}

impl NotificationDndKernelState {
    const fn new() -> Self {
        Self {
            engine: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn engine_mut(&mut self) -> &mut NotificationDndEngine {
        self.engine
            .get_or_insert_with(NotificationDndEngine::default)
    }
}

static DND_POLICY_STATE: SpinMutex<NotificationDndKernelState> =
    SpinMutex::new(NotificationDndKernelState::new());

fn selftest_json_obj(report: &NotificationDndSelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "vr_fullscreen_suppression_passed": report.vr_fullscreen_suppression_passed,
        "spoof_guard_passed": report.spoof_guard_passed,
        "redaction_passed": report.redaction_passed,
        "spam_coalesce_passed": report.spam_coalesce_passed,
        "privacy_guard_passed": report.privacy_guard_passed,
        "persistence_passed": report.persistence_passed,
    })
}

/// Returns active Focus / Do-Not-Disturb policy, anti-spam/inbox telemetry, and unforgeable
/// system-bar privacy indicator snapshot (`GET /desktop/dnd/policy`).
pub fn policy_json() -> String {
    let mut guard = DND_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let ctx = eng.context();
    let mode = eng.effective_mode();
    let priv_snap = eng.privacy().snapshot();
    let inbox = eng.inbox_summary();
    let quota = eng.quota_config();
    let muted_hashes: Vec<u64> = eng.muted_sender_hashes().to_vec();

    let out = serde_json::json!({
        "ok": true,
        "policy_wire_bytes": DND_POLICY_WIRE_BYTES,
        "effective_mode": mode.as_str(),
        "context": {
            "manual_mode": ctx.manual_mode.as_str(),
            "auto_dnd_on_vr_or_fullscreen": ctx.auto_dnd_on_vr_or_fullscreen,
            "vr_streaming_active": ctx.vr_streaming_active,
            "fullscreen_direct_scanout": ctx.fullscreen_direct_scanout,
            "screen_sharing_active": ctx.screen_sharing_active,
            "lock_screen_active": ctx.lock_screen_active,
            "redact_on_lock_screen": ctx.redact_on_lock_screen,
            "redact_on_presentation": ctx.redact_on_presentation,
            "redact_during_vr_mirror": ctx.redact_during_vr_mirror,
            "quiet_hours": {
                "enabled": ctx.quiet_hours.enabled,
                "start_minute_of_day": ctx.quiet_hours.start_minute_of_day,
                "end_minute_of_day": ctx.quiet_hours.end_minute_of_day,
            },
        },
        "quota": {
            "burst_tokens": quota.burst_tokens,
            "refill_interval_us": quota.refill_interval_us,
        },
        "muted_count": muted_hashes.len(),
        "inbox": {
            "count": inbox.count,
            "coalesced_updates": inbox.coalesced_updates,
            "evicted_oldest": inbox.evicted_oldest,
        },
        "privacy": {
            "camera_active": priv_snap.camera_active,
            "microphone_active": priv_snap.microphone_active,
            "screen_capture_active": priv_snap.screen_capture_active,
            "remote_vnc_active": priv_snap.remote_vnc_active,
            "vr_mirror_active": priv_snap.vr_mirror_active,
            "active_lease_count": priv_snap.active_lease_count,
            "unauthorized_clear_attempts": priv_snap.unauthorized_clear_attempts,
        },
        "counters": {
            "total_evaluated": eng.total_evaluated(),
            "shown_banners": eng.shown_banners(),
            "redacted_banners": eng.redacted_banners(),
            "queued_silently": eng.queued_silently(),
            "dropped_rate_limited": eng.dropped_rate_limited(),
            "suppressed_muted": eng.suppressed_muted(),
            "spoof_attempts_blocked": eng.spoof_attempts_blocked(),
            "critical_hardware_delivered": eng.critical_hardware_delivered(),
        },
        "selftest_runs": selftest_runs,
        "last_selftest": last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs deterministic Focus/DND, spoofing guard, anti-spam, privacy indicator, and `CRNDND01`
/// verification (`POST /desktop/dnd/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let report_obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = DND_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": report_obj,
        })
    )
}
