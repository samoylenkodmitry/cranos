//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::screen_share_portal`].

use alloc::format;
use alloc::string::String;

use cranos_runtime::screen_share_portal::{
    MAX_SHARE_GRANTS, SHARE_POLICY_VERSION, ScreenSharePolicyConfig, ScreenShareSelftestReport,
    run_selftest,
};
use serde_json::json;

use crate::sync::SpinMutex;
use crate::{lock_screen, vr_host};

struct KernelScreenShareState {
    policy: ScreenSharePolicyConfig,
    last_selftest: Option<ScreenShareSelftestReport>,
    queries: u64,
}

impl KernelScreenShareState {
    const fn new() -> Self {
        Self {
            policy: ScreenSharePolicyConfig {
                generation: 1,
                portal_enabled: true,
                allow_container_monitor_share: true,
                redact_sensitive_windows: true,
                blackout_on_lock_screen: true,
                max_share_fps: cranos_runtime::screen_share_portal::DEFAULT_MAX_SHARE_FPS,
                max_session_ttl_secs:
                    cranos_runtime::screen_share_portal::DEFAULT_MAX_SESSION_TTL_SECS,
                max_grants_per_requester:
                    cranos_runtime::screen_share_portal::DEFAULT_MAX_GRANTS_PER_REQUESTER,
            },
            last_selftest: None,
            queries: 0,
        }
    }
}

static SCREEN_SHARE_STATE: SpinMutex<KernelScreenShareState> =
    SpinMutex::new(KernelScreenShareState::new());

/// Returns live lock-screen/VR share status, portal security invariants, and `CRNSHR01` policy JSON
/// (`GET /desktop/screen-share/policy`).
pub fn policy_json() -> String {
    let lock_screen_active = lock_screen::is_locked();
    let vr_active = vr_host::is_busy();

    let (queries, cfg, last_selftest) = {
        let mut st = SCREEN_SHARE_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let selftest = st.last_selftest.as_ref().map(|r| {
            json!({
                "passed": r.passed,
                "owner_approval_and_sensitive_deny_verified": r.owner_approval_and_sensitive_deny_verified,
                "dynamic_mask_and_lock_blackout_verified": r.dynamic_mask_and_lock_blackout_verified,
                "close_auto_revoke_verified": r.close_auto_revoke_verified,
                "fps_quota_and_kill_switch_verified": r.fps_quota_and_kill_switch_verified,
                "codec_crc_verified": r.codec_crc_verified,
                "detail": r.detail,
            })
        });
        (st.queries, st.policy, selftest)
    };

    let out = json!({
        "ok": true,
        "queries": queries,
        "codec": {
            "magic": "CRNSHR01",
            "version": SHARE_POLICY_VERSION,
            "generation": cfg.generation,
        },
        "policy": {
            "portal_enabled": cfg.portal_enabled,
            "allow_container_monitor_share": cfg.allow_container_monitor_share,
            "redact_sensitive_windows": cfg.redact_sensitive_windows,
            "blackout_on_lock_screen": cfg.blackout_on_lock_screen,
            "max_share_fps": cfg.max_share_fps,
            "max_session_ttl_secs": cfg.max_session_ttl_secs,
            "max_grants_per_requester": cfg.max_grants_per_requester,
            "grant_table_capacity": MAX_SHARE_GRANTS,
        },
        "security_invariants": {
            "owner_approval_mandatory": true,
            "sensitive_window_direct_share_forbidden": true,
            "lock_screen_full_blackout_unconditional": true,
            "target_close_auto_revocation": true,
            "redaction_overflow_fail_closed_blackout": true,
        },
        "live_environment": {
            "lock_screen_active": lock_screen_active,
            "vr_streaming_active": vr_active,
            "all_shares_blacked_out": lock_screen_active,
        },
        "last_selftest": last_selftest,
    })
    .to_string();
    format!("{out}\n")
}

/// Runs the built-in screen-share portal security, vault masking, lock blackout, and `CRNSHR01`
/// self-test (`POST /desktop/screen-share/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut st = SCREEN_SHARE_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
