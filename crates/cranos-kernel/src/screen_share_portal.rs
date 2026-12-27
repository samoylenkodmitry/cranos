//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::screen_share_portal`].

use alloc::string::String;

use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::{
    ScreenSharePolicyJsonView, write_screen_share_policy_json_line_into,
};
use cranos_runtime::screen_share_portal::{
    MAX_SHARE_GRANTS, SHARE_POLICY_VERSION, ScreenSharePolicyConfig, ScreenShareSelftestReport,
    run_selftest,
};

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
    let vr_streaming_active = vr_host::is_busy();

    let (queries, cfg, last_selftest, detail_len) = {
        let mut st = SCREEN_SHARE_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let dl = st.last_selftest.as_ref().map_or(0, |r| r.detail.len());
        (st.queries, st.policy, st.last_selftest.clone(), dl)
    };

    let view = ScreenSharePolicyJsonView {
        queries,
        generation: cfg.generation,
        share_policy_version: SHARE_POLICY_VERSION,
        portal_enabled: cfg.portal_enabled,
        allow_container_monitor_share: cfg.allow_container_monitor_share,
        redact_sensitive_windows: cfg.redact_sensitive_windows,
        blackout_on_lock_screen: cfg.blackout_on_lock_screen,
        max_share_fps: cfg.max_share_fps,
        max_session_ttl_secs: cfg.max_session_ttl_secs,
        max_grants_per_requester: cfg.max_grants_per_requester,
        grant_table_capacity: MAX_SHARE_GRANTS,
        lock_screen_active,
        vr_streaming_active,
        last_selftest: last_selftest.as_ref(),
    };
    let mut out = String::with_capacity(960 + detail_len);
    write_screen_share_policy_json_line_into(&view, &mut out);
    out
}

/// Runs the built-in screen-share portal security, vault masking, lock blackout, and `CRNSHR01`
/// self-test (`POST /desktop/screen-share/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(280 + report.detail.len());
    report.write_json_into(&mut body);
    body.push('\n');
    {
        let mut st = SCREEN_SHARE_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
