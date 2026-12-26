use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::remote_access_policy::{
    AccessRequest, AccessScope, AccessScopeMask, AuthDecision, AuthDenyReason, AuthGrant,
    BackoffConfig, Ipv4Addr, Ipv4Cidr, PolicySnapshot, REMOTE_ACCESS_POLICY_MAGIC,
    RemoteAccessConfig, RemoteAccessError, RemoteAccessMode, RemoteAccessPolicyEngine,
    RemotePolicyCodecError, RemoteServiceKind, TokenDigest, ct_eq_32, decode_policy,
    decode_policy_or_default, encode_policy, hash_token_sha256, run_selftest,
};

struct CountingAlloc;

static TRACKED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static TRACKED_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn modes_scoped_least_privilege_and_dual_token_rotation() {
    let lan_a = Ipv4Addr::new(192, 168, 50, 10);
    let lan_b = Ipv4Addr::new(192, 168, 50, 20);
    let wan_peer = Ipv4Addr::new(198, 51, 100, 77);

    let owner_secret_v1 = b"cranos-owner-super-secret-v1";
    let owner_secret_v2 = b"cranos-owner-super-secret-v2";
    let ro_secret = b"cranos-readonly-telemetry-token";
    let vnc_view_secret = b"cranos-vnc-view-only-token";

    let tok_v1 = hash_token_sha256(owner_secret_v1).unwrap();
    let tok_v2 = hash_token_sha256(owner_secret_v2).unwrap();
    let tok_ro = hash_token_sha256(ro_secret).unwrap();
    let tok_view = hash_token_sha256(vnc_view_secret).unwrap();

    assert!(ct_eq_32(tok_v1.as_bytes(), tok_v1.as_bytes()));
    assert!(!ct_eq_32(tok_v1.as_bytes(), tok_v2.as_bytes()));
    assert_eq!(hash_token_sha256(b""), Err(RemoteAccessError::EmptyToken));
    assert_eq!(
        TokenDigest::from_bytes([0u8; 32]),
        Err(RemoteAccessError::ZeroTokenDigest)
    );

    // 1. OpenLanLab allows unlocked LAN peers without tokens, but denies WAN peers & respects VNC toggle.
    let mut engine = RemoteAccessPolicyEngine::new(RemoteAccessConfig::open_lan_lab()).unwrap();
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: None,
            },
            1_000,
        ),
        AuthDecision::Allow(AuthGrant {
            token_id: None,
            via_grace_token: false,
            ..
        })
    ));
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: wan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: None,
            },
            1_001,
        ),
        AuthDecision::Deny(AuthDenyReason::SubnetDenied)
    );

    // Disabling VNC immediately denies VNC/KVM and revokes active VNC sessions.
    let vnc_sess = engine
        .open_session(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncViewOnly,
                token_digest: None,
            },
            1_010,
        )
        .expect("open lab VNC session");
    engine.set_vnc_enabled(false);
    assert_eq!(
        engine.touch_session(vnc_sess, 1_020),
        Err(RemoteAccessError::SessionInvalidOrExpired)
    );
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncViewOnly,
                token_digest: None,
            },
            1_025,
        ),
        AuthDecision::Deny(AuthDenyReason::ServiceDisabled)
    );
    engine.set_vnc_enabled(true);

    // 2. TokenRequiredLan enforces tokens and strict least-privilege scopes.
    engine.set_mode(RemoteAccessMode::TokenRequiredLan);
    let r1 = engine
        .rotate_token(
            tok_v1,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            2_000,
        )
        .unwrap();
    assert_eq!(r1.rotation_count, 1);
    assert_eq!(
        engine.rotate_token(
            tok_v1,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            5_000,
            2_001,
        ),
        Err(RemoteAccessError::TokenReuseDenied)
    );

    let ro_id = engine
        .install_scoped_token(
            tok_ro,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            2_000,
        )
        .unwrap();
    let _view_id = engine
        .install_scoped_token(
            tok_view,
            AccessScopeMask::from_scope(AccessScope::VncViewOnly),
            None,
            2_000,
        )
        .unwrap();

    // ReadOnlyTelemetry cannot escalate to PowerAndBoot, ContainerControl, or VncInputControl.
    for forbidden in [
        AccessScope::VncViewOnly,
        AccessScope::VncInputControl,
        AccessScope::ContainerControl,
        AccessScope::PowerAndBoot,
        AccessScope::FullOwnerAdmin,
    ] {
        assert_eq!(
            engine.authorize_request(
                &AccessRequest {
                    peer: lan_a,
                    service: RemoteServiceKind::HttpApi,
                    required_scope: forbidden,
                    token_digest: Some(tok_ro),
                },
                2_100,
            ),
            AuthDecision::Deny(AuthDenyReason::InsufficientScope)
        );
    }
    // VncViewOnly can observe VNC, cannot inject input.
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncViewOnly,
                token_digest: Some(tok_view),
            },
            2_105,
        ),
        AuthDecision::Allow(_)
    ));
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(tok_view),
            },
            2_106,
        ),
        AuthDecision::Deny(AuthDenyReason::InsufficientScope)
    );

    // 3. StrictAllowlistAndToken rejects unlisted LAN peers even with a valid owner token!
    engine
        .add_allowlist_cidr(Ipv4Cidr::new(lan_a, 32).unwrap())
        .unwrap();
    engine.set_mode(RemoteAccessMode::StrictAllowlistAndToken);
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_b,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v1),
            },
            2_200,
        ),
        AuthDecision::Deny(AuthDenyReason::SubnetDenied)
    );
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v1),
            },
            2_201,
        ),
        AuthDecision::Allow(_)
    ));

    // 4. Zero-downtime dual-token rotation + grace expiry + immediate revocation.
    let r2 = engine
        .rotate_token(
            tok_v2,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            30_000,
            10_000,
        )
        .unwrap();
    assert_eq!(r2.previous_token_id, Some(r1.new_token_id));
    assert_eq!(r2.grace_expires_at_ms, Some(40_000));

    // Both old (grace) and new (active) succeed through 39_999 ms.
    let grace_sess = engine
        .open_session(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v1),
            },
            39_999,
        )
        .expect("old token valid during grace");
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v2),
            },
            39_999,
        ),
        AuthDecision::Allow(AuthGrant {
            via_grace_token: false,
            ..
        })
    ));

    // At exact expiry deadline (40_000 ms), old token fails closed AND its session expires!
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v1),
            },
            40_000,
        ),
        AuthDecision::Deny(AuthDenyReason::TokenExpired)
    );
    assert_eq!(
        engine.touch_session(grace_sess, 40_000),
        Err(RemoteAccessError::SessionInvalidOrExpired)
    );

    // Rotate again and test immediate `revoke_previous_token()` before grace deadline.
    let tok_v3 = hash_token_sha256(b"cranos-owner-super-secret-v3").unwrap();
    engine
        .rotate_token(
            tok_v3,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            60_000,
            50_000,
        )
        .unwrap();
    assert!(engine.revoke_previous_token());
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_v2),
            },
            50_010,
        ),
        AuthDecision::Deny(AuthDenyReason::InvalidToken)
    );

    // Revoking secondary token immediately terminates sessions bound to it.
    let ro_sess = engine
        .open_session(
            &AccessRequest {
                peer: lan_a,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(tok_ro),
            },
            50_020,
        )
        .unwrap();
    assert!(engine.revoke_token_by_id(ro_id));
    assert_eq!(
        engine.touch_session(ro_sess, 50_021),
        Err(RemoteAccessError::SessionInvalidOrExpired)
    );
}

#[test]
fn per_peer_exponential_backoff_and_lock_screen_privacy_curtain() {
    let mut cfg = RemoteAccessConfig::default();
    cfg.vnc_enabled = true;
    cfg.backoff = BackoffConfig {
        max_failed_attempts: 3,
        base_backoff_ms: 2_000,
        max_backoff_ms: 300_000,
    };
    let mut engine = RemoteAccessPolicyEngine::new(cfg).unwrap();

    let admin_tok = hash_token_sha256(b"owner-admin-secret").unwrap();
    let ro_tok = hash_token_sha256(b"telemetry-ro-secret").unwrap();
    let container_tok = hash_token_sha256(b"container-ctl-secret").unwrap();
    let wrong_tok = hash_token_sha256(b"wrong-password-guess").unwrap();

    engine
        .rotate_token(
            admin_tok,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            1_000,
        )
        .unwrap();
    engine
        .install_scoped_token(
            ro_tok,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            1_000,
        )
        .unwrap();
    engine
        .install_scoped_token(
            container_tok,
            AccessScopeMask::from_scope(AccessScope::ContainerControl),
            None,
            1_000,
        )
        .unwrap();

    let attacker = Ipv4Addr::new(192, 168, 1, 99);
    let honest = Ipv4Addr::new(192, 168, 1, 10);

    // 3 failed attempts trigger 2_000 ms backoff; 4th triggers 4_000 ms; 5th triggers 8_000 ms.
    let mut t = 10_000u64;
    for _ in 0..3 {
        assert_eq!(
            engine.authorize_request(
                &AccessRequest {
                    peer: attacker,
                    service: RemoteServiceKind::HttpApi,
                    required_scope: AccessScope::FullOwnerAdmin,
                    token_digest: Some(wrong_tok),
                },
                t,
            ),
            AuthDecision::Deny(AuthDenyReason::InvalidToken)
        );
        t += 10;
    }
    // Now attacker is locked out for 2_000 ms (until 10_020 + 2_000 = 12_020 ms).
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: attacker,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok),
            },
            11_020,
        ),
        AuthDecision::Deny(AuthDenyReason::PeerBackoffActive {
            retry_after_ms: 1_000,
        })
    );

    // Distinct honest LAN peer is NEVER blocked while attacker is in backoff!
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok),
            },
            11_020,
        ),
        AuthDecision::Allow(_)
    ));

    // After backoff expires, another bad attempt doubles lockout to 4_000 ms.
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: attacker,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(wrong_tok),
            },
            12_020,
        ),
        AuthDecision::Deny(AuthDenyReason::InvalidToken)
    );
    assert_eq!(
        engine.backoff().remaining_lockout_ms(attacker, 12_020),
        Some(4_000)
    );

    // Next bad attempt after 4_000 ms doubles to 8_000 ms.
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: attacker,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(wrong_tok),
            },
            16_020,
        ),
        AuthDecision::Deny(AuthDenyReason::InvalidToken)
    );
    assert_eq!(
        engine.backoff().remaining_lockout_ms(attacker, 16_020),
        Some(8_000)
    );

    // Lock-screen privacy curtain: active VNC session gets auto-revoked on lock!
    let vnc_sess = engine
        .open_session(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(admin_tok),
            },
            30_000,
        )
        .unwrap();
    let revoked = engine.set_lock_screen_active(true);
    assert_eq!(revoked, 1);
    assert_eq!(
        engine.touch_session(vnc_sess, 30_005),
        Err(RemoteAccessError::SessionInvalidOrExpired)
    );

    // While locked: VNC, KVM, and non-admin ContainerControl are denied with DesktopLocked.
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(admin_tok),
            },
            30_010,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::KvmStream,
                required_scope: AccessScope::VncViewOnly,
                token_digest: Some(admin_tok),
            },
            30_011,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ContainerControl,
                token_digest: Some(container_tok),
            },
            30_012,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );

    // Even in OpenLanLab mode, unauthenticated access is blocked when locked!
    engine.set_mode(RemoteAccessMode::OpenLanLab);
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncViewOnly,
                token_digest: None,
            },
            30_015,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );
    assert_eq!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: None,
            },
            30_016,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );

    // Valid FullOwnerAdmin and ReadOnlyTelemetry tokens STILL survive headless management/health checks!
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok),
            },
            30_020,
        ),
        AuthDecision::Allow(_)
    ));
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::PowerAndBoot,
                token_digest: Some(admin_tok),
            },
            30_021,
        ),
        AuthDecision::Allow(_)
    ));
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(ro_tok),
            },
            30_022,
        ),
        AuthDecision::Allow(_)
    ));

    // Unlocking restores interactive VNC access cleanly.
    engine.set_lock_screen_active(false);
    assert!(matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: honest,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(admin_tok),
            },
            30_030,
        ),
        AuthDecision::Allow(_)
    ));
}

#[test]
fn hot_path_zero_allocations_over_2000_authorizations() {
    let mut cfg = RemoteAccessConfig::default();
    cfg.vnc_enabled = true;
    cfg.add_allowlist_cidr(Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, 0), 24).unwrap())
        .unwrap();
    let mut engine = RemoteAccessPolicyEngine::new(cfg).unwrap();

    let tok_admin = hash_token_sha256(b"hot-path-admin-token").unwrap();
    let tok_ro = hash_token_sha256(b"hot-path-ro-token").unwrap();
    let tok_bad = hash_token_sha256(b"hot-path-bad-token").unwrap();
    engine
        .rotate_token(
            tok_admin,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            1_000,
        )
        .unwrap();
    engine
        .install_scoped_token(
            tok_ro,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            1_000,
        )
        .unwrap();

    // Touch thread-local storage before activating strict zero-allocation tracking.
    TRACK_THIS_THREAD.with(|active| active.set(false));
    let before_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst);
    let before_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst);

    TRACK_THIS_THREAD.with(|active| active.set(true));
    let mut allowed = 0u32;
    let mut denied = 0u32;
    for i in 0u32..2_000 {
        let req = match i % 4 {
            0 => AccessRequest {
                peer: Ipv4Addr::new(192, 168, 50, ((i % 200) + 1) as u8),
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(tok_admin),
            },
            1 => AccessRequest {
                peer: Ipv4Addr::new(192, 168, 50, ((i % 200) + 1) as u8),
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(tok_ro),
            },
            2 => AccessRequest {
                peer: Ipv4Addr::new(192, 168, 50, ((i % 200) + 1) as u8),
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::PowerAndBoot,
                token_digest: Some(tok_ro),
            },
            _ => AccessRequest {
                peer: Ipv4Addr::new(10, 0, 1, ((i % 200) + 1) as u8),
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(tok_bad),
            },
        };
        match engine.authorize_request(&req, 5_000 + u64::from(i)) {
            AuthDecision::Allow(_) => allowed += 1,
            AuthDecision::Deny(_) => denied += 1,
        }
    }
    TRACK_THIS_THREAD.with(|active| active.set(false));

    let alloc_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst) - before_calls;
    let alloc_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst) - before_bytes;
    assert_eq!(allowed, 1_000);
    assert_eq!(denied, 1_000);
    assert_eq!(
        alloc_calls, 0,
        "hot-path authorize_request allocated {alloc_calls} times ({alloc_bytes} bytes)"
    );
    assert_eq!(alloc_bytes, 0);
    assert!(engine.audit().verify_chain());
}

#[test]
fn adversarial_1500_probes_redaction_and_crnrmt01_codec_tamper() {
    let mut cfg = RemoteAccessConfig::default();
    cfg.mode = RemoteAccessMode::StrictAllowlistAndToken;
    cfg.vnc_enabled = true;
    cfg.add_allowlist_cidr(Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, 0), 24).unwrap())
        .unwrap();
    let mut engine = RemoteAccessPolicyEngine::new(cfg).unwrap();

    let raw_secret = "ULTRA_SECRET_OWNER_TOKEN_987654321";
    let old_tok = hash_token_sha256(b"retired-owner-token").unwrap();
    let live_tok = hash_token_sha256(raw_secret.as_bytes()).unwrap();
    let ro_tok = hash_token_sha256(b"read-only-monitor-token").unwrap();
    let wrong_tok = hash_token_sha256(b"attacker-guessed-token").unwrap();

    engine
        .rotate_token(
            old_tok,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            1_000,
        )
        .unwrap();
    engine
        .rotate_token(
            live_tok,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            5_000,
            2_000,
        )
        .unwrap();
    engine
        .install_scoped_token(
            ro_tok,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            2_000,
        )
        .unwrap();
    engine.set_lock_screen_active(true);

    // 1,500+ adversarial probes across WAN spoofing, unlisted LAN, expired grace replay,
    // scope escalation, missing token, bad token, and lock-screen bypass — 100% denied!
    let mut tested = 0u32;
    let mut denied = 0u32;
    for i in 0u32..1_560 {
        tested += 1;
        let allowed_lan_peer = Ipv4Addr::new(192, 168, 50, ((i % 200) + 1) as u8);
        let unlisted_lan_peer = Ipv4Addr::new(10, 10, 0, ((i % 200) + 1) as u8);
        let wan_peer = Ipv4Addr::new(8, 8, ((i / 200) & 0xFF) as u8, ((i % 200) + 1) as u8);
        let req = match i % 6 {
            // 0: WAN IP with valid owner token.
            0 => AccessRequest {
                peer: wan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(live_tok),
            },
            // 1: Unlisted LAN IP in StrictAllowlistAndToken with valid owner token.
            1 => AccessRequest {
                peer: unlisted_lan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(live_tok),
            },
            // 2: Replay of expired rotated-out previous token past 7_000 ms deadline.
            2 => AccessRequest {
                peer: allowed_lan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(old_tok),
            },
            // 3: Scope escalation (ReadOnlyTelemetry requesting PowerAndBoot).
            3 => AccessRequest {
                peer: allowed_lan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::PowerAndBoot,
                token_digest: Some(ro_tok),
            },
            // 4: Lock-screen VNC/KVM bypass with valid owner token.
            4 => AccessRequest {
                peer: allowed_lan_peer,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(live_tok),
            },
            // 5: Wrong or missing token.
            _ => AccessRequest {
                peer: allowed_lan_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: if i % 12 == 5 { None } else { Some(wrong_tok) },
            },
        };
        let decision = engine.authorize_request(&req, 10_000 + u64::from(i));
        assert!(
            matches!(decision, AuthDecision::Deny(_)),
            "adversarial probe #{i} unexpectedly allowed: {decision:?}"
        );
        denied += 1;
    }
    assert_eq!(tested, 1_560);
    assert_eq!(denied, 1_560);
    assert!(engine.audit().verify_chain());

    // Strict redaction check: neither raw secret nor hex bytes appear in Debug output or encoded CRNRMT01!
    let debug_dump = format!("{engine:?}");
    assert!(debug_dump.contains("[REDACTED]"));
    assert!(!debug_dump.contains(raw_secret));

    let snap = engine.snapshot();
    let encoded = encode_policy(&snap).expect("encode CRNRMT01");
    assert_eq!(&encoded[..8], &REMOTE_ACCESS_POLICY_MAGIC);
    assert!(
        !encoded
            .windows(raw_secret.len())
            .any(|w| w == raw_secret.as_bytes()),
        "raw plaintext token leaked into CRNRMT01 bytes"
    );

    let decoded = decode_policy(&encoded).expect("decode CRNRMT01");
    assert_eq!(decoded, snap);
    let restored = RemoteAccessPolicyEngine::from_snapshot(decoded).unwrap();
    assert_eq!(restored.snapshot(), snap);

    // Every-byte single-bit flip tamper rejection + fail-closed decode_policy_or_default!
    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            decode_policy(&tampered).is_err(),
            "CRNRMT01 byte {idx} bit flip was not rejected"
        );
        let (fallback, was_corrupt) = decode_policy_or_default(&tampered);
        assert!(was_corrupt);
        assert_eq!(fallback, PolicySnapshot::default());
        assert_eq!(fallback.config.mode, RemoteAccessMode::TokenRequiredLan);
        assert!(!fallback.config.vnc_enabled);
    }
    assert_eq!(
        decode_policy(&encoded[..8]),
        Err(RemotePolicyCodecError::Truncated)
    );
}

#[test]
fn selftest_report_passes_all_remote_access_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "remote_access_policy selftest failed: {report:?}"
    );
    assert!(report.modes_and_subnets_verified);
    assert!(report.token_rotation_verified);
    assert!(report.peer_backoff_verified);
    assert!(report.lock_screen_curtain_verified);
    assert!(report.adversarial_probes_tested >= 1_500);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_allows, 0);
    assert!(report.codec_and_audit_verified);
}
