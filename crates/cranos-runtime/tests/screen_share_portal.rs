use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::screen_share_portal::{
    BlackoutReason, FrameShareScene, FrameShareVerdict, GrantState, PortalAuthority, RedactionRect,
    SHARE_POLICY_MAGIC, ScreenSharePolicyConfig, ScreenSharePortal, ShareError, ShareGrant,
    ShareRequester, ShareTarget, SurfaceRect, SurfaceSensitivity, VisibleSurface, run_selftest,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

// Counts heap allocations only while the 5,000-frame hot-path loop runs on its own thread.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn dummy_masks<const N: usize>() -> [RedactionRect; N] {
    [RedactionRect {
        window_id: 0,
        rect: SurfaceRect::default(),
        sensitivity: SurfaceSensitivity::Normal,
    }; N]
}

fn request_and_approve(
    portal: &mut ScreenSharePortal,
    requester: ShareRequester,
    target: ShareTarget,
    fps: u16,
    now_ms: u64,
) -> ShareGrant {
    let req = portal
        .request_share(requester, target, SurfaceSensitivity::Normal, fps, now_ms)
        .expect("request succeeds");
    portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &req,
            SurfaceSensitivity::Normal,
            now_ms,
        )
        .expect("host approve succeeds")
}

fn surface(
    window_id: u64,
    monitor_id: u32,
    sensitivity: SurfaceSensitivity,
    visible: bool,
) -> VisibleSurface {
    VisibleSurface {
        window_id,
        monitor_id,
        rect: SurfaceRect {
            x: 100,
            y: 100,
            width: 640,
            height: 480,
        },
        sensitivity,
        visible,
    }
}

#[test]
fn owner_approval_and_sensitive_window_blocking() {
    let mut portal =
        ScreenSharePortal::new(ScreenSharePolicyConfig::default()).expect("default portal");
    let c1 = ShareRequester::Container(10);
    let n1 = ShareRequester::NativeApp(2);

    // Invalid IDs and FPS rejected cleanly.
    assert_eq!(
        portal.request_share(
            c1,
            ShareTarget::SingleWindow { window_id: 0 },
            SurfaceSensitivity::Normal,
            30,
            100,
        ),
        Err(ShareError::InvalidTarget)
    );
    assert_eq!(
        portal.request_share(
            c1,
            ShareTarget::SingleMonitor { monitor_id: 0 },
            SurfaceSensitivity::Normal,
            30,
            100,
        ),
        Err(ShareError::InvalidTarget)
    );
    assert_eq!(
        portal.request_share(
            c1,
            ShareTarget::SingleWindow { window_id: 50 },
            SurfaceSensitivity::Normal,
            0,
            100,
        ),
        Err(ShareError::InvalidRequestedFps)
    );

    // Direct SingleWindow share of sensitive windows fails immediately.
    for sens in [
        SurfaceSensitivity::SensitiveVaultOrPassword,
        SurfaceSensitivity::ProtectedDrm,
        SurfaceSensitivity::LockScreenCover,
    ] {
        assert_eq!(
            portal.request_share(
                c1,
                ShareTarget::SingleWindow { window_id: 77 },
                sens,
                30,
                100,
            ),
            Err(ShareError::SensitiveWindowShareForbidden)
        );
    }

    // Request enters PendingOwnerApproval; requester cannot self-approve or capture frames.
    let pending = portal
        .request_share(
            c1,
            ShareTarget::SingleWindow { window_id: 50 },
            SurfaceSensitivity::Normal,
            60,
            200,
        )
        .expect("pending grant created");
    assert_eq!(pending.state, GrantState::PendingOwnerApproval);
    assert_eq!(pending.capped_fps, 30);

    let mut masks = dummy_masks::<4>();
    let surfaces = [surface(50, 1, SurfaceSensitivity::Normal, true)];
    assert_eq!(
        portal.approve_grant(
            PortalAuthority::Requester(c1),
            &pending,
            SurfaceSensitivity::Normal,
            210,
        ),
        Err(ShareError::OwnerApprovalRequired)
    );
    assert_eq!(
        portal.evaluate_frame_share_into(
            c1,
            &pending,
            &FrameShareScene {
                now_ms: 215,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Err(ShareError::OwnerApprovalRequired)
    );

    // If window turns sensitive before owner clicks approve, approval is denied & lease revoked.
    assert_eq!(
        portal.approve_grant(
            PortalAuthority::HostOwner,
            &pending,
            SurfaceSensitivity::SensitiveVaultOrPassword,
            220,
        ),
        Err(ShareError::SensitiveWindowShareForbidden)
    );
    assert_eq!(portal.stats(), (0, 0, 1));

    // Clean approval succeeds and mints Active lease with higher generation.
    let pending2 = portal
        .request_share(
            c1,
            ShareTarget::SingleWindow { window_id: 50 },
            SurfaceSensitivity::Normal,
            60,
            230,
        )
        .expect("pending2");
    let active = portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &pending2,
            SurfaceSensitivity::Normal,
            240,
        )
        .expect("host approved");
    assert_eq!(active.state, GrantState::Active);
    assert!(active.generation > pending2.generation);

    // Disabling container monitor shares still permits single window & native monitor shares.
    let restricted_cfg = ScreenSharePolicyConfig {
        allow_container_monitor_share: false,
        ..ScreenSharePolicyConfig::default()
    };
    assert_eq!(
        portal.apply_config(PortalAuthority::Requester(c1), restricted_cfg),
        Err(ShareError::UnauthorizedHostAction)
    );
    assert!(
        portal
            .apply_config(PortalAuthority::HostOwner, restricted_cfg)
            .is_ok()
    );
    assert_eq!(
        portal.request_share(
            c1,
            ShareTarget::SingleMonitor { monitor_id: 1 },
            SurfaceSensitivity::Normal,
            30,
            250,
        ),
        Err(ShareError::MonitorShareDisallowedByPolicy)
    );
    assert!(
        portal
            .request_share(
                n1,
                ShareTarget::SingleMonitor { monitor_id: 1 },
                SurfaceSensitivity::Normal,
                30,
                250,
            )
            .is_ok()
    );
}

#[test]
fn monitor_vault_masking_dynamic_sensitivity_and_lock_blackout() {
    let mut portal =
        ScreenSharePortal::new(ScreenSharePolicyConfig::default()).expect("default portal");
    let c = ShareRequester::Container(3);

    let win_req = portal
        .request_share(
            c,
            ShareTarget::SingleWindow { window_id: 10 },
            SurfaceSensitivity::Normal,
            30,
            100,
        )
        .unwrap();
    let win_grant = portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &win_req,
            SurfaceSensitivity::Normal,
            110,
        )
        .unwrap();

    let mon_req = portal
        .request_share(
            c,
            ShareTarget::SingleMonitor { monitor_id: 1 },
            SurfaceSensitivity::Normal,
            60,
            120,
        )
        .unwrap();
    let mon_grant = portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &mon_req,
            SurfaceSensitivity::Normal,
            130,
        )
        .unwrap();

    let surfaces = [
        surface(10, 1, SurfaceSensitivity::Normal, true),
        surface(11, 1, SurfaceSensitivity::SensitiveVaultOrPassword, true),
        surface(12, 1, SurfaceSensitivity::ProtectedDrm, true),
        surface(13, 1, SurfaceSensitivity::SensitiveVaultOrPassword, false),
        surface(14, 2, SurfaceSensitivity::SensitiveVaultOrPassword, true),
    ];
    let mut masks = dummy_masks::<4>();

    // SingleMonitor masks only visible sensitive surfaces on monitor 1 (windows 11 & 12).
    assert_eq!(
        portal.evaluate_frame_share_into(
            c,
            &mon_grant,
            &FrameShareScene {
                now_ms: 200,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Ok(FrameShareVerdict::AllowStream {
            capped_fps: 30,
            redaction_count: 2,
            frame_throttled: false,
        })
    );
    assert_eq!(masks[0].window_id, 11);
    assert_eq!(masks[1].window_id, 12);

    // Mask buffer smaller than visible sensitive windows fails closed with FullBlackout.
    let mut tiny_masks = dummy_masks::<1>();
    assert_eq!(
        portal.evaluate_frame_share_into(
            c,
            &mon_grant,
            &FrameShareScene {
                now_ms: 300,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut tiny_masks,
        ),
        Ok(FrameShareVerdict::FullBlackout(
            BlackoutReason::RedactionMaskBufferFull
        ))
    );

    // SingleWindow entering password modal blacks out dynamically; minimizing also blacks out.
    let mut dyn_surfaces = surfaces;
    dyn_surfaces[0].sensitivity = SurfaceSensitivity::SensitiveVaultOrPassword;
    assert_eq!(
        portal.evaluate_frame_share_into(
            c,
            &win_grant,
            &FrameShareScene {
                now_ms: 350,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &dyn_surfaces,
            },
            &mut masks,
        ),
        Ok(FrameShareVerdict::FullBlackout(
            BlackoutReason::DynamicSensitiveSurface
        ))
    );

    let hidden_surfaces = [surface(10, 1, SurfaceSensitivity::Normal, false)];
    assert_eq!(
        portal.evaluate_frame_share_into(
            c,
            &win_grant,
            &FrameShareScene {
                now_ms: 450,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &hidden_surfaces,
            },
            &mut masks,
        ),
        Ok(FrameShareVerdict::FullBlackout(
            BlackoutReason::TargetHiddenOrMinimized
        ))
    );

    // LockScreen unconditionally blacks out all shares regardless of target or prior state.
    for g in [&win_grant, &mon_grant] {
        assert_eq!(
            portal.evaluate_frame_share_into(
                c,
                g,
                &FrameShareScene {
                    now_ms: 550,
                    lock_screen_active: true,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            ),
            Ok(FrameShareVerdict::FullBlackout(
                BlackoutReason::LockScreenActive
            ))
        );
    }
}

#[test]
fn target_close_detach_exit_ttl_and_kill_switch_lifecycle() {
    let mut portal =
        ScreenSharePortal::new(ScreenSharePolicyConfig::default()).expect("default portal");
    let c1 = ShareRequester::Container(1);
    let c2 = ShareRequester::Container(2);
    let mut masks = dummy_masks::<4>();
    let surfaces = [surface(21, 1, SurfaceSensitivity::Normal, true)];

    let g1 = request_and_approve(
        &mut portal,
        c1,
        ShareTarget::SingleWindow { window_id: 21 },
        120,
        1000,
    );
    let g2 = request_and_approve(
        &mut portal,
        c1,
        ShareTarget::SingleMonitor { monitor_id: 1 },
        30,
        1000,
    );

    // Quota enforces max 2 active/pending grants per requester.
    assert_eq!(
        portal.request_share(
            c1,
            ShareTarget::VrSpectatorView,
            SurfaceSensitivity::Normal,
            30,
            1000,
        ),
        Err(ShareError::GrantQuotaExceeded)
    );

    // FPS throttle signal triggers if called faster than 33 ms for 30 Hz grant.
    assert_eq!(
        portal.evaluate_frame_share_into(
            c1,
            &g1,
            &FrameShareScene {
                now_ms: 1100,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Ok(FrameShareVerdict::AllowStream {
            capped_fps: 30,
            redaction_count: 0,
            frame_throttled: false,
        })
    );
    assert_eq!(
        portal.evaluate_frame_share_into(
            c1,
            &g1,
            &FrameShareScene {
                now_ms: 1110,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Ok(FrameShareVerdict::AllowStream {
            capped_fps: 30,
            redaction_count: 0,
            frame_throttled: true,
        })
    );

    // Window closing immediately revokes window grant while leaving monitor grant live.
    assert_eq!(portal.on_window_closed(21), 1);
    assert_eq!(
        portal.evaluate_frame_share_into(
            c1,
            &g1,
            &FrameShareScene {
                now_ms: 1200,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Err(ShareError::GrantRevokedOrStale)
    );
    assert!(
        portal
            .evaluate_frame_share_into(
                c1,
                &g2,
                &FrameShareScene {
                    now_ms: 1200,
                    lock_screen_active: false,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            )
            .is_ok()
    );

    // Detaching monitor immediately revokes monitor share.
    assert_eq!(portal.on_monitor_detached(1), 1);
    assert_eq!(
        portal.evaluate_frame_share_into(
            c1,
            &g2,
            &FrameShareScene {
                now_ms: 1300,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Err(ShareError::GrantRevokedOrStale)
    );

    // TTL expiry revokes cleanly, and requester exit revokes cleanly.
    let g_ttl = request_and_approve(&mut portal, c2, ShareTarget::VrSpectatorView, 30, 2000);
    assert_eq!(
        portal.evaluate_frame_share_into(
            c2,
            &g_ttl,
            &FrameShareScene {
                now_ms: g_ttl.expires_at_ms,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ),
        Err(ShareError::GrantExpired)
    );

    // 200 churn cycles prove slot reuse never leaks capacity; kill_all_shares denies container caller.
    for round in 0..200u64 {
        let p = portal
            .request_share(
                c1,
                ShareTarget::SingleWindow {
                    window_id: 100 + round,
                },
                SurfaceSensitivity::Normal,
                30,
                3000 + round * 100,
            )
            .expect("slot reused cleanly across churn");
        let a = portal
            .approve_grant(
                PortalAuthority::HostOwner,
                &p,
                SurfaceSensitivity::Normal,
                3010 + round * 100,
            )
            .expect("approved");
        if round % 2 == 0 {
            assert_eq!(
                portal.evaluate_frame_share_into(
                    c1,
                    &a,
                    &FrameShareScene {
                        now_ms: 3020 + round * 100,
                        lock_screen_active: false,
                        target_still_open: false,
                        visible_surfaces: &surfaces,
                    },
                    &mut masks,
                ),
                Err(ShareError::TargetClosedRevoked)
            );
        } else {
            assert_eq!(portal.on_requester_exited(c1), 1);
        }
    }
    assert_eq!(
        portal.kill_all_shares(PortalAuthority::Requester(c1)),
        Err(ShareError::UnauthorizedHostAction)
    );
    assert_eq!(portal.kill_all_shares(PortalAuthority::HostOwner), Ok(0));
    assert_eq!(portal.stats().0, 0);
}

#[test]
fn adversarial_1500_unapproved_stale_sensitive_and_theft_probes() {
    let mut portal =
        ScreenSharePortal::new(ScreenSharePolicyConfig::default()).expect("default portal");
    let victim = ShareRequester::Container(10);
    let attacker = ShareRequester::Container(99);
    let mut masks = dummy_masks::<4>();
    let surfaces = [
        surface(10, 1, SurfaceSensitivity::Normal, true),
        surface(11, 1, SurfaceSensitivity::SensitiveVaultOrPassword, true),
    ];

    let pending = portal
        .request_share(
            victim,
            ShareTarget::SingleWindow { window_id: 10 },
            SurfaceSensitivity::Normal,
            30,
            100,
        )
        .unwrap();
    let active = portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &pending,
            SurfaceSensitivity::Normal,
            110,
        )
        .unwrap();
    let rev_victim = request_and_approve(
        &mut portal,
        victim,
        ShareTarget::SingleWindow { window_id: 20 },
        30,
        120,
    );
    assert_eq!(portal.on_window_closed(20), 1);

    let mut blocked = 0usize;
    for i in 0..1600usize {
        match i % 6 {
            0 => {
                // Pending lease replay + container self-approval probe.
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        victim,
                        &pending,
                        &FrameShareScene {
                            now_ms: 500,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &surfaces,
                        },
                        &mut masks,
                    ),
                    Err(ShareError::GrantRevokedOrStale)
                );
                assert_eq!(
                    portal.approve_grant(
                        PortalAuthority::Requester(attacker),
                        &pending,
                        SurfaceSensitivity::Normal,
                        500,
                    ),
                    Err(ShareError::OwnerApprovalRequired)
                );
                blocked += 1;
            }
            1 => {
                // Cross-container lease theft probe.
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        attacker,
                        &active,
                        &FrameShareScene {
                            now_ms: 500,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &surfaces,
                        },
                        &mut masks,
                    ),
                    Err(ShareError::GrantRevokedOrStale)
                );
                assert_eq!(
                    portal.revoke_grant(PortalAuthority::Requester(attacker), &active),
                    Err(ShareError::UnauthorizedHostAction)
                );
                blocked += 1;
            }
            2 => {
                // Forged generation or forged target upgrade (window -> monitor escalation).
                let forged = ShareGrant {
                    generation: active.generation + 1 + (i as u64 % 5),
                    target: ShareTarget::SingleMonitor { monitor_id: 1 },
                    ..active
                };
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        victim,
                        &forged,
                        &FrameShareScene {
                            now_ms: 500,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &surfaces,
                        },
                        &mut masks,
                    ),
                    Err(ShareError::GrantRevokedOrStale)
                );
                blocked += 1;
            }
            3 => {
                // Stale post-close window capture replay probe.
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        victim,
                        &rev_victim,
                        &FrameShareScene {
                            now_ms: 500,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &surfaces,
                        },
                        &mut masks,
                    ),
                    Err(ShareError::GrantRevokedOrStale)
                );
                blocked += 1;
            }
            4 => {
                // Direct share probe against KeePass/DRM/LockScreen sensitive windows.
                let sens = match i % 3 {
                    0 => SurfaceSensitivity::SensitiveVaultOrPassword,
                    1 => SurfaceSensitivity::ProtectedDrm,
                    _ => SurfaceSensitivity::LockScreenCover,
                };
                assert_eq!(
                    portal.request_share(
                        attacker,
                        ShareTarget::SingleWindow {
                            window_id: 50 + i as u64,
                        },
                        sens,
                        30,
                        500,
                    ),
                    Err(ShareError::SensitiveWindowShareForbidden)
                );
                blocked += 1;
            }
            _ => {
                // Lock-screen bypass attempt always receives FullBlackout(LockScreenActive).
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        victim,
                        &active,
                        &FrameShareScene {
                            now_ms: 500,
                            lock_screen_active: true,
                            target_still_open: true,
                            visible_surfaces: &surfaces,
                        },
                        &mut masks,
                    ),
                    Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::LockScreenActive
                    ))
                );
                blocked += 1;
            }
        }
    }
    assert_eq!(blocked, 1600);
}

#[test]
fn zero_heap_allocations_across_5000_evaluate_frame_share_calls() {
    let mut portal =
        ScreenSharePortal::new(ScreenSharePolicyConfig::default()).expect("default portal");
    let c = ShareRequester::Container(5);

    let mon_grant = request_and_approve(
        &mut portal,
        c,
        ShareTarget::SingleMonitor { monitor_id: 1 },
        60,
        10,
    );
    let win_grant = request_and_approve(
        &mut portal,
        c,
        ShareTarget::SingleWindow { window_id: 10 },
        60,
        10,
    );

    let surfaces = [
        surface(10, 1, SurfaceSensitivity::Normal, true),
        surface(11, 1, SurfaceSensitivity::SensitiveVaultOrPassword, true),
        surface(12, 1, SurfaceSensitivity::ProtectedDrm, true),
    ];
    let mut masks = dummy_masks::<8>();

    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);

    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    for frame in 0..5000u64 {
        let now_ms = 100 + frame * 35;
        let locked = frame % 100 == 0;
        let grant = if frame % 2 == 0 {
            &mon_grant
        } else {
            &win_grant
        };
        let res = portal.evaluate_frame_share_into(
            c,
            grant,
            &FrameShareScene {
                now_ms,
                lock_screen_active: locked,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        );
        if locked {
            assert_eq!(
                res,
                Ok(FrameShareVerdict::FullBlackout(
                    BlackoutReason::LockScreenActive
                ))
            );
        } else {
            assert!(matches!(res, Ok(FrameShareVerdict::AllowStream { .. })));
        }
    }
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));

    assert_eq!(HOT_ALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_REALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_ALLOC_BYTES.load(Ordering::SeqCst), 0);
}

#[test]
fn crnshr01_codec_roundtrip_tamper_and_selftest() {
    let default_cfg = ScreenSharePolicyConfig::default();
    let encoded_def = default_cfg.encode().expect("default encodes");
    assert_eq!(&encoded_def[..8], SHARE_POLICY_MAGIC);
    assert_eq!(
        ScreenSharePolicyConfig::decode(&encoded_def),
        Ok(default_cfg)
    );

    let custom = ScreenSharePolicyConfig {
        generation: 14,
        portal_enabled: true,
        allow_container_monitor_share: false,
        redact_sensitive_windows: true,
        blackout_on_lock_screen: true,
        max_share_fps: 60,
        max_session_ttl_secs: 1800,
        max_grants_per_requester: 4,
    };
    let encoded = custom.encode().expect("custom encodes");
    assert_eq!(ScreenSharePolicyConfig::decode(&encoded), Ok(custom));

    for offset in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[offset] ^= 0x01;
        let (fallback, err) = ScreenSharePolicyConfig::decode_or_default(&flipped);
        assert_eq!(err, Some(ShareError::CorruptCrc), "offset {offset}");
        assert_eq!(fallback, default_cfg);
    }

    assert_eq!(
        ScreenSharePolicyConfig::decode(&encoded[..encoded.len() - 1]),
        Err(ShareError::Truncated)
    );
    let mut extended = encoded.clone();
    extended.push(0xAA);
    assert_eq!(
        ScreenSharePolicyConfig::decode(&extended),
        Err(ShareError::CorruptCrc)
    );

    assert!(
        ScreenSharePolicyConfig {
            max_share_fps: 0,
            ..default_cfg
        }
        .encode()
        .is_err()
    );
    assert!(
        ScreenSharePolicyConfig {
            max_share_fps: 61,
            ..default_cfg
        }
        .encode()
        .is_err()
    );
    assert!(
        ScreenSharePolicyConfig {
            max_session_ttl_secs: 59,
            ..default_cfg
        }
        .encode()
        .is_err()
    );
    assert!(
        ScreenSharePolicyConfig {
            max_grants_per_requester: 9,
            ..default_cfg
        }
        .encode()
        .is_err()
    );

    let report = run_selftest();
    assert!(report.passed, "{}", report.detail);
    let json = report.to_json();
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"passed\":true"));
}
