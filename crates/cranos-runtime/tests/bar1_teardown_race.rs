#![forbid(unsafe_code)]

use cranos_runtime::bar1_console::{
    Bar1AccessState, Bar1ConsoleLifecycle, Bar1ProbeStart, CardEnterReject, ConsoleBar1Mapping,
    ConsoleGeometry, GpuServiceAcquireOutcome, GpuServiceAcquireReject, GpuServiceBar1Coordinator,
    PANEL_SAMPLE_COUNT, PanelSnapshot, SnapshotCheck, StopIdleReject,
    run_bar1_teardown_race_selftest,
};

fn test_console_and_check() -> (
    ConsoleGeometry,
    u64,
    Option<(core::ops::Range<u64>, u64)>,
    SnapshotCheck,
) {
    let console = ConsoleGeometry {
        phys_base: 0xE000_0000,
        width: 1920,
        height: 1080,
        stride_pixels: 1920,
        is_bgrx: true,
    };
    let reserved = console.reserved_bytes().unwrap();
    let raw_bar1 = Some((0xE000_0000..(0xE000_0000 + (256u64 << 20)), 0xE000_0000));
    let coords = console.sample_coords().unwrap();
    let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
    let mut pre_m64 = [None; PANEL_SAMPLE_COUNT];
    let mut pre_p64 = [None; PANEL_SAMPLE_COUNT];
    for i in 0..PANEL_SAMPLE_COUNT {
        pixels[i] = 0x0010_2030 + (i as u32) * 0x0001_0203;
        if i >= 2 {
            pre_m64[i] = Some(0x0040_5060 + (i as u32) * 0x0001_0203);
        }
        if i + 2 < PANEL_SAMPLE_COUNT {
            pre_p64[i] = Some(0x0070_8090 + (i as u32) * 0x0001_0203);
        }
    }
    let snap = PanelSnapshot {
        coords,
        pixels,
        pre_minus_64k: pre_m64,
        pre_plus_64k: pre_p64,
    };
    let check = snap.evaluate(&pixels, &pre_m64);
    assert_eq!(check.verified_mapping(), Some(ConsoleBar1Mapping::Direct));
    (console, reserved, raw_bar1, check)
}

#[test]
fn closing_last_app_while_cranvr_or_second_client_attaches_never_strands_bar1_black() {
    let (console, reserved, raw_bar1, check) = test_console_and_check();
    let mut c = GpuServiceBar1Coordinator::new();

    // App 1 launches GPU-service and verifies live BAR1 console.
    let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
        panic!("expected SpawnNew");
    };
    let Bar1ProbeStart::Probing { generation: b1 } = c.begin_bar1_probe(g1, true) else {
        panic!("expected Probing");
    };
    assert!(c.bar1().service_owns_physical_display());
    assert_eq!(
        c.on_hello_and_verify_bar1(
            g1,
            Some(0xE000_0000),
            raw_bar1.clone(),
            console.phys_base,
            reserved,
            check,
        ),
        Some(ConsoleBar1Mapping::Direct)
    );
    assert!(c.bar1().host_bar1_allowed());

    // App 1 closes -> display-owning service stays resident (no FLR panel blanking), BAR1 stays live!
    let rel1 = c.release_venus(g1);
    assert!(rel1.matched_instance);
    assert!(!rel1.started_stopping);
    assert_eq!(rel1.suspended_bar1_gen, None);
    assert!(c.bar1().host_bar1_allowed());
    assert!(!c.bar1().is_teardown_suspended());
    c.assert_invariants().unwrap();

    // CranVR attaches immediately while refcount == 0 -> reuses g1 with BAR1 still verified live.
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Reuse(g1)
    );
    assert!(c.bar1().host_bar1_allowed());
    assert_eq!(c.service().unwrap().host_vr_refs, 1);
    assert_eq!(c.service().unwrap().total_refs(), 1);
    c.assert_invariants().unwrap();

    // App 2 attaches alongside CranVR, then CranVR releases with live host-NVENC teardown.
    assert_eq!(
        c.acquire_venus(false, false),
        GpuServiceAcquireOutcome::Reuse(g1)
    );
    let rel_vr = c.release_host_vr(g1, true);
    assert!(rel_vr.matched_instance);
    assert!(rel_vr.wake_host_nvenc);
    assert!(!rel_vr.started_stopping);
    assert!(c.bar1().host_bar1_allowed());
    // CranVR attempting to re-attach while host_nvenc is still draining live state must Wait.
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Wait
    );
    c.on_host_nvenc_drained(g1);
    // Once drained, CranVR re-attaches cleanly with BAR1 live.
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Reuse(g1)
    );
    assert!(c.bar1().host_bar1_allowed());
    assert_eq!(c.bar1().active_generation(), Some(b1));
    c.assert_invariants().unwrap();
}

#[test]
fn forced_teardown_and_vm_fault_gate_reattach_until_flr_restores_host_owned_bar1() {
    let (console, reserved, raw_bar1, check) = test_console_and_check();
    let mut c = GpuServiceBar1Coordinator::new();

    // Spawn Gen 1, verify BAR1, release App 1 -> resident idle.
    let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
        panic!("expected SpawnNew");
    };
    let Bar1ProbeStart::Probing { generation: b1 } = c.begin_bar1_probe(g1, true) else {
        panic!("expected Probing");
    };
    assert!(
        c.on_hello_and_verify_bar1(
            g1,
            Some(0xE000_0000),
            raw_bar1.clone(),
            console.phys_base,
            reserved,
            check,
        )
        .is_some()
    );
    let _ = c.release_venus(g1);

    // Non-forced stop_idle refuses to blank physical display; forced stop_idle atomically sets
    // `stopping = true` AND moves BAR1 to `TeardownSuspended { b1 }`.
    assert_eq!(c.stop_idle(false), Err(StopIdleReject::DisplayOwned));
    let stop = c.stop_idle(true).unwrap();
    assert!(stop.started_stopping);
    assert_eq!(stop.suspended_bar1_gen, Some(b1));
    assert!(c.bar1().is_teardown_suspended());
    assert!(!c.bar1().host_bar1_allowed());
    c.assert_invariants().unwrap();

    // Concurrent acquires (Venus, CranVR, compute card, prewarm) MUST NOT re-attach or spawn!
    assert_eq!(
        c.acquire_venus(false, false),
        GpuServiceAcquireOutcome::Wait
    );
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Wait
    );
    assert_eq!(c.card_enter(), Err(CardEnterReject::Lost));
    assert_eq!(c.prewarm_if_idle(false, false), None);

    // Even if `on_vm_exited` had not cleared `vm_slot_busy` yet, or `on_inner_guard_drop` runs
    // first, acquires continue waiting cleanly.
    c.on_inner_guard_drop(g1);
    assert_eq!(
        c.acquire_venus(false, false),
        GpuServiceAcquireOutcome::Wait
    );

    // FLR succeeds -> `DisplayBar1OuterGuard` restores BAR1 to `HostOwned`, then VM exits & slot clears.
    assert!(c.on_outer_guard_restore(g1, true, false, true));
    assert_eq!(c.bar1().state(), Bar1AccessState::HostOwned);
    assert!(c.bar1().host_bar1_allowed());
    // While `vm_slot_busy` is STILL true before `on_vm_exited`, acquire MUST still wait so
    // `start_gpu_service_vm` can never lose a spawn on a busy slot!
    assert_eq!(
        c.acquire_venus(false, false),
        GpuServiceAcquireOutcome::Wait
    );

    assert!(c.on_vm_exited(g1, false));
    assert!(!c.vm_slot_busy());
    c.assert_invariants().unwrap();

    // Now CranVR spawns Gen 2 cleanly with a brand new BAR1 probe generation `b2 > b1`.
    let GpuServiceAcquireOutcome::SpawnNew(g2) = c.acquire_host_vr(false, false) else {
        panic!("expected SpawnNew(g2)");
    };
    assert!(g2 > g1);
    let Bar1ProbeStart::Probing { generation: b2 } = c.begin_bar1_probe(g2, true) else {
        panic!("expected Probing(b2)");
    };
    assert!(b2 > b1);
    assert!(
        c.on_hello_and_verify_bar1(
            g2,
            Some(0xE000_0000),
            raw_bar1,
            console.phys_base,
            reserved,
            check,
        )
        .is_some()
    );
    assert!(c.bar1().host_bar1_allowed());
    c.assert_invariants().unwrap();
}

#[test]
fn stale_instance_releases_and_split_lock_races_cannot_corrupt_newer_generation() {
    let (console, reserved, raw_bar1, check) = test_console_and_check();
    let mut c = GpuServiceBar1Coordinator::new();

    // Instance 1 has App 1 + CranVR + compute card, then crashes while leases haven't dropped yet.
    let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
        panic!("expected g1");
    };
    let _ = c.begin_bar1_probe(g1, true);
    let _ = c.on_hello_and_verify_bar1(
        g1,
        Some(0xE000_0000),
        raw_bar1.clone(),
        console.phys_base,
        reserved,
        check,
    );
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Reuse(g1)
    );
    assert_eq!(c.card_enter(), Ok(g1));

    // Instance 1 VM faults, restores host BAR1, and exits while App 1 & CranVR Drop haven't run yet.
    c.on_inner_guard_drop(g1);
    assert!(c.on_outer_guard_restore(g1, true, false, true));
    assert!(c.on_vm_exited(g1, true));
    assert!(!c.vm_slot_busy());

    // Instance 2 spawns cleanly for a fresh CranVR session BEFORE Instance 1's leases drop!
    let GpuServiceAcquireOutcome::SpawnNew(g2) = c.acquire_host_vr(false, false) else {
        panic!("expected g2");
    };
    let _ = c.begin_bar1_probe(g2, true);
    assert!(
        c.on_hello_and_verify_bar1(
            g2,
            Some(0xE000_0000),
            raw_bar1,
            console.phys_base,
            reserved,
            check,
        )
        .is_some()
    );
    assert!(c.bar1().host_bar1_allowed());
    assert_eq!(c.service().unwrap().host_vr_refs, 1);
    assert_eq!(c.service().unwrap().total_refs(), 1);

    // Delayed Drops / rollbacks / exits from Instance 1 MUST ALL be ignored!
    assert!(!c.release_venus(g1).matched_instance);
    assert!(!c.release_host_vr(g1, true).matched_instance);
    assert!(!c.card_leave(g1).matched_instance);
    assert!(!c.on_vm_exited(g1, true));

    // Instance 2's refcounts, host_vr_refs, and live BAR1 are 100% untouched!
    assert_eq!(c.service().unwrap().instance_id, g2);
    assert_eq!(c.service().unwrap().host_vr_refs, 1);
    assert_eq!(c.service().unwrap().total_refs(), 1);
    assert!(!c.service().unwrap().stopping);
    assert!(c.bar1().host_bar1_allowed());
    c.assert_invariants().unwrap();
}

#[test]
fn failed_flr_fails_closed_instead_of_spawning_stranded_gen2_with_no_probe() {
    let (console, reserved, raw_bar1, check) = test_console_and_check();

    // Negative proof of legacy bug: if a caller ignores TeardownSuspended and attempts
    // `begin_probe(2)` on a `Bar1ConsoleLifecycle` still in `TeardownSuspended`, `begin_probe`
    // returns false and BAR1 stays stranded forever.
    let mut raw_lc = Bar1ConsoleLifecycle::new();
    assert!(raw_lc.begin_probe(1));
    assert!(
        raw_lc
            .verify_service(
                1,
                Some(0xE000_0000),
                raw_bar1.clone(),
                console.phys_base,
                reserved,
                check,
            )
            .is_some()
    );
    assert!(raw_lc.begin_teardown_for(1));
    assert!(!raw_lc.restore_host(false, false, false));
    assert!(!raw_lc.begin_probe(2));
    assert!(raw_lc.is_teardown_suspended());
    assert!(!raw_lc.host_bar1_allowed());

    // Coordinator fails closed explicitly instead of spawning a broken Gen 2 VM or spinning forever.
    let mut c = GpuServiceBar1Coordinator::new();
    let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
        panic!("expected g1");
    };
    let _ = c.begin_bar1_probe(g1, true);
    let _ = c.on_hello_and_verify_bar1(
        g1,
        Some(0xE000_0000),
        raw_bar1,
        console.phys_base,
        reserved,
        check,
    );
    let _ = c.release_venus(g1);
    let _ = c.stop_idle(true).unwrap();
    c.on_inner_guard_drop(g1);
    assert!(!c.on_outer_guard_restore(g1, false, false, false));
    assert!(c.on_vm_exited(g1, false));

    assert_eq!(
        c.acquire_venus(false, false),
        GpuServiceAcquireOutcome::Reject(GpuServiceAcquireReject::Bar1TeardownStranded)
    );
    assert_eq!(
        c.acquire_host_vr(false, false),
        GpuServiceAcquireOutcome::Reject(GpuServiceAcquireReject::Bar1TeardownStranded)
    );
    assert_eq!(c.prewarm_if_idle(false, false), None);
    c.assert_invariants().unwrap();
}

#[test]
fn early_cancel_before_probe_and_parked_card_transitions_preserve_host_bar1() {
    let (console, reserved, raw_bar1, check) = test_console_and_check();
    let mut c = GpuServiceBar1Coordinator::new();

    // 1. Early cancel before `begin_bar1_probe` aborts without touching BAR1 or FLR.
    let GpuServiceAcquireOutcome::SpawnNew(g1) = c.acquire_venus(false, false) else {
        panic!("expected g1");
    };
    let rel = c.release_venus(g1);
    assert!(rel.started_stopping);
    assert_eq!(rel.suspended_bar1_gen, None);
    assert_eq!(
        c.begin_bar1_probe(g1, true),
        Bar1ProbeStart::CancelledBeforeProbe
    );
    assert_eq!(c.bar1().state(), Bar1AccessState::HostOwned);
    assert!(c.bar1().host_bar1_allowed());
    assert!(c.on_vm_exited(g1, false));
    c.assert_invariants().unwrap();

    // 2. Parked card transitions keep refcount conserved and stop_idle(false) rejects parked cards.
    let GpuServiceAcquireOutcome::SpawnNew(g2) = c.acquire_venus(false, false) else {
        panic!("expected g2");
    };
    let _ = c.begin_bar1_probe(g2, true);
    assert!(
        c.on_hello_and_verify_bar1(
            g2,
            Some(0xE000_0000),
            raw_bar1,
            console.phys_base,
            reserved,
            check,
        )
        .is_some()
    );
    assert!(c.park_venus(g2));
    assert_eq!(c.service().unwrap().parked_refs, 1);
    assert_eq!(c.service().unwrap().venus_refs, 0);
    assert_eq!(c.stop_idle(false), Err(StopIdleReject::ParkedCards));
    assert!(c.unpark_venus(g2));
    assert!(c.park_venus(g2));
    let end = c.end_parked(g2);
    assert!(end.matched_instance);
    assert!(!end.started_stopping);
    assert!(c.bar1().host_bar1_allowed());
    c.assert_invariants().unwrap();
}

#[test]
fn exhaustive_10000_step_multi_actor_interleaving_and_kernel_selftest_never_strand_bar1() {
    let report = run_bar1_teardown_race_selftest();
    assert!(report.ok, "{report:?}");
    assert_eq!(report.directed_cases_passed, 3);
    assert_eq!(report.interleaving_steps, 1_024);
    assert_eq!(report.stranded_teardown_count, 0);
    assert!(report.spawn_cycles >= 4);
    assert!(report.stale_releases_ignored >= 1);
    assert!(report.wait_yields_enforced >= 2);

    // Extended 10,000-step multi-seed interleaving across Venus apps, parked cards, host CranVR,
    // compute card, prewarm, stop_idle, BAR1 relocate, and VM crash/recovery.
    let (console, reserved, raw_bar1, check) = test_console_and_check();
    for seed in [
        0x1111_2222_3333_4444u64,
        0xDEAD_BEEF_CAFE_BABEu64,
        0xC4A0_5EED_0000_0433u64,
    ] {
        let mut c = GpuServiceBar1Coordinator::new();
        let mut app_a: Option<u64> = None;
        let mut app_b: Option<u64> = None;
        let mut parked_a: Option<u64> = None;
        let mut vr: Option<u64> = None;
        let mut card: Option<u64> = None;
        let mut stale: Option<u64> = None;
        let mut vm: Option<u64> = None;
        let mut probed = false;
        let mut rng = seed;

        for step in 0..3_500u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match ((rng >> 33) as usize) % 14 {
                0 => {
                    if app_a.is_none() {
                        match c.acquire_venus(false, false) {
                            GpuServiceAcquireOutcome::SpawnNew(id) => {
                                app_a = Some(id);
                                vm = Some(id);
                                probed = false;
                            }
                            GpuServiceAcquireOutcome::Reuse(id) => app_a = Some(id),
                            GpuServiceAcquireOutcome::Wait => {}
                            GpuServiceAcquireOutcome::Reject(r) => panic!("unexpected {r:?}"),
                        }
                    } else if let Some(id) = app_a.take() {
                        stale = Some(id);
                        let _ = c.release_venus(id);
                    }
                }
                1 => {
                    if app_b.is_none() {
                        match c.acquire_venus(false, false) {
                            GpuServiceAcquireOutcome::SpawnNew(id) => {
                                app_b = Some(id);
                                vm = Some(id);
                                probed = false;
                            }
                            GpuServiceAcquireOutcome::Reuse(id) => app_b = Some(id),
                            GpuServiceAcquireOutcome::Wait => {}
                            GpuServiceAcquireOutcome::Reject(r) => panic!("unexpected {r:?}"),
                        }
                    } else if let Some(id) = app_b.take() {
                        let _ = c.release_venus(id);
                    }
                }
                2 => {
                    if vr.is_none() {
                        match c.acquire_host_vr(false, false) {
                            GpuServiceAcquireOutcome::SpawnNew(id) => {
                                vr = Some(id);
                                vm = Some(id);
                                probed = false;
                            }
                            GpuServiceAcquireOutcome::Reuse(id) => vr = Some(id),
                            GpuServiceAcquireOutcome::Wait => {}
                            GpuServiceAcquireOutcome::Reject(r) => panic!("unexpected {r:?}"),
                        }
                    } else if let Some(id) = vr.take() {
                        let _ = c.release_host_vr(id, (rng & 1) != 0);
                    }
                }
                3 => {
                    if let Some(id) = vm {
                        c.on_host_nvenc_drained(id);
                    }
                }
                4 => {
                    if card.is_none() {
                        if let Ok(id) = c.card_enter() {
                            card = Some(id);
                        }
                    } else if let Some(id) = card.take() {
                        let _ = c.card_leave(id);
                    }
                }
                5 => {
                    if let Some(id) = app_a
                        && parked_a.is_none()
                        && c.park_venus(id)
                    {
                        app_a = None;
                        parked_a = Some(id);
                    } else if let Some(id) = parked_a.take() {
                        let _ = c.end_parked(id);
                    }
                }
                6 => {
                    if let Some(id) = c.prewarm_if_idle(false, false) {
                        vm = Some(id);
                        probed = false;
                    }
                }
                7 => {
                    let _ = c.stop_idle((rng & 2) != 0);
                }
                8 => {
                    if let Some(id) = vm
                        && !probed
                    {
                        match c.begin_bar1_probe(id, (rng & 4) != 0) {
                            Bar1ProbeStart::Probing { .. } | Bar1ProbeStart::Disjoint => {
                                probed = true;
                            }
                            Bar1ProbeStart::CancelledBeforeProbe => {
                                let _ = c.on_vm_exited(id, false);
                                vm = None;
                                if parked_a == Some(id) {
                                    parked_a = None;
                                }
                            }
                            Bar1ProbeStart::Unavailable => {
                                panic!(
                                    "seed={seed:#x} step={step}: BAR1 probe unexpectedly unavailable"
                                );
                            }
                        }
                    }
                }
                9 => {
                    if let Some(id) = vm
                        && probed
                    {
                        let _ = c.on_hello_and_verify_bar1(
                            id,
                            Some(0xE000_0000),
                            raw_bar1.clone(),
                            console.phys_base,
                            reserved,
                            check,
                        );
                    }
                }
                10 => {
                    if let Some(id) = vm
                        && c.service()
                            .is_some_and(|s| s.instance_id == id && s.stopping)
                    {
                        c.on_inner_guard_drop(id);
                        assert!(c.on_outer_guard_restore(id, true, false, true));
                        let _ = c.on_vm_exited(id, false);
                        vm = None;
                        probed = false;
                        if card == Some(id) {
                            card = None;
                        }
                        if parked_a == Some(id) {
                            parked_a = None;
                        }
                    }
                }
                11 => {
                    if let Some(old_id) = stale {
                        let _ = c.release_venus(old_id);
                        let _ = c.release_host_vr(old_id, true);
                        let _ = c.card_leave(old_id);
                        let _ = c.end_parked(old_id);
                    }
                }
                12 => {
                    if let Some(id) = vm
                        && probed
                    {
                        let arg = if (rng & 8) != 0 {
                            None
                        } else {
                            raw_bar1.clone()
                        };
                        let _ = c.on_bar1_changed(id, arg);
                    }
                }
                _ => {
                    if let Some(id) = vm
                        && (rng & 7) == 0
                    {
                        c.on_inner_guard_drop(id);
                        assert!(c.on_outer_guard_restore(id, true, false, true));
                        let _ = c.on_vm_exited(id, true);
                        vm = None;
                        probed = false;
                        if card == Some(id) {
                            card = None;
                        }
                        if parked_a == Some(id) {
                            parked_a = None;
                        }
                    }
                }
            }
            c.assert_invariants()
                .unwrap_or_else(|e| panic!("seed={seed:#x} step={step}: {e}"));
        }
    }
}

#[test]
fn bare_metal_shifted_bar1_and_resident_service_selftest_health() {
    use cranos_runtime::bar1_console::{Bar1SelftestLiveProbe, evaluate_bar1_selftest_live_health};

    // Unshifted QEMU idle path: both top and mid pixels must match and slot must be free.
    let qemu_ok = evaluate_bar1_selftest_live_health(&Bar1SelftestLiveProbe {
        selftest_ok: true,
        writes_allowed: true,
        teardown_suspended: false,
        slot_busy: false,
        service_resident_alive: false,
        shift_bytes: 0,
        top_shadow: Some(0x0011_2233),
        top_pixel: Some(0x0011_2233),
        mid_shadow: Some(0x0044_5566),
        mid_pixel: Some(0x0044_5566),
    });
    assert!(qemu_ok.ok && qemu_ok.pixels_match && qemu_ok.slot_healthy);

    // Real NVIDIA GSP bare-metal path: 64 KiB BAR1 shift puts top scanline out of BAR1 window
    // (`top_pixel = None`) while mid pixel matches and resident display-owning service holds slot.
    let bare_metal_ok = evaluate_bar1_selftest_live_health(&Bar1SelftestLiveProbe {
        selftest_ok: true,
        writes_allowed: true,
        teardown_suspended: false,
        slot_busy: true,
        service_resident_alive: true,
        shift_bytes: 65536,
        top_shadow: Some(13032698),
        top_pixel: None,
        mid_shadow: Some(15908785),
        mid_pixel: Some(15908785),
    });
    assert!(bare_metal_ok.ok && bare_metal_ok.pixels_match && bare_metal_ok.slot_healthy);

    // Fail-closed: leaked slot_busy with no live service must fail.
    let leaked_slot = evaluate_bar1_selftest_live_health(&Bar1SelftestLiveProbe {
        selftest_ok: true,
        writes_allowed: true,
        teardown_suspended: false,
        slot_busy: true,
        service_resident_alive: false,
        shift_bytes: 65536,
        top_shadow: Some(13032698),
        top_pixel: None,
        mid_shadow: Some(15908785),
        mid_pixel: Some(15908785),
    });
    assert!(!leaked_slot.ok && !leaked_slot.slot_healthy);

    // Fail-closed: unshifted missing top pixel or mismatched mid pixel must fail.
    let missing_top = evaluate_bar1_selftest_live_health(&Bar1SelftestLiveProbe {
        selftest_ok: true,
        writes_allowed: true,
        teardown_suspended: false,
        slot_busy: false,
        service_resident_alive: false,
        shift_bytes: 0,
        top_shadow: Some(1),
        top_pixel: None,
        mid_shadow: Some(2),
        mid_pixel: Some(2),
    });
    assert!(!missing_top.ok && !missing_top.pixels_match);

    let bad_mid = evaluate_bar1_selftest_live_health(&Bar1SelftestLiveProbe {
        selftest_ok: true,
        writes_allowed: true,
        teardown_suspended: false,
        slot_busy: true,
        service_resident_alive: true,
        shift_bytes: 65536,
        top_shadow: Some(1),
        top_pixel: None,
        mid_shadow: Some(2),
        mid_pixel: Some(3),
    });
    assert!(!bad_mid.ok && !bad_mid.pixels_match);
}
