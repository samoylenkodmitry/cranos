// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 35
// (`vtx_ap_handback_wait_hiber_gate`, `CRNVTX35`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_ap_handback_wait_hiber_gate::{
    ApDekkerReleaseSpec, ApDrainParkSpec, ApHandbackError, ApPoolAttachSpec,
    CRNVTX35_RECEIPT_BYTES, CrnVtx35ReceiptSealer, CrnVtx35Telemetry, DiskShareKind,
    HiberEjectEvent, HiberProbeError, HiberProbeSpec, Receipt35Error, VTX_ACTIVE_PSTATE_P0,
    VTX_IDLE_PSTATE_P2, VTX_MAX_DESKTOP_CORE_WAIT_US, VTX_MAX_HANDBACK_IDLE_DELTA_MW,
    VTX_MAX_HIBER_DESKTOP_STALL_US, VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US,
    VTX_MAX_WALL_ACCOUNTING_GAP_US, VTX_SYNC_HIBER_STALL_THRESHOLD_US,
    VtxApHandbackWaitHiberSummary, VtxDrainedApHandbackReaperGate, VtxFilesHiberProbeIsolationGate,
    VtxWarmStartWaitBudgetGate, WarmStartWaitSample, WarmWaitError,
    verify_crnvtx35_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

#[expect(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (usize, usize, usize, R) {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    DEALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let res = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let a = ALLOC_COUNT.with(Cell::get);
    let d = DEALLOC_COUNT.with(Cell::get);
    let r = REALLOC_COUNT.with(Cell::get);
    (a, d, r, res)
}

fn assert_counting_alloc_live() {
    let (a, d, _r, ()) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    });
    assert!(
        a >= 1 && d >= 1,
        "CountingAlloc hardened canary must observe alloc+dealloc, got ({a}, {d})"
    );
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(113)) ^ 0x35;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(47)
            .wrapping_add((i as u8).wrapping_mul(31))
            ^ 0xD5;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx35Telemetry {
    let d = digest_u32(19);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx35Telemetry {
        all_4_simultaneous: true,
        dekker_cc6_verified: true,
        prefix_json_preserved_ok: true,
        hiber_windows_only_verified: true,
        reaped_aps_ok: 160,
        dekker_wakes_ok: 160,
        pstate_reconciled_aps: 160,
        max_awake_handback_spin_aps: 0,
        max_post_handback_idle_delta_mw: 380,
        warm_starts_audited_ok: 160,
        max_desktop_core_wait_us: 4_800,
        max_unattributed_guest_wait_us: 95_000,
        hiber_probes_ok: 160,
        hiber_eject_cleanups_ok: 80,
        max_hiber_desktop_stall_us: 1_900,
        interactive_p99_us: 1_240,
        total_invalid_probes_rejected: 1_120,
        workload_sha256: d,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxApHandbackWaitHiberSummary {
    VtxApHandbackWaitHiberSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        handback_host_apic: 0,
        ovmf_wait_host_apic: 1,
        hiber_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 161,
        ovmf_vpid: 162,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 1_150,
        interactive_budget_violations: 0,
        reaped_aps_ok: 160,
        dekker_wakes_ok: 160,
        pstate_reconciled_aps: 160,
        max_awake_handback_spin_aps: 0,
        max_post_handback_idle_delta_mw: 420,
        unreleased_spin_rejects: 80,
        dekker_wake_miss_rejects: 80,
        stale_pstate_rejects: 80,
        idle_power_jump_rejects: 80,
        leaked_unreaped_aps: 0,
        warm_starts_audited_ok: 160,
        max_desktop_core_wait_us: 6_200,
        max_unattributed_guest_wait_us: 112_000,
        desktop_wait_budget_rejects: 80,
        unattributed_stall_rejects: 80,
        forged_negative_wait_rejects: 80,
        unaccounted_gap_rejects: 80,
        hiber_probes_ok: 160,
        hiber_eject_cleanups_ok: 80,
        revoked_pending_hiber_probes: 80,
        max_hiber_desktop_stall_us: 2_400,
        non_windows_disk_rejects: 240,
        sync_desktop_stall_rejects: 240,
        leaked_pending_hiber_probes: 0,
        total_invalid_probes_rejected: 1_120,
        prefix_json_preserved_ok: true,
        crnvtx35_receipt_ok: true,
        crnvtx35_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_ap_handback_wait_hiber_end_to_end() {
    assert_counting_alloc_live();

    // 1. Drained 8-vCPU pool AP reaping + Dekker CC6/HLT sleep + P2/CPB reconciliation
    let mut reap = VtxDrainedApHandbackReaperGate::new(11_400).unwrap();
    for cycle in 1..=20u32 {
        for ap in 1..=8u16 {
            reap.attach_guest_worker(ApPoolAttachSpec {
                ap_id: ap,
                vm_id: 100 + cycle,
                pooled_vms_active: 2,
                pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                cpb_dis: false,
            })
            .unwrap();
        }
        assert_eq!(reap.active_unreaped_aps(), 8);
        for ap in 1..=8u16 {
            reap.park_drained_worker_cc6(ApDrainParkSpec {
                ap_id: ap,
                pooled_vms_remaining: 1,
                ap_in_cc6: true,
                busy_spinning: false,
            })
            .unwrap();
        }
        assert_eq!(reap.sleeping_cc6_aps(), 8);
        for ap in 1..=8u16 {
            let delta = reap
                .release_and_reconcile_handback(ApDekkerReleaseSpec {
                    ap_id: ap,
                    dekker_seqcst_observed: true,
                    ipi_delivered: true,
                    pstate_reconciled_after_release: true,
                    pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                    cpb_dis_after: true,
                    post_handback_idle_mw: 11_400 + u32::from(ap) * 40,
                    baseline_idle_mw: 11_400,
                })
                .unwrap();
            assert!(delta <= VTX_MAX_HANDBACK_IDLE_DELTA_MW);
        }
        assert_eq!(reap.active_unreaped_aps(), 0);
        assert_eq!(reap.sleeping_cc6_aps(), 0);
    }
    assert_eq!(reap.reaped_aps_ok, 160);
    assert_eq!(reap.dekker_wakes_ok, 160);
    assert_eq!(reap.pstate_reconciled_aps, 160);
    assert_eq!(reap.max_awake_handback_spin_aps, 0);
    assert_eq!(reap.max_post_handback_idle_delta_mw, 320);

    // Verify prefix-safe status JSON on reaper
    let mut rbuf = [0u8; 256];
    let rpref = b"{\"ap_reap\":";
    rbuf[..rpref.len()].copy_from_slice(rpref);
    let rend = reap
        .append_status_json_into(&mut rbuf, rpref.len())
        .unwrap();
    rbuf[rend] = b'}';
    let rstr = core::str::from_utf8(&rbuf[..=rend]).unwrap();
    assert!(rstr.starts_with("{\"ap_reap\":{\"reaped\":160,\"dekker\":160,\"spin\":0,"));
    assert!(rstr.ends_with(",\"unreaped\":0}}"));

    // 2. Warm guest start wait-budget decomposition
    let mut wait = VtxWarmStartWaitBudgetGate::new();
    for g in 1..=160u32 {
        let desk = 2_000 + u64::from(g % 60) * 100;
        let unattr = 40_000 + u64::from(g % 100) * 1_000;
        let disk = 25_000;
        let cpu = 180_000;
        let wall = cpu + disk + desk + unattr + 1_200;
        let tot_wait = wait
            .audit_warm_start(WarmStartWaitSample {
                guest_id: g,
                wall_us: wall,
                cpu_active_us: cpu,
                disk_read_us: disk,
                desktop_core_wait_us: desk,
                unattributed_guest_wait_us: unattr,
                signed_interval_underflow: false,
            })
            .unwrap();
        assert_eq!(tot_wait, disk + desk + unattr);
    }
    assert_eq!(wait.warm_starts_audited_ok, 160);
    assert!(wait.max_desktop_core_wait_us <= VTX_MAX_DESKTOP_CORE_WAIT_US);
    assert!(wait.max_unattributed_guest_wait_us <= VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US);

    let mut wbuf = [0u8; 256];
    let wpref = b"{\"warm_wait\":";
    wbuf[..wpref.len()].copy_from_slice(wpref);
    let wend = wait
        .append_status_json_into(&mut wbuf, wpref.len())
        .unwrap();
    wbuf[wend] = b'}';
    let wstr = core::str::from_utf8(&wbuf[..=wend]).unwrap();
    assert!(wstr.starts_with("{\"warm_wait\":{\"starts\":160,"));

    // 3. Non-blocking Files-window hibernation probe isolation (Windows-shared disks only)
    let mut hiber = VtxFilesHiberProbeIsolationGate::new();
    for i in 1..=160u32 {
        hiber
            .start_hiber_probe(HiberProbeSpec {
                probe_id: i,
                disk_id: 1,
                share_kind: DiskShareKind::WindowsShared,
                non_blocking_worker: true,
                desktop_stall_us: 300 + u64::from(i % 20) * 50,
            })
            .unwrap();
        let present = hiber.complete_hiber_probe(i, (i & 1) == 0).unwrap();
        assert_eq!(present, (i & 1) == 0);
    }
    for e in 1..=80u32 {
        let pid = 10_000 + e;
        hiber
            .start_hiber_probe(HiberProbeSpec {
                probe_id: pid,
                disk_id: 2,
                share_kind: DiskShareKind::WindowsShared,
                non_blocking_worker: true,
                desktop_stall_us: 900,
            })
            .unwrap();
        let revoked = hiber
            .handle_disk_eject_during_probe(HiberEjectEvent {
                disk_id: 2,
                desktop_stall_us: 1_200 + u64::from(e % 20) * 80,
                sync_blocked_desktop: false,
            })
            .unwrap();
        assert_eq!(revoked, 1);
    }
    assert_eq!(hiber.hiber_probes_ok, 160);
    assert_eq!(hiber.hiber_eject_cleanups_ok, 80);
    assert_eq!(hiber.revoked_pending_hiber_probes, 80);
    assert_eq!(hiber.active_pending_probes(), 0);
    assert!(hiber.max_hiber_desktop_stall_us <= VTX_MAX_HIBER_DESKTOP_STALL_US);

    let mut hbuf = [0u8; 256];
    let hpref = b"{\"hiber\":";
    hbuf[..hpref.len()].copy_from_slice(hpref);
    let hend = hiber
        .append_status_json_into(&mut hbuf, hpref.len())
        .unwrap();
    hbuf[hend] = b'}';
    let hstr = core::str::from_utf8(&hbuf[..=hend]).unwrap();
    assert!(hstr.starts_with("{\"hiber\":{\"hiber_ok\":160,\"ejects\":80,"));
    assert!(hstr.ends_with(",\"pending\":0}}"));

    // 4. CRNVTX35 160-byte AEAD receipt round-trip & 1-bit tamper rejection
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx35ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
    assert_eq!(
        sealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX35_RECEIPT_BYTES
    );
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(verify_crnvtx35_receipt_noalloc(&key, &rcpt).unwrap(), telem);
    for byte_idx in [0usize, 8, 12, 32, 96, 144, 159] {
        let mut bad = rcpt;
        bad[byte_idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing & prefix-safe JSON writers
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 3072];
    let jn = sum.write_json_into(&mut jbuf).unwrap();
    let jstr = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(jstr.starts_with("{\"supported\": true, \"ok\": true,"));
    assert!(jstr.contains("\"reaped_aps_ok\": 160"));
    assert!(jstr.contains("\"max_awake_handback_spin_aps\": 0"));
    assert!(jstr.contains("\"max_desktop_core_wait_us\": 6200"));
    assert!(jstr.contains("\"max_hiber_desktop_stall_us\": 2400"));
    assert!(jstr.contains("\"crnvtx35_receipt_ok\": true"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"p35\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = sum.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(pend - pref.len(), jn);
}

#[test]
fn vtx_ap_handback_wait_hiber_zero_alloc_canary_12k() {
    assert_counting_alloc_live();

    let mut reap = VtxDrainedApHandbackReaperGate::new(11_400).unwrap();
    let mut wait = VtxWarmStartWaitBudgetGate::new();
    let mut hiber = VtxFilesHiberProbeIsolationGate::new();
    let mut sealer = CrnVtx35ReceiptSealer::new(sample_key()).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
    let mut rbuf = [0u8; 256];
    let mut wbuf = [0u8; 256];
    let mut hbuf = [0u8; 256];
    let mut jbuf = [0u8; 3072];

    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0u64;
        for i in 1..=1_500u32 {
            // 3 ops: attach -> CC6 park -> Dekker release/reconcile
            let ap = ((i % 8) + 1) as u16;
            reap.attach_guest_worker(ApPoolAttachSpec {
                ap_id: ap,
                vm_id: i,
                pooled_vms_active: 2,
                pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                cpb_dis: false,
            })
            .unwrap();
            reap.park_drained_worker_cc6(ApDrainParkSpec {
                ap_id: ap,
                pooled_vms_remaining: 1,
                ap_in_cc6: true,
                busy_spinning: false,
            })
            .unwrap();
            let _ = reap
                .release_and_reconcile_handback(ApDekkerReleaseSpec {
                    ap_id: ap,
                    dekker_seqcst_observed: true,
                    ipi_delivered: true,
                    pstate_reconciled_after_release: true,
                    pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                    cpb_dis_after: true,
                    post_handback_idle_mw: 11_700,
                    baseline_idle_mw: 11_400,
                })
                .unwrap();

            // 1 op: warm-start wait decomposition audit
            let _ = wait
                .audit_warm_start(WarmStartWaitSample {
                    guest_id: i,
                    wall_us: 310_000,
                    cpu_active_us: 180_000,
                    disk_read_us: 25_000,
                    desktop_core_wait_us: 4_500,
                    unattributed_guest_wait_us: 99_500,
                    signed_interval_underflow: false,
                })
                .unwrap();

            // 2 ops: non-blocking hibernation probe start + complete
            hiber
                .start_hiber_probe(HiberProbeSpec {
                    probe_id: i,
                    disk_id: 1,
                    share_kind: DiskShareKind::WindowsShared,
                    non_blocking_worker: true,
                    desktop_stall_us: 800,
                })
                .unwrap();
            let _ = hiber.complete_hiber_probe(i, false).unwrap();

            // 3 ops: CRNVTX35 AEAD seal + verify + JSON writers
            let _ = sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let decoded = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            black_box(decoded.reaped_aps_ok);
            let _ = reap.append_status_json_into(&mut rbuf, 0).unwrap();
            let _ = wait.append_status_json_into(&mut wbuf, 0).unwrap();
            let _ = hiber.append_status_json_into(&mut hbuf, 0).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });

    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 35 hot path must perform (0, 0, 0) allocs across 13,500 ops, got ({a}, {d}, {r})"
    );
    assert_eq!(reap.active_unreaped_aps(), 0);
    assert_eq!(hiber.active_pending_probes(), 0);
}

#[test]
fn vtx_ap_handback_wait_hiber_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let mut rejected = 0u64;

    // 1. AP Handback Reaper adversarial matrix: 80 * 6 = 480 probes
    assert_eq!(
        VtxDrainedApHandbackReaperGate::new(0),
        Err(ApHandbackError::InvalidParams)
    );
    rejected += 1;
    let mut reap = VtxDrainedApHandbackReaperGate::new(11_400).unwrap();
    for i in 1..=80u32 {
        let ap = ((i % 8) + 1) as u16;
        reap.attach_guest_worker(ApPoolAttachSpec {
            ap_id: ap,
            vm_id: i,
            pooled_vms_active: 2,
            pstate_ctl: VTX_ACTIVE_PSTATE_P0,
            cpb_dis: false,
        })
        .unwrap();

        // Busy-spinning unreleased AP rejected
        assert_eq!(
            reap.park_drained_worker_cc6(ApDrainParkSpec {
                ap_id: ap,
                pooled_vms_remaining: 1,
                ap_in_cc6: false,
                busy_spinning: true,
            }),
            Err(ApHandbackError::UnreleasedApSpinForbidden)
        );
        rejected += 1;

        // Releasing before CC6 park rejected
        assert_eq!(
            reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                ap_id: ap,
                dekker_seqcst_observed: true,
                ipi_delivered: true,
                pstate_reconciled_after_release: true,
                pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                post_handback_idle_mw: 11_600,
                baseline_idle_mw: 11_400,
            }),
            Err(ApHandbackError::InvalidStateTransition)
        );
        rejected += 1;

        // Park cleanly into CC6
        reap.park_drained_worker_cc6(ApDrainParkSpec {
            ap_id: ap,
            pooled_vms_remaining: 1,
            ap_in_cc6: true,
            busy_spinning: false,
        })
        .unwrap();

        // Missed Dekker SeqCst / IPI wake rejected
        assert_eq!(
            reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                ap_id: ap,
                dekker_seqcst_observed: false,
                ipi_delivered: true,
                pstate_reconciled_after_release: true,
                pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                post_handback_idle_mw: 11_600,
                baseline_idle_mw: 11_400,
            }),
            Err(ApHandbackError::DekkerWakeMissed)
        );
        rejected += 1;

        // Stale P0 core rejected
        assert_eq!(
            reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                ap_id: ap,
                dekker_seqcst_observed: true,
                ipi_delivered: true,
                pstate_reconciled_after_release: true,
                pstate_ctl_after: VTX_ACTIVE_PSTATE_P0,
                cpb_dis_after: false,
                post_handback_idle_mw: 11_600,
                baseline_idle_mw: 11_400,
            }),
            Err(ApHandbackError::StalePstateOrBoost)
        );
        rejected += 1;

        // Pre-release reconciliation (wrong order) rejected
        assert_eq!(
            reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                ap_id: ap,
                dekker_seqcst_observed: true,
                ipi_delivered: true,
                pstate_reconciled_after_release: false,
                pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                post_handback_idle_mw: 11_600,
                baseline_idle_mw: 11_400,
            }),
            Err(ApHandbackError::StalePstateOrBoost)
        );
        rejected += 1;

        // Idle power jump > 1,500 mW rejected
        assert_eq!(
            reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                ap_id: ap,
                dekker_seqcst_observed: true,
                ipi_delivered: true,
                pstate_reconciled_after_release: true,
                pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                post_handback_idle_mw: 11_400 + VTX_MAX_HANDBACK_IDLE_DELTA_MW + 1,
                baseline_idle_mw: 11_400,
            }),
            Err(ApHandbackError::IdlePowerJumpExceeded)
        );
        rejected += 1;

        // Clean release to reset slot
        reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
            ap_id: ap,
            dekker_seqcst_observed: true,
            ipi_delivered: true,
            pstate_reconciled_after_release: true,
            pstate_ctl_after: VTX_IDLE_PSTATE_P2,
            cpb_dis_after: true,
            post_handback_idle_mw: 11_650,
            baseline_idle_mw: 11_400,
        })
        .unwrap();
    }
    assert_eq!(reap.active_unreaped_aps(), 0);
    assert_eq!(reap.max_awake_handback_spin_aps, 0);

    // 2. Warm Start Wait Decomposition adversarial matrix: 80 * 5 = 400 probes
    let mut wait = VtxWarmStartWaitBudgetGate::new();
    for i in 1..=80u32 {
        // Forged negative interval
        assert_eq!(
            wait.audit_warm_start(WarmStartWaitSample {
                guest_id: i,
                wall_us: 250_000,
                cpu_active_us: 150_000,
                disk_read_us: 20_000,
                desktop_core_wait_us: 3_000,
                unattributed_guest_wait_us: 76_000,
                signed_interval_underflow: true,
            }),
            Err(WarmWaitError::ForgedNegativeWaitInterval)
        );
        rejected += 1;

        // cpu + wait > wall overflow
        assert_eq!(
            wait.audit_warm_start(WarmStartWaitSample {
                guest_id: i,
                wall_us: 200_000,
                cpu_active_us: 160_000,
                disk_read_us: 30_000,
                desktop_core_wait_us: 5_000,
                unattributed_guest_wait_us: 20_000,
                signed_interval_underflow: false,
            }),
            Err(WarmWaitError::AccountingOverflowOrGap)
        );
        rejected += 1;

        // Unaccounted wall-time gap > 5,000 us
        assert_eq!(
            wait.audit_warm_start(WarmStartWaitSample {
                guest_id: i,
                wall_us: 400_000,
                cpu_active_us: 150_000,
                disk_read_us: 20_000,
                desktop_core_wait_us: 3_000,
                unattributed_guest_wait_us: 400_000
                    - 173_000
                    - VTX_MAX_WALL_ACCOUNTING_GAP_US
                    - 500,
                signed_interval_underflow: false,
            }),
            Err(WarmWaitError::AccountingOverflowOrGap)
        );
        rejected += 1;

        // Desktop core wait > 12,000 us
        assert_eq!(
            wait.audit_warm_start(WarmStartWaitSample {
                guest_id: i,
                wall_us: 250_000,
                cpu_active_us: 150_000,
                disk_read_us: 20_000,
                desktop_core_wait_us: VTX_MAX_DESKTOP_CORE_WAIT_US + 1,
                unattributed_guest_wait_us: 67_000,
                signed_interval_underflow: false,
            }),
            Err(WarmWaitError::DesktopCoreWaitExceeded)
        );
        rejected += 1;

        // Unattributed guest timer/IPC stall > 220,000 us
        assert_eq!(
            wait.audit_warm_start(WarmStartWaitSample {
                guest_id: i,
                wall_us: 450_000,
                cpu_active_us: 150_000,
                disk_read_us: 20_000,
                desktop_core_wait_us: 4_000,
                unattributed_guest_wait_us: VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US + 55_000,
                signed_interval_underflow: false,
            }),
            Err(WarmWaitError::UnattributedGuestWaitExceeded)
        );
        rejected += 1;
    }

    // 3. Files-window hibernation probe isolation adversarial matrix: 80 * 5 = 400 probes
    let mut hiber = VtxFilesHiberProbeIsolationGate::new();
    for i in 1..=80u32 {
        for forbidden_kind in [
            DiskShareKind::LinuxOnly,
            DiskShareKind::CranosSystem,
            DiskShareKind::ExternalUsbNonWindows,
        ] {
            assert_eq!(
                hiber.start_hiber_probe(HiberProbeSpec {
                    probe_id: i,
                    disk_id: 3,
                    share_kind: forbidden_kind,
                    non_blocking_worker: true,
                    desktop_stall_us: 500,
                }),
                Err(HiberProbeError::NonWindowsDiskProbeForbidden)
            );
            rejected += 1;
        }
        // Synchronous > 50 ms disk stall on probe rejected
        assert_eq!(
            hiber.start_hiber_probe(HiberProbeSpec {
                probe_id: 1000 + i,
                disk_id: 1,
                share_kind: DiskShareKind::WindowsShared,
                non_blocking_worker: false,
                desktop_stall_us: VTX_SYNC_HIBER_STALL_THRESHOLD_US + 10_000,
            }),
            Err(HiberProbeError::SyncDesktopStallForbidden)
        );
        rejected += 1;

        // Synchronous desktop stall during USB/NVMe eject rejected
        assert_eq!(
            hiber.handle_disk_eject_during_probe(HiberEjectEvent {
                disk_id: 2,
                desktop_stall_us: VTX_MAX_HIBER_DESKTOP_STALL_US + 1,
                sync_blocked_desktop: true,
            }),
            Err(HiberProbeError::SyncDesktopStallForbidden)
        );
        rejected += 1;
    }
    assert_eq!(hiber.active_pending_probes(), 0);

    // 4. CRNVTX35 receipt tamper & summary negative mutators
    assert!(matches!(
        CrnVtx35ReceiptSealer::new([0u8; 32]),
        Err(Receipt35Error::InvalidKey)
    ));
    rejected += 1;
    let key = sample_key();
    let mut sealer = CrnVtx35ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
    sealer
        .encode_receipt_into(&sample_telemetry(), &mut rcpt)
        .unwrap();
    let mut bad_magic = rcpt;
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_magic),
        Err(Receipt35Error::BadMagic)
    );
    rejected += 1;
    let mut bad_ver = rcpt;
    bad_ver[8] = 99;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_ver),
        Err(Receipt35Error::UnsupportedVersion)
    );
    rejected += 1;
    let mut bad_tag = rcpt;
    bad_tag[155] ^= 0x04;
    assert_eq!(
        verify_crnvtx35_receipt_noalloc(&key, &bad_tag),
        Err(Receipt35Error::AuthFailed)
    );
    rejected += 1;

    let base = valid_summary();
    let mutators: [fn(&mut VtxApHandbackWaitHiberSummary); 16] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.hiber_host_apic = s.handback_host_apic,
        |s| s.interactive_p99_us = 8_333,
        |s| s.max_awake_handback_spin_aps = 1,
        |s| s.max_post_handback_idle_delta_mw = VTX_MAX_HANDBACK_IDLE_DELTA_MW + 1,
        |s| s.dekker_wakes_ok = s.reaped_aps_ok - 1,
        |s| s.pstate_reconciled_aps = s.reaped_aps_ok - 1,
        |s| s.leaked_unreaped_aps = 1,
        |s| s.max_desktop_core_wait_us = VTX_MAX_DESKTOP_CORE_WAIT_US + 1,
        |s| s.max_unattributed_guest_wait_us = VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US + 1,
        |s| s.max_hiber_desktop_stall_us = VTX_MAX_HIBER_DESKTOP_STALL_US + 1,
        |s| s.leaked_pending_hiber_probes = 1,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.crnvtx35_receipt_ok = false,
        |s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut bad = base.clone();
        m(&mut bad);
        assert!(!bad.verify());
        rejected += 1;
    }

    assert!(
        rejected >= 1_280,
        "expected >= 1280 adversarial probes, got {rejected}"
    );
}

#[test]
#[ignore]
fn bench_vtx_ap_handback_wait_hiber_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut reap = VtxDrainedApHandbackReaperGate::new(11_400).unwrap();
        let mut wait = VtxWarmStartWaitBudgetGate::new();
        let mut hiber = VtxFilesHiberProbeIsolationGate::new();
        let mut sealer = CrnVtx35ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
        let mut rbuf = [0u8; 256];
        let mut jbuf = [0u8; 3072];
        let mut checksum = 0x3535_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let ap = ((i % 8) + 1) as u16;
                reap.attach_guest_worker(ApPoolAttachSpec {
                    ap_id: ap,
                    vm_id: i,
                    pooled_vms_active: 2,
                    pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                    cpb_dis: false,
                })
                .unwrap();
                reap.park_drained_worker_cc6(ApDrainParkSpec {
                    ap_id: ap,
                    pooled_vms_remaining: 1,
                    ap_in_cc6: true,
                    busy_spinning: false,
                })
                .unwrap();
                let delta = reap
                    .release_and_reconcile_handback(ApDekkerReleaseSpec {
                        ap_id: ap,
                        dekker_seqcst_observed: true,
                        ipi_delivered: true,
                        pstate_reconciled_after_release: true,
                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                        cpb_dis_after: true,
                        post_handback_idle_mw: 11_650,
                        baseline_idle_mw: 11_400,
                    })
                    .unwrap();
                let rn = reap.append_status_json_into(&mut rbuf, 0).unwrap();
                let wt = wait
                    .audit_warm_start(WarmStartWaitSample {
                        guest_id: i,
                        wall_us: 300_000,
                        cpu_active_us: 175_000,
                        disk_read_us: 25_000,
                        desktop_core_wait_us: 4_000,
                        unattributed_guest_wait_us: 95_000,
                        signed_interval_underflow: false,
                    })
                    .unwrap();
                hiber
                    .start_hiber_probe(HiberProbeSpec {
                        probe_id: i,
                        disk_id: 1,
                        share_kind: DiskShareKind::WindowsShared,
                        non_blocking_worker: true,
                        desktop_stall_us: 750,
                    })
                    .unwrap();
                let _ = hiber.complete_hiber_probe(i, false).unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(delta)
                    ^ (rn as u64)
                    ^ wt
                    ^ u64::from(info.reaped_aps_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut reap = VtxDrainedApHandbackReaperGate::new(11_400).unwrap();
        let mut wait = VtxWarmStartWaitBudgetGate::new();
        let mut hiber = VtxFilesHiberProbeIsolationGate::new();
        let mut sealer = CrnVtx35ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3535_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let ap = ((i % 8) + 1) as u16;
                reap.attach_guest_worker(ApPoolAttachSpec {
                    ap_id: ap,
                    vm_id: i,
                    pooled_vms_active: 2,
                    pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                    cpb_dis: false,
                })
                .unwrap();
                reap.park_drained_worker_cc6(ApDrainParkSpec {
                    ap_id: ap,
                    pooled_vms_remaining: 1,
                    ap_in_cc6: true,
                    busy_spinning: false,
                })
                .unwrap();
                let delta = reap
                    .release_and_reconcile_handback(ApDekkerReleaseSpec {
                        ap_id: ap,
                        dekker_seqcst_observed: true,
                        ipi_delivered: true,
                        pstate_reconciled_after_release: true,
                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                        cpb_dis_after: true,
                        post_handback_idle_mw: 11_650,
                        baseline_idle_mw: 11_400,
                    })
                    .unwrap();
                let mut rbuf = vec![0u8; 256];
                let rn = reap.append_status_json_into(&mut rbuf, 0).unwrap();
                let wt = wait
                    .audit_warm_start(WarmStartWaitSample {
                        guest_id: i,
                        wall_us: 300_000,
                        cpu_active_us: 175_000,
                        disk_read_us: 25_000,
                        desktop_core_wait_us: 4_000,
                        unattributed_guest_wait_us: 95_000,
                        signed_interval_underflow: false,
                    })
                    .unwrap();
                hiber
                    .start_hiber_probe(HiberProbeSpec {
                        probe_id: i,
                        disk_id: 1,
                        share_kind: DiskShareKind::WindowsShared,
                        non_blocking_worker: true,
                        desktop_stall_us: 750,
                    })
                    .unwrap();
                let _ = hiber.complete_hiber_probe(i, false).unwrap();
                let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx35_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 3072];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(delta)
                    ^ (rn as u64)
                    ^ wt
                    ^ u64::from(info.reaped_aps_ok)
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1_ns, a1_al, a1_ck) = run_zero_alloc();
    let (b1_ns, b1_al, b1_ck) = run_naive_alloc();
    let (a2_ns, a2_al, a2_ck) = run_zero_alloc();
    let (b2_ns, b2_al, b2_ck) = run_naive_alloc();

    assert_eq!(a1_al, 0);
    assert_eq!(a2_al, 0);
    assert!(b1_al >= ITERS * 4);
    assert!(b2_al >= ITERS * 4);
    assert_eq!(a1_ck, b1_ck);
    assert_eq!(a1_ck, a2_ck);
    assert_eq!(a2_ck, b2_ck);
    assert_ne!(a1_ck, 0);

    let a_avg = (a1_ns + a2_ns) as f64 / (2.0 * ITERS as f64);
    let b_avg = (b1_ns + b2_ns) as f64 / (2.0 * ITERS as f64);
    let speedup = b_avg / a_avg.max(1.0);
    println!(
        "Phase 35 ABAB ({ITERS} cycles x 8 ops [ApReap+WaitAudit+HiberProbe+CRNVTX35 AEAD+JSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
