// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 36
// (`vtx_rcu_wait_cache_wake_gate`, `CRNVTX36`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_rcu_wait_cache_wake_gate::{
    CRNVTX36_RECEIPT_BYTES, ContainerCacheAudit, CrnVtx36ReceiptSealer, CrnVtx36Telemetry,
    FontIconCacheError, IdleWaitSegment, RcuWaitError, Receipt36Error, ResidentApIdleSample,
    ResidentServiceRole, ResidentTicklessError, VTX_COALESCE_INTER_WAIT_US,
    VTX_HOST_FONT_LEAK_THRESHOLD, VTX_IDLE_AUDIT_WINDOW_SECS, VTX_MAX_CONTAINER_FONT_COUNT,
    VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US, VTX_MAX_FONT_SCAN_US, VTX_MAX_RESIDENT_WAKE_HZ_TENTHS,
    VTX_MAX_RESIDENT_WAKES_PER_60S, VTX_MAX_TOTAL_COALESCED_IDLE_WAIT_US,
    VTX_MIN_CC6_RESIDENCY_BPS, VTX_POLL_STORM_HZ_THRESHOLD, VTX_RESIDENT_IDLE_PSTATE_P2,
    VTX_UNCACHED_SCAN_SPIKE_US, VTX_UNEXPEDITED_MOUNT_REJECT_US, VtxContainerFontIconCacheGate,
    VtxRcuCoalescedWaitGate, VtxRcuWaitCacheWakeSummary, VtxResidentServiceTicklessGate,
    WaitWakeCause, verify_crnvtx36_receipt_noalloc,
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
        *b = ((i as u8).wrapping_mul(127)) ^ 0x36;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(53)
            .wrapping_add((i as u8).wrapping_mul(37))
            ^ 0xC6;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx36Telemetry {
    let d = digest_u32(23);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx36Telemetry {
        all_4_simultaneous: true,
        rcu_coalescing_verified: true,
        prefix_json_preserved_ok: true,
        tickless_resident_verified: true,
        launches_verified_ok: 160,
        max_coalesced_stall_us: 13_500,
        max_launch_total_idle_wait_us: 48_000,
        cached_starts_verified_ok: 160,
        max_font_count_accepted: 96,
        max_font_scan_us: 8_400,
        gpu_service_audits_ok: 100,
        storage_service_audits_ok: 100,
        max_resident_wake_hz_tenths: 112,
        min_cc6_residency_bps: 9_940,
        interactive_p99_us: 720,
        total_invalid_probes_rejected: 1_200,
        workload_sha256: d,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxRcuWaitCacheWakeSummary {
    VtxRcuWaitCacheWakeSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        rcu_wait_host_apic: 0,
        ovmf_cache_host_apic: 1,
        tickless_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 171,
        ovmf_vpid: 172,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 690,
        interactive_budget_violations: 0,
        launches_verified_ok: 160,
        coalesced_merges_ok: 160,
        max_coalesced_stall_us: 14_200,
        max_launch_total_idle_wait_us: 52_000,
        fragmentation_bypass_rejects: 80,
        unexpedited_rcu_stall_rejects: 160,
        missing_attribution_rejects: 80,
        total_idle_budget_rejects: 80,
        leaked_open_launches: 0,
        cached_starts_verified_ok: 160,
        max_font_count_accepted: 96,
        max_font_scan_us: 9_200,
        stale_font_cache_rejects: 80,
        missing_icon_cache_rejects: 80,
        host_font_leak_rejects: 160,
        scan_spike_rejects: 80,
        gpu_service_audits_ok: 100,
        storage_service_audits_ok: 100,
        max_resident_wake_hz_tenths: 115,
        min_cc6_residency_bps: 9_935,
        poll_storm_rejects: 80,
        residency_drop_rejects: 80,
        stale_pstate_rejects: 80,
        unretired_timer_rejects: 80,
        total_invalid_probes_rejected: 1_200,
        prefix_json_preserved_ok: true,
        crnvtx36_receipt_ok: true,
        crnvtx36_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_rcu_wait_cache_wake_end_to_end() {
    assert_counting_alloc_live();

    // 1. Core 0: Coalesced idle-wait classification & expedited RCU mount grace-period gate
    let mut rcu = VtxRcuCoalescedWaitGate::new();
    for launch in 1..=160u32 {
        rcu.begin_launch(launch).unwrap();
        // Segment A: 5 ms expedited RCU mount wait
        let run1 = rcu
            .record_wait_segment(IdleWaitSegment {
                launch_id: launch,
                idle_us: 5_000,
                gap_since_prev_us: 2_000,
                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            })
            .unwrap();
        assert_eq!(run1, 5_000);
        // Segment B: 6 ms expedited RCU mount wait after <500 us gap -> coalesces to 11 ms <= 15 ms!
        let run2 = rcu
            .record_wait_segment(IdleWaitSegment {
                launch_id: launch,
                idle_us: 6_000,
                gap_since_prev_us: 250,
                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            })
            .unwrap();
        assert_eq!(run2, 11_000);
        // Segment C: separate 18 ms virtio-blk wait after >=500 us work gap -> total 29 ms <= 80 ms!
        let run3 = rcu
            .record_wait_segment(IdleWaitSegment {
                launch_id: launch,
                idle_us: 18_000,
                gap_since_prev_us: 1_500,
                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            })
            .unwrap();
        assert_eq!(run3, 18_000);
        assert_eq!(rcu.finish_launch().unwrap(), 29_000);
    }
    assert_eq!(rcu.launches_verified_ok, 160);
    assert_eq!(rcu.coalesced_merges_ok, 160);
    assert_eq!(rcu.max_coalesced_stall_us, 18_000);
    assert_eq!(rcu.max_launch_total_idle_wait_us, 29_000);
    assert_eq!(rcu.active_open_launches(), 0);

    let mut rbuf = [0u8; 256];
    let rpref = b"{\"rcu_wait\":";
    rbuf[..rpref.len()].copy_from_slice(rpref);
    let rend = rcu.append_status_json_into(&mut rbuf, rpref.len()).unwrap();
    rbuf[rend] = b'}';
    let rstr = core::str::from_utf8(&rbuf[..=rend]).unwrap();
    assert!(rstr.starts_with("{\"rcu_wait\":{\"launches\":160,\"merges\":160,"));
    assert!(rstr.ends_with(",\"open\":0}}"));

    // 2. Core 1: Container fontconfig & icon cache pre-build verification gate
    let mut cache = VtxContainerFontIconCacheGate::new();
    for c in 1..=160u32 {
        let scan = cache
            .audit_container_caches(ContainerCacheAudit {
                container_id: c,
                font_count: 64 + (c % 48),
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: true,
                icon_cache_present: true,
                icon_cache_fresh: true,
                host_75dpi_tree_leaked: false,
                font_scan_us: 3_500 + u64::from(c % 60) * 100,
            })
            .unwrap();
        assert!(scan <= VTX_MAX_FONT_SCAN_US);
    }
    assert_eq!(cache.cached_starts_verified_ok, 160);
    assert!(cache.max_font_count_accepted <= VTX_MAX_CONTAINER_FONT_COUNT);
    assert!(cache.max_font_scan_us <= VTX_MAX_FONT_SCAN_US);

    let mut cbuf = [0u8; 256];
    let cpref = b"{\"font_cache\":";
    cbuf[..cpref.len()].copy_from_slice(cpref);
    let cend = cache
        .append_status_json_into(&mut cbuf, cpref.len())
        .unwrap();
    cbuf[cend] = b'}';
    let cstr = core::str::from_utf8(&cbuf[..=cend]).unwrap();
    assert!(cstr.starts_with("{\"font_cache\":{\"cached_ok\":160,"));

    // 3. Core 2: Resident service-VM tickless idle wakeup budget gate
    let mut tick = VtxResidentServiceTicklessGate::new();
    for i in 1..=100u32 {
        let r_gpu = tick
            .audit_resident_idle(ResidentApIdleSample {
                ap_id: 4,
                role: ResidentServiceRole::GpuService,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 180 + (i % 120),
                cc6_residency_bps: 9_950 + (i % 45),
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            })
            .unwrap();
        assert!(r_gpu <= VTX_MAX_RESIDENT_WAKE_HZ_TENTHS);

        let r_stor = tick
            .audit_resident_idle(ResidentApIdleSample {
                ap_id: 5,
                role: ResidentServiceRole::StorageService,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 420 + (i % 240),
                cc6_residency_bps: 9_920 + (i % 60),
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            })
            .unwrap();
        assert!(r_stor <= VTX_MAX_RESIDENT_WAKE_HZ_TENTHS);
    }
    assert_eq!(tick.gpu_service_audits_ok, 100);
    assert_eq!(tick.storage_service_audits_ok, 100);
    assert!(tick.max_resident_wake_hz_tenths <= VTX_MAX_RESIDENT_WAKE_HZ_TENTHS);
    assert!(tick.min_cc6_residency_bps >= VTX_MIN_CC6_RESIDENCY_BPS);

    let mut tbuf = [0u8; 256];
    let tpref = b"{\"tickless\":";
    tbuf[..tpref.len()].copy_from_slice(tpref);
    let tend = tick
        .append_status_json_into(&mut tbuf, tpref.len())
        .unwrap();
    tbuf[tend] = b'}';
    let tstr = core::str::from_utf8(&tbuf[..=tend]).unwrap();
    assert!(tstr.starts_with("{\"tickless\":{\"gpu_ok\":100,\"stor_ok\":100,"));

    // 4. CRNVTX36 160-byte AEAD receipt round-trip & 1-bit tamper rejection
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx36ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
    assert_eq!(
        sealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX36_RECEIPT_BYTES
    );
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(verify_crnvtx36_receipt_noalloc(&key, &rcpt).unwrap(), telem);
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
    assert!(jstr.contains("\"launches_verified_ok\": 160"));
    assert!(jstr.contains("\"max_font_count_accepted\": 96"));
    assert!(jstr.contains("\"min_cc6_residency_bps\": 9935"));
    assert!(jstr.contains("\"crnvtx36_receipt_ok\": true"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"p36\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = sum.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(pend - pref.len(), jn);
}

#[test]
fn vtx_rcu_wait_cache_wake_zero_alloc_canary_12k() {
    assert_counting_alloc_live();

    let mut rcu = VtxRcuCoalescedWaitGate::new();
    let mut cache = VtxContainerFontIconCacheGate::new();
    let mut tick = VtxResidentServiceTicklessGate::new();
    let mut sealer = CrnVtx36ReceiptSealer::new(sample_key()).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
    let mut rbuf = [0u8; 256];
    let mut cbuf = [0u8; 256];
    let mut tbuf = [0u8; 256];
    let mut jbuf = [0u8; 3072];

    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0u64;
        for i in 1..=1_500u32 {
            // 4 ops: begin + 2 coalesced segments + finish
            rcu.begin_launch(i).unwrap();
            let _ = rcu
                .record_wait_segment(IdleWaitSegment {
                    launch_id: i,
                    idle_us: 4_500,
                    gap_since_prev_us: 1_000,
                    wake_cause: WaitWakeCause::ExpeditedRcuMount,
                    expedited_rcu_enabled: true,
                    claimed_fragmented_ok: false,
                })
                .unwrap();
            let _ = rcu
                .record_wait_segment(IdleWaitSegment {
                    launch_id: i,
                    idle_us: 5_000,
                    gap_since_prev_us: 200,
                    wake_cause: WaitWakeCause::ExpeditedRcuMount,
                    expedited_rcu_enabled: true,
                    claimed_fragmented_ok: false,
                })
                .unwrap();
            let _ = rcu.finish_launch().unwrap();

            // 1 op: container fontconfig & icon cache verification
            let _ = cache
                .audit_container_caches(ContainerCacheAudit {
                    container_id: i,
                    font_count: 84,
                    fontconfig_cache_present: true,
                    fontconfig_cache_fresh: true,
                    icon_cache_present: true,
                    icon_cache_fresh: true,
                    host_75dpi_tree_leaked: false,
                    font_scan_us: 6_200,
                })
                .unwrap();

            // 1 op: resident service tickless idle audit
            let role = if (i & 1) == 0 {
                ResidentServiceRole::GpuService
            } else {
                ResidentServiceRole::StorageService
            };
            let _ = tick
                .audit_resident_idle(ResidentApIdleSample {
                    ap_id: 4,
                    role,
                    window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                    wakeups_in_window: 360,
                    cc6_residency_bps: 9_960,
                    pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                    cpb_dis: true,
                    unretired_periodic_timers: 0,
                })
                .unwrap();

            // 3 ops: CRNVTX36 AEAD seal + verify + JSON writers
            let _ = sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let decoded = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            black_box(decoded.launches_verified_ok);
            let _ = rcu.append_status_json_into(&mut rbuf, 0).unwrap();
            let _ = cache.append_status_json_into(&mut cbuf, 0).unwrap();
            let _ = tick.append_status_json_into(&mut tbuf, 0).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });

    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 36 hot path must perform (0, 0, 0) allocs across 13,500 ops, got ({a}, {d}, {r})"
    );
    assert_eq!(rcu.active_open_launches(), 0);
}

#[test]
fn vtx_rcu_wait_cache_wake_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let mut rejected = 0u64;

    // 1. Core 0 RCU Coalesced Wait adversarial matrix: 80 * 5 = 400 probes
    let mut rcu = VtxRcuCoalescedWaitGate::new();
    for i in 1..=80u32 {
        rcu.begin_launch(i).unwrap();
        // Establish initial 12 ms expedited RCU wait
        rcu.record_wait_segment(IdleWaitSegment {
            launch_id: i,
            idle_us: 12_000,
            gap_since_prev_us: 1_000,
            wake_cause: WaitWakeCause::ExpeditedRcuMount,
            expedited_rcu_enabled: true,
            claimed_fragmented_ok: false,
        })
        .unwrap();

        // Uncoalesced fragmentation bypass (<500 us gap claiming fragmented ok) rejected
        assert_eq!(
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: 2_000,
                gap_since_prev_us: VTX_COALESCE_INTER_WAIT_US - 1,
                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: true,
            }),
            Err(RcuWaitError::FragmentationBypassForbidden)
        );
        rejected += 1;

        // Fragmented <500 us wait pushing coalesced RCU stall > 15 ms rejected!
        assert_eq!(
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US,
                gap_since_prev_us: 100,
                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            }),
            Err(RcuWaitError::UnexpeditedMountGracePeriodStall)
        );
        rejected += 1;

        // Unexpedited >= 50 ms timer/interrupt stall rejected!
        assert_eq!(
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: 50_000,
                gap_since_prev_us: 1_000,
                wake_cause: WaitWakeCause::TimerOrInterrupt,
                expedited_rcu_enabled: false,
                claimed_fragmented_ok: false,
            }),
            Err(RcuWaitError::UnexpeditedMountGracePeriodStall)
        );
        rejected += 1;

        // Missing wake-cause attribution rejected!
        assert_eq!(
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: 2_000,
                gap_since_prev_us: 1_000,
                wake_cause: WaitWakeCause::MissingAttribution,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            }),
            Err(RcuWaitError::MissingWakeCauseAttribution)
        );
        rejected += 1;

        // Push total coalesced launch wait beyond 80 ms (3x 25ms ok? 12+25+25=62ms, +25ms = 87ms > 80ms!)
        for _ in 0..2 {
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: 25_000,
                gap_since_prev_us: 1_000,
                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            })
            .unwrap();
        }
        assert_eq!(
            rcu.record_wait_segment(IdleWaitSegment {
                launch_id: i,
                idle_us: 25_000,
                gap_since_prev_us: 1_000,
                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                expedited_rcu_enabled: true,
                claimed_fragmented_ok: false,
            }),
            Err(RcuWaitError::TotalCoalescedIdleWaitExceeded)
        );
        rejected += 1;

        rcu.finish_launch().unwrap();
    }
    assert_eq!(rcu.active_open_launches(), 0);

    // 2. Core 1 Fontconfig & Icon Cache adversarial matrix: 80 * 5 = 400 probes
    let mut cache = VtxContainerFontIconCacheGate::new();
    for i in 1..=80u32 {
        // Stale fontconfig cache rejected
        assert_eq!(
            cache.audit_container_caches(ContainerCacheAudit {
                container_id: i,
                font_count: 80,
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: false,
                icon_cache_present: true,
                icon_cache_fresh: true,
                host_75dpi_tree_leaked: false,
                font_scan_us: 5_000,
            }),
            Err(FontIconCacheError::FontCacheMissingOrStale)
        );
        rejected += 1;

        // Missing icon cache rejected
        assert_eq!(
            cache.audit_container_caches(ContainerCacheAudit {
                container_id: i,
                font_count: 80,
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: true,
                icon_cache_present: false,
                icon_cache_fresh: false,
                host_75dpi_tree_leaked: false,
                font_scan_us: 5_000,
            }),
            Err(FontIconCacheError::IconCacheMissingOrStale)
        );
        rejected += 1;

        // Host 75dpi font-tree leakage (>= 512 fonts) rejected
        assert_eq!(
            cache.audit_container_caches(ContainerCacheAudit {
                container_id: i,
                font_count: 512,
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: true,
                icon_cache_present: true,
                icon_cache_fresh: true,
                host_75dpi_tree_leaked: true,
                font_scan_us: 8_000,
            }),
            Err(FontIconCacheError::HostFontTreeLeakage)
        );
        rejected += 1;

        // Unflagged > 256 font count leakage rejected
        assert_eq!(
            cache.audit_container_caches(ContainerCacheAudit {
                container_id: i,
                font_count: VTX_HOST_FONT_LEAK_THRESHOLD + 64,
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: true,
                icon_cache_present: true,
                icon_cache_fresh: true,
                host_75dpi_tree_leaked: false,
                font_scan_us: 8_000,
            }),
            Err(FontIconCacheError::HostFontTreeLeakage)
        );
        rejected += 1;

        // Slow uncached font-scan spike (> 25 ms) rejected
        assert_eq!(
            cache.audit_container_caches(ContainerCacheAudit {
                container_id: i,
                font_count: 80,
                fontconfig_cache_present: true,
                fontconfig_cache_fresh: true,
                icon_cache_present: true,
                icon_cache_fresh: true,
                host_75dpi_tree_leaked: false,
                font_scan_us: VTX_UNCACHED_SCAN_SPIKE_US + 5_000,
            }),
            Err(FontIconCacheError::UncachedFontScanSpike)
        );
        rejected += 1;
    }

    // 3. Core 2 Resident Service Tickless Idle adversarial matrix: 80 * 6 = 480 probes
    let mut tick = VtxResidentServiceTicklessGate::new();
    for i in 1..=80u32 {
        let role = if (i & 1) == 0 {
            ResidentServiceRole::GpuService
        } else {
            ResidentServiceRole::StorageService
        };
        // 67 Hz periodic polling storm rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 4,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 67 * VTX_IDLE_AUDIT_WINDOW_SECS,
                cc6_residency_bps: 9_950,
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            }),
            Err(ResidentTicklessError::IdleWakeupRateExceeded)
        );
        rejected += 1;

        // 50 Hz polling storm rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 5,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: VTX_POLL_STORM_HZ_THRESHOLD * VTX_IDLE_AUDIT_WINDOW_SECS,
                cc6_residency_bps: 9_950,
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            }),
            Err(ResidentTicklessError::IdleWakeupRateExceeded)
        );
        rejected += 1;

        // Slight > 900 wakes/60s overrun rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 5,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: VTX_MAX_RESIDENT_WAKES_PER_60S + 1,
                cc6_residency_bps: 9_950,
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            }),
            Err(ResidentTicklessError::IdleWakeupRateExceeded)
        );
        rejected += 1;

        // CC6 residency drop < 98% rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 4,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 300,
                cc6_residency_bps: 9_750,
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 0,
            }),
            Err(ResidentTicklessError::Cc6ResidencyBelowBudget)
        );
        rejected += 1;

        // Stale P0/P1 control bits rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 4,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 300,
                cc6_residency_bps: 9_960,
                pstate_ctl: 0,
                cpb_dis: false,
                unretired_periodic_timers: 0,
            }),
            Err(ResidentTicklessError::StalePstateOrBoost)
        );
        rejected += 1;

        // Unretired periodic timer rejected
        assert_eq!(
            tick.audit_resident_idle(ResidentApIdleSample {
                ap_id: 5,
                role,
                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                wakeups_in_window: 300,
                cc6_residency_bps: 9_960,
                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                cpb_dis: true,
                unretired_periodic_timers: 1,
            }),
            Err(ResidentTicklessError::UnretiredPeriodicTimer)
        );
        rejected += 1;
    }

    // 4. CRNVTX36 receipt tamper & summary negative mutators
    assert!(matches!(
        CrnVtx36ReceiptSealer::new([0u8; 32]),
        Err(Receipt36Error::InvalidKey)
    ));
    rejected += 1;
    let key = sample_key();
    let mut sealer = CrnVtx36ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
    sealer
        .encode_receipt_into(&sample_telemetry(), &mut rcpt)
        .unwrap();
    let mut bad_magic = rcpt;
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_magic),
        Err(Receipt36Error::BadMagic)
    );
    rejected += 1;
    let mut bad_ver = rcpt;
    bad_ver[8] = 77;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_ver),
        Err(Receipt36Error::UnsupportedVersion)
    );
    rejected += 1;
    let mut bad_tag = rcpt;
    bad_tag[155] ^= 0x08;
    assert_eq!(
        verify_crnvtx36_receipt_noalloc(&key, &bad_tag),
        Err(Receipt36Error::AuthFailed)
    );
    rejected += 1;

    let base = valid_summary();
    let mutators: [fn(&mut VtxRcuWaitCacheWakeSummary); 16] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.tickless_host_apic = s.rcu_wait_host_apic,
        |s| s.interactive_p99_us = 8_333,
        |s| s.max_coalesced_stall_us = VTX_UNEXPEDITED_MOUNT_REJECT_US + 1,
        |s| s.max_launch_total_idle_wait_us = VTX_MAX_TOTAL_COALESCED_IDLE_WAIT_US + 1,
        |s| s.leaked_open_launches = 1,
        |s| s.max_font_count_accepted = VTX_MAX_CONTAINER_FONT_COUNT + 1,
        |s| s.max_font_scan_us = VTX_MAX_FONT_SCAN_US + 1,
        |s| s.max_resident_wake_hz_tenths = VTX_MAX_RESIDENT_WAKE_HZ_TENTHS + 1,
        |s| s.min_cc6_residency_bps = VTX_MIN_CC6_RESIDENCY_BPS - 1,
        |s| s.poll_storm_rejects = 79,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.prefix_json_preserved_ok = false,
        |s| s.crnvtx36_receipt_ok = false,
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
fn bench_vtx_rcu_wait_cache_wake_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut rcu = VtxRcuCoalescedWaitGate::new();
        let mut cache = VtxContainerFontIconCacheGate::new();
        let mut tick = VtxResidentServiceTicklessGate::new();
        let mut sealer = CrnVtx36ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
        let mut rbuf = [0u8; 256];
        let mut jbuf = [0u8; 3072];
        let mut checksum = 0x3636_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                rcu.begin_launch(i).unwrap();
                let _ = rcu
                    .record_wait_segment(IdleWaitSegment {
                        launch_id: i,
                        idle_us: 4_500,
                        gap_since_prev_us: 1_000,
                        wake_cause: WaitWakeCause::ExpeditedRcuMount,
                        expedited_rcu_enabled: true,
                        claimed_fragmented_ok: false,
                    })
                    .unwrap();
                let _ = rcu
                    .record_wait_segment(IdleWaitSegment {
                        launch_id: i,
                        idle_us: 5_000,
                        gap_since_prev_us: 200,
                        wake_cause: WaitWakeCause::ExpeditedRcuMount,
                        expedited_rcu_enabled: true,
                        claimed_fragmented_ok: false,
                    })
                    .unwrap();
                let tot = rcu.finish_launch().unwrap();
                let rn = rcu.append_status_json_into(&mut rbuf, 0).unwrap();
                let scan = cache
                    .audit_container_caches(ContainerCacheAudit {
                        container_id: i,
                        font_count: 84,
                        fontconfig_cache_present: true,
                        fontconfig_cache_fresh: true,
                        icon_cache_present: true,
                        icon_cache_fresh: true,
                        host_75dpi_tree_leaked: false,
                        font_scan_us: 6_200,
                    })
                    .unwrap();
                let rate = tick
                    .audit_resident_idle(ResidentApIdleSample {
                        ap_id: 4,
                        role: ResidentServiceRole::GpuService,
                        window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                        wakeups_in_window: 360,
                        cc6_residency_bps: 9_960,
                        pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                        cpb_dis: true,
                        unretired_periodic_timers: 0,
                    })
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ tot
                    ^ (rn as u64)
                    ^ scan
                    ^ u64::from(rate)
                    ^ u64::from(info.launches_verified_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut rcu = VtxRcuCoalescedWaitGate::new();
        let mut cache = VtxContainerFontIconCacheGate::new();
        let mut tick = VtxResidentServiceTicklessGate::new();
        let mut sealer = CrnVtx36ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3636_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                rcu.begin_launch(i).unwrap();
                let _ = rcu
                    .record_wait_segment(IdleWaitSegment {
                        launch_id: i,
                        idle_us: 4_500,
                        gap_since_prev_us: 1_000,
                        wake_cause: WaitWakeCause::ExpeditedRcuMount,
                        expedited_rcu_enabled: true,
                        claimed_fragmented_ok: false,
                    })
                    .unwrap();
                let _ = rcu
                    .record_wait_segment(IdleWaitSegment {
                        launch_id: i,
                        idle_us: 5_000,
                        gap_since_prev_us: 200,
                        wake_cause: WaitWakeCause::ExpeditedRcuMount,
                        expedited_rcu_enabled: true,
                        claimed_fragmented_ok: false,
                    })
                    .unwrap();
                let tot = rcu.finish_launch().unwrap();
                let mut rbuf = vec![0u8; 256];
                let rn = rcu.append_status_json_into(&mut rbuf, 0).unwrap();
                let scan = cache
                    .audit_container_caches(ContainerCacheAudit {
                        container_id: i,
                        font_count: 84,
                        fontconfig_cache_present: true,
                        fontconfig_cache_fresh: true,
                        icon_cache_present: true,
                        icon_cache_fresh: true,
                        host_75dpi_tree_leaked: false,
                        font_scan_us: 6_200,
                    })
                    .unwrap();
                let rate = tick
                    .audit_resident_idle(ResidentApIdleSample {
                        ap_id: 4,
                        role: ResidentServiceRole::GpuService,
                        window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                        wakeups_in_window: 360,
                        cc6_residency_bps: 9_960,
                        pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                        cpb_dis: true,
                        unretired_periodic_timers: 0,
                    })
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx36_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 3072];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ tot
                    ^ (rn as u64)
                    ^ scan
                    ^ u64::from(rate)
                    ^ u64::from(info.launches_verified_ok)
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
        "Phase 36 ABAB ({ITERS} cycles x 9 ops [RcuWait+FontCache+Tickless+CRNVTX36 AEAD+JSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
