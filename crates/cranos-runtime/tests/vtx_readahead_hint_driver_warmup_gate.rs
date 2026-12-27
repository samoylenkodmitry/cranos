// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 39
// (`vtx_readahead_hint_driver_warmup_gate`, `CRNVTX39`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_readahead_hint_driver_warmup_gate::{
    CRNVTX39_RECEIPT_BYTES, CrnVtx39ReceiptSealer, CrnVtx39Telemetry, DriverWarmupAudit,
    DriverWarmupError, GuestBlockReadSpec, HintBootScenario, ReadAheadHintError, Receipt39Error,
    SecondBootResilienceAudit, SecondBootResilienceError, VTX_P39_INTERACTIVE_P99_BUDGET_US,
    VTX_READAHEAD_MAX_FREE_DELAY_MS, VTX_READAHEAD_MAX_PIECE_BYTES,
    VTX_READAHEAD_MAX_PREFETCH_BYTES, VTX_WARMUP_MAX_FIRST_GPU_US, VTX_WARMUP_MIN_COLD_BASELINE_US,
    VtxBlockReadExtent, VtxOneShotDriverWarmupGate, VtxReadAheadHintGate, VtxReadAheadHintSummary,
    VtxReadAheadWarmupResilienceSummary, VtxSecondBootHintResilienceGate,
    coalesce_vtx_read_extents_into, verify_crnvtx39_receipt_noalloc,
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
        *b = ((i as u8).wrapping_mul(139)) ^ 0x39;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(61)
            .wrapping_add((i as u8).wrapping_mul(43))
            ^ 0xA9;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx39Telemetry {
    let d = digest_u32(39);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx39Telemetry {
        all_4_simultaneous: true,
        vtx_readahead_parity_ok: true,
        prefix_json_preserved_ok: true,
        zero_prefetch_and_standby_leaks: true,
        pieces_staged_ok: 160,
        readahead_hit_reads: 160,
        max_piece_bytes: VTX_READAHEAD_MAX_PIECE_BYTES,
        peak_prefetch_kib: 65_536,
        warmups_verified_ok: 160,
        max_first_gpu_after_warmup_us: 148_000,
        second_boot_hits_ok: 80,
        image_replacement_fallbacks_ok: 80,
        early_exit_reclaims_ok: 80,
        interactive_p99_us: 710,
        total_invalid_probes_rejected: 1_280,
        base_identity_sha256: d,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxReadAheadWarmupResilienceSummary {
    VtxReadAheadWarmupResilienceSummary {
        real_linux_present: true,
        ovmf_present: true,
        vtx_readahead_parity_ok: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        readahead_hint_host_apic: 0,
        ovmf_driver_warmup_host_apic: 1,
        second_boot_recapture_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 201,
        ovmf_vpid: 202,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 685,
        interactive_budget_violations: 0,
        pieces_staged_ok: 256,
        backpressure_pauses_ok: 64,
        readahead_hit_reads: 192,
        readahead_miss_reads: 80,
        ram_returns_ok: 64,
        max_piece_bytes: VTX_READAHEAD_MAX_PIECE_BYTES,
        peak_prefetch_bytes: VTX_READAHEAD_MAX_PREFETCH_BYTES,
        unreturned_prefetch_bytes: 0,
        unread_eviction_rejects: 80,
        stale_hint_byte_rejects: 80,
        miss_starvation_rejects: 80,
        cap_overrun_rejects: 160,
        warmups_verified_ok: 160,
        max_first_gpu_after_warmup_us: 148_500,
        min_cold_gpu_baseline_us: 295_000,
        standby_procs_at_rest: 0,
        leaked_warmup_proc_rejects: 160,
        card_awake_rejects: 80,
        cold_regression_rejects: 160,
        second_boot_hits_ok: 80,
        image_replacement_fallbacks_ok: 80,
        early_exit_reclaims_ok: 80,
        corrupt_list_recoveries_ok: 80,
        leaked_prefetch_ram_bytes: 0,
        cross_image_poison_rejects: 160,
        early_exit_leak_rejects: 80,
        corrupt_list_fail_rejects: 160,
        total_invalid_probes_rejected: 1_280,
        prefix_json_preserved_ok: true,
        crnvtx39_receipt_ok: true,
        crnvtx39_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_readahead_hint_driver_warmup_end_to_end() {
    assert_counting_alloc_live();

    // Part A: Zero-alloc block-hint coalescer + VtxReadAheadHintSummary
    let raw = [
        VtxBlockReadExtent {
            offset_bytes: 0,
            len_bytes: 256 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 256 * 1024,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 768 * 1024,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 4 * 1024 * 1024,
            len_bytes: 128 * 1024,
        },
    ];
    let mut coalesced = [VtxBlockReadExtent::default(); 8];
    let n = coalesce_vtx_read_extents_into(
        &raw,
        VTX_READAHEAD_MAX_PIECE_BYTES,
        VTX_READAHEAD_MAX_PREFETCH_BYTES,
        &mut coalesced,
    )
    .unwrap();
    assert_eq!(n, 3);
    assert_eq!(coalesced[0].offset_bytes, 0);
    assert_eq!(coalesced[0].len_bytes, VTX_READAHEAD_MAX_PIECE_BYTES);
    assert_eq!(
        coalesced[1].offset_bytes,
        u64::from(VTX_READAHEAD_MAX_PIECE_BYTES)
    );
    assert_eq!(coalesced[1].len_bytes, 256 * 1024);
    assert_eq!(coalesced[2].offset_bytes, 4 * 1024 * 1024);
    assert_eq!(coalesced[2].len_bytes, 128 * 1024);

    let rh = VtxReadAheadHintSummary {
        coalesced_extents: n as u32,
        max_piece_bytes: VTX_READAHEAD_MAX_PIECE_BYTES,
        peak_prefetch_bytes: 1408 * 1024,
        prefetch_freed_bytes: 1408 * 1024,
        readahead_hit_reads: 3,
        readahead_miss_reads: 1,
        driver_warmup_exit_clean: true,
        hint_fallback_safe: true,
    };
    assert!(rh.is_within_budgets());
    let mut rhbuf = [0u8; 320];
    let rhpref = b"{\"readahead\":";
    rhbuf[..rhpref.len()].copy_from_slice(rhpref);
    let rhend = rh.append_json_into(&mut rhbuf, rhpref.len()).unwrap();
    rhbuf[rhend] = b'}';
    let rhstr = core::str::from_utf8(&rhbuf[..=rhend]).unwrap();
    assert!(rhstr.starts_with("{\"readahead\":{\"coalesced_extents\":3,"));
    assert!(rhstr.ends_with(",\"hint_fallback_safe\":true}}"));

    // 1. Core 0: First-start coalesced read-ahead hint & 64 MiB memory-return gate
    let mut gate = VtxReadAheadHintGate::new();
    // Fill cleanly to exact 64 MiB (64 * 1 MiB) and prove backpressure pauses without evicting!
    for _ in 0..64 {
        assert!(
            gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
                .unwrap()
        );
    }
    assert_eq!(
        gate.unreturned_prefetch_bytes(),
        VTX_READAHEAD_MAX_PREFETCH_BYTES
    );
    for _ in 0..64 {
        assert!(
            !gate
                .stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
                .unwrap()
        );
    }
    assert_eq!(gate.backpressure_pauses_ok, 64);
    for i in 1..=192u32 {
        gate.serve_guest_read(GuestBlockReadSpec {
            req_id: i,
            is_prefetch_hit: true,
            bytes: 256 * 1024,
            on_demand_preempted_prefetch: true,
            served_from_open_image: true,
            stale_hint_bytes_used: false,
        })
        .unwrap();
    }
    for i in 1..=80u32 {
        gate.serve_guest_read(GuestBlockReadSpec {
            req_id: 1_000 + i,
            is_prefetch_hit: false,
            bytes: 64 * 1024,
            on_demand_preempted_prefetch: true,
            served_from_open_image: true,
            stale_hint_bytes_used: false,
        })
        .unwrap();
    }
    let rem = gate.unreturned_prefetch_bytes();
    assert_eq!(
        gate.release_prefetch_after_first_picture(350, rem).unwrap(),
        rem
    );
    assert_eq!(gate.unreturned_prefetch_bytes(), 0);
    // Additional stage + return cycles so pieces_staged_ok >= 120 & ram_returns_ok >= 40
    for c in 1..=64u32 {
        assert!(gate.stage_prefetch_piece(512 * 1024, false, true).unwrap());
        let r = gate.unreturned_prefetch_bytes();
        assert_eq!(
            gate.release_prefetch_after_first_picture(200 + (c % 200), r)
                .unwrap(),
            r
        );
    }
    assert_eq!(gate.unreturned_prefetch_bytes(), 0);

    // 2. Core 1: One-shot GPU driver warm-up gate (0 standby procs, >=280ms -> <=165ms)
    let mut wu = VtxOneShotDriverWarmupGate::new();
    for i in 1..=160u32 {
        let saved = wu
            .audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 14,
                warmup_exited_immediately: true,
                standby_render_procs_at_rest: 0,
                gpu_card_held_awake: false,
                cold_baseline_gpu_instance_us: 295_000 + u64::from(i % 25) * 1_000,
                post_warmup_first_gpu_us: 132_000 + u64::from(i % 30) * 500,
            })
            .unwrap();
        assert!(saved >= 130_000);
    }
    assert_eq!(wu.warmups_verified_ok, 160);
    assert_eq!(wu.standby_procs_at_rest, 0);

    // 3. Core 2: Multi-boot image-replacement, early-exit & corrupt-list resilience
    let mut res = VtxSecondBootHintResilienceGate::new();
    for _ in 0..80 {
        res.audit_resilience(SecondBootResilienceAudit {
            scenario: HintBootScenario::SecondBootPersistedHint,
            image_generation_matches: true,
            used_persisted_hint: true,
            fell_back_and_rerecorded: false,
            wrong_bytes_served: 0,
            prefetch_bytes_allocated: 16 * 1024 * 1024,
            prefetch_bytes_returned: 16 * 1024 * 1024,
            boot_failed_on_corrupt_list: false,
        })
        .unwrap();
        res.audit_resilience(SecondBootResilienceAudit {
            scenario: HintBootScenario::SameNameImageReplaced,
            image_generation_matches: false,
            used_persisted_hint: false,
            fell_back_and_rerecorded: true,
            wrong_bytes_served: 0,
            prefetch_bytes_allocated: 0,
            prefetch_bytes_returned: 0,
            boot_failed_on_corrupt_list: false,
        })
        .unwrap();
        res.audit_resilience(SecondBootResilienceAudit {
            scenario: HintBootScenario::EarlyExitMidPrefetch,
            image_generation_matches: true,
            used_persisted_hint: true,
            fell_back_and_rerecorded: false,
            wrong_bytes_served: 0,
            prefetch_bytes_allocated: 12 * 1024 * 1024,
            prefetch_bytes_returned: 12 * 1024 * 1024,
            boot_failed_on_corrupt_list: false,
        })
        .unwrap();
        res.audit_resilience(SecondBootResilienceAudit {
            scenario: HintBootScenario::CorruptReadsList,
            image_generation_matches: false,
            used_persisted_hint: false,
            fell_back_and_rerecorded: true,
            wrong_bytes_served: 0,
            prefetch_bytes_allocated: 0,
            prefetch_bytes_returned: 0,
            boot_failed_on_corrupt_list: false,
        })
        .unwrap();
    }
    assert_eq!(res.second_boot_hits_ok, 80);
    assert_eq!(res.image_replacement_fallbacks_ok, 80);
    assert_eq!(res.early_exit_reclaims_ok, 80);
    assert_eq!(res.corrupt_list_recoveries_ok, 80);
    assert_eq!(res.leaked_prefetch_ram_bytes, 0);

    // 4. CRNVTX39 160-byte AEAD receipt round-trip & 1-bit tamper rejection
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx39ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
    assert_eq!(
        sealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX39_RECEIPT_BYTES
    );
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(verify_crnvtx39_receipt_noalloc(&key, &rcpt).unwrap(), telem);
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
    assert!(jstr.contains("\"vtx_readahead_parity_ok\": true"));
    assert!(jstr.contains("\"unreturned_prefetch_bytes\": 0"));
    assert!(jstr.contains("\"standby_procs_at_rest\": 0"));
    assert!(jstr.contains("\"crnvtx39_receipt_ok\": true"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"p39\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = sum.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(pend - pref.len(), jn);
}

#[test]
fn vtx_readahead_hint_driver_warmup_zero_alloc_canary_12k() {
    assert_counting_alloc_live();

    let raw = [
        VtxBlockReadExtent {
            offset_bytes: 0,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 512 * 1024,
            len_bytes: 512 * 1024,
        },
    ];
    let mut coalesced = [VtxBlockReadExtent::default(); 4];
    let mut gate = VtxReadAheadHintGate::new();
    let mut wu = VtxOneShotDriverWarmupGate::new();
    let mut res = VtxSecondBootHintResilienceGate::new();
    let mut sealer = CrnVtx39ReceiptSealer::new(sample_key()).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
    let mut gbuf = [0u8; 256];
    let mut wbuf = [0u8; 256];
    let mut rbuf = [0u8; 256];
    let mut jbuf = [0u8; 3072];

    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0u64;
        for i in 1..=1_500u32 {
            let n = coalesce_vtx_read_extents_into(
                &raw,
                VTX_READAHEAD_MAX_PIECE_BYTES,
                VTX_READAHEAD_MAX_PREFETCH_BYTES,
                &mut coalesced,
            )
            .unwrap();
            black_box(n);

            let _ = gate.stage_prefetch_piece(512 * 1024, false, true).unwrap();
            gate.serve_guest_read(GuestBlockReadSpec {
                req_id: i,
                is_prefetch_hit: true,
                bytes: 256 * 1024,
                on_demand_preempted_prefetch: true,
                served_from_open_image: true,
                stale_hint_bytes_used: false,
            })
            .unwrap();
            let rem = gate.unreturned_prefetch_bytes();
            let _ = gate.release_prefetch_after_first_picture(150, rem).unwrap();

            let _ = wu
                .audit_driver_warmup(DriverWarmupAudit {
                    boot_id: i,
                    warmed_driver_files: 12,
                    warmup_exited_immediately: true,
                    standby_render_procs_at_rest: 0,
                    gpu_card_held_awake: false,
                    cold_baseline_gpu_instance_us: 300_000,
                    post_warmup_first_gpu_us: 145_000,
                })
                .unwrap();

            let _ = res
                .audit_resilience(SecondBootResilienceAudit {
                    scenario: HintBootScenario::SecondBootPersistedHint,
                    image_generation_matches: true,
                    used_persisted_hint: true,
                    fell_back_and_rerecorded: false,
                    wrong_bytes_served: 0,
                    prefetch_bytes_allocated: 8 * 1024 * 1024,
                    prefetch_bytes_returned: 8 * 1024 * 1024,
                    boot_failed_on_corrupt_list: false,
                })
                .unwrap();

            let _ = sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let decoded = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            black_box(decoded.warmups_verified_ok);
            let _ = gate.append_status_json_into(&mut gbuf, 0).unwrap();
            let _ = wu.append_status_json_into(&mut wbuf, 0).unwrap();
            let _ = res.append_status_json_into(&mut rbuf, 0).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });

    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 39 hot path must perform (0, 0, 0) allocs across 13,500 ops, got ({a}, {d}, {r})"
    );
    assert_eq!(gate.unreturned_prefetch_bytes(), 0);
}

#[test]
fn vtx_readahead_hint_driver_warmup_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let mut rejected = 0u64;

    // 1. Core 0 ReadAheadHintGate adversarial matrix: 80 * 6 = 480 probes
    let mut gate = VtxReadAheadHintGate::new();
    for _ in 0..64 {
        gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
            .unwrap();
    }
    for i in 1..=80u32 {
        // Unread eviction under 64 MiB cap rejected
        assert_eq!(
            gate.stage_prefetch_piece(512 * 1024, true, true),
            Err(ReadAheadHintError::UnreadEvictionUnderCapForbidden)
        );
        rejected += 1;

        // > 1 MiB piece rejected
        assert_eq!(
            gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES + 4096, false, true),
            Err(ReadAheadHintError::PieceExceedsOneMib)
        );
        rejected += 1;

        // > 64 MiB cap overrun without backpressure rejected
        assert_eq!(
            gate.stage_prefetch_piece(512 * 1024, false, false),
            Err(ReadAheadHintError::PrefetchCapOverrun)
        );
        rejected += 1;

        // Stale-byte hint serving rejected
        assert_eq!(
            gate.serve_guest_read(GuestBlockReadSpec {
                req_id: i,
                is_prefetch_hit: true,
                bytes: 64 * 1024,
                on_demand_preempted_prefetch: true,
                served_from_open_image: false,
                stale_hint_bytes_used: true,
            }),
            Err(ReadAheadHintError::StaleHintBytesServedForbidden)
        );
        rejected += 1;

        // On-demand miss starved behind prefetch rejected
        assert_eq!(
            gate.serve_guest_read(GuestBlockReadSpec {
                req_id: 1000 + i,
                is_prefetch_hit: false,
                bytes: 64 * 1024,
                on_demand_preempted_prefetch: false,
                served_from_open_image: true,
                stale_hint_bytes_used: false,
            }),
            Err(ReadAheadHintError::OnDemandMissStarvedBehindPrefetch)
        );
        rejected += 1;

        // Delayed > 1 s RAM return rejected
        let rem = gate.unreturned_prefetch_bytes();
        assert_eq!(
            gate.release_prefetch_after_first_picture(VTX_READAHEAD_MAX_FREE_DELAY_MS + 500, rem),
            Err(ReadAheadHintError::PrefetchReturnBudgetExceeded)
        );
        rejected += 1;
    }
    let rem = gate.unreturned_prefetch_bytes();
    gate.release_prefetch_after_first_picture(250, rem).unwrap();
    assert_eq!(gate.unreturned_prefetch_bytes(), 0);

    // 2. Core 1 OneShotDriverWarmupGate adversarial matrix: 80 * 5 = 400 probes
    let mut wu = VtxOneShotDriverWarmupGate::new();
    for i in 1..=80u32 {
        // Warm-up helper did not exit immediately
        assert_eq!(
            wu.audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 12,
                warmup_exited_immediately: false,
                standby_render_procs_at_rest: 0,
                gpu_card_held_awake: false,
                cold_baseline_gpu_instance_us: 300_000,
                post_warmup_first_gpu_us: 145_000,
            }),
            Err(DriverWarmupError::LeakedWarmupProcessAtRest)
        );
        rejected += 1;

        // Standby render process left alive at rest
        assert_eq!(
            wu.audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 12,
                warmup_exited_immediately: true,
                standby_render_procs_at_rest: 1,
                gpu_card_held_awake: false,
                cold_baseline_gpu_instance_us: 300_000,
                post_warmup_first_gpu_us: 145_000,
            }),
            Err(DriverWarmupError::LeakedWarmupProcessAtRest)
        );
        rejected += 1;

        // GPU card held awake after warm-up
        assert_eq!(
            wu.audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 12,
                warmup_exited_immediately: true,
                standby_render_procs_at_rest: 0,
                gpu_card_held_awake: true,
                cold_baseline_gpu_instance_us: 300_000,
                post_warmup_first_gpu_us: 145_000,
            }),
            Err(DriverWarmupError::CardHeldAwakeAfterWarmup)
        );
        rejected += 1;

        // Post-warmup first GPU instance > 165 ms regression
        assert_eq!(
            wu.audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 12,
                warmup_exited_immediately: true,
                standby_render_procs_at_rest: 0,
                gpu_card_held_awake: false,
                cold_baseline_gpu_instance_us: 300_000,
                post_warmup_first_gpu_us: VTX_WARMUP_MAX_FIRST_GPU_US + 20_000,
            }),
            Err(DriverWarmupError::ColdDriverRegression)
        );
        rejected += 1;

        // Cold baseline below 280 ms rejected
        assert_eq!(
            wu.audit_driver_warmup(DriverWarmupAudit {
                boot_id: i,
                warmed_driver_files: 12,
                warmup_exited_immediately: true,
                standby_render_procs_at_rest: 0,
                gpu_card_held_awake: false,
                cold_baseline_gpu_instance_us: VTX_WARMUP_MIN_COLD_BASELINE_US - 10_000,
                post_warmup_first_gpu_us: 145_000,
            }),
            Err(DriverWarmupError::ColdDriverRegression)
        );
        rejected += 1;
    }

    // 3. Core 2 SecondBootHintResilienceGate adversarial matrix: 80 * 5 = 400 probes
    let mut res = VtxSecondBootHintResilienceGate::new();
    for _ in 0..80 {
        // Cross-image hint poisoning (wrong bytes served)
        assert_eq!(
            res.audit_resilience(SecondBootResilienceAudit {
                scenario: HintBootScenario::SameNameImageReplaced,
                image_generation_matches: false,
                used_persisted_hint: true,
                fell_back_and_rerecorded: false,
                wrong_bytes_served: 4096,
                prefetch_bytes_allocated: 0,
                prefetch_bytes_returned: 0,
                boot_failed_on_corrupt_list: false,
            }),
            Err(SecondBootResilienceError::CrossImageHintPoisoning)
        );
        rejected += 1;

        // Image replacement failing to re-record
        assert_eq!(
            res.audit_resilience(SecondBootResilienceAudit {
                scenario: HintBootScenario::SameNameImageReplaced,
                image_generation_matches: false,
                used_persisted_hint: false,
                fell_back_and_rerecorded: false,
                wrong_bytes_served: 0,
                prefetch_bytes_allocated: 0,
                prefetch_bytes_returned: 0,
                boot_failed_on_corrupt_list: false,
            }),
            Err(SecondBootResilienceError::CrossImageHintPoisoning)
        );
        rejected += 1;

        // Early exit leaking prefetch RAM
        assert_eq!(
            res.audit_resilience(SecondBootResilienceAudit {
                scenario: HintBootScenario::EarlyExitMidPrefetch,
                image_generation_matches: true,
                used_persisted_hint: true,
                fell_back_and_rerecorded: false,
                wrong_bytes_served: 0,
                prefetch_bytes_allocated: 16 * 1024 * 1024,
                prefetch_bytes_returned: 8 * 1024 * 1024,
                boot_failed_on_corrupt_list: false,
            }),
            Err(SecondBootResilienceError::LeakedPrefetchRamOnEarlyExit)
        );
        rejected += 1;

        // Corrupt `.reads` causing boot failure
        assert_eq!(
            res.audit_resilience(SecondBootResilienceAudit {
                scenario: HintBootScenario::CorruptReadsList,
                image_generation_matches: false,
                used_persisted_hint: false,
                fell_back_and_rerecorded: true,
                wrong_bytes_served: 0,
                prefetch_bytes_allocated: 0,
                prefetch_bytes_returned: 0,
                boot_failed_on_corrupt_list: true,
            }),
            Err(SecondBootResilienceError::CorruptListCausedFailure)
        );
        rejected += 1;

        // Corrupt `.reads` failing to fall back cleanly
        assert_eq!(
            res.audit_resilience(SecondBootResilienceAudit {
                scenario: HintBootScenario::CorruptReadsList,
                image_generation_matches: false,
                used_persisted_hint: true,
                fell_back_and_rerecorded: false,
                wrong_bytes_served: 0,
                prefetch_bytes_allocated: 0,
                prefetch_bytes_returned: 0,
                boot_failed_on_corrupt_list: false,
            }),
            Err(SecondBootResilienceError::CorruptListCausedFailure)
        );
        rejected += 1;
    }

    // 4. CRNVTX39 receipt tamper & summary negative mutators
    assert!(matches!(
        CrnVtx39ReceiptSealer::new([0u8; 32]),
        Err(Receipt39Error::InvalidKey)
    ));
    rejected += 1;
    let key = sample_key();
    let mut sealer = CrnVtx39ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
    sealer
        .encode_receipt_into(&sample_telemetry(), &mut rcpt)
        .unwrap();
    let mut bad_magic = rcpt;
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_magic),
        Err(Receipt39Error::BadMagic)
    );
    rejected += 1;
    let mut bad_ver = rcpt;
    bad_ver[8] = 99;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_ver),
        Err(Receipt39Error::UnsupportedVersion)
    );
    rejected += 1;
    let mut bad_tag = rcpt;
    bad_tag[155] ^= 0x40;
    assert_eq!(
        verify_crnvtx39_receipt_noalloc(&key, &bad_tag),
        Err(Receipt39Error::AuthFailed)
    );
    rejected += 1;

    let base = valid_summary();
    let mutators: [fn(&mut VtxReadAheadWarmupResilienceSummary); 16] = [
        |s| s.vtx_readahead_parity_ok = false,
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.second_boot_recapture_host_apic = s.readahead_hint_host_apic,
        |s| s.interactive_p99_us = VTX_P39_INTERACTIVE_P99_BUDGET_US,
        |s| s.max_piece_bytes = VTX_READAHEAD_MAX_PIECE_BYTES + 1,
        |s| s.peak_prefetch_bytes = VTX_READAHEAD_MAX_PREFETCH_BYTES + 1,
        |s| s.unreturned_prefetch_bytes = 4096,
        |s| s.max_first_gpu_after_warmup_us = VTX_WARMUP_MAX_FIRST_GPU_US + 1,
        |s| s.min_cold_gpu_baseline_us = VTX_WARMUP_MIN_COLD_BASELINE_US - 1,
        |s| s.standby_procs_at_rest = 1,
        |s| s.leaked_prefetch_ram_bytes = 4096,
        |s| s.total_invalid_probes_rejected = 1_279,
        |s| s.prefix_json_preserved_ok = false,
        |s| s.crnvtx39_receipt_ok = false,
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
fn bench_vtx_readahead_hint_driver_warmup_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let raw = [
        VtxBlockReadExtent {
            offset_bytes: 0,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 512 * 1024,
            len_bytes: 512 * 1024,
        },
    ];

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut coalesced = [VtxBlockReadExtent::default(); 4];
        let mut gate = VtxReadAheadHintGate::new();
        let mut wu = VtxOneShotDriverWarmupGate::new();
        let mut res = VtxSecondBootHintResilienceGate::new();
        let mut sealer = CrnVtx39ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
        let mut gbuf = [0u8; 256];
        let mut jbuf = [0u8; 3072];
        let mut checksum = 0x3939_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let n = coalesce_vtx_read_extents_into(
                    &raw,
                    VTX_READAHEAD_MAX_PIECE_BYTES,
                    VTX_READAHEAD_MAX_PREFETCH_BYTES,
                    &mut coalesced,
                )
                .unwrap();
                let _ = gate.stage_prefetch_piece(512 * 1024, false, true).unwrap();
                let rem = gate.unreturned_prefetch_bytes();
                let freed = gate.release_prefetch_after_first_picture(150, rem).unwrap();
                let gn = gate.append_status_json_into(&mut gbuf, 0).unwrap();
                let saved = wu
                    .audit_driver_warmup(DriverWarmupAudit {
                        boot_id: i,
                        warmed_driver_files: 12,
                        warmup_exited_immediately: true,
                        standby_render_procs_at_rest: 0,
                        gpu_card_held_awake: false,
                        cold_baseline_gpu_instance_us: 300_000,
                        post_warmup_first_gpu_us: 145_000,
                    })
                    .unwrap();
                let _ = res
                    .audit_resilience(SecondBootResilienceAudit {
                        scenario: HintBootScenario::SecondBootPersistedHint,
                        image_generation_matches: true,
                        used_persisted_hint: true,
                        fell_back_and_rerecorded: false,
                        wrong_bytes_served: 0,
                        prefetch_bytes_allocated: 8 * 1024 * 1024,
                        prefetch_bytes_returned: 8 * 1024 * 1024,
                        boot_failed_on_corrupt_list: false,
                    })
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (n as u64)
                    ^ freed
                    ^ (gn as u64)
                    ^ saved
                    ^ u64::from(info.warmups_verified_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut gate = VtxReadAheadHintGate::new();
        let mut wu = VtxOneShotDriverWarmupGate::new();
        let mut res = VtxSecondBootHintResilienceGate::new();
        let mut sealer = CrnVtx39ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3939_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let mut coalesced = vec![VtxBlockReadExtent::default(); 4];
                let n = coalesce_vtx_read_extents_into(
                    &raw,
                    VTX_READAHEAD_MAX_PIECE_BYTES,
                    VTX_READAHEAD_MAX_PREFETCH_BYTES,
                    &mut coalesced,
                )
                .unwrap();
                let _ = gate.stage_prefetch_piece(512 * 1024, false, true).unwrap();
                let rem = gate.unreturned_prefetch_bytes();
                let freed = gate.release_prefetch_after_first_picture(150, rem).unwrap();
                let mut gbuf = vec![0u8; 256];
                let gn = gate.append_status_json_into(&mut gbuf, 0).unwrap();
                let saved = wu
                    .audit_driver_warmup(DriverWarmupAudit {
                        boot_id: i,
                        warmed_driver_files: 12,
                        warmup_exited_immediately: true,
                        standby_render_procs_at_rest: 0,
                        gpu_card_held_awake: false,
                        cold_baseline_gpu_instance_us: 300_000,
                        post_warmup_first_gpu_us: 145_000,
                    })
                    .unwrap();
                let _ = res
                    .audit_resilience(SecondBootResilienceAudit {
                        scenario: HintBootScenario::SecondBootPersistedHint,
                        image_generation_matches: true,
                        used_persisted_hint: true,
                        fell_back_and_rerecorded: false,
                        wrong_bytes_served: 0,
                        prefetch_bytes_allocated: 8 * 1024 * 1024,
                        prefetch_bytes_returned: 8 * 1024 * 1024,
                        boot_failed_on_corrupt_list: false,
                    })
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx39_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 3072];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (n as u64)
                    ^ freed
                    ^ (gn as u64)
                    ^ saved
                    ^ u64::from(info.warmups_verified_ok)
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
    assert!(b1_al >= ITERS * 5);
    assert!(b2_al >= ITERS * 5);
    assert_eq!(a1_ck, b1_ck);
    assert_eq!(a1_ck, a2_ck);
    assert_eq!(a2_ck, b2_ck);
    assert_ne!(a1_ck, 0);

    let a_avg = (a1_ns + a2_ns) as f64 / (2.0 * ITERS as f64);
    let b_avg = (b1_ns + b2_ns) as f64 / (2.0 * ITERS as f64);
    let speedup = b_avg / a_avg.max(1.0);
    println!(
        "Phase 39 ABAB ({ITERS} cycles x 9 ops [Coalesce+HintGate+Warmup+Resilience+CRNVTX39 AEAD+JSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
