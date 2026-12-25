use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::perf_profiler_policy::{
    AbabPair, AbabVerdict, CandidatePerfSample, DEFAULT_ABAB_MIN_EFFECT_PPM,
    DEFAULT_ABAB_NOISE_FLOOR_PPM, DEFAULT_FRAME_BUDGET_60HZ_US, DEFAULT_FRAME_BUDGET_144HZ_US,
    FrameWindow, JankAttribution, LedgerGateVerdict, LedgerMetric, PerfLedgerRow,
    PerfProfilerPolicy, PerfProfilerRing, PerfSubsystem, SPAN_RING_CAPACITY, evaluate_abab,
    evaluate_ledger, run_selftest,
};

struct CountingAlloc;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_HOT_PATH: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_if_hot_path() {
    if TRACK_ALLOCS.load(Ordering::Acquire) && IN_HOT_PATH.try_with(Cell::get).unwrap_or(false) {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn thousand_span_ring_wrap_and_exact_per_subsystem_percentiles() {
    let mut ring = PerfProfilerRing::new();
    for i in 0..1_000u64 {
        let sub = PerfSubsystem::ALL[(i as usize) % PerfSubsystem::ALL.len()];
        // Deterministic duration sequence 1..=100 per subsystem across retained window.
        let dur = ((i / 10) + 1) * 10;
        let seq = ring.record_span((i % 16) as u16, sub, 0x5000 + (i % 13), i * 500, dur);
        assert_eq!(seq, i + 1);
    }

    assert_eq!(ring.total_recorded(), 1_000);
    assert_eq!(ring.len(), SPAN_RING_CAPACITY);
    assert_eq!(
        ring.dropped_before_wrap(),
        1_000 - SPAN_RING_CAPACITY as u64
    );

    let ordered = ring.ordered_spans();
    assert_eq!(ordered.len(), SPAN_RING_CAPACITY);
    assert_eq!(ordered[0].seq, 489);
    assert_eq!(ordered[SPAN_RING_CAPACITY - 1].seq, 1_000);
    for w in ordered.windows(2) {
        assert_eq!(w[1].seq, w[0].seq + 1);
    }

    // Verify exact nearest-rank percentiles on an explicit 100-sample distribution (10..=1000 us).
    let mut exact = PerfProfilerRing::new();
    for v in 1..=100u64 {
        exact.record_span(0, PerfSubsystem::LlmPrefillDecode, 0x77, v * 1_000, v * 10);
    }
    let stats = exact.subsystem_stats(PerfSubsystem::LlmPrefillDecode);
    assert_eq!(stats.count, 100);
    assert_eq!(stats.total_us, 50_500);
    assert_eq!(stats.p50_us, 500);
    assert_eq!(stats.p95_us, 950);
    assert_eq!(stats.p99_us, 990);
    assert_eq!(stats.max_us, 1_000);

    let all = exact.all_subsystem_stats();
    assert_eq!(all[PerfSubsystem::LlmPrefillDecode.index()], stats);
    assert_eq!(all[PerfSubsystem::AudioMix.index()].count, 0);
}

#[test]
fn frame_jank_overlap_attribution_clamps_boundaries_and_isolates_residual() {
    let mut ring = PerfProfilerRing::new();

    // Outside frame completely (before and after).
    ring.record_span(0, PerfSubsystem::NetworkRxTx, 0x111, 0, 5_000);
    ring.record_span(0, PerfSubsystem::NetworkRxTx, 0x112, 60_000, 10_000);

    // Frame window: [10_000, 40_000] (30_000 us > 16_667 us budget -> jank!).
    // 1. DesktopCompositor runs [10_000, 12_000] = 2_000 us.
    ring.record_span(0, PerfSubsystem::DesktopCompositor, 0xC001, 10_000, 2_000);
    // 2. LlmPrefillDecode starts BEFORE frame [6_000, 27_000] -> clamped to [10_000, 27_000] = 17_000 us.
    ring.record_span(0, PerfSubsystem::LlmPrefillDecode, 0xA444, 6_000, 21_000);
    // 3. StorageServiceRpc runs on Core 1 concurrently [20_000, 32_000] = 12_000 us
    //    and extends past frame in a second span [36_000, 45_000] -> clamped to [36_000, 40_000] = 4_000 us.
    ring.record_span(1, PerfSubsystem::StorageServiceRpc, 0x5701, 20_000, 12_000);
    ring.record_span(1, PerfSubsystem::StorageServiceRpc, 0x5702, 36_000, 9_000);

    let window = FrameWindow {
        frame_id: 901,
        start_us: 10_000,
        end_us: 40_000,
        budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
    };
    let blame = ring.attribute_jank(window);
    assert!(blame.is_jank);
    assert_eq!(blame.frame_id, 901);
    assert_eq!(blame.frame_duration_us, 30_000);
    assert_eq!(blame.overlapping_spans, 4);
    assert_eq!(
        blame.subsystem_overlap_us[PerfSubsystem::DesktopCompositor.index()],
        2_000
    );
    assert_eq!(
        blame.subsystem_overlap_us[PerfSubsystem::LlmPrefillDecode.index()],
        17_000
    );
    assert_eq!(
        blame.subsystem_overlap_us[PerfSubsystem::StorageServiceRpc.index()],
        16_000
    );
    assert_eq!(
        blame.subsystem_overlap_us[PerfSubsystem::NetworkRxTx.index()],
        0
    );
    assert_eq!(
        blame.dominant_subsystem,
        Some(PerfSubsystem::LlmPrefillDecode)
    );
    assert_eq!(blame.dominant_overlap_us, 17_000);
    assert_eq!(blame.dominant_site_hash, 0xA444);
    assert_eq!(blame.dominant_site_overlap_us, 17_000);
    // Union of [10_000, 32_000] (22_000 us) U [36_000, 40_000] (4_000 us) = 26_000 us.
    // Unexplained gap is [32_000, 36_000] = 4_000 us!
    assert_eq!(blame.union_attributed_us, 26_000);
    assert_eq!(blame.unexplained_residual_us, 4_000);

    // Non-jank 144 Hz frame check.
    let fast = ring.attribute_jank(FrameWindow {
        frame_id: 902,
        start_us: 100_000,
        end_us: 105_000,
        budget_us: DEFAULT_FRAME_BUDGET_144HZ_US,
    });
    assert!(!fast.is_jank);
    assert_eq!(fast.dominant_subsystem, None);
    assert_eq!(fast.unexplained_residual_us, 5_000);
}

#[test]
fn steady_frame_ledger_gate_and_paired_abab_verdicts() {
    let policy = PerfProfilerPolicy::default();

    // Passing improvements across all default ledger rows.
    let pass = evaluate_ledger(
        &policy.ledger_rows,
        &[
            (
                "desktop_60hz_steady",
                CandidatePerfSample {
                    p99_us: 7_200,
                    max_us: 12_000,
                    rss_kib: 120_000,
                    min_fps_x100: 5_990,
                },
            ),
            (
                "vr_144hz_stream",
                CandidatePerfSample {
                    p99_us: 4_800,
                    max_us: 7_500,
                    rss_kib: 190_000,
                    min_fps_x100: 14_200,
                },
            ),
        ],
    );
    assert_eq!(pass, LedgerGateVerdict::Passed);

    // Reject p99 regression.
    assert_eq!(
        evaluate_ledger(
            &policy.ledger_rows,
            &[(
                "desktop_60hz_steady",
                CandidatePerfSample {
                    p99_us: 17_000,
                    max_us: 20_000,
                    rss_kib: 120_000,
                    min_fps_x100: 5_900,
                },
            )],
        ),
        LedgerGateVerdict::Regressed {
            row_id: String::from("desktop_60hz_steady"),
            metric: LedgerMetric::P99Us,
            baseline: 8_500,
            candidate: 17_000,
            budget: 16_667,
        }
    );

    // Reject max-pause regression.
    assert!(matches!(
        evaluate_ledger(
            &policy.ledger_rows,
            &[(
                "desktop_60hz_steady",
                CandidatePerfSample {
                    p99_us: 9_000,
                    max_us: 35_000,
                    rss_kib: 120_000,
                    min_fps_x100: 5_900,
                },
            )],
        ),
        LedgerGateVerdict::Regressed {
            metric: LedgerMetric::MaxUs,
            ..
        }
    ));

    // Reject RSS budget breach.
    assert!(matches!(
        evaluate_ledger(
            &policy.ledger_rows,
            &[(
                "desktop_60hz_steady",
                CandidatePerfSample {
                    p99_us: 9_000,
                    max_us: 15_000,
                    rss_kib: 170_000,
                    min_fps_x100: 5_900,
                },
            )],
        ),
        LedgerGateVerdict::Regressed {
            metric: LedgerMetric::RssKib,
            ..
        }
    ));

    // Reject FPS floor drop.
    assert!(matches!(
        evaluate_ledger(
            &policy.ledger_rows,
            &[(
                "vr_144hz_stream",
                CandidatePerfSample {
                    p99_us: 5_000,
                    max_us: 8_000,
                    rss_kib: 200_000,
                    min_fps_x100: 12_800,
                },
            )],
        ),
        LedgerGateVerdict::Regressed {
            metric: LedgerMetric::MinFpsX100,
            ..
        }
    ));

    // Reject unknown row_id fail-closed.
    assert_eq!(
        evaluate_ledger(
            &policy.ledger_rows,
            &[(
                "untracked_layout",
                CandidatePerfSample {
                    p99_us: 1_000,
                    max_us: 1_000,
                    rss_kib: 1_000,
                    min_fps_x100: 6_000,
                },
            )],
        ),
        LedgerGateVerdict::MissingBaseline {
            row_id: String::from("untracked_layout"),
        }
    );

    // Paired ABAB verdicts across all 4 regimes.
    let imp = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 2_355_000,
                candidate_b: 613_000,
            },
            AbabPair {
                baseline_a: 2_340_000,
                candidate_b: 620_000,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    assert!(matches!(
        imp,
        AbabVerdict::ConfirmedImprovement {
            pairs_used: 2,
            median_delta_ppm,
            ..
        } if median_delta_ppm < -700_000
    ));

    let reg = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 11_200,
            },
            AbabPair {
                baseline_a: 10_100,
                candidate_b: 11_350,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    assert!(matches!(
        reg,
        AbabVerdict::ConfirmedRegression {
            pairs_used: 2,
            median_delta_ppm,
            ..
        } if median_delta_ppm > 100_000
    ));

    let flat = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 10_040,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_970,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 10_010,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    assert!(matches!(
        flat,
        AbabVerdict::NoMeaningfulDifference { pairs_used: 3, .. }
    ));

    let noisy = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_000,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 11_100,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_200,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    assert!(matches!(
        noisy,
        AbabVerdict::NeedMorePairs { pairs_seen: 3, .. }
    ));

    // Wide spread relative to median must also refuse premature confirmation.
    let high_spread = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_600,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 8_400,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    assert!(matches!(
        high_spread,
        AbabVerdict::NeedMorePairs { pairs_seen: 2, .. }
    ));
}

#[test]
fn zero_heap_allocations_across_five_thousand_hot_path_iterations() {
    let mut ring = PerfProfilerRing::new();
    let mut blame = JankAttribution::default();

    // Prove the counting allocator actually catches a real heap allocation on this thread.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);
    let canary = black_box(Box::new(0xDEAD_BEEFu64));
    drop(canary);
    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    assert!(
        ALLOC_COUNT.load(Ordering::Acquire) >= 1,
        "counting global allocator must observe intentional canary allocation"
    );

    // Now prove 5,000 hot-path record_span + attribute_jank_into + subsystem_stats calls allocate 0 bytes.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);

    for i in 0..5_000u64 {
        let sub = PerfSubsystem::ALL[(i as usize) % PerfSubsystem::ALL.len()];
        let start = i * 4_000;
        let dur = 500 + (i % 25) * 1_000;
        ring.record_span((i % 8) as u16, sub, 0x9000 + (i % 16), start, dur);
        let win = FrameWindow {
            frame_id: i,
            start_us: start,
            end_us: start.saturating_add(20_000),
            budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
        };
        ring.attribute_jank_into(win, &mut blame);
        if i % 250 == 0 {
            let st = ring.subsystem_stats(sub);
            assert!(st.count >= 1);
        }
    }

    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::Acquire);
    assert_eq!(
        allocs, 0,
        "hot path record_span + attribute_jank_into + subsystem_stats must perform 0 heap allocations"
    );
    assert_eq!(ring.total_recorded(), 5_000);
    assert_eq!(ring.len(), SPAN_RING_CAPACITY);
    assert!(blame.is_jank);
}

#[test]
fn crnprf01_codec_round_trip_every_byte_tamper_and_selftest() {
    let mut policy = PerfProfilerPolicy {
        generation: 42,
        ..Default::default()
    };
    policy.ledger_rows.push(PerfLedgerRow {
        row_id: String::from("qwen4_q4km_two_windows"),
        baseline_p99_us: 12_000,
        max_p99_budget_us: 16_667,
        baseline_max_us: 20_000,
        max_pause_budget_us: 30_000,
        baseline_rss_kib: 524_288,
        max_rss_budget_kib: 655_360,
        baseline_min_fps_x100: 5_900,
        min_fps_budget_x100: 5_400,
    });

    let encoded = policy.encode().expect("encode valid policy");
    let decoded = PerfProfilerPolicy::decode(&encoded).expect("decode valid policy");
    assert_eq!(decoded, policy);
    let (same, fell_back) = PerfProfilerPolicy::decode_or_default(&encoded);
    assert!(!fell_back);
    assert_eq!(same, policy);

    // Exhaustive single-byte tamper rejection across every single byte of the CRNPRF01 blob.
    for idx in 0..encoded.len() {
        let mut bad = encoded.clone();
        bad[idx] ^= 0x5A;
        assert!(
            PerfProfilerPolicy::decode(&bad).is_err(),
            "byte flip at index {idx} must fail CRC/structural validation"
        );
        let (fallback, used_default) = PerfProfilerPolicy::decode_or_default(&bad);
        assert!(used_default);
        assert_eq!(fallback, PerfProfilerPolicy::default());
    }

    // Truncated and trailing-byte payloads must fail closed.
    assert!(PerfProfilerPolicy::decode(&encoded[..encoded.len() - 1]).is_err());
    let mut extended = encoded.clone();
    extended.push(0);
    assert!(PerfProfilerPolicy::decode(&extended).is_err());

    let report = run_selftest().expect("built-in perf profiler selftest must pass");
    assert_eq!(report.ring_spans_recorded, 1_000);
    assert_eq!(report.ring_retained, SPAN_RING_CAPACITY);
    assert_eq!(report.ring_dropped, 488);
    assert!(report.percentiles_verified);
    assert!(report.jank_attribution_verified);
    assert!(report.ledger_gate_verified);
    assert!(report.abab_verdicts_verified);
    assert!(report.codec_verified);
}
