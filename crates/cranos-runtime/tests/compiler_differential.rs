use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::compiler_differential::{
    ACCEPTANCE_REPORT_BYTES, ACCEPTANCE_REPORT_MAGIC, BuildRunReceipt, CancelAuditError,
    CancelStressTracker, CompilerThrottleAction, DESKTOP_P99_BUDGET_US, DesktopLatencyBudget,
    DeterminismError, DeterminismVerifier, DifferentialAcceptanceReport, DifferentialSuite,
    MAX_CANCEL_REVOCATION_MS, MIN_CANCEL_STRESS_CYCLES, MIN_DIFFERENTIAL_PROGRAMS, ProgramCategory,
    ProgramId, REQUIRED_CLEAN_BUILDS, ReportCodecError, WorkerAllocationSnapshot, run_selftest,
};

fn clean_receipt(
    run_index: u8,
    artifact_sha256: [u8; 32],
    native_ms: u64,
    ref_ms: u64,
) -> BuildRunReceipt {
    BuildRunReceipt {
        run_index,
        cache_empty: true,
        network_calls: 0,
        linux_guest_launches: 0,
        contains_nondeterministic_metadata: false,
        native_duration_ms: native_ms,
        reference_duration_ms: ref_ms,
        artifact_sha256,
    }
}

#[test]
fn differential_1000_program_suite_parity_and_single_bit_mismatch_detection() {
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    assert_eq!(corpus.len(), 1_000);

    // 1,000/1,000 matching across all 10 mandatory language & diagnostic categories.
    let pass_verdict = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        DifferentialSuite::evaluate_reference,
    );
    assert!(pass_verdict.passed);
    assert_eq!(pass_verdict.programs_tested, 1_000);
    assert_eq!(pass_verdict.programs_matched, 1_000);
    assert_eq!(pass_verdict.compile_fail_verified, 100);
    assert_eq!(pass_verdict.first_divergence, None);
    for cat in ProgramCategory::ALL {
        assert_eq!(pass_verdict.category_counts[cat.index()], 100);
    }

    // Injected single-bit stdout mismatch on program #737 is caught immediately fail-closed.
    let mismatch_verdict = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        |prog| {
            let mut out = DifferentialSuite::evaluate_reference(prog);
            if prog.id == ProgramId(737) {
                out.stdout_sha256[15] ^= 0x01;
            }
            out
        },
    );
    assert!(!mismatch_verdict.passed);
    assert_eq!(mismatch_verdict.programs_matched, 999);
    let div = mismatch_verdict
        .first_divergence
        .expect("divergence on program #737");
    assert_eq!(div.program_id, ProgramId(737));
    assert_eq!(div.category, corpus[737].category);
    assert_ne!(div.reference.stdout_sha256, div.native.stdout_sha256);

    // Injected diagnostic code mismatch on a CompileFailDiagnostics program is caught fail-closed.
    let diag_id = corpus
        .iter()
        .find(|p| p.category == ProgramCategory::CompileFailDiagnostics)
        .unwrap()
        .id;
    let diag_verdict = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        |prog| {
            let mut out = DifferentialSuite::evaluate_reference(prog);
            if prog.id == diag_id {
                out.diagnostic_code = Some(999);
            }
            out
        },
    );
    assert!(!diag_verdict.passed);
    assert_eq!(diag_verdict.first_divergence.unwrap().program_id, diag_id);

    // Corpus below 1,000 programs fails Section 9 gate even with 100% match.
    let small = DifferentialSuite::generate_corpus(500);
    let small_verdict = DifferentialSuite::run_with_backends(
        &small,
        DifferentialSuite::evaluate_reference,
        DifferentialSuite::evaluate_reference,
    );
    assert!(!small_verdict.passed);
}

#[test]
fn determinism_3x_clean_builds_airgap_linux_free_and_perf_ratio_gate() {
    let hash = [0xABu8; 32];
    let good_runs = [
        clean_receipt(1, hash, 14_900, 10_000),
        clean_receipt(2, hash, 15_000, 10_000),
        clean_receipt(3, hash, 13_200, 10_000),
    ];
    let verdict = DeterminismVerifier::verify(&good_runs).expect("3x identical clean builds pass");
    assert!(verdict.passed);
    assert_eq!(
        verdict.clean_builds_verified as usize,
        REQUIRED_CLEAN_BUILDS
    );
    assert_eq!(verdict.artifact_sha256, hash);
    assert_eq!(verdict.total_network_calls, 0);
    assert_eq!(verdict.total_linux_guest_launches, 0);
    assert_eq!(verdict.worst_perf_ratio_permille, 1_500);

    // Fewer than 3 runs rejected.
    assert_eq!(
        DeterminismVerifier::verify(&good_runs[..2]),
        Err(DeterminismError::InsufficientCleanRuns { provided: 2 })
    );

    // Artifact hash drift on run 3 rejected.
    let mut drifted = good_runs;
    drifted[2].artifact_sha256[31] ^= 0x01;
    assert_eq!(
        DeterminismVerifier::verify(&drifted),
        Err(DeterminismError::ArtifactHashDrift {
            run_index: 3,
            expected: hash,
            actual: drifted[2].artifact_sha256,
        })
    );

    // Non-empty build cache rejected.
    let mut warm_cache = good_runs;
    warm_cache[1].cache_empty = false;
    assert_eq!(
        DeterminismVerifier::verify(&warm_cache),
        Err(DeterminismError::BuildCacheNotEmpty { run_index: 2 })
    );

    // Any outbound network call rejected.
    let mut net_call = good_runs;
    net_call[0].network_calls = 1;
    assert_eq!(
        DeterminismVerifier::verify(&net_call),
        Err(DeterminismError::NetworkAccessDetected {
            run_index: 1,
            calls: 1,
        })
    );

    // Any Linux guest VM launch rejected.
    let mut linux_launch = good_runs;
    linux_launch[2].linux_guest_launches = 1;
    assert_eq!(
        DeterminismVerifier::verify(&linux_launch),
        Err(DeterminismError::LinuxGuestLaunchDetected {
            run_index: 3,
            launches: 1,
        })
    );

    // Nondeterministic timestamp/path metadata rejected.
    let mut nondet = good_runs;
    nondet[1].contains_nondeterministic_metadata = true;
    assert_eq!(
        DeterminismVerifier::verify(&nondet),
        Err(DeterminismError::NondeterministicMetadataDetected { run_index: 2 })
    );

    // Clean-build slowdown > 1.5x rejected (`15_001 ms` vs `10_000 ms`).
    let mut slow = good_runs;
    slow[2].native_duration_ms = 15_001;
    assert_eq!(
        DeterminismVerifier::verify(&slow),
        Err(DeterminismError::PerformanceBudgetExceeded {
            run_index: 3,
            native_ms: 15_001,
            reference_ms: 10_000,
        })
    );
}

#[test]
fn cancel_100_cycles_zero_leaks_and_100ms_revocation_enforcement() {
    let baseline = WorkerAllocationSnapshot {
        allocated_pages: 1_024,
        device_grants: 6,
        file_descriptors: 20,
        worker_handles: 3,
    };
    let mut tracker = CancelStressTracker::new(baseline);

    for cycle in 1u64..=u64::from(MIN_CANCEL_STRESS_CYCLES) {
        let alloc = WorkerAllocationSnapshot {
            allocated_pages: 128 + (cycle % 64),
            device_grants: 3,
            file_descriptors: 10,
            worker_handles: 1,
        };
        let revocation_ms = 5 + (cycle % 96); // strictly <= 100 ms
        tracker.spawn_worker(cycle, alloc).unwrap();
        tracker
            .cancel_and_revoke(cycle, revocation_ms, alloc)
            .unwrap();
        assert!(tracker.residual_delta().is_zero());
    }

    let verdict = tracker.verify_acceptance().expect("100 clean cancels pass");
    assert!(verdict.passed);
    assert_eq!(verdict.cycles_completed, 100);
    assert!(verdict.max_revocation_ms <= MAX_CANCEL_REVOCATION_MS);
    assert!(verdict.leaked.is_zero());

    // Injected 1-page leak is caught immediately and fails verify_acceptance.
    let mut leak_tracker = CancelStressTracker::new(baseline);
    let alloc = WorkerAllocationSnapshot {
        allocated_pages: 64,
        device_grants: 2,
        file_descriptors: 4,
        worker_handles: 1,
    };
    leak_tracker.spawn_worker(1, alloc).unwrap();
    let mut short_reclaim = alloc;
    short_reclaim.allocated_pages -= 1;
    assert_eq!(
        leak_tracker.cancel_and_revoke(1, 20, short_reclaim),
        Err(CancelAuditError::ResourceLeakDetected {
            worker_id: 1,
            leaked: WorkerAllocationSnapshot {
                allocated_pages: 1,
                device_grants: 0,
                file_descriptors: 0,
                worker_handles: 0,
            },
        })
    );
    assert!(leak_tracker.verify_acceptance().is_err());

    // Injected 101 ms revocation latency is caught immediately.
    let mut slow_tracker = CancelStressTracker::new(baseline);
    slow_tracker.spawn_worker(7, alloc).unwrap();
    assert_eq!(
        slow_tracker.cancel_and_revoke(7, 101, alloc),
        Err(CancelAuditError::RevocationLatencyExceeded {
            worker_id: 7,
            elapsed_ms: 101,
        })
    );
    assert!(slow_tracker.verify_acceptance().is_err());
}

#[test]
fn desktop_p99_latency_budget_and_compiler_backpressure_hysteresis() {
    let mut budget = DesktopLatencyBudget::new(4);
    assert_eq!(budget.active_worker_quota(), 4);
    assert!(!budget.is_non_critical_paused());

    // Normal cool frames stay at full parallelism.
    for _ in 0..95 {
        assert_eq!(
            budget.record_frame_us(12_000),
            CompilerThrottleAction::KeepCurrentQuota
        );
    }

    // Crossing 32 ms warning threshold throttles workers from 4 -> 2.
    assert_eq!(
        budget.record_frame_us(34_500),
        CompilerThrottleAction::ThrottleWorkers
    );
    assert_eq!(budget.active_worker_quota(), 2);

    // Crossing 42 ms critical threshold pauses non-critical codegen & clamps quota to 1.
    assert_eq!(
        budget.record_frame_us(44_000),
        CompilerThrottleAction::PauseNonCriticalCodegen
    );
    assert_eq!(budget.active_worker_quota(), 1);
    assert!(budget.is_non_critical_paused());

    // 4 consecutive cool frames <= 24 ms trigger hysteresis recovery back to full parallelism.
    for _ in 0..3 {
        assert_eq!(
            budget.record_frame_us(14_000),
            CompilerThrottleAction::KeepCurrentQuota
        );
        assert!(budget.is_non_critical_paused());
    }
    assert_eq!(
        budget.record_frame_us(14_000),
        CompilerThrottleAction::ResumeFullParallelism
    );
    assert_eq!(budget.active_worker_quota(), 4);
    assert!(!budget.is_non_critical_paused());

    let summary = budget.summarize();
    assert!(summary.passed);
    assert!(summary.p99_us < DESKTOP_P99_BUDGET_US);
    assert_eq!(summary.throttle_events, 1);
    assert_eq!(summary.pause_events, 1);

    // Breaching p99 >= 50 ms fails the desktop responsiveness gate.
    let mut breached = DesktopLatencyBudget::new(4);
    for i in 0..100 {
        let us = if i >= 98 { 52_000 } else { 15_000 };
        let _ = breached.record_frame_us(us);
    }
    let bad_summary = breached.summarize();
    assert!(!bad_summary.passed);
    assert!(bad_summary.p99_us >= DESKTOP_P99_BUDGET_US);
}

#[test]
fn crndif01_codec_roundtrip_tamper_detection_and_selftest_report() {
    let report = run_selftest();
    assert!(
        report.passed,
        "compiler_differential selftest failed: {report:?}"
    );
    assert_eq!(report.programs_tested, 1_000);
    assert_eq!(report.programs_matched, 1_000);
    assert_eq!(report.compile_fail_verified, 100);
    assert_eq!(report.clean_builds_verified, 3);
    assert!(report.worst_perf_ratio_permille <= 1_500);
    assert_eq!(report.total_network_calls, 0);
    assert_eq!(report.total_linux_guest_launches, 0);
    assert_eq!(report.cancel_cycles_completed, 100);
    assert!(report.max_revocation_ms <= MAX_CANCEL_REVOCATION_MS);
    assert_eq!(report.leaked_pages, 0);
    assert_eq!(report.leaked_grants, 0);
    assert_eq!(report.leaked_fds, 0);
    assert_eq!(report.leaked_handles, 0);
    assert!(report.latency_p99_us < DESKTOP_P99_BUDGET_US);
    assert!(report.throttle_events >= 1);
    assert!(report.pause_events >= 1);

    // Exact 180-byte CRNDIF01 round-trip.
    let encoded = report.encode();
    assert_eq!(encoded.len(), ACCEPTANCE_REPORT_BYTES);
    assert_eq!(&encoded[..8], &ACCEPTANCE_REPORT_MAGIC);
    assert_eq!(DifferentialAcceptanceReport::decode(&encoded), Ok(report));

    // Every single byte flip across the 180-byte CRNDIF01 record fails closed.
    for idx in 0..ACCEPTANCE_REPORT_BYTES {
        let mut flipped = encoded;
        flipped[idx] ^= 0x01;
        assert!(
            DifferentialAcceptanceReport::decode(&flipped).is_err(),
            "byte {idx} flip was not detected"
        );
    }

    // Even with a recomputed CRC32, forging `passed = 1` on a report with a Linux guest launch
    // fails closed with InconsistentPassVerdict!
    let mut forged = encoded;
    forged[32..36].copy_from_slice(&1u32.to_le_bytes()); // total_linux_guest_launches = 1
    let forged_crc = crc32_ieee(&forged[0..176]);
    forged[176..180].copy_from_slice(&forged_crc.to_le_bytes());
    assert_eq!(
        DifferentialAcceptanceReport::decode(&forged),
        Err(ReportCodecError::InconsistentPassVerdict)
    );
}
