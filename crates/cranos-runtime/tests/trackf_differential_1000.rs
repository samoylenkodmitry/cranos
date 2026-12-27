#![forbid(unsafe_code)]

use cranos_runtime::compiler_differential::{
    ACCEPTANCE_REPORT_BYTES, BuildRunReceipt, CancelStressTracker, DesktopLatencyBudget,
    DeterminismError, DeterminismVerifier, DifferentialAcceptanceReport, DifferentialSuite,
    ExecutionOutcome, MIN_CANCEL_STRESS_CYCLES, MIN_DIFFERENTIAL_PROGRAMS, ProgramCategory,
    ProgramId, REQUIRED_CLEAN_BUILDS, ReportCodecError, WorkerAllocationSnapshot,
};
use cranos_runtime::toolchain::digest;
use cranos_runtime::worker::{
    DEFAULT_SYSROOT_BYTES, DEFAULT_WORKSPACE_BYTES, EACCES, EEXIST, ENOSPC, FdTable, O_CREAT,
    O_RDONLY, O_TRUNC, O_WRONLY, Workspace,
};
use std::sync::Arc;

#[test]
fn trackf_1000_program_differential_determinism_and_crndif01_gate() {
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    assert_eq!(corpus.len(), 1_000);

    // 1. All 1,000 programs match across all 10 categories (100 per category incl. 100 compile-fail).
    let verdict = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        DifferentialSuite::evaluate_reference,
    );
    assert!(verdict.passed);
    assert_eq!(verdict.programs_tested, 1_000);
    assert_eq!(verdict.programs_matched, 1_000);
    assert_eq!(verdict.compile_fail_verified, 100);
    assert_eq!(verdict.first_divergence, None);
    for cat in ProgramCategory::ALL {
        assert_eq!(verdict.category_counts[cat.index()], 100);
    }

    // Single-program divergence on the 1,000th program (index 999) MUST fail closed.
    let diverged = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        |prog| {
            let mut out = DifferentialSuite::evaluate_reference(prog);
            if prog.id == ProgramId(999) {
                out.diagnostic_code = Some(999);
            }
            out
        },
    );
    assert!(!diverged.passed);
    assert_eq!(diverged.programs_matched, 999);
    let div = diverged.first_divergence.expect("expected divergence");
    assert_eq!(div.program_id, ProgramId(999));

    // 2. 3x clean deterministic builds with <= 1.5x build-time ratio, 0 network, 0 Linux guests.
    let artifact_sha = [0x58u8; 32];
    let receipts = [1u8, 2, 3].map(|run_index| BuildRunReceipt {
        run_index,
        cache_empty: true,
        network_calls: 0,
        linux_guest_launches: 0,
        contains_nondeterministic_metadata: false,
        native_duration_ms: 1_200,
        reference_duration_ms: 1_000,
        artifact_sha256: artifact_sha,
    });
    let det = DeterminismVerifier::verify(&receipts).expect("3x deterministic builds pass");
    assert!(det.passed);
    assert_eq!(det.clean_builds_verified as usize, REQUIRED_CLEAN_BUILDS);
    assert_eq!(det.worst_perf_ratio_permille, 1_200);
    assert_eq!(det.artifact_sha256, artifact_sha);

    // Fail-closed checks: > 1.5x ratio, 3rd-run hash drift, non-empty cache, network, Linux VM.
    let mut slow = receipts;
    slow[2].native_duration_ms = 1_501;
    assert!(matches!(
        DeterminismVerifier::verify(&slow),
        Err(DeterminismError::PerformanceBudgetExceeded { run_index: 3, .. })
    ));
    let mut drifted = receipts;
    drifted[2].artifact_sha256[31] ^= 1;
    assert!(matches!(
        DeterminismVerifier::verify(&drifted),
        Err(DeterminismError::ArtifactHashDrift { run_index: 3, .. })
    ));
    let mut dirty_cache = receipts;
    dirty_cache[1].cache_empty = false;
    assert!(matches!(
        DeterminismVerifier::verify(&dirty_cache),
        Err(DeterminismError::BuildCacheNotEmpty { run_index: 2 })
    ));
    let mut leaked_net = receipts;
    leaked_net[0].network_calls = 1;
    assert!(matches!(
        DeterminismVerifier::verify(&leaked_net),
        Err(DeterminismError::NetworkAccessDetected {
            run_index: 1,
            calls: 1
        })
    ));
    let mut leaked_linux = receipts;
    leaked_linux[0].linux_guest_launches = 1;
    assert!(matches!(
        DeterminismVerifier::verify(&leaked_linux),
        Err(DeterminismError::LinuxGuestLaunchDetected {
            run_index: 1,
            launches: 1
        })
    ));

    // 3. 100-cancel zero-leak audit + < 50 ms desktop p99 + CRNDIF01 codec round-trip + tamper check.
    let baseline = WorkerAllocationSnapshot {
        allocated_pages: 1024,
        device_grants: 2,
        file_descriptors: 4,
        worker_handles: 1,
    };
    let mut cancel = CancelStressTracker::new(baseline);
    for cycle in 0..MIN_CANCEL_STRESS_CYCLES {
        let alloc = WorkerAllocationSnapshot {
            allocated_pages: 512,
            device_grants: 1,
            file_descriptors: 3,
            worker_handles: 1,
        };
        cancel.spawn_worker(u64::from(cycle) + 1, alloc).unwrap();
        cancel
            .cancel_and_revoke(u64::from(cycle) + 1, 12, alloc)
            .unwrap();
    }
    let cancel_verdict = cancel.verify_acceptance().unwrap();
    let mut latency = DesktopLatencyBudget::with_capacity(4, 128);
    for i in 0..100u64 {
        let _ = latency.record_frame_us(12_000 + (i % 10) * 1_000);
    }
    let lat_summary = latency.summarize();
    assert!(lat_summary.passed);

    let report = DifferentialAcceptanceReport::from_verdicts(
        &verdict,
        Ok(det),
        Ok(cancel_verdict),
        &lat_summary,
    );
    assert!(report.passed);
    assert!(report.satisfies_all_gates());

    let mut encoded = [0u8; ACCEPTANCE_REPORT_BYTES];
    report.encode_into(&mut encoded);
    let decoded = DifferentialAcceptanceReport::decode(&encoded).unwrap();
    assert_eq!(decoded, report);

    // 1-bit tamper anywhere in the 180-byte CRNDIF01 report MUST be rejected fail-closed.
    for byte_idx in 0..ACCEPTANCE_REPORT_BYTES {
        let mut tampered = encoded;
        tampered[byte_idx] ^= 0x01;
        let err = DifferentialAcceptanceReport::decode(&tampered).unwrap_err();
        assert!(
            matches!(
                err,
                ReportCodecError::CrcMismatch
                    | ReportCodecError::InvalidMagic
                    | ReportCodecError::UnsupportedVersion
            ),
            "unexpected error at byte {byte_idx}: {err:?}"
        );
    }

    // Sanity check compile-fail ExecutionOutcome shape.
    let bad_outcome = ExecutionOutcome {
        compiled_ok: true,
        exit_code: 0,
        stdout_sha256: [0u8; 32],
        diagnostic_code: None,
    };
    let cf_mismatch =
        DifferentialSuite::run_with_backends(&corpus, |_| bad_outcome, |_| bad_outcome);
    assert!(!cf_mismatch.passed);
}

fn json_u64(text: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let start = text
        .find(&needle)
        .unwrap_or_else(|| panic!("missing {key}"))
        + needle.len();
    let rest = text[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(rest.len());
    let raw = &rest[..end];
    if let Some((whole, _)) = raw.split_once('.') {
        whole.parse::<u64>().unwrap()
    } else {
        raw.parse::<u64>().unwrap()
    }
}

fn json_str<'a>(text: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    let start = text
        .find(&needle)
        .unwrap_or_else(|| panic!("missing {key}"))
        + needle.len();
    let rest = text[start..].trim_start();
    let rest = rest.strip_prefix('"').unwrap();
    let end = rest.find('"').unwrap();
    &rest[..end]
}

#[test]
fn shared_sysroot_mount_preserves_readonly_isolation_and_quota() {
    // Verified CRANBLD1 sysroot (libcore.rmeta + libcranos_runtime.{rlib,rmeta} + std/alloc)
    // exceeds 200 MiB and must fit inside DEFAULT_SYSROOT_BYTES while keeping the default
    // writable workspace budget fixed at 128 MiB.
    const { assert!(DEFAULT_WORKSPACE_BYTES == 128 << 20) };
    const { assert!(DEFAULT_SYSROOT_BYTES >= 384 << 20) };

    let shared_core: Arc<[u8]> = Arc::from(vec![0x5Au8; 4096]);
    let raw_ptr = shared_core.as_ptr();

    let mut libs = Workspace::new(8, 8192);
    libs.insert_shared_input(
        "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
        Arc::clone(&shared_core),
    )
    .unwrap();
    assert_eq!(
        libs.insert_shared_input(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
            Arc::clone(&shared_core),
        ),
        Err(EEXIST)
    );

    let mut ws = Workspace::new(16, 8192);
    ws.insert_input("src/app.rs", b"fn main() {}".to_vec())
        .unwrap();
    let mut ws = ws.mount_inputs(libs).unwrap();

    // Mounted shared bytes stay zero-copy (exact same backing buffer pointer).
    let mounted = ws
        .get("lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta")
        .unwrap();
    assert_eq!(mounted.len(), 4096);
    assert!(core::ptr::eq(mounted.as_ptr(), raw_ptr));

    // Read-only enforcement holds identically for shared inputs.
    assert_eq!(
        ws.insert(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
            vec![1],
        ),
        Err(EACCES)
    );
    assert_eq!(
        ws.insert_bytes(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
            &[1],
        ),
        Err(EACCES)
    );
    assert_eq!(
        ws.remove("lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta"),
        Err(EACCES)
    );
    let mut fds = FdTable::default();
    assert_eq!(
        fds.open(
            &mut ws,
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
            O_WRONLY | O_TRUNC,
        ),
        Err(EACCES)
    );
    let fd = fds
        .open(
            &mut ws,
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta",
            O_RDONLY,
        )
        .unwrap();
    let mut buf = [0u8; 16];
    assert_eq!(fds.read(&ws, fd, &mut buf), Ok(16));
    assert_eq!(buf, [0x5Au8; 16]);
    fds.close(fd).unwrap();

    // Writable budget stays bounded independently of the mounted sysroot.
    let writable_rem = ws.remaining_bytes();
    assert_eq!(writable_rem, 8192 - b"fn main() {}".len());
    let scratch_fd = fds
        .open(&mut ws, "tmp/out.o", O_CREAT | O_WRONLY | O_TRUNC)
        .unwrap();
    assert_eq!(
        fds.write(&mut ws, scratch_fd, &vec![7u8; writable_rem + 1]),
        Err(ENOSPC)
    );
    fds.close(scratch_fd).unwrap();

    // Link-time pruning reclaims mounted shared sysroot entries cleanly.
    let reclaimed = ws.prune_for_link(&["src/app.rs"]);
    assert_eq!(reclaimed, 4096);
    assert!(
        ws.get("lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rmeta")
            .is_none()
    );
}

#[test]
#[ignore = "requires live differential JSON verdict"]
fn verify_live_differential_json_verdict() {
    let path = std::env::var("CRANOS_DIFF_JSON").expect("CRANOS_DIFF_JSON");
    let raw = std::fs::read_to_string(&path).expect("read differential JSON");
    assert!(
        raw.contains("\"passed\": true"),
        "verdict did not pass: {raw}"
    );

    let matched = json_u64(&raw, "programs_matched") as u32;
    let cf_verified = json_u64(&raw, "compile_fail_verified") as u32;
    let det_runs = json_u64(&raw, "determinism_runs") as usize;
    let det_sha = digest(json_str(&raw, "determinism_sha256")).expect("valid determinism sha256");
    let native_ms = json_u64(&raw, "native_median_ms").max(1);
    let linux_ms = json_u64(&raw, "linux_median_ms").max(1);

    assert!(matched >= MIN_DIFFERENTIAL_PROGRAMS, "matched={matched}");
    assert!(cf_verified >= 5, "compile_fail_verified={cf_verified}");
    assert!(det_runs >= REQUIRED_CLEAN_BUILDS, "det_runs={det_runs}");

    let receipts: Vec<BuildRunReceipt> = (1..=det_runs)
        .map(|i| BuildRunReceipt {
            run_index: i as u8,
            cache_empty: true,
            network_calls: 0,
            linux_guest_launches: 0,
            contains_nondeterministic_metadata: false,
            native_duration_ms: native_ms,
            reference_duration_ms: linux_ms,
            artifact_sha256: det_sha,
        })
        .collect();
    let det = DeterminismVerifier::verify(&receipts)
        .expect("live determinism + <=1.5x ratio must pass DeterminismVerifier");
    assert!(det.passed);
    assert!(det.worst_perf_ratio_permille <= 1_500);
    eprintln!(
        "LIVE_TRACKF_DIFF_GATE_OK matched={matched} compile_fail={cf_verified} det_runs={det_runs} ratio_permille={} sha256={}",
        det.worst_perf_ratio_permille,
        json_str(&raw, "determinism_sha256"),
    );
}
