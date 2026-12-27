use cranos_runtime::builder::BuildBackend;
use cranos_runtime::cranscript::HostedCranScriptEvaluator;
use cranos_runtime::generated_app::{
    AppRegistry, AppRights, CandidateSpec, DiagnosticPhase, FakeClock, LeafBackendKind,
    LeafExecError, LeafParityMismatch, LeafSandboxRunner, MAX_LEAF_ARGS, MAX_LEAF_ELF_BYTES,
    PreviewInteraction, PreviewServices, RecordedTelemetry, parse_leaf_args_json_into,
    push_sha256_hex_into, validate_pure_cranscript_leaf, wrap_pure_rust_leaf_source,
};

struct MockRing3Runner {
    mode: MockMode,
    calls: usize,
}

#[derive(Clone, Copy)]
enum MockMode {
    ExactScore,
    MismatchOnThird,
    FaultOnArgFive,
    Timeout,
    RejectWxElf,
}

impl MockRing3Runner {
    fn new(mode: MockMode) -> Self {
        Self { mode, calls: 0 }
    }
}

impl LeafSandboxRunner for MockRing3Runner {
    fn validate_elf(&self, elf: &[u8]) -> Result<(), LeafExecError> {
        if matches!(self.mode, MockMode::RejectWxElf) {
            return Err(LeafExecError::ElfRejected(String::from(
                "segment violates W^X (PF_W|PF_X)",
            )));
        }
        if elf.len() < 4 || &elf[..4] != b"\x7fELF" {
            return Err(LeafExecError::ElfRejected(String::from(
                "missing ELF magic",
            )));
        }
        Ok(())
    }

    fn run_leaf(&mut self, _elf: &[u8], args: [u64; MAX_LEAF_ARGS]) -> Result<u64, LeafExecError> {
        self.calls += 1;
        let a = args[0] as i64;
        let b = args[1] as i64;
        let c = args[2] as i64;
        match self.mode {
            MockMode::ExactScore => {
                let v = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13);
                Ok(v as u64)
            }
            MockMode::MismatchOnThird => {
                let mut v = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13);
                if a == 5 {
                    v = v.wrapping_add(1);
                }
                Ok(v as u64)
            }
            MockMode::FaultOnArgFive => {
                if a == 5 {
                    Err(LeafExecError::Fault {
                        vector: 6,
                        message: String::from("#UD"),
                    })
                } else {
                    let v = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13);
                    Ok(v as u64)
                }
            }
            MockMode::Timeout => Err(LeafExecError::Timeout),
            MockMode::RejectWxElf => Err(LeafExecError::ElfRejected(String::from("W^X"))),
        }
    }
}

const PURE_SCORE_APP: &str = r#"
fn score(a, b, c) {
    (a * a + b * 7) ^ (c + 13)
}

fn impure_ui(x) {
    let c = remember("k", || mutable_state(0));
    Column(|| {
        Text("Val " + x);
    });
    c.get()
}

fn App() {
    Column(|| {
        Text("Score " + score(3, 4, 2));
    });
}
"#;

fn fake_elf(tag: u8) -> Vec<u8> {
    let mut bytes = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
    bytes.extend_from_slice(&[tag; 64]);
    bytes
}

fn commit_score_app(reg: &mut AppRegistry, eval: &mut HostedCranScriptEvaluator, code: &str) {
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );
    let candidate = reg
        .stage_candidate(
            CandidateSpec {
                name: "scorer",
                title: "Scorer",
                code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            eval,
            &mut services,
        )
        .expect("stage scorer app");
    reg.commit_candidate(candidate, |_, _, _| Ok(()))
        .expect("commit scorer app");
}

#[test]
fn leaf_parity_switches_only_on_exact_match_and_supports_rollback_and_revision_invalidation() {
    let mut reg = AppRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    commit_score_app(&mut reg, &mut eval, PURE_SCORE_APP);

    let mut exact_runner = MockRing3Runner::new(MockMode::ExactScore);

    let empty_err = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            fake_elf(1),
            &mut exact_runner,
        )
        .expect_err("must refuse promotion with zero recorded samples");
    assert_eq!(empty_err, LeafParityMismatch::EmptySamples);
    assert_eq!(exact_runner.calls, 0);

    let samples_inputs: [[i64; 3]; 5] = [
        [0, 0, 0],
        [3, 4, 2],
        [5, -2, 9],
        [-7, 11, -4],
        [100, 25, 31],
    ];
    for args in samples_inputs {
        let expected = args[0]
            .wrapping_mul(args[0])
            .wrapping_add(args[1].wrapping_mul(7))
            ^ args[2].wrapping_add(13);
        let (val, backend) = reg
            .invoke_leaf("scorer", "score", &args, &mut eval, &mut exact_runner)
            .expect("cranscript baseline eval");
        assert_eq!(val, expected);
        assert_eq!(backend, LeafBackendKind::CranScript);
    }
    assert_eq!(reg.leaf_samples("scorer", "score").len(), 5);
    assert_eq!(exact_runner.calls, 0);

    let good_elf = fake_elf(0x42);
    let expected_sha = cranos_boot_info::digest::sha256(&good_elf);
    let receipt = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            good_elf.clone(),
            &mut exact_runner,
        )
        .expect("100% matching leaf must promote");
    assert!(receipt.parity_passed);
    assert_eq!(receipt.samples_verified, 5);
    assert_eq!(receipt.active_backend, LeafBackendKind::CompiledLeaf);
    assert_eq!(receipt.build_backend, BuildBackend::LinuxGuest);
    assert_eq!(receipt.artifact_sha256, expected_sha);
    assert_eq!(receipt.elf_bytes, good_elf.len());
    assert_eq!(exact_runner.calls, 5);

    let (live_val, live_backend) = reg
        .invoke_leaf(
            "scorer",
            "score",
            &[12, -3, 8],
            &mut eval,
            &mut exact_runner,
        )
        .expect("promoted compiled leaf execution");
    assert_eq!(live_backend, LeafBackendKind::CompiledLeaf);
    assert_eq!(live_val, (12 * 12 + (-3) * 7) ^ (8 + 13));
    assert_eq!(exact_runner.calls, 6);

    let status = reg
        .leaf_backend_status("scorer", "score")
        .expect("leaf status");
    assert_eq!(status.active_backend, LeafBackendKind::CompiledLeaf);
    assert_eq!(status.recorded_samples, 5);
    assert_eq!(status.samples_verified, 5);
    assert!(status.rollback_available);
    assert_eq!(status.artifact_sha256, Some(expected_sha));
    let mut sha_hex = String::new();
    push_sha256_hex_into(&expected_sha, &mut sha_hex);
    assert_eq!(sha_hex.len(), 64);

    let rolled = reg
        .rollback_leaf_backend("scorer", "score")
        .expect("rollback to cranscript");
    assert_eq!(rolled, LeafBackendKind::CranScript);
    let calls_before = exact_runner.calls;
    let (after_rb, rb_backend) = reg
        .invoke_leaf("scorer", "score", &[9, 2, 1], &mut eval, &mut exact_runner)
        .expect("cranscript after rollback");
    assert_eq!(rb_backend, LeafBackendKind::CranScript);
    assert_eq!(after_rb, (9 * 9 + 2 * 7) ^ (1 + 13));
    assert_eq!(exact_runner.calls, calls_before);
    assert_eq!(reg.leaf_samples("scorer", "score").len(), 6);

    let _ = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::NativeProcess,
            fake_elf(0x99),
            &mut exact_runner,
        )
        .expect("re-promote on native_process backend");
    let updated_code = PURE_SCORE_APP.replace("c + 13", "c + 17");
    commit_score_app(&mut reg, &mut eval, &updated_code);
    let post_rev_status = reg
        .leaf_backend_status("scorer", "score")
        .expect("status after code update");
    assert_eq!(
        post_rev_status.active_backend,
        LeafBackendKind::CranScript,
        "code revision commit must invalidate stale promoted leaf backend"
    );
    assert_eq!(post_rev_status.recorded_samples, 0);
}

#[test]
fn mismatch_fault_timeout_wx_and_oversized_elf_fail_closed_retaining_cranscript() {
    let mut reg = AppRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    commit_score_app(&mut reg, &mut eval, PURE_SCORE_APP);

    for args in [[1i64, 2, 3], [4, 5, 6], [5, 7, 8], [9, -1, 0]] {
        reg.record_leaf_sample("scorer", "score", &args, &mut eval)
            .expect("record baseline sample");
    }

    let mut mismatch_runner = MockRing3Runner::new(MockMode::MismatchOnThird);
    let mismatch = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            fake_elf(2),
            &mut mismatch_runner,
        )
        .expect_err("off-by-1 output must refuse switch");
    match mismatch {
        LeafParityMismatch::OutputMismatch {
            sample_index,
            expected,
            actual,
            ..
        } => {
            assert_eq!(sample_index, 2);
            assert_eq!(actual, expected + 1);
        }
        other => panic!("expected OutputMismatch, got {other:?}"),
    }
    assert_eq!(
        reg.leaf_backend_status("scorer", "score")
            .unwrap()
            .active_backend,
        LeafBackendKind::CranScript
    );

    let mut fault_runner = MockRing3Runner::new(MockMode::FaultOnArgFive);
    let fault = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            fake_elf(3),
            &mut fault_runner,
        )
        .expect_err("Ring-3 #UD fault must refuse switch");
    assert!(matches!(
        fault,
        LeafParityMismatch::SandboxFault {
            sample_index: 2,
            error: LeafExecError::Fault { vector: 6, .. },
            ..
        }
    ));

    let mut timeout_runner = MockRing3Runner::new(MockMode::Timeout);
    let timeout = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            fake_elf(4),
            &mut timeout_runner,
        )
        .expect_err("Ring-3 timeout must refuse switch");
    assert!(matches!(
        timeout,
        LeafParityMismatch::SandboxFault {
            sample_index: 0,
            error: LeafExecError::Timeout,
            ..
        }
    ));

    let mut wx_runner = MockRing3Runner::new(MockMode::RejectWxElf);
    let wx = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            fake_elf(5),
            &mut wx_runner,
        )
        .expect_err("W^X violation must refuse switch");
    assert!(matches!(wx, LeafParityMismatch::InvalidElf(_)));

    let oversized = reg
        .verify_and_promote_leaf(
            "scorer",
            "score",
            BuildBackend::LinuxGuest,
            vec![0u8; MAX_LEAF_ELF_BYTES + 1],
            &mut mismatch_runner,
        )
        .expect_err("oversized ELF must refuse switch");
    assert!(matches!(oversized, LeafParityMismatch::ElfTooLarge { .. }));

    let (val, backend) = reg
        .invoke_leaf("scorer", "score", &[5, 7, 8], &mut eval, &mut fault_runner)
        .expect("original CranScript must remain active and healthy");
    assert_eq!(backend, LeafBackendKind::CranScript);
    assert_eq!(val, (5 * 5 + 7 * 7) ^ (8 + 13));
}

#[test]
fn pure_leaf_boundary_blocks_ui_closures_unsafe_and_parses_signed_args() {
    assert!(validate_pure_cranscript_leaf(PURE_SCORE_APP, "score").is_ok());
    assert!(matches!(
        validate_pure_cranscript_leaf(PURE_SCORE_APP, "App"),
        Err(LeafParityMismatch::NotPureLeaf(_))
    ));
    assert!(matches!(
        validate_pure_cranscript_leaf(PURE_SCORE_APP, "impure_ui"),
        Err(LeafParityMismatch::NotPureLeaf(_))
    ));

    let mut reg = AppRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    commit_score_app(&mut reg, &mut eval, PURE_SCORE_APP);
    let impure_err = reg
        .record_leaf_sample("scorer", "impure_ui", &[1], &mut eval)
        .expect_err("UI/closure function must be rejected from pure leaf sandbox");
    assert_eq!(impure_err.phase, DiagnosticPhase::Rights);

    let wrapped = wrap_pure_rust_leaf_source(
        "pub fn compute(a: i64, b: i64, c: i64) -> i64 { a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13) }",
        3,
    )
    .expect("valid safe Rust leaf wraps cleanly");
    assert!(wrapped.contains("#![forbid(unsafe_code)]"));
    assert!(wrapped.contains("pub extern \"C\" fn _start"));
    assert!(wrapped.contains("leaf_impl::compute(a0, a1, a2)"));

    for bad in [
        "pub fn compute(a: i64) -> i64 { unsafe { a } }",
        "pub fn compute(a: i64) -> i64 { cranpose::x(a) }",
        "#[no_mangle] pub fn compute(a: i64) -> i64 { a }",
        "extern \"C\" fn compute(a: i64) -> i64 { a }",
    ] {
        assert!(
            matches!(
                wrap_pure_rust_leaf_source(bad, 1),
                Err(LeafParityMismatch::NotPureLeaf(_))
            ),
            "expected NotPureLeaf for: {bad}"
        );
    }

    let mut parsed = [0i64; MAX_LEAF_ARGS];
    let n = parse_leaf_args_json_into(r#"{"app":"scorer","args":[-7, 42, 0, 999]}"#, &mut parsed)
        .expect("parse signed i64 args");
    assert_eq!(n, 4);
    assert_eq!(parsed, [-7, 42, 0, 999]);
    assert!(parse_leaf_args_json_into(r#"{"args":[1,2,3,4,5]}"#, &mut parsed).is_err());
}
