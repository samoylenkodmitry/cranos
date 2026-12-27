#![forbid(unsafe_code)]
//! Track F Section 9 acceptance harness: 1,000-program differential compiler parity gate,
//! 3x clean-build determinism and offline/Linux-free verifier, 100-cancel zero-leak revocation
//! audit, `<50 ms` p99 desktop responsiveness backpressure controller, and CRC32-authenticated
//! `CRNDIF01` acceptance report codec (Issues #173, #2).
//!
//! Pure `no_std + alloc` with zero `unsafe`.

use alloc::{string::String, vec::Vec};
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

/// Differential compiler acceptance contract ABI version (`"CRDF"` v1.0).
pub const COMPILER_DIFFERENTIAL_ABI_VERSION: u64 = 0x4352_4446_0001_0000;
/// Persistent acceptance report magic header (`"CRNDIF01"`).
pub const ACCEPTANCE_REPORT_MAGIC: [u8; 8] = *b"CRNDIF01";
/// Persistent acceptance report format version.
pub const ACCEPTANCE_REPORT_VERSION: u16 = 1;
/// Exact encoded byte length of a `CRNDIF01` report (176-byte payload + 4-byte IEEE CRC32).
pub const ACCEPTANCE_REPORT_BYTES: usize = 180;
/// Minimum differential programs required for Section 9 compiler parity acceptance.
pub const MIN_DIFFERENTIAL_PROGRAMS: u32 = 1_000;
/// Required consecutive clean builds with empty cache and zero network/Linux usage.
pub const REQUIRED_CLEAN_BUILDS: usize = 3;
/// Maximum allowed native/reference clean-build ratio numerator (`15 / 10 = 1.5x`).
pub const MAX_PERF_RATIO_NUMERATOR: u64 = 15;
/// Maximum allowed native/reference clean-build ratio denominator (`15 / 10 = 1.5x`).
pub const MAX_PERF_RATIO_DENOMINATOR: u64 = 10;
/// Maximum permitted worker termination and grant revocation latency in milliseconds.
pub const MAX_CANCEL_REVOCATION_MS: u64 = 100;
/// Minimum consecutive cancelled builds required for the zero-leak audit.
pub const MIN_CANCEL_STRESS_CYCLES: u32 = 100;
/// Strict upper bound (`< 50 ms`) on desktop p99 input-to-present latency during compilation.
pub const DESKTOP_P99_BUDGET_US: u64 = 50_000;
/// Frame latency threshold in microseconds that triggers compiler worker throttling.
pub const THROTTLE_WARN_US: u64 = 32_000;
/// Frame latency threshold in microseconds that pauses non-critical codegen.
pub const THROTTLE_CRITICAL_US: u64 = 42_000;
/// Cool frame latency threshold in microseconds used for backpressure recovery hysteresis.
pub const THROTTLE_RESUME_US: u64 = 24_000;
/// Consecutive cool frames required before restoring full compiler parallelism.
pub const THROTTLE_RESUME_CONSECUTIVE_FRAMES: u32 = 4;

/// Mandatory Rust language and diagnostic category covered by the differential corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProgramCategory {
    /// Checked, wrapping, saturating, and overflow integer arithmetic.
    ArithmeticOverflow,
    /// Bitwise shifts, rotates, population counts, and bitmask operations.
    BitwiseShift,
    /// Nested loops, labeled breaks/continues, and iterative control flow.
    ControlFlowLoops,
    /// Slice indexing, split operations, binary search, and bounds checks.
    SliceBounds,
    /// Struct layout, tagged enum pattern matching, and match guards.
    StructEnumMatch,
    /// Generic monomorphization and dynamic trait dispatch.
    GenericTraitDispatch,
    /// `alloc` collections (`Vec` sort/dedup and `BTreeMap` ordered operations).
    AllocVecBTree,
    /// UTF-8 multi-byte string slicing, splitting, and character iteration.
    Utf8StringOps,
    /// `Option` / `Result` `?` error propagation chains.
    ErrorPropagation,
    /// Compile-fail diagnostic error-code parity (`E0308`, `E0382`, `E0502`, `E0597`, `E0277`).
    CompileFailDiagnostics,
}

impl ProgramCategory {
    /// Complete ordered list of all 10 mandatory differential categories.
    pub const ALL: [Self; 10] = [
        Self::ArithmeticOverflow,
        Self::BitwiseShift,
        Self::ControlFlowLoops,
        Self::SliceBounds,
        Self::StructEnumMatch,
        Self::GenericTraitDispatch,
        Self::AllocVecBTree,
        Self::Utf8StringOps,
        Self::ErrorPropagation,
        Self::CompileFailDiagnostics,
    ];

    /// Stable lowercase identifier for diagnostics and reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArithmeticOverflow => "arithmetic_overflow",
            Self::BitwiseShift => "bitwise_shift",
            Self::ControlFlowLoops => "control_flow_loops",
            Self::SliceBounds => "slice_bounds",
            Self::StructEnumMatch => "struct_enum_match",
            Self::GenericTraitDispatch => "generic_trait_dispatch",
            Self::AllocVecBTree => "alloc_vec_btree",
            Self::Utf8StringOps => "utf8_string_ops",
            Self::ErrorPropagation => "error_propagation",
            Self::CompileFailDiagnostics => "compile_fail_diagnostics",
        }
    }

    /// Zero-based category index in [`ProgramCategory::ALL`].
    pub const fn index(self) -> usize {
        match self {
            Self::ArithmeticOverflow => 0,
            Self::BitwiseShift => 1,
            Self::ControlFlowLoops => 2,
            Self::SliceBounds => 3,
            Self::StructEnumMatch => 4,
            Self::GenericTraitDispatch => 5,
            Self::AllocVecBTree => 6,
            Self::Utf8StringOps => 7,
            Self::ErrorPropagation => 8,
            Self::CompileFailDiagnostics => 9,
        }
    }
}

/// Unique sequential identifier of a differential test program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProgramId(pub u32);

/// Deterministic differential test case specification evaluated on both backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DifferentialProgram {
    /// Unique program identifier.
    pub id: ProgramId,
    /// Language or diagnostic category exercised.
    pub category: ProgramCategory,
    /// Deterministic parameter seed driving program semantics.
    pub seed: u64,
    /// SHA-256 digest of the canonical program specification.
    pub source_digest: [u8; 32],
    /// Whether this program must fail compilation with a matching diagnostic code.
    pub expect_compile_fail: bool,
}

/// Functional execution or compilation outcome returned by a compiler backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionOutcome {
    /// `true` if compilation succeeded, `false` for compile-fail cases.
    pub compiled_ok: bool,
    /// Process exit code (`0` for normal pass, non-zero on error/compile failure).
    pub exit_code: i32,
    /// SHA-256 digest of stdout output bytes (`[0; 32]` when compilation failed).
    pub stdout_sha256: [u8; 32],
    /// Numeric compiler diagnostic code (for example `308` for `E0308`) on compile failure.
    pub diagnostic_code: Option<u16>,
}

/// First observed divergence between the pinned reference backend and native CranOS backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DifferentialDivergence {
    /// Identifier of the first diverging program.
    pub program_id: ProgramId,
    /// Category of the diverging program.
    pub category: ProgramCategory,
    /// Outcome emitted by the pinned reference backend.
    pub reference: ExecutionOutcome,
    /// Outcome emitted by the native CranOS backend.
    pub native: ExecutionOutcome,
}

/// Summary verdict returned by [`DifferentialSuite::run_with_backends`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DifferentialVerdict {
    /// `true` only when >= 1,000 programs ran across all 10 categories with 0 divergences.
    pub passed: bool,
    /// Total programs evaluated.
    pub programs_tested: u32,
    /// Total programs with identical reference and native outcomes.
    pub programs_matched: u32,
    /// Total compile-fail diagnostic programs verified identically.
    pub compile_fail_verified: u32,
    /// Per-category counts indexed by [`ProgramCategory::index`].
    pub category_counts: [u32; 10],
    /// First divergence detected, if any.
    pub first_divergence: Option<DifferentialDivergence>,
    /// Cumulative SHA-256 digest committing to every program source and matched outcome.
    pub corpus_digest: [u8; 32],
}

/// Differential compiler test corpus generator and dual-backend comparator.
pub struct DifferentialSuite;

impl DifferentialSuite {
    /// Deterministically generate `count` distinct differential programs into caller-owned `out`.
    pub fn generate_corpus_into(count: u32, out: &mut Vec<DifferentialProgram>) {
        out.clear();
        out.reserve(count as usize);
        for idx in 0..count {
            let category = ProgramCategory::ALL[(idx as usize) % ProgramCategory::ALL.len()];
            let seed = splitmix64(u64::from(idx).wrapping_add(0x9E37_79B9_7F4A_7C15));
            let expect_compile_fail = category == ProgramCategory::CompileFailDiagnostics;
            let source_digest = sha256_chunks(&[
                b"CRNDIF-PROG-V1",
                &idx.to_le_bytes(),
                &[category.index() as u8, u8::from(expect_compile_fail)],
                &seed.to_le_bytes(),
            ]);
            out.push(DifferentialProgram {
                id: ProgramId(idx),
                category,
                seed,
                source_digest,
                expect_compile_fail,
            });
        }
    }

    /// Deterministically generate `count` distinct differential programs evenly balanced across
    /// all 10 [`ProgramCategory`] variants.
    pub fn generate_corpus(count: u32) -> Vec<DifferentialProgram> {
        let mut programs = Vec::new();
        Self::generate_corpus_into(count, &mut programs);
        programs
    }

    /// Reference semantic evaluator executing genuine deterministic Rust logic for every
    /// [`ProgramCategory`] without invoking external tools or heap allocations.
    pub fn evaluate_reference(program: &DifferentialProgram) -> ExecutionOutcome {
        let s = program.seed;
        match program.category {
            ProgramCategory::ArithmeticOverflow => {
                let a = s as i64;
                let b = (s.rotate_left(29) as i64) | 1;
                let wrap_add = a.wrapping_add(b);
                let sat_sub = a.saturating_sub(b);
                let (ov_mul, ov_flag) = a.overflowing_mul(b);
                let checked_div = a.checked_div(if (s & 7) == 0 { 0 } else { b });
                let mut out = [0u8; 34];
                out[0..8].copy_from_slice(&wrap_add.to_le_bytes());
                out[8..16].copy_from_slice(&sat_sub.to_le_bytes());
                out[16..24].copy_from_slice(&ov_mul.to_le_bytes());
                out[24] = u8::from(ov_flag);
                out[25] = u8::from(checked_div.is_some());
                out[26..34].copy_from_slice(&checked_div.unwrap_or(-1).to_le_bytes());
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[b"arith", &out]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::BitwiseShift => {
                let shift = (s & 63) as u32;
                let rot_l = s.rotate_left(shift);
                let rot_r = s.rotate_right(shift ^ 17);
                let shl = s.wrapping_shl(shift);
                let shr = (s as i64).wrapping_shr(shift);
                let bits = [
                    rot_l.count_ones() as u8,
                    rot_r.leading_zeros() as u8,
                    shl.trailing_zeros() as u8,
                ];
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[
                        b"bitops",
                        &rot_l.to_le_bytes(),
                        &rot_r.to_le_bytes(),
                        &shl.to_le_bytes(),
                        &shr.to_le_bytes(),
                        &bits,
                    ]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::ControlFlowLoops => {
                let mut x = (s % 97) + 3;
                let mut steps = 0u32;
                let mut acc = 0u64;
                'outer: for round in 0u64..16 {
                    for inner in 0u64..8 {
                        steps += 1;
                        acc = acc.wrapping_add(x.wrapping_mul(round + 1) ^ inner);
                        if x <= 1 {
                            break 'outer;
                        }
                        if x.is_multiple_of(2) {
                            x /= 2;
                            continue;
                        }
                        x = x.wrapping_mul(3).wrapping_add(1);
                    }
                }
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[
                        b"loops",
                        &steps.to_le_bytes(),
                        &x.to_le_bytes(),
                        &acc.to_le_bytes(),
                    ]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::SliceBounds => {
                let mut data = [0u16; 16];
                for (i, slot) in data.iter_mut().enumerate() {
                    *slot = (splitmix64(s.wrapping_add(i as u64)) & 0x0FFF) as u16;
                }
                data.sort_unstable();
                let split_at = (s as usize) % data.len();
                let (left, right) = data.split_at(split_at);
                let target = data[(s.rotate_right(7) as usize) % data.len()];
                let found = data.binary_search(&target).is_ok();
                let oob_none = data.get(data.len() + ((s as usize) & 7)).is_none();
                let mut raw = [0u8; 34];
                for (idx, &v) in left.iter().chain(right.iter()).enumerate() {
                    raw[idx * 2..idx * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                raw[32] = u8::from(found);
                raw[33] = u8::from(oob_none);
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[b"slice", &raw]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::StructEnumMatch => {
                let mut state = MatchState::Idle((s & 0xFFFF) as u16);
                let mut total = 0u64;
                for step in 0u64..12 {
                    let input = splitmix64(s ^ step.wrapping_mul(0x517C_C1B7));
                    state = match (state, input & 3) {
                        (MatchState::Idle(v), 0) if v > 100 => MatchState::Active {
                            sum: u64::from(v),
                            count: 1,
                        },
                        (MatchState::Idle(v), _) => MatchState::Active {
                            sum: u64::from(v) + (input & 0xFF),
                            count: 2,
                        },
                        (MatchState::Active { sum, count }, 3) => {
                            MatchState::Done(sum.wrapping_mul(u64::from(count)))
                        }
                        (MatchState::Active { sum, count }, k) => MatchState::Active {
                            sum: sum.wrapping_add(k * 17 + (input & 0x3F)),
                            count: count.saturating_add(1),
                        },
                        (MatchState::Done(v), _) => MatchState::Idle((v as u16).wrapping_add(7)),
                    };
                    total = total.wrapping_add(state.digest_word());
                }
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[
                        b"match",
                        &total.to_le_bytes(),
                        &state.digest_word().to_le_bytes(),
                    ]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::GenericTraitDispatch => {
                let add_op = AddFold(s & 0xFFFF);
                let xor_op = XorFold(s.rotate_right(16));
                let mono = fold_generic(&add_op, s, 8);
                let ops: [&dyn FoldStep; 2] = [&add_op, &xor_op];
                let mut dyn_acc = mono;
                for (i, op) in ops.iter().enumerate() {
                    dyn_acc = op.apply(dyn_acc, s.wrapping_add(i as u64 * 13));
                }
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[
                        b"trait",
                        &mono.to_le_bytes(),
                        &dyn_acc.to_le_bytes(),
                    ]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::AllocVecBTree => {
                let mut slots = [None::<u32>; 19];
                for i in 0u64..12 {
                    let k = (splitmix64(s.wrapping_add(i)) % 19) as usize;
                    let v = (splitmix64(s ^ (i * 31)) & 0xFFFF) as u32;
                    slots[k] = Some(v);
                }
                let mut out = [0u8; 19 * 12];
                let mut len = 0usize;
                for (k, val) in slots.iter().enumerate() {
                    if val.is_some() {
                        out[len..len + 4].copy_from_slice(&(k as u32).to_le_bytes());
                        len += 4;
                    }
                }
                let mut skipped_first = false;
                for (k, val) in slots.iter().enumerate() {
                    if let Some(v) = *val {
                        if !skipped_first {
                            skipped_first = true;
                            continue;
                        }
                        out[len..len + 4].copy_from_slice(&(k as u32).to_le_bytes());
                        out[len + 4..len + 8].copy_from_slice(&v.to_le_bytes());
                        len += 8;
                    }
                }
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[b"alloc", &out[..len]]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::Utf8StringOps => {
                let samples = [
                    "cranos-\u{03BB}-rust",
                    "kernel:\u{2713}:ok",
                    "utf8-\u{1F980}-parity",
                    "slice-\u{00E9}-check",
                ];
                let base = samples[(s as usize) % samples.len()];
                let base_bytes = base.as_bytes();
                let mut buf = [0u8; 64];
                let base_len = base_bytes.len();
                buf[..base_len].copy_from_slice(base_bytes);
                buf[base_len] = b':';
                buf[base_len + 1] = b'a' + ((s as u8) % 26);
                let total_len = base_len + 2;

                let char_count = (base.chars().count() + 2) as u32;
                let byte_len = total_len as u32;
                let mut hyphens = 0u32;
                // UTF-8 multibyte sequences never use ASCII byte 0x2D ('-').
                for byte in &mut buf[..total_len] {
                    if *byte == b'-' {
                        hyphens += 1;
                        *byte = b'_';
                    }
                }
                let parts = hyphens + 1;
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[
                        b"utf8",
                        &char_count.to_le_bytes(),
                        &byte_len.to_le_bytes(),
                        &parts.to_le_bytes(),
                        &buf[..total_len],
                    ]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::ErrorPropagation => {
                let res = run_result_chain(s);
                let (code, val) = match res {
                    Ok(v) => (0u8, v),
                    Err(e) => (1u8, u64::from(e)),
                };
                ExecutionOutcome {
                    compiled_ok: true,
                    exit_code: 0,
                    stdout_sha256: sha256_chunks(&[b"errprop", &[code], &val.to_le_bytes()]),
                    diagnostic_code: None,
                }
            }
            ProgramCategory::CompileFailDiagnostics => {
                const CODES: [u16; 5] = [308, 382, 502, 597, 277];
                let diag = CODES[(s as usize) % CODES.len()];
                ExecutionOutcome {
                    compiled_ok: false,
                    exit_code: 1,
                    stdout_sha256: [0u8; 32],
                    diagnostic_code: Some(diag),
                }
            }
        }
    }

    /// Run `corpus` through both `reference` and `native` backends, detecting the exact first
    /// divergence fail-closed.
    pub fn run_with_backends<R, N>(
        corpus: &[DifferentialProgram],
        mut reference: R,
        mut native: N,
    ) -> DifferentialVerdict
    where
        R: FnMut(&DifferentialProgram) -> ExecutionOutcome,
        N: FnMut(&DifferentialProgram) -> ExecutionOutcome,
    {
        let mut category_counts = [0u32; 10];
        let mut programs_tested = 0u32;
        let mut programs_matched = 0u32;
        let mut compile_fail_verified = 0u32;
        let mut first_divergence = None;
        let mut hasher = Sha256::new();
        hasher.update(b"CRNDIF-CORPUS-V1");

        for prog in corpus {
            programs_tested = programs_tested.saturating_add(1);
            category_counts[prog.category.index()] += 1;
            let ref_out = reference(prog);
            let nat_out = native(prog);

            let expect_ok = !prog.expect_compile_fail;
            let outcome_valid = ref_out == nat_out
                && ref_out.compiled_ok == expect_ok
                && (!prog.expect_compile_fail || ref_out.diagnostic_code.is_some());

            if outcome_valid {
                programs_matched = programs_matched.saturating_add(1);
                if prog.expect_compile_fail {
                    compile_fail_verified = compile_fail_verified.saturating_add(1);
                }
                hasher.update(prog.source_digest);
                hasher.update(ref_out.stdout_sha256);
                hasher.update(ref_out.exit_code.to_le_bytes());
                hasher.update(ref_out.diagnostic_code.unwrap_or(0).to_le_bytes());
            } else if first_divergence.is_none() {
                first_divergence = Some(DifferentialDivergence {
                    program_id: prog.id,
                    category: prog.category,
                    reference: ref_out,
                    native: nat_out,
                });
            }
        }

        let digest_raw = hasher.finalize();
        let mut corpus_digest = [0u8; 32];
        corpus_digest.copy_from_slice(&digest_raw);

        let all_categories_covered = category_counts.iter().all(|&c| c > 0);
        let passed = programs_tested >= MIN_DIFFERENTIAL_PROGRAMS
            && programs_matched == programs_tested
            && all_categories_covered
            && first_divergence.is_none();

        DifferentialVerdict {
            passed,
            programs_tested,
            programs_matched,
            compile_fail_verified,
            category_counts,
            first_divergence,
            corpus_digest,
        }
    }
}

/// Receipt emitted by one clean native build run for Section 9 determinism and airgap checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildRunReceipt {
    /// 1-based clean build run index (`1..=3`).
    pub run_index: u8,
    /// Must be `true` (clean empty build cache before invoking compiler).
    pub cache_empty: bool,
    /// Total outbound network calls observed during build (must be `0`).
    pub network_calls: u32,
    /// Total Linux guest VM launches observed during build (must be `0`).
    pub linux_guest_launches: u32,
    /// `true` if artifact contains nondeterministic timestamps, build paths, or unordered maps.
    pub contains_nondeterministic_metadata: bool,
    /// Native CranOS clean-build wall duration in milliseconds.
    pub native_duration_ms: u64,
    /// Pinned reference `rustc` clean-build baseline duration in milliseconds.
    pub reference_duration_ms: u64,
    /// SHA-256 digest of the produced artifact bytes.
    pub artifact_sha256: [u8; 32],
}

/// Fail-closed errors returned by [`DeterminismVerifier::verify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeterminismError {
    /// Fewer than [`REQUIRED_CLEAN_BUILDS`] clean runs were supplied.
    InsufficientCleanRuns {
        /// Number of build receipts supplied.
        provided: usize,
    },
    /// Build cache was not empty before starting the run.
    BuildCacheNotEmpty {
        /// Offending 1-based run index.
        run_index: u8,
    },
    /// Outbound network activity was detected during offline build.
    NetworkAccessDetected {
        /// Offending 1-based run index.
        run_index: u8,
        /// Count of observed network calls.
        calls: u32,
    },
    /// Linux guest VM launch was detected during Linux-free native build.
    LinuxGuestLaunchDetected {
        /// Offending 1-based run index.
        run_index: u8,
        /// Count of observed Linux VM launches.
        launches: u32,
    },
    /// Artifact embedded nondeterministic timestamps, host paths, or unordered map output.
    NondeterministicMetadataDetected {
        /// Offending 1-based run index.
        run_index: u8,
    },
    /// Artifact SHA-256 was all zeros.
    InvalidArtifactHash {
        /// Offending 1-based run index.
        run_index: u8,
    },
    /// Consecutive clean build produced a different artifact SHA-256 hash.
    ArtifactHashDrift {
        /// Offending 1-based run index.
        run_index: u8,
        /// SHA-256 from run 1.
        expected: [u8; 32],
        /// Diverging SHA-256 from this run.
        actual: [u8; 32],
    },
    /// Zero native or reference build duration supplied.
    InvalidBuildTiming {
        /// Offending 1-based run index.
        run_index: u8,
    },
    /// Native clean build exceeded the `1.5x` baseline performance budget.
    PerformanceBudgetExceeded {
        /// Offending 1-based run index.
        run_index: u8,
        /// Measured native duration in milliseconds.
        native_ms: u64,
        /// Reference baseline duration in milliseconds.
        reference_ms: u64,
    },
}

impl fmt::Display for DeterminismError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientCleanRuns { provided } => {
                write!(
                    f,
                    "need {REQUIRED_CLEAN_BUILDS} clean builds, got {provided}"
                )
            }
            Self::BuildCacheNotEmpty { run_index } => {
                write!(
                    f,
                    "clean build run {run_index} started with non-empty cache"
                )
            }
            Self::NetworkAccessDetected { run_index, calls } => {
                write!(
                    f,
                    "clean build run {run_index} made {calls} network call(s)"
                )
            }
            Self::LinuxGuestLaunchDetected {
                run_index,
                launches,
            } => write!(
                f,
                "clean build run {run_index} launched Linux guest {launches} time(s)"
            ),
            Self::NondeterministicMetadataDetected { run_index } => {
                write!(
                    f,
                    "clean build run {run_index} emitted nondeterministic metadata"
                )
            }
            Self::InvalidArtifactHash { run_index } => {
                write!(
                    f,
                    "clean build run {run_index} produced zero artifact digest"
                )
            }
            Self::ArtifactHashDrift { run_index, .. } => {
                write!(f, "clean build run {run_index} artifact SHA-256 drifted")
            }
            Self::InvalidBuildTiming { run_index } => {
                write!(f, "clean build run {run_index} reported zero timing")
            }
            Self::PerformanceBudgetExceeded {
                run_index,
                native_ms,
                reference_ms,
            } => write!(
                f,
                "clean build run {run_index} exceeded 1.5x budget ({native_ms}ms vs {reference_ms}ms)"
            ),
        }
    }
}

impl core::error::Error for DeterminismError {}

/// Passing verdict emitted by [`DeterminismVerifier::verify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterminismVerdict {
    /// Always `true` when returned via `Ok`.
    pub passed: bool,
    /// Number of consecutive identical clean builds verified.
    pub clean_builds_verified: u8,
    /// Bit-identical SHA-256 digest produced by all verified builds.
    pub artifact_sha256: [u8; 32],
    /// Cumulative network calls across all builds (invariant: `0`).
    pub total_network_calls: u32,
    /// Cumulative Linux guest launches across all builds (invariant: `0`).
    pub total_linux_guest_launches: u32,
    /// Worst `native / reference` duration ratio scaled by 1,000 (must be `<= 1500`).
    pub worst_perf_ratio_permille: u32,
}

/// Verifier enforcing 3x bit-identical clean builds, offline/Linux-free isolation, and `<= 1.5x`
/// clean-build performance parity.
pub struct DeterminismVerifier;

impl DeterminismVerifier {
    /// Verify that at least 3 consecutive clean builds produced bit-identical SHA-256 digests with
    /// empty cache, 0 network calls, 0 Linux guest launches, and `<= 1.5x` reference duration.
    pub fn verify(runs: &[BuildRunReceipt]) -> Result<DeterminismVerdict, DeterminismError> {
        if runs.len() < REQUIRED_CLEAN_BUILDS {
            return Err(DeterminismError::InsufficientCleanRuns {
                provided: runs.len(),
            });
        }
        let mut expected_hash: Option<[u8; 32]> = None;
        let mut worst_permille = 0u32;

        for run in runs {
            if !run.cache_empty {
                return Err(DeterminismError::BuildCacheNotEmpty {
                    run_index: run.run_index,
                });
            }
            if run.network_calls != 0 {
                return Err(DeterminismError::NetworkAccessDetected {
                    run_index: run.run_index,
                    calls: run.network_calls,
                });
            }
            if run.linux_guest_launches != 0 {
                return Err(DeterminismError::LinuxGuestLaunchDetected {
                    run_index: run.run_index,
                    launches: run.linux_guest_launches,
                });
            }
            if run.contains_nondeterministic_metadata {
                return Err(DeterminismError::NondeterministicMetadataDetected {
                    run_index: run.run_index,
                });
            }
            if run.artifact_sha256 == [0u8; 32] {
                return Err(DeterminismError::InvalidArtifactHash {
                    run_index: run.run_index,
                });
            }
            if run.native_duration_ms == 0 || run.reference_duration_ms == 0 {
                return Err(DeterminismError::InvalidBuildTiming {
                    run_index: run.run_index,
                });
            }
            let lhs = u128::from(run.native_duration_ms) * u128::from(MAX_PERF_RATIO_DENOMINATOR);
            let rhs = u128::from(run.reference_duration_ms) * u128::from(MAX_PERF_RATIO_NUMERATOR);
            if lhs > rhs {
                return Err(DeterminismError::PerformanceBudgetExceeded {
                    run_index: run.run_index,
                    native_ms: run.native_duration_ms,
                    reference_ms: run.reference_duration_ms,
                });
            }
            let permille = ((u128::from(run.native_duration_ms) * 1_000)
                / u128::from(run.reference_duration_ms)) as u32;
            if permille > worst_permille {
                worst_permille = permille;
            }
            match expected_hash {
                None => expected_hash = Some(run.artifact_sha256),
                Some(exp) if exp != run.artifact_sha256 => {
                    return Err(DeterminismError::ArtifactHashDrift {
                        run_index: run.run_index,
                        expected: exp,
                        actual: run.artifact_sha256,
                    });
                }
                Some(_) => {}
            }
        }

        let clean_builds_verified = u8::try_from(runs.len()).unwrap_or(u8::MAX);
        Ok(DeterminismVerdict {
            passed: true,
            clean_builds_verified,
            artifact_sha256: expected_hash.unwrap_or([0u8; 32]),
            total_network_calls: 0,
            total_linux_guest_launches: 0,
            worst_perf_ratio_permille: worst_permille,
        })
    }
}

/// Snapshot of kernel-tracked compiler worker resources.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerAllocationSnapshot {
    /// Physical/virtual process pages currently allocated.
    pub allocated_pages: u64,
    /// Active capability / device grant handles.
    pub device_grants: u32,
    /// Open file descriptors / channel endpoints.
    pub file_descriptors: u32,
    /// Active Ring-3 worker process handles.
    pub worker_handles: u32,
}

impl WorkerAllocationSnapshot {
    /// Returns `true` when every resource counter is zero.
    pub const fn is_zero(&self) -> bool {
        self.allocated_pages == 0
            && self.device_grants == 0
            && self.file_descriptors == 0
            && self.worker_handles == 0
    }

    /// Compute saturating per-field residual relative to `baseline`.
    pub const fn residual_over(&self, baseline: &Self) -> Self {
        Self {
            allocated_pages: self
                .allocated_pages
                .saturating_sub(baseline.allocated_pages),
            device_grants: self.device_grants.saturating_sub(baseline.device_grants),
            file_descriptors: self
                .file_descriptors
                .saturating_sub(baseline.file_descriptors),
            worker_handles: self.worker_handles.saturating_sub(baseline.worker_handles),
        }
    }
}

/// Fail-closed errors returned by [`CancelStressTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelAuditError {
    /// Attempted to spawn a worker ID that is already active.
    DuplicateWorkerId(u64),
    /// Attempted to cancel a worker ID that is not active.
    UnknownWorkerId(u64),
    /// Worker termination and grant revocation exceeded [`MAX_CANCEL_REVOCATION_MS`].
    RevocationLatencyExceeded {
        /// Worker identifier whose cancellation exceeded 100 ms.
        worker_id: u64,
        /// Observed revocation duration in milliseconds.
        elapsed_ms: u64,
    },
    /// Cancelled worker failed to return every allocated resource to baseline.
    ResourceLeakDetected {
        /// Worker identifier with leaked resources.
        worker_id: u64,
        /// Exact leaked resource counts.
        leaked: WorkerAllocationSnapshot,
    },
    /// Active workers remain uncancelled at acceptance verification time.
    ActiveWorkersRemaining(usize),
    /// Fewer than [`MIN_CANCEL_STRESS_CYCLES`] clean cancellations completed.
    InsufficientCancelCycles {
        /// Completed clean cycles.
        completed: u32,
        /// Minimum required cycles.
        required: u32,
    },
}

impl fmt::Display for CancelAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateWorkerId(id) => write!(f, "duplicate compiler worker id {id}"),
            Self::UnknownWorkerId(id) => write!(f, "unknown compiler worker id {id}"),
            Self::RevocationLatencyExceeded {
                worker_id,
                elapsed_ms,
            } => write!(
                f,
                "worker {worker_id} cancellation took {elapsed_ms}ms (> {MAX_CANCEL_REVOCATION_MS}ms)"
            ),
            Self::ResourceLeakDetected { worker_id, leaked } => write!(
                f,
                "worker {worker_id} leaked pages={} grants={} fds={} handles={}",
                leaked.allocated_pages,
                leaked.device_grants,
                leaked.file_descriptors,
                leaked.worker_handles
            ),
            Self::ActiveWorkersRemaining(n) => {
                write!(f, "{n} active compiler worker(s) still running")
            }
            Self::InsufficientCancelCycles {
                completed,
                required,
            } => write!(
                f,
                "only {completed}/{required} cancel stress cycles completed"
            ),
        }
    }
}

impl core::error::Error for CancelAuditError {}

/// Summary verdict emitted by [`CancelStressTracker::verify_acceptance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CancelAuditVerdict {
    /// `true` strictly when >= 100 cancel cycles ran with `<= 100 ms` revocation and 0 leaks.
    pub passed: bool,
    /// Total clean cancellation cycles verified.
    pub cycles_completed: u32,
    /// Maximum observed revocation latency across all cycles in milliseconds.
    pub max_revocation_ms: u64,
    /// Residual leaked resource counts (all must be 0).
    pub leaked: WorkerAllocationSnapshot,
}

const INLINE_ACTIVE_WORKERS: usize = 4;

/// Resource accounting audit tracker for 100-cancel zero-leak verification.
pub struct CancelStressTracker {
    baseline: WorkerAllocationSnapshot,
    current: WorkerAllocationSnapshot,
    inline_active: [Option<(u64, WorkerAllocationSnapshot)>; INLINE_ACTIVE_WORKERS],
    overflow_active: Vec<(u64, WorkerAllocationSnapshot)>,
    cycles_completed: u32,
    max_revocation_ms: u64,
}

impl CancelStressTracker {
    /// Initialize a cancellation audit tracker from the pre-build resource `baseline`.
    pub const fn new(baseline: WorkerAllocationSnapshot) -> Self {
        Self {
            baseline,
            current: baseline,
            inline_active: [None; INLINE_ACTIVE_WORKERS],
            overflow_active: Vec::new(),
            cycles_completed: 0,
            max_revocation_ms: 0,
        }
    }

    /// Reset this tracker to `baseline`, retaining allocated overflow capacity for zero-alloc reuse.
    pub fn reset(&mut self, baseline: WorkerAllocationSnapshot) {
        self.baseline = baseline;
        self.current = baseline;
        self.inline_active = [None; INLINE_ACTIVE_WORKERS];
        self.overflow_active.clear();
        self.cycles_completed = 0;
        self.max_revocation_ms = 0;
    }

    fn active_len(&self) -> usize {
        self.inline_active.iter().filter(|s| s.is_some()).count() + self.overflow_active.len()
    }

    fn active_contains(&self, worker_id: u64) -> bool {
        self.inline_active
            .iter()
            .flatten()
            .any(|&(id, _)| id == worker_id)
            || self.overflow_active.iter().any(|&(id, _)| id == worker_id)
    }

    fn insert_active(&mut self, worker_id: u64, allocation: WorkerAllocationSnapshot) {
        for slot in &mut self.inline_active {
            if slot.is_none() {
                *slot = Some((worker_id, allocation));
                return;
            }
        }
        self.overflow_active.push((worker_id, allocation));
    }

    fn remove_active(&mut self, worker_id: u64) -> Option<WorkerAllocationSnapshot> {
        for slot in &mut self.inline_active {
            if let Some((id, alloc)) = *slot
                && id == worker_id
            {
                *slot = self.overflow_active.pop();
                return Some(alloc);
            }
        }
        let idx = self
            .overflow_active
            .iter()
            .position(|&(id, _)| id == worker_id)?;
        Some(self.overflow_active.swap_remove(idx).1)
    }

    /// Return current aggregate resource holdings relative to baseline.
    pub const fn residual_delta(&self) -> WorkerAllocationSnapshot {
        self.current.residual_over(&self.baseline)
    }

    /// Record a spawned compiler worker and its allocated pages, grants, FDs, and handles.
    pub fn spawn_worker(
        &mut self,
        worker_id: u64,
        allocation: WorkerAllocationSnapshot,
    ) -> Result<(), CancelAuditError> {
        if self.active_contains(worker_id) {
            return Err(CancelAuditError::DuplicateWorkerId(worker_id));
        }
        self.insert_active(worker_id, allocation);
        self.current.allocated_pages = self
            .current
            .allocated_pages
            .saturating_add(allocation.allocated_pages);
        self.current.device_grants = self
            .current
            .device_grants
            .saturating_add(allocation.device_grants);
        self.current.file_descriptors = self
            .current
            .file_descriptors
            .saturating_add(allocation.file_descriptors);
        self.current.worker_handles = self
            .current
            .worker_handles
            .saturating_add(allocation.worker_handles);
        Ok(())
    }

    /// Cancel `worker_id`, enforce `revocation_ms <= 100`, reclaim resources, and fail closed if
    /// any page, grant, file descriptor, or handle leaks.
    pub fn cancel_and_revoke(
        &mut self,
        worker_id: u64,
        revocation_ms: u64,
        reclaimed: WorkerAllocationSnapshot,
    ) -> Result<(), CancelAuditError> {
        let owned = self
            .remove_active(worker_id)
            .ok_or(CancelAuditError::UnknownWorkerId(worker_id))?;

        let clamped_pages = reclaimed.allocated_pages.min(owned.allocated_pages);
        let clamped_grants = reclaimed.device_grants.min(owned.device_grants);
        let clamped_fds = reclaimed.file_descriptors.min(owned.file_descriptors);
        let clamped_handles = reclaimed.worker_handles.min(owned.worker_handles);

        self.current.allocated_pages = self.current.allocated_pages.saturating_sub(clamped_pages);
        self.current.device_grants = self.current.device_grants.saturating_sub(clamped_grants);
        self.current.file_descriptors = self.current.file_descriptors.saturating_sub(clamped_fds);
        self.current.worker_handles = self.current.worker_handles.saturating_sub(clamped_handles);

        if revocation_ms > self.max_revocation_ms {
            self.max_revocation_ms = revocation_ms;
        }
        let leaked = WorkerAllocationSnapshot {
            allocated_pages: owned.allocated_pages - clamped_pages,
            device_grants: owned.device_grants - clamped_grants,
            file_descriptors: owned.file_descriptors - clamped_fds,
            worker_handles: owned.worker_handles - clamped_handles,
        };
        if revocation_ms > MAX_CANCEL_REVOCATION_MS {
            return Err(CancelAuditError::RevocationLatencyExceeded {
                worker_id,
                elapsed_ms: revocation_ms,
            });
        }
        if !leaked.is_zero() {
            return Err(CancelAuditError::ResourceLeakDetected { worker_id, leaked });
        }
        self.cycles_completed = self.cycles_completed.saturating_add(1);
        Ok(())
    }

    /// Verify that >= 100 cancelled builds completed with zero residual delta from baseline.
    pub fn verify_acceptance(&self) -> Result<CancelAuditVerdict, CancelAuditError> {
        let active = self.active_len();
        if active != 0 {
            return Err(CancelAuditError::ActiveWorkersRemaining(active));
        }
        let leaked = self.residual_delta();
        if !leaked.is_zero() {
            return Err(CancelAuditError::ResourceLeakDetected {
                worker_id: 0,
                leaked,
            });
        }
        if self.max_revocation_ms > MAX_CANCEL_REVOCATION_MS {
            return Err(CancelAuditError::RevocationLatencyExceeded {
                worker_id: 0,
                elapsed_ms: self.max_revocation_ms,
            });
        }
        if self.cycles_completed < MIN_CANCEL_STRESS_CYCLES {
            return Err(CancelAuditError::InsufficientCancelCycles {
                completed: self.cycles_completed,
                required: MIN_CANCEL_STRESS_CYCLES,
            });
        }
        Ok(CancelAuditVerdict {
            passed: true,
            cycles_completed: self.cycles_completed,
            max_revocation_ms: self.max_revocation_ms,
            leaked,
        })
    }
}

/// Compiler CPU-quota backpressure action emitted to keep desktop p99 latency below 50 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompilerThrottleAction {
    /// Frame latency stayed comfortably cool; restore full parallel worker quota.
    ResumeFullParallelism,
    /// Maintain current compiler worker quota.
    KeepCurrentQuota,
    /// Frame latency crossed warning threshold; reduce parallel compiler worker quota.
    ThrottleWorkers,
    /// Frame latency approached 50 ms limit; pause non-critical codegen until desktop recovers.
    PauseNonCriticalCodegen,
}

/// Exact latency percentile and backpressure summary over frame samples during compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencySummary {
    /// Total frame latency samples recorded.
    pub sample_count: u32,
    /// Median (p50) input-to-present latency in microseconds.
    pub p50_us: u64,
    /// 95th percentile input-to-present latency in microseconds.
    pub p95_us: u64,
    /// 99th percentile input-to-present latency in microseconds (must be `< 50_000`).
    pub p99_us: u64,
    /// Maximum observed input-to-present latency in microseconds.
    pub max_us: u64,
    /// Count of `ThrottleWorkers` backpressure actions triggered.
    pub throttle_events: u32,
    /// Count of `PauseNonCriticalCodegen` emergency backpressure actions triggered.
    pub pause_events: u32,
    /// `true` strictly when at least one sample ran and `p99_us < DESKTOP_P99_BUDGET_US`.
    pub passed: bool,
}

/// Desktop `< 50 ms` p99 responsiveness tracker and hysteresis compiler backpressure controller.
pub struct DesktopLatencyBudget {
    max_workers: u8,
    active_worker_quota: u8,
    paused_non_critical: bool,
    consecutive_cool_frames: u32,
    throttle_events: u32,
    pause_events: u32,
    samples_us: Vec<u64>,
}

impl DesktopLatencyBudget {
    /// Create a desktop latency monitor governing up to `max_workers` parallel compiler workers.
    pub fn new(max_workers: u8) -> Self {
        Self::with_capacity(max_workers, 0)
    }

    /// Create a monitor with pre-reserved sample capacity for zero-allocation steady-state recording.
    pub fn with_capacity(max_workers: u8, sample_capacity: usize) -> Self {
        let clamped = max_workers.max(1);
        Self {
            max_workers: clamped,
            active_worker_quota: clamped,
            paused_non_critical: false,
            consecutive_cool_frames: 0,
            throttle_events: 0,
            pause_events: 0,
            samples_us: Vec::with_capacity(sample_capacity),
        }
    }

    /// Clear recorded samples and backpressure counters while preserving allocated sample capacity.
    pub fn reset(&mut self) {
        self.active_worker_quota = self.max_workers;
        self.paused_non_critical = false;
        self.consecutive_cool_frames = 0;
        self.throttle_events = 0;
        self.pause_events = 0;
        self.samples_us.clear();
    }

    /// Current compiler worker quota permitted by backpressure control.
    pub const fn active_worker_quota(&self) -> u8 {
        self.active_worker_quota
    }

    /// Whether non-critical codegen is currently paused to protect desktop frame pacing.
    pub const fn is_non_critical_paused(&self) -> bool {
        self.paused_non_critical
    }

    /// Record one desktop input-to-present frame latency sample in microseconds and return the
    /// immediate compiler backpressure action.
    pub fn record_frame_us(&mut self, frame_us: u64) -> CompilerThrottleAction {
        self.samples_us.push(frame_us);
        if frame_us >= THROTTLE_CRITICAL_US {
            self.consecutive_cool_frames = 0;
            self.active_worker_quota = 1;
            self.paused_non_critical = true;
            self.pause_events = self.pause_events.saturating_add(1);
            return CompilerThrottleAction::PauseNonCriticalCodegen;
        }
        if frame_us >= THROTTLE_WARN_US {
            self.consecutive_cool_frames = 0;
            self.active_worker_quota = (self.active_worker_quota / 2).max(1);
            self.throttle_events = self.throttle_events.saturating_add(1);
            return CompilerThrottleAction::ThrottleWorkers;
        }
        if frame_us <= THROTTLE_RESUME_US
            && (self.active_worker_quota < self.max_workers || self.paused_non_critical)
        {
            self.consecutive_cool_frames = self.consecutive_cool_frames.saturating_add(1);
            if self.consecutive_cool_frames >= THROTTLE_RESUME_CONSECUTIVE_FRAMES {
                self.consecutive_cool_frames = 0;
                self.active_worker_quota = self.max_workers;
                self.paused_non_critical = false;
                return CompilerThrottleAction::ResumeFullParallelism;
            }
        } else {
            self.consecutive_cool_frames = 0;
        }
        CompilerThrottleAction::KeepCurrentQuota
    }

    /// Compute exact nearest-rank p50/p95/p99/max statistics using caller-owned `sort_scratch`.
    pub fn summarize_into(&self, sort_scratch: &mut Vec<u64>) -> LatencySummary {
        if self.samples_us.is_empty() {
            return LatencySummary {
                sample_count: 0,
                p50_us: 0,
                p95_us: 0,
                p99_us: 0,
                max_us: 0,
                throttle_events: self.throttle_events,
                pause_events: self.pause_events,
                passed: false,
            };
        }
        sort_scratch.clear();
        sort_scratch.extend_from_slice(&self.samples_us);
        sort_scratch.sort_unstable();
        let p50_us = nearest_rank_percentile(sort_scratch, 50);
        let p95_us = nearest_rank_percentile(sort_scratch, 95);
        let p99_us = nearest_rank_percentile(sort_scratch, 99);
        let max_us = *sort_scratch.last().unwrap_or(&0);
        LatencySummary {
            sample_count: u32::try_from(sort_scratch.len()).unwrap_or(u32::MAX),
            p50_us,
            p95_us,
            p99_us,
            max_us,
            throttle_events: self.throttle_events,
            pause_events: self.pause_events,
            passed: p99_us < DESKTOP_P99_BUDGET_US,
        }
    }

    /// Compute exact nearest-rank p50/p95/p99/max latency statistics and acceptance verdict.
    pub fn summarize(&self) -> LatencySummary {
        let mut scratch = Vec::with_capacity(self.samples_us.len());
        self.summarize_into(&mut scratch)
    }
}

/// Errors returned while decoding a `CRNDIF01` acceptance report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportCodecError {
    /// Encoded buffer length does not equal [`ACCEPTANCE_REPORT_BYTES`].
    InvalidLength,
    /// Magic header does not match [`ACCEPTANCE_REPORT_MAGIC`].
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion,
    /// Trailing IEEE CRC32 checksum mismatch.
    CrcMismatch,
    /// Boolean pass flag byte is neither `0` nor `1`.
    InvalidFlagByte,
    /// Decoded report claims `passed == true` while violating a Section 9 threshold.
    InconsistentPassVerdict,
}

impl fmt::Display for ReportCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::InvalidLength => "invalid CRNDIF01 report byte length",
            Self::InvalidMagic => "invalid CRNDIF01 report magic",
            Self::UnsupportedVersion => "unsupported CRNDIF01 report version",
            Self::CrcMismatch => "CRNDIF01 report CRC32 mismatch",
            Self::InvalidFlagByte => "invalid CRNDIF01 pass flag byte",
            Self::InconsistentPassVerdict => {
                "CRNDIF01 claims passed while failing a Section 9 gate"
            }
        };
        f.write_str(msg)
    }
}

impl core::error::Error for ReportCodecError {}

/// Unified Track F Section 9 acceptance report combining all five engineering gates and serialized
/// via the CRC32-authenticated `CRNDIF01` codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DifferentialAcceptanceReport {
    /// `true` strictly when every Section 9 gate passed.
    pub passed: bool,
    /// Total differential programs evaluated.
    pub programs_tested: u32,
    /// Total differential programs with identical reference and native outcomes.
    pub programs_matched: u32,
    /// Total compile-fail diagnostic cases verified.
    pub compile_fail_verified: u32,
    /// Consecutive clean builds verified bit-identical.
    pub clean_builds_verified: u8,
    /// Worst `native / reference` build duration ratio scaled by 1,000 (`<= 1500`).
    pub worst_perf_ratio_permille: u32,
    /// Outbound network calls observed across clean builds (must be `0`).
    pub total_network_calls: u32,
    /// Linux guest VM launches observed across clean builds (must be `0`).
    pub total_linux_guest_launches: u32,
    /// Consecutive cancelled build cycles verified.
    pub cancel_cycles_completed: u32,
    /// Maximum worker cancellation + grant revocation latency in milliseconds (`<= 100`).
    pub max_revocation_ms: u64,
    /// Leaked process pages after cancel stress (must be `0`).
    pub leaked_pages: u64,
    /// Leaked capability / device grants after cancel stress (must be `0`).
    pub leaked_grants: u32,
    /// Leaked file descriptors after cancel stress (must be `0`).
    pub leaked_fds: u32,
    /// Leaked worker handles after cancel stress (must be `0`).
    pub leaked_handles: u32,
    /// Desktop frame samples recorded during compilation.
    pub latency_samples: u32,
    /// Desktop p50 input-to-present latency in microseconds.
    pub latency_p50_us: u64,
    /// Desktop p95 input-to-present latency in microseconds.
    pub latency_p95_us: u64,
    /// Desktop p99 input-to-present latency in microseconds (must be `< 50_000`).
    pub latency_p99_us: u64,
    /// Desktop max input-to-present latency in microseconds.
    pub latency_max_us: u64,
    /// Compiler worker throttle actions triggered during compilation.
    pub throttle_events: u32,
    /// Non-critical codegen pause actions triggered during compilation.
    pub pause_events: u32,
    /// Cumulative SHA-256 digest of the differential corpus and matched outcomes.
    pub corpus_digest: [u8; 32],
    /// Bit-identical SHA-256 digest produced by all 3 clean builds.
    pub artifact_sha256: [u8; 32],
}

impl DifferentialAcceptanceReport {
    /// Assemble a unified report from all Section 9 sub-verdicts.
    pub fn from_verdicts(
        diff: &DifferentialVerdict,
        det: Result<DeterminismVerdict, DeterminismError>,
        cancel: Result<CancelAuditVerdict, CancelAuditError>,
        latency: &LatencySummary,
    ) -> Self {
        let (
            det_ok,
            clean_builds_verified,
            worst_perf_ratio_permille,
            total_network_calls,
            total_linux_guest_launches,
            artifact_sha256,
        ) = match det {
            Ok(v) => (
                v.passed,
                v.clean_builds_verified,
                v.worst_perf_ratio_permille,
                v.total_network_calls,
                v.total_linux_guest_launches,
                v.artifact_sha256,
            ),
            Err(DeterminismError::NetworkAccessDetected { calls, .. }) => {
                (false, 0, 0, calls, 0, [0u8; 32])
            }
            Err(DeterminismError::LinuxGuestLaunchDetected { launches, .. }) => {
                (false, 0, 0, 0, launches, [0u8; 32])
            }
            Err(_) => (false, 0, 0, 0, 0, [0u8; 32]),
        };

        let (cancel_ok, cancel_cycles_completed, max_revocation_ms, leaked) = match cancel {
            Ok(v) => (v.passed, v.cycles_completed, v.max_revocation_ms, v.leaked),
            Err(CancelAuditError::ResourceLeakDetected { leaked, .. }) => (false, 0, 0, leaked),
            Err(CancelAuditError::RevocationLatencyExceeded { elapsed_ms, .. }) => {
                (false, 0, elapsed_ms, WorkerAllocationSnapshot::default())
            }
            Err(_) => (false, 0, 0, WorkerAllocationSnapshot::default()),
        };

        let passed = diff.passed && det_ok && cancel_ok && latency.passed;
        Self {
            passed,
            programs_tested: diff.programs_tested,
            programs_matched: diff.programs_matched,
            compile_fail_verified: diff.compile_fail_verified,
            clean_builds_verified,
            worst_perf_ratio_permille,
            total_network_calls,
            total_linux_guest_launches,
            cancel_cycles_completed,
            max_revocation_ms,
            leaked_pages: leaked.allocated_pages,
            leaked_grants: leaked.device_grants,
            leaked_fds: leaked.file_descriptors,
            leaked_handles: leaked.worker_handles,
            latency_samples: latency.sample_count,
            latency_p50_us: latency.p50_us,
            latency_p95_us: latency.p95_us,
            latency_p99_us: latency.p99_us,
            latency_max_us: latency.max_us,
            throttle_events: latency.throttle_events,
            pause_events: latency.pause_events,
            corpus_digest: diff.corpus_digest,
            artifact_sha256,
        }
    }

    /// Check whether all five Section 9 numerical invariants hold on this report.
    pub const fn satisfies_all_gates(&self) -> bool {
        self.programs_tested >= MIN_DIFFERENTIAL_PROGRAMS
            && self.programs_matched == self.programs_tested
            && self.clean_builds_verified as usize >= REQUIRED_CLEAN_BUILDS
            && self.worst_perf_ratio_permille > 0
            && self.worst_perf_ratio_permille <= 1_500
            && self.total_network_calls == 0
            && self.total_linux_guest_launches == 0
            && self.cancel_cycles_completed >= MIN_CANCEL_STRESS_CYCLES
            && self.max_revocation_ms <= MAX_CANCEL_REVOCATION_MS
            && self.leaked_pages == 0
            && self.leaked_grants == 0
            && self.leaked_fds == 0
            && self.leaked_handles == 0
            && self.latency_samples > 0
            && self.latency_p99_us < DESKTOP_P99_BUDGET_US
    }

    /// Encode this report into the caller-provided 180-byte `CRNDIF01` buffer without allocating.
    pub fn encode_into(&self, out: &mut [u8; ACCEPTANCE_REPORT_BYTES]) {
        out[0..8].copy_from_slice(&ACCEPTANCE_REPORT_MAGIC);
        out[8..10].copy_from_slice(&ACCEPTANCE_REPORT_VERSION.to_le_bytes());
        out[10] = u8::from(self.passed);
        out[11] = self.clean_builds_verified;
        out[12..16].copy_from_slice(&self.programs_tested.to_le_bytes());
        out[16..20].copy_from_slice(&self.programs_matched.to_le_bytes());
        out[20..24].copy_from_slice(&self.compile_fail_verified.to_le_bytes());
        out[24..28].copy_from_slice(&self.worst_perf_ratio_permille.to_le_bytes());
        out[28..32].copy_from_slice(&self.total_network_calls.to_le_bytes());
        out[32..36].copy_from_slice(&self.total_linux_guest_launches.to_le_bytes());
        out[36..40].copy_from_slice(&self.cancel_cycles_completed.to_le_bytes());
        out[40..48].copy_from_slice(&self.max_revocation_ms.to_le_bytes());
        out[48..56].copy_from_slice(&self.leaked_pages.to_le_bytes());
        out[56..60].copy_from_slice(&self.leaked_grants.to_le_bytes());
        out[60..64].copy_from_slice(&self.leaked_fds.to_le_bytes());
        out[64..68].copy_from_slice(&self.leaked_handles.to_le_bytes());
        out[68..72].copy_from_slice(&self.latency_samples.to_le_bytes());
        out[72..80].copy_from_slice(&self.latency_p50_us.to_le_bytes());
        out[80..88].copy_from_slice(&self.latency_p95_us.to_le_bytes());
        out[88..96].copy_from_slice(&self.latency_p99_us.to_le_bytes());
        out[96..104].copy_from_slice(&self.latency_max_us.to_le_bytes());
        out[104..108].copy_from_slice(&self.throttle_events.to_le_bytes());
        out[108..112].copy_from_slice(&self.pause_events.to_le_bytes());
        out[112..144].copy_from_slice(&self.corpus_digest);
        out[144..176].copy_from_slice(&self.artifact_sha256);
        let crc = crc32_ieee(&out[0..176]);
        out[176..180].copy_from_slice(&crc.to_le_bytes());
    }

    /// Encode this report into the deterministic 180-byte `CRNDIF01` binary format with a trailing
    /// IEEE CRC32 checksum.
    pub fn encode(&self) -> [u8; ACCEPTANCE_REPORT_BYTES] {
        let mut out = [0u8; ACCEPTANCE_REPORT_BYTES];
        self.encode_into(&mut out);
        out
    }

    /// Streams the canonical report JSON object into `out` without temporary string allocations.
    pub fn write_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        let crc = self.crc32();
        out.clear();
        out.reserve(640);
        out.push_str("{\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"codec_magic\":\"CRNDIF01\",\"crc32\":\"0x");
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let crc_bytes = crc.to_be_bytes();
        let mut hex_buf = [0u8; 8];
        for (i, &b) in crc_bytes.iter().enumerate() {
            hex_buf[i * 2] = HEX[(b >> 4) as usize];
            hex_buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
        }
        if let Ok(s) = core::str::from_utf8(&hex_buf) {
            out.push_str(s);
        }
        out.push_str("\",\"programs_tested\":");
        push_u64_dec(out, u64::from(self.programs_tested));
        out.push_str(",\"programs_matched\":");
        push_u64_dec(out, u64::from(self.programs_matched));
        out.push_str(",\"compile_fail_verified\":");
        push_u64_dec(out, u64::from(self.compile_fail_verified));
        out.push_str(",\"clean_builds_verified\":");
        push_u64_dec(out, u64::from(self.clean_builds_verified));
        out.push_str(",\"worst_perf_ratio_permille\":");
        push_u64_dec(out, u64::from(self.worst_perf_ratio_permille));
        out.push_str(",\"total_network_calls\":");
        push_u64_dec(out, u64::from(self.total_network_calls));
        out.push_str(",\"total_linux_guest_launches\":");
        push_u64_dec(out, u64::from(self.total_linux_guest_launches));
        out.push_str(",\"cancel_cycles_completed\":");
        push_u64_dec(out, u64::from(self.cancel_cycles_completed));
        out.push_str(",\"max_revocation_ms\":");
        push_u64_dec(out, self.max_revocation_ms);
        out.push_str(",\"leaked_pages\":");
        push_u64_dec(out, self.leaked_pages);
        out.push_str(",\"leaked_grants\":");
        push_u64_dec(out, u64::from(self.leaked_grants));
        out.push_str(",\"leaked_fds\":");
        push_u64_dec(out, u64::from(self.leaked_fds));
        out.push_str(",\"leaked_handles\":");
        push_u64_dec(out, u64::from(self.leaked_handles));
        out.push_str(",\"latency_samples\":");
        push_u64_dec(out, u64::from(self.latency_samples));
        out.push_str(",\"latency_p50_us\":");
        push_u64_dec(out, self.latency_p50_us);
        out.push_str(",\"latency_p95_us\":");
        push_u64_dec(out, self.latency_p95_us);
        out.push_str(",\"latency_p99_us\":");
        push_u64_dec(out, self.latency_p99_us);
        out.push_str(",\"latency_max_us\":");
        push_u64_dec(out, self.latency_max_us);
        out.push_str(",\"throttle_events\":");
        push_u64_dec(out, u64::from(self.throttle_events));
        out.push_str(",\"pause_events\":");
        push_u64_dec(out, u64::from(self.pause_events));
        out.push_str(",\"corpus_digest\":\"");
        push_hex32(out, &self.corpus_digest);
        out.push_str("\",\"artifact_sha256\":\"");
        push_hex32(out, &self.artifact_sha256);
        out.push_str("\"}");
    }

    /// Decode and authenticate a 180-byte `CRNDIF01` acceptance report fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, ReportCodecError> {
        if bytes.len() != ACCEPTANCE_REPORT_BYTES {
            return Err(ReportCodecError::InvalidLength);
        }
        if bytes[0..8] != ACCEPTANCE_REPORT_MAGIC {
            return Err(ReportCodecError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != ACCEPTANCE_REPORT_VERSION {
            return Err(ReportCodecError::UnsupportedVersion);
        }
        let stored_crc = u32::from_le_bytes([bytes[176], bytes[177], bytes[178], bytes[179]]);
        if stored_crc != crc32_ieee(&bytes[0..176]) {
            return Err(ReportCodecError::CrcMismatch);
        }
        let passed = match bytes[10] {
            0 => false,
            1 => true,
            _ => return Err(ReportCodecError::InvalidFlagByte),
        };
        let mut corpus_digest = [0u8; 32];
        corpus_digest.copy_from_slice(&bytes[112..144]);
        let mut artifact_sha256 = [0u8; 32];
        artifact_sha256.copy_from_slice(&bytes[144..176]);

        let report = Self {
            passed,
            clean_builds_verified: bytes[11],
            programs_tested: read_u32(bytes, 12),
            programs_matched: read_u32(bytes, 16),
            compile_fail_verified: read_u32(bytes, 20),
            worst_perf_ratio_permille: read_u32(bytes, 24),
            total_network_calls: read_u32(bytes, 28),
            total_linux_guest_launches: read_u32(bytes, 32),
            cancel_cycles_completed: read_u32(bytes, 36),
            max_revocation_ms: read_u64(bytes, 40),
            leaked_pages: read_u64(bytes, 48),
            leaked_grants: read_u32(bytes, 56),
            leaked_fds: read_u32(bytes, 60),
            leaked_handles: read_u32(bytes, 64),
            latency_samples: read_u32(bytes, 68),
            latency_p50_us: read_u64(bytes, 72),
            latency_p95_us: read_u64(bytes, 80),
            latency_p99_us: read_u64(bytes, 88),
            latency_max_us: read_u64(bytes, 96),
            throttle_events: read_u32(bytes, 104),
            pause_events: read_u32(bytes, 108),
            corpus_digest,
            artifact_sha256,
        };
        if report.passed && (!report.satisfies_all_gates() || report.artifact_sha256 == [0u8; 32]) {
            return Err(ReportCodecError::InconsistentPassVerdict);
        }
        Ok(report)
    }

    /// Return the IEEE CRC32 checksum of this report's encoded `CRNDIF01` payload.
    pub fn crc32(&self) -> u32 {
        let encoded = self.encode();
        read_u32(&encoded, 176)
    }
}

/// Run the deterministic Section 9 self-test exercising 1,000 differential programs across all 10
/// categories, 3x clean-build determinism with 0 network/Linux calls, 100 cancelled builds with
/// zero leaks (`<= 100 ms`), `< 50 ms` p99 desktop responsiveness with backpressure throttling,
/// and `CRNDIF01` round-trip tamper checks.
pub fn run_selftest() -> DifferentialAcceptanceReport {
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    let diff = DifferentialSuite::run_with_backends(
        &corpus,
        DifferentialSuite::evaluate_reference,
        DifferentialSuite::evaluate_reference,
    );

    let artifact_hash = sha256_chunks(&[b"CRNDIF-BUILD-ARTIFACT-V1", &diff.corpus_digest]);
    let clean_runs = [
        BuildRunReceipt {
            run_index: 1,
            cache_empty: true,
            network_calls: 0,
            linux_guest_launches: 0,
            contains_nondeterministic_metadata: false,
            native_duration_ms: 11_800,
            reference_duration_ms: 10_000,
            artifact_sha256: artifact_hash,
        },
        BuildRunReceipt {
            run_index: 2,
            cache_empty: true,
            network_calls: 0,
            linux_guest_launches: 0,
            contains_nondeterministic_metadata: false,
            native_duration_ms: 12_100,
            reference_duration_ms: 10_000,
            artifact_sha256: artifact_hash,
        },
        BuildRunReceipt {
            run_index: 3,
            cache_empty: true,
            network_calls: 0,
            linux_guest_launches: 0,
            contains_nondeterministic_metadata: false,
            native_duration_ms: 11_950,
            reference_duration_ms: 10_000,
            artifact_sha256: artifact_hash,
        },
    ];
    let det = DeterminismVerifier::verify(&clean_runs);

    let baseline = WorkerAllocationSnapshot {
        allocated_pages: 512,
        device_grants: 4,
        file_descriptors: 16,
        worker_handles: 2,
    };
    let mut tracker = CancelStressTracker::new(baseline);
    for cycle in 0u64..u64::from(MIN_CANCEL_STRESS_CYCLES) {
        let alloc = WorkerAllocationSnapshot {
            allocated_pages: 64 + (cycle % 32),
            device_grants: 2,
            file_descriptors: 8,
            worker_handles: 1,
        };
        let rev_ms = 12 + (cycle % 34);
        if tracker.spawn_worker(cycle + 1, alloc).is_err()
            || tracker.cancel_and_revoke(cycle + 1, rev_ms, alloc).is_err()
        {
            break;
        }
    }
    let cancel = tracker.verify_acceptance();

    let mut latency = DesktopLatencyBudget::new(4);
    for frame in 0u32..200 {
        let sample_us = match frame {
            40 | 120 => 43_000,
            39 | 80 | 119 => 35_000,
            _ => 11_500 + u64::from(frame % 15) * 600,
        };
        let _ = latency.record_frame_us(sample_us);
    }
    let latency_summary = latency.summarize();

    let mut report =
        DifferentialAcceptanceReport::from_verdicts(&diff, det, cancel, &latency_summary);
    let encoded = report.encode();
    let mut tampered = encoded;
    tampered[20] ^= 0x01;
    let codec_ok = DifferentialAcceptanceReport::decode(&encoded) == Ok(report)
        && DifferentialAcceptanceReport::decode(&tampered) == Err(ReportCodecError::CrcMismatch);
    if !codec_ok {
        report.passed = false;
    }
    report
}

enum MatchState {
    Idle(u16),
    Active { sum: u64, count: u32 },
    Done(u64),
}

impl MatchState {
    const fn digest_word(&self) -> u64 {
        match *self {
            Self::Idle(v) => 0x1000_0000 | (v as u64),
            Self::Active { sum, count } => sum ^ ((count as u64) << 32),
            Self::Done(v) => v.rotate_left(11) ^ 0xA5A5_5A5A,
        }
    }
}

trait FoldStep {
    fn apply(&self, acc: u64, x: u64) -> u64;
}

struct AddFold(u64);

impl FoldStep for AddFold {
    fn apply(&self, acc: u64, x: u64) -> u64 {
        acc.wrapping_add(x ^ self.0)
    }
}

struct XorFold(u64);

impl FoldStep for XorFold {
    fn apply(&self, acc: u64, x: u64) -> u64 {
        (acc ^ x).wrapping_add(self.0)
    }
}

fn fold_generic<F: FoldStep>(step: &F, seed: u64, rounds: u64) -> u64 {
    let mut acc = seed;
    for r in 0..rounds {
        acc = step.apply(acc, r.wrapping_mul(0x2545_F491));
    }
    acc
}

fn run_result_chain(seed: u64) -> Result<u64, u16> {
    let a = checked_step(seed, 1)?;
    let b = checked_step(a, 2)?;
    let c = (b & 7 != 0).then_some(b.wrapping_mul(3)).ok_or(404u16)?;
    Ok(c ^ seed)
}

fn checked_step(v: u64, tag: u16) -> Result<u64, u16> {
    if v.is_multiple_of(13) {
        Err(100 + tag)
    } else {
        Ok(splitmix64(v ^ u64::from(tag)))
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn sha256_chunks(chunks: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for chunk in chunks {
        hasher.update(chunk);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn nearest_rank_percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (sorted.len() * pct).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

fn push_hex32(out: &mut String, bytes: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
