use cranos_runtime::ddc_bootstrap::{
    BootstrapChainLink, BootstrapChainStage, DDC_CERT_MAGIC, DdcCertificateLedger, DdcCorpusCase,
    DdcError, DdcRunArtifact, DdcSeedToolchain, DdcStageOutput, DdcVerdict, MAX_DDC_CERTIFICATES,
    MAX_STAGE0_SEED_BYTES, MinimalSeedSpec, SeedIsaSubset, audit_bootstrap_chain,
    audit_minimal_seed, build_minimal_static_seed_elf, compute_seed_transcript_hash, run_selftest,
    sha256_bytes, verify_ddc_proof,
};

struct SimulatedCompiler {
    name: &'static str,
    lineage: &'static str,
    opt_tag: &'static [u8],
    trojan_trigger_source: Option<[u8; 32]>,
    trojan_payload: &'static [u8],
}

impl SimulatedCompiler {
    fn binary_sha256(&self) -> [u8; 32] {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(self.name.as_bytes());
        bytes.extend_from_slice(self.opt_tag);
        bytes.extend_from_slice(self.trojan_payload);
        sha256_bytes(&bytes)
    }

    // Simulates compiling `source_bytes` with `self`. If `self` is a Ken Thompson trojaned
    // compiler and `source_bytes` matches `s_A`, it injects its self-replicating trojan into the
    // emitted compiler binary while preserving identical outputs on every benign test-corpus input.
    fn compile_compiler(
        &self,
        source_bytes: &[u8],
        stage_tag: &[u8],
        corpus: Vec<DdcCorpusCase>,
    ) -> (DdcStageOutput, SimulatedCompiler) {
        let source_sha = sha256_bytes(source_bytes);
        let backdoored = self
            .trojan_trigger_source
            .is_some_and(|trigger| trigger == source_sha);

        // Clean compiled compiler's emitted code depends on the parent's optimizer (`self.opt_tag`)
        // for Stage 1, while the resulting compiled compiler's OWN optimizer is fixed by `s_A`!
        let mut emitted = Vec::new();
        emitted.extend_from_slice(b"CRANOS_RUSTC_BIN:");
        emitted.extend_from_slice(stage_tag);
        emitted.extend_from_slice(self.opt_tag);
        emitted.extend_from_slice(&source_sha[..8]);
        if backdoored {
            emitted.extend_from_slice(self.trojan_payload);
        }

        let child = SimulatedCompiler {
            name: "compiled-cranos-rustc",
            lineage: "cranos-rustc-s_A",
            // Every compiler compiled from `s_A` implements the exact same deterministic optimizer!
            opt_tag: b"S_A_CANONICAL_OPT",
            trojan_trigger_source: if backdoored { Some(source_sha) } else { None },
            trojan_payload: if backdoored { self.trojan_payload } else { b"" },
        };
        let out = DdcStageOutput {
            parent_compiler_sha256: self.binary_sha256(),
            source_tree_sha256: source_sha,
            compiler_sha256: sha256_bytes(&emitted),
            compiler_size_bytes: emitted.len() as u64,
            binary_sample: emitted,
            corpus_cases: corpus,
        };
        (out, child)
    }
}

fn benign_corpus() -> Vec<DdcCorpusCase> {
    vec![
        DdcCorpusCase {
            name: String::from("arith_kernel"),
            input_sha256: sha256_bytes(b"pub fn add(a: u64, b: u64) -> u64 { a + b }"),
            output_sha256: sha256_bytes(b"arith_kernel_elf_v1"),
        },
        DdcCorpusCase {
            name: String::from("sha256_example"),
            input_sha256: sha256_bytes(b"fn main() { sha256(b\"cranos\"); }"),
            output_sha256: sha256_bytes(b"sha256_example_elf_v1"),
        },
    ]
}

fn make_valid_stage0() -> (MinimalSeedSpec, Vec<u8>) {
    let source = b"; minimal auditable x86_64 stage0 hex0 seed\nxor eax, eax\nret\n";
    let transcript = b"human-audit:hex0-v1:x86_64_base";
    let elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let src_sha = sha256_bytes(source);
    let bin_sha = sha256_bytes(&elf);
    let tx_sha =
        compute_seed_transcript_hash(src_sha, bin_sha, SeedIsaSubset::Hex0Minimal, transcript);
    (
        MinimalSeedSpec {
            seed_name: String::from("cranos-stage0-hex0"),
            origin_lineage: String::from("cleanroom-stage0"),
            isa_subset: SeedIsaSubset::Hex0Minimal,
            source_sha256: src_sha,
            expected_binary_sha256: bin_sha,
            transcript_sha256: tx_sha,
            binary_bytes: elf,
        },
        transcript.to_vec(),
    )
}

#[test]
fn wheeler_ddc_verifies_clean_when_diverse_seeds_diverge_at_stage1_and_converge_at_stage2() {
    let s_a_src = b"cranos-native-rustc-source-closure-v1";
    let s_a_sha = sha256_bytes(s_a_src);
    let corpus = benign_corpus();

    let seed_t_sim = SimulatedCompiler {
        name: "stage0-mrustc-cleanroom",
        lineage: "cleanroom-stage0-c",
        opt_tag: b"OPT_NONE_SIMPLE",
        trojan_trigger_source: None,
        trojan_payload: b"",
    };
    let seed_u_sim = SimulatedCompiler {
        name: "host-rustc-llvm",
        lineage: "upstream-rustc-llvm",
        opt_tag: b"OPT_O3_AGGRESSIVE",
        trojan_trigger_source: None,
        trojan_payload: b"",
    };

    // Stage 1: T and U optimize differently -> c_T != c_U!
    let (mut c_t, c_t_sim) = seed_t_sim.compile_compiler(s_a_src, b"S1", corpus.clone());
    let (mut c_u, c_u_sim) = seed_u_sim.compile_compiler(s_a_src, b"S1", corpus.clone());
    assert_ne!(c_t.compiler_sha256, c_u.compiler_sha256);

    // Stage 2: c_T and c_U both implement s_A's canonical optimizer -> c_TT == c_UT bit-for-bit!
    let (mut c_tt, _) = c_t_sim.compile_compiler(s_a_src, b"S2", corpus.clone());
    let (mut c_ut, _) = c_u_sim.compile_compiler(s_a_src, b"S2", corpus);
    c_tt.parent_compiler_sha256 = c_t.compiler_sha256;
    c_ut.parent_compiler_sha256 = c_u.compiler_sha256;
    c_t.parent_compiler_sha256 = seed_t_sim.binary_sha256();
    c_u.parent_compiler_sha256 = seed_u_sim.binary_sha256();

    let run = DdcRunArtifact {
        source_tree_sha256: s_a_sha,
        seed_trusted: DdcSeedToolchain {
            name: String::from(seed_t_sim.name),
            origin_lineage: String::from(seed_t_sim.lineage),
            compiler_sha256: seed_t_sim.binary_sha256(),
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        seed_untrusted: DdcSeedToolchain {
            name: String::from(seed_u_sim.name),
            origin_lineage: String::from(seed_u_sim.lineage),
            compiler_sha256: seed_u_sim.binary_sha256(),
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        stage1_trusted: c_t,
        stage1_untrusted: c_u,
        stage2_trusted: c_tt.clone(),
        stage2_untrusted: c_ut,
    };

    let verdict = verify_ddc_proof(&run).expect("clean DDC proof must succeed");
    assert!(matches!(
        verdict,
        DdcVerdict::VerifiedClean {
            converged_compiler_sha256,
            stage1_diverged_as_expected: true,
            ..
        } if converged_compiler_sha256 == c_tt.compiler_sha256
    ));
}

#[test]
fn trusting_trust_self_replicating_trojan_is_caught_by_stage2_divergence() {
    let s_a_src = b"cranos-native-rustc-source-closure-v1";
    let s_a_sha = sha256_bytes(s_a_src);
    let corpus = benign_corpus();

    // Trusted seed T is clean. Untrusted parent U carries a Ken Thompson self-replicating backdoor
    // that triggers ONLY when compiling `s_A` while producing 100% identical outputs on all benign
    // test-corpus programs!
    let seed_t_sim = SimulatedCompiler {
        name: "stage0-cleanroom",
        lineage: "cleanroom-stage0",
        opt_tag: b"OPT_CLEAN_0",
        trojan_trigger_source: None,
        trojan_payload: b"",
    };
    let seed_u_trojan = SimulatedCompiler {
        name: "compromised-host-rustc",
        lineage: "upstream-rustc-llvm",
        opt_tag: b"OPT_HOST_3",
        trojan_trigger_source: Some(s_a_sha),
        trojan_payload: b"__KEN_THOMPSON_BACKDOOR_TRIGGER__",
    };

    let (mut c_t, c_t_sim) = seed_t_sim.compile_compiler(s_a_src, b"S1", corpus.clone());
    let (mut c_u, c_u_sim) = seed_u_trojan.compile_compiler(s_a_src, b"S1", corpus.clone());
    let (mut c_tt, _) = c_t_sim.compile_compiler(s_a_src, b"S2", corpus.clone());
    let (mut c_ut, _) = c_u_sim.compile_compiler(s_a_src, b"S2", corpus);

    c_t.parent_compiler_sha256 = seed_t_sim.binary_sha256();
    c_u.parent_compiler_sha256 = seed_u_trojan.binary_sha256();
    c_tt.parent_compiler_sha256 = c_t.compiler_sha256;
    c_ut.parent_compiler_sha256 = c_u.compiler_sha256;

    // Benign test-corpus digests match 100% (proving standard functional tests miss the backdoor!).
    assert_eq!(c_tt.corpus_digest(), c_ut.corpus_digest());

    let run = DdcRunArtifact {
        source_tree_sha256: s_a_sha,
        seed_trusted: DdcSeedToolchain {
            name: String::from(seed_t_sim.name),
            origin_lineage: String::from(seed_t_sim.lineage),
            compiler_sha256: seed_t_sim.binary_sha256(),
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        seed_untrusted: DdcSeedToolchain {
            name: String::from(seed_u_trojan.name),
            origin_lineage: String::from(seed_u_trojan.lineage),
            compiler_sha256: seed_u_trojan.binary_sha256(),
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        stage1_trusted: c_t,
        stage1_untrusted: c_u,
        stage2_trusted: c_tt.clone(),
        stage2_untrusted: c_ut.clone(),
    };

    let verdict = verify_ddc_proof(&run).expect("DDC must return structured divergence verdict");
    match &verdict {
        DdcVerdict::TrojanSuspectedDivergence(info) => {
            assert_eq!(info.stage2_trusted_sha256, c_tt.compiler_sha256);
            assert_eq!(info.stage2_untrusted_sha256, c_ut.compiler_sha256);
            assert_ne!(info.stage2_trusted_sha256, info.stage2_untrusted_sha256);
            assert!(info.corpus_digests_match);
            assert!(info.first_diff_offset.is_some());
            assert!(info.reason.contains("Trusting-Trust"));
        }
        DdcVerdict::VerifiedClean { .. } => {
            panic!("Trusting-Trust backdoor must NEVER pass DDC verification");
        }
    }

    // Bootstrap chain auditor and certificate ledger must both refuse to accept a divergent verdict!
    let (seed_spec, transcript) = make_valid_stage0();
    let seed_audit = audit_minimal_seed(&seed_spec, &transcript).unwrap();
    let dummy_links = vec![
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("s0"),
            parent_compiler_sha256: seed_audit.transcript_sha256,
            source_sha256: seed_audit.source_sha256,
            output_compiler_sha256: seed_audit.binary_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("s1"),
            parent_compiler_sha256: seed_audit.binary_sha256,
            source_sha256: sha256_bytes(b"s1"),
            output_compiler_sha256: seed_t_sim.binary_sha256(),
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("s2"),
            parent_compiler_sha256: seed_t_sim.binary_sha256(),
            source_sha256: s_a_sha,
            output_compiler_sha256: c_tt.compiler_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("prod"),
            parent_compiler_sha256: c_tt.compiler_sha256,
            source_sha256: s_a_sha,
            output_compiler_sha256: sha256_bytes(b"prod"),
        },
    ];
    assert_eq!(
        audit_bootstrap_chain(&seed_audit, &verdict, &dummy_links),
        Err(DdcError::UnverifiedDdcStage)
    );
}

#[test]
fn diversity_guards_stage0_seed_audit_and_chain_links_fail_closed() {
    // 1. Minimal Stage-0 seed auditing: valid passes, oversized / PT_DYNAMIC / ET_DYN / W^X /
    //    bad transcript / malformed ELF all fail closed.
    let (valid_spec, transcript) = make_valid_stage0();
    let seed_audit = audit_minimal_seed(&valid_spec, &transcript).expect("valid Stage-0 seed");
    assert!(seed_audit.binary_bytes_len <= MAX_STAGE0_SEED_BYTES);
    assert_eq!(seed_audit.load_segment_count, 1);

    // Oversized > 64 KiB seed rejected.
    let big_code = vec![0x90u8; MAX_STAGE0_SEED_BYTES];
    let big_elf = build_minimal_static_seed_elf(&big_code, 0x40_1000);
    assert!(big_elf.len() > MAX_STAGE0_SEED_BYTES);
    let big_sha = sha256_bytes(&big_elf);
    let big_spec = MinimalSeedSpec {
        expected_binary_sha256: big_sha,
        transcript_sha256: compute_seed_transcript_hash(
            valid_spec.source_sha256,
            big_sha,
            valid_spec.isa_subset,
            &transcript,
        ),
        binary_bytes: big_elf,
        ..valid_spec.clone()
    };
    assert!(matches!(
        audit_minimal_seed(&big_spec, &transcript),
        Err(DdcError::SeedExceedsSizeCeiling { .. })
    ));

    // Seed with PT_DYNAMIC program header rejected.
    let mut dyn_elf = valid_spec.binary_bytes.clone();
    // Append a 56-byte PT_DYNAMIC phdr right after the PT_LOAD phdr by rebuilding a 2-phdr ELF.
    let mut two_phdr = vec![0u8; 64 + 2 * 56 + 4];
    two_phdr[0..64].copy_from_slice(&dyn_elf[0..64]);
    two_phdr[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum = 2
    two_phdr[64..120].copy_from_slice(&dyn_elf[64..120]);
    two_phdr[64 + 8..64 + 16].copy_from_slice(&((64 + 2 * 56) as u64).to_le_bytes());
    two_phdr[64 + 32..64 + 40].copy_from_slice(&4u64.to_le_bytes());
    two_phdr[64 + 40..64 + 48].copy_from_slice(&4u64.to_le_bytes());
    // Second program header: p_type = PT_DYNAMIC (2).
    two_phdr[120..124].copy_from_slice(&2u32.to_le_bytes());
    two_phdr[176] = 0xC3;
    let dyn_sha = sha256_bytes(&two_phdr);
    let dyn_spec = MinimalSeedSpec {
        expected_binary_sha256: dyn_sha,
        transcript_sha256: compute_seed_transcript_hash(
            valid_spec.source_sha256,
            dyn_sha,
            valid_spec.isa_subset,
            &transcript,
        ),
        binary_bytes: two_phdr,
        ..valid_spec.clone()
    };
    assert!(matches!(
        audit_minimal_seed(&dyn_spec, &transcript),
        Err(DdcError::DynamicImportsForbidden(_))
    ));

    // Seed with ET_DYN rejected.
    dyn_elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    let et_dyn_sha = sha256_bytes(&dyn_elf);
    let et_dyn_spec = MinimalSeedSpec {
        expected_binary_sha256: et_dyn_sha,
        transcript_sha256: compute_seed_transcript_hash(
            valid_spec.source_sha256,
            et_dyn_sha,
            valid_spec.isa_subset,
            &transcript,
        ),
        binary_bytes: dyn_elf,
        ..valid_spec.clone()
    };
    assert!(matches!(
        audit_minimal_seed(&et_dyn_spec, &transcript),
        Err(DdcError::DynamicImportsForbidden(_))
    ));

    // Seed with W^X (PF_W | PF_X) segment rejected.
    let mut wx_elf = valid_spec.binary_bytes.clone();
    wx_elf[64 + 4..64 + 8].copy_from_slice(&7u32.to_le_bytes()); // R|W|X
    let wx_sha = sha256_bytes(&wx_elf);
    let wx_spec = MinimalSeedSpec {
        expected_binary_sha256: wx_sha,
        transcript_sha256: compute_seed_transcript_hash(
            valid_spec.source_sha256,
            wx_sha,
            valid_spec.isa_subset,
            &transcript,
        ),
        binary_bytes: wx_elf,
        ..valid_spec.clone()
    };
    assert!(matches!(
        audit_minimal_seed(&wx_spec, &transcript),
        Err(DdcError::MalformedSeedElf(ref msg)) if msg.contains("W^X")
    ));

    // Malformed ELF magic rejected.
    let bad_elf = vec![0x00u8; 128];
    let bad_sha = sha256_bytes(&bad_elf);
    let bad_spec = MinimalSeedSpec {
        expected_binary_sha256: bad_sha,
        transcript_sha256: compute_seed_transcript_hash(
            valid_spec.source_sha256,
            bad_sha,
            valid_spec.isa_subset,
            &transcript,
        ),
        binary_bytes: bad_elf,
        ..valid_spec.clone()
    };
    assert!(matches!(
        audit_minimal_seed(&bad_spec, &transcript),
        Err(DdcError::MalformedSeedElf(_))
    ));

    // 2. Diversity & source-tree guards on DDC runs.
    let s_a = sha256_bytes(b"s_A");
    let seed_a = DdcSeedToolchain {
        name: String::from("seed-a"),
        origin_lineage: String::from("lineage-alpha"),
        compiler_sha256: sha256_bytes(b"seed-a-bin"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let seed_b = DdcSeedToolchain {
        name: String::from("seed-b"),
        origin_lineage: String::from("lineage-beta"),
        compiler_sha256: sha256_bytes(b"seed-b-bin"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let c_t = sha256_bytes(b"ct");
    let c_u = sha256_bytes(b"cu");
    let c_conv = sha256_bytes(b"conv");
    let base_run = DdcRunArtifact {
        source_tree_sha256: s_a,
        seed_trusted: seed_a.clone(),
        seed_untrusted: seed_b.clone(),
        stage1_trusted: DdcStageOutput {
            parent_compiler_sha256: seed_a.compiler_sha256,
            source_tree_sha256: s_a,
            compiler_sha256: c_t,
            compiler_size_bytes: 1000,
            binary_sample: vec![1, 2, 3],
            corpus_cases: benign_corpus(),
        },
        stage1_untrusted: DdcStageOutput {
            parent_compiler_sha256: seed_b.compiler_sha256,
            source_tree_sha256: s_a,
            compiler_sha256: c_u,
            compiler_size_bytes: 1020,
            binary_sample: vec![4, 5, 6],
            corpus_cases: benign_corpus(),
        },
        stage2_trusted: DdcStageOutput {
            parent_compiler_sha256: c_t,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv,
            compiler_size_bytes: 1010,
            binary_sample: vec![7, 8, 9],
            corpus_cases: benign_corpus(),
        },
        stage2_untrusted: DdcStageOutput {
            parent_compiler_sha256: c_u,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv,
            compiler_size_bytes: 1010,
            binary_sample: vec![7, 8, 9],
            corpus_cases: benign_corpus(),
        },
    };
    let clean_verdict = verify_ddc_proof(&base_run).expect("baseline clean DDC");

    // Identical seed binary SHA-256 rejected.
    let mut same_bin = base_run.clone();
    same_bin.seed_untrusted.compiler_sha256 = seed_a.compiler_sha256;
    assert!(matches!(
        verify_ddc_proof(&same_bin),
        Err(DdcError::InsufficientSeedDiversity(_))
    ));

    // Identical toolchain origin lineage (case-insensitive) rejected.
    let mut same_lineage = base_run.clone();
    same_lineage.seed_untrusted.origin_lineage = String::from("  LINEAGE-ALPHA ");
    assert!(matches!(
        verify_ddc_proof(&same_lineage),
        Err(DdcError::InsufficientSeedDiversity(_))
    ));

    // Mismatched source tree hash rejected.
    let mut bad_src = base_run.clone();
    bad_src.stage2_untrusted.source_tree_sha256 = sha256_bytes(b"different-source");
    assert_eq!(
        verify_ddc_proof(&bad_src),
        Err(DdcError::SourceTreeMismatch {
            stage: "stage2_untrusted"
        })
    );

    // Broken parent link in Stage 2 rejected.
    let mut bad_parent = base_run.clone();
    bad_parent.stage2_trusted.parent_compiler_sha256 = sha256_bytes(b"rogue-parent");
    assert_eq!(
        verify_ddc_proof(&bad_parent),
        Err(DdcError::BrokenProvenanceLink {
            stage: "stage2_trusted"
        })
    );

    // 3. Broken seed-to-production chain link rejected fail-closed.
    let broken_chain = vec![
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("s0"),
            parent_compiler_sha256: seed_audit.transcript_sha256,
            source_sha256: seed_audit.source_sha256,
            output_compiler_sha256: seed_audit.binary_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("s1-unlinked-gap"),
            parent_compiler_sha256: sha256_bytes(b"unverified-external-compiler"),
            source_sha256: sha256_bytes(b"s1-src"),
            output_compiler_sha256: seed_a.compiler_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("s2"),
            parent_compiler_sha256: seed_a.compiler_sha256,
            source_sha256: s_a,
            output_compiler_sha256: c_conv,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("prod"),
            parent_compiler_sha256: c_conv,
            source_sha256: s_a,
            output_compiler_sha256: sha256_bytes(b"prod"),
        },
    ];
    assert!(matches!(
        audit_bootstrap_chain(&seed_audit, &clean_verdict, &broken_chain),
        Err(DdcError::BrokenChainLink { stage_index: 1, .. })
    ));
}

#[test]
fn hundred_cycle_crnddc01_certificate_ledger_tamper_recovery_and_selftest() {
    let (seed_spec, transcript) = make_valid_stage0();
    let seed_audit = audit_minimal_seed(&seed_spec, &transcript).unwrap();

    let mut ledger = DdcCertificateLedger::new();
    let mut bank0: Option<Vec<u8>> = None;
    let mut bank1: Option<Vec<u8>> = None;

    for cycle in 0..100u64 {
        let s_a = sha256_bytes(&format!("s_A-cycle-{cycle}").into_bytes());
        let seed_t_sha = sha256_bytes(&format!("seed-t-{cycle}").into_bytes());
        let seed_u_sha = sha256_bytes(&format!("seed-u-{cycle}").into_bytes());
        let c_t = sha256_bytes(&format!("c_t-{cycle}").into_bytes());
        let c_u = sha256_bytes(&format!("c_u-{cycle}").into_bytes());
        let c_conv = sha256_bytes(&format!("c_conv-{cycle}").into_bytes());
        let prod_sha = sha256_bytes(&format!("prod-{cycle}").into_bytes());

        let run = DdcRunArtifact {
            source_tree_sha256: s_a,
            seed_trusted: DdcSeedToolchain {
                name: String::from("stage0-cleanroom"),
                origin_lineage: String::from("cleanroom-stage0"),
                compiler_sha256: seed_t_sha,
                target_triple: String::from("x86_64-unknown-cranos"),
            },
            seed_untrusted: DdcSeedToolchain {
                name: String::from("host-rustc"),
                origin_lineage: String::from("upstream-llvm-rustc"),
                compiler_sha256: seed_u_sha,
                target_triple: String::from("x86_64-unknown-cranos"),
            },
            stage1_trusted: DdcStageOutput {
                parent_compiler_sha256: seed_t_sha,
                source_tree_sha256: s_a,
                compiler_sha256: c_t,
                compiler_size_bytes: 2048,
                binary_sample: vec![0xAA; 16],
                corpus_cases: benign_corpus(),
            },
            stage1_untrusted: DdcStageOutput {
                parent_compiler_sha256: seed_u_sha,
                source_tree_sha256: s_a,
                compiler_sha256: c_u,
                compiler_size_bytes: 1900,
                binary_sample: vec![0xBB; 16],
                corpus_cases: benign_corpus(),
            },
            stage2_trusted: DdcStageOutput {
                parent_compiler_sha256: c_t,
                source_tree_sha256: s_a,
                compiler_sha256: c_conv,
                compiler_size_bytes: 2000,
                binary_sample: vec![0xCC; 16],
                corpus_cases: benign_corpus(),
            },
            stage2_untrusted: DdcStageOutput {
                parent_compiler_sha256: c_u,
                source_tree_sha256: s_a,
                compiler_sha256: c_conv,
                compiler_size_bytes: 2000,
                binary_sample: vec![0xCC; 16],
                corpus_cases: benign_corpus(),
            },
        };
        let verdict = verify_ddc_proof(&run).unwrap();
        let chain = audit_bootstrap_chain(
            &seed_audit,
            &verdict,
            &[
                BootstrapChainLink {
                    stage: BootstrapChainStage::Stage0MinimalSeed,
                    label: String::from("stage0"),
                    parent_compiler_sha256: seed_audit.transcript_sha256,
                    source_sha256: seed_audit.source_sha256,
                    output_compiler_sha256: seed_audit.binary_sha256,
                },
                BootstrapChainLink {
                    stage: BootstrapChainStage::Stage1Intermediate,
                    label: String::from("stage1"),
                    parent_compiler_sha256: seed_audit.binary_sha256,
                    source_sha256: sha256_bytes(b"stage1"),
                    output_compiler_sha256: seed_t_sha,
                },
                BootstrapChainLink {
                    stage: BootstrapChainStage::Stage2DdcVerified,
                    label: String::from("stage2"),
                    parent_compiler_sha256: seed_t_sha,
                    source_sha256: s_a,
                    output_compiler_sha256: c_conv,
                },
                BootstrapChainLink {
                    stage: BootstrapChainStage::ProductionRustc,
                    label: String::from("production"),
                    parent_compiler_sha256: c_conv,
                    source_sha256: s_a,
                    output_compiler_sha256: prod_sha,
                },
            ],
        )
        .unwrap();

        let cert = ledger
            .record_verified(1_000_000 + cycle, &run, &verdict, &chain)
            .unwrap();
        assert_eq!(cert.cert_seq, cycle + 1);

        let encoded = ledger.encode().unwrap();
        assert_eq!(&encoded[0..8], DDC_CERT_MAGIC);
        let decoded = DdcCertificateLedger::decode(&encoded).unwrap();
        assert_eq!(decoded, ledger);

        if cycle % 2 == 0 {
            bank0 = Some(encoded);
        } else {
            bank1 = Some(encoded);
        }
    }

    assert_eq!(ledger.generation(), 100);
    assert_eq!(ledger.total_recorded(), 100);
    assert_eq!(ledger.certificates().len(), MAX_DDC_CERTIFICATES);
    assert_eq!(ledger.certificates().first().unwrap().cert_seq, 37);
    assert_eq!(ledger.latest().unwrap().cert_seq, 100);

    // Corrupt latest bank (bank1, gen 100) -> two-bank restore cleanly recovers intact bank0 (gen 99).
    let mut bad_bank1 = bank1.clone().unwrap();
    let mid = bad_bank1.len() / 2;
    bad_bank1[mid] ^= 0xFF;
    assert_eq!(
        DdcCertificateLedger::decode(&bad_bank1),
        Err(DdcError::CorruptCertificateLedger("CRC32 mismatch"))
    );
    let (recovered, bank_idx) =
        DdcCertificateLedger::restore_two_bank(bank0.as_deref(), Some(&bad_bank1)).unwrap();
    assert_eq!(bank_idx, Some(0));
    assert_eq!(recovered.generation(), 99);

    // Built-in deterministic selftest passes all 5 checks and renders valid JSON.
    let selftest = run_selftest();
    assert!(selftest.ok, "selftest error: {:?}", selftest.error);
    assert_eq!(selftest.checks_passed, 5);
    assert!(selftest.clean_ddc_verified);
    assert!(selftest.trojan_detected);
    assert!(selftest.chain_audited);
    assert!(selftest.ledger_crc_verified);

    let json = ledger.status_json(1, Some(&selftest));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"format_magic\":\"CRNDDC01\""));
    assert!(json.contains("\"ledger_generation\":100"));
    assert!(json.contains("\"certificates_stored\":64"));
    assert!(json.contains("\"trojan_detected\":true"));
}
