// Integration tests for Track F Stage 6 (#173): self-hosting compiler bootstrap provenance,
// A -> B -> C reproducible equivalence verification, differential reference `rustc` validation,
// and crash-safe two-bank 3-generation transactional toolchain rollback.

use std::cell::RefCell;
use std::collections::BTreeMap;

use cranos_runtime::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapAction, BootstrapChain, BootstrapError, BootstrapPersistError,
    BootstrapStage, BootstrapStoreIo, DifferentialCase, DifferentialCorpus, StageProvenance,
    ToolchainBootstrapStore, ToolchainRecord, ToolchainSlot, commit_store_to, restore_store_from,
    verify_bootstrap_equivalence,
};
use sha2::{Digest, Sha256};

fn hash(tag: &str) -> [u8; 32] {
    Sha256::digest(tag.as_bytes()).into()
}

fn recovery_seed() -> StageProvenance {
    StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: hash("factory-seed-rustc-a"),
        parent_compiler_sha256: None,
        linker_sha256: hash("factory-cranos-ld"),
        sysroot_manifest_sha256: hash("factory-sysroot-v1"),
        source_closure_sha256: hash("factory-source-closure-v1"),
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C codegen-units=1 -C debuginfo=0"),
        built_artifact_sha256: hash("factory-app-a"),
        built_kernel_sha256: Some(hash("factory-kernel-a")),
    }
}

fn valid_chain(gen_label: &str, seed_compiler: [u8; 32]) -> BootstrapChain {
    let source = hash(&format!("source-closure-{gen_label}"));
    let linker = hash(&format!("cranos-ld-{gen_label}"));
    let sysroot = hash(&format!("sysroot-{gen_label}"));
    let fixed_compiler = hash(&format!("selfhosted-rustc-{gen_label}"));
    let artifact = hash(&format!("app-artifact-{gen_label}"));
    let kernel = hash(&format!("cranos-kernel-{gen_label}"));
    let ref_rustc = hash("pinned-reference-rustc-1.90");
    let flags = String::from("-C codegen-units=1 -C debuginfo=0 --remap-path-prefix=/src=.");

    let stage_a = StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: seed_compiler,
        parent_compiler_sha256: None,
        linker_sha256: hash("seed-linker"),
        sysroot_manifest_sha256: hash("seed-sysroot"),
        source_closure_sha256: source,
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: flags.clone(),
        built_artifact_sha256: hash(&format!("seed-app-{gen_label}")),
        built_kernel_sha256: Some(hash(&format!("seed-kernel-{gen_label}"))),
    };
    let stage_b = StageProvenance {
        stage: BootstrapStage::StageB,
        compiler_sha256: fixed_compiler,
        parent_compiler_sha256: Some(stage_a.compiler_sha256),
        linker_sha256: linker,
        sysroot_manifest_sha256: sysroot,
        source_closure_sha256: source,
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: flags.clone(),
        built_artifact_sha256: artifact,
        built_kernel_sha256: Some(kernel),
    };
    let stage_c = StageProvenance {
        stage: BootstrapStage::StageC,
        compiler_sha256: fixed_compiler,
        parent_compiler_sha256: Some(stage_b.compiler_sha256),
        linker_sha256: linker,
        sysroot_manifest_sha256: sysroot,
        source_closure_sha256: source,
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: flags,
        built_artifact_sha256: artifact,
        built_kernel_sha256: Some(kernel),
    };
    let differential = DifferentialCorpus {
        reference_rustc_sha256: ref_rustc,
        cases: vec![
            DifferentialCase {
                name: String::from("core_arithmetic_and_simd"),
                reference_rustc_sha256: ref_rustc,
                reference_output_sha256: hash(&format!("diff-arith-{gen_label}")),
                candidate_output_sha256: hash(&format!("diff-arith-{gen_label}")),
                reference_exit_code: 0,
                candidate_exit_code: 0,
            },
            DifferentialCase {
                name: String::from("proc_macro_and_no_std_elf"),
                reference_rustc_sha256: ref_rustc,
                reference_output_sha256: hash(&format!("diff-elf-{gen_label}")),
                candidate_output_sha256: hash(&format!("diff-elf-{gen_label}")),
                reference_exit_code: 0,
                candidate_exit_code: 0,
            },
        ],
    };
    BootstrapChain {
        stage_a,
        stage_b,
        stage_c,
        differential,
    }
}

#[derive(Clone, Debug)]
enum FaultMode {
    None,
    TruncateTo(usize),
    FlipByte(usize),
    FailWriteLeaveOld,
    ReadbackMismatchAfterWrite,
    ReadErrorOnBank(&'static str),
}

struct MockEspIo {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
    fault: RefCell<FaultMode>,
}

impl MockEspIo {
    fn new() -> Self {
        Self {
            banks: RefCell::new(BTreeMap::new()),
            fault: RefCell::new(FaultMode::None),
        }
    }

    fn set_fault(&self, mode: FaultMode) {
        *self.fault.borrow_mut() = mode;
    }

    fn raw_bank(&self, idx: usize) -> Option<Vec<u8>> {
        self.banks.borrow().get(BOOTSTRAP_STORE_BANKS[idx]).cloned()
    }

    fn overwrite_raw(&self, idx: usize, bytes: Vec<u8>) {
        self.banks
            .borrow_mut()
            .insert(String::from(BOOTSTRAP_STORE_BANKS[idx]), bytes);
    }
}

impl BootstrapStoreIo for MockEspIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let mode = self.fault.borrow().clone();
        if let FaultMode::ReadErrorOnBank(bad) = mode
            && bad == path
        {
            return Err(String::from("simulated NVMe media read I/O error"));
        }
        Ok(self.banks.borrow().get(path).cloned())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let mode = self.fault.borrow().clone();
        match mode {
            FaultMode::None | FaultMode::ReadErrorOnBank(_) => {
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data.to_vec());
                Ok(())
            }
            FaultMode::TruncateTo(n) => {
                let len = n.min(data.len());
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data[..len].to_vec());
                Err(String::from("simulated power loss mid-write"))
            }
            FaultMode::FlipByte(idx) => {
                let mut corrupted = data.to_vec();
                if !corrupted.is_empty() {
                    let pos = idx % corrupted.len();
                    corrupted[pos] ^= 0x5A;
                }
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), corrupted);
                Err(String::from("simulated torn sector CRC"))
            }
            FaultMode::FailWriteLeaveOld => Err(String::from("simulated write rejected")),
            FaultMode::ReadbackMismatchAfterWrite => {
                let mut corrupted = data.to_vec();
                if let Some(last) = corrupted.last_mut() {
                    *last ^= 0xFF;
                }
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), corrupted);
                Ok(())
            }
        }
    }
}

#[test]
fn full_abc_reproducible_bootstrap_two_generations_preserves_stable_and_immutable_recovery() {
    let io = MockEspIo::new();
    let seed = recovery_seed();
    let recovery = ToolchainRecord::from_recovery_seed(&seed).expect("valid factory seed");
    let mut store =
        ToolchainBootstrapStore::with_recovery(recovery.clone(), 1_000).expect("init recovery");

    // Recovery is immutable once initialized.
    assert_eq!(
        store.initialize_recovery(recovery.clone(), 1_500),
        Err(BootstrapError::RecoveryImmutable)
    );

    let (mut bank, mut ledger_gen) = commit_store_to(&io, &store, 0, None).expect("commit gen 1");
    store.set_ledger_generation(ledger_gen);
    assert_eq!((bank, ledger_gen), (0, 1));
    assert_eq!(store.active_slot(), ToolchainSlot::Recovery);

    // Generation 1: A -> B -> C reproducible bootstrap, stage, durable commit, and promote.
    let chain1 = valid_chain("gen1", seed.compiler_sha256);
    let (verdict1, _) = store
        .verify_and_stage_candidate(&chain1, 2_000)
        .expect("gen1 A->B->C passes");
    assert_eq!(verdict1.compiler_sha256, chain1.stage_c.compiler_sha256);
    assert_eq!(
        verdict1.built_artifact_sha256,
        chain1.stage_c.built_artifact_sha256
    );
    assert_eq!(verdict1.differential_case_count, 2);
    assert!(store.stable().is_none());
    assert_eq!(store.active_slot(), ToolchainSlot::Recovery);

    // Wrong provenance hash cannot promote Candidate.
    let mut wrong_hash = verdict1.candidate_provenance_hash;
    wrong_hash[0] ^= 0xFF;
    assert!(matches!(
        store.promote_candidate(wrong_hash, 2_500),
        Err(BootstrapError::PromotionHashMismatch { .. })
    ));

    let (promoted1, _) = store
        .promote_candidate(verdict1.candidate_provenance_hash, 3_000)
        .expect("promote gen1");
    let promoted1_clone = promoted1.clone();
    assert_eq!(promoted1_clone.generation, 1);
    assert_eq!(store.active_slot(), ToolchainSlot::Stable);
    assert!(store.candidate().is_none());
    assert!(store.previous_stable().is_none());
    assert_eq!(store.recovery(), Some(&recovery));

    (bank, ledger_gen) =
        commit_store_to(&io, &store, ledger_gen, Some(bank)).expect("commit gen 2");
    store.set_ledger_generation(ledger_gen);

    // Generation 2: bootstrap built using gen1 Stable as Stage A -> promote keeps gen1 as previous_stable + immutable Recovery.
    let chain2 = valid_chain("gen2", promoted1_clone.compiler_sha256);
    let (verdict2, _) = store
        .verify_and_stage_candidate(&chain2, 4_000)
        .expect("gen2 A->B->C passes");
    let (promoted2, _) = store
        .promote_candidate(verdict2.candidate_provenance_hash, 5_000)
        .expect("promote gen2");
    assert_eq!(promoted2.generation, 2);
    assert_eq!(promoted2.compiler_sha256, chain2.stage_c.compiler_sha256);
    assert_eq!(store.previous_stable(), Some(&promoted1_clone));
    assert_eq!(store.recovery(), Some(&recovery));

    (bank, ledger_gen) =
        commit_store_to(&io, &store, ledger_gen, Some(bank)).expect("commit gen 3");
    store.set_ledger_generation(ledger_gen);

    // Restore from ESP banks and verify byte-exact state & receipt chain integrity.
    let restored = restore_store_from(&io);
    assert!(!restored.should_suspend_store());
    assert_eq!(restored.active_bank, Some(bank));
    assert_eq!(restored.store, store);
    assert_eq!(restored.store.toolchain_generation(), 2);
    assert_eq!(restored.store.recovery(), Some(&recovery));
    assert_eq!(restored.store.previous_stable(), Some(&promoted1_clone));
    assert_eq!(
        restored.store.stable().map(|r| r.compiler_sha256),
        Some(chain2.stage_c.compiler_sha256)
    );
}

#[test]
fn poisoned_or_nondeterministic_stage_b_rejected_without_mutating_stable() {
    let seed = recovery_seed();
    let recovery = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(recovery.clone(), 1_000).unwrap();

    // Establish a healthy gen1 Stable toolchain first.
    let good = valid_chain("good-gen1", seed.compiler_sha256);
    let (verdict, _) = store.verify_and_stage_candidate(&good, 2_000).unwrap();
    store
        .promote_candidate(verdict.candidate_provenance_hash, 3_000)
        .unwrap();
    let stable_before = store.stable().cloned().unwrap();

    // 1. Poisoned Stage B compiler (StageB.compiler != StageC.compiler -> trusting-trust / non-determinism).
    let mut poisoned_compiler = valid_chain("poison-compiler", stable_before.compiler_sha256);
    poisoned_compiler.stage_c.compiler_sha256 = hash("backdoored-stage-c-compiler");
    let err = store
        .verify_and_stage_candidate(&poisoned_compiler, 4_000)
        .unwrap_err();
    assert!(
        matches!(err, BootstrapError::CompilerEquivalenceMismatch { .. }),
        "{err:?}"
    );
    assert_eq!(store.stable(), Some(&stable_before));
    assert!(store.candidate().is_none());
    assert_eq!(store.active_slot(), ToolchainSlot::Stable);

    // 2. Poisoned Stage B artifact output (StageB.built_artifact != StageC.built_artifact).
    let mut poisoned_artifact = valid_chain("poison-artifact", stable_before.compiler_sha256);
    poisoned_artifact.stage_c.built_artifact_sha256 = hash("tampered-stage-c-artifact");
    let err = store
        .verify_and_stage_candidate(&poisoned_artifact, 4_100)
        .unwrap_err();
    assert!(
        matches!(err, BootstrapError::ArtifactEquivalenceMismatch { .. }),
        "{err:?}"
    );
    assert_eq!(store.stable(), Some(&stable_before));
    assert!(store.candidate().is_none());

    // 3. Kernel equivalence mismatch between B and C.
    let mut poisoned_kernel = valid_chain("poison-kernel", stable_before.compiler_sha256);
    poisoned_kernel.stage_c.built_kernel_sha256 = Some(hash("tampered-stage-c-kernel"));
    let err = verify_bootstrap_equivalence(&poisoned_kernel).unwrap_err();
    assert!(
        matches!(err, BootstrapError::KernelEquivalenceMismatch { .. }),
        "{err:?}"
    );

    // 4. Broken parent linkage (Stage C not built by Stage B).
    let mut broken_parent = valid_chain("broken-parent", stable_before.compiler_sha256);
    broken_parent.stage_c.parent_compiler_sha256 = Some(hash("rogue-parent"));
    let err = verify_bootstrap_equivalence(&broken_parent).unwrap_err();
    assert!(
        matches!(
            err,
            BootstrapError::BrokenParentLinkage {
                stage: BootstrapStage::StageC,
                ..
            }
        ),
        "{err:?}"
    );

    // 5. Input closure mismatch (different source closure or deterministic flags).
    let mut flags_mismatch = valid_chain("flags-mismatch", stable_before.compiler_sha256);
    flags_mismatch.stage_c.deterministic_flags = String::from("-C opt-level=0");
    let err = verify_bootstrap_equivalence(&flags_mismatch).unwrap_err();
    assert_eq!(
        err,
        BootstrapError::InputClosureMismatch {
            field: "deterministic_flags"
        }
    );

    // Verify failure receipt auditing preserves Stable and Recovery untouched.
    let fail_rcpt = store.record_failed_verification(
        Some(poisoned_compiler.chain_provenance_hash()),
        Some(poisoned_compiler.stage_c.compiler_sha256),
        &BootstrapError::CompilerEquivalenceMismatch {
            stage_b: poisoned_compiler.stage_b.compiler_sha256,
            stage_c: poisoned_compiler.stage_c.compiler_sha256,
        },
        4_500,
    );
    assert_eq!(fail_rcpt.action, BootstrapAction::VerifyCandidateFailed);
    assert!(!fail_rcpt.ok);
    assert_eq!(store.stable(), Some(&stable_before));
    assert_eq!(store.recovery(), Some(&recovery));
    assert_eq!(store.active_slot(), ToolchainSlot::Stable);
    store.verify_integrity().expect("hash chain intact");
}

#[test]
fn differential_mismatch_and_malformed_corpus_fail_closed() {
    let seed = recovery_seed();

    // 1. Output SHA-256 divergence against pinned reference rustc.
    let mut bad_output = valid_chain("diff-bad-out", seed.compiler_sha256);
    bad_output.differential.cases[1].candidate_output_sha256 = hash("wrong-candidate-output");
    let err = verify_bootstrap_equivalence(&bad_output).unwrap_err();
    assert!(
        matches!(
            err,
            BootstrapError::DifferentialMismatch { ref case, .. }
            if case == "proc_macro_and_no_std_elf"
        ),
        "{err:?}"
    );

    // 2. Exit code divergence against pinned reference rustc.
    let mut bad_exit = valid_chain("diff-bad-exit", seed.compiler_sha256);
    bad_exit.differential.cases[0].candidate_exit_code = 1;
    let err = verify_bootstrap_equivalence(&bad_exit).unwrap_err();
    assert!(
        matches!(
            err,
            BootstrapError::DifferentialMismatch {
                reference_exit_code: 0,
                candidate_exit_code: 1,
                ..
            }
        ),
        "{err:?}"
    );

    // 3. Empty corpus rejected.
    let mut empty = valid_chain("diff-empty", seed.compiler_sha256);
    empty.differential.cases.clear();
    assert!(matches!(
        verify_bootstrap_equivalence(&empty),
        Err(BootstrapError::InvalidDifferentialCorpus { .. })
    ));

    // 4. Case reference compiler hash mismatch rejected.
    let mut wrong_ref = valid_chain("diff-wrong-ref", seed.compiler_sha256);
    wrong_ref.differential.cases[0].reference_rustc_sha256 = hash("unpinned-rustc");
    assert!(matches!(
        verify_bootstrap_equivalence(&wrong_ref),
        Err(BootstrapError::ReferenceCompilerMismatch { .. })
    ));

    // 5. Duplicate test case name rejected.
    let mut dup = valid_chain("diff-dup", seed.compiler_sha256);
    dup.differential.cases[1].name = dup.differential.cases[0].name.clone();
    assert!(matches!(
        verify_bootstrap_equivalence(&dup),
        Err(BootstrapError::DuplicateDifferentialCase { .. })
    ));
}

#[test]
fn hundred_simulated_power_loss_and_torn_crc_writes_preserve_stable_and_recovery() {
    let io = MockEspIo::new();
    let seed = recovery_seed();
    let recovery = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(recovery.clone(), 1_000).unwrap();

    // Commit gen 1 (Recovery) and gen 2 (Stable v1) cleanly.
    let (mut active_bank, mut ledger_gen) = commit_store_to(&io, &store, 0, None).unwrap();
    store.set_ledger_generation(ledger_gen);

    let chain1 = valid_chain("powerloss-stable-1", seed.compiler_sha256);
    let (verdict1, _) = store.verify_and_stage_candidate(&chain1, 2_000).unwrap();
    store
        .promote_candidate(verdict1.candidate_provenance_hash, 3_000)
        .unwrap();
    (active_bank, ledger_gen) =
        commit_store_to(&io, &store, ledger_gen, Some(active_bank)).unwrap();
    store.set_ledger_generation(ledger_gen);

    let mut expected_stable = store.stable().cloned().unwrap();

    // Run 100 iterations mixing torn truncations, bit flips, readback mismatches, write errors,
    // and clean promotions across alternating banks.
    for iter in 0..100u64 {
        let mut staged = store.clone();
        let next_chain = valid_chain(&format!("iter-{iter}"), expected_stable.compiler_sha256);
        let (verdict, _) = staged
            .verify_and_stage_candidate(&next_chain, 10_000 + iter * 100)
            .unwrap();
        staged
            .promote_candidate(verdict.candidate_provenance_hash, 10_050 + iter * 100)
            .unwrap();

        let fault = match iter % 5 {
            0 => FaultMode::TruncateTo(((iter * 37) as usize % 512) + 1),
            1 => FaultMode::FlipByte((iter * 19) as usize),
            2 => FaultMode::FailWriteLeaveOld,
            3 => FaultMode::ReadbackMismatchAfterWrite,
            _ => FaultMode::None,
        };
        io.set_fault(fault.clone());

        let commit_res = commit_store_to(&io, &staged, ledger_gen, Some(active_bank));
        io.set_fault(FaultMode::None);

        match fault {
            FaultMode::None => {
                let (new_bank, new_gen) = commit_res.expect("clean commit succeeds");
                assert_eq!(new_bank, 1 - active_bank);
                assert_eq!(new_gen, ledger_gen + 1);
                staged.set_ledger_generation(new_gen);
                store = staged;
                active_bank = new_bank;
                ledger_gen = new_gen;
                expected_stable = store.stable().cloned().unwrap();
            }
            _ => {
                assert!(
                    matches!(commit_res, Err(BootstrapPersistError::AbortedClean(_))),
                    "iter {iter} expected AbortedClean, got {commit_res:?}"
                );
                // Simulated reboot restore MUST recover the intact prior Stable + Recovery.
                let restored = restore_store_from(&io);
                assert!(
                    !restored.should_suspend_store(),
                    "iter {iter}: {restored:?}"
                );
                assert_eq!(restored.active_bank, Some(active_bank));
                assert_eq!(restored.store.ledger_generation(), ledger_gen);
                assert_eq!(restored.store.recovery(), Some(&recovery));
                assert_eq!(restored.store.stable(), Some(&expected_stable));
                assert_eq!(restored.store.active_slot(), ToolchainSlot::Stable);
            }
        }
    }

    // Verify fail-closed suspension when a bank is unreadable or both banks are corrupt.
    io.set_fault(FaultMode::ReadErrorOnBank(BOOTSTRAP_STORE_BANKS[0]));
    let unreadable = restore_store_from(&io);
    assert!(unreadable.should_suspend_store());
    io.set_fault(FaultMode::None);

    let corrupt0 = io.raw_bank(0).unwrap();
    let corrupt1 = io.raw_bank(1).unwrap();
    let mut bad0 = corrupt0;
    bad0[16] ^= 0x80;
    let mut bad1 = corrupt1;
    bad1[16] ^= 0x80;
    io.overwrite_raw(0, bad0);
    io.overwrite_raw(1, bad1);
    let dual_corrupt = restore_store_from(&io);
    assert!(dual_corrupt.should_suspend_store());
    assert_eq!(dual_corrupt.corrupt_banks, 2);
}

#[test]
fn automatic_rollback_from_candidate_to_stable_and_stable_invalidation_to_recovery() {
    let io = MockEspIo::new();
    let seed = recovery_seed();
    let recovery = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(recovery.clone(), 1_000).unwrap();

    let (mut bank, mut ledger_gen) = commit_store_to(&io, &store, 0, None).unwrap();
    store.set_ledger_generation(ledger_gen);

    // Promote Stable gen 1.
    let chain1 = valid_chain("rb-gen1", seed.compiler_sha256);
    let (v1, _) = store.verify_and_stage_candidate(&chain1, 2_000).unwrap();
    store
        .promote_candidate(v1.candidate_provenance_hash, 3_000)
        .unwrap();
    let stable1 = store.stable().cloned().unwrap();
    (bank, ledger_gen) = commit_store_to(&io, &store, ledger_gen, Some(bank)).unwrap();
    store.set_ledger_generation(ledger_gen);

    // Stage Candidate gen 2, then roll back due to runtime regression -> must return to Stable gen 1.
    let chain2 = valid_chain("rb-gen2", stable1.compiler_sha256);
    let (_v2, _) = store.verify_and_stage_candidate(&chain2, 4_000).unwrap();
    assert!(store.candidate().is_some());

    let (slot_after_cand_rb, rcpt1) = store
        .rollback("stage2 candidate failed kernel self-test", 5_000)
        .expect("rollback candidate -> stable");
    assert_eq!(slot_after_cand_rb, ToolchainSlot::Stable);
    assert_eq!(rcpt1.action, BootstrapAction::RollbackToStable);
    assert!(store.candidate().is_none());
    assert_eq!(store.active_slot(), ToolchainSlot::Stable);
    assert_eq!(store.active_record(), Some(&stable1));
    assert_eq!(store.recovery(), Some(&recovery));

    (bank, ledger_gen) = commit_store_to(&io, &store, ledger_gen, Some(bank)).unwrap();
    store.set_ledger_generation(ledger_gen);

    // Now invalidate Stable gen 1 -> must fall back atomically to immutable Recovery!
    let (slot_after_stable_rb, rcpt2) = store
        .rollback("stable toolchain ABI mismatch detected", 6_000)
        .expect("rollback stable -> recovery");
    assert_eq!(slot_after_stable_rb, ToolchainSlot::Recovery);
    assert_eq!(rcpt2.action, BootstrapAction::InvalidateStable);
    assert!(store.stable().is_none());
    assert!(store.candidate().is_none());
    assert_eq!(store.active_slot(), ToolchainSlot::Recovery);
    assert_eq!(store.active_record(), Some(&recovery));

    // Persisting and restoring keeps immutable Recovery active.
    (bank, ledger_gen) = commit_store_to(&io, &store, ledger_gen, Some(bank)).unwrap();
    store.set_ledger_generation(ledger_gen);
    let restored = restore_store_from(&io);
    assert!(!restored.should_suspend_store());
    assert_eq!(restored.active_bank, Some(bank));
    assert_eq!(restored.store.active_slot(), ToolchainSlot::Recovery);
    assert_eq!(restored.store.active_record(), Some(&recovery));

    // Rollback on Recovery is idempotent and preserves Recovery intact.
    let (slot_idem, _) = store.rollback("repeat rollback", 7_000).unwrap();
    assert_eq!(slot_idem, ToolchainSlot::Recovery);
    assert_eq!(store.recovery(), Some(&recovery));
}
