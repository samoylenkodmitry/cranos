use std::cell::RefCell;
use std::collections::BTreeMap;

use cranos_runtime::builder::{BuildBackend, Builds};
use cranos_runtime::dev_loop::{
    AutonomyPolicy, AutonomyPolicyPatch, DEV_STORE_BANKS, DevCaller, DevLedger, DevOp,
    DevPersistError, DevStoreIo, MAX_DEV_RECEIPTS, NewReceipt, SourceSnapshotStore,
    commit_ledger_to, compute_receipt_hash, hex_decode_32, hex_encode_32, persist_ledger_to,
    restore_ledger_from, select_published_artifact, validate_snapshot_path,
};

#[derive(Default)]
struct MemDevStore {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
    fail_write_after_bytes: RefCell<Option<usize>>,
    fail_write_after_full_commit: RefCell<bool>,
    fail_read_bank: RefCell<Option<String>>,
    fail_read_bank_once: RefCell<Option<String>>,
    corrupt_written_bank_once: RefCell<bool>,
}

impl MemDevStore {
    fn set_bank(&self, name: &str, data: Vec<u8>) {
        self.banks.borrow_mut().insert(String::from(name), data);
    }

    fn get_bank(&self, name: &str) -> Option<Vec<u8>> {
        self.banks.borrow().get(name).cloned()
    }
}

impl DevStoreIo for MemDevStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        if self.fail_read_bank_once.borrow().as_deref() == Some(name) {
            *self.fail_read_bank_once.borrow_mut() = None;
            return Err(format!("transient readback error on {name}"));
        }
        if self.fail_read_bank.borrow().as_deref() == Some(name) {
            return Err(format!("injected read error on {name}"));
        }
        Ok(self.banks.borrow().get(name).cloned())
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        if let Some(cut) = self.fail_write_after_bytes.borrow_mut().take() {
            let torn = data[..cut.min(data.len())].to_vec();
            self.banks.borrow_mut().insert(String::from(name), torn);
            return Err(format!("simulated power loss after {cut} bytes on {name}"));
        }
        let mut stored = data.to_vec();
        if *self.corrupt_written_bank_once.borrow() {
            *self.corrupt_written_bank_once.borrow_mut() = false;
            if let Some(last) = stored.last_mut() {
                *last ^= 0xFF;
            }
        }
        self.banks.borrow_mut().insert(String::from(name), stored);
        if *self.fail_write_after_full_commit.borrow() {
            *self.fail_write_after_full_commit.borrow_mut() = false;
            return Err(format!("spurious write completion error on {name}"));
        }
        Ok(())
    }
}

#[test]
fn dev_op_parsing_autonomy_policy_and_llm_immutability() {
    assert_eq!(DevOp::ALL.len(), 11);
    for op in DevOp::ALL {
        assert_eq!(DevOp::from_name(op.as_str()), Some(op));
        assert_eq!(DevOp::from_u8(op as u8), Some(op));
    }
    assert_eq!(DevOp::from_name("shell.exec"), None);
    assert_eq!(DevOp::from_u8(0), None);
    assert_eq!(DevOp::from_u8(12), None);

    let mut ledger = DevLedger::new();
    let p = ledger.policy();
    assert_eq!(p, AutonomyPolicy::default());

    // Default policy allows LLM read/build/test/trial/rollback but blocks persistent install & kernel ops.
    assert!(p.authorize(DevCaller::Llm, DevOp::HardwareInspect, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::SourceSearch, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::SourcePatch, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::BuildSubmit, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::BuildStatus, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::TestRun, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::DriverTrial, true).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::Rollback, false).is_ok());
    assert!(p.authorize(DevCaller::Llm, DevOp::DriverInstall, false).is_err());
    assert!(p.authorize(DevCaller::Llm, DevOp::DriverInstall, true).is_err());
    assert!(p.authorize(DevCaller::Llm, DevOp::KernelTrial, false).is_err());
    assert!(p.authorize(DevCaller::Llm, DevOp::KernelPromote, false).is_err());

    // LLM can NEVER mutate user-authorized autonomy policy.
    let err = ledger
        .set_policy(
            DevCaller::Llm,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(err.contains("LLM caller cannot modify"));
    assert_eq!(ledger.policy().revision, 0);
    assert!(!ledger.policy().allow_llm_driver_install);

    // Trusted User enables routine non-PCI driver installs; PCI & boot-critical kernel ops stay blocked.
    let p2 = ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(p2.revision, 1);
    assert!(p2.authorize(DevCaller::Llm, DevOp::DriverInstall, false).is_ok());
    assert!(p2.authorize(DevCaller::Llm, DevOp::DriverInstall, true).is_err());
    assert!(p2.authorize(DevCaller::Llm, DevOp::KernelTrial, false).is_err());
    assert!(p2.authorize(DevCaller::Llm, DevOp::KernelPromote, false).is_err());
    // User caller is authorized for every op (technical trial/health gates enforce safety independently).
    for op in DevOp::ALL {
        assert!(p2.authorize(DevCaller::User, op, true).is_ok());
    }
}

#[test]
fn source_snapshot_store_immutability_hashing_search_and_path_guards() {
    for bad in ["", "/etc/passwd", "../x.rs", "a/../b.rs", "a\\b.rs", ".cmd.sh", "out/a", "target/a", "a b.rs"] {
        assert!(validate_snapshot_path(bad).is_err(), "expected reject for {bad:?}");
    }
    assert!(validate_snapshot_path("src/main.rs").is_ok());
    assert!(validate_snapshot_path("Cargo.toml").is_ok());

    let mut store = SourceSnapshotStore::new();
    let s1 = store
        .create_snapshot(
            None,
            &[(String::from("src/main.rs"), Some(b"fn main() { /* usb_serial */ }\n".to_vec()))],
        )
        .unwrap();
    assert_eq!(s1.id, 1);
    assert_eq!(s1.parent_id, None);

    // Same contents produce identical canonical SHA-256 regardless of insertion order.
    let s2 = store
        .create_snapshot(
            Some(s1.id),
            &[
                (String::from("src/helper.rs"), Some(b"pub fn hi() -> u32 { 42 }\n".to_vec())),
            ],
        )
        .unwrap();
    let s3 = store
        .create_snapshot(
            None,
            &[
                (String::from("src/helper.rs"), Some(b"pub fn hi() -> u32 { 42 }\n".to_vec())),
                (String::from("src/main.rs"), Some(b"fn main() { /* usb_serial */ }\n".to_vec())),
            ],
        )
        .unwrap();
    assert_eq!(s2.sha256, s3.sha256);
    assert_eq!(hex_decode_32(&hex_encode_32(&s2.sha256)).unwrap(), s2.sha256);

    // Deleting a file yields a distinct immutable revision while preserving parent s2 intact.
    let s4 = store
        .create_snapshot(Some(s2.id), &[(String::from("src/helper.rs"), None)])
        .unwrap();
    assert_eq!(s4.sha256, s1.sha256);
    assert_eq!(store.get(s2.id).unwrap().files.len(), 2);

    // Search locates case-insensitive matches in the targeted snapshot and never silently falls
    // back to latest when an explicit unknown snapshot_id is requested.
    let hits = store.search("USB_SERIAL", Some(s2.id), 10);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, "src/main.rs");
    assert_eq!(hits[0].line, 1);
    assert!(store.search("USB_SERIAL", Some(999), 10).is_empty());

    // Unknown parent or empty resulting snapshot fails closed.
    assert!(store.create_snapshot(Some(999), &[(String::from("a.rs"), Some(b"x".to_vec()))]).is_err());
    assert!(store.create_snapshot(Some(s1.id), &[(String::from("src/main.rs"), None)]).is_err());

    // File/directory ancestor collisions fail closed (both adjacent and non-adjacent sorted keys),
    // while an atomic file-to-directory replacement deleting the old file succeeds.
    assert!(
        store
            .create_snapshot(
                None,
                &[
                    (String::from("code"), Some(b"file".to_vec())),
                    (String::from("code/lib.rs"), Some(b"pub fn x(){}".to_vec())),
                ],
            )
            .is_err()
    );
    assert!(
        store
            .create_snapshot(
                None,
                &[
                    (String::from("code"), Some(b"file".to_vec())),
                    (String::from("code-extra.rs"), Some(b"fn e(){}".to_vec())),
                    (String::from("code/lib.rs"), Some(b"pub fn x(){}".to_vec())),
                ],
            )
            .is_err()
    );
    let s_file = store
        .create_snapshot(
            None,
            &[(String::from("code"), Some(b"file".to_vec()))],
        )
        .unwrap();
    let s_dir = store
        .create_snapshot(
            Some(s_file.id),
            &[
                (String::from("code"), None),
                (String::from("code/lib.rs"), Some(b"pub fn x(){}".to_vec())),
            ],
        )
        .unwrap();
    assert_eq!(s_dir.files.len(), 1);
    assert!(s_dir.files.contains_key("code/lib.rs"));
}

#[test]
fn hash_chained_receipt_ledger_detects_tampering_and_survives_ring_eviction() {
    let mut ledger = DevLedger::new();
    let elf_sha = [0x42u8; 32];
    let src_sha = [0x11u8; 32];

    let r1 = ledger.record_receipt(NewReceipt {
        timestamp_ns: 1_000,
        op: DevOp::SourcePatch,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "snap:1",
        input_sha256: None,
        artifact_sha256: Some(src_sha),
        parent_receipt_id: None,
        detail: "created immutable snapshot\nwith newline sanitized",
    });
    assert!(!r1.detail.contains('\n'));
    assert_eq!(r1.prev_hash, [0u8; 32]);
    assert_eq!(r1.entry_hash, compute_receipt_hash(&r1));

    let r2 = ledger.record_receipt(NewReceipt {
        timestamp_ns: 2_000,
        op: DevOp::DriverTrial,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "native-sim",
        input_sha256: Some(src_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(r1.id),
        detail: "passed isolated trial",
    });
    assert_eq!(r2.prev_hash, r1.entry_hash);
    assert_eq!(
        ledger.latest_passing_driver_trial("native-sim", elf_sha, Some(src_sha)),
        Some(r2.id)
    );
    assert_eq!(
        ledger.latest_passing_driver_trial("native-sim", elf_sha, None),
        None
    );
    assert_eq!(
        ledger.latest_passing_driver_trial("native-sim", elf_sha, Some([0x22u8; 32])),
        None
    );
    assert_eq!(
        ledger.latest_passing_driver_trial("native-sim", [0x99u8; 32], Some(src_sha)),
        None
    );
    assert!(ledger.verify_chain().is_ok());

    // Tampering with even one byte of encoded envelope breaks CRC32 / decode.
    let encoded = ledger.encode().unwrap();
    let decoded = DevLedger::decode(&encoded).unwrap();
    assert_eq!(decoded, ledger);
    let mut bit_flipped = encoded.clone();
    bit_flipped[24] ^= 0x01;
    assert!(DevLedger::decode(&bit_flipped).is_err());

    // Push past MAX_DEV_RECEIPTS and verify chain continuity from advancing anchor.
    for i in 0..(MAX_DEV_RECEIPTS + 25) {
        ledger.record_receipt(NewReceipt {
            timestamp_ns: 10_000 + i as u64,
            op: DevOp::HardwareInspect,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "hw",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: "inspect",
        });
    }
    assert_eq!(ledger.receipts().len(), MAX_DEV_RECEIPTS);
    assert!(ledger.chain_anchor_id() > 0);
    assert_ne!(ledger.chain_anchor_hash(), [0u8; 32]);
    assert!(ledger.verify_chain().is_ok());
    let rt = DevLedger::decode(&ledger.encode().unwrap()).unwrap();
    assert_eq!(rt.chain_head_hash(), ledger.chain_head_hash());
}

#[test]
fn two_bank_dev_ledger_recovers_across_120_simulated_power_loss_interrupted_writes() {
    let store = MemDevStore::default();
    let mut ledger = DevLedger::new();
    let mut active_bank = None;

    // Seed initial committed bank 0 (generation 1).
    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    ledger.record_receipt(NewReceipt {
        timestamp_ns: 100,
        op: DevOp::HardwareInspect,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "boot",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: "seed",
    });
    assert_eq!(persist_ledger_to(&store, &mut ledger, &mut active_bank).unwrap(), 0);
    assert_eq!(ledger.generation(), 1);

    // Run 120 simulated power-loss interrupted writes across rotating generations and cut points
    // (0 bytes, header cuts, mid-receipt cuts, CRC tail cuts, and readback corruption).
    for case in 0..120usize {
        let last_good_gen = ledger.generation();
        let last_good_head = ledger.chain_head_hash();
        let last_good_policy = ledger.policy();
        let last_good_bank = active_bank.unwrap();

        let mut interrupted = ledger.clone();
        interrupted.record_receipt(NewReceipt {
            timestamp_ns: 10_000 + case as u64,
            op: DevOp::SourcePatch,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: &format!("powerloss-{case}"),
            input_sha256: None,
            artifact_sha256: Some([case as u8; 32]),
            parent_receipt_id: None,
            detail: "attempting commit before power cut",
        });

        let mut try_bank = active_bank;
        if case % 10 == 9 {
            *store.corrupt_written_bank_once.borrow_mut() = true;
            // Silent bit-flip on write: readback detects mismatch and active bank stays authoritative.
            assert!(persist_ledger_to(&store, &mut interrupted, &mut try_bank).is_err());
        } else {
            let cut = (case * 17) % 600;
            *store.fail_write_after_bytes.borrow_mut() = Some(cut);
            assert!(persist_ledger_to(&store, &mut interrupted, &mut try_bank).is_err());
        }

        // Reboot recovery must restore the EXACT last-known-good generation with valid chain.
        let restored = restore_ledger_from(&store);
        assert_eq!(restored.active_bank, Some(last_good_bank), "case={case}");
        assert_eq!(restored.ledger.generation(), last_good_gen, "case={case}");
        assert_eq!(restored.ledger.chain_head_hash(), last_good_head, "case={case}");
        assert_eq!(restored.ledger.policy(), last_good_policy, "case={case}");
        assert!(restored.ledger.verify_chain().is_ok(), "case={case}");

        // Every 6th case, complete a clean commit on the opposite bank and verify generation advances.
        if case % 6 == 0 {
            ledger.record_receipt(NewReceipt {
                timestamp_ns: 20_000 + case as u64,
                op: DevOp::BuildSubmit,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: &format!("clean-{case}"),
                input_sha256: Some([case as u8; 32]),
                artifact_sha256: Some([(case as u8).wrapping_add(1); 32]),
                parent_receipt_id: None,
                detail: "clean commit after recovery",
            });
            let new_bank = persist_ledger_to(&store, &mut ledger, &mut active_bank).unwrap();
            assert_eq!(new_bank, 1 - last_good_bank);
            assert_eq!(ledger.generation(), last_good_gen + 1);
            let after_clean = restore_ledger_from(&store);
            assert_eq!(after_clean.active_bank, Some(new_bank));
            assert_eq!(after_clean.ledger.generation(), ledger.generation());
            assert_eq!(after_clean.ledger.chain_head_hash(), ledger.chain_head_hash());
        }
    }

    // Preflight refuses overwriting an unreadable bank or a newer generation bank.
    let target_name = DEV_STORE_BANKS[1 - active_bank.unwrap()];
    *store.fail_read_bank.borrow_mut() = Some(String::from(target_name));
    assert!(persist_ledger_to(&store, &mut ledger, &mut active_bank).is_err());
    *store.fail_read_bank.borrow_mut() = None;

    let mut newer = ledger.clone();
    let mut newer_bank = active_bank;
    persist_ledger_to(&store, &mut newer, &mut newer_bank).unwrap();
    let stale_bytes = store.get_bank(target_name).unwrap();
    store.set_bank(target_name, stale_bytes);
    assert!(matches!(
        persist_ledger_to(&store, &mut ledger, &mut active_bank),
        Err(DevPersistError::AbortedClean(_))
    ));
}

#[test]
fn durable_commit_reconciles_ambiguous_readback_and_rejects_non_elf_builds() {
    let store = MemDevStore::default();
    let mut ledger = DevLedger::new();
    let mut active_bank = None;
    ledger.record_receipt(NewReceipt {
        timestamp_ns: 1,
        op: DevOp::HardwareInspect,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "seed",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: "seed",
    });
    assert_eq!(persist_ledger_to(&store, &mut ledger, &mut active_bank).unwrap(), 0);
    assert_eq!(ledger.generation(), 1);

    // 1. Write lands complete gen=2 on bank 1, then initial readback fails transiently once ->
    //    reconciliation re-reads bank 1, confirms exact match, and treats gen=2 as COMMITTED!
    let mut staged = ledger.clone();
    staged
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    let target1 = DEV_STORE_BANKS[1];
    // Preflight reads bank 1 (absent), write succeeds, first readback fails -> reconciliation
    // re-reads bank 1 and finds exact match.
    let mut staged_after_write = staged.clone();
    staged_after_write.set_generation(2);
    *store.fail_write_after_full_commit.borrow_mut() = true;
    let (bank_a, gen_a) =
        commit_ledger_to(&store, &staged, ledger.generation(), active_bank).unwrap();
    assert_eq!((bank_a, gen_a), (1, 2));
    staged.set_generation(gen_a);
    ledger = staged;
    active_bank = Some(bank_a);
    assert!(ledger.policy().allow_llm_driver_install);

    // 1b. Write succeeds on bank 0, initial readback fails transiently once -> reconciliation
    //     re-reads bank 0, finds exact match, and treats gen=3 as COMMITTED!
    let mut staged_rb = ledger.clone();
    staged_rb.record_receipt(NewReceipt {
        timestamp_ns: 2,
        op: DevOp::HardwareInspect,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "readback-reconcile",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: "transient readback glitch",
    });
    struct TransientReadbackIo<'a> {
        inner: &'a MemDevStore,
        writes: RefCell<usize>,
        failed_once: RefCell<bool>,
        target: &'a str,
    }
    impl DevStoreIo for TransientReadbackIo<'_> {
        fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
            if *self.writes.borrow() > 0 && name == self.target && !*self.failed_once.borrow() {
                *self.failed_once.borrow_mut() = true;
                return Err(String::from("transient readback error"));
            }
            self.inner.read_bank(name)
        }
        fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
            *self.writes.borrow_mut() += 1;
            self.inner.write_bank(name, data)
        }
    }
    let tr_io = TransientReadbackIo {
        inner: &store,
        writes: RefCell::new(0),
        failed_once: RefCell::new(false),
        target: DEV_STORE_BANKS[0],
    };
    let (bank_b, gen_b) =
        commit_ledger_to(&tr_io, &staged_rb, ledger.generation(), active_bank).unwrap();
    assert_eq!((bank_b, gen_b), (0, 3));
    assert!(*tr_io.failed_once.borrow());
    staged_rb.set_generation(gen_b);
    ledger = staged_rb;
    active_bank = Some(bank_b);

    // 2. Write fails leaving torn bank 1 while prior bank 0 is intact -> AbortedClean!
    let mut staged_abort = ledger.clone();
    staged_abort
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_kernel_trial: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    *store.fail_write_after_bytes.borrow_mut() = Some(20);
    let err_abort = commit_ledger_to(&store, &staged_abort, ledger.generation(), active_bank)
        .unwrap_err();
    assert!(matches!(err_abort, DevPersistError::AbortedClean(_)), "{err_abort:?}");
    assert!(!ledger.policy().allow_llm_kernel_trial);

    // 3. Write lands on bank 1 AND bank 1 becomes permanently unreadable during readback +
    //    reconciliation -> Ambiguous (caller MUST mark store unavailable)!
    let target_ambig = DEV_STORE_BANKS[1];
    let mut staged_ambig = ledger.clone();
    staged_ambig
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_kernel_promote: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    // Make preflight succeed on bank 1, then inject read failure after write via custom Io wrapper.
    struct AmbiguousIo<'a> {
        inner: &'a MemDevStore,
        writes: RefCell<usize>,
        target: &'a str,
    }
    impl DevStoreIo for AmbiguousIo<'_> {
        fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
            if *self.writes.borrow() > 0 && name == self.target {
                return Err(String::from("media offline after write"));
            }
            self.inner.read_bank(name)
        }
        fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
            *self.writes.borrow_mut() += 1;
            self.inner.write_bank(name, data)
        }
    }
    let ambig_io = AmbiguousIo {
        inner: &store,
        writes: RefCell::new(0),
        target: target_ambig,
    };
    let err_ambig = commit_ledger_to(&ambig_io, &staged_ambig, ledger.generation(), active_bank)
        .unwrap_err();
    assert!(matches!(err_ambig, DevPersistError::Ambiguous(_)), "{err_ambig:?}");
    let _ = target1;

    // 3b. `verify_chain` rejects strict consecutive ID gaps, next_receipt_id mismatch, and
    //     non-zero anchor hash when chain_anchor_id == 0.
    let mut raw_gap = ledger.encode().unwrap();
    // Header layout: magic(8) ver(4) gen(8) next_id(8 @ 20..28) anchor_id(8 @ 28..36) anchor_hash(32 @ 36..68).
    // Bump next_receipt_id by +1 and re-sign CRC32 -> decode MUST fail verify_chain!
    let bumped_next = u64::from_le_bytes(raw_gap[20..28].try_into().unwrap()) + 1;
    raw_gap[20..28].copy_from_slice(&bumped_next.to_le_bytes());
    let body_len = raw_gap.len() - 4;
    let crc = cranos_runtime::block_volume::crc32_ieee(&raw_gap[..body_len]);
    raw_gap[body_len..].copy_from_slice(&crc.to_le_bytes());
    assert!(DevLedger::decode(&raw_gap).is_err());

    let empty_raw = DevLedger::new().encode().unwrap();
    let mut bad_anchor = empty_raw.clone();
    bad_anchor[36] = 0xAA;
    let bl = bad_anchor.len() - 4;
    let crc2 = cranos_runtime::block_volume::crc32_ieee(&bad_anchor[..bl]);
    bad_anchor[bl..].copy_from_slice(&crc2.to_le_bytes());
    assert!(DevLedger::decode(&bad_anchor).is_err());

    // 4. `restore_ledger_from` + `should_suspend_store()` boot policy recovery matrix:
    //    - Fresh empty media -> healthy (`should_suspend_store == false`)
    //    - Valid bank + torn corrupt sibling -> healthy (`should_suspend_store == false`)
    //    - Readable gen-1 grant + I/O error on gen-2 revocation bank -> SUSPENDED!
    //    - Both existing banks corrupt (no valid bank) -> SUSPENDED!
    let empty_store = MemDevStore::default();
    let restored_empty = restore_ledger_from(&empty_store);
    assert_eq!(restored_empty.active_bank, None);
    assert!(!restored_empty.should_suspend_store());

    let torn_sibling = MemDevStore::default();
    let mut g1 = DevLedger::new();
    let mut b_g1 = None;
    g1.set_policy(
        DevCaller::User,
        AutonomyPolicyPatch {
            allow_llm_driver_install: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    persist_ledger_to(&torn_sibling, &mut g1, &mut b_g1).unwrap();
    torn_sibling.set_bank(DEV_STORE_BANKS[1], b"torn-half-write".to_vec());
    let restored_torn = restore_ledger_from(&torn_sibling);
    assert_eq!(restored_torn.active_bank, Some(0));
    assert_eq!(restored_torn.corrupt_banks, 1);
    assert!(!restored_torn.should_suspend_store());

    // Readable gen-1 grant on bank 0 + unresolved I/O error on bank 1 (gen-2 revocation).
    let io_err_sibling = MemDevStore::default();
    io_err_sibling.set_bank(DEV_STORE_BANKS[0], torn_sibling.get_bank(DEV_STORE_BANKS[0]).unwrap());
    *io_err_sibling.fail_read_bank.borrow_mut() = Some(String::from(DEV_STORE_BANKS[1]));
    let restored_io_err = restore_ledger_from(&io_err_sibling);
    assert_eq!(restored_io_err.active_bank, Some(0));
    assert_eq!(restored_io_err.unreadable_banks, 1);
    assert!(restored_io_err.should_suspend_store());

    // Both existing banks corrupt -> must suspend rather than restoring default policy.
    let both_corrupt = MemDevStore::default();
    both_corrupt.set_bank(DEV_STORE_BANKS[0], b"corrupt-0".to_vec());
    both_corrupt.set_bank(DEV_STORE_BANKS[1], b"corrupt-1".to_vec());
    let restored_corrupt = restore_ledger_from(&both_corrupt);
    assert_eq!(restored_corrupt.active_bank, None);
    assert_eq!(restored_corrupt.corrupt_banks, 2);
    assert!(restored_corrupt.should_suspend_store());

    // 5. Text/log-only builds dropped by `Builds::publish_with_backend` MUST fail closed in
    //    `select_published_artifact`, while a real published ELF succeeds with exact SHA-256.
    let mut builds = Builds::new();
    let log_only_id = builds.begin();
    builds
        .publish_with_backend(
            log_only_id,
            BuildBackend::NativeProcess,
            vec![(String::from("build.log"), b"all good, no elf".to_vec())],
            None,
        )
        .unwrap();
    assert!(select_published_artifact(&builds, log_only_id, None).is_err());

    let elf_id = builds.begin();
    let fake_elf = b"\x7fELF\x02\x01\x01\x00hello".to_vec();
    builds
        .publish_with_backend(
            elf_id,
            BuildBackend::NativeProcess,
            vec![
                (String::from("notes.txt"), b"ignored text".to_vec()),
                (String::from("app.elf"), fake_elf.clone()),
            ],
            None,
        )
        .unwrap();
    let (name, digest) = select_published_artifact(&builds, elf_id, None).unwrap();
    assert_eq!(name, "app.elf");
    let expected: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&fake_elf).into();
    assert_eq!(digest, expected);
}
