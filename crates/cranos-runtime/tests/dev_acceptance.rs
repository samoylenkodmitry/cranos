use std::cell::RefCell;
use std::collections::BTreeMap;

use cranos_runtime::dev_acceptance::{
    ACCEPTANCE_TASK_COUNT, AcceptanceTaskKind, acceptance_suite_tag, run_acceptance_suite,
};
use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DEV_STORE_BANKS, DevCaller, DevLedger, DevOp, DevStoreIo, NewReceipt,
    commit_ledger_to, persist_ledger_to, restore_ledger_from,
};
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DRIVER_STORE_BANKS, DeviceMatch, DriverCapability, DriverLaunchMode,
    DriverManifest, DriverRegistry, DriverStoreIo, persist_registry_to, restore_registry_from,
};

#[derive(Default)]
struct TornPowerLossStore {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
    cut_next_write: RefCell<Option<usize>>,
}

impl TornPowerLossStore {
    fn inject_torn_write(&self, cut_bytes: usize) {
        *self.cut_next_write.borrow_mut() = Some(cut_bytes);
    }

    fn set_raw_bank(&self, path: &str, bytes: Vec<u8>) {
        self.banks.borrow_mut().insert(String::from(path), bytes);
    }
}

impl DevStoreIo for TornPowerLossStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow().get(name).cloned())
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        if let Some(cut) = self.cut_next_write.borrow_mut().take() {
            let torn = data[..cut.min(data.len())].to_vec();
            self.banks.borrow_mut().insert(String::from(name), torn);
            return Err(format!("simulated power loss at {cut} bytes on {name}"));
        }
        self.banks
            .borrow_mut()
            .insert(String::from(name), data.to_vec());
        Ok(())
    }
}

impl DriverStoreIo for TornPowerLossStore {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(self
            .banks
            .borrow()
            .get(path)
            .map(|b| b[..b.len().min(max_bytes)].to_vec()))
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        if let Some(cut) = self.cut_next_write.borrow_mut().take() {
            let torn = data[..cut.min(data.len())].to_vec();
            self.banks.borrow_mut().insert(String::from(path), torn);
            return Err(format!("simulated driver-store power loss at {cut} bytes"));
        }
        self.banks
            .borrow_mut()
            .insert(String::from(path), data.to_vec());
        Ok(())
    }
}

#[test]
fn track_f_stage5_ten_task_acceptance_suite_passes_offline_without_leaks() {
    let report = run_acceptance_suite();
    assert!(report.all_passed(), "expected 10/10 pass: {report:?}");
    assert_eq!(report.total, ACCEPTANCE_TASK_COUNT);
    assert_eq!(report.passed, ACCEPTANCE_TASK_COUNT);
    assert!(report.chain_verified);
    assert_eq!(report.linux_guest_launches, 0);
    assert_eq!(report.network_calls, 0);
    assert_eq!(report.leaked_grants, 0);
    assert_eq!(report.restored_drivers, 4);
    assert!(report.policy_denials_logged >= 3);
    assert!(report.receipt_count > 30);
    assert_eq!(report.tasks.len(), ACCEPTANCE_TASK_COUNT);

    for (idx, kind) in AcceptanceTaskKind::ALL.iter().enumerate() {
        let task = &report.tasks[idx];
        assert_eq!(task.id, kind.id());
        assert_eq!(task.kind, *kind);
        assert_eq!(task.name, kind.name());
        assert!(task.ok, "task {} failed: {}", task.name, task.detail);
    }

    let json = report.to_json();
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"passed\":10"));
    assert!(json.contains("\"total\":10"));
    assert!(json.contains("\"linux_guest_launches\":0"));
    assert!(json.contains("\"network_calls\":0"));
    assert!(json.contains("\"leaked_grants\":0"));
    assert_eq!(acceptance_suite_tag().len(), 64);
}

#[test]
fn receipt_hash_chain_detects_single_byte_tampering_at_every_offset() {
    let mut ledger = DevLedger::new();
    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    let r1 = ledger.record_receipt(NewReceipt {
        timestamp_ns: 1_000,
        op: DevOp::SourcePatch,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "snap:1",
        input_sha256: None,
        artifact_sha256: Some([0x11; 32]),
        parent_receipt_id: None,
        detail: "patched source",
    });
    let r2 = ledger.record_receipt(NewReceipt {
        timestamp_ns: 2_000,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "sim-sensor",
        input_sha256: Some([0x11; 32]),
        artifact_sha256: Some([0x22; 32]),
        parent_receipt_id: Some(r1.id),
        detail: "tests passed",
    });
    ledger.record_receipt(NewReceipt {
        timestamp_ns: 3_000,
        op: DevOp::DriverInstall,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "sim-sensor",
        input_sha256: Some([0x11; 32]),
        artifact_sha256: Some([0x22; 32]),
        parent_receipt_id: Some(r2.id),
        detail: "installed rev 1",
    });
    assert!(ledger.verify_chain().is_ok());

    let encoded = ledger.encode().unwrap();
    for offset in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[offset] ^= 0x01;
        assert!(
            DevLedger::decode(&tampered).is_err(),
            "single-bit flip at offset {offset} escaped DevLedger::decode"
        );
    }

    // Even if an attacker re-signs CRC32 after modifying one receipt timestamp or hash chain link,
    // verify_chain() fails closed on decode!
    let mut rec_tamper = encoded.clone();
    // Flip a byte deep inside the encoded receipts payload, then recompute CRC32 tail cleanly.
    let tamper_pos = encoded.len() - 40;
    rec_tamper[tamper_pos] ^= 0x80;
    let body_len = rec_tamper.len() - 4;
    let forged_crc = cranos_runtime::block_volume::crc32_ieee(&rec_tamper[..body_len]);
    rec_tamper[body_len..].copy_from_slice(&forged_crc.to_le_bytes());
    assert!(DevLedger::decode(&rec_tamper).is_err());
}

#[test]
fn hundred_simulated_torn_bank_writes_preserve_installed_driver_revisions_across_reboot() {
    let mut store = TornPowerLossStore::default();
    let mut ledger = DevLedger::new();
    let mut ledger_bank = None;
    let mut registry = DriverRegistry::new();
    let mut registry_bank = None;

    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    persist_ledger_to(&store, &mut ledger, &mut ledger_bank).unwrap();

    // Seed initial known-good driver rev 1 in CRNDRV03.
    let mut seed_manifest = DriverManifest {
        name: String::from("sim-persist"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x31; 32]),
        elf_sha256: [0x41; 32],
        device: DeviceMatch::Sim { device_id: 7 },
        capabilities: vec![DriverCapability::SimDevice {
            device_id: 7,
            max_regs: 16,
            allow_write: true,
        }],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::OneShot,
    };
    registry
        .record_trial(&seed_manifest, false, true, None, String::from("seed"))
        .unwrap();
    registry.install(seed_manifest.clone(), false).unwrap();
    let reg_b = persist_registry_to(&mut store, registry_bank, &mut registry).unwrap();
    registry_bank = Some(reg_b);

    for cycle in 0..100usize {
        let good_rev = registry.installed("sim-persist").unwrap().revision;
        let good_ledger_gen = ledger.generation();
        let good_reg_gen = registry.generation();
        let good_head = ledger.chain_head_hash();

        // 1. Torn write during CRNDEV01 commit leaves sibling intact and fails cleanly.
        let mut staged_l = ledger.clone();
        staged_l.record_receipt(NewReceipt {
            timestamp_ns: 50_000 + cycle as u64,
            op: DevOp::BuildSubmit,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: &format!("cycle-{cycle}"),
            input_sha256: None,
            artifact_sha256: Some([(cycle as u8).wrapping_add(5); 32]),
            parent_receipt_id: None,
            detail: "pre-power-loss write",
        });
        let l_len = staged_l.encode().unwrap().len();
        let cut = (cycle * 29) % l_len;
        store.inject_torn_write(cut);
        assert!(
            commit_ledger_to(&store, &staged_l, good_ledger_gen, ledger_bank).is_err(),
            "cycle={cycle}"
        );

        // 2. Torn write during CRNDRV03 driver promotion leaves prior installed revision intact.
        let mut staged_reg = registry.clone();
        let candidate_rev = good_rev + 1;
        let mut next_manifest = seed_manifest.clone();
        next_manifest.revision = candidate_rev;
        next_manifest.rollback_revision = Some(good_rev);
        next_manifest.elf_sha256 = [(candidate_rev as u8).wrapping_add(0x40); 32];
        staged_reg
            .record_trial(&next_manifest, false, true, None, String::from("upgrade"))
            .unwrap();
        staged_reg.install(next_manifest.clone(), false).unwrap();
        let r_len = staged_reg.encode().unwrap().len();
        store.inject_torn_write((cycle * 13) % r_len);
        assert!(
            persist_registry_to(&mut store, registry_bank, &mut staged_reg).is_err(),
            "cycle={cycle}"
        );

        // 3. Cold reboot recovery MUST restore exact last-known-good ledger AND driver revision!
        let recovered_l = restore_ledger_from(&store);
        assert!(!recovered_l.should_suspend_store(), "cycle={cycle}");
        assert_eq!(recovered_l.active_bank, ledger_bank, "cycle={cycle}");
        assert_eq!(
            recovered_l.ledger.generation(),
            good_ledger_gen,
            "cycle={cycle}"
        );
        assert_eq!(
            recovered_l.ledger.chain_head_hash(),
            good_head,
            "cycle={cycle}"
        );
        assert!(recovered_l.ledger.verify_chain().is_ok(), "cycle={cycle}");

        let recovered_r = restore_registry_from(&store);
        assert_eq!(recovered_r.active_bank, registry_bank, "cycle={cycle}");
        assert_eq!(
            recovered_r.registry.generation(),
            good_reg_gen,
            "cycle={cycle}"
        );
        assert_eq!(
            recovered_r
                .registry
                .installed("sim-persist")
                .map(|m| m.revision),
            Some(good_rev),
            "cycle={cycle}"
        );

        // Periodically complete clean upgrades across alternating banks and verify durability.
        if cycle % 10 == 9 {
            ledger.record_receipt(NewReceipt {
                timestamp_ns: 90_000 + cycle as u64,
                op: DevOp::DriverInstall,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: "sim-persist",
                input_sha256: Some([0x31; 32]),
                artifact_sha256: Some(next_manifest.elf_sha256),
                parent_receipt_id: None,
                detail: "clean upgrade commit",
            });
            persist_ledger_to(&store, &mut ledger, &mut ledger_bank).unwrap();

            registry
                .record_trial(&next_manifest, false, true, None, String::from("clean"))
                .unwrap();
            registry.install(next_manifest.clone(), false).unwrap();
            let nb = persist_registry_to(&mut store, registry_bank, &mut registry).unwrap();
            registry_bank = Some(nb);
            seed_manifest = next_manifest;

            let post_clean = restore_registry_from(&store);
            assert_eq!(
                post_clean
                    .registry
                    .installed("sim-persist")
                    .map(|m| m.revision),
                Some(candidate_rev)
            );
        }
    }

    // Dual-bank corruption must never silently reset to default empty state.
    store.set_raw_bank(DEV_STORE_BANKS[0], b"corrupt-0".to_vec());
    store.set_raw_bank(DEV_STORE_BANKS[1], b"corrupt-1".to_vec());
    assert!(restore_ledger_from(&store).should_suspend_store());

    // Confirm valid non-empty driver banks exist after churn.
    assert!(
        DriverStoreIo::read_bank(
            &store,
            DRIVER_STORE_BANKS[registry_bank.unwrap()],
            256 * 1024
        )
        .unwrap()
        .is_some()
    );
}
