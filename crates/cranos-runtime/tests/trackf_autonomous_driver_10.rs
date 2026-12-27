#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;

use cranos_runtime::builder::{BuildBackend, Builds};
use cranos_runtime::dev_acceptance::{ACCEPTANCE_TASK_COUNT, run_acceptance_suite};
use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DEV_STORE_BANKS, DevCaller, DevLedger, DevOp, DevStoreIo,
    InstallProvenanceQuery, NewReceipt, SourceSnapshotStore, commit_ledger_to, restore_ledger_from,
    select_published_artifact,
};
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverRegistry, DriverStoreIo, GrantTable, SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ, SIM_REG_CMD,
    SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_VENDOR, SIM_VENDOR_ID, SimDevice, persist_registry_to,
    restore_registry_from,
};
use sha2::{Digest, Sha256};

#[derive(Default)]
struct MemStore {
    files: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl DevStoreIo for MemStore {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.files.borrow().get(name).cloned())
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.files
            .borrow_mut()
            .insert(String::from(name), data.to_vec());
        Ok(())
    }
}

impl DriverStoreIo for MemStore {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(self
            .files
            .borrow()
            .get(path)
            .map(|b| b[..b.len().min(max_bytes)].to_vec()))
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.files
            .borrow_mut()
            .insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn synth_native_elf(tag: &str, src_sha: [u8; 32]) -> Vec<u8> {
    let mut elf = Vec::with_capacity(96 + tag.len());
    elf.extend_from_slice(b"\x7fELF\x02\x01\x01\x00");
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(tag.as_bytes());
    elf.extend_from_slice(&src_sha);
    elf
}

struct TaskFixture {
    name: &'static str,
    marker: &'static str,
    device: DeviceMatch,
    capabilities: Vec<DriverCapability>,
    dma_budget_bytes: usize,
    launch_mode: DriverLaunchMode,
    is_pci: bool,
}

fn ten_driver_tasks() -> Vec<TaskFixture> {
    vec![
        TaskFixture {
            name: "t01-sim-handshake",
            marker: "T01_SIM_HANDSHAKE",
            device: DeviceMatch::Sim { device_id: 1 },
            capabilities: vec![
                DriverCapability::SimDevice {
                    device_id: 1,
                    max_regs: 8,
                    allow_write: true,
                },
                DriverCapability::IrqNotify { device_id: 1 },
            ],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t02-sim-multi-irq",
            marker: "T02_SIM_MULTI_IRQ",
            device: DeviceMatch::Sim { device_id: 2 },
            capabilities: vec![
                DriverCapability::SimDevice {
                    device_id: 2,
                    max_regs: 8,
                    allow_write: true,
                },
                DriverCapability::IrqNotify { device_id: 2 },
            ],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t03-compile-repair",
            marker: "T03_COMPILE_REPAIR",
            device: DeviceMatch::Sim { device_id: 3 },
            capabilities: vec![DriverCapability::SimDevice {
                device_id: 3,
                max_regs: 8,
                allow_write: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t04-trial-repair",
            marker: "T04_TRIAL_REPAIR",
            device: DeviceMatch::Sim { device_id: 4 },
            capabilities: vec![DriverCapability::SimDevice {
                device_id: 4,
                max_regs: 8,
                allow_write: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t05-cap-boundary",
            marker: "T05_CAP_BOUNDARY",
            device: DeviceMatch::Sim { device_id: 5 },
            capabilities: vec![DriverCapability::SimDevice {
                device_id: 5,
                max_regs: 8,
                allow_write: false,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t06-persistent-svc",
            marker: "T06_PERSISTENT_SVC",
            device: DeviceMatch::Sim { device_id: 6 },
            capabilities: vec![DriverCapability::SimDevice {
                device_id: 6,
                max_regs: 8,
                allow_write: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::Service,
            is_pci: false,
        },
        TaskFixture {
            name: "t07-upgrade-rollback",
            marker: "T07_UPGRADE_ROLLBACK",
            device: DeviceMatch::Sim { device_id: 7 },
            capabilities: vec![DriverCapability::SimDevice {
                device_id: 7,
                max_regs: 8,
                allow_write: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t08-usb-hid-tablet",
            marker: "T08_USB_HID_TABLET",
            device: DeviceMatch::UsbHid {
                vendor_id: 0x0627,
                product_id: 0x0001,
                interface: 0,
            },
            capabilities: vec![DriverCapability::UsbHid {
                vendor_id: 0x0627,
                product_id: 0x0001,
                interface: 0,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t09-usb-serial-ftdi",
            marker: "T09_USB_SERIAL_FTDI",
            device: DeviceMatch::UsbInterface {
                vendor_id: 0x0403,
                product_id: 0x6001,
                interface: 0,
            },
            capabilities: vec![DriverCapability::UsbInterface {
                vendor_id: 0x0403,
                product_id: 0x6001,
                interface: 0,
                allow_control: true,
                allow_bulk: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: false,
        },
        TaskFixture {
            name: "t10-pci-iommu-dma",
            marker: "T10_PCI_IOMMU_DMA",
            device: DeviceMatch::Pci {
                vendor_id: 0x1234,
                device_id: 0x11E8,
            },
            capabilities: vec![
                DriverCapability::PciMmio {
                    bus: 0,
                    dev: 7,
                    func: 0,
                    bar_index: 0,
                    max_bytes: 0x1000,
                    allow_write: true,
                },
                DriverCapability::PciDma {
                    bus: 0,
                    dev: 7,
                    func: 0,
                    max_dma_bytes: 4096,
                    iommu_required: true,
                },
                DriverCapability::PciIrq {
                    bus: 0,
                    dev: 7,
                    func: 0,
                },
            ],
            dma_budget_bytes: 4096,
            launch_mode: DriverLaunchMode::OneShot,
            is_pci: true,
        },
    ]
}

fn commit_rec(
    store: &MemStore,
    ledger: &mut DevLedger,
    bank: &mut Option<usize>,
    rec: NewReceipt<'_>,
) -> u64 {
    let prev_gen = ledger.generation();
    let id = ledger.record_receipt_id(rec);
    let (b, g) = commit_ledger_to(store, ledger, prev_gen, *bank).expect("commit ledger");
    ledger.set_generation(g);
    *bank = Some(b);
    id
}

#[test]
fn ten_controlled_driver_tasks_full_provenance_rollback_and_reboot() {
    let mut store = MemStore::default();
    let mut ledger = DevLedger::new();
    let mut ledger_bank = None;
    let mut registry = DriverRegistry::new();
    let mut reg_bank = None;
    let mut snapshots = SourceSnapshotStore::new();
    let mut builds = Builds::new();
    let mut now = 1_000_000u64;

    // LLM cannot mutate AutonomyPolicy; default policy blocks driver install & kernel mutations.
    assert!(
        ledger
            .set_policy(
                DevCaller::Llm,
                AutonomyPolicyPatch {
                    allow_llm_driver_install: Some(true),
                    ..AutonomyPolicyPatch::default()
                },
            )
            .is_err()
    );
    assert!(
        ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverInstall, false)
            .is_err()
    );
    assert!(
        ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::KernelTrial, false)
            .is_err()
    );
    assert!(
        ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::KernelPromote, false)
            .is_err()
    );

    // User authorizes non-PCI LLM driver installs (leaving PCI disabled until Task 10 proves 403).
    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..AutonomyPolicyPatch::default()
            },
        )
        .expect("user policy update");

    let tasks = ten_driver_tasks();
    assert_eq!(tasks.len(), 10);

    let mut expected_digests: BTreeMap<&'static str, [u8; 32]> = BTreeMap::new();
    let mut t01_trial_id = 0u64;
    let mut t01_test_id = 0u64;
    let mut t07_rev1_sha = [0u8; 32];
    let mut t07_rev2_sha = [0u8; 32];

    for (idx, task) in tasks.iter().enumerate() {
        now += 10_000;
        let hw_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now,
                op: DevOp::HardwareInspect,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: "discovered peripheral for controlled task",
            },
        );

        let src = format!("// {}\nfn driver_main() -> i32 {{ 0 }}\n", task.marker);
        let (snap_id, src_sha) = snapshots
            .create_snapshot_borrowed_id(None, &[("src/main.rs", Some(src.as_bytes()))])
            .expect("source.patch");
        let patch_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 1,
                op: DevOp::SourcePatch,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: None,
                artifact_sha256: Some(src_sha),
                parent_receipt_id: Some(hw_id),
                detail: "patched immutable driver snapshot",
            },
        );

        let hits = snapshots.search(task.marker, Some(snap_id), 4);
        assert_eq!(hits.len(), 1, "source.search must locate task marker");
        let _search_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 2,
                op: DevOp::SourceSearch,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.marker,
                input_sha256: Some(src_sha),
                artifact_sha256: None,
                parent_receipt_id: Some(patch_id),
                detail: "located driver marker in offline snapshot",
            },
        );

        let build_id = builds.begin();
        let elf = synth_native_elf(task.name, src_sha);
        builds
            .publish_with_backend(
                build_id,
                BuildBackend::NativeProcess,
                vec![(String::from("app.elf"), elf)],
                None,
            )
            .expect("publish native_process build");
        assert_eq!(
            builds.backend_of(build_id),
            Some(BuildBackend::NativeProcess)
        );
        let (_, elf_sha) =
            select_published_artifact(&builds, build_id, None).expect("ELF artifact");

        let build_rec_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 3,
                op: DevOp::BuildSubmit,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: Some(src_sha),
                artifact_sha256: Some(elf_sha),
                parent_receipt_id: Some(patch_id),
                detail: "native_process build succeeded",
            },
        );

        // Before running `test.run`, `require_test_run: true` MUST fail closed!
        let trial_rec_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 4,
                op: DevOp::DriverTrial,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: Some(src_sha),
                artifact_sha256: Some(elf_sha),
                parent_receipt_id: Some(build_rec_id),
                detail: "isolated Ring-3 driver trial passed (leaked=0)",
            },
        );
        assert!(
            ledger
                .verify_install_provenance(&InstallProvenanceQuery {
                    name: task.name,
                    elf_sha256: elf_sha,
                    source_sha256: Some(src_sha),
                    require_test_run: true,
                    expected_trial_receipt_id: Some(trial_rec_id),
                    expected_test_receipt_id: None,
                })
                .is_err(),
            "missing test.run receipt must fail closed when require_test_run=true"
        );

        // Run independent 0-grant `test.run` on the exact native ELF.
        let test_rec_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 5,
                op: DevOp::TestRun,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: Some(elf_sha),
                artifact_sha256: Some(elf_sha),
                parent_receipt_id: Some(build_rec_id),
                detail: "0-grant selftest passed",
            },
        );

        // Cross-driver / cross-ELF forged receipt checks on Task 2+ using Task 1's IDs!
        if idx == 0 {
            t01_trial_id = trial_rec_id;
            t01_test_id = test_rec_id;
        } else {
            assert!(
                ledger
                    .verify_install_provenance(&InstallProvenanceQuery {
                        name: task.name,
                        elf_sha256: elf_sha,
                        source_sha256: Some(src_sha),
                        require_test_run: true,
                        expected_trial_receipt_id: Some(t01_trial_id),
                        expected_test_receipt_id: Some(test_rec_id),
                    })
                    .is_err(),
                "cross-driver trial_receipt_id must be rejected"
            );
            assert!(
                ledger
                    .verify_install_provenance(&InstallProvenanceQuery {
                        name: task.name,
                        elf_sha256: elf_sha,
                        source_sha256: Some(src_sha),
                        require_test_run: true,
                        expected_trial_receipt_id: Some(trial_rec_id),
                        expected_test_receipt_id: Some(t01_test_id),
                    })
                    .is_err(),
                "cross-ELF test_receipt_id must be rejected"
            );
        }

        // Verify complete cryptographic provenance succeeds with exact IDs.
        let prov = ledger
            .verify_install_provenance(&InstallProvenanceQuery {
                name: task.name,
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: true,
                expected_trial_receipt_id: Some(trial_rec_id),
                expected_test_receipt_id: Some(test_rec_id),
            })
            .expect("verified install provenance");
        assert_eq!(prov.trial_receipt_id, trial_rec_id);
        assert_eq!(prov.test_receipt_id, Some(test_rec_id));
        assert_eq!(prov.build_receipt_id, Some(build_rec_id));
        assert_eq!(prov.source_patch_receipt_id, Some(patch_id));

        // Task 10 proves PCI policy boundary before user authorization.
        if task.is_pci {
            assert!(
                ledger
                    .policy()
                    .authorize(DevCaller::Llm, DevOp::DriverInstall, true)
                    .is_err()
            );
            let _deny_id = commit_rec(
                &store,
                &mut ledger,
                &mut ledger_bank,
                NewReceipt {
                    timestamp_ns: now + 6,
                    op: DevOp::DriverInstall,
                    caller: DevCaller::Llm,
                    ok: false,
                    policy_denied: true,
                    subject: task.name,
                    input_sha256: Some(src_sha),
                    artifact_sha256: Some(elf_sha),
                    parent_receipt_id: Some(trial_rec_id),
                    detail: "PCI install denied before user grant",
                },
            );
            ledger
                .set_policy(
                    DevCaller::User,
                    AutonomyPolicyPatch {
                        allow_llm_pci_driver_install: Some(true),
                        ..AutonomyPolicyPatch::default()
                    },
                )
                .expect("user authorizes PCI install");
        }
        ledger
            .policy()
            .authorize(DevCaller::Llm, DevOp::DriverInstall, task.is_pci)
            .expect("policy allows authorized install");

        let manifest = DriverManifest {
            name: String::from(task.name),
            abi_version: DRIVER_ABI_VERSION,
            revision: 1,
            rollback_revision: None,
            source_sha256: Some(src_sha),
            elf_sha256: elf_sha,
            device: task.device,
            capabilities: task.capabilities.clone(),
            dma_budget_bytes: task.dma_budget_bytes,
            launch_mode: task.launch_mode,
        };

        // Exercise real SimDevice capability mediation with zero leaked grants on task 1.
        if idx == 0 {
            let mut sim = SimDevice::new(1);
            let mut grants = GrantTable::from_manifest(&manifest, true).expect("grant table");
            assert_eq!(grants.active_count(), 2);
            assert_eq!(sim.read_reg(SIM_REG_VENDOR).unwrap(), SIM_VENDOR_ID);
            sim.write_reg(SIM_REG_CTRL, SIM_CTRL_ARM_IRQ).unwrap();
            sim.write_reg(SIM_REG_CMD, 0x1122_3344).unwrap();
            assert_eq!(
                sim.read_reg(SIM_REG_DATA0).unwrap(),
                0x1122_3344 ^ SIM_CMD_XOR_MASK
            );
            grants.revoke_all();
            assert_eq!(grants.active_count(), 0);
        }

        registry
            .record_trial(&manifest, true, true, None, String::from("trial passed"))
            .expect("record trial");
        registry.install(manifest, true).expect("install driver");
        reg_bank =
            Some(persist_registry_to(&mut store, reg_bank, &mut registry).expect("persist reg"));
        let _inst_id = commit_rec(
            &store,
            &mut ledger,
            &mut ledger_bank,
            NewReceipt {
                timestamp_ns: now + 7,
                op: DevOp::DriverInstall,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: task.name,
                input_sha256: Some(src_sha),
                artifact_sha256: Some(elf_sha),
                parent_receipt_id: Some(trial_rec_id),
                detail: "installed persistently from verified trial+test provenance",
            },
        );
        expected_digests.insert(task.name, elf_sha);

        // Task 7: upgrade to rev 2 then roll back to rev 1 with cryptographic digest binding.
        if task.name == "t07-upgrade-rollback" {
            t07_rev1_sha = elf_sha;
            let src_v2 = format!("// {} rev2\nfn driver_main() -> i32 {{ 0 }}\n", task.marker);
            let (_s2, src2_sha) = snapshots
                .create_snapshot_borrowed_id(
                    Some(snap_id),
                    &[("src/main.rs", Some(src_v2.as_bytes()))],
                )
                .expect("rev2 patch");
            let p2 = commit_rec(
                &store,
                &mut ledger,
                &mut ledger_bank,
                NewReceipt {
                    timestamp_ns: now + 8,
                    op: DevOp::SourcePatch,
                    caller: DevCaller::Llm,
                    ok: true,
                    policy_denied: false,
                    subject: task.name,
                    input_sha256: None,
                    artifact_sha256: Some(src2_sha),
                    parent_receipt_id: Some(patch_id),
                    detail: "rev2 patch",
                },
            );
            let b2 = builds.begin();
            let elf2 = synth_native_elf("t07-rev2", src2_sha);
            builds
                .publish_with_backend(
                    b2,
                    BuildBackend::NativeProcess,
                    vec![(String::from("app.elf"), elf2)],
                    None,
                )
                .expect("rev2 build");
            let (_, elf2_sha) = select_published_artifact(&builds, b2, None).expect("rev2 elf");
            t07_rev2_sha = elf2_sha;
            let br2 = commit_rec(
                &store,
                &mut ledger,
                &mut ledger_bank,
                NewReceipt {
                    timestamp_ns: now + 9,
                    op: DevOp::BuildSubmit,
                    caller: DevCaller::Llm,
                    ok: true,
                    policy_denied: false,
                    subject: task.name,
                    input_sha256: Some(src2_sha),
                    artifact_sha256: Some(elf2_sha),
                    parent_receipt_id: Some(p2),
                    detail: "rev2 native build",
                },
            );
            let tr2 = commit_rec(
                &store,
                &mut ledger,
                &mut ledger_bank,
                NewReceipt {
                    timestamp_ns: now + 10,
                    op: DevOp::DriverTrial,
                    caller: DevCaller::Llm,
                    ok: true,
                    policy_denied: false,
                    subject: task.name,
                    input_sha256: Some(src2_sha),
                    artifact_sha256: Some(elf2_sha),
                    parent_receipt_id: Some(br2),
                    detail: "rev2 trial passed",
                },
            );
            let m2 = DriverManifest {
                name: String::from(task.name),
                abi_version: DRIVER_ABI_VERSION,
                revision: 2,
                rollback_revision: Some(1),
                source_sha256: Some(src2_sha),
                elf_sha256: elf2_sha,
                device: task.device,
                capabilities: task.capabilities.clone(),
                dma_budget_bytes: 0,
                launch_mode: DriverLaunchMode::OneShot,
            };
            registry
                .record_trial(&m2, true, true, None, String::from("rev2 trial"))
                .expect("record rev2 trial");
            registry.install(m2, true).expect("install rev2");
            assert_eq!(registry.installed(task.name).unwrap().revision, 2);

            let restored_rev = registry.rollback(task.name).expect("rollback to rev1");
            assert_eq!(restored_rev, 1);
            assert_eq!(
                registry.installed(task.name).unwrap().elf_sha256,
                t07_rev1_sha
            );
            reg_bank = Some(
                persist_registry_to(&mut store, reg_bank, &mut registry).expect("persist rollback"),
            );
            let rb_id = commit_rec(
                &store,
                &mut ledger,
                &mut ledger_bank,
                NewReceipt {
                    timestamp_ns: now + 11,
                    op: DevOp::Rollback,
                    caller: DevCaller::Llm,
                    ok: true,
                    policy_denied: false,
                    subject: task.name,
                    input_sha256: Some(t07_rev2_sha),
                    artifact_sha256: Some(t07_rev1_sha),
                    parent_receipt_id: Some(tr2),
                    detail: "rolled back driver from rev2 to rev1",
                },
            );
            let rb = ledger.receipt_by_id(rb_id).expect("rollback receipt");
            assert_eq!(rb.input_sha256, Some(t07_rev2_sha));
            assert_eq!(rb.artifact_sha256, Some(t07_rev1_sha));
        }
    }

    assert_eq!(expected_digests.len(), 10);
    assert_ne!(t07_rev1_sha, t07_rev2_sha);
    ledger.verify_chain().expect("unbroken SHA-256 chain");

    // Cold reboot restore without compiler or LLM: exact chain head, policy, and all 10 drivers.
    let restored_ledger = restore_ledger_from(&store);
    assert!(!restored_ledger.should_suspend_store());
    assert_eq!(
        restored_ledger.ledger.chain_head_hash(),
        ledger.chain_head_hash()
    );
    assert!(restored_ledger.ledger.policy().allow_llm_driver_install);
    assert!(restored_ledger.ledger.policy().allow_llm_pci_driver_install);
    restored_ledger
        .ledger
        .verify_chain()
        .expect("restored chain valid");

    let restored_reg = restore_registry_from(&store);
    for (name, sha) in &expected_digests {
        let cur = restored_reg
            .registry
            .installed(name)
            .expect("driver persisted across reboot");
        assert_eq!(cur.revision, 1);
        assert_eq!(cur.elf_sha256, *sha);
    }

    // Cross-check the in-runtime 10-task acceptance suite too.
    let rep = run_acceptance_suite();
    assert!(rep.all_passed(), "{rep:?}");
    assert_eq!(rep.passed, ACCEPTANCE_TASK_COUNT);
    assert_eq!(rep.linux_guest_launches, 0);
    assert_eq!(rep.network_calls, 0);
    assert_eq!(rep.leaked_grants, 0);
}

#[test]
fn forged_receipts_tampered_ledger_and_policy_bypass_fail_closed() {
    let mut ledger = DevLedger::new();
    let src_sha: [u8; 32] = Sha256::digest(b"driver-src-v1").into();
    let elf_sha: [u8; 32] = Sha256::digest(b"driver-elf-v1").into();
    let other_elf: [u8; 32] = Sha256::digest(b"driver-elf-other").into();

    let patch_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 100,
        op: DevOp::SourcePatch,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "snap:1",
        input_sha256: None,
        artifact_sha256: Some(src_sha),
        parent_receipt_id: None,
        detail: "patch",
    });
    let build_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 200,
        op: DevOp::BuildSubmit,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "build:1",
        input_sha256: Some(src_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(patch_id),
        detail: "native_process build",
    });
    let fail_test_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 300,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: false,
        policy_denied: false,
        subject: "test:1",
        input_sha256: Some(elf_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(build_id),
        detail: "failed test",
    });
    let other_test_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 350,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "test:2",
        input_sha256: Some(other_elf),
        artifact_sha256: Some(other_elf),
        parent_receipt_id: None,
        detail: "other ELF passed",
    });
    let fail_trial_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 400,
        op: DevOp::DriverTrial,
        caller: DevCaller::Llm,
        ok: false,
        policy_denied: false,
        subject: "drv-a",
        input_sha256: Some(src_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(build_id),
        detail: "failed trial",
    });
    let pass_trial_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 500,
        op: DevOp::DriverTrial,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "drv-a",
        input_sha256: Some(src_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(build_id),
        detail: "passed trial",
    });

    // Reject forged/nonexistent trial ID, failed trial ID, wrong subject, wrong ELF, wrong source.
    for (label, query) in [
        (
            "nonexistent trial_receipt_id",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: false,
                expected_trial_receipt_id: Some(999_999),
                expected_test_receipt_id: None,
            },
        ),
        (
            "failed trial_receipt_id",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: false,
                expected_trial_receipt_id: Some(fail_trial_id),
                expected_test_receipt_id: None,
            },
        ),
        (
            "wrong driver subject",
            InstallProvenanceQuery {
                name: "drv-b",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: false,
                expected_trial_receipt_id: Some(pass_trial_id),
                expected_test_receipt_id: None,
            },
        ),
        (
            "missing passing test.run when required",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: true,
                expected_trial_receipt_id: Some(pass_trial_id),
                expected_test_receipt_id: None,
            },
        ),
        (
            "failed test_receipt_id",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: true,
                expected_trial_receipt_id: Some(pass_trial_id),
                expected_test_receipt_id: Some(fail_test_id),
            },
        ),
        (
            "wrong-ELF test_receipt_id",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: true,
                expected_trial_receipt_id: Some(pass_trial_id),
                expected_test_receipt_id: Some(other_test_id),
            },
        ),
        (
            "nonexistent test_receipt_id",
            InstallProvenanceQuery {
                name: "drv-a",
                elf_sha256: elf_sha,
                source_sha256: Some(src_sha),
                require_test_run: false,
                expected_trial_receipt_id: Some(pass_trial_id),
                expected_test_receipt_id: Some(42_424),
            },
        ),
    ] {
        assert!(
            ledger.verify_install_provenance(&query).is_err(),
            "case '{label}' must be rejected"
        );
    }

    // Once a real passing test.run receipt exists for `elf_sha`, exact provenance passes.
    let pass_test_id = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 600,
        op: DevOp::TestRun,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "test:3",
        input_sha256: Some(elf_sha),
        artifact_sha256: Some(elf_sha),
        parent_receipt_id: Some(build_id),
        detail: "selftest passed",
    });
    assert!(ledger.passing_test_receipt(pass_test_id, elf_sha));
    assert!(!ledger.passing_test_receipt(fail_test_id, elf_sha));
    assert!(!ledger.passing_test_receipt(other_test_id, elf_sha));
    let prov = ledger
        .verify_install_provenance(&InstallProvenanceQuery {
            name: "drv-a",
            elf_sha256: elf_sha,
            source_sha256: Some(src_sha),
            require_test_run: true,
            expected_trial_receipt_id: Some(pass_trial_id),
            expected_test_receipt_id: Some(pass_test_id),
        })
        .expect("exact provenance passes");
    assert_eq!(prov.trial_receipt_id, pass_trial_id);
    assert_eq!(prov.test_receipt_id, Some(pass_test_id));

    // Tampering any byte of the encoded CRNDEV01 envelope must fail decode + boot restore.
    let encoded = ledger.encode().expect("encode ledger");
    for offset in [0, 8, 24, encoded.len() / 2, encoded.len() - 1] {
        let mut bad = encoded.clone();
        bad[offset] ^= 0x5A;
        assert!(
            DevLedger::decode(&bad).is_err(),
            "byte flip at {offset} must fail decode"
        );
    }

    // Dual-corrupt two-bank ESP must suspend fail-closed (never silently reset to default policy).
    let store = MemStore::default();
    store
        .write_bank(DEV_STORE_BANKS[0], b"CRNDEV01_CORRUPT_0")
        .unwrap();
    store
        .write_bank(DEV_STORE_BANKS[1], b"CRNDEV01_CORRUPT_1")
        .unwrap();
    let restored = restore_ledger_from(&store);
    assert!(restored.should_suspend_store());
    assert_eq!(restored.corrupt_banks, 2);
}
