#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cranos_boot_info::digest::sha256;
use cranos_boot_info::slots::{
    BootUpdate, CANDIDATE, Candidate, Image, MAX_IMAGE, MIN_IMAGE, RECOVERY, STABLE, Stable,
    newest_first,
};
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DRIVER_STORE_BANKS, DeviceMatch, DriverCapability, DriverLaunchMode,
    DriverManifest, DriverPolicyError, DriverRegistry, DriverStoreIo, GrantHandle, GrantTable,
    MAX_DRIVER_DMA_BYTES, MAX_PCI_DMA_COPY_LEN, PciMmioReq, SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ,
    SIM_REG_CMD, SIM_REG_COUNT, SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_STATUS, SIM_REG_VENDOR,
    SIM_STATUS_IRQ_PENDING, SIM_STATUS_READY, SIM_VENDOR_ID, SimDevice, SimFaultMode,
    persist_registry_to, restore_registry_from, validate_usb_control_setup,
};
use cranos_runtime::driver_service::{
    MAX_SERVICE_RESTARTS, RestartDecision, ServiceChannel, ServiceRestartPolicy, ServiceRunState,
};
use cranos_runtime::update_acceptance::{
    BootPlanInput, EspFile, PlannedBootSlot, STAGE5_MIN_POWER_LOSS_CASES, STAGE5_PROMOTION_CYCLES,
    UpdateError, UpdateMachine, WriteFaultKind, WriteFaultRule, build_test_kernel_elf,
    plan_boot_selection, run_update_acceptance_suite,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENOENT};

#[derive(Default)]
struct MemDriverStore {
    banks: BTreeMap<String, Vec<u8>>,
}

impl DriverStoreIo for MemDriverStore {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(self
            .banks
            .get(path)
            .filter(|b| b.len() <= max_bytes)
            .cloned())
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.banks.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn sim_manifest(name: &str, rev: u32, hash_seed: u8, allow_write: bool) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: (rev > 1).then_some(rev - 1),
        source_sha256: Some([hash_seed; 32]),
        elf_sha256: [hash_seed.wrapping_add(1); 32],
        device: DeviceMatch::Sim { device_id: 1 },
        capabilities: vec![DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 16,
            allow_write,
        }],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::OneShot,
    }
}

fn pci_manifest(name: &str, bus: u8, dev: u8, func: u8, dma_bytes: usize) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x33; 32]),
        elf_sha256: [0x44; 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x1234,
            device_id: 0x11E8,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index: 0,
                max_bytes: 0x10_0000,
                allow_write: true,
            },
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes: dma_bytes,
                iommu_required: true,
            },
            DriverCapability::PciIrq { bus, dev, func },
        ],
        dma_budget_bytes: dma_bytes,
        launch_mode: DriverLaunchMode::OneShot,
    }
}

#[test]
fn stage4_1200_invalid_requests_zero_unauthorized_and_tamper_evident_receipts() {
    // 1. Policy gates reject spoofed ABI, unisolated/oversized DMA, and capability mismatches.
    let pci_m = pci_manifest("pci-edu", 0, 7, 0, 4096);
    assert_eq!(
        pci_m.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    );
    assert_eq!(pci_m.validate(true), Ok(()));

    let oversized = pci_manifest("pci-big", 0, 7, 0, MAX_DRIVER_DMA_BYTES + 4096);
    assert_eq!(
        oversized.validate(true),
        Err(DriverPolicyError::DmaBudgetExceeded)
    );

    let mut bad_abi = sim_manifest("bad-abi", 1, 0x11, false);
    bad_abi.abi_version = DRIVER_ABI_VERSION ^ 1;
    assert!(matches!(
        bad_abi.validate(true),
        Err(DriverPolicyError::UnsupportedAbi(_))
    ));

    // 2. GrantTable mediates 1,200+ hostile requests across every capability class with 0 bypasses.
    let mut table = GrantTable::default();
    let sim_ro = table
        .grant(DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 4,
            allow_write: false,
        })
        .unwrap();
    let pci_mmio_ro = table
        .grant(DriverCapability::PciMmio {
            bus: 0,
            dev: 7,
            func: 0,
            bar_index: 0,
            max_bytes: 4096,
            allow_write: false,
        })
        .unwrap();
    let pci_dma = table
        .grant(DriverCapability::PciDma {
            bus: 0,
            dev: 7,
            func: 0,
            max_dma_bytes: 4096,
            iommu_required: true,
        })
        .unwrap();
    let usb_ro = table
        .grant_with_instance(
            DriverCapability::UsbInterface {
                vendor_id: 0x0403,
                product_id: 0x6001,
                interface: 0,
                allow_control: true,
                allow_bulk: false,
            },
            Some(1),
        )
        .unwrap();

    // Baseline legitimate operations succeed.
    assert_eq!(table.authorize_sim_read(sim_ro, 0), Ok(1));
    assert_eq!(
        table.check_pci_dma_copy(pci_dma, 0, 64, Some((0, 7, 0))),
        Ok((0, 7, 0))
    );
    assert_eq!(
        table.check_pci_mmio_read(
            pci_mmio_ro,
            PciMmioReq {
                offset: 0,
                width: 4,
                value: 0,
            },
        ),
        Ok((0, 7, 0, 0))
    );

    // Revoke a separate handle to exercise post-revoke rejection in the loop.
    let revoked = table
        .grant(DriverCapability::SimDevice {
            device_id: 2,
            max_regs: 16,
            allow_write: true,
        })
        .unwrap();
    assert!(table.revoke(revoked));

    let before_unauth = table.unauthorized_attempts;
    for i in 0u64..1200 {
        let err = match i % 12 {
            // Out-of-bounds DMA offset/length wrap and past 4 KiB
            0 => table
                .check_pci_dma_copy(pci_dma, 4096 - 16, 32, Some((0, 7, 0)))
                .unwrap_err(),
            // Wrong BDF / missing IOMMU domain
            1 => table
                .check_pci_dma_copy(pci_dma, 0, 64, Some((0, 8, 0)))
                .unwrap_err(),
            2 => table
                .authorize_dma_for_bdf(pci_dma, 4096, None)
                .unwrap_err(),
            // Oversized DMA copy (> MAX_PCI_DMA_COPY_LEN)
            3 => table
                .check_pci_dma_copy(pci_dma, 0, MAX_PCI_DMA_COPY_LEN + 1, Some((0, 7, 0)))
                .unwrap_err(),
            // Write on RO PCI MMIO + OOB/misaligned BAR access
            4 => table
                .check_pci_mmio_write(
                    pci_mmio_ro,
                    PciMmioReq {
                        offset: 0,
                        width: 4,
                        value: 1,
                    },
                )
                .unwrap_err(),
            5 => table
                .check_pci_mmio_read(
                    pci_mmio_ro,
                    PciMmioReq {
                        offset: 4096,
                        width: 4,
                        value: 0,
                    },
                )
                .unwrap_err(),
            // Forbidden PCI CFG HPA BAR registers (0x10..=0x28, 0x30)
            6 => table
                .check_pci_cfg_read(pci_mmio_ro, [0x10, 0x14, 0x24, 0x30][(i as usize / 12) % 4])
                .unwrap_err(),
            // Revoked handle reuse
            7 => table
                .authorize_sim_write(revoked, SIM_REG_CTRL)
                .unwrap_err(),
            // Cross-driver / forged generation / out-of-range slot handle
            8 => {
                let forged = GrantHandle::new(
                    (i % 24) as u16,
                    sim_ro.generation().wrapping_add(10 + (i as u32 & 7)),
                );
                table.authorize_sim_read(forged, 0).unwrap_err()
            }
            // Ungranted USB bulk on control-only handle + cross-interface control setup
            9 => table.check_usb_bulk(usb_ro).unwrap_err(),
            // Cross-capability handle confusion (Sim handle passed to PCI DMA / USB / HID)
            10 => table.authorize_hid_poll(sim_ro).unwrap_err(),
            // Write on read-only Sim handle + out-of-range Sim register
            _ => table
                .authorize_sim_write(sim_ro, (i % 16) as u16)
                .unwrap_err(),
        };
        assert_eq!(err, EACCES, "attack #{i} (class={}) not denied", i % 12);
    }
    assert_eq!(table.unauthorized_attempts - before_unauth, 1200);

    // Cross-interface & state-mutating USB EP0 control packets always fail closed.
    assert_eq!(
        validate_usb_control_setup([0x00, 0x05, 1, 0, 0, 0, 0, 0], 0, &[0x81, 0x02], 1),
        Err(EACCES)
    );
    assert_eq!(
        validate_usb_control_setup([0x21, 0x09, 0, 0, 1, 0, 0, 0], 0, &[0x81, 0x02], 2),
        Err(EACCES)
    );

    // Revoking all grants leaves 0 active grants and blocks every previously valid handle.
    assert_eq!(table.revoke_all(), 4);
    assert_eq!(table.active_count(), 0);
    assert_eq!(table.authorize_sim_read(sim_ro, 0), Err(EACCES));
    assert_eq!(
        table.check_pci_dma_copy(pci_dma, 0, 64, Some((0, 7, 0))),
        Err(EACCES)
    );
    assert_eq!(table.check_usb_control(usb_ro), Err(EACCES));

    // 3. Tamper-evident two-bank CRNDRV03 persistence records every rejection receipt.
    let mut reg = DriverRegistry::new();
    let m = sim_manifest("sim-audit", 1, 0x55, false);
    reg.record_trial(
        &m,
        true,
        true,
        None,
        String::from("unauthorized_attempts=1200 leaked=0"),
    )
    .unwrap();
    reg.install(m.clone(), true).unwrap();

    let mut store = MemDriverStore::default();
    let bank = persist_registry_to(&mut store, None, &mut reg).unwrap();
    let restored = restore_registry_from(&store);
    assert_eq!(restored.active_bank, Some(bank));
    assert!(restored.warnings.is_empty());
    assert!(
        restored
            .registry
            .receipts()
            .iter()
            .any(|r| r.action == "trial" && r.detail.contains("unauthorized_attempts=1200"))
    );

    // Corrupting 1 bit of the active bank is rejected fail-closed by CRC32.
    let active_path = DRIVER_STORE_BANKS[bank];
    store.banks.get_mut(active_path).unwrap()[24] ^= 0x01;
    let corrupt_restore = restore_registry_from(&store);
    assert_eq!(corrupt_restore.active_bank, None);
    assert!(!corrupt_restore.warnings.is_empty());
}

#[test]
fn stage4_100_consecutive_driver_faults_clean_detach_reset_revoke_and_restart() {
    let mut dev = SimDevice::new(1);
    let manifest = sim_manifest("sim-fault-100", 1, 0x77, true);
    let modes = [
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ];

    for round in 0u32..100 {
        let mut grants = GrantTable::from_manifest(&manifest, true).unwrap();
        let h = GrantHandle::new(0, 1);
        assert_eq!(grants.active_count(), 1);

        // Inject rotating fault classes: timeout/busy, corrupt status, disconnect, bad DMA/RO write,
        // and crash/trap.
        let mode = modes[(round as usize) % modes.len()];
        dev.inject_fault(mode);
        if mode == SimFaultMode::Disconnected {
            assert_eq!(dev.read_reg(SIM_REG_STATUS), Err(ENOENT));
        } else {
            assert_ne!(dev.read_reg(SIM_REG_STATUS), Ok(SIM_STATUS_READY));
        }

        // Hostile bad DMA & read-only register writes during fault stay blocked with EACCES.
        assert_eq!(
            grants.authorize_dma_for_bdf(h, 4096, Some((0, 7, 0))),
            Err(EACCES)
        );
        assert_eq!(dev.write_reg(SIM_REG_VENDOR, 0xDEAD_BEEF), Err(EACCES));
        assert_eq!(dev.read_reg(SIM_REG_COUNT), Err(EINVAL));

        // Clean detach: unconditional grant revocation + device reset.
        assert_eq!(grants.revoke_all(), 1);
        assert_eq!(grants.active_count(), 0);
        assert_eq!(grants.authorize_sim_read(h, SIM_REG_VENDOR), Err(EACCES));
        dev.reset();
        assert_eq!(dev.fault_mode(), SimFaultMode::None);

        // Clean driver restart with fresh grant generation restores full XOR + IRQ operation.
        let mut fresh_grants = GrantTable::from_manifest(&manifest, true).unwrap();
        let h2 = GrantHandle::new(0, 1);
        assert_eq!(fresh_grants.authorize_sim_read(h2, SIM_REG_VENDOR), Ok(1));
        assert_eq!(dev.read_reg(SIM_REG_VENDOR), Ok(SIM_VENDOR_ID));
        assert_eq!(fresh_grants.authorize_sim_write(h2, SIM_REG_CTRL), Ok(1));
        assert_eq!(dev.write_reg(SIM_REG_CTRL, SIM_CTRL_ARM_IRQ), Ok(()));
        let cmd = 0x5A00_0000 | round;
        assert_eq!(fresh_grants.authorize_sim_write(h2, SIM_REG_CMD), Ok(1));
        assert_eq!(dev.write_reg(SIM_REG_CMD, cmd), Ok(()));
        assert_eq!(dev.read_reg(SIM_REG_DATA0), Ok(cmd ^ SIM_CMD_XOR_MASK));
        assert_eq!(
            dev.read_reg(SIM_REG_STATUS),
            Ok(SIM_STATUS_READY | SIM_STATUS_IRQ_PENDING)
        );
        assert!(dev.poll_irq());
        assert!(!dev.poll_irq());
        assert_eq!(fresh_grants.revoke_all(), 1);
        assert_eq!(fresh_grants.active_count(), 0);
    }
    assert_eq!(dev.resets, 100);

    // Persistent service crash restart budget & clean in-flight IPC abort on crash/disconnect.
    let mut policy = ServiceRestartPolicy::new(MAX_SERVICE_RESTARTS);
    policy.on_manual_start().unwrap();
    let mut channel = ServiceChannel::new(1);
    for attempt in 1..=MAX_SERVICE_RESTARTS {
        let req_id = u64::from(attempt);
        channel
            .enqueue_request(req_id, b"xor:12345678".to_vec())
            .unwrap();
        let (popped, _) = channel.peek_next_request().unwrap();
        assert_eq!(popped, req_id);
        assert!(channel.commit_in_flight(req_id));
        channel.abort_all("driver fault vector 6");
        let rep = channel.peek_reply(req_id).unwrap();
        assert!(!rep.ok);
        assert!(matches!(
            policy.on_unexpected_exit(u64::from(attempt) * 1_000_000_000, false),
            RestartDecision::ScheduleRestartAt { .. }
        ));
        policy.on_restart_launched();
    }
    assert_eq!(
        policy.on_unexpected_exit(10_000_000_000, false),
        RestartDecision::GiveUpFaulted
    );
    assert_eq!(policy.state, ServiceRunState::Faulted);
}

#[test]
fn stage5_3gen_unified_128mib_10_promotions_and_120_power_loss_interrupted_writes() {
    // 1. Unified 128 MiB staging limit agreed between cranos-boot-info and UpdateMachine.
    assert_eq!(MAX_IMAGE, 128 * 1024 * 1024);
    let max_ok = Stable {
        generation: 1,
        image: Image {
            size: MAX_IMAGE,
            hash: sha256(b"max-128mib"),
        },
    };
    assert_eq!(Stable::decode(&max_ok.encode()), Some(max_ok));
    let mut over_max = max_ok.encode();
    over_max[16..24].copy_from_slice(&((MAX_IMAGE as u64) + 1).to_le_bytes());
    let sum = sha256(&over_max[..56]);
    over_max[56..].copy_from_slice(&sum);
    assert_eq!(Stable::decode(&over_max), None);

    // 2. Full Stage 5 acceptance suite: 10 consecutive promotions, 120 power-loss cuts across
    //    every write boundary (CRANOS_B.ELF, SLOTB.MET arm/debit/retire, STABLE*.ELF, STABLE*.MET),
    //    hardware i6300esb watchdog expiry rollback, and 0 lost last-known-good Stable/Recovery.
    let report = run_update_acceptance_suite();
    assert!(report.all_passed(), "{report:?}");
    assert_eq!(report.promotion_cycles_passed, STAGE5_PROMOTION_CYCLES);
    assert!(report.power_loss_cases_passed >= STAGE5_MIN_POWER_LOSS_CASES);
    assert_eq!(
        report.power_loss_cases_passed,
        report.power_loss_cases_total
    );
    assert!(report.recovery_intact);
    assert!(report.zero_last_good_losses);
    assert!(report.hw_watchdog_resets_verified >= 1);

    // 3. Explicit 3-generation cascade: Candidate -> Stable Gen 2 -> Stable Gen 1 -> Recovery A.
    let recovery = build_test_kernel_elf(b"trackf-recovery-gen0", MIN_IMAGE);
    let mut machine = UpdateMachine::new(recovery).unwrap();
    let rec_hash = machine.store.recovery_image().hash;

    let mut gen_hashes = [rec_hash; 3];
    for (g, slot_hash) in gen_hashes.iter_mut().enumerate().skip(1) {
        let elf = build_test_kernel_elf(format!("trackf-gen-{g}").as_bytes(), MIN_IMAGE);
        machine.stage_and_arm_candidate(&elf, 1).unwrap();
        let booted = machine.boot();
        assert_eq!(booted.slot, CANDIDATE);
        assert_eq!(booted.generation, g as u64);
        assert!(machine.record_health(true));
        let promoted = machine.promote_trial().unwrap();
        assert_eq!(promoted.generation, g as u64);
        *slot_hash = promoted.image.hash;
        // Duplicate promote after commit fails closed.
        assert!(matches!(
            machine.promote_trial(),
            Err(UpdateError::TrialInvalidated | UpdateError::CandidateChangedSinceBoot)
        ));
    }

    // Power cut while staging Gen 3 candidate (truncating CRANOS_B.ELF) leaves Stable Gen 2
    // intact and bootable.
    let gen3 = build_test_kernel_elf(b"trackf-gen-3", MIN_IMAGE);
    let mut cut_stage = UpdateMachine::new(machine.store.recovery_bytes().to_vec()).unwrap();
    cut_stage.store = machine.store.snapshot_disk();
    cut_stage.store.arm_write_fault(WriteFaultRule {
        target: Some(EspFile::TrialImage),
        on_write_index: None,
        kind: WriteFaultKind::PowerCutTruncate { keep_bytes: 4096 },
    });
    assert!(cut_stage.stage_and_arm_candidate(&gen3, 1).is_err());
    let b = cut_stage.boot();
    assert_eq!(b.slot, STABLE);
    assert_eq!(b.generation, 2);
    assert_eq!(b.active_kernel_sha256, gen_hashes[2]);

    // Verify pure boot planner 3-generation fallback cascade:
    // (a) Intact Gen 2 + Gen 1 -> selects Stable Gen 2.
    let s1 = Stable {
        generation: 1,
        image: Image {
            size: MIN_IMAGE,
            hash: gen_hashes[1],
        },
    };
    let s2 = Stable {
        generation: 2,
        image: Image {
            size: MIN_IMAGE,
            hash: gen_hashes[2],
        },
    };
    let s1_raw = s1.encode();
    let s2_raw = s2.encode();
    assert_eq!(newest_first(&[Some(s1), Some(s2)]), [1, 0]);
    let p_s2 = plan_boot_selection(&BootPlanInput {
        stable0_meta: Some(&s1_raw),
        stable1_meta: Some(&s2_raw),
        trial_meta: None,
        bank0_image_ok: true,
        bank1_image_ok: true,
        trial_image_ok: false,
        trial_debit_ok: false,
    });
    assert_eq!(
        p_s2,
        PlannedBootSlot::StableBank {
            bank: 1,
            stable: s2,
        }
    );

    // (b) Damaged Stable Gen 2 -> falls back cleanly to preserved Stable Gen 1.
    let p_s1 = plan_boot_selection(&BootPlanInput {
        stable0_meta: Some(&s1_raw),
        stable1_meta: Some(&s2_raw[..40]),
        trial_meta: None,
        bank0_image_ok: true,
        bank1_image_ok: false,
        trial_image_ok: false,
        trial_debit_ok: false,
    });
    assert_eq!(
        p_s1,
        PlannedBootSlot::StableBank {
            bank: 0,
            stable: s1,
        }
    );

    // (c) Both Stable banks damaged -> falls back cleanly to immutable embedded Recovery A.
    let p_rec = plan_boot_selection(&BootPlanInput {
        stable0_meta: Some(&s1_raw[..40]),
        stable1_meta: Some(&s2_raw[..40]),
        trial_meta: None,
        bank0_image_ok: false,
        bank1_image_ok: false,
        trial_image_ok: false,
        trial_debit_ok: false,
    });
    assert_eq!(p_rec, PlannedBootSlot::Recovery);

    // (d) BootUpdate::can_promote binds strictly to exact booted SHA-256 + health + consumed meta.
    let raw_meta = format!(
        "tries=0/0\npromoted=0\nsize={MIN_IMAGE}\nsha256={}\n",
        gen_hashes[2]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let trial_u = BootUpdate::trial(2, gen_hashes[2], raw_meta.as_bytes());
    let img2 = Image {
        size: MIN_IMAGE,
        hash: gen_hashes[2],
    };
    assert!(Candidate::decode(raw_meta.as_bytes()).is_some());
    assert!(trial_u.can_promote(Some(&trial_u), raw_meta.as_bytes(), img2));
    assert!(!trial_u.can_promote(None, raw_meta.as_bytes(), img2));
    assert!(!trial_u.can_promote(
        Some(&trial_u),
        raw_meta.as_bytes(),
        Image {
            size: MIN_IMAGE,
            hash: gen_hashes[1],
        },
    ));
    assert_eq!(RECOVERY, 0);
}
