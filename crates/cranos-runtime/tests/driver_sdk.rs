use std::collections::BTreeMap;

use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DRIVER_STORE_BANKS, DRIVER_STORE_MAGIC_V2, DeviceMatch, DriverCapability,
    DriverLaunchMode, DriverManifest, DriverPolicyError, DriverRegistry, DriverStoreIo,
    GRANT_INFO_WIRE_LEN, GRANT_KIND_PCI_DMA, GRANT_KIND_PCI_IRQ, GRANT_KIND_PCI_MMIO,
    GRANT_KIND_SIM, GRANT_KIND_USB_HID, GRANT_KIND_USB_INTERFACE, GrantHandle, GrantInfoEntry,
    GrantTable, HID_REPORT_WIRE_LEN, HidQueue, HidReport, IrqGrantTarget, MAX_DRIVER_DMA_BYTES,
    MAX_DRIVER_MMIO_BYTES, MAX_DRIVER_RECEIPTS, MAX_PCI_DMA_COPY_LEN, MAX_RECEIPT_DETAIL_BYTES,
    PCI_MMIO_FLAG_ALLOW_WRITE, PciDmaBufHeader, PciDmaInfo, PciMmioReq, SIM_CMD_XOR_MASK,
    SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_COUNT, SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_STATUS,
    SIM_REG_VENDOR, SIM_STATUS_IRQ_PENDING, SIM_STATUS_READY, SIM_VENDOR_ID, SimDevice,
    SimFaultMode, USB_FLAG_ALLOW_BULK, USB_FLAG_ALLOW_CONTROL, USB_MAX_CONTROL_LEN,
    UsbBulkReqHeader, UsbControlReqHeader, UsbEndpointDesc, UsbInterfaceDesc, driver_elf_filename,
    persist_registry_to, restore_registry_from, truncate_utf8_bytes, validate_usb_control_setup,
};
use cranos_runtime::driver_service::{
    MAX_SERVICE_RESTARTS, RestartDecision, SERVICE_BACKOFF_BASE_NS, SVC_MAX_PAYLOAD_LEN,
    SVC_MAX_PENDING_REQS, ServiceChannel, ServiceIpcHeader, ServiceRestartPolicy, ServiceRunState,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENOENT};

fn sample_manifest(
    rev: u32,
    hash_byte: u8,
    caps: Vec<DriverCapability>,
    dma: usize,
) -> DriverManifest {
    DriverManifest {
        name: String::from("sim-sensor"),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: (rev > 1).then_some(rev - 1),
        source_sha256: Some([hash_byte; 32]),
        elf_sha256: [hash_byte.wrapping_add(1); 32],
        device: DeviceMatch::Sim { device_id: 1 },
        capabilities: caps,
        dma_budget_bytes: dma,
        launch_mode: DriverLaunchMode::OneShot,
    }
}

fn sample_pci_manifest(
    rev: u32,
    hash_byte: u8,
    caps: Vec<DriverCapability>,
    dma: usize,
) -> DriverManifest {
    DriverManifest {
        name: String::from("pci-nic"),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: (rev > 1).then_some(rev - 1),
        source_sha256: Some([hash_byte; 32]),
        elf_sha256: [hash_byte.wrapping_add(1); 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x8086,
            device_id: 0x100e,
        },
        capabilities: caps,
        dma_budget_bytes: dma,
        launch_mode: DriverLaunchMode::OneShot,
    }
}

#[test]
fn manifest_enforces_mandatory_iommu_before_any_dma_grant() {
    let dma_cap = DriverCapability::PciDma {
        bus: 1,
        dev: 0,
        func: 0,
        max_dma_bytes: 64 * 1024,
        iommu_required: true,
    };
    let manifest = sample_pci_manifest(1, 0x11, vec![dma_cap], 64 * 1024);

    // Without active IOMMU hardware, DMA manifest MUST be rejected.
    assert_eq!(
        manifest.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    );
    assert_eq!(manifest.validate(true), Ok(()));

    // A simulated device manifest cannot smuggle a PCI DMA capability.
    let mismatched = sample_manifest(1, 0x11, vec![dma_cap], 64 * 1024);
    assert_eq!(
        mismatched.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    // Requesting DMA with iommu_required=false is forbidden even when IOMMU hardware exists.
    let unsafe_dma = sample_pci_manifest(
        1,
        0x22,
        vec![DriverCapability::PciDma {
            bus: 1,
            dev: 0,
            func: 0,
            max_dma_bytes: 4096,
            iommu_required: false,
        }],
        4096,
    );
    assert_eq!(
        unsafe_dma.validate(true),
        Err(DriverPolicyError::IommuRequiredForDma)
    );

    // Excessive DMA budget, bad PCI BDF, and bad ABI version are rejected.
    let bad_pci_dev = sample_pci_manifest(
        1,
        0x34,
        vec![DriverCapability::PciDma {
            bus: 0,
            dev: 32,
            func: 0,
            max_dma_bytes: 4096,
            iommu_required: true,
        }],
        4096,
    );
    assert_eq!(
        bad_pci_dev.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );
    let big_dma = sample_pci_manifest(1, 0x33, vec![dma_cap], MAX_DRIVER_DMA_BYTES + 4096);
    assert_eq!(
        big_dma.validate(true),
        Err(DriverPolicyError::DmaBudgetExceeded)
    );
    let mut bad_abi = manifest;
    bad_abi.abi_version = 1;
    assert_eq!(
        bad_abi.validate(true),
        Err(DriverPolicyError::UnsupportedAbi(1))
    );
}

#[test]
fn grant_table_blocks_1000_invalid_requests_and_revokes_generations_cleanly() {
    let mut table = GrantTable::default();
    let ro = table
        .grant(DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 4,
            allow_write: false,
        })
        .unwrap();
    let dma = table
        .grant(DriverCapability::PciDma {
            bus: 0,
            dev: 3,
            func: 0,
            max_dma_bytes: 8192,
            iommu_required: true,
        })
        .unwrap();

    // Legitimate reads work; out-of-range registers, writes on RO, forged handles, and unisolated DMA fail.
    assert_eq!(table.authorize_sim_read(ro, 0), Ok(1));
    assert_eq!(table.authorize_sim_read(ro, 4), Err(EACCES));
    assert_eq!(table.authorize_sim_write(ro, 2), Err(EACCES));
    assert_eq!(table.authorize_dma(dma, 4096, false), Err(EACCES));
    assert_eq!(table.authorize_dma(dma, 4096, true), Ok(()));
    assert_eq!(table.authorize_dma(dma, 16384, true), Err(EACCES));

    for i in 0u64..1000 {
        let bad_handle = match i % 4 {
            0 => GrantHandle(0),
            1 => GrantHandle::new(ro.slot() as u16, ro.generation() + 1),
            2 => GrantHandle::new(99, 1),
            _ => ro,
        };
        let res = match i % 4 {
            3 => table.authorize_sim_write(bad_handle, (i % 16) as u16),
            _ => table.authorize_sim_read(bad_handle, 0),
        };
        assert_eq!(res, Err(EACCES), "invalid request #{i} was not denied");
    }
    assert!(table.unauthorized_attempts >= 1000);

    // Revoking clears all active grants and prevents stale-handle reuse even after slot reuse.
    assert_eq!(table.revoke_all(), 2);
    assert_eq!(table.active_count(), 0);
    assert_eq!(table.authorize_sim_read(ro, 0), Err(EACCES));
    let new_ro = table
        .grant(DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 4,
            allow_write: false,
        })
        .unwrap();
    assert_ne!(new_ro, ro);
    assert_eq!(table.authorize_sim_read(ro, 0), Err(EACCES));
    assert_eq!(table.authorize_sim_read(new_ro, 0), Ok(1));
}

#[test]
fn sim_device_recovers_across_100_fault_injections_and_hid_queue_isolates_devices() {
    let mut dev = SimDevice::new(1);
    assert_eq!(dev.read_reg(SIM_REG_VENDOR), Ok(SIM_VENDOR_ID));
    assert_eq!(dev.read_reg(SIM_REG_STATUS), Ok(SIM_STATUS_READY));
    assert_eq!(dev.write_reg(SIM_REG_VENDOR, 0), Err(EACCES));
    assert_eq!(dev.read_reg(SIM_REG_COUNT), Err(EINVAL));

    let modes = [
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ];
    for round in 0..100 {
        let mode = modes[round % modes.len()];
        dev.inject_fault(mode);
        if mode == SimFaultMode::Disconnected {
            assert_eq!(dev.read_reg(SIM_REG_STATUS), Err(ENOENT));
        } else {
            assert_ne!(dev.read_reg(SIM_REG_STATUS), Ok(SIM_STATUS_READY));
        }
        dev.reset();
        assert_eq!(dev.fault_mode(), SimFaultMode::None);
        assert_eq!(dev.write_reg(SIM_REG_CTRL, SIM_CTRL_ARM_IRQ), Ok(()));
        let cmd = 0x1234_0000 | round as u32;
        assert_eq!(dev.write_reg(SIM_REG_CMD, cmd), Ok(()));
        assert_eq!(dev.read_reg(SIM_REG_DATA0), Ok(cmd ^ SIM_CMD_XOR_MASK));
        assert_eq!(
            dev.read_reg(SIM_REG_STATUS),
            Ok(SIM_STATUS_READY | SIM_STATUS_IRQ_PENDING)
        );
        assert!(dev.poll_irq());
        assert!(!dev.poll_irq());
    }
    assert_eq!(dev.resets, 100);

    // Mediated USB HID queue isolates reports by granted (vid, pid, interface).
    let mut hid = HidQueue::default();
    hid.push(HidReport::new(0x046d, 0xc52b, 1, &[1, 2, 3, 4]));
    hid.push(HidReport::new(0x1234, 0x5678, 0, &[9, 8, 7]));
    assert!(hid.pop_matching(0x9999, 0x0001, 0).is_none());
    let rep = hid
        .pop_matching(0x1234, 0x5678, 0)
        .expect("matching HID report");
    assert_eq!(&rep.bytes[..rep.len as usize], &[9, 8, 7]);
    assert_eq!(hid.len(), 1);
}

#[test]
fn driver_registry_requires_exact_trial_receipt_before_install_and_supports_rollback() {
    let mut reg = DriverRegistry::default();
    let cap = vec![DriverCapability::SimDevice {
        device_id: 1,
        max_regs: SIM_REG_COUNT,
        allow_write: true,
    }];
    let v1 = sample_manifest(1, 0x10, cap.clone(), 0);
    let v2 = sample_manifest(2, 0x20, cap, 0);

    // Installing without a passing trial receipt is refused.
    assert!(reg.install(v1.clone(), false).is_err());

    // Failing trial does not authorize install.
    reg.record_trial(&v1, false, false, Some(6), String::from("#UD fault"))
        .unwrap();
    assert!(reg.install(v1.clone(), false).is_err());

    // Passing trial authorizes install of exact (revision, elf_sha256) only.
    reg.record_trial(&v1, false, true, None, String::from("probe ok"))
        .unwrap();
    reg.install(v1.clone(), false).unwrap();
    assert_eq!(reg.installed("sim-sensor").unwrap().revision, 1);

    // Upgrade to v2, verify duplicate install cannot clobber rollback, then roll back to v1.
    reg.record_trial(&v2, false, true, None, String::from("v2 probe ok"))
        .unwrap();
    reg.install(v2.clone(), false).unwrap();
    assert_eq!(reg.installed("sim-sensor").unwrap().revision, 2);
    assert!(reg.install(v2.clone(), false).is_err());
    reg.record_trial(&v2, false, true, None, String::from("v2 re-probe ok"))
        .unwrap();
    assert!(reg.install(v2, false).is_err());
    assert_eq!(reg.rollback("sim-sensor").unwrap(), 1);
    assert_eq!(reg.installed("sim-sensor").unwrap().revision, 1);
    assert!(reg.receipts().len() >= 5);
}

#[test]
fn grant_info_hid_wire_and_registry_persistence_roundtrip_and_reject_corruption() {
    // 1. GrantInfoEntry wire encoding reflects only active grants.
    let sim_manifest = sample_manifest(
        1,
        0x44,
        vec![DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 8,
            allow_write: true,
        }],
        0,
    );
    let mut table = GrantTable::from_manifest(&sim_manifest, false).unwrap();
    let encoded = table.encode_active_grants();
    assert_eq!(encoded.len(), GRANT_INFO_WIRE_LEN);
    let info = GrantInfoEntry::decode(&encoded).unwrap();
    assert_eq!(info.kind, GRANT_KIND_SIM);
    assert_eq!(info.flags, 1);
    assert_eq!(info.param0, 8);
    assert_eq!(info.param2, 1);
    assert!(table.revoke(info.handle));
    assert!(table.encode_active_grants().is_empty());

    // 2. HidReport wire roundtrip and non-destructive peek.
    let report = HidReport::new(0x0627, 0x0001, 0, &[1, 0x10, 0x20, 0x30, 0x40, 0]);
    let wire = report.encode();
    assert_eq!(wire.len(), HID_REPORT_WIRE_LEN);
    assert_eq!(HidReport::decode(&wire), Some(report));
    let mut q = HidQueue::default();
    q.push(report);
    assert_eq!(q.peek_matching(0x0627, 0x0001, 0), Some(report));
    assert_eq!(q.len(), 1);
    assert_eq!(q.pop_matching(0x0627, 0x0001, 0), Some(report));
    assert!(q.is_empty());

    // 3. Registry persistence preserves installed + rollback + receipts, drops unpromoted trials.
    let usb_v1 = DriverManifest {
        name: String::from("usb-tablet-drv"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: None,
        elf_sha256: [
            0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 1,
        ],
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
    };
    assert_eq!(driver_elf_filename(&usb_v1.elf_sha256), "DEADBEEF.DRV");
    let mut usb_v2 = usb_v1.clone();
    usb_v2.revision = 2;
    usb_v2.rollback_revision = Some(1);
    usb_v2.source_sha256 = Some([0xA2; 32]);
    usb_v2.elf_sha256[31] = 2;

    let mut reg = DriverRegistry::default();
    reg.record_trial(&usb_v1, false, true, None, String::from("v1 ok"))
        .unwrap();
    reg.install(usb_v1.clone(), false).unwrap();
    reg.record_trial(&usb_v2, false, true, None, String::from("v2 ok"))
        .unwrap();
    reg.install(usb_v2.clone(), false).unwrap();
    // Unpromoted trial of sim-sensor must NOT authorize install after persistence roundtrip.
    reg.record_trial(&sim_manifest, false, true, None, String::from("sim ok"))
        .unwrap();

    let blob = reg.encode().unwrap();
    let mut restored = DriverRegistry::decode(&blob).unwrap();
    assert_eq!(restored.installed("usb-tablet-drv"), Some(&usb_v2));
    assert!(restored.install(sim_manifest.clone(), false).is_err());
    assert_eq!(restored.rollback("usb-tablet-drv").unwrap(), 1);
    assert_eq!(restored.installed("usb-tablet-drv"), Some(&usb_v1));
    assert_eq!(restored.uninstall("usb-tablet-drv").unwrap(), usb_v1);
    assert!(restored.installed("usb-tablet-drv").is_none());

    // Tampered CRC / truncated blob fails closed.
    let mut bad = blob.clone();
    *bad.last_mut().unwrap() ^= 0xFF;
    assert!(DriverRegistry::decode(&bad).is_err());
    assert!(DriverRegistry::decode(&blob[..blob.len() - 4]).is_err());

    // Grant table encodes UsbHid capability properly.
    let usb_table = GrantTable::from_manifest(&usb_v1, false).unwrap();
    let usb_info = GrantInfoEntry::decode(&usb_table.encode_active_grants()).unwrap();
    assert_eq!(usb_info.kind, GRANT_KIND_USB_HID);
    assert_eq!(usb_info.param0, 0x0627);
    assert_eq!(usb_info.param1, 0x0001);
    assert_eq!(usb_info.flags, 0);

    // Receipt ring stays bounded at MAX_DRIVER_RECEIPTS.
    for i in 0..(MAX_DRIVER_RECEIPTS + 20) {
        restored.record_runtime_receipt("probe", &sim_manifest, true, None, format!("r{i}"));
    }
    assert_eq!(restored.receipts().len(), MAX_DRIVER_RECEIPTS);
}

fn sensor(rev: u32) -> DriverManifest {
    sample_manifest(
        rev,
        rev as u8,
        vec![DriverCapability::SimDevice {
            device_id: 1,
            max_regs: SIM_REG_COUNT,
            allow_write: true,
        }],
        0,
    )
}

fn promoted() -> DriverRegistry {
    let mut reg = DriverRegistry::new();
    for rev in 1..=2 {
        let m = sensor(rev);
        reg.record_trial(&m, false, true, None, "ok".into())
            .unwrap();
        reg.install(m, false).unwrap();
    }
    reg
}

#[test]
fn accepted_boot_output_cannot_prevent_saving_rollback() {
    let mut reg = promoted();
    reg.record_runtime_receipt("boot_restore", &sensor(2), true, None, "x".repeat(65_536));
    reg.rollback("sim-sensor").unwrap();
    let bytes = reg.encode().expect("persist rollback after a verbose boot");
    let restored = DriverRegistry::decode(&bytes).unwrap();
    assert_eq!(restored.installed("sim-sensor").unwrap().revision, 1);
    assert!(
        restored
            .receipts()
            .iter()
            .all(|r| r.detail.len() <= MAX_RECEIPT_DETAIL_BYTES)
    );
}

#[test]
fn multiple_boots_cannot_prevent_saving_uninstall_and_multibyte_utf8_truncates_safely() {
    let mut reg = promoted();
    // Multibyte 3-byte ('Ж') and 4-byte ('🚀') characters straddling MAX_RECEIPT_DETAIL_BYTES.
    let multi = format!("a{}", "Ж".repeat(300));
    let trunc = truncate_utf8_bytes(&multi, MAX_RECEIPT_DETAIL_BYTES);
    assert!(trunc.len() <= MAX_RECEIPT_DETAIL_BYTES);
    assert!(trunc.len() >= MAX_RECEIPT_DETAIL_BYTES - 3);
    assert!(trunc.is_char_boundary(trunc.len()));

    let emoji = format!("ab{}", "🚀".repeat(200));
    reg.record_runtime_receipt("boot_restore", &sensor(2), true, None, emoji);
    for _ in 0..6 {
        reg.record_runtime_receipt(
            "boot_restore",
            &sensor(2),
            true,
            None,
            "z".repeat(48 * 1024),
        );
    }
    reg.uninstall("sim-sensor").unwrap();
    let bytes = reg
        .encode()
        .expect("persist uninstall after several verbose boots");
    let restored = DriverRegistry::decode(&bytes).unwrap();
    assert!(restored.installed("sim-sensor").is_none());
}

#[test]
fn manifest_that_changes_after_trial_needs_its_own_trial_and_distinguishes_source_provenance() {
    let mut reg = DriverRegistry::new();
    let mut m = sensor(1);
    reg.record_trial(&m, false, true, None, "ok".into())
        .unwrap();

    // Changing source_sha256, capabilities, or switching to unknown source provenance MUST fail.
    let mut bad_src = m.clone();
    bad_src.source_sha256 = Some([22; 32]);
    assert!(reg.install(bad_src, false).is_err());

    let mut unknown_src = m.clone();
    unknown_src.source_sha256 = None;
    assert!(reg.install(unknown_src, false).is_err());

    let mut bad_caps = m.clone();
    bad_caps.capabilities = vec![DriverCapability::SimDevice {
        device_id: 1,
        max_regs: 4,
        allow_write: false,
    }];
    assert!(reg.install(bad_caps, false).is_err());

    // Zero Some([0; 32]) is rejected as MissingHash, while None is explicitly unknown provenance.
    let mut zero_src = m.clone();
    zero_src.source_sha256 = Some([0; 32]);
    assert_eq!(
        zero_src.validate(false),
        Err(DriverPolicyError::MissingHash)
    );

    m.source_sha256 = None;
    reg.record_trial(&m, false, true, None, "prebuilt ok".into())
        .unwrap();
    reg.install(m.clone(), false).unwrap();
    assert_eq!(reg.installed("sim-sensor").unwrap().source_sha256, None);
}

struct FakeDriverStoreIo {
    files: BTreeMap<String, Vec<u8>>,
    fail_next_write: bool,
}

impl FakeDriverStoreIo {
    fn new() -> Self {
        Self {
            files: BTreeMap::new(),
            fail_next_write: false,
        }
    }
}

impl DriverStoreIo for FakeDriverStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        match self.files.get(path) {
            None => Ok(None),
            Some(bytes) if bytes.len() > max_bytes => Err(String::from("bank exceeds limit")),
            Some(bytes) => Ok(Some(bytes.clone())),
        }
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        if self.fail_next_write {
            self.fail_next_write = false;
            // Simulate a torn write corrupting the target bank before failing.
            self.files
                .insert(String::from(path), b"TORN_CORRUPT".to_vec());
            return Err(String::from("simulated NVMe write failure"));
        }
        self.files.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

#[test]
fn two_bank_store_preserves_known_good_generation_across_corrupt_bank_and_failed_repair() {
    let mut io = FakeDriverStoreIo::new();
    let mut active_bank = None;

    // 1. Persist rev 1 to Bank 0 (gen=1), then rev 2 to Bank 1 (gen=2).
    let mut reg = DriverRegistry::new();
    let m1 = sensor(1);
    reg.record_trial(&m1, false, true, None, "v1".into())
        .unwrap();
    reg.install(m1, false).unwrap();
    active_bank = Some(persist_registry_to(&mut io, active_bank, &mut reg).unwrap());
    assert_eq!(active_bank, Some(0));
    assert_eq!(reg.generation(), 1);

    let m2 = sensor(2);
    reg.record_trial(&m2, false, true, None, "v2".into())
        .unwrap();
    reg.install(m2, false).unwrap();
    active_bank = Some(persist_registry_to(&mut io, active_bank, &mut reg).unwrap());
    assert_eq!(active_bank, Some(1));
    assert_eq!(reg.generation(), 2);

    // 2. Corrupt Bank 0 while Bank 1 holds the only valid generation (gen=2).
    io.files.insert(
        String::from(DRIVER_STORE_BANKS[0]),
        b"CORRUPT_PRIMARY".to_vec(),
    );
    let restored = restore_registry_from(&io);
    assert_eq!(restored.active_bank, Some(1));
    assert_eq!(restored.registry.generation(), 2);
    assert_eq!(
        restored.registry.installed("sim-sensor").unwrap().revision,
        2
    );

    // 3. Attempt a rollback repair write that FAILS mid-write on Bank 0: Bank 1 (gen=2) MUST stay
    //    completely untouched so the next boot still recovers gen=2 cleanly.
    let mut staged = restored.registry.clone();
    staged.rollback("sim-sensor").unwrap();
    io.fail_next_write = true;
    assert!(persist_registry_to(&mut io, restored.active_bank, &mut staged).is_err());

    let after_failed_repair = restore_registry_from(&io);
    assert_eq!(after_failed_repair.active_bank, Some(1));
    assert_eq!(after_failed_repair.registry.generation(), 2);
    assert_eq!(
        after_failed_repair
            .registry
            .installed("sim-sensor")
            .unwrap()
            .revision,
        2
    );

    // 4. Subsequent healthy repair succeeds onto Bank 0 (gen=3), advancing cleanly while keeping
    //    Bank 1 (gen=2) intact.
    let mut staged2 = after_failed_repair.registry.clone();
    staged2.rollback("sim-sensor").unwrap();
    let new_bank = persist_registry_to(&mut io, after_failed_repair.active_bank, &mut staged2)
        .expect("healthy repair write");
    assert_eq!(new_bank, 0);
    let final_restored = restore_registry_from(&io);
    assert_eq!(final_restored.active_bank, Some(0));
    assert_eq!(final_restored.registry.generation(), 3);
    assert_eq!(
        final_restored
            .registry
            .installed("sim-sensor")
            .unwrap()
            .revision,
        1
    );
}

#[test]
fn unreadable_destination_bank_or_newer_generation_is_never_overwritten() {
    struct FlakyDevice {
        inner: FakeDriverStoreIo,
        unreadable_bank1: bool,
    }
    impl DriverStoreIo for FlakyDevice {
        fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
            if self.unreadable_bank1 && path == DRIVER_STORE_BANKS[1] {
                return Err(String::from("simulated transient read error"));
            }
            self.inner.read_bank(path, max_bytes)
        }
        fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
            self.inner.write_bank(path, data)
        }
    }

    let mut io = FlakyDevice {
        inner: FakeDriverStoreIo::new(),
        unreadable_bank1: false,
    };
    let mut reg = DriverRegistry::new();
    let mut active = None;
    for rev in [1u32, 2] {
        let m = sensor(rev);
        reg.record_trial(&m, false, true, None, String::from("ok"))
            .unwrap();
        reg.install(m, false).unwrap();
        active = Some(persist_registry_to(&mut io, active, &mut reg).unwrap());
    }
    assert_eq!(active, Some(1));
    assert_eq!(reg.generation(), 2);

    // 1. Bank 1 suffers a transient read error at boot -> restore falls back to Bank 0 (gen=1, rev=1).
    io.unreadable_bank1 = true;
    let recovered = restore_registry_from(&io);
    assert_eq!(recovered.active_bank, Some(0));
    assert_eq!(recovered.registry.generation(), 1);
    assert_eq!(
        recovered.registry.installed("sim-sensor").unwrap().revision,
        1
    );

    // 2. While Bank 1 is still unreadable, attempting a save targeting Bank 1 MUST fail closed
    //    without overwriting Bank 1 or mutating generation.
    let mut stale_save = recovered.registry.clone();
    stale_save.uninstall("sim-sensor").unwrap();
    assert!(persist_registry_to(&mut io, recovered.active_bank, &mut stale_save).is_err());
    assert_eq!(stale_save.generation(), 1);

    // 3. Even after reads recover, saving stale base gen=1 onto Bank 1 (which holds newer gen=2)
    //    MUST fail closed so the newer rev=2 install is preserved.
    io.unreadable_bank1 = false;
    assert!(persist_registry_to(&mut io, recovered.active_bank, &mut stale_save).is_err());
    assert_eq!(stale_save.generation(), 1);

    let after = restore_registry_from(&io);
    assert_eq!(after.active_bank, Some(1));
    assert_eq!(after.registry.generation(), 2);
    assert_eq!(after.registry.installed("sim-sensor").unwrap().revision, 2);

    // 4. Conversely, if Bank 0 holds verified corrupt bytes (not a read error), repairing Bank 0
    //    from Bank 1 (gen=2) succeeds cleanly.
    io.inner.files.insert(
        String::from(DRIVER_STORE_BANKS[0]),
        b"VERIFIED_CORRUPT".to_vec(),
    );
    let mut repair = after.registry.clone();
    repair.rollback("sim-sensor").unwrap();
    let repaired_bank = persist_registry_to(&mut io, after.active_bank, &mut repair).unwrap();
    assert_eq!(repaired_bank, 0);
    assert_eq!(repair.generation(), 3);
}

#[test]
fn usb_interface_manifest_grants_control_validator_and_store_roundtrip() {
    let valid_manifest = DriverManifest {
        name: String::from("ftdi-serial"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x31; 32]),
        elf_sha256: [0x32; 32],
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
    };
    assert!(valid_manifest.validate(false).is_ok());

    // Reject empty UsbInterface permission set (neither control nor bulk).
    let mut empty_perms = valid_manifest.clone();
    empty_perms.capabilities = vec![DriverCapability::UsbInterface {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 0,
        allow_control: false,
        allow_bulk: false,
    }];
    assert_eq!(
        empty_perms.validate(false),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    // Reject cross-device VID/PID/interface mismatch and zero VID/PID.
    let mut wrong_iface = valid_manifest.clone();
    wrong_iface.capabilities = vec![DriverCapability::UsbInterface {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 1,
        allow_control: true,
        allow_bulk: true,
    }];
    assert_eq!(
        wrong_iface.validate(false),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    let mut zero_vid = valid_manifest.clone();
    zero_vid.device = DeviceMatch::UsbInterface {
        vendor_id: 0,
        product_id: 0x6001,
        interface: 0,
    };
    zero_vid.capabilities = vec![DriverCapability::UsbInterface {
        vendor_id: 0,
        product_id: 0x6001,
        interface: 0,
        allow_control: true,
        allow_bulk: true,
    }];
    assert_eq!(
        zero_vid.validate(false),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    // Control-only grant allows desc+control and denies bulk.
    let mut ctrl_only = valid_manifest.clone();
    ctrl_only.capabilities = vec![DriverCapability::UsbInterface {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 0,
        allow_control: true,
        allow_bulk: false,
    }];
    let mut table = GrantTable::from_manifest(&ctrl_only, false).unwrap();
    let encoded_grants = table.encode_active_grants();
    assert_eq!(encoded_grants.len(), GRANT_INFO_WIRE_LEN);
    let info = GrantInfoEntry::decode(&encoded_grants).unwrap();
    assert_eq!(info.kind, GRANT_KIND_USB_INTERFACE);
    assert_eq!(info.flags, USB_FLAG_ALLOW_CONTROL);
    assert_eq!(info.param0, 0x0403);
    assert_eq!(info.param1, 0x6001);
    assert_eq!(info.param2, 0);
    assert_eq!(table.check_usb_desc(info.handle), Ok((None, 0x0403, 0x6001, 0)));
    assert_eq!(
        table.check_usb_control(info.handle),
        Ok((None, 0x0403, 0x6001, 0))
    );
    assert_eq!(table.check_usb_bulk(info.handle), Err(EACCES));
    assert_eq!(table.unauthorized_attempts, 1);

    // Bulk-only grant allows desc+bulk and denies control.
    let mut bulk_only = valid_manifest.clone();
    bulk_only.capabilities = vec![DriverCapability::UsbInterface {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 0,
        allow_control: false,
        allow_bulk: true,
    }];
    let mut bulk_table = GrantTable::from_manifest(&bulk_only, false).unwrap();
    let bulk_info = GrantInfoEntry::decode(&bulk_table.encode_active_grants()).unwrap();
    assert_eq!(bulk_info.flags, USB_FLAG_ALLOW_BULK);
    assert_eq!(
        bulk_table.check_usb_bulk(bulk_info.handle),
        Ok((None, 0x0403, 0x6001, 0))
    );
    assert_eq!(bulk_table.check_usb_control(bulk_info.handle), Err(EACCES));
    bulk_table.revoke_all();
    assert_eq!(bulk_table.check_usb_bulk(bulk_info.handle), Err(EACCES));

    // Validate USB SETUP packet policy thoroughly.
    let eps = [0x81u8, 0x02u8];
    assert!(validate_usb_control_setup([0x80, 6, 0, 1, 0, 0, 18, 0], 0, &eps, 1).is_ok());
    assert!(validate_usb_control_setup([0x81, 0, 0, 0, 0, 0, 2, 0], 0, &eps, 2).is_ok());
    assert!(validate_usb_control_setup([0x82, 0, 0, 0, 0x81, 0, 2, 0], 0, &eps, 2).is_ok());
    assert!(validate_usb_control_setup([0x21, 0x20, 0, 0, 0, 0, 7, 0], 0, &eps, 2).is_ok());
    assert!(validate_usb_control_setup([0x41, 0x01, 0, 0, 0, 0, 0, 0], 0, &eps, 2).is_ok());
    assert!(validate_usb_control_setup([0x42, 0x01, 0, 0, 0x02, 0, 0, 0], 0, &eps, 2).is_ok());
    assert!(validate_usb_control_setup([0x40, 0x03, 0x1A, 0, 0, 0, 0, 0], 0, &eps, 1).is_ok());
    assert_eq!(
        validate_usb_control_setup([0x40, 0x03, 0x1A, 0, 0, 0, 0, 0], 0, &eps, 2),
        Err(EACCES)
    );
    for denied in [
        [0x00, 5, 2, 0, 0, 0, 0, 0],
        [0x00, 9, 1, 0, 0, 0, 0, 0],
        [0x00, 3, 1, 0, 0, 0, 0, 0],
        [0x02, 1, 0, 0, 0x81, 0, 0, 0],
        [0x01, 11, 1, 0, 0, 0, 0, 0],
        [0x81, 0, 0, 0, 1, 0, 2, 0],
        [0x82, 0, 0, 0, 0x83, 0, 2, 0],
        [0x21, 0x20, 0, 0, 1, 0, 7, 0],
        [0x42, 0x01, 0, 0, 0x07, 0, 0, 0],
        [0x20, 0x00, 0, 0, 0, 0, 0, 0],
        [0x60, 0x00, 0, 0, 0, 0, 0, 0],
        [0x43, 0x00, 0, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(
            validate_usb_control_setup(denied, 0, &eps, 1),
            Err(EACCES),
            "expected EACCES for setup {denied:02x?}"
        );
    }
    let over = (USB_MAX_CONTROL_LEN as u16 + 1).to_le_bytes();
    assert_eq!(
        validate_usb_control_setup([0x80, 6, 0, 1, 0, 0, over[0], over[1]], 0, &eps, 1),
        Err(EINVAL)
    );

    // Wire codec roundtrips and reserved-byte enforcement.
    let desc = UsbInterfaceDesc {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 0,
        class: 0xFF,
        subclass: 0xFF,
        protocol: 0xFF,
        speed: 1,
        device_interface_count: 1,
        endpoints: vec![
            UsbEndpointDesc {
                ep_addr: 0x81,
                attrs: 2,
                mps: 64,
                burst: 0,
                interval: 0,
            },
            UsbEndpointDesc {
                ep_addr: 0x02,
                attrs: 2,
                mps: 64,
                burst: 0,
                interval: 0,
            },
        ],
    };
    let mut enc_desc = desc.encode();
    assert_eq!(UsbInterfaceDesc::decode(&enc_desc), Some(desc.clone()));
    enc_desc[11] = 1;
    assert_eq!(UsbInterfaceDesc::decode(&enc_desc), None);

    let ctrl_hdr = UsbControlReqHeader::new(0x40, 0x03, 0x001A, 0, 0, 25);
    let mut enc_ctrl = ctrl_hdr.encode();
    assert_eq!(UsbControlReqHeader::decode(&enc_ctrl), Some(ctrl_hdr));
    enc_ctrl[12] = 1;
    assert_eq!(UsbControlReqHeader::decode(&enc_ctrl), None);

    let bulk_hdr = UsbBulkReqHeader {
        ep_addr: 0x81,
        timeout_ms: 15,
    };
    let mut enc_bulk = bulk_hdr.encode();
    assert_eq!(UsbBulkReqHeader::decode(&enc_bulk), Some(bulk_hdr));
    enc_bulk[2] = 0xFF;
    assert_eq!(UsbBulkReqHeader::decode(&enc_bulk), None);

    // Two-bank store persistence roundtrip with UsbInterface manifest.
    let mut io = FakeDriverStoreIo::new();
    let mut reg = DriverRegistry::new();
    reg.record_trial(&valid_manifest, false, true, None, String::from("ok"))
        .unwrap();
    reg.install(valid_manifest.clone(), false).unwrap();
    let bank = persist_registry_to(&mut io, None, &mut reg).unwrap();
    assert_eq!(bank, 0);
    let restored = restore_registry_from(&io);
    assert_eq!(restored.active_bank, Some(0));
    assert_eq!(
        restored.registry.installed("ftdi-serial"),
        Some(&valid_manifest)
    );
}

#[test]
fn pci_mmio_and_dma_grants_enforce_exact_bdf_alignment_bounds_and_persistence() {
    let edu_manifest = DriverManifest {
        name: String::from("pci-edu-drv"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x55; 32]),
        elf_sha256: [0x66; 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x1234,
            device_id: 0x11E8,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus: 0,
                dev: 4,
                func: 0,
                bar_index: 0,
                max_bytes: 0x10_0000,
                allow_write: true,
            },
            DriverCapability::PciDma {
                bus: 0,
                dev: 4,
                func: 0,
                max_dma_bytes: 4096,
                iommu_required: true,
            },
        ],
        dma_budget_bytes: 4096,
        launch_mode: DriverLaunchMode::OneShot,
    };
    assert_eq!(
        edu_manifest.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    );
    assert_eq!(edu_manifest.validate(true), Ok(()));

    // Read-only PciMmio without DMA is valid even without IOMMU hardware.
    let ro_manifest = DriverManifest {
        name: String::from("pci-edu-ro"),
        capabilities: vec![DriverCapability::PciMmio {
            bus: 0,
            dev: 4,
            func: 0,
            bar_index: 0,
            max_bytes: 256,
            allow_write: false,
        }],
        dma_budget_bytes: 0,
        ..edu_manifest.clone()
    };
    assert_eq!(ro_manifest.validate(false), Ok(()));

    // Cross-BDF PCI capabilities, duplicate BARs, unaligned DMA/MMIO sizes, and bad BAR index fail.
    let mut cross_bdf = edu_manifest.clone();
    cross_bdf.capabilities[1] = DriverCapability::PciDma {
        bus: 0,
        dev: 5,
        func: 0,
        max_dma_bytes: 4096,
        iommu_required: true,
    };
    assert_eq!(
        cross_bdf.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    let mut dup_bar = ro_manifest.clone();
    dup_bar.capabilities.push(DriverCapability::PciMmio {
        bus: 0,
        dev: 4,
        func: 0,
        bar_index: 0,
        max_bytes: 512,
        allow_write: true,
    });
    assert_eq!(
        dup_bar.validate(false),
        Err(DriverPolicyError::DuplicateCapability)
    );

    let mut bad_mmio_len = ro_manifest.clone();
    bad_mmio_len.capabilities[0] = DriverCapability::PciMmio {
        bus: 0,
        dev: 4,
        func: 0,
        bar_index: 0,
        max_bytes: MAX_DRIVER_MMIO_BYTES + 4,
        allow_write: false,
    };
    assert_eq!(
        bad_mmio_len.validate(false),
        Err(DriverPolicyError::InvalidRegisterBounds)
    );

    let mut bad_dma_align = edu_manifest.clone();
    bad_dma_align.capabilities[1] = DriverCapability::PciDma {
        bus: 0,
        dev: 4,
        func: 0,
        max_dma_bytes: 2048,
        iommu_required: true,
    };
    assert_eq!(
        bad_dma_align.validate(true),
        Err(DriverPolicyError::DmaBudgetExceeded)
    );

    // Grant table encodes PciMmio + PciDma, enforces alignment/bounds/RO and exact active BDF.
    let mut table = GrantTable::from_manifest(&edu_manifest, true).unwrap();
    let spec = table.pci_grant_spec().expect("pci grant spec");
    assert_eq!((spec.bus, spec.dev, spec.func), (0, 4, 0));
    assert_eq!(spec.mmio_bars, vec![(0, 0x10_0000, true)]);
    assert_eq!(spec.dma_bytes, Some(4096));

    let raw = table.encode_active_grants();
    let entries: Vec<GrantInfoEntry> = raw
        .as_chunks::<GRANT_INFO_WIRE_LEN>()
        .0
        .iter()
        .map(|c| GrantInfoEntry::decode(c).unwrap())
        .collect();
    let mmio_h = entries
        .iter()
        .find(|e| e.kind == GRANT_KIND_PCI_MMIO)
        .unwrap();
    let dma_h = entries
        .iter()
        .find(|e| e.kind == GRANT_KIND_PCI_DMA)
        .unwrap();
    assert_eq!(mmio_h.flags, PCI_MMIO_FLAG_ALLOW_WRITE);
    assert_eq!(mmio_h.param0, 0x0020);
    assert_eq!(mmio_h.param1, 0);
    assert_eq!(mmio_h.param2, 0x10_0000);

    // Valid aligned MMIO passes; unaligned, invalid width, OOB, and wrong handle fail.
    let ok_req = PciMmioReq {
        offset: 0x80,
        width: 8,
        value: 0x10000,
    };
    assert_eq!(table.check_pci_mmio_read(mmio_h.handle, ok_req), Ok((0, 4, 0, 0)));
    assert_eq!(table.check_pci_mmio_write(mmio_h.handle, ok_req), Ok((0, 4, 0, 0)));
    assert_eq!(
        table.check_pci_mmio_read(
            mmio_h.handle,
            PciMmioReq {
                offset: 0x84,
                width: 8,
                value: 0
            }
        ),
        Err(EACCES)
    );
    assert_eq!(
        table.check_pci_mmio_read(
            mmio_h.handle,
            PciMmioReq {
                offset: 0x00,
                width: 3,
                value: 0
            }
        ),
        Err(EACCES)
    );
    assert_eq!(
        table.check_pci_mmio_read(
            mmio_h.handle,
            PciMmioReq {
                offset: 0x10_0000,
                width: 4,
                value: 0
            }
        ),
        Err(EACCES)
    );
    assert_eq!(table.check_pci_mmio_read(dma_h.handle, ok_req), Err(EACCES));

    // DMA grants MUST match the exact active isolated BDF (00:04.0), never None or a sibling BDF!
    assert_eq!(table.check_pci_dma_info(dma_h.handle, None), Err(EACCES));
    assert_eq!(
        table.check_pci_dma_info(dma_h.handle, Some((0, 5, 0))),
        Err(EACCES)
    );
    assert_eq!(
        table.check_pci_dma_info(dma_h.handle, Some((0, 4, 0))),
        Ok((0, 4, 0, 4096))
    );
    assert_eq!(
        table.check_pci_dma_copy(dma_h.handle, 0, 256, Some((0, 4, 0))),
        Ok((0, 4, 0))
    );
    assert_eq!(
        table.check_pci_dma_copy(dma_h.handle, 0, 256, Some((0, 5, 0))),
        Err(EACCES)
    );
    assert_eq!(
        table.check_pci_dma_copy(dma_h.handle, 4000, 256, Some((0, 4, 0))),
        Err(EACCES)
    );
    assert_eq!(
        table.check_pci_dma_copy(dma_h.handle, 0, MAX_PCI_DMA_COPY_LEN + 1, Some((0, 4, 0))),
        Err(EACCES)
    );
    assert_eq!(
        table.authorize_dma_for_bdf(dma_h.handle, 4096, Some((0, 5, 0))),
        Err(EACCES)
    );
    assert_eq!(
        table.authorize_dma_for_bdf(dma_h.handle, 4096, Some((0, 4, 0))),
        Ok((0, 4, 0))
    );

    // Read-only PciMmio denies writes.
    let mut ro_table = GrantTable::from_manifest(&ro_manifest, false).unwrap();
    let ro_h = GrantInfoEntry::decode(&ro_table.encode_active_grants())
        .unwrap()
        .handle;
    assert_eq!(
        ro_table.check_pci_mmio_read(
            ro_h,
            PciMmioReq {
                offset: 0,
                width: 4,
                value: 0
            }
        ),
        Ok((0, 4, 0, 0))
    );
    assert_eq!(
        ro_table.check_pci_mmio_write(
            ro_h,
            PciMmioReq {
                offset: 4,
                width: 4,
                value: 1
            }
        ),
        Err(EACCES)
    );

    // Wire roundtrips reject non-zero reserved bytes.
    let mut mmio_wire = ok_req.encode();
    assert_eq!(PciMmioReq::decode(&mmio_wire), Some(ok_req));
    mmio_wire[5] = 1;
    assert_eq!(PciMmioReq::decode(&mmio_wire), None);

    let dma_info = PciDmaInfo {
        iova_base: 0x10000,
        mapped_bytes: 4096,
        bdf_devid: 0x0020,
        flags: 1,
    };
    let mut info_wire = dma_info.encode();
    assert_eq!(PciDmaInfo::decode(&info_wire), Some(dma_info));
    info_wire[20] = 7;
    assert_eq!(PciDmaInfo::decode(&info_wire), None);

    let buf_hdr = PciDmaBufHeader {
        offset: 256,
        len: 128,
    };
    assert_eq!(PciDmaBufHeader::decode(&buf_hdr.encode()), Some(buf_hdr));

    // Persistence roundtrip preserves PciMmio + PciDma manifests cleanly.
    let mut io = FakeDriverStoreIo::new();
    let mut reg = DriverRegistry::new();
    reg.record_trial(&edu_manifest, true, true, None, String::from("ok"))
        .unwrap();
    reg.install(edu_manifest.clone(), true).unwrap();
    assert_eq!(persist_registry_to(&mut io, None, &mut reg).unwrap(), 0);
    let restored = restore_registry_from(&io);
    assert_eq!(
        restored.registry.installed("pci-edu-drv"),
        Some(&edu_manifest)
    );
}

#[test]
fn pci_irq_capability_enforces_iommu_single_bdf_handle_isolation_and_persistence() {
    let irq_only = DriverManifest {
        name: String::from("pci-edu-irq"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x71; 32]),
        elf_sha256: [0x72; 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x1234,
            device_id: 0x11E8,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus: 0,
                dev: 4,
                func: 0,
                bar_index: 0,
                max_bytes: 0x10_0000,
                allow_write: true,
            },
            DriverCapability::PciIrq {
                bus: 0,
                dev: 4,
                func: 0,
            },
        ],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::OneShot,
    };

    // PciIrq requires Bus Master for MSI writes, so it MUST fail closed without IOMMU even when
    // dma_budget_bytes == 0.
    assert_eq!(
        irq_only.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    );
    assert_eq!(irq_only.validate(true), Ok(()));

    // Reject Sim IrqNotify on PCI device, cross-BDF PciIrq, invalid BDF, and duplicate PciIrq.
    let mut wrong_irq_kind = irq_only.clone();
    wrong_irq_kind.capabilities[1] = DriverCapability::IrqNotify { device_id: 1 };
    assert_eq!(
        wrong_irq_kind.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    let mut cross_bdf = irq_only.clone();
    cross_bdf.capabilities[1] = DriverCapability::PciIrq {
        bus: 0,
        dev: 5,
        func: 0,
    };
    assert_eq!(
        cross_bdf.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    let mut bad_bdf = irq_only.clone();
    bad_bdf.capabilities = vec![DriverCapability::PciIrq {
        bus: 0,
        dev: 32,
        func: 0,
    }];
    assert_eq!(
        bad_bdf.validate(true),
        Err(DriverPolicyError::CapabilityDeviceMismatch)
    );

    let mut dup_irq = irq_only.clone();
    dup_irq.capabilities.push(DriverCapability::PciIrq {
        bus: 0,
        dev: 4,
        func: 0,
    });
    assert_eq!(
        dup_irq.validate(true),
        Err(DriverPolicyError::DuplicateCapability)
    );

    // GrantTable encodes GRANT_KIND_PCI_IRQ, reports pci_grant_spec().irq == true, and authorizes
    // DRV_OP_IRQ_POLL strictly on the PciIrq handle (rejecting PciMmio and revoked handles).
    let mut grants = GrantTable::from_manifest(&irq_only, true).unwrap();
    let spec = grants.pci_grant_spec().unwrap();
    assert_eq!((spec.bus, spec.dev, spec.func), (0, 4, 0));
    assert_eq!(spec.dma_bytes, None);
    assert!(spec.irq);

    let encoded = grants.encode_active_grants();
    let entries: Vec<_> = encoded
        .as_chunks::<GRANT_INFO_WIRE_LEN>()
        .0
        .iter()
        .map(|c| GrantInfoEntry::decode(c).unwrap())
        .collect();
    let mmio_h = entries
        .iter()
        .find(|e| e.kind == GRANT_KIND_PCI_MMIO)
        .unwrap()
        .handle;
    let irq_h = entries
        .iter()
        .find(|e| e.kind == GRANT_KIND_PCI_IRQ)
        .unwrap();
    assert_eq!(irq_h.param0, 0x0020);

    assert_eq!(grants.authorize_irq_target(mmio_h), Err(EACCES));
    assert_eq!(
        grants.authorize_irq_target(irq_h.handle),
        Ok(IrqGrantTarget::Pci {
            bus: 0,
            dev: 4,
            func: 0,
        })
    );
    assert!(grants.revoke(irq_h.handle));
    assert_eq!(grants.authorize_irq_target(irq_h.handle), Err(EACCES));

    // Persistence roundtrip preserves PciMmio + PciIrq cleanly.
    let mut io = FakeDriverStoreIo::new();
    let mut reg = DriverRegistry::new();
    reg.record_trial(&irq_only, true, true, None, String::from("ok"))
        .unwrap();
    reg.install(irq_only.clone(), true).unwrap();
    assert_eq!(persist_registry_to(&mut io, None, &mut reg).unwrap(), 0);
    let restored = restore_registry_from(&io);
    assert_eq!(restored.registry.installed("pci-edu-irq"), Some(&irq_only));
}

#[test]
fn driver_service_channel_bounds_peek_commit_forgery_cancel_and_abort() {
    let hdr = ServiceIpcHeader {
        req_id: 7,
        status: -2,
        payload_len: 128,
    };
    assert_eq!(ServiceIpcHeader::decode(&hdr.encode()), Some(hdr));
    assert_eq!(
        ServiceIpcHeader::decode(
            &ServiceIpcHeader {
                req_id: 0,
                status: 0,
                payload_len: 4
            }
            .encode()
        ),
        None
    );
    assert_eq!(
        ServiceIpcHeader::decode(
            &ServiceIpcHeader {
                req_id: 1,
                status: 0,
                payload_len: (SVC_MAX_PAYLOAD_LEN + 1) as u32
            }
            .encode()
        ),
        None
    );

    let mut ch = ServiceChannel::new(42);
    assert_eq!(
        ch.enqueue_request(0, b"bad".to_vec()),
        Err("invalid zero service request id")
    );
    assert!(ch.enqueue_request(1, vec![0u8; SVC_MAX_PAYLOAD_LEN + 1]).is_err());

    for id in 1..=(SVC_MAX_PENDING_REQS as u64) {
        ch.enqueue_request(id, format!("req-{id}").into_bytes())
            .unwrap();
    }
    assert!(ch.enqueue_request(99, b"overflow".to_vec()).is_err());

    // Peek does NOT dequeue (so EFAULT/ENOSPC during Ring-3 write never drops a request).
    assert_eq!(ch.peek_next_request(), Some((1, b"req-1".as_slice())));
    assert_eq!(ch.peek_next_request(), Some((1, b"req-1".as_slice())));
    assert!(!ch.commit_in_flight(2));
    assert!(ch.commit_in_flight(1));
    assert_eq!(ch.in_flight_id(), Some(1));
    assert_eq!(ch.peek_next_request(), None);

    // Forged/wrong req_id and oversized replies fail closed with EINVAL.
    assert_eq!(ch.submit_reply(2, 0, b"wrong".to_vec()), Err(EINVAL));
    assert_eq!(ch.submit_reply(0, 0, b"zero".to_vec()), Err(EINVAL));
    assert_eq!(
        ch.submit_reply(1, 0, vec![0u8; SVC_MAX_PAYLOAD_LEN + 1]),
        Err(EINVAL)
    );
    assert_eq!(ch.submit_reply(1, 0, b"ok-1".to_vec()), Ok(()));
    assert_eq!(ch.requests_handled(), 1);
    assert_eq!(ch.submit_reply(1, 0, b"dup".to_vec()), Err(EINVAL));
    let r1 = ch.peek_reply(1).unwrap();
    assert!(r1.ok && r1.instance_id == 42 && r1.payload == b"ok-1");

    // Explicit cancellation works for both queued and in-flight requests.
    // For an in-flight request, physical ownership stays held until the matching late reply
    // arrives (discarded with Ok(()) without overwriting the caller's terminal cancelled reply).
    assert!(ch.cancel_request(3));
    assert!(!ch.is_pending(3));
    assert_eq!(
        ch.peek_reply(3).unwrap().error.as_deref(),
        Some("request cancelled")
    );
    assert!(ch.commit_in_flight(2));
    assert!(ch.cancel_request(2));
    assert!(!ch.cancel_request(2));
    assert!(!ch.is_pending(2));
    assert_eq!(ch.in_flight_id(), Some(2));
    assert_eq!(ch.peek_next_request(), None);
    assert_eq!(
        ch.peek_reply(2).unwrap().error.as_deref(),
        Some("request cancelled")
    );
    // Forged replies remain rejected while #2 is physically in flight; the matching late reply
    // succeeds cleanly, releases in_flight, preserves "request cancelled", and rejects duplicates.
    assert_eq!(ch.submit_reply(4, 0, b"forged".to_vec()), Err(EINVAL));
    assert_eq!(ch.submit_reply(2, 0, b"late".to_vec()), Ok(()));
    assert_eq!(ch.in_flight_id(), None);
    assert_eq!(ch.requests_handled(), 1);
    assert_eq!(
        ch.peek_reply(2).unwrap().error.as_deref(),
        Some("request cancelled")
    );
    assert_eq!(ch.submit_reply(2, 0, b"dup-late".to_vec()), Err(EINVAL));
    // Next queued request (#4) now dispatches immediately.
    assert_eq!(ch.peek_next_request(), Some((4, b"req-4".as_slice())));

    // Cancelling #4 in flight followed by abort_all clears physical in_flight WITHOUT recording a
    // second abort reply for #4, while still aborting remaining queued requests (#5..#8).
    assert!(ch.commit_in_flight(4));
    assert!(ch.cancel_request(4));
    assert_eq!(ch.in_flight_id(), Some(4));
    let aborted = ch.abort_all("service crashed");
    assert_eq!(aborted.len(), 4);
    assert!(!ch.has_work());
    assert_eq!(ch.in_flight_id(), None);
    assert_eq!(
        ch.peek_reply(4).unwrap().error.as_deref(),
        Some("request cancelled")
    );
    assert_eq!(
        ch.peek_reply(5).unwrap().error.as_deref(),
        Some("service crashed")
    );
}

#[test]
fn driver_service_restart_policy_and_v2_to_v3_launch_mode_persistence() {
    let mut policy = ServiceRestartPolicy::new(MAX_SERVICE_RESTARTS);
    policy.on_manual_start().unwrap();
    assert_eq!(policy.state, ServiceRunState::Running);

    let mut now = 1_000_000_000u64;
    for attempt in 1..=MAX_SERVICE_RESTARTS {
        let dec = policy.on_unexpected_exit(now, false);
        let expected_delay = SERVICE_BACKOFF_BASE_NS << (attempt - 1);
        assert_eq!(
            dec,
            RestartDecision::ScheduleRestartAt {
                attempt,
                restart_at_ns: now + expected_delay,
            }
        );
        assert_eq!(policy.state, ServiceRunState::Backoff);
        assert!(!policy.restart_due(now + expected_delay - 1));
        assert!(policy.restart_due(now + expected_delay));
        now += expected_delay;
        policy.on_restart_launched();
        assert_eq!(policy.state, ServiceRunState::Running);
    }

    assert_eq!(
        policy.on_unexpected_exit(now, false),
        RestartDecision::GiveUpFaulted
    );
    assert_eq!(policy.state, ServiceRunState::Faulted);
    assert!(!policy.restart_due(u64::MAX));

    policy.on_manual_start().unwrap();
    assert_eq!(policy.restarts, 0);
    policy.on_manual_stop(false);
    assert_eq!(policy.state, ServiceRunState::Stopped);

    policy.on_manual_start().unwrap();
    assert_eq!(
        policy.on_unexpected_exit(now, true),
        RestartDecision::QuarantineForever
    );
    assert_eq!(policy.state, ServiceRunState::Quarantined);
    assert!(policy.on_manual_start().is_err());

    // Service launch_mode persists across two-bank store encode/decode (CRNDRV03).
    let mut svc_manifest = sample_manifest(
        1,
        0x91,
        vec![DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 16,
            allow_write: true,
        }],
        0,
    );
    svc_manifest.launch_mode = DriverLaunchMode::Service;
    let mut reg = DriverRegistry::new();
    reg.record_trial(&svc_manifest, false, true, None, String::from("ok"))
        .unwrap();
    reg.install(svc_manifest.clone(), false).unwrap();
    let mut io = FakeDriverStoreIo::new();
    assert_eq!(persist_registry_to(&mut io, None, &mut reg).unwrap(), 0);
    let restored = restore_registry_from(&io);
    assert_eq!(
        restored.registry.installed("sim-sensor").unwrap().launch_mode,
        DriverLaunchMode::Service
    );

    // Construct an exact legacy CRNDRV02 store blob containing an installed Sim driver (no
    // launch_mode byte) and verify backwards-compatible decode into DriverLaunchMode::OneShot.
    let mut legacy_payload = Vec::new();
    legacy_payload.extend_from_slice(&5u64.to_le_bytes()); // generation = 5
    legacy_payload.extend_from_slice(&1u32.to_le_bytes()); // 1 installed driver
    legacy_payload.extend_from_slice(&(10u16).to_le_bytes());
    legacy_payload.extend_from_slice(b"sim-legacy");
    legacy_payload.extend_from_slice(&DRIVER_ABI_VERSION.to_le_bytes());
    legacy_payload.extend_from_slice(&1u32.to_le_bytes()); // rev = 1
    legacy_payload.push(0); // rollback = None
    legacy_payload.push(0); // source_sha256 = None
    legacy_payload.extend_from_slice(&[0xAB; 32]); // elf_sha256
    legacy_payload.push(1); // DeviceMatch::Sim
    legacy_payload.extend_from_slice(&1u32.to_le_bytes()); // device_id = 1
    legacy_payload.extend_from_slice(&0u64.to_le_bytes()); // dma_budget = 0
    legacy_payload.push(1); // 1 capability
    legacy_payload.push(GRANT_KIND_SIM);
    legacy_payload.extend_from_slice(&1u32.to_le_bytes());
    legacy_payload.extend_from_slice(&16u16.to_le_bytes());
    legacy_payload.push(1); // allow_write = true
    legacy_payload.push(0); // previous = None
    legacy_payload.extend_from_slice(&0u32.to_le_bytes()); // 0 receipts
    let mut legacy_blob = Vec::with_capacity(12 + legacy_payload.len());
    legacy_blob.extend_from_slice(DRIVER_STORE_MAGIC_V2);
    legacy_blob.extend_from_slice(&crc32_ieee(&legacy_payload).to_le_bytes());
    legacy_blob.extend_from_slice(&legacy_payload);
    let decoded_v2 = DriverRegistry::decode(&legacy_blob).unwrap();
    assert_eq!(decoded_v2.generation(), 5);
    let legacy_installed = decoded_v2.installed("sim-legacy").unwrap();
    assert_eq!(legacy_installed.launch_mode, DriverLaunchMode::OneShot);
    assert_eq!(legacy_installed.revision, 1);
}

#[test]
fn driver_service_binary_hex_ipc_roundtrip_and_validation() {
    use cranos_runtime::driver_service::{decode_hex_bytes, encode_hex_bytes};

    // Lossless roundtrip of an arbitrary non-UTF-8 L2 Ethernet frame containing 0x00/0x80/0xFE/0xFF.
    let frame: Vec<u8> = vec![
        0x02, 0x42, 0xAC, 0x11, 0x00, 0x99, // dst MAC
        0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC, // src MAC
        0x88, 0xB5, // EtherType 0x88B5
        0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF, // arbitrary binary payload
    ];
    let hex = encode_hex_bytes(&frame);
    assert_eq!(hex, "0242ac110099525400aabbcc88b500017f80feff");
    assert_eq!(decode_hex_bytes(&hex, SVC_MAX_PAYLOAD_LEN).unwrap(), frame);
    assert_eq!(
        decode_hex_bytes(&hex.to_ascii_uppercase(), SVC_MAX_PAYLOAD_LEN).unwrap(),
        frame
    );
    assert_eq!(decode_hex_bytes("", SVC_MAX_PAYLOAD_LEN).unwrap(), Vec::<u8>::new());

    // Negative hex validation: odd length, non-hex char, and exceeding max_bytes.
    assert!(decode_hex_bytes("abc", SVC_MAX_PAYLOAD_LEN).is_err());
    assert!(decode_hex_bytes("0g", SVC_MAX_PAYLOAD_LEN).is_err());
    assert!(decode_hex_bytes("001122", 2).is_err());

    let mut ch = ServiceChannel::new(42);
    ch.enqueue_request(1, frame.clone()).unwrap();
    assert_eq!(ch.peek_next_request(), Some((1, frame.as_slice())));
    assert!(ch.commit_in_flight(1));
    let mut reply_frame = frame.clone();
    reply_frame.extend_from_slice(&[0xCA, 0xFE, 0x00, 0xFF]);
    ch.submit_reply(1, 0, reply_frame.clone()).unwrap();
    let rep = ch.peek_reply(1).unwrap();
    assert!(rep.ok);
    assert_eq!(rep.payload, reply_frame);
    assert_eq!(encode_hex_bytes(&rep.payload), format!("{hex}cafe00ff"));
}

#[test]
fn pci_cfg_read_allows_caps_and_blocks_bar_rom_hpas() {
    // Read-only PCI config checks allow ID/Class/CapPtr/Capability space while blocking BAR/ROM
    // HPAs (`0x10..=0x28`, `0x30`), unaligned/OOB offsets, and non-PciMmio handles.
    let mut pci_manifest = sample_manifest(
        1,
        0xA5,
        vec![
            DriverCapability::PciMmio {
                bus: 0,
                dev: 9,
                func: 0,
                bar_index: 4,
                max_bytes: 0x4000,
                allow_write: true,
            },
            DriverCapability::PciIrq {
                bus: 0,
                dev: 9,
                func: 0,
            },
        ],
        0,
    );
    pci_manifest.device = DeviceMatch::Pci {
        vendor_id: 0x1AF4,
        device_id: 0x1042,
    };
    let mut grants = GrantTable::from_manifest(&pci_manifest, true).unwrap();
    let encoded = grants.encode_active_grants();
    let infos: Vec<GrantInfoEntry> = encoded
        .as_chunks::<GRANT_INFO_WIRE_LEN>()
        .0
        .iter()
        .map(|c| GrantInfoEntry::decode(c).unwrap())
        .collect();
    let mmio_h = infos.iter().find(|e| e.kind == GRANT_KIND_PCI_MMIO).unwrap().handle;
    let irq_h = infos.iter().find(|e| e.kind == GRANT_KIND_PCI_IRQ).unwrap().handle;
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0x00), Ok((0, 9, 0)));
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0x34), Ok((0, 9, 0)));
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0x40), Ok((0, 9, 0)));
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0xFC), Ok((0, 9, 0)));
    for blocked in [0x10u32, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x28, 0x30] {
        assert_eq!(grants.check_pci_cfg_read(mmio_h, blocked), Err(EACCES));
    }
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0x02), Err(EINVAL));
    assert_eq!(grants.check_pci_cfg_read(mmio_h, 0x100), Err(EINVAL));
    assert_eq!(grants.check_pci_cfg_read(irq_h, 0x00), Err(EACCES));
}
