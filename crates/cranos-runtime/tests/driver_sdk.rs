use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverManifest, DriverPolicyError,
    DriverRegistry, GRANT_INFO_WIRE_LEN, GRANT_KIND_SIM, GRANT_KIND_USB_HID, GrantHandle,
    GrantInfoEntry, GrantTable, HID_REPORT_WIRE_LEN, HidQueue, HidReport, MAX_DRIVER_DMA_BYTES,
    MAX_DRIVER_RECEIPTS, SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_COUNT,
    SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_STATUS, SIM_REG_VENDOR, SIM_STATUS_IRQ_PENDING,
    SIM_STATUS_READY, SIM_VENDOR_ID, SimDevice, SimFaultMode, driver_elf_filename,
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
        source_sha256: [hash_byte; 32],
        elf_sha256: [hash_byte.wrapping_add(1); 32],
        device: DeviceMatch::Sim { device_id: 1 },
        capabilities: caps,
        dma_budget_bytes: dma,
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
        source_sha256: [hash_byte; 32],
        elf_sha256: [hash_byte.wrapping_add(1); 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x8086,
            device_id: 0x100e,
        },
        capabilities: caps,
        dma_budget_bytes: dma,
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

    // Excessive DMA budget and bad ABI version are rejected.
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
        source_sha256: [0xA1; 32],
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
    };
    assert_eq!(driver_elf_filename(&usb_v1.elf_sha256), "DEADBEEF.DRV");
    let mut usb_v2 = usb_v1.clone();
    usb_v2.revision = 2;
    usb_v2.rollback_revision = Some(1);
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
