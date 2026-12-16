use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverManifest, DriverPolicyError,
    DriverRegistry, GrantHandle, GrantTable, HidQueue, HidReport, MAX_DRIVER_DMA_BYTES,
    SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_COUNT, SIM_REG_CTRL, SIM_REG_DATA0,
    SIM_REG_STATUS, SIM_REG_VENDOR, SIM_STATUS_IRQ_PENDING, SIM_STATUS_READY, SIM_VENDOR_ID,
    SimDevice, SimFaultMode,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENOENT};

fn sample_manifest(rev: u32, hash_byte: u8, caps: Vec<DriverCapability>, dma: usize) -> DriverManifest {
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

#[test]
fn manifest_enforces_mandatory_iommu_before_any_dma_grant() {
    let dma_cap = DriverCapability::PciDma {
        bus: 1,
        dev: 0,
        func: 0,
        max_dma_bytes: 64 * 1024,
        iommu_required: true,
    };
    let manifest = sample_manifest(1, 0x11, vec![dma_cap], 64 * 1024);

    // Without active IOMMU hardware, DMA manifest MUST be rejected.
    assert_eq!(
        manifest.validate(false),
        Err(DriverPolicyError::IommuRequiredForDma)
    );
    assert_eq!(manifest.validate(true), Ok(()));

    // Requesting DMA with iommu_required=false is forbidden even when IOMMU hardware exists.
    let unsafe_dma = sample_manifest(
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
    let big_dma = sample_manifest(1, 0x33, vec![dma_cap], MAX_DRIVER_DMA_BYTES + 4096);
    assert_eq!(
        big_dma.validate(true),
        Err(DriverPolicyError::DmaBudgetExceeded)
    );
    let mut bad_abi = manifest;
    bad_abi.abi_version = 1;
    assert_eq!(bad_abi.validate(true), Err(DriverPolicyError::UnsupportedAbi(1)));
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
    let rep = hid.pop_matching(0x1234, 0x5678, 0).expect("matching HID report");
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

    // Upgrade to v2 and roll back to v1.
    reg.record_trial(&v2, false, true, None, String::from("v2 probe ok"))
        .unwrap();
    reg.install(v2, false).unwrap();
    assert_eq!(reg.installed("sim-sensor").unwrap().revision, 2);
    assert_eq!(reg.rollback("sim-sensor").unwrap(), 1);
    assert_eq!(reg.installed("sim-sensor").unwrap().revision, 1);
    assert!(reg.receipts().len() >= 5);
}
