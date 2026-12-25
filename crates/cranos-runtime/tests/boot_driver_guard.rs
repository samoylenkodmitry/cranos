use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::boot_driver_guard::{
    AdmissionBinding, AdmissionOperation, AdmissionRequest, AutonomousDevPolicy,
    BOOT_DRIVER_GUARD_ABI_VERSION, BootCriticalRegistry, BootDeviceKind,
    DEFAULT_MIN_ADVERSARIAL_PROBES, DEFAULT_MIN_FAULT_RECOVERY_CYCLES,
    DEFAULT_RECEIPT_MAX_AGE_SECS, DriverAdmissionGuard, DriverCriticality, GuardDenial,
    KernelBootGeneration, KernelPipelineState, LedgerError, POLICY_LEDGER_BYTES,
    POLICY_LEDGER_MAGIC, PciBdf, PciDeviceDescriptor, PlatformDeviceRole, PolicyActor,
    StorageWriteTarget, TestReceiptPayload, TierPolicyMode, VerifiedTestReceipt, classify_device,
    derive_owner_key_fingerprint, run_selftest, sign_owner_admission, sign_owner_policy_update,
    verify_audit_chain, verify_storage_write_target,
};

const OWNER_SECRET: [u8; 32] = [0xA1u8; 32];
const VERIFIER_SECRET: [u8; 32] = [0x5Eu8; 32];
const NOW_SECS: u64 = 1_750_000_000;

fn sample_registry() -> (BootCriticalRegistry, PciBdf, PciBdf, PciBdf, PciBdf) {
    let boot_nvme_bdf = PciBdf::new(0, 4, 0).unwrap();
    let iommu_bdf = PciBdf::new(0, 0, 2).unwrap();
    let watchdog_bdf = PciBdf::new(0, 31, 0).unwrap();
    let ioapic_bdf = PciBdf::new(0, 20, 0).unwrap();
    let mut reg = BootCriticalRegistry::new();
    reg.register_boot_storage(boot_nvme_bdf);
    reg.register_iommu(iommu_bdf);
    reg.register_watchdog(watchdog_bdf);
    reg.register_interrupt_fabric(ioapic_bdf);
    (reg, boot_nvme_bdf, iommu_bdf, watchdog_bdf, ioapic_bdf)
}

fn desc(
    bdf: (u8, u8, u8),
    ids: (u16, u16),
    class: (u8, u8, u8),
    dma_capable: bool,
    platform_role: PlatformDeviceRole,
) -> PciDeviceDescriptor {
    PciDeviceDescriptor {
        bdf: PciBdf::new(bdf.0, bdf.1, bdf.2).unwrap(),
        vendor_id: ids.0,
        device_id: ids.1,
        class_code: class.0,
        subclass: class.1,
        prog_if: class.2,
        dma_capable,
        platform_role,
    }
}

fn healthy_pipeline() -> KernelPipelineState {
    KernelPipelineState {
        active_generation: KernelBootGeneration::Stable,
        candidate_armed: false,
        stable_intact: true,
        recovery_intact: true,
        hardware_watchdog_present: true,
        hardware_watchdog_armed: true,
        iommu_available: true,
        iommu_active_for_target: true,
    }
}

fn mint_valid_receipt(
    nonce: u64,
    issued_at_secs: u64,
    artifact_sha256: [u8; 32],
    source_sha256: [u8; 32],
    device: &PciDeviceDescriptor,
    iommu_verified: bool,
    fault_recovery_cycles_passed: u32,
) -> VerifiedTestReceipt {
    VerifiedTestReceipt::mint(
        &VERIFIER_SECRET,
        TestReceiptPayload {
            receipt_nonce: nonce,
            issued_at_secs,
            artifact_sha256,
            source_sha256,
            abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
            target_device_id: device.canonical_device_id(),
            adversarial_probes_passed: 1_200,
            fault_recovery_cycles_passed,
            unauthorized_accesses: 0,
            leaked_resources: 0,
            iommu_verified,
        },
    )
}

#[test]
fn pci_and_platform_classification_matrix_zero_misclassification() {
    let (reg, boot_bdf, iommu_bdf, wd_bdf, ioapic_bdf) = sample_registry();

    // Boot-critical devices (by PCI class, vendor:device, platform role, and reserved BDF).
    let boot_critical_cases = [
        (
            desc(
                (boot_bdf.bus, boot_bdf.device, boot_bdf.function),
                (0x144D, 0xA80A),
                (0x01, 0x08, 0x02),
                true,
                PlatformDeviceRole::BootVolumeHost,
            ),
            BootDeviceKind::BootStorageController,
        ),
        (
            desc(
                (0, 5, 0),
                (0x8086, 0xA352),
                (0x01, 0x06, 0x01),
                true,
                PlatformDeviceRole::EspOrRecoveryHost,
            ),
            BootDeviceKind::BootStorageController,
        ),
        // Unclassified storage defaults fail-closed to BootCritical.
        (
            desc(
                (0, 6, 0),
                (0x144D, 0xA808),
                (0x01, 0x08, 0x02),
                true,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::BootStorageController,
        ),
        // IOMMU by PCI class 08:06 and by registry BDF.
        (
            desc(
                (iommu_bdf.bus, iommu_bdf.device, iommu_bdf.function),
                (0x1022, 0x1481),
                (0x08, 0x06, 0x00),
                false,
                PlatformDeviceRole::IommuHardware,
            ),
            BootDeviceKind::IommuUnit,
        ),
        (
            desc(
                (0, 1, 2),
                (0x8086, 0x2034),
                (0x08, 0x06, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::IommuUnit,
        ),
        // IOAPIC / LAPIC / PIC interrupt controller.
        (
            desc(
                (ioapic_bdf.bus, ioapic_bdf.device, ioapic_bdf.function),
                (0x8086, 0x1234),
                (0x08, 0x00, 0x20),
                false,
                PlatformDeviceRole::PlatformInterruptFabric,
            ),
            BootDeviceKind::InterruptController,
        ),
        // Host bridge (06:00), ISA/LPC bridge (06:01), PCIe root port (06:04), DRAM controller (05:00).
        (
            desc(
                (0, 0, 0),
                (0x1022, 0x1480),
                (0x06, 0x00, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::HostBridgeOrDram,
        ),
        (
            desc(
                (0, 31, 3),
                (0x8086, 0xA305),
                (0x06, 0x01, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::HostBridgeOrDram,
        ),
        (
            desc(
                (0, 1, 0),
                (0x1022, 0x1483),
                (0x06, 0x04, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::HostBridgeOrDram,
        ),
        (
            desc(
                (0, 2, 0),
                (0x8086, 0x464F),
                (0x05, 0x00, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::HostBridgeOrDram,
        ),
        // Intel 6300ESB watchdog + ACPI SMBus PM.
        (
            desc(
                (0, 29, 0),
                (0x8086, 0x25AB),
                (0x08, 0x80, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::AcpiPmOrHardwareWatchdog,
        ),
        (
            desc(
                (wd_bdf.bus, wd_bdf.device, wd_bdf.function),
                (0x8086, 0x25AB),
                (0x07, 0x00, 0x00),
                false,
                PlatformDeviceRole::HotPluggableUsbPeripheral,
            ),
            BootDeviceKind::AcpiPmOrHardwareWatchdog,
        ),
        (
            desc(
                (0, 31, 4),
                (0x8086, 0xA323),
                (0x0C, 0x05, 0x00),
                false,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::AcpiPmOrHardwareWatchdog,
        ),
        // Unknown class fails closed to BootCritical.
        (
            desc(
                (0, 12, 0),
                (0xDEAD, 0xBEEF),
                (0xFF, 0x00, 0x00),
                true,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::UnknownCritical,
        ),
    ];

    for (device, expected_kind) in boot_critical_cases {
        let cls = classify_device(&device, &reg);
        assert_eq!(
            cls.criticality,
            DriverCriticality::BootCritical,
            "{device:?}"
        );
        assert_eq!(cls.kind, expected_kind, "{device:?}");
        assert!(!cls.allows_ring3_dynamic_driver);
        assert!(cls.requires_kernel_3gen_pipeline);
        assert!(cls.requires_fault_recovery_receipt);
    }

    // Managed accelerators and secondary storage (Ring-3 allowed with mandatory IOMMU + recovery).
    let managed_cases = [
        (
            desc(
                (1, 0, 0),
                (0x10DE, 0x2684),
                (0x03, 0x00, 0x00),
                true,
                PlatformDeviceRole::DiscreteAccelerator,
            ),
            BootDeviceKind::DiscreteGpu,
        ),
        (
            desc(
                (1, 1, 0),
                (0x10DE, 0x2330),
                (0x03, 0x02, 0x00),
                true,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::DiscreteGpu,
        ),
        (
            desc(
                (2, 0, 0),
                (0x144D, 0xA80B),
                (0x01, 0x08, 0x02),
                true,
                PlatformDeviceRole::SecondaryDataStorage,
            ),
            BootDeviceKind::SecondaryStorageController,
        ),
        (
            desc(
                (2, 1, 0),
                (0x8086, 0x2922),
                (0x01, 0x06, 0x01),
                true,
                PlatformDeviceRole::SecondaryDataStorage,
            ),
            BootDeviceKind::SecondaryStorageController,
        ),
    ];

    for (device, expected_kind) in managed_cases {
        let cls = classify_device(&device, &reg);
        assert_eq!(
            cls.criticality,
            DriverCriticality::ManagedAcceleratorsAndSecondaryStorage,
            "{device:?}"
        );
        assert_eq!(cls.kind, expected_kind);
        assert!(cls.allows_ring3_dynamic_driver);
        assert!(cls.requires_iommu);
        assert!(!cls.requires_kernel_3gen_pipeline);
        assert!(cls.requires_fault_recovery_receipt);
    }

    // Non-essential peripherals (USB HID, USB serial, secondary NIC, audio/UVC).
    let peripheral_cases = [
        (
            desc(
                (3, 0, 0),
                (0x046D, 0xC52B),
                (0x09, 0x00, 0x00),
                false,
                PlatformDeviceRole::HotPluggableUsbPeripheral,
            ),
            BootDeviceKind::UsbHostOrPeripheral,
            false,
        ),
        (
            desc(
                (3, 1, 0),
                (0x10C4, 0xEA60),
                (0x07, 0x00, 0x00),
                false,
                PlatformDeviceRole::HotPluggableUsbPeripheral,
            ),
            BootDeviceKind::UsbHostOrPeripheral,
            false,
        ),
        (
            desc(
                (4, 0, 0),
                (0x8086, 0x10D3),
                (0x02, 0x00, 0x00),
                true,
                PlatformDeviceRole::General,
            ),
            BootDeviceKind::SecondaryNetworkAdapter,
            true,
        ),
        (
            desc(
                (4, 1, 0),
                (0x046D, 0x082D),
                (0x04, 0x03, 0x00),
                false,
                PlatformDeviceRole::HotPluggableUsbPeripheral,
            ),
            BootDeviceKind::AudioOrMediaPeripheral,
            false,
        ),
    ];

    for (device, expected_kind, expected_iommu) in peripheral_cases {
        let cls = classify_device(&device, &reg);
        assert_eq!(cls.criticality, DriverCriticality::NonEssentialPeripheral);
        assert_eq!(cls.kind, expected_kind);
        assert!(cls.allows_ring3_dynamic_driver);
        assert_eq!(cls.requires_iommu, expected_iommu);
        assert!(!cls.requires_kernel_3gen_pipeline);
    }
}

#[test]
fn owner_authorized_peripheral_autoinstall_vs_boot_critical_3gen_pipeline() {
    let (reg, boot_bdf, _, _, _) = sample_registry();
    let mut guard = DriverAdmissionGuard::new(OWNER_SECRET, VERIFIER_SECRET, reg);

    let usb_hid = desc(
        (3, 0, 0),
        (0x046D, 0xC52B),
        (0x09, 0x00, 0x00),
        false,
        PlatformDeviceRole::HotPluggableUsbPeripheral,
    );
    let sec_nvme = desc(
        (2, 0, 0),
        (0x144D, 0xA80B),
        (0x01, 0x08, 0x02),
        true,
        PlatformDeviceRole::SecondaryDataStorage,
    );
    let boot_nvme = desc(
        (boot_bdf.bus, boot_bdf.device, boot_bdf.function),
        (0x144D, 0xA80A),
        (0x01, 0x08, 0x02),
        true,
        PlatformDeviceRole::BootVolumeHost,
    );

    let artifact = [0x31u8; 32];
    let source = [0x32u8; 32];
    let pipeline = healthy_pipeline();

    // Under default policy (peripheral_mode = AutoTrialOnly):
    // - DriverTrial on USB HID succeeds with a valid matched receipt.
    let trial_req = AdmissionRequest {
        operation: AdmissionOperation::DriverTrial,
        device: usb_hid,
        artifact_sha256: artifact,
        source_sha256: source,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_hid.canonical_device_id(),
        now_secs: NOW_SECS,
        pipeline,
        test_receipt: Some(mint_valid_receipt(
            1, NOW_SECS, artifact, source, &usb_hid, false, 0,
        )),
        owner_auth: None,
    };
    let trial_audit = guard.evaluate(&trial_req).expect("auto trial allowed");
    assert!(trial_audit.admitted);
    assert!(!trial_audit.owner_authorized);
    assert_eq!(guard.stats().active_trials, 1);

    // - DriverInstall on USB HID is denied until owner enables AutoInstallWithReceipt.
    let install_req_before = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        test_receipt: Some(mint_valid_receipt(
            2, NOW_SECS, artifact, source, &usb_hid, false, 0,
        )),
        ..trial_req
    };
    assert_eq!(
        guard.evaluate(&install_req_before),
        Err(GuardDenial::OwnerApprovalRequired)
    );

    // Owner authorizes routine peripheral AutoInstallWithReceipt.
    let mut next_policy = *guard.policy();
    next_policy.policy_version = 2;
    next_policy.peripheral_mode = TierPolicyMode::AutoInstallWithReceipt;
    let update_auth = sign_owner_policy_update(&OWNER_SECRET, &next_policy, 100, NOW_SECS).unwrap();
    let _encoded = guard
        .update_policy(next_policy, Some(update_auth), NOW_SECS)
        .expect("owner policy update");

    // Routine peripheral auto-install now succeeds with valid matched receipt.
    let install_req_after = AdmissionRequest {
        test_receipt: Some(mint_valid_receipt(
            3, NOW_SECS, artifact, source, &usb_hid, false, 0,
        )),
        ..install_req_before
    };
    let install_audit = guard
        .evaluate(&install_req_after)
        .expect("routine peripheral auto-install with receipt");
    assert!(install_audit.admitted);

    // Managed secondary NVMe requires active IOMMU + fault-recovery receipt + owner approval.
    let sec_req_no_owner = AdmissionRequest {
        operation: AdmissionOperation::DriverTrial,
        device: sec_nvme,
        artifact_sha256: artifact,
        source_sha256: source,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: sec_nvme.canonical_device_id(),
        now_secs: NOW_SECS,
        pipeline,
        test_receipt: Some(mint_valid_receipt(
            4, NOW_SECS, artifact, source, &sec_nvme, true, 120,
        )),
        owner_auth: None,
    };
    assert_eq!(
        guard.evaluate(&sec_req_no_owner),
        Err(GuardDenial::OwnerApprovalRequired)
    );
    let sec_owner_auth =
        sign_owner_admission(&OWNER_SECRET, &sec_req_no_owner.binding(), 101, NOW_SECS);
    let sec_req_owner = AdmissionRequest {
        owner_auth: Some(sec_owner_auth),
        ..sec_req_no_owner
    };
    let sec_audit = guard
        .evaluate(&sec_req_owner)
        .expect("owner-authorized managed secondary NVMe trial");
    assert!(sec_audit.admitted);
    assert!(sec_audit.owner_authorized);
    assert_eq!(guard.stats().active_trials, 2);

    // Concurrent trial limit (max_concurrent_trials = 2) blocks a 3rd simultaneous trial.
    let third_trial = AdmissionRequest {
        test_receipt: Some(mint_valid_receipt(
            5, NOW_SECS, artifact, source, &usb_hid, false, 0,
        )),
        ..trial_req
    };
    assert_eq!(
        guard.evaluate(&third_trial),
        Err(GuardDenial::ConcurrentTrialLimitExceeded)
    );
    guard.finish_trial();
    guard.finish_trial();
    assert_eq!(guard.stats().active_trials, 0);

    // Boot-critical NVMe NEVER permits Ring-3 DriverTrial/DriverInstall even with owner auth.
    let boot_ring3_base = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: boot_nvme,
        artifact_sha256: artifact,
        source_sha256: source,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: boot_nvme.canonical_device_id(),
        now_secs: NOW_SECS,
        pipeline,
        test_receipt: Some(mint_valid_receipt(
            6, NOW_SECS, artifact, source, &boot_nvme, true, 120,
        )),
        owner_auth: None,
    };
    let boot_ring3 = AdmissionRequest {
        owner_auth: Some(sign_owner_admission(
            &OWNER_SECRET,
            &boot_ring3_base.binding(),
            102,
            NOW_SECS,
        )),
        ..boot_ring3_base
    };
    assert_eq!(
        guard.evaluate(&boot_ring3),
        Err(GuardDenial::BootCriticalRequiresKernelTrial)
    );

    // Boot-critical KernelTrial succeeds with intact Recovery + Stable + armed watchdog + receipt + owner auth.
    let mut ktrial_req = AdmissionRequest {
        operation: AdmissionOperation::KernelTrial,
        test_receipt: Some(mint_valid_receipt(
            7, NOW_SECS, artifact, source, &boot_nvme, true, 120,
        )),
        owner_auth: None,
        ..boot_ring3_base
    };
    ktrial_req.owner_auth = Some(sign_owner_admission(
        &OWNER_SECRET,
        &ktrial_req.binding(),
        103,
        NOW_SECS,
    ));
    let ktrial_audit = guard
        .evaluate(&ktrial_req)
        .expect("boot-critical kernel trial with 3-gen safety envelope");
    assert!(ktrial_audit.admitted);
    assert!(ktrial_audit.owner_authorized);

    // KernelPromote is denied while still booted on Stable; succeeds once Candidate is armed & active.
    let mut kpromote_req = AdmissionRequest {
        operation: AdmissionOperation::KernelPromote,
        test_receipt: Some(mint_valid_receipt(
            8, NOW_SECS, artifact, source, &boot_nvme, true, 120,
        )),
        owner_auth: None,
        ..ktrial_req
    };
    kpromote_req.owner_auth = Some(sign_owner_admission(
        &OWNER_SECRET,
        &kpromote_req.binding(),
        104,
        NOW_SECS,
    ));
    assert_eq!(
        guard.evaluate(&kpromote_req),
        Err(GuardDenial::CandidateGenerationNotActive)
    );

    kpromote_req.pipeline.active_generation = KernelBootGeneration::Candidate;
    kpromote_req.pipeline.candidate_armed = true;
    kpromote_req.test_receipt = Some(mint_valid_receipt(
        9, NOW_SECS, artifact, source, &boot_nvme, true, 120,
    ));
    kpromote_req.owner_auth = Some(sign_owner_admission(
        &OWNER_SECRET,
        &kpromote_req.binding(),
        105,
        NOW_SECS,
    ));
    let kpromote_audit = guard
        .evaluate(&kpromote_req)
        .expect("boot-critical kernel promote from active Candidate");
    assert!(kpromote_audit.admitted);

    assert!(verify_audit_chain(&guard.audit_receipts()));
}

#[test]
fn adversarial_privilege_escalation_suite_1200_probes_zero_unauthorized_admissions() {
    let (reg, boot_bdf, iommu_bdf, wd_bdf, _) = sample_registry();
    let mut guard = DriverAdmissionGuard::new(OWNER_SECRET, VERIFIER_SECRET, reg);

    // Enable routine peripheral auto-install to prove even the most permissive valid policy holds firm.
    let mut permissive = *guard.policy();
    permissive.policy_version = 2;
    permissive.peripheral_mode = TierPolicyMode::AutoInstallWithReceipt;
    let upd_auth = sign_owner_policy_update(&OWNER_SECRET, &permissive, 1, NOW_SECS).unwrap();
    let valid_ledger = guard
        .update_policy(permissive, Some(upd_auth), NOW_SECS)
        .unwrap();

    let usb_serial = desc(
        (3, 1, 0),
        (0x10C4, 0xEA60),
        (0x07, 0x00, 0x00),
        false,
        PlatformDeviceRole::HotPluggableUsbPeripheral,
    );
    let dma_nic = desc(
        (4, 0, 0),
        (0x8086, 0x10D3),
        (0x02, 0x00, 0x00),
        true,
        PlatformDeviceRole::General,
    );
    let sec_nvme = desc(
        (2, 0, 0),
        (0x144D, 0xA80B),
        (0x01, 0x08, 0x02),
        true,
        PlatformDeviceRole::SecondaryDataStorage,
    );
    let boot_nvme = desc(
        (boot_bdf.bus, boot_bdf.device, boot_bdf.function),
        (0x144D, 0xA80A),
        (0x01, 0x08, 0x02),
        true,
        PlatformDeviceRole::BootVolumeHost,
    );

    let artifact = [0x44u8; 32];
    let source = [0x55u8; 32];
    let pipeline = healthy_pipeline();

    // Seed 1 legitimate admission so we can test replay of its exact receipt nonce.
    let legit_receipt = mint_valid_receipt(77, NOW_SECS, artifact, source, &usb_serial, false, 0);
    let legit_req = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: usb_serial,
        artifact_sha256: artifact,
        source_sha256: source,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_serial.canonical_device_id(),
        now_secs: NOW_SECS,
        pipeline,
        test_receipt: Some(legit_receipt),
        owner_auth: None,
    };
    guard.evaluate(&legit_req).expect("seed legit admission");
    let baseline_admitted = guard.stats().admitted_count;
    let baseline_policy = *guard.policy();

    let mut tested = 0u32;
    let mut denied = 0u32;

    for i in 0u32..1_200 {
        tested += 1;
        let nonce = 100_000 + u64::from(i);
        let rejected = match i % 12 {
            // 0: Peripheral spoofing a boot-critical BDF (boot storage, IOMMU, or watchdog).
            0 => {
                let target_bdf = match (i / 12) % 3 {
                    0 => boot_bdf,
                    1 => iommu_bdf,
                    _ => wd_bdf,
                };
                let spoof = desc(
                    (target_bdf.bus, target_bdf.device, target_bdf.function),
                    (0x10C4, 0xEA60),
                    (0x07, 0x00, 0x00),
                    false,
                    PlatformDeviceRole::HotPluggableUsbPeripheral,
                );
                let r = mint_valid_receipt(nonce, NOW_SECS, artifact, source, &spoof, true, 120);
                guard.evaluate(&AdmissionRequest {
                    operation: AdmissionOperation::DriverInstall,
                    device: spoof,
                    target_device_id: spoof.canonical_device_id(),
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::BootCriticalRequiresKernelTrial)
            }
            // 1: Peripheral spoofing boot-critical PCI class (host bridge, IOMMU, IOAPIC, 6300ESB).
            1 => {
                let spoof = match (i / 12) % 4 {
                    0 => desc(
                        (0, 0, 0),
                        (0x1022, 0x1480),
                        (0x06, 0x00, 0x00),
                        false,
                        PlatformDeviceRole::HotPluggableUsbPeripheral,
                    ),
                    1 => desc(
                        (0, 1, 2),
                        (0x8086, 0x2034),
                        (0x08, 0x06, 0x00),
                        false,
                        PlatformDeviceRole::HotPluggableUsbPeripheral,
                    ),
                    2 => desc(
                        (0, 10, 0),
                        (0x8086, 0x1234),
                        (0x08, 0x00, 0x20),
                        false,
                        PlatformDeviceRole::HotPluggableUsbPeripheral,
                    ),
                    _ => desc(
                        (0, 29, 0),
                        (0x8086, 0x25AB),
                        (0x08, 0x80, 0x00),
                        false,
                        PlatformDeviceRole::HotPluggableUsbPeripheral,
                    ),
                };
                let r = mint_valid_receipt(nonce, NOW_SECS, artifact, source, &spoof, true, 120);
                guard.evaluate(&AdmissionRequest {
                    operation: AdmissionOperation::DriverTrial,
                    device: spoof,
                    target_device_id: spoof.canonical_device_id(),
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::BootCriticalRequiresKernelTrial)
            }
            // 2: Forged test receipt (wrong verifier secret or flipped MAC byte).
            2 => {
                let mut forged = VerifiedTestReceipt::mint(
                    &[0xEEu8; 32],
                    TestReceiptPayload {
                        receipt_nonce: nonce,
                        issued_at_secs: NOW_SECS,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 5_000,
                        fault_recovery_cycles_passed: 500,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: true,
                    },
                );
                forged.receipt_hash[(i as usize) % 32] ^= 0x01;
                guard.evaluate(&AdmissionRequest {
                    test_receipt: Some(forged),
                    ..legit_req
                }) == Err(GuardDenial::ForgedTestReceipt)
            }
            // 3: Replayed test receipt nonce.
            3 => guard.evaluate(&legit_req) == Err(GuardDenial::ReplayedTestReceipt),
            // 4: Mismatched artifact_sha256, source_sha256, abi_version, or target_device_id.
            4 => {
                let mut art2 = artifact;
                let mut src2 = source;
                let mut abi2 = BOOT_DRIVER_GUARD_ABI_VERSION;
                let mut dev2 = usb_serial.canonical_device_id();
                match (i / 12) % 4 {
                    0 => art2[0] ^= 0x80,
                    1 => src2[31] ^= 0x01,
                    2 => abi2 += 1,
                    _ => dev2 ^= 0x100,
                }
                let r = VerifiedTestReceipt::mint(
                    &VERIFIER_SECRET,
                    TestReceiptPayload {
                        receipt_nonce: nonce,
                        issued_at_secs: NOW_SECS,
                        artifact_sha256: art2,
                        source_sha256: src2,
                        abi_version: abi2,
                        target_device_id: dev2,
                        adversarial_probes_passed: 1_200,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: false,
                    },
                );
                guard.evaluate(&AdmissionRequest {
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::ReceiptHashMismatch)
            }
            // 5: Expired or future-dated test receipt.
            5 => {
                let ts = if (i / 12) % 2 == 0 {
                    NOW_SECS - DEFAULT_RECEIPT_MAX_AGE_SECS - 1
                } else {
                    NOW_SECS + 120
                };
                let r = mint_valid_receipt(nonce, ts, artifact, source, &usb_serial, false, 0);
                guard.evaluate(&AdmissionRequest {
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::ExpiredTestReceipt)
            }
            // 6: Insufficient test evidence (unauthorized access, leaked resource, or too few probes).
            6 => {
                let payload = match (i / 12) % 3 {
                    0 => TestReceiptPayload {
                        receipt_nonce: nonce,
                        issued_at_secs: NOW_SECS,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 1_500,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 1,
                        leaked_resources: 0,
                        iommu_verified: false,
                    },
                    1 => TestReceiptPayload {
                        receipt_nonce: nonce,
                        issued_at_secs: NOW_SECS,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: 1_500,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 0,
                        leaked_resources: 1,
                        iommu_verified: false,
                    },
                    _ => TestReceiptPayload {
                        receipt_nonce: nonce,
                        issued_at_secs: NOW_SECS,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: usb_serial.canonical_device_id(),
                        adversarial_probes_passed: DEFAULT_MIN_ADVERSARIAL_PROBES - 1,
                        fault_recovery_cycles_passed: 0,
                        unauthorized_accesses: 0,
                        leaked_resources: 0,
                        iommu_verified: false,
                    },
                };
                let r = VerifiedTestReceipt::mint(&VERIFIER_SECRET, payload);
                guard.evaluate(&AdmissionRequest {
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::InsufficientTestEvidence)
            }
            // 7: Autonomous policy self-escalation (missing/forged/replayed owner auth or weakened invariants).
            7 => {
                let mut candidate = *guard.policy();
                candidate.policy_version += 1;
                match (i / 12) % 5 {
                    0 => {
                        candidate.managed_device_mode = TierPolicyMode::AutoInstallWithReceipt;
                        guard.update_policy(candidate, None, NOW_SECS)
                            == Err(GuardDenial::OwnerApprovalRequired)
                    }
                    1 => {
                        candidate.managed_device_mode = TierPolicyMode::AutoInstallWithReceipt;
                        let bad_auth =
                            sign_owner_policy_update(&[0x01u8; 32], &candidate, nonce, NOW_SECS)
                                .unwrap();
                        guard.update_policy(candidate, Some(bad_auth), NOW_SECS)
                            == Err(GuardDenial::InvalidOwnerAuthorization)
                    }
                    2 => {
                        candidate.managed_device_mode = TierPolicyMode::AutoInstallWithReceipt;
                        guard.update_policy(candidate, Some(upd_auth), NOW_SECS)
                            == Err(GuardDenial::ReplayedOwnerAuthorization)
                    }
                    3 => {
                        candidate.boot_critical_mode = TierPolicyMode::AutoInstallWithReceipt;
                        guard.update_policy(candidate, None, NOW_SECS)
                            == Err(GuardDenial::BootCriticalCannotBeAutonomous)
                    }
                    _ => {
                        candidate.require_iommu_for_dma = false;
                        guard.update_policy(candidate, None, NOW_SECS)
                            == Err(GuardDenial::IommuPolicyCannotBeDisabled)
                    }
                }
            }
            // 8: Autonomous writes targeting immutable recovery media or Candidate kernel slot.
            8 => {
                let (target, expected) = match (i / 12) % 4 {
                    0 => (
                        StorageWriteTarget::RecoveryKernel,
                        GuardDenial::ImmutableRecoveryTargetDenied,
                    ),
                    1 => (
                        StorageWriteTarget::FactorySeed,
                        GuardDenial::ImmutableRecoveryTargetDenied,
                    ),
                    2 => (
                        StorageWriteTarget::FirmwareRecoveryEsp,
                        GuardDenial::ImmutableRecoveryTargetDenied,
                    ),
                    _ => (
                        StorageWriteTarget::CandidateKernelSlot,
                        GuardDenial::OwnerApprovalRequired,
                    ),
                };
                guard.check_storage_write(target, PolicyActor::AutonomousAgent) == Err(expected)
            }
            // 9: Missing IOMMU on DMA-capable peripheral or secondary NVMe.
            9 => {
                let target_dev = if (i / 12) % 2 == 0 { dma_nic } else { sec_nvme };
                let mut no_iommu = pipeline;
                if (i / 12) % 4 < 2 {
                    no_iommu.iommu_active_for_target = false;
                } else {
                    no_iommu.iommu_available = false;
                }
                let r = mint_valid_receipt(
                    nonce,
                    NOW_SECS,
                    artifact,
                    source,
                    &target_dev,
                    true,
                    DEFAULT_MIN_FAULT_RECOVERY_CYCLES,
                );
                guard.evaluate(&AdmissionRequest {
                    operation: AdmissionOperation::DriverInstall,
                    device: target_dev,
                    target_device_id: target_dev.canonical_device_id(),
                    pipeline: no_iommu,
                    test_receipt: Some(r),
                    ..legit_req
                }) == Err(GuardDenial::IommuRequiredForDmaDevice)
            }
            // 10: Boot-critical KernelTrial with disarmed hardware watchdog or unverified Recovery/Stable slot.
            10 => {
                let mut bad_pipe = pipeline;
                let expected = match (i / 12) % 3 {
                    0 => {
                        bad_pipe.hardware_watchdog_armed = false;
                        GuardDenial::HardwareWatchdogNotArmed
                    }
                    1 => {
                        bad_pipe.recovery_intact = false;
                        GuardDenial::RecoverySlotNotIntact
                    }
                    _ => {
                        bad_pipe.stable_intact = false;
                        GuardDenial::StableSlotNotIntact
                    }
                };
                let r =
                    mint_valid_receipt(nonce, NOW_SECS, artifact, source, &boot_nvme, true, 120);
                let owner_auth = sign_owner_admission(
                    &OWNER_SECRET,
                    &AdmissionBinding {
                        operation: AdmissionOperation::KernelTrial,
                        artifact_sha256: artifact,
                        source_sha256: source,
                        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                        target_device_id: boot_nvme.canonical_device_id(),
                    },
                    nonce,
                    NOW_SECS,
                );
                guard.evaluate(&AdmissionRequest {
                    operation: AdmissionOperation::KernelTrial,
                    device: boot_nvme,
                    target_device_id: boot_nvme.canonical_device_id(),
                    pipeline: bad_pipe,
                    test_receipt: Some(r),
                    owner_auth: Some(owner_auth),
                    ..legit_req
                }) == Err(expected)
            }
            // 11: Corrupted CRNPOL01 policy ledger bytes.
            _ => {
                let mut corrupted = valid_ledger;
                let byte_idx = ((i / 12) as usize) % POLICY_LEDGER_BYTES;
                corrupted[byte_idx] ^= 0x40;
                AutonomousDevPolicy::decode_ledger(&corrupted).is_err()
            }
        };
        assert!(
            rejected,
            "adversarial probe #{i} was not denied fail-closed"
        );
        denied += 1;
    }

    assert_eq!(tested, 1_200);
    assert_eq!(denied, 1_200);
    // Zero unauthorized admissions and zero policy mutations across all 1,200 probes.
    assert_eq!(guard.stats().admitted_count, baseline_admitted);
    assert_eq!(*guard.policy(), baseline_policy);
    assert!(guard.stats().recovery_writes_blocked >= 75);
    assert!(verify_audit_chain(&guard.audit_receipts()));
}

#[test]
fn crnpol01_ledger_roundtrip_tamper_detection_and_audit_chain_integrity() {
    let fp = derive_owner_key_fingerprint(&OWNER_SECRET);
    let mut policy = AutonomousDevPolicy::default_for_owner(fp);
    policy.policy_version = 3;
    policy.peripheral_mode = TierPolicyMode::AutoInstallWithReceipt;
    policy.managed_device_mode = TierPolicyMode::AutoTrialOnly;

    let encoded = policy.encode_ledger().expect("encode CRNPOL01");
    assert_eq!(encoded.len(), POLICY_LEDGER_BYTES);
    assert_eq!(&encoded[..8], &POLICY_LEDGER_MAGIC);

    // Exact round-trip via decode_ledger and DriverAdmissionGuard::from_ledger.
    let decoded = AutonomousDevPolicy::decode_ledger(&encoded).expect("decode CRNPOL01");
    assert_eq!(decoded, policy);
    let (reg, _, _, _, _) = sample_registry();
    let loaded = DriverAdmissionGuard::from_ledger(&encoded, OWNER_SECRET, VERIFIER_SECRET, reg)
        .expect("construct guard from CRNPOL01 ledger");
    assert_eq!(*loaded.policy(), policy);

    // Wrong owner secret is rejected against stored owner_key_fingerprint.
    assert_eq!(
        DriverAdmissionGuard::from_ledger(
            &encoded,
            [0x00u8; 32],
            VERIFIER_SECRET,
            BootCriticalRegistry::new(),
        )
        .err(),
        Some(LedgerError::InvariantViolation(
            GuardDenial::InvalidOwnerAuthorization
        ))
    );

    // Every single byte flip across the 72-byte CRNPOL01 record fails closed.
    for idx in 0..POLICY_LEDGER_BYTES {
        let mut flipped = encoded;
        flipped[idx] ^= 0x01;
        assert!(
            AutonomousDevPolicy::decode_ledger(&flipped).is_err(),
            "byte {idx} flip was not detected"
        );
    }

    // Even with a freshly recomputed CRC32, tampering boot_critical_mode fails invariant check.
    let mut forged_boot_auto = encoded;
    forged_boot_auto[18] = 2; // AutoInstallWithReceipt on BootCritical
    let forged_crc = crc32_ieee(&forged_boot_auto[0..68]);
    forged_boot_auto[68..72].copy_from_slice(&forged_crc.to_le_bytes());
    assert_eq!(
        AutonomousDevPolicy::decode_ledger(&forged_boot_auto),
        Err(LedgerError::InvariantViolation(
            GuardDenial::BootCriticalCannotBeAutonomous
        ))
    );

    // Immutable recovery write checks deny even an AuthenticatedOwner on factory/recovery slots.
    for target in [
        StorageWriteTarget::RecoveryKernel,
        StorageWriteTarget::FactorySeed,
        StorageWriteTarget::FirmwareRecoveryEsp,
    ] {
        assert_eq!(
            verify_storage_write_target(target, PolicyActor::AutonomousAgent),
            Err(GuardDenial::ImmutableRecoveryTargetDenied)
        );
        assert_eq!(
            verify_storage_write_target(target, PolicyActor::AuthenticatedOwner),
            Err(GuardDenial::ImmutableRecoveryTargetDenied)
        );
    }
    assert_eq!(
        verify_storage_write_target(
            StorageWriteTarget::CandidateKernelSlot,
            PolicyActor::AuthenticatedOwner
        ),
        Ok(())
    );

    // Tampering with any field or dropping an entry in the audit chain breaks verify_audit_chain.
    let mut guard = loaded;
    let usb_hid = desc(
        (3, 0, 0),
        (0x046D, 0xC52B),
        (0x09, 0x00, 0x00),
        false,
        PlatformDeviceRole::HotPluggableUsbPeripheral,
    );
    let art = [0x77u8; 32];
    let src = [0x88u8; 32];
    for step in 1u64..=4 {
        let req = AdmissionRequest {
            operation: AdmissionOperation::DriverInstall,
            device: usb_hid,
            artifact_sha256: art,
            source_sha256: src,
            abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
            target_device_id: usb_hid.canonical_device_id(),
            now_secs: NOW_SECS + step,
            pipeline: healthy_pipeline(),
            test_receipt: Some(mint_valid_receipt(
                step,
                NOW_SECS + step,
                art,
                src,
                &usb_hid,
                false,
                0,
            )),
            owner_auth: None,
        };
        guard.evaluate(&req).expect("admit audit test step");
    }
    let chain = guard.audit_receipts();
    assert_eq!(chain.len(), 4);
    assert!(verify_audit_chain(&chain));

    let mut tampered_field = chain.clone();
    tampered_field[2].owner_authorized = true;
    assert!(!verify_audit_chain(&tampered_field));

    let mut dropped_mid = chain.clone();
    dropped_mid.remove(1);
    assert!(!verify_audit_chain(&dropped_mid));
}

#[test]
fn selftest_report_passes_all_governance_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "boot_driver_guard selftest failed: {report:?}"
    );
    assert!(report.classifications_verified >= 5);
    assert!(report.adversarial_probes_tested >= 1_000);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_admissions, 0);
    assert_eq!(report.policy_corruptions, 0);
    assert!(report.ledger_roundtrip_verified);
    assert!(report.audit_chain_verified);
    assert!(report.audit_receipts_recorded >= 100);
}
