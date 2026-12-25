use std::collections::BTreeSet;

use cranos_runtime::warm_handoff::PhysRange;
use cranos_runtime::warm_handoff_quiesce::{
    ApParkState, BareMetalHandoffRegions, BareMetalQuiesceSpec, BootReceiptReconciliation,
    GuestWorkloadState, PciDeviceKind, PciDeviceQuiesceRecord, PersistentFlushReceipt,
    QuiesceBackend, QuiesceError, QuiescePhase, WARM_LEDGER_RING_CAPACITY, WARM_RECEIPT_MAGIC,
    WarmHandoffLedger, WarmHandoffOutcome, WarmHandoffQuiescePlan, WarmHandoffReceipt,
    execute_quiesce_sequence, run_selftest,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum TraceEvent {
    DrainGuests(usize),
    ResumeGuests(Vec<u32>),
    FlushPersistent,
    HaltPci(u8, u8, u8),
    RestorePci(u8, u8, u8),
    TeardownIommu,
    ParkAps(usize),
    ArmWatchdog(bool, u32),
    PersistLedger(usize),
}

struct MockBareMetalHardware {
    events: Vec<TraceEvent>,
    iommu_active: bool,
    watchdog_armed: bool,
    dirty_snapshot: bool,
    dirty_esp: bool,
    fail_halt_on_bdf: Option<(u8, u8, u8)>,
    fail_iommu_teardown: bool,
    unparked_ap_zero_idx: Option<usize>,
    fail_watchdog_arm: bool,
    fail_persist: bool,
    stored_ledger: Option<Vec<u8>>,
}

impl Default for MockBareMetalHardware {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            iommu_active: true,
            watchdog_armed: false,
            dirty_snapshot: false,
            dirty_esp: false,
            fail_halt_on_bdf: None,
            fail_iommu_teardown: false,
            unparked_ap_zero_idx: None,
            fail_watchdog_arm: false,
            fail_persist: false,
            stored_ledger: None,
        }
    }
}

impl QuiesceBackend for MockBareMetalHardware {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        self.events.push(TraceEvent::DrainGuests(guests.len()));
        Ok(guests
            .iter()
            .map(|g| {
                let mut d = g.clone();
                d.dma_in_flight = false;
                d.dirty_writes_pending = false;
                d.paused = true;
                d
            })
            .collect())
    }

    fn resume_guests(&mut self, paused: &[GuestWorkloadState]) -> Result<(), String> {
        let ids: Vec<u32> = paused.iter().map(|g| g.guest_id).collect();
        self.events.push(TraceEvent::ResumeGuests(ids));
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        self.events.push(TraceEvent::FlushPersistent);
        Ok(PersistentFlushReceipt {
            snapshot_clean: !self.dirty_snapshot,
            home_volume_clean: true,
            esp_metadata_clean: !self.dirty_esp,
            durable_epoch: 109,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        self.events
            .push(TraceEvent::HaltPci(dev.bus, dev.dev, dev.func));
        if self.fail_halt_on_bdf == Some((dev.bus, dev.dev, dev.func)) {
            return Err(String::from("simulated hardware controller stuck"));
        }
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        self.events
            .push(TraceEvent::RestorePci(dev.bus, dev.dev, dev.func));
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        assert!(
            self.iommu_active,
            "teardown_iommu called when IOMMU already torn down"
        );
        self.events.push(TraceEvent::TeardownIommu);
        if self.fail_iommu_teardown {
            return Err(String::from(
                "AMD-Vi command queue timeout before translation disable",
            ));
        }
        self.iommu_active = false;
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        let ap_count = online_cpus.saturating_sub(1);
        self.events.push(TraceEvent::ParkAps(ap_count));
        let mut states = vec![ApParkState::Parked; ap_count];
        if let Some(idx) = self.unparked_ap_zero_idx
            && let Some(slot) = states.get_mut(idx)
        {
            *slot = ApParkState::Running;
        }
        Ok(states)
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, timeout_secs: u32) -> Result<bool, String> {
        self.events
            .push(TraceEvent::ArmWatchdog(watchdog_present, timeout_secs));
        if self.fail_watchdog_arm {
            return Err(String::from("i6300esb MMIO lock failed"));
        }
        self.watchdog_armed = watchdog_present;
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        self.events
            .push(TraceEvent::PersistLedger(encoded_ledger.len()));
        if self.fail_persist {
            return Err(String::from("ESP FAT32 write aborted"));
        }
        self.stored_ledger = Some(encoded_ledger.to_vec());
        Ok(())
    }
}

fn thirty_two_core_spec(handoff_id: u64) -> BareMetalQuiesceSpec {
    BareMetalQuiesceSpec {
        handoff_id,
        source_kernel_sha256: [0x1A; 32],
        target_kernel_sha256: [0x2B; 32],
        target_slot: String::from("slot_b"),
        online_cpus: 32,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 60,
        ap_park_timeout_us: 100_000,
        guests: vec![
            GuestWorkloadState {
                guest_id: 101,
                label: String::from("gpu-service"),
                is_gpu_service: true,
                dma_in_flight: true,
                dirty_writes_pending: true,
                paused: false,
            },
            GuestWorkloadState {
                guest_id: 202,
                label: String::from("container-vm"),
                is_gpu_service: false,
                dma_in_flight: true,
                dirty_writes_pending: false,
                paused: false,
            },
        ],
        devices: vec![
            PciDeviceQuiesceRecord::new_active(1, 0, 0, 0x1E0F, 0x0001, PciDeviceKind::Nvme),
            PciDeviceQuiesceRecord::new_active(2, 0, 0, 0x10DE, 0x1F02, PciDeviceKind::Gpu),
            PciDeviceQuiesceRecord::new_active(3, 0, 0, 0x1022, 0x149C, PciDeviceKind::Xhci),
            PciDeviceQuiesceRecord::new_active(4, 0, 0, 0x10EC, 0x8168, PciDeviceKind::Nic),
            PciDeviceQuiesceRecord::new_active(5, 0, 3, 0x1022, 0x1487, PciDeviceKind::Hda),
        ],
        regions: BareMetalHandoffRegions {
            trampoline: PhysRange::new(0x0010_0000, 4096),
            staged_elf: PhysRange::new(0x0800_0000, 12 * 1024 * 1024),
            boot_info: PhysRange::new(0x0020_0000, 4096),
            framebuffer: Some(PhysRange::new(0xD000_0000, 3840 * 2160 * 4)),
            acpi_nvs: vec![
                PhysRange::new(0xBFFE_0000, 64 * 1024),
                PhysRange::new(0xBFFF_0000, 64 * 1024),
            ],
        },
    }
}

#[test]
fn full_32_core_bare_metal_topology_quiesce_order_and_completion() {
    let spec = thirty_two_core_spec(1);
    let mut hw = MockBareMetalHardware::default();
    let mut ledger = WarmHandoffLedger::new();

    let report = execute_quiesce_sequence(spec.clone(), &mut hw, &mut ledger, 24_500)
        .expect("32-core bare-metal quiesce succeeds cleanly");

    assert_eq!(report.handoff_id, 1);
    assert_eq!(report.completed_phases, QuiescePhase::ALL);
    assert_eq!(report.guests_drained, 2);
    assert_eq!(report.pci_devices_halted, 5);
    assert!(report.iommu_torn_down);
    assert!(!hw.iommu_active);
    assert_eq!(report.expected_aps, 31);
    assert_eq!(report.parked_aps, 31);
    assert!(report.watchdog_armed);
    assert!(hw.watchdog_armed);
    assert_eq!(report.durable_flush_epoch, 109);
    assert_eq!(report.receipt_generation, 1);

    // Verify strict physical ordering in the trace:
    // DrainGuests -> FlushPersistent -> all 5 HaltPci -> TeardownIommu -> ParkAps(31) -> ArmWatchdog -> PersistLedger
    let idx_drain = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::DrainGuests(2)))
        .unwrap();
    let idx_flush = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::FlushPersistent))
        .unwrap();
    let pci_halt_positions: Vec<usize> = hw
        .events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| matches!(e, TraceEvent::HaltPci(_, _, _)).then_some(i))
        .collect();
    let idx_iommu = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::TeardownIommu))
        .unwrap();
    let idx_park = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::ParkAps(31)))
        .unwrap();
    let idx_wdt = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::ArmWatchdog(true, 60)))
        .unwrap();
    let idx_persist = hw
        .events
        .iter()
        .position(|e| matches!(e, TraceEvent::PersistLedger(_)))
        .unwrap();

    assert!(idx_drain < idx_flush);
    assert_eq!(pci_halt_positions.len(), 5);
    assert!(
        pci_halt_positions
            .iter()
            .all(|&p| p > idx_flush && p < idx_iommu)
    );
    assert!(idx_iommu < idx_park);
    assert!(idx_park < idx_wdt);
    assert!(idx_wdt < idx_persist);

    // Verify CRNWRM01 binary envelope persisted with Pending receipt and decodes accurately.
    let encoded = hw.stored_ledger.as_ref().expect("persisted CRNWRM01 bytes");
    assert_eq!(&encoded[0..8], WARM_RECEIPT_MAGIC);
    let decoded = WarmHandoffLedger::decode(encoded).expect("valid CRNWRM01 decode");
    assert_eq!(decoded, ledger);
    let pending = decoded.pending_receipt.as_ref().expect("pending receipt");
    assert_eq!(pending.outcome, WarmHandoffOutcome::Pending);
    assert_eq!(pending.quiesce_us, 24_500);
    assert!(pending.watchdog_armed);

    // Simulate booted target kernel completing handoff in 142_000 us.
    let mut next_boot_ledger = decoded;
    let rec = next_boot_ledger.reconcile_on_boot(spec.target_kernel_sha256, 142_000, false);
    assert!(matches!(
        rec,
        BootReceiptReconciliation::Completed(ref r)
            if r.handoff_id == 1
                && r.trampoline_to_entry_us == 142_000
                && r.outcome == WarmHandoffOutcome::Completed
    ));
    assert_eq!(next_boot_ledger.pending_receipt, None);
    assert_eq!(next_boot_ledger.history.len(), 1);
    assert_eq!(next_boot_ledger.silent_failure_count(), 0);
}

#[test]
fn adversarial_iommu_and_unparked_ap_and_overlap_vetoes_fail_closed() {
    let spec = thirty_two_core_spec(7);
    let mut hw = MockBareMetalHardware::default();
    let mut ledger = WarmHandoffLedger::new();

    // 1. Adversarial IOMMU teardown while PCI bus-masters / guest DMA are active MUST fail closed!
    let mut plan = WarmHandoffQuiescePlan::new(spec.clone()).unwrap();
    let iommu_err = plan.step_teardown_iommu(&mut hw).unwrap_err();
    assert!(matches!(
        iommu_err,
        QuiesceError::ActiveDmaBlocksIommuTeardown { .. }
    ));
    assert!(hw.iommu_active);
    assert!(!plan.is_past_point_of_no_return());

    // Even after guests drain and persistent state flushes, IOMMU teardown MUST still refuse while PCI bus-masters are live.
    plan.step_drain_guests(&mut hw).unwrap();
    plan.step_flush_persistent_state(&mut hw).unwrap();
    let iommu_pci_err = plan.step_teardown_iommu(&mut hw).unwrap_err();
    assert!(matches!(
        iommu_pci_err,
        QuiesceError::ActiveDmaBlocksIommuTeardown { .. }
    ));
    assert!(hw.iommu_active);

    // Phase-order check: attempting AP park before HaltPciBusMasters / TeardownIommu is denied.
    assert_eq!(
        plan.step_park_aps(&mut hw),
        Err(QuiesceError::PhaseOrderViolation {
            expected: QuiescePhase::HaltPciBusMasters,
            attempted: QuiescePhase::ParkApplicationProcessors,
        })
    );

    // Complete HaltPciBusMasters + TeardownIommu cleanly, then inject 1 unparked AP (#17 -> idx 16)!
    plan.step_halt_pci_bus_masters(&mut hw).unwrap();
    plan.step_teardown_iommu(&mut hw).unwrap();
    assert!(!hw.iommu_active);

    hw.unparked_ap_zero_idx = Some(16); // AP #17 fails to ack park!
    let park_err = plan.step_park_aps(&mut hw).unwrap_err();
    assert_eq!(
        park_err,
        QuiesceError::ApParkTimeout {
            expected_aps: 31,
            parked_aps: 30,
            unparked_indices: vec![17],
        }
    );

    // Attempting watchdog+receipt or trampoline jump while 1 AP remains unparked MUST fail closed!
    assert_eq!(
        plan.step_arm_watchdog_and_commit_receipt(&mut hw, &mut ledger, 1000),
        Err(QuiesceError::UnparkedApBlocksJump {
            expected_aps: 31,
            parked_aps: 30,
        })
    );
    assert_eq!(
        plan.verify_ready_for_trampoline_jump(),
        Err(QuiesceError::UnparkedApBlocksJump {
            expected_aps: 31,
            parked_aps: 30,
        })
    );
    assert!(!hw.watchdog_armed);
    assert!(ledger.pending_receipt.is_none());

    // Recover AP #17 -> full 31/31 APs park cleanly, then jump gate passes.
    hw.unparked_ap_zero_idx = None;
    assert_eq!(plan.step_park_aps(&mut hw).unwrap(), 31);
    plan.step_arm_watchdog_and_commit_receipt(&mut hw, &mut ledger, 12_345)
        .unwrap();
    plan.verify_ready_for_trampoline_jump()
        .expect("all 31 APs parked and hardware quiesced");

    // 2. Trampoline / framebuffer / ACPI NVS physical overlap rejections.
    let mut overlap_fb = spec.clone();
    overlap_fb.regions.trampoline = PhysRange::new(0xD000_0000, 4096);
    assert!(matches!(
        WarmHandoffQuiescePlan::new(overlap_fb),
        Err(QuiesceError::RegionOverlap {
            first_name: "trampoline",
            second_name: "framebuffer",
            ..
        })
    ));

    let mut overlap_acpi = spec;
    overlap_acpi.regions.staged_elf = PhysRange::new(0xBFFF_2000, 64 * 1024);
    assert!(matches!(
        WarmHandoffQuiescePlan::new(overlap_acpi),
        Err(QuiesceError::RegionOverlap {
            first_name: "staged_elf",
            second_name: "acpi_nvs",
            ..
        })
    ));
}

#[test]
fn dirty_storage_veto_and_exact_reverse_order_rollback_leave_zero_stranded_hardware() {
    let spec = thirty_two_core_spec(12);

    // Scenario A: dirty snapshot veto aborts cleanly and resumes drained guests.
    let mut dirty_hw = MockBareMetalHardware {
        dirty_snapshot: true,
        ..Default::default()
    };
    let mut ledger = WarmHandoffLedger::new();

    let err =
        execute_quiesce_sequence(spec.clone(), &mut dirty_hw, &mut ledger, 1_000).unwrap_err();
    assert!(matches!(err, QuiesceError::UnflushedPersistentState(_)));
    assert!(dirty_hw.iommu_active);
    assert!(!dirty_hw.watchdog_armed);
    assert!(ledger.pending_receipt.is_none());
    assert!(matches!(
        dirty_hw.events.as_slice(),
        [
            TraceEvent::DrainGuests(2),
            TraceEvent::FlushPersistent,
            TraceEvent::ResumeGuests(ids)
        ] if ids == &[101, 202]
    ));

    // Scenario B: all 5 PCI devices halt forward (NVMe -> GPU -> xHCI -> NIC -> HDA),
    // then pre-IOMMU-teardown failure triggers exact reverse-order restoration before resuming guests!
    let mut rollback_hw = MockBareMetalHardware {
        fail_iommu_teardown: true,
        ..Default::default()
    };
    let err2 =
        execute_quiesce_sequence(spec.clone(), &mut rollback_hw, &mut ledger, 2_000).unwrap_err();
    assert!(matches!(err2, QuiesceError::IommuTeardownFailed(_)));
    // IOMMU teardown failed without dropping IOMMU!
    assert!(rollback_hw.iommu_active);

    let restores: Vec<(u8, u8, u8)> = rollback_hw
        .events
        .iter()
        .filter_map(|e| match e {
            TraceEvent::RestorePci(b, d, f) => Some((*b, *d, *f)),
            _ => None,
        })
        .collect();
    assert_eq!(
        restores,
        vec![(5, 0, 3), (4, 0, 0), (3, 0, 0), (2, 0, 0), (1, 0, 0)],
        "PCI devices must restore in exact reverse order (HDA -> NIC -> xHCI -> GPU -> NVMe)"
    );
    let last_restore_idx = rollback_hw
        .events
        .iter()
        .rposition(|e| matches!(e, TraceEvent::RestorePci(_, _, _)))
        .unwrap();
    let resume_idx = rollback_hw
        .events
        .iter()
        .rposition(|e| matches!(e, TraceEvent::ResumeGuests(_)))
        .unwrap();
    assert!(
        last_restore_idx < resume_idx,
        "all PCI devices must restore before guests resume"
    );

    // Scenario C: partial PCI halt failure on 4th device (NIC 04:00.0) restores ONLY first 3 in reverse!
    let mut partial_hw = MockBareMetalHardware {
        fail_halt_on_bdf: Some((4, 0, 0)),
        ..Default::default()
    };
    let err3 =
        execute_quiesce_sequence(spec.clone(), &mut partial_hw, &mut ledger, 2_500).unwrap_err();
    assert!(matches!(err3, QuiesceError::PciHaltFailed { .. }));
    let partial_restores: Vec<(u8, u8, u8)> = partial_hw
        .events
        .iter()
        .filter_map(|e| match e {
            TraceEvent::RestorePci(b, d, f) => Some((*b, *d, *f)),
            _ => None,
        })
        .collect();
    assert_eq!(partial_restores, vec![(3, 0, 0), (2, 0, 0), (1, 0, 0)]);

    // Scenario D: rollback past IOMMU teardown is refused fail-closed.
    let mut ponr_hw = MockBareMetalHardware::default();
    let mut ponr_plan = WarmHandoffQuiescePlan::new(spec).unwrap();
    ponr_plan.step_drain_guests(&mut ponr_hw).unwrap();
    ponr_plan.step_flush_persistent_state(&mut ponr_hw).unwrap();
    ponr_plan.step_halt_pci_bus_masters(&mut ponr_hw).unwrap();
    ponr_plan.step_teardown_iommu(&mut ponr_hw).unwrap();
    assert!(ponr_plan.is_past_point_of_no_return());
    assert!(matches!(
        ponr_plan.rollback_aborted_quiesce(&mut ponr_hw),
        Err(QuiesceError::PastPointOfNoReturn { .. })
    ));
}

#[test]
fn silent_warm_failure_corrupt_crc_and_100_cycle_ledger_churn() {
    let mut ledger = WarmHandoffLedger::new();
    let mut ids_seen = BTreeSet::new();

    for cycle in 1u64..=100 {
        let mut spec = thirty_two_core_spec(cycle);
        spec.source_kernel_sha256 = [cycle as u8; 32];
        spec.target_kernel_sha256 = [(cycle.wrapping_add(1)) as u8; 32];
        spec.target_slot = if cycle % 2 == 0 {
            String::from("slot_b")
        } else {
            String::from("stable")
        };

        if cycle % 10 == 0 {
            // Simulate pre-jump aborted attempt logged into rolling history ring.
            ledger
                .record_aborted(WarmHandoffReceipt {
                    handoff_id: cycle,
                    source_kernel_sha256: spec.source_kernel_sha256,
                    target_kernel_sha256: spec.target_kernel_sha256,
                    target_slot: spec.target_slot.clone(),
                    quiesce_us: 900 + cycle,
                    trampoline_to_entry_us: 0,
                    watchdog_armed: false,
                    outcome: WarmHandoffOutcome::Pending,
                })
                .unwrap();
        } else {
            let mut hw = MockBareMetalHardware::default();
            execute_quiesce_sequence(spec.clone(), &mut hw, &mut ledger, 10_000 + cycle).unwrap();
            let raw = hw.stored_ledger.as_ref().unwrap();
            let mut booted = WarmHandoffLedger::decode(raw).unwrap();

            // Corrupt CRC check on representative cycle.
            if cycle == 25 {
                let mut bad_crc = raw.clone();
                let mid = bad_crc.len() / 2;
                bad_crc[mid] ^= 0x04;
                assert_eq!(
                    WarmHandoffLedger::decode(&bad_crc),
                    Err(QuiesceError::CorruptReceiptCrc)
                );
                let mut bad_tail = raw.clone();
                bad_tail.truncate(bad_tail.len() - 5);
                assert!(WarmHandoffLedger::decode(&bad_tail).is_err());
            }

            if cycle % 7 == 0 {
                // Simulate hardware watchdog rollback / unexpected cold boot leaving Pending receipt!
                let recon = booted.reconcile_on_boot(spec.source_kernel_sha256, 0, true);
                assert!(matches!(
                    recon,
                    BootReceiptReconciliation::SilentFailureWatchdogRolledBack { .. }
                ));
            } else if cycle % 13 == 0 {
                // Simulate booting mismatched kernel digest even without explicit cold flag!
                let recon = booted.reconcile_on_boot([0xEE; 32], 200_000, false);
                assert!(matches!(
                    recon,
                    BootReceiptReconciliation::SilentFailureWatchdogRolledBack { .. }
                ));
            } else {
                let recon =
                    booted.reconcile_on_boot(spec.target_kernel_sha256, 95_000 + cycle, false);
                assert!(matches!(recon, BootReceiptReconciliation::Completed(_)));
            }
            ledger = booted;
        }
        assert!(ledger.history.len() <= WARM_LEDGER_RING_CAPACITY);
        assert!(ids_seen.insert(cycle));
    }

    assert_eq!(ledger.history.len(), WARM_LEDGER_RING_CAPACITY);
    let kept_ids: Vec<u64> = ledger.history.iter().map(|r| r.handoff_id).collect();
    let expected_ids: Vec<u64> = (85..=100).collect();
    assert_eq!(kept_ids, expected_ids);
    assert!(ledger.silent_failure_count() > 0);
    let status = ledger.to_status_json();
    assert!(status.contains("\"magic\":\"CRNWRM01\""));
    assert!(status.contains("\"history_capacity\":16"));

    // Built-in deterministic kernel selftest must also pass cleanly.
    let selftest = run_selftest();
    assert!(selftest.passed, "run_selftest failed: {}", selftest.detail);
    assert_eq!(selftest.phases_verified, 6);
    assert_eq!(selftest.parked_aps, 31);
    assert!(selftest.receipt_crc_verified);
    assert!(selftest.rollback_verified);
}
