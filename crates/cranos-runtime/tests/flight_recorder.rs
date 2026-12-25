// Host integration tests for Stream 60 (#2, #602, #1):
// zero-allocation 256-slot flight recorder wrap-around, previous-boot post-mortem
// classification, rolling-window boot-loop Safe-Mode guard, two-bank CRNFLT01 power-loss
// recovery, PII scrubbing, 100-boot churn, and run_selftest().

use std::cell::RefCell;

use cranos_runtime::flight_recorder::{
    BootHistoryLedger, BootOutcome, FLIGHT_RING_CAPACITY, FLIGHT_STORE_BANKS, FlightError,
    FlightEventKind, FlightRecorder, FlightSnapshot, FlightStoreIo, SafeModeDecision,
    SafeModePolicy, commit_two_bank, hash_symbol, restore_two_bank, run_selftest,
    sanitize_diagnostic_tag,
};

struct MockTwoBankIo {
    banks: RefCell<[Option<Vec<u8>>; 2]>,
    corrupt_next_write: RefCell<bool>,
}

impl MockTwoBankIo {
    fn new() -> Self {
        Self {
            banks: RefCell::new([None, None]),
            corrupt_next_write: RefCell::new(false),
        }
    }

    fn bank_idx(path: &str) -> usize {
        if path == FLIGHT_STORE_BANKS[0] { 0 } else { 1 }
    }

    fn raw_bank(&self, idx: usize) -> Option<Vec<u8>> {
        self.banks.borrow()[idx].clone()
    }

    fn overwrite_raw(&self, idx: usize, data: Vec<u8>) {
        self.banks.borrow_mut()[idx] = Some(data);
    }

    fn arm_torn_write(&self) {
        *self.corrupt_next_write.borrow_mut() = true;
    }
}

impl FlightStoreIo for MockTwoBankIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow()[Self::bank_idx(path)].clone())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let idx = Self::bank_idx(path);
        if *self.corrupt_next_write.borrow() {
            *self.corrupt_next_write.borrow_mut() = false;
            let cut = data.len() / 2;
            self.banks.borrow_mut()[idx] = Some(data[..cut].to_vec());
            return Err(String::from("simulated power loss mid-write"));
        }
        self.banks.borrow_mut()[idx] = Some(data.to_vec());
        Ok(())
    }
}

#[test]
fn thousand_event_ring_wrap_preserves_exact_latest_256_monotonic_events() {
    let mut rec = FlightRecorder::new(42);
    assert_eq!(rec.boot_id(), 42);
    assert!(rec.is_empty());

    let kinds = [
        FlightEventKind::BootMilestone,
        FlightEventKind::DisplayModeChange,
        FlightEventKind::GpuFaultOrReset,
        FlightEventKind::DesktopPauseSpike,
        FlightEventKind::ThermalThrottle,
        FlightEventKind::ContainerFault,
        FlightEventKind::S3SuspendResume,
    ];
    for i in 0..1_000u64 {
        let kind = kinds[(i as usize) % kinds.len()];
        let ev = rec.record(i * 50, (i % 8) as u16, kind, i as u32, i * 3, i * 7);
        assert_eq!(ev.seq, i + 1);
    }

    assert_eq!(rec.len(), FLIGHT_RING_CAPACITY);
    assert_eq!(rec.total_recorded(), 1_000);
    assert_eq!(rec.dropped_events_before_wrap(), 1_000 - 256);

    let ordered = rec.ordered_events();
    assert_eq!(ordered.len(), 256);
    for (idx, ev) in ordered.iter().enumerate() {
        let expected_seq = 745 + idx as u64;
        assert_eq!(ev.seq, expected_seq);
        assert_eq!(ev.uptime_us, (expected_seq - 1) * 50);
    }

    let tail10 = rec.latest_events(10);
    assert_eq!(tail10.len(), 10);
    assert_eq!(tail10[0].seq, 991);
    assert_eq!(tail10[9].seq, 1_000);
}

#[test]
fn previous_boot_classification_boot_loop_safe_mode_and_dwell_reset() {
    let policy = SafeModePolicy::default();
    let mut ledger = BootHistoryLedger::new();

    // Boot 1: clean shutdown -> Boot 2 starts NormalBoot.
    let (b1, prev0, dec1) = ledger.begin_boot(1_000, &[], policy).unwrap();
    assert_eq!(b1, 1);
    assert_eq!(prev0, None);
    assert_eq!(dec1, SafeModeDecision::NormalBoot);
    let mut rec1 = FlightRecorder::new(b1);
    rec1.record(5_000_000, 0, FlightEventKind::CleanShutdown, 0, 0, 0);

    let (b2, prev1, dec2) = ledger
        .begin_boot(1_050, &rec1.ordered_events(), policy)
        .unwrap();
    assert_eq!(b2, 2);
    assert_eq!(prev1, Some(BootOutcome::CleanShutdown));
    assert_eq!(dec2, SafeModeDecision::NormalBoot);
    assert_eq!(ledger.unclean_streak(), 0);

    // Boot 2: KernelPanic -> streak = 1.
    let mut rec2 = FlightRecorder::new(b2);
    let sym_hash = hash_symbol("nvgpu_fault_panic");
    rec2.record(
        2_000_000,
        1,
        FlightEventKind::KernelPanic,
        0xE014,
        sym_hash,
        0,
    );

    let (b3, prev2, dec3) = ledger
        .begin_boot(1_100, &rec2.ordered_events(), policy)
        .unwrap();
    assert_eq!(b3, 3);
    assert_eq!(
        prev2,
        Some(BootOutcome::KernelPanic {
            code: 0xE014,
            pc_hash: sym_hash
        })
    );
    assert_eq!(dec3, SafeModeDecision::NormalBoot);
    assert_eq!(ledger.unclean_streak(), 1);

    // Boot 3: WatchdogReset -> streak = 2.
    let mut rec3 = FlightRecorder::new(b3);
    rec3.record(3_000_000, 0, FlightEventKind::WatchdogPreTimeout, 9, 0, 0);

    let (b4, prev3, dec4) = ledger
        .begin_boot(1_160, &rec3.ordered_events(), policy)
        .unwrap();
    assert_eq!(b4, 4);
    assert_eq!(prev3, Some(BootOutcome::WatchdogReset));
    assert_eq!(dec4, SafeModeDecision::NormalBoot);
    assert_eq!(ledger.unclean_streak(), 2);

    // Boot 4: UnexpectedPowerLoss (no shutdown/panic/watchdog record) -> streak = 3 => EnterSafeMode!
    let (b5, prev4, dec5) = ledger.begin_boot(1_210, &[], policy).unwrap();
    assert_eq!(b5, 5);
    assert_eq!(prev4, Some(BootOutcome::UnexpectedPowerLoss));
    assert_eq!(ledger.unclean_streak(), 3);
    assert_eq!(
        dec5,
        SafeModeDecision::EnterSafeMode {
            unclean_streak: 3,
            last_outcome: BootOutcome::UnexpectedPowerLoss,
            disable_boot_autostart: true,
            force_safe_display_mode: true,
            defer_gpu_service: true,
        }
    );

    // Before stability dwell (15 s) completes, streak must NOT reset.
    assert!(!ledger.mark_healthy_desktop_dwell(5_000_000, policy));
    assert_eq!(ledger.unclean_streak(), 3);

    // Reaching interactive desktop + stability dwell clears streak cleanly back to 0.
    assert!(ledger.mark_healthy_desktop_dwell(15_000_000, policy));
    assert_eq!(ledger.unclean_streak(), 0);

    // Warm handoff transitions cleanly without incrementing unclean streak.
    let mut rec5 = FlightRecorder::new(b5);
    rec5.record(20_000_000, 0, FlightEventKind::WarmHandoff, 0, 0, 0);
    let (_, prev5, dec6) = ledger
        .begin_boot(1_250, &rec5.ordered_events(), policy)
        .unwrap();
    assert_eq!(prev5, Some(BootOutcome::WarmHandoff));
    assert_eq!(dec6, SafeModeDecision::NormalBoot);
    assert_eq!(ledger.unclean_streak(), 0);

    // Spaced-out unclean resets (> 300 s apart) must NEVER falsely trigger Safe Mode.
    let mut spaced = BootHistoryLedger::new();
    let _ = spaced.begin_boot(10_000, &[], policy).unwrap();
    let (_, _, sd2) = spaced.begin_boot(10_400, &[], policy).unwrap();
    let (_, _, sd3) = spaced.begin_boot(10_800, &[], policy).unwrap();
    let (_, _, sd4) = spaced.begin_boot(11_200, &[], policy).unwrap();
    assert_eq!(sd2, SafeModeDecision::NormalBoot);
    assert_eq!(sd3, SafeModeDecision::NormalBoot);
    assert_eq!(sd4, SafeModeDecision::NormalBoot);
    assert_eq!(spaced.unclean_streak(), 1);
}

#[test]
fn two_bank_power_loss_recovery_byte_tamper_and_pii_scrubbing() {
    let io = MockTwoBankIo::new();
    let policy = SafeModePolicy::default();
    let mut ledger = BootHistoryLedger::new();
    let (b1, _, _) = ledger.begin_boot(2_000, &[], policy).unwrap();
    ledger.record_boot_termination(
        BootOutcome::KernelPanic {
            code: 77,
            pc_hash: hash_symbol("panic_site"),
        },
        1_234_567,
        "/etc/secret_token=abc",
    );
    let mut rec = FlightRecorder::new(b1);
    rec.record(
        1_234_567,
        0,
        FlightEventKind::KernelPanic,
        77,
        hash_symbol("panic_site"),
        0,
    );

    let snap1 = FlightSnapshot::capture(0, policy, &ledger, &rec);
    let (bank0, gen1) = commit_two_bank(&io, &snap1, None).expect("commit bank 0");
    assert_eq!((bank0, gen1), (0, 1));

    // Commit gen 2 to bank 1 with a simulated mid-write power loss -> bank 0 stays 100% intact!
    let snap2 = FlightSnapshot::capture(gen1, policy, &ledger, &rec);
    io.arm_torn_write();
    assert!(matches!(
        commit_two_bank(&io, &snap2, Some(bank0)),
        Err(FlightError::PersistFailed(_))
    ));

    let restored = restore_two_bank(&io);
    assert!(!restored.all_present_corrupt());
    assert_eq!(restored.active_bank, Some(bank0));
    assert_eq!(restored.corrupt_banks, 1);
    let rsnap = restored.snapshot.expect("recovered intact bank 0");
    assert_eq!(rsnap.generation, gen1);

    // Verify PII/secret scrubbing on persisted record and exported post-mortem bundle.
    let summary = rsnap.export_sanitized_summary();
    assert_eq!(summary.panic_event_count, 1);
    assert_eq!(sanitize_diagnostic_tag("/etc/secret_token=abc"), "redacted");
    assert_eq!(
        sanitize_diagnostic_tag("gpu_flr_recovered"),
        "gpu_flr_recovered"
    );

    // Exhaustive single-byte bit-flip check: every corrupted byte fails closed with CorruptStore.
    let valid_raw = io.raw_bank(bank0).unwrap();
    for idx in 0..valid_raw.len() {
        let mut flipped = valid_raw.clone();
        flipped[idx] ^= 0x01;
        assert!(matches!(
            FlightSnapshot::decode(&flipped),
            Err(FlightError::CorruptStore(_))
        ));
    }

    // Corrupting BOTH banks reports fail-closed `all_present_corrupt() == true`.
    let mut corrupt0 = valid_raw;
    corrupt0[0] ^= 0xFF;
    io.overwrite_raw(bank0, corrupt0);
    let both_bad = restore_two_bank(&io);
    assert!(both_bad.all_present_corrupt());
    assert!(both_bad.snapshot.is_none());
    assert_eq!(both_bad.corrupt_banks, 2);
}

#[test]
fn hundred_boot_churn_zero_leaks_and_selftest_pass() {
    let io = MockTwoBankIo::new();
    let policy = SafeModePolicy::default();
    let mut ledger = BootHistoryLedger::new();
    let mut active_bank: Option<usize> = None;
    let mut generation = 0u64;
    let mut safe_mode_entries = 0u32;

    for boot_idx in 0..100u64 {
        let ts = 10_000 + boot_idx * 40;
        let prev_events = if boot_idx == 0 {
            Vec::new()
        } else {
            restore_two_bank(&io)
                .snapshot
                .map(|s| s.events)
                .unwrap_or_default()
        };
        let (bid, _, decision) = ledger.begin_boot(ts, &prev_events, policy).unwrap();
        let mut rec = FlightRecorder::new(bid);
        rec.record(100_000, 0, FlightEventKind::BootMilestone, 1, bid, 0);

        if matches!(decision, SafeModeDecision::EnterSafeMode { .. }) {
            safe_mode_entries += 1;
            assert!(ledger.mark_healthy_desktop_dwell(policy.stability_dwell_us, policy));
            rec.record(20_000_000, 0, FlightEventKind::CleanShutdown, 0, 0, 0);
        } else if boot_idx % 5 < 3 {
            // 3 consecutive unclean crashes inside 300 s trigger Safe Mode on boot_idx % 5 == 3.
            rec.record(500_000, 0, FlightEventKind::WatchdogPreTimeout, 2, 0, 0);
        } else {
            rec.record(20_000_000, 0, FlightEventKind::CleanShutdown, 0, 0, 0);
        }

        let snap = FlightSnapshot::capture(generation, policy, &ledger, &rec);
        let (bank, next_gen) = commit_two_bank(&io, &snap, active_bank).unwrap();
        active_bank = Some(bank);
        generation = next_gen;
    }

    assert!(safe_mode_entries > 0);
    assert!(ledger.history().len() <= 32);
    assert_eq!(ledger.last_boot_id(), 100);
    let final_restore = restore_two_bank(&io);
    assert_eq!(final_restore.active_bank, active_bank);
    assert_eq!(final_restore.snapshot.unwrap().generation, 100);

    let report = run_selftest().expect("run_selftest passes");
    assert_eq!(report.ring_events_recorded, 1_000);
    assert_eq!(report.ring_retained, FLIGHT_RING_CAPACITY);
    assert_eq!(report.ring_dropped, 744);
    assert!(report.boot_loop_safe_mode_verified);
    assert!(report.healthy_dwell_reset_verified);
    assert!(report.spaced_crashes_no_false_safe_mode);
    assert!(report.two_bank_recovery_verified);
    assert!(report.pii_scrubbing_verified);
}
