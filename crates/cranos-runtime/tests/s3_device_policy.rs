use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::s3_device_policy::{
    DagError, DeviceClass, DeviceNodeId, DevicePowerState, S3HistoryRing, S3RegressionThresholds,
    S3ResumeStage, S3ResumeTrace, S3TargetProfile, S3WakeSecurity, SuspendDag, WAKE_POLICY_MAGIC,
    WakeClassification, WakePolicy, WakeSource, compare_s3_traces, evaluate_s3_resume,
    run_selftest,
};

fn fast_locked_trace() -> S3ResumeTrace {
    S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 180_000,
        platform_iommu_us: 45_000,
        i8042_restore_us: 10_000,
        nvme_ready_us: 120_000,
        display_cover_us: 210_000,
        input_ready_us: 90_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    }
}

#[test]
fn dag_default_ordering_cycle_rejection_and_transactional_rollback() {
    let mut dag = SuspendDag::cranos_default();
    let sus = dag.suspend_order().expect("default DAG must be acyclic");
    let res = dag.resume_order().expect("resume order");
    assert_eq!(sus.len(), 13);
    assert_eq!(res.len(), 13);

    // Resume order must be exact reverse of suspend order.
    let expected_res: Vec<DeviceNodeId> = sus.iter().copied().rev().collect();
    assert_eq!(res, expected_res);

    // Every dependency edge `(dep, prov)`: `dep` suspends before `prov`, `prov` resumes before `dep`.
    for &(dep, prov) in dag.edges() {
        let s_dep = sus.iter().position(|&id| id == dep).unwrap();
        let s_prov = sus.iter().position(|&id| id == prov).unwrap();
        assert!(
            s_dep < s_prov,
            "{} must suspend before {}",
            dep.label(),
            prov.label()
        );
        let r_dep = res.iter().position(|&id| id == dep).unwrap();
        let r_prov = res.iter().position(|&id| id == prov).unwrap();
        assert!(
            r_prov < r_dep,
            "{} must resume before {}",
            prov.label(),
            dep.label()
        );
    }

    // Security & hardware ordering highlights on resume.
    let pos = |id: DeviceNodeId| res.iter().position(|&x| x == id).unwrap();
    assert!(pos(DeviceNodeId::Iommu) < pos(DeviceNodeId::PcieRootPort));
    assert!(pos(DeviceNodeId::Ps2I8042) < pos(DeviceNodeId::LockScreenGuard));
    assert!(pos(DeviceNodeId::NvmeStorage) < pos(DeviceNodeId::GuestVms));
    assert!(pos(DeviceNodeId::DiscreteGpu) < pos(DeviceNodeId::DisplayCover));
    assert!(pos(DeviceNodeId::DisplayCover) < pos(DeviceNodeId::LockScreenGuard));
    assert!(pos(DeviceNodeId::LockScreenGuard) < pos(DeviceNodeId::UsbHid));
    assert!(pos(DeviceNodeId::UsbHid) < pos(DeviceNodeId::GuestVms));

    // Mid-suspend veto at NvmeStorage must roll back ONLY previously transitioned devices in reverse order.
    let nvme_idx = sus
        .iter()
        .position(|&id| id == DeviceNodeId::NvmeStorage)
        .unwrap();
    let expected_rolled_back: Vec<DeviceNodeId> = sus[..nvme_idx].iter().copied().rev().collect();
    let mut rollback_log = Vec::new();
    let abort = dag
        .execute_suspend_with_rollback(
            |id, _| {
                if id == DeviceNodeId::NvmeStorage {
                    Err(String::from("active ESP flush pending"))
                } else {
                    Ok(())
                }
            },
            |id| rollback_log.push(id),
        )
        .expect_err("veto must abort suspend");

    assert_eq!(abort.vetoed_by, Some(DeviceNodeId::NvmeStorage));
    assert_eq!(abort.rolled_back, expected_rolled_back);
    assert_eq!(rollback_log, expected_rolled_back);
    assert_eq!(abort.stranded_suspended_count, 0);
    assert_eq!(dag.suspended_count(), 0);
    assert!(dag.nodes().iter().all(|n| n.power_state.is_active()));

    // Clean full suspend -> D3, followed by exact reverse resume -> D0.
    let mut resume_log = Vec::new();
    let receipt = dag.execute_suspend(|_, _| Ok(())).expect("clean suspend");
    assert_eq!(dag.suspended_count(), 13);
    assert_eq!(receipt.resume_order, res);
    let resumed = dag
        .execute_resume(|id| {
            resume_log.push(id);
            Ok(())
        })
        .expect("clean resume");
    assert_eq!(resumed, res);
    assert_eq!(resume_log, res);
    assert_eq!(dag.suspended_count(), 0);

    // Reject duplicate nodes, invalid sleep states, self-dependencies, unknown nodes, and cycles.
    assert_eq!(
        dag.add_node(
            DeviceNodeId::Iommu,
            DeviceClass::Platform,
            DevicePowerState::D3Hot,
            1
        ),
        Err(DagError::DuplicateNode(DeviceNodeId::Iommu))
    );
    assert_eq!(
        dag.add_node(
            DeviceNodeId::Custom(99),
            DeviceClass::Platform,
            DevicePowerState::D0Active,
            1
        ),
        Err(DagError::InvalidSleepState(DevicePowerState::D0Active))
    );
    assert_eq!(
        dag.add_dependency(DeviceNodeId::Iommu, DeviceNodeId::Iommu),
        Err(DagError::SelfDependency(DeviceNodeId::Iommu))
    );
    assert_eq!(
        dag.add_dependency(DeviceNodeId::Custom(77), DeviceNodeId::Iommu),
        Err(DagError::UnknownNode(DeviceNodeId::Custom(77)))
    );

    let mut cyclic = SuspendDag::new();
    cyclic
        .add_node(
            DeviceNodeId::Custom(1),
            DeviceClass::Platform,
            DevicePowerState::D3Hot,
            1,
        )
        .unwrap();
    cyclic
        .add_node(
            DeviceNodeId::Custom(2),
            DeviceClass::Storage,
            DevicePowerState::D3Hot,
            2,
        )
        .unwrap();
    cyclic
        .add_dependency(DeviceNodeId::Custom(1), DeviceNodeId::Custom(2))
        .unwrap();
    cyclic
        .add_dependency(DeviceNodeId::Custom(2), DeviceNodeId::Custom(1))
        .unwrap();
    assert!(matches!(
        cyclic.suspend_order(),
        Err(DagError::CycleDetected { .. })
    ));
    assert!(cyclic.execute_suspend(|_, _| Ok(())).is_err());
}

#[test]
fn wake_policy_allowlist_spurious_classification_and_crns3p01_persistence() {
    let mut policy = WakePolicy::safe_default();
    assert!(policy.is_enabled(WakeSource::PowerButton));
    assert!(policy.is_enabled(WakeSource::LidOpen));
    assert!(policy.is_enabled(WakeSource::Ps2Keyboard));
    assert!(policy.is_enabled(WakeSource::UsbKeyboard));
    assert!(!policy.is_enabled(WakeSource::UsbMouse));
    assert!(!policy.is_enabled(WakeSource::WakeOnLan));
    assert!(!policy.is_enabled(WakeSource::RtcAlarm));
    assert!(!policy.is_enabled(WakeSource::PciePme));
    assert_eq!(
        policy.enabled_sources(),
        vec![
            WakeSource::PowerButton,
            WakeSource::LidOpen,
            WakeSource::Ps2Keyboard,
            WakeSource::UsbKeyboard,
        ]
    );

    assert_eq!(
        policy.classify_wake_event(Some(WakeSource::PowerButton)),
        WakeClassification::Authorized {
            source: WakeSource::PowerButton
        }
    );
    assert!(
        policy
            .classify_wake_event(Some(WakeSource::UsbMouse))
            .is_spurious()
    );
    assert!(
        policy
            .classify_wake_event(Some(WakeSource::WakeOnLan))
            .is_spurious()
    );
    assert!(
        policy
            .classify_wake_event(Some(WakeSource::PciePme))
            .is_spurious()
    );
    assert!(policy.classify_wake_event(None).is_spurious());

    // Owner opts into WakeOnLan and disables UsbKeyboard.
    policy.set_enabled(WakeSource::WakeOnLan, true);
    policy.set_enabled(WakeSource::UsbKeyboard, false);
    assert!(
        !policy
            .classify_wake_event(Some(WakeSource::WakeOnLan))
            .is_spurious()
    );
    assert!(
        policy
            .classify_wake_event(Some(WakeSource::UsbKeyboard))
            .is_spurious()
    );

    // CRNS3P01 persistence & CRC32 validation.
    let wire = policy.encode();
    assert_eq!(&wire[..8], &WAKE_POLICY_MAGIC);
    assert_eq!(WakePolicy::decode(&wire), Ok(policy));
    assert!(policy.to_json().contains("\"wake_on_lan\":true"));

    let mut bad_crc = wire;
    bad_crc[15] ^= 0x01;
    assert_eq!(
        WakePolicy::decode(&bad_crc),
        Err("wake policy CRC32 mismatch")
    );
    let (fallback, reason) = WakePolicy::decode_or_default(&bad_crc);
    assert_eq!(fallback, WakePolicy::safe_default());
    assert!(reason.is_some());

    let mut bad_magic = wire;
    bad_magic[0] = b'X';
    assert!(WakePolicy::decode(&bad_magic).is_err());
    assert!(WakePolicy::decode(&wire[..10]).is_err());
}

#[test]
fn resume_budget_gate_and_wake_lock_security_invariants() {
    let policy = WakePolicy::safe_default();
    let fast = fast_locked_trace();
    assert_eq!(fast.total_us(), 655_000);
    let verdict = evaluate_s3_resume(&fast, S3TargetProfile::BareMetalTarget, Some(policy));
    assert!(verdict.passed, "{:?}", verdict.violations);
    assert!(verdict.security_ok);
    assert!(verdict.total_within_budget);
    assert!(verdict.failed_stages.is_empty());

    // Exact 1000 ms fails strict `< 1,000 ms` BareMetalTarget even when stages stay within individual bounds.
    let exact_1s = S3ResumeTrace {
        firmware_wake_us: 250_000,
        platform_iommu_us: 80_000,
        i8042_restore_us: 20_000,
        nvme_ready_us: 200_000,
        display_cover_us: 300_000,
        input_ready_us: 150_000,
        ..fast
    };
    assert_eq!(exact_1s.total_us(), 1_000_000);
    let v_1s = evaluate_s3_resume(&exact_1s, S3TargetProfile::BareMetalTarget, Some(policy));
    assert!(!v_1s.passed);
    assert!(!v_1s.total_within_budget);

    // Individual overrun in each stage fails closed on BareMetalTarget.
    for (stage, mut trace) in [
        (S3ResumeStage::FirmwareWake, fast),
        (S3ResumeStage::PlatformIommu, fast),
        (S3ResumeStage::I8042Restore, fast),
        (S3ResumeStage::NvmeReady, fast),
        (S3ResumeStage::DisplayCover, fast),
        (S3ResumeStage::InputReady, fast),
    ] {
        match stage {
            S3ResumeStage::FirmwareWake => trace.firmware_wake_us = 260_000,
            S3ResumeStage::PlatformIommu => trace.platform_iommu_us = 95_000,
            S3ResumeStage::I8042Restore => trace.i8042_restore_us = 35_000,
            S3ResumeStage::NvmeReady => trace.nvme_ready_us = 240_000,
            S3ResumeStage::DisplayCover => trace.display_cover_us = 330_000,
            S3ResumeStage::InputReady => trace.input_ready_us = 175_000,
        }
        let res = evaluate_s3_resume(&trace, S3TargetProfile::BareMetalTarget, Some(policy));
        assert!(!res.passed, "expected overrun for {}", stage.as_str());
        assert_eq!(res.failed_stages, vec![stage]);
    }

    // Calibrated QEMU/KVM target accepts slower emulated resume that fails bare-metal target.
    let qemu_trace = S3ResumeTrace {
        firmware_wake_us: 500_000,
        platform_iommu_us: 150_000,
        i8042_restore_us: 30_000,
        nvme_ready_us: 380_000,
        display_cover_us: 520_000,
        input_ready_us: 200_000,
        ..fast
    };
    assert!(
        !evaluate_s3_resume(&qemu_trace, S3TargetProfile::BareMetalTarget, Some(policy)).passed
    );
    assert!(evaluate_s3_resume(&qemu_trace, S3TargetProfile::QemuKvmTarget, Some(policy)).passed);

    // Wake-lock security invariants fail unconditionally on fast locked resume if any guard is violated.
    let mut no_blank = fast;
    no_blank.security.shadow_blanked_before_sleep = false;
    let r_no_blank = evaluate_s3_resume(&no_blank, S3TargetProfile::BareMetalTarget, Some(policy));
    assert!(!r_no_blank.passed);
    assert!(!r_no_blank.security_ok);

    let mut unmask_early = fast;
    unmask_early.security.cover_painted_before_input_unmask = false;
    let r_unmask = evaluate_s3_resume(
        &unmask_early,
        S3TargetProfile::BareMetalTarget,
        Some(policy),
    );
    assert!(!r_unmask.passed);
    assert!(!r_unmask.security_ok);

    let mut no_xlate = fast;
    no_xlate.security.i8042_xlate_restored = false;
    let r_xlate = evaluate_s3_resume(&no_xlate, S3TargetProfile::BareMetalTarget, Some(policy));
    assert!(!r_xlate.passed);
    assert!(!r_xlate.security_ok);

    // Unlocked session passes without lock-screen cover requirement.
    let mut unlocked = fast;
    unlocked.security = S3WakeSecurity {
        locked_before_sleep: false,
        shadow_blanked_before_sleep: false,
        cover_painted_before_input_unmask: false,
        i8042_xlate_restored: false,
    };
    assert!(evaluate_s3_resume(&unlocked, S3TargetProfile::BareMetalTarget, Some(policy)).passed);
}

#[test]
fn s3_history_ring_hundred_cycles_percentiles_crc32_and_regression_diff() {
    let policy = WakePolicy::safe_default();
    let base = fast_locked_trace();
    let mut ring = S3HistoryRing::new();
    assert_eq!(ring.capacity(), 16);

    // Record 100 S3 cycles; cycles 1..=84 wrap out cleanly leaving 85..=100.
    for cycle in 1u64..=100 {
        let mut t = base;
        t.nvme_ready_us = 100_000 + cycle * 1_000;
        if cycle == 95 {
            t.wake_source = Some(WakeSource::UsbMouse); // spurious source recorded cleanly
        }
        ring.record(&t, S3TargetProfile::BareMetalTarget, Some(policy));
    }
    assert_eq!(ring.len(), 16);
    assert_eq!(ring.last_cycle_seq(), 100);
    assert_eq!(ring.entries().first().unwrap().cycle_seq, 85);
    assert_eq!(ring.entries().last().unwrap().cycle_seq, 100);
    assert!(
        ring.entries()
            .iter()
            .find(|e| e.cycle_seq == 95)
            .unwrap()
            .spurious_wake
    );

    // Retained NvmeReady values are 185_000..=200_000 us (16 sorted samples):
    // p50 idx = (16 * 50).div_ceil(100) - 1 = 7 -> 192_000 us
    // p95 idx = (16 * 95).div_ceil(100) - 1 = 15 -> 200_000 us
    let nvme_stats = ring.stage_stats(S3ResumeStage::NvmeReady);
    assert_eq!(nvme_stats.sample_count, 16);
    assert_eq!(nvme_stats.p50_us, Some(192_000));
    assert_eq!(nvme_stats.p95_us, Some(200_000));
    assert_eq!(nvme_stats.max_us, Some(200_000));

    // CRNS3H01 serialization round-trip and tamper detection.
    let wire = ring.encode().expect("encode CRNS3H01");
    assert_eq!(S3HistoryRing::decode(&wire), Ok(ring.clone()));

    let mut bad_outer = wire.clone();
    let end = bad_outer.len() - 1;
    bad_outer[end] ^= 0x80;
    assert_eq!(
        S3HistoryRing::decode(&bad_outer),
        Err("S3 history outer CRC32 mismatch")
    );
    let (reset_ring, err) = S3HistoryRing::decode_recover(&bad_outer);
    assert!(reset_ring.is_empty());
    assert!(err.is_some());

    // Tamper entry payload and re-compute outer CRC -> per-entry CRC must still fail closed!
    let mut bad_inner = wire.clone();
    bad_inner[36] ^= 0x10;
    let body_len = bad_inner.len() - 4;
    let patched_outer = crc32_ieee(&bad_inner[..body_len]).to_le_bytes();
    bad_inner[body_len..].copy_from_slice(&patched_outer);
    assert_eq!(
        S3HistoryRing::decode(&bad_inner),
        Err("S3 history entry CRC32 mismatch")
    );

    // Regression diffing: ignore sub-threshold jitter, catch single-stage regression and security violation.
    let thresholds = S3RegressionThresholds::new(10, 5_000);
    let mut jitter = base;
    jitter.i8042_restore_us += 3_000; // +30% relative, but below 5_000 us jitter floor -> pass
    jitter.display_cover_us += 15_000; // +7.1% < 10% relative threshold -> pass
    let ok_diff = compare_s3_traces(&base, &jitter, thresholds);
    assert!(ok_diff.passed, "{:?}", ok_diff.violations);
    assert_eq!(ok_diff.worst_offending_stage, None);

    let mut regressed = base;
    regressed.display_cover_us += 80_000; // +38% > 10%, > 5_000 us
    let bad_diff = compare_s3_traces(&base, &regressed, thresholds);
    assert!(!bad_diff.passed);
    assert_eq!(
        bad_diff.worst_offending_stage,
        Some(S3ResumeStage::DisplayCover)
    );
    assert_eq!(bad_diff.regressed_stages, vec![S3ResumeStage::DisplayCover]);

    // Self-test entry point passes all checks and produces valid summary JSON.
    let selftest = run_selftest();
    assert!(selftest.passed, "{:?}", selftest.checks);
    assert_eq!(selftest.checks_passed, selftest.checks_total);
    assert!(selftest.to_json().contains("\"passed\":true"));
}
