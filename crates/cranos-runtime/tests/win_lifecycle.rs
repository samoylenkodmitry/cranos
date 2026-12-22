use cranos_runtime::win_lifecycle::{
    AccessBoundaryLevel, ActiveWindowsBacking, AgentGen, AtomicImportManager, BaseRevision, EnvId,
    EnvPhase, FileRequestState, ImageOrigin, InputOwner, InputRouteResult, LauncherAction, RunId,
    SessionGen, StorageLeaseTable, StorageMountError, WindowContinuityProof, WindowsBackingMode,
    WindowsEnvController, WindowsReuseDecision, check_running_windows_reuse,
    classify_uefi_disk_spec, derive_access_boundary, resolve_launcher_action,
    validate_persistent_overlay,
};
use cranos_runtime::win_platform::VirtualHpet;

fn base_rev(seed: u8) -> BaseRevision {
    BaseRevision {
        partition_guid: [0x11; 16],
        byte_len: 128 * 1024 * 1024 * 1024,
        content_hash: [seed; 32],
    }
}

#[test]
fn base_drift_with_same_guid_and_size_refuses_overlay_unrelated_disk_blocked_and_cancelled_import_preserves_prior() {
    // 1. Untouched base block changes between sessions while partition GUID & size remain identical.
    let rev_a = base_rev(0xAA);
    let rev_b = base_rev(0xBB);
    assert_eq!(rev_a.partition_guid, rev_b.partition_guid);
    assert_eq!(rev_a.byte_len, rev_b.byte_len);
    assert_eq!(validate_persistent_overlay(&rev_a, Some(&rev_a)), Ok(()));
    assert_eq!(
        validate_persistent_overlay(&rev_a, Some(&rev_b)),
        Err(StorageMountError::BaseRevisionDriftedOverlayPreserved)
    );
    assert_eq!(
        validate_persistent_overlay(&rev_a, None),
        Err(StorageMountError::MissingManagedImage)
    );

    // 2. Unrelated host disk (e.g. Linux nvme0) NEVER appears in the guest's resolved disk list.
    let host_disks = [0u32, 1u32, 2u32];
    let managed = WindowsBackingMode::ManagedImage {
        base_rev: rev_a,
        overlay_id: String::from("ov-1"),
        origin: ImageOrigin::CleanProvisioned,
    };
    assert_eq!(
        StorageLeaseTable::resolve_allowed_disks(&managed, true, &host_disks),
        Ok(Vec::new())
    );
    assert!(derive_access_boundary(&managed, false).narrow_isolation_allowed);
    assert!(!derive_access_boundary(&managed, true).narrow_isolation_allowed);

    let imported = WindowsBackingMode::ManagedImage {
        base_rev: rev_a,
        overlay_id: String::from("ov-2"),
        origin: ImageOrigin::ImportedPhysicalWindows,
    };
    let imp_summary = derive_access_boundary(&imported, false);
    assert_eq!(imp_summary.level, AccessBoundaryLevel::ImportedExistingWindowsProfile);
    assert!(!imp_summary.narrow_isolation_allowed);

    let ephemeral = WindowsBackingMode::PhysicalPartitionEphemeral {
        disk_id: 1,
        partition_guid: rev_a.partition_guid,
        expected_size_bytes: rev_a.byte_len,
    };
    assert_eq!(
        StorageLeaseTable::resolve_allowed_disks(&ephemeral, true, &host_disks),
        Ok(vec![1])
    );
    assert!(derive_access_boundary(&ephemeral, false).temporary_warning);

    let legacy = WindowsBackingMode::LegacyWholeDisk {
        allowed_disks: vec![1],
    };
    assert_eq!(
        StorageLeaseTable::resolve_allowed_disks(&legacy, true, &host_disks),
        Err(StorageMountError::IndividualAppCannotUseWholeDisk)
    );
    assert_eq!(
        StorageLeaseTable::resolve_allowed_disks(&legacy, false, &host_disks),
        Ok(vec![1])
    );

    // 3. StorageLeaseTable enforces exclusive RO session lease vs concurrent writers & dirty source.
    let mut leases = StorageLeaseTable::new();
    assert_eq!(
        leases.acquire_ephemeral_ro(1, rev_a.partition_guid, false),
        Err(StorageMountError::InconsistentSourceVolume)
    );
    let ro_lease = leases
        .acquire_ephemeral_ro(1, rev_a.partition_guid, true)
        .expect("clean ephemeral RO lease");
    assert_eq!(
        leases.acquire_writer(1, rev_a.partition_guid),
        Err(StorageMountError::ActiveWriterConflict)
    );
    assert!(leases.release(ro_lease));
    let wr_lease = leases
        .acquire_writer(1, rev_a.partition_guid)
        .expect("writer after RO release");
    assert_eq!(
        leases.acquire_ephemeral_ro(1, rev_a.partition_guid, true),
        Err(StorageMountError::ActiveWriterConflict)
    );
    assert!(leases.release(wr_lease));

    // 4. Cancelled import leaves prior environment untouched; verified commit swaps atomically.
    let mut imports = AtomicImportManager::new(Some(rev_a));
    imports.begin_import(rev_b);
    imports.cancel_import();
    assert_eq!(imports.active_base(), Some(rev_a));
    assert_eq!(imports.staged_base(), None);

    imports.begin_import(rev_b);
    assert_eq!(imports.commit_verified(rev_b.content_hash), Ok(rev_b));
    assert_eq!(imports.active_base(), Some(rev_b));

    // 5. Availability-aware launcher choices.
    assert_eq!(
        resolve_launcher_action(true, false, false),
        LauncherAction::UseExistingWindows
    );
    assert_eq!(
        resolve_launcher_action(false, false, false),
        LauncherAction::SetUpInWindows
    );
    assert_eq!(
        resolve_launcher_action(false, true, false),
        LauncherAction::LaunchWithWine
    );
}

#[test]
fn failure_trace_ctrl_held_disconnect_recovery_desktop_dismiss_notice_and_safe_reconnect() {
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    let s1 = SessionGen(10);
    let a1 = AgentGen(1);
    let a2 = AgentGen(2);
    let r1 = RunId(101);
    let r2 = RunId(102);

    ctrl.mark_awaiting_sign_in();
    assert_eq!(ctrl.phase(), EnvPhase::AwaitingSignIn);
    ctrl.request_raise_app(r1);
    ctrl.request_raise_app(r1);
    assert_eq!(ctrl.queued_raises(), &[r1]);

    ctrl.on_agent_connected(s1, a1);
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(a1));

    let p1 = WindowContinuityProof {
        hwnd: 0x1001,
        pid: 4000,
        process_create_time_100ns: 99_001,
        win_token_prop: 0xCAFE_0001,
    };
    let p2 = WindowContinuityProof {
        hwnd: 0x1002,
        pid: 4001,
        process_create_time_100ns: 99_002,
        win_token_prop: 0xCAFE_0002,
    };
    let h1 = ctrl.map_window(r1, s1, p1);
    let h2 = ctrl.map_window(r2, s1, p2);

    // Two distinct intentional file opens of the same document keep distinct RequestIds.
    let (q1, g1) = ctrl.enqueue_file_request(r1, s1, "C:\\Users\\s\\report.docx");
    let (q2, _g2) = ctrl.enqueue_file_request(r1, s1, "C:\\Users\\s\\report.docx");
    assert_ne!(q1, q2);
    assert!(ctrl.mark_request_dispatched(q1, a1));

    // User holds Left Ctrl (evdev 29) in R1 right before agent A1 drops.
    assert_eq!(
        ctrl.route_key(29, true, Some(h1)),
        InputRouteResult::DeliveredToAgent(a1, h1)
    );

    // Agent drops after Q1 dispatch.
    ctrl.on_agent_disconnected();
    assert_eq!(ctrl.phase(), EnvPhase::Degraded { session_gen: s1 });
    assert_eq!(ctrl.input_owner(), InputOwner::None);
    assert!(ctrl.windows().iter().all(|w| w.disabled_placeholder));
    assert_eq!(
        ctrl.requests()[0].state,
        FileRequestState::UncertainAfterDispatch {
            grant_id: g1,
            notice_visible: true,
        }
    );
    // Input to disabled placeholders is dropped.
    assert_eq!(
        ctrl.route_key(30, true, Some(h1)),
        InputRouteResult::DroppedDisabledOrUnowned
    );

    // Force-stop without confirmation MUST fail even with zero grants; graceful shutdown works.
    assert!(ctrl.request_force_stop(false).is_err());

    // User opens Recovery Desktop and types Ctrl+S to save in R1/R2 directly on the desktop.
    ctrl.open_recovery_desktop();
    assert_eq!(ctrl.input_owner(), InputOwner::RecoveryDesktop);
    assert_eq!(
        ctrl.route_key(29, true, Some(h1)),
        InputRouteResult::DeliveredToRecoveryDesktop
    );
    assert_eq!(
        ctrl.route_key(31, true, Some(h1)),
        InputRouteResult::DeliveredToRecoveryDesktop
    );

    // Agent A2 reconnects while user is still typing in Recovery Desktop:
    // - R1 proves exact continuity -> keeps h1
    // - R2 has HWND recycled with a new process create time -> retires h2 and allocates fresh ID
    // - Q1 has NO receipt -> stays UncertainAfterDispatch (never auto-replayed!)
    let p2_recycled = WindowContinuityProof {
        hwnd: 0x1002,
        pid: 4001,
        process_create_time_100ns: 99_999,
        win_token_prop: 0xCAFE_0002,
    };
    let summary = ctrl.on_agent_reconnected(s1, a2, &[(r1, p1), (r2, p2_recycled)], &[]);
    assert_eq!(summary.survived_host_ids, vec![h1]);
    assert_eq!(summary.retired_host_ids, vec![h2]);
    assert_eq!(summary.fresh_host_ids.len(), 1);
    assert_eq!(summary.uncertain_requests, vec![q1]);
    // InputOwner stays RecoveryDesktop (NO focus hijack or input duplication!).
    assert_eq!(ctrl.input_owner(), InputOwner::RecoveryDesktop);
    assert_eq!(
        ctrl.route_key(32, true, Some(h1)),
        InputRouteResult::DeliveredToRecoveryDesktop
    );

    // Dismissing the uncertain notice hides ONLY the notice — grant g1 stays active so the editor
    // can still reopen & save the path minutes later even with zero open file handles!
    assert!(ctrl.dismiss_uncertain_notice(q1));
    assert!(ctrl.is_grant_active(r1, g1));
    assert_eq!(
        ctrl.requests()[0].state,
        FileRequestState::UncertainAfterDispatch {
            grant_id: g1,
            notice_visible: false,
        }
    );

    // Explicit manual retry creates a fresh RequestId (never re-using q1).
    let (q3, _g3) = ctrl.reopen_after_uncertain(q1).expect("manual reopen");
    assert_ne!(q3, q1);

    // User focuses reconciled app window h1: held RecoveryDesktop keys (29, 31, 32) are returned
    // for release on the working desktop seat BEFORE A2 owns input, and first app key arrives once!
    let desktop_releases = ctrl.focus_reconciled_agent().expect("switch to A2");
    assert_eq!(desktop_releases, vec![29, 31, 32]);
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(a2));
    assert_eq!(
        ctrl.route_key(30, true, Some(h1)),
        InputRouteResult::DeliveredToAgent(a2, h1)
    );

    // Same-user lock masks previews; different user session drops old pending requests & windows.
    ctrl.on_session_locked();
    assert!(ctrl.previews_masked());
    let s2 = SessionGen(11);
    let a3 = AgentGen(3);
    let switched = ctrl.on_agent_reconnected(s2, a3, &[], &[]);
    assert!(!ctrl.previews_masked());
    assert_eq!(switched.retired_host_ids.len(), 2);
    assert!(ctrl.requests().is_empty());
    assert!(!ctrl.is_grant_active(r1, g1));
}

#[test]
fn active_temporary_physical_windows_desktop_is_never_substituted_for_managed_app() {
    let win11 = ActiveWindowsBacking::ManagedImage(String::from("vol0:/cranos/win11.img"));
    let other_img = ActiveWindowsBacking::ManagedImage(String::from("vol0:/cranos/other.img"));

    // All physical/mixed specs classify as PhysicalOrMixed (including `auto`, `AUTO`, and mixed comma lists).
    for spec in [
        None,
        Some(""),
        Some("auto"),
        Some("AUTO"),
        Some("disk:auto"),
        Some("DISK:AUTO"),
        Some("disk:0"),
        Some("nvme0:cow"),
        Some("vol0:/cranos/win_boot_esp.img,disk:0"),
        Some("vol0:/cranos/win_boot_esp.img, vol0:/cranos/win11.img"),
    ] {
        assert_eq!(
            classify_uefi_disk_spec(spec),
            ActiveWindowsBacking::PhysicalOrMixed,
            "spec={spec:?} must not classify as ManagedImage"
        );
    }
    assert_eq!(classify_uefi_disk_spec(Some("vol0:/cranos/win11.img")), win11);

    assert_eq!(
        check_running_windows_reuse(None, &win11),
        Ok(WindowsReuseDecision::ColdStart)
    );
    assert_eq!(
        check_running_windows_reuse(Some(&win11), &win11),
        Ok(WindowsReuseDecision::ReuseActive)
    );
    // Different managed image MUST NOT be reused.
    assert!(check_running_windows_reuse(Some(&other_img), &win11).is_err());
    // Active physical or mixed VM MUST NOT be substituted for a managed Windows app.
    assert!(
        check_running_windows_reuse(Some(&ActiveWindowsBacking::PhysicalOrMixed), &win11).is_err()
    );
    assert!(
        check_running_windows_reuse(Some(&win11), &ActiveWindowsBacking::PhysicalOrMixed).is_err()
    );
}

#[test]
fn hpet_fires_promptly_on_both_64bit_and_32bit_oneshot_and_periodic_writes() {
    let mut hpet = VirtualHpet::new(0);
    hpet.write64(0x010, 0x3, 0);
    hpet.write64(0x100, 1 << 2, 0);
    hpet.write32(0x108, 1000, 0);
    assert_eq!(hpet.poll_irqs(50_000), [None, None, None]);
    assert_eq!(hpet.poll_irqs(100_000), [Some(2), None, None]);
    assert_eq!(hpet.poll_irqs(200_000), [None, None, None]);

    hpet.write64(0x100, (1 << 2) | (1 << 3) | (1 << 6), 200_000);
    hpet.write64(0x108, 2_500, 200_000);
    hpet.write64(0x108, 500, 200_000);
    assert_eq!(hpet.poll_irqs(250_000), [Some(2), None, None]);
    assert_eq!(hpet.poll_irqs(290_000), [None, None, None]);
    assert_eq!(hpet.poll_irqs(300_000), [Some(2), None, None]);

    // Explicit 32-bit comparator with distant deadline > 2^31 ticks ahead must NOT fire early!
    let mut h32 = VirtualHpet::new(0);
    h32.write64(0x100, 0x104, 0); // INT_ENB_CNF (bit 2) | Tn_32MODE_CNF (bit 8), route GSI 0
    h32.write32(0x108, 0xF000_0000, 0);
    h32.write64(0x010, 1, 0);
    assert_eq!(h32.poll_irqs(100), [None, None, None]); // tick 1: must NOT fire early
    assert_eq!(h32.poll_irqs(0xEFFF_FFFFu64 * 100), [None, None, None]);
    assert_eq!(h32.poll_irqs(0xF000_0000u64 * 100), [Some(0), None, None]);

    // 32-bit comparator wrap across 2^32 boundary fires only after wrap reaches comparator.
    h32.write64(0x0F0, 0xFFFF_FF00, 0xF000_0000u64 * 100);
    h32.write32(0x108, 0x0000_0100, 0xF000_0000u64 * 100);
    let base_ns = 0xF000_0000u64 * 100;
    assert_eq!(h32.poll_irqs(base_ns + 0x0FF * 100), [None, None, None]); // 0xFFFF_FFFF
    assert_eq!(h32.poll_irqs(base_ns + 0x1FF * 100), [None, None, None]); // 0x1_0000_00FF
    assert_eq!(h32.poll_irqs(base_ns + 0x200 * 100), [Some(0), None, None]); // 0x1_0000_0100
}
