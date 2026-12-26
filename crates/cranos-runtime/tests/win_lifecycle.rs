use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, DEFAULT_WIN11_IMAGE_PATH,
    is_windows_vm_profile, resolve_windows_placement,
};
use cranos_runtime::system_config::LaunchPersistence;
use cranos_runtime::virtual_nvme::CowRejectReason;
use cranos_runtime::win_lifecycle::{
    AccessBoundaryLevel, ActiveWindowsBacking, AgentGen, AtomicImportManager, BaseRevision, EnvId,
    EnvPhase, FileRequestState, ImageOrigin, InputOwner, InputRouteResult, LauncherAction, RunId,
    SessionGen, StorageLeaseTable, StorageMountError, TempDiskContainer, TempDiskOverlayId,
    TempDiskUsage, TempDiskWarningTracker, WindowContinuityProof, WindowsBackingMode,
    WindowsEnvController, WindowsLaunchInbox, WindowsReuseDecision, check_running_windows_reuse,
    classify_uefi_disk_spec, classify_uefi_disk_spec_with_mode, derive_access_boundary,
    format_temp_disk_fatal_notice, resolve_launcher_action, sanitize_host_label,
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
    assert_eq!(
        ctrl.phase(),
        EnvPhase::AgentConnectedAwaitingDesktop {
            session_gen: s1,
            agent_gen: a1
        }
    );
    assert_eq!(ctrl.input_owner(), InputOwner::None);
    // Stale or locked DesktopReady must NOT mark the environment Ready.
    assert!(!ctrl.on_desktop_ready(s1, a2, true));
    assert!(!ctrl.on_desktop_ready(s1, a1, false));
    assert_eq!(ctrl.phase(), EnvPhase::Locked { session_gen: s1 });
    assert!(ctrl.previews_masked());
    // Unlocked matching DesktopReady promotes to Ready and hands input to MultiWindowAgent.
    assert!(ctrl.on_desktop_ready(s1, a1, true));
    assert_eq!(
        ctrl.phase(),
        EnvPhase::Ready {
            session_gen: s1,
            agent_gen: a1
        }
    );
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(a1));

    // Host file grants stay disabled by default for the first trusted-guest-session proof.
    assert!(!ctrl.host_file_grants_enabled());
    assert!(
        ctrl.try_enqueue_file_request(r1, s1, "C:\\Users\\s\\blocked.txt")
            .is_err()
    );
    ctrl.set_host_file_grants_enabled(true);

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
    // Reconnect stays in AgentConnectedAwaitingDesktop until unlocked DesktopReady arrives,
    // and never hijacks RecoveryDesktop.
    assert_eq!(
        ctrl.phase(),
        EnvPhase::AgentConnectedAwaitingDesktop {
            session_gen: s1,
            agent_gen: a2
        }
    );
    assert!(ctrl.on_desktop_ready(s1, a2, true));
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
    let win11 = ActiveWindowsBacking::managed_shared(
        "win11_shared",
        "vol0:/cranos/win11.img",
        "win11_shared.overlay",
        "unpinned",
    );
    let win11_desktop_only = ActiveWindowsBacking::managed_desktop_only(
        "win11_shared",
        "vol0:/cranos/win11.img",
        "win11_shared.overlay",
        "unpinned",
    );
    let other_img = ActiveWindowsBacking::managed_shared(
        "win11_shared",
        "vol0:/cranos/other.img",
        "win11_shared.overlay",
        "unpinned",
    );
    let other_profile = ActiveWindowsBacking::managed_shared(
        "win11_work",
        "vol0:/cranos/win11.img",
        "win11_shared.overlay",
        "unpinned",
    );
    let other_overlay = ActiveWindowsBacking::managed_shared(
        "win11_shared",
        "vol0:/cranos/win11.img",
        "ov-2",
        "unpinned",
    );
    let other_rev = ActiveWindowsBacking::managed_shared(
        "win11_shared",
        "vol0:/cranos/win11.img",
        "win11_shared.overlay",
        "rev-2",
    );
    let dedicated_same_img = ActiveWindowsBacking::managed_dedicated(
        "win11_shared",
        "vol0:/cranos/win11.img",
        "win11_shared.overlay",
        "unpinned",
    );
    let phys_a = ActiveWindowsBacking::PhysicalPartitionEphemeral {
        profile_id: String::from("win11_temp"),
        disk_id: 1,
        partition_guid: [0x11; 16],
        overlay_id: String::from("tmp-1"),
        shared: true,
        agent_enabled: true,
    };
    let phys_b = ActiveWindowsBacking::PhysicalPartitionEphemeral {
        profile_id: String::from("win11_temp"),
        disk_id: 1,
        partition_guid: [0x22; 16],
        overlay_id: String::from("tmp-1"),
        shared: true,
        agent_enabled: true,
    };
    let whole_disk_0 = ActiveWindowsBacking::LegacyWholeDisk {
        disk_spec: String::from("disk:0"),
    };
    let whole_disk_1 = ActiveWindowsBacking::LegacyWholeDisk {
        disk_spec: String::from("disk:1"),
    };

    // All physical/mixed specs classify as LegacyWholeDisk (including `auto`, `AUTO`, and mixed comma lists).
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
        assert!(
            matches!(
                classify_uefi_disk_spec(spec),
                ActiveWindowsBacking::LegacyWholeDisk { .. }
            ),
            "spec={spec:?} must not classify as ManagedImage"
        );
    }
    assert_eq!(
        classify_uefi_disk_spec(Some("vol0:/cranos/win11.img")),
        win11_desktop_only
    );
    assert_eq!(
        classify_uefi_disk_spec_with_mode(Some("vol0:/cranos/win11.img"), true),
        win11
    );

    assert_eq!(
        check_running_windows_reuse(None, &win11),
        Ok(WindowsReuseDecision::ColdStart)
    );
    assert_eq!(
        check_running_windows_reuse(Some(&win11), &win11),
        Ok(WindowsReuseDecision::ReuseActive)
    );
    // Desktop-only VM (`agent_enabled: false`) MUST NEVER be reused for an agent app launch!
    assert!(check_running_windows_reuse(Some(&win11_desktop_only), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&win11), &win11_desktop_only).is_err());
    // Exact profile, image, overlay, base_rev, and sharing match required:
    assert!(check_running_windows_reuse(Some(&other_img), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&other_profile), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&other_overlay), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&other_rev), &win11).is_err());
    // Dedicated launch (`shared == false`) NEVER silently attaches to any running VM!
    assert!(check_running_windows_reuse(Some(&win11), &dedicated_same_img).is_err());
    assert!(check_running_windows_reuse(Some(&dedicated_same_img), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&dedicated_same_img), &dedicated_same_img).is_err());
    // Two different physical partitions or whole-disk sets are never conflated!
    assert_eq!(
        check_running_windows_reuse(Some(&phys_a), &phys_a),
        Ok(WindowsReuseDecision::ReuseActive)
    );
    assert!(check_running_windows_reuse(Some(&phys_a), &phys_b).is_err());
    assert!(check_running_windows_reuse(Some(&phys_a), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&whole_disk_0), &whole_disk_1).is_err());
    assert_eq!(
        check_running_windows_reuse(Some(&whole_disk_0), &whole_disk_0),
        Ok(WindowsReuseDecision::ReuseActive)
    );
    // Active whole-disk desktop MUST NOT be substituted for a managed Windows app or vice versa.
    assert!(check_running_windows_reuse(Some(&whole_disk_0), &win11).is_err());
    assert!(check_running_windows_reuse(Some(&win11), &whole_disk_0).is_err());
}

fn request_editor(inbox: &mut WindowsLaunchInbox) -> RunId {
    inbox.enqueue("Editor".into(), "editor.exe".into(), vec![], String::new())
}

#[test]
fn cancel_before_boot_and_while_locked_removes_only_the_selected_run() {
    let mut ctrl = WindowsEnvController::new(EnvId(7));
    let mut inbox = WindowsLaunchInbox::new();
    let first = request_editor(&mut inbox);
    let second = request_editor(&mut inbox);
    assert_ne!(first, second);
    assert!(inbox.cancel(first));
    inbox.sync(&mut ctrl);
    assert_eq!(ctrl.queued_launches().len(), 1);
    assert_eq!(ctrl.queued_launches()[0].run_id, second);

    let session = SessionGen(20);
    ctrl.on_agent_connected(session, AgentGen(1));
    ctrl.on_session_locked();
    let third = request_editor(&mut inbox);
    let fourth = request_editor(&mut inbox);
    inbox.sync(&mut ctrl);
    assert!(inbox.cancel(third));
    assert!(!inbox.cancel(third));
    assert!(
        inbox
            .dispatch_next(&mut ctrl, |_| panic!("locked"))
            .is_none()
    );
    assert_eq!(
        inbox.pending().collect::<Vec<_>>(),
        [(second, "Editor"), (fourth, "Editor")]
    );
    assert_eq!(ctrl.queued_launches().len(), 2);
    assert!(ctrl.on_desktop_ready(session, AgentGen(1), true));
    // Cancel after the host's regular poll, just before it asks the transport to send.
    assert!(inbox.cancel(second));
    let sent = inbox.dispatch_next(&mut ctrl, |cmd| {
        assert_eq!(cmd.run_id, fourth);
        true
    });
    assert_eq!(sent, Some(fourth));
    assert_eq!(inbox.label_for_window(fourth.0 as u32), Some("Editor"));
    assert!(ctrl.queued_launches().is_empty());
    assert!(inbox.pending().next().is_none());
}

#[test]
fn transport_backpressure_preserves_cancel_and_retries_each_run_once() {
    let mut ctrl = WindowsEnvController::new(EnvId(7));
    let mut inbox = WindowsLaunchInbox::new();
    let session = SessionGen(20);
    ctrl.on_agent_connected(session, AgentGen(1));
    assert!(ctrl.on_desktop_ready(session, AgentGen(1), true));
    let first = request_editor(&mut inbox);
    let second = request_editor(&mut inbox);
    let rev = inbox.revision();
    assert!(inbox.dispatch_next(&mut ctrl, |_| false).is_none());
    assert_eq!(inbox.revision(), rev);
    let req = ctrl.queued_launches()[1].req_id;
    assert!(inbox.cancel(first));
    assert_ne!(inbox.revision(), rev);
    let rev = inbox.revision();
    assert!(inbox.dispatch_next(&mut ctrl, |_| false).is_none());
    ctrl.on_agent_disconnected();
    ctrl.on_agent_reconnected(session, AgentGen(2), &[], &[]);
    assert!(ctrl.on_desktop_ready(session, AgentGen(2), true));
    let sent = inbox.dispatch_next(&mut ctrl, |cmd| {
        assert_eq!(cmd.req_id, req);
        assert_eq!(cmd.run_id, second);
        assert_eq!(cmd.exe_path, "editor.exe");
        true
    });
    assert_eq!(sent, Some(second));
    assert_eq!(inbox.label_for_window(second.0 as u32), Some("Editor"));
    assert_ne!(inbox.revision(), rev);
    let rev = inbox.revision();
    assert!(!inbox.cancel(second));
    assert_eq!(inbox.revision(), rev);
    assert!(
        inbox
            .dispatch_next(&mut ctrl, |_| panic!("duplicate"))
            .is_none()
    );
}

#[test]
fn pending_controls_retire_on_session_change_and_vm_stop_without_reusing_ids() {
    let mut ctrl = WindowsEnvController::new(EnvId(7));
    let mut inbox = WindowsLaunchInbox::new();
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    let old_user = request_editor(&mut inbox);
    inbox.sync(&mut ctrl);
    ctrl.on_agent_disconnected();
    inbox.clear();
    ctrl.on_agent_reconnected(SessionGen(2), AgentGen(2), &[], &[]);
    assert!(inbox.pending().next().is_none());
    assert!(ctrl.queued_launches().is_empty());
    let old_vm = request_editor(&mut inbox);
    inbox.sync(&mut ctrl);
    let rev = inbox.revision();
    ctrl.on_vm_stopped();
    inbox.clear();
    assert_ne!(inbox.revision(), rev);
    let fresh = request_editor(&mut inbox);
    assert!(!inbox.cancel(old_user));
    assert!(!inbox.cancel(old_vm));
    inbox.sync(&mut ctrl);
    assert_eq!(ctrl.queued_launches().len(), 1);
    assert_eq!(ctrl.queued_launches()[0].run_id, fresh);
}

#[test]
fn failed_app_notices_are_bounded_and_retire_with_their_session() {
    let mut ctrl = WindowsEnvController::new(EnvId(7));
    ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    assert!(ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true));
    let mut inbox = WindowsLaunchInbox::new();
    let mut send = |inbox: &mut WindowsLaunchInbox, label: &str| {
        let run = inbox.enqueue(label.into(), "missing.exe".into(), vec![], String::new());
        inbox.sync(&mut ctrl);
        let req = ctrl.queued_launches()[0].req_id;
        assert_eq!(inbox.dispatch_next(&mut ctrl, |_| true), Some(run));
        (req, run)
    };
    let (req, run) = send(&mut inbox, "Document\nViewer 絵");
    let rev = inbox.revision();
    assert!(inbox.record_result(req, run, true));
    assert_ne!(inbox.revision(), rev);
    let (req, run) = send(&mut inbox, " ");
    assert!(inbox.record_result(req, run, true));
    assert_eq!(
        inbox.take_failure_notice().as_deref(),
        Some("DocumentViewer… did not start")
    );
    assert_eq!(
        inbox.take_failure_notice().as_deref(),
        Some("Windows app did not start")
    );
    let (old_req, old_run) = send(&mut inbox, "Old");
    for _ in 0..128 {
        send(&mut inbox, "Editor");
    }
    assert!(!inbox.record_result(old_req, old_run, true));
    let (req, run) = send(&mut inbox, "Viewer");
    assert!(inbox.record_result(req, run, true));
    let (req, run) = send(&mut inbox, "Editor");
    inbox.clear();
    assert_eq!(inbox.take_failure_notice(), None);
    assert!(!inbox.record_result(req, run, true));
    assert_eq!(inbox.label_for_window(run.0 as u32), None);
}

#[test]
fn lock_holds_queued_launches_until_unlocked_and_disconnect_drops_stale_closes() {
    let mut ctrl = WindowsEnvController::new(EnvId(7));
    let s1 = SessionGen(20);
    let a1 = AgentGen(1);
    let a2 = AgentGen(2);
    let r1 = RunId(301);
    let r2 = RunId(302);

    // Queue app launch before agent connects: held until unlocked DesktopReady.
    let q_launch = ctrl.enqueue_app_launch(r1, "notepad.exe", vec![], "");
    assert_eq!(ctrl.queued_launches().len(), 1);
    assert!(ctrl.drain_ready_launches().is_empty());

    ctrl.on_agent_connected(s1, a1);
    assert!(ctrl.drain_ready_launches().is_empty());

    // Lock arrives before DesktopReady: still held!
    ctrl.on_session_locked();
    assert_eq!(ctrl.phase(), EnvPhase::Locked { session_gen: s1 });
    assert!(ctrl.drain_ready_launches().is_empty());

    // Unlock + DesktopReady releases the queued launch once (peek stays pending until popped).
    assert!(ctrl.on_desktop_ready(s1, a1, true));
    assert_eq!(ctrl.peek_ready_launch().map(|l| l.req_id), Some(q_launch));
    assert_eq!(ctrl.queued_launches().len(), 1);
    let popped = ctrl.pop_ready_launch().expect("pop ready launch");
    assert_eq!(popped.req_id, q_launch);
    assert_eq!(popped.run_id, r1);
    assert!(ctrl.peek_ready_launch().is_none());
    assert!(ctrl.drain_ready_launches().is_empty());

    // Map window and enqueue a close request, then drop agent before close drains:
    // stale close bound to A1 MUST be discarded on disconnect and never replayed on A2!
    let p1 = WindowContinuityProof {
        hwnd: 0x2001,
        pid: 5100,
        process_create_time_100ns: 12345,
        win_token_prop: 0xDEAD_0001,
    };
    let h1 = ctrl.map_window(r1, s1, p1);
    assert!(ctrl.enqueue_close_request(h1));
    assert_eq!(ctrl.queued_closes().len(), 1);

    // Enqueue a second launch during Degraded state: held until reconnect + DesktopReady.
    ctrl.on_agent_disconnected();
    assert!(ctrl.queued_closes().is_empty());
    assert!(!ctrl.enqueue_close_request(h1));
    ctrl.enqueue_app_launch(r2, "calc.exe", vec![], "");
    assert!(ctrl.drain_ready_launches().is_empty());

    ctrl.on_agent_reconnected(s1, a2, &[(r1, p1)], &[]);
    assert!(ctrl.drain_ready_launches().is_empty());
    assert!(ctrl.on_desktop_ready(s1, a2, true));
    let after_reconnect = ctrl.drain_ready_launches();
    assert_eq!(after_reconnect.len(), 1);
    assert_eq!(after_reconnect[0].run_id, r2);
    assert!(ctrl.drain_ready_closes().is_empty());

    // Fresh close on A2 drains once.
    assert!(ctrl.enqueue_close_request(h1));
    assert_eq!(ctrl.drain_ready_closes(), vec![h1]);
    assert!(ctrl.drain_ready_closes().is_empty());
}

#[test]
fn windows_placement_respects_profile_shared_rejects_deleted_or_wine_and_skips_linux_wine_in_any_shared() {
    let mut linux_wine = ContainerProfile::new_default(
        String::from("wine_box"),
        String::from("Wine Box"),
        String::from("linux-wine.img"),
    );
    linux_wine.shared = true;
    let mut win_shared = ContainerProfile::new_default(
        String::from("win_main"),
        String::from("Win11 Main"),
        String::from("vol0:/cranos/win11.img"),
    );
    win_shared.shared = true;
    let mut win_isolated = ContainerProfile::new_default(
        String::from("win_bank"),
        String::from("Win11 Bank"),
        String::from("vol0:/cranos/win11_bank.img"),
    );
    win_isolated.shared = false;
    win_isolated.persistence = LaunchPersistence::Temporary;

    assert!(!is_windows_vm_profile(&linux_wine));
    assert!(is_windows_vm_profile(&win_shared));
    assert!(is_windows_vm_profile(&win_isolated));

    let profiles = vec![linux_wine.clone(), win_shared.clone(), win_isolated.clone()];
    let mk_app = |target: ContainerTarget| AppRecord {
        id: String::from("win_notepad"),
        label: String::from("Notepad"),
        source: AppSource::Windows,
        command: String::from("notepad.exe"),
        backend: AppBackend::Windows11Vm,
        container_target: target,
        steam_app_id: None,
        library_root: None,
    };

    // 1. Assigned(win_bank) with p.shared == false MUST stay shared == false and refuse ReuseActive!
    let p_bank = resolve_windows_placement(&mk_app(ContainerTarget::Assigned(String::from("win_bank"))), &profiles)
        .expect("dedicated assigned win profile");
    assert!(!p_bank.shared);
    assert!(p_bank.temporary);
    assert_eq!(p_bank.overlay_id, "ephemeral:win_bank");
    let bank_backing = ActiveWindowsBacking::ManagedImage {
        profile_id: p_bank.profile_id,
        image_path: p_bank.image_path,
        overlay_id: p_bank.overlay_id,
        base_rev_tag: String::from("len=1:hdr=1"),
        shared: p_bank.shared,
        agent_enabled: true,
    };
    assert!(check_running_windows_reuse(Some(&bank_backing), &bank_backing).is_err());

    // 2. Assigned(deleted) MUST be rejected cleanly (never silently falling back to default image!).
    assert!(
        resolve_windows_placement(
            &mk_app(ContainerTarget::Assigned(String::from("deleted_profile"))),
            &profiles
        )
        .is_err()
    );

    // 3. Assigned(wine_box) MUST be rejected because linux-wine.img is not a Windows VM image!
    assert!(
        resolve_windows_placement(
            &mk_app(ContainerTarget::Assigned(String::from("wine_box"))),
            &profiles
        )
        .is_err()
    );

    // 4. AnyShared with linux-wine listed BEFORE vol0:/cranos/win11.img MUST pick win_main, NOT linux-wine!
    let p_any = resolve_windows_placement(&mk_app(ContainerTarget::AnyShared), &profiles)
        .expect("any shared picks managed win11 profile");
    assert_eq!(p_any.profile_id, "win_main");
    assert_eq!(p_any.image_path, "vol0:/cranos/win11.img");
    assert!(p_any.shared);

    // 5. AnyShared when NO Windows profile exists keeps explicit default path available.
    let p_default = resolve_windows_placement(&mk_app(ContainerTarget::AnyShared), &[linux_wine])
        .expect("unassigned default fallback");
    assert_eq!(p_default.profile_id, "win11_shared");
    assert_eq!(p_default.image_path, DEFAULT_WIN11_IMAGE_PATH);
    assert!(p_default.shared);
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

#[test]
fn hpet_names_the_time_of_its_next_interrupt() {
    const IRQ: u64 = 1 << 2;
    let fires = |hpet: &mut VirtualHpet, from: u64| {
        let due = hpet.next_irq_ns().expect("a timer runs");
        assert!(due > from, "{due} is not after {from}");
        assert_eq!(hpet.poll_irqs(due - 1), [None; 3]);
        assert_ne!(hpet.poll_irqs(due), [None; 3]);
        due
    };
    let mut hpet = VirtualHpet::new(5_000);
    hpet.write64(0x100, IRQ, 5_000);
    hpet.write64(0x108, 1_000, 5_000);
    assert_eq!(hpet.next_irq_ns(), None, "the counter stands still");
    hpet.write64(0x010, 1, 7_000);
    assert_eq!(fires(&mut hpet, 7_000), 107_000);
    assert_eq!(hpet.next_irq_ns(), None, "the timer fires once");

    // The periodic timer comes again and again. A second one is earlier only one time.
    hpet.write64(0x100, IRQ | (1 << 3) | (1 << 6), 110_000);
    hpet.write64(0x108, 3_030, 110_000);
    hpet.write64(0x108, 1_000, 110_000);
    hpet.write64(0x120, IRQ | (1 << 8), 110_000);
    hpet.write64(0x128, 3_500, 110_000);
    let mut last = 110_000;
    for due in [310_000, 357_000, 410_000, 510_000] {
        last = fires(&mut hpet, last);
        assert_eq!(last, due);
    }
    // The guest writes the counter.
    hpet.write64(0x0F0, 4_900, 520_000);
    assert_eq!(fires(&mut hpet, 520_000), 520_000 + (6_030 - 4_900) * 100);

    // A timer without an interrupt wakes nobody.
    hpet.write64(0x100, 1 << 3, 600_000);
    assert_eq!(hpet.next_irq_ns(), None);
}

#[test]
fn on_vm_stopped_clears_transient_state_and_recovery_desktop_roundtrip_restores_agent_input() {
    let mut ctrl = WindowsEnvController::new(EnvId(99));
    let sg = SessionGen(1);
    let ag = AgentGen(1);
    let run = RunId(1);
    ctrl.on_agent_connected(sg, ag);
    assert!(ctrl.on_desktop_ready(sg, ag, true));
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(ag));

    let proof = WindowContinuityProof {
        hwnd: 0x2001,
        pid: 1234,
        process_create_time_100ns: 55_555,
        win_token_prop: 0xAA01,
    };
    let wid = ctrl.map_window(run, sg, proof);
    assert_eq!(ctrl.windows().len(), 1);
    assert_eq!(
        ctrl.route_key(30, true, Some(wid)),
        InputRouteResult::DeliveredToAgent(ag, wid)
    );

    // Explicit RecoveryDesktop open takes input ownership, releases any held agent Shift/keys
    // back to the agent before desktop input starts, records held desktop keys, and returning
    // to MultiWindowAgent yields exact desktop key releases before resuming agent delivery.
    assert_eq!(
        ctrl.route_key(42, true, Some(wid)),
        InputRouteResult::DeliveredToAgent(ag, wid)
    );
    let agent_releases = ctrl.open_recovery_desktop();
    assert_eq!(agent_releases, vec![(wid, 30), (wid, 42)]);
    assert_eq!(ctrl.input_owner(), InputOwner::RecoveryDesktop);
    assert_eq!(
        ctrl.route_key(42, true, None),
        InputRouteResult::DeliveredToRecoveryDesktop
    );
    let releases = ctrl
        .focus_reconciled_agent()
        .expect("return from RecoveryDesktop to Ready agent");
    assert_eq!(releases, vec![42]);
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(ag));
    assert_eq!(
        ctrl.route_key(30, true, Some(wid)),
        InputRouteResult::DeliveredToAgent(ag, wid)
    );

    // Case A: Start Ready -> open RecoveryDesktop -> session locks -> user explicitly requests
    // close BEFORE unlock (`leave_recovery_desktop`): desktop keys release, owner drops to None,
    // and the subsequent unlocked `on_desktop_ready(..., true)` restores MultiWindowAgent input!
    assert_eq!(ctrl.open_recovery_desktop(), vec![(wid, 30)]);
    assert_eq!(
        ctrl.route_key(29, true, None),
        InputRouteResult::DeliveredToRecoveryDesktop
    );
    ctrl.on_session_locked();
    assert_eq!(ctrl.phase(), EnvPhase::Locked { session_gen: sg });
    assert_eq!(ctrl.input_owner(), InputOwner::RecoveryDesktop);
    assert_eq!(ctrl.focus_reconciled_agent(), None);
    assert_eq!(ctrl.leave_recovery_desktop(), vec![29]);
    assert_eq!(ctrl.input_owner(), InputOwner::None);
    assert!(ctrl.on_desktop_ready(sg, ag, true));
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(ag));
    assert_eq!(
        ctrl.route_key(31, true, Some(wid)),
        InputRouteResult::DeliveredToAgent(ag, wid)
    );

    // Case B: Start Ready -> open RecoveryDesktop -> session locks -> user KEEPS RecoveryDesktop
    // open -> unlock (`on_desktop_ready(..., true)`) MUST keep InputOwner::RecoveryDesktop!
    assert_eq!(ctrl.open_recovery_desktop(), vec![(wid, 31)]);
    ctrl.on_session_locked();
    assert_eq!(ctrl.phase(), EnvPhase::Locked { session_gen: sg });
    assert!(ctrl.on_desktop_ready(sg, ag, true));
    assert_eq!(
        ctrl.phase(),
        EnvPhase::Ready {
            session_gen: sg,
            agent_gen: ag,
        }
    );
    assert_eq!(ctrl.input_owner(), InputOwner::RecoveryDesktop);
    assert_eq!(ctrl.leave_recovery_desktop(), Vec::<u32>::new());
    assert_eq!(ctrl.input_owner(), InputOwner::MultiWindowAgent(ag));

    // Queue a pending launch and close, then simulate VM exit (`cow_overlay_full`, stop, timeout):
    // `on_vm_stopped` clears every transient window, launch, close, and input owner cleanly.
    let _ = ctrl.enqueue_app_launch(RunId(2), "charmap.exe", Vec::new(), "");
    assert!(ctrl.enqueue_close_request(wid));
    ctrl.on_vm_stopped();
    assert_eq!(ctrl.phase(), EnvPhase::Stopped);
    assert_eq!(ctrl.input_owner(), InputOwner::None);
    assert!(ctrl.windows().is_empty());
    assert!(ctrl.queued_launches().is_empty());
    assert!(ctrl.queued_closes().is_empty());
    assert_eq!(
        ctrl.route_key(30, true, Some(wid)),
        InputRouteResult::DroppedDisabledOrUnowned
    );
}

#[test]
fn temp_disk_warning_is_keyed_to_overlay_lifetime_overflow_safe_and_separates_fatal_reasons() {
    // 1. Overflow-safe 80% threshold with nonzero cap and payload-only remaining upper bound.
    assert!(!TempDiskUsage { used_pages: 0, cap_pages: 0 }.is_low_space());
    assert!(!TempDiskUsage { used_pages: 100, cap_pages: 0 }.is_low_space());
    assert!(!TempDiskUsage { used_pages: 79, cap_pages: 100 }.is_low_space());
    assert!(TempDiskUsage { used_pages: 80, cap_pages: 100 }.is_low_space());
    assert!(TempDiskUsage { used_pages: usize::MAX, cap_pages: usize::MAX }.is_low_space());
    assert!(!TempDiskUsage { used_pages: 0, cap_pages: usize::MAX }.is_low_space());

    // Remaining space upper bound uses remaining payload slots * 4096 ONLY (no 64 B index charge).
    let near_full = TempDiskUsage {
        used_pages: 1_032_432,
        cap_pages: 1_032_444,
    };
    assert_eq!(near_full.remaining_payload_bytes_upper_bound(), 12 * 4096);
    assert_eq!(TempDiskUsage::format_bytes_human(12 * 4096), "48 KiB");

    // 2. Shared container warns once at 80%, lists deduplicated sanitized host app labels,
    //    preserves dismissal across warm resets (same overlay_id), and keeps Apps usage live.
    let mut tracker = TempDiskWarningTracker::new();
    let shared_id = TempDiskOverlayId(10);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: shared_id,
            container_name: String::from("Shared\nWindows"),
            shared: true,
        },
        1000,
    );
    assert!(tracker.active_warning().is_none());
    let (c0, u0) = tracker.active_usage().expect("active usage before 80%");
    assert_eq!(c0.container_name, "SharedWindows");
    assert_eq!(u0.used_pages, 0);

    // Below 80%: no warning banner, and lazy label collection is skipped on the hot path.
    let mut label_calls = 0usize;
    let below_80 = TempDiskUsage { used_pages: 799, cap_pages: 1000 };
    assert!(!tracker.needs_affected_apps(shared_id, below_80));
    tracker.update_usage_with(shared_id, below_80, || {
        label_calls += 1;
        ["Notepad", "Character Map", "Notepad"]
    });
    assert_eq!(label_calls, 0, "below 80% must skip label collection");
    assert!(tracker.active_warning().is_none());

    // Crosses 80%: single warning naming the container + shared apps (no paths/guest titles).
    let at_80 = TempDiskUsage { used_pages: 800, cap_pages: 1000 };
    assert!(tracker.needs_affected_apps(shared_id, at_80));
    assert!(tracker.update_usage_with(shared_id, at_80, || {
        label_calls += 1;
        ["Notepad", "Character Map", "Notepad", " "]
    }));
    assert_eq!(label_calls, 1, "low-space undismissed banner must collect labels");
    let warn = tracker.active_warning().expect("warning at 80%");
    assert_eq!(warn.overlay_id, shared_id);
    assert_eq!(warn.title(), "Temporary disk almost full");
    assert_eq!(
        warn.summary_line(),
        "SharedWindows: up to 800 KiB left. Save open work elsewhere."
    );
    assert_eq!(warn.scope_line(), "Shared by: Notepad, Character Map");

    // Dismissing hides the banner while Apps usage remains live, and repeated usage updates
    // on the same overlay_id (including after a warm reset!) MUST keep dismissal intact and
    // skip label collection on the hot path.
    assert!(tracker.dismiss(shared_id));
    assert!(!tracker.dismiss(shared_id));
    assert!(tracker.active_warning().is_none());
    assert!(tracker.active_usage().is_some());
    let at_95 = TempDiskUsage { used_pages: 950, cap_pages: 1000 };
    assert!(!tracker.needs_affected_apps(shared_id, at_95));
    tracker.update_usage_with(shared_id, at_95, || {
        label_calls += 1;
        ["Notepad", "Character Map"]
    });
    assert_eq!(label_calls, 1, "post-dismissal updates must skip label collection");
    assert!(
        tracker.active_warning().is_none(),
        "dismissal must persist across warm reset and further writes on the same overlay"
    );
    let (_, u95) = tracker.active_usage().expect("page counters still stay current after dismiss");
    assert_eq!(u95.used_pages, 950);

    // 3. Fatal BudgetExceeded replaces any active warning banner and emits exactly ONE notice.
    let shared_id_2 = TempDiskOverlayId(11);
    tracker.end_overlay(shared_id);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: shared_id_2,
            container_name: String::from("Shared Windows"),
            shared: true,
        },
        1000,
    );
    tracker.update_usage(
        shared_id_2,
        TempDiskUsage { used_pages: 850, cap_pages: 1000 },
        ["Notepad"],
    );
    assert!(
        tracker.active_warning().is_some(),
        "fresh overlay on the same profile must warn again"
    );
    assert!(tracker.record_fatal_stop(shared_id_2, CowRejectReason::BudgetExceeded));
    assert!(!tracker.record_fatal_stop(shared_id_2, CowRejectReason::BudgetExceeded));
    // Stale fatal stop for a previous overlay must be ignored and MUST NOT replace the current notice.
    assert!(!tracker.record_fatal_stop(shared_id, CowRejectReason::HostMemoryLow));
    assert!(tracker.active_warning().is_none());
    assert!(tracker.active_usage().is_none());
    assert_eq!(
        tracker.take_fatal_notice().as_deref(),
        Some("Shared Windows stopped: temporary disk full")
    );
    assert_eq!(tracker.take_fatal_notice(), None);
    assert!(tracker.had_fatal_since(shared_id_2));
    assert!(!tracker.had_fatal_since(TempDiskOverlayId(shared_id_2.0 + 1)));

    // 4. HostMemoryLow and AllocFailed MUST NOT claim a full disk, and a dedicated container
    //    tracks its own overlay independently and never suppresses a later disk warning.
    assert_eq!(
        format_temp_disk_fatal_notice("Dedicated Editor", CowRejectReason::HostMemoryLow),
        "Dedicated Editor stopped: low system memory"
    );
    assert_eq!(
        format_temp_disk_fatal_notice("Dedicated Editor", CowRejectReason::AllocFailed),
        "Dedicated Editor stopped: out of system memory"
    );
    let ded_id = TempDiskOverlayId(12);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: ded_id,
            container_name: String::from("Dedicated Editor"),
            shared: false,
        },
        100,
    );
    tracker.update_usage(
        ded_id,
        TempDiskUsage { used_pages: 20, cap_pages: 100 },
        ["Editor"],
    );
    assert!(tracker.record_fatal_stop(ded_id, CowRejectReason::HostMemoryLow));
    assert_eq!(
        tracker.take_fatal_notice().as_deref(),
        Some("Dedicated Editor stopped: low system memory")
    );

    // Later fresh overlay on the same dedicated container still warns normally at 80%.
    let ded_id_2 = TempDiskOverlayId(13);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: ded_id_2,
            container_name: String::from("Dedicated Editor"),
            shared: false,
        },
        100,
    );
    tracker.update_usage(
        ded_id_2,
        TempDiskUsage { used_pages: 80, cap_pages: 100 },
        ["Editor"],
    );
    let w_ded = tracker.active_warning().expect("dedicated overlay warns independently");
    assert!(!w_ded.shared);
    assert_eq!(w_ded.scope_line(), "App: Editor");
    // A stale fatal stop for an older overlay must neither dismiss the live overlay nor emit a notice.
    assert!(!tracker.record_fatal_stop(ded_id, CowRejectReason::BudgetExceeded));
    assert!(tracker.active_warning().is_some());
    assert!(tracker.take_fatal_notice().is_none());

    // Host label sanitization bounds long labels and strips control chars.
    assert_eq!(sanitize_host_label("  ", 12, "Windows"), "Windows");
    assert_eq!(sanitize_host_label("Alpha\tBeta\nGamma", 10, "Windows"), "AlphaBetaG…");
}
