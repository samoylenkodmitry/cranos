//! Integration tests for three-state unsaved-work tracking and separate logout holds (#415 point 68).

use cranos_runtime::work_state::{
    ContainerWork, DocumentWork, EvictionPlan, LogoutHold, ParticipantInit, SaveOutcome, WorkState,
    plan_ram_eviction,
};

#[test]
fn empty_group_missing_report_and_default_start_unknown() {
    assert_eq!(WorkState::default(), WorkState::Unknown);
    assert_eq!(WorkState::combine([]), WorkState::Unknown);

    let container = ContainerWork::new();
    assert_eq!(container.state(), WorkState::Unknown);
    assert!(!container.state().may_skip_unsaved_warning());

    let doc = DocumentWork::new_unknown(1);
    assert_eq!(doc.state(), WorkState::Unknown);
    assert!(!doc.state().may_skip_unsaved_warning());
}

#[test]
fn stale_save_for_revision_3_after_edit_at_revision_4_stays_unsaved() {
    let mut doc = DocumentWork::new_clean(10);
    assert_eq!(doc.state(), WorkState::Saved);

    assert_eq!(doc.edit(), 2);
    assert_eq!(doc.edit(), 3);
    assert_eq!(doc.state(), WorkState::Unsaved);

    let rev3_save = doc.begin_save();
    assert_eq!(rev3_save.revision, 3);
    assert_eq!(doc.state(), WorkState::Unsaved);

    // User edits again before the async save for revision 3 finishes.
    assert_eq!(doc.edit(), 4);
    assert!(doc.finish_save(rev3_save, SaveOutcome::Durable));
    assert_eq!(doc.durable_revision(), Some(3));
    assert_eq!(doc.revision(), 4);
    assert_eq!(doc.state(), WorkState::Unsaved);

    // Only a durable confirmation for revision 4 marks the document Saved.
    let rev4_save = doc.begin_save();
    assert_eq!(doc.state(), WorkState::Unsaved);
    assert!(doc.finish_save(rev4_save, SaveOutcome::Durable));
    assert_eq!(doc.state(), WorkState::Saved);
}

#[test]
fn pending_cancelled_failed_and_volatile_ram_saves_never_prove_saved() {
    let mut doc = DocumentWork::new_clean(20);
    doc.edit();

    // Pending save stays Unsaved.
    let t1 = doc.begin_save();
    assert_eq!(doc.state(), WorkState::Unsaved);

    // Cancelled save stays Unsaved.
    assert!(doc.finish_save(t1, SaveOutcome::Cancelled));
    assert_eq!(doc.state(), WorkState::Unsaved);

    // Failed disk flush stays Unsaved.
    let t2 = doc.begin_save();
    assert!(doc.finish_save(t2, SaveOutcome::Failed));
    assert_eq!(doc.state(), WorkState::Unsaved);

    // RAM-only volatile save tracks volatile_revision but never proves Saved.
    let t3 = doc.begin_save();
    assert!(doc.finish_save(t3, SaveOutcome::Volatile));
    assert_eq!(doc.volatile_revision(), Some(2));
    assert_eq!(doc.durable_revision(), Some(1));
    assert_eq!(doc.state(), WorkState::Unsaved);

    // Even a pending save on an already-clean document cannot prove Saved while in flight.
    let mut clean = DocumentWork::new_clean(21);
    let pending = clean.begin_save();
    assert_eq!(clean.state(), WorkState::Unsaved);
    assert!(clean.finish_save(pending, SaveOutcome::Durable));
    assert_eq!(clean.state(), WorkState::Saved);
}

#[test]
fn reused_app_id_launch_rejects_old_save_completion() {
    let mut container = ContainerWork::new();
    container.register_launch("code-studio", 100, ParticipantInit::ExplicitClean);
    container.edit(100).unwrap();
    let old_token = container.begin_save(100).unwrap();
    assert_eq!(container.state(), WorkState::Unsaved);

    // First launch exits cleanly; second launch reuses app_id "code-studio" with a fresh instance ID.
    assert!(container.exit_participant(100, true));
    assert_eq!(container.state(), WorkState::Unknown);
    container.register_launch("code-studio", 101, ParticipantInit::ExplicitUnsaved);
    assert_eq!(container.state(), WorkState::Unsaved);

    // Delayed durable reply from launch 100 must be ignored and never mark launch 101 Saved.
    assert!(!container.finish_save(old_token, SaveOutcome::Durable));
    assert_eq!(container.state(), WorkState::Unsaved);

    // Direct DocumentWork check for mismatched instance ID.
    let mut fresh = DocumentWork::new_unsaved(101);
    assert!(!fresh.finish_save(old_token, SaveOutcome::Durable));
    assert_eq!(fresh.state(), WorkState::Unsaved);
}

#[test]
fn shared_container_with_two_apps_and_crash_preservation() {
    let mut container = ContainerWork::new();
    // App A speaks the contract and is Saved; App B is an opaque Linux app (Unknown).
    container.register_launch("editor", 1, ParticipantInit::ExplicitClean);
    container.register_launch("browser", 2, ParticipantInit::Opaque);
    assert_eq!(container.state(), WorkState::Unknown);

    // Once App B exits cleanly, full coverage of remaining participant (App A) yields Saved.
    assert!(container.exit_participant(2, true));
    assert_eq!(container.state(), WorkState::Saved);

    // Add App C (explicit, clean): both Saved -> container Saved.
    container.register_launch("notes", 3, ParticipantInit::ExplicitClean);
    assert_eq!(container.state(), WorkState::Saved);

    // App C edits -> container becomes Unsaved and attributes "notes".
    container.edit(3).unwrap();
    assert_eq!(container.state(), WorkState::Unsaved);
    assert_eq!(container.unsaved_app_ids(), vec!["notes"]);

    // App C crashes without saving -> container preserves Unsaved warning even though App A is Saved.
    assert!(container.exit_participant(3, false));
    assert_eq!(container.state(), WorkState::Unsaved);

    // Separate check: crashing while Unknown does not upgrade to Saved.
    let mut doc = DocumentWork::new_unknown(4);
    doc.mark_crashed();
    assert_eq!(doc.state(), WorkState::Unknown);

    // Crashing after an unsaved edit preserves Unsaved.
    let mut dirty = DocumentWork::new_clean(5);
    dirty.edit();
    dirty.mark_crashed();
    assert_eq!(dirty.state(), WorkState::Unsaved);
}

#[test]
fn snapshot_capture_freezes_revision_and_saved_never_authorizes_discard() {
    let mut container = ContainerWork::new();
    container.register_launch("editor", 1, ParticipantInit::ExplicitClean);
    let snap_clean = container.capture();
    assert_eq!(snap_clean.state, WorkState::Saved);
    assert!(snap_clean.state.may_skip_unsaved_warning());
    assert!(!snap_clean.state.authorizes_discard());
    assert!(!WorkState::Unknown.authorizes_discard());
    assert!(!WorkState::Unsaved.authorizes_discard());

    // Editing after capture bumps group_revision and does not mutate the captured snapshot state.
    container.edit(1).unwrap();
    let snap_dirty = container.capture();
    assert!(snap_dirty.group_revision > snap_clean.group_revision);
    assert_eq!(snap_clean.state, WorkState::Saved);
    assert_eq!(snap_dirty.state, WorkState::Unsaved);

    // Saving durably after snap_dirty does not retroactively change snap_dirty.
    let tok = container.begin_save(1).unwrap();
    assert!(container.finish_save(tok, SaveOutcome::Durable));
    assert_eq!(container.state(), WorkState::Saved);
    assert_eq!(snap_dirty.state, WorkState::Unsaved);
}

#[test]
fn logout_hold_is_separate_from_document_work_state() {
    let mut container = ContainerWork::new();
    container.register_launch("burner", 1, ParticipantInit::Opaque);
    let mut holds = LogoutHold::new();

    assert!(!holds.is_held());
    assert_eq!(container.state(), WorkState::Unknown);

    // Acquiring a logout hold justifies a wait without changing document WorkState.
    let c1 = holds.acquire(42, Some(String::from("Burning disc")));
    assert!(holds.is_held());
    assert_eq!(holds.transient_reasons(), vec!["Burning disc"]);
    assert_eq!(container.state(), WorkState::Unknown);

    // Releasing the hold ends the wait without ever proving WorkState::Saved.
    assert!(holds.release(c1));
    assert!(!holds.is_held());
    assert_eq!(container.state(), WorkState::Unknown);

    // Sender disconnect cleans up all remaining holds owned by that sender.
    let _c2 = holds.acquire(99, None);
    let _c3 = holds.acquire(99, Some(String::from("Downloading")));
    assert_eq!(holds.release_sender(99), 2);
    assert!(!holds.is_held());
}

#[test]
fn ram_budget_evicts_only_saved_caches_and_preserves_unsaved_captures() {
    // Small budget (100 bytes): two unsaved captures (60 B each) cannot both fit.
    // The existing unsaved capture must be preserved and the new one rejected.
    let entries_unsaved = [(WorkState::Unsaved, 60)];
    assert_eq!(plan_ram_eviction(&entries_unsaved, 60, 100), EvictionPlan::PreserveUnsaved);

    // If an earlier capture is Saved (60 B) alongside an Unsaved capture (40 B), admitting a new
    // 55 B capture drops ONLY the Saved cache (index 0) and preserves the Unsaved capture (index 1).
    let mixed = [(WorkState::Saved, 60), (WorkState::Unsaved, 40)];
    assert_eq!(plan_ram_eviction(&mixed, 55, 100), EvictionPlan::DropSavedCaches(vec![0]));

    // If even dropping the Saved cache still leaves too little room (40 + 65 > 100), preserve the
    // Unsaved capture rather than evicting it.
    assert_eq!(plan_ram_eviction(&mixed, 65, 100), EvictionPlan::PreserveUnsaved);

    // An Unknown entry is also never evicted.
    let unknown = [(WorkState::Unknown, 60)];
    assert_eq!(plan_ram_eviction(&unknown, 60, 100), EvictionPlan::PreserveUnsaved);
}

#[test]
fn second_open_does_not_erase_earlier_ram_only_document_from_summary() {
    // Model Code Studio holding both a RAM-only saved file and a newly opened clean file.
    let mut group = ContainerWork::new();
    group.register_launch("/ram/first.cs", 1, ParticipantInit::ExplicitClean);
    group.edit(1).unwrap();
    let tok = group.begin_save(1).unwrap();
    assert!(group.finish_save(tok, SaveOutcome::Volatile));
    assert_eq!(group.state(), WorkState::Unsaved);

    // Opening a second clean document must NOT erase the earlier volatile /ram document.
    group.register_launch("template.cs", 2, ParticipantInit::ExplicitClean);
    assert_eq!(group.state(), WorkState::Unsaved);
    assert_eq!(group.unsaved_app_ids(), vec!["/ram/first.cs"]);
}
