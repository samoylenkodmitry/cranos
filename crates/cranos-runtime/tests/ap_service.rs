use cranos_runtime::ap_service::{ApBlkMailbox, DedicatedApGate, look_at_devices};
use core::sync::atomic::{AtomicBool, Ordering};

#[test]
fn blk_mailbox_preserves_sticky_abort_across_concurrent_done_consumption() {
    let mbox = ApBlkMailbox::new();

    // Normal read round-trip works and returns to IDLE.
    assert!(mbox.submit());
    assert!(mbox.has_pending());
    assert_eq!(mbox.poll_result(), None);
    assert!(mbox.complete(true));
    assert_eq!(mbox.poll_result(), Some(true));
    assert!(!mbox.is_aborted());

    // Exact Codex Turn 860 race #1:
    // 1. AP submits read #1, BSP completes it (DONE_OK).
    // 2. Before AP consumes DONE_OK, BSP cancellation stores ABORTED.
    // 3. AP polls result -> sees ABORTED (never overwrites ABORTED back to IDLE!).
    // 4. A second read in the same virtio-blk descriptor chain fails immediately
    //    without entering PENDING, preventing teardown deadlock.
    assert!(mbox.submit());
    assert!(mbox.complete(true));
    mbox.abort();
    assert!(mbox.is_aborted());
    assert_eq!(mbox.poll_result(), Some(false));
    assert!(mbox.is_aborted());
    assert!(!mbox.submit());
    assert!(!mbox.has_pending());

    // Explicit reset before the next AP launch makes the mailbox usable again.
    mbox.reset();
    assert!(!mbox.is_aborted());
    assert!(mbox.submit());
    assert!(mbox.complete(false));
    assert_eq!(mbox.poll_result(), Some(false));
    // Non-aborted DONE_ERR still returns to IDLE cleanly.
    assert!(!mbox.is_aborted());
    assert!(mbox.submit());
}

#[test]
fn blk_mailbox_abort_while_pending_unblocks_ap_and_blocks_late_completion() {
    let mbox = ApBlkMailbox::new();
    assert!(mbox.submit());
    mbox.abort();
    // Late BSP completion cannot overwrite ABORTED.
    assert!(!mbox.complete(true));
    assert_eq!(mbox.poll_result(), Some(false));
    assert!(mbox.is_aborted());
}

#[test]
fn dedicated_ap_gate_enforces_epoch_handback_before_parallel_run_or_reuse() {
    let gate = DedicatedApGate::new();
    assert!(!gate.is_reserved());

    // Claim slot for dedicated AP session 1.
    assert!(gate.try_claim());
    assert!(gate.is_reserved());
    assert!(gate.is_active());
    assert!(!gate.is_done());

    // Cannot double-claim or begin release before AP exits and acks.
    assert!(!gate.try_claim());
    assert!(!gate.begin_release());

    // AP finishes VMRUN, stops its timer, and marks DONE.
    assert!(gate.mark_ap_done());
    assert!(gate.is_done());
    assert!(gate.is_reserved()); // Still excluded from parallel_run!

    // Exact Codex Turn 860 race #2:
    // BSP begins release (DONE -> RELEASING). Slot MUST remain reserved
    // (excluded from parallel_run AND unavailable for immediate re-claim)
    // until AP sees RELEASING, snapshots DISPATCH.epoch, and acks handback.
    assert!(gate.begin_release());
    assert!(gate.is_releasing());
    assert!(gate.is_reserved());
    assert!(!gate.try_claim());

    // AP snapshots DISPATCH.epoch and acknowledges handback (RELEASING -> POOLED).
    assert!(gate.acknowledge_handback());
    assert!(!gate.is_reserved());
    assert!(!gate.is_releasing());

    // Now immediate reuse for session 2 succeeds cleanly.
    assert!(gate.try_claim());
    assert!(gate.is_active());
    assert!(gate.mark_ap_done());
    assert!(gate.begin_release());
    assert!(gate.acknowledge_handback());
    assert!(!gate.is_reserved());
}

#[test]
fn dedicated_ap_gate_cancel_unstarted_only_reverts_running_claim() {
    let gate = DedicatedApGate::new();
    // Cancelling while POOLED is a no-op returning false.
    assert!(!gate.cancel_unstarted());

    // Claiming and cancelling before AP launch returns the slot cleanly to POOLED.
    assert!(gate.try_claim());
    assert!(gate.is_reserved());
    assert!(gate.cancel_unstarted());
    assert!(!gate.is_reserved());
    assert!(gate.try_claim());

    // Once AP has marked DONE, cancel_unstarted must refuse to bypass RELEASING handback.
    assert!(gate.mark_ap_done());
    assert!(!gate.cancel_unstarted());
    assert!(gate.is_reserved());
    assert!(gate.begin_release());
    assert!(!gate.cancel_unstarted());
    assert!(gate.acknowledge_handback());
    assert!(!gate.is_reserved());
}

#[test]
fn a_look_at_the_devices_takes_the_hint_back() {
    let hint = AtomicBool::new(true);
    // Another reason, such as a timer that runs, must not leave the hint. It would keep the CPU awake.
    assert!(look_at_devices(&hint, true, || true));
    assert!(!hint.load(Ordering::Relaxed));
    assert!(!look_at_devices(&hint, true, || false));
    hint.store(true, Ordering::Relaxed);
    assert!(look_at_devices(&hint, true, || false));
    assert!(!hint.load(Ordering::Relaxed));
}

#[test]
fn a_hint_waits_while_the_cpu_gets_another_interrupt() {
    let hint = AtomicBool::new(true);
    assert!(!look_at_devices(&hint, false, || panic!("nobody can take an interrupt now")));
    assert!(hint.load(Ordering::Relaxed));
    assert!(look_at_devices(&hint, true, || false));
}
