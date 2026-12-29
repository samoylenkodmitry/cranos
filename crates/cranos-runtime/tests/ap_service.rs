use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::ap_service::{
    ApBlkMailbox, DedicatedApGate, MAX_SPARSE_SLOTS, UNASSIGNED_WORKER_RANK, look_at_devices,
    pack_slot_assignment, plan_sparse_parallel_workers, resolve_slot_assignment,
    unpack_slot_assignment,
};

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
    assert!(!look_at_devices(&hint, false, || panic!(
        "nobody can take an interrupt now"
    )));
    assert!(hint.load(Ordering::Relaxed));
    assert!(look_at_devices(&hint, true, || false));
}

#[test]
fn sparse_parallel_planner_uses_all_free_cores_around_arbitrary_reserved_holes() {
    // 16-core host with low slots {1, 2} reserved (the exact case that previously collapsed to 1 core).
    let mask_low = (1u64 << 1) | (1u64 << 2);
    let plan = plan_sparse_parallel_workers(16, 16, mask_low);
    assert_eq!(plan.worker_count, 14);
    assert_eq!(plan.ap_slot_mask.count_ones(), 13);
    assert_eq!(plan.slot_ranks[0], 0);
    assert_eq!(plan.slot_ranks[1], UNASSIGNED_WORKER_RANK);
    assert_eq!(plan.slot_ranks[2], UNASSIGNED_WORKER_RANK);
    for (idx, slot) in (3..16).enumerate() {
        assert_eq!(plan.slot_ranks[slot], (idx + 1) as u8);
        assert_ne!(plan.ap_slot_mask & (1u64 << slot), 0);
    }

    // Arbitrary non-contiguous holes {1, 4, 7, 15} on 16-core host -> dense ranks 0..12.
    let mask_sparse = (1u64 << 1) | (1u64 << 4) | (1u64 << 7) | (1u64 << 15);
    let p_sparse = plan_sparse_parallel_workers(16, 16, mask_sparse);
    assert_eq!(p_sparse.worker_count, 12);
    assert_eq!(p_sparse.ap_slot_mask.count_ones(), 11);
    let mut seen_ranks = [false; 12];
    seen_ranks[0] = true;
    for slot in 1..16 {
        let reserved = (mask_sparse & (1u64 << slot)) != 0;
        if reserved {
            assert_eq!(p_sparse.slot_ranks[slot], UNASSIGNED_WORKER_RANK);
            assert_eq!(p_sparse.ap_slot_mask & (1u64 << slot), 0);
        } else {
            let r = p_sparse.slot_ranks[slot] as usize;
            assert!(r >= 1 && r < p_sparse.worker_count);
            assert!(!seen_ranks[r], "duplicate worker rank {r}");
            seen_ranks[r] = true;
            assert_ne!(p_sparse.ap_slot_mask & (1u64 << slot), 0);
        }
    }
    assert!(seen_ranks.iter().all(|&s| s));

    // max_workers cap leaves higher free cores unassigned/asleep.
    let p_cap = plan_sparse_parallel_workers(16, 6, 1u64 << 1);
    assert_eq!(p_cap.worker_count, 6);
    assert_eq!(p_cap.ap_slot_mask, 0b0000_0000_0111_1100);
    assert_eq!(p_cap.slot_ranks[2], 1);
    assert_eq!(p_cap.slot_ranks[6], 5);
    assert_eq!(p_cap.slot_ranks[7], UNASSIGNED_WORKER_RANK);

    // All APs reserved -> BSP-only fallback (worker_count = 1, ap_slot_mask = 0).
    let p_full = plan_sparse_parallel_workers(16, 16, u64::MAX);
    assert_eq!(p_full.worker_count, 1);
    assert_eq!(p_full.ap_slot_mask, 0);
    assert_eq!(p_full.slot_ranks[0], 0);
    assert_eq!(p_full.slot_ranks[3], UNASSIGNED_WORKER_RANK);

    // Degenerate / clamped counts.
    assert_eq!(plan_sparse_parallel_workers(0, 8, 0).worker_count, 1);
    assert_eq!(plan_sparse_parallel_workers(1, 8, 0).worker_count, 1);
    assert_eq!(plan_sparse_parallel_workers(16, 0, 0).worker_count, 1);
    assert_eq!(
        plan_sparse_parallel_workers(128, 128, 0).worker_count,
        MAX_SPARSE_SLOTS
    );
}

#[test]
fn dynamic_slot_reservation_transitions_and_delayed_ap_epoch_skew_never_double_execute() {
    const PHYS: usize = 8;
    let gates: [DedicatedApGate; PHYS] = [const { DedicatedApGate::new() }; PHYS];
    let assignments: [AtomicU64; PHYS] = [const { AtomicU64::new(0) }; PHYS];
    let mut epoch = 0u64;

    let run_dispatch = |epoch: &mut u64, max_workers: usize| -> (u64, usize, Vec<usize>) {
        let mut reserved_mask = 0u64;
        for (s, g) in gates.iter().enumerate().skip(1) {
            if g.is_reserved() {
                reserved_mask |= 1u64 << s;
            }
        }
        let plan = plan_sparse_parallel_workers(PHYS, max_workers, reserved_mask);
        *epoch += 1;
        let cur_epoch = *epoch;
        let mut m = plan.ap_slot_mask;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            assignments[s].store(
                pack_slot_assignment(cur_epoch, plan.slot_ranks[s]),
                Ordering::Release,
            );
        }
        let mut ranks = vec![0usize];
        for s in 1..PHYS {
            if gates[s].is_reserved() {
                assert_eq!(
                    resolve_slot_assignment(
                        cur_epoch,
                        assignments[s].load(Ordering::Acquire),
                        plan.worker_count
                    ),
                    None,
                    "reserved slot {s} must never receive a rank"
                );
                continue;
            }
            if let Some(r) = resolve_slot_assignment(
                cur_epoch,
                assignments[s].load(Ordering::Acquire),
                plan.worker_count,
            ) {
                ranks.push(r);
            }
        }
        ranks.sort_unstable();
        let expected: Vec<usize> = (0..plan.worker_count).collect();
        assert_eq!(
            ranks, expected,
            "every dense rank must execute exactly once"
        );
        (cur_epoch, plan.worker_count, ranks)
    };

    // Dispatch 1: all 8 cores free -> 8 workers.
    let (_, w1, _) = run_dispatch(&mut epoch, 8);
    assert_eq!(w1, 8);

    // Slot 2 enters reserved set -> Dispatch 2 uses slots {0, 1, 3, 4, 5, 6, 7} (7 workers).
    assert!(gates[2].try_claim());
    let (_, w2, _) = run_dispatch(&mut epoch, 8);
    assert_eq!(w2, 7);

    // Slot 1 ALSO enters reserved set -> Dispatch 3 uses slots {0, 3, 4, 5, 6, 7} (6 workers).
    assert!(gates[1].try_claim());
    let (_, w3, _) = run_dispatch(&mut epoch, 8);
    assert_eq!(w3, 6);

    // Slot 2 completes dedicated work and hands back -> Dispatch 4 reclaims slot 2 (7 workers).
    assert!(gates[2].mark_ap_done());
    assert!(gates[2].begin_release());
    assert!(gates[2].acknowledge_handback());
    let (_, w4, _) = run_dispatch(&mut epoch, 8);
    assert_eq!(w4, 7);

    // Non-work epoch bump (e.g. `start_dedicated_aps` / `suspend_aps`): epoch increments with
    // active_workers = 0 and no new slot assignments -> zero pooled APs execute.
    epoch += 1;
    for slot in &assignments[1..PHYS] {
        assert_eq!(
            resolve_slot_assignment(epoch, slot.load(Ordering::Acquire), 0),
            None
        );
    }

    // Delayed idle AP epoch-skew race (Codex Turn 5893):
    // 1. Dispatch N caps max_workers=4 (excluding free slot 7).
    // 2. Slot 7 observes `seen_epoch = epoch_n`, then pauses before reading `assignments[7]`.
    // 3. BSP completes dispatch N and immediately publishes dispatch N+1 with max_workers=8,
    //    assigning slot 7 rank `r_next` at `epoch_n + 1`.
    // 4. Slot 7 resumes its delayed check for `seen_epoch = epoch_n` and reads `assignments[7]`
    //    (which now holds `(epoch_n + 1, r_next)`).
    let (epoch_n, w_n, _) = run_dispatch(&mut epoch, 4);
    assert_eq!(w_n, 4);
    assert_eq!(
        resolve_slot_assignment(epoch_n, assignments[7].load(Ordering::Acquire), w_n),
        None
    );

    let (epoch_next, w_next, _) = run_dispatch(&mut epoch, 8);
    assert_eq!(epoch_next, epoch_n + 1);
    assert_eq!(w_next, 7); // slot 1 still reserved; slot 7 IS included in epoch_next!
    let packed_after = assignments[7].load(Ordering::Acquire);
    assert_eq!(unpack_slot_assignment(packed_after).0, epoch_next);

    // Delayed check using stale `seen_epoch = epoch_n` MUST NOT execute epoch_next early!
    assert_eq!(
        resolve_slot_assignment(epoch_n, packed_after, w_next),
        None,
        "delayed AP seeing epoch N must ignore slot assignment tagged with epoch N+1"
    );

    // Next loop iteration observes `seen_epoch = epoch_next` and executes epoch_next ONCE.
    let rank_next = resolve_slot_assignment(epoch_next, packed_after, w_next);
    assert!(rank_next.is_some());
    assert!(rank_next.unwrap() < w_next);
}

#[test]
fn l3_domain_derivation_matches_zen2_zen3_and_fallback_topologies() {
    use cranos_runtime::ap_service::l3_domain_from_sharing_threads;

    // 4-core SMT CCX (8 logical threads per L3, e.g. Ryzen 9 3950X): APICs 0..31 -> 4 domains.
    assert_eq!(l3_domain_from_sharing_threads(0, 8), 0);
    assert_eq!(l3_domain_from_sharing_threads(6, 8), 0);
    assert_eq!(l3_domain_from_sharing_threads(8, 8), 1);
    assert_eq!(l3_domain_from_sharing_threads(14, 8), 1);
    assert_eq!(l3_domain_from_sharing_threads(16, 8), 2);
    assert_eq!(l3_domain_from_sharing_threads(22, 8), 2);
    assert_eq!(l3_domain_from_sharing_threads(24, 8), 3);
    assert_eq!(l3_domain_from_sharing_threads(30, 8), 3);

    // Non-power-of-two 3-core SMT CCX (6 logical threads -> rounds up to 8-thread stride).
    assert_eq!(l3_domain_from_sharing_threads(6, 6), 0);
    assert_eq!(l3_domain_from_sharing_threads(8, 6), 1);

    // 8-core SMT CCD (16 logical threads per L3): APICs 0..15 -> 0, 16..31 -> 1.
    assert_eq!(l3_domain_from_sharing_threads(14, 16), 0);
    assert_eq!(l3_domain_from_sharing_threads(16, 16), 1);

    // Fallback when CPUID reports 0 or 1 sharing threads.
    assert_eq!(l3_domain_from_sharing_threads(24, 0), 0);
    assert_eq!(l3_domain_from_sharing_threads(24, 1), 0);
}

#[test]
fn select_clustered_ap_slots_avoids_cross_ccx_split_after_gpu_service() {
    use cranos_runtime::ap_service::select_clustered_ap_slots;

    // 16 physical cores across 4 CCXs: CCX 3 holds slots 12..=15, CCX 2 holds 8..=11,
    // CCX 1 holds 4..=7, CCX 0 holds 0..=3 (BSP on 0).
    // After gpu-service claims 3 dedicated APs (15, 14, 13), only slot 12 remains in CCX 3.
    let available: [(usize, u32); 12] = [
        (12, 3),
        (11, 2),
        (10, 2),
        (9, 2),
        (8, 2),
        (7, 1),
        (6, 1),
        (5, 1),
        (4, 1),
        (3, 0),
        (2, 0),
        (1, 0),
    ];

    // 2-vCPU guest must co-locate in CCX 2 ([11, 10]) rather than straddling CCX 3/2 ([12, 11]).
    let mut win_out = [0usize; 4];
    assert_eq!(select_clustered_ap_slots(&available, 2, &mut win_out), 2);
    assert_eq!(&win_out[..2], &[11, 10]);

    // 8-vCPU Linux guest packs cleanly into 2 full CCXs (CCX 2 + CCX 1), not 3 fragmented CCXs.
    let mut linux_out = [0usize; 8];
    assert_eq!(select_clustered_ap_slots(&available, 8, &mut linux_out), 8);
    assert_eq!(&linux_out, &[11, 10, 9, 8, 7, 6, 5, 4]);

    // Single-AP request keeps top-down behavior (takes isolated slot 12 first).
    let mut single_out = [0usize; 1];
    assert_eq!(select_clustered_ap_slots(&available, 1, &mut single_out), 1);
    assert_eq!(single_out[0], 12);

    // Fragmented spillover across multiple partially-filled CCXs still returns all requested slots
    // starting from the largest CCX first.
    let fragmented = [(12, 3), (9, 2), (8, 2), (6, 1), (5, 1), (4, 1)];
    let mut spill_out = [0usize; 5];
    assert_eq!(select_clustered_ap_slots(&fragmented, 5, &mut spill_out), 5);
    assert_eq!(&spill_out, &[6, 5, 4, 9, 8]);
}
