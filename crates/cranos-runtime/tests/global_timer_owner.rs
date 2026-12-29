use cranos_runtime::global_timer_owner::GlobalTimerOwner;

#[test]
fn single_owner_avoids_redundant_ap_timers_for_same_hpet_deadline() {
    let mut g = GlobalTimerOwner::new();
    // vCPU 0 claims the 500 us HPET deadline; APs 1..=3 see it is already covered.
    assert_eq!(g.claim_for_vmrun(0, Some(500)), Some(500));
    for ap in 1..4 {
        assert_eq!(g.claim_for_vmrun(ap, Some(500)), None);
        assert_eq!(g.claim_for_vmrun(ap, Some(800)), None);
    }
    assert_eq!(g.current(), Some((0, 500)));

    // Non-owner entering the lock must not clear vCPU 0's coverage.
    g.on_enter_lock(2);
    assert_eq!(g.current(), Some((0, 500)));

    // Owner entering the lock releases coverage so the next deadline can be armed cleanly.
    g.on_enter_lock(0);
    assert_eq!(g.current(), None);
    assert_eq!(g.claim_for_vmrun(0, Some(1000)), Some(1000));
}

#[test]
fn earlier_deadline_written_by_ap_steals_ownership_immediately() {
    let mut g = GlobalTimerOwner::new();
    assert_eq!(g.claim_for_vmrun(0, Some(1000)), Some(1000));
    // AP 2 writes an earlier HPET comparator at 650 ns and immediately claims coverage.
    assert_eq!(g.claim_for_vmrun(2, Some(650)), Some(650));
    assert_eq!(g.current(), Some((2, 650)));
    // AP 3 does not duplicate 650 ns.
    assert_eq!(g.claim_for_vmrun(3, Some(650)), None);
    // When vCPU 0 wakes later, it leaves AP 2's earlier timer intact.
    g.on_enter_lock(0);
    assert_eq!(g.current(), Some((2, 650)));
}

#[test]
fn halted_owner_preserves_coverage_and_preempt_hands_off_to_running_sibling() {
    let mut g = GlobalTimerOwner::new();
    g.note_halted(0, 900);
    assert_eq!(g.current(), Some((0, 900)));
    // Running AP 1 does not arm 900 ns while halted vCPU 0 already has its alarm at 900 ns.
    assert_eq!(g.claim_for_vmrun(1, Some(900)), None);
    // Earlier deadline still claimed by running AP 1.
    assert_eq!(g.claim_for_vmrun(1, Some(400)), Some(400));

    // AP 1 re-enters the lock and is preempted while AP 2 and AP 3 are running (vCPU 0 halted).
    g.on_enter_lock(1);
    let halted_mask = 0b0001; // vCPU 0 halted; 1, 2, 3 running
    assert_eq!(g.handoff_on_preempt(1, Some(400), halted_mask, 4), Some(2));
    // If no other sibling is running, handoff returns None cleanly.
    let only_one_running = 0b1101; // 0, 2, 3 halted; only 1 running
    assert_eq!(
        g.handoff_on_preempt(1, Some(400), only_one_running, 4),
        None
    );
    // If another vCPU already covers the deadline, handoff is unnecessary.
    g.note_halted(0, 350);
    assert_eq!(g.handoff_on_preempt(1, Some(400), halted_mask, 4), None);
}

#[test]
fn primary_running_vcpu_elects_single_lowest_active_core() {
    // vCPU 0 running => always vCPU 0.
    for vcpu in 0..4 {
        assert_eq!(GlobalTimerOwner::primary_running_vcpu(vcpu, 0, 4), 0);
    }
    // vCPU 0 halted, 1..=3 running => only vCPU 1 polls peripherals.
    let v0_halted = 0b0001;
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(1, v0_halted, 4), 1);
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(2, v0_halted, 4), 1);
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(3, v0_halted, 4), 1);
    // If vCPU 0 itself is waking while its halted bit is still set, vCPU 0 is primary.
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(0, v0_halted, 4), 0);
    // vCPUs 0 and 1 halted, 2 and 3 running => only vCPU 2.
    let v01_halted = 0b0011;
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(2, v01_halted, 4), 2);
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(3, v01_halted, 4), 2);
    // Single-vCPU guest always returns 0.
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(0, 0, 1), 0);
    assert_eq!(GlobalTimerOwner::primary_running_vcpu(0, 1, 1), 0);
}
