use cranos_runtime::ap_service::{ApBlkState, ApServiceLifecycle, ApServicePhase};

#[test]
fn teardown_waits_for_inflight_op_npt_revocation_renderer_drain_and_ap_ack() {
    let mut lc = ApServiceLifecycle::new();
    lc.start().unwrap();
    assert_eq!(lc.phase(), ApServicePhase::Running);

    // Service op + NPT revocation + renderer drain still active: AP must stay running.
    lc.set_bridge_activity(1, 1, true);
    assert!(!lc.request_stop());
    assert!(!lc.should_ap_exit());
    assert!(lc.reclaim().is_err());

    // Service op finishes and NPT unmap completes, but renderer drain is still waiting.
    lc.set_bridge_activity(0, 0, true);
    assert!(!lc.request_stop());
    assert!(!lc.should_ap_exit());

    // Renderer drain confirms: BSP signals stop, but memory reclaim is still forbidden until AP acks.
    lc.set_bridge_activity(0, 0, false);
    assert!(lc.request_stop());
    assert_eq!(lc.phase(), ApServicePhase::Stopping);
    assert!(lc.should_ap_exit());
    assert!(lc.reclaim().is_err());

    // AP exits VMRUN and explicitly acknowledges shutdown -> memory reclaim succeeds.
    lc.acknowledge_ap_shutdown().unwrap();
    assert_eq!(lc.phase(), ApServicePhase::Acked);
    lc.reclaim().unwrap();
    assert_eq!(lc.phase(), ApServicePhase::Reclaimed);
}

#[test]
fn forced_stop_aborts_pending_ap_block_read_so_ap_cannot_deadlock() {
    let mut lc = ApServiceLifecycle::new();
    lc.start().unwrap();
    lc.submit_blk_read().unwrap();
    assert_eq!(lc.blk_state(), ApBlkState::Pending);

    // Cancellation arrives while AP is waiting for BSP to service a virtio-blk read.
    lc.force_stop();
    assert!(lc.should_ap_exit());
    assert_eq!(lc.take_blk_result(), Some(false));
    assert!(lc.reclaim().is_err());

    lc.acknowledge_ap_shutdown().unwrap();
    lc.reclaim().unwrap();
}

#[test]
fn normal_blk_proxy_round_trip_and_restart_cycle() {
    let mut lc = ApServiceLifecycle::new();
    lc.start().unwrap();
    lc.submit_blk_read().unwrap();
    lc.complete_blk_read(true).unwrap();
    assert_eq!(lc.take_blk_result(), Some(true));
    assert_eq!(lc.blk_state(), ApBlkState::Idle);

    assert!(lc.request_stop());
    lc.acknowledge_ap_shutdown().unwrap();
    lc.reclaim().unwrap();

    // A second on-demand GPU session can cleanly start after reclaim.
    lc.start().unwrap();
    assert_eq!(lc.phase(), ApServicePhase::Running);
}
