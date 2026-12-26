use super::*;

const ID: Binding = Binding {
    instance: 7,
    surface: 2,
};

#[test]
fn only_installed_clients_renew_after_presentation_and_idle() {
    for (window, idle, frame) in [
        (None, true, true),
        (Some(Window::Job(ID)), true, true),
        (Some(Window::Application(ID, None, None)), false, true),
        (Some(Window::Application(ID, None, None)), true, false),
    ] {
        let mut b = Budget::new(window, 10, 2);
        b.exited();
        b.suspend(8, idle, frame);
        assert!(b.can_enter(1));
        assert!(!b.can_enter(2));
        b.exited();
        assert!(!b.can_enter(0));
    }
}

#[test]
fn repeated_yields_keep_a_client_alive_without_banking_credit() {
    let mut b = Budget::new(Some(Window::Application(ID, None, None)), 10, 2);
    for _ in 0..50 {
        assert!(b.can_enter(9));
        b.exited();
        b.suspend(9, true, true);
    }
    assert!(!b.can_enter(10));
    b.exited();
    b.exited();
    b.suspend(1, true, true);
    assert!(!b.can_enter(0));
}

#[test]
fn an_exhausted_budget_names_the_application_and_its_limit() {
    const HZ: u64 = 3_500_000_000;
    let app = Some(Window::Application(ID, None, None));
    let mut b = Budget::new(app, 120_000_000_000, 6_000_000);
    assert_eq!(b.exhausted(0), None);
    b.suspend(119_000_000_000, false, false);
    let stop = b.exhausted(1_000_000_000).unwrap();
    assert_eq!(
        stop.reason(Some("Chrome"), HZ),
        "Linux container 'Chrome' used its startup budget of 34 s without a frame"
    );
    assert_eq!(stop.reason(None, HZ), "builder used its budget of 34 s");
    b.suspend(0, false, true);
    assert_eq!(
        b.exhausted(1_000_000_000)
            .unwrap()
            .reason(Some("Chrome"), HZ),
        "Linux container 'Chrome' used its budget of 34 s without an idle poll"
    );

    let label = "W".repeat(crate::linux_app::MAX_LABEL_CHARS);
    for limit in [Limit::Cycles(120_000_000_000), Limit::Exits(20_000_000)] {
        for had_output in [false, true] {
            let text = Exhausted { limit, had_output }.reason(Some(&label), HZ);
            assert!(text.len() <= 115, "{} {text}", text.len());
        }
    }
}

#[test]
fn turn_picker_routes_rpc_ping_pong_to_waiting_guest_without_extra_hops() {
    let mut p = TurnPicker::new();
    // Guest 1 submits an urgent GPU/NVENC RPC while Guest 0 is also runnable.
    assert_eq!(
        p.pick(
            true,
            true,
            true,
            &[SlotState::Runnable, SlotState::Runnable]
        ),
        Some(Turn::GpuService),
    );
    // Service finishes and delivers a reply to Guest 1; Guest 1 runs immediately ahead of Guest 0.
    assert_eq!(
        p.pick(
            true,
            true,
            false,
            &[SlotState::Runnable, SlotState::GpuReplyReady]
        ),
        Some(Turn::Guest(1)),
    );
    // Guest 1 submits its next urgent RPC; service immediately gets the next turn.
    assert_eq!(
        p.pick(
            true,
            true,
            true,
            &[SlotState::Runnable, SlotState::Runnable]
        ),
        Some(Turn::GpuService),
    );
}

#[test]
fn turn_picker_bounds_reply_preemption_so_non_gpu_guests_never_starve() {
    let mut p = TurnPicker::new();
    let mut plain_turns = 0;
    let mut reply_turns = 0;
    for _ in 0..8 {
        // Simulate continuous reply readiness on slot 1 alongside a runnable plain guest on slot 0.
        match p.pick(
            true,
            true,
            false,
            &[SlotState::Runnable, SlotState::GpuReplyReady],
        ) {
            Some(Turn::Guest(1)) => reply_turns += 1,
            Some(Turn::Guest(0)) => plain_turns += 1,
            Some(Turn::GpuService) => {}
            other => panic!("unexpected turn: {other:?}"),
        }
    }
    assert!(reply_turns >= 3);
    assert!(plain_turns >= 1, "plain runnable guest starved");

    // Even with two constantly reply-ready GPU guests, a third plain guest must still run.
    let mut p3 = TurnPicker::new();
    let mut third_turns = 0;
    for _ in 0..8 {
        if p3.pick(
            true,
            true,
            false,
            &[
                SlotState::GpuReplyReady,
                SlotState::GpuReplyReady,
                SlotState::Runnable,
            ],
        ) == Some(Turn::Guest(2))
        {
            third_turns += 1;
        }
    }
    assert!(
        third_turns >= 1,
        "third plain guest starved behind two GPU guests"
    );
}

#[test]
fn turn_picker_alternates_fairly_between_multiple_guests_with_ready_replies() {
    let mut p = TurnPicker::new();
    assert_eq!(
        p.pick(
            true,
            true,
            false,
            &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]
        ),
        Some(Turn::Guest(0)),
    );
    assert_eq!(
        p.pick(
            true,
            true,
            false,
            &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]
        ),
        Some(Turn::Guest(1)),
    );
    assert_eq!(
        p.pick(
            true,
            true,
            false,
            &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]
        ),
        Some(Turn::Guest(0)),
    );
}

#[test]
fn turn_picker_tracks_fallback_service_turn_so_waking_guest_runs_next() {
    let mut p = TurnPicker::new();
    // All app guests sleeping -> fallback runs gpu-service and sets last_gpu_service.
    assert_eq!(
        p.pick(true, true, false, &[SlotState::Idle, SlotState::Idle]),
        Some(Turn::GpuService),
    );
    // Guest 0 wakes up with a ready reply; even if service_has_urgent_tx is true (e.g. fence poll),
    // Guest 0 runs immediately instead of running gpu-service twice in a row.
    assert_eq!(
        p.pick(
            true,
            true,
            true,
            &[SlotState::GpuReplyReady, SlotState::Idle]
        ),
        Some(Turn::Guest(0)),
    );
}
