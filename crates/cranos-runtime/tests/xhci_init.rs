use cranos_runtime::xhci_init::{
    BIOS_HANDOFF_TIMEOUT_NS, CONTROLLER_SETTLE_NS, ControllerFailReason, ControllerStart,
    HALT_TIMEOUT_NS, PORT_RESET_TIMEOUT_NS, PORT_SETTLE_NS, PORTSC_CCS, PORTSC_CHANGE_BITS,
    PORTSC_CSC, PORTSC_PED, PORTSC_PR, PORTSC_PRC, PORTSC_PRESERVE_MASK, ParallelXhciInit,
    PortBatchOutcome, PortBatchStart, RESET_TIMEOUT_NS, RUN_TIMEOUT_NS, StepOutcome, XhciInitOps,
    portsc_clear_changes_value, portsc_reset_value,
};

#[derive(Default)]
struct MockPort {
    sc: u32,
    reset_duration_ns: Option<u64>,
    reset_started_at: Option<u64>,
    disconnect_after_reset_ns: Option<u64>,
    reset_writes: usize,
    clear_writes: usize,
}

struct MockController {
    start_mode: ControllerStart,
    bios_done_at: Option<u64>,
    halt_done_at: Option<u64>,
    reset_done_at: Option<u64>,
    run_done_at: Option<u64>,
    bios_finished: bool,
    configured: bool,
    running_logged: bool,
    ready_at: Option<u64>,
    failed: Option<ControllerFailReason>,
    drained_events: usize,
    ports: Vec<MockPort>,
}

impl MockController {
    fn fast(ports: Vec<MockPort>) -> Self {
        Self {
            start_mode: ControllerStart::ReadyToHalt,
            bios_done_at: Some(0),
            halt_done_at: Some(0),
            reset_done_at: Some(0),
            run_done_at: Some(0),
            bios_finished: false,
            configured: false,
            running_logged: false,
            ready_at: None,
            failed: None,
            drained_events: 0,
            ports,
        }
    }
}

struct MockBus {
    now_ns: u64,
    ctrls: Vec<MockController>,
    addressed: Vec<(u64, usize, u8)>,
    addressed_this_tick: usize,
    max_addressed_per_tick: usize,
    pending_input_events: Vec<(usize, u8, u64)>,
    dispatched_input_events: Vec<(u64, usize, u8)>,
}

impl MockBus {
    fn new(ctrls: Vec<MockController>) -> Self {
        Self {
            now_ns: 0,
            ctrls,
            addressed: Vec::new(),
            addressed_this_tick: 0,
            max_addressed_per_tick: 0,
            pending_input_events: Vec::new(),
            dispatched_input_events: Vec::new(),
        }
    }

    fn step_init(&mut self, init: &mut ParallelXhciInit, now_ns: u64) -> StepOutcome {
        self.now_ns = now_ns;
        self.addressed_this_tick = 0;
        let out = init.step(now_ns, self);
        self.max_addressed_per_tick = self.max_addressed_per_tick.max(self.addressed_this_tick);
        out
    }
}

impl XhciInitOps for MockBus {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        self.ctrls[idx].start_mode
    }

    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        self.ctrls[idx]
            .bios_done_at
            .is_some_and(|t| self.now_ns >= t)
    }

    fn finish_bios_handoff(&mut self, idx: usize) {
        self.ctrls[idx].bios_finished = true;
    }

    fn start_halt(&mut self, _idx: usize) {}

    fn is_halted(&mut self, idx: usize) -> bool {
        self.ctrls[idx]
            .halt_done_at
            .is_some_and(|t| self.now_ns >= t)
    }

    fn start_reset(&mut self, _idx: usize) {}

    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.ctrls[idx]
            .reset_done_at
            .is_some_and(|t| self.now_ns >= t)
    }

    fn configure_and_start(&mut self, idx: usize) {
        self.ctrls[idx].configured = true;
    }

    fn is_running(&mut self, idx: usize) -> bool {
        self.ctrls[idx]
            .run_done_at
            .is_some_and(|t| self.now_ns >= t)
    }

    fn on_controller_running(&mut self, idx: usize) -> u8 {
        self.ctrls[idx].running_logged = true;
        self.ctrls[idx].ports.len() as u8
    }

    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        self.ctrls[idx].failed = Some(reason);
    }

    fn drain_events(&mut self, idx: usize) {
        self.ctrls[idx].drained_events += 1;
        let now = self.now_ns;
        let mut remaining = Vec::new();
        for (c_idx, port, ready_at) in self.pending_input_events.drain(..) {
            if c_idx == idx && now >= ready_at {
                self.dispatched_input_events.push((now, c_idx, port));
            } else {
                remaining.push((c_idx, port, ready_at));
            }
        }
        self.pending_input_events = remaining;
    }

    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        let p = &mut self.ctrls[idx].ports[(port - 1) as usize];
        if let Some(started) = p.reset_started_at {
            if let Some(disc_after) = p.disconnect_after_reset_ns
                && self.now_ns >= started + disc_after
            {
                p.sc &= !(PORTSC_CCS | PORTSC_PED | PORTSC_PR);
                p.reset_started_at = None;
            } else if let Some(dur) = p.reset_duration_ns
                && self.now_ns >= started + dur
            {
                p.sc = (p.sc & !PORTSC_PR) | PORTSC_PED | PORTSC_PRC;
                p.reset_started_at = None;
            }
        }
        p.sc
    }

    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        let p = &mut self.ctrls[idx].ports[(port - 1) as usize];
        if (val & PORTSC_PR) != 0 {
            p.reset_writes += 1;
            p.sc = (p.sc & !PORTSC_PED) | PORTSC_PR;
            p.reset_started_at = Some(self.now_ns);
        } else {
            p.clear_writes += 1;
            p.sc &= !(val & PORTSC_CHANGE_BITS);
        }
    }

    fn address_port(&mut self, idx: usize, port: u8) {
        self.addressed_this_tick += 1;
        self.addressed.push((self.now_ns, idx, port));
    }

    fn on_controller_ready(&mut self, idx: usize, now_ns: u64) {
        self.ctrls[idx].ready_at = Some(now_ns);
    }
}

#[test]
fn three_controllers_and_multiple_ports_reset_in_parallel_with_bounded_addressing() {
    let ms = 1_000_000u64;
    let usb2_port = || MockPort {
        sc: PORTSC_CCS | (1 << 9), // connected, PP=1, PED=0
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let usb3_port = MockPort {
        sc: PORTSC_CCS | PORTSC_PED | (4 << 10) | (1 << 9) | (1 << 17), // already enabled + CSC
        ..MockPort::default()
    };
    let hung_port = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: None, // never finishes PR
        ..MockPort::default()
    };
    let empty_port = MockPort::default();

    // ctrl 0: 3 USB2 ports + 1 USB3 port; ctrl 1: empty; ctrl 2: 1 USB2 port + 1 hung port.
    let mut bus = MockBus::new(vec![
        MockController::fast(vec![
            usb2_port(),
            empty_port,
            usb2_port(),
            usb3_port,
            usb2_port(),
        ]),
        MockController::fast(vec![MockPort::default(), MockPort::default()]),
        MockController::fast(vec![usb2_port(), hung_port]),
    ]);
    let mut init = ParallelXhciInit::new(3);

    // Tick 0 (t=0): all 3 controllers start and enter Settling(CONTROLLER_SETTLE_NS) in one tick.
    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    for c in &bus.ctrls {
        assert!(c.configured && c.running_logged);
    }

    let c_settle = CONTROLLER_SETTLE_NS;
    let p_settle = PORT_SETTLE_NS;

    // 1ms before controller settle completes: non-blocking step returns Waiting.
    assert_eq!(
        bus.step_init(&mut init, c_settle - ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(c_settle),
        }
    );
    assert!(!init.is_controller_ready(1));

    // At c_settle: ctrl 1 (empty) becomes Ready immediately; ctrl 0 & ctrl 2 start ALL connected
    // port resets in parallel and clear change bits on ctrl 0's already-enabled USB3 port 4.
    assert_eq!(bus.step_init(&mut init, c_settle), StepOutcome::Progressed);
    assert!(init.is_controller_ready(1));
    assert_eq!(bus.ctrls[1].ready_at, Some(c_settle));
    assert_eq!(bus.ctrls[0].ports[0].reset_writes, 1);
    assert_eq!(bus.ctrls[0].ports[2].reset_writes, 1);
    assert_eq!(bus.ctrls[0].ports[4].reset_writes, 1);
    assert_eq!(bus.ctrls[0].ports[3].clear_writes, 1);
    assert_eq!(bus.ctrls[2].ports[0].reset_writes, 1);
    assert_eq!(bus.ctrls[2].ports[1].reset_writes, 1);

    // At c_settle + p_settle: USB3 port 4 (already enabled + port settle) addresses!
    let t_usb3 = c_settle + p_settle;
    assert_eq!(bus.step_init(&mut init, t_usb3), StepOutcome::Progressed);
    assert_eq!(bus.addressed, vec![(t_usb3, 0, 4)]);

    // At c_settle + 50ms: all 4 healthy USB2 ports finish 50ms PR simultaneously and enter settle.
    let t_pr_done = c_settle + 50 * ms;
    assert_eq!(bus.step_init(&mut init, t_pr_done), StepOutcome::Progressed);
    assert_eq!(bus.addressed.len(), 1);

    // At c_settle + 50ms + p_settle: all 4 USB2 ports are Ready simultaneously, but bounded
    // addressing handles AT MOST ONE port per tick so the desktop stays responsive between devices!
    let t_usb2 = t_pr_done + p_settle;
    for expected in [(0, 1), (0, 3), (0, 5), (2, 1)] {
        assert_eq!(bus.step_init(&mut init, t_usb2), StepOutcome::Progressed);
        assert_eq!(
            bus.addressed.last(),
            Some(&(t_usb2, expected.0, expected.1))
        );
    }
    assert_eq!(bus.max_addressed_per_tick, 1);
    // ctrl 0 finished in a single settle+50ms+port_settle window for 3 USB2 + 1 USB3 ports,
    // while ctrl 2 still waits only on its hung port 2!
    assert!(init.is_controller_ready(0));
    assert_eq!(bus.ctrls[0].ready_at, Some(t_usb2));
    assert!(!init.is_controller_ready(2));

    // 1ms before hung port reset timeout expires.
    let t_hung = c_settle + PORT_RESET_TIMEOUT_NS;
    assert_eq!(
        bus.step_init(&mut init, t_hung - ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(t_hung),
        }
    );

    // At t_hung: hung port times out cleanly and entire init completes!
    assert_eq!(bus.step_init(&mut init, t_hung), StepOutcome::Done);
    assert!(init.is_done());
    assert!(init.is_controller_ready(2));
    assert_eq!(bus.ctrls[2].ready_at, Some(t_hung));
    assert_eq!(bus.addressed.len(), 5);
    assert!(bus.ctrls[0].drained_events > 0);
}

#[test]
fn bios_handoff_clears_legacy_smi_both_on_release_and_on_timeout() {
    let ms = 1_000_000u64;
    let mut c0 = MockController::fast(vec![]);
    c0.start_mode = ControllerStart::WaitBiosHandoff;
    c0.bios_done_at = Some(10 * ms);

    let mut c1 = MockController::fast(vec![]);
    c1.start_mode = ControllerStart::WaitBiosHandoff;
    c1.bios_done_at = None; // BIOS never clears bit 16 -> expires at 500ms and proceeds.

    let mut bus = MockBus::new(vec![c0, c1]);
    let mut init = ParallelXhciInit::new(2);

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert!(!bus.ctrls[0].bios_finished && !bus.ctrls[1].bios_finished);

    // c0 finishes BIOS handoff at 10ms, enters Running + Settling(40ms), ready at 40ms.
    assert_eq!(bus.step_init(&mut init, 10 * ms), StepOutcome::Progressed);
    assert!(bus.ctrls[0].bios_finished && bus.ctrls[0].configured);
    assert!(!bus.ctrls[1].bios_finished);

    assert_eq!(bus.step_init(&mut init, 40 * ms), StepOutcome::Progressed);
    assert!(init.is_controller_ready(0));
    assert!(!bus.ctrls[1].bios_finished);

    // c1 times out BIOS handoff at 500ms, still clears legacy SMI and proceeds through startup.
    assert_eq!(
        bus.step_init(&mut init, BIOS_HANDOFF_TIMEOUT_NS),
        StepOutcome::Progressed
    );
    assert!(bus.ctrls[1].bios_finished && bus.ctrls[1].configured);

    assert_eq!(
        bus.step_init(&mut init, BIOS_HANDOFF_TIMEOUT_NS + CONTROLLER_SETTLE_NS),
        StepOutcome::Done
    );
    assert!(init.is_controller_ready(1));
}

#[test]
fn controller_timeouts_fail_isolated_without_routing_dead_controllers() {
    let ms = 1_000_000u64;
    let mut skip = MockController::fast(vec![]);
    skip.start_mode = ControllerStart::Skip;

    let mut halt_fail = MockController::fast(vec![]);
    halt_fail.halt_done_at = None;

    let mut reset_fail = MockController::fast(vec![]);
    reset_fail.reset_done_at = None;

    let mut run_fail = MockController::fast(vec![]);
    run_fail.run_done_at = None;

    let healthy = MockController::fast(vec![]);

    let mut bus = MockBus::new(vec![skip, halt_fail, reset_fail, run_fail, healthy]);
    let mut init = ParallelXhciInit::new(5);

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert_eq!(
        bus.step_init(&mut init, CONTROLLER_SETTLE_NS),
        StepOutcome::Progressed
    );
    assert!(init.is_controller_ready(4));

    assert_eq!(
        bus.step_init(&mut init, HALT_TIMEOUT_NS),
        StepOutcome::Progressed
    );
    assert_eq!(bus.ctrls[1].failed, Some(ControllerFailReason::HaltTimeout));
    assert!(!bus.ctrls[1].configured);

    assert_eq!(
        bus.step_init(&mut init, RUN_TIMEOUT_NS),
        StepOutcome::Progressed
    );
    assert_eq!(bus.ctrls[3].failed, Some(ControllerFailReason::RunTimeout));
    assert!(bus.ctrls[3].configured);

    assert_eq!(
        bus.step_init(&mut init, RESET_TIMEOUT_NS - ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(RESET_TIMEOUT_NS),
        }
    );
    assert_eq!(
        bus.step_init(&mut init, RESET_TIMEOUT_NS),
        StepOutcome::Done
    );
    assert_eq!(
        bus.ctrls[2].failed,
        Some(ControllerFailReason::ResetTimeout)
    );
    assert!(!bus.ctrls[2].configured);
    assert!(init.is_controller_ready(4));
    assert!(!init.is_controller_ready(0));
}

#[test]
fn port_disconnect_during_reset_skips_settle_and_addressing() {
    let ms = 1_000_000u64;
    let flaking = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        disconnect_after_reset_ns: Some(15 * ms),
        ..MockPort::default()
    };
    let mut bus = MockBus::new(vec![MockController::fast(vec![flaking])]);
    let mut init = ParallelXhciInit::new(1);

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert_eq!(bus.step_init(&mut init, 30 * ms), StepOutcome::Progressed);
    assert_eq!(bus.ctrls[0].ports[0].reset_writes, 1);
    assert_eq!(bus.step_init(&mut init, 45 * ms), StepOutcome::Done);
    assert!(bus.addressed.is_empty());
    assert_eq!(bus.ctrls[0].ports[0].clear_writes, 0);
}

#[test]
fn keyboard_plugged_in_during_controller_settle_is_detected_and_addressed() {
    let ms = 1_000_000u64;
    // Port 1 starts empty at t=0; a USB2 keyboard is plugged in at t=15ms during the 30ms
    // controller settle window.
    let mut bus = MockBus::new(vec![MockController::fast(vec![
        MockPort::default(),
        MockPort::default(),
    ])]);
    let mut init = ParallelXhciInit::new(1);

    let c_settle = CONTROLLER_SETTLE_NS;
    let p_settle = PORT_SETTLE_NS;

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert_eq!(
        bus.step_init(&mut init, c_settle / 2),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(c_settle),
        }
    );

    // Keyboard connects on port 1 mid-settle (CCS=1, PP=1, PED=0).
    bus.ctrls[0].ports[0] = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };

    // At c_settle settle completes, scans PORTSC, and begins resetting port 1.
    assert_eq!(bus.step_init(&mut init, c_settle), StepOutcome::Progressed);
    assert!(!init.is_controller_ready(0));
    assert_eq!(bus.ctrls[0].ports[0].reset_writes, 1);

    // At c_settle + 50ms reset completes and enters port recovery settle; at +p_settle addressed.
    let t_pr_done = c_settle + 50 * ms;
    let t_done = t_pr_done + p_settle;
    assert_eq!(bus.step_init(&mut init, t_pr_done), StepOutcome::Progressed);
    assert_eq!(bus.step_init(&mut init, t_done), StepOutcome::Done);
    assert_eq!(bus.addressed, vec![(t_done, 0, 1)]);
    assert!(init.is_controller_ready(0));
}

#[test]
fn unplug_and_replug_csc_while_waiting_in_ready_skip_addressing_and_preserve_csc() {
    let ms = 1_000_000u64;
    let enabled_port = || MockPort {
        sc: PORTSC_CCS | PORTSC_PED | (4 << 10) | (1 << 9),
        ..MockPort::default()
    };
    // Three already-enabled ports all finish settling at t=50ms.
    let mut bus = MockBus::new(vec![MockController::fast(vec![
        enabled_port(),
        enabled_port(),
        enabled_port(),
    ])]);
    let mut init = ParallelXhciInit::new(1);

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert_eq!(bus.step_init(&mut init, 30 * ms), StepOutcome::Progressed);
    // Tick at 50ms: all 3 ports enter Ready; port 1 consumes the single addressing slot.
    assert_eq!(bus.step_init(&mut init, 50 * ms), StepOutcome::Progressed);
    assert_eq!(bus.addressed, vec![(50 * ms, 0, 1)]);

    // Before the next tick: port 2 is unplugged (CCS=0, PED=0), and port 3 is unplugged &
    // replugged (CCS=1, PED=1, CSC=1).
    bus.ctrls[0].ports[1].sc &= !(PORTSC_CCS | PORTSC_PED);
    bus.ctrls[0].ports[2].sc |= PORTSC_CSC;
    let clear_writes_before = bus.ctrls[0].ports[2].clear_writes;

    // Next tick: port 2 and port 3 must NOT be addressed, and port 3's CSC must remain set so
    // the runtime hotplug scanner sees the new connection.
    assert_eq!(bus.step_init(&mut init, 51 * ms), StepOutcome::Done);
    assert_eq!(bus.addressed, vec![(50 * ms, 0, 1)]);
    assert_ne!(bus.ctrls[0].ports[2].sc & PORTSC_CSC, 0);
    assert_eq!(bus.ctrls[0].ports[2].clear_writes, clear_writes_before);
}

#[test]
fn bound_port_input_completion_dispatches_while_sibling_port_stays_stuck() {
    let ms = 1_000_000u64;
    let healthy_kbd = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let stuck_port = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: None, // remains stuck until 300ms timeout
        ..MockPort::default()
    };
    let mut bus = MockBus::new(vec![MockController::fast(vec![healthy_kbd, stuck_port])]);
    let mut init = ParallelXhciInit::new(1);

    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Progressed);
    assert_eq!(bus.step_init(&mut init, 30 * ms), StepOutcome::Progressed);
    assert_eq!(bus.step_init(&mut init, 80 * ms), StepOutcome::Progressed);
    // At t=100ms port 1 (keyboard) is addressed while port 2 is still stuck resetting.
    assert_eq!(bus.step_init(&mut init, 100 * ms), StepOutcome::Progressed);
    assert_eq!(bus.addressed, vec![(100 * ms, 0, 1)]);
    assert!(!init.is_controller_ready(0));

    // A keystroke completion arrives on port 1 at t=120ms while port 2 is still stuck.
    bus.pending_input_events.push((0, 1, 120 * ms));
    assert_eq!(
        bus.step_init(&mut init, 120 * ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(30 * ms + PORT_RESET_TIMEOUT_NS),
        }
    );
    // drain_events dispatched port 1's completion immediately without waiting for port 2's 330ms timeout.
    assert_eq!(bus.dispatched_input_events, vec![(120 * ms, 0, 1)]);
    assert!(!init.is_controller_ready(0));

    // Port 2 finally times out at 330ms and controller becomes Ready.
    assert_eq!(bus.step_init(&mut init, 330 * ms), StepOutcome::Done);
    assert!(init.is_controller_ready(0));
}

#[test]
fn zero_controllers_and_portsc_masks() {
    let mut bus = MockBus::new(vec![]);
    let mut init = ParallelXhciInit::new(0);
    assert!(init.is_done());
    assert_eq!(bus.step_init(&mut init, 0), StepOutcome::Done);

    // Preserve PP (bit 9) and speed/owner bits; do NOT accidentally clear CSC (bit 17) on reset.
    let sc = PORTSC_CCS | (1 << 9) | (1 << 17) | (1 << 18);
    let rst = portsc_reset_value(sc);
    assert_eq!(rst & PORTSC_PRESERVE_MASK, sc & PORTSC_PRESERVE_MASK);
    assert_ne!(rst & PORTSC_PR, 0);
    assert_ne!(rst & PORTSC_PRC, 0);
    assert_eq!(rst & (1 << 17), 0);

    let clr = portsc_clear_changes_value(sc | PORTSC_PRC);
    assert_eq!(clr & PORTSC_PRESERVE_MASK, sc & PORTSC_PRESERVE_MASK);
    assert_eq!(clr & PORTSC_CHANGE_BITS, (1 << 17) | (1 << 18) | PORTSC_PRC);
    assert_eq!(clr & PORTSC_PR, 0);

    // Ensure PORT_SETTLE_NS constant matches USB 2.0 TRSTRCY 10 ms recovery time.
    assert_eq!(PORT_SETTLE_NS, 10_000_000);
}

#[test]
fn initial_ep0_mps_and_full_speed_update_follow_xhci_spec() {
    use cranos_runtime::xhci_init::{full_speed_ep0_mps_update, initial_ep0_mps};

    assert_eq!(initial_ep0_mps(1), 64); // Full-Speed (xHCI §4.3.3)
    assert_eq!(initial_ep0_mps(2), 8); // Low-Speed
    assert_eq!(initial_ep0_mps(3), 64); // High-Speed
    assert_eq!(initial_ep0_mps(4), 512); // SuperSpeed
    assert_eq!(initial_ep0_mps(5), 512); // SuperSpeedPlus

    // Full-Speed 64-byte EP0 matches initial_ep0_mps -> skips Evaluate Context.
    assert_eq!(
        full_speed_ep0_mps_update(1, &[18, 1, 0, 2, 0, 0, 0, 64]),
        None
    );
    // Full-Speed 8 / 16 / 32-byte EP0 devices still trigger Evaluate Context.
    for mps in [8u8, 16, 32] {
        assert_eq!(
            full_speed_ep0_mps_update(1, &[18, 1, 0, 2, 0, 0, 0, mps]),
            Some(u32::from(mps))
        );
    }
    // Non-Full-Speed, malformed descriptor, or invalid bMaxPacketSize0 ignored.
    assert_eq!(
        full_speed_ep0_mps_update(3, &[18, 1, 0, 2, 0, 0, 0, 8]),
        None
    );
    assert_eq!(full_speed_ep0_mps_update(1, &[18, 1, 0, 2]), None);
    assert_eq!(
        full_speed_ep0_mps_update(1, &[7, 1, 0, 2, 0, 0, 0, 8]),
        None
    );
    assert_eq!(
        full_speed_ep0_mps_update(1, &[18, 2, 0, 2, 0, 0, 0, 8]),
        None
    );
    assert_eq!(
        full_speed_ep0_mps_update(1, &[18, 1, 0, 2, 0, 0, 0, 12]),
        None
    );
}

#[test]
fn pre_frame_step_with_false_overlaps_resets_without_addressing_ports() {
    let ms = 1_000_000u64;
    let usb2_port = || MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let mut bus = MockBus::new(vec![
        MockController::fast(vec![usb2_port(), MockPort::default()]),
        MockController::fast(vec![MockPort::default()]),
    ]);
    let mut init = ParallelXhciInit::new(2);

    // Pre-frame ticks (`allow_address_port = false`): advance BIOS handoff, HCRST reset,
    // controller settle, and port reset/settle without invoking blocking `address_port`.
    bus.now_ns = 0;
    assert_eq!(init.step_with(0, &mut bus, false), StepOutcome::Progressed);
    assert!(bus.ctrls[0].configured && bus.ctrls[1].configured);
    assert!(bus.addressed.is_empty());

    let c_settle = CONTROLLER_SETTLE_NS;
    bus.now_ns = c_settle;
    assert_eq!(
        init.step_with(c_settle, &mut bus, false),
        StepOutcome::Progressed
    );
    assert!(init.is_controller_ready(1)); // empty controller finishes cleanly
    assert_eq!(bus.ctrls[0].ports[0].reset_writes, 1);
    assert!(bus.addressed.is_empty());

    let t_pr_done = c_settle + 50 * ms;
    bus.now_ns = t_pr_done;
    assert_eq!(
        init.step_with(t_pr_done, &mut bus, false),
        StepOutcome::Progressed
    );
    assert!(bus.addressed.is_empty());

    let t_settled = t_pr_done + PORT_SETTLE_NS;
    bus.now_ns = t_settled;
    assert_eq!(
        init.step_with(t_settled, &mut bus, false),
        StepOutcome::Progressed
    );
    assert!(bus.addressed.is_empty());
    // Further pre-frame ticks wait without addressing any port.
    assert_eq!(
        init.step_with(t_settled + ms, &mut bus, false),
        StepOutcome::Waiting {
            earliest_deadline_ns: None,
        }
    );
    assert!(bus.addressed.is_empty());
    assert!(!init.is_controller_ready(0));

    // Once post-frame addressing is allowed, the already-settled port addresses immediately.
    bus.now_ns = t_settled + 2 * ms;
    assert_eq!(
        init.step_with(bus.now_ns, &mut bus, true),
        StepOutcome::Done
    );
    assert_eq!(bus.addressed, vec![(t_settled + 2 * ms, 0, 1)]);
    assert!(init.is_controller_ready(0));
}

#[test]
fn plan_device_descriptor_followup_handles_full_speed_single_transfer_and_fallbacks() {
    use cranos_runtime::xhci_init::{DeviceDescriptorFollowup, plan_device_descriptor_followup};

    let make_desc = |mps: u8| {
        let mut d = [0u8; 18];
        d[0] = 18;
        d[1] = 1;
        d[7] = mps;
        d
    };

    // Full-Speed 64B EP0: completes in one transfer with no Evaluate Context.
    let fs64 = make_desc(64);
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs64)),
        DeviceDescriptorFollowup::Complete {
            update_ep0_mps: None
        }
    );

    // Full-Speed 32B EP0: 18 <= 32 fits in one packet; updates EP0 MPS for larger config reads.
    let fs32 = make_desc(32);
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs32)),
        DeviceDescriptorFollowup::Complete {
            update_ep0_mps: Some(32)
        }
    );

    // Full-Speed 16B / 8B EP0: initial 18B request yields short 16B/8B packet -> update & re-read.
    let fs16 = make_desc(16);
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs16[..16])),
        DeviceDescriptorFollowup::UpdateMpsAndReread { update_ep0_mps: 16 }
    );
    let fs8 = make_desc(8);
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs8[..8])),
        DeviceDescriptorFollowup::UpdateMpsAndReread { update_ep0_mps: 8 }
    );

    // Full-Speed legacy failure or <8B short read -> fall back to 8B probe.
    assert_eq!(
        plan_device_descriptor_followup(1, None),
        DeviceDescriptorFollowup::FallbackShortProbe
    );
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs8[..4])),
        DeviceDescriptorFollowup::FallbackShortProbe
    );

    // Full-Speed short read whose MPS already matches initial 64B -> no pointless retry.
    assert_eq!(
        plan_device_descriptor_followup(1, Some(&fs64[..8])),
        DeviceDescriptorFollowup::Unavailable
    );

    // Non-Full-Speed devices (LS=2, HS=3, SS=4): single transfer, no MPS update or fallback.
    for speed in [2, 3, 4, 5] {
        assert_eq!(
            plan_device_descriptor_followup(speed, Some(&fs64)),
            DeviceDescriptorFollowup::Complete {
                update_ep0_mps: None
            }
        );
        assert_eq!(
            plan_device_descriptor_followup(speed, None),
            DeviceDescriptorFollowup::Unavailable
        );
        assert_eq!(
            plan_device_descriptor_followup(speed, Some(&fs8[..8])),
            DeviceDescriptorFollowup::Unavailable
        );
    }
}

struct BatchMockBus {
    inner: MockBus,
    batches: Vec<(u64, usize, Vec<u8>)>,
    accept_batch: bool,
}

impl XhciInitOps for BatchMockBus {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        self.inner.begin_controller(idx)
    }
    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        self.inner.poll_bios_handoff(idx)
    }
    fn finish_bios_handoff(&mut self, idx: usize) {
        self.inner.finish_bios_handoff(idx)
    }
    fn start_halt(&mut self, idx: usize) {
        self.inner.start_halt(idx)
    }
    fn is_halted(&mut self, idx: usize) -> bool {
        self.inner.is_halted(idx)
    }
    fn start_reset(&mut self, idx: usize) {
        self.inner.start_reset(idx)
    }
    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.inner.is_reset_done(idx)
    }
    fn configure_and_start(&mut self, idx: usize) {
        self.inner.configure_and_start(idx)
    }
    fn is_running(&mut self, idx: usize) -> bool {
        self.inner.is_running(idx)
    }
    fn on_controller_running(&mut self, idx: usize) -> u8 {
        self.inner.on_controller_running(idx)
    }
    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        self.inner.on_controller_failed(idx, reason)
    }
    fn drain_events(&mut self, idx: usize) {
        self.inner.drain_events(idx)
    }
    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        self.inner.read_portsc(idx, port)
    }
    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        self.inner.write_portsc(idx, port, val)
    }
    fn address_port(&mut self, idx: usize, port: u8) {
        self.inner.address_port(idx, port)
    }
    fn start_port_batch(&mut self, idx: usize, ports: &[u8], _now_ns: u64) -> PortBatchStart {
        if !self.accept_batch || ports.len() < 2 {
            return PortBatchStart::Declined;
        }
        self.batches.push((self.inner.now_ns, idx, ports.to_vec()));
        PortBatchStart::Done
    }
    fn on_controller_ready(&mut self, idx: usize, now_ns: u64) {
        self.inner.on_controller_ready(idx, now_ns)
    }
}

#[test]
fn simultaneously_settled_ports_batch_in_ascending_order_and_filter_csc() {
    let ms = 1_000_000u64;
    let usb2_port = || MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let mut bus = BatchMockBus {
        inner: MockBus::new(vec![
            MockController::fast(vec![
                usb2_port(),         // port 1 (live)
                MockPort::default(), // port 2 (empty)
                usb2_port(),         // port 3 (live)
                usb2_port(),         // port 4 (will raise CSC right before addressing)
                usb2_port(),         // port 5 (live)
            ]),
            MockController::fast(vec![usb2_port()]), // ctrl 1: single port -> address_port
        ]),
        batches: Vec::new(),
        accept_batch: true,
    };
    let mut init = ParallelXhciInit::new(2);
    let step = |bus: &mut BatchMockBus, init: &mut ParallelXhciInit, t: u64| {
        bus.inner.now_ns = t;
        init.step(t, bus)
    };

    assert_eq!(step(&mut bus, &mut init, 0), StepOutcome::Progressed);
    let c_settle = CONTROLLER_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, c_settle), StepOutcome::Progressed);
    let reset_done = c_settle + 50 * ms;
    assert_eq!(
        step(&mut bus, &mut init, reset_done),
        StepOutcome::Progressed
    );

    // Raise CSC on ctrl 0 port 4 before settle finishes: it must be excluded from the batch
    // and its CSC bit must stay intact for runtime hotplug.
    bus.inner.ctrls[0].ports[3].sc |= PORTSC_CSC;
    let ready_at = reset_done + PORT_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, ready_at), StepOutcome::Progressed);

    // Tick 1 at ready_at: ctrl 0 receives ports [1, 3, 5] in one ascending batch, skipping port 4.
    assert_eq!(bus.batches, vec![(ready_at, 0, vec![1, 3, 5])]);
    assert!(bus.inner.addressed.is_empty());
    assert_ne!(bus.inner.ctrls[0].ports[3].sc & PORTSC_CSC, 0);
    assert!(init.is_controller_ready(0));
    assert!(!init.is_controller_ready(1));

    // Tick 2 at ready_at: ctrl 1 has only 1 ready port -> uses single-port `address_port`.
    assert_eq!(step(&mut bus, &mut init, ready_at), StepOutcome::Done);
    assert_eq!(bus.batches.len(), 1);
    assert_eq!(bus.inner.addressed, vec![(ready_at, 1, 1)]);
    assert!(init.is_controller_ready(1));
}

#[test]
fn declined_batch_falls_back_to_bounded_single_port_addressing() {
    let ms = 1_000_000u64;
    let usb2_port = || MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let mut bus = BatchMockBus {
        inner: MockBus::new(vec![MockController::fast(vec![usb2_port(), usb2_port()])]),
        batches: Vec::new(),
        accept_batch: false,
    };
    let mut init = ParallelXhciInit::new(1);
    let step = |bus: &mut BatchMockBus, init: &mut ParallelXhciInit, t: u64| {
        bus.inner.now_ns = t;
        init.step(t, bus)
    };

    assert_eq!(step(&mut bus, &mut init, 0), StepOutcome::Progressed);
    assert_eq!(
        step(&mut bus, &mut init, CONTROLLER_SETTLE_NS),
        StepOutcome::Progressed
    );
    let reset_done = CONTROLLER_SETTLE_NS + 50 * ms;
    assert_eq!(
        step(&mut bus, &mut init, reset_done),
        StepOutcome::Progressed
    );
    let ready_at = reset_done + PORT_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, ready_at), StepOutcome::Progressed);
    assert_eq!(bus.inner.addressed, vec![(ready_at, 0, 1)]);
    assert!(!init.is_controller_ready(0));

    assert_eq!(step(&mut bus, &mut init, ready_at), StepOutcome::Done);
    assert_eq!(
        bus.inner.addressed,
        vec![(ready_at, 0, 1), (ready_at, 0, 2)]
    );
    assert!(init.is_controller_ready(0));
}

#[test]
fn staggered_usb2_siblings_coalesce_into_single_parallel_batch() {
    let ms = 1_000_000u64;
    let usb2_with_reset = |dur_ms: u64| MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(dur_ms * ms),
        ..MockPort::default()
    };
    let mut bus = BatchMockBus {
        inner: MockBus::new(vec![MockController::fast(vec![
            usb2_with_reset(50), // port 1 finishes PR first
            usb2_with_reset(52), // port 2 finishes PR 2 ms later (Settling when port 1 is Ready)
            usb2_with_reset(57), // port 3 finishes PR 7 ms later (Settling when port 1/2 are Ready)
        ])]),
        batches: Vec::new(),
        accept_batch: true,
    };
    let mut init = ParallelXhciInit::new(1);
    let step = |bus: &mut BatchMockBus, init: &mut ParallelXhciInit, t: u64| {
        bus.inner.now_ns = t;
        init.step(t, bus)
    };

    let c = CONTROLLER_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, 0), StepOutcome::Progressed);
    assert_eq!(step(&mut bus, &mut init, c), StepOutcome::Progressed);

    // Port 1 finishes PR at c + 50 ms -> enters Settling until c + 60 ms.
    assert_eq!(
        step(&mut bus, &mut init, c + 50 * ms),
        StepOutcome::Progressed
    );
    // Port 2 finishes PR at c + 52 ms -> enters Settling until c + 62 ms.
    assert_eq!(
        step(&mut bus, &mut init, c + 52 * ms),
        StepOutcome::Progressed
    );
    // Port 3 finishes PR at c + 57 ms -> enters Settling until c + 67 ms.
    assert_eq!(
        step(&mut bus, &mut init, c + 57 * ms),
        StepOutcome::Progressed
    );

    // At c + 60 ms, Port 1 hits Ready while Ports 2 & 3 are Settling: scheduler MUST coalesce
    // instead of addressing Port 1 serially.
    assert_eq!(
        step(&mut bus, &mut init, c + 60 * ms),
        StepOutcome::Progressed
    );
    assert!(bus.batches.is_empty());
    assert!(bus.inner.addressed.is_empty());

    // At c + 61 ms, Waiting deadline points to Port 2's settle completion (c + 62 ms).
    assert_eq!(
        step(&mut bus, &mut init, c + 61 * ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(c + 62 * ms),
        }
    );

    // At c + 62 ms, Port 2 hits Ready while Port 3 is still Settling until c + 67 ms.
    assert_eq!(
        step(&mut bus, &mut init, c + 62 * ms),
        StepOutcome::Progressed
    );
    assert!(bus.batches.is_empty());
    assert!(bus.inner.addressed.is_empty());

    // At c + 67 ms, Port 3 hits Ready -> ALL THREE ports batch in one `address_ready_ports` call!
    assert_eq!(step(&mut bus, &mut init, c + 67 * ms), StepOutcome::Done);
    assert_eq!(bus.batches, vec![(c + 67 * ms, 0, vec![1, 2, 3])]);
    assert!(bus.inner.addressed.is_empty());
    assert!(init.is_controller_ready(0));
}

#[test]
fn stuck_sibling_reset_does_not_delay_ready_port() {
    let ms = 1_000_000u64;
    let healthy = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(50 * ms),
        ..MockPort::default()
    };
    let stuck = MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: None,
        ..MockPort::default()
    };
    let mut bus = BatchMockBus {
        inner: MockBus::new(vec![MockController::fast(vec![healthy, stuck])]),
        batches: Vec::new(),
        accept_batch: true,
    };
    let mut init = ParallelXhciInit::new(1);
    let step = |bus: &mut BatchMockBus, init: &mut ParallelXhciInit, t: u64| {
        bus.inner.now_ns = t;
        init.step(t, bus)
    };

    let c = CONTROLLER_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, 0), StepOutcome::Progressed);
    assert_eq!(step(&mut bus, &mut init, c), StepOutcome::Progressed);
    assert_eq!(
        step(&mut bus, &mut init, c + 50 * ms),
        StepOutcome::Progressed
    );

    // At c + 60 ms, Port 1 hits Ready and Port 2 is stuck in Resetting (not Settling):
    // Port 1 addresses immediately with zero delay while Port 2 waits for its 300 ms timeout.
    assert_eq!(
        step(&mut bus, &mut init, c + 60 * ms),
        StepOutcome::Progressed
    );
    assert_eq!(bus.inner.addressed, vec![(c + 60 * ms, 0, 1)]);
    assert!(!init.is_controller_ready(0));
}

struct MockAsyncBatch {
    ports: Vec<u8>,
    ready_to_bind_at: u64,
    bound_count: usize,
}

struct AsyncBatchMockBus {
    inner: MockBus,
    active: Vec<Option<MockAsyncBatch>>,
    started: Vec<(u64, usize, Vec<u8>)>,
    bound: Vec<(u64, usize, u8)>,
    drains_while_active: usize,
    ep0_duration_ns: u64,
}

impl AsyncBatchMockBus {
    fn new(ctrls: Vec<MockController>, ep0_duration_ns: u64) -> Self {
        let n = ctrls.len();
        Self {
            inner: MockBus::new(ctrls),
            active: (0..n).map(|_| None).collect(),
            started: Vec::new(),
            bound: Vec::new(),
            drains_while_active: 0,
            ep0_duration_ns,
        }
    }
}

impl XhciInitOps for AsyncBatchMockBus {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        self.inner.begin_controller(idx)
    }
    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        self.inner.poll_bios_handoff(idx)
    }
    fn finish_bios_handoff(&mut self, idx: usize) {
        self.inner.finish_bios_handoff(idx)
    }
    fn start_halt(&mut self, idx: usize) {
        self.inner.start_halt(idx)
    }
    fn is_halted(&mut self, idx: usize) -> bool {
        self.inner.is_halted(idx)
    }
    fn start_reset(&mut self, idx: usize) {
        self.inner.start_reset(idx)
    }
    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.inner.is_reset_done(idx)
    }
    fn configure_and_start(&mut self, idx: usize) {
        self.inner.configure_and_start(idx)
    }
    fn is_running(&mut self, idx: usize) -> bool {
        self.inner.is_running(idx)
    }
    fn on_controller_running(&mut self, idx: usize) -> u8 {
        self.inner.on_controller_running(idx)
    }
    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        self.inner.on_controller_failed(idx, reason)
    }
    fn drain_events(&mut self, idx: usize) {
        if self.active[idx].is_some() {
            self.drains_while_active += 1;
        }
        self.inner.drain_events(idx)
    }
    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        self.inner.read_portsc(idx, port)
    }
    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        self.inner.write_portsc(idx, port, val)
    }
    fn address_port(&mut self, idx: usize, port: u8) {
        self.inner.address_port(idx, port)
    }
    fn start_port_batch(&mut self, idx: usize, ports: &[u8], now_ns: u64) -> PortBatchStart {
        self.started.push((now_ns, idx, ports.to_vec()));
        self.active[idx] = Some(MockAsyncBatch {
            ports: ports.to_vec(),
            ready_to_bind_at: now_ns.saturating_add(self.ep0_duration_ns),
            bound_count: 0,
        });
        PortBatchStart::InProgress
    }
    fn step_port_batch(&mut self, idx: usize, now_ns: u64, allow_bind: bool) -> PortBatchOutcome {
        let Some(batch) = self.active[idx].as_mut() else {
            return PortBatchOutcome::Done;
        };
        if now_ns < batch.ready_to_bind_at {
            return PortBatchOutcome::Waiting {
                earliest_deadline_ns: Some(batch.ready_to_bind_at),
            };
        }
        if !allow_bind {
            return PortBatchOutcome::Waiting {
                earliest_deadline_ns: None,
            };
        }
        let port = batch.ports[batch.bound_count];
        batch.bound_count += 1;
        self.bound.push((now_ns, idx, port));
        if batch.bound_count >= batch.ports.len() {
            self.active[idx] = None;
            PortBatchOutcome::Done
        } else {
            PortBatchOutcome::BoundOne
        }
    }
    fn on_controller_ready(&mut self, idx: usize, now_ns: u64) {
        self.inner.on_controller_ready(idx, now_ns)
    }
}

#[test]
fn async_port_batches_overlap_across_controllers_and_bind_one_per_tick() {
    let ms = 1_000_000u64;
    let usb2_port = |reset_ms: u64| MockPort {
        sc: PORTSC_CCS | (1 << 9),
        reset_duration_ns: Some(reset_ms * ms),
        ..MockPort::default()
    };
    let mut bus = AsyncBatchMockBus::new(
        vec![
            MockController::fast(vec![usb2_port(50), usb2_port(50)]), // ctrl 0: 2 ports
            MockController::fast(vec![usb2_port(50), usb2_port(95)]), // ctrl 1: port 1 fast, port 2 late
        ],
        40 * ms,
    );
    let mut init = ParallelXhciInit::new(2);
    let step = |bus: &mut AsyncBatchMockBus, init: &mut ParallelXhciInit, t: u64| {
        bus.inner.now_ns = t;
        init.step(t, bus)
    };

    let c = CONTROLLER_SETTLE_NS;
    assert_eq!(step(&mut bus, &mut init, 0), StepOutcome::Progressed);
    assert_eq!(step(&mut bus, &mut init, c), StepOutcome::Progressed);
    assert_eq!(
        step(&mut bus, &mut init, c + 50 * ms),
        StepOutcome::Progressed
    );

    // At c + 60 ms, BOTH controllers launch their non-blocking batches in the SAME tick!
    let t_start = c + 60 * ms;
    assert_eq!(step(&mut bus, &mut init, t_start), StepOutcome::Progressed);
    assert_eq!(
        bus.started,
        vec![(t_start, 0, vec![1, 2]), (t_start, 1, vec![1])]
    );
    assert!(bus.bound.is_empty());

    // Mid-EP0: scheduler returns Waiting with the shared EP0 completion deadline and NEVER
    // calls `drain_events` on a controller with an active batch.
    assert_eq!(
        step(&mut bus, &mut init, t_start + 10 * ms),
        StepOutcome::Waiting {
            earliest_deadline_ns: Some(t_start + 40 * ms),
        }
    );
    assert_eq!(bus.drains_while_active, 0);

    // Meanwhile ctrl 1 port 2 finishes reset at c + 95 ms (t_start + 35 ms) -> Settling.
    assert_eq!(
        step(&mut bus, &mut init, c + 95 * ms),
        StepOutcome::Progressed
    );

    // At t_start + 40 ms (c + 100 ms), BOTH controllers finish EP0 simultaneously, but at most
    // ONE device binds per tick so desktop input and rendering never stall:
    // Tick 1 binds ctrl 0 port 1.
    let t_bind = t_start + 40 * ms;
    assert_eq!(step(&mut bus, &mut init, t_bind), StepOutcome::Progressed);
    assert_eq!(bus.bound, vec![(t_bind, 0, 1)]);
    assert!(!init.is_controller_ready(0));

    // Tick 2 binds ctrl 0 port 2 -> ctrl 0 becomes Ready; ctrl 1 waits for next tick.
    assert_eq!(step(&mut bus, &mut init, t_bind), StepOutcome::Progressed);
    assert_eq!(bus.bound, vec![(t_bind, 0, 1), (t_bind, 0, 2)]);
    assert!(init.is_controller_ready(0));
    assert!(!init.is_controller_ready(1));

    // Tick 3 binds ctrl 1 port 1 (ctrl 1 port 2 is still Settling until c + 105 ms).
    assert_eq!(step(&mut bus, &mut init, t_bind), StepOutcome::Progressed);
    assert_eq!(
        bus.bound,
        vec![(t_bind, 0, 1), (t_bind, 0, 2), (t_bind, 1, 1)]
    );
    assert!(!init.is_controller_ready(1));

    // At c + 105 ms, ctrl 1 port 2 hits Ready and launches its second async batch cleanly.
    let t_late = c + 105 * ms;
    assert_eq!(step(&mut bus, &mut init, t_late), StepOutcome::Progressed);
    assert_eq!(bus.started.len(), 3);
    assert_eq!(bus.started[2], (t_late, 1, vec![2]));

    // At t_late + 40 ms, ctrl 1 port 2 binds and the entire scheduler reaches Done.
    assert_eq!(
        step(&mut bus, &mut init, t_late + 40 * ms),
        StepOutcome::Done
    );
    assert!(init.is_controller_ready(1));
    assert_eq!(bus.drains_while_active, 0);
}
