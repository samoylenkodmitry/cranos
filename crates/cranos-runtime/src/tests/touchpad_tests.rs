use super::*;

fn report(points: &[(u8, u16, u16)]) -> [u8; 30] {
    let mut bytes = [0; 30];
    bytes[0] = 3;
    bytes[28] = points.len() as u8;
    for (out, &(id, x, y)) in bytes[1..26].chunks_exact_mut(5).zip(points) {
        out[0] = (id << 2) | 3;
        out[1..3].copy_from_slice(&x.to_le_bytes());
        out[3..5].copy_from_slice(&y.to_le_bytes());
    }
    bytes
}

#[test]
fn moving_another_finger_does_not_teleport_the_cursor() {
    let mut pad = Tracker::default();
    assert_eq!(pad.update(&report(&[(1, 400, 80)]), 0).unwrap().dx, 0);
    assert_eq!(pad.update(&report(&[(1, 370, 80)]), 1).unwrap().dx, -30);
    assert_eq!(pad.update(&report(&[(2, 80, 70)]), 2).unwrap().dx, 0);
    assert!(!pad.update(&report(&[]), 3).unwrap().tap);
    assert_eq!(pad.update(&[2, 0, 255, 3], 5).unwrap().dx, -1);
}

#[test]
fn two_fingers_scroll_without_motion_or_clicks() {
    let mut pad = Tracker::default();
    for (y, wheel) in [(100, 0), (120, 0), (136, 1), (64, -2)] {
        let ev = pad
            .update(&report(&[(2, 120, y), (4, 440, y)]), 10)
            .unwrap();
        assert_eq!(
            ev,
            Pointer {
                wheel,
                ..Pointer::default()
            }
        );
    }
    assert_eq!(
        pad.update(&report(&[(2, 120, 300)]), 20),
        Some(Pointer::default())
    );
    assert!(!pad.update(&report(&[]), 21).unwrap().tap);
}

#[test]
fn taps_and_malformed_packets() {
    let mut pad = Tracker::default();
    assert!(pad.update(&[3, 0], 0).is_none());
    assert!(pad.update(&report(&[(0, 4000, 0)]), 0).is_none());
    assert!(pad.update(&report(&[(0, 4, 0), (0, 7, 0)]), 0).is_none());
    pad.update(&report(&[(3, 4, 5)]), 60);
    assert!(pad.update(&report(&[]), 200).unwrap().tap);
    pad.update(&report(&[(3, 4, 5)]), 210);
    assert!(!pad.update(&report(&[]), 460).unwrap().tap);
}

fn synaptics_desc(input_len: u16, cmd_reg: u16, data_reg: u16) -> [u8; 30] {
    let mut d = [0u8; 30];
    d[0..2].copy_from_slice(&30u16.to_le_bytes());
    d[2..4].copy_from_slice(&0x0100u16.to_le_bytes());
    d[10..12].copy_from_slice(&input_len.to_le_bytes());
    d[16..18].copy_from_slice(&cmd_reg.to_le_bytes());
    d[18..20].copy_from_slice(&data_reg.to_le_bytes());
    d[20..22].copy_from_slice(&0x06cbu16.to_le_bytes());
    d[22..24].copy_from_slice(&0xcd64u16.to_le_bytes());
    d
}

struct FakeIo {
    now_ns: u64,
    transfer_cost_ns: u64,
    enable_res: Result<(), &'static str>,
    desc: [u8; 30],
    ack: [u8; 2],
    pending: bool,
    fail_on_call: Option<usize>,
    calls: usize,
    tx_log: alloc::vec::Vec<alloc::vec::Vec<u8>>,
}

impl FakeIo {
    fn new(start_ns: u64) -> Self {
        Self {
            now_ns: start_ns,
            transfer_cost_ns: 0,
            enable_res: Ok(()),
            desc: synaptics_desc(32, 0x0022, 0x0023),
            ack: [0, 0],
            pending: false,
            fail_on_call: None,
            calls: 0,
            tx_log: alloc::vec::Vec::new(),
        }
    }
}

impl BringupIo for FakeIo {
    fn now_ns(&mut self) -> u64 {
        self.now_ns
    }

    fn enable_controller(&mut self) -> Result<(), &'static str> {
        self.enable_res
    }

    fn transfer(&mut self, prefix: &[u8], response: &mut [u8]) -> bool {
        let call = self.calls;
        self.calls += 1;
        self.now_ns = self.now_ns.saturating_add(self.transfer_cost_ns);
        self.tx_log.push(prefix.to_vec());
        if self.fail_on_call == Some(call) {
            return false;
        }
        if prefix == [0x20, 0] && response.len() == 30 {
            response.copy_from_slice(&self.desc);
        } else if prefix.is_empty() && response.len() == 2 {
            response.copy_from_slice(&self.ack);
        }
        true
    }

    fn pending(&mut self) -> bool {
        self.pending
    }
}

#[test]
fn nonblocking_bringup_waits_full_settle_after_bus_transfer_and_delivers_usable_input() {
    let t0 = 50_000_000u64;
    let mut io = FakeIo::new(t0);
    // Simulate realistic 100 kHz I2C bus duration (2 ms per transfer, so 2 transfers = 4 ms > POWER_ON_SETTLE_NS).
    io.transfer_cost_ns = 2_000_000;
    let mut bringup = Bringup::new();

    // First poll configures controller, reads descriptor, issues SET_POWER ON (finishes at t0 + 4 ms).
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    assert_eq!(bringup.started_ns(), Some(t0));
    let t_after_power_on = io.now_ns;
    assert_eq!(t_after_power_on, t0 + 4_000_000);
    assert_eq!(
        io.tx_log,
        alloc::vec![alloc::vec![0x20, 0], alloc::vec![0x22, 0x00, 0, 8]]
    );

    // Even though total elapsed > POWER_ON_SETTLE_NS since t0, settle must wait full 2 ms AFTER SET_POWER ON.
    io.now_ns = t_after_power_on + POWER_ON_SETTLE_NS - 1;
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    assert_eq!(io.tx_log.len(), 2);

    // At >= 2 ms after SET_POWER ON finished, issues RESET and waits for interrupt without spinning.
    io.now_ns = t_after_power_on + POWER_ON_SETTLE_NS;
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    let t_after_reset = io.now_ns;
    assert_eq!(io.tx_log.last().unwrap(), &alloc::vec![0x22, 0x00, 0, 1]);

    // While GPIO interrupt is not pending before deadline, remains Pending.
    io.now_ns = t_after_reset + 60_000_000;
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    assert_eq!(io.tx_log.len(), 3);

    // Interrupt arrives -> reads 2-byte [0,0] ack and sends SET_REPORT precision mode.
    io.pending = true;
    io.now_ns = t_after_reset + 65_000_000;
    let ready = bringup.step(&mut io);
    assert_eq!(ready, BringupStep::Ready(32));
    assert_eq!(
        io.tx_log,
        alloc::vec![
            alloc::vec![0x20, 0],
            alloc::vec![0x22, 0x00, 0, 8],
            alloc::vec![0x22, 0x00, 0, 1],
            alloc::vec![],
            alloc::vec![0x22, 0x00, 0x34, 3, 0x23, 0x00, 4, 0, 4, 3],
        ]
    );

    // Immediately usable tracker produces pointer movement after bringup completes.
    let mut tracker = Tracker::default();
    let first = tracker.update(&report(&[(1, 300, 200)]), 117).unwrap();
    assert_eq!(first, Pointer::default());
    let moved = tracker.update(&report(&[(1, 312, 195)]), 125).unwrap();
    assert_eq!(moved.dx, 12);
    assert_eq!(moved.dy, -5);
}

#[test]
fn missing_reset_interrupt_fails_at_timeout_and_boundary_irq_succeeds() {
    // Missing reset interrupt times out at RESET_TIMEOUT_NS after RESET transfer finishes.
    let mut io = FakeIo::new(1_000);
    io.transfer_cost_ns = 500_000;
    let mut bringup = Bringup::new();
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    io.now_ns += POWER_ON_SETTLE_NS;
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    let t_after_reset = io.now_ns;
    io.now_ns = t_after_reset + RESET_TIMEOUT_NS - 1;
    assert_eq!(bringup.step(&mut io), BringupStep::Pending);
    io.now_ns = t_after_reset + RESET_TIMEOUT_NS;
    assert_eq!(
        bringup.step(&mut io),
        BringupStep::Failed("reset interrupt")
    );
    // Terminal Done state does not reissue I2C transfers.
    let calls_after_fail = io.calls;
    io.now_ns += 1_000;
    assert_eq!(
        bringup.step(&mut io),
        BringupStep::Failed("bringup already finished")
    );
    assert_eq!(io.calls, calls_after_fail);

    // Interrupt asserted right at the deadline still succeeds.
    let mut io_edge = FakeIo::new(0);
    let mut bringup_edge = Bringup::new();
    assert_eq!(bringup_edge.step(&mut io_edge), BringupStep::Pending);
    io_edge.now_ns += POWER_ON_SETTLE_NS;
    assert_eq!(bringup_edge.step(&mut io_edge), BringupStep::Pending);
    io_edge.pending = true;
    io_edge.now_ns += RESET_TIMEOUT_NS;
    assert_eq!(bringup_edge.step(&mut io_edge), BringupStep::Ready(32));
}

#[test]
fn bringup_surfaces_controller_descriptor_ack_and_transfer_errors() {
    let mut io = FakeIo::new(0);
    io.enable_res = Err("unavailable controller");
    let mut b = Bringup::new();
    assert_eq!(
        b.step(&mut io),
        BringupStep::Failed("unavailable controller")
    );

    let mut io = FakeIo::new(0);
    io.desc[20] = 0; // wrong VID
    let mut b = Bringup::new();
    assert_eq!(
        b.step(&mut io),
        BringupStep::Failed("unsupported HID descriptor")
    );

    let mut io = FakeIo::new(0);
    io.ack = [0x01, 0x00];
    let mut b = Bringup::new();
    assert_eq!(b.step(&mut io), BringupStep::Pending);
    io.now_ns += POWER_ON_SETTLE_NS;
    assert_eq!(b.step(&mut io), BringupStep::Pending);
    io.pending = true;
    io.now_ns += 1_000_000;
    assert_eq!(b.step(&mut io), BringupStep::Failed("reset acknowledgment"));

    let mut io = FakeIo::new(0);
    io.fail_on_call = Some(4); // precision mode SET_REPORT fails
    let mut b = Bringup::new();
    assert_eq!(b.step(&mut io), BringupStep::Pending);
    io.now_ns += POWER_ON_SETTLE_NS;
    assert_eq!(b.step(&mut io), BringupStep::Pending);
    io.pending = true;
    io.now_ns += 1_000_000;
    assert_eq!(b.step(&mut io), BringupStep::Failed("precision mode"));
}
