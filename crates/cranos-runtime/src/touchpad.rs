//! Relative pointer, scrolling, and non-blocking HID-over-I2C bringup for the
//! five-contact Synaptics precision touchpad. Tracking the contact identifiers
//! prevents cursor jumps on finger replacement.

/// Power-on settle delay before issuing HID-over-I2C `RESET` (2 ms).
pub const POWER_ON_SETTLE_NS: u64 = 2_000_000;
/// Maximum time to wait for the touchpad reset interrupt before failing bringup (400 ms).
pub const RESET_TIMEOUT_NS: u64 = 400_000_000;

/// Validated Synaptics HID-over-I2C descriptor parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidRegs {
    pub input_len: usize,
    pub cmd_reg: u16,
    pub data_reg: u16,
}

/// Validates a 30-byte HID-over-I2C descriptor for the supported Synaptics precision touchpad.
pub fn parse_synaptics_descriptor(desc: &[u8; 30]) -> Result<HidRegs, &'static str> {
    let word = |i: usize| u16::from_le_bytes([desc[i], desc[i + 1]]);
    let input_len = word(10) as usize;
    let cmd_reg = word(16);
    let data_reg = word(18);
    if word(0) != 30
        || word(2) != 0x0100
        || word(20) != 0x06cb
        || word(22) != 0xcd64
        || !(32..=128).contains(&input_len)
        || cmd_reg == 0
        || data_reg == 0
    {
        return Err("unsupported HID descriptor");
    }
    Ok(HidRegs {
        input_len,
        cmd_reg,
        data_reg,
    })
}

/// Hardware I2C + GPIO interrupt + monotonic clock operations required by [`Bringup`].
pub trait BringupIo {
    fn now_ns(&mut self) -> u64;
    fn enable_controller(&mut self) -> Result<(), &'static str>;
    fn transfer(&mut self, prefix: &[u8], response: &mut [u8]) -> bool;
    fn pending(&mut self) -> bool;
}

/// Result of one non-blocking [`Bringup::step`] poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BringupStep {
    Pending,
    Ready(usize),
    Failed(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BringupPhase {
    Start,
    PowerOnWait { regs: HidRegs, ready_at_ns: u64 },
    ResetWait { regs: HidRegs, deadline_ns: u64 },
    Done,
}

/// Non-blocking HID-over-I2C bringup state machine driven from the regular input poll loop
/// so boot never blocks on the 2 ms power-on settle or up-to-400 ms touchpad reset interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bringup {
    phase: BringupPhase,
    started_ns: Option<u64>,
}

impl Default for Bringup {
    fn default() -> Self {
        Self::new()
    }
}

impl Bringup {
    pub const fn new() -> Self {
        Self {
            phase: BringupPhase::Start,
            started_ns: None,
        }
    }

    pub const fn started_ns(&self) -> Option<u64> {
        self.started_ns
    }

    /// Advances bringup without sleeping. Call repeatedly until [`BringupStep::Ready`] or
    /// [`BringupStep::Failed`] is returned. Settle and reset deadlines are anchored to
    /// `io.now_ns()` *after* the preceding I2C transfer completes on the bus.
    pub fn step(&mut self, io: &mut impl BringupIo) -> BringupStep {
        match self.phase {
            BringupPhase::Start => {
                if self.started_ns.is_none() {
                    self.started_ns = Some(io.now_ns());
                }
                if let Err(err) = io.enable_controller() {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed(err);
                }
                let mut desc = [0u8; 30];
                if !io.transfer(&[0x20, 0], &mut desc) {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed("descriptor read");
                }
                let regs = match parse_synaptics_descriptor(&desc) {
                    Ok(regs) => regs,
                    Err(err) => {
                        self.phase = BringupPhase::Done;
                        return BringupStep::Failed(err);
                    }
                };
                let [lo, hi] = regs.cmd_reg.to_le_bytes();
                if !io.transfer(&[lo, hi, 0, 8], &mut []) {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed("power on");
                }
                let settled_base = io.now_ns();
                self.phase = BringupPhase::PowerOnWait {
                    regs,
                    ready_at_ns: settled_base.saturating_add(POWER_ON_SETTLE_NS),
                };
                BringupStep::Pending
            }
            BringupPhase::PowerOnWait { regs, ready_at_ns } => {
                if io.now_ns() < ready_at_ns {
                    return BringupStep::Pending;
                }
                let [lo, hi] = regs.cmd_reg.to_le_bytes();
                if !io.transfer(&[lo, hi, 0, 1], &mut []) {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed("reset");
                }
                let reset_base = io.now_ns();
                self.phase = BringupPhase::ResetWait {
                    regs,
                    deadline_ns: reset_base.saturating_add(RESET_TIMEOUT_NS),
                };
                BringupStep::Pending
            }
            BringupPhase::ResetWait { regs, deadline_ns } => {
                if !io.pending() {
                    if io.now_ns() >= deadline_ns {
                        self.phase = BringupPhase::Done;
                        return BringupStep::Failed("reset interrupt");
                    }
                    return BringupStep::Pending;
                }
                let mut ack = [0xff; 2];
                if !io.transfer(&[], &mut ack) || ack != [0, 0] {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed("reset acknowledgment");
                }
                let [lo, hi] = regs.cmd_reg.to_le_bytes();
                let [dl, dh] = regs.data_reg.to_le_bytes();
                // SET_REPORT, Feature 4, two data bytes: report ID and precision mode.
                if !io.transfer(&[lo, hi, 0x34, 3, dl, dh, 4, 0, 4, 3], &mut []) {
                    self.phase = BringupPhase::Done;
                    return BringupStep::Failed("precision mode");
                }
                self.phase = BringupPhase::Done;
                BringupStep::Ready(regs.input_len)
            }
            BringupPhase::Done => BringupStep::Failed("bringup already finished"),
        }
    }
}

#[derive(Default)]
pub struct Tracker {
    fingers: u8,
    ids: u8,
    x: i32,
    y: i32,
    scroll: i32,
    tap: Option<(u64, i32, i32)>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Pointer {
    pub dx: i32,
    pub dy: i32,
    pub wheel: i8,
    pub buttons: u8,
    pub tap: bool,
}

impl Tracker {
    pub fn update(&mut self, report: &[u8], ms: u64) -> Option<Pointer> {
        // A device in compatibility mode can send the relative mouse report.
        if let &[2, buttons, x, y] = report {
            *self = Self::default();
            return Some(Pointer {
                dx: x as i8 as i32,
                dy: y as i8 as i32,
                buttons: buttons & 3,
                ..Pointer::default()
            });
        }
        if report.len() != 30 || report[0] != 3 || report[28] > 5 {
            return None;
        }
        let mut event = Pointer {
            buttons: report[29] & 3,
            ..Pointer::default()
        };
        let (mut x, mut y, mut n, mut ids) = (0, 0, 0, 0u8);
        for point in report[1..26].chunks_exact(5).take(report[28] as usize) {
            if point[0] & 3 != 3 {
                continue;
            }
            let id = 1 << ((point[0] >> 2) & 7);
            let px = u16::from_le_bytes([point[1], point[2]]);
            let py = u16::from_le_bytes([point[3], point[4]]);
            if ids & id != 0 || px > 1267 || py > 703 {
                return None;
            }
            x += px as i32;
            y += py as i32;
            n += 1;
            ids |= id;
        }
        if n == 1 && self.fingers == 0 && event.buttons == 0 {
            self.tap = Some((ms, x, y));
        }
        if event.buttons != 0 || n > 1 || (self.fingers == 1 && n == 1 && self.ids != ids) {
            self.tap = None;
        }
        if let Some((start, x0, y0)) = self.tap {
            if ms.saturating_sub(start) > 200 || (n == 1 && (x.abs_diff(x0) + y.abs_diff(y0) > 26))
            {
                self.tap = None;
            } else if n == 0 {
                event.tap = report[28] == 0 || report[1] & 3 == 1;
                self.tap = None;
            }
        }
        if n == self.fingers && ids == self.ids {
            if n == 1 {
                event.dx = x - self.x;
                event.dy = y - self.y;
            } else if n == 2 {
                // The sum includes two fingers, so a 36-unit stroke contributes 72.
                self.scroll += y - self.y;
                event.wheel = (self.scroll / 72).clamp(-12, 12) as i8;
                self.scroll %= 72;
            }
        } else {
            self.scroll = 0;
        }
        self.x = x;
        self.y = y;
        self.fingers = n;
        self.ids = ids;
        Some(event)
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(
            bringup_edge.step(&mut io_edge),
            BringupStep::Ready(32)
        );
    }

    #[test]
    fn bringup_surfaces_controller_descriptor_ack_and_transfer_errors() {
        let mut io = FakeIo::new(0);
        io.enable_res = Err("unavailable controller");
        let mut b = Bringup::new();
        assert_eq!(b.step(&mut io), BringupStep::Failed("unavailable controller"));

        let mut io = FakeIo::new(0);
        io.desc[20] = 0; // wrong VID
        let mut b = Bringup::new();
        assert_eq!(b.step(&mut io), BringupStep::Failed("unsupported HID descriptor"));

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
}
