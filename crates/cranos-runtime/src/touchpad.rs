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
        for point in report[1..26]
            .as_chunks::<5>()
            .0
            .iter()
            .take(report[28] as usize)
        {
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

    /// Streams a contiguous buffer of packed 30-byte HID-over-I2C reports without
    /// allocating an intermediate event vector, returning decoded event count.
    pub fn update_packed_30(
        &mut self,
        packed: &[u8],
        ms: u64,
        mut on_event: impl FnMut(Pointer),
    ) -> usize {
        let mut count = 0usize;
        for frame in packed.as_chunks::<30>().0 {
            if let Some(ev) = self.update(frame, ms) {
                on_event(ev);
                count += 1;
            }
        }
        count
    }
}

#[cfg(test)]
#[path = "tests/touchpad_tests.rs"]
mod tests;
