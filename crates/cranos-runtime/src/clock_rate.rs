//! The rate of the time stamp counter (TSC), measured against the timer of ACPI.
//!
//! The first rate comes from the processor or from a very short measurement. It can be wrong by more
//! than 1 %. Every clock then runs wrong, also in the guests. Their sound then arrives too slowly and
//! has gaps. Two readings of the ACPI timer correct the rate soon after the boot.

/// The ACPI timer counts at this rate and shows at least 24 bits.
const TIMER_HZ: u64 = 3_579_545;
const WRAP: u64 = 1 << 24;
/// The readings may add this error at most. The quartz of the timer adds up to about 50 ppm.
const ERROR_PPM: u64 = 20;
/// The first guest cannot wait longer for a better result. The first rate can be far worse than this.
const LAST_ERROR_PPM: u64 = 1_000;
/// Two boots of one computer measure the same rate within this limit.
const SAME_PPM: u64 = 100;

/// Finds the port of the timer in the ACPI table `FACP`.
pub fn timer_port(facp: &[u8]) -> Option<u16> {
    let u32_at = |at: usize| Some(u32::from_le_bytes(facp.get(at..at + 4)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(facp.get(at..at + 8)?.try_into().ok()?));
    // The newer field names the kind of the address. 1 is a port.
    let extended = u64_at(212).filter(|address| *address != 0);
    let port = match extended {
        Some(address) if facp[208] == 1 => address,
        Some(_) => return None,
        None if *facp.get(91)? == 4 => u32_at(76)? as u64,
        None => return None,
    };
    u16::try_from(port).ok().filter(|port| *port != 0)
}

/// One reading of the timer between two readings of the TSC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub before: u64,
    pub timer: u32,
    pub after: u64,
}

impl Reading {
    /// Returns the shortest one of some readings. The host of a virtual machine can interrupt a reading.
    pub fn best(mut read: impl FnMut() -> Self) -> Self {
        let mut best = read();
        for _ in 1..16 {
            let next = read();
            if next.width() < best.width() {
                best = next;
            }
        }
        best
    }

    fn width(&self) -> u64 {
        self.after.saturating_sub(self.before)
    }

    fn middle(&self) -> u64 {
        self.before + self.width() / 2
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rate {
    /// A later reading gives a better result.
    Early,
    Found(u64),
    /// The measured rate is more than 5 % away from the first one, or the timer stands still.
    Unusable(u64),
}

/// Computes the rate from two readings, less than a minute apart. `first_hz` has an error below 5 %.
/// The `last` call never returns [`Rate::Early`].
pub fn measure(first_hz: u64, start: Reading, end: Reading, last: bool) -> Rate {
    let cycles = end.middle().saturating_sub(start.middle());
    let error = (start.width() + end.width()) / 2 + 2 * first_hz / TIMER_HZ;
    let allowed = cycles / 1_000_000 * if last { LAST_ERROR_PPM } else { ERROR_PPM };
    if allowed < error {
        return if last { Rate::Unusable(0) } else { Rate::Early };
    }
    let cycles = cycles as u128;
    let expected = (cycles * TIMER_HZ as u128 / first_hz.max(1) as u128) as u64;
    let shown = (end.timer.wrapping_sub(start.timer)) as u64 % WRAP;
    // The timer started again at zero this many times.
    let wraps = (expected + WRAP / 2).saturating_sub(shown) / WRAP;
    let ticks = shown + wraps * WRAP;
    let hz = (cycles * TIMER_HZ as u128).checked_div(ticks as u128).unwrap_or(0) as u64;
    if differs(hz, first_hz, 50_000) { Rate::Unusable(hz) } else { Rate::Found(hz) }
}

/// Returns true when a guest from a boot with the rate `a` keeps the right time in a boot with `b`.
pub fn is_same(a: u64, b: u64) -> bool {
    !differs(a, b, SAME_PPM)
}

/// The processor scales the TSC of a guest by a number with 32 bits after the point.
pub const ONE: u64 = 1 << 32;

/// Returns the scale for a guest that knows the rate `guest_hz`, on a processor with the rate `hz`.
pub fn guest_ratio(guest_hz: u64, hz: u64) -> u64 {
    if guest_hz == 0 || hz == 0 || is_same(guest_hz, hz) {
        return ONE;
    }
    let ratio = ((guest_hz as u128) << 32) / hz as u128;
    // The processor takes 8 bits before the point.
    if ratio >> 40 == 0 && ratio != 0 { ratio as u64 } else { ONE }
}

pub fn scale(tsc: u64, ratio: u64) -> u64 {
    ((tsc as u128 * ratio as u128) >> 32) as u64
}

/// How much `a` is above `b`.
pub fn difference_ppm(a: u64, b: u64) -> i64 {
    ((a as i128 - b as i128) * 1_000_000 / b.max(1) as i128) as i64
}

fn differs(a: u64, b: u64, ppm: u64) -> bool {
    a.abs_diff(b) as u128 * 1_000_000 > b as u128 * ppm as u128
}

/// Converts the TSC to nanoseconds from one point on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub tsc: u64,
    pub ns: u64,
    pub hz: u64,
}

impl Clock {
    #[inline]
    pub fn now(&self, tsc: u64) -> u64 {
        let cycles = tsc.saturating_sub(self.tsc) as u128;
        self.ns + (cycles * 1_000_000_000 / self.hz.max(1) as u128) as u64
    }

    /// Goes on at `tsc` with another rate. The time does not jump.
    pub fn with_rate(&self, tsc: u64, hz: u64) -> Self {
        Self { tsc, ns: self.now(tsc), hz }
    }
}
