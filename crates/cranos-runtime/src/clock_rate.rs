#![forbid(unsafe_code)]
//! The rate of the time stamp counter (TSC), measured against the timer of ACPI.
//!
//! The first rate comes from the processor or from very short measurements. It can be wrong by more
//! than 1 %. Every clock then runs wrong, also in the guests. Their sound then arrives too slowly and
//! has gaps. Readings of the ACPI timer correct the rate soon after the boot.
//!
//! The firmware or the host of a virtual machine can stop the processor at any moment. The TSC goes on
//! during such a pause. A measurement with a pause gives a rate that is too high.

use alloc::string::String;

/// No processor with AVX2 has a rate outside of these limits.
const POSSIBLE_HZ: core::ops::RangeInclusive<u64> = 400_000_000..=10_000_000_000;
/// Two short measurements without a pause differ less than this.
const SHORT_PPM: u64 = 5_000;
const SHORT_TRIES: usize = 8;

/// The ACPI timer counts at this rate and shows at least 24 bits.
const TIMER_HZ: u64 = 3_579_545;
const WRAP: u64 = 1 << 24;
/// The readings may add this error at most. The quartz of the timer adds up to about 50 ppm.
const ERROR_PPM: u64 = 20;
/// The first guest waits for the result. After this time a result with a larger error is good enough,
/// because the first rate can be far worse.
const LOOSE_AFTER_S: u64 = 2;
const LOOSE_ERROR_PPM: u64 = 1_000;
/// The measurement ends at this time in any case.
const END_AFTER_S: u64 = 12;
/// A result this far from the first rate needs a second one that agrees with it.
const FAR_PPM: u64 = 50_000;
const AGREE_PPM: u64 = 2_500;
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

/// The first rate from short measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct First {
    pub hz: u64,
    /// Two measurements agree.
    pub agree: bool,
}

impl First {
    /// Measures until a result agrees with the lowest one. A pause makes a result higher, so two results
    /// above a third one are false, also when they agree. `measure` returns `None` when the computer has
    /// no timer for it.
    pub fn find(mut measure: impl FnMut() -> Option<u64>) -> Option<Self> {
        let mut lowest = None;
        for _ in 0..SHORT_TRIES {
            let hz = measure()?;
            if !POSSIBLE_HZ.contains(&hz) {
                continue;
            }
            match lowest {
                Some(other) if !differs(hz, other, SHORT_PPM) => {
                    return Some(Self {
                        hz: hz.min(other),
                        agree: true,
                    });
                }
                Some(other) if other < hz => {}
                _ => lowest = Some(hz),
            }
        }
        lowest.map(|hz| Self { hz, agree: false })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rate {
    /// A later reading gives a better result.
    Early,
    /// This result is far from the rate before it. A longer measurement has to agree with it.
    Far(u64),
    Found(u64),
    /// The measurement ended without a result that counts. The number is the last one, or zero.
    Unusable(u64),
}

/// Compares the TSC with the ACPI timer until the rate is sure.
#[derive(Clone, Copy, Debug)]
pub struct Check {
    begin: u64,
    /// The time limits use the first rate. A false result must not move them.
    first: u64,
    /// The first rate, or the far result that the next one has to confirm.
    expected: u64,
    /// Length of the measurement with the far result, in cycles.
    far: Option<u64>,
    shown: u64,
    start: Reading,
    end: Reading,
    ticks: u64,
    /// The timer starts again at zero after 4.7 seconds. After a longer time without a reading the number
    /// of its rounds is a guess from the expected rate, and a wrong rate then confirms itself.
    sure: bool,
}

impl Check {
    pub fn new(first_hz: u64, start: Reading) -> Self {
        Self {
            begin: start.middle(),
            first: first_hz.max(1),
            expected: first_hz.max(1),
            far: None,
            shown: 0,
            start,
            end: start,
            ticks: 0,
            sure: true,
        }
    }

    /// Takes one more reading of the timer.
    pub fn add(&mut self, now: Reading) -> Rate {
        let gap = now.middle().saturating_sub(self.end.middle());
        let shown = now.timer.wrapping_sub(self.end.timer) as u64 % WRAP;
        let guess = (gap as u128 * TIMER_HZ as u128 / self.expected as u128) as u64;
        self.ticks += shown + (guess + WRAP / 2).saturating_sub(shown) / WRAP * WRAP;
        self.sure &= gap <= self.expected;
        self.end = now;

        let seconds = now.middle().saturating_sub(self.begin) / self.first;
        let (loose, last) = (seconds >= LOOSE_AFTER_S, seconds >= END_AFTER_S);
        let cycles = now.middle().saturating_sub(self.start.middle());
        let error = (self.start.width() + now.width()) / 2 + 2 * self.expected / TIMER_HZ;
        let allowed = cycles / 1_000_000 * if loose { LOOSE_ERROR_PPM } else { ERROR_PPM };
        if allowed < error || self.far.is_some_and(|before| cycles < 4 * before) {
            return if last {
                Rate::Unusable(self.shown)
            } else {
                Rate::Early
            };
        }
        let hz = (cycles as u128 * TIMER_HZ as u128)
            .checked_div(self.ticks as u128)
            .unwrap_or(0);
        let hz = u64::try_from(hz).unwrap_or(0);
        self.shown = hz;
        let limit = if self.far.is_some() {
            AGREE_PPM
        } else {
            FAR_PPM
        };
        if self.sure && !differs(hz, self.expected, limit) {
            return Rate::Found(hz);
        }
        if last {
            return Rate::Unusable(hz);
        }
        let far = self.sure && POSSIBLE_HZ.contains(&hz);
        if far {
            (self.expected, self.far) = (hz, Some(cycles));
        }
        (self.start, self.ticks, self.sure) = (now, 0, true);
        if far { Rate::Far(hz) } else { Rate::Early }
    }
}

fn push_mhz(out: &mut String, hz: u64) {
    let mut whole = hz / 1_000_000;
    let tenths = ((hz / 100_000) % 10) as u8;
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (whole % 10) as u8;
        whole /= 10;
        if whole == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
    let tail = [b'.', b'0' + tenths];
    if let Ok(s) = core::str::from_utf8(&tail) {
        out.push_str(s);
    }
    out.push_str(" MHz");
}

/// Formats processor clock summary text into `out`, reusing its capacity with zero steady-state
/// heap allocations.
pub fn text_into(source: &str, first: First, timer: u64, used: u64, runs: bool, out: &mut String) {
    out.clear();
    let source = match source {
        "crystal" => "the processor (CPUID 15h)",
        "base_mhz" => "the processor (CPUID 16h)",
        "amd_p0" => "the processor (P-state)",
        "hypervisor" => "the host of this virtual machine",
        "pit" => "the PIT timer",
        _ => "a fixed value",
    };
    push_mhz(out, used);
    out.push_str(", from ");
    match timer {
        _ if runs => {
            out.push_str(source);
            out.push_str(". The check with a second timer runs.");
        }
        0 => {
            out.push_str(source);
            out.push_str(". No second timer checked it.");
        }
        timer if timer == used => {
            out.push_str("the ACPI timer. At the start ");
            out.push_str(source);
            out.push_str(" gave ");
            push_mhz(out, first.hz);
            out.push('.');
        }
        timer => {
            out.push_str(source);
            out.push_str(". The ACPI timer gave ");
            push_mhz(out, timer);
            out.push_str(" and did not repeat it.");
        }
    }
    if !first.agree {
        out.push_str(" The first measurements did not agree.");
    }
}

/// The rates of the processor clock as a person reads them. `source` gave the first rate, `timer` is the
/// last result of the ACPI timer or zero, and the clock runs with `used`. `runs` is true before the end
/// of the check.
pub fn text(source: &str, first: First, timer: u64, used: u64, runs: bool) -> String {
    let mut out = String::with_capacity(128);
    text_into(source, first, timer, used, runs, &mut out);
    out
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
    if ratio >> 40 == 0 && ratio != 0 {
        ratio as u64
    } else {
        ONE
    }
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

/// One reading of the TSC with its time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moment {
    pub tsc: u64,
    pub ns: u64,
}

impl Clock {
    /// Reads the TSC once. A guest that goes on from a copy compares a clock of each kind, so both must begin at
    /// the same moment.
    pub fn moment(&self, read_tsc: impl FnOnce() -> u64) -> Moment {
        let tsc = read_tsc();
        Moment {
            tsc,
            ns: self.now(tsc),
        }
    }

    #[inline]
    pub fn now(&self, tsc: u64) -> u64 {
        let cycles = tsc.saturating_sub(self.tsc) as u128;
        self.ns + (cycles * 1_000_000_000 / self.hz.max(1) as u128) as u64
    }

    /// Goes on at `tsc` with another rate. The time does not jump.
    pub fn with_rate(&self, tsc: u64, hz: u64) -> Self {
        Self {
            tsc,
            ns: self.now(tsc),
            hz,
        }
    }
}
