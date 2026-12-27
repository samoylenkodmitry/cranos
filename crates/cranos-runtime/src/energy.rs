//! The power of the processor. The processor counts its energy in a register of 32 bits that begins again
//! after some minutes, so CranOS reads it about once in a second.

/// The least time between two readings. A shorter time gives a rough number.
const STEP_NS: u64 = 1_000_000_000;
/// After a longer pause the register can have passed its end more than once.
const LONGEST_NS: u64 = 60_000_000_000;

pub struct EnergyMeter {
    /// The register counts in parts of a joule: 1 / 2^exponent.
    exponent: u32,
    last: Option<(u32, u64)>,
}

impl EnergyMeter {
    /// Takes the register with the units. Intel and AMD have the unit of energy at the same place.
    pub const fn new(units: u64) -> Option<Self> {
        let exponent = (units >> 8 & 0x1f) as u32;
        if exponent == 0 {
            None
        } else {
            Some(Self {
                exponent,
                last: None,
            })
        }
    }

    /// `true` when it is time for the next reading.
    pub fn is_due(&self, now_ns: u64) -> bool {
        self.last
            .is_none_or(|(_, then)| now_ns.saturating_sub(then) >= STEP_NS)
    }

    /// The mean power in milliwatts since the last reading. `None` at the first one and after a long pause.
    pub fn read(&mut self, counter: u32, now_ns: u64) -> Option<u32> {
        let (before, then) = self.last.replace((counter, now_ns))?;
        let ns = now_ns
            .checked_sub(then)
            .filter(|ns| (STEP_NS..=LONGEST_NS).contains(ns))?;
        let millijoules = (u64::from(counter.wrapping_sub(before)) * 1000) >> self.exponent;
        u32::try_from(millijoules * 1_000_000_000 / ns).ok()
    }
}
