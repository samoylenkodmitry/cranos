#![forbid(unsafe_code)]
//! The battery and the power supply of a laptop.

use alloc::string::String;

use crate::acpi_fields::{Name, Region, Register, Space, find_block};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// The computer runs from the battery.
    Out,
    Charging,
    /// The power supply is there and the battery takes nothing.
    Rest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Battery {
    pub percent: u8,
    pub flow: Flow,
    /// The time until the battery is empty or full.
    pub minutes: Option<u32>,
    /// The part of the capacity that an old battery still has.
    pub health_percent: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supply {
    pub plugged: bool,
    pub battery: Option<Battery>,
}

/// The registers of Clevo laptops in the memory window of their embedded controller. The names come
/// from `_PSR`, `_BIF` and `_BST` in the firmware. These methods only read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registers {
    region: Region,
    plugged: Register,
    present: Register,
    design: Register,
    full: Register,
    status: Register,
    rate: Register,
    left: Register,
}

impl Registers {
    pub fn find<'a>(tables: impl IntoIterator<Item = &'a [u8]>) -> Option<Self> {
        const NAMES: [&Name; 7] = [
            b"ADP_", b"BAT0", b"BDC0", b"BFC0", b"BST0", b"BPR0", b"BRC0",
        ];
        let block = find_block(tables, &NAMES)?;
        let at = |name: &Name| block.register(name);
        let found = Self {
            region: block.region,
            plugged: at(NAMES[0])?,
            present: at(NAMES[1])?,
            design: at(NAMES[2])?,
            full: at(NAMES[3])?,
            status: at(NAMES[4])?,
            rate: at(NAMES[5])?,
            left: at(NAMES[6])?,
        };
        (block.region.space == Space::Memory && found.window() as u64 <= block.region.len)
            .then_some(found)
    }

    pub fn address(&self) -> u64 {
        self.region.start
    }

    /// The number of bytes from [`Self::address`] that [`Self::read`] needs.
    pub fn window(&self) -> usize {
        let all = [
            self.plugged,
            self.present,
            self.design,
            self.full,
            self.status,
            self.rate,
            self.left,
        ];
        all.iter()
            .map(|register| (register.bit + register.bits).div_ceil(8))
            .max()
            .unwrap_or(0)
    }

    pub fn read(&self, window: &[u8]) -> Option<Supply> {
        const CHARGES: u64 = 2;
        // The methods of the firmware use 16 bits of each number.
        let number = |register: Register| Some((register.read(window)? & 0xFFFF) as u32);
        let plugged = self.plugged.read(window)? != 0;
        let (full, left, design) = (number(self.full)?, number(self.left)?, number(self.design)?);
        let known = |value: u32| value != 0 && value != 0xFFFF;
        if self.present.read(window)? == 0 || !known(full) || left == 0xFFFF {
            return Some(Supply {
                plugged,
                battery: None,
            });
        }
        let flow = match (plugged, self.status.read(window)? & CHARGES != 0) {
            (false, _) => Flow::Out,
            (true, true) => Flow::Charging,
            (true, false) => Flow::Rest,
        };
        // A current out of the battery can be a negative number.
        let rate = match number(self.rate)? {
            rate if rate & 0x8000 != 0 => rate ^ 0xFFFF,
            rate => rate,
        };
        let missing = match flow {
            Flow::Out => Some(left),
            Flow::Charging => Some(full.saturating_sub(left)),
            Flow::Rest => None,
        };
        let part = |value: u32, whole: u32| (value * 100 / whole).min(100) as u8;
        let battery = Battery {
            percent: part(left, full),
            flow,
            minutes: missing
                .filter(|_| rate != 0)
                .map(|amount| amount * 60 / rate),
            health_percent: known(design).then(|| part(full, design)),
        };
        Some(Supply {
            plugged,
            battery: Some(battery),
        })
    }
}

/// What the desktop shows. It keeps the last good values and warns once per level.
#[derive(Clone, Copy, Debug, Default)]
pub struct Watch {
    supply: Option<Supply>,
    minutes: Option<u32>,
    warned: Option<u8>,
}

/// CranOS warns at these levels.
pub const LOW: [u8; 2] = [10, 5];

impl Watch {
    pub const fn new() -> Self {
        Self {
            supply: None,
            minutes: None,
            warned: None,
        }
    }

    pub fn supply(&self) -> Option<Supply> {
        self.supply.map(|supply| Supply {
            battery: supply.battery.map(|battery| Battery {
                minutes: self.minutes,
                ..battery
            }),
            ..supply
        })
    }

    /// Takes a new reading. Returns a warning for the person.
    pub fn update(&mut self, next: Supply) -> Option<String> {
        let battery = next.battery;
        let flow = |supply: Option<Supply>| supply.and_then(|s| s.battery).map(|b| b.flow);
        // The current jumps with the load. One reading moves the time by an eighth.
        self.minutes = match (self.minutes, battery.and_then(|battery| battery.minutes)) {
            (Some(old), Some(new)) if flow(self.supply) == flow(Some(next)) => {
                Some((old * 7 + new) / 8)
            }
            (_, new) => new,
        };
        self.supply = Some(next);
        let Some(battery) = battery.filter(|battery| battery.flow == Flow::Out) else {
            self.warned = None;
            return None;
        };
        let level = *LOW.iter().rev().find(|level| battery.percent <= **level)?;
        if self.warned.is_some_and(|warned| warned <= level) {
            return None;
        }
        self.warned = Some(level);
        let mut msg = String::with_capacity(64);
        msg.push_str("The battery has ");
        push_u32(&mut msg, u32::from(battery.percent));
        msg.push_str(" % left. Connect the power supply.");
        Some(msg)
    }
}

fn push_u32(out: &mut String, mut n: u32) {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_opt_u32(out: &mut String, value: Option<u32>) {
    match value {
        Some(v) => push_u32(out, v),
        None => out.push_str("null"),
    }
}

fn push_hhmm(out: &mut String, minutes: u32) {
    push_u32(out, minutes / 60);
    out.push(':');
    let m = (minutes % 60) as u8;
    let buf = [b'0' + (m / 10), b'0' + (m % 10)];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Formats a panel sentence like `"Charging, 1:05 until full"` into `out` (reusing its capacity).
pub fn describe_into(supply: Supply, out: &mut String) {
    out.clear();
    let Some(battery) = supply.battery else {
        out.push_str(if supply.plugged {
            "Power supply, no battery"
        } else {
            "No battery"
        });
        return;
    };
    let time = battery.minutes.filter(|minutes| *minutes < 24 * 60);
    match (battery.flow, time) {
        (Flow::Out, Some(minutes)) => {
            push_hhmm(out, minutes);
            out.push_str(" left");
        }
        (Flow::Out, None) => out.push_str("Runs from the battery"),
        (Flow::Charging, Some(minutes)) => {
            out.push_str("Charging, ");
            push_hhmm(out, minutes);
            out.push_str(" until full");
        }
        (Flow::Charging, None) => out.push_str("Charging"),
        (Flow::Rest, _) if battery.percent >= 95 => out.push_str("Full"),
        (Flow::Rest, _) => out.push_str("Power supply, not charging"),
    }
}

/// A sentence for the panel, like "Charging, 1:05 until full".
pub fn describe(supply: Supply) -> String {
    let mut out = String::with_capacity(32);
    describe_into(supply, &mut out);
    out
}

/// Writes battery and power-supply telemetry JSON into `out` with zero steady-state allocations.
pub fn json_into(supply: Supply, out: &mut String) {
    out.clear();
    let battery = supply.battery;
    let flow = match battery.map(|battery| battery.flow) {
        Some(Flow::Out) => "\"out\"",
        Some(Flow::Charging) => "\"charging\"",
        Some(Flow::Rest) => "\"rest\"",
        None => "null",
    };
    out.push_str("{\"plugged\":");
    out.push_str(if supply.plugged { "true" } else { "false" });
    out.push_str(",\"percent\":");
    push_opt_u32(out, battery.map(|b| u32::from(b.percent)));
    out.push_str(",\"flow\":");
    out.push_str(flow);
    out.push_str(",\"minutes\":");
    push_opt_u32(out, battery.and_then(|b| b.minutes));
    out.push_str(",\"health_percent\":");
    push_opt_u32(out, battery.and_then(|b| b.health_percent).map(u32::from));
    out.push('}');
}

/// The values for a remote caller.
pub fn json(supply: Supply) -> String {
    let mut out = String::with_capacity(96);
    json_into(supply, &mut out);
    out
}
