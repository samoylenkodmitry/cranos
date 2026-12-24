//! The part of ACPI that turns the computer off: the control registers from the FADT and the sleep
//! type from the `_S5_` package.
//!
//! The package is data in the byte code of the DSDT. This module reads only this one package. It runs
//! no byte code, so it cannot call `_PTS`, the method that some firmware wants before the power goes.

pub(crate) const HEADER: usize = 36;
const SLEEP_TYPE: u16 = 0b111 << 10;
const SLEEP_ENABLE: u16 = 1 << 13;

/// `PM1_STS`: the person pressed the power button.
pub const POWER_BUTTON_STATUS: u16 = 1 << 8;
/// `PM1_STS`: the computer woke up. A one clears it.
pub const WAKE_STATUS: u16 = 1 << 15;
/// `PM1_CNT`: the firmware leaves the power events to the system.
pub const ACPI_MODE: u16 = 1;

const FLAG_CONTROL_METHOD_BUTTON: u32 = 1 << 4;
const FLAG_HARDWARE_REDUCED: u32 = 1 << 20;

/// The sleep types of S5 for the two control registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepType {
    pub a: u8,
    pub b: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepError {
    /// No table holds a valid package.
    Missing,
    /// Two packages differ. The byte code selects one of them at run time.
    Ambiguous,
}

/// The I/O ports for power off and for the power button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerPorts {
    pub control_a: u16,
    pub control_b: Option<u16>,
    /// `PM1_STS` of each block. Its enable register follows directly.
    pub status_a: Option<u16>,
    pub status_b: Option<u16>,
    /// The port and the value that turn ACPI mode on. The firmware of some computers has none.
    pub enable: Option<(u16, u8)>,
    /// The power button sets a bit in `PM1_STS`. Without it the button needs byte code.
    pub fixed_button: bool,
}

/// Reads the ports from the bytes of the FADT.
pub fn power_ports(fadt: &[u8]) -> Option<PowerPorts> {
    if fadt.get(..4)? != b"FACP" {
        return None;
    }
    let flags = u32_at(fadt, 112).unwrap_or(0);
    // Such a computer has no PM1 registers.
    if flags & FLAG_HARDWARE_REDUCED != 0 {
        return None;
    }
    let status_len = fadt.get(88).copied().unwrap_or(0);
    let status = |block, extended| (status_len >= 4).then(|| port(fadt, block, extended)).flatten();
    let enable = match (port_u32(fadt, 48), fadt.get(52).copied()) {
        (Some(command), Some(value)) if value != 0 => Some((command, value)),
        _ => None,
    };
    let status_a = status(56, 148);
    Some(PowerPorts {
        control_a: port(fadt, 64, 172)?,
        control_b: port(fadt, 68, 184),
        status_a,
        status_b: status(60, 160),
        enable,
        fixed_button: status_a.is_some() && flags & FLAG_CONTROL_METHOD_BUTTON == 0,
    })
}

/// The extended address wins when it names an I/O port. Older tables have only the short one.
fn port(fadt: &[u8], block: usize, extended: usize) -> Option<u16> {
    const SYSTEM_IO: u8 = 1;
    let wide = (fadt.get(extended) == Some(&SYSTEM_IO))
        .then(|| fadt.get(extended + 4..extended + 12))
        .flatten()
        .and_then(|raw| u16::try_from(u64::from_le_bytes(raw.try_into().ok()?)).ok())
        .filter(|port| *port != 0);
    wide.or_else(|| port_u32(fadt, block))
}

fn port_u32(table: &[u8], at: usize) -> Option<u16> {
    u32_at(table, at)
        .and_then(|raw| u16::try_from(raw).ok())
        .filter(|port| *port != 0)
}

fn u32_at(table: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(table.get(at..at + 4)?.try_into().ok()?))
}

/// Finds `Name (_S5_, Package () { .. })` in the DSDT and the SSDTs.
pub fn find_s5<'a>(tables: impl IntoIterator<Item = &'a [u8]>) -> Result<SleepType, SleepError> {
    let mut found = None;
    for table in tables {
        let code = table.get(HEADER..).unwrap_or(&[]);
        for at in 0..code.len() {
            let Some(next) = s5_at(&code[at..]) else { continue };
            if found.is_some_and(|earlier| earlier != next) {
                return Err(SleepError::Ambiguous);
            }
            found = Some(next);
        }
    }
    found.ok_or(SleepError::Missing)
}

fn s5_at(code: &[u8]) -> Option<SleepType> {
    const NAME: u8 = 0x08;
    const ROOT: u8 = b'\\';
    const PACKAGE: u8 = 0x12;
    let code = code.strip_prefix(&[NAME])?;
    let code = code.strip_prefix(&[ROOT]).unwrap_or(code);
    let code = code.strip_prefix(b"_S5_")?.strip_prefix(&[PACKAGE])?;
    let (len, len_bytes) = package_length(code)?;
    let body = code.get(len_bytes..len)?;
    let (&count, mut rest) = body.split_first()?;
    let mut next = || {
        let (value, size) = integer(rest)?;
        rest = &rest[size..];
        Some(value)
    };
    let (a, b) = match count {
        0 => return None,
        // The old form keeps both types in one number.
        1 => {
            let both = next()?;
            (both & 0xFF, both >> 8)
        }
        _ => (next()?, next()?),
    };
    let sleep_type = |value: u64| u8::try_from(value).ok().filter(|value| *value < 8);
    Some(SleepType { a: sleep_type(a)?, b: sleep_type(b)? })
}

/// The length counts its own bytes. The first byte holds the number of the bytes that follow.
pub(crate) fn package_length(code: &[u8]) -> Option<(usize, usize)> {
    let first = *code.first()?;
    let more = usize::from(first >> 6);
    if more == 0 {
        return Some((usize::from(first & 0x3F), 1));
    }
    let mut len = usize::from(first & 0x0F);
    for (i, byte) in code.get(1..=more)?.iter().enumerate() {
        len |= usize::from(*byte) << (4 + 8 * i);
    }
    Some((len, 1 + more))
}

pub(crate) fn integer(code: &[u8]) -> Option<(u64, usize)> {
    let bytes = match *code.first()? {
        0x00 => return Some((0, 1)),
        0x01 => return Some((1, 1)),
        0x0A => 1,
        0x0B => 2,
        0x0C => 4,
        0x0E => 8,
        _ => return None,
    };
    let raw = code.get(1..=bytes)?;
    Some((raw.iter().rev().fold(0, |value, byte| value << 8 | u64::from(*byte)), 1 + bytes))
}

/// The two values for one control register: first the sleep type, then the same with the start bit.
/// The other bits keep their value.
pub fn sleep_writes(control: u16, sleep_type: u8) -> [u16; 2] {
    let kept = control & !(SLEEP_TYPE | SLEEP_ENABLE);
    let ready = kept | (u16::from(sleep_type) << 10 & SLEEP_TYPE);
    [ready, ready | SLEEP_ENABLE]
}
