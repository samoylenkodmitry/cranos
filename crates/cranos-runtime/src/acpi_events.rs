//! What an event of the embedded controller means. The controller reports a number. The firmware has
//! one method `_Qxx` for each number, and the method tells a device about it with `Notify`. This module
//! reads only these methods and the identity of the devices. It runs no byte code.

use alloc::vec::Vec;

use crate::acpi_fields::{Name, find_byte, find_either_byte, name};
use crate::acpi_sleep::{HEADER, integer, package_length};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Brighter,
    Darker,
    PowerButton,
    SleepButton,
    Lid,
}

/// The two ports of the controller for the operating system.
pub const DATA_PORT: u16 = 0x62;
pub const COMMAND_PORT: u16 = 0x66;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Events(Vec<(u8, Event)>);

const DEVICE_OP: u8 = 0x5B;
const DEVICE_SUB: u8 = 0x82;
const METHOD_OP: u8 = 0x14;
const NOTIFY_OP: u8 = 0x86;
const DEVICE: [u8; 2] = [DEVICE_OP, DEVICE_SUB];

#[derive(Clone, Copy)]
struct Notify {
    query: u8,
    target: Name,
    value: u64,
}

/// Reusable scratch buffers for zero-allocation repeated ACPI event table scans.
#[derive(Default)]
pub struct EventsScratch {
    devices: Vec<(Name, Event)>,
    notes: Vec<Notify>,
    // Per-target bitmask of observed display notify codes (bit 0 = 0x86, bit 1 = 0x87).
    display_flags: Vec<(Name, u8)>,
}

impl EventsScratch {
    pub const fn new() -> Self {
        Self {
            devices: Vec::new(),
            notes: Vec::new(),
            display_flags: Vec::new(),
        }
    }
}

#[inline]
fn record_display_flag(flags: &mut Vec<(Name, u8)>, target: Name, value: u64) {
    let bit = match value {
        0x86 => 1u8,
        0x87 => 2u8,
        _ => return,
    };
    if let Some((_, mask)) = flags.iter_mut().find(|(n, _)| *n == target) {
        *mask |= bit;
    } else {
        flags.push((target, bit));
    }
}

#[inline]
fn display_mask(flags: &[(Name, u8)], target: Name) -> u8 {
    flags
        .iter()
        .find(|(n, _)| *n == target)
        .map_or(0, |(_, m)| *m)
}

impl Events {
    /// Populates `self` from `tables` using reusable `scratch` without transient heap allocations.
    pub fn reload(&mut self, tables: &[&[u8]], scratch: &mut EventsScratch) {
        Self::find_into(tables, scratch, &mut self.0);
    }

    /// Scans `tables` and appends discovered `(query, Event)` pairs into `out` (after clearing it).
    pub fn find_into(tables: &[&[u8]], scratch: &mut EventsScratch, out: &mut Vec<(u8, Event)>) {
        scratch.devices.clear();
        scratch.notes.clear();
        scratch.display_flags.clear();
        out.clear();

        let mut usual = false;
        for table in tables {
            let code = table.get(HEADER..).unwrap_or(&[]);
            let mut pos = 0usize;
            while let Some(rel) = find_either_byte(&code[pos..], DEVICE_OP, METHOD_OP) {
                let at = pos + rel;
                pos = at + 1;
                if code[at] == DEVICE_OP {
                    if code.get(at + 1) == Some(&DEVICE_SUB)
                        && let Some((dev_name, id, body)) = device_at(&code[at..])
                    {
                        match id {
                            0x41D0_0C0C => scratch.devices.push((dev_name, Event::PowerButton)),
                            0x41D0_0C0E => scratch.devices.push((dev_name, Event::SleepButton)),
                            0x41D0_0C0D => scratch.devices.push((dev_name, Event::Lid)),
                            0x41D0_0C09 if !usual => {
                                usual =
                                    has_io_port(body, DATA_PORT) && has_io_port(body, COMMAND_PORT);
                            }
                            _ => {}
                        }
                    }
                } else if let Some((query, body)) = query_at(&code[at..]) {
                    let mut npos = 0usize;
                    while let Some(nrel) = find_byte(&body[npos..], NOTIFY_OP) {
                        let nat = npos + nrel;
                        npos = nat + 1;
                        if let Some((target, value)) = notify_at(&body[nat..]) {
                            record_display_flag(&mut scratch.display_flags, target, value);
                            scratch.notes.push(Notify {
                                query,
                                target,
                                value,
                            });
                        }
                    }
                }
            }
        }
        if !usual {
            return;
        }
        for note in &scratch.notes {
            let device = scratch
                .devices
                .iter()
                .find(|(name, _)| *name == note.target);
            // Only a display has both of these values (0x86 and 0x87).
            let event = match (note.value, device) {
                (0x80, Some((_, event))) => *event,
                (0x86, None) if display_mask(&scratch.display_flags, note.target) == 3 => {
                    Event::Brighter
                }
                (0x87, None) if display_mask(&scratch.display_flags, note.target) == 3 => {
                    Event::Darker
                }
                _ => continue,
            };
            out.push((note.query, event));
        }
    }

    /// The list is empty without a controller at the usual ports.
    pub fn find(tables: &[&[u8]]) -> Self {
        let mut scratch = EventsScratch::new();
        let mut out = Vec::new();
        Self::find_into(tables, &mut scratch, &mut out);
        Self(out)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn of(&self, query: u8) -> Option<Event> {
        self.0
            .iter()
            .find(|(number, _)| *number == query)
            .map(|(_, event)| *event)
    }
}

#[inline]
fn has_io_port(body: &[u8], port: u16) -> bool {
    let [low, high] = port.to_le_bytes();
    let needle = [0x47, 1, low, high, low, high];
    let Some(limit) = body.len().checked_sub(6) else {
        return false;
    };
    let mut pos = 0usize;
    while pos <= limit {
        let Some(rel) = find_byte(&body[pos..=limit], 0x47) else {
            return false;
        };
        let at = pos + rel;
        if body[at..at + 6] == needle {
            return true;
        }
        pos = at + 1;
    }
    false
}

// Returns the name and the body of `Device (NAME) { Name (_HID, EisaId ("PNPxxxx")) .. }`.
fn device_at(code: &[u8]) -> Option<(Name, u32, &[u8])> {
    let code = code.strip_prefix(&DEVICE)?;
    let (len, len_bytes) = package_length(code)?;
    let code = code.get(len_bytes..len)?;
    let (name, used) = name(code)?;
    let body = code.get(used..)?;
    // Small objects can stand before the identity, but no other device.
    let head = body.get(..64).unwrap_or(body);
    let at = head.windows(6).position(|part| part == b"\x08_HID\x0C")?;
    if head[..at].windows(2).any(|part| part == DEVICE) {
        return None;
    }
    let id = body.get(at + 6..at + 10)?;
    Some((name, u32::from_be_bytes(id.try_into().ok()?), body))
}

// Returns the number and the body of `Method (_Qxx)`.
fn query_at(code: &[u8]) -> Option<(u8, &[u8])> {
    let code = code.strip_prefix(&[0x14])?;
    let (len, len_bytes) = package_length(code)?;
    let code = code.get(len_bytes..len)?.strip_prefix(b"_Q")?;
    let digit = |at: usize| char::from(*code.get(at)?).to_digit(16);
    let number = digit(0)? << 4 | digit(1)?;
    // One byte holds the number of the arguments.
    Some((number as u8, code.get(3..)?))
}

fn notify_at(code: &[u8]) -> Option<(Name, u64)> {
    let code = code.strip_prefix(&[0x86])?;
    let (target, used) = name(code)?;
    let (value, _) = integer(code.get(used..)?)?;
    Some((target, value))
}
