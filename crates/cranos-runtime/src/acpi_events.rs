//! What an event of the embedded controller means. The controller reports a number. The firmware has
//! one method `_Qxx` for each number, and the method tells a device about it with `Notify`. This module
//! reads only these methods and the identity of the devices. It runs no byte code.

use alloc::vec::Vec;

use crate::acpi_fields::{Name, name};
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

const DEVICE: [u8; 2] = [0x5B, 0x82];

struct Notify {
    query: u8,
    target: Name,
    value: u64,
}

impl Events {
    /// The list is empty without a controller at the usual ports.
    pub fn find(tables: &[&[u8]]) -> Self {
        let (mut devices, mut notes, mut usual) = (Vec::new(), Vec::new(), false);
        for table in tables {
            let code = table.get(HEADER..).unwrap_or(&[]);
            devices.extend(buttons(code));
            for at in 0..code.len() {
                usual |= controller_at(&code[at..]);
                if let Some((query, body)) = query_at(&code[at..]) {
                    notes.extend((0..body.len()).filter_map(|at| notify_at(&body[at..])).map(
                        |(target, value)| Notify { query, target, value },
                    ));
                }
            }
        }
        let mut found = Vec::new();
        for note in notes.iter().filter(|_| usual) {
            let device = devices.iter().find(|(name, ..)| *name == note.target);
            // Only a display has both of these values.
            let shows = |value| notes.iter().any(|other| other.target == note.target && other.value == value);
            let event = match (note.value, device) {
                (0x80, Some((_, event, _))) => *event,
                (0x86, None) if shows(0x87) => Event::Brighter,
                (0x87, None) if shows(0x86) => Event::Darker,
                _ => continue,
            };
            found.push((note.query, event));
        }
        Self(found)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn of(&self, query: u8) -> Option<Event> {
        self.0.iter().find(|(number, _)| *number == query).map(|(_, event)| *event)
    }
}

/// Returns the name and the body of `Device (NAME) { Name (_HID, EisaId ("PNPxxxx")) .. }`.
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

/// Returns the name, the event and the body of each button in the code of a table.
pub(crate) fn buttons(code: &[u8]) -> impl Iterator<Item = (Name, Event, &[u8])> {
    (0..code.len()).filter_map(|at| button_at(&code[at..]))
}

fn button_at(code: &[u8]) -> Option<(Name, Event, &[u8])> {
    let (name, id, body) = device_at(code)?;
    let event = match id {
        0x41D0_0C0C => Event::PowerButton,
        0x41D0_0C0E => Event::SleepButton,
        0x41D0_0C0D => Event::Lid,
        _ => return None,
    };
    Some((name, event, body))
}

fn controller_at(code: &[u8]) -> bool {
    const CONTROLLER: u32 = 0x41D0_0C09;
    let has = |body: &[u8], port: u16| {
        let [low, high] = port.to_le_bytes();
        body.windows(6).any(|part| part == [0x47, 1, low, high, low, high])
    };
    device_at(code)
        .is_some_and(|(_, id, body)| id == CONTROLLER && has(body, DATA_PORT) && has(body, COMMAND_PORT))
}

/// Returns the number and the body of `Method (_Qxx)`.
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
