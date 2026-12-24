//! The lid of a laptop. The method `_LID` of the firmware returns the register that says whether the lid
//! is open. This module reads only the name of this register and runs no byte code.

use crate::acpi_events::{Event, buttons};
use crate::acpi_fields::{Name, Register, Space, find_block, name};
use crate::acpi_sleep::{HEADER, package_length};

/// The register that is 1 with an open lid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sensor {
    address: u64,
    bit: u8,
}

impl Sensor {
    /// `None`: the firmware computes the answer, or the register is not in the memory.
    pub fn find(tables: &[&[u8]]) -> Option<Self> {
        let code = tables.iter().filter_map(|table| table.get(HEADER..));
        let lids = code.flat_map(buttons).filter(|(_, event, _)| *event == Event::Lid);
        lids.filter_map(|(.., body)| answer_of(body)).find_map(|answer| {
            let block = find_block(tables.iter().copied(), &[&answer])?;
            let Register { bit, bits } = block.register(&answer)?;
            let at = bit as u64 / 8;
            let fits = block.region.space == Space::Memory && bits == 1 && at < block.region.len;
            fits.then_some(Self { address: block.region.start + at, bit: (bit % 8) as u8 })
        })
    }

    pub fn address(self) -> u64 {
        self.address
    }

    pub fn is_open(self, byte: u8) -> bool {
        byte >> self.bit & 1 == 1
    }
}

/// Returns the register that `Method (_LID)` of a device returns.
fn answer_of(device: &[u8]) -> Option<Name> {
    let method = (0..device.len()).find_map(|at| {
        let code = device[at..].strip_prefix(&[0x14])?;
        let (len, used) = package_length(code)?;
        code.get(used..len)?.strip_prefix(b"_LID")
    })?;
    (0..method.len()).find_map(|at| Some(name(method[at..].strip_prefix(&[0xA4])?)?.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Closed,
    Opened,
}

/// Knows what the lid did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lid {
    was_open: bool,
    closed: bool,
}

impl Lid {
    pub const fn new() -> Self {
        Self { was_open: false, closed: false }
    }

    /// `open`: the state from the sensor. A lid that is closed at the start does nothing before it was
    /// open once, so a closed laptop works with another screen.
    pub fn read(&mut self, open: bool) -> Option<Change> {
        self.was_open |= open;
        let closed = !open && self.was_open;
        let before = core::mem::replace(&mut self.closed, closed);
        (before != closed).then_some(if closed { Change::Closed } else { Change::Opened })
    }

    /// An event of a lid without a sensor. The event does not tell the direction. `dark`: the display is
    /// off, so nobody closed the lid just now.
    pub fn event(dark: bool) -> Change {
        if dark { Change::Opened } else { Change::Closed }
    }
}
