//! Finds the registers of a computer by the names in the byte code of its firmware.
//!
//! `OperationRegion (RAM, SystemMemory, 0xFE500100, 0x0400)` and `Field (RAM) { ADP, 1, .. }` are
//! data in the DSDT and in the SSDTs. This module reads only this data and runs no byte code. So the
//! place of a register comes from the firmware of this computer and not from a list of models.

use alloc::vec::Vec;

use crate::acpi_sleep::{HEADER, integer, package_length};

const EXTENDED: u8 = 0x5B;
const REGION: u8 = 0x80;
const FIELD: u8 = 0x81;

pub type Name = [u8; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Memory,
    Io,
    PciConfig,
    Controller,
    Other(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub space: Space,
    pub start: u64,
    pub len: u64,
}

/// A place from the start of its region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register {
    pub bit: usize,
    pub bits: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub region: Region,
    fields: Vec<(Name, Register)>,
}

impl Block {
    pub fn register(&self, name: &Name) -> Option<Register> {
        self.fields.iter().find(|(field, _)| field == name).map(|(_, register)| *register)
    }
}

impl Register {
    /// Reads the value from a copy of the region.
    pub fn read(self, region: &[u8]) -> Option<u64> {
        let end = self.bit.checked_add(self.bits)?;
        if self.bits == 0 || self.bits > 64 || end > region.len() * 8 {
            return None;
        }
        let bit = |at: usize| u64::from(region[at / 8] >> (at % 8) & 1);
        Some((0..self.bits).fold(0, |value, i| value | bit(self.bit + i) << i))
    }
}

/// Finds the block of registers that has all these names.
pub fn find_block<'a>(tables: impl IntoIterator<Item = &'a [u8]>, names: &[&Name]) -> Option<Block> {
    tables.into_iter().find_map(|table| {
        let code = table.get(HEADER..)?;
        (0..code.len()).find_map(|at| {
            let (name, fields) = fields_at(&code[at..])?;
            let has = |name: &Name| fields.iter().any(|(field, _)| field == name);
            if !names.iter().all(|name| has(name)) {
                return None;
            }
            // Two devices can use the same name. The region stands before its fields.
            let region = (0..at).rev().find_map(|at| region_at(&code[at..], &name))?;
            Some(Block { region, fields })
        })
    })
}

fn region_at(code: &[u8], wanted: &Name) -> Option<Region> {
    let code = code.strip_prefix(&[EXTENDED, REGION])?;
    let (name, len) = name(code)?;
    if name != *wanted {
        return None;
    }
    let (&space, code) = code.get(len..)?.split_first()?;
    let (start, len) = integer(code)?;
    let (len, _) = integer(code.get(len..)?)?;
    let space = match space {
        0 => Space::Memory,
        1 => Space::Io,
        2 => Space::PciConfig,
        3 => Space::Controller,
        other => Space::Other(other),
    };
    Some(Region { space, start, len })
}

/// Returns the name of the region and the registers.
fn fields_at(code: &[u8]) -> Option<(Name, Vec<(Name, Register)>)> {
    let code = code.strip_prefix(&[EXTENDED, FIELD])?;
    let (len, len_bytes) = package_length(code)?;
    let code = code.get(len_bytes..len)?;
    let (region, len) = name(code)?;
    // One byte holds the kind of access.
    let mut rest = code.get(len + 1..)?;
    let (mut fields, mut bit) = (Vec::new(), 0usize);
    while let Some(&first) = rest.first() {
        let used = match first {
            // A gap.
            0x00 => {
                let (bits, len) = package_length(rest.get(1..)?)?;
                bit = bit.checked_add(bits)?;
                1 + len
            }
            0x01 => 3,
            0x03 => 4,
            // The connection of a serial bus. No register follows a known rule after it.
            0x02 => return None,
            _ => {
                let name = segment(rest)?;
                let (bits, len) = package_length(rest.get(4..)?)?;
                fields.push((name, Register { bit, bits }));
                bit = bit.checked_add(bits)?;
                4 + len
            }
        };
        rest = rest.get(used..)?;
    }
    Some((region, fields))
}

/// Returns the last part of a name with its path, and the number of its bytes.
pub(crate) fn name(code: &[u8]) -> Option<(Name, usize)> {
    let path = code.iter().take_while(|byte| matches!(byte, b'\\' | b'^')).count();
    let (skip, parts) = match *code.get(path)? {
        0x2E => (1, 2),
        0x2F => (2, usize::from(*code.get(path + 1)?)),
        _ => (0, 1),
    };
    let last = path + skip + 4 * parts.checked_sub(1)?;
    Some((segment(code.get(last..)?)?, last + 4))
}

fn segment(code: &[u8]) -> Option<Name> {
    let name: Name = code.get(..4)?.try_into().ok()?;
    let letter = |byte: u8| byte.is_ascii_uppercase() || byte == b'_';
    (letter(name[0]) && name.iter().all(|byte| letter(*byte) || byte.is_ascii_digit())).then_some(name)
}
