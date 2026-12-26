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
        self.fields
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, register)| *register)
    }
}

impl Register {
    /// Reads the value from a copy of the region.
    pub fn read(self, region: &[u8]) -> Option<u64> {
        let end = self.bit.checked_add(self.bits)?;
        if self.bits == 0 || self.bits > 64 || end.div_ceil(8) > region.len() {
            return None;
        }
        let byte_off = self.bit >> 3;
        let bit_off = self.bit & 7;
        let mask = if self.bits == 64 {
            u64::MAX
        } else {
            (1u64 << self.bits) - 1
        };
        let value = if let Some(bytes) = region.get(byte_off..byte_off + 8) {
            let lo = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]) >> bit_off;
            if bit_off + self.bits > 64 {
                lo | (u64::from(region[byte_off + 8]) << (64 - bit_off))
            } else {
                lo
            }
        } else {
            let mut buf = [0u8; 8];
            let tail = region.len() - byte_off;
            let take = tail.min(8);
            buf[..take].copy_from_slice(&region[byte_off..byte_off + take]);
            let lo = u64::from_le_bytes(buf) >> bit_off;
            if bit_off + self.bits > 64 {
                lo | (u64::from(region[byte_off + 8]) << (64 - bit_off))
            } else {
                lo
            }
        };
        Some(value & mask)
    }
}

#[inline]
const fn zero_mask(diff: u64) -> u64 {
    let non_zero = (((diff & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | diff)
        & 0x8080_8080_8080_8080;
    non_zero ^ 0x8080_8080_8080_8080
}

#[inline]
pub(crate) fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let broadcast = u64::from(needle).wrapping_mul(0x0101_0101_0101_0101);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let word = u64::from_le_bytes(*chunk);
        let hit = zero_mask(word ^ broadcast);
        if hit != 0 {
            return Some(idx * 8 + (hit.trailing_zeros() as usize >> 3));
        }
    }
    rem.iter()
        .position(|&b| b == needle)
        .map(|i| chunks.len() * 8 + i)
}

#[inline]
pub(crate) fn find_either_byte(bytes: &[u8], a: u8, b: u8) -> Option<usize> {
    let ba = u64::from(a).wrapping_mul(0x0101_0101_0101_0101);
    let bb = u64::from(b).wrapping_mul(0x0101_0101_0101_0101);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let word = u64::from_le_bytes(*chunk);
        let hit = zero_mask(word ^ ba) | zero_mask(word ^ bb);
        if hit != 0 {
            return Some(idx * 8 + (hit.trailing_zeros() as usize >> 3));
        }
    }
    rem.iter()
        .position(|&x| x == a || x == b)
        .map(|i| chunks.len() * 8 + i)
}

#[inline]
pub(crate) fn rfind_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let broadcast = u64::from(needle).wrapping_mul(0x0101_0101_0101_0101);
    let mut end = bytes.len();
    let tail_len = end & 7;
    if tail_len > 0 {
        let base = end - tail_len;
        if let Some(pos) = bytes[base..end].iter().rposition(|&b| b == needle) {
            return Some(base + pos);
        }
        end = base;
    }
    while end >= 8 {
        end -= 8;
        let word = u64::from_le_bytes([
            bytes[end],
            bytes[end + 1],
            bytes[end + 2],
            bytes[end + 3],
            bytes[end + 4],
            bytes[end + 5],
            bytes[end + 6],
            bytes[end + 7],
        ]);
        let hit = zero_mask(word ^ broadcast);
        if hit != 0 {
            return Some(end + ((63 - hit.leading_zeros() as usize) >> 3));
        }
    }
    None
}

fn find_matching_block<'a>(
    tables: impl IntoIterator<Item = &'a [u8]>,
    names: &[&Name],
) -> Option<(&'a [u8], usize, Region)> {
    let all_within_64 = names.len() <= 64;
    let target_mask = if names.len() >= 64 {
        u64::MAX
    } else {
        (1u64 << names.len()) - 1
    };
    tables.into_iter().find_map(|table| {
        let code = table.get(HEADER..)?;
        let mut scan = 0usize;
        while let Some(rel) = find_byte(&code[scan..], EXTENDED) {
            let at = scan + rel;
            scan = at + 1;
            if code.get(at + 1) != Some(&FIELD) {
                continue;
            }
            if all_within_64 {
                let mut mask = 0u64;
                let Some(region_name) = visit_raw_fields(&code[at..], |field_name, _| {
                    for (idx, wanted) in names.iter().enumerate() {
                        if field_name == **wanted {
                            mask |= 1u64 << idx;
                        }
                    }
                }) else {
                    continue;
                };
                if mask != target_mask {
                    continue;
                }
                if let Some(region) = find_prev_region(code, at, &region_name) {
                    return Some((code, at, region));
                }
            } else {
                let mut collected = Vec::new();
                let Some(region_name) = visit_raw_fields(&code[at..], |field_name, reg| {
                    collected.push((field_name, reg))
                }) else {
                    continue;
                };
                if names
                    .iter()
                    .all(|wanted| collected.iter().any(|(f, _)| f == *wanted))
                    && let Some(region) = find_prev_region(code, at, &region_name)
                {
                    return Some((code, at, region));
                }
            }
        }
        None
    })
}

fn find_prev_region(code: &[u8], before: usize, wanted: &Name) -> Option<Region> {
    let mut end = before;
    while let Some(at) = rfind_byte(&code[..end], EXTENDED) {
        if code.get(at + 1) == Some(&REGION)
            && let Some(region) = region_at(&code[at..], wanted)
        {
            return Some(region);
        }
        end = at;
    }
    None
}

/// Visits the fields of the first matching block without allocating a field table `Vec`.
pub fn visit_block_fields<'a>(
    tables: impl IntoIterator<Item = &'a [u8]>,
    names: &[&Name],
    f: impl FnMut(Name, Register),
) -> Option<Region> {
    let (code, at, region) = find_matching_block(tables, names)?;
    visit_raw_fields(&code[at..], f)?;
    Some(region)
}

/// Populates `out` (after clearing it) with all fields of the matching block, reusing `out`.
pub fn find_block_into<'a>(
    tables: impl IntoIterator<Item = &'a [u8]>,
    names: &[&Name],
    out: &mut Vec<(Name, Register)>,
) -> Option<Region> {
    out.clear();
    visit_block_fields(tables, names, |name, reg| out.push((name, reg)))
}

/// Finds the block of registers that has all these names.
pub fn find_block<'a>(
    tables: impl IntoIterator<Item = &'a [u8]>,
    names: &[&Name],
) -> Option<Block> {
    let mut fields = Vec::new();
    let region = find_block_into(tables, names, &mut fields)?;
    Some(Block { region, fields })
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

// Streams the fields of a `Field` AML node through `visit`, returning its region name if valid.
fn visit_raw_fields(code: &[u8], mut visit: impl FnMut(Name, Register)) -> Option<Name> {
    let code = code.strip_prefix(&[EXTENDED, FIELD])?;
    let (len, len_bytes) = package_length(code)?;
    let code = code.get(len_bytes..len)?;
    let (region, len) = name(code)?;
    // One byte holds the kind of access.
    let mut rest = code.get(len + 1..)?;
    let mut bit = 0usize;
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
                visit(name, Register { bit, bits });
                bit = bit.checked_add(bits)?;
                4 + len
            }
        };
        rest = rest.get(used..)?;
    }
    Some(region)
}

// Returns the last part of a name with its path, and the number of its bytes.
pub(crate) fn name(code: &[u8]) -> Option<(Name, usize)> {
    let path = code
        .iter()
        .take_while(|byte| matches!(byte, b'\\' | b'^'))
        .count();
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
    (letter(name[0])
        && name
            .iter()
            .all(|byte| letter(*byte) || byte.is_ascii_digit()))
    .then_some(name)
}
