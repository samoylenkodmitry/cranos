#![forbid(unsafe_code)]
//! A check of the memory that nobody uses. [`check`] writes patterns into a free block and reads them
//! back. [`Round`] goes over the memory of the computer one time.

use alloc::string::String;
use alloc::vec::Vec;

use crate::notices::push_u64_dec;
use cranos_boot_info::bad_memory::{Added, BadPages, PAGE};

/// The largest block of one job. A guest gets its memory in the same blocks.
pub const BLOCK: u64 = 2 << 20;
/// A block with less memory is too small. The memory controller could answer from its queue of writes.
pub const MIN_BLOCK: u64 = 64 << 10;
/// The work between two looks at the stop signal.
pub const STEP: u64 = 16 << 10;
const PASSES: u32 = 4;
const MORE_PASSES: u32 = 32;
const TRIES: u8 = 8;

const PAGES: usize = (BLOCK / PAGE) as usize;
const PAGE_SHIFT: u32 = PAGE.trailing_zeros();

/// The memory under test. A write goes past the cache of the processor. A read after [`Self::settle`]
/// takes its answer from the memory module.
pub trait Memory {
    fn write(&mut self, address: u64, value: u64);
    fn settle(&mut self);
    fn read(&mut self, address: u64) -> u64;
}

fn pattern(address: u64, pass: u32) -> u64 {
    let value = if pass & 2 == 0 {
        0x5555_aaaa_5555_aaaa
    } else {
        address.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    };
    if pass & 1 == 0 { value } else { !value }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wrong {
    pub address: u64,
    pub wrote: u64,
    pub read: u64,
}

/// What a check found in one block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    start: u64,
    passes: [u8; PAGES],
    pub first: Option<Wrong>,
}

impl Found {
    fn pages(&self, wrong: impl Fn(u8) -> bool) -> impl Iterator<Item = u64> {
        let start = self.start;
        self.passes
            .into_iter()
            .enumerate()
            .filter(move |&(_, passes)| wrong(passes))
            .map(move |(index, _)| start + index as u64 * PAGE)
    }

    /// The pages that failed in two or more passes.
    pub fn bad(&self) -> impl Iterator<Item = u64> {
        self.pages(|passes| passes > 1)
    }

    /// The pages with one wrong pass. A device that writes into free memory has the same effect, so
    /// they are out of use only until the next start.
    pub fn doubtful(&self) -> impl Iterator<Item = u64> {
        self.pages(|passes| passes == 1)
    }
}

/// Checks the pages from `start` to `end`, at most one [`BLOCK`]. `go_on` runs before each [`STEP`].
/// With its first `false` the check ends and gives no result. It does not touch the memory after that.
pub fn check(
    memory: &mut impl Memory,
    start: u64,
    end: u64,
    mut go_on: impl FnMut() -> bool,
) -> Option<Found> {
    debug_assert!(start.is_multiple_of(PAGE) && end.is_multiple_of(PAGE) && end - start <= BLOCK);
    let mut found = Found {
        start,
        passes: [0; PAGES],
        first: None,
    };
    let steps = || {
        (start..end)
            .step_by(STEP as usize)
            .map(|from| (from, end.min(from + STEP)))
    };
    let words = |(from, to): (u64, u64)| (from..to).step_by(8);
    let mut pass = 0;
    while pass < PASSES || (found.first.is_some() && pass < PASSES + MORE_PASSES) {
        for step in steps() {
            if !go_on() {
                return None;
            }
            for address in words(step) {
                memory.write(address, pattern(address, pass));
            }
        }
        memory.settle();
        for step in steps() {
            if !go_on() {
                return None;
            }
            for page in (step.0..step.1).step_by(PAGE as usize) {
                let mut wrong = false;
                for address in words((page, step.1.min(page + PAGE))) {
                    let (wrote, read) = (pattern(address, pass), memory.read(address));
                    if read != wrote {
                        wrong = true;
                        found.first.get_or_insert(Wrong {
                            address,
                            wrote,
                            read,
                        });
                    }
                }
                found.passes[((page - start) >> PAGE_SHIFT) as usize] += u8::from(wrong);
            }
        }
        pass += 1;
    }
    Some(found)
}

/// Memory with one owner. `guests` tells the memory of the guests and models from the memory of the
/// desktop. Its next block comes from the upper end, so the round starts there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub start: u64,
    pub end: u64,
    pub guests: bool,
}

/// One round over the free memory of the computer.
#[derive(Clone, Debug, Default)]
pub struct Round {
    areas: Vec<Area>,
    area: usize,
    behind: u64,
    tries: u8,
    checked: u64,
}

impl Round {
    pub fn new(areas: Vec<Area>) -> Self {
        Self {
            areas,
            ..Self::default()
        }
    }

    pub fn total(&self) -> u64 {
        self.areas.iter().map(|area| area.end - area.start).sum()
    }

    pub fn checked(&self) -> u64 {
        self.checked
    }

    /// The addresses of the next block. Its memory can be in use.
    pub fn next(&self) -> Option<(u64, u64)> {
        let area = self.areas.get(self.area)?;
        Some(if area.guests {
            let end = area.end - self.behind;
            (area.start.max((end - 1) / BLOCK * BLOCK), end)
        } else {
            let start = area.start + self.behind;
            (start, area.end.min((start / BLOCK + 1) * BLOCK))
        })
    }

    /// The round goes on after the block. `part` was free and is checked now.
    pub fn done(&mut self, part: Option<(u64, u64)>) {
        let Some((start, end)) = self.next() else {
            return;
        };
        let area = self.areas[self.area];
        self.tries = 0;
        self.checked += part.map_or(0, |(from, to)| to - from);
        self.behind = match part {
            // The rest of the block can hold more free memory.
            Some((_, to)) if !area.guests => to - area.start,
            _ => self.behind + end - start,
        };
        if self.behind >= area.end - area.start {
            self.area += 1;
            self.behind = 0;
        }
    }

    /// The check of the block had to stop.
    pub fn stopped(&mut self) {
        self.tries += 1;
        if self.tries >= TRIES {
            self.done(None);
        }
    }
}

const NOT_CHECKED: &str = "CranOS does not check memory in use.";

/// The page Diagnostics and the interface for other computers show this.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub checked: u64,
    pub total: u64,
    pub runs: bool,
    /// The addresses of the bad pages, the first ones in the order of the list.
    pub bad: Vec<u64>,
    pub bad_pages: u32,
    /// The bad pages that somebody still uses. A page that CranOS never gets does not count.
    pub in_use: u32,
}

const SHOWN: usize = 8;

/// The notice for a new bad page. A program could have used the memory before.
pub const NOTICE: &str = "Part of the memory of this computer is faulty. CranOS does not use this part. \
Files saved while this memory was in use can be damaged. Test the memory modules.";
/// The notice when a bad page is in use now. The firmware can take a page of the list before the loader.
pub const NOTICE_IN_USE: &str = "Part of the memory of this computer is faulty. The firmware or CranOS still \
uses this part. Files can be damaged. Test the memory modules.";

/// Tells the person about each bad page one time. Diagnostics shows the state all the time.
#[derive(Clone, Debug)]
pub struct Notices {
    /// The pages that a notice named as in use. A file keeps them for the next start.
    pub in_use: BadPages,
    said: Option<&'static str>,
}

impl Notices {
    pub fn new(in_use: BadPages) -> Self {
        Self { in_use, said: None }
    }

    /// A new round can say each notice again.
    pub fn next_round(&mut self) {
        self.said = None;
    }

    /// The notice for the present state. `new` tells that a page joined the list of bad pages.
    pub fn next(&mut self, new: bool, in_use: &[u64]) -> Option<&'static str> {
        let newly_used = in_use
            .iter()
            .filter(|&&page| self.in_use.add(page) == Added::New)
            .count()
            > 0;
        let notice = match (newly_used, new) {
            (true, _) => NOTICE_IN_USE,
            // The notice about a page in use says more.
            (false, true) if self.said.is_none() => NOTICE,
            _ => return None,
        };
        (self.said.replace(notice) != Some(notice)).then_some(notice)
    }
}

fn push_hex_prefixed_u64(out: &mut String, mut val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut len = 0usize;
    while val != 0 {
        buf[len] = HEX[(val & 0xF) as usize];
        val >>= 4;
        len += 1;
    }
    for &b in buf[..len].iter().rev() {
        out.push(b as char);
    }
}

fn write_gib(bytes: u64, out: &mut String) {
    let tenths = (bytes >> 20) * 10 / 1024;
    push_u64_dec(out, tenths / 10);
    out.push('.');
    push_u64_dec(out, tenths % 10);
}

impl Report {
    pub fn new(round: &Round, runs: bool, bad: &BadPages, in_use: u32) -> Self {
        let cap = (bad.pages() as usize).min(SHOWN);
        let mut list = Vec::with_capacity(cap);
        for range in bad.ranges() {
            for addr in (range.start()..range.end()).step_by(PAGE as usize) {
                if list.len() >= SHOWN {
                    break;
                }
                list.push(addr);
            }
            if list.len() >= SHOWN {
                break;
            }
        }
        Self {
            checked: round.checked(),
            total: round.total(),
            runs,
            bad: list,
            bad_pages: bad.pages(),
            in_use,
        }
    }

    /// Writes the single-line summary directly into `out`, reusing existing capacity.
    pub fn write_line_into(&self, out: &mut String) {
        out.clear();
        out.reserve(48);
        out.push_str("Memory: checked ");
        write_gib(self.checked, out);
        out.push_str(" of ");
        write_gib(self.total, out);
        out.push_str(" GiB, ");
        match self.bad_pages {
            0 => out.push_str("no bad page"),
            1 => out.push_str("1 bad page"),
            many => {
                push_u64_dec(out, u64::from(many));
                out.push_str(" bad pages");
            }
        }
    }

    /// One line for a person.
    pub fn line(&self) -> String {
        let mut out = String::with_capacity(48);
        self.write_line_into(&mut out);
        out
    }

    /// Writes detailed bad-page status directly into `out`, reusing existing capacity.
    pub fn write_detail_into(&self, out: &mut String) {
        out.clear();
        out.reserve(160);
        match (self.bad_pages, self.in_use) {
            (0, _) => {
                out.push_str("CranOS checks the free memory once after each start. ");
                out.push_str(NOT_CHECKED);
                return;
            }
            (_, 0) => out.push_str("CranOS does not use the bad memory."),
            (1, _) => out.push_str("The firmware or CranOS still uses this page."),
            (_, some) => {
                out.push_str("The firmware or CranOS still uses ");
                push_u64_dec(out, u64::from(some));
                out.push_str(" of these pages.");
            }
        }
        out.push_str(" Test the memory modules. ");
        self.write_addresses_into(out);
        out.push_str(". ");
        out.push_str(NOT_CHECKED);
    }

    /// The state of the bad pages and what the person can do.
    pub fn detail(&self) -> String {
        let mut out = String::with_capacity(160);
        self.write_detail_into(&mut out);
        out
    }

    fn write_addresses_into(&self, text: &mut String) {
        for (idx, &address) in self.bad.iter().enumerate() {
            text.push_str(if idx == 0 { "Address " } else { ", " });
            push_hex_prefixed_u64(text, address);
        }
        if self.bad_pages as usize > self.bad.len() {
            text.push_str(" and more");
        }
    }

    /// Writes diagnostics JSON directly into `out`, reusing existing capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(96 + self.bad.len() * 14);
        out.push_str("{\"state\":\"");
        out.push_str(if self.runs { "runs" } else { "done" });
        out.push_str("\",\"checked_mib\":");
        push_u64_dec(out, self.checked >> 20);
        out.push_str(",\"total_mib\":");
        push_u64_dec(out, self.total >> 20);
        out.push_str(",\"bad_pages\":");
        push_u64_dec(out, u64::from(self.bad_pages));
        out.push_str(",\"in_use\":");
        push_u64_dec(out, u64::from(self.in_use));
        out.push_str(",\"bad\":[");
        for (idx, &address) in self.bad.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            push_hex_prefixed_u64(out, address);
            out.push('"');
        }
        out.push_str("]}");
    }

    pub fn json(&self) -> String {
        let mut out = String::with_capacity(96 + self.bad.len() * 14);
        self.write_json_into(&mut out);
        out
    }
}
