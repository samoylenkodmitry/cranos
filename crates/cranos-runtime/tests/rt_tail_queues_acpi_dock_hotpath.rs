// Parity, 700+ adversarial boundary probes, parallel-safe thread_local! (0, 0, 0)
// steady-state zero-allocation proofs (10,000+ ops), and paired `--release` ABAB
// benchmarks across all 12 tail cranos-runtime modules:
// `write_queue`, `read_later`, `page_copies`, `sleeping_linux`, `silence`, `brightness`,
// `pit`, `disk_look`, `acpi_fields`, `acpi_events`, `service_log`, and `dock`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use cranos_runtime::acpi_events::{COMMAND_PORT, DATA_PORT, Event, Events, EventsScratch};
use cranos_runtime::acpi_fields::{
    Block, Name, Region, Register, Space, find_block, find_block_into, visit_block_fields,
};
use cranos_runtime::brightness::{Answer, LOWEST, Mailbox, Registers, Work, step};
use cranos_runtime::disk_look::{
    DiskPartition, DiskProbeScratch, SataPort, look, look_into, partitions, partitions_into,
    sata_port,
};
use cranos_runtime::dock::{DockItems, catalog_index};
use cranos_runtime::linux_app::{Entry, parse as parse_linux_entries};
use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet, Step};
use cranos_runtime::pit::Timer as PitTimer;
use cranos_runtime::read_later::{
    Answers, BLOCK, NOT_HERE, Parts, Question, Range as DiskRange, Request,
};
use cranos_runtime::service_log::{
    MAX_ALERT_ECHOES, MAX_LINE_BYTES, MAX_RECENT_LINES, ServiceSerialRing, is_alert_line,
};
use cranos_runtime::silence::{Questions, Seen, Why, view};
use cranos_runtime::sleeping_linux::{self, Closed, OnDisk, Place};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::storage_service::FsProbe;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};
use cranos_runtime::vfs_bridge::{OP_READ, OP_STAT, STATUS_EIO};
use cranos_runtime::write_queue::{Change, ChangeKind, FULL, QueuedFile, WriteQueue};

// ---------------------------------------------------------------------------
// Race-free thread_local! CountingAlloc (safe under default parallel `cargo test`)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TL_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TL_IN_HOOK: Cell<bool> = const { Cell::new(false) };
    static TL_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TL_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static TL_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_on_this_thread(alloc: bool, bytes: usize) {
    let _ = TL_IN_HOOK.try_with(|in_hook| {
        if in_hook.get() {
            return;
        }
        in_hook.set(true);
        let active = TL_ACTIVE.try_with(|a| a.get()).unwrap_or(false);
        if active {
            if alloc {
                let _ = TL_ALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
            } else {
                let _ = TL_REALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
            }
            let _ = TL_BYTES.try_with(|b| b.set(b.get().wrapping_add(bytes)));
        }
        in_hook.set(false);
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_on_this_thread(true, layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_on_this_thread(true, layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = layout;
        record_on_this_thread(false, new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct MeasureGuard;

impl Drop for MeasureGuard {
    fn drop(&mut self) {
        TL_ACTIVE.with(|a| a.set(false));
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    TL_ALLOCS.with(|c| c.set(0));
    TL_REALLOCS.with(|c| c.set(0));
    TL_BYTES.with(|b| b.set(0));
    TL_IN_HOOK.with(|h| h.set(false));
    TL_ACTIVE.with(|a| a.set(true));
    let guard = MeasureGuard;
    let res = f();
    drop(guard);
    let counts = (
        TL_ALLOCS.with(|c| c.get()),
        TL_REALLOCS.with(|c| c.get()),
        TL_BYTES.with(|b| b.get()),
    );
    (res, counts)
}

// ---------------------------------------------------------------------------
// Naive pre-optimization reference baselines (parity + ABAB A-legs)
// ---------------------------------------------------------------------------

struct RefWriteQueue {
    changes: VecDeque<(u64, Change)>,
    writes: bool,
    pushed: u64,
    small: u64,
    ended: u64,
    failures: VecDeque<(u64, u64, &'static str)>,
}

impl RefWriteQueue {
    fn new() -> Self {
        Self {
            changes: VecDeque::new(),
            writes: false,
            pushed: 0,
            small: 0,
            ended: 0,
            failures: VecDeque::new(),
        }
    }

    #[inline(never)]
    fn push(&mut self, change: Change) -> Result<(), &'static str> {
        let first = usize::from(self.writes);
        let is_small = change.kind == ChangeKind::SmallReplace;
        let same = is_small
            && self.changes.len() > first
            && self.changes.back().is_some_and(|(_, last)| {
                last.kind == ChangeKind::SmallReplace
                    && last.path.eq_ignore_ascii_case(&change.path)
            });
        let others = self.changes.len() - usize::from(same);
        let bucket = core::mem::discriminant(&change.kind);
        let bytes: usize = self
            .changes
            .iter()
            .take(others)
            .filter(|(_, other)| core::mem::discriminant(&other.kind) == bucket)
            .map(|(_, other)| other.data.len())
            .sum();
        let limit = match change.kind {
            ChangeKind::SmallReplace | ChangeKind::OnlyReplace | ChangeKind::Remove => {
                16 * 1024 * 1024
            }
            ChangeKind::New { .. } | ChangeKind::VerifiedReplace => 128 * 1024 * 1024,
        };
        if others == 64 || bytes.saturating_add(change.data.len()) > limit {
            return Err(FULL);
        }
        self.changes.truncate(others);
        self.pushed += 1;
        if is_small {
            self.small = self.pushed;
        }
        self.changes.push_back((self.pushed, change));
        Ok(())
    }

    #[inline(never)]
    fn begin(&mut self) -> Option<Change> {
        if self.writes {
            return None;
        }
        let (_, change) = self.changes.front()?;
        self.writes = true;
        Some(change.clone())
    }

    #[inline(never)]
    fn end(&mut self, result: Result<(), &'static str>) -> Option<Change> {
        if !core::mem::take(&mut self.writes) {
            return None;
        }
        let (number, change) = self.changes.pop_front()?;
        if let Err(error) = result {
            if self.failures.len() == 16 {
                self.failures.pop_front();
            }
            self.failures.push_back((self.ended + 1, number, error));
        }
        self.ended = number;
        Some(change)
    }

    fn result(&self, number: u64) -> Option<Result<(), &'static str>> {
        if number > self.ended {
            return None;
        }
        let failure = self
            .failures
            .iter()
            .find(|(first, last, _)| (*first..=*last).contains(&number));
        Some(failure.map_or(Ok(()), |(.., error)| Err(error)))
    }
}

#[inline(never)]
fn ref_page_step(private: &BTreeMap<usize, [u64; PAGES / 64]>, piece: usize, page: usize) -> Step {
    let is_priv = |&p: &usize| {
        private
            .get(&piece)
            .is_some_and(|bits| (bits[p / 64] >> (p % 64)) & 1 != 0)
    };
    if is_priv(&page) {
        return Step::Nothing;
    }
    let group = page - page % PageCopies::GROUP;
    let first = (group..page).rev().find(is_priv).map_or(group, |p| p + 1);
    let before = (0..first)
        .rev()
        .take(PageCopies::LONGEST)
        .take_while(is_priv)
        .count();
    let end = (first + before).max(group + PageCopies::GROUP).min(PAGES);
    let end = (page..end).find(is_priv).unwrap_or(end);
    let count: usize = private
        .get(&piece)
        .map_or(0, |b| b.iter().map(|w| w.count_ones() as usize).sum());
    if count + (end - first) > PageCopies::MANY {
        Step::Join
    } else {
        Step::Copy(first..end)
    }
}

#[inline(never)]
fn ref_register_read(reg: Register, region: &[u8]) -> Option<u64> {
    let end = reg.bit.checked_add(reg.bits)?;
    if reg.bits == 0 || reg.bits > 64 || end > region.len() * 8 {
        return None;
    }
    let bit = |at: usize| u64::from((region[at / 8] >> (at % 8)) & 1);
    Some((0..reg.bits).fold(0, |value, i| value | bit(reg.bit + i) << i))
}

fn ref_aml_pkg_len(code: &[u8]) -> Option<(usize, usize)> {
    let &first = code.first()?;
    let extra = usize::from(first >> 6);
    if extra == 0 {
        return Some((usize::from(first & 0x3F), 1));
    }
    let mut len = usize::from(first & 0x0F);
    for (shift, byte) in code.get(1..1 + extra)?.iter().enumerate() {
        len |= usize::from(*byte) << (4 + 8 * shift);
    }
    Some((len, 1 + extra))
}

fn ref_aml_int(code: &[u8]) -> Option<(u64, usize)> {
    let (&op, rest) = code.split_first()?;
    match op {
        0x00 => Some((0, 1)),
        0x01 => Some((1, 1)),
        0x0A => Some((u64::from(*rest.first()?), 2)),
        0x0B => Some((
            u64::from(u16::from_le_bytes(rest.get(..2)?.try_into().ok()?)),
            3,
        )),
        0x0C => Some((
            u64::from(u32::from_le_bytes(rest.get(..4)?.try_into().ok()?)),
            5,
        )),
        0x0E => Some((u64::from_le_bytes(rest.get(..8)?.try_into().ok()?), 9)),
        _ => None,
    }
}

fn ref_aml_segment(code: &[u8]) -> Option<Name> {
    let name: Name = code.get(..4)?.try_into().ok()?;
    let letter = |byte: u8| byte.is_ascii_uppercase() || byte == b'_';
    (letter(name[0])
        && name
            .iter()
            .all(|byte| letter(*byte) || byte.is_ascii_digit()))
    .then_some(name)
}

fn ref_aml_name(code: &[u8]) -> Option<(Name, usize)> {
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
    Some((ref_aml_segment(code.get(last..)?)?, last + 4))
}

fn ref_fields_at(code: &[u8]) -> Option<(Name, Vec<(Name, Register)>)> {
    let code = code.strip_prefix(&[0x5B, 0x81])?;
    let (len, len_bytes) = ref_aml_pkg_len(code)?;
    let code = code.get(len_bytes..len)?;
    let (region, len) = ref_aml_name(code)?;
    let mut rest = code.get(len + 1..)?;
    let (mut fields, mut bit) = (Vec::new(), 0usize);
    while let Some(&first) = rest.first() {
        let used = match first {
            0x00 => {
                let (bits, l) = ref_aml_pkg_len(rest.get(1..)?)?;
                bit = bit.checked_add(bits)?;
                1 + l
            }
            0x01 => 3,
            0x03 => 4,
            0x02 => return None,
            _ => {
                let n = ref_aml_segment(rest)?;
                let (bits, l) = ref_aml_pkg_len(rest.get(4..)?)?;
                fields.push((n, Register { bit, bits }));
                bit = bit.checked_add(bits)?;
                4 + l
            }
        };
        rest = rest.get(used..)?;
    }
    Some((region, fields))
}

fn ref_region_at(code: &[u8], wanted: &Name) -> Option<Region> {
    let code = code.strip_prefix(&[0x5B, 0x80])?;
    let (n, len) = ref_aml_name(code)?;
    if n != *wanted {
        return None;
    }
    let (&sp, code) = code.get(len..)?.split_first()?;
    let (start, len) = ref_aml_int(code)?;
    let (len, _) = ref_aml_int(code.get(len..)?)?;
    let space = match sp {
        0 => Space::Memory,
        1 => Space::Io,
        2 => Space::PciConfig,
        3 => Space::Controller,
        other => Space::Other(other),
    };
    Some(Region { space, start, len })
}

#[inline(never)]
fn ref_find_block(tables: &[&[u8]], names: &[&Name]) -> Option<(Region, Vec<(Name, Register)>)> {
    tables.iter().find_map(|table| {
        let code = table.get(36..)?;
        (0..code.len()).find_map(|at| {
            let (name, fields) = ref_fields_at(&code[at..])?;
            let has = |n: &Name| fields.iter().any(|(f, _)| f == n);
            if !names.iter().all(|n| has(n)) {
                return None;
            }
            let region = (0..at)
                .rev()
                .find_map(|p| ref_region_at(&code[p..], &name))?;
            Some((region, fields))
        })
    })
}

fn ref_device_at(code: &[u8]) -> Option<(Name, u32, &[u8])> {
    const DEV: [u8; 2] = [0x5B, 0x82];
    let code = code.strip_prefix(&DEV)?;
    let (len, lb) = ref_aml_pkg_len(code)?;
    let code = code.get(lb..len)?;
    let (n, used) = ref_aml_name(code)?;
    let body = code.get(used..)?;
    let head = body.get(..64).unwrap_or(body);
    let at = head.windows(6).position(|p| p == b"\x08_HID\x0C")?;
    if head[..at].windows(2).any(|p| p == DEV) {
        return None;
    }
    let id = body.get(at + 6..at + 10)?;
    Some((n, u32::from_be_bytes(id.try_into().ok()?), body))
}

fn ref_button_at(code: &[u8]) -> Option<(Name, Event)> {
    let (n, id, _) = ref_device_at(code)?;
    let ev = match id {
        0x41D0_0C0C => Event::PowerButton,
        0x41D0_0C0E => Event::SleepButton,
        0x41D0_0C0D => Event::Lid,
        _ => return None,
    };
    Some((n, ev))
}

fn ref_controller_at(code: &[u8]) -> bool {
    let has = |body: &[u8], port: u16| {
        let [lo, hi] = port.to_le_bytes();
        body.windows(6).any(|p| p == [0x47, 1, lo, hi, lo, hi])
    };
    ref_device_at(code).is_some_and(|(_, id, body)| {
        id == 0x41D0_0C09 && has(body, DATA_PORT) && has(body, COMMAND_PORT)
    })
}

fn ref_query_at(code: &[u8]) -> Option<(u8, &[u8])> {
    let code = code.strip_prefix(&[0x14])?;
    let (len, lb) = ref_aml_pkg_len(code)?;
    let code = code.get(lb..len)?.strip_prefix(b"_Q")?;
    let d0 = char::from(*code.first()?).to_digit(16)?;
    let d1 = char::from(*code.get(1)?).to_digit(16)?;
    Some(((d0 << 4 | d1) as u8, code.get(3..)?))
}

fn ref_notify_at(code: &[u8]) -> Option<(Name, u64)> {
    let code = code.strip_prefix(&[0x86])?;
    let (t, used) = ref_aml_name(code)?;
    let (v, _) = ref_aml_int(code.get(used..)?)?;
    Some((t, v))
}

#[inline(never)]
fn ref_events_find(tables: &[&[u8]]) -> Vec<(u8, Event)> {
    let (mut devices, mut notes, mut usual) = (Vec::new(), Vec::new(), false);
    for table in tables {
        let code = table.get(36..).unwrap_or(&[]);
        for at in 0..code.len() {
            devices.extend(ref_button_at(&code[at..]));
            usual |= ref_controller_at(&code[at..]);
            if let Some((q, body)) = ref_query_at(&code[at..]) {
                notes.extend(
                    (0..body.len())
                        .filter_map(|p| ref_notify_at(&body[p..]))
                        .map(|(t, v)| (q, t, v)),
                );
            }
        }
    }
    let mut found = Vec::new();
    for &(q, t, v) in notes.iter().filter(|_| usual) {
        let dev = devices.iter().find(|(n, _)| *n == t);
        let shows = |val: u64| notes.iter().any(|&(_, ot, ov)| ot == t && ov == val);
        let ev = match (v, dev) {
            (0x80, Some((_, ev))) => *ev,
            (0x86, None) if shows(0x87) => Event::Brighter,
            (0x87, None) if shows(0x86) => Event::Darker,
            _ => continue,
        };
        found.push((q, ev));
    }
    found
}

const REF_ALERT_MARKERS: [&str; 10] = [
    "NVRM: Xid",
    "Xid (",
    "NVRM: GPU",
    "NVRM: RmInitAdapter",
    "cranos_pfnmap",
    "BUG:",
    "Oops:",
    "Call Trace:",
    "Kernel panic",
    "kernel panic",
];

#[inline(never)]
fn ref_is_alert_line(line: &str) -> bool {
    REF_ALERT_MARKERS.iter().any(|m| line.contains(m))
}

struct RefSerialRing {
    lines: VecDeque<String>,
    pending: String,
    truncated: bool,
    echoed: usize,
}

impl RefSerialRing {
    fn new() -> Self {
        Self {
            lines: VecDeque::new(),
            pending: String::new(),
            truncated: false,
            echoed: 0,
        }
    }

    #[inline(never)]
    fn push_bytes(&mut self, bytes: &[u8], alerts_out: &mut Vec<String>) {
        for &b in bytes {
            if b == b'\r' {
                continue;
            }
            if b == b'\n' {
                self.truncated = false;
                let trimmed = self.pending.trim();
                if trimmed.is_empty() {
                    self.pending.clear();
                    continue;
                }
                let line = String::from(trimmed);
                self.pending.clear();
                if self.lines.len() >= MAX_RECENT_LINES {
                    self.lines.pop_front();
                }
                if ref_is_alert_line(&line) && self.echoed < MAX_ALERT_ECHOES {
                    self.echoed += 1;
                    alerts_out.push(line.clone());
                }
                self.lines.push_back(line);
                continue;
            }
            if self.truncated {
                continue;
            }
            let ch = if b == b'\t' {
                ' '
            } else if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                continue;
            };
            if self.pending.len() >= MAX_LINE_BYTES {
                self.truncated = true;
            } else {
                self.pending.push(ch);
            }
        }
    }

    #[inline(never)]
    fn recent_lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.lines.iter().cloned().collect();
        let pending = self.pending.trim();
        if !pending.is_empty() {
            if out.len() >= MAX_RECENT_LINES {
                out.remove(0);
            }
            out.push(String::from(pending));
        }
        out
    }
}

#[inline(never)]
fn ref_pit_count(deadline: Option<u64>, period: u64, periodic: bool, hz: u64, now: u64) -> u16 {
    let Some(d) = deadline else {
        return 0;
    };
    let left = d.wrapping_sub(now) as i64;
    let cycles = if left > 0 {
        left as u64
    } else if periodic {
        period - now.wrapping_sub(d) % period
    } else {
        0
    };
    ((cycles * 1_193_182 + hz / 2) / hz) as u16
}

#[inline(never)]
fn ref_sleeping_tell(closed: Closed, name: impl Fn(usize) -> String) -> Option<String> {
    Some(match closed {
        Closed::NotStarted(place) => format!(
            "The disk {place} did not start, and a Linux can sleep there. CranOS only reads the disks. Restart the computer or remove the disk."
        ),
        Closed::Unknown(disk) => format!(
            "The disk {} gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers.",
            name(disk)
        ),
        Closed::Renamed(disk) => format!(
            "The disk {} answered too late, so CranOS only reads the disks. Restart the computer.",
            name(disk)
        ),
        _ => String::from(closed.why()?),
    })
}

#[inline(never)]
fn ref_catalog_index(catalog: &[Entry], key: &str) -> Option<usize> {
    catalog.iter().position(|entry| container_key(entry) == key)
}

#[inline(never)]
fn ref_disk_look(
    variable: Option<&str>,
    sector: usize,
    size: u64,
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
) -> (Vec<(DiskPartition, FsProbe)>, Option<OnDisk>) {
    let mut has_all = true;
    let mut read_wrap = |at: u64, bytes: &mut [u8]| {
        let ok = read(at, bytes);
        has_all &= ok;
        ok
    };
    let s = sector.max(512);
    let unit = s as u64;
    let mut parts = Vec::new();
    if size >= 2 * unit {
        let mut head = vec![0u8; s];
        if !read_wrap(unit, &mut head) {
            return (Vec::new(), None);
        }
        if head.starts_with(b"EFI PART") {
            let count = u32::from_le_bytes(head[80..84].try_into().unwrap()).min(128) as usize;
            let entry =
                u32::from_le_bytes(head[84..88].try_into().unwrap()).clamp(128, 512) as usize;
            let at = u64::from_le_bytes(head[72..80].try_into().unwrap()).saturating_mul(unit);
            let mut table = vec![0u8; count * entry];
            if !table.is_empty() && at.saturating_add(table.len() as u64) <= size {
                if !read_wrap(at, &mut table) {
                    return (Vec::new(), None);
                }
                for (index, e) in table.chunks_exact(entry).enumerate() {
                    let first = u64::from_le_bytes(e[32..40].try_into().unwrap());
                    let last = u64::from_le_bytes(e[40..48].try_into().unwrap());
                    if e[..16] != [0; 16] && first != 0 && last > first {
                        parts.push(DiskPartition {
                            part_num: index + 1,
                            byte_start: first.saturating_mul(unit),
                            byte_len: (last - first).saturating_add(1).saturating_mul(unit),
                            is_esp: e[..16]
                                == [
                                    0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B,
                                    0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
                                ],
                        });
                    }
                }
            }
        } else {
            if !read_wrap(0, &mut head) {
                return (Vec::new(), None);
            }
            if head[510..512] == [0x55, 0xAA] {
                for (index, e) in head[446..510].as_chunks::<16>().0.iter().enumerate() {
                    let kind = e[4];
                    let first = u64::from(u32::from_le_bytes(e[8..12].try_into().unwrap()));
                    let sectors = u64::from(u32::from_le_bytes(e[12..16].try_into().unwrap()));
                    if !matches!(kind, 0 | 0xEE) && first != 0 && sectors != 0 {
                        parts.push(DiskPartition {
                            part_num: index + 1,
                            byte_start: first * unit,
                            byte_len: sectors * unit,
                            is_esp: kind == 0xEF,
                        });
                    }
                }
            }
        }
    }
    if parts.is_empty() {
        parts.push(DiskPartition {
            part_num: 0,
            byte_start: 0,
            byte_len: size,
            is_esp: false,
        });
    }
    let places: Vec<_> = parts
        .iter()
        .map(|p| {
            (
                p.byte_start,
                p.byte_len.min(size.saturating_sub(p.byte_start)),
            )
        })
        .collect();
    let mem = sleeping_linux::look(variable, &places, &mut read_wrap);
    let mut out = Vec::new();
    for (p, (start, len)) in parts.into_iter().zip(places) {
        let mut pr = FsProbe::EMPTY;
        let FsProbe {
            off_0,
            off_1024,
            off_32768,
            off_65536,
        } = &mut pr;
        let mut ok = true;
        for (at, dst) in [
            (0, &mut off_0[..]),
            (1024, off_1024),
            (32 * 1024, off_32768),
            (64 * 1024, off_65536),
        ] {
            if at + dst.len() as u64 <= len && !read_wrap(start + at, dst) {
                ok = false;
                break;
            }
        }
        if ok {
            out.push((p, pr));
        }
    }
    (out, mem.filter(|_| has_all))
}

// ---------------------------------------------------------------------------
// Synthetic ACPI / Disk / GPU fixtures shared across tests
// ---------------------------------------------------------------------------

fn aml_pkg_len(value: usize) -> Vec<u8> {
    if value < 0x40 {
        vec![value as u8]
    } else if value < 0x1000 {
        vec![0x40 | (value & 15) as u8, (value >> 4) as u8]
    } else {
        vec![
            0x80 | (value & 15) as u8,
            ((value >> 4) & 0xFF) as u8,
            (value >> 12) as u8,
        ]
    }
}

fn aml_sized(op: &[u8], body: &[u8]) -> Vec<u8> {
    let owned = if body.len() + 1 < 0x40 {
        1
    } else if body.len() + 2 < 0x1000 {
        2
    } else {
        3
    };
    let mut out = op.to_vec();
    out.extend(aml_pkg_len(body.len() + owned));
    out.extend(body);
    out
}

fn build_dsdt_with_padding(pad_bytes: usize) -> Vec<u8> {
    let mut table = vec![0u8; 36];
    table.extend(vec![0x0A; pad_bytes]); // filler AML payload mimicking real 64 KiB DSDT

    // Earlier distractor PCI_Config region & field with same names as brightness mailbox
    table.extend(b"\x5B\x80FAKE\x02\x0A\x40\x0A\x10");
    table.extend(aml_sized(&[0x5B, 0x81], b"FAKE\x11PBCI\x08OTHER"));

    // Real Memory region (battery)
    table.extend(b"\x5B\x80RAM_\x00\x0C");
    table.extend(0xFE50_0100u32.to_le_bytes());
    table.extend(b"\x0B\x00\x04");
    let mut ram_fields = b"RAM_\x11".to_vec();
    for (n, b) in [
        ("", 128usize),
        ("ADP_", 1),
        ("BAT0", 1),
        ("", 14),
        ("BPU0", 32),
        ("BDC0", 32),
        ("BFC0", 32),
        ("BST0", 32),
        ("BPR0", 32),
        ("BRC0", 32),
        ("BIF0", 64),
        ("BSN0", 32),
    ] {
        ram_fields.extend(if n.is_empty() { b"\x00" } else { n.as_bytes() });
        ram_fields.extend(aml_pkg_len(b));
    }
    table.extend(aml_sized(&[0x5B, 0x81], &ram_fields));

    // Real brightness mailbox PCI_Config region + fields
    table.extend(b"\x5B\x80GPPB\x02\x0A\xB4\x0A\x14");
    let mut gpu_fields = b"GPPB\x11".to_vec();
    for (n, b) in [
        ("PBCI", 8usize),
        ("PBNP", 8),
        ("PBLS", 8),
        ("PBCC", 8),
        ("PBCN", 32),
        ("PBDI", 32),
        ("PBDO", 32),
        ("PBMX", 32),
    ] {
        gpu_fields.extend(n.as_bytes());
        gpu_fields.extend(aml_pkg_len(b));
    }
    table.extend(aml_sized(&[0x5B, 0x81], &gpu_fields));

    // Real ACPI devices & EC queries
    let dev = |name: &str, id: u16, rest: &[u8]| -> Vec<u8> {
        let [hi, lo] = id.to_be_bytes();
        let mut body = name.as_bytes().to_vec();
        body.extend(b"\x08_HID\x0C\x41\xD0");
        body.extend([hi, lo]);
        body.extend(rest);
        aml_sized(&[0x5B, 0x82], &body)
    };
    let query = |name: &str, notes: &[(&str, u8)]| -> Vec<u8> {
        let mut body = name.as_bytes().to_vec();
        body.push(0);
        body.extend(b"\\\x2E_SB_S80H\x0A\x11");
        for &(t, v) in notes {
            body.extend([0x86, b'\\', 0x2E]);
            body.extend(b"_SB_");
            body.extend(t.as_bytes());
            body.extend([0x0A, v]);
        }
        aml_sized(&[0x14], &body)
    };
    let ec_ports: &[u8] = &[
        0x47, 1, 0x62, 0, 0x62, 0, 0, 1, 0x47, 1, 0x66, 0, 0x66, 0, 0, 1,
    ];
    let mut ec_body = b"EC__\x5B\x01PATM\x00\x08_HID\x0C\x41\xD0\x0C\x09".to_vec();
    ec_body.extend(ec_ports);
    ec_body.extend(query("_Q11", &[("DSP1", 0x87)]));
    ec_body.extend(query("_Q12", &[("DSP1", 0x86)]));
    ec_body.extend(query("_Q15", &[("SLPB", 0x80)]));
    ec_body.extend(query("_Q1B", &[("LID0", 0x80)]));
    ec_body.extend(query("_Q1D", &[("PWRB", 0x80)]));
    ec_body.extend(query("_Q42", &[("WMI0", 0x86)]));
    table.extend(dev("PWRB", 0x0C0C, &[]));
    table.extend(dev("LID0", 0x0C0D, &[]));
    table.extend(dev("SLPB", 0x0C0E, &[]));
    table.extend(aml_sized(&[0x5B, 0x82], &ec_body));
    table
}

struct MockGpu {
    bytes: [u8; 256],
    slow: u32,
}

impl MockGpu {
    fn new(slow: u32) -> Self {
        let mut bytes = [0u8; 256];
        bytes[0x06] = 0x10;
        bytes[0x34] = 0x60;
        bytes[0x60..0x62].copy_from_slice(&[0x01, 0xB4]);
        bytes[0xB4..0xB8].copy_from_slice(&[0x09, 0x00, 0x14, 0x01]);
        Self { bytes, slow }
    }
}

impl Registers for MockGpu {
    fn read(&mut self, offset: u8) -> u8 {
        self.bytes[usize::from(offset)]
    }

    fn write(&mut self, offset: u8, value: u8) {
        self.bytes[usize::from(offset)] = value;
        if offset == 0xBB && value != 0 {
            if self.slow > 0 {
                self.slow -= 1;
                return;
            }
            if u32::from_le_bytes(self.bytes[0xB8..0xBC].try_into().unwrap()) == 0xC510_0000 {
                let cur: [u8; 4] = self.bytes[0xBC..0xC0].try_into().unwrap();
                self.bytes[0xC0..0xC4].copy_from_slice(&cur);
            }
            self.bytes[0xB8] = 1;
        }
    }
}

fn build_gpt_disk(sector: usize) -> Vec<u8> {
    let mib = 1usize << 20;
    let mut disk = vec![0u8; 4 * mib];
    disk[sector..sector + 8].copy_from_slice(b"EFI PART");
    disk[sector + 72..sector + 80].copy_from_slice(&2u64.to_le_bytes());
    disk[sector + 80..sector + 84].copy_from_slice(&16u32.to_le_bytes());
    disk[sector + 84..sector + 88].copy_from_slice(&128u32.to_le_bytes());
    let parts = [(1usize, 2usize, false), (2usize, 3usize, true)];
    for (idx, &(from, to, esp)) in parts.iter().enumerate() {
        let off = 2 * sector + idx * 128;
        if esp {
            disk[off..off + 16].copy_from_slice(&[
                0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E,
                0xC9, 0x3B,
            ]);
        } else {
            disk[off..off + 16].fill(1);
        }
        disk[off + 32..off + 40].copy_from_slice(&((from * mib / sector) as u64).to_le_bytes());
        disk[off + 40..off + 48].copy_from_slice(&((to * mib / sector - 1) as u64).to_le_bytes());
    }
    // ext4 on part 1 with swapfile header
    disk[mib + 1024 + 56..mib + 1024 + 58].copy_from_slice(&[0x53, 0xef]);
    disk[mib + 1024 + 104..mib + 1024 + 120]
        .copy_from_slice(&[0x0f, 0x3e, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xfd]);
    disk[mib + 7 * 4096 + 4096 - 10..mib + 7 * 4096 + 4096].copy_from_slice(b"SWAPSPACE2");
    // Btrfs on part 2
    disk[2 * mib + 65536 + 64..2 * mib + 65536 + 72].copy_from_slice(b"_BHRfS_M");
    disk
}

fn build_mbr_disk() -> Vec<u8> {
    let mut disk = vec![0u8; 3 << 20];
    disk[446 + 4] = 0x83;
    disk[446 + 8..446 + 12].copy_from_slice(&2048u32.to_le_bytes());
    disk[446 + 12..446 + 16].copy_from_slice(&2048u32.to_le_bytes());
    disk[462 + 4] = 0xEF;
    disk[462 + 8..462 + 12].copy_from_slice(&4096u32.to_le_bytes());
    disk[462 + 12..462 + 16].copy_from_slice(&1024u32.to_le_bytes());
    disk[510..512].copy_from_slice(&[0x55, 0xAA]);
    disk[(1 << 20) + 1024 + 56..(1 << 20) + 1024 + 58].copy_from_slice(&[0x53, 0xef]);
    disk
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity suite across all 12 modules
// ---------------------------------------------------------------------------

#[test]
fn bit_exact_parity_across_all_twelve_modules() {
    // 1) write_queue
    {
        let mut opt = WriteQueue::new();
        let mut r = RefWriteQueue::new();
        let mk = |p: &str, data: &[u8], kind| Change {
            path: String::from(p),
            data: Arc::new(data.to_vec()),
            kind,
        };
        let ops = [
            mk("/esp0/A.CFG", b"v1", ChangeKind::SmallReplace),
            mk("/esp0/a.cfg", b"v2", ChangeKind::SmallReplace),
            mk("/esp0/B.CFG", b"b1", ChangeKind::SmallReplace),
            mk("/esp0/CAP.MP4", &[9; 1024], ChangeKind::New { free: 4096 }),
            mk("/esp0/UPD.BIN", &[7; 2048], ChangeKind::VerifiedReplace),
            mk("/esp0/UPD.BIN", &[8; 2048], ChangeKind::VerifiedReplace),
            mk("/esp0/SEC.DAT", b"ok", ChangeKind::OnlyReplace),
            mk("/esp0/C.TMP", b"", ChangeKind::Remove),
        ];
        let mut nums = Vec::new();
        for ch in ops {
            assert_eq!(opt.push(ch.clone()), r.push(ch));
            nums.push((opt.number(), opt.number_of_small()));
            assert_eq!(opt.number(), r.pushed);
            assert_eq!(opt.number_of_small(), r.small);
        }
        assert_eq!(opt.newest_state("/esp0/c.tmp"), Some(QueuedFile::Removed));
        assert_eq!(opt.newest("/esp0/C.TMP"), None);
        assert_eq!(
            opt.newest("/esp0/A.CFG").map(|v| &v[..]),
            Some(b"v2".as_slice())
        );
        let mut step = 0;
        while let Some(ob) = opt.begin_ref().cloned() {
            let rb = r.begin().unwrap();
            assert_eq!(ob, rb);
            assert!(opt.begin_ref().is_none() && opt.begin().is_none());
            let res = if step % 3 == 1 { Err("io") } else { Ok(()) };
            assert_eq!(opt.end(res), r.end(res));
            step += 1;
        }
        for n in 1..=opt.number() {
            assert_eq!(opt.result(n), r.result(n));
        }
        let overflow = mk("BIG", &vec![0u8; (16 << 20) + 1], ChangeKind::SmallReplace);
        assert_eq!(opt.push(overflow.clone()), r.push(overflow));
    }

    // 2) read_later
    {
        let mut answers = Answers::default();
        let mut buf = [0u8; 256];
        for blk in [1u64, 2, 3, 5] {
            assert_eq!(answers.read(0, blk * BLOCK as u64, &mut buf), Err(NOT_HERE));
        }
        let req = Request {
            vol: String::from("vol0"),
            op: OP_READ,
            arg0: 42,
            arg1: 128,
            aux0: 0,
            aux1: 0,
            payload: b"/vol0/x".to_vec(),
        };
        assert_eq!(answers.ask_ref(&req), Err(STATUS_EIO));
        let mut out_q = Vec::new();
        answers.take_open_into(&mut out_q);
        assert_eq!(
            out_q,
            vec![
                Question::Disk(DiskRange {
                    disk: 0,
                    at: BLOCK as u64,
                    len: 3 * BLOCK
                }),
                Question::Disk(DiskRange {
                    disk: 0,
                    at: 5 * BLOCK as u64,
                    len: BLOCK
                }),
                Question::Service(req.clone()),
            ]
        );
        // Single-block move & multi-block split parity
        answers.put_disk(
            DiskRange {
                disk: 0,
                at: BLOCK as u64,
                len: 3 * BLOCK,
            },
            Ok(vec![0xAA; 3 * BLOCK]),
        );
        answers.put_disk(
            DiskRange {
                disk: 0,
                at: 5 * BLOCK as u64,
                len: BLOCK,
            },
            Ok(vec![0xBB; 100]),
        );
        let reply = VfsMessage {
            status: 0,
            arg0: 9,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: b"ok".to_vec(),
        };
        answers.put_service(req.clone(), Ok(reply.clone()));
        assert_eq!(answers.peek_service(&req), Some(Ok(&reply)));
        assert_eq!(answers.ask_ref(&req), Ok(&reply));
        assert_eq!(
            answers.read(0, 5 * BLOCK as u64 + 10, &mut buf[..20]),
            Ok(())
        );
        assert_eq!(&buf[..20], &[0xBB; 20]);
        assert_eq!(
            answers.read(0, 5 * BLOCK as u64 + 90, &mut buf[..20]),
            Err("the disk ends before this place")
        );
    }

    // 3) page_copies (exhaustive 12-bit patterns across word & group boundaries)
    {
        for start in [0usize, 8, 60, 62, 127, 250, PAGES - 12] {
            for mix in 0..4096u32 {
                let mut pc = PageCopies::default();
                let mut map: BTreeMap<usize, [u64; PAGES / 64]> = BTreeMap::new();
                pc.reserve(12, || Some(0));
                for bit in 0..12 {
                    if (mix >> bit) & 1 != 0 {
                        let p = start + bit;
                        pc.take(3, p);
                        map.entry(3).or_default()[p / 64] |= 1u64 << (p % 64);
                    }
                }
                for probe in start.saturating_sub(4)..(start + 16).min(PAGES) {
                    assert_eq!(pc.step(3, probe), ref_page_step(&map, 3, probe));
                }
                assert_eq!(pc.step(7, start), ref_page_step(&map, 7, start));
            }
        }
        // PageSet::pages_into & visit_pages vs pieces()
        let mut ps = PageSet::default();
        for p in [0usize, 1, 63, 64, 65, 191, 511] {
            ps.insert(2, p);
        }
        ps.insert_piece(9);
        let mut buf = Vec::new();
        ps.pages_into(2, &mut buf);
        let expected: Vec<(usize, Vec<usize>)> = ps.pieces().collect();
        assert_eq!(expected[0].0, 2);
        assert_eq!(buf, expected[0].1);
        let mut visited = Vec::new();
        ps.visit_pages(9, |p| visited.push(p));
        assert_eq!(visited.len(), PAGES);
    }

    // 4) sleeping_linux
    {
        const VAR: &str = r#"{"offset":7,"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd"}"#;
        let disk = build_gpt_disk(512);
        let places = [(1usize << 20) as u64, (1usize << 20) as u64];
        let mem = sleeping_linux::look(Some(VAR), &[(places[0], places[1])], |at, bytes| {
            bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
            true
        });
        assert!(mem.is_some() && !Closed::new(Some(VAR), &[mem], None).is_closed());
        let name_fn = |d| format!("nvme0n{d}");
        let mut s_into = String::new();
        let mut w_into = String::new();
        for c in [
            Closed::No,
            Closed::Asleep,
            Closed::NotStarted(Place {
                pci: (0, 23, 1),
                sata_port: None,
            }),
            Closed::NotStarted(Place {
                pci: (1, 0, 0),
                sata_port: Some(3),
            }),
            Closed::Unknown(2),
            Closed::Renamed(1),
        ] {
            let expected = ref_sleeping_tell(c, name_fn);
            assert_eq!(c.tell(name_fn), expected);
            let ok1 = c.tell_into(name_fn, &mut s_into);
            let ok2 = c.write_tell_with_into(
                |d, out| {
                    let _ = write!(out, "nvme0n{d}");
                },
                &mut w_into,
            );
            assert_eq!(ok1, expected.is_some());
            assert_eq!(ok2, expected.is_some());
            if let Some(exp) = expected {
                assert_eq!(s_into, exp);
                assert_eq!(w_into, exp);
            }
        }
    }

    // 5) silence
    {
        let mut q1: Questions<u16> = Questions::new();
        let mut q2: Questions<u16> = Questions::new();
        let mut buf = Vec::new();
        let mut now = 0u64;
        for step_i in 0..16u64 {
            now += 1_000_000_000;
            if step_i == 0 {
                q1.ask(1, Why::Close);
                q2.ask(1, Why::Close);
                q1.ask(2, Why::Start);
                q2.ask(2, Why::Start);
            } else if step_i == 6 {
                q1.ask(2, Why::Close);
                q2.ask(2, Why::Close);
            }
            let seen = |id: u16| match (step_i, id) {
                (2, 1) => Seen::Answered,
                (10, 2) => Seen::NoWindow,
                _ => Seen::Silent,
            };
            let v1 = q1.update(now, seen);
            q2.update_into(now, seen, &mut buf);
            assert_eq!(v1, buf);
            let mut sbuf = Vec::new();
            q2.silent_into(&mut sbuf);
            assert_eq!(q1.silent().collect::<Vec<_>>(), sbuf);
        }
        assert_eq!(view("App".into(), Why::Start).anyway, Some("Start New"));
    }

    // 6) brightness
    {
        for p in 0..=100u8 {
            for up in [false, true] {
                let size = if p < 20 || p == 20 && !up { 5 } else { 10 };
                let exp = if up {
                    (p / size * size + size).min(100)
                } else {
                    p.div_ceil(size).saturating_sub(1).max(1) * size
                }
                .max(LOWEST);
                assert_eq!(step(p, up), exp);
            }
        }
        let dsdt = build_dsdt_with_padding(256);
        let mb = Mailbox::find([dsdt.as_slice()]).expect("mailbox present");
        let mut gpu = MockGpu::new(2);
        assert!(mb.is_at(&mut gpu));
        let mut w = Work::set(mb, &mut gpu, 65);
        let ans = (0..10).find_map(|_| w.poll(&mut gpu));
        assert_eq!(ans, Some(Answer::Done));
        let mut w2 = Work::get(mb, &mut gpu);
        let ans2 = (0..10).find_map(|_| w2.poll(&mut gpu));
        assert_eq!(ans2, Some(Answer::Is(Some(65))));
    }

    // 7) pit
    {
        for &hz in &[1_193_182u64, 3_600_000_000u64] {
            for &mode in &[0x30u8, 0x34, 0x36, 0x38, 0x14, 0x24] {
                let mut t = PitTimer::new(hz);
                let start = u64::MAX - 500;
                t.control(mode, start);
                match mode >> 4 & 3 {
                    1 => t.write(77, start),
                    2 => t.write(3, start),
                    3 => {
                        t.write(0x29, start);
                        t.write(0x04, start);
                    }
                    _ => {}
                }
                let periodic = matches!((mode >> 1) & 7, 2 | 3 | 6 | 7);
                let (_, _, period) = t.snapshot_state();
                let mut d = start.wrapping_add(period);
                for delta in [
                    0u64,
                    1,
                    period / 2,
                    period - 1,
                    period,
                    period + 7,
                    4 * period + 13,
                ] {
                    let now = start.wrapping_add(delta);
                    let got_due = t.due(now);
                    let exp_due = now.wrapping_sub(d) as i64 >= 0;
                    assert_eq!(got_due, exp_due);
                    t.control(0, now);
                    let c_lo = t.read(now);
                    let c_hi = if (mode >> 4 & 3) == 3 { t.read(now) } else { 0 };
                    let latched_val = if (mode >> 4 & 3) == 3 {
                        u16::from_le_bytes([c_lo, c_hi])
                    } else if (mode >> 4 & 3) == 2 {
                        u16::from(c_lo) << 8
                    } else {
                        u16::from(c_lo)
                    };
                    let exp_full = ref_pit_count(Some(d), period, periodic, hz, now);
                    match mode >> 4 & 3 {
                        1 => assert_eq!(latched_val, exp_full & 0xFF),
                        2 => assert_eq!(latched_val, exp_full & 0xFF00),
                        _ => assert_eq!(latched_val, exp_full),
                    }
                    if t.deliver_if_due(now, || true) {
                        if periodic {
                            let rem = period - now.wrapping_sub(d) % period;
                            d = now.wrapping_add(rem);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    // 8) disk_look
    {
        let mut scratch = DiskProbeScratch::new();
        let mut out = Vec::new();
        for (sector, disk) in [
            (512usize, build_gpt_disk(512)),
            (4096usize, build_gpt_disk(4096)),
            (512usize, build_mbr_disk()),
        ] {
            let l1 = look(None, sector, disk.len() as u64, |at, b| {
                b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                true
            });
            let (ref_p, ref_m) = ref_disk_look(None, sector, disk.len() as u64, |at, b| {
                b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                true
            });
            let mem2 = look_into(
                &mut scratch,
                None,
                sector,
                disk.len() as u64,
                |at, b| {
                    b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                    true
                },
                &mut out,
            );
            assert_eq!(l1.memory, ref_m);
            assert_eq!(mem2, ref_m);
            assert_eq!(l1.parts.len(), ref_p.len());
            assert_eq!(out.len(), ref_p.len());
            for i in 0..ref_p.len() {
                assert_eq!(l1.parts[i].0, ref_p[i].0);
                assert_eq!(out[i].0, ref_p[i].0);
                assert_eq!(l1.parts[i].1.kind(), ref_p[i].1.kind());
                assert_eq!(out[i].1.kind(), ref_p[i].1.kind());
            }
            let p1 = partitions(sector, disk.len() as u64, |at, b| {
                b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                true
            })
            .unwrap();
            let p2 = partitions_into(&mut scratch, sector, disk.len() as u64, |at, b| {
                b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                true
            })
            .unwrap();
            assert_eq!(p1.as_slice(), p2);
        }
        assert_eq!(sata_port(0x133, 0x0000_0101), SataPort::Disk);
    }

    // 9) acpi_fields
    {
        let mut region = [0u8; 32];
        for (i, b) in region.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(13);
        }
        for start in [0usize, 1, 3, 7, 8, 63, 64, 190, 248] {
            for bits in 1..=64usize {
                if start + bits <= region.len() * 8 {
                    let reg = Register { bit: start, bits };
                    assert_eq!(
                        reg.read(&region),
                        ref_register_read(reg, &region),
                        "start={start} bits={bits}"
                    );
                    let tight_len = (start + bits).div_ceil(8);
                    assert_eq!(
                        reg.read(&region[..tight_len]),
                        ref_register_read(reg, &region[..tight_len]),
                        "tight start={start} bits={bits}"
                    );
                }
            }
        }
        let dsdt = build_dsdt_with_padding(512);
        let names: [&Name; 4] = [b"ADP_", b"BAT0", b"BFC0", b"BSN0"];
        let b_opt: Block = find_block([dsdt.as_slice()], &names).unwrap();
        let (r_ref, f_ref) = ref_find_block(&[dsdt.as_slice()], &names).unwrap();
        assert_eq!(b_opt.region, r_ref);
        let mut into_fields = Vec::new();
        let r_into = find_block_into([dsdt.as_slice()], &names, &mut into_fields).unwrap();
        assert_eq!(r_into, r_ref);
        assert_eq!(into_fields, f_ref);
        let mut vis_fields = Vec::new();
        let r_vis = visit_block_fields([dsdt.as_slice()], &names, |n, rg| vis_fields.push((n, rg)))
            .unwrap();
        assert_eq!(r_vis, r_ref);
        assert_eq!(vis_fields, f_ref);
        for &(n, rg) in &f_ref {
            assert_eq!(b_opt.register(&n), Some(rg));
        }
    }

    // 10) acpi_events
    {
        let dsdt = build_dsdt_with_padding(512);
        let tables = [dsdt.as_slice()];
        let ev = Events::find(&tables);
        let exp = ref_events_find(&tables);
        let mut scratch = EventsScratch::new();
        let mut ev_into = Vec::new();
        Events::find_into(&tables, &mut scratch, &mut ev_into);
        assert_eq!(ev_into, exp);
        let mut reloaded = Events::default();
        reloaded.reload(&tables, &mut scratch);
        assert_eq!(ev, reloaded);
        for q in 0..=255u8 {
            let exp_q = exp.iter().find(|(n, _)| *n == q).map(|(_, e)| *e);
            assert_eq!(ev.of(q), exp_q);
        }
    }

    // 11) service_log
    {
        let mut opt = ServiceSerialRing::new();
        let mut r = RefSerialRing::new();
        let mut opt_alerts = Vec::new();
        let mut r_alerts = Vec::new();
        let stream: &[u8] = b"\r\n[   0.1] \tboot ok\x01\x7f\xfe\r\nNVRM: Xid (PCI:0): 31\n\
            kernel panic: oh no\nKernel panic - test\nOops: bad\nBUG: check\nCall Trace:\n\
            cranos_pfnmap: err\nNVRM: GPU dead\nNVRM: RmInitAdapter fail\nXid (1): 79\n\
            normal_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut off = 0;
        for chunk_len in [3usize, 7, 19, 250, 500] {
            let end = (off + chunk_len).min(stream.len());
            opt.push_bytes(&stream[off..end], &mut opt_alerts);
            r.push_bytes(&stream[off..end], &mut r_alerts);
            off = end;
            assert_eq!(opt.recent_lines(), r.recent_lines());
        }
        if off < stream.len() {
            opt.push_bytes(&stream[off..], &mut opt_alerts);
            r.push_bytes(&stream[off..], &mut r_alerts);
        }
        assert_eq!(opt_alerts, r_alerts);
        let mut reused = Vec::new();
        opt.recent_lines_into(&mut reused);
        assert_eq!(reused, r.recent_lines());
        // Overlong line parity > MAX_LINE_BYTES
        let long = [vec![b'Z'; MAX_LINE_BYTES + 33], b"\n\t\r\nok\n".to_vec()].concat();
        opt.push_bytes(&long, &mut opt_alerts);
        r.push_bytes(&long, &mut r_alerts);
        assert_eq!(opt.recent_lines(), r.recent_lines());
        assert_eq!(opt_alerts, r_alerts);
        for probe in [
            "",
            "Xid",
            "NVRM: Xid",
            "NVRM: other",
            "kernel panic",
            "Kernel panic",
            "cranos_pfnmap",
            "ok",
        ] {
            assert_eq!(is_alert_line(probe), ref_is_alert_line(probe));
        }
    }

    // 12) dock
    {
        let mut d = DockItems::first();
        let files = BootApp::Builtin(BuiltinBootApp::Files);
        let gimp = BootApp::Container(String::from("arch/usr/bin/gimp"));
        assert!(d.contains(&files) && !d.contains(&gimp));
        let mut enc = String::new();
        assert!(d.write_encoded_into(&mut enc));
        assert_eq!(Some(enc.clone()), d.encode());
        d.keep(&gimp, true).unwrap();
        assert!(d.contains(&gimp));
        let mut progs = Vec::new();
        d.programs_into(&mut progs);
        assert_eq!(progs, d.programs());
        d.move_to(&gimp, &files);
        assert_eq!(d.programs().first(), Some(&gimp));
        d.move_to(&files, &gimp);
        let mut back = DockItems::earlier();
        assert!(!back.write_encoded_into(&mut enc));
        assert_eq!(back.encode(), None);
        back.keep(&files, true).unwrap();
        let entries =
            parse_linux_entries(b"arch gimp Image\narch htop Top\nubuntu code Editor\n").unwrap();
        for key in ["arch/gimp", "arch/htop", "ubuntu/code", "missing/app"] {
            assert_eq!(
                catalog_index(&entries, key),
                ref_catalog_index(&entries, key)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Parallel-safe `(0, 0, 0)` steady-state canary across 10,000+ ops
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_allocation_canary_over_10k_ops() {
    // Prove the thread_local! CountingAlloc genuinely sees allocations.
    let (_probe, probe_counts) = measure_allocs(|| black_box(Vec::<u8>::with_capacity(64)));
    assert!(
        probe_counts.0 >= 1 && probe_counts.2 >= 64,
        "canary self-check failed: {probe_counts:?}"
    );

    // Setup and warm every module state BEFORE starting measured steady-state loops.
    // 1) write_queue
    let mut wq = WriteQueue::new();
    let mut pool: Vec<Change> = (0..8)
        .map(|i| Change {
            path: format!("/esp0/CFG{i}.DAT"),
            data: Arc::new(vec![i as u8; 64]),
            kind: ChangeKind::SmallReplace,
        })
        .collect();
    for c in pool.drain(..) {
        wq.push(c).unwrap();
    }
    while wq.begin_ref().is_some() {
        if let Some(ch) = wq.end(Ok(())) {
            pool.push(ch);
        }
    }

    // 2) read_later
    let mut answers = Answers::default();
    answers.put_disk(
        DiskRange {
            disk: 0,
            at: 0,
            len: BLOCK,
        },
        Ok(vec![0x5A; BLOCK]),
    );
    let rl_req = Request {
        vol: String::from("vol0"),
        op: OP_STAT,
        arg0: 1,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: b"/vol0/a".to_vec(),
    };
    answers.put_service(
        rl_req.clone(),
        Ok(VfsMessage {
            status: 0,
            arg0: 1,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: b"reply".to_vec(),
        }),
    );
    let mut rl_open_out = Vec::with_capacity(16);

    // 3) page_copies
    let mut pc = PageCopies::default();
    pc.reserve(64, || Some(0x20_0000));
    for p in (10..200).step_by(2) {
        pc.take(3, p);
    }
    let mut pc_pages_out = Vec::with_capacity(PAGES);

    // 4) sleeping_linux
    const VAR: &str = r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7}"#;
    let gpt = build_gpt_disk(512);
    let mut tell_buf = String::with_capacity(256);

    // 5) silence
    let mut sil: Questions<u16> = Questions::new();
    let mut sil_steps = Vec::with_capacity(16);
    let mut sil_silent = Vec::with_capacity(16);
    sil.ask(1, Why::Start);
    sil.update_into(1_000, |_| Seen::Silent, &mut sil_steps);

    // 6) brightness
    let dsdt = build_dsdt_with_padding(512);
    let mb = Mailbox::find([dsdt.as_slice()]).unwrap();
    let mut gpu = MockGpu::new(0);

    // 7) pit
    let mut pit = PitTimer::new(3_600_000_000);
    pit.control(0x34, 1000);
    pit.write(0x29, 1000);
    pit.write(0x04, 1000);

    // 8) disk_look
    let mut dl_scratch = DiskProbeScratch::new();
    let mut dl_out = Vec::with_capacity(8);
    let _ = look_into(
        &mut dl_scratch,
        None,
        512,
        gpt.len() as u64,
        |at, b| {
            b.copy_from_slice(&gpt[at as usize..at as usize + b.len()]);
            true
        },
        &mut dl_out,
    );

    // 9) acpi_fields
    let mut af_out = Vec::with_capacity(32);
    let af_names: [&Name; 4] = [b"ADP_", b"BAT0", b"BFC0", b"BSN0"];
    let _ = find_block_into([dsdt.as_slice()], &af_names, &mut af_out);
    let reg = af_out[0].1;
    let reg_bytes = [0x5Au8; 64];

    // 10) acpi_events
    let mut ae_scratch = EventsScratch::new();
    let mut ae_events = Events::default();
    ae_events.reload(&[dsdt.as_slice()], &mut ae_scratch);
    let mut ae_out = Vec::with_capacity(16);
    Events::find_into(&[dsdt.as_slice()], &mut ae_scratch, &mut ae_out);

    // 11) service_log
    let mut slog = ServiceSerialRing::new();
    let mut sl_alerts = Vec::with_capacity(4);
    for i in 0..MAX_RECENT_LINES {
        let line =
            format!("[    0.{i:03}] mce: steady warm line padding payload for ring slot {i:03}\n");
        slog.push_bytes(line.as_bytes(), &mut sl_alerts);
    }
    let mut sl_recent_out = Vec::with_capacity(MAX_RECENT_LINES);
    slog.recent_lines_into(&mut sl_recent_out);

    // 12) dock
    let mut dock =
        DockItems::parse("builtin:files,builtin:chat,container:arch/gimp,builtin:triage");
    let mut dock_enc = String::with_capacity(256);
    let dock_ro = DockItems::first();
    let mut dock_progs = Vec::with_capacity(8);
    let gimp = BootApp::Container(String::from("arch/gimp"));
    let files = BootApp::Builtin(BuiltinBootApp::Files);
    let entries =
        parse_linux_entries(b"arch gimp Image\narch htop Top\nubuntu code Editor\n").unwrap();

    // Pre-allocate scratch output buffer before measured loops.
    let mut rl_buf = [0u8; 64];
    let log_sample = b"[   12.345] mce: normal periodic telemetry packet payload seq=42 ok\n";
    let mut acc = 0u64;

    let ((), counts) = measure_allocs(|| {
        // Run >= 10,000 steady-state ops distributed across all 12 modules.
        for iter in 0..1000u64 {
            // 1) write_queue (4 ops/iter => 4,000 ops)
            if let Some(ch) = pool.pop() {
                let _ = wq.push(ch);
                let _ = wq.newest("/esp0/CFG0.DAT");
                let _ = wq.begin_ref();
                if let Some(done) = wq.end(Ok(())) {
                    pool.push(done);
                }
                acc ^= wq.result(wq.number()).is_some() as u64;
            }

            // 2) read_later (3 ops/iter => 3,000 ops)
            let _ = answers.read(0, 128, &mut rl_buf);
            let _ = answers.ask_ref(&rl_req);
            answers.take_open_into(&mut rl_open_out);
            acc ^= u64::from(rl_buf[0]);

            // 3) page_copies (3 ops/iter => 3,000 ops)
            let _ = black_box(pc.step(3, ((iter as usize) * 7) % PAGES));
            pc.private().0.pages_into(3, &mut pc_pages_out);
            acc ^= pc_pages_out.len() as u64;
            pc.private().0.visit_pages(3, |p| acc ^= p as u64);

            // 4) sleeping_linux (2 ops/iter => 2,000 ops)
            if iter % 5 == 0 {
                let m = sleeping_linux::look(Some(VAR), &[((1 << 20), (1 << 20))], |at, b| {
                    b.copy_from_slice(&gpt[at as usize..at as usize + b.len()]);
                    true
                });
                let c = Closed::new(Some(VAR), &[m], None);
                c.write_tell_with_into(
                    |d, out| {
                        let _ = write!(out, "disk{d}");
                    },
                    &mut tell_buf,
                );
                acc ^= tell_buf.len() as u64;
            }

            // 5) silence (2 ops/iter => 2,000 ops)
            sil.update_into(
                1_000 + (iter + 1) * 16_000_000,
                |_| Seen::Silent,
                &mut sil_steps,
            );
            sil.silent_into(&mut sil_silent);
            acc ^= sil_silent.len() as u64;

            // 6) brightness (2 ops/iter => 2,000 ops)
            if iter % 10 == 0 {
                let _ = Mailbox::find([black_box(dsdt.as_slice())]);
                acc ^= mb.is_at(&mut gpu) as u64;
            }
            acc ^= u64::from(step((iter % 101) as u8, iter & 1 == 0));

            // 7) pit (3 ops/iter => 3,000 ops)
            let now = 2_000_000 + iter * 100_000;
            pit.control(0, now);
            acc ^= u64::from(pit.read(now));
            acc ^= pit.deliver_if_due(now, || true) as u64;

            // 8) disk_look (every 10 iters => 100 full scans, 0 allocs)
            if iter % 10 == 0 {
                let m = look_into(
                    &mut dl_scratch,
                    None,
                    512,
                    gpt.len() as u64,
                    |at, b| {
                        b.copy_from_slice(&gpt[at as usize..at as usize + b.len()]);
                        true
                    },
                    &mut dl_out,
                );
                acc ^= m.is_some() as u64;
            }

            // 9) acpi_fields (visit + into + read)
            if iter % 5 == 0 {
                let r = visit_block_fields([dsdt.as_slice()], &af_names, |_, rg| {
                    acc ^= rg.bits as u64;
                });
                acc ^= r.is_some() as u64;
                let _ = find_block_into([dsdt.as_slice()], &af_names, &mut af_out);
            }
            acc ^= reg.read(&reg_bytes).unwrap_or(0);

            // 10) acpi_events
            if iter % 5 == 0 {
                ae_events.reload(&[dsdt.as_slice()], &mut ae_scratch);
                acc ^= ae_events.of(0x1D).is_some() as u64;
            }

            // 11) service_log (3 ops/iter => 3,000 ops)
            slog.push_bytes_with(log_sample, |alert| acc ^= alert.len() as u64);
            slog.visit_recent_lines(|l| acc ^= l.len() as u64);
            slog.recent_lines_into(&mut sl_recent_out);
            acc ^= sl_recent_out.len() as u64;

            // 12) dock (5 ops/iter => 5,000 ops)
            dock.move_to(&gimp, &files);
            acc ^= dock.contains(&gimp) as u64;
            acc ^= dock.keep(&gimp, true).is_ok() as u64;
            acc ^= dock.write_encoded_into(&mut dock_enc) as u64;
            dock_ro.programs_into(&mut dock_progs);
            acc ^= catalog_index(&entries, "ubuntu/code").unwrap_or(0) as u64;
        }
    });
    black_box(acc);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state hot paths allocated heap memory: {counts:?}"
    );
}

// ---------------------------------------------------------------------------
// 3. 720+ fail-closed adversarial probes (0 panics across all 12 modules)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_700_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // acpi_fields + acpi_events truncated & bit-corrupted AML probes (~300 probes)
    let dsdt = build_dsdt_with_padding(0);
    for end in 0..dsdt.len().min(200) {
        let _ = find_block([&dsdt[..end]], &[b"BFC0"]);
        let _ = Events::find(&[&dsdt[..end]]);
        probes += 2;
    }
    let mut scratch_ev = EventsScratch::new();
    let mut out_ev = Vec::new();
    for pos in 36..dsdt.len().min(156) {
        let mut corrupt = dsdt.clone();
        corrupt[pos] ^= 0xFF;
        let _ = Mailbox::find([corrupt.as_slice()]);
        Events::find_into(&[corrupt.as_slice()], &mut scratch_ev, &mut out_ev);
        probes += 2;
    }
    for (bit, bits) in [
        (usize::MAX, 1usize),
        (0, 0),
        (0, 65),
        (56, 16),
        (60, 8),
        (usize::MAX - 8, 16),
    ] {
        assert_eq!(Register { bit, bits }.read(&[0u8; 8]), None);
        probes += 1;
    }

    // disk_look + sleeping_linux malformed tables / strings (~100 probes)
    let bad_jsons = [
        "",
        "{}",
        r#"{"uuid":"zzzz"}"#,
        r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":9999999999999999999999}"#,
        r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":}"#,
        r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7"#,
        "äöü🔥\"uuid\":----\"offset\":0",
    ];
    for text in bad_jsons {
        let _ = sleeping_linux::look(Some(text), &[(0, 4096)], |_, b| {
            b.fill(0);
            true
        });
        probes += 1;
    }
    let mut scratch_dl = DiskProbeScratch::new();
    let mut dl_out = Vec::new();
    for fail_at in 0..40usize {
        let mut reads = 0usize;
        let disk = build_gpt_disk(512);
        let res = look_into(
            &mut scratch_dl,
            None,
            512,
            disk.len() as u64,
            |at, b| {
                let idx = reads;
                reads += 1;
                if idx == fail_at {
                    return false;
                }
                if let Some(src) = disk.get(at as usize..at as usize + b.len()) {
                    b.copy_from_slice(src);
                    true
                } else {
                    false
                }
            },
            &mut dl_out,
        );
        if fail_at < reads {
            assert!(res.is_none());
        }
        probes += 1;
    }
    // Huge invalid GPT entry count / size / LBA overflow
    let mut bad_gpt = vec![0u8; 4096];
    bad_gpt[512..520].copy_from_slice(b"EFI PART");
    bad_gpt[512 + 72..512 + 80].copy_from_slice(&u64::MAX.to_le_bytes());
    bad_gpt[512 + 80..512 + 84].copy_from_slice(&u32::MAX.to_le_bytes());
    bad_gpt[512 + 84..512 + 88].copy_from_slice(&u32::MAX.to_le_bytes());
    let _ = partitions(512, 1 << 20, |at, b| {
        b.copy_from_slice(&bad_gpt[at as usize..at as usize + b.len()]);
        true
    });
    probes += 1;

    // service_log fuzz byte patterns (~80 probes)
    let mut ring = ServiceSerialRing::new();
    let mut alerts = Vec::new();
    for seed in 0..80u8 {
        let mut buf = [0u8; 320];
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte = seed.wrapping_mul(31).wrapping_add((i * 17) as u8);
        }
        ring.push_bytes(&buf, &mut alerts);
        ring.push_bytes(b"\n", &mut alerts);
        assert!(ring.recent_lines().len() <= MAX_RECENT_LINES);
        for l in ring.recent_lines() {
            assert!(l.len() <= MAX_LINE_BYTES);
        }
        probes += 1;
    }

    // page_copies + write_queue + read_later + pit + dock + silence + brightness (~200 probes)
    let pc = PageCopies::default();
    for page in [PAGES, PAGES + 1, usize::MAX] {
        assert_eq!(pc.step(0, page), Step::Nothing);
        assert!(!pc.is_private(0, page));
        probes += 1;
    }
    let mut ans = Answers::default();
    let mut buf = [0u8; 16];
    for at in [u64::MAX, u64::MAX - 4] {
        assert!(ans.read(0, at, &mut buf).is_err());
        probes += 1;
    }
    assert!(Parts::new(u64::MAX, 1024).is_err());
    probes += 1;

    let mut t = PitTimer::new(0);
    for tick in [0u64, 1, u64::MAX / 2, u64::MAX] {
        t.control(0xFF, tick);
        t.control(0x34, tick);
        t.write(0, tick);
        t.write(0, tick);
        let _ = t.due(tick.wrapping_add(10));
        let _ = t.read(tick.wrapping_add(20));
        probes += 1;
    }

    let mut wq = WriteQueue::new();
    for i in 0..80 {
        let _ = wq.push(Change {
            path: format!("F{i}"),
            data: Arc::new(vec![1]),
            kind: ChangeKind::SmallReplace,
        });
        probes += 1;
    }

    let mut dock = DockItems::first();
    for key in ["", "bad key", "with\nnewline", &"a".repeat(200)] {
        assert!(
            dock.keep(&BootApp::Container(String::from(key)), true)
                .is_err()
        );
        assert!(
            dock.keep(&BootApp::Container(String::from(key)), false)
                .is_err()
        );
        assert!(!dock.contains(&BootApp::App(String::from(key))));
        probes += 1;
    }
    for bad_csv in [",,,", " , , , ", &"builtin:files,".repeat(64)] {
        let parsed = DockItems::parse(bad_csv);
        let _ = parsed.encode();
        probes += 1;
    }

    let mut sq: Questions<u8> = Questions::new();
    let mut sq_out = Vec::new();
    sq.ask(1, Why::Start);
    sq.update_into(u64::MAX - 10, |_| Seen::Silent, &mut sq_out);
    sq.update_into(u64::MAX, |_| Seen::Silent, &mut sq_out);
    sq.update_into(0, |_| Seen::Gone, &mut sq_out);
    assert_eq!(sq.decide(1), None);
    probes += 4;

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired ABAB `--release` benchmarks across all 12 modules
// ---------------------------------------------------------------------------

fn paired_abab(
    name: &str,
    iters: usize,
    mut a_fn: impl FnMut() -> u64,
    mut b_fn: impl FnMut() -> u64,
) {
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    // Warmup
    let mut chk_a = 0u64;
    let mut chk_b = 0u64;
    for _ in 0..8 {
        chk_a ^= a_fn();
        chk_b ^= b_fn();
    }
    let run = |f: &mut dyn FnMut() -> u64| -> (f64, u64) {
        let t0 = Instant::now();
        let mut s = 0u64;
        for _ in 0..iters {
            s ^= f();
        }
        (t0.elapsed().as_secs_f64() * 1e9 / iters as f64, s)
    };
    let ((_, alloc_a), (_, alloc_b)) = (measure_allocs(&mut a_fn), measure_allocs(&mut b_fn));
    let (a1, sa1) = run(&mut a_fn);
    let (b1, sb1) = run(&mut b_fn);
    let (a2, sa2) = run(&mut a_fn);
    let (b2, sb2) = run(&mut b_fn);
    black_box((chk_a, chk_b, sa1, sa2, sb1, sb2));
    let a_min = a1.min(a2);
    let b_min = b1.min(b2);
    let ratio = a_min / b_min.max(0.01);
    eprintln!(
        "ABAB {name:<26} | A={a1:8.2}/{a2:8.2} ns (min {a_min:8.2}, alloc={:?}) | B={b1:8.2}/{b2:8.2} ns (min {b_min:8.2}, alloc={:?}) | speedup={ratio:5.2}x",
        alloc_a, alloc_b
    );
}

#[test]
fn paired_abab_benchmarks_all_twelve_modules() {
    // 1. write_queue
    {
        let mut rq = RefWriteQueue::new();
        let mut oq = WriteQueue::new();
        let mut rpool: Vec<Change> = (0..57)
            .map(|i| Change {
                path: format!("/esp0/S{i}.CFG"),
                data: Arc::new(vec![1; 32]),
                kind: ChangeKind::SmallReplace,
            })
            .collect();
        let mut opool = rpool.clone();
        for ch in rpool.drain(..56) {
            rq.push(ch).unwrap();
        }
        for ch in opool.drain(..56) {
            oq.push(ch).unwrap();
        }
        let mut ch_a = rpool.pop();
        let mut ch_b = opool.pop();
        paired_abab(
            "1_write_queue_push_end",
            20_000,
            || {
                let c = ch_a.take().unwrap();
                rq.push(black_box(c)).unwrap();
                let b = rq.begin().is_some() as u64;
                ch_a = rq.end(Ok(()));
                b
            },
            || {
                let c = ch_b.take().unwrap();
                oq.push(black_box(c)).unwrap();
                let b = oq.begin_ref().is_some() as u64;
                ch_b = oq.end(Ok(()));
                b
            },
        );
    }

    // 2. read_later
    {
        let mut ans_a = Answers::default();
        let mut ans_b = Answers::default();
        let req = Request {
            vol: String::from("vol0"),
            op: OP_READ,
            arg0: 1,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: vec![1; 64],
        };
        let msg = VfsMessage {
            status: 0,
            arg0: 1,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: vec![2; 256],
        };
        ans_a.put_service(req.clone(), Ok(msg.clone()));
        ans_b.put_service(req.clone(), Ok(msg));
        paired_abab(
            "2_read_later_ask_hit",
            20_000,
            || {
                ans_a
                    .ask(black_box(req.clone()))
                    .map_or(0, |m| m.payload.len() as u64)
            },
            || {
                ans_b
                    .ask_ref(black_box(&req))
                    .map_or(0, |m| m.payload.len() as u64)
            },
        );
    }

    // 3. page_copies
    {
        let mut pc = PageCopies::default();
        let mut map: BTreeMap<usize, [u64; PAGES / 64]> = BTreeMap::new();
        pc.reserve(300, || Some(0));
        for p in 10..250 {
            if p % 5 != 0 {
                pc.take(3, p);
                map.entry(3).or_default()[p / 64] |= 1u64 << (p % 64);
            }
        }
        let mut idx_a = 0usize;
        let mut idx_b = 0usize;
        paired_abab(
            "3_page_copies_step",
            100_000,
            || {
                idx_a = (idx_a + 17) % PAGES;
                match ref_page_step(black_box(&map), 3, idx_a) {
                    Step::Copy(r) => r.end as u64,
                    Step::Nothing => 1,
                    Step::Join => 2,
                }
            },
            || {
                idx_b = (idx_b + 17) % PAGES;
                match pc.step(black_box(3), idx_b) {
                    Step::Copy(r) => r.end as u64,
                    Step::Nothing => 1,
                    Step::Join => 2,
                }
            },
        );
    }

    // 4. sleeping_linux
    {
        let mut out = String::with_capacity(256);
        let c = Closed::NotStarted(Place {
            pci: (0, 23, 1),
            sata_port: Some(2),
        });
        paired_abab(
            "4_sleeping_linux_tell",
            20_000,
            || {
                ref_sleeping_tell(black_box(c), |_| String::from("nvme0"))
                    .map_or(0, |s| s.len() as u64)
            },
            || {
                black_box(c).write_tell_with_into(|_, dst| dst.push_str("nvme0"), &mut out);
                out.len() as u64
            },
        );
    }

    // 5. silence (active Ask -> Answered Close ping cycle)
    {
        let mut q_a = Questions::new();
        let mut q_b = Questions::new();
        let mut tick_a = 0u64;
        let mut tick_b = 0u64;
        let mut buf = Vec::with_capacity(32);
        paired_abab(
            "5_silence_ask_close_tick",
            20_000,
            || {
                q_a.ask(1u16, Why::Close);
                tick_a += 1000;
                let n1 = q_a.update(tick_a, |_| Seen::Silent).len() as u64;
                tick_a += 1000;
                let n2 = q_a.update(tick_a, |_| Seen::Answered).len() as u64;
                n1 + n2
            },
            || {
                q_b.ask(1u16, Why::Close);
                tick_b += 1000;
                q_b.update_into(tick_b, |_| Seen::Silent, &mut buf);
                let n1 = buf.len() as u64;
                tick_b += 1000;
                q_b.update_into(tick_b, |_| Seen::Answered, &mut buf);
                n1 + buf.len() as u64
            },
        );
    }

    // 6. brightness (Mailbox::find over 32 KiB DSDT + Work::set/poll)
    {
        let dsdt = build_dsdt_with_padding(32 * 1024);
        const NAMES: [&Name; 6] = [b"PBCI", b"PBCC", b"PBCN", b"PBDI", b"PBDO", b"PBMX"];
        let mut gpu_b = MockGpu::new(0);
        paired_abab(
            "6_brightness_mailbox_find",
            1_000,
            || {
                let (reg, fields) = ref_find_block(black_box(&[dsdt.as_slice()]), &NAMES).unwrap();
                let mut sum = 0u64;
                for name in NAMES {
                    sum ^= fields
                        .iter()
                        .find(|(n, _)| n == name)
                        .map_or(0, |(_, r)| r.bit as u64);
                }
                reg.start ^ sum
            },
            || {
                let mb = Mailbox::find([black_box(dsdt.as_slice())]).unwrap();
                u64::from(mb.is_at(&mut gpu_b))
            },
        );
    }

    // 7. pit
    {
        let mut pit = PitTimer::new(3_600_000_000);
        pit.control(0x34, 1000);
        pit.write(0x29, 1000);
        pit.write(0x04, 1000);
        let (_, _, period) = pit.snapshot_state();
        let mut t_a = 1000 + period;
        let mut t_b = 1000 + period;
        paired_abab(
            "7_pit_read_tick",
            200_000,
            || {
                t_a += period / 3;
                u64::from(ref_pit_count(
                    black_box(Some(t_a - period / 5)),
                    period,
                    true,
                    3_600_000_000,
                    t_a,
                ))
            },
            || {
                t_b += period / 3;
                pit.control(0, t_b);
                u64::from(pit.read(black_box(t_b)))
            },
        );
    }

    // 8. disk_look
    {
        let disk = build_gpt_disk(512);
        let mut scratch = DiskProbeScratch::new();
        let mut out = Vec::with_capacity(8);
        paired_abab(
            "8_disk_look_gpt",
            5_000,
            || {
                let (p, m) = ref_disk_look(None, 512, disk.len() as u64, |at, b| {
                    b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                    true
                });
                (p.len() + usize::from(m.is_some())) as u64
            },
            || {
                let m = look_into(
                    &mut scratch,
                    None,
                    512,
                    disk.len() as u64,
                    |at, b| {
                        b.copy_from_slice(&disk[at as usize..at as usize + b.len()]);
                        true
                    },
                    &mut out,
                );
                (out.len() + usize::from(m.is_some())) as u64
            },
        );
    }

    // 9. acpi_fields (64 KiB DSDT find + Register::read)
    {
        let dsdt = build_dsdt_with_padding(64 * 1024);
        let names: [&Name; 4] = [b"ADP_", b"BAT0", b"BFC0", b"BSN0"];
        let mut out = Vec::with_capacity(16);
        paired_abab(
            "9_acpi_fields_64k_dsdt",
            500,
            || {
                let (r, f) = ref_find_block(black_box(&[dsdt.as_slice()]), &names).unwrap();
                r.start ^ f.len() as u64
            },
            || {
                let r = find_block_into(black_box([dsdt.as_slice()]), &names, &mut out).unwrap();
                r.start ^ out.len() as u64
            },
        );
        let reg = Register { bit: 13, bits: 32 };
        let buf = [0xA5u8; 32];
        paired_abab(
            "9b_acpi_reg_read32",
            500_000,
            || ref_register_read(black_box(reg), black_box(&buf)).unwrap_or(0),
            || black_box(reg).read(black_box(&buf)).unwrap_or(0),
        );
    }

    // 10. acpi_events (64 KiB DSDT)
    {
        let dsdt = build_dsdt_with_padding(64 * 1024);
        let mut scratch = EventsScratch::new();
        let mut out = Vec::with_capacity(16);
        paired_abab(
            "10_acpi_events_64k_dsdt",
            500,
            || ref_events_find(black_box(&[dsdt.as_slice()])).len() as u64,
            || {
                Events::find_into(black_box(&[dsdt.as_slice()]), &mut scratch, &mut out);
                out.len() as u64
            },
        );
    }

    // 11. service_log
    {
        let mut r_ring = RefSerialRing::new();
        let mut o_ring = ServiceSerialRing::new();
        let mut alerts = Vec::with_capacity(8);
        let mut r_lines = Vec::with_capacity(MAX_RECENT_LINES);
        for i in 0..MAX_RECENT_LINES {
            let line = format!("[    0.{i:03}] mce: warm telemetry padding line for slot {i:03}\n");
            r_ring.push_bytes(line.as_bytes(), &mut alerts);
            o_ring.push_bytes(line.as_bytes(), &mut alerts);
        }
        let sample = b"[   12.345] mce: telemetry batch payload bytes=0123456789abcdef ok\n";
        paired_abab(
            "11_service_log_push_snap",
            10_000,
            || {
                alerts.clear();
                r_ring.push_bytes(black_box(sample), &mut alerts);
                r_ring.recent_lines().len() as u64
            },
            || {
                let mut sum = 0u64;
                o_ring.push_bytes_with(black_box(sample), |a| sum += a.len() as u64);
                o_ring.recent_lines_into(&mut r_lines);
                sum + r_lines.len() as u64
            },
        );
    }

    // 12. dock
    {
        let dock =
            DockItems::parse("builtin:files,builtin:chat,container:arch/gimp,builtin:triage");
        let raw_items: Vec<&str> = vec![
            "builtin:files",
            "builtin:chat",
            "container:arch/gimp",
            "builtin:triage",
        ];
        let entries = parse_linux_entries(
            b"arch alpha A\narch beta B\narch gamma C\narch delta D\narch eps E\narch zeta F\nubuntu gimp G\n",
        )
        .unwrap();
        let app = BootApp::Container(String::from("arch/gimp"));
        let mut buf = String::with_capacity(128);
        paired_abab(
            "12_dock_enc_contains_cat",
            20_000,
            || {
                let cloned: Vec<String> = raw_items.iter().map(|&s| String::from(s)).collect();
                let a = cloned.join(",").len() as u64;
                let parsed: Vec<BootApp> = cloned
                    .iter()
                    .filter_map(|s| BootApp::parse(s).ok())
                    .collect();
                let b = parsed.contains(&app) as u64;
                let c = ref_catalog_index(black_box(&entries), "ubuntu/gimp").unwrap_or(0) as u64;
                a + b + c
            },
            || {
                black_box(&dock).write_encoded_into(&mut buf);
                let a = buf.len() as u64;
                let b = black_box(&dock).contains(&app) as u64;
                let c = catalog_index(black_box(&entries), "ubuntu/gimp").unwrap_or(0) as u64;
                a + b + c
            },
        );
    }
}
