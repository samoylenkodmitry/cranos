//! The steps of the start of a guest, from the request of a person to the first picture.
//!
//! A slow start can wait for the disk, for a processor or for the program itself. The time of the first
//! picture alone does not tell these cases apart.
#![forbid(unsafe_code)]

use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

use crate::venus_bridge::{
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, VIRTIO_GPU_CMD_SUBMIT_3D,
};

/// Each step counts once, at its first time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The memory and the processors of the guest are ready.
    Runs,
    /// The first data from the image of the program reached the guest.
    Read,
    /// CranOS told a system that ran before to open the program.
    Told,
    /// That system made the process of the program.
    Opened,
    /// The program described its first window. A picture of the whole X11 display comes without this step.
    Window,
    /// CranOS has the first picture. The record is complete.
    Picture,
}

const STEPS: usize = Step::Picture as usize + 1;

/// A part of the work for the guest. The rest of the work of the processors is the answer of CranOS to an exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// A processor ran the code of the guest until it left.
    Inside,
    /// The guest or a device wrote to 2 MiB of the stored Linux for the first time, and CranOS copied them.
    Copy,
    /// The guest or a device used 2 MiB of empty memory for the first time.
    Empty,
    /// The guest had no work, and its processor waited without giving its core away.
    Wait,
    /// A read of the image waited until the desktop core took it. This time is a part of the time of the read.
    Taken,
    /// A read got its data from the memory on the core of the guest. This time is a part of the answer to an exit.
    Direct,
    /// A processor waited until another one gave the devices and the memory of the guest free. This time is a part
    /// of the answer to an exit.
    Lock,
}

const PARTS: [(Part, &str); 7] = [
    (Part::Inside, "runs of the guest"),
    (Part::Copy, "copies of 2 MiB"),
    (Part::Empty, "empty 2 MiB"),
    (Part::Wait, "short waits"),
    (Part::Taken, "reads waited for the desktop core"),
    (Part::Direct, "reads needed no desktop core"),
    (Part::Lock, "waits for another processor"),
];

/// A reason for which the guest leaves its processor. CranOS then works on an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The host needs its core for an interrupt.
    Intr,
    Vintr,
    Hlt,
    Io,
    Msr,
    X2apicMsr,
    HvApicMsr,
    SpecCtrlMsr,
    Cpuid,
    Vmmcall,
    /// The guest used a register of a device.
    Device,
    /// The guest used a register of a disk. A request begins with it, and the core of the guest copies the data here.
    Disk,
    /// The guest used memory that it did not have yet. This work holds the copies and the empty memory too.
    Memory,
    Other,
}

const STOPS: [(Stop, &str); 14] = [
    (Stop::Intr, "intr"),
    (Stop::Vintr, "vintr"),
    (Stop::Hlt, "hlt"),
    (Stop::Io, "io"),
    (Stop::Msr, "msr"),
    (Stop::X2apicMsr, "x2apic_msr"),
    (Stop::HvApicMsr, "hv_apic_msr"),
    (Stop::SpecCtrlMsr, "spec_ctrl_msr"),
    (Stop::Cpuid, "cpuid"),
    (Stop::Vmmcall, "vmmcall"),
    (Stop::Device, "device"),
    (Stop::Disk, "disk"),
    (Stop::Memory, "memory"),
    (Stop::Other, "other"),
];

const DEVICES: core::ops::Range<u64> = 0xC000_0000..0x1_0000_0000;

impl Stop {
    /// `code` is the reason of the processor, `address` belongs to a stop for memory, and `msr` to one for a
    /// register of the processor. The caller knows which devices are disks.
    pub fn of(code: u64, address: u64, msr: u32) -> Self {
        match code {
            0x60 | 0x61 => Self::Intr,
            0x64 => Self::Vintr,
            0x72 => Self::Cpuid,
            0x78 => Self::Hlt,
            0x7B => Self::Io,
            0x7C if (0x800..0x900).contains(&msr) => Self::X2apicMsr,
            0x7C if (0x4000_0070..=0x4000_0072).contains(&msr) => Self::HvApicMsr,
            0x7C if matches!(msr, 0x48 | 0x49) => Self::SpecCtrlMsr,
            0x7C => Self::Msr,
            0x81 => Self::Vmmcall,
            0x400 if DEVICES.contains(&address) => Self::Device,
            0x400 => Self::Memory,
            _ => Self::Other,
        }
    }

    /// Like [`Self::of`], also classifying 64-bit PCI BAR nested-page faults (`disk_bar` as
    /// [`Self::Disk`], `device_bar` as [`Self::Device`]) when a guest places MMIO above 4 GiB.
    pub fn of_with_bars(
        code: u64,
        address: u64,
        msr: u32,
        disk_bar: Option<core::ops::Range<u64>>,
        device_bar: Option<core::ops::Range<u64>>,
    ) -> Self {
        if code == 0x400 {
            if disk_bar.is_some_and(|range| range.contains(&address)) {
                return Self::Disk;
            }
            if device_bar.is_some_and(|range| range.contains(&address)) {
                return Self::Device;
            }
        }
        Self::of(code, address, msr)
    }
}

/// A request of a program to the graphics card. The driver of the card runs in another guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// The program gets memory of the card.
    Memory,
    /// The memory of the card appears in the program.
    Map,
    /// Commands. One with a fence has its answer after the work of the card.
    Commands,
    Other,
}

const REQUESTS: [(Request, &str); 4] = [
    (Request::Memory, "memory"),
    (Request::Map, "map"),
    (Request::Commands, "commands"),
    (Request::Other, "other"),
];

impl Request {
    /// `kind` is the number of a request in the virtio standard.
    pub fn of(kind: u32) -> Self {
        match kind {
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB => Self::Memory,
            VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB => Self::Map,
            VIRTIO_GPU_CMD_SUBMIT_3D => Self::Commands,
            _ => Self::Other,
        }
    }
}

type Counts = (AtomicU64, AtomicU64);

/// The size of a request to the image. Each kind holds the requests up to its number of bytes.
const SIZES: [(u64, &str); 6] = [
    (4 << 10, "up to 4 KiB"),
    (16 << 10, "up to 16 KiB"),
    (64 << 10, "up to 64 KiB"),
    (256 << 10, "up to 256 KiB"),
    (1 << 20, "up to 1 MiB"),
    (u64::MAX, "above 1 MiB"),
];

/// Writes each kind of work with its count and its time. The one with the most time comes first.
fn push_counts<const N: usize>(line: &mut String, counts: &[Counts; N], names: [&str; N]) {
    let mut nr = 0;
    let mut all = names.map(|name| {
        let (count, time) = &counts[nr];
        nr += 1;
        (time.load(Relaxed), count.load(Relaxed), name)
    });
    all.sort_unstable_by(|a, b| b.cmp(a));
    for (time, count, name) in all.into_iter().filter(|(_, count, _)| *count != 0) {
        line.push(' ');
        line.push_str(name);
        line.push(' ');
        push_u64_dec(line, count);
        line.push_str(" in ");
        push_ms(line, time);
        line.push(',');
    }
    line.pop();
}

fn push_ms(line: &mut String, ns: u64) {
    push_u64_dec(line, ns / 1_000_000);
    line.push('.');
    push_u64_dec(line, ns / 100_000 % 10);
    line.push_str(" ms");
}

const WAITS: usize = 8;
const LONG_WAIT_US: u64 = 2_000;
const SHORT_WORK_US: u64 = 500;
const NO_VECTOR: u8 = 0;
const PICTURE: u8 = 1;
/// Linux gives its own timer this number.
const LINUX_TIMER: u8 = 0xEC;
/// The old interrupt controller of a Linux guest has these numbers.
const LINUX_DEVICES: core::ops::RangeInclusive<u8> = 0x30..=0x3F;
/// One processor of a Linux guest wakes another one with these numbers.
const LINUX_CALLS: core::ops::RangeInclusive<u8> = 0xFB..=0xFD;

/// The kinds of events that end a wait. The devices follow the first five kinds.
const ENDS: [&str; 21] = [
    "a step without an interrupt:",
    "the picture:",
    "the timer:",
    "another processor:",
    "other interrupts:",
    "device 0:",
    "device 1:",
    "device 2:",
    "device 3:",
    "device 4:",
    "device 5:",
    "device 6:",
    "device 7:",
    "device 8:",
    "device 9:",
    "device 10:",
    "device 11:",
    "device 12:",
    "device 13:",
    "device 14:",
    "device 15:",
];

/// The requests without an answer at the begin of a wait. No processor of the guest can make a request in a wait.
const OPEN: [&str; 4] = ["nothing:", "the card:", "a disk:", "the card and a disk:"];
const OPEN_CARD: u8 = 1;
const OPEN_DISK: u8 = 2;

/// The place of `end` in [`ENDS`].
fn kind_of_end(end: u8, numbers: Numbers) -> usize {
    match end {
        NO_VECTOR => 0,
        PICTURE => 1,
        LINUX_TIMER if numbers == Numbers::Linux => 2,
        call if numbers == Numbers::Linux && LINUX_CALLS.contains(&call) => 3,
        line if numbers == Numbers::Linux && LINUX_DEVICES.contains(&line) => {
            5 + usize::from(line - LINUX_DEVICES.start())
        }
        _ => 4,
    }
}

#[inline]
fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u8_prefixed(out: &mut String, v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if v >= 16 {
        let pair = [HEX[(v >> 4) as usize], HEX[(v & 0x0F) as usize]];
        if let Ok(s) = core::str::from_utf8(&pair) {
            out.push_str(s);
        }
    } else {
        out.push(HEX[v as usize] as char);
    }
}

/// The time in us, the begin in ms, the open requests of most of the time, the pieces and the event that ended most of
/// the time.
#[derive(Clone, Copy)]
struct Wait(u64);

impl Wait {
    fn new(from_ms: u64, us: u64, pieces: u64, open: u8, end: u8) -> Self {
        Self(
            us.min(0x3F_FFFF) << 42
                | from_ms.min(0xFFFF) << 26
                | u64::from(open & 3) << 24
                | pieces.min(0xFFFF) << 8
                | u64::from(end),
        )
    }

    fn write_into(self, out: &mut String, numbers: Numbers) {
        let (ms, from, pieces) = (
            (self.0 >> 42) / 1000,
            self.0 >> 26 & 0xFFFF,
            self.0 >> 8 & 0xFFFF,
        );
        push_u64_dec(out, ms);
        out.push_str(" ms");
        if pieces != 1 {
            out.push_str(" in ");
            push_u64_dec(out, pieces);
            out.push_str(if pieces == 0xFFFF {
                " or more pieces"
            } else {
                " pieces"
            });
        }
        out.push_str(" from ");
        push_u64_dec(out, from);
        out.push_str(if pieces == 1 {
            " until "
        } else {
            ", most until "
        });
        match self.0 as u8 {
            NO_VECTOR => out.push_str("a step without an interrupt"),
            PICTURE => out.push_str("the picture"),
            LINUX_TIMER if numbers == Numbers::Linux => out.push_str("the timer"),
            line if numbers == Numbers::Linux && LINUX_DEVICES.contains(&line) => {
                out.push_str("device ");
                push_u64_dec(out, u64::from(line - LINUX_DEVICES.start()));
            }
            call if numbers == Numbers::Linux && LINUX_CALLS.contains(&call) => {
                out.push_str("another processor");
            }
            other => {
                out.push_str("interrupt ");
                push_hex_u8_prefixed(out, other);
            }
        }
        out.push_str(match (self.0 >> 24) as u8 & 3 {
            OPEN_CARD => " with a request to the card",
            OPEN_DISK => " with a request to a disk",
            0 => "",
            _ => " with requests to the card and a disk",
        });
    }
}

/// What the numbers of the interrupts mean.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numbers {
    #[default]
    Linux,
    /// Another system chooses them at its own start.
    Unknown,
}

/// All processors of the guest and the desktop core write into it at the same time.
#[derive(Default)]
pub struct StartRecord {
    asked: u64,
    numbers: Numbers,
    steps: [AtomicU64; STEPS],
    reads: AtomicU64,
    read_bytes: AtomicU64,
    read_ns: AtomicU64,
    /// The requests to the image by their size, with their bytes.
    sizes: [Counts; SIZES.len()],
    pieces: AtomicU64,
    full: AtomicU64,
    room_ns: AtomicU64,
    copy_ns: AtomicU64,
    ran_ns: AtomicU64,
    /// The work of the cores that count their cycles, in cycles and in time.
    counted: Counts,
    clocks: [AtomicU64; 2],
    parts: [Counts; PARTS.len()],
    answers: [Counts; STOPS.len()],
    requests: [Counts; REQUESTS.len()],
    card_ns: AtomicU64,
    card_open: AtomicBool,
    awake: AtomicU64,
    asleep_since: AtomicU64,
    asleep_open: AtomicU8,
    waited_ns: AtomicU64,
    ends: [Counts; ENDS.len()],
    open: [Counts; OPEN.len()],
    waits: [AtomicU64; WAITS],
    last: LastWait,
}

/// The clock that CranOS wants from the cores. The heat of the processor limits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub mhz: u32,
    /// The cores can go above `mhz`.
    pub boost: bool,
    pub celsius: u8,
}

impl Clock {
    fn pack(self) -> u64 {
        1 << 63 | u64::from(self.boost) << 40 | u64::from(self.celsius) << 32 | u64::from(self.mhz)
    }

    fn unpack(value: u64) -> Option<Self> {
        (value != 0).then_some(Self {
            mhz: value as u32,
            boost: value >> 40 & 1 != 0,
            celsius: (value >> 32) as u8,
        })
    }

    fn write_into(self, out: &mut String) {
        push_u64_dec(out, u64::from(self.mhz));
        out.push_str(if self.boost {
            " MHz or more at "
        } else {
            " MHz at "
        });
        push_u64_dec(out, u64::from(self.celsius));
        out.push_str(" C");
    }
}

#[derive(Default)]
struct LastWait {
    from: AtomicU64,
    until: AtomicU64,
    ns: AtomicU64,
    pieces: AtomicU64,
    /// The time and the last number of each kind of event that ended a piece.
    ends: [(AtomicU64, AtomicU8); ENDS.len()],
    open: [AtomicU64; OPEN.len()],
}

impl LastWait {
    /// The event that ended most of the time.
    fn end(&self) -> u8 {
        let most = self.ends.iter().max_by_key(|(ns, _)| ns.load(Relaxed));
        most.map_or(NO_VECTOR, |(_, end)| end.load(Relaxed))
    }

    /// The requests that were open for most of the time.
    fn open(&self) -> u8 {
        let most =
            (0..OPEN.len() as u8).max_by_key(|&open| self.open[usize::from(open)].load(Relaxed));
        most.unwrap_or(0)
    }
}

impl StartRecord {
    pub fn new(asked_ns: u64) -> Self {
        Self {
            asked: asked_ns,
            ..Self::default()
        }
    }

    /// The guest is no Linux. Its record names only the parts that happened.
    pub fn of_other_system(asked_ns: u64) -> Self {
        Self {
            numbers: Numbers::Unknown,
            ..Self::new(asked_ns)
        }
    }

    /// The whole description of a start that reached its first picture.
    pub fn lines(&self) -> impl Iterator<Item = String> {
        [
            self.line(),
            self.stops(),
            self.waits(),
            self.ends(),
            self.clock(),
            self.card(),
            self.sizes(),
        ]
        .into_iter()
        .flatten()
    }

    /// Costs one load after the first time. Returns true at the first time.
    #[inline]
    pub fn mark(&self, step: Step, now: impl FnOnce() -> u64) -> bool {
        let at = &self.steps[step as usize];
        if at.load(Relaxed) != 0 {
            return false;
        }
        let now = now().max(1);
        if step == Step::Picture && self.awake.load(Relaxed) == 0 {
            self.end_wait(now, PICTURE);
        }
        at.compare_exchange(0, now, Relaxed, Relaxed).is_ok()
    }

    /// The time of the first picture.
    pub fn picture(&self) -> Option<u64> {
        Some(self.steps[Step::Picture as usize].load(Relaxed)).filter(|&at| at != 0)
    }

    /// The processor `cpu` of the guest has no work from now on. `disk` tells whether a disk works for the guest.
    #[inline]
    pub fn sleeps(&self, cpu: u8, disk: impl FnOnce() -> bool, now: impl FnOnce() -> u64) {
        let bit = 1 << (cpu & 63);
        if !self.is_over()
            && self.awake.load(Relaxed) & bit != 0
            && self.awake.fetch_and(!bit, Relaxed) == bit
        {
            let card = if self.card_open.load(Relaxed) {
                OPEN_CARD
            } else {
                0
            };
            self.asleep_open
                .store(card | if disk() { OPEN_DISK } else { 0 }, Relaxed);
            self.asleep_since.store(now().max(1), Relaxed);
        }
    }

    /// The processor `cpu` of the guest runs now. `vector` is the interrupt that it gets with this step.
    #[inline]
    pub fn works(&self, cpu: u8, vector: impl FnOnce() -> Option<u8>, now: impl FnOnce() -> u64) {
        let bit = 1 << (cpu & 63);
        if !self.is_over()
            && self.awake.load(Relaxed) & bit == 0
            && self.awake.fetch_or(bit, Relaxed) == 0
        {
            self.end_wait(now(), vector().unwrap_or(NO_VECTOR));
        }
    }

    fn end_wait(&self, now: u64, end: u8) {
        let since = self.asleep_since.swap(0, Relaxed);
        if since == 0 {
            return;
        }
        let (ns, last) = (now.saturating_sub(since), &self.last);
        self.waited_ns.fetch_add(ns, Relaxed);
        let kind = kind_of_end(end, self.numbers);
        let (count, time) = &self.ends[kind];
        count.fetch_add(1, Relaxed);
        time.fetch_add(ns, Relaxed);
        let open = usize::from(self.asleep_open.load(Relaxed) & 3);
        let (count, time) = &self.open[open];
        count.fetch_add(1, Relaxed);
        time.fetch_add(ns, Relaxed);
        if since.saturating_sub(last.until.load(Relaxed)) / 1000 >= SHORT_WORK_US {
            if let (Some(wait), Some(least)) = (
                self.last_wait(),
                self.waits.iter().min_by_key(|wait| wait.load(Relaxed)),
            ) {
                least.fetch_max(wait, Relaxed);
            }
            last.from.store(since, Relaxed);
            last.ns.store(0, Relaxed);
            last.pieces.store(0, Relaxed);
            last.ends.iter().for_each(|(ns, _)| ns.store(0, Relaxed));
            last.open.iter().for_each(|ns| ns.store(0, Relaxed));
        }
        last.until.store(now, Relaxed);
        last.ns.fetch_add(ns, Relaxed);
        last.pieces.fetch_add(1, Relaxed);
        last.ends[kind].0.fetch_add(ns, Relaxed);
        last.ends[kind].1.store(end, Relaxed);
        last.open[open].fetch_add(ns, Relaxed);
    }

    fn last_wait(&self) -> Option<u64> {
        let (last, us) = (&self.last, self.last.ns.load(Relaxed) / 1000);
        let from = last.from.load(Relaxed).saturating_sub(self.asked) / 1_000_000;
        (us >= LONG_WAIT_US)
            .then(|| Wait::new(from, us, last.pieces.load(Relaxed), last.open(), last.end()).0)
    }

    /// Describes the times in which no processor of the guest worked. The longest one comes first.
    pub fn waits(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let mut waits = [0u64; WAITS + 1];
        for (dst, src) in waits[..WAITS].iter_mut().zip(&self.waits) {
            *dst = src.load(Relaxed);
        }
        waits[WAITS] = self.last_wait().unwrap_or(0);
        waits.sort_unstable_by(|a, b| b.cmp(a));
        let mut line = String::with_capacity(256);
        line.push_str("no processor worked for ");
        push_u64_dec(&mut line, self.waited_ns.load(Relaxed) / 1_000_000);
        line.push_str(" ms");
        for (nr, &wait) in waits[..WAITS].iter().filter(|&&wait| wait != 0).enumerate() {
            line.push_str(if nr == 0 { ": " } else { ", " });
            Wait(wait).write_into(&mut line, self.numbers);
        }
        Some(line)
    }

    /// Sums all waits of [`Self::waits`] by the event that ended them and by the open requests, also the short ones.
    /// A helper that looks for work each millisecond cuts a long wait into pieces, so the open requests show what
    /// the program waits for. An event from another
    /// processor means that this processor went to sleep before the woken one ran, so nobody worked on the way. The
    /// numbers of another system have no known meaning, so it has no such line.
    pub fn ends(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let count: u64 = self.ends.iter().map(|(count, _)| count.load(Relaxed)).sum();
        if count == 0 || self.numbers == Numbers::Unknown {
            return None;
        }
        let mut line = String::with_capacity(192);
        line.push_str("these ");
        push_u64_dec(&mut line, count);
        line.push_str(" waits by their end:");
        push_counts(&mut line, &self.ends, ENDS);
        line.push_str(". Open requests in them:");
        push_counts(&mut line, &self.open, OPEN);
        Some(line)
    }

    /// Nobody waits for a guest without a request, for example the one with the driver of the card. It never counts.
    #[inline]
    pub fn is_over(&self) -> bool {
        self.asked == 0 || self.at(Step::Picture).is_some()
    }

    fn at(&self, step: Step) -> Option<u64> {
        Some(self.steps[step as usize].load(Relaxed)).filter(|at| *at != 0)
    }

    /// The guest got `bytes` from the image of the program after `ns`. The work after the first picture does not count.
    pub fn read(&self, bytes: u64, ns: u64) {
        if self.is_over() {
            return;
        }
        self.reads.fetch_add(1, Relaxed);
        self.read_bytes.fetch_add(bytes, Relaxed);
        self.read_ns.fetch_add(ns, Relaxed);
    }

    /// The guest has the whole answer to one request of `bytes` to the image. Its memory for them lies in `pieces`
    /// places. `full`: the guest cannot name more places in one request.
    pub fn answered_read(&self, bytes: u64, pieces: u64, full: bool) {
        if self.is_over() {
            return;
        }
        let kind = SIZES
            .iter()
            .position(|&(most, _)| bytes <= most)
            .unwrap_or(SIZES.len() - 1);
        let (count, sum) = &self.sizes[kind];
        count.fetch_add(1, Relaxed);
        sum.fetch_add(bytes, Relaxed);
        self.pieces.fetch_add(pieces, Relaxed);
        self.full.fetch_add(u64::from(full), Relaxed);
    }

    /// Data of the image came into the memory of the guest. `room_ns` is the time in which this memory became
    /// ready, and `copy_ns` is the time of the copy alone.
    pub fn copied(&self, room_ns: u64, copy_ns: u64) {
        if self.is_over() {
            return;
        }
        self.room_ns.fetch_add(room_ns, Relaxed);
        self.copy_ns.fetch_add(copy_ns, Relaxed);
    }

    /// Describes the requests to the image. A start without one has no line.
    pub fn sizes(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let count: u64 = self
            .sizes
            .iter()
            .map(|(count, _)| count.load(Relaxed))
            .sum();
        if count == 0 {
            return None;
        }
        let mut line = String::with_capacity(256);
        push_u64_dec(&mut line, count);
        line.push_str(" requests to the image:");
        for ((count, bytes), (_, name)) in self.sizes.iter().zip(SIZES) {
            let count = count.load(Relaxed);
            if count == 0 {
                continue;
            }
            line.push(' ');
            push_u64_dec(&mut line, count);
            line.push(' ');
            line.push_str(name);
            line.push_str(" with ");
            push_u64_dec(&mut line, bytes.load(Relaxed) >> 10);
            line.push_str(" KiB,");
        }
        line.pop();
        line.push_str(". Their memory lies in ");
        push_u64_dec(&mut line, self.pieces.load(Relaxed));
        line.push_str(" places, ");
        push_u64_dec(&mut line, self.full.load(Relaxed));
        line.push_str(" requests are full. The copy took ");
        push_ms(&mut line, self.copy_ns.load(Relaxed));
        line.push_str(", the memory for it ");
        push_ms(&mut line, self.room_ns.load(Relaxed));
        Some(line)
    }

    /// The count of this core for [`StartRecord::ran`]. Nobody reads it after the first picture.
    #[inline]
    pub fn cycles(&self, count: impl FnOnce() -> Option<u64>) -> Option<u64> {
        (!self.is_over()).then(count).flatten()
    }

    /// A processor of the guest worked for `ns`. Two processors count twice. `cycles` is the count of its core
    /// for the same time, if the core has one.
    #[inline]
    pub fn ran(&self, ns: u64, cycles: Option<u64>) {
        if self.is_over() {
            return;
        }
        self.ran_ns.fetch_add(ns, Relaxed);
        if let Some(cycles) = cycles {
            self.counted.0.fetch_add(cycles, Relaxed);
            self.counted.1.fetch_add(ns, Relaxed);
        }
    }

    /// The wanted clock now. The record keeps the first one and the last one before the picture.
    #[inline]
    pub fn wants(&self, clock: impl FnOnce() -> Clock) {
        if self.is_over() {
            return;
        }
        let clock = clock().pack();
        let _ = self.clocks[0].compare_exchange(0, clock, Relaxed, Relaxed);
        self.clocks[1].store(clock, Relaxed);
    }

    /// Describes the real clock of the cores next to the wanted one. A core without a count has no line.
    pub fn clock(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let (cycles, ns) = (self.counted.0.load(Relaxed), self.counted.1.load(Relaxed));
        let mhz = (u128::from(cycles) * 1000).checked_div(u128::from(ns))?;
        let mut line = String::with_capacity(128);
        line.push_str("the processors worked at ");
        push_u64_dec(&mut line, mhz as u64);
        line.push_str(" MHz");
        let [first, last] =
            [&self.clocks[0], &self.clocks[1]].map(|clock| Clock::unpack(clock.load(Relaxed)));
        if let (Some(first), Some(last)) = (first, last) {
            line.push_str(", CranOS wanted first ");
            first.write_into(&mut line);
            line.push_str(" and last ");
            last.write_into(&mut line);
        }
        Some(line)
    }

    /// `ns` is the time since the begin of this part. After the first picture this costs one load.
    #[inline]
    pub fn part(&self, part: Part, ns: impl FnOnce() -> u64) {
        if self.is_over() {
            return;
        }
        let (count, time) = &self.parts[part as usize];
        count.fetch_add(1, Relaxed);
        time.fetch_add(ns(), Relaxed);
    }

    /// CranOS answered a stop after `ns`. The guest runs again now, or it waits.
    #[inline]
    pub fn answered(&self, stop: Stop, ns: u64) {
        if self.is_over() {
            return;
        }
        let (count, time) = &self.answers[stop as usize];
        count.fetch_add(1, Relaxed);
        time.fetch_add(ns, Relaxed);
    }

    /// Describes the stops of a start that reached its first picture. The one with the most work comes first.
    pub fn stops(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let mut line = String::with_capacity(256);
        line.push_str("work of CranOS for the stops of the guest:");
        push_counts(&mut line, &self.answers, STOPS.map(|(_, name)| name));
        Some(line)
    }

    /// The program has the answer of the card `ns` after its request.
    pub fn requested(&self, request: Request, ns: u64) {
        if self.is_over() {
            return;
        }
        let (count, time) = &self.requests[request as usize];
        count.fetch_add(1, Relaxed);
        time.fetch_add(ns, Relaxed);
    }

    /// The program made a request to the card, and no other one was open.
    pub fn card_asked(&self) {
        self.card_open.store(true, Relaxed);
    }

    /// The program had at least one request without an answer for the last `ns`. Now it has none.
    pub fn card_worked(&self, ns: u64) {
        self.card_open.store(false, Relaxed);
        if !self.is_over() {
            self.card_ns.fetch_add(ns, Relaxed);
        }
    }

    /// Describes the requests to the card. A program without the card has no line.
    pub fn card(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        self.requests
            .iter()
            .find(|(count, _)| count.load(Relaxed) != 0)?;
        let mut line = String::with_capacity(160);
        line.push_str("the card had a request for ");
        push_ms(&mut line, self.card_ns.load(Relaxed));
        line.push(':');
        push_counts(&mut line, &self.requests, REQUESTS.map(|(_, name)| name));
        Some(line)
    }

    /// Describes a start that reached its first picture. A step that did not happen has no number.
    pub fn line(&self) -> Option<String> {
        let ms = |ns: u64| ns / 1_000_000;
        let after = |step| self.at(step).map(|at| ms(at.saturating_sub(self.asked)));
        let picture = after(Step::Picture).filter(|_| self.asked != 0)?;
        let mut line = String::with_capacity(288);
        line.push_str("first picture after ");
        push_u64_dec(&mut line, picture);
        line.push_str(" ms:");
        for (step, name) in [
            (Step::Runs, "guest runs"),
            (Step::Read, "first read"),
            (Step::Told, "told the system"),
            (Step::Opened, "program opened"),
            (Step::Window, "window"),
        ] {
            if matches!(step, Step::Told | Step::Opened) && self.at(step).is_none() {
                continue;
            }
            line.push(' ');
            line.push_str(name);
            line.push(' ');
            match after(step) {
                Some(at) => push_u64_dec(&mut line, at),
                None => line.push('-'),
            }
            line.push(',');
        }
        line.push(' ');
        push_u64_dec(&mut line, self.reads.load(Relaxed));
        line.push_str(" reads with ");
        push_u64_dec(&mut line, self.read_bytes.load(Relaxed) >> 10);
        line.push_str(" KiB took ");
        push_u64_dec(&mut line, ms(self.read_ns.load(Relaxed)));
        line.push_str(" ms, processors worked ");
        push_u64_dec(&mut line, ms(self.ran_ns.load(Relaxed)));
        line.push_str(" ms");
        for (part, name) in PARTS {
            let (count, time) = &self.parts[part as usize];
            let count = count.load(Relaxed);
            if count == 0 && (part == Part::Lock || self.numbers == Numbers::Unknown) {
                continue;
            }
            line.push_str(", ");
            push_u64_dec(&mut line, count);
            line.push(' ');
            line.push_str(name);
            line.push(' ');
            push_u64_dec(&mut line, ms(time.load(Relaxed)));
            line.push_str(" ms");
        }
        Some(line)
    }
}
