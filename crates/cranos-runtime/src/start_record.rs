//! The steps of the start of a guest, from the request of a person to the first picture.
//!
//! A slow start can wait for the disk, for a processor or for the program itself. The time of the first
//! picture alone does not tell these cases apart.
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

/// Each step counts once, at its first time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The memory and the processors of the guest are ready.
    Runs,
    /// The first data from the image of the program reached the guest.
    Read,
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
}

const PARTS: [(Part, &str); 5] = [
    (Part::Inside, "runs of the guest"),
    (Part::Copy, "copies of 2 MiB"),
    (Part::Empty, "empty 2 MiB"),
    (Part::Wait, "short waits"),
    (Part::Taken, "reads waited for the desktop core"),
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
    Cpuid,
    Vmmcall,
    /// The guest used a register of a device. A request to a disk begins with it.
    Device,
    /// The guest used memory that it did not have yet. This work holds the copies and the empty memory too.
    Memory,
    Other,
}

const STOPS: [(Stop, &str); 11] = [
    (Stop::Intr, "intr"),
    (Stop::Vintr, "vintr"),
    (Stop::Hlt, "hlt"),
    (Stop::Io, "io"),
    (Stop::Msr, "msr"),
    (Stop::X2apicMsr, "x2apic_msr"),
    (Stop::Cpuid, "cpuid"),
    (Stop::Vmmcall, "vmmcall"),
    (Stop::Device, "device"),
    (Stop::Memory, "memory"),
    (Stop::Other, "other"),
];

/// The registers of all devices lie here. The guest has no memory at these addresses.
const DEVICES: core::ops::Range<u64> = 0xC000_0000..0x1_0000_0000;

impl Stop {
    /// `code` is the reason of the processor, `address` belongs to a stop for memory, and `msr` to one for a
    /// register of the processor.
    pub fn of(code: u64, address: u64, msr: u32) -> Self {
        match code {
            0x60 | 0x61 => Self::Intr,
            0x64 => Self::Vintr,
            0x72 => Self::Cpuid,
            0x78 => Self::Hlt,
            0x7B => Self::Io,
            0x7C if (0x800..0x900).contains(&msr) => Self::X2apicMsr,
            0x7C => Self::Msr,
            0x81 => Self::Vmmcall,
            0x400 if DEVICES.contains(&address) => Self::Device,
            0x400 => Self::Memory,
            _ => Self::Other,
        }
    }
}

/// A record keeps this many of its longest waits.
const WAITS: usize = 8;
/// A shorter wait counts for the sum alone.
const LONG_WAIT_US: u64 = 2_000;
/// A program that looks every few milliseconds for a file still waits. A shorter work between two waits joins them.
const SHORT_WORK_US: u64 = 500;
/// What ended a wait when it was no interrupt.
const NO_VECTOR: u8 = 0;
const PICTURE: u8 = 1;

/// A time in which no processor of the guest worked. The longest one is the largest number.
#[derive(Clone, Copy)]
struct Wait(u64);

impl Wait {
    fn new(from_us: u64, us: u64, pieces: u64, end: u8) -> Self {
        Self(us.min(0xFF_FFFF) << 40 | from_us.min(0x3FF_FFFF) << 14 | pieces.min(0x3F) << 8 | u64::from(end))
    }

    fn describe(self) -> String {
        let (ms, from) = ((self.0 >> 40) / 1000, (self.0 >> 14 & 0x3FF_FFFF) / 1000);
        let pieces = match self.0 >> 8 & 0x3F {
            1 => String::new(),
            0x3F => String::from(" in 63 or more pieces"),
            pieces => format!(" in {pieces} pieces"),
        };
        let end = match self.0 as u8 {
            NO_VECTOR => String::from("a step without an interrupt"),
            PICTURE => String::from("the picture"),
            // Linux gives its own timer this number, and the old interrupt controller the numbers from 0x30.
            0xEC => String::from("the timer"),
            line @ 0x30..=0x3F => format!("device {}", line - 0x30),
            other => format!("interrupt {other:#x}"),
        };
        format!("{ms} ms{pieces} from {from} until {end}")
    }
}

/// All processors of the guest and the desktop core write into it at the same time.
#[derive(Default)]
pub struct StartRecord {
    asked: u64,
    steps: [AtomicU64; STEPS],
    reads: AtomicU64,
    read_bytes: AtomicU64,
    read_ns: AtomicU64,
    ran_ns: AtomicU64,
    /// The number and the time of each [`Part`].
    parts: [(AtomicU64, AtomicU64); PARTS.len()],
    /// The number and the time of the answers to each [`Stop`].
    answers: [(AtomicU64, AtomicU64); STOPS.len()],
    /// One bit for each processor of the guest that has work.
    awake: AtomicU64,
    /// The time at which the last processor went to sleep, or 0.
    asleep_since: AtomicU64,
    waited_ns: AtomicU64,
    waits: [AtomicU64; WAITS],
    /// The wait that can still go on after a short work.
    last: LastWait,
}

/// Only the processor that ends a wait writes here.
#[derive(Default)]
struct LastWait {
    from: AtomicU64,
    until: AtomicU64,
    ns: AtomicU64,
    pieces: AtomicU64,
    end: AtomicU8,
}

impl StartRecord {
    pub fn new(asked_ns: u64) -> Self {
        Self { asked: asked_ns, ..Self::default() }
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

    /// The processor `cpu` of the guest has no work from now on.
    #[inline]
    pub fn sleeps(&self, cpu: u8, now: impl FnOnce() -> u64) {
        let bit = 1 << (cpu & 63);
        if !self.is_over() && self.awake.load(Relaxed) & bit != 0 && self.awake.fetch_and(!bit, Relaxed) == bit {
            self.asleep_since.store(now().max(1), Relaxed);
        }
    }

    /// The processor `cpu` of the guest runs now. `vector` is the interrupt that it gets with this step.
    #[inline]
    pub fn works(&self, cpu: u8, vector: impl FnOnce() -> Option<u8>, now: impl FnOnce() -> u64) {
        let bit = 1 << (cpu & 63);
        if !self.is_over() && self.awake.load(Relaxed) & bit == 0 && self.awake.fetch_or(bit, Relaxed) == 0 {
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
        if since.saturating_sub(last.until.load(Relaxed)) / 1000 >= SHORT_WORK_US {
            if let (Some(wait), Some(least)) =
                (self.last_wait(), self.waits.iter().min_by_key(|wait| wait.load(Relaxed)))
            {
                least.fetch_max(wait, Relaxed);
            }
            last.from.store(since, Relaxed);
            last.ns.store(0, Relaxed);
            last.pieces.store(0, Relaxed);
        }
        last.until.store(now, Relaxed);
        last.ns.fetch_add(ns, Relaxed);
        last.pieces.fetch_add(1, Relaxed);
        last.end.store(end, Relaxed);
    }

    fn last_wait(&self) -> Option<u64> {
        let (last, us) = (&self.last, self.last.ns.load(Relaxed) / 1000);
        let from = last.from.load(Relaxed).saturating_sub(self.asked) / 1000;
        (us >= LONG_WAIT_US).then(|| Wait::new(from, us, last.pieces.load(Relaxed), last.end.load(Relaxed)).0)
    }

    /// Describes the times in which no processor of the guest worked. The longest one comes first.
    pub fn waits(&self) -> Option<String> {
        self.at(Step::Picture).filter(|_| self.asked != 0)?;
        let mut waits: Vec<u64> = self.waits.iter().map(|wait| wait.load(Relaxed)).chain(self.last_wait()).collect();
        waits.sort_unstable_by(|a, b| b.cmp(a));
        waits.truncate(WAITS);
        let mut line = format!("no processor worked for {} ms", self.waited_ns.load(Relaxed) / 1_000_000);
        for (nr, wait) in waits.into_iter().filter(|wait| *wait != 0).enumerate() {
            line += if nr == 0 { ": " } else { ", " };
            line += &Wait(wait).describe();
        }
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

    /// A processor of the guest worked for `ns`. Two processors count twice.
    #[inline]
    pub fn ran(&self, ns: u64) {
        if self.is_over() {
            return;
        }
        self.ran_ns.fetch_add(ns, Relaxed);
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
        let mut stops = STOPS.map(|(stop, name)| {
            let (count, time) = &self.answers[stop as usize];
            (time.load(Relaxed), count.load(Relaxed), name)
        });
        stops.sort_unstable_by(|a, b| b.cmp(a));
        let mut line = String::from("work of CranOS for the stops of the guest:");
        for (time, count, name) in stops.into_iter().filter(|(_, count, _)| *count != 0) {
            line += &format!(" {name} {count} in {}.{} ms,", time / 1_000_000, time / 100_000 % 10);
        }
        line.pop();
        Some(line)
    }

    /// Describes a start that reached its first picture. A step that did not happen has no number.
    pub fn line(&self) -> Option<String> {
        let ms = |ns: u64| ns / 1_000_000;
        let after = |step| self.at(step).map(|at| ms(at.saturating_sub(self.asked)));
        let picture = after(Step::Picture).filter(|_| self.asked != 0)?;
        let mut line = format!("first picture after {picture} ms:");
        for (step, name) in [(Step::Runs, "guest runs"), (Step::Read, "first read"), (Step::Window, "window")] {
            match after(step) {
                Some(at) => line += &format!(" {name} {at},"),
                None => line += &format!(" {name} -,"),
            }
        }
        line += &format!(
            " {} reads with {} KiB took {} ms, processors worked {} ms",
            self.reads.load(Relaxed),
            self.read_bytes.load(Relaxed) >> 10,
            ms(self.read_ns.load(Relaxed)),
            ms(self.ran_ns.load(Relaxed)),
        );
        for (part, name) in PARTS {
            let (count, time) = &self.parts[part as usize];
            line += &format!(", {} {name} {} ms", count.load(Relaxed), ms(time.load(Relaxed)));
        }
        Some(line)
    }
}
