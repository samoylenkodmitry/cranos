//! The steps of the start of a guest, from the request of a person to the first picture.
//!
//! A slow start can wait for the disk, for a processor or for the program itself. The numbers of the first
//! picture alone do not tell these cases apart.
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Each step counts once, at its first time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The memory and the processors of the guest are ready.
    Runs,
    /// The guest took the command that starts the program.
    Command,
    /// The first data from the image of the program reached the guest.
    Read,
    /// The program described its first window.
    Window,
}

const STEPS: [(Step, &str); 4] =
    [(Step::Runs, "guest runs"), (Step::Command, "command"), (Step::Read, "first read"), (Step::Window, "window")];

/// All processors of the guest and the desktop core write into it at the same time.
#[derive(Default)]
pub struct StartRecord {
    asked: u64,
    steps: [AtomicU64; STEPS.len()],
    reads: AtomicU64,
    read_bytes: AtomicU64,
    read_ns: AtomicU64,
    ran_ns: AtomicU64,
}

impl StartRecord {
    pub fn new(asked_ns: u64) -> Self {
        Self { asked: asked_ns, ..Self::default() }
    }

    /// Costs one load after the first time.
    #[inline]
    pub fn mark(&self, step: Step, now: impl FnOnce() -> u64) {
        let at = &self.steps[step as usize];
        if at.load(Relaxed) == 0 {
            let _ = at.compare_exchange(0, now().max(1), Relaxed, Relaxed);
        }
    }

    /// The guest got `bytes` from the image of the program after `ns`.
    pub fn read(&self, bytes: u64, ns: u64) {
        self.reads.fetch_add(1, Relaxed);
        self.read_bytes.fetch_add(bytes, Relaxed);
        self.read_ns.fetch_add(ns, Relaxed);
    }

    /// A processor of the guest worked for `ns`. Two processors count twice.
    #[inline]
    pub fn ran(&self, ns: u64) {
        self.ran_ns.fetch_add(ns, Relaxed);
    }

    /// Describes the start at its first picture. A step that did not happen has no number.
    pub fn line(&self, now: u64) -> String {
        let ms = |ns: u64| ns / 1_000_000;
        let mut line = format!("first picture after {} ms:", ms(now.saturating_sub(self.asked)));
        for (step, name) in STEPS {
            match self.steps[step as usize].load(Relaxed) {
                0 => line += &format!(" {name} -,"),
                at => line += &format!(" {name} {},", ms(at.saturating_sub(self.asked))),
            }
        }
        line + &format!(
            " {} reads with {} KiB took {} ms, processors worked {} ms",
            self.reads.load(Relaxed),
            self.read_bytes.load(Relaxed) >> 10,
            ms(self.read_ns.load(Relaxed)),
            ms(self.ran_ns.load(Relaxed)),
        )
    }
}
