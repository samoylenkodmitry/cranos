//! The rules for the start of a guest: its window needs a place, and its memory must be there.
//!
//! A guest takes its memory in small parts, so the free memory of this moment is not free for a new
//! guest. Each running program holds a reserve. A new program gets what is left, or it does not start.
//! So no running program loses memory for a new one.

use alloc::vec::Vec;

/// All places for the windows of guests are taken.
pub const TOO_MANY: &str = "too many programs are open. Close one and try again.";
/// A build that a person can use and the picture of another computer take the common window alone.
pub const TAKES_ALL: &str = "the window of a build or of another computer takes no other guest beside it";

/// Decides if one more guest gets a window. `open` guests have one or wait for it. `alone`: one of them
/// takes no other guest beside it, or the new one does. A guest without a window runs for nobody, so the
/// start ends with this reason.
pub fn window_place(open: usize, places: usize, alone: bool) -> Result<(), &'static str> {
    match (alone, open < places) {
        (true, _) => Err(TAKES_ALL),
        (false, false) => Err(TOO_MANY),
        (false, true) => Ok(()),
    }
}

/// Nine of ten Linux programs never take more than this from their start until their end. The common
/// Linux and the copy of a closed program are not part of it, because the guests share them.
///
/// These numbers come from the lines `[guest-ram]` of four runs of `scripts/test_work_day_boot.py --case day`
/// in the emulator on 25 December 2026. 42 guests showed a picture:
///
/// | MiB | median | nine of ten below | largest |
/// | --- | --- | --- | --- |
/// | until the end | 324 | 1122 | 1154 |
/// | growth after the first picture | 76 | 336 | 578 |
const LINUX_MOST: u64 = 1152 << 20;

/// Nine of ten Linux programs take less than this after their first picture.
pub const LINUX_GROWTH: u64 = 384 << 20;

/// A Linux program can take this much until its first picture.
pub const LINUX_START: u64 = LINUX_MOST - LINUX_GROWTH;

/// What a guest takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    /// Until the first picture.
    pub start: u64,
    /// After it, for each program in the guest.
    pub growth: u64,
}

impl Need {
    pub const LINUX: Self = Self { start: LINUX_START, growth: LINUX_GROWTH };

    pub fn total(self) -> u64 {
        self.start + self.growth
    }
}

/// The memory that a new guest can use at this moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// Nobody uses it.
    pub free: u64,
    /// The copies of closed programs that are complete on a disk, and the stored systems that CranOS can
    /// make again. They can leave the memory at once. The copy of a program without its place on a disk
    /// is used memory, also while CranOS still writes it.
    pub saved_copies: u64,
}

#[derive(Clone, Copy, Debug)]
struct Guest {
    id: u64,
    need: Need,
    /// The guest still takes the memory for its start.
    starts: bool,
    programs: u64,
    /// The guest took this much of its growth already.
    grown: u64,
}

impl Guest {
    fn reserve(&self) -> u64 {
        let start = if self.starts { self.need.start } else { 0 };
        start + (self.need.growth * self.programs).saturating_sub(self.grown)
    }
}

/// The reserves of all guests.
#[derive(Debug, Default)]
pub struct Reserves(Vec<Guest>);

impl Reserves {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// The memory that belongs to the guests, although they do not use it yet.
    pub fn held(&self) -> u64 {
        self.0.iter().map(Guest::reserve).sum()
    }

    /// Returns how much memory is missing for a program with this need. Zero means that it can start. The
    /// later growth of the new program counts too, or it takes the reserve of an older one.
    pub fn missing(&self, need: Need, memory: Memory) -> u64 {
        (need.total() + self.held()).saturating_sub(memory.free + memory.saved_copies)
    }

    /// Adds the reserve of a new guest. Without enough memory nothing changes, and the error has the
    /// missing bytes.
    pub fn claim(&mut self, id: u64, need: Need, memory: Memory) -> Result<(), u64> {
        match self.missing(need, memory) {
            0 => {
                self.0.push(Guest { id, need, starts: true, programs: 1, grown: 0 });
                Ok(())
            }
            missing => Err(missing),
        }
    }

    /// The guest has the memory for its start. From now on the free memory does not contain it.
    pub fn started(&mut self, id: u64) {
        self.of(id).for_each(|guest| guest.starts = false);
    }

    /// The guest has this much more memory than at its first picture. The free memory does not contain it.
    pub fn set_grown(&mut self, id: u64, bytes: u64) {
        self.of(id).for_each(|guest| guest.grown = bytes);
    }

    /// So many programs run in the guest.
    pub fn set_programs(&mut self, id: u64, programs: usize) {
        self.of(id).for_each(|guest| guest.programs = programs.max(1) as u64);
    }

    pub fn release(&mut self, id: u64) {
        self.0.retain(|guest| guest.id != id);
    }

    fn of(&mut self, id: u64) -> impl Iterator<Item = &mut Guest> {
        self.0.iter_mut().filter(move |guest| guest.id == id)
    }
}
