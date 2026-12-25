//! The rule for the memory at a start. A guest takes its memory in small parts, so the free memory of
//! this moment is not free for a new guest. Each running program holds a reserve. A new program gets
//! what is left, or it does not start. So no running program loses memory for a new one.

use alloc::vec::Vec;

/// The start of a Linux program needs this much. Most programs never use the whole memory of the guest.
pub const LINUX_START: u64 = 512 << 20;

/// A Linux program can take this much after its first picture.
pub const LINUX_GROWTH: u64 = 256 << 20;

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
}

impl Guest {
    fn reserve(&self) -> u64 {
        let start = if self.starts { self.need.start } else { 0 };
        start + self.need.growth * self.programs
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

    /// Returns how much memory is missing for a start with this need. Zero means that it can start.
    pub fn missing(&self, start: u64, memory: Memory) -> u64 {
        (start + self.held()).saturating_sub(memory.free + memory.saved_copies)
    }

    /// Adds the reserve of a new guest. Without enough memory nothing changes, and the error has the
    /// missing bytes.
    pub fn claim(&mut self, id: u64, need: Need, memory: Memory) -> Result<(), u64> {
        match self.missing(need.start, memory) {
            0 => {
                self.0.push(Guest { id, need, starts: true, programs: 1 });
                Ok(())
            }
            missing => Err(missing),
        }
    }

    /// The guest has the memory for its start. From now on the free memory does not contain it.
    pub fn started(&mut self, id: u64) {
        self.of(id).for_each(|guest| guest.starts = false);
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
