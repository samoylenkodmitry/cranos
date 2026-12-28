//! The storage services keep the files that they read in their memory. CranOS asks for this memory when the free memory
//! gets short, so a program does not wait for memory and a start gets no refusal while an unused cache exists.
//!
//! The memory comes back some seconds after the request. Linux first writes its changes to the disk. Then it reports its
//! free memory in parts of about 256 MiB, one part each two seconds.
//!
//! A program that reads files would fill the cache again. So the cache also gets a limit until much memory is free. Linux
//! then drops old files for new ones, and the service takes no new memory for them.

#![forbid(unsafe_code)]

/// With less free memory CranOS asks before somebody needs it.
pub const SHORT: usize = 512 << 20;

/// With this much free memory the limit of the cache ends. The distance to [`SHORT`] keeps it from a change with each
/// block.
pub const PLENTY: usize = 2 * SHORT;

/// A service with less memory has nothing to give. It holds about 70 MiB after its start, and it keeps 64 MiB of files.
pub const NOTHING_TO_GIVE: usize = 192 << 20;

/// The first part is there after this time, or no memory comes.
pub const COMES_NS: u64 = 4_000_000_000;

/// The next part is there after this time, or it was the last one.
pub const NEXT_PART_NS: u64 = 3_000_000_000;

/// A start waits this long at most. A program that reads files all the time could fill the memory again and again. A
/// service with 1 GiB needs about eight seconds.
pub const START_WAITS_NS: u64 = 12_000_000_000;

const WORTH_IT: usize = 32 << 20;
const AGAIN_NS: u64 = 5_000_000_000;
const LATER_NS: u64 = 60_000_000_000;

#[derive(Clone, Copy, Debug)]
struct Asked {
    at_ns: u64,
    held: usize,
    least: usize,
    came_ns: Option<u64>,
}

impl Asked {
    fn look(&mut self, now_ns: u64, held: usize) {
        if held + WORTH_IT <= self.least {
            self.least = held;
            self.came_ns = Some(now_ns);
        }
    }
}

/// The generation of the service with a limit for its cache. A service starts without a limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheLimit(Option<u64>);

impl CacheLimit {
    pub const fn new() -> Self {
        Self(None)
    }

    /// The new state and whether it has a limit. None: nothing changes with this much free memory.
    pub fn follow(self, generation: u64, free: usize) -> Option<(Self, bool)> {
        let has = self.0 == Some(generation);
        let wants = free < if has { PLENTY } else { SHORT };
        (wants != has).then(|| (Self(wants.then_some(generation)), wants))
    }
}

/// The requests to one service. Without a need the next one waits a minute when the service gave nothing and read no
/// new files.
#[derive(Debug, Default)]
pub struct CacheRequests(Option<Asked>);

impl CacheRequests {
    pub const fn new() -> Self {
        Self(None)
    }

    /// Returns true when CranOS sends a request now. `held` is the whole memory of the service. With `needed` a program
    /// waits for the memory.
    pub fn ask(&mut self, now_ns: u64, held: usize, needed: bool) -> bool {
        if let Some(asked) = &mut self.0 {
            asked.look(now_ns, held);
            // A program can read files during the request. They fill the memory before it comes back.
            let filled = held.saturating_sub(asked.held) >= WORTH_IT;
            let pause = if needed || asked.came_ns.is_some() || filled {
                AGAIN_NS
            } else {
                LATER_NS
            };
            if now_ns.saturating_sub(asked.at_ns) < pause {
                return false;
            }
        }
        if held < NOTHING_TO_GIVE {
            return false;
        }
        self.0 = Some(Asked {
            at_ns: now_ns,
            held,
            least: held,
            came_ns: None,
        });
        true
    }

    /// The rest of the time in which the next memory of the last request can come. The caller looks often.
    pub fn comes_ns(&mut self, now_ns: u64, held: usize) -> Option<u64> {
        let asked = self.0.as_mut()?;
        asked.look(now_ns, held);
        if asked.came_ns.is_some() && held < NOTHING_TO_GIVE {
            return None;
        }
        let limit = asked
            .came_ns
            .map_or(asked.at_ns + COMES_NS, |came| came + NEXT_PART_NS);
        limit.checked_sub(now_ns).filter(|left| *left > 0)
    }
}
