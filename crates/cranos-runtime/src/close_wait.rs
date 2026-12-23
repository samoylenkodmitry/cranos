//! The wait for a program after a person closed its window. The program saves its memory first. A
//! program that cannot do this ends in the ordinary way. A program without an answer ends by force.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const NONE: u32 = 0;
const SAVE: u32 = 1;
const SAVE_AND_END: u32 = 2;
const WRITE_AND_END: u32 = 3;
/// The program has seen the order.
const TAKEN: u32 = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The guest writes its files and CranOS copies its memory. The guest goes on.
    Checkpoint,
    /// The same, but the guest ends.
    SaveAndEnd,
    /// The guest writes its files and ends. CranOS keeps no copy of its memory.
    WriteAndEnd,
}

/// The order for one guest. The guest asks for it.
pub struct SaveOrder {
    order: AtomicU32,
    /// CranOS can start this program from a copy of its memory.
    copies: AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// The guest has not asked yet.
    Open,
    Taken,
    /// There is no order any more. The guest has saved, or it could not save.
    Done,
}

impl SaveOrder {
    pub const fn new() -> Self {
        Self { order: AtomicU32::new(NONE), copies: AtomicBool::new(false) }
    }

    /// Starts the work for a new guest.
    pub fn open(&self, copies: bool) {
        self.copies.store(copies, Ordering::Release);
        self.clear();
    }

    pub fn copies(&self) -> bool {
        self.copies.load(Ordering::Acquire)
    }

    pub fn give(&self, order: Order) {
        let order = match order {
            Order::Checkpoint => SAVE,
            Order::SaveAndEnd => SAVE_AND_END,
            Order::WriteAndEnd => WRITE_AND_END,
        };
        self.order.store(order, Ordering::Release);
    }

    pub fn clear(&self) {
        self.order.store(NONE, Ordering::Release);
    }

    /// The answer to a guest that asks: 0 for no order, 1 to save and 2 to save and end. The guest does
    /// the same work with and without a copy.
    pub fn take(&self) -> u64 {
        let mark = |order| (order != NONE).then_some(order | TAKEN);
        let order = self.order.try_update(Ordering::AcqRel, Ordering::Acquire, mark);
        u64::from((order.unwrap_or(NONE) & !TAKEN).min(SAVE_AND_END))
    }

    /// Returns true when CranOS copies the memory of the guest that has written its files.
    pub fn wants_copy(&self) -> bool {
        self.copies() && self.order.load(Ordering::Acquire) & !TAKEN != WRITE_AND_END
    }

    pub fn progress(&self) -> Progress {
        match self.order.load(Ordering::Acquire) {
            NONE => Progress::Done,
            order if order & TAKEN != 0 => Progress::Taken,
            _ => Progress::Open,
        }
    }

    /// Takes back an order that the guest has not seen. Returns the progress before.
    fn withdraw(&self) -> Progress {
        let open = |order: u32| (order != NONE && order & TAKEN == 0).then_some(NONE);
        match self.order.try_update(Ordering::AcqRel, Ordering::Acquire, open) {
            Ok(_) => Progress::Open,
            Err(_) => self.progress(),
        }
    }
}

impl Default for SaveOrder {
    fn default() -> Self {
        Self::new()
    }
}

/// A guest sees its order after 8 ms. A busy one needs longer.
pub const TAKE_NS: u64 = 2_000_000_000;
/// The guest writes its files to a disk that can be slow.
pub const SAVE_NS: u64 = 30_000_000_000;
/// A guest gives its programs 5 seconds. Then it writes its files.
pub const END_NS: u64 = 15_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Order,
    Saving,
    /// The order is gone. A guest with a good copy ends now.
    Leaving,
    Ending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Wait,
    /// The person learns that the program still saves.
    TellSlow,
    /// The program ends in the ordinary way.
    End,
    Force,
}

#[derive(Clone, Copy, Debug)]
pub struct CloseWait {
    phase: Phase,
    until_ns: u64,
}

impl CloseWait {
    /// The guest has an order to save. `extra_ns`: the time until the order reaches it.
    pub fn save(now_ns: u64, extra_ns: u64) -> Self {
        Self { phase: Phase::Order, until_ns: now_ns + TAKE_NS + extra_ns }
    }

    /// The guest already ends its programs.
    pub fn end(now_ns: u64, wait_ns: u64) -> Self {
        Self { phase: Phase::Ending, until_ns: now_ns + wait_ns }
    }

    /// The order cannot reach the guest.
    pub fn cannot_save(&mut self, now_ns: u64) {
        if self.phase == Phase::Order {
            self.until_ns = now_ns;
        }
    }

    pub fn update(&mut self, now_ns: u64, order: Option<&SaveOrder>) -> Step {
        let late = now_ns >= self.until_ns;
        let gone = order.is_none_or(|order| order.progress() == Progress::Done);
        match self.phase {
            Phase::Order if late => match order.map_or(Progress::Done, SaveOrder::withdraw) {
                Progress::Taken => {
                    *self = Self { phase: Phase::Saving, until_ns: now_ns + SAVE_NS };
                    Step::TellSlow
                }
                Progress::Open | Progress::Done => self.end_now(now_ns),
            },
            Phase::Saving if gone => {
                *self = Self { phase: Phase::Leaving, until_ns: now_ns + TAKE_NS };
                Step::Wait
            }
            Phase::Saving | Phase::Leaving if late => self.end_now(now_ns),
            Phase::Ending if late => Step::Force,
            _ => Step::Wait,
        }
    }

    fn end_now(&mut self, now_ns: u64) -> Step {
        *self = Self::end(now_ns, END_NS);
        Step::End
    }
}
