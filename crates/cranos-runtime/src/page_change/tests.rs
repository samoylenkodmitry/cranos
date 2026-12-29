//! Runs the code of the parent module on model processors, in each order that x86 allows. A plain store waits
//! in the store buffer of its processor. A `SeqCst` store and a change in one step empty the buffer first. An
//! interrupt arrives at any later time.
//!
//! The words of the parent module are model words here. A processor works in turns. For each step the code of
//! the turn starts again and gets the results of the former steps. So a processor has no hidden state.

extern crate std;

use std::boxed::Box;
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::vec;
use std::vec::Vec;

use super::*;

#[derive(Default)]
struct FxHasher64(u64);

impl Hasher for FxHasher64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            h = (h.rotate_left(5) ^ u64::from_ne_bytes(chunk)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher64>>;

// Compact inline vector avoiding per-transition heap allocations during exhaustive state-space
// exploration; spills to `Vec` only if length ever exceeds `N`.
enum SmallBuf<T, const N: usize> {
    Inline { len: u8, data: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> Clone for SmallBuf<T, N> {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Inline { len, data } => {
                let mut out = [T::default(); N];
                let n = usize::from(*len);
                out[..n].copy_from_slice(&data[..n]);
                Self::Inline {
                    len: *len,
                    data: out,
                }
            }
            Self::Heap(v) => Self::Heap(v.clone()),
        }
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for SmallBuf<T, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for SmallBuf<T, N> {}

impl<T: Copy + Default + Hash, const N: usize> Hash for SmallBuf<T, N> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            len: 0,
            data: [T::default(); N],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, data } => &data[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, data } => &mut data[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { len, data } => {
                let idx = usize::from(*len);
                if idx < N {
                    data[idx] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(data);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        match self {
            Self::Inline { len, data } => {
                if *len == 0 {
                    None
                } else {
                    *len -= 1;
                    Some(data[usize::from(*len)])
                }
            }
            Self::Heap(v) => v.pop(),
        }
    }

    #[inline]
    fn remove(&mut self, index: usize) -> T {
        match self {
            Self::Inline { len, data } => {
                let n = usize::from(*len);
                let out = data[index];
                data.copy_within(index + 1..n, index);
                *len -= 1;
                data[n - 1] = T::default();
                out
            }
            Self::Heap(v) => v.remove(index),
        }
    }

    #[inline]
    fn insert(&mut self, index: usize, value: T) {
        match self {
            Self::Inline { len, data } => {
                let n = usize::from(*len);
                if n < N {
                    data.copy_within(index..n, index + 1);
                    data[index] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(data);
                    v.insert(index, value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.insert(index, value),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }
}

impl<T: Copy + Default, const N: usize> core::ops::Deref for SmallBuf<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default, const N: usize> core::ops::DerefMut for SmallBuf<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[inline]
fn hash_state<P: Hash>(state: &State<P>) -> u64 {
    let mut h = FxHasher64(0x9e37_79b9_7f4a_7c15);
    state.hash(&mut h);
    let mut x = h.finish();
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type IdMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityHasher>>;

type Fault = &'static str;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Word {
    place: usize,
    start: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    Load(Word),
    Store(Word, u64),
    Swap(Word, u64),
    Add(Word, u64),
    /// Sends an interrupt, which sets this word when it arrives.
    Interrupt(Word),
    /// The last load of a loop changed nothing, so the processor forgets it.
    Again,
    Fault(Fault),
}

std::thread_local!(static RUN: RefCell<(Vec<u64>, usize)> = const { RefCell::new((Vec::new(), 0)) });

/// Gives the result of a former step. A new step ends the run of the code.
fn step(step: Step) -> u64 {
    let result = RUN.with_borrow_mut(|(results, at)| {
        *at += 1;
        results.get(*at - 1).copied()
    });
    result.unwrap_or_else(|| resume_unwind(Box::new(step)))
}

pub struct AtomicU64(u64);

impl AtomicU64 {
    pub const fn new(start: u64) -> Self {
        Self(start)
    }

    fn word(&self) -> Word {
        Word {
            place: core::ptr::from_ref(self).addr(),
            start: self.0,
        }
    }

    pub fn load(&self, _: Ordering) -> u64 {
        step(Step::Load(self.word()))
    }

    pub fn store(&self, value: u64, order: Ordering) {
        step(if order == Ordering::SeqCst {
            Step::Swap(self.word(), value)
        } else {
            Step::Store(self.word(), value)
        });
    }

    pub fn swap(&self, value: u64, _: Ordering) -> u64 {
        step(Step::Swap(self.word(), value))
    }

    pub fn fetch_add(&self, value: u64, _: Ordering) -> u64 {
        step(Step::Add(self.word(), value))
    }
}

pub fn spin_loop() {
    step(Step::Again);
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Turn<P> {
    /// The processor at the start of the turn.
    processor: P,
    results: SmallBuf<u64, 12>,
}

/// What a processor does after the results of its turn.
#[derive(Clone)]
enum Next<P> {
    Step(Step),
    Turn(P),
    End,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Running<P> {
    turn: Turn<P>,
    /// The next step that another processor can see. `None` after the last turn.
    next: Option<Step>,
    /// The stores that no other processor sees yet.
    buffer: SmallBuf<(usize, u64), 4>,
    /// The interrupts that did not arrive yet.
    sent: SmallBuf<usize, 2>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct State<P> {
    memory: SmallBuf<(usize, u64), 16>,
    running: Vec<Running<P>>,
}

/// The program of the processors. A turn gives `false` when it is the last.
struct Program<P, F> {
    turn: F,
    known: FxMap<Turn<P>, Next<P>>,
}

impl<P: Clone + Eq + Hash, F: Fn(&mut P) -> bool> Program<P, F> {
    fn next(&mut self, turn: &Turn<P>) -> Next<P> {
        if let Some(next) = self.known.get(turn) {
            return next.clone();
        }
        RUN.set((turn.results.as_slice().to_vec(), 0));
        let mut processor = turn.processor.clone();
        let next = match catch_unwind(AssertUnwindSafe(|| (self.turn)(&mut processor))) {
            Ok(true) => Next::Turn(processor),
            Ok(false) => Next::End,
            Err(end) => Next::Step(*end.downcast().unwrap_or_else(|other| resume_unwind(other))),
        };
        self.known.insert(turn.clone(), next.clone());
        next
    }

    /// Goes on to the next step that another processor can see.
    fn go_on(&mut self, running: &mut Running<P>) {
        loop {
            match self.next(&running.turn) {
                Next::Turn(processor) => {
                    running.turn.processor = processor;
                    running.turn.results.clear();
                }
                Next::End => {
                    running.next = None;
                    return;
                }
                Next::Step(Step::Store(word, value)) => {
                    running.buffer.push((word.place, value));
                    running.turn.results.push(0);
                }
                Next::Step(Step::Interrupt(word)) => {
                    running.sent.push(word.place);
                    running.turn.results.push(0);
                }
                Next::Step(step) => {
                    running.next = Some(step);
                    return;
                }
            }
        }
    }

    /// The state after the next step of one processor.
    fn after_step(&mut self, state: &State<P>, at: usize, step: Step) -> Result<State<P>, Fault> {
        let mut after = state.clone();
        let result = match step {
            Step::Load(word) => {
                let own = state.running[at]
                    .buffer
                    .iter()
                    .rev()
                    .find(|(place, _)| *place == word.place);
                Some(own.map_or_else(|| state.load(word), |(_, value)| *value))
            }
            Step::Swap(word, value) => Some(after.change(at, word, |_| value)),
            Step::Add(word, value) => Some(after.change(at, word, |old| old + value)),
            Step::Again => None,
            Step::Fault(fault) => return Err(fault),
            Step::Store(..) | Step::Interrupt(_) => {
                unreachable!("no other processor sees this step")
            }
        };
        let results = &mut after.running[at].turn.results;
        match result {
            Some(result) => results.push(result),
            None => _ = results.pop(),
        }
        self.go_on(&mut after.running[at]);
        Ok(after)
    }
}

impl<P> State<P> {
    fn load(&self, word: Word) -> u64 {
        self.memory
            .iter()
            .find(|(place, _)| *place == word.place)
            .map_or(word.start, |(_, value)| *value)
    }

    fn store(&mut self, place: usize, value: u64) {
        match self
            .memory
            .binary_search_by_key(&place, |(place, _)| *place)
        {
            Ok(index) => self.memory[index].1 = value,
            Err(index) => self.memory.insert(index, (place, value)),
        }
    }

    fn change(&mut self, at: usize, word: Word, new: impl FnOnce(u64) -> u64) -> u64 {
        let drained = core::mem::replace(&mut self.running[at].buffer, SmallBuf::new());
        for &(place, value) in drained.as_slice() {
            self.store(place, value);
        }
        let old = self.load(word);
        self.store(word.place, new(old));
        old
    }
}

/// Tries each order. Returns the number of the states, or the first fault.
fn explore<P: Clone + Eq + Hash>(
    processors: Vec<P>,
    turn: impl Fn(&mut P) -> bool,
) -> Result<usize, Fault> {
    let mut program = Program {
        turn,
        known: FxMap::default(),
    };
    let running = processors.into_iter().map(|processor| {
        let turn = Turn {
            processor,
            results: SmallBuf::new(),
        };
        let mut first = Running {
            turn,
            next: None,
            buffer: SmallBuf::new(),
            sent: SmallBuf::new(),
        };
        program.go_on(&mut first);
        first
    });
    let start = State {
        memory: SmallBuf::new(),
        running: running.collect(),
    };
    // A hash stands for a state. The states themselves would take gigabytes.
    let mut numbers: IdMap<u32> = IdMap::default();
    numbers.insert(hash_state(&start), 0);
    let mut open = vec![(0u32, start)];
    let mut state_count: usize = 1;
    // Flat predecessor edge list (to, from) avoids allocating one `Vec` per explored state.
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut good: Vec<u32> = Vec::new();
    let mut follow: Vec<State<P>> = Vec::with_capacity(16);
    while let Some((number, state)) = open.pop() {
        follow.clear();
        for (at, now) in state.running.iter().enumerate() {
            if let Some(&(place, value)) = now.buffer.first() {
                let mut after = state.clone();
                after.running[at].buffer.remove(0);
                after.store(place, value);
                follow.push(after);
            }
            for (index, &place) in now.sent.iter().enumerate() {
                let mut after = state.clone();
                after.running[at].sent.remove(index);
                after.store(place, 1);
                follow.push(after);
            }
            if let Some(step) = now.next {
                follow.push(program.after_step(&state, at, step)?);
            }
        }
        if follow.is_empty() {
            good.push(number);
        }
        for next_state in follow.drain(..) {
            let key = hash_state(&next_state);
            let to = match numbers.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let id = state_count as u32;
                    state_count += 1;
                    e.insert(id);
                    open.push((id, next_state));
                    id
                }
            };
            edges.push((to, number));
        }
    }
    // Build compact CSR reverse adjacency for backward reachability without per-state `Vec`s.
    let mut offsets = vec![0usize; state_count + 1];
    for &(to, _) in &edges {
        offsets[to as usize + 1] += 1;
    }
    for i in 0..state_count {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets[..state_count].to_vec();
    let mut preds = vec![0u32; edges.len()];
    for &(to, from) in &edges {
        let pos = cursor[to as usize];
        cursor[to as usize] = pos + 1;
        preds[pos] = from;
    }
    // From each state all processors must be able to reach their last turn.
    let mut can_end = vec![false; state_count];
    while let Some(number) = good.pop() {
        let idx = number as usize;
        if !core::mem::replace(&mut can_end[idx], true) {
            good.extend_from_slice(&preds[offsets[idx]..offsets[idx + 1]]);
        }
    }
    if can_end.iter().all(|&can| can) {
        Ok(state_count)
    } else {
        Err(HANG)
    }
}

const HANG: Fault = "a processor waits for ever";
const OLD_MEMORY: Fault = "a processor reads old memory after it saw a later write";
const NOT_COPIED: Fault = "a processor reads a place without its copy";
const LOST: Fault = "a write is lost";

/// Two processors write one word each into a page of the stored system. A third one reads.
const WRITERS: usize = 2;
const PROCESSORS: usize = 3;
const OLD: u64 = 5;
const NEW: u64 = 6;

/// The entry of the stored system. The entry of a copy is `WRITABLE` and has the number of its place.
const SHARED: u64 = 1;
const WRITABLE: u64 = 2;

struct World {
    /// How many writers take part.
    writers: usize,
    changes: Changes,
    inside: [Inside; PROCESSORS],
    interrupts: [AtomicU64; PROCESSORS],
    entry: AtomicU64,
    lock: AtomicU64,
    copies: [[AtomicU64; WRITERS]; WRITERS],
    is_written: AtomicU64,
    ended: AtomicU64,
}

/// The parts of the rule. Each test of a wrong way changes one.
#[derive(Clone, Copy)]
struct Way {
    enter: fn(&Inside, &Changes, &mut u64) -> bool,
    replace: fn(&AtomicU64, u64, &mut dyn FnMut()),
    leave_old: fn(&World) -> u64,
    /// A processor that serves a fault counts as outside.
    is_outside: bool,
}

const RIGHT: Way = Way {
    enter: Inside::enter,
    replace: |entry, new, leave_old| {
        replace(entry, new, leave_old);
    },
    leave_old: |world| {
        world
            .changes
            .leave_old(world.inside.iter(), |index| world.interrupt(index))
    },
    is_outside: true,
};

impl World {
    fn new(writers: usize) -> Self {
        Self {
            writers,
            changes: Changes::new(),
            inside: [const { Inside::new() }; PROCESSORS],
            interrupts: [const { AtomicU64::new(0) }; PROCESSORS],
            entry: AtomicU64::new(SHARED),
            lock: AtomicU64::new(0),
            copies: [const { [const { AtomicU64::new(0) }; WRITERS] }; WRITERS],
            is_written: AtomicU64::new(0),
            ended: AtomicU64::new(0),
        }
    }

    fn interrupt(&self, processor: usize) {
        step(Step::Interrupt(self.interrupts[processor].word()));
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Processor {
    number: usize,
    /// The steps of its program that it did.
    done: usize,
    known: u64,
    tlb: Option<u64>,
    saw_write: bool,
}

impl Processor {
    fn enter(&mut self, world: &World, way: Way) {
        if (way.enter)(&world.inside[self.number], &world.changes, &mut self.known) {
            self.tlb = None;
        }
    }

    /// An interrupt ends the run between two steps of the guest.
    fn take_interrupt(&mut self, world: &World, way: Way) -> bool {
        let interrupt = &world.interrupts[self.number];
        let is_there = interrupt.load(Ordering::Acquire) != 0;
        if is_there {
            world.inside[self.number].leave();
            interrupt.store(0, Ordering::Release);
            self.enter(world, way);
        }
        is_there
    }

    /// The guest reads a word of the page, or writes `new` into it. `None` after an interrupt or a fault: then
    /// the guest tries again.
    fn access(&mut self, world: &World, way: Way, word: usize, new: Option<u64>) -> Option<u64> {
        if self.take_interrupt(world, way) {
            return None;
        }
        let entry = self
            .tlb
            .unwrap_or_else(|| world.entry.load(Ordering::Acquire));
        if entry == 0 || (new.is_some() && entry & WRITABLE == 0) {
            self.serve_fault(world, way, entry != 0);
            return None;
        }
        self.tlb = Some(entry);
        if entry == SHARED {
            return Some(OLD);
        }
        let place = &world.copies[(entry >> 8) as usize][word];
        let Some(new) = new else {
            return Some(place.load(Ordering::Acquire));
        };
        place.store(new, Ordering::Release);
        Some(new)
    }

    /// The host part of a fault, see `VMEXIT_NPF` in the kernel.
    fn serve_fault(&mut self, world: &World, way: Way, copies: bool) {
        if way.is_outside {
            world.inside[self.number].leave();
        }
        self.tlb = None;
        if copies {
            for word in &world.copies[self.number] {
                word.store(OLD, Ordering::Release);
            }
            while world.lock.swap(1, Ordering::AcqRel) != 0 {
                spin_loop();
            }
            if world.entry.load(Ordering::Acquire) == SHARED {
                let new = (self.number as u64) << 8 | WRITABLE;
                (way.replace)(&world.entry, new, &mut || {
                    self.known = (way.leave_old)(world)
                });
            }
            world.lock.store(0, Ordering::Release);
        }
        // The kernel goes back into the guest and gets the same fault until the new entry is there.
        while world.entry.load(Ordering::Acquire) == 0 {
            spin_loop();
        }
        self.enter(world, way);
    }

    /// One turn. The writers do the same, so it is enough to look at the word of one.
    fn work(&mut self, world: &World, way: Way) -> bool {
        let is_reader = self.number == WRITERS;
        let is_done = match self.done {
            0 => {
                self.enter(world, way);
                true
            }
            1 if is_reader => self.access(world, way, 0, None).is_some(),
            1 => self.access(world, way, self.number, Some(NEW)).is_some(),
            // The reader leaves for another reason and keeps its TLB.
            2 if is_reader => {
                world.inside[self.number].leave();
                self.enter(world, way);
                true
            }
            3 if is_reader => {
                self.saw_write = world.is_written.load(Ordering::Acquire) != 0;
                true
            }
            2 if self.number == 0 => {
                world.is_written.store(1, Ordering::Release);
                true
            }
            4 if self.number != 1 => match self.access(world, way, 0, None) {
                None => false,
                Some(OLD) if is_reader && !self.saw_write => true,
                Some(OLD) if is_reader => step(Step::Fault(OLD_MEMORY)) != 0,
                Some(OLD) => step(Step::Fault(LOST)) != 0,
                Some(NEW) => true,
                Some(_) => step(Step::Fault(NOT_COPIED)) != 0,
            },
            // The guest computes on. Only an interrupt or the end of the test makes the reader leave.
            5 if is_reader => {
                self.take_interrupt(world, way)
                    || world.ended.load(Ordering::Acquire) == world.writers as u64
            }
            2..=5 => true,
            _ => {
                world.inside[self.number].leave();
                world.ended.fetch_add(1, Ordering::AcqRel);
                return false;
            }
        };
        self.done += usize::from(is_done);
        true
    }
}

fn run(writers: usize, way: Way) -> Result<usize, Fault> {
    let world = World::new(writers);
    let processor = |number| Processor {
        number,
        done: 0,
        known: 0,
        tlb: None,
        saw_write: false,
    };
    explore(
        (0..writers).chain([WRITERS]).map(processor).collect(),
        |processor| processor.work(&world, way),
    )
}

#[test]
fn no_order_shows_old_memory_or_hangs() {
    let states = run(WRITERS, RIGHT).unwrap();
    std::println!("{states} states");
    assert!(states > 1000);
}

#[test]
fn without_the_wait_a_processor_reads_old_memory() {
    let leave_old = |world: &World| {
        let change = world.changes.0.fetch_add(2, Ordering::SeqCst) + 2;
        (0..PROCESSORS).for_each(|index| world.interrupt(index));
        change
    };
    assert_eq!(run(1, Way { leave_old, ..RIGHT }), Err(OLD_MEMORY));
}

#[test]
fn lock_free_shootdown_commit_never_shows_old_memory_or_hangs() {
    // Models `copy_range_two_phase` (`begin_commit` -> direct PTE store -> `end_commit`) paired
    // with lock-free sibling re-entry (`reenter_after_shootdown`) across all x86-TSO orders.
    let way = Way {
        enter: |inside, changes, known| {
            inside
                .reenter_after_shootdown(changes, known)
                .expect("not stopping")
        },
        replace: |entry, new, leave_old| {
            leave_old();
            entry.store(new, Ordering::Release);
        },
        leave_old: |world| {
            world
                .changes
                .begin_commit(world.inside.iter(), |index| world.interrupt(index))
        },
        is_outside: true,
    };
    let world = World::new(WRITERS);
    let processor = |number| Processor {
        number,
        done: 0,
        known: 0,
        tlb: None,
        saw_write: false,
    };
    let states = explore(
        (0..WRITERS).chain([WRITERS]).map(processor).collect(),
        |p| {
            // Mirror `Processor::work`, calling `end_commit` right after direct PTE publication.
            let is_reader = p.number == WRITERS;
            let is_done = match p.done {
                0 => {
                    p.enter(&world, way);
                    true
                }
                1 if is_reader => p.access(&world, way, 0, None).is_some(),
                1 => {
                    if p.take_interrupt(&world, way) {
                        false
                    } else {
                        let entry = p.tlb.unwrap_or_else(|| world.entry.load(Ordering::Acquire));
                        if entry == 0 || entry & WRITABLE == 0 {
                            world.inside[p.number].leave();
                            p.tlb = None;
                            for word in &world.copies[p.number] {
                                word.store(OLD, Ordering::Release);
                            }
                            while world.lock.swap(1, Ordering::AcqRel) != 0 {
                                spin_loop();
                            }
                            if world.entry.load(Ordering::Acquire) == SHARED {
                                let new = (p.number as u64) << 8 | WRITABLE;
                                world.changes.begin_commit(world.inside.iter(), |index| {
                                    world.interrupt(index)
                                });
                                world.entry.store(new, Ordering::SeqCst);
                                world.changes.end_commit();
                                p.known = world.changes.newest();
                            }
                            world.lock.store(0, Ordering::Release);
                            p.enter(&world, way);
                            false
                        } else {
                            p.tlb = Some(entry);
                            world.copies[(entry >> 8) as usize][p.number]
                                .store(NEW, Ordering::Release);
                            true
                        }
                    }
                }
                2 if is_reader => {
                    world.inside[p.number].leave();
                    p.enter(&world, way);
                    true
                }
                3 if is_reader => {
                    p.saw_write = world.is_written.load(Ordering::Acquire) != 0;
                    true
                }
                2 if p.number == 0 => {
                    world.is_written.store(1, Ordering::Release);
                    true
                }
                4 if p.number != 1 => match p.access(&world, way, 0, None) {
                    None => false,
                    Some(OLD) if is_reader && !p.saw_write => true,
                    Some(OLD) if is_reader => step(Step::Fault(OLD_MEMORY)) != 0,
                    Some(OLD) => step(Step::Fault(LOST)) != 0,
                    Some(NEW) => true,
                    Some(_) => step(Step::Fault(NOT_COPIED)) != 0,
                },
                5 if is_reader => {
                    p.take_interrupt(&world, way)
                        || world.ended.load(Ordering::Acquire) == world.writers as u64
                }
                2..=5 => true,
                _ => {
                    world.inside[p.number].leave();
                    world.ended.fetch_add(1, Ordering::AcqRel);
                    return false;
                }
            };
            p.done += usize::from(is_done);
            true
        },
    )
    .unwrap();
    std::println!("lock_free_shootdown_commit: {states} states");
    assert!(states > 1000);
}

#[test]
fn leave_for_stop_prevents_lock_free_reenter_after_stop() {
    const ENTERED_AFTER_STOP: Fault = "a processor re-entered after leave_for_stop returned";
    let changes = Changes::new();
    let inside = [const { Inside::new() }; 2];
    let interrupt = AtomicU64::new(0);
    let stopped = AtomicU64::new(0);

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct Proc {
        id: usize,
        done: usize,
        known: u64,
    }

    let states = explore(
        vec![
            Proc {
                id: 0,
                done: 0,
                known: 0,
            },
            Proc {
                id: 1,
                done: 0,
                known: 0,
            },
        ],
        |p| {
            if p.id == 0 {
                match p.done {
                    0 => {
                        let _ = changes.leave_for_stop(inside.iter(), |idx| {
                            if idx == 1 {
                                step(Step::Interrupt(interrupt.word()));
                            }
                        });
                        stopped.store(1, Ordering::SeqCst);
                        p.done = 1;
                        true
                    }
                    _ => false,
                }
            } else {
                match p.done {
                    0 => {
                        let _ = inside[1].enter(&changes, &mut p.known);
                        p.done = 1;
                        true
                    }
                    1 => {
                        if interrupt.load(Ordering::Acquire) != 0 {
                            inside[1].leave();
                            interrupt.store(0, Ordering::Release);
                            if inside[1]
                                .reenter_after_shootdown(&changes, &mut p.known)
                                .is_some()
                            {
                                if stopped.load(Ordering::SeqCst) != 0 {
                                    step(Step::Fault(ENTERED_AFTER_STOP));
                                }
                                inside[1].leave();
                            }
                            p.done = 2;
                        } else if stopped.load(Ordering::Acquire) != 0 {
                            inside[1].leave();
                            p.done = 2;
                        }
                        true
                    }
                    _ => false,
                }
            }
        },
    )
    .unwrap();
    std::println!("leave_for_stop: {states} states");
    assert!(states > 10);
}

#[test]
fn a_new_entry_before_the_wait_shows_old_memory() {
    let replace = |entry: &AtomicU64, new, leave_old: &mut dyn FnMut()| {
        entry.store(new, Ordering::SeqCst);
        leave_old();
    };
    assert_eq!(run(WRITERS, Way { replace, ..RIGHT }), Err(OLD_MEMORY));
    // Two processors alone do not show it.
    assert!(run(1, Way { replace, ..RIGHT }).is_ok());
}

#[test]
fn a_processor_must_say_that_it_is_inside_before_it_reads_the_count() {
    let enter = |inside: &Inside, changes: &Changes, known: &mut u64| {
        let newest = changes.newest();
        inside.0.store(newest, Ordering::SeqCst);
        core::mem::replace(known, newest) != newest
    };
    assert_eq!(run(1, Way { enter, ..RIGHT }), Err(OLD_MEMORY));
}

#[test]
fn a_plain_store_is_too_weak_to_say_it() {
    let enter = |inside: &Inside, changes: &Changes, known: &mut u64| {
        inside.0.store(*known, Ordering::Release);
        let newest = changes.newest();
        if newest != *known {
            inside.0.store(newest, Ordering::Release);
        }
        core::mem::replace(known, newest) != newest
    };
    assert_eq!(run(1, Way { enter, ..RIGHT }), Err(OLD_MEMORY));
}

#[test]
fn a_processor_that_serves_a_fault_must_be_outside() {
    assert_eq!(
        run(
            WRITERS,
            Way {
                is_outside: false,
                ..RIGHT
            }
        ),
        Err(HANG)
    );
}
