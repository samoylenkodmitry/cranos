//! A queue of the graphics card that CranOS writes itself, while the driver of the card runs in the graphics
//! service (#415 point 117). The driver opens the queue once. After that no request goes through the service:
//! CranOS writes commands, rings the doorbell of the card and reads in shared memory which work has ended.
//!
//! The memory belongs to the service. So the service or the card can write anything there at any time. CranOS keeps
//! its own counters and takes one number from there. That number must be possible, or the queue ends.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering, fence};

const PAGE: usize = 4096;

/// Pages of the graphics service that the card and CranOS both use. The service can go at any time. Then
/// [`Self::end`] refuses new uses, and the pages go back when [`Self::is_free`] says that the last use is over.
pub struct SharedMemory {
    pages: Vec<u64>,
    ended: AtomicBool,
    uses: AtomicU32,
}

impl SharedMemory {
    /// # Safety
    /// Each range has whole pages that CranOS can read and write. They stay until [`Self::is_free`] returns true.
    pub unsafe fn new(ranges: &[Range<u64>]) -> Option<Self> {
        let whole = |r: &Range<u64>| r.start < r.end && (r.start | r.end).is_multiple_of(PAGE as u64);
        if ranges.is_empty() || !ranges.iter().all(whole) {
            return None;
        }
        let pages = ranges.iter().flat_map(|r| r.clone().step_by(PAGE)).collect();
        Some(Self { pages, ended: AtomicBool::new(false), uses: AtomicU32::new(0) })
    }

    pub fn bytes(&self) -> usize {
        self.pages.len() * PAGE
    }

    /// `None` after the end. The pages stay as long as the use lives, so it must be short.
    pub fn enter(&self) -> Option<SharedUse<'_>> {
        self.uses.fetch_add(1, Ordering::SeqCst);
        let used = SharedUse(self);
        (!self.ended.load(Ordering::SeqCst)).then_some(used)
    }

    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
    }

    pub fn is_free(&self) -> bool {
        self.ended.load(Ordering::SeqCst) && self.uses.load(Ordering::SeqCst) == 0
    }
}

/// See [`SharedMemory::enter`].
pub struct SharedUse<'a>(&'a SharedMemory);

impl Drop for SharedUse<'_> {
    fn drop(&mut self) {
        self.0.uses.fetch_sub(1, Ordering::SeqCst);
    }
}

impl SharedUse<'_> {
    fn word(&self, at: usize) -> Option<&AtomicU32> {
        let page = *self.0.pages.get(at / PAGE)? as usize;
        // SAFETY: the page is there during this use. The place is a whole word inside of it.
        at.is_multiple_of(4).then(|| unsafe { &*((page + at % PAGE) as *const AtomicU32) })
    }

    /// `false` when a part of the words lies outside of the memory.
    #[must_use]
    pub fn write(&self, at: usize, words: &[u32]) -> bool {
        let fits = at.checked_add(words.len() * 4).is_some_and(|end| end <= self.0.bytes()) && at.is_multiple_of(4);
        if fits {
            for (i, word) in words.iter().enumerate() {
                if let Some(place) = self.word(at + i * 4) {
                    place.store(*word, Ordering::Relaxed);
                }
            }
        }
        fits
    }

    #[must_use]
    pub fn read(&self, at: usize, words: &mut [u32]) -> bool {
        let fits = at.checked_add(words.len() * 4).is_some_and(|end| end <= self.0.bytes()) && at.is_multiple_of(4);
        if fits {
            for (i, word) in words.iter_mut().enumerate() {
                *word = self.word(at + i * 4).map_or(0, |place| place.load(Ordering::Acquire));
            }
        }
        fits
    }

    fn byte(&self, at: usize) -> Option<&AtomicU8> {
        let page = *self.0.pages.get(at / PAGE)? as usize;
        // SAFETY: the page is there during this use. The place is a byte inside of it.
        Some(unsafe { &*((page + at % PAGE) as *const AtomicU8) })
    }

    /// `false` when a part of the bytes lies outside of the memory.
    #[must_use]
    pub fn write_bytes(&self, at: usize, data: &[u8]) -> bool {
        let fits = at.checked_add(data.len()).is_some_and(|end| end <= self.0.bytes());
        if !fits {
            return false;
        }
        let mut i = 0usize;
        while i < data.len() {
            let pos = at + i;
            if pos.is_multiple_of(4) && data.len() - i >= 4 {
                let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
                if let Some(place) = self.word(pos) {
                    place.store(word, Ordering::Relaxed);
                }
                i += 4;
            } else {
                if let Some(place) = self.byte(pos) {
                    place.store(data[i], Ordering::Relaxed);
                }
                i += 1;
            }
        }
        true
    }

    /// `false` when a part of the bytes lies outside of the memory.
    #[must_use]
    pub fn read_bytes(&self, at: usize, out: &mut [u8]) -> bool {
        let fits = at.checked_add(out.len()).is_some_and(|end| end <= self.0.bytes());
        if !fits {
            return false;
        }
        let mut i = 0usize;
        while i < out.len() {
            let pos = at + i;
            if pos.is_multiple_of(4) && out.len() - i >= 4 {
                let word = self.word(pos).map_or(0, |place| place.load(Ordering::Acquire));
                out[i..i + 4].copy_from_slice(&word.to_le_bytes());
                i += 4;
            } else {
                out[i] = self.byte(pos).map_or(0, |place| place.load(Ordering::Acquire));
                i += 1;
            }
        }
        true
    }

    /// Zeros `len` bytes starting at `at`, returning `false` if out of bounds.
    #[must_use]
    pub fn zero_bytes(&self, at: usize, len: usize) -> bool {
        let fits = at.checked_add(len).is_some_and(|end| end <= self.0.bytes());
        if !fits {
            return false;
        }
        let mut i = 0usize;
        while i < len {
            let pos = at + i;
            if pos.is_multiple_of(4) && len - i >= 4 {
                if let Some(place) = self.word(pos) {
                    place.store(0, Ordering::Relaxed);
                }
                i += 4;
            } else {
                if let Some(place) = self.byte(pos) {
                    place.store(0, Ordering::Relaxed);
                }
                i += 1;
            }
        }
        true
    }
}

/// Bytes of one queue.
pub const QUEUE_BYTES: usize = 0x10000;
/// The number of the last entry in the ring, as the card reads it. The driver takes the page for its pointers.
const PUT_AT: usize = 0x8C;
/// The card writes the number of ended work here.
const ENDED_AT: usize = 0x2000;
const RING_AT: usize = 0x4000;
const RING_ENTRIES: u32 = 1024;
const WORDS_AT: usize = 0x8000;
/// The most work that a queue holds.
pub const SLOTS: u32 = 128;
/// The most words of one [`CardQueue::submit`].
pub const SLOT_WORDS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The service or its worker has gone.
    Gone,
    /// The shared memory has a number that no work of this queue has.
    Wrong,
}

pub struct CardQueue {
    memory: Arc<SharedMemory>,
    at: usize,
    address: u64,
    sent: u32,
    ended: u32,
    error: Option<QueueError>,
}

impl CardQueue {
    /// The queue lies at `at` in the memory, which is zero there. The card sees this place at `address`.
    pub fn new(memory: Arc<SharedMemory>, at: usize, address: u64) -> Option<Self> {
        let fits = at.checked_add(QUEUE_BYTES).is_some_and(|end| end <= memory.bytes());
        (fits && (at as u64 | address).is_multiple_of(PAGE as u64) && address < 1 << 40)
            .then_some(Self { memory, at, address, sent: 0, ended: 0, error: None })
    }

    /// The work must write [`Self::next_number`] to this address when it ends.
    pub fn ended_address(&self) -> u64 {
        self.address + ENDED_AT as u64
    }

    /// The number of the next [`Self::submit`]. The numbers go up by one and start again at 0 after the largest one.
    pub fn next_number(&self) -> u32 {
        self.sent.wrapping_add(1)
    }

    /// Work that has not ended yet.
    pub fn in_flight(&mut self) -> Result<u32, QueueError> {
        self.look()?;
        Ok(self.sent.wrapping_sub(self.ended))
    }

    /// Work can only end after it was sent, and it stays ended.
    fn look(&mut self) -> Result<(), QueueError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let mut ended = [0];
        let looked = self.memory.enter().is_some_and(|used| used.read(self.at + ENDED_AT, &mut ended));
        let ahead = self.sent.wrapping_sub(self.ended);
        if !looked {
            self.error = Some(QueueError::Gone);
        } else if ended[0].wrapping_sub(self.ended) > ahead {
            self.error = Some(QueueError::Wrong);
        } else {
            self.ended = ended[0];
        }
        self.error.map_or(Ok(()), Err)
    }

    /// `number` comes from [`Self::next_number`] after a successful [`Self::submit`].
    /// An unsubmitted future number (including after a refused `submit` returning `Ok(false)`) returns `Ok(false)`.
    pub fn has_ended(&mut self, number: u32) -> Result<bool, QueueError> {
        self.look()?;
        Ok((self.ended.wrapping_sub(number) as i32) >= 0)
    }

    /// Gives the commands of one piece of work to the card. `ring` tells the card about it. `Ok(false)`: the queue
    /// is full, or there are too many words, and nothing changed.
    pub fn submit(&mut self, words: &[u32], ring: impl FnOnce()) -> Result<bool, QueueError> {
        if self.in_flight()? >= SLOTS || words.is_empty() || words.len() > SLOT_WORDS {
            return Ok(false);
        }
        // The card can still read the words of work in flight, so each one has its own place.
        let place = WORDS_AT + (self.sent % SLOTS) as usize * SLOT_WORDS * 4;
        let entry = (self.address + place as u64) | (words.len() as u64) << 42;
        let next = self.next_number();
        let Some(used) = self.memory.enter() else {
            self.error = Some(QueueError::Gone);
            return Err(QueueError::Gone);
        };
        let written = used.write(self.at + place, words)
            && used.write(
                self.at + RING_AT + (self.sent % RING_ENTRIES) as usize * 8,
                &[entry as u32, (entry >> 32) as u32],
            );
        // The card must see the entry before the new end of the ring, and both before the doorbell.
        fence(Ordering::SeqCst);
        let written = written && used.write(self.at + PUT_AT, &[next % RING_ENTRIES]);
        fence(Ordering::SeqCst);
        debug_assert!(written);
        ring();
        self.sent = next;
        Ok(true)
    }
}

/// A token names one queue for the doorbell of the card. It has the number of the channel and of its list. A token
/// with other bits is wrong.
pub const fn is_token(token: u32) -> bool {
    token & !0x007F_0FFF == 0
}

/// The head of a command with `count` words for the engine at `channel`.
pub const fn head(channel: u32, method: u32, count: u32) -> u32 {
    1 << 29 | count << 16 | channel << 13 | method >> 2
}

/// Starts the chain of kernels at `first`. Its last kernel writes the number. `after_all`: the card first ends the
/// work before it. Without it chains can run at the same time, so they must not need each other.
pub const fn launch(first: u64, after_all: bool) -> [u32; 8] {
    // A second refresh of the shader caches does nothing.
    let (method, value) = if after_all { (0x0110, 0) } else { (0x1698, 0x1011) };
    [
        head(1, method, 1),
        value,
        head(1, 0x1698, 1),
        0x1011,
        head(1, 0x02B4, 1),
        (first >> 8) as u32,
        head(1, 0x02BC, 1),
        3,
    ]
}

/// Copies bytes. The card writes `number` to `ended` after them.
pub const fn copy(to: u64, from: u64, bytes: u32, ended: u64, number: u32) -> [u32; 15] {
    [
        // The first copy needs the class of the engine. It changes nothing for a later one.
        head(4, 0, 1),
        0xC5B5,
        head(4, 0x0400, 4),
        (from >> 32) as u32,
        from as u32,
        (to >> 32) as u32,
        to as u32,
        head(4, 0x0418, 1),
        bytes,
        head(4, 0x0240, 3),
        (ended >> 32) as u32,
        ended as u32,
        number,
        // One line after the other work, with the number at the end.
        head(4, 0x0300, 1),
        2 | 1 << 2 | 1 << 3 | 1 << 7 | 1 << 8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    #[repr(C, align(4096))]
    struct Page([AtomicU32; 1024]);

    fn test_memory() -> Arc<SharedMemory> {
        let pages: Vec<Page> = (0..QUEUE_BYTES / PAGE).map(|_| Page([const { AtomicU32::new(0) }; 1024])).collect();
        let start = Box::leak(pages.into_boxed_slice()).as_ptr() as u64;
        Arc::new(unsafe { SharedMemory::new(&[start..start + QUEUE_BYTES as u64]) }.unwrap())
    }

    #[test]
    fn wrap_at_u32_max_refuses_drains_and_retries_same_number() {
        let mem = test_memory();
        let start = u32::MAX - SLOTS;
        assert!(mem.enter().unwrap().write(ENDED_AT, &[start]));
        let mut q = CardQueue {
            memory: mem.clone(),
            at: 0,
            address: 0x20_0000_0000,
            sent: start,
            ended: start,
            error: None,
        };
        // Fill all SLOTS entries up to sent == u32::MAX so next_number() wraps to 0.
        for expected in (start + 1)..=u32::MAX {
            assert_eq!(q.next_number(), expected);
            assert_eq!(q.has_ended(expected), Ok(false));
            assert_eq!(q.submit(&[expected], || ()), Ok(true));
        }
        assert_eq!(q.sent, u32::MAX);
        let wrapped = q.next_number();
        assert_eq!(wrapped, 0);
        // Refused because the queue is full: wrapped fence 0 must NOT report ended.
        assert_eq!(q.submit(&[0], || panic!("doorbell on full queue")), Ok(false));
        assert_eq!(q.has_ended(wrapped), Ok(false));
        assert_eq!(q.next_number(), 0);
        // Drain up to u32::MAX; fence 0 is still unsubmitted so still false.
        assert!(mem.enter().unwrap().write(ENDED_AT, &[u32::MAX]));
        assert_eq!(q.in_flight(), Ok(0));
        assert_eq!(q.has_ended(u32::MAX), Ok(true));
        assert_eq!(q.has_ended(wrapped), Ok(false));
        // Also verify an invalid empty submit at the wrap point does not advance or complete 0.
        assert_eq!(q.submit(&[], || panic!("doorbell on empty")), Ok(false));
        assert_eq!(q.has_ended(wrapped), Ok(false));
        assert_eq!(q.next_number(), 0);
        // Retry with the exact same wrapped number 0.
        assert_eq!(q.submit(&[0xCAFE], || ()), Ok(true));
        assert_eq!(q.sent, 0);
        let mut put = [u32::MAX];
        assert!(mem.enter().unwrap().read(PUT_AT, &mut put));
        assert_eq!(put[0], 0);
        assert_eq!(q.has_ended(u32::MAX), Ok(true));
        assert_eq!(q.has_ended(0), Ok(false));
        assert_eq!(q.has_ended(1), Ok(false));
        // Card completes wrapped fence 0.
        assert!(mem.enter().unwrap().write(ENDED_AT, &[0]));
        assert_eq!(q.has_ended(0), Ok(true));
        assert_eq!(q.has_ended(u32::MAX), Ok(true));
        assert_eq!(q.has_ended(1), Ok(false));
        // Next submission 1 works cleanly after the wrap.
        assert_eq!(q.next_number(), 1);
        assert_eq!(q.submit(&[1], || ()), Ok(true));
        assert_eq!(q.has_ended(1), Ok(false));
        // A future fence 2 that was never submitted triggers QueueError::Wrong.
        assert!(mem.enter().unwrap().write(ENDED_AT, &[2]));
        assert_eq!(q.has_ended(1), Err(QueueError::Wrong));
    }
}
