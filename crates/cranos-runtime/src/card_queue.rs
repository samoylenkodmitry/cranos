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
        let whole =
            |r: &Range<u64>| r.start < r.end && (r.start | r.end).is_multiple_of(PAGE as u64);
        if ranges.is_empty() || !ranges.iter().all(whole) {
            return None;
        }
        let mut total_pages = 0usize;
        for r in ranges {
            let span = (r.end - r.start) / PAGE as u64;
            total_pages = total_pages.checked_add(usize::try_from(span).ok()?)?;
        }
        let mut pages = Vec::with_capacity(total_pages);
        for r in ranges {
            pages.extend(r.clone().step_by(PAGE));
        }
        Some(Self {
            pages,
            ended: AtomicBool::new(false),
            uses: AtomicU32::new(0),
        })
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.pages.len() * PAGE
    }

    /// `None` after the end. The pages stay as long as the use lives, so it must be short.
    #[inline]
    pub fn enter(&self) -> Option<SharedUse<'_>> {
        self.uses.fetch_add(1, Ordering::SeqCst);
        let used = SharedUse(self);
        (!self.ended.load(Ordering::SeqCst)).then_some(used)
    }

    #[inline]
    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub fn is_free(&self) -> bool {
        self.ended.load(Ordering::SeqCst) && self.uses.load(Ordering::SeqCst) == 0
    }
}

/// See [`SharedMemory::enter`].
pub struct SharedUse<'a>(&'a SharedMemory);

impl Drop for SharedUse<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.uses.fetch_sub(1, Ordering::SeqCst);
    }
}

impl SharedUse<'_> {
    #[inline]
    unsafe fn word_slice(&self, page_base: usize, page_off: usize, count: usize) -> &[AtomicU32] {
        // SAFETY: caller guarantees `page_off + count * 4 <= PAGE` and `page_off % 4 == 0`
        // inside a valid page of `self.0.pages`.
        unsafe { core::slice::from_raw_parts((page_base + page_off) as *const AtomicU32, count) }
    }

    #[inline]
    unsafe fn byte_slice(&self, page_base: usize, page_off: usize, count: usize) -> &[AtomicU8] {
        // SAFETY: caller guarantees `page_off + count <= PAGE` inside a valid page of `self.0.pages`.
        unsafe { core::slice::from_raw_parts((page_base + page_off) as *const AtomicU8, count) }
    }

    /// `false` when a part of the words lies outside of the memory.
    #[must_use]
    pub fn write(&self, at: usize, words: &[u32]) -> bool {
        let Some(bytes) = words.len().checked_mul(4) else {
            return false;
        };
        if !at.is_multiple_of(4) || at.checked_add(bytes).is_none_or(|end| end > self.0.bytes()) {
            return false;
        }
        let mut pos = at;
        let mut rem = words;
        while !rem.is_empty() {
            let page_base = self.0.pages[pos >> 12] as usize;
            let page_off = pos & (PAGE - 1);
            let take = rem.len().min((PAGE - page_off) >> 2);
            let dst = unsafe { self.word_slice(page_base, page_off, take) };
            for (place, &word) in dst.iter().zip(&rem[..take]) {
                place.store(word, Ordering::Relaxed);
            }
            pos += take * 4;
            rem = &rem[take..];
        }
        true
    }

    #[must_use]
    pub fn read(&self, at: usize, words: &mut [u32]) -> bool {
        let Some(bytes) = words.len().checked_mul(4) else {
            return false;
        };
        if !at.is_multiple_of(4) || at.checked_add(bytes).is_none_or(|end| end > self.0.bytes()) {
            return false;
        }
        let mut pos = at;
        let mut rem = words;
        while !rem.is_empty() {
            let page_base = self.0.pages[pos >> 12] as usize;
            let page_off = pos & (PAGE - 1);
            let take = rem.len().min((PAGE - page_off) >> 2);
            let src = unsafe { self.word_slice(page_base, page_off, take) };
            for (dst, place) in rem[..take].iter_mut().zip(src) {
                *dst = place.load(Ordering::Acquire);
            }
            pos += take * 4;
            rem = &mut rem[take..];
        }
        true
    }

    /// `false` when a part of the bytes lies outside of the memory.
    #[must_use]
    pub fn write_bytes(&self, at: usize, data: &[u8]) -> bool {
        if at
            .checked_add(data.len())
            .is_none_or(|end| end > self.0.bytes())
        {
            return false;
        }
        let mut pos = at;
        let mut rem = data;
        while !rem.is_empty() {
            let page_base = self.0.pages[pos >> 12] as usize;
            let mut page_off = pos & (PAGE - 1);
            let take = rem.len().min(PAGE - page_off);
            let mut chunk = &rem[..take];

            let lead = ((4 - (page_off & 3)) & 3).min(chunk.len());
            if lead > 0 {
                let dst = unsafe { self.byte_slice(page_base, page_off, lead) };
                for (place, &b) in dst.iter().zip(&chunk[..lead]) {
                    place.store(b, Ordering::Relaxed);
                }
                page_off += lead;
                chunk = &chunk[lead..];
            }

            let (words, tail) = chunk.as_chunks::<4>();
            if !words.is_empty() {
                let dst = unsafe { self.word_slice(page_base, page_off, words.len()) };
                for (place, bytes) in dst.iter().zip(words) {
                    place.store(u32::from_le_bytes(*bytes), Ordering::Relaxed);
                }
                page_off += words.len() * 4;
            }

            if !tail.is_empty() {
                let dst = unsafe { self.byte_slice(page_base, page_off, tail.len()) };
                for (place, &b) in dst.iter().zip(tail) {
                    place.store(b, Ordering::Relaxed);
                }
            }

            pos += take;
            rem = &rem[take..];
        }
        true
    }

    /// `false` when a part of the bytes lies outside of the memory.
    #[must_use]
    pub fn read_bytes(&self, at: usize, out: &mut [u8]) -> bool {
        if at
            .checked_add(out.len())
            .is_none_or(|end| end > self.0.bytes())
        {
            return false;
        }
        let mut pos = at;
        let mut rem = out;
        while !rem.is_empty() {
            let page_base = self.0.pages[pos >> 12] as usize;
            let mut page_off = pos & (PAGE - 1);
            let take = rem.len().min(PAGE - page_off);
            let (mut chunk, rest) = rem.split_at_mut(take);

            let lead = ((4 - (page_off & 3)) & 3).min(chunk.len());
            if lead > 0 {
                let src = unsafe { self.byte_slice(page_base, page_off, lead) };
                let (dst_lead, after_lead) = chunk.split_at_mut(lead);
                for (dst, place) in dst_lead.iter_mut().zip(src) {
                    *dst = place.load(Ordering::Acquire);
                }
                page_off += lead;
                chunk = after_lead;
            }

            let (words, tail) = chunk.as_chunks_mut::<4>();
            if !words.is_empty() {
                let src = unsafe { self.word_slice(page_base, page_off, words.len()) };
                for (dst, place) in words.iter_mut().zip(src) {
                    *dst = place.load(Ordering::Acquire).to_le_bytes();
                }
                page_off += words.len() * 4;
            }

            if !tail.is_empty() {
                let src = unsafe { self.byte_slice(page_base, page_off, tail.len()) };
                for (dst, place) in tail.iter_mut().zip(src) {
                    *dst = place.load(Ordering::Acquire);
                }
            }

            pos += take;
            rem = rest;
        }
        true
    }

    /// Zeros `len` bytes starting at `at`, returning `false` if out of bounds.
    #[must_use]
    pub fn zero_bytes(&self, at: usize, len: usize) -> bool {
        if at.checked_add(len).is_none_or(|end| end > self.0.bytes()) {
            return false;
        }
        let mut pos = at;
        let mut rem = len;
        while rem > 0 {
            let page_base = self.0.pages[pos >> 12] as usize;
            let mut page_off = pos & (PAGE - 1);
            let take = rem.min(PAGE - page_off);
            let mut left = take;

            let lead = ((4 - (page_off & 3)) & 3).min(left);
            if lead > 0 {
                let dst = unsafe { self.byte_slice(page_base, page_off, lead) };
                for place in dst {
                    place.store(0, Ordering::Relaxed);
                }
                page_off += lead;
                left -= lead;
            }

            let word_count = left >> 2;
            if word_count > 0 {
                let dst = unsafe { self.word_slice(page_base, page_off, word_count) };
                for place in dst {
                    place.store(0, Ordering::Relaxed);
                }
                page_off += word_count * 4;
                left &= 3;
            }

            if left > 0 {
                let dst = unsafe { self.byte_slice(page_base, page_off, left) };
                for place in dst {
                    place.store(0, Ordering::Relaxed);
                }
            }

            pos += take;
            rem -= take;
        }
        true
    }
}

/// Bytes of one queue.
pub const QUEUE_BYTES: usize = 0x10000;
const PUT_AT: usize = 0x8C;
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
        let fits = at
            .checked_add(QUEUE_BYTES)
            .is_some_and(|end| end <= memory.bytes());
        (fits && (at as u64 | address).is_multiple_of(PAGE as u64) && address < 1 << 40).then_some(
            Self {
                memory,
                at,
                address,
                sent: 0,
                ended: 0,
                error: None,
            },
        )
    }

    /// The work must write [`Self::next_number`] to this address when it ends.
    #[inline]
    pub fn ended_address(&self) -> u64 {
        self.address + ENDED_AT as u64
    }

    /// The number of the next [`Self::submit`]. The numbers go up by one and start again at 0 after the largest one.
    #[inline]
    pub fn next_number(&self) -> u32 {
        self.sent.wrapping_add(1)
    }

    /// Work that has not ended yet.
    pub fn in_flight(&mut self) -> Result<u32, QueueError> {
        self.look()?;
        Ok(self.sent.wrapping_sub(self.ended))
    }

    #[inline]
    fn look_with(
        at: usize,
        sent: u32,
        ended: &mut u32,
        error: &mut Option<QueueError>,
        used: &SharedUse<'_>,
    ) -> Result<(), QueueError> {
        let mut seen = [0];
        let looked = used.read(at + ENDED_AT, &mut seen);
        let ahead = sent.wrapping_sub(*ended);
        if !looked {
            *error = Some(QueueError::Gone);
        } else if seen[0].wrapping_sub(*ended) > ahead {
            *error = Some(QueueError::Wrong);
        } else {
            *ended = seen[0];
        }
        error.map_or(Ok(()), Err)
    }

    fn look(&mut self) -> Result<(), QueueError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let Some(used) = self.memory.enter() else {
            self.error = Some(QueueError::Gone);
            return Err(QueueError::Gone);
        };
        Self::look_with(self.at, self.sent, &mut self.ended, &mut self.error, &used)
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
        if let Some(error) = self.error {
            return Err(error);
        }
        let Some(used) = self.memory.enter() else {
            self.error = Some(QueueError::Gone);
            return Err(QueueError::Gone);
        };
        Self::look_with(self.at, self.sent, &mut self.ended, &mut self.error, &used)?;
        if self.sent.wrapping_sub(self.ended) >= SLOTS
            || words.is_empty()
            || words.len() > SLOT_WORDS
        {
            return Ok(false);
        }
        // The card can still read the words of work in flight, so each one has its own place.
        let place = WORDS_AT + (self.sent % SLOTS) as usize * SLOT_WORDS * 4;
        let entry = (self.address + place as u64) | (words.len() as u64) << 42;
        let next = self.next_number();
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
    let (method, value) = if after_all {
        (0x0110, 0)
    } else {
        (0x1698, 0x1011)
    };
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
#[path = "tests/card_queue_tests.rs"]
mod tests;
