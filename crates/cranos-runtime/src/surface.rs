#![forbid(unsafe_code)]

//! CPU pixels and input for one live surface. No guest pointer crosses a yield.
use alloc::{collections::VecDeque, vec::Vec};

/// Maximum width and height accepted for one desktop surface frame.
pub const MAX_SURFACE_W: u32 = 3840;
pub const MAX_SURFACE_H: u32 = 2160;
/// Maximum characters in one desktop text submission.
pub const MAX_TEXT_CHARS: usize = 256;
/// One full text request can arrive between guest polls. A shifted character of
/// another layout needs five events. Keep room for focus, pointer and other pending events.
pub const INPUT_LIMIT: usize = 5 * MAX_TEXT_CHARS + 256;
pub const MOTION: u16 = 1;
pub const BUTTON: u16 = 2;
pub const KEY: u16 = 3;
pub const WHEEL: u16 = 4;
pub const RESIZE: u16 = 5;
pub const FOCUS: u16 = 6;
pub const TICK: u16 = 7;
pub const CTL: u16 = 8;
/// Keyboard layouts and Caps Lock, see [`crate::guest_keyboard::Layouts::words`]. The number 10 belongs
/// to [`crate::window_protocol_v2`], which also has a 9 for one window.
pub const KEYBOARD: u16 = 11;
/// A person wants to see one program of a shared guest: `a` is its first process, `b` is its launch. The number
/// 12 belongs to [`crate::window_protocol_v2`].
pub const SHOW: u16 = 13;
/// The end of an X11 session. `a = 0` asks each window to close. `a = 1` ends the programs and the display.
pub const CLOSE: u16 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub instance: u64,
    pub surface: u64,
}

pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub seq: u64,
    pub input_ns: Option<u64>,
}

/// Optional, guest-reported stage durations for a diagnostic frame. The
/// guest measures elapsed microseconds from receiving one input event.
/// Only the host measures queueing, publication and desktop presentation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameTiming {
    pub event: u64,
    pub frame: u64,
    pub queued: u64,
    pub delivered: u64,
    pub stages_us: [u32; 5],
    pub marked: u64,
    pub published: u64,
    pub presented: u64,
}

pub struct Channel {
    pub id: Binding,
    events: VecDeque<(u64, u64)>,
    timing: Option<FrameTiming>,
    pending: Option<Frame>,
    input_ns: Option<u64>,
    pub frames: u64,
    pub rejected: u64,
    pub dropped: u64,
    pub consumed: u64,
}

impl Channel {
    pub fn new(id: Binding) -> Self {
        Self {
            id,
            events: VecDeque::new(),
            timing: None,
            pending: None,
            input_ns: None,
            frames: 0,
            rejected: 0,
            dropped: 0,
            consumed: 0,
        }
    }

    pub fn push(&mut self, id: Binding, kind: u16, a: u32, b: u32, now: u64) -> bool {
        if self.id != id || kind == 0 || a > 0xffffff || b > 0xffffff {
            return false;
        }
        // A lost release must not leave the guest drawing after focus changes.
        if kind == FOCUS && a == 0 {
            self.events.clear();
            self.timing = None;
            self.input_ns = None;
        }
        if matches!(kind, MOTION | RESIZE)
            && self
                .events
                .back()
                .is_some_and(|(e, _)| e >> 48 == kind as u64)
        {
            self.events.pop_back();
        }
        if self.events.len() == INPUT_LIMIT {
            self.dropped += 1;
            if let Some(i) = self
                .events
                .iter()
                .position(|(e, _)| e >> 48 == MOTION as u64)
            {
                self.events.remove(i);
            } else {
                self.events.pop_front();
            }
        }
        self.events
            .push_back((((kind as u64) << 48) | ((a as u64) << 24) | b as u64, now));
        true
    }

    pub fn queued(&self) -> usize {
        self.events.len()
    }
    pub fn poll(&mut self, id: Binding, delivered: u64) -> u64 {
        if id != self.id {
            return 0;
        }
        let Some((event, now)) = self.events.pop_front() else {
            return 0;
        };
        self.consumed += 1;
        if matches!((event >> 48) as u16, BUTTON | KEY | WHEEL) && event & 0xffffff != 0 {
            self.input_ns.get_or_insert(now);
            self.timing = Some(FrameTiming {
                event: self.consumed,
                frame: 0,
                queued: now,
                delivered,
                stages_us: [0; 5],
                marked: 0,
                published: 0,
                presented: 0,
            });
        }
        event
    }

    /// Tag only the next frame. Never apply a delayed report to a new press
    /// or carry the mark to a replacement when a frame is dropped.
    pub fn mark(&mut self, id: Binding, words: [u64; 3], now: u64) -> bool {
        let Some(t) = &mut self.timing else {
            return false;
        };
        let [a, b, c] = words;
        let stages = [
            a as u32,
            (b >> 32) as u32,
            b as u32,
            (c >> 32) as u32,
            c as u32,
        ];
        if self.id != id
            || t.event != a >> 32
            || t.frame != 0
            || now < t.delivered
            || !stages.is_sorted()
            || stages[4] == 0
            || stages[4] > 10_000_000
        {
            return false;
        }
        t.frame = self.frames + 1;
        t.stages_us = stages;
        t.marked = now;
        true
    }

    pub fn reject(&mut self) {
        self.rejected += 1;
        if self.timing.is_some_and(|t| t.frame > self.frames) {
            self.timing = None;
        }
    }

    pub fn presented(&mut self, seq: u64, now: u64) {
        if let Some(t) = &mut self.timing
            && t.frame == seq
            && t.published != 0
            && t.presented == 0
        {
            t.presented = now;
        }
    }

    pub fn frame_timing(&self) -> Option<FrameTiming> {
        self.timing.filter(|t| t.presented != 0)
    }

    pub fn publish(
        &mut self,
        id: Binding,
        width: u32,
        height: u32,
        pixels: &mut Vec<u8>,
        now: u64,
    ) -> bool {
        if id != self.id {
            return false;
        }
        if !(1..=MAX_SURFACE_W).contains(&width)
            || !(1..=MAX_SURFACE_H).contains(&height)
            || pixels.len() != width as usize * height as usize * 4
        {
            self.reject();
            return false;
        }
        self.frames += 1;
        if let Some(t) = &mut self.timing
            && t.frame == self.frames
        {
            t.published = now;
        }
        let old = self.pending.take();
        let input_ns = old
            .as_ref()
            .and_then(|f| f.input_ns)
            .or(self.input_ns.take());
        self.pending = Some(Frame {
            width,
            height,
            pixels: core::mem::take(pixels),
            seq: self.frames,
            input_ns,
        });
        if let Some(previous) = old {
            *pixels = previous.pixels;
        }
        true
    }

    pub fn take(&mut self) -> Option<Frame> {
        self.pending.take()
    }
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
}

/// Throttle an idle display bridge after startup. Only real input can
/// extend the short interactive interval. Idle polls cannot renew it.
pub fn poll_deadline(active_until: &mut u64, now: u64, frames: u64, event: u64) -> u64 {
    if matches!((event >> 48) as u16, MOTION | KEY | BUTTON | WHEEL) {
        *active_until = now.saturating_add(250_000_000);
    }
    if frames == 0 || event != 0 || now < *active_until {
        now
    } else {
        now.saturating_add(16_000_000)
    }
}

#[inline(always)]
const fn swar_xrgb_to_rgba_u64(w: u64) -> u64 {
    ((w & 0x00FF_0000_00FF_0000) >> 16)
        | ((w & 0x0000_00FF_0000_00FF) << 16)
        | (w & 0x0000_FF00_0000_FF00)
        | 0xFF00_0000_FF00_0000
}

/// Expand a little-endian XRGB8888 surface to the desktop RGBA byte order.
pub fn convert_xrgb(bytes: &mut [u8]) {
    let (blocks, tail) = bytes.as_chunks_mut::<32>();
    for blk in blocks {
        for chunk in blk.as_chunks_mut::<8>().0 {
            let swapped = swar_xrgb_to_rgba_u64(u64::from_le_bytes(*chunk));
            *chunk = swapped.to_le_bytes();
        }
    }
    let (pairs, rem) = tail.as_chunks_mut::<8>();
    for chunk in pairs {
        let swapped = swar_xrgb_to_rgba_u64(u64::from_le_bytes(*chunk));
        *chunk = swapped.to_le_bytes();
    }
    for pixel in rem.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
        pixel[3] = 255;
    }
}

/// Validate a hardware transfer against the source before the first display.
pub fn matches_xrgb(src: &[u8], rgba: &[u8]) -> bool {
    if src.is_empty() || !src.len().is_multiple_of(4) || src.len() != rgba.len() {
        return false;
    }
    let (s_blocks, s_tail) = src.as_chunks::<32>();
    let (d_blocks, d_tail) = rgba.as_chunks::<32>();
    for (sb, db) in s_blocks.iter().zip(d_blocks.iter()) {
        let mut diff = 0u64;
        for (sc, dc) in sb
            .as_chunks::<8>()
            .0
            .iter()
            .zip(db.as_chunks::<8>().0.iter())
        {
            let expected = swar_xrgb_to_rgba_u64(u64::from_le_bytes(*sc));
            diff |= expected ^ u64::from_le_bytes(*dc);
        }
        if diff != 0 {
            return false;
        }
    }
    let (s_pairs, s_rem) = s_tail.as_chunks::<8>();
    let (d_pairs, d_rem) = d_tail.as_chunks::<8>();
    for (sc, dc) in s_pairs.iter().zip(d_pairs.iter()) {
        let expected = swar_xrgb_to_rgba_u64(u64::from_le_bytes(*sc));
        if expected != u64::from_le_bytes(*dc) {
            return false;
        }
    }
    s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks::<4>().0.iter())
        .all(|(s, d)| *d == [s[2], s[1], s[0], 255])
}
