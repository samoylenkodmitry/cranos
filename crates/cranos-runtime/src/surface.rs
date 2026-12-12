//! CPU pixels and input for one live surface. No guest pointer crosses a yield.
use alloc::{collections::VecDeque, vec::Vec};

const INPUT_LIMIT: usize = 128;
pub const MOTION: u16 = 1;
pub const BUTTON: u16 = 2;
pub const KEY: u16 = 3;
pub const WHEEL: u16 = 4;
pub const RESIZE: u16 = 5;
pub const FOCUS: u16 = 6;
pub const TICK: u16 = 7;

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

pub struct Channel {
    pub id: Binding,
    events: VecDeque<(u64, u64)>,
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
    pub fn poll(&mut self, id: Binding) -> u64 {
        if id != self.id {
            return 0;
        }
        let Some((event, now)) = self.events.pop_front() else {
            return 0;
        };
        self.consumed += 1;
        if matches!((event >> 48) as u16, BUTTON | KEY | WHEEL) && event & 0xffffff != 0 {
            self.input_ns.get_or_insert(now);
        }
        event
    }

    pub fn publish(&mut self, id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
        if id != self.id {
            return false;
        }
        if !(1..=1920).contains(&width)
            || !(1..=1080).contains(&height)
            || pixels.len() != width as usize * height as usize * 4
        {
            self.rejected += 1;
            return false;
        }
        self.frames += 1;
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

/// Expand a little-endian XRGB8888 surface to the desktop RGBA byte order.
pub fn convert_xrgb(bytes: &mut [u8]) {
    for pixel in bytes.chunks_exact_mut(4) {
        pixel.swap(0, 2);
        pixel[3] = 255;
    }
}

/// Validate a hardware transfer against the source before the first display.
pub fn matches_xrgb(src: &[u8], rgba: &[u8]) -> bool {
    !src.is_empty()
        && src.len() % 4 == 0
        && src.len() == rgba.len()
        && src.chunks_exact(4).zip(rgba.chunks_exact(4)).all(|(s, d)| {
            d == [s[2], s[1], s[0], 255]
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_polls_stop_suspending_the_guest_only_for_startup_or_recent_input() {
        let mut until = 0;
        assert_eq!(poll_deadline(&mut until, 5, 0, 0), 5);
        assert_eq!(poll_deadline(&mut until, 6, 1, 0), 16_000_006);
        let wheel = (WHEEL as u64) << 48 | 5 << 24 | 1;
        assert_eq!(poll_deadline(&mut until, 7, 1, wheel), 7);
        assert_eq!(poll_deadline(&mut until, 250_000_006, 1, 0), 250_000_006);
        assert_eq!(poll_deadline(&mut until, 250_000_007, 1, 0), 266_000_007);
    }

    #[test]
    fn conversion_replaces_unused_bits_and_rejects_stale_output() {
        let src = [2, 5, 7, 0, 10, 27, 0, 255];
        let mut out = src;
        convert_xrgb(&mut out);
        assert_eq!(out, [7, 5, 2, 255, 0, 27, 10, 255]);
        assert!(matches_xrgb(&src, &out));
        assert!(!matches_xrgb(&src, &src));
        assert!(!matches_xrgb(&src, &out[..4]));
        assert!(!matches_xrgb(&src[..5], &out[..5]));
        out[7] = 0;
        assert!(!matches_xrgb(&src, &out));
    }
}
