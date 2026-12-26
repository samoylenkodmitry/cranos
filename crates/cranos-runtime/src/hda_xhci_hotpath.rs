#![forbid(unsafe_code)]
//! Zero-allocation bare-metal Intel HDA audio and USB 3.0 xHCI hot-path helpers.
//!
//! Covers branchless division-free S16LE volume scaling, chunked F32-to-S16LE & mono-to-stereo
//! conversion, two-span wrapped HDA microphone ring buffering, xHCI Event Ring TRB decoding,
//! stack-only USB port/route formatting, HID boot keyboard/mouse delta decoding, ADB RX buffer
//! compaction, and O(1) xHCI slot-to-class dispatch indexing.

use alloc::vec::Vec;

// ---------------------------------------------------------------------------
// Intel HDA audio hot-path helpers
// ---------------------------------------------------------------------------

// Reciprocal multiplier `ceil(2^37 / 100)` exact for all `|s * vol| <= 32768 * 99`.
const RECIP_100_SHIFT37: i64 = 1_374_389_535;

/// Scales interleaved signed 16-bit little-endian PCM by `vol_pct` (`0..=100`) bit-identically
/// to `((i32::from(s) * i32::from(vol_pct)) / 100) as i16` with zero divisions and zero branches
/// in the sample loop.
pub fn scale_s16le_exact(src: &[u8], dst: &mut [u8], vol_pct: u8) {
    let byte_len = src.len().min(dst.len()) & !1usize;
    if byte_len == 0 {
        return;
    }
    if vol_pct >= 100 {
        dst[..byte_len].copy_from_slice(&src[..byte_len]);
        return;
    }
    if vol_pct == 0 {
        dst[..byte_len].fill(0);
        return;
    }
    let vol = i32::from(vol_pct);
    let (src_samples, _) = src[..byte_len].as_chunks::<2>();
    let (dst_samples, _) = dst[..byte_len].as_chunks_mut::<2>();
    for (out, &inp) in dst_samples.iter_mut().zip(src_samples.iter()) {
        let p = i32::from(i16::from_le_bytes(inp)) * vol;
        let q = ((i64::from(p) * RECIP_100_SHIFT37) >> 37) as i32 + ((p >> 31) & 1);
        *out = (q as i16).to_le_bytes();
    }
}

/// Converts interleaved stereo `f32` samples (`[-1.0, 1.0]`) into signed 16-bit little-endian
/// PCM bytes in `dst`, returning the number of bytes written (always a multiple of 4).
pub fn convert_f32_stereo_to_s16le(samples: &[f32], dst: &mut [u8]) -> usize {
    let count = samples.len().min(dst.len() / 2) & !1usize;
    let byte_len = count * 2;
    let (dst_samples, _) = dst[..byte_len].as_chunks_mut::<2>();
    for (out, &s) in dst_samples.iter_mut().zip(samples[..count].iter()) {
        let clamped = s.clamp(-1.0, 1.0);
        *out = ((clamped * 32_767.0) as i16).to_le_bytes();
    }
    byte_len
}

/// Upmixes mono S16LE bytes into interleaved stereo S16LE bytes (`[L, R]` with `L == R`),
/// returning the number of stereo bytes written.
pub fn upmix_mono_s16le_to_stereo(mono: &[u8], stereo: &mut [u8]) -> usize {
    let samples = (mono.len() / 2).min(stereo.len() / 4);
    let (in_words, _) = mono[..samples * 2].as_chunks::<2>();
    let (out_frames, _) = stereo[..samples * 4].as_chunks_mut::<4>();
    for (frame, &[lo, hi]) in out_frames.iter_mut().zip(in_words.iter()) {
        *frame = [lo, hi, lo, hi];
    }
    samples * 4
}

/// Computes the next contiguous byte count to read from an Intel HDA cyclic capture buffer
/// given current hardware `lpib`, software `read_pos`, total `buf_bytes`, `frame_bytes`, and
/// per-chunk ceiling `max_chunk`.
#[inline]
pub fn plan_hda_capture_chunk(
    lpib: usize,
    read_pos: usize,
    buf_bytes: usize,
    frame_bytes: usize,
    max_chunk: usize,
) -> usize {
    if buf_bytes == 0 || frame_bytes == 0 || max_chunk < frame_bytes || read_pos >= buf_bytes {
        return 0;
    }
    let lpib_mod = lpib % buf_bytes;
    let hw = lpib_mod - (lpib_mod % frame_bytes);
    let avail = if hw >= read_pos {
        hw - read_pos
    } else {
        buf_bytes - read_pos + hw
    };
    let take = avail.min(max_chunk).min(buf_bytes - read_pos);
    take - (take % frame_bytes)
}

/// Capacity (in `i16` samples) of the Intel HDA microphone ring buffer (power of two).
pub const HDA_MIC_RING_SAMPLES: usize = 32_768;

/// Two-span contiguous wrapped stereo `i16` ring buffer for bare-metal HDA microphone capture.
pub struct HdaMicRing {
    buf: [i16; HDA_MIC_RING_SAMPLES],
    head: usize,
    tail: usize,
    len: usize,
}

impl Default for HdaMicRing {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HdaMicRing {
    /// Creates an empty HDA microphone ring buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0; HDA_MIC_RING_SAMPLES],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    /// Resets the ring buffer to empty.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
    }

    /// Returns the number of currently buffered `i16` samples.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no samples are buffered.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pushes interleaved stereo S16LE bytes into the ring, dropping oldest stereo frames on
    /// overflow and writing at most two contiguous non-wrapping slices.
    pub fn push_stereo_s16le(&mut self, bytes: &[u8]) {
        const MASK: usize = HDA_MIC_RING_SAMPLES - 1;
        let frames = bytes.len() / 4;
        if frames == 0 {
            return;
        }
        let total_samples = frames * 2;
        let (src_bytes, write_samples) = if total_samples >= HDA_MIC_RING_SAMPLES {
            // Keep only the newest ring-worth of stereo frames; matches dropping oldest frames.
            let drop_bytes = (total_samples - HDA_MIC_RING_SAMPLES) * 2;
            let start = drop_bytes;
            let end = start + HDA_MIC_RING_SAMPLES * 2;
            self.head = (self.head + total_samples - HDA_MIC_RING_SAMPLES) & MASK;
            self.tail = self.head;
            self.len = 0;
            (&bytes[start..end], HDA_MIC_RING_SAMPLES)
        } else {
            let overflow = (self.len + total_samples).saturating_sub(HDA_MIC_RING_SAMPLES);
            if overflow > 0 {
                self.tail = (self.tail + overflow) & MASK;
                self.len -= overflow;
            }
            (&bytes[..frames * 4], total_samples)
        };

        let first = write_samples.min(HDA_MIC_RING_SAMPLES - self.head);
        let second = write_samples - first;

        let (first_words, _) = src_bytes[..first * 2].as_chunks::<2>();
        for (dst, &w) in self.buf[self.head..self.head + first]
            .iter_mut()
            .zip(first_words.iter())
        {
            *dst = i16::from_le_bytes(w);
        }
        if second > 0 {
            let (second_words, _) = src_bytes[first * 2..write_samples * 2].as_chunks::<2>();
            for (dst, &w) in self.buf[..second].iter_mut().zip(second_words.iter()) {
                *dst = i16::from_le_bytes(w);
            }
        }
        self.head = (self.head + write_samples) & MASK;
        self.len += write_samples;
    }

    /// Drains interleaved stereo `f32` samples (`[-1.0, 1.0)`) using at most two contiguous
    /// auto-vectorizable loops, returning the number of `f32` samples written (always even).
    pub fn drain_f32(&mut self, dst: &mut [f32]) -> usize {
        const INV_I16: f32 = 1.0 / 32_768.0;
        const MASK: usize = HDA_MIC_RING_SAMPLES - 1;
        let n = dst.len().min(self.len) & !1usize;
        if n == 0 {
            return 0;
        }
        let first = n.min(HDA_MIC_RING_SAMPLES - self.tail);
        let second = n - first;
        for (out, &s) in dst[..first]
            .iter_mut()
            .zip(self.buf[self.tail..self.tail + first].iter())
        {
            *out = f32::from(s) * INV_I16;
        }
        if second > 0 {
            for (out, &s) in dst[first..n].iter_mut().zip(self.buf[..second].iter()) {
                *out = f32::from(s) * INV_I16;
            }
        }
        self.tail = (self.tail + n) & MASK;
        self.len -= n;
        n
    }
}

// ---------------------------------------------------------------------------
// USB 3.0 xHCI hot-path helpers
// ---------------------------------------------------------------------------

/// xHCI TRB type ID for Transfer Event.
pub const XHCI_TRB_TRANSFER_EVENT: u8 = 32;
/// xHCI TRB type ID for Command Completion Event.
pub const XHCI_TRB_CMD_COMPLETION: u8 = 33;
/// xHCI TRB type ID for Port Status Change Event.
pub const XHCI_TRB_PORT_STATUS_CHANGE: u8 = 34;

/// Decoded xHCI Event Ring TRB classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XhciEventKind {
    Transfer {
        slot_id: u8,
        dci: u8,
        cc: u8,
        residual: usize,
        trb_addr: u64,
    },
    CommandCompletion {
        trb_addr: u64,
        cc: u8,
        slot_id: u8,
    },
    PortStatusChange {
        port: u8,
    },
    Other(u8),
}

/// Decodes raw xHCI Event Ring TRB fields (`param`, `status`, `control`) with zero allocations.
#[inline]
pub const fn decode_xhci_event_trb(param: u64, status: u32, control: u32) -> XhciEventKind {
    let ty = ((control >> 10) & 0x3F) as u8;
    match ty {
        XHCI_TRB_TRANSFER_EVENT => XhciEventKind::Transfer {
            slot_id: ((control >> 24) & 0xFF) as u8,
            dci: ((control >> 16) & 0x1F) as u8,
            cc: ((status >> 24) & 0xFF) as u8,
            residual: (status & 0x00FF_FFFF) as usize,
            trb_addr: param,
        },
        XHCI_TRB_CMD_COMPLETION => XhciEventKind::CommandCompletion {
            trb_addr: param,
            cc: ((status >> 24) & 0xFF) as u8,
            slot_id: ((control >> 24) & 0xFF) as u8,
        },
        XHCI_TRB_PORT_STATUS_CHANGE => XhciEventKind::PortStatusChange {
            port: ((param >> 24) & 0xFF) as u8,
        },
        other => XhciEventKind::Other(other),
    }
}

/// Advances an xHCI Event Ring dequeue index and toggles the consumer cycle bit on wrap.
#[inline]
pub const fn advance_event_ring(deq: usize, cycle: bool, ring_len: usize) -> (usize, bool) {
    if ring_len == 0 {
        return (0, cycle);
    }
    let next = deq + 1;
    if next >= ring_len {
        (0, !cycle)
    } else {
        (next, cycle)
    }
}

/// Formats a root port and optional 20-bit xHCI downstream hub route (e.g. `"1.2.3"`) into
/// `buf` with zero heap allocations, returning the formatted `&str` slice.
pub fn format_usb_port_into(port: u8, mut route: u32, buf: &mut [u8; 24]) -> &str {
    let mut len = write_u8_dec(port, buf, 0);
    let mut tiers = 0usize;
    while route != 0 && tiers < 5 {
        let hop = (route & 0xF) as u8;
        route >>= 4;
        tiers += 1;
        if len + 3 > buf.len() {
            break;
        }
        buf[len] = b'.';
        len += 1;
        len = write_u8_dec(hop, buf, len);
    }
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}

#[inline]
fn write_u8_dec(val: u8, dst: &mut [u8], mut pos: usize) -> usize {
    if val >= 100 {
        dst[pos] = b'0' + (val / 100);
        pos += 1;
    }
    if val >= 10 {
        dst[pos] = b'0' + ((val / 10) % 10);
        pos += 1;
    }
    dst[pos] = b'0' + (val % 10);
    pos + 1
}

/// Decoded delta for an 8-byte USB HID boot keyboard report (zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidKeyDelta {
    pub mod_changed: Option<u8>,
    pub released: [u8; 6],
    pub released_len: usize,
    pub pressed: [u8; 6],
    pub pressed_len: usize,
    pub next_mods: u8,
    pub next_keys: [u8; 6],
}

/// Computes modifier, key-release, and key-press deltas from an 8-byte USB HID boot keyboard
/// report with zero heap allocations.
pub fn decode_hid_boot_keyboard(
    prev_mods: u8,
    prev_keys: &[u8; 6],
    report: &[u8],
) -> Option<HidKeyDelta> {
    if report.len() < 8 {
        return None;
    }
    let mods = report[0];
    let mod_changed = (mods != prev_mods).then_some(mods);
    let keys: [u8; 6] = [
        report[2], report[3], report[4], report[5], report[6], report[7],
    ];
    let mut released = [0u8; 6];
    let mut released_len = 0usize;
    for &old in prev_keys {
        if old >= 4 && !keys.contains(&old) {
            released[released_len] = old;
            released_len += 1;
        }
    }
    let mut pressed = [0u8; 6];
    let mut pressed_len = 0usize;
    for &key in &keys {
        if key >= 4 && !prev_keys.contains(&key) {
            pressed[pressed_len] = key;
            pressed_len += 1;
        }
    }
    Some(HidKeyDelta {
        mod_changed,
        released,
        released_len,
        pressed,
        pressed_len,
        next_mods: mods,
        next_keys: keys,
    })
}

/// Decoded 3-button delta for USB HID boot/wheel/absolute pointer reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidButtonDelta {
    pub changed_mask: u8,
    pub next_btns: u8,
}

impl HidButtonDelta {
    /// Returns `Some(pressed)` if button `bit` (`0..3`) changed state.
    #[inline]
    pub const fn button_change(self, bit: u8) -> Option<bool> {
        if bit < 3 && (self.changed_mask & (1u8 << bit)) != 0 {
            Some((self.next_btns & (1u8 << bit)) != 0)
        } else {
            None
        }
    }
}

/// Computes 3-button state changes (`0..3`) between `prev_btns` and masked `raw_btns & 0x07`.
#[inline]
pub const fn decode_hid_button_changes(prev_btns: u8, raw_btns: u8) -> HidButtonDelta {
    let next_btns = raw_btns & 0x07;
    HidButtonDelta {
        changed_mask: next_btns ^ prev_btns,
        next_btns,
    }
}

/// Compacts already-consumed prefix bytes in an ADB Bulk IN receive buffer before appending
/// `incoming` bytes, returning the bounded byte count that fits within `max_buffered`.
pub fn adb_rx_prepare_append(
    rx_buf: &mut Vec<u8>,
    rx_pos: &mut usize,
    incoming: usize,
    max_buffered: usize,
) -> usize {
    if *rx_pos >= rx_buf.len() {
        rx_buf.clear();
        *rx_pos = 0;
    } else if *rx_pos > 0
        && (*rx_pos >= 4096 || rx_buf.len().saturating_add(incoming) > max_buffered)
    {
        let avail = rx_buf.len() - *rx_pos;
        rx_buf.copy_within(*rx_pos.., 0);
        rx_buf.truncate(avail);
        *rx_pos = 0;
    }
    let room = max_buffered.saturating_sub(rx_buf.len());
    incoming.min(room)
}

/// Slot dispatch flag: USB Hub interrupt endpoint.
pub const XHCI_SLOT_HUB: u8 = 1 << 0;
/// Slot dispatch flag: USB HID interface (keyboard/mouse/generic HID).
pub const XHCI_SLOT_HID: u8 = 1 << 1;
/// Slot dispatch flag: USB CDC-NCM networking interface.
pub const XHCI_SLOT_NCM: u8 = 1 << 2;
/// Slot dispatch flag: USB ADB bulk interface.
pub const XHCI_SLOT_ADB: u8 = 1 << 3;
/// Slot dispatch flag: Mediated generic USB / UVC interface.
pub const XHCI_SLOT_GENERIC: u8 = 1 << 4;

/// Fixed 256-byte O(1) slot-to-device-class bitmap for fast xHCI transfer event dispatch.
#[derive(Clone, Debug)]
pub struct XhciSlotDispatch {
    flags: [u8; 256],
}

impl Default for XhciSlotDispatch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl XhciSlotDispatch {
    /// Creates an empty slot dispatch table.
    #[inline]
    pub const fn new() -> Self {
        Self { flags: [0; 256] }
    }

    /// Clears all slot bindings before rebuilding from authoritative device lists.
    #[inline]
    pub fn clear(&mut self) {
        self.flags.fill(0);
    }

    /// Marks `slot_id` as owning one or more device classes (`XHCI_SLOT_*` bitmask).
    #[inline]
    pub fn mark(&mut self, slot_id: u8, mask: u8) {
        if slot_id != 0 {
            self.flags[usize::from(slot_id)] |= mask;
        }
    }

    /// Returns the active `XHCI_SLOT_*` bitmask for `slot_id` in O(1).
    #[inline]
    pub const fn flags(&self, slot_id: u8) -> u8 {
        self.flags[slot_id as usize]
    }
}
