#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]` zero-allocation Pass-2 hot-path primitives for CranOS bare-metal
//! `compose_rt` (60 Hz), `vr_host` (120 Hz), `live_window` (60 Hz), and `wgpu_custom` (`0xC597`).

use alloc::string::String;
use alloc::vec::Vec;
use core::iter::FusedIterator;

use crate::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};

const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01b3;

/// Fixed-capacity inline list for `Copy` elements (`<= N` stored inline with `0` heap
/// allocations) that spills transparently to a contiguous `Vec<T>` when `len > N` so
/// [`Self::as_slice`] and [`Self::as_mut_slice`] always remain O(1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineCopyList<T: Copy, const N: usize> {
    inline: [T; N],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> InlineCopyList<T, N> {
    /// Creates an empty inline list using `seed` to initialize unused fixed-array slots.
    pub const fn new(seed: T) -> Self {
        Self {
            inline: [seed; N],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Returns the number of stored items.
    #[inline]
    pub fn len(&self) -> usize {
        if self.overflow.is_empty() {
            self.inline_len
        } else {
            self.overflow.len()
        }
    }

    /// Returns `true` when zero elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `item`, allocating on the heap only if `len()` exceeds inline capacity `N`.
    #[inline]
    pub fn push(&mut self, item: T) {
        if self.overflow.is_empty() {
            if self.inline_len < N {
                self.inline[self.inline_len] = item;
                self.inline_len += 1;
                return;
            }
            if N == 0 {
                self.overflow.push(item);
                return;
            }
            self.overflow.reserve(N.saturating_mul(2).max(16));
            self.overflow
                .extend_from_slice(&self.inline[..self.inline_len]);
        }
        self.overflow.push(item);
    }

    /// Extends the list from `iter` without unnecessary intermediate collections.
    #[inline]
    pub fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
    {
        for item in iter {
            self.push(item);
        }
    }

    /// Clears stored items while preserving any existing spill buffer capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    /// Contiguous read-only slice view over all elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.overflow.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.overflow
        }
    }

    /// Contiguous mutable slice view over all elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.overflow.is_empty() {
            &mut self.inline[..self.inline_len]
        } else {
            &mut self.overflow
        }
    }

    /// Sorts stored items in-place with an unstable sort, performing zero heap allocations when
    /// inline.
    #[inline]
    pub fn sort_unstable_by_key<K: Ord>(&mut self, f: impl FnMut(&T) -> K) {
        self.as_mut_slice().sort_unstable_by_key(f);
    }

    /// Sorts `Ord` items in-place.
    #[inline]
    pub fn sort_unstable(&mut self)
    where
        T: Ord,
    {
        self.as_mut_slice().sort_unstable();
    }

    /// Returns an iterator over stored items.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_slice().iter()
    }
}

impl<T: Copy + Default, const N: usize> Default for InlineCopyList<T, N> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

/// Non-`Copy` safe inline list holding up to `N` elements in fixed `[Option<T>; N]` slots with
/// `0` heap allocations before spilling cleanly to `Vec<T>`.
pub struct InlineItemList<T, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T, const N: usize> InlineItemList<T, N> {
    /// Creates an empty inline list with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            inline: [const { None }; N],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Returns the number of stored items.
    #[inline]
    pub fn len(&self) -> usize {
        if self.overflow.is_empty() {
            self.inline_len
        } else {
            self.overflow.len()
        }
    }

    /// Returns `true` when zero elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `item`, spilling existing inline items to `overflow` only once if capacity `N` is
    /// exceeded.
    #[inline]
    pub fn push(&mut self, item: T) {
        if self.overflow.is_empty() {
            if self.inline_len < N {
                self.inline[self.inline_len] = Some(item);
                self.inline_len += 1;
                return;
            }
            if N == 0 {
                self.overflow.push(item);
                return;
            }
            self.overflow.reserve(N.saturating_mul(2).max(16));
            for slot in &mut self.inline[..self.inline_len] {
                if let Some(v) = slot.take() {
                    self.overflow.push(v);
                }
            }
            self.inline_len = 0;
        }
        self.overflow.push(item);
    }

    /// Returns item at `index` if present.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if self.overflow.is_empty() {
            if index < self.inline_len {
                self.inline[index].as_ref()
            } else {
                None
            }
        } else {
            self.overflow.get(index)
        }
    }

    /// Iterates cleanly over stored elements without heap allocations.
    #[inline]
    pub fn iter(&self) -> InlineItemIter<'_, T, N> {
        InlineItemIter {
            list: self,
            pos: 0,
            end: self.len(),
        }
    }

    /// Clears all stored items while retaining spill `Vec` capacity.
    #[inline]
    pub fn clear(&mut self) {
        for slot in &mut self.inline[..self.inline_len] {
            *slot = None;
        }
        self.inline_len = 0;
        self.overflow.clear();
    }
}

impl<T, const N: usize> Default for InlineItemList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for InlineItemList<T, N> {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        if self.overflow.is_empty() {
            for (dst, src) in out.inline[..self.inline_len]
                .iter_mut()
                .zip(&self.inline[..self.inline_len])
            {
                *dst = src.clone();
            }
            out.inline_len = self.inline_len;
        } else {
            out.overflow = self.overflow.clone();
        }
        out
    }
}

impl<T: core::fmt::Debug, const N: usize> core::fmt::Debug for InlineItemList<T, N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Iterator over [`InlineItemList`] yielding `&T` references cleanly without allocations.
pub struct InlineItemIter<'a, T, const N: usize> {
    list: &'a InlineItemList<T, N>,
    pos: usize,
    end: usize,
}

impl<'a, T, const N: usize> Iterator for InlineItemIter<'a, T, N> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        let item = self.list.get(self.pos);
        self.pos += 1;
        item
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end.saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl<T, const N: usize> ExactSizeIterator for InlineItemIter<'_, T, N> {}
impl<T, const N: usize> DoubleEndedIterator for InlineItemIter<'_, T, N> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        self.end -= 1;
        self.list.get(self.end)
    }
}
impl<T, const N: usize> FusedIterator for InlineItemIter<'_, T, N> {}

/// Zero-allocation incremental FNV-1a 64-bit state fingerprint hasher used to detect whether
/// Cranpose `PersistentStore` live snapshots changed on a 60 Hz frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComposeSnapshotHasher {
    state: u64,
}

impl Default for ComposeSnapshotHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl ComposeSnapshotHasher {
    /// Creates a new incremental hasher initialized to the FNV-1a 64-bit basis.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: FNV_OFFSET_BASIS_64,
        }
    }

    /// Mixes raw bytes into the digest.
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        self.state = h;
    }

    /// Mixes a `u64` scalar with domain framing.
    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Mixes an `f32` value (canonicalizing `-0.0` to `+0.0`).
    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        self.write_bytes(&bits.to_le_bytes());
    }

    /// Mixes a length-prefixed UTF-8 slice into the digest.
    #[inline]
    pub fn write_str_framed(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    /// Finalizes and returns the 64-bit fingerprint.
    #[inline]
    pub const fn finish(self) -> u64 {
        self.state
    }
}

/// Rewrites `out[idx]` in place (or appends a new string) reusing existing `String` heap capacity.
#[inline]
pub fn push_str_reuse(out: &mut Vec<String>, idx: usize, value: &str) {
    if let Some(slot) = out.get_mut(idx) {
        slot.clear();
        slot.push_str(value);
    } else {
        out.push(String::from(value));
    }
}

/// Collects `default_tab` plus sorted, deduplicated script app names extracted from `(prefix,
/// suffix)` paths directly into reusable `out`, avoiding intermediate `Vec<String>` churn at 60 Hz.
pub fn collect_unique_app_tabs_into<'a>(
    paths: impl Iterator<Item = &'a str>,
    prefix: &str,
    suffix: &str,
    default_tab: &str,
    out: &mut Vec<String>,
) {
    let mut write_idx = 0usize;
    if !default_tab.is_empty() {
        push_str_reuse(out, write_idx, default_tab);
        write_idx += 1;
    }
    for path in paths {
        let Some(stem) = path
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(suffix))
        else {
            continue;
        };
        if stem.is_empty() || (!default_tab.is_empty() && stem == default_tab) {
            continue;
        }
        if out[..write_idx].iter().any(|existing| existing == stem) {
            continue;
        }
        push_str_reuse(out, write_idx, stem);
        write_idx += 1;
    }
    out.truncate(write_idx);
    let tail_start = usize::from(!default_tab.is_empty());
    if write_idx > tail_start + 1 {
        out[tail_start..write_idx].sort();
    }
}

/// Returns `true` when `next` slice differs element-wise from `cached` (zero heap allocations).
#[inline]
pub fn str_slice_differs(cached: &[String], next: &[String]) -> bool {
    if cached.len() != next.len() {
        return true;
    }
    cached.iter().zip(next.iter()).any(|(a, b)| a != b)
}

/// Updates `slices` in place to hold exactly `[item]` with zero heap reallocations in steady
/// state (eliminating per-frame `vec![Rect { ... }]` allocations in 120 Hz VR delivery).
#[inline]
pub fn vr_assign_single_slice<T: Copy>(slices: &mut Vec<T>, item: T) {
    if slices.is_empty() {
        slices.push(item);
    } else {
        slices[0] = item;
        slices.truncate(1);
    }
}

/// Selects the lowest unoccupied slot in `0..max_slots.min(32)` from `occupied_mask` in O(1).
#[inline]
pub const fn vr_pick_free_slot(occupied_mask: u32, max_slots: usize) -> Option<usize> {
    let limit = if max_slots > 32 { 32 } else { max_slots };
    if limit == 0 {
        return None;
    }
    let valid_mask = if limit == 32 {
        u32::MAX
    } else {
        (1u32 << limit) - 1
    };
    let free_mask = (!occupied_mask) & valid_mask;
    if free_mask == 0 {
        None
    } else {
        Some(free_mask.trailing_zeros() as usize)
    }
}

/// Computes whether the standalone VR cursor datagram should transmit on this tick.
#[inline]
pub const fn vr_cursor_should_send(
    desktop_enabled: bool,
    cur_seq: u64,
    last_seq: u64,
    now_ns: u64,
    last_tx_ns: u64,
    heartbeat_ns: u64,
) -> bool {
    desktop_enabled && (cur_seq != last_seq || now_ns.saturating_sub(last_tx_ns) >= heartbeat_ns)
}

/// Clamps screen-space cursor coordinates to normalized `[0.0, 1.0]` display UVs.
#[inline]
pub fn vr_cursor_uv(x: u32, y: u32, screen_w: u32, screen_h: u32) -> [f32; 2] {
    let dw = screen_w.max(1) as f32;
    let dh = screen_h.max(1) as f32;
    [
        (x as f32 / dw).clamp(0.0, 1.0),
        (y as f32 / dh).clamp(0.0, 1.0),
    ]
}

/// Appends one compact VR NVENC channel diagnostic JSON object directly into `out` WITHOUT
/// clearing existing prefix bytes (`append_*_into` prefix-safety contract).
#[inline]
pub fn append_vr_channel_diag_json_into(
    out: &mut String,
    channel: usize,
    stream_id: u8,
    width: u32,
    height: u32,
    fps: u32,
    frame_idx: u32,
) {
    out.push_str("{\"channel\":");
    push_u64_dec(out, channel as u64);
    out.push_str(",\"stream\":");
    push_u64_dec(out, u64::from(stream_id));
    out.push_str(",\"width\":");
    push_u64_dec(out, u64::from(width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(height));
    out.push_str(",\"fps\":");
    push_u64_dec(out, u64::from(fps));
    out.push_str(",\"frame\":");
    push_u64_dec(out, u64::from(frame_idx));
    out.push('}');
}

/// Appends one lifted-window display summary label `"<title> (<w>x<h>)"` into `out` without
/// clearing existing bytes.
#[inline]
pub fn append_lifted_summary_into(out: &mut String, title: &str, width: u32, height: u32) {
    out.push('"');
    push_json_escape_strict(out, title);
    out.push_str(" (");
    push_u64_dec(out, u64::from(width));
    out.push('x');
    push_u64_dec(out, u64::from(height));
    out.push_str(")\"");
}

/// Refreshes `cached_display_title` ONLY when `(title, app_id, local_win_id)` changed since the
/// last 60 Hz frame, avoiding per-frame title normalization work in `live_window::V2Windows`.
pub fn refresh_cached_display_title_into(
    cached_title: &mut String,
    prev_raw_title: &mut String,
    prev_app_id: &mut String,
    prev_local_win_id: &mut u32,
    title: &str,
    app_id: &str,
    local_win_id: u32,
) {
    if !cached_title.is_empty()
        && *prev_local_win_id == local_win_id
        && prev_raw_title == title
        && prev_app_id == app_id
    {
        return;
    }
    prev_raw_title.clear();
    prev_raw_title.push_str(title);
    prev_app_id.clear();
    prev_app_id.push_str(app_id);
    *prev_local_win_id = local_win_id;
    resolve_v2_display_title_into(title, app_id, local_win_id, cached_title);
}
