//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) zero-allocation hot-path
//! helpers for bare-metal `cranpose_host`, `clipboard`, `search_index`, `vr_captures`, and
//! `net_tasks`.
#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::openai_sse::push_u64_dec;

#[inline]
fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
    }
    push_u64_dec(out, val.unsigned_abs());
}

/// Cardinal and diagonal edge resize directions for decorated windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecorResizeDir {
    North,
    South,
    West,
    East,
    NorthWest,
    NorthEast,
    SouthWest,
    SouthEast,
}

/// Classifies whether local outer pointer coordinates `(rx, ry)` lie within `edge` logical units
/// of a decorated window's resizable border.
#[inline]
pub fn classify_decor_resize_edge(
    rx: f32,
    ry: f32,
    outer_w: f32,
    outer_h: f32,
    edge: f32,
) -> Option<DecorResizeDir> {
    let left = rx < edge;
    let right = rx >= outer_w - edge;
    let top = ry < edge;
    let bottom = ry >= outer_h - edge;
    if !(left | right | top | bottom) {
        return None;
    }
    match (top, bottom, left, right) {
        (true, _, true, _) => Some(DecorResizeDir::NorthWest),
        (true, _, _, true) => Some(DecorResizeDir::NorthEast),
        (_, true, true, _) => Some(DecorResizeDir::SouthWest),
        (_, true, _, true) => Some(DecorResizeDir::SouthEast),
        (true, _, _, _) => Some(DecorResizeDir::North),
        (_, true, _, _) => Some(DecorResizeDir::South),
        (_, _, true, _) => Some(DecorResizeDir::West),
        (_, _, _, true) => Some(DecorResizeDir::East),
        _ => None,
    }
}

/// Inputs for an interactive decorated/borderless window resize step.
#[derive(Clone, Copy, Debug)]
pub struct ResizeDragInput {
    pub dir: DecorResizeDir,
    pub dx: f32,
    pub dy: f32,
    pub orig_outer_x: f32,
    pub orig_outer_y: f32,
    pub orig_content_w: f32,
    pub orig_content_h: f32,
    pub min_w: f32,
    pub max_w: f32,
    pub min_h: f32,
    pub max_h: f32,
}

/// Unclamped-origin, size-clamped window geometry produced by [`compute_resize_drag_rect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResizeDragResult {
    pub outer_x: f32,
    pub outer_y: f32,
    pub content_w: f32,
    pub content_h: f32,
}

/// Computes the updated `(outer_x, outer_y, content_w, content_h)` for one interactive resize
/// pointer move while keeping west/north anchor edges exact under min/max clamping.
#[inline]
pub fn compute_resize_drag_rect(input: ResizeDragInput) -> ResizeDragResult {
    let moves_west = matches!(
        input.dir,
        DecorResizeDir::West | DecorResizeDir::NorthWest | DecorResizeDir::SouthWest
    );
    let moves_east = matches!(
        input.dir,
        DecorResizeDir::East | DecorResizeDir::NorthEast | DecorResizeDir::SouthEast
    );
    let moves_north = matches!(
        input.dir,
        DecorResizeDir::North | DecorResizeDir::NorthWest | DecorResizeDir::NorthEast
    );
    let moves_south = matches!(
        input.dir,
        DecorResizeDir::South | DecorResizeDir::SouthWest | DecorResizeDir::SouthEast
    );
    let raw_w = if moves_east {
        input.orig_content_w + input.dx
    } else if moves_west {
        input.orig_content_w - input.dx
    } else {
        input.orig_content_w
    };
    let raw_h = if moves_south {
        input.orig_content_h + input.dy
    } else if moves_north {
        input.orig_content_h - input.dy
    } else {
        input.orig_content_h
    };
    let max_w = input.max_w.max(input.min_w);
    let max_h = input.max_h.max(input.min_h);
    let content_w = raw_w.clamp(input.min_w, max_w);
    let content_h = raw_h.clamp(input.min_h, max_h);
    let outer_x = if moves_west {
        input.orig_outer_x + (input.orig_content_w - content_w)
    } else {
        input.orig_outer_x
    };
    let outer_y = if moves_north {
        input.orig_outer_y + (input.orig_content_h - content_h)
    } else {
        input.orig_outer_y
    };
    ResizeDragResult {
        outer_x,
        outer_y,
        content_w,
        content_h,
    }
}

/// Resizes `buf` to `needed` bytes and guarantees all bytes are zero, touching every byte at most
/// once (avoiding the double-zero of `resize(needed, 0)` followed by `fill(0)` on grow).
#[inline]
pub fn rgba_resize_zero_once(buf: &mut Vec<u8>, needed: usize) {
    let old_len = buf.len();
    buf[..old_len.min(needed)].fill(0);
    buf.resize(needed, 0);
}

/// Borrowed descriptor of one managed window for [`write_window_debug_summary_into`].
#[derive(Clone, Copy, Debug)]
pub struct WindowDebugSummaryItem<'a> {
    pub title: &'a str,
    pub outer_x: f32,
    pub outer_y: f32,
    pub content_w: f32,
    pub content_h: f32,
    pub decorations: bool,
    pub visible: bool,
}

#[inline]
fn push_debug_quoted_str(out: &mut String, s: &str) {
    if s.bytes()
        .all(|b| (0x20..0x7F).contains(&b) && b != b'"' && b != b'\\')
    {
        out.push('"');
        out.push_str(s);
        out.push('"');
        return;
    }
    let _ = core::fmt::write(out, format_args!("{s:?}"));
}

#[inline]
fn push_f32_round0(out: &mut String, v: f32) {
    if !v.is_finite() {
        if v.is_nan() {
            out.push_str("NaN");
        } else if v.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
        return;
    }
    let rounded = libm::rintf(v);
    if rounded == 0.0 && rounded.is_sign_negative() {
        out.push_str("-0");
        return;
    }
    if rounded >= i64::MIN as f32 && rounded <= (i64::MAX - 1024) as f32 {
        push_i64_dec(out, rounded as i64);
    } else {
        let _ = core::fmt::write(out, format_args!("{v:.0}"));
    }
}

/// Formats `WindowRouter::debug_summary` directly into `out` without per-window `core::fmt`
/// machinery, reusing `out`'s existing buffer.
#[inline]
pub fn write_window_debug_summary_into<'a>(
    out: &mut String,
    active_label: &str,
    hovered_label: &str,
    icon_label: &str,
    windows: &[WindowDebugSummaryItem<'a>],
) {
    out.clear();
    out.push_str("active=");
    out.push_str(active_label);
    out.push_str(" hovered=");
    out.push_str(hovered_label);
    out.push_str(" icon=");
    out.push_str(icon_label);
    out.push_str(" count=");
    push_u64_dec(out, windows.len() as u64);
    out.push_str(" [");
    for (i, w) in windows.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_debug_quoted_str(out, w.title);
        out.push_str("@(");
        push_f32_round0(out, w.outer_x);
        out.push(',');
        push_f32_round0(out, w.outer_y);
        out.push(',');
        push_f32_round0(out, w.content_w);
        out.push('x');
        push_f32_round0(out, w.content_h);
        out.push_str(",d=");
        out.push(if w.decorations { '1' } else { '0' });
        out.push_str(",v=");
        out.push(if w.visible { '1' } else { '0' });
        out.push(')');
    }
    out.push(']');
}

/// Single-pass binary-file heuristic matching `search_index::is_probably_binary`:
/// inspects at most the first 512 bytes, returning `true` immediately on a NUL byte or as soon as
/// non-whitespace ASCII control bytes exceed `probe.len() / 8` (`ctrl * 8 > probe.len()`).
#[inline]
pub fn is_probably_binary_fast(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(512)];
    if probe.is_empty() {
        return false;
    }
    let limit = probe.len() >> 3;
    let mut ctrl = 0usize;
    for &b in probe {
        if b < 0x20 {
            if b == 0 {
                return true;
            }
            if !matches!(b, b'\n' | b'\r' | b'\t') {
                ctrl += 1;
                if ctrl > limit {
                    return true;
                }
            }
        }
    }
    false
}

/// Length-bucketed O(1) case-insensitive directory skip filter for the NVMe search indexer,
/// matching all 15 skipped directories (`.git`, `target`, `node_modules`, `build`, `__pycache__`,
/// `.cache`, `dist`, `.cargo`, `proc`, `sys`, `dev`, `run`, `$Recycle.Bin`,
/// `System Volume Information`, `WinSxS`).
#[inline]
pub fn should_skip_search_dir(name: &str) -> bool {
    match name.len() {
        3 => {
            name.eq_ignore_ascii_case("sys")
                || name.eq_ignore_ascii_case("dev")
                || name.eq_ignore_ascii_case("run")
        }
        4 => {
            name.eq_ignore_ascii_case(".git")
                || name.eq_ignore_ascii_case("dist")
                || name.eq_ignore_ascii_case("proc")
        }
        5 => name.eq_ignore_ascii_case("build"),
        6 => {
            name.eq_ignore_ascii_case("target")
                || name.eq_ignore_ascii_case(".cache")
                || name.eq_ignore_ascii_case(".cargo")
                || name.eq_ignore_ascii_case("WinSxS")
        }
        11 => name.eq_ignore_ascii_case("__pycache__"),
        12 => {
            name.eq_ignore_ascii_case("node_modules") || name.eq_ignore_ascii_case("$Recycle.Bin")
        }
        25 => name.eq_ignore_ascii_case("System Volume Information"),
        _ => false,
    }
}

/// Joins `dir` and `name` with a single `/` separator into `out`, reusing `out`'s allocation.
#[inline]
pub fn join_path_into(out: &mut String, dir: &str, name: &str) {
    out.clear();
    if dir == "/" {
        let need = 1 + name.len();
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        out.push('/');
        out.push_str(name);
    } else if dir.ends_with('/') {
        let need = dir.len() + name.len();
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        out.push_str(dir);
        out.push_str(name);
    } else {
        let need = dir.len() + 1 + name.len();
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        out.push_str(dir);
        out.push('/');
        out.push_str(name);
    }
}

/// Selects and sorts the top `limit` BM25 `(doc_id, score)` entries in place in `O(N + K log K)`
/// time with zero auxiliary heap allocations, preserving exact descending-score and ascending-ID
/// tie-breaking (`b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))`).
#[inline]
pub fn select_top_k_ranked_in_place(ranked: &mut Vec<(u32, f64)>, limit: usize) {
    if limit == 0 {
        ranked.clear();
        return;
    }
    let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if ranked.len() > limit {
        ranked.select_nth_unstable_by(limit, cmp);
        ranked.truncate(limit);
    }
    ranked.sort_unstable_by(cmp);
}

/// Fixed-capacity stack-inline map for small bounded registries (such as VR capture transfers
/// with `MAX_INFLIGHT_TRANSFERS = 4`) with zero heap node allocations.
pub struct InlineKeyMap<K, V, const N: usize> {
    slots: [Option<(K, V)>; N],
    len: usize,
}

impl<K, V, const N: usize> Default for InlineKeyMap<K, V, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, const N: usize> InlineKeyMap<K, V, N> {
    /// Creates an empty inline map with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; N],
            len: 0,
        }
    }

    /// Number of occupied entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no entries are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes all entries without freeing any external memory.
    #[inline]
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.len = 0;
    }

    /// Inserts or replaces the value for `key`. Returns `Err((key, value))` if full and `key`
    /// is not already present.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Result<Option<V>, (K, V)>
    where
        K: PartialEq,
    {
        let mut free_idx = None;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Some((k, v)) if *k == key => {
                    return Ok(Some(core::mem::replace(v, value)));
                }
                None if free_idx.is_none() => free_idx = Some(i),
                _ => {}
            }
        }
        let Some(idx) = free_idx else {
            return Err((key, value));
        };
        self.slots[idx] = Some((key, value));
        self.len += 1;
        Ok(None)
    }

    /// Returns a shared reference to the value for `key`.
    #[inline]
    pub fn get(&self, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        for slot in &self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    /// Returns a mutable reference to the value for `key`.
    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V>
    where
        K: PartialEq,
    {
        for slot in &mut self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    /// Removes and returns the value associated with `key`, if present.
    #[inline]
    pub fn remove(&mut self, key: &K) -> Option<V>
    where
        K: PartialEq,
    {
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|(k, _)| k == key) {
                self.len -= 1;
                return slot.take().map(|(_, v)| v);
            }
        }
        None
    }
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes newline-delimited 64-hex-char Ed25519 public keys into `out`, skipping blank lines,
/// `#` comments, malformed lines, and duplicates with zero steady-state allocations once `out`
/// has capacity.
#[inline]
pub fn parse_paired_keys_hex_into(text: &str, out: &mut Vec<[u8; 32]>) {
    out.clear();
    for line in text.lines() {
        let trimmed = line.trim();
        let bytes = trimmed.as_bytes();
        if bytes.len() != 64 || bytes[0] == b'#' {
            continue;
        }
        let mut key = [0u8; 32];
        let mut ok = true;
        for (dst, &pair) in key.iter_mut().zip(bytes.as_chunks::<2>().0) {
            let (Some(hi), Some(lo)) = (decode_hex_nibble(pair[0]), decode_hex_nibble(pair[1]))
            else {
                ok = false;
                break;
            };
            *dst = (hi << 4) | lo;
        }
        if ok && !out.contains(&key) {
            out.push(key);
        }
    }
}

/// Trims leading and trailing Unicode whitespace from `s` in place without allocating a new
/// `String` (zero work when already trimmed).
#[inline]
pub fn trim_string_in_place(s: &mut String) {
    let trimmed = s.trim();
    if trimmed.len() == s.len() {
        return;
    }
    let start = trimmed.as_ptr() as usize - s.as_ptr() as usize;
    let len = trimmed.len();
    if start == 0 {
        s.truncate(len);
    } else {
        s.truncate(start + len);
        s.drain(..start);
    }
}

/// Returns the bounded slice of a clipboard `CLP1` wire buffer for `(offset, max_len)`, failing
/// closed (`None`) when `offset > wire.len()`.
#[inline]
pub fn clipboard_chunk_slice(wire: &[u8], offset: usize, max_len: usize) -> Option<&[u8]> {
    if offset > wire.len() {
        return None;
    }
    let end = offset.saturating_add(max_len).min(wire.len());
    Some(&wire[offset..end])
}
