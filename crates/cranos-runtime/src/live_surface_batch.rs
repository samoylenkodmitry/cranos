//! Zero-allocation helpers for bare-metal guest window presentation, shared-GPU bridge telemetry,
//! scatter-gather DRM scanout pixel mapping, flat Vulkan handle maps, and RFC 8259 JSON streaming.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::ops::Range;

/// Default upper retention cap (number of scatter-gather ranges) for pooled DRM scanout indices.
pub const MAX_RETAINED_SG_RANGES: usize = 4096;

/// Maximum inline entries stored on the stack by [`InlineBatch`] before spilling to heap.
pub const DEFAULT_INLINE_BATCH_CAP: usize = 16;

/// O(log R) byte-offset resolver over a scatter-gather physical range list, reusing its own
/// buffers across frames so 60 Hz DRM scanout and cursor blits perform zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct ScatterGatherIndex {
    ranges: Vec<Range<u64>>,
    prefix_ends: Vec<u64>,
    total_bytes: u64,
}

impl ScatterGatherIndex {
    /// Creates an empty scatter-gather index.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ranges: Vec::new(),
            prefix_ends: Vec::new(),
            total_bytes: 0,
        }
    }

    /// Rebuilds the index from `src_ranges`, reusing existing allocations when capacity suffices.
    ///
    /// Returns `false` and clears the index if any range is inverted (`end < start`) or if the
    /// cumulative byte span overflows `u64`.
    pub fn rebuild_from(&mut self, src_ranges: &[Range<u64>]) -> bool {
        self.ranges.clear();
        self.prefix_ends.clear();
        self.total_bytes = 0;

        let mut acc = 0u64;
        for r in src_ranges {
            let Some(len) = r.end.checked_sub(r.start) else {
                self.ranges.clear();
                self.prefix_ends.clear();
                self.total_bytes = 0;
                return false;
            };
            let Some(next) = acc.checked_add(len) else {
                self.ranges.clear();
                self.prefix_ends.clear();
                self.total_bytes = 0;
                return false;
            };
            acc = next;
        }

        if self.ranges.capacity() < src_ranges.len() {
            self.ranges.reserve(src_ranges.len());
        }
        if self.prefix_ends.capacity() < src_ranges.len() {
            self.prefix_ends.reserve(src_ranges.len());
        }
        acc = 0;
        for r in src_ranges {
            let len = r.end - r.start;
            acc += len;
            self.ranges.push(r.clone());
            self.prefix_ends.push(acc);
        }
        self.total_bytes = acc;
        true
    }

    /// Returns the stored scatter-gather physical ranges.
    #[inline]
    pub fn ranges(&self) -> &[Range<u64>] {
        &self.ranges
    }

    /// Returns the total byte span covered by all stored ranges.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Returns `true` when no ranges are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Resolves a contiguous span `[byte_offset .. byte_offset + width_bytes)` to its host
    /// physical start address in O(log R) time.
    ///
    /// Returns `None` if `width_bytes == 0`, out of bounds, overflowing, or straddling a
    /// non-contiguous scatter-gather range boundary.
    #[inline]
    pub fn resolve_span(&self, byte_offset: usize, width_bytes: usize) -> Option<u64> {
        if width_bytes == 0 {
            return None;
        }
        let off = byte_offset as u64;
        let width = width_bytes as u64;
        let end_off = off.checked_add(width)?;
        if end_off > self.total_bytes {
            return None;
        }
        let idx = self.prefix_ends.partition_point(|&end| end <= off);
        let seg_end = *self.prefix_ends.get(idx)?;
        if end_off > seg_end {
            return None;
        }
        let r = self.ranges.get(idx)?;
        let seg_start = if idx == 0 {
            0
        } else {
            self.prefix_ends[idx - 1]
        };
        let within = off - seg_start;
        r.start.checked_add(within)
    }

    /// Clears lengths and trims retained capacity when exceeding `max_entries`.
    pub fn clear_and_trim(&mut self, max_entries: usize) {
        self.ranges.clear();
        self.prefix_ends.clear();
        self.total_bytes = 0;
        if self.ranges.capacity() > max_entries {
            if max_entries == 0 {
                self.ranges.shrink_to_fit();
            } else {
                self.ranges.shrink_to(max_entries);
            }
        }
        if self.prefix_ends.capacity() > max_entries {
            if max_entries == 0 {
                self.prefix_ends.shrink_to_fit();
            } else {
                self.prefix_ends.shrink_to(max_entries);
            }
        }
    }
}

/// Sorted dense key-value table keyed by `u64` handles (e.g. `VkPipeline`), avoiding per-node
/// `BTreeMap` heap allocations while preserving O(log N) lookups and deterministic ordering.
#[derive(Clone, Debug)]
pub struct FlatHandleMap<V> {
    entries: Vec<(u64, V)>,
}

impl<V> Default for FlatHandleMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> FlatHandleMap<V> {
    /// Creates an empty handle map without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Creates an empty handle map pre-reserved for `cap` entries.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
        }
    }

    /// Looks up `key` in O(log N) time.
    #[inline]
    pub fn get(&self, key: u64) -> Option<&V> {
        let idx = self.entries.binary_search_by_key(&key, |&(k, _)| k).ok()?;
        Some(&self.entries[idx].1)
    }

    /// Looks up `key` mutably in O(log N) time.
    #[inline]
    pub fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let idx = self.entries.binary_search_by_key(&key, |&(k, _)| k).ok()?;
        Some(&mut self.entries[idx].1)
    }

    /// Inserts `(key, value)`, returning the previous value if `key` was already present.
    pub fn insert(&mut self, key: u64, value: V) -> Option<V> {
        match self.entries.binary_search_by_key(&key, |&(k, _)| k) {
            Ok(idx) => Some(core::mem::replace(&mut self.entries[idx].1, value)),
            Err(idx) => {
                self.entries.insert(idx, (key, value));
                None
            }
        }
    }

    /// Removes `key`, returning its stored value if present.
    pub fn remove(&mut self, key: u64) -> Option<V> {
        let idx = self.entries.binary_search_by_key(&key, |&(k, _)| k).ok()?;
        Some(self.entries.remove(idx).1)
    }

    /// Returns the number of stored entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes all entries while preserving allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Stack-first small batch collector avoiding heap allocation for up to `N` items (`#![forbid(unsafe_code)]`).
#[derive(Clone, Debug)]
pub struct SmallCopyBatch<T: Copy, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T: Copy, const N: usize> Default for SmallCopyBatch<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy, const N: usize> SmallCopyBatch<T, N> {
    /// Creates an empty inline-backed batch with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [None; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends `item` inline while `len < N`, spilling to a `Vec` only beyond `N`.
    #[inline]
    pub fn push(&mut self, item: T) {
        if !self.spill.is_empty() {
            self.spill.push(item);
        } else if self.inline_len < N {
            self.inline[self.inline_len] = Some(item);
            self.inline_len += 1;
        } else {
            self.spill.reserve(N.saturating_add(4));
            for slot in self.inline.iter().take(self.inline_len) {
                if let Some(v) = *slot {
                    self.spill.push(v);
                }
            }
            self.inline_len = 0;
            self.spill.push(item);
        }
    }

    /// Returns the number of queued items.
    #[inline]
    pub fn len(&self) -> usize {
        if !self.spill.is_empty() {
            self.spill.len()
        } else {
            self.inline_len
        }
    }

    /// Returns `true` when no items are queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Invokes `f` for each queued item in insertion order without allocating.
    #[inline]
    pub fn for_each(&self, mut f: impl FnMut(T)) {
        if !self.spill.is_empty() {
            for &item in &self.spill {
                f(item);
            }
        } else {
            for slot in self.inline.iter().take(self.inline_len) {
                if let Some(item) = *slot {
                    f(item);
                }
            }
        }
    }

    /// Clears all queued items while retaining any spilled heap capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }
}

/// Clamps `[x, y, w, h]` to `[0..max_w) x [0..max_h)` and merges it into `acc` without overflow.
#[inline]
pub fn merge_damage_rect(
    acc: Option<[u32; 4]>,
    next: [u32; 4],
    max_w: u32,
    max_h: u32,
) -> Option<[u32; 4]> {
    let [nx, ny, nw, nh] = next;
    if nw == 0 || nh == 0 || nx >= max_w || ny >= max_h {
        return acc;
    }
    let nx1 = nx.saturating_add(nw).min(max_w);
    let ny1 = ny.saturating_add(nh).min(max_h);
    let clipped = [nx, ny, nx1 - nx, ny1 - ny];
    let Some([ax, ay, aw, ah]) = acc else {
        return Some(clipped);
    };
    if aw == 0 || ah == 0 {
        return Some(clipped);
    }
    let ax1 = ax.saturating_add(aw).min(max_w);
    let ay1 = ay.saturating_add(ah).min(max_h);
    let x0 = ax.min(clipped[0]);
    let y0 = ay.min(clipped[1]);
    let x1 = ax1.max(nx1);
    let y1 = ay1.max(ny1);
    Some([x0, y0, x1 - x0, y1 - y0])
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Streams `Some(n)` as decimal digits or `None` as `null` directly into `out`.
#[inline]
pub fn write_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => crate::notices::push_u64_dec(out, u64::from(n)),
        None => out.push_str("null"),
    }
}

/// Streams a JSON-escaped string body (without surrounding quotes) matching RFC 8259 / `serde_json`.
pub fn write_json_escaped_rfc8259(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if i > chunk_start {
            out.push_str(&s[chunk_start..i]);
        }
        if let Some(lit) = esc {
            out.push_str(lit);
        } else {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let buf = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0x0f) as usize],
            ];
            if let Ok(seq) = core::str::from_utf8(&buf) {
                out.push_str(seq);
            }
        }
        chunk_start = i + 1;
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
}

/// Streams a JSON-escaped string body matching CranOS's printable `tools::json_escape` convention
/// (escaping `\"`, `\\`, `\n`, `\r`, `\t`, and replacing other `< 0x20` control bytes with `' '`).
pub fn write_json_escaped_printable(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let repl = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1f => " ",
            _ => continue,
        };
        if i > chunk_start {
            out.push_str(&s[chunk_start..i]);
        }
        out.push_str(repl);
        chunk_start = i + 1;
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
}

/// Streams a finite `f32` matching `serde_json`'s number representation (ensuring whole floats
/// emit a `.0` decimal suffix and non-finite values emit `null`).
pub fn write_json_f32(out: &mut String, v: f32) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    let start = out.len();
    let _ = write!(out, "{v}");
    let written = &out.as_bytes()[start..];
    if !written.contains(&b'.') && !written.contains(&b'e') && !written.contains(&b'E') {
        out.push_str(".0");
    }
}

/// Snapshot of one Wire ABI v2 window serialized inside `/vm/window` `"v2_windows"`.
#[derive(Clone, Copy, Debug)]
pub struct V2WindowJsonRow<'a> {
    pub host_id: u64,
    pub local_win_id: u32,
    pub launch_id: u32,
    pub has_frame: bool,
    pub title: &'a str,
    pub app_id: &'a str,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub picture_w: u32,
    pub picture_h: u32,
    pub commit_seq: u64,
    pub scene_seq: u64,
    pub focused: bool,
    pub minimized: bool,
    pub maximized: bool,
    pub fullscreen: bool,
}

/// Streams one `/vm/window` `v2_windows` JSON object with exact alphabetical keys matching
/// `serde_json::json!`, avoiding `serde_json::Map` and per-field heap allocations.
pub fn write_v2_window_json(out: &mut String, row: &V2WindowJsonRow<'_>) {
    use crate::notices::push_u64_dec;
    out.push_str(r#"{"app_id":""#);
    write_json_escaped_rfc8259(out, row.app_id);
    out.push_str(r#"","commit_seq":"#);
    push_u64_dec(out, row.commit_seq);
    out.push_str(r#","focused":"#);
    push_bool(out, row.focused);
    out.push_str(r#","fullscreen":"#);
    push_bool(out, row.fullscreen);
    out.push_str(r#","h":"#);
    write_json_f32(out, row.h);
    out.push_str(r#","has_frame":"#);
    push_bool(out, row.has_frame);
    out.push_str(r#","host_id":"#);
    push_u64_dec(out, row.host_id);
    out.push_str(r#","launch_id":"#);
    push_u64_dec(out, u64::from(row.launch_id));
    out.push_str(r#","local_win_id":"#);
    push_u64_dec(out, u64::from(row.local_win_id));
    out.push_str(r#","maximized":"#);
    push_bool(out, row.maximized);
    out.push_str(r#","minimized":"#);
    push_bool(out, row.minimized);
    out.push_str(r#","picture_h":"#);
    push_u64_dec(out, u64::from(row.picture_h));
    out.push_str(r#","picture_w":"#);
    push_u64_dec(out, u64::from(row.picture_w));
    out.push_str(r#","scene_seq":"#);
    push_u64_dec(out, row.scene_seq);
    out.push_str(r#","title":""#);
    write_json_escaped_rfc8259(out, row.title);
    out.push_str(r#"","w":"#);
    write_json_f32(out, row.w);
    out.push_str(r#","x":"#);
    write_json_f32(out, row.x);
    out.push_str(r#","y":"#);
    write_json_f32(out, row.y);
    out.push('}');
}

/// Snapshot of one guest session serialized inside `/vm/window` `"sessions"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveSessionJsonRow {
    pub surface_id: u64,
    pub instance: u64,
    pub saved: bool,
    pub frames: u64,
    pub consumed: u64,
    pub focused: bool,
}

/// Streams one `/vm/window` `"sessions"` entry directly into `out`.
pub fn write_live_session_json(out: &mut String, row: &LiveSessionJsonRow) {
    use crate::notices::push_u64_dec;
    out.push_str(r#"{"surface_id":"#);
    push_u64_dec(out, row.surface_id);
    out.push_str(r#","instance":"#);
    push_u64_dec(out, row.instance);
    out.push_str(r#","saved":"#);
    push_bool(out, row.saved);
    out.push_str(r#","frames":"#);
    push_u64_dec(out, row.frames);
    out.push_str(r#","consumed":"#);
    push_u64_dec(out, row.consumed);
    out.push_str(r#","focused":"#);
    push_bool(out, row.focused);
    out.push('}');
}

/// Snapshot of guest renderer counters serialized inside `/vm/window` `"render"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRenderJson {
    pub backend: &'static str,
    pub clears: u64,
    pub readbacks: u64,
    pub fences: u64,
    pub errors: u64,
}

/// Streams `"render"` (`null` or object) directly into `out`.
pub fn write_live_render_json(out: &mut String, render: Option<LiveRenderJson>) {
    use crate::notices::push_u64_dec;
    match render {
        None => out.push_str("null"),
        Some(r) => {
            out.push_str(r#"{"backend":""#);
            out.push_str(r.backend);
            out.push_str(r#"","clears":"#);
            push_u64_dec(out, r.clears);
            out.push_str(r#","readbacks":"#);
            push_u64_dec(out, r.readbacks);
            out.push_str(r#","fences":"#);
            push_u64_dec(out, r.fences);
            out.push_str(r#","errors":"#);
            push_u64_dec(out, r.errors);
            out.push('}');
        }
    }
}

/// Snapshot of guest frame latency stages serialized inside `/vm/window` `"frame_timing"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveTimingJson<'a> {
    pub event: u64,
    pub frame: u64,
    pub delivered_us: u64,
    pub guest_us: &'a [u32],
    pub marked_us: u64,
    pub published_us: u64,
    pub presented_us: u64,
}

/// Streams `"frame_timing"` (`null` or object) directly into `out`.
pub fn write_live_timing_json(out: &mut String, timing: Option<LiveTimingJson<'_>>) {
    use crate::notices::push_u64_dec;
    match timing {
        None => out.push_str("null"),
        Some(t) => {
            out.push_str(r#"{"event":"#);
            push_u64_dec(out, t.event);
            out.push_str(r#","frame":"#);
            push_u64_dec(out, t.frame);
            out.push_str(r#","delivered_us":"#);
            push_u64_dec(out, t.delivered_us);
            out.push_str(r#","guest_us":["#);
            for (i, &us) in t.guest_us.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_u64_dec(out, u64::from(us));
            }
            out.push_str(r#"],"marked_us":"#);
            push_u64_dec(out, t.marked_us);
            out.push_str(r#","published_us":"#);
            push_u64_dec(out, t.published_us);
            out.push_str(r#","presented_us":"#);
            push_u64_dec(out, t.presented_us);
            out.push('}');
        }
    }
}

/// Snapshot of NVML GPU telemetry serialized inside `/gpu/service/status` `"gpu_telemetry"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTelemetryJsonRow {
    pub age_ms: u64,
    pub pstate: Option<u32>,
    pub power_mw: Option<u32>,
    pub temp_c: Option<u32>,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub vram_mib: Option<(u64, u64, u64)>,
}

/// Streams `"gpu_telemetry"` (`null` or object) directly into `out` with zero temporary strings.
pub fn write_gpu_telemetry_json(out: &mut String, row: Option<&GpuTelemetryJsonRow>) {
    use crate::notices::push_u64_dec;
    let Some(t) = row else {
        out.push_str("null");
        return;
    };
    out.push_str(r#"{"age_ms":"#);
    push_u64_dec(out, t.age_ms);
    out.push_str(r#","pstate":"#);
    write_opt_u32(out, t.pstate);
    out.push_str(r#","power_mw":"#);
    write_opt_u32(out, t.power_mw);
    out.push_str(r#","gpu_w":"#);
    match t.power_mw {
        Some(mw) => {
            push_u64_dec(out, u64::from(mw / 1000));
            out.push('.');
            let hundredths = ((mw % 1000) / 10) as u8;
            let buf = [b'0' + (hundredths / 10), b'0' + (hundredths % 10)];
            if let Ok(s) = core::str::from_utf8(&buf) {
                out.push_str(s);
            }
        }
        None => out.push_str("null"),
    }
    out.push_str(r#","temp_c":"#);
    write_opt_u32(out, t.temp_c);
    out.push_str(r#","gpu_util_pct":"#);
    write_opt_u32(out, t.gpu_util_pct);
    out.push_str(r#","mem_util_pct":"#);
    write_opt_u32(out, t.mem_util_pct);
    match t.vram_mib {
        Some((used, free, total)) => {
            out.push_str(r#","vram_used_mib":"#);
            push_u64_dec(out, used);
            out.push_str(r#","vram_free_mib":"#);
            push_u64_dec(out, free);
            out.push_str(r#","vram_total_mib":"#);
            push_u64_dec(out, total);
            out.push('}');
        }
        None => {
            out.push_str(r#","vram_used_mib":null,"vram_free_mib":null,"vram_total_mib":null}"#);
        }
    }
}

/// BAR1 console and drain tail fields appended to `/gpu/service/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1ConsoleJsonFields<'a> {
    pub dedicated_ap: bool,
    pub direct_gpu: bool,
    pub last_renderer_drain: &'a str,
    pub writes_allowed: bool,
    pub shift_bytes: u64,
    pub top_shadow: Option<u32>,
    pub top_pixel: Option<u32>,
    pub mid_shadow: Option<u32>,
    pub mid_pixel: Option<u32>,
}

/// Streams the trailing BAR1 diagnostic fields directly into `out`.
pub fn write_bar1_fields_json(out: &mut String, f: &Bar1ConsoleJsonFields<'_>) {
    out.push_str(r#","dedicated_ap":"#);
    push_bool(out, f.dedicated_ap);
    out.push_str(r#","direct_gpu":"#);
    push_bool(out, f.direct_gpu);
    out.push_str(r#","last_renderer_drain":""#);
    out.push_str(f.last_renderer_drain);
    out.push_str(r#"","bar1_writes_allowed":"#);
    push_bool(out, f.writes_allowed);
    out.push_str(r#","bar1_shift_bytes":"#);
    crate::notices::push_u64_dec(out, f.shift_bytes);
    out.push_str(r#","bar1_top_shadow":"#);
    write_opt_u32(out, f.top_shadow);
    out.push_str(r#","bar1_top_pixel":"#);
    write_opt_u32(out, f.top_pixel);
    out.push_str(r#","bar1_mid_shadow":"#);
    write_opt_u32(out, f.mid_shadow);
    out.push_str(r#","bar1_mid_pixel":"#);
    write_opt_u32(out, f.mid_pixel);
}

/// Snapshot of one Venus display client serialized inside `/gpu/service/status` `"display_clients"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayClientJsonRow {
    pub instance: u64,
    pub surface_id: u64,
    pub generation: u64,
    pub copies: u64,
}

/// Streams one `"display_clients"` entry directly into `out`.
pub fn write_display_client_json(out: &mut String, row: &DisplayClientJsonRow) {
    use crate::notices::push_u64_dec;
    out.push_str(r#"{"instance":"#);
    push_u64_dec(out, row.instance);
    out.push_str(r#","surface_id":"#);
    push_u64_dec(out, row.surface_id);
    out.push_str(r#","generation":"#);
    push_u64_dec(out, row.generation);
    out.push_str(r#","copies":"#);
    push_u64_dec(out, row.copies);
    out.push('}');
}

/// Snapshot of one Venus client's fence counters serialized inside `"fence_clients"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceClientJsonRow {
    pub generation: u64,
    pub fused: u64,
    pub split: u64,
    pub empty: u64,
    pub polls: u64,
    pub notifications: u64,
    pub acks: u64,
    pub ack_ns: u64,
    pub retired: u64,
    pub retire_ns: u64,
    pub max_retire_ns: u64,
    pub dequeued: u64,
    pub dequeue_ns: u64,
    pub max_dequeue_ns: u64,
}

/// Streams one `"fence_clients"` entry directly into `out`.
pub fn write_fence_client_json(out: &mut String, f: &FenceClientJsonRow) {
    use crate::notices::push_u64_dec;
    out.push_str(r#"{"generation":"#);
    push_u64_dec(out, f.generation);
    out.push_str(r#","fused":"#);
    push_u64_dec(out, f.fused);
    out.push_str(r#","split":"#);
    push_u64_dec(out, f.split);
    out.push_str(r#","empty":"#);
    push_u64_dec(out, f.empty);
    out.push_str(r#","polls":"#);
    push_u64_dec(out, f.polls);
    out.push_str(r#","notifications":"#);
    push_u64_dec(out, f.notifications);
    out.push_str(r#","acks":"#);
    push_u64_dec(out, f.acks);
    out.push_str(r#","ack_ns":"#);
    push_u64_dec(out, f.ack_ns);
    out.push_str(r#","retired":"#);
    push_u64_dec(out, f.retired);
    out.push_str(r#","retire_ns":"#);
    push_u64_dec(out, f.retire_ns);
    out.push_str(r#","max_retire_ns":"#);
    push_u64_dec(out, f.max_retire_ns);
    out.push_str(r#","dequeued":"#);
    push_u64_dec(out, f.dequeued);
    out.push_str(r#","dequeue_ns":"#);
    push_u64_dec(out, f.dequeue_ns);
    out.push_str(r#","max_dequeue_ns":"#);
    push_u64_dec(out, f.max_dequeue_ns);
    out.push('}');
}

/// Snapshot of one parked renderer worker serialized inside `/gpu/service/status` `"kept"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedCardJsonRow<'a> {
    pub program: &'a str,
    pub seconds: u64,
    pub blob_bytes: u64,
    /// CranOS prepared the program, and nobody used it yet.
    pub prepared: bool,
}

/// Streams one `"kept"` entry directly into `out`.
pub fn write_parked_card_json(out: &mut String, row: &ParkedCardJsonRow<'_>) {
    use crate::notices::push_u64_dec;
    out.push_str(r#"{"program":""#);
    write_json_escaped_printable(out, row.program);
    out.push_str(r#"","seconds":"#);
    push_u64_dec(out, row.seconds);
    out.push_str(r#","blob_bytes":"#);
    push_u64_dec(out, row.blob_bytes);
    out.push_str(if row.prepared { r#","prepared":true}"# } else { r#","prepared":false}"# });
}

/// Decodes an even-length ASCII hex string into `out` (cleared first), failing closed on invalid
/// length, exceeding `max_hex_len`, or non-hex bytes.
pub fn decode_hex_into(
    hex: &str,
    max_hex_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    let trimmed = hex.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) || trimmed.len() > max_hex_len {
        return Err("invalid Venus hex command stream length");
    }
    out.clear();
    let byte_len = trimmed.len() / 2;
    if out.capacity() < byte_len {
        out.reserve(byte_len - out.capacity());
    }
    let nibble = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    for pair in trimmed.as_bytes().as_chunks::<2>().0 {
        let hi = nibble(pair[0]).ok_or("invalid hex nibble")?;
        let lo = nibble(pair[1]).ok_or("invalid hex nibble")?;
        out.push((hi << 4) | lo);
    }
    Ok(())
}

/// Encodes `bytes` as lowercase ASCII hex directly into `out` via a 16-byte lookup table.
pub fn write_hex_lower(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let need = bytes.len().saturating_mul(2);
    if out.capacity().saturating_sub(out.len()) < need {
        out.reserve(need);
    }
    let mut chunk_buf = [0u8; 64];
    for group in bytes.chunks(32) {
        let mut pos = 0usize;
        for &b in group {
            chunk_buf[pos] = HEX[(b >> 4) as usize];
            chunk_buf[pos + 1] = HEX[(b & 0x0f) as usize];
            pos += 2;
        }
        if let Ok(s) = core::str::from_utf8(&chunk_buf[..pos]) {
            out.push_str(s);
        }
    }
}
