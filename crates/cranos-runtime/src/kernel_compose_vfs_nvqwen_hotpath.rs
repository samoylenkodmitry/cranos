#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers shared by bare-metal `compose_rt`, `shell_ui`,
//! `files_ui`, `app_installer`, `vfs_ro`, and `nvgpu_qwen4`.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Deref;

use crate::block_volume::Id as BlockVolumeId;
use crate::compose_shell_files_hotpath::ComposeEasingKind;
use crate::nvgpu_host_hotpath::{QmdProfKernel, write_qmd_prof_json_into};
use crate::openai_sse::push_u64_dec;

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01B3;
const MAX_JSON_DEPTH: usize = 64;

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Appends signed decimal `value` directly into `out` with zero heap allocations.
#[inline]
pub fn push_i64_dec(out: &mut String, value: i64) {
    if value < 0 {
        out.push('-');
        push_u64_dec(out, value.unsigned_abs());
    } else {
        push_u64_dec(out, value as u64);
    }
}

/// Appends decimal `u32` directly into `out`.
#[inline]
pub fn push_u32_dec(out: &mut String, value: u32) {
    push_u64_dec(out, u64::from(value));
}

// ============================================================================
// Domain 1: compose_rt.rs (60 Hz Cranpose live script runtime)
// ============================================================================

/// Flat open-addressed O(1) index accelerating `Vec<(String, T)>` slot lookups
/// in `compose_rt` without disturbing deterministic insertion order or allocating on hits.
#[derive(Clone, Debug, Default)]
pub struct ComposeSlotIndex {
    slots: Vec<u32>,
    count: usize,
}

impl ComposeSlotIndex {
    /// Creates an empty index with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            count: 0,
        }
    }

    /// Clears all entries while retaining table capacity across app hydrations.
    #[inline]
    pub fn clear(&mut self) {
        self.slots.fill(u32::MAX);
        self.count = 0;
    }

    /// Returns the number of indexed keys.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no keys are indexed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Looks up `key` in O(1) expected time with zero allocations.
    #[inline]
    pub fn lookup<'a>(&self, key: &str, mut key_at: impl FnMut(usize) -> &'a str) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 || self.count == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (fnv1a_bytes(key.as_bytes()) as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return None;
            }
            let idx = slot as usize;
            if key_at(idx) == key {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Inserts or updates the entry at `idx` using `key_at(idx)` as its key.
    #[inline]
    pub fn insert_index<'a>(&mut self, idx: usize, mut key_at: impl FnMut(usize) -> &'a str) {
        let Ok(slot_u32) = u32::try_from(idx) else {
            return;
        };
        if slot_u32 == u32::MAX {
            return;
        }
        if self.slots.is_empty() || (self.count + 1) * 2 > self.slots.len() {
            let next_cap = (self.slots.len() * 2).max(16);
            self.rehash(next_cap, &mut key_at);
        }
        let key = key_at(idx);
        let mask = self.slots.len() - 1;
        let mut pos = (fnv1a_bytes(key.as_bytes()) as usize) & mask;
        loop {
            let cur = self.slots[pos];
            if cur == u32::MAX {
                self.slots[pos] = slot_u32;
                self.count += 1;
                return;
            }
            if cur == slot_u32 || key_at(cur as usize) == key {
                self.slots[pos] = slot_u32;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash<'a>(&mut self, new_cap: usize, key_at: &mut impl FnMut(usize) -> &'a str) {
        let mut next = alloc::vec![u32::MAX; new_cap];
        let mask = new_cap - 1;
        for &slot in &self.slots {
            if slot == u32::MAX {
                continue;
            }
            let key = key_at(slot as usize);
            let mut pos = (fnv1a_bytes(key.as_bytes()) as usize) & mask;
            while next[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            next[pos] = slot;
        }
        self.slots = next;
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

#[inline]
fn decode_hex_byte(bytes: &[u8], i: usize) -> Option<u8> {
    let hi = decode_hex_nibble(*bytes.get(i)?)?;
    let lo = decode_hex_nibble(*bytes.get(i + 1)?)?;
    Some((hi << 4) | lo)
}

/// Parses `#RRGGBB` or `#RRGGBBAA` hex color strings with zero allocations.
#[inline]
pub fn parse_compose_hex_color(raw: &str) -> Result<[u8; 4], &'static str> {
    let h = raw.trim().trim_start_matches('#');
    let bytes = h.as_bytes();
    match bytes.len() {
        6 => Ok([
            decode_hex_byte(bytes, 0).ok_or("invalid hex color")?,
            decode_hex_byte(bytes, 2).ok_or("invalid hex color")?,
            decode_hex_byte(bytes, 4).ok_or("invalid hex color")?,
            255,
        ]),
        8 => Ok([
            decode_hex_byte(bytes, 0).ok_or("invalid hex color")?,
            decode_hex_byte(bytes, 2).ok_or("invalid hex color")?,
            decode_hex_byte(bytes, 4).ok_or("invalid hex color")?,
            decode_hex_byte(bytes, 6).ok_or("invalid hex color")?,
        ]),
        _ => Err("hex color expects #RRGGBB or #RRGGBBAA"),
    }
}

/// Converts `(h, s, v, a)` to clamped RGBA floats `[r, g, b, a]`.
#[inline]
pub fn compose_hsv_to_rgba(h: f32, s: f32, v: f32, a: f32) -> [f32; 4] {
    let hue = ((h % 360.0) + 360.0) % 360.0;
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - (((hue / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = if hue < 60.0 {
        (c, x, 0.0)
    } else if hue < 120.0 {
        (x, c, 0.0)
    } else if hue < 180.0 {
        (0.0, c, x)
    } else if hue < 240.0 {
        (0.0, x, c)
    } else if hue < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    [r + m, g + m, b + m, a.clamp(0.0, 1.0)]
}

/// Evaluates cubic-bezier `y(x)` via 5-step Newton-Raphson iteration.
#[inline]
pub fn compose_cubic_bezier_y(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    let mut s = x;
    for _ in 0..5 {
        let inv = 1.0 - s;
        let bx = 3.0 * inv * inv * s * x1 + 3.0 * inv * s * s * x2 + s * s * s;
        let dbx = 3.0 * inv * inv * x1 + 6.0 * inv * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2);
        if dbx.abs() < 1e-5 {
            break;
        }
        s = (s - (bx - x) / dbx).clamp(0.0, 1.0);
    }
    let inv = 1.0 - s;
    3.0 * inv * inv * s * y1 + 3.0 * inv * s * s * y2 + s * s * s
}

/// Evaluates a Compose easing curve at normalized time `t`.
#[inline]
pub fn compose_eval_easing(kind: ComposeEasingKind, t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    match kind {
        ComposeEasingKind::Linear => u,
        ComposeEasingKind::Ease => compose_cubic_bezier_y(0.25, 0.1, 0.25, 1.0, u),
        ComposeEasingKind::EaseIn => compose_cubic_bezier_y(0.42, 0.0, 1.0, 1.0, u),
        ComposeEasingKind::EaseOut => compose_cubic_bezier_y(0.0, 0.0, 0.58, 1.0, u),
        ComposeEasingKind::EaseInOut => compose_cubic_bezier_y(0.42, 0.0, 0.58, 1.0, u),
        ComposeEasingKind::FastOutSlowIn => compose_cubic_bezier_y(0.4, 0.0, 0.2, 1.0, u),
    }
}

/// Returns `true` when black ink gives better contrast than white ink on `(r, g, b)`.
#[inline]
pub fn compose_ink_is_dark(r: f32, g: f32, b: f32) -> bool {
    0.299 * r + 0.587 * g + 0.114 * b > 0.62
}

/// Advances `node_seq` and computes the deterministic FNV-1a Compose node key.
#[inline]
pub fn compose_next_node_key(node_seq: &mut u64, key_prefix: &[String]) -> u64 {
    *node_seq = node_seq.wrapping_add(1);
    let mut h = FNV_OFFSET ^ *node_seq;
    for seg in key_prefix {
        for &b in seg.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Writes a scoped key for an integer argument (`prefix0/prefix1/<key>`) directly into `out`.
#[inline]
pub fn write_scoped_i64_key_into(out: &mut String, key_prefix: &[String], key: i64) {
    out.clear();
    for seg in key_prefix {
        out.push_str(seg);
        out.push('/');
    }
    push_i64_dec(out, key);
}

/// Validates and trims a Compose script app name without allocating.
#[inline]
pub fn validate_compose_app_name(raw: &str) -> Result<&str, &'static str> {
    let clean = raw.trim().trim_end_matches(".cp.cs");
    if clean.is_empty() || clean.len() > 40 {
        return Err("app name must be 1..=40 characters");
    }
    if !clean
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err("app name allows only ASCII letters, digits, '_' and '-'");
    }
    Ok(clean)
}

/// Writes the `compose_app list` text response directly into `out`.
#[inline]
pub fn write_compose_app_list_into(out: &mut String, active: &str, saved: &[String]) {
    out.clear();
    out.push_str("active: ");
    out.push_str(active);
    if saved.is_empty() {
        out.push_str("\nsaved: (none; built-in 'showcase' available)");
    } else {
        out.push_str("\nsaved (");
        push_u64_dec(out, saved.len() as u64);
        out.push_str("): ");
        for (i, s) in saved.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(s);
        }
    }
}

/// Writes `"compose app '{name}' not found"` into `out`.
#[inline]
pub fn write_compose_app_not_found_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("compose app '");
    out.push_str(name);
    out.push_str("' not found");
}

/// Writes the unknown `compose_app` tool action error into `out`.
#[inline]
pub fn write_compose_unknown_action_into(out: &mut String, action: &str) {
    out.clear();
    out.push_str("unknown action '");
    out.push_str(action);
    out.push_str(
        "' (expected docs, run, check, list, open, remove, undo, query, spawn, invoke, actions, invoke_action)",
    );
}

/// Writes `"sensor read '{sensor_key}' requires explicit ReadSensor grant"` into `out`.
#[inline]
pub fn write_compose_sensor_grant_err_into(out: &mut String, sensor_key: &str) {
    out.clear();
    out.push_str("sensor read '");
    out.push_str(sensor_key);
    out.push_str("' requires explicit ReadSensor grant");
}

/// Writes `"action {action_id} requires explicit InvokeAction grant"` into `out`.
#[inline]
pub fn write_compose_action_grant_err_into(out: &mut String, action_id: u64) {
    out.clear();
    out.push_str("action ");
    push_u64_dec(out, action_id);
    out.push_str(" requires explicit InvokeAction grant");
}

/// Writes `"'{name}' can only be called during composition"` into `out`.
#[inline]
pub fn write_compose_only_during_composition_into(out: &mut String, name: &str) {
    out.clear();
    out.push('\'');
    out.push_str(name);
    out.push_str("' can only be called during composition");
}

/// Writes `"unknown {ns}.{name}()"` into `out`.
#[inline]
pub fn write_compose_unknown_ns_method_into(out: &mut String, ns: &str, name: &str) {
    out.clear();
    out.push_str("unknown ");
    out.push_str(ns);
    out.push('.');
    out.push_str(name);
    out.push_str("()");
}

/// Writes `"unknown {ns}.{name}"` into `out`.
#[inline]
pub fn write_compose_unknown_ns_field_into(out: &mut String, ns: &str, name: &str) {
    out.clear();
    out.push_str("unknown ");
    out.push_str(ns);
    out.push('.');
    out.push_str(name);
}

/// Writes `"{ns}.{name}: missing arg {idx}"` into `out`.
#[inline]
pub fn write_compose_missing_arg_into(out: &mut String, ns: &str, name: &str, idx: usize) {
    out.clear();
    out.push_str(ns);
    out.push('.');
    out.push_str(name);
    out.push_str(": missing arg ");
    push_u64_dec(out, idx as u64);
}

/// Writes `"canvas.{name}: missing color/brush"` into `out`.
#[inline]
pub fn write_compose_missing_brush_arg_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("canvas.");
    out.push_str(name);
    out.push_str(": missing color/brush");
}

/// Writes `"cannot read '.{name}' on value"` into `out`.
#[inline]
pub fn write_compose_cannot_read_field_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("cannot read '.");
    out.push_str(name);
    out.push_str("' on value");
}

/// Writes `"unknown field '.{name}'"` into `out`.
#[inline]
pub fn write_compose_unknown_field_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("unknown field '.");
    out.push_str(name);
    out.push('\'');
}

/// Writes `"cannot call '.{name}()' on value"` into `out`.
#[inline]
pub fn write_compose_cannot_call_method_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("cannot call '.");
    out.push_str(name);
    out.push_str("()' on value");
}

/// Writes `"unknown method '.{name}()'"` into `out`.
#[inline]
pub fn write_compose_unknown_method_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("unknown method '.");
    out.push_str(name);
    out.push_str("()'");
}

/// Writes `"unknown sensor '{key}'"` into `out`.
#[inline]
pub fn write_compose_unknown_sensor_into(out: &mut String, key: &str) {
    out.clear();
    out.push_str("unknown sensor '");
    out.push_str(key);
    out.push('\'');
}

/// Writes `"control '{control}' not found"` into `out`.
#[inline]
pub fn write_compose_control_not_found_into(out: &mut String, control: &str) {
    out.clear();
    out.push_str("control '");
    out.push_str(control);
    out.push_str("' not found");
}

// ============================================================================
// Domain 2: shell_ui.rs (60 Hz Desktop Shell)
// ============================================================================

/// Returns the rounded 0..=4 battery icon bar level without `u8` addition overflow.
#[inline]
pub const fn shell_battery_level_index(percent: u8) -> u8 {
    (((percent as u16) + 12) / 25) as u8
}

/// Computes the wrapped banner row count for `text_width` inside `banner_w`.
#[inline]
pub fn shell_banner_rows(text_width: f32, banner_w: f32) -> usize {
    let usable = banner_w - 80.0;
    if !text_width.is_finite() || !usable.is_finite() || usable <= 0.0 || text_width <= 0.0 {
        return 1;
    }
    (text_width / usable) as usize + 1
}

/// Computes the `[from, end)` wallpaper row slice for `worker` of `total` workers.
#[inline]
pub const fn shell_wallpaper_band_rows(
    first: usize,
    rows: usize,
    worker: usize,
    total: usize,
) -> (usize, usize) {
    if total == 0 {
        return (first, first);
    }
    let from = first.saturating_add(rows.saturating_mul(worker) / total);
    let end = first.saturating_add(rows.saturating_mul(worker.saturating_add(1)) / total);
    (from, end)
}

/// Writes the RAM-only programs restart warning line directly into `out`.
#[inline]
pub fn write_shell_ram_programs_warning_into(out: &mut String, programs: &[String]) {
    out.clear();
    for (i, name) in programs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
    }
    out.push_str(" will start new, because no disk has a place for the memory.");
}

/// Writes the unsaved editor files restart warning line directly into `out`.
#[inline]
pub fn write_shell_unsaved_files_warning_into(
    out: &mut String,
    editor_name: &str,
    files: &[String],
) -> bool {
    out.clear();
    let Some((first, more)) = files.split_first() else {
        return false;
    };
    out.push_str(editor_name);
    out.push_str(" keeps files only until the restart. You will lose ");
    match more.len() {
        0..=2 => {
            for (i, name) in files.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(name);
            }
        }
        count => {
            out.push_str(first);
            out.push_str(" and ");
            push_u64_dec(out, count as u64);
            out.push_str(" more files");
        }
    }
    out.push('.');
    true
}

/// Writes keyboard shortcut modifier prefixes (`Ctrl+Alt+Shift+Super+`) into `out`.
#[inline]
pub fn write_shortcut_modifiers_into(
    out: &mut String,
    ctrl: bool,
    alt: bool,
    shift: bool,
    meta: bool,
) {
    out.clear();
    if ctrl {
        out.push_str("Ctrl+");
    }
    if alt {
        out.push_str("Alt+");
    }
    if shift {
        out.push_str("Shift+");
    }
    if meta {
        out.push_str("Super+");
    }
}

/// Writes `"{name} #{number}"` into `out`.
#[inline]
pub fn write_numbered_program_name_into(out: &mut String, name: &str, number: u64) {
    out.clear();
    out.push_str(name);
    out.push_str(" #");
    push_u64_dec(out, number);
}

// ============================================================================
// Domain 3: files_ui.rs (60 Hz Files App)
// ============================================================================

/// Writes the exact `Debug` text of [`BlockVolumeId`] (`"Id([b0, b1, ..., b15])"`) into `out`
/// without invoking `core::fmt`.
#[inline]
pub fn write_block_volume_id_debug_into(id: BlockVolumeId, out: &mut String) {
    out.clear();
    let hex = id.to_hex_buf();
    out.push_str("Id([");
    for i in 0..16 {
        if i > 0 {
            out.push_str(", ");
        }
        let hi = decode_hex_nibble(hex[i * 2]).unwrap_or(0);
        let lo = decode_hex_nibble(hex[i * 2 + 1]).unwrap_or(0);
        push_u64_dec(out, u64::from((hi << 4) | lo));
    }
    out.push_str("])");
}

/// Returns the first internal sidebar volume root path (`"/vol0"`, `"/ntfs0"`, `"/data0"`,
/// `"/esp0"`, or `"/ram"`) with zero heap allocations.
#[inline]
pub const fn first_sidebar_volume_root(inside: [usize; 4]) -> &'static str {
    if inside[0] > 0 {
        "/vol0"
    } else if inside[1] > 0 {
        "/ntfs0"
    } else if inside[2] > 0 {
        "/data0"
    } else if inside[3] > 0 {
        "/esp0"
    } else {
        "/ram"
    }
}

/// Zero-allocation cursor enumerating internal sidebar volume roots (`"/vol0"`, `"/ntfs0"`,
/// `"/data0"`, `"/esp0"`, ..., `"/ram"`) into a caller-owned stack buffer.
#[derive(Clone, Copy, Debug)]
pub struct SidebarRootsCursor {
    inside: [usize; 4],
    kind_idx: usize,
    vol_idx: usize,
    emitted_ram: bool,
}

impl SidebarRootsCursor {
    /// Creates a cursor over internal disk counts `[linux, windows, data, boot]`.
    #[inline]
    pub const fn new(inside: [usize; 4]) -> Self {
        Self {
            inside,
            kind_idx: 0,
            vol_idx: 0,
            emitted_ram: false,
        }
    }

    /// Writes the next sidebar volume root into `buf` and returns it as `&str`.
    #[inline]
    pub fn next_into<'b>(&mut self, buf: &'b mut [u8; 24]) -> Option<&'b str> {
        const PREFIXES: [&[u8]; 4] = [b"/vol", b"/ntfs", b"/data", b"/esp"];
        while self.kind_idx < 4 {
            let count = self.inside[self.kind_idx];
            if self.vol_idx < count {
                let prefix = PREFIXES[self.kind_idx];
                let idx = self.vol_idx;
                self.vol_idx += 1;
                let mut len = prefix.len();
                buf[..len].copy_from_slice(prefix);
                len += write_usize_ascii_into(idx, &mut buf[len..]);
                return core::str::from_utf8(&buf[..len]).ok();
            }
            self.kind_idx += 1;
            self.vol_idx = 0;
        }
        if !self.emitted_ram {
            self.emitted_ram = true;
            buf[..4].copy_from_slice(b"/ram");
            return core::str::from_utf8(&buf[..4]).ok();
        }
        None
    }
}

#[inline]
fn write_usize_ascii_into(mut n: usize, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    if n == 0 {
        dst[0] = b'0';
        return 1;
    }
    let mut tmp = [0u8; 20];
    let mut i = 0usize;
    while n > 0 {
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        i += 1;
    }
    let take = i.min(dst.len());
    for j in 0..take {
        dst[j] = tmp[i - 1 - j];
    }
    take
}

/// Writes `"files:place:"` + `root.trim_matches(['/', ':'])` into `out`.
#[inline]
pub fn write_files_place_tag_into(out: &mut String, root: &str) {
    out.clear();
    out.push_str("files:place:");
    out.push_str(root.trim_matches(['/', ':']));
}

/// Returns the final non-empty path component separated by `/` or `:`.
#[inline]
pub fn files_last_name(path: &str) -> &str {
    path.rsplit(['/', ':'])
        .find(|part| !part.is_empty())
        .unwrap_or(path)
}

// ============================================================================
// Domain 4: app_installer.rs (Arch / AUR Package Search & Installer)
// ============================================================================

/// Validates an Arch/AUR package name (`1..=64` ASCII chars starting alphanumeric).
#[inline]
pub fn is_valid_arch_package_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes.iter().all(|&b| {
        b.is_ascii_lowercase()
            || b.is_ascii_digit()
            || matches!(b, b'-' | b'_' | b'.' | b'+' | b'@')
    })
}

/// Copies up to `max_chars` non-control characters of `raw` directly into `out`.
#[inline]
pub fn sanitize_receipt_error_into(raw: &str, max_chars: usize, out: &mut String) {
    out.clear();
    let mut count = 0usize;
    for ch in raw.chars() {
        if count >= max_chars {
            break;
        }
        if !ch.is_control() {
            out.push(ch);
            count += 1;
        }
    }
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn eat(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn read_str_into(&mut self, scratch: &mut String) -> Option<Cow<'a, str>> {
        if !self.eat(b'"') {
            return None;
        }
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let s = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                self.pos += 1;
                return Some(Cow::Borrowed(s));
            }
            if b == b'\\' {
                scratch.clear();
                let prefix = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                scratch.push_str(prefix);
                return self
                    .finish_escaped_str(scratch)
                    .map(|()| Cow::Owned(String::new()));
            }
            if b < 0x20 {
                return None;
            }
            self.pos += 1;
        }
        None
    }

    fn read_str_as_ref<'s>(&mut self, scratch: &'s mut String) -> Option<&'s str>
    where
        'a: 's,
    {
        if !self.eat(b'"') {
            return None;
        }
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let s = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                self.pos += 1;
                return Some(s);
            }
            if b == b'\\' {
                scratch.clear();
                let prefix = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                scratch.push_str(prefix);
                self.finish_escaped_str(scratch)?;
                return Some(scratch.as_str());
            }
            if b < 0x20 {
                return None;
            }
            self.pos += 1;
        }
        None
    }

    fn finish_escaped_str(&mut self, out: &mut String) -> Option<()> {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Some(());
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.read_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return None;
                            }
                            self.pos += 2;
                            let low = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let combined = 0x10000
                                + ((u32::from(code - 0xD800) << 10) | u32::from(low - 0xDC00));
                            out.push(char::from_u32(combined)?);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None;
                        } else {
                            out.push(char::from_u32(u32::from(code))?);
                        }
                    }
                    _ => return None,
                }
            } else if b < 0x20 {
                return None;
            } else {
                let seg_start = self.pos;
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let seg = core::str::from_utf8(&self.bytes[seg_start..self.pos]).ok()?;
                out.push_str(seg);
            }
        }
        None
    }

    fn read_hex4(&mut self) -> Option<u16> {
        let mut v = 0u16;
        for _ in 0..4 {
            let b = *self.bytes.get(self.pos)?;
            self.pos += 1;
            v = (v << 4) | u16::from(decode_hex_nibble(b)?);
        }
        Some(v)
    }

    fn skip_string(&mut self) -> Option<()> {
        if !self.eat(b'"') {
            return None;
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Some(());
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let code = self.read_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return None;
                            }
                            self.pos += 2;
                            let low = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None;
                        }
                    }
                    _ => return None,
                }
            } else if b < 0x20 {
                return None;
            } else {
                let seg_start = self.pos;
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                core::str::from_utf8(&self.bytes[seg_start..self.pos]).ok()?;
            }
        }
        None
    }

    fn parse_number_as_opt_u64(&mut self) -> Option<Option<u64>> {
        let start = self.pos;
        let neg = self.eat(b'-');
        let first = *self.bytes.get(self.pos)?;
        if first == b'0' {
            self.pos += 1;
        } else if first.is_ascii_digit() {
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        } else {
            return None;
        }
        let int_end = self.pos;
        let mut has_frac_or_exp = false;
        if self.eat(b'.') {
            has_frac_or_exp = true;
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_frac_or_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        if neg || has_frac_or_exp {
            return Some(None);
        }
        let mut acc = 0u64;
        for &b in &self.bytes[start..int_end] {
            acc = match acc
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(b - b'0')))
            {
                Some(v) => v,
                None => return Some(None),
            };
        }
        Some(Some(acc))
    }

    fn skip_value(&mut self, depth: usize) -> Option<()> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'"' => self.skip_string(),
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.eat(b'}') {
                    return Some(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    if !self.eat(b':') {
                        return None;
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.eat(b',') {
                        continue;
                    }
                    return self.eat(b'}').then_some(());
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.eat(b']') {
                    return Some(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.eat(b',') {
                        continue;
                    }
                    return self.eat(b']').then_some(());
                }
            }
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Some(())
                } else {
                    None
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Some(())
                } else {
                    None
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Some(())
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number_as_opt_u64().map(|_| ()),
            _ => None,
        }
    }

    fn seek_results_array(&mut self, key_scratch: &mut String) -> Option<()> {
        self.skip_ws();
        if !self.eat(b'{') {
            return None;
        }
        self.skip_ws();
        if self.eat(b'}') {
            return None;
        }
        loop {
            self.skip_ws();
            let is_results = self.read_str_as_ref(key_scratch)? == "results";
            self.skip_ws();
            if !self.eat(b':') {
                return None;
            }
            self.skip_ws();
            if is_results {
                return self.eat(b'[').then_some(());
            }
            self.skip_value(1)?;
            self.skip_ws();
            if !self.eat(b',') {
                return None;
            }
        }
    }
}

#[inline]
fn assign_json_str<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
    out_range: &mut Option<(bool, usize, usize)>,
) -> Option<()> {
    let start_pos = cur.pos;
    let cow = cur.read_str_into(scratch)?;
    match cow {
        Cow::Borrowed(s) => {
            let offset = start_pos + 1;
            *out_range = Some((false, offset, offset + s.len()));
        }
        Cow::Owned(_) => {
            *out_range = Some((true, 0, scratch.len()));
        }
    }
    Some(())
}

#[inline]
fn resolve_slot<'a>(
    bytes: &'a [u8],
    scratch: &'a str,
    slot: Option<(bool, usize, usize)>,
    default: &'a str,
) -> &'a str {
    match slot {
        Some((false, a, b)) => core::str::from_utf8(&bytes[a..b]).unwrap_or(default),
        Some((true, _, _)) => scratch,
        None => default,
    }
}

/// Streams up to `limit` entries from an Arch Official Packages JSON response without building
/// a `serde_json::Value` DOM tree.
///
/// Invokes `on_hit(pkgname, repo, pkgver, pkgdesc)` for each element containing a string
/// `"pkgname"`. Defaults `"repo"` to `"extra"`, `"pkgver"` and `"pkgdesc"` to `""`.
#[inline]
pub fn scan_arch_official_results(
    body: &[u8],
    limit: usize,
    mut on_hit: impl FnMut(&str, &str, &str, &str),
) -> usize {
    if limit == 0 {
        return 0;
    }
    let mut cur = JsonCursor::new(body);
    let mut key_buf = String::new();
    let mut name_buf = String::new();
    let mut repo_buf = String::new();
    let mut ver_buf = String::new();
    let mut desc_buf = String::new();
    if cur.seek_results_array(&mut key_buf).is_none() {
        return 0;
    }
    cur.skip_ws();
    if cur.eat(b']') {
        return 0;
    }
    let mut seen = 0usize;
    let mut emitted = 0usize;
    while seen < limit {
        cur.skip_ws();
        if cur.peek() == Some(b'{') {
            cur.pos += 1;
            cur.skip_ws();
            let mut name_slot = None;
            let mut repo_slot = None;
            let mut ver_slot = None;
            let mut desc_slot = None;
            if !cur.eat(b'}') {
                loop {
                    cur.skip_ws();
                    let Some(k) = cur.read_str_as_ref(&mut key_buf) else {
                        return emitted;
                    };
                    let field = match k {
                        "pkgname" => 1u8,
                        "repo" => 2u8,
                        "pkgver" => 3u8,
                        "pkgdesc" => 4u8,
                        _ => 0u8,
                    };
                    cur.skip_ws();
                    if !cur.eat(b':') {
                        return emitted;
                    }
                    cur.skip_ws();
                    match (field, cur.peek()) {
                        (1, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut name_buf, &mut name_slot).is_none() {
                                return emitted;
                            }
                        }
                        (2, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut repo_buf, &mut repo_slot).is_none() {
                                return emitted;
                            }
                        }
                        (3, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut ver_buf, &mut ver_slot).is_none() {
                                return emitted;
                            }
                        }
                        (4, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut desc_buf, &mut desc_slot).is_none() {
                                return emitted;
                            }
                        }
                        _ => {
                            if field == 1 {
                                name_slot = None;
                            } else if field == 2 {
                                repo_slot = None;
                            } else if field == 3 {
                                ver_slot = None;
                            } else if field == 4 {
                                desc_slot = None;
                            }
                            if cur.skip_value(2).is_none() {
                                return emitted;
                            }
                        }
                    }
                    cur.skip_ws();
                    if cur.eat(b',') {
                        continue;
                    }
                    if !cur.eat(b'}') {
                        return emitted;
                    }
                    break;
                }
            }
            if name_slot.is_some() {
                let name = resolve_slot(body, &name_buf, name_slot, "");
                let repo = resolve_slot(body, &repo_buf, repo_slot, "extra");
                let ver = resolve_slot(body, &ver_buf, ver_slot, "");
                let desc = resolve_slot(body, &desc_buf, desc_slot, "");
                on_hit(name, repo, ver, desc);
                emitted += 1;
            }
        } else if cur.skip_value(1).is_none() {
            return emitted;
        }
        seen += 1;
        cur.skip_ws();
        if !cur.eat(b',') {
            break;
        }
    }
    emitted
}

/// Streams up to `limit` entries from an AUR RPC v5 JSON response without building a DOM tree.
///
/// Invokes `on_hit(name, version, description, num_votes)` for each element containing a string
/// `"Name"`.
#[inline]
pub fn scan_aur_rpc_results(
    body: &[u8],
    limit: usize,
    mut on_hit: impl FnMut(&str, &str, &str, u32),
) -> usize {
    if limit == 0 {
        return 0;
    }
    let mut cur = JsonCursor::new(body);
    let mut key_buf = String::new();
    let mut name_buf = String::new();
    let mut ver_buf = String::new();
    let mut desc_buf = String::new();
    if cur.seek_results_array(&mut key_buf).is_none() {
        return 0;
    }
    cur.skip_ws();
    if cur.eat(b']') {
        return 0;
    }
    let mut seen = 0usize;
    let mut emitted = 0usize;
    while seen < limit {
        cur.skip_ws();
        if cur.peek() == Some(b'{') {
            cur.pos += 1;
            cur.skip_ws();
            let mut name_slot = None;
            let mut ver_slot = None;
            let mut desc_slot = None;
            let mut votes = 0u32;
            if !cur.eat(b'}') {
                loop {
                    cur.skip_ws();
                    let Some(k) = cur.read_str_as_ref(&mut key_buf) else {
                        return emitted;
                    };
                    let field = match k {
                        "Name" => 1u8,
                        "Version" => 2u8,
                        "Description" => 3u8,
                        "NumVotes" => 4u8,
                        _ => 0u8,
                    };
                    cur.skip_ws();
                    if !cur.eat(b':') {
                        return emitted;
                    }
                    cur.skip_ws();
                    match (field, cur.peek()) {
                        (1, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut name_buf, &mut name_slot).is_none() {
                                return emitted;
                            }
                        }
                        (2, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut ver_buf, &mut ver_slot).is_none() {
                                return emitted;
                            }
                        }
                        (3, Some(b'"')) => {
                            if assign_json_str(&mut cur, &mut desc_buf, &mut desc_slot).is_none() {
                                return emitted;
                            }
                        }
                        (4, Some(b'-' | b'0'..=b'9')) => {
                            let Some(opt_u64) = cur.parse_number_as_opt_u64() else {
                                return emitted;
                            };
                            votes = opt_u64.unwrap_or(0) as u32;
                        }
                        _ => {
                            if field == 1 {
                                name_slot = None;
                            } else if field == 2 {
                                ver_slot = None;
                            } else if field == 3 {
                                desc_slot = None;
                            } else if field == 4 {
                                votes = 0;
                            }
                            if cur.skip_value(2).is_none() {
                                return emitted;
                            }
                        }
                    }
                    cur.skip_ws();
                    if cur.eat(b',') {
                        continue;
                    }
                    if !cur.eat(b'}') {
                        return emitted;
                    }
                    break;
                }
            }
            if name_slot.is_some() {
                let name = resolve_slot(body, &name_buf, name_slot, "");
                let ver = resolve_slot(body, &ver_buf, ver_slot, "");
                let desc = resolve_slot(body, &desc_buf, desc_slot, "");
                on_hit(name, ver, desc, votes);
                emitted += 1;
            }
        } else if cur.skip_value(1).is_none() {
            return emitted;
        }
        seen += 1;
        cur.skip_ws();
        if !cur.eat(b',') {
            break;
        }
    }
    emitted
}

/// Outcome of parsing a `CRANINST.OK` builder receipt JSON blob without `serde_json::Value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuilderReceiptOutcome {
    /// Receipt matches `(expected_package, expected_job_id)` and `"ok": true`.
    Ok {
        /// Whether `"program"` was present as a JSON string (written into `out_program`).
        has_program: bool,
        /// Whether `"label"` was present as a JSON string (written into `out_label`).
        has_label: bool,
    },
    /// Input was syntactically invalid JSON.
    BrokenJson,
    /// Valid JSON, but missing/mismatched `"package"` or `"job_id"`.
    WrongInstall,
    /// Valid receipt for this install, but `"ok"` was not `true` (`out_err` has sanitized message).
    BuildFailed,
}

/// Parses and validates a `CRANINST.OK` builder receipt directly into caller-owned buffers.
#[inline]
pub fn parse_builder_receipt_json(
    raw: &str,
    expected_package: &str,
    expected_job_id: u64,
    out_program: &mut String,
    out_label: &mut String,
    out_err: &mut String,
) -> BuilderReceiptOutcome {
    out_program.clear();
    out_label.clear();
    out_err.clear();
    let bytes = raw.as_bytes();
    let mut cur = JsonCursor::new(bytes);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        if cur.skip_value(0).is_none() {
            return BuilderReceiptOutcome::BrokenJson;
        }
        cur.skip_ws();
        return if cur.pos == bytes.len() {
            BuilderReceiptOutcome::WrongInstall
        } else {
            BuilderReceiptOutcome::BrokenJson
        };
    }
    cur.pos += 1;
    cur.skip_ws();
    let mut key_buf = String::new();
    let mut pkg_buf = String::new();
    let mut err_buf = String::new();
    let mut pkg_slot = None;
    let mut err_slot = None;
    let mut prog_slot = None;
    let mut label_slot = None;
    let mut job_id: Option<u64> = None;
    let mut ok_flag: Option<bool> = None;

    if !cur.eat(b'}') {
        loop {
            cur.skip_ws();
            let Some(k) = cur.read_str_as_ref(&mut key_buf) else {
                return BuilderReceiptOutcome::BrokenJson;
            };
            let field = match k {
                "package" => 1u8,
                "job_id" => 2u8,
                "ok" => 3u8,
                "error" => 4u8,
                "program" => 5u8,
                "label" => 6u8,
                _ => 0u8,
            };
            cur.skip_ws();
            if !cur.eat(b':') {
                return BuilderReceiptOutcome::BrokenJson;
            }
            cur.skip_ws();
            match (field, cur.peek()) {
                (1, Some(b'"')) => {
                    if assign_json_str(&mut cur, &mut pkg_buf, &mut pkg_slot).is_none() {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                (2, Some(b'-' | b'0'..=b'9')) => {
                    let Some(v) = cur.parse_number_as_opt_u64() else {
                        return BuilderReceiptOutcome::BrokenJson;
                    };
                    job_id = v;
                }
                (3, Some(b't')) => {
                    if bytes.get(cur.pos..cur.pos + 4) == Some(b"true") {
                        cur.pos += 4;
                        ok_flag = Some(true);
                    } else {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                (3, Some(b'f')) => {
                    if bytes.get(cur.pos..cur.pos + 5) == Some(b"false") {
                        cur.pos += 5;
                        ok_flag = Some(false);
                    } else {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                (4, Some(b'"')) => {
                    if assign_json_str(&mut cur, &mut err_buf, &mut err_slot).is_none() {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                (5, Some(b'"')) => {
                    if assign_json_str(&mut cur, out_program, &mut prog_slot).is_none() {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                (6, Some(b'"')) => {
                    if assign_json_str(&mut cur, out_label, &mut label_slot).is_none() {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
                _ => {
                    match field {
                        1 => pkg_slot = None,
                        2 => job_id = None,
                        3 => ok_flag = None,
                        4 => err_slot = None,
                        5 => prog_slot = None,
                        6 => label_slot = None,
                        _ => {}
                    }
                    if cur.skip_value(1).is_none() {
                        return BuilderReceiptOutcome::BrokenJson;
                    }
                }
            }
            cur.skip_ws();
            if cur.eat(b',') {
                continue;
            }
            if !cur.eat(b'}') {
                return BuilderReceiptOutcome::BrokenJson;
            }
            break;
        }
    }
    cur.skip_ws();
    if cur.pos != bytes.len() {
        return BuilderReceiptOutcome::BrokenJson;
    }
    let pkg_matches =
        pkg_slot.is_some() && resolve_slot(bytes, &pkg_buf, pkg_slot, "") == expected_package;
    if !pkg_matches || job_id != Some(expected_job_id) {
        out_program.clear();
        out_label.clear();
        return BuilderReceiptOutcome::WrongInstall;
    }
    if ok_flag != Some(true) {
        out_program.clear();
        out_label.clear();
        let err_str = resolve_slot(bytes, &err_buf, err_slot, "package build failed");
        sanitize_receipt_error_into(err_str, 400, out_err);
        return BuilderReceiptOutcome::BuildFailed;
    }
    match prog_slot {
        Some((false, a, b)) => {
            out_program.clear();
            if let Ok(s) = core::str::from_utf8(&bytes[a..b]) {
                out_program.push_str(s);
            }
        }
        Some((true, _, _)) => {}
        None => out_program.clear(),
    }
    match label_slot {
        Some((false, a, b)) => {
            out_label.clear();
            if let Ok(s) = core::str::from_utf8(&bytes[a..b]) {
                out_label.push_str(s);
            }
        }
        Some((true, _, _)) => {}
        None => out_label.clear(),
    }
    BuilderReceiptOutcome::Ok {
        has_program: prog_slot.is_some(),
        has_label: label_slot.is_some(),
    }
}

/// Writes `"Invalid Arch/AUR package name '{pkg}'"` into `out`.
#[inline]
pub fn write_installer_invalid_pkg_err_into(out: &mut String, pkg: &str) {
    out.clear();
    out.push_str("Invalid Arch/AUR package name '");
    out.push_str(pkg);
    out.push('\'');
}

/// Writes `"Already installing '{pkg}'."` into `out`.
#[inline]
pub fn write_installer_already_installing_err_into(out: &mut String, pkg: &str) {
    out.clear();
    out.push_str("Already installing '");
    out.push_str(pkg);
    out.push_str("'.");
}

/// Writes `"Previous install of '{pkg}' is still stopping. Try again in a moment."` into `out`.
#[inline]
pub fn write_installer_stopping_err_into(out: &mut String, pkg: &str) {
    out.clear();
    out.push_str("Previous install of '");
    out.push_str(pkg);
    out.push_str("' is still stopping. Try again in a moment.");
}

/// Writes `"Starting the storage service for the install of '{pkg}'."` into `out`.
#[inline]
pub fn write_installer_starting_storage_status_into(out: &mut String, pkg: &str) {
    out.clear();
    out.push_str("Starting the storage service for the install of '");
    out.push_str(pkg);
    out.push_str("'.");
}

/// Writes `"The installer did not build {image}.img. Add the package on a host."` into `out`.
#[inline]
pub fn write_installer_not_built_err_into(out: &mut String, image: &str) {
    out.clear();
    out.push_str("The installer did not build ");
    out.push_str(image);
    out.push_str(".img. Add the package on a host.");
}

/// Writes `"LINUX.CFG lists pkgbuilder, but {disk} was not found on disk."` into `out`.
#[inline]
pub fn write_installer_builder_missing_disk_err_into(out: &mut String, disk: &str) {
    out.clear();
    out.push_str("LINUX.CFG lists pkgbuilder, but ");
    out.push_str(disk);
    out.push_str(" was not found on disk.");
}

/// Writes `"The containers changed at the start of the install. Install '{pkg}' again."` into `out`.
#[inline]
pub fn write_installer_containers_changed_err_into(out: &mut String, pkg: &str) {
    out.clear();
    out.push_str("The containers changed at the start of the install. Install '");
    out.push_str(pkg);
    out.push_str("' again.");
}

/// Writes `"Cannot install '{pkg}': {err}"` into `out`.
#[inline]
pub fn write_installer_cannot_install_err_into(out: &mut String, pkg: &str, err: &str) {
    out.clear();
    out.push_str("Cannot install '");
    out.push_str(pkg);
    out.push_str("': ");
    out.push_str(err);
}

/// Writes `"{image} {program}+web {label}"` into `out`.
#[inline]
pub fn write_installer_builder_row_into(out: &mut String, image: &str, program: &str, label: &str) {
    out.clear();
    out.push_str(image);
    out.push(' ');
    out.push_str(program);
    out.push_str("+web ");
    out.push_str(label);
}

/// Writes `"the builder ended without a result ({err})"` into `out`.
#[inline]
pub fn write_installer_no_result_err_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("the builder ended without a result (");
    out.push_str(err);
    out.push(')');
}

/// Writes `"LINUX.CFG cannot take the new entry: {err}"` into `out`.
#[inline]
pub fn write_installer_cfg_reject_err_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("LINUX.CFG cannot take the new entry: ");
    out.push_str(err);
}

/// Writes `"Added '{pkg}' to {image}.img. It has no application of its own."` into `out`.
#[inline]
pub fn write_installer_added_no_app_ok_into(out: &mut String, pkg: &str, image: &str) {
    out.clear();
    out.push_str("Added '");
    out.push_str(pkg);
    out.push_str("' to ");
    out.push_str(image);
    out.push_str(".img. It has no application of its own.");
}

/// Writes `"Built '{image}.img' but LINUX.CFG update failed: {err}"` into `out`.
#[inline]
pub fn write_installer_cfg_update_failed_err_into(out: &mut String, image: &str, err: &str) {
    out.clear();
    out.push_str("Built '");
    out.push_str(image);
    out.push_str(".img' but LINUX.CFG update failed: ");
    out.push_str(err);
}

/// Writes `"'{program}' is not in the container '{target_label}' yet: {err}. Install again."`
/// into `out`.
#[inline]
pub fn write_installer_not_in_container_err_into(
    out: &mut String,
    program: &str,
    target_label: &str,
    err: &str,
) {
    out.clear();
    out.push('\'');
    out.push_str(program);
    out.push_str("' is not in the container '");
    out.push_str(target_label);
    out.push_str("' yet: ");
    out.push_str(err);
    out.push_str(". Install again.");
}

// ============================================================================
// Domain 5: vfs_ro.rs (Host-Mediated POSIX VFS1/VFS2 Per-Syscall Hot Path)
// ============================================================================

/// Inline-first volume identifier storing up to 31 UTF-8 bytes on the stack with zero heap
/// allocations and lossless heap fallback for unusually long names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactVolName {
    /// Stack-resident UTF-8 bytes `[0..len]` (covers every CranOS volume name: `vol0`, `ntfs0`,
    /// `btrfs0`, `usb0`, `esp0`, `data`, `ram`).
    Inline {
        /// UTF-8 payload bytes.
        buf: [u8; 31],
        /// Valid prefix length (`0..=31`).
        len: u8,
    },
    /// Heap fallback when a volume name exceeds 31 bytes.
    Heap(String),
}

impl CompactVolName {
    /// Stores `s` inline when `s.len() <= 31`, falling back to `String` only when longer.
    #[inline]
    pub fn from_str_inline(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 31 {
            let mut buf = [0u8; 31];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                buf,
                len: bytes.len() as u8,
            }
        } else {
            Self::Heap(String::from(s))
        }
    }

    /// Borrows the volume name as `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                let n = (*len as usize).min(buf.len());
                core::str::from_utf8(&buf[..n]).unwrap_or("")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    /// Returns `true` when stored without a heap allocation.
    #[inline]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }
}

impl Deref for CompactVolName {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

/// Applies `FLAG_WRITABLE` and `FLAG_ONE_WRITER` capability bits to a `VFS2` `Stat` reply.
#[inline]
pub const fn vfs_stat_reply_flags(
    raw_flags: u32,
    writable: bool,
    one_writer: bool,
    flag_writable: u32,
    flag_one_writer: u32,
) -> u32 {
    let mut flags = raw_flags & !(flag_writable | flag_one_writer);
    if writable {
        flags |= flag_writable;
        if one_writer {
            flags |= flag_one_writer;
        }
    }
    flags
}

/// Packs two base path lengths into `aux1` for `OP_RENAME` / `OP_REPLACE`.
#[inline]
pub const fn vfs_pack_two_bases(old_base: u32, new_base: u32) -> u32 {
    old_base | (new_base << 16)
}

/// Strips `below` trailing path components from `path` for symlink containment checks.
#[inline]
pub fn vfs_ancestor_folder(path: &str, below: usize) -> &str {
    let mut folder = path.trim_end_matches('/');
    for _ in 0..below {
        folder = folder.rfind('/').map_or(folder, |end| &folder[..end]);
    }
    folder
}

/// Splits a relative FAT32 path into `(parent_dir, file_name)`.
#[inline]
pub fn vfs_split_parent_name(rel: &str) -> (&str, &str) {
    let trimmed = rel.trim_end_matches('/');
    match trimmed.rfind('/') {
        Some(0) | None => ("/", trimmed.trim_start_matches('/')),
        Some(idx) => (&trimmed[..idx], &trimmed[idx + 1..]),
    }
}

/// Checked end offset for bounded host file reads (`offset + cap <= max_bytes`).
#[inline]
pub fn vfs_checked_read_end(offset: u64, cap: usize, max_bytes: usize) -> Option<usize> {
    let end = usize::try_from(offset).ok()?.checked_add(cap)?;
    (end <= max_bytes).then_some(end)
}

/// Clamps `(offset, cap)` to a valid `[start, end]` slice range within `total_len`.
#[inline]
pub fn vfs_slice_bounds(total_len: usize, offset: u64, cap: usize) -> (usize, usize) {
    let start = usize::try_from(offset).unwrap_or(total_len).min(total_len);
    let end = start.saturating_add(cap).min(total_len);
    (start, end)
}

/// Computes pre-reserved `path_buf` capacity so `Write`/`Symlink`/`Fallocate` payload appends
/// never reallocate the resolved service path buffer.
#[inline]
pub const fn vfs_path_buf_capacity(req_path_len: usize, extra_payload_len: usize) -> usize {
    req_path_len
        .saturating_add(32)
        .saturating_add(extra_payload_len)
}

// ============================================================================
// Domain 6: nvgpu_qwen4.rs (RTX 2070 Qwen4 GPU-LLM Hot Path)
// ============================================================================

/// Inline kernel-profile slot capacity (covers all ~35 Qwen4 QMD kernels with zero heap alloc).
pub const QMD_PROF_INLINE_CAP: usize = 64;
const QMD_PROF_HASH_SLOTS: usize = 128;

/// Fixed-capacity O(1) QMD hardware-timestamp accumulator preserving insertion order and
/// exposing `&[QmdProfKernel<'static>]` directly for zero-copy JSON serialization.
pub struct QmdProfTable {
    inline: [QmdProfKernel<'static>; QMD_PROF_INLINE_CAP],
    inline_len: usize,
    slots: [u8; QMD_PROF_HASH_SLOTS],
    overflow: Vec<QmdProfKernel<'static>>,
}

impl Default for QmdProfTable {
    fn default() -> Self {
        Self::new()
    }
}

impl QmdProfTable {
    /// Creates an empty profiler table with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [QmdProfKernel {
                name: "",
                calls: 0,
                total_ns: 0,
            }; QMD_PROF_INLINE_CAP],
            inline_len: 0,
            slots: [u8::MAX; QMD_PROF_HASH_SLOTS],
            overflow: Vec::new(),
        }
    }

    /// Resets all accumulated kernel counts and timings without freeing memory.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.slots.fill(u8::MAX);
        self.overflow.clear();
    }

    /// Returns the total number of distinct kernel names recorded.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    /// Returns `true` when no kernel samples have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    /// Accumulates one QMD sample `(name, delta_ns)` in O(1) expected time with zero allocations
    /// for up to 64 distinct kernels.
    #[inline]
    pub fn record(&mut self, name: &'static str, delta_ns: u64) {
        let mask = QMD_PROF_HASH_SLOTS - 1;
        let mut pos = (fnv1a_bytes(name.as_bytes()) as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u8::MAX {
                if self.inline_len < QMD_PROF_INLINE_CAP {
                    let idx = self.inline_len;
                    self.inline[idx] = QmdProfKernel {
                        name,
                        calls: 1,
                        total_ns: delta_ns,
                    };
                    self.slots[pos] = idx as u8;
                    self.inline_len += 1;
                    return;
                }
                break;
            }
            let ent = &mut self.inline[slot as usize];
            if (ent.name.as_ptr() == name.as_ptr() && ent.name.len() == name.len())
                || ent.name == name
            {
                ent.calls += 1;
                ent.total_ns += delta_ns;
                return;
            }
            pos = (pos + 1) & mask;
        }
        for ent in &mut self.overflow {
            if (ent.name.as_ptr() == name.as_ptr() && ent.name.len() == name.len())
                || ent.name == name
            {
                ent.calls += 1;
                ent.total_ns += delta_ns;
                return;
            }
        }
        self.overflow.push(QmdProfKernel {
            name,
            calls: 1,
            total_ns: delta_ns,
        });
    }

    /// Borrows the inline kernel entries slice directly.
    #[inline]
    pub fn inline_entries(&self) -> &[QmdProfKernel<'static>] {
        &self.inline[..self.inline_len]
    }

    /// Serializes `/gpu/qwen4/qmd_prof` JSON directly into `out` with zero temporary buffers when
    /// within the 64-kernel inline table.
    #[inline]
    pub fn write_json_into(
        &self,
        out: &mut String,
        enabled: bool,
        active: bool,
        batches: u64,
        tokens: u64,
    ) {
        if self.overflow.is_empty() {
            write_qmd_prof_json_into(out, enabled, active, batches, tokens, self.inline_entries());
        } else {
            let mut merged = Vec::with_capacity(self.len());
            merged.extend_from_slice(self.inline_entries());
            merged.extend_from_slice(&self.overflow);
            write_qmd_prof_json_into(out, enabled, active, batches, tokens, &merged);
        }
    }
}

/// Overflow-safe VRAM bump-slab alignment allocator.
///
/// Returns `Ok((aligned_ptr, next_cur))` or `Err((needed_from_base, cap_from_base))`.
#[inline]
pub fn vram_slab_align_alloc(
    base: u64,
    cur: u64,
    end: u64,
    bytes: u64,
    align: u64,
) -> Result<(u64, u64), (u64, u64)> {
    let cap = end.saturating_sub(base);
    let raw_align = align.max(256);
    let a = if raw_align.is_power_of_two() {
        raw_align
    } else {
        raw_align.checked_next_power_of_two().unwrap_or(1u64 << 63)
    };
    let mask = a - 1;
    let Some(aligned) = cur.checked_add(mask).map(|v| v & !mask) else {
        return Err((u64::MAX, cap));
    };
    let Some(next) = aligned.checked_add(bytes) else {
        return Err((u64::MAX, cap));
    };
    if next > end {
        return Err((next.saturating_sub(base), cap));
    }
    Ok((aligned, next))
}

/// Precomputed per-batch QSA sparse-attention and split-K dispatch parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4QsaSparseParams {
    /// Maximum pool count covered by `pos0 + b_tok`.
    pub n_pool_max: usize,
    /// Whether sparse indexer pooling is active for this batch.
    pub any_sparse: bool,
    /// Whether 8-warp split-K attention path is armed (`b_tok == 1 && pos0 + 1 >= 512`).
    pub use_sk: bool,
    /// Indexer score kernel `grid_x`.
    pub sc_gx: u32,
}

/// Computes QSA sparse-attention & split-K dispatch geometry branchlessly.
#[inline]
pub const fn qwen4_qsa_sparse_params(
    b_tok: usize,
    pos0: usize,
    idx_kpool: usize,
    idx_top_k: usize,
) -> Qwen4QsaSparseParams {
    let kpool = if idx_kpool == 0 { 1 } else { idx_kpool };
    let max_seq_in_b = pos0.saturating_add(b_tok);
    let n_pool_max = max_seq_in_b / kpool;
    let top_pools = idx_top_k / kpool;
    let any_sparse = n_pool_max > top_pools;
    let use_sk = b_tok == 1 && pos0.saturating_add(1) >= 512;
    let pool_blocks = (n_pool_max as u32).div_ceil(4);
    let pool_blocks = if pool_blocks == 0 { 1 } else { pool_blocks };
    let sc_gx = (b_tok as u32).saturating_mul(pool_blocks);
    Qwen4QsaSparseParams {
        n_pool_max,
        any_sparse,
        use_sk,
        sc_gx,
    }
}

/// Computed indirect MoE QMD launch dimensions for one cached layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4MoeLaunchGrid {
    /// Clamped launched expert count (`hit_cnt.max(1)`).
    pub launch_e: u32,
    /// Gate (or merged gate+up) `grid_x`.
    pub gate_grid_x: u32,
    /// Separate up-projection `grid_x` (unused when `merged_gu == true`).
    pub up_grid_x: u32,
    /// SiLU*mul kernel `grid_x`.
    pub silu_grid_x: u32,
    /// Down-projection `grid_x`.
    pub down_grid_x: u32,
    /// Merged gate+up second-half VRAM address (`moe_gate + launch_e * b_tok * 512 * 4`).
    pub merged_up_va: u64,
}

/// Computes indirect cached-expert MoE launch dimensions cleanly.
#[inline]
pub const fn qwen4_moe_launch_grid(
    hit_cnt: usize,
    b_tok: u32,
    g_cta: u32,
    u_cta: u32,
    d_cta: u32,
    moe_gate_va: u64,
    merged_gu: bool,
) -> Qwen4MoeLaunchGrid {
    let launch_e = if hit_cnt == 0 { 1 } else { hit_cnt as u32 };
    let gate_grid_x = if merged_gu {
        g_cta.saturating_mul(launch_e).saturating_mul(2)
    } else {
        g_cta.saturating_mul(launch_e)
    };
    let up_grid_x = u_cta.saturating_mul(launch_e);
    let silu_grid_x = launch_e
        .saturating_mul(b_tok)
        .saturating_mul(16)
        .div_ceil(4);
    let down_grid_x = d_cta.saturating_mul(launch_e);
    let merged_up_va = moe_gate_va.saturating_add(
        (launch_e as u64)
            .saturating_mul(b_tok as u64)
            .saturating_mul(2048),
    );
    Qwen4MoeLaunchGrid {
        launch_e,
        gate_grid_x,
        up_grid_x,
        silu_grid_x,
        down_grid_x,
        merged_up_va,
    }
}

/// Compact metadata key for one cached QMD graph slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4GraphSlotKey {
    /// Cached batch token count (`0` means slot is empty).
    pub btok: usize,
    /// Whether state commit is baked into the graph.
    pub commit: bool,
    /// Head mode discriminant tag.
    pub head_tag: u8,
    /// Whether QMD hardware timestamp profiling is baked into the graph.
    pub qmd_prof: bool,
    /// Last-use monotonic LRU tick.
    pub last_use: u64,
}

/// Selects a matching cached graph slot (`Ok(idx)`) or the LRU victim slot (`Err(victim)`).
#[inline]
pub fn select_qwen4_graph_slot(
    slots: &[Qwen4GraphSlotKey],
    btok: usize,
    commit: bool,
    head_tag: u8,
    qmd_prof: bool,
) -> Result<usize, usize> {
    let mut victim = 0usize;
    let mut victim_rank = u64::MAX;
    for (idx, s) in slots.iter().enumerate() {
        if s.btok == btok && s.commit == commit && s.head_tag == head_tag && s.qmd_prof == qmd_prof
        {
            return Ok(idx);
        }
        let rank = if s.btok == 0 { 0 } else { s.last_use };
        if rank < victim_rank {
            victim_rank = rank;
            victim = idx;
        }
    }
    Err(victim)
}

/// Writes `"VramSlab overflow: need {need}B, cap {cap}B"` into `out`.
#[inline]
pub fn write_vram_slab_overflow_err_into(out: &mut String, need: u64, cap: u64) {
    out.clear();
    out.push_str("VramSlab overflow: need ");
    push_u64_dec(out, need);
    out.push_str("B, cap ");
    push_u64_dec(out, cap);
    out.push('B');
}

/// Writes `"dense mat cols {cols} not multiple of 32"` into `out`.
#[inline]
pub fn write_dense_cols_err_into(out: &mut String, cols: usize) {
    out.clear();
    out.push_str("dense mat cols ");
    push_u64_dec(out, cols as u64);
    out.push_str(" not multiple of 32");
}

/// Writes `"invalid Q8_0 len {len} for {rows}x{cols}"` into `out`.
#[inline]
pub fn write_q8_len_err_into(out: &mut String, len: usize, rows: usize, cols: usize) {
    out.clear();
    out.push_str("invalid Q8_0 len ");
    push_u64_dec(out, len as u64);
    out.push_str(" for ");
    push_u64_dec(out, rows as u64);
    out.push('x');
    push_u64_dec(out, cols as u64);
}

/// Writes `"dense group incompatible cols {expected} vs {got}"` into `out`.
#[inline]
pub fn write_dense_group_cols_err_into(out: &mut String, expected: usize, got: usize) {
    out.clear();
    out.push_str("dense group incompatible cols ");
    push_u64_dec(out, expected as u64);
    out.push_str(" vs ");
    push_u64_dec(out, got as u64);
}

/// Writes the `qwen4exp needs >= ... MiB VRAM ...` upload error into `out`.
#[inline]
pub fn write_qwen4_vram_insufficient_err_into(
    out: &mut String,
    min_need_mib: u64,
    dense_q4: bool,
    max_seq: usize,
    free_mib: u64,
    ui_reserve_mib: u64,
) {
    out.clear();
    out.push_str("qwen4exp needs >= ");
    push_u64_dec(out, min_need_mib);
    out.push_str(" MiB VRAM (dense=");
    out.push_str(if dense_q4 { "Q4_0" } else { "Q8_0" });
    out.push_str(", ctx=");
    push_u64_dec(out, max_seq as u64);
    out.push_str("), only ");
    push_u64_dec(out, free_mib);
    out.push_str(" MiB free (ui_reserve=");
    push_u64_dec(out, ui_reserve_mib);
    out.push_str("MiB)");
}

/// Writes `"invalid GPU batch size {b_tok}"` into `out`.
#[inline]
pub fn write_qwen4_invalid_batch_err_into(out: &mut String, b_tok: usize) {
    out.clear();
    out.push_str("invalid GPU batch size ");
    push_u64_dec(out, b_tok as u64);
}

/// Writes `"invalid commit_batch k_acc={k_acc} pending={pending}"` into `out`.
#[inline]
pub fn write_qwen4_invalid_commit_err_into(out: &mut String, k_acc: usize, pending: usize) {
    out.clear();
    out.push_str("invalid commit_batch k_acc=");
    push_u64_dec(out, k_acc as u64);
    out.push_str(" pending=");
    push_u64_dec(out, pending as u64);
}
