#![forbid(unsafe_code)]
//! Zero-allocation 60 Hz UI snapshot caching, stack-buffered tag/label formatting, and
//! layout/coordinate helpers for `system_ui`, `app_views`, `ui`, and `crandesk_app`.

use alloc::rc::Rc;
use alloc::string::String;

use crate::openai_sse::push_u64_dec;

/// 128-bit content fingerprint used to gate 60 Hz UI snapshot rebuilds and formatted label caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiFingerprint(pub u64, pub u64);

/// Streaming 128-bit zero-allocation content hasher with explicit length domain separation.
#[derive(Clone, Copy, Debug)]
pub struct UiFingerprintHasher {
    h1: u64,
    h2: u64,
}

impl Default for UiFingerprintHasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl UiFingerprintHasher {
    /// Creates a new hasher initialized with independent 64-bit seeds.
    #[inline]
    pub const fn new() -> Self {
        Self {
            h1: 0xCBF2_9CE4_8422_2325,
            h2: 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn mix_u64(&mut self, value: u64) {
        self.h1 ^= value;
        self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01B3);
        self.h1 ^= self.h1 >> 31;

        let mut x = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.h2 = self.h2.rotate_left(13) ^ x;
    }

    /// Mixes a 64-bit integer into the fingerprint.
    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        self.mix_u64(value);
    }

    /// Mixes a `usize` value into the fingerprint.
    #[inline]
    pub fn write_usize(&mut self, value: usize) {
        self.mix_u64(value as u64);
    }

    /// Mixes a boolean value into the fingerprint.
    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.mix_u64(u64::from(value));
    }

    /// Mixes an `f32`'s raw bit representation into the fingerprint.
    #[inline]
    pub fn write_f32_bits(&mut self, value: f32) {
        self.mix_u64(u64::from(value.to_bits()));
    }

    /// Mixes an optional `u64` with explicit presence tagging.
    #[inline]
    pub fn write_opt_u64(&mut self, value: Option<u64>) {
        match value {
            Some(v) => {
                self.mix_u64(1);
                self.mix_u64(v);
            }
            None => self.mix_u64(0),
        }
    }

    /// Mixes an optional `usize` with explicit presence tagging.
    #[inline]
    pub fn write_opt_usize(&mut self, value: Option<usize>) {
        self.write_opt_u64(value.map(|v| v as u64));
    }

    /// Mixes a byte slice with explicit length domain separation (8-byte unrolled fast path).
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        let (chunks, tail) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix_u64(u64::from_le_bytes(*chunk));
        }
        if !tail.is_empty() {
            let mut last = [0u8; 8];
            last[..tail.len()].copy_from_slice(tail);
            self.mix_u64(u64::from_le_bytes(last) | ((tail.len() as u64) << 56));
        }
    }

    /// Mixes a UTF-8 string slice with explicit length domain separation.
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    /// Mixes an optional UTF-8 string slice with explicit presence tagging.
    #[inline]
    pub fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.mix_u64(1);
                self.write_str(v);
            }
            None => self.mix_u64(0),
        }
    }

    /// Finalizes and returns the 128-bit fingerprint.
    #[inline]
    pub fn finish(mut self) -> UiFingerprint {
        self.mix_u64(0xD6E8_FEB8_6659_FD93);
        UiFingerprint(self.h1, self.h2)
    }
}

/// Fingerprint-gated `Rc<T>` snapshot cache that skips deep cloning on unchanged 60 Hz frames.
pub struct CachedRcSnapshot<T: ?Sized> {
    entry: Option<(UiFingerprint, Rc<T>)>,
}

impl<T: ?Sized> Default for CachedRcSnapshot<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ?Sized> CachedRcSnapshot<T> {
    /// Creates an empty snapshot cache.
    #[inline]
    pub const fn new() -> Self {
        Self { entry: None }
    }

    /// Returns whether the cache currently holds a snapshot matching `fp`.
    #[inline]
    pub fn is_valid_for(&self, fp: UiFingerprint) -> bool {
        self.entry.as_ref().is_some_and(|(cur, _)| *cur == fp)
    }

    /// Returns the cached `Rc<T>` when `fp` matches, otherwise constructs via `build_rc` and caches it.
    #[inline]
    pub fn get_or_build_rc(
        &mut self,
        fp: UiFingerprint,
        build_rc: impl FnOnce() -> Rc<T>,
    ) -> Rc<T> {
        if let Some((cur, ref rc)) = self.entry
            && cur == fp
        {
            return Rc::clone(rc);
        }
        let rc = build_rc();
        self.entry = Some((fp, Rc::clone(&rc)));
        rc
    }

    /// Clears any cached snapshot, releasing its `Rc` reference.
    #[inline]
    pub fn clear(&mut self) {
        self.entry = None;
    }
}

impl<T> CachedRcSnapshot<T> {
    /// Returns the cached `Rc<T>` when `fp` matches, otherwise calls `build` and caches `Rc::new(...)`.
    #[inline]
    pub fn get_or_build(&mut self, fp: UiFingerprint, build: impl FnOnce() -> T) -> Rc<T> {
        self.get_or_build_rc(fp, || Rc::new(build()))
    }
}

/// Fingerprint-gated reusable `String` cache that skips re-formatting on unchanged 60 Hz frames
/// and reuses heap capacity on updates.
#[derive(Clone, Debug, Default)]
pub struct CachedString {
    fp: Option<UiFingerprint>,
    buf: String,
}

impl CachedString {
    /// Creates an empty cached string with pre-reserved capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            fp: None,
            buf: String::with_capacity(cap),
        }
    }

    /// Returns the cached string slice when `fp` matches, otherwise clears `buf` and populates it
    /// via `write` while retaining existing capacity.
    #[inline]
    pub fn get_or_write(&mut self, fp: UiFingerprint, write: impl FnOnce(&mut String)) -> &str {
        if self.fp != Some(fp) {
            self.buf.clear();
            write(&mut self.buf);
            self.fp = Some(fp);
        }
        &self.buf
    }

    /// Returns the currently cached string without updating it.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.buf
    }

    /// Invalidates the fingerprint while retaining allocated buffer capacity.
    #[inline]
    pub fn invalidate(&mut self) {
        self.fp = None;
    }
}

/// Formats `prefix + suffix` into caller-provided stack buffer `buf` with zero heap allocation.
///
/// Returns `None` if `prefix.len() + suffix.len() > N`, never truncating UTF-8 or identifiers.
#[inline]
pub fn format_prefixed_str_stack<'a, const N: usize>(
    prefix: &str,
    suffix: &str,
    buf: &'a mut [u8; N],
) -> Option<&'a str> {
    let total = prefix.len().checked_add(suffix.len())?;
    if total > N {
        return None;
    }
    let p = prefix.as_bytes();
    let s = suffix.as_bytes();
    buf[..p.len()].copy_from_slice(p);
    buf[p.len()..total].copy_from_slice(s);
    core::str::from_utf8(&buf[..total]).ok()
}

/// Formats `prefix + decimal(value)` into caller-provided stack buffer `buf` with zero heap
/// allocation. Returns `None` if `buf` is too small.
#[inline]
pub fn format_prefixed_u64_stack<'a, const N: usize>(
    prefix: &str,
    value: u64,
    buf: &'a mut [u8; N],
) -> Option<&'a str> {
    let mut digits = [0u8; 20];
    let mut n = value;
    let mut dpos = digits.len();
    loop {
        dpos -= 1;
        digits[dpos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let dslice = &digits[dpos..];
    let p = prefix.as_bytes();
    let total = p.len().checked_add(dslice.len())?;
    if total > N {
        return None;
    }
    buf[..p.len()].copy_from_slice(p);
    buf[p.len()..total].copy_from_slice(dslice);
    core::str::from_utf8(&buf[..total]).ok()
}

/// Appends human-readable size (`"{mib} MB"` below 10 GiB, else `"{rounded_gib} GB"`) to `out`
/// without clearing any existing prefix.
#[inline]
pub fn append_gigabytes_into(out: &mut String, mib: u64) {
    if mib < 10 * 1024 {
        push_u64_dec(out, mib);
        out.push_str(" MB");
    } else {
        push_u64_dec(out, mib.saturating_add(512) / 1024);
        out.push_str(" GB");
    }
}

/// Appends `"{free_gb} free of {total_gb}"` to `out` without clearing any existing prefix.
#[inline]
pub fn append_free_of_total_gb_into(out: &mut String, free_mib: u64, total_mib: u64) {
    append_gigabytes_into(out, free_mib);
    out.push_str(" free of ");
    append_gigabytes_into(out, total_mib);
}

/// Clears `out` and writes `"{free_gb} free of {total_gb}"`.
#[inline]
pub fn write_free_of_total_gb_into(out: &mut String, free_mib: u64, total_mib: u64) {
    out.clear();
    append_free_of_total_gb_into(out, free_mib, total_mib);
}

/// Appends rounded RAM size `"{(ram_mib + 512) / 1024} GB"` to `out` without clearing.
#[inline]
pub fn append_memory_gb_rounded_into(out: &mut String, ram_mib: usize) {
    push_u64_dec(out, (ram_mib.saturating_add(512) / 1024) as u64);
    out.push_str(" GB");
}

/// Clears `out` and writes rounded RAM size `"{(ram_mib + 512) / 1024} GB"`.
#[inline]
pub fn write_memory_gb_rounded_into(out: &mut String, ram_mib: usize) {
    out.clear();
    append_memory_gb_rounded_into(out, ram_mib);
}

/// Appends container image capability detail (`"{gb}[, graphics][, sound][, home][, host files]"`)
/// to `out` without clearing any existing prefix.
#[inline]
pub fn append_image_detail_into(
    out: &mut String,
    size_mib: u64,
    has_venus: bool,
    has_audio: bool,
    has_home: bool,
    has_vfs_ro: bool,
) {
    append_gigabytes_into(out, size_mib);
    if has_venus {
        out.push_str(", graphics");
    }
    if has_audio {
        out.push_str(", sound");
    }
    if has_home {
        out.push_str(", home");
    }
    if has_vfs_ro {
        out.push_str(", host files");
    }
}

/// Clears `out` and writes container image capability detail.
#[inline]
pub fn write_image_detail_into(
    out: &mut String,
    size_mib: u64,
    has_venus: bool,
    has_audio: bool,
    has_home: bool,
    has_vfs_ro: bool,
) {
    out.clear();
    append_image_detail_into(out, size_mib, has_venus, has_audio, has_home, has_vfs_ro);
}

/// Appends `"image:add:{image}:{program}"` to `out` without clearing.
#[inline]
pub fn append_image_add_tag_into(out: &mut String, image: &str, program: &str) {
    out.push_str("image:add:");
    out.push_str(image);
    out.push(':');
    out.push_str(program);
}

/// Clears `out` and writes `"image:add:{image}:{program}"`.
#[inline]
pub fn write_image_add_tag_into(out: &mut String, image: &str, program: &str) {
    out.clear();
    append_image_add_tag_into(out, image, program);
}

/// Appends `"{kind} {id}"` for active audio stream titles without clearing.
#[inline]
pub fn append_stream_title_into(out: &mut String, kind: &str, id: u64) {
    out.push_str(kind);
    out.push(' ');
    push_u64_dec(out, id);
}

/// Clears `out` and writes `"{kind} {id}"`.
#[inline]
pub fn write_stream_title_into(out: &mut String, kind: &str, id: u64) {
    out.clear();
    append_stream_title_into(out, kind, id);
}

/// Appends `"These keys already belong to “{label}”. Choose other keys."` without clearing.
#[inline]
pub fn append_quoted_earlier_hotkey_into(out: &mut String, label: &str) {
    out.push_str("These keys already belong to \u{201C}");
    out.push_str(label);
    out.push_str("\u{201D}. Choose other keys.");
}

/// Clears `out` and writes `"These keys already belong to “{label}”. Choose other keys."`.
#[inline]
pub fn write_quoted_earlier_hotkey_into(out: &mut String, label: &str) {
    out.clear();
    append_quoted_earlier_hotkey_into(out, label);
}

/// Appends `"Session setting ({persistence}) without a container"` without clearing.
#[inline]
pub fn append_container_stale_detail_into(out: &mut String, persistence: &str) {
    out.push_str("Session setting (");
    out.push_str(persistence);
    out.push_str(") without a container");
}

/// Clears `out` and writes `"Session setting ({persistence}) without a container"`.
#[inline]
pub fn write_container_stale_detail_into(out: &mut String, persistence: &str) {
    out.clear();
    append_container_stale_detail_into(out, persistence);
}

/// Appends a numbered volume label (`"{kind}"` if `same_kind_count <= 1` or no trailing integer,
/// else `"{kind} {n + 1}"`) without clearing any existing prefix.
#[inline]
pub fn append_numbered_volume_name_into(
    out: &mut String,
    kind: &str,
    vol: &str,
    same_kind_count: usize,
) {
    out.push_str(kind);
    if same_kind_count <= 1 {
        return;
    }
    let digits = vol.trim_start_matches(|c: char| !c.is_ascii_digit());
    if let Ok(number) = digits.parse::<usize>()
        && let Some(one_based) = number.checked_add(1)
    {
        out.push(' ');
        push_u64_dec(out, one_based as u64);
    }
}

/// Clears `out` and writes a numbered volume label.
#[inline]
pub fn write_numbered_volume_name_into(
    out: &mut String,
    kind: &str,
    vol: &str,
    same_kind_count: usize,
) {
    out.clear();
    append_numbered_volume_name_into(out, kind, vol, same_kind_count);
}

/// Appends `items` separated by `sep` into `out` without clearing, or appends `empty_fallback`
/// when `items` yields no elements.
#[inline]
pub fn append_joined_strs_into<'a>(
    out: &mut String,
    items: impl IntoIterator<Item = &'a str>,
    sep: &str,
    empty_fallback: &str,
) {
    let mut any = false;
    for item in items {
        if any {
            out.push_str(sep);
        }
        out.push_str(item);
        any = true;
    }
    if !any {
        out.push_str(empty_fallback);
    }
}

/// Fast UTF-8 character count with an O(1) ASCII fast path (`s.is_ascii() => s.len()`).
#[inline]
pub fn str_char_count_fast(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.chars().count()
    }
}

/// Returns `true` when `Rows::value` should place `value` below `title` instead of trailing
/// (`> 34` chars when `narrow`, `> 60` otherwise), using an O(1) ASCII fast path.
#[inline]
pub fn ui_value_wraps_below(title: &str, value: &str, narrow: bool) -> bool {
    let limit = if narrow { 34 } else { 60 };
    str_char_count_fast(title).saturating_add(str_char_count_fast(value)) > limit
}

/// Computes the centered aspect-preserving rectangle `(ox, oy, draw_w, draw_h)` for a CranDesk
/// remote frame inside `(canvas_w, canvas_h)`.
#[inline]
pub fn crandesk_fit_rect(
    canvas_w: f32,
    canvas_h: f32,
    frame_w: u32,
    frame_h: u32,
) -> (f32, f32, f32, f32) {
    if !canvas_w.is_finite()
        || !canvas_h.is_finite()
        || canvas_w <= 1.0
        || canvas_h <= 1.0
        || frame_w == 0
        || frame_h == 0
    {
        let w = if canvas_w.is_finite() {
            canvas_w.max(1.0)
        } else {
            1.0
        };
        let h = if canvas_h.is_finite() {
            canvas_h.max(1.0)
        } else {
            1.0
        };
        return (0.0, 0.0, w, h);
    }
    let scale = (canvas_w / frame_w as f32).min(canvas_h / frame_h as f32);
    let draw_w = (frame_w as f32 * scale).max(1.0);
    let draw_h = (frame_h as f32 * scale).max(1.0);
    let ox = ((canvas_w - draw_w) * 0.5).max(0.0);
    let oy = ((canvas_h - draw_h) * 0.5).max(0.0);
    (ox, oy, draw_w, draw_h)
}

/// Maps local pointer coordinates `(px, py)` inside `(canvas_w, canvas_h)` onto clamped `[0.0, 1.0]`
/// normalized remote host coordinates using [`crandesk_fit_rect`].
#[inline]
pub fn crandesk_pointer_norm(
    px: f32,
    py: f32,
    canvas_w: f32,
    canvas_h: f32,
    frame_w: u32,
    frame_h: u32,
) -> (f32, f32) {
    let (ox, oy, dw, dh) = crandesk_fit_rect(canvas_w, canvas_h, frame_w, frame_h);
    let nx = if px.is_finite() {
        ((px - ox) / dw).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ny = if py.is_finite() {
        ((py - oy) / dh).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (nx, ny)
}

/// Packs `(shift, ctrl, alt, meta)` key modifiers into the CranDesk wire bitmask.
#[inline]
pub const fn crandesk_input_modifiers(shift: bool, ctrl: bool, alt: bool, meta: bool) -> u8 {
    (shift as u8) | ((ctrl as u8) << 1) | ((alt as u8) << 2) | ((meta as u8) << 3)
}

/// Returns the static control tag for a built-in Terminal toolbar command, avoiding formatting.
#[inline]
pub fn app_views_terminal_action_tag(command: &str) -> Option<&'static str> {
    match command {
        "help" => Some("terminal:help"),
        "sys" => Some("terminal:sys"),
        "smart" => Some("terminal:smart"),
        "clear" => Some("terminal:clear"),
        _ => None,
    }
}

/// Returns the static control tag for one of the built-in empty-chat prompt buttons (`0..4`).
#[inline]
pub const fn app_views_chat_prompt_tag(index: usize) -> Option<&'static str> {
    match index {
        0 => Some("chat:prompt:0"),
        1 => Some("chat:prompt:1"),
        2 => Some("chat:prompt:2"),
        3 => Some("chat:prompt:3"),
        _ => None,
    }
}
