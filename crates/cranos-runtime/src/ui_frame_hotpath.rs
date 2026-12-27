#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path formatters, path matchers, and geometry clip helpers for
//! the bare-metal CranOS desktop UI, Cranpose host, Files browser, Settings, and Compose runtime.

use alloc::borrow::Cow;
use alloc::string::String;

use crate::openai_sse::push_u64_dec;

/// Active language-model status shown in the menu bar status strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelActivityKind {
    /// Model weights are loading from disk into RAM/VRAM.
    Loading { done_bytes: u64, total_bytes: u64 },
    /// GPU inference paused temporarily for thermal headroom.
    Cooling,
    /// Prefilling prompt tokens for a tool-call response.
    ToolPrefill { done: usize, total: usize },
    /// Prefilling prompt tokens while cores are contended with active guests.
    ReadingBusy { done: usize, total: usize },
    /// Prefilling prompt tokens normally.
    Reading { done: usize, total: usize },
    /// Generating tokens while cores are contended with active guests.
    WritingBusy,
    /// Generating tokens with a measured rate in tenths of tokens per second.
    WritingRate { tok_per_sec_x10: u64 },
    /// Generating tokens without a rate sample yet.
    Writing,
}

/// Severity badge decoded from a hardware triage report line prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportMarkKind {
    /// `[CRITICAL]` line prefix.
    Problem,
    /// `[WARN]` line prefix.
    Warning,
    /// `[OK]` line prefix.
    Good,
}

/// Truncates `name` to at most `max_chars` Unicode scalar values into `out`, appending `'…'` when
/// `name` has at least `max_chars` scalar values (matching menu-bar title truncation semantics).
pub fn write_truncated_bar_title_into(out: &mut String, name: &str, max_chars: usize) {
    out.clear();
    if max_chars == 0 {
        out.push('…');
        return;
    }
    let mut chars = name.char_indices();
    for _ in 0..max_chars {
        if chars.next().is_none() {
            out.push_str(name);
            return;
        }
    }
    let end = chars.next().map_or(name.len(), |(idx, _)| idx);
    out.push_str(&name[..end]);
    out.push('…');
}

/// Writes `prefix` followed by the decimal representation of `value` into `out` without `fmt`.
#[inline]
pub fn write_prefixed_u64_into(out: &mut String, prefix: &str, value: u64) {
    out.clear();
    out.reserve(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(out, value);
}

/// Appends `prefix` followed by the decimal representation of `value` onto `out`.
#[inline]
pub fn push_prefixed_u64(out: &mut String, prefix: &str, value: u64) {
    out.push_str(prefix);
    push_u64_dec(out, value);
}

/// Appends a menu-bar model activity string directly onto `out` without clearing.
pub fn append_model_activity_into(out: &mut String, activity: ModelActivityKind) {
    match activity {
        ModelActivityKind::Loading {
            done_bytes,
            total_bytes,
        } => {
            let percent = done_bytes.saturating_mul(100) / total_bytes.max(1);
            out.reserve(30);
            out.push_str("Loading ");
            push_u64_dec(out, percent);
            out.push_str(" %");
        }
        ModelActivityKind::Cooling => out.push_str("Waiting for GPU to cool"),
        ModelActivityKind::ToolPrefill { done, total } => {
            out.reserve(46);
            out.push_str("Tool ");
            push_u64_dec(out, done as u64);
            out.push('/');
            push_u64_dec(out, total as u64);
        }
        ModelActivityKind::ReadingBusy { done, total } => {
            out.reserve(78);
            out.push_str("Reading ");
            push_u64_dec(out, done as u64);
            out.push('/');
            push_u64_dec(out, total as u64);
            out.push_str(" (busy cores, Esc to cancel)");
        }
        ModelActivityKind::Reading { done, total } => {
            out.reserve(50);
            out.push_str("Reading ");
            push_u64_dec(out, done as u64);
            out.push('/');
            push_u64_dec(out, total as u64);
        }
        ModelActivityKind::WritingBusy => {
            out.push_str("Writing (busy cores, Esc to cancel)");
        }
        ModelActivityKind::WritingRate { tok_per_sec_x10 } => {
            out.reserve(40);
            out.push_str("Writing, ");
            push_u64_dec(out, tok_per_sec_x10 / 10);
            out.push('.');
            push_u64_dec(out, tok_per_sec_x10 % 10);
            out.push_str(" tok/s");
        }
        ModelActivityKind::Writing => out.push_str("Writing"),
    }
}

/// Formats a menu-bar model activity string directly into `out` with zero intermediate allocations.
pub fn write_model_activity_into(out: &mut String, activity: ModelActivityKind) {
    out.clear();
    append_model_activity_into(out, activity);
}

/// Formats the keyboard status-bar accessibility name and value into reusable buffers.
///
/// Returns `false` when neither layout switching nor Caps Lock is active.
pub fn write_keyboard_pill_into(
    name_out: &mut String,
    value_out: &mut String,
    layout_name: &str,
    layout_short: &str,
    can_switch: bool,
    caps_lock: bool,
) -> bool {
    if !can_switch && !caps_lock {
        return false;
    }
    name_out.clear();
    name_out.push_str("Keyboard layout: ");
    name_out.push_str(layout_name);

    value_out.clear();
    if can_switch {
        value_out.push_str(layout_short);
        if caps_lock {
            value_out.push(' ');
            value_out.push_str("Caps");
        }
    } else {
        value_out.push_str("Caps");
    }
    true
}

/// Formats a percentage value as `"{pct} %"` directly into `out`.
#[inline]
pub fn write_percent_into(out: &mut String, pct: u64) {
    out.clear();
    push_u64_dec(out, pct);
    out.push_str(" %");
}

/// Returns a static 1-based workspace number string for the first 16 workspaces.
#[inline]
pub const fn workspace_number_str(ws: u8) -> Option<&'static str> {
    const NAMES: [&str; 16] = [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    ];
    let idx = ws as usize;
    if idx < NAMES.len() {
        Some(NAMES[idx])
    } else {
        None
    }
}

/// Writes the 1-based workspace label (`ws + 1`) into `out`.
#[inline]
pub fn write_workspace_label_into(out: &mut String, ws: u8) {
    out.clear();
    if let Some(s) = workspace_number_str(ws) {
        out.push_str(s);
    } else {
        push_u64_dec(out, u64::from(ws) + 1);
    }
}

/// Formats a guest window display name (`app_label` and `title`) into `out`.
pub fn write_guest_name_into(out: &mut String, app_label: &str, title: &str) {
    out.clear();
    if title.is_empty() || title.eq_ignore_ascii_case(app_label) {
        out.push_str(app_label);
    } else if app_label.is_empty() {
        out.push_str(title);
    } else {
        out.push_str(app_label);
        out.push_str(" — ");
        out.push_str(title);
    }
}

/// Appends the normalized canonical path for `path` directly onto `out` without clearing,
/// expanding short volume aliases (`/data`, `/esp`) and stick roots (`<stick>:/rest`) in-place
/// with zero intermediate heap allocations.
pub fn append_full_path_into(out: &mut String, path: &str, is_stick_fn: impl Fn(&str) -> bool) {
    if let Some((vol, rest)) = path.split_once(":/")
        && is_stick_fn(vol)
    {
        out.reserve(vol.len() + rest.len() + 2);
        out.push('/');
        out.push_str(vol);
        out.push('/');
        out.push_str(rest);
        return;
    }
    for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
        if let Some(rest) = path.strip_prefix(short)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            out.reserve(full.len() + rest.len());
            out.push_str(full);
            out.push_str(rest);
            return;
        }
    }
    out.push_str(path);
}

/// Writes the normalized canonical path for `path` into `out`, reusing `out`'s existing buffer
/// capacity with zero steady-state allocations even for `/data`, `/esp`, and stick aliases.
#[inline]
pub fn write_full_path_into(out: &mut String, path: &str, is_stick_fn: impl Fn(&str) -> bool) {
    out.clear();
    append_full_path_into(out, path, is_stick_fn);
}

/// Normalizes short volume aliases (`/data`, `/esp`) and stick roots (`<stick>:/rest`) without
/// allocating when `path` is already in canonical form.
pub fn full_path_cow<'a>(path: &'a str, is_stick_fn: impl Fn(&str) -> bool) -> Cow<'a, str> {
    if let Some((vol, rest)) = path.split_once(":/")
        && is_stick_fn(vol)
    {
        let mut out = String::with_capacity(vol.len() + rest.len() + 2);
        out.push('/');
        out.push_str(vol);
        out.push('/');
        out.push_str(rest);
        return Cow::Owned(out);
    }
    for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
        if let Some(rest) = path.strip_prefix(short)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            let mut out = String::with_capacity(full.len() + rest.len());
            out.push_str(full);
            out.push_str(rest);
            return Cow::Owned(out);
        }
    }
    Cow::Borrowed(path)
}

/// Zero-allocation check equivalent to comparing `"{base_dir}/{entry_name}"` (with trailing `/`
/// stripped from `base_dir`) against `target_path`.
#[inline]
pub fn path_matches_entry(base_dir: &str, entry_name: &str, target_path: &str) -> bool {
    let base = base_dir.trim_end_matches('/');
    target_path
        .strip_prefix(base)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|rest| rest == entry_name)
}

/// Zero-allocation check testing whether canonical `path` starts with directory prefix `root`
/// on a `/` boundary without allocating intermediate normalized strings.
pub fn normalized_path_starts_with_root(
    path: &str,
    root: &str,
    is_stick_fn: impl Fn(&str) -> bool,
) -> bool {
    let mut segs: [&[u8]; 4] = [&[], &[], &[], &[]];
    let mut seg_count = 0usize;

    if let Some((vol, rest)) = path.split_once(":/")
        && is_stick_fn(vol)
    {
        segs[0] = b"/";
        segs[1] = vol.as_bytes();
        segs[2] = b"/";
        segs[3] = rest.as_bytes();
        seg_count = 4;
    } else {
        let mut matched_alias = false;
        for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
            if let Some(rest) = path.strip_prefix(short)
                && (rest.is_empty() || rest.starts_with('/'))
            {
                segs[0] = full.as_bytes();
                segs[1] = rest.as_bytes();
                seg_count = 2;
                matched_alias = true;
                break;
            }
        }
        if !matched_alias {
            segs[0] = path.as_bytes();
            seg_count = 1;
        }
    }

    while seg_count > 0 {
        let s = segs[seg_count - 1];
        let mut end = s.len();
        while end > 0 && s[end - 1] == b'/' {
            end -= 1;
        }
        if end == 0 {
            seg_count -= 1;
        } else {
            segs[seg_count - 1] = &s[..end];
            break;
        }
    }

    let root_trimmed = root.trim_end_matches('/').as_bytes();
    if root_trimmed.is_empty() {
        let first_byte = segs[..seg_count]
            .iter()
            .find_map(|s| s.first().copied())
            .unwrap_or(b'/');
        return first_byte == b'/';
    }

    let mut pos = 0usize;
    let mut seg_idx = 0usize;
    let mut in_seg = 0usize;
    while pos < root_trimmed.len() {
        while seg_idx < seg_count && in_seg >= segs[seg_idx].len() {
            seg_idx += 1;
            in_seg = 0;
        }
        if seg_idx >= seg_count {
            return false;
        }
        let avail = &segs[seg_idx][in_seg..];
        let rem = &root_trimmed[pos..];
        let step = avail.len().min(rem.len());
        if avail[..step] != rem[..step] {
            return false;
        }
        pos += step;
        in_seg += step;
    }

    while seg_idx < seg_count && in_seg >= segs[seg_idx].len() {
        seg_idx += 1;
        in_seg = 0;
    }
    if seg_idx >= seg_count {
        true
    } else {
        segs[seg_idx][in_seg] == b'/'
    }
}

/// Formats a size in MiB as `"{mib} MB"` below 10 GiB or rounded `"{gb} GB"` at or above 10 GiB.
pub fn write_gigabytes_into(out: &mut String, mib: u64) {
    out.clear();
    if mib < 10 * 1024 {
        push_u64_dec(out, mib);
        out.push_str(" MB");
    } else {
        push_u64_dec(out, mib.saturating_add(512) / 1024);
        out.push_str(" GB");
    }
}

/// Formats `"{physical} cores, {logical} threads"` directly into `out`.
pub fn write_cores_summary_into(out: &mut String, physical: usize, logical: usize) {
    out.clear();
    push_u64_dec(out, physical as u64);
    out.push_str(" cores, ");
    push_u64_dec(out, logical as u64);
    out.push_str(" threads");
}

/// Appends an IPv4 address (`a.b.c.d`) directly onto `out` without clearing using a 15-byte stack buffer.
pub fn append_ipv4_into(out: &mut String, addr: [u8; 4]) {
    let mut buf = [0u8; 15];
    let mut pos = 0usize;
    for (i, &octet) in addr.iter().enumerate() {
        if i > 0 {
            buf[pos] = b'.';
            pos += 1;
        }
        if octet >= 100 {
            buf[pos] = b'0' + (octet / 100);
            buf[pos + 1] = b'0' + ((octet / 10) % 10);
            buf[pos + 2] = b'0' + (octet % 10);
            pos += 3;
        } else if octet >= 10 {
            buf[pos] = b'0' + (octet / 10);
            buf[pos + 1] = b'0' + (octet % 10);
            pos += 2;
        } else {
            buf[pos] = b'0' + octet;
            pos += 1;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[..pos]) {
        out.push_str(s);
    }
}

/// Formats an IPv4 address (`a.b.c.d`) directly into `out`.
#[inline]
pub fn write_ipv4_into(out: &mut String, addr: [u8; 4]) {
    out.clear();
    append_ipv4_into(out, addr);
}

/// Appends a lowercase colon-separated MAC address (`aa:bb:cc:dd:ee:ff`) directly onto `out` without clearing.
pub fn append_mac_lower_into(out: &mut String, mac: [u8; 6]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 17];
    for (i, &b) in mac.iter().enumerate() {
        let base = i * 3;
        buf[base] = HEX[(b >> 4) as usize];
        buf[base + 1] = HEX[(b & 0x0F) as usize];
        if i < 5 {
            buf[base + 2] = b':';
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Formats a lowercase colon-separated MAC address (`aa:bb:cc:dd:ee:ff`) directly into `out`.
#[inline]
pub fn write_mac_lower_into(out: &mut String, mac: [u8; 6]) {
    out.clear();
    append_mac_lower_into(out, mac);
}

/// Appends a display resolution and refresh mode (`"1920 x 1080, 60 Hz"` with optional mode count
/// or `" (best)"` suffix) directly onto `out` without clearing.
pub fn append_display_mode_into(
    out: &mut String,
    width: u32,
    height: u32,
    hz: u32,
    mode_count: Option<usize>,
    preferred: bool,
) {
    out.reserve(56);
    push_u64_dec(out, u64::from(width));
    out.push_str(" x ");
    push_u64_dec(out, u64::from(height));
    out.push_str(", ");
    push_u64_dec(out, u64::from(hz));
    out.push_str(" Hz");
    if let Some(count) = mode_count {
        out.push_str(", ");
        push_u64_dec(out, count as u64);
        out.push_str(" modes");
    }
    if preferred {
        out.push_str(" (best)");
    }
}

/// Formats a display resolution and refresh mode (`"1920 x 1080, 60 Hz"` with optional mode count
/// or `" (best)"` suffix) directly into `out`.
#[inline]
pub fn write_display_mode_into(
    out: &mut String,
    width: u32,
    height: u32,
    hz: u32,
    mode_count: Option<usize>,
    preferred: bool,
) {
    out.clear();
    append_display_mode_into(out, width, height, hz, mode_count, preferred);
}

/// Appends the diagnostics `Drawing` telemetry line directly onto `out` without clearing.
#[allow(clippy::too_many_arguments)]
pub fn append_drawing_stats_into(
    out: &mut String,
    mode: &str,
    last_us: u64,
    avg_us: u64,
    gpu_blits: u64,
    cpu_blits: u64,
    total_bytes: u64,
) {
    out.reserve(mode.len() + 128);
    out.push_str(mode);
    out.push_str(", last ");
    push_u64_dec(out, last_us);
    out.push_str(" us, mean ");
    push_u64_dec(out, avg_us);
    out.push_str(" us, ");
    push_u64_dec(out, gpu_blits);
    out.push_str(" copies by the GPU and ");
    push_u64_dec(out, cpu_blits);
    out.push_str(" by the processor, ");
    push_u64_dec(out, total_bytes >> 20);
    out.push_str(" MiB");
}

/// Formats the diagnostics `Drawing` telemetry line directly into `out`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn write_drawing_stats_into(
    out: &mut String,
    mode: &str,
    last_us: u64,
    avg_us: u64,
    gpu_blits: u64,
    cpu_blits: u64,
    total_bytes: u64,
) {
    out.clear();
    append_drawing_stats_into(
        out,
        mode,
        last_us,
        avg_us,
        gpu_blits,
        cpu_blits,
        total_bytes,
    );
}

/// Parses a triage report severity prefix (`[CRITICAL]`, `[WARN]`, `[OK]`), returning its kind,
/// display label, and the byte offset of the trimmed message inside `line`.
pub fn report_line_mark(line: &str) -> Option<(ReportMarkKind, &'static str, usize)> {
    let body = line.trim_start();
    let (kind, label, rest) = if let Some(rest) = body.strip_prefix("[CRITICAL]") {
        (ReportMarkKind::Problem, "Problem", rest)
    } else if let Some(rest) = body.strip_prefix("[WARN]") {
        (ReportMarkKind::Warning, "Warning", rest)
    } else {
        let rest = body.strip_prefix("[OK]")?;
        (ReportMarkKind::Good, "Good", rest)
    };
    let trimmed = rest.trim_start();
    let offset = trimmed.as_ptr() as usize - line.as_ptr() as usize;
    Some((kind, label, offset))
}

/// Clips a control bounding box `(bx, by, bw, bh)` against `clip = (x0, y0, x1, y1)`.
///
/// Returns `None` when the clipped rectangle has zero or negative width or height, allowing callers
/// to skip offscreen control string allocations.
#[inline]
pub fn clip_control_rect(
    bx: f32,
    by: f32,
    bw: f32,
    bh: f32,
    clip: (f32, f32, f32, f32),
) -> Option<(f32, f32, f32, f32)> {
    let x0 = bx.max(clip.0);
    let y0 = by.max(clip.1);
    let x1 = (bx + bw).min(clip.2);
    let y1 = (by + bh).min(clip.3);
    if x1 > x0 && y1 > y0 {
        Some((x0, y0, x1, y1))
    } else {
        None
    }
}

/// Formats a positional Compose runtime auto-key (`"{prefix}/{kind}#{seq}"` or `"{kind}#{seq}"`)
/// directly into `out` without intermediate `join("/")` or formatting allocations.
pub fn write_scoped_auto_key_into(out: &mut String, prefix: &[String], kind: &str, seq: u32) {
    out.clear();
    let prefix_bytes: usize = prefix.iter().map(|s| s.len() + 1).sum();
    out.reserve(prefix_bytes + kind.len() + 12);
    for seg in prefix {
        out.push_str(seg);
        out.push('/');
    }
    out.push_str(kind);
    out.push('#');
    push_u64_dec(out, u64::from(seq));
}

/// Formats an explicit Compose runtime scoped key (`"{prefix}/{raw}"` or `"{raw}"`) directly into
/// `out` without intermediate `join("/")` or formatting allocations.
pub fn write_scoped_key_into(out: &mut String, prefix: &[String], raw: &str) {
    out.clear();
    let prefix_bytes: usize = prefix.iter().map(|s| s.len() + 1).sum();
    out.reserve(prefix_bytes + raw.len());
    for seg in prefix {
        out.push_str(seg);
        out.push('/');
    }
    out.push_str(raw);
}
