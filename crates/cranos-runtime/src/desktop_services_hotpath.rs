#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers for CranOS desktop services:
//! dock/launcher tags, system tray & hotkey JSON streaming, clipboard & intent JSON streaming,
//! notice counters, and RAM search-index matching / in-place posting intersection.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::clipboard::{ClipboardHistory, ContainerClipboardGate};
use crate::hotkeys::HotkeyChord;
use crate::intent::{IntentBinding, IntentResolution, IntentTarget, IntentVerb, MediaType};
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::system_tray::{
    DecorationRegistry, DesktopOwner, HotkeyConflictDiagnostic, HotkeyConflictSource,
    HotkeySnapshotEntry, MAX_GLOBAL_TRAY_ITEMS, MAX_TRAY_ITEMS_PER_OWNER, MAX_TRAY_MENU_ENTRIES,
    MAX_TRAY_SUBMENU_DEPTH, SystemTrayRegistry, TrayIcon, TrayInvocation, TrayMenuEntry,
};

const SKIP_INDEX_EXTS: &[&str] = &[
    ".gguf", ".bin", ".efi", ".iso", ".img", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
    ".mp4", ".mkv", ".mp3", ".wav", ".ogg", ".zip", ".tar", ".gz", ".zst", ".xz", ".7z", ".rlib",
    ".rmeta", ".so", ".dll", ".exe", ".o", ".a", ".pdf", ".ttf", ".otf", ".woff", ".woff2",
    ".class", ".pyc", ".lock",
];

#[inline]
fn push_bool_json(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_strict(out, s);
    out.push('"');
}

#[inline]
fn push_json_trusted_ascii(out: &mut String, s: &str) {
    out.push('"');
    out.push_str(s);
    out.push('"');
}

#[inline]
fn push_opt_json_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_opt_json_trusted_ascii(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_trusted_ascii(out, v),
        None => out.push_str("null"),
    }
}

/// Appends a common-guest dock tag (`"guest:{surface}"` or `"guest:{surface}:{launch}"`) directly
/// into `out` without clearing existing content.
pub fn push_guest_tag_into(out: &mut String, surface: u64, launch: Option<u64>) {
    out.push_str("guest:");
    push_u64_dec(out, surface);
    if let Some(launch_id) = launch {
        out.push(':');
        push_u64_dec(out, launch_id);
    }
}

/// Formats a common-guest dock tag (`"guest:{surface}"` or `"guest:{surface}:{launch}"`) directly
/// into `out` without intermediate allocations.
pub fn write_guest_tag_into(out: &mut String, surface: u64, launch: Option<u64>) {
    out.clear();
    push_guest_tag_into(out, surface, launch);
}

/// Formats `prefix` followed by `suffix` directly into `out`.
#[inline]
pub fn write_prefixed_tag_str_into(out: &mut String, prefix: &str, suffix: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(suffix);
}

/// Formats dock overflow button label (`"{hidden} more"`) and badge (`"+{hidden}"`) into reusable
/// buffers with zero `fmt::Arguments` overhead.
pub fn write_dock_more_labels_into(name_out: &mut String, badge_out: &mut String, hidden: usize) {
    name_out.clear();
    push_u64_dec(name_out, hidden as u64);
    name_out.push_str(" more");

    badge_out.clear();
    badge_out.push('+');
    push_u64_dec(badge_out, hidden as u64);
}

/// Formats a launcher Linux container detail string (`"Linux app, {gpu}, {state}"`) into `out`.
pub fn write_container_launcher_detail_into(out: &mut String, gpu: &str, state: &str) {
    out.clear();
    out.push_str("Linux app, ");
    out.push_str(gpu);
    out.push_str(", ");
    out.push_str(state);
}

/// Formats the unseen notification count for the menu bar (`""` when zero, decimal otherwise).
#[inline]
pub fn write_unseen_count_into(out: &mut String, unseen: usize) {
    out.clear();
    if unseen > 0 {
        push_u64_dec(out, unseen as u64);
    }
}

/// Formats a tray submenu action path (`"path:0.2.1"`) directly into `out` with zero intermediate
/// allocations.
pub fn write_path_action_id_into(out: &mut String, path: &[usize]) {
    out.clear();
    out.push_str("path:");
    for (i, &seg) in path.iter().enumerate() {
        if i > 0 {
            out.push('.');
        }
        push_u64_dec(out, seg as u64);
    }
}

/// Sanitizes an identifier into `out` (at most 64 ASCII `[A-Za-z0-9._:/-]`, substituting `'-'`,
/// or `fallback` when empty).
pub fn sanitize_tray_ident_into(out: &mut String, raw: &str, fallback: &str) {
    out.clear();
    for b in raw.bytes() {
        if out.len() >= 64 {
            break;
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/') {
            out.push(b as char);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        out.push_str(fallback);
    }
}

/// Sanitizes display text into `out`, stripping Unicode control characters and bounding to
/// `max_bytes` UTF-8 bytes, falling back to `fallback` when empty.
pub fn sanitize_tray_display_into(out: &mut String, raw: &str, fallback: &str, max_bytes: usize) {
    out.clear();
    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        let needed = ch.len_utf8();
        if out.len() + needed > max_bytes {
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        out.push_str(fallback);
    }
}

/// Zero-allocation ASCII case-insensitive suffix check.
#[inline]
pub fn ends_with_ascii_case_insensitive(haystack: &str, suffix: &str) -> bool {
    let hb = haystack.as_bytes();
    let sb = suffix.as_bytes();
    hb.len() >= sb.len() && hb[hb.len() - sb.len()..].eq_ignore_ascii_case(sb)
}

/// Returns `true` when `name` has a binary/archive/media extension skipped by the RAM text search
/// index, using zero heap allocations.
pub fn should_skip_index_extension(name: &str) -> bool {
    SKIP_INDEX_EXTS
        .iter()
        .any(|ext| ends_with_ascii_case_insensitive(name, ext))
}

/// Intersects two sorted ascending `u32` posting slices in place inside `acc` with zero heap
/// allocations.
pub fn intersect_sorted_u32_in_place(acc: &mut Vec<u32>, other: &[u32]) {
    let (mut i, mut j, mut write) = (0usize, 0usize, 0usize);
    while i < acc.len() && j < other.len() {
        let a = acc[i];
        let b = other[j];
        if a == b {
            acc[write] = a;
            write += 1;
            i += 1;
            j += 1;
        } else if a < b {
            i += 1;
        } else {
            j += 1;
        }
    }
    acc.truncate(write);
}

#[inline]
const fn ascii_ci_mask_and_target(b: u8) -> (u8, u8) {
    let lower = b.to_ascii_lowercase();
    let mask = if lower.is_ascii_lowercase() { 0x20 } else { 0 };
    (mask, lower)
}

/// Finds the first byte offset of `needle` inside `haystack` (ASCII case-insensitive) using a
/// branchless 16-byte chunked first+last byte filter that auto-vectorizes cleanly with zero
/// `unsafe` and zero heap allocations.
pub fn find_ascii_ci_pos(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > haystack.len() {
        return None;
    }
    let (m0, n0) = ascii_ci_mask_and_target(needle[0]);
    if nlen == 1 {
        let mut offset = 0usize;
        let (chunks, rem) = haystack.as_chunks::<16>();
        for chunk in chunks {
            let mut hit = 0u8;
            for &b in chunk {
                hit |= u8::from((b | m0) == n0);
            }
            if hit != 0 {
                for (k, &b) in chunk.iter().enumerate() {
                    if (b | m0) == n0 {
                        return Some(offset + k);
                    }
                }
            }
            offset += 16;
        }
        for (k, &b) in rem.iter().enumerate() {
            if (b | m0) == n0 {
                return Some(offset + k);
            }
        }
        return None;
    }

    let last_off = nlen - 1;
    let (ml, nl) = ascii_ci_mask_and_target(needle[last_off]);
    let limit = haystack.len() - nlen;
    let first_s = &haystack[..=limit];
    let last_s = &haystack[last_off..last_off + limit + 1];

    let mut offset = 0usize;
    let (f_chunks, f_rem) = first_s.as_chunks::<16>();
    let (l_chunks, l_rem) = last_s.as_chunks::<16>();
    for (fc, lc) in f_chunks.iter().zip(l_chunks.iter()) {
        let mut hit = 0u8;
        for (&fb, &lb) in fc.iter().zip(lc.iter()) {
            hit |= u8::from((fb | m0) == n0) & u8::from((lb | ml) == nl);
        }
        if hit != 0 {
            for (k, (&fb, &lb)) in fc.iter().zip(lc.iter()).enumerate() {
                if ((fb | m0) == n0) & ((lb | ml) == nl) {
                    let pos = offset + k;
                    if nlen == 2
                        || haystack[pos + 1..pos + last_off]
                            .eq_ignore_ascii_case(&needle[1..last_off])
                    {
                        return Some(pos);
                    }
                }
            }
        }
        offset += 16;
    }
    for (k, (&fb, &lb)) in f_rem.iter().zip(l_rem.iter()).enumerate() {
        if ((fb | m0) == n0) & ((lb | ml) == nl) {
            let pos = offset + k;
            if nlen == 2
                || haystack[pos + 1..pos + last_off].eq_ignore_ascii_case(&needle[1..last_off])
            {
                return Some(pos);
            }
        }
    }
    None
}

/// Finds the first line matching `needle` (ASCII case-insensitive) with zero heap allocations,
/// returning `(1_based_line, trimmed_line)`.
pub fn first_matching_line<'a>(text: &'a str, needle: &str) -> Option<(usize, &'a str)> {
    if needle.is_empty() {
        return text.lines().next().map(|l| (1, l.trim()));
    }
    let nb = needle.as_bytes();
    if !nb.iter().any(|&b| b == b'\n' || b == b'\r') {
        let tb = text.as_bytes();
        let pos = find_ascii_ci_pos(tb, nb)?;
        let before = &tb[..pos];
        let line_no = 1 + before.iter().filter(|&&b| b == b'\n').count();
        let line_start = before
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |idx| idx + 1);
        let mut line_end = tb[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(tb.len(), |rel| pos + rel);
        if line_end < tb.len() && line_end > line_start && tb[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        return Some((line_no, text[line_start..line_end].trim()));
    }
    for (i, line) in text.lines().enumerate() {
        if find_ascii_ci_pos(line.as_bytes(), nb).is_some() {
            return Some((i + 1, line.trim()));
        }
    }
    None
}

/// Finds the highest-matching line in `text` for exact `needle` or BM25 `terms` (ASCII
/// case-insensitive) with zero heap allocations, returning `(1_based_line, trimmed_line)`.
pub fn find_best_matching_line<'a>(
    text: &'a str,
    needle: &str,
    terms: &[String],
) -> (usize, &'a str) {
    if !needle.is_empty()
        && let Some(hit) = first_matching_line(text, needle)
    {
        return hit;
    }
    if terms.is_empty() {
        return (1, text.lines().next().unwrap_or("").trim());
    }
    let mut best_line = 1usize;
    let mut best_hits = 0usize;
    let mut best_text = "";
    for (i, line) in text.lines().enumerate() {
        let lb = line.as_bytes();
        let mut h = 0usize;
        for t in terms {
            if find_ascii_ci_pos(lb, t.as_bytes()).is_some() {
                h += 1;
            }
        }
        if h > best_hits {
            best_hits = h;
            best_line = i + 1;
            best_text = line.trim();
        }
    }
    if best_text.is_empty() {
        best_text = text.lines().next().unwrap_or("").trim();
    }
    (best_line, best_text)
}

/// Copies up to `max_chars` Unicode scalar values from `s` into `out` without extra allocations.
pub fn write_truncated_chars_into(out: &mut String, s: &str, max_chars: usize) {
    out.clear();
    if max_chars == 0 {
        return;
    }
    let end = s
        .char_indices()
        .nth(max_chars)
        .map_or(s.len(), |(idx, _)| idx);
    out.push_str(&s[..end]);
}

/// Writes the RAM search-index stats JSON response directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn write_search_stats_json_into(
    out: &mut String,
    root: &str,
    docs: usize,
    bytes: usize,
    trigrams: usize,
    terms: usize,
    skipped: usize,
    elapsed_ms: u64,
) {
    out.push_str("{\"ok\":true,\"root\":");
    push_json_str(out, root);
    out.push_str(",\"docs\":");
    push_u64_dec(out, docs as u64);
    out.push_str(",\"bytes\":");
    push_u64_dec(out, bytes as u64);
    out.push_str(",\"trigrams\":");
    push_u64_dec(out, trigrams as u64);
    out.push_str(",\"terms\":");
    push_u64_dec(out, terms as u64);
    out.push_str(",\"skipped\":");
    push_u64_dec(out, skipped as u64);
    out.push_str(",\"elapsed_ms\":");
    push_u64_dec(out, elapsed_ms);
    out.push_str("}\n");
}

/// Appends one ranked search hit JSON object directly into `out`.
pub fn write_search_hit_json_into(
    out: &mut String,
    path: &str,
    line: usize,
    score: f32,
    snippet: &str,
) {
    out.push_str("{\"path\":");
    push_json_str(out, path);
    out.push_str(",\"line\":");
    push_u64_dec(out, line as u64);
    out.push_str(",\"score\":");
    let _ = write!(out, "{score:.3}");
    out.push_str(",\"snippet\":");
    push_json_str(out, snippet);
    out.push('}');
}

/// Appends a `DesktopOwner`'s canonical `owner_key` directly into `out` with zero allocations.
pub fn write_owner_key_into(out: &mut String, owner: &DesktopOwner) {
    match owner {
        DesktopOwner::NativeRun { run_id, app_id } => {
            out.push_str("native:");
            push_u64_dec(out, run_id.0);
            out.push(':');
            out.push_str(app_id);
        }
        DesktopOwner::GuestSession {
            binding_id,
            launch_id,
            container_key,
            app_id,
        } => {
            out.push_str("guest:");
            push_u64_dec(out, *binding_id);
            out.push(':');
            push_u64_dec(out, u64::from(*launch_id));
            out.push(':');
            out.push_str(container_key);
            out.push(':');
            out.push_str(app_id);
        }
        DesktopOwner::HostService { service_id } => {
            out.push_str("service:");
            out.push_str(service_id);
        }
    }
}

fn push_owner_key_json(out: &mut String, owner: &DesktopOwner) {
    out.push('"');
    match owner {
        DesktopOwner::NativeRun { run_id, app_id } => {
            out.push_str("native:");
            push_u64_dec(out, run_id.0);
            out.push(':');
            push_json_escape_strict(out, app_id);
        }
        DesktopOwner::GuestSession {
            binding_id,
            launch_id,
            container_key,
            app_id,
        } => {
            out.push_str("guest:");
            push_u64_dec(out, *binding_id);
            out.push(':');
            push_u64_dec(out, u64::from(*launch_id));
            out.push(':');
            push_json_escape_strict(out, container_key);
            out.push(':');
            push_json_escape_strict(out, app_id);
        }
        DesktopOwner::HostService { service_id } => {
            out.push_str("service:");
            push_json_escape_strict(out, service_id);
        }
    }
    out.push('"');
}

/// Appends a human-readable `HotkeyChord` label (matching `HotkeyChord::display_label`) directly
/// into `out` with zero heap allocations.
pub fn write_hotkey_chord_display_into(out: &mut String, chord: &HotkeyChord) {
    let mut need_plus = false;
    for (held, label) in [
        (chord.mods.ctrl, "Ctrl"),
        (chord.mods.alt, "Alt"),
        (chord.mods.shift, "Shift"),
        (chord.mods.meta, "Super"),
    ] {
        if held {
            if need_plus {
                out.push('+');
            }
            out.push_str(label);
            need_plus = true;
        }
    }
    if need_plus {
        out.push('+');
    }
    match chord.key.as_str() {
        "printscreen" => out.push_str("PrintScreen"),
        "space" => out.push_str("Space"),
        "tab" => out.push_str("Tab"),
        "enter" => out.push_str("Enter"),
        "escape" => out.push_str("Esc"),
        "backspace" => out.push_str("Backspace"),
        "delete" => out.push_str("Delete"),
        "home" => out.push_str("Home"),
        "end" => out.push_str("End"),
        "pageup" => out.push_str("PgUp"),
        "pagedown" => out.push_str("PgDn"),
        "up" => out.push_str("Up"),
        "down" => out.push_str("Down"),
        "left" => out.push_str("Left"),
        "right" => out.push_str("Right"),
        other => {
            for ch in other.chars() {
                out.push(ch.to_ascii_uppercase());
            }
        }
    }
}

fn canonical_hotkey_wire_key(raw: &str) -> Option<&'static str> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("printscreen")
        || t.eq_ignore_ascii_case("prtscr")
        || t.eq_ignore_ascii_case("prtsc")
        || t.eq_ignore_ascii_case("sysrq")
    {
        Some("printscreen")
    } else if t.eq_ignore_ascii_case("space") || t == " " {
        Some("space")
    } else if t.eq_ignore_ascii_case("tab") {
        Some("tab")
    } else if t.eq_ignore_ascii_case("enter") || t.eq_ignore_ascii_case("return") {
        Some("enter")
    } else if t.eq_ignore_ascii_case("escape") || t.eq_ignore_ascii_case("esc") {
        Some("escape")
    } else if t.eq_ignore_ascii_case("backspace") {
        Some("backspace")
    } else if t.eq_ignore_ascii_case("delete") || t.eq_ignore_ascii_case("del") {
        Some("delete")
    } else if t.eq_ignore_ascii_case("home") {
        Some("home")
    } else if t.eq_ignore_ascii_case("end") {
        Some("end")
    } else if t.eq_ignore_ascii_case("pageup") || t.eq_ignore_ascii_case("pgup") {
        Some("pageup")
    } else if t.eq_ignore_ascii_case("pagedown") || t.eq_ignore_ascii_case("pgdn") {
        Some("pagedown")
    } else if t.eq_ignore_ascii_case("up") {
        Some("up")
    } else if t.eq_ignore_ascii_case("down") {
        Some("down")
    } else if t.eq_ignore_ascii_case("left") {
        Some("left")
    } else if t.eq_ignore_ascii_case("right") {
        Some("right")
    } else if t.eq_ignore_ascii_case("f1") {
        Some("f1")
    } else if t.eq_ignore_ascii_case("f2") {
        Some("f2")
    } else if t.eq_ignore_ascii_case("f3") {
        Some("f3")
    } else if t.eq_ignore_ascii_case("f4") {
        Some("f4")
    } else if t.eq_ignore_ascii_case("f5") {
        Some("f5")
    } else if t.eq_ignore_ascii_case("f6") {
        Some("f6")
    } else if t.eq_ignore_ascii_case("f7") {
        Some("f7")
    } else if t.eq_ignore_ascii_case("f8") {
        Some("f8")
    } else if t.eq_ignore_ascii_case("f9") {
        Some("f9")
    } else if t.eq_ignore_ascii_case("f10") {
        Some("f10")
    } else if t.eq_ignore_ascii_case("f11") {
        Some("f11")
    } else if t.eq_ignore_ascii_case("f12") {
        Some("f12")
    } else if t.eq_ignore_ascii_case("f13") {
        Some("f13")
    } else {
        None
    }
}

/// Appends the canonical wire encoding of `chord` (matching `HotkeyChord::encode().unwrap_or_default()`)
/// directly into `out` with zero heap allocations.
pub fn write_hotkey_chord_wire_into(out: &mut String, chord: &HotkeyChord) {
    let t = chord.key.trim();
    let single_char = if t.len() == 1 && t.as_bytes()[0].is_ascii_alphanumeric() {
        Some(t.as_bytes()[0].to_ascii_lowercase() as char)
    } else {
        None
    };
    let named = canonical_hotkey_wire_key(t);
    if single_char.is_none() && named.is_none() {
        return;
    }
    let mut need_plus = false;
    for (held, label) in [
        (chord.mods.ctrl, "ctrl"),
        (chord.mods.alt, "alt"),
        (chord.mods.shift, "shift"),
        (chord.mods.meta, "meta"),
    ] {
        if held {
            if need_plus {
                out.push('+');
            }
            out.push_str(label);
            need_plus = true;
        }
    }
    if need_plus {
        out.push('+');
    }
    if let Some(s) = named {
        out.push_str(s);
    } else if let Some(ch) = single_char {
        out.push(ch);
    }
}

/// Appends one `TrayIcon` JSON object directly into `out`.
pub fn write_tray_icon_json_into(out: &mut String, icon: &TrayIcon) {
    match icon {
        TrayIcon::Named(name) => {
            out.push_str("{\"kind\":\"named\",\"name\":");
            push_json_str(out, name);
            out.push('}');
        }
        TrayIcon::Glyph(glyph) => {
            out.push_str("{\"kind\":\"glyph\",\"glyph\":");
            push_json_str(out, glyph);
            out.push('}');
        }
        TrayIcon::PixelHash {
            width,
            height,
            hash,
            template,
        } => {
            out.push_str("{\"kind\":\"pixel_hash\",\"width\":");
            push_u64_dec(out, u64::from(*width));
            out.push_str(",\"height\":");
            push_u64_dec(out, u64::from(*height));
            out.push_str(",\"hash\":");
            push_u64_dec(out, *hash);
            out.push_str(",\"template\":");
            push_bool_json(out, *template);
            out.push('}');
        }
    }
}

/// Appends one `TrayMenuEntry` JSON object directly into `out`.
pub fn write_tray_menu_entry_json_into(out: &mut String, entry: &TrayMenuEntry) {
    match entry {
        TrayMenuEntry::Action {
            action_id,
            label,
            shortcut_hint,
            enabled,
        } => {
            out.push_str("{\"kind\":\"action\",\"action_id\":");
            push_json_str(out, action_id);
            out.push_str(",\"label\":");
            push_json_str(out, label);
            out.push_str(",\"shortcut_hint\":");
            push_opt_json_str(out, shortcut_hint.as_deref());
            out.push_str(",\"enabled\":");
            push_bool_json(out, *enabled);
            out.push('}');
        }
        TrayMenuEntry::Toggle {
            action_id,
            label,
            checked,
            enabled,
        } => {
            out.push_str("{\"kind\":\"toggle\",\"action_id\":");
            push_json_str(out, action_id);
            out.push_str(",\"label\":");
            push_json_str(out, label);
            out.push_str(",\"checked\":");
            push_bool_json(out, *checked);
            out.push_str(",\"enabled\":");
            push_bool_json(out, *enabled);
            out.push('}');
        }
        TrayMenuEntry::Separator => out.push_str("{\"kind\":\"separator\"}"),
        TrayMenuEntry::Submenu {
            label,
            enabled,
            entries,
        } => {
            out.push_str("{\"kind\":\"submenu\",\"label\":");
            push_json_str(out, label);
            out.push_str(",\"enabled\":");
            push_bool_json(out, *enabled);
            out.push_str(",\"entries\":[");
            for (i, child) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_tray_menu_entry_json_into(out, child);
            }
            out.push_str("]}");
        }
    }
}

/// Appends one `TrayInvocation` JSON object directly into `out`.
pub fn write_tray_invocation_json_into(out: &mut String, inv: &TrayInvocation) {
    out.push_str("{\"tray_id\":");
    push_u64_dec(out, inv.tray_id.0);
    out.push_str(",\"owner_key\":");
    push_owner_key_json(out, &inv.owner);
    out.push_str(",\"app_id\":");
    push_json_str(out, inv.owner.app_id());
    out.push_str(",\"is_guest\":");
    push_bool_json(out, inv.owner.is_guest());
    out.push_str(",\"item_key\":");
    push_json_str(out, &inv.item_key);
    out.push_str(",\"action_id\":");
    push_json_str(out, &inv.action_id);
    out.push_str(",\"is_primary\":");
    push_bool_json(out, inv.is_primary);
    out.push_str(",\"toggled_to\":");
    match inv.toggled_to {
        Some(v) => push_bool_json(out, v),
        None => out.push_str("null"),
    }
    out.push('}');
}

/// Streams the full `GET /desktop/tray` JSON response directly into `out` with zero intermediate
/// `serde_json::Value` allocations.
pub fn write_tray_status_json_into(
    out: &mut String,
    trays: &SystemTrayRegistry,
    decorations: &DecorationRegistry,
) {
    let policy = decorations.policy();
    out.push_str("{\"ok\":true,\"revision\":");
    push_u64_dec(out, trays.revision());
    out.push_str(",\"limits\":{\"per_owner\":");
    push_u64_dec(out, MAX_TRAY_ITEMS_PER_OWNER as u64);
    out.push_str(",\"global\":");
    push_u64_dec(out, MAX_GLOBAL_TRAY_ITEMS as u64);
    out.push_str(",\"menu_entries\":");
    push_u64_dec(out, MAX_TRAY_MENU_ENTRIES as u64);
    out.push_str(",\"submenu_depth\":");
    push_u64_dec(out, MAX_TRAY_SUBMENU_DEPTH as u64);
    out.push_str("},\"decoration_policy\":{\"allow_guest_csd\":");
    push_bool_json(out, policy.allow_guest_csd);
    out.push_str(",\"default_csd_when_capable\":");
    push_bool_json(out, policy.default_csd_when_capable);
    out.push_str("},\"items\":[");
    for (i, item) in trays.items().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"tray_id\":");
        push_u64_dec(out, item.id.0);
        out.push_str(",\"revision\":");
        push_u64_dec(out, item.revision);
        out.push_str(",\"owner_key\":");
        push_owner_key_json(out, &item.owner);
        out.push_str(",\"app_id\":");
        push_json_str(out, item.owner.app_id());
        out.push_str(",\"is_guest\":");
        push_bool_json(out, item.owner.is_guest());
        out.push_str(",\"item_key\":");
        push_json_str(out, &item.item_key);
        out.push_str(",\"icon\":");
        write_tray_icon_json_into(out, &item.icon);
        out.push_str(",\"tooltip\":");
        push_json_str(out, &item.tooltip);
        out.push_str(",\"badge\":");
        push_json_str(out, &item.badge);
        out.push_str(",\"status\":");
        push_json_trusted_ascii(out, item.status.as_str());
        out.push_str(",\"primary_action_id\":");
        push_opt_json_str(out, item.primary_action_id.as_deref());
        out.push_str(",\"menu\":[");
        for (mi, entry) in item.menu.iter().enumerate() {
            if mi > 0 {
                out.push(',');
            }
            write_tray_menu_entry_json_into(out, entry);
        }
        out.push_str("]}");
    }
    out.push_str("],\"decorations\":[");
    for (i, d) in decorations.entries().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"window_id\":");
        push_u64_dec(out, d.window_id.0);
        out.push_str(",\"owner_key\":");
        push_owner_key_json(out, &d.owner);
        out.push_str(",\"app_id\":");
        push_json_str(out, d.owner.app_id());
        out.push_str(",\"is_guest\":");
        push_bool_json(out, d.owner.is_guest());
        out.push_str(",\"title\":");
        push_json_str(out, &d.title);
        out.push_str(",\"mode\":");
        push_json_trusted_ascii(out, d.negotiated.mode.as_str());
        out.push_str(",\"preference\":");
        push_json_trusted_ascii(out, d.capabilities.preference.as_str());
        out.push_str(",\"draw_os_titlebar\":");
        push_bool_json(out, d.negotiated.draw_os_titlebar);
        out.push_str(",\"os_boundary_indicator\":");
        push_bool_json(out, d.negotiated.os_boundary_indicator);
        out.push_str(",\"clipboard_control_available\":");
        push_bool_json(out, d.negotiated.clipboard_control_available);
        out.push_str(",\"emergency_close_affordance\":");
        push_bool_json(out, d.negotiated.emergency_close_affordance);
        out.push_str(",\"host_resize_affordance\":");
        push_bool_json(out, d.negotiated.host_resize_affordance);
        out.push_str(",\"host_drag_move_allowed\":");
        push_bool_json(out, d.negotiated.host_drag_move_allowed);
        out.push_str(",\"fallback_reason\":");
        push_opt_json_trusted_ascii(out, d.negotiated.fallback_reason.map(|r| r.as_str()));
        out.push('}');
    }
    out.push_str("],\"recent_invocations\":[");
    for (i, inv) in trays.recent_invocations().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_tray_invocation_json_into(out, inv);
    }
    out.push_str("]}\n");
}

/// Appends one `HotkeyConflictSource` JSON object directly into `out`.
pub fn write_hotkey_conflict_source_json_into(out: &mut String, src: &HotkeyConflictSource) {
    match src {
        HotkeyConflictSource::SystemBinding {
            binding_id,
            action_label,
        } => {
            out.push_str("{\"kind\":\"system\",\"binding_id\":");
            push_json_str(out, binding_id);
            out.push_str(",\"action_label\":");
            push_json_str(out, action_label);
            out.push('}');
        }
        HotkeyConflictSource::AppBinding {
            runtime_id,
            owner_key,
            binding_id,
        } => {
            out.push_str("{\"kind\":\"app\",\"runtime_id\":");
            push_u64_dec(out, runtime_id.0);
            out.push_str(",\"owner_key\":");
            push_json_str(out, owner_key);
            out.push_str(",\"binding_id\":");
            push_json_str(out, binding_id);
            out.push('}');
        }
    }
}

/// Streams the full `GET /desktop/hotkeys` JSON response directly into `out` with zero
/// intermediate `serde_json::Value` allocations.
pub fn write_hotkeys_json_into(
    out: &mut String,
    snapshot: &[HotkeySnapshotEntry],
    conflicts: &[HotkeyConflictDiagnostic],
    user_overrides_count: usize,
) {
    out.push_str("{\"ok\":true,\"hotkeys\":[");
    for (i, entry) in snapshot.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_trusted_ascii(out, entry.kind);
        out.push_str(",\"binding_id\":");
        push_json_str(out, &entry.binding_id);
        out.push_str(",\"owner_key\":");
        push_json_str(out, &entry.owner_key);
        out.push_str(",\"chord\":\"");
        write_hotkey_chord_display_into(out, &entry.chord);
        out.push_str("\",\"chord_wire\":\"");
        write_hotkey_chord_wire_into(out, &entry.chord);
        out.push_str("\",\"action\":");
        push_json_str(out, &entry.action);
        out.push_str(",\"intercept_in_guest\":");
        push_bool_json(out, entry.intercept_in_guest);
        out.push_str(",\"active\":");
        push_bool_json(out, entry.active);
        out.push_str(",\"security_reserved\":");
        push_bool_json(out, entry.security_reserved);
        out.push_str(",\"blocked_by\":");
        match entry.blocked_by.as_ref() {
            Some(src) => write_hotkey_conflict_source_json_into(out, src),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"conflicts\":[");
    for (i, c) in conflicts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"shadowed_kind\":");
        push_json_trusted_ascii(out, c.shadowed_kind);
        out.push_str(",\"shadowed_id\":");
        push_json_str(out, &c.shadowed_id);
        out.push_str(",\"shadowed_owner_key\":");
        push_opt_json_str(out, c.shadowed_owner_key.as_deref());
        out.push_str(",\"chord\":\"");
        write_hotkey_chord_display_into(out, &c.chord);
        out.push_str("\",\"winner\":");
        write_hotkey_conflict_source_json_into(out, &c.winner);
        out.push('}');
    }
    out.push_str("],\"user_overrides_count\":");
    push_u64_dec(out, user_overrides_count as u64);
    out.push_str("}\n");
}

/// Streams the full `GET /clipboard` JSON response directly into `out`, reusing `preview_scratch`
/// so steady-state serialization performs zero intermediate heap allocations.
pub fn write_clipboard_status_json_into(
    out: &mut String,
    preview_scratch: &mut String,
    history: &ClipboardHistory,
    containers: &[(u64, &str, &ContainerClipboardGate)],
) {
    let current_gen = history.current_generation();
    out.push_str("{\"current_gen\":");
    push_u64_dec(out, current_gen);
    out.push_str(",\"text\":");
    push_opt_json_str(out, history.current().and_then(|e| e.primary_text()));
    out.push_str(",\"entries\":[");
    for (i, e) in history.entries().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        e.write_preview(80, preview_scratch);
        out.push_str("{\"generation\":");
        push_u64_dec(out, e.generation);
        out.push_str(",\"source\":");
        push_json_str(out, &e.source);
        out.push_str(",\"preview\":");
        push_json_str(out, preview_scratch);
        out.push_str(",\"total_bytes\":");
        push_u64_dec(out, e.total_bytes() as u64);
        out.push_str(",\"offerings\":[");
        for (oi, o) in e.offerings.iter().enumerate() {
            if oi > 0 {
                out.push(',');
            }
            out.push_str("{\"mime\":");
            push_json_str(out, &o.mime);
            out.push_str(",\"bytes\":");
            push_u64_dec(out, o.data.len() as u64);
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("],\"containers\":[");
    for (i, &(surface, label, gate)) in containers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"surface\":");
        push_u64_dec(out, surface);
        out.push_str(",\"label\":");
        push_json_str(out, label);
        out.push_str(",\"policy\":");
        push_json_trusted_ascii(out, gate.policy.as_str());
        out.push_str(",\"approved_gen\":");
        push_u64_dec(out, gate.approved_gen);
        out.push_str(",\"delivered_gen\":");
        push_u64_dec(out, gate.last_delivered_gen);
        out.push_str(",\"needs_approval\":");
        push_bool_json(out, gate.needs_manual_approval(current_gen));
        out.push('}');
    }
    out.push_str("]}");
}

fn push_intent_target_json(out: &mut String, scratch: &mut String, target: &IntentTarget) {
    scratch.clear();
    if target.write_encoded(scratch).is_ok() {
        push_json_str(out, scratch);
    } else {
        out.push_str("\"\"");
    }
}

/// Streams the full `GET /intents` JSON response directly into `out`, reusing `target_scratch`
/// with zero intermediate `serde_json::Value` allocations.
pub fn write_intent_resolution_json_into(
    out: &mut String,
    target_scratch: &mut String,
    path: Option<&str>,
    resolution: Option<&IntentResolution>,
    bindings: &[IntentBinding],
) {
    out.push_str("{\"ok\":true");
    if let (Some(p), Some(res)) = (path, resolution) {
        out.push_str(",\"path\":");
        push_json_str(out, p);
        out.push_str(",\"media\":");
        push_json_trusted_ascii(out, res.media.mime());
        out.push_str(",\"category\":");
        push_json_trusted_ascii(out, res.media.category());
        out.push_str(",\"verb\":");
        push_json_trusted_ascii(out, res.verb.as_str());
        out.push_str(",\"default\":");
        push_intent_target_json(out, target_scratch, &res.default);
        out.push_str(",\"is_user_override\":");
        push_bool_json(out, res.is_user_override);
        out.push_str(",\"candidates\":[");
        for (i, c) in res.candidates.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"target\":");
            push_intent_target_json(out, target_scratch, &c.target);
            out.push_str(",\"label\":");
            push_json_str(out, &c.label);
            out.push_str(",\"detail\":");
            push_json_str(out, &c.detail);
            out.push_str(",\"fits\":");
            push_bool_json(out, c.fits);
            out.push_str(",\"is_default\":");
            push_bool_json(out, c.is_default);
            out.push_str(",\"is_user_override\":");
            push_bool_json(out, c.is_user_override);
            out.push('}');
        }
        out.push(']');
    }
    out.push_str(",\"bindings\":[");
    for (i, b) in bindings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"media\":");
        push_json_trusted_ascii(out, b.media.mime());
        out.push_str(",\"verb\":");
        push_json_trusted_ascii(out, b.verb.as_str());
        out.push_str(",\"target\":");
        push_intent_target_json(out, target_scratch, &b.target);
        out.push('}');
    }
    out.push_str("]}");
}

/// Streams the `POST /files/open` JSON response directly into `out` with zero intermediate
/// `serde_json::Value` allocations.
#[allow(clippy::too_many_arguments)]
pub fn write_intent_dispatch_json_into(
    out: &mut String,
    target_scratch: &mut String,
    path: &str,
    media: MediaType,
    verb: IntentVerb,
    target: &IntentTarget,
    detail: &str,
) {
    out.push_str("{\"ok\":true,\"path\":");
    push_json_str(out, path);
    out.push_str(",\"media\":");
    push_json_trusted_ascii(out, media.mime());
    out.push_str(",\"category\":");
    push_json_trusted_ascii(out, media.category());
    out.push_str(",\"verb\":");
    push_json_trusted_ascii(out, verb.as_str());
    out.push_str(",\"target\":");
    push_intent_target_json(out, target_scratch, target);
    out.push_str(",\"detail\":");
    push_json_str(out, detail);
    out.push('}');
}
