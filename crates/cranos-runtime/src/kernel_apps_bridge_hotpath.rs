#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers for CranOS bare-metal kernel app bridges:
//! CranDesk viewer/lobby formatting, non-blocking network task JSON & NTP formatting,
//! Kiwix/search cooperative tool status & archive selection, Cranpose host services
//! pixel swizzling & preferences JSON streaming, USB sticks JSON streaming, and link helpers.

use alloc::collections::BTreeMap;
use alloc::string::String;
use core::fmt::Write as _;

use crate::desktop_services_hotpath::find_ascii_ci_pos;
use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict, push_u64_dec};
use crate::ui_frame_hotpath::write_ipv4_into;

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
fn push_opt_json_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_ipv4(out: &mut String, ip: [u8; 4]) {
    push_u64_dec(out, u64::from(ip[0]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[1]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[2]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[3]));
}

#[inline]
fn push_2digits(out: &mut String, val: u8) {
    if val < 100 {
        let buf = [b'0' + (val / 10), b'0' + (val % 10)];
        if let Ok(s) = core::str::from_utf8(&buf) {
            out.push_str(s);
        }
    } else {
        push_u64_dec(out, u64::from(val));
    }
}

#[inline]
fn push_counted(out: &mut String, count: usize, singular: &str, plural: &str) {
    push_u64_dec(out, count as u64);
    out.push(' ');
    out.push_str(if count == 1 { singular } else { plural });
}

/// Converts a BGRX8 pixel buffer to opaque RGBA8 in place using 16-byte (4-pixel) fixed-size
/// chunks with zero bounds checks and zero heap allocations.
pub fn swizzle_bgrx_to_rgba_in_place(pixels: &mut [u8]) {
    let (quads, tail) = pixels.as_chunks_mut::<16>();
    for q in quads {
        q.swap(0, 2);
        q[3] = 0xFF;

        q.swap(4, 6);
        q[7] = 0xFF;

        q.swap(8, 10);
        q[11] = 0xFF;

        q.swap(12, 14);
        q[15] = 0xFF;
    }
    let (rem_px, _) = tail.as_chunks_mut::<4>();
    for px in rem_px {
        px.swap(0, 2);
        px[3] = 0xFF;
    }
}

/// Sets every alpha byte in an RGBX8 pixel buffer to `0xFF` in place using 16-byte (4-pixel)
/// fixed-size chunks with zero bounds checks and zero heap allocations.
pub fn set_rgbx_alpha_opaque_in_place(pixels: &mut [u8]) {
    let (quads, tail) = pixels.as_chunks_mut::<16>();
    for q in quads {
        q[3] = 0xFF;
        q[7] = 0xFF;
        q[11] = 0xFF;
        q[15] = 0xFF;
    }
    let (rem_px, _) = tail.as_chunks_mut::<4>();
    for px in rem_px {
        px[3] = 0xFF;
    }
}

/// Streams a `BTreeMap<String, String>` as compact RFC 8259 JSON directly into `out`,
/// producing byte-for-byte identical output to `serde_json::to_vec` without serializer overhead.
pub fn write_string_map_json_into(out: &mut String, entries: &BTreeMap<String, String>) {
    out.clear();
    out.push('{');
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, k);
        out.push(':');
        push_json_str(out, v);
    }
    out.push('}');
}

/// Formats a screenshot/recording filename (`"{prefix} YYYY-MM-DD at HH.MM.SS.{ext}"` or
/// `"{prefix}.{ext}"`) directly into `out` with zero heap allocations once `out` has capacity.
pub fn write_capture_filename_into(
    out: &mut String,
    prefix: &str,
    ext: &str,
    dt: Option<(i32, u8, u8, u8, u8, u8)>,
) {
    out.clear();
    out.push_str(prefix);
    if let Some((year, month, day, hour, minute, second)) = dt {
        out.push(' ');
        if (0..=9999).contains(&year) {
            let y = year as u32;
            let buf = [
                b'0' + (y / 1000) as u8,
                b'0' + ((y / 100) % 10) as u8,
                b'0' + ((y / 10) % 10) as u8,
                b'0' + (y % 10) as u8,
            ];
            if let Ok(s) = core::str::from_utf8(&buf) {
                out.push_str(s);
            }
        } else {
            let _ = write!(out, "{year:04}");
        }
        out.push('-');
        push_2digits(out, month);
        out.push('-');
        push_2digits(out, day);
        out.push_str(" at ");
        push_2digits(out, hour);
        out.push('.');
        push_2digits(out, minute);
        out.push('.');
        push_2digits(out, second);
    }
    out.push('.');
    out.push_str(ext);
}

/// Extracts and ASCII-lowercases the file extension of `file_name` into `out`, or writes
/// `fallback` if `file_name` contains no `'.'`.
pub fn write_lowercase_ext_into(out: &mut String, file_name: &str, fallback: &str) {
    out.clear();
    match file_name.rsplit_once('.') {
        Some((_, ext)) => {
            for ch in ext.chars() {
                out.push(ch.to_ascii_lowercase());
            }
        }
        None => out.push_str(fallback),
    }
}

/// Formats CranDesk viewer window detail (`"{host_name}  ({ip}:{port})"`) into `out`.
pub fn write_crandesk_detail_into(out: &mut String, host_name: &str, ip: [u8; 4], port: u16) {
    out.clear();
    out.push_str(host_name);
    out.push_str("  (");
    push_ipv4(out, ip);
    out.push(':');
    push_u64_dec(out, u64::from(port));
    out.push(')');
}

/// Formats CranDesk `"{host}:{port}"` detail text directly into `out`.
pub fn write_crandesk_host_port_into(out: &mut String, host: &str, port: u16) {
    out.clear();
    out.push_str(host);
    out.push(':');
    push_u64_dec(out, u64::from(port));
}

/// Formats the CranDesk viewer status HUD line
/// (`"{host_name}  •  {fw}x{fh}  •  {fps} fps  •  RTT {rtt}  •  Tiles"`) directly into `out`.
pub fn write_crandesk_hud_line_into(
    out: &mut String,
    host_name: &str,
    fw: u32,
    fh: u32,
    fps: u32,
    rtt_us: Option<u32>,
) {
    out.clear();
    out.push_str(host_name);
    out.push_str("  \u{2022}  ");
    push_u64_dec(out, u64::from(fw));
    out.push('x');
    push_u64_dec(out, u64::from(fh));
    out.push_str("  \u{2022}  ");
    push_u64_dec(out, u64::from(fps));
    out.push_str(" fps  \u{2022}  RTT ");
    match rtt_us {
        Some(us) => {
            let _ = write!(out, "{:.1} ms", us as f32 / 1000.0);
        }
        None => out.push_str("-- ms"),
    }
    out.push_str("  \u{2022}  Tiles");
}

/// Formats one CranDesk lobby peer row (`"[{badge}]  {name}  ({ip}:{port})"`) directly into `out`.
pub fn write_crandesk_peer_label_into(
    out: &mut String,
    badge: &str,
    name: &str,
    ip: [u8; 4],
    port: u16,
) {
    out.clear();
    out.push('[');
    out.push_str(badge);
    out.push_str("]  ");
    out.push_str(name);
    out.push_str("  (");
    push_ipv4(out, ip);
    out.push(':');
    push_u64_dec(out, u64::from(port));
    out.push(')');
}

/// Formats CranDesk lobby LAN subtitle (`"Direct LAN  •  {ip}:{port}  •  {answered} queries"`)
/// directly into `out`.
pub fn write_crandesk_lan_subtitle_into(out: &mut String, ip: &str, port: u16, answered: u64) {
    out.clear();
    out.push_str("Direct LAN  \u{2022}  ");
    out.push_str(ip);
    out.push(':');
    push_u64_dec(out, u64::from(port));
    out.push_str("  \u{2022}  ");
    push_u64_dec(out, answered);
    out.push_str(" queries");
}

/// Streams a strict-escaped JSON error envelope (`{"ok":false,"error":"..."}\n`) directly into
/// `out` with zero intermediate allocations.
pub fn write_json_error_strict_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":");
    push_json_str(out, err);
    out.push_str("}\n");
}

/// Streams a loose-escaped joined JSON error envelope (`{"ok":false,"error":"e1; e2"}\n`, matching
/// `tools::json_escape(&errors.join("; "))`) directly into `out` with zero intermediate buffers.
pub fn write_json_error_joined_loose_into(out: &mut String, errors: &[String]) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    for (i, err) in errors.iter().enumerate() {
        if i > 0 {
            out.push_str("; ");
        }
        push_json_escape_loose(out, err);
    }
    out.push_str("\"}\n");
}

/// Streams the `/web/fetch` JSON response (`{"ok":true,"status":...,"url":"...","content":"..."}\n`)
/// directly into `out`, eliminating intermediate multi-kilobyte escaped `String` copies.
pub fn write_web_fetch_json_into(out: &mut String, code: u16, final_url: &str, content: &str) {
    out.clear();
    out.push_str("{\"ok\":true,\"status\":");
    push_u64_dec(out, u64::from(code));
    out.push_str(",\"url\":");
    push_json_str(out, final_url);
    out.push_str(",\"content\":");
    push_json_str(out, content);
    out.push_str("}\n");
}

/// Formats an IPv4 NTP endpoint (`"a.b.c.d"` or `"a.b.c.d:port"`) directly into `out`.
pub fn write_ntp_endpoint_into(out: &mut String, ip: [u8; 4], port: u16, default_port: u16) {
    write_ipv4_into(out, ip);
    if port != default_port {
        out.push(':');
        push_u64_dec(out, u64::from(port));
    }
}

/// Formats a hostname NTP endpoint (`"host"` or `"host:port"`) directly into `out`.
pub fn write_ntp_host_into(out: &mut String, host: &str, port: u16, default_port: u16) {
    out.clear();
    out.push_str(host);
    if port != default_port {
        out.push(':');
        push_u64_dec(out, u64::from(port));
    }
}

/// Formats a Kiwix search completion status line (`"{hits} match(es) in {ms}.{d} ms ({used})"`)
/// directly into `out`.
pub fn write_kiwix_search_status_into(out: &mut String, hits: usize, us: u64, used: &str) {
    out.clear();
    push_counted(out, hits, "match", "matches");
    out.push_str(" in ");
    push_u64_dec(out, us / 1000);
    out.push('.');
    push_u64_dec(out, (us % 1000) / 100);
    out.push_str(" ms (");
    out.push_str(used);
    out.push(')');
}

/// Formats a Kiwix article load status line (`"{Back|Loaded} in {ms}.{d} ms ({total} chars)"`)
/// directly into `out`.
pub fn write_kiwix_open_status_into(out: &mut String, is_back: bool, us: u64, total_chars: usize) {
    out.clear();
    out.push_str(if is_back { "Back in " } else { "Loaded in " });
    push_u64_dec(out, us / 1000);
    out.push('.');
    push_u64_dec(out, (us % 1000) / 100);
    out.push_str(" ms (");
    push_u64_dec(out, total_chars as u64);
    out.push_str(" chars)");
}

/// Formats the Files search index completion status line
/// (`"Indexed {docs} files of {root} in {elapsed_ms} ms"`) directly into `out`.
pub fn write_search_indexed_status_into(
    out: &mut String,
    docs: usize,
    root: &str,
    elapsed_ms: u64,
) {
    out.clear();
    out.push_str("Indexed ");
    push_u64_dec(out, docs as u64);
    out.push_str(" files of ");
    out.push_str(root);
    out.push_str(" in ");
    push_u64_dec(out, elapsed_ms);
    out.push_str(" ms");
}

/// Selects the default Kiwix archive filename from an iterator without cloning the catalog or
/// allocating lowercase strings (prefers the first filename containing `"wikipedia_en_all"`
/// ASCII case-insensitively, else the first entry, else `"all"`).
pub fn select_default_kiwix_archive<'a>(mut filenames: impl Iterator<Item = &'a str>) -> &'a str {
    let mut first: Option<&'a str> = None;
    for name in filenames.by_ref() {
        if first.is_none() {
            first = Some(name);
        }
        if find_ascii_ci_pos(name.as_bytes(), b"wikipedia_en_all").is_some() {
            return name;
        }
    }
    first.unwrap_or("all")
}

/// Borrowed view of one USB stick row for zero-DOM `GET /sticks` JSON serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickStatusEntry<'a> {
    /// Volume name (e.g. `"usb1"`).
    pub vol: &'a str,
    /// Human-readable stick title.
    pub title: &'a str,
    /// Detected filesystem label, if registered.
    pub fs: Option<&'a str>,
    /// Partition size in MiB, if registered.
    pub mib: Option<u64>,
    /// Whether the stick's storage guest is open.
    pub open: bool,
    /// Whether ejection is currently in progress.
    pub ends: bool,
    /// Whether the storage guest is ready to serve files.
    pub ready: bool,
    /// Whether the storage guest reports read-write capability.
    pub rw: bool,
    /// Optional reason why the volume is unavailable.
    pub why: Option<&'a str>,
}

/// Streams the full `GET /sticks` JSON response (`{"sticks":[...]}`) directly into `out`
/// with zero intermediate `serde_json::Value` allocations.
pub fn write_sticks_status_json_into(out: &mut String, entries: &[StickStatusEntry<'_>]) {
    out.clear();
    out.push_str("{\"sticks\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"vol\":");
        push_json_str(out, e.vol);
        out.push_str(",\"title\":");
        push_json_str(out, e.title);
        out.push_str(",\"fs\":");
        push_opt_json_str(out, e.fs);
        out.push_str(",\"mib\":");
        match e.mib {
            Some(v) => push_u64_dec(out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"open\":");
        push_bool_json(out, e.open);
        out.push_str(",\"ends\":");
        push_bool_json(out, e.ends);
        out.push_str(",\"ready\":");
        push_bool_json(out, e.ready);
        out.push_str(",\"rw\":");
        push_bool_json(out, e.rw);
        out.push_str(",\"why\":");
        push_opt_json_str(out, e.why);
        out.push('}');
    }
    out.push_str("]}");
}

/// Formats the fallback redirect HTML path (`"open/link-{id}.html"`) directly into `out`.
pub fn write_link_page_rel_into(out: &mut String, id: u64) {
    out.clear();
    out.push_str("open/link-");
    push_u64_dec(out, id);
    out.push_str(".html");
}

/// Formats a link open failure notice (`"{program} did not open the address: {reason}"`)
/// directly into `out`.
pub fn write_link_open_error_into(out: &mut String, program: &str, reason: &str) {
    out.clear();
    out.push_str(program);
    out.push_str(" did not open the address: ");
    out.push_str(reason);
}
