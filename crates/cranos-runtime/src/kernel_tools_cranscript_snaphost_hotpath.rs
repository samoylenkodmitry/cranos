#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path formatters, append-safe builders, and strict single-pass
//! JSON scanners for `tools.rs`, `cranscript.rs`, and `vm_snapshot_host.rs`.

use alloc::borrow::Cow;
use alloc::string::String;
use core::fmt::{self, Write as _};

use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::tools_script_mload_hotpath::write_calc_result_into;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const MAX_JSON_DEPTH: usize = 64;

#[inline]
fn ensure_spare(out: &mut String, extra: usize) {
    let rem = out.capacity().saturating_sub(out.len());
    if rem < extra {
        out.reserve(extra);
    }
}

/// Appends `val` formatted as lowercase `0x`-prefixed minimal hex (`{val:#x}`) without
/// clearing `out`.
#[inline]
pub fn push_u64_hex_lower_prefixed(out: &mut String, mut val: u64) {
    ensure_spare(out, 18);
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Appends `val` formatted as lowercase `0x`-prefixed 16-digit zero-padded hex (`{val:#018x}`)
/// without clearing `out`.
#[inline]
pub fn push_u64_hex_lower_018_prefixed(out: &mut String, mut val: u64) {
    ensure_spare(out, 18);
    let mut buf = [b'0'; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    let mut i = 18usize;
    while val > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_opt_usize_debug(out: &mut String, val: Option<usize>) {
    match val {
        Some(v) => {
            out.push_str("Some(");
            push_u64_dec(out, v as u64);
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

// ============================================================================
// Generic Append & Error Formatting Helpers
// ============================================================================

/// Appends `prefix` followed by `Display` formatting of `err` onto `out` without clearing it.
#[inline]
pub fn append_display_err_into<E: fmt::Display + ?Sized>(out: &mut String, prefix: &str, err: &E) {
    ensure_spare(out, prefix.len() + 32);
    out.push_str(prefix);
    let _ = write!(out, "{err}");
}

/// Writes `prefix` followed by `Display` formatting of `err` into `out` after clearing it.
#[inline]
pub fn write_display_err_into<E: fmt::Display + ?Sized>(out: &mut String, prefix: &str, err: &E) {
    out.clear();
    append_display_err_into(out, prefix, err);
}

/// Writes `prefix` followed by `s` directly into `out` after clearing it.
#[inline]
pub fn write_prefixed_str_into(out: &mut String, prefix: &str, s: &str) {
    out.clear();
    ensure_spare(out, prefix.len() + s.len());
    out.push_str(prefix);
    out.push_str(s);
}

/// Writes `"'{quoted}'{suffix}"` directly into `out` after clearing it.
#[inline]
pub fn write_quoted_suffix_err_into(out: &mut String, quoted: &str, suffix: &str) {
    out.clear();
    ensure_spare(out, 2 + quoted.len() + suffix.len());
    out.push('\'');
    out.push_str(quoted);
    out.push('\'');
    out.push_str(suffix);
}

/// Formats `body = "error: {err}"` and `display = "[tool {tool} -> error: {err}]"` formatting
/// `err` only once.
pub fn write_tool_bracket_err_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    tool: &str,
    err: &E,
) {
    const ERR_PREFIX: &str = "error: ";
    body.clear();
    ensure_spare(body, ERR_PREFIX.len() + 32);
    body.push_str(ERR_PREFIX);
    let _ = write!(body, "{err}");
    let err_str = &body[ERR_PREFIX.len()..];

    display.clear();
    ensure_spare(display, 18 + tool.len() + err_str.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push_str(" -> error: ");
    display.push_str(err_str);
    display.push(']');
}

/// Formats `body = "error: {err}"` and `display = "[tool {tool}({arg}) -> error: {err}]"`
/// formatting `err` only once.
pub fn write_tool_arg_bracket_err_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    tool: &str,
    arg: &str,
    err: &E,
) {
    const ERR_PREFIX: &str = "error: ";
    body.clear();
    ensure_spare(body, ERR_PREFIX.len() + 32);
    body.push_str(ERR_PREFIX);
    let _ = write!(body, "{err}");
    let err_str = &body[ERR_PREFIX.len()..];

    display.clear();
    ensure_spare(display, 20 + tool.len() + arg.len() + err_str.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push('(');
    display.push_str(arg);
    display.push_str(") -> error: ");
    display.push_str(err_str);
    display.push(']');
}

/// Formats `body = "error: {err}"` and `display = "[tool {tool}({arg}) -> error]"`.
pub fn write_tool_arg_status_err_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    tool: &str,
    arg: &str,
    err: &E,
) {
    write_display_err_into(body, "error: ", err);
    display.clear();
    ensure_spare(display, 18 + tool.len() + arg.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push('(');
    display.push_str(arg);
    display.push_str(") -> error]");
}

/// Formats `"[tool {tool}({arg}) -> ok ({byte_len}B)]"` directly into `display`.
#[inline]
pub fn write_tool_arg_ok_len_into(display: &mut String, tool: &str, arg: &str, byte_len: usize) {
    display.clear();
    ensure_spare(display, 32 + tool.len() + arg.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push('(');
    display.push_str(arg);
    display.push_str(") -> ok (");
    push_u64_dec(display, byte_len as u64);
    display.push_str("B)]");
}

/// Formats `"[tool {tool} -> {prefix}{n}{suffix}]"` or `"[tool {tool} -> {n}{suffix}]"` directly
/// into `display`.
#[inline]
pub fn write_tool_u64_suffix_into(
    display: &mut String,
    tool: &str,
    prefix: &str,
    n: u64,
    suffix: &str,
) {
    display.clear();
    ensure_spare(display, 32 + tool.len() + prefix.len() + suffix.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push_str(" -> ");
    display.push_str(prefix);
    push_u64_dec(display, n);
    display.push_str(suffix);
    display.push(']');
}

/// Formats `"[tool {tool}({arg}) -> {n}{suffix}]"` directly into `display`.
#[inline]
pub fn write_tool_arg_u64_suffix_into(
    display: &mut String,
    tool: &str,
    arg: &str,
    n: u64,
    suffix: &str,
) {
    display.clear();
    ensure_spare(display, 34 + tool.len() + arg.len() + suffix.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push('(');
    display.push_str(arg);
    display.push_str(") -> ");
    push_u64_dec(display, n);
    display.push_str(suffix);
    display.push(']');
}

/// Formats `"unknown action '{action}'"` directly into `out`.
#[inline]
pub fn write_unknown_action_err_into(out: &mut String, action: &str) {
    out.clear();
    ensure_spare(out, 17 + action.len());
    out.push_str("unknown action '");
    out.push_str(action);
    out.push('\'');
}

/// Formats `"[tool {tool}({path}) -> not found]"` and `"error: {subject_prefix}'{path}' not found in /ram"`.
#[inline]
pub fn write_ram_not_found_outcome_into(
    display: &mut String,
    body: &mut String,
    tool: &str,
    path: &str,
    subject_prefix: &str,
) {
    display.clear();
    ensure_spare(display, 22 + tool.len() + path.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push('(');
    display.push_str(path);
    display.push_str(") -> not found]");

    body.clear();
    ensure_spare(body, 26 + subject_prefix.len() + path.len());
    body.push_str("error: ");
    body.push_str(subject_prefix);
    body.push('\'');
    body.push_str(path);
    body.push_str("' not found in /ram");
}

// ============================================================================
// `vm_snapshot_host.rs` Zero-Fmt Error Builders
// ============================================================================

/// Formats `"out of 2 MiB frames while capturing snapshot '{name}' chunk {chunk_idx}"`.
#[inline]
pub fn write_snapshot_oom_capture_err_into(out: &mut String, name: &str, chunk_idx: usize) {
    out.clear();
    ensure_spare(out, 68 + name.len());
    out.push_str("out of 2 MiB frames while capturing snapshot '");
    out.push_str(name);
    out.push_str("' chunk ");
    push_u64_dec(out, chunk_idx as u64);
}

/// Formats `"snapshot chunk {chunk_idx} integrity check failed: {err}"`.
#[inline]
pub fn write_snapshot_chunk_integrity_err_into<E: fmt::Display + ?Sized>(
    out: &mut String,
    chunk_idx: usize,
    err: &E,
) {
    out.clear();
    ensure_spare(out, 64);
    out.push_str("snapshot chunk ");
    push_u64_dec(out, chunk_idx as u64);
    out.push_str(" integrity check failed: ");
    let _ = write!(out, "{err}");
}

/// Formats `"CRANDSK2 chunk {chunk_idx} out of bounds or invalid size {size}"`.
#[inline]
pub fn write_disk_chunk_bounds_err_into(out: &mut String, chunk_idx: usize, size: usize) {
    out.clear();
    ensure_spare(out, 72);
    out.push_str("CRANDSK2 chunk ");
    push_u64_dec(out, chunk_idx as u64);
    out.push_str(" out of bounds or invalid size ");
    push_u64_dec(out, size as u64);
}

/// Formats `"out of 2 MiB frames loading CRANDSK2 chunk {chunk_idx}"`.
#[inline]
pub fn write_disk_chunk_oom_err_into(out: &mut String, chunk_idx: usize) {
    out.clear();
    ensure_spare(out, 52);
    out.push_str("out of 2 MiB frames loading CRANDSK2 chunk ");
    push_u64_dec(out, chunk_idx as u64);
}

/// Formats `"failed to inject snapshot cookie at GPA {cookie_gpa:#x}"`.
#[inline]
pub fn write_cookie_inject_err_into(out: &mut String, cookie_gpa: u64) {
    out.clear();
    ensure_spare(out, 58);
    out.push_str("failed to inject snapshot cookie at GPA ");
    push_u64_hex_lower_prefixed(out, cookie_gpa);
}

// ============================================================================
// `cranscript.rs` Zero-Fmt Error Builders
// ============================================================================

/// Formats `"expected {want:?}, got {got:?}"` directly into a new `String` without `format!`
/// macro bloat inside `cranscript`.
pub fn format_parser_expected_err(want: &dyn fmt::Debug, got: &dyn fmt::Debug) -> String {
    let mut out = String::with_capacity(48);
    out.push_str("expected ");
    let _ = write!(out, "{want:?}");
    out.push_str(", got ");
    let _ = write!(out, "{got:?}");
    out
}

/// Formats `"method '.{name}()' requires host object support"` directly into `out`.
#[inline]
pub fn write_host_method_err_into(out: &mut String, name: &str) {
    out.clear();
    ensure_spare(out, 42 + name.len());
    out.push_str("method '.");
    out.push_str(name);
    out.push_str("()' requires host object support");
}

/// Formats `"field '.{name}' requires host object support"` directly into `out`.
#[inline]
pub fn write_host_field_err_into(out: &mut String, name: &str) {
    out.clear();
    ensure_spare(out, 40 + name.len());
    out.push_str("field '.");
    out.push_str(name);
    out.push_str("' requires host object support");
}

/// Formats CranScript's unknown-function error with built-in capability hint directly into `out`.
pub fn write_unknown_script_fn_err_into(out: &mut String, name: &str) {
    const SUFFIX: &str = "' (canvas: fb_begin,fb_present,clear,rect,grad_v,line,circle,fill_circle,tri,fill_tri,raycast,text,rgb,width,height; audio: audio_ready,audio_beep,audio_sfx,audio_chord,audio_drum,audio_play; io: key_poll,wait_key,mouse_x,mouse_y,mouse_btn,sleep_ms,now_ms; hw: temp_cpu,temp_gpu,cpu_mhz,fan_cpu,fan_gpu,gpu_bar0,mmio_read32,pci_read32,rdmsr,exec_x86)";
    out.clear();
    ensure_spare(out, 19 + name.len() + SUFFIX.len());
    out.push_str("unknown function '");
    out.push_str(name);
    out.push_str(SUFFIX);
}

// ============================================================================
// `tools.rs` Zero-Alloc Formatters & Outcome Writers
// ============================================================================

/// Formats `"[tool nvme_smart -> short|extended test nvme{ctrl}]"` directly into `display`.
#[inline]
pub fn write_nvme_selftest_display_into(display: &mut String, extended: bool, ctrl: usize) {
    display.clear();
    ensure_spare(display, 48);
    display.push_str("[tool nvme_smart -> ");
    display.push_str(if extended {
        "extended test nvme"
    } else {
        "short test nvme"
    });
    push_u64_dec(display, ctrl as u64);
    display.push(']');
}

/// Formats `"0 filename matches for '{pattern}' under {norm}"` directly into `out`.
#[inline]
pub fn write_grep_no_matches_into(out: &mut String, pattern: &str, norm: &str) {
    out.clear();
    ensure_spare(out, 32 + pattern.len() + norm.len());
    out.push_str("0 filename matches for '");
    out.push_str(pattern);
    out.push_str("' under ");
    out.push_str(norm);
}

/// Formats `grep_files` display line directly into `display`.
#[inline]
pub fn write_grep_hits_display_into(
    display: &mut String,
    by_name: bool,
    pattern: &str,
    norm: &str,
    count: usize,
) {
    display.clear();
    ensure_spare(display, 52 + pattern.len() + norm.len());
    display.push_str("[tool grep_files(");
    if by_name {
        display.push_str("name ");
    }
    display.push('\'');
    display.push_str(pattern);
    display.push_str("' in ");
    display.push_str(norm);
    display.push_str(") -> ");
    push_u64_dec(display, count as u64);
    display.push_str(if by_name { " hits]" } else { " lines]" });
}

/// Formats `net_diag(pcap)` summary directly into `out`.
pub fn write_net_pcap_summary_into(out: &mut String, count: usize, byte_len: usize, ms: u64) {
    out.clear();
    ensure_spare(out, 144);
    out.push_str("captured ");
    push_u64_dec(out, count as u64);
    out.push_str(" Ethernet frame(s) (");
    push_u64_dec(out, byte_len as u64);
    out.push_str(" B valid libpcap) in ");
    push_u64_dec(out, ms);
    out.push_str("ms; download binary via GET /capture.pcap?ms=");
    push_u64_dec(out, ms);
}

/// Formats `"[tool web_search('{query}') -> {hits} hits ({note})]"` directly into `display`.
#[inline]
pub fn write_web_search_display_into(display: &mut String, query: &str, hits: usize, note: &str) {
    display.clear();
    ensure_spare(display, 48 + query.len() + note.len());
    display.push_str("[tool web_search('");
    display.push_str(query);
    display.push_str("') -> ");
    push_u64_dec(display, hits as u64);
    display.push_str(" hits (");
    display.push_str(note);
    display.push_str(")]");
}

/// Formats `web_search` error display and body lines.
pub fn write_web_search_err_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    query: &str,
    err: &E,
) {
    const ERR_PREFIX: &str = "error: ";
    body.clear();
    ensure_spare(body, ERR_PREFIX.len() + 32);
    body.push_str(ERR_PREFIX);
    let _ = write!(body, "{err}");
    let err_str = &body[ERR_PREFIX.len()..];

    display.clear();
    ensure_spare(display, 32 + query.len() + err_str.len());
    display.push_str("[tool web_search('");
    display.push_str(query);
    display.push_str("') -> error: ");
    display.push_str(err_str);
    display.push(']');
}

/// Formats `web_fetch` success display and HTTP header+body text.
pub fn write_web_fetch_outcome_into(
    display: &mut String,
    out_body: &mut String,
    status: u16,
    final_url: &str,
    body: &str,
) {
    display.clear();
    ensure_spare(display, 56 + final_url.len());
    display.push_str("[tool web_fetch(");
    display.push_str(final_url);
    display.push_str(") -> HTTP ");
    push_u64_dec(display, u64::from(status));
    display.push_str(" (");
    push_u64_dec(display, body.len() as u64);
    display.push_str(" chars)]");

    out_body.clear();
    ensure_spare(out_body, 16 + final_url.len() + body.len());
    out_body.push_str("HTTP ");
    push_u64_dec(out_body, u64::from(status));
    out_body.push_str(" (");
    out_body.push_str(final_url);
    out_body.push_str(")\n\n");
    out_body.push_str(body);
}

/// Borrowed index build telemetry for zero-allocation `index_files` formatting.
#[derive(Clone, Copy, Debug)]
pub struct IndexFilesSummaryView<'a> {
    /// Number of indexed documents.
    pub docs: usize,
    /// Total indexed bytes.
    pub bytes: u64,
    /// Total indexed trigrams.
    pub trigrams: usize,
    /// Total indexed terms.
    pub terms: usize,
    /// Count of skipped files.
    pub skipped: usize,
    /// Root path string.
    pub root: &'a str,
    /// Elapsed build duration in milliseconds.
    pub elapsed_ms: u64,
}

/// Formats `index_files` display line and detailed summary directly into `display` and `summary`.
pub fn write_index_files_outcome_into(
    display: &mut String,
    summary: &mut String,
    v: &IndexFilesSummaryView<'_>,
) {
    summary.clear();
    ensure_spare(summary, 112 + v.root.len());
    summary.push_str("indexed ");
    push_u64_dec(summary, v.docs as u64);
    summary.push_str(" files (");
    push_u64_dec(summary, v.bytes / 1024);
    summary.push_str(" KiB, ");
    push_u64_dec(summary, v.trigrams as u64);
    summary.push_str(" trigrams, ");
    push_u64_dec(summary, v.terms as u64);
    summary.push_str(" terms, ");
    push_u64_dec(summary, v.skipped as u64);
    summary.push_str(" skipped) under ");
    summary.push_str(v.root);
    summary.push_str(" in ");
    push_u64_dec(summary, v.elapsed_ms);
    summary.push_str("ms");

    display.clear();
    ensure_spare(display, 48 + v.root.len());
    display.push_str("[tool index_files(");
    display.push_str(v.root);
    display.push_str(") -> ");
    push_u64_dec(display, v.docs as u64);
    display.push_str(" docs in ");
    push_u64_dec(display, v.elapsed_ms);
    display.push_str("ms]");
}

/// Formats `"[tool {tool}('{query}', {tag}) -> {hits} hits in {us}us]"` for `search_index` and
/// `zim_search`.
#[inline]
pub fn write_search_hits_display_into(
    display: &mut String,
    tool: &str,
    query: &str,
    tag: &str,
    hits: usize,
    us: u64,
) {
    display.clear();
    ensure_spare(display, 48 + tool.len() + query.len() + tag.len());
    display.push_str("[tool ");
    display.push_str(tool);
    display.push_str("('");
    display.push_str(query);
    display.push_str("', ");
    display.push_str(tag);
    display.push_str(") -> ");
    push_u64_dec(display, hits as u64);
    display.push_str(" hits in ");
    push_u64_dec(display, us);
    display.push_str("us]");
}

/// Formats `audio_play` melody success display and body directly into `display` and `body`.
pub fn write_audio_melody_outcome_into(
    display: &mut String,
    body: &mut String,
    notes: usize,
    ms: u64,
    hda_summary: &str,
) {
    display.clear();
    ensure_spare(display, 48);
    display.push_str("[tool audio_play -> ");
    push_u64_dec(display, notes as u64);
    display.push_str(" notes (");
    push_u64_dec(display, ms);
    display.push_str("ms)]");

    body.clear();
    ensure_spare(body, 64 + hda_summary.len());
    body.push_str("played ");
    push_u64_dec(body, notes as u64);
    body.push_str(" notes (");
    push_u64_dec(body, ms);
    body.push_str(" ms) over bare-metal Intel HDA (");
    body.push_str(hda_summary);
    body.push(')');
}

/// Formats `audio_play` single-tone success display and body directly into `display` and `body`.
pub fn write_audio_tone_outcome_into(
    display: &mut String,
    body: &mut String,
    hz: u32,
    dur_ms: u32,
    wave: &dyn fmt::Debug,
) {
    display.clear();
    ensure_spare(display, 56);
    display.push_str("[tool audio_play -> ");
    push_u64_dec(display, u64::from(hz));
    display.push_str("Hz ");
    push_u64_dec(display, u64::from(dur_ms));
    display.push_str("ms (");
    let _ = write!(display, "{wave:?}");
    display.push_str(")]");

    body.clear();
    ensure_spare(body, 64);
    body.push_str("played ");
    push_u64_dec(body, u64::from(hz));
    body.push_str(" Hz tone for ");
    push_u64_dec(body, u64::from(dur_ms));
    body.push_str(" ms over bare-metal Intel HDA");
}

/// Formats `"[tool pci_list(bdf={bdf}) -> ok|error]"` directly into `display`.
#[inline]
pub fn write_pci_bdf_display_into(display: &mut String, bdf: &str, ok: bool) {
    display.clear();
    ensure_spare(display, 32 + bdf.len());
    display.push_str("[tool pci_list(bdf=");
    display.push_str(bdf);
    display.push_str(") -> ");
    display.push_str(if ok { "ok]" } else { "error]" });
}

/// Formats `"[tool pci_list -> {shown}/{total} PCI devices]"` directly into `display`.
#[inline]
pub fn write_pci_list_display_into(display: &mut String, shown: usize, total: usize) {
    display.clear();
    ensure_spare(display, 52);
    display.push_str("[tool pci_list -> ");
    push_u64_dec(display, shown as u64);
    display.push('/');
    push_u64_dec(display, total as u64);
    display.push_str(" PCI devices]");
}

/// Formats `"[tool acpi_tables({sig}[{index}]) -> {byte_len}B]"` directly into `display`.
#[inline]
pub fn write_acpi_found_display_into(
    display: &mut String,
    sig: &str,
    index: usize,
    byte_len: usize,
) {
    display.clear();
    ensure_spare(display, 48 + sig.len());
    display.push_str("[tool acpi_tables(");
    display.push_str(sig);
    display.push('[');
    push_u64_dec(display, index as u64);
    display.push_str("]) -> ");
    push_u64_dec(display, byte_len as u64);
    display.push_str("B]");
}

/// Formats missing ACPI table display and body directly into `display` and `body`.
#[inline]
pub fn write_acpi_missing_into(display: &mut String, body: &mut String, sig: &str) {
    display.clear();
    ensure_spare(display, 32 + sig.len());
    display.push_str("[tool acpi_tables(");
    display.push_str(sig);
    display.push_str(") -> missing]");

    body.clear();
    ensure_spare(body, 48 + sig.len());
    body.push_str("ACPI table '");
    body.push_str(sig);
    body.push_str("' not found or checksum invalid.");
}

/// Formats `"[task {action} {id} -> ok]"` directly into `display`.
#[inline]
pub fn write_task_ok_display_into(display: &mut String, action: &str, id: &str) {
    display.clear();
    ensure_spare(display, 14 + action.len() + id.len());
    display.push_str("[task ");
    display.push_str(action);
    display.push(' ');
    display.push_str(id);
    display.push_str(" -> ok]");
}

/// Formats `"[task {action} -> error]"` directly into `display`.
#[inline]
pub fn write_task_err_display_into(display: &mut String, action: &str) {
    display.clear();
    ensure_spare(display, 16 + action.len());
    display.push_str("[task ");
    display.push_str(action);
    display.push_str(" -> error]");
}

/// Formats `calc` success `(result = "{expr} = {val}", display = "[tool calc({expr}) -> {val}]")`
/// without allocating a temporary `String` for the formatted scalar result.
pub fn write_calc_ok_outcome_into(result: &mut String, display: &mut String, expr: &str, val: f64) {
    write_calc_result_into(result, val);
    display.clear();
    ensure_spare(display, 18 + expr.len() + result.len());
    display.push_str("[tool calc(");
    display.push_str(expr);
    display.push_str(") -> ");
    let val_start = display.len();
    display.push_str(result);
    let val_end = display.len();
    display.push(']');

    let val_len = val_end - val_start;
    result.clear();
    ensure_spare(result, expr.len() + 3 + val_len);
    result.push_str(expr);
    result.push_str(" = ");
    result.push_str(&display[val_start..val_end]);
}

/// Formats `list_files` display summary directly into `display`.
#[inline]
pub fn write_list_files_display_into(
    display: &mut String,
    path: &str,
    total: usize,
    fs_label: Option<&str>,
) {
    display.clear();
    ensure_spare(
        display,
        42 + path.len() + fs_label.map_or(0, |l| 1 + l.len()),
    );
    display.push_str("[tool list_files(");
    display.push_str(path);
    display.push_str(") -> ");
    push_u64_dec(display, total as u64);
    if let Some(label) = fs_label {
        display.push(' ');
        display.push_str(label);
    }
    display.push_str(" entries]");
}

/// Formats `"error: {err} (path='{norm}', raw={raw_payload})"` directly into `body`.
#[inline]
pub fn write_list_files_raw_err_into(body: &mut String, err: &str, norm: &str, raw_payload: &str) {
    body.clear();
    ensure_spare(body, 28 + err.len() + norm.len() + raw_payload.len());
    body.push_str("error: ");
    body.push_str(err);
    body.push_str(" (path='");
    body.push_str(norm);
    body.push_str("', raw=");
    body.push_str(raw_payload);
    body.push(')');
}

/// Formats `read_file` line-count display tag directly into `display`.
#[inline]
pub fn write_read_file_lines_display_into(
    display: &mut String,
    path: &str,
    start_line: usize,
    lines: usize,
    fs_label: Option<&str>,
) {
    display.clear();
    ensure_spare(
        display,
        48 + path.len() + fs_label.map_or(0, |l| 1 + l.len()),
    );
    display.push_str("[tool read_file(");
    display.push_str(path);
    display.push_str(", L");
    push_u64_dec(display, start_line as u64);
    display.push_str(") -> ");
    push_u64_dec(display, lines as u64);
    if let Some(label) = fs_label {
        display.push(' ');
        display.push_str(label);
    }
    display.push_str(" lines]");
}

/// Formats `"[tool exec_sandbox(Ring-3) -> RAX={rax} ({rax:#x}) in {elapsed_ns}ns ({code_bytes}B)]"`.
pub fn write_exec_sandbox_ok_display_into(
    display: &mut String,
    rax: u64,
    elapsed_ns: u64,
    code_bytes: usize,
) {
    display.clear();
    ensure_spare(display, 96);
    display.push_str("[tool exec_sandbox(Ring-3) -> RAX=");
    push_u64_dec(display, rax);
    display.push_str(" (");
    push_u64_hex_lower_prefixed(display, rax);
    display.push_str(") in ");
    push_u64_dec(display, elapsed_ns);
    display.push_str("ns (");
    push_u64_dec(display, code_bytes as u64);
    display.push_str("B)]");
}

/// Formats trapped Ring-3 sandbox display tag directly into `display`.
pub fn write_exec_sandbox_trap_display_into(
    display: &mut String,
    vector_name: &str,
    code_offset: Option<usize>,
    cr2: u64,
) {
    display.clear();
    ensure_spare(display, 96 + vector_name.len());
    display.push_str("[tool exec_sandbox(Ring-3) -> TRAPPED ");
    display.push_str(vector_name);
    display.push_str(" offset=");
    push_opt_usize_debug(display, code_offset);
    display.push_str(" CR2=");
    push_u64_hex_lower_prefixed(display, cr2);
    display.push(']');
}

/// Formats `exec_x86` Ring-0 JIT success display and body directly into `display` and `body`.
pub fn write_exec_x86_ok_outcome_into(
    display: &mut String,
    body: &mut String,
    rax: u64,
    elapsed_ns: u64,
    code_bytes: usize,
) {
    display.clear();
    ensure_spare(display, 96);
    display.push_str("[tool exec_x86 -> RAX=");
    push_u64_dec(display, rax);
    display.push_str(" (");
    push_u64_hex_lower_prefixed(display, rax);
    display.push_str(") in ");
    push_u64_dec(display, elapsed_ns);
    display.push_str("ns (");
    push_u64_dec(display, code_bytes as u64);
    display.push_str("B)]");

    body.clear();
    ensure_spare(body, 96);
    body.push_str("ok: rax=");
    push_u64_dec(body, rax);
    body.push_str(" (");
    push_u64_hex_lower_018_prefixed(body, rax);
    body.push_str("); elapsed_ns=");
    push_u64_dec(body, elapsed_ns);
    body.push_str("; code_bytes=");
    push_u64_dec(body, code_bytes as u64);
}

/// Formats `register_tool` add/remove success display and body with zero intermediate
/// `persist_note` heap allocation.
pub fn write_register_tool_outcome_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    name: &str,
    removed: bool,
    persist: Result<usize, &E>,
    total_custom: usize,
) {
    display.clear();
    ensure_spare(display, 42 + name.len());
    display.push_str("[tool register_tool('");
    display.push_str(name);
    display.push_str("') -> ");
    display.push_str(if removed { "removed]" } else { "active]" });

    body.clear();
    ensure_spare(body, 128 + name.len());
    if removed {
        body.push_str("removed custom tool '");
        body.push_str(name);
        body.push_str("' (");
    } else {
        body.push_str("registered custom CranScript tool '");
        body.push_str(name);
        body.push_str("' (active immediately; ");
    }
    match persist {
        Ok(bytes) => {
            body.push_str("saved to /esp/CRANOS.DAT (");
            push_u64_dec(body, bytes as u64);
            body.push_str(" B)");
        }
        Err(e) => {
            body.push_str("session only: ");
            let _ = write!(body, "{e}");
        }
    }
    body.push_str("; total custom tools=");
    push_u64_dec(body, total_custom as u64);
    body.push(')');
}

/// Formats `register_tool` missing-tool outcome directly into `display` and `body`.
#[inline]
pub fn write_register_tool_not_found_into(display: &mut String, body: &mut String, name: &str) {
    display.clear();
    ensure_spare(display, 40 + name.len());
    display.push_str("[tool register_tool('");
    display.push_str(name);
    display.push_str("') -> not found]");

    body.clear();
    ensure_spare(body, 32 + name.len());
    body.push_str("error: custom tool '");
    body.push_str(name);
    body.push_str("' not found");
}

/// Formats `open_demo` display and body lines directly into `display` and `body`.
pub fn write_open_demo_outcome_into(
    display: &mut String,
    body: &mut String,
    label: &str,
    note: &str,
) {
    display.clear();
    ensure_spare(display, 32 + label.len() + note.len());
    display.push_str("[tool open_demo(");
    display.push_str(label);
    display.push_str(") -> queued");
    display.push_str(note);
    display.push(']');

    body.clear();
    ensure_spare(body, 88 + label.len() + note.len());
    body.push_str("Queued fullscreen Cranpose desktop-demo tab '");
    body.push_str(label);
    body.push('\'');
    body.push_str(note);
    body.push_str(" (press Esc or Shift+F10 to return).");
}

/// Borrowed slice metadata for zero-allocation `tool_result` formatting.
#[derive(Clone, Copy, Debug)]
pub struct ToolResultSliceView<'a> {
    /// Result handle id.
    pub id: u64,
    /// Original tool name.
    pub tool_name: &'a str,
    /// Starting char offset.
    pub offset: usize,
    /// Returned character count.
    pub returned_chars: usize,
    /// Total stored character count after truncation.
    pub total_chars: usize,
    /// Original character count before hub truncation.
    pub original_chars: usize,
    /// Whether the stored body was truncated.
    pub truncated: bool,
    /// Whether more chars follow `offset + returned_chars`.
    pub has_more: bool,
    /// Returned text slice.
    pub text: &'a str,
}

/// Formats `tool_result` display tag and formatted payload slice directly into `display` and
/// `body`.
pub fn write_tool_result_outcome_into(
    display: &mut String,
    body: &mut String,
    s: &ToolResultSliceView<'_>,
) {
    display.clear();
    ensure_spare(display, 72);
    display.push_str("[tool tool_result(#");
    push_u64_dec(display, s.id);
    display.push_str(", ");
    push_u64_dec(display, s.offset as u64);
    display.push_str("..");
    push_u64_dec(display, (s.offset + s.returned_chars) as u64);
    display.push('/');
    push_u64_dec(display, s.total_chars as u64);
    display.push_str(")]");

    body.clear();
    ensure_spare(body, 112 + s.tool_name.len() + s.text.len());
    body.push_str("id=");
    push_u64_dec(body, s.id);
    body.push_str(" tool=");
    body.push_str(s.tool_name);
    body.push_str(" offset=");
    push_u64_dec(body, s.offset as u64);
    body.push_str(" returned=");
    push_u64_dec(body, s.returned_chars as u64);
    body.push_str(" total=");
    push_u64_dec(body, s.total_chars as u64);
    body.push_str(" original=");
    push_u64_dec(body, s.original_chars as u64);
    body.push_str(" truncated=");
    body.push_str(if s.truncated { "true" } else { "false" });
    body.push_str(" has_more=");
    body.push_str(if s.has_more { "true" } else { "false" });
    body.push('\n');
    body.push_str(s.text);
}

/// Formats `tool_result` lookup error display and body lines.
pub fn write_tool_result_err_into<E: fmt::Display + ?Sized>(
    display: &mut String,
    body: &mut String,
    id: u64,
    err: &E,
) {
    const ERR_PREFIX: &str = "error: ";
    body.clear();
    ensure_spare(body, ERR_PREFIX.len() + 32);
    body.push_str(ERR_PREFIX);
    let _ = write!(body, "{err}");
    let err_str = &body[ERR_PREFIX.len()..];

    display.clear();
    ensure_spare(display, 44 + err_str.len());
    display.push_str("[tool tool_result(#");
    push_u64_dec(display, id);
    display.push_str(") -> ");
    display.push_str(err_str);
    display.push(']');
}

/// Formats unknown-tool display and body lines directly into `display` and `body`.
#[inline]
pub fn write_unknown_tool_outcome_into(display: &mut String, body: &mut String, name: &str) {
    display.clear();
    ensure_spare(display, 24 + name.len());
    display.push_str("[tool ");
    display.push_str(name);
    display.push_str(" -> unknown tool]");

    body.clear();
    ensure_spare(body, 24 + name.len());
    body.push_str("error: unknown tool '");
    body.push_str(name);
    body.push('\'');
}

/// Formats `write_file` success display and body lines directly into `display` and `body`.
pub fn write_write_file_ok_outcome_into(
    display: &mut String,
    body: &mut String,
    path: &str,
    byte_len: usize,
    append: bool,
) {
    display.clear();
    ensure_spare(display, 48 + path.len());
    display.push_str("[tool write_file(");
    display.push_str(path);
    display.push_str(") -> ");
    push_u64_dec(display, byte_len as u64);
    display.push_str(if append { " B total]" } else { " B written]" });

    body.clear();
    ensure_spare(body, 56 + path.len());
    body.push_str("wrote ");
    push_u64_dec(body, byte_len as u64);
    body.push_str(" bytes to /ram workspace ('");
    body.push_str(path);
    body.push_str("')");
}

/// Formats `dev` JSON error response directly into `display` and `body` without intermediate
/// `json_escape` `String` allocation.
pub fn write_dev_exec_err_outcome_into(
    display: &mut String,
    body: &mut String,
    op: &str,
    code: u16,
    err: &str,
) {
    display.clear();
    ensure_spare(display, 32 + op.len() + err.len());
    display.push_str("[tool dev(");
    display.push_str(op);
    display.push_str(") -> error ");
    push_u64_dec(display, u64::from(code));
    display.push_str(": ");
    display.push_str(err);
    display.push(']');

    body.clear();
    ensure_spare(body, 40 + err.len());
    body.push_str("{\"ok\":false,\"status\":");
    push_u64_dec(body, u64::from(code));
    body.push_str(",\"error\":\"");
    push_json_escape_loose(body, err);
    body.push_str("\"}");
}

/// Formats `"[rust_app {id} {state}]"` (`opened` / `rejected` / `compiling`) into `out`.
#[inline]
pub fn write_rust_app_tag_into(out: &mut String, id: u64, state: &str) {
    out.clear();
    ensure_spare(out, 32 + state.len());
    out.push_str("[rust_app ");
    push_u64_dec(out, id);
    out.push(' ');
    out.push_str(state);
    out.push(']');
}

/// Formats `"'{label}' shares its container with other applications. It cannot open a copy of a file."`.
#[inline]
pub fn write_shared_home_copied_err_into(out: &mut String, label: &str) {
    out.clear();
    ensure_spare(out, 80 + label.len());
    out.push('\'');
    out.push_str(label);
    out.push_str(
        "' shares its container with other applications. It cannot open a copy of a file.",
    );
}

/// Formats `"surface_id={surface}"` directly into `out`.
#[inline]
pub fn write_surface_id_only_into(out: &mut String, surface: u64) {
    out.clear();
    ensure_spare(out, 32);
    out.push_str("surface_id=");
    push_u64_dec(out, surface);
}

/// Formats `"focused surface_id={surface}"` directly into `out`.
#[inline]
pub fn write_focused_surface_into(out: &mut String, surface: u64) {
    out.clear();
    ensure_spare(out, 40);
    out.push_str("focused surface_id=");
    push_u64_dec(out, surface);
}

/// Formats `"app_id={app_id} surface_id={surface}"` directly into `out`.
#[inline]
pub fn write_app_surface_into(out: &mut String, app_id: u64, surface: u64) {
    out.clear();
    ensure_spare(out, 60);
    out.push_str("app_id=");
    push_u64_dec(out, app_id);
    out.push_str(" surface_id=");
    push_u64_dec(out, surface);
}

/// Formats `"session={session_id} queued [app_id={app_id} ]surface_id={surface_id}"` into `out`.
#[inline]
pub fn write_session_queued_into(
    out: &mut String,
    session_id: u64,
    app_id: Option<u64>,
    surface_id: u64,
) {
    out.clear();
    ensure_spare(out, 84);
    out.push_str("session=");
    push_u64_dec(out, session_id);
    out.push_str(" queued ");
    if let Some(aid) = app_id {
        out.push_str("app_id=");
        push_u64_dec(out, aid);
        out.push(' ');
    }
    out.push_str("surface_id=");
    push_u64_dec(out, surface_id);
}

/// Formats `"zygote_group={group} app_id={app_id} surface_id={surface_id}"` directly into `out`.
#[inline]
pub fn write_zygote_queued_into(out: &mut String, group: &str, app_id: u64, surface_id: u64) {
    out.clear();
    ensure_spare(out, 64 + group.len());
    out.push_str("zygote_group=");
    out.push_str(group);
    out.push_str(" app_id=");
    push_u64_dec(out, app_id);
    out.push_str(" surface_id=");
    push_u64_dec(out, surface_id);
}

/// Formats `"[vm_exec {id} {state}]"` (`pinned` / `unpinned` / `running` / `queued`) into `out`.
#[inline]
pub fn write_vm_exec_tag_into(out: &mut String, id: u64, state: &str) {
    out.clear();
    ensure_spare(out, 32 + state.len());
    out.push_str("[vm_exec ");
    push_u64_dec(out, id);
    out.push(' ');
    out.push_str(state);
    out.push(']');
}

/// Formats `"build_id={id} pinned outputs={count}"` directly into `out`.
#[inline]
pub fn write_vm_exec_pinned_body_into(out: &mut String, id: u64, count: usize) {
    out.clear();
    ensure_spare(out, 52);
    out.push_str("build_id=");
    push_u64_dec(out, id);
    out.push_str(" pinned outputs=");
    push_u64_dec(out, count as u64);
}

/// Formats `"build_id={id} unpinned"` directly into `out`.
#[inline]
pub fn write_vm_exec_unpinned_body_into(out: &mut String, id: u64) {
    out.clear();
    ensure_spare(out, 38);
    out.push_str("build_id=");
    push_u64_dec(out, id);
    out.push_str(" unpinned");
}

/// Formats `"build_id={id} running polls={polls} longest_us={longest_us}"` directly into `out`.
#[inline]
pub fn write_vm_exec_running_body_into(out: &mut String, id: u64, polls: u64, longest_us: u64) {
    out.clear();
    ensure_spare(out, 76);
    out.push_str("build_id=");
    push_u64_dec(out, id);
    out.push_str(" running polls=");
    push_u64_dec(out, polls);
    out.push_str(" longest_us=");
    push_u64_dec(out, longest_us);
}

/// Formats `"build_id={id} queued"` directly into `out`.
#[inline]
pub fn write_vm_exec_queued_body_into(out: &mut String, id: u64) {
    out.clear();
    ensure_spare(out, 36);
    out.push_str("build_id=");
    push_u64_dec(out, id);
    out.push_str(" queued");
}

/// Appends `" surface_id={surface_id}"` onto `out` without clearing existing bytes.
#[inline]
pub fn append_space_surface_id_into(out: &mut String, surface_id: u64) {
    ensure_spare(out, 32);
    out.push_str(" surface_id=");
    push_u64_dec(out, surface_id);
}

/// Formats `"error: build_id={build_id} {err}"` directly into `out`.
#[inline]
pub fn write_build_simple_err_into<E: fmt::Display + ?Sized>(
    out: &mut String,
    build_id: u64,
    err: &E,
) {
    out.clear();
    ensure_spare(out, 64);
    out.push_str("error: build_id=");
    push_u64_dec(out, build_id);
    out.push(' ');
    let _ = write!(out, "{err}");
}

/// Formats `"error: build_id={build_id} {label}: {err} arena_bytes_after={arena_bytes}"`.
#[inline]
pub fn write_build_ram_arena_err_into(
    out: &mut String,
    build_id: u64,
    label: &str,
    err: &str,
    arena_bytes: usize,
) {
    out.clear();
    ensure_spare(out, 64 + label.len() + err.len());
    out.push_str("error: build_id=");
    push_u64_dec(out, build_id);
    out.push(' ');
    out.push_str(label);
    out.push_str(": ");
    out.push_str(err);
    out.push_str(" arena_bytes_after=");
    push_u64_dec(out, arena_bytes as u64);
}

// ============================================================================
// Single-Pass Strict RFC 8259 JSON Object Scanners (Zero DOM Tree Allocation)
// ============================================================================

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

#[inline]
fn parse_hex4(bytes: &[u8], pos: &mut usize) -> Option<u16> {
    if *pos + 4 > bytes.len() {
        return None;
    }
    let h0 = hex_nibble(bytes[*pos])?;
    let h1 = hex_nibble(bytes[*pos + 1])?;
    let h2 = hex_nibble(bytes[*pos + 2])?;
    let h3 = hex_nibble(bytes[*pos + 3])?;
    *pos += 4;
    Some((h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
}

#[inline]
fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\n' | b'\r' | b'\t') {
        *pos += 1;
    }
}

fn parse_strict_json_string(
    input: &str,
    bytes: &[u8],
    pos: &mut usize,
    mut out: Option<&mut String>,
) -> bool {
    if bytes.get(*pos) != Some(&b'"') {
        return false;
    }
    *pos += 1;
    if let Some(dst) = out.as_deref_mut() {
        dst.clear();
    }
    let fast_start = *pos;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            if let Some(dst) = out {
                dst.push_str(&input[fast_start..*pos]);
            }
            *pos += 1;
            return true;
        }
        if b == b'\\' {
            break;
        }
        if b < 0x20 {
            return false;
        }
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return false;
    }
    if let Some(dst) = out.as_deref_mut()
        && *pos > fast_start
    {
        dst.push_str(&input[fast_start..*pos]);
    }
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return true;
        }
        if b < 0x20 {
            return false;
        }
        if b == b'\\' {
            *pos += 1;
            let Some(&esc) = bytes.get(*pos) else {
                return false;
            };
            *pos += 1;
            let ch = match esc {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\x08',
                b'f' => '\x0C',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    let Some(u1) = parse_hex4(bytes, pos) else {
                        return false;
                    };
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if bytes.get(*pos..*pos + 2) != Some(b"\\u") {
                            return false;
                        }
                        *pos += 2;
                        let Some(u2) = parse_hex4(bytes, pos) else {
                            return false;
                        };
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return false;
                        }
                        let cp =
                            0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                        let Some(c) = char::from_u32(cp) else {
                            return false;
                        };
                        c
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        return false;
                    } else {
                        let Some(c) = char::from_u32(u32::from(u1)) else {
                            return false;
                        };
                        c
                    }
                }
                _ => return false,
            };
            if let Some(dst) = out.as_deref_mut() {
                dst.push(ch);
            }
            continue;
        }
        let span_start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'"' && bytes[*pos] != b'\\' {
            if bytes[*pos] < 0x20 {
                return false;
            }
            *pos += 1;
        }
        if let Some(dst) = out.as_deref_mut() {
            dst.push_str(&input[span_start..*pos]);
        }
    }
    false
}

fn parse_strict_json_key_cow<'a>(
    input: &'a str,
    bytes: &[u8],
    pos: &mut usize,
    scratch: &'a mut String,
) -> Option<Cow<'a, str>> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    let start_pos = *pos;
    let mut scan = start_pos + 1;
    while scan < bytes.len() {
        let b = bytes[scan];
        if b == b'"' {
            *pos = scan + 1;
            return Some(Cow::Borrowed(&input[start_pos + 1..scan]));
        }
        if b == b'\\' {
            break;
        }
        if b < 0x20 {
            return None;
        }
        scan += 1;
    }
    if !parse_strict_json_string(input, bytes, pos, Some(scratch)) {
        return None;
    }
    Some(Cow::Borrowed(scratch.as_str()))
}

fn parse_strict_json_number_u64(input: &str, bytes: &[u8], pos: &mut usize) -> Option<Option<u64>> {
    let start = *pos;
    let neg = bytes.get(*pos) == Some(&b'-');
    if neg {
        *pos += 1;
    }
    let mut is_plain_int = !neg;
    match bytes.get(*pos) {
        Some(&b'0') => *pos += 1,
        Some(b'1'..=b'9') => {
            *pos += 1;
            while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                *pos += 1;
            }
        }
        _ => return None,
    }
    if bytes.get(*pos) == Some(&b'.') {
        is_plain_int = false;
        *pos += 1;
        if !bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            *pos += 1;
        }
    }
    if matches!(bytes.get(*pos), Some(b'e' | b'E')) {
        is_plain_int = false;
        *pos += 1;
        if matches!(bytes.get(*pos), Some(b'+' | b'-')) {
            *pos += 1;
        }
        if !bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            *pos += 1;
        }
    }
    let num = if is_plain_int {
        input[start..*pos].parse::<u64>().ok()
    } else {
        None
    };
    Some(num)
}

fn skip_strict_json_value(input: &str, bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    skip_ws(bytes, pos);
    let Some(&b) = bytes.get(*pos) else {
        return false;
    };
    match b {
        b'"' => parse_strict_json_string(input, bytes, pos, None),
        b'{' => {
            *pos += 1;
            skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return true;
            }
            loop {
                skip_ws(bytes, pos);
                if !parse_strict_json_string(input, bytes, pos, None) {
                    return false;
                }
                skip_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return false;
                }
                *pos += 1;
                if !skip_strict_json_value(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b'}') => {
                        *pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b'[' => {
            *pos += 1;
            skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return true;
            }
            loop {
                if !skip_strict_json_value(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b']') => {
                        *pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                true
            } else {
                false
            }
        }
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        b'-' | b'0'..=b'9' => parse_strict_json_number_u64(input, bytes, pos).is_some(),
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrFieldState {
    Absent,
    ValidString,
    InvalidType,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoolFieldState {
    Absent,
    Bool(bool),
    InvalidType,
}

/// Strict single-pass RFC 8259 JSON object parser for `write_file` payloads (`path` / `file`,
/// `content`, optional `append`), writing directly into `path_out` and `content_out` without
/// allocating a `serde_json::Value` tree.
pub fn parse_write_file_payload_into(
    json: &str,
    path_out: &mut String,
    content_out: &mut String,
) -> Result<bool, &'static str> {
    path_out.clear();
    content_out.clear();
    let bytes = json.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        if skip_strict_json_value(json, bytes, &mut pos, 0) {
            skip_ws(bytes, &mut pos);
            if pos == bytes.len() {
                return Err("write_file payload must be a JSON object");
            }
        }
        return Err("invalid write_file JSON");
    }
    pos += 1;
    skip_ws(bytes, &mut pos);

    let mut path_state = StrFieldState::Absent;
    let mut file_state = StrFieldState::Absent;
    let mut file_buf = String::new();
    let mut content_state = StrFieldState::Absent;
    let mut append_state = BoolFieldState::Absent;
    let mut key_scratch = String::new();

    if bytes.get(pos) != Some(&b'}') {
        loop {
            skip_ws(bytes, &mut pos);
            let Some(key_cow) = parse_strict_json_key_cow(json, bytes, &mut pos, &mut key_scratch)
            else {
                return Err("invalid write_file JSON");
            };
            let is_path = key_cow.as_ref() == "path";
            let is_file = key_cow.as_ref() == "file";
            let is_content = key_cow.as_ref() == "content";
            let is_append = key_cow.as_ref() == "append";
            drop(key_cow);

            skip_ws(bytes, &mut pos);
            if bytes.get(pos) != Some(&b':') {
                return Err("invalid write_file JSON");
            }
            pos += 1;
            skip_ws(bytes, &mut pos);

            if is_path {
                if bytes.get(pos) == Some(&b'"') {
                    if !parse_strict_json_string(json, bytes, &mut pos, Some(path_out)) {
                        return Err("invalid write_file JSON");
                    }
                    path_state = StrFieldState::ValidString;
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid write_file JSON");
                    }
                    path_out.clear();
                    path_state = StrFieldState::InvalidType;
                }
            } else if is_file {
                if bytes.get(pos) == Some(&b'"') {
                    if !parse_strict_json_string(json, bytes, &mut pos, Some(&mut file_buf)) {
                        return Err("invalid write_file JSON");
                    }
                    file_state = StrFieldState::ValidString;
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid write_file JSON");
                    }
                    file_buf.clear();
                    file_state = StrFieldState::InvalidType;
                }
            } else if is_content {
                if bytes.get(pos) == Some(&b'"') {
                    if !parse_strict_json_string(json, bytes, &mut pos, Some(content_out)) {
                        return Err("invalid write_file JSON");
                    }
                    content_state = StrFieldState::ValidString;
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid write_file JSON");
                    }
                    content_out.clear();
                    content_state = StrFieldState::InvalidType;
                }
            } else if is_append {
                if bytes.get(pos..pos + 4) == Some(b"true") {
                    pos += 4;
                    append_state = BoolFieldState::Bool(true);
                } else if bytes.get(pos..pos + 5) == Some(b"false") {
                    pos += 5;
                    append_state = BoolFieldState::Bool(false);
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid write_file JSON");
                    }
                    append_state = BoolFieldState::InvalidType;
                }
            } else if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                return Err("invalid write_file JSON");
            }

            skip_ws(bytes, &mut pos);
            match bytes.get(pos) {
                Some(&b',') => pos += 1,
                Some(&b'}') => {
                    pos += 1;
                    break;
                }
                _ => return Err("invalid write_file JSON"),
            }
        }
    } else {
        pos += 1;
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("invalid write_file JSON");
    }

    match path_state {
        StrFieldState::ValidString if !path_out.trim().is_empty() => {}
        StrFieldState::Absent
            if file_state == StrFieldState::ValidString && !file_buf.trim().is_empty() =>
        {
            *path_out = file_buf;
        }
        _ => return Err("missing or non-string 'path'"),
    }
    if content_state != StrFieldState::ValidString {
        return Err("missing or non-string 'content'");
    }
    match append_state {
        BoolFieldState::Absent => Ok(false),
        BoolFieldState::Bool(v) => Ok(v),
        BoolFieldState::InvalidType => Err("'append' must be a boolean"),
    }
}

/// Strict single-pass RFC 8259 JSON object parser for `driver` top-level dispatch fields
/// (`action`, optional `id`/`req_id`, optional `name`) with zero DOM allocation.
pub fn parse_driver_top_fields_into(
    json: &str,
    action_out: &mut String,
    name_out: &mut String,
) -> Result<(bool, Option<u64>), &'static str> {
    action_out.clear();
    name_out.clear();
    let bytes = json.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return Err("invalid driver JSON object");
    }
    pos += 1;
    skip_ws(bytes, &mut pos);

    let mut action_state = StrFieldState::Absent;
    let mut id_present = false;
    let mut id_val: Option<u64> = None;
    let mut req_id_val: Option<u64> = None;
    let mut has_name = false;
    let mut key_scratch = String::new();

    if bytes.get(pos) != Some(&b'}') {
        loop {
            skip_ws(bytes, &mut pos);
            let Some(key_cow) = parse_strict_json_key_cow(json, bytes, &mut pos, &mut key_scratch)
            else {
                return Err("invalid driver JSON object");
            };
            let key_tag = match key_cow.as_ref() {
                "action" => 1u8,
                "id" => 2u8,
                "req_id" => 3u8,
                "name" => 4u8,
                _ => 0u8,
            };
            drop(key_cow);

            skip_ws(bytes, &mut pos);
            if bytes.get(pos) != Some(&b':') {
                return Err("invalid driver JSON object");
            }
            pos += 1;
            skip_ws(bytes, &mut pos);

            match key_tag {
                1 => {
                    if bytes.get(pos) == Some(&b'"') {
                        if !parse_strict_json_string(json, bytes, &mut pos, Some(action_out)) {
                            return Err("invalid driver JSON object");
                        }
                        action_state = StrFieldState::ValidString;
                    } else {
                        if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                            return Err("invalid driver JSON object");
                        }
                        action_out.clear();
                        action_state = StrFieldState::InvalidType;
                    }
                }
                2 => {
                    id_present = true;
                    if matches!(bytes.get(pos), Some(b'-' | b'0'..=b'9')) {
                        let Some(parsed) = parse_strict_json_number_u64(json, bytes, &mut pos)
                        else {
                            return Err("invalid driver JSON object");
                        };
                        id_val = parsed;
                    } else {
                        if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                            return Err("invalid driver JSON object");
                        }
                        id_val = None;
                    }
                }
                3 => {
                    if matches!(bytes.get(pos), Some(b'-' | b'0'..=b'9')) {
                        let Some(parsed) = parse_strict_json_number_u64(json, bytes, &mut pos)
                        else {
                            return Err("invalid driver JSON object");
                        };
                        req_id_val = parsed;
                    } else {
                        if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                            return Err("invalid driver JSON object");
                        }
                        req_id_val = None;
                    }
                }
                4 => {
                    if bytes.get(pos) == Some(&b'"') {
                        if !parse_strict_json_string(json, bytes, &mut pos, Some(name_out)) {
                            return Err("invalid driver JSON object");
                        }
                        has_name = true;
                    } else {
                        if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                            return Err("invalid driver JSON object");
                        }
                        name_out.clear();
                        has_name = false;
                    }
                }
                _ => {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid driver JSON object");
                    }
                }
            }

            skip_ws(bytes, &mut pos);
            match bytes.get(pos) {
                Some(&b',') => pos += 1,
                Some(&b'}') => {
                    pos += 1;
                    break;
                }
                _ => return Err("invalid driver JSON object"),
            }
        }
    } else {
        pos += 1;
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("invalid driver JSON object");
    }

    match action_state {
        StrFieldState::Absent => action_out.push_str("status"),
        StrFieldState::ValidString => {}
        StrFieldState::InvalidType => return Err("'action' must be a string"),
    }
    let resolved_id = if id_present { id_val } else { req_id_val };
    Ok((has_name, resolved_id))
}

/// Strict single-pass RFC 8259 JSON object validator extracting `"action"` for `terminal_command`
/// without allocating a `serde_json::Value` DOM or re-serializing `body.to_string()`.
pub fn validate_json_object_action_into(
    json: &str,
    action_out: &mut String,
) -> Result<(), &'static str> {
    action_out.clear();
    let bytes = json.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return Err("expected a JSON object with an action");
    }
    pos += 1;
    skip_ws(bytes, &mut pos);

    let mut action_state = StrFieldState::Absent;
    let mut key_scratch = String::new();

    if bytes.get(pos) != Some(&b'}') {
        loop {
            skip_ws(bytes, &mut pos);
            let Some(key_cow) = parse_strict_json_key_cow(json, bytes, &mut pos, &mut key_scratch)
            else {
                return Err("expected a JSON object with an action");
            };
            let is_action = key_cow.as_ref() == "action";
            drop(key_cow);

            skip_ws(bytes, &mut pos);
            if bytes.get(pos) != Some(&b':') {
                return Err("expected a JSON object with an action");
            }
            pos += 1;
            skip_ws(bytes, &mut pos);

            if is_action {
                if bytes.get(pos) == Some(&b'"') {
                    if !parse_strict_json_string(json, bytes, &mut pos, Some(action_out)) {
                        return Err("expected a JSON object with an action");
                    }
                    action_state = StrFieldState::ValidString;
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("expected a JSON object with an action");
                    }
                    action_out.clear();
                    action_state = StrFieldState::InvalidType;
                }
            } else if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                return Err("expected a JSON object with an action");
            }

            skip_ws(bytes, &mut pos);
            match bytes.get(pos) {
                Some(&b',') => pos += 1,
                Some(&b'}') => {
                    pos += 1;
                    break;
                }
                _ => return Err("expected a JSON object with an action"),
            }
        }
    } else {
        pos += 1;
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("expected a JSON object with an action");
    }

    if action_state == StrFieldState::ValidString {
        Ok(())
    } else {
        Err("missing action")
    }
}
