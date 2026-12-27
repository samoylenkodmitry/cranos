#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path formatters, path matchers, JSON writers, and numeric/slice
//! helpers for bare-metal `cranos-kernel` subsystems (`tools.rs`, `dev_loop.rs`, `cranscript.rs`,
//! `zim.rs`, and `worker.rs`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::openai_sse::{push_i32_dec, push_json_escape_loose, push_u64_dec};
use crate::tool_json_hotpath::{push_hex_u8, write_hex32_lower_into, write_i64_dec_into};
use crate::zim_core::{self, write_json_escaped};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_u64_hex_lower_prefixed(out: &mut String, mut val: u64) {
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

#[inline]
fn push_hex_u8_upper(out: &mut String, v: u8) {
    let buf = [HEX_UPPER[(v >> 4) as usize], HEX_UPPER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_opt_u64_debug(out: &mut String, val: Option<u64>) {
    match val {
        Some(v) => {
            out.push_str("Some(");
            push_u64_dec(out, v);
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

#[inline]
fn push_opt_u8_debug(out: &mut String, val: Option<u8>) {
    match val {
        Some(v) => {
            out.push_str("Some(");
            push_u64_dec(out, u64::from(v));
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

// ============================================================================
// 1. OpenZIM (`zim.rs`) Zero-Fmt Streamers & Metadata Decoders
// ============================================================================

/// Borrowed view of a discovered ZIM archive for zero-allocation JSON and text catalog formatting.
#[derive(Clone, Copy, Debug)]
pub struct ZimCatalogJsonView<'a> {
    /// Basename of the `.zim` file.
    pub filename: &'a str,
    /// Mounted filesystem path of the `.zim` file.
    pub path: &'a str,
    /// Total file size in bytes.
    pub size_bytes: u64,
    /// ZIM major format version.
    pub major: u16,
    /// ZIM minor format version.
    pub minor: u16,
    /// Total directory entry count.
    pub article_count: u32,
    /// Total cluster count.
    pub cluster_count: u32,
    /// Archive title metadata.
    pub title: &'a str,
    /// Archive date metadata.
    pub date: &'a str,
    /// Archive language metadata.
    pub language: &'a str,
    /// Archive description metadata.
    pub description: &'a str,
    /// Whether an embedded title Xapian index exists.
    pub has_title_xapian: bool,
    /// Whether an embedded full-text Xapian index exists.
    pub has_fulltext_xapian: bool,
    /// Whether `X/listing/titleOrdered/v1` exists.
    pub has_title_listing_v1: bool,
}

/// Borrowed view of one ZIM search hit for zero-allocation JSON and text formatting.
#[derive(Clone, Copy, Debug)]
pub struct ZimHitJsonView<'a> {
    /// Archive filename.
    pub archive: &'a str,
    /// Article path within the archive.
    pub path: &'a str,
    /// Article display title.
    pub title: &'a str,
    /// Relevance score.
    pub score: f32,
    /// Match source tag.
    pub source: &'a str,
}

/// Borrowed view of a decoded ZIM article for zero-allocation JSON serialization.
#[derive(Clone, Copy, Debug)]
pub struct ZimArticleJsonView<'a> {
    /// Archive filename.
    pub archive: &'a str,
    /// Resolved article path.
    pub path: &'a str,
    /// Resolved article title.
    pub title: &'a str,
    /// Article MIME type.
    pub mime: &'a str,
    /// Total uncompressed character count.
    pub total_chars: usize,
    /// Starting character offset of `content`.
    pub offset: usize,
    /// Extracted page text or Markdown slice.
    pub content: &'a str,
}

/// Formats `f32` with 2 fractional digits matching Rust's `{:.2}` display format without invoking
/// `core::fmt` machinery for typical non-negative finite scores.
#[inline]
pub fn push_f32_2d_into(out: &mut String, score: f32) {
    if score.is_finite() && score.is_sign_positive() && score < 1_000_000_000.0 {
        let scaled = f64::from(score) * 100.0;
        let frac = scaled - libm::floor(scaled);
        if libm::fabs(frac - 0.5) > 1e-4 {
            let cents = libm::round(scaled) as u64;
            let whole = cents / 100;
            let rem = (cents % 100) as u8;
            push_u64_dec(out, whole);
            let tail = [b'.', b'0' + (rem / 10), b'0' + (rem % 10)];
            if let Ok(s) = core::str::from_utf8(&tail) {
                out.push_str(s);
            }
            return;
        }
    }
    let _ = write!(out, "{score:.2}");
}

/// Writes `GET /zim/list` JSON directly into `out`, matching `zim::format_catalog_json`
/// byte-for-byte with zero `core::fmt` allocations.
pub fn write_zim_catalog_json_into<'a, I>(out: &mut String, list: I)
where
    I: ExactSizeIterator<Item = ZimCatalogJsonView<'a>>,
{
    out.clear();
    out.reserve(32 + list.len() * 256);
    out.push_str("{\"ok\":true,\"count\":");
    push_u64_dec(out, list.len() as u64);
    out.push_str(",\"archives\":[");
    for (i, z) in list.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"filename\":\"");
        write_json_escaped(out, z.filename);
        out.push_str("\",\"path\":\"");
        write_json_escaped(out, z.path);
        out.push_str("\",\"size_bytes\":");
        push_u64_dec(out, z.size_bytes);
        out.push_str(",\"version\":\"");
        push_u64_dec(out, u64::from(z.major));
        out.push('.');
        push_u64_dec(out, u64::from(z.minor));
        out.push_str("\",\"articles\":");
        push_u64_dec(out, u64::from(z.article_count));
        out.push_str(",\"clusters\":");
        push_u64_dec(out, u64::from(z.cluster_count));
        out.push_str(",\"title\":\"");
        write_json_escaped(out, z.title);
        out.push_str("\",\"date\":\"");
        write_json_escaped(out, z.date);
        out.push_str("\",\"lang\":\"");
        write_json_escaped(out, z.language);
        out.push_str("\",\"description\":\"");
        write_json_escaped(out, z.description);
        out.push_str("\",\"xapian_title\":");
        push_bool(out, z.has_title_xapian);
        out.push_str(",\"xapian_full\":");
        push_bool(out, z.has_fulltext_xapian);
        out.push_str(",\"title_v1\":");
        push_bool(out, z.has_title_listing_v1);
        out.push('}');
    }
    out.push_str("]}\n");
}

/// Writes human-readable ZIM archive catalog summary directly into `out`, matching
/// `zim::format_catalog_text` byte-for-byte with zero `core::fmt` calls.
pub fn write_zim_catalog_text_into<'a, I>(out: &mut String, list: I)
where
    I: ExactSizeIterator<Item = ZimCatalogJsonView<'a>> + Clone,
{
    out.clear();
    if list.len() == 0 {
        out.push_str("No offline Kiwix .zim archives found on mounted ext4/NTFS disks.");
        return;
    }
    let total_gib: u64 = list.clone().map(|z| z.size_bytes).sum::<u64>() / (1024 * 1024 * 1024);
    out.reserve(64 + list.len().min(48) * 96);
    out.push_str("Offline Kiwix archives (");
    push_u64_dec(out, list.len() as u64);
    out.push_str(" files, ");
    push_u64_dec(out, total_gib);
    out.push_str(" GiB total):\n");
    for (i, z) in list.take(48).enumerate() {
        let xtag = match (z.has_title_xapian, z.has_fulltext_xapian) {
            (true, true) => "xapian:title+full",
            (true, false) => "xapian:title",
            (false, true) => "xapian:full",
            (false, false) => "prefix-only",
        };
        let date = if z.date.is_empty() { "-" } else { z.date };
        push_u64_dec(out, (i + 1) as u64);
        out.push_str(". ");
        out.push_str(z.filename);
        out.push_str(" (");
        if z.size_bytes >= 1024 * 1024 * 1024 {
            push_u64_dec(out, z.size_bytes / (1024 * 1024 * 1024));
            out.push('.');
            push_u64_dec(out, (z.size_bytes / (102 * 1024 * 1024)) % 10);
            out.push_str(" GiB, v");
        } else {
            push_u64_dec(out, z.size_bytes / (1024 * 1024));
            out.push_str(" MiB, v");
        }
        push_u64_dec(out, u64::from(z.major));
        out.push('.');
        push_u64_dec(out, u64::from(z.minor));
        out.push_str(", ");
        push_u64_dec(out, u64::from(z.article_count));
        out.push_str(" entries, ");
        out.push_str(date);
        out.push_str(", ");
        out.push_str(xtag);
        out.push_str(")\n");
    }
}

/// Writes `GET /zim/search` JSON directly into `out`, matching `zim::format_hits_json`
/// byte-for-byte with zero `core::fmt` overhead on normal finite scores.
pub fn write_zim_hits_json_into<'a, I>(
    out: &mut String,
    query: &str,
    archive: &str,
    mode: &str,
    us: u64,
    hits: I,
) where
    I: ExactSizeIterator<Item = ZimHitJsonView<'a>>,
{
    out.clear();
    out.reserve(96 + query.len() + archive.len() + hits.len() * 144);
    out.push_str("{\"ok\":true,\"query\":\"");
    write_json_escaped(out, query);
    out.push_str("\",\"archive\":\"");
    write_json_escaped(out, archive);
    out.push_str("\",\"mode\":\"");
    write_json_escaped(out, mode);
    out.push_str("\",\"query_us\":");
    push_u64_dec(out, us);
    out.push_str(",\"count\":");
    push_u64_dec(out, hits.len() as u64);
    out.push_str(",\"hits\":[");
    for (i, h) in hits.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"archive\":\"");
        write_json_escaped(out, h.archive);
        out.push_str("\",\"path\":\"");
        write_json_escaped(out, h.path);
        out.push_str("\",\"title\":\"");
        write_json_escaped(out, h.title);
        out.push_str("\",\"score\":");
        push_f32_2d_into(out, h.score);
        out.push_str(",\"source\":\"");
        out.push_str(h.source);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
}

/// Writes human-readable `zim_search` hits summary directly into `out`, matching
/// `zim::format_hits_text` byte-for-byte with zero `core::fmt` calls.
pub fn write_zim_hits_text_into<'a, I>(
    out: &mut String,
    query: &str,
    archive: &str,
    us: u64,
    hits: I,
) where
    I: ExactSizeIterator<Item = ZimHitJsonView<'a>>,
{
    out.clear();
    if hits.len() == 0 {
        out.reserve(32 + query.len() + archive.len());
        out.push_str("zim_search('");
        out.push_str(query);
        out.push_str("' in ");
        out.push_str(archive);
        out.push_str(", ");
        push_u64_dec(out, us);
        out.push_str("us): 0 hits");
        return;
    }
    out.reserve(64 + query.len() + archive.len() + hits.len() * 80);
    out.push_str("zim_search('");
    out.push_str(query);
    out.push_str("' in ");
    out.push_str(archive);
    out.push_str(", ");
    push_u64_dec(out, hits.len() as u64);
    out.push_str(" hits in ");
    push_u64_dec(out, us);
    out.push_str("us):\n");
    for (i, h) in hits.enumerate() {
        push_u64_dec(out, (i + 1) as u64);
        out.push_str(". [");
        out.push_str(h.archive);
        out.push_str("] ");
        out.push_str(h.title);
        out.push_str(" -> ");
        out.push_str(h.path);
        out.push_str(" (");
        out.push_str(h.source);
        out.push_str(")\n");
    }
}

/// Writes `GET /zim/read` JSON directly into `out`, matching `zim::format_article_json`
/// byte-for-byte with zero `core::fmt` overhead.
pub fn write_zim_article_json_into(out: &mut String, art: &ZimArticleJsonView<'_>, us: u64) {
    out.clear();
    out.reserve(
        160 + art.archive.len()
            + art.path.len()
            + art.title.len()
            + art.mime.len()
            + art.content.len(),
    );
    out.push_str("{\"ok\":true,\"archive\":\"");
    write_json_escaped(out, art.archive);
    out.push_str("\",\"path\":\"");
    write_json_escaped(out, art.path);
    out.push_str("\",\"title\":\"");
    write_json_escaped(out, art.title);
    out.push_str("\",\"mime\":\"");
    write_json_escaped(out, art.mime);
    out.push_str("\",\"total_chars\":");
    push_u64_dec(out, art.total_chars as u64);
    out.push_str(",\"offset\":");
    push_u64_dec(out, art.offset as u64);
    out.push_str(",\"read_us\":");
    push_u64_dec(out, us);
    out.push_str(",\"content\":\"");
    write_json_escaped(out, art.content);
    out.push_str("\"}\n");
}

/// Decodes raw ZIM metadata bytes directly into `out` trimmed of leading/trailing whitespace,
/// avoiding intermediate `String::from_utf8_lossy` allocations when `bytes` is valid UTF-8.
pub fn decode_trimmed_utf8_lossy_into(bytes: &[u8], out: &mut String) {
    out.clear();
    if let Ok(s) = core::str::from_utf8(bytes) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            out.push_str(trimmed);
        }
        return;
    }
    zim_core::push_utf8_lossy(out, bytes);
    let trimmed = out.trim();
    if trimmed.is_empty() {
        out.clear();
    } else if trimmed.len() != out.len() {
        let start = trimmed.as_ptr() as usize - out.as_ptr() as usize;
        let len = trimmed.len();
        out.truncate(start + len);
        if start > 0 {
            out.drain(..start);
        }
    }
}

/// Writes `"article '{raw_path}' not found in {archive}"` directly into `out`.
#[inline]
pub fn write_zim_article_not_found_into(out: &mut String, raw_path: &str, archive: &str) {
    out.clear();
    out.reserve(24 + raw_path.len() + archive.len());
    out.push_str("article '");
    out.push_str(raw_path);
    out.push_str("' not found in ");
    out.push_str(archive);
}

/// Writes `"no Kiwix archive matches '{selector}'"` directly into `out`.
#[inline]
pub fn write_zim_no_match_into(out: &mut String, selector: &str) {
    out.clear();
    out.reserve(28 + selector.len());
    out.push_str("no Kiwix archive matches '");
    out.push_str(selector);
    out.push('\'');
}

/// Writes `"unsupported ZIM version {major}.{minor}"` or `"unsupported ZIM cluster compression {other}"`
/// directly into `out`.
#[inline]
pub fn write_zim_unsupported_version_into(out: &mut String, major: u16, minor: u16) {
    out.clear();
    out.reserve(36);
    out.push_str("unsupported ZIM version ");
    push_u64_dec(out, u64::from(major));
    out.push('.');
    push_u64_dec(out, u64::from(minor));
}

// ============================================================================
// 2. Ring-3 Worker (`worker.rs`) Pattern Fill
// ============================================================================

/// Populates `dst` with CranOS's deterministic worker synthetic pattern
/// `((i * 31 + 7) & 0xff) as u8` using a 256-byte periodic stack tile.
pub fn fill_worker_input_pattern(dst: &mut [u8]) {
    if dst.is_empty() {
        return;
    }
    let mut tile = [0u8; 256];
    let mut k = 0usize;
    while k < 256 {
        tile[k] = (k.wrapping_mul(31).wrapping_add(7) & 0xff) as u8;
        k += 1;
    }
    let (chunks, rem) = dst.as_chunks_mut::<256>();
    for chunk in chunks {
        *chunk = tile;
    }
    if !rem.is_empty() {
        rem.copy_from_slice(&tile[..rem.len()]);
    }
}

// ============================================================================
// 3. Autonomous Dev Loop (`dev_loop.rs`) Zero-Fmt Receipt & Error Helpers
// ============================================================================

/// Formats `"dev ledger store unavailable: {reason}"` directly into `out`.
#[inline]
pub fn write_dev_store_unavailable_into(out: &mut String, reason: &str) {
    out.clear();
    out.reserve(30 + reason.len());
    out.push_str("dev ledger store unavailable: ");
    out.push_str(reason);
}

/// Formats `"field '{field}' {suffix}"` directly into `out`.
#[inline]
pub fn write_dev_field_err_into(out: &mut String, field: &str, suffix: &str) {
    out.clear();
    out.reserve(10 + field.len() + suffix.len());
    out.push_str("field '");
    out.push_str(field);
    out.push_str("' ");
    out.push_str(suffix);
}

/// Formats `"field '{field}' must be an integer in {min}..={max}"` directly into `out`.
#[inline]
pub fn write_dev_field_range_err_into(out: &mut String, field: &str, min: u64, max: u64) {
    out.clear();
    out.reserve(64 + field.len());
    out.push_str("field '");
    out.push_str(field);
    out.push_str("' must be an integer in ");
    push_u64_dec(out, min);
    out.push_str("..=");
    push_u64_dec(out, max);
}

/// Formats `POST /dev/cancel` accepted JSON directly into `out`.
pub fn write_dev_cancel_ok_json_into(
    out: &mut String,
    kind: &str,
    id: u64,
    receipt_id: u64,
    allocated_bytes: usize,
) {
    out.clear();
    out.reserve(128 + kind.len());
    out.push_str("{\"ok\":true,\"kind\":\"");
    out.push_str(kind);
    out.push_str("\",\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"cancelled\":true,\"receipt_id\":");
    push_u64_dec(out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Formats `"side_effect_applied=true ({action_desc}); durable receipt commit failed: {err}"`.
#[inline]
pub fn write_dev_side_effect_receipt_err_into(out: &mut String, action_desc: &str, err: &str) {
    out.clear();
    out.reserve(60 + action_desc.len() + err.len());
    out.push_str("side_effect_applied=true (");
    out.push_str(action_desc);
    out.push_str("); durable receipt commit failed: ");
    out.push_str(err);
}

/// Formats a `DevOp::BuildSubmit` completion receipt detail directly into `out`.
pub fn write_dev_build_detail_into(
    out: &mut String,
    build_id: u64,
    ok: bool,
    backend: &str,
    artifact_or_err: &str,
) {
    out.clear();
    if ok {
        out.reserve(40 + backend.len() + artifact_or_err.len());
        out.push_str("build ");
        push_u64_dec(out, build_id);
        out.push_str(" (");
        out.push_str(backend);
        out.push_str(") ok artifact=");
        out.push_str(artifact_or_err);
    } else {
        out.reserve(32 + artifact_or_err.len());
        out.push_str("build ");
        push_u64_dec(out, build_id);
        out.push_str(" failed: ");
        out.push_str(artifact_or_err);
    }
}

/// Formats a `DevOp::TestRun` completion receipt detail directly into `out`.
pub fn write_dev_test_detail_into(
    out: &mut String,
    test_id: u64,
    ok: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    err: &str,
) {
    out.clear();
    if ok {
        out.reserve(36);
        out.push_str("test ");
        push_u64_dec(out, test_id);
        out.push_str(" passed exit=0");
    } else {
        out.reserve(56 + err.len());
        out.push_str("test ");
        push_u64_dec(out, test_id);
        out.push_str(" failed exit=");
        push_i32_dec(out, exit_code);
        out.push_str(" fault=");
        push_opt_u64_debug(out, fault_vector);
        out.push(' ');
        out.push_str(err);
    }
}

/// Formats policy-denial receipt messages (`(receipt_id=...)`, `; err`, or `(receipt_persisted=false: ...)`).
pub fn write_dev_policy_denial_err_into(
    out: &mut String,
    reason: &str,
    receipt_id: Option<u64>,
    err: Option<&str>,
) {
    out.clear();
    out.reserve(40 + reason.len() + err.map_or(0, str::len));
    out.push_str(reason);
    if let Some(id) = receipt_id {
        out.push_str(" (receipt_id=");
        push_u64_dec(out, id);
        out.push(')');
    } else if let Some(e) = err {
        out.push_str(" (receipt_persisted=false: ");
        out.push_str(e);
        out.push(')');
    }
}

/// Formats `"{reason}; {err}"` for 503 receipt persistence failure on policy denial.
#[inline]
pub fn write_dev_policy_503_err_into(out: &mut String, reason: &str, err: &str) {
    out.clear();
    out.reserve(4 + reason.len() + err.len());
    out.push_str(reason);
    out.push_str("; ");
    out.push_str(err);
}

/// Formats `"{err} (receipt_persisted=false: {pe})"` directly into `out`.
#[inline]
pub fn write_dev_err_receipt_unpersisted_into(out: &mut String, err: &str, pe: &str) {
    out.clear();
    out.reserve(30 + err.len() + pe.len());
    out.push_str(err);
    out.push_str(" (receipt_persisted=false: ");
    out.push_str(pe);
    out.push(')');
}

/// Borrowed telemetry fields for `kernel_guest` `test.run` stderr formatting.
#[derive(Clone, Copy, Debug)]
pub struct KernelGuestStderrView {
    /// Whether the boot marker was observed on serial.
    pub marker_seen: bool,
    /// Guest RAM allocation in MiB.
    pub mem_mib: usize,
    /// Total VM exits taken by the candidate kernel.
    pub total_exits: u64,
    /// Wall-clock elapsed time in milliseconds.
    pub elapsed_ms: u64,
    /// Final guest RAX register.
    pub guest_rax: u64,
    /// Final guest RIP register.
    pub guest_rip: u64,
    /// Whether the VM arena was cleanly reclaimed.
    pub arena_reclaimed: bool,
}

/// Formats `kernel_guest` `test.run` stderr summary directly into `out`.
pub fn write_kernel_guest_stderr_into(out: &mut String, v: &KernelGuestStderrView) {
    out.clear();
    out.reserve(128);
    out.push_str("marker=");
    push_bool(out, v.marker_seen);
    out.push_str(" mem_mib=");
    push_u64_dec(out, v.mem_mib as u64);
    out.push_str(" exits=");
    push_u64_dec(out, v.total_exits);
    out.push_str(" elapsed_ms=");
    push_u64_dec(out, v.elapsed_ms);
    out.push_str(" rax=");
    push_u64_hex_lower_prefixed(out, v.guest_rax);
    out.push_str(" rip=");
    push_u64_hex_lower_prefixed(out, v.guest_rip);
    out.push_str(" arena_reclaimed=");
    push_bool(out, v.arena_reclaimed);
}

/// Formats `test.run` accepted JSON directly into `out`.
pub fn write_dev_test_submit_json_into(
    out: &mut String,
    kind: &str,
    test_id: u64,
    artifact_sha256: &[u8; 32],
) {
    out.clear();
    out.reserve(160 + kind.len());
    out.push_str("{\"ok\":true,\"op\":\"test.run\",\"kind\":\"");
    out.push_str(kind);
    out.push_str("\",\"test_id\":");
    push_u64_dec(out, test_id);
    out.push_str(",\"artifact_sha256\":\"");
    write_hex32_lower_into(out, artifact_sha256);
    out.push_str("\",\"running\":true}\n");
}

/// Formats `"/esp/EFI/cranos/{name}"` directly into `out`.
#[inline]
pub fn write_esp_cranos_path_into(out: &mut String, name: &str) {
    out.clear();
    out.reserve(16 + name.len());
    out.push_str("/esp/EFI/cranos/");
    out.push_str(name);
}

/// Formats `"rev={revision} {detail}"` directly into `out`.
#[inline]
pub fn write_driver_trial_rev_detail_into(out: &mut String, revision: u32, detail: &str) {
    out.clear();
    out.reserve(16 + detail.len());
    out.push_str("rev=");
    push_u64_dec(out, u64::from(revision));
    out.push(' ');
    out.push_str(detail);
}

/// Formats `"staged candidate kernel tries={tries} guest_verified={guest_verified}"` into `out`.
#[inline]
pub fn write_kernel_trial_detail_into(out: &mut String, tries: u32, guest_verified: bool) {
    out.clear();
    out.reserve(56);
    out.push_str("staged candidate kernel tries=");
    push_u64_dec(out, u64::from(tries));
    out.push_str(" guest_verified=");
    push_bool(out, guest_verified);
}

/// Formats `"rollback target={target} completed"` into `out`.
#[inline]
pub fn write_rollback_detail_into(out: &mut String, target: &str) {
    out.clear();
    out.reserve(28 + target.len());
    out.push_str("rollback target=");
    out.push_str(target);
    out.push_str(" completed");
}

// ============================================================================
// 4. CranScript (`cranscript.rs`) Zero-Alloc `/ram` Path Matcher & Error Formatters
// ============================================================================

/// Returns `true` when an already-normalized `/ram/...` path `existing_norm` matches raw user path
/// `raw` after applying `builder::normalize_ram_path` rules, performing zero heap allocations.
#[inline]
pub fn ram_path_matches(existing_norm: &str, raw: &str) -> bool {
    let t = raw.trim();
    let stripped = t
        .strip_prefix("/ram/")
        .or_else(|| t.strip_prefix("ram/"))
        .or_else(|| t.strip_prefix('/'))
        .unwrap_or(t);
    existing_norm.strip_prefix("/ram/") == Some(stripped)
}

/// Formats `"unexpected character '{c}'"` directly into `out`.
#[inline]
pub fn write_unexpected_char_err_into(out: &mut String, c: char) {
    out.clear();
    out.reserve(28);
    out.push_str("unexpected character '");
    out.push(c);
    out.push('\'');
}

/// Formats `"step limit exceeded ({max_steps} steps)"` directly into `out`.
#[inline]
pub fn write_step_limit_err_into(out: &mut String, max_steps: usize) {
    out.clear();
    out.reserve(40);
    out.push_str("step limit exceeded (");
    push_u64_dec(out, max_steps as u64);
    out.push_str(" steps)");
}

/// Formats `"undefined variable '{name}'"` directly into `out`.
#[inline]
pub fn write_undefined_var_err_into(out: &mut String, name: &str) {
    out.clear();
    out.reserve(22 + name.len());
    out.push_str("undefined variable '");
    out.push_str(name);
    out.push('\'');
}

/// Formats `"unknown control '{name}'"` directly into `out`.
#[inline]
pub fn write_unknown_control_err_into(out: &mut String, name: &str) {
    out.clear();
    out.reserve(18 + name.len());
    out.push_str("unknown control '");
    out.push_str(name);
    out.push('\'');
}

/// Formats `"{prefix}{idx}{suffix}"` (e.g. `"list index {idx} out of bounds"`) directly into `out`.
#[inline]
pub fn write_index_oob_err_into(out: &mut String, prefix: &str, idx: i64, suffix: &str) {
    out.clear();
    out.reserve(24 + prefix.len() + suffix.len());
    out.push_str(prefix);
    write_i64_dec_into(out, idx);
    out.push_str(suffix);
}

// ============================================================================
// 5. Bare-Metal Tool Dispatch (`tools.rs`) Zero-Alloc Writers & Parsers
// ============================================================================

/// Borrowed hardware & inference telemetry snapshot for zero-allocation `sys_info` formatting.
#[derive(Clone, Copy, Debug)]
pub struct SysInfoView<'a> {
    /// Physical CPU core count.
    pub physical_cores: usize,
    /// Online CPU core count.
    pub online_cores: usize,
    /// Pre-fill CPU core allocation.
    pub prefill_cores: usize,
    /// Decode CPU core allocation.
    pub decode_cores: usize,
    /// Power profile label.
    pub profile_label: &'a str,
    /// Target thermal ceiling in Celsius.
    pub target_temp_c: u8,
    /// Live CPU temperature reading in Celsius.
    pub cpu_temp_c: Option<i16>,
    /// Live GPU temperature reading in Celsius.
    pub gpu_temp_c: Option<i16>,
    /// Whether ACPI/MSR P-state telemetry is valid.
    pub has_pstate: bool,
    /// Current P-state index.
    pub pstate: u8,
    /// Current CPU frequency in MHz.
    pub pstate_mhz: u32,
    /// Whether CPU boost is active.
    pub boost_enabled: bool,
    /// Raw CPU fan duty (0..=255).
    pub fan_duty: Option<u8>,
    /// Raw GPU fan duty (0..=255).
    pub gpu_fan_duty: Option<u8>,
    /// Total RAM in MiB.
    pub total_mib: u64,
    /// Kernel heap allocated bytes in MiB.
    pub allocated_mib: u64,
    /// Used model arena in MiB.
    pub arena_used_mib: u64,
    /// Total model arena capacity in MiB.
    pub arena_cap_mib: u64,
    /// Detected NVMe disk count.
    pub nvme_disks: usize,
    /// Mounted ext4 volume count.
    pub ext4_volumes: usize,
    /// Mounted NTFS volume count.
    pub ntfs_volumes: usize,
    /// SATA AHCI summary string.
    pub sata_summary: &'a str,
    /// Discovered ZIM archive count.
    pub zims: usize,
    /// ESP FAT32 summary string.
    pub esp_summary: &'a str,
    /// NTFS summary string.
    pub ntfs_summary: &'a str,
    /// Active USB HID device count.
    pub usb_hid: usize,
    /// Intel HDA audio summary string.
    pub hda_summary: &'a str,
    /// Network interface summary string.
    pub net_summary: &'a str,
    /// Ring-3 sandbox summary string.
    pub sandbox_summary: &'a str,
    /// Whether Ring-0 writes are unlocked.
    pub ring0_unlocked: bool,
    /// Physical address of Ring-0 JIT arena.
    pub jit_arena_phys: u64,
    /// Loaded LLM model name.
    pub model_name: &'a str,
    /// Loaded LLM model size in MiB.
    pub model_size_mib: u64,
    /// Active LoopCD mode label.
    pub loopcd_label: &'a str,
    /// Current KV cache token cursor.
    pub kv_pos: usize,
    /// Maximum model sequence length.
    pub max_seq_len: usize,
    /// Kernel uptime in seconds.
    pub uptime_s: u64,
}

#[inline]
fn push_temp_opt(out: &mut String, t: Option<i16>) {
    match t {
        Some(v) => {
            write_i64_dec_into(out, i64::from(v));
            out.push('C');
        }
        None => out.push_str("N/A"),
    }
}

#[inline]
fn push_fan_opt(out: &mut String, duty: Option<u8>) {
    match duty {
        Some(d) => {
            push_u64_dec(out, (u64::from(d) * 100) / 255);
            out.push('%');
        }
        None => out.push_str("auto"),
    }
}

#[inline]
fn push_pstate(out: &mut String, has: bool, pstate: u8, mhz: u32, boost: bool) {
    if has {
        out.push('P');
        push_u64_dec(out, u64::from(pstate));
        out.push('(');
        push_u64_dec(out, u64::from(mhz));
        out.push_str("MHz,boost=");
        out.push_str(if boost { "ON" } else { "OFF" });
        out.push(')');
    } else {
        out.push_str("N/A");
    }
}

/// Formats both `display_line` and `result_text` for `tools::execute_tool("sys_info")` in two
/// single-pass buffers with zero intermediate `String` allocations.
pub fn write_sys_info_into(display: &mut String, result: &mut String, v: &SysInfoView<'_>) {
    display.clear();
    display.reserve(96);
    display.push_str("[tool sys_info -> CPU ");
    push_temp_opt(display, v.cpu_temp_c);
    display.push_str(" GPU ");
    push_temp_opt(display, v.gpu_temp_c);
    display.push_str(" | ");
    push_pstate(
        display,
        v.has_pstate,
        v.pstate,
        v.pstate_mhz,
        v.boost_enabled,
    );
    display.push_str(" | fan ");
    push_fan_opt(display, v.fan_duty);
    display.push('/');
    push_fan_opt(display, v.gpu_fan_duty);
    display.push_str(" | Ring-0 ");
    display.push_str(if v.ring0_unlocked {
        "UNLOCKED"
    } else {
        "LOCKED"
    });
    display.push(']');

    result.clear();
    result.reserve(
        384 + v.profile_label.len()
            + v.sata_summary.len()
            + v.esp_summary.len()
            + v.ntfs_summary.len()
            + v.hda_summary.len()
            + v.net_summary.len()
            + v.sandbox_summary.len()
            + v.model_name.len()
            + v.loopcd_label.len(),
    );
    result.push_str("os=CranOS v0.22 Ring-0+Ring-3 Rescue+Forensics+Net+KVM Rust; cores=");
    push_u64_dec(result, v.physical_cores as u64);
    result.push('/');
    push_u64_dec(result, v.online_cores as u64);
    result.push_str(" (prefill=");
    push_u64_dec(result, v.prefill_cores as u64);
    result.push_str(",decode=");
    push_u64_dec(result, v.decode_cores as u64);
    result.push_str("); profile=");
    result.push_str(v.profile_label);
    result.push_str("; target=");
    push_u64_dec(result, u64::from(v.target_temp_c));
    result.push_str("C; cpu=");
    push_temp_opt(result, v.cpu_temp_c);
    result.push_str("; gpu=");
    push_temp_opt(result, v.gpu_temp_c);
    result.push_str("; pstate=");
    push_pstate(
        result,
        v.has_pstate,
        v.pstate,
        v.pstate_mhz,
        v.boost_enabled,
    );
    result.push_str("; fan_cpu=");
    push_fan_opt(result, v.fan_duty);
    result.push_str("; fan_gpu=");
    push_fan_opt(result, v.gpu_fan_duty);
    result.push_str("; ram=");
    push_u64_dec(result, v.total_mib);
    result.push_str("MiB (heap=");
    push_u64_dec(result, v.allocated_mib);
    result.push_str("MiB,arena=");
    push_u64_dec(result, v.arena_used_mib);
    result.push('/');
    push_u64_dec(result, v.arena_cap_mib);
    result.push_str("MiB); nvme=");
    push_u64_dec(result, v.nvme_disks as u64);
    result.push_str("disks/");
    push_u64_dec(result, v.ext4_volumes as u64);
    result.push_str("ext4/");
    push_u64_dec(result, v.ntfs_volumes as u64);
    result.push_str("ntfs; sata=");
    result.push_str(v.sata_summary);
    result.push_str("; zims=");
    push_u64_dec(result, v.zims as u64);
    result.push_str("; esp=");
    result.push_str(v.esp_summary);
    result.push_str("; ntfs=");
    result.push_str(v.ntfs_summary);
    result.push_str("; usb_hid=");
    push_u64_dec(result, v.usb_hid as u64);
    result.push_str("; hda=");
    result.push_str(v.hda_summary);
    result.push_str("; net=");
    result.push_str(v.net_summary);
    result.push_str("; sandbox=");
    result.push_str(v.sandbox_summary);
    result.push_str("; ring0_write=");
    result.push_str(if v.ring0_unlocked {
        "UNLOCKED"
    } else {
        "LOCKED"
    });
    result.push_str("; jit_arena=");
    push_u64_hex_lower_prefixed(result, v.jit_arena_phys);
    result.push_str("; model=");
    result.push_str(v.model_name);
    result.push('(');
    push_u64_dec(result, v.model_size_mib);
    result.push_str("MiB); loopcd=");
    result.push_str(v.loopcd_label);
    result.push_str("; kv=");
    push_u64_dec(result, v.kv_pos as u64);
    result.push('/');
    push_u64_dec(result, v.max_seq_len as u64);
    result.push_str("; uptime=");
    push_u64_dec(result, v.uptime_s);
    result.push('s');
}

/// Borrowed USB disk entry metadata for `tools::execute_tool("usb_list")`.
#[derive(Clone, Copy, Debug)]
pub struct UsbDiskLineView<'a> {
    /// USB disk index.
    pub idx: usize,
    /// Host xHCI controller PCI bus.
    pub bus: u8,
    /// Host xHCI controller PCI device.
    pub dev: u8,
    /// Host xHCI controller PCI function.
    pub func: u8,
    /// Formatted root/hub port string.
    pub port: &'a str,
    /// Device vendor/product label.
    pub vendor_product: &'a str,
    /// Capacity rounded down to GiB.
    pub gib: u64,
    /// Total LBA sector count.
    pub total_sectors: u64,
    /// Bytes per sector.
    pub sector_size: u32,
}

/// Formats one USB mass-storage disk entry line for `tools::execute_tool("usb_list")` directly
/// into `out` with zero intermediate allocations.
pub fn write_usb_disk_line_into(out: &mut String, d: &UsbDiskLineView<'_>) {
    out.push_str("  usb");
    push_u64_dec(out, d.idx as u64);
    out.push_str(": xhci ");
    push_hex_u8(out, d.bus);
    out.push(':');
    push_hex_u8(out, d.dev);
    out.push('.');
    push_u64_dec(out, u64::from(d.func));
    out.push_str(" port=");
    out.push_str(d.port);
    out.push_str(" '");
    out.push_str(d.vendor_product);
    out.push_str("' ");
    push_u64_dec(out, d.gib);
    out.push_str(" GiB (");
    push_u64_dec(out, d.total_sectors);
    out.push_str(" x ");
    push_u64_dec(out, u64::from(d.sector_size));
    out.push_str("B)\n");
}

/// Appends comma/whitespace-separated `u16` ports from `raw` into stack buffer `stack` first,
/// spilling into `overflow` only beyond `stack.len()`, returning total parsed count.
pub fn parse_port_scan_list(raw: &str, stack: &mut [u16; 64], overflow: &mut Vec<u16>) -> usize {
    overflow.clear();
    let mut n = 0usize;
    for part in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let trimmed = part.trim();
        let Ok(port) = trimmed.parse::<u16>() else {
            continue;
        };
        if n < stack.len() {
            stack[n] = port;
        } else {
            if n == stack.len() {
                overflow.reserve(stack.len() + 16);
                overflow.extend_from_slice(stack);
            }
            overflow.push(port);
        }
        n += 1;
    }
    n
}

/// Appends `"error: {err}"` directly into `out`.
#[inline]
pub fn write_error_prefixed_into(out: &mut String, err: &str) {
    out.clear();
    out.reserve(7 + err.len());
    out.push_str("error: ");
    out.push_str(err);
}

/// Appends `"[tool {tool} -> {detail}]"` directly into `out`.
#[inline]
pub fn write_tool_display_into(out: &mut String, tool: &str, detail: &str) {
    out.clear();
    out.reserve(12 + tool.len() + detail.len());
    out.push_str("[tool ");
    out.push_str(tool);
    out.push_str(" -> ");
    out.push_str(detail);
    out.push(']');
}

/// Appends `"[tool {tool}({arg}) -> {detail}]"` directly into `out`.
#[inline]
pub fn write_tool_arg_display_into(out: &mut String, tool: &str, arg: &str, detail: &str) {
    out.clear();
    out.reserve(14 + tool.len() + arg.len() + detail.len());
    out.push_str("[tool ");
    out.push_str(tool);
    out.push('(');
    out.push_str(arg);
    out.push_str(") -> ");
    out.push_str(detail);
    out.push(']');
}

/// Appends `"[tool {tool}({arg}) -> error: {err}]"` directly into `out`.
#[inline]
pub fn write_tool_arg_err_display_into(out: &mut String, tool: &str, arg: &str, err: &str) {
    out.clear();
    out.reserve(21 + tool.len() + arg.len() + err.len());
    out.push_str("[tool ");
    out.push_str(tool);
    out.push('(');
    out.push_str(arg);
    out.push_str(") -> error: ");
    out.push_str(err);
    out.push(']');
}

/// Appends `"/{trimmed}"` directly into `out`.
#[inline]
pub fn write_slash_prefixed_into(out: &mut String, trimmed: &str) {
    out.clear();
    out.reserve(1 + trimmed.len());
    out.push('/');
    out.push_str(trimmed);
}

/// Truncates `s` in place to at most `max_chars` Unicode scalar values with zero allocations.
#[inline]
pub fn truncate_chars_in_place(s: &mut String, max_chars: usize) {
    if s.len() <= max_chars {
        return;
    }
    if let Some((byte_idx, _)) = s.char_indices().nth(max_chars) {
        s.truncate(byte_idx);
    }
}

/// Appends one `os_tune` key/value item separated by `", "` when non-empty.
#[inline]
pub fn push_os_tune_sep(out: &mut String, prefix_len: usize) {
    if out.len() > prefix_len {
        out.push_str(", ");
    }
}

/// Appends `fan_override=cpu:{cpu:?}/gpu:{gpu:?}` for `os_tune` directly into `out`.
#[inline]
pub fn push_os_tune_fans(out: &mut String, fan_cpu: Option<u8>, fan_gpu: Option<u8>) {
    out.push_str("fan_override=cpu:");
    push_opt_u8_debug(out, fan_cpu);
    out.push_str("/gpu:");
    push_opt_u8_debug(out, fan_gpu);
}

/// Appends `accent=#{:02X}{:02X}{:02X}` for `os_tune` directly into `out`.
#[inline]
pub fn push_os_tune_accent(out: &mut String, rgb: (u8, u8, u8)) {
    out.push_str("accent=#");
    push_hex_u8_upper(out, rgb.0);
    push_hex_u8_upper(out, rgb.1);
    push_hex_u8_upper(out, rgb.2);
}

/// Formats `sandbox_elf` `run_last` JSON directly into `out` with zero `core::fmt` overhead.
pub fn write_sandbox_elf_run_json_into(
    out: &mut String,
    artifact: &str,
    bytes_len: usize,
    rax: u64,
    code_bytes: usize,
    elapsed_ns: u64,
) {
    out.clear();
    out.reserve(96 + artifact.len());
    out.push_str("{\"ok\":true,\"artifact\":\"");
    push_json_escape_loose(out, artifact);
    out.push_str("\",\"bytes\":");
    push_u64_dec(out, bytes_len as u64);
    out.push_str(",\"rax\":");
    push_u64_dec(out, rax);
    out.push_str(",\"code_bytes\":");
    push_u64_dec(out, code_bytes as u64);
    out.push_str(",\"elapsed_ns\":");
    push_u64_dec(out, elapsed_ns);
    out.push_str("}\n");
}

/// Formats `zim_read` Markdown body and display tag directly into `display` and `body` in one pass.
pub fn write_zim_read_outcome_into(
    display: &mut String,
    body: &mut String,
    art: &ZimArticleJsonView<'_>,
    us: u64,
) {
    let char_count = art.content.chars().count();
    let end = art.offset + char_count;

    display.clear();
    display.reserve(48 + art.archive.len() + art.path.len());
    display.push_str("[tool zim_read(");
    display.push_str(art.archive);
    display.push_str(", ");
    display.push_str(art.path);
    display.push_str(") -> ");
    push_u64_dec(display, char_count as u64);
    display.push_str(" chars in ");
    push_u64_dec(display, us);
    display.push_str("us]");

    body.clear();
    body.reserve(48 + art.title.len() + art.archive.len() + art.path.len() + art.content.len());
    body.push_str("# ");
    body.push_str(art.title);
    body.push_str(" (");
    body.push_str(art.archive);
    body.push_str(" | ");
    body.push_str(art.path);
    body.push_str(", chars ");
    push_u64_dec(body, art.offset as u64);
    body.push_str("..");
    push_u64_dec(body, end as u64);
    body.push('/');
    push_u64_dec(body, art.total_chars as u64);
    body.push_str(")\n\n");
    body.push_str(art.content);
}

/// Formats `"error: build_id={build_id} {msg} arena_bytes_after={arena_bytes}"` directly into `out`.
#[inline]
pub fn write_build_arena_err_into(out: &mut String, build_id: u64, msg: &str, arena_bytes: usize) {
    out.clear();
    out.reserve(56 + msg.len());
    out.push_str("error: build_id=");
    push_u64_dec(out, build_id);
    out.push(' ');
    out.push_str(msg);
    out.push_str(" arena_bytes_after=");
    push_u64_dec(out, arena_bytes as u64);
}

/// Formats `vm_exec` completion report and display tag directly into `display` and `report`.
#[allow(clippy::too_many_arguments)]
pub fn write_vm_exec_report_into(
    display: &mut String,
    report: &mut String,
    build_id: u64,
    status_str: &str,
    metrics: &str,
    artifact_lines: &[String],
    out_text: &str,
) {
    display.clear();
    display.reserve(48 + status_str.len());
    display.push_str("[tool vm_exec(rc=");
    display.push_str(status_str);
    display.push_str(") -> ");
    push_u64_dec(display, artifact_lines.len() as u64);
    display.push_str(" out file(s)]");

    let lines_cap: usize = artifact_lines.iter().map(|s| s.len() + 1).sum();
    report.clear();
    report.reserve(64 + status_str.len() + metrics.len() + lines_cap + out_text.len());
    report.push_str("build_id=");
    push_u64_dec(report, build_id);
    report.push_str(" exit_status=");
    report.push_str(status_str);
    report.push(' ');
    report.push_str(metrics);
    report.push('\n');
    if !artifact_lines.is_empty() {
        report.push_str("out_files (");
        push_u64_dec(report, artifact_lines.len() as u64);
        report.push_str("):\n");
        for line in artifact_lines {
            report.push_str(line);
            report.push('\n');
        }
    }
    report.push_str("output:\n");
    report.push_str(out_text);
}

/// Formats `vm_exec` cancellation pair directly into `(display, body)` with zero `core::fmt` calls.
#[inline]
pub fn format_vm_exec_cancelled(id: u64, arena_bytes_after: usize) -> (String, String) {
    let mut display = String::with_capacity(32);
    display.push_str("[vm_exec ");
    push_u64_dec(&mut display, id);
    display.push_str(" cancelled]");

    let mut body = String::with_capacity(64);
    body.push_str("error: build_id=");
    push_u64_dec(&mut body, id);
    body.push_str(" cancelled arena_bytes_after=");
    push_u64_dec(&mut body, arena_bytes_after as u64);
    (display, body)
}
