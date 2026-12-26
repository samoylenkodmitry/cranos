#![forbid(unsafe_code)]
//! Zero-allocation hot-path streamers, lookup selectors, and zero-DOM JSON parsers for
//! `zim`, `system_config`, `build_service`, `toolchain`, `boot_slots`, and `prepare`.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::block_volume::Id;
use crate::desktop_look::{Accent, Appearance};
use crate::gpu_startup_policy::GpuModePreference;
use crate::keyboard::Layout;
use crate::linux_app::{Entry, OpenVrRuntime, format_entry_into};
use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict, push_u64_dec};
use crate::render::Backend;
use crate::system_config::{BootApp, LaunchPersistence, SystemConfig, VrRuntimePref, parse_codec};
use crate::time_zone::{ClockStyle, Zone};
use crate::vfs_bridge::{ContainerMount, MountMode};
use crate::wgsl_pipeline::json_escape_into;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const MAX_JSON_DEPTH: usize = 32;
const MAX_SERIAL_TAIL_BYTES: usize = 3200;

/// Appends the 64-character lowercase hexadecimal representation of a SHA-256 digest into `out`.
#[inline]
pub fn write_hex_lower_32(out: &mut String, digest: &[u8; 32]) {
    let mut buf = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_single_quoted(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push('\'');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Appends `{"ok":false,"error":"<err>"}\n` with `"` normalized to `'` directly into `out`.
pub fn write_error_json_single_quoted(out: &mut String, err: &str) {
    out.reserve(25 + err.len());
    out.push_str("{\"ok\":false,\"error\":\"");
    push_single_quoted(out, err);
    out.push_str("\"}\n");
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Normalized ZIM archive search mode parsed without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZimSearchMode {
    /// Prefix binary search over the title index.
    Prefix,
    /// Full-text Xapian search with fallback to title search.
    Fulltext,
    /// Combined exact/prefix title lookup and Xapian title search.
    Auto,
}

impl ZimSearchMode {
    /// Parses an optional query mode string case-insensitively without allocating.
    #[inline]
    pub fn parse(raw: Option<&str>) -> Self {
        let trimmed = raw.unwrap_or("auto").trim();
        if trimmed.eq_ignore_ascii_case("prefix") {
            Self::Prefix
        } else if trimmed.eq_ignore_ascii_case("fulltext") {
            Self::Fulltext
        } else {
            Self::Auto
        }
    }

    /// Returns the canonical lowercase mode string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::Fulltext => "fulltext",
            Self::Auto => "auto",
        }
    }
}

/// Reusable scratch buffers for zero-allocation ZIM title query variant generation.
#[derive(Clone, Debug, Default)]
pub struct ZimQueryScratch {
    lower: String,
    titlecase: String,
}

/// Borrowed view of deduplicated ZIM title search variants (`orig`, `Titlecase`, `lower`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZimQueryVariants<'a> {
    lower: &'a str,
    variants: [&'a str; 3],
    len: usize,
}

impl<'a> ZimQueryVariants<'a> {
    /// Returns the ASCII-lowercased query string.
    #[inline]
    pub fn lower(&self) -> &'a str {
        self.lower
    }

    /// Returns the deduplicated query variants in search priority order.
    #[inline]
    pub fn variants(&self) -> &[&'a str] {
        &self.variants[..self.len]
    }
}

impl ZimQueryScratch {
    /// Creates an empty scratch buffer with zero initial allocation.
    pub const fn new() -> Self {
        Self {
            lower: String::new(),
            titlecase: String::new(),
        }
    }

    /// Populates reusable buffers and returns deduplicated variants for `trimmed_query`.
    pub fn prepare<'a>(&'a mut self, trimmed_query: &'a str) -> ZimQueryVariants<'a> {
        self.lower.clear();
        self.lower.push_str(trimmed_query);
        self.lower.make_ascii_lowercase();

        self.titlecase.clear();
        let mut chars = trimmed_query.chars();
        if let Some(first) = chars.next() {
            let rest = chars.as_str();
            if first.is_ascii() {
                let up = first.to_ascii_uppercase();
                if up != first {
                    self.titlecase.reserve(trimmed_query.len());
                    self.titlecase.push(up);
                    self.titlecase.push_str(rest);
                }
            } else {
                self.titlecase.reserve(trimmed_query.len());
                for uc in first.to_uppercase() {
                    self.titlecase.push(uc);
                }
                self.titlecase.push_str(rest);
            }
        }

        let mut variants = [trimmed_query, "", ""];
        let mut len = 1usize;
        if !self.titlecase.is_empty() && self.titlecase.as_str() != variants[0] {
            variants[len] = self.titlecase.as_str();
            len += 1;
        }
        let lower_str = self.lower.as_str();
        if variants[..len].iter().all(|&v| v != lower_str) {
            variants[len] = lower_str;
            len += 1;
        }
        ZimQueryVariants {
            lower: lower_str,
            variants,
            len,
        }
    }
}

/// Returns `true` when `name` has a non-empty base name and an ASCII case-insensitive `.zim` suffix.
#[inline]
pub fn is_zim_filename(name: &str) -> bool {
    let nb = name.as_bytes();
    nb.len() > 4 && nb[nb.len() - 4..].eq_ignore_ascii_case(b".zim")
}

/// Returns `true` when `haystack` contains `needle` ignoring ASCII case without heap allocation.
#[inline]
pub fn contains_ascii_ignore_case_raw(haystack: &str, needle: &str) -> bool {
    let nb = needle.as_bytes();
    if nb.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    let nlen = nb.len();
    if nlen > hb.len() {
        return false;
    }
    let first_lo = nb[0].to_ascii_lowercase();
    let first_hi = nb[0].to_ascii_uppercase();
    let last_start = hb.len() - nlen;
    let mut i = 0usize;
    while i <= last_start {
        let b = hb[i];
        if b == first_lo || b == first_hi {
            let mut j = 1usize;
            while j < nlen && hb[i + j].eq_ignore_ascii_case(&nb[j]) {
                j += 1;
            }
            if j == nlen {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Borrowed ZIM archive catalog metadata for zero-allocation selection and ranking.
#[derive(Clone, Copy, Debug)]
pub struct ZimCatalogEntry<'a> {
    /// Mounted filesystem path of the `.zim` file.
    pub path: &'a str,
    /// Basename of the `.zim` file.
    pub filename: &'a str,
    /// Metadata title stored inside the archive.
    pub title: &'a str,
    /// Metadata date string (`YYYY-MM`).
    pub date: &'a str,
    /// Total file size in bytes.
    pub size_bytes: u64,
    /// Whether an embedded Xapian title index is present.
    pub has_title_xapian: bool,
}

/// Selects the best matching archive index for `selector` from any item slice without allocating.
///
/// Exact path or filename matches win first; otherwise matches are ranked by full-edition
/// (`_all_`), newest `date`, presence of Xapian title index, and `size_bytes`, preserving
/// catalog order on ties.
pub fn resolve_zim_archive_index_by<'a, T>(
    items: &'a [T],
    selector: &str,
    mut view: impl FnMut(&'a T) -> ZimCatalogEntry<'a>,
) -> Option<usize> {
    if items.is_empty() {
        return None;
    }
    let sel = selector.trim();
    if sel.is_empty() {
        return Some(0);
    }

    let mut best: Option<(usize, bool, &'a str, bool, u64)> = None;
    for (idx, item) in items.iter().enumerate() {
        let z = view(item);
        if z.path.eq_ignore_ascii_case(sel) || z.filename.eq_ignore_ascii_case(sel) {
            return Some(idx);
        }
        if !contains_ascii_ignore_case_raw(z.filename, sel)
            && !contains_ascii_ignore_case_raw(z.title, sel)
        {
            continue;
        }
        let cand = (
            z.filename.contains("_all_"),
            z.date,
            z.has_title_xapian,
            z.size_bytes,
        );
        let better = match best {
            None => true,
            Some((_, b_all, b_date, b_xapian, b_size)) => cand > (b_all, b_date, b_xapian, b_size),
        };
        if better {
            best = Some((idx, cand.0, cand.1, cand.2, cand.3));
        }
    }
    best.map(|(idx, _, _, _, _)| idx)
}

/// Selects the best matching archive index for `selector` without allocating.
pub fn resolve_zim_archive_index(entries: &[ZimCatalogEntry<'_>], selector: &str) -> Option<usize> {
    resolve_zim_archive_index_by(entries, selector, |e| *e)
}

#[inline]
fn archive_stem(filename: &str) -> &str {
    filename
        .rsplit_once('_')
        .map(|(stem, _)| stem)
        .unwrap_or(filename)
}

/// Selects up to `N` newest/largest ZIM archives with case-insensitively unique stems into `out`
/// from any item slice without heap allocation.
pub fn select_top_zim_archives_by<'a, T, const N: usize>(
    items: &'a [T],
    out: &mut [usize; N],
    mut view: impl FnMut(&'a T) -> ZimCatalogEntry<'a>,
) -> usize {
    let mut picked = 0usize;
    let mut picked_stems = [""; N];
    let mut picked_dates = [""; N];
    let mut picked_sizes = [0u64; N];

    for (idx, item) in items.iter().enumerate() {
        let z = view(item);
        let stem = archive_stem(z.filename);

        if let Some(dup_pos) = picked_stems[..picked]
            .iter()
            .position(|prev| prev.eq_ignore_ascii_case(stem))
        {
            if (z.date, z.size_bytes) <= (picked_dates[dup_pos], picked_sizes[dup_pos]) {
                continue;
            }
            // Promote updated stem entry into sorted order by removing the older slot first.
            let mut k = dup_pos;
            while k + 1 < picked {
                out[k] = out[k + 1];
                picked_stems[k] = picked_stems[k + 1];
                picked_dates[k] = picked_dates[k + 1];
                picked_sizes[k] = picked_sizes[k + 1];
                k += 1;
            }
            picked -= 1;
        }

        let mut insert_pos = picked;
        while insert_pos > 0
            && (z.date, z.size_bytes) > (picked_dates[insert_pos - 1], picked_sizes[insert_pos - 1])
        {
            insert_pos -= 1;
        }
        if insert_pos >= N {
            continue;
        }
        let new_picked = (picked + 1).min(N);
        let mut shift = new_picked - 1;
        while shift > insert_pos {
            out[shift] = out[shift - 1];
            picked_stems[shift] = picked_stems[shift - 1];
            picked_dates[shift] = picked_dates[shift - 1];
            picked_sizes[shift] = picked_sizes[shift - 1];
            shift -= 1;
        }
        out[insert_pos] = idx;
        picked_stems[insert_pos] = stem;
        picked_dates[insert_pos] = z.date;
        picked_sizes[insert_pos] = z.size_bytes;
        picked = new_picked;
    }
    picked
}

/// Selects up to `N` newest/largest ZIM archives with case-insensitively unique stems into `out`.
pub fn select_top_zim_archives<const N: usize>(
    entries: &[ZimCatalogEntry<'_>],
    out: &mut [usize; N],
) -> usize {
    select_top_zim_archives_by(entries, out, |e| *e)
}

/// Verified offline toolchain catalog summary stored inside the kernel scan slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedToolchainCatalog {
    /// Rustc release version string.
    pub release: String,
    /// Rustc commit hash string.
    pub commit: String,
    /// Total verified bytes across catalog files.
    pub verified_bytes: usize,
    /// Number of verified files in the catalog.
    pub files: usize,
    /// Whether `bin/rustc` was present.
    pub compiler_present: bool,
    /// Whether `bin/ld` was present.
    pub linker_present: bool,
}

/// Borrowed view of a toolchain verification scan status for zero-DOM JSON encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolchainScanView<'a> {
    /// Verification is still running.
    Running,
    /// Verification succeeded with the verified catalog metadata.
    Verified(&'a VerifiedToolchainCatalog),
    /// Verification was cancelled.
    Cancelled,
    /// Verification failed with an error string.
    Failed(&'a str),
}

impl ToolchainScanView<'_> {
    /// Returns the wire `"state"` string for this status.
    #[inline]
    pub const fn state_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Verified(_) => "verified",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
        }
    }
}

/// Streams a toolchain scan status JSON object into `out` in canonical alphabetical key order.
pub fn write_toolchain_scan_status_json(
    out: &mut String,
    id: u64,
    target: &str,
    state: ToolchainScanView<'_>,
) {
    match state {
        ToolchainScanView::Running => {
            out.reserve(36);
            out.push_str("{\"id\":");
            push_u64_dec(out, id);
            out.push_str(",\"state\":\"running\"}");
        }
        ToolchainScanView::Cancelled => {
            out.reserve(38);
            out.push_str("{\"id\":");
            push_u64_dec(out, id);
            out.push_str(",\"state\":\"cancelled\"}");
        }
        ToolchainScanView::Failed(reason) => {
            out.reserve(48 + reason.len());
            out.push_str("{\"error\":\"");
            push_json_escape_strict(out, reason);
            out.push_str("\",\"id\":");
            push_u64_dec(out, id);
            out.push_str(",\"state\":\"failed\"}");
        }
        ToolchainScanView::Verified(cat) => {
            out.reserve(180 + cat.commit.len() + cat.release.len() + target.len());
            out.push_str("{\"id\":");
            push_u64_dec(out, id);
            out.push_str(",\"result\":{\"commit\":\"");
            push_json_escape_strict(out, &cat.commit);
            out.push_str("\",\"compiler_present\":");
            push_bool(out, cat.compiler_present);
            out.push_str(",\"files\":");
            push_u64_dec(out, cat.files as u64);
            out.push_str(",\"linker_present\":");
            push_bool(out, cat.linker_present);
            out.push_str(",\"rustc\":\"");
            push_json_escape_strict(out, &cat.release);
            out.push_str("\",\"target\":\"");
            push_json_escape_strict(out, target);
            out.push_str("\",\"verified_bytes\":");
            push_u64_dec(out, cat.verified_bytes as u64);
            out.push_str("},\"state\":\"verified\"}");
        }
    }
}

/// Classification of a file beneath `lib/rustlib/<target>/lib/` without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysrootLibKind {
    /// `libcore-*` file (`is_rlib` distinguishes `.rlib` archives from metadata/other files).
    Core {
        /// True when the filename ends with `.rlib`.
        is_rlib: bool,
    },
    /// `libcompiler_builtins-*` file.
    CompilerBuiltins {
        /// True when the filename ends with `.rlib`.
        is_rlib: bool,
    },
    /// `libcranos_hosted-*` file.
    CranosHosted,
    /// `libcranos_runtime-*` file.
    CranosRuntime,
    /// Any other file under `lib/rustlib/<target>/lib/`.
    Other,
}

/// Classifies `path` under `lib/rustlib/<target>/lib/` with zero heap allocations.
#[inline]
pub fn classify_sysroot_lib_path(path: &str, target: &str) -> Option<SysrootLibKind> {
    let rest = path
        .strip_prefix("lib/rustlib/")?
        .strip_prefix(target)?
        .strip_prefix("/lib/")?;
    if rest.starts_with("libcore-") {
        Some(SysrootLibKind::Core {
            is_rlib: rest.ends_with(".rlib"),
        })
    } else if rest.starts_with("libcompiler_builtins-") {
        Some(SysrootLibKind::CompilerBuiltins {
            is_rlib: rest.ends_with(".rlib"),
        })
    } else if rest.starts_with("libcranos_hosted-") {
        Some(SysrootLibKind::CranosHosted)
    } else if rest.starts_with("libcranos_runtime-") {
        Some(SysrootLibKind::CranosRuntime)
    } else {
        Some(SysrootLibKind::Other)
    }
}

/// Borrowed snapshot of all fields emitted by `GET /boot/status`.
#[derive(Clone, Copy, Debug)]
pub struct BootSlotsStatusView<'a> {
    /// Active slot label (`"A"`, `"B"`, `"Stable"`).
    pub active_slot: &'a str,
    /// Effective active software watchdog timeout in seconds.
    pub watchdog_secs: u64,
    /// Configured explicit watchdog timeout in seconds.
    pub explicit_watchdog_secs: u64,
    /// Configured trial watchdog timeout in seconds.
    pub trial_watchdog_secs: u64,
    /// Whether `CRANOS_B.ELF` exists on the ESP.
    pub slot_b_present: bool,
    /// Whether `SLOTB.MET` decoded cleanly.
    pub meta_present: bool,
    /// Remaining trial attempts (0 when promoted or cleared).
    pub tries: u8,
    /// Whether the Slot B candidate matches the active promoted image.
    pub promoted: bool,
    /// Candidate image size in bytes.
    pub size: usize,
    /// Candidate image SHA-256 digest when `SLOTB.MET` is present.
    pub sha256: Option<&'a [u8; 32]>,
    /// Whether automatic rollback is currently armed.
    pub rollback_armed: bool,
    /// Booted kernel update generation.
    pub generation: u64,
    /// Whether the current boot is a trial boot.
    pub trial_boot: bool,
    /// Whether the current trial passed health checks and has not been invalidated.
    pub healthy_trial: bool,
    /// Active kernel SHA-256 digest from boot info.
    pub active_kernel_sha256: Option<&'a [u8; 32]>,
    /// Newest verified Stable bank generation.
    pub stable_generation: u64,
    /// Newest verified Stable bank SHA-256 digest.
    pub stable_sha256: Option<&'a [u8; 32]>,
    /// Hardware watchdog driver label.
    pub hw_watchdog: &'a str,
    /// Optional hardware watchdog PCI `(bus, device, function)`.
    pub hw_watchdog_bdf: Option<(u8, u8, u8)>,
    /// Whether the hardware watchdog is armed.
    pub hw_watchdog_armed: bool,
    /// Hardware watchdog timeout in seconds.
    pub hw_watchdog_timeout_secs: u64,
    /// Whether the hardware watchdog fired on the previous boot.
    pub hw_watchdog_fired_prev: bool,
    /// Total hardware watchdog pet count.
    pub hw_watchdog_pets: u64,
}

/// Streams the complete 23-field `/boot/status` JSON document + trailing newline into `out`.
pub fn write_boot_slots_status_json(out: &mut String, v: &BootSlotsStatusView<'_>) {
    out.reserve(640 + v.active_slot.len() + v.hw_watchdog.len());
    out.push_str("{\"active_slot\":\"");
    out.push_str(v.active_slot);
    out.push_str("\",\"immutable_slot\":\"A\",\"watchdog_secs\":");
    push_u64_dec(out, v.watchdog_secs);
    out.push_str(",\"explicit_watchdog_secs\":");
    push_u64_dec(out, v.explicit_watchdog_secs);
    out.push_str(",\"trial_watchdog_secs\":");
    push_u64_dec(out, v.trial_watchdog_secs);
    out.push_str(",\"slot_b_present\":");
    push_bool(out, v.slot_b_present);
    out.push_str(",\"meta_present\":");
    push_bool(out, v.meta_present);
    out.push_str(",\"tries\":");
    push_u64_dec(out, u64::from(v.tries));
    out.push_str(",\"promoted\":");
    push_bool(out, v.promoted);
    out.push_str(",\"size\":");
    push_u64_dec(out, v.size as u64);
    out.push_str(",\"sha256\":\"");
    if let Some(d) = v.sha256 {
        write_hex_lower_32(out, d);
    }
    out.push_str("\",\"rollback_armed\":");
    push_bool(out, v.rollback_armed);
    out.push_str(",\"generation\":");
    push_u64_dec(out, v.generation);
    out.push_str(",\"trial_boot\":");
    push_bool(out, v.trial_boot);
    out.push_str(",\"healthy_trial\":");
    push_bool(out, v.healthy_trial);
    out.push_str(",\"active_kernel_sha256\":\"");
    if let Some(d) = v.active_kernel_sha256 {
        write_hex_lower_32(out, d);
    }
    out.push_str("\",\"stable_generation\":");
    push_u64_dec(out, v.stable_generation);
    out.push_str(",\"stable_sha256\":\"");
    if let Some(d) = v.stable_sha256 {
        write_hex_lower_32(out, d);
    }
    out.push_str("\",\"hw_watchdog\":\"");
    out.push_str(v.hw_watchdog);
    out.push_str("\",\"hw_watchdog_bdf\":");
    match v.hw_watchdog_bdf {
        Some((b, d, f)) => {
            out.push('"');
            push_hex_u8(out, b);
            out.push(':');
            push_hex_u8(out, d);
            out.push('.');
            push_u64_dec(out, u64::from(f));
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"hw_watchdog_armed\":");
    push_bool(out, v.hw_watchdog_armed);
    out.push_str(",\"hw_watchdog_timeout_secs\":");
    push_u64_dec(out, v.hw_watchdog_timeout_secs);
    out.push_str(",\"hw_watchdog_fired_prev\":");
    push_bool(out, v.hw_watchdog_fired_prev);
    out.push_str(",\"hw_watchdog_pets\":");
    push_u64_dec(out, v.hw_watchdog_pets);
    out.push_str("}\n");
}

/// Streams canonical `SLOTB.MET` contents directly into `out`.
pub fn write_candidate_meta_into(out: &mut String, tries: u8, size: usize, sha256: &[u8; 32]) {
    out.reserve(128);
    out.push_str("tries=");
    push_u64_dec(out, u64::from(tries));
    out.push('/');
    push_u64_dec(out, u64::from(tries));
    out.push_str("\npromoted=0\nsize=");
    push_u64_dec(out, size as u64);
    out.push_str("\nsha256=");
    write_hex_lower_32(out, sha256);
    out.push('\n');
}

/// Rewrites `SLOTB.MET` text with decremented `next_tries` directly into `out`.
pub fn decrement_trial_meta_into(
    raw_text: &str,
    next_tries: u8,
    out: &mut String,
) -> Result<(), &'static str> {
    out.clear();
    out.reserve(raw_text.len());
    let mut patched = false;
    for line in raw_text.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some((key, val)) = trimmed.split_once('=')
            && key.trim() == "tries"
        {
            let eol = if line.ends_with("\r\n") {
                "\r\n"
            } else if line.ends_with('\n') {
                "\n"
            } else {
                ""
            };
            out.push_str("tries=");
            push_u64_dec(out, u64::from(next_tries));
            if val.trim().contains('/') {
                out.push('/');
                push_u64_dec(out, u64::from(next_tries));
            }
            out.push_str(eol);
            patched = true;
        } else {
            out.push_str(line);
        }
    }
    if !patched {
        return Err("SLOTB.MET missing tries field");
    }
    Ok(())
}

/// Streams the `/boot/arm` JSON response + trailing newline directly into `out`.
pub fn write_boot_slot_armed_json(
    out: &mut String,
    tries: u8,
    size: usize,
    sha256: &[u8; 32],
    note: &str,
) {
    out.reserve(144 + note.len());
    out.push_str("{\"ok\":true,\"slot\":\"B\",\"tries\":");
    push_u64_dec(out, u64::from(tries));
    out.push_str(",\"promoted\":false,\"size\":");
    push_u64_dec(out, size as u64);
    out.push_str(",\"sha256\":\"");
    write_hex_lower_32(out, sha256);
    out.push_str("\",\"note\":\"");
    push_single_quoted(out, note);
    out.push_str("\"}\n");
}

/// Streams the `/boot/promote` JSON response + trailing newline directly into `out`.
pub fn write_boot_slot_promoted_json(
    out: &mut String,
    generation: u64,
    size: usize,
    sha256: &[u8; 32],
) {
    out.reserve(144);
    out.push_str("{\"ok\":true,\"slot\":\"B\",\"promoted\":true,\"generation\":");
    push_u64_dec(out, generation);
    out.push_str(",\"size\":");
    push_u64_dec(out, size as u64);
    out.push_str(",\"sha256\":\"");
    write_hex_lower_32(out, sha256);
    out.push_str("\"}\n");
}

/// Streams the `/boot/clear` JSON response + trailing newline directly into `out`.
pub fn write_boot_slot_cleared_json(out: &mut String, note: &str) {
    out.reserve(48 + note.len());
    out.push_str("{\"ok\":true,\"active_next\":\"A\",\"note\":\"");
    push_single_quoted(out, note);
    out.push_str("\"}\n");
}

/// Streams the `/tool` `boot_slots` JSON envelope + trailing newline directly into `out`.
pub fn write_boot_slot_tool_reply_json(out: &mut String, tool: &str, display: &str, result: &str) {
    out.reserve(48 + tool.len() + display.len() + result.len());
    out.push_str("{\"ok\":true,\"tool\":\"");
    push_json_escape_loose(out, tool);
    out.push_str("\",\"display\":\"");
    push_json_escape_loose(out, display);
    out.push_str("\",\"result\":\"");
    push_json_escape_loose(out, result);
    out.push_str("\"}\n");
}

/// Streams the `pinned_builds_report` summary text directly into `out`.
pub fn write_pinned_builds_report<I, J, S>(out: &mut String, builds: I)
where
    I: IntoIterator<Item = (u64, J)>,
    I::IntoIter: ExactSizeIterator,
    J: IntoIterator<Item = (S, usize, bool)>,
    S: AsRef<str>,
{
    let iter = builds.into_iter();
    let count = iter.len();
    if count == 0 {
        out.push_str("pinned_builds=0");
        return;
    }
    out.reserve(24 + count * 64);
    out.push_str("pinned_builds=");
    push_u64_dec(out, count as u64);
    for (id, items) in iter {
        out.push_str("\n  build_id=");
        push_u64_dec(out, id);
        out.push(':');
        for (name, bytes, is_kernel) in items {
            out.push(' ');
            out.push_str(name.as_ref());
            out.push('(');
            push_u64_dec(out, bytes as u64);
            out.push_str(if is_kernel {
                "B,kind=kernel)"
            } else {
                "B,kind=elf)"
            });
        }
    }
}

#[inline]
fn clean_serial_line(line: &str) -> Option<&str> {
    let trimmed = line.trim_end_matches('\r');
    if trimmed.is_empty() {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes[0] == b'[' {
        let limit = bytes.len().min(17);
        let mut i = 1usize;
        while i + 1 < limit {
            if bytes[i] == b']' && bytes[i + 1] == b' ' {
                return Some(&trimmed[i + 2..]);
            }
            i += 1;
        }
    }
    Some(trimmed)
}

fn format_linux_serial_str_into(text: &str, out: &mut String) {
    let body = text
        .find("CRANOS_BUILDER_INIT")
        .map_or(text, |i| &text[i..]);

    if body.len() <= MAX_SERIAL_TAIL_BYTES {
        out.reserve(body.len());
        let mut first = true;
        for line in body.split('\n') {
            if let Some(cleaned) = clean_serial_line(line) {
                if !first {
                    out.push('\n');
                }
                out.push_str(cleaned);
                first = false;
            }
        }
        return;
    }

    // Walk backwards from the end so logs larger than 3200 bytes only inspect the tail.
    let bytes = body.as_bytes();
    let mut end = bytes.len();
    let mut acc = 0usize;
    let mut tail_start_off = 0usize;
    let mut leading_nl = false;
    let mut skip_in_first = 0usize;
    let mut truncated = false;
    let mut have_tail_line = false;

    while end > 0 {
        let mut nl = end;
        while nl > 0 && bytes[nl - 1] != b'\n' {
            nl -= 1;
        }
        let line = &body[nl..end];
        let next_end = nl.saturating_sub(1);
        if let Some(cleaned) = clean_serial_line(line) {
            if !have_tail_line {
                if cleaned.len() > MAX_SERIAL_TAIL_BYTES {
                    tail_start_off = nl;
                    skip_in_first = cleaned.len() - MAX_SERIAL_TAIL_BYTES;
                    truncated = true;
                    break;
                }
                acc = cleaned.len();
                tail_start_off = nl;
                have_tail_line = true;
            } else {
                let with_nl = acc + 1;
                if with_nl >= MAX_SERIAL_TAIL_BYTES {
                    truncated = true;
                    if with_nl == MAX_SERIAL_TAIL_BYTES {
                        leading_nl = true;
                    }
                    break;
                }
                let next_acc = with_nl + cleaned.len();
                if next_acc > MAX_SERIAL_TAIL_BYTES {
                    tail_start_off = nl;
                    skip_in_first = next_acc - MAX_SERIAL_TAIL_BYTES;
                    truncated = true;
                    break;
                }
                acc = next_acc;
                tail_start_off = nl;
            }
        }
        end = next_end;
    }

    if !have_tail_line && !truncated {
        return;
    }

    if !truncated {
        out.reserve(acc);
        let mut first = true;
        for line in body[tail_start_off..].split('\n') {
            if let Some(cleaned) = clean_serial_line(line) {
                if !first {
                    out.push('\n');
                }
                out.push_str(cleaned);
                first = false;
            }
        }
        return;
    }

    out.reserve(3 + MAX_SERIAL_TAIL_BYTES);
    out.push_str("...");
    let mut first = true;
    for line in body[tail_start_off..].split('\n') {
        if let Some(cleaned) = clean_serial_line(line) {
            if first {
                first = false;
                if leading_nl {
                    out.push('\n');
                    out.push_str(cleaned);
                } else {
                    let mut start = skip_in_first;
                    while start < cleaned.len() && !cleaned.is_char_boundary(start) {
                        start += 1;
                    }
                    out.push_str(&cleaned[start..]);
                }
            } else {
                out.push('\n');
                out.push_str(cleaned);
            }
        }
    }
}

/// Cleans and tail-truncates Linux builder VM serial output into `out` without intermediate `Vec`/`join`.
pub fn format_linux_serial_into(raw: &[u8], out: &mut String) {
    out.clear();
    match String::from_utf8_lossy(raw) {
        Cow::Borrowed(text) => format_linux_serial_str_into(text, out),
        Cow::Owned(text) => format_linux_serial_str_into(&text, out),
    }
}

/// Borrowed provenance metadata for a frozen native build.
#[derive(Clone, Copy, Debug)]
pub struct FrozenProvenance<'a> {
    /// Source archive digest.
    pub source: &'a [u8; 32],
    /// Source snapshot digest.
    pub snapshot: &'a [u8; 32],
    /// Toolchain pin digest.
    pub pin: &'a [u8; 32],
    /// Total compiled unit count.
    pub units: usize,
    /// Number of v3 macro expansions.
    pub macro_count: usize,
    /// Number of inline proc-macro workers.
    pub inline_macro_count: usize,
    /// Number of verified generated input files.
    pub generated_files: usize,
    /// Peak live macro worker bytes across compilation stages.
    pub peak_live_macro_bytes: usize,
}

/// Streams frozen build provenance metadata into `out` with zero temporary hex `String`s.
pub fn write_frozen_provenance(out: &mut String, p: &FrozenProvenance<'_>) {
    out.reserve(280);
    out.push_str(" frozen=");
    write_hex_lower_32(out, p.source);
    out.push_str(" snapshot=");
    write_hex_lower_32(out, p.snapshot);
    out.push_str(" toolchain=");
    write_hex_lower_32(out, p.pin);
    out.push_str(" units=");
    push_u64_dec(out, p.units as u64);
    if p.macro_count > 0 {
        out.push_str(" macros=");
        push_u64_dec(out, p.macro_count as u64);
    }
    if p.inline_macro_count > 0 {
        out.push_str(" proc_macros=");
        push_u64_dec(out, p.inline_macro_count as u64);
    }
    if p.generated_files > 0 {
        out.push_str(" gen_files=");
        push_u64_dec(out, p.generated_files as u64);
    }
    if p.peak_live_macro_bytes > 0 {
        out.push_str(" macro_peak_kib=");
        push_u64_dec(out, p.peak_live_macro_bytes.div_ceil(1024) as u64);
    }
}

/// Appends `" {role}_build={build_id} {role}_sha256={hex}"` into `out` without temporary allocations.
pub fn append_tool_provenance(out: &mut String, role: &str, build_id: u64, sha256: &[u8; 32]) {
    out.reserve(role.len() * 2 + 100);
    out.push(' ');
    out.push_str(role);
    out.push_str("_build=");
    push_u64_dec(out, build_id);
    out.push(' ');
    out.push_str(role);
    out.push_str("_sha256=");
    write_hex_lower_32(out, sha256);
}

/// Borrowed snapshot of all fields emitted by `run_native_cargo_pipeline_probe_json`.
#[derive(Clone, Copy, Debug)]
pub struct CargoPipelineProbeView<'a> {
    /// Number of Linux guest launches used (always 0 for native probe).
    pub linux_guest_launches: u64,
    /// Total build graph compilation units.
    pub total_units: usize,
    /// Total topological waves.
    pub total_waves: usize,
    /// Units compiled on cold run 1.
    pub first_run_compiled_units: usize,
    /// Units served from cache on run 1.
    pub first_run_cached_units: usize,
    /// Units compiled on warm run 2.
    pub second_run_compiled_units: usize,
    /// Units served from cache on warm run 2.
    pub second_run_cached_units: usize,
    /// Archive members loaded by the native linker.
    pub archive_members_loaded: usize,
    /// Linked ELF64 binary size in bytes.
    pub elf_bytes: usize,
    /// Linked ELF64 SHA-256 digest.
    pub elf_sha256: &'a [u8; 32],
    /// Whether run 1 and run 2 produced bit-identical outputs.
    pub elf_sha256_deterministic: bool,
    /// Number of planned Ring-3 loader regions.
    pub loader_regions: usize,
    /// Serialized `CRNART01` cache size in bytes.
    pub crnart01_bytes: usize,
    /// Number of entries reloaded from `CRNART01`.
    pub crnart01_entries: usize,
    /// Whether 1-bit tamper injection was rejected.
    pub crnart01_tamper_rejected: bool,
    /// Ring-3 process exit code.
    pub ring3_exit_code: i32,
    /// Optional Ring-3 fault vector.
    pub ring3_fault_vector: Option<u64>,
    /// Ring-3 syscall count.
    pub ring3_syscalls: u64,
    /// Remaining worker process allocated bytes after exit.
    pub allocated_bytes: usize,
    /// Captured Ring-3 stdout text.
    pub ring3_stdout: &'a str,
}

/// Streams the native Cargo pipeline probe JSON + trailing newline directly into `out`.
pub fn write_cargo_pipeline_probe_json(out: &mut String, v: &CargoPipelineProbeView<'_>) {
    out.reserve(560 + v.ring3_stdout.len());
    out.push_str("{\"ok\":true,\"linux_guest_launches\":");
    push_u64_dec(out, v.linux_guest_launches);
    out.push_str(",\"total_units\":");
    push_u64_dec(out, v.total_units as u64);
    out.push_str(",\"total_waves\":");
    push_u64_dec(out, v.total_waves as u64);
    out.push_str(",\"first_run_compiled_units\":");
    push_u64_dec(out, v.first_run_compiled_units as u64);
    out.push_str(",\"first_run_cached_units\":");
    push_u64_dec(out, v.first_run_cached_units as u64);
    out.push_str(",\"second_run_compiled_units\":");
    push_u64_dec(out, v.second_run_compiled_units as u64);
    out.push_str(",\"second_run_cached_units\":");
    push_u64_dec(out, v.second_run_cached_units as u64);
    out.push_str(",\"archive_members_loaded\":");
    push_u64_dec(out, v.archive_members_loaded as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(out, v.elf_bytes as u64);
    out.push_str(",\"elf_sha256\":\"");
    write_hex_lower_32(out, v.elf_sha256);
    out.push_str("\",\"elf_sha256_deterministic\":");
    push_bool(out, v.elf_sha256_deterministic);
    out.push_str(",\"loader_regions\":");
    push_u64_dec(out, v.loader_regions as u64);
    out.push_str(",\"crnart01_bytes\":");
    push_u64_dec(out, v.crnart01_bytes as u64);
    out.push_str(",\"crnart01_entries\":");
    push_u64_dec(out, v.crnart01_entries as u64);
    out.push_str(",\"crnart01_tamper_rejected\":");
    push_bool(out, v.crnart01_tamper_rejected);
    out.push_str(",\"ring3_exit_code\":");
    let _ = write!(out, "{}", v.ring3_exit_code);
    out.push_str(",\"ring3_fault_vector\":");
    match v.ring3_fault_vector {
        Some(vec_num) => push_u64_dec(out, vec_num),
        None => out.push_str("null"),
    }
    out.push_str(",\"ring3_syscalls\":");
    push_u64_dec(out, v.ring3_syscalls);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, v.allocated_bytes as u64);
    out.push_str(",\"ring3_stdout\":\"");
    json_escape_into(v.ring3_stdout, out);
    out.push_str("\"}\n");
}

/// Borrowed view of the active background preparation job for `prepare::status_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareJobView<'a> {
    /// Prepared app key string.
    pub app_key: &'a str,
    /// Current preparation phase label (`"waits"`, `"starts"`, `"saves"`, `"ends"`).
    pub step: &'a str,
    /// Guest surface identifier.
    pub surface: u64,
}

/// Writes the `{"now":...` prefix of `prepare::status_json` directly into `out`.
pub fn write_prepare_now_prefix(out: &mut String, now: Option<PrepareJobView<'_>>) {
    out.push_str("{\"now\":");
    match now {
        None => out.push_str("null"),
        Some(job) => {
            out.push_str("{\"app_key\":");
            let _ = write!(out, "{:?}", job.app_key);
            out.push_str(",\"step\":\"");
            out.push_str(job.step);
            out.push_str("\",\"surface\":");
            push_u64_dec(out, job.surface);
            out.push('}');
        }
    }
}

/// Writes the `,"tried":[...]}` suffix of `prepare::status_json` directly into `out`.
pub fn write_prepare_tried_suffix<I, S>(out: &mut String, tried: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    out.push_str(",\"tried\":[");
    for (i, key) in tried.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{:?}", key.as_ref());
    }
    out.push_str("]}");
}

/// Streams the full `prepare::status_json` document directly into `out`.
pub fn write_prepare_status_json<I, S>(out: &mut String, now: Option<PrepareJobView<'_>>, tried: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    write_prepare_now_prefix(out, now);
    write_prepare_tried_suffix(out, tried);
}

#[inline]
fn fnv1a_update(mut hash: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        hash = (hash ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    hash
}

/// Computes the exact FNV-1a settings hash for a catalog entry without cloning `Entry` or
/// running round-trip catalog parsing.
///
/// The result matches `format_catalog(&[unnamed])` (with `label = "x"`) byte-for-byte on every
/// valid catalog entry while reusing `scratch` with zero steady-state allocations.
pub fn prepare_entry_settings_hash(entry: &Entry, scratch: &mut String) -> u32 {
    scratch.clear();
    format_entry_into(entry, scratch);
    let label_trimmed_len = entry.label.trim().len();
    let prefix_len = scratch.len().saturating_sub(label_trimmed_len);
    let mut hash = 0x811c_9dc5u32;
    if !entry.keep_memory {
        hash = fnv1a_update(hash, b"#keep-memory=off\n");
    }
    hash = fnv1a_update(hash, &scratch.as_bytes()[..prefix_len]);
    hash = fnv1a_update(hash, b"x\n");
    hash.max(1)
}

/// Returns `true` when any field of `Entry` other than `label` and `keep_memory` differs,
/// avoiding an `Entry::clone()` per catalog row during live container updates.
pub fn entry_changed_beyond_label_and_memory(old: &Entry, new: &Entry) -> bool {
    old.image() != new.image()
        || old.program() != new.program()
        || old.web != new.web
        || old.audio != new.audio
        || old.vfs_ro != new.vfs_ro
        || old.allow_grants != new.allow_grants
        || old.clipboard_policy != new.clipboard_policy
        || old.mounts != new.mounts
        || old.share_group != new.share_group
        || old.home != new.home
        || old.home_dir != new.home_dir
        || old.render != new.render
        || old.nvenc != new.nvenc
        || old.vrbus != new.vrbus
        || old.openvr != new.openvr
        || old.extra != new.extra
        || old.vr_grant != new.vr_grant
        || old.memory_mib != new.memory_mib
        || old.vcpus != new.vcpus
        || old.wine_launch != new.wine_launch
}

#[derive(Clone, Copy, Debug)]
enum TextSlice<'a> {
    Borrowed(&'a str),
    Scratch { start: usize, len: usize },
}

impl<'a> TextSlice<'a> {
    #[inline]
    fn resolve<'b>(&self, scratch_text: &'b str) -> &'b str
    where
        'a: 'b,
    {
        match *self {
            Self::Borrowed(s) => s,
            Self::Scratch { start, len } => &scratch_text[start..start + len],
        }
    }
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn consume_byte(&mut self, want: u8) -> bool {
        if self.peek() == Some(want) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        if self.pos + 4 > self.bytes.len() {
            return Err(());
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(()),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string_slice(&mut self, scratch_text: &mut String) -> Result<TextSlice<'a>, ()> {
        if !self.consume_byte(b'"') {
            return Err(());
        }
        let raw_start = self.pos;
        let mut has_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let raw_end = self.pos;
                self.pos += 1;
                if !has_escape {
                    return Ok(TextSlice::Borrowed(&self.src[raw_start..raw_end]));
                }
                break;
            }
            if b == b'\\' {
                has_escape = true;
                break;
            }
            if b < 0x20 {
                return Err(());
            }
            self.pos += 1;
        }
        if !has_escape {
            return Err(());
        }

        let out_start = scratch_text.len();
        if self.pos > raw_start {
            scratch_text.push_str(&self.src[raw_start..self.pos]);
        }
        loop {
            let Some(&b) = self.bytes.get(self.pos) else {
                return Err(());
            };
            if b == b'"' {
                self.pos += 1;
                let len = scratch_text.len() - out_start;
                return Ok(TextSlice::Scratch {
                    start: out_start,
                    len,
                });
            }
            if b < 0x20 {
                return Err(());
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(());
                };
                self.pos += 1;
                match esc {
                    b'"' => scratch_text.push('"'),
                    b'\\' => scratch_text.push('\\'),
                    b'/' => scratch_text.push('/'),
                    b'b' => scratch_text.push('\u{0008}'),
                    b'f' => scratch_text.push('\u{000C}'),
                    b'n' => scratch_text.push('\n'),
                    b'r' => scratch_text.push('\r'),
                    b't' => scratch_text.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(());
                            }
                            let combined = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(combined).ok_or(())?;
                            scratch_text.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or(())?;
                            scratch_text.push(ch);
                        }
                    }
                    _ => return Err(()),
                }
            } else {
                let chunk_start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb == b'"' || nb == b'\\' || nb < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                scratch_text.push_str(&self.src[chunk_start..self.pos]);
            }
        }
    }

    fn skip_string(&mut self) -> Result<(), ()> {
        if !self.consume_byte(b'"') {
            return Err(());
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(());
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(());
                };
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(());
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        }
                    }
                    _ => return Err(()),
                }
            } else {
                self.pos += 1;
            }
        }
        Err(())
    }

    fn parse_number_span(&mut self) -> Result<(&'a str, bool), ()> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok((&self.src[start..self.pos], is_float))
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Result<(), ()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ()> {
        if depth > MAX_JSON_DEPTH {
            return Err(());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.skip_string(),
            Some(b't') => self.consume_literal(b"true"),
            Some(b'f') => self.consume_literal(b"false"),
            Some(b'n') => self.consume_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number_span().map(|_| ()),
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b']') {
                        return Ok(());
                    }
                    if !self.consume_byte(b',') {
                        return Err(());
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b'}') {
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    if !self.consume_byte(b':') {
                        return Err(());
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b'}') {
                        return Ok(());
                    }
                    if !self.consume_byte(b',') {
                        return Err(());
                    }
                }
            }
            _ => Err(()),
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b't') => self.consume_literal(b"true").map(|()| Some(true)),
            Some(b'f') => self.consume_literal(b"false").map(|()| Some(false)),
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => {
                let (raw, is_float) = self.parse_number_span()?;
                if is_float || raw.starts_with('-') {
                    Ok(None)
                } else {
                    Ok(raw.parse::<u64>().ok())
                }
            }
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }

    fn parse_opt_i64(&mut self) -> Result<Option<i64>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => {
                let (raw, is_float) = self.parse_number_span()?;
                if is_float {
                    Ok(None)
                } else {
                    Ok(raw.parse::<i64>().ok())
                }
            }
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }
}

/// Validation failure returned by [`parse_config_patch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigPatchError {
    /// Body was not valid RFC 8259 JSON.
    InvalidJson,
    /// Top-level JSON value was not an object.
    ExpectedObject,
    /// Top-level JSON object contained zero keys.
    EmptyPatch,
    /// Top-level JSON object contained an unrecognized config key.
    UnknownField(String),
    /// Field-specific validation or pairing error.
    Message(&'static str),
}

impl ConfigPatchError {
    /// Formats the exact error message returned by `POST /config`.
    pub fn into_message(self) -> String {
        match self {
            Self::InvalidJson => String::from("invalid JSON payload"),
            Self::ExpectedObject => String::from("expected JSON object"),
            Self::EmptyPatch => String::from("empty config patch"),
            Self::UnknownField(key) => {
                let mut out = String::with_capacity(22 + key.len());
                out.push_str("unknown config field: ");
                out.push_str(&key);
                out
            }
            Self::Message(msg) => String::from(msg),
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state `POST /config` JSON parsing.
#[derive(Clone, Debug, Default)]
pub struct ConfigPatchScratch {
    text: String,
    dock_apps: Vec<BootApp>,
    keyboard_layouts: Vec<Layout>,
}

impl ConfigPatchScratch {
    /// Creates an empty scratch state with zero pre-allocated capacity.
    pub const fn new() -> Self {
        Self {
            text: String::new(),
            dock_apps: Vec::new(),
            keyboard_layouts: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.text.clear();
        self.dock_apps.clear();
        self.keyboard_layouts.clear();
    }
}

#[derive(Clone, Copy, Debug)]
enum PersistencePatch {
    Clear,
    Set(LaunchPersistence),
}

/// Parsed, validated `POST /config` patch ready to apply to [`SystemConfig`].
#[derive(Clone, Debug)]
pub struct ParsedConfigPatch<'a> {
    vr_runtime: Option<VrRuntimePref>,
    vr_fps: Option<u32>,
    vr_scale_pct: Option<u8>,
    vr_bitrate_mbps: Option<Option<u32>>,
    vr_codec: Option<crate::vr_bus::Codec>,
    vr_predict_poses: Option<bool>,
    vr_floor_offset_mm: Option<i16>,
    container_key: Option<TextSlice<'a>>,
    persistence: Option<PersistencePatch>,
    boot_app: Option<BootApp>,
    boot_on_start: Option<bool>,
    appearance: Option<Appearance>,
    accent: Option<Accent>,
    has_dock: bool,
    time_zone: Option<Option<Zone>>,
    clock: Option<ClockStyle>,
    network_time: Option<bool>,
    has_keyboard_layouts: bool,
    gpu_mode: Option<GpuModePreference>,
    windows_processors: Option<Option<u8>>,
}

impl ParsedConfigPatch<'_> {
    /// Applies every field present in this patch to `cfg` and validates `cfg.vr`.
    pub fn apply(
        &self,
        scratch: &ConfigPatchScratch,
        cfg: &mut SystemConfig,
    ) -> Result<(), &'static str> {
        if let Some(rt) = self.vr_runtime {
            cfg.vr.runtime = rt;
        }
        if let Some(fps) = self.vr_fps {
            cfg.vr.stream.refresh_hz = fps;
        }
        if let Some(pct) = self.vr_scale_pct {
            cfg.vr.stream.scale_pct = pct;
        }
        if let Some(bitrate) = self.vr_bitrate_mbps {
            cfg.vr.stream.bitrate_mbps = bitrate;
        }
        if let Some(codec) = self.vr_codec {
            cfg.vr.stream.preferred_codec = codec;
        }
        if let Some(pred) = self.vr_predict_poses {
            cfg.vr.stream.predict_poses = pred;
        }
        if let Some(mm) = self.vr_floor_offset_mm {
            cfg.vr.floor_offset_mm = mm;
        }
        if let (Some(k), Some(p)) = (self.container_key, self.persistence) {
            let ckey = k.resolve(&scratch.text);
            match p {
                PersistencePatch::Clear => {
                    let _ = cfg.clear_container_persistence(ckey)?;
                }
                PersistencePatch::Set(mode) => cfg.set_container_persistence(ckey, mode)?,
            }
        }
        if let (Some(app), Some(enabled)) = (&self.boot_app, self.boot_on_start) {
            cfg.set_boot_on_start(app.clone(), enabled)?;
        }
        if let Some(appearance) = self.appearance {
            cfg.look.appearance = appearance;
        }
        if let Some(accent) = self.accent {
            cfg.look.accent = accent;
        }
        if self.has_dock {
            for app in cfg.dock.programs() {
                cfg.dock.keep(&app, false)?;
            }
            for app in &scratch.dock_apps {
                cfg.dock.keep(app, true)?;
            }
        }
        if let Some(zone) = self.time_zone {
            cfg.set_zone(zone);
        }
        if let Some(clock) = self.clock {
            cfg.set_clock(clock);
        }
        if let Some(nt) = self.network_time {
            cfg.set_network_time(nt);
        }
        if self.has_keyboard_layouts {
            cfg.set_keyboard_layouts(scratch.keyboard_layouts.clone());
        }
        if let Some(mode) = self.gpu_mode {
            cfg.set_gpu_mode(mode);
        }
        if let Some(count) = self.windows_processors {
            cfg.set_windows_processors(count)?;
        }
        cfg.vr.validate()
    }
}

/// Parses and validates a `POST /config` JSON object without building a `serde_json::Value` DOM.
pub fn parse_config_patch<'a>(
    body: &'a str,
    scratch: &mut ConfigPatchScratch,
) -> Result<ParsedConfigPatch<'a>, ConfigPatchError> {
    scratch.clear();
    let mut cur = JsonCursor::new(body);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(0)
            .map_err(|()| ConfigPatchError::InvalidJson)?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(ConfigPatchError::InvalidJson);
        }
        return Err(ConfigPatchError::ExpectedObject);
    }
    cur.pos += 1;
    cur.skip_ws();
    if cur.consume_byte(b'}') {
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(ConfigPatchError::InvalidJson);
        }
        return Err(ConfigPatchError::EmptyPatch);
    }

    let mut patch = ParsedConfigPatch {
        vr_runtime: None,
        vr_fps: None,
        vr_scale_pct: None,
        vr_bitrate_mbps: None,
        vr_codec: None,
        vr_predict_poses: None,
        vr_floor_offset_mm: None,
        container_key: None,
        persistence: None,
        boot_app: None,
        boot_on_start: None,
        appearance: None,
        accent: None,
        has_dock: false,
        time_zone: None,
        clock: None,
        network_time: None,
        has_keyboard_layouts: false,
        gpu_mode: None,
        windows_processors: None,
    };

    let mut saw_container_key = false;
    let mut saw_persistence = false;
    let mut saw_boot_app = false;
    let mut saw_boot_on_start = false;
    let mut unknown_key: Option<TextSlice<'a>> = None;
    let mut first_field_err: Option<&'static str> = None;

    macro_rules! record_err {
        ($msg:expr) => {
            if first_field_err.is_none() {
                first_field_err = Some($msg);
            }
        };
    }

    loop {
        cur.skip_ws();
        let key_slice = cur
            .parse_string_slice(&mut scratch.text)
            .map_err(|()| ConfigPatchError::InvalidJson)?;
        cur.skip_ws();
        if !cur.consume_byte(b':') {
            return Err(ConfigPatchError::InvalidJson);
        }
        cur.skip_ws();
        let key_tag = match key_slice.resolve(&scratch.text) {
            "vr_runtime" => 1u8,
            "vr_fps" => 2,
            "vr_scale_pct" => 3,
            "vr_bitrate_mbps" => 4,
            "vr_codec" => 5,
            "vr_predict_poses" => 6,
            "vr_floor_offset_mm" => 7,
            "container_key" => 8,
            "persistence" => 9,
            "boot_app" => 10,
            "boot_on_start" => 11,
            "appearance" => 12,
            "accent" => 13,
            "dock" => 14,
            "time_zone" => 15,
            "clock" => 16,
            "network_time" => 17,
            "keyboard_layouts" => 18,
            "gpu_mode" => 19,
            "windows_processors" => 20,
            _ => 0,
        };

        match key_tag {
            0 => {
                if unknown_key.is_none() {
                    unknown_key = Some(key_slice);
                }
                cur.skip_value(1)
                    .map_err(|()| ConfigPatchError::InvalidJson)?;
            }
            1 => {
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match VrRuntimePref::parse(s.resolve(&scratch.text)) {
                        Some(rt) => patch.vr_runtime = Some(rt),
                        None => record_err!("unsupported vr_runtime"),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid vr_runtime");
                }
            }
            2 => match cur
                .parse_opt_u64()
                .map_err(|()| ConfigPatchError::InvalidJson)?
            {
                Some(fps) => match u32::try_from(fps) {
                    Ok(v) => patch.vr_fps = Some(v),
                    Err(_) => record_err!("invalid vr_fps"),
                },
                None => record_err!("invalid vr_fps"),
            },
            3 => match cur
                .parse_opt_u64()
                .map_err(|()| ConfigPatchError::InvalidJson)?
            {
                Some(pct) => match u8::try_from(pct) {
                    Ok(v) => patch.vr_scale_pct = Some(v),
                    Err(_) => record_err!("invalid vr_scale_pct"),
                },
                None => record_err!("invalid vr_scale_pct"),
            },
            4 => match cur.peek() {
                Some(b'n') => {
                    cur.consume_literal(b"null")
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    patch.vr_bitrate_mbps = Some(None);
                }
                Some(b'"') => {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    if s.resolve(&scratch.text) == "auto" {
                        patch.vr_bitrate_mbps = Some(None);
                    } else {
                        record_err!("invalid vr_bitrate_mbps");
                    }
                }
                _ => match cur
                    .parse_opt_u64()
                    .map_err(|()| ConfigPatchError::InvalidJson)?
                {
                    Some(mbps) => match u32::try_from(mbps) {
                        Ok(v) => patch.vr_bitrate_mbps = Some(Some(v)),
                        Err(_) => record_err!("invalid vr_bitrate_mbps"),
                    },
                    None => record_err!("invalid vr_bitrate_mbps"),
                },
            },
            5 => {
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match parse_codec(s.resolve(&scratch.text)) {
                        Some(codec) => patch.vr_codec = Some(codec),
                        None => record_err!("unsupported vr_codec"),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid vr_codec");
                }
            }
            6 => match cur
                .parse_opt_bool()
                .map_err(|()| ConfigPatchError::InvalidJson)?
            {
                Some(b) => patch.vr_predict_poses = Some(b),
                None => record_err!("invalid vr_predict_poses"),
            },
            7 => match cur
                .parse_opt_i64()
                .map_err(|()| ConfigPatchError::InvalidJson)?
            {
                Some(mm) => match i16::try_from(mm) {
                    Ok(v) => patch.vr_floor_offset_mm = Some(v),
                    Err(_) => record_err!("vr_floor_offset_mm out of range"),
                },
                None => record_err!("invalid vr_floor_offset_mm"),
            },
            8 => {
                saw_container_key = true;
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    patch.container_key = Some(s);
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid container_key");
                }
            }
            9 => {
                saw_persistence = true;
                match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                        patch.persistence = Some(PersistencePatch::Clear);
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch.text)
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                        let pstr = s.resolve(&scratch.text);
                        if matches!(pstr, "default" | "clear") {
                            patch.persistence = Some(PersistencePatch::Clear);
                        } else if let Some(mode) = LaunchPersistence::parse(pstr) {
                            patch.persistence = Some(PersistencePatch::Set(mode));
                        } else {
                            record_err!("invalid persistence");
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                        record_err!("invalid persistence");
                    }
                }
            }
            10 => {
                saw_boot_app = true;
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match BootApp::parse(s.resolve(&scratch.text)) {
                        Ok(app) => patch.boot_app = Some(app),
                        Err(e) => record_err!(e),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid boot_app");
                }
            }
            11 => {
                saw_boot_on_start = true;
                match cur
                    .parse_opt_bool()
                    .map_err(|()| ConfigPatchError::InvalidJson)?
                {
                    Some(b) => patch.boot_on_start = Some(b),
                    None => record_err!("invalid boot_on_start"),
                }
            }
            12 => {
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match Appearance::parse(s.resolve(&scratch.text)) {
                        Some(a) => patch.appearance = Some(a),
                        None => record_err!("unsupported appearance"),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid appearance");
                }
            }
            13 => {
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match Accent::parse(s.resolve(&scratch.text)) {
                        Some(a) => patch.accent = Some(a),
                        None => record_err!("unsupported accent"),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid accent");
                }
            }
            14 => {
                scratch.dock_apps.clear();
                patch.has_dock = true;
                if cur.consume_byte(b'[') {
                    cur.skip_ws();
                    if !cur.consume_byte(b']') {
                        loop {
                            cur.skip_ws();
                            if cur.peek() == Some(b'"') {
                                let s = cur
                                    .parse_string_slice(&mut scratch.text)
                                    .map_err(|()| ConfigPatchError::InvalidJson)?;
                                match BootApp::parse(s.resolve(&scratch.text)) {
                                    Ok(app) => scratch.dock_apps.push(app),
                                    Err(e) => record_err!(e),
                                }
                            } else {
                                cur.skip_value(2)
                                    .map_err(|()| ConfigPatchError::InvalidJson)?;
                                record_err!("invalid dock");
                            }
                            cur.skip_ws();
                            if cur.consume_byte(b']') {
                                break;
                            }
                            if !cur.consume_byte(b',') {
                                return Err(ConfigPatchError::InvalidJson);
                            }
                        }
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid dock");
                }
            }
            15 => match cur.peek() {
                Some(b'n') => {
                    cur.consume_literal(b"null")
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    patch.time_zone = Some(None);
                }
                Some(b'"') => {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match Zone::find(s.resolve(&scratch.text)) {
                        Some(z) => patch.time_zone = Some(Some(z)),
                        None => record_err!("unsupported time_zone"),
                    }
                }
                _ => {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid time_zone");
                }
            },
            16 => {
                if cur.peek() == Some(b'"') {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match ClockStyle::parse(s.resolve(&scratch.text)) {
                        Some(c) => patch.clock = Some(c),
                        None => record_err!("unsupported clock"),
                    }
                } else {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid clock");
                }
            }
            17 => match cur
                .parse_opt_bool()
                .map_err(|()| ConfigPatchError::InvalidJson)?
            {
                Some(b) => patch.network_time = Some(b),
                None => record_err!("invalid network_time"),
            },
            18 => {
                scratch.keyboard_layouts.clear();
                patch.has_keyboard_layouts = true;
                match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch.text)
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                        match Layout::parse_list(s.resolve(&scratch.text)) {
                            Some(list) => scratch.keyboard_layouts.extend(list),
                            None => record_err!("unsupported keyboard_layouts"),
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| ConfigPatchError::InvalidJson)?;
                        record_err!("invalid keyboard_layouts");
                    }
                }
            }
            19 => match cur.peek() {
                Some(b'n') => {
                    cur.consume_literal(b"null")
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    patch.gpu_mode = Some(GpuModePreference::Auto);
                }
                Some(b'"') => {
                    let s = cur
                        .parse_string_slice(&mut scratch.text)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    match GpuModePreference::parse(s.resolve(&scratch.text)) {
                        Some(mode) => patch.gpu_mode = Some(mode),
                        None => record_err!("unsupported gpu_mode"),
                    }
                }
                _ => {
                    cur.skip_value(1)
                        .map_err(|()| ConfigPatchError::InvalidJson)?;
                    record_err!("invalid gpu_mode");
                }
            },
            20 if cur.peek() == Some(b'n') => {
                cur.consume_literal(b"null")
                    .map_err(|()| ConfigPatchError::InvalidJson)?;
                patch.windows_processors = Some(None);
            }
            20 => match cur
                .parse_opt_u64()
                .map_err(|()| ConfigPatchError::InvalidJson)?
                .and_then(|count| u8::try_from(count).ok())
            {
                Some(count) => patch.windows_processors = Some(Some(count)),
                None => record_err!("invalid windows_processors"),
            },
            _ => {}
        }

        cur.skip_ws();
        if cur.consume_byte(b'}') {
            break;
        }
        if !cur.consume_byte(b',') {
            return Err(ConfigPatchError::InvalidJson);
        }
    }

    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(ConfigPatchError::InvalidJson);
    }

    if let Some(key) = unknown_key {
        return Err(ConfigPatchError::UnknownField(String::from(
            key.resolve(&scratch.text),
        )));
    }
    if saw_container_key != saw_persistence {
        return Err(ConfigPatchError::Message(
            "container_key and persistence must be provided together",
        ));
    }
    if saw_boot_app != saw_boot_on_start {
        return Err(ConfigPatchError::Message(
            "boot_app and boot_on_start must be provided together",
        ));
    }
    if let Some(err) = first_field_err {
        return Err(ConfigPatchError::Message(err));
    }

    Ok(patch)
}

/// Optional JSON patch field state distinguishing omitted, explicit `null`, and set values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum JsonNullable<T> {
    /// Field was omitted from the JSON object.
    #[default]
    Absent,
    /// Field was explicitly set to JSON `null`.
    Null,
    /// Field was set to a typed value.
    Value(T),
}

/// Parsed `upsert` payload for `POST /config/containers`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContainerUpsertPatch {
    /// Optional catalog index to update (`None` inserts a new row).
    pub index: Option<usize>,
    /// Container image name override.
    pub image: Option<String>,
    /// Container program name override.
    pub program: Option<String>,
    /// Launcher label override.
    pub label: Option<String>,
    /// Network access override.
    pub web: Option<bool>,
    /// Audio access override.
    pub audio: Option<bool>,
    /// Read-only host VFS override.
    pub vfs_ro: Option<bool>,
    /// Capability grant override.
    pub allow_grants: Option<bool>,
    /// Shared container group override.
    pub share_group: JsonNullable<Option<String>>,
    /// Host mount table override.
    pub mounts: Option<Vec<ContainerMount>>,
    /// GPU rendering backend override.
    pub render: JsonNullable<Option<Backend>>,
    /// NVENC override.
    pub nvenc: Option<bool>,
    /// VR bus override.
    pub vrbus: Option<bool>,
    /// OpenVR runtime override.
    pub openvr: JsonNullable<Option<OpenVrRuntime>>,
    /// `CRANVOL1` home volume identifier override.
    pub home_id: JsonNullable<Option<Id>>,
    /// Native directory home override.
    pub home_dir: JsonNullable<Option<String>>,
    /// Memory cap in MiB override.
    pub memory_mib: Option<usize>,
    /// vCPU count override.
    pub vcpus: Option<usize>,
    /// Keep-memory switch override.
    pub keep_memory: Option<bool>,
}

/// Parsed `POST /config/containers` action kind returned by [`parse_container_action_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerActionKind {
    /// Remove the container row at the given catalog index.
    Remove {
        /// Zero-based index into `LINUX.CFG`.
        index: usize,
    },
    /// Insert or update a container row using the populated [`ContainerUpsertPatch`].
    Upsert,
}

fn parse_mount_object(
    cur: &mut JsonCursor<'_>,
    scratch_text: &mut String,
) -> Result<Result<ContainerMount, &'static str>, ()> {
    cur.skip_ws();
    if !cur.consume_byte(b'{') {
        cur.skip_value(2)?;
        return Ok(Err("invalid mount object"));
    }
    let mut alias: Option<String> = None;
    let mut host_path: Option<String> = None;
    let mut mode_str: Option<String> = None;
    cur.skip_ws();
    if !cur.consume_byte(b'}') {
        loop {
            cur.skip_ws();
            let k = cur.parse_string_slice(scratch_text)?;
            let ktag = match k.resolve(scratch_text) {
                "alias" => 1u8,
                "host_path" => 2,
                "mode" => 3,
                _ => 0,
            };
            cur.skip_ws();
            if !cur.consume_byte(b':') {
                return Err(());
            }
            cur.skip_ws();
            match ktag {
                1..=3 if cur.peek() == Some(b'"') => {
                    let s = cur.parse_string_slice(scratch_text)?;
                    let val = String::from(s.resolve(scratch_text));
                    match ktag {
                        1 => alias = Some(val),
                        2 => host_path = Some(val),
                        _ => mode_str = Some(val),
                    }
                }
                _ => {
                    cur.skip_value(3)?;
                }
            }
            cur.skip_ws();
            if cur.consume_byte(b'}') {
                break;
            }
            if !cur.consume_byte(b',') {
                return Err(());
            }
        }
    }
    let Some(alias) = alias else {
        return Ok(Err("mount missing 'alias'"));
    };
    let Some(host_path) = host_path else {
        return Ok(Err("mount missing 'host_path'"));
    };
    let mode_s = mode_str.as_deref().unwrap_or("ro");
    let Some(mode) = MountMode::parse(mode_s) else {
        return Ok(Err("invalid mount 'mode'"));
    };
    let cm = ContainerMount {
        alias,
        host_path,
        mode,
    };
    if let Err(e) = cm.validate() {
        return Ok(Err(e));
    }
    Ok(Ok(cm))
}

/// Parses `POST /config/containers` JSON into `upsert_out` without allocating a DOM tree.
pub fn parse_container_action_into(
    body: &str,
    upsert_out: &mut ContainerUpsertPatch,
) -> Result<ContainerActionKind, String> {
    *upsert_out = ContainerUpsertPatch::default();
    let mut scratch_text = String::new();
    let mut cur = JsonCursor::new(body);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(0)
            .map_err(|()| String::from("invalid JSON payload"))?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(String::from("invalid JSON payload"));
        }
        return Err(String::from("expected JSON object"));
    }
    cur.pos += 1;
    cur.skip_ws();

    let mut action: Option<String> = None;
    let mut index_seen = false;
    let mut index_val: Option<usize> = None;
    let mut index_invalid = false;
    let mut upsert_err: Option<String> = None;

    macro_rules! record_upsert_err {
        ($err:expr) => {
            if upsert_err.is_none() {
                upsert_err = Some($err);
            }
        };
    }

    if !cur.consume_byte(b'}') {
        loop {
            cur.skip_ws();
            let k = cur
                .parse_string_slice(&mut scratch_text)
                .map_err(|()| String::from("invalid JSON payload"))?;
            let ktag = match k.resolve(&scratch_text) {
                "action" => 1u8,
                "index" => 2,
                "image" => 3,
                "program" => 4,
                "label" => 5,
                "web" => 6,
                "audio" => 7,
                "vfs_ro" => 8,
                "allow_grants" => 9,
                "share_group" => 10,
                "mounts" => 11,
                "render" => 12,
                "nvenc" => 13,
                "vrbus" => 14,
                "openvr" => 15,
                "home_id" => 16,
                "home_dir" => 17,
                "memory_mib" => 18,
                "vcpus" => 19,
                "keep_memory" => 20,
                _ => 0,
            };
            cur.skip_ws();
            if !cur.consume_byte(b':') {
                return Err(String::from("invalid JSON payload"));
            }
            cur.skip_ws();
            match ktag {
                1 => {
                    if cur.peek() == Some(b'"') {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        action = Some(String::from(s.resolve(&scratch_text)));
                    } else {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        action = None;
                    }
                }
                2 => {
                    index_seen = true;
                    if cur.peek() == Some(b'n') {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        index_val = None;
                        index_invalid = false;
                    } else {
                        match cur
                            .parse_opt_u64()
                            .map_err(|()| String::from("invalid JSON payload"))?
                        {
                            Some(n) => {
                                index_val = Some(n as usize);
                                index_invalid = false;
                            }
                            None => {
                                index_val = None;
                                index_invalid = true;
                            }
                        }
                    }
                }
                3..=5 => {
                    if cur.peek() == Some(b'"') {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        let owned = String::from(s.resolve(&scratch_text));
                        match ktag {
                            3 => upsert_out.image = Some(owned),
                            4 => upsert_out.program = Some(owned),
                            _ => upsert_out.label = Some(owned),
                        }
                    } else {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        match ktag {
                            3 => upsert_out.image = None,
                            4 => upsert_out.program = None,
                            _ => upsert_out.label = None,
                        }
                    }
                }
                6 | 7 | 8 | 9 | 13 | 14 => {
                    let b = cur
                        .parse_opt_bool()
                        .map_err(|()| String::from("invalid JSON payload"))?;
                    match ktag {
                        6 => upsert_out.web = b,
                        7 => upsert_out.audio = b,
                        8 => upsert_out.vfs_ro = b,
                        9 => upsert_out.allow_grants = b,
                        13 => upsert_out.nvenc = b,
                        _ => upsert_out.vrbus = b,
                    }
                }
                10 => match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        upsert_out.share_group = JsonNullable::Null;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        let trimmed = s.resolve(&scratch_text).trim();
                        if trimmed.is_empty() || trimmed == "none" {
                            upsert_out.share_group = JsonNullable::Value(None);
                        } else {
                            upsert_out.share_group =
                                JsonNullable::Value(Some(String::from(trimmed)));
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'share_group'"));
                    }
                },
                11 => {
                    if cur.consume_byte(b'[') {
                        let mut parsed = Vec::new();
                        cur.skip_ws();
                        if !cur.consume_byte(b']') {
                            loop {
                                match parse_mount_object(&mut cur, &mut scratch_text)
                                    .map_err(|()| String::from("invalid JSON payload"))?
                                {
                                    Ok(cm) => parsed.push(cm),
                                    Err(e) => record_upsert_err!(String::from(e)),
                                }
                                cur.skip_ws();
                                if cur.consume_byte(b']') {
                                    break;
                                }
                                if !cur.consume_byte(b',') {
                                    return Err(String::from("invalid JSON payload"));
                                }
                            }
                        }
                        upsert_out.mounts = Some(parsed);
                    } else {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'mounts' array"));
                    }
                }
                12 => match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        upsert_out.render = JsonNullable::Null;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        match s.resolve(&scratch_text) {
                            "" | "none" => upsert_out.render = JsonNullable::Value(None),
                            "venus" => {
                                upsert_out.render = JsonNullable::Value(Some(Backend::Venus))
                            }
                            "direct" => {
                                upsert_out.render = JsonNullable::Value(Some(Backend::DirectGpu))
                            }
                            "gpu" => {
                                upsert_out.render = JsonNullable::Value(Some(Backend::Hardware))
                            }
                            "cpu" => {
                                upsert_out.render = JsonNullable::Value(Some(Backend::Reference))
                            }
                            other => {
                                let mut msg = String::with_capacity(28 + other.len());
                                msg.push_str("unsupported render backend: ");
                                msg.push_str(other);
                                record_upsert_err!(msg);
                            }
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'render'"));
                    }
                },
                15 => match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        upsert_out.openvr = JsonNullable::Null;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        match s.resolve(&scratch_text) {
                            "" | "none" => upsert_out.openvr = JsonNullable::Value(None),
                            "opencomposite" => {
                                upsert_out.openvr =
                                    JsonNullable::Value(Some(OpenVrRuntime::OpenComposite))
                            }
                            "steamvr" => {
                                upsert_out.openvr =
                                    JsonNullable::Value(Some(OpenVrRuntime::SteamVr))
                            }
                            other => {
                                let mut msg = String::with_capacity(28 + other.len());
                                msg.push_str("unsupported openvr runtime: ");
                                msg.push_str(other);
                                record_upsert_err!(msg);
                            }
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'openvr'"));
                    }
                },
                16 => match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        upsert_out.home_id = JsonNullable::Null;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        let raw = s.resolve(&scratch_text);
                        if raw.is_empty() || raw == "none" {
                            upsert_out.home_id = JsonNullable::Value(None);
                        } else if let Some(id) = Id::parse(raw) {
                            upsert_out.home_id = JsonNullable::Value(Some(id));
                        } else {
                            record_upsert_err!(String::from("invalid 32-hex CRANVOL1 home_id"));
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'home_id'"));
                    }
                },
                17 => match cur.peek() {
                    Some(b'n') => {
                        cur.consume_literal(b"null")
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        upsert_out.home_dir = JsonNullable::Null;
                    }
                    Some(b'"') => {
                        let s = cur
                            .parse_string_slice(&mut scratch_text)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        let trimmed = s.resolve(&scratch_text).trim();
                        if trimmed.is_empty() || trimmed == "none" {
                            upsert_out.home_dir = JsonNullable::Value(None);
                        } else {
                            upsert_out.home_dir = JsonNullable::Value(Some(String::from(trimmed)));
                        }
                    }
                    _ => {
                        cur.skip_value(1)
                            .map_err(|()| String::from("invalid JSON payload"))?;
                        record_upsert_err!(String::from("invalid 'home_dir'"));
                    }
                },
                18 => match cur
                    .parse_opt_u64()
                    .map_err(|()| String::from("invalid JSON payload"))?
                {
                    Some(n) => upsert_out.memory_mib = Some(n as usize),
                    None => record_upsert_err!(String::from("invalid 'memory_mib'")),
                },
                19 => match cur
                    .parse_opt_u64()
                    .map_err(|()| String::from("invalid JSON payload"))?
                {
                    Some(n) => upsert_out.vcpus = Some(n as usize),
                    None => record_upsert_err!(String::from("invalid 'vcpus'")),
                },
                20 => match cur
                    .parse_opt_bool()
                    .map_err(|()| String::from("invalid JSON payload"))?
                {
                    Some(b) => upsert_out.keep_memory = Some(b),
                    None => record_upsert_err!(String::from("invalid 'keep_memory'")),
                },
                _ => {
                    cur.skip_value(1)
                        .map_err(|()| String::from("invalid JSON payload"))?;
                }
            }
            cur.skip_ws();
            if cur.consume_byte(b'}') {
                break;
            }
            if !cur.consume_byte(b',') {
                return Err(String::from("invalid JSON payload"));
            }
        }
    }

    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(String::from("invalid JSON payload"));
    }

    let Some(act) = action else {
        return Err(String::from("missing 'action' ('upsert' or 'remove')"));
    };
    match act.as_str() {
        "remove" => {
            let index = index_val.ok_or_else(|| String::from("missing numeric 'index'"))?;
            Ok(ContainerActionKind::Remove { index })
        }
        "upsert" => {
            if index_seen && index_invalid {
                return Err(String::from("invalid 'index'"));
            }
            if let Some(err) = upsert_err {
                return Err(err);
            }
            upsert_out.index = index_val;
            Ok(ContainerActionKind::Upsert)
        }
        other => {
            let mut msg = String::with_capacity(26 + other.len());
            msg.push_str("unknown container action: ");
            msg.push_str(other);
            Err(msg)
        }
    }
}

/// Parses a `POST /toolchain/scan` JSON request into `sha_out` and `commit_out` without DOM allocation.
///
/// Returns `Ok(true)` when a `"commit"` string was supplied and written into `commit_out`, or
/// `Ok(false)` when `"commit"` was omitted.
pub fn parse_toolchain_scan_request_into(
    body: &str,
    sha_out: &mut String,
    commit_out: &mut String,
) -> Result<bool, &'static str> {
    sha_out.clear();
    commit_out.clear();
    let mut cur = JsonCursor::new(body);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(0).map_err(|()| "invalid scan request")?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err("invalid scan request");
        }
        return Err("missing manifest SHA-256");
    }
    cur.pos += 1;
    cur.skip_ws();
    let mut saw_sha = false;
    let mut saw_commit = false;
    let mut bad_commit = false;
    let mut key_scratch = String::new();
    let mut val_scratch = String::new();
    if !cur.consume_byte(b'}') {
        loop {
            cur.skip_ws();
            key_scratch.clear();
            let k = cur
                .parse_string_slice(&mut key_scratch)
                .map_err(|()| "invalid scan request")?;
            let ktag = match k.resolve(&key_scratch) {
                "sha256" => 1u8,
                "commit" => 2,
                _ => 0,
            };
            cur.skip_ws();
            if !cur.consume_byte(b':') {
                return Err("invalid scan request");
            }
            cur.skip_ws();
            match ktag {
                1 => {
                    if cur.peek() == Some(b'"') {
                        val_scratch.clear();
                        let s = cur
                            .parse_string_slice(&mut val_scratch)
                            .map_err(|()| "invalid scan request")?;
                        sha_out.clear();
                        sha_out.push_str(s.resolve(&val_scratch));
                        saw_sha = true;
                    } else {
                        cur.skip_value(1).map_err(|()| "invalid scan request")?;
                        sha_out.clear();
                        saw_sha = false;
                    }
                }
                2 => {
                    if cur.peek() == Some(b'"') {
                        val_scratch.clear();
                        let s = cur
                            .parse_string_slice(&mut val_scratch)
                            .map_err(|()| "invalid scan request")?;
                        commit_out.clear();
                        commit_out.push_str(s.resolve(&val_scratch));
                        saw_commit = true;
                        bad_commit = false;
                    } else {
                        cur.skip_value(1).map_err(|()| "invalid scan request")?;
                        commit_out.clear();
                        saw_commit = false;
                        bad_commit = true;
                    }
                }
                _ => {
                    cur.skip_value(1).map_err(|()| "invalid scan request")?;
                }
            }
            cur.skip_ws();
            if cur.consume_byte(b'}') {
                break;
            }
            if !cur.consume_byte(b',') {
                return Err("invalid scan request");
            }
        }
    }
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err("invalid scan request");
    }
    if !saw_sha {
        return Err("missing manifest SHA-256");
    }
    if bad_commit {
        return Err("invalid rustc commit");
    }
    Ok(saw_commit)
}
