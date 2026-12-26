#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal AMD SVM hypervisor
//! modules (`svm.rs`, `svm_smp.rs`, `svm_uefi.rs`).

use alloc::string::String;
use alloc::vec::Vec;

const DEC_PAIRS: [&str; 100] = [
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
    "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47",
    "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63",
    "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79",
    "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95",
    "96", "97", "98", "99",
];

const HEX_CHARS: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
];

const HEX_PAIRS: [&str; 256] = [
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "0a", "0b", "0c", "0d", "0e", "0f",
    "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "1a", "1b", "1c", "1d", "1e", "1f",
    "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "2a", "2b", "2c", "2d", "2e", "2f",
    "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "3a", "3b", "3c", "3d", "3e", "3f",
    "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "4a", "4b", "4c", "4d", "4e", "4f",
    "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "5a", "5b", "5c", "5d", "5e", "5f",
    "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "6a", "6b", "6c", "6d", "6e", "6f",
    "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "7a", "7b", "7c", "7d", "7e", "7f",
    "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "8a", "8b", "8c", "8d", "8e", "8f",
    "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "9a", "9b", "9c", "9d", "9e", "9f",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "aa", "ab", "ac", "ad", "ae", "af",
    "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb", "bc", "bd", "be", "bf",
    "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "ca", "cb", "cc", "cd", "ce", "cf",
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "da", "db", "dc", "dd", "de", "df",
    "e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "ea", "eb", "ec", "ed", "ee", "ef",
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "fa", "fb", "fc", "fd", "fe", "ff",
];

/// Appends an unsigned 64-bit integer in base-10 ASCII to `out` without `core::fmt`.
#[inline]
pub fn push_u64_dec(out: &mut String, mut n: u64) {
    if n < 10 {
        out.push((b'0' + n as u8) as char);
        return;
    }
    if n < 100 {
        out.push_str(DEC_PAIRS[n as usize]);
        return;
    }
    let mut pairs = [0u8; 10];
    let mut count = 0usize;
    while n >= 100 {
        pairs[count] = (n % 100) as u8;
        n /= 100;
        count += 1;
    }
    if n < 10 {
        out.push((b'0' + n as u8) as char);
    } else {
        out.push_str(DEC_PAIRS[n as usize]);
    }
    while count > 0 {
        count -= 1;
        out.push_str(DEC_PAIRS[pairs[count] as usize]);
    }
}

/// Appends a signed 64-bit integer in base-10 ASCII to `out` without `core::fmt`.
#[inline]
pub fn push_i64_dec(out: &mut String, n: i64) {
    if n < 0 {
        out.push('-');
        push_u64_dec(out, n.unsigned_abs());
    } else {
        push_u64_dec(out, n as u64);
    }
}

/// Appends a lowercase `0x`-prefixed hex integer matching Rust `{:#x}` without `core::fmt`.
#[inline]
pub fn push_hex_prefixed_u64(out: &mut String, n: u64) {
    out.push_str("0x");
    if n == 0 {
        out.push('0');
        return;
    }
    let bytes = n.to_be_bytes();
    let first = (n.leading_zeros() / 8) as usize;
    let lead = bytes[first];
    if lead < 0x10 {
        out.push(HEX_CHARS[lead as usize]);
    } else {
        out.push_str(HEX_PAIRS[lead as usize]);
    }
    for &b in &bytes[first + 1..] {
        out.push_str(HEX_PAIRS[b as usize]);
    }
}

/// Appends a lowercase `0x`-prefixed 16-digit zero-padded hex integer matching `{:#018x}`.
#[inline]
pub fn push_hex_prefixed_u64_18(out: &mut String, n: u64) {
    out.push_str("0x");
    push_hex_u64_padded16(out, n);
}

/// Appends a lowercase `0x`-prefixed 4-digit zero-padded hex integer matching `{:#06x}`.
#[inline]
pub fn push_hex_prefixed_u16_6(out: &mut String, n: u16) {
    out.push_str("0x");
    out.push_str(HEX_PAIRS[(n >> 8) as usize]);
    out.push_str(HEX_PAIRS[(n & 0xFF) as usize]);
}

/// Appends a 16-digit zero-padded lowercase hex integer matching `{:016x}`.
#[inline]
pub fn push_hex_u64_padded16(out: &mut String, n: u64) {
    for b in n.to_be_bytes() {
        out.push_str(HEX_PAIRS[b as usize]);
    }
}

/// Appends a single byte as two lowercase hex digits matching `{:02x}`.
#[inline]
pub fn push_hex_byte_lower(out: &mut String, b: u8) {
    out.push_str(HEX_PAIRS[b as usize]);
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Appends `s` as a quoted RFC 8259 JSON string matching `serde_json::to_string`.
#[inline]
pub fn write_json_quoted_str_into(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut run_start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if run_start < idx {
            out.push_str(&s[run_start..idx]);
        }
        if let Some(seq) = esc {
            out.push_str(seq);
        } else {
            out.push_str("\\u00");
            push_hex_byte_lower(out, b);
        }
        run_start = idx + 1;
    }
    if run_start < bytes.len() {
        out.push_str(&s[run_start..]);
    }
    out.push('"');
}

#[inline]
fn push_rust_debug_escaped_valid(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut run_start = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        let b = bytes[idx];
        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
            idx += 1;
            continue;
        }
        if run_start < idx {
            out.push_str(&s[run_start..idx]);
        }
        if b < 0x80 {
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                b'\0' => out.push_str("\\0"),
                _ => {
                    for esc in (b as char).escape_debug() {
                        out.push(esc);
                    }
                }
            }
            idx += 1;
        } else if let Some(ch) = s[idx..].chars().next() {
            for esc in ch.escape_debug() {
                out.push(esc);
            }
            idx += ch.len_utf8();
        } else {
            idx += 1;
        }
        run_start = idx;
    }
    if run_start < bytes.len() {
        out.push_str(&s[run_start..]);
    }
}

/// Appends `s` formatted as a Rust `{:?}` string literal (`str::fmt::Debug`) without `core::fmt`.
#[inline]
pub fn write_rust_debug_str_into(out: &mut String, s: &str) {
    out.push('"');
    push_rust_debug_escaped_valid(out, s);
    out.push('"');
}

/// Appends the trailing `max_bytes` of `bytes` as a UTF-8 lossy Rust `{:?}` string literal.
#[inline]
pub fn write_rust_debug_utf8_lossy_tail_into(out: &mut String, bytes: &[u8], max_bytes: usize) {
    let start = bytes.len().saturating_sub(max_bytes);
    out.push('"');
    for chunk in bytes[start..].utf8_chunks() {
        push_rust_debug_escaped_valid(out, chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
    out.push('"');
}

/// Streams up to `limit` ASCII bytes with JSON escaping (`\"`, `\\`, `\n`, `\r`, `\t`,
/// printable `0x20..=0x7E`, dropping other bytes) directly into `out`.
#[inline]
pub fn write_ascii_json_escaped_bytes_into(out: &mut String, bytes: &[u8], limit: usize) {
    let slice = &bytes[..bytes.len().min(limit)];
    let mut run_start = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        let replacement = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x20..=0x7E => continue,
            _ => Some(""),
        };
        if run_start < idx
            && let Ok(valid) = core::str::from_utf8(&slice[run_start..idx])
        {
            out.push_str(valid);
        }
        if let Some(seq) = replacement {
            out.push_str(seq);
        }
        run_start = idx + 1;
    }
    if run_start < slice.len()
        && let Ok(valid) = core::str::from_utf8(&slice[run_start..])
    {
        out.push_str(valid);
    }
}

/// Replaces `out` with the UTF-8 lossy decoding of the last `max_bytes` of `bytes`,
/// reusing `out`'s existing heap capacity with zero steady-state allocations.
#[inline]
pub fn write_utf8_lossy_tail_into(out: &mut String, bytes: &[u8], max_bytes: usize) {
    out.clear();
    let start = bytes.len().saturating_sub(max_bytes);
    for chunk in bytes[start..].utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
}

/// Replaces `out` with `lines` joined by `'\n'`, reusing `out`'s existing heap capacity.
#[inline]
pub fn join_lines_into(out: &mut String, lines: &[String]) {
    out.clear();
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
}

/// Copies `src` into `dst` while reusing existing `String` slot capacities in place.
#[inline]
pub fn sync_string_vec_in_place(dst: &mut Vec<String>, src: &[String]) {
    let common = dst.len().min(src.len());
    for (d, s) in dst[..common].iter_mut().zip(&src[..common]) {
        d.clear();
        d.push_str(s);
    }
    if dst.len() > src.len() {
        dst.truncate(src.len());
    } else if src.len() > common {
        dst.reserve(src.len() - common);
        for s in &src[common..] {
            let mut copy = String::with_capacity(s.len());
            copy.push_str(s);
            dst.push(copy);
        }
    }
}

/// Appends a formatted trace line into a capped ring log (`cap > 0`), recycling the oldest
/// `String` allocation via `rotate_left(1)` + `clear()` once full so steady-state VM exits
/// perform zero heap allocations.
#[inline]
pub fn push_capped_trace_with(
    log: &mut Vec<String>,
    cap: usize,
    write_fn: impl FnOnce(&mut String),
) {
    if cap == 0 {
        log.clear();
        return;
    }
    if log.len() >= cap {
        if log.len() > cap {
            let excess = log.len() - cap;
            log.drain(..excess);
        }
        log.rotate_left(1);
        let slot = &mut log[cap - 1];
        slot.clear();
        write_fn(slot);
    } else {
        let mut line = String::with_capacity(48);
        write_fn(&mut line);
        log.push(line);
    }
}

/// Converts BGRA8888 pixels to RGBA8888 in place using 32-bit SWAR channel swaps.
#[inline]
pub fn bgra_to_rgba_in_place(buf: &mut [u8]) {
    let (chunks, _) = buf.as_chunks_mut::<4>();
    for px in chunks {
        let v = u32::from_ne_bytes(*px);
        let swapped = (v & 0xFF00_FF00) | ((v & 0x00FF_0000) >> 16) | ((v & 0x0000_00FF) << 16);
        *px = swapped.to_ne_bytes();
    }
}

/// Fixed 256-byte stack buffer for batching serial `REP OUTSB 0x3F8` bytes outside spinlocks
/// with zero heap allocations on VM exits.
pub struct SerialChunkBuf {
    buf: [u8; 256],
    len: usize,
}

impl SerialChunkBuf {
    /// Creates an empty serial chunk buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; 256],
            len: 0,
        }
    }

    /// Pushes one byte; returns `false` if already full.
    #[inline]
    pub fn push(&mut self, byte: u8) -> bool {
        if self.len >= self.buf.len() {
            return false;
        }
        self.buf[self.len] = byte;
        self.len += 1;
        true
    }

    /// Returns `true` when no bytes are buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when the buffer has reached its 256-byte capacity.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len >= self.buf.len()
    }

    /// Returns the buffered byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Clears the buffer without releasing stack storage.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Default for SerialChunkBuf {
    fn default() -> Self {
        Self::new()
    }
}

/// Stack-backed HPA list (32 inline entries = 64 MiB of 2 MiB chunks) with lazy heap spill
/// for zero-allocation balloon reclaim inside VM-exit critical sections.
pub struct InlineHpaBuf {
    inline: [u64; 32],
    inline_len: usize,
    spill: Vec<u64>,
}

impl InlineHpaBuf {
    /// Creates an empty inline HPA buffer with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u64; 32],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends one physical address, spilling to heap only past 32 entries.
    #[inline]
    pub fn push(&mut self, hpa: u64) {
        if self.spill.is_empty() && self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = hpa;
            self.inline_len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(self.inline_len + 16);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
            }
            self.spill.push(hpa);
        }
    }

    /// Returns `true` when no HPAs have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    /// Returns the recorded HPA slice.
    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    /// Resets the buffer while preserving any spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }
}

impl Default for InlineHpaBuf {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// svm_smp.rs & svm.rs JSON snapshots & streaming serializers
// ---------------------------------------------------------------------------

/// Snapshot of the 15 SMP VM-exit counters reported by `svm_smp.rs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmpExitStatsSnap {
    pub intr: u64,
    pub vintr: u64,
    pub hlt: u64,
    pub io: u64,
    pub msr: u64,
    pub x2apic_msr: u64,
    pub npf_lapic: u64,
    pub npf_pci: u64,
    pub npf_mmio: u64,
    pub vmmcall: u64,
    pub cpuid: u64,
    pub xsetbv: u64,
    pub halt_poll_hit: u64,
    pub ipi_skipped: u64,
    pub halt_wake: u64,
}

/// Streams SMP exit stats JSON matching `svm_smp::format_exit_stats_json` byte-for-byte.
#[inline]
pub fn write_smp_exit_stats_json_into(out: &mut String, s: &SmpExitStatsSnap) {
    out.push_str("{\"intr\":");
    push_u64_dec(out, s.intr);
    out.push_str(",\"vintr\":");
    push_u64_dec(out, s.vintr);
    out.push_str(",\"hlt\":");
    push_u64_dec(out, s.hlt);
    out.push_str(",\"io\":");
    push_u64_dec(out, s.io);
    out.push_str(",\"msr\":");
    push_u64_dec(out, s.msr);
    out.push_str(",\"x2apic_msr\":");
    push_u64_dec(out, s.x2apic_msr);
    out.push_str(",\"npf_lapic\":");
    push_u64_dec(out, s.npf_lapic);
    out.push_str(",\"npf_pci\":");
    push_u64_dec(out, s.npf_pci);
    out.push_str(",\"npf_mmio\":");
    push_u64_dec(out, s.npf_mmio);
    out.push_str(",\"vmmcall\":");
    push_u64_dec(out, s.vmmcall);
    out.push_str(",\"cpuid\":");
    push_u64_dec(out, s.cpuid);
    out.push_str(",\"xsetbv\":");
    push_u64_dec(out, s.xsetbv);
    out.push_str(",\"halt_poll_hit\":");
    push_u64_dec(out, s.halt_poll_hit);
    out.push_str(",\"ipi_skipped\":");
    push_u64_dec(out, s.ipi_skipped);
    out.push_str(",\"halt_wake\":");
    push_u64_dec(out, s.halt_wake);
    out.push('}');
}

/// Snapshot of page-table wait counters reported by `svm_smp::page_waits_json`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageWaitsSnap {
    pub count: u64,
    pub us: u64,
    pub most_us: u64,
}

/// Streams page-waits JSON matching `svm_smp::page_waits_json` byte-for-byte.
#[inline]
pub fn write_page_waits_json_into(out: &mut String, s: &PageWaitsSnap) {
    out.push_str("{\"count\":");
    push_u64_dec(out, s.count);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.us);
    out.push_str(",\"most_us\":");
    push_u64_dec(out, s.most_us);
    out.push('}');
}

/// Snapshot of single-AP GPU-service VM-exit counters reported by `svm.rs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceExitStatsSnap {
    pub intr: u64,
    pub hlt: u64,
    pub halt_poll_hit: u64,
    pub ipi_skipped: u64,
    pub io: u64,
    pub msr: u64,
    pub npf_pci: u64,
    pub npf_mmio: u64,
    pub cpuid: u64,
}

/// Streams single-AP service exit stats JSON matching `svm::service_exit_stats_json`.
#[inline]
pub fn write_service_exit_stats_json_into(out: &mut String, s: &ServiceExitStatsSnap) {
    out.push_str("{\"intr\":");
    push_u64_dec(out, s.intr);
    out.push_str(",\"hlt\":");
    push_u64_dec(out, s.hlt);
    out.push_str(",\"halt_poll_hit\":");
    push_u64_dec(out, s.halt_poll_hit);
    out.push_str(",\"ipi_skipped\":");
    push_u64_dec(out, s.ipi_skipped);
    out.push_str(",\"io\":");
    push_u64_dec(out, s.io);
    out.push_str(",\"msr\":");
    push_u64_dec(out, s.msr);
    out.push_str(",\"npf_pci\":");
    push_u64_dec(out, s.npf_pci);
    out.push_str(",\"npf_mmio\":");
    push_u64_dec(out, s.npf_mmio);
    out.push_str(",\"cpuid\":");
    push_u64_dec(out, s.cpuid);
    out.push('}');
}

/// Selects whether `service_exits` in `GET /vm/status` comes from SMP or single-AP stats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceExitsSnap {
    /// Multi-vCPU SMP GPU-service stats.
    Smp(SmpExitStatsSnap),
    /// Single-AP GPU-service stats.
    Single(ServiceExitStatsSnap),
}

/// Input view for streaming `GET /vm/status` from `svm.rs`.
pub struct SvmStatusView<'a> {
    pub vendor: &'a str,
    pub is_amd: bool,
    pub svm_supported: bool,
    pub svmdis: bool,
    pub svm_lock: bool,
    pub rev: u8,
    pub nasid: u32,
    pub npt: bool,
    pub lbr_virt: bool,
    pub nrips: bool,
    pub vmcb_clean: bool,
    pub flush_by_asid: bool,
    pub decode_assists: bool,
    pub ready_for_vmrun: bool,
    pub vm_arena_used_bytes: usize,
    pub sparse_guest_ram_bytes: usize,
    pub probe_runs: u64,
    pub last_exit_code: u64,
    pub last_guest_rax: u64,
    pub last_window_w: u64,
    pub last_window_h: u64,
    pub last_window_presents: u64,
    pub smp_exits: SmpExitStatsSnap,
    pub service_exits: ServiceExitsSnap,
    pub page_waits: PageWaitsSnap,
    pub vcpu_pool_json: &'a str,
    pub storage_service_json: &'a str,
    pub zygote_json: &'a str,
    pub vm_snapshots_json: &'a str,
}

/// Streams `svm::status_json()` directly into `out` (byte-identical to original `format!`).
#[inline]
pub fn write_svm_status_json_into(out: &mut String, v: &SvmStatusView<'_>) {
    out.push_str("{\"vendor\":\"");
    out.push_str(v.vendor);
    out.push_str("\",\"is_amd\":");
    push_bool(out, v.is_amd);
    out.push_str(",\"svm_supported\":");
    push_bool(out, v.svm_supported);
    out.push_str(",\"svmdis\":");
    push_bool(out, v.svmdis);
    out.push_str(",\"svm_lock\":");
    push_bool(out, v.svm_lock);
    out.push_str(",\"rev\":");
    push_u64_dec(out, u64::from(v.rev));
    out.push_str(",\"nasid\":");
    push_u64_dec(out, u64::from(v.nasid));
    out.push_str(",\"npt\":");
    push_bool(out, v.npt);
    out.push_str(",\"lbr_virt\":");
    push_bool(out, v.lbr_virt);
    out.push_str(",\"nrips\":");
    push_bool(out, v.nrips);
    out.push_str(",\"vmcb_clean\":");
    push_bool(out, v.vmcb_clean);
    out.push_str(",\"flush_by_asid\":");
    push_bool(out, v.flush_by_asid);
    out.push_str(",\"decode_assists\":");
    push_bool(out, v.decode_assists);
    out.push_str(",\"ready_for_vmrun\":");
    push_bool(out, v.ready_for_vmrun);
    out.push_str(",\"vm_arena_used_bytes\":");
    push_u64_dec(out, v.vm_arena_used_bytes as u64);
    out.push_str(",\"sparse_guest_ram_bytes\":");
    push_u64_dec(out, v.sparse_guest_ram_bytes as u64);
    out.push_str(",\"probe_runs\":");
    push_u64_dec(out, v.probe_runs);
    out.push_str(",\"last_exit_code\":\"");
    push_hex_prefixed_u64(out, v.last_exit_code);
    out.push_str("\",\"last_guest_rax\":");
    push_u64_dec(out, v.last_guest_rax);
    out.push_str(",\"last_window_w\":");
    push_u64_dec(out, v.last_window_w);
    out.push_str(",\"last_window_h\":");
    push_u64_dec(out, v.last_window_h);
    out.push_str(",\"last_window_presents\":");
    push_u64_dec(out, v.last_window_presents);
    out.push_str(",\"smp_exits\":");
    write_smp_exit_stats_json_into(out, &v.smp_exits);
    out.push_str(",\"service_exits\":");
    match &v.service_exits {
        ServiceExitsSnap::Smp(s) => write_smp_exit_stats_json_into(out, s),
        ServiceExitsSnap::Single(s) => write_service_exit_stats_json_into(out, s),
    }
    out.push_str(",\"page_waits\":");
    write_page_waits_json_into(out, &v.page_waits);
    out.push_str(",\"vcpu_pool\":");
    out.push_str(v.vcpu_pool_json);
    out.push_str(",\"storage_service\":");
    out.push_str(v.storage_service_json);
    out.push_str(",\"zygote\":");
    out.push_str(v.zygote_json);
    out.push_str(",\"vm_snapshots\":");
    out.push_str(v.vm_snapshots_json);
    out.push_str("}\n");
}

/// Input view for streaming `svm::run_probe_json` response.
#[derive(Clone, Copy, Debug)]
pub struct SvmProbeJsonView {
    pub ok: bool,
    pub rev: u8,
    pub nasid: u32,
    pub exit_code: u64,
    pub exit_info1: u64,
    pub exit_info2: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub next_rip: u64,
}

/// Streams AMD SVM hardware probe JSON into `out` (byte-identical to original `format!`).
#[inline]
pub fn write_svm_probe_json_into(out: &mut String, v: &SvmProbeJsonView) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"arch\":\"amd_svm\",\"npt\":true,\"rev\":");
    push_u64_dec(out, u64::from(v.rev));
    out.push_str(",\"nasid\":");
    push_u64_dec(out, u64::from(v.nasid));
    out.push_str(",\"exit_code\":\"");
    push_hex_prefixed_u64(out, v.exit_code);
    out.push_str("\",\"exit_info1\":\"");
    push_hex_prefixed_u64(out, v.exit_info1);
    out.push_str("\",\"exit_info2\":\"");
    push_hex_prefixed_u64(out, v.exit_info2);
    out.push_str("\",\"guest_rax\":");
    push_u64_dec(out, v.guest_rax);
    out.push_str(",\"guest_rip\":\"");
    push_hex_prefixed_u64(out, v.guest_rip);
    out.push_str("\",\"next_rip\":\"");
    push_hex_prefixed_u64(out, v.next_rip);
    out.push_str("\"}\n");
}

/// Input view for streaming `svm::boot_linux_bzimage_from_ext4` JSON result.
pub struct BootLinuxJsonView<'a> {
    pub ok: bool,
    pub path: &'a str,
    pub bzimage_bytes: usize,
    pub initrd_bytes: usize,
    pub initrd_gpa: u64,
    pub blk_bytes: usize,
    pub blk_reads: u64,
    pub gpu_passthrough: bool,
    pub iommu_flr_ok: bool,
    pub iommu_cmd_restored: bool,
    pub iommu_evt_count: u64,
    pub iommu_first_evt: Option<[u32; 4]>,
    pub payload_bytes: usize,
    pub setup_sects: usize,
    pub boot_protocol: u16,
    pub mem_mib: usize,
    pub exit_code: u64,
    pub exit_info1: u64,
    pub exit_info2: u64,
    pub guest_rip: u64,
    pub guest_cr2: u64,
    pub guest_cr3: u64,
    pub guest_cr4: u64,
    pub total_exits: u64,
    pub io_exits: u64,
    pub msr_exits: u64,
    pub cpuid_exits: u64,
    pub pause_exits: u64,
    pub intr_exits: u64,
    pub mmio_exits: u64,
    pub virtio_notifies: u64,
    pub window_presents: u64,
    pub window_rejected: u64,
    pub window_w: u32,
    pub window_h: u32,
    pub window_corner: [u8; 4],
    pub window_fnv1a64: u64,
    pub serial_out: &'a [u8],
    pub arena_bytes_after: usize,
}

/// Streams `boot_linux_bzimage_from_ext4` JSON directly into `out` without intermediate `String`s.
#[inline]
pub fn write_boot_linux_json_into(out: &mut String, v: &BootLinuxJsonView<'_>) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"path\":\"");
    write_ascii_json_escaped_bytes_into(out, v.path.as_bytes(), 256);
    out.push_str("\",\"bzimage_bytes\":");
    push_u64_dec(out, v.bzimage_bytes as u64);
    out.push_str(",\"initrd_bytes\":");
    push_u64_dec(out, v.initrd_bytes as u64);
    out.push_str(",\"initrd_gpa\":\"");
    push_hex_prefixed_u64(out, v.initrd_gpa);
    out.push_str("\",\"blk_bytes\":");
    push_u64_dec(out, v.blk_bytes as u64);
    out.push_str(",\"blk_reads\":");
    push_u64_dec(out, v.blk_reads);
    out.push_str(",\"gpu_passthrough\":");
    push_bool(out, v.gpu_passthrough);
    out.push_str(",\"iommu_flr_ok\":");
    push_bool(out, v.iommu_flr_ok);
    out.push_str(",\"iommu_cmd_restored\":");
    push_bool(out, v.iommu_cmd_restored);
    out.push_str(",\"iommu_evt_count\":");
    push_u64_dec(out, v.iommu_evt_count);
    out.push_str(",\"iommu_first_evt\":");
    match v.iommu_first_evt {
        Some(e) => {
            out.push_str("[\"");
            push_hex_prefixed_u64(out, u64::from(e[0]));
            out.push_str("\",\"");
            push_hex_prefixed_u64(out, u64::from(e[1]));
            out.push_str("\",\"");
            push_hex_prefixed_u64(out, u64::from(e[2]));
            out.push_str("\",\"");
            push_hex_prefixed_u64(out, u64::from(e[3]));
            out.push_str("\"]");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"payload_bytes\":");
    push_u64_dec(out, v.payload_bytes as u64);
    out.push_str(",\"setup_sects\":");
    push_u64_dec(out, v.setup_sects as u64);
    out.push_str(",\"boot_protocol\":\"");
    push_hex_prefixed_u64(out, u64::from(v.boot_protocol));
    out.push_str("\",\"mem_mib\":");
    push_u64_dec(out, v.mem_mib as u64);
    out.push_str(",\"exit_code\":\"");
    push_hex_prefixed_u64(out, v.exit_code);
    out.push_str("\",\"exit_info1\":\"");
    push_hex_prefixed_u64(out, v.exit_info1);
    out.push_str("\",\"exit_info2\":\"");
    push_hex_prefixed_u64(out, v.exit_info2);
    out.push_str("\",\"guest_rip\":\"");
    push_hex_prefixed_u64(out, v.guest_rip);
    out.push_str("\",\"guest_cr2\":\"");
    push_hex_prefixed_u64(out, v.guest_cr2);
    out.push_str("\",\"guest_cr3\":\"");
    push_hex_prefixed_u64(out, v.guest_cr3);
    out.push_str("\",\"guest_cr4\":\"");
    push_hex_prefixed_u64(out, v.guest_cr4);
    out.push_str("\",\"total_exits\":");
    push_u64_dec(out, v.total_exits);
    out.push_str(",\"io_exits\":");
    push_u64_dec(out, v.io_exits);
    out.push_str(",\"msr_exits\":");
    push_u64_dec(out, v.msr_exits);
    out.push_str(",\"cpuid_exits\":");
    push_u64_dec(out, v.cpuid_exits);
    out.push_str(",\"pause_exits\":");
    push_u64_dec(out, v.pause_exits);
    out.push_str(",\"intr_exits\":");
    push_u64_dec(out, v.intr_exits);
    out.push_str(",\"mmio_exits\":");
    push_u64_dec(out, v.mmio_exits);
    out.push_str(",\"virtio_notifies\":");
    push_u64_dec(out, v.virtio_notifies);
    out.push_str(",\"window_presents\":");
    push_u64_dec(out, v.window_presents);
    out.push_str(",\"window_rejected\":");
    push_u64_dec(out, v.window_rejected);
    out.push_str(",\"window_size\":\"");
    push_u64_dec(out, u64::from(v.window_w));
    out.push('x');
    push_u64_dec(out, u64::from(v.window_h));
    out.push_str("\",\"window_corner\":[");
    push_u64_dec(out, u64::from(v.window_corner[0]));
    out.push(',');
    push_u64_dec(out, u64::from(v.window_corner[1]));
    out.push(',');
    push_u64_dec(out, u64::from(v.window_corner[2]));
    out.push(',');
    push_u64_dec(out, u64::from(v.window_corner[3]));
    out.push_str("],\"window_fnv1a64\":\"");
    push_hex_prefixed_u64_18(out, v.window_fnv1a64);
    out.push_str("\",\"serial_len\":");
    push_u64_dec(out, v.serial_out.len() as u64);
    out.push_str(",\"serial\":\"");
    write_ascii_json_escaped_bytes_into(out, v.serial_out, 2048);
    out.push_str("\",\"serial_tail\":\"");
    let tail_start = v.serial_out.len().saturating_sub(4096);
    write_ascii_json_escaped_bytes_into(out, &v.serial_out[tail_start..], 4096);
    out.push_str("\",\"arena_bytes_after\":");
    push_u64_dec(out, v.arena_bytes_after as u64);
    out.push_str("}\n");
}

/// Input view for streaming `svm::capture_linux_snapshot_http` JSON result.
pub struct SnapshotCaptureJsonView<'a> {
    pub name: &'a str,
    pub total_ms: u64,
    pub capture_us: u64,
    pub chunks: usize,
    pub footprint_mib: usize,
    pub ram_mib: usize,
    pub cookie_gpa: u64,
    pub vcpu_rip: u64,
    pub exits: u64,
    pub serial_out: &'a [u8],
}

/// Streams snapshot capture JSON into `out` (byte-identical to `svm.rs:8464`).
#[inline]
pub fn write_snapshot_capture_json_into(out: &mut String, v: &SnapshotCaptureJsonView<'_>) {
    out.push_str("{\"ok\":true,\"name\":");
    write_rust_debug_str_into(out, v.name);
    out.push_str(",\"total_ms\":");
    push_u64_dec(out, v.total_ms);
    out.push_str(",\"capture_us\":");
    push_u64_dec(out, v.capture_us);
    out.push_str(",\"chunks\":");
    push_u64_dec(out, v.chunks as u64);
    out.push_str(",\"footprint_mib\":");
    push_u64_dec(out, v.footprint_mib as u64);
    out.push_str(",\"ram_mib\":");
    push_u64_dec(out, v.ram_mib as u64);
    out.push_str(",\"cookie_gpa\":\"");
    push_hex_prefixed_u64(out, v.cookie_gpa);
    out.push_str("\",\"vcpu_rip\":\"");
    push_hex_prefixed_u64(out, v.vcpu_rip);
    out.push_str("\",\"exits\":");
    push_u64_dec(out, v.exits);
    out.push_str(",\"serial\":");
    write_rust_debug_utf8_lossy_tail_into(out, v.serial_out, 1024);
    out.push_str("}\n");
}

/// Input view for streaming `svm::restore_linux_snapshot_http` JSON result.
pub struct SnapshotRestoreJsonView<'a> {
    pub ok: bool,
    pub name: &'a str,
    pub restore_gen: u64,
    pub fork_us: u64,
    pub total_us: u64,
    pub cow_faults: u64,
    pub demand_faults: u64,
    pub exits: u64,
    pub shutdown: Option<u64>,
    pub timed_out: bool,
    pub disk_roundtrip: bool,
    pub disk_bytes: usize,
    pub disk_encode_us: u64,
    pub disk_decode_us: u64,
    pub snapshot_intact: bool,
    pub epoch_secs: u64,
    pub rng0: u64,
    pub serial_out: &'a [u8],
}

/// Streams snapshot restore JSON into `out` (byte-identical to `svm.rs:8577`).
#[inline]
pub fn write_snapshot_restore_json_into(out: &mut String, v: &SnapshotRestoreJsonView<'_>) {
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"name\":");
    write_rust_debug_str_into(out, v.name);
    out.push_str(",\"restore_gen\":");
    push_u64_dec(out, v.restore_gen);
    out.push_str(",\"fork_us\":");
    push_u64_dec(out, v.fork_us);
    out.push_str(",\"total_us\":");
    push_u64_dec(out, v.total_us);
    out.push_str(",\"cow_faults\":");
    push_u64_dec(out, v.cow_faults);
    out.push_str(",\"demand_faults\":");
    push_u64_dec(out, v.demand_faults);
    out.push_str(",\"exits\":");
    push_u64_dec(out, v.exits);
    out.push_str(",\"shutdown\":");
    match v.shutdown {
        Some(code) => push_u64_dec(out, code),
        None => out.push_str("null"),
    }
    out.push_str(",\"timed_out\":");
    push_bool(out, v.timed_out);
    out.push_str(",\"disk_roundtrip\":");
    push_bool(out, v.disk_roundtrip);
    out.push_str(",\"disk_bytes\":");
    push_u64_dec(out, v.disk_bytes as u64);
    out.push_str(",\"disk_encode_us\":");
    push_u64_dec(out, v.disk_encode_us);
    out.push_str(",\"disk_decode_us\":");
    push_u64_dec(out, v.disk_decode_us);
    out.push_str(",\"snapshot_intact\":");
    push_bool(out, v.snapshot_intact);
    out.push_str(",\"epoch_secs\":");
    push_u64_dec(out, v.epoch_secs);
    out.push_str(",\"rng0\":\"");
    push_hex_prefixed_u64_18(out, v.rng0);
    out.push_str("\",\"serial\":");
    write_rust_debug_utf8_lossy_tail_into(out, v.serial_out, 2048);
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// svm_uefi.rs JSON serializers & diagnostic/trace helpers
// ---------------------------------------------------------------------------

/// Bochs VBE display fields for `svm_uefi` JSON output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UefiVbeView {
    pub enabled: bool,
    pub width: u16,
    pub height: u16,
    pub bpp: u16,
}

/// Guest register snapshot for `GET /vm/uefi/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UefiRegsView {
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
}

/// First CoW overlay rejection details for `svm_uefi` JSON output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UefiCowRejectView<'a> {
    pub nsid: u32,
    pub lba: u64,
    pub sectors: u64,
    pub reason: &'a str,
}

/// Windows multi-window agent telemetry snapshot for `GET /vm/uefi/status`.
#[derive(Clone, Copy, Debug)]
pub struct UefiWinAgentView<'a> {
    pub enabled: bool,
    pub connected: bool,
    pub phase: &'a str,
    pub input_owner: &'a str,
    pub host_file_grants_enabled: bool,
    pub agent_gen: u64,
    pub session_gen: u64,
    pub mapped_windows: usize,
    pub frames_decoded: u64,
    pub events_sent: u64,
    pub launches_sent: u64,
    pub launches_succeeded: u64,
    pub launches_failed: u64,
    pub clock_off_ms: Option<i64>,
    pub forced_resets: u64,
    pub concurrent_syn_resets: u64,
    pub last_launch_error: &'a str,
}

/// Input view for streaming `GET /vm/uefi/status` without `serde_json::json!` DOM trees.
pub struct UefiStatusJsonView<'a> {
    pub running: bool,
    pub in_pool: bool,
    pub core_waits_json: &'a str,
    pub firmware: &'a str,
    pub disk: &'a str,
    pub mem_mib: usize,
    pub exits: u64,
    pub elapsed_ms: u64,
    pub vbe: UefiVbeView,
    pub bochs_fb_gpa: u64,
    pub nvme_bar_gpa: u64,
    pub nvme_reads: u64,
    pub nvme_writes: u64,
    pub nvme_read_us: u64,
    pub nvme_write_us: u64,
    pub nvme_image_bytes: u64,
    pub nvme_image_bytes_again: u64,
    pub nvme_doorbells: u64,
    pub nvme_requests: u64,
    pub nvme_requests_most: u64,
    pub cow_pages: usize,
    pub cow_cap_pages: usize,
    pub cow_allocated_bytes: usize,
    pub cow_overflows: u64,
    pub cow_first_reject: Option<UefiCowRejectView<'a>>,
    pub frames_presented: u64,
    pub fb_blits_skipped: u64,
    pub halted: bool,
    pub hlt_count: u64,
    pub clock_reads: u64,
    pub hlt_immediate_wakes: u64,
    pub yield_count: u64,
    pub yield_wait_us: u64,
    pub max_yield_gap_us: u64,
    pub warm_resets: u32,
    pub last_reset_source: &'a str,
    pub shutdown_reason: &'a str,
    pub last_error: &'a str,
    pub last_exit_code: u64,
    pub last_rip: u64,
    pub regs: UefiRegsView,
    pub started_from: &'a str,
    pub windows_state: &'a str,
    pub copy_refused: &'a str,
    pub store_error: &'a str,
    pub waits_for_memory: bool,
    pub stop_error: &'a str,
    pub start_us: u64,
    pub memory_copies: u64,
    pub memory_copied_mib: u64,
    pub last_pre_code_hex: &'a str,
    pub last_code_hex: &'a str,
    pub stack_top: &'a [u64],
    pub bugcheck_data: &'a [u64],
    pub xhci_bar_gpa: u64,
    pub tablet_active: bool,
    pub tablet_reports: u64,
    pub xhci_cmds: u64,
    pub xhci_ep0: u64,
    pub xhci_port_resets: u64,
    pub e1000_bar_gpa: u64,
    pub e1000_io_bar: u32,
    pub e1000_link_up: bool,
    pub e1000_tx_frames: u64,
    pub e1000_rx_frames: u64,
    pub e1000_irqs: u64,
    pub e1000_dhcp_acks: u64,
    pub e1000_arp_replies: u64,
    pub net_lease_active: bool,
    pub net_lease_recoveries: u64,
    pub win_agent: UefiWinAgentView<'a>,
    pub nvme_pci: &'a str,
    pub nvme_trace_tail: &'a [String],
    pub hypercalls: &'a [(u16, u64)],
    pub unseen_events: u64,
    pub processors_json: &'a str,
    pub trace_tail: &'a str,
    pub debug_tail: &'a str,
    pub serial_tail: &'a str,
}

#[inline]
fn write_cow_reject_opt(out: &mut String, reject: Option<UefiCowRejectView<'_>>) {
    match reject {
        None => out.push_str("null"),
        Some(r) => {
            // Exact serde_json BTreeMap key order: lba, nsid, reason, sectors.
            out.push_str("{\"lba\":");
            push_u64_dec(out, r.lba);
            out.push_str(",\"nsid\":");
            push_u64_dec(out, u64::from(r.nsid));
            out.push_str(",\"reason\":");
            write_json_quoted_str_into(out, r.reason);
            out.push_str(",\"sectors\":");
            push_u64_dec(out, r.sectors);
            out.push('}');
        }
    }
}

#[inline]
fn write_vbe_json(out: &mut String, vbe: &UefiVbeView) {
    // Exact serde_json BTreeMap key order: bpp, enabled, height, width.
    out.push_str("{\"bpp\":");
    push_u64_dec(out, u64::from(vbe.bpp));
    out.push_str(",\"enabled\":");
    push_bool(out, vbe.enabled);
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(vbe.height));
    out.push_str(",\"width\":");
    push_u64_dec(out, u64::from(vbe.width));
    out.push('}');
}

#[inline]
fn write_hex_u64_array(out: &mut String, items: &[u64]) {
    out.push('[');
    for (idx, &val) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        push_hex_prefixed_u64(out, val);
        out.push('"');
    }
    out.push(']');
}

/// Streams `svm_uefi::status_json()` in exact `serde_json` lexicographical key order with
/// zero intermediate DOM / `BTreeMap` / `format!` allocations.
pub fn write_uefi_status_json_into(out: &mut String, v: &UefiStatusJsonView<'_>) {
    out.push_str("{\"bochs_fb_gpa\":\"");
    push_hex_prefixed_u64(out, v.bochs_fb_gpa);
    out.push_str("\",\"bugcheck_data\":");
    write_hex_u64_array(out, v.bugcheck_data);
    out.push_str(",\"clock_reads\":");
    push_u64_dec(out, v.clock_reads);
    out.push_str(",\"copy_refused\":");
    write_json_quoted_str_into(out, v.copy_refused);
    out.push_str(",\"core_waits\":");
    out.push_str(v.core_waits_json);
    out.push_str(",\"cow_allocated_bytes\":");
    push_u64_dec(out, v.cow_allocated_bytes as u64);
    out.push_str(",\"cow_cap_pages\":");
    push_u64_dec(out, v.cow_cap_pages as u64);
    out.push_str(",\"cow_first_reject\":");
    write_cow_reject_opt(out, v.cow_first_reject);
    out.push_str(",\"cow_overflows\":");
    push_u64_dec(out, v.cow_overflows);
    out.push_str(",\"cow_pages\":");
    push_u64_dec(out, v.cow_pages as u64);
    out.push_str(",\"debug_tail\":");
    write_json_quoted_str_into(out, v.debug_tail);
    out.push_str(",\"disk\":");
    write_json_quoted_str_into(out, v.disk);
    out.push_str(",\"e1000_arp_replies\":");
    push_u64_dec(out, v.e1000_arp_replies);
    out.push_str(",\"e1000_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.e1000_bar_gpa);
    out.push_str("\",\"e1000_dhcp_acks\":");
    push_u64_dec(out, v.e1000_dhcp_acks);
    out.push_str(",\"e1000_io_bar\":\"");
    push_hex_prefixed_u64(out, u64::from(v.e1000_io_bar));
    out.push_str("\",\"e1000_irqs\":");
    push_u64_dec(out, v.e1000_irqs);
    out.push_str(",\"e1000_link_up\":");
    push_bool(out, v.e1000_link_up);
    out.push_str(",\"e1000_rx_frames\":");
    push_u64_dec(out, v.e1000_rx_frames);
    out.push_str(",\"e1000_tx_frames\":");
    push_u64_dec(out, v.e1000_tx_frames);
    out.push_str(",\"elapsed_ms\":");
    push_u64_dec(out, v.elapsed_ms);
    out.push_str(",\"exits\":");
    push_u64_dec(out, v.exits);
    out.push_str(",\"fb_blits_skipped\":");
    push_u64_dec(out, v.fb_blits_skipped);
    out.push_str(",\"firmware\":");
    write_json_quoted_str_into(out, v.firmware);
    out.push_str(",\"frames_presented\":");
    push_u64_dec(out, v.frames_presented);
    out.push_str(",\"halted\":");
    push_bool(out, v.halted);
    out.push_str(",\"hlt_count\":");
    push_u64_dec(out, v.hlt_count);
    out.push_str(",\"hlt_immediate_wakes\":");
    push_u64_dec(out, v.hlt_immediate_wakes);
    out.push_str(",\"hypercalls\":[");
    for (idx, &(code, count)) in v.hypercalls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('[');
        push_u64_dec(out, u64::from(code));
        out.push(',');
        push_u64_dec(out, count);
        out.push(']');
    }
    out.push_str("],\"in_pool\":");
    push_bool(out, v.in_pool);
    out.push_str(",\"last_code_hex\":");
    write_json_quoted_str_into(out, v.last_code_hex);
    out.push_str(",\"last_error\":");
    write_json_quoted_str_into(out, v.last_error);
    out.push_str(",\"last_exit_code\":\"");
    push_hex_prefixed_u64(out, v.last_exit_code);
    out.push_str("\",\"last_pre_code_hex\":");
    write_json_quoted_str_into(out, v.last_pre_code_hex);
    out.push_str(",\"last_reset_source\":");
    write_json_quoted_str_into(out, v.last_reset_source);
    out.push_str(",\"last_rip\":\"");
    push_hex_prefixed_u64(out, v.last_rip);
    out.push_str("\",\"max_yield_gap_us\":");
    push_u64_dec(out, v.max_yield_gap_us);
    out.push_str(",\"mem_mib\":");
    push_u64_dec(out, v.mem_mib as u64);
    out.push_str(",\"memory_copied_mib\":");
    push_u64_dec(out, v.memory_copied_mib);
    out.push_str(",\"memory_copies\":");
    push_u64_dec(out, v.memory_copies);
    out.push_str(",\"net_lease_active\":");
    push_bool(out, v.net_lease_active);
    out.push_str(",\"net_lease_recoveries\":");
    push_u64_dec(out, v.net_lease_recoveries);
    out.push_str(",\"nvme_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.nvme_bar_gpa);
    out.push_str("\",\"nvme_doorbells\":");
    push_u64_dec(out, v.nvme_doorbells);
    out.push_str(",\"nvme_image_bytes\":");
    push_u64_dec(out, v.nvme_image_bytes);
    out.push_str(",\"nvme_image_bytes_again\":");
    push_u64_dec(out, v.nvme_image_bytes_again);
    out.push_str(",\"nvme_pci\":");
    write_json_quoted_str_into(out, v.nvme_pci);
    out.push_str(",\"nvme_read_us\":");
    push_u64_dec(out, v.nvme_read_us);
    out.push_str(",\"nvme_reads\":");
    push_u64_dec(out, v.nvme_reads);
    out.push_str(",\"nvme_requests\":");
    push_u64_dec(out, v.nvme_requests);
    out.push_str(",\"nvme_requests_most\":");
    push_u64_dec(out, v.nvme_requests_most);
    out.push_str(",\"nvme_trace_tail\":[");
    for (idx, line) in v.nvme_trace_tail.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_quoted_str_into(out, line);
    }
    out.push_str("],\"nvme_write_us\":");
    push_u64_dec(out, v.nvme_write_us);
    out.push_str(",\"nvme_writes\":");
    push_u64_dec(out, v.nvme_writes);
    out.push_str(",\"processors\":");
    out.push_str(v.processors_json);
    out.push_str(",\"regs\":{\"cr0\":\"");
    push_hex_prefixed_u64(out, v.regs.cr0);
    out.push_str("\",\"cr2\":\"");
    push_hex_prefixed_u64(out, v.regs.cr2);
    out.push_str("\",\"cr3\":\"");
    push_hex_prefixed_u64(out, v.regs.cr3);
    out.push_str("\",\"cr4\":\"");
    push_hex_prefixed_u64(out, v.regs.cr4);
    out.push_str("\",\"r8\":\"");
    push_hex_prefixed_u64(out, v.regs.r8);
    out.push_str("\",\"r9\":\"");
    push_hex_prefixed_u64(out, v.regs.r9);
    out.push_str("\",\"rax\":\"");
    push_hex_prefixed_u64(out, v.regs.rax);
    out.push_str("\",\"rcx\":\"");
    push_hex_prefixed_u64(out, v.regs.rcx);
    out.push_str("\",\"rdx\":\"");
    push_hex_prefixed_u64(out, v.regs.rdx);
    out.push_str("\",\"rflags\":\"");
    push_hex_prefixed_u64(out, v.regs.rflags);
    out.push_str("\",\"rsp\":\"");
    push_hex_prefixed_u64(out, v.regs.rsp);
    out.push_str("\"},\"running\":");
    push_bool(out, v.running);
    out.push_str(",\"serial_tail\":");
    write_json_quoted_str_into(out, v.serial_tail);
    out.push_str(",\"shutdown_reason\":");
    write_json_quoted_str_into(out, v.shutdown_reason);
    out.push_str(",\"stack_top\":");
    write_hex_u64_array(out, v.stack_top);
    out.push_str(",\"start_us\":");
    push_u64_dec(out, v.start_us);
    out.push_str(",\"started_from\":");
    write_json_quoted_str_into(out, v.started_from);
    out.push_str(",\"stop_error\":");
    write_json_quoted_str_into(out, v.stop_error);
    out.push_str(",\"store_error\":");
    write_json_quoted_str_into(out, v.store_error);
    out.push_str(",\"tablet_active\":");
    push_bool(out, v.tablet_active);
    out.push_str(",\"tablet_reports\":");
    push_u64_dec(out, v.tablet_reports);
    out.push_str(",\"trace_tail\":");
    write_json_quoted_str_into(out, v.trace_tail);
    out.push_str(",\"unseen_events\":");
    push_u64_dec(out, v.unseen_events);
    out.push_str(",\"vbe\":");
    write_vbe_json(out, &v.vbe);
    out.push_str(",\"waits_for_memory\":");
    push_bool(out, v.waits_for_memory);
    out.push_str(",\"warm_resets\":");
    push_u64_dec(out, u64::from(v.warm_resets));
    out.push_str(",\"win_agent\":{\"agent_gen\":");
    push_u64_dec(out, v.win_agent.agent_gen);
    out.push_str(",\"clock_off_ms\":");
    match v.win_agent.clock_off_ms {
        Some(ms) => push_i64_dec(out, ms),
        None => out.push_str("null"),
    }
    out.push_str(",\"concurrent_syn_resets\":");
    push_u64_dec(out, v.win_agent.concurrent_syn_resets);
    out.push_str(",\"connected\":");
    push_bool(out, v.win_agent.connected);
    out.push_str(",\"enabled\":");
    push_bool(out, v.win_agent.enabled);
    out.push_str(",\"events_sent\":");
    push_u64_dec(out, v.win_agent.events_sent);
    out.push_str(",\"forced_resets\":");
    push_u64_dec(out, v.win_agent.forced_resets);
    out.push_str(",\"frames_decoded\":");
    push_u64_dec(out, v.win_agent.frames_decoded);
    out.push_str(",\"host_file_grants_enabled\":");
    push_bool(out, v.win_agent.host_file_grants_enabled);
    out.push_str(",\"input_owner\":");
    write_json_quoted_str_into(out, v.win_agent.input_owner);
    out.push_str(",\"last_launch_error\":");
    write_json_quoted_str_into(out, v.win_agent.last_launch_error);
    out.push_str(",\"launches_failed\":");
    push_u64_dec(out, v.win_agent.launches_failed);
    out.push_str(",\"launches_sent\":");
    push_u64_dec(out, v.win_agent.launches_sent);
    out.push_str(",\"launches_succeeded\":");
    push_u64_dec(out, v.win_agent.launches_succeeded);
    out.push_str(",\"mapped_windows\":");
    push_u64_dec(out, v.win_agent.mapped_windows as u64);
    out.push_str(",\"phase\":");
    write_json_quoted_str_into(out, v.win_agent.phase);
    out.push_str(",\"session_gen\":");
    push_u64_dec(out, v.win_agent.session_gen);
    out.push_str("},\"windows\":");
    write_json_quoted_str_into(out, v.windows_state);
    out.push_str(",\"xhci_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.xhci_bar_gpa);
    out.push_str("\",\"xhci_cmds\":");
    push_u64_dec(out, v.xhci_cmds);
    out.push_str(",\"xhci_ep0\":");
    push_u64_dec(out, v.xhci_ep0);
    out.push_str(",\"xhci_port_resets\":");
    push_u64_dec(out, v.xhci_port_resets);
    out.push_str(",\"yield_count\":");
    push_u64_dec(out, v.yield_count);
    out.push_str(",\"yield_wait_us\":");
    push_u64_dec(out, v.yield_wait_us);
    out.push('}');
}

/// Input view for streaming `svm_uefi::Guest::end()` result JSON without `serde_json::json!`.
pub struct UefiResultJsonView<'a> {
    pub ok: bool,
    pub firmware: &'a str,
    pub disk: &'a str,
    pub mem_mib: usize,
    pub elapsed_ms: u64,
    pub exits: u64,
    pub vbe: UefiVbeView,
    pub bochs_fb_gpa: u64,
    pub nvme_bar_gpa: u64,
    pub nvme_reads: u64,
    pub nvme_writes: u64,
    pub nvme_read_us: u64,
    pub nvme_write_us: u64,
    pub cow_pages: usize,
    pub cow_cap_pages: usize,
    pub cow_allocated_bytes: usize,
    pub cow_overflows: u64,
    pub cow_first_reject: Option<UefiCowRejectView<'a>>,
    pub frames_presented: u64,
    pub fb_blits_skipped: u64,
    pub halted: bool,
    pub hlt_count: u64,
    pub hlt_immediate_wakes: u64,
    pub yield_count: u64,
    pub yield_wait_us: u64,
    pub max_yield_gap_us: u64,
    pub warm_resets: u32,
    pub last_reset_source: &'a str,
    pub shutdown_reason: &'a str,
    pub last_error: &'a str,
    pub last_exit_code: u64,
    pub last_rip: u64,
    pub xhci_bar_gpa: u64,
    pub tablet_active: bool,
    pub tablet_reports: u64,
    pub xhci_cmds: u64,
    pub xhci_ep0: u64,
    pub xhci_port_resets: u64,
    pub e1000_bar_gpa: u64,
    pub e1000_io_bar: u32,
    pub e1000_link_up: bool,
    pub e1000_tx_frames: u64,
    pub e1000_rx_frames: u64,
    pub e1000_dhcp_acks: u64,
    pub e1000_arp_replies: u64,
    pub net_lease_active: bool,
    pub net_lease_recoveries: u64,
    pub debug_tail: &'a str,
    pub serial_tail: &'a str,
}

/// Streams `svm_uefi::Guest::end()` result JSON (with trailing `'\n'`) in exact `serde_json`
/// lexicographical key order with zero intermediate DOM / `BTreeMap` allocations.
pub fn write_uefi_result_json_into(out: &mut String, v: &UefiResultJsonView<'_>) {
    out.push_str("{\"bochs_fb_gpa\":\"");
    push_hex_prefixed_u64(out, v.bochs_fb_gpa);
    out.push_str("\",\"cow_allocated_bytes\":");
    push_u64_dec(out, v.cow_allocated_bytes as u64);
    out.push_str(",\"cow_cap_pages\":");
    push_u64_dec(out, v.cow_cap_pages as u64);
    out.push_str(",\"cow_first_reject\":");
    write_cow_reject_opt(out, v.cow_first_reject);
    out.push_str(",\"cow_overflows\":");
    push_u64_dec(out, v.cow_overflows);
    out.push_str(",\"cow_pages\":");
    push_u64_dec(out, v.cow_pages as u64);
    out.push_str(",\"debug_tail\":");
    write_json_quoted_str_into(out, v.debug_tail);
    out.push_str(",\"disk\":");
    write_json_quoted_str_into(out, v.disk);
    out.push_str(",\"e1000_arp_replies\":");
    push_u64_dec(out, v.e1000_arp_replies);
    out.push_str(",\"e1000_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.e1000_bar_gpa);
    out.push_str("\",\"e1000_dhcp_acks\":");
    push_u64_dec(out, v.e1000_dhcp_acks);
    out.push_str(",\"e1000_io_bar\":\"");
    push_hex_prefixed_u64(out, u64::from(v.e1000_io_bar));
    out.push_str("\",\"e1000_link_up\":");
    push_bool(out, v.e1000_link_up);
    out.push_str(",\"e1000_rx_frames\":");
    push_u64_dec(out, v.e1000_rx_frames);
    out.push_str(",\"e1000_tx_frames\":");
    push_u64_dec(out, v.e1000_tx_frames);
    out.push_str(",\"elapsed_ms\":");
    push_u64_dec(out, v.elapsed_ms);
    out.push_str(",\"exits\":");
    push_u64_dec(out, v.exits);
    out.push_str(",\"fb_blits_skipped\":");
    push_u64_dec(out, v.fb_blits_skipped);
    out.push_str(",\"firmware\":");
    write_json_quoted_str_into(out, v.firmware);
    out.push_str(",\"frames_presented\":");
    push_u64_dec(out, v.frames_presented);
    out.push_str(",\"halted\":");
    push_bool(out, v.halted);
    out.push_str(",\"hlt_count\":");
    push_u64_dec(out, v.hlt_count);
    out.push_str(",\"hlt_immediate_wakes\":");
    push_u64_dec(out, v.hlt_immediate_wakes);
    out.push_str(",\"last_error\":");
    write_json_quoted_str_into(out, v.last_error);
    out.push_str(",\"last_exit_code\":\"");
    push_hex_prefixed_u64(out, v.last_exit_code);
    out.push_str("\",\"last_reset_source\":");
    write_json_quoted_str_into(out, v.last_reset_source);
    out.push_str(",\"last_rip\":\"");
    push_hex_prefixed_u64(out, v.last_rip);
    out.push_str("\",\"max_yield_gap_us\":");
    push_u64_dec(out, v.max_yield_gap_us);
    out.push_str(",\"mem_mib\":");
    push_u64_dec(out, v.mem_mib as u64);
    out.push_str(",\"net_lease_active\":");
    push_bool(out, v.net_lease_active);
    out.push_str(",\"net_lease_recoveries\":");
    push_u64_dec(out, v.net_lease_recoveries);
    out.push_str(",\"nvme_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.nvme_bar_gpa);
    out.push_str("\",\"nvme_read_us\":");
    push_u64_dec(out, v.nvme_read_us);
    out.push_str(",\"nvme_reads\":");
    push_u64_dec(out, v.nvme_reads);
    out.push_str(",\"nvme_write_us\":");
    push_u64_dec(out, v.nvme_write_us);
    out.push_str(",\"nvme_writes\":");
    push_u64_dec(out, v.nvme_writes);
    out.push_str(",\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"serial_tail\":");
    write_json_quoted_str_into(out, v.serial_tail);
    out.push_str(",\"shutdown_reason\":");
    write_json_quoted_str_into(out, v.shutdown_reason);
    out.push_str(",\"tablet_active\":");
    push_bool(out, v.tablet_active);
    out.push_str(",\"tablet_reports\":");
    push_u64_dec(out, v.tablet_reports);
    out.push_str(",\"vbe\":");
    write_vbe_json(out, &v.vbe);
    out.push_str(",\"warm_resets\":");
    push_u64_dec(out, u64::from(v.warm_resets));
    out.push_str(",\"xhci_bar_gpa\":\"");
    push_hex_prefixed_u64(out, v.xhci_bar_gpa);
    out.push_str("\",\"xhci_cmds\":");
    push_u64_dec(out, v.xhci_cmds);
    out.push_str(",\"xhci_ep0\":");
    push_u64_dec(out, v.xhci_ep0);
    out.push_str(",\"xhci_port_resets\":");
    push_u64_dec(out, v.xhci_port_resets);
    out.push_str(",\"yield_count\":");
    push_u64_dec(out, v.yield_count);
    out.push_str(",\"yield_wait_us\":");
    push_u64_dec(out, v.yield_wait_us);
    out.push_str("}\n");
}

/// Snapshot of NVMe PCI/controller state for `nvme_pci` telemetry summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvmePciSummaryFields {
    pub command: u16,
    pub bar0: u64,
    pub bar0_enabled: bool,
    pub msi_enabled: bool,
    pub msi_masked: bool,
    pub msi_pending: bool,
    pub msi_addr: u64,
    pub msi_data: u16,
    pub intx_disabled: bool,
    pub csts: u32,
    pub intms: u32,
    pub irq_asserted: bool,
    pub posts: u64,
}

/// Formats `svm_uefi::nvme_pci_summary_str` directly into `out` without `core::fmt`.
#[inline]
pub fn write_nvme_pci_summary_into(out: &mut String, f: &NvmePciSummaryFields) {
    out.push_str("cmd=");
    push_hex_prefixed_u16_6(out, f.command);
    out.push_str(" bar0=");
    push_hex_prefixed_u64(out, f.bar0);
    out.push_str("(en=");
    out.push(if f.bar0_enabled { '1' } else { '0' });
    out.push_str(") msi(en=");
    out.push(if f.msi_enabled { '1' } else { '0' });
    out.push_str(" mask=");
    out.push(if f.msi_masked { '1' } else { '0' });
    out.push_str(" pend=");
    out.push(if f.msi_pending { '1' } else { '0' });
    out.push_str(" addr=");
    push_hex_prefixed_u64(out, f.msi_addr);
    out.push_str(" data=");
    push_hex_prefixed_u16_6(out, f.msi_data);
    out.push_str(") intx_dis=");
    out.push(if f.intx_disabled { '1' } else { '0' });
    out.push_str(" csts=");
    push_hex_prefixed_u64(out, u64::from(f.csts));
    out.push_str(" intms=");
    push_hex_prefixed_u64(out, u64::from(f.intms));
    out.push_str(" irq_assert=");
    out.push(if f.irq_asserted { '1' } else { '0' });
    out.push_str(" posts=");
    push_u64_dec(out, f.posts);
}

/// Formats `managed_image_rev_tag` (`len={file_size}:hdr={hdr_hash:016x}`) into `out`.
#[inline]
pub fn write_managed_image_rev_tag_into(out: &mut String, file_size: u64, hdr_hash: u64) {
    out.push_str("len=");
    push_u64_dec(out, file_size);
    out.push_str(":hdr=");
    push_hex_u64_padded16(out, hdr_hash);
}

/// Formats `format_cow_full_error` directly into `out` without `core::fmt`.
#[inline]
pub fn write_cow_full_error_into(
    out: &mut String,
    reject: &UefiCowRejectView<'_>,
    used_pages: usize,
    cap_pages: usize,
    allocated_bytes: usize,
) {
    out.push_str("Windows CoW overlay full (nsid=");
    push_u64_dec(out, u64::from(reject.nsid));
    out.push_str(" lba=");
    push_u64_dec(out, reject.lba);
    out.push_str(" sectors=");
    push_u64_dec(out, reject.sectors);
    out.push_str(" reason=");
    out.push_str(reject.reason);
    out.push_str(" used=");
    push_u64_dec(out, used_pages as u64);
    out.push('/');
    push_u64_dec(out, cap_pages as u64);
    out.push_str(" pages, ");
    push_u64_dec(out, (allocated_bytes / (1024 * 1024)) as u64);
    out.push_str(" MiB allocated)");
}

/// Formats a `VMMCALL` trace entry directly into `out` without `core::fmt`.
#[inline]
pub fn write_vmmcall_trace_into(out: &mut String, rip: u64, rcx: u64, rdx: u64, r8: u64) {
    out.push_str("VMMCALL rip=");
    push_hex_prefixed_u64(out, rip);
    out.push_str(" rcx=");
    push_hex_prefixed_u64(out, rcx);
    out.push_str(" rdx=");
    push_hex_prefixed_u64(out, rdx);
    out.push_str(" r8=");
    push_hex_prefixed_u64(out, r8);
}

/// Formats a `WRMSR` trace entry directly into `out` without `core::fmt`.
#[inline]
pub fn write_wrmsr_trace_into(out: &mut String, msr: u32, val: u64, rip: u64) {
    out.push_str("WRMSR ");
    push_hex_prefixed_u64(out, u64::from(msr));
    out.push('=');
    push_hex_prefixed_u64(out, val);
    out.push_str(" rip=");
    push_hex_prefixed_u64(out, rip);
}

/// Formats a `RDMSR` trace entry directly into `out` without `core::fmt`.
#[inline]
pub fn write_rdmsr_trace_into(out: &mut String, msr: u32, rip: u64) {
    out.push_str("RDMSR ");
    push_hex_prefixed_u64(out, u64::from(msr));
    out.push_str(" rip=");
    push_hex_prefixed_u64(out, rip);
}

/// Formats an EOI retrigger NVMe trace entry (`e={exits} eoi_retrigger({tag}) vec={vec:#x}`).
#[inline]
pub fn write_eoi_retrigger_trace_into(out: &mut String, exits: u64, tag: &str, vector: u8) {
    out.push_str("e=");
    push_u64_dec(out, exits);
    out.push_str(" eoi_retrigger(");
    out.push_str(tag);
    out.push_str(") vec=");
    push_hex_prefixed_u64(out, u64::from(vector));
}

/// Formats a warm-reset trace marker (`--- warm reset #{count} ({source}) ---`).
#[inline]
pub fn write_warm_reset_trace_into(out: &mut String, count: u32, source: &str) {
    out.push_str("--- warm reset #");
    push_u64_dec(out, u64::from(count));
    out.push_str(" (");
    out.push_str(source);
    out.push_str(") ---");
}

/// Formats a warm-reset NVMe trace entry (`e={exits} warm_reset #{count} ({source})`).
#[inline]
pub fn write_warm_reset_nvme_trace_into(out: &mut String, exits: u64, count: u32, source: &str) {
    out.push_str("e=");
    push_u64_dec(out, exits);
    out.push_str(" warm_reset #");
    push_u64_dec(out, u64::from(count));
    out.push_str(" (");
    out.push_str(source);
    out.push(')');
}
