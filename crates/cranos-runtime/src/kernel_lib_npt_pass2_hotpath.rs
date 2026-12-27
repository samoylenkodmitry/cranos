//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers for `cranos-kernel`'s `lib.rs`
//! spine and `npt.rs` nested page-table engine (Pass 2).
//!
//! All formatting helpers bypass `core::fmt` entirely (using stack decimal/hex lookup tables),
//! and every JSON/diagnostic writer provides a non-clearing `append_*_into` entry point so
//! callers can embed payloads inside larger objects without clobbering prefixes.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt::{self, Write as _};
use core::ops::Range;

const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Appends decimal `val` into `out` without invoking `core::fmt`.
#[inline]
pub fn push_dec_u64(out: &mut String, mut val: u64) {
    if val < 10 {
        out.push((b'0' + val as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while val >= 100 {
        let rem = ((val % 100) as usize) * 2;
        val /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if val >= 10 {
        let rem = (val as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + val as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Appends `0x`-prefixed lowercase hexadecimal `val` into `out` matching `{val:#x}`.
#[inline]
pub fn push_hex_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 18];
    let mut pos = 18usize;
    loop {
        pos -= 1;
        buf[pos] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    pos -= 2;
    buf[pos] = b'0';
    buf[pos + 1] = b'x';
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Appends `s` escaped with Rust `Debug` string quotes (`"..."`) without invoking `core::fmt`.
pub fn push_rust_debug_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut clean_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..0x7F).contains(&b) && b != b'"' && b != b'\\' && b != b'\'' {
            i += 1;
            continue;
        }
        if clean_start < i {
            out.push_str(&s[clean_start..i]);
        }
        if b < 0x80 {
            match b {
                b'\t' => out.push_str("\\t"),
                b'\r' => out.push_str("\\r"),
                b'\n' => out.push_str("\\n"),
                b'\\' => out.push_str("\\\\"),
                b'"' => out.push_str("\\\""),
                b'\'' => out.push('\''),
                b'\0' => out.push_str("\\0"),
                _ => {
                    out.push_str("\\u{");
                    push_hex_u32_bare(out, u32::from(b));
                    out.push('}');
                }
            }
            i += 1;
            clean_start = i;
        } else {
            let Some(ch) = s[i..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();
            if ch.is_control() {
                out.push_str("\\u{");
                push_hex_u32_bare(out, ch as u32);
                out.push('}');
            } else {
                out.push_str(&s[i..i + ch_len]);
            }
            i += ch_len;
            clean_start = i;
        }
    }
    if clean_start < bytes.len() {
        out.push_str(&s[clean_start..]);
    }
    out.push('"');
}

#[inline]
fn push_hex_u32_bare(out: &mut String, mut val: u32) {
    let mut buf = [0u8; 8];
    let mut pos = 8usize;
    loop {
        pos -= 1;
        buf[pos] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Fixed-capacity stack UTF-8 buffer for OOM-safe bare-metal panic banner formatting.
#[derive(Clone)]
pub struct StackPanicBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
    truncated: bool,
}

impl<const N: usize> Default for StackPanicBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackPanicBuf<N> {
    /// Creates an empty stack buffer of capacity `N` bytes.
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
            truncated: false,
        }
    }

    /// Resets the buffer length to zero without allocating.
    pub fn clear(&mut self) {
        self.len = 0;
        self.truncated = false;
    }

    /// Returns the valid UTF-8 text written so far.
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    /// Returns the number of valid UTF-8 bytes stored.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero bytes have been written.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if any written chunk was truncated to fit within `N` bytes.
    #[inline]
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Appends `s`, truncating cleanly on a UTF-8 char boundary if `N` bytes are exceeded.
    pub fn push_str(&mut self, s: &str) {
        let rem = N.saturating_sub(self.len);
        if rem == 0 {
            if !s.is_empty() {
                self.truncated = true;
            }
            return;
        }
        let mut take = s.len().min(rem);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        if take < s.len() {
            self.truncated = true;
        }
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
    }
}

impl<const N: usize> fmt::Write for StackPanicBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

/// Formats `"CRANOS RUST PANIC\n{info}"` directly into stack buffer `buf` with zero heap allocations.
pub fn format_panic_banner_into<'a, const N: usize>(
    buf: &'a mut StackPanicBuf<N>,
    info: fmt::Arguments<'_>,
) -> &'a str {
    buf.clear();
    buf.push_str("CRANOS RUST PANIC\n");
    let _ = buf.write_fmt(info);
    buf.as_str()
}

/// Borrowed register snapshot matching `cranos-kernel`'s `idt::FaultInfo` layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultInfoView {
    /// Hardware exception vector number.
    pub vector: u64,
    /// CPU-pushed error code.
    pub error_code: u64,
    /// Instruction pointer at fault.
    pub rip: u64,
    /// Faulting linear address (`CR2`).
    pub cr2: u64,
    /// Stack pointer at fault.
    pub rsp: u64,
    /// `RAX` register value.
    pub rax: u64,
    /// `RBX` register value.
    pub rbx: u64,
    /// `RCX` register value.
    pub rcx: u64,
    /// `RDX` register value.
    pub rdx: u64,
    /// `RSI` register value.
    pub rsi: u64,
    /// `RDI` register value.
    pub rdi: u64,
}

/// Borrowed fault payload matching `cranos-kernel`'s `sandbox::SandboxFault` layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxFaultView<'a> {
    /// Captured hardware exception registers.
    pub fault: FaultInfoView,
    /// Execution time prior to fault in nanoseconds.
    pub elapsed_ns: u64,
    /// Total assembled machine code length in bytes.
    pub code_bytes: usize,
    /// Offset of faulting instruction inside the sandbox code buffer, if in range.
    pub code_offset: Option<usize>,
    /// Hex dump of bytes around the faulting instruction.
    pub faulting_bytes_hex: &'a str,
    /// Human-readable page-fault decode string.
    pub pf_reason: &'a str,
    /// Suggested code patch hint.
    pub patch_hint: &'a str,
}

/// Borrowed view matching `cranos-kernel`'s `sandbox::SandboxError` variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxErrorView<'a> {
    /// Sandbox runner is not ready or currently busy.
    NotReady(&'a str),
    /// Assembly error string.
    Assemble(&'a str),
    /// Execution fault details.
    Fault(SandboxFaultView<'a>),
}

/// Appends the exact `Debug` representation of `err` into `out` without clearing `out`
/// and without invoking `core::fmt`.
pub fn append_sandbox_error_debug_into(out: &mut String, err: SandboxErrorView<'_>) {
    match err {
        SandboxErrorView::NotReady(msg) => {
            out.push_str("NotReady(");
            push_rust_debug_str(out, msg);
            out.push(')');
        }
        SandboxErrorView::Assemble(msg) => {
            out.push_str("Assemble(");
            push_rust_debug_str(out, msg);
            out.push(')');
        }
        SandboxErrorView::Fault(f) => {
            out.push_str("Fault(SandboxFault { fault: FaultInfo { vector: ");
            push_dec_u64(out, f.fault.vector);
            out.push_str(", error_code: ");
            push_dec_u64(out, f.fault.error_code);
            out.push_str(", rip: ");
            push_dec_u64(out, f.fault.rip);
            out.push_str(", cr2: ");
            push_dec_u64(out, f.fault.cr2);
            out.push_str(", rsp: ");
            push_dec_u64(out, f.fault.rsp);
            out.push_str(", rax: ");
            push_dec_u64(out, f.fault.rax);
            out.push_str(", rbx: ");
            push_dec_u64(out, f.fault.rbx);
            out.push_str(", rcx: ");
            push_dec_u64(out, f.fault.rcx);
            out.push_str(", rdx: ");
            push_dec_u64(out, f.fault.rdx);
            out.push_str(", rsi: ");
            push_dec_u64(out, f.fault.rsi);
            out.push_str(", rdi: ");
            push_dec_u64(out, f.fault.rdi);
            out.push_str(" }, elapsed_ns: ");
            push_dec_u64(out, f.elapsed_ns);
            out.push_str(", code_bytes: ");
            push_dec_u64(out, f.code_bytes as u64);
            out.push_str(", code_offset: ");
            match f.code_offset {
                Some(off) => {
                    out.push_str("Some(");
                    push_dec_u64(out, off as u64);
                    out.push(')');
                }
                None => out.push_str("None"),
            }
            out.push_str(", faulting_bytes_hex: ");
            push_rust_debug_str(out, f.faulting_bytes_hex);
            out.push_str(", pf_reason: ");
            push_rust_debug_str(out, f.pf_reason);
            out.push_str(", patch_hint: ");
            push_rust_debug_str(out, f.patch_hint);
            out.push_str(" })");
        }
    }
}

/// Clears `out` and writes the exact `Debug` representation of `err` without invoking `core::fmt`.
pub fn write_sandbox_error_debug_into(out: &mut String, err: SandboxErrorView<'_>) {
    out.clear();
    append_sandbox_error_debug_into(out, err);
}

/// Precomputes the maximum tail bytes held back during SSE streaming to prevent split
/// stop-sequence or `<tool_call>` emissions.
#[inline]
pub fn compute_sse_max_hold(stops: &[String], external_tools: bool) -> usize {
    let mut hold = if external_tools { 12usize } else { 0usize };
    for s in stops {
        let h = s.len().saturating_sub(1);
        if h > hold {
            hold = h;
        }
    }
    hold
}

/// Incrementally locates the earliest byte offset of any stop sequence in `raw_text` after
/// appending new bytes beyond `prev_len`.
///
/// Assuming no stop sequence existed strictly within `&raw_text[..prev_len]`, this returns the
/// exact same earliest byte offset as scanning `raw_text` from byte 0 while running in
/// `O((raw_text.len() - prev_len) + seq.len())` per token instead of `O(raw_text.len())`.
#[inline]
pub fn find_stop_sequence_incremental(
    raw_text: &str,
    prev_len: usize,
    stops: &[String],
) -> Option<usize> {
    if stops.is_empty() {
        return None;
    }
    let prev = prev_len.min(raw_text.len());
    let mut earliest: Option<usize> = None;
    for seq in stops {
        if seq.is_empty() {
            return Some(0);
        }
        let mut scan_from = prev.saturating_sub(seq.len() - 1);
        while scan_from > 0 && !raw_text.is_char_boundary(scan_from) {
            scan_from -= 1;
        }
        if let Some(rel) = raw_text[scan_from..].find(seq.as_str()) {
            let pos = scan_from + rel;
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    earliest
}

/// Computes the largest UTF-8-aligned byte offset `>= emitted_bytes` safe to flush over SSE
/// without exposing a partial stop sequence or inline `<tool_call>` tag.
#[inline]
pub fn compute_sse_safe_emit_end(
    raw_text: &str,
    emitted_bytes: usize,
    max_hold: usize,
    external_tools: bool,
) -> usize {
    if emitted_bytes >= raw_text.len() {
        return emitted_bytes.min(raw_text.len());
    }
    let hold_inline = if external_tools {
        raw_text[emitted_bytes..]
            .find("<tool_call>")
            .map(|rel| emitted_bytes + rel)
    } else {
        None
    };
    let mut safe_end = hold_inline.unwrap_or_else(|| raw_text.len().saturating_sub(max_hold));
    if safe_end < emitted_bytes {
        return emitted_bytes;
    }
    while safe_end > emitted_bytes && !raw_text.is_char_boundary(safe_end) {
        safe_end -= 1;
    }
    safe_end
}

/// Returns the valid-bit mask for word `word_idx` inside a bitmap covering `chunk_count` bits.
#[inline]
pub const fn bitmap_word_mask(word_idx: usize, chunk_count: usize) -> u64 {
    let base = word_idx.saturating_mul(64);
    if base >= chunk_count {
        return 0;
    }
    let rem = chunk_count - base;
    if rem >= 64 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Returns `true` when every bit in `[first_chunk..=last_chunk]` is set in `words` (64 bits/word).
#[inline]
pub fn bitmap_words_range_all_set(
    words: &[u64],
    chunk_count: usize,
    first_chunk: usize,
    last_chunk: usize,
) -> bool {
    if first_chunk > last_chunk || first_chunk >= chunk_count {
        return true;
    }
    let last = last_chunk.min(chunk_count - 1);
    let w_first = first_chunk >> 6;
    let w_last = last >> 6;
    if w_last >= words.len() {
        return false;
    }
    if w_first == w_last {
        let lo = first_chunk & 63;
        let count = (last - first_chunk) + 1;
        let mask = if count >= 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << lo
        };
        return (words[w_first] & mask) == mask;
    }
    let head_mask = u64::MAX << (first_chunk & 63);
    if (words[w_first] & head_mask) != head_mask {
        return false;
    }
    for &w in &words[(w_first + 1)..w_last] {
        if w != u64::MAX {
            return false;
        }
    }
    let tail_bits = (last & 63) + 1;
    let tail_mask = if tail_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };
    (words[w_last] & tail_mask) == tail_mask
}

/// Returns `true` when any bit in `[first_chunk..=last_chunk]` is set in `words` (64 bits/word).
#[inline]
pub fn bitmap_words_range_any_set(
    words: &[u64],
    chunk_count: usize,
    first_chunk: usize,
    last_chunk: usize,
) -> bool {
    if first_chunk > last_chunk || first_chunk >= chunk_count {
        return false;
    }
    let last = last_chunk.min(chunk_count - 1);
    let w_first = first_chunk >> 6;
    let w_last = (last >> 6).min(words.len().saturating_sub(1));
    if w_first >= words.len() {
        return false;
    }
    if w_first == w_last {
        let lo = first_chunk & 63;
        let count = (last - first_chunk) + 1;
        let mask = if count >= 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << lo
        };
        return (words[w_first] & mask) != 0;
    }
    let head_mask = u64::MAX << (first_chunk & 63);
    if (words[w_first] & head_mask) != 0 {
        return true;
    }
    for &w in &words[(w_first + 1)..w_last] {
        if w != 0 {
            return true;
        }
    }
    let tail_bits = (last & 63) + 1;
    let tail_mask = if tail_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };
    (words[w_last] & tail_mask) != 0
}

/// Returns `true` when at least one valid bit `< chunk_count` is zero.
#[inline]
pub fn bitmap_words_has_any_unmapped(words: &[u64], chunk_count: usize) -> bool {
    let used_words = chunk_count.div_ceil(64).min(words.len());
    for (idx, &w) in words[..used_words].iter().enumerate() {
        let mask = bitmap_word_mask(idx, chunk_count);
        if (w & mask) != mask {
            return true;
        }
    }
    used_words * 64 < chunk_count
}

/// Returns `true` when at least one valid bit `< chunk_count` is set.
#[inline]
pub fn bitmap_words_has_any_mapped(words: &[u64], chunk_count: usize) -> bool {
    let used_words = chunk_count.div_ceil(64).min(words.len());
    for (idx, &w) in words[..used_words].iter().enumerate() {
        let mask = bitmap_word_mask(idx, chunk_count);
        if (w & mask) != 0 {
            return true;
        }
    }
    false
}

/// Counts total set bits `< chunk_count` across `words` using hardware `count_ones`.
#[inline]
pub fn bitmap_words_count_mapped(words: &[u64], chunk_count: usize) -> usize {
    let used_words = chunk_count.div_ceil(64).min(words.len());
    let mut total = 0usize;
    for (idx, &w) in words[..used_words].iter().enumerate() {
        total += (w & bitmap_word_mask(idx, chunk_count)).count_ones() as usize;
    }
    total
}

/// Appends `"NPT page allocation {pa:#x} is not a valid 4 KiB physical frame"` into `out`.
pub fn append_npt_invalid_page_alloc_err_into(out: &mut String, pa: u64) {
    out.push_str("NPT page allocation ");
    push_hex_u64(out, pa);
    out.push_str(" is not a valid 4 KiB physical frame");
}

/// Formats `"NPT page allocation {pa:#x} is not a valid 4 KiB physical frame"`.
pub fn fmt_npt_invalid_page_alloc_err(pa: u64) -> String {
    let mut out = String::with_capacity(80);
    append_npt_invalid_page_alloc_err_into(&mut out, pa);
    out
}

/// Appends `"sparse NPT guest RAM ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn append_npt_sparse_ram_align_err_into(out: &mut String, size_u64: u64) {
    out.push_str("sparse NPT guest RAM (");
    push_hex_u64(out, size_u64);
    out.push_str(" B) must be non-zero and 2 MiB aligned");
}

/// Formats `"sparse NPT guest RAM ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn fmt_npt_sparse_ram_align_err(size_u64: u64) -> String {
    let mut out = String::with_capacity(80);
    append_npt_sparse_ram_align_err_into(&mut out, size_u64);
    out
}

/// Appends `"sparse guest frame {hpa:#x} is not 2 MiB aligned"`.
pub fn append_npt_sparse_frame_align_err_into(out: &mut String, hpa: u64) {
    out.push_str("sparse guest frame ");
    push_hex_u64(out, hpa);
    out.push_str(" is not 2 MiB aligned");
}

/// Formats `"sparse guest frame {hpa:#x} is not 2 MiB aligned"`.
pub fn fmt_npt_sparse_frame_align_err(hpa: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_sparse_frame_align_err_into(&mut out, hpa);
    out
}

/// Appends `"CoW snapshot NPT guest RAM ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn append_npt_cow_ram_align_err_into(out: &mut String, size_u64: u64) {
    out.push_str("CoW snapshot NPT guest RAM (");
    push_hex_u64(out, size_u64);
    out.push_str(" B) must be non-zero and 2 MiB aligned");
}

/// Formats `"CoW snapshot NPT guest RAM ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn fmt_npt_cow_ram_align_err(size_u64: u64) -> String {
    let mut out = String::with_capacity(96);
    append_npt_cow_ram_align_err_into(&mut out, size_u64);
    out
}

/// Appends `"snapshot chunk {chunk_idx} out of guest RAM bounds"`.
pub fn append_npt_snapshot_chunk_oob_err_into(out: &mut String, chunk_idx: usize) {
    out.push_str("snapshot chunk ");
    push_dec_u64(out, chunk_idx as u64);
    out.push_str(" out of guest RAM bounds");
}

/// Formats `"snapshot chunk {chunk_idx} out of guest RAM bounds"`.
pub fn fmt_npt_snapshot_chunk_oob_err(chunk_idx: usize) -> String {
    let mut out = String::with_capacity(64);
    append_npt_snapshot_chunk_oob_err_into(&mut out, chunk_idx);
    out
}

/// Appends `"snapshot frame {ro_hpa:#x} is not 2 MiB aligned"`.
pub fn append_npt_snapshot_frame_align_err_into(out: &mut String, ro_hpa: u64) {
    out.push_str("snapshot frame ");
    push_hex_u64(out, ro_hpa);
    out.push_str(" is not 2 MiB aligned");
}

/// Formats `"snapshot frame {ro_hpa:#x} is not 2 MiB aligned"`.
pub fn fmt_npt_snapshot_frame_align_err(ro_hpa: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_snapshot_frame_align_err_into(&mut out, ro_hpa);
    out
}

/// Appends `"NPT guest RAM {guest_hpa:#x} ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn append_npt_guest_ram_align_err_into(out: &mut String, guest_hpa: u64, size_u64: u64) {
    out.push_str("NPT guest RAM ");
    push_hex_u64(out, guest_hpa);
    out.push_str(" (");
    push_hex_u64(out, size_u64);
    out.push_str(" B) must be non-zero and 2 MiB aligned");
}

/// Formats `"NPT guest RAM {guest_hpa:#x} ({size_u64:#x} B) must be non-zero and 2 MiB aligned"`.
pub fn fmt_npt_guest_ram_align_err(guest_hpa: u64, size_u64: u64) -> String {
    let mut out = String::with_capacity(96);
    append_npt_guest_ram_align_err_into(&mut out, guest_hpa, size_u64);
    out
}

/// Appends `"CoW private frame {dst_hpa:#x} is not 2 MiB aligned"`.
pub fn append_npt_cow_frame_align_err_into(out: &mut String, dst_hpa: u64) {
    out.push_str("CoW private frame ");
    push_hex_u64(out, dst_hpa);
    out.push_str(" is not 2 MiB aligned");
}

/// Formats `"CoW private frame {dst_hpa:#x} is not 2 MiB aligned"`.
pub fn fmt_npt_cow_frame_align_err(dst_hpa: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_cow_frame_align_err_into(&mut out, dst_hpa);
    out
}

/// Appends `"NPT diff requires {pages_needed} table pages (exceeds limit {limit})"`.
pub fn append_npt_diff_pages_limit_err_into(out: &mut String, pages_needed: usize, limit: usize) {
    out.push_str("NPT diff requires ");
    push_dec_u64(out, pages_needed as u64);
    out.push_str(" table pages (exceeds limit ");
    push_dec_u64(out, limit as u64);
    out.push(')');
}

/// Formats `"NPT diff requires {pages_needed} table pages (exceeds limit {limit})"`.
pub fn fmt_npt_diff_pages_limit_err(pages_needed: usize, limit: usize) -> String {
    let mut out = String::with_capacity(80);
    append_npt_diff_pages_limit_err_into(&mut out, pages_needed, limit);
    out
}

/// Appends `"NPT live table pages {live} + {pages_needed} exceeds limit {limit}"`.
pub fn append_npt_live_pages_limit_err_into(
    out: &mut String,
    live: usize,
    pages_needed: usize,
    limit: usize,
) {
    out.push_str("NPT live table pages ");
    push_dec_u64(out, live as u64);
    out.push_str(" + ");
    push_dec_u64(out, pages_needed as u64);
    out.push_str(" exceeds limit ");
    push_dec_u64(out, limit as u64);
}

/// Formats `"NPT live table pages {live} + {pages_needed} exceeds limit {limit}"`.
pub fn fmt_npt_live_pages_limit_err(live: usize, pages_needed: usize, limit: usize) -> String {
    let mut out = String::with_capacity(80);
    append_npt_live_pages_limit_err_into(&mut out, live, pages_needed, limit);
    out
}

/// Appends `"NPT diff spans too many {kind} ({count})"`.
pub fn append_npt_span_too_many_err_into(out: &mut String, kind: &str, count: u64) {
    out.push_str("NPT diff spans too many ");
    out.push_str(kind);
    out.push_str(" (");
    push_dec_u64(out, count);
    out.push(')');
}

/// Formats `"NPT diff spans too many {kind} ({count})"`.
pub fn fmt_npt_span_too_many_err(kind: &str, count: u64) -> String {
    let mut out = String::with_capacity(kind.len() + 48);
    append_npt_span_too_many_err_into(&mut out, kind, count);
    out
}

/// Appends `"invalid dynamic NPT range {start:#x}..{end:#x}"`.
pub fn append_npt_invalid_dynamic_range_err_into(out: &mut String, start: u64, end: u64) {
    out.push_str("invalid dynamic NPT range ");
    push_hex_u64(out, start);
    out.push_str("..");
    push_hex_u64(out, end);
}

/// Formats `"invalid dynamic NPT range {start:#x}..{end:#x}"`.
pub fn fmt_npt_invalid_dynamic_range_err(start: u64, end: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_invalid_dynamic_range_err_into(&mut out, start, end);
    out
}

/// Appends `"dynamic NPT range {start:#x}..{end:#x} overlaps guest RAM (low=0..{low:#x}, high={high:?})"`.
pub fn append_npt_range_overlaps_ram_err_into(
    out: &mut String,
    start: u64,
    end: u64,
    low_bytes: u64,
    high_range: Option<Range<u64>>,
) {
    out.push_str("dynamic NPT range ");
    push_hex_u64(out, start);
    out.push_str("..");
    push_hex_u64(out, end);
    out.push_str(" overlaps guest RAM (low=0..");
    push_hex_u64(out, low_bytes);
    out.push_str(", high=");
    match high_range {
        Some(r) => {
            out.push_str("Some(");
            push_dec_u64(out, r.start);
            out.push_str("..");
            push_dec_u64(out, r.end);
            out.push(')');
        }
        None => out.push_str("None"),
    }
    out.push(')');
}

/// Formats `"dynamic NPT range {start:#x}..{end:#x} overlaps guest RAM (low=0..{low:#x}, high={high:?})"`.
pub fn fmt_npt_range_overlaps_ram_err(
    start: u64,
    end: u64,
    low_bytes: u64,
    high_range: Option<Range<u64>>,
) -> String {
    let mut out = String::with_capacity(144);
    append_npt_range_overlaps_ram_err_into(&mut out, start, end, low_bytes, high_range);
    out
}

/// Appends `"internal NPT error: untracked table page {pa:#x}"`.
pub fn append_npt_untracked_table_page_err_into(out: &mut String, pa: u64) {
    out.push_str("internal NPT error: untracked table page ");
    push_hex_u64(out, pa);
}

/// Formats `"internal NPT error: untracked table page {pa:#x}"`.
pub fn fmt_npt_untracked_table_page_err(pa: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_untracked_table_page_err_into(&mut out, pa);
    out
}

/// Appends `"unexpected 1 GiB NPT leaf at GPA {gpa:#x}"`.
pub fn append_npt_unexpected_1g_leaf_err_into(out: &mut String, gpa: u64) {
    out.push_str("unexpected 1 GiB NPT leaf at GPA ");
    push_hex_u64(out, gpa);
}

/// Formats `"unexpected 1 GiB NPT leaf at GPA {gpa:#x}"`.
pub fn fmt_npt_unexpected_1g_leaf_err(gpa: u64) -> String {
    let mut out = String::with_capacity(64);
    append_npt_unexpected_1g_leaf_err_into(&mut out, gpa);
    out
}

/// Snapshot telemetry for an `NptTable` instance formatted without allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NptTableStats {
    /// Total guest RAM covered by the NPT in bytes.
    pub total_ram_bytes: u64,
    /// Number of currently live dynamically allocated PDPT/PD/PT pages.
    pub table_page_count: usize,
    /// Count of demand-zero 2 MiB faults resolved.
    pub demand_faults: u64,
    /// Count of Copy-on-Write faults resolved.
    pub cow_faults: u64,
    /// Total private copy memory consumed in bytes.
    pub copied_bytes: u64,
    /// Whether the guest can still allocate demand or CoW frames.
    pub can_grow: bool,
}

/// Appends a compact JSON telemetry object for `stats` into `out` without clearing `out`.
pub fn append_npt_table_stats_json_into(out: &mut String, stats: &NptTableStats) {
    out.push_str("{\"total_ram_bytes\":");
    push_dec_u64(out, stats.total_ram_bytes);
    out.push_str(",\"table_page_count\":");
    push_dec_u64(out, stats.table_page_count as u64);
    out.push_str(",\"demand_faults\":");
    push_dec_u64(out, stats.demand_faults);
    out.push_str(",\"cow_faults\":");
    push_dec_u64(out, stats.cow_faults);
    out.push_str(",\"copied_bytes\":");
    push_dec_u64(out, stats.copied_bytes);
    out.push_str(",\"can_grow\":");
    out.push_str(if stats.can_grow { "true" } else { "false" });
    out.push('}');
}

/// Clears `out` and writes a compact JSON telemetry object for `stats`.
pub fn write_npt_table_stats_json_into(out: &mut String, stats: &NptTableStats) {
    out.clear();
    append_npt_table_stats_json_into(out, stats);
}
