//! Pure-safe, `#![no_std]` hot-path helpers backing core kernel subsystems (`mem`, `npt`, `smp`,
//! `idt`, `cpu`, and `fat32`). Eliminates hot-path heap allocations, `core::fmt` dispatch,
//! linear slab scans, and temporary LFN/FAT32/NPT staging vectors while preserving bit-exact
//! output bytes and hardware/on-disk semantics.
#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const FAT32_MASK: u32 = 0x0FFF_FFFF;
const FAT32_DELETED: u8 = 0xE5;
const FAT32_LONG_NAME: u8 = 0x0F;

/// Fixed power-of-two slab allocation size classes used by the kernel heap allocator.
pub const SLAB_CLASS_SIZES: [usize; 8] = [16, 32, 64, 128, 256, 512, 1024, 2048];

/// Returns the slab class index in `0..SLAB_CLASS_SIZES.len()` for an allocation of `(size, align)`
/// in O(1) using `leading_zeros`, matching a linear scan over [`SLAB_CLASS_SIZES`] identically for
/// every `(size, align)` pair.
#[inline]
pub const fn slab_class_index(size: usize, align: usize) -> Option<usize> {
    let req = if size >= align { size } else { align };
    if req > 2048 {
        return None;
    }
    if req <= 16 {
        return Some(0);
    }
    Some((usize::BITS - (req - 1).leading_zeros() - 4) as usize)
}

/// Inline stack-backed set of `u64` page-table keys that avoids heap allocations for typical
/// dynamic NPT diffs and spills transparently to a `Vec<u64>` only above `N` entries.
pub struct InlineKeySet<const N: usize> {
    inline: [u64; N],
    len: usize,
    overflow: Vec<u64>,
}

impl<const N: usize> Default for InlineKeySet<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlineKeySet<N> {
    /// Creates an empty inline key set with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u64; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    /// Inserts `key` without allocating as long as the number of distinct buffered keys stays
    /// within inline capacity `N`.
    #[inline]
    pub fn push(&mut self, key: u64) {
        if self.overflow.is_empty() {
            let slice = &self.inline[..self.len];
            if slice.contains(&key) {
                return;
            }
            if self.len < N {
                self.inline[self.len] = key;
                self.len += 1;
                return;
            }
            self.overflow.reserve(N * 2);
            self.overflow.extend_from_slice(slice);
        }
        self.overflow.push(key);
    }

    /// Returns `true` when all inserted keys remain inline on the stack.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.overflow.is_empty()
    }

    /// Returns the exact count of distinct keys inserted into this set.
    #[inline]
    pub fn distinct_count(&mut self) -> usize {
        if self.overflow.is_empty() {
            return self.len;
        }
        self.overflow.sort_unstable();
        self.overflow.dedup();
        self.overflow.len()
    }
}

/// Saved Application Processor boot metadata retained across ACPI S3 sleep/resume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedApRecord {
    /// Local APIC / x2APIC identifier of the AP core.
    pub apic_id: u32,
    /// Top of the AP kernel stack.
    pub stack_top: u64,
    /// Base of the AP `%fs:` thread-local control block.
    pub tls_base: u64,
    /// Logical worker slot assigned to the AP core.
    pub worker_id: u32,
}

/// Fixed-capacity inline list of [`SavedApRecord`] entries enabling zero-allocation AP
/// registration at boot and zero-allocation snapshot copy on ACPI S3 resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedApList<const N: usize> {
    entries: [SavedApRecord; N],
    len: usize,
}

impl<const N: usize> Default for SavedApList<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> SavedApList<N> {
    /// Creates an empty inline saved-AP list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [SavedApRecord {
                apic_id: 0,
                stack_top: 0,
                tls_base: 0,
                worker_id: 0,
            }; N],
            len: 0,
        }
    }

    /// Appends one AP record; returns `false` if capacity `N` is already full.
    #[inline]
    pub fn push(&mut self, rec: SavedApRecord) -> bool {
        if self.len >= N {
            return false;
        }
        self.entries[self.len] = rec;
        self.len += 1;
        true
    }

    /// Returns the slice of recorded APs.
    #[inline]
    pub fn as_slice(&self) -> &[SavedApRecord] {
        &self.entries[..self.len]
    }

    /// Returns the number of recorded APs.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no AP records are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[inline]
fn push_u64_dec(mut n: u64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_i64_dec(n: i64, out: &mut String) {
    if n < 0 {
        out.push('-');
    }
    push_u64_dec(n.unsigned_abs(), out);
}

#[inline]
fn push_u64_hex_prefixed(mut n: u64, out: &mut String) {
    let mut buf = [0u8; 18];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = HEX_LOWER[(n & 0xF) as usize];
        n >>= 4;
        if n == 0 {
            break;
        }
    }
    idx -= 1;
    buf[idx] = b'x';
    idx -= 1;
    buf[idx] = b'0';
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u64_hex18(mut n: u64, out: &mut String) {
    let mut buf = [b'0'; 18];
    buf[1] = b'x';
    for idx in (2..18).rev() {
        buf[idx] = HEX_LOWER[(n & 0xF) as usize];
        n >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

struct StackWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> StackWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    #[inline]
    fn push_bytes(&mut self, src: &[u8]) {
        let avail = self.buf.len().saturating_sub(self.len);
        let take = src.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&src[..take]);
        self.len += take;
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_bytes(s.as_bytes());
    }

    #[inline]
    fn push_u64_dec(&mut self, mut n: u64) {
        let mut tmp = [0u8; 20];
        let mut idx = tmp.len();
        loop {
            idx -= 1;
            tmp[idx] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.push_bytes(&tmp[idx..]);
    }

    #[inline]
    fn push_u64_hex_prefixed(&mut self, mut n: u64) {
        let mut tmp = [0u8; 18];
        let mut idx = tmp.len();
        loop {
            idx -= 1;
            tmp[idx] = HEX_LOWER[(n & 0xF) as usize];
            n >>= 4;
            if n == 0 {
                break;
            }
        }
        idx -= 1;
        tmp[idx] = b'x';
        idx -= 1;
        tmp[idx] = b'0';
        self.push_bytes(&tmp[idx..]);
    }

    #[inline]
    fn push_u64_hex18(&mut self, mut n: u64) {
        let mut tmp = [b'0'; 18];
        tmp[1] = b'x';
        for idx in (2..18).rev() {
            tmp[idx] = HEX_LOWER[(n & 0xF) as usize];
            n >>= 4;
        }
        self.push_bytes(&tmp);
    }
}

/// Snapshot of calibrated TSC clock fields serialized for `GET /health`.
#[derive(Clone, Copy, Debug)]
pub struct ClockJsonInput<'a> {
    /// Current monotonic timestamp in nanoseconds.
    pub now_ns: u64,
    /// Calibration source identifier.
    pub source: &'a str,
    /// Initial measured TSC frequency in Hz.
    pub first_hz: u64,
    /// Whether the initial reading agreed with the secondary clock check.
    pub first_agrees: bool,
    /// Secondary timer reference frequency in Hz.
    pub timer_hz: u64,
    /// Active monotonic TSC frequency in Hz.
    pub hz: u64,
    /// Signed difference in ppm between `first_hz` and `hz`.
    pub first_error_ppm: i64,
    /// Calibration state string.
    pub state: &'a str,
}

/// Appends the `/health` clock JSON object into `out` with zero intermediate heap allocations.
pub fn write_clock_json_into(input: &ClockJsonInput<'_>, out: &mut String) {
    out.push_str("{\"now_ns\":");
    push_u64_dec(input.now_ns, out);
    out.push_str(",\"source\":\"");
    out.push_str(input.source);
    out.push_str("\",\"first_hz\":");
    push_u64_dec(input.first_hz, out);
    out.push_str(",\"first_agrees\":");
    out.push_str(if input.first_agrees { "true" } else { "false" });
    out.push_str(",\"timer_hz\":");
    push_u64_dec(input.timer_hz, out);
    out.push_str(",\"hz\":");
    push_u64_dec(input.hz, out);
    out.push_str(",\"first_error_ppm\":");
    push_i64_dec(input.first_error_ppm, out);
    out.push_str(",\"state\":\"");
    out.push_str(input.state);
    out.push_str("\"}");
}

/// Formats the `/health` clock JSON object into a single pre-reserved `String`.
pub fn format_clock_json(input: &ClockJsonInput<'_>) -> String {
    let mut out = String::with_capacity(144 + input.source.len() + input.state.len());
    write_clock_json_into(input, &mut out);
    out
}

/// CPU exception summary fields formatted for Ring-0 sandbox fault diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct FaultShortInput<'a> {
    /// Human-readable exception vector name.
    pub vector_name: &'a str,
    /// Architectural exception vector number.
    pub vector: u64,
    /// Architectural exception error code.
    pub error_code: u64,
    /// Faulting instruction pointer.
    pub rip: u64,
    /// Faulting linear address (`CR2`).
    pub cr2: u64,
    /// `RAX` register snapshot.
    pub rax: u64,
    /// `RDI` register snapshot.
    pub rdi: u64,
    /// `RSI` register snapshot.
    pub rsi: u64,
}

/// Appends the compact single-line exception summary into `out` with zero intermediate allocations.
pub fn write_fault_short_into(input: &FaultShortInput<'_>, out: &mut String) {
    out.push_str(input.vector_name);
    out.push_str(" (vec=");
    push_u64_dec(input.vector, out);
    out.push_str(" err=");
    push_u64_hex_prefixed(input.error_code, out);
    out.push_str(") RIP=");
    push_u64_hex18(input.rip, out);
    out.push_str(" CR2=");
    push_u64_hex18(input.cr2, out);
    out.push_str(" RAX=");
    push_u64_hex_prefixed(input.rax, out);
    out.push_str(" RDI=");
    push_u64_hex_prefixed(input.rdi, out);
    out.push_str(" RSI=");
    push_u64_hex_prefixed(input.rsi, out);
}

/// Formats the compact single-line exception summary into a single pre-reserved `String`.
pub fn format_fault_short(input: &FaultShortInput<'_>) -> String {
    let mut out = String::with_capacity(128 + input.vector_name.len());
    write_fault_short_into(input, &mut out);
    out
}

/// Fatal CPU exception register state formatted for the crash banner and crash log.
#[derive(Clone, Copy, Debug)]
pub struct ExceptionBannerInput<'a> {
    /// Human-readable exception vector name.
    pub name: &'a str,
    /// Architectural exception vector number.
    pub vector: u64,
    /// Faulting instruction pointer.
    pub rip: u64,
    /// Architectural exception error code.
    pub error_code: u64,
    /// Faulting linear address (`CR2`).
    pub cr2: u64,
    /// Stack pointer at exception entry.
    pub rsp: u64,
    /// `RAX` register snapshot.
    pub rax: u64,
    /// `RBX` register snapshot.
    pub rbx: u64,
    /// `RCX` register snapshot.
    pub rcx: u64,
    /// `RDX` register snapshot.
    pub rdx: u64,
}

/// Formats the fatal CPU exception banner strictly on a caller-owned `[u8; 320]` stack buffer
/// with zero heap allocations so crash reporting cannot deadlock inside the allocator.
pub fn format_exception_banner_stack<'b>(
    input: &ExceptionBannerInput<'_>,
    buf: &'b mut [u8; 320],
) -> &'b str {
    let mut w = StackWriter::new(buf);
    w.push_str("CPU EXCEPTION: ");
    w.push_str(input.name);
    w.push_str(" (VEC=");
    w.push_u64_dec(input.vector);
    w.push_str(")\nRIP=");
    w.push_u64_hex18(input.rip);
    w.push_str(" ERR=");
    w.push_u64_hex_prefixed(input.error_code);
    w.push_str("\nCR2=");
    w.push_u64_hex18(input.cr2);
    w.push_str(" RSP=");
    w.push_u64_hex18(input.rsp);
    w.push_str("\nRAX=");
    w.push_u64_hex_prefixed(input.rax);
    w.push_str(" RBX=");
    w.push_u64_hex_prefixed(input.rbx);
    w.push_str(" RCX=");
    w.push_u64_hex_prefixed(input.rcx);
    w.push_str(" RDX=");
    w.push_u64_hex_prefixed(input.rdx);
    let len = w.len;
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}

/// Appends the fatal CPU exception banner into `out` with zero intermediate allocations.
pub fn write_exception_banner_into(input: &ExceptionBannerInput<'_>, out: &mut String) {
    let mut stack = [0u8; 320];
    out.push_str(format_exception_banner_stack(input, &mut stack));
}

/// Counts free clusters (`entry & 0x0FFF_FFFF == 0`, cluster `>= 2`) in a FAT32 table chunk
/// without per-entry bounds checks or branches in the inner scan loop.
#[inline]
pub fn fat32_count_free_in_page(base_cluster: u32, fat_bytes: &[u8], entries: usize) -> u64 {
    let limit = entries.min(fat_bytes.len() / 4);
    let skip = usize::try_from(2u32.saturating_sub(base_cluster)).unwrap_or(limit);
    if skip >= limit {
        return 0;
    }
    let (chunks, _) = fat_bytes[skip * 4..limit * 4].as_chunks::<4>();
    let mut free = 0u64;
    for c in chunks {
        let v = u32::from_le_bytes(*c) & FAT32_MASK;
        free += u64::from(v == 0);
    }
    free
}

/// Appends up to `target_count - out.len()` free cluster numbers from a FAT32 table chunk into
/// `out`. Returns `true` once `out.len() >= target_count`.
#[inline]
pub fn fat32_collect_free_in_page(
    base_cluster: u32,
    fat_bytes: &[u8],
    entries: usize,
    target_count: usize,
    out: &mut Vec<u32>,
) -> bool {
    if out.len() >= target_count {
        return true;
    }
    let limit = entries.min(fat_bytes.len() / 4);
    let skip = usize::try_from(2u32.saturating_sub(base_cluster)).unwrap_or(limit);
    if skip >= limit {
        return false;
    }
    let (chunks, _) = fat_bytes[skip * 4..limit * 4].as_chunks::<4>();
    for (idx, c) in chunks.iter().enumerate() {
        if (u32::from_le_bytes(*c) & FAT32_MASK) == 0 {
            let Some(cluster) = base_cluster.checked_add((skip + idx) as u32) else {
                break;
            };
            out.push(cluster);
            if out.len() >= target_count {
                return true;
            }
        }
    }
    false
}

/// Returns the number of 32-byte directory slots before the `0x00` end-of-directory marker.
#[inline]
pub fn fat32_used_entries(cluster: &[u8]) -> usize {
    let (slots, _) = cluster.as_chunks::<32>();
    for (idx, slot) in slots.iter().enumerate() {
        if slot[0] == 0 {
            return idx;
        }
    }
    slots.len()
}

/// Marks every 32-byte directory slot in `entries` as deleted (`0xE5`).
#[inline]
pub fn fat32_delete_entries(entries: &mut [u8]) {
    let (slots, _) = entries.as_chunks_mut::<32>();
    for slot in slots {
        slot[0] = FAT32_DELETED;
    }
}

/// Validates whether a raw 32-byte directory slot is a well-formed file, folder, LFN, or deleted
/// FAT32 entry.
#[inline]
pub fn fat32_is_valid_dir_entry(entry: &[u8; 32]) -> bool {
    if entry[0] == FAT32_DELETED {
        return true;
    }
    if entry[11] == FAT32_LONG_NAME {
        return (1..=20).contains(&(entry[0] & 0x3F)) && entry[12] == 0 && entry[26..28] == [0, 0];
    }
    entry[11] & 0xC8 == 0
        && entry[0] != b' '
        && entry[..11]
            .iter()
            .all(|byte| *byte >= b' ' && !b"\"*+,./:;<=>?[\\]|".contains(byte))
}

/// Computes the standard VFAT 8.3 short-name checksum used in LFN directory entries.
#[inline]
pub const fn fat32_lfn_checksum(short11: &[u8; 11]) -> u8 {
    let mut sum = 0u8;
    let mut i = 0usize;
    while i < 11 {
        sum = sum.rotate_right(1).wrapping_add(short11[i]);
        i += 1;
    }
    sum
}

/// Encodes VFAT Long File Name directory entries for `name` and `short11` directly into a
/// caller-owned 20-entry stack array (max 255 UTF-16 code units) with zero heap allocations.
/// Returns the number of entries written to `out[..count]`.
pub fn fat32_build_lfn_entries_into(
    name: &str,
    short11: &[u8; 11],
    out: &mut [[u8; 32]; 20],
) -> usize {
    let mut chars = [0xFFFFu16; 260];
    let mut len = 0usize;
    for u in name.encode_utf16() {
        if len < 255 {
            chars[len] = u;
            len += 1;
        }
    }
    let n_chunks = len.div_ceil(13);
    if n_chunks == 0 {
        return 0;
    }
    if !len.is_multiple_of(13) {
        chars[len] = 0x0000;
    }
    let csum = fat32_lfn_checksum(short11);
    const OFFS: [usize; 13] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    let mut written = 0usize;
    for rev in (0..n_chunks).rev() {
        let e = &mut out[written];
        *e = [0u8; 32];
        let ord = (rev + 1) as u8 | if rev + 1 == n_chunks { 0x40 } else { 0 };
        e[0] = ord;
        e[11] = FAT32_LONG_NAME;
        e[13] = csum;
        let chunk = &chars[rev * 13..(rev + 1) * 13];
        for (i, &o) in OFFS.iter().enumerate() {
            let b = chunk[i].to_le_bytes();
            e[o] = b[0];
            e[o + 1] = b[1];
        }
        written += 1;
    }
    written
}

/// Appends a FAT32 data mount path (`"/data<index>"`) into `out` with zero `core::fmt` overhead.
#[inline]
pub fn write_fat32_data_mount_into(index: usize, out: &mut String) {
    out.push_str("/data");
    push_u64_dec(index as u64, out);
}

/// Appends a FAT32 `.BAK` backup status note into `out` with zero `core::fmt` overhead.
#[inline]
pub fn write_fat32_backup_note_into(copy: &str, byte_len: usize, out: &mut String) {
    out.push_str(" (backup saved to ");
    out.push_str(copy);
    out.push_str(" [");
    push_u64_dec(byte_len as u64, out);
    out.push_str(" B])");
}

/// Appends a verified ESP write receipt line into `out` with zero `core::fmt` overhead.
#[inline]
pub fn write_fat32_write_receipt_into(
    written_bytes: usize,
    rel: &str,
    note: &str,
    out: &mut String,
) {
    out.push_str("wrote ");
    push_u64_dec(written_bytes as u64, out);
    out.push_str(" bytes to ESP '");
    out.push_str(rel);
    out.push_str("' with readback verified");
    out.push_str(note);
}
