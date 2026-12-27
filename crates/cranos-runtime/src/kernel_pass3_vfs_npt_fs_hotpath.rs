#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal VFS, NPT, NTFS, FAT32, exFAT,
//! and ISO 9660 kernel subsystems.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::fs_hotpath::decode_utf16_units_fast;
use crate::vfs_bridge::MAX_VFS_BULK_PAYLOAD_BYTES;
use crate::wifi::storage::is_restricted_secret_path;

/// Returns `true` when a local `VFS2` request genuinely requires cloning the session's
/// `dir_home`/`mounts`/`grants` snapshot (virtual directory listings only, never host FS targets).
#[inline]
pub const fn vfs_needs_lease_snapshot(is_readdir: bool, is_host_target: bool) -> bool {
    is_readdir && !is_host_target
}

/// Returns the exact payload byte capacity for a document `OP_REPLACE` two-path message.
#[inline]
pub const fn vfs_replace_payload_capacity(
    folder_len: usize,
    hidden_len: usize,
    document_len: usize,
) -> usize {
    folder_len
        .saturating_mul(2)
        .saturating_add(hidden_len)
        .saturating_add(document_len)
        .saturating_add(2)
}

/// Packs regular-file `(is_dir = false, size = 0)` directory entry names directly into the
/// binary `VFS2` readdir page wire format without allocating intermediate `VfsDirEntry` structs
/// or per-entry `String`s. Output bytes and `next_cursor` match `pack_readdir_page_into` exactly.
pub fn pack_readdir_names_page_into<'a>(
    names: impl IntoIterator<Item = &'a str>,
    cursor: u64,
    cap: usize,
    out: &mut Vec<u8>,
) -> u32 {
    out.clear();
    let limit = cap.min(MAX_VFS_BULK_PAYLOAD_BYTES);
    let Ok(start) = usize::try_from(cursor) else {
        return 0;
    };
    let mut next_cursor: u32 = 0;

    let valid = names.into_iter().filter(|name| {
        !name.is_empty()
            && *name != "."
            && *name != ".."
            && !name.contains('/')
            && !name.bytes().any(|b| b == 0)
            && !is_restricted_secret_path(name)
    });

    for (idx, name) in valid.enumerate().skip(start) {
        let name_bytes = name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            continue;
        }
        let rec_len = 12 + name_bytes.len();
        if out.len() + rec_len > limit {
            next_cursor = u32::try_from(idx).unwrap_or(0);
            break;
        }
        let mut rec_hdr = [0u8; 12];
        rec_hdr[2..4].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.reserve(rec_len);
        out.extend_from_slice(&rec_hdr);
        out.extend_from_slice(name_bytes);
    }

    next_cursor
}

/// Computes word bounds and masks `(first_word, last_word, first_mask, last_mask)` for an
/// inclusive bit range `[first, last]` (caller guarantees `first <= last`).
/// When `first_word == last_word`, `first_mask == last_mask` holds the exact single-word mask.
#[inline]
pub const fn npt_range_word_masks(first: usize, last: usize) -> (usize, usize, u64, u64) {
    let w_first = first >> 6;
    let w_last = last >> 6;
    if w_first == w_last {
        let lo = first & 63;
        let count = (last - first) + 1;
        let mask = if count >= 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << lo
        };
        return (w_first, w_last, mask, mask);
    }
    let head_mask = u64::MAX << (first & 63);
    let tail_bits = (last & 63) + 1;
    let tail_mask = if tail_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };
    (w_first, w_last, head_mask, tail_mask)
}

/// Visits every set bit index `< total_bits` within `word` at `word_idx` in ascending order
/// using hardware `trailing_zeros` bit scanning (O(popcount) with zero heap allocations).
#[inline]
pub fn npt_visit_set_bits_in_word(
    word_idx: usize,
    word: u64,
    total_bits: usize,
    mut f: impl FnMut(usize),
) {
    let base = word_idx.saturating_mul(64);
    if base >= total_bits || word == 0 {
        return;
    }
    let rem = total_bits - base;
    let mut bits = if rem >= 64 {
        word
    } else {
        word & ((1u64 << rem) - 1)
    };
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        f(base + tz);
        bits &= bits - 1;
    }
}

/// Returns how many consecutive 2 MiB PDEs starting at slot `i2` (in `0..512`) fit within
/// `remaining_bytes` and the current 512-entry Page Directory page.
#[inline]
pub const fn npt_unmap_2m_batch_run(i2: usize, remaining_bytes: u64) -> usize {
    if i2 >= 512 {
        return 0;
    }
    let pages_rem = (remaining_bytes >> 21) as usize;
    let max_in_pd = 512 - i2;
    if pages_rem < max_in_pd {
        pages_rem
    } else {
        max_in_pd
    }
}

const NTFS_DEDUP_INLINE_CAP: usize = 32;
const NTFS_DEDUP_EMPTY_KEY: u64 = u64::MAX;

#[inline]
const fn mix_mft_hash(mut k: u64) -> usize {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k as usize
}

/// Hybrid NTFS directory deduplication index keyed by `mft_ref`:
/// uses inline stack storage (zero heap allocations) for directories up to 32 entries and
/// spills automatically to an $O(1)$ open-addressed hash table for large directories.
pub struct NtfsDedupIndex {
    inline: [(u64, u8, u32); NTFS_DEDUP_INLINE_CAP],
    inline_len: usize,
    table: Vec<(u64, u8, u32)>,
    count: usize,
}

impl Default for NtfsDedupIndex {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NtfsDedupIndex {
    /// Creates an empty deduplication index with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [(NTFS_DEDUP_EMPTY_KEY, 0, 0); NTFS_DEDUP_INLINE_CAP],
            inline_len: 0,
            table: Vec::new(),
            count: 0,
        }
    }

    /// Returns the number of tracked directory entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no entries are tracked.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Clears all tracked entries while retaining any allocated hash-table capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.count = 0;
        if !self.table.is_empty() {
            self.table.fill((NTFS_DEDUP_EMPTY_KEY, 0, 0));
        }
    }

    /// Looks up `mft_ref`, returning `Some((slot_idx, namespace))` when already seen.
    #[inline]
    pub fn find(&self, mft_ref: u64) -> Option<(usize, u8)> {
        if mft_ref == NTFS_DEDUP_EMPTY_KEY {
            return None;
        }
        if self.table.is_empty() {
            for &(k, ns, slot) in &self.inline[..self.inline_len] {
                if k == mft_ref {
                    return Some((slot as usize, ns));
                }
            }
            return None;
        }
        let mask = self.table.len() - 1;
        let mut idx = mix_mft_hash(mft_ref) & mask;
        loop {
            let (k, ns, slot) = self.table[idx];
            if k == mft_ref {
                return Some((slot as usize, ns));
            }
            if k == NTFS_DEDUP_EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Updates the stored filename namespace for an existing `mft_ref`.
    #[inline]
    pub fn update_namespace(&mut self, mft_ref: u64, namespace: u8) -> bool {
        if mft_ref == NTFS_DEDUP_EMPTY_KEY {
            return false;
        }
        if self.table.is_empty() {
            for entry in &mut self.inline[..self.inline_len] {
                if entry.0 == mft_ref {
                    entry.1 = namespace;
                    return true;
                }
            }
            return false;
        }
        let mask = self.table.len() - 1;
        let mut idx = mix_mft_hash(mft_ref) & mask;
        loop {
            let entry = &mut self.table[idx];
            if entry.0 == mft_ref {
                entry.1 = namespace;
                return true;
            }
            if entry.0 == NTFS_DEDUP_EMPTY_KEY {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Inserts a new `(mft_ref, namespace, slot_idx)` mapping (updates in place if present).
    pub fn insert(&mut self, mft_ref: u64, namespace: u8, slot_idx: usize) {
        if mft_ref == NTFS_DEDUP_EMPTY_KEY {
            return;
        }
        let slot_u32 = u32::try_from(slot_idx).unwrap_or(u32::MAX);
        if self.table.is_empty() {
            for entry in &mut self.inline[..self.inline_len] {
                if entry.0 == mft_ref {
                    entry.1 = namespace;
                    entry.2 = slot_u32;
                    return;
                }
            }
            if self.inline_len < NTFS_DEDUP_INLINE_CAP {
                self.inline[self.inline_len] = (mft_ref, namespace, slot_u32);
                self.inline_len += 1;
                self.count += 1;
                return;
            }
            self.grow_table(128);
        } else if (self.count + 1) * 2 > self.table.len() {
            let new_cap = self.table.len().saturating_mul(2).max(128);
            self.grow_table(new_cap);
        }
        let mask = self.table.len() - 1;
        let mut idx = mix_mft_hash(mft_ref) & mask;
        loop {
            let entry = &mut self.table[idx];
            if entry.0 == NTFS_DEDUP_EMPTY_KEY {
                *entry = (mft_ref, namespace, slot_u32);
                self.count += 1;
                return;
            }
            if entry.0 == mft_ref {
                entry.1 = namespace;
                entry.2 = slot_u32;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow_table(&mut self, new_cap: usize) {
        let cap = new_cap.next_power_of_two().max(128);
        let mut next = vec![(NTFS_DEDUP_EMPTY_KEY, 0u8, 0u32); cap];
        let mask = cap - 1;
        if self.table.is_empty() {
            for &(k, ns, slot) in &self.inline[..self.inline_len] {
                if k != NTFS_DEDUP_EMPTY_KEY {
                    let mut idx = mix_mft_hash(k) & mask;
                    while next[idx].0 != NTFS_DEDUP_EMPTY_KEY {
                        idx = (idx + 1) & mask;
                    }
                    next[idx] = (k, ns, slot);
                }
            }
            self.inline_len = 0;
        } else {
            for &(k, ns, slot) in &self.table {
                if k != NTFS_DEDUP_EMPTY_KEY {
                    let mut idx = mix_mft_hash(k) & mask;
                    while next[idx].0 != NTFS_DEDUP_EMPTY_KEY {
                        idx = (idx + 1) & mask;
                    }
                    next[idx] = (k, ns, slot);
                }
            }
        }
        self.table = next;
    }
}

/// Inline stack buffer for up to `N` 11-byte FAT32 8.3 short directory names, spilling to heap
/// only when a directory exceeds `N` entries.
pub struct Fat32ShortNameBuf<const N: usize = 64> {
    inline: [[u8; 11]; N],
    inline_len: usize,
    heap: Vec<[u8; 11]>,
}

impl<const N: usize> Default for Fat32ShortNameBuf<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Fat32ShortNameBuf<N> {
    /// Creates an empty short-name buffer with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [[0u8; 11]; N],
            inline_len: 0,
            heap: Vec::new(),
        }
    }

    /// Appends one 11-byte FAT32 short directory name.
    #[inline]
    pub fn push(&mut self, raw: [u8; 11]) {
        if self.heap.is_empty() {
            if self.inline_len < N {
                self.inline[self.inline_len] = raw;
                self.inline_len += 1;
                return;
            }
            self.heap.reserve(N.saturating_mul(2).max(16));
            self.heap.extend_from_slice(&self.inline[..self.inline_len]);
            self.inline_len = 0;
        }
        self.heap.push(raw);
    }

    /// Returns all stored short names as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[[u8; 11]] {
        if self.heap.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.heap
        }
    }

    /// Returns `true` when `raw` is already present in this buffer.
    #[inline]
    pub fn contains(&self, raw: &[u8; 11]) -> bool {
        self.as_slice().contains(raw)
    }

    /// Returns the number of stored short names.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when no short names are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[inline]
fn push_bytes_stack(buf: &mut [u8], pos: &mut usize, src: &[u8]) -> bool {
    let end = match pos.checked_add(src.len()) {
        Some(e) if e <= buf.len() => e,
        _ => return false,
    };
    buf[*pos..end].copy_from_slice(src);
    *pos = end;
    true
}

#[inline]
fn push_usize_stack(buf: &mut [u8], pos: &mut usize, mut val: usize) -> bool {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    push_bytes_stack(buf, pos, &tmp[i..])
}

/// Formats `"/{kind}{index}/{normalized_rel}"` directly into a caller-owned stack buffer with
/// zero heap allocations, matching `write_fat32_full_path_into` byte-for-byte.
/// Returns `None` when the formatted path would exceed `buf.len()`.
pub fn format_fat32_full_path_stack<'a>(
    kind: &str,
    index: usize,
    rel: &str,
    buf: &'a mut [u8],
) -> Option<&'a str> {
    let mut pos = 0usize;
    if !push_bytes_stack(buf, &mut pos, b"/")
        || !push_bytes_stack(buf, &mut pos, kind.as_bytes())
        || !push_usize_stack(buf, &mut pos, index)
    {
        return None;
    }
    for part in rel.trim().split('/').filter(|part| !part.is_empty()) {
        if !push_bytes_stack(buf, &mut pos, b"/")
            || !push_bytes_stack(buf, &mut pos, part.as_bytes())
        {
            return None;
        }
    }
    core::str::from_utf8(&buf[..pos]).ok()
}

/// Parses a prefixed volume path such as `"/iso0/models/q.gguf"` or `"exfat2:foo/bar"` into
/// `(vol_index, relative_tail)` with zero heap allocations.
pub fn parse_prefixed_vol_path<'a>(
    raw: &'a str,
    prefix: &str,
    missing_prefix_err: &'static str,
    missing_index_err: &'static str,
    invalid_index_err: &'static str,
) -> Result<(usize, &'a str), &'static str> {
    let s = raw.trim().trim_start_matches('/');
    let rest = s.strip_prefix(prefix).ok_or(missing_prefix_err)?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return Err(missing_index_err);
    }
    let idx = rest[..digits]
        .parse::<usize>()
        .map_err(|_| invalid_index_err)?;
    let tail = rest[digits..].strip_prefix(':').unwrap_or(&rest[digits..]);
    Ok((idx, if tail.is_empty() { "/" } else { tail }))
}

/// Incremental result of scanning one exFAT root-directory chunk for a volume label (`0x83`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExfatLabelScan {
    /// Volume label found and decoded.
    Found(String),
    /// Hit `0x00` end-of-directory marker; no label exists.
    EndOfDir,
    /// Neither label nor end-of-directory encountered in this chunk; continue to next chunk.
    Continue,
}

/// Scans one 32-byte-aligned exFAT directory chunk (e.g. 4 KiB stack tile) for a `0x83` volume
/// label entry without allocating a full cluster buffer.
pub fn exfat_scan_volume_label_chunk(chunk: &[u8]) -> ExfatLabelScan {
    let (slots, _) = chunk.as_chunks::<32>();
    for e in slots {
        if e[0] == 0x00 {
            return ExfatLabelScan::EndOfDir;
        }
        if e[0] == 0x83 {
            let n = usize::from(e[1]).min(11);
            let mut units = [0u16; 11];
            for (k, u) in units.iter_mut().take(n).enumerate() {
                let off = 2 + k * 2;
                *u = u16::from_le_bytes([e[off], e[off + 1]]);
            }
            return ExfatLabelScan::Found(decode_utf16_units_fast(&units[..n]));
        }
    }
    ExfatLabelScan::Continue
}

#[inline]
fn push_line_number_prefix(out: &mut String, line_no: usize) {
    let mut digits = [b' '; 24];
    let mut v = line_no as u64;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let count = digits.len() - pos;
    let pad = 4usize.saturating_sub(count);
    for _ in 0..pad {
        out.push(' ');
    }
    if let Ok(s) = core::str::from_utf8(&digits[pos..]) {
        out.push_str(s);
    }
    out.push_str(": ");
}

/// Streams numbered lines from `raw` directly into `out` with zero intermediate
/// `String::from_utf8_lossy` full-file allocation, producing output byte-identical to
/// `exfat::format_text_slice` for both valid and invalid UTF-8 inputs.
pub fn format_text_slice_into(
    raw: &[u8],
    total: u64,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
    out: &mut String,
) {
    out.clear();
    let skip = start_line.saturating_sub(1);
    let mut rem = raw;
    let mut line_idx = 0usize;
    let mut emitted = 0usize;

    while !rem.is_empty() && emitted < max_lines {
        let (line_bytes, next) = match rem.iter().position(|&b| b == b'\n') {
            Some(pos) => {
                let line_raw = &rem[..pos];
                (
                    line_raw.strip_suffix(b"\r").unwrap_or(line_raw),
                    &rem[pos + 1..],
                )
            }
            None => (rem, &[][..]),
        };
        rem = next;
        if line_idx < skip {
            line_idx += 1;
            continue;
        }
        let prev_len = out.len();
        push_line_number_prefix(out, line_idx + 1);
        for chunk in line_bytes.utf8_chunks() {
            out.push_str(chunk.valid());
            if !chunk.invalid().is_empty() {
                out.push('\u{FFFD}');
            }
        }
        out.push('\n');
        line_idx += 1;
        emitted += 1;
        if out.len() > max_bytes && prev_len > 0 {
            out.truncate(prev_len);
            out.push_str("... (truncated)\n");
            break;
        }
    }
    if out.is_empty() && total == 0 {
        out.push_str("(empty file)\n");
    }
}

/// Decodes `raw` as lossy UTF-8 and trims surrounding Unicode whitespace directly into `out`
/// with zero intermediate `Cow`/`String` allocations.
pub fn decode_trimmed_lossy_into(raw: &[u8], out: &mut String) {
    out.clear();
    if let Ok(s) = core::str::from_utf8(raw) {
        out.push_str(s.trim());
        return;
    }
    out.reserve(raw.len());
    for chunk in raw.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
    let trimmed_end = out.trim_end().len();
    out.truncate(trimmed_end);
    let lead = out.len() - out.trim_start().len();
    if lead > 0 {
        out.drain(..lead);
    }
}

/// Convenience wrapper returning a single-allocation trimmed lossy UTF-8 `String`.
pub fn decode_trimmed_lossy(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    decode_trimmed_lossy_into(raw, &mut out);
    out
}
