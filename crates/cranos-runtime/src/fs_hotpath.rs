#![forbid(unsafe_code)]
//! Zero-allocation ext4, NTFS, FAT32, exFAT, ISO-9660/Joliet, GPT, and block-DMA metadata
//! parsing, binary-search extent lookup, contiguous run coalescing, streaming data-run decoding,
//! and UTF-16LE/UTF-16BE matching.

use alloc::string::String;
use alloc::vec::Vec;

use crate::model_load::DiskExtent;

/// Magic header for ext4 extent tree nodes (`eh_magic`).
pub const EXT4_EXT_MAGIC: u16 = 0xF30A;

/// Parsed 12-byte ext4 extent node header (`ext4_extent_header`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext4ExtentHeader {
    pub entries: usize,
    pub depth: u16,
}

/// Parsed 12-byte ext4 leaf extent (`ext4_extent`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext4ExtentLeaf {
    pub logical_block: u64,
    pub block_count: u64,
    pub phys_block: u64,
    pub unwritten: bool,
}

/// Parsed 12-byte ext4 internal extent index (`ext4_extent_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext4ExtentIdx {
    pub logical_block: u64,
    pub child_block: u64,
}

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Validates and parses an ext4 extent header fail-closed.
#[inline]
pub fn parse_ext4_extent_header(node: &[u8]) -> Result<Ext4ExtentHeader, &'static str> {
    if node.len() < 12 || le16(node, 0) != EXT4_EXT_MAGIC {
        return Err("bad ext4 extent header");
    }
    let entries = le16(node, 2) as usize;
    if entries > (node.len() - 12) / 12 {
        return Err("truncated ext4 extent node");
    }
    let depth = le16(node, 6);
    Ok(Ext4ExtentHeader { entries, depth })
}

/// Parses the `index`-th leaf extent from a validated ext4 extent node.
#[inline]
pub fn parse_ext4_extent_leaf(node: &[u8], index: usize) -> Option<Ext4ExtentLeaf> {
    let off = 12usize.checked_add(index.checked_mul(12)?)?;
    if off.checked_add(12)? > node.len() {
        return None;
    }
    let logical_block = u64::from(le32(node, off));
    let raw_len = le16(node, off + 4);
    let unwritten = raw_len > 32768;
    let block_count = u64::from(if unwritten { raw_len - 32768 } else { raw_len });
    let start_hi = u64::from(le16(node, off + 6));
    let start_lo = u64::from(le32(node, off + 8));
    let phys_block = start_lo | (start_hi << 32);
    Some(Ext4ExtentLeaf {
        logical_block,
        block_count,
        phys_block,
        unwritten,
    })
}

/// Parses the `index`-th internal index entry from a validated ext4 extent node.
#[inline]
pub fn parse_ext4_extent_idx(node: &[u8], index: usize) -> Option<Ext4ExtentIdx> {
    let off = 12usize.checked_add(index.checked_mul(12)?)?;
    if off.checked_add(12)? > node.len() {
        return None;
    }
    let logical_block = u64::from(le32(node, off));
    let leaf_lo = u64::from(le32(node, off + 4));
    let leaf_hi = u64::from(le16(node, off + 8));
    let child_block = leaf_lo | (leaf_hi << 32);
    Some(Ext4ExtentIdx {
        logical_block,
        child_block,
    })
}

/// Binary searches `entries` sorted ext4 extent entries for the count of entries with
/// `ee_block / ei_block <= logical_block`.
#[inline]
pub fn ext4_upper_bound(node: &[u8], entries: usize, logical_block: u64) -> usize {
    let max_entries = node.len().saturating_sub(12) / 12;
    let mut lo = 0usize;
    let mut hi = entries.min(max_entries);
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let mb = u64::from(le32(node, 12 + mid * 12));
        if mb <= logical_block {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Returns the first leaf or index slot in a sorted ext4 extent node that can overlap `start_block`.
#[inline]
pub fn ext4_range_start_index(node: &[u8], entries: usize, start_block: u64) -> usize {
    ext4_upper_bound(node, entries, start_block).saturating_sub(1)
}

/// Appends `next` to `out`, coalescing into the previous [`DiskExtent`] when logically and
/// physically contiguous (or both unwritten/zero) without overflow.
#[inline]
pub fn push_coalesced_disk_extent(out: &mut Vec<DiskExtent>, next: DiskExtent) {
    if next.len == 0 {
        return;
    }
    if let Some(prev) = out.last_mut()
        && prev.zero == next.zero
        && prev.file_off.checked_add(prev.len) == Some(next.file_off)
        && (prev.zero || prev.disk_off.checked_add(prev.len) == Some(next.disk_off))
        && let Some(merged_len) = prev.len.checked_add(next.len)
    {
        prev.len = merged_len;
        return;
    }
    out.push(next);
}

/// Scans a single ext4 directory block for exact byte match `target`, returning its inode number.
#[inline]
pub fn find_ext4_dir_entry_in_block(block: &[u8], target: &[u8]) -> Option<u32> {
    let mut pos = 0usize;
    while pos + 8 <= block.len() {
        let entry_ino = le32(block, pos);
        let rec_len = le16(block, pos + 4) as usize;
        let name_len = block[pos + 6] as usize;
        if rec_len < 8 || pos + rec_len > block.len() {
            break;
        }
        if entry_ino != 0
            && name_len == target.len()
            && pos + 8 + name_len <= pos + rec_len
            && &block[pos + 8..pos + 8 + name_len] == target
        {
            return Some(entry_ino);
        }
        pos += rec_len;
    }
    None
}

/// Decoded NTFS cluster run (`lcn = None` denotes a sparse zero run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsDataRun {
    pub lcn: Option<u64>,
    pub clusters: u64,
}

/// Zero-allocation streaming decoder for NTFS non-resident data-run lists.
#[derive(Clone, Debug)]
pub struct NtfsDataRunIter<'a> {
    raw: &'a [u8],
    pos: usize,
    cur_lcn: i64,
}

impl<'a> NtfsDataRunIter<'a> {
    /// Creates a streaming decoder positioned at the start of `raw`.
    #[inline]
    pub const fn new(raw: &'a [u8]) -> Self {
        Self {
            raw,
            pos: 0,
            cur_lcn: 0,
        }
    }
}

impl Iterator for NtfsDataRunIter<'_> {
    type Item = NtfsDataRun;

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos < self.raw.len() {
            let hdr = self.raw[self.pos];
            self.pos += 1;
            if hdr == 0 {
                self.pos = self.raw.len();
                return None;
            }
            let len_sz = (hdr & 0x0F) as usize;
            let off_sz = ((hdr >> 4) & 0x0F) as usize;
            if len_sz == 0
                || len_sz > 8
                || off_sz > 8
                || self.pos.saturating_add(len_sz + off_sz) > self.raw.len()
            {
                self.pos = self.raw.len();
                return None;
            }
            let mut clusters = 0u64;
            for i in 0..len_sz {
                clusters |= u64::from(self.raw[self.pos + i]) << (i * 8);
            }
            self.pos += len_sz;
            let lcn = if off_sz == 0 {
                None
            } else {
                let mut delta = 0i64;
                for i in 0..off_sz {
                    delta |= i64::from(self.raw[self.pos + i]) << (i * 8);
                }
                let sign_bit = 1i64 << (off_sz * 8 - 1);
                if off_sz < 8 && (delta & sign_bit) != 0 {
                    delta |= !((1i64 << (off_sz * 8)) - 1);
                }
                self.pos += off_sz;
                self.cur_lcn = self.cur_lcn.wrapping_add(delta);
                if self.cur_lcn >= 0 {
                    Some(self.cur_lcn as u64)
                } else {
                    None
                }
            };
            if clusters > 0 {
                return Some(NtfsDataRun { lcn, clusters });
            }
        }
        None
    }
}

/// Appends decoded NTFS data runs directly into `out` without an intermediate `Vec`.
pub fn decode_ntfs_data_runs_into(raw: &[u8], out: &mut Vec<NtfsDataRun>) {
    out.extend(NtfsDataRunIter::new(raw));
}

/// Zero-allocation header view of one NTFS MFT record attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsAttrHeader<'a> {
    pub attr_type: u32,
    pub non_resident: bool,
    pub name_utf16le: &'a [u8],
    pub raw: &'a [u8],
}

/// Zero-allocation iterator over attributes inside a fixed-up NTFS MFT record.
#[derive(Clone, Debug)]
pub struct NtfsAttrIter<'a> {
    rec: &'a [u8],
    off: usize,
}

impl<'a> NtfsAttrIter<'a> {
    /// Creates an attribute iterator over `rec` starting at the record's first-attribute offset.
    #[inline]
    pub fn new(rec: &'a [u8]) -> Self {
        let off = if rec.len() >= 48 {
            le16(rec, 20) as usize
        } else {
            rec.len()
        };
        Self { rec, off }
    }
}

impl<'a> Iterator for NtfsAttrIter<'a> {
    type Item = NtfsAttrHeader<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.off + 16 > self.rec.len() {
            return None;
        }
        let ty = le32(self.rec, self.off);
        if ty == 0xFFFF_FFFF || ty == 0 {
            self.off = self.rec.len();
            return None;
        }
        let len = le32(self.rec, self.off + 4) as usize;
        if len < 16 || self.off + len > self.rec.len() {
            self.off = self.rec.len();
            return None;
        }
        let raw = &self.rec[self.off..self.off + len];
        self.off += len;
        let non_resident = raw[8] != 0;
        let name_len = raw[9] as usize;
        let name_off = le16(raw, 10) as usize;
        let name_utf16le = if name_len > 0 && name_off + name_len * 2 <= raw.len() {
            &raw[name_off..name_off + name_len * 2]
        } else {
            &[]
        };
        Some(NtfsAttrHeader {
            attr_type: ty,
            non_resident,
            name_utf16le,
            raw,
        })
    }
}

/// Returns the resident payload slice of an NTFS attribute, if resident and in bounds.
#[inline]
pub fn ntfs_resident_payload<'a>(attr: &NtfsAttrHeader<'a>) -> Option<&'a [u8]> {
    if attr.non_resident || attr.raw.len() < 24 {
        return None;
    }
    let val_len = le32(attr.raw, 16) as usize;
    let val_off = le16(attr.raw, 20) as usize;
    val_off
        .checked_add(val_len)
        .filter(|&end| end <= attr.raw.len())
        .map(|end| &attr.raw[val_off..end])
}

/// Returns `(run_bytes, real_size)` for a non-resident NTFS attribute with zero allocations.
#[inline]
pub fn ntfs_non_resident_run_slice<'a>(attr: &NtfsAttrHeader<'a>) -> Option<(&'a [u8], u64)> {
    if !attr.non_resident || attr.raw.len() < 64 {
        return None;
    }
    let run_off = le16(attr.raw, 32) as usize;
    let real_size = le64(attr.raw, 48);
    if run_off >= attr.raw.len() {
        return None;
    }
    Some((&attr.raw[run_off..], real_size))
}

/// Applies and validates an NTFS Update Sequence Array (`USA`) multi-sector fixup fail-closed.
pub fn apply_ntfs_usa_fixup(rec: &mut [u8], expected_magic: &[u8; 4]) -> Result<(), &'static str> {
    if rec.len() < 48 || &rec[0..4] != expected_magic {
        return Err("invalid NTFS record magic");
    }
    let usa_off = le16(rec, 4) as usize;
    let usa_cnt = le16(rec, 6) as usize;
    if usa_cnt < 2 || usa_off + usa_cnt * 2 > rec.len() {
        return Err("invalid NTFS USA header");
    }
    let usn = le16(rec, usa_off);
    for s in 1..usa_cnt {
        let sec_end = s * 512 - 2;
        if sec_end + 2 > rec.len() {
            break;
        }
        if le16(rec, sec_end) != usn {
            return Err("NTFS USA multi-sector fixup mismatch");
        }
        rec[sec_end] = rec[usa_off + s * 2];
        rec[sec_end + 1] = rec[usa_off + s * 2 + 1];
    }
    Ok(())
}

/// Returns `true` when `raw_utf16le` decodes exactly to the ASCII string `ascii` (zero allocs).
#[inline]
pub fn utf16le_eq_ascii(raw_utf16le: &[u8], ascii: &str) -> bool {
    let (units, _) = raw_utf16le.as_chunks::<2>();
    if units.len() != ascii.len() {
        return false;
    }
    units
        .iter()
        .zip(ascii.as_bytes())
        .all(|(&[lo, hi], &b)| hi == 0 && lo == b)
}

/// Zero-allocation equivalence check matching `decode_utf16le(raw_utf16le).eq_ignore_ascii_case(target)`.
pub fn utf16le_eq_ignore_ascii_case(raw_utf16le: &[u8], target: &str) -> bool {
    let (units, _) = raw_utf16le.as_chunks::<2>();
    if target.is_ascii() {
        if units.len() != target.len() {
            return false;
        }
        return units
            .iter()
            .zip(target.as_bytes())
            .all(|(&[lo, hi], &b)| hi == 0 && lo.eq_ignore_ascii_case(&b));
    }
    let mut decoded = core::char::decode_utf16(units.iter().map(|&u| u16::from_le_bytes(u)));
    let mut target_chars = target.chars();
    loop {
        match (decoded.next(), target_chars.next()) {
            (None, None) => return true,
            (Some(res), Some(tc)) => {
                let dc = res.unwrap_or(char::REPLACEMENT_CHARACTER);
                let matched = if dc.is_ascii() && tc.is_ascii() {
                    (dc as u8).eq_ignore_ascii_case(&(tc as u8))
                } else {
                    dc == tc
                };
                if !matched {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Decodes little-endian UTF-16 bytes into `out` without allocating an intermediate `Vec<u16>`,
/// matching `String::from_utf16_lossy` bit-for-bit (including lone surrogates -> `U+FFFD`).
pub fn decode_utf16le_into(bytes: &[u8], out: &mut String) {
    out.clear();
    let (units, _) = bytes.as_chunks::<2>();
    out.reserve(units.len());
    // Fast path: pure ASCII UTF-16LE filenames (99%+ of Windows/NTFS paths).
    let mut idx = 0usize;
    while idx < units.len() {
        let [lo, hi] = units[idx];
        if hi != 0 || lo >= 0x80 {
            break;
        }
        out.push(lo as char);
        idx += 1;
    }
    if idx < units.len() {
        for r in core::char::decode_utf16(units[idx..].iter().map(|&u| u16::from_le_bytes(u))) {
            out.push(r.unwrap_or(char::REPLACEMENT_CHARACTER));
        }
    }
}

/// Decodes little-endian UTF-16 bytes into a fresh `String` without an intermediate `Vec<u16>`.
pub fn decode_utf16le_fast(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() / 2);
    decode_utf16le_into(bytes, &mut out);
    out
}

/// Searches one NTFS `$INDEX_ROOT` or `INDX` node for `target` (ASCII case-insensitive) with
/// zero heap allocations, returning `(mft_ref, is_dir)` on the first matching entry.
pub fn ntfs_index_find_child(node: &[u8], target: &str, hide_meta: bool) -> Option<(u64, bool)> {
    if node.len() < 16 || target.is_empty() || target == "." {
        return None;
    }
    let entries_off = le32(node, 0) as usize;
    let total_sz = (le32(node, 4) as usize).min(node.len());
    let mut pos = entries_off;
    while pos + 16 <= total_sz {
        let e = &node[pos..total_sz];
        let mft_ref = le64(e, 0) & 0x0000_FFFF_FFFF_FFFF;
        let entry_len = le16(e, 8) as usize;
        let key_len = le16(e, 10) as usize;
        let flags = le32(e, 12);
        if entry_len < 16 || pos + entry_len > total_sz {
            break;
        }
        if (flags & 0x02) != 0 {
            break;
        }
        if key_len >= 66 && 16 + key_len <= entry_len {
            let k = &e[16..16 + key_len];
            let file_flags = le32(k, 56);
            let fn_len = k[64] as usize;
            if fn_len > 0 && 66 + fn_len * 2 <= k.len() {
                let raw_name = &k[66..66 + fn_len * 2];
                let starts_dollar = raw_name[0] == b'$' && raw_name[1] == 0;
                let skip_meta = hide_meta && (mft_ref < 16 || starts_dollar);
                if !skip_meta && utf16le_eq_ignore_ascii_case(raw_name, target) {
                    let is_dir = (file_flags & 0x1000_0000) != 0;
                    return Some((mft_ref, is_dir));
                }
            }
        }
        pos += entry_len;
    }
    None
}

// ---------------------------------------------------------------------------
// FAT32 zero-allocation LFN/8.3 directory search & contiguous cluster runs
// ---------------------------------------------------------------------------

const FAT32_DELETED: u8 = 0xE5;
const FAT32_LONG_NAME: u8 = 0x0F;
const FAT32_LFN_OFFS: [usize; 13] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];

/// Stack-allocated VFAT Long File Name accumulator holding up to 20 chunks (260 UTF-16 units)
/// with zero heap allocations and no post-hoc sorting.
#[derive(Clone, Debug)]
pub struct Fat32LfnAccum {
    units: [u16; 260],
    lens: [u8; 20],
    present_mask: u32,
    total_units: u16,
}

impl Default for Fat32LfnAccum {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Fat32LfnAccum {
    /// Creates an empty VFAT LFN accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            units: [0; 260],
            lens: [0; 20],
            present_mask: 0,
            total_units: 0,
        }
    }

    /// Clears any accumulated LFN fragments.
    #[inline]
    pub fn clear(&mut self) {
        self.present_mask = 0;
        self.total_units = 0;
    }

    /// Returns `true` when no LFN fragments are pending for the next short directory entry.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.present_mask == 0
    }

    /// Ingests one 32-byte raw VFAT LFN directory entry (`attr == 0x0F`).
    ///
    /// Entries with bit `0x40` reset prior fragments so power-loss orphans are discarded.
    /// Out-of-range sequence numbers (`0` or `> 20`) are ignored fail-closed.
    #[inline]
    pub fn push_entry(&mut self, entry: &[u8]) {
        if entry.len() < 32 {
            return;
        }
        if (entry[0] & 0x40) != 0 {
            self.clear();
        }
        let seq = entry[0] & 0x3F;
        if seq == 0 || seq > 20 {
            return;
        }
        let idx = (seq - 1) as usize;
        let bit = 1u32 << idx;
        let prev_len = if (self.present_mask & bit) != 0 {
            usize::from(self.lens[idx])
        } else {
            0
        };
        let dst = &mut self.units[idx * 13..(idx + 1) * 13];
        let mut len = 0usize;
        for &o in &FAT32_LFN_OFFS {
            let ch = le16(entry, o);
            if ch == 0x0000 || ch == 0xFFFF {
                break;
            }
            dst[len] = ch;
            len += 1;
        }
        self.lens[idx] = len as u8;
        self.present_mask |= bit;
        self.total_units = (usize::from(self.total_units) - prev_len + len) as u16;
    }

    #[inline]
    fn contiguous_slice(&self) -> Option<&[u16]> {
        let count = self.present_mask.count_ones() as usize;
        if count == 0 || self.present_mask != ((1u32 << count) - 1) {
            return None;
        }
        let expected = (count - 1) * 13 + usize::from(self.lens[count - 1]);
        if usize::from(self.total_units) == expected {
            Some(&self.units[..expected])
        } else {
            None
        }
    }

    /// Returns `true` when the accumulated LFN matches `target` ASCII case-insensitively with
    /// zero heap allocations.
    pub fn eq_ignore_ascii_case(&self, target: &str) -> bool {
        if let Some(slice) = self.contiguous_slice() {
            if target.is_ascii() {
                if slice.len() != target.len() {
                    return false;
                }
                return slice
                    .iter()
                    .zip(target.as_bytes())
                    .all(|(&u, &b)| u <= 0x7F && (u as u8).eq_ignore_ascii_case(&b));
            }
            return utf16_slice_eq_ignore_ascii_case(slice, target);
        }

        // General path for sparse/truncated out-of-spec LFN chunk sequences.
        let mut mask = self.present_mask;
        if target.is_ascii() {
            if usize::from(self.total_units) != target.len() {
                return false;
            }
            let tb = target.as_bytes();
            let mut pos = 0usize;
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let chunk = &self.units[idx * 13..idx * 13 + usize::from(self.lens[idx])];
                for &u in chunk {
                    if u > 0x7F || !(u as u8).eq_ignore_ascii_case(&tb[pos]) {
                        return false;
                    }
                    pos += 1;
                }
            }
            return pos == tb.len();
        }

        let mut compact = [0u16; 260];
        let mut n = 0usize;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let len = usize::from(self.lens[idx]);
            compact[n..n + len].copy_from_slice(&self.units[idx * 13..idx * 13 + len]);
            n += len;
        }
        utf16_slice_eq_ignore_ascii_case(&compact[..n], target)
    }

    /// Returns `true` when the accumulated LFN is exactly `"."` or `".."`.
    #[inline]
    pub fn is_dot_entry(&self) -> bool {
        self.eq_ignore_ascii_case(".") || self.eq_ignore_ascii_case("..")
    }

    /// Decodes the accumulated LFN directly into `out`, clearing prior contents and reusing
    /// its capacity.
    pub fn decode_into(&self, out: &mut String) {
        out.clear();
        if let Some(slice) = self.contiguous_slice() {
            decode_utf16_units_into(slice, out);
            return;
        }
        let mut compact = [0u16; 260];
        let mut n = 0usize;
        let mut mask = self.present_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let len = usize::from(self.lens[idx]);
            compact[n..n + len].copy_from_slice(&self.units[idx * 13..idx * 13 + len]);
            n += len;
        }
        decode_utf16_units_into(&compact[..n], out);
    }

    /// Decodes the accumulated LFN into a single pre-sized `String`.
    pub fn decode_string(&self) -> String {
        let mut out = String::with_capacity(usize::from(self.total_units));
        self.decode_into(&mut out);
        out
    }
}

fn utf16_slice_eq_ignore_ascii_case(units: &[u16], target: &str) -> bool {
    let mut decoded = core::char::decode_utf16(units.iter().copied());
    let mut target_chars = target.chars();
    loop {
        match (decoded.next(), target_chars.next()) {
            (None, None) => return true,
            (Some(res), Some(tc)) => {
                let dc = res.unwrap_or(char::REPLACEMENT_CHARACTER);
                let matched = if dc.is_ascii() && tc.is_ascii() {
                    (dc as u8).eq_ignore_ascii_case(&(tc as u8))
                } else {
                    dc == tc
                };
                if !matched {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn decode_utf16_units_into(units: &[u16], out: &mut String) {
    out.reserve(units.len());
    let mut idx = 0usize;
    while idx < units.len() {
        let u = units[idx];
        if u >= 0x80 {
            break;
        }
        out.push(u as u8 as char);
        idx += 1;
    }
    if idx < units.len() {
        for r in core::char::decode_utf16(units[idx..].iter().copied()) {
            out.push(r.unwrap_or(char::REPLACEMENT_CHARACTER));
        }
    }
}

/// Formats an 11-byte FAT32 8.3 short directory entry name (`BASE[.EXT]`).
pub fn fat32_format_short_name(raw: &[u8]) -> String {
    if raw.len() < 11 {
        return String::new();
    }
    let base = core::str::from_utf8(&raw[0..8]).unwrap_or("").trim_end();
    let ext = core::str::from_utf8(&raw[8..11]).unwrap_or("").trim_end();
    let mut out = String::with_capacity(base.len() + usize::from(!ext.is_empty()) + ext.len());
    out.push_str(base);
    if !ext.is_empty() {
        out.push('.');
        out.push_str(ext);
    }
    out
}

/// Zero-allocation equivalence check matching `fat32_format_short_name(raw).eq_ignore_ascii_case(target)`.
#[inline]
pub fn fat32_short_name_eq_ignore_ascii_case(raw: &[u8], target: &str) -> bool {
    if raw.len() < 11 {
        return target.is_empty();
    }
    let base = core::str::from_utf8(&raw[0..8]).unwrap_or("").trim_end();
    let ext = core::str::from_utf8(&raw[8..11]).unwrap_or("").trim_end();
    if ext.is_empty() {
        return base.eq_ignore_ascii_case(target);
    }
    let need_len = base.len() + 1 + ext.len();
    if target.len() != need_len || target.as_bytes()[base.len()] != b'.' {
        return false;
    }
    base.eq_ignore_ascii_case(&target[..base.len()])
        && ext.eq_ignore_ascii_case(&target[base.len() + 1..])
}

/// Compact metadata for one matched FAT32 directory entry (zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fat32RawEntry {
    pub is_dir: bool,
    pub first_cluster: u32,
    pub size: u32,
    pub entry_disk_byte: u64,
}

/// Outcome of scanning one FAT32 directory cluster for a target entry name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fat32DirSearch {
    Found(Fat32RawEntry),
    EndOfDir,
    Continue,
}

/// Scans one FAT32 directory cluster buffer for `target` (ASCII case-insensitive) with zero
/// heap allocations, updating `lfn` across cluster boundaries and skipping `"."` / `".."`.
pub fn fat32_find_entry_in_cluster(
    base_disk_byte: u64,
    cbuf: &[u8],
    lfn: &mut Fat32LfnAccum,
    target: &str,
) -> Fat32DirSearch {
    let target_is_dot = target == "." || target == "..";
    let (slots, _) = cbuf.as_chunks::<32>();
    for (idx, d) in slots.iter().enumerate() {
        if d[0] == 0x00 {
            return Fat32DirSearch::EndOfDir;
        }
        if d[0] == FAT32_DELETED {
            lfn.clear();
            continue;
        }
        let attr = d[11];
        if attr == FAT32_LONG_NAME {
            lfn.push_entry(d);
            continue;
        }
        if (attr & 0x08) != 0 {
            lfn.clear();
            continue;
        }
        let matched = if !lfn.is_empty() {
            let hit = !target_is_dot && !lfn.is_dot_entry() && lfn.eq_ignore_ascii_case(target);
            lfn.clear();
            hit
        } else {
            !target_is_dot
                && !fat32_short_name_eq_ignore_ascii_case(&d[0..11], ".")
                && !fat32_short_name_eq_ignore_ascii_case(&d[0..11], "..")
                && fat32_short_name_eq_ignore_ascii_case(&d[0..11], target)
        };
        if matched {
            let hi = u32::from(le16(d, 20));
            let lo = u32::from(le16(d, 26));
            return Fat32DirSearch::Found(Fat32RawEntry {
                is_dir: (attr & 0x10) != 0,
                first_cluster: (hi << 16) | lo,
                size: le32(d, 28),
                entry_disk_byte: base_disk_byte.saturating_add((idx * 32) as u64),
            });
        }
    }
    Fat32DirSearch::Continue
}

/// One maximal contiguous run of FAT32 clusters (`start_cluster..start_cluster + count`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fat32ClusterRun {
    pub start_cluster: u32,
    pub count: usize,
}

/// Zero-allocation iterator coalescing adjacent FAT32 clusters into contiguous runs,
/// optionally split at `max_run_clusters` per I/O transfer.
#[derive(Clone, Debug)]
pub struct Fat32ClusterRunIter<'a> {
    chain: &'a [u32],
    pos: usize,
    max_run_clusters: usize,
}

impl<'a> Fat32ClusterRunIter<'a> {
    /// Creates an iterator coalescing arbitrarily long contiguous cluster runs.
    #[inline]
    pub const fn new(chain: &'a [u32]) -> Self {
        Self {
            chain,
            pos: 0,
            max_run_clusters: usize::MAX,
        }
    }

    /// Creates an iterator coalescing contiguous cluster runs up to `max_run_clusters` each
    /// (clamped to at least 1).
    #[inline]
    pub fn with_max_run(chain: &'a [u32], max_run_clusters: usize) -> Self {
        Self {
            chain,
            pos: 0,
            max_run_clusters: max_run_clusters.max(1),
        }
    }
}

impl Iterator for Fat32ClusterRunIter<'_> {
    type Item = Fat32ClusterRun;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.chain.len() {
            return None;
        }
        let start_cluster = self.chain[self.pos];
        let mut count = 1usize;
        let mut prev = start_cluster;
        while count < self.max_run_clusters && self.pos + count < self.chain.len() {
            let next = self.chain[self.pos + count];
            if prev.checked_add(1) != Some(next) {
                break;
            }
            prev = next;
            count += 1;
        }
        self.pos += count;
        Some(Fat32ClusterRun {
            start_cluster,
            count,
        })
    }
}

// ---------------------------------------------------------------------------
// GPT header & partition entry parsing (zero allocations)
// ---------------------------------------------------------------------------

/// CranOS looks at this many partitions of a disk.
pub const MOST_GPT_PARTITIONS: usize = 32;

/// Parsed GPT header metadata bounded fail-closed for bare-metal partition scanning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptHeader {
    pub part_lba: u64,
    pub num_parts: usize,
    pub entry_size: usize,
}

/// Parsed single GPT partition entry view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptEntryView {
    pub guid: [u8; 16],
    pub kind: &'static str,
    pub start_lba: u64,
    pub end_lba: u64,
}

/// Validates and parses an LBA-1 GPT header sector fail-closed.
#[inline]
pub fn parse_gpt_header(sector: &[u8]) -> Option<GptHeader> {
    if sector.len() < 92 || &sector[0..8] != b"EFI PART" {
        return None;
    }
    let part_lba = le64(sector, 72);
    let num_parts = le32(sector, 80).min(MOST_GPT_PARTITIONS as u32) as usize;
    let entry_size = le32(sector, 84).clamp(128, 512) as usize;
    Some(GptHeader {
        part_lba,
        num_parts,
        entry_size,
    })
}

/// Maps a 16-byte mixed-endian GPT partition type GUID to its CranOS label.
pub fn decode_gpt_type_guid(g: &[u8]) -> &'static str {
    if g.len() < 16 {
        return "Unknown";
    }
    const EFI_SYS: [u8; 16] = [
        0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9,
        0x3B,
    ];
    const LINUX_FS: [u8; 16] = [
        0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D,
        0xE4,
    ];
    const LINUX_SWAP: [u8; 16] = [
        0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F,
        0x4F,
    ];
    const MS_BASIC: [u8; 16] = [
        0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99,
        0xC7,
    ];
    const MS_RES: [u8; 16] = [
        0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02, 0x15,
        0xAE,
    ];
    const MS_RECOV: [u8; 16] = [
        0xA4, 0xBB, 0x94, 0xDE, 0xD1, 0x06, 0x40, 0x4D, 0xA1, 0x6A, 0xBF, 0xD5, 0x01, 0x79, 0xD6,
        0xAC,
    ];
    let g16 = &g[0..16];
    if g16 == EFI_SYS {
        "EFI System"
    } else if g16 == LINUX_FS {
        "Linux Data"
    } else if g16 == LINUX_SWAP {
        "Linux Swap"
    } else if g16 == MS_BASIC {
        "Windows/NTFS"
    } else if g16 == MS_RES {
        "MS Reserved"
    } else if g16 == MS_RECOV {
        "Win Recovery"
    } else {
        "GPT Part"
    }
}

/// Parses one raw GPT partition entry slice (`>= 128` bytes), returning `None` for unused entries.
#[inline]
pub fn parse_gpt_entry(entry: &[u8]) -> Option<GptEntryView> {
    if entry.len() < 128 || entry[0..16].iter().all(|&x| x == 0) {
        return None;
    }
    let mut guid = [0u8; 16];
    guid.copy_from_slice(&entry[16..32]);
    Some(GptEntryView {
        guid,
        kind: decode_gpt_type_guid(&entry[0..16]),
        start_lba: le64(entry, 32),
        end_lba: le64(entry, 40),
    })
}

/// Appends the printable ASCII characters of a GPT partition entry's UTF-16LE name directly into
/// `out` without allocating an intermediate `String`.
pub fn gpt_entry_name_ascii_push(entry: &[u8], out: &mut String) {
    for ch_i in 0..36 {
        let off = 56 + ch_i * 2;
        if off + 1 >= entry.len() {
            break;
        }
        let code = le16(entry, off);
        if code == 0 {
            break;
        }
        if (0x20..=0x7E).contains(&code) {
            out.push(code as u8 as char);
        }
    }
}

// ---------------------------------------------------------------------------
// Aligned-interior DMA transfer splitting (AHCI / block drivers)
// ---------------------------------------------------------------------------

/// Partition of a byte-granular block transfer `[byte_off .. byte_off + len)` into an optional
/// bounce head, a direct-DMA sector-aligned interior, and an optional bounce tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectorTransferPlan {
    pub head_bytes: usize,
    pub aligned_lba: u64,
    pub aligned_sectors: usize,
    pub aligned_dst_off: usize,
    pub tail_bytes: usize,
}

/// Plans a byte-granular DMA transfer so only unaligned edge sectors bounce while any
/// sector-aligned interior whose physical destination is 4-byte aligned DMAs directly.
///
/// Guarantees `head_bytes + aligned_sectors * sector_size + tail_bytes == len` for all inputs.
#[inline]
pub fn plan_sector_dma_transfer(
    byte_off: u64,
    len: usize,
    sector_size: usize,
    dst_phys: u64,
    dma_reachable: bool,
) -> SectorTransferPlan {
    let bounce_all = SectorTransferPlan {
        head_bytes: len,
        aligned_lba: 0,
        aligned_sectors: 0,
        aligned_dst_off: 0,
        tail_bytes: 0,
    };
    if len == 0 || sector_size == 0 || !dma_reachable {
        return bounce_all;
    }
    let ss = sector_size as u64;
    let lead = (byte_off % ss) as usize;
    let head_bytes = if lead == 0 {
        0
    } else {
        (sector_size - lead).min(len)
    };
    let rem = len - head_bytes;
    let aligned_sectors = rem / sector_size;
    if aligned_sectors == 0 {
        return bounce_all;
    }
    let Some(interior_off) = byte_off.checked_add(head_bytes as u64) else {
        return bounce_all;
    };
    let Some(interior_dst_phys) = dst_phys.checked_add(head_bytes as u64) else {
        return bounce_all;
    };
    if (interior_dst_phys & 3) != 0 {
        return bounce_all;
    }
    let tail_bytes = rem - aligned_sectors * sector_size;
    SectorTransferPlan {
        head_bytes,
        aligned_lba: interior_off / ss,
        aligned_sectors,
        aligned_dst_off: head_bytes,
        tail_bytes,
    }
}

// ---------------------------------------------------------------------------
// exFAT zero-allocation directory scanner & UTF-16LE helpers
// ---------------------------------------------------------------------------

/// Compact metadata for one matched exFAT directory entry (zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExfatRawEntry {
    pub is_dir: bool,
    pub size: u64,
    pub valid_size: u64,
    pub first_cluster: u32,
    pub no_fat_chain: bool,
}

/// Outcome of scanning one exFAT directory cluster buffer for a target name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExfatDirSearch {
    Found(ExfatRawEntry),
    EndOfDir,
    Continue,
}

/// Decodes a slice of native `u16` UTF-16 code units into a single pre-sized `String` with
/// an ASCII fast path (matching `String::from_utf16_lossy` bit-for-bit).
pub fn decode_utf16_units_fast(units: &[u16]) -> String {
    let mut out = String::with_capacity(units.len());
    decode_utf16_units_into(units, &mut out);
    out
}

/// Zero-allocation equivalence check comparing native UTF-16 code units against `target`
/// ASCII case-insensitively (matching `String::from_utf16_lossy(units).eq_ignore_ascii_case(target)`).
#[inline]
pub fn utf16_units_eq_ignore_ascii_case(units: &[u16], target: &str) -> bool {
    if target.is_ascii() {
        if units.len() != target.len() {
            return false;
        }
        return units
            .iter()
            .zip(target.as_bytes())
            .all(|(&u, &b)| u <= 0x7F && (u as u8).eq_ignore_ascii_case(&b));
    }
    utf16_slice_eq_ignore_ascii_case(units, target)
}

/// Scans an exFAT directory buffer for a Volume Label (`0x83`) entry and decodes its label.
pub fn exfat_find_volume_label(cbuf: &[u8]) -> Option<String> {
    let (slots, _) = cbuf.as_chunks::<32>();
    for e in slots {
        if e[0] == 0x00 {
            break;
        }
        if e[0] == 0x83 {
            let n = usize::from(e[1]).min(11);
            let mut units = [0u16; 11];
            for (k, u) in units.iter_mut().take(n).enumerate() {
                *u = le16(e, 2 + k * 2);
            }
            return Some(decode_utf16_units_fast(&units[..n]));
        }
    }
    None
}

/// Cross-cluster streaming exFAT directory scanner matching `0x85 -> 0xC0 -> 0xC1*` entry sets
/// against a target filename with zero heap allocations.
#[derive(Clone, Debug)]
pub struct ExfatDirScanner {
    pending_sec_total: u8,
    pending_sec_seen: u8,
    pending_is_dir: bool,
    pending_c0_valid: bool,
    pending_c1_stopped: bool,
    pending_no_fat_chain: bool,
    pending_name_expected: u8,
    pending_name_len: u8,
    pending_size: u64,
    pending_valid_size: u64,
    pending_first_cluster: u32,
    name_units: [u16; 255],
}

impl Default for ExfatDirScanner {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExfatDirScanner {
    /// Creates a fresh exFAT directory entry-set scanner.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pending_sec_total: 0,
            pending_sec_seen: 0,
            pending_is_dir: false,
            pending_c0_valid: false,
            pending_c1_stopped: false,
            pending_no_fat_chain: false,
            pending_name_expected: 0,
            pending_name_len: 0,
            pending_size: 0,
            pending_valid_size: 0,
            pending_first_cluster: 0,
            name_units: [0; 255],
        }
    }

    #[inline]
    fn reset_pending(&mut self) {
        self.pending_sec_total = 0;
        self.pending_sec_seen = 0;
        self.pending_c0_valid = false;
        self.pending_c1_stopped = false;
        self.pending_name_len = 0;
    }

    /// Scans one exFAT directory cluster buffer for `target` (ASCII case-insensitive),
    /// returning immediately on match or `0x00` end-of-directory marker.
    pub fn scan_cluster(&mut self, cbuf: &[u8], target: &str) -> ExfatDirSearch {
        let (slots, _) = cbuf.as_chunks::<32>();
        for e in slots {
            if self.pending_sec_total > 0 {
                self.pending_sec_seen += 1;
                if self.pending_sec_seen == 1 {
                    if e[0] == 0xC0 {
                        self.pending_c0_valid = true;
                        self.pending_no_fat_chain = (e[1] & 0x02) != 0;
                        self.pending_name_expected = e[3];
                        let valid_size = le64(e, 8);
                        self.pending_first_cluster = le32(e, 20);
                        let size = le64(e, 24);
                        self.pending_size = size;
                        self.pending_valid_size = valid_size.min(size);
                    }
                } else if self.pending_c0_valid && !self.pending_c1_stopped {
                    if e[0] == 0xC1 {
                        let expected = usize::from(self.pending_name_expected).min(255);
                        let mut cur = usize::from(self.pending_name_len);
                        for k in 0..15 {
                            if cur >= expected {
                                break;
                            }
                            self.name_units[cur] = le16(e, 2 + k * 2);
                            cur += 1;
                        }
                        self.pending_name_len = cur as u8;
                    } else {
                        self.pending_c1_stopped = true;
                    }
                }
                if self.pending_sec_seen == self.pending_sec_total {
                    let matched = self.pending_c0_valid
                        && self.pending_name_len > 0
                        && utf16_units_eq_ignore_ascii_case(
                            &self.name_units[..usize::from(self.pending_name_len)],
                            target,
                        );
                    let entry = ExfatRawEntry {
                        is_dir: self.pending_is_dir,
                        size: self.pending_size,
                        valid_size: self.pending_valid_size,
                        first_cluster: self.pending_first_cluster,
                        no_fat_chain: self.pending_no_fat_chain,
                    };
                    self.reset_pending();
                    if matched {
                        return ExfatDirSearch::Found(entry);
                    }
                }
                continue;
            }

            let etype = e[0];
            if etype == 0x00 {
                return ExfatDirSearch::EndOfDir;
            }
            if etype == 0x85 && e[1] >= 2 {
                self.pending_sec_total = e[1];
                self.pending_sec_seen = 0;
                self.pending_is_dir = (le16(e, 4) & 0x10) != 0;
                self.pending_c0_valid = false;
                self.pending_c1_stopped = false;
                self.pending_name_expected = 0;
                self.pending_name_len = 0;
            }
        }
        ExfatDirSearch::Continue
    }
}

// ---------------------------------------------------------------------------
// ISO-9660 / Joliet UTF-16BE / Rock Ridge / Ventoy zero-allocation helpers
// ---------------------------------------------------------------------------

#[inline]
fn utf8_lossy_eq_ignore_ascii_case(raw: &[u8], target: &str) -> bool {
    if raw.is_ascii() {
        return raw.len() == target.len() && raw.eq_ignore_ascii_case(target.as_bytes());
    }
    let mut target_chars = target.chars();
    for chunk in raw.utf8_chunks() {
        for c in chunk.valid().chars() {
            let Some(tc) = target_chars.next() else {
                return false;
            };
            let matched = if c.is_ascii() && tc.is_ascii() {
                (c as u8).eq_ignore_ascii_case(&(tc as u8))
            } else {
                c == tc
            };
            if !matched {
                return false;
            }
        }
        if !chunk.invalid().is_empty() {
            let Some(tc) = target_chars.next() else {
                return false;
            };
            if tc != char::REPLACEMENT_CHARACTER {
                return false;
            }
        }
    }
    target_chars.next().is_none()
}

/// Zero-allocation equivalence check matching an ISO-9660 raw file identifier (stripping
/// `;version` suffix and trailing `.`) against `target` ASCII case-insensitively.
pub fn iso9660_ascii_name_eq_ignore_ascii_case(raw: &[u8], target: &str) -> bool {
    let semi = raw.iter().position(|&b| b == b';').unwrap_or(raw.len());
    let mut base = &raw[..semi];
    while base.last() == Some(&b'.') {
        base = &base[..base.len() - 1];
    }
    if base.is_empty() {
        return false;
    }
    utf8_lossy_eq_ignore_ascii_case(base, target)
}

/// Zero-allocation equivalence check matching a Rock Ridge `NM` byte slice against `target`
/// ASCII case-insensitively (identical to `String::from_utf8_lossy(nm).eq_ignore_ascii_case(target)`).
#[inline]
pub fn iso9660_rr_name_eq_ignore_ascii_case(nm_bytes: &[u8], target: &str) -> bool {
    !nm_bytes.is_empty() && utf8_lossy_eq_ignore_ascii_case(nm_bytes, target)
}

#[inline]
fn trim_joliet_utf16be_slice(raw_utf16be: &[u8]) -> &[[u8; 2]] {
    let (mut units, _) = raw_utf16be.as_chunks::<2>();
    if let Some(semi) = units.iter().position(|&u| u == [0x00, b';']) {
        units = &units[..semi];
    }
    while units.last() == Some(&[0x00, b'.']) {
        units = &units[..units.len() - 1];
    }
    units
}

/// Zero-allocation equivalence check matching a Joliet UTF-16BE file identifier (stripping
/// `;version` and trailing `.`) against `target` ASCII case-insensitively.
pub fn iso9660_joliet_name_eq_ignore_ascii_case(raw_utf16be: &[u8], target: &str) -> bool {
    let units = trim_joliet_utf16be_slice(raw_utf16be);
    if units.is_empty() {
        return false;
    }
    if target.is_ascii() {
        if units.len() != target.len() {
            return false;
        }
        return units
            .iter()
            .zip(target.as_bytes())
            .all(|(&[hi, lo], &b)| hi == 0 && lo.eq_ignore_ascii_case(&b));
    }
    let mut decoded = core::char::decode_utf16(units.iter().map(|&u| u16::from_be_bytes(u)));
    let mut target_chars = target.chars();
    loop {
        match (decoded.next(), target_chars.next()) {
            (None, None) => return true,
            (Some(res), Some(tc)) => {
                let dc = res.unwrap_or(char::REPLACEMENT_CHARACTER);
                let matched = if dc.is_ascii() && tc.is_ascii() {
                    (dc as u8).eq_ignore_ascii_case(&(tc as u8))
                } else {
                    dc == tc
                };
                if !matched {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Decodes a Joliet UTF-16BE identifier (stripping `;version` and trailing `.`) into a single
/// pre-sized `String` without an intermediate `Vec<u16>` allocation.
pub fn decode_iso9660_joliet_name(raw_utf16be: &[u8]) -> String {
    let units = trim_joliet_utf16be_slice(raw_utf16be);
    let mut out = String::with_capacity(units.len());
    let mut idx = 0usize;
    while idx < units.len() {
        let [hi, lo] = units[idx];
        if hi != 0 || lo >= 0x80 {
            break;
        }
        out.push(lo as char);
        idx += 1;
    }
    if idx < units.len() {
        for r in core::char::decode_utf16(units[idx..].iter().map(|&u| u16::from_be_bytes(u))) {
            out.push(r.unwrap_or(char::REPLACEMENT_CHARACTER));
        }
    }
    out
}

/// Parsed zero-copy view of one ISO-9660 directory record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoDirRecord<'a> {
    pub ext_off: u64,
    pub ext_len: u64,
    pub is_dir: bool,
    pub more_extents: bool,
    pub id: &'a [u8],
    pub system_use: &'a [u8],
}

/// Result of stepping one ISO-9660 directory record at byte offset `pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsoRecordStep<'a> {
    Record(IsoDirRecord<'a>, usize),
    Skip(usize),
    End,
}

/// Parses one ISO-9660 directory record at `pos` inside `buf`, skipping sector padding and
/// `.` / `..` root markers fail-closed with zero allocations.
pub fn parse_iso9660_dir_record(buf: &[u8], pos: usize, block_size: usize) -> IsoRecordStep<'_> {
    if pos >= buf.len() || block_size == 0 {
        return IsoRecordStep::End;
    }
    let rlen = usize::from(buf[pos]);
    if rlen == 0 {
        let next = ((pos / block_size) + 1).saturating_mul(block_size);
        return if next < buf.len() {
            IsoRecordStep::Skip(next)
        } else {
            IsoRecordStep::End
        };
    }
    if rlen < 34 || pos.saturating_add(rlen) > buf.len() {
        return IsoRecordStep::End;
    }
    let rec = &buf[pos..pos + rlen];
    let next_pos = pos + rlen;
    let id_len = usize::from(rec[32]);
    if 33 + id_len > rlen {
        return IsoRecordStep::Skip(next_pos);
    }
    let id = &rec[33..33 + id_len];
    if id_len == 1 && (id[0] == 0 || id[0] == 1) {
        return IsoRecordStep::Skip(next_pos);
    }
    let ext_off = u64::from(le32(rec, 2)).saturating_mul(block_size as u64);
    let ext_len = u64::from(le32(rec, 10));
    let flags = rec[25];
    let su_start = (33 + id_len + usize::from(id_len.is_multiple_of(2))).min(rlen);
    IsoRecordStep::Record(
        IsoDirRecord {
            ext_off,
            ext_len,
            is_dir: (flags & 0x02) != 0,
            more_extents: (flags & 0x80) != 0,
            id,
            system_use: &rec[su_start..rlen],
        },
        next_pos,
    )
}

/// Extracts Rock Ridge `NM` name bytes from one System Use / `CE` slice directly into the stack
/// buffer `name_buf[..*name_len]`, returning `Some((ce_byte_off, ce_len))` if a `CE` continuation
/// area follows.
pub fn iso9660_parse_rr_su_chunk(
    slice: &[u8],
    block_size: u64,
    name_buf: &mut [u8; 256],
    name_len: &mut usize,
) -> Option<(u64, usize)> {
    let mut pos = 0usize;
    let mut next_ce: Option<(u64, usize)> = None;
    while pos + 4 <= slice.len() {
        let sig = [slice[pos], slice[pos + 1]];
        let slen = usize::from(slice[pos + 2]);
        if slen < 4 || pos.saturating_add(slen) > slice.len() {
            break;
        }
        if &sig == b"NM" && slen >= 5 && (slice[pos + 4] & 0x06) == 0 {
            let frag = &slice[pos + 5..pos + slen];
            let room = name_buf.len().saturating_sub(*name_len);
            let take = frag.len().min(room);
            if take > 0 {
                name_buf[*name_len..*name_len + take].copy_from_slice(&frag[..take]);
                *name_len += take;
            }
        } else if &sig == b"CE" && slen >= 28 {
            let blk = u64::from(le32(slice, pos + 4));
            let off = u64::from(le32(slice, pos + 12));
            let clen = (le32(slice, pos + 20) as usize).min(4096);
            if let Some(byte_off) = blk.checked_mul(block_size).and_then(|b| b.checked_add(off)) {
                next_ce = Some((byte_off, clen));
            }
        } else if &sig == b"ST" {
            break;
        }
        pos += slen;
    }
    next_ce
}

/// Binary searches sorted Ventoy ISO disk regions `(img_start, disk_start, len)` for the region
/// containing `offset` in O(log N) time with zero allocations.
#[inline]
pub fn find_ventoy_region(regions: &[(u64, u64, u64)], offset: u64) -> Option<(u64, u64, u64)> {
    let idx = regions.partition_point(|&(s, _, _)| s <= offset);
    if idx == 0 {
        return None;
    }
    let r = regions[idx - 1];
    if offset >= r.0 && offset < r.0.saturating_add(r.2) {
        Some(r)
    } else {
        None
    }
}
