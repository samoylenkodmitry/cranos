#![forbid(unsafe_code)]
//! Zero-allocation ext4 and NTFS metadata parsing, binary-search extent lookup,
//! contiguous extent coalescing, streaming data-run decoding, and UTF-16LE matching.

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
