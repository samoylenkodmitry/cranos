//! Pure-safe, zero-allocation hot-path helpers for CranOS Xapian Glass B-tree search,
//! indexed `pci.ids`/`usb.ids` hardware lookup, Ring-3 ELF store encoding, native process
//! metrics, file-ops timestamps, and S3 sleep / warm-handoff JSON telemetry.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::app_config_bridge_hotpath::{contains_ascii_ignore_case, write_json_opt_u64};
use crate::block_volume::crc32_ieee;
use crate::live_surface_batch::write_hex_lower;
use crate::openai_sse::push_json_escape_loose;
use crate::time_zone::DateTime;

/// Xapian Glass single-file header magic bytes.
pub const GLASS_MAGIC: &[u8; 16] = b"\x0f\rXapian Glass\x04n";
/// Start offset of the 2-byte big-endian item directory in every Xapian Glass block.
pub const GLASS_DIR_START: usize = 11;

/// Parsed root descriptor for one table in a Xapian Glass B-tree header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlassTableRoot {
    /// Root block number.
    pub root: u32,
    /// B-tree depth (`0` = root is a leaf).
    pub level: u8,
    /// Number of entries in this table (`0` when marked fake/empty).
    pub num_entries: u64,
    /// Block size in bytes (`2048..=65536`).
    pub block_size: usize,
}

#[inline]
fn be16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

#[inline]
fn be32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Decodes a little-endian base-128 Xapian Glass unsigned varint advancing `*pos`.
pub fn unpack_uint(b: &[u8], pos: &mut usize) -> Option<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        if shift < 64 {
            res |= u64::from(c & 0x7F) << shift;
        }
        if c < 0x80 {
            return Some(res);
        }
        shift += 7;
        if shift > 70 {
            return None;
        }
    }
    None
}

/// Exact Xapian Glass `pack_uint_preserving_sort` encoding for 32-bit docids.
pub fn pack_docid(v: u32) -> ([u8; 5], usize) {
    if v < 0x0000_8000 {
        ([(v >> 8) as u8, v as u8, 0, 0, 0], 2)
    } else if v < 0x0040_0000 {
        ([0x80 | ((v >> 16) as u8), (v >> 8) as u8, v as u8, 0, 0], 3)
    } else if v < 0x2000_0000 {
        (
            [
                0xC0 | ((v >> 24) as u8),
                (v >> 16) as u8,
                (v >> 8) as u8,
                v as u8,
                0,
            ],
            4,
        )
    } else {
        (
            [
                0xE0,
                (v >> 24) as u8,
                (v >> 16) as u8,
                (v >> 8) as u8,
                v as u8,
            ],
            5,
        )
    }
}

/// Decodes a Xapian Glass sort-preserving packed 32-bit docid.
pub fn unpack_docid(b: &[u8]) -> Option<u32> {
    match *b {
        [a, c] if a < 0x80 => Some((u32::from(a) << 8) | u32::from(c)),
        [a, c, d] if (a & 0xC0) == 0x80 => {
            Some((u32::from(a & 0x3F) << 16) | (u32::from(c) << 8) | u32::from(d))
        }
        [a, c, d, e] if (a & 0xE0) == 0xC0 => Some(
            (u32::from(a & 0x1F) << 24) | (u32::from(c) << 16) | (u32::from(d) << 8) | u32::from(e),
        ),
        [0xE0, c, d, e, f] => Some(u32::from_be_bytes([c, d, e, f])),
        _ => None,
    }
}

/// Parses a 512-byte Xapian Glass single-file header into its 6 table root descriptors.
pub fn parse_glass_header(hdr: &[u8]) -> Result<[GlassTableRoot; 6], &'static str> {
    if hdr.len() < 512 {
        return Err("Xapian blob too small");
    }
    if &hdr[..16] != GLASS_MAGIC {
        return Err("unsupported Xapian format (expected Glass)");
    }
    let mut p = 32usize;
    let _rev = unpack_uint(hdr, &mut p).ok_or("bad Glass revision")?;
    let mut tables = [GlassTableRoot::default(); 6];
    for tbl in &mut tables {
        let root = unpack_uint(hdr, &mut p).ok_or("bad Glass root")?;
        if p >= hdr.len() {
            return Err("truncated Glass header");
        }
        let fl_lvl = hdr[p];
        p += 1;
        let num_entries = unpack_uint(hdr, &mut p).ok_or("bad Glass count")?;
        if p + 2 > hdr.len() {
            return Err("truncated Glass block_size");
        }
        let bs_code = hdr[p] as usize;
        p += 2;
        let fl_len = unpack_uint(hdr, &mut p).ok_or("bad Glass freelist")? as usize;
        if p.saturating_add(fl_len) > hdr.len() {
            return Err("truncated Glass freelist");
        }
        p += fl_len;
        let block_size = if bs_code > 0 { bs_code * 2048 } else { 8192 };
        if !(2048..=65536).contains(&block_size) {
            return Err("invalid Glass block size");
        }
        let root_is_fake = (fl_lvl & 1) != 0;
        *tbl = GlassTableRoot {
            root: root as u32,
            level: fl_lvl >> 2,
            num_entries: if root_is_fake { 0 } else { num_entries },
            block_size,
        };
    }
    if tables[0].num_entries == 0 || tables[1].num_entries == 0 {
        return Err("empty Xapian Glass index");
    }
    Ok(tables)
}

/// Reads `(key_slice, child_block_num)` at slot `idx` of a Xapian Glass branch block.
pub fn glass_branch_item(blk: &[u8], idx: usize) -> Option<(&[u8], u32)> {
    let doff = GLASS_DIR_START.checked_add(idx.checked_mul(2)?)?;
    if doff.checked_add(2)? > blk.len() {
        return None;
    }
    let off = be16(blk, doff) as usize;
    if off.checked_add(4)? > blk.len() {
        return None;
    }
    let child = be32(blk, off);
    if idx == 0 {
        return Some((&[], child));
    }
    if off.checked_add(5)? > blk.len() {
        return None;
    }
    let klen = blk[off + 4] as usize;
    let end = off.checked_add(5)?.checked_add(klen)?;
    if end > blk.len() {
        return None;
    }
    Some((&blk[off + 5..end], child))
}

/// Reads `(key, raw_tag, compressed, is_single)` at slot `idx` of a Xapian Glass leaf block.
pub fn glass_leaf_item_raw(blk: &[u8], idx: usize) -> Option<(&[u8], &[u8], bool, bool)> {
    let doff = GLASS_DIR_START.checked_add(idx.checked_mul(2)?)?;
    if doff.checked_add(2)? > blk.len() {
        return None;
    }
    let off = be16(blk, doff) as usize;
    if off.checked_add(3)? > blk.len() {
        return None;
    }
    let hdr = be16(blk, off);
    let compressed = (hdr & 0x8000) != 0;
    let is_single = (hdr & 0x6000) == 0x6000;
    let sz = (hdr & 0x1FFF) as usize;
    let klen = blk[off + 2] as usize;
    let end = off.checked_add(3)?.checked_add(sz)?;
    if klen > sz || end > blk.len() {
        return None;
    }
    let key = &blk[off + 3..off + 3 + klen];
    let tag = &blk[off + 3 + klen..end];
    Some((key, tag, compressed, is_single))
}

/// Binary-searches a Xapian Glass branch block for the child block covering `key`.
pub fn glass_branch_child(data: &[u8], key: &[u8]) -> Result<u32, &'static str> {
    if data.len() < GLASS_DIR_START {
        return Err("short Glass branch block");
    }
    let dir_end = (be16(data, 9) as usize).min(data.len());
    if dir_end <= GLASS_DIR_START {
        return Err("empty Glass branch block");
    }
    let n = (dir_end - GLASS_DIR_START) / 2;
    let mut lo = 0usize;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let (mk, _) = glass_branch_item(data, mid).ok_or("corrupt Glass branch item")?;
        if mk <= key {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (_, child) = glass_branch_item(data, lo).ok_or("missing Glass child")?;
    Ok(child)
}

/// Binary-searches a Xapian Glass leaf block for an exact single-component `key`, returning
/// `(raw_tag_slice, compressed)` with zero copies.
pub fn glass_leaf_lookup_exact<'a>(data: &'a [u8], key: &[u8]) -> Option<(&'a [u8], bool)> {
    if data.len() < GLASS_DIR_START {
        return None;
    }
    let dir_end = (be16(data, 9) as usize).min(data.len());
    if dir_end <= GLASS_DIR_START {
        return None;
    }
    let n = (dir_end - GLASS_DIR_START) / 2;
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let (mk, _, _, _) = glass_leaf_item_raw(data, mid)?;
        if mk < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < n {
        let (mk, tag, comp, single) = glass_leaf_item_raw(data, lo)?;
        if mk == key && single {
            return Some((tag, comp));
        }
    }
    None
}

/// Binary-searches a Xapian Glass leaf block for the first single-component key `>= seek_key`
/// matching `prefix`, returning `(key_slice, raw_tag_slice, compressed)` with zero copies.
pub fn glass_leaf_lookup_ge_prefix<'a>(
    data: &'a [u8],
    seek_key: &[u8],
    prefix: &[u8],
) -> Option<(&'a [u8], &'a [u8], bool)> {
    if data.len() < GLASS_DIR_START {
        return None;
    }
    let dir_end = (be16(data, 9) as usize).min(data.len());
    if dir_end <= GLASS_DIR_START {
        return None;
    }
    let n = (dir_end - GLASS_DIR_START) / 2;
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let (mk, _, _, _) = glass_leaf_item_raw(data, mid)?;
        if mk < seek_key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < n {
        let (mk, tag, comp, single) = glass_leaf_item_raw(data, lo)?;
        if mk.starts_with(prefix) && single {
            return Some((mk, tag, comp));
        }
    }
    None
}

/// Decodes one Xapian Glass posting-list chunk directly into `out` (bounded by `cap`), returning
/// `(term_freq, chunk_last_docid, is_last_chunk)` with zero allocations when `out` has capacity.
pub fn parse_chunk_postings(
    tag: &[u8],
    is_first_chunk: bool,
    cont_first_did: u32,
    out: &mut Vec<(u32, u16)>,
    cap: usize,
) -> Option<(u64, u32, bool)> {
    let mut p = 0usize;
    let (tf, mut did) = if is_first_chunk {
        let tf = unpack_uint(tag, &mut p)?;
        let _cf = unpack_uint(tag, &mut p)?;
        let first_m1 = unpack_uint(tag, &mut p)?;
        (tf, (first_m1 as u32).saturating_add(1))
    } else {
        (0, cont_first_did)
    };
    if p >= tag.len() {
        return None;
    }
    let is_last = tag[p] == b'1';
    p += 1;
    let inc_to_last = unpack_uint(tag, &mut p)? as u32;
    let chunk_last = did.saturating_add(inc_to_last);
    let wdf0 = unpack_uint(tag, &mut p)?;
    if out.len() < cap {
        out.push((did, wdf0.min(u64::from(u16::MAX)) as u16));
    }
    while p < tag.len() && out.len() < cap {
        let Some(delta) = unpack_uint(tag, &mut p) else {
            break;
        };
        let Some(wdf) = unpack_uint(tag, &mut p) else {
            break;
        };
        did = did.saturating_add((delta as u32).saturating_add(1));
        out.push((did, wdf.min(u64::from(u16::MAX)) as u16));
    }
    Some((tf, chunk_last, is_last))
}

/// Computes the Xapian `Z`-prefixed simple English stem for `tok` directly into `out` (cleared
/// first), returning `false` when `tok` is shorter than 4 bytes or contains non-ASCII-lowercase
/// characters.
pub fn simple_english_stem_into(tok: &str, out: &mut String) -> bool {
    let b = tok.as_bytes();
    if b.len() < 4 || !b.iter().all(u8::is_ascii_lowercase) {
        return false;
    }
    out.clear();
    out.push('Z');
    if let Some(s) = tok.strip_suffix("ing")
        && s.len() >= 3
    {
        out.push_str(s);
    } else if let Some(s) = tok.strip_suffix("ies")
        && s.len() >= 2
    {
        out.push_str(s);
        out.push('i');
    } else if let Some(s) = tok.strip_suffix("ed")
        && s.len() >= 3
    {
        out.push_str(s);
    } else if let Some(s) = tok.strip_suffix("es")
        && s.len() >= 3
    {
        out.push_str(s);
    } else if let Some(s) = tok.strip_suffix('s')
        && s.len() >= 3
        && !s.ends_with('s')
    {
        out.push_str(s);
    } else {
        out.push_str(tok);
    }
    true
}

/// Tokenizes a Xapian search query into up to 8 deduplicated lowercase tokens in `out`.
pub fn tokenize_query_into(q: &str, out: &mut Vec<String>) {
    out.clear();
    let mut cur = String::new();
    for ch in q.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '+' || ch == '#' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if !out.contains(&cur) {
                out.push(core::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            if out.len() >= 8 {
                break;
            }
        }
    }
    if !cur.is_empty() && !out.contains(&cur) && out.len() < 8 {
        out.push(cur);
    }
}

/// Extracts the trimmed UTF-8 article path from the first line of a Xapian `docdata` payload.
#[inline]
pub fn extract_docdata_path(raw: &[u8]) -> Option<&str> {
    let line = raw
        .split(|&b| b == 0 || b == b'\n' || b == b'\r')
        .next()
        .unwrap_or(&[]);
    let path = core::str::from_utf8(line).ok()?.trim();
    (!path.is_empty()).then_some(path)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn parse_hex8_bytes(b: &[u8]) -> Option<u8> {
    if b.len() != 2 {
        return None;
    }
    Some((hex_nibble(b[0])? << 4) | hex_nibble(b[1])?)
}

#[inline]
fn parse_hex16_bytes(b: &[u8]) -> Option<u16> {
    if b.len() != 4 {
        return None;
    }
    let hi = parse_hex8_bytes(&b[..2])?;
    let lo = parse_hex8_bytes(&b[2..4])?;
    Some((u16::from(hi) << 8) | u16::from(lo))
}

/// Sorted O(log N) byte-range index over a standard Linux `pci.ids` or `usb.ids` database.
#[derive(Clone, Debug, Default)]
pub struct IdsIndex {
    vendors: Vec<(u16, u32, u32)>,
    classes: Vec<(u8, u32, u32)>,
}

impl IdsIndex {
    /// Builds a sorted vendor and class offset index in one linear pass over `text`.
    pub fn build(text: &str) -> Self {
        let bytes = text.as_bytes();
        let len = bytes.len().min(u32::MAX as usize);
        let mut vendors: Vec<(u16, u32, u32)> = Vec::new();
        let mut classes: Vec<(u8, u32, u32)> = Vec::new();
        let mut cur_vendor: Option<(u16, u32)> = None;
        let mut cur_class: Option<(u8, u32)> = None;
        let mut saw_class_section = false;

        let mut pos = 0usize;
        while pos < len {
            let line_start = pos;
            let line_end = match bytes[pos..len].iter().position(|&b| b == b'\n') {
                Some(rel) => pos + rel,
                None => len,
            };
            pos = (line_end + 1).min(len);
            let mut line = &bytes[line_start..line_end];
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if line.is_empty() || line[0] == b'#' {
                continue;
            }
            let start_u32 = line_start as u32;
            if line[0] == b'C' && line.get(1) == Some(&b' ') {
                if let Some((v, vs)) = cur_vendor.take() {
                    vendors.push((v, vs, start_u32));
                }
                saw_class_section = true;
                if let Some((c, cs)) = cur_class.take() {
                    classes.push((c, cs, start_u32));
                }
                if line.len() > 5
                    && line[4] == b' '
                    && let Some(cid) = parse_hex8_bytes(&line[2..4])
                {
                    cur_class = Some((cid, start_u32));
                }
            } else if line[0] != b'\t' {
                if let Some((c, cs)) = cur_class.take() {
                    classes.push((c, cs, start_u32));
                }
                if !saw_class_section {
                    if let Some((v, vs)) = cur_vendor.take() {
                        vendors.push((v, vs, start_u32));
                    }
                    if line.len() > 6
                        && line[4] == b' '
                        && let Some(vid) = parse_hex16_bytes(&line[..4])
                    {
                        cur_vendor = Some((vid, start_u32));
                    }
                }
            }
        }
        let end_u32 = len as u32;
        if let Some((v, vs)) = cur_vendor {
            vendors.push((v, vs, end_u32));
        }
        if let Some((c, cs)) = cur_class {
            classes.push((c, cs, end_u32));
        }
        vendors.sort_by_key(|&(v, s, _)| (v, s));
        classes.sort_by_key(|&(c, s, _)| (c, s));
        Self { vendors, classes }
    }

    /// Returns the number of indexed vendor sections.
    #[inline]
    pub fn vendor_count(&self) -> usize {
        self.vendors.len()
    }

    /// Returns the number of indexed class sections.
    #[inline]
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// Resolves `(vendor, device, subsys)` via O(log V) binary search and writes the formatted
    /// description directly into `out` (appended), returning `true` when `vendor` was found.
    pub fn lookup_vendor_into(
        &self,
        text: &str,
        vendor: u16,
        device: Option<u16>,
        subsys: Option<(u16, u16)>,
        out: &mut String,
    ) -> bool {
        let idx = self.vendors.partition_point(|&(v, _, _)| v < vendor);
        let Some(&(v, start, end)) = self.vendors.get(idx) else {
            return false;
        };
        if v != vendor {
            return false;
        }
        let Some(section) = text.get(start as usize..end as usize) else {
            return false;
        };

        let mut in_vendor = false;
        let mut in_device = false;
        let mut v_name: Option<&str> = None;
        let mut d_name: Option<&str> = None;
        let mut s_name: Option<&str> = None;

        for line in section.lines() {
            let bytes = line.as_bytes();
            if bytes.is_empty() || bytes[0] == b'#' {
                continue;
            }
            if bytes[0] != b'\t' {
                if in_vendor {
                    break;
                }
                if bytes.len() > 6 && bytes[4] == b' ' {
                    v_name = Some(line[4..].trim());
                    in_vendor = true;
                    if device.is_none() {
                        break;
                    }
                }
            } else if in_vendor && bytes.get(1) != Some(&b'\t') {
                if in_device {
                    break;
                }
                if let Some(want_d) = device
                    && bytes.len() > 7
                    && bytes[5] == b' '
                    && parse_hex16_bytes(&bytes[1..5]) == Some(want_d)
                {
                    d_name = Some(line[5..].trim());
                    in_device = true;
                    if subsys.is_none() {
                        break;
                    }
                }
            } else if in_device
                && bytes.get(1) == Some(&b'\t')
                && let Some((sv, sd)) = subsys
                && bytes.len() > 13
                && bytes[6] == b' '
                && parse_hex16_bytes(&bytes[2..6]) == Some(sv)
                && parse_hex16_bytes(&bytes[7..11]) == Some(sd)
            {
                s_name = Some(line[11..].trim());
                break;
            }
        }

        let Some(vn) = v_name else {
            return false;
        };
        match (d_name, s_name) {
            (Some(dn), Some(sn)) => {
                let _ = write!(out, "{vn} — {dn} [{sn}]");
            }
            (Some(dn), None) => {
                let _ = write!(out, "{vn} — {dn}");
            }
            (None, _) => out.push_str(vn),
        }
        true
    }

    /// Resolves `(class, subclass)` via O(log C) binary search and writes `"Class/Subclass"` or
    /// `"Class"` directly into `out` (appended), returning `true` when `class` was found.
    pub fn lookup_class_into(&self, text: &str, class: u8, subclass: u8, out: &mut String) -> bool {
        let idx = self.classes.partition_point(|&(c, _, _)| c < class);
        let Some(&(c, start, end)) = self.classes.get(idx) else {
            return false;
        };
        if c != class {
            return false;
        }
        let Some(section) = text.get(start as usize..end as usize) else {
            return false;
        };

        let mut in_cls = false;
        let mut c_name: Option<&str> = None;
        let mut s_name: Option<&str> = None;

        for line in section.lines() {
            let b = line.as_bytes();
            if b.is_empty() || b[0] == b'#' {
                continue;
            }
            if b[0] == b'C' && b.get(1) == Some(&b' ') && b.len() > 5 && b[4] == b' ' {
                if in_cls {
                    break;
                }
                c_name = Some(line[4..].trim());
                in_cls = true;
            } else if in_cls
                && b[0] == b'\t'
                && b.get(1) != Some(&b'\t')
                && b.len() > 5
                && b[3] == b' '
            {
                if parse_hex8_bytes(&b[1..3]) == Some(subclass) {
                    s_name = Some(line[3..].trim());
                    break;
                }
            } else if in_cls && b[0] != b'\t' {
                break;
            }
        }

        let Some(cn) = c_name else {
            return false;
        };
        match s_name {
            Some(sn) => {
                let _ = write!(out, "{cn}/{sn}");
            }
            None => out.push_str(cn),
        }
        true
    }
}

/// Runs a zero-temp-allocation ASCII case-insensitive substring search over `pci.ids`/`usb.ids`
/// and streams the formatted match list directly into `out` (cleared first).
pub fn query_ids_substr_into(text: &str, src: &str, query: &str, limit: usize, out: &mut String) {
    #[derive(Clone, Copy)]
    struct IdHit<'a> {
        vid: &'a str,
        vname: &'a str,
        dev: Option<(&'a str, &'a str)>,
    }
    const EMPTY_HIT: IdHit<'static> = IdHit {
        vid: "",
        vname: "",
        dev: None,
    };

    const MAX_CAP: usize = 50;
    let cap = limit.clamp(1, MAX_CAP);
    out.clear();

    let mut hits = [EMPTY_HIT; MAX_CAP];
    let mut count = 0usize;
    let mut cur_v: Option<(&str, &str, bool)> = None;

    for line in text.lines() {
        let b = line.as_bytes();
        if b.is_empty() || b[0] == b'#' {
            continue;
        }
        if b[0] == b'C' && b.get(1) == Some(&b' ') {
            break;
        }
        if b[0] != b'\t' && b.len() > 6 && b[4] == b' ' {
            let vid = &line[..4];
            let vname = line[4..].trim();
            let v_match = contains_ascii_ignore_case(vname, query);
            cur_v = Some((vid, vname, v_match));
            if v_match {
                hits[count] = IdHit {
                    vid,
                    vname,
                    dev: None,
                };
                count += 1;
            }
        } else if b[0] == b'\t' && b.get(1) != Some(&b'\t') && b.len() > 7 && b[5] == b' ' {
            let did = &line[1..5];
            let dname = line[5..].trim();
            if let Some((vid, vname, v_match)) = cur_v
                && (v_match || contains_ascii_ignore_case(dname, query))
            {
                hits[count] = IdHit {
                    vid,
                    vname,
                    dev: Some((did, dname)),
                };
                count += 1;
            }
        }
        if count >= cap {
            break;
        }
    }

    if count == 0 {
        let _ = write!(out, "0 matches for '{query}' in {src}");
        return;
    }
    let _ = write!(out, "Matches in {src} ({count}):");
    for hit in &hits[..count] {
        out.push('\n');
        match hit.dev {
            Some((did, dname)) => {
                let _ = write!(out, "{}:{did}  {} {dname}", hit.vid, hit.vname);
            }
            None => {
                let _ = write!(out, "{}  {}", hit.vid, hit.vname);
            }
        }
    }
}

/// Parses `"BB:DD.F"` or `"0000:BB:DD.F"` into validated `(bus, device, function)` indices.
pub fn parse_pci_bdf(bdf: &str) -> Result<(u8, u8, u8), &'static str> {
    let trimmed = bdf.trim();
    let trimmed = trimmed.strip_prefix("0000:").unwrap_or(trimmed);
    let (bs, rest) = trimmed.split_once(':').ok_or("expected BB:DD.F")?;
    let (ds, fs) = rest.split_once('.').ok_or("expected BB:DD.F")?;
    let bus = u8::from_str_radix(bs, 16).map_err(|_| "invalid PCI bus hex")?;
    let dev = u8::from_str_radix(ds, 16).map_err(|_| "invalid PCI dev hex")?;
    let func = u8::from_str_radix(fs, 16).map_err(|_| "invalid PCI func hex")?;
    if dev >= 32 || func >= 8 {
        return Err("PCI dev must be < 32 and func < 8");
    }
    Ok((bus, dev, func))
}

/// Returns the short canonical label for a standard PCI capability ID.
#[inline]
pub const fn pci_cap_name(id: u8) -> &'static str {
    match id {
        0x01 => "PM",
        0x03 => "VPD",
        0x05 => "MSI",
        0x09 => "Vendor",
        0x10 => "PCIe",
        0x11 => "MSI-X",
        0x12 => "SATA",
        0x13 => "AF",
        _ => "Cap",
    }
}

/// Magic header for `/esp/CRANOS.MOD` verified Ring-3 ELF64 storage.
pub const ELF_STORE_MAGIC: &[u8; 8] = b"CRNM0001";
/// Maximum modules stored in `/esp/CRANOS.MOD`.
pub const ELF_STORE_MAX_MODULES: usize = 16;
/// Maximum size in bytes of a single stored Ring-3 ELF64 module.
pub const ELF_STORE_MAX_ELF_BYTES: usize = 64 * 1024;
/// Maximum total size in bytes of `/esp/CRANOS.MOD`.
pub const ELF_STORE_MAX_BYTES: usize = 512 * 1024;

/// Validates a persisted Ring-3 module name (`1..=48` ASCII `[A-Za-z0-9_.-]`), returning the
/// trimmed slice.
pub fn valid_elf_module_name(name: &str) -> Result<&str, &'static str> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return Err("module name must be 1..=48 bytes");
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err("module name contains unsupported characters");
    }
    Ok(trimmed)
}

/// Encodes `(name, elf_bytes)` entries directly into `out` (cleared first) in a single pass
/// without an intermediate payload buffer, patching the IEEE CRC32 in place.
pub fn encode_elf_store_into<'a, I>(entries: I, out: &mut Vec<u8>) -> Result<(), &'static str>
where
    I: ExactSizeIterator<Item = (&'a str, &'a [u8])> + Clone,
{
    let count = entries.len();
    if count > ELF_STORE_MAX_MODULES {
        return Err("CRANOS.MOD exceeds module count cap");
    }
    let mut total = 16usize;
    for (name, elf) in entries.clone() {
        let nb = name.len();
        total = total
            .checked_add(4)
            .and_then(|v| v.checked_add(nb))
            .and_then(|v| v.checked_add(4))
            .and_then(|v| v.checked_add(elf.len()))
            .ok_or("CRANOS.MOD exceeds 512 KiB ESP limit")?;
        if total > ELF_STORE_MAX_BYTES {
            return Err("CRANOS.MOD exceeds 512 KiB ESP limit");
        }
    }
    out.clear();
    if out.capacity() < total {
        out.reserve(total);
    }
    out.extend_from_slice(ELF_STORE_MAGIC);
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for (name, elf) in entries {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(elf.len() as u32).to_le_bytes());
        out.extend_from_slice(elf);
    }
    let crc = crc32_ieee(&out[16..]);
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Validates a `/esp/CRANOS.MOD` header and IEEE CRC32, returning `(module_count, payload_slice)`.
pub fn verify_elf_store_header(raw: &[u8]) -> Result<(usize, &[u8]), &'static str> {
    if raw.len() < 16 || &raw[0..8] != ELF_STORE_MAGIC {
        return Err("invalid CRANOS.MOD header");
    }
    let want_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let count = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let payload = &raw[16..];
    if crc32_ieee(payload) != want_crc {
        return Err("CRANOS.MOD CRC32 mismatch");
    }
    if count > ELF_STORE_MAX_MODULES {
        return Err("CRANOS.MOD exceeds module count cap");
    }
    Ok((count, payload))
}

/// Streams the `/esp/CRANOS.MOD` module list JSON directly into `out` (appended).
pub fn write_elf_store_list_json<'a>(
    out: &mut String,
    entries: impl ExactSizeIterator<Item = (&'a str, usize)>,
) {
    let _ = write!(out, r#"{{"count":{},"modules":["#, entries.len());
    for (i, (name, bytes)) in entries.enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"name":"{name}","bytes":{bytes}}}"#);
    }
    out.push_str("]}\n");
}

/// Snapshot of Ring-3 native process metrics serialized for `native::metrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeMetricsJson {
    /// Current surface width in pixels.
    pub width: u32,
    /// Current surface height in pixels.
    pub height: u32,
    /// Total scheduling turns executed.
    pub turns: u64,
    /// First turn timestamp in nanoseconds.
    pub first_turn_ns: u64,
    /// Last turn timestamp in nanoseconds.
    pub last_turn_ns: u64,
    /// Total cooperative yields.
    pub yields: u64,
    /// Total frames generated by the process.
    pub frames: u64,
    /// Total frames published to the surface channel.
    pub published: u64,
    /// Total frames acknowledged as presented on screen.
    pub presented: u64,
    /// Missed presentation deadlines.
    pub missed: u64,
    /// Maximum inter-frame presentation gap in nanoseconds.
    pub max_gap_ns: u64,
    /// Replaced unconsumed frames.
    pub replaced: u64,
    /// Frames discarded due to stale attachment.
    pub discarded: u64,
    /// Whether the process currently has pending work.
    pub pending: bool,
    /// Cumulative CPU execution time in nanoseconds.
    pub cpu_ns: u64,
    /// Longest single turn execution time in nanoseconds.
    pub longest_ns: u64,
    /// Cumulative service dispatch time in nanoseconds.
    pub service_ns: u64,
    /// Cumulative I/O wait time in nanoseconds.
    pub io_ns: u64,
    /// Number of I/O poll iterations.
    pub io_polls: u64,
    /// Whether the process is currently blocked on I/O.
    pub waiting_for_io: bool,
    /// Whether the process binary is still loading.
    pub loading: bool,
    /// Elapsed load duration in nanoseconds.
    pub load_ns: u64,
    /// Elapsed time from window open to first presented frame, if observed.
    pub open_to_frame_ns: Option<u64>,
    /// Number of async load polls.
    pub load_polls: u64,
}

/// Streams native process metrics JSON directly into `out` with zero temporary `String`s.
pub fn write_native_metrics_json(out: &mut String, m: &NativeMetricsJson) {
    let _ = write!(
        out,
        concat!(
            r#"{{"width":{},"height":{},"turns":{},"first_turn_ns":{},"last_turn_ns":{},"#,
            r#""yields":{},"frames":{},"published":{},"presented":{},"missed":{},"#,
            r#""max_gap_ns":{},"replaced":{},"discarded":{},"pending":{},"cpu_ns":{},"#,
            r#""longest_ns":{},"service_ns":{},"io_ns":{},"io_polls":{},"waiting_for_io":{},"#,
            r#""loading":{},"load_ns":{},"open_to_frame_ns":"#
        ),
        m.width,
        m.height,
        m.turns,
        m.first_turn_ns,
        m.last_turn_ns,
        m.yields,
        m.frames,
        m.published,
        m.presented,
        m.missed,
        m.max_gap_ns,
        m.replaced,
        m.discarded,
        m.pending,
        m.cpu_ns,
        m.longest_ns,
        m.service_ns,
        m.io_ns,
        m.io_polls,
        m.waiting_for_io,
        m.loading,
        m.load_ns,
    );
    write_json_opt_u64(out, m.open_to_frame_ns);
    let _ = write!(out, r#","load_polls":{}}}"#, m.load_polls);
}

/// Formats `dt` as `"YYYY-MM-DDTHH:MM:SS"` directly into `out` (cleared first).
pub fn write_iso_datetime_into(dt: DateTime, out: &mut String) {
    out.clear();
    if out.capacity() < 19 {
        out.reserve(19);
    }
    let _ = write!(
        out,
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
    );
}

fn write_opt_hex16_quoted(out: &mut String, v: Option<u16>) {
    match v {
        Some(n) => {
            let _ = write!(out, "\"{n:#x}\"");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_hex64_quoted(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "\"{n:#x}\"");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_u8(out: &mut String, v: Option<u8>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Streams a JSON array of static blocker strings directly into `out`.
pub fn write_s3_blockers_json(out: &mut String, blockers: &[&str]) {
    out.push('[');
    for (i, b) in blockers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(b);
        out.push('"');
    }
    out.push(']');
}

/// Formats the active-workload S3 refusal reason directly into `out` (cleared first).
pub fn write_s3_blocker_reason_into(blockers: &[&str], out: &mut String) {
    out.clear();
    out.push_str("blocked by active workload: ");
    for (i, b) in blockers.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(b);
    }
}

/// Borrowed view of ACPI S3 sleep status telemetry for `GET /power/sleep/status`.
#[derive(Clone, Copy, Debug)]
pub struct S3StatusJsonView<'a> {
    /// Whether the platform supports ACPI S3 hardware sleep.
    pub supported: bool,
    /// Whether S3 can be entered immediately without active workload blockers.
    pub ready: bool,
    /// Optional reason why S3 is unsupported or blocked.
    pub reason: Option<&'a str>,
    /// Whether the desktop lock screen is active.
    pub locked: bool,
    /// PM1a control I/O port address.
    pub pm1a_cnt: Option<u16>,
    /// Optional PM1b control I/O port address.
    pub pm1b_cnt: Option<u16>,
    /// Optional PM1a status I/O port address.
    pub pm1a_sts: Option<u16>,
    /// Optional PM1b status I/O port address.
    pub pm1b_sts: Option<u16>,
    /// `_S3_` sleep type value for PM1a.
    pub s3_slp_typ_a: Option<u8>,
    /// `_S3_` sleep type value for PM1b.
    pub s3_slp_typ_b: Option<u8>,
    /// Physical address of the ACPI FACS table.
    pub facs_addr: Option<u64>,
    /// Parsed FACS version when valid.
    pub facs_version: Option<u8>,
    /// Selected `< 1 MiB` waking trampoline physical address.
    pub trampoline_phys: Option<u32>,
    /// Kernel PML4 physical address.
    pub pml4_phys: u64,
    /// Active workload blockers preventing S3 entry.
    pub active_blockers: &'a [&'static str],
    /// Completed S3 sleep/resume cycle count.
    pub sleep_count: u64,
    /// Whether the last S3 attempt resumed through the real-mode trampoline.
    pub last_woke_via_trampoline: bool,
    /// Duration of the last hardware resume in milliseconds.
    pub last_resume_ms: Option<u64>,
    /// Duration of the last device quiesce in milliseconds.
    pub last_quiesce_ms: Option<u64>,
    /// Summary string of the last S3 attempt (`"never"` when empty).
    pub last_result: &'a str,
}

/// Streams `GET /power/sleep/status` JSON + trailing `\n` directly into `out` with zero
/// temporary `String` allocations.
pub fn write_s3_status_json(out: &mut String, v: &S3StatusJsonView<'_>) {
    let _ = write!(
        out,
        r#"{{"supported":{},"ready":{},"reason":"#,
        v.supported, v.ready,
    );
    match v.reason {
        Some(r) => {
            out.push('"');
            push_json_escape_loose(out, r);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    let _ = write!(out, r#","locked":{},"pm1a_cnt":"#, v.locked);
    write_opt_hex16_quoted(out, v.pm1a_cnt);
    out.push_str(r#","pm1b_cnt":"#);
    write_opt_hex16_quoted(out, v.pm1b_cnt);
    out.push_str(r#","pm1a_sts":"#);
    write_opt_hex16_quoted(out, v.pm1a_sts);
    out.push_str(r#","pm1b_sts":"#);
    write_opt_hex16_quoted(out, v.pm1b_sts);
    out.push_str(r#","s3_slp_typ_a":"#);
    write_opt_u8(out, v.s3_slp_typ_a);
    out.push_str(r#","s3_slp_typ_b":"#);
    write_opt_u8(out, v.s3_slp_typ_b);
    out.push_str(r#","facs_addr":"#);
    write_opt_hex64_quoted(out, v.facs_addr);
    let _ = write!(
        out,
        r#","facs_valid":{},"facs_version":"#,
        v.facs_version.is_some(),
    );
    write_opt_u8(out, v.facs_version);
    out.push_str(r#","trampoline_phys":"#);
    write_opt_hex64_quoted(out, v.trampoline_phys.map(u64::from));
    let _ = write!(
        out,
        r#","pml4_phys":"{:#x}","active_blockers":"#,
        v.pml4_phys
    );
    write_s3_blockers_json(out, v.active_blockers);
    let _ = write!(
        out,
        r#","sleep_count":{},"last_woke_via_trampoline":{},"last_resume_ms":"#,
        v.sleep_count, v.last_woke_via_trampoline,
    );
    write_json_opt_u64(out, v.last_resume_ms);
    out.push_str(r#","last_quiesce_ms":"#);
    write_json_opt_u64(out, v.last_quiesce_ms);
    out.push_str(r#","last_result":""#);
    let last_result = if v.last_result.is_empty() {
        "never"
    } else {
        v.last_result
    };
    push_json_escape_loose(out, last_result);
    out.push_str("\"}\n");
}

/// Borrowed view of `GET /boot/warm-handoff/status` telemetry.
#[derive(Clone, Copy, Debug)]
pub struct WarmHandoffStatusView<'a> {
    /// Whether an immutable boot snapshot and memory map were captured.
    pub supported: bool,
    /// Whether a warm handoff can start immediately.
    pub ready: bool,
    /// Label of the currently active boot slot.
    pub active_slot: &'a str,
    /// Whether `BootInfoV2` metadata was captured.
    pub has_v2: bool,
    /// Physical address of the captured `BootInfo`.
    pub boot_info_phys: u64,
    /// Number of regions in the captured UEFI memory map.
    pub memory_map_regions: usize,
    /// Total usable unmarked RAM in MiB.
    pub usable_ram_mib: u64,
    /// ACPI RSDP physical address.
    pub acpi_rsdp_addr: u64,
    /// SMBIOS entry point physical address.
    pub smbios_addr: u64,
    /// Framebuffer physical base address.
    pub fb_phys_addr: u64,
    /// Framebuffer width in pixels.
    pub fb_width: u32,
    /// Framebuffer height in pixels.
    pub fb_height: u32,
    /// Framebuffer stride in pixels.
    pub fb_stride: u32,
    /// Current kernel physical base address.
    pub kernel_phys_base: u64,
    /// Current kernel image size in bytes.
    pub kernel_size: u64,
    /// Whether the live board key is present for handoff.
    pub has_board_key: bool,
    /// Whether PCI root bus metadata was captured at entry.
    pub has_pci_roots: bool,
    /// Whether the EFI system partition is mounted.
    pub esp_mounted: bool,
    /// Number of online CPU cores.
    pub online_cores: usize,
    /// Number of physical CPU cores.
    pub physical_cores: usize,
    /// Whether an IOMMU isolation domain is active.
    pub iommu_busy: bool,
    /// Whether the IOMMU is quarantined requiring a cold reboot.
    pub iommu_quarantined: bool,
    /// Whether dedicated AP cores are reserved for VMs.
    pub dedicated_aps_busy: bool,
    /// Whether a warm reboot is already staged.
    pub pending_warm_reboot: bool,
}

/// Streams `GET /boot/warm-handoff/status` JSON + trailing `\n` directly into `out`.
pub fn write_warm_handoff_status_json(out: &mut String, v: &WarmHandoffStatusView<'_>) {
    let _ = write!(
        out,
        concat!(
            "{{\"supported\":{},\"ready\":{},\"active_slot\":\"{}\",\"has_v2\":{},",
            "\"boot_info_phys\":{},\"memory_map_regions\":{},\"usable_ram_mib\":{},",
            "\"acpi_rsdp_addr\":{},\"smbios_addr\":{},\"fb_phys_addr\":{},",
            "\"fb_width\":{},\"fb_height\":{},\"fb_stride\":{},",
            "\"kernel_phys_base\":{},\"kernel_size\":{},\"has_board_key\":{},",
            "\"has_pci_roots\":{},\"esp_mounted\":{},\"online_cores\":{},\"physical_cores\":{},",
            "\"iommu_busy\":{},\"iommu_quarantined\":{},\"dedicated_aps_busy\":{},",
            "\"pending_warm_reboot\":{},\"cold_reboot_available\":true}}\n"
        ),
        v.supported,
        v.ready,
        v.active_slot,
        v.has_v2,
        v.boot_info_phys,
        v.memory_map_regions,
        v.usable_ram_mib,
        v.acpi_rsdp_addr,
        v.smbios_addr,
        v.fb_phys_addr,
        v.fb_width,
        v.fb_height,
        v.fb_stride,
        v.kernel_phys_base,
        v.kernel_size,
        v.has_board_key,
        v.has_pci_roots,
        v.esp_mounted,
        v.online_cores,
        v.physical_cores,
        v.iommu_busy,
        v.iommu_quarantined,
        v.dedicated_aps_busy,
        v.pending_warm_reboot,
    );
}

/// Borrowed view of a warm-reboot dry-run response payload.
#[derive(Clone, Copy, Debug)]
pub struct WarmHandoffDryRunView<'a> {
    /// Target slot label.
    pub target_slot: &'a str,
    /// Verified SHA-256 digest of the target kernel ELF.
    pub sha256: &'a [u8; 32],
    /// ELF entry virtual address.
    pub entry_virt: u64,
    /// Kernel virtual base address.
    pub virt_base: u64,
    /// Planned destination physical base address.
    pub dest_phys_base: u64,
    /// Total image span in bytes.
    pub image_size: u64,
    /// Planned `PT_LOAD` segment count.
    pub segments: usize,
    /// Planned copy operation count.
    pub copy_ops: usize,
    /// Planned BSS zero operation count.
    pub zero_ops: usize,
    /// Total BSS bytes to zero.
    pub bss_bytes: u64,
}

/// Streams a `POST /boot/warm-reboot` dry-run JSON response directly into `out` without
/// allocating an intermediate SHA-256 hex `String`.
pub fn write_warm_handoff_dry_run_json(out: &mut String, v: &WarmHandoffDryRunView<'_>) {
    let _ = write!(
        out,
        r#"{{"ok":true,"dry_run":true,"target_slot":"{}","sha256":""#,
        v.target_slot,
    );
    write_hex_lower(out, v.sha256);
    let _ = write!(
        out,
        r#"","entry_virt":{},"virt_base":{},"dest_phys_base":{},"image_size":{},"segments":{},"copy_ops":{},"zero_ops":{},"bss_bytes":{}}}{}"#,
        v.entry_virt,
        v.virt_base,
        v.dest_phys_base,
        v.image_size,
        v.segments,
        v.copy_ops,
        v.zero_ops,
        v.bss_bytes,
        '\n',
    );
}

/// Borrowed view of a live armed warm-reboot response payload.
#[derive(Clone, Copy, Debug)]
pub struct WarmHandoffArmedView<'a> {
    /// Target slot label.
    pub target_slot: &'a str,
    /// Pre-formatted lowercase hex SHA-256 string.
    pub sha256_hex: &'a str,
    /// ELF entry virtual address.
    pub entry_virt: u64,
    /// Planned destination physical base address.
    pub dest_phys_base: u64,
    /// Total image span in bytes.
    pub image_size: u64,
    /// Planned copy operation count.
    pub copy_ops: usize,
    /// Planned BSS zero operation count.
    pub zero_ops: usize,
    /// Total BSS bytes to zero.
    pub bss_bytes: u64,
    /// Delay before execution in milliseconds.
    pub handoff_delay_ms: u64,
}

/// Streams a live armed `POST /boot/warm-reboot` JSON response directly into `out`.
pub fn write_warm_handoff_armed_json(out: &mut String, v: &WarmHandoffArmedView<'_>) {
    let _ = write!(
        out,
        concat!(
            "{{\"ok\":true,\"action\":\"warm_reboot\",\"dry_run\":false,\"target_slot\":\"{}\",",
            "\"sha256\":\"{}\",\"entry_virt\":{},\"dest_phys_base\":{},\"image_size\":{},",
            "\"copy_ops\":{},\"zero_ops\":{},\"bss_bytes\":{},\"handoff_delay_ms\":{}}}\n"
        ),
        v.target_slot,
        v.sha256_hex,
        v.entry_virt,
        v.dest_phys_base,
        v.image_size,
        v.copy_ops,
        v.zero_ops,
        v.bss_bytes,
        v.handoff_delay_ms,
    );
}

/// Streams `{"ok":false,"error":"..."}\n` replacing `"` with `'` inline without allocating a
/// temporary sanitized error `String`.
pub fn write_warm_handoff_error_json(out: &mut String, err: &str) {
    out.push_str(r#"{"ok":false,"error":""#);
    let bytes = err.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if i > start {
                out.push_str(&err[start..i]);
            }
            out.push('\'');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&err[start..]);
    }
    out.push_str("\"}\n");
}
