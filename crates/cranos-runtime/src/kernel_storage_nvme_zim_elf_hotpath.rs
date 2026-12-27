#![forbid(unsafe_code)]
//! Zero-allocation bare-metal storage, NVMe, ZIM, ISO 9660, exFAT, FAT32, VFS-RO, ELF store, and
//! tasks persistence hot-path helpers (`#![no_std]` + `alloc`).
//!
//! Every serializer provides both a prefix-preserving `append_*_into` (safe for embedding inside
//! larger JSON or text payloads) and a clearing `write_*_into` for standalone reusable buffers.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::fs_hotpath::gpt_entry_name_ascii_push;
use crate::xapian_hwid_hotpath::{ELF_STORE_MAX_ELF_BYTES, valid_elf_module_name};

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

#[inline]
fn push_u64_dec(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u128_dec(out: &mut String, mut n: u128) {
    let mut buf = [0u8; 40];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u128_right_aligned(out: &mut String, mut n: u128, width: usize) {
    const SPACES: &str = "                ";
    let mut buf = [0u8; 40];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digits_len = buf.len() - pos;
    if digits_len < width {
        let mut pad = width - digits_len;
        while pad > 0 {
            let chunk = pad.min(SPACES.len());
            out.push_str(&SPACES[..chunk]);
            pad -= chunk;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_str_left_aligned(out: &mut String, s: &str, width: usize) {
    const SPACES: &str = "                ";
    out.push_str(s);
    if s.len() < width {
        let mut pad = width - s.len();
        while pad > 0 {
            let chunk = pad.min(SPACES.len());
            out.push_str(&SPACES[..chunk]);
            pad -= chunk;
        }
    }
}

/// Formats `[nvme] bb:dd.f` into a caller-supplied 16-byte stack buffer with zero heap allocation.
#[inline]
pub fn format_nvme_bdf_tag_stack(bus: u8, dev: u8, func: u8, buf: &mut [u8; 16]) -> &str {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    buf[0..7].copy_from_slice(b"[nvme] ");
    buf[7] = HEX[(bus >> 4) as usize];
    buf[8] = HEX[(bus & 0x0F) as usize];
    buf[9] = b':';
    buf[10] = HEX[(dev >> 4) as usize];
    buf[11] = HEX[(dev & 0x0F) as usize];
    buf[12] = b'.';
    let mut pos = 13usize;
    if func >= 100 {
        buf[pos] = b'0' + (func / 100);
        pos += 1;
        buf[pos] = b'0' + ((func / 10) % 10);
        pos += 1;
        buf[pos] = b'0' + (func % 10);
        pos += 1;
    } else if func >= 10 {
        buf[pos] = b'0' + (func / 10);
        pos += 1;
        buf[pos] = b'0' + (func % 10);
        pos += 1;
    } else {
        buf[pos] = b'0' + func;
        pos += 1;
    }
    core::str::from_utf8(&buf[..pos]).unwrap_or("[nvme]")
}

/// Appends the NVMe Device Self-Test start confirmation line into `out`, preserving any prefix.
#[inline]
pub fn append_nvme_self_test_started_into(
    extended: bool,
    ctrl_idx: usize,
    model: &str,
    out: &mut String,
) {
    out.push_str("started ");
    out.push_str(if extended { "Extended" } else { "Short" });
    out.push_str(" NVMe Device Self-Test on nvme");
    push_u64_dec(out, ctrl_idx as u64);
    out.push_str(" '");
    out.push_str(model);
    out.push_str("' (poll with self_test_log)");
}

/// Writes the NVMe Device Self-Test start confirmation line into `out`, clearing `out` first.
#[inline]
pub fn write_nvme_self_test_started_into(
    extended: bool,
    ctrl_idx: usize,
    model: &str,
    out: &mut String,
) {
    out.clear();
    append_nvme_self_test_started_into(extended, ctrl_idx, model, out);
}

/// Appends one NVMe GPT report disk header line into `out`, preserving any existing prefix.
#[inline]
pub fn append_nvme_gpt_disk_header_into(
    disk_idx: usize,
    ctrl_idx: usize,
    nsid: u32,
    total_gib: u128,
    sector_size: usize,
    out: &mut String,
) {
    out.push_str("  Disk ");
    push_u64_dec(out, disk_idx as u64);
    out.push_str(" (nvme");
    push_u64_dec(out, ctrl_idx as u64);
    out.push('n');
    push_u64_dec(out, u64::from(nsid));
    out.push_str(", ");
    push_u128_dec(out, total_gib);
    out.push_str(" GiB, ");
    push_u64_dec(out, sector_size as u64);
    out.push_str("B/sec):\n");
}

/// Writes one NVMe GPT report disk header line into `out`, clearing `out` first.
#[inline]
pub fn write_nvme_gpt_disk_header_into(
    disk_idx: usize,
    ctrl_idx: usize,
    nsid: u32,
    total_gib: u128,
    sector_size: usize,
    out: &mut String,
) {
    out.clear();
    append_nvme_gpt_disk_header_into(disk_idx, ctrl_idx, nsid, total_gib, sector_size, out);
}

/// Appends one NVMe GPT partition report line directly into `out`, preserving any existing prefix.
#[inline]
pub fn append_nvme_gpt_part_line_into(
    part_num: usize,
    kind: &str,
    mib: u128,
    start_lba: u64,
    end_lba: u64,
    raw_entry: &[u8],
    out: &mut String,
) {
    out.push_str("    p");
    push_u64_dec(out, part_num as u64);
    out.push_str(": ");
    push_str_left_aligned(out, kind, 12);
    out.push(' ');
    push_u128_right_aligned(out, mib, 7);
    out.push_str(" MiB (LBA ");
    push_u64_dec(out, start_lba);
    out.push_str("..");
    push_u64_dec(out, end_lba);
    out.push_str(") '");
    gpt_entry_name_ascii_push(raw_entry, out);
    out.push_str("'\n");
}

/// Writes one NVMe GPT partition report line into `out`, clearing `out` first.
#[inline]
pub fn write_nvme_gpt_part_line_into(
    part_num: usize,
    kind: &str,
    mib: u128,
    start_lba: u64,
    end_lba: u64,
    raw_entry: &[u8],
    out: &mut String,
) {
    out.clear();
    append_nvme_gpt_part_line_into(part_num, kind, mib, start_lba, end_lba, raw_entry, out);
}

/// Appends `  [nvme{ctrl_idx}] '{model}':\n` into `out`, preserving any existing prefix.
#[inline]
pub fn append_nvme_ctrl_banner_into(ctrl_idx: usize, model: &str, out: &mut String) {
    out.push_str("  [nvme");
    push_u64_dec(out, ctrl_idx as u64);
    out.push_str("] '");
    out.push_str(model);
    out.push_str("':\n");
}

/// Writes `  [nvme{ctrl_idx}] '{model}':\n` into `out`, clearing `out` first.
#[inline]
pub fn write_nvme_ctrl_banner_into(ctrl_idx: usize, model: &str, out: &mut String) {
    out.clear();
    append_nvme_ctrl_banner_into(ctrl_idx, model, out);
}

/// Decoded single-byte ZIM cluster info header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZimClusterHeader {
    pub comp: u8,
    pub extended: bool,
}

/// Fail-closed validation error for a ZIM cluster file span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZimClusterSpanError {
    Empty,
    Inverted,
    TooLarge(usize),
}

/// Parses a ZIM cluster info byte fail-closed (accepting uncompressed `0`/`1`, XZ `4`, Zstd `5`).
#[inline]
pub const fn parse_zim_cluster_header(byte: u8) -> Result<ZimClusterHeader, u8> {
    let comp = byte & 0x0F;
    let extended = (byte & 0x10) != 0;
    match comp {
        0 | 1 | 4 | 5 => Ok(ZimClusterHeader { comp, extended }),
        other => Err(other),
    }
}

/// Validates a ZIM cluster byte span `[start, end)` against `max_compressed` payload bytes.
#[inline]
pub fn validate_zim_cluster_span(
    start: u64,
    end: u64,
    max_compressed: usize,
) -> Result<usize, ZimClusterSpanError> {
    if end < start {
        return Err(ZimClusterSpanError::Inverted);
    }
    let span = end - start;
    if span == 0 {
        return Err(ZimClusterSpanError::Empty);
    }
    let payload_u64 = span - 1;
    let payload =
        usize::try_from(payload_u64).map_err(|_| ZimClusterSpanError::TooLarge(usize::MAX))?;
    if payload > max_compressed {
        return Err(ZimClusterSpanError::TooLarge(payload));
    }
    Ok(payload)
}

/// Walks NUL-terminated ZIM MIME list entries with zero intermediate allocations, invoking
/// `on_mime` for up to `max_entries` entries (substituting `"application/octet-stream"` for
/// invalid UTF-8) and returning the number of visited entries.
pub fn visit_zim_mime_list<'a, F>(raw: &'a [u8], max_entries: usize, mut on_mime: F) -> usize
where
    F: FnMut(&'a str),
{
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < raw.len() && count < max_entries {
        let rel = raw[pos..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw.len() - pos);
        if rel == 0 {
            break;
        }
        let mime = core::str::from_utf8(&raw[pos..pos + rel]).unwrap_or("application/octet-stream");
        on_mime(mime);
        count += 1;
        pos += rel + 1;
    }
    count
}

/// Appends `compressed cluster too large ({comp_len} B)` into `out`, preserving any prefix.
#[inline]
pub fn append_zim_cluster_too_large_into(comp_len: usize, out: &mut String) {
    out.push_str("compressed cluster too large (");
    push_u64_dec(out, comp_len as u64);
    out.push_str(" B)");
}

/// Writes `compressed cluster too large ({comp_len} B)` into `out`, clearing `out` first.
#[inline]
pub fn write_zim_cluster_too_large_into(comp_len: usize, out: &mut String) {
    out.clear();
    append_zim_cluster_too_large_into(comp_len, out);
}

/// Appends `unsupported ZIM cluster compression {comp}` into `out`, preserving any prefix.
#[inline]
pub fn append_zim_unsupported_comp_into(comp: u8, out: &mut String) {
    out.push_str("unsupported ZIM cluster compression ");
    push_u64_dec(out, u64::from(comp));
}

/// Writes `unsupported ZIM cluster compression {comp}` into `out`, clearing `out` first.
#[inline]
pub fn write_zim_unsupported_comp_into(comp: u8, out: &mut String) {
    out.clear();
    append_zim_unsupported_comp_into(comp, out);
}

/// Appends `{prefix}{msg}` into `out`, preserving any existing prefix.
#[inline]
pub fn append_prefixed_str_err_into(prefix: &str, msg: &str, out: &mut String) {
    out.reserve(prefix.len() + msg.len());
    out.push_str(prefix);
    out.push_str(msg);
}

/// Writes `{prefix}{msg}` into `out`, clearing `out` first.
#[inline]
pub fn write_prefixed_str_err_into(prefix: &str, msg: &str, out: &mut String) {
    out.clear();
    append_prefixed_str_err_into(prefix, msg, out);
}

/// Appends `{prefix}{err:?}` directly into `out` via monomorphized `fmt::Debug`, preserving any
/// existing prefix with zero `format!` macro usage.
#[inline]
pub fn append_prefixed_debug_err_into<E: fmt::Debug>(prefix: &str, err: &E, out: &mut String) {
    out.push_str(prefix);
    let _ = write!(out, "{err:?}");
}

/// Writes `{prefix}{err:?}` directly into `out`, clearing `out` first.
#[inline]
pub fn write_prefixed_debug_err_into<E: fmt::Debug>(prefix: &str, err: &E, out: &mut String) {
    out.clear();
    append_prefixed_debug_err_into(prefix, err, out);
}

/// Validated ISO 9660 Primary Volume Descriptor metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Iso9660PvdHeader {
    pub block_size: u64,
    pub root_offset: u64,
    pub root_len: u64,
}

/// Parses an ISO 9660 Primary Volume Descriptor fail-closed with zero heap allocations.
pub fn parse_iso9660_pvd(pvd: &[u8]) -> Option<Iso9660PvdHeader> {
    if pvd.len() < 2048 || pvd[0] != 1 || &pvd[1..6] != b"CD001" || pvd[6] != 1 {
        return None;
    }
    let block_size = u64::from(le16(pvd, 128));
    if block_size != 2048 {
        return None;
    }
    let root_lba = u64::from(le32(pvd, 156 + 2));
    let root_offset = root_lba.checked_mul(block_size)?;
    let root_len = u64::from(le32(pvd, 156 + 10));
    Some(Iso9660PvdHeader {
        block_size,
        root_offset,
        root_len,
    })
}

/// Validated ISO 9660 Joliet Supplementary Volume Descriptor root directory location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Iso9660JolietRoot {
    pub root_offset: u64,
    pub root_len: u64,
}

/// Parses a Joliet Supplementary Volume Descriptor fail-closed with zero heap allocations.
pub fn parse_iso9660_joliet_svd(vd: &[u8], block_size: u64) -> Option<Iso9660JolietRoot> {
    if vd.len() < 2048 || block_size == 0 || vd[0] != 2 || &vd[1..6] != b"CD001" {
        return None;
    }
    if !matches!(&vd[88..91], b"%/@" | b"%/C" | b"%/E") {
        return None;
    }
    let root_offset = u64::from(le32(vd, 156 + 2)).checked_mul(block_size)?;
    let root_len = u64::from(le32(vd, 156 + 10));
    Some(Iso9660JolietRoot {
        root_offset,
        root_len,
    })
}

/// Validated Ventoy OS parameter block metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VentoyOsParam {
    pub disk_guid: [u8; 16],
    pub disk_size: u64,
    pub part_id: usize,
    pub img_path_len: usize,
    pub img_size: u64,
    pub disk_sig: [u8; 4],
}

/// Validates and parses a 512-byte Ventoy OS parameter block fail-closed (GUID + checksum == 0).
pub fn parse_ventoy_os_param(raw: &[u8], expected_guid: &[u8; 16]) -> Option<VentoyOsParam> {
    if raw.len() < 512 {
        return None;
    }
    let block = &raw[..512];
    if &block[0..16] != expected_guid {
        return None;
    }
    if block.iter().copied().fold(0u8, u8::wrapping_add) != 0 {
        return None;
    }
    let mut disk_guid = [0u8; 16];
    disk_guid.copy_from_slice(&block[17..33]);
    let disk_size = le64(block, 33);
    let part_id = usize::from(le16(block, 41));
    let img_path_len = block[45..429].iter().position(|&b| b == 0).unwrap_or(384);
    let img_size = le64(block, 429);
    let mut disk_sig = [0u8; 4];
    disk_sig.copy_from_slice(&block[481..485]);
    Some(VentoyOsParam {
        disk_guid,
        disk_size,
        part_id,
        img_path_len,
        img_size,
        disk_sig,
    })
}

/// Validates and parses a Ventoy image-location extent table into reusable `out`, sorting by
/// image byte offset and failing closed on bad GUID, zero sector sizes, or arithmetic overflow.
pub fn parse_ventoy_img_loc_regions_into(
    loc: &[u8],
    expected_guid: &[u8; 16],
    out: &mut Vec<(u64, u64, u64)>,
) -> bool {
    out.clear();
    if loc.len() < 28 || &loc[0..16] != expected_guid {
        return false;
    }
    let img_ss = u64::from(le32(loc, 16));
    let disk_ss = u64::from(le32(loc, 20));
    let max_r = (loc.len() - 28) / 16;
    let count = (le32(loc, 24) as usize).min(max_r);
    if img_ss == 0 || disk_ss == 0 || count == 0 {
        return false;
    }
    out.reserve(count);
    for i in 0..count {
        let off = 28 + i * 16;
        let cnt = u64::from(le32(loc, off));
        let img_s = u64::from(le32(loc, off + 4));
        let disk_s = le64(loc, off + 8);
        let (Some(img_off), Some(disk_off), Some(byte_len)) = (
            img_s.checked_mul(img_ss),
            disk_s.checked_mul(disk_ss),
            cnt.checked_mul(img_ss),
        ) else {
            out.clear();
            return false;
        };
        out.push((img_off, disk_off, byte_len));
    }
    out.sort_unstable_by_key(|&(s, _, _)| s);
    true
}

/// Appends `detected path='{img_path}' (backing disk not matched)` into `out`, preserving prefix.
#[inline]
pub fn append_iso_ventoy_unmatched_into(img_path: &str, out: &mut String) {
    out.push_str("detected path='");
    out.push_str(img_path);
    out.push_str("' (backing disk not matched)");
}

/// Writes `detected path='{img_path}' (backing disk not matched)` into `out`, clearing `out`.
#[inline]
pub fn write_iso_ventoy_unmatched_into(img_path: &str, out: &mut String) {
    out.clear();
    append_iso_ventoy_unmatched_into(img_path, out);
}

/// Appends `ventoy:disk{disk_idx}:{img_path} ({extents} extent(s))` into `out`, preserving prefix.
#[inline]
pub fn append_iso_ventoy_regions_src_into(
    disk_idx: usize,
    img_path: &str,
    extents: usize,
    out: &mut String,
) {
    out.push_str("ventoy:disk");
    push_u64_dec(out, disk_idx as u64);
    out.push(':');
    out.push_str(img_path);
    out.push_str(" (");
    push_u64_dec(out, extents as u64);
    out.push_str(" extent(s))");
}

/// Writes `ventoy:disk{disk_idx}:{img_path} ({extents} extent(s))` into `out`, clearing `out`.
#[inline]
pub fn write_iso_ventoy_regions_src_into(
    disk_idx: usize,
    img_path: &str,
    extents: usize,
    out: &mut String,
) {
    out.clear();
    append_iso_ventoy_regions_src_into(disk_idx, img_path, extents, out);
}

/// Appends `ventoy-exfat:disk{disk_idx}p{part_id}:{img_path}` into `out`, preserving prefix.
#[inline]
pub fn append_iso_ventoy_exfat_src_into(
    disk_idx: usize,
    part_id: usize,
    img_path: &str,
    out: &mut String,
) {
    out.push_str("ventoy-exfat:disk");
    push_u64_dec(out, disk_idx as u64);
    out.push('p');
    push_u64_dec(out, part_id as u64);
    out.push(':');
    out.push_str(img_path);
}

/// Writes `ventoy-exfat:disk{disk_idx}p{part_id}:{img_path}` into `out`, clearing `out`.
#[inline]
pub fn write_iso_ventoy_exfat_src_into(
    disk_idx: usize,
    part_id: usize,
    img_path: &str,
    out: &mut String,
) {
    out.clear();
    append_iso_ventoy_exfat_src_into(disk_idx, part_id, img_path, out);
}

/// Appends `/{name}` (when `base == "/"`) or `{base}/{name}` into `out`, preserving prefix.
#[inline]
pub fn append_fs_joined_path_into(base: &str, name: &str, out: &mut String) {
    if base == "/" {
        out.push('/');
    } else {
        out.push_str(base);
        out.push('/');
    }
    out.push_str(name);
}

/// Writes `/{name}` (when `base == "/"`) or `{base}/{name}` into `out`, clearing `out` first.
#[inline]
pub fn write_fs_joined_path_into(base: &str, name: &str, out: &mut String) {
    out.clear();
    append_fs_joined_path_into(base, name, out);
}

/// Appends `/{prefix}{vol_idx}/{name}` (when `base == "/"`) or `/{prefix}{vol_idx}{base}/{name}`
/// into `out`, preserving any existing prefix.
#[inline]
pub fn append_vol_joined_path_into(
    prefix: &str,
    vol_idx: usize,
    base: &str,
    name: &str,
    out: &mut String,
) {
    out.push('/');
    out.push_str(prefix);
    push_u64_dec(out, vol_idx as u64);
    append_fs_joined_path_into(base, name, out);
}

/// Writes `/{prefix}{vol_idx}/{name}` or `/{prefix}{vol_idx}{base}/{name}` into `out`, clearing
/// `out` first.
#[inline]
pub fn write_vol_joined_path_into(
    prefix: &str,
    vol_idx: usize,
    base: &str,
    name: &str,
    out: &mut String,
) {
    out.clear();
    append_vol_joined_path_into(prefix, vol_idx, base, name, out);
}

/// Validated exFAT Volume Boot Record geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExfatVbrInfo {
    pub fat_byte_start: u64,
    pub heap_byte_start: u64,
    pub cluster_size: u64,
    pub cluster_count: u32,
    pub root_cluster: u32,
}

/// Parses an exFAT Volume Boot Record fail-closed with zero heap allocations.
pub fn parse_exfat_vbr(vbr: &[u8], part_byte_start: u64) -> Option<ExfatVbrInfo> {
    if vbr.len() < 512 || &vbr[3..11] != b"EXFAT   " || vbr[510] != 0x55 || vbr[511] != 0xAA {
        return None;
    }
    let bps_shift = vbr[108];
    let spc_shift = vbr[109];
    if !(9..=12).contains(&bps_shift) || (u32::from(bps_shift) + u32::from(spc_shift)) > 25 {
        return None;
    }
    let fat_offset = u64::from(le32(vbr, 80));
    let heap_offset = u64::from(le32(vbr, 88));
    let cluster_count = le32(vbr, 92);
    let root_cluster = le32(vbr, 96);
    if cluster_count < 2 || root_cluster < 2 || heap_offset <= fat_offset {
        return None;
    }
    let sector_size = 1u64 << bps_shift;
    let cluster_size = 1u64 << (bps_shift + spc_shift);
    let fat_byte_start = part_byte_start.checked_add(fat_offset.checked_mul(sector_size)?)?;
    let heap_byte_start = part_byte_start.checked_add(heap_offset.checked_mul(sector_size)?)?;
    Some(ExfatVbrInfo {
        fat_byte_start,
        heap_byte_start,
        cluster_size,
        cluster_count,
        root_cluster,
    })
}

/// Borrowed descriptor for one mounted exFAT volume in [`append_exfat_summary_line_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExfatSummaryEntry<'a> {
    pub vol_idx: usize,
    pub label: &'a str,
    pub disk_name: &'a str,
    pub part_num: usize,
}

/// Appends the exFAT summary line directly into `out`, preserving any existing prefix.
pub fn append_exfat_summary_line_into<'a>(
    entries: impl ExactSizeIterator<Item = ExfatSummaryEntry<'a>>,
    out: &mut String,
) {
    let count = entries.len();
    if count == 0 {
        out.push_str("0 exFAT vol(s)");
        return;
    }
    push_u64_dec(out, count as u64);
    out.push_str(" exFAT vol(s):");
    for v in entries {
        out.push_str(" exfat");
        push_u64_dec(out, v.vol_idx as u64);
        out.push_str("('");
        out.push_str(v.label);
        out.push_str("',");
        out.push_str(v.disk_name);
        out.push('p');
        push_u64_dec(out, v.part_num as u64);
        out.push(')');
    }
}

/// Writes the exFAT summary line directly into `out`, clearing `out` first.
pub fn write_exfat_summary_line_into<'a>(
    entries: impl ExactSizeIterator<Item = ExfatSummaryEntry<'a>>,
    out: &mut String,
) {
    out.clear();
    append_exfat_summary_line_into(entries, out);
}

/// Validated FAT32 BIOS Parameter Block geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fat32BpbInfo {
    pub cluster_bytes: usize,
    pub fat_byte_start: u64,
    pub fat_bytes: u64,
    pub num_fats: u8,
    pub data_byte_start: u64,
    pub root_cluster: u32,
    pub total_clusters: u32,
}

/// Validates and parses a 512-byte FAT32 BIOS Parameter Block fail-closed with zero allocations.
pub fn parse_fat32_bpb(bpb: &[u8], part_byte_start: u64) -> Option<Fat32BpbInfo> {
    if bpb.len() < 512 || bpb[510] != 0x55 || bpb[511] != 0xAA {
        return None;
    }
    let bytes_per_sec = u32::from(le16(bpb, 11));
    let secs_per_clus = u32::from(bpb[13]);
    let rsvd_secs = u32::from(le16(bpb, 14));
    let num_fats = bpb[16];
    let root_entries = le16(bpb, 17);
    let fat16_secs = le16(bpb, 22);
    let tot16 = u32::from(le16(bpb, 19));
    let tot32 = le32(bpb, 32);
    let fat32_secs = le32(bpb, 36);
    let root_cluster = le32(bpb, 44);

    if bytes_per_sec != 512
        || secs_per_clus == 0
        || !secs_per_clus.is_power_of_two()
        || num_fats == 0
        || root_entries != 0
        || fat16_secs != 0
        || fat32_secs == 0
        || root_cluster < 2
    {
        return None;
    }
    let total_secs = if tot16 != 0 { tot16 } else { tot32 };
    let fat_total = u32::from(num_fats).checked_mul(fat32_secs)?;
    let data_start_sec = rsvd_secs.checked_add(fat_total)?;
    if total_secs <= data_start_sec {
        return None;
    }
    let total_clusters = (total_secs - data_start_sec) / secs_per_clus;
    if total_clusters < 65_525 || (u64::from(total_clusters) + 2) * 4 > u64::from(fat32_secs) * 512
    {
        return None;
    }
    let cluster_bytes = (bytes_per_sec.checked_mul(secs_per_clus)?) as usize;
    let fat_byte_start =
        part_byte_start.checked_add(u64::from(rsvd_secs) * u64::from(bytes_per_sec))?;
    let fat_bytes = u64::from(fat32_secs) * u64::from(bytes_per_sec);
    let data_byte_start =
        part_byte_start.checked_add(u64::from(data_start_sec) * u64::from(bytes_per_sec))?;
    Some(Fat32BpbInfo {
        cluster_bytes,
        fat_byte_start,
        fat_bytes,
        num_fats,
        data_byte_start,
        root_cluster,
        total_clusters,
    })
}

/// Computes the checked disk byte offset for FAT32 `cluster` (`2..total_clusters + 2`).
#[inline]
pub fn fat32_cluster_disk_byte(
    data_byte_start: u64,
    cluster_bytes: usize,
    total_clusters: u32,
    cluster: u32,
) -> Option<u64> {
    if cluster < 2 || cluster >= total_clusters.saturating_add(2) {
        return None;
    }
    let rel = u64::from(cluster - 2).checked_mul(cluster_bytes as u64)?;
    data_byte_start.checked_add(rel)
}

/// Appends `{folder}/{name}` directly into `out`, preserving any existing prefix.
#[inline]
pub fn append_vfs_doc_path_into(folder: &str, name: &str, out: &mut String) {
    out.reserve(folder.len() + 1 + name.len());
    out.push_str(folder);
    out.push('/');
    out.push_str(name);
}

/// Writes `{folder}/{name}` directly into `out`, clearing `out` first.
#[inline]
pub fn write_vfs_doc_path_into(folder: &str, name: &str, out: &mut String) {
    out.clear();
    append_vfs_doc_path_into(folder, name, out);
}

/// Writes `{path}{extra}` into reusable `out` in a single allocation-free pass and returns
/// `path.len() as u32`.
#[inline]
pub fn write_vfs_one_file_payload_into(path: &str, extra: &[u8], out: &mut Vec<u8>) -> u32 {
    out.clear();
    out.reserve(path.len() + extra.len());
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(extra);
    path.len() as u32
}

/// Writes `{folder}` (when `name` is `None`) or `{folder}/{name}` followed by `extra` directly
/// into `out` in a single pass with zero intermediate `String` allocation, returning the path
/// byte length.
#[inline]
pub fn write_vfs_doc_payload_into(
    folder: &str,
    name: Option<&str>,
    extra: &[u8],
    out: &mut Vec<u8>,
) -> u32 {
    let path_len = match name {
        Some(n) => folder.len() + 1 + n.len(),
        None => folder.len(),
    };
    out.clear();
    out.reserve(path_len + extra.len());
    out.extend_from_slice(folder.as_bytes());
    if let Some(n) = name {
        out.push(b'/');
        out.extend_from_slice(n.as_bytes());
    }
    out.extend_from_slice(extra);
    path_len as u32
}

/// Writes `{folder}/{old_name}{folder}/{new_name}` directly into `out` in a single pass with
/// zero intermediate `String` allocations, returning the first path's byte length (`aux0`).
#[inline]
pub fn write_vfs_doc_replace_payload_into(
    folder: &str,
    old_name: &str,
    new_name: &str,
    out: &mut Vec<u8>,
) -> u32 {
    let old_len = folder.len() + 1 + old_name.len();
    let new_len = folder.len() + 1 + new_name.len();
    out.clear();
    out.reserve(old_len + new_len);
    out.extend_from_slice(folder.as_bytes());
    out.push(b'/');
    out.extend_from_slice(old_name.as_bytes());
    out.extend_from_slice(folder.as_bytes());
    out.push(b'/');
    out.extend_from_slice(new_name.as_bytes());
    old_len as u32
}

/// Computes the exact wire byte length of a `CRANOS.MOD` ELF store blob for pre-sizing.
pub fn elf_store_encoded_len<'a>(entries: impl Iterator<Item = (&'a str, usize)>) -> Option<usize> {
    // 8-byte magic + 4-byte count header + 4-byte trailing CRC32
    let mut total = 16usize;
    for (name, elf_len) in entries {
        total = total
            .checked_add(8)?
            .checked_add(name.len())?
            .checked_add(elf_len)?;
    }
    Some(total)
}

/// Walks and validates every `(name, elf_bytes)` entry in a `CRANOS.MOD` payload fail-closed with
/// zero heap allocations.
pub fn visit_elf_store_entries<'a, F>(
    payload: &'a [u8],
    count: usize,
    mut on_entry: F,
) -> Result<(), &'static str>
where
    F: FnMut(&'a str, &'a [u8]) -> Result<(), &'static str>,
{
    let mut pos = 0usize;
    for _ in 0..count {
        let nl = payload
            .get(pos..pos + 4)
            .ok_or("truncated CRANOS.MOD length")?;
        pos += 4;
        let nlen = u32::from_le_bytes([nl[0], nl[1], nl[2], nl[3]]) as usize;
        let nb = payload
            .get(pos..pos + nlen)
            .ok_or("truncated module name")?;
        pos += nlen;
        let name = core::str::from_utf8(nb).map_err(|_| "invalid UTF-8 module name")?;
        let name = valid_elf_module_name(name)?;
        let el = payload
            .get(pos..pos + 4)
            .ok_or("truncated CRANOS.MOD length")?;
        pos += 4;
        let elen = u32::from_le_bytes([el[0], el[1], el[2], el[3]]) as usize;
        if elen > ELF_STORE_MAX_ELF_BYTES {
            return Err("stored ELF exceeds size cap");
        }
        let raw_elf = payload.get(pos..pos + elen).ok_or("truncated ELF bytes")?;
        pos += elen;
        on_entry(name, raw_elf)?;
    }
    Ok(())
}

/// Appends `ELF exceeds {} KiB cap` into `out`, preserving any existing prefix.
#[inline]
pub fn append_elf_exceeds_kib_err_into(max_bytes: usize, out: &mut String) {
    out.push_str("ELF exceeds ");
    push_u64_dec(out, (max_bytes >> 10) as u64);
    out.push_str(" KiB cap");
}

/// Writes `ELF exceeds {} KiB cap` into `out`, clearing `out` first.
#[inline]
pub fn write_elf_exceeds_kib_err_into(max_bytes: usize, out: &mut String) {
    out.clear();
    append_elf_exceeds_kib_err_into(max_bytes, out);
}

/// Appends `verification gate mismatch: got rax={got}, want {want}` into `out`, preserving prefix.
#[inline]
pub fn append_elf_gate_mismatch_err_into(got: u64, want: u64, out: &mut String) {
    out.push_str("verification gate mismatch: got rax=");
    push_u64_dec(out, got);
    out.push_str(", want ");
    push_u64_dec(out, want);
}

/// Writes `verification gate mismatch: got rax={got}, want {want}` into `out`, clearing `out`.
#[inline]
pub fn write_elf_gate_mismatch_err_into(got: u64, want: u64, out: &mut String) {
    out.clear();
    append_elf_gate_mismatch_err_into(got, want, out);
}

/// Appends `module registry full (max {max_modules})` into `out`, preserving prefix.
#[inline]
pub fn append_elf_registry_full_err_into(max_modules: usize, out: &mut String) {
    out.push_str("module registry full (max ");
    push_u64_dec(out, max_modules as u64);
    out.push(')');
}

/// Writes `module registry full (max {max_modules})` into `out`, clearing `out` first.
#[inline]
pub fn write_elf_registry_full_err_into(max_modules: usize, out: &mut String) {
    out.clear();
    append_elf_registry_full_err_into(max_modules, out);
}

/// Encodes a CRC32-prefixed `CRANTASK.DAT` payload into a 4,100-byte stack buffer with zero heap
/// allocations when `data.len() <= 4096`.
#[inline]
pub fn encode_task_persist_stack<'a>(
    crc32: u32,
    data: &[u8],
    buf: &'a mut [u8; 4100],
) -> Option<&'a [u8]> {
    let total = 4usize.checked_add(data.len())?;
    if total > buf.len() {
        return None;
    }
    buf[..4].copy_from_slice(&crc32.to_le_bytes());
    buf[4..total].copy_from_slice(data);
    Some(&buf[..total])
}

/// Appends a CRC32-prefixed `CRANTASK.DAT` payload into `out`, preserving any existing prefix.
#[inline]
pub fn append_task_persist_into(crc32: u32, data: &[u8], out: &mut Vec<u8>) {
    out.reserve(4 + data.len());
    out.extend_from_slice(&crc32.to_le_bytes());
    out.extend_from_slice(data);
}

/// Writes a CRC32-prefixed `CRANTASK.DAT` payload into `out`, clearing `out` first.
#[inline]
pub fn write_task_persist_into(crc32: u32, data: &[u8], out: &mut Vec<u8>) {
    out.clear();
    append_task_persist_into(crc32, data, out);
}

/// Mounted storage & archive counts for structured JSON telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageSubsystemCounts {
    pub nvme_disks: usize,
    pub fat32_esp: usize,
    pub fat32_data: usize,
    pub exfat_vols: usize,
    pub iso_vols: usize,
    pub zim_archives: usize,
    pub elf_modules: usize,
}

impl StorageSubsystemCounts {
    /// Appends the nested counts JSON object into `out`, preserving any existing prefix.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"nvme_disks\":");
        push_u64_dec(out, self.nvme_disks as u64);
        out.push_str(",\"fat32_esp\":");
        push_u64_dec(out, self.fat32_esp as u64);
        out.push_str(",\"fat32_data\":");
        push_u64_dec(out, self.fat32_data as u64);
        out.push_str(",\"exfat_vols\":");
        push_u64_dec(out, self.exfat_vols as u64);
        out.push_str(",\"iso_vols\":");
        push_u64_dec(out, self.iso_vols as u64);
        out.push_str(",\"zim_archives\":");
        push_u64_dec(out, self.zim_archives as u64);
        out.push_str(",\"elf_modules\":");
        push_u64_dec(out, self.elf_modules as u64);
        out.push('}');
    }

    /// Writes the counts JSON object into `out`, clearing `out` first.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }
}

/// Appends a storage summary JSON envelope embedding `counts` via `counts.append_json_into(out)`,
/// preserving any existing prefix in `out`.
pub fn append_storage_summary_json_into(
    ok: bool,
    counts: &StorageSubsystemCounts,
    out: &mut String,
) {
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"counts\":");
    counts.append_json_into(out);
    out.push('}');
}

/// Writes a storage summary JSON envelope into `out`, clearing `out` first.
pub fn write_storage_summary_json_into(
    ok: bool,
    counts: &StorageSubsystemCounts,
    out: &mut String,
) {
    out.clear();
    append_storage_summary_json_into(ok, counts, out);
}
