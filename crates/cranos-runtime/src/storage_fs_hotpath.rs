//! Zero-allocation storage, filesystem, and NVMe hot-path helpers shared by the
//! bare-metal kernel (`ext4`, `nvme`, `fat32`, `ntfs`, `disk_look`, `disk_space`).
//!
//! Every routine is `#![forbid(unsafe_code)]`, `#![no_std]`-compatible, operates on
//! borrowed slices or caller-provided scratch buffers, and preserves bit-exact
//! on-disk parsing and diagnostic output semantics.
#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::fs_hotpath::Fat32LfnAccum;
use crate::openai_sse::{push_i32_dec, push_u64_dec};

const INLINE_PATH_DEPTH: usize = 32;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_usize_dec(out: &mut String, v: usize) {
    push_u64_dec(out, v as u64);
}

#[inline]
fn push_u128_dec(out: &mut String, mut v: u128) {
    if v <= u128::from(u64::MAX) {
        push_u64_dec(out, v as u64);
        return;
    }
    let mut buf = [0u8; 39];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u8_2(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u8_04_prefixed(out: &mut String, v: u8) {
    let buf = [
        b'0',
        b'x',
        HEX_LOWER[(v >> 4) as usize],
        HEX_LOWER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, mut v: u64) {
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    while v > 0 {
        pos -= 1;
        buf[pos] = HEX_LOWER[(v & 0x0F) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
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

#[inline]
fn decimal_digits_usize(mut n: usize) -> usize {
    let mut digits = 1usize;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

// ============================================================================
// Path Normalization, Case-Insensitive Search & Label Helpers
// ============================================================================

/// Inline-capacity normalized path component stack (`<= 32` components with zero heap allocation,
/// falling back seamlessly to heap storage only for deeper paths).
pub struct PathComponents<'a> {
    inline: [&'a str; INLINE_PATH_DEPTH],
    len: usize,
    overflow: Vec<&'a str>,
}

impl<'a> PathComponents<'a> {
    /// Parses `path`, collapsing empty segments, `.` and `..` components without allocating
    /// for typical depths (`<= 32`).
    pub fn parse(path: &'a str) -> Self {
        let mut out = Self {
            inline: [""; INLINE_PATH_DEPTH],
            len: 0,
            overflow: Vec::new(),
        };
        for part in path.split('/') {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                out.pop();
            } else {
                out.push(part);
            }
        }
        out
    }

    /// Returns the component slice.
    pub fn as_slice(&self) -> &[&'a str] {
        if self.overflow.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.overflow
        }
    }

    fn push(&mut self, part: &'a str) {
        if self.overflow.is_empty() {
            if self.len < INLINE_PATH_DEPTH {
                self.inline[self.len] = part;
                self.len += 1;
                return;
            }
            self.overflow = Vec::with_capacity(INLINE_PATH_DEPTH * 2);
            self.overflow.extend_from_slice(&self.inline);
        }
        self.overflow.push(part);
    }

    fn pop(&mut self) {
        if !self.overflow.is_empty() {
            let _ = self.overflow.pop();
        } else if self.len > 0 {
            self.len -= 1;
        }
    }
}

/// Returns `true` when `haystack` contains `needle` under ASCII case-folding, with zero heap
/// allocations.
pub fn ascii_contains_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let first = n[0].to_ascii_lowercase();
    let limit = h.len() - n.len();
    let mut i = 0usize;
    while i <= limit {
        if h[i].to_ascii_lowercase() == first && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return true;
        }
        i += 1;
    }
    false
}

/// Parses an NTFS path (`/ntfs`, `/ntfs0/...`, `ntfs0:/...`, `/ntfs/ntfs0/...`) without allocating.
pub fn parse_ntfs_volume_path(raw: &str) -> Result<(Option<usize>, &str), &'static str> {
    let mut t = raw.trim();
    if t == "/ntfs" || t == "/ntfs/" || t == "ntfs" || t == "ntfs:" {
        return Ok((None, "/"));
    }
    if let Some(sub) = t.strip_prefix("/ntfs/")
        && sub.starts_with("ntfs")
    {
        t = sub;
    }
    let after = t
        .strip_prefix("/ntfs")
        .or_else(|| t.strip_prefix("ntfs"))
        .ok_or("NTFS paths must start with /ntfs0/... or ntfs0:/...")?;
    let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return Ok((Some(0), after.trim_start_matches(':')));
    }
    let vol_idx = after[..digits]
        .parse::<usize>()
        .map_err(|_| "invalid NTFS volume index")?;
    let rest = after[digits..].trim_start_matches(':');
    let rel = if rest.is_empty() { "/" } else { rest };
    Ok((Some(vol_idx), rel))
}

/// Returns `true` when `label` names a preferred CranOS FAT32 data partition without allocating.
pub fn is_preferred_fat32_data_label(label: &str) -> bool {
    let trimmed = label.trim();
    trimmed.eq_ignore_ascii_case("CRANOS")
        || trimmed.eq_ignore_ascii_case("CRANOS_DATA")
        || trimmed.eq_ignore_ascii_case("CRANOSDATA")
}

/// Formats a canonical FAT32 mount path (such as `/esp0/EFI/cranos/LINUX.CFG`) into `out`.
pub fn write_fat32_full_path_into(kind: &str, index: usize, rel: &str, out: &mut String) {
    out.reserve(kind.len() + rel.len() + 24);
    out.push('/');
    out.push_str(kind);
    push_usize_dec(out, index);
    for part in rel.trim().split('/').filter(|part| !part.is_empty()) {
        out.push('/');
        out.push_str(part);
    }
}

/// Formats an 11-byte FAT32 8.3 short directory entry directly into `out` without allocating.
pub fn fat32_format_short_name_into(raw: &[u8], out: &mut String) {
    if raw.len() < 11 {
        return;
    }
    let mut name_end = 8usize;
    while name_end > 0 && raw[name_end - 1] == b' ' {
        name_end -= 1;
    }
    for &b in &raw[..name_end] {
        out.push(b as char);
    }
    let mut ext_end = 11usize;
    while ext_end > 8 && raw[ext_end - 1] == b' ' {
        ext_end -= 1;
    }
    if ext_end > 8 {
        out.push('.');
        for &b in &raw[8..ext_end] {
            out.push(b as char);
        }
    }
}

/// Decodes a sequence of raw 32-byte FAT32 VFAT Long File Name entries directly into `out`
/// using stack-backed accumulation (`0` steady-state heap allocations).
pub fn fat32_decode_lfn_sequence_into(entries: &[[u8; 32]], out: &mut String) {
    let mut accum = Fat32LfnAccum::new();
    for entry in entries {
        if entry[0] == 0x00 || entry[0] == 0xE5 {
            accum.clear();
            continue;
        }
        if entry[11] == 0x0F {
            accum.push_entry(entry);
        }
    }
    if !accum.is_empty() {
        accum.decode_into(out);
    }
}

/// Streams `fat32::summary_line()` directly into `out` without intermediate formatting strings.
pub fn write_fat32_summary_line_into(
    esps: &[(usize, usize)],
    data: &[(usize, usize)],
    out: &mut String,
) {
    if esps.is_empty() && data.is_empty() {
        out.push_str("no FAT32 volume mounted");
        return;
    }
    out.reserve(32 + (esps.len() + data.len()).saturating_mul(20));
    push_usize_dec(out, esps.len());
    out.push_str(" FAT32 ESP(s)");
    for (i, &(disk_idx, part_num)) in esps.iter().enumerate() {
        out.push_str(" esp");
        push_usize_dec(out, i);
        out.push_str("(nvme");
        push_usize_dec(out, disk_idx);
        out.push('p');
        push_usize_dec(out, part_num);
        out.push(')');
    }
    if !data.is_empty() {
        out.push_str(" | ");
        push_usize_dec(out, data.len());
        out.push_str(" data:");
        for (i, &(disk_idx, part_num)) in data.iter().enumerate() {
            out.push_str(" data");
            push_usize_dec(out, i);
            out.push_str("(nvme");
            push_usize_dec(out, disk_idx);
            out.push('p');
            push_usize_dec(out, part_num);
            out.push(')');
        }
    }
}

/// Streams `ntfs::summary_line()` directly into `out` without intermediate formatting strings.
pub fn write_ntfs_summary_line_into(vols: &[(usize, usize, &str)], out: &mut String) {
    if vols.is_empty() {
        out.push_str("no NTFS volumes");
        return;
    }
    out.reserve(24 + vols.len().saturating_mul(28));
    push_usize_dec(out, vols.len());
    out.push_str(" NTFS vol(s):");
    for (i, &(disk_idx, part_num, label)) in vols.iter().enumerate() {
        out.push_str(" ntfs");
        push_usize_dec(out, i);
        if label.is_empty() {
            out.push_str("(nvme");
        } else {
            out.push_str("('");
            out.push_str(label);
            out.push_str("',nvme");
        }
        push_usize_dec(out, disk_idx);
        out.push('p');
        push_usize_dec(out, part_num);
        out.push(')');
    }
}

/// Streams `ntfs::summary_line()` using each volume's canonical `StorageLeaseTable` number and
/// physical disk name (`nvme0`, `sata0`, ...), preserving exact numbering when disks answer late.
pub fn write_ntfs_summary_line_numbered_into(
    vols: &[(usize, &str, usize, &str)],
    out: &mut String,
) {
    if vols.is_empty() {
        out.push_str("no NTFS volumes");
        return;
    }
    out.reserve(24 + vols.len().saturating_mul(32));
    push_usize_dec(out, vols.len());
    out.push_str(" NTFS vol(s):");
    for &(vol_idx, disk_name, part_num, label) in vols {
        out.push_str(" ntfs");
        push_usize_dec(out, vol_idx);
        if label.is_empty() {
            out.push('(');
        } else {
            out.push_str("('");
            out.push_str(label);
            out.push_str("',");
        }
        out.push_str(disk_name);
        out.push('p');
        push_usize_dec(out, part_num);
        out.push(')');
    }
}

// ============================================================================
// Ext4 Multi-Block Directory Scanning, Container Markers & GGUF Header Peeking
// ============================================================================

/// Zero-allocation iterator over valid non-dot `(inode, name_bytes)` entries in a multi-block
/// ext4 directory buffer.
pub struct Ext4DirEntryIter<'a> {
    data: &'a [u8],
    bs: usize,
    pos: usize,
}

impl<'a> Ext4DirEntryIter<'a> {
    /// Creates an iterator over `data` with block boundary `block_size`.
    pub fn new(data: &'a [u8], block_size: usize) -> Self {
        Self {
            data,
            bs: block_size.max(1024),
            pos: 0,
        }
    }
}

impl<'a> Iterator for Ext4DirEntryIter<'a> {
    type Item = (u32, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos + 8 <= self.data.len() {
            let entry_ino = le32(self.data, self.pos);
            let rec_len = le16(self.data, self.pos + 4) as usize;
            let name_len = self.data[self.pos + 6] as usize;
            if rec_len < 8 || self.pos + rec_len > self.data.len() {
                let next_blk = (self.pos / self.bs + 1).saturating_mul(self.bs);
                if next_blk >= self.data.len() {
                    self.pos = self.data.len();
                    return None;
                }
                self.pos = next_blk;
                continue;
            }
            let cur_pos = self.pos;
            self.pos += rec_len;
            if entry_ino != 0 && name_len > 0 && cur_pos + 8 + name_len <= self.data.len() {
                let name = &self.data[cur_pos + 8..cur_pos + 8 + name_len];
                if name != b"." && name != b".." {
                    return Some((entry_ino, name));
                }
            }
        }
        None
    }
}

/// Finds `target` in a multi-block ext4 directory buffer without allocating any `String` or `Vec`.
pub fn find_ext4_dir_entry_multi_block(
    data: &[u8],
    block_size: usize,
    target: &[u8],
) -> Option<u32> {
    if target.is_empty() {
        return None;
    }
    for (ino, name) in Ext4DirEntryIter::new(data, block_size) {
        if name == target {
            return Some(ino);
        }
    }
    None
}

/// Container root-directory markers extracted in one zero-allocation pass over `/`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContainerRootMarkers {
    /// Inode number of `/apps`, if present.
    pub apps_ino: Option<u32>,
    /// Inode number of `/etc`, if present.
    pub etc_ino: Option<u32>,
    /// Whether `/cran-open-v1` exists in the container root.
    pub has_cran_open_v1: bool,
    /// Whether `/prefix` exists in the container root. The builder puts the prepared folder for Windows programs
    /// there, so an image with this folder can run them.
    pub has_windows_folder: bool,
}

/// Scans an ext4 root directory buffer for container image markers in one pass (`0` allocations).
pub fn scan_ext4_root_markers(data: &[u8], block_size: usize) -> ContainerRootMarkers {
    let mut out = ContainerRootMarkers::default();
    for (ino, name) in Ext4DirEntryIter::new(data, block_size) {
        match name {
            b"apps" => {
                if out.apps_ino.is_none() {
                    out.apps_ino = Some(ino);
                }
            }
            b"etc" => {
                if out.etc_ino.is_none() {
                    out.etc_ino = Some(ino);
                }
            }
            b"cran-open-v1" => out.has_cran_open_v1 = true,
            b"prefix" => out.has_windows_folder = true,
            _ => {}
        }
    }
    out
}

/// Container `/etc` capability markers extracted in one zero-allocation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContainerEtcMarkers {
    /// Presence of `/etc/cran-guest`.
    pub is_guest: bool,
    /// Presence of `/etc/cran-home-v1`.
    pub has_home: bool,
    /// Presence of `/etc/cran-audio-v1`.
    pub has_audio: bool,
    /// Presence of `/etc/cran-vfs-ro-v1`.
    pub has_vfs_ro: bool,
    /// Presence of `/etc/cran-venus-core`.
    pub has_venus_core: bool,
    /// Presence of `/etc/cran-vr-audio`.
    pub has_vr_audio: bool,
}

/// Scans an ext4 `/etc` directory buffer for CranOS capability marker files (`0` allocations).
pub fn scan_ext4_etc_markers(data: &[u8], block_size: usize) -> ContainerEtcMarkers {
    let mut out = ContainerEtcMarkers::default();
    for (_, name) in Ext4DirEntryIter::new(data, block_size) {
        match name {
            b"cran-guest" => out.is_guest = true,
            b"cran-home-v1" => out.has_home = true,
            b"cran-audio-v1" => out.has_audio = true,
            b"cran-vfs-ro-v1" => out.has_vfs_ro = true,
            b"cran-venus-core" => out.has_venus_core = true,
            b"cran-vr-audio" => out.has_vr_audio = true,
            _ => {}
        }
    }
    out
}

fn extract_gguf_str<'a>(hdr: &'a [u8], key: &[u8]) -> Option<&'a str> {
    let klen = (key.len() as u64).to_le_bytes();
    let mut i = 24usize;
    let min_tail = 8usize.checked_add(key.len())?.checked_add(12)?;
    while i.saturating_add(min_tail) <= hdr.len() {
        if hdr[i..i + 8] == klen && &hdr[i + 8..i + 8 + key.len()] == key {
            let off = i + 8 + key.len();
            let vtype = le32(hdr, off);
            if vtype == 8 {
                let vlen = usize::try_from(le64(hdr, off + 4)).ok()?;
                if vlen <= 128
                    && off + 12 + vlen <= hdr.len()
                    && let Ok(s) = core::str::from_utf8(&hdr[off + 12..off + 12 + vlen])
                {
                    return Some(s.trim());
                }
            }
        }
        i += 1;
    }
    None
}

/// Extracts borrowed `(general.name, general.architecture)` strings from leading `.gguf` bytes
/// with zero heap allocations.
pub fn peek_gguf_metadata_borrowed(hdr: &[u8]) -> (&str, &str) {
    if hdr.len() < 24 || &hdr[0..4] != b"GGUF" {
        return ("", "");
    }
    let name = extract_gguf_str(hdr, b"general.name").unwrap_or("");
    let arch = extract_gguf_str(hdr, b"general.architecture").unwrap_or("");
    (name, arch)
}

/// Bounded line/byte viewport for numbered text file previews.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextPreviewWindow {
    /// 1-based starting line number.
    pub start_line: usize,
    /// Maximum number of lines to emit (clamped to `1..=200`).
    pub max_lines: usize,
    /// Maximum output byte budget before emitting a truncation marker.
    pub max_bytes: usize,
}

/// Streams numbered UTF-8 text lines directly into `out` without per-line allocations,
/// enforcing the exact `window.max_bytes` truncation budget.
pub fn write_numbered_text_lines_into(
    text: &str,
    window: TextPreviewWindow,
    trunc_marker: &str,
    empty_fallback: Option<&str>,
    out: &mut String,
) {
    let start_len = out.len();
    let skip = window.start_line.saturating_sub(1);
    let limit = window.max_lines.clamp(1, 200);
    for (idx, line) in text.lines().skip(skip).take(limit).enumerate() {
        let line_no = skip + idx + 1;
        let needed = decimal_digits_usize(line_no) + 2 + line.len() + 1;
        if out.len().saturating_add(needed) > window.max_bytes {
            out.push_str(trunc_marker);
            break;
        }
        push_usize_dec(out, line_no);
        out.push_str(": ");
        out.push_str(line);
        out.push('\n');
    }
    if out.len() == start_len
        && let Some(fallback) = empty_fallback
    {
        out.push_str(fallback);
    }
}

/// Streams the NTFS numbered text file preview (including lossy UTF-8 decoding) directly into `out`
/// using a reusable `lossy_scratch` buffer, avoiding per-line allocations.
pub fn write_ntfs_text_preview_into(
    path: &str,
    total: u64,
    raw: &[u8],
    window: TextPreviewWindow,
    lossy_scratch: &mut String,
    out: &mut String,
) {
    out.push_str("NTFS file ");
    out.push_str(path);
    out.push_str(" (");
    push_u64_dec(out, total);
    out.push_str(" B):\n");
    let bounded = TextPreviewWindow {
        max_bytes: window.max_bytes.max(512),
        ..window
    };
    if let Ok(valid) = core::str::from_utf8(raw) {
        write_numbered_text_lines_into(valid, bounded, "... [truncated]\n", None, out);
        return;
    }
    lossy_scratch.clear();
    for chunk in raw.utf8_chunks() {
        lossy_scratch.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            lossy_scratch.push('\u{FFFD}');
        }
    }
    write_numbered_text_lines_into(lossy_scratch, bounded, "... [truncated]\n", None, out);
}

// ============================================================================
// NTFS Index Node Entry Iterator
// ============================================================================

/// Borrowed directory entry decoded from an NTFS `$INDEX_ROOT` / `$INDEX_ALLOCATION` node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsIndexEntryRef<'a> {
    /// Lower 48-bit MFT record number.
    pub mft_ref: u64,
    /// NTFS filename namespace (`0`=POSIX, `1`=Win32, `2`=DOS, `3`=Win32+DOS).
    pub namespace: u8,
    /// File real size stored in the `$FILE_NAME` index key.
    pub real_size: u64,
    /// Whether the directory attribute bit (`0x1000_0000`) is set.
    pub is_dir: bool,
    /// Raw UTF-16LE filename bytes.
    pub raw_name_utf16le: &'a [u8],
}

/// Zero-allocation iterator over valid visible entries in an NTFS index node.
pub struct NtfsIndexEntryIter<'a> {
    node: &'a [u8],
    pos: usize,
    total_sz: usize,
    hide_meta: bool,
}

impl<'a> NtfsIndexEntryIter<'a> {
    /// Creates an iterator starting at the index node's entries offset, rejecting truncated headers.
    pub fn new(node: &'a [u8], hide_meta: bool) -> Self {
        if node.len() < 16 {
            return Self {
                node,
                pos: node.len(),
                total_sz: node.len(),
                hide_meta,
            };
        }
        let entries_off = le32(node, 0) as usize;
        let total_sz = (le32(node, 4) as usize).min(node.len());
        Self {
            node,
            pos: entries_off.min(total_sz),
            total_sz,
            hide_meta,
        }
    }
}

impl<'a> Iterator for NtfsIndexEntryIter<'a> {
    type Item = NtfsIndexEntryRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos + 16 <= self.total_sz {
            let e = &self.node[self.pos..self.total_sz];
            let mft_ref = le64(e, 0) & 0x0000_FFFF_FFFF_FFFF;
            let entry_len = le16(e, 8) as usize;
            let key_len = le16(e, 10) as usize;
            let flags = le32(e, 12);
            if entry_len < 16 || self.pos + entry_len > self.total_sz {
                self.pos = self.total_sz;
                return None;
            }
            if (flags & 0x02) != 0 {
                self.pos = self.total_sz;
                return None;
            }
            self.pos += entry_len;
            if key_len >= 66 && 16 + key_len <= entry_len {
                let k = &e[16..16 + key_len];
                let real_size = le64(k, 48);
                let file_flags = le32(k, 56);
                let fn_len = k[64] as usize;
                let namespace = k[65];
                if fn_len > 0 && 66 + fn_len * 2 <= k.len() {
                    let raw_name = &k[66..66 + fn_len * 2];
                    let starts_dollar = raw_name[0] == b'$' && raw_name[1] == 0;
                    let is_dot = fn_len == 1 && raw_name[0] == b'.' && raw_name[1] == 0;
                    let skip_meta = self.hide_meta && (mft_ref < 16 || starts_dollar);
                    if !is_dot && !skip_meta {
                        return Some(NtfsIndexEntryRef {
                            mft_ref,
                            namespace,
                            real_size,
                            is_dir: (file_flags & 0x1000_0000) != 0,
                            raw_name_utf16le: raw_name,
                        });
                    }
                }
            }
        }
        None
    }
}

// ============================================================================
// NVMe Identify Trimmer & SMART / Error Log / Self-Test Streaming Formatters
// ============================================================================

/// Trims an NVMe Identify Controller ASCII byte field (`serial`, `model`, `firmware`) in-place
/// without allocating, stopping safely at NUL bytes or invalid UTF-8 boundaries.
pub fn trim_nvme_ascii(raw: &[u8]) -> &str {
    let nul_end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let prefix = &raw[..nul_end];
    let valid = match core::str::from_utf8(prefix) {
        Ok(s) => s,
        Err(err) => core::str::from_utf8(&prefix[..err.valid_up_to()]).unwrap_or(""),
    };
    valid.trim()
}

fn le_u128_lo(bytes: &[u8]) -> u64 {
    if bytes.len() < 8 {
        return 0;
    }
    le64(bytes, 0)
}

/// Decoded NVMe Admin Log Page `0x02` (SMART / Health Information) metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeSmartDecoded {
    /// Critical Warning bitmask (`byte 0`).
    pub crit: u8,
    /// Composite temperature in degrees Celsius (`kelvin - 273`).
    pub temp_c: i32,
    /// Available spare percentage (`byte 3`).
    pub spare: u8,
    /// Available spare threshold percentage (`byte 4`).
    pub spare_th: u8,
    /// Percentage used / wear indicator (`byte 5`).
    pub used_pct: u8,
    /// Data units read converted to GiB (`units * 512,000 / 2^30`).
    pub read_gib: u128,
    /// Data units written converted to GiB (`units * 512,000 / 2^30`).
    pub write_gib: u128,
    /// Total power cycles (`bytes 112..128` low 64 bits).
    pub power_cycles: u64,
    /// Total power-on hours (`bytes 128..144` low 64 bits).
    pub power_hrs: u64,
    /// Unsafe shutdown count (`bytes 144..160` low 64 bits).
    pub unsafe_sd: u64,
    /// Media and data integrity errors (`bytes 160..176` low 64 bits).
    pub media_err: u64,
    /// Error information log entry count (`bytes 176..192` low 64 bits).
    pub err_logs: u64,
}

impl NvmeSmartDecoded {
    /// Parses a 512-byte (or `>= 192`-byte) NVMe SMART log page without allocating.
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 192 {
            return None;
        }
        let crit = raw[0];
        let temp_k = u16::from_le_bytes([raw[1], raw[2]]);
        let temp_c = i32::from(temp_k) - 273;
        let spare = raw[3];
        let spare_th = raw[4];
        let used_pct = raw[5];
        let read_gib = (u128::from(le_u128_lo(&raw[32..48])) * 512_000) / (1024 * 1024 * 1024);
        let write_gib = (u128::from(le_u128_lo(&raw[48..64])) * 512_000) / (1024 * 1024 * 1024);
        let power_cycles = le_u128_lo(&raw[112..128]);
        let power_hrs = le_u128_lo(&raw[128..144]);
        let unsafe_sd = le_u128_lo(&raw[144..160]);
        let media_err = le_u128_lo(&raw[160..176]);
        let err_logs = le_u128_lo(&raw[176..192]);
        Some(Self {
            crit,
            temp_c,
            spare,
            spare_th,
            used_pct,
            read_gib,
            write_gib,
            power_cycles,
            power_hrs,
            unsafe_sd,
            media_err,
            err_logs,
        })
    }
}

/// Borrowed NVMe controller health snapshot for zero-allocation report formatting.
#[derive(Clone, Copy, Debug)]
pub struct NvmeControllerHealthRef<'a> {
    /// Zero-based controller index (`nvme0`, `nvme1`, ...).
    pub index: usize,
    /// PCI `(bus, dev, func)` coordinates.
    pub pci_loc: (u8, u8, u8),
    /// Trimmed model string.
    pub model: &'a str,
    /// Trimmed firmware revision string.
    pub firmware: &'a str,
    /// Trimmed serial string.
    pub serial: &'a str,
    /// `Some((state_label, recovery_is_ready))` when admin commands could not run.
    pub unavailable_state: Option<(&'static str, bool)>,
    /// Optional 512-byte SMART log page (`LID 0x02`).
    pub smart: Option<&'a [u8; 512]>,
    /// Optional Error Information Log page (`LID 0x01`, typically 1024 bytes).
    pub error_log: Option<&'a [u8]>,
}

/// Streams the NVMe SMART & Storage Audit report directly into `out`.
pub fn write_nvme_smart_and_gpt_into(
    entries: &[NvmeControllerHealthRef<'_>],
    disk_count: usize,
    gpt: &str,
    out: &mut String,
) {
    if entries.is_empty() {
        out.push_str("no NVMe controllers present");
        return;
    }
    out.reserve(64 + entries.len().saturating_mul(256) + gpt.len());
    out.push_str("NVMe SMART & Storage Audit (");
    push_usize_dec(out, entries.len());
    out.push_str(" ctrl / ");
    push_usize_dec(out, disk_count);
    out.push_str(" ns):\n");
    for c in entries {
        if let Some((state, _)) = c.unavailable_state {
            out.push_str("  [nvme");
            push_usize_dec(out, c.index);
            out.push_str("] '");
            out.push_str(c.model);
            out.push_str("' sn='");
            out.push_str(c.serial);
            out.push_str("' state=");
            out.push_str(state);
            out.push('\n');
            continue;
        }
        out.push_str("  [nvme");
        push_usize_dec(out, c.index);
        out.push_str("] ");
        push_hex_u8_2(out, c.pci_loc.0);
        out.push(':');
        push_hex_u8_2(out, c.pci_loc.1);
        out.push('.');
        push_u64_dec(out, u64::from(c.pci_loc.2));
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("' fw='");
        out.push_str(c.firmware);
        out.push_str("' sn='");
        out.push_str(c.serial);
        out.push_str("'\n");
        if let Some(s) = c.smart.and_then(|b| NvmeSmartDecoded::parse(b)) {
            out.push_str("    SMART: crit=");
            push_hex_u64_prefixed(out, u64::from(s.crit));
            out.push_str(" temp=");
            push_i32_dec(out, s.temp_c);
            out.push_str("C spare=");
            push_u64_dec(out, u64::from(s.spare));
            out.push_str("% (thr ");
            push_u64_dec(out, u64::from(s.spare_th));
            out.push_str("%) wear=");
            push_u64_dec(out, u64::from(s.used_pct));
            out.push_str("% | read=");
            push_u128_dec(out, s.read_gib);
            out.push_str("GiB written=");
            push_u128_dec(out, s.write_gib);
            out.push_str("GiB | hrs=");
            push_u64_dec(out, s.power_hrs);
            out.push_str(" cyc=");
            push_u64_dec(out, s.power_cycles);
            out.push_str(" unsafe=");
            push_u64_dec(out, s.unsafe_sd);
            out.push_str(" media_err=");
            push_u64_dec(out, s.media_err);
            out.push_str(" err_log=");
            push_u64_dec(out, s.err_logs);
            out.push('\n');
        } else {
            out.push_str("    SMART: unavailable\n");
        }
    }
    out.push_str(gpt);
}

/// Streams one prioritized SMART triage alert line directly into `out`.
pub fn write_nvme_smart_alert_into(c: &NvmeControllerHealthRef<'_>, out: &mut String) {
    out.reserve(128 + c.model.len());
    if let Some((state, ready)) = c.unavailable_state {
        out.push_str(if ready {
            "[WARN] nvme"
        } else {
            "[CRITICAL] nvme"
        });
        push_usize_dec(out, c.index);
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("': state=");
        out.push_str(state);
        out.push_str(", no SMART log");
        return;
    }
    let Some(s) = c.smart.and_then(|b| NvmeSmartDecoded::parse(b)) else {
        out.push_str("[WARN] nvme");
        push_usize_dec(out, c.index);
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("': SMART log unavailable");
        return;
    };
    if s.crit != 0 || s.media_err > 0 || (s.spare_th > 0 && s.spare <= s.spare_th) {
        out.push_str("[CRITICAL] nvme");
        push_usize_dec(out, c.index);
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("': crit=");
        push_hex_u64_prefixed(out, u64::from(s.crit));
        out.push_str(" media_err=");
        push_u64_dec(out, s.media_err);
        out.push_str(" err_log=");
        push_u64_dec(out, s.err_logs);
        out.push_str(" spare=");
        push_u64_dec(out, u64::from(s.spare));
        out.push_str("% (thr ");
        push_u64_dec(out, u64::from(s.spare_th));
        out.push_str("%) wear=");
        push_u64_dec(out, u64::from(s.used_pct));
        out.push_str("% temp=");
        push_i32_dec(out, s.temp_c);
        out.push('C');
    } else if s.err_logs > 0 || s.temp_c >= 70 || s.used_pct >= 80 {
        out.push_str("[WARN] nvme");
        push_usize_dec(out, c.index);
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("': err_log=");
        push_u64_dec(out, s.err_logs);
        out.push_str(" wear=");
        push_u64_dec(out, u64::from(s.used_pct));
        out.push_str("% temp=");
        push_i32_dec(out, s.temp_c);
        out.push_str("C spare=");
        push_u64_dec(out, u64::from(s.spare));
        out.push('%');
    } else {
        out.push_str("[OK] nvme");
        push_usize_dec(out, c.index);
        out.push_str(" '");
        out.push_str(c.model);
        out.push_str("': healthy (temp=");
        push_i32_dec(out, s.temp_c);
        out.push_str("C spare=");
        push_u64_dec(out, u64::from(s.spare));
        out.push_str("% wear=");
        push_u64_dec(out, u64::from(s.used_pct));
        out.push_str("% media_err=0)");
    }
}

/// Streams decoded NVMe Error Information Log entries (`LID 0x01`, 64 B each, up to 16 slots) into `out`.
pub fn write_nvme_error_log_entries_into(raw: &[u8], out: &mut String) {
    let slots = (raw.len() / 64).min(16);
    let mut shown = 0usize;
    for idx in 0..slots {
        let e = &raw[idx * 64..(idx + 1) * 64];
        let err_cnt = le_u128_lo(&e[0..8]);
        if err_cnt == 0 {
            continue;
        }
        let sqid = le16(e, 8);
        let cmdid = le16(e, 10);
        let status = le16(e, 12) >> 1;
        let sc = (status & 0xFF) as u8;
        let sct = (status >> 8) & 0x7;
        let param_loc = le16(e, 14);
        let lba = le_u128_lo(&e[16..24]);
        let nsid = le32(e, 24);
        out.push_str("    #");
        push_usize_dec(out, idx);
        out.push_str(" cnt=");
        push_u64_dec(out, err_cnt);
        out.push_str(" ns=");
        push_u64_dec(out, u64::from(nsid));
        out.push_str(" lba=");
        push_hex_u64_prefixed(out, lba);
        out.push_str(" (");
        push_u64_dec(out, lba);
        out.push_str(") sct=");
        push_u64_dec(out, u64::from(sct));
        out.push_str(" sc=");
        push_hex_u8_04_prefixed(out, sc);
        out.push_str(" sq=");
        push_u64_dec(out, u64::from(sqid));
        out.push_str(" cid=");
        push_u64_dec(out, u64::from(cmdid));
        out.push_str(" loc=");
        push_hex_u64_prefixed(out, u64::from(param_loc));
        out.push('\n');
        shown += 1;
    }
    if shown == 0 {
        out.push_str("    0 logged error entries\n");
    }
}

/// Streams the full NVMe Error Information Log (`LID 0x01`) report across controllers into `out`.
pub fn write_nvme_error_log_into(entries: &[NvmeControllerHealthRef<'_>], out: &mut String) {
    if entries.is_empty() {
        out.push_str("no NVMe controllers present");
        return;
    }
    out.reserve(64 + entries.len().saturating_mul(128));
    out.push_str("NVMe Error Information Log (Admin Log Page 0x01):\n");
    for c in entries {
        if c.unavailable_state.is_some() {
            continue;
        }
        out.push_str("  [nvme");
        push_usize_dec(out, c.index);
        out.push_str("] '");
        out.push_str(c.model);
        out.push_str("':\n");
        let Some(raw) = c.error_log else {
            out.push_str("    error log page 0x01 unavailable\n");
            continue;
        };
        write_nvme_error_log_entries_into(raw, out);
    }
}

/// Streams decoded NVMe Device Self-Test Log (`LID 0x06`, 564 bytes) lines directly into `out`.
pub fn write_nvme_self_test_log_body_into(raw: &[u8], out: &mut String) {
    if raw.len() < 4 {
        out.push_str("    self-test log page 0x06 unsupported or unavailable\n");
        return;
    }
    out.reserve(160);
    let cur_op = raw[0] & 0x0F;
    let cur_pct = raw[1] & 0x7F;
    let op_s = match cur_op {
        0 => "idle",
        1 => "short-running",
        2 => "extended-running",
        _ => "other",
    };
    out.push_str("    current: ");
    out.push_str(op_s);
    out.push_str(" (");
    push_u64_dec(out, u64::from(cur_pct));
    out.push_str("%)\n");
    let max_recs = ((raw.len() - 4) / 28).min(8);
    let mut recs = 0usize;
    for r in 0..max_recs {
        let off = 4 + r * 28;
        let st = raw[off];
        let res = st & 0x0F;
        if res == 0x0F {
            continue;
        }
        let code = (st >> 4) & 0x0F;
        let seg = raw[off + 1];
        let valid = raw[off + 2];
        let poh = le_u128_lo(&raw[off + 4..off + 12]);
        let flba = le_u128_lo(&raw[off + 16..off + 24]);
        let res_s = match res {
            0 => "PASS",
            1 => "ABORTED",
            2 => "ABORTED-RESET",
            3 => "ABORTED-NS-REMOVED",
            4 => "FAIL-UNKNOWN-SEG",
            5 => "FAIL-KNOWN-SEG",
            6 => "FAIL-ABORT-OTHER",
            7 => "FAIL-SEGMENT",
            _ => "OTHER",
        };
        let type_s = match code {
            1 => "short",
            2 => "extended",
            _ => "vendor",
        };
        out.push_str("    rec#");
        push_usize_dec(out, r);
        out.push_str(": type=");
        out.push_str(type_s);
        out.push_str(" result=");
        out.push_str(res_s);
        out.push_str(" seg=");
        push_u64_dec(out, u64::from(seg));
        out.push_str(" poh=");
        push_u64_dec(out, poh);
        out.push('h');
        if (valid & 0x02) != 0 {
            out.push_str(" fail_lba=");
            push_hex_u64_prefixed(out, flba);
        }
        out.push('\n');
        recs += 1;
    }
    if recs == 0 {
        out.push_str("    no completed self-test records yet\n");
    }
}

// ============================================================================
// Desktop Disk Look & Disk Space Message Streamers
// ============================================================================

/// Streams `"Found <n> program(s)"` directly into `out` without an intermediate `counted` `String`.
pub fn write_found_programs_toast_into(programs: usize, out: &mut String) {
    let unit = if programs == 1 { "program" } else { "programs" };
    out.reserve(32);
    out.push_str("Found ");
    push_usize_dec(out, programs);
    out.push(' ');
    out.push_str(unit);
}

/// Appends a human-readable disk size (`"<n> MB"`, `"<n> GB"`, or `"<n>.<d> GB"`) directly into
/// `out` without clearing `out` or invoking `core::fmt`.
pub fn write_size_human_into(bytes: u64, out: &mut String) {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        let tenths = bytes.saturating_mul(10).div_ceil(GIB);
        let whole = tenths / 10;
        let frac = tenths % 10;
        push_u64_dec(out, whole);
        if frac != 0 {
            out.push('.');
            push_u64_dec(out, frac);
        }
        out.push_str(" GB");
    } else {
        let mib = bytes.div_ceil(MIB).max(1);
        push_u64_dec(out, mib);
        out.push_str(" MB");
    }
}

/// Streams `"{disk} has <human_size> left. Programs cannot save on a full disk."` into `out`.
pub fn write_disk_low_space_message_into(disk: &str, free_bytes: u64, out: &mut String) {
    out.reserve(disk.len() + 64);
    out.push_str(disk);
    out.push_str(" has ");
    write_size_human_into(free_bytes, out);
    out.push_str(" left. Programs cannot save on a full disk.");
}

/// Streams `"{disk} is full. Delete files or empty the trash."` into `out`.
pub fn write_disk_full_message_into(disk: &str, out: &mut String) {
    out.push_str(disk);
    out.push_str(" is full. Delete files or empty the trash.");
}
