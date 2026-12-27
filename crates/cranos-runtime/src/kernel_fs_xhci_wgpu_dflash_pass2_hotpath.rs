#![forbid(unsafe_code)]
//! Zero-allocation Pass-2 stack-buffer and reusable-scratch helpers for bare-metal `ext4`, `ntfs`,
//! `xhci`, `wgpu_host`, and `nvgpu_dflash2` hot paths (`#![no_std]` + `alloc`).
//!
//! All serializers expose both prefix-preserving `append_*_into` (safe for embedding inside larger
//! JSON/text objects) and clearing `write_*_into` for standalone reusable buffers.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::compositor::{PixelRect, SurfaceCompositePlan, SurfaceDamageTracker};
use crate::fs_hotpath::EXT4_EXT_MAGIC;
use crate::vr_host_hotpath::contains_ascii_ignore_case;

/// Maximum DFlash2 drafter transformer layers stored inline in cache-resident offset tables.
pub const DFLASH_MAX_LAYERS: usize = 16;

/// Maximum DMA QMD patch entries batched inline per DFlash2 `inject()` or `draft()` step.
pub const DFLASH_MAX_PATCH_COPIES: usize = 40;

/// Required number of target hidden-state tap layers for DFlash2 speculative decoding.
pub const DFLASH_TARGET_TAPS: usize = 5;

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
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

/// Stack-inline byte bounce buffer for `<= STACK` byte requests, transparently falling back to
/// heap `Vec<u8>` only when `len > STACK`.
pub enum StackOrHeapBuf<const STACK: usize> {
    /// Fixed-size stack buffer with active prefix `0..len`.
    Stack { buf: [u8; STACK], len: usize },
    /// Heap fallback for oversized block/record sizes (`> STACK`).
    Heap(Vec<u8>),
}

impl<const STACK: usize> StackOrHeapBuf<STACK> {
    /// Creates a zeroed buffer of `len` bytes without heap allocation when `len <= STACK`.
    #[inline]
    pub fn new(len: usize) -> Self {
        if len <= STACK {
            Self::Stack {
                buf: [0u8; STACK],
                len,
            }
        } else {
            Self::Heap(vec![0u8; len])
        }
    }

    /// Resizes the active window to `new_len`, avoiding heap allocation when `new_len <= STACK`
    /// and reusing existing heap capacity when already heap-backed.
    #[inline]
    pub fn resize_zeroed(&mut self, new_len: usize) {
        match self {
            Self::Stack { buf, len } => {
                if new_len <= STACK {
                    if new_len > *len {
                        buf[*len..new_len].fill(0);
                    }
                    *len = new_len;
                } else {
                    let mut v = vec![0u8; new_len];
                    v[..*len].copy_from_slice(&buf[..*len]);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => {
                v.resize(new_len, 0);
            }
        }
    }

    /// Returns the active byte slice (`0..len`).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    /// Returns the mutable active byte slice (`0..len`).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    /// Active length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Stack { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    /// Returns `true` when active length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when backed by inline stack storage (zero heap allocations).
    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self, Self::Stack { .. })
    }
}

/// Computes checked ext4 `(bgdt_desc_offset, inode_offset_within_table)` for `ino`.
#[inline]
pub fn ext4_inode_table_offsets(
    ino: u32,
    inodes_per_group: u32,
    block_size: u64,
    desc_size: u16,
    inode_size: u16,
) -> Option<(u64, u64)> {
    if ino == 0 || inodes_per_group == 0 || block_size == 0 || desc_size < 32 || inode_size == 0 {
        return None;
    }
    let group = (ino - 1) / inodes_per_group;
    let index = (ino - 1) % inodes_per_group;
    let bgdt_block = if block_size == 1024 { 2u64 } else { 1u64 };
    let desc_base = bgdt_block.checked_mul(block_size)?;
    let desc_off = desc_base.checked_add(u64::from(group).checked_mul(u64::from(desc_size))?)?;
    let ino_in_table = u64::from(index).checked_mul(u64::from(inode_size))?;
    Some((desc_off, ino_in_table))
}

/// Parses the 32-bit or 64-bit `bg_inode_table` starting block number from a BGDT descriptor slice.
#[inline]
pub fn ext4_parse_bgdt_inode_table_blk(desc: &[u8], is_64bit: bool, desc_size: u16) -> Option<u64> {
    if desc.len() < 12 {
        return None;
    }
    let mut blk = u64::from(le32(desc, 8));
    if is_64bit && desc_size >= 64 {
        if desc.len() < 44 {
            return None;
        }
        blk |= u64::from(le32(desc, 40)) << 32;
    }
    Some(blk)
}

/// Validated physical copy span for one leaf extent in a depth-0 nested container ext4 inode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext4NestedExtentCopy {
    pub phys_byte_off: u64,
    pub dst_start: usize,
    pub copy_len: usize,
}

/// Validates and decodes depth-0 leaf extent `idx` from a 60-byte `i_block` slice fail-closed.
/// Returns `Ok(None)` when the extent is unwritten (`raw_len > 32768`), zero-length, or past
/// `total`, and `Err` when the extent header is invalid or non-leaf (`depth != 0`).
pub fn ext4_nested_leaf_extent(
    node: &[u8],
    idx: usize,
    block_size: u64,
    total: usize,
) -> Result<Option<Ext4NestedExtentCopy>, &'static str> {
    if node.len() < 12 || block_size == 0 {
        return Err("truncated ext4 nested extent header");
    }
    if le16(node, 0) != EXT4_EXT_MAGIC || le16(node, 6) != 0 {
        return Err("invalid ext4 nested extent header");
    }
    let entries = usize::from(le16(node, 2)).min(4);
    if idx >= entries {
        return Ok(None);
    }
    let off = 12 + idx * 12;
    if off + 12 > node.len() {
        return Err("truncated ext4 nested extent entry");
    }
    let ee_block = u64::from(le32(node, off));
    let raw_len = le16(node, off + 4);
    if raw_len == 0 || raw_len > 32768 {
        return Ok(None);
    }
    let ee_len = u64::from(raw_len);
    let phys_blk = u64::from(le32(node, off + 8)) | (u64::from(le16(node, off + 6)) << 32);
    let dst_u64 = ee_block
        .checked_mul(block_size)
        .ok_or("ext4 nested logical offset overflow")?;
    let Ok(dst_start) = usize::try_from(dst_u64) else {
        return Ok(None);
    };
    if dst_start >= total {
        return Ok(None);
    }
    let ext_bytes = ee_len
        .checked_mul(block_size)
        .ok_or("ext4 nested extent length overflow")?;
    let copy_len = usize::try_from(ext_bytes)
        .unwrap_or(usize::MAX)
        .min(total - dst_start);
    let phys_byte_off = phys_blk
        .checked_mul(block_size)
        .ok_or("ext4 nested physical offset overflow")?;
    Ok(Some(Ext4NestedExtentCopy {
        phys_byte_off,
        dst_start,
        copy_len,
    }))
}

/// Returns `true` when the first 512 bytes of `data` contain a NUL byte (binary file marker).
#[inline]
pub fn ext4_should_skip_binary_sample(data: &[u8]) -> bool {
    let sample_len = data.len().min(512);
    data[..sample_len].contains(&0)
}

/// Computes the checked byte offset of NTFS MFT record `rec_num` within `$MFT`.
#[inline]
pub fn ntfs_checked_mft_record_offset(rec_num: u64, mft_record_size: usize) -> Option<u64> {
    if mft_record_size < 512 || !mft_record_size.is_power_of_two() || mft_record_size > 65_536 {
        return None;
    }
    rec_num.checked_mul(mft_record_size as u64)
}

/// Computes the checked physical disk byte offset for an NTFS non-resident data run slice.
#[inline]
pub fn ntfs_checked_run_disk_offset(
    part_byte_start: u64,
    lcn: u64,
    cluster_size: u64,
    in_run_off: u64,
) -> Option<u64> {
    if cluster_size < 512 || !cluster_size.is_power_of_two() {
        return None;
    }
    part_byte_start
        .checked_add(lcn.checked_mul(cluster_size)?)?
        .checked_add(in_run_off)
}

/// Computes clamped `(start, end)` bounds when slicing a resident NTFS `$DATA` attribute.
#[inline]
pub fn ntfs_resident_slice_bounds(res_len: usize, offset: u64, max_len: usize) -> (usize, usize) {
    let start = usize::try_from(offset).unwrap_or(usize::MAX).min(res_len);
    let end = start.saturating_add(max_len).min(res_len);
    (start, end)
}

/// Looks up an existing `(mft_ref, namespace)` slot in parallel NTFS directory deduplication keys.
#[inline]
pub fn ntfs_dedup_find_slot(keys: &[(u64, u8)], mft_ref: u64) -> Option<usize> {
    keys.iter().position(|&(r, _)| r == mft_ref)
}

/// Validated USB Device descriptor (`bDescriptorType == 1`) header fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciDeviceDescHeader {
    pub bcd_usb: u16,
    pub dev_class: u8,
    pub dev_subclass: u8,
    pub dev_proto: u8,
    pub vendor: u16,
    pub product: u16,
    pub serial_str_idx: u8,
}

/// Parses a USB Device descriptor fail-closed with zero heap allocations.
#[inline]
pub fn parse_usb_device_descriptor(raw: &[u8]) -> Option<XhciDeviceDescHeader> {
    if raw.len() < 14 || raw[0] < 14 || raw[1] != 1 {
        return None;
    }
    let serial_str_idx = if raw[0] >= 17 && raw.len() >= 17 {
        raw[16]
    } else {
        0
    };
    Some(XhciDeviceDescHeader {
        bcd_usb: le16(raw, 2),
        dev_class: raw[4],
        dev_subclass: raw[5],
        dev_proto: raw[6],
        vendor: le16(raw, 8),
        product: le16(raw, 10),
        serial_str_idx,
    })
}

/// Validated USB Configuration descriptor header (`bDescriptorType == 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciConfigHeader {
    pub raw_total_len: usize,
    pub fetch_len: u16,
    pub cfg_val: u8,
}

/// Parses a 9-byte USB Configuration descriptor header fail-closed with zero heap allocations.
#[inline]
pub fn parse_usb_config_header(raw: &[u8], max_config_bytes: usize) -> Option<XhciConfigHeader> {
    if raw.len() < 9 || max_config_bytes < 9 {
        return None;
    }
    let raw_total_len = usize::from(le16(raw, 2));
    if raw_total_len < 9 {
        return None;
    }
    let fetch_len = raw_total_len.min(max_config_bytes).min(u16::MAX as usize) as u16;
    Some(XhciConfigHeader {
        raw_total_len,
        fetch_len,
        cfg_val: raw[5],
    })
}

/// Validated USB 2.0/3.0 Hub descriptor parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciHubDescriptor {
    pub num_ports: u8,
    pub ttt: u32,
    pub pwr_on_us: u64,
}

/// Parses a USB Hub descriptor (`0x29` USB2 / `0x2A` USB3) fail-closed with zero heap allocations.
#[inline]
pub fn parse_usb_hub_descriptor(raw: &[u8], speed: u32) -> Option<XhciHubDescriptor> {
    if raw.len() < 7 || raw[0] < 7 || (raw[1] != 0x29 && raw[1] != 0x2A) {
        return None;
    }
    let num_ports = raw[2].min(15);
    if num_ports == 0 {
        return None;
    }
    let chars = le16(raw, 3);
    let ttt = if speed == 3 {
        u32::from((chars >> 5) & 0x3)
    } else {
        0
    };
    let pwr_on_us = (u64::from(raw[5]) * 2_000).clamp(20_000, 200_000);
    Some(XhciHubDescriptor {
        num_ports,
        ttt,
        pwr_on_us,
    })
}

/// One validated USB configuration sub-descriptor yielded by [`XhciConfigDescriptorIter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciConfigDesc<'a> {
    pub dtype: u8,
    pub raw: &'a [u8],
}

/// Zero-allocation fail-closed iterator over USB configuration sub-descriptors.
#[derive(Clone, Copy, Debug)]
pub struct XhciConfigDescriptorIter<'a> {
    cfg: &'a [u8],
    pos: usize,
}

impl<'a> XhciConfigDescriptorIter<'a> {
    /// Creates an iterator starting at byte 0 of `cfg`.
    #[inline]
    pub const fn new(cfg: &'a [u8]) -> Self {
        Self { cfg, pos: 0 }
    }
}

impl<'a> Iterator for XhciConfigDescriptorIter<'a> {
    type Item = XhciConfigDesc<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos + 2 > self.cfg.len() {
            return None;
        }
        let len = usize::from(self.cfg[self.pos]);
        if len < 2 || self.pos + len > self.cfg.len() {
            self.pos = self.cfg.len();
            return None;
        }
        let raw = &self.cfg[self.pos..self.pos + len];
        let dtype = raw[1];
        self.pos += len;
        Some(XhciConfigDesc { dtype, raw })
    }
}

/// Fixed-capacity stack-inline vector for non-`Copy` xHCI USB descriptors and detached slots
/// (zero heap allocations up to `CAP` items).
pub struct XhciInlineVec<T, const CAP: usize> {
    slots: [Option<T>; CAP],
    len: usize,
}

impl<T, const CAP: usize> Default for XhciInlineVec<T, CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> XhciInlineVec<T, CAP> {
    /// Creates an empty inline vector with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; CAP],
            len: 0,
        }
    }

    /// Number of stored items.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero items are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends `value` inline, returning `Err(value)` if `len == CAP`.
    #[inline]
    pub fn push(&mut self, value: T) -> Result<(), T> {
        if self.len >= CAP {
            return Err(value);
        }
        self.slots[self.len] = Some(value);
        self.len += 1;
        Ok(())
    }

    /// Retains only elements satisfying `pred`, compacting in place with zero heap allocation.
    pub fn retain(&mut self, mut pred: impl FnMut(&T) -> bool) {
        let mut write = 0usize;
        for read in 0..self.len {
            let keep = self.slots[read].as_ref().is_some_and(&mut pred);
            if keep {
                if write != read {
                    self.slots[write] = self.slots[read].take();
                }
                write += 1;
            } else {
                self.slots[read] = None;
            }
        }
        self.len = write;
    }

    /// Iterates over references to stored items in insertion order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots[..self.len].iter().filter_map(Option::as_ref)
    }
}

/// Owning iterator for [`XhciInlineVec`].
pub struct XhciInlineIntoIter<T, const CAP: usize> {
    slots: [Option<T>; CAP],
    pos: usize,
    len: usize,
}

impl<T, const CAP: usize> Iterator for XhciInlineIntoIter<T, CAP> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.pos < self.len {
            let idx = self.pos;
            self.pos += 1;
            if let Some(item) = self.slots[idx].take() {
                return Some(item);
            }
        }
        None
    }
}

impl<T, const CAP: usize> IntoIterator for XhciInlineVec<T, CAP> {
    type Item = T;
    type IntoIter = XhciInlineIntoIter<T, CAP>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        XhciInlineIntoIter {
            slots: self.slots,
            pos: 0,
            len: self.len,
        }
    }
}

/// Zero-allocation wrapper populating a caller-owned `SurfaceCompositePlan` for `back_slot`.
#[inline]
pub fn wgpu_host_plan_slot_zero_alloc(
    tracker: &SurfaceDamageTracker,
    back_slot: usize,
    expand_transparent: bool,
    plan: &mut SurfaceCompositePlan,
) -> bool {
    tracker.plan_slot_into(back_slot, expand_transparent, plan)
}

/// Binary-searches sorted window surface IDs for `target_id` with zero heap allocations.
#[inline]
pub fn wgpu_host_lookup_window_slot(sorted_ids: &[u64], target_id: u64) -> Option<usize> {
    sorted_ids.binary_search(&target_id).ok()
}

/// Snapshot of `CranposeWgpuHost` compositing counters for prefix-safe JSON serialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuCompositeStatsSnapshot {
    pub gpu_composites: u64,
    pub cpu_composites: u64,
    pub layers_composited: u64,
    pub damaged_px: u64,
    pub zero_damage_skips: u64,
    pub last_damage: Option<PixelRect>,
}

impl WgpuCompositeStatsSnapshot {
    /// Appends the nested compositing stats JSON object into `out`, preserving any existing prefix.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"gpu_composites\":");
        push_u64_dec(out, self.gpu_composites);
        out.push_str(",\"cpu_composites\":");
        push_u64_dec(out, self.cpu_composites);
        out.push_str(",\"layers_composited\":");
        push_u64_dec(out, self.layers_composited);
        out.push_str(",\"damaged_px\":");
        push_u64_dec(out, self.damaged_px);
        out.push_str(",\"zero_damage_skips\":");
        push_u64_dec(out, self.zero_damage_skips);
        out.push_str(",\"last_damage\":");
        match self.last_damage {
            Some(r) => {
                out.push_str("{\"x\":");
                push_u64_dec(out, u64::from(r.x));
                out.push_str(",\"y\":");
                push_u64_dec(out, u64::from(r.y));
                out.push_str(",\"w\":");
                push_u64_dec(out, u64::from(r.width));
                out.push_str(",\"h\":");
                push_u64_dec(out, u64::from(r.height));
                out.push('}');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Writes the compositing stats JSON object into `out`, clearing `out` first.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }
}

/// Appends a `wgpu_host` status JSON envelope embedding `stats` via `stats.append_json_into(out)`,
/// preserving any existing prefix in `out`.
pub fn append_wgpu_host_status_json_into(
    gpu_active: bool,
    window_count: usize,
    stats: &WgpuCompositeStatsSnapshot,
    out: &mut String,
) {
    out.push_str("{\"gpu_active\":");
    out.push_str(if gpu_active { "true" } else { "false" });
    out.push_str(",\"windows\":");
    push_u64_dec(out, window_count as u64);
    out.push_str(",\"stats\":");
    stats.append_json_into(out);
    out.push('}');
}

/// Writes a `wgpu_host` status JSON envelope into `out`, clearing `out` first.
pub fn write_wgpu_host_status_json_into(
    gpu_active: bool,
    window_count: usize,
    stats: &WgpuCompositeStatsSnapshot,
    out: &mut String,
) {
    out.clear();
    append_wgpu_host_status_json_into(gpu_active, window_count, stats, out);
}

/// Cache-resident inline list of per-layer QMD parameter byte offsets for DFlash2 graph patching
/// (zero heap allocations and zero pointer chasing on `inject()` / `draft()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashOffsetList {
    offs: [usize; DFLASH_MAX_LAYERS],
    len: u8,
}

impl Default for DflashOffsetList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DflashOffsetList {
    /// Creates an empty inline offset list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            offs: [0; DFLASH_MAX_LAYERS],
            len: 0,
        }
    }

    /// Resets the active count to zero without touching backing memory.
    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends one QMD byte offset, returning `false` if already at [`DFLASH_MAX_LAYERS`].
    #[inline]
    pub const fn push(&mut self, off: usize) -> bool {
        let idx = self.len as usize;
        if idx >= DFLASH_MAX_LAYERS {
            return false;
        }
        self.offs[idx] = off;
        self.len += 1;
        true
    }

    /// Returns the active offset slice.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.offs[..self.len as usize]
    }

    /// Number of stored offsets.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when zero offsets are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Cache-resident inline batch of `(vram_dst, sys_src, byte_len)` DMA copy descriptors for
/// DFlash2 QMD graph patching (zero heap allocations on `inject()` / `draft()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashPatchBatch {
    copies: [(u64, u64, usize); DFLASH_MAX_PATCH_COPIES],
    len: u8,
}

impl Default for DflashPatchBatch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DflashPatchBatch {
    /// Creates an empty inline DMA patch batch.
    #[inline]
    pub const fn new() -> Self {
        Self {
            copies: [(0, 0, 0); DFLASH_MAX_PATCH_COPIES],
            len: 0,
        }
    }

    /// Resets the batch length to zero.
    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends one `(dst_va, src_va, len)` DMA copy entry, returning `false` if full.
    #[inline]
    pub const fn push(&mut self, dst: u64, src: u64, len: usize) -> bool {
        let idx = self.len as usize;
        if idx >= DFLASH_MAX_PATCH_COPIES {
            return false;
        }
        self.copies[idx] = (dst, src, len);
        self.len += 1;
        true
    }

    /// Returns the active slice of DMA copy descriptors.
    #[inline]
    pub fn as_slice(&self) -> &[(u64, u64, usize)] {
        &self.copies[..self.len as usize]
    }

    /// Number of queued DMA copy descriptors.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when zero copy descriptors are queued.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Validates and copies the fixed 5 DFlash2 target tap layer indices into an inline array.
#[inline]
pub fn dflash2_validate_target_layers(layers: &[usize]) -> Option<[usize; DFLASH_TARGET_TAPS]> {
    if layers.len() != DFLASH_TARGET_TAPS {
        return None;
    }
    Some([layers[0], layers[1], layers[2], layers[3], layers[4]])
}

/// Selects the preferred Qwen4 DFlash2 companion drafter index from discovered filenames
/// (preferring `"qwen4"` + `"dflash"` case-insensitively, else falling back to index `0`).
pub fn dflash2_pick_drafter_index<'a>(filenames: impl Iterator<Item = &'a str>) -> Option<usize> {
    let mut first_idx = None;
    for (idx, name) in filenames.enumerate() {
        if first_idx.is_none() {
            first_idx = Some(idx);
        }
        if contains_ascii_ignore_case(name, "qwen4") && contains_ascii_ignore_case(name, "dflash") {
            return Some(idx);
        }
    }
    first_idx
}

/// Telemetry counters for DFlash2 speculative decoding JSON diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dflash2GraphTelemetry {
    pub inject_ns: u64,
    pub draft_ns: u64,
    pub draft_calls: u64,
    pub kv_len: usize,
    pub win_cap: usize,
    pub vram_mib: u64,
    pub is_q4: bool,
}

impl Dflash2GraphTelemetry {
    /// Appends the DFlash2 telemetry JSON object into `out`, preserving any existing prefix.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"inject_ns\":");
        push_u64_dec(out, self.inject_ns);
        out.push_str(",\"draft_ns\":");
        push_u64_dec(out, self.draft_ns);
        out.push_str(",\"draft_calls\":");
        push_u64_dec(out, self.draft_calls);
        out.push_str(",\"kv_len\":");
        push_u64_dec(out, self.kv_len as u64);
        out.push_str(",\"win_cap\":");
        push_u64_dec(out, self.win_cap as u64);
        out.push_str(",\"vram_mib\":");
        push_u64_dec(out, self.vram_mib);
        out.push_str(",\"quant\":\"");
        out.push_str(if self.is_q4 { "Q4_0" } else { "Q8_0" });
        out.push_str("\"}");
    }

    /// Writes the DFlash2 telemetry JSON object into `out`, clearing `out` first.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }
}
