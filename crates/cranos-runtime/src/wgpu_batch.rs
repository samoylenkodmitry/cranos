//! Zero-allocation render-pass state tracking, Turing `0xC597` TIC/TSC/SSBO batch planning,
//! constant-buffer deduplication, semantic WGSL override key formatting, SPIR-V word encoding,
//! and compositor surface staging/readback helpers.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::ops::Range;

/// Inline dynamic-offset capacity before falling back to heap storage.
pub const MAX_INLINE_DYN_OFFSETS: usize = 8;

/// Number of bind-group slots tracked by [`RenderPassStateTracker`].
pub const MAX_BIND_GROUPS: usize = 4;

/// Number of vertex-buffer slots tracked by [`RenderPassStateTracker`].
pub const MAX_VERTEX_SLOTS: usize = 16;

/// Number of Turing `TIC`/`TSC` descriptor slots in the per-pass scratch pool.
pub const TEX_POOL_SLOTS: usize = 64;

/// Byte size of one Turing `TIC` v2 or `TSC` hardware descriptor.
pub const TEX_DESC_BYTES: usize = 32;

/// Total byte size of one 64-slot Turing `TIC` or `TSC` pool (`2048` bytes).
pub const TEX_POOL_BYTES: usize = TEX_POOL_SLOTS * TEX_DESC_BYTES;

/// Number of `cbuf[15]` SSBO descriptor entries (`4` bind groups × `8` bindings).
pub const SSBO_SLOTS: usize = 32;

/// Byte size of one SSBO `(gpu_va: u64, size: u32, pad: u32)` entry.
pub const SSBO_ENTRY_BYTES: usize = 16;

/// Byte size of one complete `cbuf[15]` SSBO descriptor snapshot (`512` bytes).
pub const SSBO_SNAP_BYTES: usize = SSBO_SLOTS * SSBO_ENTRY_BYTES;

/// Maximum SSBO snapshots uploaded inside a single pushbuffer batch.
pub const MAX_SSBO_SNAPS: usize = 24;

/// Compact sentinel in `PassBatchScratch` meaning a command binds no SSBO snapshot.
pub const NO_SSBO_SNAP: u8 = u8::MAX;

/// Number of hardware constant-buffer slots per shader stage (`0..16`).
pub const MAX_CBUF_SLOTS: usize = 16;

/// Maximum command-slot capacity retained when recycling a [`PassBatchScratch`].
pub const MAX_PASS_BATCH_CMD_CAP: usize = 4096;

/// Upper retention cap (`16 MiB`) for transient pitched staging or capture scratch buffers.
pub const MAX_SCRATCH_RETAIN_BYTES: usize = 16 * 1024 * 1024;

/// Inline-first dynamic uniform/storage offset list avoiding heap allocations for `<= 8` offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynOffsets {
    /// Stack-stored offsets for the common `<= MAX_INLINE_DYN_OFFSETS` case.
    Inline {
        len: u8,
        data: [u32; MAX_INLINE_DYN_OFFSETS],
    },
    /// Heap fallback when a bind group carries more than [`MAX_INLINE_DYN_OFFSETS`] dynamic offsets.
    Heap(Vec<u32>),
}

impl DynOffsets {
    /// Captures `offsets` inline when `offsets.len() <= MAX_INLINE_DYN_OFFSETS`, else on the heap.
    #[inline]
    pub fn from_slice(offsets: &[u32]) -> Self {
        if offsets.len() <= MAX_INLINE_DYN_OFFSETS {
            let mut data = [0u32; MAX_INLINE_DYN_OFFSETS];
            data[..offsets.len()].copy_from_slice(offsets);
            Self::Inline {
                len: offsets.len() as u8,
                data,
            }
        } else {
            Self::Heap(offsets.to_vec())
        }
    }

    /// Views the stored dynamic offsets as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, data } => &data[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    /// Returns `true` when the stored offsets equal `offsets` element-for-element.
    #[inline]
    pub fn eq_slice(&self, offsets: &[u32]) -> bool {
        self.as_slice() == offsets
    }

    /// Returns the number of stored offsets.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when no dynamic offsets are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Resolves one buffer binding's `(gpu_va, byte_size)` applying the next dynamic offset if enabled.
#[inline]
pub fn resolve_buffer_binding(
    va: u64,
    buf_end: u64,
    size: u32,
    explicit_size: bool,
    dynamic_offset: bool,
    offsets: &[u32],
    cursor: &mut usize,
) -> (u64, u32) {
    if dynamic_offset && let Some(&dyn_off) = offsets.get(*cursor) {
        *cursor += 1;
        let shifted = va.wrapping_add(u64::from(dyn_off));
        let avail = buf_end.saturating_sub(shifted).min(u64::from(u32::MAX)) as u32;
        let resolved_size = if explicit_size {
            size.min(avail)
        } else {
            avail
        };
        (shifted, resolved_size)
    } else {
        (va, size)
    }
}

/// Redundant state-command deduplicator for a single recorded render pass.
///
/// Tracks the currently bound pipeline, 4 bind groups (with dynamic offsets), 16 vertex-buffer
/// slots, index buffer, scissor rectangle, and viewport using purely inline storage so steady-state
/// render-pass recording allocates zero heap memory.
#[derive(Clone, Debug, Default)]
pub struct RenderPassStateTracker {
    last_pipeline: Option<usize>,
    last_groups: [Option<(usize, DynOffsets)>; MAX_BIND_GROUPS],
    last_vbs: [Option<(u64, u32)>; MAX_VERTEX_SLOTS],
    last_ib: Option<(u64, u32, bool)>,
    last_scissor: Option<(u32, u32, u32, u32)>,
    last_viewport: Option<[u32; 6]>,
}

impl RenderPassStateTracker {
    /// Creates an empty state tracker with all bindings unset.
    #[inline]
    pub const fn new() -> Self {
        Self {
            last_pipeline: None,
            last_groups: [const { None }; MAX_BIND_GROUPS],
            last_vbs: [None; MAX_VERTEX_SLOTS],
            last_ib: None,
            last_scissor: None,
            last_viewport: None,
        }
    }

    /// Resets all tracked bindings so the tracker can be reused for a new render pass.
    #[inline]
    pub fn reset(&mut self) {
        self.last_pipeline = None;
        self.last_groups = [const { None }; MAX_BIND_GROUPS];
        self.last_vbs = [None; MAX_VERTEX_SLOTS];
        self.last_ib = None;
        self.last_scissor = None;
        self.last_viewport = None;
    }

    /// Returns `true` when `pipeline_key` differs from the currently active pipeline.
    #[inline]
    pub fn update_pipeline(&mut self, pipeline_key: usize) -> bool {
        if self.last_pipeline == Some(pipeline_key) {
            return false;
        }
        self.last_pipeline = Some(pipeline_key);
        true
    }

    /// Returns `Some(offsets)` when bind group `group` changed and must be recorded, or `None`
    /// when both handle identity and dynamic offsets are unchanged.
    #[inline]
    pub fn update_bind_group(
        &mut self,
        group: u32,
        group_key: usize,
        offsets: &[u32],
    ) -> Option<DynOffsets> {
        if let Some(slot) = self.last_groups.get_mut(group as usize) {
            if slot.as_ref().is_some_and(|(prev_key, prev_offs)| {
                *prev_key == group_key && prev_offs.eq_slice(offsets)
            }) {
                return None;
            }
            let dyn_offsets = DynOffsets::from_slice(offsets);
            *slot = Some((group_key, dyn_offsets.clone()));
            Some(dyn_offsets)
        } else {
            Some(DynOffsets::from_slice(offsets))
        }
    }

    /// Returns `true` when vertex-buffer binding `(va, size)` for `slot` changed.
    #[inline]
    pub fn update_vertex_buffer(&mut self, slot: u32, va: u64, size: u32) -> bool {
        let next = (va, size);
        if let Some(entry) = self.last_vbs.get_mut(slot as usize) {
            if *entry == Some(next) {
                return false;
            }
            *entry = Some(next);
        }
        true
    }

    /// Returns `true` when index-buffer binding `(va, size, is_u32)` changed.
    #[inline]
    pub fn update_index_buffer(&mut self, va: u64, size: u32, is_u32: bool) -> bool {
        let next = (va, size, is_u32);
        if self.last_ib == Some(next) {
            return false;
        }
        self.last_ib = Some(next);
        true
    }

    /// Returns `true` when the scissor rectangle `(x, y, w, h)` changed.
    #[inline]
    pub fn update_scissor(&mut self, x: u32, y: u32, w: u32, h: u32) -> bool {
        let next = (x, y, w, h);
        if self.last_scissor == Some(next) {
            return false;
        }
        self.last_scissor = Some(next);
        true
    }

    /// Returns `true` when the viewport parameters changed (bit-exact IEEE-754 comparison).
    #[inline]
    pub fn update_viewport(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        min_d: f32,
        max_d: f32,
    ) -> bool {
        let key = [
            x.to_bits(),
            y.to_bits(),
            w.to_bits(),
            h.to_bits(),
            min_d.to_bits(),
            max_d.to_bits(),
        ];
        if self.last_viewport == Some(key) {
            return false;
        }
        self.last_viewport = Some(key);
        true
    }
}

/// Reusable Turing `0xC597` render-pass batching scratch storing `TIC`/`TSC` descriptor pools,
/// compact `u8` per-command SSBO snapshot indices, and exact dirty `TIC`/`TSC` upload subranges.
#[derive(Debug)]
pub struct PassBatchScratch {
    tic_bytes: [u8; TEX_POOL_BYTES],
    tsc_bytes: [u8; TEX_POOL_BYTES],
    cur_ssbo: [u8; SSBO_SNAP_BYTES],
    ssbo_snaps: Vec<[u8; SSBO_SNAP_BYTES]>,
    cmd_ssbo_snap: Vec<u8>,
    tic_occ: u64,
    tsc_occ: u64,
    pass_tic_written: u64,
    pass_tsc_written: u64,
    pass_ssbo_written: u32,
    dirty_tic_min: u8,
    dirty_tic_max: u8,
    dirty_tsc_min: u8,
    dirty_tsc_max: u8,
}

impl Default for PassBatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl PassBatchScratch {
    /// Allocates a new batching scratch pre-sized for steady-state render passes.
    pub fn new() -> Self {
        Self {
            tic_bytes: [0u8; TEX_POOL_BYTES],
            tsc_bytes: [0u8; TEX_POOL_BYTES],
            cur_ssbo: [0u8; SSBO_SNAP_BYTES],
            ssbo_snaps: Vec::with_capacity(MAX_SSBO_SNAPS),
            cmd_ssbo_snap: Vec::with_capacity(128),
            tic_occ: 0,
            tsc_occ: 0,
            pass_tic_written: 0,
            pass_tsc_written: 0,
            pass_ssbo_written: 0,
            dirty_tic_min: TEX_POOL_SLOTS as u8,
            dirty_tic_max: 0,
            dirty_tsc_min: TEX_POOL_SLOTS as u8,
            dirty_tsc_max: 0,
        }
    }

    /// Initializes the scratch for a new render pass with `cmd_count` commands.
    ///
    /// Performs zero heap allocations once internal capacity already covers `cmd_count` and
    /// zeroes only descriptor slots touched by the previous pass.
    pub fn begin_pass(&mut self, cmd_count: usize) {
        let mut tic_mask = self.pass_tic_written;
        while tic_mask != 0 {
            let slot = tic_mask.trailing_zeros() as usize;
            tic_mask &= tic_mask - 1;
            let off = slot * TEX_DESC_BYTES;
            self.tic_bytes[off..off + TEX_DESC_BYTES].fill(0);
        }
        self.pass_tic_written = 0;

        let mut tsc_mask = self.pass_tsc_written;
        while tsc_mask != 0 {
            let slot = tsc_mask.trailing_zeros() as usize;
            tsc_mask &= tsc_mask - 1;
            let off = slot * TEX_DESC_BYTES;
            self.tsc_bytes[off..off + TEX_DESC_BYTES].fill(0);
        }
        self.pass_tsc_written = 0;

        let mut ssbo_mask = self.pass_ssbo_written;
        while ssbo_mask != 0 {
            let slot = ssbo_mask.trailing_zeros() as usize;
            ssbo_mask &= ssbo_mask - 1;
            let off = slot * SSBO_ENTRY_BYTES;
            self.cur_ssbo[off..off + SSBO_ENTRY_BYTES].fill(0);
        }
        self.pass_ssbo_written = 0;

        self.ssbo_snaps.clear();
        self.cmd_ssbo_snap.clear();
        self.cmd_ssbo_snap.resize(cmd_count, NO_SSBO_SNAP);
        self.begin_batch();
    }

    /// Starts one pushbuffer batch inside the current render pass, clearing per-batch occupancy,
    /// SSBO snapshot list, and dirty `TIC`/`TSC` byte ranges while preserving pool contents.
    #[inline]
    pub fn begin_batch(&mut self) {
        self.ssbo_snaps.clear();
        self.tic_occ = 0;
        self.tsc_occ = 0;
        self.dirty_tic_min = TEX_POOL_SLOTS as u8;
        self.dirty_tic_max = 0;
        self.dirty_tsc_min = TEX_POOL_SLOTS as u8;
        self.dirty_tsc_max = 0;
    }

    /// Returns `true` when `slot` was already written with a different `TIC` descriptor in this batch.
    #[inline]
    pub fn has_tic_conflict(&self, slot: usize, desc: &[u8; TEX_DESC_BYTES]) -> bool {
        if slot >= TEX_POOL_SLOTS || (self.tic_occ & (1u64 << slot)) == 0 {
            return false;
        }
        let off = slot * TEX_DESC_BYTES;
        &self.tic_bytes[off..off + TEX_DESC_BYTES] != desc.as_slice()
    }

    /// Returns `true` when `slot` was already written with a different `TSC` descriptor in this batch.
    #[inline]
    pub fn has_tsc_conflict(&self, slot: usize, desc: &[u8; TEX_DESC_BYTES]) -> bool {
        if slot >= TEX_POOL_SLOTS || (self.tsc_occ & (1u64 << slot)) == 0 {
            return false;
        }
        let off = slot * TEX_DESC_BYTES;
        &self.tsc_bytes[off..off + TEX_DESC_BYTES] != desc.as_slice()
    }

    /// Returns `true` when another SSBO snapshot fits within [`MAX_SSBO_SNAPS`].
    #[inline]
    pub fn can_fit_ssbo_snap(&self) -> bool {
        self.ssbo_snaps.len() < MAX_SSBO_SNAPS
    }

    /// Writes `desc` into `TIC` slot `slot`, marking the slot occupied and widening the dirty upload range.
    #[inline]
    pub fn write_tic(&mut self, slot: usize, desc: &[u8; TEX_DESC_BYTES]) {
        if slot >= TEX_POOL_SLOTS {
            return;
        }
        let off = slot * TEX_DESC_BYTES;
        self.tic_bytes[off..off + TEX_DESC_BYTES].copy_from_slice(desc);
        self.tic_occ |= 1u64 << slot;
        self.pass_tic_written |= 1u64 << slot;
        let s = slot as u8;
        self.dirty_tic_min = self.dirty_tic_min.min(s);
        self.dirty_tic_max = self.dirty_tic_max.max(s);
    }

    /// Writes `desc` into `TSC` slot `slot`, marking the slot occupied and widening the dirty upload range.
    #[inline]
    pub fn write_tsc(&mut self, slot: usize, desc: &[u8; TEX_DESC_BYTES]) {
        if slot >= TEX_POOL_SLOTS {
            return;
        }
        let off = slot * TEX_DESC_BYTES;
        self.tsc_bytes[off..off + TEX_DESC_BYTES].copy_from_slice(desc);
        self.tsc_occ |= 1u64 << slot;
        self.pass_tsc_written |= 1u64 << slot;
        let s = slot as u8;
        self.dirty_tsc_min = self.dirty_tsc_min.min(s);
        self.dirty_tsc_max = self.dirty_tsc_max.max(s);
    }

    /// Updates one 16-byte SSBO descriptor slot (`0..32`) inside the running `cur_ssbo` table.
    #[inline]
    pub fn write_ssbo_entry(&mut self, slot: usize, va: u64, size: u32) -> bool {
        if slot >= SSBO_SLOTS {
            return false;
        }
        let off = slot * SSBO_ENTRY_BYTES;
        self.cur_ssbo[off..off + 8].copy_from_slice(&va.to_le_bytes());
        self.cur_ssbo[off + 8..off + 12].copy_from_slice(&size.to_le_bytes());
        self.cur_ssbo[off + 12..off + 16].fill(0);
        self.pass_ssbo_written |= 1u32 << slot;
        true
    }

    /// Snapshots `cur_ssbo` for command `cmd_idx` when `touched_ssbo` is `true` and space remains.
    #[inline]
    pub fn record_cmd_ssbo(&mut self, cmd_idx: usize, touched_ssbo: bool) -> Option<usize> {
        let slot = self.cmd_ssbo_snap.get_mut(cmd_idx)?;
        if touched_ssbo && self.ssbo_snaps.len() < MAX_SSBO_SNAPS {
            let idx = self.ssbo_snaps.len();
            self.ssbo_snaps.push(self.cur_ssbo);
            *slot = idx as u8;
            Some(idx)
        } else {
            *slot = NO_SSBO_SNAP;
            None
        }
    }

    /// Looks up the SSBO snapshot index bound by command `cmd_idx`, if any.
    #[inline]
    pub fn cmd_ssbo_index(&self, cmd_idx: usize) -> Option<usize> {
        let idx = *self.cmd_ssbo_snap.get(cmd_idx)?;
        (idx != NO_SSBO_SNAP).then_some(usize::from(idx))
    }

    /// Returns the exact dirty byte subrange inside [`Self::tic_bytes`] written during this batch.
    #[inline]
    pub fn dirty_tic_range(&self) -> Option<Range<usize>> {
        if self.dirty_tic_min >= TEX_POOL_SLOTS as u8 {
            return None;
        }
        let start = usize::from(self.dirty_tic_min) * TEX_DESC_BYTES;
        let end = (usize::from(self.dirty_tic_max) + 1) * TEX_DESC_BYTES;
        Some(start..end)
    }

    /// Returns the exact dirty byte subrange inside [`Self::tsc_bytes`] written during this batch.
    #[inline]
    pub fn dirty_tsc_range(&self) -> Option<Range<usize>> {
        if self.dirty_tsc_min >= TEX_POOL_SLOTS as u8 {
            return None;
        }
        let start = usize::from(self.dirty_tsc_min) * TEX_DESC_BYTES;
        let end = (usize::from(self.dirty_tsc_max) + 1) * TEX_DESC_BYTES;
        Some(start..end)
    }

    /// Returns `true` when either the `TIC` or `TSC` pool was written during this batch.
    #[inline]
    pub fn has_dirty_tex_pools(&self) -> bool {
        self.dirty_tic_min < TEX_POOL_SLOTS as u8 || self.dirty_tsc_min < TEX_POOL_SLOTS as u8
    }

    /// Returns the full `2048`-byte `TIC` descriptor pool image for upload or fault diagnostics.
    #[inline]
    pub fn tic_bytes(&self) -> &[u8; TEX_POOL_BYTES] {
        &self.tic_bytes
    }

    /// Returns the full `2048`-byte `TSC` descriptor pool image for upload or fault diagnostics.
    #[inline]
    pub fn tsc_bytes(&self) -> &[u8; TEX_POOL_BYTES] {
        &self.tsc_bytes
    }

    /// Returns all SSBO table snapshots queued for upload in the current batch.
    #[inline]
    pub fn ssbo_snaps(&self) -> &[[u8; SSBO_SNAP_BYTES]] {
        &self.ssbo_snaps
    }

    /// Returns `true` when this scratch's command capacity is small enough to pool across passes.
    #[inline]
    pub fn should_retain(&self) -> bool {
        self.cmd_ssbo_snap.capacity() <= MAX_PASS_BATCH_CMD_CAP
    }

    /// Clears dynamic lengths while keeping pre-reserved capacities for pool reuse.
    #[inline]
    pub fn clear_for_recycle(&mut self) {
        self.ssbo_snaps.clear();
        self.cmd_ssbo_snap.clear();
    }
}

/// Deduplicator for Turing `0xC597` vertex and pixel constant-buffer bindings (`cbuf[0..16]`).
#[derive(Clone, Debug, Default)]
pub struct CbufBindingCache {
    vs: [Option<(u64, u32)>; MAX_CBUF_SLOTS],
    fs: [Option<(u64, u32)>; MAX_CBUF_SLOTS],
}

impl CbufBindingCache {
    /// Creates an empty constant-buffer binding cache (all slots unbound).
    #[inline]
    pub const fn new() -> Self {
        Self {
            vs: [None; MAX_CBUF_SLOTS],
            fs: [None; MAX_CBUF_SLOTS],
        }
    }

    /// Canonicalizes `size_bytes` to match Turing `0xC597` `SET_CONSTANT_BUFFER_SELECTOR_A` rounding.
    #[inline]
    pub const fn canonical_size(size_bytes: u32) -> u32 {
        let aligned = size_bytes.saturating_add(255) & !255;
        if aligned < 256 {
            256
        } else if aligned > 65_536 {
            65_536
        } else {
            aligned
        }
    }

    /// Clears all cached vertex and fragment bindings.
    #[inline]
    pub fn reset(&mut self) {
        self.vs = [None; MAX_CBUF_SLOTS];
        self.fs = [None; MAX_CBUF_SLOTS];
    }

    /// Records a vertex-stage binding and returns `true` if a hardware `emit_bind_cbuf` is required.
    #[inline]
    pub fn bind_vs(&mut self, slot: u32, va: u64, size_bytes: u32) -> bool {
        let next = (va, Self::canonical_size(size_bytes));
        let Some(entry) = self.vs.get_mut(slot as usize) else {
            return true;
        };
        if *entry == Some(next) {
            return false;
        }
        *entry = Some(next);
        true
    }

    /// Records a fragment-stage binding and returns `true` if a hardware `emit_bind_cbuf` is required.
    #[inline]
    pub fn bind_fs(&mut self, slot: u32, va: u64, size_bytes: u32) -> bool {
        let next = (va, Self::canonical_size(size_bytes));
        let Some(entry) = self.fs.get_mut(slot as usize) else {
            return true;
        };
        if *entry == Some(next) {
            return false;
        }
        *entry = Some(next);
        true
    }
}

/// Returns the default integer value for a known Cranpose semantic WGSL override constant.
#[inline]
pub fn semantic_override_default(name: &str) -> Option<i64> {
    match name {
        "SHAPE_TIER" => Some(0),
        "SHAPE_TURNS" => Some(0),
        "SHAPE_ROUNDED_CLIP" => Some(0),
        "SHAPE_DITHER" => Some(0),
        "SHAPE_BANDS" => Some(1),
        "BLUR_BLOCK" => Some(2),
        "BLUR_TILE_MODE" => Some(0),
        "BLIT_UNMASKED_NEAREST" => Some(0),
        "PROJECTIVE_TEXELS" => Some(0),
        "VIBRANCY_MASK" => Some(0),
        "CONTROL_FOREGROUND" => Some(0),
        _ => None,
    }
}

/// Formats the canonical semantic entry-point override key into `out` without intermediate heap
/// allocations when `<= 16` non-default override constants are present and `out` has capacity.
pub fn semantic_entry_key_into<'a>(entry: &'a str, constants: &[(&'a str, f64)], out: &mut String) {
    out.clear();
    out.push_str(entry);
    if constants.is_empty() || entry == "fullscreen_vs" {
        return;
    }
    let dither_on = constants
        .iter()
        .any(|&(k, v)| k == "SHAPE_DITHER" && (v as i64) != 0);

    const INLINE_CAP: usize = 16;
    let mut inline_pairs: [(&str, i64); INLINE_CAP] = [("", 0); INLINE_CAP];
    let mut inline_len = 0usize;
    let mut heap_pairs: Vec<(&str, i64)> = Vec::new();

    for &(k, v) in constants {
        let iv = v as i64;
        let keep = if k == "SHAPE_SOLID" {
            dither_on && iv != 0
        } else {
            semantic_override_default(k).is_some_and(|def| iv != def)
        };
        if !keep {
            continue;
        }
        if !heap_pairs.is_empty() {
            heap_pairs.push((k, iv));
        } else if inline_len < INLINE_CAP {
            inline_pairs[inline_len] = (k, iv);
            inline_len += 1;
        } else {
            heap_pairs.reserve(INLINE_CAP + 4);
            heap_pairs.extend_from_slice(&inline_pairs);
            heap_pairs.push((k, iv));
        }
    }

    let pairs: &mut [(&str, i64)] = if !heap_pairs.is_empty() {
        heap_pairs.as_mut_slice()
    } else if inline_len == 0 {
        return;
    } else {
        &mut inline_pairs[..inline_len]
    };

    pairs.sort_unstable_by_key(|&(k, _)| k);
    for (i, &(k, v)) in pairs.iter().enumerate() {
        out.push(if i == 0 { '?' } else { '&' });
        let _ = write!(out, "{k}={v}");
    }
}

/// Allocates and formats the canonical semantic entry-point override key.
pub fn semantic_entry_key(entry: &str, constants: &[(&str, f64)]) -> String {
    let mut out = String::with_capacity(entry.len() + constants.len().min(8) * 16);
    semantic_entry_key_into(entry, constants, &mut out);
    out
}

/// Encodes `words` in little-endian byte order into `out`, reusing existing capacity cleanly.
pub fn encode_spirv_words_le_into(words: &[u32], out: &mut Vec<u8>) {
    let byte_len = words.len().saturating_mul(4);
    out.clear();
    out.resize(byte_len, 0);
    for (dst, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *dst = w.to_le_bytes();
    }
}

/// Encodes `words` into a tightly sized little-endian SPIR-V byte vector in a single pass.
pub fn encode_spirv_words_le(words: &[u32]) -> Vec<u8> {
    let mut out = vec![0u8; words.len().saturating_mul(4)];
    for (dst, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *dst = w.to_le_bytes();
    }
    out
}

/// Unpacks pitched 32-bpp BGRA/RGBA VRAM capture bytes into tightly packed little-endian `u32`
/// pixels inside reusable `out` without reallocating in steady state.
pub fn pack_pitched_bgra_to_u32(
    raw: &[u8],
    pitch_bytes: usize,
    width: usize,
    height: usize,
    out: &mut Vec<u32>,
) -> Result<(), &'static str> {
    let row_bytes = width.checked_mul(4).ok_or("capture width overflow")?;
    if pitch_bytes < row_bytes {
        return Err("capture pitch smaller than row bytes");
    }
    let required_raw = pitch_bytes
        .checked_mul(height)
        .ok_or("capture pitch height overflow")?;
    if raw.len() < required_raw {
        return Err("capture raw buffer shorter than geometry");
    }
    let total_px = width
        .checked_mul(height)
        .ok_or("capture pixel count overflow")?;
    out.resize(total_px, 0);
    if total_px == 0 {
        return Ok(());
    }
    if pitch_bytes == row_bytes {
        let src_chunks = raw[..required_raw].as_chunks::<4>().0;
        for (s, d) in src_chunks.iter().zip(out.iter_mut()) {
            *d = u32::from_le_bytes(*s);
        }
        return Ok(());
    }
    for y in 0..height {
        let row_off = y * pitch_bytes;
        let src_px = raw[row_off..row_off + row_bytes].as_chunks::<4>().0;
        let dst_row = &mut out[y * width..(y + 1) * width];
        for (s, d) in src_px.iter().zip(dst_row.iter_mut()) {
            *d = u32::from_le_bytes(*s);
        }
    }
    Ok(())
}

/// Prepares tightly packed RGBA8/BGRA8 surface rows for a `pitch_bytes`-pitched VRAM upload.
///
/// Returns a zero-copy slice of `rgba` when `pitch_bytes == width * 4`; otherwise stages rows and
/// zeroes padding bytes inside reusable `stage_scratch`.
pub fn stage_rgba_pitched_into<'a>(
    rgba: &'a [u8],
    width: u32,
    height: u32,
    pitch_bytes: u32,
    stage_scratch: &'a mut Vec<u8>,
) -> Result<&'a [u8], &'static str> {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w.checked_mul(4).ok_or("surface width overflow")?;
    let pitch = pitch_bytes as usize;
    let total_src = row_bytes
        .checked_mul(h)
        .ok_or("surface byte size overflow")?;
    if rgba.len() < total_src || pitch < row_bytes {
        return Err("source surface buffer smaller than geometry");
    }
    if pitch == row_bytes {
        return Ok(&rgba[..total_src]);
    }
    let staged_len = pitch.checked_mul(h).ok_or("staged pitch size overflow")?;
    if stage_scratch.len() < staged_len {
        stage_scratch.resize(staged_len, 0);
    }
    let staged = &mut stage_scratch[..staged_len];
    for y in 0..h {
        let s = y * row_bytes;
        let d = y * pitch;
        staged[d..d + row_bytes].copy_from_slice(&rgba[s..s + row_bytes]);
        staged[d + row_bytes..d + pitch].fill(0);
    }
    Ok(&stage_scratch[..staged_len])
}

/// Clears `buf` and bounds its retained capacity to at most `max_retain_elems` elements.
#[inline]
pub fn trim_scratch_if_oversized<T>(buf: &mut Vec<T>, max_retain_elems: usize) {
    buf.clear();
    if buf.capacity() > max_retain_elems {
        if max_retain_elems == 0 {
            buf.shrink_to_fit();
        } else {
            buf.shrink_to(max_retain_elems);
        }
    }
}
