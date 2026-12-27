//! Pure-safe, `#![no_std]` zero-allocation hot-path helpers for bare-metal Turing 3D
//! pushbuffers (`nvgpu_3d`), Qwen4 expert VRAM cache (`nvgpu_qwen4_cache`), outbound
//! TCP/DNS/SNTP clients (`net/client`), SMP AP bring-up (`smp`), Intel HDA audio synth
//! (`hda`), Intel AX200 Wi-Fi (`wifi/ax200`), and IOMMU diagnostics (`iommu`).
#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Deref, DerefMut};

use crate::expert_cache::{CacheSlotEntry, MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS};
use crate::kernel_io_pass2_fs_hda_uefi_hotpath::hda_soft_clip_s16le;
use crate::kernel_subsys_iommu_zygote_vr_hotpath::InlineBdfSet;

// ============================================================================
// 1. Zero-Allocation Fixed-Capacity Inline Containers
// ============================================================================

/// Fixed-capacity stack-inline vector for `Copy` elements with zero heap allocation.
#[derive(Clone, Copy)]
pub struct InlineCopyVec<T: Copy, const N: usize> {
    buf: [T; N],
    len: usize,
}

impl<T: Copy, const N: usize> InlineCopyVec<T, N> {
    /// Creates an empty vector backed by `[fill; N]`.
    #[inline]
    pub const fn new_with(fill: T) -> Self {
        Self {
            buf: [fill; N],
            len: 0,
        }
    }

    /// Returns the number of populated elements.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no elements are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when `len == N`.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len >= N
    }

    /// Appends `value`, returning `false` without panicking when full.
    #[inline]
    pub fn push(&mut self, value: T) -> bool {
        if self.len >= N {
            return false;
        }
        self.buf[self.len] = value;
        self.len += 1;
        true
    }

    /// Resets the length to zero without touching backing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns the active element slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.buf[..self.len]
    }

    /// Returns the mutable active element slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.buf[..self.len]
    }
}

impl<T: Copy + Default, const N: usize> Default for InlineCopyVec<T, N> {
    #[inline]
    fn default() -> Self {
        Self {
            buf: [T::default(); N],
            len: 0,
        }
    }
}

impl<T: Copy, const N: usize> Deref for InlineCopyVec<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> DerefMut for InlineCopyVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + fmt::Debug, const N: usize> fmt::Debug for InlineCopyVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

/// Fixed-capacity stack-inline dense pool for non-`Copy` slots with zero heap allocation.
pub struct InlineSlotPool<T, const N: usize> {
    slots: [Option<T>; N],
    len: usize,
}

impl<T, const N: usize> InlineSlotPool<T, N> {
    /// Creates an empty dense slot pool.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; N],
            len: 0,
        }
    }

    /// Returns the number of live entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the pool contains no entries.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends `value` into the next free slot, returning `Err(value)` when full.
    #[inline]
    pub fn push(&mut self, value: T) -> Result<(), T> {
        if self.len >= N {
            return Err(value);
        }
        self.slots[self.len] = Some(value);
        self.len += 1;
        Ok(())
    }

    /// Removes and returns the entry at `index` in O(1) by swapping the tail entry into place.
    #[inline]
    pub fn swap_remove(&mut self, index: usize) -> Option<T> {
        if index >= self.len {
            return None;
        }
        let last = self.len - 1;
        self.len = last;
        if index == last {
            self.slots[last].take()
        } else {
            let tail = self.slots[last].take();
            core::mem::replace(&mut self.slots[index], tail)
        }
    }

    /// Finds the dense index of the first live entry matching `pred`.
    #[inline]
    pub fn position(&self, mut pred: impl FnMut(&T) -> bool) -> Option<usize> {
        for (idx, slot) in self.slots[..self.len].iter().enumerate() {
            if let Some(val) = slot
                && pred(val)
            {
                return Some(idx);
            }
        }
        None
    }

    /// Returns a mutable reference to the first live entry matching `pred`.
    #[inline]
    pub fn find_mut(&mut self, mut pred: impl FnMut(&T) -> bool) -> Option<&mut T> {
        for slot in &mut self.slots[..self.len] {
            if let Some(val) = slot
                && pred(val)
            {
                return Some(val);
            }
        }
        None
    }

    /// Visits every live entry mutably in dense order without allocation.
    #[inline]
    pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut T)) {
        for val in self.slots[..self.len].iter_mut().flatten() {
            f(val);
        }
    }
}

impl<T, const N: usize> Default for InlineSlotPool<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 2. Turing 0xC597 3D Pushbuffer Precomputed Constants & Single-Write Encoders
// ============================================================================

const SUBC_3D: u32 = 0;
const POLYGON_MODE_FILL: u32 = 0x1B02;
const OGL_SRC_ALPHA: u32 = 0x4302;
const OGL_ONE_MINUS_SRC_ALPHA: u32 = 0x4303;

const NVC597_SET_API_MANDATED_EARLY_Z: u32 = 0x0210;
const NVC597_SET_RENDER_ENABLE_CONTROL: u32 = 0x030C;
const NVC597_SET_SUBTILING_PERF_KNOB_A: u32 = 0x0360;
const NVC597_SET_RASTER_ENABLE: u32 = 0x037C;
const NVC597_SET_VIEWPORT_SCALE_X_0: u32 = 0x0A00;
const NVC597_SET_VIEWPORT_OFFSET_X_0: u32 = 0x0A0C;
const NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0: u32 = 0x0C00;
const NVC597_SET_VIEWPORT_Z_CLIP: u32 = 0x0D7C;
const NVC597_SET_Z_CLEAR_VALUE: u32 = 0x0D90;
const NVC597_SET_STENCIL_CLEAR_VALUE: u32 = 0x0DA0;
const NVC597_SET_FRONT_POLYGON_MODE: u32 = 0x0DAC;
const NVC597_SET_WINDOW_OFFSET_X: u32 = 0x0DF8;
const NVC597_SET_SCISSOR_ENABLE_0: u32 = 0x0E00;
const NVC597_SET_POST_Z_PS_IMASK: u32 = 0x0F1C;
const NVC597_SET_SINGLE_CT_WRITE_CONTROL: u32 = 0x0F90;
const NVC597_SET_CT_MRT_ENABLE: u32 = 0x0FAC;
const NVC597_SET_SAMPLE_MASK_X0_Y0: u32 = 0x0FBC;
const NVC597_SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
const NVC597_SET_POST_PS_INITIAL_COVERAGE: u32 = 0x1138;
const NVC597_SET_SAMPLER_BINDING: u32 = 0x1234;
const NVC597_SET_DEPTH_TEST: u32 = 0x12CC;
const NVC597_SET_DEPTH_WRITE: u32 = 0x12E8;
const NVC597_SET_ALPHA_TEST: u32 = 0x12EC;
const NVC597_SET_BLEND_COLOR_SOURCE_COEFF: u32 = 0x1344;
const NVC597_SET_BLEND_0: u32 = 0x1360;
const NVC597_SET_STENCIL_TEST: u32 = 0x1380;
const NVC597_SET_WINDOW_ORIGIN: u32 = 0x13AC;
const NVC597_SET_PS_WARP_WATERMARKS: u32 = 0x1450;
const NVC597_SET_ANTI_ALIAS_ENABLE: u32 = 0x1534;
const NVC597_SET_ZT_SELECT: u32 = 0x1538;
const NVC597_SET_RENDER_ENABLE_C: u32 = 0x1558;
const NVC597_SET_RT_LAYER: u32 = 0x15CC;
const NVC597_SET_ANTI_ALIAS: u32 = 0x15D0;
const NVC597_SET_EDGE_FLAG: u32 = 0x15E4;
const NVC597_SET_DA_OUTPUT: u32 = 0x164C;
const NVC597_SET_POINT_CENTER_MODE: u32 = 0x165C;
const NVC597_OGL_SET_CULL: u32 = 0x1918;
const NVC597_SET_VIEWPORT_SCALE_OFFSET: u32 = 0x192C;
const NVC597_SET_VIEWPORT_CLIP_CONTROL: u32 = 0x193C;
const NVC597_SET_ZCULL_BOUNDS: u32 = 0x196C;
const NVC597_SET_DEPTH_BOUNDS_TEST: u32 = 0x19BC;
const NVC597_SET_LOGIC_OP: u32 = 0x19C4;
const NVC597_SET_Z_COMPRESSION: u32 = 0x19CC;
const NVC597_CLEAR_SURFACE: u32 = 0x19D0;
const NVC597_SET_COLOR_COMPRESSION_0: u32 = 0x19E0;
const NVC597_SET_CT_WRITE_0: u32 = 0x1A00;
const NVC597_SET_PIPELINE_SHADER_0: u32 = 0x2000;
const NVC597_BIND_GROUP_CONSTANT_BUFFER_0: u32 = 0x2410;

#[inline]
const fn nvm_hdr_const(subc: u32, mthd: u32, count: u32) -> u32 {
    (2u32 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
}

const fn build_turing_init_3d_context_words() -> [u32; 239] {
    const PREFIX: [u32; 73] = [
        nvm_hdr_const(SUBC_3D, NVC597_SET_RENDER_ENABLE_CONTROL, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_RENDER_ENABLE_C, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_RASTER_ENABLE, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_SINGLE_CT_WRITE_CONTROL, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_CT_MRT_ENABLE, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_POST_PS_INITIAL_COVERAGE, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_SAMPLER_BINDING, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_PS_WARP_WATERMARKS, 2),
        (64 << 16) | 8,
        (0x1000 << 16) | 0x80,
        nvm_hdr_const(SUBC_3D, NVC597_SET_CT_WRITE_0, 1),
        0x1111,
        nvm_hdr_const(SUBC_3D, NVC597_SET_Z_COMPRESSION, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_COLOR_COMPRESSION_0, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_ZT_SELECT, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_ALPHA_TEST, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_STENCIL_TEST, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_DEPTH_BOUNDS_TEST, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_LOGIC_OP, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_WINDOW_ORIGIN, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_WINDOW_OFFSET_X, 2),
        0,
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_OFFSET, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_Z_CLIP, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_CONTROL, 1),
        (1 << 3) | (1 << 4) | (2 << 16),
        nvm_hdr_const(SUBC_3D, NVC597_SET_DA_OUTPUT, 1),
        1 << 12,
        nvm_hdr_const(SUBC_3D, NVC597_SET_FRONT_POLYGON_MODE, 2),
        POLYGON_MODE_FILL,
        POLYGON_MODE_FILL,
        nvm_hdr_const(SUBC_3D, NVC597_OGL_SET_CULL, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_RT_LAYER, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_EDGE_FLAG, 1),
        1,
        nvm_hdr_const(SUBC_3D, NVC597_SET_POINT_CENTER_MODE, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_ANTI_ALIAS_ENABLE, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_SAMPLE_MASK_X0_Y0, 4),
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        nvm_hdr_const(SUBC_3D, NVC597_SET_SUBTILING_PERF_KNOB_A, 2),
        0x2016_4010,
        0x20,
        nvm_hdr_const(SUBC_3D, NVC597_SET_API_MANDATED_EARLY_Z, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_POST_Z_PS_IMASK, 1),
        0,
        nvm_hdr_const(SUBC_3D, NVC597_SET_ZCULL_BOUNDS, 1),
        0,
    ];
    let mut out = [0u32; 239];
    let mut i = 0usize;
    while i < PREFIX.len() {
        out[i] = PREFIX[i];
        i += 1;
    }
    let stages = [2u32, 3, 4];
    let mut s = 0usize;
    while s < stages.len() {
        let stage = stages[s];
        out[i] = nvm_hdr_const(SUBC_3D, NVC597_SET_PIPELINE_SHADER_0 + stage * 64, 1);
        out[i + 1] = stage << 4;
        i += 2;
        s += 1;
    }
    let mut group = 0u32;
    while group < 5 {
        let mthd = NVC597_BIND_GROUP_CONSTANT_BUFFER_0 + group * 32;
        let hdr = nvm_hdr_const(SUBC_3D, mthd, 1);
        let mut slot = 0u32;
        while slot < 16 {
            out[i] = hdr;
            out[i + 1] = slot << 4;
            i += 2;
            slot += 1;
        }
        group += 1;
    }
    assert!(i == 239);
    out
}

/// Complete 239-word Turing `0xC597` baseline 3D context initialization pushbuffer.
///
/// Replaces 84 separate `Vec::extend_from_slice` calls (baseline state + 3 stage disables +
/// 80 constant buffer unbinds) with one contiguous 956-byte slice copy.
pub const TURING_INIT_3D_CONTEXT_WORDS: [u32; 239] = build_turing_init_3d_context_words();

/// Parameters for encoding Turing `0xC597` viewport scale, offset, and clip words.
#[derive(Clone, Copy, Debug)]
pub struct TuringViewportDesc {
    /// Viewport X origin in pixels.
    pub x: f32,
    /// Viewport Y origin in pixels.
    pub y: f32,
    /// Viewport width in pixels.
    pub width: f32,
    /// Viewport height in pixels.
    pub height: f32,
    /// Minimum depth (`[0.0, 1.0]`).
    pub min_depth: f32,
    /// Maximum depth (`[0.0, 1.0]`).
    pub max_depth: f32,
}

/// Encodes viewport 0 scale, offset, and clip window into an 11-word stack buffer.
#[inline]
pub fn encode_turing_viewport_words(desc: TuringViewportDesc) -> [u32; 11] {
    let half_w = desc.width * 0.5;
    let half_h = desc.height * 0.5;
    let xi = (desc.x.max(0.0) as u32) & 0xFFFF;
    let yi = (desc.y.max(0.0) as u32) & 0xFFFF;
    let wi = (desc.width.max(0.0) as u32) & 0xFFFF;
    let hi = (desc.height.max(0.0) as u32) & 0xFFFF;
    [
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_X_0, 3),
        half_w.to_bits(),
        (-half_h).to_bits(),
        (desc.max_depth - desc.min_depth).to_bits(),
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_OFFSET_X_0, 3),
        (desc.x + half_w).to_bits(),
        (desc.y + half_h).to_bits(),
        desc.min_depth.to_bits(),
        nvm_hdr_const(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0, 2),
        xi | (wi << 16),
        yi | (hi << 16),
    ]
}

/// Parameters for encoding Turing `0xC597` baseline graphics pipeline state.
#[derive(Clone, Copy, Debug)]
pub struct TuringGraphicsPipelineDesc {
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
    /// Enables ROP alpha blending with standard `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`.
    pub alpha_blend: bool,
    /// Enables depth testing.
    pub depth_test: bool,
    /// Enables depth buffer writes.
    pub depth_write: bool,
    /// Hardware MSAA mode nibble (`0 = 1x1`).
    pub msaa_mode: u32,
}

/// Encodes viewport, scissor, depth, blend, and MSAA pipeline state in one stack pass.
#[inline]
pub fn encode_turing_graphics_pipeline_into(
    desc: TuringGraphicsPipelineDesc,
    out: &mut [u32; 28],
) -> usize {
    let vp = encode_turing_viewport_words(TuringViewportDesc {
        x: 0.0,
        y: 0.0,
        width: desc.width as f32,
        height: desc.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    });
    out[..11].copy_from_slice(&vp);
    out[11..23].copy_from_slice(&[
        nvm_hdr_const(SUBC_3D, NVC597_SET_SCISSOR_ENABLE_0, 3),
        1,
        desc.width << 16,
        desc.height << 16,
        nvm_hdr_const(SUBC_3D, NVC597_SET_DEPTH_TEST, 1),
        u32::from(desc.depth_test),
        nvm_hdr_const(SUBC_3D, NVC597_SET_DEPTH_WRITE, 1),
        u32::from(desc.depth_write),
        nvm_hdr_const(SUBC_3D, NVC597_SET_BLEND_0, 1),
        u32::from(desc.alpha_blend),
        nvm_hdr_const(SUBC_3D, NVC597_SET_ANTI_ALIAS, 1),
        desc.msaa_mode & 0xF,
    ]);
    if desc.alpha_blend {
        out[23..26].copy_from_slice(&[
            nvm_hdr_const(SUBC_3D, NVC597_SET_BLEND_COLOR_SOURCE_COEFF, 2),
            OGL_SRC_ALPHA,
            OGL_ONE_MINUS_SRC_ALPHA,
        ]);
        26
    } else {
        23
    }
}

/// Encodes `CLEAR_SURFACE` depth/stencil commands into one stack buffer, returning word count.
#[inline]
pub fn encode_turing_clear_depth_stencil_into(
    z: Option<f32>,
    stencil: Option<u32>,
    out: &mut [u32; 8],
) -> usize {
    let mut len = 2usize;
    let mut mask = 0u32;
    out[0] = nvm_hdr_const(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1);
    out[1] = 0;
    if let Some(zv) = z {
        out[len] = nvm_hdr_const(SUBC_3D, NVC597_SET_Z_CLEAR_VALUE, 1);
        out[len + 1] = zv.to_bits();
        len += 2;
        mask |= 1 << 0;
    }
    if let Some(sv) = stencil {
        out[len] = nvm_hdr_const(SUBC_3D, NVC597_SET_STENCIL_CLEAR_VALUE, 1);
        out[len + 1] = sv & 0xFF;
        len += 2;
        mask |= 1 << 1;
    }
    if mask != 0 {
        out[len] = nvm_hdr_const(SUBC_3D, NVC597_CLEAR_SURFACE, 1);
        out[len + 1] = mask;
        len += 2;
    }
    len
}

/// Packs little-endian `f32` values into `dst`, returning bytes written.
#[inline]
pub fn pack_f32_le_into(src: &[f32], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 4);
    let (chunks, _) = dst[..n * 4].as_chunks_mut::<4>();
    for (dst_c, &val) in chunks.iter_mut().zip(&src[..n]) {
        *dst_c = val.to_le_bytes();
    }
    n * 4
}

/// Packs little-endian `u16` values into `dst`, returning bytes written.
#[inline]
pub fn pack_u16_le_into(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len() / 2);
    let (chunks, _) = dst[..n * 2].as_chunks_mut::<2>();
    for (dst_c, &val) in chunks.iter_mut().zip(&src[..n]) {
        *dst_c = val.to_le_bytes();
    }
    n * 2
}

// ============================================================================
// 3. Qwen4 Expert VRAM Cache Division-Free Clock Victim Selection
// ============================================================================

/// Outcome of a bounded 16-slot clock-hand eviction scan in the expert VRAM cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertClockVictim {
    /// Selected victim slot index, or `None` if all probed slots are busy or hot this step.
    pub victim_slot: Option<usize>,
    /// LFU frequency of the selected victim (`0` for an empty or cold slot).
    pub victim_freq: u16,
    /// Updated clock hand cursor for the next scan.
    pub next_hand: usize,
}

/// Probes up to 16 slots from `clock_hand` without per-iteration integer division to find the
/// lowest-frequency eviction victim whose Copy Engine DMA has completed and was not touched on
/// `cur_step`.
#[inline]
pub fn select_expert_clock_victim(
    slots: &mut [CacheSlotEntry],
    n_slots: usize,
    clock_hand: usize,
    cur_step: u32,
    freqs: &[[u16; MAX_CACHE_EXPERTS]; MAX_CACHE_LAYERS],
    mut poll_copy_sem: impl FnMut(u32) -> bool,
) -> ExpertClockVictim {
    let active = n_slots.min(slots.len());
    if active == 0 {
        return ExpertClockVictim {
            victim_slot: None,
            victim_freq: u16::MAX,
            next_hand: 0,
        };
    }
    let probe = active.min(16);
    let mut best_si: Option<usize> = None;
    let mut best_f = u16::MAX;
    let mut hand = if clock_hand < active {
        clock_hand
    } else {
        clock_hand % active
    };
    for _ in 0..probe {
        let ent = &mut slots[hand];
        if ent.ready_sem != 0 && poll_copy_sem(ent.ready_sem) {
            ent.ready_sem = 0;
        }
        if ent.ready_sem == 0 && ent.last_step != cur_step {
            let vf = if ent.layer == u8::MAX {
                0
            } else {
                let l = ent.layer as usize;
                let e = ent.eid as usize;
                if l < MAX_CACHE_LAYERS && e < MAX_CACHE_EXPERTS {
                    freqs[l][e]
                } else {
                    0
                }
            };
            if vf < best_f {
                best_f = vf;
                best_si = Some(hand);
                if vf == 0 {
                    hand += 1;
                    if hand == active {
                        hand = 0;
                    }
                    break;
                }
            }
        }
        hand += 1;
        if hand == active {
            hand = 0;
        }
    }
    ExpertClockVictim {
        victim_slot: best_si,
        victim_freq: best_f,
        next_hand: hand,
    }
}

// ============================================================================
// 4. Outbound TCP Client Sequence, Overlap, and TX Queue Helpers
// ============================================================================

/// Action for an established outbound TCP payload segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpClientRxDecision {
    /// Append `&data[skip_prefix..]` in order, advance `peer_seq`, drain OOO queue, and ACK.
    Accept {
        /// Byte offset inside the incoming segment payload where new unread data starts.
        skip_prefix: usize,
    },
    /// Segment is a pure retransmit of already-received bytes; send an ACK without storing data.
    AckDuplicateOnly,
    /// Segment starts ahead of `peer_seq`; attempt insertion into the out-of-order queue.
    InsertOoo,
    /// Receive window full or empty; drop segment without ACK.
    Drop,
}

/// Returns `true` when `ack` strictly advances `highest_ack` without exceeding `our_seq`
/// under RFC 793 modular 32-bit sequence arithmetic.
#[inline]
pub const fn tcp_client_ack_advances(ack: u32, highest_ack: u32, our_seq: u32) -> bool {
    ack.wrapping_sub(highest_ack) < 0x8000_0000 && our_seq.wrapping_sub(ack) < 0x8000_0000
}

/// Classifies an incoming payload segment for an established client TCP connection.
#[inline]
pub const fn plan_tcp_client_rx_data(
    rseq: u32,
    peer_seq: u32,
    data_len: usize,
    unread: usize,
    max_rx_bytes: usize,
) -> TcpClientRxDecision {
    if data_len == 0 {
        return TcpClientRxDecision::Drop;
    }
    let diff = rseq.wrapping_sub(peer_seq) as i32;
    if diff == 0 {
        if unread.saturating_add(data_len) <= max_rx_bytes {
            TcpClientRxDecision::Accept { skip_prefix: 0 }
        } else {
            TcpClientRxDecision::Drop
        }
    } else if diff < 0 {
        let overlap = diff.unsigned_abs() as usize;
        if overlap < data_len {
            let tail_len = data_len - overlap;
            if unread.saturating_add(tail_len) <= max_rx_bytes {
                TcpClientRxDecision::Accept {
                    skip_prefix: overlap,
                }
            } else {
                TcpClientRxDecision::Drop
            }
        } else {
            TcpClientRxDecision::AckDuplicateOnly
        }
    } else {
        TcpClientRxDecision::InsertOoo
    }
}

/// Compacts consumed prefix bytes when `*tx_pos >= compact_threshold` and appends up to
/// `max_queue - pending` bytes from `data`. Returns `None` when the queue is full (`WouldBlock`).
#[inline]
pub fn compact_and_append_tx_buf(
    tx_buf: &mut Vec<u8>,
    tx_pos: &mut usize,
    data: &[u8],
    max_queue: usize,
    compact_threshold: usize,
) -> Option<usize> {
    if data.is_empty() {
        return Some(0);
    }
    let pending = tx_buf.len().saturating_sub(*tx_pos);
    let avail = max_queue.saturating_sub(pending);
    if avail == 0 {
        return None;
    }
    if *tx_pos >= compact_threshold {
        let rem = tx_buf.len().saturating_sub(*tx_pos);
        tx_buf.copy_within(*tx_pos.., 0);
        tx_buf.truncate(rem);
        *tx_pos = 0;
    }
    let accept = data.len().min(avail);
    tx_buf.extend_from_slice(&data[..accept]);
    Some(accept)
}

// ============================================================================
// 5. SMP MADT AP ID Filtering (Zero Heap Allocation)
// ============================================================================

/// Filters ACPI MADT Local APIC IDs into a stack-inline vector excluding `bsp_id` and
/// broadcast/unroutable IDs, capped at `N.saturating_sub(1)` (`MAX_WORKERS - 1`).
#[inline]
pub fn filter_madt_ap_ids<const N: usize>(
    madt_ids: &[u32],
    bsp_id: u32,
    x2apic: bool,
) -> InlineCopyVec<u32, N> {
    let broadcast = if x2apic { u32::MAX } else { 0xFF };
    let cap = N.saturating_sub(1);
    let mut out = InlineCopyVec::new_with(0u32);
    for &id in madt_ids {
        if out.len() >= cap {
            break;
        }
        if id != bsp_id && id < broadcast {
            let _ = out.push(id);
        }
    }
    out
}

// ============================================================================
// 6. Intel HDA Zero-`pow` Note Frequency Table & Fast Geometric-Decay Synth
// ============================================================================

const SEMITONE_RATIOS: [f64; 12] = [
    1.0,
    1.059_463_094_359_295_3,
    1.122_462_048_309_373,
    1.189_207_115_002_721,
    1.259_921_049_894_873_2,
    1.334_839_854_170_034_4,
    core::f64::consts::SQRT_2,
    1.498_307_076_876_681_5,
    1.587_401_051_968_199_4,
    1.681_792_830_507_429,
    1.781_797_436_280_678_5,
    1.887_748_625_363_386_8,
];

/// Converts an ASCII note token (`"C4"`, `"F#5"`, `"Bb3"`, `"440"`, `"R"`) to frequency in Hz
/// without calling `libm::pow`, using exact semitone ratios and IEEE-754 power-of-2 scaling.
#[inline]
pub fn hda_note_name_to_hz(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("R") || t.eq_ignore_ascii_case("REST") || t == "-" {
        return Some(0.0);
    }
    let bytes = t.as_bytes();
    if bytes[0].is_ascii_digit() {
        return t.parse::<f64>().ok().map(|f| f.clamp(0.0, 12000.0));
    }
    let base_semi: i32 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return None,
    };
    let mut i = 1usize;
    let mut acc = 0i32;
    if i < bytes.len() && (bytes[i] == b'#' || bytes[i] == b's' || bytes[i] == b'S') {
        acc = 1;
        i += 1;
    } else if i < bytes.len() && (bytes[i] == b'b' || bytes[i] == b'B') {
        acc = -1;
        i += 1;
    }
    let octave: i32 = if i < bytes.len() {
        t[i..].parse::<i32>().ok()?.clamp(1, 8)
    } else {
        4
    };
    let midi = (octave + 1) * 12 + base_semi + acc;
    let delta = midi - 69;
    let oct_shift = delta.div_euclid(12);
    let semi = delta.rem_euclid(12) as usize;
    let pow2 = f64::from_bits(((1023 + oct_shift) as u64) << 52);
    Some(440.0 * pow2 * SEMITONE_RATIOS[semi])
}

/// Waveform generator selector for HDA synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdaSynthWave {
    /// Sine wave.
    Sine,
    /// Square wave.
    Square,
    /// Triangle wave.
    Triangle,
    /// Sawtooth wave.
    Saw,
    /// White noise.
    Noise,
}

/// Single polyphonic voice in an HDA synth step.
#[derive(Clone, Copy, Debug)]
pub enum HdaSynthVoice {
    /// Pitched oscillator tone.
    Tone(f64, HdaSynthWave),
    /// Synthesized kick drum.
    Kick,
    /// Synthesized snare drum.
    Snare,
    /// Synthesized hi-hat.
    HiHat,
    /// Synthesized handclap.
    Clap,
    /// Synthesized tom drum.
    Tom,
}

/// Polyphonic synthesizer step event (up to 6 simultaneous voices).
#[derive(Clone, Copy, Debug)]
pub struct HdaSynthStep {
    /// Active voices for this step.
    pub voices: [Option<HdaSynthVoice>; 6],
    /// Number of populated entries in `voices`.
    pub count: usize,
    /// Duration in milliseconds (clamped to `[12, 2400]` during rendering).
    pub ms: u32,
}

impl HdaSynthStep {
    /// Creates an empty step of duration `ms` milliseconds.
    #[inline]
    pub const fn empty(ms: u32) -> Self {
        Self {
            voices: [None; 6],
            count: 0,
            ms,
        }
    }

    /// Appends a voice if fewer than 6 voices are present.
    #[inline]
    pub fn push(&mut self, voice: HdaSynthVoice) {
        if self.count < self.voices.len() {
            self.voices[self.count] = Some(voice);
            self.count += 1;
        }
    }
}

#[inline]
fn synth_wave_sample(wave: HdaSynthWave, phase: f64, rng: &mut u32) -> f64 {
    match wave {
        HdaSynthWave::Sine => libm::sin(phase * core::f64::consts::TAU),
        HdaSynthWave::Square => {
            if phase < 0.5 {
                0.75
            } else {
                -0.75
            }
        }
        HdaSynthWave::Triangle => {
            if phase < 0.25 {
                4.0 * phase
            } else if phase < 0.75 {
                2.0 - 4.0 * phase
            } else {
                4.0 * phase - 4.0
            }
        }
        HdaSynthWave::Saw => 2.0 * phase - 1.0,
        HdaSynthWave::Noise => {
            *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*rng >> 16) as i16 as f64) / 32768.0
        }
    }
}

/// Renders polyphonic HDA synth events into reusable S16LE stereo buffer `pcm`, returning total
/// rendered milliseconds. Uses geometric exponential decay recurrences (`env *= step`) instead of
/// per-sample `libm::exp` calls and precomputed fade reciprocals instead of per-sample divisions.
pub fn hda_render_events_fast_into(
    events: &[HdaSynthStep],
    volume: f64,
    sample_rate: usize,
    max_frames: usize,
    pcm: &mut Vec<u8>,
) -> u64 {
    if sample_rate == 0 || max_frames == 0 {
        pcm.clear();
        return 0;
    }
    let mut total_frames = 0usize;
    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n =
            ((sample_rate * dur_ms as usize) / 1000).min(max_frames.saturating_sub(total_frames));
        if n == 0 {
            break;
        }
        total_frames += n;
    }
    let tail_frames = sample_rate * 12 / 1000;
    let total_bytes = (total_frames + tail_frames) * 4;
    pcm.clear();
    pcm.resize(total_bytes, 0);

    let inv_sr = 1.0 / (sample_rate as f64);
    let step_k_f = libm::exp(-28.0 * inv_sr);
    let step_k_e = libm::exp(-11.5 * inv_sr);
    let step_s_b = libm::exp(-22.0 * inv_sr);
    let step_s_n = libm::exp(-17.0 * inv_sr);
    let step_hh = libm::exp(-62.0 * inv_sr);
    let step_clap = libm::exp(-24.0 * inv_sr);
    let step_t_f = libm::exp(-16.0 * inv_sr);
    let step_t_e = libm::exp(-10.5 * inv_sr);
    let clap_burst_samples = ((0.026 * (sample_rate as f64)) as usize).max(1);

    let mut frame_idx = 0usize;
    let mut total_ms = 0u64;
    let mut rng = 0x1234_5678u32;
    let master_amp = volume.clamp(0.05, 0.9) * 19500.0;

    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n_frames =
            ((sample_rate * dur_ms as usize) / 1000).min(max_frames.saturating_sub(frame_idx));
        if n_frames == 0 {
            break;
        }
        total_ms += dur_ms as u64;
        let fade_in = (sample_rate * 4 / 1000).min(n_frames / 4).max(1);
        let fade_out = (sample_rate * 8 / 1000).min(n_frames / 3).max(1);
        let inv_fade_in = 1.0 / (fade_in as f64);
        let inv_fade_out = 1.0 / (fade_out as f64);
        let v_count = ev.count.min(ev.voices.len());
        let mix_gain = if v_count <= 1 {
            1.0
        } else {
            1.0 / libm::sqrt(v_count as f64)
        };

        let mut phases = [0.0f64; 6];
        let mut prev_noise = [0.0f64; 6];
        let mut env_a = [1.0f64; 6];
        let mut env_b = [1.0f64; 6];
        let (out_frames, _) = pcm[frame_idx * 4..(frame_idx + n_frames) * 4].as_chunks_mut::<4>();

        for (i, dst_frame) in out_frames.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for v_idx in 0..v_count {
                let Some(voice) = ev.voices[v_idx] else {
                    continue;
                };
                match voice {
                    HdaSynthVoice::Tone(freq, wave) => {
                        if freq > 20.0 {
                            let env = if i < fade_in {
                                (i as f64) * inv_fade_in
                            } else if i + fade_out > n_frames {
                                ((n_frames - i) as f64) * inv_fade_out
                            } else {
                                1.0
                            };
                            sum += synth_wave_sample(wave, phases[v_idx], &mut rng) * env;
                            phases[v_idx] += freq * inv_sr;
                            if phases[v_idx] >= 1.0 {
                                phases[v_idx] -= 1.0;
                            }
                        }
                    }
                    HdaSynthVoice::Kick => {
                        let f = 42.0 + 135.0 * env_a[v_idx];
                        sum +=
                            libm::sin(phases[v_idx] * core::f64::consts::TAU) * env_b[v_idx] * 1.25;
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                        env_a[v_idx] *= step_k_f;
                        env_b[v_idx] *= step_k_e;
                    }
                    HdaSynthVoice::Snare => {
                        let body = libm::sin(phases[v_idx] * core::f64::consts::TAU) * env_a[v_idx];
                        phases[v_idx] += 195.0 * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                        let n = synth_wave_sample(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.65;
                        prev_noise[v_idx] = n;
                        sum += body * 0.55 + hp * 0.85 * env_b[v_idx];
                        env_a[v_idx] *= step_s_b;
                        env_b[v_idx] *= step_s_n;
                    }
                    HdaSynthVoice::HiHat => {
                        let n = synth_wave_sample(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx];
                        prev_noise[v_idx] = n;
                        sum += hp * 0.55 * env_a[v_idx];
                        env_a[v_idx] *= step_hh;
                    }
                    HdaSynthVoice::Clap => {
                        let n = synth_wave_sample(HdaSynthWave::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.5;
                        prev_noise[v_idx] = n;
                        let t = (i as f64) * inv_sr;
                        let burst = if t < 0.026 {
                            let b = (t * 115.0) - libm::floor(t * 115.0);
                            if b < 0.55 { 1.0 } else { 0.2 }
                        } else {
                            if i == clap_burst_samples || env_a[v_idx] == 1.0 {
                                env_a[v_idx] = libm::exp(-(t - 0.026) * 24.0);
                            }
                            let cur = env_a[v_idx];
                            env_a[v_idx] *= step_clap;
                            cur
                        };
                        sum += hp * 0.85 * burst;
                    }
                    HdaSynthVoice::Tom => {
                        let f = 68.0 + 66.0 * env_a[v_idx];
                        sum += libm::sin(phases[v_idx] * core::f64::consts::TAU) * env_b[v_idx];
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                        env_a[v_idx] *= step_t_f;
                        env_b[v_idx] *= step_t_e;
                    }
                }
            }
            let s = hda_soft_clip_s16le(sum * mix_gain, master_amp);
            let [a, b] = s.to_le_bytes();
            *dst_frame = [a, b, a, b];
        }
        frame_idx += n_frames;
    }

    total_ms
}

// ============================================================================
// 7. Intel AX200 Sorted Command-Version Table, Zero-Copy MPDU & Probe Request
// ============================================================================

/// Packs an AX200 firmware command version entry into one sortable `u32`:
/// `(group << 24) | (cmd << 16) | (cmd_ver << 8) | notif_ver`.
#[inline]
pub const fn ax200_pack_cmd_ver(group: u8, cmd: u8, cmd_ver: u8, notif_ver: u8) -> u32 {
    ((group as u32) << 24) | ((cmd as u32) << 16) | ((cmd_ver as u32) << 8) | (notif_ver as u32)
}

/// Stably sorts and deduplicates packed command version entries by `(group, cmd)` key while
/// keeping the first entry for duplicate keys (matching linear scan first-match semantics).
pub fn ax200_sort_dedup_cmd_versions(packed: &mut Vec<u32>) {
    packed.sort_by_key(|&word| word >> 16);
    packed.dedup_by_key(|word| *word >> 16);
}

/// Looks up `cmd_ver` in O(log N) from a sorted packed command-version slice.
#[inline]
pub fn ax200_lookup_cmd_ver_sorted(sorted: &[u32], group: u8, cmd: u8, unknown: u8) -> u8 {
    let key = ((group as u32) << 8) | (cmd as u32);
    match sorted.binary_search_by_key(&key, |&w| w >> 16) {
        Ok(idx) => ((sorted[idx] >> 8) & 0xFF) as u8,
        Err(_) => unknown,
    }
}

/// Looks up `notif_ver` in O(log N) from a sorted packed command-version slice.
#[inline]
pub fn ax200_lookup_notif_ver_sorted(sorted: &[u32], group: u8, cmd: u8, unknown: u8) -> u8 {
    let key = ((group as u32) << 8) | (cmd as u32);
    match sorted.binary_search_by_key(&key, |&w| w >> 16) {
        Ok(idx) => (sorted[idx] & 0xFF) as u8,
        Err(_) => unknown,
    }
}

/// Returns `false` when an AX200 RX MPDU needs no padding strip, CCMP IV removal, or QoS A-MSDU
/// flag clearing, allowing callers to decapsulate `raw_mpdu` directly with zero extra copy.
#[inline]
pub const fn ax200_mpdu_needs_normalization(
    pad_pos: Option<usize>,
    strip_ccmp_iv: bool,
    clear_amsdu_qos_bit: bool,
) -> bool {
    strip_ccmp_iv || pad_pos.is_some() || clear_amsdu_qos_bit
}

/// Segment offsets and lengths produced by [`ax200_build_scan_probe_req_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200ProbeReqSegments {
    /// Length of the 802.11 Probe Request header + wildcard SSID IE.
    pub mac_header_len: u16,
    /// Offset of the 2.4 GHz band IE segment.
    pub band_2g_off: u16,
    /// Length of the 2.4 GHz band IE segment.
    pub band_2g_len: u16,
    /// Offset of the 5 GHz band IE segment.
    pub band_5g_off: u16,
    /// Length of the 5 GHz band IE segment.
    pub band_5g_len: u16,
    /// Offset of trailing common IEs (length 0).
    pub common_off: u16,
}

/// Encodes an IEEE 802.11 UMAC scan Probe Request template directly into `buf` with zero heap
/// allocations. Returns `None` if `buf` is too small for the encoded IEs.
pub fn ax200_build_scan_probe_req_into(
    mac: [u8; 6],
    ds_param_ie: bool,
    buf: &mut [u8],
) -> Option<Ax200ProbeReqSegments> {
    const RATES_2G: [u8; 8] = [0x82, 0x84, 0x8B, 0x96, 0x0C, 0x12, 0x18, 0x24];
    const XRATES_2G: [u8; 4] = [0x30, 0x48, 0x60, 0x6C];
    const RATES_5G: [u8; 8] = [0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C];

    let need = 26
        + (2 + RATES_2G.len())
        + (2 + XRATES_2G.len())
        + if ds_param_ie { 3 } else { 0 }
        + (2 + RATES_5G.len());
    if buf.len() < need {
        return None;
    }

    buf[0] = 0x40;
    buf[1] = 0x00;
    buf[2] = 0x00;
    buf[3] = 0x00;
    buf[4..10].fill(0xFF);
    buf[10..16].copy_from_slice(&mac);
    buf[16..22].fill(0xFF);
    buf[22] = 0x00;
    buf[23] = 0x00;
    buf[24] = 0;
    buf[25] = 0;
    let mut off = 26usize;

    let b0_start = off;
    buf[off] = 1;
    buf[off + 1] = RATES_2G.len() as u8;
    buf[off + 2..off + 2 + RATES_2G.len()].copy_from_slice(&RATES_2G);
    off += 2 + RATES_2G.len();
    buf[off] = 50;
    buf[off + 1] = XRATES_2G.len() as u8;
    buf[off + 2..off + 2 + XRATES_2G.len()].copy_from_slice(&XRATES_2G);
    off += 2 + XRATES_2G.len();
    if ds_param_ie {
        buf[off] = 3;
        buf[off + 1] = 1;
        buf[off + 2] = 0;
        off += 3;
    }
    let band_2g_len = (off - b0_start) as u16;

    let b1_start = off;
    buf[off] = 1;
    buf[off + 1] = RATES_5G.len() as u8;
    buf[off + 2..off + 2 + RATES_5G.len()].copy_from_slice(&RATES_5G);
    off += 2 + RATES_5G.len();
    let band_5g_len = (off - b1_start) as u16;

    Some(Ax200ProbeReqSegments {
        mac_header_len: 26,
        band_2g_off: b0_start as u16,
        band_2g_len,
        band_5g_off: b1_start as u16,
        band_5g_len,
        common_off: off as u16,
    })
}

// ============================================================================
// 8. IOMMU Single-Pass NVIDIA Slot Collector & Non-Clearing JSON Appenders
// ============================================================================

/// Collects every PCI function sharing a `(bus, dev)` slot with any device whose vendor matches
/// `nvidia_vendor` into `out` via an arbitrary device slice and field extractor. Skips the second
/// pass completely when no NVIDIA device is present.
#[inline]
pub fn collect_nvidia_slot_bdfs_by<T, const N: usize>(
    devices: &[T],
    nvidia_vendor: u16,
    mut extract: impl FnMut(&T) -> (u8, u8, u8, u16),
    out: &mut InlineBdfSet<N>,
) {
    let mut nv_slots = [(0u8, 0u8); 16];
    let mut nv_count = 0usize;
    for item in devices {
        let (bus, dev, _func, vendor) = extract(item);
        if vendor == nvidia_vendor
            && !nv_slots[..nv_count].contains(&(bus, dev))
            && nv_count < nv_slots.len()
        {
            nv_slots[nv_count] = (bus, dev);
            nv_count += 1;
        }
    }
    if nv_count == 0 {
        return;
    }
    for item in devices {
        let (bus, dev, func, _) = extract(item);
        if nv_slots[..nv_count].contains(&(bus, dev)) {
            let _ = out.insert_unique((bus, dev, func));
        }
    }
}

/// Collects every PCI function sharing a `(bus, dev)` slot with any `(bus, dev, func, vendor)`
/// tuple matching `nvidia_vendor` into `out`.
#[inline]
pub fn collect_nvidia_slot_bdfs<const N: usize>(
    devices: &[(u8, u8, u8, u16)],
    nvidia_vendor: u16,
    out: &mut InlineBdfSet<N>,
) {
    collect_nvidia_slot_bdfs_by(devices, nvidia_vendor, |&d| d, out);
}

/// View for non-clearing JSON serialization of one PCI function entry inside a larger JSON object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IommuPciFuncJsonView {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// 16-bit PCI vendor ID.
    pub vendor: u16,
    /// 16-bit PCI device ID.
    pub device: u16,
    /// Whether the PCIe capability advertises FLReset+.
    pub flr_supported: bool,
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [HEX[(v >> 4) as usize], HEX[(v & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u16(out: &mut String, v: u16) {
    push_hex_u8(out, (v >> 8) as u8);
    push_hex_u8(out, v as u8);
}

/// Appends a quoted PCI `BB:DD.F` string (e.g. `"01:00.0"`) onto `out` WITHOUT clearing `out`.
#[inline]
pub fn append_pci_bdf_json_into(bus: u8, dev: u8, func: u8, out: &mut String) {
    out.push('"');
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    let f = func & 0x7;
    out.push((b'0' + f) as char);
    out.push('"');
}

/// Appends a compact PCI function JSON object onto `out` WITHOUT clearing `out`, safe for
/// embedding inside larger JSON arrays or objects.
#[inline]
pub fn append_iommu_pci_func_json_into(view: IommuPciFuncJsonView, out: &mut String) {
    out.push_str("{\"bdf\":");
    append_pci_bdf_json_into(view.bus, view.dev, view.func, out);
    out.push_str(",\"vendor\":\"0x");
    push_hex_u16(out, view.vendor);
    out.push_str("\",\"device\":\"0x");
    push_hex_u16(out, view.device);
    out.push_str("\",\"flr\":");
    out.push_str(if view.flr_supported { "true" } else { "false" });
    out.push('}');
}
