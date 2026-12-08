//! Bare-metal Turing `TURING_A` (`0xC597`) 3D graphics engine primitives (Phase 2).
//!
//! Hardware method offsets and descriptor bitfields follow NVIDIA's official
//! open-gpu-doc `clc597.h` and `clc597tex.h` Turing (`sm_75`) specifications:
//! - `TicDesc`: 32-byte `NVC597_TEXHEAD` v2 Texture Image Control descriptors for
//!   both pitch-linear (`HEADER_VERSION=2`) and block-linear (`HEADER_VERSION=3`) 2D surfaces.
//! - `TscDesc`: 32-byte `NVC597_TEXSAMP` Texture Sampler Control descriptors
//!   (wrap/mirror/clamp addressing, point/linear mag/min/mip filtering).
//! - `GraphicsPipelineState`: viewport, scissor, ROP alpha blend, depth test/write,
//!   and MSAA sample count pushbuffer state emission on subchannel `0`.
//! - `clear_color_target_pitch`: real `0xC597` ROP hardware color clear into a
//!   VRAM surface (such as the free upper slice of `GOP_VRAM_RESERVE`, `0 MiB` LLM cost).
//! - `run_clear_and_tex_probe`: allocates `0xC597`, uploads linear + block-linear `TIC`
//!   and `TSC` pools, invalidates texture/sampler caches, binds pipeline state, runs a
//!   hardware `64x64` `RGBA8` `CLEAR_SURFACE`, and verifies every pixel over DMA readback.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::nvgpu_exec::{self, ComputeState, nvm_hdr};
use crate::nvgpu_ui;
use crate::vram_arbiter;

const SUBC_3D: u32 = 0;

// Official `clc597.h` method offsets (Turing `0xC597`).
const NVC597_WAIT_FOR_IDLE: u32 = 0x0110;
const NVC597_SET_COLOR_TARGET_A_0: u32 = 0x0800;
const NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8: u32 = 0x0000_00D5;
#[allow(dead_code)]
const NVC597_SET_COLOR_TARGET_FORMAT_V_A8R8G8B8: u32 = 0x0000_00CF;
const NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH: u32 = 1 << 12;
const NVC597_SET_VIEWPORT_SCALE_X_0: u32 = 0x0A00;
const NVC597_SET_VIEWPORT_OFFSET_X_0: u32 = 0x0A0C;
const NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0: u32 = 0x0C00;
const NVC597_SET_COLOR_CLEAR_VALUE_0: u32 = 0x0D80;
const NVC597_SET_SCISSOR_ENABLE_0: u32 = 0x0E00;
const NVC597_SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0FF4;
const NVC597_SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
const NVC597_FLUSH_PENDING_WRITES: u32 = 0x1144;
const NVC597_SET_CT_SELECT: u32 = 0x121C;
const NVC597_SET_DEPTH_TEST: u32 = 0x12CC;
const NVC597_SET_DEPTH_WRITE: u32 = 0x12E8;
const NVC597_SET_BLEND_COLOR_SOURCE_COEFF: u32 = 0x1344;
const NVC597_SET_BLEND_0: u32 = 0x1360;
const NVC597_INVALIDATE_SAMPLER_CACHE_NO_WFI: u32 = 0x1424;
const NVC597_INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: u32 = 0x1428;
const NVC597_SET_TEX_SAMPLER_POOL_A: u32 = 0x155C;
const NVC597_SET_TEX_HEADER_POOL_A: u32 = 0x1574;
const NVC597_SET_ANTI_ALIAS: u32 = 0x15D0;
const NVC597_CLEAR_SURFACE: u32 = 0x19D0;

// Official `clc597.h` OGL blend coefficients.
const OGL_SRC_ALPHA: u32 = 0x4302;
const OGL_ONE_MINUS_SRC_ALPHA: u32 = 0x4303;

// Official `clc597tex.h` constants.
const TIC_FMT_A8B8G8R8: u32 = 0x08;
const TIC_TYPE_UNORM: u32 = 0x02;
const TIC_SRC_R: u32 = 0x02;
const TIC_SRC_G: u32 = 0x03;
const TIC_SRC_B: u32 = 0x04;
const TIC_SRC_A: u32 = 0x05;
const TIC_VER_PITCH: u32 = 0x02;
const TIC_VER_BLOCKLINEAR: u32 = 0x03;
const TIC_TEX_2D: u32 = 0x01;
const TIC_TEX_2D_NO_MIPMAP: u32 = 0x07;

/// 32-byte Turing Texture Image Control (`TIC` v2) hardware descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TicDesc {
    pub words: [u32; 8],
}

impl TicDesc {
    fn set_bits(&mut self, hi: u32, lo: u32, val: u32) {
        let wi = (lo / 32) as usize;
        let shift = lo % 32;
        let width = hi - lo + 1;
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        self.words[wi] = (self.words[wi] & !(mask << shift)) | ((val & mask) << shift);
    }

    fn init_rgba8_header(bgra_swizzle: bool) -> Self {
        let mut d = Self { words: [0u32; 8] };
        d.set_bits(6, 0, TIC_FMT_A8B8G8R8);
        d.set_bits(9, 7, TIC_TYPE_UNORM);
        d.set_bits(12, 10, TIC_TYPE_UNORM);
        d.set_bits(15, 13, TIC_TYPE_UNORM);
        d.set_bits(18, 16, TIC_TYPE_UNORM);
        let (x, z) = if bgra_swizzle {
            (TIC_SRC_B, TIC_SRC_R)
        } else {
            (TIC_SRC_R, TIC_SRC_B)
        };
        d.set_bits(21, 19, x);
        d.set_bits(24, 22, TIC_SRC_G);
        d.set_bits(27, 25, z);
        d.set_bits(30, 28, TIC_SRC_A);
        d
    }

    /// Builds a pitch-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` and `pitch_bytes` 32-byte aligned).
    pub fn pitch_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        pitch_bytes: u32,
        bgra_swizzle: bool,
    ) -> Self {
        let mut d = Self::init_rgba8_header(bgra_swizzle);
        d.set_bits(63, 37, ((gpu_va as u32) >> 5) & 0x07FF_FFFF);
        d.set_bits(80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        d.set_bits(87, 85, TIC_VER_PITCH);
        d.set_bits(111, 96, (pitch_bytes >> 5) & 0xFFFF);
        d.set_bits(144, 128, width.saturating_sub(1) & 0x1_FFFF);
        d.set_bits(154, 151, TIC_TEX_2D_NO_MIPMAP);
        d.set_bits(175, 160, height.saturating_sub(1) & 0xFFFF);
        d.set_bits(191, 191, 1); // NORMALIZED_COORDS
        d
    }

    /// Builds a block-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` 512-byte aligned).
    pub fn block_linear_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
        bgra_swizzle: bool,
    ) -> Self {
        let mut d = Self::init_rgba8_header(bgra_swizzle);
        d.set_bits(63, 41, ((gpu_va as u32) >> 9) & 0x007F_FFFF);
        d.set_bits(80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        d.set_bits(87, 85, TIC_VER_BLOCKLINEAR);
        d.set_bits(98, 96, 0); // ONE_GOB width
        d.set_bits(101, 99, gob_height_log2.min(5));
        d.set_bits(104, 102, 0); // ONE_GOB depth
        d.set_bits(144, 128, width.saturating_sub(1) & 0x1_FFFF);
        d.set_bits(154, 151, TIC_TEX_2D);
        d.set_bits(175, 160, height.saturating_sub(1) & 0xFFFF);
        d.set_bits(191, 191, 1); // NORMALIZED_COORDS
        d
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, w) in self.words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum SamplerAddress {
    Wrap = 0,
    Mirror = 1,
    ClampToEdge = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerFilter {
    Nearest = 1,
    Linear = 2,
}

/// 32-byte Turing Texture Sampler Control (`TSC`) hardware descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TscDesc {
    pub words: [u32; 8],
}

impl TscDesc {
    pub fn new(
        addr_u: SamplerAddress,
        addr_v: SamplerAddress,
        mag: SamplerFilter,
        min: SamplerFilter,
        mip_linear: bool,
    ) -> Self {
        let mut words = [0u32; 8];
        let au = addr_u as u32;
        let av = addr_v as u32;
        let ap = SamplerAddress::ClampToEdge as u32;
        words[0] = au | (av << 3) | (ap << 6);
        let mip = if mip_linear { 3u32 } else { 1u32 }; // MIP_LINEAR vs MIP_NONE
        words[1] = (mag as u32) | ((min as u32) << 4) | (mip << 6);
        Self { words }
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, w) in self.words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Minimal Turing `0xC597` graphics pipeline state snapshot for pushbuffer emission.
#[derive(Clone, Copy, Debug)]
pub struct GraphicsPipelineState {
    pub width: u32,
    pub height: u32,
    pub alpha_blend: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub msaa_mode: u32, // 0 = 1x1
}

impl GraphicsPipelineState {
    pub fn emit_pushbuffer(&self, pb: &mut Vec<u32>) {
        let half_w = (self.width as f32) * 0.5;
        let half_h = (self.height as f32) * 0.5;
        pb.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_X_0, 3),
            half_w.to_bits(),
            (-half_h).to_bits(),
            0.5f32.to_bits(),
            nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_OFFSET_X_0, 3),
            half_w.to_bits(),
            half_h.to_bits(),
            0.5f32.to_bits(),
            nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0, 2),
            self.width << 16,
            self.height << 16,
            nvm_hdr(SUBC_3D, NVC597_SET_SCISSOR_ENABLE_0, 3),
            1,
            self.width << 16,
            self.height << 16,
            nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_TEST, 1),
            self.depth_test as u32,
            nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_WRITE, 1),
            self.depth_write as u32,
            nvm_hdr(SUBC_3D, NVC597_SET_BLEND_0, 1),
            self.alpha_blend as u32,
            nvm_hdr(SUBC_3D, NVC597_SET_ANTI_ALIAS, 1),
            self.msaa_mode & 0xF,
        ]);
        if self.alpha_blend {
            pb.extend_from_slice(&[
                nvm_hdr(SUBC_3D, NVC597_SET_BLEND_COLOR_SOURCE_COEFF, 2),
                OGL_SRC_ALPHA,
                OGL_ONE_MINUS_SRC_ALPHA,
            ]);
        }
    }
}

/// Emits `NVC597` pushbuffer methods binding `TIC` and `TSC` descriptor pools and invalidating caches.
pub fn emit_bind_tex_pools(
    pb: &mut Vec<u32>,
    tic_va: u64,
    tic_max_index: u32,
    tsc_va: u64,
    tsc_max_index: u32,
) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_TEX_HEADER_POOL_A, 3),
        (tic_va >> 32) as u32,
        tic_va as u32,
        tic_max_index & 0x3F_FFFF,
        nvm_hdr(SUBC_3D, NVC597_SET_TEX_SAMPLER_POOL_A, 3),
        (tsc_va >> 32) as u32,
        tsc_va as u32,
        tsc_max_index & 0xF_FFFF,
        nvm_hdr(SUBC_3D, NVC597_INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_INVALIDATE_SAMPLER_CACHE_NO_WFI, 1),
        0,
    ]);
}

/// Issues a hardware `TURING_A` (`0xC597`) `CLEAR_SURFACE` on a pitch-linear `RGBA8` VRAM surface.
pub fn clear_color_target_pitch(
    st: &mut ComputeState,
    dst_va: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    rgba: [f32; 4],
    extra_setup: Option<&[u32]>,
) -> Result<u32, String> {
    st.ensure_turing_3d()?;
    let mut pb = Vec::with_capacity(64);
    if let Some(setup) = extra_setup {
        pb.extend_from_slice(setup);
    }
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_SURFACE_CLIP_HORIZONTAL, 2),
        (width & 0xFFFF) << 16,
        (height & 0xFFFF) << 16,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_TARGET_A_0, 9),
        (dst_va >> 32) as u32,
        dst_va as u32,
        pitch_bytes, // Pitch-linear width field takes byte stride on Turing 0xC597
        height,
        NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8,
        NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH,
        1, // third_dimension
        0, // array_pitch
        0, // layer
        nvm_hdr(SUBC_3D, NVC597_SET_CT_SELECT, 1),
        1, // TARGET_COUNT=1, TARGET0=0
        nvm_hdr(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_CLEAR_VALUE_0, 4),
        rgba[0].to_bits(),
        rgba[1].to_bits(),
        rgba[2].to_bits(),
        rgba[3].to_bits(),
        nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1),
        (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5), // R|G|B|A, MRT 0
        nvm_hdr(SUBC_3D, NVC597_FLUSH_PENDING_WRITES, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
        0,
    ]);
    st.submit_gr_sync(&pb, 2000, "turing_3d_clear")
}

/// End-to-end hardware test inside `GOP_VRAM_RESERVE` (`0 MiB` LLM cost):
/// binds `TIC` (linear + block-linear) & `TSC` descriptor pools, emits pipeline state,
/// performs a `64x64` `RGBA8` `0xC597` ROP clear, and checks every pixel via DMA readback.
pub fn run_clear_and_tex_probe() -> Result<String, String> {
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch or not initialized"));
    }
    let (scratch_va, scratch_bytes) = nvgpu_ui::gop_scratch_region()
        .ok_or_else(|| String::from("GOP reserve scratch region unavailable"))?;
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4; // 256 B
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0x1000 + RT_BYTES as u64; // 20 KiB near end of GOP scratch
    if scratch_bytes < TOTAL_NEED + 0x1000 {
        return Err(String::from("GOP reserve scratch too small for 3D clear probe"));
    }
    // Use the tail of GOP scratch so early UI bump allocations stay undisturbed.
    let base_va = (scratch_va + scratch_bytes - TOTAL_NEED) & !0xFFF;
    let tic_va = base_va; // 256-byte aligned
    let tsc_va = base_va + 0x400; // 256-byte aligned
    let rt_va = base_va + 0x1000; // 4096-byte aligned (also >= 512B for block-linear TIC)

    let tic_pitch = TicDesc::pitch_2d_rgba8(rt_va, W, H, PITCH, false);
    let tic_bl = TicDesc::block_linear_2d_rgba8(rt_va, W, H, 1, true);
    let tsc_nearest = TscDesc::new(
        SamplerAddress::ClampToEdge,
        SamplerAddress::ClampToEdge,
        SamplerFilter::Nearest,
        SamplerFilter::Nearest,
        false,
    );
    let tsc_linear = TscDesc::new(
        SamplerAddress::Wrap,
        SamplerAddress::Wrap,
        SamplerFilter::Linear,
        SamplerFilter::Linear,
        true,
    );

    let mut tic_pool = [0u8; 64];
    tic_pool[0..32].copy_from_slice(&tic_pitch.to_bytes());
    tic_pool[32..64].copy_from_slice(&tic_bl.to_bytes());
    let mut tsc_pool = [0u8; 64];
    tsc_pool[0..32].copy_from_slice(&tsc_nearest.to_bytes());
    tsc_pool[32..64].copy_from_slice(&tsc_linear.to_bytes());

    let zeros = vec![0u8; RT_BYTES];
    let mut readback = vec![0u8; RT_BYTES];
    let rgba = [0x40 as f32 / 255.0, 0x80 as f32 / 255.0, 1.0, 1.0];
    let want: [u8; 4] = [0x40, 0x80, 0xFF, 0xFF];

    let sem = nvgpu_exec::with_compute(|st| {
        st.upload_bytes_to_vram(tic_va, &tic_pool)?;
        st.upload_bytes_to_vram(tsc_va, &tsc_pool)?;
        st.upload_bytes_to_vram(rt_va, &zeros)?;
        let mut setup = Vec::with_capacity(40);
        emit_bind_tex_pools(&mut setup, tic_va, 1, tsc_va, 1);
        GraphicsPipelineState {
            width: W,
            height: H,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut setup);
        let seq = clear_color_target_pitch(st, rt_va, W, H, PITCH, rgba, Some(&setup))?;
        st.download_bytes_from_vram(rt_va, &mut readback)?;
        Ok(seq)
    })?;

    let mut mismatches = 0usize;
    let first = [readback[0], readback[1], readback[2], readback[3]];
    for px in readback.chunks_exact(4) {
        if px != want {
            mismatches += 1;
        }
    }
    let exact = mismatches == 0;
    Ok(format!(
        "{{\"ok\":{},\"class\":\"0xC597\",\"size\":\"{}x{}\",\"tic_entries\":2,\"tsc_entries\":2,\"sem\":{},\"first_rgba\":[{},{},{},{}],\"want_rgba\":[{},{},{},{}],\"mismatches\":{},\"llm_vram_mib\":0}}\n",
        exact, W, H, sem, first[0], first[1], first[2], first[3], want[0], want[1], want[2], want[3], mismatches
    ))
}
