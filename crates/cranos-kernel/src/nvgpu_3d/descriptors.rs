use alloc::vec::Vec;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    encode_tic_2d_words, encode_tsc_words, encode_turing_tex_pools_words, words_to_le_bytes_32,
};

use super::regs::{
    TIC_FMT_A8B8G8R8, TIC_FMT_R8, TIC_SRC_A, TIC_SRC_B, TIC_SRC_G, TIC_SRC_ONE_FLOAT, TIC_SRC_R,
    TIC_SRC_ZERO, TIC_TYPE_UNORM,
};
#[cfg(feature = "wgpu-custom")]
use super::regs::{TIC_FMT_R32, TIC_TYPE_FLOAT};

/// 32-byte Turing Texture Image Control (`TIC` v2) hardware descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TicDesc {
    pub words: [u32; 8],
}

impl TicDesc {
    /// Builds a pitch-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` and `pitch_bytes` 32-byte aligned).
    pub const fn pitch_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        pitch_bytes: u32,
        bgra_swizzle: bool,
    ) -> Self {
        let (x, z) = if bgra_swizzle {
            (TIC_SRC_B, TIC_SRC_R)
        } else {
            (TIC_SRC_R, TIC_SRC_B)
        };
        Self {
            words: encode_tic_2d_words(
                TIC_FMT_A8B8G8R8,
                TIC_TYPE_UNORM,
                [x, TIC_SRC_G, z, TIC_SRC_A],
                gpu_va,
                width,
                height,
                pitch_bytes,
                false,
            ),
        }
    }

    /// Builds a pitch-linear 2D single-channel `R8Unorm` `TIC` v2 descriptor swizzled to `(R, 0, 0, 1)`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub const fn pitch_2d_r8(gpu_va: u64, width: u32, height: u32, pitch_bytes: u32) -> Self {
        Self {
            words: encode_tic_2d_words(
                TIC_FMT_R8,
                TIC_TYPE_UNORM,
                [TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT],
                gpu_va,
                width,
                height,
                pitch_bytes,
                false,
            ),
        }
    }

    /// Builds a block-linear 2D single-channel `R8Unorm` `TIC` v2 descriptor swizzled to `(R, 0, 0, 1)`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub const fn block_linear_2d_r8(
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
    ) -> Self {
        Self {
            words: encode_tic_2d_words(
                TIC_FMT_R8,
                TIC_TYPE_UNORM,
                [TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT],
                gpu_va,
                width,
                height,
                gob_height_log2,
                true,
            ),
        }
    }

    /// Builds a block-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` 512-byte aligned).
    pub const fn block_linear_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
        bgra_swizzle: bool,
    ) -> Self {
        let (x, z) = if bgra_swizzle {
            (TIC_SRC_B, TIC_SRC_R)
        } else {
            (TIC_SRC_R, TIC_SRC_B)
        };
        Self {
            words: encode_tic_2d_words(
                TIC_FMT_A8B8G8R8,
                TIC_TYPE_UNORM,
                [x, TIC_SRC_G, z, TIC_SRC_A],
                gpu_va,
                width,
                height,
                gob_height_log2,
                true,
            ),
        }
    }

    /// Builds a block-linear 2D `R32Float` `TIC` v2 descriptor for sampling `Depth32Float` targets.
    #[cfg(feature = "wgpu-custom")]
    pub const fn block_linear_2d_r32f(
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
    ) -> Self {
        Self {
            words: encode_tic_2d_words(
                TIC_FMT_R32,
                TIC_TYPE_FLOAT,
                [TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT],
                gpu_va,
                width,
                height,
                gob_height_log2,
                true,
            ),
        }
    }

    #[inline]
    pub const fn to_bytes(self) -> [u8; 32] {
        words_to_le_bytes_32(&self.words)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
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
    pub const fn new(
        addr_u: SamplerAddress,
        addr_v: SamplerAddress,
        mag: SamplerFilter,
        min: SamplerFilter,
        mip_linear: bool,
    ) -> Self {
        Self {
            words: encode_tsc_words(
                addr_u as u32,
                addr_v as u32,
                SamplerAddress::ClampToEdge as u32,
                mag as u32,
                min as u32,
                mip_linear,
            ),
        }
    }

    /// Enables hardware shadow depth comparison (`cl9097tex.h` `ZC_NEVER = 0 .. ZC_ALWAYS = 7`).
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub const fn with_depth_compare(mut self, func: u32) -> Self {
        self.words[0] |= (1 << 9) | ((func & 0x7) << 10);
        self
    }

    #[inline]
    pub const fn to_bytes(self) -> [u8; 32] {
        words_to_le_bytes_32(&self.words)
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
    // Match Mesa NVK nvk_queue.c: program header/sampler pools on both 0xC5C0 and 0xC597 subchannels.
    let words = encode_turing_tex_pools_words(tic_va, tic_max_index, tsc_va, tsc_max_index);
    pb.extend_from_slice(&words);
}
