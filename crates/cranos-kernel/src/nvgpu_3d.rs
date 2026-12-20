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

use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec::{self, ComputeState, nvm_hdr};
use crate::nvgpu_ui;
use crate::vram_arbiter;

const SUBC_3D: u32 = 0;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const SUBC_COMPUTE: u32 = 1;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC5C0_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;

// Official `clc597.h` method offsets (Turing `0xC597`).
const NVC597_WAIT_FOR_IDLE: u32 = 0x0110;
const NVC597_SET_API_MANDATED_EARLY_Z: u32 = 0x0210;
const NVC597_SET_INSTANCE_COUNT: u32 = 0x0220;
const NVC597_SET_INDEX_BUFFER_SIZE_A: u32 = 0x0238;
const NVC597_SET_RENDER_ENABLE_CONTROL: u32 = 0x030C;
const NVC597_SET_SUBTILING_PERF_KNOB_A: u32 = 0x0360;
const NVC597_SET_RASTER_ENABLE: u32 = 0x037C;
const NVC597_SET_VERTEX_STREAM_SIZE_A_0: u32 = 0x0600;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC597_SET_SHADER_LOCAL_MEMORY_WINDOW: u32 = 0x077C;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC597_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
const NVC597_SET_COLOR_TARGET_A_0: u32 = 0x0800;
const NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8: u32 = 0x0000_00D5;
#[allow(dead_code)]
const NVC597_SET_COLOR_TARGET_FORMAT_V_A8R8G8B8: u32 = 0x0000_00CF;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC597_SET_COLOR_TARGET_FORMAT_V_R8: u32 = 0x0000_00F3;
const NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH: u32 = 1 << 12;
const NVC597_SET_VIEWPORT_SCALE_X_0: u32 = 0x0A00;
const NVC597_SET_VIEWPORT_OFFSET_X_0: u32 = 0x0A0C;
const NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0: u32 = 0x0C00;
const NVC597_SET_VERTEX_ARRAY_START: u32 = 0x0D74;
const NVC597_SET_VIEWPORT_Z_CLIP: u32 = 0x0D7C;
const NVC597_SET_COLOR_CLEAR_VALUE_0: u32 = 0x0D80;
const NVC597_SET_Z_CLEAR_VALUE: u32 = 0x0D90;
const NVC597_SET_STENCIL_CLEAR_VALUE: u32 = 0x0DA0;
const NVC597_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x0DA4;
const NVC597_SET_FRONT_POLYGON_MODE: u32 = 0x0DAC;
const NVC597_SET_WINDOW_OFFSET_X: u32 = 0x0DF8;
const NVC597_SET_SCISSOR_ENABLE_0: u32 = 0x0E00;
const NVC597_SET_POST_Z_PS_IMASK: u32 = 0x0F1C;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const NVC597_SET_VERTEX_STREAM_SUBSTITUTE_A: u32 = 0x0F84;
const NVC597_SET_SINGLE_CT_WRITE_CONTROL: u32 = 0x0F90;
const NVC597_SET_CT_MRT_ENABLE: u32 = 0x0FAC;
const NVC597_SET_SAMPLE_MASK_X0_Y0: u32 = 0x0FBC;
const NVC597_SET_ZT_A: u32 = 0x0FE0;
const NVC597_SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0FF4;
const NVC597_SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
const NVC597_SET_VERTEX_ID_BASE: u32 = 0x1118;
const NVC597_SET_POST_PS_INITIAL_COVERAGE: u32 = 0x1138;
const NVC597_FLUSH_PENDING_WRITES: u32 = 0x1144;
const NVC597_SET_VERTEX_ATTRIBUTE_A_0: u32 = 0x1160;
const NVC597_SET_ZT_SPARSE: u32 = 0x1208;
const NVC597_SET_CT_SELECT: u32 = 0x121C;
const NVC597_SET_ZT_SIZE_A: u32 = 0x1228;
const NVC597_SET_SAMPLER_BINDING: u32 = 0x1234;
const NVC597_INVALIDATE_SAMPLER_CACHE: u32 = 0x1330;
const NVC597_INVALIDATE_TEXTURE_HEADER_CACHE: u32 = 0x1334;
const NVC597_INVALIDATE_TEXTURE_DATA_CACHE: u32 = 0x1338;
const NVC597_SET_DEPTH_TEST: u32 = 0x12CC;
const NVC597_SET_DEPTH_WRITE: u32 = 0x12E8;
const NVC597_SET_ALPHA_TEST: u32 = 0x12EC;
const NVC597_SET_DEPTH_FUNC: u32 = 0x130C;
const NVC597_SET_BLEND_SEPARATE_FOR_ALPHA: u32 = 0x133C;
const NVC597_SET_BLEND_COLOR_SOURCE_COEFF: u32 = 0x1344;
const NVC597_SET_BLEND_ALPHA_DEST_COEFF: u32 = 0x1358;
const NVC597_SET_BLEND_0: u32 = 0x1360;
const NVC597_SET_STENCIL_TEST: u32 = 0x1380;
const NVC597_SET_WINDOW_ORIGIN: u32 = 0x13AC;
const NVC597_SET_GLOBAL_BASE_VERTEX_INDEX: u32 = 0x1434;
const NVC597_SET_PS_WARP_WATERMARKS: u32 = 0x1450;
const NVC597_SET_ANTI_ALIAS_ENABLE: u32 = 0x1534;
const NVC597_SET_ZT_SELECT: u32 = 0x1538;
const NVC597_SET_RENDER_ENABLE_C: u32 = 0x1558;
const NVC597_SET_TEX_SAMPLER_POOL_A: u32 = 0x155C;
const NVC597_SET_TEX_HEADER_POOL_A: u32 = 0x1574;
const NVC597_SET_RT_LAYER: u32 = 0x15CC;
const NVC597_SET_ANTI_ALIAS: u32 = 0x15D0;
const NVC597_SET_EDGE_FLAG: u32 = 0x15E4;
const NVC597_END: u32 = 0x1614;
const NVC597_BEGIN: u32 = 0x1618;
const NVC597_SET_DA_OUTPUT: u32 = 0x164C;
const NVC597_SET_POINT_CENTER_MODE: u32 = 0x165C;
const NVC597_SET_ZT_LAYER: u32 = 0x179C;
const NVC597_SET_INDEX_BUFFER_A: u32 = 0x17C8;
const NVC597_SET_INDEX_BUFFER_E: u32 = 0x17D8;
const NVC597_SET_INDEX_BUFFER_F: u32 = 0x17DC;
const NVC597_SET_VERTEX_STREAM_INSTANCE_A_0: u32 = 0x1880;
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
const NVC597_SET_VERTEX_STREAM_A_FORMAT_0: u32 = 0x1C00;
const NVC597_SET_PIPELINE_SHADER_0: u32 = 0x2000;
const NVC597_SET_PIPELINE_REGISTER_COUNT_0: u32 = 0x200C;
const NVC597_SET_PIPELINE_PROGRAM_ADDRESS_A_0: u32 = 0x2014;
const NVC597_SET_CONSTANT_BUFFER_SELECTOR_A: u32 = 0x2380;
const NVC597_BIND_GROUP_CONSTANT_BUFFER_0: u32 = 0x2410;

pub const SHADER_TYPE_VERTEX: u32 = 1;
pub const SHADER_TYPE_PIXEL: u32 = 5;
pub const BIND_GROUP_VERTEX: u32 = 0;
pub const BIND_GROUP_PIXEL: u32 = 4;
pub const BEGIN_OP_TRIANGLES: u32 = 4;
const POLYGON_MODE_FILL: u32 = 0x1B02;
pub const ATTR_FMT_R32_G32_B32_A32: u32 = 0x01;
pub const ATTR_FMT_R32_G32: u32 = 0x04;
pub const ATTR_NUM_FLOAT: u32 = 0x07;
const INV_SHADER_ALL: u32 = (1 << 0) | (1 << 4) | (1 << 12);
const CRNV_MAGIC: u32 = 0x564E_5243;
const CRNP_MAGIC: u32 = 0x504E_5243;

#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const ZT_FORMAT_ZF32: u32 = 0x0A;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const ZT_FORMAT_Z16: u32 = 0x13;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const ZT_FORMAT_S8Z24: u32 = 0x16;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const ZT_FORMAT_X8Z24: u32 = 0x15;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const ZT_FORMAT_ZF32_X24S8: u32 = 0x19;

/// Computes the 64-bit FNV-1a digest matching `scripts/compile_cranpose_shaders.py`.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Returns `true` when `sm` names an NVIDIA SM generation handled by `scripts/cranos_nak_compile.c`.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const fn is_supported_sm(sm: u32) -> bool {
    matches!(sm, 75 | 80 | 86 | 89 | 90 | 100 | 120)
}

/// Validated `CRNP` v1 or v2 packed shader archive header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct CrnpHeader {
    pub version: u32,
    pub sm: u32,
    pub compiler_id: u64,
    pub entry_count: usize,
}

/// Unified lookup key for one compiled shader stage inside a `CRNP` archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct CrnpStageKey {
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub entry_hash: u64,
}

/// Computes the canonical sorted FNV-1a-64 override hash matching
/// `cranpose_ui_graphics::runtime_shader_overrides_hash` (`0` when empty).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn canonical_overrides_hash(constants: &[(&str, f64)]) -> u64 {
    if constants.is_empty() {
        return 0;
    }
    let mut sorted: Vec<(&str, f64)> = Vec::with_capacity(constants.len());
    for &(name, value) in constants {
        match sorted.binary_search_by_key(&name, |&(existing, _)| existing) {
            Ok(idx) => sorted[idx].1 = value,
            Err(idx) => sorted.insert(idx, (name, value)),
        }
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (name, value) in sorted {
        for byte in name
            .bytes()
            .chain(core::iter::once(0u8))
            .chain(value.to_bits().to_le_bytes())
        {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Validates a packed `CRNP` v1 or v2 shader archive header.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn crnp_header(pack: &[u8]) -> Option<CrnpHeader> {
    if pack.len() < 16 {
        return None;
    }
    let rd32 = |o: usize| u32::from_le_bytes([pack[o], pack[o + 1], pack[o + 2], pack[o + 3]]);
    if rd32(0) != CRNP_MAGIC {
        return None;
    }
    let version = rd32(4);
    let sm = rd32(8);
    if !is_supported_sm(sm) {
        return None;
    }
    let entry_count = rd32(12) as usize;
    let (header_bytes, entry_bytes, compiler_id) = match version {
        1 => (16usize, 24usize, 0u64),
        2 => {
            let cid_slice: [u8; 8] = pack.get(16..24)?.try_into().ok()?;
            (24usize, 32usize, u64::from_le_bytes(cid_slice))
        }
        _ => return None,
    };
    let table_end = header_bytes.checked_add(entry_count.checked_mul(entry_bytes)?)?;
    (pack.len() >= table_end).then_some(CrnpHeader {
        version,
        sm,
        compiler_id,
        entry_count,
    })
}

/// Validates a packed `CRNP` shader archive header and returns its entry count.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
#[allow(dead_code)]
pub fn crnp_entry_count(pack: &[u8]) -> Option<usize> {
    crnp_header(pack).map(|hdr| hdr.entry_count)
}

/// Looks up one raw `CRNV` v1 blob inside a `CRNP` v1 or v2 archive by unified stage key.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn lookup_crnp_key(pack: &[u8], key: CrnpStageKey) -> Option<&[u8]> {
    let hdr = crnp_header(pack)?;
    if hdr.version == 1 {
        if key.overrides_hash != 0 {
            return None;
        }
        for i in 0..hdr.entry_count {
            let base = 16 + i * 24;
            let wh = u64::from_le_bytes(pack[base..base + 8].try_into().ok()?);
            let eh = u64::from_le_bytes(pack[base + 8..base + 16].try_into().ok()?);
            if wh == key.source_hash && eh == key.entry_hash {
                let off = u32::from_le_bytes(pack[base + 16..base + 20].try_into().ok()?) as usize;
                let len = u32::from_le_bytes(pack[base + 20..base + 24].try_into().ok()?) as usize;
                let end = off.checked_add(len)?;
                return pack.get(off..end);
            }
        }
        return None;
    }
    for i in 0..hdr.entry_count {
        let base = 24 + i * 32;
        let sh = u64::from_le_bytes(pack[base..base + 8].try_into().ok()?);
        let oh = u64::from_le_bytes(pack[base + 8..base + 16].try_into().ok()?);
        let eh = u64::from_le_bytes(pack[base + 16..base + 24].try_into().ok()?);
        if sh == key.source_hash && oh == key.overrides_hash && eh == key.entry_hash {
            let off = u32::from_le_bytes(pack[base + 24..base + 28].try_into().ok()?) as usize;
            let len = u32::from_le_bytes(pack[base + 28..base + 32].try_into().ok()?) as usize;
            let end = off.checked_add(len)?;
            return pack.get(off..end);
        }
    }
    None
}

/// Encodes `(CrnpStageKey, crnv_bytes)` entries into a `CRNP` v2 archive bound to `sm` and `compiler_id`.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn encode_crnp_v2_pack(sm: u32, compiler_id: u64, entries: &[(CrnpStageKey, &[u8])]) -> Vec<u8> {
    let header_size = 24 + entries.len() * 32;
    let mut out = Vec::with_capacity(header_size);
    for w in [CRNP_MAGIC, 2u32, sm, entries.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&compiler_id.to_le_bytes());
    let mut payload = Vec::new();
    for &(key, blob) in entries {
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        let off = (header_size + payload.len()) as u32;
        out.extend_from_slice(&key.source_hash.to_le_bytes());
        out.extend_from_slice(&key.overrides_hash.to_le_bytes());
        out.extend_from_slice(&key.entry_hash.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        payload.extend_from_slice(blob);
    }
    out.extend_from_slice(&payload);
    out
}

/// Parsed `CRNV` v1 offline shader binary produced by `scripts/cranos_nak_compile.c --crnv`.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct CrnvBlob<'a> {
    pub sm: u32,
    pub stage: u32,
    pub num_gprs: u32,
    pub slm_size: u32,
    pub hdr: [u32; 32],
    pub code: &'a [u8],
    pub const_data: &'a [u8],
}

/// Decodes a `CRNV` v1 graphics shader payload (40-byte header + 128-byte SPH v4 + SASS).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn parse_crnv(bytes: &[u8]) -> Option<CrnvBlob<'_>> {
    if bytes.len() < 40 {
        return None;
    }
    let rd = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    if rd(0) != CRNV_MAGIC || rd(4) != 1 {
        return None;
    }
    let sm = rd(8);
    let stage = rd(12);
    let num_gprs = rd(16);
    let slm_size = rd(20);
    let hdr_bytes = rd(24) as usize;
    let code_bytes = rd(28) as usize;
    let const_bytes = rd(32) as usize;
    if hdr_bytes != 128 || code_bytes == 0 || (code_bytes % 16) != 0 {
        return None;
    }
    let code_off = 40 + hdr_bytes;
    let const_off = code_off.checked_add(code_bytes)?;
    let end = const_off.checked_add(const_bytes)?;
    if bytes.len() < end {
        return None;
    }
    let mut hdr = [0u32; 32];
    for (i, slot) in hdr.iter_mut().enumerate() {
        *slot = rd(40 + i * 4);
    }
    Some(CrnvBlob {
        sm,
        stage,
        num_gprs,
        slm_size,
        hdr,
        code: &bytes[code_off..const_off],
        const_data: &bytes[const_off..end],
    })
}

/// Encodes a Turing `sm_75` SPH v4 header and SASS slice into `u32` words suitable for
/// `wgpu::ShaderModuleDescriptorPassthrough::spirv`.
#[allow(dead_code)]
pub fn encode_crnv_words(stage: u32, num_gprs: u32, hdr: &[u32; 32], code: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(10 + 32 + code.len().div_ceil(4));
    words.extend_from_slice(&[
        CRNV_MAGIC,
        1,
        75,
        stage,
        num_gprs,
        0,
        128,
        code.len() as u32,
        0,
        0,
    ]);
    words.extend_from_slice(hdr);
    for chunk in code.chunks(4) {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        words.push(u32::from_le_bytes(b));
    }
    words
}

// Official `clc597.h` OGL blend coefficients.
const OGL_SRC_ALPHA: u32 = 0x4302;
const OGL_ONE_MINUS_SRC_ALPHA: u32 = 0x4303;

// Official `clc597tex.h` constants.
const TIC_FMT_A8B8G8R8: u32 = 0x08;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const TIC_FMT_R32: u32 = 0x0F;
const TIC_FMT_R8: u32 = 0x1D;
const TIC_TYPE_UNORM: u32 = 0x02;
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
const TIC_TYPE_FLOAT: u32 = 0x07;
const TIC_SRC_ZERO: u32 = 0x00;
const TIC_SRC_R: u32 = 0x02;
const TIC_SRC_G: u32 = 0x03;
const TIC_SRC_B: u32 = 0x04;
const TIC_SRC_A: u32 = 0x05;
const TIC_SRC_ONE_FLOAT: u32 = 0x07;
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

    fn init_header(fmt: u32, dtype: u32, sx: u32, sy: u32, sz: u32, sw: u32) -> Self {
        let mut d = Self { words: [0u32; 8] };
        d.set_bits(6, 0, fmt);
        d.set_bits(9, 7, dtype);
        d.set_bits(12, 10, dtype);
        d.set_bits(15, 13, dtype);
        d.set_bits(18, 16, dtype);
        d.set_bits(21, 19, sx);
        d.set_bits(24, 22, sy);
        d.set_bits(27, 25, sz);
        d.set_bits(30, 28, sw);
        d
    }

    fn init_rgba8_header(bgra_swizzle: bool) -> Self {
        let (x, z) = if bgra_swizzle {
            (TIC_SRC_B, TIC_SRC_R)
        } else {
            (TIC_SRC_R, TIC_SRC_B)
        };
        Self::init_header(TIC_FMT_A8B8G8R8, TIC_TYPE_UNORM, x, TIC_SRC_G, z, TIC_SRC_A)
    }

    fn finalize_2d_header(mut d: Self, width: u32, height: u32, tex_type: u32) -> Self {
        d.set_bits(112, 112, 1); // LOD_ANISO_QUALITY2
        d.set_bits(113, 113, 1); // LOD_ANISO_QUALITY_HIGH
        d.set_bits(114, 114, 1); // LOD_ISO_QUALITY_HIGH (Mesa nil/descriptor.rs)
        d.set_bits(144, 128, width.saturating_sub(1) & 0x1_FFFF);
        d.set_bits(154, 151, tex_type);
        d.set_bits(156, 155, 1); // SECTOR_PROMOTION = PROMOTE_TO_2_V
        d.set_bits(159, 157, 7); // BORDER_SIZE = BORDER_SAMPLER_COLOR
        d.set_bits(175, 160, height.saturating_sub(1) & 0xFFFF);
        d.set_bits(191, 191, 1); // NORMALIZED_COORDS
        d.set_bits(216, 215, 2); // ANISO_FINE_SPREAD_FUNC = SPREAD_FUNC_TWO
        d.set_bits(218, 217, 1); // ANISO_COARSE_SPREAD_FUNC = SPREAD_FUNC_ONE
        d
    }

    fn pitch_2d_with_header(mut d: Self, gpu_va: u64, width: u32, height: u32, pitch_bytes: u32) -> Self {
        d.set_bits(63, 37, ((gpu_va as u32) >> 5) & 0x07FF_FFFF);
        d.set_bits(80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        d.set_bits(87, 85, TIC_VER_PITCH);
        d.set_bits(111, 96, (pitch_bytes >> 5) & 0xFFFF);
        Self::finalize_2d_header(d, width, height, TIC_TEX_2D_NO_MIPMAP)
    }

    /// Builds a pitch-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` and `pitch_bytes` 32-byte aligned).
    pub fn pitch_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        pitch_bytes: u32,
        bgra_swizzle: bool,
    ) -> Self {
        Self::pitch_2d_with_header(Self::init_rgba8_header(bgra_swizzle), gpu_va, width, height, pitch_bytes)
    }

    /// Builds a pitch-linear 2D single-channel `R8Unorm` `TIC` v2 descriptor swizzled to `(R, 0, 0, 1)`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn pitch_2d_r8(gpu_va: u64, width: u32, height: u32, pitch_bytes: u32) -> Self {
        let h = Self::init_header(TIC_FMT_R8, TIC_TYPE_UNORM, TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT);
        Self::pitch_2d_with_header(h, gpu_va, width, height, pitch_bytes)
    }

    fn block_linear_2d_with_header(
        mut d: Self,
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
    ) -> Self {
        d.set_bits(63, 41, ((gpu_va as u32) >> 9) & 0x007F_FFFF);
        d.set_bits(80, 64, ((gpu_va >> 32) as u32) & 0x0001_FFFF);
        d.set_bits(87, 85, TIC_VER_BLOCKLINEAR);
        d.set_bits(98, 96, 0); // ONE_GOB width
        d.set_bits(101, 99, gob_height_log2.min(5));
        d.set_bits(104, 102, 0); // ONE_GOB depth
        Self::finalize_2d_header(d, width, height, TIC_TEX_2D)
    }

    /// Builds a block-linear 2D single-channel `R8Unorm` `TIC` v2 descriptor swizzled to `(R, 0, 0, 1)`.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn block_linear_2d_r8(gpu_va: u64, width: u32, height: u32, gob_height_log2: u32) -> Self {
        let h = Self::init_header(TIC_FMT_R8, TIC_TYPE_UNORM, TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT);
        Self::block_linear_2d_with_header(h, gpu_va, width, height, gob_height_log2)
    }

    /// Builds a block-linear 2D `RGBA8`/`BGRA8` `TIC` v2 descriptor (`gpu_va` 512-byte aligned).
    pub fn block_linear_2d_rgba8(
        gpu_va: u64,
        width: u32,
        height: u32,
        gob_height_log2: u32,
        bgra_swizzle: bool,
    ) -> Self {
        Self::block_linear_2d_with_header(Self::init_rgba8_header(bgra_swizzle), gpu_va, width, height, gob_height_log2)
    }

    /// Builds a block-linear 2D `R32Float` `TIC` v2 descriptor for sampling `Depth32Float` targets.
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn block_linear_2d_r32f(gpu_va: u64, width: u32, height: u32, gob_height_log2: u32) -> Self {
        let h = Self::init_header(TIC_FMT_R32, TIC_TYPE_FLOAT, TIC_SRC_R, TIC_SRC_ZERO, TIC_SRC_ZERO, TIC_SRC_ONE_FLOAT);
        Self::block_linear_2d_with_header(h, gpu_va, width, height, gob_height_log2)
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
        // Match Mesa NVK nvk_sampler.c: S_R_G_B_CONVERSION (gated by TIC), FONT_FILTER 2x2, AUTO_SPAN_SEAM.
        words[0] = au | (av << 3) | (ap << 6) | (1 << 13) | (1 << 14) | (1 << 17);
        let mip = if mip_linear { 3u32 } else { 2u32 }; // MIP_LINEAR vs MIP_POINT
        words[1] = (mag as u32) | ((min as u32) << 4) | (mip << 6) | (2 << 8);
        Self { words }
    }

    /// Enables hardware shadow depth comparison (`cl9097tex.h` `ZC_NEVER = 0 .. ZC_ALWAYS = 7`).
    #[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
    pub fn with_depth_compare(mut self, func: u32) -> Self {
        self.words[0] |= (1 << 9) | ((func & 0x7) << 10);
        self
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, w) in self.words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Turing `0xC597` separate color/alpha ROP blend equation using official `OGL_*` method enums.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct BlendState {
    pub color_op: u32,
    pub color_src: u32,
    pub color_dst: u32,
    pub alpha_op: u32,
    pub alpha_src: u32,
    pub alpha_dst: u32,
}

/// Emits viewport scale, offset, and clip window on viewport 0 for clip depth `[0, 1]`.
pub fn emit_viewport(
    pb: &mut Vec<u32>,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
) {
    let half_w = width * 0.5;
    let half_h = height * 0.5;
    let xi = (x.max(0.0) as u32) & 0xFFFF;
    let yi = (y.max(0.0) as u32) & 0xFFFF;
    let wi = (width.max(0.0) as u32) & 0xFFFF;
    let hi = (height.max(0.0) as u32) & 0xFFFF;
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_X_0, 3),
        half_w.to_bits(),
        (-half_h).to_bits(),
        (max_depth - min_depth).to_bits(),
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_OFFSET_X_0, 3),
        (x + half_w).to_bits(),
        (y + half_h).to_bits(),
        min_depth.to_bits(),
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_HORIZONTAL_0, 2),
        xi | (wi << 16),
        yi | (hi << 16),
    ]);
}

/// Emits separate color/alpha ROP alpha-blending state for color target 0.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_blend_state(pb: &mut Vec<u32>, blend: Option<BlendState>) {
    match blend {
        Some(b) => pb.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_BLEND_0, 1),
            1,
            nvm_hdr(SUBC_3D, NVC597_SET_BLEND_SEPARATE_FOR_ALPHA, 6),
            1,
            b.color_op,
            b.color_src,
            b.color_dst,
            b.alpha_op,
            b.alpha_src,
            nvm_hdr(SUBC_3D, NVC597_SET_BLEND_ALPHA_DEST_COEFF, 1),
            b.alpha_dst,
        ]),
        None => pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_BLEND_0, 1), 0]),
    }
}

/// Emits Turing `0xC597` block-linear (`1x1x1` GOB) depth/stencil target binding (`zt_va` 512-byte aligned).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_bind_depth_target(
    pb: &mut Vec<u32>,
    zt_va: u64,
    width: u32,
    height: u32,
    bpp: u32,
    format: u32,
) {
    let bpp = bpp.max(2);
    let row_stride_el = (width.saturating_mul(bpp).div_ceil(64) * 64) / bpp;
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_A, 5),
        (zt_va >> 32) as u32,
        zt_va as u32,
        format,
        0, // ONE_GOB width/height/depth block-linear layout
        0, // array_pitch for single-layer attachment
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_SELECT, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_SIZE_A, 3),
        row_stride_el,
        height,
        1, // third_dimension = 1, CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_LAYER, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_Z_COMPRESSION, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_SPARSE, 1),
        0,
    ]);
}

/// Unbinds the depth/stencil attachment (`SET_ZT_SELECT = 0`).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_disable_depth_target(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_ZT_SELECT, 1), 0]);
}

/// Clears the bound block-linear depth and/or stencil attachment via `CLEAR_SURFACE`.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_clear_depth_stencil(pb: &mut Vec<u32>, z: Option<f32>, stencil: Option<u32>) {
    let mut mask = 0u32;
    pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1), 0]);
    if let Some(zv) = z {
        pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_Z_CLEAR_VALUE, 1), zv.to_bits()]);
        mask |= 1 << 0;
    }
    if let Some(sv) = stencil {
        pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_STENCIL_CLEAR_VALUE, 1), sv & 0xFF]);
        mask |= 1 << 1;
    }
    if mask != 0 {
        pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1), mask]);
    }
}

/// Sets the depth comparison operator (`OGL_NEVER = 0x200 .. OGL_ALWAYS = 0x207`).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_depth_func(pb: &mut Vec<u32>, ogl_func: u32) {
    pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_FUNC, 1), ogl_func]);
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
        emit_viewport(pb, 0.0, 0.0, self.width as f32, self.height as f32, 0.0, 1.0);
        pb.extend_from_slice(&[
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
    // Match Mesa NVK nvk_queue.c: program header/sampler pools on both 0xC5C0 and 0xC597 subchannels.
    for subc in [SUBC_COMPUTE, SUBC_3D] {
        pb.extend_from_slice(&[
            nvm_hdr(subc, NVC597_SET_TEX_HEADER_POOL_A, 3),
            (tic_va >> 32) as u32,
            tic_va as u32,
            tic_max_index & 0x3F_FFFF,
            nvm_hdr(subc, NVC597_SET_TEX_SAMPLER_POOL_A, 3),
            (tsc_va >> 32) as u32,
            tsc_va as u32,
            tsc_max_index & 0xF_FFFF,
            nvm_hdr(subc, NVC597_INVALIDATE_TEXTURE_DATA_CACHE, 1),
            0,
            nvm_hdr(subc, NVC597_INVALIDATE_TEXTURE_HEADER_CACHE, 1),
            0,
            nvm_hdr(subc, NVC597_INVALIDATE_SAMPLER_CACHE, 1),
            0,
        ]);
    }
}

/// Emits `NVC597` pushbuffer methods binding a pitch-linear `RGBA8` color target 0.
pub fn emit_bind_color_target_pitch(
    pb: &mut Vec<u32>,
    dst_va: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
) {
    emit_bind_color_target_pitch_bpp(pb, dst_va, width, height, pitch_bytes, 4, false);
}

const fn color_target_fmt(bpp: u32, bgra: bool) -> u32 {
    if bpp == 1 {
        NVC597_SET_COLOR_TARGET_FORMAT_V_R8
    } else if bgra {
        NVC597_SET_COLOR_TARGET_FORMAT_V_A8R8G8B8
    } else {
        NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8
    }
}

/// Emits `NVC597` pushbuffer methods binding a pitch-linear `RGBA8`, `BGRA8`, or `R8` color target 0.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_bind_color_target_pitch_bpp(
    pb: &mut Vec<u32>,
    dst_va: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    bpp: u32,
    bgra: bool,
) {
    let fmt = color_target_fmt(bpp, bgra);
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_SURFACE_CLIP_HORIZONTAL, 2),
        (width & 0xFFFF) << 16,
        (height & 0xFFFF) << 16,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_TARGET_A_0, 9),
        (dst_va >> 32) as u32,
        dst_va as u32,
        pitch_bytes, // Pitch-linear width field takes byte stride on Turing 0xC597
        height,
        fmt,
        NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH,
        1, // third_dimension
        0, // array_pitch
        0, // layer
        nvm_hdr(SUBC_3D, NVC597_SET_CT_SELECT, 1),
        1, // TARGET_COUNT=1, TARGET0=0
    ]);
}

/// Emits `NVC597` pushbuffer methods binding a block-linear (`1x1x1` GOB, PTE kind `0x06`) `RGBA8`/`BGRA8`
/// color target 0, required when attaching a block-linear depth/stencil target (`SET_ZT_SELECT = 1`).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_bind_color_target_block_linear(
    pb: &mut Vec<u32>,
    dst_va: u64,
    width: u32,
    height: u32,
    bpp: u32,
    bgra: bool,
) {
    let bpp = bpp.max(1);
    let row_stride_el = (width.saturating_mul(bpp).div_ceil(64) * 64) / bpp;
    let fmt = color_target_fmt(bpp, bgra);
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_SURFACE_CLIP_HORIZONTAL, 2),
        (width & 0xFFFF) << 16,
        (height & 0xFFFF) << 16,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_TARGET_A_0, 9),
        (dst_va >> 32) as u32,
        dst_va as u32,
        row_stride_el,
        height,
        fmt,
        0, // ONE_GOB W/H/D | LAYOUT_BLOCKLINEAR | THIRD_DIMENSION_DEFINES_ARRAY_SIZE
        1, // third_dimension
        0, // array_pitch
        0, // layer
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_COMPRESSION_0, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_CT_SELECT, 1),
        1,
    ]);
}

/// Unbinds all color render targets for depth-only passes while keeping surface clip set.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_disable_color_targets(pb: &mut Vec<u32>, width: u32, height: u32) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_SURFACE_CLIP_HORIZONTAL, 2),
        (width & 0xFFFF) << 16,
        (height & 0xFFFF) << 16,
        nvm_hdr(SUBC_3D, NVC597_SET_CT_SELECT, 1),
        0,
    ]);
}

/// Disables one graphics shader stage (`stage_type` matches hardware pipeline program slot).
pub fn emit_disable_shader_stage(pb: &mut Vec<u32>, stage_type: u32) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_PIPELINE_SHADER_0 + stage_type * 64, 1),
        stage_type << 4,
    ]);
}

/// Emits baseline Turing `0xC597` rasterizer, window, and ROP state matching Mesa NVK defaults.
pub fn emit_init_3d_context(pb: &mut Vec<u32>) {
    // Emit only verified Mesa NVK `TURING_A` (`0xC597`) baseline methods; keep golden LMEM intact.
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_RENDER_ENABLE_CONTROL, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_RENDER_ENABLE_C, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_RASTER_ENABLE, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_SINGLE_CT_WRITE_CONTROL, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_CT_MRT_ENABLE, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_POST_PS_INITIAL_COVERAGE, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_SAMPLER_BINDING, 1),
        0, // V_INDEPENDENTLY
        nvm_hdr(SUBC_3D, NVC597_SET_PS_WARP_WATERMARKS, 2),
        (64 << 16) | 8,
        (0x1000 << 16) | 0x80,
        nvm_hdr(SUBC_3D, NVC597_SET_CT_WRITE_0, 1),
        0x1111, // R|G|B|A write enable on target 0
        nvm_hdr(SUBC_3D, NVC597_SET_Z_COMPRESSION, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_COMPRESSION_0, 1),
        0, // Pitch-linear target has no framebuffer compression
        nvm_hdr(SUBC_3D, NVC597_SET_ZT_SELECT, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_ALPHA_TEST, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_STENCIL_TEST, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_DEPTH_BOUNDS_TEST, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_LOGIC_OP, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_WINDOW_ORIGIN, 1),
        0, // MODE_UPPER_LEFT | FLIP_Y_FALSE
        nvm_hdr(SUBC_3D, NVC597_SET_WINDOW_OFFSET_X, 2),
        0,
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_SCALE_OFFSET, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_Z_CLIP, 1),
        1, // ZERO_TO_POSITIVE_W
        nvm_hdr(SUBC_3D, NVC597_SET_VIEWPORT_CLIP_CONTROL, 1),
        (1 << 3) | (1 << 4) | (2 << 16), // PIXEL_MIN/MAX_Z_CLAMP | Z_CLIP_RANGE_ZERO_ONE
        nvm_hdr(SUBC_3D, NVC597_SET_DA_OUTPUT, 1),
        1 << 12, // VERTEX_ID_USES_ARRAY_START_TRUE
        nvm_hdr(SUBC_3D, NVC597_SET_FRONT_POLYGON_MODE, 2),
        POLYGON_MODE_FILL,
        POLYGON_MODE_FILL,
        nvm_hdr(SUBC_3D, NVC597_OGL_SET_CULL, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_RT_LAYER, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_EDGE_FLAG, 1),
        1,
        nvm_hdr(SUBC_3D, NVC597_SET_POINT_CENTER_MODE, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_ANTI_ALIAS_ENABLE, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_SAMPLE_MASK_X0_Y0, 4),
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        nvm_hdr(SUBC_3D, NVC597_SET_SUBTILING_PERF_KNOB_A, 2),
        0x2016_4010,
        0x20,
        nvm_hdr(SUBC_3D, NVC597_SET_API_MANDATED_EARLY_Z, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_POST_Z_PS_IMASK, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_ZCULL_BOUNDS, 1),
        0,
    ]);
    // Disable unused TCS/TES/GS pipeline stages and clear stale constant buffer bindings (nvk_cmd_draw.c).
    for stage in [2u32, 3, 4] {
        emit_disable_shader_stage(pb, stage);
    }
    for group in 0..5u32 {
        let mthd = NVC597_BIND_GROUP_CONSTANT_BUFFER_0 + group * 32;
        for slot in 0..16u32 {
            pb.extend_from_slice(&[nvm_hdr(SUBC_3D, mthd, 1), slot << 4]);
        }
    }
}

/// Uploads a 128-byte Turing `0xC597` SPH header followed immediately by `sm_75` SASS bytes.
/// `dst_va` must be 128-byte aligned so both header and first SASS instruction meet hardware alignment.
pub fn upload_shader_stage(
    st: &mut ComputeState,
    dst_va: u64,
    hdr: &[u32; 32],
    code: &[u8],
) -> Result<(), String> {
    let padded_code = (code.len() + 127) & !127;
    let mut blob = Vec::with_capacity(128 + padded_code);
    for w in hdr {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    blob.extend_from_slice(code);
    blob.resize(128 + padded_code, 0);
    st.upload_bytes_to_vram(dst_va, &blob)
}

/// Emits shared GR-channel `0xC5C0` + `0xC597` shader local memory state matching Mesa NVK
/// `nvk_cmd_draw.c` / `nvk_queue.c`.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_bind_shader_local_memory(
    pb: &mut Vec<u32>,
    slm_va: u64,
    slm_size: u64,
    bytes_per_warp: u32,
    bytes_per_tpc: u64,
) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_COMPUTE, NVC5C0_SET_SHADER_LOCAL_MEMORY_A, 2),
        (slm_va >> 32) as u32,
        slm_va as u32,
        nvm_hdr(SUBC_COMPUTE, NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3),
        (bytes_per_tpc >> 32) as u32,
        bytes_per_tpc as u32,
        0xFF,
        nvm_hdr(SUBC_3D, NVC597_SET_SHADER_LOCAL_MEMORY_WINDOW, 1),
        0xFF00_0000,
        nvm_hdr(SUBC_3D, NVC597_SET_SHADER_LOCAL_MEMORY_A, 5),
        (slm_va >> 32) as u32,
        slm_va as u32,
        (slm_size >> 32) as u32,
        slm_size as u32,
        bytes_per_warp & 0x03FF_FFFF,
        nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
        0,
    ]);
}

/// Emits `0xC597` methods enabling one graphics shader stage (`SHADER_TYPE_VERTEX` or `SHADER_TYPE_PIXEL`).
pub fn emit_bind_shader_stage(
    pb: &mut Vec<u32>,
    stage_type: u32,
    bind_group: u32,
    hdr_va: u64,
    num_gprs: u32,
) {
    let stride = stage_type * 64;
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_PIPELINE_SHADER_0 + stride, 1),
        1 | (stage_type << 4),
        nvm_hdr(SUBC_3D, NVC597_SET_PIPELINE_REGISTER_COUNT_0 + stride, 2),
        num_gprs,
        bind_group & 0x7,
        nvm_hdr(SUBC_3D, NVC597_SET_PIPELINE_PROGRAM_ADDRESS_A_0 + stride, 2),
        (hdr_va >> 32) as u32,
        hdr_va as u32,
    ]);
}

/// Emits `0xC597` methods binding a 256-byte-aligned constant buffer to `(group, slot)`.
pub fn emit_bind_cbuf(pb: &mut Vec<u32>, group: u32, slot: u32, cbuf_va: u64, size_bytes: u32) {
    let aligned_sz = ((size_bytes.saturating_add(255)) & !255).clamp(256, 65_536);
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_CONSTANT_BUFFER_SELECTOR_A, 3),
        aligned_sz,
        (cbuf_va >> 32) as u32,
        cbuf_va as u32,
        nvm_hdr(SUBC_3D, NVC597_BIND_GROUP_CONSTANT_BUFFER_0 + group * 32, 1),
        1 | ((slot & 0x1F) << 4),
    ]);
}

/// Emits `0xC597` Turing vertex stream binding with optional per-instance step divisor 1.
pub fn emit_bind_vertex_stream_ex(
    pb: &mut Vec<u32>,
    stream: u32,
    vb_va: u64,
    size_bytes: u32,
    stride_bytes: u32,
    per_instance: bool,
) {
    let inst = u32::from(per_instance);
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_A_FORMAT_0 + stream * 16, 4),
        (stride_bytes & 0xFFF) | (1 << 12),
        (vb_va >> 32) as u32,
        vb_va as u32,
        inst,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_SIZE_A_0 + stream * 8, 2),
        0,
        size_bytes,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_INSTANCE_A_0 + stream * 4, 1),
        inst,
    ]);
}

/// Points vertex-stream substitute fetches at a zero-filled mapped VRAM page (Mesa NVK default).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_vertex_stream_substitute(pb: &mut Vec<u32>, zero_va: u64) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_SUBSTITUTE_A, 2),
        (zero_va >> 32) as u32,
        zero_va as u32,
    ]);
}

/// Disables a Turing vertex stream (`ENABLE = 0`) so subsequent draws do not prefetch stale buffers.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_disable_vertex_stream(pb: &mut Vec<u32>, stream: u32) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_A_FORMAT_0 + stream * 16, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_SIZE_A_0 + stream * 8, 2),
        0,
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_INSTANCE_A_0 + stream * 4, 1),
        0,
    ]);
}

/// Emits `0xC597` Turing per-vertex stream binding using `SET_VERTEX_STREAM_SIZE_A/B`.
pub fn emit_bind_vertex_stream(
    pb: &mut Vec<u32>,
    stream: u32,
    vb_va: u64,
    size_bytes: u32,
    stride_bytes: u32,
) {
    emit_bind_vertex_stream_ex(pb, stream, vb_va, size_bytes, stride_bytes, false);
}

/// Encodes an inactive `NVC597_SET_VERTEX_ATTRIBUTE_A(i)` slot matching Mesa NVK
/// (`SOURCE_INACTIVE | COMPONENT_BIT_WIDTHS_R32_G32_B32_A32 | NUMERICAL_TYPE_NUM_FLOAT`).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub const fn encode_vertex_attr_inactive() -> u32 {
    (1 << 6) | (0x01 << 21) | (7 << 27)
}

/// Encodes one active `NVC597_SET_VERTEX_ATTRIBUTE_A(i)` descriptor word.
pub const fn encode_vertex_attr(stream: u32, offset: u32, bit_widths: u32, num_type: u32) -> u32 {
    (stream & 0x1F)
        | ((offset & 0x3FFF) << 7)
        | ((bit_widths & 0x3F) << 21)
        | ((num_type & 0x7) << 27)
}

/// Emits an instanced non-indexed `0xC597` draw sequence matching Mesa NVK `nvk_mme_build_draw`.
pub fn emit_draw_arrays_instanced(
    pb: &mut Vec<u32>,
    topology: u32,
    first_vertex: u32,
    vertex_count: u32,
    first_instance: u32,
    instance_count: u32,
) {
    if vertex_count == 0 || instance_count == 0 {
        return;
    }
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_GLOBAL_BASE_VERTEX_INDEX, 2),
        0,
        first_instance,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ID_BASE, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_INSTANCE_COUNT, 1),
        instance_count,
        nvm_hdr(SUBC_3D, NVC597_BEGIN, 1),
        (topology & 0xF) | (1 << 31),
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ARRAY_START, 2),
        first_vertex,
        vertex_count,
        nvm_hdr(SUBC_3D, NVC597_END, 1),
        0,
    ]);
}

/// Emits a non-indexed `0xC597` single-instance draw sequence.
pub fn emit_draw_arrays(pb: &mut Vec<u32>, topology: u32, first_vertex: u32, vertex_count: u32) {
    emit_draw_arrays_instanced(pb, topology, first_vertex, vertex_count, 0, 1);
}

/// Emits `0xC597` Turing index buffer binding using `SET_INDEX_BUFFER_SIZE_A/B`.
pub fn emit_bind_index_buffer(pb: &mut Vec<u32>, ib_va: u64, size_bytes: u32, is_u32: bool) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_INDEX_BUFFER_A, 2),
        (ib_va >> 32) as u32,
        ib_va as u32,
        nvm_hdr(SUBC_3D, NVC597_SET_INDEX_BUFFER_SIZE_A, 2),
        0,
        size_bytes,
        nvm_hdr(SUBC_3D, NVC597_SET_INDEX_BUFFER_E, 1),
        if is_u32 { 2 } else { 1 }, // TWO_BYTES=1, FOUR_BYTES=2
    ]);
}

/// Emits an instanced indexed `0xC597` draw sequence matching Mesa NVK `nvk_mme_build_draw_indexed`.
pub fn emit_draw_indexed_instanced(
    pb: &mut Vec<u32>,
    topology: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    first_instance: u32,
    instance_count: u32,
) {
    if index_count == 0 || instance_count == 0 {
        return;
    }
    let bv = base_vertex as u32;
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_GLOBAL_BASE_VERTEX_INDEX, 2),
        bv,
        first_instance,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ID_BASE, 1),
        bv,
        nvm_hdr(SUBC_3D, NVC597_SET_INSTANCE_COUNT, 1),
        instance_count,
        nvm_hdr(SUBC_3D, NVC597_BEGIN, 1),
        (topology & 0xF) | (1 << 31),
        nvm_hdr(SUBC_3D, NVC597_SET_INDEX_BUFFER_F, 2),
        first_index,
        index_count,
        nvm_hdr(SUBC_3D, NVC597_END, 1),
        0,
    ]);
}

/// Emits an indexed `0xC597` single-instance draw sequence.
pub fn emit_draw_indexed(pb: &mut Vec<u32>, topology: u32, first_index: u32, index_count: u32) {
    emit_draw_indexed_instanced(pb, topology, first_index, index_count, 0, 0, 1);
}

/// Emits `0xC597` ROP color target 0 clear (`RGBA`).
pub fn emit_clear_color(pb: &mut Vec<u32>, rgba: [f32; 4]) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_COLOR_CLEAR_VALUE_0, 4),
        rgba[0].to_bits(),
        rgba[1].to_bits(),
        rgba[2].to_bits(),
        rgba[3].to_bits(),
        nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1),
        0x3C, // R|G|B|A, MRT 0
    ]);
}

/// Emits instruction, global-data, and constant shader cache invalidation without WFI.
pub fn emit_invalidate_shaders(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
        INV_SHADER_ALL,
    ]);
}

/// Emits one vertex attribute format word at `location`.
#[allow(dead_code)]
pub fn emit_vertex_attr(pb: &mut Vec<u32>, location: u32, encoded: u32) {
    if location < 32 {
        pb.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ATTRIBUTE_A_0 + location * 4, 1),
            encoded,
        ]);
    }
}

/// Emits scissor rectangle `x, y, width, height` on viewport 0.
#[allow(dead_code)]
pub fn emit_scissor(pb: &mut Vec<u32>, x: u32, y: u32, width: u32, height: u32) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_SCISSOR_ENABLE_0, 3),
        1,
        (x & 0xFFFF) | (((x + width) & 0xFFFF) << 16),
        (y & 0xFFFF) | (((y + height) & 0xFFFF) << 16),
    ]);
}

/// Emits pending-write flush and engine wait-for-idle on subchannel 0.
pub fn emit_flush_wfi(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_FLUSH_PENDING_WRITES, 1),
        0,
        nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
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
    emit_bind_color_target_pitch(&mut pb, dst_va, width, height, pitch_bytes);
    pb.extend_from_slice(&[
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

/// Full RGBA8 clear on a fixed driver allocation. Never send partial data
/// back to a VM, even if the graphics semaphore completed successfully.
pub fn clear_guest_texture(width: u32, height: u32, color: [u8; 4], pixels: &mut [u8]) -> bool {
    if !vram_arbiter::can_submit_ui_gpu() || !(16..=1024).contains(&width) || width % 16 != 0
        || !(1..=1024).contains(&height) || pixels.len() != (width * height * 4) as usize
        || pixels.len() > cranos_runtime::render::MAX_BYTES
    {
        return false;
    }
    let result = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Err(String::from("copy engine busy"));
        }
        let va = st.guest_target_va;
        let mut setup = Vec::with_capacity(64);
        GraphicsPipelineState {
            width, height, alpha_blend: false, depth_test: false, depth_write: false, msaa_mode: 0,
        }.emit_pushbuffer(&mut setup);
        let rgba = color.map(|v| f32::from(v) / 255.0);
        clear_color_target_pitch(st, va, width, height, width * 4, rgba, Some(&setup))?;
        st.download_bytes_from_vram(va, pixels)
    });
    result.is_ok() && pixels.chunks_exact(4).all(|p| p == color)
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

fn px_at(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y * w + x) * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

/// End-to-end hardware-shaded `TURING_A` (`0xC597`) triangle probe inside `GOP_VRAM_RESERVE`
/// (`0 MiB` LLM cost). Compiles and verifies both:
/// 1. `TRI_VS` (`gl_VertexIndex` branched RGB triangle) + `TRI_FS` (perspective `ipa.pass`).
/// 2. `VB_UBO_VS` (hardware vertex stream + `cbuf[2]` uniform scale/offset) + `TRI_FS`.
pub fn run_triangle_probe() -> Result<String, String> {
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch or not initialized"));
    }
    let (scratch_va, scratch_bytes) = nvgpu_ui::gop_scratch_region()
        .ok_or_else(|| String::from("GOP reserve scratch region unavailable"))?;
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4;
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0xC000; // 48 KiB at tail of GOP scratch
    if scratch_bytes < TOTAL_NEED + 0x1000 {
        return Err(String::from("GOP reserve scratch too small for 3D triangle probe"));
    }

    let base_va = (scratch_va + scratch_bytes - TOTAL_NEED) & !0xFFF;
    let vs_tri_va = base_va; // 128-byte aligned
    let vs_vb_va = base_va + 0x0800;
    let fs_tri_va = base_va + 0x1000;
    let vb_va = base_va + 0x2000;
    let ubo_va = base_va + 0x2400; // 256-byte aligned
    let rt1_va = base_va + 0x4000; // 16 KiB (`TRI_VS`)
    let rt2_va = base_va + 0x8000; // 16 KiB (`VB_UBO_VS`)

    // Unit triangle scaled by UBO (0.75, 0.75) + (0.0, 0.0) matches `TRI_VS` exactly.
    let verts: [f32; 18] = [
        -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, // v0 red
        1.0, -1.0, 0.0, 1.0, 0.0, 1.0, // v1 green
        0.0, 1.0, 0.0, 0.0, 1.0, 1.0, // v2 blue
    ];
    let mut vb_bytes = [0u8; 72];
    for (i, f) in verts.iter().enumerate() {
        vb_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let mut ubo_bytes = [0u8; 256];
    let params: [f32; 4] = [0.75, 0.75, 0.0, 0.0];
    for (i, f) in params.iter().enumerate() {
        ubo_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }

    let bg_u8: [u8; 4] = [16, 24, 48, 255];
    let bg_f32: [f32; 4] = [
        bg_u8[0] as f32 / 255.0,
        bg_u8[1] as f32 / 255.0,
        bg_u8[2] as f32 / 255.0,
        1.0,
    ];
    let mut rt1 = vec![0u8; RT_BYTES];
    let mut rt2 = vec![0u8; RT_BYTES];

    let (sem1, sem2) = nvgpu_exec::with_compute(|st| {
        st.ensure_turing_3d()?;
        upload_shader_stage(
            st,
            vs_tri_va,
            &nvgpu_3d_shaders::TRI_VS_HDR,
            nvgpu_3d_shaders::TRI_VS_CODE,
        )?;
        upload_shader_stage(
            st,
            vs_vb_va,
            &nvgpu_3d_shaders::VB_UBO_VS_HDR,
            nvgpu_3d_shaders::VB_UBO_VS_CODE,
        )?;
        upload_shader_stage(
            st,
            fs_tri_va,
            &nvgpu_3d_shaders::TRI_FS_HDR,
            nvgpu_3d_shaders::TRI_FS_CODE,
        )?;
        st.upload_bytes_to_vram(vb_va, &vb_bytes)?;
        st.upload_bytes_to_vram(ubo_va, &ubo_bytes)?;

        // Pass 1: `TRI_VS` (`gl_VertexIndex`) + `TRI_FS` (staged syncs isolate any fault immediately).
        let mut pb_ctx = Vec::with_capacity(128);
        emit_init_3d_context(&mut pb_ctx);
        GraphicsPipelineState {
            width: W,
            height: H,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb_ctx);
        emit_bind_color_target_pitch(&mut pb_ctx, rt1_va, W, H, PITCH);
        pb_ctx.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_CLEAR_SURFACE_CONTROL, 1),
            0,
            nvm_hdr(SUBC_3D, NVC597_SET_COLOR_CLEAR_VALUE_0, 4),
            bg_f32[0].to_bits(),
            bg_f32[1].to_bits(),
            bg_f32[2].to_bits(),
            bg_f32[3].to_bits(),
            nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1),
            0x3C,
        ]);
        // Submit verified baseline 3D context + clear in a single batch.
        st.submit_gr_sync(&pb_ctx, 2000, "turing_3d_tri_ctx")?;

        let mut pb_bind = Vec::with_capacity(40);
        pb_bind.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
            INV_SHADER_ALL,
        ]);
        emit_bind_shader_stage(
            &mut pb_bind,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            vs_tri_va,
            nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        );
        emit_bind_shader_stage(
            &mut pb_bind,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            fs_tri_va,
            nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        );
        st.submit_gr_sync(&pb_bind, 2000, "turing_3d_tri_bind")?;

        let mut pb_draw = Vec::with_capacity(24);
        emit_draw_arrays(&mut pb_draw, BEGIN_OP_TRIANGLES, 0, 3);
        pb_draw.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_FLUSH_PENDING_WRITES, 1),
            0,
            nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
            0,
        ]);
        let s1 = st.submit_gr_sync(&pb_draw, 2000, "turing_3d_tri_vid_draw")?;
        st.download_bytes_from_vram(rt1_va, &mut rt1)?;

        // Pass 2: `VB_UBO_VS` (vertex stream 0 + `cbuf[2]` UBO) + `TRI_FS`.
        let mut pb2 = Vec::with_capacity(128);
        emit_bind_color_target_pitch(&mut pb2, rt2_va, W, H, PITCH);
        pb2.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1),
            0x3C,
            nvm_hdr(SUBC_3D, NVC597_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
            INV_SHADER_ALL,
        ]);
        emit_bind_vertex_stream(&mut pb2, 0, vb_va, vb_bytes.len() as u32, 24);
        pb2.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ATTRIBUTE_A_0, 2),
            encode_vertex_attr(0, 0, ATTR_FMT_R32_G32, ATTR_NUM_FLOAT),
            encode_vertex_attr(0, 8, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT),
        ]);
        emit_bind_cbuf(&mut pb2, BIND_GROUP_VERTEX, 2, ubo_va, 256);
        emit_bind_shader_stage(
            &mut pb2,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            vs_vb_va,
            nvgpu_3d_shaders::VB_UBO_VS_NUM_GPRS,
        );
        emit_draw_arrays(&mut pb2, BEGIN_OP_TRIANGLES, 0, 3);
        pb2.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_FLUSH_PENDING_WRITES, 1),
            0,
            nvm_hdr(SUBC_3D, NVC597_WAIT_FOR_IDLE, 1),
            0,
        ]);
        let s2 = st.submit_gr_sync(&pb2, 2000, "turing_3d_tri_vb_ubo")?;
        st.download_bytes_from_vram(rt2_va, &mut rt2)?;
        Ok((s1, s2))
    })?;

    let corner = px_at(&rt1, W, 0, 0);
    let center = px_at(&rt1, W, 32, 32);
    let near_r = px_at(&rt1, W, 12, 54);
    let near_g = px_at(&rt1, W, 52, 54);
    let near_b = px_at(&rt1, W, 32, 12);
    let shaded_px = rt1.chunks_exact(4).filter(|p| *p != bg_u8).count();
    let vb_diffs = rt1
        .chunks_exact(4)
        .zip(rt2.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    let ok = corner == bg_u8
        && shaded_px > 500
        && near_r[0] > near_r[1]
        && near_r[0] > near_r[2]
        && near_g[1] > near_g[0]
        && near_g[1] > near_g[2]
        && near_b[2] > near_b[0]
        && near_b[2] > near_b[1]
        && vb_diffs == 0;
    Ok(format!(
        "{{\"ok\":{},\"class\":\"0xC597\",\"compiler\":\"mesa-nak-26.0.1\",\"sm\":75,\"size\":\"{}x{}\",\"sem_vid\":{},\"sem_vb_ubo\":{},\"shaded_px\":{},\"vb_ubo_diffs\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"near_r\":[{},{},{},{}],\"near_g\":[{},{},{},{}],\"near_b\":[{},{},{},{}],\"llm_vram_mib\":0}}\n",
        ok,
        W,
        H,
        sem1,
        sem2,
        shaded_px,
        vb_diffs,
        corner[0], corner[1], corner[2], corner[3],
        center[0], center[1], center[2], center[3],
        near_r[0], near_r[1], near_r[2], near_r[3],
        near_g[0], near_g[1], near_g[2], near_g[3],
        near_b[0], near_b[1], near_b[2], near_b[3],
    ))
}

/// Runs Cranpose's verbatim production `runtime_shader_prelude.wgsl::fullscreen_vs` and
/// `rounded_alpha_mask.wgsl::effect_fs` (compiled offline via `naga 31.0.1` + Mesa 26.0.1 NAK)
/// with an indexed 6-index quad (`u16`), `cbuf[5]` 1 KiB uniform table, hardware `TXQ.DIMS`,
/// and bindless 2D `TIC[0]`/`TSC[1]` TMU sampling inside `GOP_VRAM_RESERVE` (`0 MiB` LLM VRAM).
pub fn run_cranpose_wgsl_probe() -> Result<String, String> {
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode batch or not initialized"));
    }
    let (scratch_va, scratch_bytes) = nvgpu_ui::gop_scratch_region()
        .ok_or_else(|| String::from("GOP reserve scratch region unavailable"))?;
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4;
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0xD000; // 52 KiB at tail of GOP scratch
    if scratch_bytes < TOTAL_NEED + 0x1000 {
        return Err(String::from("GOP reserve scratch too small for WGSL quad probe"));
    }

    let base_va = (scratch_va + scratch_bytes - TOTAL_NEED) & !0xFFF;
    let vs_va = base_va;
    let fs_va = base_va + 0x0800;
    let tic_va = base_va + 0x2000;
    let tsc_va = base_va + 0x2400;
    let ubo_va = base_va + 0x2800; // 1024 B (`u: array<vec4<f32>, 64>`)
    let ib_va = base_va + 0x3000;
    let src_va = base_va + 0x4000; // 16 KiB input texture
    let dst_va = base_va + 0x8000; // 16 KiB render target

    let orange: [u8; 4] = [240, 140, 60, 255];
    let cyan: [u8; 4] = [40, 200, 220, 255];
    let mut src_px = vec![0u8; RT_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = ((y * W + x) * 4) as usize;
            let c = if x < W / 2 { orange } else { cyan };
            src_px[off..off + 4].copy_from_slice(&c);
        }
    }

    let tic0 = TicDesc::pitch_2d_rgba8(src_va, W, H, PITCH, false);
    let tsc_near = TscDesc::new(
        SamplerAddress::ClampToEdge,
        SamplerAddress::ClampToEdge,
        SamplerFilter::Nearest,
        SamplerFilter::Nearest,
        false,
    );
    let mut tsc_pool = [0u8; 64];
    tsc_pool[0..32].copy_from_slice(&tsc_near.to_bytes());
    tsc_pool[32..64].copy_from_slice(&tsc_near.to_bytes());

    let mut u_floats = [0.0f32; 256];
    u_floats[0] = W as f32;
    u_floats[1] = H as f32;
    u_floats[2] = 1.0; // feather_px
    u_floats[3] = 20.0; // radius TL
    u_floats[4] = 20.0; // radius TR
    u_floats[5] = 20.0; // radius BR
    u_floats[6] = 20.0; // radius BL
    u_floats[248] = 0.0;
    u_floats[249] = 0.0;
    u_floats[250] = W as f32;
    u_floats[251] = H as f32;
    let mut ubo_bytes = [0u8; 1024];
    for (i, f) in u_floats.iter().enumerate() {
        ubo_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }

    let indices: [u16; 6] = [0, 1, 2, 2, 1, 3];
    let mut ib_bytes = [0u8; 16];
    for (i, idx) in indices.iter().enumerate() {
        ib_bytes[i * 2..i * 2 + 2].copy_from_slice(&idx.to_le_bytes());
    }

    let mut dst_px = vec![0u8; RT_BYTES];
    let sem = nvgpu_exec::with_compute(|st| {
        st.ensure_turing_3d()?;
        upload_shader_stage(
            st,
            vs_va,
            &nvgpu_3d_shaders::CP_FULLSCREEN_VS_HDR,
            nvgpu_3d_shaders::CP_FULLSCREEN_VS_CODE,
        )?;
        upload_shader_stage(
            st,
            fs_va,
            &nvgpu_3d_shaders::CP_ROUNDED_MASK_FS_HDR,
            nvgpu_3d_shaders::CP_ROUNDED_MASK_FS_CODE,
        )?;
        st.upload_bytes_to_vram(tic_va, &tic0.to_bytes())?;
        st.upload_bytes_to_vram(tsc_va, &tsc_pool)?;
        st.upload_bytes_to_vram(ubo_va, &ubo_bytes)?;
        st.upload_bytes_to_vram(ib_va, &ib_bytes)?;
        st.upload_bytes_to_vram(src_va, &src_px)?;

        let mut pb = Vec::with_capacity(192);
        emit_init_3d_context(&mut pb);
        emit_bind_tex_pools(&mut pb, tic_va, 1, tsc_va, 1);
        GraphicsPipelineState {
            width: W,
            height: H,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        emit_bind_color_target_pitch(&mut pb, dst_va, W, H, PITCH);
        emit_clear_color(&mut pb, [0.5, 0.0, 0.5, 1.0]);
        emit_invalidate_shaders(&mut pb);
        emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 5, ubo_va, 1024);
        emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 5, ubo_va, 1024);
        emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            vs_va,
            nvgpu_3d_shaders::CP_FULLSCREEN_VS_NUM_GPRS,
        );
        emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            fs_va,
            nvgpu_3d_shaders::CP_ROUNDED_MASK_FS_NUM_GPRS,
        );
        emit_bind_index_buffer(&mut pb, ib_va, 12, false);
        emit_draw_indexed(&mut pb, BEGIN_OP_TRIANGLES, 0, 6);
        emit_flush_wfi(&mut pb);
        let seq = st.submit_gr_sync(&pb, 2000, "turing_3d_cranpose_wgsl")?;
        st.download_bytes_from_vram(dst_va, &mut dst_px)?;
        Ok(seq)
    })?;

    let c_tl = px_at(&dst_px, W, 0, 0);
    let c_br = px_at(&dst_px, W, 63, 63);
    let left = px_at(&dst_px, W, 20, 32);
    let right = px_at(&dst_px, W, 44, 32);
    let masked_px = dst_px.chunks_exact(4).filter(|p| *p == [0, 0, 0, 0]).count();
    let opaque_px = dst_px.chunks_exact(4).filter(|p| p[3] == 255).count();
    let ok = c_tl == [0, 0, 0, 0]
        && c_br == [0, 0, 0, 0]
        && left == orange
        && right == cyan
        && masked_px > 200
        && opaque_px > 3400;
    Ok(format!(
        "{{\"ok\":{},\"shader\":\"cranpose/rounded_alpha_mask.wgsl\",\"indexed\":true,\"txq_and_bindless_tmu\":true,\"sem\":{},\"opaque_px\":{},\"masked_px\":{},\"corner_tl\":[{},{},{},{}],\"corner_br\":[{},{},{},{}],\"left\":[{},{},{},{}],\"right\":[{},{},{},{}],\"llm_vram_mib\":0}}\n",
        ok,
        sem,
        opaque_px,
        masked_px,
        c_tl[0], c_tl[1], c_tl[2], c_tl[3],
        c_br[0], c_br[1], c_br[2], c_br[3],
        left[0], left[1], left[2], left[3],
        right[0], right[1], right[2], right[3],
    ))
}
