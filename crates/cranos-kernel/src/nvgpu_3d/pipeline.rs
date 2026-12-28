use alloc::vec::Vec;

use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    TURING_INIT_3D_CONTEXT_WORDS, TuringGraphicsPipelineDesc, TuringViewportDesc,
    encode_turing_clear_depth_stencil_into, encode_turing_graphics_pipeline_into,
    encode_turing_viewport_words,
};

use crate::nvgpu_exec::nvm_hdr;

use super::regs::{
    NVC597_CLEAR_SURFACE, NVC597_FLUSH_PENDING_WRITES, NVC597_SET_BLEND_0,
    NVC597_SET_BLEND_ALPHA_DEST_COEFF, NVC597_SET_BLEND_SEPARATE_FOR_ALPHA,
    NVC597_SET_CLEAR_SURFACE_CONTROL, NVC597_SET_COLOR_CLEAR_VALUE_0,
    NVC597_SET_COLOR_COMPRESSION_0, NVC597_SET_COLOR_TARGET_A_0,
    NVC597_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8, NVC597_SET_COLOR_TARGET_FORMAT_V_A8R8G8B8,
    NVC597_SET_COLOR_TARGET_FORMAT_V_R8, NVC597_SET_COLOR_TARGET_MEMORY_LAYOUT_PITCH,
    NVC597_SET_CT_SELECT, NVC597_SET_DEPTH_FUNC, NVC597_SET_SCISSOR_ENABLE_0,
    NVC597_SET_SURFACE_CLIP_HORIZONTAL, NVC597_SET_Z_COMPRESSION, NVC597_SET_ZT_A,
    NVC597_SET_ZT_LAYER, NVC597_SET_ZT_SELECT, NVC597_SET_ZT_SIZE_A, NVC597_SET_ZT_SPARSE,
    NVC597_WAIT_FOR_IDLE, SUBC_3D,
};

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
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_viewport(
    pb: &mut Vec<u32>,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
) {
    let words = encode_turing_viewport_words(TuringViewportDesc {
        x,
        y,
        width,
        height,
        min_depth,
        max_depth,
    });
    pb.extend_from_slice(&words);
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
    let mut words = [0u32; 8];
    let len = encode_turing_clear_depth_stencil_into(z, stencil, &mut words);
    pb.extend_from_slice(&words[..len]);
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
        let mut words = [0u32; 28];
        let len = encode_turing_graphics_pipeline_into(
            TuringGraphicsPipelineDesc {
                width: self.width,
                height: self.height,
                alpha_blend: self.alpha_blend,
                depth_test: self.depth_test,
                depth_write: self.depth_write,
                msaa_mode: self.msaa_mode,
            },
            &mut words,
        );
        pb.extend_from_slice(&words[..len]);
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

/// Emits baseline Turing `0xC597` rasterizer, window, and ROP state matching Mesa NVK defaults.
pub fn emit_init_3d_context(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&TURING_INIT_3D_CONTEXT_WORDS);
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

/// Emits scissor rectangle `x, y, width, height` on viewport 0.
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
