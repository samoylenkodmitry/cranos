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

mod clear;
mod descriptors;
mod draw;
mod pipeline;
mod probes;
mod regs;

pub use cranos_runtime::shader_handles::{CrnpStageKey, fnv1a64, lookup_crnp_key, parse_crnv};
#[cfg(feature = "wgpu-custom")]
pub use cranos_runtime::shader_handles::{
    CrnvBlob, crnp_header, encode_crnp_v2_pack, encode_crnv_words, is_supported_sm,
};

pub use clear::clear_guest_texture;
pub use descriptors::{SamplerAddress, SamplerFilter, TicDesc, TscDesc, emit_bind_tex_pools};
pub use draw::{
    emit_bind_cbuf, emit_bind_index_buffer, emit_bind_shader_stage, emit_bind_vertex_stream,
    emit_draw_arrays_instanced, emit_draw_indexed_instanced, emit_invalidate_shaders,
    emit_vertex_attr, encode_vertex_attr, upload_shader_stage,
};
#[cfg_attr(not(feature = "wgpu-custom"), allow(unused_imports))]
pub use draw::{
    emit_bind_shader_local_memory, emit_bind_vertex_stream_ex, emit_disable_shader_stage,
    emit_disable_vertex_stream, emit_vertex_stream_substitute, encode_vertex_attr_inactive,
};
pub use pipeline::{
    BlendState, GraphicsPipelineState, emit_bind_color_target_pitch, emit_blend_state,
    emit_clear_color, emit_flush_wfi, emit_init_3d_context, emit_scissor,
};
#[cfg_attr(not(feature = "wgpu-custom"), allow(unused_imports))]
pub use pipeline::{
    emit_bind_color_target_block_linear, emit_bind_color_target_pitch_bpp, emit_bind_depth_target,
    emit_clear_depth_stencil, emit_depth_func, emit_disable_color_targets,
    emit_disable_depth_target, emit_viewport,
};
pub use probes::{run_clear_and_tex_probe, run_cranpose_wgsl_probe, run_triangle_probe};
pub use regs::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BEGIN_OP_TRIANGLES,
    BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX,
};
#[cfg_attr(not(feature = "wgpu-custom"), allow(unused_imports))]
pub use regs::{
    ZT_FORMAT_S8Z24, ZT_FORMAT_X8Z24, ZT_FORMAT_Z16, ZT_FORMAT_ZF32, ZT_FORMAT_ZF32_X24S8,
};

#[expect(
    unused_imports,
    reason = "Turing 3D public API retained at crate::nvgpu_3d::*"
)]
pub use clear::clear_color_target_pitch;
#[expect(
    unused_imports,
    reason = "Turing 3D public API retained at crate::nvgpu_3d::*"
)]
pub use draw::{emit_draw_arrays, emit_draw_indexed};
