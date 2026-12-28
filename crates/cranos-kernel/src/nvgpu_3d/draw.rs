use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::gpu_audio_session_hotpath::encode_shader_stage_blob_into;

use crate::nvgpu_exec::{ComputeState, nvm_hdr};

use super::regs::{
    INV_SHADER_ALL, NVC5C0_SET_SHADER_LOCAL_MEMORY_A,
    NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, NVC597_BEGIN,
    NVC597_BIND_GROUP_CONSTANT_BUFFER_0, NVC597_END, NVC597_INVALIDATE_SHADER_CACHES_NO_WFI,
    NVC597_SET_CONSTANT_BUFFER_SELECTOR_A, NVC597_SET_GLOBAL_BASE_VERTEX_INDEX,
    NVC597_SET_INDEX_BUFFER_A, NVC597_SET_INDEX_BUFFER_E, NVC597_SET_INDEX_BUFFER_F,
    NVC597_SET_INDEX_BUFFER_SIZE_A, NVC597_SET_INSTANCE_COUNT,
    NVC597_SET_PIPELINE_PROGRAM_ADDRESS_A_0, NVC597_SET_PIPELINE_REGISTER_COUNT_0,
    NVC597_SET_PIPELINE_SHADER_0, NVC597_SET_SHADER_LOCAL_MEMORY_A,
    NVC597_SET_SHADER_LOCAL_MEMORY_WINDOW, NVC597_SET_VERTEX_ARRAY_START,
    NVC597_SET_VERTEX_ATTRIBUTE_A_0, NVC597_SET_VERTEX_ID_BASE,
    NVC597_SET_VERTEX_STREAM_A_FORMAT_0, NVC597_SET_VERTEX_STREAM_INSTANCE_A_0,
    NVC597_SET_VERTEX_STREAM_SIZE_A_0, NVC597_SET_VERTEX_STREAM_SUBSTITUTE_A, NVC597_WAIT_FOR_IDLE,
    SUBC_3D, SUBC_COMPUTE,
};

/// Disables one graphics shader stage (`stage_type` matches hardware pipeline program slot).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn emit_disable_shader_stage(pb: &mut Vec<u32>, stage_type: u32) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_SET_PIPELINE_SHADER_0 + stage_type * 64, 1),
        stage_type << 4,
    ]);
}

/// Uploads a 128-byte Turing `0xC597` SPH header followed immediately by `sm_75` SASS bytes.
/// `dst_va` must be 128-byte aligned so both header and first SASS instruction meet hardware alignment.
pub fn upload_shader_stage(
    st: &mut ComputeState,
    dst_va: u64,
    hdr: &[u32; 32],
    code: &[u8],
) -> Result<(), String> {
    const STACK_STAGE_BYTES: usize = 4096;
    let padded_code = (code.len() + 127) & !127;
    let total = 128 + padded_code;
    if total <= STACK_STAGE_BYTES {
        let mut stack_blob = [0u8; STACK_STAGE_BYTES];
        let written = encode_shader_stage_blob_into(hdr, code, &mut stack_blob)
            .expect("stack shader stage fits within 4096 bytes");
        return st.upload_bytes_to_vram(dst_va, &stack_blob[..written]);
    }
    let mut blob = vec![0u8; total];
    let written = encode_shader_stage_blob_into(hdr, code, &mut blob)
        .expect("heap shader stage fits exact length");
    st.upload_bytes_to_vram(dst_va, &blob[..written])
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
        nvm_hdr(
            SUBC_COMPUTE,
            NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
            3,
        ),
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
        nvm_hdr(
            SUBC_3D,
            NVC597_SET_VERTEX_STREAM_A_FORMAT_0 + stream * 16,
            4,
        ),
        (stride_bytes & 0xFFF) | (1 << 12),
        (vb_va >> 32) as u32,
        vb_va as u32,
        inst,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_SIZE_A_0 + stream * 8, 2),
        0,
        size_bytes,
        nvm_hdr(
            SUBC_3D,
            NVC597_SET_VERTEX_STREAM_INSTANCE_A_0 + stream * 4,
            1,
        ),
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
        nvm_hdr(
            SUBC_3D,
            NVC597_SET_VERTEX_STREAM_A_FORMAT_0 + stream * 16,
            1,
        ),
        0,
        nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_STREAM_SIZE_A_0 + stream * 8, 2),
        0,
        0,
        nvm_hdr(
            SUBC_3D,
            NVC597_SET_VERTEX_STREAM_INSTANCE_A_0 + stream * 4,
            1,
        ),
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

/// Emits instruction, global-data, and constant shader cache invalidation without WFI.
pub fn emit_invalidate_shaders(pb: &mut Vec<u32>) {
    pb.extend_from_slice(&[
        nvm_hdr(SUBC_3D, NVC597_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
        INV_SHADER_ALL,
    ]);
}

/// Emits one vertex attribute format word at `location`.
pub fn emit_vertex_attr(pb: &mut Vec<u32>, location: u32, encoded: u32) {
    if location < 32 {
        pb.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ATTRIBUTE_A_0 + location * 4, 1),
            encoded,
        ]);
    }
}
