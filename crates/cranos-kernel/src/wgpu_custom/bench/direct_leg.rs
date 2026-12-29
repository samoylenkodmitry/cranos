use alloc::vec::Vec;

use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX,
};

use super::dry_run::BenchLegStats;

/// Benchmarks direct inline Turing `0xC597` pushbuffer emission for `keys` dynamic-uniform
/// quad draws into one reused buffer (zero `wgpu::custom` or `PassCmd` indirection).
pub fn bench_direct_0xc597_keys(keys: usize, frames: usize) -> BenchLegStats {
    let mut pb = Vec::<u32>::with_capacity(4096);
    let attr0 = nvgpu_3d::encode_vertex_attr(0, 0, 0x04, 0x07);
    let attr1 = nvgpu_3d::encode_vertex_attr(0, 8, 0x04, 0x07);
    let inactive = nvgpu_3d::encode_vertex_attr_inactive();
    let mut emit_one = || -> usize {
        pb.clear();
        nvgpu_3d::emit_init_3d_context(&mut pb);
        nvgpu_3d::emit_bind_color_target_pitch_bpp(
            &mut pb,
            0x3000_0000,
            800,
            320,
            800 * 4,
            4,
            true,
        );
        nvgpu_3d::emit_clear_color(&mut pb, [0.0, 0.0, 0.0, 0.0]);
        nvgpu_3d::emit_invalidate_shaders(&mut pb);
        GraphicsPipelineState {
            width: 800,
            height: 320,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        nvgpu_3d::emit_blend_state(&mut pb, None);
        nvgpu_3d::emit_depth_func(&mut pb, 0x0207);
        nvgpu_3d::emit_vertex_attr(&mut pb, 0, attr0);
        nvgpu_3d::emit_vertex_attr(&mut pb, 1, attr1);
        for loc in 2..16u32 {
            nvgpu_3d::emit_vertex_attr(&mut pb, loc, inactive);
        }
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_vertex_stream_ex(&mut pb, 0, 0x1000_0000, 96, 16, false);
        for slot in 1..16u32 {
            nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot);
        }
        for k in 0..keys {
            let x = ((k % 10) * 76 + 16) as u32;
            let y = ((k / 10) * 60 + 16) as u32;
            let va = 0x1000_0000u64 + (k as u64) * 256;
            nvgpu_3d::emit_scissor(&mut pb, x, y, 72, 56);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 2, va, 64);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 2, va, 64);
            nvgpu_3d::emit_draw_arrays_instanced(&mut pb, BEGIN_OP_TRIANGLES, 0, 6, 0, 1);
        }
        nvgpu_3d::emit_flush_wfi(&mut pb);
        core::hint::black_box(&pb);
        pb.len()
    };

    let _ = emit_one();
    let (a0, b0) = crate::mem::alloc_counters();
    let t0 = crate::cpu::now_nanos();
    let mut words = 0u64;
    for _ in 0..frames {
        words += emit_one() as u64;
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let n = frames.max(1) as u64;
    BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: 1,
        draws_per_frame: keys as u64,
        pb_words_per_frame: words / n,
    }
}
