use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::gpu_audio_session_hotpath::{
    ClearProbeView, TriangleProbeView, TuringPipelineDesc, WgslProbeView,
    encode_turing_pipeline_state_into, write_nvgpu_3d_clear_probe_json_into,
    write_nvgpu_3d_triangle_probe_json_into, write_nvgpu_3d_wgsl_probe_json_into,
};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::encode_turing_tex_pools_words;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{pack_f32_le_into, pack_u16_le_into};

use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec::{self, nvm_hdr};
use crate::nvgpu_ui;
use crate::vram_arbiter;

use super::clear::clear_color_target_pitch;
use super::descriptors::{SamplerAddress, SamplerFilter, TicDesc, TscDesc, emit_bind_tex_pools};
use super::draw::{
    emit_bind_cbuf, emit_bind_index_buffer, emit_bind_shader_stage, emit_bind_vertex_stream,
    emit_draw_arrays, emit_draw_indexed, emit_invalidate_shaders, encode_vertex_attr,
    upload_shader_stage,
};
use super::pipeline::{
    GraphicsPipelineState, emit_bind_color_target_pitch, emit_clear_color, emit_flush_wfi,
    emit_init_3d_context,
};
use super::regs::{
    ATTR_FMT_R32_G32, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT, BEGIN_OP_TRIANGLES,
    BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, NVC597_CLEAR_SURFACE, NVC597_SET_VERTEX_ATTRIBUTE_A_0,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SUBC_3D,
};

fn alloc_gop_probe_base(total_need: u64, too_small_err: &'static str) -> Result<u64, String> {
    if !vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from(
            "GPU busy with LLM decode batch or not initialized",
        ));
    }
    let (scratch_va, scratch_bytes) = nvgpu_ui::gop_scratch_region()
        .ok_or_else(|| String::from("GOP reserve scratch region unavailable"))?;
    if scratch_bytes < total_need + 0x1000 {
        return Err(String::from(too_small_err));
    }
    // Use the tail of GOP scratch so early UI bump allocations stay undisturbed.
    Ok((scratch_va + scratch_bytes - total_need) & !0xFFF)
}

fn px_at(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y * w + x) * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

/// End-to-end hardware test inside `GOP_VRAM_RESERVE` (`0 MiB` LLM cost):
/// binds `TIC` (linear + block-linear) & `TSC` descriptor pools, emits pipeline state,
/// performs a `64x64` `RGBA8` `0xC597` ROP clear, and checks every pixel via DMA readback.
pub fn run_clear_and_tex_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4; // 256 B
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0x1000 + RT_BYTES as u64; // 20 KiB near end of GOP scratch
    let base_va = alloc_gop_probe_base(
        TOTAL_NEED,
        "GOP reserve scratch too small for 3D clear probe",
    )?;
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

    let mut rt_buf = vec![0u8; RT_BYTES];
    let rgba = [0x40 as f32 / 255.0, 0x80 as f32 / 255.0, 1.0, 1.0];
    let want: [u8; 4] = [0x40, 0x80, 0xFF, 0xFF];

    let sem = nvgpu_exec::with_compute(|st| {
        st.upload_bytes_to_vram(tic_va, &tic_pool)?;
        st.upload_bytes_to_vram(tsc_va, &tsc_pool)?;
        st.upload_bytes_to_vram(rt_va, &rt_buf)?;
        let mut setup = [0u32; 64];
        let pool_words = encode_turing_tex_pools_words(tic_va, 1, tsc_va, 1);
        setup[..pool_words.len()].copy_from_slice(&pool_words);
        let pipe_len = encode_turing_pipeline_state_into(
            TuringPipelineDesc {
                width: W,
                height: H,
                alpha_blend: false,
                depth_test: false,
                depth_write: false,
                msaa_mode: 0,
            },
            &mut setup[pool_words.len()..],
        )
        .expect("tex pool + pipeline state fits in 64 words");
        let setup_len = pool_words.len() + pipe_len;
        let seq =
            clear_color_target_pitch(st, rt_va, W, H, PITCH, rgba, Some(&setup[..setup_len]))?;
        st.download_bytes_from_vram(rt_va, &mut rt_buf)?;
        Ok(seq)
    })?;

    let mut mismatches = 0usize;
    let first = [rt_buf[0], rt_buf[1], rt_buf[2], rt_buf[3]];
    for px in rt_buf.as_chunks::<4>().0 {
        if *px != want {
            mismatches += 1;
        }
    }
    let mut out = String::with_capacity(192);
    write_nvgpu_3d_clear_probe_json_into(
        &mut out,
        &ClearProbeView {
            ok: mismatches == 0,
            width: W,
            height: H,
            sem,
            first_rgba: first,
            want_rgba: want,
            mismatches,
        },
    );
    Ok(out)
}

/// End-to-end hardware-shaded `TURING_A` (`0xC597`) triangle probe inside `GOP_VRAM_RESERVE`
/// (`0 MiB` LLM cost). Compiles and verifies both:
/// 1. `TRI_VS` (`gl_VertexIndex` branched RGB triangle) + `TRI_FS` (perspective `ipa.pass`).
/// 2. `VB_UBO_VS` (hardware vertex stream + `cbuf[2]` uniform scale/offset) + `TRI_FS`.
pub fn run_triangle_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4;
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0xC000; // 48 KiB at tail of GOP scratch
    let base_va = alloc_gop_probe_base(
        TOTAL_NEED,
        "GOP reserve scratch too small for 3D triangle probe",
    )?;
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
    pack_f32_le_into(&verts, &mut vb_bytes);
    let mut ubo_bytes = [0u8; 256];
    let params: [f32; 4] = [0.75, 0.75, 0.0, 0.0];
    pack_f32_le_into(&params, &mut ubo_bytes);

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

        // Pass 1: `TRI_VS` (`gl_VertexIndex`) + `TRI_FS` (reuse one pushbuffer across staged syncs).
        let mut pb = Vec::with_capacity(288);
        emit_init_3d_context(&mut pb);
        GraphicsPipelineState {
            width: W,
            height: H,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        emit_bind_color_target_pitch(&mut pb, rt1_va, W, H, PITCH);
        emit_clear_color(&mut pb, bg_f32);
        // Submit verified baseline 3D context + clear in a single batch.
        st.submit_gr_sync(&pb, 2000, "turing_3d_tri_ctx")?;

        pb.clear();
        emit_invalidate_shaders(&mut pb);
        emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            vs_tri_va,
            nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        );
        emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            fs_tri_va,
            nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        );
        st.submit_gr_sync(&pb, 2000, "turing_3d_tri_bind")?;

        pb.clear();
        emit_draw_arrays(&mut pb, BEGIN_OP_TRIANGLES, 0, 3);
        emit_flush_wfi(&mut pb);
        let s1 = st.submit_gr_sync(&pb, 2000, "turing_3d_tri_vid_draw")?;
        st.download_bytes_from_vram(rt1_va, &mut rt1)?;

        // Pass 2: `VB_UBO_VS` (vertex stream 0 + `cbuf[2]` UBO) + `TRI_FS`.
        pb.clear();
        emit_bind_color_target_pitch(&mut pb, rt2_va, W, H, PITCH);
        pb.extend_from_slice(&[nvm_hdr(SUBC_3D, NVC597_CLEAR_SURFACE, 1), 0x3C]);
        emit_invalidate_shaders(&mut pb);
        emit_bind_vertex_stream(&mut pb, 0, vb_va, vb_bytes.len() as u32, 24);
        pb.extend_from_slice(&[
            nvm_hdr(SUBC_3D, NVC597_SET_VERTEX_ATTRIBUTE_A_0, 2),
            encode_vertex_attr(0, 0, ATTR_FMT_R32_G32, ATTR_NUM_FLOAT),
            encode_vertex_attr(0, 8, ATTR_FMT_R32_G32_B32_A32, ATTR_NUM_FLOAT),
        ]);
        emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 2, ubo_va, 256);
        emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            vs_vb_va,
            nvgpu_3d_shaders::VB_UBO_VS_NUM_GPRS,
        );
        emit_draw_arrays(&mut pb, BEGIN_OP_TRIANGLES, 0, 3);
        emit_flush_wfi(&mut pb);
        let s2 = st.submit_gr_sync(&pb, 2000, "turing_3d_tri_vb_ubo")?;
        st.download_bytes_from_vram(rt2_va, &mut rt2)?;
        Ok((s1, s2))
    })?;

    let corner = px_at(&rt1, W, 0, 0);
    let center = px_at(&rt1, W, 32, 32);
    let near_r = px_at(&rt1, W, 12, 54);
    let near_g = px_at(&rt1, W, 52, 54);
    let near_b = px_at(&rt1, W, 32, 12);
    let shaded_px = rt1
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p != bg_u8)
        .count();
    let vb_diffs = rt1
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rt2.as_chunks::<4>().0.iter())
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
    let mut out = String::with_capacity(320);
    write_nvgpu_3d_triangle_probe_json_into(
        &mut out,
        &TriangleProbeView {
            ok,
            width: W,
            height: H,
            sem_vid: sem1,
            sem_vb_ubo: sem2,
            shaded_px,
            vb_ubo_diffs: vb_diffs,
            corner,
            center,
            near_r,
            near_g,
            near_b,
        },
    );
    Ok(out)
}

/// Runs Cranpose's verbatim production `runtime_shader_prelude.wgsl::fullscreen_vs` and
/// `rounded_alpha_mask.wgsl::effect_fs` (compiled offline via `naga 31.0.1` + Mesa 26.0.1 NAK)
/// with an indexed 6-index quad (`u16`), `cbuf[5]` 1 KiB uniform table, hardware `TXQ.DIMS`,
/// and bindless 2D `TIC[0]`/`TSC[1]` TMU sampling inside `GOP_VRAM_RESERVE` (`0 MiB` LLM VRAM).
pub fn run_cranpose_wgsl_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4;
    const RT_BYTES: usize = (PITCH * H) as usize; // 16 KiB
    const TOTAL_NEED: u64 = 0xD000; // 52 KiB at tail of GOP scratch
    let base_va = alloc_gop_probe_base(
        TOTAL_NEED,
        "GOP reserve scratch too small for WGSL quad probe",
    )?;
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
    let mut px_buf = vec![0u8; RT_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = ((y * W + x) * 4) as usize;
            let c = if x < W / 2 { orange } else { cyan };
            px_buf[off..off + 4].copy_from_slice(&c);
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
    pack_f32_le_into(&u_floats, &mut ubo_bytes);

    let indices: [u16; 6] = [0, 1, 2, 2, 1, 3];
    let mut ib_bytes = [0u8; 16];
    pack_u16_le_into(&indices, &mut ib_bytes);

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
        st.upload_bytes_to_vram(src_va, &px_buf)?;

        let mut pb = Vec::with_capacity(384);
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
        st.download_bytes_from_vram(dst_va, &mut px_buf)?;
        Ok(seq)
    })?;

    let c_tl = px_at(&px_buf, W, 0, 0);
    let c_br = px_at(&px_buf, W, 63, 63);
    let left = px_at(&px_buf, W, 20, 32);
    let right = px_at(&px_buf, W, 44, 32);
    let masked_px = px_buf
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [0, 0, 0, 0])
        .count();
    let opaque_px = px_buf
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 255)
        .count();
    let ok = c_tl == [0, 0, 0, 0]
        && c_br == [0, 0, 0, 0]
        && left == orange
        && right == cyan
        && masked_px > 200
        && opaque_px > 3400;
    let mut out = String::with_capacity(320);
    write_nvgpu_3d_wgsl_probe_json_into(
        &mut out,
        &WgslProbeView {
            ok,
            sem,
            opaque_px,
            masked_px,
            corner_tl: c_tl,
            corner_br: c_br,
            left,
            right,
        },
    );
    Ok(out)
}
