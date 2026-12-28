use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::{self, TicDesc};
use crate::nvgpu_exec;
use crate::vram_arbiter::UiVramSlice;
use cranos_runtime::wgpu_batch::{
    PassBatchScratch, SSBO_SNAP_BYTES, TEX_POOL_BYTES, resolve_buffer_binding,
};

use super::super::encoder::PassCmd;
use super::super::resources::{BoundResource, TextureInner};

fn encode_tex_desc(tex: &TextureInner) -> Option<[u8; 32]> {
    if tex.depth_format == Some(nvgpu_3d::ZT_FORMAT_ZF32) {
        return tex.vram.map(|tv| {
            TicDesc::block_linear_2d_r32f(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
        });
    }
    let use_bl = tex.active_bl.load(Ordering::Acquire);
    let bl_s = if use_bl {
        tex.bl_vram.lock().ok().and_then(|g| *g)
    } else {
        None
    };
    if let Some(tv) = bl_s {
        Some(if tex.bpp == 1 {
            TicDesc::block_linear_2d_r8(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
        } else {
            TicDesc::block_linear_2d_rgba8(tv.gpu_va, tex.width, tex.height, 0, tex.bgra).to_bytes()
        })
    } else {
        tex.vram.map(|tv| {
            if tex.bpp == 1 {
                TicDesc::pitch_2d_r8(tv.gpu_va, tex.width, tex.height, tex.pitch_bytes).to_bytes()
            } else {
                TicDesc::pitch_2d_rgba8(tv.gpu_va, tex.width, tex.height, tex.pitch_bytes, tex.bgra)
                    .to_bytes()
            }
        })
    }
}

pub(super) fn scan_and_stage_batch(
    cmds: &[PassCmd],
    start: usize,
    batch: &mut PassBatchScratch,
) -> usize {
    batch.begin_batch();
    let mut end = start;
    while end < cmds.len() {
        if let PassCmd::SetBindGroup {
            group,
            entries,
            dyn_offsets,
        } = &cmds[end]
        {
            let mut conflict = false;
            let mut needs_ssbo = false;
            let mut cached_tics: [Option<[u8; 32]>; 16] = [None; 16];
            let mut cached_tscs: [Option<[u8; 32]>; 16] = [None; 16];
            for (ei, e) in entries.iter().enumerate() {
                match e {
                    BoundResource::Texture { binding, tex } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64
                            && let Some(desc) = encode_tex_desc(tex)
                        {
                            if ei < cached_tics.len() {
                                cached_tics[ei] = Some(desc);
                            }
                            if batch.has_tic_conflict(slot, &desc) {
                                conflict = true;
                            }
                        }
                    }
                    BoundResource::Sampler { binding, tsc } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64 {
                            let desc = tsc.to_bytes();
                            if ei < cached_tscs.len() {
                                cached_tscs[ei] = Some(desc);
                            }
                            if batch.has_tsc_conflict(slot, &desc) {
                                conflict = true;
                            }
                        }
                    }
                    BoundResource::Buffer { storage: true, .. } => needs_ssbo = true,
                    BoundResource::Buffer { .. } => {}
                }
            }
            if end > start && (conflict || (needs_ssbo && !batch.can_fit_ssbo_snap())) {
                break;
            }
            let mut touched_ssbo = false;
            let mut dyn_cur = 0usize;
            let offs = dyn_offsets.as_slice();
            for (ei, e) in entries.iter().enumerate() {
                match e {
                    BoundResource::Texture { binding, tex } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64 {
                            let desc = if ei < cached_tics.len() {
                                cached_tics[ei]
                            } else {
                                encode_tex_desc(tex)
                            };
                            if let Some(desc) = desc {
                                batch.write_tic(slot, &desc);
                            }
                        }
                    }
                    BoundResource::Sampler { binding, tsc } => {
                        let slot = (*group as usize) * 16 + (*binding as usize);
                        if slot < 64 {
                            let desc = if ei < cached_tscs.len() {
                                cached_tscs[ei].unwrap_or_else(|| tsc.to_bytes())
                            } else {
                                tsc.to_bytes()
                            };
                            batch.write_tsc(slot, &desc);
                        }
                    }
                    BoundResource::Buffer {
                        binding,
                        va,
                        buf_end,
                        size,
                        explicit_size,
                        storage: true,
                        dynamic_offset,
                        ..
                    } => {
                        let (rva, rsz) = resolve_buffer_binding(
                            *va,
                            *buf_end,
                            *size,
                            *explicit_size,
                            *dynamic_offset,
                            offs,
                            &mut dyn_cur,
                        );
                        let slot = (*group as usize) * 8 + (*binding as usize);
                        if batch.write_ssbo_entry(slot, rva, rsz) {
                            touched_ssbo = true;
                        }
                    }
                    BoundResource::Buffer {
                        dynamic_offset: true,
                        ..
                    } => {
                        dyn_cur += 1;
                    }
                    BoundResource::Buffer { .. } => {}
                }
            }
            let _ = batch.record_cmd_ssbo(end, touched_ssbo);
        }
        end += 1;
    }
    end
}

pub(super) fn upload_batch_pools(
    st: &mut nvgpu_exec::ComputeState,
    scratch: Option<UiVramSlice>,
    batch: &PassBatchScratch,
    pb: &mut Vec<u32>,
) -> Result<(), String> {
    let Some(pool) = scratch else {
        return Ok(());
    };
    if let Some(tic_range) = batch.dirty_tic_range() {
        st.upload_bytes_to_vram(
            pool.gpu_va + tic_range.start as u64,
            &batch.tic_bytes()[tic_range],
        )?;
    }
    if let Some(tsc_range) = batch.dirty_tsc_range() {
        st.upload_bytes_to_vram(
            pool.gpu_va + TEX_POOL_BYTES as u64 + tsc_range.start as u64,
            &batch.tsc_bytes()[tsc_range],
        )?;
    }
    if batch.has_dirty_tex_pools() {
        nvgpu_3d::emit_bind_tex_pools(pb, pool.gpu_va, 63, pool.gpu_va + TEX_POOL_BYTES as u64, 63);
    }
    for (si, snap) in batch.ssbo_snaps().iter().enumerate() {
        st.upload_bytes_to_vram(pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64, snap)?;
    }
    Ok(())
}
