use core::sync::atomic::Ordering;

use wgpu::custom::{
    BoxSubmittedWorkDoneCallback, DispatchBlas, DispatchBuffer, DispatchCommandBuffer,
    DispatchQueueWriteBuffer, DispatchSurfaceOutputDetail, QueueInterface,
};

use crate::nvgpu_exec;
use crate::vram_arbiter;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::copy_strided_rows;
use cranos_runtime::shader_handles::SurfaceScope;

use super::super::encoder::CranosCommandBuffer;
use super::super::resources::{CranosBuffer, CranosStaging, CranosTexture, StubHandle};
use super::super::state::{GLOBAL_STATS, recycle_byte_scratch, recycle_ops_vec, take_byte_scratch};

#[derive(Debug, Clone)]
pub(super) struct CranosQueue {
    pub(super) owner_surface: SurfaceScope,
}

impl QueueInterface for CranosQueue {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: u64, data: &[u8]) {
        let Some(b) = buffer.as_custom::<CranosBuffer>() else {
            return;
        };
        if let Ok(mut sh) = b.0.shadow.lock() {
            let s = offset as usize;
            let e = (s + data.len()).min(sh.len());
            if e > s {
                sh[s..e].copy_from_slice(&data[..e - s]);
            }
        }
        if let Some(v) = b.0.vram {
            if vram_arbiter::can_submit_ui_gpu() {
                let _ =
                    nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(v.gpu_va + offset, data));
            } else {
                GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    fn create_staging_buffer(&self, size: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        Some(DispatchQueueWriteBuffer::custom(CranosStaging(
            take_byte_scratch(size.get() as usize, true),
        )))
    }
    fn validate_write_buffer(&self, _: &DispatchBuffer, _: u64, _: wgpu::BufferSize) -> Option<()> {
        Some(())
    }
    fn write_staging_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: u64,
        staging: DispatchQueueWriteBuffer,
    ) {
        if let Some(s) = staging.as_custom::<CranosStaging>() {
            self.write_buffer(buffer, offset, &s.0);
        }
    }
    fn write_texture(
        &self,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        let Some(t) = dst.texture.as_custom::<CranosTexture>() else {
            return;
        };
        let bpp = t.inner.bpp as usize;
        let ox = dst.origin.x.min(t.inner.width) as usize;
        let oy = dst.origin.y.min(t.inner.height) as usize;
        let copy_px = size.width.min(t.inner.width.saturating_sub(dst.origin.x)) as usize;
        let rows = size.height.min(t.inner.height.saturating_sub(dst.origin.y)) as usize;
        let copy_w = copy_px * bpp;
        if copy_w == 0 || rows == 0 {
            return;
        }
        let pitch = t.inner.pitch_bytes as usize;
        let src_bpr = layout.bytes_per_row.map_or(copy_w, |v| v as usize);
        let base = layout.offset as usize;
        let span_len = rows * pitch;
        let start_row = oy * pitch;
        let dst_x = ox * bpp;
        let mut uploaded_from_shadow = false;
        if let Ok(mut sh) = t.inner.shadow.lock()
            && start_row + span_len <= sh.len()
        {
            copy_strided_rows(
                &mut sh[start_row..start_row + span_len],
                pitch,
                dst_x,
                data,
                base,
                src_bpr,
                copy_w,
                rows,
            );
            t.inner.active_bl.store(false, Ordering::Release);
            if let Some(v) = t.inner.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let voff = start_row as u64;
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + voff, &sh[start_row..start_row + span_len])
                });
            }
            uploaded_from_shadow = true;
        }
        if !uploaded_from_shadow {
            t.inner.active_bl.store(false, Ordering::Release);
            if let Some(v) = t.inner.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let voff = start_row as u64;
                if dst_x == 0
                    && copy_w == pitch
                    && src_bpr == pitch
                    && base.saturating_add(span_len) <= data.len()
                {
                    let _ = nvgpu_exec::with_compute(|st| {
                        st.upload_bytes_to_vram(v.gpu_va + voff, &data[base..base + span_len])
                    });
                } else {
                    let mut span = take_byte_scratch(span_len, true);
                    copy_strided_rows(&mut span, pitch, dst_x, data, base, src_bpr, copy_w, rows);
                    let _ = nvgpu_exec::with_compute(|st| {
                        st.upload_bytes_to_vram(v.gpu_va + voff, &span)
                    });
                    recycle_byte_scratch(span);
                }
            }
        }
    }
    fn submit(
        &self,
        command_buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>,
    ) -> Option<u64> {
        let seq = GLOBAL_STATS.submits.fetch_add(1, Ordering::AcqRel) + 1;
        for cb in command_buffers {
            let Some(ccb) = cb.as_custom::<CranosCommandBuffer>() else {
                continue;
            };
            let mut ops = ccb
                .0
                .lock()
                .map(|mut g| core::mem::take(&mut *g))
                .unwrap_or_default();
            for op in ops.drain(..) {
                self.execute_recorded_op(op);
            }
            recycle_ops_vec(ops);
        }
        Some(seq)
    }
    fn get_timestamp_period(&self) -> f32 {
        1.0 // Turing PTIMER RELEASE1 tick = 1.0 ns
    }
    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        callback();
    }
    fn compact_blas(&self, _: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn present(&self, _: &DispatchSurfaceOutputDetail) {}
}
