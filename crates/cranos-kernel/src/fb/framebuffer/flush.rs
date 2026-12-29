use super::super::*;
use super::state::Framebuffer;

impl Framebuffer {
    /// Presents a pre-composited rectangle from `self.shadow` to GOP VRAM via RTX DMA or AVX2 WC.
    pub fn flush_shadow_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        if !bar1_writes_allowed() {
            self.mark_content_completed();
            return;
        }
        let copy_w = w.min(self.width - x) as usize;
        let copy_h = h.min(self.height - y) as usize;
        let rect_bytes = copy_w * copy_h * 4;
        let avx2 = has_avx2();
        let shift_bytes = bar1_vram_shift_bytes();
        let try_gpu = shift_bytes == 0
            && rect_bytes >= crate::nvgpu_ui::GPU_DMA_MIN_BYTES
            && crate::nvgpu_ui::is_ready();
        let t0 = crate::cpu::now_nanos();
        let mut presented_gpu = false;
        if try_gpu {
            for row in 0..copy_h {
                let sh_ptr = unsafe {
                    self.shadow
                        .as_ptr()
                        .add((y as usize + row) * fb_w + x as usize)
                };
                crate::nvgpu::flush_dma_pub(sh_ptr as u64, copy_w * 4);
            }
            if crate::nvgpu_ui::try_present_rect(x, y, copy_w as u32, copy_h as u32) {
                presented_gpu = true;
            }
        }
        if !presented_gpu {
            unsafe {
                copy_packed_rows_to_bar1(
                    self,
                    self.shadow.as_ptr(),
                    x as usize,
                    y as usize,
                    copy_w,
                    copy_h,
                    fb_w,
                    avx2,
                );
            }
        }
        let dt_us = crate::cpu::now_nanos().saturating_sub(t0) / 1000;
        UI_LAST_US.store(dt_us, Ordering::Relaxed);
        UI_TOTAL_US.fetch_add(dt_us, Ordering::Relaxed);
        UI_TOTAL_BYTES.fetch_add(rect_bytes as u64, Ordering::Relaxed);
        if presented_gpu {
            UI_GPU_BLITS.fetch_add(1, Ordering::Relaxed);
        } else {
            UI_CPU_BLITS.fetch_add(1, Ordering::Relaxed);
        }
        self.mark_content_completed();
    }
}
