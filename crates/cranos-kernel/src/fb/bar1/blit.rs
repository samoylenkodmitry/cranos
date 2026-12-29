use super::super::*;
use super::state::{bar1_vram_shift_bytes, bar1_writes_allowed};

#[allow(clippy::too_many_arguments)]
pub(in crate::fb) unsafe fn copy_packed_rows_to_bar1(
    fb: &Framebuffer,
    src_base: *const u32,
    x: usize,
    y: usize,
    copy_w: usize,
    copy_h: usize,
    src_stride: usize,
    avx2: bool,
) {
    let shift_bytes = bar1_vram_shift_bytes();
    let dst_stride = fb.stride as usize;
    for row in 0..copy_h {
        let Some(clip) = clip_bar1_row_words(x, y + row, copy_w, dst_stride, shift_bytes) else {
            continue;
        };
        let src_off = (y + row) * src_stride + x + clip.skip_pixels;
        let src_ptr = unsafe { src_base.add(src_off) };
        let dst_ptr = unsafe { fb.ptr.add(clip.bar1_word_offset) };
        #[cfg(feature = "avx2")]
        if avx2 {
            unsafe { stream_u32_row_avx2(src_ptr, dst_ptr, clip.len_pixels) };
        } else {
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, clip.len_pixels) };
        }
        #[cfg(not(feature = "avx2"))]
        {
            let _ = avx2;
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, clip.len_pixels) };
        }
    }
    #[cfg(feature = "avx2")]
    if avx2 {
        unsafe { sfence() };
    }
}

pub(super) fn redraw_full_shadow_to_bar1() {
    if !bar1_writes_allowed() {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    if is_live_cursor_active() {
        let (cx, cy) = live_cursor_pos();
        fb.draw_cursor(cx, cy);
    }
}
