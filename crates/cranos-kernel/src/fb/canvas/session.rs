use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::PixelFormat;

use crate::sync::SpinMutex;

use super::super::{
    Framebuffer, bar1_vram_shift_bytes, bar1_writes_allowed, copy_packed_rows_to_bar1,
};
use super::live::{LIVE_FB_PTR, is_live_cursor_active, live_cursor_pos, pump_live_mid_inference};

pub(super) static CANVAS_DIRTY: AtomicBool = AtomicBool::new(false);
static CANVAS_DOUBLEBUF: AtomicBool = AtomicBool::new(false);
static CANVAS_PRESENTED: AtomicBool = AtomicBool::new(false);
static CANVAS_SHOW_CURSOR: AtomicBool = AtomicBool::new(true);
static CANVAS_BACKBUF: SpinMutex<Vec<u32>> = SpinMutex::new(Vec::new());

pub fn take_canvas_dirty() -> bool {
    CANVAS_DIRTY.swap(false, Ordering::AcqRel)
}

pub fn canvas_begin_script() {
    CANVAS_DIRTY.store(false, Ordering::Release);
    CANVAS_DOUBLEBUF.store(false, Ordering::Release);
    CANVAS_PRESENTED.store(false, Ordering::Release);
    CANVAS_SHOW_CURSOR.store(true, Ordering::Release);
}

pub fn canvas_set_cursor(show: bool) {
    CANVAS_SHOW_CURSOR.store(show, Ordering::Release);
}

/// Enables tear-free RAM double-buffering for 60 FPS CranScript animations/games.
pub fn canvas_begin_doublebuf() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let need = (fb.width as usize).saturating_mul(fb.height as usize);
    let mut bb = CANVAS_BACKBUF.lock();
    if bb.len() != need {
        bb.resize(need, 0);
    }
    drop(bb);
    CANVAS_DOUBLEBUF.store(true, Ordering::Release);
}

/// Blits the completed RAM backbuffer to the PAT-WC GOP framebuffer in one sequential pass,
/// updates USB/PS2 pointer state, keeps the hardware cursor steady, and pumps HDA timers.
pub fn canvas_present() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if !ptr.is_null() && CANVAS_DOUBLEBUF.load(Ordering::Acquire) {
        let fb = unsafe { &mut *ptr };
        let bar1_ok = bar1_writes_allowed();
        if bar1_ok {
            fb.hide_cursor();
        }
        let w = fb.width as usize;
        let h = fb.height as usize;
        {
            let bb = CANVAS_BACKBUF.lock();
            if bb.len() >= w * h {
                if bar1_ok {
                    unsafe {
                        copy_packed_rows_to_bar1(fb, bb.as_ptr(), 0, 0, w, h, w, false);
                    }
                }
                if fb.shadow.len() == w * h {
                    fb.shadow.copy_from_slice(&bb[..w * h]);
                    fb.mark_content_completed();
                }
            }
        }
        CANVAS_DIRTY.store(true, Ordering::Release);
        CANVAS_PRESENTED.store(true, Ordering::Release);
    }
    pump_live_mid_inference();
    if CANVAS_SHOW_CURSOR.load(Ordering::Acquire) && is_live_cursor_active() && !ptr.is_null() {
        let fb = unsafe { &mut *ptr };
        let (cx, cy) = live_cursor_pos();
        fb.draw_cursor(cx, cy);
    }
}

/// Finishes a CranScript canvas session: flushes an unpresented backbuffer if needed,
/// frees the temporary RAM backbuffer, and returns `(drew_canvas, was_interactive_loop)`.
pub fn canvas_end_script() -> (bool, bool) {
    let was_db = CANVAS_DOUBLEBUF.swap(false, Ordering::AcqRel);
    let presented = CANVAS_PRESENTED.swap(false, Ordering::AcqRel);
    let dirty = CANVAS_DIRTY.swap(false, Ordering::AcqRel);
    if was_db {
        let bb = core::mem::take(&mut *CANVAS_BACKBUF.lock());
        if dirty && !presented {
            let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                let fb = unsafe { &mut *ptr };
                let bar1_ok = bar1_writes_allowed();
                if bar1_ok {
                    fb.hide_cursor();
                }
                let w = fb.width as usize;
                let h = fb.height as usize;
                if bb.len() >= w * h {
                    if bar1_ok {
                        unsafe {
                            copy_packed_rows_to_bar1(fb, bb.as_ptr(), 0, 0, w, h, w, false);
                        }
                    }
                    if fb.shadow.len() == w * h {
                        fb.shadow.copy_from_slice(&bb[..w * h]);
                        fb.frame_seq = fb.frame_seq.wrapping_add(1);
                        fb.mark_content_completed();
                    }
                }
            }
        }
    }
    (dirty || presented, presented)
}

pub fn canvas_dims() -> (u32, u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        (0, 0)
    } else {
        let fb = unsafe { &*ptr };
        (fb.width, fb.height)
    }
}

#[inline]
pub(in crate::fb) fn pack_rgb_fmt(format: PixelFormat, r: u8, g: u8, b: u8) -> u32 {
    match format {
        PixelFormat::Bgrx8 => (b as u32) | ((g as u32) << 8) | ((r as u32) << 16),
        PixelFormat::Rgbx8 => (r as u32) | ((g as u32) << 8) | ((b as u32) << 16),
    }
}

#[inline]
pub(super) fn with_canvas_target<R>(
    fb: &mut Framebuffer,
    f: impl FnOnce(*mut u32, usize) -> R,
) -> R {
    let w = fb.width as usize;
    let h = fb.height as usize;
    if CANVAS_DOUBLEBUF.load(Ordering::Relaxed) {
        let mut bb = CANVAS_BACKBUF.lock();
        if bb.len() >= w * h {
            return f(bb.as_mut_ptr(), w);
        }
    }
    if (!bar1_writes_allowed() || bar1_vram_shift_bytes() != 0) && fb.shadow.len() >= w * h {
        return f(fb.shadow.as_mut_ptr(), w);
    }
    if fb.cursor_drawn {
        fb.hide_cursor();
    }
    f(fb.ptr, fb.stride as usize)
}
