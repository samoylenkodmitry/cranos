use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use cranos_boot_info::{FramebufferInfo, PixelFormat};

static DIAG_FB_ADDR: AtomicU64 = AtomicU64::new(0);
static DIAG_FB_STRIDE: AtomicU32 = AtomicU32::new(0);
static DIAG_FB_WIDTH: AtomicU32 = AtomicU32::new(0);
static DIAG_FB_HEIGHT: AtomicU32 = AtomicU32::new(0);

static LIVE_FB_PTR: AtomicPtr<Framebuffer> = AtomicPtr::new(core::ptr::null_mut());
static LIVE_CURSOR_X: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_Y: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static CANVAS_DIRTY: AtomicBool = AtomicBool::new(false);
static CANVAS_DOUBLEBUF: AtomicBool = AtomicBool::new(false);
static CANVAS_PRESENTED: AtomicBool = AtomicBool::new(false);
static mut CANVAS_BACKBUF: Vec<u32> = Vec::new();

pub fn register_live_fb(fb: &mut Framebuffer, cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
    LIVE_FB_PTR.store(fb as *mut Framebuffer, Ordering::Release);
}

pub fn sync_live_cursor(cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
}

/// Returns the most up-to-date hardware cursor position (including mid-inference moves),
/// preventing `render_cranpose_frame` from redrawing the cursor back at a stale coordinate.
pub fn live_cursor_pos() -> (u32, u32) {
    (
        LIVE_CURSOR_X.load(Ordering::Relaxed),
        LIVE_CURSOR_Y.load(Ordering::Relaxed),
    )
}

pub fn is_live_cursor_active() -> bool {
    LIVE_CURSOR_ACTIVE.load(Ordering::Relaxed)
}

/// Called periodically on Core 0 right between transformer layers so USB mouse motion
/// updates the GOP hardware cursor smoothly (~60-120 Hz) and thermal/fan control tracks
/// die temperature every 200 ms even during long prefill or NVMe model loading.
pub fn pump_live_mid_inference() {
    crate::xhci::poll_transfers_only();
    crate::ps2::poll();
    let (dx, dy, abs) = crate::input::take_live_pointer_delta();
    if dx != 0 || dy != 0 || abs.is_some() {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            let fb = unsafe { &mut *ptr };
            let max_x = fb.width.saturating_sub(1);
            let max_y = fb.height.saturating_sub(1);
            let (nx, ny) = if let Some((ax, ay)) = abs {
                (
                    ((ax as u64 * max_x as u64) / 32767) as u32,
                    ((ay as u64 * max_y as u64) / 32767) as u32,
                )
            } else {
                let cx = LIVE_CURSOR_X.load(Ordering::Relaxed) as i32;
                let cy = LIVE_CURSOR_Y.load(Ordering::Relaxed) as i32;
                (
                    (cx + dx).clamp(0, max_x as i32) as u32,
                    (cy + dy).clamp(0, max_y as i32) as u32,
                )
            };
            LIVE_CURSOR_X.store(nx, Ordering::Relaxed);
            LIVE_CURSOR_Y.store(ny, Ordering::Relaxed);
            LIVE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            fb.draw_cursor(nx, ny);
        }
    }
    crate::hda::poll();
    crate::power::tick(true);
}

pub fn register_diag_fb(info: &FramebufferInfo) {
    DIAG_FB_ADDR.store(info.phys_addr, Ordering::Relaxed);
    DIAG_FB_STRIDE.store(info.stride_pixels, Ordering::Relaxed);
    DIAG_FB_WIDTH.store(info.width, Ordering::Relaxed);
    DIAG_FB_HEIGHT.store(info.height, Ordering::Relaxed);
}

fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        b';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b'/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        b'\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b'*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        b'}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        b'>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        b'&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        b'~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        b'"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        b' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}

/// Paints a high-contrast panic banner directly onto the GOP framebuffer using a
/// built-in 5x7 bitmap font so panics remain readable on machines without serial output.
pub fn diag_panic_banner(msg: &str) {
    let base = DIAG_FB_ADDR.load(Ordering::Relaxed);
    let stride = DIAG_FB_STRIDE.load(Ordering::Relaxed) as usize;
    let width = DIAG_FB_WIDTH.load(Ordering::Relaxed) as usize;
    let height = DIAG_FB_HEIGHT.load(Ordering::Relaxed) as usize;
    if base == 0 || stride == 0 || width < 64 || height < 64 {
        return;
    }
    let ptr = base as *mut u32;
    let banner_h = height.min(260);
    for y in 0..banner_h {
        let bg = if y < 24 { 0x00F9_7316 } else { 0x001C_0A0A };
        for x in 0..width {
            unsafe { ptr.add(y * stride + x).write_volatile(bg) };
        }
    }
    let scale = 2usize;
    let char_w = 6 * scale;
    let char_h = 9 * scale;
    let mut cx = 16usize;
    let mut cy = 36usize;
    for b in msg.bytes() {
        if b == b'\n' || cx + char_w >= width.saturating_sub(16) {
            cx = 16;
            cy += char_h;
            if cy + char_h >= banner_h.saturating_sub(8) {
                break;
            }
            if b == b'\n' {
                continue;
            }
        }
        let rows = glyph_5x7(b);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = cy + ry * scale + sy;
                            if px < width && py < banner_h {
                                unsafe { ptr.add(py * stride + px).write_volatile(0x00FF_FFFF) };
                            }
                        }
                    }
                }
            }
        }
        cx += char_w;
    }
}

pub fn take_canvas_dirty() -> bool {
    CANVAS_DIRTY.swap(false, Ordering::AcqRel)
}

pub fn canvas_begin_script() {
    CANVAS_DIRTY.store(false, Ordering::Release);
    CANVAS_DOUBLEBUF.store(false, Ordering::Release);
    CANVAS_PRESENTED.store(false, Ordering::Release);
}

/// Enables tear-free RAM double-buffering for 60 FPS CranScript animations/games.
pub fn canvas_begin_doublebuf() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let need = (fb.width as usize).saturating_mul(fb.height as usize);
    unsafe {
        let bb = &mut *(&raw mut CANVAS_BACKBUF);
        if bb.len() != need {
            bb.resize(need, 0);
        }
    }
    CANVAS_DOUBLEBUF.store(true, Ordering::Release);
}

/// Blits the completed RAM backbuffer to the PAT-WC GOP framebuffer in one sequential pass
/// and pumps USB/PS2 mouse/keyboard + HDA audio timers.
pub fn canvas_present() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if !ptr.is_null() && CANVAS_DOUBLEBUF.load(Ordering::Acquire) {
        let fb = unsafe { &mut *ptr };
        fb.hide_cursor();
        let w = fb.width as usize;
        let h = fb.height as usize;
        let stride = fb.stride as usize;
        unsafe {
            let bb = &*(&raw const CANVAS_BACKBUF);
            if bb.len() >= w * h {
                for y in 0..h {
                    core::ptr::copy_nonoverlapping(
                        bb.as_ptr().add(y * w),
                        fb.ptr.add(y * stride),
                        w,
                    );
                }
            }
        }
        CANVAS_DIRTY.store(true, Ordering::Release);
        CANVAS_PRESENTED.store(true, Ordering::Release);
    }
    pump_live_mid_inference();
}

/// Finishes a CranScript canvas session: flushes an unpresented backbuffer if needed,
/// frees the temporary RAM backbuffer, and returns `(drew_canvas, was_interactive_loop)`.
pub fn canvas_end_script() -> (bool, bool) {
    let was_db = CANVAS_DOUBLEBUF.swap(false, Ordering::AcqRel);
    let presented = CANVAS_PRESENTED.swap(false, Ordering::AcqRel);
    let dirty = CANVAS_DIRTY.swap(false, Ordering::AcqRel);
    if was_db {
        if dirty && !presented {
            let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                let fb = unsafe { &mut *ptr };
                fb.hide_cursor();
                let w = fb.width as usize;
                let h = fb.height as usize;
                let stride = fb.stride as usize;
                unsafe {
                    let bb = &*(&raw const CANVAS_BACKBUF);
                    if bb.len() >= w * h {
                        for y in 0..h {
                            core::ptr::copy_nonoverlapping(
                                bb.as_ptr().add(y * w),
                                fb.ptr.add(y * stride),
                                w,
                            );
                        }
                    }
                }
            }
        }
        unsafe {
            *(&raw mut CANVAS_BACKBUF) = Vec::new();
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
unsafe fn canvas_target(fb: &mut Framebuffer) -> (*mut u32, usize) {
    if CANVAS_DOUBLEBUF.load(Ordering::Relaxed) {
        let bb = unsafe { &mut *(&raw mut CANVAS_BACKBUF) };
        let w = fb.width as usize;
        if bb.len() >= w * fb.height as usize {
            return (bb.as_mut_ptr(), w);
        }
    }
    if fb.cursor_drawn {
        fb.hide_cursor();
    }
    (fb.ptr, fb.stride as usize)
}

pub fn canvas_clear(rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if stride == w {
        let slice = unsafe { core::slice::from_raw_parts_mut(dst, w * h) };
        slice.fill(px);
    } else {
        for y in 0..h {
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(y * stride), w) };
            row.fill(px);
        }
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_pixel(x: i64, y: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || x < 0 || y < 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if (x as u32) >= fb.width || (y as u32) >= fb.height {
        return;
    }
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    unsafe { dst.add((y as usize) * stride + x as usize).write(px) };
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_rect(x: i64, y: i64, w: i64, h: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = x.max(0).min(fb.width as i64) as usize;
    let y0 = y.max(0).min(fb.height as i64) as usize;
    let x1 = (x + w).max(0).min(fb.width as i64) as usize;
    let y1 = (y + h).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let span = x1 - x0;
    for py in y0..y1 {
        let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
        row.fill(px);
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_grad_v(x: i64, y: i64, w: i64, h: i64, rgb_top: u32, rgb_bot: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = x.max(0).min(fb.width as i64) as usize;
    let y0 = y.max(0).min(fb.height as i64) as usize;
    let x1 = (x + w).max(0).min(fb.width as i64) as usize;
    let y1 = (y + h).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let (dst, stride) = unsafe { canvas_target(fb) };
    let r0 = ((rgb_top >> 16) & 0xFF) as i32;
    let g0 = ((rgb_top >> 8) & 0xFF) as i32;
    let b0 = (rgb_top & 0xFF) as i32;
    let r1 = ((rgb_bot >> 16) & 0xFF) as i32;
    let g1 = ((rgb_bot >> 8) & 0xFF) as i32;
    let b1 = (rgb_bot & 0xFF) as i32;
    let den = (h - 1).max(1) as i32;
    let span = x1 - x0;
    for py in y0..y1 {
        let t = (py as i64 - y).clamp(0, h - 1) as i32;
        let r = (r0 + ((r1 - r0) * t) / den) as u8;
        let g = (g0 + ((g1 - g0) * t) / den) as u8;
        let b = (b0 + ((b1 - b0) * t) / den) as u8;
        let px = fb.pack_rgb(r, g, b);
        let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
        row.fill(px);
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_line(mut x0: i64, mut y0: i64, x1: i64, y1: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            unsafe { dst.add((y0 as usize) * stride + x0 as usize).write(px) };
        }
        if (x0 == x1 && y0 == y1) || steps > 4096 {
            break;
        }
        steps += 1;
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_pixel(cx + x, cy + y, rgb);
        canvas_pixel(cx + y, cy + x, rgb);
        canvas_pixel(cx - y, cy + x, rgb);
        canvas_pixel(cx - x, cy + y, rgb);
        canvas_pixel(cx - x, cy - y, rgb);
        canvas_pixel(cx - y, cy - x, rgb);
        canvas_pixel(cx + y, cy - x, rgb);
        canvas_pixel(cx + x, cy - y, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_fill_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_rect(cx - x, cy + y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - x, cy - y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - y, cy + x, 2 * y + 1, 1, rgb);
        canvas_rect(cx - y, cy - x, 2 * y + 1, 1, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_tri(x0: i64, y0: i64, x1: i64, y1: i64, x2: i64, y2: i64, rgb: u32) {
    canvas_line(x0, y0, x1, y1, rgb);
    canvas_line(x1, y1, x2, y2, rgb);
    canvas_line(x2, y2, x0, y0, rgb);
}

pub fn canvas_text(x: i64, y: i64, text: &str, rgb: u32, scale: i64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let sc = scale.clamp(1, 8) as usize;
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let width = fb.width;
    let height = fb.height;
    let mut cx = x;
    let mut cy = y;
    for b in text.bytes() {
        if b == b'\n' {
            cx = x;
            cy += (9 * sc) as i64;
            continue;
        }
        let rows = glyph_5x7(b);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..sc {
                        for sx in 0..sc {
                            let gx = cx + (rx * sc + sx) as i64;
                            let gy = cy + (ry * sc + sy) as i64;
                            if gx >= 0
                                && gy >= 0
                                && (gx as u32) < width
                                && (gy as u32) < height
                            {
                                unsafe {
                                    dst.add((gy as usize) * stride + gx as usize).write(px);
                                }
                            }
                        }
                    }
                }
            }
        }
        cx += (6 * sc) as i64;
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

/// Draws a thin colored strip at the top of the GOP framebuffer for early boot
/// checkpoints or fatal exception visibility when no serial console is attached.
pub fn diag_strip(fraction_of_8: u32, color_xrgb: u32, height: u32) {
    let base = DIAG_FB_ADDR.load(Ordering::Relaxed);
    let stride = DIAG_FB_STRIDE.load(Ordering::Relaxed) as usize;
    let width = DIAG_FB_WIDTH.load(Ordering::Relaxed) as usize;
    if base == 0 || stride == 0 || width == 0 {
        return;
    }
    let fill_w = (width * (fraction_of_8.min(8) as usize)) / 8;
    let ptr = base as *mut u32;
    for y in 0..height as usize {
        for x in 0..fill_w {
            unsafe { ptr.add(y * stride + x).write_volatile(color_xrgb) };
        }
    }
}

const CURSOR_W: usize = 12;
const CURSOR_H: usize = 16;

// 1 = black outline, 2 = white fill, 0 = transparent
const CURSOR_MASK: [[u8; CURSOR_W]; CURSOR_H] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0],
    [1, 2, 2, 1, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 2, 2, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
];

pub struct Framebuffer {
    ptr: *mut u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    cursor_drawn: bool,
    cursor_x: u32,
    cursor_y: u32,
    saved_under: [u32; CURSOR_W * CURSOR_H],
}

impl Framebuffer {
    pub fn new(info: FramebufferInfo) -> Self {
        Self {
            ptr: info.phys_addr as *mut u32,
            width: info.width,
            height: info.height,
            stride: info.stride_pixels,
            format: info.format,
            cursor_drawn: false,
            cursor_x: info.width / 2,
            cursor_y: info.height / 2,
            saved_under: [0; CURSOR_W * CURSOR_H],
        }
    }

    #[inline]
    pub fn pack_rgb(&self, r: u8, g: u8, b: u8) -> u32 {
        match self.format {
            PixelFormat::Bgrx8 => (b as u32) | ((g as u32) << 8) | ((r as u32) << 16),
            PixelFormat::Rgbx8 => (r as u32) | ((g as u32) << 8) | ((b as u32) << 16),
        }
    }

    pub fn hide_cursor(&mut self) {
        if !self.cursor_drawn {
            return;
        }
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        for row in 0..CURSOR_H {
            let y = cy + row;
            if y >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let x = cx + col;
                if x >= self.width as usize {
                    break;
                }
                if CURSOR_MASK[row][col] != 0 {
                    let px = self.saved_under[row * CURSOR_W + col];
                    unsafe {
                        self.ptr.add(y * self.stride as usize + x).write(px);
                    }
                }
            }
        }
        self.cursor_drawn = false;
    }

    pub fn draw_cursor(&mut self, x: u32, y: u32) {
        let clamped_x = x.min(self.width.saturating_sub(1));
        let clamped_y = y.min(self.height.saturating_sub(1));
        if self.cursor_drawn && self.cursor_x == clamped_x && self.cursor_y == clamped_y {
            return;
        }
        self.hide_cursor();
        self.cursor_x = clamped_x;
        self.cursor_y = clamped_y;
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        let black = self.pack_rgb(8, 12, 20);
        let white = self.pack_rgb(248, 250, 252);

        for row in 0..CURSOR_H {
            let py = cy + row;
            if py >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let px = cx + col;
                if px >= self.width as usize {
                    break;
                }
                let m = CURSOR_MASK[row][col];
                if m != 0 {
                    let p = unsafe { self.ptr.add(py * self.stride as usize + px) };
                    self.saved_under[row * CURSOR_W + col] = unsafe { p.read() };
                    unsafe {
                        p.write(if m == 1 { black } else { white });
                    }
                }
            }
        }
        self.cursor_drawn = true;
    }

    /// Blits a row-major straight-alpha RGBA8 rectangle (as rendered by
    /// Cranpose `PixelsRenderer::draw_picture_area`) into the linear GOP
    /// framebuffer. Uses sequential writes so PAT Write-Combining batches full
    /// 64-byte cache-line bursts over PCIe/display memory.
    pub fn blit_rgba_rect(&mut self, x: u32, y: u32, w: u32, h: u32, rgba: &[u8]) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let copy_w = w.min(self.width - x) as usize;
        let copy_h = h.min(self.height - y) as usize;
        let src_stride = w as usize * 4;
        let bgrx = self.format == PixelFormat::Bgrx8;

        for row in 0..copy_h {
            let src_row = &rgba[row * src_stride..row * src_stride + copy_w * 4];
            let dst_row = unsafe {
                self.ptr
                    .add((y as usize + row) * self.stride as usize + x as usize)
            };
            if bgrx {
                for col in 0..copy_w {
                    let i = col * 4;
                    let px = (src_row[i + 2] as u32)
                        | ((src_row[i + 1] as u32) << 8)
                        | ((src_row[i] as u32) << 16);
                    unsafe { dst_row.add(col).write(px) };
                }
            } else {
                for col in 0..copy_w {
                    let i = col * 4;
                    let px = (src_row[i] as u32)
                        | ((src_row[i + 1] as u32) << 8)
                        | ((src_row[i + 2] as u32) << 16);
                    unsafe { dst_row.add(col).write(px) };
                }
            }
        }
    }
}
