use super::*;

pub(super) static DIAG_FB_ADDR: AtomicU64 = AtomicU64::new(0);
pub(super) static DIAG_FB_STRIDE: AtomicU32 = AtomicU32::new(0);
pub(super) static DIAG_FB_WIDTH: AtomicU32 = AtomicU32::new(0);
pub(super) static DIAG_FB_HEIGHT: AtomicU32 = AtomicU32::new(0);

pub(super) static LIVE_FB_PTR: AtomicPtr<Framebuffer> = AtomicPtr::new(core::ptr::null_mut());
pub(super) static LIVE_CURSOR_X: AtomicU32 = AtomicU32::new(0);
pub(super) static LIVE_CURSOR_Y: AtomicU32 = AtomicU32::new(0);
pub(super) static LIVE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static CANVAS_DIRTY: AtomicBool = AtomicBool::new(false);
pub(super) static CANVAS_DOUBLEBUF: AtomicBool = AtomicBool::new(false);
pub(super) static CANVAS_PRESENTED: AtomicBool = AtomicBool::new(false);
pub(super) static CANVAS_SHOW_CURSOR: AtomicBool = AtomicBool::new(true);
pub(super) static CANVAS_BACKBUF: SpinMutex<Vec<u32>> = SpinMutex::new(Vec::new());

pub fn register_live_fb(fb: &mut Framebuffer, cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
    LIVE_FB_PTR.store(fb as *mut Framebuffer, Ordering::Release);
}

/// Clears the host shadow framebuffer and GOP BAR1 display to black when ACPI S3 locks an
/// uncovered desktop before suspending, so neither sleep VRAM nor the initial post-resume shadow
/// flush can reveal unlocked desktop pixels.
pub fn clear_shadow_for_lock() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.shadow.fill(0);
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    fb.mark_content_completed();
}

/// Re-blits the full host shadow framebuffer to GOP BAR1 VRAM after ACPI S3 resume so the
/// desktop image reappears immediately even if display VRAM was cleared across sleep.
pub fn flush_full_shadow_after_resume(pml4_phys: u64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let fb_phys = fb.ptr as u64;
    let fb_bytes = (fb.stride as u64)
        .saturating_mul(fb.height as u64)
        .saturating_mul(4);
    if fb_phys != 0 && fb_bytes > 0 {
        crate::cpu::set_identity_range_cache_attr(
            pml4_phys,
            fb_phys,
            fb_bytes,
            crate::cpu::PAT_WC_BITS,
        );
    }
    let blank_uncovered_lock =
        crate::lock_screen::is_locked() && !crate::lock_screen::covers_desktop();
    if blank_uncovered_lock {
        fb.shadow.fill(0);
    }
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    if blank_uncovered_lock {
        fb.mark_content_completed();
    }
}

pub(super) static DARK: AtomicBool = AtomicBool::new(false);

pub fn set_dark(dark: bool) {
    DARK.store(dark, Ordering::Release);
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
    pump_live_without_net_inner(true);
    crate::net::poll();
}

/// Same cooperative cursor, audio, and thermal pump without polling `net::poll()`,
/// safe to call from blocking NIC loops that already hold `NET_STATE`.
/// Passes `busy = false` so ordinary network/HTTP waits never promote idle cores out of `P2`.
pub fn pump_live_without_net() {
    pump_live_without_net_inner(false);
}

pub(super) fn pump_live_without_net_inner(llm_busy: bool) {
    crate::xhci::poll_transfers_only();
    crate::ps2::poll();
    let (dx, dy, abs) = crate::input::take_live_pointer_delta();
    if dx != 0 || dy != 0 || abs.is_some() {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            let fb = unsafe { &mut *ptr };
            let (nx, ny) = fb_step_live_pointer(
                LIVE_CURSOR_X.load(Ordering::Relaxed),
                LIVE_CURSOR_Y.load(Ordering::Relaxed),
                dx,
                dy,
                abs,
                fb.width,
                fb.height,
            );
            LIVE_CURSOR_X.store(nx, Ordering::Relaxed);
            LIVE_CURSOR_Y.store(ny, Ordering::Relaxed);
            LIVE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            fb.draw_cursor(nx, ny);
        }
    }
    crate::hda::poll();
    crate::power::tick(llm_busy);
    crate::tasks::sample();
}

pub fn register_diag_fb(info: &FramebufferInfo) {
    DIAG_FB_ADDR.store(info.phys_addr, Ordering::Relaxed);
    DIAG_FB_STRIDE.store(info.stride_pixels, Ordering::Relaxed);
    DIAG_FB_WIDTH.store(info.width, Ordering::Relaxed);
    DIAG_FB_HEIGHT.store(info.height, Ordering::Relaxed);
}

pub(super) fn glyph_5x7(ch: u8) -> [u8; 7] {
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
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return;
    }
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
pub(super) fn pack_rgb_fmt(format: PixelFormat, r: u8, g: u8, b: u8) -> u32 {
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

pub fn canvas_clear(rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let w = fb.width as usize;
    let h = fb.height as usize;
    with_canvas_target(fb, |dst, stride| {
        if stride == w {
            let slice = unsafe { core::slice::from_raw_parts_mut(dst, w * h) };
            slice.fill(px);
        } else {
            for y in 0..h {
                let row = unsafe { core::slice::from_raw_parts_mut(dst.add(y * stride), w) };
                row.fill(px);
            }
        }
    });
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
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    with_canvas_target(fb, |dst, stride| {
        unsafe { dst.add((y as usize) * stride + x as usize).write(px) };
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_rect(x: i64, y: i64, w: i64, h: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i64(x, y, w, h, fb.width, fb.height) else {
        return;
    };
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let span = x1 - x0;
    with_canvas_target(fb, |dst, stride| {
        for py in y0..y1 {
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
            row.fill(px);
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_grad_v(x: i64, y: i64, w: i64, h: i64, rgb_top: u32, rgb_bot: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let Some((x0, y0, x1, y1)) = fb_clip_signed_rect_i64(x, y, w, h, fb.width, fb.height) else {
        return;
    };
    let fmt = fb.format;
    let r0 = ((rgb_top >> 16) & 0xFF) as i32;
    let g0 = ((rgb_top >> 8) & 0xFF) as i32;
    let b0 = (rgb_top & 0xFF) as i32;
    let r1 = ((rgb_bot >> 16) & 0xFF) as i32;
    let g1 = ((rgb_bot >> 8) & 0xFF) as i32;
    let b1 = (rgb_bot & 0xFF) as i32;
    let den = (h - 1).max(1) as i32;
    let span = x1 - x0;
    with_canvas_target(fb, |dst, stride| {
        for py in y0..y1 {
            let t = (py as i64 - y).clamp(0, h - 1) as i32;
            let r = (r0 + ((r1 - r0) * t) / den) as u8;
            let g = (g0 + ((g1 - g0) * t) / den) as u8;
            let b = (b0 + ((b1 - b0) * t) / den) as u8;
            let px = pack_rgb_fmt(fmt, r, g, b);
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
            row.fill(px);
        }
    });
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
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    with_canvas_target(fb, |dst, stride| {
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
    });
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

/// Fast scanline-filled flat-shaded triangle rasterizer for bare-metal 3D meshes.
pub fn canvas_fill_tri(
    mut x0: i64,
    mut y0: i64,
    mut x1: i64,
    mut y1: i64,
    mut x2: i64,
    mut y2: i64,
    rgb: u32,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y1 > y2 {
        core::mem::swap(&mut x1, &mut x2);
        core::mem::swap(&mut y1, &mut y2);
    }
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y0 == y2 {
        return;
    }
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );

    let total_h = (y2 - y0).max(1);
    let y_start = y0.max(0);
    let y_end = y2.min(h - 1);
    with_canvas_target(fb, |dst, stride| {
        for y in y_start..=y_end {
            let second_half = y > y1 || y1 == y0;
            let seg_h = if second_half {
                (y2 - y1).max(1)
            } else {
                (y1 - y0).max(1)
            };
            let mut ax = x0 + ((x2 - x0) * (y - y0)) / total_h;
            let mut bx = if second_half {
                x1 + ((x2 - x1) * (y - y1)) / seg_h
            } else {
                x0 + ((x1 - x0) * (y - y0)) / seg_h
            };
            if ax > bx {
                core::mem::swap(&mut ax, &mut bx);
            }
            let lx = ax.max(0);
            let rx = bx.min(w - 1);
            if rx >= lx {
                let span = (rx - lx + 1) as usize;
                let row = unsafe {
                    core::slice::from_raw_parts_mut(
                        dst.add((y as usize) * stride + lx as usize),
                        span,
                    )
                };
                row.fill(px);
            }
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

/// Native Ring-0 DDA 3D Raycaster rendering textured procedural walls, directional lighting,
/// distance fog, and sky/floor gradients directly into the canvas viewport at 60 FPS.
#[allow(clippy::too_many_arguments)]
pub fn canvas_raycast(
    px: f64,
    py: f64,
    angle: f64,
    map: &str,
    map_w: usize,
    map_h: usize,
    vx: i64,
    vy: i64,
    vw: i64,
    vh: i64,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || map_w == 0 || map_h == 0 || vw <= 4 || vh <= 4 {
        return;
    }
    let bytes = map.as_bytes();
    if bytes.len() < map_w * map_h {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = vx.max(0).min(fb.width as i64) as usize;
    let y0 = vy.max(0).min(fb.height as i64) as usize;
    let x1 = (vx + vw).max(0).min(fb.width as i64) as usize;
    let y1 = (vy + vh).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return;
    }
    let view_w = x1 - x0;
    let view_h = y1 - y0;
    let half_h = view_h / 2;
    let fmt = fb.format;
    with_canvas_target(fb, |dst, stride| {
        // 1. Paint smooth dark-cyber sky and perspective-shaded floor gradients
        for row in 0..view_h {
            let px_col = if row < half_h {
                let t = (row as i32 * 255) / (half_h.max(1) as i32);
                pack_rgb_fmt(
                    fmt,
                    (8 + t / 18) as u8,
                    (14 + t / 12) as u8,
                    (30 + t / 7) as u8,
                )
            } else {
                let t = ((row - half_h) as i32 * 255) / (half_h.max(1) as i32);
                pack_rgb_fmt(
                    fmt,
                    (14 + t / 9) as u8,
                    (18 + t / 8) as u8,
                    (26 + t / 7) as u8,
                )
            };
            let slice = unsafe {
                core::slice::from_raw_parts_mut(dst.add((y0 + row) * stride + x0), view_w)
            };
            slice.fill(px_col);
        }

        // 2. Cast 2-pixel-wide DDA columns across the viewport (~66 deg FOV)
        let dir_x = libm::cos(angle);
        let dir_y = libm::sin(angle);
        let plane_x = -dir_y * 0.66;
        let plane_y = dir_x * 0.66;
        let step_x_px = 2usize;

        let mut col = 0usize;
        while col < view_w {
            let cam_x = 2.0 * (col as f64) / (view_w as f64) - 1.0;
            let ray_dx = dir_x + plane_x * cam_x;
            let ray_dy = dir_y + plane_y * cam_x;

            let mut map_x = libm::floor(px) as i32;
            let mut map_y = libm::floor(py) as i32;
            let delta_x = if libm::fabs(ray_dx) < 1e-9 {
                1e30
            } else {
                libm::fabs(1.0 / ray_dx)
            };
            let delta_y = if libm::fabs(ray_dy) < 1e-9 {
                1e30
            } else {
                libm::fabs(1.0 / ray_dy)
            };

            let (step_x, mut side_dx) = if ray_dx < 0.0 {
                (-1i32, (px - map_x as f64) * delta_x)
            } else {
                (1i32, (map_x as f64 + 1.0 - px) * delta_x)
            };
            let (step_y, mut side_dy) = if ray_dy < 0.0 {
                (-1i32, (py - map_y as f64) * delta_y)
            } else {
                (1i32, (map_y as f64 + 1.0 - py) * delta_y)
            };

            let mut hit = 0u8;
            let mut side = false;
            for _ in 0..48 {
                if side_dx < side_dy {
                    side_dx += delta_x;
                    map_x += step_x;
                    side = false;
                } else {
                    side_dy += delta_y;
                    map_y += step_y;
                    side = true;
                }
                if map_x < 0 || map_y < 0 || (map_x as usize) >= map_w || (map_y as usize) >= map_h
                {
                    hit = b'1';
                    break;
                }
                let cell = bytes[(map_y as usize) * map_w + (map_x as usize)];
                if cell != b'.' && cell != b' ' && cell != b'0' {
                    hit = cell;
                    break;
                }
            }

            if hit != 0 {
                let perp = if side {
                    (side_dy - delta_y).max(0.08)
                } else {
                    (side_dx - delta_x).max(0.08)
                };
                let line_h = ((view_h as f64) / perp) as i64;
                let draw_start = (half_h as i64 - line_h / 2).max(0) as usize;
                let draw_end = (half_h as i64 + line_h / 2).min(view_h as i64 - 1) as usize;

                // Compute fractional wall texture U coordinate [0..1)
                let wall_x_raw = if side {
                    px + perp * ray_dx
                } else {
                    py + perp * ray_dy
                };
                let wall_u = wall_x_raw - libm::floor(wall_x_raw);
                let tex_u = ((wall_u * 16.0) as usize) & 15;

                let (br, bg, bb) = match hit {
                    b'1' | b'#' => (58.0, 128.0, 198.0), // Steel cyber-blue brick
                    b'2' | b'@' => (34.0, 211.0, 238.0), // Neon cyan wall
                    b'3' | b'+' => (245.0, 158.0, 11.0), // Amber gold vault
                    b'4' | b'$' => (34.0, 197.0, 94.0),  // Emerald exit portal
                    b'5' | b'*' => (244.0, 63.0, 94.0),  // Crimson core
                    _ => (167.0, 139.0, 250.0),          // Violet pillar
                };
                let side_mul = if side { 0.72 } else { 1.0 };
                let fog = (1.0 / (1.0 + perp * 0.20)).clamp(0.16, 1.0) * side_mul;

                let wall_top = half_h as i64 - line_h / 2;
                let lh_f = (line_h.max(1)) as f64;
                let col_w = step_x_px.min(view_w - col);
                for y in draw_start..=draw_end {
                    let v = ((y as i64 - wall_top) as f64) / lh_f;
                    let tex_v = ((v * 16.0) as usize) & 15;
                    // Procedural cyber-brick / neon panel pattern
                    let trim = if tex_v == 0 || tex_v == 15 {
                        1.22
                    } else if (tex_v & 3) == 0 || ((tex_u + ((tex_v >> 2) & 1) * 4) & 7) == 0 {
                        0.76
                    } else {
                        1.0
                    };
                    let shade = fog * trim;
                    let r = (br * shade).clamp(0.0, 255.0) as u8;
                    let g = (bg * shade).clamp(0.0, 255.0) as u8;
                    let b = (bb * shade).clamp(0.0, 255.0) as u8;
                    let pxc = pack_rgb_fmt(fmt, r, g, b);
                    unsafe {
                        let p = dst.add((y0 + y) * stride + x0 + col);
                        p.write(pxc);
                        if col_w > 1 {
                            p.add(1).write(pxc);
                        }
                    }
                }
            }
            col += step_x_px;
        }
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_text(x: i64, y: i64, text: &str, rgb: u32, scale: i64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let sc = scale.clamp(1, 8) as usize;
    let px = fb.pack_rgb(
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
    );
    let width = fb.width;
    let height = fb.height;
    let mut cx = x;
    let mut cy = y;
    with_canvas_target(fb, |dst, stride| {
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
                                if gx >= 0 && gy >= 0 && (gx as u32) < width && (gy as u32) < height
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
    });
    CANVAS_DIRTY.store(true, Ordering::Release);
}

/// Draws a thin colored strip at the top of the GOP framebuffer for early boot
/// checkpoints or fatal exception visibility when no serial console is attached.
pub fn diag_strip(fraction_of_8: u32, color_xrgb: u32, height: u32) {
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return;
    }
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
