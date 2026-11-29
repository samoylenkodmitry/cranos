use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use cranos_boot_info::{FramebufferInfo, PixelFormat};

static DIAG_FB_ADDR: AtomicU64 = AtomicU64::new(0);
static DIAG_FB_STRIDE: AtomicU32 = AtomicU32::new(0);
static DIAG_FB_WIDTH: AtomicU32 = AtomicU32::new(0);

static LIVE_FB_PTR: AtomicPtr<Framebuffer> = AtomicPtr::new(core::ptr::null_mut());
static LIVE_CURSOR_X: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_Y: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);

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
    crate::power::tick(true);
}

pub fn register_diag_fb(info: &FramebufferInfo) {
    DIAG_FB_ADDR.store(info.phys_addr, Ordering::Relaxed);
    DIAG_FB_STRIDE.store(info.stride_pixels, Ordering::Relaxed);
    DIAG_FB_WIDTH.store(info.width, Ordering::Relaxed);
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
