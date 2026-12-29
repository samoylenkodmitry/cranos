use super::super::*;
use super::cursor::{CURSOR_H, CURSOR_W};

pub struct Framebuffer {
    pub(in crate::fb) ptr: *mut u32,
    pub(in crate::fb) shadow: Vec<u32>,
    pub(in crate::fb) publish_staging: Vec<u32>,
    pub(in crate::fb) frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub(in crate::fb) cursor_drawn: bool,
    pub(in crate::fb) cursor_x: u32,
    pub(in crate::fb) cursor_y: u32,
    pub(in crate::fb) saved_under: [u32; CURSOR_W * CURSOR_H],
}

impl Framebuffer {
    pub fn new(info: FramebufferInfo) -> Self {
        let px_count = (info.width as usize).saturating_mul(info.height as usize);
        Self {
            ptr: info.phys_addr as *mut u32,
            shadow: alloc::vec![0u32; px_count],
            publish_staging: Vec::new(),
            frame_seq: 1,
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

    pub(in crate::fb) fn mark_content_completed(&mut self) {
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let seq = DESKTOP_CONTENT_SEQ
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        if SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
            self.publish_shadow_snapshot(seq);
        } else if !self.publish_staging.is_empty() {
            self.publish_staging = Vec::new();
        }
    }

    pub(in crate::fb) fn publish_shadow_snapshot(&mut self, seq: u64) {
        let px_count = (self.width as usize).saturating_mul(self.height as usize);
        if px_count == 0 || self.shadow.len() != px_count {
            return;
        }
        // Copy off-lock into BSP-owned staging buffer, then swap into `PUBLISHED_SNAPSHOT` under a
        // brief lock so AP readers never observe a half-copied desktop frame.
        if self.publish_staging.len() != px_count {
            self.publish_staging.resize(px_count, 0);
        }
        self.publish_staging.copy_from_slice(&self.shadow);
        {
            let mut snap = PUBLISHED_SNAPSHOT.lock();
            core::mem::swap(&mut snap.pixels, &mut self.publish_staging);
            snap.width = self.width;
            snap.height = self.height;
            snap.is_bgrx = self.format == PixelFormat::Bgrx8;
            snap.content_seq = seq;
        }
        PUBLISHED_SNAPSHOT_SEQ.store(seq, Ordering::Release);
    }

    #[inline]
    pub fn shadow_rgb(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let fb_w = self.width as usize;
        let idx = (y as usize).saturating_mul(fb_w).saturating_add(x as usize);
        let px = self.shadow.get(idx).copied().unwrap_or(0);
        unpack_rgb_px(px, self.format == PixelFormat::Bgrx8)
    }

    #[inline]
    pub fn pack_rgb(&self, r: u8, g: u8, b: u8) -> u32 {
        pack_rgb_fmt(self.format, r, g, b)
    }

    #[inline]
    pub(in crate::fb) fn shadow_frame_view(&self) -> ShadowFrameView<'_> {
        ShadowFrameView {
            shadow: &self.shadow,
            width: self.width,
            height: self.height,
            is_bgrx: self.format == PixelFormat::Bgrx8,
            cursor: ShadowCursorOverlay {
                drawn: self.cursor_drawn,
                x: self.cursor_x,
                y: self.cursor_y,
            },
        }
    }

    #[inline]
    pub(in crate::fb) fn bar1_pixel_ptr(&self, x: usize, y: usize) -> Option<*mut u32> {
        let shift_bytes = bar1_vram_shift_bytes();
        bar1_pixel_word_offset(x, y, self.stride as usize, shift_bytes)
            .map(|adj| unsafe { self.ptr.add(adj) })
    }
}
