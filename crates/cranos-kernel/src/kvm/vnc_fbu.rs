use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::{write_rfb_fbu_header, write_rfb_raw_rect_header};

use crate::fb;

use super::vnc::{TILE_SIZE, VncSession, VncState};

impl VncSession {
    /// Flushes a deferred incremental `FramebufferUpdate` once the shadow framebuffer changes.
    pub fn maybe_flush_fbu(&mut self, tx_buf: &mut Vec<u8>) {
        if self.state != VncState::Running || tx_buf.len() > 262_144 {
            return;
        }
        let Some((incremental, rx, ry, rw, rh)) = self.pending_fbu else {
            return;
        };
        let cur_seq = fb::screen_frame_seq();
        if incremental && cur_seq == self.last_frame_seq {
            return;
        }
        // Synchronize the live GPU front swapchain slot into `fb.shadow` ONCE before tile
        // hashing and encoding. If GPU readback is busy or fails, keep `pending_fbu` and
        // `last_frame_seq` pending so a VNC-only viewer never misses a GPU update!
        if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
            return;
        }
        let (fw, fh) = fb::screen_dims();
        if fw == 0 || fh == 0 {
            return;
        }
        let x0 = (rx as u32).min(fw);
        let y0 = (ry as u32).min(fh);
        let x1 = ((rx as u32) + (rw as u32)).min(fw);
        let y1 = ((ry as u32) + (rh as u32)).min(fh);
        if x1 <= x0 || y1 <= y0 {
            self.pending_fbu = None;
            return;
        }

        let tx0 = (x0 / TILE_SIZE) as usize;
        let ty0 = (y0 / TILE_SIZE) as usize;
        let tx1 = (((x1 - 1) / TILE_SIZE) as usize + 1).min(self.tiles_x);
        let ty1 = (((y1 - 1) / TILE_SIZE) as usize + 1).min(self.tiles_y);

        self.dirty_rects.clear();
        for ty in ty0..ty1 {
            let py = (ty as u32) * TILE_SIZE;
            let ph = TILE_SIZE.min(fh - py);
            for tx in tx0..tx1 {
                let px = (tx as u32) * TILE_SIZE;
                let pw = TILE_SIZE.min(fw - px);
                let idx = ty * self.tiles_x + tx;
                let h = fb::tile_hash(px, py, pw, ph);
                if !incremental || self.tile_hashes.get(idx).copied() != Some(h) {
                    if idx < self.tile_hashes.len() {
                        self.tile_hashes[idx] = h;
                    }
                    self.dirty_rects.push((px, py, pw, ph));
                }
            }
        }

        self.last_frame_seq = cur_seq;
        if self.dirty_rects.is_empty() && incremental {
            return;
        }

        self.pending_fbu = None;
        let fmt = self.fmt;
        if !incremental && self.dirty_rects.len() == (tx1 - tx0) * (ty1 - ty0) {
            // Single full rectangle for initial non-incremental frame (minimal RFB framing)
            let w = x1 - x0;
            let h = y1 - y0;
            tx_buf.reserve(16 + (w as usize) * (h as usize) * fmt.bytes_per_pixel());
            write_rfb_fbu_header(tx_buf, 1);
            write_rfb_raw_rect_header(tx_buf, x0 as u16, y0 as u16, w as u16, h as u16);
            fb::encode_rect_rfb(
                x0,
                y0,
                w,
                h,
                fmt.bpp,
                fmt.r_max,
                fmt.g_max,
                fmt.b_max,
                fmt.r_shift,
                fmt.g_shift,
                fmt.b_shift,
                fmt.big_endian,
                tx_buf,
            );
            return;
        }

        let rect_count = self.dirty_rects.len().min(u16::MAX as usize);
        let bpp_bytes = fmt.bytes_per_pixel();
        let total_px_bytes: usize = self.dirty_rects[..rect_count]
            .iter()
            .map(|&(_, _, pw, ph)| (pw as usize) * (ph as usize) * bpp_bytes)
            .sum();
        tx_buf.reserve(4 + rect_count * 12 + total_px_bytes);
        write_rfb_fbu_header(tx_buf, rect_count as u16);
        for &(px, py, pw, ph) in &self.dirty_rects[..rect_count] {
            write_rfb_raw_rect_header(tx_buf, px as u16, py as u16, pw as u16, ph as u16);
            fb::encode_rect_rfb(
                px,
                py,
                pw,
                ph,
                fmt.bpp,
                fmt.r_max,
                fmt.g_max,
                fmt.b_max,
                fmt.r_shift,
                fmt.g_shift,
                fmt.b_shift,
                fmt.big_endian,
                tx_buf,
            );
        }
    }
}
