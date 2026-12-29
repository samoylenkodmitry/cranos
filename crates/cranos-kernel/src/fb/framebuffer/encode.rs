use super::super::*;

pub fn screen_dims() -> (u32, u32) {
    canvas_dims()
}

pub fn screen_frame_seq() -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        0
    } else {
        unsafe { (*ptr).frame_seq }
    }
}

/// Encodes a tightly packed `width x height` 32-bit `BGRA8` or `RGBA8` buffer into a
/// top-down 24-bit BGR BMP image.
pub fn encode_topdown_bmp(width: u32, height: u32, pixels: &[u8], is_bgra: bool) -> Vec<u8> {
    let mut bmp = Vec::new();
    let _ = encode_topdown_bmp_into(width, height, pixels, is_bgra, &mut bmp);
    bmp
}

/// Encodes the current RAM shadow framebuffer (with cursor composited) into a standard
/// bottom-up 24-bit BGR BMP image at `scale` (1 = full native, 2 = half-res, 4 = quarter-res).
pub fn encode_screen_bmp(scale: u32) -> Option<Vec<u8>> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    let mut bmp = Vec::new();
    encode_shadow_bmp_into(&view, scale, &mut bmp).then_some(bmp)
}

/// Computes a fast content hash over a tile `(tx, ty, tw, th)` in the RAM shadow framebuffer,
/// incorporating cursor overlap so VNC incremental updates transmit only changed tiles.
pub fn tile_hash(tx: u32, ty: u32, tw: u32, th: u32) -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return 0;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    tile_hash_shadow(
        &view,
        PixelRect {
            x: tx,
            y: ty,
            w: tw,
            h: th,
        },
    )
}

/// Encodes a framebuffer rectangle directly into the VNC client's negotiated RFB PixelFormat.
#[allow(clippy::too_many_arguments)]
pub fn encode_rect_rfb(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    bpp: u8,
    r_max: u16,
    g_max: u16,
    b_max: u16,
    r_shift: u8,
    g_shift: u8,
    b_shift: u8,
    big_endian: bool,
    out: &mut Vec<u8>,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let view = fb.shadow_frame_view();
    encode_rect_rfb_into(
        &view,
        PixelRect { x, y, w, h },
        RfbPixelFormat {
            bpp,
            big_endian,
            r_max,
            g_max,
            b_max,
            r_shift,
            g_shift,
            b_shift,
        },
        out,
    );
}
