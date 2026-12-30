use super::super::*;

#[derive(Clone, Copy)]
pub(crate) struct LiveFbInfo {
    pub bar1_ptr: u64,
    pub shadow_ptr: u64,
    pub shadow_len_px: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub is_bgrx: bool,
}

pub(crate) fn live_fb_info() -> Option<LiveFbInfo> {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    Some(LiveFbInfo {
        bar1_ptr: fb.ptr as u64,
        shadow_ptr: fb.shadow.as_ptr() as u64,
        shadow_len_px: fb.shadow.len(),
        width: fb.width,
        height: fb.height,
        stride: fb.stride,
        is_bgrx: fb.format == PixelFormat::Bgrx8,
    })
}

pub(crate) fn with_shadow_bytes<R>(f: impl FnOnce(u32, u32, usize, &[u8]) -> R) -> Option<R> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    if fb.width == 0 || fb.height == 0 || fb.shadow.is_empty() {
        return None;
    }
    let px_count = (fb.width as usize).saturating_mul(fb.height as usize);
    if fb.shadow.len() < px_count {
        return None;
    }
    let stride_bytes = (fb.width as usize).saturating_mul(4);
    let total_bytes = stride_bytes.saturating_mul(fb.height as usize);
    // SAFETY: `fb.shadow` is a live `Vec<u32>` on x86_64 little-endian holding packed XRGB8888 pixels.
    let bytes =
        unsafe { core::slice::from_raw_parts(fb.shadow.as_ptr() as *const u8, total_bytes) };
    Some(f(fb.width, fb.height, stride_bytes, bytes))
}

pub(crate) fn for_each_cursor_pixel(mut f: impl FnMut(u32, u32, u32)) {
    let snap = cursor_snapshot();
    if !snap.on {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let black = fb.pack_rgb(8, 12, 20);
    let white = fb.pack_rgb(248, 250, 252);
    for (row, mask_row) in CURSOR_MASK.iter().enumerate() {
        let py = snap.y.saturating_add(row as u32);
        if py >= fb.height {
            break;
        }
        for (col, &m) in mask_row.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let px = snap.x.saturating_add(col as u32);
            if px >= fb.width {
                break;
            }
            f(px, py, if m == 1 { black } else { white });
        }
    }
}

pub(crate) fn snapshot_shadow_bytes_into(
    out: &mut Vec<u8>,
) -> Option<(u32, u32, usize, DesktopPixelFormat)> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    if fb.width == 0 || fb.height == 0 || fb.shadow.is_empty() {
        return None;
    }
    let px_count = (fb.width as usize)
        .saturating_mul(fb.height as usize)
        .min(fb.shadow.len());
    let stride_bytes = (fb.width as usize).saturating_mul(4);
    let total_bytes = px_count.saturating_mul(4);
    // SAFETY: `fb.shadow` is a live `Vec<u32>` on x86_64 little-endian holding packed XRGB8888 pixels.
    let bytes =
        unsafe { core::slice::from_raw_parts(fb.shadow.as_ptr() as *const u8, total_bytes) };
    out.clear();
    if out.capacity() < total_bytes {
        out.reserve(total_bytes - out.capacity());
    }
    out.extend_from_slice(bytes);
    let fmt = if fb.format == PixelFormat::Bgrx8 {
        DesktopPixelFormat::Bgrx8
    } else {
        DesktopPixelFormat::Rgbx8
    };
    Some((fb.width, fb.height, stride_bytes, fmt))
}

pub(crate) fn snapshot_shadow_bytes() -> Option<(u32, u32, usize, DesktopPixelFormat, Vec<u8>)> {
    let mut out = Vec::new();
    let (w, h, stride_bytes, fmt) = snapshot_shadow_bytes_into(&mut out)?;
    Some((w, h, stride_bytes, fmt, out))
}

pub(crate) fn write_shadow_pixels_strided(
    src: &[u32],
    width: usize,
    height: usize,
    stride_px: usize,
) -> bool {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return false;
    }
    let fb = unsafe { &mut *ptr };
    if cranos_runtime::vram_layout::copy_strided_pixels_into(
        &mut fb.shadow,
        src,
        width,
        height,
        stride_px,
    )
    .is_none()
    {
        return false;
    }
    mark_live_content_completed();
    true
}

pub(crate) fn write_shadow_pixels_no_seq(src: &[u32]) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let n = fb.shadow.len().min(src.len());
    fb.shadow[..n].copy_from_slice(&src[..n]);
}

pub(crate) fn mark_live_content_completed() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.frame_seq = fb.frame_seq.wrapping_add(1);
    let seq = DESKTOP_CONTENT_SEQ
        .fetch_add(1, Ordering::AcqRel)
        .wrapping_add(1);
    if SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
        if crate::gpu_compositor::sync_front_to_shadow_if_needed() {
            fb.publish_shadow_snapshot(seq);
        }
    } else if !fb.publish_staging.is_empty() {
        fb.publish_staging = Vec::new();
    }
}
