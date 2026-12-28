use super::*;

/// Snapshot of live desktop framebuffer present telemetry.
#[derive(Clone, Copy)]
pub struct UiPresentStats {
    pub mode: &'static str,
    pub last_us: u64,
    pub avg_us: u64,
    pub gpu_blits: u64,
    pub cpu_blits: u64,
    pub total_bytes: u64,
}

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

#[inline]
pub fn has_avx2() -> bool {
    #[cfg(not(feature = "avx2"))]
    {
        false
    }
    #[cfg(feature = "avx2")]
    match UI_AVX2_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = SimdCaps::detect().avx2;
            UI_AVX2_CACHE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

pub fn ui_present_stats() -> UiPresentStats {
    let gpu = UI_GPU_BLITS.load(Ordering::Relaxed);
    let cpu = UI_CPU_BLITS.load(Ordering::Relaxed);
    let total_us = UI_TOTAL_US.load(Ordering::Relaxed);
    let mode = if crate::gpu_compositor::is_gpu_active() {
        "RTX 2070 GPU Compositor"
    } else if crate::nvgpu_ui::is_ready() {
        "RTX 2070 DMA"
    } else if has_avx2() {
        "AVX2 WC"
    } else {
        "Scalar WC"
    };
    UiPresentStats {
        mode,
        last_us: UI_LAST_US.load(Ordering::Relaxed),
        avg_us: fb_ui_present_avg_us(total_us, gpu, cpu),
        gpu_blits: gpu,
        cpu_blits: cpu,
        total_bytes: UI_TOTAL_BYTES.load(Ordering::Relaxed),
    }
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

#[cfg(feature = "avx2")]
#[inline]
pub(super) unsafe fn clflush_line(addr: usize) {
    unsafe {
        asm!("clflush [{}]", in(reg) (addr & !63usize), options(nostack, preserves_flags));
    }
}

#[cfg(feature = "avx2")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn convert_rgba_row_avx2(
    src: *const u8,
    dst: *mut u32,
    count: usize,
    bgrx: bool,
    stream: bool,
) {
    let mask: __m256i = if bgrx {
        _mm256_setr_epi8(
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128, 2, 1, 0, -128, 6, 5, 4,
            -128, 10, 9, 8, -128, 14, 13, 12, -128,
        )
    } else {
        _mm256_setr_epi8(
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128, 0, 1, 2, -128, 4, 5, 6,
            -128, 8, 9, 10, -128, 12, 13, 14, -128,
        )
    };
    let mut i = 0usize;
    if stream {
        while i < count && ((unsafe { dst.add(i) } as usize) & 31) != 0 {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
        let head = i;
        while i + 8 <= count {
            let v = unsafe { _mm256_loadu_si256(src.add(i * 4) as *const __m256i) };
            let p = _mm256_shuffle_epi8(v, mask);
            unsafe { _mm256_stream_si256(dst.add(i) as *mut __m256i, p) };
            i += 8;
        }
        let tail_start = i;
        while i < count {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
        if head > 0 {
            unsafe { clflush_line(dst as usize) };
        }
        if tail_start < count {
            unsafe { clflush_line(dst.add(count - 1) as usize) };
        }
    } else {
        while i + 8 <= count {
            let v = unsafe { _mm256_loadu_si256(src.add(i * 4) as *const __m256i) };
            let p = _mm256_shuffle_epi8(v, mask);
            unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, p) };
            i += 8;
        }
        while i < count {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
    }
}

#[cfg(feature = "avx2")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn stream_u32_row_avx2(src: *const u32, dst: *mut u32, count: usize) {
    let mut i = 0usize;
    while i < count && ((unsafe { dst.add(i) } as usize) & 31) != 0 {
        unsafe { dst.add(i).write(*src.add(i)) };
        i += 1;
    }
    while i + 8 <= count {
        let v = unsafe { _mm256_loadu_si256(src.add(i) as *const __m256i) };
        unsafe { _mm256_stream_si256(dst.add(i) as *mut __m256i, v) };
        i += 8;
    }
    while i < count {
        unsafe { dst.add(i).write(*src.add(i)) };
        i += 1;
    }
}

pub(crate) fn bench_cpu_present_bar1(iters: usize) -> Option<(u64, u64)> {
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &mut *ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    let stride = fb.stride as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return None;
    }
    let was_cursor = fb.cursor_drawn;
    let (cx, cy) = (fb.cursor_x, fb.cursor_y);
    if was_cursor {
        fb.hide_cursor();
    }
    let avx2 = has_avx2();
    let rounds = iters.max(1);
    let mut scalar_ns = 0u64;
    let mut avx2_ns = 0u64;

    let run_scalar = |fb: &Framebuffer| {
        for y in 0..h {
            let src = &fb.shadow[y * w..(y + 1) * w];
            let dst = unsafe { fb.ptr.add(y * stride) };
            for (x, &px) in src.iter().enumerate() {
                unsafe { dst.add(x).write_volatile(px) };
            }
        }
    };
    let run_avx2 = |fb: &Framebuffer| {
        for y in 0..h {
            let src = unsafe { fb.shadow.as_ptr().add(y * w) };
            let dst = unsafe { fb.ptr.add(y * stride) };
            #[cfg(feature = "avx2")]
            if avx2 {
                unsafe { stream_u32_row_avx2(src, dst, w) };
            } else {
                unsafe { core::ptr::copy_nonoverlapping(src, dst, w) };
            }
            #[cfg(not(feature = "avx2"))]
            {
                let _ = avx2;
                unsafe { core::ptr::copy_nonoverlapping(src, dst, w) };
            }
        }
        #[cfg(feature = "avx2")]
        if avx2 {
            unsafe { sfence() };
        }
    };

    // Warmup one pair, then alternate A/B rounds.
    run_scalar(fb);
    run_avx2(fb);
    for _ in 0..rounds {
        let t0 = crate::cpu::now_nanos();
        run_scalar(fb);
        scalar_ns = scalar_ns.saturating_add(crate::cpu::now_nanos().saturating_sub(t0));
        let t1 = crate::cpu::now_nanos();
        run_avx2(fb);
        avx2_ns = avx2_ns.saturating_add(crate::cpu::now_nanos().saturating_sub(t1));
    }
    if was_cursor {
        fb.draw_cursor(cx, cy);
    }
    Some((
        (scalar_ns / (rounds as u64 * 1000)).max(1),
        (avx2_ns / (rounds as u64 * 1000)).max(1),
    ))
}
