use super::super::*;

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
