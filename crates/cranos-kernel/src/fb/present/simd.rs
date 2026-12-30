use super::super::*;

#[inline]
unsafe fn clflush_line(addr: usize) {
    unsafe {
        asm!("clflush [{}]", in(reg) (addr & !63usize), options(nostack, preserves_flags));
    }
}

#[target_feature(enable = "avx2")]
pub(in crate::fb) unsafe fn convert_rgba_row_avx2(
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

#[target_feature(enable = "avx2")]
pub(in crate::fb) unsafe fn stream_u32_row_avx2(src: *const u32, dst: *mut u32, count: usize) {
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
