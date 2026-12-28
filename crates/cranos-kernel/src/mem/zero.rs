use core::sync::atomic::{AtomicU8, Ordering};

static FAST_ZERO_AVX2: AtomicU8 = AtomicU8::new(0);

#[inline]
fn fast_zero_has_avx2() -> bool {
    let cached = FAST_ZERO_AVX2.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let ok = crate::cpu::detect_features().avx2;
    FAST_ZERO_AVX2.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[target_feature(enable = "avx2")]
unsafe fn zero_bytes_avx2_nt(mut dst: *mut u8, mut len: usize) {
    use core::arch::x86_64::{__m256i, _mm_sfence, _mm256_setzero_si256, _mm256_stream_si256};

    let misalign = (dst as usize) & 31;
    if misalign != 0 {
        let head = (32 - misalign).min(len);
        unsafe { core::ptr::write_bytes(dst, 0, head) };
        dst = unsafe { dst.add(head) };
        len -= head;
    }
    let zero = _mm256_setzero_si256();
    let mut ptr = dst as *mut __m256i;
    while len >= 128 {
        unsafe {
            _mm256_stream_si256(ptr, zero);
            _mm256_stream_si256(ptr.add(1), zero);
            _mm256_stream_si256(ptr.add(2), zero);
            _mm256_stream_si256(ptr.add(3), zero);
            ptr = ptr.add(4);
        }
        len -= 128;
    }
    while len >= 32 {
        unsafe {
            _mm256_stream_si256(ptr, zero);
            ptr = ptr.add(1);
        }
        len -= 32;
    }
    _mm_sfence();
    if len > 0 {
        unsafe { core::ptr::write_bytes(ptr as *mut u8, 0, len) };
    }
}

/// Zeroes a physical guest RAM slab using non-temporal AVX2 streaming stores (`vmovntdq` +
/// `sfence`) for buffers >= 4 KiB so multi-GiB VM scrubs avoid cache-line RFO traffic and
/// preserve desktop/browser L1/L2/L3 cache residency.
pub unsafe fn zero_bytes_fast(dst: *mut u8, len: usize) {
    if len >= 4096 && fast_zero_has_avx2() {
        unsafe { zero_bytes_avx2_nt(dst, len) };
    } else if len > 0 {
        unsafe { core::ptr::write_bytes(dst, 0, len) };
    }
}
