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

#[target_feature(enable = "avx2")]
unsafe fn copy_bytes_avx2_nt_unfenced(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};

    let misalign = (dst as usize) & 31;
    if misalign != 0 {
        let head = (32 - misalign).min(len);
        unsafe { core::ptr::copy_nonoverlapping(src, dst, head) };
        dst = unsafe { dst.add(head) };
        src = unsafe { src.add(head) };
        len -= head;
    }
    let mut s = src as *const __m256i;
    let mut d = dst as *mut __m256i;
    while len >= 128 {
        unsafe {
            let a = _mm256_loadu_si256(s);
            let b = _mm256_loadu_si256(s.add(1));
            let c = _mm256_loadu_si256(s.add(2));
            let e = _mm256_loadu_si256(s.add(3));
            _mm256_stream_si256(d, a);
            _mm256_stream_si256(d.add(1), b);
            _mm256_stream_si256(d.add(2), c);
            _mm256_stream_si256(d.add(3), e);
            s = s.add(4);
            d = d.add(4);
        }
        len -= 128;
    }
    while len >= 32 {
        unsafe {
            let v = _mm256_loadu_si256(s);
            _mm256_stream_si256(d, v);
            s = s.add(1);
            d = d.add(1);
        }
        len -= 32;
    }
    if len > 0 {
        unsafe { core::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, len) };
    }
}

/// Orders all preceding non-temporal streaming stores (`vmovntdq`) before subsequent memory
/// operations or guest `VMRUN` publication.
#[inline]
pub fn nt_store_fence() {
    unsafe { core::arch::x86_64::_mm_sfence() };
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

/// Copies `len` non-overlapping bytes from `src` to `dst` using non-temporal AVX2 streaming
/// stores (`vmovdqu` + `vmovntdq`) for buffers >= 4 KiB without issuing `sfence`.
///
/// # Safety
/// `src` and `dst` must be valid for `len` non-overlapping bytes, and the caller must execute
/// [`nt_store_fence`] before publishing the destination memory to another CPU, DMA device, or guest.
pub unsafe fn copy_bytes_fast_nt_unfenced(dst: *mut u8, src: *const u8, len: usize) {
    if len >= 4096 && fast_zero_has_avx2() {
        unsafe { copy_bytes_avx2_nt_unfenced(dst, src, len) };
    } else if len > 0 {
        unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

/// Copies `len` non-overlapping bytes from `src` to `dst` using non-temporal AVX2 streaming
/// stores (`vmovdqu` + `vmovntdq` + `sfence`) for buffers >= 16 KiB so large guest CoW frames,
/// pre-start page copies, and framebuffer restores avoid destination RFO traffic and preserve
/// L1/L2/L3 cache residency.
pub unsafe fn copy_bytes_fast_nt(dst: *mut u8, src: *const u8, len: usize) {
    if len >= 16_384 && fast_zero_has_avx2() {
        unsafe { copy_bytes_avx2_nt_unfenced(dst, src, len) };
        nt_store_fence();
    } else if len > 0 {
        unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

/// Copies `src` into guest physical memory starting at `gpa`, using non-temporal AVX2 streaming
/// stores for contiguous host spans of at least `nt_min` bytes and cached stores for smaller spans.
///
/// # Safety
/// All backed host physical addresses in `mem` must be valid identity-mapped writable RAM.
pub unsafe fn write_guest_bytes_nt(
    mem: &cranos_runtime::guest_mem::GuestMemTable,
    gpa: u64,
    src: &[u8],
    nt_min: usize,
) -> bool {
    let mut pos = 0usize;
    let mut used_nt = false;
    let ok = mem.visit_for_write(gpa, src.len(), |hpa, avail| {
        unsafe {
            if avail >= nt_min {
                copy_bytes_fast_nt_unfenced(hpa as *mut u8, src.as_ptr().add(pos), avail);
                used_nt = true;
            } else {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(pos), hpa as *mut u8, avail);
            }
        }
        pos += avail;
        true
    });
    if used_nt {
        nt_store_fence();
    }
    ok
}
