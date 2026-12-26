use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::block_volume::{crc32_ieee, crc32_ieee_update};
use cranos_runtime::virtual_e1000::ethernet_crc32;

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

// Textbook bit-by-bit IEEE 802.3 CRC32 reference oracle verifying bit-exact parity.
fn reference_bitwise_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

#[test]
fn standard_vectors_and_every_byte_value_match_bitwise_oracle() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(ethernet_crc32(b"123456789"), 0xCBF4_3926);

    for byte in 0u8..=255 {
        assert_eq!(
            crc32_ieee(&[byte]),
            reference_bitwise_crc32(&[byte]),
            "mismatch on single byte {byte:#04x}"
        );
    }
}

#[test]
fn bit_exact_parity_across_all_lengths_alignments_and_large_blocks() {
    // Every length 0..=257 across multiple starting alignments covers every mod-8 boundary/tail.
    let mut master = vec![0u8; 320];
    let mut state = 0x9E37_79B9u32;
    for b in &mut master {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (state >> 24) as u8;
    }

    for start in 0..16 {
        for len in 0..=257 {
            let slice = &master[start..start + len];
            assert_eq!(
                crc32_ieee(slice),
                reference_bitwise_crc32(slice),
                "mismatch at start={start}, len={len}"
            );
            assert_eq!(ethernet_crc32(slice), reference_bitwise_crc32(slice));
        }
    }

    // Check 64 KiB and 1 MiB pseudo-random buffers bit-for-bit.
    for size in [65_536usize, 1_048_576usize] {
        let mut buf = vec![0u8; size];
        let mut s = 0xA5A5_5A5Au64 ^ (size as u64);
        for b in &mut buf {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
        assert_eq!(crc32_ieee(&buf), reference_bitwise_crc32(&buf));
    }
}

#[test]
fn streaming_update_matches_single_shot_across_arbitrary_splits() {
    let mut buf = vec![0u8; 4099];
    let mut s = 0x1234_5678u32;
    for b in &mut buf {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (s >> 16) as u8;
    }
    let full = crc32_ieee(&buf);
    assert_eq!(full, reference_bitwise_crc32(&buf));

    for chunk_sz in [1usize, 3, 7, 8, 9, 15, 64, 513] {
        let mut acc = 0u32;
        for chunk in buf.chunks(chunk_sz) {
            acc = crc32_ieee_update(acc, chunk);
        }
        assert_eq!(acc, full, "streaming mismatch for chunk_sz={chunk_sz}");
    }
}

#[test]
fn hot_path_zero_heap_allocations_over_five_thousand_calls() {
    let frame = [0x5Au8; 1500];
    let mut sink = 0u32;
    let allocs = measure_allocs(|| {
        for i in 0..5_000usize {
            let sub = &frame[(i % 8)..1500 - (i % 7)];
            sink ^= crc32_ieee(sub);
            sink = crc32_ieee_update(sink, sub);
        }
    });
    assert_eq!(allocs, 0, "CRC32 Slicing-by-8 must make 0 heap allocations");
    assert_ne!(sink, 0);
}
