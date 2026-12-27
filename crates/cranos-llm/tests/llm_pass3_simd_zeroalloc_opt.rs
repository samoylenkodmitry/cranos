use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::Mutex;
use std::time::Instant;

use cranos_llm::gguf::GgufValue;
use cranos_llm::quant::{QuantInput, matmul_batch_row_range, matvec_row_range};
use cranos_llm::{GgmlType, GgufFile, SimdCaps, Utf8StreamDecoder};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

fn read_alloc_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0
    }
}

fn fill_blocks(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let row_bytes = ty.row_bytes(cols);
    let blk_elems = match ty {
        GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Mxfp4 => 32usize,
        GgmlType::Q4K | GgmlType::Q6K => 256usize,
        _ => unreachable!(),
    };
    let blk_bytes = ty.row_bytes(blk_elems);
    let n_blk = rows * (cols / blk_elems);
    let mut buf = vec![0u8; rows * row_bytes];
    assert_eq!(buf.len(), n_blk * blk_bytes);

    for b in 0..n_blk {
        let dst = &mut buf[b * blk_bytes..(b + 1) * blk_bytes];
        for byte in dst.iter_mut() {
            *byte = (rng.next_u32() & 0xFF) as u8;
        }
        let d_bits: u16 = 0x2400 | ((rng.next_u32() & 0x03FF) as u16);
        let dmin_bits: u16 = 0x2000 | ((rng.next_u32() & 0x03FF) as u16);
        match ty {
            GgmlType::Q8_0 | GgmlType::Iq4Nl => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::Mxfp4 => {
                // E8M0 exponent in [115..=135] so scales stay well-conditioned and finite.
                dst[0] = 115 + ((rng.next_u32() % 21) as u8);
            }
            GgmlType::Q4K => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q6K => {
                dst[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    buf
}

fn prepare_inputs(
    cols: usize,
    max_batch: usize,
    seed: u64,
    caps: SimdCaps,
) -> (Vec<Vec<f32>>, Vec<QuantInput>) {
    let mut rng = Lcg(seed);
    let xs: Vec<Vec<f32>> = (0..max_batch)
        .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
        .collect();
    let x_qs: Vec<QuantInput> = xs
        .iter()
        .map(|x| {
            let mut q = QuantInput::with_max_dim(cols);
            q.prepare_q8_0(x);
            q.prepare_q8_k_fast(x, caps);
            q
        })
        .collect();
    (xs, x_qs)
}

#[test]
fn batch_q8_0_iq4nl_mxfp4_q4k_q6k_parity() {
    let cols = 512usize;
    let rows = 17usize;
    let row_start = 3usize;
    let row_end = 14usize;
    let n_rows = row_end - row_start;
    let out_stride = n_rows + 5;
    let max_batch = 11usize;
    let sentinel = -999.25f32;

    let scalar_caps = SimdCaps::default();
    let simd_caps = SimdCaps::detect();
    let (xs, x_qs) = prepare_inputs(cols, max_batch, 0x5EED_3710, simd_caps);

    for (idx, ty) in [
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Q4K,
        GgmlType::Q6K,
    ]
    .into_iter()
    .enumerate()
    {
        let weights = fill_blocks(ty, rows, cols, 0x7000 + idx as u64);
        for batch in [1usize, 2, 3, 4, 5, 7, 8, 11] {
            let x_f32_refs: Vec<&[f32]> = xs[..batch].iter().map(Vec::as_slice).collect();
            let x_q_refs: Vec<&QuantInput> = x_qs[..batch].iter().collect();

            for (caps_label, caps, require_bit_exact) in [
                (
                    "scalar",
                    scalar_caps,
                    matches!(ty, GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Mxfp4),
                ),
                ("detect", simd_caps, false),
            ] {
                let mut out_batch = vec![sentinel; batch * out_stride];
                matmul_batch_row_range(
                    ty,
                    &weights,
                    cols,
                    row_start,
                    row_end,
                    &x_f32_refs,
                    &x_q_refs,
                    &mut out_batch,
                    out_stride,
                    caps,
                );

                let mut ref_row = vec![0.0f32; n_rows];
                for t in 0..batch {
                    matvec_row_range(
                        ty,
                        &weights,
                        cols,
                        row_start,
                        row_end,
                        x_f32_refs[t],
                        x_q_refs[t],
                        &mut ref_row,
                        scalar_caps,
                    );
                    let got = &out_batch[t * out_stride..t * out_stride + n_rows];
                    for (r, (&a, &b)) in ref_row.iter().zip(got.iter()).enumerate() {
                        if require_bit_exact {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{ty:?} {caps_label} batch={batch} t={t} r={r}: ref={a} got={b}"
                            );
                        } else {
                            let err = (a - b).abs();
                            assert!(
                                err < 1e-3,
                                "{ty:?} {caps_label} batch={batch} t={t} r={r}: ref={a} got={b} err={err}"
                            );
                        }
                    }
                    // Guard padding tail in each row stride must stay untouched.
                    for &pad in &out_batch[t * out_stride + n_rows..(t + 1) * out_stride] {
                        assert_eq!(
                            pad.to_bits(),
                            sentinel.to_bits(),
                            "{ty:?} {caps_label} batch={batch} t={t} clobbered stride padding"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn steady_state_matmul_batch_and_utf8_stream_zero_alloc() {
    let _guard = ALLOC_LOCK.lock().unwrap();

    // Canary: verify our GlobalAlloc counter catches live heap allocations under nightly LLVM.
    reset_alloc_counters();
    let canary = black_box(Box::new(0xC4A0_51ADu64));
    let (canary_allocs, canary_bytes) = read_alloc_counters();
    drop(canary);
    assert!(
        canary_allocs >= 1 && canary_bytes >= 8,
        "allocator canary failed: allocs={canary_allocs} bytes={canary_bytes}"
    );

    let cols = 512usize;
    let rows = 16usize;
    let batch = 8usize;
    let caps = SimdCaps::detect();
    let (xs, mut x_qs) = prepare_inputs(cols, batch, 0xA110_C000, caps);
    let types = [
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Q4K,
        GgmlType::Q6K,
    ];
    let weight_sets: Vec<Vec<u8>> = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| fill_blocks(ty, rows, cols, 0x8000 + i as u64))
        .collect();
    let x_f32_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0f32; batch * rows];

    let mut decoder = Utf8StreamDecoder::default();
    let mut text_out = String::with_capacity(256);
    let utf8_sample = "CranOS \u{1F680} \u{26A1} \u{00E9} \u{4E2D}\u{6587} fast-path!".as_bytes();

    // Warm up once before measuring steady-state allocations.
    for (x, q) in xs.iter().zip(x_qs.iter_mut()) {
        q.prepare_q8_0(x);
        q.prepare_q8_k_fast(x, caps);
    }
    let x_q_refs: Vec<&QuantInput> = x_qs.iter().collect();
    for (&ty, w) in types.iter().zip(&weight_sets) {
        matmul_batch_row_range(
            ty,
            w,
            cols,
            0,
            rows,
            &x_f32_refs,
            &x_q_refs,
            &mut out,
            rows,
            caps,
        );
    }
    for &byte in utf8_sample {
        decoder.push_bytes_into(&[byte], &mut text_out);
    }
    assert_eq!(
        text_out,
        "CranOS \u{1F680} \u{26A1} \u{00E9} \u{4E2D}\u{6587} fast-path!"
    );

    reset_alloc_counters();
    for _ in 0..200 {
        for (&ty, w) in types.iter().zip(&weight_sets) {
            matmul_batch_row_range(
                ty,
                w,
                cols,
                0,
                rows,
                &x_f32_refs,
                &x_q_refs,
                &mut out,
                rows,
                caps,
            );
        }
        text_out.clear();
        decoder.clear();
        for &byte in utf8_sample {
            decoder.push_bytes_into(&[byte], &mut text_out);
        }
        black_box(out[0]);
        black_box(text_out.len());
    }
    let (allocs, bytes) = read_alloc_counters();
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot loop allocated: allocs={allocs} bytes={bytes}"
    );
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_gguf_with_typed_arrays() -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
    buf.extend_from_slice(&6u64.to_le_bytes()); // n_kv = 6

    // 1. I32Array (elem_type = 5)
    push_gguf_str(&mut buf, "test.i32_arr");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array type
    buf.extend_from_slice(&5u32.to_le_bytes()); // I32
    buf.extend_from_slice(&3u64.to_le_bytes());
    for v in [-7i32, 0, 42] {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // 2. U32Array (elem_type = 4)
    push_gguf_str(&mut buf, "test.u32_arr");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes()); // U32
    buf.extend_from_slice(&4u64.to_le_bytes());
    for v in [1u32, 2, 3, 99] {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // 3. F32Array (elem_type = 6)
    push_gguf_str(&mut buf, "test.f32_arr");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes()); // F32
    buf.extend_from_slice(&2u64.to_le_bytes());
    for v in [0.25f32, -3.5f32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // 4. BoolArray (elem_type = 7)
    push_gguf_str(&mut buf, "test.bool_arr");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes()); // Bool
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&[1u8, 0u8, 1u8]);

    // 5. U64Array (elem_type = 10)
    push_gguf_str(&mut buf, "test.u64_arr");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&10u32.to_le_bytes()); // U64
    buf.extend_from_slice(&2u64.to_le_bytes());
    for v in [100u64, u64::MAX - 5] {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // 6. I64Array (elem_type = 11)
    push_gguf_str(&mut buf, "test.i64_arr");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&11u32.to_le_bytes()); // I64
    buf.extend_from_slice(&2u64.to_le_bytes());
    for v in [-123456789i64, 987654321i64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    buf
}

#[test]
fn gguf_typed_arrays_and_adversarial_boundaries() {
    // 1. Verify pre-sized GGUF metadata array parsing across all 6 numeric/bool array types.
    let valid_gguf = build_gguf_with_typed_arrays();
    let parsed = GgufFile::parse(&valid_gguf).expect("valid GGUF should parse");
    assert_eq!(
        parsed.get_u32_or_array("test.u32_arr", 4),
        Some(vec![1, 2, 3, 99])
    );
    assert_eq!(
        parsed.get_u64_array("test.u64_arr"),
        Some(vec![100u64, u64::MAX - 5])
    );
    assert_eq!(
        parsed.get_bool_array("test.bool_arr"),
        Some(vec![true, false, true])
    );
    assert!(matches!(
        parsed.kv.get("test.i32_arr"),
        Some(GgufValue::I32Array(v)) if v == &[-7i32, 0, 42]
    ));
    assert!(matches!(
        parsed.kv.get("test.f32_arr"),
        Some(GgufValue::F32Array(v)) if v == &[0.25f32, -3.5f32]
    ));
    assert!(matches!(
        parsed.kv.get("test.i64_arr"),
        Some(GgufValue::I64Array(v)) if v == &[-123456789i64, 987654321i64]
    ));

    // Truncated GGUF must fail closed without panicking or over-allocating.
    for cut in [4usize, 16, 40, valid_gguf.len() - 1] {
        assert!(
            GgufFile::parse(&valid_gguf[..cut]).is_err(),
            "truncated GGUF at {cut} bytes must error"
        );
    }

    // 2. Adversarial boundary probes on matmul_batch_row_range (no panics, no OOB writes).
    let cols = 256usize;
    let rows = 4usize;
    let caps = SimdCaps::detect();
    let (xs, x_qs) = prepare_inputs(cols, 4, 0xBAD0_0001, caps);
    let x_f32_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let x_q_refs: Vec<&QuantInput> = x_qs.iter().collect();
    let mut out = [7.0f32; 16];
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::Q4K,
        GgmlType::Q6K,
    ] {
        let w = fill_blocks(ty, rows, cols, 0xDEAD);
        // Empty batch
        matmul_batch_row_range(ty, &w, cols, 0, rows, &[], &[], &mut out, rows, caps);
        // Inverted row range
        matmul_batch_row_range(
            ty,
            &w,
            cols,
            3,
            2,
            &x_f32_refs,
            &x_q_refs,
            &mut out,
            rows,
            caps,
        );
        // Truncated weight buffer
        matmul_batch_row_range(
            ty,
            &w[..w.len() / 2],
            cols,
            0,
            rows,
            &x_f32_refs,
            &x_q_refs,
            &mut out,
            rows,
            caps,
        );
        // Undersized output buffer
        matmul_batch_row_range(
            ty,
            &w,
            cols,
            0,
            rows,
            &x_f32_refs,
            &x_q_refs,
            &mut out[..2],
            rows,
            caps,
        );
    }
    assert!(out.iter().all(|&v| v == 7.0));

    // 3. Adversarial invalid UTF-8 byte probes on Utf8StreamDecoder.
    let mut dec = Utf8StreamDecoder::default();
    let bad_inputs: &[&[u8]] = &[
        &[0x80, 0xBF, 0xFF],
        &[0xC0, 0xAF],             // overlong '/'
        &[0xED, 0xA0, 0x80],       // UTF-16 surrogate
        &[0xF4, 0x90, 0x80, 0x80], // > U+10FFFF
        b"ok-\xF0\x9F\x9A\x80-end",
    ];
    for sample in bad_inputs {
        let s = dec.push_bytes(sample);
        assert!(s.is_char_boundary(s.len()));
        dec.clear();
    }
}

#[test]
fn abab_batched_q8_0_iq4nl_mxfp4_benchmark() {
    let cols = 1024usize;
    let rows = 512usize;
    let batch = 8usize;
    let iters = if cfg!(debug_assertions) {
        1usize
    } else {
        12usize
    };
    let pairs = if cfg!(debug_assertions) {
        1usize
    } else {
        4usize
    };
    let caps = SimdCaps::detect();
    let (xs, x_qs) = prepare_inputs(cols, batch, 0xBE4C_0371, caps);
    let x_f32_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let x_q_refs: Vec<&QuantInput> = x_qs.iter().collect();

    for (idx, ty) in [GgmlType::Q8_0, GgmlType::Iq4Nl, GgmlType::Mxfp4]
        .into_iter()
        .enumerate()
    {
        let weights = fill_blocks(ty, rows, cols, 0x9100 + idx as u64);
        let mut out_a = vec![0.0f32; batch * rows];
        let mut out_b = vec![0.0f32; batch * rows];

        // Warmup
        matmul_batch_row_range(
            ty,
            &weights,
            cols,
            0,
            rows,
            &x_f32_refs,
            &x_q_refs,
            &mut out_b,
            rows,
            caps,
        );
        for t in 0..batch {
            matvec_row_range(
                ty,
                &weights,
                cols,
                0,
                rows,
                x_f32_refs[t],
                x_q_refs[t],
                &mut out_a[t * rows..(t + 1) * rows],
                caps,
            );
        }
        assert_eq!(out_a.len(), out_b.len());
        for (a, b) in out_a.iter().zip(&out_b) {
            assert!(
                (a - b).abs() < 1e-3,
                "{ty:?} ABAB parity drift: a={a} b={b}"
            );
        }

        let mut times_a_us = Vec::with_capacity(pairs);
        let mut times_b_us = Vec::with_capacity(pairs);
        for _ in 0..pairs {
            let t0 = Instant::now();
            for _ in 0..iters {
                for t in 0..batch {
                    matvec_row_range(
                        ty,
                        &weights,
                        cols,
                        0,
                        rows,
                        x_f32_refs[t],
                        x_q_refs[t],
                        &mut out_a[t * rows..(t + 1) * rows],
                        caps,
                    );
                }
                black_box(out_a[0]);
            }
            times_a_us.push(t0.elapsed().as_micros() as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                matmul_batch_row_range(
                    ty,
                    &weights,
                    cols,
                    0,
                    rows,
                    &x_f32_refs,
                    &x_q_refs,
                    &mut out_b,
                    rows,
                    caps,
                );
                black_box(out_b[0]);
            }
            times_b_us.push(t1.elapsed().as_micros() as f64);
        }

        times_a_us.sort_by(|a, b| a.total_cmp(b));
        times_b_us.sort_by(|a, b| a.total_cmp(b));
        let med_a = times_a_us[times_a_us.len() / 2] / 1000.0;
        let med_b = times_b_us[times_b_us.len() / 2] / 1000.0;
        let speedup = med_a / med_b.max(1e-6);
        println!(
            "ABAB {ty:?} ({rows}x{cols}, B={batch}, iters={iters}): unbatched={med_a:.3}ms batched={med_b:.3}ms speedup={speedup:.2}x"
        );
    }
}
