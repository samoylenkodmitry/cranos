use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_llm::math::{build_rope_tables_recurrence, f64_pow, f64_sin_cos};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    (count, res)
}

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0xA5u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
}

fn ref_build_rope_tables(
    cos_out: &mut [f32],
    sin_out: &mut [f32],
    max_seq_len: usize,
    rope_dim: usize,
    rope_base: f32,
) {
    let half = rope_dim / 2;
    let mut inv_freq = vec![0.0f64; half];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / f64_pow(rope_base as f64, (2 * i) as f64 / rope_dim as f64);
    }
    for pos in 0..max_seq_len {
        let pf = pos as f64;
        for (i, &inv) in inv_freq.iter().enumerate() {
            let (sv, cv) = f64_sin_cos(pf * inv);
            cos_out[pos * half + i] = cv as f32;
            sin_out[pos * half + i] = sv as f32;
        }
    }
}

fn f32_ulp_diff(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let ua = a.to_bits() as i32;
    let ub = b.to_bits() as i32;
    let oa = if ua < 0 { i32::MIN - ua } else { ua };
    let ob = if ub < 0 { i32::MIN - ub } else { ub };
    oa.abs_diff(ob)
}

#[test]
fn rope_recurrence_parity_all_shapes_and_tiling() {
    let cases = [
        (64usize, 64usize, 10_000.0f32),
        (512, 128, 1_000_000.0),
        (4096, 128, 10_000_000.0),
        (257, 320, 500_000.0), // exercises multi-tile half = 160 > 128 and non-multiple of 32
        (33, 66, 10_000.0),    // odd half = 33 and anchor boundary pos=32
    ];

    for &(max_seq_len, rope_dim, rope_base) in &cases {
        let half = rope_dim / 2;
        let n = max_seq_len * half;
        let mut ref_cos = vec![0.0f32; n];
        let mut ref_sin = vec![0.0f32; n];
        let mut opt_cos = vec![0.0f32; n];
        let mut opt_sin = vec![0.0f32; n];

        ref_build_rope_tables(&mut ref_cos, &mut ref_sin, max_seq_len, rope_dim, rope_base);
        build_rope_tables_recurrence(&mut opt_cos, &mut opt_sin, max_seq_len, rope_dim, rope_base);

        let mut max_abs_diff = 0.0f32;
        let mut max_ulp = 0u32;
        for idx in 0..n {
            let dc = (ref_cos[idx] - opt_cos[idx]).abs();
            let ds = (ref_sin[idx] - opt_sin[idx]).abs();
            max_abs_diff = max_abs_diff.max(dc).max(ds);
            max_ulp = max_ulp
                .max(f32_ulp_diff(ref_cos[idx], opt_cos[idx]))
                .max(f32_ulp_diff(ref_sin[idx], opt_sin[idx]));
            assert!(
                opt_cos[idx].is_finite() && opt_sin[idx].is_finite(),
                "non-finite value at idx={idx} for case ({max_seq_len}, {rope_dim}, {rope_base})"
            );
        }
        assert!(
            max_abs_diff <= 1e-6,
            "case ({max_seq_len}, {rope_dim}, {rope_base}): max_abs_diff={max_abs_diff} max_ulp={max_ulp}"
        );
        assert!(
            max_ulp <= 4,
            "case ({max_seq_len}, {rope_dim}, {rope_base}): max_ulp={max_ulp} max_abs_diff={max_abs_diff}"
        );
    }
}

#[test]
fn rope_recurrence_dflash2_full_context_and_zero_alloc() {
    assert_alloc_canary_active();

    let max_seq_len = 8192usize;
    let rope_dim = 128usize;
    let rope_base = 10_000_000.0f32;
    let n = max_seq_len * (rope_dim / 2);

    let mut ref_cos = vec![0.0f32; n];
    let mut ref_sin = vec![0.0f32; n];
    let mut opt_cos = vec![0.0f32; n];
    let mut opt_sin = vec![0.0f32; n];

    ref_build_rope_tables(&mut ref_cos, &mut ref_sin, max_seq_len, rope_dim, rope_base);

    let (allocs, ()) = count_thread_allocs(|| {
        build_rope_tables_recurrence(&mut opt_cos, &mut opt_sin, max_seq_len, rope_dim, rope_base);
    });
    assert_eq!(
        allocs, 0,
        "build_rope_tables_recurrence must allocate 0 times"
    );

    let mut max_abs_diff = 0.0f32;
    let mut max_ulp = 0u32;
    let mut exact_bits = 0usize;
    for idx in 0..n {
        if ref_cos[idx].to_bits() == opt_cos[idx].to_bits() {
            exact_bits += 1;
        }
        if ref_sin[idx].to_bits() == opt_sin[idx].to_bits() {
            exact_bits += 1;
        }
        max_abs_diff = max_abs_diff
            .max((ref_cos[idx] - opt_cos[idx]).abs())
            .max((ref_sin[idx] - opt_sin[idx]).abs());
        max_ulp = max_ulp
            .max(f32_ulp_diff(ref_cos[idx], opt_cos[idx]))
            .max(f32_ulp_diff(ref_sin[idx], opt_sin[idx]));
    }
    assert!(
        max_abs_diff <= 1e-6 && max_ulp <= 4,
        "DFlash2 8192x64 RoPE drift: max_abs_diff={max_abs_diff}, max_ulp={max_ulp}, exact_bits={exact_bits}/{}",
        2 * n
    );
}

#[test]
fn rope_recurrence_edge_cases_fail_closed() {
    let mut cos = [123.0f32; 8];
    let mut sin = [456.0f32; 8];

    build_rope_tables_recurrence(&mut cos, &mut sin, 0, 128, 10_000.0);
    build_rope_tables_recurrence(&mut cos, &mut sin, 16, 0, 10_000.0);
    build_rope_tables_recurrence(&mut cos, &mut sin, 16, 1, 10_000.0);
    build_rope_tables_recurrence(&mut cos, &mut sin, 16, 128, 10_000.0);
    build_rope_tables_recurrence(&mut cos, &mut sin, usize::MAX, 128, 10_000.0);

    assert_eq!(cos, [123.0f32; 8]);
    assert_eq!(sin, [456.0f32; 8]);
}

#[test]
#[ignore]
fn bench_rope_tables_recurrence() {
    let cases = [
        (
            "DFlash2 8192x64",
            8192usize,
            128usize,
            10_000_000.0f32,
            8usize,
        ),
        (
            "LongCtx 32768x64",
            32768usize,
            128usize,
            10_000_000.0f32,
            3usize,
        ),
    ];

    for &(label, max_seq_len, rope_dim, rope_base, iters) in &cases {
        let n = max_seq_len * (rope_dim / 2);
        let mut cos_a = vec![0.0f32; n];
        let mut sin_a = vec![0.0f32; n];
        let mut cos_b = vec![0.0f32; n];
        let mut sin_b = vec![0.0f32; n];

        // Warmup both legs.
        ref_build_rope_tables(&mut cos_a, &mut sin_a, max_seq_len, rope_dim, rope_base);
        build_rope_tables_recurrence(&mut cos_b, &mut sin_b, max_seq_len, rope_dim, rope_base);

        let mut base_us = Vec::with_capacity(4);
        let mut opt_us = Vec::with_capacity(4);
        for pair in 0..4 {
            let run_base = |c: &mut [f32], s: &mut [f32]| -> f64 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    ref_build_rope_tables(c, s, max_seq_len, rope_dim, rope_base);
                    std::hint::black_box(&*c);
                    std::hint::black_box(&*s);
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            let run_opt = |c: &mut [f32], s: &mut [f32]| -> f64 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    build_rope_tables_recurrence(c, s, max_seq_len, rope_dim, rope_base);
                    std::hint::black_box(&*c);
                    std::hint::black_box(&*s);
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            if pair % 2 == 0 {
                base_us.push(run_base(&mut cos_a, &mut sin_a));
                opt_us.push(run_opt(&mut cos_b, &mut sin_b));
            } else {
                opt_us.push(run_opt(&mut cos_b, &mut sin_b));
                base_us.push(run_base(&mut cos_a, &mut sin_a));
            }
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        let b_med = (base_us[1] + base_us[2]) * 0.5;
        let o_med = (opt_us[1] + opt_us[2]) * 0.5;
        let (base_allocs, ()) = count_thread_allocs(|| {
            ref_build_rope_tables(&mut cos_a, &mut sin_a, max_seq_len, rope_dim, rope_base);
        });
        let (opt_allocs, ()) = count_thread_allocs(|| {
            build_rope_tables_recurrence(&mut cos_b, &mut sin_b, max_seq_len, rope_dim, rope_base);
        });
        println!(
            "[bench_rope] {label}: base={b_med:.1} us ({base_allocs} alloc) -> opt={o_med:.1} us ({opt_allocs} alloc) | speedup={:.2}x",
            b_med / o_med
        );
    }
}
