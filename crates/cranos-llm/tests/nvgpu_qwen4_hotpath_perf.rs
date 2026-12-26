use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_llm::moe_dispatch::{
    EXP_DESC_BYTES, MOE_MAX_BATCH, MOE_MAX_UNIQ, MOE_TOP_K, MoeDispatchScratch,
};
use cranos_llm::quant::{
    SimdCaps, f32_slice_to_bf16_le, f32_to_bf16_rne, f32_to_f16_slice, quantize_f32_row_to_raw_q8_0,
};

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
    let (n, boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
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

fn ref_f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

fn ref_round_f32_to_i8(v: f32) -> i8 {
    let r = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    r.clamp(-127, 127) as i8
}

fn ref_quantize_raw_q8_0(src: &[f32], dst_q8: &mut [u8], caps: SimdCaps) {
    let nb = src.len() / 32;
    let mut d_vals = vec![0.0f32; nb];
    let mut d_f16 = vec![0u16; nb];
    for b in 0..nb {
        let s = &src[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        d_vals[b] = amax / 127.0;
    }
    f32_to_f16_slice(&d_vals, &mut d_f16, caps);
    for b in 0..nb {
        let off = b * 34;
        dst_q8[off..off + 2].copy_from_slice(&d_f16[b].to_le_bytes());
        let inv = if d_vals[b] > 0.0 {
            1.0 / d_vals[b]
        } else {
            0.0
        };
        let s = &src[b * 32..b * 32 + 32];
        for i in 0..32 {
            dst_q8[off + 2 + i] = ref_round_f32_to_i8(s[i] * inv) as u8;
        }
    }
}

struct RefDispatchResult {
    hit_cnt: usize,
    miss_cnt: usize,
    miss_eids: [usize; MOE_MAX_UNIQ],
    miss_masks: [u32; MOE_MAX_UNIQ],
    miss_w: [[f32; MOE_MAX_BATCH]; MOE_MAX_UNIQ],
    exp_desc: [u8; EXP_DESC_BYTES],
}

fn ref_plan_layer<F>(
    b_tok: usize,
    top_idx: &[u32],
    top_w: &[f32],
    spec_budget: usize,
    has_gpu_cache: bool,
    merged_gu: bool,
    mut lookup_hit: F,
) -> RefDispatchResult
where
    F: FnMut(usize, u16) -> Option<(u64, u64, u64)>,
{
    let mut eid_to_u = [-1i8; 256];
    let mut u_eid = [0usize; MOE_MAX_UNIQ];
    let mut u_mask = [0u32; MOE_MAX_UNIQ];
    let mut u_w = [[0.0f32; MOE_MAX_BATCH]; MOE_MAX_UNIQ];
    let mut u_wsum = [0.0f32; MOE_MAX_UNIQ];
    let mut u_hit: [Option<(u64, u64, u64)>; MOE_MAX_UNIQ] = [None; MOE_MAX_UNIQ];
    let mut n_uniq = 0usize;

    for (t, (idx_row, w_row)) in top_idx
        .as_chunks::<MOE_TOP_K>()
        .0
        .iter()
        .zip(top_w.as_chunks::<MOE_TOP_K>().0.iter())
        .take(b_tok)
        .enumerate()
    {
        for (&eid_raw, &w) in idx_row.iter().zip(w_row) {
            let eid = (eid_raw as usize).min(255);
            let slot = eid_to_u[eid];
            let u = if slot >= 0 {
                slot as usize
            } else {
                let nu = n_uniq;
                eid_to_u[eid] = nu as i8;
                u_eid[nu] = eid;
                n_uniq += 1;
                nu
            };
            u_mask[u] |= 1u32 << t;
            u_w[u][t] = w;
            u_wsum[u] += w;
        }
    }

    for u in 0..n_uniq {
        u_hit[u] = lookup_hit(u_eid[u], u_mask[u].count_ones() as u16);
    }

    let mut keep = [true; MOE_MAX_UNIQ];
    if spec_budget > 0 && n_uniq > spec_budget {
        let mut pinned = 0usize;
        let mut cand = [0usize; MOE_MAX_UNIQ];
        let mut nc = 0usize;
        for u in 0..n_uniq {
            if (u_mask[u] & 1) != 0 {
                pinned += 1;
            } else {
                cand[nc] = u;
                nc += 1;
                keep[u] = false;
            }
        }
        let extra = spec_budget.saturating_sub(pinned);
        for a_i in 0..extra.min(nc) {
            let mut best = a_i;
            for b_i in (a_i + 1)..nc {
                let ub = cand[b_i];
                let ubest = cand[best];
                let better = u_wsum[ub] > u_wsum[ubest]
                    || (u_wsum[ub] == u_wsum[ubest]
                        && u_hit[ub].is_some()
                        && u_hit[ubest].is_none());
                if better {
                    best = b_i;
                }
            }
            cand.swap(a_i, best);
            keep[cand[a_i]] = true;
        }
        for t in 1..b_tok {
            let mut sw = 0.0f32;
            for u in 0..n_uniq {
                if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                    sw += u_w[u][t];
                }
            }
            if sw > 0.0 && (sw - 1.0).abs() > 1e-5 {
                let inv = 1.0 / sw;
                for u in 0..n_uniq {
                    if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                        u_w[u][t] *= inv;
                    }
                }
            }
        }
    }

    let mut hit_cnt = 0usize;
    let mut uva_tmp = [0u64; MOE_MAX_UNIQ];
    let mut msk_tmp = [0u32; MOE_MAX_UNIQ];
    let mut miss_eids = [0usize; MOE_MAX_UNIQ];
    let mut miss_masks = [0u32; MOE_MAX_UNIQ];
    let mut miss_w = [[0.0f32; MOE_MAX_BATCH]; MOE_MAX_UNIQ];
    let mut miss_cnt = 0usize;
    let mut exp_desc = [0u8; EXP_DESC_BYTES];

    for u in 0..n_uniq {
        if !keep[u] {
            continue;
        }
        if let Some((gva, uva, dva)) = u_hit[u] {
            exp_desc[hit_cnt * 8..hit_cnt * 8 + 8].copy_from_slice(&gva.to_le_bytes());
            if merged_gu {
                uva_tmp[hit_cnt] = uva;
                msk_tmp[hit_cnt] = u_mask[u];
            } else {
                exp_desc[512 + hit_cnt * 8..512 + hit_cnt * 8 + 8]
                    .copy_from_slice(&uva.to_le_bytes());
            }
            exp_desc[1024 + hit_cnt * 8..1024 + hit_cnt * 8 + 8]
                .copy_from_slice(&dva.to_le_bytes());
            exp_desc[1536 + hit_cnt * 4..1536 + hit_cnt * 4 + 4]
                .copy_from_slice(&u_mask[u].to_le_bytes());
            let tw_base = 2048 + hit_cnt * MOE_MAX_BATCH * 4;
            for t in 0..b_tok {
                exp_desc[tw_base + t * 4..tw_base + t * 4 + 4]
                    .copy_from_slice(&u_w[u][t].to_bits().to_le_bytes());
            }
            hit_cnt += 1;
        } else {
            miss_eids[miss_cnt] = u_eid[u];
            miss_masks[miss_cnt] = u_mask[u];
            miss_w[miss_cnt] = u_w[u];
            miss_cnt += 1;
        }
    }
    if has_gpu_cache {
        if merged_gu {
            if hit_cnt == 0 {
                exp_desc[1536..1540].copy_from_slice(&0u32.to_le_bytes());
                exp_desc[1540..1544].copy_from_slice(&0u32.to_le_bytes());
            } else {
                for k in 0..hit_cnt {
                    let g_off = (hit_cnt + k) * 8;
                    exp_desc[g_off..g_off + 8].copy_from_slice(&uva_tmp[k].to_le_bytes());
                    let m_off = 1536 + (hit_cnt + k) * 4;
                    exp_desc[m_off..m_off + 4].copy_from_slice(&msk_tmp[k].to_le_bytes());
                }
            }
        } else if hit_cnt == 0 {
            exp_desc[1536..1540].copy_from_slice(&0u32.to_le_bytes());
        }
    }

    RefDispatchResult {
        hit_cnt,
        miss_cnt,
        miss_eids,
        miss_masks,
        miss_w,
        exp_desc,
    }
}

#[test]
fn bf16_rne_slice_bit_exact_and_zero_alloc() {
    assert_alloc_canary_active();

    let mut edge_vals: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x3F80_8000), // exact tie to even -> 0x3F80
        f32::from_bits(0x3F81_8000), // exact tie to odd -> rounds up to 0x3F82
        f32::from_bits(0x3F80_8001), // strictly above tie -> 0x3F81
        f32::from_bits(0x3F80_7FFF), // strictly below tie -> 0x3F80
        f32::from_bits(0x7F7F_8000), // rounds up to +Inf
        f32::from_bits(0xFF7F_8000), // rounds up to -Inf
        f32::from_bits(0x7F80_0001), // signaling NaN
        f32::from_bits(0x7FC0_1234), // quiet NaN payload
        f32::from_bits(0xFFC0_0001), // negative quiet NaN
        f32::from_bits(0x0000_0001), // smallest subnormal
        f32::from_bits(0x8000_FFFF), // negative subnormal boundary
    ];
    // Sweep representative upper 16-bit patterns across critical lower 16-bit rounding boundaries.
    for hi in (0u32..=0xFFFF).step_by(37) {
        for lo in [0x0000u32, 0x7FFF, 0x8000, 0x8001, 0xFFFF] {
            edge_vals.push(f32::from_bits((hi << 16) | lo));
        }
    }
    let mut rng = Lcg(0xBF16_CAFE);
    for _ in 0..4096 {
        edge_vals.push(f32::from_bits(rng.next_u32()));
    }

    for caps in [SimdCaps::detect(), SimdCaps::default()] {
        for &len in &[
            0usize,
            1,
            2,
            3,
            4,
            7,
            8,
            9,
            15,
            16,
            17,
            255,
            256,
            edge_vals.len(),
        ] {
            let src = &edge_vals[..len];
            let mut got = vec![0xCCu8; len * 2];
            let mut want = vec![0u8; len * 2];
            for (i, &v) in src.iter().enumerate() {
                let h = ref_f32_to_bf16_rne(v);
                assert_eq!(f32_to_bf16_rne(v), h);
                want[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
            f32_slice_to_bf16_le(src, &mut got, caps);
            assert_eq!(
                got, want,
                "f32_slice_to_bf16_le mismatch at len={len}, avx2={}",
                caps.avx2
            );
        }
    }

    let src = &edge_vals[..2048];
    let mut dst = vec![0u8; src.len() * 2];
    let caps = SimdCaps::detect();
    let (allocs, ()) = count_thread_allocs(|| {
        for _ in 0..1000 {
            f32_slice_to_bf16_le(src, &mut dst, caps);
        }
    });
    assert_eq!(
        allocs, 0,
        "f32_slice_to_bf16_le must perform 0 heap allocations"
    );
}

#[test]
fn quantize_raw_q8_0_row_bit_exact_and_zero_alloc() {
    assert_alloc_canary_active();

    let mut rng = Lcg(0xA800_1234);
    let mut rows: Vec<Vec<f32>> = vec![
        vec![0.0f32; 256],
        vec![-0.0f32; 256],
        vec![1.5f32; 256],
        vec![-3.25f32; 256],
    ];
    // Include exact half-way rounding values and mixed NaNs.
    let mut tricky = vec![0.0f32; 512];
    for (i, v) in tricky.iter_mut().enumerate() {
        *v = match i % 16 {
            0 => 0.0,
            1 => -0.0,
            2 => 0.5,
            3 => -0.5,
            4 => 2.5,
            5 => -2.5,
            6 => 126.5,
            7 => -126.5,
            8 => 127.0,
            9 => -127.0,
            10 => 1e-6,
            11 => -1e-6,
            12 => 1e4,
            13 => -1e4,
            14 => 0.49999,
            _ => -0.49999,
        };
    }
    tricky[17] = f32::NAN;
    tricky[95] = f32::NAN;
    rows.push(tricky);
    for &cols in &[32usize, 64, 512, 2048, 8192] {
        rows.push((0..cols).map(|_| rng.next_f32() * 7.5).collect());
    }

    for caps in [SimdCaps::detect(), SimdCaps::default()] {
        for (ri, row) in rows.iter().enumerate() {
            let nb = row.len() / 32;
            let mut want = vec![0u8; nb * 34];
            let mut got = vec![0xAAu8; nb * 34];
            let mut d_vals = vec![0.0f32; nb];
            let mut d_f16 = vec![0u16; nb];
            ref_quantize_raw_q8_0(row, &mut want, caps);
            quantize_f32_row_to_raw_q8_0(row, &mut got, &mut d_vals, &mut d_f16, caps);
            assert_eq!(
                got,
                want,
                "quantize_f32_row_to_raw_q8_0 mismatch on row {ri} (cols={}, avx2={})",
                row.len(),
                caps.avx2
            );
        }
    }

    let row2048 = &rows[rows.len() - 2];
    let nb = row2048.len() / 32;
    let mut dst = vec![0u8; nb * 34];
    let mut d_vals = vec![0.0f32; nb];
    let mut d_f16 = vec![0u16; nb];
    let caps = SimdCaps::detect();
    let (allocs, ()) = count_thread_allocs(|| {
        for _ in 0..1000 {
            quantize_f32_row_to_raw_q8_0(row2048, &mut dst, &mut d_vals, &mut d_f16, caps);
        }
    });
    assert_eq!(
        allocs, 0,
        "quantize_f32_row_to_raw_q8_0 must perform 0 heap allocations"
    );
}

#[test]
fn moe_dispatch_bit_exact_parity_budget_and_zero_alloc() {
    assert_alloc_canary_active();

    let mut rng = Lcg(0xD15A_7C40);
    let mut scratch = Box::new(MoeDispatchScratch::new());

    for round in 0..240usize {
        let b_tok = (round % MOE_MAX_BATCH) + 1;
        let merged_gu = (round & 1) == 0;
        let has_gpu_cache = (round % 7) != 0;
        let hit_mode = round % 4; // 0=all-miss, 1=all-hit, 2=mixed, 3=tied weights + budget
        let spec_budget = match round % 5 {
            0 => 0,
            1 => 8,
            2 => 12,
            3 => 20,
            _ => 64,
        };

        let mut top_idx = [0u32; MOE_MAX_BATCH * MOE_TOP_K];
        let mut top_w = [0.0f32; MOE_MAX_BATCH * MOE_TOP_K];
        for t in 0..b_tok {
            let mut sum = 0.0f32;
            for s in 0..MOE_TOP_K {
                let eid = if hit_mode == 3 && s == 7 {
                    // Deliberately inject an occasional duplicate/out-of-range expert ID.
                    if (t & 1) == 0 {
                        top_idx[t * MOE_TOP_K]
                    } else {
                        300
                    }
                } else {
                    rng.next_u32() % 64
                };
                top_idx[t * MOE_TOP_K + s] = eid;
                let w = if hit_mode == 3 {
                    0.125
                } else {
                    0.05 + (rng.next_u32() % 100) as f32 * 0.01
                };
                top_w[t * MOE_TOP_K + s] = w;
                sum += w;
            }
            for s in 0..MOE_TOP_K {
                top_w[t * MOE_TOP_K + s] /= sum;
            }
        }

        let lookup = |eid: usize, _w: u16| -> Option<(u64, u64, u64)> {
            if !has_gpu_cache {
                return None;
            }
            let is_hit = match hit_mode {
                0 => false,
                1 => true,
                2 => (eid.wrapping_mul(17) ^ round) & 1 == 0,
                _ => eid.is_multiple_of(3),
            };
            if is_hit {
                let base = 0x1_0000_0000u64 + (eid as u64) * 0x10_0000;
                Some((base, base + 0x4_0000, base + 0x8_0000))
            } else {
                None
            }
        };

        let ref_res = ref_plan_layer(
            b_tok,
            &top_idx[..b_tok * MOE_TOP_K],
            &top_w[..b_tok * MOE_TOP_K],
            spec_budget,
            has_gpu_cache,
            merged_gu,
            lookup,
        );
        let plan = scratch.plan_layer(
            b_tok,
            &top_idx[..b_tok * MOE_TOP_K],
            &top_w[..b_tok * MOE_TOP_K],
            spec_budget,
            has_gpu_cache,
            merged_gu,
            lookup,
        );

        assert_eq!(plan.hit_cnt, ref_res.hit_cnt, "hit_cnt round={round}");
        assert_eq!(plan.miss_cnt, ref_res.miss_cnt, "miss_cnt round={round}");
        assert_eq!(
            scratch.miss_eids(plan.miss_cnt),
            &ref_res.miss_eids[..ref_res.miss_cnt],
            "miss_eids round={round}"
        );
        if b_tok == 1 {
            for (&got_w, ref_row) in scratch
                .miss_weights_b1(plan.miss_cnt)
                .iter()
                .zip(&ref_res.miss_w[..plan.miss_cnt])
            {
                assert_eq!(
                    got_w.to_bits(),
                    ref_row[0].to_bits(),
                    "b1 miss weight round={round}"
                );
            }
        } else {
            assert_eq!(
                scratch.miss_masks(plan.miss_cnt),
                &ref_res.miss_masks[..ref_res.miss_cnt],
                "miss_masks round={round}"
            );
            for (m, (got_row, ref_row)) in scratch
                .miss_weights(plan.miss_cnt)
                .iter()
                .zip(&ref_res.miss_w[..plan.miss_cnt])
                .enumerate()
            {
                for (t, (&gw, &rw)) in got_row[..b_tok].iter().zip(&ref_row[..b_tok]).enumerate() {
                    assert_eq!(
                        gw.to_bits(),
                        rw.to_bits(),
                        "grouped miss weight round={round} m={m} t={t}"
                    );
                }
            }
        }

        // Simulate dirty sysmem buffer filled with 0xDE poison bytes; copy ONLY `plan.write_ranges`
        // and verify every byte read by GPU kernels matches `ref_res.exp_desc` bit-for-bit.
        if has_gpu_cache {
            let mut gpu_sys = [0xDEu8; EXP_DESC_BYTES];
            let desc = scratch.exp_desc();
            for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
                assert!(
                    off >= plan.flush_off && off + len <= plan.flush_off + plan.flush_len,
                    "write range ({off}, {len}) outside flush ({}, {})",
                    plan.flush_off,
                    plan.flush_len
                );
                gpu_sys[off..off + len].copy_from_slice(&desc[off..off + len]);
            }
            if plan.hit_cnt == 0 {
                let mlen = if merged_gu { 8 } else { 4 };
                assert_eq!(
                    &gpu_sys[1536..1536 + mlen],
                    &ref_res.exp_desc[1536..1536 + mlen]
                );
            } else if merged_gu {
                let h = plan.hit_cnt;
                assert_eq!(&gpu_sys[0..h * 16], &ref_res.exp_desc[0..h * 16]);
                assert_eq!(
                    &gpu_sys[1024..1024 + h * 8],
                    &ref_res.exp_desc[1024..1024 + h * 8]
                );
                assert_eq!(
                    &gpu_sys[1536..1536 + h * 8],
                    &ref_res.exp_desc[1536..1536 + h * 8]
                );
                assert_eq!(
                    &gpu_sys[2048..2048 + h * 32],
                    &ref_res.exp_desc[2048..2048 + h * 32]
                );
            } else {
                let h = plan.hit_cnt;
                assert_eq!(&gpu_sys[0..h * 8], &ref_res.exp_desc[0..h * 8]);
                assert_eq!(
                    &gpu_sys[512..512 + h * 8],
                    &ref_res.exp_desc[512..512 + h * 8]
                );
                assert_eq!(
                    &gpu_sys[1024..1024 + h * 8],
                    &ref_res.exp_desc[1024..1024 + h * 8]
                );
                assert_eq!(
                    &gpu_sys[1536..1536 + h * 4],
                    &ref_res.exp_desc[1536..1536 + h * 4]
                );
                assert_eq!(
                    &gpu_sys[2048..2048 + h * 32],
                    &ref_res.exp_desc[2048..2048 + h * 32]
                );
            }
        }
    }

    // 4,000 consecutive layers (100 tokens x 40 layers) MUST perform 0 heap allocations.
    let top_idx_b1 = [3u32, 17, 42, 88, 101, 144, 200, 255];
    let top_w_b1 = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
    let (allocs, hits_tot) = count_thread_allocs(|| {
        let mut tot = 0usize;
        for layer in 0..4_000usize {
            let p = scratch.plan_layer(1, &top_idx_b1, &top_w_b1, 0, true, true, |eid, _| {
                ((eid + layer) & 1 == 0).then_some((0x1000, 0x2000, 0x3000))
            });
            tot += p.hit_cnt;
        }
        tot
    });
    assert_eq!(
        allocs, 0,
        "MoeDispatchScratch::plan_layer must not allocate"
    );
    assert_eq!(hits_tot, 16_000);
}

#[test]
#[ignore = "paired release benchmark harness"]
fn bench_nvgpu_qwen4_hotpaths() {
    let caps = SimdCaps::detect();
    let mut rng = Lcg(0x9E37_79B9);

    // 1. BF16 upload conversion (256 x 2048 = 524,288 floats: per-tensor vec! + scalar vs reused scratch + SIMD)
    let bf16_src: Vec<f32> = (0..(256 * 2048)).map(|_| rng.next_f32() * 3.0).collect();
    let mut bf16_scratch = vec![0u8; bf16_src.len() * 2];
    let (bf16_ref_allocs, _) = count_thread_allocs(|| {
        let mut tmp = vec![0u8; bf16_src.len() * 2];
        for (i, &v) in bf16_src.iter().enumerate() {
            tmp[i * 2..i * 2 + 2].copy_from_slice(&ref_f32_to_bf16_rne(v).to_le_bytes());
        }
        tmp[0]
    });
    let (bf16_opt_allocs, ()) = count_thread_allocs(|| {
        f32_slice_to_bf16_le(&bf16_src, &mut bf16_scratch, caps);
    });
    let mut bf16_ref_us = 0.0f64;
    let mut bf16_opt_us = 0.0f64;
    let mut bf16_ref_chk = 0u64;
    let mut bf16_opt_chk = 0u64;
    for _ in 0..3 {
        let ta = Instant::now();
        for _ in 0..8 {
            let mut tmp = vec![0u8; bf16_src.len() * 2];
            for (i, &v) in bf16_src.iter().enumerate() {
                tmp[i * 2..i * 2 + 2].copy_from_slice(&ref_f32_to_bf16_rne(v).to_le_bytes());
            }
            bf16_ref_chk += tmp[0] as u64 + tmp[tmp.len() - 1] as u64;
            std::hint::black_box(&tmp);
        }
        bf16_ref_us += ta.elapsed().as_secs_f64() * 1e6 / 8.0;

        let tb = Instant::now();
        for _ in 0..8 {
            f32_slice_to_bf16_le(&bf16_src, &mut bf16_scratch, caps);
            bf16_opt_chk += bf16_scratch[0] as u64 + bf16_scratch[bf16_scratch.len() - 1] as u64;
            std::hint::black_box(&bf16_scratch);
        }
        bf16_opt_us += tb.elapsed().as_secs_f64() * 1e6 / 8.0;
    }
    assert_eq!(bf16_opt_chk, bf16_ref_chk);
    println!(
        "BENCH bf16_upload_256x2048 ref_us={:.1} opt_us={:.1} speedup={:.2}x allocs={bf16_ref_allocs}->{bf16_opt_allocs}",
        bf16_ref_us / 3.0,
        bf16_opt_us / 3.0,
        bf16_ref_us / bf16_opt_us
    );

    // 2. Dense Q8_0 upload requantization (128 x 2048 rows: per-slice vec! + scalar vs reused scratch + quantize_f32_row_to_raw_q8_0)
    let q8_rows: Vec<Vec<f32>> = (0..128)
        .map(|_| (0..2048).map(|_| rng.next_f32() * 4.0).collect())
        .collect();
    let nb = 2048 / 32;
    let mut q8_out = vec![0u8; nb * 34];
    let mut d_vals = vec![0.0f32; nb];
    let mut d_f16 = vec![0u16; nb];
    let (q8_ref_allocs, ()) = count_thread_allocs(|| {
        for r in &q8_rows {
            ref_quantize_raw_q8_0(r, &mut q8_out, caps);
        }
    });
    let (q8_opt_allocs, ()) = count_thread_allocs(|| {
        for r in &q8_rows {
            quantize_f32_row_to_raw_q8_0(r, &mut q8_out, &mut d_vals, &mut d_f16, caps);
        }
    });
    let mut q8_ref_us = 0.0f64;
    let mut q8_opt_us = 0.0f64;
    let mut q8_ref_chk = 0u64;
    let mut q8_opt_chk = 0u64;
    for _ in 0..3 {
        let ta = Instant::now();
        for _ in 0..10 {
            for r in &q8_rows {
                ref_quantize_raw_q8_0(r, &mut q8_out, caps);
                q8_ref_chk += q8_out[0] as u64 + q8_out[q8_out.len() - 1] as u64;
            }
        }
        q8_ref_us += ta.elapsed().as_secs_f64() * 1e6 / 10.0;

        let tb = Instant::now();
        for _ in 0..10 {
            for r in &q8_rows {
                quantize_f32_row_to_raw_q8_0(r, &mut q8_out, &mut d_vals, &mut d_f16, caps);
                q8_opt_chk += q8_out[0] as u64 + q8_out[q8_out.len() - 1] as u64;
            }
        }
        q8_opt_us += tb.elapsed().as_secs_f64() * 1e6 / 10.0;
    }
    assert_eq!(q8_opt_chk, q8_ref_chk);
    println!(
        "BENCH q8_0_upload_128x2048 ref_us={:.1} opt_us={:.1} speedup={:.2}x allocs={q8_ref_allocs}->{q8_opt_allocs}",
        q8_ref_us / 3.0,
        q8_opt_us / 3.0,
        q8_ref_us / q8_opt_us
    );

    // 3. 40-layer MoE dispatch + sysmem staging per token (B=1 decode & B=8 prefill)
    let mut scratch = Box::new(MoeDispatchScratch::new());
    let mut gpu_sys = [0u8; EXP_DESC_BYTES];
    for &b_tok in &[1usize, 8usize] {
        let mut layers_idx = Vec::with_capacity(40);
        let mut layers_w = Vec::with_capacity(40);
        for _ in 0..40 {
            let mut idx = [0u32; MOE_MAX_BATCH * MOE_TOP_K];
            let mut w = [0.0f32; MOE_MAX_BATCH * MOE_TOP_K];
            for t in 0..b_tok {
                for s in 0..MOE_TOP_K {
                    idx[t * MOE_TOP_K + s] =
                        ((t * 11 + s * 17 + (rng.next_u32() as usize % 5)) % 256) as u32;
                    w[t * MOE_TOP_K + s] = 0.125;
                }
            }
            layers_idx.push(idx);
            layers_w.push(w);
        }

        let mut ref_us = 0.0f64;
        let mut opt_us = 0.0f64;
        let mut ref_bytes_tok = 0usize;
        let mut opt_bytes_tok = 0usize;
        let mut ref_hits = 0usize;
        let mut opt_hits = 0usize;

        for _ in 0..3 {
            let ta = Instant::now();
            for _ in 0..200 {
                let mut b_sum = 0usize;
                for l in 0..40 {
                    let r = ref_plan_layer(
                        b_tok,
                        &layers_idx[l][..b_tok * MOE_TOP_K],
                        &layers_w[l][..b_tok * MOE_TOP_K],
                        0,
                        true,
                        true,
                        |eid, _| ((eid & 1) == 0).then_some((0x1000, 0x2000, 0x3000)),
                    );
                    gpu_sys.copy_from_slice(&r.exp_desc);
                    std::hint::black_box(&gpu_sys);
                    b_sum += EXP_DESC_BYTES;
                    ref_hits += r.hit_cnt;
                }
                ref_bytes_tok = b_sum;
            }
            ref_us += ta.elapsed().as_secs_f64() * 1e6 / 200.0;

            let tb = Instant::now();
            for _ in 0..200 {
                let mut b_sum = 0usize;
                for l in 0..40 {
                    let p = scratch.plan_layer(
                        b_tok,
                        &layers_idx[l][..b_tok * MOE_TOP_K],
                        &layers_w[l][..b_tok * MOE_TOP_K],
                        0,
                        true,
                        true,
                        |eid, _| ((eid & 1) == 0).then_some((0x1000, 0x2000, 0x3000)),
                    );
                    let desc = scratch.exp_desc();
                    for &(off, len) in &p.write_ranges[..p.write_range_cnt] {
                        gpu_sys[off..off + len].copy_from_slice(&desc[off..off + len]);
                        b_sum += len;
                    }
                    std::hint::black_box(&gpu_sys);
                    opt_hits += p.hit_cnt;
                }
                opt_bytes_tok = b_sum;
            }
            opt_us += tb.elapsed().as_secs_f64() * 1e6 / 200.0;
        }
        assert_eq!(opt_hits, ref_hits);
        println!(
            "BENCH moe_dispatch_40L_b{b_tok} ref_us={:.2} opt_us={:.2} speedup={:.2}x sysmem_bytes={ref_bytes_tok}->{opt_bytes_tok} ({:.2}x less)",
            ref_us / 3.0,
            opt_us / 3.0,
            ref_us / opt_us,
            (ref_bytes_tok as f64) / (opt_bytes_tok as f64)
        );
    }
}
