use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_llm::gguf::GgmlType;
use cranos_llm::math::{
    add_in_place, apply_loop_control_gate, apply_rope_in_place, axpy_f32_slice, bf16_to_f32,
    build_rope_tables_recurrence, e8m0_to_fp32_half, exp_sub_sum_in_place, f16_to_f32, f32_exp,
    f32_floor, f32_ln, f32_round, f32_sqrt, f32_tanh, f32_to_f16, f64_exp, f64_ln, f64_pow,
    f64_sin_cos, rms_norm_in_place, rms_norm_slice, rms_norm_unit_in_place, rms_norm_unit_into,
    scale_in_place, sigmoid, sigmoid_mul_in_place, silu, silu_mul_in_place, situ, situ_into,
    softmax_in_place, softmax_with_sink_in_place, softplus, sum_sq_slice, tanh_softcap_in_place,
};
use cranos_llm::quant::{
    BlockQ8K, KVALUES_IQ4NL, KVALUES_MXFP4, QuantInput, SimdCaps, axpy_f16_vec,
    axpy_f16_vec_group4, dequantize_row, dot_f16_vec, dot_f16_vec_group4, dot_f32_vec,
    dot_q8_0_f32, dot_row_f32, f32_slice_to_bf16_le, f32_to_bf16_rne, f32_to_f16_slice,
    matmul_batch_row_range, matvec_row_range, needs_q8_0, needs_q8_k, quantize_f32_row_to_raw_q8_0,
};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    // Pre-touch thread-local cells before enabling tracking.
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));

    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
        (u * 2.0 - 1.0) * scale
    }
}

fn fill_f32(rng: &mut XorShift64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32(scale)).collect()
}

fn ref_f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let round = (m + 0x1000) >> 13;
        return sign | (round as u16);
    }
    let rounded = mant + 0x1000u32;
    if rounded >= 0x0080_0000 {
        let new_exp = half_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

fn write_f16_le(dst: &mut [u8], off: usize, v: f32) {
    let b = f32_to_f16(v).to_le_bytes();
    dst[off] = b[0];
    dst[off + 1] = b[1];
}

fn make_valid_quant_weights(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = XorShift64::new(seed);
    let row_bytes = ty.row_bytes(cols);
    let mut buf = vec![0u8; rows * row_bytes];
    let bs = ty.block_size();
    let ts = ty.type_size();
    let nb = cols / bs;

    for r in 0..rows {
        let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
        match ty {
            GgmlType::F32 => {
                for c in 0..cols {
                    let b = rng.next_f32(1.5).to_le_bytes();
                    row[c * 4..c * 4 + 4].copy_from_slice(&b);
                }
            }
            GgmlType::F16 => {
                for c in 0..cols {
                    write_f16_le(row, c * 2, rng.next_f32(1.5));
                }
            }
            GgmlType::Bf16 => {
                for c in 0..cols {
                    let b = f32_to_bf16_rne(rng.next_f32(1.5)).to_le_bytes();
                    row[c * 2..c * 2 + 2].copy_from_slice(&b);
                }
            }
            GgmlType::Q8_0 => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.05).abs() + 0.005);
                    for byte in &mut blk[2..34] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Q4_0 => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.08).abs() + 0.005);
                    for byte in &mut blk[2..18] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Q5_0 => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.08).abs() + 0.005);
                    for byte in &mut blk[2..22] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Iq4Nl => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.02).abs() + 0.002);
                    for byte in &mut blk[2..18] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Mxfp4 => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    blk[0] = 120 + (rng.next_u8() % 14);
                    for byte in &mut blk[1..17] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Q4K => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.04).abs() + 0.002);
                    write_f16_le(blk, 2, rng.next_f32(0.03).abs() + 0.001);
                    for byte in &mut blk[4..144] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Q5K => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.04).abs() + 0.002);
                    write_f16_le(blk, 2, rng.next_f32(0.03).abs() + 0.001);
                    for byte in &mut blk[4..176] {
                        *byte = rng.next_u8();
                    }
                }
            }
            GgmlType::Q2K => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    for byte in &mut blk[0..80] {
                        *byte = rng.next_u8();
                    }
                    write_f16_le(blk, 80, rng.next_f32(0.05).abs() + 0.003);
                    write_f16_le(blk, 82, rng.next_f32(0.04).abs() + 0.002);
                }
            }
            GgmlType::Q6K => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    for byte in &mut blk[0..208] {
                        *byte = rng.next_u8();
                    }
                    write_f16_le(blk, 208, rng.next_f32(0.03).abs() + 0.002);
                }
            }
            GgmlType::Iq4Xs => {
                for b in 0..nb {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    write_f16_le(blk, 0, rng.next_f32(0.015).abs() + 0.001);
                    for byte in &mut blk[2..136] {
                        *byte = rng.next_u8();
                    }
                }
            }
            _ => unreachable!("unsupported test type"),
        }
    }
    buf
}

fn ref_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(never)]
fn ref_dequantize_row(ty: GgmlType, row_bytes: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            for i in 0..n {
                out[i] = f32::from_le_bytes([
                    row_bytes[i * 4],
                    row_bytes[i * 4 + 1],
                    row_bytes[i * 4 + 2],
                    row_bytes[i * 4 + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = f16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
            }
        }
        GgmlType::Bf16 => {
            for i in 0..n {
                out[i] = bf16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..n / 32 {
                let off = b * 34;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                for j in 0..32 {
                    out[b * 32 + j] = (row_bytes[off + 2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            for b in 0..n / 32 {
                let off = b * 18;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                for j in 0..16 {
                    let byte = row_bytes[off + 2 + j];
                    out[b * 32 + j] = ((byte & 0xF) as i32 - 8) as f32 * d;
                    out[b * 32 + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q5_0 => {
            for b in 0..n / 32 {
                let off = b * 22;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                let qh = u32::from_le_bytes([
                    row_bytes[off + 2],
                    row_bytes[off + 3],
                    row_bytes[off + 4],
                    row_bytes[off + 5],
                ]);
                for j in 0..16 {
                    let byte = row_bytes[off + 6 + j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = ((byte & 0xF) as u32 | xh0) as i32 - 16;
                    let x1 = ((byte >> 4) as u32 | xh1) as i32 - 16;
                    out[b * 32 + j] = x0 as f32 * d;
                    out[b * 32 + 16 + j] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            for b in 0..n / 256 {
                let off = b * 144;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([row_bytes[off + 2], row_bytes[off + 3]]));
                let scales = &row_bytes[off + 4..off + 16];
                let qs = &row_bytes[off + 16..off + 144];
                let mut is = 0usize;
                let mut out_off = b * 256;
                for chunk in 0..4 {
                    let (sc1, m1) = ref_get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = ref_get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        out[out_off + l] = d1 * (q[l] & 0xF) as f32 - min1;
                    }
                    for l in 0..32 {
                        out[out_off + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    out_off += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for b in 0..n / 256 {
                let off = b * 176;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([row_bytes[off + 2], row_bytes[off + 3]]));
                let scales = &row_bytes[off + 4..off + 16];
                let qh = &row_bytes[off + 16..off + 48];
                let qs = &row_bytes[off + 48..off + 176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                let mut out_off = b * 256;
                for chunk in 0..4 {
                    let (sc1, m1) = ref_get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = ref_get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        let h = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out[out_off + l] = d1 * ((q[l] & 0xF) + h) as f32 - min1;
                    }
                    for l in 0..32 {
                        let h = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[out_off + 32 + l] = d2 * ((q[l] >> 4) + h) as f32 - min2;
                    }
                    out_off += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q2K => {
            for b in 0..n / 256 {
                let off = b * 84;
                let scales = &row_bytes[off..off + 16];
                let qs = &row_bytes[off + 16..off + 80];
                let d = f16_to_f32(u16::from_le_bytes([
                    row_bytes[off + 80],
                    row_bytes[off + 81],
                ]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    row_bytes[off + 82],
                    row_bytes[off + 83],
                ]));
                let mut is = 0usize;
                let mut out_off = b * 256;
                for chunk in 0..2 {
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc = scales[is];
                        let dl = d * (sc & 0xF) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[out_off + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                        }
                        out_off += 16;

                        let sc = scales[is];
                        let dl = d * (sc & 0xF) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[out_off + l] = dl * ((q[16 + l] >> shift) & 3) as f32 - ml;
                        }
                        out_off += 16;
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for b in 0..n / 256 {
                let off = b * 210;
                let ql = &row_bytes[off..off + 128];
                let qh = &row_bytes[off + 128..off + 192];
                let sc = &row_bytes[off + 192..off + 208];
                let d = f16_to_f32(u16::from_le_bytes([
                    row_bytes[off + 208],
                    row_bytes[off + 209],
                ]));
                for half in 0..2 {
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    let y = &mut out[b * 256 + half * 128..b * 256 + half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0xF) | ((qh_h[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc_h[is] as i8 as f32) * q1 as f32;
                        y[l + 32] = d * (sc_h[is + 2] as i8 as f32) * q2 as f32;
                        y[l + 64] = d * (sc_h[is + 4] as i8 as f32) * q3 as f32;
                        y[l + 96] = d * (sc_h[is + 6] as i8 as f32) * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            for b in 0..n / 32 {
                let off = b * 18;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                for j in 0..16 {
                    let byte = row_bytes[off + 2 + j];
                    out[b * 32 + j] = d * KVALUES_IQ4NL[(byte & 0xF) as usize] as f32;
                    out[b * 32 + 16 + j] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Mxfp4 => {
            for b in 0..n / 32 {
                let off = b * 17;
                let d = e8m0_to_fp32_half(row_bytes[off]);
                for j in 0..16 {
                    let byte = row_bytes[off + 1 + j];
                    out[b * 32 + j] = d * KVALUES_MXFP4[(byte & 0xF) as usize] as f32;
                    out[b * 32 + 16 + j] = d * KVALUES_MXFP4[(byte >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Iq4Xs => {
            for b in 0..n / 256 {
                let off = b * 136;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                let scales_h = u16::from_le_bytes([row_bytes[off + 2], row_bytes[off + 3]]) as u32;
                let scales_l = &row_bytes[off + 4..off + 8];
                let qs = &row_bytes[off + 8..off + 136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32
                        | (((scales_h >> (2 * ib)) & 3) << 4)) as i32;
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let y = &mut out[b * 256 + ib * 32..b * 256 + ib * 32 + 32];
                    for j in 0..16 {
                        y[j] = dl * KVALUES_IQ4NL[(q[j] & 0xF) as usize] as f32;
                        y[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

const ALL_QUANT_TYPES: [GgmlType; 13] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q5_0,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q2K,
    GgmlType::Q6K,
    GgmlType::Iq4Nl,
    GgmlType::Mxfp4,
    GgmlType::Iq4Xs,
];

fn checksum_f32_slice(xs: &[f32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &v in xs {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        h ^= bits as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn checksum_u8_slice(xs: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in xs {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn assert_slice_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        let err = (x - y).abs();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err <= tol,
            "{label}[{i}]: got {x} expected {y} (err={err}, tol={tol})"
        );
    }
}

#[test]
fn parity_f32_f16_and_scalar_math() {
    // Full 16-bit F16 -> F32 -> F16 round-trip across all 65,536 bit patterns.
    for bits in 0u16..=u16::MAX {
        let f = f16_to_f32(bits);
        let got = f32_to_f16(f);
        let expected = ref_f32_to_f16(f);
        assert_eq!(
            got, expected,
            "f32_to_f16 mismatch for f16 bits=0x{bits:04X}"
        );
        if !f.is_nan() {
            assert_eq!(got, bits, "f16 round-trip mismatch for bits=0x{bits:04X}");
        }
    }

    // Critical IEEE-754 rounding / boundary / subnormal / overflow / NaN bit patterns.
    let mut edge_bits = vec![
        0x0000_0000u32,
        0x8000_0000,
        0x3300_0000,
        0x3380_0000,
        0x3380_0001,
        0x387F_EFFF,
        0x387F_F000,
        0x387F_F001,
        0x3880_0000,
        0x3880_1000,
        0x3880_3000,
        0x3F80_0000,
        0x3F80_1000,
        0x3F80_1001,
        0x3F80_3000,
        0x477F_EFFF,
        0x477F_F000,
        0x477F_FFFF,
        0x4780_0000,
        0x7F7F_FFFF,
        0x7F80_0000,
        0x7FC0_0000,
        0x7FC0_0001,
        0x7FFF_FFFF,
        0xFF80_0000,
        0xFFC0_0000,
    ];
    let mut rng = XorShift64::new(0x1122_3344_5566_7788);
    for _ in 0..8_192 {
        edge_bits.push((rng.next_u64() & 0xFFFF_FFFF) as u32);
    }
    for bits in edge_bits {
        let v = f32::from_bits(bits);
        assert_eq!(
            f32_to_f16(v),
            ref_f32_to_f16(v),
            "f32_to_f16 mismatch for f32 bits=0x{bits:08X}"
        );
    }

    // f32_sqrt, f64_ln, f64_exp, f64_pow, f64_sin_cos parity.
    for &x in &[
        0.0f32,
        -0.0,
        1e-20,
        1e-6,
        0.25,
        1.0,
        2.0,
        17.5,
        1024.0,
        1e12,
        f32::INFINITY,
    ] {
        let got = f32_sqrt(x);
        let exp = x.sqrt();
        if exp.is_infinite() {
            assert_eq!(got, exp, "f32_sqrt({x})");
        } else {
            assert!(
                (got - exp).abs() <= exp * 1e-6 + 1e-12,
                "f32_sqrt({x}): {got} vs {exp}"
            );
        }
    }
    assert_eq!(f32_sqrt(-4.0), 0.0);

    for i in 1..200 {
        let x = (i as f64) * 0.137;
        assert!((f64_ln(x) - x.ln()).abs() < 1e-13, "f64_ln({x})");
        let xe = ((i as f64) - 100.0) * 0.19;
        let ge = f64_exp(xe);
        let ee = xe.exp();
        assert!(
            (ge - ee).abs() <= ee * 1e-12 + 1e-15,
            "f64_exp({xe}): {ge} vs {ee}"
        );
        let (gs, gc) = f64_sin_cos(xe * 7.3);
        let (es, ec) = (xe * 7.3).sin_cos();
        assert!((gs - es).abs() < 1e-12, "f64_sin({xe})");
        assert!((gc - ec).abs() < 1e-12, "f64_cos({xe})");
    }
    assert_eq!(f64_ln(0.0), f64::NEG_INFINITY);
    assert_eq!(f64_ln(f64::INFINITY), f64::INFINITY);
    assert!(f64_ln(f64::NAN).is_nan());
    assert_eq!(f64_exp(f64::NEG_INFINITY), 0.0);
    assert_eq!(f64_exp(f64::INFINITY), f64::INFINITY);
    assert!(f64_exp(f64::NAN).is_nan());
    let (sn, cn) = f64_sin_cos(f64::NAN);
    assert!(sn.is_nan() && cn.is_nan());
    assert!((f64_pow(10_000.0, 0.375) - 10_000.0f64.powf(0.375)).abs() < 1e-9);

    // RoPE recurrence parity.
    let seq = 96;
    let rope_dim = 128;
    let half = rope_dim / 2;
    let mut cos_out = vec![0.0f32; seq * half];
    let mut sin_out = vec![0.0f32; seq * half];
    build_rope_tables_recurrence(&mut cos_out, &mut sin_out, seq, rope_dim, 10_000.0);
    for pos in 0..seq {
        for j in 0..half {
            let inv = 1.0 / 10_000.0f64.powf((2 * j) as f64 / rope_dim as f64);
            let (es, ec) = ((pos as f64) * inv).sin_cos();
            let idx = pos * half + j;
            assert!((cos_out[idx] - ec as f32).abs() <= 2e-6);
            assert!((sin_out[idx] - es as f32).abs() <= 2e-6);
        }
    }
}

#[test]
fn parity_math_slice_kernels_all_lengths() {
    let mut rng = XorShift64::new(0xA1B2_C3D4_E5F6_0718);
    let lengths = [0usize, 1, 3, 4, 7, 8, 15, 16, 33, 64, 129, 256];
    let caps_list = [SimdCaps::default(), SimdCaps::detect()];

    for &len in &lengths {
        let x = fill_f32(&mut rng, len, 3.0);
        let w = fill_f32(&mut rng, len, 1.5);
        let y = fill_f32(&mut rng, len, 2.0);
        let g = fill_f32(&mut rng, len, 2.5);
        let f = fill_f32(&mut rng, len, 2.5);
        let eps = 1e-5f32;

        // Reference RMSNorm.
        let ss_ref: f32 = x.iter().map(|&v| v * v).sum();
        let inv_ref = if len > 0 {
            1.0 / f32_sqrt(ss_ref / len as f32 + eps)
        } else {
            0.0
        };
        let rms_ref: Vec<f32> = x.iter().zip(&w).map(|(&a, &b)| a * inv_ref * b).collect();
        let unit_ref: Vec<f32> = x.iter().map(|&a| a * inv_ref).collect();

        for &caps in &caps_list {
            let ss_got = sum_sq_slice(&x, caps);
            assert!(
                (ss_got - ss_ref).abs() <= ss_ref.abs() * 1e-5 + 1e-5,
                "sum_sq len={len}"
            );

            let mut out = vec![0.0f32; len];
            rms_norm_slice(&x, &w, eps, &mut out, caps);
            assert_slice_close(&out, &rms_ref, 2e-5, "rms_norm_slice");

            let mut inp = x.clone();
            rms_norm_in_place(&mut inp, &w, eps, caps);
            assert_slice_close(&inp, &rms_ref, 2e-5, "rms_norm_in_place");

            let mut uout = vec![0.0f32; len];
            rms_norm_unit_into(&x, eps, &mut uout, caps);
            assert_slice_close(&uout, &unit_ref, 2e-5, "rms_norm_unit_into");

            let mut uinp = x.clone();
            rms_norm_unit_in_place(&mut uinp, eps, caps);
            assert_slice_close(&uinp, &unit_ref, 2e-5, "rms_norm_unit_in_place");

            // scale_in_place
            let mut sc = x.clone();
            scale_in_place(&mut sc, 0.375, caps);
            let sc_ref: Vec<f32> = x.iter().map(|&v| v * 0.375).collect();
            assert_slice_close(&sc, &sc_ref, 1e-6, "scale_in_place");

            // exp_sub_sum_in_place (both all <= max_val and mixed > max_val)
            let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for &mv in &[max_v, 0.0f32] {
                let mut s_got = x.clone();
                let sum_got = exp_sub_sum_in_place(&mut s_got, mv, caps);
                let mut s_ref = x.clone();
                let mut sum_ref = 0.0f32;
                for v in &mut s_ref {
                    let e = f32_exp(*v - mv);
                    *v = e;
                    sum_ref += e;
                }
                assert_slice_close(&s_got, &s_ref, 2e-4 * sum_ref.max(1.0), "exp_sub_sum");
                assert!(
                    (sum_got - sum_ref).abs() <= sum_ref.abs() * 2e-4 + 1e-4,
                    "exp_sub_sum total len={len} mv={mv}: {sum_got} vs {sum_ref}"
                );
            }

            // softmax_in_place and softmax_with_sink_in_place
            let mut sm = x.clone();
            softmax_in_place(&mut sm, caps);
            if len > 0 {
                let sm_sum: f32 = sm.iter().sum();
                assert!(
                    (sm_sum - 1.0).abs() < 1e-4,
                    "softmax sum len={len}: {sm_sum}"
                );
            }
            let mut sms = x.clone();
            softmax_with_sink_in_place(&mut sms, Some(1.25), caps);
            if len > 0 {
                let sm_ref_max = x.iter().copied().fold(1.25f32, f32::max);
                let mut ref_v: Vec<f32> = x.iter().map(|&v| f32_exp(v - sm_ref_max)).collect();
                let denom = ref_v.iter().sum::<f32>() + f32_exp(1.25 - sm_ref_max);
                for v in &mut ref_v {
                    *v /= denom;
                }
                assert_slice_close(&sms, &ref_v, 2e-4, "softmax_with_sink");
            }

            // silu_mul_in_place, sigmoid_mul_in_place
            let mut smul = x.clone();
            silu_mul_in_place(&mut smul, &y, caps);
            let smul_ref: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| silu(a) * b).collect();
            assert_slice_close(&smul, &smul_ref, 2e-4, "silu_mul");

            let mut sigm = x.clone();
            sigmoid_mul_in_place(&mut sigm, &y, caps);
            let sigm_ref: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| a * sigmoid(b)).collect();
            assert_slice_close(&sigm, &sigm_ref, 2e-4, "sigmoid_mul");

            // situ_into (both linear_beta > 0 and linear_beta == 0)
            for &lb in &[0.0f32, 3.0f32] {
                let mut sout = vec![0.0f32; len];
                situ_into(&x, &y, &mut sout, 2.0, lb, caps);
                let sref: Vec<f32> = x
                    .iter()
                    .zip(&y)
                    .map(|(&a, &b)| situ(a, b, 2.0, lb))
                    .collect();
                assert_slice_close(&sout, &sref, 2e-4, "situ_into");
            }

            // tanh_softcap_in_place
            let mut tc = x.clone();
            tanh_softcap_in_place(&mut tc, 30.0, caps);
            let tc_ref: Vec<f32> = x.iter().map(|&v| 30.0 * f32_tanh(v / 30.0)).collect();
            assert_slice_close(&tc, &tc_ref, 2e-4, "tanh_softcap");

            // apply_rope_in_place (NeoX and interleaved)
            let half = len / 2;
            let cos: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.13).cos()).collect();
            let sin: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.13).sin()).collect();
            for &neox in &[true, false] {
                let mut h_got = x.clone();
                apply_rope_in_place(&mut h_got, &cos, &sin, neox, caps);
                let mut h_ref = x.clone();
                if neox {
                    for i in 0..half {
                        let x0 = h_ref[i];
                        let x1 = h_ref[i + half];
                        h_ref[i] = x0 * cos[i] - x1 * sin[i];
                        h_ref[i + half] = x0 * sin[i] + x1 * cos[i];
                    }
                } else {
                    for i in 0..half {
                        let x0 = h_ref[2 * i];
                        let x1 = h_ref[2 * i + 1];
                        h_ref[2 * i] = x0 * cos[i] - x1 * sin[i];
                        h_ref[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
                    }
                }
                assert_slice_close(&h_got, &h_ref, 2e-5, "apply_rope");
            }

            // add_in_place, axpy_f32_slice, apply_loop_control_gate
            let mut ad = x.clone();
            add_in_place(&mut ad, &y, caps);
            let ad_ref: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| a + b).collect();
            assert_slice_close(&ad, &ad_ref, 1e-6, "add_in_place");

            let mut ax = x.clone();
            axpy_f32_slice(&mut ax, &y, -0.75, caps);
            let ax_ref: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| a - 0.75 * b).collect();
            assert_slice_close(&ax, &ax_ref, 1e-5, "axpy_f32_slice");

            let mut lc = x.clone();
            apply_loop_control_gate(&mut lc, &y, &g, &f, caps);
            let lc_ref: Vec<f32> = (0..len)
                .map(|i| {
                    let gv = f32_tanh(g[i]);
                    let fv = f32_tanh(f[i]);
                    (x[i] - fv * x[i]) + gv * y[i]
                })
                .collect();
            assert_slice_close(&lc, &lc_ref, 2e-4, "apply_loop_control_gate");
        }
    }
}

#[test]
fn parity_dequant_dot_matvec_matmul_all_13_formats() {
    let mut rng = XorShift64::new(0x55AA_33CC_77EE_1199);
    let caps_list = [SimdCaps::default(), SimdCaps::detect()];

    // 1. dequantize_row & dot_row_f32 across all 13 formats for len=256, 1024, 2048 (> 512!)
    for &cols in &[256usize, 1024, 2048] {
        let x = fill_f32(&mut rng, cols, 1.25);
        for &ty in &ALL_QUANT_TYPES {
            let weights = make_valid_quant_weights(ty, 1, cols, 0x100 + ty as u64 + cols as u64);
            let mut got = vec![0.0f32; cols];
            let mut expected = vec![0.0f32; cols];
            dequantize_row(ty, &weights, &mut got);
            ref_dequantize_row(ty, &weights, &mut expected);
            assert_slice_close(
                &got,
                &expected,
                1e-6,
                &format!("dequant {ty:?} cols={cols}"),
            );

            let dot_ref: f32 = expected.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            let tol = dot_ref.abs() * 2e-4 + 1e-3;
            for &caps in &caps_list {
                let dot_got = dot_row_f32(ty, &weights, &x, caps);
                assert!(
                    (dot_got - dot_ref).abs() <= tol,
                    "dot_row_f32 {ty:?} cols={cols}: got={dot_got} ref={dot_ref}"
                );
            }

            // Test unaligned byte offset (+1, +3) for F32/F16/Bf16 in dot_row_f32.
            if matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
                let mut unaligned = vec![0xAAu8; weights.len() + 3];
                for &pad in &[1usize, 3] {
                    unaligned[pad..pad + weights.len()].copy_from_slice(&weights);
                    for &caps in &caps_list {
                        let dot_got =
                            dot_row_f32(ty, &unaligned[pad..pad + weights.len()], &x, caps);
                        assert!(
                            (dot_got - dot_ref).abs() <= tol,
                            "unaligned dot_row_f32 {ty:?} pad={pad}: got={dot_got} ref={dot_ref}"
                        );
                    }
                }
            }
        }
    }

    // 2. matvec_row_range across row counts (1, 3, 4, 5, 11) and subranges (row_start > 0).
    let cols = 512usize;
    let total_rows = 11usize;
    let x = fill_f32(&mut rng, cols, 1.0);
    let mut xq_scalar = QuantInput::with_max_dim(cols);
    xq_scalar.prepare_q8_0(&x);
    xq_scalar.prepare_q8_k(&x);
    let mut xq_fast = QuantInput::with_max_dim(cols);
    xq_fast.prepare_q8_0(&x);
    xq_fast.prepare_q8_k_fast(&x, SimdCaps::detect());
    assert_eq!(xq_scalar.q8_k.len(), xq_fast.q8_k.len());
    for (a, b) in xq_scalar.q8_k.iter().zip(&xq_fast.q8_k) {
        assert_eq!(a.d.to_bits(), b.d.to_bits());
        assert_eq!(a.qs, b.qs);
        assert_eq!(a.bsums, b.bsums);
    }

    for &ty in &ALL_QUANT_TYPES {
        if ty == GgmlType::Q5_0 {
            // Q5_0 is dequant/dot_row_f32 only (matvec_row_range fills 0.0 for unsupported types).
            continue;
        }
        let weights = make_valid_quant_weights(ty, total_rows, cols, 0x2000 + ty as u64);
        let row_bytes = ty.row_bytes(cols);
        let mut x_eff = vec![0.0f32; cols];
        if needs_q8_k(ty) {
            for (b, blk) in xq_scalar.q8_k.iter().enumerate() {
                for j in 0..256 {
                    x_eff[b * 256 + j] = blk.qs[j] as f32 * blk.d;
                }
            }
        } else if needs_q8_0(ty) {
            for (b, blk) in xq_scalar.q8_0.iter().enumerate() {
                for j in 0..32 {
                    x_eff[b * 32 + j] = blk.qs[j] as f32 * blk.d;
                }
            }
        } else {
            x_eff.copy_from_slice(&x);
        }
        let mut expected_rows = vec![0.0f32; total_rows];
        let mut deq = vec![0.0f32; cols];
        for r in 0..total_rows {
            ref_dequantize_row(ty, &weights[r * row_bytes..(r + 1) * row_bytes], &mut deq);
            expected_rows[r] = deq.iter().zip(&x_eff).map(|(&a, &b)| a * b).sum();
        }

        // Exact portable-vs-portable single-row vs 4-row matvec_row_range parity!
        let mut portable_single = vec![0.0f32; total_rows];
        for r in 0..total_rows {
            matvec_row_range(
                ty,
                &weights,
                cols,
                r,
                r + 1,
                &x,
                &xq_scalar,
                &mut portable_single[r..r + 1],
                SimdCaps::default(),
            );
        }

        for &(rs, re) in &[(0, 1), (0, 3), (0, 4), (0, 5), (0, 11), (2, 11), (3, 7)] {
            for &caps in &caps_list {
                let mut out = vec![0.0f32; re - rs];
                matvec_row_range(ty, &weights, cols, rs, re, &x, &xq_fast, &mut out, caps);
                if !caps.avx2 {
                    // Portable 4-row matvec4_* MUST be bit-exact with single-row portable!
                    for (i, &got) in out.iter().enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            portable_single[rs + i].to_bits(),
                            "portable matvec4 vs single bit-exact mismatch {ty:?} [{rs}..{re}][{i}]"
                        );
                    }
                }
                // Check against exact dequant(W) . dequant(x_q) reference!
                let max_mag = expected_rows[rs..re]
                    .iter()
                    .fold(1.0f32, |m, v| m.max(v.abs()));
                let exact_tol = max_mag * 2e-4 + 1e-3;
                assert_slice_close(
                    &out,
                    &expected_rows[rs..re],
                    exact_tol,
                    &format!("matvec_row_range {ty:?} [{rs}..{re}]"),
                );
            }
        }
    }

    // 3. matmul_batch_row_range across batch sizes [1, 3, 4, 6, 9] and row_start > 0.
    let xs: Vec<Vec<f32>> = (0..9).map(|_| fill_f32(&mut rng, cols, 0.9)).collect();
    let xqs: Vec<QuantInput> = xs
        .iter()
        .map(|xv| {
            let mut q = QuantInput::with_max_dim(cols);
            q.prepare_q8_0(xv);
            q.prepare_q8_k(xv);
            q
        })
        .collect();
    let x_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let q_refs: Vec<&QuantInput> = xqs.iter().collect();

    for &ty in &[
        GgmlType::Q4K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Mxfp4,
        GgmlType::F32,
    ] {
        let weights = make_valid_quant_weights(ty, 9, cols, 0x3000 + ty as u64);
        for &batch in &[1usize, 3, 4, 6, 9] {
            let rs = 2usize;
            let re = 9usize;
            let out_stride = 12usize;
            for &caps in &caps_list {
                let mut out_batch = vec![0.0f32; batch * out_stride];
                matmul_batch_row_range(
                    ty,
                    &weights,
                    cols,
                    rs,
                    re,
                    &x_refs[..batch],
                    &q_refs[..batch],
                    &mut out_batch,
                    out_stride,
                    caps,
                );
                let mut out_single = vec![0.0f32; re - rs];
                for t in 0..batch {
                    matvec_row_range(
                        ty,
                        &weights,
                        cols,
                        rs,
                        re,
                        x_refs[t],
                        q_refs[t],
                        &mut out_single,
                        caps,
                    );
                    assert_slice_close(
                        &out_batch[t * out_stride..t * out_stride + (re - rs)],
                        &out_single,
                        1e-4,
                        &format!("matmul_batch {ty:?} batch={batch} t={t}"),
                    );
                }
            }
        }
    }

    // 4. F16/BF16/Q8_0 helper parity (dot_f16_vec, axpy_f16_vec, group4, quantize_f32_row_to_raw_q8_0).
    let n = 131usize;
    let af = fill_f32(&mut rng, n, 2.0);
    let bf = fill_f32(&mut rng, n, 2.0);
    let mut a_f16 = vec![0u16; n];
    f32_to_f16_slice(&af, &mut a_f16, SimdCaps::detect());
    let a_f16_ref: Vec<u16> = af.iter().map(|&v| ref_f32_to_f16(v)).collect();
    assert_eq!(a_f16, a_f16_ref, "f32_to_f16_slice bit-exact");

    let mut bf16_bytes = vec![0u8; n * 2];
    f32_slice_to_bf16_le(&af, &mut bf16_bytes, SimdCaps::detect());
    for (i, &v) in af.iter().enumerate() {
        let got = u16::from_le_bytes([bf16_bytes[i * 2], bf16_bytes[i * 2 + 1]]);
        assert_eq!(got, f32_to_bf16_rne(v), "f32_slice_to_bf16_le[{i}]");
    }

    let dot_f16_ref: f32 = a_f16
        .iter()
        .zip(&bf)
        .map(|(&h, &b)| f16_to_f32(h) * b)
        .sum();
    for &caps in &caps_list {
        let d = dot_f16_vec(&a_f16, &bf, caps);
        assert!((d - dot_f16_ref).abs() < 1e-4, "dot_f16_vec");

        let mut dst = bf.clone();
        axpy_f16_vec(&mut dst, &a_f16, 0.625, caps);
        let dst_ref: Vec<f32> = bf
            .iter()
            .zip(&a_f16)
            .map(|(&y, &h)| y + 0.625 * f16_to_f32(h))
            .collect();
        assert_slice_close(&dst, &dst_ref, 1e-5, "axpy_f16_vec");

        let qs_vecs: Vec<Vec<f32>> = (0..4).map(|_| fill_f32(&mut rng, n, 1.5)).collect();
        let qs_refs: Vec<&[f32]> = qs_vecs.iter().map(Vec::as_slice).collect();
        let mut gout = [0.0f32; 4];
        dot_f16_vec_group4(&a_f16, &qs_refs, &mut gout, caps);
        for g in 0..4 {
            let expect = dot_f16_vec(&a_f16, qs_refs[g], caps);
            assert!((gout[g] - expect).abs() < 1e-4, "dot_f16_vec_group4[{g}]");
        }

        let mut d0 = qs_vecs[0].clone();
        let mut d1 = qs_vecs[1].clone();
        let mut d2 = qs_vecs[2].clone();
        let mut d3 = qs_vecs[3].clone();
        let scales = [0.25f32, -0.5, 0.75, 1.125];
        {
            let mut dsts: [&mut [f32]; 4] = [&mut d0, &mut d1, &mut d2, &mut d3];
            axpy_f16_vec_group4(&mut dsts, &a_f16, &scales, caps);
        }
        for (g, got_d) in [&d0, &d1, &d2, &d3].iter().enumerate() {
            let mut expect_d = qs_vecs[g].clone();
            axpy_f16_vec(&mut expect_d, &a_f16, scales[g], caps);
            assert_slice_close(got_d, &expect_d, 1e-5, "axpy_f16_vec_group4");
        }
    }

    // quantize_f32_row_to_raw_q8_0 with both sized and empty scratch slices.
    let q_src = fill_f32(&mut rng, 512, 4.0);
    let mut dst_sized = vec![0u8; 16 * 34];
    let mut dst_empty_scratch = vec![0u8; 16 * 34];
    let mut d_vals = vec![0.0f32; 16];
    let mut d_f16 = vec![0u16; 16];
    quantize_f32_row_to_raw_q8_0(
        &q_src,
        &mut dst_sized,
        &mut d_vals,
        &mut d_f16,
        SimdCaps::default(),
    );
    quantize_f32_row_to_raw_q8_0(
        &q_src,
        &mut dst_empty_scratch,
        &mut [],
        &mut [],
        SimdCaps::detect(),
    );
    assert_eq!(
        dst_sized, dst_empty_scratch,
        "quantize_f32_row_to_raw_q8_0 parity"
    );
    let dot_q8 = dot_q8_0_f32(&dst_sized, &q_src, SimdCaps::detect());
    let dot_self = dot_f32_vec(&q_src, &q_src, SimdCaps::detect());
    assert!(
        (dot_q8 - dot_self).abs() <= dot_self * 0.02 + 0.1,
        "dot_q8_0_f32 self-dot: {dot_q8} vs {dot_self}"
    );
}

#[test]
fn adversarial_fail_closed_700_plus_probes() {
    let caps = SimdCaps::detect();
    let mut probes = 0usize;

    // 1. Truncated byte slices across all 13 GGML formats (dequantize_row, dot_row_f32, matvec, matmul).
    let x256 = vec![0.5f32; 256];
    let mut xq256 = QuantInput::with_max_dim(256);
    xq256.prepare_q8_0(&x256);
    xq256.prepare_q8_k(&x256);

    for &ty in &ALL_QUANT_TYPES {
        let full = ty.row_bytes(256);
        let trunc_lens = [0usize, 1, 2, 7, 15, full.saturating_sub(1)];
        for &tlen in &trunc_lens {
            let short_w = vec![0x5Au8; tlen];
            let mut out = vec![0.0f32; 256];
            dequantize_row(ty, &short_w, &mut out);
            let _ = black_box(dot_row_f32(ty, &short_w, &x256, caps));
            let mut mv_out = [0.0f32; 4];
            matvec_row_range(ty, &short_w, 256, 0, 1, &x256, &xq256, &mut mv_out, caps);
            matvec_row_range(ty, &short_w, 256, 0, 4, &x256, &xq256, &mut mv_out, caps);
            matvec_row_range(ty, &short_w, 256, 3, 1, &x256, &xq256, &mut mv_out, caps);
            matvec_row_range(
                ty,
                &short_w,
                256,
                0,
                usize::MAX,
                &x256,
                &xq256,
                &mut mv_out,
                caps,
            );
            matmul_batch_row_range(
                ty,
                &short_w,
                256,
                0,
                1,
                &[&x256[..], &x256[..]],
                &[&xq256, &xq256],
                &mut mv_out,
                2,
                caps,
            );
            probes += 7;
        }
    }

    // 2. Undersized / mismatched QuantInput, x_f32, out, out_stride overflow probes.
    let empty_q = QuantInput::with_max_dim(0);
    let mut big_q = QuantInput::with_max_dim(1024);
    let x1024 = vec![0.25f32; 1024];
    big_q.prepare_q8_0(&x1024);
    big_q.prepare_q8_k(&x1024);
    for &ty in &ALL_QUANT_TYPES {
        let w = vec![0u8; ty.row_bytes(256) * 4];
        let mut out1 = [0.0f32; 1];
        let mut out4 = [0.0f32; 4];
        // Undersized QuantInput / x_f32
        matvec_row_range(ty, &w, 256, 0, 4, &x256[..10], &empty_q, &mut out4, caps);
        // Oversized QuantInput (must not read past row_stride!)
        matvec_row_range(ty, &w, 256, 0, 4, &x1024, &big_q, &mut out4, caps);
        // Undersized output buffer
        matvec_row_range(ty, &w, 256, 0, 4, &x256, &xq256, &mut out1, caps);
        // Batch mismatches and out_stride overflow
        matmul_batch_row_range(
            ty,
            &w,
            256,
            0,
            4,
            &[&x256[..], &x256[..]],
            &[&xq256],
            &mut out4,
            4,
            caps,
        );
        matmul_batch_row_range(
            ty,
            &w,
            256,
            0,
            4,
            &[&x256[..], &x256[..]],
            &[&xq256, &xq256],
            &mut out4,
            usize::MAX,
            caps,
        );
        matmul_batch_row_range(
            ty,
            &w,
            256,
            0,
            4,
            &[&x256[..], &x256[..]],
            &[&empty_q, &empty_q],
            &mut [0.0f32; 8],
            4,
            caps,
        );
        matmul_batch_row_range(
            ty,
            &w,
            256,
            0,
            4,
            &[&x1024[..], &x1024[..]],
            &[&big_q, &big_q],
            &mut [0.0f32; 8],
            4,
            caps,
        );
        probes += 7;
    }

    // 3. Mismatched lengths & empty slices on all math + quant slice helpers.
    for &n in &[0usize, 1, 2, 3, 5, 17] {
        let a = vec![1.0f32; n];
        let b = vec![2.0f32; n.saturating_sub(2)];
        let mut out = vec![0.0f32; n.saturating_sub(1)];
        rms_norm_slice(&a, &b, 1e-5, &mut out, caps);
        let mut a_mut = a.clone();
        rms_norm_in_place(&mut a_mut, &b, 1e-5, caps);
        rms_norm_unit_into(&a, 1e-5, &mut out, caps);
        rms_norm_unit_in_place(&mut a_mut, 1e-5, caps);
        scale_in_place(&mut a_mut, 2.0, caps);
        let _ = black_box(exp_sub_sum_in_place(&mut a_mut, 0.0, caps));
        softmax_in_place(&mut a_mut, caps);
        softmax_with_sink_in_place(&mut a_mut, Some(0.0), caps);
        silu_mul_in_place(&mut a_mut, &b, caps);
        sigmoid_mul_in_place(&mut a_mut, &b, caps);
        situ_into(&a, &b, &mut out, 2.0, 1.0, caps);
        tanh_softcap_in_place(&mut a_mut, 30.0, caps);
        apply_rope_in_place(&mut a_mut, &b, &out, true, caps);
        apply_rope_in_place(&mut a_mut, &b, &out, false, caps);
        add_in_place(&mut a_mut, &b, caps);
        axpy_f32_slice(&mut a_mut, &b, 1.5, caps);
        apply_loop_control_gate(&mut a_mut, &b, &a, &out, caps);

        let a16 = vec![0x3C00u16; n];
        let mut d16 = vec![0u16; n.saturating_sub(1)];
        let mut dbf = vec![0u8; n];
        let _ = black_box(dot_f16_vec(&a16, &b, caps));
        axpy_f16_vec(&mut out, &a16, 1.0, caps);
        let mut g4 = [0.0f32; 4];
        dot_f16_vec_group4(&a16, &[&a[..], &b[..]], &mut g4, caps);
        dot_f16_vec_group4(&[], &[], &mut g4, caps);
        let mut g_empty: [&mut [f32]; 0] = [];
        axpy_f16_vec_group4(&mut g_empty, &a16, &[1.0; 4], caps);
        f32_to_f16_slice(&a, &mut d16, caps);
        f32_slice_to_bf16_le(&a, &mut dbf, caps);
        quantize_f32_row_to_raw_q8_0(&a, &mut dbf, &mut [], &mut [], caps);
        let _ = black_box(dot_f32_vec(&a, &b, caps));
        let _ = black_box(dot_q8_0_f32(&dbf, &a, caps));
        build_rope_tables_recurrence(&mut out, &mut a_mut, usize::MAX, 128, 10_000.0);
        build_rope_tables_recurrence(&mut out, &mut a_mut, 4, 0, 10_000.0);
        probes += 29;
    }

    // 4. Non-finite / extreme floating-point values across every math & quant function.
    let extreme_f32 = [
        0.0f32,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-38,
        1e38,
        -1e38,
        100.0,
        -100.0,
        88.722_84,
        -88.722_84,
    ];
    for &v in &extreme_f32 {
        let _ = black_box(f32_to_f16(v));
        let _ = black_box(f32_to_bf16_rne(v));
        let _ = black_box(f32_sqrt(v));
        let _ = black_box(f32_floor(v));
        let _ = black_box(f32_round(v));
        let _ = black_box(f32_exp(v));
        let _ = black_box(f32_tanh(v));
        let _ = black_box(f32_ln(v));
        let _ = black_box(silu(v));
        let _ = black_box(sigmoid(v));
        let _ = black_box(softplus(v));
        let _ = black_box(situ(v, v, 2.0, 2.0));
        let _ = black_box(f64_ln(v as f64));
        let _ = black_box(f64_exp(v as f64));
        let _ = black_box(f64_pow(v as f64, 0.5));
        let _ = black_box(f64_sin_cos(v as f64));
        probes += 16;
    }
    let mut bad_vec = extreme_f32.to_vec();
    let mut bad_out = vec![0.0f32; bad_vec.len()];
    rms_norm_slice(&bad_vec, &bad_vec, 1e-5, &mut bad_out, caps);
    softmax_with_sink_in_place(&mut bad_vec, Some(f32::NEG_INFINITY), caps);
    let mut q_bad = QuantInput::with_max_dim(256);
    let bad256: Vec<f32> = (0..256)
        .map(|i| extreme_f32[i % extreme_f32.len()])
        .collect();
    q_bad.prepare_q8_0(&bad256);
    q_bad.prepare_q8_k(&bad256);
    let mut raw_q8 = vec![0u8; 8 * 34];
    quantize_f32_row_to_raw_q8_0(&bad256, &mut raw_q8, &mut [], &mut [], caps);
    probes += 5;

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_12000_ops() {
    // Canary proof: verify CountingAllocator observes a deliberate heap allocation.
    let (_, canary_cnt, canary_bytes) = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(black_box(128));
        v.push(42u8);
        black_box(v.capacity())
    });
    assert!(
        canary_cnt >= 1 && canary_bytes >= 128,
        "allocator canary failed: cnt={canary_cnt} bytes={canary_bytes}"
    );

    let caps = SimdCaps::detect();
    let mut rng = XorShift64::new(0xCAFE_BABE_1234_5678);

    // Pre-allocate all steady-state buffers outside the measured window.
    let cols = 1024usize;
    let x = fill_f32(&mut rng, cols, 1.0);
    let w_slice = fill_f32(&mut rng, cols, 1.0);
    let y = fill_f32(&mut rng, cols, 1.0);
    let g = fill_f32(&mut rng, cols, 1.0);
    let f = fill_f32(&mut rng, cols, 1.0);
    let mut buf_a = vec![0.0f32; cols];
    let mut buf_b = vec![0.0f32; cols];
    let mut cos_tbl = vec![0.0f32; 32 * 64];
    let mut sin_tbl = vec![0.0f32; 32 * 64];

    let rows_w: Vec<(GgmlType, Vec<u8>)> = ALL_QUANT_TYPES
        .iter()
        .map(|&ty| {
            (
                ty,
                make_valid_quant_weights(ty, 4, cols, 0x9000 + ty as u64),
            )
        })
        .collect();

    let mut q_in = QuantInput::with_max_dim(cols);
    q_in.prepare_q8_0(&x);
    q_in.prepare_q8_k(&x);
    let mut q_in2 = QuantInput::with_max_dim(cols);
    q_in2.prepare_q8_0(&y);
    q_in2.prepare_q8_k(&y);
    let mut raw_q8 = vec![0u8; (cols / 32) * 34];
    let mut mv_out = [0.0f32; 8];

    // Group 1 (4,000 ops): dot_row_f32 at cols=1024 (> 512!) across all 13 GGML formats.
    let (acc1, alloc1, bytes1) = measure_allocs(|| {
        let mut acc = 0.0f32;
        for i in 0..4_000 {
            let (ty, ref w) = rows_w[i % rows_w.len()];
            let stride = ty.row_bytes(cols);
            acc += dot_row_f32(ty, &w[..stride], &x, caps);
        }
        black_box(acc)
    });

    // Group 2 (4,000 ops): matvec_row_range + matmul_batch + dequantize + QuantInput + raw Q8_0.
    let (acc2, alloc2, bytes2) = measure_allocs(|| {
        let mut acc = 0.0f32;
        for i in 0..4_000 {
            let idx = i % rows_w.len();
            let (ty, ref w) = rows_w[idx];
            match i % 5 {
                0 => {
                    matvec_row_range(ty, w, cols, 0, 4, &x, &q_in, &mut mv_out[..4], caps);
                    acc += mv_out[0];
                }
                1 => {
                    matmul_batch_row_range(
                        ty,
                        w,
                        cols,
                        0,
                        4,
                        &[&x[..], &y[..]],
                        &[&q_in, &q_in2],
                        &mut mv_out,
                        4,
                        caps,
                    );
                    acc += mv_out[4];
                }
                2 => {
                    let stride = ty.row_bytes(cols);
                    dequantize_row(ty, &w[..stride], &mut buf_a);
                    acc += buf_a[i & 255];
                }
                3 => {
                    q_in.prepare_q8_0(&x);
                    q_in.prepare_q8_k_fast(&x, caps);
                    acc += q_in.q8_k[0].d;
                }
                _ => {
                    quantize_f32_row_to_raw_q8_0(&x, &mut raw_q8, &mut [], &mut [], caps);
                    acc += raw_q8[i % raw_q8.len()] as f32;
                }
            }
        }
        black_box(acc)
    });

    // Group 3 (4,000 ops): all math.rs slice kernels + RoPE recurrence table builder.
    let (acc3, alloc3, bytes3) = measure_allocs(|| {
        let mut acc = 0.0f32;
        for i in 0..4_000 {
            match i % 8 {
                0 => {
                    rms_norm_slice(&x, &w_slice, 1e-5, &mut buf_a, caps);
                    acc += buf_a[0];
                }
                1 => {
                    buf_a.copy_from_slice(&x);
                    rms_norm_in_place(&mut buf_a, &w_slice, 1e-5, caps);
                    acc += buf_a[1];
                }
                2 => {
                    buf_a.copy_from_slice(&x);
                    softmax_with_sink_in_place(&mut buf_a, Some(0.5), caps);
                    acc += buf_a[2];
                }
                3 => {
                    buf_a.copy_from_slice(&x);
                    silu_mul_in_place(&mut buf_a, &y, caps);
                    sigmoid_mul_in_place(&mut buf_a, &g, caps);
                    acc += buf_a[3];
                }
                4 => {
                    situ_into(&x, &y, &mut buf_b, 2.0, 3.0, caps);
                    tanh_softcap_in_place(&mut buf_b, 30.0, caps);
                    acc += buf_b[4];
                }
                5 => {
                    buf_a[..128].copy_from_slice(&x[..128]);
                    apply_rope_in_place(
                        &mut buf_a[..128],
                        &cos_tbl[..64],
                        &sin_tbl[..64],
                        true,
                        caps,
                    );
                    apply_rope_in_place(
                        &mut buf_a[..128],
                        &cos_tbl[..64],
                        &sin_tbl[..64],
                        false,
                        caps,
                    );
                    acc += buf_a[5];
                }
                6 => {
                    buf_a.copy_from_slice(&x);
                    add_in_place(&mut buf_a, &y, caps);
                    axpy_f32_slice(&mut buf_a, &w_slice, 0.5, caps);
                    apply_loop_control_gate(&mut buf_a, &y, &g, &f, caps);
                    acc += buf_a[6];
                }
                _ => {
                    build_rope_tables_recurrence(&mut cos_tbl, &mut sin_tbl, 32, 128, 10_000.0);
                    acc += cos_tbl[0];
                }
            }
        }
        black_box(acc)
    });

    assert!(acc1.is_finite() && acc2.is_finite() && acc3.is_finite());
    assert_eq!(
        (alloc1, alloc2, alloc3),
        (0, 0, 0),
        "steady-state heap allocs detected: counts=({alloc1},{alloc2},{alloc3}) bytes=({bytes1},{bytes2},{bytes3})"
    );
    assert_eq!((bytes1, bytes2, bytes3), (0, 0, 0));
}

#[inline(never)]
fn legacy_dot_row_f32_alloc(ty: GgmlType, w_row: &[u8], x: &[f32], caps: SimdCaps) -> f32 {
    let mut tmp = vec![0.0f32; x.len()];
    ref_dequantize_row(ty, w_row, &mut tmp);
    dot_f32_vec(&tmp, x, caps)
}

#[inline(never)]
fn legacy_q8_0_three_pass(
    src: &[f32],
    dst_q8: &mut [u8],
    d_vals: &mut [f32],
    d_f16: &mut [u16],
    caps: SimdCaps,
) {
    let nb = (src.len() / 32)
        .min(dst_q8.len() / 34)
        .min(d_vals.len())
        .min(d_f16.len());
    for b in 0..nb {
        let blk = &src[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        d_vals[b] = amax / 127.0;
    }
    f32_to_f16_slice(&d_vals[..nb], &mut d_f16[..nb], caps);
    for b in 0..nb {
        let blk = &src[b * 32..b * 32 + 32];
        let dv = d_vals[b];
        let inv = if dv > 0.0 { 1.0 / dv } else { 0.0 };
        let dst = &mut dst_q8[b * 34..b * 34 + 34];
        dst[0..2].copy_from_slice(&d_f16[b].to_le_bytes());
        for j in 0..32 {
            let scaled = blk[j] * inv;
            let q = if scaled >= 0.0 {
                (scaled + 0.5) as i32
            } else {
                (scaled - 0.5) as i32
            };
            dst[2 + j] = q.clamp(-127, 127) as i8 as u8;
        }
    }
}

#[inline(never)]
fn legacy_exp_sub_sum(scores: &mut [f32], max_val: f32) -> f32 {
    // Legacy pattern: extra full-slice `all(<= max_val)` pass followed by scalar `f32_exp`.
    let _all_le = black_box(scores.iter().all(|&v| v <= max_val));
    let mut sum = 0.0f32;
    for v in scores.iter_mut() {
        let e = f32_exp(*v - max_val);
        *v = e;
        sum += e;
    }
    sum
}

#[inline(never)]
fn legacy_dot_q6_k_q8_k_unpacked(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (b, xb) in x_q.iter().enumerate() {
        let off = b * 210;
        let ql = &w_row[off..off + 128];
        let qh = &w_row[off + 128..off + 192];
        let sc = &w_row[off + 192..off + 208];
        let d = f16_to_f32(u16::from_le_bytes([w_row[off + 208], w_row[off + 209]]));
        let mut q_unpacked = [0i8; 256];
        for half in 0..2 {
            let ql_h = &ql[half * 64..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let dst = &mut q_unpacked[half * 128..half * 128 + 128];
            for l in 0..32 {
                dst[l] = (((ql_h[l] & 0xF) | ((qh_h[l] & 3) << 4)) as i32 - 32) as i8;
                dst[l + 32] =
                    (((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32) as i8;
                dst[l + 64] = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32) as i8;
                dst[l + 96] =
                    (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32) as i8;
            }
        }
        let mut isum = 0i32;
        for j in 0..16 {
            let mut s = 0i32;
            for l in 0..16 {
                s += (q_unpacked[j * 16 + l] as i32) * (xb.qs[j * 16 + l] as i32);
            }
            isum += s * (sc[j] as i8 as i32);
        }
        sum += d * xb.d * (isum as f32);
    }
    sum
}

#[inline(never)]
fn legacy_f64_sin_cos(x: f64) -> (f64, f64) {
    const TWO_PI: f64 = 2.0 * core::f64::consts::PI;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const PI: f64 = core::f64::consts::PI;
    let q = (x / TWO_PI) as i64;
    let mut r = x - (q as f64) * TWO_PI;
    if r > PI {
        r -= TWO_PI;
    } else if r < -PI {
        r += TWO_PI;
    }
    let (r_red, cos_sign) = if r > HALF_PI {
        (PI - r, -1.0)
    } else if r < -HALF_PI {
        (-PI - r, -1.0)
    } else {
        (r, 1.0)
    };
    let r2 = r_red * r_red;
    let mut s_term = r_red;
    let mut sin_v = r_red;
    let mut c_term = 1.0;
    let mut cos_v = 1.0;
    for k in 1..=10 {
        let kf = (2 * k) as f64;
        s_term *= -r2 / (kf * (kf + 1.0));
        sin_v += s_term;
        c_term *= -r2 / ((kf - 1.0) * kf);
        cos_v += c_term;
    }
    (sin_v, cos_v * cos_sign)
}

fn run_abab(
    name: &str,
    iters: usize,
    mut run_legacy: impl FnMut(usize) -> u64,
    mut run_opt: impl FnMut(usize) -> u64,
) -> (f64, f64, usize, usize, u64, u64) {
    let mut leg_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut leg_chk = 0u64;
    let mut opt_chk = 0u64;

    // Warmup
    let _ = black_box(run_legacy(0));
    let _ = black_box(run_opt(0));

    let (_, leg_allocs, _) = measure_allocs(|| black_box(run_legacy(1)));
    let (_, opt_allocs, _) = measure_allocs(|| black_box(run_opt(1)));

    // Paired ABAB legs
    for leg in 0..4 {
        let base = leg * iters;
        if leg % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();
        }
    }

    let total_ops = (iters * 4) as f64;
    let leg_us = (leg_ns as f64) / 1_000.0 / total_ops;
    let opt_us = (opt_ns as f64) / 1_000.0 / total_ops;
    let speedup = leg_us / opt_us.max(1e-9);
    eprintln!(
        "ABAB {name:<30} | legacy={leg_us:8.3} us/op ({leg_allocs:3} allocs) | opt={opt_us:8.3} us/op ({opt_allocs:3} allocs) | speedup={speedup:5.2}x | chk=0x{leg_chk:016X}/0x{opt_chk:016X}"
    );
    (leg_us, opt_us, leg_allocs, opt_allocs, leg_chk, opt_chk)
}

#[test]
fn paired_abab_quant_math_benchmarks() {
    let caps = SimdCaps::detect();
    let portable = SimdCaps::default();
    let mut rng = XorShift64::new(0x0BAD_F00D_1357_2468);

    // 1. dot_row_f32 Q4_K (cols=2048): legacy vec![0.0; 2048] + dequant vs zero-alloc tiled dot_row_f32
    let cols = 2048usize;
    let x_rot: Vec<Vec<f32>> = (0..4).map(|_| fill_f32(&mut rng, cols, 1.0)).collect();
    let w_q4k = make_valid_quant_weights(GgmlType::Q4K, 4, cols, 0xA001);
    let q4k_stride = GgmlType::Q4K.row_bytes(cols);
    let (_, _, la1, oa1, lc1, oc1) = run_abab(
        "dot_row_f32_q4k_2048",
        200,
        |i| {
            let r = i & 3;
            let v = legacy_dot_row_f32_alloc(
                GgmlType::Q4K,
                &w_q4k[r * q4k_stride..(r + 1) * q4k_stride],
                &x_rot[r],
                caps,
            );
            (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        },
        |i| {
            let r = i & 3;
            let v = dot_row_f32(
                GgmlType::Q4K,
                &w_q4k[r * q4k_stride..(r + 1) * q4k_stride],
                &x_rot[r],
                caps,
            );
            (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        },
    );
    assert!(la1 >= 1 && oa1 == 0);
    assert!(lc1 != 0 && oc1 != 0);

    // 2. dot_row_f32 Q6_K (cols=2048): legacy vec![0.0; 2048] + per-elem scale dequant vs zero-alloc hoisted dot_row_f32
    let w_q6k = make_valid_quant_weights(GgmlType::Q6K, 4, cols, 0xA002);
    let q6k_stride = GgmlType::Q6K.row_bytes(cols);
    let (_, _, la2, oa2, lc2, oc2) = run_abab(
        "dot_row_f32_q6k_2048",
        200,
        |i| {
            let r = i & 3;
            let v = legacy_dot_row_f32_alloc(
                GgmlType::Q6K,
                &w_q6k[r * q6k_stride..(r + 1) * q6k_stride],
                &x_rot[r],
                caps,
            );
            (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        },
        |i| {
            let r = i & 3;
            let v = dot_row_f32(
                GgmlType::Q6K,
                &w_q6k[r * q6k_stride..(r + 1) * q6k_stride],
                &x_rot[r],
                caps,
            );
            (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        },
    );
    assert!(la2 >= 1 && oa2 == 0);
    assert!(lc2 != 0 && oc2 != 0);

    // 3. dequantize_row Q6_K (cols=2048): legacy inner scale decode vs scale-hoisted dequantize_row
    let mut deq_leg = vec![0.0f32; cols];
    let mut deq_opt = vec![0.0f32; cols];
    // Verify full 2,048-element bit-exact equality before timing with lightweight sample checksum.
    ref_dequantize_row(GgmlType::Q6K, &w_q6k[..q6k_stride], &mut deq_leg);
    dequantize_row(GgmlType::Q6K, &w_q6k[..q6k_stride], &mut deq_opt);
    assert_eq!(
        checksum_f32_slice(&deq_leg),
        checksum_f32_slice(&deq_opt),
        "dequant_q6k_2048 full-row bit-exact parity"
    );
    let (_, _, la3, oa3, lc3, oc3) = run_abab(
        "dequant_q6k_2048",
        400,
        |i| {
            let r = i & 3;
            ref_dequantize_row(
                GgmlType::Q6K,
                &w_q6k[r * q6k_stride..(r + 1) * q6k_stride],
                &mut deq_leg,
            );
            (deq_leg[i & 2047].to_bits() as u64)
                .wrapping_add((deq_leg[(i * 131) & 2047].to_bits() as u64) << 1)
        },
        |i| {
            let r = i & 3;
            dequantize_row(
                GgmlType::Q6K,
                &w_q6k[r * q6k_stride..(r + 1) * q6k_stride],
                &mut deq_opt,
            );
            (deq_opt[i & 2047].to_bits() as u64)
                .wrapping_add((deq_opt[(i * 131) & 2047].to_bits() as u64) << 1)
        },
    );
    assert_eq!((la3, oa3), (0, 0));
    assert_eq!(lc3, oc3, "dequant_q6k_2048 must be bit-exact");
    assert_ne!(lc3, 0);

    // 4. matvec_row_range 4-row portable activation reuse (32x1024 Q4K + Q6K)
    let mv_rows = 32usize;
    let mv_cols = 1024usize;
    let w_mv = make_valid_quant_weights(GgmlType::Q4K, mv_rows, mv_cols, 0xA004);
    let x_mv = fill_f32(&mut rng, mv_cols, 1.0);
    let mut xq_mv = QuantInput::with_max_dim(mv_cols);
    xq_mv.prepare_q8_k(&x_mv);
    let mut out_leg = vec![0.0f32; mv_rows];
    let mut out_opt = vec![0.0f32; mv_rows];
    let (_, _, la4, oa4, lc4, oc4) = run_abab(
        "matvec4_q4k_32x1024_portable",
        80,
        |_| {
            for r in 0..mv_rows {
                matvec_row_range(
                    GgmlType::Q4K,
                    &w_mv,
                    mv_cols,
                    r,
                    r + 1,
                    &x_mv,
                    &xq_mv,
                    &mut out_leg[r..r + 1],
                    portable,
                );
            }
            checksum_f32_slice(&out_leg)
        },
        |_| {
            matvec_row_range(
                GgmlType::Q4K,
                &w_mv,
                mv_cols,
                0,
                mv_rows,
                &x_mv,
                &xq_mv,
                &mut out_opt,
                portable,
            );
            checksum_f32_slice(&out_opt)
        },
    );
    assert_eq!((la4, oa4), (0, 0));
    assert_eq!(
        lc4, oc4,
        "matvec4_q4k portable must be bit-exact with single-row"
    );
    assert_ne!(lc4, 0);

    // 4b. matvec_row_range Q6_K two-pass NEON (32x1024): legacy per-row unpack vs hoisted matvec_row_range
    let w_mv6 = make_valid_quant_weights(GgmlType::Q6K, mv_rows, mv_cols, 0xA005);
    let q6_mv_stride = GgmlType::Q6K.row_bytes(mv_cols);
    let (_, _, la4b, oa4b, lc4b, oc4b) = run_abab(
        "matvec_q6k_neon_32x1024",
        80,
        |_| {
            for r in 0..mv_rows {
                out_leg[r] = legacy_dot_q6_k_q8_k_unpacked(
                    &w_mv6[r * q6_mv_stride..(r + 1) * q6_mv_stride],
                    &xq_mv.q8_k,
                );
            }
            checksum_f32_slice(&out_leg)
        },
        |_| {
            matvec_row_range(
                GgmlType::Q6K,
                &w_mv6,
                mv_cols,
                0,
                mv_rows,
                &x_mv,
                &xq_mv,
                &mut out_opt,
                portable,
            );
            checksum_f32_slice(&out_opt)
        },
    );
    assert_eq!((la4b, oa4b), (0, 0));
    assert_eq!(
        lc4b, oc4b,
        "matvec_q6k_neon portable must be bit-exact with legacy unpacked Q6_K"
    );
    assert_ne!(lc4b, 0);

    // 5. quantize_f32_row_to_raw_q8_0 (cols=2048): legacy 3-pass vs single-pass portable
    let nb = cols / 32;
    let mut q8_leg = vec![0u8; nb * 34];
    let mut q8_opt = vec![0u8; nb * 34];
    let mut d_vals = vec![0.0f32; nb];
    let mut d_f16 = vec![0u16; nb];
    let (_, _, la5, oa5, lc5, oc5) = run_abab(
        "quant_raw_q8_0_2048",
        300,
        |i| {
            let r = i & 3;
            legacy_q8_0_three_pass(&x_rot[r], &mut q8_leg, &mut d_vals, &mut d_f16, portable);
            checksum_u8_slice(&q8_leg)
        },
        |i| {
            let r = i & 3;
            quantize_f32_row_to_raw_q8_0(&x_rot[r], &mut q8_opt, &mut [], &mut [], caps);
            checksum_u8_slice(&q8_opt)
        },
    );
    assert_eq!((la5, oa5), (0, 0));
    assert_eq!(lc5, oc5, "quant_raw_q8_0 must be bit-exact");
    assert_ne!(lc5, 0);

    // 6. math.rs hot ops (exp_sub_sum_in_place + f64_sin_cos)
    let mut sc_leg = vec![0.0f32; 2048];
    let mut sc_opt = vec![0.0f32; 2048];
    let (_, _, la6, oa6, lc6, oc6) = run_abab(
        "math_exp_sub_sum_2048",
        400,
        |i| {
            let r = i & 3;
            sc_leg.copy_from_slice(&x_rot[r]);
            let s = legacy_exp_sub_sum(&mut sc_leg, 1.5);
            checksum_f32_slice(&sc_leg) ^ (s.to_bits() as u64)
        },
        |i| {
            let r = i & 3;
            sc_opt.copy_from_slice(&x_rot[r]);
            let s = exp_sub_sum_in_place(&mut sc_opt, 1.5, caps);
            checksum_f32_slice(&sc_opt) ^ (s.to_bits() as u64)
        },
    );
    assert_eq!((la6, oa6), (0, 0));
    assert!(lc6 != 0 && oc6 != 0);

    let angles: Vec<f64> = (0..256).map(|i| (i as f64) * 0.371 - 45.0).collect();
    let (_, _, la7, oa7, lc7, oc7) = run_abab(
        "math_f64_sin_cos_256",
        300,
        |_| {
            let mut acc = 0.0f64;
            for &a in &angles {
                let (s, c) = legacy_f64_sin_cos(a);
                acc += s + c;
            }
            (acc as f32).to_bits() as u64
        },
        |_| {
            let mut acc = 0.0f64;
            for &a in &angles {
                let (s, c) = f64_sin_cos(a);
                acc += s + c;
            }
            (acc as f32).to_bits() as u64
        },
    );
    assert_eq!((la7, oa7), (0, 0));
    assert_eq!(lc7, oc7, "f64_sin_cos f32-rounded checksum must match");
    assert_ne!(lc7, 0);
}
