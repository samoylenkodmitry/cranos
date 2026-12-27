use alloc::vec::Vec;

use crate::gguf::GgmlType;
use crate::math::{e8m0_to_fp32_half, f16_to_f32};

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Doubled OCP MXFP4 E2M1 table (matches `kvalues_mxfp4` in ggml).
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[derive(Clone, Copy, Debug, Default)]
pub struct SimdCaps {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx_vnni: bool,
}

impl SimdCaps {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{__cpuid, __cpuid_count};
            let max_leaf = __cpuid(0).eax;
            let leaf1 = __cpuid(1);
            let leaf7_0 = if max_leaf >= 7 {
                __cpuid_count(7, 0)
            } else {
                core::arch::x86_64::CpuidResult {
                    eax: 0,
                    ebx: 0,
                    ecx: 0,
                    edx: 0,
                }
            };
            let leaf7_1 = if max_leaf >= 7 && leaf7_0.eax >= 1 {
                __cpuid_count(7, 1)
            } else {
                core::arch::x86_64::CpuidResult {
                    eax: 0,
                    ebx: 0,
                    ecx: 0,
                    edx: 0,
                }
            };
            let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
            let xcr0_avx = if has_osxsave {
                let eax: u32;
                unsafe {
                    core::arch::asm!(
                        "xgetbv",
                        in("ecx") 0u32,
                        out("eax") eax,
                        out("edx") _,
                        options(nomem, nostack)
                    );
                }
                (eax & 0x6) == 0x6
            } else {
                false
            };
            Self {
                avx2: xcr0_avx && ((leaf7_0.ebx & (1 << 5)) != 0),
                fma: xcr0_avx && ((leaf1.ecx & (1 << 12)) != 0),
                f16c: xcr0_avx && ((leaf1.ecx & (1 << 29)) != 0),
                avx_vnni: xcr0_avx && ((leaf7_1.eax & (1 << 4)) != 0),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                avx2: false,
                fma: false,
                f16c: false,
                avx_vnni: false,
            }
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub qs: [i8; 32],
    pub d: f32,
    pub sum_q: i32,
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
    pub d: f32,
}

/// Pre-quantized input activation vector ready for fast quantized matvec.
pub struct QuantInput {
    pub f32_len: usize,
    pub q8_0: Vec<BlockQ8_0>,
    pub q8_k: Vec<BlockQ8K>,
}

impl QuantInput {
    pub fn with_max_dim(max_dim: usize) -> Self {
        Self::with_capacities(max_dim, max_dim)
    }

    /// Pre-allocates `q8_0` and `q8_k` buffers independently so models that only use one
    /// quantization family skip allocating unused block storage.
    pub fn with_capacities(q8_0_dim: usize, q8_k_dim: usize) -> Self {
        Self {
            f32_len: 0,
            q8_0: Vec::with_capacity(q8_0_dim.div_ceil(32)),
            q8_k: Vec::with_capacity(q8_k_dim.div_ceil(256)),
        }
    }

    pub fn prepare_q8_0(&mut self, x: &[f32]) {
        self.f32_len = x.len();
        let nb = x.len() / 32;
        self.q8_0.clear();
        self.q8_0.reserve(nb);
        for src in x.as_chunks::<32>().0 {
            let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for c in src.as_chunks::<4>().0 {
                let a0 = c[0].abs();
                let a1 = c[1].abs();
                let a2 = c[2].abs();
                let a3 = c[3].abs();
                if a0 > m0 {
                    m0 = a0;
                }
                if a1 > m1 {
                    m1 = a1;
                }
                if a2 > m2 {
                    m2 = a2;
                }
                if a3 > m3 {
                    m3 = a3;
                }
            }
            let amax = m0.max(m1).max(m2.max(m3));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0i8; 32];
            let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
            for (dst4, src4) in qs
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                let q0 = round_f32_to_i8_q8(src4[0] * id);
                let q1 = round_f32_to_i8_q8(src4[1] * id);
                let q2 = round_f32_to_i8_q8(src4[2] * id);
                let q3 = round_f32_to_i8_q8(src4[3] * id);
                dst4[0] = q0;
                dst4[1] = q1;
                dst4[2] = q2;
                dst4[3] = q3;
                s0 += q0 as i32;
                s1 += q1 as i32;
                s2 += q2 as i32;
                s3 += q3 as i32;
            }
            let sum_q = (s0 + s1) + (s2 + s3);
            self.q8_0.push(BlockQ8_0 { d, qs, sum_q });
        }
    }

    /// Quantizes `x` into `Q8_K` blocks using AVX2 when available (bit-exact with `prepare_q8_k`).
    pub fn prepare_q8_k_fast(&mut self, x: &[f32], caps: SimdCaps) {
        #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
        if caps.avx2 {
            unsafe { simd_x86::prepare_q8_k_avx2(self, x) };
            return;
        }
        let _ = caps;
        self.prepare_q8_k(x);
    }

    pub fn prepare_q8_k(&mut self, x: &[f32]) {
        self.f32_len = x.len();
        let nb = x.len() / 256;
        self.q8_k.clear();
        self.q8_k.reserve(nb);
        for src in x.as_chunks::<256>().0 {
            let mut max_v = 0.0f32;
            let mut amax = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                    max_v = v;
                }
            }
            if amax == 0.0 {
                self.q8_k.push(BlockQ8K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16],
                });
                continue;
            }
            let iscale = -127.0 / max_v;
            let d = 1.0 / iscale;
            let mut qs = [0i8; 256];
            let mut bsums = [0i16; 16];
            for ((dst16, src16), bsum) in qs
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<16>().0)
                .zip(bsums.iter_mut())
            {
                let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
                for (d4, s4) in dst16
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src16.as_chunks::<4>().0)
                {
                    let q0 = round_f32_to_i8_q8(s4[0] * iscale);
                    let q1 = round_f32_to_i8_q8(s4[1] * iscale);
                    let q2 = round_f32_to_i8_q8(s4[2] * iscale);
                    let q3 = round_f32_to_i8_q8(s4[3] * iscale);
                    d4[0] = q0;
                    d4[1] = q1;
                    d4[2] = q2;
                    d4[3] = q3;
                    s0 += q0 as i32;
                    s1 += q1 as i32;
                    s2 += q2 as i32;
                    s3 += q3 as i32;
                }
                *bsum = ((s0 + s1) + (s2 + s3)) as i16;
            }
            self.q8_k.push(BlockQ8K { d, qs, bsums });
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(always)]
fn unpack_q6_k_block(blk: &[u8; 210], dst: &mut [i8; 256]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    for half in 0..2 {
        let ql_h = &ql[half * 64..half * 64 + 64];
        let qh_h = &qh[half * 32..half * 32 + 32];
        let dst_h = &mut dst[half * 128..half * 128 + 128];
        for l in 0..32 {
            let hb = qh_h[l];
            let a = ql_h[l];
            let b = ql_h[l + 32];
            dst_h[l] = (((a & 0xF) | ((hb & 3) << 4)) as i32 - 32) as i8;
            dst_h[l + 32] = (((b & 0xF) | (((hb >> 2) & 3) << 4)) as i32 - 32) as i8;
            dst_h[l + 64] = (((a >> 4) | (((hb >> 4) & 3) << 4)) as i32 - 32) as i8;
            dst_h[l + 96] = (((b >> 4) | (((hb >> 6) & 3) << 4)) as i32 - 32) as i8;
        }
    }
}

/// Dequantizes a single row of `cols` elements from `row_bytes` into `out`.
pub fn dequantize_row(ty: GgmlType, row_bytes: &[u8], out: &mut [f32]) {
    let cols = out.len();
    if cols == 0 {
        return;
    }
    if row_bytes.len() < ty.row_bytes(cols) {
        out.fill(0.0);
        return;
    }
    match ty {
        GgmlType::F32 => {
            for (dst, src) in out.iter_mut().zip(row_bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*src);
            }
        }
        GgmlType::F16 => {
            for (dst, src) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*src));
            }
        }
        GgmlType::Bf16 => {
            for (dst, src) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0) {
                *dst = f32::from_bits((u16::from_le_bytes(*src) as u32) << 16);
            }
        }
        GgmlType::Q8_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (o, &q) in dst.iter_mut().zip(&blk[2..34]) {
                    *o = d * (q as i8 as f32);
                }
            }
        }
        GgmlType::Q4_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let (d_lo, d_hi) = dst.split_at_mut(16);
                for ((o0, o1), &byte) in d_lo.iter_mut().zip(d_hi.iter_mut()).zip(&blk[2..18]) {
                    *o0 = d * ((byte & 0xF) as i32 - 8) as f32;
                    *o1 = d * ((byte >> 4) as i32 - 8) as f32;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<22>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let (d_lo, d_hi) = dst.split_at_mut(16);
                for (j, ((o0, o1), &byte)) in d_lo
                    .iter_mut()
                    .zip(d_hi.iter_mut())
                    .zip(&blk[6..22])
                    .enumerate()
                {
                    let xh_0 = ((qh >> j) << 4) & 0x10;
                    let xh_1 = (qh >> (j + 12)) & 0x10;
                    let b = byte as u32;
                    *o0 = d * (((b & 0x0F) | xh_0) as i32 - 16) as f32;
                    *o1 = d * (((b >> 4) | xh_1) as i32 - 16) as f32;
                }
            }
        }
        GgmlType::Q4K => {
            for (blk, dst) in row_bytes
                .as_chunks::<144>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                for (j, (q_slice, d64)) in blk[16..144]
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<64>().0)
                    .enumerate()
                {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let (d_lo, d_hi) = d64.split_at_mut(32);
                    for ((o0, o1), &q) in d_lo.iter_mut().zip(d_hi.iter_mut()).zip(q_slice) {
                        *o0 = d1 * (q & 0xF) as f32 - min1;
                        *o1 = d2 * (q >> 4) as f32 - min2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (blk, dst) in row_bytes
                .as_chunks::<176>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for (j, (q_slice, d64)) in blk[48..176]
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<64>().0)
                    .enumerate()
                {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let (d_lo, d_hi) = d64.split_at_mut(32);
                    for (((o0, o1), &q), &hb) in
                        d_lo.iter_mut().zip(d_hi.iter_mut()).zip(q_slice).zip(qh)
                    {
                        let h1 = if (hb & u1) != 0 { 16 } else { 0 };
                        let h2 = if (hb & u2) != 0 { 16 } else { 0 };
                        *o0 = d1 * ((q & 0xF) + h1) as f32 - min1;
                        *o1 = d2 * ((q >> 4) + h2) as f32 - min2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q2K => {
            for (blk, dst) in row_bytes
                .as_chunks::<84>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let sc = &blk[0..16];
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let mut is = 0usize;
                for (qh, dst_half) in blk[16..80]
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<128>().0)
                {
                    let (qh0, qh1) = qh.split_at(16);
                    for (shift, d32) in (0..8).step_by(2).zip(dst_half.as_chunks_mut::<32>().0) {
                        let (d0, d1) = d32.split_at_mut(16);
                        let dl0 = d * (sc[is] & 0x0F) as f32;
                        let ml0 = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        for (o, &q) in d0.iter_mut().zip(qh0) {
                            *o = dl0 * ((q >> shift) & 3) as f32 - ml0;
                        }
                        let dl1 = d * (sc[is] & 0x0F) as f32;
                        let ml1 = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        for (o, &q) in d1.iter_mut().zip(qh1) {
                            *o = dl1 * ((q >> shift) & 3) as f32 - ml1;
                        }
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, dst) in row_bytes
                .as_chunks::<210>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for (((ql_h, qh_h), sc_h), dst_h) in ql
                    .as_chunks::<64>()
                    .0
                    .iter()
                    .zip(qh.as_chunks::<32>().0)
                    .zip(sc.as_chunks::<8>().0)
                    .zip(dst.as_chunks_mut::<128>().0)
                {
                    let (ql0, ql1) = ql_h.split_at(32);
                    let (d01, d23) = dst_h.split_at_mut(64);
                    let (d0, d1) = d01.split_at_mut(32);
                    let (d2, d3) = d23.split_at_mut(32);
                    // Hoist the 8 unique scales per half out of the 16-element inner loops.
                    for is in 0..2usize {
                        let off = is * 16;
                        let s0 = d * (sc_h[is] as i8 as f32);
                        let s1 = d * (sc_h[is + 2] as i8 as f32);
                        let s2 = d * (sc_h[is + 4] as i8 as f32);
                        let s3 = d * (sc_h[is + 6] as i8 as f32);
                        let o0 = &mut d0[off..off + 16];
                        let o1 = &mut d1[off..off + 16];
                        let o2 = &mut d2[off..off + 16];
                        let o3 = &mut d3[off..off + 16];
                        let l0 = &ql0[off..off + 16];
                        let l1 = &ql1[off..off + 16];
                        let h = &qh_h[off..off + 16];
                        for l in 0..16 {
                            let hb = h[l];
                            let a = l0[l];
                            let b = l1[l];
                            let q1 = ((a & 0xF) | ((hb & 3) << 4)) as i32 - 32;
                            let q2 = ((b & 0xF) | (((hb >> 2) & 3) << 4)) as i32 - 32;
                            let q3 = ((a >> 4) | (((hb >> 4) & 3) << 4)) as i32 - 32;
                            let q4 = ((b >> 4) | (((hb >> 6) & 3) << 4)) as i32 - 32;
                            o0[l] = s0 * (q1 as f32);
                            o1[l] = s1 * (q2 as f32);
                            o2[l] = s2 * (q3 as f32);
                            o3[l] = s3 * (q4 as f32);
                        }
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            for (blk, dst) in row_bytes
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let (d_lo, d_hi) = dst.split_at_mut(16);
                for ((o0, o1), &byte) in d_lo.iter_mut().zip(d_hi.iter_mut()).zip(&blk[2..18]) {
                    *o0 = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                    *o1 = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::Mxfp4 => {
            for (blk, dst) in row_bytes
                .as_chunks::<17>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = e8m0_to_fp32_half(blk[0]);
                let (d_lo, d_hi) = dst.split_at_mut(16);
                for ((o0, o1), &byte) in d_lo.iter_mut().zip(d_hi.iter_mut()).zip(&blk[1..17]) {
                    *o0 = d * (KVALUES_MXFP4[(byte & 0x0F) as usize] as f32);
                    *o1 = d * (KVALUES_MXFP4[(byte >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::Iq4Xs => {
            for (blk, dst) in row_bytes
                .as_chunks::<136>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                for (ib, (q_slice, d32)) in blk[8..136]
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<32>().0)
                    .enumerate()
                {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let (d_lo, d_hi) = d32.split_at_mut(16);
                    for ((o0, o1), &byte) in d_lo.iter_mut().zip(d_hi.iter_mut()).zip(q_slice) {
                        *o0 = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                        *o1 = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                    }
                }
            }
        }
        _ => {
            out.fill(0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar dot-product kernels (reference & portable auto-vectorizable fallback)
// ---------------------------------------------------------------------------

#[inline]
fn dot_q8_0_block_i32(qs: &[u8; 32], xqs: &[i8; 32]) -> i32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    for (qc, xc) in qs.as_chunks::<4>().0.iter().zip(xqs.as_chunks::<4>().0) {
        s0 += (qc[0] as i8 as i32) * (xc[0] as i32);
        s1 += (qc[1] as i8 as i32) * (xc[1] as i32);
        s2 += (qc[2] as i8 as i32) * (xc[2] as i32);
        s3 += (qc[3] as i8 as i32) * (xc[3] as i32);
    }
    (s0 + s1) + (s2 + s3)
}

fn dot_q8_0_q8_0_scalar(w_row: &[u8], x_q: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<34>().0.iter().zip(x_q) {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
        for (qc, xc) in blk[2..34]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(xb.qs.as_chunks::<4>().0)
        {
            s0 += (qc[0] as i8 as i32) * (xc[0] as i32);
            s1 += (qc[1] as i8 as i32) * (xc[1] as i32);
            s2 += (qc[2] as i8 as i32) * (xc[2] as i32);
            s3 += (qc[3] as i8 as i32) * (xc[3] as i32);
        }
        sum += (dw * xb.d) * (((s0 + s1) + (s2 + s3)) as f32);
    }
    sum
}

fn matvec4_q8_0_scalar(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], x_q: &[BlockQ8_0]) -> [f32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for ((((b0, b1), b2), b3), xb) in w0
        .as_chunks::<34>()
        .0
        .iter()
        .zip(w1.as_chunks::<34>().0)
        .zip(w2.as_chunks::<34>().0)
        .zip(w3.as_chunks::<34>().0)
        .zip(x_q)
    {
        let dx = xb.d;
        let q0: &[u8; 32] = b0[2..34].try_into().unwrap();
        let q1: &[u8; 32] = b1[2..34].try_into().unwrap();
        let q2: &[u8; 32] = b2[2..34].try_into().unwrap();
        let q3: &[u8; 32] = b3[2..34].try_into().unwrap();
        a0 += (f16_to_f32(u16::from_le_bytes([b0[0], b0[1]])) * dx)
            * (dot_q8_0_block_i32(q0, &xb.qs) as f32);
        a1 += (f16_to_f32(u16::from_le_bytes([b1[0], b1[1]])) * dx)
            * (dot_q8_0_block_i32(q1, &xb.qs) as f32);
        a2 += (f16_to_f32(u16::from_le_bytes([b2[0], b2[1]])) * dx)
            * (dot_q8_0_block_i32(q2, &xb.qs) as f32);
        a3 += (f16_to_f32(u16::from_le_bytes([b3[0], b3[1]])) * dx)
            * (dot_q8_0_block_i32(q3, &xb.qs) as f32);
    }
    [a0, a1, a2, a3]
}

fn dot_q4_0_q8_0_scalar(w_row: &[u8], x_q: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<18>().0.iter().zip(x_q) {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (x_lo, x_hi) = xb.qs.split_at(16);
        let mut isum = 0i32;
        for ((&byte, &xl), &xh) in blk[2..18].iter().zip(x_lo).zip(x_hi) {
            let lo = (byte & 0xF) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            isum += lo * (xl as i32) + hi * (xh as i32);
        }
        sum += (dw * xb.d) * (isum as f32);
    }
    sum
}

fn dot_q2_k_q8_k_scalar(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<84>().0.iter().zip(x_q) {
        let sc = &blk[0..16];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]])) * xb.d;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]])) * xb.d;

        let mut isum = 0i32;
        let mut min_sum = 0i32;
        let mut is = 0usize;
        let mut x_chunks = xb.qs.as_chunks::<16>().0.iter();
        for qh in blk[16..80].as_chunks::<32>().0 {
            let (qh0, qh1) = qh.split_at(16);
            for shift in (0..8).step_by(2) {
                let s0 = (sc[is] & 0x0F) as i32;
                let m0 = (sc[is] >> 4) as i32;
                min_sum += m0 * (xb.bsums[is] as i32);
                let x0 = x_chunks.next().unwrap();
                let mut acc0 = 0i32;
                for (&q, &xv) in qh0.iter().zip(x0) {
                    acc0 += ((q >> shift) & 3) as i32 * (xv as i32);
                }
                isum += s0 * acc0;
                is += 1;

                let s1 = (sc[is] & 0x0F) as i32;
                let m1 = (sc[is] >> 4) as i32;
                min_sum += m1 * (xb.bsums[is] as i32);
                let x1 = x_chunks.next().unwrap();
                let mut acc1 = 0i32;
                for (&q, &xv) in qh1.iter().zip(x1) {
                    acc1 += ((q >> shift) & 3) as i32 * (xv as i32);
                }
                isum += s1 * acc1;
                is += 1;
            }
        }
        sum += d * (isum as f32) - dmin * (min_sum as f32);
    }
    sum
}

#[inline]
fn dot_q4_k_block_scalar(blk: &[u8; 144], xb: &BlockQ8K) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * xb.d;
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * xb.d;
    let scales = &blk[4..16];

    let mut isum = 0i32;
    let mut min_sum = 0i32;
    for (j, (q_slice, x64)) in blk[16..144]
        .as_chunks::<32>()
        .0
        .iter()
        .zip(xb.qs.as_chunks::<64>().0)
        .enumerate()
    {
        let (sc1, m1) = get_scale_min_k4(2 * j, scales);
        let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
        min_sum += (m1 as i32) * (xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32);
        min_sum += (m2 as i32) * (xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32);

        let (x1, x2) = x64.split_at(32);
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        for ((&q, &a), &b) in q_slice.iter().zip(x1).zip(x2) {
            s1 += (q & 0xF) as i32 * (a as i32);
            s2 += (q >> 4) as i32 * (b as i32);
        }
        isum += (sc1 as i32) * s1 + (sc2 as i32) * s2;
    }
    d * (isum as f32) - dmin * (min_sum as f32)
}

fn dot_q4_k_q8_k_scalar(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<144>().0.iter().zip(x_q) {
        sum += dot_q4_k_block_scalar(blk, xb);
    }
    sum
}

fn matvec4_q4_k_scalar(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], x_q: &[BlockQ8K]) -> [f32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for ((((b0, b1), b2), b3), xb) in w0
        .as_chunks::<144>()
        .0
        .iter()
        .zip(w1.as_chunks::<144>().0)
        .zip(w2.as_chunks::<144>().0)
        .zip(w3.as_chunks::<144>().0)
        .zip(x_q)
    {
        a0 += dot_q4_k_block_scalar(b0, xb);
        a1 += dot_q4_k_block_scalar(b1, xb);
        a2 += dot_q4_k_block_scalar(b2, xb);
        a3 += dot_q4_k_block_scalar(b3, xb);
    }
    [a0, a1, a2, a3]
}

fn dot_q5_k_q8_k_scalar(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<176>().0.iter().zip(x_q) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * xb.d;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * xb.d;
        let scales = &blk[4..16];
        let qh = &blk[16..48];

        let mut isum = 0i32;
        let mut min_sum = 0i32;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for (j, (q_slice, x64)) in blk[48..176]
            .as_chunks::<32>()
            .0
            .iter()
            .zip(xb.qs.as_chunks::<64>().0)
            .enumerate()
        {
            let (sc1, m1) = get_scale_min_k4(2 * j, scales);
            let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
            min_sum += (m1 as i32) * (xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32);
            min_sum += (m2 as i32) * (xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32);

            let (x1, x2) = x64.split_at(32);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for (((&q, &hb), &a), &b) in q_slice.iter().zip(qh).zip(x1).zip(x2) {
                let h1 = if (hb & u1) != 0 { 16 } else { 0 };
                let h2 = if (hb & u2) != 0 { 16 } else { 0 };
                s1 += ((q & 0xF) + h1) as i32 * (a as i32);
                s2 += ((q >> 4) + h2) as i32 * (b as i32);
            }
            isum += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            u1 <<= 2;
            u2 <<= 2;
        }
        sum += d * (isum as f32) - dmin * (min_sum as f32);
    }
    sum
}

// Two-pass contiguous Q6_K x Q8_K block dot: pure 8-bit unpack into L1 stack followed by
// bounds-check-free 16-element contiguous i8*i8 dot loops so LLVM emits NEON sdot / SIMD.
#[inline]
fn dot_q6_k_block_scalar(blk: &[u8; 210], xb: &BlockQ8K) -> f32 {
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) * xb.d;
    let mut q_unpacked = [0i8; 256];
    unpack_q6_k_block(blk, &mut q_unpacked);

    let mut isum = 0i32;
    for j in 0..16 {
        let qg = &q_unpacked[j * 16..j * 16 + 16];
        let xg = &xb.qs[j * 16..j * 16 + 16];
        let mut sg = 0i32;
        for l in 0..16 {
            sg += (qg[l] as i32) * (xg[l] as i32);
        }
        isum += (sc[j] as i8 as i32) * sg;
    }
    d * (isum as f32)
}

fn dot_q6_k_q8_k_scalar(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<210>().0.iter().zip(x_q) {
        sum += dot_q6_k_block_scalar(blk, xb);
    }
    sum
}

fn dot_f32_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let len = x.len().min(w_row.len() / 4);
    let (wc, wr) = w_row[..len * 4].as_chunks::<16>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    for (w4, x4) in wc.iter().zip(xc) {
        s0 += f32::from_le_bytes([w4[0], w4[1], w4[2], w4[3]]) * x4[0];
        s1 += f32::from_le_bytes([w4[4], w4[5], w4[6], w4[7]]) * x4[1];
        s2 += f32::from_le_bytes([w4[8], w4[9], w4[10], w4[11]]) * x4[2];
        s3 += f32::from_le_bytes([w4[12], w4[13], w4[14], w4[15]]) * x4[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (w1, &xv) in wr.as_chunks::<4>().0.iter().zip(xr) {
        sum += f32::from_le_bytes(*w1) * xv;
    }
    sum
}

fn matvec4_f32_scalar(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], x: &[f32]) -> [f32; 4] {
    let len = x
        .len()
        .min(w0.len() / 4)
        .min(w1.len() / 4)
        .min(w2.len() / 4)
        .min(w3.len() / 4);
    let mut a0 = [0.0f32; 4];
    let mut a1 = [0.0f32; 4];
    let mut a2 = [0.0f32; 4];
    let mut a3 = [0.0f32; 4];
    let (c0, r0) = w0[..len * 4].as_chunks::<16>();
    let (c1, r1) = w1[..len * 4].as_chunks::<16>();
    let (c2, r2) = w2[..len * 4].as_chunks::<16>();
    let (c3, r3) = w3[..len * 4].as_chunks::<16>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    for ((((b0, b1), b2), b3), x4) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        for j in 0..4 {
            let o = j * 4;
            let xv = x4[j];
            a0[j] += f32::from_le_bytes([b0[o], b0[o + 1], b0[o + 2], b0[o + 3]]) * xv;
            a1[j] += f32::from_le_bytes([b1[o], b1[o + 1], b1[o + 2], b1[o + 3]]) * xv;
            a2[j] += f32::from_le_bytes([b2[o], b2[o + 1], b2[o + 2], b2[o + 3]]) * xv;
            a3[j] += f32::from_le_bytes([b3[o], b3[o + 1], b3[o + 2], b3[o + 3]]) * xv;
        }
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
    for ((((b0, b1), b2), b3), &xv) in r0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(r1.as_chunks::<4>().0)
        .zip(r2.as_chunks::<4>().0)
        .zip(r3.as_chunks::<4>().0)
        .zip(xr)
    {
        s0 += f32::from_le_bytes(*b0) * xv;
        s1 += f32::from_le_bytes(*b1) * xv;
        s2 += f32::from_le_bytes(*b2) * xv;
        s3 += f32::from_le_bytes(*b3) * xv;
    }
    [s0, s1, s2, s3]
}

fn dot_f16_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let len = x.len().min(w_row.len() / 2);
    let (wc, wr) = w_row[..len * 2].as_chunks::<8>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    for (w4, x4) in wc.iter().zip(xc) {
        s0 += f16_to_f32(u16::from_le_bytes([w4[0], w4[1]])) * x4[0];
        s1 += f16_to_f32(u16::from_le_bytes([w4[2], w4[3]])) * x4[1];
        s2 += f16_to_f32(u16::from_le_bytes([w4[4], w4[5]])) * x4[2];
        s3 += f16_to_f32(u16::from_le_bytes([w4[6], w4[7]])) * x4[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (w1, &xv) in wr.as_chunks::<2>().0.iter().zip(xr) {
        sum += f16_to_f32(u16::from_le_bytes(*w1)) * xv;
    }
    sum
}

#[inline]
fn dot_iq4_nl_block_scalar(blk: &[u8; 18], xb: &BlockQ8_0) -> f32 {
    let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let (x_lo, x_hi) = xb.qs.split_at(16);
    let mut isum = 0i32;
    for ((&byte, &xl), &xh) in blk[2..18].iter().zip(x_lo).zip(x_hi) {
        let q0 = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
        let q1 = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
        isum += q0 * (xl as i32) + q1 * (xh as i32);
    }
    (dw * xb.d) * (isum as f32)
}

fn dot_iq4_nl_q8_0_scalar(w_row: &[u8], x_q: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<18>().0.iter().zip(x_q) {
        sum += dot_iq4_nl_block_scalar(blk, xb);
    }
    sum
}

fn matvec4_iq4_nl_scalar(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    x_q: &[BlockQ8_0],
) -> [f32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for ((((b0, b1), b2), b3), xb) in w0
        .as_chunks::<18>()
        .0
        .iter()
        .zip(w1.as_chunks::<18>().0)
        .zip(w2.as_chunks::<18>().0)
        .zip(w3.as_chunks::<18>().0)
        .zip(x_q)
    {
        a0 += dot_iq4_nl_block_scalar(b0, xb);
        a1 += dot_iq4_nl_block_scalar(b1, xb);
        a2 += dot_iq4_nl_block_scalar(b2, xb);
        a3 += dot_iq4_nl_block_scalar(b3, xb);
    }
    [a0, a1, a2, a3]
}

#[inline]
fn dot_mxfp4_block_scalar(blk: &[u8; 17], xb: &BlockQ8_0) -> f32 {
    let dw = e8m0_to_fp32_half(blk[0]);
    let (x_lo, x_hi) = xb.qs.split_at(16);
    let mut isum = 0i32;
    for ((&byte, &xl), &xh) in blk[1..17].iter().zip(x_lo).zip(x_hi) {
        let q0 = KVALUES_MXFP4[(byte & 0x0F) as usize] as i32;
        let q1 = KVALUES_MXFP4[(byte >> 4) as usize] as i32;
        isum += q0 * (xl as i32) + q1 * (xh as i32);
    }
    (dw * xb.d) * (isum as f32)
}

fn dot_mxfp4_q8_0_scalar(w_row: &[u8], x_q: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<17>().0.iter().zip(x_q) {
        sum += dot_mxfp4_block_scalar(blk, xb);
    }
    sum
}

fn matvec4_mxfp4_scalar(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], x_q: &[BlockQ8_0]) -> [f32; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for ((((b0, b1), b2), b3), xb) in w0
        .as_chunks::<17>()
        .0
        .iter()
        .zip(w1.as_chunks::<17>().0)
        .zip(w2.as_chunks::<17>().0)
        .zip(w3.as_chunks::<17>().0)
        .zip(x_q)
    {
        a0 += dot_mxfp4_block_scalar(b0, xb);
        a1 += dot_mxfp4_block_scalar(b1, xb);
        a2 += dot_mxfp4_block_scalar(b2, xb);
        a3 += dot_mxfp4_block_scalar(b3, xb);
    }
    [a0, a1, a2, a3]
}

fn dot_iq4_xs_q8_k_scalar(w_row: &[u8], x_q: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.as_chunks::<136>().0.iter().zip(x_q) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * xb.d;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let mut bsum = 0i32;
        for (ib, (q_slice, x32)) in blk[8..136]
            .as_chunks::<16>()
            .0
            .iter()
            .zip(xb.qs.as_chunks::<32>().0)
            .enumerate()
        {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = ls - 32;
            let (x_lo, x_hi) = x32.split_at(16);
            let mut isum = 0i32;
            for ((&byte, &xl), &xh) in q_slice.iter().zip(x_lo).zip(x_hi) {
                let q0 = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
                let q1 = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                isum += q0 * (xl as i32) + q1 * (xh as i32);
            }
            bsum += dl * isum;
        }
        sum += d * (bsum as f32);
    }
    sum
}

fn dot_bf16_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let len = x.len().min(w_row.len() / 2);
    let (wc, wr) = w_row[..len * 2].as_chunks::<8>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    for (w4, x4) in wc.iter().zip(xc) {
        s0 += f32::from_bits((u16::from_le_bytes([w4[0], w4[1]]) as u32) << 16) * x4[0];
        s1 += f32::from_bits((u16::from_le_bytes([w4[2], w4[3]]) as u32) << 16) * x4[1];
        s2 += f32::from_bits((u16::from_le_bytes([w4[4], w4[5]]) as u32) << 16) * x4[2];
        s3 += f32::from_bits((u16::from_le_bytes([w4[6], w4[7]]) as u32) << 16) * x4[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (w1, &xv) in wr.as_chunks::<2>().0.iter().zip(xr) {
        sum += f32::from_bits((u16::from_le_bytes(*w1) as u32) << 16) * xv;
    }
    sum
}

// Unpacks one Q4_K row once across `2..=8` Q8_K activation vectors, cutting weight decode
// overhead and L1D load traffic proportionally to batch size on ARM64 and scalar targets.
fn dot_q4_k_batch_scalar(w_row: &[u8], x_qs: &[&[BlockQ8K]], out: &mut [f32]) {
    let batch = x_qs.len();
    out[..batch].fill(0.0);
    let nb = x_qs[0].len();
    for (b, blk) in w_row.as_chunks::<144>().0.iter().take(nb).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin_w = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];

        let mut sc = [0i32; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            let (s, m) = get_scale_min_k4(j, scales);
            sc[j] = s as i32;
            mn[j] = m as i32;
        }

        let mut q_lo = [[0u8; 32]; 4];
        let mut q_hi = [[0u8; 32]; 4];
        for (j, q_slice) in blk[16..144].as_chunks::<32>().0.iter().enumerate() {
            for l in 0..32 {
                q_lo[j][l] = q_slice[l] & 0x0F;
                q_hi[j][l] = q_slice[l] >> 4;
            }
        }

        for t in 0..batch {
            let xb = &x_qs[t][b];
            let mut isum = 0i32;
            let mut min_sum = 0i32;
            for (j, x64) in xb.qs.as_chunks::<64>().0.iter().enumerate() {
                min_sum += mn[2 * j] * (xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32)
                    + mn[2 * j + 1] * (xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32);
                let (x1, x2) = x64.split_at(32);
                let ql = &q_lo[j];
                let qh = &q_hi[j];
                let mut s1 = 0i32;
                let mut s2 = 0i32;
                for l in 0..32 {
                    s1 += (ql[l] as i32) * (x1[l] as i32);
                    s2 += (qh[l] as i32) * (x2[l] as i32);
                }
                isum += sc[2 * j] * s1 + sc[2 * j + 1] * s2;
            }
            out[t] += (dw * xb.d) * (isum as f32) - (dmin_w * xb.d) * (min_sum as f32);
        }
    }
}

// Unpacks one Q6_K row once across `2..=8` Q8_K activation vectors into contiguous 16-element
// signed blocks so LLVM auto-vectorizes the inner dot products cleanly across all tokens.
fn dot_q6_k_batch_scalar(w_row: &[u8], x_qs: &[&[BlockQ8K]], out: &mut [f32]) {
    let batch = x_qs.len();
    out[..batch].fill(0.0);
    let nb = x_qs[0].len();
    let mut q_unpacked = [0i8; 256];
    for (b, blk) in w_row.as_chunks::<210>().0.iter().take(nb).enumerate() {
        let sc = &blk[192..208];
        let dw = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

        let mut sc_i32 = [0i32; 16];
        for (dst, &s) in sc_i32.iter_mut().zip(sc) {
            *dst = s as i8 as i32;
        }
        unpack_q6_k_block(blk, &mut q_unpacked);

        for t in 0..batch {
            let xb = &x_qs[t][b];
            let mut isum = 0i32;
            for ((qg, xg), &s) in q_unpacked
                .as_chunks::<16>()
                .0
                .iter()
                .zip(xb.qs.as_chunks::<16>().0)
                .zip(&sc_i32)
            {
                let mut sg = 0i32;
                for l in 0..16 {
                    sg += (qg[l] as i32) * (xg[l] as i32);
                }
                isum += s * sg;
            }
            out[t] += (dw * xb.d) * (isum as f32);
        }
    }
}

#[inline]
fn dot_i8_32_scalar(q: &[i8; 32], x: &[i8; 32]) -> i32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    for (qc, xc) in q.as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0) {
        s0 += (qc[0] as i32) * (xc[0] as i32);
        s1 += (qc[1] as i32) * (xc[1] as i32);
        s2 += (qc[2] as i32) * (xc[2] as i32);
        s3 += (qc[3] as i32) * (xc[3] as i32);
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn dot_block32_batch_const<const BLK: usize, const N: usize, F>(
    w_row: &[u8],
    x_qs: &[&[BlockQ8_0]; N],
    out: &mut [f32; N],
    mut unpack: F,
) where
    F: FnMut(&[u8; BLK], &mut [i8; 32]) -> f32,
{
    let nb = x_qs[0].len();
    let mut acc = [0.0f32; N];
    let mut q_unpacked = [0i8; 32];
    for (b, blk) in w_row.as_chunks::<BLK>().0.iter().take(nb).enumerate() {
        let dw = unpack(blk, &mut q_unpacked);
        for t in 0..N {
            let xb = &x_qs[t][b];
            acc[t] += (dw * xb.d) * (dot_i8_32_scalar(&q_unpacked, &xb.qs) as f32);
        }
    }
    *out = acc;
}

#[inline]
fn dot_block32_batch_scalar<const BLK: usize, F>(
    w_row: &[u8],
    x_qs: &[&[BlockQ8_0]],
    out: &mut [f32],
    mut unpack: F,
) where
    F: FnMut(&[u8; BLK], &mut [i8; 32]) -> f32,
{
    let batch = x_qs.len();
    if let (Ok(xs), Ok(dst)) = (
        <&[&[BlockQ8_0]; 8]>::try_from(x_qs),
        <&mut [f32; 8]>::try_from(&mut out[..batch]),
    ) {
        dot_block32_batch_const::<BLK, 8, _>(w_row, xs, dst, unpack);
        return;
    }
    if let (Ok(xs), Ok(dst)) = (
        <&[&[BlockQ8_0]; 4]>::try_from(x_qs),
        <&mut [f32; 4]>::try_from(&mut out[..batch]),
    ) {
        dot_block32_batch_const::<BLK, 4, _>(w_row, xs, dst, unpack);
        return;
    }
    let nb = x_qs[0].len();
    let mut acc = [0.0f32; 8];
    let mut q_unpacked = [0i8; 32];
    for (b, blk) in w_row.as_chunks::<BLK>().0.iter().take(nb).enumerate() {
        let dw = unpack(blk, &mut q_unpacked);
        for (a, x_q) in acc[..batch].iter_mut().zip(x_qs) {
            let xb = &x_q[b];
            *a += (dw * xb.d) * (dot_i8_32_scalar(&q_unpacked, &xb.qs) as f32);
        }
    }
    out[..batch].copy_from_slice(&acc[..batch]);
}

// Reuses one Q8_0 row across `2..=8` Q8_0 activation vectors, cutting weight memory traffic
// and f16 scale decodes proportionally to batch size on ARM64 and portable targets.
fn dot_q8_0_batch_scalar(w_row: &[u8], x_qs: &[&[BlockQ8_0]], out: &mut [f32]) {
    dot_block32_batch_scalar::<34, _>(w_row, x_qs, out, |blk, q_unpacked| {
        for (dst, &src) in q_unpacked.iter_mut().zip(&blk[2..34]) {
            *dst = src as i8;
        }
        f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]))
    });
}

// Unpacks one IQ4_NL row once per 18-byte block into a contiguous 32-byte signed vector across
// `2..=8` Q8_0 activation vectors so LUT gathers run once and LLVM vectorizes the inner dot.
fn dot_iq4_nl_batch_scalar(w_row: &[u8], x_qs: &[&[BlockQ8_0]], out: &mut [f32]) {
    dot_block32_batch_scalar::<18, _>(w_row, x_qs, out, |blk, q_unpacked| {
        let (q_lo, q_hi) = q_unpacked.split_at_mut(16);
        for ((lo, hi), &byte) in q_lo.iter_mut().zip(q_hi.iter_mut()).zip(&blk[2..18]) {
            *lo = KVALUES_IQ4NL[(byte & 0x0F) as usize];
            *hi = KVALUES_IQ4NL[(byte >> 4) as usize];
        }
        f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]))
    });
}

// Unpacks one MXFP4 row once per 17-byte block into a contiguous 32-byte signed vector across
// `2..=8` Q8_0 activation vectors so E8M0 scale + LUT decode run once per block.
fn dot_mxfp4_batch_scalar(w_row: &[u8], x_qs: &[&[BlockQ8_0]], out: &mut [f32]) {
    dot_block32_batch_scalar::<17, _>(w_row, x_qs, out, |blk, q_unpacked| {
        let (q_lo, q_hi) = q_unpacked.split_at_mut(16);
        for ((lo, hi), &byte) in q_lo.iter_mut().zip(q_hi.iter_mut()).zip(&blk[1..17]) {
            *lo = KVALUES_MXFP4[(byte & 0x0F) as usize];
            *hi = KVALUES_MXFP4[(byte >> 4) as usize];
        }
        e8m0_to_fp32_half(blk[0])
    });
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA + F16C + AVX-VNNI SIMD Kernels
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", feature = "avx2"))]
#[allow(unsafe_op_in_unsafe_fn)]
mod simd_x86 {
    use core::arch::x86_64::*;

    use super::{
        BlockQ8_0, BlockQ8K, KVALUES_IQ4NL, KVALUES_MXFP4, QuantInput, e8m0_to_fp32_half,
        get_scale_min_k4,
    };

    // Bit-exact AVX2 Q8_K activation quantizer matching scalar `prepare_q8_k` round-half-away-from-zero.
    #[target_feature(enable = "avx2")]
    pub unsafe fn prepare_q8_k_avx2(out: &mut QuantInput, x: &[f32]) {
        out.f32_len = x.len();
        let nb = x.len() / 256;
        out.q8_k.clear();
        let v_half = _mm256_set1_ps(0.5);
        let v_sign = _mm256_set1_ps(-0.0);
        let v_min = _mm256_set1_epi32(-127);
        let v_max = _mm256_set1_epi32(127);

        for b in 0..nb {
            let src = &x[b * 256..b * 256 + 256];
            let mut max_v = 0.0f32;
            let mut amax = 0.0f32;
            for &v in src {
                let a = if v < 0.0 { -v } else { v };
                if a > amax {
                    amax = a;
                    max_v = v;
                }
            }
            if amax == 0.0 {
                out.q8_k.push(BlockQ8K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16],
                });
                continue;
            }
            let iscale = -127.0 / max_v;
            let d = 1.0 / iscale;
            let v_iscale = _mm256_set1_ps(iscale);
            let mut qs = [0i8; 256];
            let mut bsums = [0i16; 16];
            let src_ptr = src.as_ptr();
            let dst_ptr = qs.as_mut_ptr();

            for (j, bsum) in bsums.iter_mut().enumerate() {
                let base = j * 16;
                let v0 = _mm256_loadu_ps(src_ptr.add(base));
                let v1 = _mm256_loadu_ps(src_ptr.add(base + 8));
                let p0 = _mm256_mul_ps(v0, v_iscale);
                let p1 = _mm256_mul_ps(v1, v_iscale);
                let adj0 = _mm256_or_ps(_mm256_and_ps(p0, v_sign), v_half);
                let adj1 = _mm256_or_ps(_mm256_and_ps(p1, v_sign), v_half);
                let r0 = _mm256_cvttps_epi32(_mm256_add_ps(p0, adj0));
                let r1 = _mm256_cvttps_epi32(_mm256_add_ps(p1, adj1));
                let c0 = _mm256_min_epi32(_mm256_max_epi32(r0, v_min), v_max);
                let c1 = _mm256_min_epi32(_mm256_max_epi32(r1, v_min), v_max);
                *bsum = hsum_epi32(_mm256_add_epi32(c0, c1)) as i16;
                let p16 = _mm256_packs_epi32(c0, c1);
                let ord16 = _mm256_permute4x64_epi64::<0xD8>(p16);
                let lo = _mm256_castsi256_si128(ord16);
                let hi = _mm256_extracti128_si256::<1>(ord16);
                let packed8 = _mm_packs_epi16(lo, hi);
                _mm_storeu_si128(dst_ptr.add(base) as *mut __m128i, packed8);
            }
            out.q8_k.push(BlockQ8K { d, qs, bsums });
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_4bit_lut_32(qs_ptr: *const u8, lut256: __m256i, mask_0f: __m128i) -> __m256i {
        let qb = _mm_loadu_si128(qs_ptr as *const __m128i);
        let lo = _mm_and_si128(qb, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qb), mask_0f);
        let idx = _mm256_set_m128i(hi, lo);
        _mm256_shuffle_epi8(lut256, idx)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f16_bits_to_f32(bits: u16) -> f32 {
        let v = _mm_cvtsi32_si128(bits as i32);
        let f = _mm_cvtph_ps(v);
        _mm_cvtss_f32(f)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo, hi);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi32(sum128, hi64);
        let hi32 = _mm_shuffle_epi32::<0x55>(sum64);
        let sum32 = _mm_add_epi32(sum64, hi32);
        _mm_cvtsi128_si32(sum32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_shuffle_ps::<1>(s2, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_u8_i8_avx2(u: __m256i, s: __m256i, ones: __m256i) -> __m256i {
        let p16 = _mm256_maddubs_epi16(u, s);
        _mm256_madd_epi16(p16, ones)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dpbusd_vnni(mut acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
        unsafe {
            core::arch::asm!(
                "{{vex}} vpdpbusd {acc}, {u}, {s}",
                acc = inout(ymm_reg) acc,
                u = in(ymm_reg) u,
                s = in(ymm_reg) s,
                options(pure, nomem, nostack)
            );
        }
        acc
    }

    /// 4-row unrolled Q8_0 x Q8_0 matvec with AVX-VNNI (`vpdpbusd`) or AVX2.
    /// Computes 4 dot products simultaneously while reusing every activation register 4x.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_q8_0(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8_0],
        use_vnni: bool,
    ) -> [f32; 4] {
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let nb = x_q.len();
        for b in 0..nb {
            let off = b * 34;
            if b + 4 < nb {
                let pf = (b + 4) * 34;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }

            let xb = x_q.get_unchecked(b);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let dx = xb.d;

            let p0 = w0.add(off);
            let p1 = w1.add(off);
            let p2 = w2.add(off);
            let p3 = w3.add(off);

            let d0 = f16_bits_to_f32((p0 as *const u16).read_unaligned()) * dx;
            let d1 = f16_bits_to_f32((p1 as *const u16).read_unaligned()) * dx;
            let d2 = f16_bits_to_f32((p2 as *const u16).read_unaligned()) * dx;
            let d3 = f16_bits_to_f32((p3 as *const u16).read_unaligned()) * dx;

            let q0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
            let q1 = _mm256_loadu_si256(p1.add(2) as *const __m256i);
            let q2 = _mm256_loadu_si256(p2.add(2) as *const __m256i);
            let q3 = _mm256_loadu_si256(p3.add(2) as *const __m256i);

            // Convert signed i8*i8 to unsigned |q| * sign(vx, q). Because vx is
            // quantized to [-127, 127], sign(vx, q) never overflows.
            let a0 = _mm256_sign_epi8(q0, q0);
            let s0 = _mm256_sign_epi8(vx, q0);
            let a1 = _mm256_sign_epi8(q1, q1);
            let s1 = _mm256_sign_epi8(vx, q1);
            let a2 = _mm256_sign_epi8(q2, q2);
            let s2 = _mm256_sign_epi8(vx, q2);
            let a3 = _mm256_sign_epi8(q3, q3);
            let s3 = _mm256_sign_epi8(vx, q3);

            let (i0, i1, i2, i3) = if use_vnni {
                let z = _mm256_setzero_si256();
                (
                    dpbusd_vnni(z, a0, s0),
                    dpbusd_vnni(z, a1, s1),
                    dpbusd_vnni(z, a2, s2),
                    dpbusd_vnni(z, a3, s3),
                )
            } else {
                (
                    dot_u8_i8_avx2(a0, s0, ones),
                    dot_u8_i8_avx2(a1, s1, ones),
                    dot_u8_i8_avx2(a2, s2, ones),
                    dot_u8_i8_avx2(a3, s3, ones),
                )
            };

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(i0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(i1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(i2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(i3), acc3);
        }

        [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0(w: *const u8, x_q: &[BlockQ8_0], use_vnni: bool) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (b, xb) in x_q.iter().enumerate() {
            let p = w.add(b * 34);
            let d = f16_bits_to_f32((p as *const u16).read_unaligned()) * xb.d;
            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let a = _mm256_sign_epi8(q, q);
            let s = _mm256_sign_epi8(vx, q);
            let prod = if use_vnni {
                dpbusd_vnni(_mm256_setzero_si256(), a, s)
            } else {
                dot_u8_i8_avx2(a, s, ones)
            };
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc);
        }
        hsum_ps(acc)
    }

    /// Ultra-fast Q4_K x Q8_K single-row kernel using AVX-VNNI (`vpdpbusd`) or AVX2.
    /// Each 4-bit nibble is unsigned [0, 15], directly feeding `vpdpbusd` with zero sign fixup!
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k(w: *const u8, x_q: &[BlockQ8K], use_vnni: bool) -> f32 {
        let mask_low = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        let nb = x_q.len();

        for b in 0..nb {
            let blk = w.add(b * 144);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 144) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let d = f16_bits_to_f32((blk as *const u16).read_unaligned()) * xb.d;
            let dmin = f16_bits_to_f32((blk.add(2) as *const u16).read_unaligned()) * xb.d;
            let scales = core::slice::from_raw_parts(blk.add(4), 12);
            let qs_ptr = blk.add(16);
            let x_ptr = xb.qs.as_ptr() as *const __m256i;

            let mut acc_i32 = _mm256_setzero_si256();
            let mut min_sum = 0i32;

            for j in 0..4usize {
                let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                min_sum += (m1 as i32) * (xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32);
                min_sum += (m2 as i32) * (xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32);

                let qbytes = _mm256_loadu_si256(qs_ptr.add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qbytes, mask_low);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qbytes), mask_low);

                let x_lo = _mm256_load_si256(x_ptr.add(2 * j));
                let x_hi = _mm256_load_si256(x_ptr.add(2 * j + 1));

                let (p_lo, p_hi) = if use_vnni {
                    let z = _mm256_setzero_si256();
                    (dpbusd_vnni(z, q_lo, x_lo), dpbusd_vnni(z, q_hi, x_hi))
                } else {
                    (
                        dot_u8_i8_avx2(q_lo, x_lo, ones),
                        dot_u8_i8_avx2(q_hi, x_hi, ones),
                    )
                };

                let s_lo = _mm256_mullo_epi32(p_lo, _mm256_set1_epi32(sc1 as i32));
                let s_hi = _mm256_mullo_epi32(p_hi, _mm256_set1_epi32(sc2 as i32));
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(s_lo, s_hi));
            }

            let isum = hsum_epi32(acc_i32);
            total += d * (isum as f32) - dmin * (min_sum as f32);
        }
        total
    }

    /// 4-row unrolled Q4_K x Q8_K matvec with zero YMM register spilling:
    /// processes one 64-weight sub-chunk (x_lo, x_hi = 2 YMM regs) across all 4 rows
    /// while accumulating into 4 float YMM vectors (only 1 horizontal sum per row at end).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_q4_k(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8K],
        use_vnni: bool,
    ) -> [f32; 4] {
        let mask_low = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut min_tot = [0.0f32; 4];
        let ptrs = [w0, w1, w2, w3];
        let nb = x_q.len();

        for b in 0..nb {
            let boff = b * 144;
            if b + 2 < nb {
                let pf = (b + 2) * 144;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let x_ptr = xb.qs.as_ptr() as *const __m256i;

            let bpair = [
                xb.bsums[0] as i32 + xb.bsums[1] as i32,
                xb.bsums[2] as i32 + xb.bsums[3] as i32,
                xb.bsums[4] as i32 + xb.bsums[5] as i32,
                xb.bsums[6] as i32 + xb.bsums[7] as i32,
                xb.bsums[8] as i32 + xb.bsums[9] as i32,
                xb.bsums[10] as i32 + xb.bsums[11] as i32,
                xb.bsums[12] as i32 + xb.bsums[13] as i32,
                xb.bsums[14] as i32 + xb.bsums[15] as i32,
            ];

            let mut sc = [[0i32; 8]; 4];
            let mut d_vec = [0.0f32; 4];
            for r in 0..4usize {
                let blk = ptrs[r].add(boff);
                d_vec[r] = f16_bits_to_f32((blk as *const u16).read_unaligned()) * xb.d;
                let dmin = f16_bits_to_f32((blk.add(2) as *const u16).read_unaligned()) * xb.d;
                let scales = core::slice::from_raw_parts(blk.add(4), 12);
                let mut msum = 0i32;
                for j in 0..8usize {
                    let (s, m) = get_scale_min_k4(j, scales);
                    sc[r][j] = s as i32;
                    msum += (m as i32) * bpair[j];
                }
                min_tot[r] -= dmin * (msum as f32);
            }

            let mut iacc0 = _mm256_setzero_si256();
            let mut iacc1 = _mm256_setzero_si256();
            let mut iacc2 = _mm256_setzero_si256();
            let mut iacc3 = _mm256_setzero_si256();

            for j in 0..4usize {
                let x_lo = _mm256_load_si256(x_ptr.add(2 * j));
                let x_hi = _mm256_load_si256(x_ptr.add(2 * j + 1));
                let qoff = boff + 16 + j * 32;

                macro_rules! step_row {
                    ($r:literal, $iacc:ident) => {
                        let qb = _mm256_loadu_si256(ptrs[$r].add(qoff) as *const __m256i);
                        let q_lo = _mm256_and_si256(qb, mask_low);
                        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_low);
                        let (s_lo, s_hi) = if use_vnni {
                            let z = _mm256_setzero_si256();
                            (
                                _mm256_mullo_epi32(
                                    dpbusd_vnni(z, q_lo, x_lo),
                                    _mm256_set1_epi32(sc[$r][2 * j]),
                                ),
                                _mm256_mullo_epi32(
                                    dpbusd_vnni(z, q_hi, x_hi),
                                    _mm256_set1_epi32(sc[$r][2 * j + 1]),
                                ),
                            )
                        } else {
                            // max |q * x * 2| = 2 * 15 * 128 = 3,840, well within signed i16 range.
                            let _ = ones;
                            let p16_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                            let p16_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                            (
                                _mm256_madd_epi16(p16_lo, _mm256_set1_epi16(sc[$r][2 * j] as i16)),
                                _mm256_madd_epi16(
                                    p16_hi,
                                    _mm256_set1_epi16(sc[$r][2 * j + 1] as i16),
                                ),
                            )
                        };
                        $iacc = _mm256_add_epi32($iacc, _mm256_add_epi32(s_lo, s_hi));
                    };
                }
                step_row!(0, iacc0);
                step_row!(1, iacc1);
                step_row!(2, iacc2);
                step_row!(3, iacc3);
            }

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d_vec[0]), _mm256_cvtepi32_ps(iacc0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d_vec[1]), _mm256_cvtepi32_ps(iacc1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d_vec[2]), _mm256_cvtepi32_ps(iacc2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d_vec[3]), _mm256_cvtepi32_ps(iacc3), acc3);
        }

        [
            hsum_ps(acc0) + min_tot[0],
            hsum_ps(acc1) + min_tot[1],
            hsum_ps(acc2) + min_tot[2],
            hsum_ps(acc3) + min_tot[3],
        ]
    }

    // AVX2 + FMA + F16C Q2_K block accumulator without inner horizontal reductions.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn q2_k_block_iacc(
        blk: *const u8,
        x_vecs: &[__m256i; 8],
        bs16: __m256i,
        mask2: __m256i,
        mask4_16: __m256i,
    ) -> (f32, f32, __m256i, __m256i) {
        let sc = blk;
        let qs_base = blk.add(16);
        let d = f16_bits_to_f32((blk.add(80) as *const u16).read_unaligned());
        let dmin = f16_bits_to_f32((blk.add(82) as *const u16).read_unaligned());

        let sc_bytes = _mm_loadu_si128(sc as *const __m128i);
        let sc_u16 = _mm256_cvtepu8_epi16(sc_bytes);
        let mins16 = _mm256_srli_epi16::<4>(sc_u16);
        let _ = mask4_16;
        let macc = _mm256_madd_epi16(mins16, bs16);

        let mut iacc = _mm256_setzero_si256();
        for half in 0..2usize {
            let qv = _mm256_loadu_si256(qs_base.add(half * 32) as *const __m256i);
            let qs_arr = [
                _mm256_and_si256(qv, mask2),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qv), mask2),
                _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask2),
                _mm256_and_si256(_mm256_srli_epi16::<6>(qv), mask2),
            ];
            let sc_off = half * 8;
            let x_off = half * 4;
            for g in 0..4usize {
                let p16 = _mm256_maddubs_epi16(qs_arr[g], x_vecs[x_off + g]);
                let i0 = sc_off + g * 2;
                let s_lo = _mm_set1_epi16((*sc.add(i0) & 0x0F) as i16);
                let s_hi = _mm_set1_epi16((*sc.add(i0 + 1) & 0x0F) as i16);
                let sc_vec = _mm256_set_m128i(s_hi, s_lo);
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(p16, sc_vec));
            }
        }
        (d, dmin, iacc, macc)
    }

    // 4-row unrolled Q2_K x Q8_K matvec reusing `x_vecs` and `bs16` across 4 rows with zero
    // inner horizontal sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_q2_k(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8K],
    ) -> [f32; 4] {
        let mask2 = _mm256_set1_epi8(0x03);
        let mask4_16 = _mm256_set1_epi16(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let nb = x_q.len();
        for b in 0..nb {
            let boff = b * 84;
            if b + 3 < nb {
                let pf = (b + 3) * 84;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let xp = xb.qs.as_ptr() as *const __m256i;
            let x_vecs = [
                _mm256_load_si256(xp),
                _mm256_load_si256(xp.add(1)),
                _mm256_load_si256(xp.add(2)),
                _mm256_load_si256(xp.add(3)),
                _mm256_load_si256(xp.add(4)),
                _mm256_load_si256(xp.add(5)),
                _mm256_load_si256(xp.add(6)),
                _mm256_load_si256(xp.add(7)),
            ];
            let bs16 = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let (d0, dm0, i0, m0) = q2_k_block_iacc(w0.add(boff), &x_vecs, bs16, mask2, mask4_16);
            let (d1, dm1, i1, m1) = q2_k_block_iacc(w1.add(boff), &x_vecs, bs16, mask2, mask4_16);
            let (d2, dm2, i2, m2) = q2_k_block_iacc(w2.add(boff), &x_vecs, bs16, mask2, mask4_16);
            let (d3, dm3, i3, m3) = q2_k_block_iacc(w3.add(boff), &x_vecs, bs16, mask2, mask4_16);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xb.d), _mm256_cvtepi32_ps(i0), acc0);
            acc0 = _mm256_fnmadd_ps(_mm256_set1_ps(dm0 * xb.d), _mm256_cvtepi32_ps(m0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xb.d), _mm256_cvtepi32_ps(i1), acc1);
            acc1 = _mm256_fnmadd_ps(_mm256_set1_ps(dm1 * xb.d), _mm256_cvtepi32_ps(m1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2 * xb.d), _mm256_cvtepi32_ps(i2), acc2);
            acc2 = _mm256_fnmadd_ps(_mm256_set1_ps(dm2 * xb.d), _mm256_cvtepi32_ps(m2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3 * xb.d), _mm256_cvtepi32_ps(i3), acc3);
            acc3 = _mm256_fnmadd_ps(_mm256_set1_ps(dm3 * xb.d), _mm256_cvtepi32_ps(m3), acc3);
        }
        [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)]
    }

    /// AVX2 + FMA + F16C Q2_K x Q8_K kernel.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q2_k(w: *const u8, x_q: &[BlockQ8K], _use_vnni: bool) -> f32 {
        let mask2 = _mm256_set1_epi8(0x03);
        let mask4_16 = _mm256_set1_epi16(0x0F);
        let mut acc = _mm256_setzero_ps();
        let nb = x_q.len();

        for b in 0..nb {
            let blk = w.add(b * 84);
            if b + 3 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 3) * 84) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let xp = xb.qs.as_ptr() as *const __m256i;
            let x_vecs = [
                _mm256_load_si256(xp),
                _mm256_load_si256(xp.add(1)),
                _mm256_load_si256(xp.add(2)),
                _mm256_load_si256(xp.add(3)),
                _mm256_load_si256(xp.add(4)),
                _mm256_load_si256(xp.add(5)),
                _mm256_load_si256(xp.add(6)),
                _mm256_load_si256(xp.add(7)),
            ];
            let bs16 = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let (d, dm, iacc, macc) = q2_k_block_iacc(blk, &x_vecs, bs16, mask2, mask4_16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * xb.d), _mm256_cvtepi32_ps(iacc), acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(dm * xb.d), _mm256_cvtepi32_ps(macc), acc);
        }
        hsum_ps(acc)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn q6_k_block_iacc(
        blk: *const u8,
        x_vecs: &[__m256i; 8],
        bs16: __m256i,
        mask_lo4: __m256i,
        mask_hi2: __m256i,
    ) -> (f32, __m256i) {
        let ql_base = blk;
        let qh_base = blk.add(128);
        let sc_base = blk.add(192) as *const i8;
        let d = f16_bits_to_f32((blk.add(208) as *const u16).read_unaligned());
        let sc_bytes = _mm_loadu_si128(sc_base as *const __m128i);
        let sc16 = _mm256_cvtepi8_epi16(sc_bytes);
        let mut iacc = _mm256_sub_epi32(
            _mm256_setzero_si256(),
            _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bs16)),
        );
        for half in 0..2usize {
            let ql0 = _mm256_loadu_si256(ql_base.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql_base.add(half * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(qh_base.add(half * 32) as *const __m256i);
            let qs_arr = [
                _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_hi2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_hi2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh), mask_hi2)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh), mask_hi2)),
                ),
            ];
            let sc_off = half * 8;
            let x_off = half * 4;
            for g in 0..4usize {
                // max |q * x * 2| = 2 * 63 * 128 = 16,128, guaranteed free of signed i16 overflow.
                let p16 = _mm256_maddubs_epi16(qs_arr[g], x_vecs[x_off + g]);
                let s_lo = _mm_set1_epi16(*sc_base.add(sc_off + g * 2) as i16);
                let s_hi = _mm_set1_epi16(*sc_base.add(sc_off + g * 2 + 1) as i16);
                let sc_vec = _mm256_set_m128i(s_hi, s_lo);
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(p16, sc_vec));
            }
        }
        (d, iacc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_q6_k(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8K],
        _use_vnni: bool,
    ) -> [f32; 4] {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let mask_hi2 = _mm256_set1_epi8(0x03);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let nb = x_q.len();
        for b in 0..nb {
            let boff = b * 210;
            if b + 2 < nb {
                let pf = (b + 2) * 210;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let xp = xb.qs.as_ptr() as *const __m256i;
            let x_vecs = [
                _mm256_load_si256(xp),
                _mm256_load_si256(xp.add(1)),
                _mm256_load_si256(xp.add(2)),
                _mm256_load_si256(xp.add(3)),
                _mm256_load_si256(xp.add(4)),
                _mm256_load_si256(xp.add(5)),
                _mm256_load_si256(xp.add(6)),
                _mm256_load_si256(xp.add(7)),
            ];
            let bs16 = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let (d0, i0) = q6_k_block_iacc(w0.add(boff), &x_vecs, bs16, mask_lo4, mask_hi2);
            let (d1, i1) = q6_k_block_iacc(w1.add(boff), &x_vecs, bs16, mask_lo4, mask_hi2);
            let (d2, i2) = q6_k_block_iacc(w2.add(boff), &x_vecs, bs16, mask_lo4, mask_hi2);
            let (d3, i3) = q6_k_block_iacc(w3.add(boff), &x_vecs, bs16, mask_lo4, mask_hi2);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xb.d), _mm256_cvtepi32_ps(i0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xb.d), _mm256_cvtepi32_ps(i1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2 * xb.d), _mm256_cvtepi32_ps(i2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3 * xb.d), _mm256_cvtepi32_ps(i3), acc3);
        }
        [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5_k(w: *const u8, x_q: &[BlockQ8K]) -> f32 {
        let mask_low = _mm256_set1_epi8(0x0F);
        let bit1 = _mm256_set1_epi8(0x01);
        let mut acc = _mm256_setzero_ps();
        let mut min_tot = 0.0f32;
        let nb = x_q.len();
        for b in 0..nb {
            let blk = w.add(b * 176);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 176) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let d = f16_bits_to_f32((blk as *const u16).read_unaligned()) * xb.d;
            let dmin = f16_bits_to_f32((blk.add(2) as *const u16).read_unaligned()) * xb.d;
            let scales = core::slice::from_raw_parts(blk.add(4), 12);
            let mut qh = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let qs_base = blk.add(48);
            let x_ptr = xb.qs.as_ptr() as *const __m256i;
            let mut iacc = _mm256_setzero_si256();
            let mut msum = 0i32;
            for j in 0..4usize {
                let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                msum += (m1 as i32) * (xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32);
                msum += (m2 as i32) * (xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32);
                let qb = _mm256_loadu_si256(qs_base.add(j * 32) as *const __m256i);
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(qh, bit1));
                qh = _mm256_srli_epi16::<1>(qh);
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(qh, bit1));
                qh = _mm256_srli_epi16::<1>(qh);
                let q1 = _mm256_or_si256(_mm256_and_si256(qb, mask_low), h1);
                let q2 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_low), h2);
                let p1 = _mm256_maddubs_epi16(q1, _mm256_load_si256(x_ptr.add(2 * j)));
                let p2 = _mm256_maddubs_epi16(q2, _mm256_load_si256(x_ptr.add(2 * j + 1)));
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1 as i16)));
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(p2, _mm256_set1_epi16(sc2 as i16)));
            }
            min_tot -= dmin * (msum as f32);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(iacc), acc);
        }
        hsum_ps(acc) + min_tot
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6_k(w: *const u8, x_q: &[BlockQ8K], _use_vnni: bool) -> f32 {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let mask_hi2 = _mm256_set1_epi8(0x03);
        let mut acc = _mm256_setzero_ps();
        let nb = x_q.len();
        for b in 0..nb {
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 210) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let xp = xb.qs.as_ptr() as *const __m256i;
            let x_vecs = [
                _mm256_load_si256(xp),
                _mm256_load_si256(xp.add(1)),
                _mm256_load_si256(xp.add(2)),
                _mm256_load_si256(xp.add(3)),
                _mm256_load_si256(xp.add(4)),
                _mm256_load_si256(xp.add(5)),
                _mm256_load_si256(xp.add(6)),
                _mm256_load_si256(xp.add(7)),
            ];
            let bs16 = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let (d, iacc) = q6_k_block_iacc(w.add(b * 210), &x_vecs, bs16, mask_lo4, mask_hi2);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * xb.d), _mm256_cvtepi32_ps(iacc), acc);
        }
        hsum_ps(acc)
    }

    /// 4-row unrolled IQ4_NL x Q8_0 matvec using AVX2 `vpshufb` LUT decode + VNNI/AVX2.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_iq4_nl(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8_0],
        use_vnni: bool,
    ) -> [f32; 4] {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let nb = x_q.len();
        for b in 0..nb {
            let off = b * 18;
            if b + 4 < nb {
                let pf = (b + 4) * 18;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }

            let xb = x_q.get_unchecked(b);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let dx = xb.d;

            let p0 = w0.add(off);
            let p1 = w1.add(off);
            let p2 = w2.add(off);
            let p3 = w3.add(off);

            let d0 = f16_bits_to_f32((p0 as *const u16).read_unaligned()) * dx;
            let d1 = f16_bits_to_f32((p1 as *const u16).read_unaligned()) * dx;
            let d2 = f16_bits_to_f32((p2 as *const u16).read_unaligned()) * dx;
            let d3 = f16_bits_to_f32((p3 as *const u16).read_unaligned()) * dx;

            let q0 = decode_4bit_lut_32(p0.add(2), lut256, mask_0f);
            let q1 = decode_4bit_lut_32(p1.add(2), lut256, mask_0f);
            let q2 = decode_4bit_lut_32(p2.add(2), lut256, mask_0f);
            let q3 = decode_4bit_lut_32(p3.add(2), lut256, mask_0f);

            let a0 = _mm256_abs_epi8(q0);
            let s0 = _mm256_sign_epi8(vx, q0);
            let a1 = _mm256_abs_epi8(q1);
            let s1 = _mm256_sign_epi8(vx, q1);
            let a2 = _mm256_abs_epi8(q2);
            let s2 = _mm256_sign_epi8(vx, q2);
            let a3 = _mm256_abs_epi8(q3);
            let s3 = _mm256_sign_epi8(vx, q3);

            let (i0, i1, i2, i3) = if use_vnni {
                let z = _mm256_setzero_si256();
                (
                    dpbusd_vnni(z, a0, s0),
                    dpbusd_vnni(z, a1, s1),
                    dpbusd_vnni(z, a2, s2),
                    dpbusd_vnni(z, a3, s3),
                )
            } else {
                (
                    dot_u8_i8_avx2(a0, s0, ones),
                    dot_u8_i8_avx2(a1, s1, ones),
                    dot_u8_i8_avx2(a2, s2, ones),
                    dot_u8_i8_avx2(a3, s3, ones),
                )
            };

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(i0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(i1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(i2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(i3), acc3);
        }

        [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4_nl(w: *const u8, x_q: &[BlockQ8_0], use_vnni: bool) -> f32 {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (b, xb) in x_q.iter().enumerate() {
            let p = w.add(b * 18);
            let d = f16_bits_to_f32((p as *const u16).read_unaligned()) * xb.d;
            let q = decode_4bit_lut_32(p.add(2), lut256, mask_0f);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let a = _mm256_abs_epi8(q);
            let s = _mm256_sign_epi8(vx, q);
            let prod = if use_vnni {
                dpbusd_vnni(_mm256_setzero_si256(), a, s)
            } else {
                dot_u8_i8_avx2(a, s, ones)
            };
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc);
        }
        hsum_ps(acc)
    }

    /// 4-row unrolled MXFP4 x Q8_0 matvec using AVX2 `vpshufb` E2M1 LUT + E8M0 scale.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_mxfp4(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        x_q: &[BlockQ8_0],
        use_vnni: bool,
    ) -> [f32; 4] {
        let lut128 = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let nb = x_q.len();
        for b in 0..nb {
            let off = b * 17;
            if b + 4 < nb {
                let pf = (b + 4) * 17;
                _mm_prefetch::<_MM_HINT_NTA>(w0.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w1.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w2.add(pf) as *const i8);
                _mm_prefetch::<_MM_HINT_NTA>(w3.add(pf) as *const i8);
            }

            let xb = x_q.get_unchecked(b);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let dx = xb.d;

            let p0 = w0.add(off);
            let p1 = w1.add(off);
            let p2 = w2.add(off);
            let p3 = w3.add(off);

            let d0 = e8m0_to_fp32_half(*p0) * dx;
            let d1 = e8m0_to_fp32_half(*p1) * dx;
            let d2 = e8m0_to_fp32_half(*p2) * dx;
            let d3 = e8m0_to_fp32_half(*p3) * dx;

            let q0 = decode_4bit_lut_32(p0.add(1), lut256, mask_0f);
            let q1 = decode_4bit_lut_32(p1.add(1), lut256, mask_0f);
            let q2 = decode_4bit_lut_32(p2.add(1), lut256, mask_0f);
            let q3 = decode_4bit_lut_32(p3.add(1), lut256, mask_0f);

            let a0 = _mm256_abs_epi8(q0);
            let s0 = _mm256_sign_epi8(vx, q0);
            let a1 = _mm256_abs_epi8(q1);
            let s1 = _mm256_sign_epi8(vx, q1);
            let a2 = _mm256_abs_epi8(q2);
            let s2 = _mm256_sign_epi8(vx, q2);
            let a3 = _mm256_abs_epi8(q3);
            let s3 = _mm256_sign_epi8(vx, q3);

            let (i0, i1, i2, i3) = if use_vnni {
                let z = _mm256_setzero_si256();
                (
                    dpbusd_vnni(z, a0, s0),
                    dpbusd_vnni(z, a1, s1),
                    dpbusd_vnni(z, a2, s2),
                    dpbusd_vnni(z, a3, s3),
                )
            } else {
                (
                    dot_u8_i8_avx2(a0, s0, ones),
                    dot_u8_i8_avx2(a1, s1, ones),
                    dot_u8_i8_avx2(a2, s2, ones),
                    dot_u8_i8_avx2(a3, s3, ones),
                )
            };

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(i0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(i1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(i2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(i3), acc3);
        }

        [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4(w: *const u8, x_q: &[BlockQ8_0], use_vnni: bool) -> f32 {
        let lut128 = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (b, xb) in x_q.iter().enumerate() {
            let p = w.add(b * 17);
            let d = e8m0_to_fp32_half(*p) * xb.d;
            let q = decode_4bit_lut_32(p.add(1), lut256, mask_0f);
            let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
            let a = _mm256_abs_epi8(q);
            let s = _mm256_sign_epi8(vx, q);
            let prod = if use_vnni {
                dpbusd_vnni(_mm256_setzero_si256(), a, s)
            } else {
                dot_u8_i8_avx2(a, s, ones)
            };
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc);
        }
        hsum_ps(acc)
    }

    /// AVX2 IQ4_XS x Q8_K single-row kernel.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4_xs(w: *const u8, x_q: &[BlockQ8K], use_vnni: bool) -> f32 {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        let nb = x_q.len();

        for b in 0..nb {
            let blk = w.add(b * 136);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 136) as *const i8);
            }
            let xb = x_q.get_unchecked(b);
            let d = f16_bits_to_f32((blk as *const u16).read_unaligned()) * xb.d;
            let scales_h = (blk.add(2) as *const u16).read_unaligned();
            let scales_l = core::slice::from_raw_parts(blk.add(4), 4);
            let qs_base = blk.add(8);
            let x_ptr = xb.qs.as_ptr() as *const __m256i;

            let mut acc_i32 = _mm256_setzero_si256();
            for ib in 0..8usize {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let dl = ls - 32;
                let q = decode_4bit_lut_32(qs_base.add(ib * 16), lut256, mask_0f);
                let vx = _mm256_load_si256(x_ptr.add(ib));
                let a = _mm256_abs_epi8(q);
                let s = _mm256_sign_epi8(vx, q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), a, s)
                } else {
                    dot_u8_i8_avx2(a, s, ones)
                };
                acc_i32 =
                    _mm256_add_epi32(acc_i32, _mm256_mullo_epi32(prod, _mm256_set1_epi32(dl)));
            }
            total += d * (hsum_epi32(acc_i32) as f32);
        }
        total
    }

    /// Batched single-row IQ4_NL x 2..=4 Q8_0 vectors with register-resident accumulators
    /// (zero YMM stack spills!). Decodes each weight block once across all tokens in the chunk.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4_nl_batch4(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 4],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 18);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 18) as *const i8);
            }
            let dw = f16_bits_to_f32((p as *const u16).read_unaligned());
            let q = decode_4bit_lut_32(p.add(2), lut256, mask_0f);
            let a = _mm256_abs_epi8(q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            if b_cnt >= 3 {
                step_tok!(acc2, 2, b, dw, q, a);
            }
            if b_cnt >= 4 {
                step_tok!(acc3, 3, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        if b_cnt >= 3 {
            out[2] = hsum_ps(acc2);
        }
        if b_cnt >= 4 {
            out[3] = hsum_ps(acc3);
        }
    }

    /// Batched single-row IQ4_NL x 5..=8 Q8_0 vectors: decodes each weight block once
    /// across up to 8 tokens, halving DRAM weight traffic during 32-token prefill.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4_nl_batch8(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 8],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut acc4 = _mm256_setzero_ps();
        let mut acc5 = _mm256_setzero_ps();
        let mut acc6 = _mm256_setzero_ps();
        let mut acc7 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 18);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 18) as *const i8);
            }
            let dw = f16_bits_to_f32((p as *const u16).read_unaligned());
            let q = decode_4bit_lut_32(p.add(2), lut256, mask_0f);
            let a = _mm256_abs_epi8(q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            step_tok!(acc2, 2, b, dw, q, a);
            step_tok!(acc3, 3, b, dw, q, a);
            step_tok!(acc4, 4, b, dw, q, a);
            if b_cnt >= 6 {
                step_tok!(acc5, 5, b, dw, q, a);
            }
            if b_cnt >= 7 {
                step_tok!(acc6, 6, b, dw, q, a);
            }
            if b_cnt >= 8 {
                step_tok!(acc7, 7, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        out[2] = hsum_ps(acc2);
        out[3] = hsum_ps(acc3);
        out[4] = hsum_ps(acc4);
        if b_cnt >= 6 {
            out[5] = hsum_ps(acc5);
        }
        if b_cnt >= 7 {
            out[6] = hsum_ps(acc6);
        }
        if b_cnt >= 8 {
            out[7] = hsum_ps(acc7);
        }
    }

    /// Batched single-row MXFP4 x 2..=4 Q8_0 vectors with register-resident accumulators.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_batch4(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 4],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let lut128 = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 17);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 17) as *const i8);
            }
            let dw = e8m0_to_fp32_half(*p);
            let q = decode_4bit_lut_32(p.add(1), lut256, mask_0f);
            let a = _mm256_abs_epi8(q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            if b_cnt >= 3 {
                step_tok!(acc2, 2, b, dw, q, a);
            }
            if b_cnt >= 4 {
                step_tok!(acc3, 3, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        if b_cnt >= 3 {
            out[2] = hsum_ps(acc2);
        }
        if b_cnt >= 4 {
            out[3] = hsum_ps(acc3);
        }
    }

    /// Batched single-row MXFP4 x 5..=8 Q8_0 vectors: decodes each weight block once
    /// across up to 8 tokens, halving DRAM weight traffic during 32-token prefill.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_batch8(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 8],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let lut128 = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut acc4 = _mm256_setzero_ps();
        let mut acc5 = _mm256_setzero_ps();
        let mut acc6 = _mm256_setzero_ps();
        let mut acc7 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 17);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 17) as *const i8);
            }
            let dw = e8m0_to_fp32_half(*p);
            let q = decode_4bit_lut_32(p.add(1), lut256, mask_0f);
            let a = _mm256_abs_epi8(q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            step_tok!(acc2, 2, b, dw, q, a);
            step_tok!(acc3, 3, b, dw, q, a);
            step_tok!(acc4, 4, b, dw, q, a);
            if b_cnt >= 6 {
                step_tok!(acc5, 5, b, dw, q, a);
            }
            if b_cnt >= 7 {
                step_tok!(acc6, 6, b, dw, q, a);
            }
            if b_cnt >= 8 {
                step_tok!(acc7, 7, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        out[2] = hsum_ps(acc2);
        out[3] = hsum_ps(acc3);
        out[4] = hsum_ps(acc4);
        if b_cnt >= 6 {
            out[5] = hsum_ps(acc5);
        }
        if b_cnt >= 7 {
            out[6] = hsum_ps(acc6);
        }
        if b_cnt >= 8 {
            out[7] = hsum_ps(acc7);
        }
    }

    /// Batched single-row Q8_0 x 2..=4 Q8_0 vectors with register-resident accumulators.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_batch4(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 4],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 34);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 34) as *const i8);
            }
            let dw = f16_bits_to_f32((p as *const u16).read_unaligned());
            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let a = _mm256_sign_epi8(q, q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            if b_cnt >= 3 {
                step_tok!(acc2, 2, b, dw, q, a);
            }
            if b_cnt >= 4 {
                step_tok!(acc3, 3, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        if b_cnt >= 3 {
            out[2] = hsum_ps(acc2);
        }
        if b_cnt >= 4 {
            out[3] = hsum_ps(acc3);
        }
    }

    /// Batched single-row Q8_0 x 5..=8 Q8_0 vectors: decodes each weight block once
    /// across up to 8 tokens, halving DRAM weight traffic during 32-token prefill.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_batch8(
        w: *const u8,
        x_qs: &[&[BlockQ8_0]],
        out: &mut [f32; 8],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let ones = _mm256_set1_epi16(1);

        macro_rules! step_tok {
            ($acc:ident, $t:literal, $b:ident, $dw:ident, $q:ident, $a:ident) => {
                let xb = x_qs.get_unchecked($t).get_unchecked($b);
                let vx = _mm256_load_si256(xb.qs.as_ptr() as *const __m256i);
                let s = _mm256_sign_epi8(vx, $q);
                let prod = if use_vnni {
                    dpbusd_vnni(_mm256_setzero_si256(), $a, s)
                } else {
                    dot_u8_i8_avx2($a, s, ones)
                };
                $acc = _mm256_fmadd_ps(_mm256_set1_ps($dw * xb.d), _mm256_cvtepi32_ps(prod), $acc);
            };
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut acc4 = _mm256_setzero_ps();
        let mut acc5 = _mm256_setzero_ps();
        let mut acc6 = _mm256_setzero_ps();
        let mut acc7 = _mm256_setzero_ps();

        for b in 0..nb {
            let p = w.add(b * 34);
            if b + 4 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 4) * 34) as *const i8);
            }
            let dw = f16_bits_to_f32((p as *const u16).read_unaligned());
            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let a = _mm256_sign_epi8(q, q);
            step_tok!(acc0, 0, b, dw, q, a);
            step_tok!(acc1, 1, b, dw, q, a);
            step_tok!(acc2, 2, b, dw, q, a);
            step_tok!(acc3, 3, b, dw, q, a);
            step_tok!(acc4, 4, b, dw, q, a);
            if b_cnt >= 6 {
                step_tok!(acc5, 5, b, dw, q, a);
            }
            if b_cnt >= 7 {
                step_tok!(acc6, 6, b, dw, q, a);
            }
            if b_cnt >= 8 {
                step_tok!(acc7, 7, b, dw, q, a);
            }
        }
        out[0] = hsum_ps(acc0);
        out[1] = hsum_ps(acc1);
        out[2] = hsum_ps(acc2);
        out[3] = hsum_ps(acc3);
        out[4] = hsum_ps(acc4);
        if b_cnt >= 6 {
            out[5] = hsum_ps(acc5);
        }
        if b_cnt >= 7 {
            out[6] = hsum_ps(acc6);
        }
        if b_cnt >= 8 {
            out[7] = hsum_ps(acc7);
        }
    }

    // Batched single-row Q4_K x `2..=4` Q8_K vectors: unpacks each 144-byte Q4_K weight block
    // (f16 scales, mins, and 256 4-bit weights) once in YMM registers across all tokens.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k_batch4(
        w: *const u8,
        x_qs: &[&[BlockQ8K]],
        out: &mut [f32; 4],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let mask_low = _mm256_set1_epi8(0x0F);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut min_tot = [0.0f32; 4];

        for b in 0..nb {
            let blk = w.add(b * 144);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 144) as *const i8);
            }
            let dw = f16_bits_to_f32((blk as *const u16).read_unaligned());
            let dmin_w = f16_bits_to_f32((blk.add(2) as *const u16).read_unaligned());
            let scales = core::slice::from_raw_parts(blk.add(4), 12);
            let mut sc = [0i32; 8];
            let mut mn = [0i32; 8];
            for j in 0..8usize {
                let (s, m) = get_scale_min_k4(j, scales);
                sc[j] = s as i32;
                mn[j] = m as i32;
            }
            for (t, mt) in min_tot.iter_mut().enumerate().take(b_cnt) {
                let xb = x_qs.get_unchecked(t).get_unchecked(b);
                let mut msum = 0i32;
                for j in 0..8usize {
                    msum += mn[j] * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
                }
                *mt -= (dmin_w * xb.d) * (msum as f32);
            }

            let mut iacc0 = _mm256_setzero_si256();
            let mut iacc1 = _mm256_setzero_si256();
            let mut iacc2 = _mm256_setzero_si256();
            let mut iacc3 = _mm256_setzero_si256();
            let qs_ptr = blk.add(16);

            for j in 0..4usize {
                let qb = _mm256_loadu_si256(qs_ptr.add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qb, mask_low);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_low);
                let sc1_16 = _mm256_set1_epi16(sc[2 * j] as i16);
                let sc2_16 = _mm256_set1_epi16(sc[2 * j + 1] as i16);
                let sc1_32 = _mm256_set1_epi32(sc[2 * j]);
                let sc2_32 = _mm256_set1_epi32(sc[2 * j + 1]);

                macro_rules! step_tok {
                    ($iacc:ident, $t:literal) => {
                        let xp =
                            x_qs.get_unchecked($t).get_unchecked(b).qs.as_ptr() as *const __m256i;
                        let x_lo = _mm256_load_si256(xp.add(2 * j));
                        let x_hi = _mm256_load_si256(xp.add(2 * j + 1));
                        let (s_lo, s_hi) = if use_vnni {
                            let z = _mm256_setzero_si256();
                            (
                                _mm256_mullo_epi32(dpbusd_vnni(z, q_lo, x_lo), sc1_32),
                                _mm256_mullo_epi32(dpbusd_vnni(z, q_hi, x_hi), sc2_32),
                            )
                        } else {
                            let p16_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                            let p16_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                            (
                                _mm256_madd_epi16(p16_lo, sc1_16),
                                _mm256_madd_epi16(p16_hi, sc2_16),
                            )
                        };
                        $iacc = _mm256_add_epi32($iacc, _mm256_add_epi32(s_lo, s_hi));
                    };
                }
                step_tok!(iacc0, 0);
                step_tok!(iacc1, 1);
                if b_cnt >= 3 {
                    step_tok!(iacc2, 2);
                }
                if b_cnt >= 4 {
                    step_tok!(iacc3, 3);
                }
            }

            acc0 = _mm256_fmadd_ps(
                _mm256_set1_ps(dw * x_qs.get_unchecked(0).get_unchecked(b).d),
                _mm256_cvtepi32_ps(iacc0),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_set1_ps(dw * x_qs.get_unchecked(1).get_unchecked(b).d),
                _mm256_cvtepi32_ps(iacc1),
                acc1,
            );
            if b_cnt >= 3 {
                acc2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * x_qs.get_unchecked(2).get_unchecked(b).d),
                    _mm256_cvtepi32_ps(iacc2),
                    acc2,
                );
            }
            if b_cnt >= 4 {
                acc3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * x_qs.get_unchecked(3).get_unchecked(b).d),
                    _mm256_cvtepi32_ps(iacc3),
                    acc3,
                );
            }
        }
        out[0] = hsum_ps(acc0) + min_tot[0];
        out[1] = hsum_ps(acc1) + min_tot[1];
        if b_cnt >= 3 {
            out[2] = hsum_ps(acc2) + min_tot[2];
        }
        if b_cnt >= 4 {
            out[3] = hsum_ps(acc3) + min_tot[3];
        }
    }

    // Batched single-row Q4_K x `5..=8` Q8_K vectors: unpacks each Q4_K block once across up to
    // 8 tokens during batched MoE prefill / speculative verification.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k_batch8(
        w: *const u8,
        x_qs: &[&[BlockQ8K]],
        out: &mut [f32; 8],
        use_vnni: bool,
    ) {
        let b_cnt = x_qs.len();
        let nb = x_qs[0].len();
        let mask_low = _mm256_set1_epi8(0x0F);

        let mut acc = [_mm256_setzero_ps(); 8];
        let mut min_tot = [0.0f32; 8];

        for b in 0..nb {
            let blk = w.add(b * 144);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 144) as *const i8);
            }
            let dw = f16_bits_to_f32((blk as *const u16).read_unaligned());
            let dmin_w = f16_bits_to_f32((blk.add(2) as *const u16).read_unaligned());
            let scales = core::slice::from_raw_parts(blk.add(4), 12);
            let mut sc = [0i32; 8];
            let mut mn = [0i32; 8];
            for j in 0..8usize {
                let (s, m) = get_scale_min_k4(j, scales);
                sc[j] = s as i32;
                mn[j] = m as i32;
            }
            for (t, mt) in min_tot.iter_mut().enumerate().take(b_cnt) {
                let xb = x_qs.get_unchecked(t).get_unchecked(b);
                let mut msum = 0i32;
                for j in 0..8usize {
                    msum += mn[j] * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
                }
                *mt -= (dmin_w * xb.d) * (msum as f32);
            }

            let mut iacc = [_mm256_setzero_si256(); 8];
            let qs_ptr = blk.add(16);

            for j in 0..4usize {
                let qb = _mm256_loadu_si256(qs_ptr.add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qb, mask_low);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_low);
                let sc1_16 = _mm256_set1_epi16(sc[2 * j] as i16);
                let sc2_16 = _mm256_set1_epi16(sc[2 * j + 1] as i16);
                let sc1_32 = _mm256_set1_epi32(sc[2 * j]);
                let sc2_32 = _mm256_set1_epi32(sc[2 * j + 1]);

                for (t, acc_t) in iacc.iter_mut().enumerate().take(b_cnt) {
                    let xp = x_qs.get_unchecked(t).get_unchecked(b).qs.as_ptr() as *const __m256i;
                    let x_lo = _mm256_load_si256(xp.add(2 * j));
                    let x_hi = _mm256_load_si256(xp.add(2 * j + 1));
                    let (s_lo, s_hi) = if use_vnni {
                        let z = _mm256_setzero_si256();
                        (
                            _mm256_mullo_epi32(dpbusd_vnni(z, q_lo, x_lo), sc1_32),
                            _mm256_mullo_epi32(dpbusd_vnni(z, q_hi, x_hi), sc2_32),
                        )
                    } else {
                        let p16_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                        let p16_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                        (
                            _mm256_madd_epi16(p16_lo, sc1_16),
                            _mm256_madd_epi16(p16_hi, sc2_16),
                        )
                    };
                    *acc_t = _mm256_add_epi32(*acc_t, _mm256_add_epi32(s_lo, s_hi));
                }
            }

            for t in 0..b_cnt {
                let d_tot = dw * x_qs.get_unchecked(t).get_unchecked(b).d;
                acc[t] =
                    _mm256_fmadd_ps(_mm256_set1_ps(d_tot), _mm256_cvtepi32_ps(iacc[t]), acc[t]);
            }
        }
        for t in 0..b_cnt {
            out[t] = hsum_ps(acc[t]) + min_tot[t];
        }
    }

    // Batched single-row Q6_K x `2..=8` Q8_K vectors: decodes `ql`/`qh`/`sc` bit-unpacking once
    // per 210-byte weight block across all active tokens.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6_k_batch(w: *const u8, x_qs: &[&[BlockQ8K]], out: &mut [f32]) {
        let b_cnt = x_qs.len().min(8);
        let nb = x_qs[0].len();
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let mask_hi2 = _mm256_set1_epi8(0x03);
        let mut acc = [_mm256_setzero_ps(); 8];

        for b in 0..nb {
            let blk = w.add(b * 210);
            if b + 2 < nb {
                _mm_prefetch::<_MM_HINT_NTA>(w.add((b + 2) * 210) as *const i8);
            }
            let ql_base = blk;
            let qh_base = blk.add(128);
            let sc_base = blk.add(192) as *const i8;
            let dw = f16_bits_to_f32((blk.add(208) as *const u16).read_unaligned());
            let sc_bytes = _mm_loadu_si128(sc_base as *const __m128i);
            let sc16 = _mm256_cvtepi8_epi16(sc_bytes);

            let mut iacc = [_mm256_setzero_si256(); 8];
            for (t, acc_t) in iacc.iter_mut().enumerate().take(b_cnt) {
                let xb = x_qs.get_unchecked(t).get_unchecked(b);
                let bs16 = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
                *acc_t = _mm256_sub_epi32(
                    _mm256_setzero_si256(),
                    _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bs16)),
                );
            }

            for half in 0..2usize {
                let ql0 = _mm256_loadu_si256(ql_base.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_base.add(half * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(qh_base.add(half * 32) as *const __m256i);
                let qs_arr = [
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_lo4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_hi2)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_lo4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<2>(qh),
                            mask_hi2,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<4>(qh),
                            mask_hi2,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<6>(qh),
                            mask_hi2,
                        )),
                    ),
                ];
                let sc_off = half * 8;
                let x_off = half * 4;
                for (g, &qv) in qs_arr.iter().enumerate() {
                    let s_lo = _mm_set1_epi16(*sc_base.add(sc_off + g * 2) as i16);
                    let s_hi = _mm_set1_epi16(*sc_base.add(sc_off + g * 2 + 1) as i16);
                    let sc_vec = _mm256_set_m128i(s_hi, s_lo);
                    for (t, acc_t) in iacc.iter_mut().enumerate().take(b_cnt) {
                        let xp =
                            x_qs.get_unchecked(t).get_unchecked(b).qs.as_ptr() as *const __m256i;
                        let p16 = _mm256_maddubs_epi16(qv, _mm256_load_si256(xp.add(x_off + g)));
                        *acc_t = _mm256_add_epi32(*acc_t, _mm256_madd_epi16(p16, sc_vec));
                    }
                }
            }

            for t in 0..b_cnt {
                let d_tot = dw * x_qs.get_unchecked(t).get_unchecked(b).d;
                acc[t] =
                    _mm256_fmadd_ps(_mm256_set1_ps(d_tot), _mm256_cvtepi32_ps(iacc[t]), acc[t]);
            }
        }
        for t in 0..b_cnt {
            out[t] = hsum_ps(acc[t]);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_f32_avx2(w: *const u8, x: *const f32, len: usize) -> f32 {
        let nb = len / 32;
        let mut total = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = w.add(b * 34);
            let d = f16_bits_to_f32(core::ptr::read_unaligned(blk as *const u16).to_le());
            let qs = blk.add(2);
            let xb = x.add(b * 32);

            let q0 =
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs as *const __m128i)));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                qs.add(8) as *const __m128i
            )));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                qs.add(16) as *const __m128i
            )));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                qs.add(24) as *const __m128i
            )));

            let p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xb));
            let p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xb.add(8)));
            let p2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb.add(16)), p0);
            let p3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb.add(24)), p1);
            total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(p2, p3), total);
        }
        hsum_ps(total)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f32_avx2(w: *const f32, x: *const f32, len: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(x.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(w.add(i + 8)),
                _mm256_loadu_ps(x.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(x.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        while i < len {
            sum += *w.add(i) * *x.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec4_f32_avx2(
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        w3: *const f32,
        x: *const f32,
        len: usize,
    ) -> [f32; 4] {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= len {
            let vx = _mm256_loadu_ps(x.add(i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(i)), vx, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i)), vx, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(i)), vx, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(i)), vx, acc3);
            i += 8;
        }
        let mut r = [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)];
        while i < len {
            let xv = *x.add(i);
            r[0] += *w0.add(i) * xv;
            r[1] += *w1.add(i) * xv;
            r[2] += *w2.add(i) * xv;
            r[3] += *w3.add(i) * xv;
            i += 1;
        }
        r
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_bf16_f32(w: *const u16, x: *const f32, len: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            let b0 = _mm_loadu_si128(w.add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(w.add(i + 8) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= len {
            let b0 = _mm_loadu_si128(w.add(i) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        while i < len {
            let hi = (*w.add(i)) as u32;
            sum += f32::from_bits(hi << 16) * *x.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_f32(w: *const u16, x: *const f32, len: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            let h0 = _mm_loadu_si128(w.add(i) as *const __m128i);
            let h1 = _mm_loadu_si128(w.add(i + 8) as *const __m128i);
            let f0 = _mm256_cvtph_ps(h0);
            let f1 = _mm256_cvtph_ps(h1);
            let x0 = _mm256_loadu_ps(x.add(i));
            let x1 = _mm256_loadu_ps(x.add(i + 8));
            acc0 = _mm256_fmadd_ps(f0, x0, acc0);
            acc1 = _mm256_fmadd_ps(f1, x1, acc1);
            i += 16;
        }
        let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        while i < len {
            sum += f16_bits_to_f32(*w.add(i)) * *x.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16_f32(dst: *mut f32, src_f16: *const u16, scale: f32, len: usize) {
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= len {
            let h0 = _mm_loadu_si128(src_f16.add(i) as *const __m128i);
            let h1 = _mm_loadu_si128(src_f16.add(i + 8) as *const __m128i);
            let f0 = _mm256_cvtph_ps(h0);
            let f1 = _mm256_cvtph_ps(h1);
            let d0 = _mm256_loadu_ps(dst.add(i));
            let d1 = _mm256_loadu_ps(dst.add(i + 8));
            _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(f0, vs, d0));
            _mm256_storeu_ps(dst.add(i + 8), _mm256_fmadd_ps(f1, vs, d1));
            i += 16;
        }
        while i < len {
            *dst.add(i) += f16_bits_to_f32(*src_f16.add(i)) * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_f32_group4(
        w: *const u16,
        qs: &[*const f32; 4],
        g_cnt: usize,
        len: usize,
        out: &mut [f32; 4],
    ) {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= len {
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i) as *const __m128i));
            let f1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i + 8) as *const __m128i));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[0].add(i)), acc0);
            acc0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qs[0].add(i + 8)), acc0);
            if g_cnt >= 2 {
                acc1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[1].add(i)), acc1);
                acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qs[1].add(i + 8)), acc1);
            }
            if g_cnt >= 3 {
                acc2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[2].add(i)), acc2);
                acc2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qs[2].add(i + 8)), acc2);
            }
            if g_cnt >= 4 {
                acc3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[3].add(i)), acc3);
                acc3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qs[3].add(i + 8)), acc3);
            }
            i += 16;
        }
        while i + 8 <= len {
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i) as *const __m128i));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[0].add(i)), acc0);
            if g_cnt >= 2 {
                acc1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[1].add(i)), acc1);
            }
            if g_cnt >= 3 {
                acc2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[2].add(i)), acc2);
            }
            if g_cnt >= 4 {
                acc3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(qs[3].add(i)), acc3);
            }
            i += 8;
        }
        out[0] = hsum_ps(acc0);
        if g_cnt >= 2 {
            out[1] = hsum_ps(acc1);
        }
        if g_cnt >= 3 {
            out[2] = hsum_ps(acc2);
        }
        if g_cnt >= 4 {
            out[3] = hsum_ps(acc3);
        }
        while i < len {
            let fv = f16_bits_to_f32(*w.add(i));
            out[0] += fv * *qs[0].add(i);
            if g_cnt >= 2 {
                out[1] += fv * *qs[1].add(i);
            }
            if g_cnt >= 3 {
                out[2] += fv * *qs[2].add(i);
            }
            if g_cnt >= 4 {
                out[3] += fv * *qs[3].add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16_f32_group4(
        dsts: &[*mut f32; 4],
        g_cnt: usize,
        src_f16: *const u16,
        scales: &[f32; 4],
        len: usize,
    ) {
        let vs0 = _mm256_set1_ps(scales[0]);
        let vs1 = _mm256_set1_ps(scales[1]);
        let vs2 = _mm256_set1_ps(scales[2]);
        let vs3 = _mm256_set1_ps(scales[3]);
        let mut i = 0usize;
        while i + 16 <= len {
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(src_f16.add(i) as *const __m128i));
            let f1 = _mm256_cvtph_ps(_mm_loadu_si128(src_f16.add(i + 8) as *const __m128i));
            _mm256_storeu_ps(
                dsts[0].add(i),
                _mm256_fmadd_ps(f0, vs0, _mm256_loadu_ps(dsts[0].add(i))),
            );
            _mm256_storeu_ps(
                dsts[0].add(i + 8),
                _mm256_fmadd_ps(f1, vs0, _mm256_loadu_ps(dsts[0].add(i + 8))),
            );
            if g_cnt >= 2 {
                _mm256_storeu_ps(
                    dsts[1].add(i),
                    _mm256_fmadd_ps(f0, vs1, _mm256_loadu_ps(dsts[1].add(i))),
                );
                _mm256_storeu_ps(
                    dsts[1].add(i + 8),
                    _mm256_fmadd_ps(f1, vs1, _mm256_loadu_ps(dsts[1].add(i + 8))),
                );
            }
            if g_cnt >= 3 {
                _mm256_storeu_ps(
                    dsts[2].add(i),
                    _mm256_fmadd_ps(f0, vs2, _mm256_loadu_ps(dsts[2].add(i))),
                );
                _mm256_storeu_ps(
                    dsts[2].add(i + 8),
                    _mm256_fmadd_ps(f1, vs2, _mm256_loadu_ps(dsts[2].add(i + 8))),
                );
            }
            if g_cnt >= 4 {
                _mm256_storeu_ps(
                    dsts[3].add(i),
                    _mm256_fmadd_ps(f0, vs3, _mm256_loadu_ps(dsts[3].add(i))),
                );
                _mm256_storeu_ps(
                    dsts[3].add(i + 8),
                    _mm256_fmadd_ps(f1, vs3, _mm256_loadu_ps(dsts[3].add(i + 8))),
                );
            }
            i += 16;
        }
        while i + 8 <= len {
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(src_f16.add(i) as *const __m128i));
            _mm256_storeu_ps(
                dsts[0].add(i),
                _mm256_fmadd_ps(f0, vs0, _mm256_loadu_ps(dsts[0].add(i))),
            );
            if g_cnt >= 2 {
                _mm256_storeu_ps(
                    dsts[1].add(i),
                    _mm256_fmadd_ps(f0, vs1, _mm256_loadu_ps(dsts[1].add(i))),
                );
            }
            if g_cnt >= 3 {
                _mm256_storeu_ps(
                    dsts[2].add(i),
                    _mm256_fmadd_ps(f0, vs2, _mm256_loadu_ps(dsts[2].add(i))),
                );
            }
            if g_cnt >= 4 {
                _mm256_storeu_ps(
                    dsts[3].add(i),
                    _mm256_fmadd_ps(f0, vs3, _mm256_loadu_ps(dsts[3].add(i))),
                );
            }
            i += 8;
        }
        while i < len {
            let fv = f16_bits_to_f32(*src_f16.add(i));
            *dsts[0].add(i) += fv * scales[0];
            if g_cnt >= 2 {
                *dsts[1].add(i) += fv * scales[1];
            }
            if g_cnt >= 3 {
                *dsts[2].add(i) += fv * scales[2];
            }
            if g_cnt >= 4 {
                *dsts[3].add(i) += fv * scales[3];
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn convert_f32_to_f16_slice(src: *const f32, dst: *mut u16, len: usize) {
        let mut i = 0usize;
        while i + 8 <= len {
            let v = _mm256_loadu_ps(src.add(i));
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < len {
            *dst.add(i) = super::super::math::f32_to_f16(*src.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn convert_f32_to_bf16_le_avx2(src: *const f32, dst: *mut u8, len: usize) {
        let abs_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
        let inf_bits = _mm256_set1_epi32(0x7F80_0000u32 as i32);
        let c_7fff = _mm256_set1_epi32(0x0000_7FFF);
        let c_one = _mm256_set1_epi32(1);
        let c_qnan = _mm256_set1_epi32(0x0040);
        let shuf = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1,
            -1, -1, -1, -1, -1, -1, -1,
        );
        let mut i = 0usize;
        while i + 8 <= len {
            let v = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let abs = _mm256_and_si256(v, abs_mask);
            let is_nan = _mm256_cmpgt_epi32(abs, inf_bits);
            let hi = _mm256_srli_epi32::<16>(v);
            let lsb = _mm256_and_si256(hi, c_one);
            let rounded =
                _mm256_srli_epi32::<16>(_mm256_add_epi32(_mm256_add_epi32(v, c_7fff), lsb));
            let nan_val = _mm256_or_si256(hi, c_qnan);
            let res32 = _mm256_blendv_epi8(rounded, nan_val, is_nan);
            let packed = _mm256_shuffle_epi8(res32, shuf);
            let lo64 = _mm256_castsi256_si128(packed);
            let hi64 = _mm256_extracti128_si256::<1>(packed);
            _mm_storeu_si128(
                dst.add(i * 2) as *mut __m128i,
                _mm_unpacklo_epi64(lo64, hi64),
            );
            i += 8;
        }
        while i < len {
            let h = super::f32_to_bf16_rne(*src.add(i)).to_le_bytes();
            *dst.add(i * 2) = h[0];
            *dst.add(i * 2 + 1) = h[1];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quantize_f32_row_to_raw_q8_0_avx2(src: *const f32, dst: *mut u8, nb: usize) {
        let sign_bit = _mm256_set1_ps(-0.0);
        let half = _mm256_set1_ps(0.5);
        let c_min = _mm256_set1_epi32(-127);
        let c_max = _mm256_set1_epi32(127);
        for b in 0..nb {
            let s = src.add(b * 32);
            let v0 = _mm256_loadu_ps(s);
            let v1 = _mm256_loadu_ps(s.add(8));
            let v2 = _mm256_loadu_ps(s.add(16));
            let v3 = _mm256_loadu_ps(s.add(24));

            let mut m = _mm256_setzero_ps();
            m = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v0), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v1), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v2), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v3), m);
            let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)));

            let d = amax / 127.0;
            let d_h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(d));
            let d_u16 = (_mm_extract_epi16::<0>(d_h) as u16).to_le_bytes();
            let out = dst.add(b * 34);
            *out = d_u16[0];
            *out.add(1) = d_u16[1];

            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let vinv = _mm256_set1_ps(inv);

            let quant8 = |v: __m256| -> __m256i {
                let sc = _mm256_mul_ps(v, vinv);
                let sh = _mm256_or_ps(half, _mm256_and_ps(sc, sign_bit));
                let r = _mm256_cvttps_epi32(_mm256_add_ps(sc, sh));
                _mm256_max_epi32(c_min, _mm256_min_epi32(c_max, r))
            };
            let q0 = quant8(v0);
            let q1 = quant8(v1);
            let q2 = quant8(v2);
            let q3 = quant8(v3);

            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            _mm256_storeu_si256(out.add(2) as *mut __m256i, packed);
        }
    }
}

/// Computes `out[r - row_start] = dot(W[r], x)` for rows `row_start..row_end`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_row_range(
    ty: GgmlType,
    weights: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    x_f32: &[f32],
    x_q: &QuantInput,
    out: &mut [f32],
    caps: SimdCaps,
) {
    let row_stride = ty.row_bytes(cols);
    let n_rows = row_end.saturating_sub(row_start);
    if n_rows == 0 || row_stride == 0 || out.len() < n_rows {
        return;
    }
    let Some(need_bytes) = row_end.checked_mul(row_stride) else {
        return;
    };
    if weights.len() < need_bytes {
        return;
    }
    let need_q8_k = cols / 256;
    let need_q8_0 = cols / 32;
    if needs_q8_k(ty) {
        if x_q.q8_k.len() < need_q8_k {
            return;
        }
    } else if needs_q8_0(ty) {
        if x_q.q8_0.len() < need_q8_0 {
            return;
        }
    } else if matches!(ty, GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32) && x_f32.len() < cols {
        return;
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    let avx_len_ok = if needs_q8_k(ty) {
        x_q.q8_k.len() == need_q8_k
    } else if needs_q8_0(ty) {
        x_q.q8_0.len() == need_q8_0
    } else {
        true
    };
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c && avx_len_ok {
        let mut r = row_start;
        let use_vnni = caps.avx_vnni;
        match ty {
            GgmlType::Q8_0 => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_q8_0(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_0,
                            use_vnni,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_q8_0(w, &x_q.q8_0, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Q2K => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_q2_k(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_k,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_q2_k(w, &x_q.q8_k, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Q4K => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_q4_k(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_k,
                            use_vnni,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_q4_k(w, &x_q.q8_k, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Q5K => {
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_q5_k(w, &x_q.q8_k) };
                    r += 1;
                }
                return;
            }
            GgmlType::Q6K => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_q6_k(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_k,
                            use_vnni,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_q6_k(w, &x_q.q8_k, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Iq4Nl => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_iq4_nl(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_0,
                            use_vnni,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_iq4_nl(w, &x_q.q8_0, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Mxfp4 => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_mxfp4(
                            base.add(r * row_stride),
                            base.add((r + 1) * row_stride),
                            base.add((r + 2) * row_stride),
                            base.add((r + 3) * row_stride),
                            &x_q.q8_0,
                            use_vnni,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_mxfp4(w, &x_q.q8_0, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::Iq4Xs => {
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    out[r - row_start] = unsafe { simd_x86::dot_iq4_xs(w, &x_q.q8_k, use_vnni) };
                    r += 1;
                }
                return;
            }
            GgmlType::F16 => {
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) as *const u16 };
                    out[r - row_start] = unsafe { simd_x86::dot_f16_f32(w, x_f32.as_ptr(), cols) };
                    r += 1;
                }
                return;
            }
            GgmlType::Bf16 => {
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) as *const u16 };
                    out[r - row_start] = unsafe { simd_x86::dot_bf16_f32(w, x_f32.as_ptr(), cols) };
                    r += 1;
                }
                return;
            }
            GgmlType::F32 => {
                while r + 4 <= row_end {
                    let base = weights.as_ptr();
                    let res = unsafe {
                        simd_x86::matvec4_f32_avx2(
                            base.add(r * row_stride) as *const f32,
                            base.add((r + 1) * row_stride) as *const f32,
                            base.add((r + 2) * row_stride) as *const f32,
                            base.add((r + 3) * row_stride) as *const f32,
                            x_f32.as_ptr(),
                            cols,
                        )
                    };
                    let oi = r - row_start;
                    out[oi] = res[0];
                    out[oi + 1] = res[1];
                    out[oi + 2] = res[2];
                    out[oi + 3] = res[3];
                    r += 4;
                }
                while r < row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) as *const f32 };
                    out[r - row_start] = unsafe { simd_x86::dot_f32_avx2(w, x_f32.as_ptr(), cols) };
                    r += 1;
                }
                return;
            }
            _ => {}
        }
    }
    let _ = caps;

    // Portable fallback with hoisted type dispatch and 4-row activation reuse.
    let active_w = &weights[row_start * row_stride..row_end * row_stride];
    let dst = &mut out[..n_rows];
    match ty {
        GgmlType::Q8_0 => {
            let xq = &x_q.q8_0[..need_q8_0];
            let mut i = 0usize;
            while i + 4 <= n_rows {
                let res = matvec4_q8_0_scalar(
                    &active_w[i * row_stride..(i + 1) * row_stride],
                    &active_w[(i + 1) * row_stride..(i + 2) * row_stride],
                    &active_w[(i + 2) * row_stride..(i + 3) * row_stride],
                    &active_w[(i + 3) * row_stride..(i + 4) * row_stride],
                    xq,
                );
                dst[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            while i < n_rows {
                dst[i] = dot_q8_0_q8_0_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
                i += 1;
            }
        }
        GgmlType::Q4_0 => {
            let xq = &x_q.q8_0[..need_q8_0];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_q4_0_q8_0_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
            }
        }
        GgmlType::Q2K => {
            let xq = &x_q.q8_k[..need_q8_k];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_q2_k_q8_k_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
            }
        }
        GgmlType::Q4K => {
            let xq = &x_q.q8_k[..need_q8_k];
            let mut i = 0usize;
            while i + 4 <= n_rows {
                let res = matvec4_q4_k_scalar(
                    &active_w[i * row_stride..(i + 1) * row_stride],
                    &active_w[(i + 1) * row_stride..(i + 2) * row_stride],
                    &active_w[(i + 2) * row_stride..(i + 3) * row_stride],
                    &active_w[(i + 3) * row_stride..(i + 4) * row_stride],
                    xq,
                );
                dst[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            while i < n_rows {
                dst[i] = dot_q4_k_q8_k_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
                i += 1;
            }
        }
        GgmlType::Q5K => {
            let xq = &x_q.q8_k[..need_q8_k];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_q5_k_q8_k_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
            }
        }
        GgmlType::Q6K => {
            let xq = &x_q.q8_k[..need_q8_k];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_q6_k_q8_k_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
            }
        }
        GgmlType::Iq4Nl => {
            let xq = &x_q.q8_0[..need_q8_0];
            let mut i = 0usize;
            while i + 4 <= n_rows {
                let res = matvec4_iq4_nl_scalar(
                    &active_w[i * row_stride..(i + 1) * row_stride],
                    &active_w[(i + 1) * row_stride..(i + 2) * row_stride],
                    &active_w[(i + 2) * row_stride..(i + 3) * row_stride],
                    &active_w[(i + 3) * row_stride..(i + 4) * row_stride],
                    xq,
                );
                dst[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            while i < n_rows {
                dst[i] =
                    dot_iq4_nl_q8_0_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
                i += 1;
            }
        }
        GgmlType::Mxfp4 => {
            let xq = &x_q.q8_0[..need_q8_0];
            let mut i = 0usize;
            while i + 4 <= n_rows {
                let res = matvec4_mxfp4_scalar(
                    &active_w[i * row_stride..(i + 1) * row_stride],
                    &active_w[(i + 1) * row_stride..(i + 2) * row_stride],
                    &active_w[(i + 2) * row_stride..(i + 3) * row_stride],
                    &active_w[(i + 3) * row_stride..(i + 4) * row_stride],
                    xq,
                );
                dst[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            while i < n_rows {
                dst[i] = dot_mxfp4_q8_0_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
                i += 1;
            }
        }
        GgmlType::Iq4Xs => {
            let xq = &x_q.q8_k[..need_q8_k];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_iq4_xs_q8_k_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xq);
            }
        }
        GgmlType::F16 => {
            let xf = &x_f32[..cols];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f16_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xf);
            }
        }
        GgmlType::Bf16 => {
            let xf = &x_f32[..cols];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = dot_bf16_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xf);
            }
        }
        GgmlType::F32 => {
            let xf = &x_f32[..cols];
            let mut i = 0usize;
            while i + 4 <= n_rows {
                let res = matvec4_f32_scalar(
                    &active_w[i * row_stride..(i + 1) * row_stride],
                    &active_w[(i + 1) * row_stride..(i + 2) * row_stride],
                    &active_w[(i + 2) * row_stride..(i + 3) * row_stride],
                    &active_w[(i + 3) * row_stride..(i + 4) * row_stride],
                    xf,
                );
                dst[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            while i < n_rows {
                dst[i] = dot_f32_scalar(&active_w[i * row_stride..(i + 1) * row_stride], xf);
                i += 1;
            }
        }
        _ => {
            dst.fill(0.0);
        }
    }
}

/// Raw-pointer variant of `matmul_batch_row_range` for sound multi-threaded row partitioning
/// without creating overlapping `&mut [f32]` slices across workers.
///
/// # Safety
/// Caller must guarantee `out_ptr.add(t * out_stride + r)` is valid, aligned, and uniquely
/// written by this call for all `t in 0..x_f32s.len()` and `r in row_start..row_end`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_batch_row_range_ptr(
    ty: GgmlType,
    weights: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    x_f32s: &[&[f32]],
    x_qs: &[&QuantInput],
    out_ptr: *mut f32,
    out_stride: usize,
    caps: SimdCaps,
) {
    let batch = x_f32s.len();
    if batch == 0 || row_start >= row_end {
        return;
    }
    if batch == 1 {
        let len = row_end - row_start;
        let dst = unsafe { core::slice::from_raw_parts_mut(out_ptr.add(row_start), len) };
        matvec_row_range(
            ty, weights, cols, row_start, row_end, x_f32s[0], x_qs[0], dst, caps,
        );
        return;
    }

    let row_stride = ty.row_bytes(cols);

    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2
        && caps.fma
        && caps.f16c
        && matches!(
            ty,
            GgmlType::Iq4Nl | GgmlType::Mxfp4 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K
        )
    {
        let use_vnni = caps.avx_vnni;
        let mut t_base = 0usize;
        while t_base < batch {
            let chunk = (batch - t_base).min(8);
            if chunk == 1 {
                let len = row_end - row_start;
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        out_ptr.add(t_base * out_stride + row_start),
                        len,
                    )
                };
                matvec_row_range(
                    ty,
                    weights,
                    cols,
                    row_start,
                    row_end,
                    x_f32s[t_base],
                    x_qs[t_base],
                    dst,
                    caps,
                );
                t_base += 1;
                continue;
            }
            if matches!(ty, GgmlType::Q4K | GgmlType::Q6K) {
                let nb_k = cols / 256;
                let mut slices: [&[BlockQ8K]; 8] = [&[]; 8];
                for i in 0..chunk {
                    slices[i] = &x_qs[t_base + i].q8_k[..nb_k];
                }
                let active = &slices[..chunk];
                if ty == GgmlType::Q6K {
                    let mut tmp = [0.0f32; 8];
                    for r in row_start..row_end {
                        let w = unsafe { weights.as_ptr().add(r * row_stride) };
                        unsafe {
                            simd_x86::dot_q6_k_batch(w, active, &mut tmp[..chunk]);
                            for (i, &val) in tmp[..chunk].iter().enumerate() {
                                *out_ptr.add((t_base + i) * out_stride + r) = val;
                            }
                        }
                    }
                } else if chunk <= 4 {
                    let mut tmp = [0.0f32; 4];
                    for r in row_start..row_end {
                        let w = unsafe { weights.as_ptr().add(r * row_stride) };
                        unsafe {
                            simd_x86::dot_q4_k_batch4(w, active, &mut tmp, use_vnni);
                            for (i, &val) in tmp[..chunk].iter().enumerate() {
                                *out_ptr.add((t_base + i) * out_stride + r) = val;
                            }
                        }
                    }
                } else {
                    let mut tmp = [0.0f32; 8];
                    for r in row_start..row_end {
                        let w = unsafe { weights.as_ptr().add(r * row_stride) };
                        unsafe {
                            simd_x86::dot_q4_k_batch8(w, active, &mut tmp, use_vnni);
                            for (i, &val) in tmp[..chunk].iter().enumerate() {
                                *out_ptr.add((t_base + i) * out_stride + r) = val;
                            }
                        }
                    }
                }
            } else if chunk <= 4 {
                let nb_0 = cols / 32;
                let mut slices: [&[BlockQ8_0]; 4] = [&[]; 4];
                for i in 0..chunk {
                    slices[i] = &x_qs[t_base + i].q8_0[..nb_0];
                }
                let active = &slices[..chunk];
                let mut tmp = [0.0f32; 4];
                for r in row_start..row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    unsafe {
                        match ty {
                            GgmlType::Iq4Nl => {
                                simd_x86::dot_iq4_nl_batch4(w, active, &mut tmp, use_vnni)
                            }
                            GgmlType::Mxfp4 => {
                                simd_x86::dot_mxfp4_batch4(w, active, &mut tmp, use_vnni)
                            }
                            GgmlType::Q8_0 => {
                                simd_x86::dot_q8_0_batch4(w, active, &mut tmp, use_vnni)
                            }
                            _ => unreachable!(),
                        }
                        for (i, &val) in tmp[..chunk].iter().enumerate() {
                            *out_ptr.add((t_base + i) * out_stride + r) = val;
                        }
                    }
                }
            } else {
                let nb_0 = cols / 32;
                let mut slices: [&[BlockQ8_0]; 8] = [&[]; 8];
                for i in 0..chunk {
                    slices[i] = &x_qs[t_base + i].q8_0[..nb_0];
                }
                let active = &slices[..chunk];
                let mut tmp = [0.0f32; 8];
                for r in row_start..row_end {
                    let w = unsafe { weights.as_ptr().add(r * row_stride) };
                    unsafe {
                        match ty {
                            GgmlType::Iq4Nl => {
                                simd_x86::dot_iq4_nl_batch8(w, active, &mut tmp, use_vnni)
                            }
                            GgmlType::Mxfp4 => {
                                simd_x86::dot_mxfp4_batch8(w, active, &mut tmp, use_vnni)
                            }
                            GgmlType::Q8_0 => {
                                simd_x86::dot_q8_0_batch8(w, active, &mut tmp, use_vnni)
                            }
                            _ => unreachable!(),
                        }
                        for (i, &val) in tmp[..chunk].iter().enumerate() {
                            *out_ptr.add((t_base + i) * out_stride + r) = val;
                        }
                    }
                }
            }
            t_base += chunk;
        }
        return;
    }

    // Portable batched Q4_K / Q6_K / IQ4_NL / MXFP4 / Q8_0 path: unpack each weight row once
    // across up to 8 tokens.
    if matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q6K | GgmlType::Iq4Nl | GgmlType::Mxfp4 | GgmlType::Q8_0
    ) {
        let use_k = matches!(ty, GgmlType::Q4K | GgmlType::Q6K);
        let nb_k = cols / 256;
        let nb_0 = cols / 32;
        let mut t_base = 0usize;
        while t_base < batch {
            let chunk = (batch - t_base).min(8);
            let mut slices_k: [&[BlockQ8K]; 8] = [&[]; 8];
            let mut slices_0: [&[BlockQ8_0]; 8] = [&[]; 8];
            if use_k {
                for (dst, q) in slices_k.iter_mut().zip(&x_qs[t_base..t_base + chunk]) {
                    *dst = &q.q8_k[..nb_k];
                }
            } else {
                for (dst, q) in slices_0.iter_mut().zip(&x_qs[t_base..t_base + chunk]) {
                    *dst = &q.q8_0[..nb_0];
                }
            }
            let active_k = &slices_k[..chunk];
            let active_0 = &slices_0[..chunk];
            let mut tmp = [0.0f32; 8];
            for r in row_start..row_end {
                let w_row = &weights[r * row_stride..(r + 1) * row_stride];
                match ty {
                    GgmlType::Q4K => dot_q4_k_batch_scalar(w_row, active_k, &mut tmp[..chunk]),
                    GgmlType::Q6K => dot_q6_k_batch_scalar(w_row, active_k, &mut tmp[..chunk]),
                    GgmlType::Iq4Nl => dot_iq4_nl_batch_scalar(w_row, active_0, &mut tmp[..chunk]),
                    GgmlType::Mxfp4 => dot_mxfp4_batch_scalar(w_row, active_0, &mut tmp[..chunk]),
                    GgmlType::Q8_0 => dot_q8_0_batch_scalar(w_row, active_0, &mut tmp[..chunk]),
                    _ => unreachable!(),
                }
                for (i, &val) in tmp[..chunk].iter().enumerate() {
                    unsafe { *out_ptr.add((t_base + i) * out_stride + r) = val };
                }
            }
            t_base += chunk;
        }
        return;
    }

    let len = row_end - row_start;
    for t in 0..batch {
        let dst = unsafe {
            core::slice::from_raw_parts_mut(out_ptr.add(t * out_stride + row_start), len)
        };
        matvec_row_range(
            ty, weights, cols, row_start, row_end, x_f32s[t], x_qs[t], dst, caps,
        );
    }
}

/// Batched matrix-matrix multiply for rows `row_start..row_end`:
/// writes `out[t * out_stride + (r - row_start)] = dot(W[r], x[t])` for `t in 0..batch`.
/// Decodes each weight block once per chunk of up to 8 tokens for any `row_start`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_batch_row_range(
    ty: GgmlType,
    weights: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    x_f32s: &[&[f32]],
    x_qs: &[&QuantInput],
    out: &mut [f32],
    out_stride: usize,
    caps: SimdCaps,
) {
    let batch = x_f32s.len();
    if batch == 0 || row_start >= row_end || x_qs.len() < batch {
        return;
    }
    let len = row_end - row_start;
    let row_stride = ty.row_bytes(cols);
    if row_stride == 0 {
        return;
    }
    let Some(need_bytes) = row_end.checked_mul(row_stride) else {
        return;
    };
    if weights.len() < need_bytes {
        return;
    }
    let Some(need_out) = (batch - 1)
        .checked_mul(out_stride)
        .and_then(|o| o.checked_add(len))
    else {
        return;
    };
    if out.len() < need_out {
        return;
    }
    let need_q8_k = cols / 256;
    let need_q8_0 = cols / 32;
    if needs_q8_k(ty) {
        if x_qs[..batch].iter().any(|q| q.q8_k.len() < need_q8_k) {
            return;
        }
    } else if needs_q8_0(ty) {
        if x_qs[..batch].iter().any(|q| q.q8_0.len() < need_q8_0) {
            return;
        }
    } else if matches!(ty, GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32)
        && x_f32s[..batch].iter().any(|x| x.len() < cols)
    {
        return;
    }
    let sub_weights = &weights[row_start * row_stride..row_end * row_stride];
    unsafe {
        matmul_batch_row_range_ptr(
            ty,
            sub_weights,
            cols,
            0,
            len,
            x_f32s,
            x_qs,
            out.as_mut_ptr(),
            out_stride,
            caps,
        );
    }
}

/// Fast F16 <-> F32 attention helpers (AVX2+F16C accelerated when available).
pub fn dot_f16_vec(a_f16: &[u16], b_f32: &[f32], caps: SimdCaps) -> f32 {
    let len = a_f16.len().min(b_f32.len());
    if len == 0 {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        return unsafe { simd_x86::dot_f16_f32(a_f16.as_ptr(), b_f32.as_ptr(), len) };
    }
    let _ = caps;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (ac, ar) = a_f16[..len].as_chunks::<4>();
    let (bc, br) = b_f32[..len].as_chunks::<4>();
    for (a4, b4) in ac.iter().zip(bc) {
        s0 += f16_to_f32(a4[0]) * b4[0];
        s1 += f16_to_f32(a4[1]) * b4[1];
        s2 += f16_to_f32(a4[2]) * b4[2];
        s3 += f16_to_f32(a4[3]) * b4[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&a, &b) in ar.iter().zip(br) {
        s += f16_to_f32(a) * b;
    }
    s
}

pub fn axpy_f16_vec(dst: &mut [f32], src_f16: &[u16], scale: f32, caps: SimdCaps) {
    let len = dst.len().min(src_f16.len());
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        unsafe { simd_x86::axpy_f16_f32(dst.as_mut_ptr(), src_f16.as_ptr(), scale, len) };
        return;
    }
    let _ = caps;
    let (dc, dr) = dst[..len].as_chunks_mut::<4>();
    let (sc, sr) = src_f16[..len].as_chunks::<4>();
    for (d4, s4) in dc.iter_mut().zip(sc) {
        d4[0] += f16_to_f32(s4[0]) * scale;
        d4[1] += f16_to_f32(s4[1]) * scale;
        d4[2] += f16_to_f32(s4[2]) * scale;
        d4[3] += f16_to_f32(s4[3]) * scale;
    }
    for (d, &s) in dr.iter_mut().zip(sr) {
        *d += f16_to_f32(s) * scale;
    }
}

/// Computes up to 4 dot products `out[g] = dot(a_f16, qs[g])` while loading and converting
/// `a_f16` once, cutting GQA KV-cache memory bandwidth and F16 decode work by up to 4x.
pub fn dot_f16_vec_group4(a_f16: &[u16], qs: &[&[f32]], out: &mut [f32; 4], caps: SimdCaps) {
    let g_cnt = qs.len().min(4);
    if g_cnt == 0 {
        return;
    }
    let mut len = a_f16.len();
    for q in &qs[..g_cnt] {
        len = len.min(q.len());
    }
    if len == 0 {
        out[..g_cnt].fill(0.0);
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        let mut ptrs = [qs[0].as_ptr(); 4];
        for g in 1..g_cnt {
            ptrs[g] = qs[g].as_ptr();
        }
        unsafe { simd_x86::dot_f16_f32_group4(a_f16.as_ptr(), &ptrs, g_cnt, len, out) };
        return;
    }
    let _ = caps;
    let mut s = [0.0f32; 4];
    let mut i = 0usize;
    let mut kf = [0.0f32; 16];
    if g_cnt == 4 {
        let (q0, q1, q2, q3) = (qs[0], qs[1], qs[2], qs[3]);
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        while i + 16 <= len {
            for j in 0..16 {
                kf[j] = f16_to_f32(a_f16[i + j]);
            }
            let (p0, p1, p2, p3) = (
                &q0[i..i + 16],
                &q1[i..i + 16],
                &q2[i..i + 16],
                &q3[i..i + 16],
            );
            for j in 0..16 {
                let kv = kf[j];
                s0 += kv * p0[j];
                s1 += kv * p1[j];
                s2 += kv * p2[j];
                s3 += kv * p3[j];
            }
            i += 16;
        }
        while i < len {
            let fv = f16_to_f32(a_f16[i]);
            s0 += fv * q0[i];
            s1 += fv * q1[i];
            s2 += fv * q2[i];
            s3 += fv * q3[i];
            i += 1;
        }
        out[0] = s0;
        out[1] = s1;
        out[2] = s2;
        out[3] = s3;
        return;
    }
    while i + 16 <= len {
        for j in 0..16 {
            kf[j] = f16_to_f32(a_f16[i + j]);
        }
        for g in 0..g_cnt {
            let qg = &qs[g][i..i + 16];
            let mut acc = 0.0f32;
            for j in 0..16 {
                acc += kf[j] * qg[j];
            }
            s[g] += acc;
        }
        i += 16;
    }
    while i < len {
        let fv = f16_to_f32(a_f16[i]);
        for g in 0..g_cnt {
            s[g] += fv * qs[g][i];
        }
        i += 1;
    }
    out[..g_cnt].copy_from_slice(&s[..g_cnt]);
}

/// Accumulates `dsts[g][i] += scales[g] * f16_to_f32(src_f16[i])` for up to 4 GQA heads while
/// loading and converting `src_f16` once.
pub fn axpy_f16_vec_group4(
    dsts: &mut [&mut [f32]],
    src_f16: &[u16],
    scales: &[f32; 4],
    caps: SimdCaps,
) {
    let g_cnt = dsts.len().min(4);
    if g_cnt == 0 {
        return;
    }
    let mut len = src_f16.len();
    for d in &dsts[..g_cnt] {
        len = len.min(d.len());
    }
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        let mut ptrs = [dsts[0].as_mut_ptr(); 4];
        for g in 1..g_cnt {
            ptrs[g] = dsts[g].as_mut_ptr();
        }
        unsafe { simd_x86::axpy_f16_f32_group4(&ptrs, g_cnt, src_f16.as_ptr(), scales, len) };
        return;
    }
    let _ = caps;
    let mut i = 0usize;
    let mut vf = [0.0f32; 16];
    if g_cnt == 4 {
        let (sc0, sc1, sc2, sc3) = (scales[0], scales[1], scales[2], scales[3]);
        let (first, rest) = dsts.split_at_mut(1);
        let (second, rest) = rest.split_at_mut(1);
        let (third, fourth) = rest.split_at_mut(1);
        let (d0, d1, d2, d3) = (
            &mut first[0][..len],
            &mut second[0][..len],
            &mut third[0][..len],
            &mut fourth[0][..len],
        );
        while i + 16 <= len {
            for j in 0..16 {
                vf[j] = f16_to_f32(src_f16[i + j]);
            }
            for j in 0..16 {
                let v = vf[j];
                d0[i + j] += v * sc0;
                d1[i + j] += v * sc1;
                d2[i + j] += v * sc2;
                d3[i + j] += v * sc3;
            }
            i += 16;
        }
        while i < len {
            let fv = f16_to_f32(src_f16[i]);
            d0[i] += fv * sc0;
            d1[i] += fv * sc1;
            d2[i] += fv * sc2;
            d3[i] += fv * sc3;
            i += 1;
        }
        return;
    }
    while i + 16 <= len {
        for j in 0..16 {
            vf[j] = f16_to_f32(src_f16[i + j]);
        }
        for g in 0..g_cnt {
            let sc = scales[g];
            if sc != 0.0 {
                let dg = &mut dsts[g][i..i + 16];
                for j in 0..16 {
                    dg[j] += vf[j] * sc;
                }
            }
        }
        i += 16;
    }
    while i < len {
        let fv = f16_to_f32(src_f16[i]);
        for g in 0..g_cnt {
            dsts[g][i] += fv * scales[g];
        }
        i += 1;
    }
}

pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16], caps: SimdCaps) {
    let len = src.len().min(dst.len());
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        unsafe { simd_x86::convert_f32_to_f16_slice(src.as_ptr(), dst.as_mut_ptr(), len) };
        return;
    }
    let _ = caps;
    let (sc, sr) = src[..len].as_chunks::<4>();
    let (dc, dr) = dst[..len].as_chunks_mut::<4>();
    for (s4, d4) in sc.iter().zip(dc) {
        d4[0] = crate::math::f32_to_f16(s4[0]);
        d4[1] = crate::math::f32_to_f16(s4[1]);
        d4[2] = crate::math::f32_to_f16(s4[2]);
        d4[3] = crate::math::f32_to_f16(s4[3]);
    }
    for (&s, d) in sr.iter().zip(dr) {
        *d = crate::math::f32_to_f16(s);
    }
}

/// Converts a single `f32` to IEEE-754 `bf16` using round-to-nearest-even with quiet-NaN preservation.
#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let is_nan = (bits & 0x7FFF_FFFF) > 0x7F80_0000;
    let hi = (bits >> 16) as u16;
    let lsb = (bits >> 16) & 1;
    let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
    if is_nan { hi | 0x0040 } else { rounded }
}

/// Converts `src` floats into little-endian `bf16` bytes (`dst.len() >= src.len() * 2`),
/// bit-exact with [`f32_to_bf16_rne`] (AVX2-accelerated on x86-64).
pub fn f32_slice_to_bf16_le(src: &[f32], dst: &mut [u8], caps: SimdCaps) {
    let len = src.len().min(dst.len() / 2);
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 {
        unsafe { simd_x86::convert_f32_to_bf16_le_avx2(src.as_ptr(), dst.as_mut_ptr(), len) };
        return;
    }
    let _ = caps;
    let (s_chunks, s_rem) = src[..len].as_chunks::<4>();
    let (d_chunks, d_rem) = dst[..len * 2].as_chunks_mut::<8>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let h0 = f32_to_bf16_rne(sc[0]).to_le_bytes();
        let h1 = f32_to_bf16_rne(sc[1]).to_le_bytes();
        let h2 = f32_to_bf16_rne(sc[2]).to_le_bytes();
        let h3 = f32_to_bf16_rne(sc[3]).to_le_bytes();
        dc[0] = h0[0];
        dc[1] = h0[1];
        dc[2] = h1[0];
        dc[3] = h1[1];
        dc[4] = h2[0];
        dc[5] = h2[1];
        dc[6] = h3[0];
        dc[7] = h3[1];
    }
    for (j, &v) in s_rem.iter().enumerate() {
        let h = f32_to_bf16_rne(v).to_le_bytes();
        d_rem[j * 2] = h[0];
        d_rem[j * 2 + 1] = h[1];
    }
}

#[inline(always)]
fn round_f32_to_i8_q8(v: f32) -> i8 {
    let q = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    q.clamp(-127, 127) as i8
}

/// Quantizes `src` (`nb * 32` floats) into raw GGML `Q8_0` blocks (`nb * 34` bytes: 2-byte F16
/// scale + 32 `i8` weights) using caller-owned scratch slices with zero heap allocations.
pub fn quantize_f32_row_to_raw_q8_0(
    src: &[f32],
    dst_q8: &mut [u8],
    d_vals: &mut [f32],
    d_f16: &mut [u16],
    caps: SimdCaps,
) {
    let nb = (src.len() / 32).min(dst_q8.len() / 34);
    if nb == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        unsafe {
            simd_x86::quantize_f32_row_to_raw_q8_0_avx2(src.as_ptr(), dst_q8.as_mut_ptr(), nb)
        };
        return;
    }
    let _ = (d_vals, d_f16, caps);
    let (s_blks, _) = src[..nb * 32].as_chunks::<32>();
    let (d_blks, _) = dst_q8[..nb * 34].as_chunks_mut::<34>();
    for (blk, dst) in s_blks.iter().zip(d_blks.iter_mut()) {
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for c in blk.as_chunks::<4>().0 {
            let a0 = c[0].abs();
            let a1 = c[1].abs();
            let a2 = c[2].abs();
            let a3 = c[3].abs();
            if a0 > m0 {
                m0 = a0;
            }
            if a1 > m1 {
                m1 = a1;
            }
            if a2 > m2 {
                m2 = a2;
            }
            if a3 > m3 {
                m3 = a3;
            }
        }
        let dv = m0.max(m1).max(m2.max(m3)) / 127.0;
        let df = crate::math::f32_to_f16(dv);
        let fb = df.to_le_bytes();
        dst[0] = fb[0];
        dst[1] = fb[1];
        let inv = if dv > 0.0 { 1.0 / dv } else { 0.0 };
        for (d_out, &v) in dst[2..34].iter_mut().zip(blk) {
            *d_out = round_f32_to_i8_q8(v * inv) as u8;
        }
    }
}

/// Fast F32 dot product (AVX2+FMA accelerated when available).
#[inline]
pub fn dot_f32_vec(a: &[f32], b: &[f32], caps: SimdCaps) -> f32 {
    let len = a.len().min(b.len());
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        return unsafe { simd_x86::dot_f32_avx2(a.as_ptr(), b.as_ptr(), len) };
    }
    let _ = caps;
    let (a_chunks, a_rem) = a[..len].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..len].as_chunks::<4>();
    let mut acc = [0.0f32; 4];
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        for j in 0..4 {
            acc[j] += ac[j] * bc[j];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&av, &bv) in a_rem.iter().zip(b_rem) {
        sum += av * bv;
    }
    sum
}

/// Computes the dot product of a `Q8_0` quantized row against an `f32` vector directly,
/// without materializing a dequantized intermediate buffer.
#[inline]
pub fn dot_q8_0_f32(w_row: &[u8], x: &[f32], caps: SimdCaps) -> f32 {
    let nb = (x.len() / 32).min(w_row.len() / 34);
    if nb == 0 {
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma && caps.f16c {
        return unsafe { simd_x86::dot_q8_0_f32_avx2(w_row.as_ptr(), x.as_ptr(), nb * 32) };
    }
    let _ = caps;
    let mut total = 0.0f32;
    for (blk, xb) in w_row[..nb * 34]
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x[..nb * 32].as_chunks::<32>().0.iter())
    {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (q_chunks, _) = blk[2..34].as_chunks::<4>();
        let (x_chunks, _) = xb.as_chunks::<4>();
        let mut acc = [0.0f32; 4];
        for (qc, xc) in q_chunks.iter().zip(x_chunks) {
            for j in 0..4 {
                acc[j] += (qc[j] as i8 as f32) * xc[j];
            }
        }
        total += d * ((acc[0] + acc[1]) + (acc[2] + acc[3]));
    }
    total
}

/// Computes the dot product of a single encoded tensor row (`ty`, `w_row`) with `x` directly,
/// avoiding intermediate dequantization buffers for `Q8_0`, `F16`, `Bf16`, and `F32`.
#[inline]
pub fn dot_row_f32(ty: GgmlType, w_row: &[u8], x: &[f32], caps: SimdCaps) -> f32 {
    let len = x.len();
    if len == 0 || w_row.len() < ty.row_bytes(len) {
        return 0.0;
    }
    match ty {
        GgmlType::Q8_0 => dot_q8_0_f32(w_row, x, caps),
        GgmlType::F32 => {
            if (w_row.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>()) {
                let wf = unsafe { core::slice::from_raw_parts(w_row.as_ptr() as *const f32, len) };
                dot_f32_vec(wf, x, caps)
            } else {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (w_chunks, _) = w_row[..len * 4].as_chunks::<16>();
                let (x_chunks, x_rem) = x.as_chunks::<4>();
                for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                    s0 += f32::from_le_bytes([wc[0], wc[1], wc[2], wc[3]]) * xc[0];
                    s1 += f32::from_le_bytes([wc[4], wc[5], wc[6], wc[7]]) * xc[1];
                    s2 += f32::from_le_bytes([wc[8], wc[9], wc[10], wc[11]]) * xc[2];
                    s3 += f32::from_le_bytes([wc[12], wc[13], wc[14], wc[15]]) * xc[3];
                }
                let mut sum = (s0 + s1) + (s2 + s3);
                let base = x_chunks.len() * 4;
                for (j, &xv) in x_rem.iter().enumerate() {
                    let o = (base + j) * 4;
                    sum += f32::from_le_bytes([w_row[o], w_row[o + 1], w_row[o + 2], w_row[o + 3]])
                        * xv;
                }
                sum
            }
        }
        GgmlType::F16 => {
            if (w_row.as_ptr() as usize).is_multiple_of(core::mem::align_of::<u16>()) {
                let wh = unsafe { core::slice::from_raw_parts(w_row.as_ptr() as *const u16, len) };
                dot_f16_vec(wh, x, caps)
            } else {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (w_chunks, _) = w_row[..len * 2].as_chunks::<8>();
                let (x_chunks, x_rem) = x.as_chunks::<4>();
                for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                    s0 += f16_to_f32(u16::from_le_bytes([wc[0], wc[1]])) * xc[0];
                    s1 += f16_to_f32(u16::from_le_bytes([wc[2], wc[3]])) * xc[1];
                    s2 += f16_to_f32(u16::from_le_bytes([wc[4], wc[5]])) * xc[2];
                    s3 += f16_to_f32(u16::from_le_bytes([wc[6], wc[7]])) * xc[3];
                }
                let mut sum = (s0 + s1) + (s2 + s3);
                let base = x_chunks.len() * 4;
                for (j, &xv) in x_rem.iter().enumerate() {
                    let o = (base + j) * 2;
                    sum += f16_to_f32(u16::from_le_bytes([w_row[o], w_row[o + 1]])) * xv;
                }
                sum
            }
        }
        GgmlType::Bf16 => {
            #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
            if caps.avx2
                && caps.fma
                && caps.f16c
                && (w_row.as_ptr() as usize).is_multiple_of(core::mem::align_of::<u16>())
            {
                return unsafe {
                    simd_x86::dot_bf16_f32(w_row.as_ptr() as *const u16, x.as_ptr(), len)
                };
            }
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (w_chunks, _) = w_row[..len * 2].as_chunks::<8>();
            let (x_chunks, x_rem) = x.as_chunks::<4>();
            for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                s0 += f32::from_bits((u16::from_le_bytes([wc[0], wc[1]]) as u32) << 16) * xc[0];
                s1 += f32::from_bits((u16::from_le_bytes([wc[2], wc[3]]) as u32) << 16) * xc[1];
                s2 += f32::from_bits((u16::from_le_bytes([wc[4], wc[5]]) as u32) << 16) * xc[2];
                s3 += f32::from_bits((u16::from_le_bytes([wc[6], wc[7]]) as u32) << 16) * xc[3];
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            let base = x_chunks.len() * 4;
            for (j, &xv) in x_rem.iter().enumerate() {
                let o = (base + j) * 2;
                sum += f32::from_bits((u16::from_le_bytes([w_row[o], w_row[o + 1]]) as u32) << 16)
                    * xv;
            }
            sum
        }
        _ => {
            // Zero-allocation block-tiled dequantize + dot across arbitrary row lengths using a
            // 1 KiB L1-resident stack tile (`256` elements = 1 super-block or 8 x 32-element blocks).
            let bs = ty.block_size();
            let ts = ty.type_size();
            let total_blocks = len / bs;
            if total_blocks == 0 {
                return 0.0;
            }
            let blocks_per_tile = (256 / bs).max(1);
            let mut tmp = [0.0f32; 256];
            let mut sum = 0.0f32;
            let mut b_done = 0usize;
            while b_done < total_blocks {
                let b_take = (total_blocks - b_done).min(blocks_per_tile);
                let elem_off = b_done * bs;
                let elem_cnt = b_take * bs;
                let byte_off = b_done * ts;
                let byte_cnt = b_take * ts;
                dequantize_row(
                    ty,
                    &w_row[byte_off..byte_off + byte_cnt],
                    &mut tmp[..elem_cnt],
                );
                sum += dot_f32_vec(&tmp[..elem_cnt], &x[elem_off..elem_off + elem_cnt], caps);
                b_done += b_take;
            }
            sum
        }
    }
}

pub fn needs_q8_k(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs
    )
}

pub fn needs_q8_0(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Iq4Nl | GgmlType::Mxfp4
    )
}
