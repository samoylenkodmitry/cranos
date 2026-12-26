use cranos_llm::quant::{QuantInput, matmul_batch_row_range, matvec_row_range};
use cranos_llm::{GgmlType, SimdCaps};

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0
    }
}

fn fill_blocks(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let blk_bytes = ty.row_bytes(256);
    let n_blk = rows * (cols / 256);
    let mut buf = vec![0u8; n_blk * blk_bytes];
    for b in 0..n_blk {
        let dst = &mut buf[b * blk_bytes..(b + 1) * blk_bytes];
        for byte in dst.iter_mut() {
            *byte = (rng.next_u32() & 0xFF) as u8;
        }
        // Keep IEEE f16 block scales finite and modest (~0.015625 / ~0.0078125).
        let d_bits: u16 = 0x2400 | ((rng.next_u32() & 0x03FF) as u16);
        let dmin_bits: u16 = 0x2000 | ((rng.next_u32() & 0x03FF) as u16);
        match ty {
            GgmlType::Q4K | GgmlType::Q5K => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q2K => {
                dst[80..82].copy_from_slice(&d_bits.to_le_bytes());
                dst[82..84].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q6K => {
                dst[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::Iq4Xs => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    buf
}

#[test]
fn simd_kquant_matvec_matches_scalar() {
    let cols = 512usize;
    let rows = 12usize;
    let row_start = 1usize;
    let row_end = 12usize; // 11 rows: exercises two 4-row matvec4 tiles plus 3 tail rows.
    let mut rng = Lcg(0xC4A0_51AD);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut x_q = QuantInput::with_max_dim(cols);
    x_q.prepare_q8_k(&x);
    let mut x_q_fast = QuantInput::with_max_dim(cols);
    let scalar_caps = SimdCaps::default();
    let simd_caps = SimdCaps::detect();
    x_q_fast.prepare_q8_k_fast(&x, simd_caps);
    assert_eq!(x_q.q8_k.len(), x_q_fast.q8_k.len());
    for (a, b) in x_q.q8_k.iter().zip(x_q_fast.q8_k.iter()) {
        assert_eq!(a.d.to_bits(), b.d.to_bits(), "prepare_q8_k_fast scale mismatch");
        assert_eq!(a.qs, b.qs, "prepare_q8_k_fast quantized bytes mismatch");
        assert_eq!(a.bsums, b.bsums, "prepare_q8_k_fast bsums mismatch");
    }

    for (idx, ty) in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q2K,
        GgmlType::Iq4Xs,
    ]
    .into_iter()
    .enumerate()
    {
        let weights = fill_blocks(ty, rows, cols, 0x100 + idx as u64);
        let mut out_ref = vec![0.0f32; row_end - row_start];
        let mut out_simd = vec![0.0f32; row_end - row_start];
        matvec_row_range(ty, &weights, cols, row_start, row_end, &x, &x_q, &mut out_ref, scalar_caps);
        matvec_row_range(ty, &weights, cols, row_start, row_end, &x, &x_q, &mut out_simd, simd_caps);
        let max_err = out_ref
            .iter()
            .zip(out_simd.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "{ty:?} SIMD mismatch: max_err={max_err} ref={out_ref:?} simd={out_simd:?}"
        );
    }
}

#[test]
fn simd_kquant_matmul_batch_matches_scalar() {
    let cols = 512usize;
    let rows = 14usize;
    let row_start = 3usize;
    let row_end = 11usize;
    let n_rows = row_end - row_start;
    let mut rng = Lcg(0xB47C_4001);
    let max_batch = 9usize;
    let xs: Vec<Vec<f32>> = (0..max_batch)
        .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
        .collect();
    let scalar_caps = SimdCaps::default();
    let simd_caps = SimdCaps::detect();
    let x_qs: Vec<QuantInput> = xs
        .iter()
        .map(|x| {
            let mut q = QuantInput::with_max_dim(cols);
            q.prepare_q8_k_fast(x, simd_caps);
            q
        })
        .collect();

    for (idx, ty) in [GgmlType::Q4K, GgmlType::Q6K].into_iter().enumerate() {
        let weights = fill_blocks(ty, rows, cols, 0x900 + idx as u64);
        for batch in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            let x_f32_refs: Vec<&[f32]> = xs[..batch].iter().map(Vec::as_slice).collect();
            let x_q_refs: Vec<&QuantInput> = x_qs[..batch].iter().collect();
            let mut out_batch = vec![0.0f32; batch * n_rows];
            matmul_batch_row_range(
                ty,
                &weights,
                cols,
                row_start,
                row_end,
                &x_f32_refs,
                &x_q_refs,
                &mut out_batch,
                n_rows,
                simd_caps,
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
                let got = &out_batch[t * n_rows..(t + 1) * n_rows];
                let max_err = ref_row
                    .iter()
                    .zip(got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-3,
                    "{ty:?} batch={batch} tok={t} row_start={row_start} mismatch: max_err={max_err}"
                );
            }
        }
    }
}
