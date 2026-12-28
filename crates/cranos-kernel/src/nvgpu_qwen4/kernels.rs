use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_kernels::NvKernelBlob;
use crate::{cpu, nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::GgmlType;

use super::vram::{ChainBuilder, wr32, wr64};

pub(crate) const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0
pub(super) const GRAPH_CACHE_SLOTS: usize = 6;
pub(super) const HC_COUNT: usize = 4;
pub(super) const MAX_BATCH: usize = 8;
pub(super) const MTP_HEAD_SLOT: usize = 76;
pub(super) const MAX_UNIQ_EXP: usize = 64;
pub(super) const QMD_GRID_X_OFF: usize = 48; // CTA_RASTER_WIDTH MW(415:384)
pub(crate) const QMD_REL0_PAYLOAD_OFF: usize = 100; // RELEASE0_PAYLOAD MW(831:800)
pub(super) const CBUF_GRID_X_OFF: usize = 256 + 0x0C; // %nctaid.x
#[derive(Clone, Copy)]
pub(crate) struct DenseMat {
    pub(crate) qs: u64,
    pub(crate) ds: u64,
    pub(crate) is_q4: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct DenseMmKernels {
    pub(crate) mm_q8_b: u64,
    pub(crate) mm_q4_b: u64,
    pub(crate) mm_q4_16r: u64,
    pub(crate) mm_q4_8r: u64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn push_mm_dense_qmd(
    cb: &mut ChainBuilder<'_>,
    mk: DenseMmKernels,
    mat: DenseMat,
    xqs: u64,
    xds: u64,
    xdsum: u64,
    out: u64,
    rows: u32,
    cols: u32,
    b: u32,
) -> usize {
    if mat.is_q4 {
        let mut p = [0u8; 60];
        wr64(&mut p, 0, mat.qs);
        wr64(&mut p, 8, mat.ds);
        wr64(&mut p, 16, xqs);
        wr64(&mut p, 24, xds);
        wr64(&mut p, 32, xdsum);
        wr64(&mut p, 40, out);
        wr32(&mut p, 48, rows);
        wr32(&mut p, 52, cols);
        wr32(&mut p, 56, b);
        if b == 1 {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B,
                mk.mm_q4_b,
                rows.div_ceil(8),
                128,
                &p,
            )
        } else if rows <= 512 && cols >= 2048 {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B_8R,
                mk.mm_q4_8r,
                rows.div_ceil(8),
                256,
                &p,
            )
        } else if rows < 12288 {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B_16R,
                mk.mm_q4_16r,
                rows.div_ceil(16),
                128,
                &p,
            )
        } else {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B,
                mk.mm_q4_b,
                rows.div_ceil(32),
                128,
                &p,
            )
        }
    } else {
        let gx = if b == 1 {
            rows.div_ceil(8)
        } else {
            rows.div_ceil(16)
        };
        let mut p = [0u8; 52];
        wr64(&mut p, 0, mat.qs);
        wr64(&mut p, 8, mat.ds);
        wr64(&mut p, 16, xqs);
        wr64(&mut p, 24, xds);
        wr64(&mut p, 32, out);
        wr32(&mut p, 40, rows);
        wr32(&mut p, 44, cols);
        wr32(&mut p, 48, b);
        cb.push(&qk2::K_MATMUL_Q8_0_DP4A_B, mk.mm_q8_b, gx, 128, &p)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Q4Kernels {
    pub(super) init_hc_b: u64,
    pub(super) hc_norm_q_b: u64,
    pub(super) hc_lo_silu_q_b: u64,
    pub(super) hc_pre_mix_q_b: u64,
    pub(super) hc_combine_b: u64,
    pub(super) hc_combine_nq_b: u64,
    pub(super) ple_conv_b: u64,
    pub(super) gdn_conv_b: u64,
    pub(super) gdn_step_b: u64,
    pub(super) qsa_norm_rope_b: u64,
    pub(super) qsa_attn_b: u64,
    pub(super) qsa_attn_sk_part: u64,
    pub(super) qsa_attn_sk_reduce: u64,
    pub(super) idx_pool_upd_b: u64,
    pub(super) idx_score_b: u64,
    pub(super) idx_top_b: u64,
    pub(super) router_top8_b: u64,
    pub(super) argmax_b: u64,
    pub(super) rmsnorm_q_b: u64,
    pub(super) repack_q4: u64,
    pub(super) quant_q8_rows: u64,
    pub(super) mm: DenseMmKernels,
    pub(super) mm_bf16_b: u64,
    pub(super) mm_bf16_b_sk4: u64,
    pub(super) moe_q4k_gu: u64,
    pub(super) moe_q4k_dn: u64,
    pub(super) moe_q5k_gu: u64,
    pub(super) moe_q5k_dn: u64,
    pub(super) moe_q2k_gu: u64,
    pub(super) moe_q2k_dn: u64,
    pub(super) moe_q6k_gu: u64,
    pub(super) moe_q6k_dn: u64,
    pub(super) moe_q8raw_gu: u64,
    pub(super) moe_q8raw_dn: u64,
    pub(super) moe_iq4xs_gu: u64,
    pub(super) moe_iq4xs_dn: u64,
    pub(super) silu_mul_q_slot: u64,
    pub(super) swiglu_ilv_q: u64,
    pub(super) f32_add_b: u64,
}

impl Q4Kernels {
    pub(super) const BLOBS: [&'static NvKernelBlob; 41] = [
        &qkb::K_Q4_INIT_HC_B,
        &qkb::K_Q4_HC_NORM_QUANT_B,
        &qkb::K_Q4_HC_LO_SILU_QUANT_B,
        &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
        &qkb::K_Q4_HC_COMBINE_B,
        &qkb::K_Q4_HC_COMBINE_NORM_QUANT_B,
        &qkb::K_Q4_PLE_GATE_CONV_ADD_B,
        &qkb::K_Q4_GDN_CONV_SILU_B,
        &qk2::K_Q4_GDN_STEP_B,
        &qkb::K_Q4_QSA_NORM_ROPE_KV_B,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_B,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE,
        &qkb::K_Q4_IDX_POOL_UPDATE_B,
        &qkb::K_Q4_IDX_SCORE_POOLS_B,
        &qkb::K_Q4_IDX_TOP_POOLS_B,
        &qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B,
        &qkb::K_Q4_ARGMAX_F32_B,
        &qkb::K_Q4_RMSNORM_QUANT_B,
        &qk2::K_REPACK_Q8_0_TO_Q4_0,
        &qk2::K_Q4_QUANT_Q8_0_ROWS,
        &qk2::K_MATMUL_Q8_0_DP4A_B,
        &qk2::K_MATMUL_Q4_0_DP4A_B,
        &qk2::K_MATMUL_Q4_0_DP4A_B_16R,
        &qk2::K_MATMUL_Q4_0_DP4A_B_8R,
        &qk2::K_MATMUL_BF16_B,
        &qk2::K_MATMUL_BF16_B_SK4,
        &qk2::K_MOE_Q4_K_GU_SLOT,
        &qk2::K_MOE_Q4_K_DN_SLOT,
        &qk2::K_MOE_Q5_K_GU_SLOT,
        &qk2::K_MOE_Q5_K_DN_SLOT,
        &qk2::K_MOE_Q2_K_GU_SLOT,
        &qk2::K_MOE_Q2_K_DN_SLOT,
        &qk2::K_MOE_Q6_K_GU_SLOT,
        &qk2::K_MOE_Q6_K_DN_SLOT,
        &qk2::K_MOE_Q8_0_RAW_GU_SLOT,
        &qk2::K_MOE_Q8_0_RAW_DN_SLOT,
        &qk2::K_MOE_IQ4_XS_GU_SLOT,
        &qk2::K_MOE_IQ4_XS_DN_SLOT,
        &qk2::K_Q4_SILU_MUL_QUANT_SLOT,
        &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
    ];

    pub(super) fn from_addrs(v: &[u64], f32_add_b: u64) -> Self {
        Self {
            init_hc_b: v[0],
            hc_norm_q_b: v[1],
            hc_lo_silu_q_b: v[2],
            hc_pre_mix_q_b: v[3],
            hc_combine_b: v[4],
            hc_combine_nq_b: v[5],
            ple_conv_b: v[6],
            gdn_conv_b: v[7],
            gdn_step_b: v[8],
            qsa_norm_rope_b: v[9],
            qsa_attn_b: v[10],
            qsa_attn_sk_part: v[11],
            qsa_attn_sk_reduce: v[12],
            idx_pool_upd_b: v[13],
            idx_score_b: v[14],
            idx_top_b: v[15],
            router_top8_b: v[16],
            argmax_b: v[17],
            rmsnorm_q_b: v[18],
            repack_q4: v[19],
            quant_q8_rows: v[20],
            mm: DenseMmKernels {
                mm_q8_b: v[21],
                mm_q4_b: v[22],
                mm_q4_16r: v[23],
                mm_q4_8r: v[24],
            },
            mm_bf16_b: v[25],
            mm_bf16_b_sk4: v[26],
            moe_q4k_gu: v[27],
            moe_q4k_dn: v[28],
            moe_q5k_gu: v[29],
            moe_q5k_dn: v[30],
            moe_q2k_gu: v[31],
            moe_q2k_dn: v[32],
            moe_q6k_gu: v[33],
            moe_q6k_dn: v[34],
            moe_q8raw_gu: v[35],
            moe_q8raw_dn: v[36],
            moe_iq4xs_gu: v[37],
            moe_iq4xs_dn: v[38],
            silu_mul_q_slot: v[39],
            swiglu_ilv_q: v[40],
            f32_add_b,
        }
    }

    pub(super) fn upload_step(
        st: &mut ComputeState,
        addrs: &mut Vec<u64>,
        deadline: u64,
    ) -> Result<Option<Self>, String> {
        while addrs.len() < Self::BLOBS.len() {
            let va = st.upload_kernel_blob(Self::BLOBS[addrs.len()])?;
            addrs.push(va);
            if cpu::now_nanos() >= deadline {
                return Ok(None);
            }
        }
        let f32_add_b = st.upload_kernel_blob(&qk2::K_Q4_F32_ADD_B)?;
        Ok(Some(Self::from_addrs(addrs, f32_add_b)))
    }

    pub(super) fn moe_gu(
        &self,
        ty: GgmlType,
        ncols: u32,
    ) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_GU_SLOT, self.moe_q4k_gu, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_GU_SLOT, self.moe_q5k_gu, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_GU_SLOT, self.moe_q2k_gu, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_GU_SLOT, self.moe_q6k_gu, ncols / 256, 4),
            GgmlType::Q8_0 => (
                &qk2::K_MOE_Q8_0_RAW_GU_SLOT,
                self.moe_q8raw_gu,
                ncols / 32,
                4,
            ),
            GgmlType::Iq4Xs => (
                &qk2::K_MOE_IQ4_XS_GU_SLOT,
                self.moe_iq4xs_gu,
                ncols / 256,
                16,
            ),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }

    pub(super) fn moe_dn(
        &self,
        ty: GgmlType,
        ncols: u32,
    ) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_DN_SLOT, self.moe_q4k_dn, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_DN_SLOT, self.moe_q5k_dn, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_DN_SLOT, self.moe_q2k_dn, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_DN_SLOT, self.moe_q6k_dn, ncols / 256, 4),
            GgmlType::Q8_0 => (
                &qk2::K_MOE_Q8_0_RAW_DN_SLOT,
                self.moe_q8raw_dn,
                ncols / 32,
                4,
            ),
            GgmlType::Iq4Xs => (
                &qk2::K_MOE_IQ4_XS_DN_SLOT,
                self.moe_iq4xs_dn,
                ncols / 256,
                16,
            ),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }
}
