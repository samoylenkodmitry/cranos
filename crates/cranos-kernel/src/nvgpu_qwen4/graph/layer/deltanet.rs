use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};

use super::super::super::kernels::DenseMat;
use super::super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::super::ops::GraphEmitCtx;

pub(super) struct DeltaNetSpec {
    pub(super) qkvz: DenseMat,
    pub(super) ba: u64,
    pub(super) conv: u64,
    pub(super) dt: u64,
    pub(super) sa: u64,
    pub(super) norm: u64,
    pub(super) out: DenseMat,
    pub(super) cstate: u64,
    pub(super) sstate: u64,
    pub(super) save_qkvz: u64,
    pub(super) save_conv: u64,
    pub(super) save_ba: u64,
}

impl GraphEmitCtx<'_> {
    pub(super) fn emit_deltanet_mixer(&self, cb: &mut ChainBuilder<'_>, spec: DeltaNetSpec) {
        let a = &self.eng.a;
        let q4k = self.eng.q4k;
        self.push_mm_dense(
            cb,
            spec.qkvz,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            spec.save_qkvz,
            self.cdim + self.zdim,
            self.dim,
            self.bt,
        );
        self.push_mm_bf16(cb, spec.ba, a.cur, spec.save_ba, 64, self.dim, self.bt);
        let mut cp = [0u8; 60];
        wr64(&mut cp, 0, spec.save_qkvz);
        wr64(&mut cp, 8, spec.cstate);
        wr64(&mut cp, 16, spec.conv);
        wr64(&mut cp, 24, spec.save_conv);
        wr64(&mut cp, 32, a.z_out);
        wr32(&mut cp, 40, self.cdim);
        wr32(&mut cp, 44, self.zdim);
        wr32(&mut cp, 48, self.bt);
        wr32(&mut cp, 52, self.cm_u);
        wrf32(&mut cp, 56, self.eps);
        cb.push(
            &qkb::K_Q4_GDN_CONV_SILU_B,
            q4k.gdn_conv_b,
            self.cdim.div_ceil(128),
            128,
            &cp,
        );

        let mut gp = [0u8; 92];
        wr64(&mut gp, 0, spec.save_conv);
        wr64(&mut gp, 8, a.z_out);
        wr64(&mut gp, 16, spec.save_ba);
        wr64(&mut gp, 24, spec.dt);
        wr64(&mut gp, 32, spec.sa);
        wr64(&mut gp, 40, spec.norm);
        wr64(&mut gp, 48, spec.sstate);
        wr64(&mut gp, 56, a.act_qs);
        wr64(&mut gp, 64, a.act_ds);
        wr64(
            &mut gp,
            72,
            if spec.out.is_q4 && self.bt == 1 {
                a.act_dsum
            } else {
                0
            },
        );
        wr32(&mut gp, 80, self.bt);
        wr32(&mut gp, 84, self.cm_u);
        wrf32(&mut gp, 88, self.eps);
        cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);

        self.push_mm_dense(
            cb,
            spec.out,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.block_out,
            self.dim,
            self.zdim,
            self.bt,
        );
    }
}
