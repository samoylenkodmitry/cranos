use alloc::string::String;

use super::super::repack::{wr32_le, wr64_le};
use super::super::{Q8MatGpu, SLOT_STRIDE};
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};

#[derive(Clone, Copy)]
pub(super) struct MatVecCtx {
    pub prog_va: u64,
    pub act_qs_va: u64,
    pub act_ds_va: u64,
}

pub(super) struct GraphBuilder<'a> {
    base_va: u64,
    sys: &'a GpuSysBuf,
    count: usize,
    cap: usize,
    pending_qmd: Option<(usize, QmdV203)>,
    err: Option<String>,
}

impl<'a> GraphBuilder<'a> {
    pub(super) fn new(base_va: u64, sys: &'a GpuSysBuf, cap: usize) -> Self {
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            pending_qmd: None,
            err: None,
        }
    }

    pub(super) fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "QMD graph capacity exceeded");
        self.count += 1;

        let slot_off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + slot_off as u64;
        let cbuf_va = qmd_va + 256;

        // Flush previous QMD once with `dependent` already linked (zero 256B RMWs during build).
        if let Some((prev_off, mut prev_qmd)) = self.pending_qmd.take() {
            prev_qmd.set_dependent(qmd_va);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
            {
                self.err = Some(e);
            }
        }

        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);
        if self.err.is_none()
            && let Err(e) = self.sys.write_bytes(slot_off + 256, &cbuf)
        {
            self.err = Some(e);
        }

        let qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        self.pending_qmd = Some((slot_off, qmd));
        idx
    }

    pub(super) fn push_matvec(
        &mut self,
        ctx: &MatVecCtx,
        m: Q8MatGpu,
        out_va: u64,
        rows: usize,
        nb: u32,
        add_res: u32,
    ) -> usize {
        let mut mp = [0u8; 52];
        wr64_le(&mut mp, 0, m.qs_va);
        wr64_le(&mut mp, 8, m.ds_va);
        wr64_le(&mut mp, 16, ctx.act_qs_va);
        wr64_le(&mut mp, 24, ctx.act_ds_va);
        wr64_le(&mut mp, 32, out_va);
        wr32_le(&mut mp, 40, rows as u32);
        wr32_le(&mut mp, 44, nb);
        wr32_le(&mut mp, 48, add_res);
        self.push(
            &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
            ctx.prog_va,
            (rows as u32).div_ceil(4),
            128,
            &mp,
        )
    }

    pub(super) fn finish(mut self, tail_sem_va: u64) -> Result<usize, String> {
        if let Some((last_off, mut last_qmd)) = self.pending_qmd.take() {
            last_qmd.set_release0(tail_sem_va, 0);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(last_off, &last_qmd.bytes)
            {
                self.err = Some(e);
            }
        }
        match self.err {
            Some(e) => Err(e),
            None => Ok(self.count),
        }
    }

    pub(super) fn param_byte_off(&self, slot: usize, param_rel_off: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + param_rel_off
    }
}
