use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::NvKernelBlob;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::kernels::{CBUF_GRID_X_OFF, QMD_GRID_X_OFF, SLOT_STRIDE};

pub(in super::super) struct ChainCheckpoint {
    pub(in super::super) count: usize,
    pub(in super::super) chain_open: bool,
    pub(in super::super) pending_qmd: Option<(usize, QmdV203)>,
    pub(in super::super) names: Vec<&'static str>,
    pub(in super::super) err: Option<String>,
}

pub(crate) struct ChainBuilder<'a> {
    pub(crate) base_va: u64,
    pub(crate) sys: &'a GpuSysBuf,
    pub(crate) count: usize,
    pub(crate) cap: usize,
    pub(crate) chain_open: bool,
    pending_qmd: Option<(usize, QmdV203)>,
    pub(in super::super) ts_base_va: u64,
    pub(in super::super) ts_tag_base: u32,
    pub(in super::super) names: Vec<&'static str>,
    pub(in super::super) err: Option<String>,
}

impl<'a> ChainBuilder<'a> {
    pub(crate) fn new(base_va: u64, sys: &'a GpuSysBuf, cap: usize) -> Self {
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            pending_qmd: None,
            ts_base_va: 0,
            ts_tag_base: 0,
            names: Vec::new(),
            err: None,
        }
    }

    pub(in super::super) fn with_prof(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
    ) -> Self {
        Self::with_prof_reusing(base_va, sys, cap, ts_base_va, ts_tag_base, Vec::new())
    }

    pub(in super::super) fn with_prof_reusing(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
        mut names: Vec<&'static str>,
    ) -> Self {
        names.clear();
        if ts_base_va != 0 && names.capacity() < cap {
            names.reserve(cap - names.len());
        }
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            pending_qmd: None,
            ts_base_va,
            ts_tag_base,
            names,
            err: None,
        }
    }

    pub(in super::super) fn from_checkpoint(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
        cp: ChainCheckpoint,
    ) -> Self {
        Self {
            base_va,
            sys,
            count: cp.count,
            cap,
            chain_open: cp.chain_open,
            pending_qmd: cp.pending_qmd,
            ts_base_va,
            ts_tag_base,
            names: cp.names,
            err: cp.err,
        }
    }

    pub(in super::super) fn into_checkpoint(mut self) -> ChainCheckpoint {
        ChainCheckpoint {
            count: self.count,
            chain_open: self.chain_open,
            pending_qmd: self.pending_qmd.take(),
            names: core::mem::take(&mut self.names),
            err: self.err.take(),
        }
    }

    pub(crate) fn flush_pending(&mut self) {
        if let Some((prev_off, prev_qmd)) = self.pending_qmd.take()
            && self.err.is_none()
            && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
        {
            self.err = Some(e);
        }
    }

    pub(in super::super) fn check_err(&self) -> Result<(), String> {
        if let Some(ref e) = self.err {
            Err(e.clone())
        } else {
            Ok(())
        }
    }

    pub(crate) fn check(&mut self) -> Result<(), String> {
        self.flush_pending();
        self.check_err()
    }

    pub(crate) fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "qwen4 QMD capacity exceeded");
        self.count += 1;
        let off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + off as u64;
        let cbuf_va = qmd_va + 256;

        // Flush previous QMD once with `dependent` already populated (zero per-QMD RMW/flush).
        if let Some((prev_off, mut prev_qmd)) = self.pending_qmd.take() {
            if self.chain_open {
                prev_qmd.set_dependent(qmd_va);
            }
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
            && let Err(e) = self.sys.write_bytes(off + 256, &cbuf)
        {
            self.err = Some(e);
        }

        let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        if self.ts_base_va != 0 {
            qmd.set_release1_timestamp(
                self.ts_base_va + (idx as u64) * 16,
                self.ts_tag_base + idx as u32,
            );
            self.names.push(kern.name);
        }
        self.pending_qmd = Some((off, qmd));
        self.chain_open = true;
        idx
    }

    pub(crate) fn end_segment(&mut self) -> usize {
        assert!(self.count > 0);
        self.flush_pending();
        self.chain_open = false;
        self.count - 1
    }

    pub(crate) fn param_off(&self, slot: usize, rel: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + rel
    }
}

impl Drop for ChainBuilder<'_> {
    fn drop(&mut self) {
        self.flush_pending();
    }
}

#[inline]
pub(in super::super) fn set_slot_grid_x(
    buf: &GpuSysBuf,
    off: usize,
    gx: u32,
) -> Result<(), String> {
    // `CTA_RASTER_WIDTH` occupies exact 32-bit aligned word MW(415:384) at `QMD_GRID_X_OFF` (48).
    // Callers flush the patched words via `record_patch` or a single segment `flush`.
    buf.write_u32(off + QMD_GRID_X_OFF, gx)?;
    buf.write_u32(off + CBUF_GRID_X_OFF, gx)
}
