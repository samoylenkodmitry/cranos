use crate::cpu;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use cranos_llm::{ParallelRunner, Qwen4ExpModel, Qwen4ExpState};

use super::super::kernels::MAX_BATCH;

pub(in crate::nvgpu_qwen4) struct MtpRuntime {
    pub(in crate::nvgpu_qwen4) state: Qwen4ExpState,
    pub(in crate::nvgpu_qwen4) hc_dim: usize,
    pub(in crate::nvgpu_qwen4) pos: usize,
    pub(in crate::nvgpu_qwen4) has_prev: bool,
    pub(in crate::nvgpu_qwen4) h_prev: Vec<f32>,
    pub(in crate::nvgpu_qwen4) h_tmp: Vec<f32>,
    pub(in crate::nvgpu_qwen4) cur: Vec<f32>,
    pub(in crate::nvgpu_qwen4) saved_acc: Vec<f32>,
    pub(in crate::nvgpu_qwen4) pending_h: Vec<f32>,
    pub(in crate::nvgpu_qwen4) pending_toks: [u32; MAX_BATCH],
    pub(in crate::nvgpu_qwen4) pending_btok: usize,
    pub(in crate::nvgpu_qwen4) sync_toks: Vec<u32>,
    pub(in crate::nvgpu_qwen4) sync_h: Vec<f32>,
    pub(in crate::nvgpu_qwen4) head_built: bool,
    pub(in crate::nvgpu_qwen4) draft_calls: u64,
    pub(in crate::nvgpu_qwen4) draft_ns: u64,
    pub(in crate::nvgpu_qwen4) observe_ns: u64,
}

impl MtpRuntime {
    pub(in crate::nvgpu_qwen4) fn new(m: &Qwen4ExpModel<'_>) -> Self {
        let c = &m.config;
        Self {
            state: Qwen4ExpState::new_mtp(c),
            hc_dim: c.hc_dim,
            pos: 0,
            has_prev: false,
            h_prev: vec![0.0; c.hc_dim],
            h_tmp: vec![0.0; c.hc_dim],
            cur: vec![0.0; c.embed_dim],
            saved_acc: vec![0.0; c.idx_head_dim],
            pending_h: vec![0.0; MAX_BATCH * c.hc_dim],
            pending_toks: [0; MAX_BATCH],
            pending_btok: 0,
            sync_toks: Vec::with_capacity(MAX_BATCH),
            sync_h: Vec::with_capacity(MAX_BATCH * c.hc_dim),
            head_built: false,
            draft_calls: 0,
            draft_ns: 0,
            observe_ns: 0,
        }
    }

    pub(in crate::nvgpu_qwen4) fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
        self.has_prev = false;
        self.pending_btok = 0;
        self.sync_toks.clear();
        self.sync_h.clear();
    }

    pub(in crate::nvgpu_qwen4) fn observe_step(
        model: &Qwen4ExpModel<'_>,
        state: &mut Qwen4ExpState,
        cursor: (&mut usize, &mut bool, &mut [f32]),
        tok: u32,
        h: &[f32],
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let (pos, has_prev, h_prev) = cursor;
        if *has_prev {
            model
                .mtp_step_hidden(tok, h_prev, *pos, state, runner, None)
                .map_err(String::from)?;
            *pos += 1;
        }
        h_prev.copy_from_slice(h);
        *has_prev = true;
        Ok(())
    }

    pub(in crate::nvgpu_qwen4) fn flush_sync(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        if self.sync_toks.is_empty() {
            return Ok(());
        }
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in self.sync_toks.iter().enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
                tok,
                &self.sync_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.sync_toks.clear();
        self.sync_h.clear();
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }

    pub(in crate::nvgpu_qwen4) fn observe_pending(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        tokens: &[u32],
        count: usize,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in tokens.iter().take(count).enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
                tok,
                &self.pending_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }
}
