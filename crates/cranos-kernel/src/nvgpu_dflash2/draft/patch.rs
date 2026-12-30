use alloc::string::String;

use cranos_llm::Qwen4ExpModel;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::SLOT_STRIDE;

use super::super::types::{DFlash2DraftJob, DFlash2FenceStage, MAX_BLOCK, NvGpuDFlash2};

pub(super) struct DraftLaunchParams {
    pub(super) slot_idx: usize,
    pub(super) dft_off: usize,
    pub(super) dv: u64,
    pub(super) emb_bytes: usize,
    pub(super) n_draft: usize,
    pub(super) pos0: usize,
    pub(super) win_start: usize,
    pub(super) win_len: usize,
    pub(super) sva: u64,
    pub(super) sem_t: u32,
}

impl NvGpuDFlash2 {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
    ) -> Result<Option<DFlash2DraftJob>, String> {
        let n_draft = n_draft.min(self.max_draft);
        if n_draft == 0 || pos0 != self.kv_next_pos {
            return Ok(None);
        }
        let t0 = cpu::now_nanos();
        let bs = n_draft + 1;
        let dim = self.embed_dim;

        // Only row 0 (`anchor_tok`, 8 KiB) changes per draft; rows `1..MAX_BLOCK` hold constant
        // pre-populated MASK embeddings written once during `finish()`.
        target.lookup_token_embd(anchor_tok, &mut self.emb_host[..dim]);
        let anchor_bytes = dim * 4;
        let emb_bytes = bs * anchor_bytes;
        self.emb_sys.write_f32_slice(0, &self.emb_host[..dim])?;
        self.emb_sys.flush(0, anchor_bytes);

        let win_len = self.kv_len.min(self.win_cap);
        let win_start = (self.kv_next_pos.saturating_sub(win_len)) % self.win_cap;

        let (sva, sem_t) = st.peek_next_compute_sem();
        let slot_idx = n_draft - 1;
        let dft_base = MAX_BLOCK * self.inj_cap + slot_idx * self.dft_cap;
        let dft_off = dft_base * SLOT_STRIDE;
        let dv = self.graph_vram_va + dft_off as u64;
        let params = DraftLaunchParams {
            slot_idx,
            dft_off,
            dv,
            emb_bytes,
            n_draft,
            pos0,
            win_start,
            win_len,
            sva,
            sem_t,
        };
        let (sem_abs_off, copy_sem) = if !self.dft_cache[slot_idx].built {
            self.build_draft_chain(st, &params)?
        } else {
            self.patch_cached_draft_chain(st, &params)?
        };
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        Ok(Some(DFlash2DraftJob {
            dv,
            sem_abs_off,
            target: sem_t,
            anchor_tok,
            n_draft,
            p_min,
            t0,
            stage: DFlash2FenceStage::WaitDma { copy_sem, deadline },
        }))
    }

    fn patch_cached_draft_chain(
        &mut self,
        st: &mut ComputeState,
        p: &DraftLaunchParams,
    ) -> Result<(usize, u32), String> {
        let ent = &self.dft_cache[p.slot_idx];
        let gsys = &self.graph_sys;
        let gv = self.graph_vram_va;
        let sv = gsys.gpu_va();
        let pc = &mut self.patch_copies;
        pc.clear();
        let _ = pc.push(self.hid_a, self.emb_sys.gpu_va(), p.emb_bytes);
        let shared = st.is_shared_card();
        let pos_u = p.pos0 as u32;
        for &off in ent.pos_abs_offs.as_slice() {
            gsys.write_u32(off, pos_u)?;
            if !shared {
                gsys.flush(off, 4);
            }
            let _ = pc.push(gv + off as u64, sv + off as u64, 4);
        }
        let ws_u = p.win_start as u32;
        let wl_u = p.win_len as u32;
        for &off in ent.win_abs_offs.as_slice() {
            gsys.write_u32(off, ws_u)?;
            gsys.write_u32(off + 4, wl_u)?;
            if !shared {
                gsys.flush(off, 8);
            }
            let _ = pc.push(gv + off as u64, sv + off as u64, 8);
        }
        gsys.write_u32(ent.sem_abs_off, p.sem_t)?;
        if !shared {
            gsys.flush(ent.sem_abs_off, 4);
        } else {
            gsys.flush(0, 4);
        }
        let _ = pc.push(gv + ent.sem_abs_off as u64, sv + ent.sem_abs_off as u64, 4);
        let copy_sem = st.dma_copy_batch_async(pc.as_slice())?;
        Ok((ent.sem_abs_off, copy_sem))
    }
}
