use alloc::boxed::Box;
use alloc::string::String;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use cranos_llm::Qwen4ExpModel;

use super::super::super::kernels::GRAPH_CACHE_SLOTS;
use super::super::super::vram::VramSlab;
use super::super::job::Qwen4UploadJob;
use super::super::stages::{Q4SlabAlloc, Q4Slabs};

impl Qwen4UploadJob {
    #[inline(never)]
    pub(in super::super) fn step_alloc_slabs(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        a: &mut Q4SlabAlloc,
        deadline: u64,
    ) -> Result<Option<Box<Q4Slabs>>, String> {
        let total_steps = if a.need_q4_stage { 12u8 } else { 10u8 };
        while a.step < total_steps {
            match a.step {
                0 => {
                    let sz = (a.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    self.allocated = true;
                    a.w_slab = Some(VramSlab::from_base(va, sz));
                }
                1 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, a.state_total as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.state_slab_va = va;
                }
                2 => {
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, a.kv_total, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.kv_slab_va = va;
                }
                3 => {
                    let sz = (a.act_cap + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    a.act_slab = Some(VramSlab::from_base(va, sz));
                }
                4 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.graph_bytes_cap * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_g_sys = Some(buf);
                }
                5 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.moe_qmd_bytes * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_m_sys = Some(buf);
                }
                6 => {
                    let Some(buf) =
                        st.step_sys_buf(&mut a.waiting, (a.ts_cap * 16) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.ts_sys = Some(buf);
                }
                7 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, a.commit_bytes_cap, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.commit_sys = Some(buf);
                }
                8 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, 294_912, 4096)? else {
                        return Ok(None);
                    };
                    a.sys = Some(buf);
                    a.stage_vram_mark = st.vram_cursor();
                }
                9 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 34) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.raw_va = va;
                }
                10 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 32) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.q8_qs_va = va;
                }
                _ => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 2) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.q8_ds_va = va;
                }
            }
            a.step += 1;
            if cpu::now_nanos() >= deadline {
                return Ok(None);
            }
        }

        self.assemble_slabs(st, m, a).map(Some)
    }
}
