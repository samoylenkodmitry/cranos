use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::card_link::{CardAnswer, CardMemory};
use cranos_runtime::vram_layout::SHARED_LLM_FALLBACK_TOTAL_MIB;

use super::super::state::{
    CODE_BYTES, LMEM_BYTES, SCRATCH_QMD_OFF, STAGE_USABLE_BYTES, SharedCardState,
};
use super::super::sys_buf::GpuSysBuf;
use super::job::{OpenCardPhase, OpenedQueues, SharedCardOpenJob};
use crate::cpu;
use crate::gpu_bridge;
use crate::nvgpu::vram_size_mib;
use crate::nvgpu_exec::LoadedKernels;

impl SharedCardOpenJob {
    pub(super) fn poll_wait_stage(
        &mut self,
        q: OpenedQueues,
        local_mem: CardMemory,
        code_mem: CardMemory,
        deadline_ns: u64,
    ) {
        let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
            self.phase = OpenCardPhase::WaitStage {
                q,
                local_mem,
                code_mem,
                deadline_ns,
            };
            return;
        };
        let stage_mem = match ans {
            Ok(CardAnswer::Taken(m)) => m,
            Ok(_) => {
                drop(code_mem);
                drop(local_mem);
                drop(q);
                self.begin_leave_error(String::from("card_take stage unexpected reply"));
                return;
            }
            Err(err) => {
                drop(code_mem);
                drop(local_mem);
                drop(q);
                self.begin_leave_error(format!("card_take staging memory failed: {err:?}"));
                return;
            }
        };
        let Some(stage_shared) = stage_mem.shared.clone() else {
            drop(stage_mem);
            drop(code_mem);
            drop(local_mem);
            drop(q);
            self.begin_leave_error(String::from("staging allocation missing shared memory"));
            return;
        };
        let stage_buf = GpuSysBuf::from_shared(
            stage_mem.address,
            stage_shared.clone(),
            0,
            STAGE_USABLE_BYTES,
        );
        let scratch_qmd = GpuSysBuf::from_shared(
            stage_mem.address + SCRATCH_QMD_OFF as u64,
            stage_shared,
            SCRATCH_QMD_OFF,
            0x1000,
        );
        let dummy_kernels = LoadedKernels {
            vec_add: 0,
            bw_read: 0,
            repack_q8_0: 0,
            embed_q8_0_f32: 0,
            rms_norm_quant_q8_0: 0,
            quant_f32_to_q8_0: 0,
            swiglu_quant_q8_0: 0,
            matvec_q8_0_dp4a: 0,
            rope_kv_store_f16: 0,
            gqa_attn_f16_hd128: 0,
            argmax_f32: 0,
            ui_aurora_1080p: 0,
            ui_composite_rect: 0,
            ui_frost_box_h: 0,
            ui_frost_box_v_masked: 0,
            ui_glass_blur_h: 0,
            ui_glass_blur_v_tint: 0,
        };
        let detected_vram_mib = vram_size_mib(q.bar0);
        let vram_total_mib = if (512..=65536).contains(&detected_vram_mib) {
            detected_vram_mib
        } else {
            SHARED_LLM_FALLBACK_TOTAL_MIB
        };
        let mut st = Box::new(SharedCardState {
            open: q.open,
            bar0: q.bar0,
            compute_q: q.compute_q,
            copy_q: q.copy_q,
            local_mem,
            code_mem,
            code_cur: 0,
            code_base_mark: 0,
            stage_mem,
            stage_buf,
            scratch_qmd,
            vram_allocs: Vec::new(),
            vram_total_mib,
            vram_bytes_used: LMEM_BYTES + CODE_BYTES,
            sys_allocs: Vec::new(),
            weights_window: None,
            pending_window: None,
            pending_vram_take: None,
            pending_sys_take: None,
            pending_give: None,
            last_copy_sem: 0,
            last_compute_sem: 0,
            planned_compute_sem: 0,
            kernels: dummy_kernels,
            lost: false,
        });
        match st.submit_channel_inits() {
            Ok((c_target, d_target)) => {
                let deadline_ns = cpu::now_nanos().saturating_add(3_000_000_000);
                self.phase = OpenCardPhase::WaitInitSems {
                    st,
                    c_target,
                    d_target,
                    deadline_ns,
                };
            }
            Err(err) => {
                drop(st);
                self.begin_leave_error(err);
            }
        }
    }
}
