use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;

use super::super::state::{SHARED_CARD_UNSUPPORTED, STAGE_USABLE_BYTES, SharedCardState};
use super::job::{OpenCardPhase, SharedCardOpenJob};
use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;

const SHARED_KERNEL_SLOTS: usize = 17;

impl SharedCardOpenJob {
    pub(super) fn poll_wait_init_sems(
        &mut self,
        mut st: Box<SharedCardState>,
        c_target: u32,
        d_target: u32,
        deadline_ns: u64,
    ) {
        if gpu_bridge::card_is_lost() {
            drop(st);
            self.begin_leave_error(String::from("shared_channel_init: compute worker lost"));
            return;
        }
        let c_done = match st.compute_q.has_ended(c_target) {
            Ok(v) => v,
            Err(err) => {
                drop(st);
                self.begin_leave_error(format!("shared_compute_init: queue error {err:?}"));
                return;
            }
        };
        let d_done = match st.copy_q.has_ended(d_target) {
            Ok(v) => v,
            Err(err) => {
                drop(st);
                self.begin_leave_error(format!("shared_copy_init: queue error {err:?}"));
                return;
            }
        };
        if c_done && d_done {
            self.phase = OpenCardPhase::UploadKernels {
                st,
                code_zeroed: false,
                kernel_idx: 0,
            };
            return;
        }
        if cpu::now_nanos() >= deadline_ns {
            let (info, code) = st.read_error_words(if !c_done { 0 } else { 1 });
            drop(st);
            self.begin_leave_error(format!(
                "shared_channel_init timeout (c_done={c_done} d_done={d_done} err={info}/{code:#x})"
            ));
            return;
        }
        self.phase = OpenCardPhase::WaitInitSems {
            st,
            c_target,
            d_target,
            deadline_ns,
        };
    }

    pub(super) fn poll_upload_kernels(
        &mut self,
        mut st: Box<SharedCardState>,
        mut code_zeroed: bool,
        mut kernel_idx: usize,
        budget_ns: u64,
    ) -> Option<Result<SharedCardState, String>> {
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(1_000_000));
        if !code_zeroed {
            let code_va = st.code_mem.address;
            let code_sz = st.code_mem.bytes as usize;
            if let Err(err) = st.zero_vram_range(code_va, code_sz) {
                drop(st);
                self.begin_leave_error(err);
                return None;
            }
            code_zeroed = true;
        }
        while kernel_idx < SHARED_KERNEL_SLOTS {
            if let Err(err) = st.upload_base_kernel_slot(kernel_idx) {
                drop(st);
                self.begin_leave_error(err);
                return None;
            }
            kernel_idx += 1;
            if kernel_idx < SHARED_KERNEL_SLOTS && cpu::now_nanos() >= deadline {
                self.phase = OpenCardPhase::UploadKernels {
                    st,
                    code_zeroed,
                    kernel_idx,
                };
                return None;
            }
        }
        st.code_base_mark = st.code_cur;
        SHARED_CARD_UNSUPPORTED.store(false, Ordering::Release);
        kprintln!(
            "[nvgpu-card] shared Turing compute ready (tokens={:#x}/{:#x}, va={:#x}, stage={}KiB)",
            st.open.tokens[0],
            st.open.tokens[1],
            st.open.address,
            STAGE_USABLE_BYTES >> 10
        );
        Some(Ok(*st))
    }
}
