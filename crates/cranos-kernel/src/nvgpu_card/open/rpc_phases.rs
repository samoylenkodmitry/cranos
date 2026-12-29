use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::card_link::{CardAnswer, CardError, CardMemory, MemoryKind};
use cranos_runtime::card_queue::{CardQueue, QUEUE_BYTES, is_token};

use super::super::state::{
    CARD_RPC_TIMEOUT_MS, CODE_BYTES, LMEM_BYTES, SHARED_CARD_UNSUPPORTED, STAGE_TOTAL_BYTES,
};
use super::job::{OpenCardPhase, OpenedQueues, SharedCardOpenJob};
use crate::cpu;
use crate::gpu_bridge;

impl SharedCardOpenJob {
    pub(super) fn poll_wait_open(&mut self, bar0: u64, deadline_ns: u64) {
        let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
            self.phase = OpenCardPhase::WaitOpen { bar0, deadline_ns };
            return;
        };
        let open = match ans {
            Ok(CardAnswer::Open(card)) => card,
            Ok(_) => {
                self.begin_leave_error(String::from("card_open unexpected reply"));
                return;
            }
            Err(CardError::Unsupported) => {
                SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
                self.begin_leave_error(String::from("GPU service does not support compute worker"));
                return;
            }
            Err(err) => {
                self.begin_leave_error(format!("card_open failed: {err:?}"));
                return;
            }
        };
        if open.software {
            drop(open);
            SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            self.begin_leave_error(String::from("GPU service compute worker is software-only"));
            return;
        }
        if !is_token(open.tokens[0]) || !is_token(open.tokens[1]) {
            drop(open);
            self.begin_leave_error(String::from(
                "compute worker returned invalid doorbell tokens",
            ));
            return;
        }
        let Some(compute_q) = CardQueue::new(open.memory.clone(), 0, open.address) else {
            drop(open);
            self.begin_leave_error(String::from("invalid compute CardQueue bounds"));
            return;
        };
        let Some(copy_q) = CardQueue::new(
            open.memory.clone(),
            QUEUE_BYTES,
            open.address + QUEUE_BYTES as u64,
        ) else {
            drop(compute_q);
            drop(open);
            self.begin_leave_error(String::from("invalid copy CardQueue bounds"));
            return;
        };
        let q = OpenedQueues {
            bar0,
            compute_q,
            copy_q,
            open,
        };
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Card, LMEM_BYTES) {
            drop(q);
            self.begin_leave_error(format!("card_take local memory failed: {err:?}"));
            return;
        }
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
        self.phase = OpenCardPhase::WaitLocal { q, deadline_ns };
    }

    pub(super) fn poll_wait_local(&mut self, q: OpenedQueues, deadline_ns: u64) {
        let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
            self.phase = OpenCardPhase::WaitLocal { q, deadline_ns };
            return;
        };
        let local_mem = match ans {
            Ok(CardAnswer::Taken(m)) => m,
            Ok(_) => {
                drop(q);
                self.begin_leave_error(String::from("card_take local unexpected reply"));
                return;
            }
            Err(err) => {
                drop(q);
                self.begin_leave_error(format!("card_take local memory failed: {err:?}"));
                return;
            }
        };
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Card, CODE_BYTES) {
            drop(local_mem);
            drop(q);
            self.begin_leave_error(format!("card_take code memory failed: {err:?}"));
            return;
        }
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
        self.phase = OpenCardPhase::WaitCode {
            q,
            local_mem,
            deadline_ns,
        };
    }

    pub(super) fn poll_wait_code(
        &mut self,
        q: OpenedQueues,
        local_mem: CardMemory,
        deadline_ns: u64,
    ) {
        let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
            self.phase = OpenCardPhase::WaitCode {
                q,
                local_mem,
                deadline_ns,
            };
            return;
        };
        let code_mem = match ans {
            Ok(CardAnswer::Taken(m)) => m,
            Ok(_) => {
                drop(local_mem);
                drop(q);
                self.begin_leave_error(String::from("card_take code unexpected reply"));
                return;
            }
            Err(err) => {
                drop(local_mem);
                drop(q);
                self.begin_leave_error(format!("card_take code memory failed: {err:?}"));
                return;
            }
        };
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Shared, STAGE_TOTAL_BYTES) {
            drop(code_mem);
            drop(local_mem);
            drop(q);
            self.begin_leave_error(format!("card_take staging memory failed: {err:?}"));
            return;
        }
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
        self.phase = OpenCardPhase::WaitStage {
            q,
            local_mem,
            code_mem,
            deadline_ns,
        };
    }
}
