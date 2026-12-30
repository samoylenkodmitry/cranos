use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::card_link::{CardError, CardMemory, OpenCard};
use cranos_runtime::card_queue::CardQueue;

use super::super::leave::SharedCardLeaveJob;
use super::super::state::{
    CARD_LEAVE_TIMEOUT_MS, CARD_OPEN_TIMEOUT_MS, SHARED_CARD_UNSUPPORTED, SharedCardState,
    pump_wait_tick,
};
use crate::cpu;
use crate::gpu_bridge;
use crate::nvgpu::pci_gpu_bar0;

/// Non-blocking state machine that opens a hardware shared-card compute worker over
/// [`crate::gpu_bridge`] (`CardOpen` + `CardTake` x 3 + `0xC5C0`/`0xC5B5` semaphore init +
/// kernel upload) without stalling Core 0 on VM-exit RPCs or GPU waits.
pub struct SharedCardOpenJob {
    pub(super) phase: OpenCardPhase,
}

pub(super) struct OpenedQueues {
    pub(super) bar0: u64,
    pub(super) compute_q: CardQueue,
    pub(super) copy_q: CardQueue,
    pub(super) open: OpenCard,
}

pub(super) enum OpenCardPhase {
    Done(Option<Result<Box<SharedCardState>, String>>),
    DrainCloses {
        bar0: u64,
        deadline_ns: u64,
    },
    WaitOpen {
        bar0: u64,
        deadline_ns: u64,
    },
    WaitLocal {
        q: OpenedQueues,
        deadline_ns: u64,
    },
    WaitCode {
        q: OpenedQueues,
        local_mem: CardMemory,
        deadline_ns: u64,
    },
    WaitStage {
        q: OpenedQueues,
        local_mem: CardMemory,
        code_mem: CardMemory,
        deadline_ns: u64,
    },
    WaitInitSems {
        st: Box<SharedCardState>,
        c_target: u32,
        d_target: u32,
        deadline_ns: u64,
    },
    UploadKernels {
        st: Box<SharedCardState>,
        code_zeroed: bool,
        kernel_idx: usize,
    },
    LeavingOnError {
        err: Option<String>,
        deadline_ns: u64,
    },
}

const DRAIN_CLOSES_LIMIT_NS: u64 = 50_000_000;

impl SharedCardOpenJob {
    fn open_phase(bar0: u64) -> OpenCardPhase {
        if let Err(err) = gpu_bridge::card_open_start() {
            if err == CardError::Unsupported {
                SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            }
            return OpenCardPhase::Done(Some(Err(format!("card_open failed: {err:?}"))));
        }
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_OPEN_TIMEOUT_MS * 1_000_000);
        OpenCardPhase::WaitOpen { bar0, deadline_ns }
    }

    /// Starts non-blocking shared compute worker bring-up.
    pub fn start() -> Self {
        if !gpu_bridge::is_card_service_ready() {
            return Self {
                phase: OpenCardPhase::Done(Some(Err(String::from(
                    "GPU service not ready for shared compute",
                )))),
            };
        }
        let Some(bar0) = pci_gpu_bar0() else {
            SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            return Self {
                phase: OpenCardPhase::Done(Some(Err(String::from(
                    "no Turing BAR0 present for shared compute",
                )))),
            };
        };
        // End parked prepared cards first and let their OP_CLIENT_CLOSE frames drain to the
        // GPU service ahead of CARD_OPEN so close_client_slot cannot collide with MapArena.
        crate::kept_cards::end_prepared();
        if gpu_bridge::has_service_tx() {
            return Self {
                phase: OpenCardPhase::DrainCloses {
                    bar0,
                    deadline_ns: cpu::now_nanos().saturating_add(DRAIN_CLOSES_LIMIT_NS),
                },
            };
        }
        Self {
            phase: Self::open_phase(bar0),
        }
    }

    /// True while tearing down an aborted/rejected open (should always keep polling even when
    /// Venus windows are busy so the service reference is released promptly).
    pub fn is_leaving(&self) -> bool {
        matches!(self.phase, OpenCardPhase::LeavingOnError { .. })
    }

    /// True when the job can make immediate local progress without waiting on the service VM.
    pub fn wants_immediate_poll(&self) -> bool {
        matches!(self.phase, OpenCardPhase::UploadKernels { .. })
    }

    pub(super) fn begin_leave_error(&mut self, err: String) {
        self.phase = OpenCardPhase::Done(None);
        gpu_bridge::card_leave_start();
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_LEAVE_TIMEOUT_MS * 1_000_000);
        self.phase = OpenCardPhase::LeavingOnError {
            err: Some(err),
            deadline_ns,
        };
    }

    /// Advances shared-card opening by one bounded pass (`<= budget_ns`).
    /// Returns `None` while still in progress, or `Some(Ok(state))` / `Some(Err(msg))` when done.
    pub fn poll(&mut self, budget_ns: u64) -> Option<Result<SharedCardState, String>> {
        let phase = core::mem::replace(&mut self.phase, OpenCardPhase::Done(None));
        match phase {
            OpenCardPhase::Done(res) => res.map(|r| r.map(|st| *st)),
            OpenCardPhase::LeavingOnError {
                mut err,
                deadline_ns,
            } => {
                if gpu_bridge::card_leave_poll(deadline_ns).is_done() {
                    Some(Err(err.take().unwrap_or_else(|| {
                        String::from("shared card open cancelled")
                    })))
                } else {
                    self.phase = OpenCardPhase::LeavingOnError { err, deadline_ns };
                    None
                }
            }
            OpenCardPhase::DrainCloses { bar0, deadline_ns } => {
                if !gpu_bridge::has_service_tx() || cpu::now_nanos() >= deadline_ns {
                    self.phase = Self::open_phase(bar0);
                } else {
                    self.phase = OpenCardPhase::DrainCloses { bar0, deadline_ns };
                }
                None
            }
            OpenCardPhase::WaitOpen { bar0, deadline_ns } => {
                self.poll_wait_open(bar0, deadline_ns);
                None
            }
            OpenCardPhase::WaitLocal { q, deadline_ns } => {
                self.poll_wait_local(q, deadline_ns);
                None
            }
            OpenCardPhase::WaitCode {
                q,
                local_mem,
                deadline_ns,
            } => {
                self.poll_wait_code(q, local_mem, deadline_ns);
                None
            }
            OpenCardPhase::WaitStage {
                q,
                local_mem,
                code_mem,
                deadline_ns,
            } => {
                self.poll_wait_stage(q, local_mem, code_mem, deadline_ns);
                None
            }
            OpenCardPhase::WaitInitSems {
                st,
                c_target,
                d_target,
                deadline_ns,
            } => {
                self.poll_wait_init_sems(st, c_target, d_target, deadline_ns);
                None
            }
            OpenCardPhase::UploadKernels {
                st,
                code_zeroed,
                kernel_idx,
            } => self.poll_upload_kernels(st, code_zeroed, kernel_idx, budget_ns),
        }
    }

    /// Detaches an in-progress open into an asynchronous [`SharedCardLeaveJob`] so cancelling
    /// never blocks Core 0 on synchronous `card_leave`.
    pub fn into_leave_job(mut self) -> Option<SharedCardLeaveJob> {
        let needs_leave = !matches!(
            self.phase,
            OpenCardPhase::Done(_) | OpenCardPhase::DrainCloses { .. }
        );
        self.phase = OpenCardPhase::Done(None);
        needs_leave.then(SharedCardLeaveJob::start_link_only)
    }
}

impl Drop for SharedCardOpenJob {
    fn drop(&mut self) {
        let needs_leave = !matches!(
            self.phase,
            OpenCardPhase::Done(_) | OpenCardPhase::DrainCloses { .. }
        );
        // Drop all OpenCard/CardQueue/CardMemory SharedMemory references BEFORE closing CardLink.
        self.phase = OpenCardPhase::Done(None);
        if needs_leave {
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
        }
    }
}

impl SharedCardState {
    /// Opens a hardware compute-worker session through the active GPU service, initializes
    /// `0xC5C0` compute + `0xC5B5` copy channels, and uploads all precompiled `sm_75` kernels.
    pub fn open_hardware() -> Result<Self, String> {
        let mut job = SharedCardOpenJob::start();
        let mut last_pump = cpu::now_nanos();
        loop {
            if let Some(res) = job.poll(50_000_000) {
                return res;
            }
            pump_wait_tick(&mut last_pump);
        }
    }
}
