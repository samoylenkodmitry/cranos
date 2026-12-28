use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::card_link::{CardAnswer, CardError, CardMemory, MemoryKind, OpenCard};
use cranos_runtime::card_queue::{CardQueue, QUEUE_BYTES, is_token};
use cranos_runtime::vram_layout::SHARED_LLM_FALLBACK_TOTAL_MIB;

use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;
use crate::nvgpu::{pci_gpu_bar0, vram_size_mib};
use crate::nvgpu_exec::LoadedKernels;

use super::leave::SharedCardLeaveJob;
use super::state::{
    CARD_LEAVE_TIMEOUT_MS, CARD_OPEN_TIMEOUT_MS, CARD_RPC_TIMEOUT_MS, CODE_BYTES, LMEM_BYTES,
    SCRATCH_QMD_OFF, SHARED_CARD_UNSUPPORTED, STAGE_TOTAL_BYTES, STAGE_USABLE_BYTES,
    SharedCardState, pump_wait_tick,
};
use super::sys_buf::GpuSysBuf;

/// Non-blocking state machine that opens a hardware shared-card compute worker over
/// [`crate::gpu_bridge`] (`CardOpen` + `CardTake` x 3 + `0xC5C0`/`0xC5B5` semaphore init +
/// kernel upload) without stalling Core 0 on VM-exit RPCs or GPU waits.
pub struct SharedCardOpenJob {
    phase: OpenCardPhase,
}

enum OpenCardPhase {
    Done(Option<Result<Box<SharedCardState>, String>>),
    WaitOpen {
        bar0: u64,
        deadline_ns: u64,
    },
    WaitLocal {
        bar0: u64,
        open: OpenCard,
        compute_q: CardQueue,
        copy_q: CardQueue,
        deadline_ns: u64,
    },
    WaitCode {
        bar0: u64,
        open: OpenCard,
        compute_q: CardQueue,
        copy_q: CardQueue,
        local_mem: CardMemory,
        deadline_ns: u64,
    },
    WaitStage {
        bar0: u64,
        open: OpenCard,
        compute_q: CardQueue,
        copy_q: CardQueue,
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

const SHARED_KERNEL_SLOTS: usize = 17;

impl SharedCardOpenJob {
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
        if let Err(err) = gpu_bridge::card_open_start() {
            if err == CardError::Unsupported {
                SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            }
            return Self {
                phase: OpenCardPhase::Done(Some(Err(format!("card_open failed: {err:?}")))),
            };
        }
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_OPEN_TIMEOUT_MS * 1_000_000);
        Self {
            phase: OpenCardPhase::WaitOpen { bar0, deadline_ns },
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

    fn begin_leave_error(&mut self, err: String) {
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
            OpenCardPhase::WaitOpen { bar0, deadline_ns } => {
                let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                    self.phase = OpenCardPhase::WaitOpen { bar0, deadline_ns };
                    return None;
                };
                let open = match ans {
                    Ok(CardAnswer::Open(card)) => card,
                    Ok(_) => {
                        self.begin_leave_error(String::from("card_open unexpected reply"));
                        return None;
                    }
                    Err(CardError::Unsupported) => {
                        SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
                        self.begin_leave_error(String::from(
                            "GPU service does not support compute worker",
                        ));
                        return None;
                    }
                    Err(err) => {
                        self.begin_leave_error(format!("card_open failed: {err:?}"));
                        return None;
                    }
                };
                if open.software {
                    drop(open);
                    SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
                    self.begin_leave_error(String::from(
                        "GPU service compute worker is software-only",
                    ));
                    return None;
                }
                if !is_token(open.tokens[0]) || !is_token(open.tokens[1]) {
                    drop(open);
                    self.begin_leave_error(String::from(
                        "compute worker returned invalid doorbell tokens",
                    ));
                    return None;
                }
                let Some(compute_q) = CardQueue::new(open.memory.clone(), 0, open.address) else {
                    drop(open);
                    self.begin_leave_error(String::from("invalid compute CardQueue bounds"));
                    return None;
                };
                let Some(copy_q) = CardQueue::new(
                    open.memory.clone(),
                    QUEUE_BYTES,
                    open.address + QUEUE_BYTES as u64,
                ) else {
                    drop(compute_q);
                    drop(open);
                    self.begin_leave_error(String::from("invalid copy CardQueue bounds"));
                    return None;
                };
                if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Card, LMEM_BYTES) {
                    drop(compute_q);
                    drop(copy_q);
                    drop(open);
                    self.begin_leave_error(format!("card_take local memory failed: {err:?}"));
                    return None;
                }
                let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
                self.phase = OpenCardPhase::WaitLocal {
                    bar0,
                    open,
                    compute_q,
                    copy_q,
                    deadline_ns,
                };
                None
            }
            OpenCardPhase::WaitLocal {
                bar0,
                open,
                compute_q,
                copy_q,
                deadline_ns,
            } => {
                let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                    self.phase = OpenCardPhase::WaitLocal {
                        bar0,
                        open,
                        compute_q,
                        copy_q,
                        deadline_ns,
                    };
                    return None;
                };
                let local_mem = match ans {
                    Ok(CardAnswer::Taken(m)) => m,
                    Ok(_) => {
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(String::from("card_take local unexpected reply"));
                        return None;
                    }
                    Err(err) => {
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(format!("card_take local memory failed: {err:?}"));
                        return None;
                    }
                };
                if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Card, CODE_BYTES) {
                    drop(local_mem);
                    drop(compute_q);
                    drop(copy_q);
                    drop(open);
                    self.begin_leave_error(format!("card_take code memory failed: {err:?}"));
                    return None;
                }
                let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
                self.phase = OpenCardPhase::WaitCode {
                    bar0,
                    open,
                    compute_q,
                    copy_q,
                    local_mem,
                    deadline_ns,
                };
                None
            }
            OpenCardPhase::WaitCode {
                bar0,
                open,
                compute_q,
                copy_q,
                local_mem,
                deadline_ns,
            } => {
                let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                    self.phase = OpenCardPhase::WaitCode {
                        bar0,
                        open,
                        compute_q,
                        copy_q,
                        local_mem,
                        deadline_ns,
                    };
                    return None;
                };
                let code_mem = match ans {
                    Ok(CardAnswer::Taken(m)) => m,
                    Ok(_) => {
                        drop(local_mem);
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(String::from("card_take code unexpected reply"));
                        return None;
                    }
                    Err(err) => {
                        drop(local_mem);
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(format!("card_take code memory failed: {err:?}"));
                        return None;
                    }
                };
                if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Shared, STAGE_TOTAL_BYTES)
                {
                    drop(code_mem);
                    drop(local_mem);
                    drop(compute_q);
                    drop(copy_q);
                    drop(open);
                    self.begin_leave_error(format!("card_take staging memory failed: {err:?}"));
                    return None;
                }
                let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
                self.phase = OpenCardPhase::WaitStage {
                    bar0,
                    open,
                    compute_q,
                    copy_q,
                    local_mem,
                    code_mem,
                    deadline_ns,
                };
                None
            }
            OpenCardPhase::WaitStage {
                bar0,
                open,
                compute_q,
                copy_q,
                local_mem,
                code_mem,
                deadline_ns,
            } => {
                let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                    self.phase = OpenCardPhase::WaitStage {
                        bar0,
                        open,
                        compute_q,
                        copy_q,
                        local_mem,
                        code_mem,
                        deadline_ns,
                    };
                    return None;
                };
                let stage_mem = match ans {
                    Ok(CardAnswer::Taken(m)) => m,
                    Ok(_) => {
                        drop(code_mem);
                        drop(local_mem);
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(String::from("card_take stage unexpected reply"));
                        return None;
                    }
                    Err(err) => {
                        drop(code_mem);
                        drop(local_mem);
                        drop(compute_q);
                        drop(copy_q);
                        drop(open);
                        self.begin_leave_error(format!("card_take staging memory failed: {err:?}"));
                        return None;
                    }
                };
                let Some(stage_shared) = stage_mem.shared.clone() else {
                    drop(stage_mem);
                    drop(code_mem);
                    drop(local_mem);
                    drop(compute_q);
                    drop(copy_q);
                    drop(open);
                    self.begin_leave_error(String::from(
                        "staging allocation missing shared memory",
                    ));
                    return None;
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
                let detected_vram_mib = vram_size_mib(bar0);
                let vram_total_mib = if (512..=65536).contains(&detected_vram_mib) {
                    detected_vram_mib
                } else {
                    SHARED_LLM_FALLBACK_TOTAL_MIB
                };
                let mut st = Box::new(SharedCardState {
                    open,
                    bar0,
                    compute_q,
                    copy_q,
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
                        None
                    }
                    Err(err) => {
                        drop(st);
                        self.begin_leave_error(err);
                        None
                    }
                }
            }
            OpenCardPhase::WaitInitSems {
                mut st,
                c_target,
                d_target,
                deadline_ns,
            } => {
                if gpu_bridge::card_is_lost() {
                    drop(st);
                    self.begin_leave_error(String::from(
                        "shared_channel_init: compute worker lost",
                    ));
                    return None;
                }
                let c_done = match st.compute_q.has_ended(c_target) {
                    Ok(v) => v,
                    Err(err) => {
                        drop(st);
                        self.begin_leave_error(format!("shared_compute_init: queue error {err:?}"));
                        return None;
                    }
                };
                let d_done = match st.copy_q.has_ended(d_target) {
                    Ok(v) => v,
                    Err(err) => {
                        drop(st);
                        self.begin_leave_error(format!("shared_copy_init: queue error {err:?}"));
                        return None;
                    }
                };
                if c_done && d_done {
                    self.phase = OpenCardPhase::UploadKernels {
                        st,
                        code_zeroed: false,
                        kernel_idx: 0,
                    };
                    return None;
                }
                if cpu::now_nanos() >= deadline_ns {
                    let (info, code) = st.read_error_words(if !c_done { 0 } else { 1 });
                    drop(st);
                    self.begin_leave_error(format!(
                        "shared_channel_init timeout (c_done={c_done} d_done={d_done} err={info}/{code:#x})"
                    ));
                    return None;
                }
                self.phase = OpenCardPhase::WaitInitSems {
                    st,
                    c_target,
                    d_target,
                    deadline_ns,
                };
                None
            }
            OpenCardPhase::UploadKernels {
                mut st,
                mut code_zeroed,
                mut kernel_idx,
            } => {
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
    }

    /// Detaches an in-progress open into an asynchronous [`SharedCardLeaveJob`] so cancelling
    /// never blocks Core 0 on synchronous `card_leave`.
    pub fn into_leave_job(mut self) -> Option<SharedCardLeaveJob> {
        let needs_leave = !matches!(self.phase, OpenCardPhase::Done(_));
        self.phase = OpenCardPhase::Done(None);
        needs_leave.then(SharedCardLeaveJob::start_link_only)
    }
}

impl Drop for SharedCardOpenJob {
    fn drop(&mut self) {
        let needs_leave = !matches!(self.phase, OpenCardPhase::Done(_));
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
