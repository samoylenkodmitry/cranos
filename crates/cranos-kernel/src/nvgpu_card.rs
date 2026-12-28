//! Shared-card compute backend over the GPU-service compute worker (`#415` point 117).
//!
//! Uses [`cranos_runtime::card_queue::CardQueue`] and [`crate::gpu_bridge`] so CranOS's local
//! LLM engine executes its precompiled `sm_75` Turing kernels alongside active Venus windows
//! with zero VM exits per launch/copy (direct `BAR0 + NV_USERMODE_DOORBELL` writes).
//!
//! All CPU accesses to GPU-service shared memory go through [`SharedMemory::enter`] so service
//! death or worker loss never touches freed pages.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_runtime::card_link::{
    CardAnswer, CardError, CardMemory, MemoryKind, OpenCard, error_at, window_give_timeout_ms,
    window_timeout_ms,
};
use cranos_runtime::card_queue::{
    CardQueue, QUEUE_BYTES, SLOTS, SharedMemory, head, is_token, launch,
};
use cranos_runtime::iommu_domain::ReadWindow;
use cranos_runtime::nvgpu_host_hotpath::{CardVaSummary, write_card_va_summary_into};
use cranos_runtime::vram_layout::{
    C5B5_MAX_COPY_CHUNK, SHARED_LLM_FALLBACK_TOTAL_MIB, push_c5b5_copy_cmd, push_c5b5_sem_release,
    shared_llm_budget_mib,
};

use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;
use crate::nvgpu::{flush_dma_pub, pci_gpu_bar0, vram_size_mib, wr32_pub};
use crate::nvgpu_exec::{LoadedKernels, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};

const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;
const LMEM_BYTES: u64 = 32 << 20;
const LMEM_PER_TPC: u64 = 0x12_0000;
const CODE_BYTES: u64 = 8 << 20;
const STAGE_TOTAL_BYTES: u64 = 4 << 20;
const SCRATCH_QMD_OFF: usize = (STAGE_TOTAL_BYTES as usize) - 0x1000;
const STAGE_USABLE_BYTES: usize = SCRATCH_QMD_OFF;
const CARD_OPEN_TIMEOUT_MS: u64 = 2_500;
const CARD_RPC_TIMEOUT_MS: u64 = 2_000;
const CARD_LEAVE_TIMEOUT_MS: u64 = 5_000;

/// GPU-visible coherent sysmem buffer abstracting native contiguous RAM vs discontiguous
/// GPU-service [`SharedMemory`]. Every shared access enters [`SharedMemory::enter`].
#[derive(Clone)]
pub struct GpuSysBuf {
    gpu_va: u64,
    len: usize,
    backing: GpuSysBacking,
}

#[derive(Clone)]
enum GpuSysBacking {
    Native {
        cpu_pa: u64,
    },
    Shared {
        mem: Arc<SharedMemory>,
        base_off: usize,
    },
}

impl GpuSysBuf {
    pub fn from_native(gpu_va: u64, cpu_pa: u64, len: usize) -> Self {
        Self {
            gpu_va,
            len,
            backing: GpuSysBacking::Native { cpu_pa },
        }
    }

    pub fn from_shared(gpu_va: u64, mem: Arc<SharedMemory>, base_off: usize, len: usize) -> Self {
        Self {
            gpu_va,
            len,
            backing: GpuSysBacking::Shared { mem, base_off },
        }
    }

    #[inline]
    pub fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Returns a zero-copy sub-view within this buffer.
    pub fn slice(&self, off: usize, len: usize) -> Self {
        assert!(
            off.checked_add(len).is_some_and(|e| e <= self.len),
            "GpuSysBuf slice out of bounds"
        );
        let backing = match &self.backing {
            GpuSysBacking::Native { cpu_pa } => GpuSysBacking::Native {
                cpu_pa: cpu_pa + off as u64,
            },
            GpuSysBacking::Shared { mem, base_off } => GpuSysBacking::Shared {
                mem: mem.clone(),
                base_off: base_off + off,
            },
        };
        Self {
            gpu_va: self.gpu_va + off as u64,
            len,
            backing,
        }
    }

    pub fn write_bytes(&self, off: usize, data: &[u8]) -> Result<(), String> {
        if off.checked_add(data.len()).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::write_bytes out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        (*cpu_pa + off as u64) as *mut u8,
                        data.len(),
                    );
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.write_bytes(base_off + off, data) {
                    return Err(String::from("shared card memory write out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn read_bytes(&self, off: usize, out: &mut [u8]) -> Result<(), String> {
        if off.checked_add(out.len()).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::read_bytes out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                fence(Ordering::Acquire);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (*cpu_pa + off as u64) as *const u8,
                        out.as_mut_ptr(),
                        out.len(),
                    );
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.read_bytes(base_off + off, out) {
                    return Err(String::from("shared card memory read out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn write_u32(&self, off: usize, val: u32) -> Result<(), String> {
        self.write_bytes(off, &val.to_le_bytes())
    }

    pub fn read_u32(&self, off: usize) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_bytes(off, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn write_u64(&self, off: usize, val: u64) -> Result<(), String> {
        self.write_bytes(off, &val.to_le_bytes())
    }

    pub fn read_u64(&self, off: usize) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_bytes(off, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn write_f32_slice(&self, off: usize, src: &[f32]) -> Result<(), String> {
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr() as *const u8, core::mem::size_of_val(src))
        };
        self.write_bytes(off, bytes)
    }

    pub fn read_f32_slice(&self, off: usize, dst: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                core::mem::size_of_val(dst),
            )
        };
        self.read_bytes(off, bytes)
    }

    pub fn zero(&self, off: usize, len: usize) -> Result<(), String> {
        if off.checked_add(len).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::zero out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                unsafe {
                    core::ptr::write_bytes((*cpu_pa + off as u64) as *mut u8, 0, len);
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.zero_bytes(base_off + off, len) {
                    return Err(String::from("shared card memory zero out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn flush(&self, off: usize, len: usize) {
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                flush_dma_pub(*cpu_pa + off as u64, len);
            }
            GpuSysBacking::Shared { .. } => {
                // Shared pages are mapped COHERENCY_CACHED with PCIe cache snooping enabled.
                fence(Ordering::SeqCst);
            }
        }
    }

    pub fn patch_qmd(&self, off: usize, f: impl FnOnce(&mut QmdV203)) -> Result<(), String> {
        let mut q = QmdV203::zeroed();
        self.read_bytes(off, &mut q.bytes)?;
        f(&mut q);
        self.write_bytes(off, &q.bytes)?;
        self.flush(off, 256);
        Ok(())
    }
}

static SHARED_CARD_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
static COMPUTE_PAUSED: AtomicBool = AtomicBool::new(false);

pub fn is_shared_card_unsupported() -> bool {
    SHARED_CARD_UNSUPPORTED.load(Ordering::Acquire)
}

pub fn clear_shared_card_unsupported() {
    SHARED_CARD_UNSUPPORTED.store(false, Ordering::Release);
}

pub fn is_compute_paused() -> bool {
    COMPUTE_PAUSED.load(Ordering::Acquire)
}

pub fn set_compute_paused(paused: bool) {
    COMPUTE_PAUSED.store(paused, Ordering::Release);
}

enum PendingGive {
    Window {
        window: ReadWindow,
        deadline_ns: u64,
    },
    Vram {
        id: u32,
        deadline_ns: u64,
    },
    Sys {
        id: u32,
        deadline_ns: u64,
    },
}

/// Non-blocking teardown handle for a detached [`SharedCardState`].
///
/// Drops every shared-memory handle immediately so `CardLink::leave()` can send `CardClose`,
/// then polls [`gpu_bridge::card_leave_poll`] before closing any active IOMMU [`ReadWindow`].
pub struct SharedCardLeaveJob {
    window: Option<ReadWindow>,
    deadline_ns: u64,
    done: bool,
    leave_outcome: cranos_runtime::model_arena_reclaim::CardLeavePoll,
    quarantined: bool,
}

impl SharedCardLeaveJob {
    /// Starts a non-blocking `CardClose` poll for an already-detached `CardLink` (no IOMMU window).
    pub fn start_link_only() -> Self {
        gpu_bridge::card_leave_start();
        let deadline_ns = cpu::now_nanos().saturating_add(CARD_LEAVE_TIMEOUT_MS * 1_000_000);
        Self {
            window: None,
            deadline_ns,
            done: false,
            leave_outcome: cranos_runtime::model_arena_reclaim::CardLeavePoll::Pending,
            quarantined: false,
        }
    }

    /// Returns the terminal `CardClose` poll outcome (distinguishing service confirmation from timeout).
    pub fn leave_outcome(&self) -> cranos_runtime::model_arena_reclaim::CardLeavePoll {
        self.leave_outcome
    }

    /// Returns `true` if IOMMU `ReadWindow` close failed and weights pages were quarantined.
    pub fn quarantined(&self) -> bool {
        self.quarantined
    }

    /// Preserves any associated IOMMU window and extended deadline when deduplicating a second
    /// leave handle onto an already active [`SharedCardLeaveJob`].
    pub fn merge_from(&mut self, other: &mut Self) {
        if self.window.is_none() {
            self.window = other.window.take();
        }
        self.deadline_ns = self.deadline_ns.max(other.deadline_ns);
    }

    /// Marks this handle disarmed after handing ownership of the in-flight `CardClose` to an
    /// existing coordinator so dropping it never blocks Core 0.
    pub fn disarm(&mut self) {
        self.window = None;
        self.done = true;
    }

    /// Advances non-blocking `CardClose` teardown; returns `true` once closed (or timed out)
    /// and any associated IOMMU weights window has been closed or quarantined.
    pub fn poll(&mut self) -> bool {
        if self.done {
            return true;
        }
        let outcome = gpu_bridge::card_leave_poll(self.deadline_ns);
        if !outcome.is_done() {
            return false;
        }
        self.leave_outcome = outcome;
        if let Some(window) = self.window.take()
            && !crate::iommu::close_gpu_read_window()
        {
            crate::mem::quarantine_model_weights(window);
            self.quarantined = true;
        }
        self.done = true;
        true
    }
}

impl Drop for SharedCardLeaveJob {
    fn drop(&mut self) {
        if !self.done {
            self.leave_outcome = gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            if let Some(window) = self.window.take()
                && !crate::iommu::close_gpu_read_window()
            {
                crate::mem::quarantine_model_weights(window);
                self.quarantined = true;
            }
            self.done = true;
        }
    }
}

pub struct SharedCardState {
    open: OpenCard,
    bar0: u64,
    compute_q: CardQueue,
    copy_q: CardQueue,
    local_mem: CardMemory,
    code_mem: CardMemory,
    code_cur: u64,
    code_base_mark: u64,
    stage_mem: CardMemory,
    stage_buf: GpuSysBuf,
    scratch_qmd: GpuSysBuf,
    vram_allocs: Vec<CardMemory>,
    vram_total_mib: u64,
    vram_bytes_used: u64,
    sys_allocs: Vec<CardMemory>,
    weights_window: Option<(u32, ReadWindow, u64)>,
    pending_window: Option<(ReadWindow, u64)>,
    pending_vram_take: Option<u64>,
    pending_sys_take: Option<(u64, u64)>,
    pending_give: Option<PendingGive>,
    last_copy_sem: u32,
    last_compute_sem: u32,
    planned_compute_sem: u32,
    pub kernels: LoadedKernels,
    lost: bool,
}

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
}

impl SharedCardOpenJob {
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
            let now = cpu::now_nanos();
            if now.saturating_sub(last_pump) >= 4_000_000 {
                crate::fb::pump_live_without_net();
                crate::input::poll_serial();
                last_pump = now;
            }
            crate::tools::tick_gpu_service_once();
            core::hint::spin_loop();
        }
    }

    fn submit_channel_inits(&mut self) -> Result<(u32, u32), String> {
        let classes = crate::nvgpu::probed_nv_arch().active_classes_or_turing();
        // Initialize compute subchannel 1 (0xC5C0 Turing / 0xC7C0 Ampere / 0xC9C0 Ada) and queue host semaphore release.
        let c_sem = self.compute_q.ended_address();
        let c_target = self.compute_q.next_number();
        let lmem_va = self.local_mem.address;
        let init_comp = [
            head(1, 0x0000, 1),
            classes.compute,
            head(1, 0x07B0, 2),
            (LOCAL_MEM_WINDOW >> 32) as u32,
            LOCAL_MEM_WINDOW as u32,
            head(1, 0x02A0, 2),
            (SHARED_MEM_WINDOW >> 32) as u32,
            SHARED_MEM_WINDOW as u32,
            head(1, 0x0310, 1),
            classes.spa_version(),
            head(1, 0x0790, 2),
            (lmem_va >> 32) as u32,
            lmem_va as u32,
            head(1, 0x02E4, 3),
            (LMEM_PER_TPC >> 32) as u32,
            LMEM_PER_TPC as u32,
            0xFF,
            head(0, 0x005C, 5),
            c_sem as u32,
            (c_sem >> 32) as u32,
            c_target,
            0,
            0x0110_0001,
        ];
        self.submit_compute_words(&init_comp)?;
        self.last_compute_sem = c_target;
        self.planned_compute_sem = c_target;

        // Initialize copy subchannel 4 (0xC5B5 Turing / 0xC7B5 Ampere & Ada) and queue semaphore release.
        let d_sem = self.copy_q.ended_address();
        let d_target = self.copy_q.next_number();
        let init_copy = [
            head(4, 0x0000, 1),
            classes.dma_copy,
            head(4, 0x0240, 3),
            (d_sem >> 32) as u32,
            d_sem as u32,
            d_target,
            head(4, 0x0300, 1),
            (1 << 2) | (1 << 3),
        ];
        self.submit_copy_words(&init_copy)?;
        self.last_copy_sem = d_target;
        Ok((c_target, d_target))
    }

    fn upload_base_kernel_slot(&mut self, idx: usize) -> Result<(), String> {
        match idx {
            0 => self.kernels.vec_add = self.upload_kernel_blob(&nvgpu_kernels::K_VEC_ADD)?,
            1 => self.kernels.bw_read = self.upload_kernel_blob(&nvgpu_kernels::K_BW_READ)?,
            2 => {
                self.kernels.repack_q8_0 = self.upload_kernel_blob(&nvgpu_kernels::K_REPACK_Q8_0)?
            }
            3 => {
                self.kernels.embed_q8_0_f32 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_EMBED_Q8_0_F32)?
            }
            4 => {
                self.kernels.rms_norm_quant_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?
            }
            5 => {
                self.kernels.quant_f32_to_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?
            }
            6 => {
                self.kernels.swiglu_quant_q8_0 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?
            }
            7 => {
                self.kernels.matvec_q8_0_dp4a =
                    self.upload_kernel_blob(&nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?
            }
            8 => {
                self.kernels.rope_kv_store_f16 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_ROPE_KV_STORE_F16)?
            }
            9 => {
                self.kernels.gqa_attn_f16_hd128 =
                    self.upload_kernel_blob(&nvgpu_kernels::K_GQA_ATTN_F16_HD128)?
            }
            10 => {
                self.kernels.argmax_f32 = self.upload_kernel_blob(&nvgpu_kernels::K_ARGMAX_F32)?
            }
            11 => {
                self.kernels.ui_aurora_1080p =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?
            }
            12 => {
                self.kernels.ui_composite_rect =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?
            }
            13 => {
                self.kernels.ui_frost_box_h =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?
            }
            14 => {
                self.kernels.ui_frost_box_v_masked =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED)?
            }
            15 => {
                self.kernels.ui_glass_blur_h =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?
            }
            16 => {
                self.kernels.ui_glass_blur_v_tint =
                    self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT)?
            }
            _ => {}
        }
        Ok(())
    }

    #[inline]
    pub fn stage_bytes(&self) -> usize {
        STAGE_USABLE_BYTES
    }

    #[inline]
    pub fn bar0(&self) -> u64 {
        self.bar0
    }

    pub fn is_lost(&self) -> bool {
        self.lost || gpu_bridge::card_is_lost()
    }

    fn read_error_words(&self, queue: usize) -> (u32, u32) {
        let mut w = [0u32; 4];
        if let Some(used) = self.open.memory.enter()
            && used.read(error_at(queue), &mut w)
        {
            return (w[2], w[3]);
        }
        (0, 0)
    }

    fn submit_compute_words(&mut self, words: &[u32]) -> Result<(), String> {
        let bar0 = self.bar0;
        let tok = self.open.tokens[0];
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        loop {
            match self
                .compute_q
                .submit(words, || wr32_pub(bar0, NV_USERMODE_DOORBELL, tok))
            {
                Ok(true) => return Ok(()),
                Ok(false) => {
                    if self.compute_q.in_flight().unwrap_or(SLOTS) < SLOTS {
                        return Err(String::from("invalid compute command word count"));
                    }
                    if cpu::now_nanos() >= deadline {
                        self.lost = true;
                        return Err(String::from("compute queue full timeout"));
                    }
                    core::hint::spin_loop();
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("compute queue failed: {err:?}"));
                }
            }
        }
    }

    fn submit_copy_words(&mut self, words: &[u32]) -> Result<(), String> {
        let bar0 = self.bar0;
        let tok = self.open.tokens[1];
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        loop {
            match self
                .copy_q
                .submit(words, || wr32_pub(bar0, NV_USERMODE_DOORBELL, tok))
            {
                Ok(true) => return Ok(()),
                Ok(false) => {
                    if self.copy_q.in_flight().unwrap_or(SLOTS) < SLOTS {
                        return Err(String::from("invalid copy command word count"));
                    }
                    if cpu::now_nanos() >= deadline {
                        self.lost = true;
                        return Err(String::from("copy queue full timeout"));
                    }
                    core::hint::spin_loop();
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("copy queue failed: {err:?}"));
                }
            }
        }
    }

    pub fn upload_kernel_blob(&mut self, blob: &NvKernelBlob) -> Result<u64, String> {
        // Include 16 KiB trailing guard zeros so SM instruction prefetch never faults.
        let alloc_sz = (((blob.code.len() as u64) + 0xFFF) & !0xFFF) + 0x4000;
        if self.code_cur.saturating_add(alloc_sz) > self.code_mem.bytes {
            return Err(format!(
                "shared code VRAM exhausted uploading {}",
                blob.name
            ));
        }
        let va = self.code_mem.address + self.code_cur;
        self.zero_vram_range(va, alloc_sz as usize)?;
        self.upload_bytes_to_vram(va, blob.code)?;
        self.code_cur += alloc_sz;
        Ok(va)
    }

    pub fn alloc_vram_mapped(&mut self, size: u64) -> Result<(u64, u64), String> {
        let (va, _) = self.alloc_vram_slab(size)?;
        Ok((va, 0))
    }

    pub fn alloc_vram_slab(&mut self, size: u64) -> Result<(u64, u32), String> {
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        let mem =
            gpu_bridge::card_take(MemoryKind::Card, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
                if e == CardError::Lost {
                    self.lost = true;
                }
                format!("shared card_take VRAM ({sz} B) failed: {e:?}")
            })?;
        let va = mem.address;
        let id = mem.id;
        self.vram_bytes_used = self.vram_bytes_used.saturating_add(mem.bytes);
        self.vram_allocs.push(mem);
        Ok((va, id))
    }

    /// True while any asynchronous `CardTake` or `CardGive` RPC is awaiting a GPU-service reply.
    #[inline]
    pub fn has_pending_card_rpc(&self) -> bool {
        self.pending_window.is_some()
            || self.pending_vram_take.is_some()
            || self.pending_sys_take.is_some()
            || self.pending_give.is_some()
    }

    /// Returns the already-mapped shared weights [`ReadWindow`] GPU VA without issuing any RPC.
    #[inline]
    pub fn weights_window_va(&self, phys: u64, cap: u64) -> Option<u64> {
        self.weights_window
            .filter(|(_, w, _)| w.hpa() == phys && w.bytes() == cap)
            .map(|(_, _, va)| va)
    }

    /// Starts an asynchronous `CardTake(Card)` VRAM slab allocation without blocking Core 0.
    pub fn start_vram_slab(&mut self, size: u64) -> Result<(), String> {
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        gpu_bridge::card_take_start(MemoryKind::Card, sz).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_take VRAM ({sz} B) start failed: {e:?}")
        })?;
        self.pending_vram_take =
            Some(cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000));
        Ok(())
    }

    /// Polls an in-flight [`start_vram_slab`] without blocking Core 0.
    pub fn poll_vram_slab(&mut self) -> Option<Result<(u64, u32), String>> {
        let deadline_ns = self.pending_vram_take?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_vram_take = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let va = mem.address;
                let id = mem.id;
                self.vram_bytes_used = self.vram_bytes_used.saturating_add(mem.bytes);
                self.vram_allocs.push(mem);
                Some(Ok((va, id)))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_take VRAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared card_take VRAM failed: {err:?}")))
            }
        }
    }

    /// Starts an asynchronous `CardTake(Shared)` sysmem allocation without blocking Core 0.
    pub fn start_sys_buf(&mut self, size: u64) -> Result<(), String> {
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        gpu_bridge::card_take_start(MemoryKind::Shared, sz).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_take RAM ({sz} B) start failed: {e:?}")
        })?;
        self.pending_sys_take = Some((
            sz,
            cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000),
        ));
        Ok(())
    }

    /// Polls an in-flight [`start_sys_buf`] without blocking Core 0.
    pub fn poll_sys_buf(&mut self) -> Option<Result<GpuSysBuf, String>> {
        let (sz, deadline_ns) = self.pending_sys_take?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_sys_take = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let Some(shared) = mem.shared.clone() else {
                    self.lost = true;
                    return Some(Err(String::from(
                        "card_take Shared returned no SharedMemory",
                    )));
                };
                let buf = GpuSysBuf::from_shared(mem.address, shared, 0, sz as usize);
                if let Err(err) = buf.zero(0, sz as usize) {
                    self.sys_allocs.push(mem);
                    return Some(Err(err));
                }
                self.sys_allocs.push(mem);
                Some(Ok(buf))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_take RAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!(
                    "shared card_take RAM ({sz} B) failed: {err:?}"
                )))
            }
        }
    }

    pub fn is_gpu_idle(&mut self) -> Result<bool, String> {
        if self.is_lost() {
            self.lost = true;
            return Err(String::from("compute worker lost"));
        }
        let c_idle = self.compute_q.in_flight().map_err(|e| {
            self.lost = true;
            format!("compute queue lost: {e:?}")
        })? == 0;
        let d_idle = self.copy_q.in_flight().map_err(|e| {
            self.lost = true;
            format!("copy queue lost: {e:?}")
        })? == 0;
        Ok(c_idle && d_idle)
    }

    /// Returns one VRAM slab to the compute worker after draining all copy and compute fences.
    /// Keeps the allocation entry intact if drain or `CardGive` fails so teardown releases it safely.
    pub fn give_vram_slab(&mut self, card_id: u32) -> Result<(), String> {
        self.drain_idle(2_000)?;
        let Some(pos) = self.vram_allocs.iter().position(|m| m.id == card_id) else {
            return Ok(());
        };
        gpu_bridge::card_give(card_id, CARD_RPC_TIMEOUT_MS).map_err(|e| {
            if e == CardError::Lost {
                self.lost = true;
            }
            format!("shared card_give VRAM ({card_id}) failed: {e:?}")
        })?;
        let mem = self.vram_allocs.remove(pos);
        self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
        Ok(())
    }

    /// Starts an asynchronous `CardGive` for one VRAM slab without blocking Core 0.
    /// Caller must ensure `is_gpu_idle()? == true` before starting.
    /// Returns `Ok(true)` if the slab was already released, `Ok(false)` once the async RPC is in flight.
    pub fn start_give_vram_slab(&mut self, card_id: u32) -> Result<bool, String> {
        if !self.vram_allocs.iter().any(|m| m.id == card_id) {
            return Ok(true);
        }
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is already in flight"));
        }
        if let Err(e) = gpu_bridge::card_give_start(card_id) {
            if e == CardError::Lost {
                self.lost = true;
            }
            return Err(format!(
                "shared card_give VRAM ({card_id}) start failed: {e:?}"
            ));
        }
        self.pending_give = Some(PendingGive::Vram {
            id: card_id,
            deadline_ns: cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000),
        });
        Ok(false)
    }

    /// Polls an in-flight [`Self::start_give_vram_slab`] without blocking Core 0.
    pub fn poll_give_vram_slab(&mut self) -> Option<Result<(), String>> {
        let &PendingGive::Vram { id, deadline_ns } = self.pending_give.as_ref()? else {
            return None;
        };
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_give = None;
        match ans {
            Ok(CardAnswer::Given) => {
                if let Some(pos) = self.vram_allocs.iter().position(|m| m.id == id) {
                    let mem = self.vram_allocs.remove(pos);
                    self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
                }
                Some(Ok(()))
            }
            Ok(_) => {
                self.lost = true;
                Some(Err(String::from("shared card_give VRAM unexpected reply")))
            }
            Err(err) => {
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared card_give VRAM ({id}) failed: {err:?}")))
            }
        }
    }

    pub fn alloc_vram_zeroed_mapped(&mut self, size: u64) -> Result<(u64, u64), String> {
        let (va, pa) = self.alloc_vram_mapped(size)?;
        self.zero_vram_range(va, size as usize)?;
        Ok((va, pa))
    }

    pub fn alloc_sys_buf(&mut self, size: u64) -> Result<GpuSysBuf, String> {
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        let mem =
            gpu_bridge::card_take(MemoryKind::Shared, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
                if e == CardError::Lost {
                    self.lost = true;
                }
                format!("shared card_take RAM ({sz} B) failed: {e:?}")
            })?;
        let Some(shared) = mem.shared.clone() else {
            return Err(String::from("card_take Shared returned no SharedMemory"));
        };
        let buf = GpuSysBuf::from_shared(mem.address, shared, 0, sz as usize);
        buf.zero(0, sz as usize)?;
        self.sys_allocs.push(mem);
        Ok(buf)
    }

    pub fn model_arena_empty(&self) -> bool {
        self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.weights_window.is_none()
            && !self.has_pending_card_rpc()
    }

    /// Starts non-blocking IOMMU + `CardTake(Window)` mapping for the read-only model weights
    /// range. Returns `Ok(Some(va))` if already mapped, or `Ok(None)` when an async RPC was
    /// started (poll via [`poll_model_arena_ro`]).
    pub fn start_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<Option<u64>, String> {
        if let Some(va) = self.weights_window_va(phys, cap) {
            return Ok(Some(va));
        }
        if let Some((win, _)) = self.pending_window {
            if win.hpa() == phys && win.bytes() == cap {
                return Ok(None);
            }
            return Err(String::from(
                "another shared weights window map is in flight",
            ));
        }
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is in flight"));
        }
        self.close_weights_window()?;
        let expected = crate::mem::model_weights_window().ok_or_else(|| {
            String::from("no weights-only physical range available for ReadWindow")
        })?;
        if expected.hpa() != phys || expected.bytes() != cap {
            return Err(format!(
                "weights window mismatch: requested {phys:#x}+{cap:#x}, active {:#x}+{:#x}",
                expected.hpa(),
                expected.bytes()
            ));
        }
        crate::iommu::open_gpu_read_window(expected)?;
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Window, expected.bytes()) {
            if !crate::iommu::close_gpu_read_window() {
                crate::mem::quarantine_model_weights(expected);
            }
            if err == CardError::Lost {
                self.lost = true;
            }
            return Err(format!("shared weights window map start failed: {err:?}"));
        }
        let timeout_ms = window_timeout_ms(expected.bytes());
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        self.pending_window = Some((expected, deadline_ns));
        Ok(None)
    }

    /// Polls an in-flight [`start_model_arena_ro`] without blocking Core 0.
    pub fn poll_model_arena_ro(&mut self) -> Option<Result<u64, String>> {
        let (expected, deadline_ns) = self.pending_window?;
        let ans = gpu_bridge::card_poll_answer(deadline_ns)?;
        self.pending_window = None;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let va = mem.address;
                self.weights_window = Some((mem.id, expected, va));
                Some(Ok(va))
            }
            Ok(_) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                self.lost = true;
                Some(Err(String::from("shared weights window unexpected reply")))
            }
            Err(err) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared weights window map failed: {err:?}")))
            }
        }
    }

    /// Maps the 2 MiB-aligned weights-only [`ReadWindow`] through AMD-Vi (`IR=1, IW=0`) and
    /// NVIDIA RM (`dma_buf` `DMA_TO_DEVICE`) into a single contiguous read-only GPU VA range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if let Some(va) = self.start_model_arena_ro(phys, cap)? {
            return Ok(va);
        }
        let mut last_pump = cpu::now_nanos();
        loop {
            if let Some(res) = self.poll_model_arena_ro() {
                return res;
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(last_pump) >= 4_000_000 {
                crate::fb::pump_live_without_net();
                crate::input::poll_serial();
                last_pump = now;
            }
            crate::tools::tick_gpu_service_once();
            core::hint::spin_loop();
        }
    }

    pub fn ensure_weights_window_closed(&mut self) -> Result<(), String> {
        self.close_weights_window()
    }

    /// Advances non-blocking teardown of any active or pending shared weights [`ReadWindow`].
    /// Returns `Ok(true)` once closed, `Ok(false)` while waiting for GPU fences or `CardGive`.
    pub fn step_close_weights_window(&mut self) -> Result<bool, String> {
        if self.pending_window.is_some() && self.poll_model_arena_ro().is_none() {
            return Ok(false);
        }
        if let Some(PendingGive::Window {
            window,
            deadline_ns,
        }) = self.pending_give
        {
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            self.pending_give = None;
            match ans {
                Ok(CardAnswer::Given) => {
                    self.weights_window = None;
                    if !crate::iommu::close_gpu_read_window() {
                        crate::mem::quarantine_model_weights(window);
                    }
                    return Ok(true);
                }
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared weights window give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared weights window give failed: {err:?}"));
                }
            }
        }
        if self.pending_give.is_some() {
            return Err(String::from(
                "another shared card_give is already in flight",
            ));
        }
        let Some((id, window, _)) = self.weights_window else {
            return Ok(true);
        };
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Err(err) = gpu_bridge::card_give_start(id) {
            self.lost = true;
            return Err(format!("shared weights window give start failed: {err:?}"));
        }
        let timeout_ms = window_give_timeout_ms(window.bytes());
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        self.pending_give = Some(PendingGive::Window {
            window,
            deadline_ns,
        });
        Ok(false)
    }

    fn close_weights_window(&mut self) -> Result<(), String> {
        let mut last_pump = cpu::now_nanos();
        loop {
            if self.step_close_weights_window()? {
                return Ok(());
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(last_pump) >= 4_000_000 {
                crate::fb::pump_live_without_net();
                crate::input::poll_serial();
                last_pump = now;
            }
            crate::tools::tick_gpu_service_once();
            core::hint::spin_loop();
        }
    }

    pub fn vram_cursor(&self) -> u64 {
        self.vram_allocs.len() as u64
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        let keep = mark as usize;
        if keep >= self.vram_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            // Never return VRAM while fences may still run; teardown/CardClose will release it.
            return;
        }
        while self.vram_allocs.len() > keep {
            let Some(id) = self.vram_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            if let Some(mem) = self.vram_allocs.pop() {
                self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
            }
        }
    }

    pub fn sys_cursor(&self) -> usize {
        self.sys_allocs.len()
    }

    pub fn restore_sys_cursor(&mut self, mark: usize) {
        if mark >= self.sys_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            return;
        }
        while self.sys_allocs.len() > mark {
            let Some(id) = self.sys_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            let _ = self.sys_allocs.pop();
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights [`ReadWindow`]
    /// so upload jobs do not discard and re-map the window prepared by `MappingWeightsWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.pending_give.is_none()
            && (keep_weights_window
                || (self.weights_window.is_none() && self.pending_window.is_none()))
        {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !keep_weights_window
            && (self.weights_window.is_some()
                || self.pending_window.is_some()
                || matches!(self.pending_give, Some(PendingGive::Window { .. })))
            && !self.step_close_weights_window()?
        {
            return Ok(false);
        }
        if let Some(pg) = &self.pending_give {
            let deadline_ns = match *pg {
                PendingGive::Window { deadline_ns, .. }
                | PendingGive::Vram { deadline_ns, .. }
                | PendingGive::Sys { deadline_ns, .. } => deadline_ns,
            };
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            let finished = self.pending_give.take().expect("pending_give checked");
            match ans {
                Ok(CardAnswer::Given) => match finished {
                    PendingGive::Window { window, .. } => {
                        self.weights_window = None;
                        if !crate::iommu::close_gpu_read_window() {
                            crate::mem::quarantine_model_weights(window);
                        }
                    }
                    PendingGive::Vram { id, .. } => {
                        if let Some(pos) = self.vram_allocs.iter().position(|m| m.id == id) {
                            let mem = self.vram_allocs.remove(pos);
                            self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
                        }
                    }
                    PendingGive::Sys { id, .. } => {
                        if let Some(pos) = self.sys_allocs.iter().position(|m| m.id == id) {
                            let _ = self.sys_allocs.remove(pos);
                        }
                    }
                },
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared card_give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared card_give failed: {err:?}"));
                }
            }
        }
        if self.vram_allocs.is_empty() && self.sys_allocs.is_empty() {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Some(id) = self.vram_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!(
                    "shared card_give VRAM ({id}) start failed: {err:?}"
                ));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Vram { id, deadline_ns });
            return Ok(false);
        }
        if let Some(id) = self.sys_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!("shared card_give RAM ({id}) start failed: {err:?}"));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Sys { id, deadline_ns });
            return Ok(false);
        }
        self.code_cur = self.code_base_mark;
        self.planned_compute_sem = self.last_compute_sem;
        Ok(true)
    }

    pub fn reset_model_arena(&mut self) {
        let mut last_pump = cpu::now_nanos();
        loop {
            match self.step_reset_model_arena(false) {
                Ok(true) | Err(_) => return,
                Ok(false) => {
                    let now = cpu::now_nanos();
                    if now.saturating_sub(last_pump) >= 4_000_000 {
                        crate::fb::pump_live_without_net();
                        crate::input::poll_serial();
                        last_pump = now;
                    }
                    crate::tools::tick_gpu_service_once();
                    core::hint::spin_loop();
                }
            }
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        self.vram_total_mib
    }

    pub fn vram_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, gpu_bridge::active_venus_client_count())
    }

    pub fn vram_solo_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, 0)
    }

    pub fn vram_used_mib(&self) -> u64 {
        self.vram_bytes_used >> 20
    }

    pub fn vram_free_mib(&self) -> u64 {
        self.vram_budget_mib().saturating_sub(self.vram_used_mib())
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        self.vram_solo_budget_mib()
            .saturating_sub(self.vram_used_mib())
    }

    pub fn zero_vram_range(&mut self, dst_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let clear_len = len.min(STAGE_USABLE_BYTES);
        self.stage_buf.zero(0, clear_len)?;
        self.stage_buf.flush(0, clear_len);
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(clear_len);
            self.dma_copy_sync(dst_va + off as u64, self.stage_buf.gpu_va(), chunk)?;
            off += chunk;
        }
        Ok(())
    }

    pub fn upload_bytes_to_vram(&mut self, dst_va: u64, src: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(STAGE_USABLE_BYTES);
            self.stage_buf.write_bytes(0, &src[off..off + chunk])?;
            self.stage_buf.flush(0, chunk);
            self.dma_copy_sync(dst_va + off as u64, self.stage_buf.gpu_va(), chunk)?;
            off += chunk;
        }
        Ok(())
    }

    pub fn download_bytes_from_vram(&mut self, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < dst.len() {
            let chunk = (dst.len() - off).min(STAGE_USABLE_BYTES);
            self.dma_copy_sync(self.stage_buf.gpu_va(), src_va + off as u64, chunk)?;
            self.stage_buf.read_bytes(0, &mut dst[off..off + chunk])?;
            off += chunk;
        }
        Ok(())
    }

    pub fn dma_copy_sync(&mut self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let target = self.dma_copy_batch_async(&[(dst_va, src_va, len)])?;
        self.wait_copy_sem(target, 4_000, "shared_dma_copy")
    }

    /// Submits one or more `(dst_va, src_va, len)` copies on `0xC5B5`, chunked to `<= 60` words
    /// per `CardQueue::submit` (`SLOT_WORDS = 64`), with zero heap allocations.
    pub fn dma_copy_batch_async(&mut self, copies: &[(u64, u64, usize)]) -> Result<u32, String> {
        // Stream <= 1 GiB segments directly into a stack 64-word buffer: up to 6 copies (54 words)
        // + 6 semaphore words = 60 <= 64 words per ring slot, zero Vec allocations.
        let sem_va = self.copy_q.ended_address();
        let mut pb = [0u32; 64];
        let mut pb_len = 0usize;
        let mut chunk_copies = 0usize;
        let mut submitted_any = false;
        let mut last_target = self.last_copy_sem;

        for &(dst, src, len) in copies {
            let mut off = 0usize;
            while off < len {
                let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
                let pushed = push_c5b5_copy_cmd(
                    &mut pb,
                    &mut pb_len,
                    dst + off as u64,
                    src + off as u64,
                    chunk as u32,
                );
                debug_assert!(pushed);
                chunk_copies += 1;
                off += chunk;
                if chunk_copies == 6 {
                    let target = self.copy_q.next_number();
                    let sem_ok = push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, target);
                    debug_assert!(sem_ok);
                    self.submit_copy_words(&pb[..pb_len])?;
                    last_target = target;
                    self.last_copy_sem = target;
                    submitted_any = true;
                    pb_len = 0;
                    chunk_copies = 0;
                }
            }
        }

        if chunk_copies > 0 || !submitted_any {
            let target = self.copy_q.next_number();
            let sem_ok = push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, target);
            debug_assert!(sem_ok);
            self.submit_copy_words(&pb[..pb_len])?;
            last_target = target;
            self.last_copy_sem = target;
        }
        Ok(last_target)
    }

    pub fn poll_copy_sem(&mut self, target: u32) -> bool {
        match self.copy_q.has_ended(target) {
            Ok(done) => done,
            Err(_) => {
                self.lost = true;
                false
            }
        }
    }

    pub fn poll_copy_sem_with_deadline(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        if self.is_lost() {
            self.lost = true;
            return Err(format!("{label}: compute worker lost"));
        }
        match self.copy_q.has_ended(target) {
            Ok(true) => Ok(true),
            Ok(false) if cpu::now_nanos() < deadline => Ok(false),
            Ok(false) => {
                let (info, st) = self.read_error_words(1);
                self.lost = true;
                Self::log_recent_service_dmesg(label);
                Err(format!(
                    "{label}: copy timeout (target={target}, err={info}/{st:#x})"
                ))
            }
            Err(err) => {
                self.lost = true;
                Err(format!("{label}: copy queue error {err:?}"))
            }
        }
    }

    /// Summarizes the fixed shared-card GPU VA regions for fault diagnostics.
    pub fn debug_va_summary(&self) -> String {
        let snap = CardVaSummary {
            open_va: self.open.address,
            local_va: self.local_mem.address,
            code_va: self.code_mem.address,
            code_cur: self.code_cur,
            stage_va: self.stage_mem.address,
            win_va: self.weights_window.map_or(0, |(_, _, va)| va),
            vram_count: self.vram_allocs.len(),
            sys_count: self.sys_allocs.len(),
        };
        let mut out = String::with_capacity(144);
        write_card_va_summary_into(&mut out, &snap);
        out
    }

    fn log_recent_service_dmesg(label: &str) {
        let lines = gpu_bridge::recent_service_serial_lines();
        let skip = lines.len().saturating_sub(8);
        for line in &lines[skip..] {
            kprintln!("[nvgpu-card] {label} svc_dmesg: {line}");
        }
    }

    pub fn wait_copy_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        let now0 = cpu::now_nanos();
        let deadline = now0.saturating_add(timeout_ms.saturating_mul(1_000_000));
        let mut last_pump = now0;
        loop {
            match self.copy_q.has_ended(target) {
                Ok(true) => return Ok(()),
                Ok(false) => {
                    if gpu_bridge::card_is_lost() {
                        self.lost = true;
                        return Err(format!("{label}: compute worker lost"));
                    }
                    let now = cpu::now_nanos();
                    if now >= deadline {
                        let (info, st) = self.read_error_words(1);
                        self.lost = true;
                        Self::log_recent_service_dmesg(label);
                        return Err(format!(
                            "{label}: copy timeout (target={target}, err={info}/{st:#x})"
                        ));
                    }
                    if now.saturating_sub(last_pump) >= 8_000_000 {
                        crate::fb::pump_live_without_net();
                        last_pump = now;
                    }
                    core::hint::spin_loop();
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("{label}: copy queue error {err:?}"));
                }
            }
        }
    }

    pub fn is_copy_idle(&mut self) -> bool {
        self.copy_q.in_flight().is_ok_and(|n| n == 0)
    }

    pub fn compute_sem_va(&self) -> u64 {
        self.compute_q.ended_address()
    }

    /// Reserves the next sequential compute semaphore number (supports pre-allocating multiple
    /// chained targets in one batch, as `nvgpu_qwen4` does across 40 layers, matching each
    /// subsequent `submit_qmd_chain_*` call 1-to-1).
    pub fn peek_next_compute_sem(&self) -> (u64, u32) {
        (
            self.compute_q.ended_address(),
            self.planned_compute_sem.wrapping_add(1),
        )
    }

    pub fn next_compute_sem(&mut self) -> (u64, u32) {
        self.planned_compute_sem = self.planned_compute_sem.wrapping_add(1);
        (self.compute_q.ended_address(), self.planned_compute_sem)
    }

    pub fn submit_qmd_chain_async(&mut self, first_qmd_va: u64) -> Result<u32, String> {
        let target = self.compute_q.next_number();
        let pb = launch(first_qmd_va, true);
        self.submit_compute_words(&pb)?;
        self.last_compute_sem = target;
        Ok(target)
    }

    /// Check exactly once. A late host poll must still accept a completed fence.
    pub fn poll_compute_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        if self.is_lost() {
            self.lost = true;
            return Err(format!("{label}: compute worker lost"));
        }
        match self.compute_q.has_ended(target) {
            Ok(true) => Ok(true),
            Ok(false) if cpu::now_nanos() < deadline => Ok(false),
            Ok(false) => {
                let (info, st) = self.read_error_words(0);
                self.lost = true;
                Self::log_recent_service_dmesg(label);
                Err(format!(
                    "{label}: compute timeout (target={target}, err={info}/{st:#x})"
                ))
            }
            Err(err) => {
                self.lost = true;
                Err(format!("{label}: compute queue error {err:?}"))
            }
        }
    }

    pub fn wait_compute_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        let mut last_pump = cpu::now_nanos();
        let deadline = last_pump.saturating_add(timeout_ms.saturating_mul(1_000_000));
        while !self.poll_compute_sem(target, deadline, label)? {
            let now = cpu::now_nanos();
            if now.saturating_sub(last_pump) >= 8_000_000 {
                crate::fb::pump_live_without_net();
                last_pump = now;
            }
            core::hint::spin_loop();
        }
        Ok(())
    }

    pub fn submit_qmd_chain_checked(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        label: &str,
    ) -> Result<(), String> {
        let actual = self.submit_qmd_chain_async(first_qmd_va)?;
        if actual != target {
            self.lost = true;
            return Err(format!(
                "{label}: compute fence mismatch (expected {target}, sent {actual})"
            ));
        }
        Ok(())
    }

    pub fn submit_qmd_chain_sync(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        self.submit_qmd_chain_checked(first_qmd_va, target, label)?;
        self.wait_compute_sem(target, timeout_ms, label)
    }

    pub fn launch_single_sync(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> Result<(), String> {
        let qmd_va = self.scratch_qmd.gpu_va();
        let cbuf_va = qmd_va + 256;
        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);

        let (sem_va, target) = self.next_compute_sem();
        let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        qmd.set_release0(sem_va, target);

        self.scratch_qmd.write_bytes(0, &qmd.bytes)?;
        self.scratch_qmd.write_bytes(256, &cbuf)?;
        self.scratch_qmd.flush(0, 768);
        let res = self.submit_qmd_chain_sync(qmd_va, target, 4_000, kern.name);
        if res.is_err() {
            kprintln!(
                "[nvgpu-card] launch_single fault context: kern={} prog_va={:#x} qmd_va={:#x} cbuf_va={:#x} sem_va={:#x} grid={} block={} card=({})",
                kern.name,
                prog_va,
                qmd_va,
                cbuf_va,
                sem_va,
                grid_x,
                block_x,
                self.debug_va_summary()
            );
        }
        res
    }

    /// Waits for all in-flight compute and copy work to finish at a batch boundary (used for
    /// normal pause and before returning VRAM slabs). Keeps channels and KV state alive.
    /// Propagates any queue loss or invalid fence error and marks `self.lost = true`.
    pub fn drain_idle(&mut self, timeout_ms: u64) -> Result<(), String> {
        if self.is_lost() {
            self.lost = true;
            return Err(String::from("compute worker lost"));
        }
        match self.compute_q.in_flight() {
            Ok(0) => {}
            Ok(_) => {
                self.wait_compute_sem(self.last_compute_sem, timeout_ms, "pause_compute_drain")?
            }
            Err(err) => {
                self.lost = true;
                return Err(format!("compute queue lost during drain: {err:?}"));
            }
        }
        match self.copy_q.in_flight() {
            Ok(0) => {}
            Ok(_) => self.wait_copy_sem(self.last_copy_sem, timeout_ms, "pause_copy_drain")?,
            Err(err) => {
                self.lost = true;
                return Err(format!("copy queue lost during drain: {err:?}"));
            }
        }
        Ok(())
    }

    /// Detaches all shared-memory handles immediately and starts non-blocking `CardClose`
    /// teardown so Core 0 never blocks waiting for worker reap after a lost worker.
    pub fn into_leave_job(mut self) -> SharedCardLeaveJob {
        let active_window = self.weights_window.take().map(|(_, w, _)| w);
        let pending_window = self.pending_window.take().map(|(w, _)| w);
        self.pending_vram_take = None;
        self.pending_sys_take = None;
        self.pending_give = None;
        self.vram_allocs.clear();
        self.sys_allocs.clear();
        drop(self.stage_buf);
        drop(self.scratch_qmd);
        drop(self.stage_mem);
        drop(self.code_mem);
        drop(self.local_mem);
        drop(self.compute_q);
        drop(self.copy_q);
        drop(self.open);
        gpu_bridge::card_leave_start();
        let window = active_window.or(pending_window);
        let timeout_ms = window.map_or(CARD_LEAVE_TIMEOUT_MS, |w| {
            CARD_LEAVE_TIMEOUT_MS.max(window_give_timeout_ms(w.bytes()))
        });
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        SharedCardLeaveJob {
            window,
            deadline_ns,
            done: false,
            leave_outcome: cranos_runtime::model_arena_reclaim::CardLeavePoll::Pending,
            quarantined: false,
        }
    }

    /// Tears down all allocations, drops every [`SharedMemory`] handle, and closes `CardLink`.
    /// Closes any active weights [`ReadWindow`] ONLY after `card_leave` finishes reaping the
    /// worker, quarantining the weights pages if the IOMMU fails to confirm removal.
    pub fn teardown(mut self) {
        let _ = self.drain_idle(500);
        let mut job = self.into_leave_job();
        let mut last_pump = cpu::now_nanos();
        while !job.poll() {
            let now = cpu::now_nanos();
            if now.saturating_sub(last_pump) >= 4_000_000 {
                crate::fb::pump_live_without_net();
                crate::input::poll_serial();
                last_pump = now;
            }
            crate::tools::tick_gpu_service_once();
            core::hint::spin_loop();
        }
    }
}

/// Exercises the full kernel <-> GPU-service <-> cranos_pfnmap <-> cranos_compute_worker
/// `CardOpen` / `CardTake(Card+Shared)` / `SharedMemory` cross-page RW / `CardGive` / `CardClose`
/// path on either software (`software-gpu-service.img`) or hardware GPU service.
pub fn run_card_link_smoke() -> Result<String, String> {
    if !gpu_bridge::is_card_service_ready() {
        return Err(String::from("GPU service not ready"));
    }
    let open = gpu_bridge::card_open(CARD_OPEN_TIMEOUT_MS)
        .map_err(|e| format!("card_open failed: {e:?}"))?;
    let software = open.software;
    let tokens = open.tokens;
    let open_va = open.address;

    let mut compute_q = CardQueue::new(open.memory.clone(), 0, open.address)
        .ok_or_else(|| String::from("CardQueue::new(0) failed"))?;
    // Verify queue submit & unsubmitted fence check work over real pinned service RAM.
    let first = compute_q.next_number();
    if compute_q.has_ended(first) != Ok(false) {
        drop(compute_q);
        drop(open);
        gpu_bridge::card_leave(2_000);
        return Err(String::from("unsubmitted fence reported ended"));
    }

    let vram = gpu_bridge::card_take(MemoryKind::Card, 64 * 1024, CARD_RPC_TIMEOUT_MS);
    let shared = gpu_bridge::card_take(MemoryKind::Shared, 64 * 1024, CARD_RPC_TIMEOUT_MS);
    let (vram, shared) = match (vram, shared) {
        (Ok(v), Ok(s)) => (v, s),
        (v, s) => {
            let msg = format!("card_take failed: vram={:?} shared={:?}", v.err(), s.err());
            drop(compute_q);
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(msg);
        }
    };
    let Some(shared_mem) = shared.shared.clone() else {
        drop(vram);
        drop(shared);
        drop(compute_q);
        drop(open);
        gpu_bridge::card_leave(2_000);
        return Err(String::from("shared CardMemory missing SharedMemory"));
    };

    // Exercise cross-page byte read/write through GpuSysBuf on real pinned Linux guest RAM.
    let buf = GpuSysBuf::from_shared(shared.address, shared_mem, 0, shared.bytes as usize);
    let mut pattern = [0u8; 53];
    for (i, slot) in pattern.iter_mut().enumerate() {
        *slot = (i as u8).wrapping_mul(13).wrapping_add(5);
    }
    let rw_res = (|| -> Result<(), String> {
        buf.write_bytes(4096 - 17, &pattern)?;
        let mut back = [0u8; 53];
        buf.read_bytes(4096 - 17, &mut back)?;
        if back != pattern {
            return Err(String::from("shared memory readback mismatch"));
        }
        buf.zero(4096 - 17, pattern.len())?;
        buf.read_bytes(4096 - 17, &mut back)?;
        if back.iter().any(|&b| b != 0) {
            return Err(String::from("shared memory zero verification failed"));
        }
        Ok(())
    })();

    let vram_id = vram.id;
    let shared_id = shared.id;
    let vram_va = vram.address;
    let shared_va = shared.address;
    let window_res = if software {
        match gpu_bridge::card_take(MemoryKind::Window, 4 << 20, window_timeout_ms(4 << 20)) {
            Ok(win) => {
                let win_id = win.id;
                let win_va = win.address;
                gpu_bridge::card_give(win_id, window_give_timeout_ms(4 << 20))
                    .map(|()| Some((win_id, win_va)))
                    .map_err(|e| format!("card_give(window) failed: {e:?}"))
            }
            Err(e) => Err(format!("card_take(window) failed: {e:?}")),
        }
    } else {
        Ok(None)
    };
    drop(buf);
    drop(shared);
    drop(vram);
    let give_shared = gpu_bridge::card_give(shared_id, CARD_RPC_TIMEOUT_MS);
    let give_vram = gpu_bridge::card_give(vram_id, CARD_RPC_TIMEOUT_MS);
    drop(compute_q);
    drop(open);
    gpu_bridge::card_leave(3_000);

    rw_res?;
    let win_info = window_res?;
    give_shared.map_err(|e| format!("card_give(shared) failed: {e:?}"))?;
    give_vram.map_err(|e| format!("card_give(vram) failed: {e:?}"))?;
    if gpu_bridge::is_card_link_open() {
        return Err(String::from("card link still open after card_leave"));
    }
    if let Some((id, va)) = win_info {
        Ok(format!(
            "software={software} tokens={:#x}/{:#x} open_va={:#x} vram={vram_id}@{vram_va:#x} shared={shared_id}@{shared_va:#x} window={id}@{va:#x}",
            tokens[0], tokens[1], open_va
        ))
    } else {
        Ok(format!(
            "software={software} tokens={:#x}/{:#x} open_va={:#x} vram={vram_id}@{vram_va:#x} shared={shared_id}@{shared_va:#x}",
            tokens[0], tokens[1], open_va
        ))
    }
}
