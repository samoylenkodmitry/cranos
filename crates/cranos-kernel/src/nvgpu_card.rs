//! Shared-card compute backend over the GPU-service compute worker (`#415` point 117).
//!
//! Uses [`cranos_runtime::card_queue::CardQueue`] and [`crate::gpu_bridge`] so CranOS's local
//! LLM engine executes its precompiled `sm_75` Turing kernels alongside active Venus windows
//! with zero VM exits per launch/copy (direct `BAR0 + NV_USERMODE_DOORBELL` writes).
//!
//! All CPU accesses to GPU-service shared memory go through [`SharedMemory::enter`] so service
//! death or worker loss never touches freed pages.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_runtime::card_link::{CardError, CardMemory, MemoryKind, OpenCard, error_at};
use cranos_runtime::card_queue::{
    CardQueue, QUEUE_BYTES, SLOTS, SharedMemory, head, is_token, launch,
};
use cranos_runtime::iommu_domain::ReadWindow;

use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;
use crate::nvgpu::{flush_dma_pub, pci_gpu_bar0, wr32_pub};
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
const SHARED_VRAM_BUDGET_MIB: u64 = 5120;
const CARD_OPEN_TIMEOUT_MS: u64 = 1_500;
const CARD_RPC_TIMEOUT_MS: u64 = 1_000;
const CARD_WINDOW_TIMEOUT_MS: u64 = 4_000;
const CARD_LEAVE_TIMEOUT_MS: u64 = 1_500;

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
    Native { cpu_pa: u64 },
    Shared { mem: Arc<SharedMemory>, base_off: usize },
}

impl GpuSysBuf {
    pub fn from_native(gpu_va: u64, cpu_pa: u64, len: usize) -> Self {
        Self { gpu_va, len, backing: GpuSysBacking::Native { cpu_pa } }
    }

    pub fn from_shared(gpu_va: u64, mem: Arc<SharedMemory>, base_off: usize, len: usize) -> Self {
        Self { gpu_va, len, backing: GpuSysBacking::Shared { mem, base_off } }
    }

    #[inline]
    pub fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Returns a zero-copy sub-view within this buffer.
    pub fn slice(&self, off: usize, len: usize) -> Self {
        assert!(off.checked_add(len).is_some_and(|e| e <= self.len), "GpuSysBuf slice out of bounds");
        let backing = match &self.backing {
            GpuSysBacking::Native { cpu_pa } => GpuSysBacking::Native { cpu_pa: cpu_pa + off as u64 },
            GpuSysBacking::Shared { mem, base_off } => {
                GpuSysBacking::Shared { mem: mem.clone(), base_off: base_off + off }
            }
        };
        Self { gpu_va: self.gpu_va + off as u64, len, backing }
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
                let used = mem.enter().ok_or_else(|| String::from("shared card memory gone"))?;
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
                let used = mem.enter().ok_or_else(|| String::from("shared card memory gone"))?;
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
        let bytes = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u8, core::mem::size_of_val(src)) };
        self.write_bytes(off, bytes)
    }

    pub fn read_f32_slice(&self, off: usize, dst: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, core::mem::size_of_val(dst))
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
                let used = mem.enter().ok_or_else(|| String::from("shared card memory gone"))?;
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

/// Set when the active GPU service reported software-only or unsupported compute worker so
/// `reconcile_compute` does not retry on every token step. Cleared when service restarts.
static SHARED_CARD_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
/// Normal batch-boundary pause flag (stops new submissions while preserving channel & KV state).
static COMPUTE_PAUSED: AtomicBool = AtomicBool::new(false);

pub fn is_shared_card_unsupported() -> bool {
    SHARED_CARD_UNSUPPORTED.load(Ordering::Acquire)
}

pub fn mark_shared_card_unsupported() {
    SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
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
    vram_bytes_used: u64,
    sys_allocs: Vec<CardMemory>,
    weights_window: Option<(u32, ReadWindow, u64)>,
    last_copy_sem: u32,
    last_compute_sem: u32,
    planned_compute_sem: u32,
    pub kernels: LoadedKernels,
    lost: bool,
}

impl SharedCardState {
    /// Opens a hardware compute-worker session through the active GPU service, initializes
    /// `0xC5C0` compute + `0xC5B5` copy channels, and uploads all precompiled `sm_75` kernels.
    pub fn open_hardware() -> Result<Self, String> {
        if !gpu_bridge::is_card_service_ready() {
            return Err(String::from("GPU service not ready for shared compute"));
        }
        let bar0 = pci_gpu_bar0().ok_or_else(|| {
            SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            String::from("no Turing BAR0 present for shared compute")
        })?;
        let open = match gpu_bridge::card_open(CARD_OPEN_TIMEOUT_MS) {
            Ok(card) => card,
            Err(CardError::Unsupported) => {
                SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
                return Err(String::from("GPU service does not support compute worker"));
            }
            Err(err) => return Err(format!("card_open failed: {err:?}")),
        };
        if open.software {
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            SHARED_CARD_UNSUPPORTED.store(true, Ordering::Release);
            return Err(String::from("GPU service compute worker is software-only"));
        }
        if !is_token(open.tokens[0]) || !is_token(open.tokens[1]) {
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(String::from("compute worker returned invalid doorbell tokens"));
        }

        let Some(compute_q) = CardQueue::new(open.memory.clone(), 0, open.address) else {
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(String::from("invalid compute CardQueue bounds"));
        };
        let Some(copy_q) =
            CardQueue::new(open.memory.clone(), QUEUE_BYTES, open.address + QUEUE_BYTES as u64)
        else {
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(String::from("invalid copy CardQueue bounds"));
        };

        let local_mem = match gpu_bridge::card_take(MemoryKind::Card, LMEM_BYTES, CARD_RPC_TIMEOUT_MS) {
            Ok(m) => m,
            Err(err) => {
                drop(compute_q);
                drop(copy_q);
                drop(open);
                gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
                return Err(format!("card_take local memory failed: {err:?}"));
            }
        };
        let code_mem = match gpu_bridge::card_take(MemoryKind::Card, CODE_BYTES, CARD_RPC_TIMEOUT_MS) {
            Ok(m) => m,
            Err(err) => {
                drop(compute_q);
                drop(copy_q);
                drop(open);
                gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
                return Err(format!("card_take code memory failed: {err:?}"));
            }
        };
        let stage_mem = match gpu_bridge::card_take(MemoryKind::Shared, STAGE_TOTAL_BYTES, CARD_RPC_TIMEOUT_MS) {
            Ok(m) => m,
            Err(err) => {
                drop(compute_q);
                drop(copy_q);
                drop(open);
                gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
                return Err(format!("card_take staging memory failed: {err:?}"));
            }
        };
        let Some(stage_shared) = stage_mem.shared.clone() else {
            drop(compute_q);
            drop(copy_q);
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(String::from("staging allocation missing shared memory"));
        };

        let stage_buf = GpuSysBuf::from_shared(stage_mem.address, stage_shared.clone(), 0, STAGE_USABLE_BYTES);
        let scratch_qmd = GpuSysBuf::from_shared(
            stage_mem.address + SCRATCH_QMD_OFF as u64,
            stage_shared,
            SCRATCH_QMD_OFF,
            0x1000,
        );

        let dummy_kernels = LoadedKernels {
            vec_add: 0, bw_read: 0, repack_q8_0: 0, embed_q8_0_f32: 0, rms_norm_quant_q8_0: 0,
            quant_f32_to_q8_0: 0, swiglu_quant_q8_0: 0, matvec_q8_0_dp4a: 0,
            rope_kv_store_f16: 0, gqa_attn_f16_hd128: 0, argmax_f32: 0,
            ui_aurora_1080p: 0, ui_composite_rect: 0, ui_frost_box_h: 0,
            ui_frost_box_v_masked: 0, ui_glass_blur_h: 0, ui_glass_blur_v_tint: 0,
        };
        let mut st = Self {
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
            vram_bytes_used: LMEM_BYTES + CODE_BYTES,
            sys_allocs: Vec::new(),
            weights_window: None,
            last_copy_sem: 0,
            last_compute_sem: 0,
            planned_compute_sem: 0,
            kernels: dummy_kernels,
            lost: false,
        };

        if let Err(err) = st.init_channels_and_kernels() {
            st.teardown();
            return Err(err);
        }
        SHARED_CARD_UNSUPPORTED.store(false, Ordering::Release);
        kprintln!(
            "[nvgpu-card] shared Turing compute ready (tokens={:#x}/{:#x}, va={:#x}, stage={}KiB)",
            st.open.tokens[0],
            st.open.tokens[1],
            st.open.address,
            STAGE_USABLE_BYTES >> 10
        );
        Ok(st)
    }

    fn init_channels_and_kernels(&mut self) -> Result<(), String> {
        // Initialize Turing 0xC5C0 compute subchannel 1 and verify host semaphore release.
        let c_sem = self.compute_q.ended_address();
        let c_target = self.compute_q.next_number();
        let lmem_va = self.local_mem.address;
        let init_comp = [
            head(1, 0x0000, 1), 0xC5C0,
            head(1, 0x07B0, 2), (LOCAL_MEM_WINDOW >> 32) as u32, LOCAL_MEM_WINDOW as u32,
            head(1, 0x02A0, 2), (SHARED_MEM_WINDOW >> 32) as u32, SHARED_MEM_WINDOW as u32,
            head(1, 0x0310, 1), 0x0705,
            head(1, 0x0790, 2), (lmem_va >> 32) as u32, lmem_va as u32,
            head(1, 0x02E4, 3), (LMEM_PER_TPC >> 32) as u32, LMEM_PER_TPC as u32, 0xFF,
            head(0, 0x005C, 5), c_sem as u32, (c_sem >> 32) as u32, c_target, 0, 0x0110_0001,
        ];
        self.submit_compute_words(&init_comp)?;
        self.last_compute_sem = c_target;
        self.planned_compute_sem = c_target;
        self.wait_compute_sem(c_target, 3_000, "shared_compute_init")?;

        // Initialize Turing 0xC5B5 copy subchannel 4 and verify semaphore release.
        let d_sem = self.copy_q.ended_address();
        let d_target = self.copy_q.next_number();
        let init_copy = [
            head(4, 0x0000, 1), 0xC5B5,
            head(4, 0x0240, 3), (d_sem >> 32) as u32, d_sem as u32, d_target,
            head(4, 0x0300, 1), (1 << 2) | (1 << 3),
        ];
        self.submit_copy_words(&init_copy)?;
        self.last_copy_sem = d_target;
        self.wait_copy_sem(d_target, 3_000, "shared_copy_init")?;

        // Zero the full code region once so every kernel automatically has 16 KiB trailing guard zeros.
        let code_va = self.code_mem.address;
        let code_sz = self.code_mem.bytes as usize;
        self.zero_vram_range(code_va, code_sz)?;

        self.kernels = LoadedKernels {
            vec_add: self.upload_kernel_blob(&nvgpu_kernels::K_VEC_ADD)?,
            bw_read: self.upload_kernel_blob(&nvgpu_kernels::K_BW_READ)?,
            repack_q8_0: self.upload_kernel_blob(&nvgpu_kernels::K_REPACK_Q8_0)?,
            embed_q8_0_f32: self.upload_kernel_blob(&nvgpu_kernels::K_EMBED_Q8_0_F32)?,
            rms_norm_quant_q8_0: self.upload_kernel_blob(&nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0)?,
            quant_f32_to_q8_0: self.upload_kernel_blob(&nvgpu_kernels::K_QUANT_F32_TO_Q8_0)?,
            swiglu_quant_q8_0: self.upload_kernel_blob(&nvgpu_kernels::K_SWIGLU_QUANT_Q8_0)?,
            matvec_q8_0_dp4a: self.upload_kernel_blob(&nvgpu_kernels::K_MATVEC_Q8_0_DP4A)?,
            rope_kv_store_f16: self.upload_kernel_blob(&nvgpu_kernels::K_ROPE_KV_STORE_F16)?,
            gqa_attn_f16_hd128: self.upload_kernel_blob(&nvgpu_kernels::K_GQA_ATTN_F16_HD128)?,
            argmax_f32: self.upload_kernel_blob(&nvgpu_kernels::K_ARGMAX_F32)?,
            ui_aurora_1080p: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_AURORA_1080P)?,
            ui_composite_rect: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_COMPOSITE_RECT)?,
            ui_frost_box_h: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_H)?,
            ui_frost_box_v_masked: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED)?,
            ui_glass_blur_h: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_H)?,
            ui_glass_blur_v_tint: self.upload_kernel_blob(&crate::nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT)?,
        };
        self.code_base_mark = self.code_cur;
        Ok(())
    }

    #[inline]
    pub fn stage_bytes(&self) -> usize {
        STAGE_USABLE_BYTES
    }

    #[inline]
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
            match self.compute_q.submit(words, || wr32_pub(bar0, NV_USERMODE_DOORBELL, tok)) {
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
            match self.copy_q.submit(words, || wr32_pub(bar0, NV_USERMODE_DOORBELL, tok)) {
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
            return Err(format!("shared code VRAM exhausted uploading {}", blob.name));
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
        let mem = gpu_bridge::card_take(MemoryKind::Card, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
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

    pub fn alloc_vram_zeroed_mapped(&mut self, size: u64) -> Result<(u64, u64), String> {
        let (va, pa) = self.alloc_vram_mapped(size)?;
        self.zero_vram_range(va, size as usize)?;
        Ok((va, pa))
    }

    pub fn alloc_sys_buf(&mut self, size: u64) -> Result<GpuSysBuf, String> {
        let sz = ((size.max(1)) + 0xFFF) & !0xFFF;
        let mem = gpu_bridge::card_take(MemoryKind::Shared, sz, CARD_RPC_TIMEOUT_MS).map_err(|e| {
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
        self.vram_allocs.is_empty() && self.sys_allocs.is_empty() && self.weights_window.is_none()
    }

    /// Maps the 2 MiB-aligned weights-only [`ReadWindow`] through AMD-Vi (`IR=1, IW=0`) and
    /// NVIDIA RM (`dma_buf` `DMA_TO_DEVICE`) into a single contiguous read-only GPU VA range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if let Some((_, win, va)) = self.weights_window
            && win.hpa() == phys
            && win.bytes() == cap
        {
            return Ok(va);
        }
        self.close_weights_window()?;
        let expected = crate::mem::model_weights_window()
            .ok_or_else(|| String::from("no weights-only physical range available for ReadWindow"))?;
        if expected.hpa() != phys || expected.bytes() != cap {
            return Err(format!(
                "weights window mismatch: requested {phys:#x}+{cap:#x}, active {:#x}+{:#x}",
                expected.hpa(),
                expected.bytes()
            ));
        }
        crate::iommu::open_gpu_read_window(expected)?;
        let mem = match gpu_bridge::card_take(MemoryKind::Window, expected.bytes(), CARD_WINDOW_TIMEOUT_MS) {
            Ok(mem) => mem,
            Err(err) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                if err == CardError::Lost {
                    self.lost = true;
                }
                return Err(format!("shared weights window map failed: {err:?}"));
            }
        };
        let va = mem.address;
        self.weights_window = Some((mem.id, expected, va));
        Ok(va)
    }

    pub fn ensure_weights_window_closed(&mut self) -> Result<(), String> {
        self.close_weights_window()
    }

    fn close_weights_window(&mut self) -> Result<(), String> {
        let Some((id, window, _)) = self.weights_window else {
            return Ok(());
        };
        self.drain_idle(2_000)?;
        if let Err(err) = gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS) {
            self.lost = true;
            return Err(format!("shared weights window give failed: {err:?}"));
        }
        self.weights_window = None;
        if !crate::iommu::close_gpu_read_window() {
            crate::mem::quarantine_model_weights(window);
        }
        Ok(())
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

    pub fn reset_model_arena(&mut self) {
        if self.drain_idle(2_000).is_err() {
            // Do not call CardGive on un-drained memory; keep handles until teardown -> CardClose.
            return;
        }
        if self.close_weights_window().is_err() {
            return;
        }
        while let Some(id) = self.vram_allocs.last().map(|m| m.id) {
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                return;
            }
            if let Some(mem) = self.vram_allocs.pop() {
                self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
            }
        }
        while let Some(id) = self.sys_allocs.last().map(|m| m.id) {
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                return;
            }
            let _ = self.sys_allocs.pop();
        }
        self.code_cur = self.code_base_mark;
        self.planned_compute_sem = self.last_compute_sem;
    }

    pub fn vram_used_mib(&self) -> u64 {
        self.vram_bytes_used >> 20
    }

    pub fn vram_free_mib(&self) -> u64 {
        SHARED_VRAM_BUDGET_MIB.saturating_sub(self.vram_used_mib())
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
    /// per `CardQueue::submit` (`SLOT_WORDS = 64`), returning the final semaphore target.
    pub fn dma_copy_batch_async(&mut self, copies: &[(u64, u64, usize)]) -> Result<u32, String> {
        // Flatten any >1 GiB segment and pack up to 6 copies (54 words) + 6 semaphore words = 60 <= 64.
        let mut segs: Vec<(u64, u64, u32)> = Vec::with_capacity(copies.len());
        for &(dst, src, len) in copies {
            let mut off = 0usize;
            while off < len {
                let chunk = (len - off).min(1 << 30);
                segs.push((dst + off as u64, src + off as u64, chunk as u32));
                off += chunk;
            }
        }
        let sem_va = self.copy_q.ended_address();
        if segs.is_empty() {
            let target = self.copy_q.next_number();
            let pb = [
                head(4, 0x0240, 3), (sem_va >> 32) as u32, sem_va as u32, target,
                head(4, 0x0300, 1), (1 << 2) | (1 << 3),
            ];
            self.submit_copy_words(&pb)?;
            self.last_copy_sem = target;
            return Ok(target);
        }
        let mut last_target = self.last_copy_sem;
        for chunk in segs.chunks(6) {
            let target = self.copy_q.next_number();
            let mut pb = Vec::with_capacity(chunk.len() * 9 + 6);
            for &(dst, src, bytes) in chunk {
                pb.push(head(4, 0x0400, 4));
                pb.push((src >> 32) as u32);
                pb.push(src as u32);
                pb.push((dst >> 32) as u32);
                pb.push(dst as u32);
                pb.push(head(4, 0x0418, 1));
                pb.push(bytes);
                pb.push(head(4, 0x0300, 1));
                pb.push(2 | (1 << 2) | (1 << 7) | (1 << 8));
            }
            pb.push(head(4, 0x0240, 3));
            pb.push((sem_va >> 32) as u32);
            pb.push(sem_va as u32);
            pb.push(target);
            pb.push(head(4, 0x0300, 1));
            pb.push((1 << 2) | (1 << 3));
            self.submit_copy_words(&pb)?;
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

    pub fn wait_copy_sem(&mut self, target: u32, timeout_ms: u64, label: &str) -> Result<(), String> {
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
                        return Err(format!("{label}: copy timeout (target={target}, err={info}/{st:#x})"));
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

    pub fn wait_compute_sem(&mut self, target: u32, timeout_ms: u64, label: &str) -> Result<(), String> {
        let now0 = cpu::now_nanos();
        let deadline = now0.saturating_add(timeout_ms.saturating_mul(1_000_000));
        let mut last_pump = now0;
        loop {
            match self.compute_q.has_ended(target) {
                Ok(true) => return Ok(()),
                Ok(false) => {
                    if gpu_bridge::card_is_lost() {
                        self.lost = true;
                        return Err(format!("{label}: compute worker lost"));
                    }
                    let now = cpu::now_nanos();
                    if now >= deadline {
                        let (info, st) = self.read_error_words(0);
                        self.lost = true;
                        return Err(format!("{label}: compute timeout (target={target}, err={info}/{st:#x})"));
                    }
                    if now.saturating_sub(last_pump) >= 8_000_000 {
                        crate::fb::pump_live_without_net();
                        last_pump = now;
                    }
                    core::hint::spin_loop();
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("{label}: compute queue error {err:?}"));
                }
            }
        }
    }

    pub fn submit_qmd_chain_sync(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        let actual = self.submit_qmd_chain_async(first_qmd_va)?;
        if actual != target {
            self.lost = true;
            return Err(format!("{label}: compute fence mismatch (expected {target}, sent {actual})"));
        }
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
        self.submit_qmd_chain_sync(qmd_va, target, 4_000, kern.name)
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
            Ok(_) => self.wait_compute_sem(self.last_compute_sem, timeout_ms, "pause_compute_drain")?,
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

    /// Tears down all allocations, drops every [`SharedMemory`] handle, and closes `CardLink`.
    /// Closes any active weights [`ReadWindow`] ONLY after `card_leave` finishes reaping the
    /// worker, quarantining the weights pages if the IOMMU fails to confirm removal.
    pub fn teardown(mut self) {
        let _ = self.drain_idle(500);
        let active_window = self.weights_window.take();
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
        gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
        if let Some((_, window, _)) = active_window
            && !crate::iommu::close_gpu_read_window()
        {
            crate::mem::quarantine_model_weights(window);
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
    let pattern: Vec<u8> = (0..53u8).map(|i| i.wrapping_mul(13).wrapping_add(5)).collect();
    let rw_res = (|| -> Result<(), String> {
        buf.write_bytes(4096 - 17, &pattern)?;
        let mut back = alloc::vec![0u8; pattern.len()];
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
        match gpu_bridge::card_take(MemoryKind::Window, 4 << 20, CARD_WINDOW_TIMEOUT_MS) {
            Ok(win) => {
                let win_id = win.id;
                let win_va = win.address;
                gpu_bridge::card_give(win_id, CARD_RPC_TIMEOUT_MS)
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
    let win_text = match win_info {
        Some((id, va)) => format!(" window={id}@{va:#x}"),
        None => String::new(),
    };
    Ok(format!(
        "software={software} tokens={:#x}/{:#x} open_va={:#x} vram={vram_id}@{vram_va:#x} shared={shared_id}@{shared_va:#x}{win_text}",
        tokens[0], tokens[1], open_va
    ))
}
