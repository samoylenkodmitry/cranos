use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::card_link::{CardMemory, OpenCard, error_at, window_give_timeout_ms};
use cranos_runtime::card_queue::{CardQueue, SLOTS, head};
use cranos_runtime::iommu_domain::ReadWindow;
use cranos_runtime::nvgpu_host_hotpath::{CardVaSummary, write_card_va_summary_into};

use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;
use crate::nvgpu::wr32_pub;
use crate::nvgpu_exec::LoadedKernels;
use crate::nvgpu_kernels::{self, NvKernelBlob};

use super::leave::SharedCardLeaveJob;
use super::sys_buf::GpuSysBuf;

pub(super) const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
pub(super) const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
pub(super) const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;
pub(super) const LMEM_BYTES: u64 = 32 << 20;
pub(super) const LMEM_PER_TPC: u64 = 0x12_0000;
pub(super) const CODE_BYTES: u64 = 8 << 20;
pub(super) const STAGE_TOTAL_BYTES: u64 = 4 << 20;
pub(super) const SCRATCH_QMD_OFF: usize = (STAGE_TOTAL_BYTES as usize) - 0x1000;
pub(super) const STAGE_USABLE_BYTES: usize = SCRATCH_QMD_OFF;
pub(super) const CARD_OPEN_TIMEOUT_MS: u64 = 2_500;
pub(super) const CARD_RPC_TIMEOUT_MS: u64 = 2_000;
pub(super) const CARD_LEAVE_TIMEOUT_MS: u64 = 5_000;

pub(super) static SHARED_CARD_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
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

pub(super) enum PendingGive {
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

pub(super) fn pump_wait_tick(last_pump: &mut u64) {
    let now = cpu::now_nanos();
    if now.saturating_sub(*last_pump) >= 4_000_000 {
        crate::fb::pump_live_without_net();
        crate::input::poll_serial();
        *last_pump = now;
    }
    crate::tools::tick_gpu_service_once();
    core::hint::spin_loop();
}

pub struct SharedCardState {
    pub(super) open: OpenCard,
    pub(super) bar0: u64,
    pub(super) compute_q: CardQueue,
    pub(super) copy_q: CardQueue,
    pub(super) local_mem: CardMemory,
    pub(super) code_mem: CardMemory,
    pub(super) code_cur: u64,
    pub(super) code_base_mark: u64,
    pub(super) stage_mem: CardMemory,
    pub(super) stage_buf: GpuSysBuf,
    pub(super) scratch_qmd: GpuSysBuf,
    pub(super) vram_allocs: Vec<CardMemory>,
    pub(super) vram_total_mib: u64,
    pub(super) vram_bytes_used: u64,
    pub(super) sys_allocs: Vec<CardMemory>,
    pub(super) weights_window: Option<(u32, ReadWindow, u64)>,
    pub(super) pending_window: Option<(ReadWindow, u64)>,
    pub(super) pending_vram_take: Option<u64>,
    pub(super) pending_sys_take: Option<(u64, u64)>,
    pub(super) pending_give: Option<PendingGive>,
    pub(super) last_copy_sem: u32,
    pub(super) last_compute_sem: u32,
    pub(super) planned_compute_sem: u32,
    pub kernels: LoadedKernels,
    pub(super) lost: bool,
}

impl SharedCardState {
    pub(super) fn submit_channel_inits(&mut self) -> Result<(u32, u32), String> {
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

    pub(super) fn upload_base_kernel_slot(&mut self, idx: usize) -> Result<(), String> {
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

    pub(super) fn read_error_words(&self, queue: usize) -> (u32, u32) {
        let mut w = [0u32; 4];
        if let Some(used) = self.open.memory.enter()
            && used.read(error_at(queue), &mut w)
        {
            return (w[2], w[3]);
        }
        (0, 0)
    }

    pub(super) fn log_recent_service_dmesg(label: &str) {
        let lines = gpu_bridge::recent_service_serial_lines();
        let skip = lines.len().saturating_sub(8);
        for line in &lines[skip..] {
            kprintln!("[nvgpu-card] {label} svc_dmesg: {line}");
        }
    }

    pub(super) fn submit_compute_words(&mut self, words: &[u32]) -> Result<(), String> {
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

    pub(super) fn submit_copy_words(&mut self, words: &[u32]) -> Result<(), String> {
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
        SharedCardLeaveJob::new_with_window(window, deadline_ns)
    }

    /// Tears down all allocations, drops every [`cranos_runtime::card_queue::SharedMemory`] handle,
    /// and closes `CardLink`. Closes any active weights [`ReadWindow`] ONLY after `card_leave`
    /// finishes reaping the worker, quarantining the weights pages if the IOMMU fails to confirm
    /// removal.
    pub fn teardown(mut self) {
        let _ = self.drain_idle(500);
        let mut job = self.into_leave_job();
        let mut last_pump = cpu::now_nanos();
        while !job.poll() {
            pump_wait_tick(&mut last_pump);
        }
    }
}
