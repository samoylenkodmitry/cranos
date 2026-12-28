use crate::nvgpu::{self, flush_dma_pub};
use crate::nvgpu_kernels::NvKernelBlob;
use crate::{cpu, kprintln};
use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::{AtomicU64, Ordering, fence};
use cranos_runtime::gpu_vas::GpuVasId;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecDebugVaSummary, write_nvexec_compute_timeout_err_into,
    write_nvexec_debug_va_summary_into, write_nvexec_fence_busy_err_into,
};
use cranos_runtime::ring3_services::{NVGPU_MAX_BOUNDED_QMD_CHAIN, validate_nvgpu_qmd_chain_bound};

use super::mmu::{
    CMD_PERF_BOOST, CMD_PERF_GET_CURRENT_PSTATE, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI,
    NVC5C0_SEND_PCAS_A, PERF_BOOST_DURATION_SECS, PERF_BOOST_FLAGS_CLEAR, PERF_BOOST_FLAGS_MAX,
    PERF_BOOST_REFRESH_NS, USER_ROOT, nvm_hdr, rd32_le, wr32_le,
};
use super::qmd::{QmdV203, init_cbuf0_header};
use super::state::{ComputeBackend, ComputeState, with_vas_manager};

static BOUNDED_MODEL_CHUNKS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static BOUNDED_MODEL_CHUNKS_REJECTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bounded_chunk_stats() -> (u64, u64) {
    (
        BOUNDED_MODEL_CHUNKS_SUBMITTED.load(Ordering::Relaxed),
        BOUNDED_MODEL_CHUNKS_REJECTED.load(Ordering::Relaxed),
    )
}

impl ComputeState {
    /// Launches a single compute kernel synchronously using the reusable scratch QMD slot.
    pub fn launch_single_sync(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> Result<(), String> {
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => {
                return s.launch_single_sync(kern, prog_va, grid_x, block_x, params);
            }
            ComputeBackend::Native(n) => n,
        };
        let qmd_va = n.scratch_qmd_va;
        let cbuf_va = qmd_va + 256;
        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);

        n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
        let target = n.compute_ch.sem_seq;
        let mut qmd_bytes = [0u8; 256];
        if n.classes.qmd_major >= 3 {
            let desc = cranos_nv::GpuLaunchDesc {
                kernel: kern,
                prog_va,
                cbuf0_va: cbuf_va,
                grid: [grid_x, 1, 1],
                block: [block_x, 1, 1],
            };
            crate::gpu_hal::fill_qmd_v03_00_with_release(
                n.arch,
                &desc,
                n.compute_ch.sem_va,
                target,
                &mut qmd_bytes,
            )?;
        } else {
            let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
            qmd.set_release0(n.compute_ch.sem_va, target);
            qmd_bytes.copy_from_slice(&qmd.bytes);
        }

        unsafe {
            core::ptr::copy_nonoverlapping(qmd_bytes.as_ptr(), n.scratch_qmd_pa as *mut u8, 256);
            core::ptr::copy_nonoverlapping(cbuf.as_ptr(), (n.scratch_qmd_pa + 256) as *mut u8, 512);
        }
        flush_dma_pub(n.scratch_qmd_pa, 768);

        let pcas_sig = n.classes.pcas_signaling_method();
        let pb = [
            nvm_hdr(1, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
            0x1011,
            nvm_hdr(1, NVC5C0_SEND_PCAS_A, 1),
            (qmd_va >> 8) as u32,
            nvm_hdr(1, pcas_sig, 1),
            0x3,
        ];
        n.compute_ch.submit(n.bar0, &pb);
        n.compute_ch.wait_sem(n.bar0, target, 4000, kern.name)
    }

    /// Returns the GPU VA of the compute channel's completion semaphore without advancing any sequence.
    pub fn compute_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.compute_ch.sem_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    /// Peeks the next compute completion semaphore payload without advancing the sequence.
    pub fn peek_next_compute_sem(&self) -> (u64, u32) {
        match &self.backend {
            ComputeBackend::Native(n) => {
                (n.compute_ch.sem_va, n.compute_ch.sem_seq.wrapping_add(1))
            }
            ComputeBackend::Shared(s) => s.peek_next_compute_sem(),
        }
    }

    /// Reserves the next compute completion semaphore payload for a pre-built dependent QMD chain.
    pub fn next_compute_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
                (n.compute_ch.sem_va, n.compute_ch.sem_seq)
            }
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    /// Submits a QMD chain asynchronously while verifying shared-card sequence parity with `target`.
    pub fn submit_qmd_chain_checked(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => self.submit_qmd_chain_async(first_qmd_va),
            ComputeBackend::Shared(s) => s.submit_qmd_chain_checked(first_qmd_va, target, label),
        }
    }

    /// Non-blocking single poll of a compute completion semaphore against `deadline`.
    pub fn poll_compute_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.compute_ch.sem_sys_pa as *const u32) };
                if cur.wrapping_sub(target) < 0x8000_0000 {
                    return Ok(true);
                }
                if cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                n.compute_ch.wait_sem(n.bar0, target, 0, label)?;
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.poll_compute_sem(target, deadline, label),
        }
    }

    pub fn submit_qmd_chain_async(&mut self, first_qmd_va: u64) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let pcas_sig = n.classes.pcas_signaling_method();
                let pb = [
                    nvm_hdr(1, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1),
                    0x1011,
                    nvm_hdr(1, NVC5C0_SEND_PCAS_A, 1),
                    (first_qmd_va >> 8) as u32,
                    nvm_hdr(1, pcas_sig, 1),
                    0x3,
                ];
                n.compute_ch.submit(n.bar0, &pb);
                Ok(())
            }
            ComputeBackend::Shared(s) => {
                let _ = s.submit_qmd_chain_async(first_qmd_va)?;
                Ok(())
            }
        }
    }

    /// Both dense tails must release to the same dedicated word. Shared
    /// compute already has a private queue per model.
    pub fn model_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.model_fence.gpu_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    pub fn peek_next_model_sem(&self) -> (u64, u32) {
        match &self.backend {
            ComputeBackend::Native(n) => n.model_fence.next(),
            ComputeBackend::Shared(s) => s.peek_next_compute_sem(),
        }
    }

    pub fn next_model_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.model_fence.next(),
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    /// The caller has already patched the final QMD with this target.
    pub fn submit_model_chain(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<(), String> {
        if validate_nvgpu_qmd_chain_bound(first_qmd_va, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN).is_err() {
            BOUNDED_MODEL_CHUNKS_REJECTED.fetch_add(1, Ordering::Relaxed);
            return Err(String::from(
                "rejected unaligned or unbounded GPU model QMD submission",
            ));
        }
        BOUNDED_MODEL_CHUNKS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if !n.model_fence.arm(target, deadline) {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_fence_busy_err_into(label, &mut msg);
                    return Err(msg);
                }
                self.submit_qmd_chain_async(first_qmd_va)
            }
            ComputeBackend::Shared(s) => s.submit_qmd_chain_checked(first_qmd_va, target, label),
        }
    }

    pub fn poll_model_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.model_fence.complete(target, |pa| {
                    // SAFETY: the channel owns the mapped semaphore page for its lifetime.
                    let value = unsafe { read_volatile(pa as *const u32) };
                    fence(Ordering::Acquire);
                    value
                }) {
                    return Ok(true);
                }
                if cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                let mut msg = String::with_capacity(label.len() + 48);
                write_nvexec_compute_timeout_err_into(label, target, &mut msg);
                Err(msg)
            }
            ComputeBackend::Shared(s) => s.poll_compute_sem(target, deadline, label),
        }
    }

    pub fn wait_compute_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.compute_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_compute_sem(target, timeout_ms, label),
        }
    }

    pub fn submit_qmd_chain_sync(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(_) => {
                self.submit_qmd_chain_async(first_qmd_va)?;
                self.wait_compute_sem(target, timeout_ms, label)
            }
            ComputeBackend::Shared(s) => {
                s.submit_qmd_chain_sync(first_qmd_va, target, timeout_ms, label)
            }
        }
    }

    pub fn debug_va_summary(&self) -> String {
        match &self.backend {
            ComputeBackend::Native(n) => {
                let s = with_vas_manager(|mgr| mgr.summary());
                let mut out = String::with_capacity(112);
                write_nvexec_debug_va_summary_into(
                    NvexecDebugVaSummary {
                        root_pdb: n.mmu.root.vram_paddr,
                        vas_id_raw: n.vas_id.map(GpuVasId::raw),
                        active_vases: s.active_vases,
                        total_active_mappings: s.total_active_mappings,
                        pending_tlb_tickets: s.pending_tlb_tickets,
                    },
                    &mut out,
                );
                out
            }
            ComputeBackend::Shared(s) => s.debug_va_summary(),
        }
    }

    pub fn set_perf_boost(&mut self, active: bool) {
        let ComputeBackend::Native(n) = &mut self.backend else {
            return;
        };
        let now = cpu::now_nanos();
        if active {
            if n.boost_active && now.saturating_sub(n.boost_refresh_ns) < PERF_BOOST_REFRESH_NS {
                return;
            }
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_MAX);
            wr32_le(&mut boost_p, 4, PERF_BOOST_DURATION_SECS);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST set failed: {}", e);
                return;
            }
            n.boost_active = true;
            n.boost_refresh_ns = now;
        } else if n.boost_active {
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_CLEAR);
            wr32_le(&mut boost_p, 4, 0);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST clear failed: {}", e);
            }
            n.boost_active = false;
            n.boost_refresh_ns = 0;
        }
    }

    pub fn query_pstate(&self) -> u32 {
        let Ok(n) = self.native() else {
            return 0xFFFF_FFFF;
        };
        let req = [0u8; 4];
        match nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_GET_CURRENT_PSTATE, &req) {
            Ok(r) if r.len() >= 4 => rd32_le(&r, 0),
            _ => 0xFFFF_FFFF,
        }
    }
}
