use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_kernels::NvKernelBlob;
use alloc::string::String;

use super::super::mmu::{NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, NVC5C0_SEND_PCAS_A, nvm_hdr};
use super::super::qmd::{QmdV203, init_cbuf0_header};
use super::super::state::{ComputeBackend, ComputeState};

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
}
