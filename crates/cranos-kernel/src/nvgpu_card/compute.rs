use alloc::format;
use alloc::string::String;

use cranos_runtime::card_queue::launch;

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::{QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::NvKernelBlob;

use super::state::SharedCardState;

impl SharedCardState {
    pub fn compute_sem_va(&self) -> u64 {
        self.compute_q.ended_address()
    }

    /// Peeks the next sequential compute semaphore number without advancing the sequence.
    pub fn peek_next_compute_sem(&self) -> (u64, u32) {
        (
            self.compute_q.ended_address(),
            self.planned_compute_sem.wrapping_add(1),
        )
    }

    /// Reserves the next sequential compute semaphore number (matching each subsequent
    /// `submit_qmd_chain_*` call 1-to-1).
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
}
