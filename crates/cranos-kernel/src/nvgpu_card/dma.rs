use alloc::format;
use alloc::string::String;

use cranos_runtime::vram_layout::{
    C5B5_MAX_COPY_CHUNK, VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES, fill_vram_seed_copies,
    push_c5b5_copy_cmd, push_c5b5_sem_release,
};

use crate::cpu;
use crate::gpu_bridge;

use super::state::{STAGE_USABLE_BYTES, SharedCardState};

impl SharedCardState {
    pub fn replicate_vram_seed_sync(
        &mut self,
        dst_va: u64,
        seed_va: u64,
        seed_len: usize,
        len: usize,
    ) -> Result<(), String> {
        if len == 0 || seed_len == 0 {
            return Ok(());
        }
        let mut copies = [(0u64, 0u64, 0usize); VRAM_ZERO_BATCH_COPIES];
        let mut off = 0usize;
        while off < len {
            let (count, advanced) = fill_vram_seed_copies(
                dst_va + off as u64,
                seed_va,
                seed_len,
                len - off,
                &mut copies,
            );
            if count == 0 {
                break;
            }
            let target = self.dma_copy_batch_async(&copies[..count])?;
            self.wait_copy_sem(target, 4_000, "shared_vram_zero_seed")?;
            off += advanced;
        }
        Ok(())
    }

    pub fn zero_vram_range(&mut self, dst_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let seed_len = len.min(VRAM_ZERO_SEED_BYTES).min(STAGE_USABLE_BYTES);
        self.stage_buf.zero(0, seed_len)?;
        self.stage_buf.flush(0, seed_len);
        self.dma_copy_sync(dst_va, self.stage_buf.gpu_va(), seed_len)?;
        if len > seed_len {
            self.replicate_vram_seed_sync(
                dst_va + seed_len as u64,
                dst_va,
                seed_len,
                len - seed_len,
            )?;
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
}
