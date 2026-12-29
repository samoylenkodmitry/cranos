use alloc::string::String;

use cranos_runtime::vram_layout::{C5B5_MAX_COPY_CHUNK, push_c5b5_copy_cmd, push_c5b5_sem_release};

use super::super::state::{ComputeBackend, ComputeState};

impl ComputeState {
    pub fn dma_copy_sync(&mut self, dst_va: u64, src_va: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_sync(dst_va, src_va, len),
            ComputeBackend::Native(n) => n,
        };
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        let mut pb = [0u32; 64];
        let mut pb_len = 0usize;
        let mut chunk_copies = 0usize;
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
            let pushed = push_c5b5_copy_cmd(
                &mut pb,
                &mut pb_len,
                dst_va + off as u64,
                src_va + off as u64,
                chunk as u32,
            );
            debug_assert!(pushed);
            chunk_copies += 1;
            off += chunk;
            if chunk_copies == 6 && off < len {
                n.copy_ch.submit(n.bar0, &pb[..pb_len]);
                pb_len = 0;
                chunk_copies = 0;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut pb, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);

        n.copy_ch.submit(n.bar0, &pb[..pb_len]);
        n.copy_ch.wait_sem(n.bar0, target, 4000, "dma_copy")
    }

    /// Queues one or more `(dst_va, src_va, len)` copies on `TURING_DMA_COPY_A (0xC5B5)`
    /// asynchronously (auto-chunked to fit pushbuffer slots) with zero steady-state allocations.
    pub fn dma_copy_batch_async(&mut self, copies: &[(u64, u64, usize)]) -> Result<u32, String> {
        let n = match &mut self.backend {
            ComputeBackend::Shared(s) => return s.dma_copy_batch_async(copies),
            ComputeBackend::Native(n) => n,
        };
        const MAX_PER_SUB: usize = 100; // 100 * 9 + 6 = 906 <= 1024 dwords
        const PB_CAP: usize = MAX_PER_SUB * 9 + 6;
        n.copy_ch.sem_seq = n.copy_ch.sem_seq.wrapping_add(1);
        let target = n.copy_ch.sem_seq;
        let sem_va = n.copy_ch.sem_va;
        if n.copy_pb_scratch.len() < PB_CAP {
            n.copy_pb_scratch.resize(PB_CAP, 0);
        }
        let mut pb_len = 0usize;
        let mut batch_copies = 0usize;
        for &(dst_va, src_va, len) in copies {
            let mut off = 0usize;
            while off < len {
                if batch_copies == MAX_PER_SUB {
                    n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
                    pb_len = 0;
                    batch_copies = 0;
                }
                let chunk = (len - off).min(C5B5_MAX_COPY_CHUNK);
                let pushed = push_c5b5_copy_cmd(
                    &mut n.copy_pb_scratch,
                    &mut pb_len,
                    dst_va + off as u64,
                    src_va + off as u64,
                    chunk as u32,
                );
                debug_assert!(pushed);
                batch_copies += 1;
                off += chunk;
            }
        }
        let sem_ok = push_c5b5_sem_release(&mut n.copy_pb_scratch, &mut pb_len, sem_va, target);
        debug_assert!(sem_ok);
        n.copy_ch.submit(n.bar0, &n.copy_pb_scratch[..pb_len]);
        Ok(target)
    }
}
