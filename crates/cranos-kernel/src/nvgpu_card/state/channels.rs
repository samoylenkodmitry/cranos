use alloc::format;
use alloc::string::String;

use cranos_runtime::card_queue::{SLOTS, head};

use crate::cpu;
use crate::nvgpu::wr32_pub;

use super::types::SharedCardState;

const NV_USERMODE_DOORBELL: u32 = 0x00BB_0090;
const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;
const LMEM_PER_TPC: u64 = 0x12_0000;

impl SharedCardState {
    pub(in super::super) fn submit_channel_inits(&mut self) -> Result<(u32, u32), String> {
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

    pub(in super::super) fn submit_compute_words(&mut self, words: &[u32]) -> Result<(), String> {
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

    pub(in super::super) fn submit_copy_words(&mut self, words: &[u32]) -> Result<(), String> {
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
}
