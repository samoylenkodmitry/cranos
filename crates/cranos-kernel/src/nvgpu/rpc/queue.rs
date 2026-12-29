use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::vram_layout::encode_gsp_rpc_record;

use crate::cpu;

use super::super::mmio::{align_up_usize, flush_dma_range, wr32};
use super::super::types::{
    GSP_MSG_HDR_SIZE, GSP_MSG_MAX_PAGES, GSP_PAGE_SIZE, GSP_RPC_HDR_SIZE, NV_PGSP_QUEUE_HEAD0,
    NvGpuState, RPC_FN_CONTINUATION_RECORD,
};

impl NvGpuState {
    pub(super) fn cmdq_wptr(&self) -> u32 {
        unsafe { read_volatile((self.cmdq_phys + 16) as *const u32) }
    }

    fn set_cmdq_wptr(&self, v: u32) {
        unsafe { write_volatile((self.cmdq_phys + 16) as *mut u32, v) }
    }

    pub(super) fn cmdq_rptr(&self) -> u32 {
        // RX read pointer for host->GSP cmdq lives inside msgq page 0 at rxHdrOff (32).
        unsafe { read_volatile((self.msgq_phys + 32) as *const u32) }
    }

    pub(super) fn msgq_wptr(&self) -> u32 {
        unsafe { read_volatile((self.msgq_phys + 16) as *const u32) }
    }

    pub(super) fn msgq_rptr(&self) -> u32 {
        // RX read pointer for GSP->host msgq lives inside cmdq page 0 at rxHdrOff (32).
        unsafe { read_volatile((self.cmdq_phys + 32) as *const u32) }
    }

    fn set_msgq_rptr(&self, v: u32) {
        unsafe { write_volatile((self.cmdq_phys + 32) as *mut u32, v) }
    }

    fn send_rpc_record_parts(
        &mut self,
        func: u32,
        prefix: &[u8],
        body: &[u8],
    ) -> Result<(), String> {
        let total_len =
            encode_gsp_rpc_record(&mut self.rpc_tx_buf, self.cmdq_seq, func, prefix, body)
                .ok_or_else(|| {
                    format!(
                        "RPC record too large: payload={} bytes",
                        prefix.len() + body.len()
                    )
                })?;

        self.cmdq_seq = self.cmdq_seq.wrapping_add(1);

        let mut wptr = self.cmdq_wptr();
        let cnt = self.msgq_count;
        let mut src_off = 0usize;
        while src_off < total_len {
            let wait_start = cpu::now_nanos();
            let free = loop {
                let rptr = self.cmdq_rptr();
                let mut f = rptr + cnt - wptr - 1;
                if f >= cnt {
                    f -= cnt;
                }
                if f >= 1 {
                    break f;
                }
                if cpu::now_nanos().saturating_sub(wait_start) > 4_000_000_000 {
                    return Err(format!("cmdq full timeout (func={})", func));
                }
                cpu::busy_wait_us(10);
            };
            let step = free.min(cnt - wptr) as usize;
            let bytes = (total_len - src_off).min(step * GSP_PAGE_SIZE);
            let dst_phys =
                self.cmdq_phys + GSP_PAGE_SIZE as u64 + (wptr as u64) * GSP_PAGE_SIZE as u64;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.rpc_tx_buf.as_ptr().add(src_off),
                    dst_phys as *mut u8,
                    bytes,
                );
            }
            flush_dma_range(dst_phys, bytes);
            wptr = (wptr + (bytes / GSP_PAGE_SIZE) as u32) % cnt;
            src_off += bytes;
        }

        fence(Ordering::SeqCst);
        self.set_cmdq_wptr(wptr);
        flush_dma_range(self.cmdq_phys, 64);
        wr32(self.bar0, NV_PGSP_QUEUE_HEAD0, 0);
        Ok(())
    }

    pub(super) fn send_rpc_with_prefix(
        &mut self,
        func: u32,
        prefix: &[u8],
        body: &[u8],
    ) -> Result<(), String> {
        let max_chunk = GSP_MSG_MAX_PAGES * GSP_PAGE_SIZE - GSP_MSG_HDR_SIZE - GSP_RPC_HDR_SIZE;
        let first_prefix = prefix.len().min(max_chunk);
        let first_body = body.len().min(max_chunk - first_prefix);
        self.send_rpc_record_parts(func, &prefix[..first_prefix], &body[..first_body])?;
        let mut p_off = first_prefix;
        let mut b_off = first_body;
        while p_off < prefix.len() || b_off < body.len() {
            let p_take = (prefix.len() - p_off).min(max_chunk);
            let b_take = (body.len() - b_off).min(max_chunk - p_take);
            self.send_rpc_record_parts(
                RPC_FN_CONTINUATION_RECORD,
                &prefix[p_off..p_off + p_take],
                &body[b_off..b_off + b_take],
            )?;
            p_off += p_take;
            b_off += b_take;
        }
        Ok(())
    }

    pub(in crate::nvgpu) fn send_rpc(&mut self, func: u32, payload: &[u8]) -> Result<(), String> {
        self.send_rpc_with_prefix(func, &[], payload)
    }

    pub(super) fn recv_one_elem(&self, timeout_ms: u64) -> Result<(u32, u32, Vec<u8>), String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;
        let cnt = self.msgq_count;
        let rptr = self.msgq_rptr();

        // Wait for at least 1 page.
        loop {
            fence(Ordering::SeqCst);
            let wptr = self.msgq_wptr();
            if wptr != rptr {
                break;
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                return Err(String::from("timeout waiting for GSP msgq entry"));
            }
            cpu::busy_wait_us(20);
        }

        let first_phys =
            self.msgq_phys + GSP_PAGE_SIZE as u64 + (rptr as u64) * GSP_PAGE_SIZE as u64;
        let elem_count = unsafe { read_volatile((first_phys + 40) as *const u32) };
        let rpc_len = unsafe { read_volatile((first_phys + 0x30 + 8) as *const u32) } as usize;
        let rpc_fn = unsafe { read_volatile((first_phys + 0x30 + 12) as *const u32) };
        let rpc_res = unsafe { read_volatile((first_phys + 0x30 + 16) as *const u32) };

        let pages = align_up_usize(GSP_MSG_HDR_SIZE + rpc_len, GSP_PAGE_SIZE) / GSP_PAGE_SIZE;
        let advance = if elem_count > 0 && (elem_count as usize) < cnt as usize {
            elem_count.max(pages as u32)
        } else {
            pages as u32
        };
        if rpc_len < GSP_RPC_HDR_SIZE || advance == 0 || advance >= cnt {
            return Err(format!(
                "corrupt msgq element: fn={:#x} len={:#x} elem={} rptr={} wptr={}",
                rpc_fn,
                rpc_len,
                elem_count,
                rptr,
                self.msgq_wptr()
            ));
        }

        // Wait until all pages of this element are published.
        loop {
            fence(Ordering::SeqCst);
            let wptr = self.msgq_wptr();
            let mut used = wptr + cnt - rptr;
            if used >= cnt {
                used -= cnt;
            }
            if used >= advance {
                break;
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                return Err(format!(
                    "timeout waiting for multi-page RPC fn={:#x} ({}/{})",
                    rpc_fn, used, advance
                ));
            }
            cpu::busy_wait_us(20);
        }

        let payload_len = rpc_len - GSP_RPC_HDR_SIZE;
        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            let hdr_total = GSP_MSG_HDR_SIZE + GSP_RPC_HDR_SIZE;
            let tail_avail = ((cnt - rptr) as usize) * GSP_PAGE_SIZE - hdr_total;
            let first_copy = payload_len.min(tail_avail);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (first_phys + hdr_total as u64) as *const u8,
                    payload.as_mut_ptr(),
                    first_copy,
                );
                if first_copy < payload_len {
                    let wrap_phys = self.msgq_phys + GSP_PAGE_SIZE as u64;
                    core::ptr::copy_nonoverlapping(
                        wrap_phys as *const u8,
                        payload.as_mut_ptr().add(first_copy),
                        payload_len - first_copy,
                    );
                }
            }
        }

        let next_rptr = (rptr + advance) % cnt;
        fence(Ordering::SeqCst);
        self.set_msgq_rptr(next_rptr);
        flush_dma_range(self.cmdq_phys, 64);

        Ok((rpc_fn, rpc_res, payload))
    }
}
