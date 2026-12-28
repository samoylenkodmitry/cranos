use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::nvgpu_host_hotpath::{
    NvGpuDiagSnapshot, encode_gsp_registry_table_into, write_nvgpu_diag_into,
};
use cranos_runtime::vram_layout::encode_gsp_rpc_record;

use crate::cpu;
use crate::kprintln;
use crate::ring0;

use super::falcon::*;
use super::mmio::*;
use super::types::*;

impl NvGpuState {
    pub(super) fn cmdq_wptr(&self) -> u32 {
        unsafe { read_volatile((self.cmdq_phys + 16) as *const u32) }
    }

    pub(super) fn set_cmdq_wptr(&self, v: u32) {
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

    pub(super) fn set_msgq_rptr(&self, v: u32) {
        unsafe { write_volatile((self.cmdq_phys + 32) as *mut u32, v) }
    }

    pub(super) fn send_rpc_record_parts(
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

    pub(super) fn send_rpc(&mut self, func: u32, payload: &[u8]) -> Result<(), String> {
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

    pub(super) fn wait_rpc(
        &mut self,
        want_fn: u32,
        expected_payload_min: usize,
        timeout_ms: u64,
    ) -> Result<Vec<u8>, String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;

        loop {
            let elapsed = cpu::now_nanos().saturating_sub(start);
            if elapsed >= limit {
                return Err(format!(
                    "timeout waiting for RPC/event {:#x} | {}",
                    want_fn,
                    self.diag_string()
                ));
            }
            let rem_ms = ((limit - elapsed) / 1_000_000).max(1);
            let (func, res, mut payload) = self.recv_one_elem(rem_ms)?;

            // Assemble continuation records if the expected payload exceeds 16 pages.
            while func == want_fn && payload.len() < expected_payload_min {
                let (cfn, cres, cdata) = self.recv_one_elem(2000)?;
                if cfn != RPC_FN_CONTINUATION_RECORD {
                    return Err(format!(
                        "expected CONTINUATION_RECORD for {:#x}, got {:#x}",
                        want_fn, cfn
                    ));
                }
                if cres != 0 {
                    return Err(format!(
                        "continuation RPC {:#x} failed: {:#x}",
                        want_fn, cres
                    ));
                }
                payload.extend_from_slice(&cdata);
            }

            if res != 0 {
                return Err(format!(
                    "RPC {:#x} returned error status {:#x} | {}",
                    func,
                    res,
                    self.diag_string()
                ));
            }

            if func == want_fn {
                return Ok(payload);
            }

            match func {
                RPC_EV_GSP_RUN_CPU_SEQUENCER => {
                    self.seq_count += 1;
                    self.run_cpu_sequencer(&payload)?;
                }
                RPC_EV_OS_ERROR_LOG => {
                    let msg_bytes = payload.get(12..).unwrap_or(&[]);
                    let end = msg_bytes
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(msg_bytes.len());
                    let s = core::str::from_utf8(&msg_bytes[..end]).unwrap_or("<non-utf8>");
                    kprintln!("[nvgpu] GSP OS_ERROR_LOG: {}", s);
                    if self.last_errors.len() < 8 {
                        self.last_errors.push(String::from(s));
                    }
                }
                RPC_EV_MMU_FAULT_QUEUED | RPC_EV_RC_TRIGGERED => {
                    kprintln!(
                        "[nvgpu] GSP fault/RC event {:#x} (len={})",
                        func,
                        payload.len()
                    );
                    if self.last_errors.len() < 8 {
                        self.last_errors.push(format!("event {:#x}", func));
                    }
                }
                RPC_EV_POST_EVENT
                | RPC_EV_UCODE_LIBOS_PRINT
                | RPC_EV_PERF_BRIDGELESS_INFO_UPDATE
                | RPC_EV_GSP_LOCKDOWN_NOTICE
                | RPC_EV_GSP_POST_NOCAT_RECORD => {}
                _ => {
                    kprintln!(
                        "[nvgpu] unhandled GSP event {:#x} len={}",
                        func,
                        payload.len()
                    );
                }
            }
        }
    }

    pub(super) fn run_cpu_sequencer(&self, payload: &[u8]) -> Result<(), String> {
        if payload.len() < 40 {
            return Err(format!("short cpu_sequencer payload: {}", payload.len()));
        }
        let buf_dwords = rd_u32_le(payload, 0)? as usize;
        let cmd_index = rd_u32_le(payload, 4)? as usize;
        let cmds_bytes = &payload[40..];
        let avail_dwords = cmds_bytes.len() / 4;
        let count = cmd_index.min(avail_dwords);
        kprintln!(
            "[nvgpu] RUN_CPU_SEQUENCER #{} (buf_dw={} cmd_index={} avail_dw={})",
            self.seq_count,
            buf_dwords,
            cmd_index,
            avail_dwords
        );

        let dw = |i: usize| -> Result<u32, String> { rd_u32_le(cmds_bytes, i * 4) };
        let mut ptr = 0usize;
        while ptr < count {
            let op = dw(ptr)?;
            ptr += 1;
            match op {
                0 => {
                    // REG_WRITE: addr, val
                    let addr = dw(ptr)?;
                    let val = dw(ptr + 1)?;
                    ptr += 2;
                    wr32(self.bar0, addr, val);
                }
                1 => {
                    // REG_MODIFY: addr, mask, val (matches r535_nvrm_gsp.h & r535_gsp.c!)
                    let addr = dw(ptr)?;
                    let mask = dw(ptr + 1)?;
                    let val = dw(ptr + 2)?;
                    ptr += 3;
                    let old = rd32(self.bar0, addr);
                    wr32(self.bar0, addr, (old & !mask) | (val & mask));
                }
                2 => {
                    // REG_POLL: addr, mask, val, timeout_us, error
                    let addr = dw(ptr)?;
                    let mask = dw(ptr + 1)?;
                    let val = dw(ptr + 2)?;
                    let timeout_us = dw(ptr + 3)?;
                    let _err = dw(ptr + 4)?;
                    ptr += 5;
                    let limit_us = if timeout_us == 0 {
                        4_000_000u64
                    } else {
                        timeout_us as u64
                    };
                    let _ = rd32(self.bar0, addr);
                    let start = cpu::now_nanos();
                    while (rd32(self.bar0, addr) & mask) != val {
                        if cpu::now_nanos().saturating_sub(start) > limit_us * 1000 {
                            kprintln!(
                                "[nvgpu] seq poll warn: reg={:#x} mask={:#x} want={:#x} got={:#x}",
                                addr,
                                mask,
                                val,
                                rd32(self.bar0, addr)
                            );
                            break;
                        }
                        cpu::busy_wait_us(5);
                    }
                }
                3 => {
                    // DELAY_US: val
                    let us = dw(ptr)?;
                    ptr += 1;
                    cpu::busy_wait_us(us as u64);
                }
                4 => {
                    // REG_STORE: addr, index
                    let addr = dw(ptr)?;
                    let _idx = dw(ptr + 1)?;
                    ptr += 2;
                    let _ = rd32(self.bar0, addr);
                }
                5 => {
                    // CORE_RESET
                    falcon_full_reset(self.bar0, NV_PGSP_BASE, self.chip_boot0)?;
                    mask32(self.bar0, NV_PGSP_BASE + FLCN_FBIF_CTL, 0x80, 0x80);
                    wr32(self.bar0, NV_PGSP_BASE + FLCN_DMACTL, 0);
                }
                6 => {
                    // CORE_START
                    falcon_start_cpu(self.bar0, NV_PGSP_BASE);
                }
                7 => {
                    // CORE_WAIT_FOR_HALT
                    falcon_wait_halt(self.bar0, NV_PGSP_BASE, 2000)?;
                }
                8 => {
                    // CORE_RESUME (Turing sequence per r535_gsp.c lines 1094-1126)
                    falcon_reset_eng(self.bar0, NV_PGSP_BASE)?;
                    wr32(
                        self.bar0,
                        NV_PGSP_BASE + FLCN_MAILBOX0,
                        self.libos_args_phys as u32,
                    );
                    wr32(
                        self.bar0,
                        NV_PGSP_BASE + FLCN_MAILBOX1,
                        (self.libos_args_phys >> 32) as u32,
                    );
                    falcon_start_cpu(self.bar0, NV_PSEC_BASE);

                    let start = cpu::now_nanos();
                    while (rd32(self.bar0, NV_PGC6_BSI_SECURE_SCRATCH_14) & 0x0400_0000) == 0 {
                        if cpu::now_nanos().saturating_sub(start) > 2_000_000_000 {
                            return Err(format!(
                                "seq CORE_RESUME timeout waiting scratch14 (got {:#010x} sec2_mb0={:#010x})",
                                rd32(self.bar0, NV_PGC6_BSI_SECURE_SCRATCH_14),
                                rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0)
                            ));
                        }
                        cpu::busy_wait_us(50);
                    }
                    let sec_mb0 = rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0);
                    if sec_mb0 != 0 {
                        return Err(format!("seq CORE_RESUME SEC2 error MB0={:#010x}", sec_mb0));
                    }
                    wr32(self.bar0, NV_PGSP_BASE + FLCN_OS, self.app_version);
                    if !gsp_riscv_active(self.bar0) {
                        return Err(String::from("seq CORE_RESUME: GSP RISC-V not active"));
                    }
                }
                _ => {
                    return Err(format!(
                        "unknown GSP sequencer opcode {:#x} at dw {}",
                        op,
                        ptr - 1
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn enqueue_system_info(&mut self) -> Result<(), String> {
        let mut buf = [0u8; 928]; // sizeof(GspSystemInfo) for r570
        let d = &self.pci;
        let bdf = ((d.bus as u64) << 8) | ((d.dev as u64) << 3) | (d.func as u64);
        let pci_dev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x00);
        let pci_sub_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
        let pci_rev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x08) & 0xFF;

        wr_u64_le(&mut buf, 0, d.bar0);
        wr_u64_le(&mut buf, 8, d.bar1);
        wr_u64_le(&mut buf, 16, d.bar3);
        wr_u64_le(&mut buf, 32, bdf);
        wr_u64_le(&mut buf, 72, 0x0000_7FFF_FFFF_F000); // maxUserVa
        wr_u32_le(&mut buf, 80, NV_XVE_PCI_MIRROR_BASE);
        wr_u32_le(&mut buf, 84, NV_XVE_PCI_MIRROR_SIZE);
        wr_u32_le(&mut buf, 88, pci_dev_id);
        wr_u32_le(&mut buf, 92, pci_sub_id);
        wr_u32_le(&mut buf, 96, pci_rev_id);
        buf[896] = 1; // bIsPrimary
        buf[908] = 0; // bPreserveVideoMemoryAllocations
        self.send_rpc(RPC_FN_GSP_SET_SYSTEM_INFO, &buf)
    }

    pub(super) fn enqueue_registry_table(&mut self) -> Result<(), String> {
        let kvs: [(&str, u32); 3] = [
            ("RMSecBusResetEnable", 1),
            ("RMForcePcieConfigSave", 1),
            ("RMDevidCheckIgnore", 1),
        ];
        let mut buf = [0u8; 256];
        let total = encode_gsp_registry_table_into(&kvs, &mut buf)
            .ok_or_else(|| String::from("GSP registry table encode overflow"))?;
        self.send_rpc(RPC_FN_SET_REGISTRY, &buf[..total])
    }

    pub(super) fn fetch_static_info(&mut self) -> Result<(), String> {
        let req = [0u8; 1656];
        self.send_rpc(RPC_FN_GET_GSP_STATIC_INFO, &req)?;
        let resp = self.wait_rpc(RPC_FN_GET_GSP_STATIC_INFO, 1612, 5000)?;
        self.fb_bus_width = rd_u32_le(&resp, 1240).unwrap_or(0);
        self.l2_cache_size = rd_u32_le(&resp, 1256).unwrap_or(0);
        if let Some(ns) = resp.get(1260..1324) {
            let end = ns.iter().position(|&b| b == 0).unwrap_or(ns.len());
            self.gpu_name = String::from(core::str::from_utf8(&ns[..end]).unwrap_or("TU106M"));
        }
        self.bar1_pde_base = rd_u64_le(&resp, 1536).unwrap_or(0);
        self.bar2_pde_base = rd_u64_le(&resp, 1544).unwrap_or(0);
        self.h_internal_client = rd_u32_le(&resp, 1600).unwrap_or(0);
        self.h_internal_device = rd_u32_le(&resp, 1604).unwrap_or(0);
        self.h_internal_subdevice = rd_u32_le(&resp, 1608).unwrap_or(0);
        Ok(())
    }

    pub(super) fn diag_string(&self) -> String {
        let snap = NvGpuDiagSnapshot {
            riscv_active: gsp_riscv_active(self.bar0),
            gsp_cpuctl: rd32(self.bar0, NV_PGSP_BASE + FLCN_CPUCTL),
            gsp_mb0: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX0),
            gsp_mb1: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX1),
            sec2_mb0: rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0),
            wpr2_lo: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            wpr2_hi: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
            meta_verified: unsafe { read_volatile((self.wpr_meta_phys + 248) as *const u64) },
            cmdq_wptr: self.cmdq_wptr(),
            cmdq_rptr: self.cmdq_rptr(),
            msgq_wptr: self.msgq_wptr(),
            msgq_rptr: self.msgq_rptr(),
            msgq_entry_off: unsafe { read_volatile((self.msgq_phys + 28) as *const u32) },
            loginit_pp: unsafe { read_volatile(self.loginit_phys as *const u64) },
            logintr_pp: unsafe { read_volatile(self.logintr_phys as *const u64) },
            logrm_pp: unsafe { read_volatile(self.logrm_phys as *const u64) },
            seq_count: self.seq_count,
        };
        let mut out = String::with_capacity(256);
        write_nvgpu_diag_into(&mut out, &snap);
        out
    }
}

pub(super) fn rpc_rm_alloc_inner(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
    keep_resp: bool,
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 32];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, parent);
    wr_u32_le(&mut hdr, 8, obj);
    wr_u32_le(&mut hdr, 12, h_class);
    wr_u32_le(&mut hdr, 16, 0); // status
    wr_u32_le(&mut hdr, 20, params.len() as u32);
    wr_u32_le(&mut hdr, 24, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_ALLOC, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_ALLOC, 32, 8000)?;
    let status = rd_u32_le(&resp, 16)?;
    if status != 0 {
        return Err(format!(
            "RM_ALLOC(client={:#x} parent={:#x} obj={:#x} class={:#x}) status={:#x}",
            client, parent, obj, h_class, status
        ));
    }
    if keep_resp && resp.len() > 32 {
        let keep = resp.len() - 32;
        resp.copy_within(32.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_rm_alloc_resp(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, true)
}

pub(crate) fn rpc_rm_alloc(
    client: u32,
    parent: u32,
    obj: u32,
    h_class: u32,
    params: &[u8],
) -> Result<(), String> {
    rpc_rm_alloc_inner(client, parent, obj, h_class, params, false).map(|_| ())
}

pub(crate) fn rpc_rm_control(
    client: u32,
    obj: u32,
    cmd: u32,
    params: &[u8],
) -> Result<Vec<u8>, String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut hdr = [0u8; 24];
    wr_u32_le(&mut hdr, 0, client);
    wr_u32_le(&mut hdr, 4, obj);
    wr_u32_le(&mut hdr, 8, cmd);
    wr_u32_le(&mut hdr, 12, 0); // status
    wr_u32_le(&mut hdr, 16, params.len() as u32);
    wr_u32_le(&mut hdr, 20, 0); // flags
    st.send_rpc_with_prefix(RPC_FN_GSP_RM_CONTROL, &hdr, params)?;
    let mut resp = st.wait_rpc(RPC_FN_GSP_RM_CONTROL, 24 + params.len(), 8000)?;
    let status = rd_u32_le(&resp, 12)?;
    if status != 0 {
        return Err(format!(
            "RM_CONTROL(client={:#x} obj={:#x} cmd={:#x}) status={:#x}",
            client, obj, cmd, status
        ));
    }
    if resp.len() > 24 {
        let keep = resp.len() - 24;
        resp.copy_within(24.., 0);
        resp.truncate(keep);
        Ok(resp)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn rpc_set_page_directory(
    client: u32,
    device: u32,
    h_vaspace: u32,
    pdir_paddr: u64,
    num_entries: u32,
) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    // rpc_set_page_directory_v1E_05 (48 bytes)
    let mut payload = [0u8; 48];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, device);
    wr_u32_le(&mut payload, 8, 0xFFFF_FFFF); // pasid
    // params at +16: NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05 (32 bytes)
    wr_u64_le(&mut payload, 16, pdir_paddr);
    wr_u32_le(&mut payload, 16 + 8, num_entries);
    wr_u32_le(&mut payload, 16 + 12, 0x8); // ALL_CHANNELS
    wr_u32_le(&mut payload, 16 + 16, h_vaspace);
    wr_u32_le(&mut payload, 16 + 20, 0); // chId
    wr_u32_le(&mut payload, 16 + 24, 1); // subDeviceId
    wr_u32_le(&mut payload, 16 + 28, 0xFFFF_FFFF); // pasid
    st.send_rpc(RPC_FN_SET_PAGE_DIRECTORY, &payload)?;
    let _ = st.wait_rpc(RPC_FN_SET_PAGE_DIRECTORY, 0, 5000)?;
    Ok(())
}

pub(crate) fn rpc_free_client(client: u32) -> Result<(), String> {
    let st = unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }
        .ok_or_else(|| String::from("GSP not initialized"))?;
    let mut payload = [0u8; 16];
    wr_u32_le(&mut payload, 0, client);
    wr_u32_le(&mut payload, 4, client);
    wr_u32_le(&mut payload, 8, client);
    st.send_rpc(RPC_FN_FREE, &payload)?;
    let _ = st.wait_rpc(RPC_FN_FREE, 0, 5000)?;
    Ok(())
}

pub(crate) fn drain_gsp_events() -> Vec<String> {
    let Some(st) = (unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() }) else {
        return Vec::new();
    };
    while st.msgq_rptr() != st.msgq_wptr() {
        let Ok((func, _res, payload)) = st.recv_one_elem(50) else {
            break;
        };
        if func == RPC_EV_OS_ERROR_LOG {
            let mb = payload.get(12..).unwrap_or(&[]);
            let end = mb.iter().position(|&b| b == 0).unwrap_or(mb.len());
            let s = core::str::from_utf8(&mb[..end]).unwrap_or("<non-utf8>");
            kprintln!("[nvgpu] GSP OS_ERROR_LOG: {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(String::from(s));
            }
        } else if func == RPC_EV_MMU_FAULT_QUEUED || func == RPC_EV_RC_TRIGGERED {
            let s = format!("event {:#x} len={}", func, payload.len());
            kprintln!("[nvgpu] GSP {}", s);
            if st.last_errors.len() < 16 {
                st.last_errors.push(s);
            }
        } else if func == RPC_EV_UCODE_LIBOS_PRINT {
            let text = core::str::from_utf8(&payload).unwrap_or("<bin>").trim();
            if !text.is_empty() && st.last_errors.len() < 16 {
                st.last_errors.push(format!("libos:{text}"));
            }
        } else if func != RPC_EV_PERF_BRIDGELESS_INFO_UPDATE && st.last_errors.len() < 16 {
            st.last_errors
                .push(format!("ev {:#x} len={}", func, payload.len()));
        }
    }
    st.last_errors.clone()
}
