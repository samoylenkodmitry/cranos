use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu;
use crate::kprintln;

use super::super::falcon::{
    falcon_full_reset, falcon_reset_eng, falcon_start_cpu, falcon_wait_halt, gsp_riscv_active,
};
use super::super::mmio::{mask32, rd_u32_le, rd32, wr32};
use super::super::types::{
    FLCN_DMACTL, FLCN_FBIF_CTL, FLCN_MAILBOX0, FLCN_MAILBOX1, FLCN_OS,
    NV_PGC6_BSI_SECURE_SCRATCH_14, NV_PGSP_BASE, NV_PSEC_BASE, NvGpuState,
    RPC_EV_GSP_LOCKDOWN_NOTICE, RPC_EV_GSP_POST_NOCAT_RECORD, RPC_EV_GSP_RUN_CPU_SEQUENCER,
    RPC_EV_MMU_FAULT_QUEUED, RPC_EV_OS_ERROR_LOG, RPC_EV_PERF_BRIDGELESS_INFO_UPDATE,
    RPC_EV_POST_EVENT, RPC_EV_RC_TRIGGERED, RPC_EV_UCODE_LIBOS_PRINT, RPC_FN_CONTINUATION_RECORD,
};

impl NvGpuState {
    pub(in crate::nvgpu) fn wait_rpc(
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

    fn run_cpu_sequencer(&self, payload: &[u8]) -> Result<(), String> {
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
}
