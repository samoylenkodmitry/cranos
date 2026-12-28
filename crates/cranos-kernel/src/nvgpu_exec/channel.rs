use crate::cpu;
use crate::nvgpu::{self, flush_dma_pub, pramin_read, pramin_write, rd32_pub, wr32_pub};
use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecTimeoutDiag, write_nvexec_timeout_diag_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    NvexecMmuFaultBufView, write_nvexec_mmu_fault_buf_into,
};

use super::mmu::{
    GPFIFO_ENTRIES, NV_PCCSR_CHANNEL_INST_BASE, NV_UFLUSH_FB_FLUSH, NV_USERMODE_DOORBELL,
    PUSHBUF_DWORDS, PUSHBUF_SLOTS,
};

pub(super) struct GpChannel {
    pub(super) ring_vram_pa: u64,
    pub(super) userd_vram_pa: u64,
    pub(super) ramfc_vram_pa: u64,
    pub(super) pb_va: u64,
    pub(super) pb_sys_pa: u64,
    pub(super) sem_va: u64,
    pub(super) sem_sys_pa: u64,
    pub(super) sem_seq: u32,
    pub(super) put: u32,
    pub(super) chid: u32,
    pub(super) token: u32,
}

#[inline]
pub(super) fn fb_flush(bar0: u64) {
    wr32_pub(bar0, NV_UFLUSH_FB_FLUSH, 1);
    for _ in 0..2000 {
        if (rd32_pub(bar0, NV_UFLUSH_FB_FLUSH) & 1) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

impl GpChannel {
    pub(super) fn submit(&mut self, bar0: u64, words: &[u32]) {
        assert!(words.len() <= PUSHBUF_DWORDS, "GpChannel pushbuf overflow");
        let slot = (self.put as usize) & (PUSHBUF_SLOTS - 1);
        let pb_off = slot * PUSHBUF_DWORDS * 4;
        let dst = (self.pb_sys_pa + pb_off as u64) as *mut u32;
        for (i, &w) in words.iter().enumerate() {
            unsafe { write_volatile(dst.add(i), w) };
        }
        flush_dma_pub(self.pb_sys_pa + pb_off as u64, words.len() * 4);

        let cmd_va = self.pb_va + pb_off as u64;
        // NVC46F GP_ENTRY: addr[39:2] | LEVEL_MAIN(0) | len_dwords(<<42)
        let entry: u64 = (cmd_va & 0x00FF_FFFF_FFFC) | ((words.len() as u64) << 42);
        let ring_idx = (self.put % GPFIFO_ENTRIES) as u64;
        pramin_write(bar0, self.ring_vram_pa + ring_idx * 8, &entry.to_le_bytes());

        self.put = self.put.wrapping_add(1);
        let gp_put = self.put % GPFIFO_ENTRIES;
        pramin_write(bar0, self.userd_vram_pa + 0x8C, &gp_put.to_le_bytes());
        fence(Ordering::SeqCst);
        fb_flush(bar0);
        wr32_pub(bar0, NV_USERMODE_DOORBELL, self.token);
    }

    pub(super) fn wait_sem(
        &self,
        bar0: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        self.wait_sem_at(bar0, self.sem_sys_pa, target, timeout_ms, label)
    }

    pub(super) fn wait_sem_at(
        &self,
        bar0: u64,
        addr: u64,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        let start = cpu::now_nanos();
        let limit = timeout_ms * 1_000_000;
        let ptr = addr as *const u32;
        loop {
            fence(Ordering::Acquire);
            let cur = unsafe { read_volatile(ptr) };
            if cur.wrapping_sub(target) < 0x8000_0000 {
                return Ok(());
            }
            if cpu::now_nanos().saturating_sub(start) > limit {
                let mut gp_get_b = [0u8; 4];
                let mut gp_put_b = [0u8; 4];
                let mut r_userd = [0u8; 8];
                let mut r_gp = [0u8; 8];
                let mut r_gpstate = [0u8; 8];
                let mut r_chid = [0u8; 4];
                pramin_read(bar0, self.userd_vram_pa + 0x88, &mut gp_get_b);
                pramin_read(bar0, self.userd_vram_pa + 0x8C, &mut gp_put_b);
                pramin_read(bar0, self.ramfc_vram_pa + 0x008, &mut r_userd);
                pramin_read(bar0, self.ramfc_vram_pa + 0x048, &mut r_gp);
                pramin_read(bar0, self.ramfc_vram_pa + 0x088, &mut r_gpstate);
                pramin_read(bar0, self.ramfc_vram_pa + 0x0E8, &mut r_chid);
                let ccsr0 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + self.chid * 8);
                let ccsr1 = rd32_pub(bar0, NV_PCCSR_CHANNEL_INST_BASE + self.chid * 8 + 4);
                let pfifo_intr = rd32_pub(bar0, 0x002100);
                let pbdma0_intr = rd32_pub(bar0, 0x040100);
                let pgr_intr = rd32_pub(bar0, 0x400100);
                let pgr_exc = rd32_pub(bar0, 0x400108);
                let pgr_clserr = rd32_pub(bar0, 0x400110);
                let pgr_stat = rd32_pub(bar0, 0x400700);
                let pgr_taddr = rd32_pub(bar0, 0x400704);
                let pgr_tdata = rd32_pub(bar0, 0x400708);
                let errs = nvgpu::drain_gsp_events();
                let fb_dump = dump_mmu_fault_buffers(bar0);
                let sm_gesr = rd32_pub(bar0, 0x419E44);
                let sm_wesr = rd32_pub(bar0, 0x419E48);
                let sm_wpc = rd32_pub(bar0, 0x419E50);
                let tex_esr = rd32_pub(bar0, 0x419A04);
                let mut msg = String::with_capacity(384 + fb_dump.len() + errs.len() * 32);
                write_nvexec_timeout_diag_into(
                    &NvexecTimeoutDiag {
                        label,
                        cur,
                        target,
                        gp_get: u32::from_le_bytes(gp_get_b),
                        gp_put: u32::from_le_bytes(gp_put_b),
                        chid: self.chid,
                        token: self.token,
                        ccsr0,
                        ccsr1,
                        r_userd: u64::from_le_bytes(r_userd),
                        want_userd: self.userd_vram_pa,
                        r_gp: u64::from_le_bytes(r_gp),
                        r_gpos: u64::from_le_bytes(r_gpstate),
                        r_cid: u32::from_le_bytes(r_chid),
                        pfifo_intr,
                        pbdma0_intr,
                        pgr_intr,
                        pgr_exc,
                        pgr_clserr,
                        pgr_stat,
                        pgr_taddr,
                        pgr_tdata,
                        sm_gesr,
                        sm_wesr,
                        sm_wpc,
                        tex_esr,
                        fault0: rd32_pub(bar0, 0x0010_0E4C),
                        fault1: rd32_pub(bar0, 0x0010_0E50),
                        fault_st: rd32_pub(bar0, 0x0010_0E60),
                        fb_dump: &fb_dump,
                    },
                    &errs,
                    &mut msg,
                );
                return Err(msg);
            }
            core::hint::spin_loop();
        }
    }

    pub(super) fn gp_get(&self, bar0: u64) -> u32 {
        let mut b = [0u8; 4];
        pramin_read(bar0, self.userd_vram_pa + 0x88, &mut b);
        u32::from_le_bytes(b)
    }
}

#[cold]
fn dump_mmu_fault_buffers(bar0: u64) -> String {
    let mut out = String::with_capacity(256);
    for i in 0..2u32 {
        // NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_LO/HI/GET/PUT/SIZE(i) (tu102/dev_vm.h).
        let base = 0x00B8_3000 + i * 32;
        let lo = rd32_pub(bar0, base);
        let hi = rd32_pub(bar0, base + 4);
        let get = rd32_pub(bar0, base + 8);
        let put = rd32_pub(bar0, base + 12);
        let sz = rd32_pub(bar0, base + 16);
        let addr = ((hi as u64) << 32) | ((lo as u64) & !0xFFFu64);
        let aper = (lo >> 1) & 3;
        let entries = sz & 0xF_FFFF;
        let p_idx = put & 0xF_FFFF;
        let idx = (if p_idx > 0 {
            p_idx - 1
        } else {
            entries.saturating_sub(1)
        }) as u64;
        let raw = if entries > 0
            && addr != 0
            && aper == 0
            && addr.saturating_add(entries as u64 * 32) <= 0x2_0000_0000
        {
            let mut b = [0u8; 32];
            pramin_read(bar0, addr + idx * 32, &mut b);
            Some(b)
        } else if entries > 0
            && addr != 0
            && aper >= 2
            && addr.saturating_add(entries as u64 * 32) <= 0x10_0000_0000
        {
            let mut b = [0u8; 32];
            let p = (addr + idx * 32) as *const u8;
            for (k, dst) in b.iter_mut().enumerate() {
                *dst = unsafe { read_volatile(p.add(k)) };
            }
            Some(b)
        } else {
            None
        };
        write_nvexec_mmu_fault_buf_into(
            &mut out,
            &NvexecMmuFaultBufView {
                idx: i,
                lo,
                addr,
                get,
                put,
                sz,
                entry_raw: raw.as_ref(),
            },
        );
    }
    out
}
