use core::sync::atomic::{Ordering, fence};

use super::regs::{
    HbaCmdHeader, HbaPrdtEntry, MAX_PRDT_ENTRIES, PORT_CI, PORT_IS, PORT_IS_TFES, PORT_SERR,
    PORT_TFD, rd32, wait_mask, wr32,
};
use crate::cpu;

pub(super) fn issue_fis_read(
    port_base: u64,
    clb_phys: u64,
    ctba_phys: u64,
    fis: &[u8; 20],
    dst_phys: u64,
    byte_len: usize,
    timeout_ms: u64,
) -> Result<(), &'static str> {
    if byte_len == 0 || (byte_len & 1) != 0 || (dst_phys & 1) != 0 {
        return Err("unaligned AHCI DMA transfer");
    }
    // Wait for prior BSY/DRQ before queuing slot 0.
    if !wait_mask(port_base + PORT_TFD, 0x88, 0, 1000) {
        return Err("AHCI port busy before command");
    }
    wr32(port_base + PORT_IS, 0xFFFF_FFFF);

    // Split destination into <= 64 KiB PRDT chunks (well below the 4 MiB AHCI limit).
    let mut prdt_count = 0usize;
    let mut rem = byte_len;
    let mut cur_phys = dst_phys;
    while rem > 0 {
        if prdt_count >= MAX_PRDT_ENTRIES {
            return Err("AHCI PRDT overflow");
        }
        let chunk = rem.min(64 * 1024);
        let entry = HbaPrdtEntry {
            dba: cur_phys as u32,
            dbau: (cur_phys >> 32) as u32,
            rsvd: 0,
            dbc: (chunk - 1) as u32,
        };
        unsafe {
            let ptr = (ctba_phys as usize + 0x80 + prdt_count * 16) as *mut HbaPrdtEntry;
            ptr.write_volatile(entry);
        }
        cur_phys += chunk as u64;
        rem -= chunk;
        prdt_count += 1;
    }

    unsafe {
        let cfis_dst = ctba_phys as *mut u8;
        core::ptr::write_bytes(cfis_dst, 0, 64);
        core::ptr::copy_nonoverlapping(fis.as_ptr(), cfis_dst, fis.len());

        let hdr = clb_phys as *mut HbaCmdHeader;
        hdr.write_volatile(HbaCmdHeader {
            flags_prdtl: 5u32 | ((prdt_count as u32) << 16), // CFL = 5 dwords (20 B H2D FIS), read
            prdbc: 0,
            ctba: ctba_phys as u32,
            ctbau: (ctba_phys >> 32) as u32,
            rsvd: [0; 4],
        });
    }

    fence(Ordering::SeqCst);
    wr32(port_base + PORT_CI, 1);

    let dl = cpu::now_nanos() + timeout_ms * 1_000_000;
    loop {
        let ci = rd32(port_base + PORT_CI);
        let is = rd32(port_base + PORT_IS);
        if (is & PORT_IS_TFES) != 0 {
            wr32(port_base + PORT_IS, is);
            wr32(port_base + PORT_SERR, rd32(port_base + PORT_SERR));
            return Err("AHCI task file error");
        }
        if (ci & 1) == 0 {
            let tfd = rd32(port_base + PORT_TFD);
            wr32(port_base + PORT_IS, is);
            fence(Ordering::SeqCst);
            if (tfd & 0x01) != 0 {
                return Err("AHCI ATA status error");
            }
            return Ok(());
        }
        if cpu::now_nanos() >= dl {
            return Err("AHCI command timeout");
        }
        core::hint::spin_loop();
    }
}
