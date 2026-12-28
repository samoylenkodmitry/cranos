use core::sync::atomic::{Ordering, fence};

use cranos_net::device::BUF_SIZE;
use cranos_net::nic_regs::{RING_SIZE, RTL_RX_BUF_LIMIT, RTL_RX_BUF_STRIDE, RtlDesc};
use cranos_runtime::net_irq::{
    NicIrqState, RTL8168_INTR_MITIGATE_IMMEDIATE, RTL8168_REG_INTR_MITIGATE,
};
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::device::NicHw;
use super::mmio::{
    NicKind, ensure_pci_d0, r8, r16, r32, read_mmio_bar, read_pci_bars, w8, w16, w32,
};
use super::rtl8168_phy::{
    rtl_ephy_read, rtl_ephy_write, rtl_eri_read, rtl_eri_write, rtl_gphy_ocp_read,
    rtl_gphy_ocp_write, rtl_mac_ocp_modify, rtl_phy_read, rtl_phy_write,
    rtl_wait_ll_share_fifo_ready, rtl8411b_fix_phy_down,
};

pub(super) fn configure_rtl8168_hw(
    mmio: u64,
    rx_ring: u64,
    tx_ring: u64,
    rx_bufs: u64,
    tx_bufs: u64,
) -> bool {
    let xid = (r32(mmio, 0x40) >> 20) & 0xFCF;
    let is_8168g_plus = matches!(xid, 0x4C0 | 0x500 | 0x508 | 0x540 | 0x548 | 0x5C8);

    // RTL8168G / RTL8411B: exit OOB MCU mode & hand share FIFO over to host PCIe DMA
    if is_8168g_plus {
        w32(mmio, 0xF0, r32(mmio, 0xF0) | (1u32 << 19)); // enable rxdvgate during OOB exit
        w8(mmio, 0x37, r8(mmio, 0x37) & !0x0C);
        cpu::busy_wait_us(1_000);
        w8(mmio, 0xD3, r8(mmio, 0xD3) & !(1 << 7)); // clear MCU.NOW_IS_OOB
        rtl_mac_ocp_modify(mmio, 0xE8DE, 1 << 14, 0);
        rtl_wait_ll_share_fifo_ready(mmio);
        rtl_mac_ocp_modify(mmio, 0xE8DE, 0, 1 << 15);
        rtl_wait_ll_share_fifo_ready(mmio);
    }

    // Wake Gigabit PHY BEFORE reset & rtl_hw_start_8411_2
    if (r8(mmio, 0x6C) & 0x02) == 0 {
        if is_8168g_plus {
            if let Some(bmcr) = rtl_gphy_ocp_read(mmio, 0xA400) {
                rtl_gphy_ocp_write(mmio, 0xA400, (bmcr & !(1 << 11)) | (1 << 12) | (1 << 9));
            }
        } else if let Some(bmcr) = rtl_phy_read(mmio, 0x00)
            && ((bmcr & (1 << 11)) != 0 || (bmcr & (1 << 12)) == 0)
        {
            rtl_phy_write(mmio, 0x00, (bmcr & !(1 << 11)) | (1 << 12) | (1 << 9));
        }
    }

    // Soft reset
    w8(mmio, 0x37, 0x10);
    let d0 = cpu::now_nanos() + 50_000_000;
    while (r8(mmio, 0x37) & 0x10) != 0 {
        if cpu::now_nanos() >= d0 {
            return false;
        }
        core::hint::spin_loop();
    }

    for i in 0..RING_SIZE {
        let eor = if i + 1 == RING_SIZE { 1u32 << 30 } else { 0 };
        unsafe {
            (rx_ring as *mut RtlDesc).add(i).write_volatile(RtlDesc {
                opts1: (1u32 << 31) | eor | RTL_RX_BUF_LIMIT,
                opts2: 0,
                addr: rx_bufs + (i * RTL_RX_BUF_STRIDE) as u64,
            });
            (tx_ring as *mut RtlDesc).add(i).write_volatile(RtlDesc {
                opts1: eor,
                opts2: 0,
                addr: tx_bufs + (i * BUF_SIZE) as u64,
            });
        }
    }
    fence(Ordering::SeqCst);

    w8(mmio, 0x50, 0xC0); // Unlock Cfg9346
    w8(mmio, 0x53, r8(mmio, 0x53) & !0x80); // Config2 &= ~ClkReqEn
    w8(mmio, 0x56, r8(mmio, 0x56) & !0x01); // Config5 &= ~ASPM_en
    let cplus = (r16(mmio, 0xE0) & !0x0060) | if is_8168g_plus { 0x2001 } else { 0x0008 };
    w16(mmio, 0xE0, cplus);
    w8(mmio, 0xEC, 0x27); // MaxTxPacketSize

    if is_8168g_plus {
        rtl_eri_write(mmio, 0xC8, 0xF, (0x08 << 16) | 0x02);
        rtl_eri_write(mmio, 0xE8, 0xF, (0x10 << 16) | 0x06);
        rtl_eri_write(mmio, 0xCC, 0x1, 0x38);
        rtl_eri_write(mmio, 0xD0, 0x1, 0x48);
        let dc = rtl_eri_read(mmio, 0xDC);
        rtl_eri_write(mmio, 0xDC, 0xF, dc & !1);
        rtl_eri_write(mmio, 0xDC, 0xF, dc | 1);
        rtl_eri_write(mmio, 0x2F8, 0x3, 0x1D8F);
        w32(mmio, 0xF0, r32(mmio, 0xF0) & !(1u32 << 19));
        rtl_eri_write(mmio, 0xC0, 0x3, 0x0000);
        rtl_eri_write(mmio, 0xB8, 0x3, 0x0000);
        let e2fc = rtl_eri_read(mmio, 0x2FC);
        rtl_eri_write(mmio, 0x2FC, 0xF, (e2fc & !0x06) | 0x01);
        let e1b0 = rtl_eri_read(mmio, 0x1B0);
        rtl_eri_write(mmio, 0x1B0, 0xF, e1b0 & !(1 << 12));
        w8(mmio, 0x54, r8(mmio, 0x54) & !(1 << 1));
        if xid == 0x5C8 {
            const E_INFO_8411_2: &[(u8, u16, u16)] = &[
                (0x00, 0x0008, 0x0000),
                (0x0c, 0x37d0, 0x0820),
                (0x1e, 0x0000, 0x0001),
                (0x19, 0x8021, 0x0000),
                (0x1e, 0x0000, 0x2000),
                (0x0d, 0x0100, 0x0200),
                (0x00, 0x0000, 0x0080),
                (0x06, 0x0000, 0x0010),
                (0x04, 0x0000, 0x0010),
                (0x1d, 0x0000, 0x4000),
            ];
            for &(reg, mask, bits) in E_INFO_8411_2 {
                let w = (rtl_ephy_read(mmio, reg) & !mask) | bits;
                rtl_ephy_write(mmio, reg, w);
            }
            rtl8411b_fix_phy_down(mmio);
        }
        w16(
            mmio,
            RTL8168_REG_INTR_MITIGATE,
            RTL8168_INTR_MITIGATE_IMMEDIATE,
        );
        rtl_mac_ocp_modify(mmio, 0xC0AC, 0, 0x1F80);
    } else {
        w16(
            mmio,
            RTL8168_REG_INTR_MITIGATE,
            RTL8168_INTR_MITIGATE_IMMEDIATE,
        );
        w32(mmio, 0xF0, r32(mmio, 0xF0) & !(1u32 << 19));
    }

    w16(mmio, 0xDA, (RTL_RX_BUF_LIMIT + 1) as u16);
    w32(mmio, 0x24, (tx_ring >> 32) as u32);
    w32(mmio, 0x20, tx_ring as u32);
    w32(mmio, 0x2C, 0);
    w32(mmio, 0x28, 0);
    w32(mmio, 0xE8, (rx_ring >> 32) as u32);
    w32(mmio, 0xE4, rx_ring as u32);
    w32(mmio, 0x4C, 0);
    w16(mmio, 0x3C, 0x0000);
    w16(mmio, 0x3E, 0xFFFF);
    w8(mmio, 0x50, 0x00);
    let _ = r8(mmio, 0x50);
    fence(Ordering::SeqCst);

    w8(mmio, 0x37, 0x0C);
    w32(mmio, 0x44, 0x0000_0F00);
    w32(mmio, 0x40, 0x0300_0780);
    w32(mmio, 0x0C, 0xFFFF_FFFF);
    w32(mmio, 0x08, 0xFFFF_FFFF);
    w32(mmio, 0x44, 0x0000_0F0E);
    true
}

pub(super) fn init_rtl8168(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
    ensure_pci_d0(d.bus, d.dev, d.func);

    // Realtek RTL8168 puts I/O in BAR0 (0x10) and 4 KiB MMIO registers in BAR2 (0x18).
    let mut mmio = 0u64;
    for reg in [0x18u8, 0x14, 0x10, 0x20] {
        let cand = read_mmio_bar(d.bus, d.dev, d.func, reg);
        if is_device_range(cand, 16 * 1024) {
            mmio = cand;
            break;
        }
    }
    if mmio == 0 {
        return None;
    }
    let pci_bars = read_pci_bars(d.bus, d.dev, d.func);
    let cmd = pci_read32(d.bus, d.dev, d.func, 0x04);
    pci_write32(d.bus, d.dev, d.func, 0x04, (cmd | 0x06) | (1 << 10));
    cpu::set_identity_range_cache_attr(pml4_phys, mmio, 16 * 1024, cpu::PAT_UC_BITS);

    let xid = (r32(mmio, 0x40) >> 20) & 0xFCF;
    kprintln!(
        "[net] Probing Realtek RTL8168 {:02x}:{:02x}.{} BAR={:#x} XID={:#x}",
        d.bus,
        d.dev,
        d.func,
        mmio,
        xid
    );

    let mut mac = [0u8; 6];
    for (i, byte) in mac.iter_mut().enumerate() {
        *byte = r8(mmio, i);
    }

    let rx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let tx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let rx_bufs = mem::alloc_dma_zeroed(RING_SIZE * RTL_RX_BUF_STRIDE, 4096)?;
    let tx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;

    if !configure_rtl8168_hw(mmio, rx_ring, tx_ring, rx_bufs, tx_bufs) {
        return None;
    }

    let irq = match pci::enable_msi(
        d.bus,
        d.dev,
        d.func,
        crate::idt::NET_RX_IRQ_VECTOR,
        crate::smp::bsp_apic_id(),
    ) {
        Some(info) => {
            kprintln!(
                "[net] Realtek RTL8168 MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={})",
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
            NicIrqState::with_msi(info)
        }
        None => {
            kprintln!("[net] Realtek RTL8168: no PCI MSI capability (polling fallback)");
            NicIrqState::disabled()
        }
    };

    Some(NicHw {
        kind: NicKind::Rtl8168,
        name: "Realtek RTL8168",
        pci_loc: (d.bus, d.dev, d.func),
        pci_bars,
        vendor: d.vendor,
        device: d.device,
        mmio,
        mac,
        rx_ring,
        tx_ring,
        rx_bufs,
        tx_bufs,
        rx_buf_stride: RTL_RX_BUF_STRIDE,
        rx_cur: 0,
        tx_cur: 0,
        tx_pending: 0,
        tx_packets: 0,
        rx_packets: 0,
        irq,
    })
}
