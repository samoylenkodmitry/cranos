use core::sync::atomic::{Ordering, fence};

use cranos_net::device::BUF_SIZE;
use cranos_net::nic_regs::{E1000RxDesc, E1000TxDesc, RING_SIZE};
use cranos_runtime::net_irq::{
    E1000_ITR_250US, E1000_REG_ICR, E1000_REG_IMC, E1000_REG_ITR, E1000_REG_RADV, E1000_REG_RDTR,
    NicIrqState,
};
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::device::NicHw;
use super::mmio::{NicKind, ensure_pci_d0, r32, read_mmio_bar, read_pci_bars, w32};

fn e1000_read_eeprom(mmio: u64, addr: u8) -> Option<u16> {
    w32(mmio, 0x0014, ((addr as u32) << 8) | 1);
    let d = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < d {
        let v = r32(mmio, 0x0014);
        if (v & (1 << 4)) != 0 {
            return Some((v >> 16) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

pub(super) fn configure_e1000_hw(
    mmio: u64,
    mac: &[u8; 6],
    rx_ring: u64,
    tx_ring: u64,
    rx_bufs: u64,
    tx_bufs: u64,
) {
    // Mask interrupts & reset NIC
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let ctrl = r32(mmio, 0x0000);
    w32(mmio, 0x0000, ctrl | (1 << 26));
    cpu::busy_wait_us(12_000);
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let _ = r32(mmio, 0x00C0);

    // Set Link Up + Auto-Speed Detection
    let ctrl2 = r32(mmio, 0x0000);
    w32(mmio, 0x0000, (ctrl2 | (1 << 6) | (1 << 5)) & !(1 << 31));

    w32(
        mmio,
        0x5400,
        u32::from_le_bytes([mac[0], mac[1], mac[2], mac[3]]),
    );
    w32(
        mmio,
        0x5404,
        (u16::from_le_bytes([mac[4], mac[5]]) as u32) | (1 << 31),
    );

    for i in 0..128 {
        w32(mmio, 0x5200 + i * 4, 0);
    }

    for i in 0..RING_SIZE {
        unsafe {
            (rx_ring as *mut E1000RxDesc)
                .add(i)
                .write_volatile(E1000RxDesc {
                    addr: rx_bufs + (i * BUF_SIZE) as u64,
                    length: 0,
                    checksum: 0,
                    status: 0,
                    errors: 0,
                    special: 0,
                });
            (tx_ring as *mut E1000TxDesc)
                .add(i)
                .write_volatile(E1000TxDesc {
                    addr: tx_bufs + (i * BUF_SIZE) as u64,
                    length: 0,
                    cso: 0,
                    cmd: 0,
                    status: 0x01,
                    css: 0,
                    special: 0,
                });
        }
    }
    fence(Ordering::SeqCst);

    w32(mmio, 0x2800, rx_ring as u32);
    w32(mmio, 0x2804, (rx_ring >> 32) as u32);
    w32(mmio, 0x2808, (RING_SIZE * 16) as u32);
    w32(mmio, 0x2810, 0);
    w32(mmio, 0x2818, (RING_SIZE - 1) as u32);
    // RCTL: EN (1) | BAM (15) | SECRC (26) | BSIZE=2048 (0)
    w32(mmio, 0x0100, (1 << 1) | (1 << 15) | (1 << 26));

    w32(mmio, 0x3800, tx_ring as u32);
    w32(mmio, 0x3804, (tx_ring >> 32) as u32);
    w32(mmio, 0x3808, (RING_SIZE * 16) as u32);
    w32(mmio, 0x3810, 0);
    w32(mmio, 0x3818, 0);
    // TCTL: EN (1) | PSP (3) | CT=0x10 (4..11) | COLD=0x40 (12..21)
    w32(
        mmio,
        0x0400,
        (1 << 1) | (1 << 3) | (0x10 << 4) | (0x40 << 12),
    );
    w32(mmio, 0x0410, 0x0060_200A); // TIPG

    // Zero RX delay timers so the first idle packet wakes immediately; cap burst MSI rate at ~4 kHz.
    w32(mmio, E1000_REG_RDTR, 0);
    w32(mmio, E1000_REG_RADV, 0);
    w32(mmio, E1000_REG_ITR, E1000_ITR_250US);
    w32(mmio, E1000_REG_IMC, u32::MAX);
    let _ = r32(mmio, E1000_REG_ICR);
}

pub(super) fn init_e1000(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
    ensure_pci_d0(d.bus, d.dev, d.func);
    let mmio = read_mmio_bar(d.bus, d.dev, d.func, 0x10);
    if !is_device_range(mmio, 128 * 1024) {
        return None;
    }
    let pci_bars = read_pci_bars(d.bus, d.dev, d.func);
    let cmd = pci_read32(d.bus, d.dev, d.func, 0x04);
    pci_write32(d.bus, d.dev, d.func, 0x04, (cmd | 0x06) | (1 << 10));
    cpu::set_identity_range_cache_attr(pml4_phys, mmio, 128 * 1024, cpu::PAT_UC_BITS);

    // Mask interrupts & reset NIC before reading MAC from RAL/RAH or EEPROM.
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let ctrl = r32(mmio, 0x0000);
    w32(mmio, 0x0000, ctrl | (1 << 26));
    cpu::busy_wait_us(12_000);
    w32(mmio, 0x00D8, 0xFFFF_FFFF);
    let _ = r32(mmio, 0x00C0);

    let mut mac = [0u8; 6];
    let ral = r32(mmio, 0x5400);
    let rah = r32(mmio, 0x5404);
    if ral != 0 || (rah & 0xFFFF) != 0 {
        mac[0] = (ral & 0xFF) as u8;
        mac[1] = ((ral >> 8) & 0xFF) as u8;
        mac[2] = ((ral >> 16) & 0xFF) as u8;
        mac[3] = ((ral >> 24) & 0xFF) as u8;
        mac[4] = (rah & 0xFF) as u8;
        mac[5] = ((rah >> 8) & 0xFF) as u8;
    } else if let (Some(w0), Some(w1), Some(w2)) = (
        e1000_read_eeprom(mmio, 0),
        e1000_read_eeprom(mmio, 1),
        e1000_read_eeprom(mmio, 2),
    ) {
        mac = [
            (w0 & 0xFF) as u8,
            (w0 >> 8) as u8,
            (w1 & 0xFF) as u8,
            (w1 >> 8) as u8,
            (w2 & 0xFF) as u8,
            (w2 >> 8) as u8,
        ];
    }

    let rx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let tx_ring = mem::alloc_dma_zeroed(4096, 4096)?;
    let rx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;
    let tx_bufs = mem::alloc_dma_zeroed(RING_SIZE * BUF_SIZE, 4096)?;

    configure_e1000_hw(mmio, &mac, rx_ring, tx_ring, rx_bufs, tx_bufs);

    let irq = match pci::enable_msi(
        d.bus,
        d.dev,
        d.func,
        crate::idt::NET_RX_IRQ_VECTOR,
        crate::smp::bsp_apic_id(),
    ) {
        Some(info) => {
            kprintln!(
                "[net] Intel e1000 {:04x}:{:04x} MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={})",
                d.vendor,
                d.device,
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
            NicIrqState::with_msi(info)
        }
        None => {
            kprintln!(
                "[net] Intel e1000 {:04x}:{:04x}: no PCI MSI capability (polling fallback)",
                d.vendor,
                d.device,
            );
            NicIrqState::disabled()
        }
    };

    Some(NicHw {
        kind: NicKind::E1000,
        name: "Intel e1000",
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
        rx_buf_stride: BUF_SIZE,
        rx_cur: 0,
        tx_cur: 0,
        tx_pending: 0,
        tx_packets: 0,
        rx_packets: 0,
        irq,
    })
}
