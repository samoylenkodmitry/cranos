//! Bare-metal Realtek RTL8168/8125 and Intel e1000 Gigabit Ethernet DMA drivers.

use alloc::boxed::Box;
use core::sync::atomic::{Ordering, fence};

use cranos_net::device::{BUF_SIZE, NetDevice};
use cranos_net::nic_regs::{
    E1000RxDesc, E1000TxDesc, RING_SIZE, RTL_RX_BUF_LIMIT, RTL_RX_BUF_STRIDE, RtlDesc,
    TX_DOORBELL_BATCH, decode_e1000_link_status, decode_rtl8168_link_status, is_e1000_pci_id,
    is_rtl8168_pci_id,
};
use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::net_irq::{
    ArmOutcome, E1000_IMS_MASK_RX, E1000_ITR_250US, E1000_REG_ICR, E1000_REG_IMC, E1000_REG_IMS,
    E1000_REG_ITR, E1000_REG_RADV, E1000_REG_RDTR, NicIrqOps, NicIrqState, NicIrqStats,
    RTL8168_INTR_MASK_RX, RTL8168_INTR_MITIGATE_IMMEDIATE, RTL8168_REG_INTR_MASK,
    RTL8168_REG_INTR_MITIGATE, RTL8168_REG_INTR_STATUS, e1000_status_has_rx_irq,
    rtl8168_status_has_rx_irq,
};
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

fn read_mmio_bar(bus: u8, dev: u8, func: u8, reg: u8) -> u64 {
    let lo = pci_read32(bus, dev, func, reg);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return 0;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 && reg <= 0x20 {
        pci_read32(bus, dev, func, reg + 4) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

#[inline]
fn r8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}
#[inline]
fn w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}
#[inline]
fn r16(base: u64, off: usize) -> u16 {
    unsafe { ((base as usize + off) as *const u16).read_volatile() }
}
#[inline]
fn w16(base: u64, off: usize, v: u16) {
    unsafe { ((base as usize + off) as *mut u16).write_volatile(v) }
}
#[inline]
fn r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}
#[inline]
fn w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

// ============================================================================
// NIC Drivers: Realtek RTL8168 & Intel e1000
// ============================================================================

#[derive(Clone, Copy)]
enum NicKind {
    Rtl8168,
    E1000,
}

#[derive(Clone, Copy)]
struct NicHwRegView {
    kind: NicKind,
    mmio: u64,
    rx_ring: u64,
    rx_cur: usize,
}

impl NicIrqOps for NicHwRegView {
    fn clear_hw_irq_status(&self) {
        match self.kind {
            NicKind::Rtl8168 => w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF),
            NicKind::E1000 => {
                let _ = r32(self.mmio, E1000_REG_ICR);
            }
        }
    }

    fn mask_hw_rx_irq(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0x0000);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_IMS);
            }
        }
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, RTL8168_INTR_MASK_RX);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMS, E1000_IMS_MASK_RX);
                let _ = r32(self.mmio, E1000_REG_IMS);
            }
        }
        fence(Ordering::SeqCst);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        match self.kind {
            NicKind::Rtl8168 => {
                let desc = unsafe { (self.rx_ring as *const RtlDesc).add(self.rx_cur) };
                let opts1 = unsafe { core::ptr::read_volatile(&(*desc).opts1) };
                (opts1 & (1u32 << 31)) == 0
            }
            NicKind::E1000 => {
                let desc = unsafe { (self.rx_ring as *const E1000RxDesc).add(self.rx_cur) };
                let status = unsafe { core::ptr::read_volatile(&(*desc).status) };
                (status & 0x01) != 0
            }
        }
    }

    fn mask_and_check_rx_irq_cause(&self) -> bool {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0x0000);
                let _ = r16(self.mmio, RTL8168_REG_INTR_MASK);
                let isr = r16(self.mmio, RTL8168_REG_INTR_STATUS);
                w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF);
                rtl8168_status_has_rx_irq(isr) || self.has_pending_rx_descriptor()
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_IMS);
                let icr = r32(self.mmio, E1000_REG_ICR);
                e1000_status_has_rx_irq(icr) || self.has_pending_rx_descriptor()
            }
        }
    }
}

struct NicHw {
    kind: NicKind,
    name: &'static str,
    pci_loc: (u8, u8, u8),
    pci_bars: [u32; 6],
    vendor: u16,
    device: u16,
    mmio: u64,
    mac: [u8; 6],
    rx_ring: u64,
    tx_ring: u64,
    rx_bufs: u64,
    tx_bufs: u64,
    rx_buf_stride: usize,
    rx_cur: usize,
    tx_cur: usize,
    tx_pending: usize,
    tx_packets: u64,
    rx_packets: u64,
    irq: NicIrqState,
}

fn read_pci_bars(bus: u8, dev: u8, func: u8) -> [u32; 6] {
    let mut bars = [0u32; 6];
    for (i, slot) in bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    bars
}

fn restore_pci_bars_and_enable(bus: u8, dev: u8, func: u8, bars: &[u32; 6]) {
    for (i, &saved) in bars.iter().enumerate() {
        if saved == 0 || saved == 0xFFFF_FFFF {
            continue;
        }
        let reg = 0x10 + (i as u8) * 4;
        let cur = pci_read32(bus, dev, func, reg);
        if (cur & !0xF) == 0 {
            pci_write32(bus, dev, func, reg, saved);
        }
    }
    let cmd = pci_read32(bus, dev, func, 0x04) & 0xFFFF;
    pci_write32(bus, dev, func, 0x04, (cmd | 0x06) | (1 << 10));
}

impl NicHw {
    fn link_status(&self) -> (bool, u32, bool) {
        match self.kind {
            NicKind::Rtl8168 => decode_rtl8168_link_status(r8(self.mmio, 0x6C)),
            NicKind::E1000 => decode_e1000_link_status(r32(self.mmio, 0x0008)),
        }
    }

    fn set_promisc(&self, enable: bool) {
        match self.kind {
            NicKind::Rtl8168 => {
                let mut rcr = r32(self.mmio, 0x44);
                if enable {
                    rcr |= 0x01;
                } else {
                    rcr &= !0x01;
                }
                w32(self.mmio, 0x44, rcr);
            }
            NicKind::E1000 => {
                let mut rctl = r32(self.mmio, 0x0100);
                if enable {
                    rctl |= (1 << 3) | (1 << 4); // UPE | MPE
                } else {
                    rctl &= !((1 << 3) | (1 << 4));
                }
                w32(self.mmio, 0x0100, rctl);
            }
        }
    }

    fn flush_tx(&mut self) {
        if self.tx_pending == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        match self.kind {
            NicKind::Rtl8168 => w8(self.mmio, 0x38, 0x40), // NPQ TX doorbell
            NicKind::E1000 => w32(self.mmio, 0x3818, self.tx_cur as u32), // TDT
        }
        self.tx_pending = 0;
    }

    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        if frame.len() < 14 || frame.len() > 1518 {
            return false;
        }
        let send_len = frame.len().max(60);
        match self.kind {
            NicKind::Rtl8168 => {
                let desc = unsafe { (self.tx_ring as *mut RtlDesc).add(self.tx_cur) };
                if (unsafe { core::ptr::read_volatile(&(*desc).opts1) } & (1u32 << 31)) != 0 {
                    // Never spin-wait on Core 0 when the TX ring is full; flush pending frames
                    // and let `send_queued` resume on the next poll without stalling the desktop.
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    let eor = if self.tx_cur + 1 == RING_SIZE {
                        1u32 << 30
                    } else {
                        0
                    };
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf as u64);
                    fence(Ordering::Release);
                    // OWN (31) | EOR (30) | FS (29) | LS (28) | len
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | (1u32 << 29) | (1u32 << 28) | (send_len as u32),
                    );
                }
                self.tx_cur = (self.tx_cur + 1) % RING_SIZE;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
            NicKind::E1000 => {
                let next_cur = (self.tx_cur + 1) % RING_SIZE;
                let desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(self.tx_cur) };
                let next_desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(next_cur) };
                // Leave one sentinel descriptor free so TDT never wraps onto TDH.
                if (unsafe { core::ptr::read_volatile(&(*desc).status) } & 0x01) == 0
                    || (unsafe { core::ptr::read_volatile(&(*next_desc).status) } & 0x01) == 0
                {
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    desc.write_volatile(E1000TxDesc {
                        addr: buf as u64,
                        length: send_len as u16,
                        cso: 0,
                        cmd: 0x0B, // EOP | IFCS | RS
                        status: 0,
                        css: 0,
                        special: 0,
                    });
                }
                self.tx_cur = next_cur;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
        }
    }

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        if !self.send_frame_queued(frame) {
            return false;
        }
        self.flush_tx();
        true
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        match self.kind {
            NicKind::Rtl8168 => {
                // Check descriptor ownership in host RAM first to avoid non-posted PCIe MMIO reads
                // on every idle RX poll.
                let desc = unsafe { (self.rx_ring as *mut RtlDesc).add(self.rx_cur) };
                let opts1 = unsafe { core::ptr::read_volatile(&(*desc).opts1) };
                if (opts1 & (1u32 << 31)) != 0 {
                    return None; // Still owned by NIC
                }
                let isr = r16(self.mmio, 0x3E);
                if isr != 0 {
                    w16(self.mmio, 0x3E, isr);
                }
                let has_err = (opts1 & (1u32 << 21)) != 0;
                let raw_len = (opts1 & 0x3FFF) as usize;
                let copy_len = if !has_err && raw_len >= 18 {
                    (raw_len - 4).min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf =
                        (self.rx_bufs as usize + self.rx_cur * self.rx_buf_stride) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let eor = if self.rx_cur + 1 == RING_SIZE {
                    1u32 << 30
                } else {
                    0
                };
                let buf_addr = self.rx_bufs + (self.rx_cur * self.rx_buf_stride) as u64;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf_addr);
                    fence(Ordering::SeqCst);
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | RTL_RX_BUF_LIMIT,
                    );
                }
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
            NicKind::E1000 => {
                let desc = unsafe { (self.rx_ring as *mut E1000RxDesc).add(self.rx_cur) };
                let status = unsafe { core::ptr::read_volatile(&(*desc).status) };
                if (status & 0x01) == 0 {
                    return None;
                }
                let raw_len = unsafe { core::ptr::read_volatile(&(*desc).length) } as usize;
                let copy_len = if (14..=BUF_SIZE).contains(&raw_len) {
                    raw_len.min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf = (self.rx_bufs as usize + self.rx_cur * BUF_SIZE) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let old_cur = self.rx_cur;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).status, 0);
                }
                fence(Ordering::SeqCst);
                w32(self.mmio, 0x2818, old_cur as u32); // RDT
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
        }
    }

    fn irq_reg_view(&self) -> NicHwRegView {
        NicHwRegView {
            kind: self.kind,
            mmio: self.mmio,
            rx_ring: self.rx_ring,
            rx_cur: self.rx_cur,
        }
    }

    fn shutdown_dma(&self) {
        match self.kind {
            NicKind::Rtl8168 => {
                w16(self.mmio, RTL8168_REG_INTR_MASK, 0);
                w16(self.mmio, RTL8168_REG_INTR_STATUS, 0xFFFF);
                w8(self.mmio, 0x37, 0); // ChipCmd = 0 (disable RX/TX DMA)
            }
            NicKind::E1000 => {
                w32(self.mmio, E1000_REG_IMC, u32::MAX);
                let _ = r32(self.mmio, E1000_REG_ICR);
                w32(self.mmio, 0x0100, 0); // RCTL
                w32(self.mmio, 0x0400, 0); // TCTL
            }
        }
        pci::disable_msi(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2);
        cpu::busy_wait_us(2_000);
        pci::pci_disable_bus_master(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2);
    }
}

impl NetDevice for NicHw {
    fn driver_name(&self) -> &'static str {
        self.name
    }

    fn link_kind(&self) -> LinkKind {
        LinkKind::Ethernet
    }

    fn pci_loc(&self) -> (u8, u8, u8) {
        self.pci_loc
    }

    fn pci_ids(&self) -> (u16, u16) {
        (self.vendor, self.device)
    }

    fn mmio_base(&self) -> u64 {
        self.mmio
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link_status(&self) -> (bool, u32, bool) {
        NicHw::link_status(self)
    }

    fn set_promisc(&self, enable: bool) {
        NicHw::set_promisc(self, enable);
    }

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        NicHw::send_frame(self, frame)
    }

    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        NicHw::send_frame_queued(self, frame)
    }

    fn flush_tx(&mut self) {
        NicHw::flush_tx(self);
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        NicHw::recv_frame(self, out)
    }

    fn counters(&self) -> (u64, u64) {
        (self.tx_packets, self.rx_packets)
    }

    fn irq_stats(&self) -> NicIrqStats {
        self.irq.stats()
    }

    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        let view = self.irq_reg_view();
        self.irq.arm_for_idle(&view)
    }

    fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        let view = self.irq_reg_view();
        self.irq.disarm_on_shared_wake(&view, irq_fired)
    }

    fn suspend_rx_irq(&mut self) {
        let view = self.irq_reg_view();
        self.irq.on_suspend(&view);
    }

    fn shutdown_dma(&self) {
        NicHw::shutdown_dma(self);
    }

    fn resume_dma(&mut self, pml4_phys: u64) -> bool {
        let (bus, dev, func) = self.pci_loc;
        if pci_read32(bus, dev, func, 0) as u16 != self.vendor {
            return false;
        }
        match self.kind {
            NicKind::Rtl8168 => {
                ensure_pci_d0(bus, dev, func);
                restore_pci_bars_and_enable(bus, dev, func, &self.pci_bars);
                cpu::set_identity_range_cache_attr(
                    pml4_phys,
                    self.mmio,
                    16 * 1024,
                    cpu::PAT_UC_BITS,
                );
                if !configure_rtl8168_hw(
                    self.mmio,
                    self.rx_ring,
                    self.tx_ring,
                    self.rx_bufs,
                    self.tx_bufs,
                ) {
                    return false;
                }
            }
            NicKind::E1000 => {
                ensure_pci_d0(bus, dev, func);
                restore_pci_bars_and_enable(bus, dev, func, &self.pci_bars);
                cpu::set_identity_range_cache_attr(
                    pml4_phys,
                    self.mmio,
                    128 * 1024,
                    cpu::PAT_UC_BITS,
                );
                configure_e1000_hw(
                    self.mmio,
                    &self.mac,
                    self.rx_ring,
                    self.tx_ring,
                    self.rx_bufs,
                    self.tx_bufs,
                );
            }
        }
        self.rx_cur = 0;
        self.tx_cur = 0;
        self.tx_pending = 0;
        let restored_msi = pci::enable_msi(
            bus,
            dev,
            func,
            crate::idt::NET_RX_IRQ_VECTOR,
            crate::smp::bsp_apic_id(),
        );
        let view = self.irq_reg_view();
        self.irq.on_resume(restored_msi, &view);
        if let Some(info) = restored_msi {
            kprintln!(
                "[net] {} S3 resume MSI restored (cap={:#x} 64bit={} vec={:#x} apic={})",
                self.name,
                info.cap_offset,
                info.is_64bit,
                info.vector,
                info.dest_apic_id,
            );
        }
        true
    }
}

fn rtl_phy_read(mmio: u64, reg: u8) -> Option<u16> {
    w32(mmio, 0x60, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x60);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

fn rtl_phy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x60,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x60) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_gphy_ocp_read(mmio: u64, reg: u32) -> Option<u16> {
    w32(mmio, 0xB8, reg << 15);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0xB8);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

fn rtl_gphy_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB8, 0x8000_0000 | (reg << 15) | (data as u32));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0xB8) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_mac_ocp_read(mmio: u64, reg: u32) -> u16 {
    w32(mmio, 0xB0, reg << 15);
    (r32(mmio, 0xB0) & 0xFFFF) as u16
}

fn rtl_mac_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB0, 0x8000_0000 | (reg << 15) | (data as u32));
}

fn rtl_mac_ocp_modify(mmio: u64, reg: u32, clear: u16, set: u16) {
    let cur = rtl_mac_ocp_read(mmio, reg);
    rtl_mac_ocp_write(mmio, reg, (cur & !clear) | set);
}

fn rtl_eri_read(mmio: u64, addr: u32) -> u32 {
    w32(mmio, 0x74, (0xF << 12) | (addr & 0x0FFF));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) != 0 {
            return r32(mmio, 0x70);
        }
        core::hint::spin_loop();
    }
    0
}

fn rtl_eri_write(mmio: u64, addr: u32, byte_mask: u32, val: u32) {
    w32(mmio, 0x70, val);
    w32(
        mmio,
        0x74,
        0x8000_0000 | ((byte_mask & 0xF) << 12) | (addr & 0x0FFF),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_wait_ll_share_fifo_ready(mmio: u64) {
    let dl = cpu::now_nanos() + 10_000_000;
    while cpu::now_nanos() < dl {
        if (r8(mmio, 0xD3) & 0x02) != 0 {
            break;
        }
        cpu::busy_wait_us(100);
    }
}

fn ensure_pci_d0(bus: u8, dev: u8, func: u8) {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return;
    }
    let mut cap = (pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..16 {
        if cap < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, cap);
        if (hdr & 0xFF) == 0x01 {
            let pmcsr = pci_read32(bus, dev, func, cap + 4);
            if (pmcsr & 0x03) != 0 {
                pci_write32(bus, dev, func, cap + 4, (pmcsr & !0x03) | (1 << 15));
                cpu::busy_wait_us(12_000);
            }
            break;
        }
        cap = ((hdr >> 8) & 0xFC) as u8;
    }
}

fn rtl_ephy_read(mmio: u64, reg: u8) -> u16 {
    w32(mmio, 0x80, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x80);
        if (v & 0x8000_0000) != 0 {
            return (v & 0xFFFF) as u16;
        }
        core::hint::spin_loop();
    }
    0xFFFF
}

fn rtl_ephy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x80,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x80) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    cpu::busy_wait_us(10);
}

fn rtl8411b_fix_phy_down(mmio: u64) {
    const FIX_DATA: &[u16] = &[
        0xe008, 0xe00a, 0xe00c, 0xe00e, 0xe027, 0xe04f, 0xe05e, 0xe065, 0xc602, 0xbe00, 0x0000,
        0xc502, 0xbd00, 0x074c, 0xc302, 0xbb00, 0x080a, 0x6420, 0x48c2, 0x8c20, 0xc516, 0x64a4,
        0x49c0, 0xf009, 0x74a2, 0x8ca5, 0x74a0, 0xc50e, 0x9ca2, 0x1c11, 0x9ca0, 0xe006, 0x74f8,
        0x48c4, 0x8cf8, 0xc404, 0xbc00, 0xc403, 0xbc00, 0x0bf2, 0x0c0a, 0xe434, 0xd3c0, 0x49d9,
        0xf01f, 0xc526, 0x64a5, 0x1400, 0xf007, 0x0c01, 0x8ca5, 0x1c15, 0xc51b, 0x9ca0, 0xe013,
        0xc519, 0x74a0, 0x48c4, 0x8ca0, 0xc516, 0x74a4, 0x48c8, 0x48ca, 0x9ca4, 0xc512, 0x1b00,
        0x9ba0, 0x1b1c, 0x483f, 0x9ba2, 0x1b04, 0xc508, 0x9ba0, 0xc505, 0xbd00, 0xc502, 0xbd00,
        0x0300, 0x051e, 0xe434, 0xe018, 0xe092, 0xde20, 0xd3c0, 0xc50f, 0x76a4, 0x49e3, 0xf007,
        0x49c0, 0xf103, 0xc607, 0xbe00, 0xc606, 0xbe00, 0xc602, 0xbe00, 0x0c4c, 0x0c28, 0x0c2c,
        0xdc00, 0xc707, 0x1d00, 0x8de2, 0x48c1, 0xc502, 0xbd00, 0x00aa, 0xe0c0, 0xc502, 0xbd00,
        0x0132,
    ];
    for reg in (0xFC28u32..=0xFC36).step_by(2) {
        rtl_mac_ocp_write(mmio, reg, 0x0000);
    }
    cpu::busy_wait_us(3_000);
    rtl_mac_ocp_write(mmio, 0xFC26, 0x0000);
    for (i, &w) in FIX_DATA.iter().enumerate() {
        rtl_mac_ocp_write(mmio, 0xF800 + (i as u32) * 2, w);
    }
    rtl_mac_ocp_write(mmio, 0xFC26, 0x8000);
    rtl_mac_ocp_write(mmio, 0xFC2A, 0x0743);
    rtl_mac_ocp_write(mmio, 0xFC2C, 0x0801);
    rtl_mac_ocp_write(mmio, 0xFC2E, 0x0BE9);
    rtl_mac_ocp_write(mmio, 0xFC30, 0x02FD);
    rtl_mac_ocp_write(mmio, 0xFC32, 0x0C25);
    rtl_mac_ocp_write(mmio, 0xFC34, 0x00A9);
    rtl_mac_ocp_write(mmio, 0xFC36, 0x012D);
}

fn configure_rtl8168_hw(mmio: u64, rx_ring: u64, tx_ring: u64, rx_bufs: u64, tx_bufs: u64) -> bool {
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

fn init_rtl8168(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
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

fn configure_e1000_hw(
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

fn init_e1000(pml4_phys: u64, d: &pci::Device) -> Option<NicHw> {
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

pub(super) fn probe_pci_nic(pml4_phys: u64, d: &pci::Device) -> Option<Box<dyn NetDevice>> {
    if is_rtl8168_pci_id(d.vendor, d.device) {
        init_rtl8168(pml4_phys, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
    } else if is_e1000_pci_id(d.vendor, d.device) {
        init_e1000(pml4_phys, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
    } else {
        None
    }
}
