use cranos_net::device::NetDevice;
use cranos_net::nic_regs::{decode_e1000_link_status, decode_rtl8168_link_status};
use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::net_irq::{
    ArmOutcome, E1000_REG_ICR, E1000_REG_IMC, NicIrqState, NicIrqStats, RTL8168_REG_INTR_MASK,
    RTL8168_REG_INTR_STATUS,
};

use crate::cpu;
use crate::kprintln;
use crate::pci::{self, pci_read32};

use super::e1000::configure_e1000_hw;
use super::irq::NicHwRegView;
use super::mmio::{NicKind, ensure_pci_d0, r8, r32, restore_pci_bars_and_enable, w8, w16, w32};
use super::rtl8168::configure_rtl8168_hw;

pub(super) struct NicHw {
    pub(super) kind: NicKind,
    pub(super) name: &'static str,
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) pci_bars: [u32; 6],
    pub(super) vendor: u16,
    pub(super) device: u16,
    pub(super) mmio: u64,
    pub(super) mac: [u8; 6],
    pub(super) rx_ring: u64,
    pub(super) tx_ring: u64,
    pub(super) rx_bufs: u64,
    pub(super) tx_bufs: u64,
    pub(super) rx_buf_stride: usize,
    pub(super) rx_cur: usize,
    pub(super) tx_cur: usize,
    pub(super) tx_pending: usize,
    pub(super) tx_packets: u64,
    pub(super) rx_packets: u64,
    pub(super) irq: NicIrqState,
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
