use core::sync::atomic::{Ordering, fence};

use cranos_net::nic_regs::{E1000RxDesc, RtlDesc};
use cranos_runtime::net_irq::{
    E1000_IMS_MASK_RX, E1000_REG_ICR, E1000_REG_IMC, E1000_REG_IMS, NicIrqOps,
    RTL8168_INTR_MASK_RX, RTL8168_REG_INTR_MASK, RTL8168_REG_INTR_STATUS, e1000_status_has_rx_irq,
    rtl8168_status_has_rx_irq,
};

use super::mmio::{NicKind, r16, r32, w16, w32};

#[derive(Clone, Copy)]
pub(super) struct NicHwRegView {
    pub(super) kind: NicKind,
    pub(super) mmio: u64,
    pub(super) rx_ring: u64,
    pub(super) rx_cur: usize,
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
