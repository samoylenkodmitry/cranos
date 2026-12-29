use core::sync::atomic::{Ordering, fence};

use cranos_runtime::net_irq::{AX200_CSR_INT_ACK_RX, AX200_CSR_INT_MASK_RX, NicIrqOps};

use crate::wifi::regs::{CSR_FH_INT_STATUS, CSR_INT, CSR_INT_MASK, RX_RING_COUNT, RbStatus};

use super::pci_mmio::{r32, w32};

#[derive(Clone, Copy)]
pub(super) struct Ax200IrqRegView {
    pub(super) mmio: u64,
    pub(super) rx_stat_phys: u64,
    pub(super) rx_used_cur: usize,
    pub(super) rfh_primed: bool,
    pub(super) sw_rx_pending: bool,
}

impl NicIrqOps for Ax200IrqRegView {
    fn clear_hw_irq_status(&self) {
        let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
        if fh_int != 0 && fh_int != u32::MAX && (fh_int & 0xFFFF_FFF0) != 0xA5A5_A5A0 {
            w32(self.mmio, CSR_FH_INT_STATUS, fh_int);
        }
        w32(self.mmio, CSR_INT, AX200_CSR_INT_ACK_RX);
    }

    fn mask_hw_rx_irq(&self) {
        w32(self.mmio, CSR_INT_MASK, 0);
        let _ = r32(self.mmio, CSR_INT_MASK);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        w32(self.mmio, CSR_INT_MASK, AX200_CSR_INT_MASK_RX);
        let _ = r32(self.mmio, CSR_INT_MASK);
        fence(Ordering::SeqCst);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        if self.sw_rx_pending {
            return true;
        }
        if !self.rfh_primed {
            return false;
        }
        let closed_rb = unsafe {
            let stat = &*(self.rx_stat_phys as *const RbStatus);
            u16::from_le(core::ptr::read_volatile(core::ptr::addr_of!(
                stat.closed_rb_num
            )))
        };
        fence(Ordering::Acquire);
        let hw_idx = ((closed_rb & 0x0FFF) as usize) & (RX_RING_COUNT - 1);
        hw_idx != self.rx_used_cur
    }
}
