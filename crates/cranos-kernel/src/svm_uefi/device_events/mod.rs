//! The ways from the devices of a UEFI guest to its interrupts, its network and its logs.

mod e1000;
mod nvme_irq;
mod trace;

pub(super) use e1000::{
    apply_e1000_irq, forward_e1000_tx_frame, is_cfc_e1000_write, pump_e1000_rx,
    sync_e1000_pci_write,
};
pub(super) use nvme_irq::NvmeIrqCtx;
pub(super) use trace::push_trace;
