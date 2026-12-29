use cranos_runtime::driver_sdk::{
    DRV_OP_DMA_REQUEST, DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL, DRV_OP_PCI_CFG_READ,
    DRV_OP_PCI_DMA_INFO, DRV_OP_PCI_DMA_READ, DRV_OP_PCI_DMA_WRITE, DRV_OP_PCI_MMIO_READ,
    DRV_OP_PCI_MMIO_WRITE, DRV_OP_REG_READ, DRV_OP_REG_WRITE, DRV_OP_SVC_POLL_REQ,
    DRV_OP_SVC_REPLY, DRV_OP_USB_BULK_IN, DRV_OP_USB_BULK_OUT, DRV_OP_USB_CONTROL, DRV_OP_USB_DESC,
    DRV_OP_USB_RESET_EP, GrantTable,
};
use cranos_runtime::driver_service::ServiceChannel;
use cranos_runtime::worker::EACCES;

use crate::process::Space;

use super::super::pci_binding::PciDriverBinding;
use super::{core_ops, pci, service_ipc, usb};

#[derive(Clone, Copy)]
pub(super) struct SyscallArgs {
    pub(super) handle_raw: u64,
    pub(super) arg0: u64,
    pub(super) arg1: u64,
}

/// Handles `INT 0x81` `SYS_DRV_OP` for an isolated Ring-3 driver process.
#[allow(clippy::too_many_arguments)]
pub fn handle_syscall(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    service_ipc: Option<&mut ServiceChannel>,
    yield_slice: &mut bool,
    space: &mut Space,
    handle_raw: u64,
    op: u64,
    arg0: u64,
    arg1: u64,
) -> i64 {
    let args = SyscallArgs {
        handle_raw,
        arg0,
        arg1,
    };
    match op {
        DRV_OP_INFO => core_ops::handle_info(grants, space, args),
        DRV_OP_REG_READ => core_ops::handle_reg_read(grants, args),
        DRV_OP_REG_WRITE => core_ops::handle_reg_write(grants, args),
        DRV_OP_IRQ_POLL => core_ops::handle_irq_poll(grants, pci_binding, args),
        DRV_OP_DMA_REQUEST => core_ops::handle_dma_request(grants, pci_binding, args),
        DRV_OP_HID_POLL => core_ops::handle_hid_poll(grants, space, args),
        DRV_OP_USB_DESC => usb::handle_usb_desc(grants, space, args),
        DRV_OP_USB_CONTROL => usb::handle_usb_control(grants, space, args),
        DRV_OP_USB_BULK_OUT => usb::handle_usb_bulk_out(grants, space, args),
        DRV_OP_USB_BULK_IN => usb::handle_usb_bulk_in(grants, space, args),
        DRV_OP_USB_RESET_EP => usb::handle_usb_reset_ep(grants, args),
        DRV_OP_PCI_CFG_READ => pci::handle_pci_cfg_read(grants, pci_binding, args),
        DRV_OP_PCI_MMIO_READ => pci::handle_pci_mmio_read(grants, pci_binding, space, args),
        DRV_OP_PCI_MMIO_WRITE => pci::handle_pci_mmio_write(grants, pci_binding, space, args),
        DRV_OP_PCI_DMA_INFO => pci::handle_pci_dma_info(grants, pci_binding, space, args),
        DRV_OP_PCI_DMA_WRITE => pci::handle_pci_dma_write(grants, pci_binding, space, args),
        DRV_OP_PCI_DMA_READ => pci::handle_pci_dma_read(grants, pci_binding, space, args),
        DRV_OP_SVC_POLL_REQ => {
            service_ipc::handle_svc_poll_req(grants, service_ipc, yield_slice, space, args)
        }
        DRV_OP_SVC_REPLY => service_ipc::handle_svc_reply(grants, service_ipc, space, args),
        _ => {
            grants.record_unauthorized();
            EACCES
        }
    }
}
