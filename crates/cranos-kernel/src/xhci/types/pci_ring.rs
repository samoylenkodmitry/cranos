use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::XhciInlineVec;
use cranos_runtime::xhci_quirks::{PCI_VENDOR_INTEL, XhciPciId, should_route_intel_xhci_ports};

use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::super::trb::Trb;

const INTEL_XHCI_USB2PR: u8 = 0xD0;
const INTEL_XHCI_USB2PRM: u8 = 0xD4;
const INTEL_XHCI_USB3_PSSEN: u8 = 0xD8;
const INTEL_XHCI_USB3PRM: u8 = 0xDC;

pub(in crate::xhci) fn route_intel_xhci_ports(pci: &PciXhci, has_intel_ehci: bool) {
    if !should_route_intel_xhci_ports(pci.id, has_intel_ehci) {
        return;
    }
    let usb3_mask = pci_read32(pci.bus, pci.dev, pci.func, INTEL_XHCI_USB3PRM);
    pci_write32(pci.bus, pci.dev, pci.func, INTEL_XHCI_USB3_PSSEN, usb3_mask);
    let usb2_mask = pci_read32(pci.bus, pci.dev, pci.func, INTEL_XHCI_USB2PRM);
    pci_write32(pci.bus, pci.dev, pci.func, INTEL_XHCI_USB2PR, usb2_mask);
    crate::kprintln!(
        "[xhci] Intel PCH {:04x}:{:04x} (sub {:04x}:{:04x}) routed ports to xHCI: usb3={:#x} usb2={:#x}",
        pci.id.vendor,
        pci.id.device,
        pci.id.subsystem_vendor,
        pci.id.subsystem_device,
        usb3_mask,
        usb2_mask
    );
}

#[derive(Clone, Copy)]
pub(in crate::xhci) struct PciXhci {
    pub(in crate::xhci) bus: u8,
    pub(in crate::xhci) dev: u8,
    pub(in crate::xhci) func: u8,
    pub(in crate::xhci) id: XhciPciId,
    pub(in crate::xhci) bar0: u64,
}

pub(in crate::xhci) fn find_all_xhci_pci(
    devices: &[pci::Device],
) -> (XhciInlineVec<PciXhci, 16>, bool) {
    let mut found = XhciInlineVec::<PciXhci, 16>::new();
    let mut has_intel_ehci = false;
    for d in devices {
        if d.class != 0x0C || d.subclass != 0x03 {
            continue;
        }
        if d.prog_if == 0x20 && d.vendor == PCI_VENDOR_INTEL {
            has_intel_ehci = true;
        }
        if d.prog_if != 0x30 || d.bar0_is_io || d.bar0 == 0 {
            continue;
        }
        let subsys = pci_read32(d.bus, d.dev, d.func, 0x2C);
        let cmd = pci_read32(d.bus, d.dev, d.func, 0x04);
        // Enable memory space and bus mastering without clearing status bits.
        pci_write32(d.bus, d.dev, d.func, 0x04, (cmd & 0xFFFF) | 0x06);
        let _ = found.push(PciXhci {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            id: XhciPciId {
                vendor: d.vendor,
                device: d.device,
                subsystem_vendor: subsys as u16,
                subsystem_device: (subsys >> 16) as u16,
            },
            bar0: d.bar0,
        });
    }
    (found, has_intel_ehci)
}

#[repr(C, align(64))]
pub(in crate::xhci) struct ErstEntry {
    pub(in crate::xhci) base: u64,
    pub(in crate::xhci) size: u32,
    pub(in crate::xhci) reserved: u32,
}

pub(in crate::xhci) const TRB_TYPE_NORMAL: u32 = 1;
pub(in crate::xhci) const TRB_TYPE_SETUP: u32 = 2;
pub(in crate::xhci) const TRB_TYPE_DATA: u32 = 3;
pub(in crate::xhci) const TRB_TYPE_STATUS: u32 = 4;
const TRB_TYPE_LINK: u32 = 6;
pub(in crate::xhci) const TRB_TYPE_ENABLE_SLOT: u32 = 9;
pub(in crate::xhci) const TRB_TYPE_DISABLE_SLOT: u32 = 10;
pub(in crate::xhci) const TRB_TYPE_ADDRESS_DEVICE: u32 = 11;
pub(in crate::xhci) const TRB_TYPE_CONFIGURE_EP: u32 = 12;
pub(in crate::xhci) const TRB_TYPE_EVALUATE_CONTEXT: u32 = 13;
pub(in crate::xhci) const TRB_TYPE_RESET_EP: u32 = 14;
pub(in crate::xhci) const TRB_TYPE_STOP_EP: u32 = 15;
pub(in crate::xhci) const TRB_TYPE_SET_TR_DEQ: u32 = 16;
pub(in crate::xhci) const TRB_TYPE_TRANSFER_EVENT: u32 = 32;
pub(in crate::xhci) const TRB_TYPE_CMD_COMPLETION: u32 = 33;

pub(in crate::xhci) const RING_LEN: usize = 64;
pub(in crate::xhci) const EVENT_RING_LEN: usize = 256;

pub(in crate::xhci) struct TrbRing {
    pub(in crate::xhci) phys: u64,
    pub(in crate::xhci) enq: usize,
    pub(in crate::xhci) cycle: bool,
}

impl TrbRing {
    pub(in crate::xhci) fn new() -> Option<Self> {
        let phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)?;
        Some(Self::from_zeroed_page(phys))
    }

    pub(in crate::xhci) fn from_zeroed_page(phys: u64) -> Self {
        Self {
            phys,
            enq: 0,
            cycle: true,
        }
    }

    pub(in crate::xhci) fn push(&mut self, param: u64, status: u32, control_no_cycle: u32) -> u64 {
        let idx = self.enq;
        let ptr = unsafe { (self.phys as *mut Trb).add(idx) };
        let trb_addr = ptr as u64;
        let cyc = u32::from(self.cycle);
        unsafe {
            ptr.write_volatile(Trb {
                param,
                status,
                control: (control_no_cycle & !1) | cyc,
            });
        }
        self.enq += 1;
        if self.enq == RING_LEN - 1 {
            // Preserve the Chain bit when wrapping mid-TD and toggle cycle at ring end.
            let chain = control_no_cycle & (1 << 4);
            let link_ptr = unsafe { (self.phys as *mut Trb).add(RING_LEN - 1) };
            unsafe {
                link_ptr.write_volatile(Trb {
                    param: self.phys,
                    status: 0,
                    control: (TRB_TYPE_LINK << 10) | chain | (1 << 1) | cyc,
                });
            }
            self.enq = 0;
            self.cycle = !self.cycle;
        }
        fence(Ordering::SeqCst);
        trb_addr
    }

    pub(in crate::xhci) fn here(&self) -> u64 {
        (self.phys + (self.enq as u64) * 16) | u64::from(self.cycle)
    }
}

pub(in crate::xhci) fn make_setup(
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    w_len: u16,
) -> u64 {
    (bm_req as u64)
        | ((b_req as u64) << 8)
        | ((w_val as u64) << 16)
        | ((w_idx as u64) << 32)
        | ((w_len as u64) << 48)
}
