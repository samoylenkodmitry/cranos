use alloc::vec::Vec;

use cranos_runtime::driver_sdk::UsbEndpointDesc;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::XhciDmaPageList;
use cranos_runtime::usb_generic::{
    GENERIC_USB_DMA_BYTES, GenericEp0State, GenericUsbEpState, XferEvent,
};
use cranos_runtime::usb_uvc::UvcDeviceDescriptor;

use super::super::trb::Trb;
use super::pci_ring::{TRB_TYPE_TRANSFER_EVENT, TrbRing};

pub(in crate::xhci) fn trb_to_xfer_event(ev: Trb) -> XferEvent {
    XferEvent {
        slot_id: ((ev.control >> 24) & 0xFF) as u8,
        dci: ((ev.control >> 16) & 0x1F) as u8,
        trb_addr: ev.param,
        cc: ((ev.status >> 24) & 0xFF) as u8,
        residual: (ev.status & 0x00FF_FFFF) as usize,
    }
}

pub(in crate::xhci) fn xfer_event_to_trb(ev: XferEvent) -> Trb {
    Trb {
        param: ev.trb_addr,
        status: ((ev.cc as u32) << 24) | ((ev.residual as u32) & 0x00FF_FFFF),
        control: (TRB_TYPE_TRANSFER_EVENT << 10)
            | ((ev.dci as u32) << 16)
            | ((ev.slot_id as u32) << 24),
    }
}

pub(in crate::xhci) struct GenericUsbEp {
    pub(in crate::xhci) attrs: u8,
    pub(in crate::xhci) burst: u8,
    pub(in crate::xhci) interval: u8,
    pub(in crate::xhci) ring: TrbRing,
    pub(in crate::xhci) dma_phys: u64,
    pub(in crate::xhci) state: GenericUsbEpState,
}

impl GenericUsbEp {
    pub(in crate::xhci) fn complete_in_event(&mut self, ev: XferEvent) -> bool {
        let dma_phys = self.dma_phys;
        self.state.complete_in_event(ev, |keep, buf| {
            let n = keep.min(GENERIC_USB_DMA_BYTES);
            if n > 0 {
                let src = unsafe { core::slice::from_raw_parts(dma_phys as *const u8, n) };
                buf.extend_from_slice(src);
            }
        })
    }

    pub(in crate::xhci) fn descriptor(&self) -> UsbEndpointDesc {
        UsbEndpointDesc {
            ep_addr: self.state.ep_addr,
            attrs: self.attrs,
            mps: self.state.mps,
            burst: self.burst,
            interval: self.interval,
        }
    }
}

pub(in crate::xhci) struct GenericUsbIface {
    pub(in crate::xhci) iface_num: u8,
    pub(in crate::xhci) class: u8,
    pub(in crate::xhci) subclass: u8,
    pub(in crate::xhci) protocol: u8,
    pub(in crate::xhci) endpoints: Vec<Option<GenericUsbEp>>,
}

pub(in crate::xhci) struct GenericUsbDevice {
    pub(in crate::xhci) instance_id: u64,
    pub(in crate::xhci) port: u8,
    pub(in crate::xhci) route: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) speed: u8,
    pub(in crate::xhci) vendor_id: u16,
    pub(in crate::xhci) product_id: u16,
    pub(in crate::xhci) total_alt0_ifaces: u8,
    pub(in crate::xhci) ep0_ring: TrbRing,
    pub(in crate::xhci) ep0_dma_phys: u64,
    pub(in crate::xhci) ep0_state: GenericEp0State,
    pub(in crate::xhci) interfaces: Vec<GenericUsbIface>,
    pub(in crate::xhci) uvc_camera: Option<UvcDeviceDescriptor>,
}

impl GenericUsbDevice {
    pub(in crate::xhci) fn dma_pages(&self) -> XhciDmaPageList {
        let mut pages = XhciDmaPageList::new();
        if self.ep0_dma_phys != 0 {
            pages.push(self.ep0_dma_phys);
        }
        for iface in &self.interfaces {
            for ep in iface.endpoints.iter().flatten() {
                if ep.ring.phys != 0 {
                    pages.push(ep.ring.phys);
                }
                if ep.dma_phys != 0 {
                    pages.push(ep.dma_phys);
                }
            }
        }
        pages
    }
}

pub(in crate::xhci) fn complete_generic_in_on_ifaces(
    slot_id: u8,
    interfaces: &mut [GenericUsbIface],
    ev: Trb,
) -> bool {
    let xfer = trb_to_xfer_event(ev);
    if xfer.slot_id != slot_id {
        return false;
    }
    for iface in interfaces {
        for ep in iface.endpoints.iter_mut().flatten() {
            if ep.state.is_in() && ep.state.dci == xfer.dci {
                let _ = ep.complete_in_event(xfer);
                return true;
            }
        }
    }
    false
}

/// Public discovery summary of an unclaimed nonessential USB interface mediated for Ring-3 drivers.
#[derive(Clone, Debug)]
pub struct GenericUsbSummary {
    pub instance_id: u64,
    pub vendor_id: u16,
    pub product_id: u16,
    pub interface: u8,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub speed: u8,
    pub device_interface_count: u8,
    pub endpoints: Vec<UsbEndpointDesc>,
}

/// Public discovery summary of an attached USB-UVC camera mediated for isolated Ring-3 drivers.
#[derive(Clone, Debug)]
pub struct GenericUvcCameraSummary {
    pub instance_id: u64,
    pub vendor_id: u16,
    pub product_id: u16,
    pub speed: u8,
    pub uvc: UvcDeviceDescriptor,
}
