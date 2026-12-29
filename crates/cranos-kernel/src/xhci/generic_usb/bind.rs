use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{XhciDmaPageList, xhci_ep_dci};
use cranos_runtime::usb_generic::{GenericEp0State, GenericUsbEpState, ParsedGenericUsb};
use cranos_runtime::usb_uvc::parse_uvc_config;

use crate::kprintln;

use super::super::types::*;
use super::uvc_replay::NEXT_USB_INSTANCE_ID;

impl XhciController {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::xhci) fn bind_generic_usb(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_ring: TrbRing,
        vendor_id: u16,
        product_id: u16,
        parsed: ParsedGenericUsb,
        raw_cfg: &[u8],
    ) -> ProbeOutcome {
        let mut allocated_pages = XhciDmaPageList::new();
        let Some(ep0_dma_phys) = self.alloc_generic_dma_page() else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        allocated_pages.push(ep0_dma_phys);

        let mut interfaces = Vec::with_capacity(parsed.interfaces.len());
        let mut add_flags = 1u32;
        let mut max_entries = 1u32;
        let mut ep_total = 0usize;
        for iface in parsed.interfaces {
            let mut eps = Vec::with_capacity(iface.endpoints.len());
            for ep in iface.endpoints {
                let Some(dci) = xhci_ep_dci(ep.ep_addr) else {
                    continue;
                };
                let Some(ring_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool
                        .release(allocated_pages.as_slice(), true);
                    self.disable_slot(slot_id);
                    return ProbeOutcome::Retryable;
                };
                allocated_pages.push(ring_phys);
                let Some(dma_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool
                        .release(allocated_pages.as_slice(), true);
                    self.disable_slot(slot_id);
                    return ProbeOutcome::Retryable;
                };
                allocated_pages.push(dma_phys);
                add_flags |= 1u32 << dci;
                max_entries = max_entries.max(dci as u32);
                ep_total += 1;
                eps.push(Some(GenericUsbEp {
                    attrs: ep.attrs,
                    burst: ep.burst,
                    interval: ep.interval,
                    ring: TrbRing::from_zeroed_page(ring_phys),
                    dma_phys,
                    state: GenericUsbEpState::new(ep.ep_addr, dci, ep.mps),
                }));
            }
            interfaces.push(GenericUsbIface {
                iface_num: iface.iface_num,
                class: iface.class,
                subclass: iface.subclass,
                protocol: iface.protocol,
                endpoints: eps,
            });
        }
        if ep_total == 0 {
            self.generic_dma_pool
                .release(allocated_pages.as_slice(), true);
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            for iface in &interfaces {
                for ep in iface.endpoints.iter().flatten() {
                    self.write_bulk_ep_ctx(
                        in_ctx,
                        ep.state.dci,
                        ep.state.is_in(),
                        ep.state.mps,
                        ep.burst,
                        ep.ring.phys,
                    );
                }
            }
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            let stopped = self.disable_slot_confirmed(slot_id);
            self.generic_dma_pool
                .release(allocated_pages.as_slice(), stopped);
            return ProbeOutcome::Retryable;
        }

        let uvc_camera = parse_uvc_config(raw_cfg).ok();
        let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        kprintln!(
            "[xhci] Bound mediated USB {:04x}:{:04x} (instance={}) on {:02x}:{:02x}.{} port={} (slot={} speed={} ifaces={} bulk_eps={})",
            vendor_id,
            product_id,
            instance_id,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            interfaces.len(),
            ep_total,
        );
        if let Some(ref uvc) = uvc_camera {
            kprintln!(
                "[xhci] Discovered mediated UVC {} camera {:04x}:{:04x} (instance={} vc_iface={} vs_iface={} formats={})",
                uvc.version.as_str(),
                vendor_id,
                product_id,
                instance_id,
                uvc.vc_interface,
                uvc.vs_interface,
                uvc.formats.len(),
            );
        }

        let dev = GenericUsbDevice {
            instance_id,
            port: route.root_port,
            route: route.route_string,
            slot_id,
            speed: speed as u8,
            vendor_id,
            product_id,
            total_alt0_ifaces: parsed.total_interfaces,
            ep0_ring,
            ep0_dma_phys,
            ep0_state: GenericEp0State::default(),
            interfaces,
            uvc_camera,
        };
        if let Some(empty) = self.generic_usb_devices.iter_mut().find(|s| s.is_none()) {
            *empty = Some(dev);
        } else {
            self.generic_usb_devices.push(Some(dev));
        }
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }
}
