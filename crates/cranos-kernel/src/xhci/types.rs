use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::driver_sdk::UsbEndpointDesc;
use cranos_runtime::hda_xhci_hotpath::{
    XhciSlotDispatch, adb_rx_prepare_append, format_usb_port_into,
};
use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::XhciInlineVec;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{XhciDmaPageList, xhci_hub_port_changed};
use cranos_runtime::usb_generic::{
    GENERIC_USB_DMA_BYTES, GenericDmaPool, GenericEp0State, GenericUsbEpState, XferEvent,
};
use cranos_runtime::usb_hub::{Port, Position};
use cranos_runtime::usb_uvc::UvcDeviceDescriptor;
use cranos_runtime::xhci_quirks::{PCI_VENDOR_INTEL, XhciPciId, should_route_intel_xhci_ports};

use crate::input;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::storage::{Memory, Stick};
use super::trb::Trb;

pub(super) const INTEL_XHCI_USB2PR: u8 = 0xD0;
pub(super) const INTEL_XHCI_USB2PRM: u8 = 0xD4;
pub(super) const INTEL_XHCI_USB3_PSSEN: u8 = 0xD8;
pub(super) const INTEL_XHCI_USB3PRM: u8 = 0xDC;

pub(super) fn route_intel_xhci_ports(pci: &PciXhci, has_intel_ehci: bool) {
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
pub(super) struct PciXhci {
    pub(super) bus: u8,
    pub(super) dev: u8,
    pub(super) func: u8,
    pub(super) id: XhciPciId,
    pub(super) bar0: u64,
}

pub(super) fn find_all_xhci_pci(devices: &[pci::Device]) -> (XhciInlineVec<PciXhci, 16>, bool) {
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
pub(super) struct ErstEntry {
    pub(super) base: u64,
    pub(super) size: u32,
    pub(super) reserved: u32,
}

pub(super) const TRB_TYPE_NORMAL: u32 = 1;
pub(super) const TRB_TYPE_SETUP: u32 = 2;
pub(super) const TRB_TYPE_DATA: u32 = 3;
pub(super) const TRB_TYPE_STATUS: u32 = 4;
pub(super) const TRB_TYPE_LINK: u32 = 6;
pub(super) const TRB_TYPE_ENABLE_SLOT: u32 = 9;
pub(super) const TRB_TYPE_DISABLE_SLOT: u32 = 10;
pub(super) const TRB_TYPE_ADDRESS_DEVICE: u32 = 11;
pub(super) const TRB_TYPE_CONFIGURE_EP: u32 = 12;
pub(super) const TRB_TYPE_EVALUATE_CONTEXT: u32 = 13;
pub(super) const TRB_TYPE_RESET_EP: u32 = 14;
pub(super) const TRB_TYPE_STOP_EP: u32 = 15;
pub(super) const TRB_TYPE_SET_TR_DEQ: u32 = 16;
pub(super) const TRB_TYPE_TRANSFER_EVENT: u32 = 32;
pub(super) const TRB_TYPE_CMD_COMPLETION: u32 = 33;

pub(super) const MAX_PORTS_TRACKED: usize = 64;
pub(super) const MAX_HUB_DEPTH: u8 = 3;

#[derive(Clone, Copy)]
pub(super) struct UsbRoute {
    pub(super) root_port: u8,
    pub(super) route_string: u32,
    pub(super) depth: u8,
    pub(super) tt_slot: u8,
    pub(super) tt_port: u8,
}

impl UsbRoute {
    pub(super) fn root(port: u8) -> Self {
        Self {
            root_port: port,
            route_string: 0,
            depth: 0,
            tt_slot: 0,
            tt_port: 0,
        }
    }

    pub(super) fn child(
        self,
        hub_port: u8,
        hub_slot: u8,
        hub_speed: u32,
        child_speed: u32,
    ) -> Self {
        let shift = (self.depth as u32) * 4;
        let route_string = self.route_string | ((hub_port.min(15) as u32) << shift);
        let (tt_slot, tt_port) = if child_speed == 1 || child_speed == 2 {
            if hub_speed == 3 {
                (hub_slot, hub_port)
            } else {
                (self.tt_slot, self.tt_port)
            }
        } else {
            (0, 0)
        };
        Self {
            root_port: self.root_port,
            route_string,
            depth: self.depth + 1,
            tt_slot,
            tt_port,
        }
    }

    pub(super) const fn position(self) -> Position {
        Position {
            root_port: self.root_port,
            route: self.route_string,
        }
    }
}

pub(super) struct HubTarget {
    pub(super) route: UsbRoute,
    pub(super) speed: u32,
    pub(super) slot_id: u8,
    pub(super) dev_ctx: u64,
    pub(super) in_ctx: u64,
    pub(super) desc_buf: u64,
    pub(super) intr_ep: Option<(u8, u16, u8)>,
}

pub(super) const HUB_CHANGES_AT: u64 = 1024;

pub(super) struct HubChanges {
    pub(super) dci: u8,
    pub(super) len: u32,
    pub(super) ring: TrbRing,
    pub(super) listens: bool,
}

pub(super) struct Hub {
    pub(super) route: UsbRoute,
    pub(super) speed: u32,
    pub(super) slot_id: u8,
    pub(super) ep0_ring: Option<TrbRing>,
    pub(super) buf: u64,
    pub(super) changes: Option<HubChanges>,
    pub(super) ports: Vec<Port>,
    pub(super) has_news: bool,
    pub(super) next_look: u64,
    pub(super) faults: u8,
}

impl Hub {
    pub(super) fn hear(&mut self, slot_id: u8, dci: u8, code: u32, rest: usize) -> bool {
        if self.slot_id != slot_id
            || self
                .changes
                .as_ref()
                .is_none_or(|changes| changes.dci != dci)
        {
            return false;
        }
        if !matches!(code, 1 | 13) {
            // The driver looks at the ports from time to time now.
            self.changes = None;
            return true;
        }
        let Some(changes) = &mut self.changes else {
            return true;
        };
        changes.listens = false;
        let len = (changes.len as usize).saturating_sub(rest);
        let bits =
            unsafe { core::slice::from_raw_parts((self.buf + HUB_CHANGES_AT) as *const u8, len) };
        self.has_news |= xhci_hub_port_changed(bits, 0);
        self.ports
            .iter_mut()
            .enumerate()
            .filter(|(index, _)| xhci_hub_port_changed(bits, index + 1))
            .for_each(|(_, port)| port.has_news());
        true
    }
}

/// Formats a root hub port and optional xHCI 20-bit downstream hub route (for example `"1.2"`).
pub fn format_port(port: u8, route: u32) -> String {
    let mut buf = [0u8; 24];
    String::from(format_usb_port_into(port, route, &mut buf))
}

pub(super) const RING_LEN: usize = 64;
pub(super) const EVENT_RING_LEN: usize = 256;

pub(super) struct TrbRing {
    pub(super) phys: u64,
    pub(super) enq: usize,
    pub(super) cycle: bool,
}

impl TrbRing {
    pub(super) fn new() -> Option<Self> {
        let phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)?;
        Some(Self::from_zeroed_page(phys))
    }

    pub(super) fn from_zeroed_page(phys: u64) -> Self {
        Self {
            phys,
            enq: 0,
            cycle: true,
        }
    }

    pub(super) fn push(&mut self, param: u64, status: u32, control_no_cycle: u32) -> u64 {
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

    pub(super) fn here(&self) -> u64 {
        (self.phys + (self.enq as u64) * 16) | u64::from(self.cycle)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HidKind {
    Keyboard,
    Mouse,
    Wheel(MouseReport),
    AbsMouse,
    Generic {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    },
}

pub(super) const HID_IN_SLOTS: usize = 16;

pub(super) struct Lights {
    pub(super) ep0_ring: TrbRing,
    pub(super) interface: u8,
    pub(super) report: u64,
    pub(super) shown: Option<u8>,
    pub(super) sending: Option<(u64, u8)>,
    pub(super) refused: bool,
}

pub(super) struct HidDevice {
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) slot_id: u8,
    pub(super) dci: u8,
    pub(super) kind: HidKind,
    pub(super) mps: u16,
    pub(super) report_len: u16,
    pub(super) ring: TrbRing,
    pub(super) buf_phys: u64,
    pub(super) rx_head: usize,
    pub(super) rx_tail: usize,
    pub(super) prev_keys: [u8; 6],
    pub(super) prev_mods: u8,
    pub(super) prev_mouse_btns: u8,
    pub(super) events: u64,
    pub(super) errors: u32,
    pub(super) halted: bool,
    pub(super) lights: Option<Lights>,
}

impl HidDevice {
    pub(super) fn release_keys(&self) {
        if self.kind != HidKind::Keyboard {
            return;
        }
        for &key in self.prev_keys.iter().filter(|&&key| key >= 4) {
            input::push_key(key, false);
        }
        if self.prev_mods != 0 {
            input::push_modifiers(0);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProbeOutcome {
    Bound(u8), // bound slot_id
    NonHid,    // enumerated successfully, not a HID keyboard/mouse
    Retryable, // transient USB/power-up failure; retry after debounce
    Empty,     // port disconnected
}

/// Descriptor summary captured for any USB device connected to an xHCI port or hub.
#[derive(Clone, Debug)]
pub struct UsbDeviceInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub speed: u8,
    pub vendor: u16,
    pub product: u16,
    pub bcd_usb: u16,
    pub dev_class: u8,
    pub dev_subclass: u8,
    pub dev_proto: u8,
    pub interfaces: Vec<(u8, u8, u8, u8)>,
    pub endpoints: Vec<(u8, u8, u16, u8)>,
}

pub(super) const ADB_BOUNCE_BYTES: usize = 65_536;
pub(super) const ADB_OUT_DMA_OFFSET: u64 = 32_768;
pub(super) const ADB_IN_XFER_BYTES: u32 = 4096;
pub(super) const ADB_MAX_BUFFERED_RX: usize = 256 * 1024;
pub(super) const NCM_RX_SLOTS: usize = 8;
pub(super) const NCM_TX_SLOTS: usize = 8;
pub(super) const NCM_SLOT_BYTES: usize = cranos_runtime::usb_ncm::DEFAULT_NTB_SIZE;

#[derive(Clone, Copy)]
pub(super) struct UsbDeviceMeta {
    pub(super) vendor: u16,
    pub(super) product: u16,
    pub(super) serial_str_idx: u8,
}

pub(super) struct UsbDeviceBindCtx {
    pub(super) route: UsbRoute,
    pub(super) speed: u32,
    pub(super) slot_id: u8,
    pub(super) dev_ctx: u64,
    pub(super) in_ctx: u64,
    pub(super) desc_buf: u64,
    pub(super) ep0_ring: TrbRing,
    pub(super) meta: UsbDeviceMeta,
}

/// Metadata for an attached USB Android Debug Bridge (ADB) interface.
#[derive(Clone, Debug)]
pub struct AdbDeviceInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub vendor: u16,
    pub product: u16,
    pub serial: String,
    pub in_mps: u16,
    pub out_mps: u16,
    pub composite_ncm: bool,
}

pub(super) struct AdbDevice {
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) slot_id: u8,
    pub(super) vendor: u16,
    pub(super) product: u16,
    pub(super) serial: String,
    pub(super) in_ep: u8,
    pub(super) in_dci: u8,
    pub(super) in_mps: u16,
    pub(super) out_ep: u8,
    pub(super) out_dci: u8,
    pub(super) out_mps: u16,
    pub(super) ep0_ring: Option<TrbRing>,
    pub(super) in_ring: TrbRing,
    pub(super) out_ring: TrbRing,
    pub(super) in_dma_phys: u64,
    pub(super) out_dma_phys: u64,
    pub(super) in_pending: bool,
    pub(super) in_halted: bool,
    pub(super) in_last_err: u32,
    pub(super) in_zlp_seen: bool,
    pub(super) rx_buf: Vec<u8>,
    pub(super) rx_pos: usize,
    pub(super) composite_ncm: bool,
}

impl AdbDevice {
    pub(super) fn take_buffered(&mut self, dst: &mut [u8]) -> usize {
        if self.rx_pos >= self.rx_buf.len() || dst.is_empty() {
            return 0;
        }
        let avail = self.rx_buf.len() - self.rx_pos;
        let n = avail.min(dst.len());
        dst[..n].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + n]);
        self.rx_pos += n;
        if self.rx_pos == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_pos = 0;
        }
        n
    }

    pub(super) fn clear_rx(&mut self) {
        self.rx_buf.clear();
        self.rx_pos = 0;
        self.in_zlp_seen = false;
        self.in_last_err = 0;
    }

    pub(super) fn complete_in_event(&mut self, ev: Trb) {
        self.in_pending = false;
        let cc = (ev.status >> 24) & 0xFF;
        let residual = (ev.status & 0x00FF_FFFF) as usize;
        if cc == 1 || cc == 13 {
            let got = (ADB_IN_XFER_BYTES as usize).saturating_sub(residual);
            if got > 0 {
                let keep = adb_rx_prepare_append(
                    &mut self.rx_buf,
                    &mut self.rx_pos,
                    got,
                    ADB_MAX_BUFFERED_RX,
                );
                if keep > 0 {
                    let src =
                        unsafe { core::slice::from_raw_parts(self.in_dma_phys as *const u8, keep) };
                    self.rx_buf.extend_from_slice(src);
                }
            } else {
                self.in_zlp_seen = true;
            }
        } else if !matches!(cc, 26..=28) {
            kprintln!(
                "[xhci] ADB IN slot={} dci={} err cc={}",
                self.slot_id,
                self.in_dci,
                cc
            );
            self.in_last_err = cc;
            if matches!(cc, 3 | 4 | 6) {
                self.in_halted = true;
            }
        }
    }
}

pub(super) struct NcmDevice {
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) slot_id: u8,
    pub(super) in_ep: u8,
    pub(super) in_dci: u8,
    pub(super) out_ep: u8,
    pub(super) out_dci: u8,
    pub(super) out_mps: u16,
    pub(super) in_ntb_size: u32,
    pub(super) params: cranos_runtime::usb_ncm::NtbParams,
    pub(super) ep0_ring: TrbRing,
    pub(super) in_ring: TrbRing,
    pub(super) out_ring: TrbRing,
    pub(super) rx_buf_phys: u64,
    pub(super) tx_buf_phys: u64,
    pub(super) rx_head: usize,
    pub(super) rx_tail: usize,
    pub(super) tx_tail: usize,
    pub(super) tx_in_flight: usize,
    pub(super) tx_seq: u16,
    pub(super) rx_errors: u32,
    pub(super) tx_errors: u32,
    pub(super) in_halted: bool,
    pub(super) out_halted: bool,
}

pub(super) fn trb_to_xfer_event(ev: Trb) -> XferEvent {
    XferEvent {
        slot_id: ((ev.control >> 24) & 0xFF) as u8,
        dci: ((ev.control >> 16) & 0x1F) as u8,
        trb_addr: ev.param,
        cc: ((ev.status >> 24) & 0xFF) as u8,
        residual: (ev.status & 0x00FF_FFFF) as usize,
    }
}

pub(super) fn xfer_event_to_trb(ev: XferEvent) -> Trb {
    Trb {
        param: ev.trb_addr,
        status: ((ev.cc as u32) << 24) | ((ev.residual as u32) & 0x00FF_FFFF),
        control: (TRB_TYPE_TRANSFER_EVENT << 10)
            | ((ev.dci as u32) << 16)
            | ((ev.slot_id as u32) << 24),
    }
}

pub(super) struct GenericUsbEp {
    pub(super) attrs: u8,
    pub(super) burst: u8,
    pub(super) interval: u8,
    pub(super) ring: TrbRing,
    pub(super) dma_phys: u64,
    pub(super) state: GenericUsbEpState,
}

impl GenericUsbEp {
    pub(super) fn complete_in_event(&mut self, ev: XferEvent) -> bool {
        let dma_phys = self.dma_phys;
        self.state.complete_in_event(ev, |keep, buf| {
            let n = keep.min(GENERIC_USB_DMA_BYTES);
            if n > 0 {
                let src = unsafe { core::slice::from_raw_parts(dma_phys as *const u8, n) };
                buf.extend_from_slice(src);
            }
        })
    }

    pub(super) fn descriptor(&self) -> UsbEndpointDesc {
        UsbEndpointDesc {
            ep_addr: self.state.ep_addr,
            attrs: self.attrs,
            mps: self.state.mps,
            burst: self.burst,
            interval: self.interval,
        }
    }
}

pub(super) struct GenericUsbIface {
    pub(super) iface_num: u8,
    pub(super) class: u8,
    pub(super) subclass: u8,
    pub(super) protocol: u8,
    pub(super) endpoints: Vec<Option<GenericUsbEp>>,
}

pub(super) struct GenericUsbDevice {
    pub(super) instance_id: u64,
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) slot_id: u8,
    pub(super) speed: u8,
    pub(super) vendor_id: u16,
    pub(super) product_id: u16,
    pub(super) total_alt0_ifaces: u8,
    pub(super) ep0_ring: TrbRing,
    pub(super) ep0_dma_phys: u64,
    pub(super) ep0_state: GenericEp0State,
    pub(super) interfaces: Vec<GenericUsbIface>,
    pub(super) uvc_camera: Option<UvcDeviceDescriptor>,
}

impl GenericUsbDevice {
    pub(super) fn dma_pages(&self) -> XhciDmaPageList {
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

pub(super) fn complete_generic_in_on_ifaces(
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

pub(super) struct XhciController {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) cap_base: u64,
    pub(super) op_base: u64,
    pub(super) db_base: u64,
    pub(super) rt_base: u64,
    pub(super) ctx_size: usize, // 32 or 64
    pub(super) max_ports: u8,
    pub(super) dcbaa: u64,
    pub(super) cmd_ring: TrbRing,
    pub(super) evt_ring_phys: u64,
    pub(super) evt_deq: usize,
    pub(super) evt_cycle: bool,
    pub(super) hid_devices: Vec<HidDevice>,
    pub(super) sticks: Vec<Stick>,
    pub(super) stick_memory: Vec<Memory>,
    pub(super) ncm_device: Option<NcmDevice>,
    pub(super) adb_device: Option<AdbDevice>,
    pub(super) generic_usb_devices: Vec<Option<GenericUsbDevice>>,
    pub(super) generic_dma_pool: GenericDmaPool,
    pub(super) usb_devices: Vec<UsbDeviceInfo>,
    pub(super) port_bound_slot: [u8; MAX_PORTS_TRACKED],
    pub(super) port_child_slots: Vec<(Position, u8)>,
    pub(super) hubs: Vec<Hub>,
    pub(super) port_probe_attempts: [u8; MAX_PORTS_TRACKED],
    pub(super) port_next_retry_ns: [u64; MAX_PORTS_TRACKED],
    pub(super) last_port_scan_ns: u64,
    pub(super) pending_hotplug_mask: u64,
    pub(super) slot_dispatch: XhciSlotDispatch,
    pub(super) raw_dev_ctx: u64,
    pub(super) raw_in_ctx: u64,
    pub(super) raw_ep0_phys: u64,
    pub(super) raw_buf: u64,
}

pub(super) fn make_setup(bm_req: u8, b_req: u8, w_val: u16, w_idx: u16, w_len: u16) -> u64 {
    (bm_req as u64)
        | ((b_req as u64) << 8)
        | ((w_val as u64) << 16)
        | ((w_idx as u64) << 32)
        | ((w_len as u64) << 48)
}
