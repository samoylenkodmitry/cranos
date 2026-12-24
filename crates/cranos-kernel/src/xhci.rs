use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::driver_sdk::{
    UsbEndpointDesc, UsbInterfaceDesc, validate_usb_control_setup,
};
use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::usb_generic::{
    Ep0TransferOutcome, GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_DMA_BYTES,
    GENERIC_USB_MAX_CONFIG_BYTES, GENERIC_USB_MAX_POLL_EVENTS, GenericDmaPool, GenericEp0State,
    GenericUsbEpState, GenericUsbTransport, MAX_GENERIC_USB_DEVICES, ParsedGenericUsb, XferEvent,
    parse_generic_usb_config, resolve_unique_usb_instance, run_bulk_in, run_bulk_out,
    run_ep0_control, run_quiesce_ep, run_reset_ep,
};
use cranos_runtime::keyboard::usb_lights;
use cranos_runtime::worker::{EACCES, EIO, EINVAL, ENOENT};
use cranos_runtime::xhci_init::{
    ControllerFailReason, ControllerStart, PORTSC_CCS, PORTSC_CSC, PORTSC_PED, ParallelXhciInit,
    StepOutcome, XhciInitOps,
};
use cranos_runtime::xhci_quirks::{should_route_intel_xhci_ports, XhciPciId, PCI_VENDOR_INTEL};

use crate::cpu;
use crate::input::{self, InputEvent};
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

mod trb;
use trb::Trb;

const INTEL_XHCI_USB2PR: u8 = 0xD0;
const INTEL_XHCI_USB2PRM: u8 = 0xD4;
const INTEL_XHCI_USB3_PSSEN: u8 = 0xD8;
const INTEL_XHCI_USB3PRM: u8 = 0xDC;

fn route_intel_xhci_ports(pci: &PciXhci, has_intel_ehci: bool) {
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
struct PciXhci {
    bus: u8,
    dev: u8,
    func: u8,
    id: XhciPciId,
    bar0: u64,
}

fn find_all_xhci_pci(devices: &[pci::Device]) -> (Vec<PciXhci>, bool) {
    let mut found = Vec::new();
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
        found.push(PciXhci {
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
struct ErstEntry {
    base: u64,
    size: u32,
    reserved: u32,
}

const TRB_TYPE_NORMAL: u32 = 1;
const TRB_TYPE_SETUP: u32 = 2;
const TRB_TYPE_DATA: u32 = 3;
const TRB_TYPE_STATUS: u32 = 4;
const TRB_TYPE_LINK: u32 = 6;
const TRB_TYPE_ENABLE_SLOT: u32 = 9;
const TRB_TYPE_DISABLE_SLOT: u32 = 10;
const TRB_TYPE_ADDRESS_DEVICE: u32 = 11;
const TRB_TYPE_CONFIGURE_EP: u32 = 12;
const TRB_TYPE_EVALUATE_CONTEXT: u32 = 13;
const TRB_TYPE_RESET_EP: u32 = 14;
const TRB_TYPE_STOP_EP: u32 = 15;
const TRB_TYPE_SET_TR_DEQ: u32 = 16;
const TRB_TYPE_TRANSFER_EVENT: u32 = 32;
const TRB_TYPE_CMD_COMPLETION: u32 = 33;
const TRB_TYPE_PORT_STATUS_CHANGE: u32 = 34;

const MAX_PORTS_TRACKED: usize = 64;
const MAX_HUB_DEPTH: u8 = 3;

#[derive(Clone, Copy)]
struct UsbRoute {
    root_port: u8,
    route_string: u32,
    depth: u8,
    tt_slot: u8,
    tt_port: u8,
}

impl UsbRoute {
    fn root(port: u8) -> Self {
        Self {
            root_port: port,
            route_string: 0,
            depth: 0,
            tt_slot: 0,
            tt_port: 0,
        }
    }

    fn child(self, hub_port: u8, hub_slot: u8, hub_speed: u32, child_speed: u32) -> Self {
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
}

struct HubTarget {
    route: UsbRoute,
    speed: u32,
    slot_id: u8,
    dev_ctx: u64,
    in_ctx: u64,
    desc_buf: u64,
    intr_ep: Option<(u8, u16, u8)>,
}

/// Formats a root hub port and optional xHCI 20-bit downstream hub route (for example `"1.2"`).
pub fn format_port(port: u8, mut route: u32) -> String {
    let mut out = alloc::format!("{port}");
    while route != 0 {
        out.push_str(&alloc::format!(".{}", route & 0xF));
        route >>= 4;
    }
    out
}

fn xhci_intr_interval(speed: u32, raw_interval: u8) -> u32 {
    match speed {
        1 | 2 => {
            let ms = (raw_interval as u32).clamp(1, 255);
            let mut p = 0u32;
            while (1u32 << p) < ms && p < 8 {
                p += 1;
            }
            (p + 3).clamp(3, 10)
        }
        _ => (raw_interval as u32).saturating_sub(1).clamp(0, 15),
    }
}

const RING_LEN: usize = 64;
const EVENT_RING_LEN: usize = 256;

struct TrbRing {
    phys: u64,
    enq: usize,
    cycle: bool,
}

impl TrbRing {
    fn new() -> Option<Self> {
        let phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)?;
        Some(Self::from_zeroed_page(phys))
    }

    fn from_zeroed_page(phys: u64) -> Self {
        Self {
            phys,
            enq: 0,
            cycle: true,
        }
    }

    fn push(&mut self, param: u64, status: u32, control_no_cycle: u32) -> u64 {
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
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HidKind {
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

const HID_IN_SLOTS: usize = 16;

/// Control pipe of a keyboard for its lights.
struct Lights {
    ep0_ring: TrbRing,
    interface: u8,
    /// Memory for the report, one byte.
    report: u64,
    /// The report that the keyboard has. A new keyboard can have a light from the firmware.
    shown: Option<u8>,
    /// Address of the last TRB of a transfer that runs, and its report.
    sending: Option<(u64, u8)>,
    /// The keyboard refused the report, so its control pipe stands still.
    refused: bool,
}

struct HidDevice {
    port: u8,
    route: u32,
    slot_id: u8,
    dci: u8,
    kind: HidKind,
    mps: u16,
    report_len: u16,
    ring: TrbRing,
    buf_phys: u64,
    rx_head: usize,
    rx_tail: usize,
    prev_keys: [u8; 6],
    prev_mods: u8,
    prev_mouse_btns: u8,
    events: u64,
    errors: u32,
    halted: bool,
    lights: Option<Lights>,
}

impl HidDevice {
    /// Releases the keys of a keyboard that is gone. A held key would repeat without an end.
    fn release_keys(&self) {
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
enum ProbeOutcome {
    Bound(u8),   // bound slot_id
    NonHid,      // enumerated successfully, not a HID keyboard/mouse
    Retryable,   // transient USB/power-up failure; retry after debounce
    Empty,       // port disconnected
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

const MSC_BOUNCE_BYTES: usize = 65_536;
const ADB_BOUNCE_BYTES: usize = 65_536;
const ADB_OUT_DMA_OFFSET: u64 = 32_768;
const ADB_IN_XFER_BYTES: u32 = 4096;
const ADB_MAX_BUFFERED_RX: usize = 256 * 1024;
const NCM_RX_SLOTS: usize = 8;
const NCM_TX_SLOTS: usize = 8;
const NCM_SLOT_BYTES: usize = cranos_runtime::usb_ncm::DEFAULT_NTB_SIZE;

#[derive(Clone, Copy)]
struct UsbDeviceMeta {
    vendor: u16,
    product: u16,
    serial_str_idx: u8,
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

struct AdbDevice {
    port: u8,
    route: u32,
    slot_id: u8,
    vendor: u16,
    product: u16,
    serial: String,
    in_ep: u8,
    in_dci: u8,
    in_mps: u16,
    out_ep: u8,
    out_dci: u8,
    out_mps: u16,
    ep0_ring: Option<TrbRing>,
    in_ring: TrbRing,
    out_ring: TrbRing,
    in_dma_phys: u64,
    out_dma_phys: u64,
    in_pending: bool,
    in_halted: bool,
    in_last_err: u32,
    in_zlp_seen: bool,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    composite_ncm: bool,
}

impl AdbDevice {
    fn take_buffered(&mut self, dst: &mut [u8]) -> usize {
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

    fn clear_rx(&mut self) {
        self.rx_buf.clear();
        self.rx_pos = 0;
        self.in_zlp_seen = false;
        self.in_last_err = 0;
    }

    fn complete_in_event(&mut self, ev: Trb) {
        self.in_pending = false;
        let cc = (ev.status >> 24) & 0xFF;
        let residual = (ev.status & 0x00FF_FFFF) as usize;
        if cc == 1 || cc == 13 {
            let got = (ADB_IN_XFER_BYTES as usize).saturating_sub(residual);
            if got > 0 {
                if self.rx_pos > 0 && self.rx_pos == self.rx_buf.len() {
                    self.rx_buf.clear();
                    self.rx_pos = 0;
                }
                let room = ADB_MAX_BUFFERED_RX.saturating_sub(self.rx_buf.len());
                let keep = got.min(room);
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

struct NcmDevice {
    port: u8,
    route: u32,
    slot_id: u8,
    in_ep: u8,
    in_dci: u8,
    out_ep: u8,
    out_dci: u8,
    out_mps: u16,
    in_ntb_size: u32,
    params: cranos_runtime::usb_ncm::NtbParams,
    ep0_ring: TrbRing,
    in_ring: TrbRing,
    out_ring: TrbRing,
    rx_buf_phys: u64,
    tx_buf_phys: u64,
    rx_head: usize,
    rx_tail: usize,
    tx_tail: usize,
    tx_in_flight: usize,
    tx_seq: u16,
    rx_errors: u32,
    tx_errors: u32,
    in_halted: bool,
    out_halted: bool,
}

/// Metadata for an attached USB Mass Storage (Bulk-Only Transport) logical unit.
#[derive(Clone, Debug)]
pub struct UsbDiskInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub vendor_product: String,
    pub sector_size: usize,
    pub total_sectors: u64,
}

struct UsbDisk {
    port: u8,
    route: u32,
    slot_id: u8,
    iface_num: u8,
    in_ep: u8,
    in_dci: u8,
    in_mps: u16,
    out_ep: u8,
    out_dci: u8,
    out_mps: u16,
    ep0_ring: TrbRing,
    in_ring: TrbRing,
    out_ring: TrbRing,
    cmd_buf_phys: u64,
    bounce_phys: u64,
    next_tag: u32,
    err_logs: u8,
    sector_size: usize,
    total_sectors: u64,
    vendor_product: String,
}

struct FoundMsc {
    iface_num: u8,
    bulk_in_ep: u8,
    bulk_in_mps: u16,
    bulk_in_burst: u8,
    bulk_out_ep: u8,
    bulk_out_mps: u16,
    bulk_out_burst: u8,
}

static NEXT_USB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn trb_to_xfer_event(ev: Trb) -> XferEvent {
    XferEvent {
        slot_id: ((ev.control >> 24) & 0xFF) as u8,
        dci: ((ev.control >> 16) & 0x1F) as u8,
        trb_addr: ev.param,
        cc: ((ev.status >> 24) & 0xFF) as u8,
        residual: (ev.status & 0x00FF_FFFF) as usize,
    }
}

fn xfer_event_to_trb(ev: XferEvent) -> Trb {
    Trb {
        param: ev.trb_addr,
        status: ((ev.cc as u32) << 24) | ((ev.residual as u32) & 0x00FF_FFFF),
        control: (TRB_TYPE_TRANSFER_EVENT << 10)
            | ((ev.dci as u32) << 16)
            | ((ev.slot_id as u32) << 24),
    }
}

struct GenericUsbEp {
    attrs: u8,
    burst: u8,
    interval: u8,
    ring: TrbRing,
    dma_phys: u64,
    state: GenericUsbEpState,
}

impl GenericUsbEp {
    fn complete_in_event(&mut self, ev: XferEvent) -> bool {
        let dma_phys = self.dma_phys;
        self.state.complete_in_event(ev, |keep, buf| {
            let n = keep.min(GENERIC_USB_DMA_BYTES);
            if n > 0 {
                let src = unsafe { core::slice::from_raw_parts(dma_phys as *const u8, n) };
                buf.extend_from_slice(src);
            }
        })
    }

    fn descriptor(&self) -> UsbEndpointDesc {
        UsbEndpointDesc {
            ep_addr: self.state.ep_addr,
            attrs: self.attrs,
            mps: self.state.mps,
            burst: self.burst,
            interval: self.interval,
        }
    }
}

struct GenericUsbIface {
    iface_num: u8,
    class: u8,
    subclass: u8,
    protocol: u8,
    endpoints: Vec<Option<GenericUsbEp>>,
}

struct GenericUsbDevice {
    instance_id: u64,
    port: u8,
    route: u32,
    slot_id: u8,
    speed: u8,
    vendor_id: u16,
    product_id: u16,
    total_alt0_ifaces: u8,
    ep0_ring: TrbRing,
    ep0_dma_phys: u64,
    ep0_state: GenericEp0State,
    interfaces: Vec<GenericUsbIface>,
}

impl GenericUsbDevice {
    fn dma_pages(&self) -> Vec<u64> {
        let mut pages = Vec::new();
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

fn complete_generic_in_on_ifaces(slot_id: u8, interfaces: &mut [GenericUsbIface], ev: Trb) -> bool {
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

struct XhciGenericIo<'a> {
    ctrl: &'a mut XhciController,
    slot_id: u8,
    ep0_ring: &'a mut TrbRing,
    ep0_state: &'a mut GenericEp0State,
    interfaces: &'a mut [GenericUsbIface],
    target_ring: &'a mut TrbRing,
    target_dma_phys: u64,
    target_dci: u8,
    target_ep_addr: u8,
    last_xfer_trb: Option<Trb>,
}

impl GenericUsbTransport for XhciGenericIo<'_> {
    fn now_nanos(&self) -> u64 {
        cpu::now_nanos()
    }

    fn pop_event(&mut self) -> Option<Result<XferEvent, ()>> {
        self.last_xfer_trb = None;
        let ev = self.ctrl.pop_event()?;
        let ty = (ev.control >> 10) & 0x3F;
        if ty == TRB_TYPE_TRANSFER_EVENT {
            self.last_xfer_trb = Some(ev);
            Some(Ok(trb_to_xfer_event(ev)))
        } else {
            if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                self.ctrl.stash_hotplug_event(ev);
            }
            Some(Err(()))
        }
    }

    fn idle_spin(&mut self) {
        self.ctrl.pump_ncm_tx();
        core::hint::spin_loop();
    }

    fn dispatch_other_transfer(&mut self, ev: XferEvent) {
        let trb = self
            .last_xfer_trb
            .take()
            .unwrap_or_else(|| xfer_event_to_trb(ev));
        if !complete_generic_in_on_ifaces(self.slot_id, self.interfaces, trb) {
            self.ctrl.dispatch_transfer_event(trb);
        }
    }

    fn arm_in_trb(&mut self, len: usize) -> u64 {
        let trb_addr = self.target_ring.push(
            self.target_dma_phys,
            len as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2), // IOC | ISP
        );
        self.ctrl.ring_doorbell(self.slot_id, self.target_dci as u32);
        trb_addr
    }

    fn arm_out_trb(&mut self, data: &[u8]) -> u64 {
        if !data.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.target_dma_phys as *mut u8,
                    data.len(),
                );
            }
        }
        let trb_addr = self.target_ring.push(
            self.target_dma_phys,
            data.len() as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5), // IOC
        );
        self.ctrl.ring_doorbell(self.slot_id, self.target_dci as u32);
        trb_addr
    }

    fn copy_in_dma(&self, len: usize, dst: &mut Vec<u8>) {
        let keep = len.min(GENERIC_USB_DMA_BYTES);
        if keep > 0 {
            let src = unsafe { core::slice::from_raw_parts(self.target_dma_phys as *const u8, keep) };
            dst.extend_from_slice(src);
        }
    }

    fn stop_and_reset_ring(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        self.ctrl.stop_and_reset_ep_ring_with(
            slot_id,
            self.target_dci,
            self.target_ring,
            timeout_ms,
            &mut extra,
        )
    }

    fn reset_halted_ring(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        self.ctrl.reset_halted_ep_ring_with(
            slot_id,
            self.target_dci,
            self.target_ring,
            timeout_ms,
            &mut extra,
        )
    }

    fn clear_feature_halt(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let target_ep_addr = self.target_ep_addr;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        let mut ctx = (&mut *self.ctrl, &mut *self.ep0_ring, &mut extra);
        run_ep0_control(
            self.ep0_state,
            &mut ctx,
            |(ctrl, ep0_ring, ex)| ctrl.reset_ep0_halt_with(slot_id, ep0_ring, timeout_ms, *ex),
            |(ctrl, ep0_ring, ex)| {
                ctrl.control_transfer_len_timeout_status(
                    slot_id,
                    ep0_ring,
                    make_setup(0x02, 1, 0, target_ep_addr as u16, 0),
                    None,
                    timeout_ms,
                    timeout_ms,
                    Some(GENERIC_USB_MAX_POLL_EVENTS),
                    *ex,
                )
            },
        )
        .is_ok()
    }
}

struct XhciController {
    pci_loc: (u8, u8, u8),
    cap_base: u64,
    op_base: u64,
    db_base: u64,
    rt_base: u64,
    ctx_size: usize, // 32 or 64
    max_ports: u8,
    dcbaa: u64,
    cmd_ring: TrbRing,
    evt_ring_phys: u64,
    evt_deq: usize,
    evt_cycle: bool,
    hid_devices: Vec<HidDevice>,
    msc_devices: Vec<Option<UsbDisk>>,
    ncm_device: Option<NcmDevice>,
    adb_device: Option<AdbDevice>,
    generic_usb_devices: Vec<Option<GenericUsbDevice>>,
    generic_dma_pool: GenericDmaPool,
    usb_devices: Vec<UsbDeviceInfo>,
    port_bound_slot: [u8; MAX_PORTS_TRACKED],
    port_child_slots: Vec<(u8, u8)>,
    port_probe_attempts: [u8; MAX_PORTS_TRACKED],
    port_next_retry_ns: [u64; MAX_PORTS_TRACKED],
    last_port_scan_ns: u64,
    pending_hotplug: Vec<u8>,
    raw_dev_ctx: u64,
    raw_in_ctx: u64,
    raw_ep0_phys: u64,
    raw_buf: u64,
}

fn make_setup(bm_req: u8, b_req: u8, w_val: u16, w_idx: u16, w_len: u16) -> u64 {
    (bm_req as u64)
        | ((b_req as u64) << 8)
        | ((w_val as u64) << 16)
        | ((w_idx as u64) << 32)
        | ((w_len as u64) << 48)
}

struct BulkOp {
    slot_id: u8,
    dci: u8,
    mps: u16,
    buf_phys: u64,
    total_len: usize,
    dir_in: bool,
    timeout_ms: u64,
}

impl XhciController {
    #[inline]
    fn rd32(&self, addr: u64) -> u32 {
        unsafe { (addr as *const u32).read_volatile() }
    }

    #[inline]
    fn wr32(&self, addr: u64, val: u32) {
        unsafe { (addr as *mut u32).write_volatile(val) };
    }

    #[inline]
    fn wr64(&self, addr: u64, val: u64) {
        unsafe {
            (addr as *mut u32).write_volatile(val as u32);
            ((addr + 4) as *mut u32).write_volatile((val >> 32) as u32);
        }
    }

    #[inline]
    fn ring_doorbell(&self, slot: u8, target: u32) {
        fence(Ordering::SeqCst);
        self.wr32(self.db_base + (slot as u64) * 4, target);
    }

    fn portsc_addr(&self, port: u8) -> u64 {
        self.op_base + 0x400 + ((port as u64 - 1) * 0x10)
    }

    fn find_bios_handoff_cap(&self, xecp_dwords: u32) -> Option<u64> {
        if xecp_dwords == 0 {
            return None;
        }
        let mut off = (xecp_dwords as u64) * 4;
        for _ in 0..32 {
            let reg = self.rd32(self.cap_base + off);
            if reg == 0xFFFF_FFFF || reg == 0 {
                break;
            }
            let cap_id = (reg & 0xFF) as u8;
            if cap_id == 1 {
                return Some(off);
            }
            let next = ((reg >> 8) & 0xFF) as u64;
            if next == 0 {
                break;
            }
            off += next * 4;
        }
        None
    }

    fn clear_bios_legacy_smi(&self, cap_off: u64) {
        // Clear legacy SMI enables in USBLEGCTLSTS (offset + 4).
        let ctl = self.rd32(self.cap_base + cap_off + 4);
        self.wr32(
            self.cap_base + cap_off + 4,
            (ctl & 0x000E_0000) | 0xE000_0000,
        );
    }

    fn pop_event(&mut self) -> Option<Trb> {
        let ptr = unsafe { (self.evt_ring_phys as *const Trb).add(self.evt_deq) };
        let trb = Trb::read_event(self.evt_cycle, |word| unsafe {
            ptr.cast::<u32>().add(word).read_volatile()
        })?;
        self.evt_deq += 1;
        if self.evt_deq == EVENT_RING_LEN {
            self.evt_deq = 0;
            self.evt_cycle = !self.evt_cycle;
        }
        let next_erdp = self.evt_ring_phys + (self.evt_deq as u64) * 16;
        // Write ERDP with EHB (bit 3) cleared/acked
        self.wr64(self.rt_base + 0x20 + 0x18, next_erdp | (1 << 3));
        Some(trb)
    }

    fn stash_hotplug_event(&mut self, ev: Trb) {
        let port = ((ev.param >> 24) & 0xFF) as u8;
        if port >= 1 && port <= self.max_ports && !self.pending_hotplug.contains(&port) {
            self.pending_hotplug.push(port);
        }
    }

    fn dispatch_transfer_event(&mut self, ev: Trb) {
        let slot_id = ((ev.control >> 24) & 0xFF) as u8;
        let dci = ((ev.control >> 16) & 0x1F) as u8;
        let cc = (ev.status >> 24) & 0xFF;
        let residual = (ev.status & 0x00FF_FFFF) as usize;

        if dci == 1
            && let Some(lights) = self.hid_devices.iter_mut().filter(|dev| dev.slot_id == slot_id).find_map(|dev| dev.lights.as_mut())
        {
            match lights.sending {
                Some((last, report)) if ev.param == last && matches!(cc, 1 | 13) => {
                    (lights.shown, lights.sending) = (Some(report), None);
                }
                _ => lights.refused |= !matches!(cc, 1 | 13 | 26..=28),
            }
            return;
        }
        let mut requeue: Option<(u8, u8)> = None;
        for dev in &mut self.hid_devices {
            if dev.slot_id != slot_id || dev.dci != dci {
                continue;
            }
            if dev.halted {
                return;
            }
            let cur_buf = dev.buf_phys + (dev.rx_head as u64) * 64;
            dev.rx_head = (dev.rx_head + 1) % HID_IN_SLOTS;
            if cc == 1 || cc == 13 {
                dev.events = dev.events.saturating_add(1);
                let got_len = (dev.report_len as usize).saturating_sub(residual);
                let data = unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
                match dev.kind {
                    HidKind::Keyboard if data.len() >= 8 => {
                        let mods = data[0];
                        if mods != dev.prev_mods {
                            dev.prev_mods = mods;
                            input::push_modifiers(mods);
                        }
                        let keys = &data[2..8];
                        for &old in &dev.prev_keys {
                            if old >= 4 && !keys.contains(&old) {
                                input::push_key(old, false);
                            }
                        }
                        for &key in keys {
                            if key >= 4 && !dev.prev_keys.contains(&key) {
                                input::push_key(key, true);
                            }
                        }
                        dev.prev_keys.copy_from_slice(keys);
                    }
                    HidKind::Mouse | HidKind::Wheel(_) if data.len() >= 3 => {
                        // A short packet cannot change either position or buttons.
                        let (btns, dx, dy, wheel) = if let HidKind::Wheel(report) = dev.kind {
                            match report.decode(data) {
                                Some((dx, dy, wheel)) => (data[0] & 7, dx, dy, wheel),
                                None => (dev.prev_mouse_btns, 0, 0, 0),
                            }
                        } else {
                            (data[0] & 7, data[1] as i8 as i32, data[2] as i8 as i32,
                             data.get(3).copied().unwrap_or(0) as i8)
                        };
                        if dx != 0 || dy != 0 {
                            input::push(InputEvent::MouseMove { dx, dy });
                        }
                        let changed = btns ^ dev.prev_mouse_btns;
                        for bit in 0..3u8 {
                            if (changed & (1 << bit)) != 0 {
                                input::push(InputEvent::MouseButton {
                                    button: bit,
                                    pressed: (btns & (1 << bit)) != 0,
                                });
                            }
                        }
                        dev.prev_mouse_btns = btns;
                        if wheel != 0 {
                            input::push(InputEvent::MouseWheel { delta: wheel });
                        }
                    }
                    HidKind::AbsMouse if data.len() >= 5 => {
                        let btns = data[0] & 0x07;
                        let x = u16::from_le_bytes([data[1], data[2]]).min(32767);
                        let y = u16::from_le_bytes([data[3], data[4]]).min(32767);
                        input::push(InputEvent::MouseAbs { x, y });
                        let changed = btns ^ dev.prev_mouse_btns;
                        for bit in 0..3u8 {
                            if (changed & (1 << bit)) != 0 {
                                input::push(InputEvent::MouseButton {
                                    button: bit,
                                    pressed: (btns & (1 << bit)) != 0,
                                });
                            }
                        }
                        dev.prev_mouse_btns = btns;
                        if data.len() >= 6 {
                            let wheel = data[5] as i8;
                            if wheel != 0 {
                                input::push(InputEvent::MouseWheel { delta: wheel });
                            }
                        }
                    }
                    HidKind::Generic {
                        vendor_id,
                        product_id,
                        interface,
                    } if !data.is_empty() => {
                        crate::driver_host::push_hid_report(
                            cranos_runtime::driver_sdk::HidReport::new(
                                vendor_id, product_id, interface, data,
                            ),
                        );
                    }
                    _ => {}
                }
            } else if !matches!(cc, 26..=28) {
                if dev.kind == HidKind::Keyboard {
                    input::keys_lost();
                }
                dev.errors = dev.errors.saturating_add(1);
                if dev.errors <= 8 {
                    kprintln!(
                        "[xhci] HID port={} slot={} dci={} err cc={}",
                        dev.port,
                        dev.slot_id,
                        dev.dci,
                        cc
                    );
                }
                if matches!(cc, 3 | 4 | 6) {
                    dev.halted = true;
                    return;
                }
            }

            let next_buf = dev.buf_phys + (dev.rx_tail as u64) * 64;
            dev.rx_tail = (dev.rx_tail + 1) % HID_IN_SLOTS;
            dev.ring.push(
                next_buf,
                dev.report_len as u32,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
            );
            requeue = Some((dev.slot_id, dev.dci));
            break;
        }
        if let Some((s, d)) = requeue {
            self.ring_doorbell(s, d as u32);
            return;
        }
        let mut ncm_requeue: Option<(u8, u8)> = None;
        if let Some(ncm) = self.ncm_device.as_mut()
            && ncm.slot_id == slot_id
        {
            if dci == ncm.in_dci {
                if ncm.in_halted {
                    return;
                }
                let cur_buf = ncm.rx_buf_phys + (ncm.rx_head as u64) * NCM_SLOT_BYTES as u64;
                ncm.rx_head = (ncm.rx_head + 1) % NCM_RX_SLOTS;
                if cc == 1 || cc == 13 {
                    let got_len = (ncm.in_ntb_size as usize).saturating_sub(residual);
                    if got_len > 0 {
                        let data =
                            unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
                        if cranos_runtime::usb_ncm::decode_ntb16(data, crate::net::usb::push_from_usb)
                            .is_err()
                        {
                            crate::net::usb::note_rx_error();
                        }
                    }
                } else if !matches!(cc, 26..=28) {
                    ncm.rx_errors = ncm.rx_errors.saturating_add(1);
                    if ncm.rx_errors <= 8 {
                        kprintln!(
                            "[xhci] NCM RX port={} slot={} dci={} err cc={}",
                            ncm.port,
                            ncm.slot_id,
                            ncm.in_dci,
                            cc
                        );
                    }
                    if matches!(cc, 3 | 4 | 6) {
                        ncm.in_halted = true;
                        return;
                    }
                }
                let next_buf = ncm.rx_buf_phys + (ncm.rx_tail as u64) * NCM_SLOT_BYTES as u64;
                ncm.rx_tail = (ncm.rx_tail + 1) % NCM_RX_SLOTS;
                ncm.in_ring.push(
                    next_buf,
                    ncm.in_ntb_size,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
                ncm_requeue = Some((ncm.slot_id, ncm.in_dci));
            } else if dci == ncm.out_dci {
                ncm.tx_in_flight = ncm.tx_in_flight.saturating_sub(1);
                if cc != 1 && cc != 13 && !matches!(cc, 26..=28) {
                    ncm.tx_errors = ncm.tx_errors.saturating_add(1);
                    if ncm.tx_errors <= 8 {
                        kprintln!(
                            "[xhci] NCM TX port={} slot={} dci={} err cc={}",
                            ncm.port,
                            ncm.slot_id,
                            ncm.out_dci,
                            cc
                        );
                    }
                    if matches!(cc, 3 | 4 | 6) {
                        ncm.out_halted = true;
                    }
                }
            }
        }
        if let Some((s, d)) = ncm_requeue {
            self.ring_doorbell(s, d as u32);
            return;
        }
        if let Some(adb) = self.adb_device.as_mut()
            && adb.slot_id == slot_id
            && dci == adb.in_dci
        {
            adb.complete_in_event(ev);
            return;
        }
        for dev in self.generic_usb_devices.iter_mut().flatten() {
            if complete_generic_in_on_ifaces(dev.slot_id, &mut dev.interfaces, ev) {
                return;
            }
        }
    }

    /// Sends the state of Caps Lock to each keyboard and does not wait. The end of the transfer comes as
    /// an event.
    fn pump_lights(&mut self) {
        let report = usb_lights(input::caps_lock());
        for at in 0..self.hid_devices.len() {
            let dev = &mut self.hid_devices[at];
            let slot_id = dev.slot_id;
            let Some(lights) = dev.lights.as_mut() else { continue };
            if lights.refused || lights.sending.is_some() || lights.shown == Some(report) {
                continue;
            }
            unsafe { (lights.report as *mut u8).write_volatile(report) };
            let ring = &mut lights.ep0_ring;
            // SET_REPORT with an output report, then the byte, then the status of the keyboard.
            ring.push(make_setup(0x21, 0x09, 0x0200, lights.interface.into(), 1), 8, (TRB_TYPE_SETUP << 10) | (1 << 6) | (2 << 16));
            ring.push(lights.report, 1, TRB_TYPE_DATA << 10);
            let last = ring.push(0, 0, (TRB_TYPE_STATUS << 10) | (1 << 5) | (1 << 16));
            lights.sending = Some((last, report));
            self.ring_doorbell(slot_id, 1);
        }
    }

    fn wait_us_draining(&mut self, us: u64) {
        let deadline = cpu::now_nanos().saturating_add(us.saturating_mul(1000));
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                match (ev.control >> 10) & 0x3F {
                    TRB_TYPE_TRANSFER_EVENT => self.dispatch_transfer_event(ev),
                    TRB_TYPE_PORT_STATUS_CHANGE => self.stash_hotplug_event(ev),
                    _ => {}
                }
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn recover_halted_hid(&mut self) {
        let targets: Vec<(usize, u8, u8)> = self
            .hid_devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.halted)
            .map(|(i, d)| (i, d.slot_id, d.dci))
            .collect();
        for (idx, slot_id, dci) in targets {
            let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
            if self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl).is_none() {
                continue;
            }
            let Some(deq_ptr) = self.hid_devices.get(idx).map(|d| {
                (d.ring.phys + (d.ring.enq as u64) * 16) | u64::from(d.ring.cycle)
            }) else {
                continue;
            };
            let _ = self.send_command(deq_ptr, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
            if let Some(dev) = self.hid_devices.get_mut(idx) {
                if dev.slot_id != slot_id || dev.dci != dci {
                    continue;
                }
                dev.halted = false;
                dev.rx_head = 0;
                dev.rx_tail = 0;
                for slot_idx in 0..HID_IN_SLOTS {
                    let slot_buf = dev.buf_phys + (slot_idx as u64) * 64;
                    dev.ring.push(
                        slot_buf,
                        dev.report_len as u32,
                        (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                    );
                }
            }
            self.ring_doorbell(slot_id, dci as u32);
        }
    }

    fn recover_halted_ncm(&mut self) {
        let needs_recovery = self
            .ncm_device
            .as_ref()
            .is_some_and(|d| d.in_halted || d.out_halted);
        if !needs_recovery {
            return;
        }
        let Some(mut ncm) = self.ncm_device.take() else {
            return;
        };
        let mut ring_in = false;
        if ncm.in_halted {
            self.clear_ep_halt(
                ncm.slot_id,
                &mut ncm.ep0_ring,
                ncm.in_dci,
                ncm.in_ep,
                &mut ncm.in_ring,
            );
            ncm.in_halted = false;
            ncm.rx_head = 0;
            ncm.rx_tail = 0;
            for slot_idx in 0..NCM_RX_SLOTS {
                let slot_buf = ncm.rx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
                ncm.in_ring.push(
                    slot_buf,
                    ncm.in_ntb_size,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
            }
            ring_in = true;
        }
        if ncm.out_halted {
            self.clear_ep_halt(
                ncm.slot_id,
                &mut ncm.ep0_ring,
                ncm.out_dci,
                ncm.out_ep,
                &mut ncm.out_ring,
            );
            ncm.out_halted = false;
            ncm.tx_tail = 0;
            ncm.tx_in_flight = 0;
        }
        let (slot_id, in_dci) = (ncm.slot_id, ncm.in_dci);
        self.ncm_device = Some(ncm);
        if ring_in {
            self.ring_doorbell(slot_id, in_dci as u32);
        }
    }

    fn pump_ncm_tx(&mut self) {
        let mut ring_info: Option<(u8, u8)> = None;
        if let Some(ncm) = self.ncm_device.as_mut() {
            while !ncm.out_halted && ncm.tx_in_flight < NCM_TX_SLOTS {
                let slot_idx = ncm.tx_tail;
                let slot_phys = ncm.tx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
                let slot_slice = unsafe {
                    core::slice::from_raw_parts_mut(slot_phys as *mut u8, NCM_SLOT_BYTES)
                };
                let Some(block_len) = crate::net::usb::encode_next_ntb16(
                    ncm.tx_seq,
                    &ncm.params,
                    ncm.out_mps,
                    slot_slice,
                ) else {
                    break;
                };
                ncm.tx_seq = ncm.tx_seq.wrapping_add(1);
                ncm.out_ring.push(
                    slot_phys,
                    block_len as u32,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5),
                );
                ncm.tx_tail = (slot_idx + 1) % NCM_TX_SLOTS;
                ncm.tx_in_flight += 1;
                ring_info = Some((ncm.slot_id, ncm.out_dci));
            }
        }
        if let Some((slot_id, out_dci)) = ring_info {
            self.ring_doorbell(slot_id, out_dci as u32);
        }
    }

    fn wait_event_timeout_with(
        &mut self,
        want_type: u32,
        want_param: Option<u64>,
        timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> Option<Trb> {
        let deadline = cpu::now_nanos().saturating_add(timeout_ms.saturating_mul(1_000_000));
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == want_type && want_param.is_none_or(|p| ev.param == p) {
                    return Some(ev);
                }
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    if !extra_transfer(ev) {
                        self.dispatch_transfer_event(ev);
                    }
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        None
    }

    fn wait_event(&mut self, want_type: u32, timeout_ms: u64) -> Option<Trb> {
        self.wait_event_timeout_with(want_type, None, timeout_ms, &mut |_| false)
    }

    fn send_command_cc_timeout_with(
        &mut self,
        param: u64,
        control: u32,
        timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> Result<Trb, u32> {
        let cmd_trb = self.cmd_ring.push(param, 0, control);
        self.ring_doorbell(0, 0);
        let Some(ev) = self.wait_event_timeout_with(
            TRB_TYPE_CMD_COMPLETION,
            Some(cmd_trb),
            timeout_ms,
            extra_transfer,
        ) else {
            return Err(0xFF);
        };
        let cc = (ev.status >> 24) & 0xFF;
        if cc == 1 { Ok(ev) } else { Err(cc) }
    }

    fn send_command_cc(&mut self, param: u64, control: u32) -> Result<Trb, u32> {
        self.send_command_cc_timeout_with(param, control, 500, &mut |_| false)
    }

    fn send_command(&mut self, param: u64, control: u32) -> Option<Trb> {
        self.send_command_cc(param, control).ok()
    }

    fn control_transfer_len(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> Option<usize> {
        self.control_transfer_len_timeout(
            slot_id,
            ep0_ring,
            setup_packet,
            data_buf,
            500,
            500,
            None,
            &mut |_| false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn control_transfer_len_timeout(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
        timeout_ms: u64,
        cmd_timeout_ms: u64,
        max_events: Option<usize>,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> Option<usize> {
        match self.control_transfer_len_timeout_status(
            slot_id,
            ep0_ring,
            setup_packet,
            data_buf,
            timeout_ms,
            cmd_timeout_ms,
            max_events,
            extra_transfer,
        ) {
            Ep0TransferOutcome::Completed(n) => Some(n),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn control_transfer_len_timeout_status(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
        timeout_ms: u64,
        cmd_timeout_ms: u64,
        max_events: Option<usize>,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> Ep0TransferOutcome {
        let trt = match data_buf {
            None => 0u32,
            Some((_, _, true)) => 3u32,
            Some((_, _, false)) => 2u32,
        };
        let setup_trb = ep0_ring.push(
            setup_packet,
            8,
            (TRB_TYPE_SETUP << 10) | (1 << 6) | (trt << 16),
        );
        let data_trb = data_buf.map(|(buf, len, dir_in)| {
            let flags = if dir_in { (1u32 << 16) | (1u32 << 2) } else { 0 };
            let addr = ep0_ring.push(buf, len as u32, (TRB_TYPE_DATA << 10) | flags);
            (addr, len as usize)
        });
        let status_dir = match data_buf {
            Some((_, _, true)) => 0u32,
            _ => 1u32 << 16,
        };
        let status_trb = ep0_ring.push(0, 0, (TRB_TYPE_STATUS << 10) | (1 << 5) | status_dir);
        self.ring_doorbell(slot_id, 1);

        let mut data_got = data_buf.map_or(0, |(_, l, _)| l as usize);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms.saturating_mul(1_000_000));
        let mut events_seen = 0usize;
        while cpu::now_nanos() < deadline {
            if max_events.is_some_and(|cap| events_seen >= cap) {
                break;
            }
            if let Some(ev) = self.pop_event() {
                events_seen += 1;
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == slot_id && ev_dci == 1 {
                        let cc = (ev.status >> 24) & 0xFF;
                        if let Some((d_addr, d_len)) = data_trb
                            && ev.param == d_addr
                        {
                            if cc == 1 || cc == 13 {
                                let residual = (ev.status & 0x00FF_FFFF) as usize;
                                data_got = d_len.saturating_sub(residual);
                                continue;
                            }
                            let recovered = self.reset_ep0_halt_with(
                                slot_id,
                                ep0_ring,
                                cmd_timeout_ms,
                                extra_transfer,
                            );
                            return if cc == 6 {
                                Ep0TransferOutcome::Stall { recovered }
                            } else {
                                Ep0TransferOutcome::Error { recovered }
                            };
                        }
                        if ev.param == status_trb {
                            if cc == 1 || cc == 13 {
                                return Ep0TransferOutcome::Completed(data_got);
                            }
                            let recovered = self.reset_ep0_halt_with(
                                slot_id,
                                ep0_ring,
                                cmd_timeout_ms,
                                extra_transfer,
                            );
                            return if cc == 6 {
                                Ep0TransferOutcome::Stall { recovered }
                            } else {
                                Ep0TransferOutcome::Error { recovered }
                            };
                        }
                        if ev.param == setup_trb && cc != 1 && cc != 13 {
                            let recovered = self.reset_ep0_halt_with(
                                slot_id,
                                ep0_ring,
                                cmd_timeout_ms,
                                extra_transfer,
                            );
                            return if cc == 6 {
                                Ep0TransferOutcome::Stall { recovered }
                            } else {
                                Ep0TransferOutcome::Error { recovered }
                            };
                        }
                        continue;
                    }
                    if !extra_transfer(ev) {
                        self.dispatch_transfer_event(ev);
                    }
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        let recovered = self.stop_and_reset_ep_ring_with(
            slot_id,
            1,
            ep0_ring,
            cmd_timeout_ms,
            extra_transfer,
        );
        Ep0TransferOutcome::Timeout { recovered }
    }

    fn control_transfer(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len(slot_id, ep0_ring, setup_packet, data_buf)
            .is_some()
    }

    fn reset_ep0_halt_with(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        self.reset_halted_ep_ring_with(slot_id, 1, ep0_ring, cmd_timeout_ms, extra_transfer)
    }

    fn clear_ep_halt(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        dci: u8,
        ep_addr: u8,
        ring: &mut TrbRing,
    ) {
        let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
        let _ = self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl);
        let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
        let _ = self.send_command(deq, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
        let _ = self.control_transfer(
            slot_id,
            ep0_ring,
            make_setup(0x02, 1, 0, ep_addr as u16, 0),
            None,
        );
    }

    fn bulk_transfer(&mut self, ring: &mut TrbRing, op: BulkOp) -> Result<(), u32> {
        let ep_mps = (op.mps as usize).max(1);
        let total_packets = op.total_len.div_ceil(ep_mps);
        let mut buf_phys = op.buf_phys;
        let mut done = 0usize;
        let mut len = op.total_len;
        let mut last_trb = 0u64;
        let mut pushed = 0usize;
        while len > 0 {
            let to_64k = (0x1_0000u64 - (buf_phys & 0xFFFF)) as usize;
            let chunk = len.min(to_64k).min(16_384);
            let is_last = chunk == len;
            let td_size = if is_last {
                0u32
            } else {
                let xfer_pkts = (done + chunk) / ep_mps;
                total_packets.saturating_sub(xfer_pkts).min(31) as u32
            };
            let status = (chunk as u32) | (td_size << 17);
            let mut ctrl = TRB_TYPE_NORMAL << 10;
            if !is_last {
                ctrl |= 1 << 4; // Chain bit
            } else {
                ctrl |= 1 << 5; // Interrupt On Completion
                if op.dir_in {
                    ctrl |= 1 << 2; // ISP
                }
            }
            last_trb = ring.push(buf_phys, status, ctrl);
            buf_phys += chunk as u64;
            done += chunk;
            len -= chunk;
            pushed += 1;
        }
        if pushed == 0 {
            return Ok(());
        }
        self.ring_doorbell(op.slot_id, op.dci as u32);
        let deadline = cpu::now_nanos().saturating_add(op.timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == op.slot_id && ev_dci == op.dci {
                        let cc = (ev.status >> 24) & 0xFF;
                        if cc != 1 && cc != 13 {
                            return Err(cc);
                        }
                        if ev.param == last_trb || ev.param == 0 {
                            return Ok(());
                        }
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        Err(0xFF)
    }

    fn bot_reset(&mut self, disk: &mut UsbDisk) {
        let _ = self.control_transfer(
            disk.slot_id,
            &mut disk.ep0_ring,
            make_setup(0x21, 0xFF, 0, disk.iface_num as u16, 0),
            None,
        );
        self.wait_us_draining(20_000);
        self.clear_ep_halt(
            disk.slot_id,
            &mut disk.ep0_ring,
            disk.in_dci,
            disk.in_ep,
            &mut disk.in_ring,
        );
        self.clear_ep_halt(
            disk.slot_id,
            &mut disk.ep0_ring,
            disk.out_dci,
            disk.out_ep,
            &mut disk.out_ring,
        );
    }

    fn msc_scsi_in(
        &mut self,
        disk: &mut UsbDisk,
        cdb: &[u8],
        data_phys: u64,
        data_len: usize,
    ) -> Result<u8, &'static str> {
        let tag = disk.next_tag;
        disk.next_tag = disk.next_tag.wrapping_add(1).max(1);
        let mut cbw = [0u8; 31];
        cbw[0..4].copy_from_slice(&0x4342_5355u32.to_le_bytes());
        cbw[4..8].copy_from_slice(&tag.to_le_bytes());
        cbw[8..12].copy_from_slice(&(data_len as u32).to_le_bytes());
        cbw[12] = if data_len > 0 { 0x80 } else { 0x00 };
        cbw[13] = 0;
        cbw[14] = cdb.len() as u8;
        cbw[15..15 + cdb.len()].copy_from_slice(cdb);
        unsafe {
            core::ptr::copy_nonoverlapping(cbw.as_ptr(), disk.cmd_buf_phys as *mut u8, 31);
        }
        if let Err(cc) = self.bulk_transfer(
            &mut disk.out_ring,
            BulkOp {
                slot_id: disk.slot_id,
                dci: disk.out_dci,
                mps: disk.out_mps,
                buf_phys: disk.cmd_buf_phys,
                total_len: 31,
                dir_in: false,
                timeout_ms: 2_000,
            },
        ) {
            if disk.err_logs < 8 {
                disk.err_logs += 1;
                kprintln!(
                    "[xhci] USB BOT CBW err cc={:#x} slot={} dci={} op={:#x}",
                    cc,
                    disk.slot_id,
                    disk.out_dci,
                    cdb[0]
                );
            }
            self.bot_reset(disk);
            return Err("USB BOT CBW transfer failed");
        }
        if data_len > 0 {
            if let Err(cc) = self.bulk_transfer(
                &mut disk.in_ring,
                BulkOp {
                    slot_id: disk.slot_id,
                    dci: disk.in_dci,
                    mps: disk.in_mps,
                    buf_phys: data_phys,
                    total_len: data_len,
                    dir_in: true,
                    timeout_ms: 4_000,
                },
            ) {
                if disk.err_logs < 8 {
                    disk.err_logs += 1;
                    kprintln!(
                        "[xhci] USB BOT data err cc={:#x} slot={} dci={} len={} op={:#x}",
                        cc,
                        disk.slot_id,
                        disk.in_dci,
                        data_len,
                        cdb[0]
                    );
                }
                if cc == 6 {
                    self.clear_ep_halt(
                        disk.slot_id,
                        &mut disk.ep0_ring,
                        disk.in_dci,
                        disk.in_ep,
                        &mut disk.in_ring,
                    );
                } else {
                    self.bot_reset(disk);
                    return Err("USB BOT data transfer failed");
                }
            }
        }
        let csw_phys = disk.cmd_buf_phys + 64;
        unsafe {
            core::ptr::write_bytes(csw_phys as *mut u8, 0, 16);
        }
        let csw_op = BulkOp {
            slot_id: disk.slot_id,
            dci: disk.in_dci,
            mps: disk.in_mps,
            buf_phys: csw_phys,
            total_len: 13,
            dir_in: true,
            timeout_ms: 2_000,
        };
        let mut csw_res = self.bulk_transfer(&mut disk.in_ring, csw_op);
        if csw_res == Err(6) {
            self.clear_ep_halt(
                disk.slot_id,
                &mut disk.ep0_ring,
                disk.in_dci,
                disk.in_ep,
                &mut disk.in_ring,
            );
            csw_res = self.bulk_transfer(
                &mut disk.in_ring,
                BulkOp {
                    slot_id: disk.slot_id,
                    dci: disk.in_dci,
                    mps: disk.in_mps,
                    buf_phys: csw_phys,
                    total_len: 13,
                    dir_in: true,
                    timeout_ms: 2_000,
                },
            );
        }
        if let Err(cc) = csw_res {
            if disk.err_logs < 8 {
                disk.err_logs += 1;
                kprintln!(
                    "[xhci] USB BOT CSW err cc={:#x} slot={} dci={} op={:#x}",
                    cc,
                    disk.slot_id,
                    disk.in_dci,
                    cdb[0]
                );
            }
            self.bot_reset(disk);
            return Err("USB BOT CSW transfer failed");
        }
        let csw = unsafe { core::slice::from_raw_parts(csw_phys as *const u8, 13) };
        let sig = u32::from_le_bytes([csw[0], csw[1], csw[2], csw[3]]);
        let got_tag = u32::from_le_bytes([csw[4], csw[5], csw[6], csw[7]]);
        let status = csw[12];
        if sig != 0x5342_5355 || got_tag != tag || status >= 2 {
            self.bot_reset(disk);
            return Err("USB BOT CSW protocol error");
        }
        Ok(status)
    }

    fn msc_read_sectors(
        &mut self,
        disk: &mut UsbDisk,
        lba: u64,
        count: usize,
    ) -> Result<(), &'static str> {
        let byte_len = count.checked_mul(disk.sector_size).ok_or("USB read overflow")?;
        if byte_len > MSC_BOUNCE_BYTES {
            return Err("USB bounce overflow");
        }
        let mut cdb16 = [0u8; 16];
        let cdb: &[u8] = if lba.saturating_add(count as u64) <= 0xFFFF_FFFF && count <= 0xFFFF {
            cdb16[0] = 0x28;
            cdb16[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
            cdb16[7..9].copy_from_slice(&(count as u16).to_be_bytes());
            &cdb16[..10]
        } else {
            cdb16[0] = 0x88;
            cdb16[2..10].copy_from_slice(&lba.to_be_bytes());
            cdb16[10..14].copy_from_slice(&(count as u32).to_be_bytes());
            &cdb16[..16]
        };
        let bounce = disk.bounce_phys;
        for attempt in 0..3 {
            match self.msc_scsi_in(disk, cdb, bounce, byte_len) {
                Ok(0) => return Ok(()),
                Ok(_) if attempt < 2 => {
                    let sense = [0x03, 0, 0, 0, 18, 0];
                    let _ = self.msc_scsi_in(disk, &sense, bounce, 18);
                    self.wait_us_draining(50_000);
                }
                _ if attempt < 2 => self.wait_us_draining(50_000),
                _ => return Err("USB SCSI READ failed"),
            }
        }
        Err("USB SCSI READ failed")
    }

    fn bind_msc(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        mut ep0_ring: TrbRing,
        msc: FoundMsc,
    ) -> ProbeOutcome {
        let _ = self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x01, 0x0B, 0, msc.iface_num as u16, 0),
            None,
        );
        let in_dci = (msc.bulk_in_ep & 0x0F) * 2 + 1;
        let out_dci = (msc.bulk_out_ep & 0x0F) * 2;
        if in_dci < 2 || in_dci >= 32 || out_dci < 2 || out_dci >= 32 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let (Some(in_ring), Some(out_ring), Some(cmd_buf_phys), Some(bounce_phys)) = (
            TrbRing::new(),
            TrbRing::new(),
            mem::alloc_dma_zeroed(4096, 4096),
            mem::alloc_dma_zeroed(MSC_BOUNCE_BYTES, 4096),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let add_flags = 1u32 | (1u32 << in_dci) | (1u32 << out_dci);
            let max_entries = (in_dci.max(out_dci)) as u32;
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            for (dci, ep_type, mps, burst, ring_phys) in [
                (in_dci, 6u32, msc.bulk_in_mps as u32, msc.bulk_in_burst as u32, in_ring.phys),
                (out_dci, 2u32, msc.bulk_out_mps as u32, msc.bulk_out_burst as u32, out_ring.phys),
            ] {
                let ep_c = self.ctx_ptr(in_ctx, dci as usize + 1);
                ep_c.add(1)
                    .write_volatile((3 << 1) | (ep_type << 3) | (burst << 8) | (mps << 16));
                let deq = ring_phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                ep_c.add(4).write_volatile(3072);
            }
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        let mut disk = UsbDisk {
            port: route.root_port,
            route: route.route_string,
            slot_id,
            iface_num: msc.iface_num,
            in_ep: msc.bulk_in_ep,
            in_dci,
            in_mps: msc.bulk_in_mps,
            out_ep: msc.bulk_out_ep,
            out_dci,
            out_mps: msc.bulk_out_mps,
            ep0_ring,
            in_ring,
            out_ring,
            cmd_buf_phys,
            bounce_phys,
            next_tag: 1,
            err_logs: 0,
            sector_size: 512,
            total_sectors: 0,
            vendor_product: String::from("USB Storage"),
        };
        let inq = [0x12, 0, 0, 0, 36, 0];
        if self.msc_scsi_in(&mut disk, &inq, bounce_phys, 36) == Ok(0) {
            let raw = unsafe { core::slice::from_raw_parts(bounce_phys as *const u8, 36) };
            let txt: String = raw[8..32]
                .iter()
                .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { ' ' })
                .collect();
            let trimmed = txt.split_whitespace().collect::<Vec<_>>().join(" ");
            if !trimmed.is_empty() {
                disk.vendor_product = trimmed;
            }
        }
        let sense = [0x03, 0, 0, 0, 18, 0];
        for _ in 0..6 {
            let tur = [0x00, 0, 0, 0, 0, 0];
            match self.msc_scsi_in(&mut disk, &tur, bounce_phys, 0) {
                Ok(0) => break,
                Ok(_) => {
                    let _ = self.msc_scsi_in(&mut disk, &sense, bounce_phys, 18);
                }
                Err(_) => {}
            }
            self.wait_us_draining(150_000);
        }
        let mut cap_ok = false;
        let rc10 = [0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for _ in 0..4 {
            match self.msc_scsi_in(&mut disk, &rc10, bounce_phys, 8) {
                Ok(0) => {
                    let b = unsafe { core::slice::from_raw_parts(bounce_phys as *const u8, 8) };
                    let last_lba = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                    let blk_len = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as usize;
                    if last_lba == 0xFFFF_FFFF {
                        let rc16 = [0x9E, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0];
                        if self.msc_scsi_in(&mut disk, &rc16, bounce_phys, 32) == Ok(0) {
                            let b16 = unsafe { core::slice::from_raw_parts(bounce_phys as *const u8, 12) };
                            disk.total_sectors = u64::from_be_bytes(b16[0..8].try_into().unwrap_or([0; 8])).saturating_add(1);
                            disk.sector_size = (u32::from_be_bytes(b16[8..12].try_into().unwrap_or([0; 4])) as usize).clamp(512, 4096);
                            cap_ok = disk.total_sectors > 0;
                        }
                    } else if blk_len >= 512 && blk_len <= 4096 {
                        disk.total_sectors = (last_lba as u64) + 1;
                        disk.sector_size = blk_len;
                        cap_ok = true;
                    }
                    if cap_ok {
                        break;
                    }
                }
                Ok(_) => {
                    let _ = self.msc_scsi_in(&mut disk, &sense, bounce_phys, 18);
                }
                Err(_) => {}
            }
            self.wait_us_draining(150_000);
        }
        if !cap_ok {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        kprintln!(
            "[xhci] Bound USB Mass Storage '{}' on {:02x}:{:02x}.{} port={} (slot={} speed={} mps={}/{} burst={}/{} {} GiB, bs={}B)",
            disk.vendor_product,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot_id,
            speed,
            msc.bulk_in_mps,
            msc.bulk_out_mps,
            msc.bulk_in_burst,
            msc.bulk_out_burst,
            disk.total_sectors.saturating_mul(disk.sector_size as u64) / (1024 * 1024 * 1024),
            disk.sector_size,
        );
        self.msc_devices.push(Some(disk));
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_usb_string_utf16(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        desc_buf: u64,
        str_idx: u8,
    ) -> String {
        if str_idx == 0 {
            return String::new();
        }
        let Some(got) = self.control_transfer_len(
            slot_id,
            ep0_ring,
            make_setup(0x80, 6, 0x0300 | (str_idx as u16), 0x0409, 128),
            Some((desc_buf, 128, true)),
        ) else {
            return String::new();
        };
        if got < 2 {
            return String::new();
        }
        let raw = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, got) };
        cranos_runtime::usb_adb::parse_usb_string_utf16le(raw).unwrap_or_default()
    }

    unsafe fn write_bulk_ep_ctx(
        &self,
        in_ctx: u64,
        dci: u8,
        is_in: bool,
        mps: u16,
        burst: u8,
        ring_phys: u64,
    ) {
        let ep_type = if is_in { 6u32 } else { 2u32 };
        let ep_c = self.ctx_ptr(in_ctx, dci as usize + 1);
        unsafe {
            ep_c.add(1).write_volatile(
                (3 << 1) | (ep_type << 3) | ((burst as u32) << 8) | ((mps as u32) << 16),
            );
            let deq = ring_phys | 1;
            ep_c.add(2).write_volatile(deq as u32);
            ep_c.add(3).write_volatile((deq >> 32) as u32);
            ep_c.add(4).write_volatile(4096);
        }
    }

    fn bind_ncm(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        desc_buf: u64,
        mut ep0_ring: TrbRing,
        meta: UsbDeviceMeta,
        ncm: cranos_runtime::usb_ncm::NcmConfig,
        adb_opt: Option<cranos_runtime::usb_adb::AdbConfig>,
    ) -> ProbeOutcome {
        let (vendor, product) = (meta.vendor, meta.product);
        let in_dci = (ncm.bulk_in_ep & 0x0F) * 2 + 1;
        let out_dci = (ncm.bulk_out_ep & 0x0F) * 2;
        if !(2..32).contains(&in_dci) || !(2..32).contains(&out_dci) {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        // CDC-NCM 1.0 §7.2: put Data interface into alt 0 before querying/setting NTB parameters.
        if ncm.data_alt != 0 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x01, 0x0B, 0, ncm.data_iface as u16, 0),
                None,
            );
        }

        let params = if self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0xA1, 0x80, 0, ncm.comm_iface as u16, 28),
            Some((desc_buf, 28, true)),
        ) == Some(28)
        {
            let raw = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 28) };
            cranos_runtime::usb_ncm::NtbParams::parse(raw).unwrap_or_default()
        } else {
            cranos_runtime::usb_ncm::NtbParams::default()
        };

        // CDC-NCM 1.0 §6.2.4: only issue SET_NTB_FORMAT(NTB16 = 0) when NTB32 is also supported.
        if params.supports_ntb32 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x21, 0x84, 0, ncm.comm_iface as u16, 0),
                None,
            );
        }
        let in_ntb_size = params.negotiated_in_size(NCM_SLOT_BYTES);
        unsafe {
            core::ptr::copy_nonoverlapping(
                in_ntb_size.to_le_bytes().as_ptr(),
                desc_buf as *mut u8,
                4,
            );
        }
        let _ = self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x21, 0x86, 0, ncm.comm_iface as u16, 4),
            Some((desc_buf, 4, false)),
        );

        // Activate CDC Data alternate setting carrying the Bulk IN/OUT endpoints.
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x01, 0x0B, ncm.data_alt as u16, ncm.data_iface as u16, 0),
            None,
        ) && ncm.data_alt != 0
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        // Enable promiscuous + all-multicast + directed + broadcast + multicast so IPv6 NDP
        // and ff02::1 link-local discovery flow transparently to the VR guest TAP interface.
        let _ = self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x21, 0x43, 0x001F, ncm.comm_iface as u16, 0),
            None,
        );

        let mut mac = [
            0x02,
            0x43,
            0x52,
            0x4E,
            (vendor & 0xFF) as u8,
            (product & 0xFF) as u8,
        ];
        if ncm.mac_string_idx != 0
            && let Some(got) = self.control_transfer_len(
                slot_id,
                &mut ep0_ring,
                make_setup(0x80, 6, 0x0300 | (ncm.mac_string_idx as u16), 0x0409, 64),
                Some((desc_buf, 64, true)),
            )
            && got >= 26
        {
            let s = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, got) };
            if let Some(parsed) = cranos_runtime::usb_ncm::parse_mac_utf16le(s) {
                mac = parsed;
            }
        }

        let (Some(mut in_ring), Some(out_ring), Some(rx_buf_phys), Some(tx_buf_phys)) = (
            TrbRing::new(),
            TrbRing::new(),
            mem::alloc_dma_zeroed(NCM_RX_SLOTS * NCM_SLOT_BYTES, 65_536),
            mem::alloc_dma_zeroed(NCM_TX_SLOTS * NCM_SLOT_BYTES, 65_536),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        let composite_adb = adb_opt.and_then(|adb| {
            let adb_in_dci = (adb.bulk_in_ep & 0x0F) * 2 + 1;
            let adb_out_dci = (adb.bulk_out_ep & 0x0F) * 2;
            if !(2..32).contains(&adb_in_dci)
                || !(2..32).contains(&adb_out_dci)
                || adb_in_dci == in_dci
                || adb_out_dci == out_dci
            {
                return None;
            }
            let adb_in_ring = TrbRing::new()?;
            let adb_out_ring = TrbRing::new()?;
            let adb_dma = mem::alloc_dma_zeroed(ADB_BOUNCE_BYTES, 65_536)?;
            Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, adb_dma))
        });

        let serial = if composite_adb.is_some() {
            self.read_usb_string_utf16(slot_id, &mut ep0_ring, desc_buf, meta.serial_str_idx)
        } else {
            String::new()
        };

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32 | (1u32 << in_dci) | (1u32 << out_dci);
            let mut max_entries = in_dci.max(out_dci) as u32;
            if let Some((_, adb_in_dci, adb_out_dci, _, _, _)) = composite_adb.as_ref() {
                add_flags |= (1u32 << *adb_in_dci) | (1u32 << *adb_out_dci);
                max_entries = max_entries.max((*adb_in_dci).max(*adb_out_dci) as u32);
            }
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            self.write_bulk_ep_ctx(in_ctx, in_dci, true, ncm.bulk_in_mps, ncm.bulk_in_burst, in_ring.phys);
            self.write_bulk_ep_ctx(in_ctx, out_dci, false, ncm.bulk_out_mps, ncm.bulk_out_burst, out_ring.phys);
            if let Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, _)) =
                composite_adb.as_ref()
            {
                self.write_bulk_ep_ctx(in_ctx, *adb_in_dci, true, adb.bulk_in_mps, adb.bulk_in_burst, adb_in_ring.phys);
                self.write_bulk_ep_ctx(in_ctx, *adb_out_dci, false, adb.bulk_out_mps, adb.bulk_out_burst, adb_out_ring.phys);
            }
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        for slot_idx in 0..NCM_RX_SLOTS {
            let slot_buf = rx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
            in_ring.push(
                slot_buf,
                in_ntb_size,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
            );
        }
        self.ring_doorbell(slot_id, in_dci as u32);

        kprintln!(
            "[xhci] Bound USB CDC-NCM {:04x}:{:04x} on {:02x}:{:02x}.{} port={} (slot={} speed={} mps={}/{} burst={}/{} ntb={}/{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x})",
            vendor,
            product,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot_id,
            speed,
            ncm.bulk_in_mps,
            ncm.bulk_out_mps,
            ncm.bulk_in_burst,
            ncm.bulk_out_burst,
            in_ntb_size,
            params.out_max_size,
            mac[0],
            mac[1],
            mac[2],
            mac[3],
            mac[4],
            mac[5],
        );

        crate::net::usb::attach_device(vendor, product, mac);
        self.ncm_device = Some(NcmDevice {
            port: route.root_port,
            route: route.route_string,
            slot_id,
            in_ep: ncm.bulk_in_ep,
            in_dci,
            out_ep: ncm.bulk_out_ep,
            out_dci,
            out_mps: ncm.bulk_out_mps,
            in_ntb_size,
            params,
            ep0_ring,
            in_ring,
            out_ring,
            rx_buf_phys,
            tx_buf_phys,
            rx_head: 0,
            rx_tail: 0,
            tx_tail: 0,
            tx_in_flight: 0,
            tx_seq: 0,
            rx_errors: 0,
            tx_errors: 0,
            in_halted: false,
            out_halted: false,
        });
        if let Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, adb_dma)) =
            composite_adb
        {
            kprintln!(
                "[xhci] Bound composite USB ADB {:04x}:{:04x} on port={} (slot={} in_ep={:#x}/{} out_ep={:#x}/{} serial='{}')",
                vendor,
                product,
                format_port(route.root_port, route.route_string),
                slot_id,
                adb.bulk_in_ep,
                adb.bulk_in_mps,
                adb.bulk_out_ep,
                adb.bulk_out_mps,
                serial,
            );
            self.adb_device = Some(AdbDevice {
                port: route.root_port,
                route: route.route_string,
                slot_id,
                vendor,
                product,
                serial,
                in_ep: adb.bulk_in_ep,
                in_dci: adb_in_dci,
                in_mps: adb.bulk_in_mps,
                out_ep: adb.bulk_out_ep,
                out_dci: adb_out_dci,
                out_mps: adb.bulk_out_mps,
                ep0_ring: None,
                in_ring: adb_in_ring,
                out_ring: adb_out_ring,
                in_dma_phys: adb_dma,
                out_dma_phys: adb_dma + ADB_OUT_DMA_OFFSET,
                in_pending: false,
                in_halted: false,
                in_last_err: 0,
                in_zlp_seen: false,
                rx_buf: Vec::new(),
                rx_pos: 0,
                composite_ncm: true,
            });
        }
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn bind_adb(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        desc_buf: u64,
        mut ep0_ring: TrbRing,
        meta: UsbDeviceMeta,
        adb: cranos_runtime::usb_adb::AdbConfig,
    ) -> ProbeOutcome {
        let in_dci = (adb.bulk_in_ep & 0x0F) * 2 + 1;
        let out_dci = (adb.bulk_out_ep & 0x0F) * 2;
        if !(2..32).contains(&in_dci) || !(2..32).contains(&out_dci) {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let (Some(in_ring), Some(out_ring), Some(dma_phys)) = (
            TrbRing::new(),
            TrbRing::new(),
            mem::alloc_dma_zeroed(ADB_BOUNCE_BYTES, 65_536),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        let serial =
            self.read_usb_string_utf16(slot_id, &mut ep0_ring, desc_buf, meta.serial_str_idx);

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let add_flags = 1u32 | (1u32 << in_dci) | (1u32 << out_dci);
            let max_entries = in_dci.max(out_dci) as u32;
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            self.write_bulk_ep_ctx(in_ctx, in_dci, true, adb.bulk_in_mps, adb.bulk_in_burst, in_ring.phys);
            self.write_bulk_ep_ctx(in_ctx, out_dci, false, adb.bulk_out_mps, adb.bulk_out_burst, out_ring.phys);
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        kprintln!(
            "[xhci] Bound USB ADB {:04x}:{:04x} on {:02x}:{:02x}.{} port={} (slot={} speed={} in_ep={:#x}/{} out_ep={:#x}/{} serial='{}')",
            meta.vendor,
            meta.product,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot_id,
            speed,
            adb.bulk_in_ep,
            adb.bulk_in_mps,
            adb.bulk_out_ep,
            adb.bulk_out_mps,
            serial,
        );

        self.adb_device = Some(AdbDevice {
            port: route.root_port,
            route: route.route_string,
            slot_id,
            vendor: meta.vendor,
            product: meta.product,
            serial,
            in_ep: adb.bulk_in_ep,
            in_dci,
            in_mps: adb.bulk_in_mps,
            out_ep: adb.bulk_out_ep,
            out_dci,
            out_mps: adb.bulk_out_mps,
            ep0_ring: Some(ep0_ring),
            in_ring,
            out_ring,
            in_dma_phys: dma_phys,
            out_dma_phys: dma_phys + ADB_OUT_DMA_OFFSET,
            in_pending: false,
            in_halted: false,
            in_last_err: 0,
            in_zlp_seen: false,
            rx_buf: Vec::new(),
            rx_pos: 0,
            composite_ncm: false,
        });
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn stop_and_reset_ep_ring_with(
        &mut self,
        slot_id: u8,
        dci: u8,
        ring: &TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
        let stop_res = self.send_command_cc_timeout_with(
            0,
            (TRB_TYPE_STOP_EP << 10) | ep_ctrl,
            cmd_timeout_ms,
            extra_transfer,
        );
        if let Err(cc) = stop_res {
            kprintln!(
                "[xhci] STOP_EP slot={} dci={} failed cc={}",
                slot_id,
                dci,
                cc
            );
        }
        // Drain any stopped transfer event emitted by STOP_EP while forwarding sibling completions.
        let drain_ns = cmd_timeout_ms.min(2).saturating_mul(1_000_000);
        let dl = cpu::now_nanos().saturating_add(drain_ns);
        while cpu::now_nanos() < dl {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == slot_id && ev_dci == dci {
                        break;
                    }
                    if !extra_transfer(ev) {
                        self.dispatch_transfer_event(ev);
                    }
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
        if matches!(stop_res, Ok(_) | Err(19)) {
            if self
                .send_command_cc_timeout_with(
                    deq,
                    (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok()
            {
                return true;
            }
            if self
                .send_command_cc_timeout_with(
                    0,
                    (TRB_TYPE_RESET_EP << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok()
                && self
                    .send_command_cc_timeout_with(
                        deq,
                        (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                        cmd_timeout_ms,
                        extra_transfer,
                    )
                    .is_ok()
            {
                return true;
            }
        }
        false
    }

    fn reset_halted_ep_ring_with(
        &mut self,
        slot_id: u8,
        dci: u8,
        ring: &TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
        let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
        match self.send_command_cc_timeout_with(
            0,
            (TRB_TYPE_RESET_EP << 10) | ep_ctrl,
            cmd_timeout_ms,
            extra_transfer,
        ) {
            Ok(_) => self
                .send_command_cc_timeout_with(
                    deq,
                    (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok(),
            Err(19) => self.stop_and_reset_ep_ring_with(
                slot_id,
                dci,
                ring,
                cmd_timeout_ms,
                extra_transfer,
            ),
            Err(_) => false,
        }
    }

    fn stop_and_reset_ep_ring(&mut self, slot_id: u8, dci: u8, ring: &TrbRing) {
        let _ = self.stop_and_reset_ep_ring_with(slot_id, dci, ring, 500, &mut |_| false);
    }

    fn clear_adb_ep_halt(&mut self, adb: &mut AdbDevice, is_in: bool) {
        let (dci, ep_addr) = if is_in {
            adb.in_pending = false;
            adb.in_halted = false;
            (adb.in_dci, adb.in_ep)
        } else {
            (adb.out_dci, adb.out_ep)
        };
        let ring = if is_in {
            &mut adb.in_ring
        } else {
            &mut adb.out_ring
        };
        if let Some(ref mut ep0) = adb.ep0_ring {
            self.clear_ep_halt(adb.slot_id, ep0, dci, ep_addr, ring);
        } else if let Some(mut ncm) = self.ncm_device.take() {
            if ncm.slot_id == adb.slot_id {
                self.clear_ep_halt(adb.slot_id, &mut ncm.ep0_ring, dci, ep_addr, ring);
            }
            self.ncm_device = Some(ncm);
        } else {
            let ep_ctrl = ((dci as u32) << 16) | ((adb.slot_id as u32) << 24);
            let _ = self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl);
            let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
            let _ = self.send_command(deq, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
        }
    }

    fn adb_arm_in(&mut self, adb: &mut AdbDevice) {
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if !adb.in_pending {
            adb.in_ring.push(
                adb.in_dma_phys,
                ADB_IN_XFER_BYTES,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2), // IOC | ISP
            );
            adb.in_pending = true;
            self.ring_doorbell(adb.slot_id, adb.in_dci as u32);
        }
    }

    fn adb_bulk_in_once(
        &mut self,
        adb: &mut AdbDevice,
        dst: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, String> {
        if dst.is_empty() {
            return Ok(0);
        }
        let buffered = adb.take_buffered(dst);
        if buffered > 0 {
            return Ok(buffered);
        }
        if adb.in_zlp_seen {
            adb.in_zlp_seen = false;
            return Ok(0);
        }
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if adb.in_last_err != 0 {
            let cc = core::mem::take(&mut adb.in_last_err);
            return Err(alloc::format!("USB ADB IN error cc={cc}"));
        }
        self.adb_arm_in(adb);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        if adb.in_halted {
                            self.clear_adb_ep_halt(adb, true);
                        }
                        if adb.in_last_err != 0 {
                            let cc = core::mem::take(&mut adb.in_last_err);
                            return Err(alloc::format!("USB ADB IN error cc={cc}"));
                        }
                        let got = adb.take_buffered(dst);
                        if got > 0 {
                            return Ok(got);
                        }
                        if adb.in_zlp_seen {
                            adb.in_zlp_seen = false;
                            return Ok(0);
                        }
                        // Stopped transfer event (cc 26..=28): re-arm immediately.
                        self.adb_arm_in(adb);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        // Leave the Bulk IN TRB armed so late packets arrive without STOP_EP disruption.
        Err(String::from("USB ADB IN timed out"))
    }

    fn adb_bulk_out_chunk(
        &mut self,
        adb: &mut AdbDevice,
        chunk: &[u8],
        timeout_ms: u64,
    ) -> Result<(), String> {
        let len = chunk.len();
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    adb.out_dma_phys as *mut u8,
                    len,
                );
            }
        }
        let _ = adb.out_ring.push(
            adb.out_dma_phys,
            len as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5), // IOC
        );
        self.ring_doorbell(adb.slot_id, adb.out_dci as u32);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.out_dci {
                        let cc = (ev.status >> 24) & 0xFF;
                        if cc == 1 || cc == 13 {
                            return Ok(());
                        }
                        if cc == 6 {
                            self.clear_adb_ep_halt(adb, false);
                        } else if matches!(cc, 3 | 4) {
                            self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
                        }
                        return Err(alloc::format!("USB ADB OUT error cc={cc}"));
                    }
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
        Err(String::from("USB ADB OUT timed out"))
    }

    fn record_bound_slot(&mut self, route: UsbRoute, slot_id: u8) {
        if route.depth == 0 {
            let idx = (route.root_port as usize).min(MAX_PORTS_TRACKED - 1);
            self.port_bound_slot[idx] = slot_id;
            self.port_probe_attempts[idx] = 0;
            self.port_next_retry_ns[idx] = 0;
        } else {
            self.port_child_slots.push((route.root_port, slot_id));
        }
    }

    fn ctx_ptr(&self, base: u64, index: usize) -> *mut u32 {
        (base + (index * self.ctx_size) as u64) as *mut u32
    }

    fn disable_slot_confirmed(&mut self, slot_id: u8) -> bool {
        if slot_id == 0 {
            return true;
        }
        let res = self.send_command_cc(
            0,
            (TRB_TYPE_DISABLE_SLOT << 10) | ((slot_id as u32) << 24),
        );
        // cc == 1 (Success) or cc == 11 (Slot Not Enabled) confirms hardware no longer owns slot DMA.
        let stopped = matches!(res, Ok(_) | Err(11));
        if stopped {
            unsafe {
                ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(0);
            }
        }
        stopped
    }

    fn disable_slot(&mut self, slot_id: u8) {
        let _ = self.disable_slot_confirmed(slot_id);
    }

    fn alloc_generic_dma_page(&mut self) -> Option<u64> {
        self.generic_dma_pool.alloc_with(
            || mem::alloc_dma_zeroed(GENERIC_USB_DMA_BYTES, 4096),
            |pa| unsafe {
                core::ptr::write_bytes(pa as *mut u8, 0, GENERIC_USB_DMA_BYTES);
            },
        )
    }

    fn detach_port(&mut self, port: u8) {
        let idx = (port as usize).min(MAX_PORTS_TRACKED - 1);
        let prev_count = self.hid_devices.len();
        self.hid_devices.iter().filter(|d| d.port == port).for_each(HidDevice::release_keys);
        self.hid_devices.retain(|d| d.port != port);
        for slot_opt in &mut self.msc_devices {
            if slot_opt.as_ref().is_some_and(|d| d.port == port) {
                *slot_opt = None;
            }
        }
        if self.ncm_device.as_ref().is_some_and(|d| d.port == port) {
            let route = self.ncm_device.as_ref().map_or(0, |d| d.route);
            self.ncm_device = None;
            crate::net::usb::detach_device();
            kprintln!(
                "[xhci] Unplugged USB CDC-NCM device on port {}",
                format_port(port, route)
            );
        }
        if self.adb_device.as_ref().is_some_and(|d| d.port == port) {
            let route = self.adb_device.as_ref().map_or(0, |d| d.route);
            self.adb_device = None;
            crate::adb::on_usb_detached();
            kprintln!(
                "[xhci] Unplugged USB ADB device on port {}",
                format_port(port, route)
            );
        }
        let mut detached_generic: Vec<GenericUsbDevice> = Vec::new();
        for slot_opt in &mut self.generic_usb_devices {
            if slot_opt.as_ref().is_some_and(|d| d.port == port)
                && let Some(dev) = slot_opt.take()
            {
                kprintln!(
                    "[xhci] Unplugged mediated USB {:04x}:{:04x} (instance={}) on port {}",
                    dev.vendor_id,
                    dev.product_id,
                    dev.instance_id,
                    format_port(port, dev.route)
                );
                detached_generic.push(dev);
            }
        }
        self.usb_devices.retain(|d| d.port != port);
        let mut child_slots = Vec::new();
        self.port_child_slots.retain(|&(rp, s)| {
            if rp == port {
                child_slots.push(s);
                false
            } else {
                true
            }
        });
        let mut disabled_slots: Vec<(u8, bool)> = Vec::new();
        for child_slot in child_slots.into_iter().rev() {
            let stopped = self.disable_slot_confirmed(child_slot);
            disabled_slots.push((child_slot, stopped));
        }
        let slot = self.port_bound_slot[idx];
        if slot != 0 {
            let stopped = self.disable_slot_confirmed(slot);
            disabled_slots.push((slot, stopped));
            self.port_bound_slot[idx] = 0;
        }
        for dev in detached_generic {
            let hw_stopped = match disabled_slots.iter().find(|&&(s, _)| s == dev.slot_id) {
                Some(&(_, stopped)) => stopped,
                None => self.disable_slot_confirmed(dev.slot_id),
            };
            self.generic_dma_pool.release(&dev.dma_pages(), hw_stopped);
        }
        if self.hid_devices.len() != prev_count {
            kprintln!("[xhci] Unplugged USB HID device(s) on port {}", port);
        }
    }

    fn setup_port_ep0(
        &mut self,
        port: u8,
        force_reset: bool,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> Result<(u8, u32, TrbRing), (ProbeOutcome, &'static str, u32)> {
        let paddr = self.portsc_addr(port);
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected", sc));
        }
        if force_reset || (sc & (1 << 1)) == 0 {
            let reset_val = (sc & 0x0E00_C200) | (1 << 4) | (1 << 21);
            self.wr32(paddr, reset_val);
            if force_reset {
                self.wait_us_draining(15_000);
            }
            let deadline = cpu::now_nanos() + 300_000_000;
            while cpu::now_nanos() < deadline {
                let cur = self.rd32(paddr);
                let pr_done = (cur & (1 << 4)) == 0 && (cur & (1 << 1)) != 0;
                let prc_seen = !force_reset || (cur & (1 << 21)) != 0;
                if pr_done && prc_seen {
                    break;
                }
                self.wait_us_draining(1000);
            }
        }
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected_post_reset", sc));
        }
        if (sc & (1 << 1)) == 0 {
            return Err((ProbeOutcome::Retryable, "not_enabled", sc));
        }
        self.wr32(paddr, (sc & 0x0E00_C200) | (sc & 0x00FE_0000));
        self.wait_us_draining(if force_reset { 50_000 } else { 20_000 });

        let speed = (sc >> 10) & 0xF;
        match self.address_slot(UsbRoute::root(port), speed, dev_ctx, in_ctx, ep0_phys) {
            Ok((slot_id, ep0_ring)) => Ok((slot_id, speed, ep0_ring)),
            Err((step, detail)) => Err((ProbeOutcome::Retryable, step, detail)),
        }
    }

    fn address_slot(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> Result<(u8, TrbRing), (&'static str, u32)> {
        let ep0_mps: u32 = match speed {
            1 | 2 => 8,
            3 => 64,
            4..=6 => 512,
            _ => 64,
        };
        let Some(ev) = self.send_command(0, TRB_TYPE_ENABLE_SLOT << 10) else {
            return Err(("enable_slot", 0));
        };
        let slot_id = ((ev.control >> 24) & 0xFF) as u8;
        if slot_id == 0 {
            return Err(("slot_zero", 0));
        }

        let ep0_ring = TrbRing {
            phys: ep0_phys,
            enq: 0,
            cycle: true,
        };
        unsafe {
            core::ptr::write_bytes(dev_ctx as *mut u8, 0, 32 * self.ctx_size);
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::write_bytes(ep0_phys as *mut u8, 0, RING_LEN * 16);
            ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(dev_ctx);
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(0x3);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            slot_c
                .add(0)
                .write_volatile((1 << 27) | (speed << 20) | (route.route_string & 0x000F_FFFF));
            slot_c.add(1).write_volatile((route.root_port as u32) << 16);
            slot_c
                .add(2)
                .write_volatile((route.tt_slot as u32) | ((route.tt_port as u32) << 8));
            let ep0_c = self.ctx_ptr(in_ctx, 2);
            ep0_c
                .add(1)
                .write_volatile((3 << 1) | (4 << 3) | (ep0_mps << 16));
            let deq = ep0_ring.phys | 1;
            ep0_c.add(2).write_volatile(deq as u32);
            ep0_c.add(3).write_volatile((deq >> 32) as u32);
            ep0_c.add(4).write_volatile(8);
        }

        let _ = self.cmd_ring.push(
            in_ctx,
            0,
            (TRB_TYPE_ADDRESS_DEVICE << 10) | ((slot_id as u32) << 24),
        );
        self.ring_doorbell(0, 0);
        let addr_cc = self
            .wait_event(TRB_TYPE_CMD_COMPLETION, 500)
            .map(|e| (e.status >> 24) & 0xFF)
            .unwrap_or(0xFF);
        if addr_cc != 1 {
            self.disable_slot(slot_id);
            return Err(("address_device", addr_cc));
        }
        self.wait_us_draining(15_000);
        Ok((slot_id, ep0_ring))
    }

    fn update_ep0_mps(&mut self, slot_id: u8, dev_ctx: u64, in_ctx: u64, mps: u32) {
        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(1 << 1);
            core::ptr::copy_nonoverlapping(
                (dev_ctx + self.ctx_size as u64) as *const u8,
                (in_ctx + (2 * self.ctx_size) as u64) as *mut u8,
                self.ctx_size,
            );
            let ep0_c = self.ctx_ptr(in_ctx, 2);
            let d1 = ep0_c.add(1).read_volatile();
            ep0_c.add(1).write_volatile((d1 & 0x0000_FFFF) | (mps << 16));
        }
        let _ = self.send_command(
            in_ctx,
            (TRB_TYPE_EVALUATE_CONTEXT << 10) | ((slot_id as u32) << 24),
        );
    }

    fn hub_port_status(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        buf: u64,
        hub_port: u8,
    ) -> Option<(u16, u16)> {
        if !self.control_transfer(
            slot_id,
            ep0_ring,
            make_setup(0xA3, 0, 0, hub_port as u16, 4),
            Some((buf, 4, true)),
        ) {
            return None;
        }
        let b = unsafe { core::slice::from_raw_parts(buf as *const u8, 4) };
        Some((u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]])))
    }

    fn bind_and_probe_hub(&mut self, hub: HubTarget, mut ep0_ring: TrbRing) -> ProbeOutcome {
        let HubTarget {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            intr_ep,
        } = hub;
        if speed >= 4 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x20, 12, route.depth as u16, 0, 0),
                None,
            );
        }
        let (desc_val, desc_len): (u16, u16) = if speed >= 4 { (0x2A00, 12) } else { (0x2900, 9) };
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0xA0, 6, desc_val, 0, desc_len),
            Some((desc_buf, desc_len, true)),
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        let hd = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, desc_len as usize) };
        if hd[0] < 7 || (hd[1] != 0x29 && hd[1] != 0x2A) {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let num_ports = hd[2].min(15);
        if num_ports == 0 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let chars = u16::from_le_bytes([hd[3], hd[4]]);
        let ttt = if speed == 3 { ((chars >> 5) & 0x3) as u32 } else { 0 };
        let pwr_on_us = ((hd[5] as u64) * 2_000).clamp(20_000, 200_000);

        let intr_cfg = intr_ep.and_then(|(ep_addr, mps, interval)| {
            let dci = (ep_addr & 0x0F) * 2 + 1;
            if !(2..32).contains(&dci) {
                return None;
            }
            Some((dci, mps.max(1) as u32, xhci_intr_interval(speed, interval), TrbRing::new()?))
        });

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32;
            let mut max_entries = 1u32;
            if let Some((dci, mps, iv, ref ring)) = intr_cfg {
                add_flags |= 1u32 << dci;
                max_entries = dci as u32;
                let ep_c = self.ctx_ptr(in_ctx, dci as usize + 1);
                ep_c.add(0).write_volatile(iv << 16);
                ep_c.add(1).write_volatile((3 << 1) | (7 << 3) | (mps << 16));
                let deq = ring.phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                ep_c.add(4).write_volatile(mps | (mps << 16));
            }
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let d0 = slot_c.add(0).read_volatile();
            let entries = ((d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((d0 & !(0x1F << 27)) | (entries << 27) | (1 << 26));
            let d1 = slot_c.add(1).read_volatile();
            slot_c
                .add(1)
                .write_volatile((d1 & 0x00FF_FFFF) | ((num_ports as u32) << 24));
            let d2 = slot_c.add(2).read_volatile();
            slot_c
                .add(2)
                .write_volatile((d2 & !(0x3 << 16)) | (ttt << 16));
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        for hp in 1..=num_ports {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x23, 3, 8, hp as u16, 0),
                None,
            );
        }
        self.wait_us_draining(pwr_on_us + 50_000);

        kprintln!(
            "[xhci] Enumerating USB hub on {:02x}:{:02x}.{} port={} (slot={} speed={} ports={})",
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot_id,
            speed,
            num_ports,
        );

        let mut bound_children = 0usize;
        for hp in 1..=num_ports {
            let Some((st, _)) = self.hub_port_status(slot_id, &mut ep0_ring, desc_buf, hp) else {
                continue;
            };
            if (st & 0x0001) == 0 {
                continue;
            }
            for attempt in 0..2 {
                let _ = self.control_transfer(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x23, 1, 16, hp as u16, 0),
                    None,
                );
                if !self.control_transfer(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x23, 3, 4, hp as u16, 0),
                    None,
                ) {
                    break;
                }
                let deadline = cpu::now_nanos() + 200_000_000;
                while cpu::now_nanos() < deadline {
                    self.wait_us_draining(5_000);
                    let Some((cur_st, cur_chg)) =
                        self.hub_port_status(slot_id, &mut ep0_ring, desc_buf, hp)
                    else {
                        break;
                    };
                    if (cur_st & 0x0010) == 0 && ((cur_chg & 0x0010) != 0 || (cur_st & 0x0002) != 0)
                    {
                        break;
                    }
                }
                for feat in [20u16, 17u16] {
                    let _ = self.control_transfer(
                        slot_id,
                        &mut ep0_ring,
                        make_setup(0x23, 1, feat, hp as u16, 0),
                        None,
                    );
                }
                self.wait_us_draining(25_000);
                let Some((post_st, _)) =
                    self.hub_port_status(slot_id, &mut ep0_ring, desc_buf, hp)
                else {
                    break;
                };
                if (post_st & 0x0003) != 0x0003 {
                    continue;
                }
                // USB 2.0 Table 11-21: bit 9 = Low-Speed, bit 10 = High-Speed.
                let child_speed = if speed >= 4 {
                    speed
                } else if (post_st & 0x0400) != 0 {
                    3
                } else if (post_st & 0x0200) != 0 {
                    2
                } else {
                    1
                };
                let (Some(c_dev), Some(c_in), Some(c_ep0_phys)) = (
                    mem::alloc_dma_zeroed(32 * self.ctx_size, 4096),
                    mem::alloc_dma_zeroed(33 * self.ctx_size, 4096),
                    mem::alloc_dma_zeroed(RING_LEN * 16, 4096),
                ) else {
                    break;
                };
                let child_route = route.child(hp, slot_id, speed, child_speed);
                let Ok((c_slot, c_ep0)) =
                    self.address_slot(child_route, child_speed, c_dev, c_in, c_ep0_phys)
                else {
                    self.wait_us_draining(30_000);
                    continue;
                };
                match self.probe_addressed(child_route, child_speed, c_dev, c_in, c_slot, c_ep0) {
                    ProbeOutcome::Bound(_) => {
                        bound_children += 1;
                        break;
                    }
                    ProbeOutcome::Retryable if attempt == 0 => {
                        self.wait_us_draining(30_000);
                    }
                    _ => break,
                }
            }
        }
        if bound_children > 0 {
            self.record_bound_slot(route, slot_id);
            ProbeOutcome::Bound(slot_id)
        } else {
            self.disable_slot(slot_id);
            ProbeOutcome::NonHid
        }
    }

    fn ensure_raw_buffers(&mut self) -> Result<(), String> {
        if self.raw_dev_ctx == 0 {
            self.raw_dev_ctx = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (dev_ctx)"))?;
        }
        if self.raw_in_ctx == 0 {
            self.raw_in_ctx = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (in_ctx)"))?;
        }
        if self.raw_ep0_phys == 0 {
            self.raw_ep0_phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (ep0_ring)"))?;
        }
        if self.raw_buf == 0 {
            self.raw_buf = mem::alloc_dma_zeroed(4096, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (data_buf)"))?;
        }
        Ok(())
    }

    fn probe_enabled_port(&mut self, port: u8) -> ProbeOutcome {
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & PORTSC_CCS) == 0 {
            return ProbeOutcome::Empty;
        }
        if (sc & PORTSC_PED) == 0 || (sc & PORTSC_CSC) != 0 {
            return ProbeOutcome::Retryable;
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let speed = (sc >> 10) & 0xF;
        let Ok((slot_id, ep0_ring)) =
            self.address_slot(UsbRoute::root(port), speed, dev_ctx, in_ctx, ep0_phys)
        else {
            return ProbeOutcome::Retryable;
        };
        self.probe_addressed(UsbRoute::root(port), speed, dev_ctx, in_ctx, slot_id, ep0_ring)
    }

    fn probe_port(&mut self, port: u8) -> ProbeOutcome {
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & 1) == 0 {
            return ProbeOutcome::Empty;
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let (slot_id, speed, ep0_ring) =
            match self.setup_port_ep0(port, false, dev_ctx, in_ctx, ep0_phys) {
                Ok(v) => v,
                Err((outcome, _, _)) => return outcome,
            };
        self.probe_addressed(UsbRoute::root(port), speed, dev_ctx, in_ctx, slot_id, ep0_ring)
    }

    fn probe_addressed(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        mut ep0_ring: TrbRing,
    ) -> ProbeOutcome {
        let Some(desc_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        if speed == 1
            && self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x80, 6, 0x0100, 0, 8),
                Some((desc_buf, 8, true)),
            )
        {
            let dd8 = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 8) };
            if dd8[0] >= 8 && dd8[1] == 1 && matches!(dd8[7], 16 | 32 | 64) {
                self.update_ep0_mps(slot_id, dev_ctx, in_ctx, dd8[7] as u32);
            }
        }

        // Best-effort GET_DESCRIPTOR(Device=1, index=0), 18 bytes for generic bus inventory.
        let mut usb_info = UsbDeviceInfo {
            controller_pci: self.pci_loc,
            port: route.root_port,
            route: route.route_string,
            speed: speed as u8,
            vendor: 0,
            product: 0,
            bcd_usb: 0,
            dev_class: 0,
            dev_subclass: 0,
            dev_proto: 0,
            interfaces: Vec::new(),
            endpoints: Vec::new(),
        };
        let mut serial_str_idx = 0u8;
        if self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0100, 0, 18),
            Some((desc_buf, 18, true)),
        ) {
            let dd = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 18) };
            if dd[0] >= 14 && dd[1] == 1 {
                usb_info.bcd_usb = u16::from_le_bytes([dd[2], dd[3]]);
                usb_info.dev_class = dd[4];
                usb_info.dev_subclass = dd[5];
                usb_info.dev_proto = dd[6];
                usb_info.vendor = u16::from_le_bytes([dd[8], dd[9]]);
                usb_info.product = u16::from_le_bytes([dd[10], dd[11]]);
                if dd[0] >= 17 {
                    serial_str_idx = dd[16];
                }
            }
        }

        // GET_DESCRIPTOR(Configuration=2, index=0), 9 bytes
        let Some(got_hdr) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, 9),
            Some((desc_buf, 9, true)),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        if got_hdr < 9 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let cfg_hdr = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 9) };
        let raw_total_len = usize::from(u16::from_le_bytes([cfg_hdr[2], cfg_hdr[3]]));
        let fetch_len = raw_total_len.min(GENERIC_USB_MAX_CONFIG_BYTES) as u16;
        let cfg_val = cfg_hdr[5];
        if raw_total_len < 9 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let Some(got_cfg_len) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, fetch_len),
            Some((desc_buf, fetch_len, true)),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        let cfg = unsafe {
            core::slice::from_raw_parts(desc_buf as *const u8, got_cfg_len.min(fetch_len as usize))
        };
        struct FoundHid {
            kind: HidKind,
            iface_num: u8,
            boot_proto: bool,
            descriptor_len: u16,
            ep_addr: u8,
            mps: u16,
            interval: u8,
        }
        let mut found: Vec<FoundHid> = Vec::new();
        let mut descriptor_len = 0;
        let mut cur_hid: Option<(HidKind, u8, bool)> = None;
        let mut cur_msc: Option<FoundMsc> = None;
        let mut found_msc: Option<FoundMsc> = None;
        let mut last_msc_dir = 0u8;
        let mut in_hub_iface = false;
        let mut found_hub_ep: Option<(u8, u16, u8)> = None;
        let mut is_hub = usb_info.dev_class == 9;
        let mut pos = 0usize;
        while pos + 2 <= cfg.len() {
            let len = cfg[pos] as usize;
            let dtype = cfg[pos + 1];
            if len < 2 || pos + len > cfg.len() {
                break;
            }
            if dtype == 4 && len >= 9 {
                let iface_num = cfg[pos + 2];
                let alt_setting = cfg[pos + 3];
                let cls = cfg[pos + 5];
                let sub = cfg[pos + 6];
                let proto = cfg[pos + 7];
                if usb_info.interfaces.len() < 16 {
                    usb_info.interfaces.push((iface_num, cls, sub, proto));
                }
                cur_hid = None;
                descriptor_len = 0;
                cur_msc = None;
                last_msc_dir = 0;
                in_hub_iface = false;
                if alt_setting == 0 {
                    if cls == 9 {
                        is_hub = true;
                        in_hub_iface = true;
                    } else if cls == 3 && sub == 1 && proto == 1 {
                        cur_hid = Some((HidKind::Keyboard, iface_num, true));
                    } else if cls == 3 && (sub == 1 || sub == 0) && proto == 2 {
                        cur_hid = Some((HidKind::Mouse, iface_num, sub == 1));
                    } else if cls == 3 && usb_info.vendor != 0 && usb_info.product != 0 {
                        cur_hid = Some((
                            HidKind::Generic {
                                vendor_id: usb_info.vendor,
                                product_id: usb_info.product,
                                interface: iface_num,
                            },
                            iface_num,
                            false,
                        ));
                    } else if cls == 8 && (sub == 6 || sub == 5) && proto == 0x50 && found_msc.is_none() {
                        cur_msc = Some(FoundMsc {
                            iface_num,
                            bulk_in_ep: 0,
                            bulk_in_mps: 0,
                            bulk_in_burst: 0,
                            bulk_out_ep: 0,
                            bulk_out_mps: 0,
                            bulk_out_burst: 0,
                        });
                    }
                }
            } else if dtype == 0x21 && len >= 9 && cur_hid.is_some() && cfg[pos + 6] == 0x22 {
                descriptor_len = u16::from_le_bytes([cfg[pos + 7], cfg[pos + 8]]);
            } else if dtype == 0x30 && len >= 6 && last_msc_dir != 0 {
                let burst = cfg[pos + 2].min(15);
                if let Some(m) = cur_msc.as_mut().or(found_msc.as_mut()) {
                    if last_msc_dir == 1 {
                        m.bulk_in_burst = burst;
                    } else if last_msc_dir == 2 {
                        m.bulk_out_burst = burst;
                    }
                }
                last_msc_dir = 0;
            } else if dtype == 5 && len >= 7 {
                last_msc_dir = 0;
                let ep_addr_raw = cfg[pos + 2];
                let attrs_raw = cfg[pos + 3];
                let mps_raw = u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF;
                let interval_raw = cfg[pos + 6];
                if usb_info.endpoints.len() < 24 {
                    usb_info.endpoints.push((ep_addr_raw, attrs_raw, mps_raw, interval_raw));
                }
                if in_hub_iface
                    && found_hub_ep.is_none()
                    && (ep_addr_raw & 0x80) != 0
                    && (attrs_raw & 0x3) == 3
                {
                    found_hub_ep = Some((ep_addr_raw, mps_raw, interval_raw));
                }
                if let Some(ref mut m) = cur_msc
                    && (attrs_raw & 0x3) == 2
                {
                    let mps = mps_raw.clamp(64, 1024);
                    if (ep_addr_raw & 0x80) != 0 && m.bulk_in_ep == 0 {
                        m.bulk_in_ep = ep_addr_raw;
                        m.bulk_in_mps = mps;
                        last_msc_dir = 1;
                    } else if (ep_addr_raw & 0x80) == 0 && m.bulk_out_ep == 0 {
                        m.bulk_out_ep = ep_addr_raw;
                        m.bulk_out_mps = mps;
                        last_msc_dir = 2;
                    }
                    if m.bulk_in_ep != 0 && m.bulk_out_ep != 0 {
                        found_msc = cur_msc.take();
                    }
                }
                if let Some((kind, iface_num, boot_proto)) = cur_hid {
                    let ep_addr = cfg[pos + 2];
                    let attrs = cfg[pos + 3];
                    let mps = u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF;
                    let interval = cfg[pos + 6];
                    // Interrupt IN endpoint
                    if (ep_addr & 0x80) != 0 && (attrs & 0x3) == 3 {
                        // A 5-byte Mouse HID interface (e.g. DMXT KVM gadget) carries
                        // [buttons, abs_x(u16 LE), abs_y(u16 LE)] in 0..=32767.
                        let resolved_kind = if kind == HidKind::Mouse && mps == 5 && !boot_proto {
                            HidKind::AbsMouse
                        } else {
                            kind
                        };
                        found.push(FoundHid {
                            kind: resolved_kind,
                            iface_num,
                            boot_proto,
                            descriptor_len,
                            ep_addr,
                            mps: mps.max(4),
                            interval,
                        });
                        cur_hid = None;
                    }
                }
            }
            pos += len;
        }

        let (dev_vendor, dev_product, dev_class) = (usb_info.vendor, usb_info.product, usb_info.dev_class);
        self.usb_devices
            .retain(|d| !(d.port == route.root_port && d.route == route.route_string));
        if usb_info.vendor != 0 || !usb_info.interfaces.is_empty() {
            self.usb_devices.push(usb_info);
        }

        let found_ncm = if self.ncm_device.is_none() && !crate::net::usb::is_attached() {
            cranos_runtime::usb_ncm::parse_ncm_config(cfg)
        } else {
            None
        };
        let found_adb = if self.adb_device.is_none() {
            cranos_runtime::usb_adb::parse_adb_config(cfg)
        } else {
            None
        };
        if is_hub || found_msc.is_some() || found_ncm.is_some() || found_adb.is_some() {
            found.retain(|h| !matches!(h.kind, HidKind::Generic { .. }));
        }
        let probe_hub = is_hub
            && found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && route.depth < MAX_HUB_DEPTH;
        let parsed_generic = if found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && !is_hub
            && self.generic_usb_devices.iter().flatten().count() < MAX_GENERIC_USB_DEVICES
        {
            parse_generic_usb_config(cfg, raw_total_len, dev_class, dev_vendor, dev_product)
        } else {
            None
        };
        let bind_generic = parsed_generic.is_some();
        if found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && !probe_hub
            && !bind_generic
        {
            if is_hub {
                kprintln!(
                    "[xhci] Skipping USB hub beyond max depth {} on port {}",
                    MAX_HUB_DEPTH,
                    format_port(route.root_port, route.route_string),
                );
            }
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        // 5. SET_CONFIGURATION
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x00, 9, cfg_val as u16, 0, 0),
            None,
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        if probe_hub {
            return self.bind_and_probe_hub(
                HubTarget {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    intr_ep: found_hub_ep,
                },
                ep0_ring,
            );
        }

        if found.is_empty()
            && let Some(msc) = found_msc
        {
            return self.bind_msc(route, speed, slot_id, dev_ctx, in_ctx, ep0_ring, msc);
        }

        let dev_meta = UsbDeviceMeta {
            vendor: dev_vendor,
            product: dev_product,
            serial_str_idx,
        };
        if found.is_empty()
            && let Some(ncm) = found_ncm
        {
            return self.bind_ncm(
                route,
                speed,
                slot_id,
                dev_ctx,
                in_ctx,
                desc_buf,
                ep0_ring,
                dev_meta,
                ncm,
                found_adb,
            );
        }

        if found.is_empty()
            && let Some(adb) = found_adb
        {
            return self.bind_adb(
                route, speed, slot_id, dev_ctx, in_ctx, desc_buf, ep0_ring, dev_meta, adb,
            );
        }

        if found.is_empty()
            && let Some(parsed) = parsed_generic
        {
            return self.bind_generic_usb(
                route,
                speed,
                slot_id,
                dev_ctx,
                in_ctx,
                ep0_ring,
                dev_vendor,
                dev_product,
                parsed,
            );
        }

        // 6. Configure ALL HID Interrupt IN endpoints of this (possibly composite)
        // device in a single xHCI Configure Endpoint command.
        struct PendingEp {
            kind: HidKind,
            dci: u8,
            mps: u16,
            report_len: u16,
            ring: TrbRing,
            buf_phys: u64,
            xhci_interval: u32,
            interface: u8,
        }
        let mut pending: Vec<PendingEp> = Vec::new();

        for mut hid in found {
            // Boot mouse reports can omit the wheel. Select report protocol
            // only after validating the actual layout for this interface.
            let len = hid.descriptor_len;
            let iface = hid.iface_num as u16;
            if hid.kind == HidKind::Mouse && (1..=1024).contains(&len)
                && self.control_transfer_len(
                    slot_id, &mut ep0_ring, make_setup(0x81, 6, 0x2200, iface, len),
                    Some((desc_buf, len, true)),
                ) == Some(len as usize)
                && let Some(layout) = MouseReport::from_descriptor(unsafe {
                    core::slice::from_raw_parts(desc_buf as *const u8, len as usize)
                })
                && (!hid.boot_proto || self.control_transfer(
                    slot_id, &mut ep0_ring, make_setup(0x21, 0x0B, 1, iface, 0), None,
                ))
            {
                hid.kind = HidKind::Wheel(layout);
            } else if hid.kind == HidKind::Mouse && hid.mps == 5 {
                hid.kind = HidKind::AbsMouse;
            } else if hid.kind != HidKind::AbsMouse && hid.boot_proto {
                let _ = self.control_transfer(
                    slot_id, &mut ep0_ring, make_setup(0x21, 0x0B, 0, iface, 0), None,
                );
            }
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x21, 0x0A, 0, hid.iface_num as u16, 0),
                None,
            );

            let ep_num = hid.ep_addr & 0x0F;
            let dci = ep_num * 2 + 1; // IN endpoint DCI
            if dci < 2 || dci >= 32 {
                continue;
            }
            let Some(ep_ring) = TrbRing::new() else {
                continue;
            };
            let Some(report_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
                continue;
            };
            let xhci_interval = xhci_intr_interval(speed, hid.interval);
            // Request the full endpoint MPS (up to the 64-byte DMA slot) so devices sending
            // extra trailing report bytes complete cleanly instead of halting with Babble (cc=3).
            let report_len = hid.mps.clamp(4, 64);
            pending.push(PendingEp {
                kind: hid.kind,
                dci,
                mps: hid.mps,
                report_len,
                ring: ep_ring,
                buf_phys: report_buf,
                xhci_interval,
                interface: hid.iface_num,
            });
        }

        if pending.is_empty() {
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
            let mut add_flags = 1u32; // Slot Context
            let mut max_entries = 1u32;
            for ep in &pending {
                add_flags |= 1u32 << ep.dci;
                max_entries = max_entries.max(ep.dci as u32);
                let ep_c = self.ctx_ptr(in_ctx, ep.dci as usize + 1);
                ep_c.add(0).write_volatile(ep.xhci_interval << 16);
                // CErr=3, EPType=7 (Interrupt IN), MaxPacketSize
                ep_c.add(1)
                    .write_volatile((3 << 1) | (7 << 3) | ((ep.mps as u32) << 16));
                let deq = ep.ring.phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                // Avg TRB len + Max ESIT Payload Lo
                ep_c.add(4)
                    .write_volatile((ep.mps as u32) | ((ep.mps as u32) << 16));
            }
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(add_flags);

            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let cur_entries = (cur_d0 >> 27) & 0x1F;
            let new_entries = cur_entries.max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
        }

        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        let mut ep0_ring = Some(ep0_ring);
        for mut ep in pending {
            // Pipeline HID_IN_SLOTS Interrupt IN Normal TRBs (IOC | ISP) using 64-byte slots
            // in the 4 KiB DMA buffer so rapid mouse movement never drops packets between polls.
            for slot_idx in 0..HID_IN_SLOTS {
                let slot_buf = ep.buf_phys + (slot_idx as u64) * 64;
                ep.ring.push(
                    slot_buf,
                    ep.report_len as u32,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
            }
            self.ring_doorbell(slot_id, ep.dci as u32);

            let label = match ep.kind {
                HidKind::Keyboard => "USB HID Keyboard",
                HidKind::Mouse => "USB HID Mouse",
                HidKind::Wheel(_) => "USB HID Wheel Mouse",
                HidKind::AbsMouse => "USB HID AbsPointer",
                HidKind::Generic { .. } => "USB HID Generic",
            };
            kprintln!(
                "[xhci] Bound {} on port {} (slot={} dci={} speed={} mps={})",
                label,
                format_port(route.root_port, route.route_string),
                slot_id,
                ep.dci,
                speed,
                ep.mps
            );

            // The reports use the first part of their page.
            let report = ep.buf_phys + HID_IN_SLOTS as u64 * 64;
            let lights = ep0_ring.take_if(|_| ep.kind == HidKind::Keyboard).map(|ep0_ring| Lights {
                ep0_ring,
                interface: ep.interface,
                report,
                shown: None,
                sending: None,
                refused: false,
            });
            self.hid_devices.push(HidDevice {
                port: route.root_port,
                route: route.route_string,
                slot_id,
                dci: ep.dci,
                kind: ep.kind,
                mps: ep.mps,
                report_len: ep.report_len,
                ring: ep.ring,
                buf_phys: ep.buf_phys,
                rx_head: 0,
                rx_tail: 0,
                prev_keys: [0; 6],
                prev_mods: 0,
                prev_mouse_btns: 0,
                events: 0,
                errors: 0,
                halted: false,
                lights,
            });
        }

        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn scan_hotplug_ports(&mut self, now_ns: u64, force_ports: &[u8]) {
        let do_full_scan = now_ns.saturating_sub(self.last_port_scan_ns) >= 250_000_000;
        if !do_full_scan && force_ports.is_empty() {
            return;
        }
        if do_full_scan {
            self.last_port_scan_ns = now_ns;
        }
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        for port in 1..=max_p {
            if !do_full_scan && !force_ports.contains(&port) {
                continue;
            }
            let idx = port as usize;
            let paddr = self.portsc_addr(port);
            let sc = self.rd32(paddr);
            let connected = (sc & 1) != 0;
            let csc = (sc & (1 << 17)) != 0;

            if !connected {
                if csc {
                    self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                }
                if self.port_bound_slot[idx] != 0
                    || self.hid_devices.iter().any(|d| d.port == port)
                    || self.ncm_device.as_ref().is_some_and(|d| d.port == port)
                    || self.adb_device.as_ref().is_some_and(|d| d.port == port)
                {
                    self.detach_port(port);
                }
                self.port_probe_attempts[idx] = 0;
                self.port_next_retry_ns[idx] = 0;
                continue;
            }

            // Connected: if CSC fired, detach any prior device and reset probe state so a
            // device that soft-reenumerated (e.g. Quest 3 switching 2833:5013 -> 2833:5018 NCM)
            // is re-probed immediately.
            if csc {
                self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                if self.port_bound_slot[idx] != 0
                    || self.hid_devices.iter().any(|d| d.port == port)
                    || self.ncm_device.as_ref().is_some_and(|d| d.port == port)
                    || self.adb_device.as_ref().is_some_and(|d| d.port == port)
                {
                    self.detach_port(port);
                }
                self.port_probe_attempts[idx] = 0;
                self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                continue;
            }

            if self.port_bound_slot[idx] != 0 {
                continue;
            }
            let attempts = self.port_probe_attempts[idx];
            if attempts == 255 || attempts >= 4 {
                continue;
            }
            if attempts == 0 {
                // Non-blocking 150ms physical contact debounce on newly inserted device.
                self.port_probe_attempts[idx] = 1;
                self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                continue;
            }
            if now_ns < self.port_next_retry_ns[idx] {
                continue;
            }

            match self.probe_port(port) {
                ProbeOutcome::Bound(_) => {}
                ProbeOutcome::NonHid => {
                    self.port_probe_attempts[idx] = 255;
                }
                ProbeOutcome::Retryable => {
                    self.port_probe_attempts[idx] = attempts.saturating_add(1);
                    self.port_next_retry_ns[idx] = now_ns + 350_000_000;
                }
                ProbeOutcome::Empty => {
                    self.port_probe_attempts[idx] = 0;
                    self.port_next_retry_ns[idx] = 0;
                }
            }
        }
    }

    fn poll_events_inner(&mut self, scan_hotplug: bool) {
        for _ in 0..64 {
            let Some(ev) = self.pop_event() else {
                break;
            };
            match (ev.control >> 10) & 0x3F {
                TRB_TYPE_PORT_STATUS_CHANGE => self.stash_hotplug_event(ev),
                TRB_TYPE_TRANSFER_EVENT => self.dispatch_transfer_event(ev),
                _ => {}
            }
        }
        self.pump_ncm_tx();
        self.pump_lights();
        if scan_hotplug {
            self.recover_halted_hid();
            self.recover_halted_ncm();
            let hotplug_ports = core::mem::take(&mut self.pending_hotplug);
            self.scan_hotplug_ports(cpu::now_nanos(), &hotplug_ports);
        }
    }

    fn poll(&mut self) {
        self.poll_events_inner(true);
    }

    fn poll_transfers_only(&mut self) {
        self.poll_events_inner(false);
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_generic_usb(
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
    ) -> ProbeOutcome {
        let mut allocated_pages: Vec<u64> = Vec::new();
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
                let is_in = (ep.ep_addr & 0x80) != 0;
                let ep_num = ep.ep_addr & 0x0F;
                let dci = if is_in { ep_num * 2 + 1 } else { ep_num * 2 };
                if !(2..32).contains(&dci) {
                    continue;
                }
                let Some(ring_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool.release(&allocated_pages, true);
                    self.disable_slot(slot_id);
                    return ProbeOutcome::Retryable;
                };
                allocated_pages.push(ring_phys);
                let Some(dma_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool.release(&allocated_pages, true);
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
            self.generic_dma_pool.release(&allocated_pages, true);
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
            self.generic_dma_pool.release(&allocated_pages, stopped);
            return ProbeOutcome::Retryable;
        }

        let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        kprintln!(
            "[xhci] Bound mediated USB {:04x}:{:04x} (instance={}) on {:02x}:{:02x}.{} port={} (slot={} speed={} ifaces={} bulk_eps={})",
            vendor_id,
            product_id,
            instance_id,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot_id,
            speed,
            interfaces.len(),
            ep_total,
        );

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
        };
        if let Some(empty) = self.generic_usb_devices.iter_mut().find(|s| s.is_none()) {
            *empty = Some(dev);
        } else {
            self.generic_usb_devices.push(Some(dev));
        }
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn generic_usb_control_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        let device_iface_count = dev.total_alt0_ifaces;
        let iface_eps: Vec<u8> = dev
            .interfaces
            .iter()
            .find(|i| i.iface_num == iface_num)
            .ok_or(ENOENT)?
            .endpoints
            .iter()
            .flatten()
            .map(|e| e.state.ep_addr)
            .collect();
        let validated =
            validate_usb_control_setup(setup, iface_num, &iface_eps, device_iface_count)?;
        if validated.dir_in {
            if data_in.len() < validated.w_length {
                return Err(EINVAL);
            }
        } else if data_out.len() != validated.w_length {
            return Err(EINVAL);
        }
        let data_arg = if validated.w_length > 0 {
            Some((dev.ep0_dma_phys, validated.w_length as u16, validated.dir_in))
        } else {
            None
        };
        let slot_id = dev.slot_id;
        let ep0_dma_phys = dev.ep0_dma_phys;
        let ep0_ring = &mut dev.ep0_ring;
        let ep0_state = &mut dev.ep0_state;
        let interfaces = &mut dev.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        let mut ctx = (self, ep0_ring, &mut extra);
        let got = run_ep0_control(
            ep0_state,
            &mut ctx,
            |(ctrl, ring, ex)| {
                ctrl.reset_ep0_halt_with(slot_id, ring, GENERIC_USB_CMD_TIMEOUT_MS, *ex)
            },
            |(ctrl, ring, ex)| {
                if validated.w_length > 0 {
                    if validated.dir_in {
                        unsafe {
                            core::ptr::write_bytes(ep0_dma_phys as *mut u8, 0, validated.w_length);
                        }
                    } else {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                data_out.as_ptr(),
                                ep0_dma_phys as *mut u8,
                                validated.w_length,
                            );
                        }
                    }
                }
                ctrl.control_transfer_len_timeout_status(
                    slot_id,
                    ring,
                    validated.setup_u64,
                    data_arg,
                    timeout_ms,
                    GENERIC_USB_CMD_TIMEOUT_MS,
                    Some(GENERIC_USB_MAX_POLL_EVENTS),
                    *ex,
                )
            },
        )?;
        if validated.dir_in {
            let n = got.min(validated.w_length).min(data_in.len());
            if n > 0 {
                let src = unsafe { core::slice::from_raw_parts(ep0_dma_phys as *const u8, n) };
                data_in[..n].copy_from_slice(src);
            }
            Ok(n)
        } else {
            Ok(validated.w_length)
        }
    }

    fn with_generic_ep<R>(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        f: impl FnOnce(u8, &mut GenericUsbEpState, &mut XhciGenericIo<'_>) -> Result<R, i64>,
    ) -> Result<R, i64> {
        let iface_idx = dev
            .interfaces
            .iter()
            .position(|i| i.iface_num == iface_num)
            .ok_or(ENOENT)?;
        let ep_idx = dev.interfaces[iface_idx]
            .endpoints
            .iter()
            .position(|e| e.as_ref().is_some_and(|ep| ep.state.ep_addr == ep_addr))
            .ok_or(EACCES)?;
        let Some(mut ep) = dev.interfaces[iface_idx].endpoints[ep_idx].take() else {
            return Err(EIO);
        };
        let slot_id = dev.slot_id;
        let res = {
            let mut io = XhciGenericIo {
                ctrl: self,
                slot_id,
                ep0_ring: &mut dev.ep0_ring,
                ep0_state: &mut dev.ep0_state,
                interfaces: &mut dev.interfaces,
                target_ring: &mut ep.ring,
                target_dma_phys: ep.dma_phys,
                target_dci: ep.state.dci,
                target_ep_addr: ep.state.ep_addr,
                last_xfer_trb: None,
            };
            f(slot_id, &mut ep.state, &mut io)
        };
        dev.interfaces[iface_idx].endpoints[ep_idx] = Some(ep);
        res
    }

    fn generic_usb_bulk_out_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        data: &[u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |slot_id, ep, io| {
            run_bulk_out(slot_id, ep, data, timeout_ms, io)
        })
    }

    fn generic_usb_bulk_in_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        dst: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |slot_id, ep, io| {
            run_bulk_in(slot_id, ep, dst, timeout_ms, io)
        })
    }

    fn generic_usb_reset_ep_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
    ) -> Result<(), i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |_slot_id, ep, io| {
            run_reset_ep(ep, io)
        })
    }

    fn generic_usb_quiesce_iface_op(&mut self, dev: &mut GenericUsbDevice, iface_num: u8) {
        let Some(iface_idx) = dev.interfaces.iter().position(|i| i.iface_num == iface_num) else {
            return;
        };
        let ep_count = dev.interfaces[iface_idx].endpoints.len();
        for ep_idx in 0..ep_count {
            let Some(mut ep) = dev.interfaces[iface_idx].endpoints[ep_idx].take() else {
                continue;
            };
            {
                let mut io = XhciGenericIo {
                    ctrl: self,
                    slot_id: dev.slot_id,
                    ep0_ring: &mut dev.ep0_ring,
                    ep0_state: &mut dev.ep0_state,
                    interfaces: &mut dev.interfaces,
                    target_ring: &mut ep.ring,
                    target_dma_phys: ep.dma_phys,
                    target_dci: ep.state.dci,
                    target_ep_addr: ep.state.ep_addr,
                    last_xfer_trb: None,
                };
                run_quiesce_ep(&mut ep.state, &mut io);
            }
            dev.interfaces[iface_idx].endpoints[ep_idx] = Some(ep);
        }
    }
}

static mut XHCI_CONTROLLERS: Vec<XhciController> = Vec::new();

struct ControllerSlot {
    pci: PciXhci,
    ctrl: Option<XhciController>,
    max_slots: u8,
    max_scratchpads: usize,
    bios_cap_off: Option<u64>,
    erst_phys: u64,
    evt_ring_phys: u64,
}

struct XhciInit {
    scheduler: ParallelXhciInit,
    slots: Vec<ControllerSlot>,
    has_intel_ehci: bool,
}

static mut XHCI_INIT: Option<XhciInit> = None;

struct KernelXhciInitOps<'a> {
    slots: &'a mut [ControllerSlot],
    has_intel_ehci: bool,
    pml4_phys: u64,
}

impl XhciInitOps for KernelXhciInitOps<'_> {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        let slot = &mut self.slots[idx];
        let pci = slot.pci;
        kprintln!(
            "[xhci] PCI {:02x}:{:02x}.{} [{:04x}:{:04x}] BAR0={:#x}",
            pci.bus,
            pci.dev,
            pci.func,
            pci.id.vendor,
            pci.id.device,
            pci.bar0
        );

        // Map 1 MiB of BAR0 as Uncacheable (PAT UC) before touching MMIO registers
        // (AMD Matisse xHCI uses a 1 MiB BAR0 region).
        cpu::set_identity_range_cache_attr(self.pml4_phys, pci.bar0, 0x10_0000, cpu::PAT_UC_BITS);

        let cap_base = pci.bar0;
        let cap_len = unsafe { (cap_base as *const u8).read_volatile() } as u64;
        let hcsparams1 = unsafe { ((cap_base + 0x04) as *const u32).read_volatile() };
        if cap_len < 0x20 || cap_len == 0xFF || hcsparams1 == 0xFFFF_FFFF || hcsparams1 == 0 {
            kprintln!(
                "[xhci] Skipping PCI {:02x}:{:02x}.{} (unresponsive/D3: cap_len={:#x})",
                pci.bus,
                pci.dev,
                pci.func,
                cap_len
            );
            return ControllerStart::Skip;
        }
        let hcsparams2 = unsafe { ((cap_base + 0x08) as *const u32).read_volatile() };
        let hccparams1 = unsafe { ((cap_base + 0x10) as *const u32).read_volatile() };
        let dboff = unsafe { ((cap_base + 0x14) as *const u32).read_volatile() } & !0x3;
        let rtsoff = unsafe { ((cap_base + 0x18) as *const u32).read_volatile() } & !0x1F;
        if dboff == 0 || rtsoff == 0 || dboff >= 0x10_0000 || rtsoff >= 0x10_0000 {
            kprintln!(
                "[xhci] Skipping PCI {:02x}:{:02x}.{} (invalid offsets db={:#x} rt={:#x})",
                pci.bus,
                pci.dev,
                pci.func,
                dboff,
                rtsoff
            );
            return ControllerStart::Skip;
        }

        let max_slots = (hcsparams1 & 0xFF).min(64) as u8;
        let max_ports = ((hcsparams1 >> 24) & 0xFF) as u8;
        if max_slots == 0 || max_ports == 0 {
            return ControllerStart::Skip;
        }
        let max_scratch_hi = (hcsparams2 >> 21) & 0x1F;
        let max_scratch_lo = (hcsparams2 >> 27) & 0x1F;
        let max_scratchpads = ((max_scratch_hi << 5) | max_scratch_lo) as usize;
        let ctx_size = if (hccparams1 & (1 << 2)) != 0 { 64 } else { 32 };
        let xecp = (hccparams1 >> 16) & 0xFFFF;

        let op_base = cap_base + cap_len;
        let db_base = cap_base + dboff as u64;
        let rt_base = cap_base + rtsoff as u64;

        let Some(dcbaa) = mem::alloc_dma_zeroed(4096, 4096) else {
            return ControllerStart::Skip;
        };
        let Some(cmd_ring) = TrbRing::new() else {
            return ControllerStart::Skip;
        };
        let Some(evt_ring_phys) = mem::alloc_dma_zeroed(EVENT_RING_LEN * 16, 4096) else {
            return ControllerStart::Skip;
        };
        let Some(erst_phys) = mem::alloc_dma_zeroed(4096, 4096) else {
            return ControllerStart::Skip;
        };

        let ctrl = XhciController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            cap_base,
            op_base,
            db_base,
            rt_base,
            ctx_size,
            max_ports,
            dcbaa,
            cmd_ring,
            evt_ring_phys,
            evt_deq: 0,
            evt_cycle: true,
            hid_devices: Vec::new(),
            msc_devices: Vec::new(),
            ncm_device: None,
            adb_device: None,
            generic_usb_devices: Vec::new(),
            generic_dma_pool: GenericDmaPool::default(),
            usb_devices: Vec::new(),
            port_bound_slot: [0; MAX_PORTS_TRACKED],
            port_child_slots: Vec::new(),
            port_probe_attempts: [0; MAX_PORTS_TRACKED],
            port_next_retry_ns: [0; MAX_PORTS_TRACKED],
            last_port_scan_ns: cpu::now_nanos(),
            pending_hotplug: Vec::new(),
            raw_dev_ctx: 0,
            raw_in_ctx: 0,
            raw_ep0_phys: 0,
            raw_buf: 0,
        };

        let bios_cap_off = ctrl.find_bios_handoff_cap(xecp);
        let start = if let Some(off) = bios_cap_off {
            // USBLEGSUP: claim OS ownership (bit 24) and check BIOS ownership (bit 16).
            let reg = ctrl.rd32(cap_base + off);
            ctrl.wr32(cap_base + off, reg | (1 << 24));
            if (ctrl.rd32(cap_base + off) & (1 << 16)) == 0 {
                ctrl.clear_bios_legacy_smi(off);
                ControllerStart::ReadyToHalt
            } else {
                ControllerStart::WaitBiosHandoff
            }
        } else {
            ControllerStart::ReadyToHalt
        };

        slot.max_slots = max_slots;
        slot.max_scratchpads = max_scratchpads;
        slot.bios_cap_off = bios_cap_off;
        slot.erst_phys = erst_phys;
        slot.evt_ring_phys = evt_ring_phys;
        slot.ctrl = Some(ctrl);
        start
    }

    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        let slot = &self.slots[idx];
        let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) else {
            return true;
        };
        (ctrl.rd32(ctrl.cap_base + off) & (1 << 16)) == 0
    }

    fn finish_bios_handoff(&mut self, idx: usize) {
        let slot = &self.slots[idx];
        if let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) {
            ctrl.clear_bios_legacy_smi(off);
        }
    }

    fn start_halt(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            let cmd = ctrl.rd32(ctrl.op_base);
            ctrl.wr32(ctrl.op_base, cmd & !1);
        }
    }

    fn is_halted(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0)
    }

    fn start_reset(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.op_base, 1 << 1);
        }
    }

    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.slots[idx].ctrl.as_ref().is_some_and(|ctrl| {
            let c = ctrl.rd32(ctrl.op_base);
            let s = ctrl.rd32(ctrl.op_base + 0x04);
            (c & (1 << 1)) == 0 && (s & (1 << 11)) == 0
        })
    }

    fn configure_and_start(&mut self, idx: usize) {
        let slot = &self.slots[idx];
        let Some(ctrl) = slot.ctrl.as_ref() else {
            return;
        };
        // Route Intel 7/8/9-series PCH switchable USB2/USB3 ports only after BAR0
        // validation, BIOS handoff, and controller reset succeed so a dead controller
        // cannot steal input devices from the companion EHCI controller.
        route_intel_xhci_ports(&slot.pci, self.has_intel_ehci);

        // MaxSlotsEn
        ctrl.wr32(ctrl.op_base + 0x38, slot.max_slots as u32);

        // Scratchpad buffers (required on Intel 600-series and AMD xHCI)
        if slot.max_scratchpads > 0
            && let Some(sp_arr) = mem::alloc_dma_zeroed((slot.max_scratchpads * 8).max(4096), 4096)
        {
            for i in 0..slot.max_scratchpads {
                if let Some(page) = mem::alloc_dma_zeroed(4096, 4096) {
                    unsafe {
                        ((sp_arr + (i as u64) * 8) as *mut u64).write_volatile(page);
                    }
                }
            }
            unsafe {
                (ctrl.dcbaa as *mut u64).write_volatile(sp_arr);
            }
        }

        // DCBAAP + CRCR
        ctrl.wr64(ctrl.op_base + 0x30, ctrl.dcbaa);
        ctrl.wr64(ctrl.op_base + 0x18, ctrl.cmd_ring.phys | 1);

        // Event Ring Segment Table + Interrupter 0
        unsafe {
            (slot.erst_phys as *mut ErstEntry).write_volatile(ErstEntry {
                base: slot.evt_ring_phys,
                size: EVENT_RING_LEN as u32,
                reserved: 0,
            });
        }
        let ir0 = ctrl.rt_base + 0x20;
        ctrl.wr32(ir0 + 0x08, 1); // ERSTSZ = 1
        ctrl.wr64(ir0 + 0x18, slot.evt_ring_phys); // ERDP
        ctrl.wr64(ir0 + 0x10, slot.erst_phys); // ERSTBA
        ctrl.wr32(ir0 + 0x00, 0); // IMAN polling mode

        // Run controller (RS = 1)
        ctrl.wr32(ctrl.op_base, 1);
    }

    fn is_running(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) == 0)
    }

    fn on_controller_running(&mut self, idx: usize) -> u8 {
        let slot = &self.slots[idx];
        let Some(ctrl) = slot.ctrl.as_ref() else {
            return 0;
        };
        kprintln!(
            "[xhci] Running {:02x}:{:02x}.{} (ports={}, slots={}, ctx={}B, scratch={})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            ctrl.max_ports,
            slot.max_slots,
            ctrl.ctx_size,
            slot.max_scratchpads
        );
        ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8)
    }

    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        let slot = &mut self.slots[idx];
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} ({})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            reason.as_str()
        );
        slot.ctrl = None;
    }

    fn drain_events(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            // Dispatch live interrupt transfers for already-bound ports and stash
            // port-status changes for runtime hotplug without running a hotplug scan.
            ctrl.poll_transfers_only();
        }
    }

    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        self.slots[idx]
            .ctrl
            .as_ref()
            .map_or(0, |ctrl| ctrl.rd32(ctrl.portsc_addr(port)))
    }

    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.portsc_addr(port), val);
        }
    }

    fn address_port(&mut self, idx: usize, port: u8) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut()
            && ctrl.probe_enabled_port(port) == ProbeOutcome::NonHid
        {
            ctrl.port_probe_attempts[port as usize] = 255;
        }
    }

    fn on_controller_ready(&mut self, idx: usize, now_ns: u64) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            ctrl.last_port_scan_ns = now_ns;
            kprintln!(
                "[xhci] {:02x}:{:02x}.{} bound {} HID device(s)",
                ctrl.pci_loc.0,
                ctrl.pci_loc.1,
                ctrl.pci_loc.2,
                ctrl.hid_devices.len()
            );
        }
    }
}

fn finish_init() {
    let active = controller_count();
    let total_hid = hid_device_count();
    kprintln!(
        "[xhci] {} active controller(s), {} total HID device(s)",
        active,
        total_hid
    );
    unsafe {
        XHCI_INIT = None;
    }
}

/// Discovers PCI xHCI controllers and prepares incremental parallel startup.
/// Returns `true` immediately when no xHCI controller is present.
pub fn begin_init(devices: &[pci::Device]) -> bool {
    let (controllers, has_intel_ehci) = find_all_xhci_pci(devices);
    if controllers.is_empty() {
        kprintln!("[xhci] No xHCI controller found on PCI");
        unsafe {
            XHCI_INIT = None;
        }
        return true;
    }
    let slots: Vec<ControllerSlot> = controllers
        .into_iter()
        .map(|pci| ControllerSlot {
            pci,
            ctrl: None,
            max_slots: 0,
            max_scratchpads: 0,
            bios_cap_off: None,
            erst_phys: 0,
            evt_ring_phys: 0,
        })
        .collect();
    let scheduler = ParallelXhciInit::new(slots.len());
    unsafe {
        XHCI_INIT = Some(XhciInit {
            scheduler,
            slots,
            has_intel_ehci,
        });
    }
    false
}

/// Advances parallel non-blocking xHCI startup across all controllers and connected
/// root ports so desktop input stays live while hardware resets and settles.
/// Returns `true` once all controllers have been initialized and published.
pub fn step_init(pml4_phys: u64, blocking_settle: bool) -> bool {
    let done = {
        let Some(state) = (unsafe { (*(&raw mut XHCI_INIT)).as_mut() }) else {
            return true;
        };
        let now_ns = cpu::now_nanos();
        let outcome = {
            let mut ops = KernelXhciInitOps {
                slots: &mut state.slots,
                has_intel_ehci: state.has_intel_ehci,
                pml4_phys,
            };
            state.scheduler.step(now_ns, &mut ops)
        };
        match outcome {
            StepOutcome::Done => {
                // Publish ready controllers in deterministic PCI discovery order.
                for (idx, slot) in state.slots.iter_mut().enumerate() {
                    if state.scheduler.is_controller_ready(idx)
                        && let Some(ctrl) = slot.ctrl.take()
                    {
                        unsafe {
                            (*(&raw mut XHCI_CONTROLLERS)).push(ctrl);
                        }
                    }
                }
                true
            }
            StepOutcome::Progressed => false,
            StepOutcome::Waiting {
                earliest_deadline_ns,
            } => {
                if blocking_settle {
                    let wait_us = earliest_deadline_ns
                        .map(|dl| dl.saturating_sub(now_ns) / 1000)
                        .unwrap_or(500)
                        .clamp(1, 500);
                    cpu::busy_wait_us(wait_us);
                }
                false
            }
        }
    };
    if done {
        finish_init();
    }
    done
}

pub fn poll() {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            ctrl.poll();
        }
        if let Some(init) = (*(&raw mut XHCI_INIT)).as_mut() {
            for (idx, slot) in init.slots.iter_mut().enumerate() {
                if init.scheduler.is_controller_ready(idx)
                    && let Some(ctrl) = slot.ctrl.as_mut()
                {
                    ctrl.poll();
                }
            }
        }
    }
}

fn halt_controller(ctrl: &XhciController) {
    let cmd = ctrl.rd32(ctrl.op_base);
    ctrl.wr32(ctrl.op_base, cmd & !0x05); // clear RS (bit 0) and INTE (bit 2)
    let dl = cpu::now_nanos().saturating_add(50_000_000);
    while cpu::now_nanos() < dl {
        if (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0 {
            break;
        }
        core::hint::spin_loop();
    }
    pci::pci_disable_bus_master(ctrl.pci_loc.0, ctrl.pci_loc.1, ctrl.pci_loc.2);
}

/// Halts every initialized xHCI USB controller (`USBCMD.RS = 0`, wait for `HCH`)
/// and disables PCI bus-master DMA before platform reset.
pub fn shutdown() {
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            halt_controller(ctrl);
        }
        if let Some(init) = &*(&raw const XHCI_INIT) {
            for slot in &init.slots {
                if let Some(ctrl) = slot.ctrl.as_ref() {
                    halt_controller(ctrl);
                }
            }
        }
    }
}

/// Fast mid-inference poll that drains HID/NCM transfer events and pumps outbound NCM frames
/// without performing port hot-plug resets or delays (< 2 microseconds).
pub fn poll_transfers_only() {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            ctrl.poll_transfers_only();
        }
    }
}

/// Immediately submits queued outbound USB CDC-NCM frames and drains completed transfers.
pub fn pump_usb_net() {
    poll_transfers_only();
}

pub fn controller_count() -> usize {
    unsafe { (*(&raw const XHCI_CONTROLLERS)).len() }
}

pub fn hid_device_count() -> usize {
    unsafe {
        (*(&raw const XHCI_CONTROLLERS))
            .iter()
            .map(|c| c.hid_devices.len())
            .sum()
    }
}

/// Returns the number of currently attached USB Mass Storage logical units.
pub fn disk_count() -> usize {
    unsafe {
        (*(&raw const XHCI_CONTROLLERS))
            .iter()
            .flat_map(|c| c.msc_devices.iter())
            .filter(|d| d.is_some())
            .count()
    }
}

/// Returns capacity and label metadata for USB disk `idx`.
pub fn disk_info(idx: usize) -> Option<UsbDiskInfo> {
    let mut cur = 0usize;
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for d in ctrl.msc_devices.iter().flatten() {
                if cur == idx {
                    return Some(UsbDiskInfo {
                        controller_pci: ctrl.pci_loc,
                        port: d.port,
                        route: d.route,
                        vendor_product: d.vendor_product.clone(),
                        sector_size: d.sector_size,
                        total_sectors: d.total_sectors,
                    });
                }
                cur += 1;
            }
        }
    }
    None
}

fn with_usb_disk<R>(
    idx: usize,
    f: impl FnOnce(&mut XhciController, &mut UsbDisk) -> Result<R, &'static str>,
) -> Result<R, &'static str> {
    let mut cur = 0usize;
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            for slot_idx in 0..ctrl.msc_devices.len() {
                if ctrl.msc_devices[slot_idx].is_some() {
                    if cur == idx {
                        let mut disk = ctrl.msc_devices[slot_idx]
                            .take()
                            .ok_or("USB disk disconnected")?;
                        let res = f(ctrl, &mut disk);
                        ctrl.msc_devices[slot_idx] = Some(disk);
                        return res;
                    }
                    cur += 1;
                }
            }
        }
    }
    Err("invalid USB disk index")
}

/// Reads arbitrary bytes from attached USB Mass Storage disk `idx`.
pub fn read_bytes(idx: usize, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    if dst.is_empty() {
        return Ok(());
    }
    with_usb_disk(idx, |ctrl, disk| {
        let ss = disk.sector_size as u64;
        let total = disk.total_sectors.saturating_mul(ss);
        if byte_offset.saturating_add(dst.len() as u64) > total {
            return Err("USB read past end of disk");
        }
        let max_secs = (MSC_BOUNCE_BYTES / disk.sector_size).max(1);
        let mut pos = 0usize;
        while pos < dst.len() {
            let cur_off = byte_offset + pos as u64;
            let lba = cur_off / ss;
            let head = (cur_off % ss) as usize;
            let rem = dst.len() - pos;
            let secs = (head + rem).div_ceil(disk.sector_size).min(max_secs);
            ctrl.msc_read_sectors(disk, lba, secs)?;
            let take = (secs * disk.sector_size - head).min(rem);
            let src = unsafe {
                core::slice::from_raw_parts((disk.bounce_phys as *const u8).add(head), take)
            };
            dst[pos..pos + take].copy_from_slice(src);
            pos += take;
        }
        Ok(())
    })
}

/// Streams arbitrary bytes from attached USB Mass Storage disk `idx` into physical memory.
pub fn read_bytes_phys(
    idx: usize,
    byte_offset: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    let dst = unsafe { core::slice::from_raw_parts_mut(dst_phys as *mut u8, len) };
    read_bytes(idx, byte_offset, dst)
}

/// Returns descriptor summaries for all USB devices enumerated across active xHCI root ports.
pub fn list_devices() -> Vec<UsbDeviceInfo> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            out.extend(ctrl.usb_devices.iter().cloned());
        }
    }
    out
}

/// Returns `(vendor_id, product_id, interface, events)` for bound nonessential USB HID interfaces
/// mediated to isolated Ring-3 drivers (excluding boot-critical keyboard and mouse interfaces).
pub fn generic_hid_devices() -> Vec<(u16, u16, u8, u64)> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in &ctrl.hid_devices {
                if let HidKind::Generic {
                    vendor_id,
                    product_id,
                    interface,
                } = dev.kind
                {
                    out.push((vendor_id, product_id, interface, dev.events));
                }
            }
        }
    }
    out
}

/// Returns unclaimed nonessential USB interfaces with configured Bulk endpoints mediated for
/// isolated Ring-3 drivers (never includes boot keyboard/mouse, hubs, MSC, NCM, or ADB).
pub fn generic_usb_devices() -> Vec<GenericUsbSummary> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in ctrl.generic_usb_devices.iter().flatten() {
                let device_interface_count = dev.total_alt0_ifaces;
                for iface in &dev.interfaces {
                    let endpoints = iface
                        .endpoints
                        .iter()
                        .flatten()
                        .map(GenericUsbEp::descriptor)
                        .collect();
                    out.push(GenericUsbSummary {
                        instance_id: dev.instance_id,
                        vendor_id: dev.vendor_id,
                        product_id: dev.product_id,
                        interface: iface.iface_num,
                        class: iface.class,
                        subclass: iface.subclass,
                        protocol: iface.protocol,
                        speed: dev.speed,
                        device_interface_count,
                        endpoints,
                    });
                }
            }
        }
    }
    out
}

/// Resolves a `(vid, pid, iface_num)` grant to a unique live mediated USB `instance_id`.
///
/// Returns `Ok(None)` when absent, `Ok(Some(id))` when uniquely identified, and fails closed
/// with an error when multiple identical matching devices are simultaneously attached.
pub fn resolve_unique_generic_usb(
    vid: u16,
    pid: u16,
    iface_num: u8,
) -> Result<Option<u64>, alloc::string::String> {
    let mut matches = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in ctrl.generic_usb_devices.iter().flatten() {
                if dev.vendor_id == vid
                    && dev.product_id == pid
                    && dev.interfaces.iter().any(|i| i.iface_num == iface_num)
                {
                    matches.push(dev.instance_id);
                }
            }
        }
    }
    resolve_unique_usb_instance(matches).map_err(alloc::string::String::from)
}

/// Returns the mediated [`UsbInterfaceDesc`] for a pinned live `(instance_id, iface_num)`.
pub fn generic_usb_desc(instance_id: u64, iface_num: u8) -> Option<UsbInterfaceDesc> {
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in ctrl.generic_usb_devices.iter().flatten() {
                if dev.instance_id == instance_id {
                    let device_interface_count = dev.total_alt0_ifaces;
                    if let Some(iface) = dev.interfaces.iter().find(|i| i.iface_num == iface_num) {
                        return Some(UsbInterfaceDesc {
                            vendor_id: dev.vendor_id,
                            product_id: dev.product_id,
                            interface: iface.iface_num,
                            class: iface.class,
                            subclass: iface.subclass,
                            protocol: iface.protocol,
                            speed: dev.speed,
                            device_interface_count,
                            endpoints: iface
                                .endpoints
                                .iter()
                                .flatten()
                                .map(GenericUsbEp::descriptor)
                                .collect(),
                        });
                    }
                }
            }
        }
    }
    None
}

fn with_generic_usb<R>(
    instance_id: u64,
    iface_num: u8,
    f: impl FnOnce(&mut XhciController, &mut GenericUsbDevice) -> Result<R, i64>,
) -> Result<R, i64> {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            let pos = ctrl.generic_usb_devices.iter().position(|slot| {
                slot.as_ref().is_some_and(|d| {
                    d.instance_id == instance_id
                        && d.interfaces.iter().any(|i| i.iface_num == iface_num)
                })
            });
            if let Some(idx) = pos
                && let Some(mut dev) = ctrl.generic_usb_devices[idx].take()
            {
                let res = f(ctrl, &mut dev);
                ctrl.generic_usb_devices[idx] = Some(dev);
                return res;
            }
        }
    }
    Err(ENOENT)
}

/// Executes a scope-validated mediated EP0 control transfer on a pinned nonessential USB device.
pub fn generic_usb_control(
    instance_id: u64,
    iface_num: u8,
    setup: [u8; 8],
    data_out: &[u8],
    data_in: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_control_op(dev, iface_num, setup, data_out, data_in, timeout_ms)
    })
}

/// Executes a mediated Bulk OUT transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_out(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    data: &[u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_out_op(dev, iface_num, ep_addr, data, timeout_ms)
    })
}

/// Executes a mediated Bulk IN transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_in(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    dst: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_in_op(dev, iface_num, ep_addr, dst, timeout_ms)
    })
}

/// Resets and clears halt state on a Bulk endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_reset_ep(instance_id: u64, iface_num: u8, ep_addr: u8) -> Result<(), i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_reset_ep_op(dev, iface_num, ep_addr)
    })
}

/// Stops any in-flight Bulk IN TRBs and clears buffered RX bytes on a pinned `(instance_id, iface)`
/// when an isolated Ring-3 driver exits, faults, or is cancelled.
pub fn generic_usb_quiesce_interface(instance_id: u64, iface_num: u8) {
    let _ = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_quiesce_iface_op(dev, iface_num);
        Ok(())
    });
}

/// Returns `(bus, dev, func, cap_base, max_ports, connected_ports)` for each initialized xHCI controller.
pub fn controllers_info() -> Vec<(u8, u8, u8, u64, u8, Vec<u8>)> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            let mut connected = Vec::new();
            let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
            for port in 1..=limit {
                if (ctrl.rd32(ctrl.portsc_addr(port)) & 1) != 0 {
                    connected.push(port);
                }
            }
            out.push((
                ctrl.pci_loc.0,
                ctrl.pci_loc.1,
                ctrl.pci_loc.2,
                ctrl.cap_base,
                ctrl.max_ports,
                connected,
            ));
        }
    }
    out
}

/// Executes a raw USB EP0 control transfer against an unbound connected root port.
pub fn raw_control_transfer(
    ctrl_idx: usize,
    port: u8,
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    data_out: &[u8],
    in_len: u16,
) -> Result<Vec<u8>, String> {
    let dir_in = (bm_req & 0x80) != 0;
    if !dir_in && !crate::ring0::is_write_unlocked() {
        return Err(String::from(
            "USB OUT control transfer locked (press F8 to unlock Ring-0 writes)",
        ));
    }
    let xfer_len = if dir_in {
        in_len as usize
    } else {
        data_out.len()
    };
    if xfer_len > 1024 {
        return Err(String::from("USB control transfer exceeds 1024 bytes"));
    }
    let ctrl = unsafe {
        (&mut *(&raw mut XHCI_CONTROLLERS))
            .get_mut(ctrl_idx)
            .ok_or_else(|| alloc::format!("invalid xHCI controller index {ctrl_idx}"))?
    };
    let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
    if port == 0 || port > limit {
        return Err(alloc::format!("invalid root port {port} (max {limit})"));
    }
    if ctrl.port_bound_slot[port as usize] != 0 {
        return Err(alloc::format!(
            "port {port} is bound to an active USB device; refusing raw EP0 reset"
        ));
    }
    ctrl.ensure_raw_buffers()?;
    let (dev_ctx, in_ctx, ep0_phys, raw_buf) =
        (ctrl.raw_dev_ctx, ctrl.raw_in_ctx, ctrl.raw_ep0_phys, ctrl.raw_buf);
    let (slot_id, _speed, mut ep0_ring) = ctrl
        .setup_port_ep0(port, true, dev_ctx, in_ctx, ep0_phys)
        .map_err(|(_, step, detail)| {
            alloc::format!("port {port} xHCI setup failed at {step} (info={detail:#x})")
        })?;
    if xfer_len > 0 {
        unsafe {
            if dir_in {
                core::ptr::write_bytes(raw_buf as *mut u8, 0, xfer_len);
            } else {
                core::ptr::copy_nonoverlapping(data_out.as_ptr(), raw_buf as *mut u8, xfer_len);
            }
        }
    }
    let data_arg = if xfer_len > 0 {
        Some((raw_buf, xfer_len as u16, dir_in))
    } else {
        None
    };
    let setup = make_setup(bm_req, b_req, w_val, w_idx, xfer_len as u16);
    let res = ctrl.control_transfer_len(slot_id, &mut ep0_ring, setup, data_arg);
    let out = if let Some(got) = res {
        if dir_in {
            let n = got.min(xfer_len);
            Ok(unsafe { core::slice::from_raw_parts(raw_buf as *const u8, n) }.to_vec())
        } else {
            Ok(Vec::new())
        }
    } else {
        Err(alloc::format!(
            "USB control transfer failed on ctrl={ctrl_idx} port={port}"
        ))
    };
    ctrl.disable_slot(slot_id);
    out
}

/// Returns metadata for the currently attached USB ADB interface, if any.
pub fn adb_info() -> Option<AdbDeviceInfo> {
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            if let Some(ref adb) = ctrl.adb_device {
                return Some(AdbDeviceInfo {
                    controller_pci: ctrl.pci_loc,
                    port: adb.port,
                    route: adb.route,
                    vendor: adb.vendor,
                    product: adb.product,
                    serial: adb.serial.clone(),
                    in_mps: adb.in_mps,
                    out_mps: adb.out_mps,
                    composite_ncm: adb.composite_ncm,
                });
            }
        }
    }
    None
}

fn with_usb_adb<R>(
    f: impl FnOnce(&mut XhciController, &mut AdbDevice) -> Result<R, String>,
) -> Result<R, String> {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            if let Some(mut adb) = ctrl.adb_device.take() {
                let res = f(ctrl, &mut adb);
                ctrl.adb_device = Some(adb);
                return res;
            }
        }
    }
    Err(String::from("no USB ADB device attached"))
}

/// Reads up to `dst.len()` bytes from the attached USB ADB Bulk IN endpoint.
pub fn adb_read(dst: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
    with_usb_adb(|ctrl, adb| ctrl.adb_bulk_in_once(adb, dst, timeout_ms))
}

/// Discards buffered and already-queued USB ADB Bulk IN packets until `quiet_ms` elapses quietly.
pub fn adb_drain_rx(quiet_ms: u64) {
    let _ = with_usb_adb(|ctrl, adb| {
        adb.clear_rx();
        let mut scratch = [0u8; 4096];
        for _ in 0..16 {
            if ctrl.adb_bulk_in_once(adb, &mut scratch, quiet_ms).is_err() {
                break;
            }
        }
        adb.clear_rx();
        Ok(())
    });
}

/// Writes `data` (and an optional USB zero-length packet) to the attached USB ADB Bulk OUT endpoint.
pub fn adb_write(data: &[u8], send_zlp: bool, timeout_ms: u64) -> Result<(), String> {
    with_usb_adb(|ctrl, adb| {
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + 16_384).min(data.len());
            ctrl.adb_bulk_out_chunk(adb, &data[off..end], timeout_ms)?;
            off = end;
        }
        if send_zlp {
            ctrl.adb_bulk_out_chunk(adb, &[], timeout_ms)?;
        }
        Ok(())
    })
}

/// Returns live Interrupt IN ring diagnostics for every bound USB HID endpoint.
pub fn hid_status_lines() -> Vec<String> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in &ctrl.hid_devices {
                let kind = match dev.kind {
                    HidKind::Keyboard => "keyboard",
                    HidKind::Mouse => "mouse",
                    HidKind::Wheel(_) => "wheel_mouse",
                    HidKind::AbsMouse => "abs_mouse",
                    HidKind::Generic { .. } => "generic_hid",
                };
                out.push(alloc::format!(
                    "  xhci {:02x}:{:02x}.{} port={} slot={} dci={} {} mps={} report_len={} events={} errors={} halted={}",
                    ctrl.pci_loc.0,
                    ctrl.pci_loc.1,
                    ctrl.pci_loc.2,
                    format_port(dev.port, dev.route),
                    dev.slot_id,
                    dev.dci,
                    kind,
                    dev.mps,
                    dev.report_len,
                    dev.events,
                    dev.errors,
                    dev.halted,
                ));
            }
        }
    }
    out
}
