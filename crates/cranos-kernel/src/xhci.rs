use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::driver_sdk::{UsbEndpointDesc, UsbInterfaceDesc, validate_usb_control_setup};
use cranos_runtime::hda_xhci_hotpath::{
    XHCI_SLOT_ADB, XHCI_SLOT_GENERIC, XHCI_SLOT_HID, XHCI_SLOT_HUB, XHCI_SLOT_NCM, XhciEventKind,
    XhciSlotDispatch, adb_rx_prepare_append, advance_event_ring, decode_hid_boot_keyboard,
    decode_hid_button_changes, decode_xhci_event_trb, format_usb_port_into,
};
use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    XhciConfigDescriptorIter, XhciInlineVec, parse_usb_config_header, parse_usb_device_descriptor,
    parse_usb_hub_descriptor,
};
use cranos_runtime::kernel_io_drivers_hotpath::{
    UsbPortDisplay, XhciHidStatusView, write_xhci_hid_status_line_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    XhciPortSlotList, XhciSlotStopLog, write_xhci_adb_err_into, write_xhci_ctrl_index_err_into,
    write_xhci_port_bound_err_into, write_xhci_port_range_err_into, write_xhci_setup_err_into,
    write_xhci_xfer_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    XhciDmaPageList, xhci_collect_connected_ports, xhci_ep_dci, xhci_hub_port_changed,
    xhci_intr_interval,
};
use cranos_runtime::keyboard::usb_lights;
use cranos_runtime::usb_generic::{
    Ep0TransferOutcome, GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_DMA_BYTES,
    GENERIC_USB_MAX_CONFIG_BYTES, GENERIC_USB_MAX_POLL_EVENTS, GenericDmaPool, GenericEp0State,
    GenericUsbEpState, GenericUsbTransport, MAX_GENERIC_USB_DEVICES, ParsedGenericUsb, XferEvent,
    parse_generic_usb_config, resolve_unique_usb_instance, run_bulk_in, run_bulk_out,
    run_ep0_control, run_quiesce_ep, run_reset_ep,
};
use cranos_runtime::usb_hub::{self, Port, Position, Started, Step};
use cranos_runtime::usb_uvc::{
    UvcDeviceDescriptor, UvcReplayDevice, UvcReplayRecording, parse_uvc_config,
};
use cranos_runtime::worker::{EACCES, EINVAL, EIO, ENOENT};
use cranos_runtime::xhci_init::{
    ControllerFailReason, ControllerStart, PORTSC_CCS, PORTSC_CSC, PORTSC_PED, ParallelXhciInit,
    StepOutcome, XhciInitOps,
};
use cranos_runtime::xhci_quirks::{PCI_VENDOR_INTEL, XhciPciId, should_route_intel_xhci_ports};

use crate::cpu;
use crate::input::{self, InputEvent};
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

mod storage;
mod trb;
use storage::{FoundMsc, Memory, Place, Stick};
pub use storage::{
    Reply, attached_count, disk_count, disk_info, is_opening, keeps_awake, numbers, read,
    read_bytes, read_bytes_phys,
};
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

fn find_all_xhci_pci(devices: &[pci::Device]) -> (XhciInlineVec<PciXhci, 16>, bool) {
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

    const fn position(self) -> Position {
        Position {
            root_port: self.root_port,
            route: self.route_string,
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

const HUB_CHANGES_AT: u64 = 1024;

struct HubChanges {
    dci: u8,
    len: u32,
    ring: TrbRing,
    listens: bool,
}

struct Hub {
    route: UsbRoute,
    speed: u32,
    slot_id: u8,
    ep0_ring: Option<TrbRing>,
    buf: u64,
    changes: Option<HubChanges>,
    ports: Vec<Port>,
    has_news: bool,
    next_look: u64,
    faults: u8,
}

impl Hub {
    fn hear(&mut self, slot_id: u8, dci: u8, code: u32, rest: usize) -> bool {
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

    fn here(&self) -> u64 {
        (self.phys + (self.enq as u64) * 16) | u64::from(self.cycle)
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

struct Lights {
    ep0_ring: TrbRing,
    interface: u8,
    report: u64,
    shown: Option<u8>,
    sending: Option<(u64, u8)>,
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

struct UsbDeviceBindCtx {
    route: UsbRoute,
    speed: u32,
    slot_id: u8,
    dev_ctx: u64,
    in_ctx: u64,
    desc_buf: u64,
    ep0_ring: TrbRing,
    meta: UsbDeviceMeta,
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

static NEXT_USB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
const MAX_UVC_REPLAY_DEVICES: usize = 2;
static UVC_REPLAY_DEVICES: crate::sync::SpinMutex<Vec<UvcReplayDevice>> =
    crate::sync::SpinMutex::new(Vec::new());

pub(crate) fn attach_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let dev = UvcReplayDevice::from_recording(instance_id, recording)
        .map_err(|_| String::from("invalid UVC replay recording"))?;
    let summary = (
        dev.instance_id,
        dev.vendor_id,
        dev.product_id,
        dev.parsed_uvc.vs_interface,
        dev.step_count(),
    );
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == dev.vendor_id && d.product_id == dev.product_id)
    {
        *existing = dev;
    } else if slots.len() >= MAX_UVC_REPLAY_DEVICES {
        return Err(String::from("UVC replay slot limit reached"));
    } else {
        slots.push(dev);
    }
    kprintln!(
        "[xhci] Attached recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
        summary.1,
        summary.2,
        summary.0,
        summary.3,
        summary.4,
    );
    Ok(summary)
}

pub(crate) fn disconnect_uvc_replay(instance_id: Option<u64>) -> Result<u64, String> {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let target = match instance_id {
        Some(id) => slots.iter_mut().find(|d| d.instance_id == id),
        None => slots.iter_mut().find(|d| d.connected),
    }
    .ok_or_else(|| String::from("no matching connected UVC replay camera"))?;
    target.inject_disconnect();
    let id = target.instance_id;
    kprintln!(
        "[xhci] Injected mid-stream USB disconnect on UVC replay camera instance={}",
        id
    );
    Ok(id)
}

pub(crate) fn reconnect_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let new_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == recording.vendor_id && d.product_id == recording.product_id)
    {
        let _ = parse_uvc_config(&recording.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        let steps_len = recording.steps.len();
        existing.raw_config_desc = recording.raw_config_desc;
        existing.parsed_uvc = parse_uvc_config(&existing.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        existing.reconnect_with_steps(new_id, recording.steps);
        let vs_iface = existing.parsed_uvc.vs_interface;
        let vid = existing.vendor_id;
        let pid = existing.product_id;
        kprintln!(
            "[xhci] Reconnected recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
            vid,
            pid,
            new_id,
            vs_iface,
            steps_len,
        );
        return Ok((new_id, vid, pid, vs_iface, steps_len));
    }
    drop(slots);
    attach_uvc_replay(recording)
}

pub(crate) fn detach_uvc_replay_all() -> usize {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let n = slots.len();
    slots.clear();
    n
}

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
    uvc_camera: Option<UvcDeviceDescriptor>,
}

impl GenericUsbDevice {
    fn dma_pages(&self) -> XhciDmaPageList {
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

/// Public discovery summary of an attached USB-UVC camera mediated for isolated Ring-3 drivers.
#[derive(Clone, Debug)]
pub struct GenericUvcCameraSummary {
    pub instance_id: u64,
    pub vendor_id: u16,
    pub product_id: u16,
    pub speed: u8,
    pub uvc: UvcDeviceDescriptor,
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
            self.ctrl.pass_on(ev);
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
        self.ctrl
            .ring_doorbell(self.slot_id, self.target_dci as u32);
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
        self.ctrl
            .ring_doorbell(self.slot_id, self.target_dci as u32);
        trb_addr
    }

    fn copy_in_dma(&self, len: usize, dst: &mut Vec<u8>) {
        let keep = len.min(GENERIC_USB_DMA_BYTES);
        if keep > 0 {
            let src =
                unsafe { core::slice::from_raw_parts(self.target_dma_phys as *const u8, keep) };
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
    sticks: Vec<Stick>,
    stick_memory: Vec<Memory>,
    ncm_device: Option<NcmDevice>,
    adb_device: Option<AdbDevice>,
    generic_usb_devices: Vec<Option<GenericUsbDevice>>,
    generic_dma_pool: GenericDmaPool,
    usb_devices: Vec<UsbDeviceInfo>,
    port_bound_slot: [u8; MAX_PORTS_TRACKED],
    port_child_slots: Vec<(Position, u8)>,
    hubs: Vec<Hub>,
    port_probe_attempts: [u8; MAX_PORTS_TRACKED],
    port_next_retry_ns: [u64; MAX_PORTS_TRACKED],
    last_port_scan_ns: u64,
    pending_hotplug_mask: u64,
    slot_dispatch: XhciSlotDispatch,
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

    fn rebuild_slot_dispatch(&mut self) {
        self.slot_dispatch.clear();
        for hub in &self.hubs {
            self.slot_dispatch.mark(hub.slot_id, XHCI_SLOT_HUB);
        }
        for dev in &self.hid_devices {
            self.slot_dispatch.mark(dev.slot_id, XHCI_SLOT_HID);
        }
        if let Some(ref ncm) = self.ncm_device {
            self.slot_dispatch.mark(ncm.slot_id, XHCI_SLOT_NCM);
        }
        if let Some(ref adb) = self.adb_device {
            self.slot_dispatch.mark(adb.slot_id, XHCI_SLOT_ADB);
        }
        for dev in self.generic_usb_devices.iter().flatten() {
            self.slot_dispatch.mark(dev.slot_id, XHCI_SLOT_GENERIC);
        }
    }

    #[inline]
    fn commit_erdp(&self) {
        let next_erdp = self.evt_ring_phys + (self.evt_deq as u64) * 16;
        // Write ERDP with EHB (bit 3) cleared/acked
        self.wr64(self.rt_base + 0x20 + 0x18, next_erdp | (1 << 3));
    }

    fn pop_event_no_erdp(&mut self) -> Option<Trb> {
        let ptr = unsafe { (self.evt_ring_phys as *const Trb).add(self.evt_deq) };
        let trb = Trb::read_event(self.evt_cycle, |word| unsafe {
            ptr.cast::<u32>().add(word).read_volatile()
        })?;
        (self.evt_deq, self.evt_cycle) =
            advance_event_ring(self.evt_deq, self.evt_cycle, EVENT_RING_LEN);
        Some(trb)
    }

    fn pop_event(&mut self) -> Option<Trb> {
        let trb = self.pop_event_no_erdp()?;
        self.commit_erdp();
        Some(trb)
    }

    fn stash_hotplug_port(&mut self, port: u8) {
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        if port >= 1 && port <= max_p {
            self.pending_hotplug_mask |= 1u64 << port;
        }
    }

    fn pass_on(&mut self, ev: Trb) {
        match decode_xhci_event_trb(ev.param, ev.status, ev.control) {
            XhciEventKind::Transfer {
                slot_id,
                dci,
                cc,
                residual,
                trb_addr,
            } => self.dispatch_transfer_decoded(ev, slot_id, dci, cc, residual, trb_addr),
            XhciEventKind::PortStatusChange { port } => self.stash_hotplug_port(port),
            XhciEventKind::CommandCompletion { .. } => self.take_stick_command(&ev),
            XhciEventKind::Other(_) => {}
        }
    }

    fn dispatch_transfer_event(&mut self, ev: Trb) {
        let XhciEventKind::Transfer {
            slot_id,
            dci,
            cc,
            residual,
            trb_addr,
        } = decode_xhci_event_trb(ev.param, ev.status, ev.control)
        else {
            return;
        };
        self.dispatch_transfer_decoded(ev, slot_id, dci, cc, residual, trb_addr);
    }

    fn dispatch_transfer_decoded(
        &mut self,
        ev: Trb,
        slot_id: u8,
        dci: u8,
        cc: u8,
        residual: usize,
        trb_addr: u64,
    ) {
        if !self.sticks.is_empty() && self.take_stick_transfer(&ev) {
            return;
        }
        let cc = u32::from(cc);
        let slot_flags = self.slot_dispatch.flags(slot_id);

        if (slot_flags & XHCI_SLOT_HID) != 0
            && dci == 1
            && let Some(lights) = self
                .hid_devices
                .iter_mut()
                .filter(|dev| dev.slot_id == slot_id)
                .find_map(|dev| dev.lights.as_mut())
        {
            match lights.sending {
                Some((last, report)) if trb_addr == last && matches!(cc, 1 | 13) => {
                    (lights.shown, lights.sending) = (Some(report), None);
                }
                _ => lights.refused |= !matches!(cc, 1 | 13 | 26..=28),
            }
            return;
        }
        if (slot_flags & XHCI_SLOT_HUB) != 0
            && self
                .hubs
                .iter_mut()
                .any(|hub| hub.hear(slot_id, dci, cc, residual))
        {
            return;
        }
        if (slot_flags & XHCI_SLOT_HID) != 0 {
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
                    let data =
                        unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
                    match dev.kind {
                        HidKind::Keyboard => {
                            if let Some(delta) =
                                decode_hid_boot_keyboard(dev.prev_mods, &dev.prev_keys, data)
                            {
                                if let Some(mods) = delta.mod_changed {
                                    input::push_modifiers(mods);
                                }
                                for &old in &delta.released[..delta.released_len] {
                                    input::push_key(old, false);
                                }
                                for &key in &delta.pressed[..delta.pressed_len] {
                                    input::push_key(key, true);
                                }
                                dev.prev_mods = delta.next_mods;
                                dev.prev_keys = delta.next_keys;
                            }
                        }
                        HidKind::Mouse | HidKind::Wheel(_) if data.len() >= 3 => {
                            // A short packet cannot change either position or buttons.
                            let (btns, dx, dy, wheel) = if let HidKind::Wheel(report) = dev.kind {
                                match report.decode(data) {
                                    Some((dx, dy, wheel)) => (data[0] & 7, dx, dy, wheel),
                                    None => (dev.prev_mouse_btns, 0, 0, 0),
                                }
                            } else {
                                (
                                    data[0] & 7,
                                    data[1] as i8 as i32,
                                    data[2] as i8 as i32,
                                    data.get(3).copied().unwrap_or(0) as i8,
                                )
                            };
                            if dx != 0 || dy != 0 {
                                input::push(InputEvent::MouseMove { dx, dy });
                            }
                            let btn_delta = decode_hid_button_changes(dev.prev_mouse_btns, btns);
                            for bit in 0..3u8 {
                                if let Some(pressed) = btn_delta.button_change(bit) {
                                    input::push(InputEvent::MouseButton {
                                        button: bit,
                                        pressed,
                                    });
                                }
                            }
                            dev.prev_mouse_btns = btn_delta.next_btns;
                            if wheel != 0 {
                                input::push(InputEvent::MouseWheel { delta: wheel });
                            }
                        }
                        HidKind::AbsMouse if data.len() >= 5 => {
                            let x = u16::from_le_bytes([data[1], data[2]]).min(32767);
                            let y = u16::from_le_bytes([data[3], data[4]]).min(32767);
                            input::push(InputEvent::MouseAbs { x, y });
                            let btn_delta = decode_hid_button_changes(dev.prev_mouse_btns, data[0]);
                            for bit in 0..3u8 {
                                if let Some(pressed) = btn_delta.button_change(bit) {
                                    input::push(InputEvent::MouseButton {
                                        button: bit,
                                        pressed,
                                    });
                                }
                            }
                            dev.prev_mouse_btns = btn_delta.next_btns;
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
        }
        if (slot_flags & XHCI_SLOT_NCM) != 0 {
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
                            let data = unsafe {
                                core::slice::from_raw_parts(cur_buf as *const u8, got_len)
                            };
                            if cranos_runtime::usb_ncm::decode_ntb16(
                                data,
                                crate::net::usb::push_from_usb,
                            )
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
        }
        if (slot_flags & XHCI_SLOT_ADB) != 0
            && let Some(adb) = self.adb_device.as_mut()
            && adb.slot_id == slot_id
            && dci == adb.in_dci
        {
            adb.complete_in_event(ev);
            return;
        }
        if (slot_flags & XHCI_SLOT_GENERIC) != 0 {
            for dev in self.generic_usb_devices.iter_mut().flatten() {
                if complete_generic_in_on_ifaces(dev.slot_id, &mut dev.interfaces, ev) {
                    return;
                }
            }
        }
    }

    fn pump_lights(&mut self) {
        let report = usb_lights(input::caps_lock());
        for at in 0..self.hid_devices.len() {
            let dev = &mut self.hid_devices[at];
            let slot_id = dev.slot_id;
            let Some(lights) = dev.lights.as_mut() else {
                continue;
            };
            if lights.refused || lights.sending.is_some() || lights.shown == Some(report) {
                continue;
            }
            unsafe { (lights.report as *mut u8).write_volatile(report) };
            let ring = &mut lights.ep0_ring;
            // SET_REPORT with an output report, then the byte, then the status of the keyboard.
            ring.push(
                make_setup(0x21, 0x09, 0x0200, lights.interface.into(), 1),
                8,
                (TRB_TYPE_SETUP << 10) | (1 << 6) | (2 << 16),
            );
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
                self.pass_on(ev);
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn recover_halted_hid(&mut self) {
        let mut targets = [(0usize, 0u8, 0u8); 16];
        let mut target_count = 0usize;
        for (i, d) in self.hid_devices.iter().enumerate() {
            if d.halted && target_count < targets.len() {
                targets[target_count] = (i, d.slot_id, d.dci);
                target_count += 1;
            }
        }
        if target_count == 0 {
            return;
        }
        for &(idx, slot_id, dci) in &targets[..target_count] {
            let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
            if self
                .send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl)
                .is_none()
            {
                continue;
            }
            let Some(deq_ptr) = self
                .hid_devices
                .get(idx)
                .map(|d| (d.ring.phys + (d.ring.enq as u64) * 16) | u64::from(d.ring.cycle))
            else {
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
                if ty != TRB_TYPE_TRANSFER_EVENT || !extra_transfer(ev) {
                    self.pass_on(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        None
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
            let flags = if dir_in {
                (1u32 << 16) | (1u32 << 2)
            } else {
                0
            };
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
                } else {
                    self.pass_on(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        let recovered =
            self.stop_and_reset_ep_ring_with(slot_id, 1, ep0_ring, cmd_timeout_ms, extra_transfer);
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
        ctx: UsbDeviceBindCtx,
        ncm: cranos_runtime::usb_ncm::NcmConfig,
        adb_opt: Option<cranos_runtime::usb_adb::AdbConfig>,
    ) -> ProbeOutcome {
        let UsbDeviceBindCtx {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            mut ep0_ring,
            meta,
        } = ctx;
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
            Some((
                adb,
                adb_in_dci,
                adb_out_dci,
                adb_in_ring,
                adb_out_ring,
                adb_dma,
            ))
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
            self.write_bulk_ep_ctx(
                in_ctx,
                in_dci,
                true,
                ncm.bulk_in_mps,
                ncm.bulk_in_burst,
                in_ring.phys,
            );
            self.write_bulk_ep_ctx(
                in_ctx,
                out_dci,
                false,
                ncm.bulk_out_mps,
                ncm.bulk_out_burst,
                out_ring.phys,
            );
            if let Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, _)) =
                composite_adb.as_ref()
            {
                self.write_bulk_ep_ctx(
                    in_ctx,
                    *adb_in_dci,
                    true,
                    adb.bulk_in_mps,
                    adb.bulk_in_burst,
                    adb_in_ring.phys,
                );
                self.write_bulk_ep_ctx(
                    in_ctx,
                    *adb_out_dci,
                    false,
                    adb.bulk_out_mps,
                    adb.bulk_out_burst,
                    adb_out_ring.phys,
                );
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
            UsbPortDisplay::new(route.root_port, route.route_string),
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
                UsbPortDisplay::new(route.root_port, route.route_string),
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
                rx_buf: Vec::with_capacity(8192),
                rx_pos: 0,
                composite_ncm: true,
            });
        }
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn bind_adb(
        &mut self,
        ctx: UsbDeviceBindCtx,
        adb: cranos_runtime::usb_adb::AdbConfig,
    ) -> ProbeOutcome {
        let UsbDeviceBindCtx {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            mut ep0_ring,
            meta,
        } = ctx;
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
            self.write_bulk_ep_ctx(
                in_ctx,
                in_dci,
                true,
                adb.bulk_in_mps,
                adb.bulk_in_burst,
                in_ring.phys,
            );
            self.write_bulk_ep_ctx(
                in_ctx,
                out_dci,
                false,
                adb.bulk_out_mps,
                adb.bulk_out_burst,
                out_ring.phys,
            );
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
            UsbPortDisplay::new(route.root_port, route.route_string),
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
            rx_buf: Vec::with_capacity(8192),
            rx_pos: 0,
            composite_ncm: false,
        });
        self.rebuild_slot_dispatch();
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
                } else {
                    self.pass_on(ev);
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
            Err(19) => {
                self.stop_and_reset_ep_ring_with(slot_id, dci, ring, cmd_timeout_ms, extra_transfer)
            }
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
            let mut msg = String::with_capacity(48);
            write_xhci_adb_err_into(true, cc, &mut msg);
            return Err(msg);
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
                            let mut msg = String::with_capacity(48);
                            write_xhci_adb_err_into(true, cc, &mut msg);
                            return Err(msg);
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
                } else {
                    self.pass_on(ev);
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
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), adb.out_dma_phys as *mut u8, len);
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
                        let mut msg = String::with_capacity(48);
                        write_xhci_adb_err_into(false, cc, &mut msg);
                        return Err(msg);
                    }
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else {
                    self.pass_on(ev);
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
            self.port_child_slots.push((route.position(), slot_id));
        }
    }

    fn ctx_ptr(&self, base: u64, index: usize) -> *mut u32 {
        (base + (index * self.ctx_size) as u64) as *mut u32
    }

    fn disable_slot_confirmed(&mut self, slot_id: u8) -> bool {
        if slot_id == 0 {
            return true;
        }
        let res = self.send_command_cc(0, (TRB_TYPE_DISABLE_SLOT << 10) | ((slot_id as u32) << 24));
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
        self.detach(Position {
            root_port: port,
            route: 0,
        });
    }

    fn detach(&mut self, gone: Position) {
        let holds = |root_port: u8, route: u32| gone.holds(Position { root_port, route });
        let name = UsbPortDisplay::new(gone.root_port, gone.route);
        let prev_count = self.hid_devices.len();
        self.hid_devices
            .iter()
            .filter(|d| holds(d.port, d.route))
            .for_each(HidDevice::release_keys);
        self.hid_devices.retain(|d| !holds(d.port, d.route));
        self.hubs.retain(|hub| !gone.holds(hub.route.position()));
        let mut gone_sticks_inline = XhciInlineVec::<Stick, 8>::new();
        let mut gone_sticks_overflow: Vec<Stick> = Vec::new();
        for stick in self
            .sticks
            .extract_if(.., |stick| gone.holds(stick.position()))
        {
            if let Err(stick) = gone_sticks_inline.push(stick) {
                gone_sticks_overflow.push(stick);
            }
        }
        if let Some(ncm) = self.ncm_device.take_if(|d| holds(d.port, d.route)) {
            crate::net::usb::detach_device();
            kprintln!(
                "[xhci] Unplugged USB CDC-NCM device on port {}",
                UsbPortDisplay::new(ncm.port, ncm.route)
            );
        }
        if let Some(adb) = self.adb_device.take_if(|d| holds(d.port, d.route)) {
            crate::adb::on_usb_detached();
            kprintln!(
                "[xhci] Unplugged USB ADB device on port {}",
                UsbPortDisplay::new(adb.port, adb.route)
            );
        }
        let mut detached_generic =
            XhciInlineVec::<GenericUsbDevice, MAX_GENERIC_USB_DEVICES>::new();
        let mut detached_generic_overflow: Vec<GenericUsbDevice> = Vec::new();
        for slot_opt in &mut self.generic_usb_devices {
            if let Some(dev) = slot_opt.take_if(|d| holds(d.port, d.route)) {
                kprintln!(
                    "[xhci] Unplugged mediated USB {:04x}:{:04x} (instance={}) on port {}",
                    dev.vendor_id,
                    dev.product_id,
                    dev.instance_id,
                    UsbPortDisplay::new(dev.port, dev.route)
                );
                if let Err(dev) = detached_generic.push(dev) {
                    detached_generic_overflow.push(dev);
                }
            }
        }
        self.usb_devices.retain(|d| !holds(d.port, d.route));
        self.rebuild_slot_dispatch();
        let mut child_slots = XhciPortSlotList::new();
        self.port_child_slots.retain(|&(position, slot)| {
            if gone.holds(position) {
                child_slots.push(slot);
                false
            } else {
                true
            }
        });
        let mut disabled_slots = XhciSlotStopLog::new();
        for &child_slot in child_slots.as_slice().iter().rev() {
            let stopped = self.disable_slot_confirmed(child_slot);
            disabled_slots.record(child_slot, stopped);
        }
        if gone.route == 0 {
            let idx = (gone.root_port as usize).min(MAX_PORTS_TRACKED - 1);
            let slot = core::mem::take(&mut self.port_bound_slot[idx]);
            if slot != 0 {
                let stopped = self.disable_slot_confirmed(slot);
                disabled_slots.record(slot, stopped);
            }
        }
        for dev in detached_generic
            .into_iter()
            .chain(detached_generic_overflow)
        {
            let hw_stopped = match disabled_slots.lookup(dev.slot_id) {
                Some(stopped) => stopped,
                None => self.disable_slot_confirmed(dev.slot_id),
            };
            self.generic_dma_pool
                .release(dev.dma_pages().as_slice(), hw_stopped);
        }
        for stick in gone_sticks_inline.into_iter().chain(gone_sticks_overflow) {
            kprintln!("[xhci] Unplugged USB Mass Storage on port {name}");
            // The controller can still write into the memory of a slot that did not stop.
            if disabled_slots.was_stopped(stick.slot()) {
                self.stick_memory.push(stick.into_memory());
            }
        }
        if self.hid_devices.len() != prev_count {
            kprintln!("[xhci] Unplugged USB HID device(s) on port {name}");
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

        let address = (TRB_TYPE_ADDRESS_DEVICE << 10) | ((slot_id as u32) << 24);
        if let Err(code) = self.send_command_cc(in_ctx, address) {
            self.disable_slot(slot_id);
            return Err(("address_device", code));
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
            ep0_c
                .add(1)
                .write_volatile((d1 & 0x0000_FFFF) | (mps << 16));
        }
        let _ = self.send_command(
            in_ctx,
            (TRB_TYPE_EVALUATE_CONTEXT << 10) | ((slot_id as u32) << 24),
        );
    }

    fn bind_hub(&mut self, hub: HubTarget, mut ep0_ring: TrbRing) -> ProbeOutcome {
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
        let (desc_val, desc_len): (u16, u16) = if speed >= 4 {
            (0x2A00, 12)
        } else {
            (0x2900, 9)
        };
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
        let Some(hub_desc) = parse_usb_hub_descriptor(hd, speed) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        };
        let num_ports = hub_desc.num_ports;
        let ttt = hub_desc.ttt;
        let pwr_on_us = hub_desc.pwr_on_us;

        let intr_cfg = intr_ep.and_then(|(ep_addr, mps, interval)| {
            let dci = (ep_addr & 0x0F) * 2 + 1;
            if !(2..32).contains(&dci) {
                return None;
            }
            Some((
                dci,
                mps.max(1) as u32,
                xhci_intr_interval(speed, interval),
                TrbRing::new()?,
            ))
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
                ep_c.add(1)
                    .write_volatile((3 << 1) | (7 << 3) | (mps << 16));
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
        kprintln!(
            "[xhci] Watching USB hub on {:02x}:{:02x}.{} port={} (slot={} speed={} ports={})",
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            num_ports,
        );
        let powered = cpu::now_nanos().saturating_add((pwr_on_us + 50_000) * 1000);
        let mut ports = Vec::with_capacity(usize::from(num_ports));
        for _ in 0..num_ports {
            ports.push(Port::new(powered));
        }
        self.hubs.push(Hub {
            route,
            speed,
            slot_id,
            ep0_ring: Some(ep0_ring),
            buf: desc_buf,
            changes: intr_cfg.map(|(dci, mps, _, ring)| HubChanges {
                dci,
                len: mps.min(64),
                ring,
                listens: false,
            }),
            ports,
            has_news: false,
            next_look: powered,
            faults: 0,
        });
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn ask_hub(
        &mut self,
        slot_id: u8,
        ring: &mut TrbRing,
        setup: u64,
        data: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len_timeout(slot_id, ring, setup, data, 50, 50, None, &mut |_| false)
            .is_some()
    }

    fn step_hubs(&mut self, now: u64) {
        for index in 0..self.hubs.len() {
            let hub = &mut self.hubs[index];
            if hub.faults > 0 && now < hub.next_look {
                continue;
            }
            // A hub that cannot report its changes needs a look at each port.
            if hub.changes.is_none() && now >= hub.next_look {
                hub.next_look = now.saturating_add(1_000_000_000);
                hub.ports.iter_mut().for_each(Port::has_news);
            }
            let due = hub.ports.iter().position(|port| port.is_due(now));
            if due.is_some() || hub.has_news {
                self.look_at_hub(index, due, now);
                return;
            }
            if let Some(changes) = hub.changes.as_mut().filter(|changes| !changes.listens) {
                changes.listens = true;
                changes.ring.push(
                    hub.buf + HUB_CHANGES_AT,
                    changes.len,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5),
                );
                let (slot, dci) = (hub.slot_id, changes.dci);
                self.ring_doorbell(slot, u32::from(dci));
            }
        }
    }

    fn look_at_hub(&mut self, index: usize, due: Option<usize>, now: u64) {
        let hub = &mut self.hubs[index];
        let Some(mut ring) = hub.ep0_ring.take() else {
            return;
        };
        let (slot, buf, speed, route) = (hub.slot_id, hub.buf, hub.speed, hub.route);
        let mut works = true;
        if core::mem::take(&mut hub.has_news) {
            // The power of the hub changed. The hub reports it until the driver clears it.
            for feature in [0, 1] {
                works &= self.ask_hub(slot, &mut ring, make_setup(0x20, 1, feature, 0, 0), None);
            }
        }
        if let Some(port) = due {
            works = self.look_at_hub_port(index, port, &mut ring, (slot, buf, speed, route), now);
        }
        // Only a hub behind this one can be gone now, and it stands later in the list.
        let hub = &mut self.hubs[index];
        hub.ep0_ring = Some(ring);
        if works {
            hub.faults = 0;
            return;
        }
        hub.faults = hub.faults.saturating_add(1);
        hub.next_look = if hub.faults < 5 {
            now.saturating_add(500_000_000)
        } else {
            u64::MAX
        };
        if hub.faults == 5 {
            kprintln!(
                "[xhci] The USB hub on port {} does not answer",
                UsbPortDisplay::new(route.root_port, route.route_string)
            );
        }
    }

    fn look_at_hub_port(
        &mut self,
        index: usize,
        port: usize,
        ring: &mut TrbRing,
        (slot, buf, speed, route): (u8, u64, u32, UsbRoute),
        now: u64,
    ) -> bool {
        let number = port as u8 + 1;
        if !self.ask_hub(
            slot,
            ring,
            make_setup(0xA3, 0, 0, u16::from(number), 4),
            Some((buf, 4, true)),
        ) {
            return false;
        }
        let status =
            usb_hub::Status::from_bytes(unsafe { (buf as *const [u8; 4]).read_volatile() });
        for feature in status.features() {
            let _ = self.ask_hub(
                slot,
                ring,
                make_setup(0x23, 1, feature, u16::from(number), 0),
                None,
            );
        }
        match self.hubs[index].ports[port].look(status, speed, now) {
            Step::Nothing => {}
            Step::Reset => {
                return self.ask_hub(
                    slot,
                    ring,
                    make_setup(0x23, 3, 4, u16::from(number), 0),
                    None,
                );
            }
            Step::Forget => self.detach(route.child(number, slot, speed, speed).position()),
            Step::Start(child_speed) => {
                let result = match self
                    .probe_behind_hub(route.child(number, slot, speed, child_speed), child_speed)
                {
                    ProbeOutcome::Bound(_) => Started::Yes,
                    ProbeOutcome::NonHid => Started::Never,
                    ProbeOutcome::Retryable | ProbeOutcome::Empty => Started::NotYet,
                };
                self.hubs[index].ports[port].started(result, cpu::now_nanos());
            }
        }
        true
    }

    fn probe_behind_hub(&mut self, route: UsbRoute, speed: u32) -> ProbeOutcome {
        let (Some(dev_ctx), Some(in_ctx), Some(ep0_phys)) = (
            mem::alloc_dma_zeroed(32 * self.ctx_size, 4096),
            mem::alloc_dma_zeroed(33 * self.ctx_size, 4096),
            mem::alloc_dma_zeroed(RING_LEN * 16, 4096),
        ) else {
            return ProbeOutcome::Retryable;
        };
        match self.address_slot(route, speed, dev_ctx, in_ctx, ep0_phys) {
            Ok((slot_id, ep0_ring)) => {
                self.probe_addressed(route, speed, dev_ctx, in_ctx, slot_id, ep0_ring)
            }
            Err(_) => ProbeOutcome::Retryable,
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
        self.probe_addressed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
        )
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
        self.probe_addressed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
        )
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
            if let Some(hdr) = parse_usb_device_descriptor(dd) {
                usb_info.bcd_usb = hdr.bcd_usb;
                usb_info.dev_class = hdr.dev_class;
                usb_info.dev_subclass = hdr.dev_subclass;
                usb_info.dev_proto = hdr.dev_proto;
                usb_info.vendor = hdr.vendor;
                usb_info.product = hdr.product;
                serial_str_idx = hdr.serial_str_idx;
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
        let Some(parsed_cfg_hdr) = parse_usb_config_header(cfg_hdr, GENERIC_USB_MAX_CONFIG_BYTES)
        else {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        };
        let raw_total_len = parsed_cfg_hdr.raw_total_len;
        let fetch_len = parsed_cfg_hdr.fetch_len;
        let cfg_val = parsed_cfg_hdr.cfg_val;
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
        let mut found = XhciInlineVec::<FoundHid, 8>::new();
        let mut descriptor_len = 0;
        let mut cur_hid: Option<(HidKind, u8, bool)> = None;
        let mut cur_msc: Option<FoundMsc> = None;
        let mut found_msc: Option<FoundMsc> = None;
        let mut last_msc_dir = 0u8;
        let mut in_hub_iface = false;
        let mut found_hub_ep: Option<(u8, u16, u8)> = None;
        let mut is_hub = usb_info.dev_class == 9;
        for desc in XhciConfigDescriptorIter::new(cfg) {
            let d = desc.raw;
            let len = d.len();
            let dtype = desc.dtype;
            if dtype == 4 && len >= 9 {
                let iface_num = d[2];
                let alt_setting = d[3];
                let cls = d[5];
                let sub = d[6];
                let proto = d[7];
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
                    } else if cls == 8
                        && (sub == 6 || sub == 5)
                        && proto == 0x50
                        && found_msc.is_none()
                    {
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
            } else if dtype == 0x21 && len >= 9 && cur_hid.is_some() && d[6] == 0x22 {
                descriptor_len = u16::from_le_bytes([d[7], d[8]]);
            } else if dtype == 0x30 && len >= 6 && last_msc_dir != 0 {
                let burst = d[2].min(15);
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
                let ep_addr_raw = d[2];
                let attrs_raw = d[3];
                let mps_raw = u16::from_le_bytes([d[4], d[5]]) & 0x7FF;
                let interval_raw = d[6];
                if usb_info.endpoints.len() < 24 {
                    usb_info
                        .endpoints
                        .push((ep_addr_raw, attrs_raw, mps_raw, interval_raw));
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
                    // Interrupt IN endpoint
                    if (ep_addr_raw & 0x80) != 0 && (attrs_raw & 0x3) == 3 {
                        // A 5-byte Mouse HID interface (e.g. DMXT KVM gadget) carries
                        // [buttons, abs_x(u16 LE), abs_y(u16 LE)] in 0..=32767.
                        let resolved_kind = if kind == HidKind::Mouse && mps_raw == 5 && !boot_proto
                        {
                            HidKind::AbsMouse
                        } else {
                            kind
                        };
                        let _ = found.push(FoundHid {
                            kind: resolved_kind,
                            iface_num,
                            boot_proto,
                            descriptor_len,
                            ep_addr: ep_addr_raw,
                            mps: mps_raw.max(4),
                            interval: interval_raw,
                        });
                        cur_hid = None;
                    }
                }
            }
        }

        let (dev_vendor, dev_product, dev_class) =
            (usb_info.vendor, usb_info.product, usb_info.dev_class);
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
                    UsbPortDisplay::new(route.root_port, route.route_string),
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
            return self.bind_hub(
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
            let place = Place {
                slot: slot_id,
                speed,
                dev_ctx,
                in_ctx,
            };
            return self.bind_msc(route, place, ep0_ring, msc);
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
                UsbDeviceBindCtx {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    ep0_ring,
                    meta: dev_meta,
                },
                ncm,
                found_adb,
            );
        }

        if found.is_empty()
            && let Some(adb) = found_adb
        {
            return self.bind_adb(
                UsbDeviceBindCtx {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    ep0_ring,
                    meta: dev_meta,
                },
                adb,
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
                cfg,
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
        let mut pending = XhciInlineVec::<PendingEp, 8>::new();

        for mut hid in found {
            // Boot mouse reports can omit the wheel. Select report protocol
            // only after validating the actual layout for this interface.
            let len = hid.descriptor_len;
            let iface = hid.iface_num as u16;
            if hid.kind == HidKind::Mouse
                && (1..=1024).contains(&len)
                && self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x81, 6, 0x2200, iface, len),
                    Some((desc_buf, len, true)),
                ) == Some(len as usize)
                && let Some(layout) = MouseReport::from_descriptor(unsafe {
                    core::slice::from_raw_parts(desc_buf as *const u8, len as usize)
                })
                && (!hid.boot_proto
                    || self.control_transfer(
                        slot_id,
                        &mut ep0_ring,
                        make_setup(0x21, 0x0B, 1, iface, 0),
                        None,
                    ))
            {
                hid.kind = HidKind::Wheel(layout);
            } else if hid.kind == HidKind::Mouse && hid.mps == 5 {
                hid.kind = HidKind::AbsMouse;
            } else if hid.kind != HidKind::AbsMouse && hid.boot_proto {
                let _ = self.control_transfer(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x21, 0x0B, 0, iface, 0),
                    None,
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
            if !(2..32).contains(&dci) {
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
            let _ = pending.push(PendingEp {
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
            for ep in pending.iter() {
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
                UsbPortDisplay::new(route.root_port, route.route_string),
                slot_id,
                ep.dci,
                speed,
                ep.mps
            );

            // The reports use the first part of their page.
            let report = ep.buf_phys + HID_IN_SLOTS as u64 * 64;
            let lights = ep0_ring
                .take_if(|_| ep.kind == HidKind::Keyboard)
                .map(|ep0_ring| Lights {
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

        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    fn scan_hotplug_ports(&mut self, now_ns: u64, force_mask: u64) {
        let do_full_scan = now_ns.saturating_sub(self.last_port_scan_ns) >= 250_000_000;
        if !do_full_scan && force_mask == 0 {
            return;
        }
        if do_full_scan {
            self.last_port_scan_ns = now_ns;
        }
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        for port in 1..=max_p {
            if !do_full_scan && (force_mask & (1u64 << port)) == 0 {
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
        let mut popped = 0usize;
        for _ in 0..64 {
            let Some(ev) = self.pop_event_no_erdp() else {
                break;
            };
            popped += 1;
            self.pass_on(ev);
        }
        if popped > 0 {
            self.commit_erdp();
        }
        self.pump_ncm_tx();
        self.pump_lights();
        self.step_sticks();
        if scan_hotplug {
            self.recover_halted_hid();
            self.recover_halted_ncm();
            let hotplug_mask = core::mem::take(&mut self.pending_hotplug_mask);
            self.scan_hotplug_ports(cpu::now_nanos(), hotplug_mask);
            if !self.hubs.is_empty() {
                self.step_hubs(cpu::now_nanos());
            }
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
        let iface = dev
            .interfaces
            .iter()
            .find(|i| i.iface_num == iface_num)
            .ok_or(ENOENT)?;
        let mut iface_eps = [0u8; 32];
        let mut ep_count = 0usize;
        for ep in iface.endpoints.iter().flatten() {
            if ep_count < iface_eps.len() {
                iface_eps[ep_count] = ep.state.ep_addr;
                ep_count += 1;
            }
        }
        let validated = validate_usb_control_setup(
            setup,
            iface_num,
            &iface_eps[..ep_count],
            device_iface_count,
        )?;
        if validated.dir_in {
            if data_in.len() < validated.w_length {
                return Err(EINVAL);
            }
        } else if data_out.len() != validated.w_length {
            return Err(EINVAL);
        }
        let data_arg = if validated.w_length > 0 {
            Some((
                dev.ep0_dma_phys,
                validated.w_length as u16,
                validated.dir_in,
            ))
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

#[inline]
fn xhci_controllers() -> &'static [XhciController] {
    let ptr = &raw const XHCI_CONTROLLERS;
    unsafe { &*ptr }
}

#[inline]
fn xhci_controllers_mut() -> &'static mut Vec<XhciController> {
    let ptr = &raw mut XHCI_CONTROLLERS;
    unsafe { &mut *ptr }
}

#[inline]
fn xhci_init() -> &'static Option<XhciInit> {
    let ptr = &raw const XHCI_INIT;
    unsafe { &*ptr }
}

#[inline]
fn xhci_init_mut() -> &'static mut Option<XhciInit> {
    let ptr = &raw mut XHCI_INIT;
    unsafe { &mut *ptr }
}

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
            sticks: Vec::new(),
            stick_memory: Vec::new(),
            ncm_device: None,
            adb_device: None,
            generic_usb_devices: Vec::new(),
            generic_dma_pool: GenericDmaPool::default(),
            usb_devices: Vec::new(),
            port_bound_slot: [0; MAX_PORTS_TRACKED],
            port_child_slots: Vec::new(),
            hubs: Vec::new(),
            port_probe_attempts: [0; MAX_PORTS_TRACKED],
            port_next_retry_ns: [0; MAX_PORTS_TRACKED],
            last_port_scan_ns: cpu::now_nanos(),
            pending_hotplug_mask: 0,
            slot_dispatch: XhciSlotDispatch::new(),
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
        ctrl.wr32(ir0, 0); // IMAN polling mode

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
    let mut slots = Vec::with_capacity(controllers.len());
    for pci in controllers {
        slots.push(ControllerSlot {
            pci,
            ctrl: None,
            max_slots: 0,
            max_scratchpads: 0,
            bios_cap_off: None,
            erst_phys: 0,
            evt_ring_phys: 0,
        });
    }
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
        let Some(state) = xhci_init_mut().as_mut() else {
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
                let ctrls = xhci_controllers_mut();
                for (idx, slot) in state.slots.iter_mut().enumerate() {
                    if state.scheduler.is_controller_ready(idx)
                        && let Some(ctrl) = slot.ctrl.take()
                    {
                        ctrls.push(ctrl);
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

static RESUME_PML4: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Kicks off non-blocking xHCI USB controller re-initialization after ACPI S3 resume so
/// USB HID/storage/NCM devices come back without delaying desktop interactivity.
pub fn resume_after_s3(pml4_phys: u64) {
    let had_any = !xhci_controllers().is_empty() || xhci_init().is_some();
    if !had_any {
        return;
    }
    xhci_controllers_mut().clear();
    *xhci_init_mut() = None;
    RESUME_PML4.store(pml4_phys, core::sync::atomic::Ordering::Release);
    if begin_init(pci::devices()) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    } else {
        let _ = step_init(pml4_phys, false);
    }
}

pub fn poll() {
    let resume_pml4 = RESUME_PML4.load(core::sync::atomic::Ordering::Acquire);
    if resume_pml4 != 0 && step_init(resume_pml4, false) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    }
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll();
    }
    if let Some(init) = xhci_init_mut().as_mut() {
        for (idx, slot) in init.slots.iter_mut().enumerate() {
            if init.scheduler.is_controller_ready(idx)
                && let Some(ctrl) = slot.ctrl.as_mut()
            {
                ctrl.poll();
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
    for ctrl in xhci_controllers() {
        halt_controller(ctrl);
    }
    if let Some(init) = xhci_init() {
        for slot in &init.slots {
            if let Some(ctrl) = slot.ctrl.as_ref() {
                halt_controller(ctrl);
            }
        }
    }
}

/// Fast mid-inference poll that drains HID/NCM transfer events and pumps outbound NCM frames
/// without performing port hot-plug resets or delays (< 2 microseconds).
pub fn poll_transfers_only() {
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll_transfers_only();
    }
}

/// Immediately submits queued outbound USB CDC-NCM frames and drains completed transfers.
pub fn pump_usb_net() {
    poll_transfers_only();
}

pub fn controller_count() -> usize {
    xhci_controllers().len()
}

pub fn hid_device_count() -> usize {
    xhci_controllers().iter().map(|c| c.hid_devices.len()).sum()
}

/// Returns descriptor summaries for all USB devices enumerated across active xHCI root ports.
pub fn list_devices() -> Vec<UsbDeviceInfo> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.usb_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        out.extend(ctrl.usb_devices.iter().cloned());
    }
    out
}

/// Returns `(vendor_id, product_id, interface, events)` for bound nonessential USB HID interfaces
/// mediated to isolated Ring-3 drivers (excluding boot-critical keyboard and mouse interfaces).
pub fn generic_hid_devices() -> Vec<(u16, u16, u8, u64)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.hid_devices.iter())
        .filter(|d| matches!(d.kind, HidKind::Generic { .. }))
        .count();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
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
    out
}

/// Returns unclaimed nonessential USB interfaces with configured Bulk endpoints mediated for
/// isolated Ring-3 drivers (never includes boot keyboard/mouse, hubs, MSC, NCM, or ADB).
pub fn generic_usb_devices() -> Vec<GenericUsbSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .map(|d| d.interfaces.len())
        .sum();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            let device_interface_count = dev.total_alt0_ifaces;
            for iface in &dev.interfaces {
                let ep_count = iface.endpoints.iter().flatten().count();
                let mut endpoints = Vec::with_capacity(ep_count);
                for ep in iface.endpoints.iter().flatten() {
                    endpoints.push(ep.descriptor());
                }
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
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if let Ok(desc) = dev.desc_for_iface(dev.parsed_uvc.vs_interface) {
            out.push(GenericUsbSummary {
                instance_id: dev.instance_id,
                vendor_id: desc.vendor_id,
                product_id: desc.product_id,
                interface: desc.interface,
                class: desc.class,
                subclass: desc.subclass,
                protocol: desc.protocol,
                speed: desc.speed,
                device_interface_count: desc.device_interface_count,
                endpoints: desc.endpoints,
            });
        }
    }
    out
}

/// Returns attached USB-UVC cameras mediated behind trusted `xhci` for isolated Ring-3 drivers.
pub fn generic_uvc_cameras() -> Vec<GenericUvcCameraSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .filter(|d| d.uvc_camera.is_some())
        .count();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if let Some(ref uvc) = dev.uvc_camera {
                out.push(GenericUvcCameraSummary {
                    instance_id: dev.instance_id,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    speed: dev.speed,
                    uvc: uvc.clone(),
                });
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.connected {
            out.push(GenericUvcCameraSummary {
                instance_id: dev.instance_id,
                vendor_id: dev.vendor_id,
                product_id: dev.product_id,
                speed: 3,
                uvc: dev.parsed_uvc.clone(),
            });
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
    let mut matches = [0u64; 2];
    let mut count = 0usize;
    'outer: for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.vendor_id == vid
                && dev.product_id == pid
                && dev.interfaces.iter().any(|i| i.iface_num == iface_num)
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break 'outer;
                }
            }
        }
    }
    if count < matches.len() {
        for dev in UVC_REPLAY_DEVICES.lock().iter() {
            if dev.connected
                && dev.vendor_id == vid
                && dev.product_id == pid
                && dev.parsed_uvc.vs_interface == iface_num
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break;
                }
            }
        }
    }
    resolve_unique_usb_instance(matches[..count].iter().copied())
        .map_err(alloc::string::String::from)
}

/// Returns the mediated [`UsbInterfaceDesc`] for a pinned live `(instance_id, iface_num)`.
pub fn generic_usb_desc(instance_id: u64, iface_num: u8) -> Option<UsbInterfaceDesc> {
    for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.instance_id == instance_id {
                let device_interface_count = dev.total_alt0_ifaces;
                if let Some(iface) = dev.interfaces.iter().find(|i| i.iface_num == iface_num) {
                    let ep_count = iface.endpoints.iter().flatten().count();
                    let mut endpoints = Vec::with_capacity(ep_count);
                    for ep in iface.endpoints.iter().flatten() {
                        endpoints.push(ep.descriptor());
                    }
                    return Some(UsbInterfaceDesc {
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
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.instance_id == instance_id {
            return dev.desc_for_iface(iface_num).ok();
        }
    }
    None
}

fn with_generic_usb<R>(
    instance_id: u64,
    iface_num: u8,
    f: impl FnOnce(&mut XhciController, &mut GenericUsbDevice) -> Result<R, i64>,
) -> Result<R, i64> {
    for ctrl in xhci_controllers_mut().iter_mut() {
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
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_control_op(dev, iface_num, setup, data_out, data_in, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.control_for_iface(iface_num, setup, data_out, data_in);
    }
    Err(ENOENT)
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
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_in_op(dev, iface_num, ep_addr, dst, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.bulk_in_for_iface(iface_num, ep_addr, dst);
    }
    Err(ENOENT)
}

/// Resets and clears halt state on a Bulk endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_reset_ep(instance_id: u64, iface_num: u8, ep_addr: u8) -> Result<(), i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_reset_ep_op(dev, iface_num, ep_addr)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.reset_ep_for_iface(iface_num, ep_addr);
    }
    Err(ENOENT)
}

/// Stops any in-flight Bulk IN TRBs and clears buffered RX bytes on a pinned `(instance_id, iface)`
/// when an isolated Ring-3 driver exits, faults, or is cancelled.
pub fn generic_usb_quiesce_interface(instance_id: u64, iface_num: u8) {
    if with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_quiesce_iface_op(dev, iface_num);
        Ok(())
    })
    .is_ok()
    {
        return;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        dev.quiesce_endpoint();
    }
}

/// Returns `(bus, dev, func, cap_base, max_ports, connected_ports)` for each initialized xHCI controller.
pub fn controllers_info() -> Vec<(u8, u8, u8, u64, u8, Vec<u8>)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ctrls.len());
    for ctrl in ctrls {
        let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        let mut connected_mask = 0u64;
        for port in 1..=limit {
            if (ctrl.rd32(ctrl.portsc_addr(port)) & 1) != 0 {
                connected_mask |= 1u64 << port;
            }
        }
        let mut connected = Vec::with_capacity(connected_mask.count_ones() as usize);
        xhci_collect_connected_ports(connected_mask, &mut connected);
        out.push((
            ctrl.pci_loc.0,
            ctrl.pci_loc.1,
            ctrl.pci_loc.2,
            ctrl.cap_base,
            ctrl.max_ports,
            connected,
        ));
    }
    out
}

/// Executes a raw USB EP0 control transfer against an unbound connected root port.
#[expect(clippy::too_many_arguments)]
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
    let ctrl = xhci_controllers_mut().get_mut(ctrl_idx).ok_or_else(|| {
        let mut msg = String::with_capacity(48);
        write_xhci_ctrl_index_err_into(ctrl_idx, &mut msg);
        msg
    })?;
    let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
    if port == 0 || port > limit {
        let mut msg = String::with_capacity(56);
        write_xhci_port_range_err_into(port, limit, &mut msg);
        return Err(msg);
    }
    if ctrl.port_bound_slot[port as usize] != 0 {
        let mut msg = String::with_capacity(64);
        write_xhci_port_bound_err_into(port, &mut msg);
        return Err(msg);
    }
    ctrl.ensure_raw_buffers()?;
    let (dev_ctx, in_ctx, ep0_phys, raw_buf) = (
        ctrl.raw_dev_ctx,
        ctrl.raw_in_ctx,
        ctrl.raw_ep0_phys,
        ctrl.raw_buf,
    );
    let (slot_id, _speed, mut ep0_ring) = ctrl
        .setup_port_ep0(port, true, dev_ctx, in_ctx, ep0_phys)
        .map_err(|(_, step, detail)| {
            let mut msg = String::with_capacity(64);
            write_xhci_setup_err_into(port, step, detail, &mut msg);
            msg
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
        let mut msg = String::with_capacity(64);
        write_xhci_xfer_err_into(ctrl_idx, port, &mut msg);
        Err(msg)
    };
    ctrl.disable_slot(slot_id);
    out
}

/// Returns metadata for the currently attached USB ADB interface, if any.
pub fn adb_info() -> Option<AdbDeviceInfo> {
    for ctrl in xhci_controllers() {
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
    None
}

fn with_usb_adb<R>(
    f: impl FnOnce(&mut XhciController, &mut AdbDevice) -> Result<R, String>,
) -> Result<R, String> {
    for ctrl in xhci_controllers_mut().iter_mut() {
        if let Some(mut adb) = ctrl.adb_device.take() {
            let res = f(ctrl, &mut adb);
            ctrl.adb_device = Some(adb);
            return res;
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
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.hid_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        for dev in &ctrl.hid_devices {
            let kind = match dev.kind {
                HidKind::Keyboard => "keyboard",
                HidKind::Mouse => "mouse",
                HidKind::Wheel(_) => "wheel_mouse",
                HidKind::AbsMouse => "abs_mouse",
                HidKind::Generic { .. } => "generic_hid",
            };
            let view = XhciHidStatusView {
                pci_loc: ctrl.pci_loc,
                port: dev.port,
                route: dev.route,
                slot_id: dev.slot_id,
                dci: dev.dci,
                kind,
                mps: dev.mps,
                report_len: usize::from(dev.report_len),
                events: dev.events,
                errors: u64::from(dev.errors),
                halted: dev.halted,
            };
            let mut line = String::with_capacity(112);
            let _ = write_xhci_hid_status_line_into(&mut line, &view);
            out.push(line);
        }
    }
    out
}
