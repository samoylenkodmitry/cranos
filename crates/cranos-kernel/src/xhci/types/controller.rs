use alloc::vec::Vec;

use cranos_runtime::hda_xhci_hotpath::{XhciSlotDispatch, format_usb_port_into};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_hub_port_changed;
use cranos_runtime::usb_generic::GenericDmaPool;
use cranos_runtime::usb_hub::{Port, Position};

use super::super::storage::{Memory, Stick};
use super::generic::GenericUsbDevice;
use super::hid::HidDevice;
use super::pci_ring::TrbRing;
use super::usb_net::{AdbDevice, NcmDevice};

pub(in crate::xhci) const MAX_PORTS_TRACKED: usize = 64;
pub(in crate::xhci) const MAX_HUB_DEPTH: u8 = 3;

#[derive(Clone, Copy)]
pub(in crate::xhci) struct UsbRoute {
    pub(in crate::xhci) root_port: u8,
    pub(in crate::xhci) route_string: u32,
    pub(in crate::xhci) depth: u8,
    pub(in crate::xhci) tt_slot: u8,
    pub(in crate::xhci) tt_port: u8,
}

impl UsbRoute {
    pub(in crate::xhci) fn root(port: u8) -> Self {
        Self {
            root_port: port,
            route_string: 0,
            depth: 0,
            tt_slot: 0,
            tt_port: 0,
        }
    }

    pub(in crate::xhci) fn child(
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

    pub(in crate::xhci) const fn position(self) -> Position {
        Position {
            root_port: self.root_port,
            route: self.route_string,
        }
    }
}

pub(in crate::xhci) struct HubTarget {
    pub(in crate::xhci) route: UsbRoute,
    pub(in crate::xhci) speed: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) dev_ctx: u64,
    pub(in crate::xhci) in_ctx: u64,
    pub(in crate::xhci) desc_buf: u64,
    pub(in crate::xhci) intr_ep: Option<(u8, u16, u8)>,
}

pub(in crate::xhci) const HUB_CHANGES_AT: u64 = 1024;

pub(in crate::xhci) struct HubChanges {
    pub(in crate::xhci) dci: u8,
    pub(in crate::xhci) len: u32,
    pub(in crate::xhci) ring: TrbRing,
    pub(in crate::xhci) listens: bool,
}

pub(in crate::xhci) struct Hub {
    pub(in crate::xhci) route: UsbRoute,
    pub(in crate::xhci) speed: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) ep0_ring: Option<TrbRing>,
    pub(in crate::xhci) buf: u64,
    pub(in crate::xhci) changes: Option<HubChanges>,
    pub(in crate::xhci) ports: Vec<Port>,
    pub(in crate::xhci) has_news: bool,
    pub(in crate::xhci) next_look: u64,
    pub(in crate::xhci) faults: u8,
}

impl Hub {
    pub(in crate::xhci) fn hear(&mut self, slot_id: u8, dci: u8, code: u32, rest: usize) -> bool {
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::xhci) enum ProbeOutcome {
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

#[derive(Clone, Copy)]
pub(in crate::xhci) struct UsbDeviceMeta {
    pub(in crate::xhci) vendor: u16,
    pub(in crate::xhci) product: u16,
    pub(in crate::xhci) serial_str_idx: u8,
}

pub(in crate::xhci) struct UsbDeviceBindCtx {
    pub(in crate::xhci) route: UsbRoute,
    pub(in crate::xhci) speed: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) dev_ctx: u64,
    pub(in crate::xhci) in_ctx: u64,
    pub(in crate::xhci) desc_buf: u64,
    pub(in crate::xhci) ep0_ring: TrbRing,
    pub(in crate::xhci) meta: UsbDeviceMeta,
}

pub(in crate::xhci) struct XhciController {
    pub(in crate::xhci) pci_loc: (u8, u8, u8),
    pub(in crate::xhci) cap_base: u64,
    pub(in crate::xhci) op_base: u64,
    pub(in crate::xhci) db_base: u64,
    pub(in crate::xhci) rt_base: u64,
    pub(in crate::xhci) ctx_size: usize, // 32 or 64
    pub(in crate::xhci) max_ports: u8,
    pub(in crate::xhci) dcbaa: u64,
    pub(in crate::xhci) cmd_ring: TrbRing,
    pub(in crate::xhci) evt_ring_phys: u64,
    pub(in crate::xhci) evt_deq: usize,
    pub(in crate::xhci) evt_cycle: bool,
    pub(in crate::xhci) hid_devices: Vec<HidDevice>,
    pub(in crate::xhci) sticks: Vec<Stick>,
    pub(in crate::xhci) stick_memory: Vec<Memory>,
    pub(in crate::xhci) ncm_device: Option<NcmDevice>,
    pub(in crate::xhci) adb_device: Option<AdbDevice>,
    pub(in crate::xhci) generic_usb_devices: Vec<Option<GenericUsbDevice>>,
    pub(in crate::xhci) generic_dma_pool: GenericDmaPool,
    pub(in crate::xhci) usb_devices: Vec<UsbDeviceInfo>,
    pub(in crate::xhci) port_bound_slot: [u8; MAX_PORTS_TRACKED],
    pub(in crate::xhci) port_child_slots: Vec<(Position, u8)>,
    pub(in crate::xhci) hubs: Vec<Hub>,
    pub(in crate::xhci) port_probe_attempts: [u8; MAX_PORTS_TRACKED],
    pub(in crate::xhci) port_next_retry_ns: [u64; MAX_PORTS_TRACKED],
    pub(in crate::xhci) last_port_scan_ns: u64,
    pub(in crate::xhci) pending_hotplug_mask: u64,
    pub(in crate::xhci) slot_dispatch: XhciSlotDispatch,
    pub(in crate::xhci) raw_dev_ctx: u64,
    pub(in crate::xhci) raw_in_ctx: u64,
    pub(in crate::xhci) raw_ep0_phys: u64,
    pub(in crate::xhci) raw_buf: u64,
}
