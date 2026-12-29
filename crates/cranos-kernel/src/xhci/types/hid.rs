use cranos_runtime::hid_mouse::MouseReport;

use crate::input;

use super::pci_ring::TrbRing;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::xhci) enum HidKind {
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

pub(in crate::xhci) const HID_IN_SLOTS: usize = 16;

pub(in crate::xhci) struct Lights {
    pub(in crate::xhci) ep0_ring: TrbRing,
    pub(in crate::xhci) interface: u8,
    pub(in crate::xhci) report: u64,
    pub(in crate::xhci) shown: Option<u8>,
    pub(in crate::xhci) sending: Option<(u64, u8)>,
    pub(in crate::xhci) refused: bool,
}

pub(in crate::xhci) struct HidDevice {
    pub(in crate::xhci) port: u8,
    pub(in crate::xhci) route: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) dci: u8,
    pub(in crate::xhci) kind: HidKind,
    pub(in crate::xhci) mps: u16,
    pub(in crate::xhci) report_len: u16,
    pub(in crate::xhci) ring: TrbRing,
    pub(in crate::xhci) buf_phys: u64,
    pub(in crate::xhci) rx_head: usize,
    pub(in crate::xhci) rx_tail: usize,
    pub(in crate::xhci) prev_keys: [u8; 6],
    pub(in crate::xhci) prev_mods: u8,
    pub(in crate::xhci) prev_mouse_btns: u8,
    pub(in crate::xhci) events: u64,
    pub(in crate::xhci) errors: u32,
    pub(in crate::xhci) halted: bool,
    pub(in crate::xhci) lights: Option<Lights>,
}

impl HidDevice {
    pub(in crate::xhci) fn release_keys(&self) {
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
