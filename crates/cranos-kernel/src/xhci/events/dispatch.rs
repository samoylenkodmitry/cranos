use cranos_runtime::hda_xhci_hotpath::{
    XHCI_SLOT_ADB, XHCI_SLOT_GENERIC, XHCI_SLOT_HID, XHCI_SLOT_HUB, XHCI_SLOT_NCM, XhciEventKind,
    decode_xhci_event_trb,
};

use super::super::trb::Trb;
use super::super::types::{XhciController, complete_generic_in_on_ifaces};

impl XhciController {
    pub(in crate::xhci) fn dispatch_transfer_event(&mut self, ev: Trb) {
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

    pub(in crate::xhci) fn dispatch_transfer_decoded(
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
        if (slot_flags & XHCI_SLOT_HID) != 0
            && self.dispatch_hid_transfer(slot_id, dci, cc, residual)
        {
            return;
        }
        if (slot_flags & XHCI_SLOT_NCM) != 0
            && self.dispatch_ncm_transfer(slot_id, dci, cc, residual)
        {
            return;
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
}
