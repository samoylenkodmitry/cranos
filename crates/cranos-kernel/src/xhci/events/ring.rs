use core::sync::atomic::{Ordering, fence};

use cranos_runtime::hda_xhci_hotpath::{
    XHCI_SLOT_ADB, XHCI_SLOT_GENERIC, XHCI_SLOT_HID, XHCI_SLOT_HUB, XHCI_SLOT_NCM, XhciEventKind,
    advance_event_ring, decode_xhci_event_trb,
};

use crate::cpu;

use super::super::trb::Trb;
use super::super::types::{EVENT_RING_LEN, MAX_PORTS_TRACKED, XhciController};

impl XhciController {
    #[inline]
    pub(in crate::xhci) fn rd32(&self, addr: u64) -> u32 {
        unsafe { (addr as *const u32).read_volatile() }
    }

    #[inline]
    pub(in crate::xhci) fn wr32(&self, addr: u64, val: u32) {
        unsafe { (addr as *mut u32).write_volatile(val) };
    }

    #[inline]
    pub(in crate::xhci) fn wr64(&self, addr: u64, val: u64) {
        unsafe {
            (addr as *mut u32).write_volatile(val as u32);
            ((addr + 4) as *mut u32).write_volatile((val >> 32) as u32);
        }
    }

    #[inline]
    pub(in crate::xhci) fn ring_doorbell(&self, slot: u8, target: u32) {
        fence(Ordering::SeqCst);
        self.wr32(self.db_base + (slot as u64) * 4, target);
    }

    pub(in crate::xhci) fn portsc_addr(&self, port: u8) -> u64 {
        self.op_base + 0x400 + ((port as u64 - 1) * 0x10)
    }

    pub(in crate::xhci) fn find_bios_handoff_cap(&self, xecp_dwords: u32) -> Option<u64> {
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

    pub(in crate::xhci) fn clear_bios_legacy_smi(&self, cap_off: u64) {
        // Clear legacy SMI enables in USBLEGCTLSTS (offset + 4).
        let ctl = self.rd32(self.cap_base + cap_off + 4);
        self.wr32(
            self.cap_base + cap_off + 4,
            (ctl & 0x000E_0000) | 0xE000_0000,
        );
    }

    pub(in crate::xhci) fn rebuild_slot_dispatch(&mut self) {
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
    pub(in crate::xhci) fn commit_erdp(&self) {
        let next_erdp = self.evt_ring_phys + (self.evt_deq as u64) * 16;
        // Write ERDP with EHB (bit 3) cleared/acked
        self.wr64(self.rt_base + 0x20 + 0x18, next_erdp | (1 << 3));
    }

    pub(in crate::xhci) fn pop_event_no_erdp(&mut self) -> Option<Trb> {
        let ptr = unsafe { (self.evt_ring_phys as *const Trb).add(self.evt_deq) };
        let trb = Trb::read_event(self.evt_cycle, |word| unsafe {
            ptr.cast::<u32>().add(word).read_volatile()
        })?;
        (self.evt_deq, self.evt_cycle) =
            advance_event_ring(self.evt_deq, self.evt_cycle, EVENT_RING_LEN);
        Some(trb)
    }

    pub(in crate::xhci) fn pop_event(&mut self) -> Option<Trb> {
        let trb = self.pop_event_no_erdp()?;
        self.commit_erdp();
        Some(trb)
    }

    pub(in crate::xhci) fn stash_hotplug_port(&mut self, port: u8) {
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        if port >= 1 && port <= max_p {
            self.pending_hotplug_mask |= 1u64 << port;
        }
    }

    pub(in crate::xhci) fn pass_on(&mut self, ev: Trb) {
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

    pub(in crate::xhci) fn wait_us_draining(&mut self, us: u64) {
        let deadline = cpu::now_nanos().saturating_add(us.saturating_mul(1000));
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                self.pass_on(ev);
            } else {
                core::hint::spin_loop();
            }
        }
    }
}
