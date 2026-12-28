use core::sync::atomic::{Ordering, fence};

use cranos_runtime::hda_xhci_hotpath::{
    XHCI_SLOT_ADB, XHCI_SLOT_GENERIC, XHCI_SLOT_HID, XHCI_SLOT_HUB, XHCI_SLOT_NCM, XhciEventKind,
    advance_event_ring, decode_hid_boot_keyboard, decode_hid_button_changes, decode_xhci_event_trb,
};
use cranos_runtime::keyboard::usb_lights;
use cranos_runtime::usb_generic::Ep0TransferOutcome;

use crate::cpu;
use crate::input::{self, InputEvent};
use crate::kprintln;

use super::trb::Trb;
use super::types::*;

impl XhciController {
    #[inline]
    pub(super) fn rd32(&self, addr: u64) -> u32 {
        unsafe { (addr as *const u32).read_volatile() }
    }

    #[inline]
    pub(super) fn wr32(&self, addr: u64, val: u32) {
        unsafe { (addr as *mut u32).write_volatile(val) };
    }

    #[inline]
    pub(super) fn wr64(&self, addr: u64, val: u64) {
        unsafe {
            (addr as *mut u32).write_volatile(val as u32);
            ((addr + 4) as *mut u32).write_volatile((val >> 32) as u32);
        }
    }

    #[inline]
    pub(super) fn ring_doorbell(&self, slot: u8, target: u32) {
        fence(Ordering::SeqCst);
        self.wr32(self.db_base + (slot as u64) * 4, target);
    }

    pub(super) fn portsc_addr(&self, port: u8) -> u64 {
        self.op_base + 0x400 + ((port as u64 - 1) * 0x10)
    }

    pub(super) fn find_bios_handoff_cap(&self, xecp_dwords: u32) -> Option<u64> {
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

    pub(super) fn clear_bios_legacy_smi(&self, cap_off: u64) {
        // Clear legacy SMI enables in USBLEGCTLSTS (offset + 4).
        let ctl = self.rd32(self.cap_base + cap_off + 4);
        self.wr32(
            self.cap_base + cap_off + 4,
            (ctl & 0x000E_0000) | 0xE000_0000,
        );
    }

    pub(super) fn rebuild_slot_dispatch(&mut self) {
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
    pub(super) fn commit_erdp(&self) {
        let next_erdp = self.evt_ring_phys + (self.evt_deq as u64) * 16;
        // Write ERDP with EHB (bit 3) cleared/acked
        self.wr64(self.rt_base + 0x20 + 0x18, next_erdp | (1 << 3));
    }

    pub(super) fn pop_event_no_erdp(&mut self) -> Option<Trb> {
        let ptr = unsafe { (self.evt_ring_phys as *const Trb).add(self.evt_deq) };
        let trb = Trb::read_event(self.evt_cycle, |word| unsafe {
            ptr.cast::<u32>().add(word).read_volatile()
        })?;
        (self.evt_deq, self.evt_cycle) =
            advance_event_ring(self.evt_deq, self.evt_cycle, EVENT_RING_LEN);
        Some(trb)
    }

    pub(super) fn pop_event(&mut self) -> Option<Trb> {
        let trb = self.pop_event_no_erdp()?;
        self.commit_erdp();
        Some(trb)
    }

    pub(super) fn stash_hotplug_port(&mut self, port: u8) {
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        if port >= 1 && port <= max_p {
            self.pending_hotplug_mask |= 1u64 << port;
        }
    }

    pub(super) fn pass_on(&mut self, ev: Trb) {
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

    pub(super) fn dispatch_transfer_event(&mut self, ev: Trb) {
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

    pub(super) fn dispatch_transfer_decoded(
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

    pub(super) fn pump_lights(&mut self) {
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

    pub(super) fn wait_us_draining(&mut self, us: u64) {
        let deadline = cpu::now_nanos().saturating_add(us.saturating_mul(1000));
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                self.pass_on(ev);
            } else {
                core::hint::spin_loop();
            }
        }
    }

    pub(super) fn recover_halted_hid(&mut self) {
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

    pub(super) fn recover_halted_ncm(&mut self) {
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

    pub(super) fn pump_ncm_tx(&mut self) {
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

    pub(super) fn wait_event_timeout_with(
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

    pub(super) fn send_command_cc_timeout_with(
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

    pub(super) fn send_command_cc(&mut self, param: u64, control: u32) -> Result<Trb, u32> {
        self.send_command_cc_timeout_with(param, control, 500, &mut |_| false)
    }

    pub(super) fn send_command(&mut self, param: u64, control: u32) -> Option<Trb> {
        self.send_command_cc(param, control).ok()
    }

    pub(super) fn control_transfer_len(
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
    pub(super) fn control_transfer_len_timeout(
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
    pub(super) fn control_transfer_len_timeout_status(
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

    pub(super) fn control_transfer(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len(slot_id, ep0_ring, setup_packet, data_buf)
            .is_some()
    }

    pub(super) fn reset_ep0_halt_with(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        self.reset_halted_ep_ring_with(slot_id, 1, ep0_ring, cmd_timeout_ms, extra_transfer)
    }

    pub(super) fn clear_ep_halt(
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
    pub(super) fn read_usb_string_utf16(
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

    pub(super) unsafe fn write_bulk_ep_ctx(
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
}
