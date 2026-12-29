use cranos_runtime::hda_xhci_hotpath::{decode_hid_boot_keyboard, decode_hid_button_changes};
use cranos_runtime::keyboard::usb_lights;

use crate::input::{self, InputEvent};
use crate::kprintln;

use super::super::types::{
    HID_IN_SLOTS, HidKind, TRB_TYPE_DATA, TRB_TYPE_NORMAL, TRB_TYPE_RESET_EP, TRB_TYPE_SET_TR_DEQ,
    TRB_TYPE_SETUP, TRB_TYPE_STATUS, XhciController, make_setup,
};

impl XhciController {
    pub(super) fn dispatch_hid_transfer(
        &mut self,
        slot_id: u8,
        dci: u8,
        cc: u32,
        residual: usize,
    ) -> bool {
        let mut requeue: Option<(u8, u8)> = None;
        for dev in &mut self.hid_devices {
            if dev.slot_id != slot_id || dev.dci != dci {
                continue;
            }
            if dev.halted {
                return true;
            }
            let cur_buf = dev.buf_phys + (dev.rx_head as u64) * 64;
            dev.rx_head = (dev.rx_head + 1) % HID_IN_SLOTS;
            if cc == 1 || cc == 13 {
                dev.events = dev.events.saturating_add(1);
                let got_len = (dev.report_len as usize).saturating_sub(residual);
                let data = unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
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
                    return true;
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
            return true;
        }
        false
    }

    pub(in crate::xhci) fn pump_lights(&mut self) {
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

    pub(in crate::xhci) fn recover_halted_hid(&mut self) {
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
}
