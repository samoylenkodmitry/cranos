use alloc::string::String;

use cranos_runtime::usb_generic::Ep0TransferOutcome;

use crate::cpu;

use super::super::trb::Trb;
use super::super::types::{
    TRB_TYPE_CMD_COMPLETION, TRB_TYPE_DATA, TRB_TYPE_RESET_EP, TRB_TYPE_SET_TR_DEQ, TRB_TYPE_SETUP,
    TRB_TYPE_STATUS, TRB_TYPE_TRANSFER_EVENT, TrbRing, XhciController, make_setup,
};

impl XhciController {
    pub(in crate::xhci) fn wait_event_timeout_with(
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

    pub(in crate::xhci) fn send_command_cc_timeout_with(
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

    pub(in crate::xhci) fn send_command_cc(
        &mut self,
        param: u64,
        control: u32,
    ) -> Result<Trb, u32> {
        self.send_command_cc_timeout_with(param, control, 500, &mut |_| false)
    }

    pub(in crate::xhci) fn send_command(&mut self, param: u64, control: u32) -> Option<Trb> {
        self.send_command_cc(param, control).ok()
    }

    pub(in crate::xhci) fn control_transfer_len(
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
    pub(in crate::xhci) fn control_transfer_len_timeout(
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
    pub(in crate::xhci) fn control_transfer_len_timeout_status(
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

    pub(in crate::xhci) fn control_transfer(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len(slot_id, ep0_ring, setup_packet, data_buf)
            .is_some()
    }

    pub(in crate::xhci) fn reset_ep0_halt_with(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        self.reset_halted_ep_ring_with(slot_id, 1, ep0_ring, cmd_timeout_ms, extra_transfer)
    }

    pub(in crate::xhci) fn clear_ep_halt(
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

    pub(in crate::xhci) fn read_usb_string_utf16(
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

    pub(in crate::xhci) unsafe fn write_bulk_ep_ctx(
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
