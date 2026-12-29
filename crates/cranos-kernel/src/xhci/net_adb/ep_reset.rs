use crate::cpu;
use crate::kprintln;

use super::super::trb::Trb;
use super::super::types::*;

impl XhciController {
    pub(in super::super) fn stop_and_reset_ep_ring_with(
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

    pub(in super::super) fn reset_halted_ep_ring_with(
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

    pub(in super::super) fn stop_and_reset_ep_ring(
        &mut self,
        slot_id: u8,
        dci: u8,
        ring: &TrbRing,
    ) {
        let _ = self.stop_and_reset_ep_ring_with(slot_id, dci, ring, 500, &mut |_| false);
    }
}
