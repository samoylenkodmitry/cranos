use alloc::vec::Vec;

use cranos_runtime::usb_generic::{
    GENERIC_USB_DMA_BYTES, GENERIC_USB_MAX_POLL_EVENTS, GenericEp0State, GenericUsbTransport,
    XferEvent, run_ep0_control,
};

use crate::cpu;

use super::super::trb::Trb;
use super::super::types::*;

pub(super) struct XhciGenericIo<'a> {
    pub(super) ctrl: &'a mut XhciController,
    pub(super) slot_id: u8,
    pub(super) ep0_ring: &'a mut TrbRing,
    pub(super) ep0_state: &'a mut GenericEp0State,
    pub(super) interfaces: &'a mut [GenericUsbIface],
    pub(super) target_ring: &'a mut TrbRing,
    pub(super) target_dma_phys: u64,
    pub(super) target_dci: u8,
    pub(super) target_ep_addr: u8,
    pub(super) last_xfer_trb: Option<Trb>,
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
