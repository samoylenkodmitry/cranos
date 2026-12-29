use alloc::collections::VecDeque;
use alloc::rc::Rc;
use core::cell::Cell;
use core::sync::atomic::{Ordering, fence};
use core::task::{Context, Poll, Waker};

use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    build_xhci_bulk_ep_context, build_xhci_bulk_input_flags, build_xhci_bulk_trb_control,
    build_xhci_ep_cmd_control, update_xhci_slot_ctx_entries,
};
use cranos_runtime::usb_storage::{Endpoint, Order, Trouble};
use cranos_runtime::xhci_init::PORTSC_CCS;

use crate::cpu;
use crate::kprintln;

use super::super::trb::Trb;
use super::super::types::*;
use super::host::{Limits, Line, PORT_LOOK, State, Waits, new_number};
use super::stick::{FoundMsc, Memory, Place, Stick};

impl XhciController {
    pub(in crate::xhci) fn take_stick_transfer(&mut self, event: &Trb) -> bool {
        self.sticks
            .iter_mut()
            .any(|stick| stick.take_transfer(event))
    }

    pub(in crate::xhci) fn take_stick_command(&mut self, event: &Trb) {
        self.sticks
            .iter_mut()
            .any(|stick| stick.take_command(event));
    }

    pub(in crate::xhci) fn step_sticks(&mut self) {
        // The work of a stick stays on the desktop core.
        if self.sticks.is_empty() || !crate::core_tls::is_bsp() {
            return;
        }
        let now = cpu::now_nanos();
        let mut sticks = core::mem::take(&mut self.sticks);
        for stick in &mut sticks {
            self.step_stick(stick, now);
        }
        self.sticks = sticks;
    }

    fn step_stick(&mut self, stick: &mut Stick, now: u64) {
        if !matches!(stick.waits, Waits::Nothing)
            && now.saturating_sub(stick.asked.max(stick.looked)) >= PORT_LOOK
        {
            stick.looked = now;
            if self.rd32(self.portsc_addr(stick.port)) & PORTSC_CCS == 0 {
                stick.waits = Waits::Nothing;
                stick.line.answer.set(Some(Err(Trouble::Gone)));
            }
        }
        while stick.prepare(now) {
            let Some(work) = &mut stick.work else { return };
            match work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                Poll::Ready(done) => stick.finish(done, now),
                Poll::Pending => {
                    if let Some(order) = stick.line.order.take() {
                        stick.asked = now;
                        stick.waits = self.carry_out(stick, order);
                    }
                    return;
                }
            }
        }
    }

    fn carry_out(&mut self, stick: &mut Stick, order: Order) -> Waits {
        let slot = stick.place.slot;
        let owner = u32::from(slot) << 24;
        match order {
            Order::Bulk { input, len } => {
                // The buffer lies in one block of 64 KiB, so one entry of the ring covers it.
                let (ring, end) = if input {
                    (&mut stick.input, stick.ends[0].0)
                } else {
                    (&mut stick.output, stick.ends[1].0)
                };
                let part = ring.push(
                    stick.line.buffer,
                    len as u32,
                    build_xhci_bulk_trb_control(TRB_TYPE_NORMAL, input),
                );
                self.ring_doorbell(slot, u32::from(end.place));
                Waits::Transfer {
                    dci: end.place,
                    first: part,
                    last: part,
                    len,
                }
            }
            Order::Control(setup) => {
                let first = stick.control.push(setup, 8, TRB_TYPE_SETUP << 10 | 1 << 6);
                let last = stick
                    .control
                    .push(0, 0, TRB_TYPE_STATUS << 10 | 1 << 16 | 1 << 5);
                self.ring_doorbell(slot, 1);
                Waits::Transfer {
                    dci: 1,
                    first,
                    last,
                    len: 0,
                }
            }
            Order::Stop(place) => {
                self.start_command(0, build_xhci_ep_cmd_control(TRB_TYPE_STOP_EP, slot, place))
            }
            Order::Unhalt(place) => {
                self.start_command(0, build_xhci_ep_cmd_control(TRB_TYPE_RESET_EP, slot, place))
            }
            Order::Rewind(place) => {
                let ring = if place == 1 {
                    &stick.control
                } else if place == stick.ends[0].0.place {
                    &stick.input
                } else {
                    &stick.output
                };
                self.start_command(
                    ring.here(),
                    build_xhci_ep_cmd_control(TRB_TYPE_SET_TR_DEQ, slot, place),
                )
            }
            Order::Renew => {
                self.describe_bulk(stick.place, stick.ends, [&stick.input, &stick.output], true);
                self.start_command(stick.place.in_ctx, TRB_TYPE_CONFIGURE_EP << 10 | owner)
            }
        }
    }

    fn start_command(&mut self, param: u64, control: u32) -> Waits {
        let place = self.cmd_ring.push(param, 0, control);
        self.ring_doorbell(0, 0);
        Waits::Command(place)
    }

    fn describe_bulk(
        &self,
        place: Place,
        ends: [(Endpoint, Limits); 2],
        rings: [&TrbRing; 2],
        again: bool,
    ) {
        let (drop_flags, add_flags, entries) =
            build_xhci_bulk_input_flags(ends[0].0.place, ends[1].0.place, again);
        // SAFETY: Both contexts belong to the slot of the stick. The controller reads the input
        // context only during a command, and no command runs now.
        unsafe {
            core::ptr::write_bytes(place.in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                place.dev_ctx as *const u8,
                (place.in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let head = self.ctx_ptr(place.in_ctx, 0);
            head.write_volatile(drop_flags);
            head.add(1).write_volatile(add_flags);
            let slot = self.ctx_ptr(place.in_ctx, 1);
            let word = slot.read_volatile();
            slot.write_volatile(update_xhci_slot_ctx_entries(word, entries));
            for (((end, limits), ring), kind) in ends.into_iter().zip(rings).zip([6, 2]) {
                let context = self.ctx_ptr(place.in_ctx, usize::from(end.place) + 1);
                let [dw1, dw2, dw3, dw4] =
                    build_xhci_bulk_ep_context(kind, limits.packet, limits.burst, ring.here());
                context.add(1).write_volatile(dw1);
                context.add(2).write_volatile(dw2);
                context.add(3).write_volatile(dw3);
                context.add(4).write_volatile(dw4);
            }
        }
        fence(Ordering::SeqCst);
    }

    pub(in crate::xhci) fn bind_msc(
        &mut self,
        route: UsbRoute,
        place: Place,
        mut control: TrbRing,
        msc: FoundMsc,
    ) -> ProbeOutcome {
        let slot = place.slot;
        let setup = make_setup(0x01, 0x0B, 0, u16::from(msc.iface_num), 0);
        let _ = self.control_transfer(slot, &mut control, setup, None);
        let ends = [
            (
                Endpoint::new(msc.bulk_in_ep),
                Limits {
                    packet: msc.bulk_in_mps,
                    burst: msc.bulk_in_burst,
                },
            ),
            (
                Endpoint::new(msc.bulk_out_ep),
                Limits {
                    packet: msc.bulk_out_mps,
                    burst: msc.bulk_out_burst,
                },
            ),
        ];
        if ends.iter().any(|(end, _)| end.place < 2) {
            self.disable_slot(slot);
            return ProbeOutcome::NonHid;
        }
        let Some(memory) = self
            .stick_memory
            .pop()
            .map(Memory::empty)
            .or_else(Memory::new)
        else {
            self.disable_slot(slot);
            return ProbeOutcome::Retryable;
        };
        let line = Rc::new(Line {
            order: Cell::new(None),
            answer: Cell::new(None),
            buffer: memory.buffer,
            notes: Cell::new(0),
            slot,
        });
        let [in_ring, out_ring] = memory.rings.map(TrbRing::from_zeroed_page);
        self.describe_bulk(place, ends, [&in_ring, &out_ring], false);
        if self
            .send_command(
                place.in_ctx,
                TRB_TYPE_CONFIGURE_EP << 10 | u32::from(slot) << 24,
            )
            .is_none()
        {
            self.disable_slot(slot);
            return ProbeOutcome::Retryable;
        }
        kprintln!(
            "[xhci] Bound USB Mass Storage on {:02x}:{:02x}.{} port={} (slot={} speed={} mps={}/{} burst={}/{})",
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            format_port(route.root_port, route.route_string),
            slot,
            place.speed,
            msc.bulk_in_mps,
            msc.bulk_out_mps,
            msc.bulk_in_burst,
            msc.bulk_out_burst,
        );
        self.sticks.push(Stick {
            number: new_number(),
            port: route.root_port,
            route: route.route_string,
            place,
            control,
            input: in_ring,
            output: out_ring,
            interface: msc.iface_num,
            ends,
            line,
            tag: 0,
            waits: Waits::Nothing,
            asked: 0,
            looked: 0,
            state: State::Opens { tries: 0, next: 0 },
            work: None,
            queue: VecDeque::new(),
            stuck: false,
        });
        self.record_bound_slot(route, slot);
        ProbeOutcome::Bound(slot)
    }
}
