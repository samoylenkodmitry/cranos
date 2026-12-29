use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::kernel_bridge_winagent_net_hotpath::xhci_msc_capacity_mib;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    StickOpenRetry, XhciTransferMatch, decide_stick_open_retry, decode_xhci_command_event,
    decode_xhci_transfer_event,
};
use cranos_runtime::usb_hub::Position;
use cranos_runtime::usb_storage::{self, Endpoint, Fault, Link, PIECE, Shape, Trouble};

use crate::kprintln;
use crate::mem;

use super::super::trb::Trb;
use super::super::types::{RING_LEN, TrbRing, format_port};
use super::host::{
    Done, Limits, Line, NEXT_CARD, NEXT_TRY, Request, Side, State, TRIES, Waits, new_number,
};

pub(in crate::xhci) struct FoundMsc {
    pub iface_num: u8,
    pub bulk_in_ep: u8,
    pub bulk_in_mps: u16,
    pub bulk_in_burst: u8,
    pub bulk_out_ep: u8,
    pub bulk_out_mps: u16,
    pub bulk_out_burst: u8,
}

#[derive(Clone, Copy)]
pub(in crate::xhci) struct Place {
    pub slot: u8,
    pub speed: u32,
    pub dev_ctx: u64,
    pub in_ctx: u64,
}

pub(in crate::xhci) struct Stick {
    pub(super) number: usize,
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) place: Place,
    pub(super) control: TrbRing,
    pub(super) input: TrbRing,
    pub(super) output: TrbRing,
    pub(super) interface: u8,
    pub(super) ends: [(Endpoint, Limits); 2],
    pub(super) line: Rc<Line>,
    pub(super) tag: u32,
    pub(super) waits: Waits,
    pub(super) asked: u64,
    pub(super) looked: u64,
    pub(super) state: State,
    pub(super) work: Option<Pin<Box<dyn Future<Output = Done>>>>,
    pub(super) queue: VecDeque<Request>,
    pub(super) stuck: bool,
}

impl Stick {
    pub fn position(&self) -> Position {
        Position {
            root_port: self.port,
            route: self.route,
        }
    }

    pub fn slot(&self) -> u8 {
        self.place.slot
    }

    pub(super) fn shape(&self) -> Option<&Shape> {
        if let State::Open(shape) = &self.state {
            Some(shape)
        } else {
            None
        }
    }

    pub(super) fn prepare(&mut self, now: u64) -> bool {
        if self.work.is_some() {
            return true;
        }
        // The next work has other numbers than each late answer to this one.
        self.tag = self.tag.wrapping_add(1 << 20);
        let [(input, _), (output, _)] = self.ends;
        let mut link = Link::new(
            Side(Rc::clone(&self.line)),
            self.interface,
            input,
            output,
            self.tag,
        );
        self.work = match &self.state {
            State::Opens { next, .. } if now >= *next => Some(Box::pin(async move {
                Done::Opened(usb_storage::open(&mut link).await)
            })),
            State::Open(shape) => loop {
                let Some(Request {
                    offset,
                    len,
                    answer,
                }) = self.queue.pop_front()
                else {
                    break None;
                };
                if answer.has_reader() {
                    let read_shape = Shape {
                        name: String::new(),
                        sector: shape.sector,
                        sectors: shape.sectors,
                    };
                    break Some(Box::pin(async move {
                        let outcome = usb_storage::read(&mut link, &read_shape, offset, len).await;
                        Done::Read(answer, outcome)
                    }));
                }
            },
            _ => None,
        };
        self.work.is_some()
    }

    pub(super) fn finish(&mut self, done: Done, now: u64) {
        self.work = None;
        self.waits = Waits::Nothing;
        let State::Opens { tries, .. } = self.state else {
            if let Done::Read(answer, outcome) = done {
                self.stuck &= outcome.is_err();
                if outcome == Err(Fault::Changed) {
                    self.queue.clear();
                    self.number = new_number();
                    self.state = State::Opens {
                        tries: 0,
                        next: now,
                    };
                    kprintln!(
                        "[xhci] The USB disk on port {} has another card",
                        format_port(self.port, self.route)
                    );
                }
                answer.give(outcome);
            }
            return;
        };
        let Done::Opened(result) = done else { return };
        self.state = match result {
            Ok(mut shape) => {
                if shape.name.is_empty() {
                    shape.name = String::from("USB Storage");
                }
                kprintln!(
                    "[xhci] USB Mass Storage '{}' is usb{} on port {} ({} MiB, bs={}B)",
                    shape.name,
                    self.number,
                    format_port(self.port, self.route),
                    xhci_msc_capacity_mib(shape.sectors, shape.sector),
                    shape.sector,
                );
                State::Open(shape)
            }
            Err(fault) => {
                match decide_stick_open_retry(tries, TRIES, now, NEXT_CARD, NEXT_TRY, fault) {
                    StickOpenRetry::Retry { tries, next_ns } => State::Opens {
                        tries,
                        next: next_ns,
                    },
                    StickOpenRetry::GiveUp => {
                        kprintln!(
                            "[xhci] The USB disk on port {} does not open: {}",
                            format_port(self.port, self.route),
                            fault.text()
                        );
                        State::Failed
                    }
                }
            }
        };
    }

    pub(super) fn take_transfer(&mut self, event: &Trb) -> bool {
        let expected = match self.waits {
            Waits::Transfer {
                dci,
                first,
                last,
                len,
            } => Some((dci, first, last, len)),
            _ => None,
        };
        match decode_xhci_transfer_event(
            event.control,
            event.status,
            event.param,
            self.place.slot,
            expected,
        ) {
            XhciTransferMatch::OtherSlot => false,
            XhciTransferMatch::ConsumedNoAnswer => true,
            XhciTransferMatch::Completed(moved) => {
                self.line.answer.set(Some(Ok(moved)));
                self.waits = Waits::Nothing;
                true
            }
            XhciTransferMatch::Stalled(moved) => {
                self.line.answer.set(Some(Err(Trouble::Stall(moved))));
                self.waits = Waits::Nothing;
                true
            }
            XhciTransferMatch::ErrorCode(code) => {
                self.line.answer.set(Some(Err(Trouble::Code(code))));
                self.waits = Waits::Nothing;
                true
            }
        }
    }

    pub(super) fn take_command(&mut self, event: &Trb) -> bool {
        let Waits::Command(place) = self.waits else {
            return false;
        };
        let Some(result) = decode_xhci_command_event(event.status, event.param, place) else {
            return false;
        };
        self.line.answer.set(Some(result.map_err(Trouble::Code)));
        self.waits = Waits::Nothing;
        true
    }

    /// Returns the memory of a stick to the next one. The controller no longer uses it.
    pub fn into_memory(self) -> Memory {
        Memory {
            rings: [self.input.phys, self.output.phys],
            buffer: self.line.buffer,
        }
    }
}

pub(in crate::xhci) struct Memory {
    pub(super) rings: [u64; 2],
    pub(super) buffer: u64,
}

impl Memory {
    pub(super) fn new() -> Option<Self> {
        let ring = || mem::alloc_dma_zeroed(RING_LEN * 16, 4096);
        Some(Self {
            rings: [ring()?, ring()?],
            buffer: mem::alloc_dma_zeroed(PIECE, PIECE)?,
        })
    }

    pub(super) fn empty(self) -> Self {
        for (at, len) in [
            (self.rings[0], 4096),
            (self.rings[1], 4096),
            (self.buffer, PIECE),
        ] {
            // SAFETY: `new` allocated these ranges, and no controller uses them.
            unsafe { core::ptr::write_bytes(at as *mut u8, 0, len) };
        }
        self
    }
}
