//! USB sticks and disks. [`cranos_runtime::usb_storage`] knows the requests. This module carries
//! them out on the rings of a controller.
//!
//! The work on a stick is one future. It leaves an order for the controller, and a later turn of the
//! desktop core brings the answer. So a slow or broken stick does not stop the desktop.
use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::usb_hub::Position;
use cranos_runtime::xhci_init::PORTSC_CCS;

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::api::{XHCI_CONTROLLERS, poll_transfers_only};
use super::trb::Trb;
use super::types::*;
use crate::sync::SpinMutex;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::Cell;
use core::future::{Future, poll_fn};
use core::pin::Pin;
use core::sync::atomic::AtomicUsize;
use core::task::{Context, Poll, Waker};
use cranos_runtime::kernel_bridge_winagent_net_hotpath::xhci_msc_capacity_mib;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    StickOpenRetry, XhciTransferMatch, build_xhci_bulk_ep_context, build_xhci_bulk_input_flags,
    build_xhci_bulk_trb_control, build_xhci_ep_cmd_control, decide_stick_open_retry,
    decode_xhci_command_event, decode_xhci_transfer_event, update_xhci_slot_ctx_entries,
};
use cranos_runtime::usb_storage::{
    self, Endpoint, Fault, Host, Link, Order, PIECE, Shape, Trouble,
};

const MS: u64 = 1_000_000;
const PORT_LOOK: u64 = MS;
const AWAKE: u64 = 3 * MS;
const NEXT_TRY: u64 = 500 * MS;
const NEXT_CARD: u64 = 2_000 * MS;
const TRIES: u8 = 3;
const PATIENCE: u64 = 3_000 * MS;

static NUMBERS: AtomicUsize = AtomicUsize::new(0);

fn new_number() -> usize {
    NUMBERS.fetch_add(1, Ordering::Relaxed)
}

/// Metadata for an attached USB Mass Storage (Bulk-Only Transport) logical unit.
#[derive(Clone, Debug)]
pub struct UsbDiskInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub vendor_product: String,
    pub sector_size: usize,
    pub total_sectors: u64,
}

pub(super) struct FoundMsc {
    pub iface_num: u8,
    pub bulk_in_ep: u8,
    pub bulk_in_mps: u16,
    pub bulk_in_burst: u8,
    pub bulk_out_ep: u8,
    pub bulk_out_mps: u16,
    pub bulk_out_burst: u8,
}

#[derive(Clone, Copy)]
pub(super) struct Place {
    pub slot: u8,
    pub speed: u32,
    pub dev_ctx: u64,
    pub in_ctx: u64,
}

struct Line {
    order: Cell<Option<Order>>,
    answer: Cell<Option<Result<usize, Trouble>>>,
    buffer: u64,
    notes: Cell<u8>,
    slot: u8,
}

struct Side(Rc<Line>);

impl Host for Side {
    async fn ask(&self, order: Order, limit: u64) -> Result<usize, Trouble> {
        self.0.answer.set(None);
        self.0.order.set(Some(order));
        let end = cpu::now_nanos().saturating_add(limit);
        poll_fn(|_| match self.0.answer.take() {
            Some(answer) => Poll::Ready(answer),
            None if cpu::now_nanos() >= end => Poll::Ready(Err(Trouble::Late)),
            None => Poll::Pending,
        })
        .await
    }

    async fn pause(&self, ns: u64) {
        let end = cpu::now_nanos().saturating_add(ns);
        poll_fn(|_| {
            if cpu::now_nanos() < end {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await
    }

    fn put(&self, data: &[u8]) {
        let len = data.len().min(PIECE);
        // SAFETY: The buffer holds `PIECE` bytes. No transfer runs now.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.0.buffer as *mut u8, len) };
    }

    fn get(&self, len: usize) -> Vec<u8> {
        fence(Ordering::SeqCst);
        // SAFETY: The buffer holds `PIECE` bytes, and the transfer ended.
        unsafe { core::slice::from_raw_parts(self.0.buffer as *const u8, len.min(PIECE)) }.to_vec()
    }

    fn note(&self, order: Order, trouble: Trouble) {
        if self.0.notes.get() < 8 {
            self.0.notes.set(self.0.notes.get() + 1);
            kprintln!(
                "[xhci] USB disk slot={}: {order:?} failed: {trouble:?}",
                self.0.slot
            );
        }
    }
}

#[derive(Clone, Copy)]
struct Limits {
    packet: u16,
    burst: u8,
}

type Outcome = Result<Vec<u8>, Fault>;

/// The caller gets the outcome here. It can go away at any time.
pub struct Reply(Arc<SpinMutex<Option<Outcome>>>);

impl Reply {
    pub fn take(&self) -> Option<Outcome> {
        self.0.lock().take()
    }
}

struct Answer(Arc<SpinMutex<Option<Outcome>>>);

impl Answer {
    fn new() -> (Self, Reply) {
        let place = Arc::new(SpinMutex::new(None));
        (Self(Arc::clone(&place)), Reply(place))
    }

    fn give(&self, outcome: Outcome) {
        *self.0.lock() = Some(outcome);
    }

    fn has_reader(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        self.0.lock().get_or_insert(Err(Fault::Gone));
    }
}

struct Request {
    offset: u64,
    len: usize,
    answer: Answer,
}

enum Done {
    Opened(Result<Shape, Fault>),
    Read(Answer, Outcome),
}

enum Waits {
    Nothing,
    Transfer {
        dci: u8,
        first: u64,
        last: u64,
        len: usize,
    },
    Command(u64),
}

enum State {
    Opens { tries: u8, next: u64 },
    Open(Shape),
    Failed,
}

pub(super) struct Stick {
    number: usize,
    port: u8,
    route: u32,
    place: Place,
    control: TrbRing,
    input: TrbRing,
    output: TrbRing,
    interface: u8,
    ends: [(Endpoint, Limits); 2],
    line: Rc<Line>,
    tag: u32,
    waits: Waits,
    asked: u64,
    looked: u64,
    state: State,
    work: Option<Pin<Box<dyn Future<Output = Done>>>>,
    queue: VecDeque<Request>,
    stuck: bool,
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

    fn shape(&self) -> Option<&Shape> {
        if let State::Open(shape) = &self.state {
            Some(shape)
        } else {
            None
        }
    }

    fn prepare(&mut self, now: u64) -> bool {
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

    fn finish(&mut self, done: Done, now: u64) {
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

    fn take_transfer(&mut self, event: &Trb) -> bool {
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

    fn take_command(&mut self, event: &Trb) -> bool {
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

pub(super) struct Memory {
    rings: [u64; 2],
    buffer: u64,
}

impl Memory {
    fn new() -> Option<Self> {
        let ring = || mem::alloc_dma_zeroed(RING_LEN * 16, 4096);
        Some(Self {
            rings: [ring()?, ring()?],
            buffer: mem::alloc_dma_zeroed(PIECE, PIECE)?,
        })
    }

    fn empty(self) -> Self {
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

impl XhciController {
    pub(super) fn take_stick_transfer(&mut self, event: &Trb) -> bool {
        self.sticks
            .iter_mut()
            .any(|stick| stick.take_transfer(event))
    }

    pub(super) fn take_stick_command(&mut self, event: &Trb) {
        self.sticks
            .iter_mut()
            .any(|stick| stick.take_command(event));
    }

    pub(super) fn step_sticks(&mut self) {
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

    pub(super) fn bind_msc(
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

fn controllers() -> &'static mut Vec<XhciController> {
    // SAFETY: Only the desktop core calls the functions of this driver, and no caller keeps the
    // reference over another call.
    let ptr = &raw mut XHCI_CONTROLLERS;
    unsafe { &mut *ptr }
}

fn sticks() -> impl Iterator<Item = &'static mut Stick> {
    controllers()
        .iter_mut()
        .flat_map(|controller| controller.sticks.iter_mut())
}

/// The numbers of all USB disks of this session are below this one. [`disk_info`] knows which of
/// them are there.
pub fn disk_count() -> usize {
    NUMBERS.load(Ordering::Relaxed)
}

/// The numbers of the USB disks that are there now.
pub fn numbers() -> Vec<usize> {
    let cap: usize = controllers().iter().map(|c| c.sticks.len()).sum();
    let mut out = Vec::with_capacity(cap);
    for stick in sticks() {
        if stick.shape().is_some() {
            out.push(stick.number);
        }
    }
    out
}

/// The USB disks that are there now.
pub fn attached_count() -> usize {
    sticks().filter(|stick| stick.shape().is_some()).count()
}

/// Returns capacity and label metadata for the USB disk with this number.
pub fn disk_info(number: usize) -> Option<UsbDiskInfo> {
    controllers().iter().find_map(|controller| {
        let stick = controller
            .sticks
            .iter()
            .find(|stick| stick.number == number)?;
        let shape = stick.shape()?;
        Some(UsbDiskInfo {
            controller_pci: controller.pci_loc,
            port: stick.port,
            route: stick.route,
            vendor_product: shape.name.clone(),
            sector_size: shape.sector,
            total_sectors: shape.sectors,
        })
    })
}

/// A stick from the start of CranOS still opens.
pub fn is_opening() -> bool {
    sticks().any(|stick| {
        matches!(stick.state, State::Opens { .. }) && (stick.work.is_some() || stick.asked == 0)
    })
}

/// A stick got an order a short time ago. The desktop core does not sleep before the answer.
pub fn keeps_awake() -> bool {
    let now = cpu::now_nanos();
    sticks().any(|stick| {
        !matches!(stick.waits, Waits::Nothing) && now.saturating_sub(stick.asked) < AWAKE
    })
}

fn submit(number: usize, offset: u64, len: usize, first: bool) -> Reply {
    let (answer, reply) = Answer::new();
    let stick = sticks().find(|stick| stick.number == number && stick.shape().is_some());
    if let Some(stick) = stick.filter(|_| crate::core_tls::is_bsp()) {
        let request = Request {
            offset,
            len,
            answer,
        };
        if first {
            stick.queue.push_front(request);
        } else {
            stick.queue.push_back(request);
        }
    }
    reply
}

fn submit_checked(
    number: usize,
    offset: u64,
    len: usize,
    first: bool,
) -> Result<Reply, &'static str> {
    let stick = sticks().find(|stick| stick.number == number);
    if stick.as_ref().is_some_and(|s| s.stuck) {
        return Err("the USB disk does not answer");
    }
    let (answer, reply) = Answer::new();
    if let Some(stick) = stick
        && stick.shape().is_some()
        && crate::core_tls::is_bsp()
    {
        let request = Request {
            offset,
            len,
            answer,
        };
        if first {
            stick.queue.push_front(request);
        } else {
            stick.queue.push_back(request);
        }
    }
    Ok(reply)
}

/// Reads bytes in later turns of the desktop core.
pub fn read(number: usize, offset: u64, len: usize) -> Reply {
    submit(number, offset, len, false)
}

/// Reads bytes for a caller that cannot do other work. A stick that does not answer stops the
/// desktop core once for [`PATIENCE`].
pub fn read_bytes(number: usize, offset: u64, target: &mut [u8]) -> Result<(), &'static str> {
    const SLOW: &str = "the USB disk does not answer";
    let mut at = offset;
    for part in target.chunks_mut(PIECE) {
        let reply = submit_checked(number, at, part.len(), true)?;
        let end = cpu::now_nanos().saturating_add(PATIENCE);
        let data = loop {
            if let Some(outcome) = reply.take() {
                break outcome.map_err(Fault::text)?;
            }
            if cpu::now_nanos() >= end {
                if let Some(stick) = sticks().find(|stick| stick.number == number) {
                    stick.stuck = true;
                }
                return Err(SLOW);
            }
            poll_transfers_only();
            core::hint::spin_loop();
        };
        if data.len() != part.len() {
            return Err(Fault::Broken.text());
        }
        part.copy_from_slice(&data);
        at += part.len() as u64;
    }
    Ok(())
}

/// Streams arbitrary bytes of a USB disk into physical memory.
pub fn read_bytes_phys(
    number: usize,
    offset: u64,
    target: u64,
    len: usize,
) -> Result<(), &'static str> {
    let target = unsafe { core::slice::from_raw_parts_mut(target as *mut u8, len) };
    read_bytes(number, offset, target)
}
