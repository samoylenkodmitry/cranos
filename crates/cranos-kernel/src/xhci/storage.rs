//! USB sticks and disks. [`cranos_runtime::usb_storage`] knows the requests. This module carries
//! them out on the rings of a controller.
//!
//! The work on a stick is one future. It leaves an order for the controller, and a later turn of the
//! desktop core brings the answer. So a slow or broken stick does not stop the desktop.
use super::*;
use crate::sync::SpinMutex;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::Cell;
use core::future::{Future, poll_fn};
use core::pin::Pin;
use core::sync::atomic::AtomicUsize;
use core::task::{Context, Poll, Waker};
use cranos_runtime::usb_storage::{self, Endpoint, Fault, Host, Link, Order, PIECE, Shape, Trouble};

const MS: u64 = 1_000_000;
/// The driver looks at the port of a stick when an answer needs more time than this.
const PORT_LOOK: u64 = MS;
/// The desktop core stays awake for so long after an order. Most answers come in this time.
const AWAKE: u64 = 3 * MS;
/// A stick that does not open gets another try after this time.
const NEXT_TRY: u64 = 500 * MS;
/// A card reader without a card gets the question again after this time.
const NEXT_CARD: u64 = 2_000 * MS;
const TRIES: u8 = 3;
/// A caller that cannot do other work waits so long for the next bytes.
const PATIENCE: u64 = 3_000 * MS;

/// The next number of a disk. A number names one disk and never comes back, so a request to a disk
/// that is gone cannot reach the next disk at the same port.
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

/// The slot of the stick and the memory that the controller reads for it.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub slot: u8,
    pub speed: u32,
    pub dev_ctx: u64,
    pub in_ctx: u64,
}

/// The work on a stick and the driver exchange orders and answers here.
struct Line {
    order: Cell<Option<Order>>,
    answer: Cell<Option<Result<usize, Trouble>>>,
    /// The memory for all transfers. It starts at a multiple of its size.
    buffer: u64,
    notes: Cell<u8>,
    slot: u8,
}

/// The side of the work.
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
        poll_fn(|_| if cpu::now_nanos() < end { Poll::Pending } else { Poll::Ready(()) }).await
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
            kprintln!("[xhci] USB disk slot={}: {order:?} failed: {trouble:?}", self.0.slot);
        }
    }
}

/// What the endpoints of a stick can take.
#[derive(Clone, Copy)]
struct Limits {
    packet: u16,
    burst: u8,
}

/// The end of a request to a stick.
type Outcome = Result<Vec<u8>, Fault>;

/// The caller gets the outcome here. It can go away at any time.
pub struct Reply(Arc<SpinMutex<Option<Outcome>>>);

impl Reply {
    pub fn take(&self) -> Option<Outcome> {
        self.0.lock().take()
    }
}

/// The driver leaves the outcome here. A request that loses its stick gets [`Fault::Gone`].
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

/// What a caller wants from a stick.
enum Job {
    Read { offset: u64, len: usize },
    Write { offset: u64, data: Vec<u8> },
    Flush,
    /// Asks the stick whether it refuses changes. The answer has one byte then.
    AskLock,
    Stop,
}

impl Job {
    async fn run(self, link: &mut Link<Side>, shape: &Shape) -> Outcome {
        match self {
            Self::Read { offset, len } => return usb_storage::read(link, shape, offset, len).await,
            Self::Write { offset, data } => usb_storage::write(link, shape, offset, &data).await?,
            Self::Flush => usb_storage::flush(link).await?,
            Self::AskLock => return usb_storage::is_locked(link).await.map(|locked| vec![0; usize::from(locked)]),
            Self::Stop => usb_storage::stop(link).await?,
        }
        Ok(Vec::new())
    }

    /// A stick never does these jobs before a person changes something on it.
    const fn is_change(&self) -> bool {
        matches!(self, Self::Write { .. } | Self::Flush)
    }
}

struct Request {
    job: Job,
    answer: Answer,
}

enum Done {
    Opened(Result<Shape, Fault>),
    Worked(Answer, Outcome),
}

/// The event that ends the present order.
enum Waits {
    Nothing,
    /// The first and the last part of a transfer. Both can report an error.
    Transfer { dci: u8, first: u64, last: u64, len: usize },
    Command(u64),
}

enum State {
    /// The next try to open the stick starts at this time.
    Opens { tries: u8, next: u64 },
    Open(Shape),
    /// The stick did not open.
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
    /// The number of the last command.
    tag: u32,
    waits: Waits,
    /// The time of the last order and of the last look at the port.
    asked: u64,
    looked: u64,
    state: State,
    work: Option<Pin<Box<dyn Future<Output = Done>>>>,
    queue: VecDeque<Request>,
    /// A caller waited in vain. No other caller waits before the stick works again.
    stuck: bool,
    /// A person allowed changes on this stick.
    changes: bool,
}

impl Stick {
    pub fn is_at(&self, port: u8) -> bool {
        self.port == port
    }

    pub fn slot(&self) -> u8 {
        self.place.slot
    }

    fn shape(&self) -> Option<&Shape> {
        if let State::Open(shape) = &self.state { Some(shape) } else { None }
    }

    /// Starts the next work. Returns `false` when there is none.
    fn prepare(&mut self, now: u64) -> bool {
        if self.work.is_some() {
            return true;
        }
        // The next work has other numbers than each late answer to this one.
        self.tag = self.tag.wrapping_add(1 << 20);
        let [(input, _), (output, _)] = self.ends;
        let mut link = Link::new(Side(Rc::clone(&self.line)), self.interface, input, output, self.tag);
        self.work = match &self.state {
            State::Opens { next, .. } if now >= *next => {
                Some(Box::pin(async move { Done::Opened(usb_storage::open(&mut link).await) }))
            }
            State::Open(shape) => loop {
                let Some(Request { job, answer }) = self.queue.pop_front() else {
                    break None;
                };
                // Nobody waits for a read any more. A write goes on.
                if answer.has_reader() || job.is_change() {
                    let shape = shape.clone();
                    break Some(Box::pin(async move {
                        let outcome = job.run(&mut link, &shape).await;
                        Done::Worked(answer, outcome)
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
            if let Done::Worked(answer, outcome) = done {
                self.stuck &= outcome.is_err();
                if outcome == Err(Fault::Changed) {
                    self.queue.clear();
                    self.number = new_number();
                    self.changes = false;
                    self.state = State::Opens { tries: 0, next: now };
                    kprintln!("[xhci] The USB disk on port {} has another card", format_port(self.port, self.route));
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
                    shape.sectors.saturating_mul(shape.sector as u64) >> 20,
                    shape.sector,
                );
                State::Open(shape)
            }
            Err(Fault::Changed) => State::Opens { tries: 0, next: now + NEXT_CARD },
            Err(_) if tries + 1 < TRIES => State::Opens { tries: tries + 1, next: now + NEXT_TRY },
            Err(fault) => {
                kprintln!("[xhci] The USB disk on port {} does not open: {}", format_port(self.port, self.route), fault.text());
                State::Failed
            }
        };
    }

    /// Takes the event when it belongs to this stick.
    fn take_transfer(&mut self, event: &Trb) -> bool {
        let slot = (event.control >> 24) as u8;
        let from = (event.control >> 16) as u8 & 0x1F;
        if slot != self.place.slot {
            return false;
        }
        if let Waits::Transfer { dci, first, last, len } = self.waits
            && dci == from
            && (event.param == first || event.param == last)
        {
            let moved = len.saturating_sub((event.status & 0xFF_FFFF) as usize);
            self.line.answer.set(Some(match event.status >> 24 {
                1 | 13 if event.param != last => return true,
                1 | 13 => Ok(moved),
                6 => Err(Trouble::Stall(moved)),
                code => Err(Trouble::Code(code)),
            }));
            self.waits = Waits::Nothing;
        }
        true
    }

    fn take_command(&mut self, event: &Trb) -> bool {
        if !matches!(self.waits, Waits::Command(place) if place == event.param) {
            return false;
        }
        let code = event.status >> 24;
        self.line.answer.set(Some(if code == 1 { Ok(0) } else { Err(Trouble::Code(code)) }));
        self.waits = Waits::Nothing;
        true
    }

    /// Returns the memory of a stick to the next one. The controller no longer uses it.
    pub fn into_memory(self) -> Memory {
        Memory { rings: [self.input.phys, self.output.phys], buffer: self.line.buffer }
    }
}

/// The memory of a stick that is gone.
pub(super) struct Memory {
    rings: [u64; 2],
    buffer: u64,
}

impl Memory {
    fn new() -> Option<Self> {
        let ring = || mem::alloc_dma_zeroed(RING_LEN * 16, 4096);
        Some(Self { rings: [ring()?, ring()?], buffer: mem::alloc_dma_zeroed(PIECE, PIECE)? })
    }

    fn empty(self) -> Self {
        for (at, len) in [(self.rings[0], 4096), (self.rings[1], 4096), (self.buffer, PIECE)] {
            // SAFETY: `new` allocated these ranges, and no controller uses them.
            unsafe { core::ptr::write_bytes(at as *mut u8, 0, len) };
        }
        self
    }
}

impl XhciController {
    /// Gives an event of a transfer to the stick that waits for it.
    pub(super) fn take_stick_transfer(&mut self, event: &Trb) -> bool {
        self.sticks.iter_mut().any(|stick| stick.take_transfer(event))
    }

    pub(super) fn take_stick_command(&mut self, event: &Trb) {
        self.sticks.iter_mut().any(|stick| stick.take_command(event));
    }

    /// Advances the work on each stick. No call waits for a stick.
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
        if !matches!(stick.waits, Waits::Nothing) && now.saturating_sub(stick.asked.max(stick.looked)) >= PORT_LOOK {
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
                let (ring, end, flags) = if input {
                    (&mut stick.input, stick.ends[0].0, 1 << 5 | 1 << 2)
                } else {
                    (&mut stick.output, stick.ends[1].0, 1 << 5)
                };
                let part = ring.push(stick.line.buffer, len as u32, TRB_TYPE_NORMAL << 10 | flags);
                self.ring_doorbell(slot, u32::from(end.place));
                Waits::Transfer { dci: end.place, first: part, last: part, len }
            }
            Order::Control(setup) => {
                let first = stick.control.push(setup, 8, TRB_TYPE_SETUP << 10 | 1 << 6);
                let last = stick.control.push(0, 0, TRB_TYPE_STATUS << 10 | 1 << 16 | 1 << 5);
                self.ring_doorbell(slot, 1);
                Waits::Transfer { dci: 1, first, last, len: 0 }
            }
            Order::Stop(place) => self.start_command(0, TRB_TYPE_STOP_EP << 10 | u32::from(place) << 16 | owner),
            Order::Unhalt(place) => self.start_command(0, TRB_TYPE_RESET_EP << 10 | u32::from(place) << 16 | owner),
            Order::Rewind(place) => {
                let ring = if place == 1 {
                    &stick.control
                } else if place == stick.ends[0].0.place {
                    &stick.input
                } else {
                    &stick.output
                };
                self.start_command(ring.here(), TRB_TYPE_SET_TR_DEQ << 10 | u32::from(place) << 16 | owner)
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

    /// Writes the input context for both bulk endpoints. `again`: the controller first drops the
    /// present state of the endpoints.
    fn describe_bulk(&self, place: Place, ends: [(Endpoint, Limits); 2], rings: [&TrbRing; 2], again: bool) {
        let flags = ends.iter().fold(0, |flags, (end, _)| flags | 1 << end.place);
        let entries = u32::from(ends[0].0.place.max(ends[1].0.place));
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
            head.write_volatile(if again { flags } else { 0 });
            head.add(1).write_volatile(flags | 1);
            let slot = self.ctx_ptr(place.in_ctx, 1);
            let word = slot.read_volatile();
            slot.write_volatile(word & !(0x1F << 27) | (word >> 27).max(entries) << 27);
            for (((end, limits), ring), kind) in ends.into_iter().zip(rings).zip([6, 2]) {
                let context = self.ctx_ptr(place.in_ctx, usize::from(end.place) + 1);
                let (packet, burst) = (u32::from(limits.packet), u32::from(limits.burst));
                let here = ring.here();
                context.add(1).write_volatile(3 << 1 | kind << 3 | burst << 8 | packet << 16);
                context.add(2).write_volatile(here as u32);
                context.add(3).write_volatile((here >> 32) as u32);
                context.add(4).write_volatile(3072);
            }
        }
        fence(Ordering::SeqCst);
    }

    /// Prepares the endpoints of a new stick. The stick opens in later turns.
    pub(super) fn bind_msc(&mut self, route: UsbRoute, place: Place, mut control: TrbRing, msc: FoundMsc) -> ProbeOutcome {
        let slot = place.slot;
        let setup = make_setup(0x01, 0x0B, 0, u16::from(msc.iface_num), 0);
        let _ = self.control_transfer(slot, &mut control, setup, None);
        let ends = [
            (Endpoint::new(msc.bulk_in_ep), Limits { packet: msc.bulk_in_mps, burst: msc.bulk_in_burst }),
            (Endpoint::new(msc.bulk_out_ep), Limits { packet: msc.bulk_out_mps, burst: msc.bulk_out_burst }),
        ];
        if ends.iter().any(|(end, _)| end.place < 2) {
            self.disable_slot(slot);
            return ProbeOutcome::NonHid;
        }
        let Some(memory) = self.stick_memory.pop().map(Memory::empty).or_else(Memory::new) else {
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
        if self.send_command(place.in_ctx, TRB_TYPE_CONFIGURE_EP << 10 | u32::from(slot) << 24).is_none() {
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
            changes: false,
        });
        self.record_bound_slot(route, slot);
        ProbeOutcome::Bound(slot)
    }
}

fn controllers() -> &'static mut Vec<XhciController> {
    // SAFETY: Only the desktop core calls the functions of this driver, and no caller keeps the
    // reference over another call.
    unsafe { &mut *(&raw mut XHCI_CONTROLLERS) }
}

fn sticks() -> impl Iterator<Item = &'static mut Stick> {
    controllers().iter_mut().flat_map(|controller| controller.sticks.iter_mut())
}

/// The numbers of all USB disks of this session are below this one. [`disk_info`] knows which of
/// them are there.
pub fn disk_count() -> usize {
    NUMBERS.load(Ordering::Relaxed)
}

/// The numbers of the USB disks that are there now.
pub fn numbers() -> Vec<usize> {
    sticks().filter(|stick| stick.shape().is_some()).map(|stick| stick.number).collect()
}

/// The USB disks that are there now.
pub fn attached_count() -> usize {
    sticks().filter(|stick| stick.shape().is_some()).count()
}

/// Returns capacity and label metadata for the USB disk with this number.
pub fn disk_info(number: usize) -> Option<UsbDiskInfo> {
    controllers().iter().find_map(|controller| {
        let stick = controller.sticks.iter().find(|stick| stick.number == number)?;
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
    sticks().any(|stick| matches!(stick.state, State::Opens { .. }) && (stick.work.is_some() || stick.asked == 0))
}

/// A stick got an order a short time ago. The desktop core does not sleep before the answer.
pub fn keeps_awake() -> bool {
    let now = cpu::now_nanos();
    sticks().any(|stick| !matches!(stick.waits, Waits::Nothing) && now.saturating_sub(stick.asked) < AWAKE)
}

/// Gives a stick a job for later turns of the desktop core.
fn submit(number: usize, job: Job, first: bool) -> Reply {
    let (answer, reply) = Answer::new();
    let stick = sticks().find(|stick| stick.number == number && stick.shape().is_some());
    if let Some(stick) = stick.filter(|_| crate::core_tls::is_bsp()) {
        if job.is_change() && !stick.changes {
            answer.give(Err(Fault::Locked));
        } else if first {
            stick.queue.push_front(Request { job, answer });
        } else {
            stick.queue.push_back(Request { job, answer });
        }
    }
    reply
}

/// Reads bytes in later turns of the desktop core.
pub fn read(number: usize, offset: u64, len: usize) -> Reply {
    submit(number, Job::Read { offset, len }, false)
}

/// Lets the next requests change a stick. Only the first change by a person calls this.
pub fn allow_changes(number: usize) {
    for stick in sticks().filter(|stick| stick.number == number) {
        stick.changes = true;
    }
}

/// Returns true when a person changed something on this stick or started to.
pub fn may_change(number: usize) -> bool {
    sticks().any(|stick| stick.number == number && stick.changes)
}

/// Writes whole sectors. They are safe after a [`flush`].
pub fn write(number: usize, offset: u64, data: Vec<u8>) -> Reply {
    submit(number, Job::Write { offset, data }, false)
}

pub fn flush(number: usize) -> Reply {
    submit(number, Job::Flush, false)
}

/// The answer has one byte when the stick refuses changes.
pub fn ask_lock(number: usize) -> Reply {
    submit(number, Job::AskLock, false)
}

/// Stops a disk that turns.
pub fn stop(number: usize) -> Reply {
    submit(number, Job::Stop, false)
}

/// Reads bytes for a caller that cannot do other work. A stick that does not answer stops the
/// desktop core once for [`PATIENCE`].
pub fn read_bytes(number: usize, offset: u64, target: &mut [u8]) -> Result<(), &'static str> {
    const SLOW: &str = "the USB disk does not answer";
    let mut at = offset;
    for part in target.chunks_mut(PIECE) {
        if sticks().any(|stick| stick.number == number && stick.stuck) {
            return Err(SLOW);
        }
        let reply = submit(number, Job::Read { offset: at, len: part.len() }, true);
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
pub fn read_bytes_phys(number: usize, offset: u64, target: u64, len: usize) -> Result<(), &'static str> {
    let target = unsafe { core::slice::from_raw_parts_mut(target as *mut u8, len) };
    read_bytes(number, offset, target)
}
