#![allow(dead_code)] // The kernel uses the rest.
extern crate alloc;

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use cranos_runtime::ap_service::{ApBlkMailbox, ReplyWait};
use cranos_runtime::start_record::{StartRecord, Step};
use cranos_runtime::virtio_blk::SHORT_WAIT;

#[path = "../../cranos-kernel/src/blk_channel.rs"]
mod blk_channel;
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;

use blk_channel::{ApBlkChannel, Request};

const SECTOR: usize = 512;
const MIB: usize = 1 << 20;

mod smp {
    pub fn wake_bsp() {}
}

mod cpu {
    use std::cell::Cell;
    thread_local! { static NOW: Cell<u64> = const { Cell::new(0) }; }
    pub fn now_nanos() -> u64 {
        NOW.get()
    }
    pub fn pass(time: u64) {
        NOW.set(NOW.get() + time);
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Event {
    Start(&'static str),
    End(&'static str),
}
use Event::{End, Start};

#[derive(Default)]
struct Drive {
    data: Vec<u8>,
    events: Vec<Event>,
    held: bool,
    errors: VecDeque<bool>,
}

mod nvme {
    use super::*;

    pub const RECOVERY_WAIT: u64 = 1;

    pub struct Work<T>(pub Option<T>);

    impl<T> Work<T> {
        pub fn poll(&mut self) -> Option<T> {
            self.0.take()
        }
    }

    pub struct Job {
        pub drive: Arc<Mutex<Drive>>,
        pub request: Request,
    }

    impl Job {
        pub fn poll(&mut self) -> Option<((), Result<Vec<u8>, &'static str>)> {
            let mut drive = self.drive.lock().unwrap();
            if drive.held {
                return None;
            }
            drive.events.push(End(name(&self.request)));
            if drive.errors.pop_front().unwrap_or(false) {
                return Some(((), Err("no answer")));
            }
            let mut data = Vec::new();
            match &self.request {
                Request::Read(at, len) => data.extend(&drive.data[*at as usize..][..*len]),
                Request::Write(at, src) => {
                    drive.data[*at as usize..][..src.len()].copy_from_slice(src)
                }
                Request::Flush => {}
            }
            Some(((), Ok(data)))
        }
    }
}

fn name(request: &Request) -> &'static str {
    match request {
        Request::Read(..) => "read",
        Request::Write(..) => "write",
        Request::Flush => "flush",
    }
}

mod guest_volume {
    use super::*;

    pub struct Volume {
        pub len: u64,
        pub drive: Arc<Mutex<Drive>>,
        pub lost: bool,
        pub changes: bool,
    }

    impl Volume {
        pub fn start(&mut self, request: Request) -> Option<nvme::Job> {
            self.changes = !matches!(request, Request::Read(..));
            if self.changes && self.lost {
                return None;
            }
            self.drive
                .lock()
                .unwrap()
                .events
                .push(Start(name(&request)));
            Some(nvme::Job {
                drive: self.drive.clone(),
                request,
            })
        }
        pub fn finish(&mut self, _: (), ok: bool) {
            self.lost |= self.changes && !ok;
        }
        pub fn failed(&self) -> bool {
            self.lost
        }
        pub fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            unreachable!("the guest CPU has no disk")
        }
        pub fn write(&mut self, _: u64, _: &[u8]) -> bool {
            unreachable!("the guest CPU has no disk")
        }
        pub fn flush(&mut self) -> bool {
            unreachable!("the guest CPU has no disk")
        }
    }
}

mod builder_volumes {
    pub struct BuilderScratchDisk;

    impl BuilderScratchDisk {
        pub fn byte_len(&self) -> u64 {
            0
        }
        pub fn failed(&self) -> bool {
            false
        }
        pub fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        pub fn write(&mut self, _: u64, _: &[u8]) -> bool {
            false
        }
        pub fn flush(&mut self) -> bool {
            true
        }
    }
}

/// The parts of an image that are in the memory.
mod start_reads {
    use super::*;
    pub use cranos_runtime::start_reads::Bytes;
    use cranos_runtime::start_reads::{Ahead, Answer, Reads};

    pub struct StartReads(Mutex<Ahead>);

    impl StartReads {
        pub fn of(image: &[u8], parts: &[(u64, usize)]) -> Arc<Self> {
            let mut list = Reads::default();
            parts.iter().for_each(|&(at, len)| list.add(at, len));
            let mut ahead = Ahead::new(&list, image.len() as u64);
            while let Some((at, len)) = ahead.next() {
                ahead.came(at, Some(image[at as usize..][..len].to_vec()));
            }
            Arc::new(Self(Mutex::new(ahead)))
        }
        pub fn look(&self, at: u64, len: usize) -> Option<Bytes> {
            match self.0.lock().unwrap().read(at, len) {
                Answer::Data(data) => Some(data),
                _ => None,
            }
        }
    }
}

#[path = "."]
mod svm_mmio {
    use super::*;
    use cranos_runtime::guest_mem::GuestMemTable;
    use cranos_runtime::vm_snapshot::VirtioDevSnapshot;

    #[path = "../../cranos-kernel/src/svm_mmio/blk/mod.rs"]
    mod blk;
    #[path = "../../cranos-kernel/src/svm_mmio/device.rs"]
    mod device;
    pub use blk::BlkBacking;
    use blk::{BlkDevice, Counters};

    pub struct GuestDiskFile(pub std::borrow::Cow<'static, [u8]>, pub bool);
    impl GuestDiskFile {
        pub fn new(bytes: Vec<u8>, recovering: bool) -> Self {
            Self(std::borrow::Cow::Owned(bytes), recovering)
        }
        pub fn borrowed(bytes: &'static [u8], recovering: bool) -> Self {
            Self(std::borrow::Cow::Borrowed(bytes), recovering)
        }
        pub fn size(&self) -> u64 {
            self.0.len() as u64
        }
        pub fn is_recovering(&self) -> bool {
            self.1
        }
        pub fn read_later(&self, at: u64, len: usize) -> nvme::Work<Result<start_reads::Bytes, &'static str>> {
            let rest = self.0.get(at as usize..).unwrap_or(&[]);
            let data = rest[..len.min(rest.len())].to_vec();
            nvme::Work(Some(if self.1 {
                Err("the controller is in recovery")
            } else {
                Ok(data.into())
            }))
        }
        pub fn read_at(&mut self, at: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
            let data = self.read_later(at, dst.len()).poll().unwrap()?.slices().collect::<Vec<_>>().concat();
            dst[..data.len()].copy_from_slice(&data);
            Ok(data.len())
        }
    }

    const TABLE: u64 = 0x1000;
    const AVAILABLE: u64 = 0x2000;
    const USED: u64 = 0x3000;
    const HEADERS: u64 = 0x4000;
    const STATUS: u64 = 0x5000;
    pub const DATA: u64 = 0x10_0000;

    const WAIT_RAM_BYTES: usize = DATA as usize + 16384;
    const WAIT_RAM_WORDS: usize = WAIT_RAM_BYTES.div_ceil(8);
    const WAIT_LOW_CLEAR_WORDS: usize = 0x6000 / 8;

    thread_local! {
        static WAIT_RAM_POOL: RefCell<Vec<Box<[u64]>>> = const { RefCell::new(Vec::new()) };
    }

    struct GuestRam {
        buf: Box<[u64]>,
        pooled: bool,
    }

    impl Drop for GuestRam {
        fn drop(&mut self) {
            if self.pooled && self.buf.len() == WAIT_RAM_WORDS {
                let mut buf = std::mem::take(&mut self.buf);
                buf[..WAIT_LOW_CLEAR_WORDS].fill(0);
                buf[DATA as usize / 8..].fill(0);
                let _ = WAIT_RAM_POOL.try_with(|pool| pool.borrow_mut().push(buf));
            }
        }
    }

    pub struct Guest<'a> {
        device: BlkDevice<'a>,
        counters: Counters,
        mem: GuestMemTable,
        ram: GuestRam,
        sent: u16,
        queue: u16,
        /// Gives the guest memory for a write of the device.
        pub place: Box<dyn FnMut(u64, usize) -> bool>,
    }

    impl<'a> Guest<'a> {
        pub fn new(backing: BlkBacking<'a>) -> Self {
            Self::with_queue(backing, u16::MAX)
        }

        pub fn with_queue(backing: BlkBacking<'a>, queue: u16) -> Self {
            Self::with_ram(backing, queue, 16 * MIB)
        }

        pub fn for_wait(channel: &'a ApBlkChannel) -> Self {
            let len = WAIT_IMAGE.len();
            debug_assert_eq!(DATA as usize + len, WAIT_RAM_BYTES);
            let buf = WAIT_RAM_POOL
                .with(|pool| pool.borrow_mut().pop())
                .unwrap_or_else(|| vec![0; WAIT_RAM_WORDS].into());
            Self::from_ram(
                proxy(channel, len),
                u16::MAX,
                GuestRam { buf, pooled: true },
            )
        }

        fn with_ram(backing: BlkBacking<'a>, queue: u16, bytes: usize) -> Self {
            let buf: Box<[u64]> = vec![0; bytes.div_ceil(8)].into();
            Self::from_ram(backing, queue, GuestRam { buf, pooled: false })
        }

        fn from_ram(backing: BlkBacking<'a>, queue: u16, mut ram: GuestRam) -> Self {
            let mut guest = Self {
                device: BlkDevice::new(backing, "disk"),
                counters: Counters::default(),
                mem: GuestMemTable::linear(ram.buf.as_mut_ptr() as u64, ram.buf.len() * 8),
                ram,
                sent: 0,
                queue,
                place: Box::new(|_, _| true),
            };
            guest.queue = queue.min(guest.read32(0x034) as u16);
            guest.open_queue();
            guest
        }

        pub fn write32(&mut self, off: u32, val: u32) {
            self.device
                .write32(off, val, &self.mem, &mut self.place, &mut self.counters);
        }

        pub fn open_queue(&mut self) {
            self.write32(0x070, 0);
            for ring in [AVAILABLE, USED] {
                unsafe { assert!(self.mem.write_u32(ring, 0)) };
            }
            self.sent = 0;
            for (off, val) in [
                (0x038, self.queue as u32),
                (0x080, TABLE as u32),
                (0x090, AVAILABLE as u32),
                (0x0A0, USED as u32),
                (0x044, 1),
                (0x070, 15),
            ] {
                self.write32(off, val);
            }
        }

        pub fn read32(&self, off: u32) -> u32 {
            self.device.read32(off)
        }

        pub fn put(&mut self, kind: u32, sector: u64, at: u64, len: usize) -> u16 {
            let head = self.sent % (self.queue / 4) * 4;
            self.put_parts(head, kind, sector, &[(at, len)][..usize::from(len > 0)])
        }

        pub fn put_parts(
            &mut self,
            head: u16,
            kind: u32,
            sector: u64,
            data: &[(u64, usize)],
        ) -> u16 {
            let (number, writable) = (self.sent, if kind == 1 { 0 } else { 2 });
            let header = HEADERS + number as u64 * 16;
            unsafe {
                assert!(self.mem.write_u32(header, kind) && self.mem.write_u64(header + 8, sector));
                assert!(self.mem.write_u8(STATUS + number as u64, 0xFF));
                let mut parts = vec![(header, 16, 0)];
                parts.extend(
                    data.iter()
                        .map(|&(at, len)| (DATA + at, len as u32, writable)),
                );
                parts.push((STATUS + number as u64, 1, 2));
                for (i, (addr, len, flags)) in parts.iter().enumerate() {
                    let entry = TABLE + (head as u64 + i as u64) * 16;
                    let more = u16::from(i + 1 < parts.len());
                    assert!(
                        self.mem.write_u64(entry, *addr) && self.mem.write_u32(entry + 8, *len)
                    );
                    assert!(self.mem.write_u16(entry + 12, flags | more));
                    assert!(self.mem.write_u16(entry + 14, head + i as u16 + 1));
                }
                let slot = AVAILABLE + 4 + (number % self.queue) as u64 * 2;
                assert!(self.mem.write_u16(slot, head));
                self.sent += 1;
                assert!(self.mem.write_u16(AVAILABLE + 2, self.sent));
            }
            number
        }

        pub fn notify(&mut self) {
            self.write32(0x050, 0);
        }

        pub fn record(&mut self, start: &Arc<StartRecord>) {
            self.device.record = Some(start.clone());
        }

        pub fn pump(&mut self, start: bool) -> bool {
            unsafe {
                self.device
                    .pump(start, &self.mem, &mut self.place, &mut self.counters)
            };
            self.device.is_idle()
        }

        pub fn status(&self, number: u16) -> u8 {
            unsafe { self.mem.read_u8(STATUS + number as u64).unwrap() }
        }

        pub fn answers(&self) -> u16 {
            unsafe { self.mem.read_u16(USED + 2).unwrap() }
        }

        pub fn answer(&self, index: u16) -> (u32, u32) {
            let slot = USED + 4 + index as u64 * 8;
            unsafe {
                (
                    self.mem.read_u32(slot).unwrap(),
                    self.mem.read_u32(slot + 4).unwrap(),
                )
            }
        }

        pub fn data(&self, at: u64, len: usize) -> Vec<u8> {
            let mut data = vec![0; len];
            unsafe { assert!(self.mem.read_bytes(DATA + at, &mut data)) };
            data
        }

        pub fn set_data(&mut self, at: u64, data: &[u8]) {
            unsafe { assert!(self.mem.write_bytes(DATA + at, data)) };
        }

        pub fn is_fast(&self) -> bool {
            self.device.fast_reply().is_some()
        }

        pub fn irq(&self) -> bool {
            self.device.irq_pending()
        }

        pub fn counters(&self) -> (u32, u32, u32) {
            (
                self.counters.reads,
                self.counters.writes,
                self.counters.rejected,
            )
        }

        pub fn snapshot(&self) -> (VirtioDevSnapshot, Box<[u64]>, u16) {
            (self.device.dev.snapshot(0), self.ram.buf.clone(), self.sent)
        }

        pub fn restore(&mut self, state: &VirtioDevSnapshot, ram: &[u64], sent: u16) {
            self.ram.buf.copy_from_slice(ram);
            self.mem =
                GuestMemTable::linear(self.ram.buf.as_mut_ptr() as u64, self.ram.buf.len() * 8);
            self.device.restore(state);
            self.sent = sent;
        }
    }
}

use guest_volume::Volume;
use start_reads::StartReads;
use svm_mmio::{BlkBacking, Guest, GuestDiskFile};

const READ: u32 = 0;
const WRITE: u32 = 1;
const FLUSH: u32 = 4;
const GET_ID: u32 = 8;

fn drive(len: usize) -> Arc<Mutex<Drive>> {
    let data = (0..len).map(|i| (i / SECTOR + i) as u8).collect();
    Arc::new(Mutex::new(Drive {
        data,
        ..Drive::default()
    }))
}

fn volume(drive: &Arc<Mutex<Drive>>) -> Volume {
    let len = drive.lock().unwrap().data.len() as u64;
    Volume {
        len,
        drive: drive.clone(),
        lost: false,
        changes: false,
    }
}

fn proxy(channel: &ApBlkChannel, len: usize) -> BlkBacking<'_> {
    BlkBacking::ApVolumeProxy {
        len: len as u64,
        channel,
    }
}

fn work(channel: &ApBlkChannel, volume: &mut Volume, guest: &mut Guest) {
    while channel.service_volume_once(volume) {
        guest.pump(true);
    }
}

#[test]
fn the_guest_cpu_continues_while_its_request_runs() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    drive.lock().unwrap().held = true;
    let first = guest.put(READ, 3, 0, 4096);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    // The second notification comes during the first request.
    let second = guest.put(READ, 9, 8192, 512);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    assert_eq!((guest.answers(), guest.irq()), (0, false));
    assert_eq!((guest.status(first), guest.status(second)), (0xFF, 0xFF));

    drive.lock().unwrap().held = false;
    work(&channel, &mut volume, &mut guest);
    assert_eq!((guest.answers(), guest.irq()), (2, true));
    assert_eq!((guest.status(first), guest.status(second)), (0, 0));
    assert_eq!((guest.answer(0), guest.answer(1)), ((0, 4097), (4, 513)));
    let drive = drive.lock().unwrap();
    assert_eq!(guest.data(0, 4096), drive.data[3 * SECTOR..][..4096]);
    assert_eq!(guest.data(8192, 512), drive.data[9 * SECTOR..][..512]);
    assert_eq!(
        drive.events,
        [Start("read"), End("read"), Start("read"), End("read")]
    );
    assert_eq!(guest.counters(), (2, 0, 0));
    assert!(!channel.has_pending() && !channel.has_reply());
}

#[test]
fn a_flush_starts_after_the_end_of_each_earlier_write() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    guest.set_data(0, &[7; 1024]);
    for (kind, sector, len) in [
        (WRITE, 1, 512),
        (WRITE, 2, 1024),
        (FLUSH, 0, 0),
        (WRITE, 5, 512),
    ] {
        guest.put(kind, sector, 0, len);
    }
    guest.notify();
    // The guest changes its memory. The disk still gets the first contents of the running write.
    guest.set_data(0, &[8; 512]);
    work(&channel, &mut volume, &mut guest);
    assert_eq!(guest.answers(), 4);
    let drive = drive.lock().unwrap();
    let write = [Start("write"), End("write")];
    let flush = [Start("flush"), End("flush")];
    assert_eq!(
        drive.events,
        [write.clone(), write.clone(), flush, write].concat()
    );
    assert_eq!(drive.data[SECTOR..][..512], [7; 512]);
}

#[test]
fn a_long_request_moves_in_steps() {
    let len = 5 * MIB / 2;
    let (channel, drive) = (ApBlkChannel::new(), drive(4 * MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, 4 * MIB));
    let read = guest.put(READ, 1, 0, len);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    assert_eq!(
        (guest.answers(), guest.status(read), guest.answer(0)),
        (1, 0, (0, len as u32 + 1))
    );
    assert_eq!(
        guest.data(0, len),
        drive.lock().unwrap().data[SECTOR..][..len]
    );
    assert_eq!(drive.lock().unwrap().events.len(), 6);

    // An error in the second step ends the request.
    drive.lock().unwrap().errors = [false, true].into();
    let read = guest.put(READ, 1, 0, len);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    assert_eq!(
        (guest.answers(), guest.status(read), guest.answer(1)),
        (2, 1, (4, 1))
    );
    assert_eq!(drive.lock().unwrap().events.len(), 10);
}

#[test]
fn a_device_reset_drops_the_answer_but_not_a_lost_write() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    drive.lock().unwrap().held = true;
    drive.lock().unwrap().errors = [true].into();
    guest.put(WRITE, 0, 0, 512);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    guest.open_queue();
    // The new queue has other requests. The old one still runs.
    let read = guest.put(READ, 4, 0, 512);
    let flush = guest.put(FLUSH, 0, 0, 0);
    guest.notify();
    assert_eq!((guest.answers(), guest.status(read)), (0, 0xFF));

    drive.lock().unwrap().held = false;
    work(&channel, &mut volume, &mut guest);
    assert_eq!(guest.answers(), 2, "the old request got an answer");
    assert_eq!((guest.status(read), guest.status(flush)), (0, 1));
    assert_eq!(
        guest.data(0, 512),
        drive.lock().unwrap().data[4 * SECTOR..][..512]
    );
    assert!(channel.failed());
}

#[test]
fn a_queue_without_entries_gets_no_answer() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    guest.put(READ, 0, 0, 512);
    guest.notify();
    guest.write32(0x038, 0);
    work(&channel, &mut volume, &mut guest);
    assert!(guest.pump(true));
    assert_eq!(guest.answers(), 0);
}

#[test]
fn a_snapshot_holds_no_running_request() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    let first = guest.put(READ, 1, 0, 512);
    let second = guest.put(READ, 2, 4096, 512);
    guest.notify();
    assert!(!guest.pump(false));
    assert!(channel.service_volume_once(&mut volume));
    assert!(guest.pump(false));
    assert_eq!((guest.status(first), guest.status(second)), (0, 0xFF));
    assert!(!channel.has_pending(), "the second request started");

    // The first guest continues after the snapshot. A copy starts from the snapshot.
    let (state, ram, sent) = guest.snapshot();
    let other = ApBlkChannel::new();
    let mut copy = Guest::new(proxy(&other, MIB));
    copy.restore(&state, &ram, sent);
    for (channel, guest) in [(&channel, &mut guest), (&other, &mut copy)] {
        guest.pump(true);
        work(channel, &mut volume, guest);
        assert_eq!((guest.answers(), guest.status(second)), (2, 0));
        assert_eq!(
            guest.data(4096, 512),
            drive.lock().unwrap().data[2 * SECTOR..][..512]
        );
    }
}

#[test]
fn a_snapshot_waits_for_a_read_of_the_image_during_a_recovery() {
    let mut file = GuestDiskFile::new((0..8192).map(|i| (i / 7) as u8).collect(), true);
    let channel = ApBlkChannel::new();
    let mut guest = Guest::new(proxy(&channel, 8192));
    let first = guest.put(READ, 1, 0, 512);
    let second = guest.put(READ, 2, 4096, 512);
    guest.notify();
    // The desktop core does its other work between two turns of this loop.
    for _ in 0..3 {
        assert!(!guest.pump(false), "the snapshot starts too early");
        assert!(!channel.service_once(&mut file));
    }
    assert_eq!((guest.answers(), guest.status(first)), (0, 0xFF));
    file.1 = false;
    assert!(channel.service_once(&mut file));
    assert!(guest.pump(false));
    assert_eq!(
        (guest.answers(), guest.status(first), guest.status(second)),
        (1, 0, 0xFF)
    );
    assert!(!channel.has_pending() && !channel.has_reply());

    let (state, ram, sent) = guest.snapshot();
    let other = ApBlkChannel::new();
    let mut copy = Guest::new(proxy(&other, 8192));
    copy.restore(&state, &ram, sent);
    for (channel, guest) in [(&channel, &mut guest), (&other, &mut copy)] {
        guest.pump(true);
        assert!(channel.service_once(&mut file));
        assert!(guest.pump(true));
        assert!(!channel.service_once(&mut file));
        assert_eq!((guest.answers(), guest.status(second)), (2, 0));
        for (at, sector) in [(0, 1), (4096, 2)] {
            assert_eq!(guest.data(at, 512), file.0[sector * SECTOR..][..512]);
        }
    }
}

#[test]
fn a_new_guest_never_gets_the_answer_of_the_old_one() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut old = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    drive.lock().unwrap().held = true;
    let read = guest.put(READ, 1, 0, 512);
    guest.notify();
    work(&channel, &mut old, &mut guest);
    // The guest ends while the disk works.
    channel.abort();
    assert!(guest.pump(true));
    assert_eq!((guest.status(read), guest.data(0, 512)), (1, vec![0; 512]));
    drive.lock().unwrap().held = false;
    assert!(!channel.service_volume_once(&mut old));
    let late = guest.put(READ, 1, 0, 512);
    guest.notify();
    assert_eq!(guest.status(late), 1);

    channel.reset();
    let mut volume = volume(&drive);
    let mut next = Guest::new(proxy(&channel, MIB));
    assert!(!channel.has_pending() && !channel.has_reply());
    let read = next.put(READ, 6, 0, 512);
    next.notify();
    work(&channel, &mut volume, &mut next);
    assert_eq!((next.answers(), next.status(read)), (1, 0));
    assert_eq!(
        next.data(0, 512),
        drive.lock().unwrap().data[6 * SECTOR..][..512]
    );
}

#[test]
fn a_partition_does_not_hold_another_one() {
    static PARTS: [ApBlkChannel; 2] = [const { ApBlkChannel::new() }; 2];
    let (slow, fast) = (drive(MIB), drive(MIB));
    let mut volumes = [volume(&slow), volume(&fast)];
    let part = |slot| BlkBacking::StoragePartProxy {
        channel: &PARTS[slot],
        len: MIB as u64,
        rw: slot == 0,
    };
    let mut guests = [Guest::new(part(0)), Guest::new(part(1))];
    slow.lock().unwrap().held = true;
    for guest in &mut guests {
        guest.put(READ, 1, 0, 512);
        guest.notify();
    }
    for (slot, (volume, guest)) in volumes.iter_mut().zip(&mut guests).enumerate() {
        work(&PARTS[slot], volume, guest);
    }
    assert_eq!((guests[0].answers(), guests[1].answers()), (0, 1));
    guests[1].open_queue();
    slow.lock().unwrap().held = false;
    work(&PARTS[0], &mut volumes[0], &mut guests[0]);
    assert_eq!((guests[0].answers(), guests[0].status(0)), (1, 0));

    // A read-only partition has nothing to flush.
    let write = guests[1].put(WRITE, 0, 0, 512);
    let flush = guests[1].put(FLUSH, 0, 0, 0);
    guests[1].notify();
    assert_eq!((guests[1].status(write), guests[1].status(flush)), (2, 0));
    assert!(!PARTS[1].has_pending());
}

#[test]
fn an_invalid_request_never_reaches_the_disk() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    let sectors = (MIB / SECTOR) as u64;
    for (kind, sector, at, len, status) in [
        (READ, sectors, 0, 512, 1),
        (READ, sectors - 1, 0, 1024, 1),
        (READ, u64::MAX, 0, 512, 1),
        (READ, 0, 0, 100, 1),
        (WRITE, 0, 64 * MIB as u64, 512, 1),
        (READ, 0, 0, 0, 2),
        (77, 0, 0, 512, 2),
    ] {
        let request = guest.put(kind, sector, at, len);
        guest.notify();
        assert_eq!(guest.status(request), status, "{kind} {sector} {at} {len}");
        assert_eq!(guest.answers(), request + 1);
    }
    work(&channel, &mut volume, &mut guest);
    assert_eq!(drive.lock().unwrap().events, []);
    assert_eq!(guest.counters(), (0, 0, 2));
    guest.open_queue();
    guest.put(GET_ID, 0, 0, 20);
    guest.notify();
    assert_eq!(
        (guest.status(0), guest.data(0, 6), guest.answer(0)),
        (0, b"disk\0\0".to_vec(), (0, 6))
    );
}

#[test]
fn a_disk_of_the_guest_cpu_answers_at_once() {
    let image: Vec<u8> = (0..8192).map(|i| (i / 7) as u8).collect();
    for backing in [
        BlkBacking::Slice(&image),
        BlkBacking::File(GuestDiskFile::new(image.clone(), false)),
    ] {
        let mut guest = Guest::new(backing);
        guest.put(READ, 1, 0, 4096);
        guest.notify();
        assert_eq!((guest.status(0), guest.answers()), (0, 1));
        assert_eq!(guest.data(0, 4096), image[SECTOR..][..4096]);
    }
}

#[test]
fn a_guest_with_one_cpu_waits_for_the_desktop_core() {
    let image: Vec<u8> = (0..8192).map(|i| (i / 7) as u8).collect();
    let channel = ApBlkChannel::new();
    let mut file = GuestDiskFile::new(image.clone(), false);
    std::thread::scope(|scope| {
        scope.spawn(|| while !channel.service_once(&mut file) {});
        let backing = BlkBacking::ApProxy {
            len: 8192,
            channel: &channel,
            start: None,
            waits: true,
        };
        let mut guest = Guest::new(backing);
        guest.put(READ, 2, 0, 1024);
        guest.notify();
        assert_eq!((guest.status(0), guest.answers()), (0, 1));
        assert_eq!(guest.data(0, 1024), image[2 * SECTOR..][..1024]);
    });
}

#[test]
fn a_request_holds_many_pieces_of_memory() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    let mut guest = Guest::new(proxy(&channel, MIB));
    let pieces = guest.read32(0x10C) as usize;
    assert_ne!(guest.read32(0x010) & 1 << 2, 0);
    // The header and the status also need a descriptor. The queue holds four of these requests.
    assert_eq!((pieces + 2) * 4, guest.read32(0x034) as usize);
    assert_eq!(guest.read32(0x100) as usize, MIB / SECTOR);

    // The pages lie apart and in reverse order.
    let page = |i: usize| ((pieces - i) * 8192) as u64;
    let parts: Vec<_> = (0..pieces).map(|i| (page(i), 4096)).collect();
    let read = guest.put_parts(0, READ, 1, &parts);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    assert_eq!((guest.answers(), guest.status(read)), (1, 0));
    assert_eq!(guest.answer(0), (0, (pieces * 4096) as u32 + 1));
    for i in 0..pieces {
        let data = &drive.lock().unwrap().data[SECTOR + i * 4096..][..4096];
        assert_eq!(guest.data(page(i), 4096), data, "piece {i}");
    }
    // One request to the disk is enough.
    assert_eq!(drive.lock().unwrap().events, [Start("read"), End("read")]);

    for i in 0..pieces {
        guest.set_data(page(i), &[i as u8 + 1; 4096]);
    }
    let write = guest.put_parts(0, WRITE, 9, &parts);
    guest.notify();
    work(&channel, &mut volume, &mut guest);
    assert_eq!((guest.answers(), guest.status(write)), (2, 0));
    let expected: Vec<u8> = (0..pieces).flat_map(|i| [i as u8 + 1; 4096]).collect();
    assert_eq!(
        drive.lock().unwrap().data[9 * SECTOR..][..expected.len()],
        expected
    );
}

#[test]
fn a_guest_from_an_old_snapshot_keeps_its_features() {
    let channel = ApBlkChannel::new();
    let (mut state, ram, sent) = Guest::new(proxy(&channel, MIB)).snapshot();
    let mut guest = Guest::new(proxy(&channel, MIB));
    guest.restore(&state, &ram, sent);
    assert_eq!(
        (guest.read32(0x010) & 1 << 2, guest.read32(0x10C)),
        (1 << 2, 62)
    );
    // The older kernel did not offer the number of pieces.
    state.feat_lo &= !(1 << 2);
    guest.restore(&state, &ram, sent);
    assert_eq!((guest.read32(0x010), guest.read32(0x10C)), (1 << 9, 0));
}

#[test]
fn a_guest_from_an_old_snapshot_keeps_its_queue() {
    let (channel, drive) = (ApBlkChannel::new(), drive(MIB));
    let mut volume = volume(&drive);
    for size in [64, 256] {
        let mut old = Guest::with_queue(proxy(&channel, MIB), size);
        // Four requests are open in the snapshot. Their places pass the end of the ring.
        for _ in 0..size - 2 {
            old.put(READ, 0, 0, 512);
            old.notify();
            work(&channel, &mut volume, &mut old);
        }
        assert_eq!(old.answers(), size - 2);
        let open: Vec<_> = (0..4)
            .map(|i| old.put(READ, i + 1, i * 4096, 512))
            .collect();
        let (state, ram, sent) = old.snapshot();
        assert_eq!(state.queues[0].num, size);

        let mut guest = Guest::with_queue(proxy(&channel, MIB), size);
        guest.restore(&state, &ram, sent);
        guest.pump(true);
        work(&channel, &mut volume, &mut guest);
        assert_eq!(guest.answers(), size + 2, "a queue of {size}");
        for (i, request) in open.into_iter().enumerate() {
            assert_eq!(guest.status(request), 0);
            assert_eq!(
                guest.data(i as u64 * 4096, 512),
                drive.lock().unwrap().data[(i + 1) * 512..][..512]
            );
        }
        // The old driver knows its own size only. The next one starts with the new size.
        assert_eq!(
            (guest.snapshot().0.queues[0].num, guest.read32(0x034)),
            (size, 256)
        );
    }
}

#[test]
fn one_notification_runs_a_full_queue() {
    let (image, channel) = (vec![7; MIB], ApBlkChannel::new());
    let mut file = GuestDiskFile::new(image.clone(), false);
    for backing in [BlkBacking::Slice(&image), proxy(&channel, MIB)] {
        let mut guest = Guest::new(backing);
        for number in 0..85 {
            guest.put_parts(
                number * 3,
                READ,
                number as u64,
                &[(number as u64 * 512, 512)],
            );
        }
        guest.notify();
        // The CPU holds the devices for one reply at a time, however long the queue is.
        while channel.service_once(&mut file) {
            let before = guest.answers();
            guest.pump(true);
            assert_eq!(guest.answers(), before + 1);
        }
        assert_eq!(guest.answers(), 85);
        assert_eq!(guest.data(0, 85 * 512), [7; 85 * 512]);
    }
}

#[test]
fn a_read_gives_only_its_own_bytes() {
    let channel = ApBlkChannel::new();
    let mut large = GuestDiskFile::new(vec![0xAA; 8192], false);
    let run = |guest: &mut Guest, file: &mut GuestDiskFile, len: usize| {
        guest.set_data(0, &[0xEE; 8192]);
        let request = guest.put(READ, 0, 0, len);
        guest.notify();
        assert!(channel.service_once(file) && guest.pump(true));
        (
            guest.status(request),
            guest.answer(guest.answers() - 1).1,
            guest.data(0, 8192),
        )
    };
    for _ in 0..2 {
        channel.reset();
        let image = BlkBacking::ApProxy {
            len: 8192,
            channel: &channel,
            start: None,
            waits: false,
        };
        let mut guest = Guest::new(image);
        assert_eq!(
            run(&mut guest, &mut large, 8192),
            (0, 8193, vec![0xAA; 8192])
        );
        // A file without data, then a file that ends after 1000 bytes.
        for len in [0, 1000] {
            let mut short = GuestDiskFile::new(vec![0xBB; len], false);
            assert_eq!(run(&mut guest, &mut short, 4096), (1, 1, vec![0xEE; 8192]));
            assert_eq!(run(&mut guest, &mut large, 8192).0, 0);
        }
        // A small read after a large one.
        let mut other = GuestDiskFile::new(vec![0xBB; 8192], false);
        let expected = [vec![0xBB; 512], vec![0xEE; 7680]].concat();
        assert_eq!(run(&mut guest, &mut other, 512), (0, 513, expected));
    }
}

#[test]
fn known_data_needs_no_desktop_core() {
    let image: Vec<u8> = (0..4 * MIB).map(|i| (i / 7) as u8).collect();
    let channel = ApBlkChannel::new();
    let mut file = GuestDiskFile::new(image.clone(), false);
    let start = StartReads::of(&image, &[(0, 8192), (2 * MIB as u64, MIB)]);
    let mut guest = Guest::new(BlkBacking::ApProxy {
        len: image.len() as u64,
        channel: &channel,
        start: Some(start.clone()),
        waits: false,
    });
    let known = guest.put(READ, 2, 0, 1024);
    guest.notify();
    assert!(!channel.has_pending() && guest.irq() && !guest.is_fast());
    assert_eq!((guest.status(known), guest.answer(0)), (0, (0, 1025)));
    assert_eq!(guest.data(0, 1024), image[2 * SECTOR..][..1024]);

    // A read of known data waits for the one before it. The disk has only the first part of the third read.
    let other = guest.put(READ, 100, 4096, 512);
    let known = guest.put(READ, 4, 8192, 512);
    let long = guest.put(READ, (MIB / SECTOR) as u64, MIB as u64, 2 * MIB);
    guest.notify();
    assert!(channel.has_pending());
    assert_eq!((guest.status(other), guest.status(known)), (0xFF, 0xFF));
    assert!(channel.service_once(&mut file));
    guest.pump(true);
    assert_eq!((guest.status(other), guest.status(known), guest.status(long)), (0, 0, 0xFF));
    assert!(channel.service_once(&mut file) && guest.pump(true));
    assert_eq!((guest.status(long), guest.answers()), (0, 4));
    assert_eq!(guest.data(4096, 512), image[100 * SECTOR..][..512]);
    assert_eq!(guest.data(8192, 512), image[4 * SECTOR..][..512]);
    assert_eq!(guest.data(MIB as u64, 2 * MIB), image[MIB..3 * MIB]);
    assert!(!channel.has_pending() && !channel.has_reply());
    assert_eq!(guest.counters(), (4, 0, 0));
}

#[test]
fn one_read_takes_known_data_from_two_pieces() {
    let image: Vec<u8> = (0..4 * MIB).map(|i| (i / 7) as u8).collect();
    let channel = ApBlkChannel::new();
    let parts = [(0, MIB), (MIB as u64, MIB), (2 * MIB as u64, MIB)];
    let mut guest = Guest::new(BlkBacking::ApProxy {
        len: image.len() as u64,
        channel: &channel,
        start: Some(StartReads::of(&image, &parts)),
        waits: false,
    });
    // No place of the guest ends where a piece ends.
    let from = MIB - 6 * SECTOR;
    let places = [(0, 4 * SECTOR), (8192, 5 * SECTOR), (MIB as u64, MIB), (3 * MIB as u64, SECTOR)];
    let number = guest.put_parts(0, READ, (from / SECTOR) as u64, &places);
    guest.notify();
    assert!(!channel.has_pending());
    assert_eq!(guest.status(number), 0);
    let mut at = from;
    for (place, len) in places {
        assert_eq!(guest.data(place, len), image[at..][..len]);
        at += len;
    }
    assert_eq!(guest.data(4 * SECTOR as u64, SECTOR), [0; SECTOR]);
}

#[test]
fn a_request_waits_in_its_queue_for_memory() {
    let image: Vec<u8> = (0..MIB).map(|i| (i / 7) as u8).collect();
    // Two places for the data, one for the status and one for the ring.
    for refused in 0..4 {
        for tells_again in [false, true] {
            let channel = ApBlkChannel::new();
            let mut file = GuestDiskFile::new(image.clone(), false);
            let mut guest = Guest::new(proxy(&channel, image.len()));
            let mut asked = 0;
            guest.place = Box::new(move |_, _| {
                asked += 1;
                (asked - 1) % (refused + 1) != refused
            });
            let first = guest.put_parts(0, READ, 8, &[(8192, 4096), (65536, 8192)]);
            let second = guest.put_parts(4, READ, 0, &[(4096, 512)]);
            guest.notify();
            // Nothing runs, so a copy of this guest can start now.
            assert!(guest.pump(true) && guest.pump(false), "place {refused}");
            assert!(!channel.has_pending() && guest.answers() == 0, "place {refused}");
            assert_eq!([guest.status(first), guest.status(second)], [0xFF; 2]);

            guest.place = Box::new(|_, _| true);
            if tells_again {
                guest.notify();
            } else {
                guest.pump(true);
            }
            while channel.service_once(&mut file) {
                guest.pump(true);
            }
            assert_eq!(guest.answers(), 2, "place {refused}");
            assert_eq!([guest.status(first), guest.status(second)], [0; 2]);
            assert_eq!(guest.data(8192, 4096), image[4096..][..4096]);
            assert_eq!(guest.data(65536, 8192), image[8192..][..8192]);
            assert_eq!(guest.data(4096, 512), image[..512]);
        }
    }
}

#[test]
fn a_start_counts_the_requests_to_the_image() {
    let image: Vec<u8> = (0..4 * MIB).map(|i| (i / 7) as u8).collect();
    let channel = ApBlkChannel::new();
    let mut file = GuestDiskFile::new(image.clone(), false);
    let mut guest = Guest::new(BlkBacking::ApProxy {
        len: image.len() as u64,
        channel: &channel,
        start: Some(StartReads::of(&image, &[(0, 8192)])),
        waits: false,
    });
    let start = Arc::new(StartRecord::new(1));
    guest.record(&start);
    // The first one comes from the memory, the second one from the disk in two steps.
    guest.put(READ, 0, 0, 4096);
    guest.notify();
    guest.put_parts(4, READ, 8, &[(8192, 4096), (MIB as u64, MIB)]);
    guest.place = Box::new(|_, _| {
        cpu::pass(300 * US);
        true
    });
    guest.notify();
    while channel.service_once(&mut file) {
        guest.pump(true);
    }
    assert_eq!(guest.answers(), 2);
    assert_eq!(guest.data(MIB as u64, MIB), image[8192..][..MIB]);
    start.mark(Step::Picture, cpu::now_nanos);
    guest.put(READ, 0, 0, 4096);
    guest.notify();
    assert_eq!(guest.answers(), 3);
    let line = start.sizes().unwrap();
    assert!(
        line.starts_with(
            "2 requests to the image: 1 up to 4 KiB with 4 KiB, 1 above 1 MiB with 1028 KiB. \
             Their memory lies in 3 places, 0 requests are full. The copy took "
        ),
        "{line}"
    );
    // The second request needs two places for its data, one for its status and one for the answer in the ring.
    assert!(line.ends_with(", the memory for it 1.2 ms"), "{line}");
}

const US: u64 = 1000;
const POINT: u64 = SHORT_WAIT / 10;
static WAIT_IMAGE: LazyLock<Vec<u8>> =
    LazyLock::new(|| (0..16384).map(|i| (i / 7) as u8).collect());

struct Meeting<'a> {
    channel: &'a ApBlkChannel,
    waits: ReplyWait,
    guest: RefCell<Guest<'a>>,
    file: RefCell<GuestDiskFile>,
    desktop: [usize; 3],
    taken: Cell<bool>,
    event: (usize, &'a dyn Fn(&Meeting)),
    point: Cell<usize>,
    ended: Cell<bool>,
    interrupts: Cell<u32>,
    cpu0: Option<Cell<u32>>,
}

impl<'a> Meeting<'a> {
    fn new(
        channel: &'a ApBlkChannel,
        desktop: [usize; 3],
        event: (usize, &'a dyn Fn(&Meeting)),
    ) -> Self {
        Self {
            channel,
            waits: ReplyWait::new(),
            guest: RefCell::new(Guest::for_wait(channel)),
            file: RefCell::new(GuestDiskFile::borrowed(&WAIT_IMAGE, false)),
            desktop,
            taken: Cell::new(false),
            event,
            point: Cell::new(0),
            ended: Cell::new(false),
            interrupts: Cell::new(0),
            cpu0: None,
        }
    }

    fn interrupt(&self) {
        let mut guest = self.guest.borrow_mut();
        if guest.irq() {
            guest.write32(0x064, 1);
            self.interrupts.set(self.interrupts.get() + 1);
        }
    }

    fn desktop(&self, step: usize) {
        match step {
            0 => _ = self.channel.service_once(&mut self.file.borrow_mut()),
            1 => self.taken.set(self.waits.is_taken()),
            _ if self.taken.get() => {}
            _ => {
                self.guest.borrow_mut().pump(true);
                self.interrupt();
            }
        }
    }

    fn pass(&self) {
        let point = self.point.replace(self.point.get() + 1);
        cpu::pass(POINT);
        if point == self.event.0 {
            (self.event.1)(self);
        }
        for step in 0..3 {
            if point == self.desktop[step] {
                self.desktop(step);
            }
        }
        if let Some(taken) = &self.cpu0
            && self.waits.is_free(self.channel.has_reply())
        {
            self.guest.borrow_mut().pump(true);
            self.interrupt();
            taken.set(taken.get() + 1);
        }
    }

    fn notify(&self) -> usize {
        self.guest.borrow_mut().notify();
        self.point.set(0);
        if self.guest.borrow().is_fast() {
            self.channel.wait(
                &self.waits,
                || {
                    self.pass();
                    self.ended.get()
                },
                || {
                    self.pass();
                    false
                },
                || {
                    self.pass();
                    let mut guest = self.guest.borrow_mut();
                    guest.pump(true);
                    guest.is_fast()
                },
            );
        }
        let points = self.point.get();
        self.interrupt();
        points
    }

    fn finish(&self) {
        while self.point.get() < 40 {
            self.pass();
        }
        while self.channel.service_once(&mut self.file.borrow_mut()) {
            assert!(!self.waits.is_taken());
            self.guest.borrow_mut().pump(true);
            self.interrupt();
        }
    }
}

fn orders() -> impl Iterator<Item = [usize; 3]> {
    (0..26).flat_map(|a| (a..28).flat_map(move |b| (b..30).map(move |c| [a, b, c])))
}

const NEVER: (usize, &dyn Fn(&Meeting)) = (usize::MAX, &|_| {});

#[test]
fn a_reply_at_any_moment_gives_one_answer_and_one_interrupt() {
    let (mut during, mut after) = (0, 0);
    for order in orders() {
        let channel = ApBlkChannel::new();
        let meeting = Meeting::new(&channel, order, NEVER);
        let read = meeting.guest.borrow_mut().put(READ, 3, 0, 1024);
        let points = meeting.notify();
        if meeting.guest.borrow().answers() == 1 {
            during += 1
        } else {
            after += 1
        }
        assert!(points <= 14, "{points} points");
        meeting.finish();
        let guest = meeting.guest.borrow();
        assert_eq!((guest.answers(), guest.status(read)), (1, 0), "{order:?}");
        assert_eq!(meeting.interrupts.get(), 1, "{order:?}");
        assert_eq!(
            guest.data(0, 1024),
            meeting.file.borrow().0[3 * SECTOR..][..1024]
        );
    }
    assert!(during > 100 && after > 100, "{during} {after}");
}

#[test]
fn cpu_0_leaves_a_reply_to_the_cpu_that_waits() {
    let (mut waited, mut by_cpu0) = (0, 0);
    for order in orders() {
        let channel = ApBlkChannel::new();
        let mut meeting = Meeting::new(&channel, order, NEVER);
        meeting.cpu0 = Some(Cell::new(0));
        meeting.guest.borrow_mut().put(READ, 3, 0, 1024);
        meeting.notify();
        let during = meeting.guest.borrow().answers();
        // CPU 0 can be first when the reply comes with the end of the wait.
        assert!(
            order[0] >= 9 || meeting.cpu0.as_ref().unwrap().get() == 0,
            "{order:?}"
        );
        waited += during;
        meeting.finish();
        by_cpu0 += meeting.cpu0.as_ref().unwrap().get();
        assert_eq!(
            (meeting.guest.borrow().answers(), meeting.interrupts.get()),
            (1, 1),
            "{order:?}"
        );
    }
    assert!(waited > 100 && by_cpu0 > 100, "{waited} {by_cpu0}");
}

#[test]
fn a_reply_taken_by_another_cpu_ends_the_wait() {
    let channel = ApBlkChannel::new();
    let other = |meeting: &Meeting| {
        assert!(meeting.channel.service_once(&mut meeting.file.borrow_mut()));
        meeting.guest.borrow_mut().pump(true);
        meeting.interrupt();
    };
    let meeting = Meeting::new(&channel, [usize::MAX; 3], (3, &other));
    meeting.guest.borrow_mut().put(READ, 3, 0, 1024);
    // The limit comes after 10 points.
    assert!(meeting.notify() <= 7);
    assert_eq!(
        (meeting.guest.borrow().answers(), meeting.interrupts.get()),
        (1, 1)
    );
}

#[test]
fn a_device_reset_during_the_wait_drops_the_answer() {
    for at in 0..20 {
        for order in orders().step_by(7) {
            let channel = ApBlkChannel::new();
            let reset = |meeting: &Meeting| {
                let mut guest = meeting.guest.borrow_mut();
                guest.open_queue();
                guest.put(READ, 9, 4096, 512);
                guest.notify();
            };
            let meeting = Meeting::new(&channel, order, (at, &reset));
            meeting.guest.borrow_mut().put(READ, 3, 0, 1024);
            meeting.notify();
            // An answer before the reset belongs to the old queue.
            meeting.finish();
            let guest = meeting.guest.borrow();
            assert_eq!((guest.answers(), guest.status(0)), (1, 0), "{at} {order:?}");
            assert_eq!(guest.answer(0), (0, 513), "{at} {order:?}");
            assert_eq!(
                guest.data(4096, 512),
                meeting.file.borrow().0[9 * SECTOR..][..512]
            );
            assert!(!channel.has_pending() && !channel.has_reply());
        }
    }
}

#[test]
fn a_close_ends_the_wait() {
    for at in 0..20 {
        for order in orders().step_by(7) {
            let channel = ApBlkChannel::new();
            let meeting = Meeting::new(&channel, order, (at, &|meeting| meeting.channel.abort()));
            meeting.guest.borrow_mut().put(READ, 3, 0, 1024);
            let points = meeting.notify();
            assert!(
                points <= at + 4 || order[0] < at,
                "{points} points after a close at {at}"
            );
            meeting.finish();
            assert!(meeting.guest.borrow().answers() <= 1, "{at} {order:?}");
            assert!(meeting.interrupts.get() <= 1, "{at} {order:?}");

            // The next guest in this place gets only its own data.
            channel.reset();
            let next = Meeting::new(&channel, [0; 3], NEVER);
            next.guest.borrow_mut().put(READ, 5, 0, 512);
            next.notify();
            next.finish();
            let guest = next.guest.borrow();
            assert_eq!((guest.answers(), next.interrupts.get()), (1, 1));
            assert_eq!(
                guest.data(0, 512),
                next.file.borrow().0[5 * SECTOR..][..512]
            );
        }
    }
}

#[test]
fn a_snapshot_ends_the_wait_and_loses_no_request() {
    for at in 0..20 {
        for order in orders().step_by(211) {
            let channel = ApBlkChannel::new();
            let meeting = Meeting::new(&channel, order, (at, &|meeting| meeting.ended.set(true)));
            for sector in [3, 5] {
                meeting
                    .guest
                    .borrow_mut()
                    .put(READ, sector, sector * 512, 512);
            }
            let points = meeting.notify();
            assert!(points <= at + 5, "{points} points after a snapshot at {at}");
            // The kernel stops the guest here. Then it waits for the running request.
            while !meeting.guest.borrow_mut().pump(false) {
                meeting.channel.service_once(&mut meeting.file.borrow_mut());
            }
            let (state, ram, sent) = meeting.guest.borrow().snapshot();
            assert!(!channel.has_pending() && !channel.has_reply());
            let other = ApBlkChannel::new();
            let mut copy = Guest::for_wait(&other);
            copy.restore(&state, &ram, sent);
            for (channel, guest) in [
                (&channel, &mut *meeting.guest.borrow_mut()),
                (&other, &mut copy),
            ] {
                guest.pump(true);
                while channel.service_once(&mut meeting.file.borrow_mut()) {
                    guest.pump(true);
                }
                assert_eq!(
                    (guest.answers(), guest.status(0), guest.status(1)),
                    (2, 0, 0)
                );
                for sector in [3, 5] {
                    let data = &meeting.file.borrow().0[sector * SECTOR..][..512];
                    assert_eq!(guest.data(sector as u64 * 512, 512), data);
                }
            }
        }
    }
}

#[test]
fn a_long_queue_gets_one_limit() {
    let channel = ApBlkChannel::new();
    let work = |meeting: &Meeting| {
        // The desktop core ends one request at each second look of the CPU.
        meeting.channel.service_once(&mut meeting.file.borrow_mut());
    };
    let meeting = Meeting::new(&channel, [usize::MAX; 3], NEVER);
    for number in 0..8 {
        meeting
            .guest
            .borrow_mut()
            .put(READ, number, number * 512, 512);
    }
    let start = cpu::now_nanos();
    meeting.guest.borrow_mut().notify();
    channel.wait(
        &meeting.waits,
        || {
            cpu::pass(3 * POINT);
            work(&meeting);
            false
        },
        || false,
        || {
            let mut guest = meeting.guest.borrow_mut();
            guest.pump(true);
            guest.is_fast()
        },
    );
    assert!(cpu::now_nanos() - start <= SHORT_WAIT + 3 * POINT);
    let answers = meeting.guest.borrow().answers();
    assert!((2..8).contains(&answers), "{answers}");
    meeting.finish();
    assert_eq!(meeting.guest.borrow().answers(), 8);
}

#[test]
fn a_slow_disk_gets_no_more_waits_until_it_is_fast() {
    let mut file = GuestDiskFile::new(vec![5; 8192], false);
    let channel = ApBlkChannel::new();
    let mut guest = Guest::new(proxy(&channel, 8192));
    let mut run = |time: u64| {
        guest.put(READ, 1, 0, 512);
        guest.notify();
        let waits = guest.is_fast();
        cpu::pass(time);
        // A second request comes during the first one.
        guest.notify();
        let again = guest.is_fast();
        assert!(channel.service_once(&mut file) && guest.pump(true));
        assert!(!guest.is_fast(), "a wait without a request");
        (waits, again)
    };
    assert_eq!(run(100 * US), (true, true));
    // The first slow request costs one limit. The next ones cost nothing.
    assert_eq!(run(5000 * US), (true, false));
    assert_eq!(run(5000 * US), (false, false));
    assert_eq!(run(100 * US), (false, false));
    assert_eq!(run(100 * US), (true, true));
}

#[test]
fn known_data_says_nothing_about_the_disk() {
    let image = vec![5; 8192];
    let mut file = GuestDiskFile::new(image.clone(), false);
    let channel = ApBlkChannel::new();
    let mut guest = Guest::new(BlkBacking::ApProxy {
        len: 8192,
        channel: &channel,
        start: Some(StartReads::of(&image, &[(0, 2048)])),
        waits: false,
    });
    guest.put(READ, 8, 0, 512);
    guest.notify();
    assert!(guest.is_fast());
    cpu::pass(5000 * US);
    assert!(channel.service_once(&mut file) && guest.pump(true));
    guest.put(READ, 0, 0, 512);
    guest.notify();
    assert_eq!(guest.answers(), 2);
    guest.put(READ, 8, 0, 512);
    guest.notify();
    assert!(!guest.is_fast(), "the disk is still slow");
    assert!(channel.service_once(&mut file) && guest.pump(true));
}

#[test]
fn a_late_look_at_the_reply_does_not_make_the_disk_slow() {
    let mut file = GuestDiskFile::new(vec![5; 8192], false);
    let channel = ApBlkChannel::new();
    let mut guest = Guest::new(proxy(&channel, 8192));
    let mut run = |disk: u64, look: u64| {
        guest.put(READ, 1, 0, 512);
        guest.notify();
        let waits = guest.is_fast();
        cpu::pass(disk);
        assert!(channel.service_once(&mut file));
        cpu::pass(look);
        assert!(guest.pump(true));
        waits
    };
    // One slow request ends the waits. No CPU waits for the next reply, so a CPU looks at it late.
    assert!(run(5000 * US, 0));
    assert!(!run(100 * US, SHORT_WAIT));
    for _ in 0..4 {
        assert!(
            run(100 * US, SHORT_WAIT),
            "the late look keeps the waits off"
        );
    }
    assert!(run(SHORT_WAIT, 0));
    assert!(!run(100 * US, 0));
}

#[test]
fn two_cores_lose_no_reply() {
    let (mailbox, waits) = (ApBlkMailbox::new(), ReplyWait::new());
    let (wake, stop) = (AtomicBool::new(false), AtomicBool::new(false));
    let mut late = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                if mailbox.has_pending() {
                    mailbox.complete(true);
                    if !waits.is_taken() {
                        wake.store(true, Ordering::Release);
                    }
                }
            }
        });
        for turn in 0..200_000 {
            assert!(mailbox.submit());
            let (looks, got) = (Cell::new(turn % 40u32), Cell::new(false));
            waits.wait(
                || looks.replace(looks.get().saturating_sub(1)) > 0,
                || mailbox.has_reply(),
                || {
                    got.set(mailbox.poll_result().is_some());
                    false
                },
            );
            let start = Instant::now();
            while !got.get() {
                late += 1;
                if wake.swap(false, Ordering::AcqRel) {
                    got.set(mailbox.poll_result().is_some());
                }
                if start.elapsed() > Duration::from_secs(5) {
                    stop.store(true, Ordering::Relaxed);
                    panic!("no side took the reply of turn {turn}");
                }
            }
            // A wake for a reply that this CPU took itself means nothing.
            wake.store(false, Ordering::Relaxed);
        }
        stop.store(true, Ordering::Relaxed);
    });
    assert!(late > 0);
}
