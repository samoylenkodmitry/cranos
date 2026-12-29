//! A `virtio-blk` device. It takes one request at a time in the order of the queue.
//!
//! A request to a disk of the desktop core runs there. The guest CPU returns to the guest
//! meanwhile. The device touches the memory of the guest only in [`BlkDevice::pump`].
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::GuestDiskFile;
use super::device::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev, ensure_used_ring};
use crate::blk_channel::{ApBlkChannel, Reply, Request};
use crate::builder_volumes::BuilderScratchDisk;
use crate::guest_volume::Volume;
use crate::start_reads::{Bytes, StartReads};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{InlineBlkDescChain, InlineBlkId};
use cranos_runtime::sparse_ram_disk::SparseRamDisk;
use cranos_runtime::start_record::{self, StartRecord};
use cranos_runtime::virtio_blk::{self, Descriptor, Disk, Header, Pace, Step};
use cranos_runtime::vm_snapshot::VirtioDevSnapshot;

const VIRTIO_DEV_BLK: u32 = 2;
const VIRTIO_BLK_F_SEG_MAX: u32 = 1 << 2;
const VIRTIO_BLK_F_RO: u32 = 1 << 5;
const VIRTIO_BLK_F_FLUSH: u32 = 1 << 9;
const SEG_MAX: u32 = 62;
const QUEUE_SIZE: u16 = 256;

/// Backing storage attached to a guest `virtio-blk` MMIO device.
pub enum BlkBacking<'a> {
    Slice(&'a [u8]),
    RamRw(&'a mut SparseRamDisk),
    File(GuestDiskFile),
    Volume(Volume),
    BuilderCache(BuilderScratchDisk),
    ApProxy {
        len: u64,
        channel: &'a ApBlkChannel,
        /// Data that is in the memory already. The core of the guest takes it without the desktop core.
        start: Option<Arc<StartReads>>,
        /// The guest CPU waits for each reply. A guest with one CPU has no loop that takes a reply.
        waits: bool,
    },
    ApVolumeProxy {
        len: u64,
        channel: &'a ApBlkChannel,
    },
    StoragePartProxy {
        channel: &'a ApBlkChannel,
        len: u64,
        rw: bool,
    },
}

impl<'a> BlkBacking<'a> {
    /// Total byte capacity of the disk image.
    pub fn len(&self) -> u64 {
        match self {
            Self::Slice(s) => s.len() as u64,
            Self::RamRw(s) => s.byte_len(),
            Self::File(f) => f.size(),
            Self::Volume(v) => v.len,
            Self::BuilderCache(d) => d.byte_len(),
            Self::ApProxy { len, .. }
            | Self::ApVolumeProxy { len, .. }
            | Self::StoragePartProxy { len, .. } => *len,
        }
    }

    pub(super) fn is_writable(&self) -> bool {
        matches!(
            self,
            Self::RamRw(_)
                | Self::Volume(_)
                | Self::BuilderCache(_)
                | Self::ApVolumeProxy { .. }
                | Self::StoragePartProxy { rw: true, .. }
        )
    }

    pub(super) fn failed(&self) -> bool {
        match self {
            Self::Volume(volume) => volume.failed(),
            Self::BuilderCache(disk) => disk.failed(),
            Self::ApVolumeProxy { channel, .. } => channel.failed(),
            _ => false,
        }
    }

    fn channel(&self) -> Option<&'a ApBlkChannel> {
        match self {
            Self::ApProxy { channel, .. }
            | Self::ApVolumeProxy { channel, .. }
            | Self::StoragePartProxy { channel, .. } => Some(channel),
            _ => None,
        }
    }

    fn known(&self, offset: u64, len: usize) -> Option<Bytes> {
        match self {
            Self::ApProxy {
                start: Some(start), ..
            } => start.look(offset, len),
            _ => None,
        }
    }

    fn run(&mut self, request: Request) -> Reply {
        let read = |offset: u64, len: usize, get: &mut dyn FnMut(u64, &mut [u8]) -> usize| {
            let mut data = alloc::vec![0; len];
            let mut done = 0;
            while done < len {
                match get(offset + done as u64, &mut data[done..]) {
                    0 => return Err(()),
                    n => done += n,
                }
            }
            Ok(data.into())
        };
        let ok = match (self, request) {
            (Self::Slice(disk), Request::Read(offset, len)) => {
                return Ok(disk[offset as usize..][..len].to_vec().into());
            }
            (Self::RamRw(disk), Request::Read(offset, len)) => {
                return disk.read_vec(offset, len).map(Into::into).ok_or(());
            }
            (Self::RamRw(disk), Request::Write(offset, data)) => disk.write(offset, &data),
            (Self::File(file), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    file.read_at(at, dst).unwrap_or(0)
                });
            }
            (Self::Volume(volume), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    if volume.read(at, dst) { dst.len() } else { 0 }
                });
            }
            (Self::Volume(volume), Request::Write(offset, data)) => volume.write(offset, &data),
            (Self::Volume(volume), Request::Flush) => volume.flush(),
            (Self::BuilderCache(disk), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    if disk.read(at, dst) { dst.len() } else { 0 }
                });
            }
            (Self::BuilderCache(disk), Request::Write(offset, data)) => disk.write(offset, &data),
            (Self::BuilderCache(disk), Request::Flush) => disk.flush(),
            (_, Request::Flush) => true,
            _ => false,
        };
        ok.then(Bytes::new).ok_or(())
    }
}

#[derive(Default)]
pub(super) struct Counters {
    pub reads: u32,
    pub writes: u32,
    pub rejected: u32,
}

struct Active {
    request: virtio_blk::Request,
    sent: bool,
    dropped: bool,
}

pub(super) struct BlkDevice<'a> {
    pub dev: VirtioMmioDev,
    pub backing: BlkBacking<'a>,
    id: InlineBlkId,
    active: Option<Active>,
    pace: Pace,
    unread: bool,
    pub(super) record: Option<Arc<StartRecord>>,
}

impl<'a> BlkDevice<'a> {
    pub fn new(backing: BlkBacking<'a>, id: &str) -> Self {
        // Linux sends no flush to a disk without this feature. An fsync would then end before the
        // data leaves the write cache of the drive.
        let feature = if backing.is_writable() {
            VIRTIO_BLK_F_FLUSH
        } else {
            VIRTIO_BLK_F_RO
        };
        let mut dev = VirtioMmioDev::new(VIRTIO_DEV_BLK, feature | VIRTIO_BLK_F_SEG_MAX, 1);
        dev.queue_size = QUEUE_SIZE;
        Self {
            dev,
            backing,
            id: InlineBlkId::new(id),
            active: None,
            pace: Pace::default(),
            unread: false,
            record: None,
        }
    }

    pub fn read32(&self, off: u32) -> u32 {
        match off {
            0x10C if self.dev.feat_lo & VIRTIO_BLK_F_SEG_MAX != 0 => SEG_MAX,
            _ => self.dev.read32(off, self.backing.len() / 512),
        }
    }

    pub fn irq_pending(&self) -> bool {
        self.dev.irq_status & 1 != 0
    }

    pub fn write32(
        &mut self,
        off: u32,
        val: u32,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
        counters: &mut Counters,
    ) {
        let notified = self.dev.write32(off, val).is_some();
        // The disk still finishes the request. The volume must see the result of a write.
        if let Some(active) = &mut self.active
            && !self.dev.queues[0].ready
        {
            active.dropped = true;
        }
        if notified {
            self.unread = true;
            unsafe { self.pump(true, mem, ensure_ram, counters) };
        }
    }

    pub fn restore(&mut self, state: &VirtioDevSnapshot) {
        self.dev.restore(state);
        // The guest chose from these features at its start.
        self.dev.feat_lo = state.feat_lo;
        self.unread = true;
    }

    /// The device holds no request that it took from the queue.
    pub fn is_idle(&self) -> bool {
        self.active.is_none()
    }

    /// The way of the running request, when a guest CPU can wait for its reply for a short time.
    pub fn fast_reply(&self) -> Option<&'a ApBlkChannel> {
        let runs = self.active.as_ref().is_some_and(|active| !active.dropped);
        let fast = runs && self.pace.is_fast(crate::cpu::now_nanos());
        if fast { self.backing.channel() } else { None }
    }

    /// Takes the replies of the desktop core and starts the next requests. Without `start` the
    /// other requests stay in the queue.
    pub unsafe fn pump(
        &mut self,
        start: bool,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
        counters: &mut Counters,
    ) {
        for _ in 0..QUEUE_SIZE {
            let mut active = match self.active.take() {
                Some(active) => active,
                None if !start || !self.unread => return,
                None => match unsafe { self.next(mem) } {
                    Some(request) if !self.has_place(&request, ensure_ram) => {
                        self.dev.queues[0].give_back();
                        return;
                    }
                    Some(request) => Active {
                        request,
                        sent: false,
                        dropped: false,
                    },
                    None => {
                        self.unread = false;
                        return;
                    }
                },
            };
            if !unsafe { self.advance(&mut active, mem) } {
                self.active = Some(active);
                return;
            }
            self.pace
                .end(self.backing.channel().map_or(0, ApBlkChannel::replied));
            if !active.dropped {
                unsafe { self.finish(&active.request, mem, counters) };
            }
        }
    }

    /// Gives the guest own memory for the data of a request and for the answer to it. A request that runs cannot go
    /// back into the queue, so this comes first.
    fn has_place(
        &self,
        request: &virtio_blk::Request,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) -> bool {
        let record = self
            .record
            .as_ref()
            .filter(|record| request.is_read() && !record.is_over());
        let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
        let began = clock();
        let has_place = request
            .memory(request.size())
            .chain(request.status().map(|(addr, _)| (addr, 1)))
            .all(|(addr, len)| ensure_ram(addr, len))
            && ensure_used_ring(&self.dev.queues[0], ensure_ram);
        if let Some(record) = record {
            record.copied(clock().saturating_sub(began), 0);
        }
        has_place
    }

    unsafe fn next(&mut self, mem: &GuestMemTable) -> Option<virtio_blk::Request> {
        let queue = &mut self.dev.queues[0];
        let head = unsafe { queue.pop_avail(mem) }?;
        let mut chain = InlineBlkDescChain::new();
        let mut index = head;
        while chain.len() < QUEUE_SIZE as usize {
            let Some((addr, len, flags, next)) = (unsafe { queue.read_desc(mem, index) }) else {
                break;
            };
            chain.push(Descriptor {
                addr,
                len,
                writable: flags & VRING_DESC_F_WRITE != 0,
            });
            if flags & VRING_DESC_F_NEXT == 0 {
                break;
            }
            index = next;
        }
        let disk = Disk {
            len: self.backing.len(),
            writable: self.backing.is_writable(),
        };
        let header = |addr: u64| unsafe {
            Some(Header {
                kind: mem.read_u32(addr)?,
                sector: mem.read_u64(addr.checked_add(8)?)?,
            })
        };
        let exists = |addr, len| mem.layout().gpa_to_offset(addr, len).is_some();
        Some(virtio_blk::Request::new(
            head,
            chain.as_slice(),
            disk,
            header,
            exists,
        ))
    }

    unsafe fn advance(&mut self, active: &mut Active, mem: &GuestMemTable) -> bool {
        while let Some(step) = active.request.step() {
            let reply = if active.sent {
                None
            } else {
                let request = match step {
                    Step::Identify { len } => {
                        let id = self.id.as_slice_bounded(len);
                        let len = id.len();
                        let ok = unsafe { put(&active.request, [id], mem, None) };
                        active.request.advance(len, ok);
                        continue;
                    }
                    Step::Read { offset, len } => {
                        let began = crate::cpu::now_nanos();
                        if let Some(data) = self.backing.known(offset, len) {
                            let record = self.record.as_deref();
                            let ok = unsafe { put(&active.request, data.slices(), mem, record) };
                            active.request.advance(len, ok);
                            if let Some(record) = record {
                                let now = crate::cpu::now_nanos();
                                record.mark(start_record::Step::Read, || now);
                                record.read(len as u64, now.saturating_sub(began));
                                record
                                    .part(start_record::Part::Direct, || now.saturating_sub(began));
                            }
                            continue;
                        }
                        match &self.backing {
                            BlkBacking::Slice(disk) => {
                                let ok = usize::try_from(offset)
                                    .ok()
                                    .and_then(|start| {
                                        start.checked_add(len).map(|end| (start, end))
                                    })
                                    .and_then(|(start, end)| disk.get(start..end))
                                    .is_some_and(|slice| unsafe {
                                        put(&active.request, [slice], mem, self.record.as_deref())
                                    });
                                active.request.advance(len, ok);
                                continue;
                            }
                            BlkBacking::RamRw(disk) => {
                                let ok = disk.read_slices(offset, len).is_some_and(
                                    |(written, zero_len)| unsafe {
                                        put_sparse(
                                            &active.request,
                                            written,
                                            zero_len,
                                            mem,
                                            self.record.as_deref(),
                                        )
                                    },
                                );
                                active.request.advance(len, ok);
                                continue;
                            }
                            _ => Some(Request::Read(offset, len)),
                        }
                    }
                    Step::Write { offset, len } => {
                        if let BlkBacking::RamRw(disk) = &mut self.backing {
                            let mut total = 0usize;
                            let backed = active.request.memory(len).all(|(addr, part_len)| {
                                total = total.saturating_add(part_len);
                                mem.is_range_backed(addr, part_len)
                            });
                            let ok = backed
                                && total == len
                                && disk.write_from(offset, len, |mut dst| {
                                    for (addr, part_len) in active.request.memory(len) {
                                        let (part, next) =
                                            core::mem::take(&mut dst).split_at_mut(part_len);
                                        dst = next;
                                        if !unsafe { mem.read_bytes(addr, part) } {
                                            return false;
                                        }
                                    }
                                    dst.is_empty()
                                });
                            active.request.advance(len, ok);
                            continue;
                        }
                        let data = unsafe { get(&active.request, len, mem) };
                        data.map(|data| Request::Write(offset, data))
                    }
                    Step::Flush => Some(Request::Flush),
                };
                match (request, self.backing.channel()) {
                    (None, _) => Some(Err(())),
                    (Some(request), None) => Some(self.backing.run(request)),
                    (Some(request), Some(channel)) => {
                        self.pace.start(crate::cpu::now_nanos());
                        channel.submit(request);
                        active.sent = true;
                        None
                    }
                }
            };
            let reply = match (reply, self.backing.channel()) {
                (Some(reply), _) => reply,
                (None, None) => Err(()),
                (None, Some(channel)) => {
                    let waits = matches!(self.backing, BlkBacking::ApProxy { waits: true, .. });
                    let reply = loop {
                        match channel.take_reply() {
                            None if waits => core::hint::spin_loop(),
                            reply => break reply,
                        }
                    };
                    let Some(reply) = reply else {
                        return false;
                    };
                    active.sent = false;
                    reply
                }
            };
            if active.dropped {
                return true;
            }
            let (len, ok) = match (step, reply) {
                (Step::Read { len, .. }, Ok(data)) => {
                    let record = self.record.as_deref();
                    let ok = data.len() == len
                        && unsafe { put(&active.request, data.slices(), mem, record) };
                    (len, ok)
                }
                (Step::Write { len, .. }, reply) => (len, reply.is_ok()),
                (_, reply) => (0, reply.is_ok()),
            };
            active.request.advance(len, ok);
        }
        true
    }

    unsafe fn finish(
        &mut self,
        request: &virtio_blk::Request,
        mem: &GuestMemTable,
        counters: &mut Counters,
    ) {
        let mut written = 0;
        if let Some((addr, status)) = request.status() {
            let counter = match status {
                virtio_blk::OK if request.is_read() => Some(&mut counters.reads),
                virtio_blk::OK if request.is_write() => Some(&mut counters.writes),
                virtio_blk::UNSUPPORTED => Some(&mut counters.rejected),
                _ => None,
            };
            if let Some(counter) = counter {
                *counter = counter.saturating_add(1);
            }
            if request.is_read()
                && let Some(record) = &self.record
            {
                let pieces = request.pieces();
                record.answered_read(
                    request.size() as u64,
                    pieces as u64,
                    pieces >= SEG_MAX as usize,
                );
            }
            if mem.layout().gpa_to_offset(addr, 1).is_some() {
                let _ = unsafe { mem.write_u8(addr, status) };
            }
            written = request.written();
        }
        let queue = &mut self.dev.queues[0];
        if unsafe { queue.push_used(mem, request.head, written) } {
            self.dev.irq_status |= 1;
        }
    }
}

#[inline]
unsafe fn write_guest_part(mem: &GuestMemTable, gpa: u64, part: &[u8]) -> bool {
    #[cfg(not(test))]
    {
        const BLK_NT_MIN: usize = 32 * 1024;
        unsafe { crate::mem::write_guest_bytes_nt(mem, gpa, part, BLK_NT_MIN) }
    }
    #[cfg(test)]
    unsafe {
        mem.write_bytes(gpa, part)
    }
}

/// Copies the next `data` of a request into its places in the memory of the guest. `record` gets the time of the
/// copy. After the first picture nobody reads the clock.
unsafe fn put<'d>(
    request: &virtio_blk::Request,
    data: impl IntoIterator<Item = &'d [u8]> + Clone,
    mem: &GuestMemTable,
    record: Option<&StartRecord>,
) -> bool {
    let record = record.filter(|record| !record.is_over());
    let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
    let began = clock();
    let len = data.clone().into_iter().map(<[u8]>::len).sum();
    let mut places = request.memory(len);
    let mut place = (0, 0);
    let ok = data.into_iter().all(|mut data| {
        while !data.is_empty() {
            if place.1 == 0 {
                let Some(next) = places.next() else {
                    return false;
                };
                place = next;
            }
            let (part, rest) = data.split_at(data.len().min(place.1));
            if !unsafe { write_guest_part(mem, place.0, part) } {
                return false;
            }
            place = (place.0 + part.len() as u64, place.1 - part.len());
            data = rest;
        }
        true
    });
    if let Some(record) = record {
        record.copied(0, clock().saturating_sub(began));
    }
    ok
}

unsafe fn put_sparse(
    request: &virtio_blk::Request,
    mut written: &[u8],
    mut zero_len: usize,
    mem: &GuestMemTable,
    record: Option<&StartRecord>,
) -> bool {
    let record = record.filter(|record| !record.is_over());
    let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
    let began = clock();
    let total = written.len().saturating_add(zero_len);
    let mut ok = true;
    for (mut addr, mut avail) in request.memory(total) {
        if !written.is_empty() {
            let take = written.len().min(avail);
            let (part, rest) = written.split_at(take);
            if !unsafe { write_guest_part(mem, addr, part) } {
                ok = false;
                break;
            }
            written = rest;
            addr += take as u64;
            avail -= take;
        }
        if avail > 0 && zero_len > 0 {
            let take = zero_len.min(avail);
            if !unsafe { mem.zero_range(addr, take) } {
                ok = false;
                break;
            }
            zero_len -= take;
        }
    }
    ok &= written.is_empty() && zero_len == 0;
    if let Some(record) = record {
        record.copied(0, clock().saturating_sub(began));
    }
    ok
}

unsafe fn get(request: &virtio_blk::Request, len: usize, mem: &GuestMemTable) -> Option<Vec<u8>> {
    let mut data = alloc::vec![0; len];
    let mut rest = data.as_mut_slice();
    for (addr, len) in request.memory(len) {
        let (part, next) = core::mem::take(&mut rest).split_at_mut(len);
        rest = next;
        if !unsafe { mem.read_bytes(addr, part) } {
            return None;
        }
    }
    Some(data)
}
