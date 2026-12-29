use super::super::{
    ApBlkChannel, AtomicU8, AtomicU64, CLAIMED_WRITE, Job, LEASES, LeasedPartitionSlot,
    MAX_STORAGE_PARTITIONS, OpenDisk, Ordering, Reply, Request, SpinMutex, nvme, vec,
};
use crate::start_reads::Bytes;

const OPENS: u8 = 0;
const OPEN: u8 = 1;
const LATE: u8 = 2;
pub(in crate::storage_bridge) const LATE_NS: u64 = 1_000_000_000;
pub(in crate::storage_bridge) const LATE_FAULT_NS: u64 = 30_000_000_000;

struct Part {
    channel: ApBlkChannel,
    state: AtomicU8,
    disk: SpinMutex<Option<OpenDisk>>,
    usb: SpinMutex<Option<crate::xhci::Reply>>,
}

/// The requests of the storage guest to its partitions. [`cranos_runtime::storage_service::StorageLeaseTable`] checks the bounds.
pub struct StoragePartBlkChannel {
    generation: AtomicU64,
    parts: [Part; MAX_STORAGE_PARTITIONS],
}

impl StoragePartBlkChannel {
    pub const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            parts: [const {
                Part {
                    channel: ApBlkChannel::new(),
                    state: AtomicU8::new(OPENS),
                    disk: SpinMutex::new(None),
                    usb: SpinMutex::new(None),
                }
            }; MAX_STORAGE_PARTITIONS],
        }
    }

    pub fn abort(&self) {
        for part in &self.parts {
            part.channel.abort();
        }
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_pending())
    }

    #[inline]
    pub(crate) fn has_reply(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_reply())
    }

    pub(crate) fn part(&self, slot: usize) -> Option<&ApBlkChannel> {
        self.parts.get(slot).map(|part| &part.channel)
    }

    pub(in crate::storage_bridge) fn open(
        &self,
        generation: u64,
        slots: &[LeasedPartitionSlot],
        silent: &[usize],
    ) {
        self.generation.store(generation, Ordering::Release);
        for (index, part) in self.parts.iter().enumerate() {
            part.channel.reset();
            *part.usb.lock() = None;
            let disk = slots
                .iter()
                .find(|slot| slot.slot == index)
                .map(|slot| slot.desc.disk_idx);
            let is_silent = disk.is_some_and(|disk| silent.contains(&disk));
            part.state
                .store(if is_silent { LATE } else { OPENS }, Ordering::Relaxed);
            // Another drive than NVMe has no entry.
            *part.disk.lock() = disk.and_then(|disk| OpenDisk::new(disk).ok());
        }
    }

    pub(in crate::storage_bridge) fn late(&self) -> impl Iterator<Item = (usize, usize)> {
        let late = self
            .parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.state.load(Ordering::Relaxed) == LATE);
        late.filter_map(|(slot, part)| Some((slot, part.disk.lock().as_ref()?.index)))
    }

    pub(in crate::storage_bridge) fn open_again(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            let mut disk = part.disk.lock();
            *disk = disk.and_then(|disk| OpenDisk::new(disk.index).ok());
            part.state.store(OPENS, Ordering::Relaxed);
        }
    }

    pub(in crate::storage_bridge) fn opens(&self, disk: usize) -> bool {
        let opens = |part: &Part| part.state.load(Ordering::Relaxed) == OPENS;
        self.parts
            .iter()
            .any(|part| opens(part) && part.disk.lock().is_some_and(|of| of.index == disk))
    }

    pub(in crate::storage_bridge) fn still_late(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(LATE, Ordering::Relaxed);
        }
    }

    pub(in crate::storage_bridge) fn opened(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(OPEN, Ordering::Relaxed);
        }
    }

    pub(crate) fn step(&self) -> bool {
        let generation = self.generation.load(Ordering::Acquire);
        let mut ended = false;
        for (slot, part) in self.parts.iter().enumerate() {
            ended |= part.channel.step(|request, job| {
                let mut disk = part.disk.lock();
                let mut usb = part.usb.lock();
                if part.state.load(Ordering::Relaxed) == OPENS
                    && disk.is_some_and(|disk| nvme::is_silent(disk.index))
                {
                    crate::kprintln!(
                        "[storage] the disk of partition {slot} gives no answer. The service goes on without it."
                    );
                    part.state.store(LATE, Ordering::Relaxed);
                }
                if part.state.load(Ordering::Relaxed) == LATE {
                    return Some(Err(()));
                }
                if let Some(request) = request {
                    *usb = None;
                    match start(generation, slot, request, *disk) {
                        Ok(Started::Nvme(started)) => *job = Some(started),
                        Ok(Started::Usb(reply)) => *usb = Some(reply),
                        Err(reply) => return Some(reply),
                    }
                }
                if let Some(reply) = &*usb {
                    let data = reply.take()?;
                    *usb = None;
                    return Some(data.map(Bytes::from).map_err(|_| ()));
                }
                let Some(job) = job else {
                    return Some(Err(()));
                };
                let (opened, result) = job.poll()?;
                *disk = Some(opened);
                Some(result.map(Bytes::from).map_err(|_| ()))
            });
        }
        ended
    }
}

enum Started {
    Nvme(Job),
    Usb(crate::xhci::Reply),
}

fn start(
    generation: u64,
    slot: usize,
    request: Request,
    disk: Option<OpenDisk>,
) -> Result<Started, Reply> {
    let (offset, len) = match &request {
        Request::Read(offset, len) => (*offset, *len),
        Request::Write(offset, data) => (*offset, data.len()),
        Request::Flush => (0, 512),
    };
    let changes = !matches!(request, Request::Read(..));
    let (index, offset) = LEASES
        .lock()
        .bounds_check_io(generation, slot, offset, len, changes)
        .map_err(|error| {
            if error == CLAIMED_WRITE {
                crate::kprintln!("[storage] fault: {error}. Partition {slot} is read-only now.");
            }
            Err(())
        })?;
    let Some(disk) = disk else {
        if let (Request::Read(..), Some(number)) = (&request, crate::block::usb_number(index)) {
            return Ok(Started::Usb(crate::xhci::read(number, offset, len)));
        }
        // Only NVMe disks accept writes.
        return Err(match request {
            Request::Read(..) => {
                let mut data = vec![0; len];
                let result = crate::block::read_bytes(index, offset, &mut data);
                result.map(|_| data.into()).map_err(|_| ())
            }
            Request::Write(..) => Err(()),
            Request::Flush => Ok(Bytes::new()),
        });
    };
    Ok(Started::Nvme(match request {
        Request::Read(..) => Job::read(disk, vec![(offset, len)]),
        Request::Write(_, data) => Job::write(disk, vec![(offset, len)], data),
        Request::Flush => Job::flush(disk),
    }))
}
