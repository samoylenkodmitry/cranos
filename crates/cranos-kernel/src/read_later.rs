//! Runs a reader of files while the desktop goes on. `cranos_runtime::read_later` has the idea.
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::{Future, poll_fn};
use core::pin::{Pin, pin};
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::Poll;

use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    clamp_disk_read_range, read_later_should_settle,
};
use cranos_runtime::read_later::{Answers, Parts, Question, Range, Request};
use cranos_runtime::storage_rpc::VfsMessage;

use crate::nvme::{self, OpenDisk};
use crate::sync::SpinMutex;

const WAIT_NS: u64 = 1_000_000;
const RESTARTS: usize = 3;

static ANSWERS: SpinMutex<Option<Answers>> = SpinMutex::new(None);
static READING: AtomicBool = AtomicBool::new(false);

pub(crate) fn read<'a>(
    disk: usize,
    at: u64,
    out: impl FnOnce() -> &'a mut [u8],
) -> Option<Result<(), &'static str>> {
    if !READING.load(Ordering::Acquire) {
        return None;
    }
    Some(ANSWERS.lock().as_mut()?.read(disk, at, out()))
}

pub(crate) fn ask(request: impl FnOnce() -> Request) -> Option<Result<VfsMessage, i16>> {
    if !READING.load(Ordering::Acquire) {
        return None;
    }
    Some(ANSWERS.lock().as_mut()?.ask(request()))
}

/// The number of errors of this look so far, see [`Answers::failures`]. `None`: no look runs.
pub(crate) fn failures() -> Option<usize> {
    if !READING.load(Ordering::Acquire) {
        return None;
    }
    Some(ANSWERS.lock().as_ref()?.failures())
}

pub(crate) fn is_reading() -> bool {
    READING.load(Ordering::Acquire)
}

/// Runs a reader without a wait for a disk. The reader only reads: it can run many times.
pub async fn read_later<T>(reader: impl FnMut() -> T) -> T {
    run(reader, false).await
}

/// The same for a look at many disks. A silent disk gives an error to the reader, so the look goes on with
/// the others. See [`nvme::is_silent`].
pub async fn look_later<T>(reader: impl FnMut() -> T) -> T {
    run(reader, true).await
}

/// Runs looks at the same time. Returns their results in the same order.
pub async fn all<F: Future>(looks: impl Iterator<Item = F>) -> Vec<F::Output> {
    let mut pinned = Vec::with_capacity(looks.size_hint().0);
    for look in looks {
        pinned.push((Box::pin(look), None));
    }
    poll_fn(|cx| {
        for (look, found) in pinned.iter_mut().filter(|(_, found)| found.is_none()) {
            if let Poll::Ready(result) = look.as_mut().poll(cx) {
                *found = Some(result);
            }
        }
        if pinned.iter().all(|(_, found)| found.is_some()) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    let mut out = Vec::with_capacity(pinned.len());
    for (_, found) in pinned {
        if let Some(value) = found {
            out.push(value);
        }
    }
    out
}

async fn unless_silent<T>(
    disk: usize,
    read: impl Future<Output = Result<T, &'static str>>,
) -> Result<T, &'static str> {
    let mut read = pin!(read);
    poll_fn(|cx| match read.as_mut().poll(cx) {
        Poll::Pending if nvme::is_silent(disk) => Poll::Ready(Err("the disk gives no answer")),
        result => result,
    })
    .await
}

async fn read_disk_range(
    range: Range,
    skips_silent: bool,
) -> (Range, bool, Result<Vec<u8>, &'static str>) {
    let (total_sectors, sector_size) = nvme::disk_info(range.disk)
        .map_or((0, 0), |disk| (disk.total_sectors, disk.sector_size as u64));
    let clamped = clamp_disk_read_range(range.at, range.len, total_sectors, sector_size);
    let holds = crate::fat32::holds(range.disk, range.at..clamped.end);
    let mut data = Vec::with_capacity(clamped.len);
    let done = match OpenDisk::new(range.disk) {
        Ok(mut disk) if skips_silent => {
            unless_silent(
                range.disk,
                disk.append_later(range.at, clamped.len, &mut data),
            )
            .await
        }
        Ok(mut disk) => disk.append_later(range.at, clamped.len, &mut data).await,
        Err(why) => Err(why),
    };
    (range, holds, done.map(|()| data))
}

async fn run_service_request(request: &Request) -> Result<VfsMessage, i16> {
    crate::storage_bridge::execute_vfs2_rpc_async(
        &request.vol,
        false,
        request.op,
        request.arg0,
        request.arg1,
        request.aux0,
        request.aux1,
        request.payload.clone(),
    )
    .await
}

async fn run<T>(mut reader: impl FnMut() -> T, skips_silent: bool) -> T {
    let mut restarts = 0;
    let mut writes = crate::fat32::writes();
    // The reader looked at a volume that CranOS writes.
    let mut can_change = false;
    let mut answers = Answers::default();
    loop {
        {
            let mut guard = ANSWERS.lock();
            *guard = Some(answers);
            READING.store(true, Ordering::Release);
        }
        let result = reader();
        answers = {
            let mut guard = ANSWERS.lock();
            READING.store(false, Ordering::Release);
            guard.take().unwrap_or_default()
        };
        let open = answers.take_open();
        if open.is_empty() && !(can_change && writes != crate::fat32::writes()) {
            return result;
        }
        drop(result);
        if open.len() == 1 {
            match open.into_iter().next().unwrap() {
                Question::Disk(range) => {
                    let (range, holds, data) = read_disk_range(range, skips_silent).await;
                    can_change |= holds;
                    answers.put_disk(range, data);
                }
                Question::Service(request) => {
                    let reply = run_service_request(&request).await;
                    answers.put_service(request, reply);
                }
            }
        } else {
            let mut disks = Vec::new();
            let mut services = Vec::new();
            for question in open {
                match question {
                    Question::Disk(range) => disks.push(range),
                    Question::Service(request) => services.push(request),
                }
            }
            if !disks.is_empty() {
                for (range, holds, data) in all(disks
                    .into_iter()
                    .map(|range| read_disk_range(range, skips_silent)))
                .await
                {
                    can_change |= holds;
                    answers.put_disk(range, data);
                }
            }
            for request in services {
                let reply = run_service_request(&request).await;
                answers.put_service(request, reply);
            }
        }
        if can_change && writes != crate::fat32::writes() {
            restarts += 1;
            if read_later_should_settle(restarts, RESTARTS) {
                crate::fat32::settled().await;
            }
            (answers, writes) = (Answers::default(), crate::fat32::writes());
        }
    }
}

/// Reads a whole file of a Linux disk. The memory holds one part of it twice.
pub async fn ext4_file(path: &str, limit: usize) -> Result<Vec<u8>, &'static str> {
    let mut file = read_later(|| crate::ext4::OpenFile::open(path)).await?;
    let mut parts = Parts::new(file.size(), limit)?;
    while let Some((at, part)) = parts.next_part() {
        let read = read_later(|| file.read_at(at, part)).await?;
        parts.took(read)?;
    }
    Ok(parts.bytes)
}

/// A look at the disks for a window. A new one replaces it.
pub struct Look<T>(Option<Pin<Box<dyn Future<Output = T> + Send>>>);

impl<T> Look<T> {
    pub const fn new() -> Self {
        Self(None)
    }

    pub fn start(&mut self, work: impl Future<Output = T> + Send + 'static) {
        self.0 = Some(Box::pin(work));
    }

    pub fn is_running(&self) -> bool {
        self.0.is_some()
    }

    pub fn poll(&mut self) -> Option<T> {
        match nvme::poll_for(self.0.as_mut()?, WAIT_NS) {
            Poll::Ready(found) => {
                self.0 = None;
                Some(found)
            }
            Poll::Pending => None,
        }
    }
}
