//! Runs a reader of files while the desktop goes on. `cranos_runtime::read_later` has the idea.
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::future::{Future, poll_fn};
use core::pin::{Pin, pin};
use core::task::Poll;

use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    clamp_disk_read_range, read_later_should_settle,
};
use cranos_runtime::read_later::{Answers, Parts, Question, Request};
use cranos_runtime::storage_rpc::VfsMessage;

use crate::nvme::{self, OpenDisk};
use crate::sync::SpinMutex;

/// The desktop core gives this time to a look at a disk in each pass.
const WAIT_NS: u64 = 1_000_000;
/// A change of the boot partition can move data under a reader. The reader starts again this often. Then
/// it waits for the end of the changes.
const RESTARTS: usize = 3;

/// The answers of the reader that runs now. All readers run on the desktop core.
static ANSWERS: SpinMutex<Option<Answers>> = SpinMutex::new(None);

/// Reads a disk for the running reader. `None`: the caller waits for the disk itself.
pub(crate) fn read<'a>(disk: usize, at: u64, out: impl FnOnce() -> &'a mut [u8]) -> Option<Result<(), &'static str>> {
    Some(ANSWERS.lock().as_mut()?.read(disk, at, out()))
}

/// Asks the storage service for the running reader. See [`read`].
pub(crate) fn ask(request: impl FnOnce() -> Request) -> Option<Result<VfsMessage, i16>> {
    Some(ANSWERS.lock().as_mut()?.ask(request()))
}

/// A reader runs now. It can get wrong errors, so nobody keeps its results before its last run.
pub(crate) fn is_reading() -> bool {
    ANSWERS.lock().is_some()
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
    let mut looks: Vec<_> = looks.map(|look| (Box::pin(look), None)).collect();
    poll_fn(|cx| {
        for (look, found) in looks.iter_mut().filter(|(_, found)| found.is_none()) {
            if let Poll::Ready(result) = look.as_mut().poll(cx) {
                *found = Some(result);
            }
        }
        if looks.iter().all(|(_, found)| found.is_some()) { Poll::Ready(()) } else { Poll::Pending }
    })
    .await;
    let mut out = Vec::with_capacity(looks.len());
    for (_, found) in looks {
        if let Some(value) = found {
            out.push(value);
        }
    }
    out
}

/// Ends a read of a disk that gives no answer. The driver keeps its buffer until the disk is done.
async fn unless_silent<T>(disk: usize, read: impl Future<Output = Result<T, &'static str>>) -> Result<T, &'static str> {
    let mut read = pin!(read);
    poll_fn(|cx| match read.as_mut().poll(cx) {
        Poll::Pending if nvme::is_silent(disk) => Poll::Ready(Err("the disk gives no answer")),
        result => result,
    })
    .await
}

async fn run<T>(mut reader: impl FnMut() -> T, skips_silent: bool) -> T {
    let mut restarts = 0;
    let mut writes = crate::fat32::writes();
    // The reader looked at a volume that CranOS writes.
    let mut can_change = false;
    let mut answers = Answers::default();
    loop {
        *ANSWERS.lock() = Some(answers);
        let result = reader();
        answers = ANSWERS.lock().take().unwrap_or_default();
        let open = answers.take_open();
        if open.is_empty() && !(can_change && writes != crate::fat32::writes()) {
            return result;
        }
        drop(result);
        for question in open {
            match question {
                Question::Disk(range) => {
                    let (total_sectors, sector_size) =
                        nvme::disk_info(range.disk).map_or((0, 0), |disk| {
                            (disk.total_sectors, disk.sector_size as u64)
                        });
                    let clamped =
                        clamp_disk_read_range(range.at, range.len, total_sectors, sector_size);
                    can_change |= crate::fat32::holds(range.disk, range.at..clamped.end);
                    let mut data = vec![0; clamped.len];
                    let done = match OpenDisk::new(range.disk) {
                        Ok(mut disk) if skips_silent => {
                            unless_silent(range.disk, disk.read_later(range.at, &mut data)).await
                        }
                        Ok(mut disk) => disk.read_later(range.at, &mut data).await,
                        Err(why) => Err(why),
                    };
                    answers.put_disk(range, done.map(|()| data));
                }
                Question::Service(request) => {
                    let Request { vol, op, arg0, arg1, aux0, aux1, payload } = request.clone();
                    let reply =
                        crate::storage_bridge::execute_vfs2_rpc_async(&vol, false, op, arg0, arg1, aux0, aux1, payload).await;
                    answers.put_service(request, reply);
                }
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
