//! A disk request of a guest. The desktop core polls it between its other work.
use super::background::{self, Request, command};
use super::cpu;
use super::disk::{OpenDisk, locate};
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

type Result<T> = core::result::Result<T, &'static str>;

/// The desktop core waits this long for a new request. Most requests end in this time.
const FIRST_WAIT: u64 = 1_000_000;
/// The desktop core waits this long in each later turn.
const NEXT_WAIT: u64 = 50_000;

/// A job owns its data. The driver never sees the memory of the guest. A guest can stop at any
/// time: the owner drops the job, then the driver drops the late answer.
pub struct Job {
    work: Pin<Box<dyn Future<Output = (OpenDisk, Result<Vec<u8>>)> + Send>>,
    /// The wait of this turn and of each later one.
    wait: u64,
    later: u64,
}

impl Job {
    fn new(work: impl Future<Output = (OpenDisk, Result<Vec<u8>>)> + Send + 'static) -> Self {
        Self {
            work: Box::pin(work),
            wait: FIRST_WAIT,
            later: NEXT_WAIT,
        }
    }

    /// Reads the ranges of the disk in their order.
    pub fn read(mut disk: OpenDisk, ranges: Vec<(u64, usize)>) -> Self {
        Self::new(async move {
            let result = read(&mut disk, &ranges).await;
            (disk, result)
        })
    }

    /// The data can stay in the write cache of the drive until a flush.
    pub fn write(mut disk: OpenDisk, ranges: Vec<(u64, usize)>, data: &[u8]) -> Self {
        let data = data.to_vec();
        Self::new(async move {
            let result = write(&mut disk, &ranges, &data).await;
            (disk, result.map(|_| Vec::new()))
        })
    }

    pub fn flush(mut disk: OpenDisk) -> Self {
        Self::new(async move {
            let result = command(&mut disk, Request::Flush).await;
            if result.is_ok() {
                disk.flushed();
            }
            (disk, result)
        })
    }

    /// The desktop core does other work until the disk answers. No turn waits.
    pub fn without_wait(mut self) -> Self {
        (self.wait, self.later) = (0, 0);
        self
    }

    /// Returns the disk for the next request and the data of a read.
    pub fn poll(&mut self) -> Option<(OpenDisk, Result<Vec<u8>>)> {
        let start = cpu::now_nanos();
        loop {
            let mut context = Context::from_waker(Waker::noop());
            if let Poll::Ready(done) = self.work.as_mut().poll(&mut context) {
                return Some(done);
            }
            if cpu::now_nanos() - start >= self.wait {
                self.wait = self.later;
                return None;
            }
            core::hint::spin_loop();
            background::poll();
        }
    }
}

/// The whole sectors of one command. The request needs `take` bytes after the first `skip` bytes.
struct Span {
    start: u64,
    len: usize,
    skip: usize,
    take: usize,
}

fn span(disk: &OpenDisk, at: u64, len: usize) -> Result<Span> {
    let (controller, _, sector) = locate(disk.index, at, len as u64)?;
    let skip = (at % sector as u64) as usize;
    let limit = controller.max_xfer_bytes / sector * sector;
    if limit == 0 {
        return Err("invalid NVMe transfer limit");
    }
    let whole = (skip + len).next_multiple_of(sector).min(limit);
    Ok(Span {
        start: at - skip as u64,
        len: whole,
        skip,
        take: len.min(whole - skip),
    })
}

async fn read(disk: &mut OpenDisk, ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    for &(mut at, mut len) in ranges {
        while len > 0 {
            let Span { start, len: whole, skip, take } = span(disk, at, len)?;
            let sectors = command(disk, Request::Read { offset: start, len: whole }).await?;
            data.extend_from_slice(&sectors[skip..skip + take]);
            at += take as u64;
            len -= take;
        }
    }
    Ok(data)
}

async fn write(disk: &mut OpenDisk, ranges: &[(u64, usize)], mut data: &[u8]) -> Result<()> {
    for &(mut at, mut len) in ranges {
        while len > 0 {
            let Span { start, len: whole, skip, take } = span(disk, at, len)?;
            let (part, rest) = data.split_at_checked(take).ok_or("invalid NVMe transfer")?;
            let mut sectors;
            // Partial sectors keep their other bytes.
            let part = if take == whole {
                part
            } else {
                sectors = command(disk, Request::Read { offset: start, len: whole }).await?;
                sectors[skip..skip + take].copy_from_slice(part);
                &sectors
            };
            let request = Request::Write { offset: start, data: part, flush: false };
            command(disk, request).await?;
            data = rest;
            at += take as u64;
            len -= take;
        }
    }
    Ok(())
}
