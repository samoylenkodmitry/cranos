//! A disk request of a guest. The desktop core polls it between its other work.
use super::background::{self, Request, command};
use super::disk::{OpenDisk, locate};
use super::{cpu, pass_time};
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{NvmeJobSpan, plan_nvme_job_span};

type Result<T> = core::result::Result<T, &'static str>;

const FIRST_WAIT: u64 = 1_000_000;
const NEXT_WAIT: u64 = 50_000;

/// The work owns its data. The driver never sees the memory of the guest. A guest can stop at any
/// time: the owner drops the work, then the driver drops the late answer.
pub struct Work<T> {
    work: Pin<Box<dyn Future<Output = T> + Send>>,
    wait: u64,
    later: u64,
}

/// Returns the disk for the next request and the data of a read.
pub type Job = Work<(OpenDisk, Result<Vec<u8>>)>;

impl<T> Work<T> {
    pub fn new(work: impl Future<Output = T> + Send + 'static) -> Self {
        Self {
            work: Box::pin(work),
            wait: FIRST_WAIT,
            later: NEXT_WAIT,
        }
    }

    /// The desktop core does other work until the disk answers. No turn waits.
    pub fn without_wait(mut self) -> Self {
        (self.wait, self.later) = (0, 0);
        self
    }

    /// Returns the result at the end of the work.
    pub fn poll(&mut self) -> Option<T> {
        match poll_for(&mut self.work, self.wait) {
            Poll::Ready(done) => Some(done),
            Poll::Pending => {
                self.wait = self.later;
                None
            }
        }
    }
}

impl Job {
    /// Reads the ranges of the disk in their order.
    pub fn read(mut disk: OpenDisk, ranges: Vec<(u64, usize)>) -> Self {
        Self::new(async move {
            let result = read(&mut disk, &ranges).await;
            (disk, result)
        })
    }

    /// The data can stay in the write cache of the drive until a flush.
    pub fn write(mut disk: OpenDisk, ranges: Vec<(u64, usize)>, data: Vec<u8>) -> Self {
        Self::new(async move {
            let result = write(&mut disk, &ranges, &data).await;
            (disk, result.map(|_| Vec::new()))
        })
    }

    pub fn flush(mut disk: OpenDisk) -> Self {
        Self::new(async move {
            let result = disk.flush_later().await;
            (disk, result.map(|_| Vec::new()))
        })
    }
}

/// Polls work with disk requests until it ends, or for this time. The answers of the disks come in here.
pub fn poll_for<T>(work: &mut Pin<Box<dyn Future<Output = T> + Send + '_>>, wait: u64) -> Poll<T> {
    let _wait = pass_time::disk_wait();
    let start = cpu::now_nanos();
    loop {
        let result = work.as_mut().poll(&mut Context::from_waker(Waker::noop()));
        if result.is_ready() || cpu::now_nanos() - start >= wait {
            return result;
        }
        core::hint::spin_loop();
        background::poll();
    }
}

impl OpenDisk {
    pub async fn read_later(&mut self, offset: u64, data: &mut [u8]) -> Result<()> {
        data.copy_from_slice(&read(self, &[(offset, data.len())]).await?);
        Ok(())
    }

    /// Reads to the end of `data`.
    pub async fn append_later(
        &mut self,
        mut at: u64,
        mut len: usize,
        data: &mut Vec<u8>,
    ) -> Result<()> {
        while len > 0 {
            let NvmeJobSpan {
                start,
                len: whole,
                skip,
                take,
            } = span(self, at, len)?;
            let sectors = command(
                self,
                Request::Read {
                    offset: start,
                    len: whole,
                },
            )
            .await?;
            if data.is_empty() && take == whole {
                *data = sectors;
            } else {
                data.extend_from_slice(&sectors[skip..skip + take]);
            }
            at += take as u64;
            len -= take;
        }
        Ok(())
    }

    pub async fn append_bulk_later(
        &mut self,
        mut at: u64,
        mut len: usize,
        data: &mut Vec<u8>,
    ) -> Result<()> {
        let mut stream = super::bulk::Stream::new(*self);
        let piece = stream.piece()?;
        while len > 0 {
            let NvmeJobSpan {
                start,
                len: whole,
                skip,
                take,
            } = span_with_limit(self, at, len, piece)?;
            let mut ticket = loop {
                if let Some(ticket) = stream.read(start, whole, true)? {
                    break ticket;
                }
                cranos_runtime::checkpoint().await;
            };
            let answer = loop {
                if let Some(res) = ticket.poll() {
                    break res?;
                }
                cranos_runtime::checkpoint().await;
            };
            data.extend_from_slice(&answer.bytes()[skip..skip + take]);
            drop(answer);
            at += take as u64;
            len -= take;
        }
        Ok(())
    }

    /// See [`Self::write`].
    pub async fn write_later(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        write(self, &[(offset, data.len())], data).await
    }

    pub async fn flush_later(&mut self) -> Result<()> {
        command(self, Request::Flush).await?;
        self.flushed();
        Ok(())
    }
}

fn span(disk: &OpenDisk, at: u64, len: usize) -> Result<NvmeJobSpan> {
    let (controller, _, sector) = locate(disk.index, at, len as u64)?;
    plan_nvme_job_span(at, len, sector, controller.max_xfer_bytes)
}

fn span_with_limit(disk: &OpenDisk, at: u64, len: usize, limit: usize) -> Result<NvmeJobSpan> {
    let (controller, _, sector) = locate(disk.index, at, len as u64)?;
    plan_nvme_job_span(at, len, sector, controller.max_xfer_bytes.min(limit))
}

async fn read(disk: &mut OpenDisk, ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
    let mut data = if ranges.len() > 1 {
        let total = ranges
            .iter()
            .fold(0usize, |acc, &(_, l)| acc.saturating_add(l));
        Vec::with_capacity(total)
    } else {
        Vec::new()
    };
    for &(at, len) in ranges {
        disk.append_later(at, len, &mut data).await?;
    }
    Ok(data)
}

async fn write(disk: &mut OpenDisk, ranges: &[(u64, usize)], mut data: &[u8]) -> Result<()> {
    for &(mut at, mut len) in ranges {
        while len > 0 {
            let NvmeJobSpan {
                start,
                len: whole,
                skip,
                take,
            } = span(disk, at, len)?;
            let (part, rest) = data.split_at_checked(take).ok_or("invalid NVMe transfer")?;
            let mut sectors;
            // Partial sectors keep their other bytes.
            let part = if take == whole {
                part
            } else {
                sectors = command(
                    disk,
                    Request::Read {
                        offset: start,
                        len: whole,
                    },
                )
                .await?;
                sectors[skip..skip + take].copy_from_slice(part);
                &sectors
            };
            let request = Request::Write {
                offset: start,
                data: part,
                flush: false,
            };
            command(disk, request).await?;
            data = rest;
            at += take as u64;
            len -= take;
        }
    }
    Ok(())
}
