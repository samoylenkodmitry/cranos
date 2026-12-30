use core::future::Future;
use core::pin::pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_fs::block::{AsyncBlockIo, BlockReader};
use cranos_fs::fat32::Fat32Volume;

use crate::nvme::{self, OpenDisk};

pub(super) type Result<T> = core::result::Result<T, &'static str>;

pub(super) static REVISION: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
pub(super) const FINISH_NS: u64 = 30_000_000_000;

pub(crate) fn writes() -> u64 {
    WRITES.load(Ordering::Acquire)
}

pub(crate) fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

pub(super) struct NvmeDisk(pub(super) usize);

impl BlockReader for NvmeDisk {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<()> {
        nvme::read_bytes(self.0, byte_offset, dst)
    }
}

pub(super) struct Io {
    disk: OpenDisk,
    index: usize,
    now: bool,
}

impl Io {
    pub(super) fn new(volume: &Fat32Volume, now: bool) -> Result<Self> {
        Ok(Self {
            disk: OpenDisk::new(volume.disk_idx)?,
            index: volume.disk_idx,
            now,
        })
    }
}

impl AsyncBlockIo for Io {
    async fn read(&mut self, at: u64, data: &mut [u8]) -> Result<()> {
        if self.now {
            nvme::read_bytes(self.index, at, data)
        } else {
            self.disk.read_later(at, data).await
        }
    }

    async fn write(&mut self, at: u64, data: &[u8]) -> Result<()> {
        WRITES.fetch_add(1, Ordering::AcqRel);
        let done = if self.now {
            self.disk.write(at, data)
        } else {
            self.disk.write_later(at, data).await
        };
        WRITES.fetch_add(1, Ordering::AcqRel);
        done
    }

    async fn flush(&mut self) -> Result<()> {
        if self.now {
            self.disk.flush()
        } else {
            self.disk.flush_later().await
        }
    }

    fn needs_flush(&self) -> bool {
        self.disk.needs_flush()
    }
}

pub(super) fn now<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    match pin!(work).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => Err("the boot disk is busy"),
    }
}
