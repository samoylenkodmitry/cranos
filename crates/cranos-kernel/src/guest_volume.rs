//! Writable block grant for one provisioned NVMe namespace or verified GPT partition.
//! This path never formats media and never interprets guest filesystem structures.
use crate::nvme;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::{Id, Reservations, VolumeRange, discover_unique_volume};

static WRITERS: SpinMutex<Reservations> = SpinMutex::new(Reservations::new());

pub struct Volume {
    range: VolumeRange,
    pub len: u64,
    failed: bool,
}

impl Volume {
    pub fn open(id: Id) -> Result<Self, &'static str> {
        let count = nvme::disk_count();
        let mut disks = Vec::with_capacity(count);
        for disk in 0..count {
            let info = nvme::disk_info(disk).ok_or("missing NVMe namespace")?;
            disks.push((info.sector_size, info.total_sectors));
        }
        let range = discover_unique_volume(id, &disks, nvme::read_bytes)?;
        WRITERS.lock().acquire(range)?;
        Ok(Self {
            range,
            len: range.len,
            failed: false,
        })
    }

    pub fn read(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(off) = self.range.translate(offset, dst.len()) else {
            return false;
        };
        nvme::read_bytes(self.range.disk, off, dst).is_ok()
    }

    // NVMe write_bytes waits for namespace flush before acknowledging the
    // write. A failed write leaves the device read-only until the next open.
    pub fn write(&mut self, offset: u64, src: &[u8]) -> bool {
        let Some(off) = self.range.translate(offset, src.len()) else {
            return false;
        };
        if !self.failed {
            self.failed = nvme::write_bytes(self.range.disk, off, src).is_err();
        }
        !self.failed
    }

    pub fn failed(&self) -> bool {
        self.failed
    }
}

impl Drop for Volume {
    fn drop(&mut self) {
        WRITERS.lock().release(self.range);
    }
}
