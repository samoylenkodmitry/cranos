//! Writable block grant for one provisioned NVMe namespace. This path
//! never formats media and never interprets guest filesystem structures.
use crate::nvme;
use cranos_runtime::block_volume::{self, HEADER, Id};
use std::sync::Mutex;

static WRITERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub struct Volume {
    disk: usize,
    pub len: u64,
    failed: bool,
}

impl Volume {
    pub fn open(id: Id) -> Result<Self, &'static str> {
        let mut selected = None;
        for disk in 0..nvme::disk_count() {
            let info = nvme::disk_info(disk).ok_or("missing NVMe namespace")?;
            let Some(bytes) = info.total_sectors.checked_mul(info.sector_size as u64) else {
                continue;
            };
            let Some(len) = block_volume::capacity(bytes) else {
                continue;
            };
            if !matches!(info.sector_size, 512 | 4096) {
                continue;
            }
            let mut header = [0; HEADER];
            nvme::read_bytes(disk, 0, &mut header)?;
            if header == id.header(len) && selected.replace((disk, len)).is_some() {
                return Err("duplicate Linux home volume");
            }
        }
        let (disk, len) = selected.ok_or("Linux home volume unavailable")?;
        let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
        if writers.contains(&disk) {
            return Err("Linux home already in use");
        }
        writers.push(disk);
        Ok(Self {
            disk,
            len,
            failed: false,
        })
    }

    pub fn read(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(off) = block_volume::translate(self.len, offset, dst.len()) else {
            return false;
        };
        nvme::read_bytes(self.disk, off, dst).is_ok()
    }

    // NVMe write_bytes waits for namespace flush before acknowledging the
    // write. A failed write leaves the device read-only until the next open.
    pub fn write(&mut self, offset: u64, src: &[u8]) -> bool {
        let Some(off) = block_volume::translate(self.len, offset, src.len()) else {
            return false;
        };
        if !self.failed {
            self.failed = nvme::write_bytes(self.disk, off, src).is_err();
        }
        !self.failed
    }

    pub fn failed(&self) -> bool {
        self.failed
    }
}

impl Drop for Volume {
    fn drop(&mut self) {
        WRITERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&disk| disk != self.disk);
    }
}
