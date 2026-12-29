use cranos_runtime::virtual_nvme::{NVME_SECTOR_BYTES, NvmeBackend};

use super::disk_set::UefiDiskSet;
use super::image_reads::Blocks;
use crate::kprintln;
use crate::mem;

impl NvmeBackend for UefiDiskSet {
    fn total_sectors(&self) -> u64 {
        self.namespaces.first().map_or(0, |disk| disk.total_sectors)
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        self.read_ns_sectors(1, lba, dst)
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        self.write_ns_sectors(1, lba, src)
    }

    fn namespace_count(&self) -> u32 {
        self.namespaces.len().max(1) as u32
    }

    fn namespace_sectors(&self, nsid: u32) -> u64 {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].total_sectors
        } else {
            0
        }
    }

    fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].read_sectors(lba, dst, Blocks::Later)
        } else {
            false
        }
    }

    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            let sectors = (src.len() as u64) / NVME_SECTOR_BYTES;
            match self.namespaces[(nsid - 1) as usize].write_sectors_budgeted(
                lba,
                src,
                &mut self.budget,
                Blocks::Later,
            ) {
                Ok(()) => true,
                Err(_) if self.namespaces[(nsid - 1) as usize].image.missing => false,
                Err(reason) => {
                    if self.budget.record_reject(nsid, lba, sectors, reason) {
                        kprintln!(
                            "[uefi] CoW write rejected (nsid={} lba={} sectors={} reason={} used={}/{} pages, slab={} MiB, heap_free={} MiB)",
                            nsid,
                            lba,
                            sectors,
                            reason.as_str(),
                            self.budget.used_pages(),
                            self.budget.max_pages(),
                            self.budget.slab_bytes() / (1024 * 1024),
                            mem::heap_free_bytes() / (1024 * 1024),
                        );
                    }
                    false
                }
            }
        } else {
            false
        }
    }

    fn take_missing(&mut self) -> bool {
        self.namespaces
            .iter_mut()
            .any(|disk| core::mem::take(&mut disk.image.missing))
    }

    fn deallocate_ns_sectors(&mut self, nsid: u32, lba: u64, sector_count: u32) -> bool {
        let Some(disk) = (nsid as usize)
            .checked_sub(1)
            .and_then(|at| self.namespaces.get_mut(at))
        else {
            return false;
        };
        let bytes = u64::from(sector_count) * NVME_SECTOR_BYTES;
        disk.cow
            .drop_range(lba * NVME_SECTOR_BYTES, bytes, &mut self.budget);
        true
    }
}
