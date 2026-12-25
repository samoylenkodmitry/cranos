//! Access to a namespace by its index.
use super::controller::NvmeController;
use super::{NVME_CTRLS, NVME_DISKS, read_later};
use cranos_runtime::nvme_recovery::{Client, Epoch};

type Result<T> = core::result::Result<T, &'static str>;

/// The controller of the disk, the identifier of the namespace and its sector size.
pub(super) fn locate(
    index: usize,
    offset: u64,
    len: u64,
) -> Result<(&'static mut NvmeController, u32, usize)> {
    let disk = unsafe { &*(&raw const NVME_DISKS) }
        .get(index)
        .ok_or("invalid NVMe disk index")?;
    let bytes = disk.total_sectors.saturating_mul(disk.sector_size as u64);
    if offset.checked_add(len).is_none_or(|end| end > bytes) {
        return Err("NVMe request past the end of the disk");
    }
    let controller = unsafe { &mut *(&raw mut NVME_CTRLS) }
        .get_mut(disk.ctrl_idx)
        .ok_or("invalid NVMe controller")?;
    Ok((controller, disk.nsid, disk.sector_size))
}

pub fn read_bytes(index: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
    read_bytes_phys(index, offset, dst.as_mut_ptr() as u64, dst.len())
}

pub fn read_bytes_phys(index: usize, offset: u64, dst_phys: u64, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    // SAFETY: the caller gives this memory to the disk. Its physical address is also its address.
    if let Some(done) = read_later::read(index, offset, || unsafe { core::slice::from_raw_parts_mut(dst_phys as *mut u8, len) }) {
        return done;
    }
    let (controller, nsid, sector) = locate(index, offset, len as u64)?;
    controller.read_bytes_phys(nsid, sector, offset, dst_phys, len)
}

/// The controller can still finish a lost command, or it starts again.
pub fn is_recovering(index: usize) -> bool {
    locate(index, 0, 0).is_ok_and(|(controller, ..)| controller.is_recovering())
}

/// The disk owes an answer for two seconds, or its controller does not work. A look at all disks goes on
/// without this one.
pub fn is_silent(index: usize) -> bool {
    locate(index, 0, 0).is_ok_and(|(controller, ..)| controller.is_silent())
}

/// A disk in use by a filesystem, a guest or a store that keeps state between its requests.
///
/// A controller reset can drop the write cache of the drive. A disk that left the slot can come
/// back with other contents. Each request of an old user fails after that. The user must open the
/// disk again and read its state from the disk.
#[derive(Clone, Copy, Debug)]
pub struct OpenDisk {
    pub index: usize,
    client: Client,
}

fn epoch(index: usize) -> Result<Epoch> {
    Ok(locate(index, 0, 0)?.0.epoch())
}

impl OpenDisk {
    pub fn new(index: usize) -> Result<Self> {
        Ok(Self {
            index,
            client: Client::new(epoch(index)?),
        })
    }

    pub(crate) fn check(&self) -> Result<()> {
        self.check_at(epoch(self.index)?)
    }

    pub(super) fn check_at(&self, epoch: Epoch) -> Result<()> {
        self.client.check(epoch)
    }

    pub(super) fn wrote(&mut self, epoch: Epoch) {
        self.client.wrote(epoch);
    }

    pub(super) fn flushed(&mut self) {
        self.client.flushed();
    }

    /// The drive can hold a write of this user in its cache.
    pub(crate) fn needs_flush(&self) -> bool {
        self.client.needs_flush()
    }

    pub(crate) fn is_recovering(&self) -> bool {
        is_recovering(self.index)
    }

    pub fn read(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.check()?;
        read_bytes(self.index, offset, dst)
    }

    pub fn read_phys(&self, offset: u64, dst_phys: u64, len: usize) -> Result<()> {
        self.check()?;
        read_bytes_phys(self.index, offset, dst_phys, len)
    }

    /// Partial sectors keep their other bytes. The data can stay in the write cache of the drive
    /// until `flush`.
    pub fn write(&mut self, offset: u64, src: &[u8]) -> Result<()> {
        self.check()?;
        if src.is_empty() {
            return Ok(());
        }
        self.wrote(epoch(self.index)?);
        let (controller, nsid, sector) = locate(self.index, offset, src.len() as u64)?;
        controller.write_bytes_bounce(nsid, sector, offset, src)
    }

    pub fn flush(&mut self) -> Result<()> {
        self.check()?;
        let (controller, nsid, _) = locate(self.index, 0, 0)?;
        controller.prepare_sync()?;
        controller.flush_ns(nsid)?;
        self.flushed();
        Ok(())
    }
}
