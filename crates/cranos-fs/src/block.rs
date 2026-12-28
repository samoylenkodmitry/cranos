//! Pure-safe block storage traits, in-memory block devices, and partition/sector helpers.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;

use cranos_runtime::disk_look;
use cranos_runtime::kernel_tail_apps_pol_hotpath::compute_raw_sector_read;

/// Geometry and label metadata for one unified block disk (`nvmeN`, `sataN`, `usbN`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDiskInfo {
    /// Stable device name such as `nvme0`, `sata0`, or `usb0`.
    pub name: String,
    /// Logical sector size in bytes (`512` or `4096`).
    pub sector_size: usize,
    /// Total addressable logical sectors on the disk.
    pub total_sectors: u64,
}

/// Synchronous byte-addressed read-only block storage backend.
pub trait BlockReader {
    /// Reads `dst.len()` bytes starting at `byte_offset` into `dst`.
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str>;
}

impl<T: BlockReader + ?Sized> BlockReader for &T {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        (**self).read_bytes(byte_offset, dst)
    }
}

/// Asynchronous byte-addressed read/write/flush block storage backend used by FAT32.
pub trait AsyncBlockIo: Send {
    /// Returns `true` when prior writes must be flushed before issuing a durability commit.
    fn needs_flush(&self) -> bool;

    /// Reads `data.len()` bytes starting at byte offset `at`.
    fn read(
        &mut self,
        at: u64,
        data: &mut [u8],
    ) -> impl Future<Output = Result<(), &'static str>> + Send;

    /// Writes `data` starting at byte offset `at`.
    fn write(
        &mut self,
        at: u64,
        data: &[u8],
    ) -> impl Future<Output = Result<(), &'static str>> + Send;

    /// Flushes volatile drive caches to durable media.
    fn flush(&mut self) -> impl Future<Output = Result<(), &'static str>> + Send;
}

/// Borrowed in-memory byte slice implementing [`BlockReader`].
#[derive(Clone, Copy)]
pub struct SliceBlock<'a>(pub &'a [u8]);

impl BlockReader for SliceBlock<'_> {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        let start = usize::try_from(byte_offset).map_err(|_| "block read offset overflow")?;
        let end = start
            .checked_add(dst.len())
            .ok_or("block read length overflow")?;
        if end > self.0.len() {
            return Err("block read out of bounds");
        }
        dst.copy_from_slice(&self.0[start..end]);
        Ok(())
    }
}

/// Owned in-memory disk image implementing both [`BlockReader`] and [`AsyncBlockIo`].
#[derive(Clone, Debug, Default)]
pub struct MemBlock {
    data: Vec<u8>,
    dirty: bool,
    flushes: u64,
}

impl MemBlock {
    /// Wraps an existing byte vector as an in-memory block device.
    pub fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            dirty: false,
            flushes: 0,
        }
    }

    /// Returns the underlying disk bytes.
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Returns a mutable reference to the underlying disk bytes.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Consumes the in-memory block device and returns its backing buffer.
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// Returns the number of [`AsyncBlockIo::flush`] calls issued so far.
    pub fn flush_count(&self) -> u64 {
        self.flushes
    }
}

impl BlockReader for MemBlock {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        SliceBlock(&self.data).read_bytes(byte_offset, dst)
    }
}

impl AsyncBlockIo for MemBlock {
    fn needs_flush(&self) -> bool {
        self.dirty
    }

    async fn read(&mut self, at: u64, data: &mut [u8]) -> Result<(), &'static str> {
        SliceBlock(&self.data).read_bytes(at, data)
    }

    async fn write(&mut self, at: u64, data: &[u8]) -> Result<(), &'static str> {
        let start = usize::try_from(at).map_err(|_| "block write offset overflow")?;
        let end = start
            .checked_add(data.len())
            .ok_or("block write length overflow")?;
        if end > self.data.len() {
            return Err("block write out of bounds");
        }
        self.data[start..end].copy_from_slice(data);
        self.dirty = true;
        Ok(())
    }

    async fn flush(&mut self) -> Result<(), &'static str> {
        self.dirty = false;
        self.flushes = self.flushes.saturating_add(1);
        Ok(())
    }
}

/// Returns `(part_num, byte_start, byte_len)` for GPT or MBR primary partitions on `reader`.
pub fn disk_partitions(
    reader: &impl BlockReader,
    sector_size: usize,
    total_sectors: u64,
) -> Vec<(usize, u64, u64)> {
    let size = total_sectors.saturating_mul(sector_size as u64);
    let Some(parts) = disk_look::partitions(sector_size, size, |at, bytes| {
        reader.read_bytes(at, bytes).is_ok()
    }) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        out.push((part.part_num, part.byte_start, part.byte_len));
    }
    out
}

/// Reads `count` raw sectors starting at `lba` from `reader` with checked bounds.
pub fn read_raw_sectors(
    reader: &impl BlockReader,
    sector_size: usize,
    total_sectors: u64,
    lba: u64,
    count: usize,
) -> Result<Vec<u8>, &'static str> {
    let Some((byte_off, byte_len)) =
        compute_raw_sector_read(total_sectors, sector_size, lba, count)?
    else {
        return Ok(Vec::new());
    };
    let mut buf = vec![0u8; byte_len];
    reader.read_bytes(byte_off, &mut buf)?;
    Ok(buf)
}
