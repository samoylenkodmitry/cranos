use alloc::string::String;

use cranos_runtime::builder_volumes::BUILDER_CACHE_SERIAL;
use cranos_runtime::sparse_ram_disk::SparseRamDisk;
use cranos_runtime::vtx_virtio::VtxBlkStorage;

use crate::builder_volumes::BuilderScratchDisk;
use crate::svm_mmio::GuestDiskFile;

pub(super) const VTX_WS_BLK_RO_GPA: u64 = 0xD000_1000;
pub(super) const VTX_WS_BLK_RO_GSI: u8 = 5;
pub(super) const VTX_WS_BLK_RW_GPA: u64 = 0xD000_2000;
pub(super) const VTX_WS_BLK_RW_GSI: u8 = 6;
pub(super) const VTX_WS_BLK_CACHE_GSI: u8 = 3;
pub(super) const VTX_WS_BLK_TOOLCHAIN_GSI: u8 = 7;

pub(super) enum RoDisk {
    Empty {
        device_id: [u8; 20],
    },
    Image {
        image: GuestDiskFile,
        device_id: [u8; 20],
    },
}

impl RoDisk {
    pub(super) fn from_path(path: Option<&str>) -> Result<Self, String> {
        let mut device_id = [0u8; 20];
        let tag = b"cranos-virtio-blk";
        device_id[..tag.len()].copy_from_slice(tag);
        match path {
            Some(p) if !p.is_empty() => Ok(Self::Image {
                image: GuestDiskFile::open(p)?,
                device_id,
            }),
            _ => Ok(Self::Empty { device_id }),
        }
    }

    pub(super) fn from_file_with_serial(image: GuestDiskFile, serial: &str) -> Self {
        let mut device_id = [0u8; 20];
        let raw = serial.as_bytes();
        let n = raw.len().min(device_id.len());
        device_id[..n].copy_from_slice(&raw[..n]);
        Self::Image { image, device_id }
    }
}

impl VtxBlkStorage for RoDisk {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Empty { .. } => 0,
            Self::Image { image, .. } => image.size() & !511u64,
        }
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn device_id(&self) -> &[u8; 20] {
        match self {
            Self::Empty { device_id } | Self::Image { device_id, .. } => device_id,
        }
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Empty { .. } => false,
            Self::Image { image, .. } => match image.read_at(offset, dst) {
                Ok(n) if n == dst.len() => true,
                Ok(n) => {
                    dst[n..].fill(0);
                    true
                }
                Err(_) => false,
            },
        }
    }

    fn write_range(&mut self, _offset: u64, _src: &[u8]) -> bool {
        false
    }
}

pub(super) struct CacheDisk {
    disk: BuilderScratchDisk,
    device_id: [u8; 20],
}

impl CacheDisk {
    pub(super) fn new(disk: BuilderScratchDisk) -> Self {
        let mut device_id = [0u8; 20];
        let raw = BUILDER_CACHE_SERIAL.as_bytes();
        let n = raw.len().min(device_id.len());
        device_id[..n].copy_from_slice(&raw[..n]);
        Self { disk, device_id }
    }
}

impl VtxBlkStorage for CacheDisk {
    fn byte_len(&self) -> u64 {
        self.disk.byte_len() & !511u64
    }

    fn is_read_only(&self) -> bool {
        false
    }

    fn device_id(&self) -> &[u8; 20] {
        &self.device_id
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        self.disk.read(offset, dst)
    }

    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool {
        self.disk.write(offset, src)
    }

    fn flush(&mut self) -> bool {
        self.disk.flush()
    }
}

pub(super) struct SparseRwDisk {
    disk: SparseRamDisk,
    device_id: [u8; 20],
}

impl SparseRwDisk {
    pub(super) fn new(disk: SparseRamDisk, id: &str) -> Self {
        let mut device_id = [0u8; 20];
        let raw = id.as_bytes();
        let n = raw.len().min(device_id.len());
        device_id[..n].copy_from_slice(&raw[..n]);
        Self { disk, device_id }
    }

    pub(super) fn as_written_bytes(&self) -> &[u8] {
        self.disk.as_written_bytes()
    }
}

impl VtxBlkStorage for SparseRwDisk {
    fn byte_len(&self) -> u64 {
        self.disk.byte_len()
    }

    fn is_read_only(&self) -> bool {
        false
    }

    fn device_id(&self) -> &[u8; 20] {
        &self.device_id
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        self.disk.read_into(offset, dst)
    }

    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool {
        self.disk.write(offset, src)
    }
}
