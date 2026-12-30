use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::ext4::OpenFile;
use crate::file_claim::ReadClaim;
use crate::nvme::OpenDisk;
use crate::read_later::read_later;
use crate::start_reads::{Answer, Bytes, StartReads};
use crate::sync::SpinMutex;
use cranos_runtime::block_volume;

use super::lease::OpenImage;

/// The place of the bytes of an image.
#[derive(Clone)]
pub enum ImageSource {
    /// CranOS reads the volume itself.
    Ext4(Arc<SpinMutex<OpenFile>>),
    /// The storage service has the volume.
    Service { vol: String, path: String },
    /// The storage service has the volume, and CranOS reads the blocks of the file itself.
    Disk(Arc<DiskImage>),
}

impl ImageSource {
    /// The data ends at the end of the image.
    pub async fn read(self, offset: u64, len: usize) -> Result<Vec<u8>, &'static str> {
        match self {
            Self::Ext4(file) => read_ext4(file, offset, len, false).await,
            Self::Service { vol, path } => {
                crate::storage_bridge::read_file_later(vol, path, offset, len).await
            }
            Self::Disk(image) => image.read_later(offset, len, false).await,
        }
    }

    pub async fn read_prefetch(self, offset: u64, len: usize) -> Result<Vec<u8>, &'static str> {
        match self {
            Self::Ext4(file) => read_ext4(file, offset, len, true).await,
            Self::Service { vol, path } => {
                crate::storage_bridge::read_file_later(vol, path, offset, len).await
            }
            Self::Disk(image) => image.read_later(offset, len, true).await,
        }
    }

    pub fn prefetch_concurrency(&self) -> usize {
        match self {
            Self::Ext4(file) if file.lock().has_queue() => (crate::nvme::PLACES * 3 / 4).max(4),
            Self::Disk(_) => (crate::nvme::PLACES * 3 / 4).max(4),
            _ => 4,
        }
    }

    // The desktop goes on while the disk reads. The drivers of some disks can only wait.
    pub(super) fn has_queue(&self) -> bool {
        match self {
            Self::Ext4(file) => file.lock().has_queue(),
            Self::Service { .. } | Self::Disk(_) => true,
        }
    }
}

/// An image on a volume of the storage service with the places of its bytes. Each fault of the disk or of the
/// claim leaves the read to the service.
pub struct DiskImage {
    // The claim ends before the lease. An install that waits for the lease can then change the file.
    pub(super) claim: Arc<ReadClaim>,
    pub(super) disk: OpenDisk,
    pub(super) vol: String,
    pub(super) path: String,
    pub(super) _lease: Arc<OpenImage>,
}

impl DiskImage {
    fn places(&self, offset: u64, len: usize) -> Vec<(Option<u64>, usize)> {
        block_volume::places(&self.claim.extents, self.claim.bytes, offset, len)
    }

    async fn read_later(
        self: Arc<Self>,
        offset: u64,
        len: usize,
        use_bulk_queue: bool,
    ) -> Result<Vec<u8>, &'static str> {
        if self.claim.is_safe() {
            let read = read_places(self.disk, self.places(offset, len), use_bulk_queue).await;
            // The file can move after the end of its protection.
            if let Ok(data) = read
                && self.claim.is_safe()
            {
                return Ok(data);
            }
        }
        let (vol, path) = (self.vol.clone(), self.path.clone());
        crate::storage_bridge::read_file_later(vol, path, offset, len).await
    }

    pub(super) fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let read = |dst: &mut [u8]| {
            let mut done = 0;
            for (place, len) in self.places(offset, dst.len()) {
                let part = &mut dst[done..done + len];
                match place {
                    None => part.fill(0),
                    Some(at) => self.disk.read(at, part)?,
                }
                done += len;
            }
            Ok::<_, &'static str>(done)
        };
        if self.claim.is_safe()
            && let Ok(done) = read(dst)
            && self.claim.is_safe()
        {
            return Ok(done);
        }
        crate::storage_bridge::read_file_range(&self.vol, &self.path, offset, dst)
    }
}

async fn read_places(
    mut disk: OpenDisk,
    places: Vec<(Option<u64>, usize)>,
    use_bulk_queue: bool,
) -> Result<Vec<u8>, &'static str> {
    let mut data = Vec::with_capacity(places.iter().map(|place| place.1).sum());
    for (place, len) in places {
        match place {
            None => data.resize(data.len() + len, 0),
            Some(at) if use_bulk_queue => disk.append_bulk_later(at, len, &mut data).await?,
            Some(at) => disk.append_later(at, len, &mut data).await?,
        }
    }
    Ok(data)
}

async fn read_ext4(
    file: Arc<SpinMutex<OpenFile>>,
    offset: u64,
    len: usize,
    use_bulk_queue: bool,
) -> Result<Vec<u8>, &'static str> {
    let (index, places) = read_later(|| file.lock().places(offset, len)).await?;
    if index >= crate::nvme::disk_count() {
        // The drivers of the other disks can only wait.
        let mut data = alloc::vec![0; len];
        let read = file.lock().read_at(offset, &mut data)?;
        data.truncate(read);
        return Ok(data);
    }
    read_places(OpenDisk::new(index)?, places, use_bulk_queue).await
}

pub(super) async fn read_image(
    source: ImageSource,
    start: Option<Arc<StartReads>>,
    offset: u64,
    len: usize,
) -> Result<Bytes, &'static str> {
    if let Some(start) = start {
        loop {
            match start.read(offset, len) {
                Answer::Data(data) => return Ok(data),
                Answer::Soon => cranos_runtime::checkpoint().await,
                Answer::None => break,
            }
        }
    }
    source.read(offset, len).await.map(Bytes::from)
}
