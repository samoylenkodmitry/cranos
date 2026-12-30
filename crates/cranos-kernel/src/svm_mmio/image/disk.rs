use alloc::string::String;
use alloc::sync::Arc;

use crate::blk_channel::ApBlkChannel;
use crate::file_claim::ReadClaim;
use crate::nvme::{OpenDisk, Work};
use crate::start_reads::{Bytes, StartReads};

use super::super::blk::BlkBacking;
use super::lease::OpenImage;
use super::source::{DiskImage, ImageSource, read_image};

/// Read-only guest disk image opened from either host `ext4` (`vol0:/cranos/*.img`)
/// or an active `storage-service` filesystem (e.g. `/ntfs2/cranos/images/pkg_*.img`).
pub struct GuestDiskFile {
    pub(super) source: ImageSource,
    pub(super) len: u64,
    // The path with the volume, like `/vol0/cranos/first.img`. `None`: no program starts from this image.
    pub(super) path: Option<String>,
    // The reads of a program that starts.
    pub(super) start: Option<Arc<StartReads>>,
    pub(super) lease: Option<Arc<OpenImage>>,
}

impl GuestDiskFile {
    pub fn size(&self) -> u64 {
        self.len
    }

    /// The volume of the storage service with this image. `None`: the volume belongs to CranOS.
    pub fn service_volume(&self) -> Option<&str> {
        match &self.source {
            ImageSource::Ext4(_) => None,
            ImageSource::Service { vol, .. } => Some(vol),
            ImageSource::Disk(image) => Some(&image.vol),
        }
    }

    /// Read from the same file that backs this guest, including storage-service images.
    pub fn snapshot_image(&mut self) -> Option<cranos_runtime::vm_snapshot::SnapshotImage> {
        let mut sb = [0u8; 1024];
        if self.read_at(1024, &mut sb).ok()? != sb.len() {
            return None;
        }
        cranos_runtime::vm_snapshot::SnapshotImage::from_ext4(self.size(), &sb)
    }

    /// The storage service has its own requests to the disk. They wait for a recovery there.
    pub fn is_recovering(&self) -> bool {
        match &self.source {
            ImageSource::Ext4(file) => file.lock().is_recovering(),
            ImageSource::Service { .. } => false,
            ImageSource::Disk(image) => image.disk.is_recovering(),
        }
    }

    /// Reads for a guest while the desktop goes on. The data ends at the end of the image.
    pub fn read_later(&self, offset: u64, len: usize) -> Work<Result<Bytes, &'static str>> {
        if let Some(start) = &self.start {
            start.note(offset, len);
        }
        Work::new(read_image(
            self.source.clone(),
            self.start.clone(),
            offset,
            len,
        ))
    }

    /// A program starts from this image. CranOS reads the parts of its last start before it needs them.
    /// `program` tells the programs of one image apart.
    pub async fn begin_start(&mut self, program: u64) {
        self.find_places().await;
        if let Some(path) = &self.path
            && self.source.has_queue()
        {
            self.start = StartReads::begin(self.source.clone(), path, self.len, program)
                .await
                .map(Arc::new);
        }
    }

    // The storage service reads one part at a time. CranOS asks it for the places of the image, so the program
    // gets the speed of the disk. Without the places the service goes on with the reads.
    async fn find_places(&mut self) {
        let (ImageSource::Service { vol, path }, Some(lease)) = (&self.source, &self.lease) else {
            return;
        };
        let claim = match ReadClaim::take(vol, path, self.len).await {
            Ok(claim) => claim,
            Err(reason) => {
                crate::kprintln!("[start] the storage service reads {path}: {reason}");
                return;
            }
        };
        // The drivers of the other disks can only wait.
        if let Ok(disk) = OpenDisk::new(claim.disk) {
            let parts = claim.extents.len();
            crate::kprintln!("[start] CranOS reads {path} itself, {parts} parts");
            let (vol, path, _lease) = (vol.clone(), path.clone(), lease.clone());
            self.source = ImageSource::Disk(Arc::new(DiskImage {
                claim,
                disk,
                vol,
                path,
                _lease,
            }));
        }
    }

    /// The disk of a guest that runs on its own cores. The desktop core answers each request in `channel`, except
    /// for data that is in the memory already.
    pub fn proxy<'a>(&self, channel: &'a ApBlkChannel, waits: bool) -> BlkBacking<'a> {
        BlkBacking::ApProxy {
            len: self.len,
            channel,
            start: self.start.clone(),
            waits,
        }
    }

    /// One step of the desktop core for the reads of a start. `picture` is the time of the first picture.
    /// Returns true after a piece of the image came.
    pub fn step_start(&self, picture: Option<u64>) -> bool {
        self.start.as_ref().is_some_and(|start| start.step(picture))
    }

    /// The caller waits for the disk.
    pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        match &self.source {
            ImageSource::Ext4(file) => file.lock().read_at(offset, dst),
            ImageSource::Service { vol, path } => {
                crate::storage_bridge::read_file_range(vol, path, offset, dst)
            }
            ImageSource::Disk(image) => image.read_at(offset, dst),
        }
    }
}
