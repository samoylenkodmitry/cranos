use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::blk_channel::ApBlkChannel;
use crate::ext4::OpenFile;
use crate::file_claim::ReadClaim;
use crate::nvme::{OpenDisk, Work};
use crate::read_later::read_later;
use crate::start_reads::{Answer, Bytes, StartReads};
use crate::sync::SpinMutex;
use cranos_runtime::block_volume;
use cranos_runtime::image_lease::ImageLeases;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    extract_valid_img_name, write_ext4_image_path_into, write_storage_image_path_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_joined_5, format_mmio_image_err, format_mmio_op_stat_failed_err,
    format_mmio_op_stat_status_err,
};

use super::blk::BlkBacking;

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
    fn has_queue(&self) -> bool {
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
    claim: Arc<ReadClaim>,
    disk: OpenDisk,
    vol: String,
    path: String,
    _lease: Arc<OpenImage>,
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

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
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

/// Read-only guest disk image opened from either host `ext4` (`vol0:/cranos/*.img`)
/// or an active `storage-service` filesystem (e.g. `/ntfs2/cranos/images/pkg_*.img`).
pub struct GuestDiskFile {
    source: ImageSource,
    len: u64,
    // The path with the volume, like `/vol0/cranos/first.img`. `None`: no program starts from this image.
    path: Option<String>,
    // The reads of a program that starts.
    start: Option<Arc<StartReads>>,
    lease: Option<Arc<OpenImage>>,
}

static IMAGES: SpinMutex<ImageLeases> = SpinMutex::new(ImageLeases::new());

// The path of an image that a guest reads. No install replaces the file while this value lives.
struct OpenImage(String);

impl OpenImage {
    fn new(svc_path: String) -> Result<Self, String> {
        IMAGES.lock().open(&svc_path)?;
        Ok(Self(svc_path))
    }
}

impl Drop for OpenImage {
    fn drop(&mut self) {
        IMAGES.lock().close(&self.0);
    }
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

async fn read_image(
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

/// The right of one install to replace an image. No guest opens the image while this value lives.
pub struct ImageReplacement(u64);

impl ImageReplacement {
    pub fn new(svc_path: &str) -> Result<Self, String> {
        let id = getrandom::u64().map_err(|_| "no random number for the install")?;
        IMAGES.lock().replace(svc_path, id)?;
        Ok(Self(id))
    }

    pub fn id(&self) -> u64 {
        self.0
    }
}

impl Drop for ImageReplacement {
    fn drop(&mut self) {
        IMAGES.lock().end_replace(self.0);
    }
}

impl GuestDiskFile {
    pub fn ext4(file: OpenFile) -> Self {
        Self {
            len: file.size(),
            source: ImageSource::Ext4(Arc::new(SpinMutex::new(file))),
            path: None,
            start: None,
            lease: None,
        }
    }

    pub fn ext4_with_path(file: OpenFile, path: &str) -> Self {
        let path = Some(file.path_with_volume(path));
        Self {
            path,
            ..Self::ext4(file)
        }
    }

    /// Opens a guest container image path, falling back to `storage-service` `/<vol>/cranos/images/`.
    pub fn open(path: &str) -> Result<Self, String> {
        Self::open_checked(path, None)
    }

    /// Opens an image while the desktop goes on. See [`Self::open`].
    pub async fn open_later(path: &str) -> Result<Self, String> {
        let mut file = read_later(|| Self::open(path)).await?;
        file.find_places().await;
        Ok(file)
    }

    /// Opens a guest container image path while preserving ext4 I/O errors, `storage-service`
    /// `OP_STAT` failures, and unavailable-storage diagnostics instead of misreporting them as a
    /// confirmed missing image.
    pub fn open_checked(path: &str, storage_err: Option<&str>) -> Result<Self, String> {
        let ext4_err = match OpenFile::open(path) {
            Ok(file) => {
                let path = Some(file.path_with_volume(path));
                return Ok(Self {
                    path,
                    ..Self::ext4(file)
                });
            }
            Err(err) => err,
        };
        let ext4_confirmed_absent = matches!(
            ext4_err,
            "path not found" | "path not found on any mounted ext4 volume"
        );
        let no_ext4_volumes = ext4_err == "no ext4 NVMe volumes mounted";
        if !ext4_confirmed_absent && !no_ext4_volumes {
            return Err(format_joined_5(
                "cannot open container image ",
                path,
                ": ",
                ext4_err,
                "",
            ));
        }
        let img_name = extract_valid_img_name(path);
        let snap = crate::storage_bridge::snapshot_status();
        let mut storage_uncertain: Option<String> = None;
        let mut probed_any_storage_partition = false;
        let mut path_buf = String::with_capacity(64);
        let mut alt_path = String::with_capacity(64);

        for p in &snap.partitions {
            if p.esp {
                continue;
            }
            match p.owner {
                "storage_service" => {
                    let Some(img_name) = img_name else {
                        continue;
                    };
                    if !crate::storage_bridge::is_service_ready() {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(format_joined_3(
                                "storage-service not ready for volume '",
                                &p.vol,
                                "'",
                            ));
                        }
                        continue;
                    }
                    probed_any_storage_partition = true;
                    write_storage_image_path_into(&mut path_buf, &p.vol, img_name);
                    match crate::storage_bridge::execute_vfs2_rpc(
                        &p.vol,
                        false,
                        cranos_runtime::vfs_bridge::OP_STAT,
                        0,
                        0,
                        0,
                        0,
                        path_buf.as_bytes().to_vec(),
                    ) {
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_OK
                                && (rep.arg1 & cranos_runtime::vfs_bridge::FLAG_IS_DIR) == 0
                                && rep.arg0 > 0 =>
                        {
                            let svc_path = core::mem::take(&mut path_buf);
                            return Ok(Self {
                                lease: Some(Arc::new(OpenImage::new(svc_path.clone())?)),
                                source: ImageSource::Service {
                                    vol: p.vol.clone(),
                                    path: svc_path.clone(),
                                },
                                len: rep.arg0,
                                path: Some(svc_path),
                                start: None,
                            });
                        }
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_ENOENT
                                || rep.status == cranos_runtime::vfs_bridge::STATUS_ENOTDIR => {}
                        Ok(rep) if rep.status == cranos_runtime::vfs_bridge::STATUS_OK => {
                            if storage_uncertain.is_none() {
                                storage_uncertain = Some(format_joined_3(
                                    "storage-service path '",
                                    &path_buf,
                                    "' is not a regular non-empty image",
                                ));
                            }
                        }
                        Ok(rep) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain =
                                    Some(format_mmio_op_stat_status_err(&path_buf, rep.status));
                            }
                        }
                        Err(st) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain =
                                    Some(format_mmio_op_stat_failed_err(&path_buf, st));
                            }
                        }
                    }
                }
                "storage_mounting" | "unmounting" => {
                    if storage_uncertain.is_none() {
                        let why = crate::storage_bridge::why_silent(&p.vol);
                        storage_uncertain = Some(why.unwrap_or_else(|| {
                            format_joined_5("volume '", &p.vol, "' is ", p.owner, "")
                        }));
                    }
                }
                _ => {
                    if p.fs != "ext4" {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(format_joined_5(
                                "volume '",
                                &p.vol,
                                "' (",
                                &p.fs,
                                ") is not mounted by storage-service",
                            ));
                        }
                    } else if let Some(img_name) = img_name {
                        write_storage_image_path_into(&mut path_buf, &p.vol, img_name);
                        write_ext4_image_path_into(&mut alt_path, &p.vol, img_name);
                        alt_path.push_str(".img");
                        match OpenFile::open(&alt_path) {
                            Ok(_) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(format_joined_3(
                                        "storage-service is unavailable for '",
                                        &path_buf,
                                        "'",
                                    ));
                                }
                            }
                            Err("path not found")
                            | Err("path not found on any mounted ext4 volume") => {}
                            Err(err) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(format_joined_5(
                                        "cannot probe '",
                                        &alt_path,
                                        "': ",
                                        err,
                                        "",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(reason) = storage_uncertain {
            return Err(format_mmio_image_err(
                "unavailable",
                path,
                &reason,
                storage_err,
            ));
        }
        if no_ext4_volumes && !probed_any_storage_partition {
            return Err(format_mmio_image_err(
                "lookup unavailable",
                path,
                ext4_err,
                storage_err,
            ));
        }
        Err(format_joined_3("container image not found: ", path, ""))
    }

    /// Opens an image to read a few files in it, for example the picture of a program. The App
    /// Installer writes its images to `cranos/images`. The desktop reads this folder itself until the
    /// storage service holds the volume. A guest needs [`Self::open`], because the service can take
    /// the volume while the guest runs.
    pub fn look(path: &str) -> Result<Self, String> {
        Self::open(path)
            .or_else(|reason| Self::look_itself(path).ok().map(Self::ext4).ok_or(reason))
    }

    /// Returns `true` when only the storage service can tell if this image is there. A disk without a
    /// known file system holds no image.
    pub fn needs_service(path: &str) -> bool {
        Self::look_itself(path).is_err_and(|unread| unread)
    }

    fn look_itself(path: &str) -> Result<OpenFile, bool> {
        let name = path.rsplit('/').next().unwrap_or(path);
        let mut unread = false;
        let mut ext4_path = String::with_capacity(64);
        for p in crate::storage_bridge::snapshot_status().partitions {
            if p.esp || p.fs == "unknown" {
                continue;
            }
            if p.owner != "host_ro" || p.fs != "ext4" {
                unread = true;
                continue;
            }
            write_ext4_image_path_into(&mut ext4_path, &p.vol, name);
            match OpenFile::open(&ext4_path) {
                Ok(file) => return Ok(file),
                Err(reason) => unread |= !reason.starts_with("path not found"),
            }
        }
        Err(unread)
    }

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

    /// The storage service reads one part at a time. CranOS asks it for the places of the image, so the program
    /// gets the speed of the disk. Without the places the service goes on with the reads.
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
