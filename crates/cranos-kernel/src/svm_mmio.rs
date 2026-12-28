//! Guest MMIO trap decoding (`VMEXIT_NPF = 0x400`) for AMD `SVM` micro-VMs.
//!
//! Provides a bounds-checked 4-level x86-64 guest page-table walker, minimal xAPIC,
//! I/O APIC, and AMD FCH PM stubs, and VirtIO 1.2 `virtio-mmio` v2 split-virtqueue devices:
//! - `0xD000_0000`: `virtio-console` (device ID `3`, RX queue `0`, TX queue `1`)
//! - `0xD000_1000`: read-only `virtio-blk` (device ID `2`, queue `0`, `VIRTIO_BLK_F_RO`)
//! - `0xD000_2000`: optional read-write `virtio-blk` workspace disk (device ID `2`, queue `0`)
//! - `0xD000_4000`: optional writable block volume (IRQ 3)

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::ext4::OpenFile;
use crate::npt::NptTable;
use crate::nvme::{OpenDisk, Work};
use crate::read_later::read_later;
use crate::start_reads::{Answer, Bytes, StartReads};
use crate::storage_bridge::Service;
use crate::svm::GuestRegs;
use crate::sync::SpinMutex;
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::Access;
use cranos_runtime::image_lease::ImageLeases;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    MmioInsnKind, decode_le_u32_batch, decode_mmio_insn, extract_valid_img_name,
    mmio_extract_subword, mmio_shift_subword, write_ext4_image_path_into,
    write_storage_image_path_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_joined_5, format_mmio_image_err, format_mmio_op_stat_failed_err,
    format_mmio_op_stat_status_err,
};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::render;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::storage_service::{
    LeasedPartitionSlot, MAX_STORAGE_PARTITIONS, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
};
use cranos_runtime::venus_bridge::VenusBridge;
use cranos_runtime::virtio_balloon::{
    BALLOON_NUM_QUEUES, BALLOON_VQ_DEFLATE, BALLOON_VQ_INFLATE, BALLOON_VQ_REPORTING,
    BalloonTracker, VIRTIO_BALLOON_FEATURES_LO, VIRTIO_DEV_BALLOON,
};
use cranos_runtime::vm_snapshot::{LapicSnapshot, VirtioDevSnapshot};

mod blk;
mod device;
mod render_queue;
mod venus_queue;

pub use crate::blk_channel::ApBlkChannel;
pub use blk::BlkBacking;
use blk::{BlkDevice, Counters};
use device::{
    MAX_QUEUE_SIZE, QUEUE_NOTIFY, SplitQueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev,
    ensure_used_ring,
};

/// Base GPA of the `virtio-console` MMIO v2 register window.
pub const VIRTIO_MMIO_BASE: u64 = 0xD000_0000;
const VIRTIO_CON_END: u64 = VIRTIO_MMIO_BASE + 0x200;
/// Base GPA of the read-only `virtio-blk` MMIO v2 register window.
pub const VIRTIO_BLK_MMIO_BASE: u64 = 0xD000_1000;
const VIRTIO_BLK_END: u64 = VIRTIO_BLK_MMIO_BASE + 0x200;
/// Base GPA of the read-write workspace `virtio-blk` MMIO v2 register window.
pub const VIRTIO_BLK_RW_MMIO_BASE: u64 = 0xD000_2000;
const VIRTIO_BLK_RW_END: u64 = VIRTIO_BLK_RW_MMIO_BASE + 0x200;
const VOLUME_BASE: u64 = 0xD000_4000;
const VOLUME_END: u64 = VOLUME_BASE + 0x200;

pub(crate) const RENDER_BASE: u64 = 0xD000_3000;
const RENDER_END: u64 = RENDER_BASE + 0x200;
/// Base GPA of the GPU-service micro-VM `virtio-console` control stream (`IRQ 3`).
pub const GPU_CTRL_BASE: u64 = 0xD000_5000;
const GPU_CTRL_END: u64 = GPU_CTRL_BASE + 0x200;
/// Base GPA of the opt-in VR app-guest `virtio-console` `"CVRB"` VR session bus (`IRQ 3`).
pub const VR_BUS_BASE: u64 = 0xD000_6000;
const VR_BUS_END: u64 = VR_BUS_BASE + 0x200;
/// Base GPA of the `virtio-balloon` MMIO v2 free-page reporting & reclaim device (`IRQ 3`).
pub const BALLOON_BASE: u64 = 0xD000_7000;
const BALLOON_END: u64 = BALLOON_BASE + 0x200;
/// The guest uses a register of one of its disks at `gpa`.
pub fn is_disk(gpa: u64) -> bool {
    [
        VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END,
        VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END,
        VOLUME_BASE..VOLUME_END,
    ]
    .iter()
    .any(|disk| disk.contains(&gpa))
}

const STORAGE_PARTS_END: u64 =
    STORAGE_PART_MMIO_BASE + (MAX_STORAGE_PARTITIONS as u64) * STORAGE_PART_MMIO_STRIDE;

const IOAPIC_BASE: u64 = 0xFEC0_0000;
const IOAPIC_END: u64 = IOAPIC_BASE + 0x1000;
const FCH_PM_BASE: u64 = 0xFED8_0000;
const FCH_PM_END: u64 = FCH_PM_BASE + 0x1000;
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = LAPIC_BASE + 0x1000;

const VIRTIO_DEV_CONSOLE: u32 = 3;
const MAX_CONSOLE_BYTES: usize = 16 * 1024;

/// The place of the bytes of an image.
#[derive(Clone)]
pub enum ImageSource {
    /// CranOS reads the volume itself.
    Ext4(Arc<SpinMutex<OpenFile>>),
    /// The storage service has the volume.
    Service {
        vol: alloc::string::String,
        path: alloc::string::String,
    },
}

impl ImageSource {
    /// The data ends at the end of the image.
    pub async fn read(self, offset: u64, len: usize) -> Result<Vec<u8>, &'static str> {
        match self {
            Self::Ext4(file) => read_ext4(file, offset, len).await,
            Self::Service { vol, path } => {
                crate::storage_bridge::read_file_later(vol, path, offset, len).await
            }
        }
    }

    /// The desktop goes on while the disk reads. The drivers of some disks can only wait.
    fn has_queue(&self) -> bool {
        match self {
            Self::Ext4(file) => file.lock().has_queue(),
            Self::Service { .. } => true,
        }
    }
}

/// Read-only guest disk image opened from either host `ext4` (`vol0:/cranos/*.img`)
/// or an active `storage-service` filesystem (e.g. `/ntfs2/cranos/images/pkg_*.img`).
pub struct GuestDiskFile {
    source: ImageSource,
    len: u64,
    /// The path with the volume, like `/vol0/cranos/first.img`. `None`: no program starts from this image.
    path: Option<alloc::string::String>,
    /// The reads of a program that starts.
    start: Option<Arc<StartReads>>,
    _lease: Option<OpenImage>,
}

static IMAGES: SpinMutex<ImageLeases> = SpinMutex::new(ImageLeases::new());

/// The path of an image that a guest reads. No install replaces the file while this value lives.
pub struct OpenImage(alloc::string::String);

impl OpenImage {
    fn new(svc_path: alloc::string::String) -> Result<Self, alloc::string::String> {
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
) -> Result<Vec<u8>, &'static str> {
    let (index, places) = read_later(|| file.lock().places(offset, len)).await?;
    let mut data = Vec::with_capacity(len);
    if index >= crate::nvme::disk_count() {
        // The drivers of the other disks can only wait.
        data.resize(len, 0);
        let read = file.lock().read_at(offset, &mut data)?;
        data.truncate(read);
        return Ok(data);
    }
    let mut disk = OpenDisk::new(index)?;
    for (place, len) in places {
        match place {
            None => data.resize(data.len() + len, 0),
            Some(at) => disk.append_later(at, len, &mut data).await?,
        }
    }
    Ok(data)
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
    pub fn new(svc_path: &str) -> Result<Self, alloc::string::String> {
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
            _lease: None,
        }
    }

    /// Opens a guest container image path, falling back to `storage-service` `/<vol>/cranos/images/`.
    pub fn open(path: &str) -> Result<Self, alloc::string::String> {
        Self::open_checked(path, None)
    }

    /// Opens an image while the desktop goes on. See [`Self::open`].
    pub async fn open_later(path: &str) -> Result<Self, alloc::string::String> {
        read_later(|| Self::open(path)).await
    }

    /// Opens a guest container image path while preserving ext4 I/O errors, `storage-service`
    /// `OP_STAT` failures, and unavailable-storage diagnostics instead of misreporting them as a
    /// confirmed missing image.
    pub fn open_checked(
        path: &str,
        storage_err: Option<&str>,
    ) -> Result<Self, alloc::string::String> {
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
        let mut storage_uncertain: Option<alloc::string::String> = None;
        let mut probed_any_storage_partition = false;
        let mut path_buf = alloc::string::String::with_capacity(64);
        let mut alt_path = alloc::string::String::with_capacity(64);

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
                                _lease: Some(OpenImage::new(svc_path.clone())?),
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
    pub fn look(path: &str) -> Result<Self, alloc::string::String> {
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
        let mut ext4_path = alloc::string::String::with_capacity(64);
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

    /// The volume of the storage service with this image. `None`: CranOS reads the image itself.
    pub fn service_volume(&self) -> Option<&str> {
        match &self.source {
            ImageSource::Ext4(_) => None,
            ImageSource::Service { vol, .. } => Some(vol),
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
        matches!(&self.source, ImageSource::Ext4(file) if file.lock().is_recovering())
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
        if let Some(path) = &self.path
            && self.source.has_queue()
        {
            self.start = StartReads::begin(self.source.clone(), path, self.len, program)
                .await
                .map(Arc::new);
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
        self.start
            .as_ref()
            .is_some_and(|start| start.step(picture))
    }

    /// The caller waits for the disk.
    pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        match &self.source {
            ImageSource::Ext4(file) => file.lock().read_at(offset, dst),
            ImageSource::Service { vol, path } => {
                crate::storage_bridge::read_file_range(vol, path, offset, dst)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum GpuCtrlRole {
    Service,
    GuestNvenc(ClientGrant),
    GuestVrBus(ClientGrant),
    StorageBell(&'static Service),
}

/// Guest-visible MMIO peripheral bus backed by disposable slices or streamed read-only ext4 files.
pub struct MmioBus<'a> {
    // The kernel has built-in virtio drivers. PID 1 must see neither disk until the fork.
    disks_absent: bool,
    lapic_tpr: u32,
    lapic_ldr: u32,
    lapic_dfr: u32,
    lapic_svr: u32,
    lapic_icr_lo: u32,
    lapic_icr_hi: u32,
    lapic_lvt: [u32; 6],
    lapic_timer_init: u32,
    lapic_timer_dcr: u32,
    console: VirtioMmioDev,
    blk: BlkDevice<'a>,
    blk_rw: BlkDevice<'a>,
    volume: Option<BlkDevice<'a>>,
    builder_toolchain: Option<BlkDevice<'a>>,
    render: Option<render_queue::Control>,
    venus: Option<venus_queue::VenusDevice>,
    local_venus_bridge: Option<&'a mut VenusBridge>,
    gpu_ctrl: Option<(VirtioMmioDev, GpuCtrlRole)>,
    vr_bus: Option<(VirtioMmioDev, ClientGrant)>,
    balloon: Option<(VirtioMmioDev, BalloonTracker)>,
    balloon_reclaims: Vec<u64>,
    storage_parts: Vec<BlkDevice<'a>>,
    console_out: Vec<u8>,
    console_rx: &'a [u8],
    console_rx_pos: usize,
    blk_counters: Counters,
}

impl<'a> MmioBus<'a> {
    /// Creates an MMIO bus with read-only (`0xD000_1000`) and optional read-write (`0xD000_2000`) disks.
    pub fn new_with_rw(
        blk_ro: BlkBacking<'a>,
        blk_rw_backing: BlkBacking<'a>,
        console_rx: &'a [u8],
    ) -> Self {
        Self {
            disks_absent: false,
            lapic_tpr: 0,
            lapic_ldr: 0,
            lapic_dfr: 0xFFFF_FFFF,
            lapic_svr: 0x0000_01FF,
            lapic_icr_lo: 0,
            lapic_icr_hi: 0,
            lapic_lvt: [0x0001_0000; 6],
            lapic_timer_init: 0,
            lapic_timer_dcr: 0,
            render: None,
            venus: None,
            local_venus_bridge: None,
            gpu_ctrl: None,
            vr_bus: None,
            balloon: None,
            balloon_reclaims: Vec::new(),
            storage_parts: Vec::new(),
            console: VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            blk: BlkDevice::new(blk_ro, "cranos-virtio-blk"),
            volume: None,
            builder_toolchain: None,
            blk_rw: BlkDevice::new(blk_rw_backing, "cranos-blk-rw"),
            console_out: Vec::new(),
            console_rx,
            console_rx_pos: 0,
            blk_counters: Counters::default(),
        }
    }

    pub fn hide_disks_before_fork(&mut self) {
        self.disks_absent = true;
    }

    /// Returns `true` when `gpa` targets an emulated MMIO peripheral window.
    pub fn handles(gpa: u64) -> bool {
        (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa)
            || (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa)
            || (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa)
            || (VOLUME_BASE..VOLUME_END).contains(&gpa)
            || (RENDER_BASE..RENDER_END).contains(&gpa)
            || (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa)
            || (VR_BUS_BASE..VR_BUS_END).contains(&gpa)
            || (BALLOON_BASE..BALLOON_END).contains(&gpa)
            || ((STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa)
                && ((gpa - STORAGE_PART_MMIO_BASE) % STORAGE_PART_MMIO_STRIDE) < 0x200)
            || (IOAPIC_BASE..IOAPIC_END).contains(&gpa)
            || (FCH_PM_BASE..FCH_PM_END).contains(&gpa)
            || (LAPIC_BASE..LAPIC_END).contains(&gpa)
    }

    /// Returns `true` when `gpa` targets the `0xD000_5000` GPU/NVENC or `0xD000_6000` VR-bus window.
    pub const fn is_gpu_ctrl_mmio(gpa: u64) -> bool {
        (gpa >= GPU_CTRL_BASE && gpa < GPU_CTRL_END) || (gpa >= VR_BUS_BASE && gpa < VR_BUS_END)
    }

    pub fn enable_render(
        &mut self,
        owner: cranos_runtime::surface::Binding,
        backend: render::Backend,
    ) {
        self.render = Some(render_queue::Control::new(owner, backend));
    }

    pub fn enable_venus(&mut self, grant: ClientGrant, shm: ShmWindow) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, false));
    }

    pub fn enable_venus_local(
        &mut self,
        grant: ClientGrant,
        shm: ShmWindow,
        bridge: &'a mut VenusBridge,
    ) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, true));
        self.local_venus_bridge = Some(bridge);
    }

    pub fn enable_gpu_ctrl(&mut self) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::Service,
        ));
    }

    pub fn enable_guest_nvenc(&mut self, grant: ClientGrant) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::GuestNvenc(grant),
        ));
    }

    pub fn enable_guest_vr_bus(&mut self, grant: ClientGrant) {
        self.vr_bus = Some((VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2), grant));
    }

    /// Attaches the `virtio-balloon` (`0xD000_7000`, IRQ 3) free-page reporting & reclaim device.
    pub fn enable_balloon(&mut self, ram_bytes: usize, protected_low_bytes: usize) {
        self.balloon = Some((
            VirtioMmioDev::new(
                VIRTIO_DEV_BALLOON,
                VIRTIO_BALLOON_FEATURES_LO,
                BALLOON_NUM_QUEUES,
            ),
            BalloonTracker::new(ram_bytes, protected_low_bytes),
        ));
    }

    pub fn balloon_irq_pending(&self) -> bool {
        self.balloon
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// Returns whether `virtio-balloon` has queued 2 MiB GPA chunks ready for NPT reclaim.
    pub fn has_balloon_reclaims(&self) -> bool {
        !self.balloon_reclaims.is_empty()
    }

    /// Drains all newly-reported 2 MiB GPA chunks from `virtio-balloon` for NPT unmap & return.
    pub fn drain_balloon_reclaims(&mut self) -> alloc::vec::Drain<'_, u64> {
        self.balloon_reclaims.drain(..)
    }

    /// Total 2 MiB chunks reported/reclaimed by `virtio-balloon` over this VM's lifetime.
    pub fn balloon_reclaimed_2m_chunks(&self) -> u64 {
        self.balloon
            .as_ref()
            .map_or(0, |(_, t)| t.reclaimed_2m_chunks())
    }

    pub fn has_gpu_ctrl(&self) -> bool {
        self.gpu_ctrl.is_some() || self.vr_bus.is_some()
    }

    pub fn render_irq_pending(&self) -> bool {
        self.render
            .as_ref()
            .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
            || self
                .venus
                .as_ref()
                .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
    }

    pub fn gpu_ctrl_irq_pending(&self) -> bool {
        self.gpu_ctrl
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
            || self
                .vr_bus
                .as_ref()
                .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// The reads of the program and its requests to the card belong to this start.
    pub fn record(&mut self, start: &Arc<StartRecord>) {
        self.blk.record = Some(start.clone());
        if let Some(venus) = &mut self.venus {
            venus.start = Some(start.clone());
        }
    }

    /// Returns the guest-side Venus client grant when VirtIO-GPU Venus is attached.
    pub fn venus_grant(&self) -> Option<ClientGrant> {
        self.venus.as_ref().map(venus_queue::VenusDevice::grant)
    }

    /// Drains ready Venus completions (and applies NPT blob map/unmap actions with `flush_tlb`)
    /// onto this guest's `NptTable`.
    pub unsafe fn pump_venus_completions(
        &mut self,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
        alloc_frame: impl FnMut() -> Option<u64>,
        mem: &GuestMemTable,
    ) -> bool {
        let Some(venus) = self.venus.as_mut() else {
            return false;
        };
        unsafe {
            venus.pump_completions(
                npt,
                flush_tlb,
                alloc_frame,
                mem,
                self.local_venus_bridge.as_deref_mut(),
            )
        }
    }

    /// Feeds queued host->guest framed requests into available RX buffers on `0xD000_5000`
    /// (GPU service / NVENC) and `0xD000_6000` (VR session bus).
    pub unsafe fn pump_gpu_ctrl_with_ram(
        &mut self,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize),
    ) -> bool {
        let mut progressed = false;
        if let Some((dev, role)) = self.gpu_ctrl.as_mut() {
            let role = *role;
            progressed |= unsafe { pump_console_ctrl(dev, role, mem, ensure_ram) };
        }
        if let Some((dev, grant)) = self.vr_bus.as_mut() {
            let grant = *grant;
            progressed |=
                unsafe { pump_console_ctrl(dev, GpuCtrlRole::GuestVrBus(grant), mem, ensure_ram) };
        }
        progressed
    }

    pub fn local_venus_bridge_mut(&mut self) -> Option<&mut VenusBridge> {
        self.local_venus_bridge.as_deref_mut()
    }

    pub fn attach_volume(&mut self, volume: crate::guest_volume::Volume) {
        self.volume = Some(BlkDevice::new(BlkBacking::Volume(volume), "cranos-volume"));
    }

    pub fn attach_builder_cache(&mut self, disk: crate::builder_volumes::BuilderScratchDisk) {
        self.volume = Some(BlkDevice::new(
            BlkBacking::BuilderCache(disk),
            cranos_runtime::builder_volumes::BUILDER_CACHE_SERIAL,
        ));
    }

    pub fn attach_builder_toolchain(&mut self, file: GuestDiskFile) {
        self.builder_toolchain = Some(BlkDevice::new(
            BlkBacking::File(file),
            cranos_runtime::builder_volumes::BUILDER_TOOLCHAIN_SERIAL,
        ));
    }

    /// See [`crate::guest_volume::Volume::superblock_fingerprint`]. Returns 0 without an open home.
    pub fn home_fingerprint(&mut self) -> u64 {
        match self.volume.as_mut().map(|device| &mut device.backing) {
            Some(BlkBacking::Volume(volume)) => volume.superblock_fingerprint(),
            _ => 0,
        }
    }

    pub fn attach_volume_proxy(&mut self, len: u64, channel: &'a ApBlkChannel) {
        let backing = BlkBacking::ApVolumeProxy { len, channel };
        self.volume = Some(BlkDevice::new(backing, "cranos-volume"));
    }

    pub fn attach_storage_partitions(
        &mut self,
        service: &'static Service,
        slots: &[LeasedPartitionSlot],
    ) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::StorageBell(service),
        ));
        let cap = slots.len().min(MAX_STORAGE_PARTITIONS);
        self.storage_parts.clear();
        self.storage_parts.reserve(cap);
        for part in slots.iter().take(MAX_STORAGE_PARTITIONS) {
            if let Some(channel) = service.disks.part(part.slot) {
                let backing = BlkBacking::StoragePartProxy {
                    channel,
                    len: part.desc.byte_len,
                    rw: part.rw,
                };
                self.storage_parts
                    .push(BlkDevice::new(backing, &part.serial));
            }
        }
    }

    pub fn volume_irq_pending(&self) -> bool {
        self.volume
            .iter()
            .chain(&self.builder_toolchain)
            .chain(&self.storage_parts)
            .any(BlkDevice::irq_pending)
    }

    pub fn volume_failed(&self) -> bool {
        self.volume
            .as_ref()
            .is_some_and(|device| device.backing.failed())
    }

    /// Puts the finished disk requests into the memory of the guest and starts the next ones.
    /// Without `start` the other requests stay in their queues. Returns `true` when no request
    /// runs.
    pub unsafe fn pump_blk(
        &mut self,
        start: bool,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize),
    ) -> bool {
        let mut idle = true;
        let disks = [&mut self.blk, &mut self.blk_rw];
        for device in disks
            .into_iter()
            .chain(&mut self.volume)
            .chain(&mut self.builder_toolchain)
            .chain(&mut self.storage_parts)
        {
            unsafe { device.pump(start, mem, ensure_ram, &mut self.blk_counters) };
            idle &= device.is_idle();
        }
        idle
    }

    /// The guest CPU wrote to `gpa`. Returns the way of the reply when this started a request to a
    /// disk that answers fast.
    pub fn fast_reply(&self, gpa: u64) -> Option<&'a ApBlkChannel> {
        let (device, base) = if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let index = (gpa - STORAGE_PART_MMIO_BASE) / STORAGE_PART_MMIO_STRIDE;
            let base = STORAGE_PART_MMIO_BASE + index * STORAGE_PART_MMIO_STRIDE;
            (self.storage_parts.get(index as usize)?, base)
        } else if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            (self.volume.as_ref()?, VOLUME_BASE)
        } else if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) && self.gpu_ctrl.is_none() {
            (self.builder_toolchain.as_ref()?, GPU_CTRL_BASE)
        } else if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            (&self.blk, VIRTIO_BLK_MMIO_BASE)
        } else if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            (&self.blk_rw, VIRTIO_BLK_RW_MMIO_BASE)
        } else {
            return None;
        };
        if (gpa - base) as u32 == QUEUE_NOTIFY {
            device.fast_reply()
        } else {
            None
        }
    }

    fn read32(&self, gpa: u64) -> u32 {
        if self.disks_absent && (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return 0;
        }
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200 {
                return self
                    .storage_parts
                    .get(idx)
                    .map_or(0, |device| device.read32(off));
            }
            return 0;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            let off = (gpa - VOLUME_BASE) as u32;
            return self.volume.as_ref().map_or(0, |device| device.read32(off));
        }
        if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) {
            if let Some((dev, _)) = self.gpu_ctrl.as_ref() {
                return dev.read32((gpa - GPU_CTRL_BASE) as u32, 0);
            }
            return self
                .builder_toolchain
                .as_ref()
                .map_or(0, |device| device.read32((gpa - GPU_CTRL_BASE) as u32));
        }
        if (VR_BUS_BASE..VR_BUS_END).contains(&gpa) {
            return self
                .vr_bus
                .as_ref()
                .map_or(0, |(dev, _)| dev.read32((gpa - VR_BUS_BASE) as u32, 0));
        }
        if (BALLOON_BASE..BALLOON_END).contains(&gpa) {
            return self.balloon.as_ref().map_or(0, |(dev, tracker)| {
                let off = (gpa - BALLOON_BASE) as u32;
                let cfg = u64::from(tracker.read_config32(0x00))
                    | (u64::from(tracker.read_config32(0x04)) << 32);
                dev.read32(off, cfg)
            });
        }
        if (RENDER_BASE..RENDER_END).contains(&gpa) {
            if let Some(venus) = self.venus.as_ref() {
                return venus.read32((gpa - RENDER_BASE) as u32);
            }
            return self
                .render
                .as_ref()
                .map_or(0, |gpu| gpu.dev.read32((gpa - RENDER_BASE) as u32, 0));
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa) {
            return self.console.read32((gpa - VIRTIO_MMIO_BASE) as u32, 0);
        }
        if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            return self.blk.read32((gpa - VIRTIO_BLK_MMIO_BASE) as u32);
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return self.blk_rw.read32((gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32);
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            return match off {
                0x020 => 0,
                0x030 => 0x0005_0014,
                0x080 => self.lapic_tpr,
                0x0D0 => self.lapic_ldr,
                0x0E0 => self.lapic_dfr,
                0x0F0 => self.lapic_svr,
                0x300 => self.lapic_icr_lo & !(1 << 12),
                0x310 => self.lapic_icr_hi,
                0x320..=0x370 if (off & 0xF) == 0 => self.lapic_lvt[((off - 0x320) >> 4) as usize],
                0x380 => self.lapic_timer_init,
                0x3E0 => self.lapic_timer_dcr,
                _ => 0,
            };
        }
        0
    }

    unsafe fn service_console(
        &mut self,
        qidx: usize,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize),
    ) {
        let mut budget = MAX_QUEUE_SIZE;
        while budget > 0 {
            budget -= 1;
            let Some(head) = (unsafe { self.console.queues[qidx].pop_avail(mem) }) else {
                break;
            };
            let mut idx = head;
            let mut written = 0u32;
            for _ in 0..MAX_QUEUE_SIZE {
                let Some((addr, len, flags, next)) =
                    (unsafe { self.console.queues[qidx].read_desc(mem, idx) })
                else {
                    break;
                };
                let is_write = (flags & VRING_DESC_F_WRITE) != 0;
                if qidx == 1 && !is_write {
                    let take = (len as usize)
                        .min(MAX_CONSOLE_BYTES.saturating_sub(self.console_out.len()));
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        let start = self.console_out.len();
                        self.console_out.resize(start + take, 0);
                        if !unsafe { mem.read_bytes(addr, &mut self.console_out[start..]) } {
                            self.console_out.truncate(start);
                        }
                    }
                } else if qidx == 0 && is_write {
                    let avail = self.console_rx.len().saturating_sub(self.console_rx_pos);
                    let take = (len as usize).min(avail);
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        if unsafe {
                            mem.write_bytes(
                                addr,
                                &self.console_rx[self.console_rx_pos..self.console_rx_pos + take],
                            )
                        } {
                            self.console_rx_pos += take;
                            written = written.saturating_add(take as u32);
                        }
                    }
                }
                if (flags & VRING_DESC_F_NEXT) == 0 {
                    break;
                }
                idx = next;
            }
            ensure_used_ring(&self.console.queues[qidx], ensure_ram);
            if unsafe { self.console.queues[qidx].push_used(mem, head, written) } {
                self.console.irq_status |= 1;
            }
        }
    }

    unsafe fn write32(
        &mut self,
        gpa: u64,
        val: u32,
        mem: &GuestMemTable,
        prepare_write: &mut impl FnMut(u64, usize) -> bool,
    ) {
        if self.disks_absent && (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return;
        }
        let ensure_ram = &mut |addr, len| {
            prepare_write(addr, len);
        };
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200
                && let Some(device) = self.storage_parts.get_mut(idx)
            {
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            if let Some(device) = &mut self.volume {
                let off = (gpa - VOLUME_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) {
            if let Some((dev, role)) = self.gpu_ctrl.as_mut() {
                let role = *role;
                if let Some(qidx) = dev.write32((gpa - GPU_CTRL_BASE) as u32, val) {
                    if qidx == 1 {
                        unsafe { service_gpu_ctrl_tx(dev, role, mem, ensure_ram) };
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    } else if qidx == 0 {
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    }
                }
            } else if let Some(device) = &mut self.builder_toolchain {
                let off = (gpa - GPU_CTRL_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (VR_BUS_BASE..VR_BUS_END).contains(&gpa) {
            if let Some((dev, grant)) = self.vr_bus.as_mut() {
                let role = GpuCtrlRole::GuestVrBus(*grant);
                if let Some(qidx) = dev.write32((gpa - VR_BUS_BASE) as u32, val) {
                    if qidx == 1 {
                        unsafe { service_gpu_ctrl_tx(dev, role, mem, ensure_ram) };
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    } else if qidx == 0 {
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    }
                }
            } else if let Some(device) = &mut self.builder_toolchain {
                let off = (gpa - GPU_CTRL_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (BALLOON_BASE..BALLOON_END).contains(&gpa) {
            if let Some((dev, tracker)) = self.balloon.as_mut() {
                let off = (gpa - BALLOON_BASE) as u32;
                if off >= 0x100 {
                    tracker.write_config32(u64::from(off - 0x100), val);
                } else if let Some(qidx) = dev.write32(off, val) {
                    unsafe {
                        service_balloon_queue(
                            dev,
                            tracker,
                            &mut self.balloon_reclaims,
                            qidx,
                            mem,
                            ensure_ram,
                        );
                    }
                }
            }
            return;
        }
        if (RENDER_BASE..RENDER_END).contains(&gpa) {
            if let Some(venus) = self.venus.as_mut() {
                let off = (gpa - RENDER_BASE) as u32;
                if venus.is_local_only() {
                    if let Some(bridge) = self.local_venus_bridge.as_deref_mut() {
                        unsafe {
                            venus.write32(off, val, mem, |g, tok, req, cap| {
                                bridge.submit_guest_cmd(g, tok, req, cap)
                            });
                        }
                    }
                } else {
                    unsafe {
                        venus.write32(off, val, mem, crate::gpu_bridge::submit_guest_cmd);
                    }
                }
                return;
            }
            if let Some(gpu) = &mut self.render {
                unsafe { gpu.write((gpa - RENDER_BASE) as u32, val, mem, prepare_write) };
            }
            return;
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa) {
            if let Some(qidx) = self.console.write32((gpa - VIRTIO_MMIO_BASE) as u32, val) {
                unsafe { self.service_console(qidx, mem, ensure_ram) };
            }
            return;
        }
        if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            let off = (gpa - VIRTIO_BLK_MMIO_BASE) as u32;
            self.blk
                .write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            return;
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            let off = (gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32;
            self.blk_rw
                .write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            return;
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            match off {
                0x080 => self.lapic_tpr = val,
                0x0D0 => self.lapic_ldr = val,
                0x0E0 => self.lapic_dfr = val,
                0x0F0 => self.lapic_svr = val,
                0x300 => self.lapic_icr_lo = val & !(1 << 12),
                0x310 => self.lapic_icr_hi = val,
                0x320..=0x370 if (off & 0xF) == 0 => {
                    self.lapic_lvt[((off - 0x320) >> 4) as usize] = val
                }
                0x380 => self.lapic_timer_init = val,
                0x3E0 => self.lapic_timer_dcr = val,
                _ => {}
            }
        }
    }

    /// Returns the guest-written status register for `virtio-console`.
    pub fn virtio_status(&self) -> u32 {
        self.console.status
    }

    /// Returns the bytes captured on `virtio-console` TX queue `1`.
    pub fn console_out(&self) -> &[u8] {
        &self.console_out
    }

    /// Returns completed `virtio-blk` read count, rejected write count, and total queue notifies.
    pub fn virtio_counters(&self) -> (u32, u32, u32) {
        (
            self.blk_counters.reads,
            self.blk_counters.rejected,
            self.console.notifies + self.blk.dev.notifies + self.blk_rw.dev.notifies,
        )
    }

    /// Returns `true` while the read-only `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_irq_pending(&self) -> bool {
        self.blk.irq_pending()
    }

    /// Returns `true` while the read-write workspace `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_rw_irq_pending(&self) -> bool {
        self.blk_rw.irq_pending()
    }

    /// Captures emulated xAPIC/LAPIC state into a `CRANSNP2` [`LapicSnapshot`].
    pub fn snapshot_lapic(&self, apic_base: u64) -> LapicSnapshot {
        LapicSnapshot {
            apic_base,
            tpr: self.lapic_tpr,
            ldr: self.lapic_ldr,
            dfr: self.lapic_dfr,
            svr: self.lapic_svr,
            icr_lo: self.lapic_icr_lo,
            icr_hi: self.lapic_icr_hi,
            lvt: self.lapic_lvt,
            timer_init: self.lapic_timer_init,
            timer_dcr: self.lapic_timer_dcr,
        }
    }

    /// Restores emulated xAPIC/LAPIC registers from a `CRANSNP2` [`LapicSnapshot`].
    pub fn restore_lapic(&mut self, s: &LapicSnapshot) {
        self.lapic_tpr = s.tpr;
        self.lapic_ldr = s.ldr;
        self.lapic_dfr = s.dfr;
        self.lapic_svr = s.svr;
        self.lapic_icr_lo = s.icr_lo;
        self.lapic_icr_hi = s.icr_hi;
        self.lapic_lvt = s.lvt;
        self.lapic_timer_init = s.timer_init;
        self.lapic_timer_dcr = s.timer_dcr;
    }

    /// Captures all active `virtio-mmio` v2 register and split-virtqueue states.
    pub fn snapshot_virtio(&self) -> Vec<VirtioDevSnapshot> {
        let mut out = Vec::with_capacity(6);
        out.push(self.console.snapshot(VIRTIO_MMIO_BASE));
        if !self.disks_absent {
            out.push(self.blk.dev.snapshot(VIRTIO_BLK_MMIO_BASE));
            out.push(self.blk_rw.dev.snapshot(VIRTIO_BLK_RW_MMIO_BASE));
        }
        if let Some(ref device) = self.volume {
            out.push(device.dev.snapshot(VOLUME_BASE));
        }
        if let Some(ref venus) = self.venus {
            out.push(venus.dev.snapshot(RENDER_BASE));
        }
        if let Some((ref dev, _)) = self.balloon {
            out.push(dev.snapshot(BALLOON_BASE));
        }
        out
    }

    /// Restores `virtio-mmio` v2 register and split-virtqueue states by `base_gpa`.
    pub fn restore_virtio(&mut self, devs: &[VirtioDevSnapshot]) {
        for d in devs {
            match d.base_gpa {
                VIRTIO_MMIO_BASE => self.console.restore(d),
                VIRTIO_BLK_MMIO_BASE => self.blk.restore(d),
                VIRTIO_BLK_RW_MMIO_BASE => self.blk_rw.restore(d),
                VOLUME_BASE => {
                    if let Some(ref mut device) = self.volume {
                        device.restore(d);
                    }
                }
                RENDER_BASE => {
                    if let Some(ref mut venus) = self.venus {
                        venus.dev.restore(d);
                    }
                }
                BALLOON_BASE => {
                    if let Some((ref mut dev, _)) = self.balloon {
                        dev.restore(d);
                    }
                }
                _ => {}
            }
        }
    }
}

unsafe fn write_wake_byte(
    dev: &mut VirtioMmioDev,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize),
) -> bool {
    let Some(head) = (unsafe { dev.queues[0].pop_avail(mem) }) else {
        return false;
    };
    let mut idx = head;
    let mut wrote = false;
    for _ in 0..MAX_QUEUE_SIZE {
        let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) }) else {
            break;
        };
        if (flags & VRING_DESC_F_WRITE) != 0
            && len > 0
            && mem.layout().gpa_to_offset(addr, 1).is_some()
        {
            ensure_ram(addr, 1);
            if unsafe { mem.write_u8(addr, 0) } {
                wrote = true;
                break;
            }
        }
        if (flags & VRING_DESC_F_NEXT) == 0 {
            break;
        }
        idx = next;
    }
    if !wrote {
        dev.queues[0].last_avail = dev.queues[0].last_avail.wrapping_sub(1);
        return false;
    }
    ensure_used_ring(&dev.queues[0], ensure_ram);
    if unsafe { dev.queues[0].push_used(mem, head, 1) } {
        dev.irq_status |= 1;
        return true;
    }
    false
}

unsafe fn pump_console_ctrl(
    dev: &mut VirtioMmioDev,
    role: GpuCtrlRole,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize),
) -> bool {
    if (dev.status & 4) == 0 {
        return false;
    }
    if matches!(role, GpuCtrlRole::Service) && !crate::gpu_bridge::is_service_ready() {
        return false;
    }
    if matches!(role, GpuCtrlRole::Service) && crate::gpu_bridge::is_service_hypercall_active() {
        if !crate::gpu_bridge::has_service_hypercall_wake() {
            return false;
        }
        let rang = unsafe { write_wake_byte(dev, mem, ensure_ram) };
        if rang {
            crate::gpu_bridge::clear_service_hypercall_wake();
        }
        return rang;
    }
    if let GpuCtrlRole::StorageBell(service) = role {
        return service.ring(|| unsafe { write_wake_byte(dev, mem, ensure_ram) });
    }
    let mut progressed = false;
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let has_tx = match role {
            GpuCtrlRole::Service => crate::gpu_bridge::service_port_ready(),
            GpuCtrlRole::GuestNvenc(grant) => crate::gpu_bridge::has_guest_nvenc_tx(grant),
            GpuCtrlRole::GuestVrBus(grant) => crate::gpu_bridge::has_guest_vr_bus_tx(grant),
            GpuCtrlRole::StorageBell(_) => false,
        };
        if !has_tx {
            break;
        }
        let Some(head) = (unsafe { dev.queues[0].pop_avail(mem) }) else {
            break;
        };
        let mut idx = head;
        let mut written = 0u32;
        let mut got_any = false;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) })
            else {
                break;
            };
            if (flags & VRING_DESC_F_WRITE) != 0 && len > 0 {
                let cap = (len as usize).min(64 * 1024);
                if mem.layout().gpa_to_offset(addr, cap).is_some() {
                    ensure_ram(addr, cap);
                    let _ = unsafe {
                        mem.visit_chunks(addr, cap, |hpa, avail| {
                            let dst = core::slice::from_raw_parts_mut(hpa as *mut u8, avail);
                            let n = match role {
                                GpuCtrlRole::Service => {
                                    crate::gpu_bridge::drain_service_tx_into(dst)
                                }
                                GpuCtrlRole::GuestNvenc(grant) => {
                                    crate::gpu_bridge::drain_guest_nvenc_tx_into(grant, dst)
                                }
                                GpuCtrlRole::GuestVrBus(grant) => {
                                    crate::gpu_bridge::drain_guest_vr_bus_tx_into(grant, dst)
                                }
                                GpuCtrlRole::StorageBell(_) => 0,
                            };
                            if n > 0 {
                                written = written.saturating_add(n as u32);
                                got_any = true;
                            }
                            n == avail
                        })
                    };
                }
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        if !got_any {
            dev.queues[0].last_avail = dev.queues[0].last_avail.wrapping_sub(1);
            break;
        }
        ensure_used_ring(&dev.queues[0], ensure_ram);
        if unsafe { dev.queues[0].push_used(mem, head, written) } {
            dev.irq_status |= 1;
            progressed = true;
        }
    }
    progressed
}

unsafe fn service_gpu_ctrl_tx(
    dev: &mut VirtioMmioDev,
    role: GpuCtrlRole,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize),
) {
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let Some(head) = (unsafe { dev.queues[1].pop_avail(mem) }) else {
            break;
        };
        let mut idx = head;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[1].read_desc(mem, idx) })
            else {
                break;
            };
            if (flags & VRING_DESC_F_WRITE) == 0 && len > 0 {
                let _ = unsafe {
                    mem.visit_chunks(addr, len as usize, |hpa, avail| {
                        let slice = core::slice::from_raw_parts(hpa as *const u8, avail);
                        match role {
                            GpuCtrlRole::Service => {
                                let was_ready = crate::gpu_bridge::is_service_ready();
                                if let Err(err) = crate::gpu_bridge::push_service_rx(slice) {
                                    crate::kprintln!("[gpu-service] rx decode error: {err}");
                                } else if !was_ready && crate::gpu_bridge::is_service_ready() {
                                    crate::kprintln!("[gpu-service] OP_HELLO ready on 0xD000_5000");
                                }
                                while let Some(err) = crate::gpu_bridge::take_last_error() {
                                    crate::kprintln!("[venus-bridge] {err}");
                                }
                            }
                            GpuCtrlRole::GuestNvenc(grant) => {
                                if let Err(err) =
                                    crate::gpu_bridge::push_guest_nvenc_rx(grant, slice)
                                {
                                    crate::kprintln!("[nvenc-guest] rx error: {err}");
                                }
                            }
                            GpuCtrlRole::GuestVrBus(grant) => {
                                if let Err(err) =
                                    crate::gpu_bridge::push_guest_vr_bus_rx(grant, slice)
                                {
                                    crate::kprintln!("[vr-bus] rx error: {err}");
                                }
                            }
                            GpuCtrlRole::StorageBell(_) => {}
                        }
                        true
                    })
                };
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        ensure_used_ring(&dev.queues[1], ensure_ram);
        if unsafe { dev.queues[1].push_used(mem, head, 0) } {
            dev.irq_status |= 1;
        }
    }
}

unsafe fn service_balloon_queue(
    dev: &mut VirtioMmioDev,
    tracker: &mut BalloonTracker,
    reclaims: &mut Vec<u64>,
    qidx: usize,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize),
) {
    if qidx >= BALLOON_NUM_QUEUES {
        return;
    }
    let mut pfn_buf = [0u32; 256];
    let mut byte_buf = [0u8; 256 * 4];
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let Some(head) = (unsafe { dev.queues[qidx].pop_avail(mem) }) else {
            break;
        };
        let mut idx = head;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[qidx].read_desc(mem, idx) })
            else {
                break;
            };
            match qidx {
                BALLOON_VQ_INFLATE | BALLOON_VQ_DEFLATE if (flags & VRING_DESC_F_WRITE) == 0 => {
                    let count = (len as usize) / 4;
                    let mut off = 0usize;
                    while off < count {
                        let batch = (count - off).min(pfn_buf.len());
                        let byte_len = batch * 4;
                        if !unsafe {
                            mem.read_bytes(
                                addr.saturating_add((off * 4) as u64),
                                &mut byte_buf[..byte_len],
                            )
                        } {
                            break;
                        }
                        let decoded =
                            decode_le_u32_batch(&byte_buf[..byte_len], &mut pfn_buf[..batch]);
                        if qidx == BALLOON_VQ_INFLATE {
                            tracker.inflate_pfns(&pfn_buf[..decoded], reclaims);
                        } else {
                            tracker.deflate_pfns(&pfn_buf[..decoded]);
                        }
                        off += batch;
                    }
                }
                BALLOON_VQ_REPORTING => {
                    tracker.report_free_range(addr, u64::from(len), reclaims);
                }
                _ => {}
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        ensure_used_ring(&dev.queues[qidx], ensure_ram);
        if unsafe { dev.queues[qidx].push_used(mem, head, 0) } {
            dev.irq_status |= 1;
        }
    }
}

pub unsafe fn translate_gva(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::any_gpa(mem, cr3, gva) }
}

/// The returned GPA can belong to a shared aperture. Only the current
/// guest's NPT and a live grant can authorize an actual read.
pub unsafe fn user_read_gpa(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::user_gpa(mem, cr3, gva, Access::Read) }.ok()
}

/// Translates a writable user virtual address (`Present | Writable | User`) to its guest GPA.
pub unsafe fn user_write_gpa(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::user_gpa(mem, cr3, gva, Access::Write) }.ok()
}

// Guest packet buffers must occupy one resident, writable user page. A
// single vCPU owns the page tables until the next VMRUN. No mapping lives
// across a scheduling point.
pub unsafe fn packet_page(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    if gva & 4095 != 0 {
        return None;
    }
    let gpa = unsafe { user_write_gpa(mem, cr3, gva)? };
    mem.layout().gpa_to_offset(gpa, 4096)?;
    Some(gpa)
}

unsafe fn fetch_guest_insn(mem: &GuestMemTable, cr3: u64, rip: u64) -> Option<[u8; 15]> {
    let mut buf = [0u8; 15];
    for (i, slot) in buf.iter_mut().enumerate() {
        let gpa = unsafe { translate_gva(mem, cr3, rip.wrapping_add(i as u64))? };
        *slot = unsafe { mem.read_u8(gpa)? };
    }
    Some(buf)
}

fn read_gpr(idx: u8, rax: u64, r: &GuestRegs) -> u64 {
    match idx & 15 {
        0 => rax,
        1 => r.rcx,
        2 => r.rdx,
        3 => r.rbx,
        5 => r.rbp,
        6 => r.rsi,
        7 => r.rdi,
        8 => r.r8,
        9 => r.r9,
        10 => r.r10,
        11 => r.r11,
        12 => r.r12,
        13 => r.r13,
        14 => r.r14,
        15 => r.r15,
        _ => 0,
    }
}

fn write_gpr(idx: u8, width: u8, val: u64, rax: &mut u64, r: &mut GuestRegs) {
    let slot = match idx & 15 {
        0 => rax,
        1 => &mut r.rcx,
        2 => &mut r.rdx,
        3 => &mut r.rbx,
        5 => &mut r.rbp,
        6 => &mut r.rsi,
        7 => &mut r.rdi,
        8 => &mut r.r8,
        9 => &mut r.r9,
        10 => &mut r.r10,
        11 => &mut r.r11,
        12 => &mut r.r12,
        13 => &mut r.r13,
        14 => &mut r.r14,
        15 => &mut r.r15,
        _ => return,
    };
    *slot = match width {
        1 => (*slot & !0xFF) | (val & 0xFF),
        2 => (*slot & !0xFFFF) | (val & 0xFFFF),
        4 => val & 0xFFFF_FFFF,
        _ => val,
    };
}

/// Single MMIO trap operation dispatched by [`emulate_npf_access`].
pub enum MmioOp {
    Read(u64, AccessWidth),
    Write(u64, AccessWidth, u32),
}

/// Decodes and emulates a trapped 64-bit guest MMIO instruction at `rip` targeting `gpa` against
/// a caller-supplied [`MmioOp`] handler (used for virtual PCIe ECAM and MSI-X traps).
/// Supports 8/16/32-bit transfers and 64-bit `REX.W` loads/stores (split into two 32-bit accesses).
pub unsafe fn emulate_npf_access(
    mem: &GuestMemTable,
    cr3: u64,
    rip: u64,
    gpa: u64,
    rax: &mut u64,
    regs: &mut GuestRegs,
    mut handler: impl FnMut(MmioOp) -> Option<u32>,
) -> Option<u64> {
    let code = unsafe { fetch_guest_insn(mem, cr3, rip)? };
    let insn = decode_mmio_insn(&code)?;
    match insn.kind {
        MmioInsnKind::Load {
            reg,
            access_width,
            gpr_width,
        } => {
            let v = handler(MmioOp::Read(gpa, access_width))?;
            write_gpr(reg, gpr_width, u64::from(v), rax, regs);
        }
        MmioInsnKind::LoadQword { reg } => {
            let lo = u64::from(handler(MmioOp::Read(gpa, AccessWidth::Dword))?);
            let hi = u64::from(handler(MmioOp::Read(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
            ))?);
            write_gpr(reg, 8, (hi << 32) | lo, rax, regs);
        }
        MmioInsnKind::StoreReg { reg, width } => {
            let raw = read_gpr(reg, *rax, regs);
            let v = match width {
                AccessWidth::Byte => (raw & 0xFF) as u32,
                AccessWidth::Word => (raw & 0xFFFF) as u32,
                AccessWidth::Dword => raw as u32,
            };
            handler(MmioOp::Write(gpa, width, v))?;
        }
        MmioInsnKind::StoreRegQword { reg } => {
            let v = read_gpr(reg, *rax, regs);
            handler(MmioOp::Write(gpa, AccessWidth::Dword, v as u32))?;
            handler(MmioOp::Write(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
                (v >> 32) as u32,
            ))?;
        }
        MmioInsnKind::StoreImm { width, val } => {
            handler(MmioOp::Write(gpa, width, val))?;
        }
        MmioInsnKind::StoreImmQword { val } => {
            handler(MmioOp::Write(gpa, AccessWidth::Dword, val as u32))?;
            handler(MmioOp::Write(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
                (val >> 32) as u32,
            ))?;
        }
    }
    Some(u64::from(insn.len))
}

/// Emulates a trapped 64-bit guest MMIO instruction, invoking `ensure_ram(gpa, len)` before
/// host DMA reads/writes into demand-paged guest RAM so lazy NPF zeroing never clobbers DMA.
/// The callback reports whether the range is private and writable.
#[expect(clippy::too_many_arguments)]
pub unsafe fn emulate_npf_with_ram(
    bus: &mut MmioBus<'_>,
    mem: &GuestMemTable,
    cr3: u64,
    rip: u64,
    gpa: u64,
    rax: &mut u64,
    regs: &mut GuestRegs,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> Option<u64> {
    if !MmioBus::handles(gpa) {
        return None;
    }
    unsafe {
        emulate_npf_access(mem, cr3, rip, gpa, rax, regs, |op| match op {
            MmioOp::Read(addr, width) => {
                if !MmioBus::handles(addr) {
                    return None;
                }
                let raw32 = bus.read32(addr & !3);
                Some(mmio_extract_subword(raw32, addr, width))
            }
            MmioOp::Write(addr, width, val) => {
                if !MmioBus::handles(addr) {
                    return None;
                }
                let shifted = mmio_shift_subword(val, addr, width);
                bus.write32(addr & !3, shifted, mem, ensure_ram);
                Some(0)
            }
        })
    }
}
