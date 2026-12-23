//! Guest MMIO trap decoding (`VMEXIT_NPF = 0x400`) for AMD `SVM` micro-VMs.
//!
//! Provides a bounds-checked 4-level x86-64 guest page-table walker, minimal xAPIC,
//! I/O APIC, and AMD FCH PM stubs, and VirtIO 1.2 `virtio-mmio` v2 split-virtqueue devices:
//! - `0xD000_0000`: `virtio-console` (device ID `3`, RX queue `0`, TX queue `1`)
//! - `0xD000_1000`: read-only `virtio-blk` (device ID `2`, queue `0`, `VIRTIO_BLK_F_RO`)
//! - `0xD000_2000`: optional read-write `virtio-blk` workspace disk (device ID `2`, queue `0`)
//! - `0xD000_4000`: optional writable block volume (IRQ 3)

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};

use crate::guest_volume::{Request, Volume};
use crate::npt::NptTable;
use crate::nvme::Job;
use crate::svm::GuestRegs;
use crate::sync::SpinMutex;
use cranos_runtime::ap_service::ApBlkMailbox;
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::Access;
use cranos_runtime::image_lease::ImageLeases;
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::render;
use cranos_runtime::storage_service::{
    LeasedPartitionSlot, MAX_STORAGE_PARTITIONS, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
};
use cranos_runtime::venus_bridge::VenusBridge;
use cranos_runtime::virtio_balloon::{
    BALLOON_NUM_QUEUES, BALLOON_VQ_DEFLATE, BALLOON_VQ_INFLATE, BALLOON_VQ_REPORTING,
    BalloonTracker, VIRTIO_BALLOON_FEATURES_LO, VIRTIO_DEV_BALLOON,
};
use cranos_runtime::vm_snapshot::{LapicSnapshot, VirtioDevSnapshot, VirtioQueueSnapshot};

mod render_queue;
mod venus_queue;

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
/// Exclusive end GPA of the `storage-service` partition `virtio-blk` windows (`0xD000_8000..0xD001_0000`).
const STORAGE_PARTS_END: u64 =
    STORAGE_PART_MMIO_BASE + (MAX_STORAGE_PARTITIONS as u64) * STORAGE_PART_MMIO_STRIDE;

const IOAPIC_BASE: u64 = 0xFEC0_0000;
const IOAPIC_END: u64 = IOAPIC_BASE + 0x1000;
const FCH_PM_BASE: u64 = 0xFED8_0000;
const FCH_PM_END: u64 = FCH_PM_BASE + 0x1000;
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = LAPIC_BASE + 0x1000;

const VIRTIO_MAGIC: u32 = 0x7472_6976;
const VIRTIO_VENDOR_CRAN: u32 = 0x4352_414E;
const VIRTIO_DEV_BLK: u32 = 2;
const VIRTIO_DEV_CONSOLE: u32 = 3;
const VIRTIO_BLK_F_RO: u32 = 1 << 5;
const VIRTIO_BLK_F_FLUSH: u32 = 1 << 9;
const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_T_GET_ID: u32 = 8;
const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 3;

const MAX_QUEUE_SIZE: u16 = 64;
const MAX_CONSOLE_BYTES: usize = 16 * 1024;
const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;

#[derive(Clone, Copy, Default)]
struct SplitQueue {
    num: u16,
    ready: bool,
    desc: u64,
    driver: u64,
    device: u64,
    last_avail: u16,
    used_idx: u16,
}

impl SplitQueue {
    fn reset(&mut self) {
        *self = Self::default();
    }

    unsafe fn pop_avail(&mut self, mem: &GuestMemTable) -> Option<u16> {
        if !self.ready || self.num == 0 {
            return None;
        }
        fence(Ordering::Acquire);
        let avail_idx = unsafe { mem.read_u16(self.driver.checked_add(2)?)? };
        if self.last_avail == avail_idx {
            return None;
        }
        let slot = (self.last_avail % self.num) as u64;
        let head = unsafe { mem.read_u16(self.driver.checked_add(4 + slot * 2)?)? };
        self.last_avail = self.last_avail.wrapping_add(1);
        (head < self.num).then_some(head)
    }

    unsafe fn read_desc(&self, mem: &GuestMemTable, idx: u16) -> Option<(u64, u32, u16, u16)> {
        if idx >= self.num {
            return None;
        }
        let base = self.desc.checked_add((idx as u64) * 16)?;
        let addr = unsafe { mem.read_u64(base)? };
        let len = unsafe { mem.read_u32(base + 8)? };
        let flags = unsafe { mem.read_u16(base + 12)? };
        let next = unsafe { mem.read_u16(base + 14)? };
        Some((addr, len, flags, next))
    }

    unsafe fn push_used(&mut self, mem: &GuestMemTable, head: u16, written: u32) -> bool {
        let Some(slot_off) = self.device.checked_add(4 + ((self.used_idx % self.num) as u64) * 8) else {
            return false;
        };
        let Some(idx_off) = self.device.checked_add(2) else {
            return false;
        };
        if !unsafe { mem.write_u32(slot_off, head as u32) }
            || !unsafe { mem.write_u32(slot_off + 4, written) }
        {
            return false;
        }
        fence(Ordering::Release);
        self.used_idx = self.used_idx.wrapping_add(1);
        unsafe { mem.write_u16(idx_off, self.used_idx) }
    }
}

struct VirtioMmioDev {
    device_id: u32,
    feat_lo: u32,
    queue_count: usize,
    dev_feat_sel: u32,
    drv_feat_sel: u32,
    drv_feat: [u32; 2],
    queue_sel: u32,
    status: u32,
    irq_status: u32,
    queues: [SplitQueue; 3],
    notifies: u32,
}

impl VirtioMmioDev {
    fn new(device_id: u32, feat_lo: u32, queue_count: usize) -> Self {
        Self {
            device_id,
            feat_lo,
            queue_count: queue_count.min(3),
            dev_feat_sel: 0,
            drv_feat_sel: 0,
            drv_feat: [0; 2],
            queue_sel: 0,
            status: 0,
            irq_status: 0,
            queues: [SplitQueue::default(); 3],
            notifies: 0,
        }
    }

    fn selected_queue(&self) -> Option<&SplitQueue> {
        let idx = self.queue_sel as usize;
        (idx < self.queue_count).then(|| &self.queues[idx])
    }

    fn selected_queue_mut(&mut self) -> Option<&mut SplitQueue> {
        let idx = self.queue_sel as usize;
        (idx < self.queue_count).then(|| &mut self.queues[idx])
    }

    fn read32(&self, off: u32, cfg_u64: u64) -> u32 {
        match off {
            0x000 => VIRTIO_MAGIC,
            0x004 => 2,
            0x008 => self.device_id,
            0x00C => VIRTIO_VENDOR_CRAN,
            0x010 => match self.dev_feat_sel {
                0 => self.feat_lo,
                1 => 1, // VIRTIO_F_VERSION_1
                _ => 0,
            },
            0x034 => if self.selected_queue().is_some() { MAX_QUEUE_SIZE as u32 } else { 0 },
            0x044 => self.selected_queue().map_or(0, |q| u32::from(q.ready)),
            0x060 => self.irq_status,
            0x070 => self.status,
            // Virtio MMIO reports an absent shared memory region with all bits set.
            0x0B0 | 0x0B4 => u32::MAX,
            0x0FC => 0,
            0x100 => cfg_u64 as u32,
            0x104 => (cfg_u64 >> 32) as u32,
            _ => 0,
        }
    }

    /// Applies a 32-bit MMIO register write and returns `Some(queue_idx)` on `QueueNotify`.
    fn write32(&mut self, off: u32, val: u32) -> Option<usize> {
        match off {
            0x014 => self.dev_feat_sel = val,
            0x020 => {
                if let Some(slot) = self.drv_feat.get_mut(self.drv_feat_sel as usize) {
                    *slot = val;
                }
            }
            0x024 => self.drv_feat_sel = val,
            0x030 => self.queue_sel = val,
            0x038 => {
                if let Some(q) = self.selected_queue_mut() {
                    q.num = (val as u16).min(MAX_QUEUE_SIZE);
                }
            }
            0x044 => {
                if let Some(q) = self.selected_queue_mut() {
                    q.ready = (val & 1) != 0;
                }
            }
            0x050 => {
                self.notifies = self.notifies.saturating_add(1);
                let qidx = val as usize;
                if qidx < self.queue_count {
                    return Some(qidx);
                }
            }
            0x064 => self.irq_status &= !val,
            0x070 => {
                if val == 0 {
                    self.status = 0;
                    self.irq_status = 0;
                    for q in &mut self.queues {
                        q.reset();
                    }
                } else {
                    self.status = val;
                }
            }
            0x080 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.desc), val),
            0x084 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.desc), val),
            0x090 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.driver), val),
            0x094 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.driver), val),
            0x0A0 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.device), val),
            0x0A4 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.device), val),
            _ => {}
        }
        None
    }
    fn snapshot(&self, base_gpa: u64) -> VirtioDevSnapshot {
        let mut queues = [VirtioQueueSnapshot::default(); 3];
        for (dst, q) in queues.iter_mut().zip(self.queues.iter()) {
            *dst = VirtioQueueSnapshot {
                num: q.num,
                ready: q.ready,
                desc: q.desc,
                driver: q.driver,
                device: q.device,
                last_avail: q.last_avail,
                used_idx: q.used_idx,
            };
        }
        VirtioDevSnapshot {
            base_gpa,
            device_id: self.device_id,
            feat_lo: self.feat_lo,
            queue_count: self.queue_count as u8,
            dev_feat_sel: self.dev_feat_sel,
            drv_feat_sel: self.drv_feat_sel,
            drv_feat: self.drv_feat,
            queue_sel: self.queue_sel,
            status: self.status,
            irq_status: self.irq_status,
            queues,
        }
    }

    fn restore(&mut self, s: &VirtioDevSnapshot) {
        self.dev_feat_sel = s.dev_feat_sel;
        self.drv_feat_sel = s.drv_feat_sel;
        self.drv_feat = s.drv_feat;
        self.queue_sel = s.queue_sel;
        self.status = s.status;
        self.irq_status = s.irq_status;
        for (dst, src) in self.queues.iter_mut().zip(s.queues.iter()) {
            *dst = SplitQueue {
                num: src.num,
                ready: src.ready,
                desc: src.desc,
                driver: src.driver,
                device: src.device,
                last_avail: src.last_avail,
                used_idx: src.used_idx,
            };
        }
    }
}

#[inline]
fn ensure_used_ring(q: &SplitQueue, ensure_ram: &mut impl FnMut(u64, usize)) {
    if q.ready && q.num > 0 {
        ensure_ram(q.device, 4 + (q.num as usize) * 8);
    }
}

fn set_lo(dst: &mut Option<&mut u64>, val: u32) {
    if let Some(slot) = dst {
        **slot = (**slot & 0xFFFF_FFFF_0000_0000) | (val as u64);
    }
}

fn set_hi(dst: &mut Option<&mut u64>, val: u32) {
    if let Some(slot) = dst {
        **slot = (**slot & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
    }
}

/// Read-only guest disk image opened from either host `ext4` (`vol0:/cranos/*.img`)
/// or an active `storage-service` filesystem (e.g. `/ntfs2/cranos/images/pkg_*.img`).
pub enum GuestDiskFile {
    Ext4(crate::ext4::OpenFile),
    Storage {
        vol: alloc::string::String,
        image: OpenImage,
        len: u64,
    },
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
    /// Opens a guest container image path, falling back to `storage-service` `/<vol>/cranos/images/`.
    pub fn open(path: &str) -> Result<Self, alloc::string::String> {
        Self::open_checked(path, None)
    }

    /// Opens a guest container image path while preserving ext4 I/O errors, `storage-service`
    /// `OP_STAT` failures, and unavailable-storage diagnostics instead of misreporting them as a
    /// confirmed missing image.
    pub fn open_checked(
        path: &str,
        storage_err: Option<&str>,
    ) -> Result<Self, alloc::string::String> {
        let ext4_err = match crate::ext4::OpenFile::open(path) {
            Ok(file) => return Ok(Self::Ext4(file)),
            Err(err) => err,
        };
        let ext4_confirmed_absent = matches!(
            ext4_err,
            "path not found" | "path not found on any mounted ext4 volume"
        );
        let no_ext4_volumes = ext4_err == "no ext4 NVMe volumes mounted";
        if !ext4_confirmed_absent && !no_ext4_volumes {
            return Err(alloc::format!("cannot open container image {path}: {ext4_err}"));
        }
        let img_name = path
            .rsplit('/')
            .next()
            .and_then(|f| f.strip_suffix(".img"))
            .unwrap_or("");
        let valid_img_name =
            !img_name.is_empty() && !img_name.contains('/') && !img_name.contains("..");
        let snap = crate::storage_bridge::snapshot_status();
        let mut storage_uncertain: Option<alloc::string::String> = None;
        let mut probed_any_storage_partition = false;

        for p in &snap.partitions {
            if p.esp {
                continue;
            }
            match p.owner {
                "storage_service" => {
                    if !valid_img_name {
                        continue;
                    }
                    if !crate::storage_bridge::is_service_ready() {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(alloc::format!(
                                "storage-service not ready for volume '{}'",
                                p.vol
                            ));
                        }
                        continue;
                    }
                    probed_any_storage_partition = true;
                    let svc_path = alloc::format!("/{}/cranos/images/{img_name}.img", p.vol);
                    match crate::storage_bridge::execute_vfs2_rpc(
                        &p.vol,
                        false,
                        cranos_runtime::vfs_bridge::OP_STAT,
                        0,
                        0,
                        0,
                        0,
                        svc_path.as_bytes().to_vec(),
                    ) {
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_OK
                                && (rep.arg1 & cranos_runtime::vfs_bridge::FLAG_IS_DIR) == 0
                                && rep.arg0 > 0 =>
                        {
                            return Ok(Self::Storage {
                                vol: p.vol.clone(),
                                image: OpenImage::new(svc_path)?,
                                len: rep.arg0,
                            });
                        }
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_ENOENT
                                || rep.status == cranos_runtime::vfs_bridge::STATUS_ENOTDIR => {}
                        Ok(rep) if rep.status == cranos_runtime::vfs_bridge::STATUS_OK => {
                            if storage_uncertain.is_none() {
                                storage_uncertain = Some(alloc::format!(
                                    "storage-service path '{svc_path}' is not a regular non-empty image"
                                ));
                            }
                        }
                        Ok(rep) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain = Some(alloc::format!(
                                    "storage-service OP_STAT on '{svc_path}' returned status {}",
                                    rep.status
                                ));
                            }
                        }
                        Err(st) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain = Some(alloc::format!(
                                    "storage-service OP_STAT on '{svc_path}' failed ({st})"
                                ));
                            }
                        }
                    }
                }
                "storage_mounting" | "unmounting" => {
                    if storage_uncertain.is_none() {
                        storage_uncertain = Some(alloc::format!("volume '{}' is {}", p.vol, p.owner));
                    }
                }
                _ => {
                    if p.fs != "ext4" {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(alloc::format!(
                                "volume '{}' ({}) is not mounted by storage-service",
                                p.vol, p.fs
                            ));
                        }
                    } else if valid_img_name {
                        let alt_path = alloc::format!("{}:/cranos/images/{img_name}.img", p.vol);
                        match crate::ext4::OpenFile::open(&alt_path) {
                            Ok(_) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(alloc::format!(
                                        "storage-service is unavailable for '/{}/cranos/images/{img_name}.img'",
                                        p.vol
                                    ));
                                }
                            }
                            Err("path not found") | Err("path not found on any mounted ext4 volume") => {}
                            Err(err) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(alloc::format!(
                                        "cannot probe '{alt_path}': {err}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(reason) = storage_uncertain {
            if let Some(svc_err) = storage_err {
                return Err(alloc::format!(
                    "container image unavailable for {path}: {reason}; {svc_err}"
                ));
            }
            return Err(alloc::format!("container image unavailable for {path}: {reason}"));
        }
        if no_ext4_volumes && !probed_any_storage_partition {
            if let Some(svc_err) = storage_err {
                return Err(alloc::format!(
                    "container image lookup unavailable for {path}: {ext4_err}; {svc_err}"
                ));
            }
            return Err(alloc::format!(
                "container image lookup unavailable for {path}: {ext4_err}"
            ));
        }
        Err(alloc::format!("container image not found: {path}"))
    }

    pub fn size(&self) -> u64 {
        match self {
            Self::Ext4(f) => f.size(),
            Self::Storage { len, .. } => *len,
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

    pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        match self {
            Self::Ext4(f) => f.read_at(offset, dst),
            Self::Storage { vol, image, .. } => {
                crate::storage_bridge::read_file_range(vol, &image.0, offset, dst)
            }
        }
    }
}

/// Backing storage attached to a guest `virtio-blk` MMIO device.
/// Lock-free single-slot mailbox allowing a dedicated AP VM to proxy
/// `virtio-blk` reads (and persistent volume writes) to BSP so `ext4` and `nvme`
/// remain strictly BSP-only.
pub struct ApBlkChannel {
    mailbox: ApBlkMailbox,
    offset: AtomicU64,
    dst_ptr: AtomicPtr<u8>,
    dst_len: AtomicUsize,
    is_write: AtomicBool,
    is_flush: AtomicBool,
    failed: AtomicBool,
    job: SpinMutex<Option<Job>>,
}

impl ApBlkChannel {
    pub const fn new() -> Self {
        Self {
            mailbox: ApBlkMailbox::new(),
            offset: AtomicU64::new(0),
            dst_ptr: AtomicPtr::new(core::ptr::null_mut()),
            dst_len: AtomicUsize::new(0),
            is_write: AtomicBool::new(false),
            is_flush: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            job: SpinMutex::new(None),
        }
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.mailbox.has_pending()
    }

    #[inline]
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Resets the channel to `Idle` before starting a new dedicated AP session.
    pub fn reset(&self) {
        self.is_write.store(false, Ordering::Relaxed);
        self.is_flush.store(false, Ordering::Relaxed);
        self.failed.store(false, Ordering::Relaxed);
        *self.job.lock() = None;
        self.mailbox.reset();
    }

    /// Aborts any pending or future AP block operation so teardown/cancellation can never deadlock.
    pub fn abort(&self) {
        self.mailbox.abort();
        *self.job.lock() = None;
    }

    /// Called on BSP to service one pending AP `virtio-blk` read against `file`.
    pub fn service_once(&self, file: &mut GuestDiskFile) -> bool {
        if !self.mailbox.has_pending() {
            return false;
        }
        let offset = self.offset.load(Ordering::Relaxed);
        let ptr = self.dst_ptr.load(Ordering::Relaxed);
        let len = self.dst_len.load(Ordering::Relaxed);
        let ok = if ptr.is_null() {
            false
        } else {
            let dst = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
            let mut done = 0usize;
            let mut all_ok = true;
            while done < dst.len() {
                match file.read_at(offset + done as u64, &mut dst[done..]) {
                    Ok(0) | Err(_) => {
                        all_ok = false;
                        break;
                    }
                    Ok(n) => done += n,
                }
            }
            all_ok
        };
        let _ = self.mailbox.complete(ok);
        true
    }

    /// Advances the request of the guest on the BSP. Returns `true` at its end. The guest waits
    /// meanwhile. The desktop core continues with its other work.
    pub fn service_volume_once(&self, volume: &mut Volume) -> bool {
        if !self.mailbox.has_pending() {
            return false;
        }
        let mut job = self.job.lock();
        let offset = self.offset.load(Ordering::Relaxed);
        let ptr = self.dst_ptr.load(Ordering::Relaxed);
        let len = self.dst_len.load(Ordering::Relaxed);
        let is_flush = self.is_flush.load(Ordering::Relaxed);
        let is_read = !is_flush && !self.is_write.load(Ordering::Relaxed);
        if job.is_none() {
            *job = if is_flush {
                volume.start(Request::Flush)
            } else if ptr.is_null() {
                None
            } else if is_read {
                volume.start(Request::Read(offset, len))
            } else {
                let src = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
                volume.start(Request::Write(offset, src))
            };
        }
        let ok = match job.as_mut().map(Job::poll) {
            None => false,
            Some(None) => return false,
            Some(Some((disk, result))) => {
                *job = None;
                volume.finish(disk, !is_read && result.is_err());
                if let Ok(data) = &result
                    && is_read
                {
                    unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
                }
                result.is_ok()
            }
        };
        if volume.failed() {
            self.failed.store(true, Ordering::Release);
        }
        let _ = self.mailbox.complete(ok);
        true
    }

    fn transfer_blocking(&self, offset: u64, ptr: *mut u8, len: usize, is_write: bool) -> bool {
        if self.mailbox.is_aborted() {
            return false;
        }
        self.offset.store(offset, Ordering::Relaxed);
        self.dst_ptr.store(ptr, Ordering::Relaxed);
        self.dst_len.store(len, Ordering::Relaxed);
        self.is_write.store(is_write, Ordering::Relaxed);
        self.is_flush.store(false, Ordering::Relaxed);
        if !self.mailbox.submit() {
            return false;
        }
        crate::smp::wake_bsp();
        loop {
            if let Some(ok) = self.mailbox.poll_result() {
                return ok;
            }
            core::hint::spin_loop();
        }
    }

    fn flush_blocking(&self) -> bool {
        if self.mailbox.is_aborted() {
            return false;
        }
        self.offset.store(0, Ordering::Relaxed);
        self.dst_ptr.store(core::ptr::null_mut(), Ordering::Relaxed);
        self.dst_len.store(0, Ordering::Relaxed);
        self.is_write.store(false, Ordering::Relaxed);
        self.is_flush.store(true, Ordering::Relaxed);
        if !self.mailbox.submit() {
            return false;
        }
        crate::smp::wake_bsp();
        loop {
            if let Some(ok) = self.mailbox.poll_result() {
                return ok;
            }
            core::hint::spin_loop();
        }
    }

    fn read_exact_blocking(&self, offset: u64, dst: &mut [u8]) -> bool {
        self.transfer_blocking(offset, dst.as_mut_ptr(), dst.len(), false)
    }

    fn write_exact_blocking(&self, offset: u64, src: &[u8]) -> bool {
        self.transfer_blocking(offset, src.as_ptr().cast_mut(), src.len(), true)
    }
}

pub enum BlkBacking<'a> {
    Slice(&'a [u8]),
    RamRw(&'a mut [u8]),
    File(GuestDiskFile),
    Volume(Volume),
    ApProxy {
        len: u64,
        channel: &'a ApBlkChannel,
    },
    ApVolumeProxy {
        len: u64,
        channel: &'a ApBlkChannel,
    },
    StoragePartProxy {
        generation: u64,
        slot: usize,
        len: u64,
        rw: bool,
    },
}

impl BlkBacking<'_> {
    /// Total byte capacity of the disk image.
    pub fn len(&self) -> u64 {
        match self {
            Self::Slice(s) => s.len() as u64,
            Self::RamRw(s) => s.len() as u64,
            Self::File(f) => f.size(),
            Self::Volume(v) => v.len,
            Self::ApProxy { len, .. }
            | Self::ApVolumeProxy { len, .. }
            | Self::StoragePartProxy { len, .. } => *len,
        }
    }

    fn is_writable(&self) -> bool {
        matches!(
            self,
            Self::RamRw(_)
                | Self::Volume(_)
                | Self::ApVolumeProxy { .. }
                | Self::StoragePartProxy { rw: true, .. }
        )
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > self.len() {
            return false;
        }
        match self {
            Self::Slice(s) => {
                dst.copy_from_slice(&s[offset as usize..end as usize]);
                true
            }
            Self::RamRw(s) => {
                dst.copy_from_slice(&s[offset as usize..end as usize]);
                true
            }
            Self::Volume(v) => v.read(offset, dst),
            Self::File(f) => {
                let mut done = 0usize;
                while done < dst.len() {
                    match f.read_at(offset + done as u64, &mut dst[done..]) {
                        Ok(0) | Err(_) => return false,
                        Ok(n) => done += n,
                    }
                }
                true
            }
            Self::ApProxy { channel, .. } | Self::ApVolumeProxy { channel, .. } => {
                channel.read_exact_blocking(offset, dst)
            }
            Self::StoragePartProxy {
                generation, slot, ..
            } => crate::storage_bridge::STORAGE_PART_BLK_CHANNEL.transfer_blocking(
                *generation,
                *slot,
                offset,
                dst.as_mut_ptr(),
                dst.len(),
                false,
            ),
        }
    }

    fn write_exact_at(&mut self, offset: u64, src: &[u8]) -> bool {
        let Some(end) = offset.checked_add(src.len() as u64) else {
            return false;
        };
        match self {
            Self::Volume(v) => v.write(offset, src),
            Self::ApVolumeProxy { len, channel } if end <= *len => {
                channel.write_exact_blocking(offset, src)
            }
            Self::StoragePartProxy {
                generation,
                slot,
                len,
                rw: true,
            } if end <= *len => crate::storage_bridge::STORAGE_PART_BLK_CHANNEL.transfer_blocking(
                *generation,
                *slot,
                offset,
                src.as_ptr() as *mut u8,
                src.len(),
                true,
            ),
            Self::RamRw(s) if end <= s.len() as u64 => {
                s[offset as usize..end as usize].copy_from_slice(src);
                true
            }
            _ => false,
        }
    }

    fn flush(&mut self) -> bool {
        match self {
            Self::Volume(v) => v.flush(),
            Self::ApVolumeProxy { channel, .. } => channel.flush_blocking(),
            Self::StoragePartProxy {
                generation,
                slot,
                rw: true,
                ..
            } => crate::storage_bridge::STORAGE_PART_BLK_CHANNEL.flush_blocking(*generation, *slot),
            Self::RamRw(_) | Self::Slice(_) | Self::File(_) | Self::ApProxy { .. } | Self::StoragePartProxy { .. } => true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuCtrlRole {
    /// GPU-service micro-VM `0xD000_5000` host<->service `"CGPU"` control stream.
    Service,
    /// Opt-in VR app-guest `0xD000_5000` guest<->host `"CNVG"` NVENC side channel.
    GuestNvenc(ClientGrant),
    /// Opt-in VR app-guest `0xD000_6000` guest<->host `"CVRB"` VR session bus.
    GuestVrBus(ClientGrant),
}

/// Guest-visible MMIO peripheral bus backed by disposable slices or streamed read-only ext4 files.
pub struct MmioBus<'a> {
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
    blk: VirtioMmioDev,
    blk_rw: VirtioMmioDev,
    volume: Option<(VirtioMmioDev, BlkBacking<'a>)>,
    render: Option<render_queue::Control>,
    venus: Option<venus_queue::VenusDevice>,
    local_venus_bridge: Option<&'a mut VenusBridge>,
    gpu_ctrl: Option<(VirtioMmioDev, GpuCtrlRole)>,
    vr_bus: Option<(VirtioMmioDev, ClientGrant)>,
    balloon: Option<(VirtioMmioDev, BalloonTracker)>,
    balloon_reclaims: Vec<u64>,
    storage_parts: Vec<(VirtioMmioDev, BlkBacking<'a>, String)>,
    console_out: Vec<u8>,
    console_rx: &'a [u8],
    console_rx_pos: usize,
    blk_ro: BlkBacking<'a>,
    blk_rw_backing: BlkBacking<'a>,
    blk_reads: u32,
    blk_writes: u32,
    blk_writes_rejected: u32,
}

impl<'a> MmioBus<'a> {
    /// Creates an MMIO bus with optional read-only `virtio-blk` backing and console RX input bytes.
    pub fn new(blk_ro: BlkBacking<'a>, console_rx: &'a [u8]) -> Self {
        Self::new_with_rw(blk_ro, BlkBacking::Slice(&[]), console_rx)
    }

    /// Creates an MMIO bus with read-only (`0xD000_1000`) and optional read-write (`0xD000_2000`) disks.
    pub fn new_with_rw(blk_ro: BlkBacking<'a>, blk_rw_backing: BlkBacking<'a>, console_rx: &'a [u8]) -> Self {
        let rw_feat = if blk_rw_backing.is_writable() { VIRTIO_BLK_F_FLUSH } else { VIRTIO_BLK_F_RO };
        Self {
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
            blk: VirtioMmioDev::new(VIRTIO_DEV_BLK, VIRTIO_BLK_F_RO, 1),
            volume: None,
            blk_rw: VirtioMmioDev::new(VIRTIO_DEV_BLK, rw_feat, 1),
            console_out: Vec::new(),
            console_rx,
            console_rx_pos: 0,
            blk_ro,
            blk_rw_backing,
            blk_reads: 0,
            blk_writes: 0,
            blk_writes_rejected: 0,
        }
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

    pub fn enable_render(&mut self, owner: cranos_runtime::surface::Binding, backend: render::Backend) {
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
        self.render.as_ref().is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
            || self.venus.as_ref().is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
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
        self.volume = Some((VirtioMmioDev::new(VIRTIO_DEV_BLK, VIRTIO_BLK_F_FLUSH, 1), BlkBacking::Volume(volume)));
    }

    /// See [`crate::guest_volume::Volume::superblock_fingerprint`]. Returns 0 without an open home.
    pub fn home_fingerprint(&mut self) -> u64 {
        match &mut self.volume {
            Some((_, BlkBacking::Volume(volume))) => volume.superblock_fingerprint(),
            _ => 0,
        }
    }

    pub fn attach_volume_proxy(&mut self, len: u64, channel: &'a ApBlkChannel) {
        self.volume = Some((
            VirtioMmioDev::new(VIRTIO_DEV_BLK, VIRTIO_BLK_F_FLUSH, 1),
            BlkBacking::ApVolumeProxy { len, channel },
        ));
    }

    pub fn attach_storage_partitions(&mut self, generation: u64, slots: &[LeasedPartitionSlot]) {
        self.storage_parts.clear();
        for s in slots.iter().take(MAX_STORAGE_PARTITIONS) {
            // Linux sends no flush to a disk without this feature. An fsync would then end before
            // the data leaves the write cache of the drive.
            let feat = if s.rw { VIRTIO_BLK_F_FLUSH } else { VIRTIO_BLK_F_RO };
            self.storage_parts.push((
                VirtioMmioDev::new(VIRTIO_DEV_BLK, feat, 1),
                BlkBacking::StoragePartProxy {
                    generation,
                    slot: s.slot,
                    len: s.desc.byte_len,
                    rw: s.rw,
                },
                s.serial.clone(),
            ));
        }
    }

    pub fn volume_irq_pending(&self) -> bool {
        self.volume.as_ref().is_some_and(|(dev, _)| dev.irq_status & 1 != 0)
            || self.storage_parts.iter().any(|(dev, _, _)| (dev.irq_status & 1) != 0)
    }

    pub fn volume_failed(&self) -> bool {
        match &self.volume {
            Some((_, BlkBacking::Volume(v))) => v.failed(),
            Some((_, BlkBacking::ApVolumeProxy { channel, .. })) => channel.failed(),
            _ => false,
        }
    }

    fn read32(&self, gpa: u64) -> u32 {
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200 {
                return self.storage_parts.get(idx).map_or(0, |(dev, backing, _)| {
                    dev.read32(off, backing.len() / 512)
                });
            }
            return 0;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            return self.volume.as_ref().map_or(0, |(dev, backing)| {
                dev.read32((gpa - VOLUME_BASE) as u32, backing.len()/512)
            });
        }
        if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) {
            return self
                .gpu_ctrl
                .as_ref()
                .map_or(0, |(dev, _)| dev.read32((gpa - GPU_CTRL_BASE) as u32, 0));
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
            return self.render.as_ref().map_or(0, |gpu| gpu.dev.read32((gpa - RENDER_BASE) as u32, 0));
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa) {
            return self.console.read32((gpa - VIRTIO_MMIO_BASE) as u32, 0);
        }
        if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            let sectors = self.blk_ro.len() / 512;
            return self.blk.read32((gpa - VIRTIO_BLK_MMIO_BASE) as u32, sectors);
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            let sectors = self.blk_rw_backing.len() / 512;
            return self.blk_rw.read32((gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32, sectors);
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
                    let take = (len as usize).min(MAX_CONSOLE_BYTES.saturating_sub(self.console_out.len()));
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
                            mem.write_bytes(addr, &self.console_rx[self.console_rx_pos..self.console_rx_pos + take])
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
        let ensure_ram = &mut |addr, len| {
            prepare_write(addr, len);
        };
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200
                && let Some((dev, backing, serial)) = self.storage_parts.get_mut(idx)
                && dev.write32(off, val).is_some()
            {
                let mut id_bytes = Vec::with_capacity(serial.len() + 1);
                id_bytes.extend_from_slice(serial.as_bytes());
                id_bytes.push(0);
                unsafe {
                    service_blk_dev(
                        dev,
                        backing,
                        &id_bytes,
                        &mut self.blk_reads,
                        &mut self.blk_writes,
                        &mut self.blk_writes_rejected,
                        mem,
                        ensure_ram,
                    );
                }
            }
            return;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            if let Some((dev, backing)) = &mut self.volume
                && dev.write32((gpa - VOLUME_BASE) as u32, val).is_some()
            {
                unsafe {
                    service_blk_dev(
                        dev,
                        backing,
                        b"cranos-volume\0",
                        &mut self.blk_reads,
                        &mut self.blk_writes,
                        &mut self.blk_writes_rejected,
                        mem,
                        ensure_ram,
                    );
                }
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
            if self.blk.write32((gpa - VIRTIO_BLK_MMIO_BASE) as u32, val).is_some() {
                unsafe {
                    service_blk_dev(
                        &mut self.blk,
                        &mut self.blk_ro,
                        b"cranos-virtio-blk\0",
                        &mut self.blk_reads,
                        &mut self.blk_writes,
                        &mut self.blk_writes_rejected,
                        mem,
                        ensure_ram,
                    );
                }
            }
            return;
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            if self.blk_rw.write32((gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32, val).is_some() {
                unsafe {
                    service_blk_dev(
                        &mut self.blk_rw,
                        &mut self.blk_rw_backing,
                        b"cranos-blk-rw\0",
                        &mut self.blk_reads,
                        &mut self.blk_writes,
                        &mut self.blk_writes_rejected,
                        mem,
                        ensure_ram,
                    );
                }
            }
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
                0x320..=0x370 if (off & 0xF) == 0 => self.lapic_lvt[((off - 0x320) >> 4) as usize] = val,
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
            self.blk_reads,
            self.blk_writes_rejected,
            self.console.notifies + self.blk.notifies + self.blk_rw.notifies,
        )
    }

    /// Returns `true` while the read-only `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_irq_pending(&self) -> bool {
        (self.blk.irq_status & 1) != 0
    }

    /// Returns `true` while the read-write workspace `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_rw_irq_pending(&self) -> bool {
        (self.blk_rw.irq_status & 1) != 0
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
        out.push(self.blk.snapshot(VIRTIO_BLK_MMIO_BASE));
        out.push(self.blk_rw.snapshot(VIRTIO_BLK_RW_MMIO_BASE));
        if let Some((ref dev, _)) = self.volume {
            out.push(dev.snapshot(VOLUME_BASE));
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
                    if let Some((ref mut dev, _)) = self.volume {
                        dev.restore(d);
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
        let Some(head) = (unsafe { dev.queues[0].pop_avail(mem) }) else {
            return false;
        };
        let mut idx = head;
        let mut wrote = false;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) })
            else {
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
            crate::gpu_bridge::clear_service_hypercall_wake();
            return true;
        }
        return false;
    }
    let mut progressed = false;
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let has_tx = match role {
            GpuCtrlRole::Service => crate::gpu_bridge::service_port_ready(),
            GpuCtrlRole::GuestNvenc(grant) => crate::gpu_bridge::has_guest_nvenc_tx(grant),
            GpuCtrlRole::GuestVrBus(grant) => crate::gpu_bridge::has_guest_vr_bus_tx(grant),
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
                                if let Err(err) = crate::gpu_bridge::push_guest_nvenc_rx(grant, slice)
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
                        for (dst, chunk) in pfn_buf[..batch]
                            .iter_mut()
                            .zip(byte_buf[..byte_len].chunks_exact(4))
                        {
                            *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        }
                        if qidx == BALLOON_VQ_INFLATE {
                            tracker.inflate_pfns(&pfn_buf[..batch], reclaims);
                        } else {
                            tracker.deflate_pfns(&pfn_buf[..batch]);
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

#[expect(clippy::too_many_arguments)]
unsafe fn service_blk_dev(
    dev: &mut VirtioMmioDev,
    backing: &mut BlkBacking<'_>,
    dev_id: &[u8],
    reads: &mut u32,
    writes: &mut u32,
    rejected: &mut u32,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize),
) {
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let Some(head) = (unsafe { dev.queues[0].pop_avail(mem) }) else {
            break;
        };
        let mut chain = [(0u64, 0u32, 0u16); MAX_QUEUE_SIZE as usize];
        let mut count = 0usize;
        let mut idx = head;
        while count < chain.len() {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) })
            else {
                break;
            };
            chain[count] = (addr, len, flags);
            count += 1;
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        let written = if count >= 2 {
            let (h_addr, h_len, h_flags) = chain[0];
            let (s_addr, s_len, s_flags) = chain[count - 1];
            let hdr_ok = (h_flags & VRING_DESC_F_WRITE) == 0 && h_len >= 16;
            let st_ok = (s_flags & VRING_DESC_F_WRITE) != 0 && s_len >= 1;
            if hdr_ok && st_ok {
                let req_type = unsafe { mem.read_u32(h_addr) };
                let sector = unsafe { mem.read_u64(h_addr.saturating_add(8)) };
                let res = match (req_type, sector) {
                    (Some(VIRTIO_BLK_T_IN), Some(sec)) if count >= 3 => {
                        let mut cur_off = sec.checked_mul(512);
                        let mut total_bytes = 0u32;
                        let mut ok_all = true;
                        for &(d_addr, d_len, d_flags) in &chain[1..count - 1] {
                            let d_sz = d_len as usize;
                            let Some(mut off) = cur_off else {
                                ok_all = false;
                                break;
                            };
                            if (d_flags & VRING_DESC_F_WRITE) == 0
                                || (d_sz % 512) != 0
                                || mem.layout().gpa_to_offset(d_addr, d_sz).is_none()
                            {
                                ok_all = false;
                                break;
                            }
                            ensure_ram(d_addr, d_sz);
                            let ok_chunk = unsafe {
                                mem.visit_chunks(d_addr, d_sz, |hpa, avail| {
                                    let dst = core::slice::from_raw_parts_mut(hpa as *mut u8, avail);
                                    if !backing.read_exact_at(off, dst) {
                                        return false;
                                    }
                                    off = off.saturating_add(avail as u64);
                                    true
                                })
                            };
                            if !ok_chunk {
                                ok_all = false;
                                break;
                            }
                            cur_off = Some(off);
                            total_bytes = total_bytes.saturating_add(d_len);
                        }
                        if ok_all {
                            *reads = reads.saturating_add(1);
                            (VIRTIO_BLK_S_OK, total_bytes.saturating_add(1))
                        } else {
                            (VIRTIO_BLK_S_IOERR, 1)
                        }
                    }
                    (Some(VIRTIO_BLK_T_OUT), Some(sec)) if backing.is_writable() && count >= 3 => {
                        let mut cur_off = sec.checked_mul(512);
                        let mut ok_all = true;
                        for &(d_addr, d_len, d_flags) in &chain[1..count - 1] {
                            let d_sz = d_len as usize;
                            let Some(mut off) = cur_off else {
                                ok_all = false;
                                break;
                            };
                            if (d_flags & VRING_DESC_F_WRITE) != 0
                                || (d_sz % 512) != 0
                                || mem.layout().gpa_to_offset(d_addr, d_sz).is_none()
                            {
                                ok_all = false;
                                break;
                            }
                            ensure_ram(d_addr, d_sz);
                            let ok_chunk = unsafe {
                                mem.visit_chunks(d_addr, d_sz, |hpa, avail| {
                                    let src = core::slice::from_raw_parts(hpa as *const u8, avail);
                                    if !backing.write_exact_at(off, src) {
                                        return false;
                                    }
                                    off = off.saturating_add(avail as u64);
                                    true
                                })
                            };
                            if !ok_chunk {
                                ok_all = false;
                                break;
                            }
                            cur_off = Some(off);
                        }
                        if ok_all {
                            *writes = writes.saturating_add(1);
                            (VIRTIO_BLK_S_OK, 1)
                        } else {
                            (VIRTIO_BLK_S_IOERR, 1)
                        }
                    }
                    (Some(VIRTIO_BLK_T_FLUSH), _) => {
                        let ok = backing.flush();
                        (if ok { VIRTIO_BLK_S_OK } else { VIRTIO_BLK_S_IOERR }, 1)
                    }
                    (Some(VIRTIO_BLK_T_GET_ID), _) if count >= 3 => {
                        let (d_addr, d_len, d_flags) = chain[1];
                        let take = dev_id.len().min(d_len as usize);
                        if (d_flags & VRING_DESC_F_WRITE) != 0
                            && mem.layout().gpa_to_offset(d_addr, take).is_some()
                        {
                            ensure_ram(d_addr, take);
                            if unsafe { mem.write_bytes(d_addr, &dev_id[..take]) } {
                                (VIRTIO_BLK_S_OK, (take as u32).saturating_add(1))
                            } else {
                                (VIRTIO_BLK_S_IOERR, 1)
                            }
                        } else {
                            (VIRTIO_BLK_S_IOERR, 1)
                        }
                    }
                    (Some(_), Some(_)) => {
                        *rejected = rejected.saturating_add(1);
                        (VIRTIO_BLK_S_UNSUPP, 1)
                    }
                    _ => (VIRTIO_BLK_S_IOERR, 1),
                };
                if mem.layout().gpa_to_offset(s_addr, 1).is_some() {
                    ensure_ram(s_addr, 1);
                    let _ = unsafe { mem.write_u8(s_addr, res.0) };
                }
                res.1
            } else {
                0
            }
        } else {
            0
        };
        ensure_used_ring(&dev.queues[0], ensure_ram);
        if unsafe { dev.queues[0].push_used(mem, head, written) } {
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

fn modrm_len(code: &[u8], pos: usize) -> Option<(u8, usize)> {
    let m = *code.get(pos)?;
    let md = m >> 6;
    let reg = (m >> 3) & 7;
    let rm = m & 7;
    let mut len = 1usize;
    if md != 3 && rm == 4 {
        let sib = *code.get(pos + 1)?;
        len += 1;
        if md == 0 && (sib & 7) == 5 {
            len += 4;
        }
    } else if md == 0 && rm == 5 {
        len += 4;
    }
    len += match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (pos + len <= code.len()).then_some((reg, len))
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
#[expect(clippy::too_many_arguments)]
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
    let mut pos = 0usize;
    let mut op16 = false;
    let mut rex = 0u8;
    while pos < 4 {
        match code[pos] {
            0x66 => {
                op16 = true;
                pos += 1;
            }
            0x2E | 0x3E | 0x64 | 0x65 => pos += 1,
            b @ 0x40..=0x4F => {
                rex = b;
                pos += 1;
                break;
            }
            _ => break,
        }
    }
    let rex_r = (rex & 0x04) << 1;
    let rex_w = (rex & 0x08) != 0;
    let op = *code.get(pos)?;
    pos += 1;
    let len = match op {
        0x8A => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let v = handler(MmioOp::Read(gpa, AccessWidth::Byte))?;
            write_gpr(reg | rex_r, 1, v as u64, rax, regs);
            pos + ml
        }
        0x8B => {
            let (reg, ml) = modrm_len(&code, pos)?;
            if rex_w {
                let lo = handler(MmioOp::Read(gpa, AccessWidth::Dword))? as u64;
                let hi = handler(MmioOp::Read(gpa.checked_add(4)?, AccessWidth::Dword))? as u64;
                write_gpr(reg | rex_r, 8, (hi << 32) | lo, rax, regs);
            } else if op16 {
                let v = handler(MmioOp::Read(gpa, AccessWidth::Word))?;
                write_gpr(reg | rex_r, 2, v as u64, rax, regs);
            } else {
                let v = handler(MmioOp::Read(gpa, AccessWidth::Dword))?;
                write_gpr(reg | rex_r, 4, v as u64, rax, regs);
            }
            pos + ml
        }
        0x88 => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let v = (read_gpr(reg | rex_r, *rax, regs) & 0xFF) as u32;
            handler(MmioOp::Write(gpa, AccessWidth::Byte, v))?;
            pos + ml
        }
        0x89 => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let v = read_gpr(reg | rex_r, *rax, regs);
            if rex_w {
                handler(MmioOp::Write(gpa, AccessWidth::Dword, v as u32))?;
                handler(MmioOp::Write(
                    gpa.checked_add(4)?,
                    AccessWidth::Dword,
                    (v >> 32) as u32,
                ))?;
            } else if op16 {
                handler(MmioOp::Write(gpa, AccessWidth::Word, (v & 0xFFFF) as u32))?;
            } else {
                handler(MmioOp::Write(gpa, AccessWidth::Dword, v as u32))?;
            }
            pos + ml
        }
        0xC6 => {
            let (_, ml) = modrm_len(&code, pos)?;
            let val = *code.get(pos + ml)? as u32;
            handler(MmioOp::Write(gpa, AccessWidth::Byte, val))?;
            pos + ml + 1
        }
        0xC7 => {
            let (_, ml) = modrm_len(&code, pos)?;
            let imm_sz = if op16 { 2 } else { 4 };
            let imm_slice = code.get(pos + ml..pos + ml + imm_sz)?;
            if imm_sz == 2 {
                let val = u16::from_le_bytes([imm_slice[0], imm_slice[1]]) as u32;
                handler(MmioOp::Write(gpa, AccessWidth::Word, val))?;
            } else {
                let val = u32::from_le_bytes([imm_slice[0], imm_slice[1], imm_slice[2], imm_slice[3]]);
                if rex_w {
                    let sign_ext = (val as i32 as i64) as u64;
                    handler(MmioOp::Write(gpa, AccessWidth::Dword, sign_ext as u32))?;
                    handler(MmioOp::Write(
                        gpa.checked_add(4)?,
                        AccessWidth::Dword,
                        (sign_ext >> 32) as u32,
                    ))?;
                } else {
                    handler(MmioOp::Write(gpa, AccessWidth::Dword, val))?;
                }
            }
            pos + ml + imm_sz
        }
        0x0F => {
            let op2 = *code.get(pos)?;
            pos += 1;
            let (reg, ml) = modrm_len(&code, pos)?;
            let width = match op2 {
                0xB6 => AccessWidth::Byte,
                0xB7 => AccessWidth::Word,
                _ => return None,
            };
            let v = handler(MmioOp::Read(gpa, width))?;
            write_gpr(reg | rex_r, 4, v as u64, rax, regs);
            pos + ml
        }
        _ => return None,
    };
    Some(len as u64)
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
                let aligned = addr & !3;
                let shift = ((addr & 3) * 8) as u32;
                let raw = bus.read32(aligned) >> shift;
                let masked = match width {
                    AccessWidth::Byte => raw & 0xFF,
                    AccessWidth::Word => raw & 0xFFFF,
                    AccessWidth::Dword => raw,
                };
                Some(masked)
            }
            MmioOp::Write(addr, width, val) => {
                if !MmioBus::handles(addr) {
                    return None;
                }
                let aligned = addr & !3;
                let shift = ((addr & 3) * 8) as u32;
                let shifted = match width {
                    AccessWidth::Byte => (val & 0xFF) << shift,
                    AccessWidth::Word => (val & 0xFFFF) << shift,
                    AccessWidth::Dword => val,
                };
                bus.write32(aligned, shifted, mem, ensure_ram);
                Some(0)
            }
        })
    }
}
