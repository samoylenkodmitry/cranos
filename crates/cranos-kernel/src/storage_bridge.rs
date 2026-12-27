//! Kernel host broker for the isolated single-owner multi-FS `storage-service` micro-VM.
//!
//! Each start of the storage service has a [`Service`] with the state of its requests. The table of
//! the partitions tells which service has a volume.
//!
//! Coordinates exclusive physical partition leases ([`StorageLeaseTable`]), bounds-checked
//! VirtIO-blk sector I/O proxying ([`StoragePartBlkChannel`]), and synchronous bulk `VFS2`
//! POSIX RPCs (`HC_STORAGE_SVC_HELLO`, `HC_STORAGE_SVC_RECV`, `HC_STORAGE_SVC_SEND`) so
//! multiple concurrent containers and CranOS native apps share `ext4`, `ntfs3`, `btrfs`,
//! `xfs`, `exfat`, `vfat`, `f2fs`, and `iso9660` partitions safely without dual-mount corruption.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::task::Poll;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::guest_bell::{GuestBell, NextRequest};
use cranos_runtime::guest_user::PageFault;
use cranos_runtime::last_save::Refusal;
use cranos_runtime::read_later::Request as Question;
use cranos_runtime::session_end::Disks;
use cranos_runtime::disk_look::{self, Look};
use cranos_runtime::document;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    append_host_vfs_readdir_footer_into, append_host_vfs_readdir_page_into, copy_str_stack,
    partition_owner_status, write_guest_folder_child_rel_into, write_host_vfs_readdir_prefix_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    build_guest_folder_child_payload_into, build_guest_folder_rename_payload_into,
    format_storage_service_image_path_into,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::vec_into_utf8_lossy;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::ld_userdrv_zygote_hotpath::copy_utf8_prefix_into;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    validate_readdir_page, write_disk_fallback_name_into, write_host_vfs_path_ok_json_into,
    write_host_vfs_stat_json_into, write_host_vfs_statfs_json_into,
    write_host_vfs_written_json_into, write_storage_eject_json_into, write_storage_mkdir_err_into,
    write_storage_publish_fsync_err_into, write_storage_request_err_into,
    write_storage_ro_reason_into, write_storage_short_write_err_into,
    write_storage_status_err_into, write_storage_text_limit_err_into,
    write_storage_text_parts_into,
};
use cranos_runtime::sticks;
use cranos_runtime::storage_rpc::{
    EJECT_STILL_SAVES, RpcTicket, STATUS_NOT_SENT, StorageRpcBroker, VfsMessage,
};
use cranos_runtime::storage_service::{
    CLAIMED_WRITE, DirectRead, Ext4Part, FsKind, LeasedPartitionSlot, MAX_STORAGE_PARTITIONS,
    PartitionDesc, PartitionOwner, Restarts, StorageLeaseTable,
};
use cranos_runtime::storage_vfs_hotpath::{
    StoragePartitionView, decode_vfs2_reply_header, iter_readdir_page,
    normalize_service_host_path_into, parse_storage_hello, split_normalized_service_path,
    write_host_vfs_read_json, write_storage_status_json,
};
use cranos_runtime::unsaved_files::{self, Unsaved};
use cranos_runtime::user_message;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_CREATE, OP_FSYNC, OP_MKDIR,
    OP_OPEN_VOLUME, OP_READ, OP_READDIR, OP_RENAME, OP_RMDIR, OP_STAT, OP_STATFS, OP_SYNC_UNMOUNT, OP_SYNC_VOLUME,
    OP_REPLACE, OP_UNLINK, OP_WRITE, REPLACE_LATER, STATUS_EEXIST, STATUS_EIO, STATUS_EROFS, STATUS_OK, VFS2_MAGIC,
};
use cranos_runtime::windows_disk::WindowsDisk;

use crate::blk_channel::{ApBlkChannel, Reply, Request};
use crate::file_claim::Opening;
use crate::nvme::{self, Job, OpenDisk};
use crate::read_later::{all, look_later};
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::save;

mod eject;
mod rpc;
use eject::{LastEject, LastStep, PendingEject, ServiceView};
use rpc::RpcMailbox;

/// `storage-service` handshake registering mounted `(vol_name, rw)` partitions.
pub(crate) const HC_STORAGE_SVC_HELLO: u64 = 0xC4A0_0015;
/// `storage-service` poll/fetch of the next host-validated `VFS2` request frame.
pub(crate) const HC_STORAGE_SVC_RECV: u64 = 0xC4A0_0016;
/// `storage-service` submission of the completed `VFS2` reply frame.
pub(crate) const HC_STORAGE_SVC_SEND: u64 = 0xC4A0_0017;

pub(crate) static LEASES: SpinMutex<StorageLeaseTable> = SpinMutex::new(StorageLeaseTable::new());
/// Set when `storage-service` state transitions so System Settings redraws immediately.
static UI_CHANGED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once after `storage-service` changes state (starting/ready/stopped).
pub fn take_ui_changed() -> bool {
    UI_CHANGED.swap(false, Ordering::AcqRel)
}
/// Programs wait so long for their files after a crash of the service.
const RESTART_NS: u64 = 30_000_000_000;

/// One storage guest and the requests to its volumes.
pub struct Service {
    /// The number of the present start, or 0 without one. No two starts have the same number.
    generation: AtomicU64,
    /// The time of the present start.
    began_ns: AtomicU64,
    ready: AtomicBool,
    guests_stay_in_folder: AtomicBool,
    new_entries_take_owner: AtomicBool,
    marks_homes: AtomicBool,
    sums_homes: AtomicBool,
    can_replace: AtomicBool,
    syncs_volumes: AtomicBool,
    opens_volumes: AtomicBool,
    stopping: AtomicBool,
    /// The service took an eject. It ends by itself when everything is saved.
    eject_received: AtomicBool,
    /// The desktop core waited in vain for a stick behind this service.
    slow: AtomicBool,
    restarts: SpinMutex<Restarts>,
    /// The last start that ended.
    ended: AtomicU64,
    /// The time of the next start after a crash. 0 means none.
    restart_ns: AtomicU64,
    /// The programs wait for this start until this time.
    back_until_ns: AtomicU64,
    /// Generation currently being ejected by a UI button or HTTP caller (0 = none).
    eject_gen: AtomicU64,
    polling: AtomicBool,
    pooled_slot: AtomicU32,
    pub(crate) disks: StoragePartBlkChannel,
    broker: SpinMutex<StorageRpcBroker>,
    rpc: RpcMailbox,
    /// Wakes a service that sleeps until its next request.
    bell: GuestBell,
    next_request: NextRequest,
    /// The volumes of a service that still gets the open claims. Lock this before `broker`. Lock
    /// `LEASES` after both.
    opening: SpinMutex<Option<Opening>>,
    /// Opens the volumes of a disk that gave no answer at the start.
    late: SpinMutex<Option<Pin<Box<dyn Future<Output = bool> + Send>>>>,
    /// The next look for such a disk.
    late_ns: AtomicU64,
    /// This start got all volumes only for reading, because a Linux can sleep on a disk.
    only_reads: AtomicBool,
    user_eject: SpinMutex<Option<PendingEject<crate::net::HttpClient>>>,
    last_eject: SpinMutex<Option<LastEject>>,
}

/// The storage guests that can run at the same time: one for the disks in the computer and one for
/// each open USB stick.
static SERVICES: [Service; 1 + sticks::OPEN] =
    [Service::new(0), Service::new(1), Service::new(2), Service::new(3), Service::new(4)];

/// The service with the disks in the computer.
pub(crate) fn main_service() -> &'static Service {
    &SERVICES[0]
}

pub(crate) fn services() -> &'static [Service] {
    &SERVICES
}

/// The service for the open stick at this place. See [`crate::sticks`].
pub(crate) fn stick_service(place: usize) -> &'static Service {
    &SERVICES[1 + place]
}

/// The service that opens this volume. A closed stick has none.
fn service_for_volume(vol: &str) -> Option<&'static Service> {
    if sticks::is_stick(vol) { crate::sticks::place(vol).map(stick_service) } else { Some(main_service()) }
}

/// Returns true when the service of this volume takes requests.
pub fn is_ready_for(vol: &str) -> bool {
    service_for_volume(vol).is_some_and(Service::is_ready)
}

/// Starts the service of this volume when it does not run.
pub async fn ensure_ready_for(vol: &str) -> Result<(), String> {
    if sticks::is_stick(vol) { crate::sticks::open(vol).await } else { ensure_service_ready().await }
}

fn service_with(generation: u64) -> Option<&'static Service> {
    SERVICES.iter().find(|service| generation != 0 && service.generation() == generation)
}

/// The service that got the request. A ticket names it.
fn service_for(ticket: RpcTicket) -> &'static Service {
    SERVICES.get(ticket.broker()).unwrap_or(main_service())
}

/// Advances the requests of the storage guests to their disks.
pub(crate) fn serve_disks() {
    for service in &SERVICES {
        service.serve_disks();
    }
}

/// The guest has not mounted the partition yet. It does nothing else until all its mounts end, so a silent
/// disk makes the partition [`LATE`].
const OPENS: u8 = 0;
/// The guest mounted the partition. Its requests wait for the disk as long as the driver does.
const OPEN: u8 = 1;
/// The disk gives no answer. Each request of the guest gets an error at once, so the start goes on without
/// this partition. [`Service::open_late`] opens it when the disk answers.
const LATE: u8 = 2;
/// The time between two looks for a disk that answers again.
const LATE_NS: u64 = 1_000_000_000;
/// The same after a fault that can stay, for example a volume that does not mount.
const LATE_FAULT_NS: u64 = 30_000_000_000;

/// One partition of the storage guest. It has its own view of the disk, so a lost write of this
/// partition gives an error to its next flush, also when another partition sent a flush before.
struct Part {
    channel: ApBlkChannel,
    /// [`OPENS`], [`OPEN`] or [`LATE`].
    state: AtomicU8,
    disk: SpinMutex<Option<OpenDisk>>,
    /// The answer of a USB disk comes here.
    usb: SpinMutex<Option<crate::xhci::Reply>>,
}

/// The requests of the storage guest to its partitions. [`StorageLeaseTable`] checks the bounds.
pub struct StoragePartBlkChannel {
    generation: AtomicU64,
    parts: [Part; MAX_STORAGE_PARTITIONS],
}

impl StoragePartBlkChannel {
    pub const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            parts: [const {
                Part {
                    channel: ApBlkChannel::new(),
                    state: AtomicU8::new(OPENS),
                    disk: SpinMutex::new(None),
                    usb: SpinMutex::new(None),
                }
            }; MAX_STORAGE_PARTITIONS],
        }
    }

    pub fn abort(&self) {
        for part in &self.parts {
            part.channel.abort();
        }
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_pending())
    }

    #[inline]
    pub(crate) fn has_reply(&self) -> bool {
        self.parts.iter().any(|part| part.channel.has_reply())
    }

    pub(crate) fn part(&self, slot: usize) -> Option<&ApBlkChannel> {
        self.parts.get(slot).map(|part| &part.channel)
    }

    /// The new guest reads each disk from the start. It has no view of an earlier time.
    /// `silent` has the disks without an answer.
    fn open(&self, generation: u64, slots: &[LeasedPartitionSlot], silent: &[usize]) {
        self.generation.store(generation, Ordering::Release);
        for (index, part) in self.parts.iter().enumerate() {
            part.channel.reset();
            *part.usb.lock() = None;
            let disk = slots.iter().find(|slot| slot.slot == index).map(|slot| slot.desc.disk_idx);
            let is_silent = disk.is_some_and(|disk| silent.contains(&disk));
            part.state.store(if is_silent { LATE } else { OPENS }, Ordering::Relaxed);
            // Another drive than NVMe has no entry.
            *part.disk.lock() = disk.and_then(|disk| OpenDisk::new(disk).ok());
        }
    }

    /// The places and the disks of the partitions that wait for their disk.
    fn late(&self) -> impl Iterator<Item = (usize, usize)> {
        let late = self.parts.iter().enumerate().filter(|(_, part)| part.state.load(Ordering::Relaxed) == LATE);
        late.filter_map(|(slot, part)| Some((slot, part.disk.lock().as_ref()?.index)))
    }

    /// The guest tries this partition again. Its view of the disk starts now.
    fn open_again(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            let mut disk = part.disk.lock();
            *disk = disk.and_then(|disk| OpenDisk::new(disk.index).ok());
            part.state.store(OPENS, Ordering::Relaxed);
        }
    }

    /// The guest has not mounted a partition of this disk.
    fn opens(&self, disk: usize) -> bool {
        let opens = |part: &Part| part.state.load(Ordering::Relaxed) == OPENS;
        self.parts.iter().any(|part| opens(part) && part.disk.lock().is_some_and(|of| of.index == disk))
    }

    fn still_late(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(LATE, Ordering::Relaxed);
        }
    }

    fn opened(&self, slot: usize) {
        if let Some(part) = self.parts.get(slot) {
            part.state.store(OPEN, Ordering::Relaxed);
        }
    }

    /// Advances the requests of the storage guest with strict partition bounds. Returns `true`
    /// when a request ended. The desktop core continues with its other work between two calls.
    pub(crate) fn step(&self) -> bool {
        let generation = self.generation.load(Ordering::Acquire);
        let mut ended = false;
        for (slot, part) in self.parts.iter().enumerate() {
            ended |= part.channel.step(|request, job| {
                let mut disk = part.disk.lock();
                let mut usb = part.usb.lock();
                if part.state.load(Ordering::Relaxed) == OPENS
                    && disk.is_some_and(|disk| nvme::is_silent(disk.index))
                {
                    crate::kprintln!("[storage] the disk of partition {slot} gives no answer. The service goes on without it.");
                    part.state.store(LATE, Ordering::Relaxed);
                }
                if part.state.load(Ordering::Relaxed) == LATE {
                    return Some(Err(()));
                }
                if let Some(request) = request {
                    *usb = None;
                    match start(generation, slot, request, *disk) {
                        Ok(Started::Nvme(started)) => *job = Some(started),
                        Ok(Started::Usb(reply)) => *usb = Some(reply),
                        Err(reply) => return Some(reply),
                    }
                }
                if let Some(reply) = &*usb {
                    let data = reply.take()?;
                    *usb = None;
                    return Some(data.map_err(|_| ()));
                }
                let Some(job) = job else {
                    return Some(Err(()));
                };
                let (opened, result) = job.poll()?;
                *disk = Some(opened);
                Some(result.map_err(|_| ()))
            });
        }
        ended
    }
}

/// A request that a disk works on.
enum Started {
    Nvme(Job),
    Usb(crate::xhci::Reply),
}

/// Returns the reply to a request that is complete at once.
fn start(generation: u64, slot: usize, request: Request, disk: Option<OpenDisk>) -> Result<Started, Reply> {
    let (offset, len) = match &request {
        Request::Read(offset, len) => (*offset, *len),
        Request::Write(offset, data) => (*offset, data.len()),
        Request::Flush => (0, 512),
    };
    let changes = !matches!(request, Request::Read(..));
    let (index, offset) = LEASES
        .lock()
        .bounds_check_io(generation, slot, offset, len, changes)
        .map_err(|error| {
            if error == CLAIMED_WRITE {
                crate::kprintln!("[storage] fault: {error}. Partition {slot} is read-only now.");
            }
            Err(())
        })?;
    let Some(disk) = disk else {
        if let (Request::Read(..), Some(number)) = (&request, crate::block::usb_number(index)) {
            return Ok(Started::Usb(crate::xhci::read(number, offset, len)));
        }
        // Only NVMe disks accept writes.
        return Err(match request {
            Request::Read(..) => {
                let mut data = vec![0; len];
                let result = crate::block::read_bytes(index, offset, &mut data);
                result.map(|_| data).map_err(|_| ())
            }
            Request::Write(..) => Err(()),
            Request::Flush => Ok(Vec::new()),
        });
    };
    Ok(Started::Nvme(match request {
        Request::Read(..) => Job::read(disk, vec![(offset, len)]),
        Request::Write(_, data) => Job::write(disk, vec![(offset, len)], data),
        Request::Flush => Job::flush(disk),
    }))
}

impl Service {
    /// `index` is the place in [`SERVICES`].
    const fn new(index: usize) -> Self {
        Self {
            generation: AtomicU64::new(0),
            began_ns: AtomicU64::new(0),
            ready: AtomicBool::new(false),
            guests_stay_in_folder: AtomicBool::new(false),
            new_entries_take_owner: AtomicBool::new(false),
            marks_homes: AtomicBool::new(false),
            sums_homes: AtomicBool::new(false),
            can_replace: AtomicBool::new(false),
            syncs_volumes: AtomicBool::new(false),
            opens_volumes: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            eject_received: AtomicBool::new(false),
            slow: AtomicBool::new(false),
            restarts: SpinMutex::new(Restarts::new()),
            ended: AtomicU64::new(0),
            restart_ns: AtomicU64::new(0),
            back_until_ns: AtomicU64::new(0),
            eject_gen: AtomicU64::new(0),
            polling: AtomicBool::new(false),
            pooled_slot: AtomicU32::new(u32::MAX),
            disks: StoragePartBlkChannel::new(),
            broker: SpinMutex::new(StorageRpcBroker::numbered(index)),
            rpc: RpcMailbox::new(),
            bell: GuestBell::new(),
            next_request: NextRequest::new(),
            opening: SpinMutex::new(None),
            late: SpinMutex::new(None),
            late_ns: AtomicU64::new(0),
            only_reads: AtomicBool::new(false),
            user_eject: SpinMutex::new(None),
            last_eject: SpinMutex::new(None),
        }
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn stays_in_folder(&self) -> bool {
        self.guests_stay_in_folder.load(Ordering::Acquire)
    }

    fn eject_received(&self) -> bool {
        self.eject_received.load(Ordering::Acquire)
    }

    fn is_ejecting(&self) -> bool {
        let generation = self.generation();
        generation != 0 && self.eject_gen.load(Ordering::Acquire) == generation
    }

    fn view(&self) -> ServiceView {
        ServiceView {
            generation: self.generation(),
            ready: self.is_ready(),
            stopping: self.is_stopping(),
            eject_received: self.eject_received(),
        }
    }

    fn wake(&self) {
        if self.polling.load(Ordering::SeqCst) {
            return;
        }
        let pooled = self.pooled_slot.load(Ordering::Acquire);
        if pooled != u32::MAX {
            crate::svm_smp::wake_app_vcpu0(pooled as usize);
        }
    }

    pub(crate) fn set_pooled_slot(&self, slot: Option<usize>) {
        self.pooled_slot.store(slot.map_or(u32::MAX, |slot| slot as u32), Ordering::Release);
    }

    pub(crate) fn set_polling(&self, polling: bool) {
        self.polling.store(polling, Ordering::SeqCst);
    }

    /// The service asks for a request. Returns whether this question waits for the next one.
    pub(crate) fn waits_for_next(&self) -> bool {
        self.next_request.waits()
    }

    /// The service has a request, or it ends. Its next question then gets the answer.
    #[inline]
    pub(crate) fn has_news(&self) -> bool {
        self.rpc.pending() || self.is_stopping()
    }

    /// The service has no request and wants to sleep. Returns false when one came in this moment.
    pub(crate) fn may_sleep(&self) -> bool {
        self.bell.sleep(|| self.rpc.pending())
    }

    /// The service sleeps and a request is here.
    #[inline]
    pub(crate) fn must_ring(&self) -> bool {
        self.bell.must_ring(self.rpc.pending())
    }

    /// Wakes the service for a request with a byte on its console.
    pub(crate) fn ring(&self, write: impl FnOnce() -> bool) -> bool {
        self.bell.ring(self.rpc.pending(), write)
    }

    /// A processor of the guest does not halt with this request.
    #[inline]
    pub(crate) fn keeps_awake(&self) -> bool {
        self.bell.keeps_awake(self.rpc.pending())
    }

    #[inline]
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// The desktop core has work for the task of this guest.
    pub(crate) fn needs_poll(&self) -> bool {
        self.disks.has_pending()
            || !self.is_ready()
            || self.is_stopping()
            || self.is_ejecting()
            || self.eject_received()
    }

    /// Advances the requests to the disks and wakes the storage guest for each reply.
    pub(crate) fn serve_disks(&self) -> bool {
        let ended = self.disks.step();
        if ended {
            self.wake();
        }
        ended
    }
}

/// Returns true when the service with the disks of the computer takes requests.
#[inline]
pub fn is_service_ready() -> bool {
    main_service().is_ready()
}

/// What the look at one disk found.
struct DiskLook {
    disk: usize,
    found: Look,
    /// The first byte of each NTFS volume and what Windows left there.
    windows: Vec<(u64, WindowsDisk)>,
}

/// Reads the partitions of a disk, their file systems and the marks of sleeping systems. `with_windows` also
/// finds the NTFS volumes that Windows left open. The service opens them for reading.
fn look_at(disk: usize, with_windows: bool) -> DiskLook {
    let found = crate::block::disk_info(disk).map_or(Look { parts: Vec::new(), memory: None }, |info| {
        let size = info.total_sectors.saturating_mul(info.sector_size as u64);
        let read = |at, bytes: &mut [u8]| crate::block::read_bytes(disk, at, bytes).is_ok();
        disk_look::look(crate::boot_slots::hibernate_location(), info.sector_size, size, read)
    });
    let ntfs = found.parts.iter().filter(|(_, probe)| probe.kind() == FsKind::Ntfs);
    let windows = ntfs
        .filter(|_| with_windows && crate::block::is_writable(disk))
        .map(|(part, _)| (part.byte_start, crate::ntfs::windows_disk(disk, part.part_num, part.byte_start)))
        .collect();
    DiskLook { disk, found, windows }
}

/// Looks at the disks in the computer after the power-on. A disk without an answer gives no partitions. Returns the
/// new ext4 volumes.
/// [`crate::sticks`] does the same for USB sticks, because they come and go.
pub fn refresh_partitions() -> Vec<Ext4Part> {
    let looks = (0..crate::block::inside_count()).map(|disk| look_at(disk, false));
    take_looks(looks.filter(|look| !nvme::is_silent(look.disk)).collect())
}

/// The first number that no ext4 volume of the computer has. `None`: a disk gave no answer yet, and its volumes can
/// need the next numbers.
pub fn free_ext4_number() -> Option<usize> {
    let leases = LEASES.lock();
    let number = leases.free_name(FsKind::Ext4)[FsKind::Ext4.vol_prefix().len()..].parse().ok();
    number.filter(|_| leases.unknown_disk(crate::block::inside_count()).is_none())
}

/// Registers the new partitions in the [`StorageLeaseTable`] and keeps the rest of the looks there.
fn take_looks(looks: Vec<DiskLook>) -> Vec<Ext4Part> {
    let mut guard = LEASES.lock();
    let mut ext4 = Vec::new();
    for DiskLook { disk, found, .. } in &looks {
        if let Some(info) = crate::block::disk_info(*disk) {
            ext4.extend(guard.name_volumes(*disk, found, info.sector_size, crate::block::is_writable(*disk)));
        }
    }
    for look in looks {
        for (vol, state) in guard.looked_at(look.disk, look.found.memory, &look.windows) {
            crate::kprintln!("[storage] {vol} is {state:?}, so the service only reads there");
        }
    }
    ext4
}

/// The name that a person knows, for example the model of a drive.
fn disk_name(disk: usize) -> String {
    let model = nvme::disk_info(disk).map(|info| String::from(info.model.trim()));
    model.filter(|model| !model.is_empty()).unwrap_or_else(|| {
        let mut out = String::new();
        write_disk_fallback_name_into(disk, &mut out);
        out
    })
}

/// Decides if the service may write, after the looks at the disks.
fn look_for_linux() {
    let (is_new, closed) = {
        let mut leases = LEASES.lock();
        let (variable, disks) = (crate::boot_slots::hibernate_location(), crate::block::inside_count());
        (leases.look_for_linux(variable, disks, crate::block::not_started()), leases.closed)
    };
    if let (true, Some(text)) = (is_new, closed.tell(disk_name)) {
        crate::kprintln!("[storage] {text}");
        crate::zygote_bridge::set_notice(text);
    }
}

/// Reserves a legacy `CRANVOL1` byte range against `StorageLeaseTable` so dual-mount cannot occur.
pub fn claim_legacy_range(disk_idx: usize, byte_start: u64, byte_len: u64) -> Result<(), &'static str> {
    LEASES.lock().claim_legacy_range(disk_idx, byte_start, byte_len)
}

/// Releases a previously reserved legacy `CRANVOL1` byte range.
pub fn release_legacy_range(disk_idx: usize, byte_start: u64, byte_len: u64) {
    LEASES.lock().release_legacy_range(disk_idx, byte_start, byte_len);
}

/// Leases the partitions of the open stick at this place for its service.
pub(crate) fn begin_stick_session(place: usize, number: usize) -> (u64, Vec<LeasedPartitionSlot>) {
    let disk = crate::block::usb_disk(number);
    let (generation, slots) = LEASES.lock().claim_partitions_for_service(|index| index == disk);
    stick_service(place).begin(generation, &slots, &[]);
    (generation, slots)
}

/// Looks at the disks for a new start of the service and leases their partitions to it. The desktop goes on.
/// The guest gets no partition of a silent disk to mount.
pub(crate) async fn begin_service_session() -> Result<(u64, Vec<LeasedPartitionSlot>), String> {
    let disks = 0..crate::block::inside_count();
    let looks = all(disks.map(look_or_silence)).await;
    // The person can restart the computer during the looks.
    crate::session_end::may_use_disks()?;
    let silent: Vec<usize> = looks.iter().enumerate().filter(|(_, look)| look.is_none()).map(|(disk, _)| disk).collect();
    take_looks(looks.into_iter().flatten().collect());
    for &disk in &silent {
        LEASES.lock().note_silence(disk);
        let text = user_message::silent_disk(&disk_name(disk));
        crate::kprintln!("[storage] {text}");
        crate::zygote_bridge::set_notice(text);
    }
    look_for_linux();
    let mut leases = LEASES.lock();
    let only_reads = leases.closed.is_closed();
    let (generation, slots) = leases.claim_partitions_for_service(|index| index < crate::block::inside_count());
    drop(leases);
    main_service().only_reads.store(only_reads, Ordering::Relaxed);
    main_service().begin(generation, &slots, &silent);
    Ok((generation, slots))
}

/// Returns nothing for a disk that gives no answer.
async fn look_or_silence(disk: usize) -> Option<DiskLook> {
    if nvme::is_silent(disk) {
        return None;
    }
    let look = look_later(|| look_at(disk, true)).await;
    (!nvme::is_silent(disk)).then_some(look)
}

impl Service {
    fn begin(&self, generation: u64, slots: &[LeasedPartitionSlot], silent: &[usize]) {
        self.ready.store(false, Ordering::Release);
        self.stopping.store(false, Ordering::Release);
        self.eject_received.store(false, Ordering::Release);
        self.slow.store(false, Ordering::Release);
        self.disks.open(generation, slots, silent);
        self.bell.reset();
        self.rpc.start(generation);
        self.began_ns.store(crate::cpu::now_nanos(), Ordering::Relaxed);
        self.generation.store(generation, Ordering::Release);
        UI_CHANGED.store(true, Ordering::Release);
    }

    /// Ends the guest without an eject, because its disk is gone or cannot be used. Each open request
    /// ends with an error.
    pub(crate) fn disconnect(&self) {
        // A guest that still loads its kernel has no number. A later call ends it.
        if self.generation() == 0 || self.is_stopping() {
            return;
        }
        self.stopped();
        self.stopping.store(true, Ordering::Release);
        self.wake();
    }

    /// Returns true when the guest opened at least one volume.
    pub(crate) fn has_volumes(&self) -> bool {
        LEASES.lock().has_mounted(self.generation())
    }

    /// Like [`Service::eject`]. The desktop runs on.
    pub(crate) async fn eject_later(&self) -> Result<(), String> {
        let generation = self.generation();
        self.may_eject()?;
        let _ = LEASES.lock().begin_unmount(generation);
        let ticket = self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, u64::MAX);
        let reply = match ticket {
            Ok(ticket) => wait_for_rpc_async(ticket).await,
            Err(status) => Err(status),
        };
        self.end_eject(generation, reply, true)
    }

    /// The guest ended. A program that finds its volume closed must find the crash and the plan too, so
    /// this comes before all other steps.
    fn note_end(&self, generation: u64) {
        let mut leases = LEASES.lock();
        if generation == 0 || self.ended.swap(generation, Ordering::AcqRel) == generation {
            return;
        }
        self.ready.store(false, Ordering::Release);
        let asked = leases.is_asked_to_end(generation);
        leases.service_ended(generation, unsaved_files::time(crate::cpu::now_nanos()));
        // CranOS only reads a stick, so its service leaves no open change.
        if core::ptr::eq(self, main_service()) && leases.needs_mount() {
            crate::unsaved_files::look_for_losses();
            if !asked {
                self.plan_restart();
            }
        }
    }

    /// A program can wait for its files, so the service must not wait for the next click of a person.
    fn plan_restart(&self) {
        let now = crate::cpu::now_nanos();
        let next = self.restarts.lock().after_crash(now);
        crate::kprintln!("[storage-service] ended without an unmount, starts again: {}", next.is_some());
        self.restart_ns.store(next.unwrap_or(0), Ordering::Release);
        self.back_until_ns.store(next.map_or(0, |at| at.saturating_add(RESTART_NS)), Ordering::Release);
        if next.is_none() {
            crate::unsaved_files::disks_stay_closed();
        }
    }

    fn poll_restart(&self) {
        let now = crate::cpu::now_nanos();
        let next = self.restart_ns.load(Ordering::Acquire);
        // The place of the ended guest is free one moment later.
        if next != 0 && now >= next && !crate::tools::is_storage_service_running() {
            self.restart_ns.store(0, Ordering::Release);
            if let Err(why) = crate::tools::start_storage_service_vm() {
                crate::kprintln!("[storage-service] no start after the crash: {why}");
                self.back_until_ns.store(0, Ordering::Release);
            }
        }
        let until = self.back_until_ns.load(Ordering::Acquire);
        if until != 0 && (self.is_ready() || now >= until) {
            self.back_until_ns.store(0, Ordering::Release);
            if !self.is_ready() {
                crate::unsaved_files::disks_stay_closed();
            }
        }
    }

    /// Releases all partition leases and aborts any waiting RPC when `storage-service` exits.
    pub(crate) fn end(&self, generation: u64) {
        self.note_end(generation);
        self.close_volumes();
        self.stopping.store(false, Ordering::Release);
        self.set_polling(false);
        self.set_pooled_slot(None);
        self.disks.abort();
        self.rpc.abort(generation);
        LEASES.lock().release_service_generation(generation, unsaved_files::time(crate::cpu::now_nanos()));
        let _ = self.generation.compare_exchange(generation, 0, Ordering::AcqRel, Ordering::Acquire);
        UI_CHANGED.store(true, Ordering::Release);
    }
}

/// Returns `Some((generation, rw))` if `vol_name` is actively mounted by `storage-service`.
pub fn active_service_vol(vol_name: &str) -> Option<(u64, bool)> {
    let found = LEASES.lock().active_service_vol(vol_name)?;
    service_with(found.0)?.is_ready().then_some(found)
}

/// The volumes that the running service can write.
pub fn writable_volumes() -> Vec<String> {
    let volumes = LEASES.lock().snapshot();
    let can_write = |owner| matches!(owner, PartitionOwner::StorageService { rw: true, mounted: true, .. });
    volumes.into_iter().filter(|(disk, owner)| !disk.is_esp && can_write(*owner)).map(|(disk, _)| disk.vol_name).collect()
}

/// If CranOS may go past the service to the disk of a volume.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direct {
    Now,
    /// The service writes its last changes, or it starts again after a crash.
    Later,
    /// The journal of the disk has changes, and no service brings them to their place.
    Never,
}

pub fn direct_read(vol_name: &str) -> Direct {
    match LEASES.lock().direct_read(vol_name) {
        DirectRead::Allowed => Direct::Now,
        DirectRead::AfterUnmount => Direct::Later,
        DirectRead::AfterMount if main_service().back_until_ns.load(Ordering::Acquire) != 0 => Direct::Later,
        DirectRead::AfterMount => Direct::Never,
    }
}

/// The service starts again after a crash, so this volume is there in a moment.
pub fn comes_back(vol_name: &str) -> bool {
    let leases = LEASES.lock();
    leases.direct_read(vol_name) == DirectRead::AfterMount
        && main_service().back_until_ns.load(Ordering::Acquire) != 0
}

/// A crash of the service can have taken one of these changes.
pub fn lost_changes(vol_name: &str, unsaved: Unsaved) -> bool {
    unsaved != Unsaved::NONE && LEASES.lock().lost_changes(vol_name, unsaved)
}

pub fn last_crash(vol_name: &str) -> Option<unsaved_files::Time> {
    LEASES.lock().last_crash(vol_name)
}

/// ext4 gets its names to the disk each second. See `storage_svc.c`.
pub fn names_after(vol_name: &str) -> unsaved_files::Time {
    let ext4 = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .is_some_and(|(desc, _)| desc.fs_kind == FsKind::Ext4);
    if ext4 { unsaved_files::EXT4_NAMES_AFTER } else { unsaved_files::WRITTEN_AFTER }
}

/// The volumes that the running service mounted, with their file systems.
pub fn service_volumes() -> Vec<(String, FsKind)> {
    let mounted = |owner| matches!(owner, PartitionOwner::StorageService { mounted: true, .. });
    let volumes = LEASES.lock().snapshot();
    volumes.into_iter().filter(|(_, owner)| mounted(*owner)).map(|(desc, _)| (desc.vol_name, desc.fs_kind)).collect()
}

/// The number that the format of this volume gave to it, or nothing. It stays when the disks change
/// their order.
pub fn volume_id(vol_name: &str) -> Vec<u8> {
    LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(desc, _)| desc.volume_id.clone())
        .unwrap_or_default()
}

/// Why nobody may write to a disk: a Linux sleeps there, or nobody can know.
pub fn closed_by_linux() -> Option<&'static str> {
    LEASES.lock().closed.why()
}

/// Returns the registered partition descriptor and current [`cranos_runtime::storage_service::FileMap`]
/// for `vol_name`, refreshing partition discovery once if needed.
pub fn vol_file_map(
    vol_name: &str,
) -> Option<(PartitionDesc, cranos_runtime::storage_service::FileMap)> {
    LEASES.lock().file_map_by_vol(vol_name)
}

/// Why a file of this volume cannot open now, when its disk gives no answer.
pub fn why_silent(vol_name: &str) -> Option<String> {
    let disk_idx = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(part, _)| part.disk_idx)?;
    let silent = nvme::is_silent(disk_idx) || main_service().opens_late(disk_idx);
    silent.then(|| user_message::silent_disk(&disk_name(disk_idx)))
}

/// Waits for a short time until the disk of this volume answers and the service opened the volume.
pub async fn disk_answers(vol_name: &str) -> Result<(), String> {
    let limit = crate::cpu::now_nanos().saturating_add(nvme::RECOVERY_WAIT);
    while let Some(why) = why_silent(vol_name) {
        if crate::cpu::now_nanos() >= limit {
            return Err(why);
        }
        cranos_runtime::checkpoint().await;
    }
    Ok(())
}

/// Says why the service cannot write to this volume.
pub fn why_read_only(vol: &str) -> String {
    if let Some(why) = why_silent(vol) {
        return why;
    }
    let leases = LEASES.lock();
    if let Some(why) = leases.closed.tell(disk_name) {
        return why;
    }
    if sticks::is_stick(vol) {
        return String::from("CranOS only reads USB sticks.");
    }
    if let Some(why) = leases.closed_by_windows(vol) {
        return String::from(why);
    }
    let mut out = String::new();
    write_storage_ro_reason_into(vol, &mut out);
    out
}

/// Says why a program cannot have its home in this folder, when the service only reads there.
pub fn why_home_is_closed(folder: &str) -> Option<String> {
    let mut svc_path = String::with_capacity(folder.len().saturating_add(4));
    let (vol_len, writes) = parse_live_service_target_into(folder, &mut svc_path)?;
    let (vol, _) = split_normalized_service_path(&svc_path, vol_len)?;
    (!writes).then(|| why_read_only(vol))
}

/// Returns true when the running service follows no link that a guest made.
pub fn guests_stay_in_folder() -> bool {
    main_service().stays_in_folder()
}

/// Like [`guests_stay_in_folder`] for the service of this volume.
pub fn requests_stay_inside(vol: &str) -> bool {
    service_for_volume(vol).is_some_and(Service::stays_in_folder)
}

/// Returns true when a new file gets the owner of its folder. An older service leaves it to root.
pub fn new_entries_take_owner() -> bool {
    main_service().new_entries_take_owner.load(Ordering::Acquire)
}

/// Returns true when the service knows [`cranos_runtime::home_mark`].
pub fn marks_homes() -> bool {
    main_service().marks_homes.load(Ordering::Acquire)
}

/// Returns true when the service can compare the files of a home with their state at the close.
pub fn sums_homes() -> bool {
    main_service().sums_homes.load(Ordering::Acquire)
}

/// Returns true when the running service can replace a document in one step (`OP_REPLACE`).
pub fn can_replace() -> bool {
    main_service().can_replace.load(Ordering::Acquire)
}

/// Asks the service to bring all changes of the volume to the disk. The same number asks for the answer.
pub fn sync_volume(vol: &str, number: u64) -> Result<RpcTicket, Refusal> {
    let service = service_for_volume(vol).filter(|service| service.generation() != 0);
    let Some(service) = service else {
        return Err(match direct_read(vol) {
            Direct::Now => Refusal::Unmounted,
            Direct::Later => Refusal::Later,
            Direct::Never => Refusal::Unknown,
        });
    };
    if !service.is_ready() {
        return Err(Refusal::Later);
    }
    if !service.syncs_volumes.load(Ordering::Acquire) {
        return Err(Refusal::Unknown);
    }
    let mut payload = Vec::with_capacity(1 + vol.len());
    payload.push(b'/');
    payload.extend_from_slice(vol.as_bytes());
    submit_vfs2_rpc(vol, false, OP_SYNC_VOLUME, number, 0, 0, 0, payload).map_err(|_| Refusal::Later)
}

/// Counts the hypercalls that the storage program repeats after a page fault.
pub(crate) fn note_page_fault(fault: PageFault) {
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let count = FAULTS.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        crate::kprintln!(
            "[storage-service] page fault {count} in a hypercall: address={:#x} error={:#x}",
            fault.address,
            fault.error_code
        );
    }
}

impl Service {
    /// Handles `HC_STORAGE_SVC_HELLO` (`payload` contains newline-separated `vol_name:rw|ro` records
    /// and the names of features).
    pub(crate) fn handle_hello(&self, report: &[u8]) -> u64 {
        let generation = self.generation();
        if generation == 0 {
            return u64::MAX;
        }
        let mut volumes = Vec::new();
        let Some(feats) = parse_storage_hello(report, |vol, rw| {
            volumes.push((String::from(vol), rw));
        }) else {
            return u64::MAX;
        };
        let confirmed = volumes.len() as u64;
        if !feats.guests_stay_in_folder {
            crate::kprintln!("[storage] STORAGE.CPO is too old. A guest can leave its granted folder through a link.");
        }
        self.guests_stay_in_folder.store(feats.guests_stay_in_folder, Ordering::Release);
        self.new_entries_take_owner.store(feats.new_entries_take_owner, Ordering::Release);
        if !feats.marks_homes {
            crate::kprintln!("[storage] STORAGE.CPO is too old. A program with a home folder starts fresh after each close.");
        }
        self.marks_homes.store(feats.marks_homes, Ordering::Release);
        self.sums_homes.store(feats.sums_homes, Ordering::Release);
        self.can_replace.store(feats.can_replace, Ordering::Release);
        self.syncs_volumes.store(feats.syncs_volumes, Ordering::Release);
        self.opens_volumes.store(feats.opens_volumes, Ordering::Release);
        self.mounted(generation, feats.protects_files, volumes);
        confirmed
    }

    /// The guest mounted these volumes. They open after its answers to the open claims.
    fn mounted(&self, generation: u64, protects: bool, volumes: Vec<(String, bool)>) {
        let mut opening = self.opening.lock();
        let now = crate::cpu::now_nanos();
        *opening = Some(Opening::new(&mut self.broker.lock(), generation, protects, volumes, now));
        drop(opening);
        self.open_volumes();
    }

    /// The volume waits for its disk, or the guest opens it now after the disk answered.
    fn opens_late(&self, disk: usize) -> bool {
        // The work itself holds the lock while it runs.
        let works = || self.late.try_lock().is_none_or(|late| late.is_some());
        self.disks.late().any(|(_, late)| late == disk) || self.disks.opens(disk) && self.is_ready() && works()
    }

    /// Looks if a disk answers again. The desktop loop calls this.
    fn poll_late(&'static self) {
        let mut late = self.late.lock();
        if let Some(work) = late.as_mut() {
            if let Poll::Ready(is_done) = nvme::poll_for(work, 0) {
                *late = None;
                let pause = if is_done { LATE_NS } else { LATE_FAULT_NS };
                self.late_ns.store(crate::cpu::now_nanos().saturating_add(pause), Ordering::Relaxed);
            }
            return;
        }
        let is_busy = !self.is_ready() || self.is_stopping() || self.is_ejecting() || self.eject_received();
        if is_busy || crate::cpu::now_nanos() < self.late_ns.load(Ordering::Relaxed) {
            return;
        }
        self.late_ns.store(crate::cpu::now_nanos().saturating_add(LATE_NS), Ordering::Relaxed);
        let generation = self.generation();
        let (is_closed, unknown) = {
            let leases = LEASES.lock();
            (leases.closed.is_closed(), leases.unknown_disk(crate::block::inside_count()))
        };
        if self.only_reads.load(Ordering::Relaxed) && !is_closed {
            *late = Some(Box::pin(self.start_again(generation)));
            return;
        }
        // An older STORAGE.CPO mounts nothing after its start.
        let opens = self.opens_volumes.load(Ordering::Acquire);
        let mut disks = unknown.into_iter().chain(self.disks.late().map(|(_, disk)| disk).filter(|_| opens));
        if let Some(disk) = disks.find(|&disk| !nvme::is_silent(disk)) {
            *late = Some(Box::pin(self.open_late(generation, disk)));
        }
    }

    /// Opens the volumes of a disk that gave no answer at the start of the service. Returns false after a
    /// fault that can stay. A disk that is silent again changes nothing.
    async fn open_late(&'static self, generation: u64, disk: usize) -> bool {
        let Some(look) = look_or_silence(disk).await else { return true };
        if self.generation() != generation {
            return true;
        }
        take_looks(vec![look]);
        look_for_linux();
        let (is_closed, unknown) = {
            let leases = LEASES.lock();
            (leases.closed.is_closed(), leases.unknown_disk(crate::block::inside_count()))
        };
        if self.only_reads.load(Ordering::Relaxed) && !is_closed {
            // The next turn starts the service again, and it opens all volumes.
            return true;
        }
        let mut is_done = unknown != Some(disk);
        if !self.opens_volumes.load(Ordering::Acquire) {
            return is_done;
        }
        let slots: Vec<usize> = self.disks.late().filter(|(_, of)| *of == disk).map(|(slot, _)| slot).collect();
        for slot in slots {
            let Some((vol, serial)) = LEASES.lock().open_late(generation, slot) else {
                is_done = false;
                continue;
            };
            self.disks.open_again(slot);
            let payload = serial.into_bytes();
            let request = VfsMessage { status: STATUS_OK, arg0: 0, arg1: 0, aux0: 0, aux1: 0, payload };
            let deadline = crate::cpu::now_nanos().saturating_add(VFS2_RPC_TIMEOUT_NS);
            let reply = match self.enqueue(generation, OP_OPEN_VOLUME, request, deadline) {
                Ok(ticket) => wait_for_rpc_async(ticket).await,
                Err(status) => Err(status),
            };
            if self.generation() != generation {
                return true;
            }
            let mut vol_buf = [0u8; 64];
            let vol_log = copy_utf8_prefix_into(&vol, &mut vol_buf);
            match reply {
                Ok(reply) if reply.status == STATUS_OK => {
                    let protects = LEASES.lock().protects_files(generation);
                    self.mounted(generation, protects, vec![(vol, reply.aux0 != 0)]);
                }
                Ok(VfsMessage { status, .. }) | Err(status) => {
                    crate::kprintln!("[storage] the service did not open {vol_log}: status {status}");
                    // The guest can still finish the mount after the limit. It gets the same request again.
                    self.disks.still_late(slot);
                    is_done = false;
                    continue;
                }
            }
            while self.opening.lock().is_some() {
                if self.generation() != generation {
                    return true;
                }
                self.pump();
                cranos_runtime::checkpoint().await;
            }
            crate::kprintln!("[storage] {vol_log} is open, its disk answers again");
        }
        // The launcher can show the programs of this disk.
        crate::disk_look::start();
        crate::program_icons::retry();
        is_done
    }

    /// No Linux sleeps on the disks, but the service got all volumes only for reading. It ends and starts
    /// again with its usual rights. It has no changes to save, and a program that reads goes on, because
    /// CranOS reads the disk itself in this time.
    async fn start_again(&'static self, generation: u64) -> bool {
        crate::kprintln!("[storage] all disks answered. The service starts again and can write.");
        if self.eject_later().await.is_err() {
            return false;
        }
        while self.generation() == generation {
            cranos_runtime::checkpoint().await;
        }
        self.restart_ns.store(crate::cpu::now_nanos(), Ordering::Release);
        true
    }

    /// Opens the volumes of a new service after its answers to the open claims.
    fn open_volumes(&self) {
        let mut opening = self.opening.lock();
        if opening.as_mut().is_some_and(|new| new.poll(&mut self.broker.lock()))
            && let Some(new) = opening.take()
        {
            new.finish();
            for slot in LEASES.lock().mounted_slots(self.generation()) {
                self.disks.opened(slot);
            }
            self.ready.store(true, Ordering::Release);
            let (began, now) = (self.began_ns.load(Ordering::Relaxed), crate::cpu::now_nanos());
            crate::kprintln!(
                "[storage-service] ready {} ms after its start, {} ms after the power-on",
                now.saturating_sub(began) / 1_000_000,
                now / 1_000_000
            );
            UI_CHANGED.store(true, Ordering::Release);
            crate::smp::wake_bsp();
        }
    }

    /// Closes all volumes for requests.
    fn close_volumes(&self) {
        let mut opening = self.opening.lock();
        self.ready.store(false, Ordering::Release);
        if let Some(new) = opening.take() {
            new.cancel(&mut self.broker.lock());
        }
    }

    /// Handles `HC_STORAGE_SVC_RECV`: passes the pending `VFS2` request frame to `deliver` and returns
    /// its length, or `0` without a request.
    pub(crate) fn handle_recv<E>(
        &self,
        max_buf: usize,
        deliver: impl FnOnce(&[u8; HEADER_BYTES], &[u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        let max_pay = max_buf.saturating_sub(HEADER_BYTES).min(MAX_VFS_BULK_PAYLOAD_BYTES);
        let received = self.rpc.receive(|op, frame| {
            let payload = &frame.payload[..frame.payload.len().min(max_pay)];
            let hdr = cranos_runtime::vfs_bridge::encode_reply_header_v2(
                cranos_runtime::vfs_bridge::VfsReplyHeader {
                    magic: VFS2_MAGIC,
                    op,
                    status: frame.status,
                    arg0: frame.arg0,
                    arg1: frame.arg1,
                    payload_len: payload.len(),
                    aux0: frame.aux0,
                    aux1: frame.aux1,
                },
            );
            deliver(&hdr, payload)?;
            // The mailbox is locked here, so a request that is out of time is never marked.
            if op == OP_SYNC_UNMOUNT {
                self.eject_received.store(true, Ordering::Release);
            }
            Ok(HEADER_BYTES + payload.len())
        })?;
        Ok(received.unwrap_or(0))
    }

    /// Ends the open request when the storage guest stops. `tools::poll_guest` then finishes the
    /// session, because it polls each guest that is not ready.
    pub(crate) fn stopped(&self) {
        let generation = self.generation();
        self.note_end(generation);
        self.close_volumes();
        self.broker.lock().abort_generation(generation);
        self.rpc.abort(generation);
    }

    /// Handles `HC_STORAGE_SVC_SEND`: records the reply frame and wakes the waiting BSP caller.
    pub(crate) fn handle_send(&self, reply: Option<([u8; HEADER_BYTES], Vec<u8>)>) -> bool {
        let message = reply.and_then(|(hdr, payload)| {
            let decoded = decode_vfs2_reply_header(&hdr)?;
            let data = VfsMessage {
                status: decoded.status,
                arg0: decoded.arg0,
                arg1: decoded.arg1,
                aux0: decoded.aux0,
                aux1: decoded.aux1,
                payload,
            };
            Some((decoded.op, data))
        });
        let accepted = self.rpc.complete(message);
        self.next_request.replied();
        crate::smp::wake_bsp();
        accepted
    }
}

pub(crate) const VFS2_RPC_TIMEOUT_NS: u64 = 15_000_000_000;

impl Service {
    /// Advances the requests to the disks and to the service.
    pub(crate) fn pump(&self) {
        while self.serve_disks() {}
        let need_wake = self.broker.lock().advance(crate::cpu::now_nanos(), &self.rpc);
        if need_wake {
            self.wake();
        }
        self.open_volumes();
    }

    fn enqueue(&self, generation: u64, op: u16, request: VfsMessage, deadline_ns: u64) -> Result<RpcTicket, i16> {
        let sent = self.put(&mut self.broker.lock(), generation, op, request, deadline_ns);
        self.wake_for(sent)
    }

    /// Puts a request into the locked broker. The second value tells if the service needs a wake.
    fn put(
        &self,
        broker: &mut StorageRpcBroker,
        generation: u64,
        op: u16,
        request: VfsMessage,
        deadline_ns: u64,
    ) -> Result<(RpcTicket, bool), i16> {
        let ticket = broker.enqueue(generation, op, request, deadline_ns)?;
        Ok((ticket, broker.advance(crate::cpu::now_nanos(), &self.rpc)))
    }

    /// Call this without the lock of the broker.
    fn wake_for(&self, sent: Result<(RpcTicket, bool), i16>) -> Result<RpcTicket, i16> {
        let (ticket, need_wake) = sent?;
        if need_wake {
            self.wake();
        }
        Ok(ticket)
    }
}

/// Sends a request to one start of the service, also before its volumes open. Nobody waits for the
/// answer.
pub(crate) fn leave_message(generation: u64, op: u16, request: VfsMessage) {
    let Some(service) = service_with(generation) else { return };
    let now = crate::cpu::now_nanos();
    let need_wake = {
        let mut broker = service.broker.lock();
        if let Ok(ticket) = broker.enqueue(generation, op, request, now.saturating_add(VFS2_RPC_TIMEOUT_NS)) {
            broker.leave(ticket);
        }
        broker.advance(now, &service.rpc)
    };
    if need_wake {
        service.wake();
    }
}

/// Enqueues one host-validated `VFS2` POSIX RPC on the single-owner storage broker without blocking
/// BSP or holding any spinlock across yields.
#[allow(clippy::too_many_arguments)]
pub fn submit_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<RpcTicket, i16> {
    let request = VfsMessage { status: STATUS_OK, arg0, arg1, aux0, aux1, payload };
    submit_message(vol_name, require_rw, op, request)
}

/// Like [`submit_vfs2_rpc`]. The status of a request names the guest behind it, see
/// [`cranos_runtime::home_mark::origin`]. An older service ignores it.
pub fn submit_message(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
) -> Result<RpcTicket, i16> {
    submit_while(vol_name, require_rw, op, request, None).unwrap_or(Err(STATUS_EIO))
}

/// Like [`submit_message`]. The processor of a guest gives `go_on`, because another core can hold the
/// broker. Returns `None` without a request when `go_on` ends the wait.
pub fn submit_while(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    request: VfsMessage,
    go_on: Option<&mut dyn FnMut() -> bool>,
) -> Option<Result<RpcTicket, i16>> {
    let generation = match generation_for(vol_name, require_rw) {
        Ok(generation) => generation,
        Err(status) => return Some(Err(status)),
    };
    let Some(service) = service_with(generation) else { return Some(Err(STATUS_EIO)) };
    let mut broker = match go_on {
        None => service.broker.lock(),
        Some(go_on) => loop {
            if let Some(broker) = service.broker.try_lock() {
                break broker;
            }
            if !go_on() {
                return None;
            }
            core::hint::spin_loop();
        },
    };
    let deadline_ns = crate::cpu::now_nanos().saturating_add(VFS2_RPC_TIMEOUT_NS);
    // An eject on the desktop core closes the volume first and sends its request after that. This looks
    // at the volume again under the lock of the broker, so no request of a guest comes behind the eject.
    let sent = match generation_for(vol_name, require_rw) {
        Ok(now) if now == generation => service.put(&mut broker, generation, op, request, deadline_ns),
        Ok(_) => Err(STATUS_EIO),
        Err(status) => Err(status),
    };
    drop(broker);
    Some(service.wake_for(sent))
}

fn generation_for(vol_name: &str, require_rw: bool) -> Result<u64, i16> {
    let (generation, rw) = active_service_vol(vol_name).ok_or(STATUS_EIO)?;
    if require_rw && !rw {
        return Err(STATUS_EROFS);
    }
    if require_rw {
        crate::disk_space::written();
    }
    Ok(generation)
}

/// Returns true when the service of this request waits for a disk. Only the desktop core reads it.
/// Without a ticket this is the service with the disks in the computer.
pub fn disks_have_work(ticket: Option<RpcTicket>) -> bool {
    ticket.map_or(main_service(), service_for).disks.has_pending()
}

/// Looks for the answer to `ticket` from the processor of a guest. Unlike [`poll_guest_rpc`] it waits
/// for no lock and does nothing for the disks of the service, because only the desktop core uses them.
pub fn try_take_reply(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    let mut broker = service.broker.try_lock()?;
    let need_wake = broker.advance(crate::cpu::now_nanos(), &service.rpc);
    let reply = broker.take_completed(ticket);
    drop(broker);
    if need_wake {
        service.wake();
    }
    reply
}

/// Advances the service of the request, returning `Some(result)` once `ticket` resolves.
pub fn poll_vfs2_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let sent = |status| if status == STATUS_NOT_SENT { STATUS_EIO } else { status };
    poll_guest_rpc(ticket).map(|result| result.map_err(sent))
}

/// Like [`poll_vfs2_rpc`] for the request of a guest, which can go to the next service after
/// [`STATUS_NOT_SENT`].
pub fn poll_guest_rpc(ticket: RpcTicket) -> Option<Result<VfsMessage, i16>> {
    let service = service_for(ticket);
    service.pump();
    service.broker.lock().take_completed(ticket)
}

/// Cancels a pending or completed non-blocking storage RPC ticket without corrupting the mailbox.
pub fn cancel_vfs2_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().cancel(ticket);
}

/// The service gets the request and nobody waits for the reply.
pub fn leave_rpc(ticket: RpcTicket) {
    service_for(ticket).broker.lock().leave(ticket);
}

/// Sends the next request when nobody waits for one.
pub fn pump_left_rpcs() {
    for service in &SERVICES {
        let opens = service.opening.lock().is_some();
        if opens || service.broker.lock().has_pending() {
            service.pump();
        }
    }
}

struct PendingRpcTicket {
    ticket: RpcTicket,
    completed: bool,
}

impl Drop for PendingRpcTicket {
    fn drop(&mut self) {
        if !self.completed {
            cancel_vfs2_rpc(self.ticket);
        }
    }
}

/// Asynchronous version of [`execute_vfs2_rpc`] that yields on BSP between polls so concurrent
/// pooled guests and desktop ticks continue making progress on small core counts.
#[allow(clippy::too_many_arguments)]
pub async fn execute_vfs2_rpc_async(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    wait_for_rpc_async(submit_vfs2_rpc(vol_name, require_rw, op, arg0, arg1, aux0, aux1, payload)?).await
}

/// Lets the desktop run while it waits. See [`execute_vfs2_rpc_async`].
pub async fn wait_for_rpc_async(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let mut guard = PendingRpcTicket { ticket, completed: false };
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Executes one host-validated `VFS2` POSIX RPC on `storage-service`, pumping
/// the requests to the disks and the broker of the service on BSP while waiting so neither
/// cache-miss disk I/O nor concurrent non-blocking pooled callers can deadlock.
#[allow(clippy::too_many_arguments)]
pub fn execute_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<VfsMessage, i16> {
    let mut payload = Some(payload);
    // A reader that runs beside the desktop only reads.
    if !require_rw
        && matches!(op, OP_READ | OP_READDIR | OP_STAT | OP_STATFS)
        && let Some(reply) = crate::read_later::ask(|| Question {
            vol: vol_name.into(),
            op,
            arg0,
            arg1,
            aux0,
            aux1,
            payload: payload.take().unwrap_or_default(),
        })
    {
        return reply;
    }
    wait_for_rpc(submit_vfs2_rpc(
        vol_name,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1,
        payload.unwrap_or_default(),
    )?)
}

/// The desktop core waits for a slow stick once for this time. After that only callers that let the
/// desktop go on can use the stick.
const STICK_WAIT_NS: u64 = 3_000_000_000;

/// Waits on the desktop core. See [`execute_vfs2_rpc`].
pub fn wait_for_rpc(ticket: RpcTicket) -> Result<VfsMessage, i16> {
    let _wait = crate::pass_time::disk_wait();
    let mut guard = PendingRpcTicket { ticket, completed: false };
    let begin = crate::cpu::now_nanos();
    let mut last_power_ns = begin;
    // The guest of a stick waits for blocks, and only the desktop core reads them from USB.
    let reads_usb = ticket.broker() != 0 && crate::core_tls::is_bsp();
    loop {
        if let Some(result) = poll_vfs2_rpc(guard.ticket) {
            guard.completed = true;
            return result;
        }
        if reads_usb {
            let slow = &service_for(ticket).slow;
            if slow.load(Ordering::Acquire) || crate::cpu::now_nanos().saturating_sub(begin) > STICK_WAIT_NS {
                slow.store(true, Ordering::Release);
                return Err(STATUS_EIO);
            }
            crate::xhci::poll_transfers_only();
        }
        keep_power(&mut last_power_ns);
        core::hint::spin_loop();
    }
}

/// Outcome of a finished non-blocking user or HTTP eject.
pub struct EjectOutcome {
    pub notify_ui: bool,
    pub result: Result<(), String>,
}

/// Formats the desktop toast text for a finished manual eject.
pub fn eject_toast(result: Result<(), String>) -> String {
    match result {
        Ok(()) => String::from("All disks of the storage service are ejected"),
        Err(why) => why,
    }
}

/// Starts a non-blocking eject for the System Settings button.
/// Returns `Some(result)` when resolved immediately (already stopped or busy), or `None` when
/// running in the background and delivered later via [`poll_user_eject`].
pub fn start_ui_eject() -> Option<Result<(), String>> {
    main_service().start_user_eject(true, None)
}

/// Starts a non-blocking eject for `POST /storage/service/stop`.
pub fn start_http_eject(client: crate::net::HttpClient) {
    let _ = main_service().start_user_eject(false, Some(client));
}

/// Advances any in-flight UI or HTTP eject without blocking the desktop core.
pub fn poll_user_eject() -> Option<EjectOutcome> {
    main_service().poll_user_eject()
}

fn finish_http_eject(client: crate::net::HttpClient, result: &Result<(), String>) {
    let service = status_json();
    let mut body = String::new();
    write_storage_eject_json_into(result.as_ref().err().map(String::as_str), &service, &mut body);
    client.answer(&body);
}

fn finish_immediate_eject(
    http_client: Option<crate::net::HttpClient>,
    result: Result<(), String>,
) -> Option<Result<(), String>> {
    if let Some(client) = http_client {
        finish_http_eject(client, &result);
    }
    Some(result)
}

const UNMOUNT: VfsMessage =
    VfsMessage { status: STATUS_OK, arg0: 0, arg1: 0, aux0: 0, aux1: 0, payload: Vec::new() };

impl Service {
    fn eject(&self) -> Result<(), String> {
        let generation = self.generation();
        if generation == 0 {
            return Ok(());
        }
        self.may_eject()?;
        let _ = LEASES.lock().begin_unmount(generation);
        let deadline_ns = crate::cpu::now_nanos().saturating_add(VFS2_RPC_TIMEOUT_NS);
        let reply = self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, deadline_ns).and_then(wait_for_rpc);
        self.end_eject(generation, reply, true)
    }

    fn start_user_eject(
        &self,
        notify_ui: bool,
        http_client: Option<crate::net::HttpClient>,
    ) -> Option<Result<(), String>> {
        let generation = self.generation();
        if generation == 0 {
            return finish_immediate_eject(http_client, Ok(()));
        }
        if let Err(why) = self.may_eject() {
            return finish_immediate_eject(http_client, Err(why));
        }
        let mut guard = self.user_eject.lock();
        if guard.is_some() {
            let why = if self.eject_received() {
                String::from(EJECT_STILL_SAVES)
            } else {
                String::from("The storage service is ejecting already.")
            };
            drop(guard);
            return finish_immediate_eject(http_client, Err(why));
        }
        let _ = LEASES.lock().begin_unmount(generation);
        let deadline_ns = crate::cpu::now_nanos().saturating_add(VFS2_RPC_TIMEOUT_NS);
        match self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, deadline_ns) {
            Ok(ticket) => {
                self.eject_gen.store(generation, Ordering::Release);
                *guard = Some(PendingEject { generation, ticket, notify_ui, http: http_client });
                None
            }
            Err(status) => {
                drop(guard);
                let result = self.end_eject(generation, Err(status), true);
                finish_immediate_eject(http_client, result)
            }
        }
    }

    fn poll_user_eject(&self) -> Option<EjectOutcome> {
        let ticket = self.user_eject.lock().as_ref()?.ticket;
        let reply = poll_vfs2_rpc(ticket)?;
        let eject = self.user_eject.lock().take()?;
        let _ = self.eject_gen.compare_exchange(
            eject.generation,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let result = self.end_eject(eject.generation, reply, true);
        if let Some(client) = eject.http {
            finish_http_eject(client, &result);
        }
        Some(EjectOutcome { notify_ui: eject.notify_ui, result })
    }

    fn may_eject(&self) -> Result<(), String> {
        eject::may_eject(self.view(), self.eject_gen.load(Ordering::Acquire))
    }

    fn end_eject(
        &self,
        generation: u64,
        reply: Result<VfsMessage, i16>,
        update_last_eject: bool,
    ) -> Result<(), String> {
        let done = if update_last_eject {
            let mut last = self.last_eject.lock();
            eject::finish_eject(generation, self.view(), reply, last.as_mut())
        } else {
            eject::finish_eject(generation, self.view(), reply, None)
        };
        if done.cancel_unmount {
            LEASES.lock().cancel_unmount(generation);
        }
        if done.result.is_ok() {
            LEASES.lock().unmounted(generation);
        }
        if done.stop_service {
            self.stopping.store(true, Ordering::Release);
            self.wake();
        }
        if let Err(ref why) = done.result {
            crate::kprintln!("[storage] {why}");
        }
        done.result
    }
}

/// Starts the service again after a crash. The desktop loop calls this.
pub fn poll_restart() {
    main_service().poll_restart();
    main_service().poll_late();
}

/// Starts the last eject. [`poll_last_eject`] tells how it goes.
pub fn begin_last_eject() {
    main_service().begin_last_eject();
}

/// Returns true while the shutdown/restart last-eject sequence is active.
pub fn is_last_eject_active() -> bool {
    main_service().last_eject.lock().is_some()
}

/// Returns the state of the disks for [`cranos_runtime::session_end`].
pub fn poll_last_eject() -> Disks {
    main_service().poll_last_eject()
}

/// Forgets the last eject, because the restart is cancelled.
pub fn forget_last_eject() {
    main_service().forget_last_eject();
}

impl Service {
    fn begin_last_eject(&self) {
        let pending_gen = self.user_eject.lock().as_ref().map_or(0, |eject| eject.generation);
        let generation = eject::last_eject_generation(self.generation(), pending_gen);
        *self.last_eject.lock() = Some(LastEject { generation, ticket: None, fault: None });
    }

    fn poll_last_eject(&self) -> Disks {
        let view = self.view();
        let saves_home = crate::guest_volume::is_closing();
        let user_eject_pending = self.user_eject.lock().is_some();
        let mut guard = self.last_eject.lock();
        let Some(eject) = guard.as_mut() else {
            return if view.generation == 0 && !saves_home { Disks::Clean } else { Disks::InUse };
        };
        // The memory of a closed program can go into a file of a volume, so the eject comes after it.
        if eject.ticket.is_none() || view.generation == 0 {
            let holds = save::holds(view.generation != 0);
            if !holds.is_empty() {
                return Disks::Held(holds);
            }
        }
        match eject::step_last_eject(eject, view, user_eject_pending, saves_home) {
            LastStep::Status(status) => return status,
            LastStep::Submit(generation) => {
                let _ = LEASES.lock().begin_unmount(generation);
                eject.ticket = self.enqueue(generation, OP_SYNC_UNMOUNT, UNMOUNT, u64::MAX).ok();
            }
            LastStep::Pump => self.pump(),
            LastStep::Poll { generation, ticket } => {
                if let Some(reply) = poll_vfs2_rpc(ticket) {
                    eject.fault = self.end_eject(generation, reply, false).err();
                    if !self.is_stopping() {
                        eject.ticket = None;
                    }
                }
            }
        }
        Disks::Saving
    }

    fn forget_last_eject(&self) {
        if let Some(LastEject { ticket: Some(ticket), .. }) = self.last_eject.lock().take() {
            leave_rpc(ticket);
        }
    }
}

/// Ejects all volumes before a restart. A slow disk gets more time than one request, but the
/// computer restarts in every case.
pub fn unmount_before_restart() {
    const START_NS: u64 = 5_000_000_000;
    let start = crate::cpu::now_nanos();
    let mut last_power_ns = start;
    let service = main_service();
    while service.eject().is_err() && !service.is_stopping() {
        let _ = service.poll_user_eject();
        if service.is_stopping() || service.generation() == 0 {
            break;
        }
        // A service that still starts can have mounted its volumes already.
        let limit = if service.is_ready() { 2 * VFS2_RPC_TIMEOUT_NS } else { START_NS };
        if crate::cpu::now_nanos() >= start.saturating_add(limit) {
            break;
        }
        service.pump();
        keep_power(&mut last_power_ns);
        core::hint::spin_loop();
    }
}

/// Keeps the fans and the power limits right while the desktop core waits.
fn keep_power(last_ns: &mut u64) {
    let now = crate::cpu::now_nanos();
    if now.saturating_sub(*last_ns) >= 250_000_000 {
        let _ = crate::power::tick(true);
        *last_ns = now;
    }
}

/// Live snapshot of one physical partition tracked by [`StorageLeaseTable`].
#[derive(Clone, Debug)]
pub struct LivePartitionStatus {
    pub vol: String,
    pub fs: String,
    pub disk: usize,
    pub part: usize,
    pub mib: u64,
    pub esp: bool,
    pub owner: &'static str,
    pub rw: bool,
}

/// Live snapshot of the isolated multi-FS `storage-service` and the partitions of the disks in the
/// computer. A USB stick is not in it, because no home and no image of a program lies there.
#[derive(Clone, Debug)]
pub struct StorageServiceSnapshot {
    pub state: &'static str,
    #[expect(dead_code)]
    pub generation: u64,
    pub partitions: Vec<LivePartitionStatus>,
}

fn service_state_label(service: &Service) -> (&'static str, u64) {
    let generation = service.generation();
    let state = if generation != 0
        && (service.is_stopping() || service.eject_received() || service.is_ejecting())
    {
        "unmounting"
    } else if service.is_ready() {
        "ready"
    } else if generation != 0 {
        "starting"
    } else {
        "stopped"
    };
    (state, generation)
}

fn collect_partitions(include_sticks: bool) -> Vec<LivePartitionStatus> {
    let snap = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(snap.len());
    for (desc, owner) in snap {
        if !include_sticks && sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(owner);
        out.push(LivePartitionStatus {
            vol: desc.vol_name,
            fs: String::from(desc.fs_kind.label()),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        });
    }
    out
}

/// Captures a structured snapshot of `storage-service` state and every partition of the disks in the
/// computer.
pub fn snapshot_status() -> StorageServiceSnapshot {
    let (state, generation) = service_state_label(main_service());
    StorageServiceSnapshot {
        state,
        generation,
        partitions: collect_partitions(false),
    }
}

/// Every partition, also those of USB sticks.
pub fn partitions() -> Vec<LivePartitionStatus> {
    collect_partitions(true)
}

/// Starts the service one time after a power-on, before the first click. A computer without a program for
/// it keeps its disks closed. The store of the closed programs opens first, because the service would have
/// to give it the place of its file.
pub fn start_early() {
    static WAITS: AtomicBool = AtomicBool::new(true);
    if !WAITS.load(Ordering::Relaxed)
        || !crate::live_window::catalog().iter().any(cranos_runtime::linux_app::Entry::writes_to_folders)
        || !crate::vm_snapshot_store::has_answered()
    {
        return;
    }
    WAITS.store(false, Ordering::Relaxed);
    if main_service().generation() == 0
        && let Err(why) = crate::tools::start_storage_service_vm()
    {
        crate::kprintln!("[storage-service] no early start: {why}");
    }
}

/// Ensures `storage-service` is booted and ready to serve `VFS2` RPCs, starting it on demand.
pub async fn ensure_service_ready() -> Result<(), String> {
    if is_service_ready() {
        return Ok(());
    }
    let service = main_service();
    if service.generation() == 0 {
        crate::tools::start_storage_service_vm()?;
    }
    let deadline_ns = crate::cpu::now_nanos().saturating_add(25_000_000_000);
    loop {
        service.pump();
        if is_service_ready() {
            return Ok(());
        }
        if !crate::tools::is_storage_service_running() && service.generation() == 0 {
            return Err(String::from("storage-service exited before becoming ready"));
        }
        if crate::cpu::now_nanos() >= deadline_ns {
            return Err(String::from("timed out waiting for storage-service"));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Recursively creates every directory component in `service_path` (e.g. `/vol0/cranos/homes/chrome`)
/// on a writable partition mounted inside `storage-service`, yielding on BSP while waiting.
pub async fn ensure_dir_all(vol_name: &str, service_path: &str) -> Result<(), String> {
    let trimmed = service_path.trim_end_matches('/');
    let mut parts = trimmed.split('/').filter(|s| !s.is_empty());
    let Some(vol_seg) = parts.next() else {
        return Err(String::from("empty service directory path"));
    };
    let mut cur = String::with_capacity(trimmed.len() + 1);
    cur.push('/');
    cur.push_str(vol_seg);
    for seg in parts {
        cur.push('/');
        cur.push_str(seg);
        let rep = execute_vfs2_rpc_async(
            vol_name,
            true,
            OP_MKDIR,
            0o755,
            0,
            0,
            0,
            cur.as_bytes().to_vec(),
        )
        .await
        .map_err(|st| {
            let mut msg = String::new();
            write_storage_mkdir_err_into(&cur, st, &mut msg);
            msg
        })?;
        if rep.status != STATUS_OK && rep.status != STATUS_EEXIST {
            let mut msg = String::new();
            write_storage_mkdir_err_into(&cur, rep.status, &mut msg);
            return Err(msg);
        }
    }
    Ok(())
}

fn parse_live_service_target_into(host_path: &str, svc_path: &mut String) -> Option<(usize, bool)> {
    let vol_len = normalize_service_host_path_into(host_path, svc_path).ok()?;
    let (vol_slice, _) = split_normalized_service_path(svc_path, vol_len)?;
    let (_, rw) = active_service_vol(vol_slice)?;
    Some((vol_len, rw))
}

/// Refuses a read of a disk whose last changes are not at their place yet.
pub fn may_read_direct(host_path: &str) -> Result<(), String> {
    let vol = host_path.trim().trim_start_matches('/').split([':', '/']).next().unwrap_or_default();
    match direct_read(vol) {
        Direct::Now => Ok(()),
        Direct::Later => Err(String::from("CranOS opens this disk again. Try again in a moment.")),
        Direct::Never => Err(String::from("This disk needs a repair by the storage service, and the service does not run.")),
    }
}

/// Lists a directory live via `storage-service` when `host_path` lives on a service-owned volume.
pub fn try_list_dir_live(host_path: &str) -> Option<Result<Vec<crate::ext4::FsDirEntry>, String>> {
    let mut svc_path = String::with_capacity(host_path.len().saturating_add(4));
    let Some((vol_len, _)) = parse_live_service_target_into(host_path, &mut svc_path) else {
        return may_read_direct(host_path).err().map(Err);
    };
    let (vol, _) = split_normalized_service_path(&svc_path, vol_len)?;
    let mut out = Vec::new();
    let mut cursor = 0u64;
    for _ in 0..64 {
        let rep = match execute_vfs2_rpc(
            vol,
            false,
            OP_READDIR,
            cursor,
            MAX_VFS_BULK_PAYLOAD_BYTES as u32,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        ) {
            Ok(r) => r,
            Err(st) => {
                let mut msg = String::new();
                write_storage_status_err_into("storage-service readdir failed (", st, ")", &mut msg);
                return Some(Err(msg));
            }
        };
        if rep.status != STATUS_OK {
            let mut msg = String::new();
            write_storage_status_err_into("storage-service readdir status ", rep.status, "", &mut msg);
            return Some(Err(msg));
        }
        for entry in iter_readdir_page(&rep.payload) {
            if !crate::wifi::is_restricted_secret_path(entry.name) {
                out.push(crate::ext4::FsDirEntry {
                    name: String::from(entry.name),
                    inode: 0,
                    is_dir: entry.is_dir,
                    size: entry.size,
                });
            }
        }
        if rep.arg1 == 0 {
            break;
        }
        cursor = rep.arg1 as u64;
    }
    Some(Ok(out))
}

/// Reads UTF-8 text preview live via `storage-service` when `host_path` lives on a service-owned volume.
pub fn try_read_text_live(host_path: &str, max_bytes: usize) -> Option<Result<String, String>> {
    let mut svc_path = String::with_capacity(host_path.len().saturating_add(4));
    let Some((vol_len, _)) = parse_live_service_target_into(host_path, &mut svc_path) else {
        return may_read_direct(host_path).err().map(Err);
    };
    let mut vol_buf = [0u8; 64];
    let mut vol_heap: Option<String> = None;
    let vol_ref = split_normalized_service_path(&svc_path, vol_len)?.0;
    let vol_str = match copy_str_stack(vol_ref, &mut vol_buf) {
        Some(v) => v,
        None => vol_heap.insert(String::from(vol_ref)).as_str(),
    };
    let want = max_bytes.min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
    let rep = match execute_vfs2_rpc(vol_str, false, OP_READ, 0, want, 0, 0, svc_path.into_bytes()) {
        Ok(r) => r,
        Err(st) => {
            let mut msg = String::new();
            write_storage_status_err_into("storage-service read failed (", st, ")", &mut msg);
            return Some(Err(msg));
        }
    };
    if rep.status != STATUS_OK {
        let mut msg = String::new();
        write_storage_status_err_into("storage-service read status ", rep.status, "", &mut msg);
        return Some(Err(msg));
    }
    Some(Ok(vec_into_utf8_lossy(rep.payload)))
}

/// Locates `<image>.img` under `/<vol>/cranos/images/<image>.img` on any active `storage-service`
/// partition and returns `(vol, service_path, byte_len)`.
pub fn find_live_container_image(image: &str) -> Option<(String, String, u64)> {
    if !is_service_ready() || image.is_empty() || image.contains('/') || image.contains("..") {
        return None;
    }
    let mut candidate_vols: SmallItemList<String, 8> = SmallItemList::new();
    for (desc, owner) in LEASES.lock().snapshot() {
        if !desc.is_esp
            && !sticks::is_stick(&desc.vol_name)
            && matches!(owner, PartitionOwner::StorageService { mounted: true, .. })
        {
            candidate_vols.push(desc.vol_name);
        }
    }
    let mut svc_path = String::with_capacity(32 + image.len());
    for vol in candidate_vols.iter() {
        format_storage_service_image_path_into(vol, image, &mut svc_path);
        if let Ok(rep) = execute_vfs2_rpc(
            vol,
            false,
            OP_STAT,
            0,
            0,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        ) && rep.status == STATUS_OK
            && (rep.arg1 & FLAG_IS_DIR) == 0
            && rep.arg0 > 0
        {
            return Some((vol.clone(), svc_path, rep.arg0));
        }
    }
    None
}

/// Reads an arbitrary byte slice from a file owned by `storage-service` (e.g. a newly installed
/// container `.img` on `/ntfs2/cranos/images/`), chunking across `MAX_VFS_BULK_PAYLOAD_BYTES`.
pub fn read_file_range(
    vol: &str,
    svc_path: &str,
    offset: u64,
    dst: &mut [u8],
) -> Result<usize, &'static str> {
    let mut done = 0usize;
    while done < dst.len() {
        let want = (dst.len() - done).min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
        let rep = execute_vfs2_rpc(
            vol,
            false,
            OP_READ,
            offset.saturating_add(done as u64),
            want,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        )
        .map_err(|_| "storage-service read rpc failed")?;
        if rep.status != STATUS_OK {
            return Err("storage-service read status error");
        }
        if rep.payload.is_empty() {
            break;
        }
        let take = rep.payload.len().min(dst.len() - done);
        dst[done..done + take].copy_from_slice(&rep.payload[..take]);
        done += take;
        if take < want as usize {
            break;
        }
    }
    Ok(done)
}

/// Reads a file of the storage service while the desktop goes on. The data ends at the end of the file.
pub async fn read_file_later(vol: String, path: String, offset: u64, len: usize) -> Result<Vec<u8>, &'static str> {
    let mut data = Vec::new();
    while data.len() < len {
        let want = (len - data.len()).min(MAX_VFS_BULK_PAYLOAD_BYTES);
        let at = offset.saturating_add(data.len() as u64);
        let payload = path.as_bytes().to_vec();
        let reply = execute_vfs2_rpc_async(&vol, false, OP_READ, at, want as u32, 0, 0, payload)
            .await
            .map_err(|_| "storage-service read rpc failed")?;
        if reply.status != STATUS_OK {
            return Err("storage-service read status error");
        }
        let take = reply.payload.len().min(want);
        if take == len {
            // One reply has all bytes, so they need no copy.
            data = reply.payload;
            data.truncate(take);
            break;
        }
        data.reserve_exact((len - data.len()).min(4 * MAX_VFS_BULK_PAYLOAD_BYTES));
        data.extend_from_slice(&reply.payload[..take]);
        if take < want {
            break;
        }
    }
    Ok(data)
}

/// Executes one host-initiated POSIX `VFS2` operation (`stat`, `readdir`, `read`, `mkdir`,
/// `rename`, `unlink`, `rmdir`, `statfs`) on a partition mounted by `storage-service`. The desktop goes on.
pub async fn host_vfs_op(action: String, path: String, path2: Option<String>) -> Result<String, String> {
    let (action, path) = (action.as_str(), path.as_str());
    let mut svc_path = String::with_capacity(path.len().saturating_add(4));
    let Some((vol_len, rw)) = parse_live_service_target_into(path, &mut svc_path) else {
        return Err(String::from(
            "path is not on a partition mounted by storage-service",
        ));
    };
    let vol_ref = split_normalized_service_path(&svc_path, vol_len)
        .ok_or_else(|| String::from("path is not on a partition mounted by storage-service"))?
        .0;
    let mut vol_buf = [0u8; 64];
    let mut vol_heap: Option<String> = None;
    let vol = match copy_str_stack(vol_ref, &mut vol_buf) {
        Some(v) => v,
        None => vol_heap.insert(String::from(vol_ref)).as_str(),
    };
    let op_failed = |prefix: &str, st: i16| {
        let mut msg = String::new();
        write_storage_status_err_into(prefix, st, ")", &mut msg);
        msg
    };
    let op_status = |prefix: &str, st: i16| {
        let mut msg = String::new();
        write_storage_status_err_into(prefix, st, "", &mut msg);
        msg
    };
    match action {
        "stat" => {
            let rep = execute_vfs2_rpc_async(vol, false, OP_STAT, 0, 0, 0, 0, svc_path.into_bytes())
                .await
                .map_err(|st| op_failed("stat failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("stat status ", rep.status));
            }
            let is_dir = (rep.arg1 & FLAG_IS_DIR) != 0;
            let mut out = String::new();
            write_host_vfs_stat_json_into(vol, rw, rep.arg0, is_dir, rep.aux0, rep.aux1, &mut out);
            Ok(out)
        }
        "statfs" => {
            let rep = execute_vfs2_rpc_async(vol, false, OP_STATFS, 0, 0, 0, 0, svc_path.into_bytes())
                .await
                .map_err(|st| op_failed("statfs failed (", st))?;
            if rep.status != STATUS_OK || rep.payload.len() < 48 {
                return Err(op_status("statfs status ", rep.status));
            }
            let rd64 = |off: usize| -> u64 {
                u64::from_le_bytes(rep.payload[off..off + 8].try_into().unwrap_or([0; 8]))
            };
            let blocks = rd64(0);
            let bavail = rd64(16);
            let bsize = rd64(40);
            let mut out = String::new();
            write_host_vfs_statfs_json_into(
                vol,
                rw,
                blocks.saturating_mul(bsize) >> 20,
                bavail.saturating_mul(bsize) >> 20,
                &mut out,
            );
            Ok(out)
        }
        "readdir" => {
            let mut out = String::new();
            write_host_vfs_readdir_prefix_into(&mut out);
            let mut first = true;
            let mut cursor = 0u64;
            for _ in 0..64 {
                let rep = execute_vfs2_rpc_async(
                    vol,
                    false,
                    OP_READDIR,
                    cursor,
                    MAX_VFS_BULK_PAYLOAD_BYTES as u32,
                    0,
                    0,
                    svc_path.as_bytes().to_vec(),
                )
                .await
                .map_err(|st| op_failed("storage-service readdir failed (", st))?;
                if rep.status != STATUS_OK {
                    return Err(op_status("storage-service readdir status ", rep.status));
                }
                append_host_vfs_readdir_page_into(
                    &mut out,
                    &rep.payload,
                    &mut first,
                    crate::wifi::is_restricted_secret_path,
                );
                if rep.arg1 == 0 {
                    break;
                }
                cursor = rep.arg1 as u64;
            }
            append_host_vfs_readdir_footer_into(&mut out, vol, rw);
            Ok(out)
        }
        "read" => {
            let txt = crate::read_later::read_later(|| try_read_text_live(path, MAX_VFS_BULK_PAYLOAD_BYTES))
                .await
                .ok_or_else(|| String::from("volume not owned by storage-service"))??;
            let mut out = String::with_capacity(64 + txt.len());
            write_host_vfs_read_json(&mut out, vol, &txt);
            Ok(out)
        }
        "mkdir" => {
            let rep = execute_vfs2_rpc_async(vol, true, OP_MKDIR, 0o755, 0, 0, 0, svc_path.as_bytes().to_vec())
                .await
                .map_err(|st| op_failed("mkdir failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("mkdir status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "created", &svc_path, &mut out);
            Ok(out)
        }
        "rename" => {
            let dst = path2.ok_or_else(|| String::from("rename requires 'dst'"))?;
            let mut svc_dst = String::with_capacity(dst.len().saturating_add(4));
            let Some((vol2_len, _)) = parse_live_service_target_into(&dst, &mut svc_dst) else {
                return Err(String::from("rename destination is not on storage-service"));
            };
            let (vol2, _) = split_normalized_service_path(&svc_dst, vol2_len)
                .ok_or_else(|| String::from("rename destination is not on storage-service"))?;
            if vol2 != vol {
                return Err(String::from("cross-volume rename is not supported (EXDEV)"));
            }
            let mut pay = Vec::with_capacity(svc_path.len() + svc_dst.len());
            pay.extend_from_slice(svc_path.as_bytes());
            pay.extend_from_slice(svc_dst.as_bytes());
            let rep = execute_vfs2_rpc_async(vol, true, OP_RENAME, 0, 0, svc_path.len() as u32, 0, pay)
                .await
                .map_err(|st| op_failed("rename failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("rename status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "dst", &svc_dst, &mut out);
            Ok(out)
        }
        "unlink" => {
            let rep = execute_vfs2_rpc_async(vol, true, OP_UNLINK, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .await
                .map_err(|st| op_failed("unlink failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("unlink status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "removed", &svc_path, &mut out);
            Ok(out)
        }
        "rmdir" => {
            let rep = execute_vfs2_rpc_async(vol, true, OP_RMDIR, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .await
                .map_err(|st| op_failed("rmdir failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("rmdir status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "removed", &svc_path, &mut out);
            Ok(out)
        }
        other => {
            let mut msg = String::new();
            write_storage_text_parts_into("unknown storage VFS action: ", other, "", &mut msg);
            Err(msg)
        }
    }
}

/// Writes a small file of CranOS in place. No draft stays beside it when the caller stops early. The file can then be
/// empty or hold a part of the text, so its reader must check it. `file` is a path in the storage service.
pub async fn write_in_place(vol: &str, file: &str, text: &str) -> Result<(), String> {
    let mut payload = file.as_bytes().to_vec();
    let made = execute_vfs2_rpc_async(vol, true, OP_CREATE, 0, 0o644, document::O_TRUNC, 0, payload.clone()).await;
    checked(OP_CREATE, made)?;
    payload.extend_from_slice(text.as_bytes());
    let written = execute_vfs2_rpc_async(vol, true, OP_WRITE, 0, 0, file.len() as u32, 0, payload).await;
    if checked(OP_WRITE, written)?.arg0 != text.len() as u64 {
        return Err(String::from("the volume is full"));
    }
    Ok(())
}

/// Writes a whole text file. After a failure or a loss of power the path has its old or its new text. A new path has
/// its whole text, or it does not exist. On ext4 a loss of power soon after the answer can bring the old state back.
pub async fn write_text(path: String, text: String) -> Result<String, String> {
    let mut file = String::with_capacity(path.len().saturating_add(4));
    let (vol_len, _) = parse_live_service_target_into(&path, &mut file)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (vol, _) = split_normalized_service_path(&file, vol_len)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (base, draft) = document::beside(&file, crate::cpu::now_nanos()).ok_or("the path has no file name")?;
    let most = MAX_VFS_BULK_PAYLOAD_BYTES.saturating_sub(draft.len());
    if text.len() > most {
        let mut msg = String::new();
        write_storage_text_limit_err_into(text.len(), most, &mut msg);
        return Err(msg);
    }
    let (base, len) = (base as u32, draft.len() as u32);
    let ask = async |op, arg1, aux0, aux1, payload: Vec<u8>| {
        checked(op, execute_vfs2_rpc_async(vol, true, op, 0, arg1, aux0, aux1, payload).await)
    };
    ask(OP_CREATE, 0o644, document::O_EXCL, base, draft.as_bytes().to_vec()).await?;
    let saved = async {
        let mut write_pay = Vec::with_capacity(draft.len() + text.len());
        write_pay.extend_from_slice(draft.as_bytes());
        write_pay.extend_from_slice(text.as_bytes());
        let written = ask(OP_WRITE, 0, len, base, write_pay).await?.arg0;
        if written != text.len() as u64 {
            let mut msg = String::new();
            write_storage_short_write_err_into(written, text.len(), &mut msg);
            return Err(msg);
        }
        let mut replace_pay = Vec::with_capacity(draft.len() + file.len());
        replace_pay.extend_from_slice(draft.as_bytes());
        replace_pay.extend_from_slice(file.as_bytes());
        ask(OP_REPLACE, REPLACE_LATER, len, base | base << 16, replace_pay).await
    };
    if let Err(why) = saved.await {
        let _ = ask(OP_UNLINK, 0, 0, base, draft.into_bytes()).await;
        return Err(why);
    }
    let mut out = String::new();
    write_host_vfs_written_json_into(vol, text.len(), &mut out);
    Ok(out)
}

/// A folder that a guest filled. A name in it can be a link, so no request here follows one.
pub struct GuestFolder {
    vol: String,
    path: String,
}

impl GuestFolder {
    /// `path` is a service path, like `/vol0/cranos/images/job-1`.
    pub fn new(vol: &str, path: String) -> Self {
        Self { vol: String::from(vol), path }
    }

    async fn call(&self, op: u16, below: &str, arg0: u64, arg1: u32) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::with_capacity(self.path.len() + below.len());
        path.extend_from_slice(self.path.as_bytes());
        path.extend_from_slice(below.as_bytes());
        let base = self.path.len() as u32;
        checked(op, execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await)
    }

    async fn call_child(
        &self,
        op: u16,
        child_name: &str,
        arg0: u64,
        arg1: u32,
    ) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::new();
        build_guest_folder_child_payload_into(&self.path, child_name, &mut path);
        let base = self.path.len() as u32;
        checked(op, execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await)
    }

    /// Reads a text file of at most `max` bytes.
    pub async fn read_text(&self, name: &str, max: u32) -> Result<String, String> {
        let bytes = self.call_child(OP_READ, name, 0, max + 1).await?.payload;
        if bytes.len() > max as usize {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is too long", &mut msg);
            return Err(msg);
        }
        String::from_utf8(bytes).map_err(|_| {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a text", &mut msg);
            msg
        })
    }

    /// Moves the regular file `name` to the service path `dst` on the same volume. The data is on the
    /// disk before the move, so a power loss leaves the old or the new file at `dst`.
    pub async fn publish(&self, name: &str, dst: &str) -> Result<(), String> {
        const TYPE: u32 = 0o170000;
        const REGULAR: u32 = 0o100000;
        if self.call_child(OP_STAT, name, 0, 0).await?.aux0 & TYPE != REGULAR {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a file", &mut msg);
            return Err(msg);
        }
        self.call_child(OP_FSYNC, name, 0, 0).await?;
        let mut paths = Vec::new();
        let src_len = build_guest_folder_rename_payload_into(&self.path, name, dst, &mut paths);
        // The base of the first path is in the low half. The host chose the second path.
        let (len, base) = (src_len as u32, self.path.len() as u32);
        checked(OP_RENAME, execute_vfs2_rpc_async(&self.vol, true, OP_RENAME, 0, 0, len, base, paths).await)?;
        let parent = dst.rsplit_once('/').map_or("", |(parent, _)| parent);
        // The move changes both folders in one step of the ext4 journal.
        let synced = execute_vfs2_rpc_async(&self.vol, true, OP_FSYNC, 0, 0, 0, 0, parent.as_bytes().to_vec());
        checked(OP_FSYNC, synced.await)
            .map(|_| ())
            .map_err(|error| {
                let mut msg = String::new();
                write_storage_publish_fsync_err_into(name, &error, &mut msg);
                msg
            })
    }

    /// Removes the folder and at most `budget` entries in it.
    pub async fn remove(&self, budget: usize) -> Result<(), String> {
        let mut left = budget;
        let mut open = alloc::vec![String::new()];
        let mut child_path = String::with_capacity(64);
        while !open.is_empty() {
            let list = {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_READDIR, folder, 0, MAX_VFS_BULK_PAYLOAD_BYTES as u32).await?
            };
            if !validate_readdir_page(&list.payload) {
                return Err(String::from("the storage service sent a broken list"));
            }
            let mut last_dir: Option<&str> = None;
            let prefix_len = {
                let folder = open[open.len() - 1].as_str();
                child_path.clear();
                child_path.push_str(folder);
                child_path.push('/');
                child_path.len()
            };
            for entry in iter_readdir_page(&list.payload) {
                if entry.is_dir {
                    last_dir = Some(entry.name);
                    continue;
                }
                child_path.truncate(prefix_len);
                child_path.push_str(entry.name);
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                self.call(OP_UNLINK, &child_path, 0, 0).await?;
            }
            if let Some(dir_name) = last_dir {
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                let mut next = String::new();
                write_guest_folder_child_rel_into(open[open.len() - 1].as_str(), dir_name, &mut next);
                open.push(next);
            } else if list.arg1 == 0 {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_RMDIR, folder, 0, 0).await?;
                open.pop();
            }
        }
        Ok(())
    }
}

fn checked(op: u16, reply: Result<VfsMessage, i16>) -> Result<VfsMessage, String> {
    match reply {
        Ok(reply) if reply.status == STATUS_OK => Ok(reply),
        Ok(VfsMessage { status, .. }) | Err(status) => {
            let mut msg = String::new();
            write_storage_request_err_into(op, status, &mut msg);
            Err(msg)
        }
    }
}

/// Formats JSON telemetry for `/vm/status` and `/sys`.
pub(crate) fn status_json() -> String {
    let (state, generation) = service_state_label(main_service());
    let snap = LEASES.lock().snapshot();
    let request = if main_service().disks.has_pending() {
        "disk"
    } else if main_service().disks.has_reply() {
        "guest"
    } else {
        "none"
    };
    let file_requests = crate::svm_smp::direct_vfs::counts_json();
    let saving = crate::last_save::programs();
    let est = 192 + file_requests.len() + snap.len().saturating_mul(112);
    let mut out = String::with_capacity(est);
    let mut views = [StoragePartitionView {
        vol: "",
        fs: "",
        disk: 0,
        part: 0,
        mib: 0,
        esp: false,
        owner: "",
        rw: false,
    }; MAX_STORAGE_PARTITIONS];
    let mut view_len = 0usize;
    let mut overflow: Option<Vec<StoragePartitionView<'_>>> = None;
    for (desc, owner) in &snap {
        if sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(*owner);
        let view = StoragePartitionView {
            vol: &desc.vol_name,
            fs: desc.fs_kind.label(),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        };
        if let Some(vec) = overflow.as_mut() {
            vec.push(view);
        } else if view_len < views.len() {
            views[view_len] = view;
            view_len += 1;
        } else {
            let mut vec = Vec::with_capacity(views.len() + 4);
            vec.extend_from_slice(&views);
            vec.push(view);
            overflow = Some(vec);
        }
    }
    let slice = overflow.as_deref().unwrap_or(&views[..view_len]);
    write_storage_status_json(
        &mut out,
        state,
        generation,
        request,
        guests_stay_in_folder(),
        &file_requests,
        &saving,
        slice,
    );
    out
}
