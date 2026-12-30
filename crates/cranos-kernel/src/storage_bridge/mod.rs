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
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use core::task::Poll;

use cranos_runtime::disk_look::{self, Look};
use cranos_runtime::document;
use cranos_runtime::frame_pool::{FRAME_2M, SparseVmId};
use cranos_runtime::guest_bell::{GuestBell, NextRequest};
use cranos_runtime::guest_memory_wait::PausedClock;
use cranos_runtime::guest_user::PageFault;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    append_host_vfs_readdir_footer_into, append_host_vfs_readdir_page_into, copy_str_stack,
    partition_owner_status, write_guest_folder_child_rel_into, write_host_vfs_readdir_prefix_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    build_guest_folder_child_payload_into, build_guest_folder_rename_payload_into,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::vec_into_utf8_lossy;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::last_save::Refusal;
use cranos_runtime::ld_userdrv_zygote_hotpath::copy_utf8_prefix_into;
use cranos_runtime::read_later::Request as Question;
use cranos_runtime::session_end::Disks;
use cranos_runtime::sleeping_linux::Closed;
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
use cranos_runtime::storage_cache::{CacheLimit, CacheRequests};
use cranos_runtime::storage_rpc::{
    EJECT_STILL_SAVES, RpcTicket, STATUS_NOT_SENT, StorageRpcBroker, VfsMessage,
};
use cranos_runtime::storage_service::{
    CLAIMED_WRITE, DirectRead, FsKind, LeasedPartitionSlot, MAX_STORAGE_PARTITIONS, NamedVolumes,
    PartitionDesc, PartitionOwner, Restarts, StorageLeaseTable,
};
use cranos_runtime::storage_vfs_hotpath::{
    StorageClosedView, StoragePartitionView, decode_vfs2_reply_header, iter_readdir_page,
    normalize_service_host_path_into, parse_storage_hello, split_normalized_service_path,
    write_host_vfs_read_json, write_storage_status_json_with_closed,
};
use cranos_runtime::unsaved_files::{self, Unsaved};
use cranos_runtime::user_message;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_CREATE, OP_FSYNC, OP_MKDIR,
    OP_OPEN_VOLUME, OP_READ, OP_READDIR, OP_RENAME, OP_REPLACE, OP_RMDIR, OP_STAT, OP_STATFS,
    OP_SYNC_UNMOUNT, OP_SYNC_VOLUME, OP_UNLINK, OP_WRITE, REPLACE_LATER, STATUS_EEXIST, STATUS_EIO,
    STATUS_ENOENT, STATUS_EROFS, STATUS_OK, VFS2_MAGIC,
};
use cranos_runtime::volume_identity::VOLUMES_MAP_PATH;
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

pub(crate) const HC_STORAGE_SVC_HELLO: u64 = 0xC4A0_0015;
pub(crate) const HC_STORAGE_SVC_RECV: u64 = 0xC4A0_0016;
pub(crate) const HC_STORAGE_SVC_SEND: u64 = 0xC4A0_0017;

pub(crate) static LEASES: SpinMutex<StorageLeaseTable> = SpinMutex::new(StorageLeaseTable::new());
static UI_CHANGED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once after `storage-service` changes state (starting/ready/stopped).
pub fn take_ui_changed() -> bool {
    UI_CHANGED.swap(false, Ordering::AcqRel)
}
const RESTART_NS: u64 = 30_000_000_000;

/// One storage guest and the requests to its volumes.
pub struct Service {
    generation: AtomicU64,
    began_ns: AtomicU64,
    ready: AtomicBool,
    guests_stay_in_folder: AtomicBool,
    marks_homes: AtomicBool,
    sums_homes: AtomicBool,
    can_replace: AtomicBool,
    syncs_volumes: AtomicBool,
    opens_volumes: AtomicBool,
    gives_cache: AtomicBool,
    limits_cache: AtomicBool,
    stopping: AtomicBool,
    eject_received: AtomicBool,
    slow: AtomicBool,
    restarts: SpinMutex<Restarts>,
    ended: AtomicU64,
    restart_ns: AtomicU64,
    back_until_ns: AtomicU64,
    eject_gen: AtomicU64,
    /// The generation that closes its volumes, or 0.
    unmount_gen: AtomicU64,
    polling: AtomicBool,
    pooled_slot: AtomicU32,
    pub(crate) disks: StoragePartBlkChannel,
    broker: SpinMutex<StorageRpcBroker>,
    rpc: RpcMailbox,
    bell: GuestBell,
    next_request: NextRequest,
    opening: SpinMutex<Option<Opening>>,
    late: SpinMutex<Option<Pin<Box<dyn Future<Output = bool> + Send>>>>,
    late_ns: AtomicU64,
    only_reads: AtomicBool,
    user_eject: SpinMutex<Option<PendingEject<crate::net::HttpClient>>>,
    last_eject: SpinMutex<Option<LastEject>>,
    /// The memory of the guest that runs this service, see [`guest_ram_bytes`]. No guest has the number 0.
    ram: AtomicU64,
    cache: SpinMutex<CacheRequests>,
    cache_limit: SpinMutex<CacheLimit>,
    /// The time limits of the requests use this clock. It stops while the service has no memory.
    pub(crate) clock: PausedClock,
    /// One processor at a time changes the pause and its clock.
    pause_turn: SpinMutex<()>,
    /// What the desktop has told about this pause: 1 the log, 2 the person.
    told_wait: AtomicU8,
}

static SERVICES: [Service; 1 + sticks::OPEN] = [
    Service::new(0),
    Service::new(1),
    Service::new(2),
    Service::new(3),
    Service::new(4),
];

pub(crate) fn main_service() -> &'static Service {
    &SERVICES[0]
}

pub(crate) fn services() -> &'static [Service] {
    &SERVICES
}

pub(crate) fn stick_service(place: usize) -> &'static Service {
    &SERVICES[1 + place]
}

fn service_for_volume(vol: &str) -> Option<&'static Service> {
    if sticks::is_stick(vol) {
        crate::sticks::place(vol).map(stick_service)
    } else {
        Some(main_service())
    }
}

/// Returns true when the service of this volume takes requests.
pub fn is_ready_for(vol: &str) -> bool {
    service_for_volume(vol).is_some_and(Service::is_ready)
}

/// Starts the service of this volume when it does not run.
pub async fn ensure_ready_for(vol: &str) -> Result<(), String> {
    if sticks::is_stick(vol) {
        crate::sticks::open(vol).await
    } else {
        ensure_service_ready().await
    }
}

fn service_with(generation: u64) -> Option<&'static Service> {
    SERVICES
        .iter()
        .find(|service| generation != 0 && service.generation() == generation)
}

fn service_for(ticket: RpcTicket) -> &'static Service {
    SERVICES.get(ticket.broker()).unwrap_or(main_service())
}

pub(crate) fn serve_disks() {
    for service in &SERVICES {
        service.serve_disks();
    }
}

mod blk_session;
mod cache;
mod client_rpc;
mod host_fs;
mod volumes;

#[allow(unused_imports)]
use blk_session::*;
pub use blk_session::{
    StoragePartBlkChannel, claim_legacy_range, free_exfat_number, free_ext4_number,
    is_service_ready, refresh_partitions, release_legacy_range, safe_usb_exfat_start,
};
pub(crate) use blk_session::{begin_service_session, begin_stick_session};
pub use cache::{ask_for_cache, ask_when_short, cache_comes_ns, guest_ram_bytes, has_cache};
#[allow(unused_imports)]
use client_rpc::*;
pub(crate) use client_rpc::{VFS2_RPC_TIMEOUT_NS, leave_message};
pub use client_rpc::{
    begin_last_eject, cancel_vfs2_rpc, disks_have_work, eject_toast, execute_vfs2_rpc,
    execute_vfs2_rpc_async, forget_last_eject, is_last_eject_active, leave_rpc, poll_guest_rpc,
    poll_last_eject, poll_restart, poll_user_eject, poll_vfs2_rpc, pump_left_rpcs,
    start_http_eject, start_ui_eject, submit_message, submit_vfs2_rpc, submit_while,
    try_take_reply, unmount_before_restart, wait_for_rpc, wait_for_rpc_async,
};
pub(crate) use host_fs::status_json;
#[allow(unused_imports)]
use host_fs::*;
pub use host_fs::{
    GuestFolder, LivePartitionStatus, ensure_dir_all, ensure_service_ready, host_vfs_op,
    may_read_direct, partitions, read_file_later, read_file_range, snapshot_status, start_early,
    try_list_dir_live, try_read_bytes_live, try_read_text_live, write_in_place, write_text,
};
pub(crate) use volumes::note_page_fault;
#[allow(unused_imports)]
use volumes::*;
pub use volumes::{
    Direct, active_service_vol, allow_writes_with_faulted_disk, can_replace, closed_by_linux,
    closed_state, comes_back, direct_read, disk_answers, guests_stay_in_folder, last_crash,
    lost_changes, marks_homes, names_after, requests_stay_inside, service_vol_with,
    service_volumes, sums_homes, sync_volume, vol_file_map, volume_id, why_home_is_closed,
    why_read_only, why_silent, writable_volumes,
};
