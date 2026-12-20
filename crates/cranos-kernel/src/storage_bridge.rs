//! Kernel host broker for the isolated single-owner multi-FS `storage-service` micro-VM.
//!
//! Coordinates exclusive physical partition leases ([`StorageLeaseTable`]), bounds-checked
//! VirtIO-blk sector I/O proxying (`STORAGE_PART_BLK_CHANNEL`), and synchronous bulk `VFS2`
//! POSIX RPCs (`HC_STORAGE_SVC_HELLO`, `HC_STORAGE_SVC_RECV`, `HC_STORAGE_SVC_SEND`) so
//! multiple concurrent containers and CranOS native apps share `ext4`, `ntfs3`, `btrfs`,
//! `xfs`, `exfat`, `vfat`, `f2fs`, and `iso9660` partitions safely without dual-mount corruption.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::ap_service::ApBlkMailbox;
use cranos_runtime::storage_service::{
    FsKind, LeasedPartitionSlot, PartitionDesc, PartitionOwner, StorageLeaseTable,
};
use cranos_runtime::vfs_bridge::{
    HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_SYNC_UNMOUNT, STATUS_EIO, STATUS_EROFS, STATUS_OK,
    VFS2_MAGIC,
};

use crate::sync::SpinMutex;

/// `storage-service` handshake registering mounted `(vol_name, rw)` partitions.
pub(crate) const HC_STORAGE_SVC_HELLO: u64 = 0xC4A0_0015;
/// `storage-service` poll/fetch of the next host-validated `VFS2` request frame.
pub(crate) const HC_STORAGE_SVC_RECV: u64 = 0xC4A0_0016;
/// `storage-service` submission of the completed `VFS2` reply frame.
pub(crate) const HC_STORAGE_SVC_SEND: u64 = 0xC4A0_0017;

static LEASES: SpinMutex<StorageLeaseTable> = SpinMutex::new(StorageLeaseTable::new());
static ACTIVE_GEN: AtomicU64 = AtomicU64::new(0);
static SERVICE_READY: AtomicBool = AtomicBool::new(false);
static SERVICE_STOPPING: AtomicBool = AtomicBool::new(false);
static SERVICE_POLLING: AtomicBool = AtomicBool::new(false);
static SERVICE_WAKE_APIC: AtomicU32 = AtomicU32::new(u32::MAX);
static SERVICE_POOLED_SLOT: AtomicU32 = AtomicU32::new(u32::MAX);

/// Partition VirtIO-blk AP-to-BSP mailbox strictly bounds-checked by [`StorageLeaseTable`].
pub struct StoragePartBlkChannel {
    mailbox: ApBlkMailbox,
    generation: AtomicU64,
    slot: AtomicUsize,
    offset: AtomicU64,
    ptr: AtomicPtr<u8>,
    len: AtomicUsize,
    is_write: AtomicBool,
}

impl StoragePartBlkChannel {
    pub const fn new() -> Self {
        Self {
            mailbox: ApBlkMailbox::new(),
            generation: AtomicU64::new(0),
            slot: AtomicUsize::new(0),
            offset: AtomicU64::new(0),
            ptr: AtomicPtr::new(core::ptr::null_mut()),
            len: AtomicUsize::new(0),
            is_write: AtomicBool::new(false),
        }
    }

    pub fn reset(&self) {
        self.mailbox.reset();
    }

    pub fn abort(&self) {
        self.mailbox.abort();
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.mailbox.has_pending()
    }

    /// Invoked from a `storage-service` AP vCPU to read or write sectors inside leased `slot`.
    pub fn transfer_blocking(
        &self,
        generation: u64,
        slot: usize,
        part_offset: u64,
        ptr: *mut u8,
        len: usize,
        is_write: bool,
    ) -> bool {
        if self.mailbox.is_aborted() || ptr.is_null() || len == 0 {
            return false;
        }
        self.generation.store(generation, Ordering::Relaxed);
        self.slot.store(slot, Ordering::Relaxed);
        self.offset.store(part_offset, Ordering::Relaxed);
        self.ptr.store(ptr, Ordering::Relaxed);
        self.len.store(len, Ordering::Relaxed);
        self.is_write.store(is_write, Ordering::Relaxed);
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

    /// Services one pending `storage-service` VirtIO-blk I/O on BSP with strict partition bounds check.
    pub fn service_once(&self) -> bool {
        if !self.mailbox.has_pending() {
            return false;
        }
        let generation = self.generation.load(Ordering::Relaxed);
        let slot = self.slot.load(Ordering::Relaxed);
        let part_offset = self.offset.load(Ordering::Relaxed);
        let ptr = self.ptr.load(Ordering::Relaxed);
        let len = self.len.load(Ordering::Relaxed);
        let is_write = self.is_write.load(Ordering::Relaxed);

        let checked = {
            let guard = LEASES.lock();
            guard.bounds_check_io(generation, slot, part_offset, len, is_write)
        };
        let ok = match checked {
            Ok((disk_idx, phys_offset)) if !ptr.is_null() => {
                if is_write {
                    let src = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
                    crate::block::write_bytes(disk_idx, phys_offset, src).is_ok()
                } else {
                    let dst = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
                    crate::block::read_bytes(disk_idx, phys_offset, dst).is_ok()
                }
            }
            _ => false,
        };
        let _ = self.mailbox.complete(ok);
        true
    }
}

pub static STORAGE_PART_BLK_CHANNEL: StoragePartBlkChannel = StoragePartBlkChannel::new();

#[derive(Clone, Copy, PartialEq, Eq)]
enum RpcState {
    Idle = 0,
    RequestReady = 1,
    InFlight = 2,
    ReplyReady = 3,
    Aborted = 4,
}

struct RpcFrame {
    op: u16,
    status: i16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
}

impl RpcFrame {
    const fn empty() -> Self {
        Self {
            op: 0,
            status: 0,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        }
    }
}

/// Result returned by `storage-service` for one host-validated `VFS2` POSIX RPC.
pub struct ServiceVfsReply {
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

static RPC_CALLER_LOCK: SpinMutex<()> = SpinMutex::new(());
static RPC_STATE: AtomicU32 = AtomicU32::new(RpcState::Idle as u32);
static RPC_FRAME: SpinMutex<RpcFrame> = SpinMutex::new(RpcFrame::empty());

fn wake_service_vcpu0() {
    if SERVICE_POLLING.load(Ordering::SeqCst) {
        return;
    }
    let pooled = SERVICE_POOLED_SLOT.load(Ordering::Acquire);
    if pooled != u32::MAX && crate::svm_smp::wake_app_vcpu0(pooled as usize) {
        return;
    }
    let apic = SERVICE_WAKE_APIC.load(Ordering::Acquire);
    if apic != u32::MAX {
        crate::smp::wake_ap(apic);
    }
}

pub(crate) fn set_service_wake_target(pooled_slot: Option<usize>, dedicated_apic: Option<u32>) {
    SERVICE_POOLED_SLOT.store(pooled_slot.map_or(u32::MAX, |s| s as u32), Ordering::Release);
    SERVICE_WAKE_APIC.store(dedicated_apic.unwrap_or(u32::MAX), Ordering::Release);
}

pub(crate) fn set_service_polling(polling: bool) {
    SERVICE_POLLING.store(polling, Ordering::SeqCst);
}

#[inline]
pub(crate) fn has_pending_rpc_for_service() -> bool {
    RPC_STATE.load(Ordering::Acquire) == RpcState::RequestReady as u32
}

#[inline]
pub(crate) fn is_service_stopping() -> bool {
    SERVICE_STOPPING.load(Ordering::Acquire)
}

#[inline]
pub fn is_service_ready() -> bool {
    SERVICE_READY.load(Ordering::Acquire)
}

/// Scans all discovered NVMe, SATA AHCI, and USB partitions, probes their filesystems,
/// and registers any newly found partitions in the single-owner [`StorageLeaseTable`].
pub fn refresh_partitions() {
    let mut next_idx = [0usize; 9];
    let fs_slot = |fs: FsKind| -> usize {
        match fs {
            FsKind::Ext4 => 0,
            FsKind::Ntfs => 1,
            FsKind::Btrfs => 2,
            FsKind::Xfs => 3,
            FsKind::Exfat => 4,
            FsKind::Vfat => 5,
            FsKind::F2fs => 6,
            FsKind::Iso9660 => 7,
            FsKind::Unknown => 8,
        }
    };

    let mut discovered = Vec::new();
    let count = crate::block::disk_count();
    for disk_idx in 0..count {
        let Some(info) = crate::block::disk_info(disk_idx) else {
            continue;
        };
        let writable_backing = crate::block::is_writable(disk_idx);
        let parts = crate::block::disk_partitions_detailed(disk_idx);
        if parts.is_empty() {
            // Whole-disk filesystem (e.g. raw ISO-9660 or raw ext4/exfat USB flash).
            let total_bytes = info.total_sectors.saturating_mul(info.sector_size as u64);
            let fs = crate::block::probe_partition_fs(disk_idx, 0, total_bytes);
            if fs != FsKind::Unknown {
                let s = fs_slot(fs);
                let num = next_idx[s];
                next_idx[s] += 1;
                discovered.push(PartitionDesc {
                    vol_name: format!("{}{num}", fs.vol_prefix()),
                    disk_idx,
                    part_num: 0,
                    byte_start: 0,
                    byte_len: total_bytes,
                    sector_size: info.sector_size,
                    fs_kind: fs,
                    is_esp: false,
                    writable_backing,
                });
            }
            continue;
        }
        for p in parts {
            let fs = crate::block::probe_partition_fs(disk_idx, p.byte_start, p.byte_len);
            if fs == FsKind::Unknown {
                continue;
            }
            let vol_name = if p.is_esp {
                String::from("esp0")
            } else {
                let s = fs_slot(fs);
                let num = next_idx[s];
                next_idx[s] += 1;
                format!("{}{num}", fs.vol_prefix())
            };
            discovered.push(PartitionDesc {
                vol_name,
                disk_idx,
                part_num: p.part_num,
                byte_start: p.byte_start,
                byte_len: p.byte_len,
                sector_size: info.sector_size,
                fs_kind: fs,
                is_esp: p.is_esp,
                writable_backing,
            });
        }
    }

    let mut guard = LEASES.lock();
    for desc in discovered {
        let _ = guard.register_partition(desc);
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

/// Acquires exclusive single-owner partition leases for a new `storage-service` launch.
pub(crate) fn begin_service_session() -> (u64, Vec<LeasedPartitionSlot>) {
    refresh_partitions();
    SERVICE_READY.store(false, Ordering::Release);
    SERVICE_STOPPING.store(false, Ordering::Release);
    STORAGE_PART_BLK_CHANNEL.reset();
    RPC_STATE.store(RpcState::Idle as u32, Ordering::Release);
    let (generation, slots) = LEASES.lock().claim_partitions_for_service();
    ACTIVE_GEN.store(generation, Ordering::Release);
    (generation, slots)
}

/// Releases all partition leases and aborts any waiting RPC when `storage-service` exits.
pub(crate) fn end_service_session(generation: u64) {
    SERVICE_READY.store(false, Ordering::Release);
    SERVICE_STOPPING.store(false, Ordering::Release);
    SERVICE_POLLING.store(false, Ordering::SeqCst);
    set_service_wake_target(None, None);
    STORAGE_PART_BLK_CHANNEL.abort();
    RPC_STATE.store(RpcState::Aborted as u32, Ordering::Release);
    let _ = LEASES.lock().release_service_generation(generation);
    let _ = ACTIVE_GEN.compare_exchange(generation, 0, Ordering::AcqRel, Ordering::Acquire);
}

/// Returns `Some((generation, rw))` if `vol_name` is actively mounted by `storage-service`.
pub fn active_service_vol(vol_name: &str) -> Option<(u64, bool)> {
    if !SERVICE_READY.load(Ordering::Acquire) {
        return None;
    }
    LEASES.lock().active_service_vol(vol_name)
}

/// Handles `HC_STORAGE_SVC_HELLO` (`payload` contains newline-separated `vol_name:rw|ro` records).
pub(crate) fn handle_hello(report: &[u8]) -> u64 {
    let generation = ACTIVE_GEN.load(Ordering::Acquire);
    if generation == 0 {
        return u64::MAX;
    }
    let Ok(text) = core::str::from_utf8(report) else {
        return u64::MAX;
    };
    let mut confirmed = 0u64;
    let mut guard = LEASES.lock();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((vol, mode)) = trimmed.split_once(':') else {
            continue;
        };
        let actual_rw = mode == "rw";
        if guard.confirm_mounted(generation, vol, actual_rw) {
            confirmed += 1;
        }
    }
    drop(guard);
    SERVICE_READY.store(true, Ordering::Release);
    crate::smp::wake_bsp();
    confirmed
}

/// Handles `HC_STORAGE_SVC_RECV`: copies the pending `VFS2` request frame to the service buffer.
/// Returns `Some(total_bytes)` when a request was delivered, or `None` when idle.
pub(crate) fn handle_recv(max_buf: usize) -> Option<(Vec<u8>, [u8; HEADER_BYTES])> {
    if RPC_STATE
        .compare_exchange(
            RpcState::RequestReady as u32,
            RpcState::InFlight as u32,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return None;
    }
    let frame = RPC_FRAME.lock();
    let max_pay = max_buf.saturating_sub(HEADER_BYTES).min(MAX_VFS_BULK_PAYLOAD_BYTES);
    let take = frame.payload.len().min(max_pay);
    let hdr = cranos_runtime::vfs_bridge::encode_reply_header_v2(
        cranos_runtime::vfs_bridge::VfsReplyHeader {
            magic: VFS2_MAGIC,
            op: frame.op,
            status: STATUS_OK,
            arg0: frame.arg0,
            arg1: frame.arg1,
            payload_len: take,
            aux0: frame.aux0,
            aux1: frame.aux1,
        },
    );
    let payload = frame.payload[..take].to_vec();
    Some((payload, hdr))
}

/// Handles `HC_STORAGE_SVC_SEND`: records the reply frame and wakes the waiting BSP caller.
pub(crate) fn handle_send(hdr: &[u8; HEADER_BYTES], payload: Vec<u8>) -> bool {
    if RPC_STATE.load(Ordering::Acquire) != RpcState::InFlight as u32 {
        return false;
    }
    let op = u16::from_le_bytes([hdr[4], hdr[5]]);
    let status = i16::from_le_bytes([hdr[6], hdr[7]]);
    let arg0 = u64::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15]]);
    let arg1 = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let aux0 = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let aux1 = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    {
        let mut frame = RPC_FRAME.lock();
        frame.op = op;
        frame.status = status;
        frame.arg0 = arg0;
        frame.arg1 = arg1;
        frame.aux0 = aux0;
        frame.aux1 = aux1;
        frame.payload = payload;
    }
    RPC_STATE.store(RpcState::ReplyReady as u32, Ordering::Release);
    crate::smp::wake_bsp();
    true
}

/// Executes one host-validated `VFS2` POSIX RPC on `storage-service`, pumping
/// [`STORAGE_PART_BLK_CHANNEL`] on BSP while waiting so cache-miss disk I/O never deadlocks.
pub fn execute_vfs2_rpc(
    vol_name: &str,
    require_rw: bool,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: Vec<u8>,
) -> Result<ServiceVfsReply, i16> {
    if op != OP_SYNC_UNMOUNT {
        let Some((_, rw)) = active_service_vol(vol_name) else {
            return Err(STATUS_EIO);
        };
        if require_rw && !rw {
            return Err(STATUS_EROFS);
        }
    } else if !SERVICE_READY.load(Ordering::Acquire) {
        return Err(STATUS_EIO);
    }

    let _serial = RPC_CALLER_LOCK.lock();
    if RPC_STATE.load(Ordering::Acquire) == RpcState::Aborted as u32 {
        return Err(STATUS_EIO);
    }
    {
        let mut frame = RPC_FRAME.lock();
        frame.op = op;
        frame.status = STATUS_OK;
        frame.arg0 = arg0;
        frame.arg1 = arg1;
        frame.aux0 = aux0;
        frame.aux1 = aux1;
        frame.payload = payload;
    }
    RPC_STATE.store(RpcState::RequestReady as u32, Ordering::Release);
    wake_service_vcpu0();

    let deadline_ns = crate::cpu::now_nanos().saturating_add(15_000_000_000);
    loop {
        while STORAGE_PART_BLK_CHANNEL.service_once() {}
        let st = RPC_STATE.load(Ordering::Acquire);
        if st == RpcState::ReplyReady as u32 {
            let reply = {
                let mut frame = RPC_FRAME.lock();
                ServiceVfsReply {
                    status: frame.status,
                    arg0: frame.arg0,
                    arg1: frame.arg1,
                    aux0: frame.aux0,
                    aux1: frame.aux1,
                    payload: core::mem::take(&mut frame.payload),
                }
            };
            RPC_STATE.store(RpcState::Idle as u32, Ordering::Release);
            return Ok(reply);
        }
        if st == RpcState::Aborted as u32 || crate::cpu::now_nanos() >= deadline_ns {
            RPC_STATE.store(RpcState::Idle as u32, Ordering::Release);
            return Err(STATUS_EIO);
        }
        core::hint::spin_loop();
    }
}

/// Flushes all dirty caches and cleanly unmounts every RW filesystem owned by `storage-service`
/// prior to reboot or shutdown.
pub fn sync_and_unmount_all() {
    let generation = ACTIVE_GEN.load(Ordering::Acquire);
    if generation == 0 || !SERVICE_READY.load(Ordering::Acquire) {
        return;
    }
    let _ = LEASES.lock().begin_unmount(generation);
    let _ = execute_vfs2_rpc("", false, OP_SYNC_UNMOUNT, 0, 0, 0, 0, Vec::new());
    SERVICE_STOPPING.store(true, Ordering::Release);
    wake_service_vcpu0();
}

/// Formats JSON telemetry for `/vm/status` and `/sys`.
pub(crate) fn status_json() -> String {
    let generation = ACTIVE_GEN.load(Ordering::Acquire);
    let state = if SERVICE_STOPPING.load(Ordering::Acquire) {
        "unmounting"
    } else if SERVICE_READY.load(Ordering::Acquire) {
        "ready"
    } else if generation != 0 {
        "starting"
    } else {
        "stopped"
    };
    let snap = LEASES.lock().snapshot();
    let mut parts_json = String::new();
    for (idx, (desc, owner)) in snap.iter().enumerate() {
        if idx > 0 {
            parts_json.push(',');
        }
        let (owner_str, rw) = match owner {
            PartitionOwner::HostReadOnly => ("host_ro", false),
            PartitionOwner::LegacyCranvol => ("legacy_cranvol", true),
            PartitionOwner::StorageService { rw, mounted, .. } => {
                if *mounted {
                    ("storage_service", *rw)
                } else {
                    ("storage_mounting", *rw)
                }
            }
            PartitionOwner::Unmounting { .. } => ("unmounting", false),
        };
        parts_json.push_str(&format!(
            "{{\"vol\":\"{}\",\"fs\":\"{}\",\"disk\":{},\"part\":{},\"mib\":{},\"esp\":{},\"owner\":\"{}\",\"rw\":{}}}",
            desc.vol_name,
            desc.fs_kind.label(),
            desc.disk_idx,
            desc.part_num,
            desc.byte_len >> 20,
            desc.is_esp,
            owner_str,
            rw,
        ));
    }
    format!(
        "{{\"state\":\"{}\",\"generation\":{},\"partitions\":[{}]}}",
        state, generation, parts_json
    )
}
