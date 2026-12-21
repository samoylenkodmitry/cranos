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
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::ap_service::ApBlkMailbox;
use cranos_runtime::storage_service::{
    FsKind, LeasedPartitionSlot, PartitionDesc, PartitionOwner, StorageLeaseTable,
};
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_CREATE, OP_MKDIR, OP_READ,
    OP_READDIR, OP_RENAME, OP_RMDIR, OP_STAT, OP_STATFS, OP_SYNC_UNMOUNT, OP_TRUNCATE, OP_UNLINK,
    OP_WRITE, STATUS_EEXIST, STATUS_EIO, STATUS_EROFS, STATUS_OK, VFS2_MAGIC, parse_host_path,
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

const PART_OP_READ: u8 = 0;
const PART_OP_WRITE_NOFLUSH: u8 = 1;
const PART_OP_FLUSH: u8 = 2;

/// Partition VirtIO-blk AP-to-BSP mailbox strictly bounds-checked by [`StorageLeaseTable`].
pub struct StoragePartBlkChannel {
    mailbox: ApBlkMailbox,
    generation: AtomicU64,
    slot: AtomicUsize,
    offset: AtomicU64,
    ptr: AtomicPtr<u8>,
    len: AtomicUsize,
    op: AtomicU8,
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
            op: AtomicU8::new(PART_OP_READ),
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
        self.op.store(
            if is_write { PART_OP_WRITE_NOFLUSH } else { PART_OP_READ },
            Ordering::Relaxed,
        );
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

    /// Invoked from a `storage-service` AP vCPU on `VIRTIO_BLK_T_FLUSH` to issue hardware NVM Flush.
    pub fn flush_blocking(&self, generation: u64, slot: usize) -> bool {
        if self.mailbox.is_aborted() {
            return false;
        }
        self.generation.store(generation, Ordering::Relaxed);
        self.slot.store(slot, Ordering::Relaxed);
        self.offset.store(0, Ordering::Relaxed);
        self.ptr.store(core::ptr::null_mut(), Ordering::Relaxed);
        self.len.store(0, Ordering::Relaxed);
        self.op.store(PART_OP_FLUSH, Ordering::Relaxed);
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
        let op = self.op.load(Ordering::Relaxed);

        let ok = if op == PART_OP_FLUSH {
            let checked = {
                let guard = LEASES.lock();
                guard.bounds_check_io(generation, slot, 0, 512, true)
            };
            match checked {
                Ok((disk_idx, _)) => crate::block::flush_disk(disk_idx).is_ok(),
                Err(_) => false,
            }
        } else {
            let is_write = op == PART_OP_WRITE_NOFLUSH;
            let checked = {
                let guard = LEASES.lock();
                guard.bounds_check_io(generation, slot, part_offset, len, is_write)
            };
            match checked {
                Ok((disk_idx, phys_offset)) if !ptr.is_null() => {
                    if is_write {
                        let src = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
                        crate::block::write_bytes_noflush(disk_idx, phys_offset, src).is_ok()
                    } else {
                        let dst = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
                        crate::block::read_bytes(disk_idx, phys_offset, dst).is_ok()
                    }
                }
                _ => false,
            }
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
    let mut last_power_ns = crate::cpu::now_nanos();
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
        let now = crate::cpu::now_nanos();
        if now.saturating_sub(last_power_ns) >= 250_000_000 {
            let _ = crate::power::tick(true);
            last_power_ns = now;
        }
        if st == RpcState::Aborted as u32 || now >= deadline_ns {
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

/// Live snapshot of the isolated multi-FS `storage-service` and all discovered partitions.
#[derive(Clone, Debug)]
pub struct StorageServiceSnapshot {
    pub state: &'static str,
    pub generation: u64,
    pub partitions: Vec<LivePartitionStatus>,
}

/// Captures a structured snapshot of `storage-service` state and every discovered partition.
pub fn snapshot_status() -> StorageServiceSnapshot {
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
    let partitions = snap
        .into_iter()
        .map(|(desc, owner)| {
            let (owner_str, rw) = match owner {
                PartitionOwner::HostReadOnly => ("host_ro", false),
                PartitionOwner::LegacyCranvol => ("legacy_cranvol", true),
                PartitionOwner::StorageService { rw, mounted, .. } => {
                    if mounted {
                        ("storage_service", rw)
                    } else {
                        ("storage_mounting", rw)
                    }
                }
                PartitionOwner::Unmounting { .. } => ("unmounting", false),
            };
            LivePartitionStatus {
                vol: desc.vol_name,
                fs: String::from(desc.fs_kind.label()),
                disk: desc.disk_idx,
                part: desc.part_num,
                mib: desc.byte_len >> 20,
                esp: desc.is_esp,
                owner: owner_str,
                rw,
            }
        })
        .collect();
    StorageServiceSnapshot {
        state,
        generation,
        partitions,
    }
}

/// Ensures `storage-service` is booted and ready to serve `VFS2` RPCs, starting it on demand.
pub async fn ensure_service_ready() -> Result<(), String> {
    if is_service_ready() {
        return Ok(());
    }
    if ACTIVE_GEN.load(Ordering::Acquire) == 0 {
        crate::tools::start_storage_service_vm()?;
    }
    let deadline_ns = crate::cpu::now_nanos().saturating_add(25_000_000_000);
    loop {
        while STORAGE_PART_BLK_CHANNEL.service_once() {}
        if is_service_ready() {
            return Ok(());
        }
        if !crate::tools::is_storage_service_running() && ACTIVE_GEN.load(Ordering::Acquire) == 0 {
            return Err(String::from("storage-service exited before becoming ready"));
        }
        if crate::cpu::now_nanos() >= deadline_ns {
            return Err(String::from("timed out waiting for storage-service"));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Recursively creates every directory component in `service_path` (e.g. `/vol0/cranos/homes/chrome`)
/// on a writable partition mounted inside `storage-service`.
pub fn ensure_dir_all(vol_name: &str, service_path: &str) -> Result<(), String> {
    let trimmed = service_path.trim_end_matches('/');
    let mut parts = trimmed.split('/').filter(|s| !s.is_empty());
    let Some(vol_seg) = parts.next() else {
        return Err(String::from("empty service directory path"));
    };
    let mut cur = format!("/{vol_seg}");
    for seg in parts {
        cur.push('/');
        cur.push_str(seg);
        let rep = execute_vfs2_rpc(
            vol_name,
            true,
            OP_MKDIR,
            0o755,
            0,
            0,
            0,
            cur.as_bytes().to_vec(),
        )
        .map_err(|st| format!("mkdir '{cur}' failed (status {st})"))?;
        if rep.status != STATUS_OK && rep.status != STATUS_EEXIST {
            return Err(format!("mkdir '{cur}' failed (status {})", rep.status));
        }
    }
    Ok(())
}

/// Normalizes a CranOS host path (`/ntfs2/foo`, `/vol0/bar`, `vol0:/bar`, `/btrfs0/baz`) to
/// `(vol_name, service_path, rw)` when that volume is actively owned by `storage-service`.
pub fn parse_live_service_target(host_path: &str) -> Option<(String, String, bool)> {
    if !is_service_ready() {
        return None;
    }
    let trimmed = host_path.trim();
    let normalized = if let Some((vol, rel)) = trimmed.split_once(':') {
        let rel = rel.trim_start_matches('/');
        if rel.is_empty() {
            format!("/{vol}")
        } else {
            format!("/{vol}/{rel}")
        }
    } else if trimmed.starts_with('/') {
        String::from(trimmed)
    } else {
        return None;
    };
    let target = parse_host_path(&normalized).ok()?;
    let (vol, rel) = target.service_path()?;
    let (_, rw) = active_service_vol(&vol)?;
    let svc_path = if rel == "/" {
        format!("/{vol}")
    } else {
        format!("/{vol}{rel}")
    };
    Some((vol, svc_path, rw))
}

/// Lists a directory live via `storage-service` when `host_path` lives on a service-owned volume.
pub fn try_list_dir_live(host_path: &str) -> Option<Result<Vec<crate::ext4::FsDirEntry>, String>> {
    let (vol, svc_path, _) = parse_live_service_target(host_path)?;
    let mut out = Vec::new();
    let mut cursor = 0u64;
    for _ in 0..64 {
        let rep = match execute_vfs2_rpc(
            &vol,
            false,
            OP_READDIR,
            cursor,
            MAX_VFS_BULK_PAYLOAD_BYTES as u32,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        ) {
            Ok(r) => r,
            Err(st) => return Some(Err(format!("storage-service readdir failed ({st})"))),
        };
        if rep.status != STATUS_OK {
            return Some(Err(format!("storage-service readdir status {}", rep.status)));
        }
        let mut off = 0usize;
        while off + 12 <= rep.payload.len() {
            let is_dir = rep.payload[off] != 0;
            let nlen = u16::from_le_bytes([rep.payload[off + 2], rep.payload[off + 3]]) as usize;
            let size = u64::from_le_bytes([
                rep.payload[off + 4],
                rep.payload[off + 5],
                rep.payload[off + 6],
                rep.payload[off + 7],
                rep.payload[off + 8],
                rep.payload[off + 9],
                rep.payload[off + 10],
                rep.payload[off + 11],
            ]);
            off += 12;
            if off + nlen > rep.payload.len() {
                break;
            }
            if let Ok(name) = core::str::from_utf8(&rep.payload[off..off + nlen])
                && !crate::wifi::is_restricted_secret_path(name)
            {
                out.push(crate::ext4::FsDirEntry {
                    name: String::from(name),
                    inode: 0,
                    is_dir,
                    size,
                });
            }
            off += nlen;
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
    let (vol, svc_path, _) = parse_live_service_target(host_path)?;
    let want = max_bytes.min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
    let rep = match execute_vfs2_rpc(
        &vol,
        false,
        OP_READ,
        0,
        want,
        0,
        0,
        svc_path.as_bytes().to_vec(),
    ) {
        Ok(r) => r,
        Err(st) => return Some(Err(format!("storage-service read failed ({st})"))),
    };
    if rep.status != STATUS_OK {
        return Some(Err(format!("storage-service read status {}", rep.status)));
    }
    Some(Ok(String::from_utf8_lossy(&rep.payload).into_owned()))
}

/// Locates `<image>.img` under `/<vol>/cranos/images/<image>.img` on any active `storage-service`
/// partition and returns `(vol, service_path, byte_len)`.
pub fn find_live_container_image(image: &str) -> Option<(String, String, u64)> {
    if !is_service_ready() || image.is_empty() || image.contains('/') || image.contains("..") {
        return None;
    }
    let snap = snapshot_status();
    for p in snap.partitions {
        if p.owner != "storage_service" || p.esp {
            continue;
        }
        let svc_path = format!("/{}/cranos/images/{image}.img", p.vol);
        if let Ok(rep) = execute_vfs2_rpc(
            &p.vol,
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
            return Some((p.vol, svc_path, rep.arg0));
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

/// Executes one host-initiated POSIX `VFS2` operation (`stat`, `readdir`, `read`, `write`,
/// `mkdir`, `rename`, `unlink`, `rmdir`, `statfs`) on a partition mounted by `storage-service`.
pub fn host_vfs_op(
    action: &str,
    path: &str,
    path2: Option<&str>,
    data: &[u8],
) -> Result<String, String> {
    let Some((vol, svc_path, rw)) = parse_live_service_target(path) else {
        return Err(String::from(
            "path is not on a partition mounted by storage-service",
        ));
    };
    match action {
        "stat" => {
            let rep = execute_vfs2_rpc(&vol, false, OP_STAT, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("stat failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("stat status {}", rep.status));
            }
            let is_dir = (rep.arg1 & FLAG_IS_DIR) != 0;
            Ok(format!(
                "{{\"ok\":true,\"vol\":\"{vol}\",\"rw\":{rw},\"size\":{},\"is_dir\":{is_dir},\"mode\":{},\"mtime\":{}}}",
                rep.arg0, rep.aux0, rep.aux1
            ))
        }
        "statfs" => {
            let rep = execute_vfs2_rpc(&vol, false, OP_STATFS, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("statfs failed ({st})"))?;
            if rep.status != STATUS_OK || rep.payload.len() < 48 {
                return Err(format!("statfs status {}", rep.status));
            }
            let rd64 = |off: usize| -> u64 {
                u64::from_le_bytes(rep.payload[off..off + 8].try_into().unwrap_or([0; 8]))
            };
            let blocks = rd64(0);
            let bavail = rd64(16);
            let bsize = rd64(40);
            Ok(format!(
                "{{\"ok\":true,\"vol\":\"{vol}\",\"rw\":{rw},\"total_mib\":{},\"free_mib\":{}}}",
                blocks.saturating_mul(bsize) >> 20,
                bavail.saturating_mul(bsize) >> 20
            ))
        }
        "readdir" => {
            let entries = try_list_dir_live(path)
                .ok_or_else(|| String::from("volume not owned by storage-service"))??;
            let list: Vec<serde_json::Value> = entries
                .into_iter()
                .map(|e| serde_json::json!({"name": e.name, "is_dir": e.is_dir, "size": e.size}))
                .collect();
            Ok(serde_json::json!({"ok": true, "vol": vol, "rw": rw, "entries": list}).to_string())
        }
        "read" => {
            let txt = try_read_text_live(path, MAX_VFS_BULK_PAYLOAD_BYTES)
                .ok_or_else(|| String::from("volume not owned by storage-service"))??;
            Ok(serde_json::json!({"ok": true, "vol": vol, "bytes": txt.len(), "text": txt}).to_string())
        }
        "mkdir" => {
            let rep = execute_vfs2_rpc(&vol, true, OP_MKDIR, 0o755, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("mkdir failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("mkdir status {}", rep.status));
            }
            Ok(format!("{{\"ok\":true,\"vol\":\"{vol}\",\"created\":\"{svc_path}\"}}"))
        }
        "write" => {
            let create = execute_vfs2_rpc(&vol, true, OP_CREATE, 0o644, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("create failed ({st})"))?;
            if create.status != STATUS_OK && create.status != STATUS_EEXIST {
                return Err(format!("create status {}", create.status));
            }
            let trunc = execute_vfs2_rpc(&vol, true, OP_TRUNCATE, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("truncate failed ({st})"))?;
            if trunc.status != STATUS_OK {
                return Err(format!("truncate status {}", trunc.status));
            }
            let pbytes = svc_path.as_bytes();
            let take = data
                .len()
                .min(MAX_VFS_BULK_PAYLOAD_BYTES.saturating_sub(pbytes.len()));
            let mut pay = Vec::with_capacity(pbytes.len() + take);
            pay.extend_from_slice(pbytes);
            pay.extend_from_slice(&data[..take]);
            let rep = execute_vfs2_rpc(&vol, true, OP_WRITE, 0, 0, pbytes.len() as u32, 0, pay)
                .map_err(|st| format!("write failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("write status {}", rep.status));
            }
            Ok(format!("{{\"ok\":true,\"vol\":\"{vol}\",\"written\":{}}}", rep.arg0))
        }
        "rename" => {
            let dst = path2.ok_or_else(|| String::from("rename requires 'dst'"))?;
            let Some((vol2, svc_dst, _)) = parse_live_service_target(dst) else {
                return Err(String::from("rename destination is not on storage-service"));
            };
            if vol2 != vol {
                return Err(String::from("cross-volume rename is not supported (EXDEV)"));
            }
            let mut pay = Vec::with_capacity(svc_path.len() + svc_dst.len());
            pay.extend_from_slice(svc_path.as_bytes());
            pay.extend_from_slice(svc_dst.as_bytes());
            let rep = execute_vfs2_rpc(&vol, true, OP_RENAME, 0, 0, svc_path.len() as u32, 0, pay)
                .map_err(|st| format!("rename failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("rename status {}", rep.status));
            }
            Ok(format!("{{\"ok\":true,\"vol\":\"{vol}\",\"dst\":\"{svc_dst}\"}}"))
        }
        "unlink" => {
            let rep = execute_vfs2_rpc(&vol, true, OP_UNLINK, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("unlink failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("unlink status {}", rep.status));
            }
            Ok(format!("{{\"ok\":true,\"vol\":\"{vol}\",\"removed\":\"{svc_path}\"}}"))
        }
        "rmdir" => {
            let rep = execute_vfs2_rpc(&vol, true, OP_RMDIR, 0, 0, 0, 0, svc_path.as_bytes().to_vec())
                .map_err(|st| format!("rmdir failed ({st})"))?;
            if rep.status != STATUS_OK {
                return Err(format!("rmdir status {}", rep.status));
            }
            Ok(format!("{{\"ok\":true,\"vol\":\"{vol}\",\"removed\":\"{svc_path}\"}}"))
        }
        other => Err(format!("unknown storage VFS action: {other}")),
    }
}

/// Formats JSON telemetry for `/vm/status` and `/sys`.
pub(crate) fn status_json() -> String {
    let snap = snapshot_status();
    let mut parts_json = String::new();
    for (idx, p) in snap.partitions.iter().enumerate() {
        if idx > 0 {
            parts_json.push(',');
        }
        parts_json.push_str(&format!(
            "{{\"vol\":\"{}\",\"fs\":\"{}\",\"disk\":{},\"part\":{},\"mib\":{},\"esp\":{},\"owner\":\"{}\",\"rw\":{}}}",
            p.vol, p.fs, p.disk, p.part, p.mib, p.esp, p.owner, p.rw,
        ));
    }
    format!(
        "{{\"state\":\"{}\",\"generation\":{},\"partitions\":[{}]}}",
        snap.state, snap.generation, parts_json
    )
}
