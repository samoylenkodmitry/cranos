//! Pure-safe Intel VT-x Phase 11 runtime: modern VirtIO 1.2 `virtio-mmio` v2 host VFS bridge
//! (`VtxVirtioFs`), concurrent multi-container CoW pool scheduler (`VtxContainerPool`),
//! per-container isolated NAT routing (`VtxPoolNatRouter`), and embedded Ring-3 Linux 6.18.65
//! dual-container probe image (`build_vtx_pool_initramfs`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::npt_plan::PAGE_4K;
use crate::vtx_input::{VtxContainerSession, build_container_udp_request_frame};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_net_fb::{VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_STRIDE, VTX_FB_PROBE_WIDTH};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_virtio::{
    REG_CONFIG_BASE, REG_CONFIG_GENERATION, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL,
    REG_DEVICE_ID, REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK,
    REG_INTERRUPT_STATUS, REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_HIGH, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VENDOR_ID, REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_VENDOR_ID_CRANOS, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT,
    VIRTQ_DESC_F_WRITE, VTX_VIRTIO_MMIO_SIZE,
};

/// VirtIO 1.2 File System device ID (`VIRTIO_ID_FS = 26`).
pub const VIRTIO_DEVICE_ID_FS: u32 = 26;
/// Default `virtio-fs` MMIO GPA matching Linux guest `virtio-mmio.4` (`4K@0xd0005000:3`).
pub const VTX_FS_MMIO_GPA: u64 = 0xD000_5000;
/// Size of the `virtio-fs` MMIO register window (`4 KiB`).
pub const VTX_FS_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC GSI line for `VtxVirtioFs` (matching `guest_kernel::DEVICES`).
pub const VTX_FS_GSI: u8 = 3;

/// VirtIO-FS hiprio queue index (`Queue 0`).
pub const VTX_FS_QUEUE_HIPRIO: u32 = 0;
/// VirtIO-FS primary request queue index (`Queue 1`).
pub const VTX_FS_QUEUE_REQUEST: u32 = 1;

/// Maximum virtqueue depth supported by [`VtxVirtioFs`].
pub const VTX_FS_QUEUE_MAX: u32 = 64;
/// Maximum descriptors traversed per virtqueue chain (cycle/DoS cap).
pub const VTX_FS_MAX_CHAIN_DESCS: usize = 16;

/// Length of the VirtIO-FS config-space mount tag in bytes (per VirtIO 1.2 §5.11.4).
pub const VTX_FS_TAG_LEN: usize = 36;
/// Default VirtIO-FS mount tag exposed in config space.
pub const VTX_FS_DEFAULT_TAG: &[u8] = b"cranos-fs";

/// Maximum mount allowlist rules per [`VtxVirtioFs`] instance.
pub const VTX_FS_MAX_MOUNTS: usize = 8;
/// Maximum mount prefix length in bytes.
pub const VTX_FS_MAX_PREFIX_BYTES: usize = 64;
/// Maximum path length in bytes for VFS requests and stored files.
pub const VTX_FS_MAX_PATH_BYTES: usize = 128;
/// Maximum single-request payload / file size in bytes (keeps stack-only zero-alloc I/O).
pub const VTX_FS_MAX_IO_BYTES: usize = 512;
/// Maximum inline files stored per [`VtxVirtioFs`] instance.
pub const VTX_FS_MAX_FILES: usize = 16;

/// Framed VFS request header size in bytes (`op`, `offset`, `path_len`, `data_len`).
pub const VTX_FS_REQ_HDR_BYTES: usize = 16;
/// Framed VFS response header size in bytes (`status`, `value_len`).
pub const VTX_FS_RESP_HDR_BYTES: usize = 8;

/// VFS operation: read file bytes at `offset`.
pub const VFS_OP_READ: u32 = 1;
/// VFS operation: create or overwrite file bytes (requires `ReadWrite` mount).
pub const VFS_OP_WRITE: u32 = 2;
/// VFS operation: query file size and read-only flag.
pub const VFS_OP_STAT: u32 = 3;
/// VFS operation: list file paths under an allowed mount directory prefix.
pub const VFS_OP_LIST: u32 = 4;

/// VFS response status: success.
pub const VFS_STATUS_OK: u32 = 0;
/// VFS response status: file or mount entry not found (`ENOENT`).
pub const VFS_STATUS_ENOENT: u32 = 2;
/// VFS response status: permission denied / outside mount scope / traversal / RO write (`EACCES`).
pub const VFS_STATUS_EACCES: u32 = 13;
/// VFS response status: malformed request or invalid path (`EINVAL`).
pub const VFS_STATUS_EINVAL: u32 = 22;
/// VFS response status: file table capacity exhausted (`ENOSPC`).
pub const VFS_STATUS_ENOSPC: u32 = 28;

/// Snapshot magic header for [`VtxVirtioFsSnapshot`] (`CRNVTXF1`).
pub const VTX_FS_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXF1";
/// Snapshot format version for [`VtxVirtioFsSnapshot`].
pub const VTX_FS_SNAPSHOT_VERSION: u32 = 1;

/// Maximum concurrent isolated containers tracked by [`VtxContainerPool`].
pub const VTX_POOL_MAX_SLOTS: usize = 8;
/// Host gateway IPv4 address used by the pool NAT router (`10.0.2.2`).
pub const VTX_POOL_GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];
/// Host gateway MAC address used by the pool NAT router.
pub const VTX_POOL_GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0xC4, 0xA0, 0x01];
/// Base last IPv4 octet assigned to container slot 0 (`10.0.2.16`).
pub const VTX_POOL_BASE_IP_LAST_OCTET: u8 = 16;
/// Host UDP destination port served by the pool NAT echo router.
pub const VTX_POOL_NAT_DST_PORT: u16 = 4001;

/// Access mode for a per-container host VFS mount allowlist rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VtxFsMountAccess {
    /// Permits `READ`, `STAT`, and `LIST`; denies `WRITE` with `VFS_STATUS_EACCES`.
    ReadOnly = 0,
    /// Permits `READ`, `WRITE`, `STAT`, and `LIST` within the allowed prefix.
    ReadWrite = 1,
}

impl VtxFsMountAccess {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ReadOnly),
            1 => Some(Self::ReadWrite),
            _ => None,
        }
    }
}

/// Fixed-capacity directory mount allowlist entry (zero heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxFsMountRule {
    prefix: [u8; VTX_FS_MAX_PREFIX_BYTES],
    prefix_len: usize,
    access: VtxFsMountAccess,
}

impl VtxFsMountRule {
    /// Constructs a validated mount allowlist rule (e.g. `"/slot_a"`).
    ///
    /// Rejects empty prefixes, non-leading `/`, trailing `/`, `..`, `.`, `//`, `\`, NUL, or
    /// oversized prefixes fail-closed.
    pub fn new(prefix: &str, access: VtxFsMountAccess) -> Option<Self> {
        let b = prefix.as_bytes();
        if b.is_empty() || b.len() > VTX_FS_MAX_PREFIX_BYTES || !is_clean_abs_path(b) {
            return None;
        }
        let mut buf = [0u8; VTX_FS_MAX_PREFIX_BYTES];
        buf[..b.len()].copy_from_slice(b);
        Some(Self {
            prefix: buf,
            prefix_len: b.len(),
            access,
        })
    }

    /// Returns the validated UTF-8 mount prefix bytes.
    pub fn prefix_bytes(&self) -> &[u8] {
        &self.prefix[..self.prefix_len]
    }

    /// Returns the access policy of this mount rule.
    pub const fn access(&self) -> VtxFsMountAccess {
        self.access
    }

    /// Returns `true` when `path` equals the mount prefix or lies strictly beneath it on a `/`
    /// boundary (so `/slot_a` never matches `/slot_a_other/x`).
    pub fn matches_path(&self, path: &[u8]) -> bool {
        let pref = self.prefix_bytes();
        if path.len() < pref.len() || &path[..pref.len()] != pref {
            return false;
        }
        path.len() == pref.len() || path[pref.len()] == b'/'
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VtxFsFileEntry {
    in_use: bool,
    is_symlink: bool,
    path: [u8; VTX_FS_MAX_PATH_BYTES],
    path_len: usize,
    data: [u8; VTX_FS_MAX_IO_BYTES],
    data_len: usize,
}

impl VtxFsFileEntry {
    const EMPTY: Self = Self {
        in_use: false,
        is_symlink: false,
        path: [0u8; VTX_FS_MAX_PATH_BYTES],
        path_len: 0,
        data: [0u8; VTX_FS_MAX_IO_BYTES],
        data_len: 0,
    };

    fn path_bytes(&self) -> &[u8] {
        &self.path[..self.path_len]
    }

    fn data_bytes(&self) -> &[u8] {
        &self.data[..self.data_len]
    }
}

/// Split-virtqueue state for one [`VtxVirtioFs`] queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioFsQueue {
    pub num: u32,
    pub ready: bool,
    pub desc_gpa: u64,
    pub driver_gpa: u64,
    pub device_gpa: u64,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

/// Telemetry counters recorded by [`VtxVirtioFs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioFsStats {
    pub reads_ok: u64,
    pub writes_ok: u64,
    pub stats_ok: u64,
    pub lists_ok: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub denied_access: u64,
    pub denied_traversal: u64,
    pub denied_readonly: u64,
    pub denied_symlink: u64,
    pub not_found: u64,
    pub invalid_requests: u64,
    pub malformed_chains: u64,
}

/// Side effect returned by [`VtxVirtioFs::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioFsMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Outcome of processing pending requests on a [`VtxVirtioFs`] virtqueue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioFsProcessResult {
    pub processed: u32,
    pub malformed: u32,
    pub irq_level: bool,
}

/// Outcome of a direct zero-allocation VFS operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxFsOpResult {
    pub status: u32,
    pub value_len: u32,
}

fn is_clean_abs_path(raw: &[u8]) -> bool {
    if raw.len() < 2 || raw.len() > VTX_FS_MAX_PATH_BYTES || raw[0] != b'/' {
        return false;
    }
    if raw[raw.len() - 1] == b'/' {
        return false;
    }
    let mut seg_start = 1usize;
    let mut i = 1usize;
    while i <= raw.len() {
        let at_end = i == raw.len();
        let ch = if at_end { b'/' } else { raw[i] };
        if !at_end && (ch < 0x20 || ch == 0x7F || ch == b'\\' || ch == 0) {
            return false;
        }
        if ch == b'/' {
            let seg = &raw[seg_start..i];
            if seg.is_empty() || seg == b"." || seg == b".." {
                return false;
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    core::str::from_utf8(raw).is_ok()
}

fn looks_like_traversal(raw: &[u8]) -> bool {
    if raw.contains(&0) || raw.contains(&b'\\') {
        return true;
    }
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i <= raw.len() {
        let at_end = i == raw.len();
        if at_end || raw[i] == b'/' {
            let seg = &raw[seg_start..i];
            if seg == b".." || seg == b"." {
                return true;
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    false
}

/// Pure-safe modern VirtIO 1.2 `virtio-mmio` v2 host VFS bridge with strict mount allowlists,
/// path-traversal/symlink denial, zero-allocation steady-state reads, and `CRNVTXF1` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioFs {
    mmio_base: u64,
    gsi: u8,
    mount_tag: [u8; VTX_FS_TAG_LEN],
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    hiprio_queue: VtxVirtioFsQueue,
    request_queue: VtxVirtioFsQueue,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    mounts: [Option<VtxFsMountRule>; VTX_FS_MAX_MOUNTS],
    mount_count: usize,
    files: [VtxFsFileEntry; VTX_FS_MAX_FILES],
    stats: VtxVirtioFsStats,
}

impl VtxVirtioFs {
    /// Creates a new modern VirtIO 1.2 `virtio-fs` device at `mmio_base` driving `gsi`.
    pub fn new(mmio_base: u64, gsi: u8, tag: &[u8]) -> Self {
        let mut mount_tag = [0u8; VTX_FS_TAG_LEN];
        let copy_len = tag.len().min(VTX_FS_TAG_LEN);
        mount_tag[..copy_len].copy_from_slice(&tag[..copy_len]);
        Self {
            mmio_base,
            gsi,
            mount_tag,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            hiprio_queue: VtxVirtioFsQueue::default(),
            request_queue: VtxVirtioFsQueue::default(),
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            mounts: [None; VTX_FS_MAX_MOUNTS],
            mount_count: 0,
            files: [VtxFsFileEntry::EMPTY; VTX_FS_MAX_FILES],
            stats: VtxVirtioFsStats::default(),
        }
    }

    /// Returns the MMIO base GPA of this `virtio-fs` device.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the IOAPIC GSI line asserted by this device.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_FS_MMIO_SIZE)
    }

    /// Returns `true` when the virtqueue interrupt status bit is currently asserted.
    pub const fn irq_level(&self) -> bool {
        (self.interrupt_status & 0x3) != 0
    }

    /// Returns accumulated VFS and virtqueue telemetry counters.
    pub const fn stats(&self) -> VtxVirtioFsStats {
        self.stats
    }

    /// Returns the configured VirtIO-FS mount tag bytes.
    pub const fn mount_tag(&self) -> &[u8; VTX_FS_TAG_LEN] {
        &self.mount_tag
    }

    /// Registers a validated directory mount allowlist rule on this container's VFS bridge.
    ///
    /// Returns `false` if the prefix is invalid or the mount table is full.
    pub fn add_mount(&mut self, prefix: &str, access: VtxFsMountAccess) -> bool {
        if self.mount_count >= VTX_FS_MAX_MOUNTS {
            return false;
        }
        let Some(rule) = VtxFsMountRule::new(prefix, access) else {
            return false;
        };
        for slot in &mut self.mounts[..self.mount_count] {
            if let Some(existing) = slot
                && existing.prefix_bytes() == rule.prefix_bytes()
            {
                *slot = Some(rule);
                return true;
            }
        }
        self.mounts[self.mount_count] = Some(rule);
        self.mount_count += 1;
        true
    }

    /// Populates a host-backed regular file inside this VFS bridge (host setup path).
    pub fn seed_file(&mut self, path: &str, data: &[u8]) -> bool {
        self.seed_entry(path, data, false)
    }

    /// Populates a symlink entry inside this VFS bridge (always denied on guest access).
    pub fn seed_symlink(&mut self, path: &str, target: &[u8]) -> bool {
        self.seed_entry(path, target, true)
    }

    fn seed_entry(&mut self, path: &str, data: &[u8], is_symlink: bool) -> bool {
        let pb = path.as_bytes();
        if !is_clean_abs_path(pb) || data.len() > VTX_FS_MAX_IO_BYTES {
            return false;
        }
        for entry in &mut self.files {
            if entry.in_use && entry.path_bytes() == pb {
                entry.is_symlink = is_symlink;
                entry.data[..data.len()].copy_from_slice(data);
                entry.data_len = data.len();
                return true;
            }
        }
        for entry in &mut self.files {
            if !entry.in_use {
                entry.in_use = true;
                entry.is_symlink = is_symlink;
                entry.path[..pb.len()].copy_from_slice(pb);
                entry.path_len = pb.len();
                entry.data[..data.len()].copy_from_slice(data);
                entry.data_len = data.len();
                return true;
            }
        }
        false
    }

    /// Resets VirtIO transport registers and queues without erasing host mount rules or files.
    pub fn reset(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.hiprio_queue = VtxVirtioFsQueue::default();
        self.request_queue = VtxVirtioFsQueue::default();
        self.interrupt_status = 0;
        self.status = 0;
    }

    fn resolve_mount_access(&self, path: &[u8]) -> Option<VtxFsMountAccess> {
        let mut best_len = 0usize;
        let mut best_access = None;
        for rule in self.mounts[..self.mount_count].iter().flatten() {
            if rule.matches_path(path) && rule.prefix_len >= best_len {
                best_len = rule.prefix_len;
                best_access = Some(rule.access);
            }
        }
        best_access
    }

    /// Zero-allocation VFS `READ`: validates path and mount scope, rejects symlinks, and copies
    /// file bytes starting at `offset` into `dst`.
    pub fn read_file_into(&mut self, path: &[u8], offset: u32, dst: &mut [u8]) -> VtxFsOpResult {
        if looks_like_traversal(path) {
            self.stats.denied_traversal = self.stats.denied_traversal.saturating_add(1);
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        if !is_clean_abs_path(path) {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EINVAL,
                value_len: 0,
            };
        }
        if self.resolve_mount_access(path).is_none() {
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        for entry in &self.files {
            if entry.in_use && entry.path_bytes() == path {
                if entry.is_symlink {
                    self.stats.denied_symlink = self.stats.denied_symlink.saturating_add(1);
                    self.stats.denied_access = self.stats.denied_access.saturating_add(1);
                    return VtxFsOpResult {
                        status: VFS_STATUS_EACCES,
                        value_len: 0,
                    };
                }
                let start = (offset as usize).min(entry.data_len);
                let avail = &entry.data_bytes()[start..];
                let take = avail.len().min(dst.len()).min(VTX_FS_MAX_IO_BYTES);
                dst[..take].copy_from_slice(&avail[..take]);
                self.stats.reads_ok = self.stats.reads_ok.saturating_add(1);
                self.stats.bytes_read = self.stats.bytes_read.saturating_add(take as u64);
                return VtxFsOpResult {
                    status: VFS_STATUS_OK,
                    value_len: take as u32,
                };
            }
        }
        self.stats.not_found = self.stats.not_found.saturating_add(1);
        VtxFsOpResult {
            status: VFS_STATUS_ENOENT,
            value_len: 0,
        }
    }

    /// Zero-allocation VFS `WRITE`: enforces path cleanliness, `ReadWrite` mount permission,
    /// symlink rejection, and bounded payload size.
    pub fn write_file(&mut self, path: &[u8], offset: u32, src: &[u8]) -> VtxFsOpResult {
        if looks_like_traversal(path) {
            self.stats.denied_traversal = self.stats.denied_traversal.saturating_add(1);
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        if !is_clean_abs_path(path) || src.len() > VTX_FS_MAX_IO_BYTES {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EINVAL,
                value_len: 0,
            };
        }
        match self.resolve_mount_access(path) {
            None => {
                self.stats.denied_access = self.stats.denied_access.saturating_add(1);
                return VtxFsOpResult {
                    status: VFS_STATUS_EACCES,
                    value_len: 0,
                };
            }
            Some(VtxFsMountAccess::ReadOnly) => {
                self.stats.denied_readonly = self.stats.denied_readonly.saturating_add(1);
                self.stats.denied_access = self.stats.denied_access.saturating_add(1);
                return VtxFsOpResult {
                    status: VFS_STATUS_EACCES,
                    value_len: 0,
                };
            }
            Some(VtxFsMountAccess::ReadWrite) => {}
        }
        let off = offset as usize;
        let Some(end) = off.checked_add(src.len()) else {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EINVAL,
                value_len: 0,
            };
        };
        if end > VTX_FS_MAX_IO_BYTES {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_ENOSPC,
                value_len: 0,
            };
        }
        for entry in &mut self.files {
            if entry.in_use && entry.path_bytes() == path {
                if entry.is_symlink {
                    self.stats.denied_symlink = self.stats.denied_symlink.saturating_add(1);
                    self.stats.denied_access = self.stats.denied_access.saturating_add(1);
                    return VtxFsOpResult {
                        status: VFS_STATUS_EACCES,
                        value_len: 0,
                    };
                }
                if off > entry.data_len {
                    entry.data[entry.data_len..off].fill(0);
                }
                entry.data[off..end].copy_from_slice(src);
                if end > entry.data_len {
                    entry.data_len = end;
                }
                self.stats.writes_ok = self.stats.writes_ok.saturating_add(1);
                self.stats.bytes_written =
                    self.stats.bytes_written.saturating_add(src.len() as u64);
                return VtxFsOpResult {
                    status: VFS_STATUS_OK,
                    value_len: src.len() as u32,
                };
            }
        }
        for entry in &mut self.files {
            if !entry.in_use {
                entry.in_use = true;
                entry.is_symlink = false;
                entry.path[..path.len()].copy_from_slice(path);
                entry.path_len = path.len();
                entry.data[..end].fill(0);
                entry.data[off..end].copy_from_slice(src);
                entry.data_len = end;
                self.stats.writes_ok = self.stats.writes_ok.saturating_add(1);
                self.stats.bytes_written =
                    self.stats.bytes_written.saturating_add(src.len() as u64);
                return VtxFsOpResult {
                    status: VFS_STATUS_OK,
                    value_len: src.len() as u32,
                };
            }
        }
        VtxFsOpResult {
            status: VFS_STATUS_ENOSPC,
            value_len: 0,
        }
    }

    /// Zero-allocation VFS `STAT`: returns file byte length in `value_len` and writes 8-byte
    /// `(size_le32, readonly_le32)` metadata into `dst` when `dst.len() >= 8`.
    pub fn stat_file(&mut self, path: &[u8], dst: &mut [u8]) -> VtxFsOpResult {
        if looks_like_traversal(path) {
            self.stats.denied_traversal = self.stats.denied_traversal.saturating_add(1);
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        if !is_clean_abs_path(path) {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EINVAL,
                value_len: 0,
            };
        }
        let Some(access) = self.resolve_mount_access(path) else {
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        };
        for entry in &self.files {
            if entry.in_use && entry.path_bytes() == path {
                if entry.is_symlink {
                    self.stats.denied_symlink = self.stats.denied_symlink.saturating_add(1);
                    self.stats.denied_access = self.stats.denied_access.saturating_add(1);
                    return VtxFsOpResult {
                        status: VFS_STATUS_EACCES,
                        value_len: 0,
                    };
                }
                let ro_flag = u32::from(access == VtxFsMountAccess::ReadOnly);
                if dst.len() >= 8 {
                    dst[0..4].copy_from_slice(&(entry.data_len as u32).to_le_bytes());
                    dst[4..8].copy_from_slice(&ro_flag.to_le_bytes());
                }
                self.stats.stats_ok = self.stats.stats_ok.saturating_add(1);
                return VtxFsOpResult {
                    status: VFS_STATUS_OK,
                    value_len: entry.data_len as u32,
                };
            }
        }
        self.stats.not_found = self.stats.not_found.saturating_add(1);
        VtxFsOpResult {
            status: VFS_STATUS_ENOENT,
            value_len: 0,
        }
    }

    /// Zero-allocation VFS `LIST`: writes newline-separated regular file paths under `dir_prefix`
    /// into `dst` (excluding symlinks and entries outside this container's mount allowlist).
    pub fn list_dir_into(&mut self, dir_prefix: &[u8], dst: &mut [u8]) -> VtxFsOpResult {
        if looks_like_traversal(dir_prefix) {
            self.stats.denied_traversal = self.stats.denied_traversal.saturating_add(1);
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        if !is_clean_abs_path(dir_prefix) {
            self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EINVAL,
                value_len: 0,
            };
        }
        if self.resolve_mount_access(dir_prefix).is_none() {
            self.stats.denied_access = self.stats.denied_access.saturating_add(1);
            return VtxFsOpResult {
                status: VFS_STATUS_EACCES,
                value_len: 0,
            };
        }
        let mut written = 0usize;
        let cap = dst.len().min(VTX_FS_MAX_IO_BYTES);
        for entry in &self.files {
            if !entry.in_use || entry.is_symlink {
                continue;
            }
            let p = entry.path_bytes();
            if p.len() > dir_prefix.len()
                && &p[..dir_prefix.len()] == dir_prefix
                && p[dir_prefix.len()] == b'/'
            {
                let need = p.len() + 1;
                if written + need <= cap {
                    dst[written..written + p.len()].copy_from_slice(p);
                    dst[written + p.len()] = b'\n';
                    written += need;
                }
            }
        }
        self.stats.lists_ok = self.stats.lists_ok.saturating_add(1);
        VtxFsOpResult {
            status: VFS_STATUS_OK,
            value_len: written as u32,
        }
    }

    fn selected_queue(&self) -> Option<&VtxVirtioFsQueue> {
        match self.queue_sel {
            VTX_FS_QUEUE_HIPRIO => Some(&self.hiprio_queue),
            VTX_FS_QUEUE_REQUEST => Some(&self.request_queue),
            _ => None,
        }
    }

    fn selected_queue_mut(&mut self) -> Option<&mut VtxVirtioFsQueue> {
        match self.queue_sel {
            VTX_FS_QUEUE_HIPRIO => Some(&mut self.hiprio_queue),
            VTX_FS_QUEUE_REQUEST => Some(&mut self.request_queue),
            _ => None,
        }
    }

    fn config_read_byte(&self, off: usize) -> u8 {
        if off < VTX_FS_TAG_LEN {
            self.mount_tag[off]
        } else if off < VTX_FS_TAG_LEN + 4 {
            1u32.to_le_bytes()[off - VTX_FS_TAG_LEN]
        } else {
            0
        }
    }

    /// Handles a guest MMIO read at `offset` (`0..0x1000`) of `width` bytes (`1`, `2`, or `4`).
    pub fn mmio_read(&self, offset: u64, width: u8) -> u32 {
        if offset >= REG_CONFIG_BASE {
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            let mut val = 0u32;
            for i in 0..n {
                val |= u32::from(self.config_read_byte(base + i)) << (i * 8);
            }
            return val;
        }
        match offset {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_FS,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => match self.device_features_sel {
                0 => 0,
                1 => (VIRTIO_F_VERSION_1 >> 32) as u32,
                _ => 0,
            },
            REG_QUEUE_NUM_MAX => {
                if self.selected_queue().is_some() {
                    VTX_FS_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => self.selected_queue().map_or(0, |q| u32::from(q.ready)),
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        }
    }

    /// Handles a guest MMIO write at `offset` (`0..0x1000`), returning any queue notify trigger
    /// and updated IOAPIC IRQ level.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VtxVirtioFsMmioEffect {
        let mut notify_queue = None;
        match offset {
            REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            REG_DRIVER_FEATURES => match self.driver_features_sel {
                0 => {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
                1 => {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
                _ => {}
            },
            REG_QUEUE_SEL => self.queue_sel = val,
            REG_QUEUE_NUM => {
                if let Some(q) = self.selected_queue_mut() {
                    q.num = val.min(VTX_FS_QUEUE_MAX);
                }
            }
            REG_QUEUE_READY => {
                if let Some(q) = self.selected_queue_mut() {
                    q.ready = (val & 1) != 0;
                    if !q.ready {
                        q.last_avail_idx = 0;
                        q.used_idx = 0;
                    }
                }
            }
            REG_QUEUE_NOTIFY => {
                if val == VTX_FS_QUEUE_HIPRIO || val == VTX_FS_QUEUE_REQUEST {
                    notify_queue = Some(val);
                }
            }
            REG_INTERRUPT_ACK => {
                self.interrupt_status &= !val;
            }
            REG_STATUS => {
                if val == 0 {
                    self.reset();
                } else {
                    self.status = val;
                }
            }
            REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
        VtxVirtioFsMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    /// Processes all available framed VFS requests on `queue_idx` (`0` or `1`) using stack-only
    /// buffers (zero heap allocations on steady-state I/O) and updates the VirtIO Used Ring.
    pub fn process_queue<R, W>(
        &mut self,
        queue_idx: u32,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioFsProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let mut out = VtxVirtioFsProcessResult {
            processed: 0,
            malformed: 0,
            irq_level: self.irq_level(),
        };
        if (self.status & VIRTIO_STATUS_DRIVER_OK) == 0 {
            return out;
        }
        let q_copy = match queue_idx {
            VTX_FS_QUEUE_HIPRIO => self.hiprio_queue,
            VTX_FS_QUEUE_REQUEST => self.request_queue,
            _ => return out,
        };
        if !q_copy.ready
            || q_copy.num == 0
            || q_copy.num > VTX_FS_QUEUE_MAX
            || !q_copy.num.is_power_of_two()
            || q_copy.desc_gpa == 0
            || q_copy.driver_gpa == 0
            || q_copy.device_gpa == 0
        {
            return out;
        }

        let mut avail_hdr = [0u8; 4];
        if !read_gpa(q_copy.driver_gpa, &mut avail_hdr) {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            out.malformed += 1;
            return out;
        }
        let avail_idx = u16::from_le_bytes([avail_hdr[2], avail_hdr[3]]);
        let mut last_avail = q_copy.last_avail_idx;
        let mut used_idx = q_copy.used_idx;
        let q_num = q_copy.num as u16;
        let pending = avail_idx.wrapping_sub(last_avail).min(q_num);

        // Stack-only scratch buffers keep steady-state VFS reads 100% heap-allocation-free.
        let mut req_buf = [0u8; VTX_FS_REQ_HDR_BYTES + VTX_FS_MAX_PATH_BYTES + VTX_FS_MAX_IO_BYTES];
        let mut resp_buf = [0u8; VTX_FS_RESP_HDR_BYTES + VTX_FS_MAX_IO_BYTES];

        for _ in 0..pending {
            let avail_slot = u64::from(last_avail % q_num);
            last_avail = last_avail.wrapping_add(1);
            let mut head_bytes = [0u8; 2];
            if !read_gpa(q_copy.driver_gpa + 4 + avail_slot * 2, &mut head_bytes) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            let head = u16::from_le_bytes(head_bytes);
            if head >= q_num {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let mut cur = head;
            let mut visited_mask = 0u64;
            let mut steps = 0usize;
            let mut req_len = 0usize;
            let mut seen_write_desc = false;
            let mut write_descs = [(0u64, 0u32); VTX_FS_MAX_CHAIN_DESCS];
            let mut write_desc_count = 0usize;
            let mut chain_ok = true;

            loop {
                if steps >= VTX_FS_MAX_CHAIN_DESCS || cur >= q_num {
                    chain_ok = false;
                    break;
                }
                let bit = 1u64 << cur;
                if (visited_mask & bit) != 0 {
                    chain_ok = false;
                    break;
                }
                visited_mask |= bit;
                steps += 1;

                let mut raw_desc = [0u8; 16];
                if !read_gpa(q_copy.desc_gpa + u64::from(cur) * 16, &mut raw_desc) {
                    chain_ok = false;
                    break;
                }
                let addr = u64::from_le_bytes(raw_desc[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(raw_desc[8..12].try_into().unwrap());
                let flags = u16::from_le_bytes(raw_desc[12..14].try_into().unwrap());
                let next = u16::from_le_bytes(raw_desc[14..16].try_into().unwrap());

                if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || addr == 0 || len == 0 {
                    chain_ok = false;
                    break;
                }
                if (flags & VIRTQ_DESC_F_WRITE) != 0 {
                    seen_write_desc = true;
                    if write_desc_count >= VTX_FS_MAX_CHAIN_DESCS {
                        chain_ok = false;
                        break;
                    }
                    write_descs[write_desc_count] = (addr, len);
                    write_desc_count += 1;
                } else {
                    if seen_write_desc {
                        // VirtIO spec requires all readable descriptors before writable ones.
                        chain_ok = false;
                        break;
                    }
                    let dlen = len as usize;
                    if req_len.saturating_add(dlen) > req_buf.len() {
                        chain_ok = false;
                        break;
                    }
                    if !read_gpa(addr, &mut req_buf[req_len..req_len + dlen]) {
                        chain_ok = false;
                        break;
                    }
                    req_len += dlen;
                }

                if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                    break;
                }
                cur = next;
            }

            if !chain_ok || req_len < VTX_FS_REQ_HDR_BYTES || write_desc_count == 0 {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let op = u32::from_le_bytes(req_buf[0..4].try_into().unwrap());
            let offset = u32::from_le_bytes(req_buf[4..8].try_into().unwrap());
            let path_len = u32::from_le_bytes(req_buf[8..12].try_into().unwrap()) as usize;
            let data_len = u32::from_le_bytes(req_buf[12..16].try_into().unwrap()) as usize;

            let resp_total = if path_len > VTX_FS_MAX_PATH_BYTES
                || VTX_FS_REQ_HDR_BYTES.saturating_add(path_len) > req_len
            {
                self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
                resp_buf[0..4].copy_from_slice(&VFS_STATUS_EINVAL.to_le_bytes());
                resp_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
                VTX_FS_RESP_HDR_BYTES
            } else {
                let path = &req_buf[VTX_FS_REQ_HDR_BYTES..VTX_FS_REQ_HDR_BYTES + path_len];
                match op {
                    VFS_OP_READ => {
                        let max_rd = data_len.min(VTX_FS_MAX_IO_BYTES);
                        let res = self.read_file_into(
                            path,
                            offset,
                            &mut resp_buf[VTX_FS_RESP_HDR_BYTES..VTX_FS_RESP_HDR_BYTES + max_rd],
                        );
                        resp_buf[0..4].copy_from_slice(&res.status.to_le_bytes());
                        resp_buf[4..8].copy_from_slice(&res.value_len.to_le_bytes());
                        VTX_FS_RESP_HDR_BYTES + (res.value_len as usize)
                    }
                    VFS_OP_WRITE => {
                        let payload_off = VTX_FS_REQ_HDR_BYTES + path_len;
                        if data_len > VTX_FS_MAX_IO_BYTES
                            || payload_off.saturating_add(data_len) > req_len
                        {
                            self.stats.invalid_requests =
                                self.stats.invalid_requests.saturating_add(1);
                            resp_buf[0..4].copy_from_slice(&VFS_STATUS_EINVAL.to_le_bytes());
                            resp_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
                            VTX_FS_RESP_HDR_BYTES
                        } else {
                            let payload = &req_buf[payload_off..payload_off + data_len];
                            let res = self.write_file(path, offset, payload);
                            resp_buf[0..4].copy_from_slice(&res.status.to_le_bytes());
                            resp_buf[4..8].copy_from_slice(&res.value_len.to_le_bytes());
                            VTX_FS_RESP_HDR_BYTES
                        }
                    }
                    VFS_OP_STAT => {
                        let res = self.stat_file(
                            path,
                            &mut resp_buf[VTX_FS_RESP_HDR_BYTES..VTX_FS_RESP_HDR_BYTES + 8],
                        );
                        resp_buf[0..4].copy_from_slice(&res.status.to_le_bytes());
                        resp_buf[4..8].copy_from_slice(&res.value_len.to_le_bytes());
                        if res.status == VFS_STATUS_OK {
                            VTX_FS_RESP_HDR_BYTES + 8
                        } else {
                            VTX_FS_RESP_HDR_BYTES
                        }
                    }
                    VFS_OP_LIST => {
                        let max_rd = data_len.min(VTX_FS_MAX_IO_BYTES);
                        let res = self.list_dir_into(
                            path,
                            &mut resp_buf[VTX_FS_RESP_HDR_BYTES..VTX_FS_RESP_HDR_BYTES + max_rd],
                        );
                        resp_buf[0..4].copy_from_slice(&res.status.to_le_bytes());
                        resp_buf[4..8].copy_from_slice(&res.value_len.to_le_bytes());
                        VTX_FS_RESP_HDR_BYTES + (res.value_len as usize)
                    }
                    _ => {
                        self.stats.invalid_requests = self.stats.invalid_requests.saturating_add(1);
                        resp_buf[0..4].copy_from_slice(&VFS_STATUS_EINVAL.to_le_bytes());
                        resp_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
                        VTX_FS_RESP_HDR_BYTES
                    }
                }
            };

            let mut written_total = 0usize;
            let mut write_ok = true;
            for &(w_addr, w_len) in &write_descs[..write_desc_count] {
                if written_total >= resp_total {
                    break;
                }
                let take = (resp_total - written_total).min(w_len as usize);
                if !write_gpa(w_addr, &resp_buf[written_total..written_total + take]) {
                    write_ok = false;
                    break;
                }
                written_total += take;
            }
            if !write_ok || written_total < VTX_FS_RESP_HDR_BYTES {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let used_slot = u64::from(used_idx % q_num);
            let mut used_elem = [0u8; 8];
            used_elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
            used_elem[4..8].copy_from_slice(&(written_total as u32).to_le_bytes());
            if !write_gpa(q_copy.device_gpa + 4 + used_slot * 8, &used_elem) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            used_idx = used_idx.wrapping_add(1);
            if !write_gpa(q_copy.device_gpa + 2, &used_idx.to_le_bytes()) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            self.interrupt_status |= 1;
            out.processed += 1;
        }

        let target_q = match queue_idx {
            VTX_FS_QUEUE_HIPRIO => &mut self.hiprio_queue,
            VTX_FS_QUEUE_REQUEST => &mut self.request_queue,
            _ => unreachable!(),
        };
        target_q.last_avail_idx = last_avail;
        target_q.used_idx = used_idx;
        out.irq_level = self.irq_level();
        out
    }

    /// Captures a complete serializable [`VtxVirtioFsSnapshot`] (`CRNVTXF1`).
    pub fn capture_snapshot(&self) -> VtxVirtioFsSnapshot {
        let mut mounts = Vec::with_capacity(self.mount_count);
        for rule in self.mounts[..self.mount_count].iter().flatten() {
            mounts.push((rule.prefix_bytes().to_vec(), rule.access));
        }
        let mut files = Vec::new();
        for entry in &self.files {
            if entry.in_use {
                files.push(VtxFsSnapshotFile {
                    path: entry.path_bytes().to_vec(),
                    data: entry.data_bytes().to_vec(),
                    is_symlink: entry.is_symlink,
                });
            }
        }
        VtxVirtioFsSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            mount_tag: self.mount_tag,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            hiprio_queue: self.hiprio_queue,
            request_queue: self.request_queue,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            mounts,
            files,
            stats: self.stats,
        }
    }

    /// Restores full transport, mount allowlist, and file state from a decoded snapshot.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioFsSnapshot,
    ) -> Result<(), VtxVirtioFsSnapshotError> {
        if snap.mounts.len() > VTX_FS_MAX_MOUNTS || snap.files.len() > VTX_FS_MAX_FILES {
            return Err(VtxVirtioFsSnapshotError::InvalidPayload);
        }
        let mut new_mounts = [None; VTX_FS_MAX_MOUNTS];
        for (idx, (prefix, access)) in snap.mounts.iter().enumerate() {
            let s = core::str::from_utf8(prefix)
                .map_err(|_| VtxVirtioFsSnapshotError::InvalidPayload)?;
            let rule =
                VtxFsMountRule::new(s, *access).ok_or(VtxVirtioFsSnapshotError::InvalidPayload)?;
            new_mounts[idx] = Some(rule);
        }
        let mut new_files = [VtxFsFileEntry::EMPTY; VTX_FS_MAX_FILES];
        for (idx, f) in snap.files.iter().enumerate() {
            if !is_clean_abs_path(&f.path) || f.data.len() > VTX_FS_MAX_IO_BYTES {
                return Err(VtxVirtioFsSnapshotError::InvalidPayload);
            }
            new_files[idx].in_use = true;
            new_files[idx].is_symlink = f.is_symlink;
            new_files[idx].path[..f.path.len()].copy_from_slice(&f.path);
            new_files[idx].path_len = f.path.len();
            new_files[idx].data[..f.data.len()].copy_from_slice(&f.data);
            new_files[idx].data_len = f.data.len();
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.mount_tag = snap.mount_tag;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.hiprio_queue = snap.hiprio_queue;
        self.request_queue = snap.request_queue;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.mounts = new_mounts;
        self.mount_count = snap.mounts.len();
        self.files = new_files;
        self.stats = snap.stats;
        Ok(())
    }
}

/// Errors decoding or restoring a [`VtxVirtioFsSnapshot`] (`CRNVTXF1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioFsSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidPayload,
}

/// File entry carried inside a [`VtxVirtioFsSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxFsSnapshotFile {
    pub path: Vec<u8>,
    pub data: Vec<u8>,
    pub is_symlink: bool,
}

/// CRC32-authenticated snapshot of a [`VtxVirtioFs`] instance (`CRNVTXF1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioFsSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub mount_tag: [u8; VTX_FS_TAG_LEN],
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub hiprio_queue: VtxVirtioFsQueue,
    pub request_queue: VtxVirtioFsQueue,
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub mounts: Vec<(Vec<u8>, VtxFsMountAccess)>,
    pub files: Vec<VtxFsSnapshotFile>,
    pub stats: VtxVirtioFsStats,
}

fn push_fs_queue(out: &mut Vec<u8>, q: &VtxVirtioFsQueue) {
    out.extend_from_slice(&q.num.to_le_bytes());
    out.push(u8::from(q.ready));
    out.extend_from_slice(&q.desc_gpa.to_le_bytes());
    out.extend_from_slice(&q.driver_gpa.to_le_bytes());
    out.extend_from_slice(&q.device_gpa.to_le_bytes());
    out.extend_from_slice(&q.last_avail_idx.to_le_bytes());
    out.extend_from_slice(&q.used_idx.to_le_bytes());
}

fn take_bytes<'a>(slice: &mut &'a [u8], n: usize) -> Result<&'a [u8], VtxVirtioFsSnapshotError> {
    if slice.len() < n {
        return Err(VtxVirtioFsSnapshotError::TooShort);
    }
    let (head, rest) = slice.split_at(n);
    *slice = rest;
    Ok(head)
}

fn take_u8(s: &mut &[u8]) -> Result<u8, VtxVirtioFsSnapshotError> {
    Ok(take_bytes(s, 1)?[0])
}

fn take_u16(s: &mut &[u8]) -> Result<u16, VtxVirtioFsSnapshotError> {
    Ok(u16::from_le_bytes(take_bytes(s, 2)?.try_into().unwrap()))
}

fn take_u32(s: &mut &[u8]) -> Result<u32, VtxVirtioFsSnapshotError> {
    Ok(u32::from_le_bytes(take_bytes(s, 4)?.try_into().unwrap()))
}

fn take_u64(s: &mut &[u8]) -> Result<u64, VtxVirtioFsSnapshotError> {
    Ok(u64::from_le_bytes(take_bytes(s, 8)?.try_into().unwrap()))
}

fn read_fs_queue(s: &mut &[u8]) -> Result<VtxVirtioFsQueue, VtxVirtioFsSnapshotError> {
    let num = take_u32(s)?;
    let ready = match take_u8(s)? {
        0 => false,
        1 => true,
        _ => return Err(VtxVirtioFsSnapshotError::InvalidPayload),
    };
    let desc_gpa = take_u64(s)?;
    let driver_gpa = take_u64(s)?;
    let device_gpa = take_u64(s)?;
    let last_avail_idx = take_u16(s)?;
    let used_idx = take_u16(s)?;
    Ok(VtxVirtioFsQueue {
        num,
        ready,
        desc_gpa,
        driver_gpa,
        device_gpa,
        last_avail_idx,
        used_idx,
    })
}

impl VtxVirtioFsSnapshot {
    /// Serializes this snapshot into the CRC32-authenticated `CRNVTXF1` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(&VTX_FS_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_FS_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.mmio_base.to_le_bytes());
        out.push(self.gsi);
        out.extend_from_slice(&self.mount_tag);
        out.extend_from_slice(&self.device_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features.to_le_bytes());
        out.extend_from_slice(&self.queue_sel.to_le_bytes());
        push_fs_queue(&mut out, &self.hiprio_queue);
        push_fs_queue(&mut out, &self.request_queue);
        out.extend_from_slice(&self.interrupt_status.to_le_bytes());
        out.extend_from_slice(&self.status.to_le_bytes());
        out.extend_from_slice(&self.config_generation.to_le_bytes());

        out.extend_from_slice(&(self.mounts.len() as u32).to_le_bytes());
        for (prefix, access) in &self.mounts {
            out.extend_from_slice(&(prefix.len() as u32).to_le_bytes());
            out.push(*access as u8);
            out.extend_from_slice(prefix);
        }

        out.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        for f in &self.files {
            out.push(u8::from(f.is_symlink));
            out.extend_from_slice(&(f.path.len() as u32).to_le_bytes());
            out.extend_from_slice(&(f.data.len() as u32).to_le_bytes());
            out.extend_from_slice(&f.path);
            out.extend_from_slice(&f.data);
        }

        out.extend_from_slice(&self.stats.reads_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.writes_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.stats_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.lists_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.bytes_read.to_le_bytes());
        out.extend_from_slice(&self.stats.bytes_written.to_le_bytes());
        out.extend_from_slice(&self.stats.denied_access.to_le_bytes());
        out.extend_from_slice(&self.stats.denied_traversal.to_le_bytes());
        out.extend_from_slice(&self.stats.denied_readonly.to_le_bytes());
        out.extend_from_slice(&self.stats.denied_symlink.to_le_bytes());
        out.extend_from_slice(&self.stats.not_found.to_le_bytes());
        out.extend_from_slice(&self.stats.invalid_requests.to_le_bytes());
        out.extend_from_slice(&self.stats.malformed_chains.to_le_bytes());

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a CRC32-authenticated `CRNVTXF1` snapshot blob.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioFsSnapshotError> {
        if bytes.len() < 16 {
            return Err(VtxVirtioFsSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_FS_SNAPSHOT_MAGIC {
            return Err(VtxVirtioFsSnapshotError::BadMagic);
        }
        let crc_off = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[crc_off..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..crc_off]);
        if expected != actual {
            return Err(VtxVirtioFsSnapshotError::CrcMismatch { expected, actual });
        }
        let mut s = &bytes[8..crc_off];
        let version = take_u32(&mut s)?;
        if version != VTX_FS_SNAPSHOT_VERSION {
            return Err(VtxVirtioFsSnapshotError::UnsupportedVersion(version));
        }
        let mmio_base = take_u64(&mut s)?;
        let gsi = take_u8(&mut s)?;
        let mount_tag: [u8; VTX_FS_TAG_LEN] =
            take_bytes(&mut s, VTX_FS_TAG_LEN)?.try_into().unwrap();
        let device_features_sel = take_u32(&mut s)?;
        let driver_features_sel = take_u32(&mut s)?;
        let driver_features = take_u64(&mut s)?;
        let queue_sel = take_u32(&mut s)?;
        let hiprio_queue = read_fs_queue(&mut s)?;
        let request_queue = read_fs_queue(&mut s)?;
        let interrupt_status = take_u32(&mut s)?;
        let status = take_u32(&mut s)?;
        let config_generation = take_u32(&mut s)?;

        let mount_count = take_u32(&mut s)? as usize;
        if mount_count > VTX_FS_MAX_MOUNTS {
            return Err(VtxVirtioFsSnapshotError::InvalidPayload);
        }
        let mut mounts = Vec::with_capacity(mount_count);
        for _ in 0..mount_count {
            let plen = take_u32(&mut s)? as usize;
            if plen > VTX_FS_MAX_PREFIX_BYTES {
                return Err(VtxVirtioFsSnapshotError::InvalidPayload);
            }
            let access = VtxFsMountAccess::from_u8(take_u8(&mut s)?)
                .ok_or(VtxVirtioFsSnapshotError::InvalidPayload)?;
            let prefix = take_bytes(&mut s, plen)?.to_vec();
            mounts.push((prefix, access));
        }

        let file_count = take_u32(&mut s)? as usize;
        if file_count > VTX_FS_MAX_FILES {
            return Err(VtxVirtioFsSnapshotError::InvalidPayload);
        }
        let mut files = Vec::with_capacity(file_count);
        for _ in 0..file_count {
            let is_symlink = match take_u8(&mut s)? {
                0 => false,
                1 => true,
                _ => return Err(VtxVirtioFsSnapshotError::InvalidPayload),
            };
            let plen = take_u32(&mut s)? as usize;
            let dlen = take_u32(&mut s)? as usize;
            if plen > VTX_FS_MAX_PATH_BYTES || dlen > VTX_FS_MAX_IO_BYTES {
                return Err(VtxVirtioFsSnapshotError::InvalidPayload);
            }
            let path = take_bytes(&mut s, plen)?.to_vec();
            let data = take_bytes(&mut s, dlen)?.to_vec();
            files.push(VtxFsSnapshotFile {
                path,
                data,
                is_symlink,
            });
        }

        let stats = VtxVirtioFsStats {
            reads_ok: take_u64(&mut s)?,
            writes_ok: take_u64(&mut s)?,
            stats_ok: take_u64(&mut s)?,
            lists_ok: take_u64(&mut s)?,
            bytes_read: take_u64(&mut s)?,
            bytes_written: take_u64(&mut s)?,
            denied_access: take_u64(&mut s)?,
            denied_traversal: take_u64(&mut s)?,
            denied_readonly: take_u64(&mut s)?,
            denied_symlink: take_u64(&mut s)?,
            not_found: take_u64(&mut s)?,
            invalid_requests: take_u64(&mut s)?,
            malformed_chains: take_u64(&mut s)?,
        };
        if !s.is_empty() {
            return Err(VtxVirtioFsSnapshotError::InvalidPayload);
        }

        Ok(Self {
            mmio_base,
            gsi,
            mount_tag,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            hiprio_queue,
            request_queue,
            interrupt_status,
            status,
            config_generation,
            mounts,
            files,
            stats,
        })
    }
}

// ============================================================================
// Multi-Container CoW Pool & Cross-Container Isolated NAT Router
// ============================================================================

/// Strongly-typed container slot identifier inside [`VtxContainerPool`] (`0..VTX_POOL_MAX_SLOTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerSlotId(pub u8);

/// Per-container network identity lease assigned by [`VtxContainerPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxNatLease {
    pub slot: ContainerSlotId,
    pub mac: [u8; 6],
    pub ipv4: [u8; 4],
    pub nat_port_base: u16,
}

impl VtxNatLease {
    /// Deterministically derives an isolated MAC, IPv4 (`10.0.2.<16+slot>`), and NAT port range.
    pub const fn for_slot(slot: ContainerSlotId) -> Self {
        let s = slot.0;
        Self {
            slot,
            mac: [0x52, 0x54, 0x00, 0xC4, 0xA1, s],
            ipv4: [10, 0, 2, VTX_POOL_BASE_IP_LAST_OCTET + s],
            nat_port_base: 4100 + (s as u16) * 16,
        }
    }
}

/// Telemetry counters for [`VtxPoolNatRouter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPoolNatStats {
    pub tx_routed: u64,
    pub rx_delivered: u64,
    pub spoof_drops: u64,
    pub lateral_drops: u64,
    pub malformed_drops: u64,
}

fn ipv4_header_checksum(hdr: &[u8; 20]) -> u16 {
    let mut sum = 0u32;
    for chunk in hdr.as_chunks::<2>().0 {
        sum += u32::from(u16::from_be_bytes(*chunk));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// Builds a 50-byte Ethernet + IPv4 + UDP request frame originating from `lease` to the pool
/// gateway (`10.0.2.2:4001`) carrying an 8-byte payload.
pub fn build_pool_udp_request_frame(lease: VtxNatLease, payload: [u8; 8]) -> [u8; 50] {
    let mut frame = build_container_udp_request_frame();
    frame[0..6].copy_from_slice(&VTX_POOL_GATEWAY_MAC);
    frame[6..12].copy_from_slice(&lease.mac);
    frame[26..30].copy_from_slice(&lease.ipv4);
    frame[30..34].copy_from_slice(&VTX_POOL_GATEWAY_IP);
    frame[24..26].copy_from_slice(&0u16.to_be_bytes());
    let hdr: [u8; 20] = frame[14..34].try_into().unwrap();
    frame[24..26].copy_from_slice(&ipv4_header_checksum(&hdr).to_be_bytes());
    frame[34..36].copy_from_slice(&lease.nat_port_base.to_be_bytes());
    frame[36..38].copy_from_slice(&VTX_POOL_NAT_DST_PORT.to_be_bytes());
    frame[40..42].copy_from_slice(&0u16.to_be_bytes());
    frame[42..50].copy_from_slice(&payload);
    frame
}

/// Cross-container isolated NAT router enforcing per-slot IPv4/MAC binding, zero lateral
/// container-to-container traffic, and exclusive per-slot reply queues.
#[derive(Clone, Debug, Default)]
pub struct VtxPoolNatRouter {
    leases: [Option<VtxNatLease>; VTX_POOL_MAX_SLOTS],
    rx_mailboxes: [Option<Vec<u8>>; VTX_POOL_MAX_SLOTS],
    stats: VtxPoolNatStats,
}

impl VtxPoolNatRouter {
    /// Creates an empty isolated NAT router.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a slot's NAT lease when a container is spawned.
    pub fn register_slot(&mut self, lease: VtxNatLease) -> bool {
        let idx = usize::from(lease.slot.0);
        if idx >= VTX_POOL_MAX_SLOTS {
            return false;
        }
        self.leases[idx] = Some(lease);
        self.rx_mailboxes[idx] = None;
        true
    }

    /// Removes a slot's NAT lease and flushes its pending RX mailbox on container teardown.
    pub fn unregister_slot(&mut self, slot: ContainerSlotId) {
        let idx = usize::from(slot.0);
        if idx < VTX_POOL_MAX_SLOTS {
            self.leases[idx] = None;
            self.rx_mailboxes[idx] = None;
        }
    }

    /// Returns accumulated routing and isolation drop counters.
    pub const fn stats(&self) -> VtxPoolNatStats {
        self.stats
    }

    /// Submits an outbound Ethernet + IPv4 + UDP frame from `slot`:
    /// - Drops frames whose source MAC/IPv4 does not match `slot`'s lease (`spoof_drops`).
    /// - Drops lateral frames addressed to any other container's IPv4 (`lateral_drops`).
    /// - Routes valid gateway UDP frames and enqueues the tagged reply ONLY to `slot`'s mailbox.
    pub fn submit_tx(&mut self, slot: ContainerSlotId, eth_frame: &[u8]) -> bool {
        let idx = usize::from(slot.0);
        let Some(lease) = self.leases.get(idx).and_then(|l| *l) else {
            self.stats.malformed_drops = self.stats.malformed_drops.saturating_add(1);
            return false;
        };
        if eth_frame.len() < 42 || eth_frame[12..14] != [0x08, 0x00] {
            self.stats.malformed_drops = self.stats.malformed_drops.saturating_add(1);
            return false;
        }
        if eth_frame[14] != 0x45 || eth_frame[23] != 17 {
            self.stats.malformed_drops = self.stats.malformed_drops.saturating_add(1);
            return false;
        }
        let ip_hdr: [u8; 20] = eth_frame[14..34].try_into().unwrap();
        if ipv4_header_checksum(&ip_hdr) != 0 {
            self.stats.malformed_drops = self.stats.malformed_drops.saturating_add(1);
            return false;
        }
        let src_mac = &eth_frame[6..12];
        let src_ip = &eth_frame[26..30];
        let dst_ip = &eth_frame[30..34];
        if src_mac != lease.mac || src_ip != lease.ipv4 {
            self.stats.spoof_drops = self.stats.spoof_drops.saturating_add(1);
            return false;
        }
        if dst_ip != VTX_POOL_GATEWAY_IP {
            // Any non-gateway destination (especially sibling containers) is dropped fail-closed.
            self.stats.lateral_drops = self.stats.lateral_drops.saturating_add(1);
            return false;
        }

        let udp_len = u16::from_be_bytes([eth_frame[38], eth_frame[39]]) as usize;
        if udp_len < 8 || 34 + udp_len > eth_frame.len() {
            self.stats.malformed_drops = self.stats.malformed_drops.saturating_add(1);
            return false;
        }
        let payload = &eth_frame[42..34 + udp_len];
        let mut reply_payload = [0u8; 8];
        if payload.len() >= 6 && &payload[0..5] == b"FROM_" {
            reply_payload[0..4].copy_from_slice(b"ACK_");
            reply_payload[4] = payload[5];
        } else {
            reply_payload[0..4].copy_from_slice(b"ACK_");
            reply_payload[4] = b'0' + slot.0;
        }

        let mut reply = Vec::with_capacity(50);
        reply.extend_from_slice(&lease.mac);
        reply.extend_from_slice(&VTX_POOL_GATEWAY_MAC);
        reply.extend_from_slice(&[0x08, 0x00]);
        let mut hdr = [0u8; 20];
        hdr[0] = 0x45;
        hdr[2..4].copy_from_slice(&36u16.to_be_bytes());
        hdr[8] = 64;
        hdr[9] = 17;
        hdr[12..16].copy_from_slice(&VTX_POOL_GATEWAY_IP);
        hdr[16..20].copy_from_slice(&lease.ipv4);
        let csum = ipv4_header_checksum(&hdr);
        hdr[10..12].copy_from_slice(&csum.to_be_bytes());
        reply.extend_from_slice(&hdr);
        // Swap UDP ports: src = dst_port, dst = src_port.
        reply.extend_from_slice(&eth_frame[36..38]);
        reply.extend_from_slice(&eth_frame[34..36]);
        reply.extend_from_slice(&16u16.to_be_bytes());
        reply.extend_from_slice(&0u16.to_be_bytes());
        reply.extend_from_slice(&reply_payload);

        self.rx_mailboxes[idx] = Some(reply);
        self.stats.tx_routed = self.stats.tx_routed.saturating_add(1);
        true
    }

    /// Pops the staged inbound NAT reply frame exclusively belonging to `slot`.
    pub fn take_rx(&mut self, slot: ContainerSlotId) -> Option<Vec<u8>> {
        let idx = usize::from(slot.0);
        let frame = self.rx_mailboxes.get_mut(idx)?.take()?;
        self.stats.rx_delivered = self.stats.rx_delivered.saturating_add(1);
        Some(frame)
    }
}

/// One isolated container instance managed inside [`VtxContainerPool`].
pub struct VtxContainerSlot {
    pub id: ContainerSlotId,
    pub vpid: u16,
    pub lease: VtxNatLease,
    pub session: VtxContainerSession,
    pub fs: VtxVirtioFs,
    pub quanta_run: u32,
    pub completed: bool,
}

/// Multi-container CoW pool managing concurrent isolated container slots, round-robin quantum
/// scheduling, per-container `VtxVirtioFs` mount scopes, and isolated NAT routing.
pub struct VtxContainerPool {
    slots: [Option<VtxContainerSlot>; VTX_POOL_MAX_SLOTS],
    nat: VtxPoolNatRouter,
    rr_cursor: usize,
    total_spawned: u32,
    total_destroyed: u32,
}

impl VtxContainerPool {
    /// Creates an empty multi-container pool.
    pub fn new() -> Self {
        Self {
            slots: [const { None }; VTX_POOL_MAX_SLOTS],
            nat: VtxPoolNatRouter::new(),
            rr_cursor: 0,
            total_spawned: 0,
            total_destroyed: 0,
        }
    }

    /// Spawns a new isolated container slot with a distinct `vpid`, NAT lease, device session,
    /// and empty host-VFS bridge ready for mount-scope configuration.
    pub fn spawn_slot(&mut self, vpid: u16, tsc_hz: u64) -> Option<ContainerSlotId> {
        for idx in 0..VTX_POOL_MAX_SLOTS {
            if self.slots[idx].is_none() {
                let id = ContainerSlotId(idx as u8);
                let lease = VtxNatLease::for_slot(id);
                let mut session = VtxContainerSession::new(tsc_hz);
                session.net = crate::vtx_net_fb::VtxVirtioNet::new(
                    crate::vtx_net_fb::VTX_NET_MMIO_GPA,
                    crate::vtx_net_fb::VTX_NET_GSI,
                    lease.mac,
                );
                let fs = VtxVirtioFs::new(VTX_FS_MMIO_GPA, VTX_FS_GSI, VTX_FS_DEFAULT_TAG);
                self.nat.register_slot(lease);
                self.slots[idx] = Some(VtxContainerSlot {
                    id,
                    vpid,
                    lease,
                    session,
                    fs,
                    quanta_run: 0,
                    completed: false,
                });
                self.total_spawned = self.total_spawned.saturating_add(1);
                return Some(id);
            }
        }
        None
    }

    /// Returns an immutable reference to container slot `id`.
    pub fn slot(&self, id: ContainerSlotId) -> Option<&VtxContainerSlot> {
        self.slots.get(usize::from(id.0))?.as_ref()
    }

    /// Returns a mutable reference to container slot `id`.
    pub fn slot_mut(&mut self, id: ContainerSlotId) -> Option<&mut VtxContainerSlot> {
        self.slots.get_mut(usize::from(id.0))?.as_mut()
    }

    /// Returns a reference to the pool's cross-container isolated NAT router.
    pub const fn nat(&self) -> &VtxPoolNatRouter {
        &self.nat
    }

    /// Returns a mutable reference to the pool's cross-container isolated NAT router.
    pub fn nat_mut(&mut self) -> &mut VtxPoolNatRouter {
        &mut self.nat
    }

    /// Selects the next runnable (active, non-completed) container slot in strict round-robin
    /// order and increments its `quanta_run` counter.
    pub fn next_runnable_slot(&mut self) -> Option<ContainerSlotId> {
        for step in 0..VTX_POOL_MAX_SLOTS {
            let idx = (self.rr_cursor + step) % VTX_POOL_MAX_SLOTS;
            if let Some(slot) = &mut self.slots[idx]
                && !slot.completed
            {
                slot.quanta_run = slot.quanta_run.saturating_add(1);
                self.rr_cursor = (idx + 1) % VTX_POOL_MAX_SLOTS;
                return Some(slot.id);
            }
        }
        None
    }

    /// Marks container slot `id` as completed so it is no longer scheduled.
    pub fn mark_completed(&mut self, id: ContainerSlotId) {
        if let Some(slot) = self.slot_mut(id) {
            slot.completed = true;
        }
    }

    /// Destroys container slot `id`, clearing its NAT lease and device/VFS state without
    /// disturbing any sibling slots.
    pub fn destroy_slot(&mut self, id: ContainerSlotId) -> bool {
        let idx = usize::from(id.0);
        if idx >= VTX_POOL_MAX_SLOTS || self.slots[idx].is_none() {
            return false;
        }
        self.slots[idx] = None;
        self.nat.unregister_slot(id);
        self.total_destroyed = self.total_destroyed.saturating_add(1);
        true
    }

    /// Returns the number of currently live container slots.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Returns `(total_spawned, total_destroyed)` lifetime slot counts.
    pub const fn lifecycle_counts(&self) -> (u32, u32) {
        (self.total_spawned, self.total_destroyed)
    }
}

impl Default for VtxContainerPool {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Ring-3 Linux 6.18.65 Dual-Container Concurrent Pool Probe (`/init` ELF + CPIO)
// ============================================================================

/// Ring-3 pool `VMCALL`: checkpoint base Linux Zygote (`rdi = rw_base_va`).
pub const VTX_POOL_VMCALL_CHECKPOINT: u64 = 0xC4A0_0300;
/// Ring-3 pool `VMCALL`: read host VFS file (`rdi = path_va`, `rsi = path_len`, `rdx = dst_va`).
/// Returns `((status as u64) << 32) | (bytes_read as u64)` in `rax`.
pub const VTX_POOL_VMCALL_FS_READ: u64 = 0xC4A0_0301;
/// Ring-3 pool `VMCALL`: submit isolated UDP packet (`rdi = frame_va`, `rsi = frame_len`).
pub const VTX_POOL_VMCALL_UDP_SEND: u64 = 0xC4A0_0302;
/// Ring-3 pool `VMCALL`: receive isolated UDP reply (`rdi = dst_va`, `rsi = dst_cap`).
pub const VTX_POOL_VMCALL_UDP_RECV: u64 = 0xC4A0_0303;
/// Ring-3 pool `VMCALL`: present slot framebuffer (`rdi = fb_va`, `rsi = h<<16|w`, `rdx = stride`).
pub const VTX_POOL_VMCALL_FB_PRESENT: u64 = 0xC4A0_0304;
/// Ring-3 pool `VMCALL`: voluntary quantum yield to test round-robin dual-VMCS interleaving.
pub const VTX_POOL_VMCALL_YIELD: u64 = 0xC4A0_0305;
/// Ring-3 pool `VMCALL`: finish container (`rdi = secret_word`, `rsi = udp_ack_word`, `rdx = (fb_crc32<<32)|deny_packed`).
pub const VTX_POOL_VMCALL_DONE: u64 = 0xC4A0_0306;

/// Virtual address of the Ring-3 RW scratch page (`0x0040_1000`).
pub const VTX_POOL_RW_BASE_VA: u64 = 0x0040_1000;
/// Virtual address of the Ring-3 `64x32` RGBA8888 framebuffer (`0x0040_2000..0x0040_4000`).
pub const VTX_POOL_FB_VA: u64 = 0x0040_2000;
/// Immutable base RAM sentinel written before Zygote checkpoint (`"POOL"` = `0x504F_4F4C`).
pub const VTX_POOL_BASE_SENTINEL: u64 = 0x504F_4F4C;

/// Secret file payload served exclusively to Container A under `/slot_a/secret.txt`.
pub const VTX_POOL_SECRET_A: [u8; 8] = *b"SECRET_A";
/// Secret file payload served exclusively to Container B under `/slot_b/secret.txt`.
pub const VTX_POOL_SECRET_B: [u8; 8] = *b"SECRET_B";
/// UDP request payload sent by Container A (`"FROM_A\0\0"`).
pub const VTX_POOL_UDP_REQ_A: [u8; 8] = *b"FROM_A\0\0";
/// UDP request payload sent by Container B (`"FROM_B\0\0"`).
pub const VTX_POOL_UDP_REQ_B: [u8; 8] = *b"FROM_B\0\0";
/// Expected UDP reply payload delivered exclusively to Container A (`"ACK_A\0\0\0"`).
pub const VTX_POOL_UDP_ACK_A: [u8; 8] = *b"ACK_A\0\0\0";
/// Expected UDP reply payload delivered exclusively to Container B (`"ACK_B\0\0\0"`).
pub const VTX_POOL_UDP_ACK_B: [u8; 8] = *b"ACK_B\0\0\0";

/// Distinct RGBA8888 pixel XOR mask rendered by Container A.
pub const VTX_POOL_FB_XOR_A: u32 = 0x0011_2233;
/// Distinct RGBA8888 pixel XOR mask rendered by Container B.
pub const VTX_POOL_FB_XOR_B: u32 = 0x0055_6677;

/// Serial banner emitted by base Linux `/init` before Zygote checkpoint.
pub const VTX_POOL_BASE_BANNER: &str = "CRANOS_VTX_POOL_BASE_READY\n";
/// Serial banner emitted by Container B after Container A has already been destroyed.
pub const VTX_POOL_DUAL_OK_BANNER: &str = "CRANOS_VTX_POOL_DUAL_OK\n";

/// Computes the expected `(crc32, nonzero_pixels)` for a pool container rendering the deterministic
/// `64x32` RGBA8888 surface XORed with `xor_mask`.
pub fn expected_pool_fb_crc32(xor_mask: u32) -> (u32, u32) {
    let mut buf =
        Vec::with_capacity((VTX_FB_PROBE_STRIDE as usize) * (VTX_FB_PROBE_HEIGHT as usize));
    let mut nonzero = 0u32;
    for y in 0..VTX_FB_PROBE_HEIGHT {
        for x in 0..VTX_FB_PROBE_WIDTH {
            let base = 0xFF00_0000 | ((x ^ y) << 16) | (y << 11) | (x << 2);
            let px = base ^ xor_mask;
            if px != 0 {
                nonzero += 1;
            }
            buf.extend_from_slice(&px.to_le_bytes());
        }
    }
    (crc32_ieee(&buf), nonzero)
}

/// Builds the static 64-bit Ring-3 Linux `/init` ELF exercised by `POST /vm/vtx_pool_probe`.
///
/// Cold-boots once to `VTX_POOL_VMCALL_CHECKPOINT`. Upon CoW fork resume (`eax = slot_id`, `0`
/// for Container A or `1` for Container B), each container:
/// 1. Reads its own allowed host VFS file (`/slot_a/secret.txt` or `/slot_b/secret.txt`) -> `r13`,
///    then yields via `VTX_POOL_VMCALL_YIELD`.
/// 2. Probes both its sibling's mount AND a `../` path traversal -> verifies both return
///    `VFS_STATUS_EACCES` (13) packed into `r12`, then yields.
/// 3. Exchanges its slot-bound Ethernet+IPv4+UDP frame (`FROM_A`->`ACK_A` / `FROM_B`->`ACK_B`)
///    via `VTX_POOL_VMCALL_UDP_SEND`/`UDP_RECV` -> `r14`, then yields.
/// 4. Mutates `[0x0040_1000]` (CoW split), renders its distinct `64x32` RGBA8888 surface into
///    `0x0040_2000..0x0040_3FFF` (2 CoW splits), presents via `VTX_POOL_VMCALL_FB_PRESENT` -> `r15`.
/// 5. Container A exits immediately at `VTX_POOL_VMCALL_DONE` (triggering live teardown while B
///    is still alive!). Container B yields again, performs a post-teardown VFS read of
///    `/slot_b/secret.txt` (proving uninterrupted isolation after A's destruction), prints
///    `CRANOS_VTX_POOL_DUAL_OK\n` + `TCSBRK`, and exits at `VTX_POOL_VMCALL_DONE`.
pub fn build_vtx_pool_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let path_a = b"/slot_a/secret.txt";
    let path_b = b"/slot_b/secret.txt";
    let trav_a = b"/slot_a/../slot_b/secret.txt";
    let trav_b = b"/slot_b/../slot_a/secret.txt";
    let udp_a = build_pool_udp_request_frame(
        VtxNatLease::for_slot(ContainerSlotId(0)),
        VTX_POOL_UDP_REQ_A,
    );
    let udp_b = build_pool_udp_request_frame(
        VtxNatLease::for_slot(ContainerSlotId(1)),
        VTX_POOL_UDP_REQ_B,
    );
    let base_msg = VTX_POOL_BASE_BANNER.as_bytes();
    let dual_msg = VTX_POOL_DUAL_OK_BANNER.as_bytes();

    // Label IDs: 0=path_a, 1=path_b, 2=trav_a, 3=trav_b, 4=udp_a, 5=udp_b, 6=base_msg, 7=dual_msg
    let mut c = Vec::with_capacity(896);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let emit_lea_rdi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x3D, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_rsi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x35, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_r9 = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x4C, 0x8D, 0x0D, 0, 0, 0, 0]); // lea r9, [rip + disp32]
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_yield = |c: &mut Vec<u8>| {
        c.push(0xB8);
        c.extend_from_slice(&(VTX_POOL_VMCALL_YIELD as u32).to_le_bytes());
        c.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2]);
        c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (YIELD)
    };

    // 1. Pre-touch all 3 RW pages (`0x0040_1000..0x0040_3FFF`) and plant base sentinel.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_POOL_RW_BASE_VA as u32).to_le_bytes()); // mov ebx, 0x00401000
    c.extend_from_slice(&[0x48, 0xC7, 0x03]); // mov qword ptr [rbx], VTX_POOL_BASE_SENTINEL
    c.extend_from_slice(&(VTX_POOL_BASE_SENTINEL as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]); // [rbx+0x1000] = 0
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x20, 0x00, 0x00, 0, 0, 0, 0]); // [rbx+0x2000] = 0

    // Print CRANOS_VTX_POOL_BASE_READY\n + TCSBRK drain, then CHECKPOINT VMCALL.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 6);
    c.push(0xBA);
    c.extend_from_slice(&(base_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (CHECKPOINT)

    // 2. Post-resume inside Container A (`eax == 0`) or Container B (`eax == 1`):
    //    `rbp = slot_id` (0 or 1, preserved across syscalls & vmcalls).
    c.extend_from_slice(&[0x89, 0xC5]); // mov ebp, eax (zero-extended into rbp)

    // Step 1: Read own allowed file (`/slot_a/secret.txt` vs `/slot_b/secret.txt`) into `[rbx+0x40]`.
    emit_lea_rdi(&mut c, &mut patches, 0); // rdi = path_a
    emit_lea_r9(&mut c, &mut patches, 1); // r9 = path_b
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x49, 0x0F, 0x45, 0xF9]); // cmovnz rdi, r9
    c.push(0xBE);
    c.extend_from_slice(&(path_a.len() as u32).to_le_bytes()); // mov esi, 18
    c.extend_from_slice(&[0x48, 0x8D, 0x53, 0x40]); // lea rdx, [rbx + 0x40]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_FS_READ as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FS_READ own)
    c.extend_from_slice(&[0x4C, 0x8B, 0x6B, 0x40]); // mov r13, [rbx + 0x40] (secret word)

    emit_yield(&mut c);

    // Step 2a: Probe sibling's mount (MUST return EACCES = 13 in upper 32 bits of rax).
    emit_lea_rdi(&mut c, &mut patches, 1); // rdi = path_b (sibling for A)
    emit_lea_r9(&mut c, &mut patches, 0); // r9 = path_a (sibling for B)
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x49, 0x0F, 0x45, 0xF9]); // cmovnz rdi, r9
    c.push(0xBE);
    c.extend_from_slice(&(path_b.len() as u32).to_le_bytes()); // mov esi, 18
    c.extend_from_slice(&[0x48, 0x8D, 0x53, 0x60]); // lea rdx, [rbx + 0x60]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_FS_READ as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FS_READ sibling -> EACCES)
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 0x20]); // shr rax, 32 (status)
    c.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax (low 8 bits = sibling status)

    // Step 2b: Probe path traversal (`../`) -> MUST return EACCES = 13.
    emit_lea_rdi(&mut c, &mut patches, 2); // rdi = trav_a
    emit_lea_r9(&mut c, &mut patches, 3); // r9 = trav_b
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x49, 0x0F, 0x45, 0xF9]); // cmovnz rdi, r9
    c.push(0xBE);
    c.extend_from_slice(&(trav_a.len() as u32).to_le_bytes()); // mov esi, 28
    c.extend_from_slice(&[0x48, 0x8D, 0x53, 0x60]); // lea rdx, [rbx + 0x60]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_FS_READ as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FS_READ traversal -> EACCES)
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 0x20]); // shr rax, 32 (status)
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x08]); // shl rax, 8
    c.extend_from_slice(&[0x49, 0x09, 0xC4]); // or r12, rax (bits 8..15 = traversal status)

    emit_yield(&mut c);

    // Step 3: Isolated NAT/UDP exchange (`FROM_A`->`ACK_A`, `FROM_B`->`ACK_B`) -> `r14`.
    emit_lea_rdi(&mut c, &mut patches, 4); // rdi = udp_a
    emit_lea_r9(&mut c, &mut patches, 5); // r9 = udp_b
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x49, 0x0F, 0x45, 0xF9]); // cmovnz rdi, r9
    c.push(0xBE);
    c.extend_from_slice(&(udp_a.len() as u32).to_le_bytes()); // mov esi, 50
    c.extend_from_slice(&[0x31, 0xD2]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_UDP_SEND as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (UDP_SEND)

    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_UDP_RECV as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]); // lea rdi, [rbx + 0x400]
    c.extend_from_slice(&[0xBE, 0x40, 0x00, 0x00, 0x00]); // mov esi, 64
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (UDP_RECV)
    c.extend_from_slice(&[0x4C, 0x8B, 0xB3, 0x2A, 0x04, 0x00, 0x00]); // mov r14, [rbx + 0x42A]

    emit_yield(&mut c);

    // Step 4: Mutate private CoW state `[rbx]` and render slot-distinct `64x32` RGBA8888 FB.
    c.extend_from_slice(&[0x48, 0x8B, 0x03]); // mov rax, [rbx]
    c.extend_from_slice(&[0x48, 0x31, 0xE8]); // xor rax, rbp
    c.extend_from_slice(&[0x48, 0x35, 0x01, 0x00, 0x00, 0x0A]); // xor rax, 0x0A000001
    c.extend_from_slice(&[0x48, 0x89, 0x03]); // mov [rbx], rax (CoW split on 0x0040_1000!)

    // Pick pixel XOR mask into `r9d`: A -> VTX_POOL_FB_XOR_A, B -> VTX_POOL_FB_XOR_B.
    c.extend_from_slice(&[0x41, 0xB9]); // mov r9d, imm32
    c.extend_from_slice(&VTX_POOL_FB_XOR_A.to_le_bytes());
    c.extend_from_slice(&[0x41, 0xBA]); // mov r10d, imm32
    c.extend_from_slice(&VTX_POOL_FB_XOR_B.to_le_bytes());
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x45, 0x0F, 0x45, 0xCA]); // cmovnz r9d, r10d

    c.push(0xBF);
    c.extend_from_slice(&(VTX_POOL_FB_VA as u32).to_le_bytes()); // mov edi, 0x00402000
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (y = 0)
    let y_loop = c.len();
    c.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (x = 0)
    let x_loop = c.len();
    c.extend_from_slice(&[0x89, 0xC8]); // mov eax, ecx
    c.extend_from_slice(&[0x31, 0xD0]); // xor eax, edx
    c.extend_from_slice(&[0xC1, 0xE0, 0x10]); // shl eax, 16
    c.extend_from_slice(&[0x41, 0x89, 0xD0]); // mov r8d, edx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x0B]); // shl r8d, 11
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x41, 0x89, 0xC8]); // mov r8d, ecx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x02]); // shl r8d, 2
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0xFF]); // or eax, 0xFF000000
    c.extend_from_slice(&[0x44, 0x31, 0xC8]); // xor eax, r9d
    c.extend_from_slice(&[0x89, 0x07]); // mov dword ptr [rdi], eax (CoW splits on FB pages!)
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
    c.extend_from_slice(&[0x83, 0xF9, VTX_FB_PROBE_WIDTH as u8]); // cmp ecx, 64
    let jb_x_rel = ((x_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_x_rel as u8]);
    c.extend_from_slice(&[0xFF, 0xC2]); // inc edx
    c.extend_from_slice(&[0x83, 0xFA, VTX_FB_PROBE_HEIGHT as u8]); // cmp edx, 32
    let jb_y_rel = ((y_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_y_rel as u8]);

    // Present slot framebuffer -> low 32 bits of rax = fb_crc32 -> r15.
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_FB_PRESENT as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_POOL_FB_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&((VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH).to_le_bytes());
    c.push(0xBA);
    c.extend_from_slice(&VTX_FB_PROBE_STRIDE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FB_PRESENT)
    c.extend_from_slice(&[0x41, 0x89, 0xC7]); // mov r15d, eax (zero-extended fb_crc32)

    // Step 5: Container A (`ebp == 0`) jumps straight to DONE so the host tears A down while B
    //         is still active; Container B yields twice, re-reads `/slot_b/secret.txt`, prints
    //         `CRANOS_VTX_POOL_DUAL_OK\n` + `TCSBRK`, and then calls DONE.
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz done_label (rel32 patched below)
    let jz_done_patch = c.len() - 4;
    let jz_done_next = c.len();

    emit_yield(&mut c);
    emit_yield(&mut c);

    // Post-teardown VFS read inside Container B: bit 16 of `r12` set to 1 iff status == OK & match!
    emit_lea_rdi(&mut c, &mut patches, 1); // rdi = path_b
    c.push(0xBE);
    c.extend_from_slice(&(path_b.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x53, 0x70]); // lea rdx, [rbx + 0x70]
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_FS_READ as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FS_READ post-teardown)
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 0x20]); // shr rax, 32 (status)
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    c.extend_from_slice(&[0x75, 0x0D]); // jnz +13 (skip 4+2+7 = 13 bytes)
    c.extend_from_slice(&[0x4C, 0x39, 0x6B, 0x70]); // cmp [rbx + 0x70], r13 (4B)
    c.extend_from_slice(&[0x75, 0x07]); // jnz +7 (2B)
    c.extend_from_slice(&[0x49, 0x81, 0xCC, 0x00, 0x00, 0x01, 0x00]); // or r12, 0x10000 (7B)

    // Emit CRANOS_VTX_POOL_DUAL_OK\n + TCSBRK drain from Container B.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 7);
    c.push(0xBA);
    c.extend_from_slice(&(dual_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    // `done_label:` pack `rdx = (r15 << 32) | (r12 & 0xFFFF_FFFF)` and call VTX_POOL_VMCALL_DONE.
    let done_label = c.len();
    let jz_rel = ((done_label as isize) - (jz_done_next as isize)) as i32;
    c[jz_done_patch..jz_done_patch + 4].copy_from_slice(&jz_rel.to_le_bytes());

    c.extend_from_slice(&[0x49, 0xC1, 0xE7, 0x20]); // shl r15, 32
    c.extend_from_slice(&[0x4D, 0x09, 0xE7]); // or r15, r12
    c.push(0xB8);
    c.extend_from_slice(&(VTX_POOL_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x89, 0xEF]); // mov rdi, r13 (own secret word)
    c.extend_from_slice(&[0x4C, 0x89, 0xF6]); // mov rsi, r14 (own UDP ACK word)
    c.extend_from_slice(&[0x4C, 0x89, 0xFA]); // mov rdx, r15 ((fb_crc32 << 32) | status_bits)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (DONE)
    c.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    // Append read-only data blobs and patch RIP-relative displacements.
    let mut label_offs = [0usize; 8];
    let blobs: [&[u8]; 8] = [
        path_a, path_b, trav_a, trav_b, &udp_a, &udp_b, base_msg, dual_msg,
    ];
    for (idx, blob) in blobs.iter().enumerate() {
        label_offs[idx] = c.len();
        c.extend_from_slice(blob);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // 64-byte ELF64 header (ET_EXEC, EM_X86_64, entry = BASE_VADDR + CODE_OFF).
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes());
    elf.extend_from_slice(&62u16.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    // PT_LOAD #0: RX code + read-only data at 0x0040_0000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD #1: 16 KiB zero-initialized RW BSS at 0x0040_1000..0x0040_5000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes()); // PF_R | PF_W
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_POOL_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_POOL_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs carrying the Ring-3 dual-container pool `/init`.
pub fn build_vtx_pool_initramfs() -> Vec<u8> {
    let init_elf = build_vtx_pool_init_elf();
    build_vtx_initramfs_with_init(&init_elf)
}

/// Pure host-testable summary evaluating all dual-container pool invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxPoolProbeSummary {
    pub checkpoint_cpl: u8,
    pub a_vpid: u16,
    pub b_vpid: u16,
    pub base_vpid: u16,
    pub a_cpl: u8,
    pub b_cpl: u8,
    pub a_fork_us: u64,
    pub b_fork_us: u64,
    pub a_quanta: u32,
    pub b_quanta: u32,
    pub b_quanta_after_a_destroyed: u32,
    pub a_destroyed_while_b_active: bool,
    pub a_secret: u64,
    pub b_secret: u64,
    pub a_sibling_status: u8,
    pub a_traversal_status: u8,
    pub b_sibling_status: u8,
    pub b_traversal_status: u8,
    pub b_post_teardown_fs_ok: bool,
    pub a_udp_ack: u64,
    pub b_udp_ack: u64,
    pub a_fb_crc32: u32,
    pub b_fb_crc32: u32,
    pub a_cow_pages: usize,
    pub b_cow_pages: usize,
    pub fs_a_snapshot_crc_ok: bool,
    pub fs_b_snapshot_crc_ok: bool,
    pub base_sentinel_preserved: bool,
    pub b_serial: String,
    pub arena_bytes_after: usize,
}

impl VtxPoolProbeSummary {
    /// Evaluates every cross-container isolation, scheduling, VFS, NAT, FB, and leak invariant.
    pub fn all_passed(&self, vpid_supported: bool) -> bool {
        let (exp_fb_a, _) = expected_pool_fb_crc32(VTX_POOL_FB_XOR_A);
        let (exp_fb_b, _) = expected_pool_fb_crc32(VTX_POOL_FB_XOR_B);
        let distinct_vpids = !vpid_supported
            || (self.a_vpid != 0
                && self.b_vpid != 0
                && self.a_vpid != self.b_vpid
                && self.a_vpid != self.base_vpid
                && self.b_vpid != self.base_vpid);
        self.checkpoint_cpl == 3
            && self.a_cpl == 3
            && self.b_cpl == 3
            && distinct_vpids
            && self.a_quanta >= 3
            && self.b_quanta >= 5
            && self.a_destroyed_while_b_active
            && self.b_quanta_after_a_destroyed >= 1
            && self.a_secret == u64::from_le_bytes(VTX_POOL_SECRET_A)
            && self.b_secret == u64::from_le_bytes(VTX_POOL_SECRET_B)
            && self.a_sibling_status == (VFS_STATUS_EACCES as u8)
            && self.a_traversal_status == (VFS_STATUS_EACCES as u8)
            && self.b_sibling_status == (VFS_STATUS_EACCES as u8)
            && self.b_traversal_status == (VFS_STATUS_EACCES as u8)
            && self.b_post_teardown_fs_ok
            && self.a_udp_ack == u64::from_le_bytes(VTX_POOL_UDP_ACK_A)
            && self.b_udp_ack == u64::from_le_bytes(VTX_POOL_UDP_ACK_B)
            && self.a_fb_crc32 == exp_fb_a
            && self.b_fb_crc32 == exp_fb_b
            && self.a_fb_crc32 != self.b_fb_crc32
            && self.a_cow_pages >= 3
            && self.b_cow_pages >= 3
            && self.fs_a_snapshot_crc_ok
            && self.fs_b_snapshot_crc_ok
            && self.base_sentinel_preserved
            && self.b_serial.contains(VTX_POOL_DUAL_OK_BANNER.trim_end())
            && self.arena_bytes_after == 0
    }
}
