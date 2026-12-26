//! Multi-client VirtIO-GPU Venus (`capset 4`) and host-visible blob broker for the on-demand
//! GPU-service micro-VM (Option A, Milestone 4).
//!
//! Coordinates isolated app guests (each with its own `virtio-mmio` GPU device and dedicated
//! renderer worker process inside the GPU-service VM) without leaking Linux file descriptors
//! across VM boundaries:
//! - Binds every client grant to both a monotonic `service_generation` and a unique,
//!   non-reusable `client_generation` (never a reusable slot index or application name).
//! - Validates all 4 KiB-aligned guest `SHM` (`VIRTIO_GPU_SHM_ID_HOST_VISIBLE = 1`) and
//!   service-slab page ranges against wrapping, per-client quotas, and cross-client overlaps.
//! - Enforces two-phase NPT retirement: unmapping a blob, closing a client, crashing a renderer
//!   worker, or restarting the GPU service emits explicit [`BlobUnmap`] deltas and holds the
//!   backing service-slab pages in `PendingFlush` until the hypervisor confirms NPT unmap + TLB
//!   flush (`confirm_revocation_flushed`). Unconfirmed revocations or DMA drain failures
//!   permanently quarantine those backing pages (`quarantine_revocation`) so they can never be
//!   recycled to another guest.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

#[cold]
#[inline(never)]
fn cold_err_str(msg: &'static str) -> String {
    String::from(msg)
}

#[cold]
#[inline(never)]
fn cold_err_fmt(args: fmt::Arguments<'_>) -> String {
    format!("{args}")
}

use crate::vulkan::FlatHandleMap;

/// 4 KiB page granularity for VirtIO-GPU host-visible blob mappings.
pub const BLOB_PAGE_SIZE: u64 = 4096;
/// Maximum simultaneous Venus contexts permitted per isolated app guest.
pub const MAX_CONTEXTS_PER_CLIENT: usize = 64;
/// Maximum simultaneous mapped host-visible blobs permitted per isolated app guest.
pub const MAX_BLOBS_PER_CLIENT: usize = 4096;
/// Number of reserved host-only bare-metal NVENC channels on the trusted `CGPU` stream.
pub const HOST_NVENC_CHANNELS: usize = 4;
/// Lowest `client_generation` reserved for host-only NVENC channels (`0xFFFF_FFFC..=0xFFFF_FFFF`).
pub const HOST_NVENC_GEN_MIN: u32 = u32::MAX - (HOST_NVENC_CHANNELS as u32) + 1;
/// The `client_generation` of the worker that gives CranOS its own queues of the card (`card_link.rs`).
pub const HOST_CARD_GEN: u32 = HOST_NVENC_GEN_MIN - 1;

/// Returns `true` when `client_generation` lies in the reserved host-only NVENC range.
pub const fn is_host_nvenc_generation(client_generation: u32) -> bool {
    client_generation >= HOST_NVENC_GEN_MIN
}

/// Maps a host NVENC channel index (`0..HOST_NVENC_CHANNELS`) to its reserved `CGPU` generation.
pub const fn host_nvenc_channel_gen(channel: usize) -> Option<u32> {
    if channel < HOST_NVENC_CHANNELS {
        Some(HOST_NVENC_GEN_MIN + channel as u32)
    } else {
        None
    }
}

/// Maps a reserved host NVENC `CGPU` generation back to its channel index (`0..HOST_NVENC_CHANNELS`).
pub const fn host_nvenc_channel_index(client_generation: u32) -> Option<usize> {
    if client_generation >= HOST_NVENC_GEN_MIN {
        Some((client_generation - HOST_NVENC_GEN_MIN) as usize)
    } else {
        None
    }
}

/// VirtIO-GPU feature bit: 3D VirGL/Venus support.
pub const VIRTIO_GPU_F_VIRGL: u32 = 1 << 0;
/// VirtIO-GPU feature bit: EDID support.
pub const VIRTIO_GPU_F_EDID: u32 = 1 << 1;
/// VirtIO-GPU feature bit: resource UUID support.
pub const VIRTIO_GPU_F_RESOURCE_UUID: u32 = 1 << 2;
/// VirtIO-GPU feature bit: host-visible / guest blob resources.
pub const VIRTIO_GPU_F_RESOURCE_BLOB: u32 = 1 << 3;
/// VirtIO-GPU feature bit: capability-set context initialization (required for Venus).
pub const VIRTIO_GPU_F_CONTEXT_INIT: u32 = 1 << 4;

/// VirtIO-GPU feature mask advertised to Venus-capable app guests.
pub const VENUS_GUEST_FEATURES: u32 =
    VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_RESOURCE_BLOB | VIRTIO_GPU_F_CONTEXT_INIT;

/// VirtIO-GPU shared-memory region ID for host-visible blobs (`VIRTIO_GPU_SHM_ID_HOST_VISIBLE`).
pub const VIRTIO_GPU_SHM_ID_HOST_VISIBLE: u32 = 1;
/// VirtIO-GPU capability set ID for Mesa Venus Vulkan (`VIRTIO_GPU_CAPSET_VENUS`).
pub const VIRTIO_GPU_CAPSET_VENUS: u32 = 4;

/// VirtIO-GPU cache attributes returned by `RESOURCE_MAP_BLOB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BlobCacheMode {
    Cached = 1,
    Uncached = 2,
    WriteCombining = 3,
}

/// VirtIO 1.2 MMIO shared-memory (`SHM`) aperture advertised to one app guest (`0x0AC..=0x0BC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmWindow {
    pub guest_base: u64,
    pub len: u64,
}

impl ShmWindow {
    /// Creates a validated 4 KiB-aligned non-wrapping guest physical `SHM` window.
    pub fn new(guest_base: u64, len: u64) -> Result<Self, String> {
        if len == 0
            || !guest_base.is_multiple_of(BLOB_PAGE_SIZE)
            || !len.is_multiple_of(BLOB_PAGE_SIZE)
        {
            return Err(cold_err_fmt(format_args!(
                "SHM window base={guest_base:#x} len={len:#x} must be non-zero and 4 KiB aligned"
            )));
        }
        if guest_base.checked_add(len).is_none() {
            return Err(cold_err_fmt(format_args!(
                "SHM window base={guest_base:#x} + len={len:#x} wraps u64"
            )));
        }
        Ok(Self { guest_base, len })
    }

    /// Serves VirtIO 1.2 MMIO `SHM` registers (`0x0B0..=0x0BC`) for selected region `shm_sel`.
    ///
    /// Per VirtIO 1.2 §4.2.2, absent region IDs return `u32::MAX` for length and base.
    pub const fn read_mmio_reg(&self, shm_sel: u32, off: u32) -> u32 {
        if shm_sel != VIRTIO_GPU_SHM_ID_HOST_VISIBLE {
            return match off {
                0x0B0 | 0x0B4 | 0x0B8 | 0x0BC => u32::MAX,
                _ => 0,
            };
        }
        match off {
            0x0B0 => self.len as u32,
            0x0B4 => (self.len >> 32) as u32,
            0x0B8 => self.guest_base as u32,
            0x0BC => (self.guest_base >> 32) as u32,
            _ => 0,
        }
    }
}

/// Immutable capability grant identifying one app guest's isolated GPU-service session.
///
/// Bound to both `service_generation` and a globally unique `client_generation`; never reused
/// across client restarts, slot reuse, or GPU-service restarts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClientGrant {
    pub service_generation: u64,
    pub client_generation: u64,
}

/// Unique token identifying one pending NPT unmap + TLB flush retirement batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RevocationId(pub u64);

/// NPT mapping to install in an app guest when a host-visible Venus blob is mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobMapping {
    pub grant: ClientGrant,
    pub resource_id: u32,
    pub guest_gpa: u64,
    pub guest_offset: u64,
    pub service_offset: u64,
    pub size: u64,
    pub cache_mode: BlobCacheMode,
}

/// NPT unmap instruction emitted whenever a blob is unmapped, a client exits, a renderer worker
/// crashes, or the GPU-service VM restarts.
///
/// The backing `service_offset..service_offset + size` range cannot be recycled until the
/// hypervisor confirms NPT retirement + TLB flush via
/// [`GpuServiceBroker::confirm_revocation_flushed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobUnmap {
    pub revocation_id: RevocationId,
    pub grant: ClientGrant,
    pub resource_id: u32,
    pub guest_gpa: u64,
    pub service_offset: u64,
    pub size: u64,
}

/// Reason a backing service-slab range was permanently quarantined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlobQuarantineReason {
    UnconfirmedNptFlush,
    DmaDrainFailed,
}

/// Verified frame-export descriptor referencing a mapped blob owned by an active client grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentSurface {
    pub grant: ClientGrant,
    pub resource_id: u32,
    pub service_offset: u64,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub fence_id: u64,
}

/// Resource specification for a Venus host-visible blob allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobSpec {
    pub resource_id: u32,
    pub context_id: u32,
    pub guest_offset: u64,
    pub service_offset: u64,
    pub size: u64,
    pub cache_mode: BlobCacheMode,
}

#[derive(Clone, Copy, Debug)]
struct ActiveBlob {
    resource_id: u32,
    context_id: u32,
    guest_offset: u64,
    service_offset: u64,
    size: u64,
    mapped_after_fence: u64,
}

const NO_NODE: u32 = u32::MAX;
const MAX_AVL_DEPTH: usize = 36;

#[derive(Clone, Copy, Debug)]
struct IntervalNode {
    start: u64,
    end: u64,
    left: u32,
    right: u32,
    height: u8,
}

#[derive(Clone, Debug)]
struct IntervalSet {
    nodes: Vec<IntervalNode>,
    root: u32,
    free_head: u32,
}

impl Default for IntervalSet {
    fn default() -> Self {
        Self::new()
    }
}

impl IntervalSet {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: NO_NODE,
            free_head: NO_NODE,
        }
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.root == NO_NODE
    }

    #[inline]
    fn clear_keep_capacity(&mut self) {
        self.nodes.clear();
        self.root = NO_NODE;
        self.free_head = NO_NODE;
    }

    #[inline]
    fn overlaps(&self, start: u64, end: u64) -> bool {
        let mut cur = self.root;
        while cur != NO_NODE {
            let node = &self.nodes[cur as usize];
            if end <= node.start {
                cur = node.left;
            } else if start >= node.end {
                cur = node.right;
            } else {
                return true;
            }
        }
        false
    }

    #[inline]
    fn height(&self, idx: u32) -> i8 {
        if idx == NO_NODE {
            0
        } else {
            self.nodes[idx as usize].height as i8
        }
    }

    #[inline]
    fn update_height(&mut self, idx: u32) {
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        let hl = self.height(left);
        let hr = self.height(right);
        self.nodes[idx as usize].height = 1 + (hl.max(hr) as u8);
    }

    #[inline]
    fn balance_factor(&self, idx: u32) -> i8 {
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        self.height(left) - self.height(right)
    }

    fn rotate_right(&mut self, y: u32) -> u32 {
        let x = self.nodes[y as usize].left;
        let t2 = self.nodes[x as usize].right;
        self.nodes[x as usize].right = y;
        self.nodes[y as usize].left = t2;
        self.update_height(y);
        self.update_height(x);
        x
    }

    fn rotate_left(&mut self, x: u32) -> u32 {
        let y = self.nodes[x as usize].right;
        let t2 = self.nodes[y as usize].left;
        self.nodes[y as usize].left = x;
        self.nodes[x as usize].right = t2;
        self.update_height(x);
        self.update_height(y);
        y
    }

    #[inline]
    fn rebalance(&mut self, idx: u32) -> (u32, bool) {
        let old_h = self.nodes[idx as usize].height;
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        let hl = self.height(left);
        let hr = self.height(right);
        let bf = hl - hr;
        if bf > 1 {
            if self.balance_factor(left) < 0 {
                let rotated = self.rotate_left(left);
                self.nodes[idx as usize].left = rotated;
            }
            let new_root = self.rotate_right(idx);
            let same_h = self.nodes[new_root as usize].height == old_h;
            return (new_root, same_h);
        }
        if bf < -1 {
            if self.balance_factor(right) > 0 {
                let rotated = self.rotate_right(right);
                self.nodes[idx as usize].right = rotated;
            }
            let new_root = self.rotate_left(idx);
            let same_h = self.nodes[new_root as usize].height == old_h;
            return (new_root, same_h);
        }
        let new_h = 1 + (hl.max(hr) as u8);
        self.nodes[idx as usize].height = new_h;
        (idx, new_h == old_h)
    }

    #[inline]
    fn alloc_node(&mut self, start: u64, end: u64) -> u32 {
        if self.free_head != NO_NODE {
            let idx = self.free_head;
            self.free_head = self.nodes[idx as usize].left;
            self.nodes[idx as usize] = IntervalNode {
                start,
                end,
                left: NO_NODE,
                right: NO_NODE,
                height: 1,
            };
            return idx;
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(IntervalNode {
            start,
            end,
            left: NO_NODE,
            right: NO_NODE,
            height: 1,
        });
        idx
    }

    #[inline]
    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].left = self.free_head;
        self.free_head = idx;
    }

    fn insert(&mut self, start: u64, end: u64) {
        let new_idx = self.alloc_node(start, end);
        if self.root == NO_NODE {
            self.root = new_idx;
            return;
        }
        let mut path = [0u32; MAX_AVL_DEPTH];
        let mut depth = 0usize;
        let mut cur = self.root;
        loop {
            let go_right = start >= self.nodes[cur as usize].start;
            path[depth] = (cur << 1) | u32::from(go_right);
            depth += 1;
            let next = if go_right {
                self.nodes[cur as usize].right
            } else {
                self.nodes[cur as usize].left
            };
            if next == NO_NODE {
                if go_right {
                    self.nodes[cur as usize].right = new_idx;
                } else {
                    self.nodes[cur as usize].left = new_idx;
                }
                break;
            }
            cur = next;
        }
        self.rebalance_path(&path, depth);
    }

    fn remove(&mut self, start: u64) -> bool {
        let mut path = [0u32; MAX_AVL_DEPTH];
        let mut depth = 0usize;
        let mut cur = self.root;
        while cur != NO_NODE {
            let node_start = self.nodes[cur as usize].start;
            if start == node_start {
                break;
            }
            let go_right = start > node_start;
            path[depth] = (cur << 1) | u32::from(go_right);
            depth += 1;
            cur = if go_right {
                self.nodes[cur as usize].right
            } else {
                self.nodes[cur as usize].left
            };
        }
        if cur == NO_NODE {
            return false;
        }

        let target = cur;
        let left = self.nodes[target as usize].left;
        let right = self.nodes[target as usize].right;
        if left == NO_NODE || right == NO_NODE {
            let child = if left != NO_NODE { left } else { right };
            self.replace_child(&path, depth, child);
            self.free_node(target);
        } else {
            path[depth] = (target << 1) | 1;
            depth += 1;
            let mut succ = right;
            while self.nodes[succ as usize].left != NO_NODE {
                path[depth] = succ << 1;
                depth += 1;
                succ = self.nodes[succ as usize].left;
            }
            let succ_start = self.nodes[succ as usize].start;
            let succ_end = self.nodes[succ as usize].end;
            let succ_right = self.nodes[succ as usize].right;
            self.nodes[target as usize].start = succ_start;
            self.nodes[target as usize].end = succ_end;
            self.replace_child(&path, depth, succ_right);
            self.free_node(succ);
        }
        self.rebalance_path(&path, depth);
        true
    }

    #[inline]
    fn replace_child(&mut self, path: &[u32; MAX_AVL_DEPTH], depth: usize, child: u32) {
        if depth == 0 {
            self.root = child;
        } else {
            let packed = path[depth - 1];
            let parent = packed >> 1;
            if (packed & 1) != 0 {
                self.nodes[parent as usize].right = child;
            } else {
                self.nodes[parent as usize].left = child;
            }
        }
    }

    fn rebalance_path(&mut self, path: &[u32; MAX_AVL_DEPTH], depth: usize) {
        for d in (0..depth).rev() {
            let p = path[d] >> 1;
            let (new_p, height_unchanged) = self.rebalance(p);
            if new_p != p {
                self.replace_child(path, d, new_p);
            }
            if height_unchanged {
                break;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ClientSession {
    grant: ClientGrant,
    shm: ShmWindow,
    quota_bytes: u64,
    used_bytes: u64,
    contexts: FlatHandleMap<u64, u32>,
    blobs: Vec<ActiveBlob>,
    blob_index: FlatHandleMap<u64, usize>,
    guest_active: IntervalSet,
    guest_pending: IntervalSet,
    guest_quarantined: IntervalSet,
    last_fence: u64,
}

impl ClientSession {
    fn clear_keep_capacity(&mut self) {
        self.used_bytes = 0;
        self.contexts.clear();
        self.blobs.clear();
        self.blob_index.clear();
        self.guest_active.clear_keep_capacity();
        self.guest_pending.clear_keep_capacity();
        self.guest_quarantined.clear_keep_capacity();
        self.last_fence = 0;
    }

    fn reset_for_reuse(&mut self, grant: ClientGrant, shm: ShmWindow, quota_bytes: u64) {
        self.grant = grant;
        self.shm = shm;
        self.quota_bytes = quota_bytes;
        self.clear_keep_capacity();
    }
}

#[derive(Clone, Debug)]
struct PendingFlush {
    revocation_id: RevocationId,
    grant: ClientGrant,
    guest_range: Range<u64>,
    service_range: Range<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarantinedSlab {
    pub grant: ClientGrant,
    pub guest_offset: u64,
    pub service_offset: u64,
    pub size: u64,
    pub reason: BlobQuarantineReason,
}

/// Hypervisor-side broker enforcing isolation, quotas, and two-phase NPT blob retirement across
/// parallel Linux app guests sharing one on-demand GPU-service VM.
pub struct GpuServiceBroker {
    max_clients: usize,
    slab_bytes: u64,
    service_generation: u64,
    next_client_generation: u64,
    next_revocation_id: u64,
    clients: Vec<ClientSession>,
    retired_sessions: Vec<ClientSession>,
    client_index: FlatHandleMap<u64, usize>,
    pending_flushes: Vec<PendingFlush>,
    pending_index: FlatHandleMap<u64, usize>,
    service_reserved: IntervalSet,
    quarantined_slabs: Vec<QuarantinedSlab>,
}

impl GpuServiceBroker {
    /// Creates a broker governing a `slab_bytes` GPU-service shared blob slab for up to
    /// `max_clients` concurrent isolated app guests.
    pub fn new(slab_bytes: u64, max_clients: usize) -> Result<Self, String> {
        if slab_bytes == 0 || !slab_bytes.is_multiple_of(BLOB_PAGE_SIZE) {
            return Err(cold_err_fmt(format_args!(
                "GPU service blob slab {slab_bytes:#x} must be non-zero and 4 KiB aligned"
            )));
        }
        if max_clients == 0 {
            return Err(cold_err_str("max_clients must be at least 1"));
        }
        Ok(Self {
            max_clients,
            slab_bytes,
            service_generation: 1,
            next_client_generation: 1,
            next_revocation_id: 1,
            clients: Vec::new(),
            retired_sessions: Vec::new(),
            client_index: FlatHandleMap::new(),
            pending_flushes: Vec::new(),
            pending_index: FlatHandleMap::new(),
            service_reserved: IntervalSet::new(),
            quarantined_slabs: Vec::new(),
        })
    }

    /// Current GPU-service VM epoch. Increments on every [`Self::restart_service`].
    pub const fn service_generation(&self) -> u64 {
        self.service_generation
    }

    /// Number of currently active isolated client sessions.
    pub fn active_client_count(&self) -> usize {
        self.clients.len()
    }

    /// Number of unmap revocations still awaiting NPT + TLB flush confirmation.
    pub fn pending_flush_count(&self) -> usize {
        self.pending_flushes.len()
    }

    /// Permanently quarantined service-slab ranges that can never be recycled.
    pub fn quarantined_slabs(&self) -> &[QuarantinedSlab] {
        &self.quarantined_slabs
    }

    /// Registers one isolated app guest and returns a unique `(service_gen, client_gen)` grant.
    pub fn register_client(
        &mut self,
        shm: ShmWindow,
        quota_bytes: u64,
    ) -> Result<ClientGrant, String> {
        if self.clients.len() >= self.max_clients {
            return Err(cold_err_fmt(format_args!(
                "GPU service client limit ({}) reached",
                self.max_clients
            )));
        }
        if quota_bytes == 0
            || !quota_bytes.is_multiple_of(BLOB_PAGE_SIZE)
            || quota_bytes > shm.len
            || quota_bytes > self.slab_bytes
        {
            return Err(cold_err_fmt(format_args!(
                "invalid client blob quota {quota_bytes:#x} (shm={:#x}, slab={:#x})",
                shm.len, self.slab_bytes
            )));
        }
        let client_generation = self.next_client_generation;
        if client_generation >= HOST_NVENC_GEN_MIN as u64 {
            return Err(cold_err_str(
                "GPU client generation counter reached reserved host range",
            ));
        }
        self.next_client_generation = client_generation
            .checked_add(1)
            .ok_or_else(|| cold_err_str("GPU client generation counter exhausted"))?;

        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation,
        };
        let idx = self.clients.len();
        let session = if let Some(mut recycled) = self.retired_sessions.pop() {
            recycled.reset_for_reuse(grant, shm, quota_bytes);
            recycled
        } else {
            ClientSession {
                grant,
                shm,
                quota_bytes,
                used_bytes: 0,
                contexts: FlatHandleMap::new(),
                blobs: Vec::new(),
                blob_index: FlatHandleMap::new(),
                guest_active: IntervalSet::new(),
                guest_pending: IntervalSet::new(),
                guest_quarantined: IntervalSet::new(),
                last_fence: 0,
            }
        };
        self.clients.push(session);
        self.client_index.insert(client_generation, idx);
        Ok(grant)
    }

    /// Creates a Venus (`VIRTIO_GPU_CAPSET_VENUS = 4`) rendering context for `grant`.
    pub fn create_venus_context(
        &mut self,
        grant: ClientGrant,
        context_id: u32,
        capset_id: u32,
    ) -> Result<(), String> {
        if capset_id != VIRTIO_GPU_CAPSET_VENUS {
            return Err(cold_err_fmt(format_args!(
                "unsupported virtio-gpu capset {capset_id} (expected Venus=4)"
            )));
        }
        if context_id == 0 {
            return Err(cold_err_str("context_id 0 is reserved"));
        }
        let client = self.client_mut(grant)?;
        if client.contexts.len() >= MAX_CONTEXTS_PER_CLIENT {
            return Err(cold_err_fmt(format_args!(
                "Venus context limit ({MAX_CONTEXTS_PER_CLIENT}) reached for client"
            )));
        }
        let key = u64::from(context_id);
        if client.contexts.contains_key(&key) {
            return Err(cold_err_fmt(format_args!(
                "duplicate Venus context {context_id}"
            )));
        }
        client.contexts.insert(key, 0);
        Ok(())
    }

    /// Destroys a Venus context after verifying no active mapped blobs remain bound to it.
    pub fn destroy_venus_context(
        &mut self,
        grant: ClientGrant,
        context_id: u32,
    ) -> Result<(), String> {
        let client = self.client_mut(grant)?;
        let key = u64::from(context_id);
        let &bound = client
            .contexts
            .get(&key)
            .ok_or_else(|| cold_err_fmt(format_args!("unknown Venus context {context_id}")))?;
        if bound > 0 {
            return Err(cold_err_fmt(format_args!(
                "cannot destroy context {context_id} while blobs remain mapped"
            )));
        }
        client.contexts.remove(&key);
        Ok(())
    }

    /// Maps one bounded 4 KiB-aligned host-visible blob for `grant` and returns its NPT mapping.
    ///
    /// Rejects stale grants, unknown contexts, wrapped ranges, quota overruns, duplicate resource
    /// IDs, guest SHM overlaps, and any overlap with active, pending-flush, or quarantined
    /// service-slab pages across all clients.
    pub fn map_blob(&mut self, grant: ClientGrant, spec: BlobSpec) -> Result<BlobMapping, String> {
        if spec.resource_id == 0 {
            return Err(cold_err_str("resource_id 0 is reserved"));
        }
        if spec.size == 0
            || !spec.size.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.guest_offset.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.service_offset.is_multiple_of(BLOB_PAGE_SIZE)
        {
            return Err(cold_err_fmt(format_args!(
                "blob resource {} offsets/size must be non-zero and 4 KiB aligned",
                spec.resource_id
            )));
        }

        let guest_end = spec
            .guest_offset
            .checked_add(spec.size)
            .ok_or_else(|| cold_err_str("guest blob offset + size wraps u64"))?;
        let service_end = spec
            .service_offset
            .checked_add(spec.size)
            .ok_or_else(|| cold_err_str("service slab offset + size wraps u64"))?;
        if service_end > self.slab_bytes {
            return Err(cold_err_fmt(format_args!(
                "service slab range {:#x}..{:#x} exceeds slab {:#x}",
                spec.service_offset, service_end, self.slab_bytes
            )));
        }

        if self
            .service_reserved
            .overlaps(spec.service_offset, service_end)
        {
            return Err(cold_err_fmt(format_args!(
                "service slab range {:#x}..{:#x} overlaps an active, pending-flush, or quarantined region",
                spec.service_offset, service_end
            )));
        }

        let client_idx = self.client_idx(grant)?;
        let client = &mut self.clients[client_idx];
        if !client.guest_pending.is_empty()
            && client.guest_pending.overlaps(spec.guest_offset, guest_end)
        {
            return Err(cold_err_fmt(format_args!(
                "guest SHM range {:#x}..{:#x} awaits NPT TLB flush confirmation",
                spec.guest_offset, guest_end
            )));
        }
        if !client.guest_quarantined.is_empty()
            && client
                .guest_quarantined
                .overlaps(spec.guest_offset, guest_end)
        {
            return Err(cold_err_fmt(format_args!(
                "guest SHM range {:#x}..{:#x} is permanently quarantined for this client",
                spec.guest_offset, guest_end
            )));
        }

        let ctx_key = u64::from(spec.context_id);
        if !client.contexts.contains_key(&ctx_key) {
            return Err(cold_err_fmt(format_args!(
                "unknown Venus context {}",
                spec.context_id
            )));
        }
        if client.blobs.len() >= MAX_BLOBS_PER_CLIENT {
            return Err(cold_err_fmt(format_args!(
                "mapped blob limit ({MAX_BLOBS_PER_CLIENT}) reached for client"
            )));
        }
        if guest_end > client.shm.len {
            return Err(cold_err_fmt(format_args!(
                "guest SHM range {:#x}..{:#x} exceeds SHM window {:#x}",
                spec.guest_offset, guest_end, client.shm.len
            )));
        }
        let new_used = client
            .used_bytes
            .checked_add(spec.size)
            .ok_or_else(|| cold_err_str("client blob byte accounting overflow"))?;
        if new_used > client.quota_bytes {
            return Err(cold_err_fmt(format_args!(
                "client blob quota exceeded ({new_used:#x} > {:#x})",
                client.quota_bytes
            )));
        }
        let res_key = u64::from(spec.resource_id);
        if client.blob_index.contains_key(&res_key) {
            return Err(cold_err_fmt(format_args!(
                "duplicate blob resource {}",
                spec.resource_id
            )));
        }
        if client.guest_active.overlaps(spec.guest_offset, guest_end) {
            return Err(cold_err_fmt(format_args!(
                "guest SHM range {:#x}..{:#x} overlaps an existing client mapping",
                spec.guest_offset, guest_end
            )));
        }

        let guest_gpa = client
            .shm
            .guest_base
            .checked_add(spec.guest_offset)
            .ok_or_else(|| cold_err_str("guest GPA wraps u64"))?;

        let mapped_after_fence = client.last_fence;
        let blob_idx = client.blobs.len();
        client.used_bytes = new_used;
        client.blobs.push(ActiveBlob {
            resource_id: spec.resource_id,
            context_id: spec.context_id,
            guest_offset: spec.guest_offset,
            service_offset: spec.service_offset,
            size: spec.size,
            mapped_after_fence,
        });
        client.blob_index.insert(res_key, blob_idx);
        if let Some(bound) = client.contexts.get_mut(&ctx_key) {
            *bound += 1;
        }
        client.guest_active.insert(spec.guest_offset, guest_end);
        self.service_reserved
            .insert(spec.service_offset, service_end);

        Ok(BlobMapping {
            grant,
            resource_id: spec.resource_id,
            guest_gpa,
            guest_offset: spec.guest_offset,
            service_offset: spec.service_offset,
            size: spec.size,
            cache_mode: spec.cache_mode,
        })
    }

    /// Unmaps one blob owned by `grant` and moves its service-slab backing into `PendingFlush`.
    pub fn unmap_blob(
        &mut self,
        grant: ClientGrant,
        resource_id: u32,
    ) -> Result<BlobUnmap, String> {
        self.check_revocation_headroom(1)?;
        let client_idx = self.client_idx(grant)?;
        let res_key = u64::from(resource_id);
        let client = &mut self.clients[client_idx];
        let pos = client
            .blob_index
            .remove(&res_key)
            .ok_or_else(|| cold_err_fmt(format_args!("unknown blob resource {resource_id}")))?;
        let blob = client.blobs.swap_remove(pos);
        if pos < client.blobs.len() {
            let moved_id = u64::from(client.blobs[pos].resource_id);
            client.blob_index.insert(moved_id, pos);
        }
        client.used_bytes -= blob.size;
        if let Some(bound) = client.contexts.get_mut(&u64::from(blob.context_id)) {
            *bound -= 1;
        }
        let guest_end = blob.guest_offset + blob.size;
        client.guest_active.remove(blob.guest_offset);
        client.guest_pending.insert(blob.guest_offset, guest_end);
        let guest_gpa = client.shm.guest_base + blob.guest_offset;
        let rev_id = self.alloc_revocation_id()?;

        let p_idx = self.pending_flushes.len();
        self.pending_flushes.push(PendingFlush {
            revocation_id: rev_id,
            grant,
            guest_range: blob.guest_offset..guest_end,
            service_range: blob.service_offset..(blob.service_offset + blob.size),
        });
        self.pending_index.insert(rev_id.0, p_idx);
        Ok(BlobUnmap {
            revocation_id: rev_id,
            grant,
            resource_id: blob.resource_id,
            guest_gpa,
            service_offset: blob.service_offset,
            size: blob.size,
        })
    }

    /// Advances a client's monotonic completed fence timeline after a verified worker completion.
    pub fn complete_fence(&mut self, grant: ClientGrant, fence_id: u64) -> Result<(), String> {
        let client = self.client_mut(grant)?;
        if fence_id <= client.last_fence {
            return Err(cold_err_fmt(format_args!(
                "non-monotonic fence {fence_id} (last={})",
                client.last_fence
            )));
        }
        client.last_fence = fence_id;
        Ok(())
    }

    /// Validates a frame-export handle for the CranOS compositor or Milestone 8 NVENC worker.
    pub fn export_present_surface(
        &self,
        grant: ClientGrant,
        resource_id: u32,
        width: u32,
        height: u32,
        stride: u32,
        fence_id: u64,
    ) -> Result<PresentSurface, String> {
        if width == 0 || height == 0 {
            return Err(cold_err_str("present surface dimensions must be non-zero"));
        }
        let min_stride = width
            .checked_mul(4)
            .ok_or_else(|| cold_err_str("present surface width overflows RGBA8 stride"))?;
        if stride < min_stride {
            return Err(cold_err_fmt(format_args!(
                "stride {stride} smaller than RGBA8 row {min_stride}"
            )));
        }
        let frame_bytes = (stride as u64)
            .checked_mul(height as u64)
            .ok_or_else(|| cold_err_str("present surface byte size overflows u64"))?;

        let client = self.client(grant)?;
        if fence_id == 0 || fence_id > client.last_fence {
            return Err(cold_err_fmt(format_args!(
                "present fence {fence_id} has not completed (last={})",
                client.last_fence
            )));
        }
        let &pos = client
            .blob_index
            .get(&u64::from(resource_id))
            .ok_or_else(|| {
                cold_err_fmt(format_args!(
                    "present resource {resource_id} is not mapped for client"
                ))
            })?;
        let blob = &client.blobs[pos];
        if fence_id <= blob.mapped_after_fence {
            return Err(cold_err_fmt(format_args!(
                "present fence {fence_id} predates resource {resource_id} mapping generation (mapped_after={})",
                blob.mapped_after_fence
            )));
        }
        if frame_bytes > blob.size {
            return Err(cold_err_fmt(format_args!(
                "present frame {frame_bytes:#x} exceeds mapped blob size {:#x}",
                blob.size
            )));
        }
        Ok(PresentSurface {
            grant,
            resource_id,
            service_offset: blob.service_offset,
            size: frame_bytes,
            width,
            height,
            stride,
            fence_id,
        })
    }

    /// Detaches an app guest (clean exit or isolated renderer worker crash), revoking all of its
    /// mapped blobs into `PendingFlush` while leaving all sibling app guests unaffected.
    pub fn revoke_client(&mut self, grant: ClientGrant) -> Result<Vec<BlobUnmap>, String> {
        let mut out = Vec::new();
        self.revoke_client_into(grant, &mut out)?;
        Ok(out)
    }

    /// Detaches an app guest and writes its [`BlobUnmap`] deltas into `out`, reusing `out`'s
    /// capacity for zero-allocation steady-state teardown.
    pub fn revoke_client_into(
        &mut self,
        grant: ClientGrant,
        out: &mut Vec<BlobUnmap>,
    ) -> Result<(), String> {
        out.clear();
        if grant.service_generation != self.service_generation {
            return Err(cold_err_str("stale or unknown GPU client grant"));
        }
        let &pos = self
            .client_index
            .get(&grant.client_generation)
            .ok_or_else(|| cold_err_str("stale or unknown GPU client grant"))?;
        self.check_revocation_headroom(self.clients[pos].blobs.len())?;
        self.client_index.remove(&grant.client_generation);
        let mut client = self.clients.swap_remove(pos);
        if pos < self.clients.len() {
            let moved_gen = self.clients[pos].grant.client_generation;
            self.client_index.insert(moved_gen, pos);
        }
        let res = Self::retire_session_blobs_into(
            &mut self.next_revocation_id,
            &mut self.pending_flushes,
            &mut self.pending_index,
            client.grant,
            client.shm.guest_base,
            &client.blobs,
            out,
        );
        if self.retired_sessions.len() < self.max_clients.min(64) {
            client.clear_keep_capacity();
            self.retired_sessions.push(client);
        }
        res
    }

    /// Restarts the GPU-service VM: bumps `service_generation`, revokes every active client into
    /// `PendingFlush`, and preserves all permanently quarantined slab ranges.
    pub fn restart_service(&mut self) -> Result<Vec<BlobUnmap>, String> {
        let mut out = Vec::new();
        self.restart_service_into(&mut out)?;
        Ok(out)
    }

    /// Restarts the GPU-service VM and writes all revoked [`BlobUnmap`] deltas into `out`.
    pub fn restart_service_into(&mut self, out: &mut Vec<BlobUnmap>) -> Result<(), String> {
        out.clear();
        let next_gen = self
            .service_generation
            .checked_add(1)
            .ok_or_else(|| cold_err_str("GPU service generation counter exhausted"))?;
        let total_blobs: usize = self.clients.iter().map(|c| c.blobs.len()).sum();
        self.check_revocation_headroom(total_blobs)?;
        self.service_generation = next_gen;
        self.client_index.clear();
        out.reserve(total_blobs);

        let pool_cap = self.max_clients.min(64);
        for mut session in self.clients.drain(..) {
            Self::retire_session_blobs_into(
                &mut self.next_revocation_id,
                &mut self.pending_flushes,
                &mut self.pending_index,
                session.grant,
                session.shm.guest_base,
                &session.blobs,
                out,
            )?;
            if self.retired_sessions.len() < pool_cap {
                session.clear_keep_capacity();
                self.retired_sessions.push(session);
            }
        }
        Ok(())
    }

    /// Confirms that NPT entries for `revocation_id` were removed and TLBs flushed, releasing the
    /// backing service-slab pages for recycling.
    pub fn confirm_revocation_flushed(
        &mut self,
        revocation_id: RevocationId,
    ) -> Result<(), String> {
        let pos = self.pending_index.remove(&revocation_id.0).ok_or_else(|| {
            cold_err_fmt(format_args!(
                "unknown or already retired revocation {:?}",
                revocation_id
            ))
        })?;
        let pending = self.pending_flushes.swap_remove(pos);
        if pos < self.pending_flushes.len() {
            let moved_id = self.pending_flushes[pos].revocation_id.0;
            self.pending_index.insert(moved_id, pos);
        }
        self.service_reserved.remove(pending.service_range.start);
        if pending.grant.service_generation == self.service_generation
            && let Some(&client_idx) = self.client_index.get(&pending.grant.client_generation)
        {
            self.clients[client_idx]
                .guest_pending
                .remove(pending.guest_range.start);
        }
        Ok(())
    }

    /// Permanently quarantines the service-slab pages of `revocation_id` when NPT flush or DMA
    /// drain could not be confirmed; these pages can never be recycled until host reboot.
    pub fn quarantine_revocation(
        &mut self,
        revocation_id: RevocationId,
        reason: BlobQuarantineReason,
    ) -> Result<QuarantinedSlab, String> {
        let pos = self.pending_index.remove(&revocation_id.0).ok_or_else(|| {
            cold_err_fmt(format_args!(
                "unknown or already retired revocation {:?}",
                revocation_id
            ))
        })?;
        let pending = self.pending_flushes.swap_remove(pos);
        if pos < self.pending_flushes.len() {
            let moved_id = self.pending_flushes[pos].revocation_id.0;
            self.pending_index.insert(moved_id, pos);
        }
        if pending.grant.service_generation == self.service_generation
            && let Some(&client_idx) = self.client_index.get(&pending.grant.client_generation)
        {
            let client = &mut self.clients[client_idx];
            client.guest_pending.remove(pending.guest_range.start);
            client
                .guest_quarantined
                .insert(pending.guest_range.start, pending.guest_range.end);
        }
        let slab = QuarantinedSlab {
            grant: pending.grant,
            guest_offset: pending.guest_range.start,
            service_offset: pending.service_range.start,
            size: pending.service_range.end - pending.service_range.start,
            reason,
        };
        self.quarantined_slabs.push(slab);
        Ok(slab)
    }

    fn check_revocation_headroom(&self, count: usize) -> Result<(), String> {
        self.next_revocation_id
            .checked_add(count as u64)
            .ok_or_else(|| cold_err_str("GPU revocation counter exhausted"))?;
        Ok(())
    }

    fn alloc_revocation_id(&mut self) -> Result<RevocationId, String> {
        let id = self.next_revocation_id;
        self.next_revocation_id = id
            .checked_add(1)
            .ok_or_else(|| cold_err_str("GPU revocation counter exhausted"))?;
        Ok(RevocationId(id))
    }

    fn retire_session_blobs_into(
        next_revocation_id: &mut u64,
        pending_flushes: &mut Vec<PendingFlush>,
        pending_index: &mut FlatHandleMap<u64, usize>,
        grant: ClientGrant,
        guest_base: u64,
        blobs: &[ActiveBlob],
        out: &mut Vec<BlobUnmap>,
    ) -> Result<(), String> {
        out.reserve(blobs.len());
        pending_flushes.reserve(blobs.len());
        for blob in blobs {
            let id = *next_revocation_id;
            *next_revocation_id = id
                .checked_add(1)
                .ok_or_else(|| cold_err_str("GPU revocation counter exhausted"))?;
            let rev_id = RevocationId(id);
            let p_idx = pending_flushes.len();
            pending_flushes.push(PendingFlush {
                revocation_id: rev_id,
                grant,
                guest_range: blob.guest_offset..(blob.guest_offset + blob.size),
                service_range: blob.service_offset..(blob.service_offset + blob.size),
            });
            pending_index.insert(rev_id.0, p_idx);
            out.push(BlobUnmap {
                revocation_id: rev_id,
                grant,
                resource_id: blob.resource_id,
                guest_gpa: guest_base + blob.guest_offset,
                service_offset: blob.service_offset,
                size: blob.size,
            });
        }
        Ok(())
    }

    #[inline]
    fn client_idx(&self, grant: ClientGrant) -> Result<usize, String> {
        if grant.service_generation != self.service_generation {
            return Err(cold_err_str("stale GPU service generation grant"));
        }
        self.client_index
            .get(&grant.client_generation)
            .copied()
            .ok_or_else(|| cold_err_str("stale or unknown GPU client grant"))
    }

    #[inline]
    fn client(&self, grant: ClientGrant) -> Result<&ClientSession, String> {
        let idx = self.client_idx(grant)?;
        Ok(&self.clients[idx])
    }

    #[inline]
    fn client_mut(&mut self, grant: ClientGrant) -> Result<&mut ClientSession, String> {
        let idx = self.client_idx(grant)?;
        Ok(&mut self.clients[idx])
    }
}
