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

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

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
            return Err(format!(
                "SHM window base={guest_base:#x} len={len:#x} must be non-zero and 4 KiB aligned"
            ));
        }
        if guest_base.checked_add(len).is_none() {
            return Err(format!(
                "SHM window base={guest_base:#x} + len={len:#x} wraps u64"
            ));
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

#[derive(Clone, Debug)]
struct ClientSession {
    grant: ClientGrant,
    shm: ShmWindow,
    quota_bytes: u64,
    used_bytes: u64,
    contexts: Vec<u32>,
    blobs: Vec<ActiveBlob>,
    last_fence: u64,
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
    pending_flushes: Vec<PendingFlush>,
    quarantined_slabs: Vec<QuarantinedSlab>,
}

impl GpuServiceBroker {
    /// Creates a broker governing a `slab_bytes` GPU-service shared blob slab for up to
    /// `max_clients` concurrent isolated app guests.
    pub fn new(slab_bytes: u64, max_clients: usize) -> Result<Self, String> {
        if slab_bytes == 0 || !slab_bytes.is_multiple_of(BLOB_PAGE_SIZE) {
            return Err(format!(
                "GPU service blob slab {slab_bytes:#x} must be non-zero and 4 KiB aligned"
            ));
        }
        if max_clients == 0 {
            return Err(String::from("max_clients must be at least 1"));
        }
        Ok(Self {
            max_clients,
            slab_bytes,
            service_generation: 1,
            next_client_generation: 1,
            next_revocation_id: 1,
            clients: Vec::new(),
            pending_flushes: Vec::new(),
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
            return Err(format!(
                "GPU service client limit ({}) reached",
                self.max_clients
            ));
        }
        if quota_bytes == 0
            || !quota_bytes.is_multiple_of(BLOB_PAGE_SIZE)
            || quota_bytes > shm.len
            || quota_bytes > self.slab_bytes
        {
            return Err(format!(
                "invalid client blob quota {quota_bytes:#x} (shm={:#x}, slab={:#x})",
                shm.len, self.slab_bytes
            ));
        }
        let client_generation = self.next_client_generation;
        if client_generation >= HOST_NVENC_GEN_MIN as u64 {
            return Err(String::from(
                "GPU client generation counter reached reserved host range",
            ));
        }
        self.next_client_generation = client_generation
            .checked_add(1)
            .ok_or_else(|| String::from("GPU client generation counter exhausted"))?;

        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation,
        };
        self.clients.push(ClientSession {
            grant,
            shm,
            quota_bytes,
            used_bytes: 0,
            contexts: Vec::new(),
            blobs: Vec::new(),
            last_fence: 0,
        });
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
            return Err(format!("unsupported virtio-gpu capset {capset_id} (expected Venus=4)"));
        }
        if context_id == 0 {
            return Err(String::from("context_id 0 is reserved"));
        }
        let client = self.client_mut(grant)?;
        if client.contexts.len() >= MAX_CONTEXTS_PER_CLIENT {
            return Err(format!(
                "Venus context limit ({MAX_CONTEXTS_PER_CLIENT}) reached for client"
            ));
        }
        if client.contexts.contains(&context_id) {
            return Err(format!("duplicate Venus context {context_id}"));
        }
        client.contexts.push(context_id);
        Ok(())
    }

    /// Destroys a Venus context after verifying no active mapped blobs remain bound to it.
    pub fn destroy_venus_context(
        &mut self,
        grant: ClientGrant,
        context_id: u32,
    ) -> Result<(), String> {
        let client = self.client_mut(grant)?;
        if client.blobs.iter().any(|b| b.context_id == context_id) {
            return Err(format!(
                "cannot destroy context {context_id} while blobs remain mapped"
            ));
        }
        let pos = client
            .contexts
            .iter()
            .position(|&c| c == context_id)
            .ok_or_else(|| format!("unknown Venus context {context_id}"))?;
        client.contexts.swap_remove(pos);
        Ok(())
    }

    /// Maps one bounded 4 KiB-aligned host-visible blob for `grant` and returns its NPT mapping.
    ///
    /// Rejects stale grants, unknown contexts, wrapped ranges, quota overruns, duplicate resource
    /// IDs, guest SHM overlaps, and any overlap with active, pending-flush, or quarantined
    /// service-slab pages across all clients.
    pub fn map_blob(&mut self, grant: ClientGrant, spec: BlobSpec) -> Result<BlobMapping, String> {
        if spec.resource_id == 0 {
            return Err(String::from("resource_id 0 is reserved"));
        }
        if spec.size == 0
            || !spec.size.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.guest_offset.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.service_offset.is_multiple_of(BLOB_PAGE_SIZE)
        {
            return Err(format!(
                "blob resource {} offsets/size must be non-zero and 4 KiB aligned",
                spec.resource_id
            ));
        }

        let guest_end = spec
            .guest_offset
            .checked_add(spec.size)
            .ok_or_else(|| String::from("guest blob offset + size wraps u64"))?;
        let service_end = spec
            .service_offset
            .checked_add(spec.size)
            .ok_or_else(|| String::from("service slab offset + size wraps u64"))?;
        if service_end > self.slab_bytes {
            return Err(format!(
                "service slab range {:#x}..{:#x} exceeds slab {:#x}",
                spec.service_offset, service_end, self.slab_bytes
            ));
        }
        let guest_range = spec.guest_offset..guest_end;
        let service_range = spec.service_offset..service_end;

        // Validate against all clients' active blobs, pending flushes, and quarantined slabs first.
        if self.service_range_is_unavailable(&service_range) {
            return Err(format!(
                "service slab range {:#x}..{:#x} overlaps an active, pending-flush, or quarantined region",
                service_range.start, service_range.end
            ));
        }
        if self.pending_flushes.iter().any(|p| {
            p.grant == grant && ranges_overlap(&guest_range, &p.guest_range)
        }) {
            return Err(format!(
                "guest SHM range {:#x}..{:#x} awaits NPT TLB flush confirmation",
                guest_range.start, guest_range.end
            ));
        }
        if self.quarantined_slabs.iter().any(|q| {
            q.grant == grant && ranges_overlap(&guest_range, &(q.guest_offset..q.guest_offset + q.size))
        }) {
            return Err(format!(
                "guest SHM range {:#x}..{:#x} is permanently quarantined for this client",
                guest_range.start, guest_range.end
            ));
        }

        let client = self.client_mut(grant)?;
        if !client.contexts.contains(&spec.context_id) {
            return Err(format!("unknown Venus context {}", spec.context_id));
        }
        if client.blobs.len() >= MAX_BLOBS_PER_CLIENT {
            return Err(format!(
                "mapped blob limit ({MAX_BLOBS_PER_CLIENT}) reached for client"
            ));
        }
        if guest_end > client.shm.len {
            return Err(format!(
                "guest SHM range {:#x}..{:#x} exceeds SHM window {:#x}",
                guest_range.start, guest_range.end, client.shm.len
            ));
        }
        let new_used = client
            .used_bytes
            .checked_add(spec.size)
            .ok_or_else(|| String::from("client blob byte accounting overflow"))?;
        if new_used > client.quota_bytes {
            return Err(format!(
                "client blob quota exceeded ({new_used:#x} > {:#x})",
                client.quota_bytes
            ));
        }
        if client.blobs.iter().any(|b| b.resource_id == spec.resource_id) {
            return Err(format!("duplicate blob resource {}", spec.resource_id));
        }
        if client
            .blobs
            .iter()
            .any(|b| ranges_overlap(&guest_range, &(b.guest_offset..b.guest_offset + b.size)))
        {
            return Err(format!(
                "guest SHM range {:#x}..{:#x} overlaps an existing client mapping",
                guest_range.start, guest_range.end
            ));
        }

        let guest_gpa = client
            .shm
            .guest_base
            .checked_add(spec.guest_offset)
            .ok_or_else(|| String::from("guest GPA wraps u64"))?;

        let mapped_after_fence = client.last_fence;
        client.used_bytes = new_used;
        client.blobs.push(ActiveBlob {
            resource_id: spec.resource_id,
            context_id: spec.context_id,
            guest_offset: spec.guest_offset,
            service_offset: spec.service_offset,
            size: spec.size,
            mapped_after_fence,
        });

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
        let client = self.client_mut(grant)?;
        let pos = client
            .blobs
            .iter()
            .position(|b| b.resource_id == resource_id)
            .ok_or_else(|| format!("unknown blob resource {resource_id}"))?;
        let blob = client.blobs.swap_remove(pos);
        client.used_bytes -= blob.size;
        let guest_gpa = client.shm.guest_base + blob.guest_offset;
        let rev_id = self.alloc_revocation_id()?;

        self.pending_flushes.push(PendingFlush {
            revocation_id: rev_id,
            grant,
            guest_range: blob.guest_offset..(blob.guest_offset + blob.size),
            service_range: blob.service_offset..(blob.service_offset + blob.size),
        });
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
            return Err(format!(
                "non-monotonic fence {fence_id} (last={})",
                client.last_fence
            ));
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
            return Err(String::from("present surface dimensions must be non-zero"));
        }
        let min_stride = width
            .checked_mul(4)
            .ok_or_else(|| String::from("present surface width overflows RGBA8 stride"))?;
        if stride < min_stride {
            return Err(format!("stride {stride} smaller than RGBA8 row {min_stride}"));
        }
        let frame_bytes = (stride as u64)
            .checked_mul(height as u64)
            .ok_or_else(|| String::from("present surface byte size overflows u64"))?;

        let client = self.client(grant)?;
        if fence_id == 0 || fence_id > client.last_fence {
            return Err(format!(
                "present fence {fence_id} has not completed (last={})",
                client.last_fence
            ));
        }
        let blob = client
            .blobs
            .iter()
            .find(|b| b.resource_id == resource_id)
            .ok_or_else(|| format!("present resource {resource_id} is not mapped for client"))?;
        if fence_id <= blob.mapped_after_fence {
            return Err(format!(
                "present fence {fence_id} predates resource {resource_id} mapping generation (mapped_after={})",
                blob.mapped_after_fence
            ));
        }
        if frame_bytes > blob.size {
            return Err(format!(
                "present frame {frame_bytes:#x} exceeds mapped blob size {:#x}",
                blob.size
            ));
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
        let pos = self
            .clients
            .iter()
            .position(|c| c.grant == grant)
            .ok_or_else(|| String::from("stale or unknown GPU client grant"))?;
        self.check_revocation_headroom(self.clients[pos].blobs.len())?;
        let client = self.clients.swap_remove(pos);
        self.retire_session_blobs(client)
    }

    /// Restarts the GPU-service VM: bumps `service_generation`, revokes every active client into
    /// `PendingFlush`, and preserves all permanently quarantined slab ranges.
    pub fn restart_service(&mut self) -> Result<Vec<BlobUnmap>, String> {
        let next_gen = self
            .service_generation
            .checked_add(1)
            .ok_or_else(|| String::from("GPU service generation counter exhausted"))?;
        let total_blobs: usize = self.clients.iter().map(|c| c.blobs.len()).sum();
        self.check_revocation_headroom(total_blobs)?;
        self.service_generation = next_gen;

        let drained: Vec<ClientSession> = core::mem::take(&mut self.clients);
        let mut unmaps = Vec::new();
        for session in drained {
            unmaps.extend(self.retire_session_blobs(session)?);
        }
        Ok(unmaps)
    }

    /// Confirms that NPT entries for `revocation_id` were removed and TLBs flushed, releasing the
    /// backing service-slab pages for recycling.
    pub fn confirm_revocation_flushed(&mut self, revocation_id: RevocationId) -> Result<(), String> {
        let pos = self
            .pending_flushes
            .iter()
            .position(|p| p.revocation_id == revocation_id)
            .ok_or_else(|| format!("unknown or already retired revocation {:?}", revocation_id))?;
        self.pending_flushes.swap_remove(pos);
        Ok(())
    }

    /// Permanently quarantines the service-slab pages of `revocation_id` when NPT flush or DMA
    /// drain could not be confirmed; these pages can never be recycled until host reboot.
    pub fn quarantine_revocation(
        &mut self,
        revocation_id: RevocationId,
        reason: BlobQuarantineReason,
    ) -> Result<QuarantinedSlab, String> {
        let pos = self
            .pending_flushes
            .iter()
            .position(|p| p.revocation_id == revocation_id)
            .ok_or_else(|| format!("unknown or already retired revocation {:?}", revocation_id))?;
        let pending = self.pending_flushes.swap_remove(pos);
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
            .ok_or_else(|| String::from("GPU revocation counter exhausted"))?;
        Ok(())
    }

    fn alloc_revocation_id(&mut self) -> Result<RevocationId, String> {
        let id = self.next_revocation_id;
        self.next_revocation_id = id
            .checked_add(1)
            .ok_or_else(|| String::from("GPU revocation counter exhausted"))?;
        Ok(RevocationId(id))
    }

    fn retire_session_blobs(&mut self, session: ClientSession) -> Result<Vec<BlobUnmap>, String> {
        let mut out = Vec::with_capacity(session.blobs.len());
        for blob in session.blobs {
            let rev_id = self.alloc_revocation_id()?;
            self.pending_flushes.push(PendingFlush {
                revocation_id: rev_id,
                grant: session.grant,
                guest_range: blob.guest_offset..(blob.guest_offset + blob.size),
                service_range: blob.service_offset..(blob.service_offset + blob.size),
            });
            out.push(BlobUnmap {
                revocation_id: rev_id,
                grant: session.grant,
                resource_id: blob.resource_id,
                guest_gpa: session.shm.guest_base + blob.guest_offset,
                service_offset: blob.service_offset,
                size: blob.size,
            });
        }
        Ok(out)
    }

    fn client(&self, grant: ClientGrant) -> Result<&ClientSession, String> {
        if grant.service_generation != self.service_generation {
            return Err(String::from("stale GPU service generation grant"));
        }
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .ok_or_else(|| String::from("stale or unknown GPU client grant"))
    }

    fn client_mut(&mut self, grant: ClientGrant) -> Result<&mut ClientSession, String> {
        if grant.service_generation != self.service_generation {
            return Err(String::from("stale GPU service generation grant"));
        }
        self.clients
            .iter_mut()
            .find(|c| c.grant == grant)
            .ok_or_else(|| String::from("stale or unknown GPU client grant"))
    }

    fn service_range_is_unavailable(&self, candidate: &Range<u64>) -> bool {
        if self.clients.iter().any(|c| {
            c.blobs
                .iter()
                .any(|b| ranges_overlap(candidate, &(b.service_offset..b.service_offset + b.size)))
        }) {
            return true;
        }
        if self
            .pending_flushes
            .iter()
            .any(|p| ranges_overlap(candidate, &p.service_range))
        {
            return true;
        }
        self.quarantined_slabs
            .iter()
            .any(|q| ranges_overlap(candidate, &(q.service_offset..q.service_offset + q.size)))
    }
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
