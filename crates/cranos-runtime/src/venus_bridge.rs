//! Non-blocking cooperative VirtIO-GPU 1.2 Venus (`capset 4`) multi-client bridge state machine
//! (Option A, Milestone 4b).
//!
//! Sits between `N` isolated Linux app guests' `virtio-mmio` GPU devices (`0xD000_3000`,
//! `VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_RESOURCE_BLOB | VIRTIO_GPU_F_CONTEXT_INIT`, VirtIO 1.2
//! `SHM` aperture) and the single on-demand Linux GPU-service micro-VM's framed control stream
//! (`0xD000_5000`, `cranos_gpu_service.c`).
//!
//! Architectural invariants:
//! - **Zero blocking / zero nested `VMRUN`**: guest descriptors stay pending until the GPU-service
//!   VM processes its framed request on its own cooperative scheduler turn and returns a reply.
//! - **Per-VM NPT ownership**: every `MAP_BLOB` / `UNMAP_BLOB` emits explicit [`GuestNptAction`]
//!   items that the hypervisor applies strictly to that app guest's own `NptTable` at a `VMEXIT`
//!   boundary before pushing the used descriptor.
//! - **Two-phase revocation**: host physical backing pages stay blocked in
//!   [`GrantedBlobPageTable`] (`PendingUnmapAck`) across `UNMAP_BLOB`, `RESOURCE_UNREF`, client
//!   exit, or worker crash until [`VenusBridge::confirm_guest_npt_unmapped`] confirms NPT unmap +
//!   TLB flush (or permanently quarantined via [`VenusBridge::quarantine_guest_npt_unmap`]).
//! - **Parking**: a closed guest can leave its worker in the service. Its saved memory names the
//!   worker with a [`CardToken`] that works one time. See [`VenusBridge::park`].
//! - **Fault containment**: `WireStatus::WorkerDead` revokes only the crashed client's grant and
//!   completes its pending requests with `VIRTIO_GPU_RESP_ERR_UNSPEC`; sibling guests continue
//!   rendering uninterrupted.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU64;
use core::ops::Range;

use crate::container_shaders::{self, ShaderLink};
use crate::gpu_protocol::displays::{self, DisplayInventory};
use crate::gpu_protocol::{
    AllocHostSlotResp, CLIENT_FLAG_EVENT_FIRST, CLIENT_FLAG_FENCE_READY,
    CLIENT_FLAG_RENDERER_DRAIN, CLIENT_FLAG_SUBMIT_FENCED, ClientOpenResp, CreateBlobReq,
    FenceEvent, FenceSubmissionLedger, Frame, FrameDecoder, FrameRef, GrantedBlobPageTable,
    HelloResp, MAX_FENCED_COMMAND, MAX_PAYLOAD, MapBlobResp, Opcode, ServiceBackingRegions,
    WireStatus, pack_confirm_revocation, pack_create_blob, pack_ctx_create_hdr, pack_display_copy,
    pack_fence_prefix, pack_map_blob, pack_pair_u32, pack_submit_cmd_hdr,
    validate_host_slot_pfn_runs, validate_submit_fenced, validate_user_client_gen,
    write_frame_chunks_vec,
};
use crate::gpu_service::{
    BLOB_PAGE_SIZE, BlobCacheMode, ClientGrant, HOST_CARD_GEN, MAX_BLOBS_PER_CLIENT,
    MAX_CONTEXTS_PER_CLIENT, RevocationId, ShmWindow, VIRTIO_GPU_CAPSET_VENUS,
    host_nvenc_channel_gen,
};
use crate::npt_plan::NptSpan;

mod parking;

pub use parking::{Attach, CardToken, ParkedCard};

/// The token of an answer that belongs to no descriptor of the guest.
pub const NO_DESCRIPTOR: u16 = u16::MAX;

/// VirtIO-GPU control command opcodes (Linux UAPI `include/uapi/linux/virtio_gpu.h`).
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
pub const VIRTIO_GPU_CMD_GET_CAPSET_INFO: u32 = 0x0108;
pub const VIRTIO_GPU_CMD_GET_CAPSET: u32 = 0x0109;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB: u32 = 0x010C;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
pub const VIRTIO_GPU_CMD_SET_SCANOUT_BLOB: u32 = 0x010D;
pub const VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE: u32 = 2;
pub const VIRTIO_GPU_CMD_CTX_CREATE: u32 = 0x0200;
pub const VIRTIO_GPU_CMD_CTX_DESTROY: u32 = 0x0201;
pub const VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE: u32 = 0x0202;
pub const VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE: u32 = 0x0203;
pub const VIRTIO_GPU_CMD_SUBMIT_3D: u32 = 0x0207;
pub const VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB: u32 = 0x0208;
pub const VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB: u32 = 0x0209;

/// VirtIO-GPU response codes.
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_OK_CAPSET_INFO: u32 = 0x1102;
pub const VIRTIO_GPU_RESP_OK_CAPSET: u32 = 0x1103;
pub const VIRTIO_GPU_RESP_OK_MAP_INFO: u32 = 0x1106;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
pub const VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
pub const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
pub const VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID: u32 = 0x1204;
pub const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

/// VirtIO-GPU header flags.
pub const VIRTIO_GPU_FLAG_FENCE: u32 = 1 << 0;
pub const VIRTIO_GPU_FLAG_INFO_RING_IDX: u32 = 1 << 1;

/// VirtIO-GPU blob memory domain for Venus (`VIRTIO_GPU_BLOB_MEM_HOST3D`).
pub const VIRTIO_GPU_BLOB_MEM_HOST3D: u32 = 0x0002;
/// Maximum VirtIO-GPU `controlq` request header size.
pub const CTRL_HDR_BYTES: usize = 24;
/// Maximum simultaneous in-flight VirtIO-GPU controlq requests per guest client.
pub const MAX_PENDING_PER_CLIENT: usize = 64;
/// Minimum interval between cooperative `OP_POLL_FENCES` retries for a client with waiting fences.
pub const FENCE_POLL_INTERVAL_NS: u64 = 200_000;

/// VirtIO-GPU MMIO device configuration registers (`0x100..=0x110`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioGpuConfig {
    pub num_scanouts: u32,
    pub num_capsets: u32,
    pub blob_alignment: u32,
}

impl VirtioGpuConfig {
    /// Headless Venus render-node configuration (`num_scanouts = 0`, `num_capsets = 1`).
    pub const fn venus_headless() -> Self {
        Self {
            num_scanouts: 0,
            num_capsets: 1,
            blob_alignment: BLOB_PAGE_SIZE as u32,
        }
    }

    pub const fn venus_default() -> Self {
        Self {
            num_scanouts: 1,
            num_capsets: 1,
            blob_alignment: BLOB_PAGE_SIZE as u32,
        }
    }

    /// Only the service-backed device can consume display blobs.
    pub const fn for_venus_client(local_only: bool, advertise_output: bool) -> Self {
        if advertise_output && !local_only {
            Self::venus_default()
        } else {
            Self::venus_headless()
        }
    }

    pub const fn read_mmio_reg(self, off: u32) -> u32 {
        match off {
            0x100 | 0x104 => 0, // events_read / events_clear
            0x108 => self.num_scanouts,
            0x10C => self.num_capsets,
            0x110 => self.blob_alignment,
            _ => 0,
        }
    }
}

/// NPT transition that the hypervisor must apply to a specific app guest's `NptTable` before
/// pushing the associated `virtio-gpu` used descriptor (or after closing a crashed client).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuestNptAction {
    Map(Vec<NptSpan>),
    Unmap {
        revocation_id: RevocationId,
        guest_range: Range<u64>,
    },
}

/// Completed VirtIO-GPU `controlq` descriptor ready to be written back to the owning app guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCompletion {
    /// VirtIO descriptor head token passed into [`VenusBridge::submit_guest_cmd`].
    pub token: u16,
    /// Exact VirtIO-GPU response bytes to write into the guest's device-writable descriptor.
    pub reply: Vec<u8>,
    /// Optional NPT map or unmap action to apply to this guest's `NptTable` BEFORE `push_used`.
    pub npt_action: Option<GuestNptAction>,
}

#[derive(Clone, Copy, Debug)]
struct CtrlHdr {
    cmd_type: u32,
    flags: u32,
    fence_id: u64,
    ctx_id: u32,
    ring_idx: u8,
}

impl CtrlHdr {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < CTRL_HDR_BYTES {
            return None;
        }
        Some(Self {
            cmd_type: read_u32(bytes, 0),
            flags: read_u32(bytes, 4),
            fence_id: read_u64(bytes, 8),
            ctx_id: read_u32(bytes, 16),
            ring_idx: bytes[20],
        })
    }

    fn write_reply_header(self, resp_type: u32, dst: &mut [u8]) {
        dst[0..4].copy_from_slice(&resp_type.to_le_bytes());
        dst[4..8].copy_from_slice(
            &(self.flags & (VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX)).to_le_bytes(),
        );
        dst[8..16].copy_from_slice(&self.fence_id.to_le_bytes());
        dst[16..20].copy_from_slice(&self.ctx_id.to_le_bytes());
        dst[20] = self.ring_idx;
        dst[21..24].fill(0);
    }

    fn into_inline_reply(self, resp_type: u32, extra: &[u8], cap: usize) -> InlineReply {
        let total = (CTRL_HDR_BYTES + extra.len()).min(cap);
        let mut hdr_buf = [0u8; CTRL_HDR_BYTES];
        self.write_reply_header(resp_type, &mut hdr_buf);
        if total <= 32 {
            let mut bytes = [0u8; 32];
            let hdr_take = total.min(CTRL_HDR_BYTES);
            bytes[..hdr_take].copy_from_slice(&hdr_buf[..hdr_take]);
            if total > CTRL_HDR_BYTES {
                let extra_take = total - CTRL_HDR_BYTES;
                bytes[CTRL_HDR_BYTES..total].copy_from_slice(&extra[..extra_take]);
            }
            InlineReply::Inline {
                len: total as u8,
                bytes,
            }
        } else {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(&hdr_buf);
            let extra_take = total - CTRL_HDR_BYTES;
            out.extend_from_slice(&extra[..extra_take]);
            InlineReply::Heap(out)
        }
    }
}

#[derive(Clone, Debug)]
enum InlineReply {
    Inline { len: u8, bytes: [u8; 32] },
    Heap(Vec<u8>),
}

impl InlineReply {
    const fn empty() -> Self {
        Self::Inline {
            len: 0,
            bytes: [0u8; 32],
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, bytes } => &bytes[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Inline { len, bytes } => bytes[..usize::from(len)].to_vec(),
            Self::Heap(v) => v,
        }
    }
}

#[derive(Clone, Debug)]
struct ReadyEntry {
    token: u16,
    reply: InlineReply,
    npt_action: Option<GuestNptAction>,
}

/// Generic live backing-blob identity exposed for sibling services (such as hardware video
/// encoders) that need immutable ownership and incarnation checks without coupling to Venus
/// internals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceInfo {
    /// Monotonic incarnation assigned when this `(ClientGrant, resource_id)` was created.
    pub incarnation: u64,
    /// Authoritative byte size of the live backing blob.
    pub size: u64,
}

#[derive(Clone, Debug)]
struct BlobResource {
    resource_id: u32,
    incarnation: u64,
    size: u64,
    create_seq: u64,
    shareable: bool,
    mapped: Option<MappedBlobState>,
}

#[derive(Clone, Copy, Debug)]
struct DisplayBinding {
    resource_id: u32,
    create_seq: u64,
    width: u32,
    height: u32,
    pitch: u32,
}

impl DisplayBinding {
    // Only complete dedicated images at offset zero. The producer must
    // release external ownership before flushing. Copy the whole image
    // even when a guest reports partial damage.
    fn bind(client: &ClientState, req: &[u8]) -> Result<Option<Self>, u32> {
        if req.len() < 96 || read_u32(req, 40) != 0 {
            return Err(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        }
        let resource_id = read_u32(req, 44);
        if resource_id == 0 {
            return Ok(None);
        }
        let blob = client
            .resources
            .iter()
            .find(|r| r.resource_id == resource_id)
            .ok_or(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID)?;
        let width = read_u32(req, 48);
        let height = read_u32(req, 52);
        let pitch = read_u32(req, 64);
        if !blob.shareable
            || !matches!(read_u32(req, 56), 1 | 2)
            || !(1..=4096).contains(&width)
            || !(1..=2160).contains(&height)
            || !(4 * width..=65536).contains(&pitch)
            || !pitch.is_multiple_of(4)
            || u64::from(height) * u64::from(pitch) > blob.size
            || read_u64(req, 24) != 0
            || read_u32(req, 32) != width
            || read_u32(req, 36) != height
            || req[68..96].iter().any(|&b| b != 0)
        {
            return Err(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        }
        Ok(Some(Self {
            resource_id,
            create_seq: blob.create_seq,
            width,
            height,
            pitch,
        }))
    }

    fn accepts(self, client: &ClientState, req: &[u8]) -> bool {
        req.len() >= 48
            && read_u32(req, 40) == self.resource_id
            && (1..=self.width.saturating_sub(read_u32(req, 24))).contains(&read_u32(req, 32))
            && (1..=self.height.saturating_sub(read_u32(req, 28))).contains(&read_u32(req, 36))
            && client
                .resources
                .iter()
                .any(|r| r.resource_id == self.resource_id && r.create_seq == self.create_seq)
    }
}

#[derive(Clone, Debug)]
struct MappedBlobState {
    guest_offset: u64,
    guest_gpa: u64,
    mapping_generation: u64,
}

#[derive(Clone, Debug)]
enum PendingKind {
    GetCapset,
    CtxCreate {
        ctx_id: u32,
    },
    CtxDestroy {
        ctx_id: u32,
    },
    CtxResource {
        attach: bool,
    },
    Submit3d {
        fence: Option<(u32, u32, u64)>, // (ctx_id, ring_idx, service_fence_id)
        started_ns: u64,
    },
    DisplayCopy,
    CreateBlob {
        shareable: bool,
        resource_id: u32,
        size: u64,
    },
    MapBlob {
        resource_id: u32,
        guest_offset: u64,
        guest_gpa: u64,
        size: u64,
        mapping_generation: u64,
        trusted_backing_bounds: Range<u64>,
    },
    UnrefResource,
}

#[derive(Clone, Debug)]
struct PendingServiceOp {
    seq: u64,
    grant: ClientGrant,
    token: u16,
    hdr: CtrlHdr,
    resp_cap: usize,
    kind: PendingKind,
}

#[derive(Clone, Debug)]
struct WaitingFenceCompletion {
    grant: ClientGrant,
    ctx_id: u32,
    ring_idx: u32,
    service_fence_id: u64,
    create_fence_seq: u64,
    opcode: Opcode,
    started_ns: u64,
    acknowledged: bool,
    token: u16,
    hdr: CtrlHdr,
    resp_cap: usize,
}

#[derive(Clone, Debug)]
struct PendingUnmapNotify {
    revocation_id: RevocationId,
    grant: ClientGrant,
    resource_id: u32,
    pin_id: u64,
    guest_range: Range<u64>,
    unref_after: bool,
}

impl PendingUnmapNotify {
    fn action(&self) -> GuestNptAction {
        GuestNptAction::Unmap {
            revocation_id: self.revocation_id,
            guest_range: self.guest_range.clone(),
        }
    }
}

#[derive(Clone, Debug)]
enum QueuedCmdBytes {
    Inline { len: u8, bytes: [u8; 64] },
    Heap(Vec<u8>),
}

impl QueuedCmdBytes {
    fn from_slice(src: &[u8]) -> Self {
        if src.len() <= 64 {
            let mut bytes = [0u8; 64];
            bytes[..src.len()].copy_from_slice(src);
            Self::Inline {
                len: src.len() as u8,
                bytes,
            }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, bytes } => &bytes[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Debug)]
struct QueuedGuestCmd {
    token: u16,
    req_bytes: QueuedCmdBytes,
    resp_cap: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CancelProbe {
    Off,
    Unmap,
    PendingUnmap(RevocationId),
    Display,
    PendingDisplay(u64),
}

/// The scheduler observes this state before it drops a diagnostic guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelHit {
    Unmap(RevocationId),
    Display {
        seq: u64,
        copies: u64,
        renderer_pending: bool,
    },
}

/// Per-generation host observations. Times include transport and scheduling.
/// An acknowledgement alone does not mean that the GPU finished.
#[derive(Clone, Copy, Debug, Default)]
pub struct FenceStats {
    pub fused: u64,
    pub split: u64,
    pub empty: u64,
    pub polls: u64,
    pub notifications: u64,
    pub acknowledgements: u64,
    pub ack_ns: u64,
    pub retired: u64,
    pub retire_ns: u64,
    pub max_retire_ns: u64,
    pub dequeued: u64,
    pub dequeue_ns: u64,
    pub max_dequeue_ns: u64,
}

#[derive(Clone, Debug)]
struct ClientState {
    cancel_probe: CancelProbe,
    display_copies: u64,
    grant: ClientGrant,
    shm: ShmWindow,
    quota_bytes: u64,
    used_bytes: u64,
    scanout_w: u32,
    scanout_h: u32,
    opened: bool,
    dead: bool,
    fence_ready: bool,
    submit_fenced: bool,
    event_first: bool,
    fence_stats: FenceStats,
    poll_fences_inflight: Option<u64>,
    last_fence_poll_ns: Option<u64>,
    waiting_fence_count: usize,
    contexts: Vec<u32>,
    resources: Vec<BlobResource>,
    display: Option<DisplayBinding>,
    place: parking::Place,
    pending_count: usize,
    queued_cmds: VecDeque<QueuedGuestCmd>,
    ready: VecDeque<(ReadyEntry, Option<u64>)>,
    /// The service keeps the compiled shaders of this container.
    container: Option<NonZeroU64>,
}

/// The container of a new worker, for its compiled shaders.
#[derive(Clone, Copy, Debug)]
pub struct Container<'a> {
    /// A temporary start has no number.
    pub number: NonZeroU64,
    /// The stored files. The service takes them only for the first worker of the container.
    pub shaders: Option<&'a [u8]>,
}

impl ClientState {
    fn complete_entry(
        &mut self,
        token: u16,
        reply: InlineReply,
        npt_action: Option<GuestNptAction>,
    ) {
        self.ready.push_back((
            ReadyEntry {
                token,
                reply,
                npt_action,
            },
            None,
        ));
    }
}

/// Only the supervisor can observe both worker exit and final unpin. This
/// acknowledgement never substitutes for a PCI DMA drain or console recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererDrain {
    Legacy,
    Available,
    Waiting { start_ns: u64, seq: Option<u64> },
    Confirmed,
    Rejected,
    TimedOut,
}

/// Bound a missing reply, including time spent on any late MAP response.
pub const RENDERER_DRAIN_TIMEOUT_NS: u64 = 1_000_000_000;

struct TxStream {
    buf: Vec<u8>,
    head: usize,
}

impl TxStream {
    const fn new() -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
        }
    }

    fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }

    fn is_empty(&self) -> bool {
        self.head >= self.buf.len()
    }

    fn write_frame(
        &mut self,
        opcode: Opcode,
        status_or_flags: u32,
        client_generation: u32,
        seq: u64,
        chunks: &[&[u8]],
    ) -> Result<(), String> {
        if self.head > 0 {
            let unread = self.buf.len() - self.head;
            if unread == 0 {
                self.buf.clear();
                self.head = 0;
            } else if self.head >= unread || self.buf.len() >= 65_536 {
                self.buf.copy_within(self.head.., 0);
                self.buf.truncate(unread);
                self.head = 0;
            }
        }
        write_frame_chunks_vec(
            &mut self.buf,
            opcode,
            status_or_flags,
            client_generation,
            seq,
            chunks,
        )
    }

    fn write_request(
        &mut self,
        opcode: Opcode,
        client_generation: u32,
        seq: u64,
        chunks: &[&[u8]],
    ) -> Result<(), String> {
        self.write_frame(opcode, 0, client_generation, seq, chunks)
    }

    fn drain_into(&mut self, dst: &mut [u8]) -> usize {
        let avail = &self.buf[self.head..];
        let take = avail.len().min(dst.len());
        if take == 0 {
            return 0;
        }
        dst[..take].copy_from_slice(&avail[..take]);
        self.head += take;
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        }
        take
    }
}

/// Borrowed scanout geometry `(width, height, pitch)` and pinned host-RAM physical ranges.
pub type DisplayScanoutReady<'a> = ((u32, u32, u32), &'a [Range<u64>]);

/// Cooperative multi-client VirtIO-GPU Venus bridge orchestrating `N` app guests over one
/// framed GPU-service micro-VM byte stream.
pub struct VenusBridge {
    max_clients: usize,
    service_generation: u64,
    next_client_generation: u32,
    next_seq: u64,
    next_mapping_generation: u64,
    next_resource_incarnation: u64,
    display_copies: u64,
    fence_clock: fn() -> u64,
    service_fence_polls: u64,
    fence_notifications: u64,
    next_revocation_id: u64,
    backing_regions: ServiceBackingRegions,
    hello: Option<HelloResp>,
    display_query: Option<u64>,
    displays: Option<DisplayInventory>,
    display_modeset_seq: Option<u64>,
    display_modeset_result: Option<Result<Option<DisplayInventory>, String>>,
    display_scanout_setup_seq: Option<u64>,
    display_scanout_expected_bytes: u64,
    display_scanout_dims: (u32, u32, u32),
    display_scanout_ranges: Option<Vec<Range<u64>>>,
    display_scanout_blit_seq: Option<u64>,
    renderer_drain: RendererDrain,
    page_table: GrantedBlobPageTable,
    fences: FenceSubmissionLedger,
    clients: Vec<ClientState>,
    inflight_ops: Vec<PendingServiceOp>,
    waiting_fences: Vec<WaitingFenceCompletion>,
    pending_unmaps: Vec<PendingUnmapNotify>,
    invalidated_resources: Vec<(ClientGrant, u32)>,
    shaders: ShaderLink,
    tx_queue: TxStream,
    rx_decoder: FrameDecoder,
    last_error: Option<String>,
}

impl VenusBridge {
    /// Creates a new bridge bound to `backing_regions` for up to `max_clients` isolated guests.
    pub fn new(backing_regions: ServiceBackingRegions, max_clients: usize) -> Result<Self, String> {
        if max_clients == 0 {
            return Err(String::from("max_clients must be at least 1"));
        }
        let mut bridge = Self {
            max_clients,
            service_generation: 1,
            next_client_generation: 1,
            next_seq: 1,
            next_mapping_generation: 1,
            next_resource_incarnation: 1,
            display_copies: 0,
            fence_clock: || 0,
            service_fence_polls: 0,
            fence_notifications: 0,
            next_revocation_id: 1,
            backing_regions,
            hello: None,
            display_query: None,
            displays: None,
            display_modeset_seq: None,
            display_modeset_result: None,
            display_scanout_setup_seq: None,
            display_scanout_expected_bytes: 0,
            display_scanout_dims: (0, 0, 0),
            display_scanout_ranges: None,
            display_scanout_blit_seq: None,
            renderer_drain: RendererDrain::Legacy,
            page_table: GrantedBlobPageTable::new(),
            fences: FenceSubmissionLedger::new(),
            clients: Vec::new(),
            inflight_ops: Vec::new(),
            waiting_fences: Vec::new(),
            pending_unmaps: Vec::new(),
            invalidated_resources: Vec::new(),
            shaders: ShaderLink::default(),
            tx_queue: TxStream::new(),
            rx_decoder: FrameDecoder::new(),
            last_error: None,
        };
        let seq = bridge.alloc_seq();
        bridge.display_query = Some(seq);
        bridge
            .tx_queue
            .write_request(Opcode::Hello, 0, seq, &[displays::QUERY])?;
        Ok(bridge)
    }

    /// Returns the live backing-blob identity for `(grant, resource_id)` if the client is alive
    /// and currently owns that resource.
    pub fn live_resource_info(&self, grant: ClientGrant, resource_id: u32) -> Option<ResourceInfo> {
        let client = self.clients.iter().find(|c| c.grant == grant && !c.dead)?;
        let res = client
            .resources
            .iter()
            .find(|r| r.resource_id == resource_id)?;
        Some(ResourceInfo {
            incarnation: res.incarnation,
            size: res.size,
        })
    }

    /// Drains `(grant, resource_id)` pairs invalidated by `RESOURCE_UNREF`, client death, or
    /// client close since the previous call.
    pub fn drain_invalidated_resources(&mut self) -> Vec<(ClientGrant, u32)> {
        core::mem::take(&mut self.invalidated_resources)
    }

    /// Drains invalidated `(grant, resource_id)` pairs into `dst` while retaining internal buffer
    /// capacity for zero-allocation steady-state `RESOURCE_UNREF` cycles.
    pub fn drain_invalidated_resources_into(&mut self, dst: &mut Vec<(ClientGrant, u32)>) {
        dst.append(&mut self.invalidated_resources);
    }

    /// The service may start before it answers the optional inventory query.
    pub fn displays(&self) -> Option<&DisplayInventory> {
        self.displays.as_ref()
    }

    /// Returns `true` when a `HELLO` display-inventory refresh query is currently in flight.
    pub const fn has_pending_display_query(&self) -> bool {
        self.display_query.is_some()
    }

    /// Enqueues a live `HELLO` display-inventory refresh query once the service is ready.
    pub fn request_display_refresh(&mut self) -> Result<bool, String> {
        if self.hello.is_none() || self.display_query.is_some() {
            return Ok(false);
        }
        let seq = self.alloc_seq();
        self.display_query = Some(seq);
        self.tx_queue
            .write_request(Opcode::Hello, 0, seq, &[displays::QUERY])?;
        Ok(true)
    }

    /// Requests a persistent DRM/KMS mode change on a physical connector owned by the GPU service.
    #[expect(clippy::too_many_arguments)]
    pub fn request_display_set_mode(
        &mut self,
        connector_type: u32,
        connector_index: u32,
        width: u32,
        height: u32,
        millihz: u32,
        enable: bool,
        layout_bits: u32,
    ) -> Result<u64, String> {
        let mut payload = [0u8; 24];
        payload[0..4].copy_from_slice(&connector_type.to_le_bytes());
        payload[4..8].copy_from_slice(&connector_index.to_le_bytes());
        payload[8..12].copy_from_slice(&width.to_le_bytes());
        payload[12..16].copy_from_slice(&height.to_le_bytes());
        payload[16..20].copy_from_slice(&millihz.to_le_bytes());
        let flags = u32::from(enable) | ((layout_bits & 3) << 1);
        payload[20..24].copy_from_slice(&flags.to_le_bytes());
        let seq = self.alloc_seq();
        self.display_modeset_seq = Some(seq);
        self.display_modeset_result = None;
        self.tx_queue
            .write_request(Opcode::DisplaySetMode, 0, seq, &[&payload])?;
        Ok(seq)
    }

    /// Consumes the completed `DisplaySetMode` result once the GPU service replies.
    pub fn take_display_modeset_result(
        &mut self,
    ) -> Option<Result<Option<DisplayInventory>, String>> {
        self.display_modeset_result.take()
    }

    /// Requests a pinned WB host-RAM scanout source buffer so live CranOS desktop pixels can be
    /// blitted into every active DRM dumb framebuffer (`eDP-1`, `HDMI-A-1`, etc.).
    pub fn request_display_scanout_setup(
        &mut self,
        width: u32,
        height: u32,
        pitch: u32,
    ) -> Result<u64, String> {
        if width == 0 || height == 0 || pitch < width.saturating_mul(4) {
            return Err(String::from("invalid display scanout geometry"));
        }
        let raw_bytes = u64::from(pitch).saturating_mul(u64::from(height));
        let expected_bytes = (raw_bytes + 4095) & !4095u64;
        let mut payload = [0u8; 16];
        payload[0..4].copy_from_slice(&width.to_le_bytes());
        payload[4..8].copy_from_slice(&height.to_le_bytes());
        payload[8..12].copy_from_slice(&pitch.to_le_bytes());
        let seq = self.alloc_seq();
        self.display_scanout_setup_seq = Some(seq);
        self.display_scanout_expected_bytes = expected_bytes;
        self.display_scanout_dims = (width, height, pitch);
        self.display_scanout_ranges = None;
        self.display_scanout_blit_seq = None;
        self.tx_queue
            .write_request(Opcode::DisplayScanoutSetup, 0, seq, &[&payload])?;
        Ok(seq)
    }

    pub fn display_scanout_ready(&self) -> Option<DisplayScanoutReady<'_>> {
        self.display_scanout_ranges
            .as_deref()
            .map(|r| (self.display_scanout_dims, r))
    }

    /// Appends a compact read-only JSON status object for this bridge into `out` without clearing
    /// `out`, allocating zero heap memory when `out` has capacity.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"service_ready\":");
        out.push_str(if self.hello.is_some() {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"service_generation\":");
        push_dec_u64(out, self.service_generation);
        out.push_str(",\"active_clients\":");
        push_dec_u64(out, self.clients.len() as u64);
        out.push_str(",\"max_clients\":");
        push_dec_u64(out, self.max_clients as u64);
        out.push_str(",\"inflight_ops\":");
        push_dec_u64(out, self.inflight_ops.len() as u64);
        out.push_str(",\"waiting_fences\":");
        push_dec_u64(out, self.waiting_fences.len() as u64);
        out.push_str(",\"pending_unmaps\":");
        push_dec_u64(out, self.pending_unmaps.len() as u64);
        out.push_str(",\"tx_bytes\":");
        push_dec_u64(out, self.tx_queue.len() as u64);
        out.push_str(",\"display_copies\":");
        push_dec_u64(out, self.display_copies);
        out.push('}');
    }

    /// Writes a compact read-only JSON status object for this bridge into `out` after clearing it.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    pub const fn display_scanout_setup_inflight(&self) -> bool {
        self.display_scanout_setup_seq.is_some()
    }

    pub const fn display_scanout_blit_inflight(&self) -> bool {
        self.display_scanout_blit_seq.is_some()
    }

    /// Notifies the GPU service to blit the updated scanout source buffer to all active DRM CRTCs.
    pub fn request_display_scanout_blit(&mut self) -> Result<u64, String> {
        if self.display_scanout_ranges.is_none() || self.display_scanout_blit_seq.is_some() {
            return Err(String::from("display scanout blit unavailable"));
        }
        let seq = self.alloc_seq();
        self.display_scanout_blit_seq = Some(seq);
        self.tx_queue
            .write_request(Opcode::DisplayScanoutBlit, 0, seq, &[])?;
        Ok(seq)
    }

    /// Returns cached GPU-service `HELLO` capability info once the service handshake completes.
    pub const fn hello(&self) -> Option<HelloResp> {
        self.hello
    }

    /// Returns `true` once the GPU-service VM completed its `HELLO` handshake.
    pub const fn is_service_ready(&self) -> bool {
        self.hello.is_some()
    }

    /// Resolves a contiguous slice of a live Venus mapping in service RAM into caller buffer
    /// `out` with zero steady-state allocations.
    pub fn mapped_ram_into(
        &self,
        grant: ClientGrant,
        address: u64,
        bytes: usize,
        mut translate: impl FnMut(u64) -> Option<(u64, u64)>,
        out: &mut Vec<Range<u64>>,
    ) -> Option<()> {
        out.clear();
        let end = address.checked_add(bytes as u64)?;
        if bytes == 0 || end > 1 << 47 || !self.is_client_ready(grant) {
            return None;
        }
        let ram = &self.backing_regions;
        let ram_end = ram.service_ram_hpa.checked_add(ram.service_ram_bytes)?;
        let mut expected = None;
        let mut va = address;
        while va < end {
            let len = (end - va).min(BLOB_PAGE_SIZE - va % BLOB_PAGE_SIZE);
            let (gpa, hpa) = translate(va)?;
            let host_end = hpa.checked_add(len)?;
            if hpa < ram.service_ram_hpa
                || host_end > ram_end
                || va % BLOB_PAGE_SIZE != gpa % BLOB_PAGE_SIZE
                || va % BLOB_PAGE_SIZE != hpa % BLOB_PAGE_SIZE
            {
                out.clear();
                return None;
            }
            let pin = self.page_table.live_pin(grant, gpa, hpa, len)?;
            if expected.is_some_and(|next| next != (pin, gpa)) {
                out.clear();
                return None;
            }
            expected = Some((pin, gpa.checked_add(len)?));
            if let Some(last) = out.last_mut().filter(|r| r.end == hpa) {
                last.end = host_end;
            } else {
                out.push(hpa..host_end);
            }
            va += len;
        }
        Some(())
    }

    /// Resolve a contiguous slice of a single live Venus mapping in service
    /// RAM. Reject BAR1, stale pins and holes before the caller reads any byte.
    /// The caller keeps the bridge locked and the guest stopped through the copy.
    pub fn mapped_ram(
        &self,
        grant: ClientGrant,
        address: u64,
        bytes: usize,
        translate: impl FnMut(u64) -> Option<(u64, u64)>,
    ) -> Option<Vec<Range<u64>>> {
        let mut regions = Vec::new();
        self.mapped_ram_into(grant, address, bytes, translate, &mut regions)
            .map(|()| regions)
    }

    /// Number of currently registered app-guest clients.
    pub fn active_client_count(&self) -> usize {
        self.clients.len()
    }

    /// Completed GPU copies. This counter says nothing about physical scanout.
    pub fn display_copies(&self) -> u64 {
        self.display_copies
    }

    /// Returns `true` when the GPU-service micro-VM requires cooperative scheduling ticks:
    /// during startup handshake, whenever control frames or GPU fences are pending, or while any
    /// running app guest holds a live Venus client (which communicates via lockless SHM rings
    /// without touching `0xD000_5000`). A parked client does not ask for anything.
    pub fn needs_service_poll(&self) -> bool {
        !self.is_service_ready()
            || self.has_service_tx()
            || matches!(self.renderer_drain, RendererDrain::Waiting { .. })
            || !self.inflight_ops.is_empty()
            || self.has_waiting_fences()
            || self.clients.iter().any(|c| !c.place.is_parked())
    }

    /// Number of in-flight service control ops awaiting a reply from the GPU-service VM.
    pub fn inflight_op_count(&self) -> usize {
        self.inflight_ops.len()
    }

    /// Total number of guest commands currently waiting in per-client ordered FIFO queues.
    pub fn queued_cmd_count(&self) -> usize {
        self.clients.iter().map(|c| c.queued_cmds.len()).sum()
    }

    /// Pending host->service control stream byte count waiting to drain onto `0xD000_5000`.
    pub fn service_tx_len(&self) -> usize {
        self.tx_queue.len()
    }

    /// Takes the most recent bridge-level service error detail for kernel diagnostics.
    pub fn take_last_error(&mut self) -> Option<String> {
        self.last_error.take()
    }

    /// Total number of completed VirtIO-GPU responses waiting to be popped by app guests.
    pub fn ready_completion_count(&self) -> usize {
        self.clients.iter().map(|c| c.ready.len()).sum()
    }

    /// Returns `true` when completed VirtIO-GPU responses or NPT unmaps await delivery to `grant`.
    pub fn has_guest_ready_completions(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_some_and(|c| !c.ready.is_empty())
    }

    /// Returns `true` when at least one fenced `SUBMIT_3D` awaits GPU fence retirement.
    pub fn has_waiting_fences(&self) -> bool {
        !self.waiting_fences.is_empty()
    }

    /// Keep the dedicated service CPU independent of desktop refreshes.
    /// Both callers use the same per-client deadline and outstanding request.
    pub fn prepare_service_read(&mut self, now_ns: u64) -> Result<bool, String> {
        let n = self.poll_waiting_fences_paced(now_ns, FENCE_POLL_INTERVAL_NS)?;
        self.service_fence_polls = self.service_fence_polls.saturating_add(n as u64);
        Ok(self.has_service_tx())
    }

    /// Supply the host monotonic clock for optional latency measurements.
    pub fn set_fence_clock(&mut self, clock: fn() -> u64) {
        self.fence_clock = clock;
    }

    pub fn fence_stats(&self, grant: ClientGrant) -> Option<FenceStats> {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .map(|c| c.fence_stats)
    }

    /// Valid unsolicited batches from the owning renderer.
    pub fn fence_notifications(&self) -> u64 {
        self.fence_notifications
    }

    /// Number of polls scheduled by the service CPU without a desktop pass.
    pub fn service_fence_polls(&self) -> u64 {
        self.service_fence_polls
    }

    /// Enqueues at most one `OP_POLL_FENCES` per live client that currently has pending fences.
    ///
    /// Called cooperatively by the hypervisor scheduler so asynchronous RTX draws complete
    /// without flooding the GPU-service control stream.
    pub fn poll_waiting_fences(&mut self) -> Result<usize, String> {
        self.poll_waiting_fences_paced(0, 0)
    }

    /// Enqueues at most one `OP_POLL_FENCES` per live client with pending fences, spacing retries
    /// by at least `min_interval_ns`. An event-first worker gets one interval to
    /// send the first notification. New submissions cannot extend that deadline.
    pub fn poll_waiting_fences_paced(
        &mut self,
        now_ns: u64,
        min_interval_ns: u64,
    ) -> Result<usize, String> {
        let mut polled = 0usize;
        for idx in 0..self.clients.len() {
            let client = &mut self.clients[idx];
            if client.dead || !client.opened {
                continue;
            }
            if client.waiting_fence_count == 0 {
                client.last_fence_poll_ns = None;
                continue;
            }
            if client.poll_fences_inflight.is_some() {
                continue;
            }
            if client.event_first && min_interval_ns > 0 && client.last_fence_poll_ns.is_none() {
                client.last_fence_poll_ns = Some(now_ns);
                continue;
            }
            if min_interval_ns > 0
                && let Some(last) = client.last_fence_poll_ns
                && now_ns.saturating_sub(last) < min_interval_ns
            {
                continue;
            }
            let grant = client.grant;
            let client_gen = grant.client_generation as u32;
            let seq = self.alloc_seq();
            self.tx_queue
                .write_request(Opcode::PollFences, client_gen, seq, &[])?;
            let client = &mut self.clients[idx];
            client.poll_fences_inflight = Some(seq);
            client.fence_stats.polls += 1;
            client.last_fence_poll_ns = Some(now_ns);
            polled += 1;
        }
        Ok(polled)
    }

    /// Run only after the last lease has closed and its NPT actions have finished.
    pub fn begin_renderer_drain(&mut self, now_ns: u64) {
        if !self.clients.is_empty() || self.renderer_drain != RendererDrain::Available {
            return;
        }
        self.renderer_drain = RendererDrain::Waiting {
            start_ns: now_ns,
            seq: None,
        };
        self.queue_renderer_drain();
    }

    pub const fn renderer_drain(&self) -> RendererDrain {
        self.renderer_drain
    }

    /// Timeouts are terminal. A late success must never turn one into a clean exit.
    pub fn waiting_for_renderers(&mut self, now_ns: u64) -> bool {
        let RendererDrain::Waiting { start_ns, .. } = self.renderer_drain else {
            return false;
        };
        if now_ns.saturating_sub(start_ns) >= RENDERER_DRAIN_TIMEOUT_NS {
            self.renderer_drain = RendererDrain::TimedOut;
            return false;
        }
        true
    }

    fn queue_renderer_drain(&mut self) {
        let RendererDrain::Waiting {
            start_ns,
            seq: None,
        } = self.renderer_drain
        else {
            return;
        };
        // close_client retains outstanding MAPs. A late successful reply
        // appends a CONFIRM_REVOCATION that must precede the final request.
        // The service also hands out the compiled shaders before its end.
        if !self.inflight_ops.is_empty() || self.shaders.is_moving() {
            return;
        }
        let seq = self.alloc_seq();
        self.renderer_drain = if self.pending_unmaps.is_empty()
            && self.pending_unmap_span_count() == 0
            && self.active_page_span_count() == 0
            && self
                .tx_queue
                .write_request(Opcode::RendererDrain, 0, seq, &[])
                .is_ok()
        {
            RendererDrain::Waiting {
                start_ns,
                seq: Some(seq),
            }
        } else {
            RendererDrain::Rejected
        };
    }

    /// Marks the entire GPU-service micro-VM dead (e.g. unexpected VM exit/crash), failing all
    /// live clients and emitting `GuestNptAction::Unmap` for every mapped blob.
    pub fn mark_service_dead(&mut self) {
        if matches!(self.renderer_drain, RendererDrain::Waiting { .. }) {
            self.renderer_drain = RendererDrain::Rejected;
        }
        for idx in 0..self.clients.len() {
            if !self.clients[idx].dead {
                let grant = self.clients[idx].grant;
                self.mark_client_dead(grant);
            }
        }
        // No late MAP replies or supervisor pins survive service exit.
        self.inflight_ops.clear();
    }

    /// Returns `true` when framed bytes are queued to transmit to the GPU-service VM (`0xD000_5000`).
    pub fn has_service_tx(&self) -> bool {
        !self.tx_queue.is_empty()
    }

    /// Drains up to `max_bytes` of framed request bytes for the GPU-service VM's RX virtqueue.
    pub fn drain_service_tx(&mut self, max_bytes: usize) -> Vec<u8> {
        let take = self.tx_queue.len().min(max_bytes);
        let mut out = alloc::vec![0u8; take];
        let written = self.drain_service_tx_into(&mut out);
        out.truncate(written);
        out
    }

    /// Copies up to `dst.len()` queued request bytes directly into `dst` without allocating.
    pub fn drain_service_tx_into(&mut self, dst: &mut [u8]) -> usize {
        self.tx_queue.drain_into(dst)
    }

    /// Opens a new isolated app-guest client grant and enqueues `OP_CLIENT_OPEN` to the GPU service.
    pub fn register_client(
        &mut self,
        shm: ShmWindow,
        quota_bytes: u64,
        scanout_w: u32,
        scanout_h: u32,
    ) -> Result<ClientGrant, String> {
        self.register_container(shm, quota_bytes, scanout_w, scanout_h, None)
    }

    /// Asks for the compiled shaders of the next container whose worker ended.
    fn take_shaders(&mut self) -> Result<(), String> {
        let seq = self.alloc_seq();
        match self.shaders.next_request(seq) {
            Some(request) => self.tx_queue.write_request(Opcode::ShadersTake, 0, seq, &[&request]),
            None => Ok(()),
        }
    }

    /// The service has the files of this container from an earlier worker.
    pub fn knows_container(&self, container: NonZeroU64) -> bool {
        self.shaders.knows(container)
    }

    /// The compiled shaders of a container after the end of its worker.
    pub fn take_ready_shaders(&mut self) -> Option<(NonZeroU64, Vec<u8>)> {
        self.shaders.take_ready()
    }

    /// The compiled shaders of a container can still arrive.
    pub fn waits_for_shaders(&self) -> bool {
        self.shaders.is_busy() || self.clients.iter().any(|client| client.container.is_some())
    }

    /// The same for a guest of a known container. The service keeps the compiled shaders of a container for its
    /// next start. `None` stands for a start that must leave nothing.
    pub fn register_container(
        &mut self,
        shm: ShmWindow,
        quota_bytes: u64,
        scanout_w: u32,
        scanout_h: u32,
        container: Option<Container<'_>>,
    ) -> Result<ClientGrant, String> {
        if !matches!(
            self.renderer_drain,
            RendererDrain::Legacy | RendererDrain::Available
        ) {
            return Err(String::from("GPU service is shutting down"));
        }
        if self.clients.len() >= self.max_clients {
            let mut msg = String::with_capacity(48);
            msg.push_str("GPU client limit (");
            push_dec_u64(&mut msg, self.max_clients as u64);
            msg.push_str(") reached");
            return Err(msg);
        }
        if quota_bytes == 0 || !quota_bytes.is_multiple_of(BLOB_PAGE_SIZE) {
            return Err(String::from(
                "client blob quota must be non-zero and 4 KiB aligned",
            ));
        }
        let client_gen = self.next_client_generation;
        if client_gen >= HOST_CARD_GEN {
            return Err(String::from(
                "client_generation reached the reserved range of the host",
            ));
        }
        validate_user_client_gen(client_gen)?;
        self.next_client_generation = self
            .next_client_generation
            .checked_add(1)
            .ok_or_else(|| String::from("client_generation space exhausted"))?;
        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation: client_gen as u64,
        };
        let open_flags =
            CLIENT_FLAG_FENCE_READY | CLIENT_FLAG_SUBMIT_FENCED | CLIENT_FLAG_EVENT_FIRST;
        if let Some(Container { number, shaders }) = container
            && self.shaders.opens(number)
            && let Some(shaders) = shaders
        {
            for (place, bytes) in container_shaders::parts(number, shaders) {
                let seq = self.alloc_seq();
                self.tx_queue.write_request(Opcode::ShadersGive, 0, seq, &[&place, bytes])?;
            }
        }
        let seq = self.alloc_seq();
        let number = container.map(|container| container.number.get().to_le_bytes());
        let request = number.as_ref().map_or(&[][..], |bytes| &bytes[..]);
        self.tx_queue
            .write_frame(Opcode::ClientOpen, open_flags, client_gen, seq, &[request])?;
        self.clients.push(ClientState {
            grant,
            shm,
            quota_bytes,
            used_bytes: 0,
            scanout_w: scanout_w.max(64),
            scanout_h: scanout_h.max(64),
            opened: false,
            dead: false,
            fence_ready: false,
            submit_fenced: false,
            event_first: false,
            fence_stats: FenceStats::default(),
            poll_fences_inflight: None,
            last_fence_poll_ns: None,
            waiting_fence_count: 0,
            contexts: Vec::new(),
            resources: Vec::new(),
            display: None,
            place: parking::Place::Guest,
            pending_count: 0,
            queued_cmds: VecDeque::new(),
            ready: VecDeque::new(),
            cancel_probe: CancelProbe::Off,
            display_copies: 0,
            container: container.map(|container| container.number),
        });
        Ok(grant)
    }

    fn has_live_sibling(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .any(|c| c.grant != grant && c.opened && !c.dead)
    }

    /// Opt one disposable guest into cancellation on its own next explicit
    /// UNMAP_BLOB. The scheduler must check for a hit after each guest poll.
    pub fn arm_unmap_probe(&mut self, grant: ClientGrant) -> bool {
        self.arm_probe(grant, CancelProbe::Unmap)
    }

    /// A display cancellation requires a sibling with at least one confirmed
    /// copy. Only this guest can request its own cancellation.
    pub fn arm_display_probe(&mut self, grant: ClientGrant) -> bool {
        self.drawing_sibling(grant) && self.arm_probe(grant, CancelProbe::Display)
    }

    fn drawing_sibling(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .any(|c| c.grant != grant && c.opened && !c.dead && c.display_copies != 0)
    }

    fn arm_probe(&mut self, grant: ClientGrant, probe: CancelProbe) -> bool {
        if !self.has_live_sibling(grant) {
            return false;
        }
        let Some(c) = self.clients.iter_mut().find(|c| c.grant == grant) else {
            return false;
        };
        if !c.opened || c.dead || c.cancel_probe != CancelProbe::Off {
            return false;
        }
        c.cancel_probe = probe;
        true
    }

    /// This count belongs to one open renderer generation. A failed or stale
    /// reply cannot advance the client counter.
    pub fn client_display_copies(&self, grant: ClientGrant) -> Option<u64> {
        self.clients
            .iter()
            .find(|c| c.grant == grant && c.opened && !c.dead)
            .map(|c| c.display_copies)
    }

    /// Report an outstanding revocation or a display FLUSH after the first
    /// confirmed copy. A fast service can reply before the scheduler runs.
    /// In that case the bridge holds the guest reply instead.
    pub fn pending_probe(&self, grant: ClientGrant) -> Option<CancelHit> {
        let c = self
            .clients
            .iter()
            .find(|c| c.grant == grant && c.opened && !c.dead)?;
        let copies = c.display_copies;
        match c.cancel_probe {
            CancelProbe::PendingUnmap(id) => self
                .pending_unmaps
                .iter()
                .any(|u| u.grant == grant && u.revocation_id == id)
                .then_some(CancelHit::Unmap(id)),
            CancelProbe::PendingDisplay(seq) => Some(CancelHit::Display {
                seq,
                copies,
                renderer_pending: false,
            }),
            CancelProbe::Display if copies != 0 && self.drawing_sibling(grant) => {
                let op = self
                    .inflight_ops
                    .iter()
                    .find(|op| op.grant == grant && matches!(op.kind, PendingKind::DisplayCopy))?;
                Some(CancelHit::Display {
                    seq: op.seq,
                    copies,
                    renderer_pending: true,
                })
            }
            _ => None,
        }
    }

    /// Returns whether `grant`'s isolated worker in the GPU-service VM has completed `CLIENT_OPEN`.
    pub fn is_client_ready(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_some_and(|c| c.opened && !c.dead)
    }

    /// Returns whether `grant` was marked dead (worker crashed or timed out).
    pub fn is_client_dead(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_none_or(|c| c.dead)
    }

    /// Submits one VirtIO-GPU `controlq` request from app guest `grant`.
    ///
    /// Never blocks: either pushes an immediate local completion to `ready` or enqueues a framed
    /// GPU-service request on `tx_queue`.
    pub fn submit_guest_cmd(
        &mut self,
        grant: ClientGrant,
        token: u16,
        req_bytes: &[u8],
        resp_cap: usize,
    ) -> Result<(), String> {
        let Some(hdr) = CtrlHdr::parse(req_bytes) else {
            return Err(String::from("truncated VirtIO-GPU controlq header"));
        };
        if resp_cap < CTRL_HDR_BYTES {
            return Err(String::from(
                "VirtIO-GPU response descriptor smaller than 24 bytes",
            ));
        }
        let client_idx = self
            .clients
            .iter()
            .position(|c| c.grant == grant)
            .ok_or_else(|| String::from("unknown GPU client grant"))?;
        if self.clients[client_idx].place.is_parked() {
            return Err(String::from("the card of this guest is parked"));
        }
        if self.clients[client_idx].dead {
            self.push_immediate_reply(client_idx, token, hdr, VIRTIO_GPU_RESP_ERR_UNSPEC, resp_cap);
            return Ok(());
        }
        let total_pending =
            self.clients[client_idx].pending_count + self.clients[client_idx].queued_cmds.len();
        if total_pending >= MAX_PENDING_PER_CLIENT {
            self.push_immediate_reply(
                client_idx,
                token,
                hdr,
                VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY,
                resp_cap,
            );
            return Ok(());
        }
        if !self.clients[client_idx].queued_cmds.is_empty()
            || self.client_has_state_barrier(client_idx)
            || (is_teardown_cmd(hdr.cmd_type) && self.client_has_inflight_op(grant))
        {
            self.clients[client_idx]
                .queued_cmds
                .push_back(QueuedGuestCmd {
                    token,
                    req_bytes: QueuedCmdBytes::from_slice(req_bytes),
                    resp_cap,
                });
            return Ok(());
        }
        self.dispatch_guest_cmd(client_idx, grant, token, hdr, req_bytes, resp_cap)
    }

    fn client_has_inflight_op(&self, grant: ClientGrant) -> bool {
        self.inflight_ops.iter().any(|op| op.grant == grant)
    }

    fn client_has_state_barrier(&self, client_idx: usize) -> bool {
        let client = &self.clients[client_idx];
        let grant = client.grant;
        matches!(client.cancel_probe, CancelProbe::PendingDisplay(_))
            || self.pending_unmaps.iter().any(|u| u.grant == grant)
            || self.inflight_ops.iter().any(|op| {
                op.grant == grant
                    && matches!(
                        op.kind,
                        PendingKind::CtxCreate { .. }
                            | PendingKind::CtxDestroy { .. }
                            // A later direct fence must not overtake a legacy submit
                            // that still needs its CREATE_FENCE request.
                            | PendingKind::Submit3d { fence: Some(_), .. }
                            | PendingKind::CreateBlob { .. }
                            | PendingKind::MapBlob { .. }
                            | PendingKind::DisplayCopy
                            | PendingKind::UnrefResource
                    )
            })
    }

    fn drain_client_queue(&mut self, grant: ClientGrant) -> Result<(), String> {
        while let Some(client_idx) = self.clients.iter().position(|c| c.grant == grant) {
            if self.clients[client_idx].dead || self.client_has_state_barrier(client_idx) {
                break;
            }
            let Some(next_teardown) = self.clients[client_idx]
                .queued_cmds
                .front()
                .and_then(|cmd| CtrlHdr::parse(cmd.req_bytes.as_slice()))
                .map(|hdr| is_teardown_cmd(hdr.cmd_type))
            else {
                break;
            };
            if next_teardown && self.client_has_inflight_op(grant) {
                break;
            }
            let Some(cmd) = self.clients[client_idx].queued_cmds.pop_front() else {
                break;
            };
            let req_slice = cmd.req_bytes.as_slice();
            let Some(hdr) = CtrlHdr::parse(req_slice) else {
                continue;
            };
            self.dispatch_guest_cmd(client_idx, grant, cmd.token, hdr, req_slice, cmd.resp_cap)?;
        }
        Ok(())
    }

    fn dispatch_guest_cmd(
        &mut self,
        client_idx: usize,
        grant: ClientGrant,
        token: u16,
        hdr: CtrlHdr,
        req_bytes: &[u8],
        resp_cap: usize,
    ) -> Result<(), String> {
        match hdr.cmd_type {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                let w = self.clients[client_idx].scanout_w;
                let h = self.clients[client_idx].scanout_h;
                // 16 pmodes x 24 bytes = 384 bytes; pmode[0] = (rect{0,0,w,h}, enabled=1, flags=0).
                let mut extra = [0u8; 16 * 24];
                extra[8..12].copy_from_slice(&w.to_le_bytes());
                extra[12..16].copy_from_slice(&h.to_le_bytes());
                extra[16..20].copy_from_slice(&1u32.to_le_bytes());
                let reply =
                    hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_DISPLAY_INFO, &extra, resp_cap);
                self.clients[client_idx].complete_entry(token, reply, None);
                Ok(())
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO => {
                if req_bytes.len() < 32 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let idx = read_u32(req_bytes, 24);
                let Some(hello) = self.hello else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_UNSPEC,
                        resp_cap,
                    );
                    return Ok(());
                };
                if idx != 0 || hello.venus_capset_max_size == 0 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let mut extra = [0u8; 16];
                extra[0..4].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
                extra[4..8].copy_from_slice(&hello.venus_capset_max_ver.to_le_bytes());
                extra[8..12].copy_from_slice(&hello.venus_capset_max_size.to_le_bytes());
                let reply = hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_CAPSET_INFO, &extra, resp_cap);
                self.clients[client_idx].complete_entry(token, reply, None);
                Ok(())
            }
            VIRTIO_GPU_CMD_GET_CAPSET => {
                if req_bytes.len() < 32 || !self.clients[client_idx].opened {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let capset_id = read_u32(req_bytes, 24);
                let capset_ver = read_u32(req_bytes, 28);
                if capset_id != VIRTIO_GPU_CAPSET_VENUS {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let seq = self.alloc_seq();
                let payload = pack_pair_u32(capset_id, capset_ver);
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::GetCapset,
                    Opcode::GetCapset,
                    grant.client_generation as u32,
                    &[&payload],
                )
            }
            VIRTIO_GPU_CMD_CTX_CREATE => {
                if req_bytes.len() < 96 || !self.clients[client_idx].opened {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let ctx_id = hdr.ctx_id;
                let nlen = (read_u32(req_bytes, 24) as usize).min(64);
                let ctx_init = read_u32(req_bytes, 28);
                let capset_id = ctx_init & 0xFF;
                if ctx_id == 0
                    || capset_id != VIRTIO_GPU_CAPSET_VENUS
                    || self.clients[client_idx].contexts.contains(&ctx_id)
                    || self.clients[client_idx].contexts.len() >= MAX_CONTEXTS_PER_CLIENT
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        resp_cap,
                    );
                    return Ok(());
                }
                let name = core::str::from_utf8(&req_bytes[32..32 + nlen]).unwrap_or("venus");
                let inflight_ctxs = self
                    .inflight_ops
                    .iter()
                    .filter(|op| {
                        op.grant == grant && matches!(op.kind, PendingKind::CtxCreate { .. })
                    })
                    .count();
                let dup_inflight_ctx = self.inflight_ops.iter().any(|op| {
                    op.grant == grant
                        && matches!(op.kind, PendingKind::CtxCreate { ctx_id: cid } if cid == ctx_id)
                });
                if dup_inflight_ctx
                    || self.clients[client_idx].contexts.len() + inflight_ctxs
                        >= MAX_CONTEXTS_PER_CLIENT
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        resp_cap,
                    );
                    return Ok(());
                }
                let seq = self.alloc_seq();
                let chdr = pack_ctx_create_hdr(ctx_id, ctx_init, name)?;
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::CtxCreate { ctx_id },
                    Opcode::CtxCreate,
                    grant.client_generation as u32,
                    &[&chdr, name.as_bytes()],
                )
            }
            VIRTIO_GPU_CMD_CTX_DESTROY => {
                let ctx_id = hdr.ctx_id;
                if !self.clients[client_idx].contexts.contains(&ctx_id) {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        resp_cap,
                    );
                    return Ok(());
                }
                self.fences.destroy_context(grant, ctx_id);
                let mut write = 0usize;
                for read in 0..self.waiting_fences.len() {
                    if self.waiting_fences[read].grant == grant
                        && self.waiting_fences[read].ctx_id == ctx_id
                    {
                        let wf = &self.waiting_fences[read];
                        let token = wf.token;
                        let hdr = wf.hdr;
                        let resp_cap = wf.resp_cap;
                        self.clients[client_idx].pending_count =
                            self.clients[client_idx].pending_count.saturating_sub(1);
                        self.clients[client_idx].waiting_fence_count = self.clients[client_idx]
                            .waiting_fence_count
                            .saturating_sub(1);
                        self.push_immediate_reply(
                            client_idx,
                            token,
                            hdr,
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            resp_cap,
                        );
                    } else {
                        if write != read {
                            self.waiting_fences.swap(write, read);
                        }
                        write += 1;
                    }
                }
                self.waiting_fences.truncate(write);
                let seq = self.alloc_seq();
                let payload = ctx_id.to_le_bytes();
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::CtxDestroy { ctx_id },
                    Opcode::CtxDestroy,
                    grant.client_generation as u32,
                    &[&payload],
                )
            }
            VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE | VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE => {
                if req_bytes.len() < 32 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let res_id = read_u32(req_bytes, 24);
                let ok = self.clients[client_idx].contexts.contains(&hdr.ctx_id)
                    && self.clients[client_idx]
                        .resources
                        .iter()
                        .any(|r| r.resource_id == res_id);
                if !ok {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        resp_cap,
                    );
                    return Ok(());
                }
                let attach = hdr.cmd_type == VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE;
                let seq = self.alloc_seq();
                let opcode = if attach {
                    Opcode::CtxAttachResource
                } else {
                    Opcode::CtxDetachResource
                };
                let payload = pack_pair_u32(hdr.ctx_id, res_id);
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::CtxResource { attach },
                    opcode,
                    grant.client_generation as u32,
                    &[&payload],
                )
            }
            VIRTIO_GPU_CMD_SUBMIT_3D => {
                if req_bytes.len() < 32 || !self.clients[client_idx].contexts.contains(&hdr.ctx_id)
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID,
                        resp_cap,
                    );
                    return Ok(());
                }
                let cmd_len = read_u32(req_bytes, 24) as usize;
                if cmd_len > MAX_PAYLOAD - 8
                    || !cmd_len.is_multiple_of(4)
                    || req_bytes.len() < 32 + cmd_len
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let cmd_slice = &req_bytes[32..32 + cmd_len];
                let fence = if (hdr.flags & VIRTIO_GPU_FLAG_FENCE) != 0 && hdr.fence_id != 0 {
                    let ring_idx = if (hdr.flags & VIRTIO_GPU_FLAG_INFO_RING_IDX) != 0 {
                        hdr.ring_idx as u32
                    } else {
                        0
                    };
                    // Bind fence to active context (synthetic resource_id=1, gen=1 for non-present submits).
                    let Ok(svc_fence) =
                        self.fences
                            .record_submit(grant, hdr.ctx_id, ring_idx, hdr.fence_id, 1, 1)
                    else {
                        self.push_immediate_reply(
                            client_idx,
                            token,
                            hdr,
                            VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                            resp_cap,
                        );
                        return Ok(());
                    };
                    Some((hdr.ctx_id, ring_idx, svc_fence))
                } else {
                    None
                };
                let started_ns = if fence.is_some() {
                    (self.fence_clock)()
                } else {
                    0
                };
                let fused = self.clients[client_idx].submit_fenced && cmd_len <= MAX_FENCED_COMMAND;
                if (cmd_len == 0 || fused)
                    && let Some((ctx_id, ring_idx, service_fence_id)) = fence
                {
                    let fseq = self.alloc_seq();
                    let generation = grant.client_generation as u32;
                    let opcode = if cmd_len == 0 {
                        self.clients[client_idx].fence_stats.empty += 1;
                        let prefix = pack_fence_prefix(ctx_id, 0, ring_idx, service_fence_id);
                        self.tx_queue.write_request(
                            Opcode::CreateFence,
                            generation,
                            fseq,
                            &[&prefix],
                        )?;
                        Opcode::CreateFence
                    } else {
                        validate_submit_fenced(ctx_id, service_fence_id, cmd_slice)?;
                        self.clients[client_idx].fence_stats.fused += 1;
                        let prefix = pack_fence_prefix(ctx_id, 0, ring_idx, service_fence_id);
                        self.tx_queue.write_request(
                            Opcode::SubmitFenced,
                            generation,
                            fseq,
                            &[&prefix, cmd_slice],
                        )?;
                        Opcode::SubmitFenced
                    };
                    self.clients[client_idx].pending_count += 1;
                    if self.clients[client_idx].waiting_fence_count == 0 {
                        self.clients[client_idx].last_fence_poll_ns = None;
                    }
                    self.clients[client_idx].waiting_fence_count += 1;
                    self.waiting_fences.push(WaitingFenceCompletion {
                        grant,
                        ctx_id,
                        ring_idx,
                        service_fence_id,
                        create_fence_seq: fseq,
                        opcode,
                        started_ns,
                        acknowledged: false,
                        token,
                        hdr,
                        resp_cap,
                    });
                    return Ok(());
                }
                let seq = self.alloc_seq();
                if fence.is_some() {
                    self.clients[client_idx].fence_stats.split += 1;
                }
                let Ok(submit_hdr) = pack_submit_cmd_hdr(hdr.ctx_id, cmd_slice) else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                };
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::Submit3d { fence, started_ns },
                    Opcode::SubmitCmd,
                    grant.client_generation as u32,
                    &[&submit_hdr, cmd_slice],
                )
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB => {
                if req_bytes.len() < 56 || !self.clients[client_idx].opened {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let res_id = read_u32(req_bytes, 24);
                let blob_mem = read_u32(req_bytes, 28);
                let blob_flags = read_u32(req_bytes, 32);
                let blob_id = read_u64(req_bytes, 40);
                let size = read_u64(req_bytes, 48);
                let (inflight_blobs, inflight_bytes, dup_inflight_res) = self
                    .inflight_ops
                    .iter()
                    .fold((0usize, 0u64, false), |acc, op| {
                        if op.grant == grant
                            && let PendingKind::CreateBlob {
                                resource_id,
                                size: sz,
                                ..
                            } = op.kind
                        {
                            (
                                acc.0 + 1,
                                acc.1.saturating_add(sz),
                                acc.2 || resource_id == res_id,
                            )
                        } else {
                            acc
                        }
                    });
                let c = &self.clients[client_idx];
                if res_id == 0
                    || blob_mem != VIRTIO_GPU_BLOB_MEM_HOST3D
                    || size == 0
                    || !size.is_multiple_of(BLOB_PAGE_SIZE)
                    || dup_inflight_res
                    || c.resources.len() + inflight_blobs >= MAX_BLOBS_PER_CLIENT
                    || c.resources.iter().any(|r| r.resource_id == res_id)
                    || c.used_bytes
                        .checked_add(inflight_bytes)
                        .and_then(|u| u.checked_add(size))
                        .is_none_or(|u| u > c.quota_bytes)
                    || !c.contexts.contains(&hdr.ctx_id)
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let seq = self.alloc_seq();
                let payload = pack_create_blob(CreateBlobReq {
                    res_handle: res_id,
                    ctx_id: hdr.ctx_id,
                    blob_mem,
                    blob_flags,
                    blob_id,
                    size,
                })?;
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::CreateBlob {
                        shareable: blob_flags & VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE != 0,
                        resource_id: res_id,
                        size,
                    },
                    Opcode::CreateBlob,
                    grant.client_generation as u32,
                    &[&payload],
                )
            }
            VIRTIO_GPU_CMD_SET_SCANOUT => {
                // Linux turns off even a blob scanout with the legacy
                // SET_SCANOUT command. Never bind a legacy 2D resource.
                let code = if req_bytes.len() >= 48 && read_u64(req_bytes, 40) == 0 {
                    self.clients[client_idx].display = None;
                    VIRTIO_GPU_RESP_OK_NODATA
                } else {
                    VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
                };
                self.push_immediate_reply(client_idx, token, hdr, code, resp_cap);
                Ok(())
            }
            VIRTIO_GPU_CMD_SET_SCANOUT_BLOB => {
                let code = match DisplayBinding::bind(&self.clients[client_idx], req_bytes) {
                    Ok(binding) => {
                        self.clients[client_idx].display = binding;
                        VIRTIO_GPU_RESP_OK_NODATA
                    }
                    Err(code) => code,
                };
                self.push_immediate_reply(client_idx, token, hdr, code, resp_cap);
                Ok(())
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
                let client = &self.clients[client_idx];
                let Some(b) = client.display.filter(|b| b.accepts(client, req_bytes)) else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                };
                let seq = self.alloc_seq();
                let payload =
                    pack_display_copy(b.resource_id, b.width, b.height, b.pitch, b.create_seq);
                self.enqueue_service_op_chunks(
                    client_idx,
                    seq,
                    token,
                    hdr,
                    resp_cap,
                    PendingKind::DisplayCopy,
                    Opcode::DisplayCopy,
                    grant.client_generation as u32,
                    &[&payload],
                )
            }
            VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB => {
                if req_bytes.len() < 40 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let res_id = read_u32(req_bytes, 24);
                let guest_offset = read_u64(req_bytes, 32);
                let c = &self.clients[client_idx];
                let Some(res) = c.resources.iter().find(|r| r.resource_id == res_id) else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        resp_cap,
                    );
                    return Ok(());
                };
                let size = res.size;
                if res.mapped.is_some()
                    || !guest_offset.is_multiple_of(BLOB_PAGE_SIZE)
                    || guest_offset
                        .checked_add(size)
                        .is_none_or(|end| end > c.shm.len)
                {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let req_range = guest_offset..(guest_offset + size);
                let overlaps_existing = c.resources.iter().any(|r| {
                    r.mapped.as_ref().is_some_and(|m| {
                        let existing = m.guest_offset..(m.guest_offset + r.size);
                        req_range.start < existing.end && existing.start < req_range.end
                    })
                });
                let overlaps_inflight = self.inflight_ops.iter().any(|op| {
                    op.grant == grant
                        && match &op.kind {
                            PendingKind::MapBlob {
                                resource_id: rid,
                                guest_offset: goff,
                                size: sz,
                                ..
                            } => {
                                *rid == res_id
                                    || (req_range.start < (*goff + *sz) && *goff < req_range.end)
                            }
                            _ => false,
                        }
                });
                if overlaps_existing || overlaps_inflight {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                self.request_map(client_idx, token, hdr, resp_cap, res_id, guest_offset, size)
            }
            VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB => {
                if req_bytes.len() < 32 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let res_id = read_u32(req_bytes, 24);
                let Some(res) = self.clients[client_idx]
                    .resources
                    .iter_mut()
                    .find(|r| r.resource_id == res_id)
                else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        resp_cap,
                    );
                    return Ok(());
                };
                let Some(mapped) = res.mapped.take() else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                };
                let size = res.size;
                let action = self.begin_blob_unmap(grant, res_id, mapped, size, false);
                if self.clients[client_idx].cancel_probe == CancelProbe::Unmap {
                    self.clients[client_idx].cancel_probe = CancelProbe::Off;
                    if self.has_live_sibling(grant)
                        && let GuestNptAction::Unmap { revocation_id, .. } = &action
                    {
                        // Leave this command unacknowledged until the scheduler
                        // drops the guest. close_client owns the pending range.
                        self.clients[client_idx].cancel_probe =
                            CancelProbe::PendingUnmap(*revocation_id);
                        return Ok(());
                    }
                }
                let reply = hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], resp_cap);
                self.clients[client_idx].complete_entry(token, reply, Some(action));
                Ok(())
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF => {
                if req_bytes.len() < 32 {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
                        resp_cap,
                    );
                    return Ok(());
                }
                let res_id = read_u32(req_bytes, 24);
                let Some(res_pos) = self.clients[client_idx]
                    .resources
                    .iter()
                    .position(|r| r.resource_id == res_id)
                else {
                    self.push_immediate_reply(
                        client_idx,
                        token,
                        hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        resp_cap,
                    );
                    return Ok(());
                };
                let res = self.clients[client_idx].resources.remove(res_pos);
                if self.clients[client_idx]
                    .display
                    .is_some_and(|b| b.resource_id == res_id)
                {
                    self.clients[client_idx].display = None;
                }
                self.invalidated_resources.push((grant, res.resource_id));
                self.clients[client_idx].used_bytes =
                    self.clients[client_idx].used_bytes.saturating_sub(res.size);
                if let Some(mapped) = res.mapped {
                    // Hold GPU-service UNMAP+UNREF until hypervisor confirms NPT unmap + TLB flush!
                    let action = self.begin_blob_unmap(grant, res_id, mapped, res.size, true);
                    let reply = hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], resp_cap);
                    self.clients[client_idx].complete_entry(token, reply, Some(action));
                    Ok(())
                } else if let Some(pending) = self
                    .pending_unmaps
                    .iter_mut()
                    .find(|u| u.grant == grant && u.resource_id == res_id)
                {
                    // UNMAP_BLOB already emitted NPT revocation; chain UNREF behind it.
                    pending.unref_after = true;
                    let reply = hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], resp_cap);
                    self.clients[client_idx].complete_entry(token, reply, None);
                    Ok(())
                } else {
                    let seq = self.alloc_seq();
                    let payload = res_id.to_le_bytes();
                    self.enqueue_service_op_chunks(
                        client_idx,
                        seq,
                        token,
                        hdr,
                        resp_cap,
                        PendingKind::UnrefResource,
                        Opcode::UnrefResource,
                        grant.client_generation as u32,
                        &[&payload],
                    )
                }
            }
            _ => {
                self.push_immediate_reply(
                    client_idx,
                    token,
                    hdr,
                    VIRTIO_GPU_RESP_ERR_UNSPEC,
                    resp_cap,
                );
                Ok(())
            }
        }
    }

    /// Feeds incoming reply bytes from the GPU-service VM (`0xD000_5000` TX) and processes all
    /// complete decoded frames with zero intermediate payload heap allocations.
    pub fn push_service_rx(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut dec = core::mem::take(&mut self.rx_decoder);
        let res = (|| -> Result<(), String> {
            dec.push_bytes(bytes)?;
            while let Some(()) = dec.try_next_frame(|frame| self.handle_service_frame_ref(frame))? {
            }
            Ok(())
        })();
        self.rx_decoder = dec;
        res
    }

    /// Updates the GPU-service VM's BAR1 `(guest_gpa_range, host_hpa)` mapping after PCI BAR
    /// enumeration or relocation.
    pub fn set_gpu_bar1(&mut self, gpu_bar1: Option<(Range<u64>, u64)>) {
        self.backing_regions.gpu_bar1 = gpu_bar1;
    }

    fn pop_ready_entry(&mut self, grant: ClientGrant) -> Option<ReadyEntry> {
        let client = self.clients.iter_mut().find(|c| c.grant == grant)?;
        let (entry, retired) = client.ready.pop_front()?;
        if let Some(ready_ns) = retired {
            let ns = (self.fence_clock)().saturating_sub(ready_ns);
            let stats = &mut client.fence_stats;
            stats.dequeued += 1;
            stats.dequeue_ns = stats.dequeue_ns.saturating_add(ns);
            stats.max_dequeue_ns = stats.max_dequeue_ns.max(ns);
        }
        Some(entry)
    }

    /// Pops the next completed VirtIO-GPU response (and optional NPT action) ready for `grant`.
    pub fn pop_guest_completion(&mut self, grant: ClientGrant) -> Option<GuestCompletion> {
        let entry = self.pop_ready_entry(grant)?;
        Some(GuestCompletion {
            token: entry.token,
            reply: entry.reply.into_vec(),
            npt_action: entry.npt_action,
        })
    }

    /// Pops the next completed VirtIO-GPU response directly into caller buffer `dst` with zero
    /// heap allocation for standard replies, returning `(token, reply_len, npt_action)`.
    pub fn pop_guest_completion_into(
        &mut self,
        grant: ClientGrant,
        dst: &mut [u8],
    ) -> Option<(u16, usize, Option<GuestNptAction>)> {
        let entry = self.pop_ready_entry(grant)?;
        let src = entry.reply.as_slice();
        let take = src.len().min(dst.len());
        dst[..take].copy_from_slice(&src[..take]);
        Some((entry.token, take, entry.npt_action))
    }

    /// Pops the next completed VirtIO-GPU response into caller-owned `dst` (retaining `dst`'s
    /// capacity for zero steady-state allocations without truncating oversized replies), returning
    /// `(token, npt_action)`.
    pub fn pop_guest_completion_vec(
        &mut self,
        grant: ClientGrant,
        dst: &mut Vec<u8>,
    ) -> Option<(u16, Option<GuestNptAction>)> {
        let entry = self.pop_ready_entry(grant)?;
        dst.clear();
        dst.extend_from_slice(entry.reply.as_slice());
        Some((entry.token, entry.npt_action))
    }

    // The pending record owns the range until confirmation or quarantine. A guest
    // completion can be dropped during teardown, even after the resource was removed.
    fn begin_blob_unmap(
        &mut self,
        grant: ClientGrant,
        resource_id: u32,
        mapped: MappedBlobState,
        size: u64,
        unref_after: bool,
    ) -> GuestNptAction {
        let revocation_id = self.alloc_revocation_id();
        let pin_id = mapped.mapping_generation;
        self.fences.invalidate_mapping(grant, resource_id, pin_id);
        self.page_table
            .begin_unmap(grant, resource_id, pin_id, revocation_id);
        let note = PendingUnmapNotify {
            revocation_id,
            grant,
            resource_id,
            pin_id,
            guest_range: mapped.guest_gpa..(mapped.guest_gpa + size),
            unref_after,
        };
        let action = note.action();
        self.pending_unmaps.push(note);
        action
    }

    fn release_pin(&mut self, grant: ClientGrant, pin_id: u64) -> Result<(), String> {
        let payload = pack_confirm_revocation(pin_id)?;
        let seq = self.alloc_seq();
        self.tx_queue.write_request(
            Opcode::ConfirmRevocation,
            grant.client_generation as u32,
            seq,
            &[&payload],
        )
    }

    /// Confirms that the hypervisor unmapped `revocation_id`'s guest range from the app guest's
    /// `NptTable` and executed `VMCB_TLB_CONTROL = 1` TLB flush.
    ///
    /// Releases the backing physical pages in [`GrantedBlobPageTable`] and enqueues `OP_UNMAP_BLOB`
    /// (plus `OP_UNREF_RESOURCE` if triggered by unref) to the GPU-service VM.
    pub fn confirm_guest_npt_unmapped(
        &mut self,
        revocation_id: RevocationId,
    ) -> Result<(), String> {
        self.page_table.confirm_unmap_ack(revocation_id);
        let Some(pos) = self
            .pending_unmaps
            .iter()
            .position(|u| u.revocation_id == revocation_id)
        else {
            return Ok(());
        };
        let note = self.pending_unmaps.remove(pos);
        // Always send OP_CONFIRM_REVOCATION to the supervisor even after client death/close so
        // the supervisor releases its SCM_RIGHTS-pinned backing only after NPT unmap + TLB flush.
        self.release_pin(note.grant, note.pin_id)?;
        if self.is_client_dead(note.grant) {
            return Ok(());
        }
        let cgen = note.grant.client_generation as u32;
        let res_bytes = note.resource_id.to_le_bytes();
        let seq = self.alloc_seq();
        self.tx_queue
            .write_request(Opcode::UnmapBlob, cgen, seq, &[&res_bytes])?;
        if note.unref_after {
            let seq2 = self.alloc_seq();
            self.tx_queue
                .write_request(Opcode::UnrefResource, cgen, seq2, &[&res_bytes])?;
        }
        self.drain_client_queue(note.grant)?;
        Ok(())
    }

    /// Permanently quarantines `revocation_id`'s host physical pages if NPT unmap/TLB flush failed.
    /// Marks the owning client dead so no queued commands can reuse or alias quarantined state.
    pub fn quarantine_guest_npt_unmap(&mut self, revocation_id: RevocationId) {
        self.page_table.quarantine_unmap(revocation_id);
        let affected_grant = self
            .pending_unmaps
            .iter()
            .find(|u| u.revocation_id == revocation_id)
            .map(|u| u.grant);
        self.pending_unmaps
            .retain(|u| u.revocation_id != revocation_id);
        if let Some(grant) = affected_grant {
            self.mark_client_dead(grant);
        }
    }

    /// Appends all `GuestNptAction::Unmap` actions for closing `grant` into caller-owned `out`
    /// without allocating an intermediate `Vec`.
    pub fn close_client_into(
        &mut self,
        grant: ClientGrant,
        out: &mut Vec<GuestNptAction>,
    ) -> Result<(), String> {
        out.clear();
        let Some(pos) = self.clients.iter().position(|c| c.grant == grant) else {
            return Ok(());
        };
        let client = self.clients.remove(pos);
        self.fences.revoke_grant(grant);
        // A successful MAP reply can still arrive with a newly pinned buffer. Keep
        // its sequence and pin ID until the supervisor replies, even after close.
        self.inflight_ops
            .retain(|op| op.grant != grant || matches!(op.kind, PendingKind::MapBlob { .. }));
        self.waiting_fences.retain(|wf| wf.grant != grant);
        for note in &self.pending_unmaps {
            if note.grant == grant {
                out.push(note.action());
            }
        }
        for res in client.resources {
            self.invalidated_resources.push((grant, res.resource_id));
            if let Some(mapped) = res.mapped {
                out.push(self.begin_blob_unmap(grant, res.resource_id, mapped, res.size, false));
            }
        }
        let seq = self.alloc_seq();
        let cgen = grant.client_generation as u32;
        validate_user_client_gen(cgen)?;
        self.tx_queue
            .write_request(Opcode::ClientClose, cgen, seq, &[])?;
        if let Some(container) = client.container {
            self.shaders.closed(container);
            self.take_shaders()?;
        }
        Ok(())
    }

    /// Closes an app guest cleanly or after crash, revoking its grant, purging its fences,
    /// returning all `GuestNptAction::Unmap` actions that must run on its `NptTable`, and
    /// notifying the GPU-service VM (`OP_CLIENT_CLOSE`).
    pub fn close_client(&mut self, grant: ClientGrant) -> Result<Vec<GuestNptAction>, String> {
        let mut unmaps = Vec::new();
        self.close_client_into(grant, &mut unmaps)?;
        Ok(unmaps)
    }

    pub fn active_page_span_count(&self) -> usize {
        self.page_table.active_span_count()
    }

    pub fn pending_unmap_span_count(&self) -> usize {
        self.page_table.pending_unmap_count()
    }

    pub const fn service_generation(&self) -> u64 {
        self.service_generation
    }

    pub fn backing_regions(&self) -> &ServiceBackingRegions {
        &self.backing_regions
    }

    /// Reserves validated host-RAM spans owned by a reserved host NVENC channel inside the
    /// unified physical page ledger so Venus `MAP_BLOB` and host NVENC slots never alias.
    pub fn reserve_host_slot_spans(
        &mut self,
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
        host_ranges: &[Range<u64>],
    ) -> Result<(), String> {
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| {
            let mut msg = String::with_capacity(44);
            msg.push_str("invalid host NVENC channel ");
            push_dec_u64(&mut msg, channel as u64);
            msg
        })?;
        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation: cgen as u64,
        };
        self.page_table
            .reserve_host_spans(grant, slot_id, slot_generation, host_ranges)
    }

    /// Releases a host NVENC slot's reserved physical spans after `FREE_HOST_SLOT` succeeds.
    pub fn release_host_slot_spans(
        &mut self,
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    ) -> usize {
        let Some(cgen) = host_nvenc_channel_gen(channel) else {
            return 0;
        };
        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation: cgen as u64,
        };
        self.page_table
            .release_host_spans(grant, slot_id, slot_generation)
    }

    /// Keeps other programs away from the pages that `card_link.rs` shares with the card. `None` for `host_ranges`
    /// frees the pages of this memory.
    pub fn card_spans(
        &mut self,
        id: u32,
        host_ranges: Option<&[Range<u64>]>,
    ) -> Result<(), String> {
        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation: HOST_CARD_GEN as u64,
        };
        match host_ranges {
            Some(ranges) => self.page_table.reserve_host_spans(grant, id, 1, ranges),
            None => {
                self.page_table.release_host_spans(grant, id, 1);
                Ok(())
            }
        }
    }

    /// Releases every reserved host NVENC span on GPU-service VM loss before memory reclamation.
    pub fn release_all_host_slot_spans(&mut self) -> usize {
        self.page_table.release_all_host_spans()
    }

    pub fn host_slot_span_count(&self) -> usize {
        self.page_table.host_span_count()
    }

    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        // Reserve bit 63 for sibling control channels multiplexed onto the GPU-service stream.
        let next = s.wrapping_add(1) & !(1u64 << 63);
        self.next_seq = next.max(1);
        s
    }

    fn alloc_mapping_gen(&mut self) -> u64 {
        let g = self.next_mapping_generation;
        self.next_mapping_generation = self.next_mapping_generation.wrapping_add(1).max(1);
        g
    }

    fn alloc_resource_incarnation(&mut self) -> u64 {
        let inc = self.next_resource_incarnation;
        self.next_resource_incarnation = self.next_resource_incarnation.wrapping_add(1).max(1);
        inc
    }

    fn alloc_revocation_id(&mut self) -> RevocationId {
        let id = RevocationId(self.next_revocation_id);
        self.next_revocation_id = self.next_revocation_id.wrapping_add(1).max(1);
        id
    }

    #[expect(clippy::too_many_arguments)]
    fn enqueue_service_op_chunks(
        &mut self,
        client_idx: usize,
        seq: u64,
        token: u16,
        hdr: CtrlHdr,
        resp_cap: usize,
        kind: PendingKind,
        opcode: Opcode,
        client_generation: u32,
        chunks: &[&[u8]],
    ) -> Result<(), String> {
        self.tx_queue
            .write_request(opcode, client_generation, seq, chunks)?;
        let grant = self.clients[client_idx].grant;
        self.clients[client_idx].pending_count += 1;
        self.inflight_ops.push(PendingServiceOp {
            seq,
            grant,
            token,
            hdr,
            resp_cap,
            kind,
        });
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn request_map(
        &mut self,
        client_idx: usize,
        token: u16,
        hdr: CtrlHdr,
        resp_cap: usize,
        resource_id: u32,
        guest_offset: u64,
        size: u64,
    ) -> Result<(), String> {
        let client = &self.clients[client_idx];
        let generation = client.grant.client_generation as u32;
        let guest_gpa = client.shm.guest_base + guest_offset;
        let mapping_generation = self.alloc_mapping_gen();
        // Default trusted backing window spans GPU-service RAM (or BAR1); refined per-blob
        // when supervisor allocation bounds are supplied.
        let trusted_backing_bounds = self.backing_regions.service_ram_hpa
            ..(self.backing_regions.service_ram_hpa + self.backing_regions.service_ram_bytes);
        let seq = self.alloc_seq();
        let payload = pack_map_blob(resource_id, mapping_generation)?;
        self.enqueue_service_op_chunks(
            client_idx,
            seq,
            token,
            hdr,
            resp_cap,
            PendingKind::MapBlob {
                resource_id,
                guest_offset,
                guest_gpa,
                size,
                mapping_generation,
                trusted_backing_bounds,
            },
            Opcode::MapBlob,
            generation,
            &[&payload],
        )
    }

    fn push_immediate_reply(
        &mut self,
        client_idx: usize,
        token: u16,
        hdr: CtrlHdr,
        resp_code: u32,
        resp_cap: usize,
    ) {
        let reply = hdr.into_inline_reply(resp_code, &[], resp_cap);
        self.clients[client_idx].complete_entry(token, reply, None);
    }

    /// Processes a single already-decoded wire [`Frame`] received from the GPU-service VM
    /// without re-serializing or re-decoding it.
    pub fn handle_service_frame(&mut self, frame: Frame) -> Result<(), String> {
        self.handle_service_frame_ref(FrameRef {
            header: frame.header,
            payload: &frame.payload,
        })
    }

    /// Processes one already-decoded borrowed wire frame received from the GPU-service VM
    /// without allocating a `Frame` payload vector.
    pub fn handle_service_frame_ref(&mut self, frame: FrameRef<'_>) -> Result<(), String> {
        let completed_grant = self.handle_service_frame_inner(frame)?;
        if let Some(grant) = completed_grant {
            self.drain_client_queue(grant)?;
        }
        self.queue_renderer_drain();
        Ok(())
    }

    fn handle_service_frame_inner(
        &mut self,
        frame: FrameRef<'_>,
    ) -> Result<Option<ClientGrant>, String> {
        let status =
            WireStatus::from_u32(frame.header.status_or_flags).unwrap_or(WireStatus::Renderer);

        match frame.header.opcode {
            Opcode::Hello => {
                let queried = self.display_query == Some(frame.header.seq)
                    && frame.header.client_generation == 0;
                if queried {
                    self.display_query = None;
                }
                if status == WireStatus::Ok {
                    // Unsolicited startup and legacy replies keep their strict
                    // size. Only our own query can supply the optional tail.
                    if queried && frame.payload.len() > 16 {
                        let (base, tail) = frame.payload.split_at(16);
                        let inventory = DisplayInventory::decode(tail)?;
                        self.hello = Some(HelloResp::decode(base)?);
                        self.displays = Some(inventory);
                    } else {
                        self.hello = Some(HelloResp::decode(frame.payload)?);
                    }
                }
                return Ok(None);
            }
            Opcode::ShadersTake => {
                let next_seq = self.alloc_seq();
                let payload = (status == WireStatus::Ok).then_some(frame.payload);
                if let Some(rest) = self.shaders.answer(frame.header.seq, payload, next_seq) {
                    self.tx_queue.write_request(Opcode::ShadersTake, 0, next_seq, &[&rest])?;
                }
                self.take_shaders()?;
                return Ok(None);
            }
            // Without the stored files the driver compiles again.
            Opcode::ShadersGive => return Ok(None),
            Opcode::ClientOpen => {
                if let Some(c) = self
                    .clients
                    .iter_mut()
                    .find(|c| c.grant.client_generation == frame.header.client_generation as u64)
                {
                    if status == WireStatus::Ok {
                        c.opened = true;
                        if let Ok(resp) = ClientOpenResp::decode(frame.payload) {
                            c.fence_ready = resp.flags & CLIENT_FLAG_FENCE_READY != 0;
                            c.submit_fenced = resp.flags & CLIENT_FLAG_SUBMIT_FENCED != 0;
                            c.event_first =
                                c.fence_ready && resp.flags & CLIENT_FLAG_EVENT_FIRST != 0;
                            if resp.flags & CLIENT_FLAG_RENDERER_DRAIN != 0 {
                                self.renderer_drain = RendererDrain::Available;
                            }
                        }
                    } else {
                        c.dead = true;
                    }
                }
                return Ok(None);
            }
            Opcode::RendererDrain => {
                if let RendererDrain::Waiting { seq: Some(seq), .. } = self.renderer_drain
                    && frame.header.seq == seq
                    && frame.header.client_generation == 0
                {
                    self.renderer_drain = if status == WireStatus::Ok && frame.payload.is_empty() {
                        RendererDrain::Confirmed
                    } else {
                        RendererDrain::Rejected
                    };
                }
                return Ok(None);
            }
            Opcode::DisplaySetMode => {
                if frame.header.client_generation == 0
                    && self.display_modeset_seq == Some(frame.header.seq)
                {
                    self.display_modeset_seq = None;
                    if status == WireStatus::Ok {
                        if !frame.payload.is_empty() {
                            match DisplayInventory::decode(frame.payload) {
                                Ok(inv) => {
                                    self.displays = Some(inv.clone());
                                    self.display_modeset_result = Some(Ok(Some(inv)));
                                }
                                Err(err) => {
                                    self.display_modeset_result = Some(Err(err));
                                }
                            }
                        } else {
                            self.display_modeset_result = Some(Ok(self.displays.clone()));
                        }
                    } else {
                        let mut msg = String::with_capacity(56);
                        msg.push_str("GPU display modeset rejected (status ");
                        msg.push_str(wire_status_name(status));
                        msg.push(')');
                        self.display_modeset_result = Some(Err(msg));
                    }
                }
                return Ok(None);
            }
            Opcode::DisplayScanoutSetup => {
                if frame.header.client_generation == 0
                    && self.display_scanout_setup_seq == Some(frame.header.seq)
                {
                    self.display_scanout_setup_seq = None;
                    if status == WireStatus::Ok
                        && let Ok(resp) = AllocHostSlotResp::decode(frame.payload)
                    {
                        let ram_only = ServiceBackingRegions {
                            service_ram_hpa: self.backing_regions.service_ram_hpa,
                            service_ram_bytes: self.backing_regions.service_ram_bytes,
                            gpu_bar1: None,
                        };
                        if let Ok(ranges) = validate_host_slot_pfn_runs(
                            &ram_only,
                            self.display_scanout_expected_bytes,
                            &resp,
                        ) {
                            self.display_scanout_ranges = Some(ranges);
                        }
                    }
                }
                return Ok(None);
            }
            Opcode::DisplayScanoutBlit => {
                if frame.header.client_generation == 0
                    && self.display_scanout_blit_seq == Some(frame.header.seq)
                {
                    self.display_scanout_blit_seq = None;
                }
                return Ok(None);
            }
            Opcode::ClientClose | Opcode::UnmapBlob | Opcode::ConfirmRevocation => {
                return Ok(None);
            }
            Opcode::FenceReady => {
                // A notification never answers a pending poll. The matching
                // POLL_FENCES reply may still carry other completions.
                if frame.header.seq != 0 || status != WireStatus::Ok || frame.payload.is_empty() {
                    return Ok(None);
                }
                let Some(client) = self.clients.iter_mut().find(|c| {
                    c.grant.client_generation == u64::from(frame.header.client_generation)
                        && c.opened
                        && c.fence_ready
                        && !c.dead
                }) else {
                    return Ok(None);
                };
                let grant = client.grant;
                let Ok(chunks) = FenceEvent::validate_chunks(frame.payload) else {
                    return Ok(None);
                };
                client.fence_stats.notifications += 1;
                self.fence_notifications = self.fence_notifications.saturating_add(1);
                for chunk in chunks {
                    self.retire_fence_event(grant, FenceEvent::from_chunk(chunk));
                }
                return Ok(Some(grant));
            }
            Opcode::SubmitFenced | Opcode::CreateFence | Opcode::PollFences => {
                let h = frame.header;
                let Some(idx) = self.clients.iter().position(|c| {
                    c.grant.client_generation == u64::from(h.client_generation) && !c.dead
                }) else {
                    return Ok(None);
                };
                let grant = self.clients[idx].grant;
                let pending = if h.opcode == Opcode::PollFences {
                    if self.clients[idx].poll_fences_inflight != Some(h.seq) {
                        return Ok(None);
                    }
                    self.clients[idx].poll_fences_inflight = None;
                    None
                } else {
                    let Some(pos) = self.waiting_fences.iter().position(|wf| {
                        wf.grant == grant
                            && wf.create_fence_seq == h.seq
                            && wf.opcode == h.opcode
                            && !wf.acknowledged
                    }) else {
                        return Ok(None);
                    };
                    Some(pos)
                };
                if status == WireStatus::WorkerDead {
                    self.mark_client_dead(grant);
                } else if status == WireStatus::Ok {
                    let chunks = FenceEvent::validate_chunks(frame.payload)?;
                    if let Some(pos) = pending {
                        let wf = &mut self.waiting_fences[pos];
                        wf.acknowledged = true;
                        let stats = &mut self.clients[idx].fence_stats;
                        stats.acknowledgements += 1;
                        let ns = (self.fence_clock)().saturating_sub(wf.started_ns);
                        stats.ack_ns = stats.ack_ns.saturating_add(ns);
                    }
                    for chunk in chunks {
                        self.retire_fence_event(grant, FenceEvent::from_chunk(chunk));
                    }
                } else if let Some(pos) = pending {
                    // A failed submit or fence cannot retire earlier work.
                    let wf = self.waiting_fences.remove(pos);
                    self.fences.cancel_submit(grant, wf.service_fence_id);
                    self.clients[idx].pending_count =
                        self.clients[idx].pending_count.saturating_sub(1);
                    self.clients[idx].waiting_fence_count =
                        self.clients[idx].waiting_fence_count.saturating_sub(1);
                    self.push_immediate_reply(
                        idx,
                        wf.token,
                        wf.hdr,
                        VIRTIO_GPU_RESP_ERR_UNSPEC,
                        wf.resp_cap,
                    );
                }
                return Ok(None);
            }
            _ => {}
        }

        let Some(pos) = self
            .inflight_ops
            .iter()
            .position(|op| op.seq == frame.header.seq)
        else {
            return Ok(None);
        };
        let pending = &self.inflight_ops[pos];
        let Some(client_idx) = self
            .clients
            .iter()
            .position(|c| c.grant == pending.grant && !c.dead)
        else {
            // No NPT mapping was installed. Only the matching service response can
            // retire this operation. A failed MAP did not acquire a supervisor pin.
            if let PendingKind::MapBlob {
                mapping_generation, ..
            } = pending.kind
                && frame.header.opcode == Opcode::MapBlob
                && frame.header.client_generation == pending.grant.client_generation as u32
            {
                let op = self.inflight_ops.remove(pos);
                if status == WireStatus::Ok {
                    self.release_pin(op.grant, mapping_generation)?;
                }
            }
            return Ok(None);
        };
        let op = self.inflight_ops.remove(pos);

        let expected_opcode = match op.kind {
            PendingKind::GetCapset => Opcode::GetCapset,
            PendingKind::CtxCreate { .. } => Opcode::CtxCreate,
            PendingKind::CtxDestroy { .. } => Opcode::CtxDestroy,
            PendingKind::CtxResource { attach: true } => Opcode::CtxAttachResource,
            PendingKind::CtxResource { attach: false } => Opcode::CtxDetachResource,
            PendingKind::Submit3d { .. } => Opcode::SubmitCmd,
            PendingKind::CreateBlob { .. } => Opcode::CreateBlob,
            PendingKind::MapBlob { .. } => Opcode::MapBlob,
            PendingKind::UnrefResource => Opcode::UnrefResource,
            PendingKind::DisplayCopy => Opcode::DisplayCopy,
        };
        let mismatched = frame.header.opcode != expected_opcode
            || frame.header.client_generation != op.grant.client_generation as u32;
        if (mismatched || status != WireStatus::Ok)
            && let PendingKind::Submit3d {
                fence: Some((_, _, id)),
                ..
            } = op.kind
        {
            self.fences.cancel_submit(op.grant, id);
        }
        if mismatched {
            self.clients[client_idx].pending_count =
                self.clients[client_idx].pending_count.saturating_sub(1);
            self.push_immediate_reply(
                client_idx,
                op.token,
                op.hdr,
                VIRTIO_GPU_RESP_ERR_UNSPEC,
                op.resp_cap,
            );
            return Ok(Some(op.grant));
        }

        if status == WireStatus::WorkerDead {
            self.clients[client_idx].pending_count =
                self.clients[client_idx].pending_count.saturating_sub(1);
            self.push_immediate_reply(
                client_idx,
                op.token,
                op.hdr,
                VIRTIO_GPU_RESP_ERR_UNSPEC,
                op.resp_cap,
            );
            self.mark_client_dead(op.grant);
            return Ok(None);
        }

        if status != WireStatus::Ok {
            let dst = self
                .last_error
                .get_or_insert_with(|| String::with_capacity(96));
            dst.clear();
            dst.push_str("op=");
            dst.push_str(opcode_name(frame.header.opcode));
            dst.push_str(" client=");
            push_dec_u64(dst, op.grant.client_generation);
            dst.push_str(" seq=");
            push_dec_u64(dst, frame.header.seq);
            dst.push_str(" service status=");
            dst.push_str(wire_status_name(status));
            match &op.kind {
                PendingKind::MapBlob {
                    resource_id, size, ..
                }
                | PendingKind::CreateBlob {
                    resource_id, size, ..
                } => {
                    dst.push_str(" res=");
                    push_dec_u64(dst, u64::from(*resource_id));
                    dst.push_str(" size=");
                    push_hex_u64(dst, *size);
                }
                _ => {}
            }
            self.clients[client_idx].pending_count =
                self.clients[client_idx].pending_count.saturating_sub(1);
            self.push_immediate_reply(
                client_idx,
                op.token,
                op.hdr,
                VIRTIO_GPU_RESP_ERR_UNSPEC,
                op.resp_cap,
            );
            return Ok(Some(op.grant));
        }

        // Keep `pending_count` accounted for while fenced Submit3d waits on fence retirement.
        let keeps_pending = matches!(op.kind, PendingKind::Submit3d { fence: Some(_), .. });
        if !keeps_pending {
            self.clients[client_idx].pending_count =
                self.clients[client_idx].pending_count.saturating_sub(1);
        }

        match op.kind {
            PendingKind::GetCapset => {
                let reply =
                    op.hdr
                        .into_inline_reply(VIRTIO_GPU_RESP_OK_CAPSET, frame.payload, op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
            PendingKind::CtxCreate { ctx_id } => {
                self.clients[client_idx].contexts.push(ctx_id);
                let reply = op
                    .hdr
                    .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
            PendingKind::CtxDestroy { ctx_id } => {
                self.clients[client_idx].contexts.retain(|&c| c != ctx_id);
                let reply = op
                    .hdr
                    .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
            PendingKind::CtxResource { .. } => {
                let reply = op
                    .hdr
                    .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
            PendingKind::Submit3d { fence, started_ns } => {
                if let Some((ctx_id, ring_idx, service_fence_id)) = fence {
                    let fseq = self.alloc_seq();
                    let prefix = pack_fence_prefix(ctx_id, 0, ring_idx, service_fence_id);
                    self.tx_queue.write_request(
                        Opcode::CreateFence,
                        op.grant.client_generation as u32,
                        fseq,
                        &[&prefix],
                    )?;
                    if self.clients[client_idx].waiting_fence_count == 0 {
                        self.clients[client_idx].last_fence_poll_ns = None;
                    }
                    self.clients[client_idx].waiting_fence_count += 1;
                    self.waiting_fences.push(WaitingFenceCompletion {
                        grant: op.grant,
                        ctx_id,
                        ring_idx,
                        service_fence_id,
                        create_fence_seq: fseq,
                        opcode: Opcode::CreateFence,
                        started_ns,
                        acknowledged: false,
                        token: op.token,
                        hdr: op.hdr,
                        resp_cap: op.resp_cap,
                    });
                } else {
                    let reply =
                        op.hdr
                            .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                    self.clients[client_idx].complete_entry(op.token, reply, None);
                }
            }
            PendingKind::DisplayCopy => {
                let code = if frame.payload.is_empty() {
                    self.display_copies = self.display_copies.saturating_add(1);
                    let client = &mut self.clients[client_idx];
                    client.display_copies = client.display_copies.saturating_add(1);
                    if client.cancel_probe == CancelProbe::Display
                        && client.display_copies > 1
                        && self.drawing_sibling(op.grant)
                    {
                        self.clients[client_idx].cancel_probe = CancelProbe::PendingDisplay(op.seq);
                        return Ok(Some(op.grant));
                    }
                    VIRTIO_GPU_RESP_OK_NODATA
                } else {
                    VIRTIO_GPU_RESP_ERR_UNSPEC
                };
                self.push_immediate_reply(client_idx, op.token, op.hdr, code, op.resp_cap);
            }
            PendingKind::CreateBlob {
                resource_id,
                size,
                shareable,
            } => {
                let incarnation = self.alloc_resource_incarnation();
                self.clients[client_idx].used_bytes += size;
                self.clients[client_idx].resources.push(BlobResource {
                    resource_id,
                    incarnation,
                    create_seq: op.seq,
                    shareable,
                    size,
                    mapped: None,
                });
                let reply = op
                    .hdr
                    .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
            PendingKind::MapBlob {
                resource_id,
                guest_offset,
                guest_gpa,
                size,
                mapping_generation,
                trusted_backing_bounds,
            } => {
                let res_ready = self.clients[client_idx]
                    .resources
                    .iter()
                    .find(|r| r.resource_id == resource_id)
                    .is_some_and(|r| r.mapped.is_none() && r.size == size);
                if !res_ready {
                    self.release_pin(op.grant, mapping_generation)?;
                    self.push_immediate_reply(
                        client_idx,
                        op.token,
                        op.hdr,
                        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID,
                        op.resp_cap,
                    );
                    return Ok(Some(op.grant));
                }
                let parsed = match MapBlobResp::decode(frame.payload) {
                    Ok(m) if m.mapped_size == size && !m.pfn_runs.is_empty() => m,
                    other => {
                        let dst = self
                            .last_error
                            .get_or_insert_with(|| String::with_capacity(112));
                        dst.clear();
                        dst.push_str("MapBlob res=");
                        push_dec_u64(dst, u64::from(resource_id));
                        dst.push_str(" expected_size=");
                        push_hex_u64(dst, size);
                        dst.push_str(" decode=");
                        match other {
                            Ok(m) => {
                                dst.push_str("Ok((");
                                push_dec_u64(dst, m.mapped_size);
                                dst.push_str(", ");
                                push_dec_u64(dst, m.pfn_runs.len() as u64);
                                dst.push_str(", ");
                                dst.push_str(blob_cache_mode_name(m.cache_mode));
                                dst.push_str("))");
                            }
                            Err(err) => {
                                dst.push_str("Err(");
                                push_debug_str_literal(dst, &err);
                                dst.push(')');
                            }
                        }
                        self.release_pin(op.grant, mapping_generation)?;
                        self.push_immediate_reply(
                            client_idx,
                            op.token,
                            op.hdr,
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            op.resp_cap,
                        );
                        return Ok(Some(op.grant));
                    }
                };
                // Allow BAR1 VRAM backing bounds only when the first PFN falls inside BAR1 GPA range.
                let first_gpa = parsed.pfn_runs[0].guest_pfn.saturating_mul(BLOB_PAGE_SIZE);
                let bounds = if let Some((ref bar1_gpa, bar1_hpa)) = self.backing_regions.gpu_bar1
                    && bar1_gpa.contains(&first_gpa)
                {
                    bar1_hpa..(bar1_hpa + (bar1_gpa.end - bar1_gpa.start))
                } else {
                    trusted_backing_bounds
                };
                let spans = match self.page_table.grant_blob_spans(
                    &self.backing_regions,
                    op.grant,
                    resource_id,
                    mapping_generation,
                    bounds,
                    guest_gpa,
                    size,
                    parsed.cache_mode,
                    &parsed.pfn_runs,
                ) {
                    Ok(s) => s,
                    Err(err) => {
                        let dst = self
                            .last_error
                            .get_or_insert_with(|| String::with_capacity(112 + err.len()));
                        dst.clear();
                        dst.push_str("MapBlob grant_blob_spans res=");
                        push_dec_u64(dst, u64::from(resource_id));
                        dst.push_str(" first_gpa=");
                        push_hex_u64(dst, first_gpa);
                        dst.push_str(" runs=");
                        push_dec_u64(dst, parsed.pfn_runs.len() as u64);
                        dst.push_str(" err=");
                        dst.push_str(&err);
                        self.release_pin(op.grant, mapping_generation)?;
                        self.push_immediate_reply(
                            client_idx,
                            op.token,
                            op.hdr,
                            VIRTIO_GPU_RESP_ERR_UNSPEC,
                            op.resp_cap,
                        );
                        return Ok(Some(op.grant));
                    }
                };
                if let Some(res) = self.clients[client_idx]
                    .resources
                    .iter_mut()
                    .find(|r| r.resource_id == resource_id)
                {
                    res.mapped = Some(MappedBlobState {
                        guest_offset,
                        guest_gpa,
                        mapping_generation,
                    });
                }
                let mut extra = [0u8; 8];
                extra[0..4].copy_from_slice(&(parsed.cache_mode as u32).to_le_bytes());
                let reply =
                    op.hdr
                        .into_inline_reply(VIRTIO_GPU_RESP_OK_MAP_INFO, &extra, op.resp_cap);
                self.clients[client_idx].complete_entry(
                    op.token,
                    reply,
                    Some(GuestNptAction::Map(spans)),
                );
            }
            PendingKind::UnrefResource => {
                let reply = op
                    .hdr
                    .into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], op.resp_cap);
                self.clients[client_idx].complete_entry(op.token, reply, None);
            }
        }
        Ok(Some(op.grant))
    }

    fn retire_fence_event(&mut self, grant: ClientGrant, ev: FenceEvent) {
        let retired = self
            .fences
            .retire_fence(grant, ev.ctx_id, ev.ring_idx, ev.fence_id);
        if retired == 0 {
            return;
        }
        let Some(client_idx) = self.clients.iter().position(|c| c.grant == grant) else {
            return;
        };
        let observed = (self.fence_clock)();
        let mut write = 0usize;
        for read in 0..self.waiting_fences.len() {
            let wf = &self.waiting_fences[read];
            let matches = wf.grant == grant
                && wf.ctx_id == ev.ctx_id
                && wf.ring_idx == ev.ring_idx
                && wf.service_fence_id <= ev.fence_id;
            if matches {
                let started_ns = wf.started_ns;
                let token = wf.token;
                let hdr = wf.hdr;
                let resp_cap = wf.resp_cap;
                self.clients[client_idx].pending_count =
                    self.clients[client_idx].pending_count.saturating_sub(1);
                self.clients[client_idx].waiting_fence_count = self.clients[client_idx]
                    .waiting_fence_count
                    .saturating_sub(1);
                let stats = &mut self.clients[client_idx].fence_stats;
                let ns = observed.saturating_sub(started_ns);
                stats.retired += 1;
                stats.retire_ns = stats.retire_ns.saturating_add(ns);
                stats.max_retire_ns = stats.max_retire_ns.max(ns);
                let reply = hdr.into_inline_reply(VIRTIO_GPU_RESP_OK_NODATA, &[], resp_cap);
                self.clients[client_idx].ready.push_back((
                    ReadyEntry {
                        token,
                        reply,
                        npt_action: None,
                    },
                    Some(observed),
                ));
            } else {
                if write != read {
                    self.waiting_fences.swap(write, read);
                }
                write += 1;
            }
        }
        self.waiting_fences.truncate(write);
    }

    fn mark_client_dead(&mut self, grant: ClientGrant) {
        let Some(client_idx) = self.clients.iter().position(|c| c.grant == grant) else {
            return;
        };
        if self.clients[client_idx].dead {
            return;
        }
        self.clients[client_idx].dead = true;
        self.fences.revoke_grant(grant);

        // Fail all remaining queued, in-flight ops and waiting fences for ONLY this crashed client.
        while let Some(cmd) = self.clients[client_idx].queued_cmds.pop_front() {
            if let Some(hdr) = CtrlHdr::parse(cmd.req_bytes.as_slice()) {
                self.push_immediate_reply(
                    client_idx,
                    cmd.token,
                    hdr,
                    VIRTIO_GPU_RESP_ERR_UNSPEC,
                    cmd.resp_cap,
                );
            }
        }
        let mut op_write = 0usize;
        for op_read in 0..self.inflight_ops.len() {
            if self.inflight_ops[op_read].grant == grant {
                let op = &self.inflight_ops[op_read];
                let token = op.token;
                let hdr = op.hdr;
                let resp_cap = op.resp_cap;
                let keep_map = matches!(op.kind, PendingKind::MapBlob { .. });
                self.clients[client_idx].pending_count =
                    self.clients[client_idx].pending_count.saturating_sub(1);
                self.push_immediate_reply(
                    client_idx,
                    token,
                    hdr,
                    VIRTIO_GPU_RESP_ERR_UNSPEC,
                    resp_cap,
                );
                if keep_map {
                    if op_write != op_read {
                        self.inflight_ops.swap(op_write, op_read);
                    }
                    op_write += 1;
                }
            } else {
                if op_write != op_read {
                    self.inflight_ops.swap(op_write, op_read);
                }
                op_write += 1;
            }
        }
        self.inflight_ops.truncate(op_write);

        let mut wf_write = 0usize;
        for wf_read in 0..self.waiting_fences.len() {
            if self.waiting_fences[wf_read].grant == grant {
                let wf = &self.waiting_fences[wf_read];
                let token = wf.token;
                let hdr = wf.hdr;
                let resp_cap = wf.resp_cap;
                self.clients[client_idx].pending_count =
                    self.clients[client_idx].pending_count.saturating_sub(1);
                self.push_immediate_reply(
                    client_idx,
                    token,
                    hdr,
                    VIRTIO_GPU_RESP_ERR_UNSPEC,
                    resp_cap,
                );
            } else {
                if wf_write != wf_read {
                    self.waiting_fences.swap(wf_write, wf_read);
                }
                wf_write += 1;
            }
        }
        self.waiting_fences.truncate(wf_write);
        self.clients[client_idx].waiting_fence_count = 0;

        // Emit two-phase NPT unmap actions for all mapped blobs of this crashed client and
        // invalidate all of its live resources for sibling consumers.
        let res_count = self.clients[client_idx].resources.len();
        for res_idx in 0..res_count {
            let (res_id, mapped, size) = {
                let res = &mut self.clients[client_idx].resources[res_idx];
                (res.resource_id, res.mapped.take(), res.size)
            };
            self.invalidated_resources.push((grant, res_id));
            if let Some(mapped) = mapped {
                let action = self.begin_blob_unmap(grant, res_id, mapped, size, false);
                self.clients[client_idx].complete_entry(
                    NO_DESCRIPTOR,
                    InlineReply::empty(),
                    Some(action),
                );
            }
        }
    }
}

fn is_teardown_cmd(cmd_type: u32) -> bool {
    matches!(
        cmd_type,
        VIRTIO_GPU_CMD_CTX_DESTROY
            | VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB
            | VIRTIO_GPU_CMD_RESOURCE_UNREF
    )
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn push_dec_u64(out: &mut String, mut v: u64) {
    const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
    if v < 10 {
        out.push((b'0' + v as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_debug_str_literal(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                out.push_str("\\u{");
                let mut v = c as u32;
                let mut buf = [0u8; 6];
                let mut pos = 6usize;
                while v > 0 {
                    pos -= 1;
                    buf[pos] = HEX[(v & 0xF) as usize];
                    v >>= 4;
                }
                if pos == 6 {
                    out.push('0');
                } else if let Ok(hex) = core::str::from_utf8(&buf[pos..]) {
                    out.push_str(hex);
                }
                out.push('}');
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_hex_u64(out: &mut String, mut v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = 16usize;
    while v > 0 {
        pos -= 1;
        buf[pos] = HEX[(v & 0xF) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

const fn wire_status_name(status: WireStatus) -> &'static str {
    match status {
        WireStatus::Ok => "Ok",
        WireStatus::Invalid => "Invalid",
        WireStatus::UnknownClient => "UnknownClient",
        WireStatus::Capacity => "Capacity",
        WireStatus::Duplicate => "Duplicate",
        WireStatus::WorkerDead => "WorkerDead",
        WireStatus::Renderer => "Renderer",
        WireStatus::Unsupported => "Unsupported",
    }
}

const fn blob_cache_mode_name(mode: BlobCacheMode) -> &'static str {
    match mode {
        BlobCacheMode::Cached => "Cached",
        BlobCacheMode::Uncached => "Uncached",
        BlobCacheMode::WriteCombining => "WriteCombining",
    }
}

const fn opcode_name(op: Opcode) -> &'static str {
    match op {
        Opcode::Hello => "Hello",
        Opcode::ClientOpen => "ClientOpen",
        Opcode::ClientClose => "ClientClose",
        Opcode::GetCapset => "GetCapset",
        Opcode::CtxCreate => "CtxCreate",
        Opcode::CtxDestroy => "CtxDestroy",
        Opcode::SubmitCmd => "SubmitCmd",
        Opcode::CreateBlob => "CreateBlob",
        Opcode::MapBlob => "MapBlob",
        Opcode::UnmapBlob => "UnmapBlob",
        Opcode::UnrefResource => "UnrefResource",
        Opcode::CreateFence => "CreateFence",
        Opcode::PollFences => "PollFences",
        Opcode::ExportBlobInfo => "ExportBlobInfo",
        Opcode::PingWorker => "PingWorker",
        Opcode::ConfirmRevocation => "ConfirmRevocation",
        Opcode::CtxAttachResource => "CtxAttachResource",
        Opcode::CtxDetachResource => "CtxDetachResource",
        Opcode::NvencInit => "NvencInit",
        Opcode::NvencBindResource => "NvencBindResource",
        Opcode::NvencEncodeSlot => "NvencEncodeSlot",
        Opcode::NvencUnbindSlot => "NvencUnbindSlot",
        Opcode::NvencShutdown => "NvencShutdown",
        Opcode::NvencReadChunk => "NvencReadChunk",
        Opcode::RendererDrain => "RendererDrain",
        Opcode::DisplayCopy => "DisplayCopy",
        Opcode::FenceReady => "FenceReady",
        Opcode::SubmitFenced => "SubmitFenced",
        Opcode::NvencAllocHostSlot => "NvencAllocHostSlot",
        Opcode::NvencEncodeHostSlot => "NvencEncodeHostSlot",
        Opcode::NvencFreeHostSlot => "NvencFreeHostSlot",
        Opcode::DisplaySetMode => "DisplaySetMode",
        Opcode::DisplayScanoutSetup => "DisplayScanoutSetup",
        Opcode::DisplayScanoutBlit => "DisplayScanoutBlit",
        Opcode::CardOpen => "CardOpen",
        Opcode::CardTake => "CardTake",
        Opcode::CardGive => "CardGive",
        Opcode::CardClose => "CardClose",
        Opcode::CardLost => "CardLost",
        Opcode::GpuTelemetry => "GpuTelemetry",
        Opcode::ShadersGive => "ShadersGive",
        Opcode::ShadersTake => "ShadersTake",
    }
}
