//! Host-side NVENC side-channel broker (`"CNVG"` v1) bridging an opt-in CranOS VR Linux app guest
//! (`0xD000_5000`, IRQ 3) to the GPU-service micro-VM's isolated `cranos_nvenc_worker`.
//!
//! Security & lifetime invariants enforced here:
//! 1. **Per-client ownership & incarnation binding**: `OP_BIND_RESOURCE` verifies the guest's
//!    `virtio-gpu` `res_handle` against the live Venus resource table for that exact
//!    [`ClientGrant`], records its immutable `resource_incarnation`, checks `mem_size` / `offset`
//!    / `pitch` with checked arithmetic against the live blob size, and mints a monotonic
//!    `slot_generation`.
//! 2. **Automatic stale-slot invalidation**: `UNREF_RESOURCE`, same-ID resource recreation
//!    (incarnation change), encoder re-init, guest process restart (`OP_HELLO`), or service death
//!    immediately invalidates affected slots and rejects subsequent encodes with
//!    [`GUEST_STATUS_STALE_SLOT`].
//! 3. **Disjoint service wire framing**: every host-to-GPU-service [`Frame`] uses the high-bit
//!    sequence namespace (`NVENC_SEQ_BIT`) and single-in-flight request state per client so NVENC
//!    and Venus frames never collide on the shared `0xD000_5000` GPU-service control stream.
//! 4. **Bounded chunk reassembly**: large hardware-encoded keyframes (`> 256 KiB`, up to
//!    [`MAX_NVENC_BITSTREAM`]) are fetched sequentially via `OP_NVENC_READ_CHUNK` with strict
//!    `(opcode, seq, client_generation)` matching, positive-progress checks, and exact-length
//!    verification before delivering each complete Annex B frame to its selected recipient.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::gpu_protocol::{
    BitstreamPool, ByteStream, Frame, FrameRef, InlineWireFrame, MAX_NVENC_SLOTS, MAX_PAYLOAD,
    NvencBindReq, NvencEncodeRespRef, NvencInitReq, Opcode, WireStatus, drain_inline_frames_into,
    pack_nvenc_bind_resource, pack_nvenc_encode_slot, pack_nvenc_init, pack_nvenc_read_chunk,
    pack_nvenc_shutdown, pack_nvenc_unbind_slot, push_hex_u64_prefixed,
};
use crate::gpu_service::{ClientGrant, HOST_CARD_GEN, is_host_nvenc_generation};
use crate::notices::push_u64_dec;

/// Wire magic `"CNVG"` (`0x434E_5647`) shared with `cranvr-nvenc-host::cranos_nvenc`.
pub const GUEST_NVENC_MAGIC: u32 = 0x434E_5647;
/// Wire version for the guest-to-host NVENC side channel.
pub const GUEST_NVENC_VERSION: u16 = 1;
/// Fixed header byte size for guest-side `"CNVG"` frames.
pub const GUEST_NVENC_HDR_BYTES: usize = 24;
/// Maximum encoded bitstream size accepted from `cranos_nvenc_worker` (`4 MiB`).
pub const MAX_NVENC_BITSTREAM: usize = 4 * 1024 * 1024;
/// Maximum permitted request payload from a guest.
pub const MAX_GUEST_REQ_PAYLOAD: usize = 128;
/// Maximum buffered unread guest bytes before failing closed.
pub const MAX_GUEST_RX_BUFFER: usize = 4096;
/// Maximum buffered guest reply bytes (header + encode metadata + 4 MiB bitstream).
pub const MAX_GUEST_TX_BUFFER: usize = GUEST_NVENC_HDR_BYTES + 24 + MAX_NVENC_BITSTREAM;
/// High bit set on all NVENC GPU-service sequence numbers so they never collide with Venus.
pub const NVENC_SEQ_BIT: u64 = 1u64 << 63;

/// Guest-to-host `"CNVG"` v1 opcodes.
pub const GUEST_OP_HELLO: u16 = 1;
pub const GUEST_OP_INIT: u16 = 2;
pub const GUEST_OP_BIND_RESOURCE: u16 = 3;
pub const GUEST_OP_ENCODE_SLOT: u16 = 4;
pub const GUEST_OP_UNBIND_SLOT: u16 = 5;
pub const GUEST_OP_SHUTDOWN: u16 = 6;

/// Guest-side status codes returned in `"CNVG"` reply headers.
pub const GUEST_STATUS_OK: u32 = 0;
pub const GUEST_STATUS_INVALID: u32 = 1;
pub const GUEST_STATUS_UNAVAILABLE: u32 = 2;
pub const GUEST_STATUS_BUSY: u32 = 3;
pub const GUEST_STATUS_STALE_SLOT: u32 = 4;
pub const GUEST_STATUS_CAPACITY: u32 = 5;
pub const GUEST_STATUS_ENCODE_ERROR: u32 = 6;

/// Appends tracking and target timestamps (u64 nanoseconds) to ENCODE_SLOT,
/// then optionally two xyzw/xyz poses (little endian f32). Only the original
/// 24 bytes of response metadata return to the guest.
pub const GUEST_OP_ENCODE_TO_VR_BUS: u16 = 7;
/// Required on op 7 only. The bridge strips this bit before GPU submission.
pub const NVENC_FLAG_SUBMIT_VR_BUS: u32 = 1 << 1;
const MAX_VR_FRAMES: usize = 2;

/// The only flag forwarded to the GPU worker.
pub const NVENC_FLAG_FORCE_IDR: u32 = 1 << 0;

// Maximum NVENC dimensions accepted from an untrusted guest (8K stereo cap).
const MAX_NVENC_WIDTH: u32 = 8192;
const MAX_NVENC_HEIGHT: u32 = 8192;
// Allowed codec values (`0 = HEVC`, `1 = H264`).
const MAX_NVENC_CODEC: u32 = 1;
// Allowed pixel format values (`0 = BGRA8`, `1 = RGBA8`).
const MAX_NVENC_FORMAT: u32 = 1;

/// Authoritative live Venus resource metadata supplied by the hypervisor's resource table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveResourceInfo {
    /// Monotonic incarnation assigned when this `(ClientGrant, res_handle)` was created.
    pub incarnation: u64,
    /// Authoritative byte size of the live backing blob.
    pub size: u64,
}

#[derive(Clone, Copy, Debug)]
struct BoundSlot {
    res_handle: u32,
    resource_incarnation: u64,
    slot_generation: u64,
    session_epoch: u64,
}

#[derive(Clone, Copy, Debug)]
struct ActiveSession {
    epoch: u64,
    width: u32,
    height: u32,
    last_encode_op: Option<u16>,
}

/// Completed host-bound frame. The host extracts decoder configuration
/// from Annex B when a new keyframe arrives.
#[derive(Debug)]
pub struct CompletedVrEyeFrame {
    pub frame_index: u64,
    pub width: u32,
    pub height: u32,
    pub pose_seq: u64,
    pub target_display_ns: u64,
    pub eye_poses: Option<[[f32; 7]; 2]>,
    pub encode_us: u32,
    pub picture_type: u32,
    pub bitstream: Vec<u8>,
}

/// Metadata returned when copying a completed VR eye frame into a caller buffer via
/// [`NvencBridge::pop_vr_eye_frame_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompletedVrEyeFrameMeta {
    pub frame_index: u64,
    pub width: u32,
    pub height: u32,
    pub pose_seq: u64,
    pub target_display_ns: u64,
    pub eye_poses: Option<[[f32; 7]; 2]>,
    pub encode_us: u32,
    pub picture_type: u32,
}

#[derive(Clone, Copy, Debug)]
enum EncodeTarget {
    Guest,
    Vr {
        pose_seq: u64,
        target_display_ns: u64,
        eye_poses: Option<[[f32; 7]; 2]>,
    },
}

impl EncodeTarget {
    fn opcode(self) -> u16 {
        match self {
            Self::Guest => GUEST_OP_ENCODE_SLOT,
            Self::Vr { .. } => GUEST_OP_ENCODE_TO_VR_BUS,
        }
    }

    fn parse(op: u16, p: &[u8]) -> Option<Self> {
        if op == GUEST_OP_ENCODE_SLOT {
            return (p.len() == 24 && read_u32(p, 4) & NVENC_FLAG_SUBMIT_VR_BUS == 0)
                .then_some(Self::Guest);
        }
        if !matches!(p.len(), 40 | 96) || read_u32(p, 4) & NVENC_FLAG_SUBMIT_VR_BUS == 0 {
            return None;
        }
        let eye_poses = if p.len() == 96 {
            let mut eyes = [[0.; 7]; 2];
            for (i, eye) in eyes.iter_mut().enumerate() {
                for (j, v) in eye.iter_mut().enumerate() {
                    *v = f32::from_bits(read_u32(p, 40 + 28 * i + 4 * j));
                }
                let norm = eye[..4].iter().map(|v| v * v).sum::<f32>();
                if !(0.9..=1.1).contains(&norm) || !eye[4..].iter().all(|v| v.is_finite()) {
                    return None;
                }
            }
            Some(eyes)
        } else {
            None
        };
        Some(Self::Vr {
            pose_seq: read_u64(p, 24),
            target_display_ns: read_u64(p, 32),
            eye_poses,
        })
    }
}

#[derive(Clone, Debug)]
enum PendingServiceOp {
    // Teardown of a stale prior session triggered by `OP_HELLO` before replying.
    HelloReset {
        guest_seq: u64,
        service_seq: u64,
    },
    // Teardown of a prior session triggered by `OP_INIT`, chained into `OP_NVENC_INIT`.
    InitReset {
        guest_seq: u64,
        service_seq: u64,
        next_init: NvencInitReq,
    },
    Init {
        guest_seq: u64,
        service_seq: u64,
        req: NvencInitReq,
    },
    Bind {
        guest_seq: u64,
        service_seq: u64,
        slot_id: u32,
        res_handle: u32,
        resource_incarnation: u64,
        session_epoch: u64,
        invalidated: bool,
    },
    Encode {
        target: EncodeTarget,
        guest_seq: u64,
        service_seq: u64,
        slot_id: u32,
        res_handle: u32,
        frame_index: u64,
        invalidated: bool,
    },
    EncodeChunks {
        target: EncodeTarget,
        guest_seq: u64,
        service_seq: u64,
        slot_id: u32,
        res_handle: u32,
        frame_index: u64,
        total_bytes: usize,
        requested_max: usize,
        encode_us: u32,
        picture_type: u32,
        assembled: Vec<u8>,
        invalidated: bool,
    },
    Unbind {
        guest_seq: u64,
        service_seq: u64,
        slot_id: u32,
    },
    Shutdown {
        guest_seq: u64,
        service_seq: u64,
    },
    // Host-initiated background unbind (e.g. after `UNREF_RESOURCE` or race during bind).
    InternalUnbind {
        service_seq: u64,
    },
    // Host-initiated background shutdown (e.g. client closed while owning NVENC).
    InternalShutdown {
        service_seq: u64,
    },
}

impl PendingServiceOp {
    fn expected_match(&self) -> (Opcode, u64) {
        match self {
            Self::HelloReset { service_seq, .. }
            | Self::InitReset { service_seq, .. }
            | Self::Shutdown { service_seq, .. }
            | Self::InternalShutdown { service_seq } => (Opcode::NvencShutdown, *service_seq),
            Self::Init { service_seq, .. } => (Opcode::NvencInit, *service_seq),
            Self::Bind { service_seq, .. } => (Opcode::NvencBindResource, *service_seq),
            Self::Encode { service_seq, .. } => (Opcode::NvencEncodeSlot, *service_seq),
            Self::EncodeChunks { service_seq, .. } => (Opcode::NvencReadChunk, *service_seq),
            Self::Unbind { service_seq, .. } | Self::InternalUnbind { service_seq } => {
                (Opcode::NvencUnbindSlot, *service_seq)
            }
        }
    }

    fn guest_pending(&self) -> Option<(u16, u64)> {
        match self {
            Self::HelloReset { guest_seq, .. } => Some((GUEST_OP_HELLO, *guest_seq)),
            Self::InitReset { guest_seq, .. } | Self::Init { guest_seq, .. } => {
                Some((GUEST_OP_INIT, *guest_seq))
            }
            Self::Bind { guest_seq, .. } => Some((GUEST_OP_BIND_RESOURCE, *guest_seq)),
            Self::Encode {
                guest_seq, target, ..
            }
            | Self::EncodeChunks {
                guest_seq, target, ..
            } => Some((target.opcode(), *guest_seq)),
            Self::Unbind { guest_seq, .. } => Some((GUEST_OP_UNBIND_SLOT, *guest_seq)),
            Self::Shutdown { guest_seq, .. } => Some((GUEST_OP_SHUTDOWN, *guest_seq)),
            Self::InternalUnbind { .. } | Self::InternalShutdown { .. } => None,
        }
    }
}

const GUEST_TX_COMPACT_CAP: usize = 131_072;

struct DeferredUnbindQueue {
    slots: [u32; MAX_NVENC_SLOTS as usize],
    len: u8,
}

impl DeferredUnbindQueue {
    const fn new() -> Self {
        Self {
            slots: [0; MAX_NVENC_SLOTS as usize],
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    fn push_unique(&mut self, slot_id: u32) {
        let n = usize::from(self.len);
        if self.slots[..n].contains(&slot_id) || n >= self.slots.len() {
            return;
        }
        self.slots[n] = slot_id;
        self.len += 1;
    }

    fn pop_front(&mut self) -> Option<u32> {
        let n = usize::from(self.len);
        if n == 0 {
            return None;
        }
        let first = self.slots[0];
        self.slots.copy_within(1..n, 0);
        self.len -= 1;
        Some(first)
    }
}

struct GuestNvencClient {
    grant: ClientGrant,
    rx_buf: ByteStream,
    tx_buf: ByteStream,
    tainted: bool,
    unconfirmed_teardown: bool,
    session: Option<ActiveSession>,
    completed_frames: u64,
    vr_enabled: bool,
    vr_frames: VecDeque<CompletedVrEyeFrame>,
    bitstream_pool: BitstreamPool,
    slots: [Option<BoundSlot>; MAX_NVENC_SLOTS as usize],
    pending: Option<PendingServiceOp>,
    deferred_unbinds: DeferredUnbindQueue,
}

impl GuestNvencClient {
    fn new(grant: ClientGrant) -> Self {
        Self {
            grant,
            rx_buf: ByteStream::new(),
            tx_buf: ByteStream::new(),
            tainted: false,
            unconfirmed_teardown: false,
            session: None,
            completed_frames: 0,
            vr_enabled: false,
            vr_frames: VecDeque::new(),
            bitstream_pool: BitstreamPool::new(MAX_VR_FRAMES + 2),
            slots: [None; MAX_NVENC_SLOTS as usize],
            pending: None,
            deferred_unbinds: DeferredUnbindQueue::new(),
        }
    }

    fn client_gen_u32(&self) -> Option<u32> {
        let g = u32::try_from(self.grant.client_generation).ok()?;
        (g != 0 && !is_host_nvenc_generation(g)).then_some(g)
    }

    fn clear_session(&mut self) {
        self.session = None;
        while let Some(frame) = self.vr_frames.pop_front() {
            self.bitstream_pool.put(frame.bitstream);
        }
        self.slots = [None; MAX_NVENC_SLOTS as usize];
        self.deferred_unbinds.clear();
    }

    fn drop_session_unconfirmed(&mut self) {
        self.clear_session();
        self.unconfirmed_teardown = true;
    }

    fn guest_reply_hdr(
        opcode: u16,
        status: u32,
        payload_len: usize,
        seq: u64,
    ) -> [u8; GUEST_NVENC_HDR_BYTES] {
        let mut hdr = [0u8; GUEST_NVENC_HDR_BYTES];
        hdr[0..4].copy_from_slice(&GUEST_NVENC_MAGIC.to_le_bytes());
        hdr[4..6].copy_from_slice(&GUEST_NVENC_VERSION.to_le_bytes());
        hdr[6..8].copy_from_slice(&opcode.to_le_bytes());
        hdr[8..12].copy_from_slice(&status.to_le_bytes());
        hdr[12..16].copy_from_slice(&(payload_len as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&seq.to_le_bytes());
        hdr
    }

    fn enqueue_guest_reply(&mut self, opcode: u16, status: u32, seq: u64, payload: &[u8]) {
        if self.tainted {
            return;
        }
        let total = GUEST_NVENC_HDR_BYTES + payload.len();
        if self.tx_buf.len().saturating_add(total) > MAX_GUEST_TX_BUFFER {
            self.tainted = true;
            return;
        }
        let hdr = Self::guest_reply_hdr(opcode, status, payload.len(), seq);
        self.tx_buf
            .append_chunks(&[&hdr, payload], total, GUEST_TX_COMPACT_CAP);
    }

    fn queue_deferred_unbind(&mut self, slot_id: u32) {
        self.deferred_unbinds.push_unique(slot_id);
    }
}

/// Host-side coordinator for opt-in app-guest NVENC side channels (`"CNVG"` v1).
pub struct NvencBridge {
    nvenc_available: bool,
    service_dead: bool,
    next_seq: u64,
    next_session_epoch: u64,
    next_slot_generation: u64,
    clients: Vec<GuestNvencClient>,
    service_tx_frames: VecDeque<InlineWireFrame>,
}

impl NvencBridge {
    /// Creates a new NVENC side-channel broker.
    pub fn new(nvenc_available: bool) -> Self {
        Self {
            nvenc_available,
            service_dead: false,
            next_seq: 1,
            next_session_epoch: 1,
            next_slot_generation: 1,
            clients: Vec::new(),
            service_tx_frames: VecDeque::new(),
        }
    }

    /// Updates NVENC availability once the GPU-service micro-VM completes `OP_HELLO`.
    pub fn set_nvenc_available(&mut self, available: bool) {
        self.nvenc_available = available;
    }

    /// Returns `true` when the GPU-service micro-VM advertised working NVENC and is alive.
    pub const fn is_nvenc_available(&self) -> bool {
        self.nvenc_available && !self.service_dead
    }

    /// Pre-allocates client registration capacity so steady-state client setup avoids reallocs.
    pub fn reserve_clients(&mut self, cap: usize) {
        self.clients.reserve(cap.saturating_sub(self.clients.len()));
    }

    /// Registers an opt-in VR app guest for the `0xD000_5000` NVENC side channel.
    pub fn register_client(&mut self, grant: ClientGrant) -> Result<(), String> {
        if grant.client_generation == 0
            || grant.client_generation >= HOST_CARD_GEN as u64
            || u32::try_from(grant.client_generation).is_err()
        {
            return Err(String::from("invalid NVENC client_generation"));
        }
        if self.clients.iter().any(|c| c.grant == grant) {
            return Err(String::from("duplicate NVENC client registration"));
        }
        self.clients.push(GuestNvencClient::new(grant));
        Ok(())
    }

    pub fn has_client(&self, grant: ClientGrant) -> bool {
        self.clients.iter().any(|client| client.grant == grant)
    }

    /// Only the host authorizes delivery after it accepts GameAttach.
    /// Revocation also cancels an in-flight frame across a rapid reattach.
    pub fn set_vr_bus_enabled(&mut self, grant: ClientGrant, enabled: bool) -> Result<(), String> {
        let c = self
            .clients
            .iter_mut()
            .find(|c| c.grant == grant)
            .ok_or_else(|| String::from("unknown NVENC client grant"))?;
        if enabled && (c.tainted || self.service_dead) {
            return Err(String::from("inactive NVENC client"));
        }
        if c.vr_enabled != enabled {
            c.vr_enabled = enabled;
            while let Some(frame) = c.vr_frames.pop_front() {
                c.bitstream_pool.put(frame.bitstream);
            }
            if let Some(session) = c.session.as_mut() {
                session.last_encode_op = None;
            }
            if let Some(
                PendingServiceOp::Encode {
                    target: EncodeTarget::Vr { .. },
                    invalidated,
                    ..
                }
                | PendingServiceOp::EncodeChunks {
                    target: EncodeTarget::Vr { .. },
                    invalidated,
                    ..
                },
            ) = c.pending.as_mut()
            {
                *invalidated = true;
            }
        }
        Ok(())
    }

    pub fn pop_vr_eye_frame(&mut self, grant: ClientGrant) -> Option<CompletedVrEyeFrame> {
        self.clients
            .iter_mut()
            .find(|c| c.grant == grant && c.vr_enabled && !c.tainted)?
            .vr_frames
            .pop_front()
    }

    /// Pops the next completed VR eye frame into caller-owned `bitstream_dst` by swapping
    /// `Vec` buffers in O(1) (zero memcpy of multi-megabyte bitstreams) and returns the old
    /// buffer to `grant`'s pool for zero steady-state heap allocations.
    pub fn pop_vr_eye_frame_into(
        &mut self,
        grant: ClientGrant,
        bitstream_dst: &mut Vec<u8>,
    ) -> Option<CompletedVrEyeFrameMeta> {
        let client = self
            .clients
            .iter_mut()
            .find(|c| c.grant == grant && c.vr_enabled && !c.tainted)?;
        let mut frame = client.vr_frames.pop_front()?;
        core::mem::swap(&mut frame.bitstream, bitstream_dst);
        client.bitstream_pool.put(frame.bitstream);
        Some(CompletedVrEyeFrameMeta {
            frame_index: frame.frame_index,
            width: frame.width,
            height: frame.height,
            pose_seq: frame.pose_seq,
            target_display_ns: frame.target_display_ns,
            eye_poses: frame.eye_poses,
            encode_us: frame.encode_us,
            picture_type: frame.picture_type,
        })
    }

    /// Returns a consumed `CompletedVrEyeFrame.bitstream` vector to `grant`'s pool for reuse.
    pub fn recycle_vr_bitstream(&mut self, grant: ClientGrant, bitstream: Vec<u8>) {
        if let Some(client) = self.clients.iter_mut().find(|c| c.grant == grant) {
            client.bitstream_pool.put(bitstream);
        }
    }

    /// Removes `grant`, discarding any partial buffers and emitting `OP_NVENC_SHUTDOWN` if needed.
    pub fn close_client(&mut self, grant: ClientGrant) {
        let Some(pos) = self.clients.iter().position(|c| c.grant == grant) else {
            return;
        };
        let client = self.clients.remove(pos);
        if !self.service_dead
            && (client.session.is_some() || client.pending.is_some())
            && let Some(cgen) = client.client_gen_u32()
        {
            let seq = self.alloc_service_seq();
            if let Ok(frame) = pack_nvenc_shutdown(cgen, seq) {
                self.service_tx_frames.push_back(frame);
            }
        }
    }

    /// Marks the GPU-service micro-VM dead, failing any in-flight guest requests cleanly.
    pub fn mark_service_dead(&mut self) {
        self.service_dead = true;
        self.nvenc_available = false;
        self.service_tx_frames.clear();
        for client in &mut self.clients {
            if let Some(op) = client.pending.take()
                && let Some((guest_op, guest_seq)) = op.guest_pending()
            {
                client.enqueue_guest_reply(guest_op, GUEST_STATUS_UNAVAILABLE, guest_seq, &[]);
            }
            client.vr_enabled = false;
            client.clear_session();
        }
    }

    /// Returns `true` if a complete host->service `"CGPU"` NVENC frame is ready to transmit.
    pub fn has_service_tx(&self) -> bool {
        !self.service_tx_frames.is_empty()
    }

    /// Number of queued host->service `"CGPU"` NVENC frames awaiting transmission.
    pub fn service_tx_count(&self) -> usize {
        self.service_tx_frames.len()
    }

    /// Returns `true` while any NVENC request is queued for transmission or awaiting a reply
    /// from the GPU-service micro-VM.
    pub fn has_pending_service_ops(&self) -> bool {
        !self.service_tx_frames.is_empty() || self.clients.iter().any(|c| c.pending.is_some())
    }

    /// Pops the next whole host->service `"CGPU"` NVENC frame so callers can interleave whole
    /// frames cleanly on the shared GPU-service stream without mid-frame tearing.
    pub fn pop_service_tx_frame(&mut self) -> Option<Frame> {
        self.service_tx_frames
            .pop_front()
            .map(InlineWireFrame::into_frame)
    }

    /// Encodes the next whole host->service `"CGPU"` NVENC frame directly into `dst` with zero
    /// intermediate heap allocation. Returns `false` when no frame is queued.
    pub fn write_next_service_tx_to_deque(&mut self, dst: &mut VecDeque<u8>) -> bool {
        let Some(frame) = self.service_tx_frames.pop_front() else {
            return false;
        };
        frame.write_to_deque(dst);
        true
    }

    /// Drains whole queued host->service `"CGPU"` frames directly into `dst` without allocating.
    pub fn drain_service_tx_into(&mut self, dst: &mut [u8]) -> usize {
        drain_inline_frames_into(&mut self.service_tx_frames, dst)
    }

    /// Returns `true` when guest `grant` has reply bytes queued for its `0xD000_5000` RX ring.
    pub fn has_guest_tx(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_some_and(|c| !c.tx_buf.is_empty())
    }

    /// Returns `true` when any opt-in VR guest has `"CNVG"` reply bytes queued for delivery.
    pub fn has_any_guest_tx(&self) -> bool {
        self.clients.iter().any(|c| !c.tx_buf.is_empty())
    }

    /// Total queued `"CNVG"` reply bytes across all opt-in VR guests.
    pub fn total_guest_tx_bytes(&self) -> usize {
        self.clients.iter().map(|c| c.tx_buf.len()).sum()
    }

    /// Returns `true` when `grant` owns an active hardware NVENC streaming session.
    pub fn has_active_session(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_some_and(|c| !c.tainted && c.session.is_some())
    }

    /// Returns the monotonic count of hardware-encoded NVENC frames delivered to `grant`.
    ///
    /// Returns `0` once the client channel is tainted or unregistered.
    pub fn completed_frames(&self, grant: ClientGrant) -> u64 {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .filter(|c| !c.tainted)
            .map_or(0, |c| c.completed_frames)
    }

    /// Drains up to `dst.len()` bytes of `"CNVG"` reply bytes directly into `dst` without
    /// heap allocation, returning the number of bytes written.
    pub fn drain_guest_tx_into(&mut self, grant: ClientGrant, dst: &mut [u8]) -> usize {
        if dst.is_empty() {
            return 0;
        }
        let Some(client) = self.clients.iter_mut().find(|c| c.grant == grant) else {
            return 0;
        };
        client.tx_buf.drain_into(dst)
    }

    /// Drains up to `max_bytes` of `"CNVG"` reply bytes into caller-owned `out` (cleared first),
    /// reusing `out` capacity with zero steady-state heap allocations.
    pub fn drain_guest_tx_vec(
        &mut self,
        grant: ClientGrant,
        max_bytes: usize,
        out: &mut Vec<u8>,
    ) -> usize {
        out.clear();
        if max_bytes == 0 {
            return 0;
        }
        let Some(client) = self.clients.iter_mut().find(|c| c.grant == grant) else {
            return 0;
        };
        let n = client.tx_buf.len().min(max_bytes);
        if n == 0 {
            return 0;
        }
        out.resize(n, 0);
        let written = client.tx_buf.drain_into(out);
        out.truncate(written);
        written
    }

    /// Drains up to `max_bytes` of `"CNVG"` reply bytes into `grant`'s `virtio-console` RX ring.
    pub fn drain_guest_tx(&mut self, grant: ClientGrant, max_bytes: usize) -> Vec<u8> {
        let mut out = Vec::new();
        self.drain_guest_tx_vec(grant, max_bytes, &mut out);
        out
    }

    /// Returns `true` when a client's stream was tainted by a protocol violation and closed.
    pub fn is_client_tainted(&self, grant: ClientGrant) -> bool {
        self.clients
            .iter()
            .find(|c| c.grant == grant)
            .is_some_and(|c| c.tainted)
    }

    /// Returns `true` if `opcode` and `seq` belong to the NVENC side channel on the shared
    /// GPU-service control stream.
    pub const fn is_nvenc_service_frame(opcode: Opcode, seq: u64) -> bool {
        matches!(
            opcode,
            Opcode::NvencInit
                | Opcode::NvencBindResource
                | Opcode::NvencEncodeSlot
                | Opcode::NvencUnbindSlot
                | Opcode::NvencShutdown
                | Opcode::NvencReadChunk
        ) && (seq & NVENC_SEQ_BIT) != 0
    }

    /// Invalidates any NVENC slot bound to `(grant, res_handle)` (called on `UNREF_RESOURCE` or
    /// same-ID resource recreation).
    pub fn invalidate_resource(&mut self, grant: ClientGrant, res_handle: u32) {
        let Some(idx) = self.clients.iter().position(|c| c.grant == grant) else {
            return;
        };
        let mut unbind_slots = [0u32; MAX_NVENC_SLOTS as usize];
        let mut unbind_len = 0usize;
        {
            let client = &mut self.clients[idx];
            for (slot_id, entry) in client.slots.iter_mut().enumerate() {
                if entry.is_some_and(|b| b.res_handle == res_handle) {
                    while let Some(frame) = client.vr_frames.pop_front() {
                        client.bitstream_pool.put(frame.bitstream);
                    }
                    if let Some(session) = client.session.as_mut() {
                        session.last_encode_op = None;
                    }
                    *entry = None;
                    unbind_slots[unbind_len] = slot_id as u32;
                    unbind_len += 1;
                }
            }
            if let Some(op) = client.pending.as_mut() {
                match op {
                    PendingServiceOp::Bind {
                        res_handle: rh,
                        invalidated,
                        ..
                    }
                    | PendingServiceOp::Encode {
                        res_handle: rh,
                        invalidated,
                        ..
                    }
                    | PendingServiceOp::EncodeChunks {
                        res_handle: rh,
                        invalidated,
                        ..
                    } if *rh == res_handle => {
                        *invalidated = true;
                    }
                    _ => {}
                }
            }
            if client.session.is_some() {
                for &slot_id in &unbind_slots[..unbind_len] {
                    client.queue_deferred_unbind(slot_id);
                }
            }
        }
        self.flush_deferred_unbinds(idx);
    }

    /// Feeds incoming bytes from an opt-in VR app guest's `0xD000_5000` TX queue into the
    /// `"CNVG"` v1 decoder and dispatches complete requests.
    pub fn push_guest_rx(
        &mut self,
        grant: ClientGrant,
        bytes: &[u8],
        lookup_resource: impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo>,
    ) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let Some(idx) = self.clients.iter().position(|c| c.grant == grant) else {
            return Err(String::from("unknown NVENC client grant"));
        };
        if self.clients[idx].tainted {
            return Err(String::from("NVENC guest channel tainted"));
        }
        if self.clients[idx].rx_buf.len().saturating_add(bytes.len()) > MAX_GUEST_RX_BUFFER {
            self.taint_client(idx);
            return Err(String::from("NVENC guest request buffer overflow"));
        }
        if self.clients[idx].rx_buf.is_empty() {
            let mut pos = 0usize;
            while !self.clients[idx].tainted {
                if let Some(op) = self.clients[idx].pending.as_ref()
                    && op.guest_pending().is_none()
                {
                    break;
                }
                let rem = &bytes[pos..];
                if rem.len() < GUEST_NVENC_HDR_BYTES {
                    break;
                }
                let (opcode, payload_len, seq) = match Self::parse_guest_header_at(rem) {
                    Ok(hdr) => hdr,
                    Err(msg) => {
                        self.taint_client(idx);
                        return Err(msg);
                    }
                };
                let total = GUEST_NVENC_HDR_BYTES + payload_len;
                if rem.len() < total {
                    break;
                }
                self.handle_guest_request(
                    idx,
                    opcode,
                    seq,
                    &rem[GUEST_NVENC_HDR_BYTES..total],
                    &lookup_resource,
                );
                if self.clients[idx].tainted {
                    self.taint_client(idx);
                    return Err(String::from("NVENC guest channel tainted"));
                }
                pos += total;
            }
            if pos < bytes.len() {
                self.clients[idx]
                    .rx_buf
                    .append(&bytes[pos..], MAX_GUEST_RX_BUFFER);
                return self.process_guest_rx(idx, &lookup_resource);
            }
            return Ok(());
        }
        self.clients[idx].rx_buf.append(bytes, MAX_GUEST_RX_BUFFER);
        self.process_guest_rx(idx, &lookup_resource)
    }

    fn parse_guest_header_at(buf: &[u8]) -> Result<(u16, usize, u64), String> {
        let magic = read_u32(buf, 0);
        let version = read_u16(buf, 4);
        let opcode = read_u16(buf, 6);
        let flags = read_u32(buf, 8);
        let payload_len = read_u32(buf, 12) as usize;
        let seq = read_u64(buf, 16);
        if magic != GUEST_NVENC_MAGIC || version != GUEST_NVENC_VERSION {
            return Err(err_invalid_guest_header(magic, version));
        }
        if flags != 0 || payload_len > MAX_GUEST_REQ_PAYLOAD {
            return Err(err_invalid_guest_flags(flags, payload_len));
        }
        Ok((opcode, payload_len, seq))
    }

    fn process_guest_rx(
        &mut self,
        idx: usize,
        lookup_resource: &impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo>,
    ) -> Result<(), String> {
        loop {
            if self.clients[idx].tainted {
                return Err(String::from("NVENC guest channel tainted"));
            }
            // Wait for any host-initiated internal unbind/shutdown to complete before consuming
            // the guest's next request so internal cleanup is transparent to single-in-flight guests.
            if let Some(op) = self.clients[idx].pending.as_ref()
                && op.guest_pending().is_none()
            {
                break;
            }
            let (opcode, payload_len, seq) = {
                let buf = self.clients[idx].rx_buf.unread();
                if buf.len() < GUEST_NVENC_HDR_BYTES {
                    break;
                }
                let parsed = match Self::parse_guest_header_at(buf) {
                    Ok(hdr) => hdr,
                    Err(msg) => {
                        self.taint_client(idx);
                        return Err(msg);
                    }
                };
                if buf.len() < GUEST_NVENC_HDR_BYTES + parsed.1 {
                    break;
                }
                parsed
            };
            let total = GUEST_NVENC_HDR_BYTES + payload_len;
            let mut payload = [0u8; MAX_GUEST_REQ_PAYLOAD];
            payload[..payload_len]
                .copy_from_slice(&self.clients[idx].rx_buf.unread()[GUEST_NVENC_HDR_BYTES..total]);
            self.clients[idx].rx_buf.consume(total);

            self.handle_guest_request(idx, opcode, seq, &payload[..payload_len], lookup_resource);
            if self.clients[idx].tainted {
                self.taint_client(idx);
                return Err(String::from("NVENC guest channel tainted"));
            }
        }
        Ok(())
    }

    /// Processes one decoded `"CGPU"` NVENC reply frame from the GPU-service micro-VM.
    pub fn handle_service_frame(
        &mut self,
        frame: Frame,
        lookup_resource: impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo>,
    ) -> Result<(), String> {
        self.handle_service_frame_ref(
            FrameRef {
                header: frame.header,
                payload: &frame.payload,
            },
            lookup_resource,
        )
    }

    /// Processes one borrowed decoded `"CGPU"` NVENC reply frame without copying or allocating.
    pub fn handle_service_frame_ref(
        &mut self,
        frame: FrameRef<'_>,
        lookup_resource: impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo>,
    ) -> Result<(), String> {
        if !Self::is_nvenc_service_frame(frame.header.opcode, frame.header.seq) {
            return Err(err_non_nvenc_service_frame(
                frame.header.opcode,
                frame.header.seq,
            ));
        }
        let Some(idx) = self
            .clients
            .iter()
            .position(|c| c.client_gen_u32() == Some(frame.header.client_generation))
        else {
            // Client already closed while an internal shutdown/unbind was in flight.
            return Ok(());
        };
        let Some(op) = self.clients[idx].pending.take() else {
            // Unexpected unsolicited reply from untrusted service: drop session fail-closed.
            self.clients[idx].drop_session_unconfirmed();
            return Err(String::from(
                "unexpected NVENC reply with no in-flight request",
            ));
        };
        let (expected_op, expected_seq) = op.expected_match();
        if frame.header.opcode != expected_op || frame.header.seq != expected_seq {
            self.clients[idx].drop_session_unconfirmed();
            if let Some((guest_op, guest_seq)) = op.guest_pending() {
                self.clients[idx].enqueue_guest_reply(
                    guest_op,
                    GUEST_STATUS_ENCODE_ERROR,
                    guest_seq,
                    &[],
                );
            }
            return Err(err_service_reply_mismatch(
                frame.header.opcode,
                frame.header.seq,
                expected_op,
                expected_seq,
            ));
        }
        let status = WireStatus::from_u32(frame.header.status_or_flags);

        // If the guest channel was tainted while this service op was in flight, never create a
        // live session or write a guest reply, and release GPU-service encoder ownership if the
        // completed op left the supervisor holding a session.
        if self.clients[idx].tainted {
            self.clients[idx].clear_session();
            self.clients[idx].tx_buf.clear();
            let service_may_still_own = match op {
                PendingServiceOp::InternalShutdown { .. }
                | PendingServiceOp::Shutdown { .. }
                | PendingServiceOp::HelloReset { .. }
                | PendingServiceOp::InitReset { .. } => false,
                PendingServiceOp::Init { .. } => status == Some(WireStatus::Ok),
                PendingServiceOp::Bind { .. }
                | PendingServiceOp::Encode { .. }
                | PendingServiceOp::EncodeChunks { .. }
                | PendingServiceOp::Unbind { .. }
                | PendingServiceOp::InternalUnbind { .. } => !drops_service_session(status),
            };
            if service_may_still_own {
                self.enqueue_internal_shutdown(idx);
            }
            return Ok(());
        }

        match op {
            PendingServiceOp::HelloReset { guest_seq, .. } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    self.clients[idx].clear_session();
                    self.clients[idx].unconfirmed_teardown = false;
                    self.reply_hello(idx, guest_seq);
                } else {
                    self.clients[idx].drop_session_unconfirmed();
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_HELLO,
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                }
            }
            PendingServiceOp::InitReset {
                guest_seq,
                next_init,
                ..
            } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    self.clients[idx].clear_session();
                    self.clients[idx].unconfirmed_teardown = false;
                    self.start_nvenc_init(idx, guest_seq, next_init);
                } else {
                    self.clients[idx].drop_session_unconfirmed();
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_INIT,
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                }
            }
            PendingServiceOp::Init { guest_seq, req, .. } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    let epoch = self.alloc_session_epoch();
                    self.clients[idx].clear_session();
                    self.clients[idx].unconfirmed_teardown = false;
                    self.clients[idx].session = Some(ActiveSession {
                        epoch,
                        width: req.width,
                        height: req.height,
                        last_encode_op: None,
                    });
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_INIT,
                        GUEST_STATUS_OK,
                        guest_seq,
                        &[],
                    );
                } else {
                    if status == Some(WireStatus::Ok) {
                        self.clients[idx].drop_session_unconfirmed();
                    } else {
                        self.clients[idx].clear_session();
                    }
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_INIT,
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                }
            }
            PendingServiceOp::Bind {
                guest_seq,
                slot_id,
                res_handle,
                resource_incarnation,
                session_epoch,
                invalidated,
                ..
            } => {
                if status != Some(WireStatus::Ok) || !frame.payload.is_empty() {
                    if drops_service_session(status) || status == Some(WireStatus::Ok) {
                        self.clients[idx].drop_session_unconfirmed();
                    }
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_BIND_RESOURCE,
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                } else {
                    let grant = self.clients[idx].grant;
                    let still_live = !invalidated
                        && self.clients[idx]
                            .session
                            .is_some_and(|s| s.epoch == session_epoch)
                        && lookup_resource(grant, res_handle)
                            .is_some_and(|info| info.incarnation == resource_incarnation);
                    if !still_live {
                        // Resource was unreffed or recreated while bind was in flight.
                        self.clients[idx].slots[slot_id as usize] = None;
                        self.clients[idx].queue_deferred_unbind(slot_id);
                        self.clients[idx].enqueue_guest_reply(
                            GUEST_OP_BIND_RESOURCE,
                            GUEST_STATUS_STALE_SLOT,
                            guest_seq,
                            &[],
                        );
                    } else {
                        let slot_gen = self.alloc_slot_generation();
                        self.clients[idx].slots[slot_id as usize] = Some(BoundSlot {
                            res_handle,
                            resource_incarnation,
                            slot_generation: slot_gen,
                            session_epoch,
                        });
                        self.clients[idx].enqueue_guest_reply(
                            GUEST_OP_BIND_RESOURCE,
                            GUEST_STATUS_OK,
                            guest_seq,
                            &slot_gen.to_le_bytes(),
                        );
                    }
                }
            }
            PendingServiceOp::Encode {
                guest_seq,
                target,
                slot_id,
                res_handle,
                frame_index,
                invalidated,
                ..
            } => {
                if status != Some(WireStatus::Ok) {
                    if drops_service_session(status) {
                        self.clients[idx].drop_session_unconfirmed();
                    }
                    self.clients[idx].enqueue_guest_reply(
                        target.opcode(),
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                } else {
                    match NvencEncodeRespRef::decode(frame.payload) {
                        Ok(resp)
                            if resp.frame_index == frame_index
                                && resp.total_bitstream_bytes > 0
                                && (resp.total_bitstream_bytes as usize) <= MAX_NVENC_BITSTREAM =>
                        {
                            let total = resp.total_bitstream_bytes as usize;
                            if invalidated {
                                self.clients[idx].enqueue_guest_reply(
                                    target.opcode(),
                                    GUEST_STATUS_STALE_SLOT,
                                    guest_seq,
                                    &[],
                                );
                            } else if resp.chunk.len() == total {
                                match target {
                                    EncodeTarget::Guest => {
                                        self.reply_encoded_guest_frame(
                                            idx,
                                            guest_seq,
                                            frame_index,
                                            resp.encode_us,
                                            resp.picture_type,
                                            resp.chunk,
                                            target,
                                        );
                                    }
                                    EncodeTarget::Vr { .. } => {
                                        let mut bs = self.clients[idx].bitstream_pool.take(total);
                                        bs.extend_from_slice(resp.chunk);
                                        self.reply_encoded_vr_frame(
                                            idx,
                                            guest_seq,
                                            frame_index,
                                            resp.encode_us,
                                            resp.picture_type,
                                            bs,
                                            target,
                                        );
                                    }
                                }
                            } else {
                                let mut assembled = self.clients[idx].bitstream_pool.take(total);
                                assembled.extend_from_slice(resp.chunk);
                                self.request_next_chunk(
                                    idx,
                                    guest_seq,
                                    slot_id,
                                    res_handle,
                                    frame_index,
                                    total,
                                    resp.encode_us,
                                    resp.picture_type,
                                    assembled,
                                    target,
                                );
                                return Ok(());
                            }
                        }
                        _ => {
                            self.clients[idx].drop_session_unconfirmed();
                            self.clients[idx].enqueue_guest_reply(
                                target.opcode(),
                                GUEST_STATUS_ENCODE_ERROR,
                                guest_seq,
                                &[],
                            );
                        }
                    }
                }
            }
            PendingServiceOp::EncodeChunks {
                guest_seq,
                target,
                slot_id,
                res_handle,
                frame_index,
                total_bytes,
                requested_max,
                encode_us,
                picture_type,
                mut assembled,
                invalidated,
                ..
            } => {
                if status != Some(WireStatus::Ok) {
                    self.clients[idx].bitstream_pool.put(assembled);
                    if drops_service_session(status) {
                        self.clients[idx].drop_session_unconfirmed();
                    }
                    self.clients[idx].enqueue_guest_reply(
                        target.opcode(),
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                } else if frame.payload.is_empty()
                    || frame.payload.len() > requested_max
                    || assembled.len().saturating_add(frame.payload.len()) > total_bytes
                {
                    self.clients[idx].bitstream_pool.put(assembled);
                    self.clients[idx].drop_session_unconfirmed();
                    self.clients[idx].enqueue_guest_reply(
                        target.opcode(),
                        GUEST_STATUS_ENCODE_ERROR,
                        guest_seq,
                        &[],
                    );
                } else if invalidated {
                    self.clients[idx].bitstream_pool.put(assembled);
                    self.clients[idx].enqueue_guest_reply(
                        target.opcode(),
                        GUEST_STATUS_STALE_SLOT,
                        guest_seq,
                        &[],
                    );
                } else {
                    assembled.extend_from_slice(frame.payload);
                    if assembled.len() < total_bytes {
                        self.request_next_chunk(
                            idx,
                            guest_seq,
                            slot_id,
                            res_handle,
                            frame_index,
                            total_bytes,
                            encode_us,
                            picture_type,
                            assembled,
                            target,
                        );
                        return Ok(());
                    }
                    match target {
                        EncodeTarget::Guest => {
                            self.reply_encoded_guest_frame(
                                idx,
                                guest_seq,
                                frame_index,
                                encode_us,
                                picture_type,
                                &assembled,
                                target,
                            );
                            self.clients[idx].bitstream_pool.put(assembled);
                        }
                        EncodeTarget::Vr { .. } => {
                            self.reply_encoded_vr_frame(
                                idx,
                                guest_seq,
                                frame_index,
                                encode_us,
                                picture_type,
                                assembled,
                                target,
                            );
                        }
                    }
                }
            }
            PendingServiceOp::Unbind {
                guest_seq, slot_id, ..
            } => {
                self.clients[idx].slots[slot_id as usize] = None;
                let guest_status = if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    GUEST_STATUS_OK
                } else {
                    if drops_service_session(status) || status == Some(WireStatus::Ok) {
                        self.clients[idx].drop_session_unconfirmed();
                    }
                    map_wire_error(status)
                };
                self.clients[idx].enqueue_guest_reply(
                    GUEST_OP_UNBIND_SLOT,
                    guest_status,
                    guest_seq,
                    &[],
                );
            }
            PendingServiceOp::Shutdown { guest_seq, .. } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    self.clients[idx].clear_session();
                    self.clients[idx].unconfirmed_teardown = false;
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_SHUTDOWN,
                        GUEST_STATUS_OK,
                        guest_seq,
                        &[],
                    );
                } else {
                    self.clients[idx].drop_session_unconfirmed();
                    self.clients[idx].enqueue_guest_reply(
                        GUEST_OP_SHUTDOWN,
                        map_wire_error(status),
                        guest_seq,
                        &[],
                    );
                }
            }
            PendingServiceOp::InternalUnbind { .. } => {
                if drops_service_session(status)
                    || (status == Some(WireStatus::Ok) && !frame.payload.is_empty())
                {
                    self.clients[idx].drop_session_unconfirmed();
                }
            }
            PendingServiceOp::InternalShutdown { .. } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    self.clients[idx].clear_session();
                    self.clients[idx].unconfirmed_teardown = false;
                } else {
                    self.clients[idx].drop_session_unconfirmed();
                }
            }
        }

        // If replying to the guest overflowed tx_buf (tainting the channel), drop the session
        // and immediately emit an internal OP_NVENC_SHUTDOWN so encoder ownership is never stranded.
        if self.clients[idx].tainted {
            self.taint_client(idx);
            return Ok(());
        }

        self.flush_deferred_unbinds(idx);
        if self.clients[idx].pending.is_none()
            && !self.clients[idx].tainted
            && !self.clients[idx].rx_buf.is_empty()
        {
            let _ = self.process_guest_rx(idx, &lookup_resource);
        }
        Ok(())
    }

    fn handle_guest_request(
        &mut self,
        idx: usize,
        opcode: u16,
        guest_seq: u64,
        payload: &[u8],
        lookup_resource: &impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo>,
    ) {
        if self.clients[idx].pending.is_some() {
            self.clients[idx].enqueue_guest_reply(opcode, GUEST_STATUS_BUSY, guest_seq, &[]);
            return;
        }
        match opcode {
            GUEST_OP_HELLO => {
                if !payload.is_empty() {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                // A guest-side process restart begins with OP_HELLO; cleanly tear down any stale
                // open session on the GPU service before answering so the fresh client starts clean.
                if !self.service_dead
                    && self.clients[idx].session.is_some()
                    && let Some(cgen) = self.clients[idx].client_gen_u32()
                {
                    let sseq = self.alloc_service_seq();
                    if let Ok(frame) = pack_nvenc_shutdown(cgen, sseq) {
                        self.clients[idx].pending = Some(PendingServiceOp::HelloReset {
                            guest_seq,
                            service_seq: sseq,
                        });
                        self.service_tx_frames.push_back(frame);
                        return;
                    }
                }
                self.clients[idx].clear_session();
                self.reply_hello(idx, guest_seq);
            }
            GUEST_OP_INIT => {
                if payload.len() != 32 {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if !self.is_nvenc_available() {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_UNAVAILABLE,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let req = NvencInitReq {
                    width: read_u32(payload, 0),
                    height: read_u32(payload, 4),
                    fps_num: read_u32(payload, 8),
                    fps_den: read_u32(payload, 12),
                    bitrate_bps: read_u32(payload, 16),
                    max_bitrate_bps: read_u32(payload, 20),
                    codec: read_u32(payload, 24),
                    format: read_u32(payload, 28),
                };
                if !valid_init_req(req) {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if self.clients[idx].session.is_some()
                    && let Some(cgen) = self.clients[idx].client_gen_u32()
                {
                    let sseq = self.alloc_service_seq();
                    if let Ok(frame) = pack_nvenc_shutdown(cgen, sseq) {
                        self.clients[idx].pending = Some(PendingServiceOp::InitReset {
                            guest_seq,
                            service_seq: sseq,
                            next_init: req,
                        });
                        self.service_tx_frames.push_back(frame);
                        return;
                    }
                }
                self.start_nvenc_init(idx, guest_seq, req);
            }
            GUEST_OP_BIND_RESOURCE => {
                if payload.len() != 32 {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if !self.is_nvenc_available() {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_UNAVAILABLE,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let Some(session) = self.clients[idx].session else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                let res_handle = read_u32(payload, 0);
                let slot_id = read_u32(payload, 4);
                let pitch = read_u32(payload, 8);
                let reserved = read_u32(payload, 12);
                let mem_size = read_u64(payload, 16);
                let offset = read_u64(payload, 24);
                if reserved != 0
                    || res_handle == 0
                    || slot_id >= MAX_NVENC_SLOTS
                    || mem_size == 0
                    || offset >= mem_size
                {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let grant = self.clients[idx].grant;
                let Some(live) = lookup_resource(grant, res_handle) else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                if !validate_surface_bounds(session, pitch, mem_size, offset, live.size) {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let Some(cgen) = self.clients[idx].client_gen_u32() else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                let sseq = self.alloc_service_seq();
                let req = NvencBindReq {
                    res_handle,
                    slot_id,
                    pitch,
                    mem_size,
                    offset,
                };
                match pack_nvenc_bind_resource(cgen, sseq, req) {
                    Ok(frame) => {
                        self.clients[idx].pending = Some(PendingServiceOp::Bind {
                            guest_seq,
                            service_seq: sseq,
                            slot_id,
                            res_handle,
                            resource_incarnation: live.incarnation,
                            session_epoch: session.epoch,
                            invalidated: false,
                        });
                        self.service_tx_frames.push_back(frame);
                    }
                    Err(_) => {
                        self.clients[idx].enqueue_guest_reply(
                            opcode,
                            GUEST_STATUS_INVALID,
                            guest_seq,
                            &[],
                        );
                    }
                }
            }
            GUEST_OP_ENCODE_SLOT | GUEST_OP_ENCODE_TO_VR_BUS => {
                let Some(target) = EncodeTarget::parse(opcode, payload) else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                if matches!(target, EncodeTarget::Vr { .. }) {
                    let client = &mut self.clients[idx];
                    if !client.vr_enabled {
                        client.enqueue_guest_reply(
                            opcode,
                            GUEST_STATUS_UNAVAILABLE,
                            guest_seq,
                            &[],
                        );
                        return;
                    }
                    // One in-flight request per grant. Reserve a slot before encoding
                    // so backpressure never drops a completed reference frame.
                    if client.vr_frames.len() >= MAX_VR_FRAMES {
                        client.enqueue_guest_reply(opcode, GUEST_STATUS_BUSY, guest_seq, &[]);
                        return;
                    }
                }
                if !self.is_nvenc_available() {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_UNAVAILABLE,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let Some(session) = self.clients[idx].session else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                let slot_id = read_u32(payload, 0);
                let flags = read_u32(payload, 4) & !NVENC_FLAG_SUBMIT_VR_BUS;
                let slot_generation = read_u64(payload, 8);
                let frame_index = read_u64(payload, 16);
                if slot_id >= MAX_NVENC_SLOTS || (flags & !NVENC_FLAG_FORCE_IDR) != 0 {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let Some(bound) = self.clients[idx].slots[slot_id as usize] else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_STALE_SLOT,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                if bound.slot_generation != slot_generation || bound.session_epoch != session.epoch
                {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_STALE_SLOT,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let grant = self.clients[idx].grant;
                let still_live = lookup_resource(grant, bound.res_handle)
                    .is_some_and(|info| info.incarnation == bound.resource_incarnation);
                if !still_live {
                    self.clients[idx].slots[slot_id as usize] = None;
                    self.clients[idx].queue_deferred_unbind(slot_id);
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_STALE_SLOT,
                        guest_seq,
                        &[],
                    );
                    self.flush_deferred_unbinds(idx);
                    return;
                }
                let Some(cgen) = self.clients[idx].client_gen_u32() else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                // Enforce a fresh IDR on the first frame and whenever the destination changes.
                let effective_flags = if session.last_encode_op != Some(opcode) {
                    flags | NVENC_FLAG_FORCE_IDR
                } else {
                    flags
                };
                let sseq = self.alloc_service_seq();
                match pack_nvenc_encode_slot(cgen, sseq, slot_id, effective_flags, frame_index) {
                    Ok(frame) => {
                        self.clients[idx].pending = Some(PendingServiceOp::Encode {
                            guest_seq,
                            target,
                            service_seq: sseq,
                            slot_id,
                            res_handle: bound.res_handle,
                            frame_index,
                            invalidated: false,
                        });
                        self.service_tx_frames.push_back(frame);
                    }
                    Err(_) => {
                        self.clients[idx].enqueue_guest_reply(
                            opcode,
                            GUEST_STATUS_INVALID,
                            guest_seq,
                            &[],
                        );
                    }
                }
            }
            GUEST_OP_UNBIND_SLOT => {
                if payload.len() != 8 {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                let slot_id = read_u32(payload, 0);
                let reserved = read_u32(payload, 4);
                if reserved != 0 || slot_id >= MAX_NVENC_SLOTS {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if self.clients[idx].session.is_none()
                    || self.clients[idx].slots[slot_id as usize].is_none()
                {
                    // Unbinding an already-unbound or invalidated slot is idempotent.
                    self.clients[idx].enqueue_guest_reply(opcode, GUEST_STATUS_OK, guest_seq, &[]);
                    return;
                }
                self.clients[idx].slots[slot_id as usize] = None;
                let Some(cgen) = self.clients[idx].client_gen_u32() else {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                let sseq = self.alloc_service_seq();
                match pack_nvenc_unbind_slot(cgen, sseq, slot_id) {
                    Ok(frame) => {
                        self.clients[idx].pending = Some(PendingServiceOp::Unbind {
                            guest_seq,
                            service_seq: sseq,
                            slot_id,
                        });
                        self.service_tx_frames.push_back(frame);
                    }
                    Err(_) => {
                        self.clients[idx].enqueue_guest_reply(
                            opcode,
                            GUEST_STATUS_INVALID,
                            guest_seq,
                            &[],
                        );
                    }
                }
            }
            GUEST_OP_SHUTDOWN => {
                if !payload.is_empty() {
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if self.service_dead {
                    self.clients[idx].clear_session();
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_UNAVAILABLE,
                        guest_seq,
                        &[],
                    );
                    return;
                }
                if self.clients[idx].session.is_none() {
                    let st = if self.clients[idx].unconfirmed_teardown {
                        GUEST_STATUS_ENCODE_ERROR
                    } else {
                        GUEST_STATUS_OK
                    };
                    self.clients[idx].enqueue_guest_reply(opcode, st, guest_seq, &[]);
                    return;
                }
                let Some(cgen) = self.clients[idx].client_gen_u32() else {
                    self.clients[idx].drop_session_unconfirmed();
                    self.clients[idx].enqueue_guest_reply(
                        opcode,
                        GUEST_STATUS_INVALID,
                        guest_seq,
                        &[],
                    );
                    return;
                };
                let sseq = self.alloc_service_seq();
                match pack_nvenc_shutdown(cgen, sseq) {
                    Ok(frame) => {
                        self.clients[idx].pending = Some(PendingServiceOp::Shutdown {
                            guest_seq,
                            service_seq: sseq,
                        });
                        self.service_tx_frames.push_back(frame);
                    }
                    Err(_) => {
                        self.clients[idx].drop_session_unconfirmed();
                        self.clients[idx].enqueue_guest_reply(
                            opcode,
                            GUEST_STATUS_ENCODE_ERROR,
                            guest_seq,
                            &[],
                        );
                    }
                }
            }
            _ => {
                self.taint_client(idx);
            }
        }
    }

    fn start_nvenc_init(&mut self, idx: usize, guest_seq: u64, req: NvencInitReq) {
        let Some(cgen) = self.clients[idx].client_gen_u32() else {
            self.clients[idx].enqueue_guest_reply(
                GUEST_OP_INIT,
                GUEST_STATUS_INVALID,
                guest_seq,
                &[],
            );
            return;
        };
        let sseq = self.alloc_service_seq();
        match pack_nvenc_init(cgen, sseq, req) {
            Ok(frame) => {
                self.clients[idx].pending = Some(PendingServiceOp::Init {
                    guest_seq,
                    service_seq: sseq,
                    req,
                });
                self.service_tx_frames.push_back(frame);
            }
            Err(_) => {
                self.clients[idx].enqueue_guest_reply(
                    GUEST_OP_INIT,
                    GUEST_STATUS_INVALID,
                    guest_seq,
                    &[],
                );
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn request_next_chunk(
        &mut self,
        idx: usize,
        guest_seq: u64,
        slot_id: u32,
        res_handle: u32,
        frame_index: u64,
        total_bytes: usize,
        encode_us: u32,
        picture_type: u32,
        assembled: Vec<u8>,
        target: EncodeTarget,
    ) {
        let Some(cgen) = self.clients[idx].client_gen_u32() else {
            self.clients[idx].bitstream_pool.put(assembled);
            self.clients[idx].clear_session();
            self.clients[idx].enqueue_guest_reply(
                target.opcode(),
                GUEST_STATUS_ENCODE_ERROR,
                guest_seq,
                &[],
            );
            return;
        };
        let offset = assembled.len() as u32;
        let remaining = total_bytes.saturating_sub(assembled.len());
        let max_len = remaining.min(MAX_PAYLOAD);
        let sseq = self.alloc_service_seq();
        match pack_nvenc_read_chunk(cgen, sseq, frame_index, offset, max_len as u32) {
            Ok(frame) => {
                self.clients[idx].pending = Some(PendingServiceOp::EncodeChunks {
                    guest_seq,
                    service_seq: sseq,
                    slot_id,
                    res_handle,
                    frame_index,
                    total_bytes,
                    requested_max: max_len,
                    encode_us,
                    picture_type,
                    assembled,
                    invalidated: false,
                    target,
                });
                self.service_tx_frames.push_back(frame);
            }
            Err(_) => {
                self.clients[idx].bitstream_pool.put(assembled);
                self.clients[idx].clear_session();
                self.clients[idx].enqueue_guest_reply(
                    target.opcode(),
                    GUEST_STATUS_ENCODE_ERROR,
                    guest_seq,
                    &[],
                );
            }
        }
    }

    fn reply_hello(&mut self, idx: usize, guest_seq: u64) {
        let mut body = [0u8; 16];
        body[0..4].copy_from_slice(&MAX_NVENC_SLOTS.to_le_bytes());
        body[4..8].copy_from_slice(&(MAX_NVENC_BITSTREAM as u32).to_le_bytes());
        body[8..12].copy_from_slice(&u32::from(self.is_nvenc_available()).to_le_bytes());
        body[12..16].copy_from_slice(&0u32.to_le_bytes());
        self.clients[idx].enqueue_guest_reply(GUEST_OP_HELLO, GUEST_STATUS_OK, guest_seq, &body);
    }

    #[expect(clippy::too_many_arguments)]
    fn write_encoded_header_and_update_session(
        &mut self,
        idx: usize,
        guest_seq: u64,
        frame_index: u64,
        bitstream_len: usize,
        encode_us: u32,
        picture_type: u32,
        guest_payload_bytes: &[u8],
        target: EncodeTarget,
    ) -> Option<(u32, u32)> {
        let payload_len = 24 + guest_payload_bytes.len();
        let total = GUEST_NVENC_HDR_BYTES + payload_len;
        if self.clients[idx].tx_buf.len().saturating_add(total) > MAX_GUEST_TX_BUFFER {
            self.clients[idx].tainted = true;
            return None;
        }
        let hdr = GuestNvencClient::guest_reply_hdr(
            target.opcode(),
            GUEST_STATUS_OK,
            payload_len,
            guest_seq,
        );
        let mut meta = [0u8; 24];
        meta[0..8].copy_from_slice(&frame_index.to_le_bytes());
        meta[8..12].copy_from_slice(&(bitstream_len as u32).to_le_bytes());
        meta[12..16].copy_from_slice(&encode_us.to_le_bytes());
        meta[16..20].copy_from_slice(&picture_type.to_le_bytes());

        self.clients[idx].tx_buf.append_chunks(
            &[&hdr, &meta, guest_payload_bytes],
            total,
            GUEST_TX_COMPACT_CAP,
        );
        let dims = if let Some(session) = self.clients[idx].session.as_mut() {
            session.last_encode_op = Some(target.opcode());
            (session.width, session.height)
        } else {
            (0, 0)
        };
        self.clients[idx].completed_frames = self.clients[idx].completed_frames.saturating_add(1);
        Some(dims)
    }

    #[expect(clippy::too_many_arguments)]
    fn reply_encoded_guest_frame(
        &mut self,
        idx: usize,
        guest_seq: u64,
        frame_index: u64,
        encode_us: u32,
        picture_type: u32,
        bitstream: &[u8],
        target: EncodeTarget,
    ) {
        let _ = self.write_encoded_header_and_update_session(
            idx,
            guest_seq,
            frame_index,
            bitstream.len(),
            encode_us,
            picture_type,
            bitstream,
            target,
        );
    }

    #[expect(clippy::too_many_arguments)]
    fn reply_encoded_vr_frame(
        &mut self,
        idx: usize,
        guest_seq: u64,
        frame_index: u64,
        encode_us: u32,
        picture_type: u32,
        bitstream: Vec<u8>,
        target: EncodeTarget,
    ) {
        let Some((width, height)) = self.write_encoded_header_and_update_session(
            idx,
            guest_seq,
            frame_index,
            bitstream.len(),
            encode_us,
            picture_type,
            &[],
            target,
        ) else {
            self.clients[idx].bitstream_pool.put(bitstream);
            return;
        };
        if let EncodeTarget::Vr {
            pose_seq,
            target_display_ns,
            eye_poses,
        } = target
        {
            self.clients[idx].vr_frames.push_back(CompletedVrEyeFrame {
                frame_index,
                width,
                height,
                pose_seq,
                target_display_ns,
                eye_poses,
                encode_us,
                picture_type,
                bitstream,
            });
        }
    }

    fn flush_deferred_unbinds(&mut self, idx: usize) {
        if self.service_dead
            || self.clients[idx].pending.is_some()
            || self.clients[idx].session.is_none()
        {
            return;
        }
        let Some(slot_id) = self.clients[idx].deferred_unbinds.pop_front() else {
            return;
        };
        let Some(cgen) = self.clients[idx].client_gen_u32() else {
            return;
        };
        let sseq = self.alloc_service_seq();
        if let Ok(frame) = pack_nvenc_unbind_slot(cgen, sseq, slot_id) {
            self.clients[idx].pending =
                Some(PendingServiceOp::InternalUnbind { service_seq: sseq });
            self.service_tx_frames.push_back(frame);
        }
    }

    fn enqueue_internal_shutdown(&mut self, idx: usize) {
        if self.service_dead || self.clients[idx].pending.is_some() {
            return;
        }
        let Some(cgen) = self.clients[idx].client_gen_u32() else {
            return;
        };
        let sseq = self.alloc_service_seq();
        if let Ok(frame) = pack_nvenc_shutdown(cgen, sseq) {
            self.clients[idx].pending =
                Some(PendingServiceOp::InternalShutdown { service_seq: sseq });
            self.service_tx_frames.push_back(frame);
        }
    }

    fn taint_client(&mut self, idx: usize) {
        let had_session = self.clients[idx].session.is_some();
        self.clients[idx].tainted = true;
        self.clients[idx].rx_buf.clear();
        self.clients[idx].tx_buf.clear();
        self.clients[idx].clear_session();
        if had_session {
            self.enqueue_internal_shutdown(idx);
        }
    }

    fn alloc_service_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1) & !NVENC_SEQ_BIT;
        if self.next_seq == 0 {
            self.next_seq = 1;
        }
        NVENC_SEQ_BIT | seq
    }

    fn alloc_session_epoch(&mut self) -> u64 {
        let e = self.next_session_epoch;
        self.next_session_epoch = e.wrapping_add(1).max(1);
        e
    }

    fn alloc_slot_generation(&mut self) -> u64 {
        let g = self.next_slot_generation;
        self.next_slot_generation = g.wrapping_add(1).max(1);
        g
    }
}

fn valid_init_req(req: NvencInitReq) -> bool {
    req.width > 0
        && req.width <= MAX_NVENC_WIDTH
        && req.height > 0
        && req.height <= MAX_NVENC_HEIGHT
        && req.fps_num > 0
        && req.fps_den > 0
        && req.bitrate_bps > 0
        && req.max_bitrate_bps >= req.bitrate_bps
        && req.codec <= MAX_NVENC_CODEC
        && req.format <= MAX_NVENC_FORMAT
}

fn validate_surface_bounds(
    session: ActiveSession,
    pitch: u32,
    mem_size: u64,
    offset: u64,
    live_blob_size: u64,
) -> bool {
    if mem_size == 0 || mem_size > live_blob_size || offset >= mem_size {
        return false;
    }
    let Some(min_row_bytes) = u64::from(session.width).checked_mul(4) else {
        return false;
    };
    let required_bytes = if pitch != 0 {
        let p = u64::from(pitch);
        if p < min_row_bytes {
            return false;
        }
        let Some(n) = p.checked_mul(u64::from(session.height)) else {
            return false;
        };
        n
    } else {
        let Some(n) = min_row_bytes.checked_mul(u64::from(session.height)) else {
            return false;
        };
        n
    };
    let Some(end) = offset.checked_add(required_bytes) else {
        return false;
    };
    end <= mem_size && end <= live_blob_size
}

fn map_wire_error(status: Option<WireStatus>) -> u32 {
    match status {
        Some(WireStatus::Invalid | WireStatus::UnknownClient | WireStatus::Duplicate) => {
            GUEST_STATUS_INVALID
        }
        Some(WireStatus::Capacity) => GUEST_STATUS_CAPACITY,
        Some(WireStatus::Unsupported | WireStatus::WorkerDead) => GUEST_STATUS_UNAVAILABLE,
        // `WireStatus::Ok` only reaches this helper when an empty-payload success reply carried
        // an unexpected payload, so never map it to `GUEST_STATUS_OK`.
        Some(WireStatus::Ok | WireStatus::Renderer) | None => GUEST_STATUS_ENCODE_ERROR,
    }
}

fn drops_service_session(status: Option<WireStatus>) -> bool {
    matches!(
        status,
        Some(WireStatus::Renderer | WireStatus::WorkerDead | WireStatus::UnknownClient) | None
    )
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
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

#[cold]
#[inline(never)]
fn err_invalid_guest_header(magic: u32, version: u16) -> String {
    let mut out = String::with_capacity(64);
    out.push_str("invalid guest NVENC header magic=");
    push_hex_u64_prefixed(&mut out, u64::from(magic));
    out.push_str(" ver=");
    push_u64_dec(&mut out, u64::from(version));
    out
}

#[cold]
#[inline(never)]
fn err_invalid_guest_flags(flags: u32, payload_len: usize) -> String {
    let mut out = String::with_capacity(68);
    out.push_str("invalid guest NVENC flags=");
    push_hex_u64_prefixed(&mut out, u64::from(flags));
    out.push_str(" payload_len=");
    push_u64_dec(&mut out, payload_len as u64);
    out
}

#[cold]
#[inline(never)]
fn err_non_nvenc_service_frame(opcode: Opcode, seq: u64) -> String {
    let op = opcode.debug_name();
    let mut out = String::with_capacity(68 + op.len());
    out.push_str("non-NVENC service frame ");
    out.push_str(op);
    out.push_str(" seq=");
    push_hex_u64_prefixed(&mut out, seq);
    out.push_str(" routed to NvencBridge");
    out
}

#[cold]
#[inline(never)]
fn err_service_reply_mismatch(
    got_op: Opcode,
    got_seq: u64,
    expected_op: Opcode,
    expected_seq: u64,
) -> String {
    let got = got_op.debug_name();
    let expected = expected_op.debug_name();
    let mut out = String::with_capacity(96 + got.len() + expected.len());
    out.push_str("NVENC service reply mismatch: got ");
    out.push_str(got);
    out.push_str(" seq=");
    push_hex_u64_prefixed(&mut out, got_seq);
    out.push_str(", expected ");
    out.push_str(expected);
    out.push_str(" seq=");
    push_hex_u64_prefixed(&mut out, expected_seq);
    out
}
