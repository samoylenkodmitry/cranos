#![forbid(unsafe_code)]
//! Bare-metal CranOS host-owned NVENC co-processor pool (`0xFFFF_FFFC..=0xFFFF_FFFF`).
//!
//! Drives the GPU-service micro-VM strictly as a stateless hardware NVENC silicon co-processor
//! over the trusted `"CGPU"` control stream without exposing desktop capture, input authority,
//! networking, or Quest pairing keys to any Linux VM:
//! - Uses the four reserved host-only `CGPU` channel generations `0xFFFF_FFFC..=0xFFFF_FFFF`
//!   (`0..HOST_NVENC_CHANNELS`), with zero `CLIENT_OPEN` and zero Venus renderer workers.
//! - Allocates up to [`MAX_HOST_NVENC_SLOTS`] (`2`) service-allocated, shrink-sealed, long-term
//!   pinned WB host-RAM pixel slots per channel (`OP_ALLOC_HOST_SLOT = 29`,
//!   `OP_ENCODE_HOST_SLOT = 30`, `OP_FREE_HOST_SLOT = 31`).
//! - Validates every returned PFN run list strictly against GPU-service RAM (`gpu_bar1 = None`),
//!   exact WriteBack caching, exact rounded size (`<= 64 MiB`), zero intra-slot aliasing, global
//!   non-reusable `slot_generation`, zero cross-slot overlap across all host channels, and zero
//!   overlap with Venus app-guest page grants via the external page-table hook.
//! - Enforces explicit writer revocation before `FREE_HOST_SLOT`, explicit encode completion
//!   before slot rewrite or free, orphan-pin preservation across encoder shutdown or worker death
//!   (blocking `INIT` and `RENDERER_DRAIN` until explicit `FREE_HOST_SLOT` completes), and
//!   unconditional handle invalidation on GPU-service VM loss before memory reclamation.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::gpu_protocol::{
    AllocHostSlotRespRef, BitstreamPool, Frame, FrameHeader, FrameRef, InlineWireFrame,
    MAX_HOST_NVENC_SLOT_BYTES, MAX_HOST_NVENC_SLOTS, MAX_PAYLOAD, NvencEncodeRespRef, NvencInitReq,
    Opcode, ServiceBackingRegions, WireStatus, drain_inline_frames_into,
    pack_nvenc_alloc_host_slot, pack_nvenc_encode_host_slot, pack_nvenc_free_host_slot,
    pack_nvenc_init, pack_nvenc_read_chunk, pack_nvenc_shutdown, push_hex_u64_prefixed,
    validate_host_slot_pfn_chunks,
};
use crate::gpu_service::{
    HOST_NVENC_CHANNELS, host_nvenc_channel_gen, host_nvenc_channel_index, is_host_nvenc_generation,
};
use crate::npt_plan::PAGE_4K;
use crate::nvenc_bridge::{MAX_NVENC_BITSTREAM, NVENC_FLAG_FORCE_IDR};
use crate::openai_sse::push_u64_dec;

/// High-bit sequence prefix reserved exclusively for host NVENC channels on `"CGPU"`.
///
/// Disjoint from both `VenusBridge` (bit 63 = 0) and guest `NvencBridge` (bit 63 = 1, bit 62 = 0).
pub const HOST_NVENC_SEQ_BIT: u64 = (1u64 << 63) | (1u64 << 62);

const MAX_HOST_NVENC_WIDTH: u32 = 8192;
const MAX_HOST_NVENC_HEIGHT: u32 = 8192;
const MAX_HOST_NVENC_CODEC: u32 = 1;
const MAX_HOST_NVENC_FORMAT: u32 = 1;
const MAX_TEARDOWN_FREE_ATTEMPTS: u8 = 2;

/// Validated host-RAM pixel mapping for one pinned host NVENC slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSlotMapping {
    pub service_generation: u64,
    pub channel: usize,
    pub slot_id: u32,
    pub slot_generation: u64,
    pub width: u32,
    pub height: u32,
    pub pitch_bytes: u32,
    pub mapped_size: u64,
    pub host_ranges: Vec<Range<u64>>,
}

/// Zero-allocation borrowed pixel mapping returned by [`HostNvencPool::begin_slot_write_ref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSlotMappingRef<'a> {
    pub service_generation: u64,
    pub channel: usize,
    pub slot_id: u32,
    pub slot_generation: u64,
    pub width: u32,
    pub height: u32,
    pub pitch_bytes: u32,
    pub mapped_size: u64,
    pub host_ranges: &'a [Range<u64>],
}

impl HostSlotMappingRef<'_> {
    /// Materializes an owned [`HostSlotMapping`], cloning the scatter-gather range slice.
    pub fn to_owned(self) -> HostSlotMapping {
        HostSlotMapping {
            service_generation: self.service_generation,
            channel: self.channel,
            slot_id: self.slot_id,
            slot_generation: self.slot_generation,
            width: self.width,
            height: self.height,
            pitch_bytes: self.pitch_bytes,
            mapped_size: self.mapped_size,
            host_ranges: self.host_ranges.to_vec(),
        }
    }
}

/// Summary descriptor emitted when `OP_ALLOC_HOST_SLOT` completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSlotDescriptor {
    pub slot_generation: u64,
    pub pitch_bytes: u32,
    pub mapped_size: u64,
}

/// External page-table synchronization operation emitted by [`HostNvencPool::handle_service_frame`].
pub enum HostPageOp<'a> {
    Reserve {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
        host_ranges: &'a [Range<u64>],
    },
    Release {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    },
}

/// Complete Annex-B hardware-encoded frame returned by `OP_ENCODE_HOST_SLOT` (+ `READ_CHUNK`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostEncodedFrame {
    pub channel: usize,
    pub slot_id: u32,
    pub frame_index: u64,
    pub encode_us: u32,
    pub picture_type: u32,
    pub bitstream: Vec<u8>,
}

/// Asynchronous completion event produced by [`HostNvencPool::handle_service_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostNvencEvent {
    Initialized {
        channel: usize,
        result: Result<(), String>,
    },
    SlotAllocated {
        channel: usize,
        slot_id: u32,
        result: Result<HostSlotDescriptor, String>,
    },
    Encoded {
        channel: usize,
        slot_id: u32,
        frame_index: u64,
        result: Result<HostEncodedFrame, String>,
    },
    SlotFreed {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
        result: Result<(), String>,
    },
    Shutdown {
        channel: usize,
        result: Result<(), String>,
    },
    ServiceLost,
}

impl HostNvencEvent {
    pub const fn channel(&self) -> Option<usize> {
        match self {
            Self::Initialized { channel, .. }
            | Self::SlotAllocated { channel, .. }
            | Self::Encoded { channel, .. }
            | Self::SlotFreed { channel, .. }
            | Self::Shutdown { channel, .. } => Some(*channel),
            Self::ServiceLost => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostSlotState {
    Ready,
    Orphan,
    Freeing,
}

#[derive(Clone, Debug)]
struct HostSlot {
    slot_generation: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    mapped_size: u64,
    host_ranges: Vec<Range<u64>>,
    state: HostSlotState,
    writer_active: bool,
    teardown_attempts: u8,
}

#[derive(Clone, Copy, Debug)]
struct ActiveHostSession {
    width: u32,
    height: u32,
    sent_first_frame: bool,
}

#[derive(Clone, Debug)]
enum PendingHostOp {
    Init {
        seq: u64,
        req: NvencInitReq,
    },
    Alloc {
        seq: u64,
        slot_id: u32,
        width: u32,
        height: u32,
        pitch_bytes: u32,
        expected_size: u64,
    },
    Encode {
        seq: u64,
        slot_id: u32,
        frame_index: u64,
    },
    EncodeChunks {
        seq: u64,
        slot_id: u32,
        frame_index: u64,
        total_bytes: usize,
        requested_max: usize,
        encode_us: u32,
        picture_type: u32,
        assembled: Vec<u8>,
    },
    Free {
        seq: u64,
        slot_id: u32,
        slot_generation: u64,
    },
    Shutdown {
        seq: u64,
    },
}

impl PendingHostOp {
    const fn expected_match(&self) -> (Opcode, u64) {
        match self {
            Self::Init { seq, .. } => (Opcode::NvencInit, *seq),
            Self::Alloc { seq, .. } => (Opcode::NvencAllocHostSlot, *seq),
            Self::Encode { seq, .. } => (Opcode::NvencEncodeHostSlot, *seq),
            Self::EncodeChunks { seq, .. } => (Opcode::NvencReadChunk, *seq),
            Self::Free { seq, .. } => (Opcode::NvencFreeHostSlot, *seq),
            Self::Shutdown { seq } => (Opcode::NvencShutdown, *seq),
        }
    }

    const fn is_encoding_slot(&self, slot_id: u32) -> bool {
        matches!(
            self,
            Self::Encode { slot_id: s, .. } | Self::EncodeChunks { slot_id: s, .. } if *s == slot_id
        )
    }
}

struct HostChannel {
    session: Option<ActiveHostSession>,
    slots: [Option<HostSlot>; MAX_HOST_NVENC_SLOTS as usize],
    pending: Option<PendingHostOp>,
    completed_frames: u64,
    bitstream_pool: BitstreamPool,
}

impl HostChannel {
    const fn new() -> Self {
        Self {
            session: None,
            slots: [None, None],
            pending: None,
            completed_frames: 0,
            bitstream_pool: BitstreamPool::new(4),
        }
    }

    fn has_any_pins(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    fn has_active_writers(&self) -> bool {
        self.slots.iter().flatten().any(|slot| slot.writer_active)
    }

    fn orphan_live_slots(&mut self) {
        self.session = None;
        for slot in self.slots.iter_mut().flatten() {
            if slot.state == HostSlotState::Ready {
                slot.state = HostSlotState::Orphan;
            }
        }
    }
}

/// Host-side state machine coordinating the 4 reserved bare-metal NVENC co-processor channels.
pub struct HostNvencPool {
    backing: Option<ServiceBackingRegions>,
    service_generation: u64,
    nvenc_available: bool,
    service_dead: bool,
    draining: bool,
    next_seq: u64,
    channels: [HostChannel; HOST_NVENC_CHANNELS],
    pinned_ranges: Vec<Range<u64>>,
    seen_slot_generations: Vec<u64>,
    tx_frames: VecDeque<InlineWireFrame>,
    events: VecDeque<HostNvencEvent>,
}

impl Default for HostNvencPool {
    fn default() -> Self {
        Self::new()
    }
}

impl HostNvencPool {
    /// Creates an idle host NVENC pool awaiting GPU-service RAM attachment and `OP_HELLO`.
    pub const fn new() -> Self {
        Self {
            backing: None,
            service_generation: 0,
            nvenc_available: false,
            service_dead: false,
            draining: false,
            next_seq: 1,
            channels: [
                HostChannel::new(),
                HostChannel::new(),
                HostChannel::new(),
                HostChannel::new(),
            ],
            pinned_ranges: Vec::new(),
            seen_slot_generations: Vec::new(),
            tx_frames: VecDeque::new(),
            events: VecDeque::new(),
        }
    }

    /// Attaches the GPU-service VM's authorized physical RAM region (`gpu_bar1` is ignored).
    pub fn attach_backing(&mut self, regions: ServiceBackingRegions, service_generation: u64) {
        self.backing = Some(ServiceBackingRegions {
            service_ram_hpa: regions.service_ram_hpa,
            service_ram_bytes: regions.service_ram_bytes,
            gpu_bar1: None,
        });
        self.service_generation = service_generation;
    }

    /// Updates hardware NVENC availability once `OP_HELLO` completes.
    pub fn set_nvenc_available(&mut self, available: bool) {
        self.nvenc_available = available;
    }

    /// Returns `true` when the GPU-service VM advertised NVENC, is alive, has backing attached,
    /// and is not draining for teardown.
    pub const fn is_nvenc_available(&self) -> bool {
        self.nvenc_available && !self.service_dead && !self.draining && self.backing.is_some()
    }

    /// Returns `true` when `header` belongs to a reserved host NVENC channel or uses a host-slot
    /// opcode (`29..=31`).
    pub const fn is_host_nvenc_frame(header: &FrameHeader) -> bool {
        is_host_nvenc_generation(header.client_generation)
            || matches!(
                header.opcode,
                Opcode::NvencAllocHostSlot
                    | Opcode::NvencEncodeHostSlot
                    | Opcode::NvencFreeHostSlot
            )
    }

    /// Returns `true` when complete `"CGPU"` frames are queued for the GPU-service VM.
    pub fn has_service_tx(&self) -> bool {
        !self.tx_frames.is_empty()
    }

    /// Number of queued host->service `"CGPU"` frames awaiting transmission.
    pub fn service_tx_count(&self) -> usize {
        self.tx_frames.len()
    }

    /// Pops the next whole host->service `"CGPU"` frame without mid-frame tearing.
    pub fn pop_service_tx_frame(&mut self) -> Option<Frame> {
        self.tx_frames.pop_front().map(InlineWireFrame::into_frame)
    }

    /// Encodes the next whole host->service `"CGPU"` frame directly into `dst` without
    /// intermediate allocation. Returns `false` when no frame is queued.
    pub fn write_next_service_tx_to_deque(&mut self, dst: &mut VecDeque<u8>) -> bool {
        let Some(frame) = self.tx_frames.pop_front() else {
            return false;
        };
        frame.write_to_deque(dst);
        true
    }

    /// Drains whole queued host->service `"CGPU"` frames directly into `dst` without allocating.
    pub fn drain_service_tx_into(&mut self, dst: &mut [u8]) -> usize {
        drain_inline_frames_into(&mut self.tx_frames, dst)
    }

    /// Returns a consumed `HostEncodedFrame.bitstream` buffer back into `channel`'s pool for
    /// zero-allocation steady-state encoding.
    pub fn recycle_encoded_bitstream(&mut self, channel: usize, bitstream: Vec<u8>) {
        if let Some(ch) = self.channels.get_mut(channel) {
            ch.bitstream_pool.put(bitstream);
        }
    }

    /// Returns `true` while any host NVENC frame is queued or awaiting a GPU-service reply.
    pub fn has_pending_ops(&self) -> bool {
        !self.tx_frames.is_empty() || self.channels.iter().any(|ch| ch.pending.is_some())
    }

    /// Returns `true` while any host NVENC channel holds an active or orphan pinned slot.
    pub fn has_any_pins(&self) -> bool {
        self.channels.iter().any(HostChannel::has_any_pins)
    }

    /// Returns `true` while any host NVENC channel holds an open session, pin, or in-flight op.
    pub fn has_any_live_state(&self) -> bool {
        self.has_pending_ops()
            || self.has_any_pins()
            || self.channels.iter().any(|ch| ch.session.is_some())
    }

    /// Returns `true` while any host slot has an active CPU writer.
    pub fn has_active_writers(&self) -> bool {
        self.channels.iter().any(HostChannel::has_active_writers)
    }

    /// Returns `true` when `channel` has an initialized encoder session.
    pub fn is_channel_initialized(&self, channel: usize) -> bool {
        self.channels
            .get(channel)
            .is_some_and(|ch| ch.session.is_some())
    }

    /// Returns `true` when `channel` currently has a request in flight.
    pub fn is_channel_busy(&self, channel: usize) -> bool {
        self.channels
            .get(channel)
            .is_some_and(|ch| ch.pending.is_some())
    }

    /// Returns `true` when `(channel, slot_id)` is allocated and ready for writing/encoding.
    pub fn is_slot_ready(&self, channel: usize, slot_id: u32) -> bool {
        self.channels
            .get(channel)
            .and_then(|ch| ch.slots.get(slot_id as usize))
            .and_then(Option::as_ref)
            .is_some_and(|slot| slot.state == HostSlotState::Ready)
    }

    /// Returns `true` when `(channel, slot_id)` holds an orphan pin awaiting explicit `FREE`.
    pub fn is_slot_orphan(&self, channel: usize, slot_id: u32) -> bool {
        self.channels
            .get(channel)
            .and_then(|ch| ch.slots.get(slot_id as usize))
            .and_then(Option::as_ref)
            .is_some_and(|slot| slot.state == HostSlotState::Orphan)
    }

    /// Total frames encoded across all host NVENC channels.
    pub fn total_completed_frames(&self) -> u64 {
        self.channels.iter().map(|ch| ch.completed_frames).sum()
    }

    /// Total pinned host-RAM spans currently held across all host NVENC channels.
    pub fn pinned_span_count(&self) -> usize {
        self.pinned_ranges.len()
    }

    /// Total queued completion events across all host NVENC channels.
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` when completion events are queued for the bare-metal VR host.
    pub fn has_events(&self) -> bool {
        !self.events.is_empty()
    }

    /// Pops the oldest completion event across all host NVENC channels.
    pub fn pop_event(&mut self) -> Option<HostNvencEvent> {
        self.events.pop_front()
    }

    /// Pops the oldest completion event matching `channel` (or `ServiceLost`).
    pub fn pop_channel_event(&mut self, channel: usize) -> Option<HostNvencEvent> {
        let pos = self.events.iter().position(|ev| {
            ev.channel() == Some(channel) || matches!(ev, HostNvencEvent::ServiceLost)
        })?;
        self.events.remove(pos)
    }

    /// Initializes one independent bare-metal NVENC channel (`0..HOST_NVENC_CHANNELS`).
    ///
    /// Rejects while the channel already has an open session, an in-flight op, or any active or
    /// orphan pinned slots (forcing explicit `FREE_HOST_SLOT` before re-initializing).
    pub fn init_channel(&mut self, channel: usize, req: NvencInitReq) -> Result<(), String> {
        if !self.is_nvenc_available() {
            return Err(String::from("host NVENC co-processor is not available"));
        }
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| err_invalid_channel(channel))?;
        if !valid_init_req(req) {
            return Err(String::from("invalid host NVENC init parameters"));
        }
        let ch = &self.channels[channel];
        if ch.pending.is_some() {
            return Err(err_channel_msg(channel, " already has an op in flight"));
        }
        if ch.session.is_some() {
            return Err(err_channel_msg(channel, " is already initialized"));
        }
        if ch.has_any_pins() {
            return Err(err_channel_msg(
                channel,
                " still holds orphan pinned slots; FREE them before INIT",
            ));
        }
        let seq = self.alloc_seq();
        let frame = pack_nvenc_init(cgen, seq, req)?;
        self.channels[channel].pending = Some(PendingHostOp::Init { seq, req });
        self.tx_frames.push_back(frame);
        Ok(())
    }

    /// Allocates and long-term pins one shrink-sealed host-RAM pixel slot (`0` or `1`) on
    /// `channel`.
    pub fn alloc_slot(
        &mut self,
        channel: usize,
        slot_id: u32,
        pitch_bytes: u32,
    ) -> Result<(), String> {
        if !self.is_nvenc_available() {
            return Err(String::from("host NVENC co-processor is not available"));
        }
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| err_invalid_channel(channel))?;
        if slot_id >= MAX_HOST_NVENC_SLOTS {
            return Err(err_slot_exceeds(slot_id));
        }
        let ch = &self.channels[channel];
        if ch.pending.is_some() {
            return Err(err_channel_msg(channel, " already has an op in flight"));
        }
        let session = ch
            .session
            .ok_or_else(|| err_channel_msg(channel, " is not initialized"))?;
        if ch.slots[slot_id as usize].is_some() {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " is already allocated or orphaned",
            ));
        }
        let min_pitch = session
            .width
            .checked_mul(4)
            .ok_or_else(|| String::from("host NVENC width overflows BGRA8 pitch"))?;
        if !pitch_bytes.is_multiple_of(4) || pitch_bytes < min_pitch {
            let mut msg = String::with_capacity(64);
            msg.push_str("host NVENC pitch ");
            push_u64_dec(&mut msg, u64::from(pitch_bytes));
            msg.push_str(" must be 4-byte aligned and >= ");
            push_u64_dec(&mut msg, u64::from(min_pitch));
            return Err(msg);
        }
        let raw_bytes = u64::from(pitch_bytes)
            .checked_mul(u64::from(session.height))
            .ok_or_else(|| String::from("host NVENC slot byte size overflows u64"))?;
        let expected_size = raw_bytes
            .checked_next_multiple_of(PAGE_4K)
            .ok_or_else(|| String::from("host NVENC slot page rounding overflows u64"))?;
        if expected_size == 0 || expected_size > MAX_HOST_NVENC_SLOT_BYTES {
            let mut msg = String::with_capacity(64);
            msg.push_str("host NVENC slot size ");
            push_hex_u64_prefixed(&mut msg, expected_size);
            msg.push_str(" exceeds limit ");
            push_hex_u64_prefixed(&mut msg, MAX_HOST_NVENC_SLOT_BYTES);
            return Err(msg);
        }
        let seq = self.alloc_seq();
        let frame = pack_nvenc_alloc_host_slot(cgen, seq, slot_id, pitch_bytes)?;
        self.channels[channel].pending = Some(PendingHostOp::Alloc {
            seq,
            slot_id,
            width: session.width,
            height: session.height,
            pitch_bytes,
            expected_size,
        });
        self.tx_frames.push_back(frame);
        Ok(())
    }

    /// Acquires exclusive CPU write permission for one ready host slot and returns a borrowed
    /// [`HostSlotMappingRef`] without allocating or cloning host ranges.
    pub fn begin_slot_write_ref(
        &mut self,
        channel: usize,
        slot_id: u32,
    ) -> Result<HostSlotMappingRef<'_>, String> {
        if self.service_dead || self.draining {
            return Err(String::from("host NVENC pool is unavailable or draining"));
        }
        let ch = self
            .channels
            .get_mut(channel)
            .ok_or_else(|| err_invalid_channel(channel))?;
        if ch.session.is_none() {
            return Err(err_channel_msg(channel, " is not initialized"));
        }
        if matches!(ch.pending, Some(PendingHostOp::Shutdown { .. })) {
            return Err(err_channel_msg(channel, " is shutting down"));
        }
        if ch
            .pending
            .as_ref()
            .is_some_and(|op| op.is_encoding_slot(slot_id))
        {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " has an encode in flight",
            ));
        }
        let slot = ch
            .slots
            .get_mut(slot_id as usize)
            .and_then(Option::as_mut)
            .ok_or_else(|| err_channel_slot_msg(channel, slot_id, " is not allocated"))?;
        if slot.state != HostSlotState::Ready {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " is not ready for writing",
            ));
        }
        if slot.writer_active {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " already has an active writer",
            ));
        }
        slot.writer_active = true;
        Ok(HostSlotMappingRef {
            service_generation: self.service_generation,
            channel,
            slot_id,
            slot_generation: slot.slot_generation,
            width: slot.width,
            height: slot.height,
            pitch_bytes: slot.pitch_bytes,
            mapped_size: slot.mapped_size,
            host_ranges: &slot.host_ranges,
        })
    }

    /// Acquires exclusive CPU write permission for one ready host slot and returns its validated
    /// host-RAM physical span list.
    ///
    /// Rejects while the slot is currently being encoded, orphaned, freeing, already being
    /// written, or while the channel/service is shutting down.
    pub fn begin_slot_write(
        &mut self,
        channel: usize,
        slot_id: u32,
    ) -> Result<HostSlotMapping, String> {
        self.begin_slot_write_ref(channel, slot_id)
            .map(HostSlotMappingRef::to_owned)
    }

    /// Releases CPU write permission acquired via [`Self::begin_slot_write`].
    pub fn end_slot_write(&mut self, channel: usize, slot_id: u32, slot_generation: u64) {
        if let Some(slot) = self
            .channels
            .get_mut(channel)
            .and_then(|ch| ch.slots.get_mut(slot_id as usize))
            .and_then(Option::as_mut)
            && slot.slot_generation == slot_generation
        {
            slot.writer_active = false;
        }
    }

    /// Submits one ready host slot for hardware NVENC encoding (`OP_ENCODE_HOST_SLOT = 30`).
    ///
    /// Enforces single request in flight per channel, zero active CPU writers on the slot, and a
    /// forced IDR on the first frame after `INIT`.
    pub fn encode_slot(
        &mut self,
        channel: usize,
        slot_id: u32,
        frame_index: u64,
        force_idr: bool,
    ) -> Result<(), String> {
        if !self.is_nvenc_available() {
            return Err(String::from("host NVENC co-processor is not available"));
        }
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| err_invalid_channel(channel))?;
        if slot_id >= MAX_HOST_NVENC_SLOTS {
            return Err(err_slot_exceeds(slot_id));
        }
        let ch = &self.channels[channel];
        if ch.pending.is_some() {
            return Err(err_channel_msg(channel, " already has an op in flight"));
        }
        let session = ch
            .session
            .ok_or_else(|| err_channel_msg(channel, " is not initialized"))?;
        let slot = ch.slots[slot_id as usize]
            .as_ref()
            .ok_or_else(|| err_channel_slot_msg(channel, slot_id, " is not allocated"))?;
        if slot.state != HostSlotState::Ready {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " is not ready to encode",
            ));
        }
        if slot.writer_active {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " still has an active CPU writer",
            ));
        }
        let slot_generation = slot.slot_generation;
        let flags = if force_idr || !session.sent_first_frame {
            NVENC_FLAG_FORCE_IDR
        } else {
            0
        };
        let seq = self.alloc_seq();
        let frame =
            pack_nvenc_encode_host_slot(cgen, seq, slot_id, flags, frame_index, slot_generation)?;
        self.channels[channel].pending = Some(PendingHostOp::Encode {
            seq,
            slot_id,
            frame_index,
        });
        self.tx_frames.push_back(frame);
        Ok(())
    }

    /// Requests explicit pin release (`OP_FREE_HOST_SLOT = 31`) for a `Ready` or `Orphan` slot
    /// after confirming zero active CPU writers remain.
    pub fn free_slot(&mut self, channel: usize, slot_id: u32) -> Result<(), String> {
        if self.service_dead {
            return Err(String::from("GPU-service micro-VM is dead"));
        }
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| err_invalid_channel(channel))?;
        if slot_id >= MAX_HOST_NVENC_SLOTS {
            return Err(err_slot_exceeds(slot_id));
        }
        let ch = &self.channels[channel];
        if ch.pending.is_some() {
            return Err(err_channel_msg(channel, " already has an op in flight"));
        }
        let slot = ch.slots[slot_id as usize]
            .as_ref()
            .ok_or_else(|| err_channel_slot_msg(channel, slot_id, " is not allocated"))?;
        if slot.state == HostSlotState::Freeing {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " is already freeing",
            ));
        }
        if slot.writer_active {
            return Err(err_channel_slot_msg(
                channel,
                slot_id,
                " has an active CPU writer; revoke writers before FREE",
            ));
        }
        let slot_generation = slot.slot_generation;
        let seq = self.alloc_seq();
        let frame = pack_nvenc_free_host_slot(cgen, seq, slot_id, slot_generation)?;
        if let Some(slot) = self.channels[channel].slots[slot_id as usize].as_mut() {
            slot.state = HostSlotState::Freeing;
        }
        self.channels[channel].pending = Some(PendingHostOp::Free {
            seq,
            slot_id,
            slot_generation,
        });
        self.tx_frames.push_back(frame);
        Ok(())
    }

    /// Shuts down the NVENC encoder session on `channel` (`OP_NVENC_SHUTDOWN = 23`).
    ///
    /// Any still-allocated slots transition to `Orphan` on completion and remain pinned until
    /// explicitly released with [`Self::free_slot`].
    pub fn shutdown_channel(&mut self, channel: usize) -> Result<(), String> {
        if self.service_dead {
            return Err(String::from("GPU-service micro-VM is dead"));
        }
        let cgen = host_nvenc_channel_gen(channel).ok_or_else(|| err_invalid_channel(channel))?;
        let ch = &self.channels[channel];
        if ch.pending.is_some() {
            return Err(err_channel_msg(channel, " already has an op in flight"));
        }
        if ch.session.is_none() {
            return Err(err_channel_msg(channel, " has no open session"));
        }
        let seq = self.alloc_seq();
        let frame = pack_nvenc_shutdown(cgen, seq)?;
        self.channels[channel].pending = Some(PendingHostOp::Shutdown { seq });
        self.tx_frames.push_back(frame);
        Ok(())
    }

    /// Returns `true` when cooperative teardown is active on the host NVENC pool.
    pub const fn is_draining(&self) -> bool {
        self.draining
    }

    /// Re-enables host NVENC channels after an idle teardown when `gpu-service` stayed alive
    /// for sibling Venus app guests.
    pub fn resume_after_idle_teardown(&mut self) -> Result<(), String> {
        if self.service_dead {
            return Err(String::from("GPU-service micro-VM is dead"));
        }
        if self.has_any_live_state() {
            return Err(String::from(
                "host NVENC pool still has active teardown state",
            ));
        }
        self.draining = false;
        Ok(())
    }

    /// Enters cooperative teardown mode: blocks new host NVENC work and automatically drives
    /// `FREE_HOST_SLOT` -> `OP_NVENC_SHUTDOWN` on every channel once in-flight ops finish.
    pub fn begin_teardown_all(&mut self) {
        self.draining = true;
        self.advance_teardown();
    }

    /// Advances cooperative teardown on idle channels (called automatically after each reply).
    pub fn advance_teardown(&mut self) {
        if !self.draining || self.service_dead {
            return;
        }
        for channel in 0..HOST_NVENC_CHANNELS {
            if self.channels[channel].pending.is_some() {
                continue;
            }
            let next_free_slot = (0..MAX_HOST_NVENC_SLOTS).find(|&slot_id| {
                self.channels[channel].slots[slot_id as usize]
                    .as_ref()
                    .is_some_and(|slot| {
                        slot.state != HostSlotState::Freeing
                            && !slot.writer_active
                            && slot.teardown_attempts < MAX_TEARDOWN_FREE_ATTEMPTS
                    })
            });
            if let Some(slot_id) = next_free_slot {
                if let Some(slot) = self.channels[channel].slots[slot_id as usize].as_mut() {
                    slot.teardown_attempts = slot.teardown_attempts.saturating_add(1);
                }
                let _ = self.free_slot(channel, slot_id);
                continue;
            }
            if self.channels[channel].session.is_some() {
                let _ = self.shutdown_channel(channel);
            }
        }
    }

    /// Unconditionally invalidates every host NVENC session, pending op, and slot handle on
    /// GPU-service VM loss before the VM's RAM arena is reclaimed.
    pub fn mark_service_dead(&mut self) {
        if self.service_dead {
            return;
        }
        self.service_dead = true;
        self.nvenc_available = false;
        self.tx_frames.clear();
        self.pinned_ranges.clear();
        self.seen_slot_generations.clear();
        for (channel, ch) in self.channels.iter_mut().enumerate() {
            if let Some(op) = ch.pending.take() {
                let err = String::from("GPU-service micro-VM exited");
                match op {
                    PendingHostOp::Init { .. } => {
                        self.events.push_back(HostNvencEvent::Initialized {
                            channel,
                            result: Err(err),
                        })
                    }
                    PendingHostOp::Alloc { slot_id, .. } => {
                        self.events.push_back(HostNvencEvent::SlotAllocated {
                            channel,
                            slot_id,
                            result: Err(err),
                        })
                    }
                    PendingHostOp::Encode {
                        slot_id,
                        frame_index,
                        ..
                    }
                    | PendingHostOp::EncodeChunks {
                        slot_id,
                        frame_index,
                        ..
                    } => {
                        self.events.push_back(HostNvencEvent::Encoded {
                            channel,
                            slot_id,
                            frame_index,
                            result: Err(err),
                        });
                    }
                    PendingHostOp::Free {
                        slot_id,
                        slot_generation,
                        ..
                    } => self.events.push_back(HostNvencEvent::SlotFreed {
                        channel,
                        slot_id,
                        slot_generation,
                        result: Err(err),
                    }),
                    PendingHostOp::Shutdown { .. } => {
                        self.events.push_back(HostNvencEvent::Shutdown {
                            channel,
                            result: Err(err),
                        })
                    }
                }
            }
            ch.session = None;
            ch.slots = [None, None];
            ch.bitstream_pool.clear();
        }
        self.events.push_back(HostNvencEvent::ServiceLost);
    }

    /// Processes one decoded `"CGPU"` frame belonging to a host NVENC channel.
    ///
    /// `page_hook` keeps the unified [`crate::gpu_protocol::GrantedBlobPageTable`] synchronized
    /// with every active or orphan host slot so Venus `MAP_BLOB` can never alias host pixel pages.
    pub fn handle_service_frame(
        &mut self,
        frame: Frame,
        page_hook: impl FnMut(HostPageOp<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.handle_service_frame_ref(
            FrameRef {
                header: frame.header,
                payload: &frame.payload,
            },
            page_hook,
        )
    }

    /// Processes one borrowed decoded `"CGPU"` frame belonging to a host NVENC channel without
    /// copying or allocating on steady-state encode paths.
    pub fn handle_service_frame_ref(
        &mut self,
        frame: FrameRef<'_>,
        mut page_hook: impl FnMut(HostPageOp<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(channel) = host_nvenc_channel_index(frame.header.client_generation) else {
            let mut msg = String::with_capacity(80);
            msg.push_str("host NVENC frame ");
            msg.push_str(frame.header.opcode.debug_name());
            msg.push_str(" carried non-host client_generation ");
            push_hex_u64_prefixed(&mut msg, u64::from(frame.header.client_generation));
            return Err(msg);
        };
        let Some(op) = self.channels[channel].pending.take() else {
            self.channels[channel].orphan_live_slots();
            let mut msg = String::with_capacity(80);
            msg.push_str("unexpected host NVENC reply ");
            msg.push_str(frame.header.opcode.debug_name());
            msg.push_str(" seq=");
            push_hex_u64_prefixed(&mut msg, frame.header.seq);
            msg.push_str(" on idle channel ");
            push_u64_dec(&mut msg, channel as u64);
            return Err(msg);
        };
        let (expected_op, expected_seq) = op.expected_match();
        if frame.header.opcode != expected_op || frame.header.seq != expected_seq {
            self.channels[channel].orphan_live_slots();
            let mut err = String::with_capacity(112);
            err.push_str("host NVENC reply mismatch on channel ");
            push_u64_dec(&mut err, channel as u64);
            err.push_str(": got ");
            err.push_str(frame.header.opcode.debug_name());
            err.push_str(" seq=");
            push_hex_u64_prefixed(&mut err, frame.header.seq);
            err.push_str(", expected ");
            err.push_str(expected_op.debug_name());
            err.push_str(" seq=");
            push_hex_u64_prefixed(&mut err, expected_seq);
            self.push_op_error(channel, &op, err.clone());
            self.advance_teardown();
            return Err(err);
        }
        let status = WireStatus::from_u32(frame.header.status_or_flags);

        match op {
            PendingHostOp::Init { req, .. } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    self.channels[channel].session = Some(ActiveHostSession {
                        width: req.width,
                        height: req.height,
                        sent_first_frame: false,
                    });
                    self.events.push_back(HostNvencEvent::Initialized {
                        channel,
                        result: Ok(()),
                    });
                } else {
                    self.channels[channel].orphan_live_slots();
                    self.events.push_back(HostNvencEvent::Initialized {
                        channel,
                        result: Err(wire_err("NVENC_INIT", status)),
                    });
                }
            }
            PendingHostOp::Alloc {
                slot_id,
                width,
                height,
                pitch_bytes,
                expected_size,
                ..
            } => {
                if status != Some(WireStatus::Ok) {
                    if drops_service_session(status) {
                        self.channels[channel].orphan_live_slots();
                    }
                    self.events.push_back(HostNvencEvent::SlotAllocated {
                        channel,
                        slot_id,
                        result: Err(wire_err("ALLOC_HOST_SLOT", status)),
                    });
                } else {
                    let res = self.finish_alloc_slot(
                        channel,
                        slot_id,
                        width,
                        height,
                        pitch_bytes,
                        expected_size,
                        frame.payload,
                        &mut page_hook,
                    );
                    if res.is_err() {
                        // Do not grant invalid spans; orphan any existing valid slots fail-closed.
                        self.channels[channel].orphan_live_slots();
                    }
                    self.events.push_back(HostNvencEvent::SlotAllocated {
                        channel,
                        slot_id,
                        result: res,
                    });
                }
            }
            PendingHostOp::Encode {
                slot_id,
                frame_index,
                ..
            } => {
                if status != Some(WireStatus::Ok) {
                    if drops_service_session(status) {
                        self.channels[channel].orphan_live_slots();
                    }
                    self.events.push_back(HostNvencEvent::Encoded {
                        channel,
                        slot_id,
                        frame_index,
                        result: Err(wire_err("ENCODE_HOST_SLOT", status)),
                    });
                } else {
                    match NvencEncodeRespRef::decode(frame.payload) {
                        Ok(resp)
                            if resp.frame_index == frame_index
                                && (resp.total_bitstream_bytes as usize) <= MAX_NVENC_BITSTREAM =>
                        {
                            let total = resp.total_bitstream_bytes as usize;
                            let mut assembled = self.channels[channel].bitstream_pool.take(total);
                            assembled.extend_from_slice(resp.chunk);
                            if resp.chunk.len() == total {
                                if let Some(sess) = self.channels[channel].session.as_mut() {
                                    sess.sent_first_frame = true;
                                }
                                self.channels[channel].completed_frames =
                                    self.channels[channel].completed_frames.saturating_add(1);
                                self.events.push_back(HostNvencEvent::Encoded {
                                    channel,
                                    slot_id,
                                    frame_index,
                                    result: Ok(HostEncodedFrame {
                                        channel,
                                        slot_id,
                                        frame_index,
                                        encode_us: resp.encode_us,
                                        picture_type: resp.picture_type,
                                        bitstream: assembled,
                                    }),
                                });
                            } else {
                                self.request_next_chunk(
                                    channel,
                                    slot_id,
                                    frame_index,
                                    total,
                                    resp.encode_us,
                                    resp.picture_type,
                                    assembled,
                                );
                                return Ok(());
                            }
                        }
                        Ok(resp) => {
                            self.channels[channel].orphan_live_slots();
                            let mut msg = String::with_capacity(72);
                            msg.push_str("ENCODE_HOST_SLOT invalid metadata frame_index=");
                            push_u64_dec(&mut msg, resp.frame_index);
                            msg.push_str(" total=");
                            push_u64_dec(&mut msg, u64::from(resp.total_bitstream_bytes));
                            self.events.push_back(HostNvencEvent::Encoded {
                                channel,
                                slot_id,
                                frame_index,
                                result: Err(msg),
                            });
                        }
                        Err(err) => {
                            self.channels[channel].orphan_live_slots();
                            self.events.push_back(HostNvencEvent::Encoded {
                                channel,
                                slot_id,
                                frame_index,
                                result: Err(err),
                            });
                        }
                    }
                }
            }
            PendingHostOp::EncodeChunks {
                slot_id,
                frame_index,
                total_bytes,
                requested_max,
                encode_us,
                picture_type,
                mut assembled,
                ..
            } => {
                if status != Some(WireStatus::Ok) {
                    self.channels[channel].bitstream_pool.put(assembled);
                    if drops_service_session(status) {
                        self.channels[channel].orphan_live_slots();
                    }
                    self.events.push_back(HostNvencEvent::Encoded {
                        channel,
                        slot_id,
                        frame_index,
                        result: Err(wire_err("NVENC_READ_CHUNK", status)),
                    });
                } else if frame.payload.is_empty()
                    || frame.payload.len() > requested_max
                    || assembled.len().saturating_add(frame.payload.len()) > total_bytes
                {
                    let got_len = frame.payload.len();
                    let assembled_len = assembled.len();
                    self.channels[channel].bitstream_pool.put(assembled);
                    self.channels[channel].orphan_live_slots();
                    let mut msg = String::with_capacity(96);
                    msg.push_str("NVENC_READ_CHUNK invalid chunk len ");
                    push_u64_dec(&mut msg, got_len as u64);
                    msg.push_str(" (requested_max=");
                    push_u64_dec(&mut msg, requested_max as u64);
                    msg.push_str(", assembled=");
                    push_u64_dec(&mut msg, assembled_len as u64);
                    msg.push_str(", total=");
                    push_u64_dec(&mut msg, total_bytes as u64);
                    msg.push(')');
                    self.events.push_back(HostNvencEvent::Encoded {
                        channel,
                        slot_id,
                        frame_index,
                        result: Err(msg),
                    });
                } else {
                    assembled.extend_from_slice(frame.payload);
                    if assembled.len() < total_bytes {
                        self.request_next_chunk(
                            channel,
                            slot_id,
                            frame_index,
                            total_bytes,
                            encode_us,
                            picture_type,
                            assembled,
                        );
                        return Ok(());
                    }
                    if let Some(sess) = self.channels[channel].session.as_mut() {
                        sess.sent_first_frame = true;
                    }
                    self.channels[channel].completed_frames =
                        self.channels[channel].completed_frames.saturating_add(1);
                    self.events.push_back(HostNvencEvent::Encoded {
                        channel,
                        slot_id,
                        frame_index,
                        result: Ok(HostEncodedFrame {
                            channel,
                            slot_id,
                            frame_index,
                            encode_us,
                            picture_type,
                            bitstream: assembled,
                        }),
                    });
                }
            }
            PendingHostOp::Free {
                slot_id,
                slot_generation,
                ..
            } => {
                if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    if let Some(slot) = self.channels[channel].slots[slot_id as usize].take() {
                        for range in &slot.host_ranges {
                            if let Ok(pos) = self
                                .pinned_ranges
                                .binary_search_by_key(&range.start, |r| r.start)
                            {
                                self.pinned_ranges.remove(pos);
                            }
                        }
                    }
                    let _ = page_hook(HostPageOp::Release {
                        channel,
                        slot_id,
                        slot_generation,
                    });
                    self.events.push_back(HostNvencEvent::SlotFreed {
                        channel,
                        slot_id,
                        slot_generation,
                        result: Ok(()),
                    });
                } else {
                    // Service kept the pin (e.g. worker died mid-UNREGISTER_SLOT or error).
                    // Retain the slot as Orphan so INIT/RENDERER_DRAIN stay blocked until a
                    // subsequent FREE_HOST_SLOT succeeds or the GPU-service VM exits.
                    if drops_service_session(status) {
                        self.channels[channel].orphan_live_slots();
                    }
                    if let Some(slot) = self.channels[channel].slots[slot_id as usize].as_mut() {
                        slot.state = HostSlotState::Orphan;
                    }
                    self.events.push_back(HostNvencEvent::SlotFreed {
                        channel,
                        slot_id,
                        slot_generation,
                        result: Err(wire_err("FREE_HOST_SLOT", status)),
                    });
                }
            }
            PendingHostOp::Shutdown { .. } => {
                // Any allocated slots stay pinned as Orphan until explicit FREE_HOST_SLOT.
                self.channels[channel].orphan_live_slots();
                let result = if status == Some(WireStatus::Ok) && frame.payload.is_empty() {
                    Ok(())
                } else {
                    Err(wire_err("NVENC_SHUTDOWN", status))
                };
                self.events
                    .push_back(HostNvencEvent::Shutdown { channel, result });
            }
        }

        self.advance_teardown();
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn finish_alloc_slot(
        &mut self,
        channel: usize,
        slot_id: u32,
        width: u32,
        height: u32,
        pitch_bytes: u32,
        expected_size: u64,
        payload: &[u8],
        page_hook: &mut impl FnMut(HostPageOp<'_>) -> Result<(), String>,
    ) -> Result<HostSlotDescriptor, String> {
        let backing = self
            .backing
            .as_ref()
            .ok_or_else(|| String::from("GPU-service RAM backing not attached"))?;
        let resp = AllocHostSlotRespRef::decode(payload)?;
        let seen_dup = match self.seen_slot_generations.last() {
            Some(&last) if resp.slot_generation > last => false,
            Some(&last) if resp.slot_generation == last => true,
            Some(_) => self
                .seen_slot_generations
                .binary_search(&resp.slot_generation)
                .is_ok(),
            None => false,
        };
        if seen_dup {
            let mut msg = String::with_capacity(56);
            msg.push_str("ALLOC_HOST_SLOT reused duplicate slot_generation ");
            push_u64_dec(&mut msg, resp.slot_generation);
            return Err(msg);
        }
        let host_ranges = validate_host_slot_pfn_chunks(backing, expected_size, &resp)?;
        for range in &host_ranges {
            let pos = self.pinned_ranges.partition_point(|r| r.start < range.end);
            if pos > 0 {
                let existing = &self.pinned_ranges[pos - 1];
                if existing.end > range.start {
                    let mut msg = String::with_capacity(96);
                    msg.push_str("ALLOC_HOST_SLOT host range ");
                    push_hex_u64_prefixed(&mut msg, range.start);
                    msg.push_str("..");
                    push_hex_u64_prefixed(&mut msg, range.end);
                    msg.push_str(" overlaps existing host pin ");
                    push_hex_u64_prefixed(&mut msg, existing.start);
                    msg.push_str("..");
                    push_hex_u64_prefixed(&mut msg, existing.end);
                    return Err(msg);
                }
            }
        }
        page_hook(HostPageOp::Reserve {
            channel,
            slot_id,
            slot_generation: resp.slot_generation,
            host_ranges: &host_ranges,
        })?;
        self.pinned_ranges.reserve(host_ranges.len());
        for range in &host_ranges {
            let pos = self
                .pinned_ranges
                .partition_point(|r| r.start < range.start);
            self.pinned_ranges.insert(pos, range.clone());
        }
        match self.seen_slot_generations.last() {
            Some(&last) if resp.slot_generation > last => {
                self.seen_slot_generations.push(resp.slot_generation);
            }
            None => self.seen_slot_generations.push(resp.slot_generation),
            Some(_) => {
                if let Err(pos) = self
                    .seen_slot_generations
                    .binary_search(&resp.slot_generation)
                {
                    self.seen_slot_generations.insert(pos, resp.slot_generation);
                }
            }
        }
        let mapped_size = resp.map.mapped_size;
        let slot_generation = resp.slot_generation;
        self.channels[channel].slots[slot_id as usize] = Some(HostSlot {
            slot_generation,
            width,
            height,
            pitch_bytes,
            mapped_size,
            host_ranges,
            state: HostSlotState::Ready,
            writer_active: false,
            teardown_attempts: 0,
        });
        Ok(HostSlotDescriptor {
            slot_generation,
            pitch_bytes,
            mapped_size,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn request_next_chunk(
        &mut self,
        channel: usize,
        slot_id: u32,
        frame_index: u64,
        total_bytes: usize,
        encode_us: u32,
        picture_type: u32,
        assembled: Vec<u8>,
    ) {
        let Some(cgen) = host_nvenc_channel_gen(channel) else {
            self.channels[channel].bitstream_pool.put(assembled);
            return;
        };
        let offset = assembled.len() as u32;
        let remaining = total_bytes.saturating_sub(assembled.len());
        let max_len = remaining.min(MAX_PAYLOAD);
        let seq = self.alloc_seq();
        match pack_nvenc_read_chunk(cgen, seq, frame_index, offset, max_len as u32) {
            Ok(frame) => {
                self.channels[channel].pending = Some(PendingHostOp::EncodeChunks {
                    seq,
                    slot_id,
                    frame_index,
                    total_bytes,
                    requested_max: max_len,
                    encode_us,
                    picture_type,
                    assembled,
                });
                self.tx_frames.push_back(frame);
            }
            Err(err) => {
                self.channels[channel].bitstream_pool.put(assembled);
                self.channels[channel].orphan_live_slots();
                self.events.push_back(HostNvencEvent::Encoded {
                    channel,
                    slot_id,
                    frame_index,
                    result: Err(err),
                });
            }
        }
    }

    fn push_op_error(&mut self, channel: usize, op: &PendingHostOp, err: String) {
        match op {
            PendingHostOp::Init { .. } => {
                self.events.push_back(HostNvencEvent::Initialized {
                    channel,
                    result: Err(err),
                });
            }
            PendingHostOp::Alloc { slot_id, .. } => {
                self.events.push_back(HostNvencEvent::SlotAllocated {
                    channel,
                    slot_id: *slot_id,
                    result: Err(err),
                });
            }
            PendingHostOp::Encode {
                slot_id,
                frame_index,
                ..
            }
            | PendingHostOp::EncodeChunks {
                slot_id,
                frame_index,
                ..
            } => {
                self.events.push_back(HostNvencEvent::Encoded {
                    channel,
                    slot_id: *slot_id,
                    frame_index: *frame_index,
                    result: Err(err),
                });
            }
            PendingHostOp::Free {
                slot_id,
                slot_generation,
                ..
            } => {
                if let Some(slot) = self.channels[channel].slots[*slot_id as usize].as_mut() {
                    slot.state = HostSlotState::Orphan;
                }
                self.events.push_back(HostNvencEvent::SlotFreed {
                    channel,
                    slot_id: *slot_id,
                    slot_generation: *slot_generation,
                    result: Err(err),
                });
            }
            PendingHostOp::Shutdown { .. } => {
                self.events.push_back(HostNvencEvent::Shutdown {
                    channel,
                    result: Err(err),
                });
            }
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        let next = s.wrapping_add(1) & !HOST_NVENC_SEQ_BIT;
        self.next_seq = next.max(1);
        HOST_NVENC_SEQ_BIT | s
    }
}

/// Copies packed linear pixel bytes into a scatter-gather list of validated WB host-RAM spans.
///
/// Pure bounds-checked byte-offset planner shared between kernel writes and host-side tests.
pub fn write_scatter_gather_rows(
    host_ranges: &[Range<u64>],
    dst_pitch: u32,
    height: u32,
    src_row_bytes: usize,
    src_stride: usize,
    src: &[u8],
    mut write_span: impl FnMut(u64, &[u8]),
) -> Result<(), String> {
    let dst_pitch = dst_pitch as usize;
    let height = height as usize;
    if dst_pitch == 0 || height == 0 || src_row_bytes == 0 || src_row_bytes > dst_pitch {
        return Err(String::from("invalid host NVENC row copy geometry"));
    }
    if src_stride < src_row_bytes {
        return Err(String::from("source stride smaller than row bytes"));
    }
    let min_src = (height - 1)
        .checked_mul(src_stride)
        .and_then(|n| n.checked_add(src_row_bytes))
        .ok_or_else(|| String::from("source pixel buffer size overflows usize"))?;
    if src.len() < min_src {
        let mut msg = String::with_capacity(64);
        msg.push_str("source pixel buffer ");
        push_u64_dec(&mut msg, src.len() as u64);
        msg.push_str(" smaller than required ");
        push_u64_dec(&mut msg, min_src as u64);
        return Err(msg);
    }
    let total_dst = dst_pitch
        .checked_mul(height)
        .ok_or_else(|| String::from("destination pixel size overflows usize"))?;
    let total_spans: u64 = host_ranges
        .iter()
        .try_fold(0u64, |acc, r| {
            acc.checked_add(r.end.saturating_sub(r.start))
        })
        .ok_or_else(|| String::from("host span total length overflows u64"))?;
    if (total_dst as u64) > total_spans {
        let mut msg = String::with_capacity(72);
        msg.push_str("destination pixel bytes ");
        push_u64_dec(&mut msg, total_dst as u64);
        msg.push_str(" exceed pinned host spans ");
        push_u64_dec(&mut msg, total_spans);
        return Err(msg);
    }

    let mut span_idx = 0usize;
    let mut span_off = 0u64;
    let row_pad = dst_pitch - src_row_bytes;
    if row_pad == 0 && src_stride == src_row_bytes {
        // Packed linear surface: stream whole span chunks without per-scanline splitting.
        let mut rem = &src[..total_dst];
        while !rem.is_empty() {
            let range = host_ranges
                .get(span_idx)
                .ok_or_else(|| String::from("host span list exhausted during write"))?;
            let avail = (range.end - range.start) as usize;
            let take = rem.len().min(avail);
            write_span(range.start, &rem[..take]);
            rem = &rem[take..];
            span_idx += 1;
        }
        return Ok(());
    }
    for y in 0..height {
        let row_start = y * src_stride;
        let mut row = &src[row_start..row_start + src_row_bytes];
        while !row.is_empty() {
            let range = host_ranges
                .get(span_idx)
                .ok_or_else(|| String::from("host span list exhausted during write"))?;
            let avail = ((range.end - range.start) - span_off) as usize;
            let take = row.len().min(avail);
            let addr = range.start + span_off;
            write_span(addr, &row[..take]);
            row = &row[take..];
            span_off += take as u64;
            if span_off == range.end - range.start {
                span_idx += 1;
                span_off = 0;
            }
        }
        let mut rem = row_pad as u64;
        while rem > 0 {
            let range = host_ranges
                .get(span_idx)
                .ok_or_else(|| String::from("host span list exhausted during skip"))?;
            let avail = (range.end - range.start).saturating_sub(span_off);
            let step = rem.min(avail);
            span_off += step;
            rem -= step;
            if span_off == range.end - range.start {
                span_idx += 1;
                span_off = 0;
            }
        }
    }
    Ok(())
}

fn valid_init_req(req: NvencInitReq) -> bool {
    req.width >= 16
        && req.height >= 16
        && req.width <= MAX_HOST_NVENC_WIDTH
        && req.height <= MAX_HOST_NVENC_HEIGHT
        && req.fps_num > 0
        && req.fps_den > 0
        && req.codec <= MAX_HOST_NVENC_CODEC
        && req.format <= MAX_HOST_NVENC_FORMAT
}

const fn drops_service_session(status: Option<WireStatus>) -> bool {
    matches!(status, Some(WireStatus::WorkerDead | WireStatus::Renderer))
}

#[cold]
fn err_invalid_channel(channel: usize) -> String {
    let mut msg = String::with_capacity(32);
    msg.push_str("invalid host NVENC channel ");
    push_u64_dec(&mut msg, channel as u64);
    msg
}

#[cold]
fn err_slot_exceeds(slot_id: u32) -> String {
    let mut msg = String::with_capacity(40);
    msg.push_str("host NVENC slot ");
    push_u64_dec(&mut msg, u64::from(slot_id));
    msg.push_str(" exceeds max ");
    push_u64_dec(&mut msg, u64::from(MAX_HOST_NVENC_SLOTS));
    msg
}

#[cold]
fn err_channel_msg(channel: usize, suffix: &str) -> String {
    let mut msg = String::with_capacity(24 + suffix.len());
    msg.push_str("host NVENC channel ");
    push_u64_dec(&mut msg, channel as u64);
    msg.push_str(suffix);
    msg
}

#[cold]
fn err_channel_slot_msg(channel: usize, slot_id: u32, suffix: &str) -> String {
    let mut msg = String::with_capacity(32 + suffix.len());
    msg.push_str("host NVENC channel ");
    push_u64_dec(&mut msg, channel as u64);
    msg.push_str(" slot ");
    push_u64_dec(&mut msg, u64::from(slot_id));
    msg.push_str(suffix);
    msg
}

#[cold]
fn wire_err(op: &str, status: Option<WireStatus>) -> String {
    let mut msg = String::with_capacity(op.len() + 48);
    msg.push_str(op);
    match status {
        Some(st) => {
            msg.push_str(" failed with GPU-service status ");
            msg.push_str(st.debug_name());
        }
        None => msg.push_str(" failed with unknown GPU-service status"),
    }
    msg
}
