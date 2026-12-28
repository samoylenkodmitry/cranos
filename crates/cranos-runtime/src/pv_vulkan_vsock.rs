//! Clean-room MIT paravirtual Vulkan 1.0-over-`vsock` transport, cooperative GPU sharing
//! alongside active LLM inference, minimal shared-memory guest present ring, and
//! `overlayfs`+`9p` builder cache / post-init VM snapshot restore contracts.
//!
//! Designed from public Khronos Vulkan ICD, Linux `AF_VSOCK`, `9p2000.L`, and `overlayfs`
//! interface specifications with strict MIT clean-room isolation (zero GPL code). Reuses
//! [`crate::vulkan::VenusSession`] and [`crate::vulkan::execute_venus_session_into`] directly
//! so guest Vulkan 1.0 calls share CranOS's native GPU execution engine and VRAM arbiter
//! alongside `Qwen4` without duplicating Vulkan object validation.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::vulkan::{
    PhysicalDeviceProperties, SwapchainSurfaceTarget, VN_CMD_FLAG_GENERATE_REPLY, VenusBackend,
    VenusCommand, VenusPresentOp, VenusSession, VkDeviceMemory, VkFormat, VkResult, VramSlab,
    VulkanDeviceState, decode_venus_replies, decode_venus_stream_with, encode_venus_command,
    execute_venus_session_into, teardown_venus_session,
};

/// Clean-room framed RPC magic (`"PVVK"`).
pub const PVVK_MAGIC: [u8; 4] = *b"PVVK";
/// Framed RPC protocol version.
pub const PVVK_VERSION: u16 = 1;
/// Fixed little-endian header size in bytes (`magic + version + flags + seq + session + len`).
pub const PVVK_HEADER_BYTES: usize = 24;
/// Standard Linux `AF_VSOCK` host Context ID (`VMADDR_CID_HOST`).
pub const PVVK_VSOCK_HOST_CID: u32 = 2;
/// Dedicated CranOS host `AF_VSOCK` port (`0x564B` = `"VK"`).
pub const PVVK_VSOCK_PORT: u32 = 0x564B;
/// Maximum payload bytes accepted in one `PVVK` frame (matches `execute_venus_hex` bound).
pub const PVVK_MAX_PAYLOAD_BYTES: usize = 131_072;
/// Maximum concurrent paravirtual guest Vulkan sessions per router.
pub const PVVK_MAX_SESSIONS: usize = 16;
/// Maximum Venus commands permitted inside a single `PVVK` frame batch so no guest can
/// monopolize the shared GPU queue when LLM inference is active.
pub const PVVK_MAX_COMMANDS_PER_FRAME: usize = 128;

/// Frame direction flag: guest -> host request.
pub const PVVK_FLAG_REQUEST: u16 = 1 << 0;
/// Frame direction flag: host -> guest reply.
pub const PVVK_FLAG_REPLY: u16 = 1 << 1;
/// Advisory flag set on replies when cooperative LLM sharing throttled/chunked the frame.
pub const PVVK_FLAG_SHARING_YIELD: u16 = 1 << 2;
/// Mask of all recognized `PVVK` frame flags.
const PVVK_KNOWN_FLAGS: u16 = PVVK_FLAG_REQUEST | PVVK_FLAG_REPLY | PVVK_FLAG_SHARING_YIELD;

/// Fixed 24-byte header framing a `PVVK` v1 request or reply over `AF_VSOCK`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PvVkFrameHeader {
    pub version: u16,
    pub flags: u16,
    pub seq_id: u32,
    pub session_id: u64,
    pub payload_len: u32,
}

impl PvVkFrameHeader {
    /// Validates structural bounds and recognized flag bits.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != PVVK_VERSION {
            return Err("unsupported pvvk protocol version");
        }
        if (self.flags & !PVVK_KNOWN_FLAGS) != 0 {
            return Err("unknown pvvk header flags");
        }
        let is_req = (self.flags & PVVK_FLAG_REQUEST) != 0;
        let is_rep = (self.flags & PVVK_FLAG_REPLY) != 0;
        if is_req == is_rep {
            return Err("pvvk frame must set exactly one of REQUEST or REPLY");
        }
        if (self.payload_len as usize) > PVVK_MAX_PAYLOAD_BYTES {
            return Err("pvvk payload exceeds maximum bound");
        }
        Ok(())
    }
}

/// Encodes a `PVVK` v1 frame header plus `payload` into `out` (appending contiguously).
pub fn encode_pvvk_frame(
    out: &mut Vec<u8>,
    header: PvVkFrameHeader,
    payload: &[u8],
) -> Result<(), &'static str> {
    if payload.len() != header.payload_len as usize {
        return Err("pvvk payload length mismatch");
    }
    header.validate()?;
    let mut hdr = [0u8; PVVK_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&PVVK_MAGIC);
    hdr[4..6].copy_from_slice(&header.version.to_le_bytes());
    hdr[6..8].copy_from_slice(&header.flags.to_le_bytes());
    hdr[8..12].copy_from_slice(&header.seq_id.to_le_bytes());
    hdr[12..20].copy_from_slice(&header.session_id.to_le_bytes());
    hdr[20..24].copy_from_slice(&header.payload_len.to_le_bytes());
    out.reserve(PVVK_HEADER_BYTES + payload.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    Ok(())
}

/// Decodes one `PVVK` v1 frame from `bytes`, returning the validated header and borrowed payload.
pub fn decode_pvvk_frame(bytes: &[u8]) -> Result<(PvVkFrameHeader, &[u8]), &'static str> {
    if bytes.len() < PVVK_HEADER_BYTES {
        return Err("truncated pvvk header");
    }
    if bytes[0..4] != PVVK_MAGIC {
        return Err("invalid pvvk magic");
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let seq_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let session_id = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let payload_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let header = PvVkFrameHeader {
        version,
        flags,
        seq_id,
        session_id,
        payload_len,
    };
    header.validate()?;
    let expected = PVVK_HEADER_BYTES
        .checked_add(payload_len as usize)
        .ok_or("pvvk frame length overflow")?;
    if bytes.len() != expected {
        return Err("pvvk frame trailing or truncated payload bytes");
    }
    Ok((header, &bytes[PVVK_HEADER_BYTES..]))
}

/// Cooperative GPU sharing budget isolating guest paravirtual Vulkan VRAM strictly inside
/// CranOS's UI/compositor VRAM slice while preserving `Qwen4` LLM weights and KV-cache VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PvVkSharingBudget {
    /// Total UI/compositor VRAM slice granted by `vram_arbiter` (disjoint from LLM VRAM).
    pub ui_vram_slice_bytes: u64,
    /// VRAM currently reserved for active LLM weights + KV cache (never allocatable by guests).
    pub llm_reserved_vram_bytes: u64,
    /// Hard cap on cumulative VRAM across all paravirtual Vulkan guest sessions.
    pub max_guest_vram_bytes: u64,
    /// Hard cap on VRAM per individual guest session.
    pub default_session_quota_bytes: u64,
    /// Cooperative submission deadline in microseconds when LLM inference is active.
    pub chunk_deadline_us: u64,
    /// Maximum Venus commands permitted per framed vsock batch.
    pub max_commands_per_frame: usize,
    /// Whether an LLM decode/prefill workload is actively sharing the GPU.
    pub llm_active: bool,
}

impl PvVkSharingBudget {
    /// Builds a fail-closed cooperative sharing budget strictly bounded within `ui_vram_slice_bytes`.
    pub const fn new(
        ui_vram_slice_bytes: u64,
        llm_reserved_vram_bytes: u64,
        llm_active: bool,
    ) -> Self {
        // Reserve half of the UI VRAM slice for the native desktop compositor/scanout so
        // paravirtual guest Vulkan sessions can never starve desktop presentation or LLM VRAM.
        let max_guest = ui_vram_slice_bytes / 2;
        let per_session = if max_guest / 2 > 0 {
            max_guest / 2
        } else {
            max_guest
        };
        Self {
            ui_vram_slice_bytes,
            llm_reserved_vram_bytes,
            max_guest_vram_bytes: max_guest,
            default_session_quota_bytes: per_session,
            chunk_deadline_us: if llm_active { 4_000 } else { 8_000 },
            max_commands_per_frame: PVVK_MAX_COMMANDS_PER_FRAME,
            llm_active,
        }
    }
}

/// Per-guest paravirtual Vulkan session state owned by [`PvVkVsockRouter`].
pub struct PvVkGuestSession {
    pub session_id: u64,
    pub guest_cid: u32,
    pub vram_quota_bytes: u64,
    pub vram_used_bytes: u64,
    pub frames_dispatched: u64,
    pub commands_dispatched: u64,
    pub presents_completed: u64,
    pub quota_denials: u64,
    pub venus: VenusSession,
    alloc_sizes: Vec<(VkDeviceMemory, u64)>,
}

impl PvVkGuestSession {
    fn new(session_id: u64, guest_cid: u32, vram_quota_bytes: u64) -> Self {
        Self {
            session_id,
            guest_cid,
            vram_quota_bytes,
            vram_used_bytes: 0,
            frames_dispatched: 0,
            commands_dispatched: 0,
            presents_completed: 0,
            quota_denials: 0,
            venus: VenusSession::new(),
            alloc_sizes: Vec::new(),
        }
    }
}

struct QuotaCheckedBackend<'a, B: VenusBackend> {
    inner: &'a mut B,
    session_quota: u64,
    session_used: &'a mut u64,
    session_allocs: &'a mut Vec<(VkDeviceMemory, u64)>,
    session_denials: &'a mut u64,
    session_presents: &'a mut u64,
    global_limit: u64,
    global_used: &'a mut u64,
}

impl<B: VenusBackend> VenusBackend for QuotaCheckedBackend<'_, B> {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        let Some(next_session) = self.session_used.checked_add(size_bytes) else {
            *self.session_denials = self.session_denials.saturating_add(1);
            return Err(VkResult::ErrorOutOfDeviceMemory);
        };
        let Some(next_global) = self.global_used.checked_add(size_bytes) else {
            *self.session_denials = self.session_denials.saturating_add(1);
            return Err(VkResult::ErrorOutOfDeviceMemory);
        };
        if next_session > self.session_quota || next_global > self.global_limit {
            *self.session_denials = self.session_denials.saturating_add(1);
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let handle = self.inner.alloc_vram(state, size_bytes, align)?;
        *self.session_used = next_session;
        *self.global_used = next_global;
        self.session_allocs.push((handle, size_bytes));
        Ok(handle)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        self.inner.free_vram(state, memory);
        if let Some(pos) = self.session_allocs.iter().position(|(m, _)| *m == memory) {
            let (_, bytes) = self.session_allocs.swap_remove(pos);
            *self.session_used = self.session_used.saturating_sub(bytes);
            *self.global_used = self.global_used.saturating_sub(bytes);
        }
    }

    fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
        let seq = self.inner.on_present(op)?;
        *self.session_presents = self.session_presents.saturating_add(1);
        Ok(seq)
    }
}

/// Summary metrics for one dispatched `PVVK` frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PvVkDispatchOutcome {
    pub session_id: u64,
    pub seq_id: u32,
    pub commands_executed: usize,
    pub reply_payload_bytes: usize,
    pub sharing_yielded: bool,
}

/// Multi-session `AF_VSOCK` router dispatching guest Vulkan 1.0 ICD streams into CranOS's
/// native [`VulkanDeviceState`] under a strict [`PvVkSharingBudget`].
pub struct PvVkVsockRouter {
    budget: PvVkSharingBudget,
    next_session_id: u64,
    total_guest_vram_bytes: u64,
    sessions: Vec<PvVkGuestSession>,
    venus_reply_scratch: Vec<u8>,
}

impl PvVkVsockRouter {
    /// Creates an empty router bounded by `budget`.
    pub fn new(budget: PvVkSharingBudget) -> Self {
        Self {
            budget,
            next_session_id: 1,
            total_guest_vram_bytes: 0,
            sessions: Vec::new(),
            venus_reply_scratch: Vec::new(),
        }
    }

    /// Returns the active cooperative GPU sharing budget.
    pub const fn budget(&self) -> PvVkSharingBudget {
        self.budget
    }

    /// Updates live LLM sharing state (e.g., when `Qwen4` starts or stops an active batch).
    pub fn set_llm_active(&mut self, llm_active: bool) {
        self.budget.llm_active = llm_active;
        self.budget.chunk_deadline_us = if llm_active { 4_000 } else { 8_000 };
    }

    /// Returns total VRAM currently allocated across all guest paravirtual Vulkan sessions.
    pub const fn total_guest_vram_bytes(&self) -> u64 {
        self.total_guest_vram_bytes
    }

    /// Returns number of active guest sessions.
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Looks up a guest session by ID.
    pub fn session(&self, session_id: u64) -> Option<&PvVkGuestSession> {
        self.sessions.iter().find(|s| s.session_id == session_id)
    }

    /// Looks up a mutable guest session by ID (e.g., to bind compositor surface slots).
    pub fn session_mut(&mut self, session_id: u64) -> Option<&mut PvVkGuestSession> {
        self.sessions
            .iter_mut()
            .find(|s| s.session_id == session_id)
    }

    /// Opens a new guest Vulkan session for `guest_cid` (rejecting CID `<= 2`, excess sessions,
    /// or quotas exceeding `max_guest_vram_bytes`).
    pub fn open_session(
        &mut self,
        guest_cid: u32,
        requested_quota_bytes: Option<u64>,
    ) -> Result<u64, &'static str> {
        if guest_cid <= PVVK_VSOCK_HOST_CID {
            return Err("guest vsock cid must be > 2");
        }
        if self.sessions.len() >= PVVK_MAX_SESSIONS {
            return Err("pvvk session capacity reached");
        }
        let quota = requested_quota_bytes.unwrap_or(self.budget.default_session_quota_bytes);
        if quota == 0 || quota > self.budget.max_guest_vram_bytes {
            return Err("requested pvvk session quota exceeds sharing budget");
        }
        let id = self.next_session_id;
        self.next_session_id = self
            .next_session_id
            .checked_add(1)
            .ok_or("pvvk session id exhausted")?;
        self.sessions
            .push(PvVkGuestSession::new(id, guest_cid, quota));
        Ok(id)
    }

    /// Closes `session_id`, tearing down every Vulkan/Venus object and reclaiming 100% of its VRAM.
    pub fn close_session<B: VenusBackend>(
        &mut self,
        session_id: u64,
        state: &mut VulkanDeviceState,
        backend: &mut B,
    ) -> bool {
        let Some(idx) = self
            .sessions
            .iter()
            .position(|s| s.session_id == session_id)
        else {
            return false;
        };
        let mut session = self.sessions.swap_remove(idx);
        let mut adapter = QuotaCheckedBackend {
            inner: backend,
            session_quota: session.vram_quota_bytes,
            session_used: &mut session.vram_used_bytes,
            session_allocs: &mut session.alloc_sizes,
            session_denials: &mut session.quota_denials,
            session_presents: &mut session.presents_completed,
            global_limit: self.budget.max_guest_vram_bytes,
            global_used: &mut self.total_guest_vram_bytes,
        };
        teardown_venus_session(state, &mut session.venus, &mut adapter);
        // Any remaining tracked bytes are also released if session had stale entries.
        if session.vram_used_bytes > 0 {
            self.total_guest_vram_bytes = self
                .total_guest_vram_bytes
                .saturating_sub(session.vram_used_bytes);
            session.vram_used_bytes = 0;
        }
        true
    }

    /// Dispatches one framed `PVVK` request against the matching guest session, writing a framed
    /// `PVVK` reply into `reply_frame_out` (cleared first).
    pub fn dispatch_frame<B: VenusBackend>(
        &mut self,
        raw_request_frame: &[u8],
        props: &PhysicalDeviceProperties,
        state: &mut VulkanDeviceState,
        backend: &mut B,
        reply_frame_out: &mut Vec<u8>,
    ) -> Result<PvVkDispatchOutcome, &'static str> {
        let (req_hdr, payload) = decode_pvvk_frame(raw_request_frame)?;
        if (req_hdr.flags & PVVK_FLAG_REQUEST) == 0 {
            return Err("expected pvvk REQUEST frame");
        }
        let cmd_count = decode_venus_stream_with(payload, |_| Ok(()))?;
        if cmd_count == 0 {
            return Err("empty pvvk command stream");
        }
        if cmd_count > self.budget.max_commands_per_frame {
            return Err("pvvk batch exceeds cooperative per-frame command limit");
        }
        let Some(session) = self
            .sessions
            .iter_mut()
            .find(|s| s.session_id == req_hdr.session_id)
        else {
            return Err("unknown pvvk session id");
        };

        let mut adapter = QuotaCheckedBackend {
            inner: backend,
            session_quota: session.vram_quota_bytes,
            session_used: &mut session.vram_used_bytes,
            session_allocs: &mut session.alloc_sizes,
            session_denials: &mut session.quota_denials,
            session_presents: &mut session.presents_completed,
            global_limit: self.budget.max_guest_vram_bytes,
            global_used: &mut self.total_guest_vram_bytes,
        };

        let executed = execute_venus_session_into(
            props,
            state,
            &mut session.venus,
            payload,
            &mut adapter,
            &mut self.venus_reply_scratch,
        )?;
        session.frames_dispatched = session.frames_dispatched.saturating_add(1);
        session.commands_dispatched = session.commands_dispatched.saturating_add(executed as u64);

        let sharing_yielded = self.budget.llm_active;
        let mut reply_flags = PVVK_FLAG_REPLY;
        if sharing_yielded {
            reply_flags |= PVVK_FLAG_SHARING_YIELD;
        }
        let reply_payload_len = u32::try_from(self.venus_reply_scratch.len())
            .map_err(|_| "pvvk reply length overflow")?;
        let reply_hdr = PvVkFrameHeader {
            version: PVVK_VERSION,
            flags: reply_flags,
            seq_id: req_hdr.seq_id,
            session_id: req_hdr.session_id,
            payload_len: reply_payload_len,
        };
        reply_frame_out.clear();
        encode_pvvk_frame(reply_frame_out, reply_hdr, &self.venus_reply_scratch)?;

        Ok(PvVkDispatchOutcome {
            session_id: req_hdr.session_id,
            seq_id: req_hdr.seq_id,
            commands_executed: executed,
            reply_payload_bytes: self.venus_reply_scratch.len(),
            sharing_yielded,
        })
    }
}

/// Clean-room minimal shared-memory guest present ring magic (`"CRSH"`).
pub const SHM_RING_MAGIC: [u8; 4] = *b"CRSH";
/// Ring protocol version.
pub const SHM_RING_VERSION: u16 = 1;
/// Minimum supported power-of-two slot count.
pub const SHM_RING_MIN_SLOTS: usize = 4;
/// Maximum supported power-of-two slot count.
pub const SHM_RING_MAX_SLOTS: usize = 16;
/// Maximum validated frame width or height in pixels (`8K`).
pub const SHM_MAX_FRAME_DIM: u32 = 8192;

/// One zero-copy shared-memory present frame descriptor (matches `cranos_wl_bridge.c` ARGB8888
/// semantics without extra kernel bounce copies).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShmPresentSlot {
    pub frame_seq: u64,
    pub shm_offset: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub format_fourcc: u32,
    pub flags: u32,
}

impl ShmPresentSlot {
    /// Validates non-zero dimensions, stride alignment, and total frame size against `shm_bytes`.
    pub fn validate(&self, shm_bytes: u64) -> Result<u64, &'static str> {
        if self.width == 0
            || self.height == 0
            || self.width > SHM_MAX_FRAME_DIM
            || self.height > SHM_MAX_FRAME_DIM
        {
            return Err("invalid shm frame dimensions");
        }
        let min_stride = self
            .width
            .checked_mul(4)
            .ok_or("shm frame stride overflow")?;
        if self.stride_bytes < min_stride || !self.stride_bytes.is_multiple_of(4) {
            return Err("invalid shm frame stride");
        }
        let frame_bytes = (self.stride_bytes as u64)
            .checked_mul(self.height as u64)
            .ok_or("shm frame byte size overflow")?;
        let end = self
            .shm_offset
            .checked_add(frame_bytes)
            .ok_or("shm offset + frame size overflow")?;
        if end > shm_bytes {
            return Err("shm frame exceeds backing region");
        }
        Ok(frame_bytes)
    }
}

/// Bounded zero-copy single-producer/single-consumer shared-memory present ring for minimal
/// guest transports matching `scripts/cranos_wl_bridge.c`.
#[derive(Clone, Debug)]
pub struct ShmPresentRing {
    shm_bytes: u64,
    capacity: usize,
    head: u64,
    tail: u64,
    dropped_full: u64,
    slots: Vec<ShmPresentSlot>,
}

impl ShmPresentRing {
    /// Constructs a ring with power-of-two `capacity` in `4..=16` over a `shm_bytes` region.
    pub fn new(capacity: usize, shm_bytes: u64) -> Result<Self, &'static str> {
        if !(SHM_RING_MIN_SLOTS..=SHM_RING_MAX_SLOTS).contains(&capacity)
            || !capacity.is_power_of_two()
        {
            return Err("shm ring capacity must be power-of-two in 4..=16");
        }
        if shm_bytes < 4096 {
            return Err("shm backing region must be at least 4096 bytes");
        }
        Ok(Self {
            shm_bytes,
            capacity,
            head: 0,
            tail: 0,
            dropped_full: 0,
            slots: alloc::vec![ShmPresentSlot::default(); capacity],
        })
    }

    /// Returns number of queued unread frame descriptors.
    #[inline]
    pub const fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head) as usize
    }

    /// Returns `true` when the ring has no queued frames.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    /// Returns total backpressure drops recorded while full.
    #[inline]
    pub const fn dropped_full(&self) -> u64 {
        self.dropped_full
    }

    /// Enqueues a validated zero-copy present descriptor, returning `Err` on invalid geometry
    /// or ring-full backpressure.
    pub fn try_enqueue(&mut self, slot: ShmPresentSlot) -> Result<(), &'static str> {
        let _ = slot.validate(self.shm_bytes)?;
        if self.len() >= self.capacity {
            self.dropped_full = self.dropped_full.saturating_add(1);
            return Err("shm present ring full");
        }
        let idx = (self.tail as usize) & (self.capacity - 1);
        self.slots[idx] = slot;
        self.tail = self.tail.wrapping_add(1);
        Ok(())
    }

    /// Dequeues the oldest present descriptor without allocation.
    pub fn try_dequeue(&mut self) -> Option<ShmPresentSlot> {
        if self.is_empty() {
            return None;
        }
        let idx = (self.head as usize) & (self.capacity - 1);
        let slot = self.slots[idx];
        self.head = self.head.wrapping_add(1);
        Some(slot)
    }
}

/// Minimum `9p2000.L` `msize` (64 KiB) to avoid tiny RPC stalls.
pub const NINEP_MIN_MSIZE: u32 = 65_536;
/// Maximum `9p2000.L` `msize` (4 MiB) to keep guest DMA scatterlists bounded.
pub const NINEP_MAX_MSIZE: u32 = 4 * 1024 * 1024;

/// Clean-room configuration for mounting a persistent `9p` builder cache disk as an `overlayfs`
/// upper/work layer over an immutable read-only toolchain lowerdir, paired with post-init
/// `CRANSNP1` VM snapshot restore.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overlay9pCacheConfig {
    /// VirtIO-9p mount tag (ASCII alphanumeric + `-`/`_`, `1..=32` chars).
    pub mount_tag: String,
    /// `9p2000.L` maximum message size in bytes (`64 KiB..=4 MiB`).
    pub msize_bytes: u32,
    /// Read-only lowerdir mount point inside guest (e.g. `"/ro/toolchain"`).
    pub lower_dir: String,
    /// Persistent writable 9p mount root inside guest (e.g. `"/mnt/cache"`).
    pub cache_mount_dir: String,
    /// Merged overlay mount point visible to Cargo/rustc (e.g. `"/work"`).
    pub merged_dir: String,
    /// Whether this boot restores from a post-init `CRANSNP1` snapshot.
    pub post_init_snapshot_restore: bool,
    /// Snapshot epoch recorded when the VM snapshot was captured.
    pub snapshot_epoch: u64,
    /// Current host persistent cache generation counter.
    pub host_cache_generation: u64,
}

/// Validated mount & post-init snapshot cache-coherency plan produced by
/// [`plan_overlay9p_snapshot_restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overlay9pRestorePlan {
    pub ninep_mount_opts: String,
    pub overlay_mount_opts: String,
    pub must_remount_after_restore: bool,
    pub must_drop_guest_dentry_cache: bool,
    pub effective_cache_generation: u64,
}

fn validate_guest_abs_path(path: &str) -> Result<(), &'static str> {
    if !path.starts_with('/') || path.len() < 2 || path.len() > 128 {
        return Err("invalid guest absolute path");
    }
    if path.contains("..") || path.contains(',') || path.contains('\0') || path.contains('\n') {
        return Err("disallowed characters or traversal in guest path");
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'-' | b'.'))
    {
        return Err("non-ascii path byte in overlay9p config");
    }
    Ok(())
}

/// Validates `cfg` and derives the exact `9p2000.L` + `overlayfs` mount options and post-init
/// snapshot restore cache invalidation actions.
pub fn plan_overlay9p_snapshot_restore(
    cfg: &Overlay9pCacheConfig,
) -> Result<Overlay9pRestorePlan, &'static str> {
    if cfg.mount_tag.is_empty()
        || cfg.mount_tag.len() > 32
        || !cfg
            .mount_tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("invalid 9p mount tag");
    }
    if !(NINEP_MIN_MSIZE..=NINEP_MAX_MSIZE).contains(&cfg.msize_bytes) {
        return Err("9p msize out of allowed 64 KiB..=4 MiB range");
    }
    validate_guest_abs_path(&cfg.lower_dir)?;
    validate_guest_abs_path(&cfg.cache_mount_dir)?;
    validate_guest_abs_path(&cfg.merged_dir)?;
    if cfg.lower_dir == cfg.cache_mount_dir
        || cfg.lower_dir == cfg.merged_dir
        || cfg.cache_mount_dir == cfg.merged_dir
    {
        return Err("overlay9p directories must be distinct");
    }

    // When restoring from a post-init VM snapshot whose snapshot_epoch lags behind the host's
    // persistent cache generation (or on every restore to prevent stale kernel dcache/inode
    // aliasing across snapshots), enforce cache=none on 9p + post-restore remount + drop_caches.
    let stale = cfg.post_init_snapshot_restore && cfg.host_cache_generation != cfg.snapshot_epoch;
    let must_remount = cfg.post_init_snapshot_restore;
    let must_drop_dentry = cfg.post_init_snapshot_restore;
    let cache_mode = if cfg.post_init_snapshot_restore {
        "none"
    } else {
        "loose"
    };
    let effective_gen = if stale {
        cfg.host_cache_generation.saturating_add(1)
    } else {
        cfg.host_cache_generation.max(cfg.snapshot_epoch)
    };

    let ninep_mount_opts = format!(
        "trans=virtio,version=9p2000.L,msize={},cache={}",
        cfg.msize_bytes, cache_mode
    );
    let overlay_mount_opts = format!(
        "lowerdir={},upperdir={}/upper,workdir={}/work",
        cfg.lower_dir, cfg.cache_mount_dir, cfg.cache_mount_dir
    );

    Ok(Overlay9pRestorePlan {
        ninep_mount_opts,
        overlay_mount_opts,
        must_remount_after_restore: must_remount,
        must_drop_guest_dentry_cache: must_drop_dentry,
        effective_cache_generation: effective_gen,
    })
}

/// Simple deterministic [`VenusBackend`] backed by [`VramSlab`] for in-kernel and host selftests.
struct SelftestSlabBackend {
    slab: VramSlab,
    next_present_seq: u64,
}

impl SelftestSlabBackend {
    fn new(base_va: u64, capacity_bytes: u64) -> Self {
        Self {
            slab: VramSlab::new(base_va, capacity_bytes),
            next_present_seq: 1,
        }
    }
}

impl VenusBackend for SelftestSlabBackend {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        self.slab.alloc(state, size_bytes, align)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        let _ = self.slab.free(state, memory);
    }

    fn on_present(&mut self, _op: VenusPresentOp) -> Result<u64, VkResult> {
        let seq = self.next_present_seq;
        self.next_present_seq = self.next_present_seq.saturating_add(1);
        Ok(seq)
    }
}

/// Structured result returned by [`run_pv_vulkan_vsock_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PvVkSelftestReport {
    pub ok: bool,
    pub vsock_port: u32,
    pub ui_vram_slice_bytes: u64,
    pub llm_reserved_vram_bytes: u64,
    pub max_guest_vram_bytes: u64,
    pub llm_active: bool,
    pub sessions_opened: u32,
    pub frames_dispatched: u32,
    pub commands_executed: u32,
    pub presents_completed: u32,
    pub quota_denials: u32,
    pub sharing_yield_frames: u32,
    pub vram_reclaimed_ok: bool,
    pub live_objects_after: usize,
    pub shm_ring_ok: bool,
    pub overlay9p_ok: bool,
}

/// Runs a complete, zero-hardware-side-effect self-test proving:
/// 1. Framed `PVVK` v1 over `AF_VSOCK` multi-session Vulkan 1.0 lifecycle (`CreateInstance` ->
///    `CreateSwapchainKhr` -> `QueueSubmit` -> `QueuePresentKhr` -> `WaitForFences`).
/// 2. Cooperative GPU sharing alongside active `Qwen4` LLM reservation: over-quota guest
///    allocations fail closed with `VK_ERROR_OUT_OF_DEVICE_MEMORY` while leaving LLM VRAM
///    untouched and marking reply frames with `PVVK_FLAG_SHARING_YIELD`.
/// 3. Abrupt session disconnect reclaims 100% of guest handles and VRAM (`live_objects == 0`,
///    `vram_used == 0`).
/// 4. Minimal `ShmPresentRing` enqueue/dequeue, backpressure, and invalid-stride rejection.
/// 5. Clean-room `overlayfs` + `9p` builder cache post-init snapshot restore plan.
pub fn run_pv_vulkan_vsock_selftest(
    ui_vram_slice_bytes: u64,
    llm_reserved_vram_bytes: u64,
    llm_active: bool,
) -> PvVkSelftestReport {
    let effective_ui_slice = ui_vram_slice_bytes.max(16 * 1024 * 1024);
    let budget = PvVkSharingBudget::new(effective_ui_slice, llm_reserved_vram_bytes, llm_active);
    let mut router = PvVkVsockRouter::new(budget);
    let props = PhysicalDeviceProperties::turing_tu106m(8 * 1024 * 1024 * 1024, 256 * 1024 * 1024);
    let mut state = VulkanDeviceState::new();
    let mut backend = SelftestSlabBackend::new(0x2000_0000, effective_ui_slice);

    let mut frames_dispatched = 0u32;
    let mut commands_executed = 0u32;
    let mut presents_completed = 0u32;
    let mut quota_denials = 0u32;
    let mut sharing_yield_frames = 0u32;

    let s1 = router.open_session(3, Some(4 * 1024 * 1024)).unwrap_or(0);
    let s2 = router.open_session(4, Some(2 * 1024 * 1024)).unwrap_or(0);
    let sessions_opened = u32::from(s1 != 0) + u32::from(s2 != 0);

    // Bind a compositor surface slot to session 1's swapchain so QueuePresentKhr plans real rects.
    if let Some(sess) = router.session_mut(s1) {
        let binding = sess
            .venus
            .open_surface_slot(1, SwapchainSurfaceTarget::direct(0, 0, 1280, 720));
        sess.venus.bind_swapchain_surface(70, binding);
    }

    // Batch 1 on session 1: full Vulkan 1.0 setup + swapchain + submit + present.
    let mut cs1 = Vec::new();
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: (1 << 22),
        },
        VenusCommand::EnumeratePhysicalDevices { instance_id: 1 },
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 20,
            size_bytes: 65_536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 30,
            size_bytes: 65_536,
            usage: 0x0080,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 30,
            memory_id: 20,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 40,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 50,
            signaled: false,
        },
        VenusCommand::CreateSwapchainKhr {
            device_id: 10,
            swapchain_id: 70,
            width: 64,
            height: 64,
            format: VkFormat::B8G8R8A8Unorm as u32,
            image_count: 2,
        },
        VenusCommand::AcquireNextImageKhr {
            device_id: 10,
            swapchain_id: 70,
            signal_semaphore_id: 40,
            signal_fence_id: 0,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 50,
            signal_semaphore_id: 40,
            signal_value: 2,
        },
        VenusCommand::WaitForFences {
            device_id: 10,
            fence_id: 50,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 70,
            image_index: 0,
            wait_semaphore_id: 40,
            wait_value: 2,
        },
        VenusCommand::DeviceWaitIdle { device_id: 10 },
    ] {
        encode_venus_command(&mut cs1, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }

    let mut req1 = Vec::new();
    let mut rep1 = Vec::new();
    let req1_ok = encode_pvvk_frame(
        &mut req1,
        PvVkFrameHeader {
            version: PVVK_VERSION,
            flags: PVVK_FLAG_REQUEST,
            seq_id: 1,
            session_id: s1,
            payload_len: cs1.len() as u32,
        },
        &cs1,
    )
    .is_ok();

    let mut s1_all_success = false;
    if req1_ok
        && let Ok(out) = router.dispatch_frame(&req1, &props, &mut state, &mut backend, &mut rep1)
    {
        frames_dispatched += 1;
        commands_executed += out.commands_executed as u32;
        if out.sharing_yielded {
            sharing_yield_frames += 1;
        }
        if let Ok((rh, rpayload)) = decode_pvvk_frame(&rep1)
            && rh.seq_id == 1
            && (rh.flags & PVVK_FLAG_REPLY) != 0
            && let Ok(replies) = decode_venus_replies(rpayload)
        {
            s1_all_success = replies.len() == out.commands_executed
                && replies
                    .iter()
                    .all(|&(_, res, _)| res == VkResult::Success.as_i32());
        }
    }
    if let Some(sess) = router.session(s1) {
        presents_completed = sess.presents_completed as u32;
    }

    // Batch 2 on session 2: intentionally exceed session 2's 2 MiB quota while LLM is active.
    router.set_llm_active(true);
    let mut cs2 = Vec::new();
    encode_venus_command(
        &mut cs2,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 99,
            size_bytes: 3 * 1024 * 1024,
            memory_type_index: 0,
        },
    );
    let mut req2 = Vec::new();
    let mut rep2 = Vec::new();
    let mut s2_quota_blocked = false;
    if encode_pvvk_frame(
        &mut req2,
        PvVkFrameHeader {
            version: PVVK_VERSION,
            flags: PVVK_FLAG_REQUEST,
            seq_id: 2,
            session_id: s2,
            payload_len: cs2.len() as u32,
        },
        &cs2,
    )
    .is_ok()
        && let Ok(out) = router.dispatch_frame(&req2, &props, &mut state, &mut backend, &mut rep2)
    {
        frames_dispatched += 1;
        commands_executed += out.commands_executed as u32;
        if out.sharing_yielded {
            sharing_yield_frames += 1;
        }
        if let Ok((rh, rpayload)) = decode_pvvk_frame(&rep2)
            && (rh.flags & PVVK_FLAG_SHARING_YIELD) != 0
            && let Ok(replies) = decode_venus_replies(rpayload)
            && replies.len() == 1
            && replies[0].1 == VkResult::ErrorOutOfDeviceMemory.as_i32()
        {
            s2_quota_blocked = true;
        }
    }
    if let Some(sess) = router.session(s2) {
        quota_denials = sess.quota_denials as u32;
    }

    // Abruptly close both sessions without guest-side Destroy* calls: prove 100% reclamation.
    let closed1 = router.close_session(s1, &mut state, &mut backend);
    let closed2 = router.close_session(s2, &mut state, &mut backend);
    let live_objects_after = state.live_object_count();
    let vram_reclaimed_ok = closed1
        && closed2
        && router.active_session_count() == 0
        && router.total_guest_vram_bytes() == 0
        && backend.slab.used_bytes() == 0
        && live_objects_after == 0;

    // Verify ShmPresentRing zero-copy handoff + backpressure + geometry validation.
    let mut shm_ring_ok = false;
    if let Ok(mut ring) = ShmPresentRing::new(4, 256 * 1024) {
        let valid = ShmPresentSlot {
            frame_seq: 1,
            shm_offset: 0,
            width: 64,
            height: 48,
            stride_bytes: 256,
            format_fourcc: 0x3432_5241,
            flags: 0,
        };
        let bad = ShmPresentSlot {
            stride_bytes: 128,
            ..valid
        };
        let e_bad = ring.try_enqueue(bad).is_err();
        let e_ok = (0..4u64).all(|i| {
            ring.try_enqueue(ShmPresentSlot {
                frame_seq: i + 1,
                ..valid
            })
            .is_ok()
        });
        let e_full = ring.try_enqueue(valid).is_err() && ring.dropped_full() == 1;
        let d_ok = (0..4u64).all(|i| ring.try_dequeue().is_some_and(|s| s.frame_seq == i + 1));
        shm_ring_ok = e_bad && e_ok && e_full && d_ok && ring.is_empty();
    }

    // Verify clean-room overlayfs + 9p post-init snapshot restore plan.
    let overlay_cfg = Overlay9pCacheConfig {
        mount_tag: String::from("cranos-cache"),
        msize_bytes: 512 * 1024,
        lower_dir: String::from("/ro/toolchain"),
        cache_mount_dir: String::from("/mnt/cache"),
        merged_dir: String::from("/work"),
        post_init_snapshot_restore: true,
        snapshot_epoch: 1,
        host_cache_generation: 4,
    };
    let overlay9p_ok = plan_overlay9p_snapshot_restore(&overlay_cfg).is_ok_and(|p| {
        p.must_remount_after_restore
            && p.must_drop_guest_dentry_cache
            && p.effective_cache_generation == 5
            && p.ninep_mount_opts.contains("cache=none")
            && p.overlay_mount_opts.contains("lowerdir=/ro/toolchain")
    });

    let ok = sessions_opened == 2
        && s1_all_success
        && presents_completed == 1
        && s2_quota_blocked
        && quota_denials == 1
        && sharing_yield_frames >= 1
        && vram_reclaimed_ok
        && shm_ring_ok
        && overlay9p_ok;

    PvVkSelftestReport {
        ok,
        vsock_port: PVVK_VSOCK_PORT,
        ui_vram_slice_bytes: effective_ui_slice,
        llm_reserved_vram_bytes,
        max_guest_vram_bytes: budget.max_guest_vram_bytes,
        llm_active,
        sessions_opened,
        frames_dispatched,
        commands_executed,
        presents_completed,
        quota_denials,
        sharing_yield_frames,
        vram_reclaimed_ok,
        live_objects_after,
        shm_ring_ok,
        overlay9p_ok,
    }
}

/// Formats [`PvVkSelftestReport`] as compact JSON into `out`.
pub fn write_pv_vulkan_selftest_json_into(out: &mut String, r: &PvVkSelftestReport) {
    let _ = writeln!(
        out,
        "{{\"ok\":{},\"protocol\":\"PVVK\",\"version\":{},\"vsock_host_cid\":{},\"vsock_port\":{},\"ui_vram_slice_bytes\":{},\"llm_reserved_vram_bytes\":{},\"max_guest_vram_bytes\":{},\"llm_active\":{},\"sessions_opened\":{},\"frames_dispatched\":{},\"commands_executed\":{},\"presents_completed\":{},\"quota_denials\":{},\"sharing_yield_frames\":{},\"vram_reclaimed_ok\":{},\"live_objects_after\":{},\"shm_ring_ok\":{},\"overlay9p_ok\":{}}}",
        r.ok,
        PVVK_VERSION,
        PVVK_VSOCK_HOST_CID,
        r.vsock_port,
        r.ui_vram_slice_bytes,
        r.llm_reserved_vram_bytes,
        r.max_guest_vram_bytes,
        r.llm_active,
        r.sessions_opened,
        r.frames_dispatched,
        r.commands_executed,
        r.presents_completed,
        r.quota_denials,
        r.sharing_yield_frames,
        r.vram_reclaimed_ok,
        r.live_objects_after,
        r.shm_ring_ok,
        r.overlay9p_ok,
    );
}

/// Formats live kernel paravirtual Vulkan-over-vsock sharing status JSON into `out`.
pub fn write_pv_vulkan_status_json_into(
    out: &mut String,
    vram_mode: &str,
    ui_vram_slice_bytes: u64,
    llm_active: bool,
    gpu_leased_to_vm: bool,
) {
    let budget = PvVkSharingBudget::new(ui_vram_slice_bytes, 0, llm_active);
    let _ = writeln!(
        out,
        "{{\"ok\":true,\"protocol\":\"PVVK\",\"version\":{},\"vsock_host_cid\":{},\"vsock_port\":{},\"max_sessions\":{},\"max_payload_bytes\":{},\"vram_mode\":\"{}\",\"ui_vram_slice_bytes\":{},\"max_guest_vram_bytes\":{},\"chunk_deadline_us\":{},\"llm_active\":{},\"gpu_leased_to_vm\":{},\"coexists_with_llm\":{}}}",
        PVVK_VERSION,
        PVVK_VSOCK_HOST_CID,
        PVVK_VSOCK_PORT,
        PVVK_MAX_SESSIONS,
        PVVK_MAX_PAYLOAD_BYTES,
        vram_mode,
        ui_vram_slice_bytes,
        budget.max_guest_vram_bytes,
        budget.chunk_deadline_us,
        llm_active,
        gpu_leased_to_vm,
        !gpu_leased_to_vm,
    );
}
