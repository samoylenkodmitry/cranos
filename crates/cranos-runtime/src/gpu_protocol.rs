#![forbid(unsafe_code)]
//! Hardware-independent wire protocol codec, host-visible PFN-run validator, and per-queue
//! `(grant, ctx_id, ring_idx, fence_id) -> (resource_id, mapping_generation)` submission ledger
//! connecting CranOS's `virtio-gpu` Venus broker (`gpu_service.rs`, `npt_plan.rs`) to
//! `scripts/gpu_service/cranos_gpu_service.c`.
//!
//! Security invariants enforced here:
//! 1. **Bounded streaming framing**: rejects bad magic, mismatched version, non-zero reserved
//!    header bits, unknown opcodes, and payloads exceeding [`MAX_PAYLOAD`] without unbounded
//!    buffering.
//! 2. **Untrusted GPU-service PFN confinement**: [`validate_pfn_runs_to_spans`] translates
//!    GPU-service-reported `MAP_BLOB` guest PFNs into host physical [`NptSpan`] entries ONLY when
//!    every page lies inside the GPU-service VM's own RAM lease or its disjoint passthrough GPU
//!    BAR1 VRAM window, never host kernel RAM or sibling app-guest RAM, never aliases the same
//!    host physical page twice within one blob, and sums to exact `expected_size`.
//! 3. **Per-queue fence-to-mapping binding**: [`FenceSubmissionLedger`] enforces strict monotonic
//!    fence submission per `(grant, ctx_id, ring_idx)` even after retirement or invalidation, and
//!    binds every completion to the exact `(grant, ctx_id, ring_idx, resource_id,
//!    mapping_generation)` active at submit time so neither a late fence nor a fence on another
//!    ring can authorize a replacement mapping.

pub mod displays;

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::gpu_service::{
    BlobCacheMode, ClientGrant, HOST_CARD_GEN, RevocationId, is_host_nvenc_generation,
};
use crate::npt_plan::{MAX_PHYS_ADDR, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};

/// Wire magic `"CGPU"` (`0x4347_5055`).
pub const WIRE_MAGIC: u32 = 0x4347_5055;
/// Wire protocol version.
pub const WIRE_VERSION: u16 = 1;
/// Exact encoded byte length of [`FrameHeader`] (matches `struct cranos_gpu_msg_hdr`).
pub const HEADER_BYTES: usize = 32;
/// Maximum payload bytes permitted in one frame (`1 MiB`).
pub const MAX_PAYLOAD: usize = 1024 * 1024;
/// Maximum UTF-8 context name length permitted in `CTX_CREATE`.
pub const MAX_CTX_NAME_BYTES: usize = 256;
/// Maximum PFN runs accepted in one `MAP_BLOB` response (`512 KiB` wire payload <= `MAX_PAYLOAD`,
/// covering up to 128 MiB of completely 4 KiB-fragmented sysmem blobs such as DXVK 64–128 MiB chunks).
pub const MAX_PFN_RUNS: usize = 32768;
/// Maximum simultaneous in-flight fence submissions tracked per client grant.
pub const MAX_INFLIGHT_FENCES_PER_CLIENT: usize = 256;
/// Maximum distinct `(ctx_id, ring_idx)` fence queues tracked per client grant.
pub const MAX_QUEUES_PER_CLIENT: usize = 128;
/// Maximum retained exact completed fence identities per client grant (oldest entry for that
/// client is evicted when exceeded).
pub const MAX_COMPLETED_FENCES_PER_CLIENT: usize = 512;
/// Maximum simultaneous tracked granted host-page spans across all active and pending-unmap blobs
/// (covering up to 512 MiB of 4 KiB-fragmented sysmem across parallel Venus guests).
pub const MAX_GRANTED_PAGE_SPANS: usize = 131072;

/// Wire opcode matching `enum cranos_gpu_opcode` in `scripts/gpu_service/protocol.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Opcode {
    Hello = 1,
    ClientOpen = 2,
    ClientClose = 3,
    GetCapset = 4,
    CtxCreate = 5,
    CtxDestroy = 6,
    SubmitCmd = 7,
    CreateBlob = 8,
    MapBlob = 9,
    UnmapBlob = 10,
    UnrefResource = 11,
    CreateFence = 12,
    PollFences = 13,
    ExportBlobInfo = 14,
    PingWorker = 15,
    ConfirmRevocation = 16,
    CtxAttachResource = 17,
    CtxDetachResource = 18,
    NvencInit = 19,
    NvencBindResource = 20,
    NvencEncodeSlot = 21,
    NvencUnbindSlot = 22,
    NvencShutdown = 23,
    NvencReadChunk = 24,
    RendererDrain = 25,
    DisplayCopy = 26,
    FenceReady = 27,
    SubmitFenced = 28,
    NvencAllocHostSlot = 29,
    NvencEncodeHostSlot = 30,
    NvencFreeHostSlot = 31,
    DisplaySetMode = 32,
    DisplayScanoutSetup = 33,
    DisplayScanoutBlit = 34,
    CardOpen = 35,
    CardTake = 36,
    CardGive = 37,
    CardClose = 38,
    CardLost = 39,
    GpuTelemetry = 40,
}

impl Opcode {
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Hello),
            2 => Some(Self::ClientOpen),
            3 => Some(Self::ClientClose),
            4 => Some(Self::GetCapset),
            5 => Some(Self::CtxCreate),
            6 => Some(Self::CtxDestroy),
            7 => Some(Self::SubmitCmd),
            8 => Some(Self::CreateBlob),
            9 => Some(Self::MapBlob),
            10 => Some(Self::UnmapBlob),
            11 => Some(Self::UnrefResource),
            12 => Some(Self::CreateFence),
            13 => Some(Self::PollFences),
            14 => Some(Self::ExportBlobInfo),
            15 => Some(Self::PingWorker),
            16 => Some(Self::ConfirmRevocation),
            17 => Some(Self::CtxAttachResource),
            18 => Some(Self::CtxDetachResource),
            19 => Some(Self::NvencInit),
            20 => Some(Self::NvencBindResource),
            21 => Some(Self::NvencEncodeSlot),
            22 => Some(Self::NvencUnbindSlot),
            23 => Some(Self::NvencShutdown),
            24 => Some(Self::NvencReadChunk),
            25 => Some(Self::RendererDrain),
            26 => Some(Self::DisplayCopy),
            27 => Some(Self::FenceReady),
            28 => Some(Self::SubmitFenced),
            29 => Some(Self::NvencAllocHostSlot),
            30 => Some(Self::NvencEncodeHostSlot),
            31 => Some(Self::NvencFreeHostSlot),
            32 => Some(Self::DisplaySetMode),
            33 => Some(Self::DisplayScanoutSetup),
            34 => Some(Self::DisplayScanoutBlit),
            35 => Some(Self::CardOpen),
            36 => Some(Self::CardTake),
            37 => Some(Self::CardGive),
            38 => Some(Self::CardClose),
            39 => Some(Self::CardLost),
            40 => Some(Self::GpuTelemetry),
            _ => None,
        }
    }
}

/// Wire status code matching `enum cranos_gpu_status` in `scripts/gpu_service/protocol.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WireStatus {
    Ok = 0,
    Invalid = 1,
    UnknownClient = 2,
    Capacity = 3,
    Duplicate = 4,
    WorkerDead = 5,
    Renderer = 6,
    Unsupported = 7,
}

impl WireStatus {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Ok),
            1 => Some(Self::Invalid),
            2 => Some(Self::UnknownClient),
            3 => Some(Self::Capacity),
            4 => Some(Self::Duplicate),
            5 => Some(Self::WorkerDead),
            6 => Some(Self::Renderer),
            7 => Some(Self::Unsupported),
            _ => None,
        }
    }
}

/// Fixed 32-byte wire frame header matching `struct cranos_gpu_msg_hdr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub opcode: Opcode,
    pub status_or_flags: u32,
    pub payload_len: u32,
    pub client_generation: u32,
    pub seq: u64,
}

impl FrameHeader {
    /// Constructs a zero-flag request header validating `payload_len <= MAX_PAYLOAD`.
    pub fn new_request(
        opcode: Opcode,
        client_generation: u32,
        seq: u64,
        payload_len: usize,
    ) -> Result<Self, String> {
        if payload_len > MAX_PAYLOAD {
            return Err(format!(
                "request payload {payload_len} exceeds limit {MAX_PAYLOAD}"
            ));
        }
        Ok(Self {
            opcode,
            status_or_flags: 0,
            payload_len: payload_len as u32,
            client_generation,
            seq,
        })
    }

    /// Sets status or flag bits on this frame header.
    pub const fn with_flags(mut self, status_or_flags: u32) -> Self {
        self.status_or_flags = status_or_flags;
        self
    }

    /// Writes this 32-byte wire header directly into `out`.
    #[inline]
    pub fn write_to_slice(self, out: &mut [u8; HEADER_BYTES]) {
        out[0..4].copy_from_slice(&WIRE_MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&(self.opcode as u16).to_le_bytes());
        out[8..12].copy_from_slice(&self.status_or_flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.client_generation.to_le_bytes());
        out[20..24].copy_from_slice(&0u32.to_le_bytes());
        out[24..32].copy_from_slice(&self.seq.to_le_bytes());
    }

    #[inline]
    pub fn encode(self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        self.write_to_slice(&mut out);
        out
    }

    /// Appends this 32-byte wire header straight into `dst` without heap allocation.
    pub fn encode_into(self, dst: &mut VecDeque<u8>) {
        dst.extend(self.encode());
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let hdr: &[u8; HEADER_BYTES] = bytes
            .get(..HEADER_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| format!("truncated frame header ({} < {HEADER_BYTES})", bytes.len()))?;
        let magic = read_u32(hdr, 0);
        if magic != WIRE_MAGIC {
            return Err(format!("invalid GPU wire magic {magic:#010x}"));
        }
        let version = read_u16(hdr, 4);
        if version != WIRE_VERSION {
            return Err(format!("unsupported GPU wire version {version}"));
        }
        let raw_op = read_u16(hdr, 6);
        let opcode = Opcode::from_u16(raw_op)
            .ok_or_else(|| format!("unknown GPU wire opcode {raw_op}"))?;
        let status_or_flags = read_u32(hdr, 8);
        let payload_len = read_u32(hdr, 12);
        if (payload_len as usize) > MAX_PAYLOAD {
            return Err(format!(
                "GPU wire payload {payload_len} exceeds limit {MAX_PAYLOAD}"
            ));
        }
        let client_generation = read_u32(hdr, 16);
        let reserved = read_u32(hdr, 20);
        if reserved != 0 {
            return Err(format!("non-zero GPU wire header reserved field {reserved:#x}"));
        }
        let seq = read_u64(hdr, 24);
        Ok(Self {
            opcode,
            status_or_flags,
            payload_len,
            client_generation,
            seq,
        })
    }
}

/// Maximum cached swapchain slots supported by the GPU-service NVENC worker.
pub const MAX_NVENC_SLOTS: u32 = 8;
/// Maximum pinned host-RAM pixel slots per reserved host NVENC channel (`0` or `1`).
pub const MAX_HOST_NVENC_SLOTS: u32 = 2;
/// Maximum byte length permitted for one pinned host NVENC pixel slot (`64 MiB`).
pub const MAX_HOST_NVENC_SLOT_BYTES: u64 = 64 * 1024 * 1024;

/// Request arguments for `OP_NVENC_INIT` (matching `struct cranos_gpu_nvenc_init_req`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvencInitReq {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub bitrate_bps: u32,
    pub max_bitrate_bps: u32,
    pub codec: u32,
    pub format: u32,
}

/// Request arguments for `OP_NVENC_BIND_RESOURCE` (matching `struct cranos_gpu_nvenc_bind_req`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvencBindReq {
    pub res_handle: u32,
    pub slot_id: u32,
    /// Row stride in bytes for linear `CUDADEVICEPTR`, or `0` for tiled `CUDAARRAY`.
    pub pitch: u32,
    pub mem_size: u64,
    pub offset: u64,
}

/// Request arguments for `OP_CREATE_BLOB` (matching `struct cranos_gpu_create_blob_req`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateBlobReq {
    pub res_handle: u32,
    pub ctx_id: u32,
    pub blob_mem: u32,
    pub blob_flags: u32,
    pub blob_id: u64,
    pub size: u64,
}

/// Borrowed zero-allocation view of a complete decoded wire frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRef<'a> {
    pub header: FrameHeader,
    pub payload: &'a [u8],
}

impl FrameRef<'_> {
    /// Materializes an owned [`Frame`] for paths that retain or pass payloads by value.
    pub fn to_owned(self) -> Frame {
        Frame {
            header: self.header,
            payload: self.payload.to_vec(),
        }
    }
}

/// Fixed-capacity stack frame used by zero-allocation NVENC service command queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InlineWireFrame {
    pub header: FrameHeader,
    pub payload: [u8; 32],
}

impl InlineWireFrame {
    pub(crate) fn new(
        opcode: Opcode,
        client_generation: u32,
        seq: u64,
        src: &[u8],
    ) -> Result<Self, String> {
        debug_assert!(src.len() <= 32);
        if src.len() > 32 {
            return Err(String::from("inline frame payload exceeds 32 bytes"));
        }
        let header = FrameHeader::new_request(opcode, client_generation, seq, src.len())?;
        let mut payload = [0u8; 32];
        payload[..src.len()].copy_from_slice(src);
        Ok(Self { header, payload })
    }

    pub(crate) fn wire_len(&self) -> usize {
        HEADER_BYTES + self.header.payload_len as usize
    }

    pub(crate) fn into_frame(self) -> Frame {
        let len = self.header.payload_len as usize;
        Frame {
            header: self.header,
            payload: self.payload[..len].to_vec(),
        }
    }

    pub(crate) fn write_to_deque(&self, dst: &mut VecDeque<u8>) {
        let len = self.header.payload_len as usize;
        dst.reserve(HEADER_BYTES + len);
        self.header.encode_into(dst);
        dst.extend(&self.payload[..len]);
    }

    pub(crate) fn write_to_slice(&self, dst: &mut [u8]) -> usize {
        let len = self.header.payload_len as usize;
        let total = HEADER_BYTES + len;
        dst[..HEADER_BYTES].copy_from_slice(&self.header.encode());
        dst[HEADER_BYTES..total].copy_from_slice(&self.payload[..len]);
        total
    }
}

/// Bounded free-list of cleared `Vec<u8>` buffers for zero-allocation steady-state NVENC bitstreams.
pub(crate) struct BitstreamPool {
    bufs: Vec<Vec<u8>>,
    max_keep: usize,
}

impl BitstreamPool {
    pub(crate) const fn new(max_keep: usize) -> Self {
        Self {
            bufs: Vec::new(),
            max_keep,
        }
    }

    pub(crate) fn take(&mut self, needed_cap: usize) -> Vec<u8> {
        if let Some(pos) = self.bufs.iter().position(|b| b.capacity() >= needed_cap) {
            let mut buf = self.bufs.swap_remove(pos);
            buf.clear();
            return buf;
        }
        if let Some((pos, _)) = self
            .bufs
            .iter()
            .enumerate()
            .max_by_key(|(_, b)| b.capacity())
        {
            let mut buf = self.bufs.swap_remove(pos);
            buf.clear();
            if buf.capacity() < needed_cap {
                buf.reserve(needed_cap);
            }
            return buf;
        }
        Vec::with_capacity(needed_cap)
    }

    pub(crate) fn put(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() == 0 || self.max_keep == 0 {
            return;
        }
        buf.clear();
        if self.bufs.len() < self.max_keep {
            self.bufs.push(buf);
        } else if let Some((pos, _)) = self
            .bufs
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| b.capacity())
            && self.bufs[pos].capacity() < buf.capacity()
        {
            self.bufs[pos] = buf;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.bufs.clear();
    }
}

pub(crate) fn drain_inline_frames_into(
    queue: &mut VecDeque<InlineWireFrame>,
    dst: &mut [u8],
) -> usize {
    let mut written = 0usize;
    while let Some(front) = queue.front() {
        let need = front.wire_len();
        if dst.len() - written < need {
            break;
        }
        let frame = queue.pop_front().unwrap();
        written += frame.write_to_slice(&mut dst[written..written + need]);
    }
    written
}

/// Contiguous byte FIFO retaining its backing allocation across steady-state drain cycles.
pub(crate) struct ByteStream {
    buf: Vec<u8>,
    head: usize,
}

impl ByteStream {
    pub(crate) const fn new() -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.head >= self.buf.len()
    }

    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    pub(crate) fn unread(&self) -> &[u8] {
        &self.buf[self.head..]
    }

    fn prepare_append(&mut self, incoming: usize, compact_cap: usize) {
        if self.head == 0 {
            return;
        }
        let unread = self.buf.len() - self.head;
        if unread == 0 {
            self.clear();
        } else if self.head >= unread || self.buf.len().saturating_add(incoming) > compact_cap {
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(unread);
            self.head = 0;
        }
    }

    pub(crate) fn append(&mut self, data: &[u8], compact_cap: usize) {
        self.prepare_append(data.len(), compact_cap);
        self.buf.extend_from_slice(data);
    }

    pub(crate) fn append_chunks(&mut self, chunks: &[&[u8]], total_len: usize, compact_cap: usize) {
        self.prepare_append(total_len, compact_cap);
        self.buf.reserve(total_len);
        for chunk in chunks {
            self.buf.extend_from_slice(chunk);
        }
    }

    pub(crate) fn consume(&mut self, n: usize) {
        self.head = self.head.saturating_add(n).min(self.buf.len());
        if self.head >= self.buf.len() {
            self.clear();
        }
    }

    pub(crate) fn drain_into(&mut self, dst: &mut [u8]) -> usize {
        let avail = self.unread();
        let take = avail.len().min(dst.len());
        if take == 0 {
            return 0;
        }
        dst[..take].copy_from_slice(&avail[..take]);
        self.consume(take);
        take
    }
}

fn prepare_frame_header(
    opcode: Opcode,
    status_or_flags: u32,
    client_generation: u32,
    seq: u64,
    chunks: &[&[u8]],
) -> Result<(FrameHeader, usize), String> {
    let mut payload_len = 0usize;
    for chunk in chunks {
        payload_len = payload_len
            .checked_add(chunk.len())
            .ok_or_else(|| String::from("request payload length overflow"))?;
    }
    let header = FrameHeader::new_request(opcode, client_generation, seq, payload_len)?
        .with_flags(status_or_flags);
    Ok((header, payload_len))
}

/// Encodes a wire frame directly from borrowed payload slices into `dst` without allocating an
/// intermediate frame buffer.
pub fn write_frame_chunks(
    dst: &mut VecDeque<u8>,
    opcode: Opcode,
    status_or_flags: u32,
    client_generation: u32,
    seq: u64,
    chunks: &[&[u8]],
) -> Result<(), String> {
    let (header, payload_len) =
        prepare_frame_header(opcode, status_or_flags, client_generation, seq, chunks)?;
    dst.reserve(HEADER_BYTES + payload_len);
    header.encode_into(dst);
    for chunk in chunks {
        dst.extend(*chunk);
    }
    Ok(())
}

/// Encodes a zero-flag request frame directly from borrowed payload slices into `dst`.
pub fn write_request_chunks(
    dst: &mut VecDeque<u8>,
    opcode: Opcode,
    client_generation: u32,
    seq: u64,
    chunks: &[&[u8]],
) -> Result<(), String> {
    write_frame_chunks(dst, opcode, 0, client_generation, seq, chunks)
}

pub(crate) fn write_frame_chunks_vec(
    dst: &mut Vec<u8>,
    opcode: Opcode,
    status_or_flags: u32,
    client_generation: u32,
    seq: u64,
    chunks: &[&[u8]],
) -> Result<(), String> {
    let (header, payload_len) =
        prepare_frame_header(opcode, status_or_flags, client_generation, seq, chunks)?;
    dst.reserve(HEADER_BYTES + payload_len);
    dst.extend_from_slice(&header.encode());
    for chunk in chunks {
        dst.extend_from_slice(chunk);
    }
    Ok(())
}

pub(crate) fn validate_user_client_gen(client_generation: u32) -> Result<(), String> {
    if client_generation == 0 || is_host_nvenc_generation(client_generation) {
        return Err(String::from(
            "client_generation must be non-zero and below reserved host range",
        ));
    }
    Ok(())
}

pub(crate) fn pack_pair_u32(first: u32, second: u32) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&first.to_le_bytes());
    out[4..8].copy_from_slice(&second.to_le_bytes());
    out
}

pub(crate) fn pack_ctx_create_hdr(
    ctx_id: u32,
    ctx_flags: u32,
    name: &str,
) -> Result<[u8; 16], String> {
    if name.len() > MAX_CTX_NAME_BYTES {
        return Err(format!(
            "context name length {} exceeds limit {MAX_CTX_NAME_BYTES}",
            name.len()
        ));
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&ctx_id.to_le_bytes());
    out[4..8].copy_from_slice(&ctx_flags.to_le_bytes());
    out[8..12].copy_from_slice(&(name.len() as u32).to_le_bytes());
    Ok(out)
}

pub(crate) fn pack_submit_cmd_hdr(ctx_id: u32, cmd_bytes: &[u8]) -> Result<[u8; 8], String> {
    if !cmd_bytes.len().is_multiple_of(4) {
        return Err(format!(
            "Venus command stream length {} must be 4-byte aligned",
            cmd_bytes.len()
        ));
    }
    if cmd_bytes.len() > MAX_PAYLOAD - 8 {
        return Err(format!(
            "Venus command stream length {} exceeds wire limit {}",
            cmd_bytes.len(),
            MAX_PAYLOAD - 8
        ));
    }
    let ndw = (cmd_bytes.len() / 4) as u32;
    Ok(pack_pair_u32(ctx_id, ndw))
}

pub(crate) fn pack_create_blob(req: CreateBlobReq) -> Result<[u8; 32], String> {
    if req.size == 0 || !req.size.is_multiple_of(PAGE_4K) {
        return Err(format!(
            "blob size {:#x} must be non-zero and 4 KiB aligned",
            req.size
        ));
    }
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&req.res_handle.to_le_bytes());
    out[4..8].copy_from_slice(&req.ctx_id.to_le_bytes());
    out[8..12].copy_from_slice(&req.blob_mem.to_le_bytes());
    out[12..16].copy_from_slice(&req.blob_flags.to_le_bytes());
    out[16..24].copy_from_slice(&req.blob_id.to_le_bytes());
    out[24..32].copy_from_slice(&req.size.to_le_bytes());
    Ok(out)
}

pub(crate) fn pack_display_copy(
    res_handle: u32,
    width: u32,
    height: u32,
    pitch: u32,
    create_seq: u64,
) -> [u8; 24] {
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&res_handle.to_le_bytes());
    out[4..8].copy_from_slice(&width.to_le_bytes());
    out[8..12].copy_from_slice(&height.to_le_bytes());
    out[12..16].copy_from_slice(&pitch.to_le_bytes());
    out[16..24].copy_from_slice(&create_seq.to_le_bytes());
    out
}

pub(crate) fn pack_map_blob(res_handle: u32, pin_id: u64) -> Result<[u8; 16], String> {
    if pin_id == 0 {
        return Err(String::from("map_blob pin_id must be non-zero"));
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&res_handle.to_le_bytes());
    out[8..16].copy_from_slice(&pin_id.to_le_bytes());
    Ok(out)
}

pub(crate) fn pack_confirm_revocation(pin_id: u64) -> Result<[u8; 8], String> {
    if pin_id == 0 {
        return Err(String::from("confirm_revocation pin_id must be non-zero"));
    }
    Ok(pin_id.to_le_bytes())
}

pub(crate) fn pack_fence_prefix(
    ctx_id: u32,
    flags: u32,
    ring_idx: u32,
    fence_id: u64,
) -> [u8; 24] {
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&ctx_id.to_le_bytes());
    out[4..8].copy_from_slice(&flags.to_le_bytes());
    out[8..12].copy_from_slice(&ring_idx.to_le_bytes());
    out[16..24].copy_from_slice(&fence_id.to_le_bytes());
    out
}

pub(crate) fn validate_submit_fenced(
    ctx_id: u32,
    fence_id: u64,
    command: &[u8],
) -> Result<(), String> {
    if ctx_id == 0
        || fence_id == 0
        || command.is_empty()
        || !command.len().is_multiple_of(4)
        || command.len() > MAX_FENCED_COMMAND
    {
        return Err(String::from("invalid fenced Venus submission"));
    }
    Ok(())
}

pub(crate) fn pack_nvenc_init(
    client_generation: u32,
    seq: u64,
    req: NvencInitReq,
) -> Result<InlineWireFrame, String> {
    if client_generation == 0 {
        return Err(String::from("client_generation must be non-zero"));
    }
    if req.width == 0 || req.height == 0 || req.fps_num == 0 || req.fps_den == 0 {
        return Err(String::from("NVENC dimensions and frame rate must be non-zero"));
    }
    let mut payload = [0u8; 32];
    for (idx, field) in [
        req.width,
        req.height,
        req.fps_num,
        req.fps_den,
        req.bitrate_bps,
        req.max_bitrate_bps,
        req.codec,
        req.format,
    ]
    .into_iter()
    .enumerate()
    {
        payload[idx * 4..idx * 4 + 4].copy_from_slice(&field.to_le_bytes());
    }
    InlineWireFrame::new(Opcode::NvencInit, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_bind_resource(
    client_generation: u32,
    seq: u64,
    req: NvencBindReq,
) -> Result<InlineWireFrame, String> {
    validate_user_client_gen(client_generation)?;
    if req.slot_id >= MAX_NVENC_SLOTS {
        return Err(format!("NVENC slot {} exceeds max {MAX_NVENC_SLOTS}", req.slot_id));
    }
    if req.mem_size == 0 || req.offset >= req.mem_size {
        return Err(String::from("NVENC bind mem_size/offset out of range"));
    }
    let mut payload = [0u8; 32];
    payload[0..4].copy_from_slice(&req.res_handle.to_le_bytes());
    payload[4..8].copy_from_slice(&req.slot_id.to_le_bytes());
    payload[8..12].copy_from_slice(&req.pitch.to_le_bytes());
    payload[16..24].copy_from_slice(&req.mem_size.to_le_bytes());
    payload[24..32].copy_from_slice(&req.offset.to_le_bytes());
    InlineWireFrame::new(Opcode::NvencBindResource, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_encode_slot(
    client_generation: u32,
    seq: u64,
    slot_id: u32,
    flags: u32,
    frame_index: u64,
) -> Result<InlineWireFrame, String> {
    validate_user_client_gen(client_generation)?;
    if slot_id >= MAX_NVENC_SLOTS {
        return Err(format!("NVENC slot {slot_id} exceeds max {MAX_NVENC_SLOTS}"));
    }
    let mut payload = [0u8; 16];
    payload[0..4].copy_from_slice(&slot_id.to_le_bytes());
    payload[4..8].copy_from_slice(&flags.to_le_bytes());
    payload[8..16].copy_from_slice(&frame_index.to_le_bytes());
    InlineWireFrame::new(Opcode::NvencEncodeSlot, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_unbind_slot(
    client_generation: u32,
    seq: u64,
    slot_id: u32,
) -> Result<InlineWireFrame, String> {
    validate_user_client_gen(client_generation)?;
    if slot_id >= MAX_NVENC_SLOTS {
        return Err(format!("NVENC slot {slot_id} exceeds max {MAX_NVENC_SLOTS}"));
    }
    let payload = pack_pair_u32(slot_id, 0);
    InlineWireFrame::new(Opcode::NvencUnbindSlot, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_shutdown(client_generation: u32, seq: u64) -> Result<InlineWireFrame, String> {
    if client_generation == 0 {
        return Err(String::from("client_generation must be non-zero"));
    }
    InlineWireFrame::new(Opcode::NvencShutdown, client_generation, seq, &[])
}

pub(crate) fn pack_nvenc_read_chunk(
    client_generation: u32,
    seq: u64,
    frame_index: u64,
    offset: u32,
    max_len: u32,
) -> Result<InlineWireFrame, String> {
    if client_generation == 0 {
        return Err(String::from("client_generation must be non-zero"));
    }
    if max_len == 0 {
        return Err(String::from("NVENC read chunk max_len must be non-zero"));
    }
    let mut payload = [0u8; 16];
    payload[0..8].copy_from_slice(&frame_index.to_le_bytes());
    payload[8..12].copy_from_slice(&offset.to_le_bytes());
    payload[12..16].copy_from_slice(&max_len.to_le_bytes());
    InlineWireFrame::new(Opcode::NvencReadChunk, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_alloc_host_slot(
    client_generation: u32,
    seq: u64,
    slot_id: u32,
    pitch_bytes: u32,
) -> Result<InlineWireFrame, String> {
    if !is_host_nvenc_generation(client_generation) {
        return Err(String::from(
            "ALLOC_HOST_SLOT requires reserved host client_generation",
        ));
    }
    if seq == 0 {
        return Err(String::from("ALLOC_HOST_SLOT seq must be non-zero"));
    }
    if slot_id >= MAX_HOST_NVENC_SLOTS {
        return Err(format!(
            "host NVENC slot {slot_id} exceeds max {MAX_HOST_NVENC_SLOTS}"
        ));
    }
    if pitch_bytes == 0 || !pitch_bytes.is_multiple_of(4) {
        return Err(format!(
            "host NVENC pitch {pitch_bytes} must be non-zero and 4-byte aligned"
        ));
    }
    let payload = pack_pair_u32(slot_id, pitch_bytes);
    InlineWireFrame::new(Opcode::NvencAllocHostSlot, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_encode_host_slot(
    client_generation: u32,
    seq: u64,
    slot_id: u32,
    flags: u32,
    frame_index: u64,
    slot_generation: u64,
) -> Result<InlineWireFrame, String> {
    if !is_host_nvenc_generation(client_generation) {
        return Err(String::from(
            "ENCODE_HOST_SLOT requires reserved host client_generation",
        ));
    }
    if seq == 0 {
        return Err(String::from("ENCODE_HOST_SLOT seq must be non-zero"));
    }
    if slot_id >= MAX_HOST_NVENC_SLOTS {
        return Err(format!(
            "host NVENC slot {slot_id} exceeds max {MAX_HOST_NVENC_SLOTS}"
        ));
    }
    if (flags & !1u32) != 0 {
        return Err(format!("invalid host NVENC encode flags {flags:#x}"));
    }
    if slot_generation == 0 {
        return Err(String::from("ENCODE_HOST_SLOT slot_generation must be non-zero"));
    }
    let mut payload = [0u8; 24];
    payload[0..4].copy_from_slice(&slot_id.to_le_bytes());
    payload[4..8].copy_from_slice(&flags.to_le_bytes());
    payload[8..16].copy_from_slice(&frame_index.to_le_bytes());
    payload[16..24].copy_from_slice(&slot_generation.to_le_bytes());
    InlineWireFrame::new(Opcode::NvencEncodeHostSlot, client_generation, seq, &payload)
}

pub(crate) fn pack_nvenc_free_host_slot(
    client_generation: u32,
    seq: u64,
    slot_id: u32,
    slot_generation: u64,
) -> Result<InlineWireFrame, String> {
    if !is_host_nvenc_generation(client_generation) {
        return Err(String::from(
            "FREE_HOST_SLOT requires reserved host client_generation",
        ));
    }
    if seq == 0 {
        return Err(String::from("FREE_HOST_SLOT seq must be non-zero"));
    }
    if slot_id >= MAX_HOST_NVENC_SLOTS {
        return Err(format!(
            "host NVENC slot {slot_id} exceeds max {MAX_HOST_NVENC_SLOTS}"
        ));
    }
    if slot_generation == 0 {
        return Err(String::from("FREE_HOST_SLOT slot_generation must be non-zero"));
    }
    let mut payload = [0u8; 16];
    payload[0..4].copy_from_slice(&slot_id.to_le_bytes());
    payload[8..16].copy_from_slice(&slot_generation.to_le_bytes());
    InlineWireFrame::new(Opcode::NvencFreeHostSlot, client_generation, seq, &payload)
}

/// Complete decoded wire frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub header: FrameHeader,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn new_request(
        opcode: Opcode,
        client_generation: u32,
        seq: u64,
        payload: Vec<u8>,
    ) -> Result<Self, String> {
        let header = FrameHeader::new_request(opcode, client_generation, seq, payload.len())?;
        Ok(Self { header, payload })
    }

    pub fn hello(seq: u64) -> Self {
        Self {
            header: FrameHeader {
                opcode: Opcode::Hello,
                status_or_flags: 0,
                payload_len: 0,
                client_generation: 0,
                seq,
            },
            payload: Vec::new(),
        }
    }

    pub fn gpu_telemetry(seq: u64) -> Result<Self, String> {
        if seq == 0 {
            return Err(String::from("GPU_TELEMETRY seq must be non-zero"));
        }
        Self::new_request(Opcode::GpuTelemetry, 0, seq, Vec::new())
    }

    pub fn client_open(client_generation: u32, seq: u64) -> Result<Self, String> {
        validate_user_client_gen(client_generation)?;
        let mut frame = Self::new_request(Opcode::ClientOpen, client_generation, seq, Vec::new())?;
        frame.header.status_or_flags =
            CLIENT_FLAG_FENCE_READY | CLIENT_FLAG_SUBMIT_FENCED | CLIENT_FLAG_EVENT_FIRST;
        Ok(frame)
    }

    pub fn client_close(client_generation: u32, seq: u64) -> Result<Self, String> {
        validate_user_client_gen(client_generation)?;
        Self::new_request(Opcode::ClientClose, client_generation, seq, Vec::new())
    }

    pub fn get_capset(
        client_generation: u32,
        seq: u64,
        capset_id: u32,
        capset_version: u32,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::GetCapset,
            client_generation,
            seq,
            pack_pair_u32(capset_id, capset_version).to_vec(),
        )
    }

    pub fn ctx_create(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        ctx_flags: u32,
        name: &str,
    ) -> Result<Self, String> {
        let hdr = pack_ctx_create_hdr(ctx_id, ctx_flags, name)?;
        let mut payload = Vec::with_capacity(16 + name.len());
        payload.extend_from_slice(&hdr);
        payload.extend_from_slice(name.as_bytes());
        Self::new_request(Opcode::CtxCreate, client_generation, seq, payload)
    }

    pub fn ctx_destroy(client_generation: u32, seq: u64, ctx_id: u32) -> Result<Self, String> {
        Self::new_request(
            Opcode::CtxDestroy,
            client_generation,
            seq,
            ctx_id.to_le_bytes().to_vec(),
        )
    }

    pub fn ctx_attach_resource(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        res_handle: u32,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::CtxAttachResource,
            client_generation,
            seq,
            pack_pair_u32(ctx_id, res_handle).to_vec(),
        )
    }

    pub fn ctx_detach_resource(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        res_handle: u32,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::CtxDetachResource,
            client_generation,
            seq,
            pack_pair_u32(ctx_id, res_handle).to_vec(),
        )
    }

    pub fn submit_cmd(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        cmd_bytes: &[u8],
    ) -> Result<Self, String> {
        let hdr = pack_submit_cmd_hdr(ctx_id, cmd_bytes)?;
        let mut payload = Vec::with_capacity(8 + cmd_bytes.len());
        payload.extend_from_slice(&hdr);
        payload.extend_from_slice(cmd_bytes);
        Self::new_request(Opcode::SubmitCmd, client_generation, seq, payload)
    }

    pub fn create_blob(
        client_generation: u32,
        seq: u64,
        req: CreateBlobReq,
    ) -> Result<Self, String> {
        let payload = pack_create_blob(req)?.to_vec();
        Self::new_request(Opcode::CreateBlob, client_generation, seq, payload)
    }

    /// One linear, origin-aligned BGRX/BGRA image in a live renderer blob.
    pub fn display_copy(
        client_generation: u32,
        seq: u64,
        res_handle: u32,
        width: u32,
        height: u32,
        pitch: u32,
        create_seq: u64,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::DisplayCopy,
            client_generation,
            seq,
            pack_display_copy(res_handle, width, height, pitch, create_seq).to_vec(),
        )
    }

    pub fn map_blob(
        client_generation: u32,
        seq: u64,
        res_handle: u32,
        pin_id: u64,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::MapBlob,
            client_generation,
            seq,
            pack_map_blob(res_handle, pin_id)?.to_vec(),
        )
    }

    pub fn confirm_revocation(
        client_generation: u32,
        seq: u64,
        pin_id: u64,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::ConfirmRevocation,
            client_generation,
            seq,
            pack_confirm_revocation(pin_id)?.to_vec(),
        )
    }

    pub fn unmap_blob(client_generation: u32, seq: u64, res_handle: u32) -> Result<Self, String> {
        Self::new_request(
            Opcode::UnmapBlob,
            client_generation,
            seq,
            res_handle.to_le_bytes().to_vec(),
        )
    }

    pub fn unref_resource(
        client_generation: u32,
        seq: u64,
        res_handle: u32,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::UnrefResource,
            client_generation,
            seq,
            res_handle.to_le_bytes().to_vec(),
        )
    }

    pub fn create_fence(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        flags: u32,
        ring_idx: u32,
        fence_id: u64,
    ) -> Result<Self, String> {
        let payload = Self::fence_payload(ctx_id, flags, ring_idx, fence_id, &[]);
        Self::new_request(Opcode::CreateFence, client_generation, seq, payload)
    }

    pub fn poll_fences(client_generation: u32, seq: u64) -> Result<Self, String> {
        Self::new_request(Opcode::PollFences, client_generation, seq, Vec::new())
    }

    /// One CREATE_FENCE header followed by a nonempty Venus command stream.
    /// The worker submits the command before it creates the fence.
    pub fn submit_fenced(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        ring_idx: u32,
        fence_id: u64,
        command: &[u8],
    ) -> Result<Self, String> {
        validate_submit_fenced(ctx_id, fence_id, command)?;
        let payload = Self::fence_payload(ctx_id, 0, ring_idx, fence_id, command);
        Self::new_request(Opcode::SubmitFenced, client_generation, seq, payload)
    }

    fn fence_payload(ctx_id: u32, flags: u32, ring_idx: u32, fence_id: u64, command: &[u8]) -> Vec<u8> {
        let prefix = pack_fence_prefix(ctx_id, flags, ring_idx, fence_id);
        let mut payload = Vec::with_capacity(prefix.len() + command.len());
        payload.extend_from_slice(&prefix);
        payload.extend_from_slice(command);
        payload
    }

    pub fn export_blob_info(
        client_generation: u32,
        seq: u64,
        res_handle: u32,
    ) -> Result<Self, String> {
        Self::new_request(
            Opcode::ExportBlobInfo,
            client_generation,
            seq,
            res_handle.to_le_bytes().to_vec(),
        )
    }

    pub fn ping_worker(client_generation: u32, seq: u64) -> Result<Self, String> {
        Self::new_request(Opcode::PingWorker, client_generation, seq, Vec::new())
    }

    pub fn nvenc_init(
        client_generation: u32,
        seq: u64,
        req: NvencInitReq,
    ) -> Result<Self, String> {
        pack_nvenc_init(client_generation, seq, req).map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_bind_resource(
        client_generation: u32,
        seq: u64,
        req: NvencBindReq,
    ) -> Result<Self, String> {
        pack_nvenc_bind_resource(client_generation, seq, req).map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_encode_slot(
        client_generation: u32,
        seq: u64,
        slot_id: u32,
        flags: u32,
        frame_index: u64,
    ) -> Result<Self, String> {
        pack_nvenc_encode_slot(client_generation, seq, slot_id, flags, frame_index)
            .map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_unbind_slot(
        client_generation: u32,
        seq: u64,
        slot_id: u32,
    ) -> Result<Self, String> {
        pack_nvenc_unbind_slot(client_generation, seq, slot_id).map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_shutdown(client_generation: u32, seq: u64) -> Result<Self, String> {
        pack_nvenc_shutdown(client_generation, seq).map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_read_chunk(
        client_generation: u32,
        seq: u64,
        frame_index: u64,
        offset: u32,
        max_len: u32,
    ) -> Result<Self, String> {
        pack_nvenc_read_chunk(client_generation, seq, frame_index, offset, max_len)
            .map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_alloc_host_slot(
        client_generation: u32,
        seq: u64,
        slot_id: u32,
        pitch_bytes: u32,
    ) -> Result<Self, String> {
        pack_nvenc_alloc_host_slot(client_generation, seq, slot_id, pitch_bytes)
            .map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_encode_host_slot(
        client_generation: u32,
        seq: u64,
        slot_id: u32,
        flags: u32,
        frame_index: u64,
        slot_generation: u64,
    ) -> Result<Self, String> {
        pack_nvenc_encode_host_slot(
            client_generation,
            seq,
            slot_id,
            flags,
            frame_index,
            slot_generation,
        )
        .map(InlineWireFrame::into_frame)
    }

    pub fn nvenc_free_host_slot(
        client_generation: u32,
        seq: u64,
        slot_id: u32,
        slot_generation: u64,
    ) -> Result<Self, String> {
        pack_nvenc_free_host_slot(client_generation, seq, slot_id, slot_generation)
            .map(InlineWireFrame::into_frame)
    }

    /// Encodes this frame into `dst`, reusing `dst`'s existing vector allocation.
    pub fn encode_into_vec(&self, dst: &mut Vec<u8>) -> Result<(), String> {
        if self.payload.len() != self.header.payload_len as usize
            || self.payload.len() > MAX_PAYLOAD
        {
            return Err(String::from("frame header payload_len mismatch"));
        }
        dst.clear();
        dst.reserve(HEADER_BYTES + self.payload.len());
        dst.extend_from_slice(&self.header.encode());
        dst.extend_from_slice(&self.payload);
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.encode_into_vec(&mut out)?;
        Ok(out)
    }

    /// Writes this frame directly into `dst` without allocating an intermediate `Vec`.
    pub fn encode_into(&self, dst: &mut VecDeque<u8>) -> Result<(), String> {
        if self.payload.len() != self.header.payload_len as usize
            || self.payload.len() > MAX_PAYLOAD
        {
            return Err(String::from("frame header payload_len mismatch"));
        }
        dst.reserve(HEADER_BYTES + self.payload.len());
        self.header.encode_into(dst);
        dst.extend(&self.payload);
        Ok(())
    }
}

/// Incremental bounded byte-stream decoder for `virtio-console` / socket streams.
#[derive(Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    head: usize,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    fn compact_if_needed(&mut self, incoming: usize) {
        if self.head == 0 {
            return;
        }
        let unread = self.buf.len() - self.head;
        if unread == 0 {
            self.reset();
            return;
        }
        let cap = (HEADER_BYTES + MAX_PAYLOAD) * 2;
        if self.buf.len().saturating_add(incoming) > cap || self.head >= unread {
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(unread);
            self.head = 0;
        }
    }

    /// Appends incoming stream bytes (rejecting overflow past 2x max frame capacity).
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<(), String> {
        let cap = (HEADER_BYTES + MAX_PAYLOAD) * 2;
        let unread = self.buf.len() - self.head;
        if unread.saturating_add(chunk.len()) > cap {
            self.reset();
            return Err(String::from("GPU wire stream buffer overflow"));
        }
        self.compact_if_needed(chunk.len());
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    /// Decodes the next complete frame as a zero-allocation borrowed [`FrameRef`], passing it to
    /// `f` before advancing the stream cursor. Returns `Ok(None)` when more bytes are needed.
    pub fn try_next_frame<R>(
        &mut self,
        f: impl FnOnce(FrameRef<'_>) -> Result<R, String>,
    ) -> Result<Option<R>, String> {
        let unread = &self.buf[self.head..];
        if unread.len() < HEADER_BYTES {
            return Ok(None);
        }
        let header = match FrameHeader::decode(&unread[..HEADER_BYTES]) {
            Ok(h) => h,
            Err(err) => {
                self.reset();
                return Err(err);
            }
        };
        let total = HEADER_BYTES + header.payload_len as usize;
        if unread.len() < total {
            return Ok(None);
        }
        let payload_start = self.head + HEADER_BYTES;
        let payload_end = self.head + total;
        let res = f(FrameRef {
            header,
            payload: &self.buf[payload_start..payload_end],
        });
        self.head = payload_end;
        if self.head == self.buf.len() {
            self.reset();
        }
        res.map(Some)
    }

    /// Decodes the next complete frame into reusable `payload_out` without allocating in steady
    /// state, returning `Ok(None)` when more bytes are needed.
    pub fn next_frame_into(&mut self, payload_out: &mut Vec<u8>) -> Result<Option<FrameHeader>, String> {
        payload_out.clear();
        self.try_next_frame(|f| {
            payload_out.extend_from_slice(f.payload);
            Ok(f.header)
        })
    }

    /// Decodes the next complete frame if buffered, returning `Ok(None)` when more bytes are needed.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, String> {
        self.try_next_frame(|f| {
            Ok(Frame {
                header: f.header,
                payload: f.payload.to_vec(),
            })
        })
    }
}

/// Decoded `OP_HELLO` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HelloResp {
    pub max_clients: u32,
    pub venus_capset_max_ver: u32,
    pub venus_capset_max_size: u32,
    pub nvenc_available: bool,
}

impl HelloResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        if payload.len() != 16 {
            return Err(format!("HELLO response length {} != 16", payload.len()));
        }
        Ok(Self {
            max_clients: read_u32(payload, 0),
            venus_capset_max_ver: read_u32(payload, 4),
            venus_capset_max_size: read_u32(payload, 8),
            nvenc_available: read_u32(payload, 12) != 0,
        })
    }
}

/// Validity bitmask flags matching `CRANOS_GPU_TELEM_*` in `scripts/gpu_service/protocol.h`.
pub const TELEM_PSTATE: u32 = 1 << 0;
pub const TELEM_POWER_MW: u32 = 1 << 1;
pub const TELEM_TEMP_C: u32 = 1 << 2;
pub const TELEM_VRAM: u32 = 1 << 3;
pub const TELEM_UTIL: u32 = 1 << 4;
pub const TELEM_VALID_MASK: u32 =
    TELEM_PSTATE | TELEM_POWER_MW | TELEM_TEMP_C | TELEM_VRAM | TELEM_UTIL;
/// Exact wire byte length of [`GpuTelemetry`] (`struct cranos_gpu_telemetry_resp`).
pub const GPU_TELEMETRY_BYTES: usize = 48;

/// VRAM usage snapshot returned inside [`GpuTelemetry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVramTelemetry {
    pub used_bytes: u64,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// GPU and memory controller utilization percentages returned inside [`GpuTelemetry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuUtilTelemetry {
    pub gpu_pct: u32,
    pub mem_pct: u32,
}

/// Decoded `OP_GPU_TELEMETRY` response payload from `cranos_gpu_service`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTelemetry {
    pub pstate: Option<u32>,
    pub power_mw: Option<u32>,
    pub temp_c: Option<u32>,
    pub util: Option<GpuUtilTelemetry>,
    pub vram: Option<GpuVramTelemetry>,
}

impl GpuTelemetry {
    pub fn encode(self) -> Result<[u8; GPU_TELEMETRY_BYTES], String> {
        let mut flags = 0u32;
        let pstate = match self.pstate {
            Some(ps) if ps <= 15 => {
                flags |= TELEM_PSTATE;
                ps
            }
            Some(ps) => return Err(format!("GPU_TELEMETRY pstate {ps} exceeds 15")),
            None => 0,
        };
        let power_mw = match self.power_mw {
            Some(mw) => {
                flags |= TELEM_POWER_MW;
                mw
            }
            None => 0,
        };
        let temp_c = match self.temp_c {
            Some(tc) if tc <= 255 => {
                flags |= TELEM_TEMP_C;
                tc
            }
            Some(tc) => return Err(format!("GPU_TELEMETRY temp_c {tc} exceeds 255")),
            None => 0,
        };
        let (gpu_util_pct, mem_util_pct) = match self.util {
            Some(u) if u.gpu_pct <= 100 && u.mem_pct <= 100 => {
                flags |= TELEM_UTIL;
                (u.gpu_pct, u.mem_pct)
            }
            Some(u) => {
                return Err(format!(
                    "GPU_TELEMETRY util ({}, {}) exceeds 100%",
                    u.gpu_pct, u.mem_pct
                ));
            }
            None => (0, 0),
        };
        let (vram_used_bytes, vram_free_bytes, vram_total_bytes) = match self.vram {
            Some(v) if v.total_bytes > 0 => {
                flags |= TELEM_VRAM;
                (v.used_bytes, v.free_bytes, v.total_bytes)
            }
            Some(_) => return Err(String::from("GPU_TELEMETRY vram total_bytes must be > 0")),
            None => (0, 0, 0),
        };
        if flags == 0 {
            return Err(String::from("GPU_TELEMETRY requires at least one valid metric"));
        }
        let mut out = [0u8; GPU_TELEMETRY_BYTES];
        out[0..4].copy_from_slice(&flags.to_le_bytes());
        out[4..8].copy_from_slice(&pstate.to_le_bytes());
        out[8..12].copy_from_slice(&power_mw.to_le_bytes());
        out[12..16].copy_from_slice(&temp_c.to_le_bytes());
        out[16..20].copy_from_slice(&gpu_util_pct.to_le_bytes());
        out[20..24].copy_from_slice(&mem_util_pct.to_le_bytes());
        out[24..32].copy_from_slice(&vram_used_bytes.to_le_bytes());
        out[32..40].copy_from_slice(&vram_free_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&vram_total_bytes.to_le_bytes());
        Ok(out)
    }

    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        if payload.len() != GPU_TELEMETRY_BYTES {
            return Err(format!(
                "GPU_TELEMETRY response length {} != {GPU_TELEMETRY_BYTES}",
                payload.len()
            ));
        }
        let valid_flags = read_u32(payload, 0);
        if valid_flags == 0 {
            return Err(String::from("GPU_TELEMETRY response has no valid metrics"));
        }
        if (valid_flags & !TELEM_VALID_MASK) != 0 {
            return Err(format!(
                "GPU_TELEMETRY response has unknown flag bits {valid_flags:#x}"
            ));
        }
        let pstate = if (valid_flags & TELEM_PSTATE) != 0 {
            let ps = read_u32(payload, 4);
            if ps > 15 {
                return Err(format!("GPU_TELEMETRY pstate {ps} exceeds 15"));
            }
            Some(ps)
        } else {
            None
        };
        let power_mw = if (valid_flags & TELEM_POWER_MW) != 0 {
            Some(read_u32(payload, 8))
        } else {
            None
        };
        let temp_c = if (valid_flags & TELEM_TEMP_C) != 0 {
            let tc = read_u32(payload, 12);
            if tc > 255 {
                return Err(format!("GPU_TELEMETRY temp_c {tc} exceeds 255"));
            }
            Some(tc)
        } else {
            None
        };
        let util = if (valid_flags & TELEM_UTIL) != 0 {
            let gpu_pct = read_u32(payload, 16);
            let mem_pct = read_u32(payload, 20);
            if gpu_pct > 100 || mem_pct > 100 {
                return Err(format!(
                    "GPU_TELEMETRY util ({gpu_pct}, {mem_pct}) exceeds 100%"
                ));
            }
            Some(GpuUtilTelemetry { gpu_pct, mem_pct })
        } else {
            None
        };
        let vram = if (valid_flags & TELEM_VRAM) != 0 {
            let used_bytes = read_u64(payload, 24);
            let free_bytes = read_u64(payload, 32);
            let total_bytes = read_u64(payload, 40);
            if total_bytes == 0 {
                return Err(String::from("GPU_TELEMETRY vram total_bytes must be > 0"));
            }
            Some(GpuVramTelemetry {
                used_bytes,
                free_bytes,
                total_bytes,
            })
        } else {
            None
        };
        Ok(Self {
            pstate,
            power_mw,
            temp_c,
            util,
            vram,
        })
    }
}

/// The supervisor can confirm that all renderer workers and pins are gone.
pub const CLIENT_FLAG_RENDERER_DRAIN: u32 = 1;
/// The client accepts unsolicited FENCE_READY frames on sequence zero.
pub const CLIENT_FLAG_FENCE_READY: u32 = 2;
/// A nonempty command can share a single transaction with its fence.
pub const CLIENT_FLAG_SUBMIT_FENCED: u32 = 4;
/// The worker watches the renderer before replying. Delay the first safety poll.
pub const CLIENT_FLAG_EVENT_FIRST: u32 = 8;
pub const MAX_FENCED_COMMAND: usize = MAX_PAYLOAD - 24;

/// Decoded `OP_CLIENT_OPEN` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientOpenResp {
    pub worker_pid: u32,
    pub venus_capset_max_ver: u32,
    pub venus_capset_max_size: u32,
    pub flags: u32,
}

impl ClientOpenResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        if payload.len() != 16 {
            return Err(format!(
                "CLIENT_OPEN response length {} != 16",
                payload.len()
            ));
        }
        Ok(Self {
            worker_pid: read_u32(payload, 0),
            venus_capset_max_ver: read_u32(payload, 4),
            venus_capset_max_size: read_u32(payload, 8),
            flags: read_u32(payload, 12),
        })
    }
}

/// Decoded `OP_CREATE_BLOB` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateBlobResp {
    pub map_info: u32,
}

impl CreateBlobResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        if payload.len() != 8 {
            return Err(format!(
                "CREATE_BLOB response length {} != 8",
                payload.len()
            ));
        }
        let reserved = read_u32(payload, 4);
        if reserved != 0 {
            return Err(format!("CREATE_BLOB non-zero reserved field {reserved:#x}"));
        }
        Ok(Self {
            map_info: read_u32(payload, 0),
        })
    }
}

/// Decoded `OP_NVENC_ENCODE_SLOT` response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvencEncodeResp {
    pub frame_index: u64,
    pub total_bitstream_bytes: u32,
    pub encode_us: u32,
    pub picture_type: u32,
    pub chunk: Vec<u8>,
}

/// Borrowed zero-allocation view of `OP_NVENC_ENCODE_SLOT` / `OP_ENCODE_HOST_SLOT` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvencEncodeRespRef<'a> {
    pub frame_index: u64,
    pub total_bitstream_bytes: u32,
    pub encode_us: u32,
    pub picture_type: u32,
    pub chunk: &'a [u8],
}

impl<'a> NvencEncodeRespRef<'a> {
    /// Parses an NVENC encode reply payload in place without copying chunk bytes.
    pub fn decode(payload: &'a [u8]) -> Result<Self, String> {
        if payload.len() < 24 {
            return Err(format!(
                "NVENC_ENCODE_SLOT response too short ({})",
                payload.len()
            ));
        }
        let frame_index = read_u64(payload, 0);
        let total_bitstream_bytes = read_u32(payload, 8);
        let chunk_bytes = read_u32(payload, 12) as usize;
        let encode_us = read_u32(payload, 16);
        let picture_type = read_u32(payload, 20);
        if total_bitstream_bytes == 0 || chunk_bytes == 0 {
            return Err(String::from("NVENC_ENCODE_SLOT empty bitstream"));
        }
        if chunk_bytes > total_bitstream_bytes as usize {
            return Err(format!(
                "NVENC_ENCODE_SLOT chunk_bytes {chunk_bytes} > total {total_bitstream_bytes}"
            ));
        }
        if payload.len() != 24 + chunk_bytes {
            return Err(format!(
                "NVENC_ENCODE_SLOT payload length {} != {}",
                payload.len(),
                24 + chunk_bytes
            ));
        }
        Ok(Self {
            frame_index,
            total_bitstream_bytes,
            encode_us,
            picture_type,
            chunk: &payload[24..],
        })
    }
}

impl NvencEncodeResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        let r = NvencEncodeRespRef::decode(payload)?;
        Ok(Self {
            frame_index: r.frame_index,
            total_bitstream_bytes: r.total_bitstream_bytes,
            encode_us: r.encode_us,
            picture_type: r.picture_type,
            chunk: r.chunk.to_vec(),
        })
    }
}

/// Decoded `OP_EXPORT_BLOB_INFO` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportBlobResp {
    pub fd_type: u32,
    pub exportable: bool,
}

impl ExportBlobResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        if payload.len() != 8 {
            return Err(format!(
                "EXPORT_BLOB_INFO response length {} != 8",
                payload.len()
            ));
        }
        Ok(Self {
            fd_type: read_u32(payload, 0),
            exportable: read_u32(payload, 4) != 0,
        })
    }
}

/// Contiguous run of GPU-service guest 4 KiB PFNs returned by `OP_MAP_BLOB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PfnRun {
    pub guest_pfn: u64,
    pub page_count: u64,
}

/// Zero-allocation borrowed view of `OP_MAP_BLOB` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapBlobRespRef<'a> {
    pub mapped_size: u64,
    pub cache_mode: BlobCacheMode,
    pub run_chunks: &'a [[u8; 16]],
}

impl<'a> MapBlobRespRef<'a> {
    /// Decodes `payload` without allocating `Vec<PfnRun>`.
    pub fn decode(payload: &'a [u8]) -> Result<Self, String> {
        if payload.len() < 16 {
            return Err(format!("MAP_BLOB response too short ({})", payload.len()));
        }
        let mapped_size = read_u64(payload, 0);
        if mapped_size == 0 || !mapped_size.is_multiple_of(PAGE_4K) {
            return Err(format!(
                "MAP_BLOB mapped_size {mapped_size:#x} must be non-zero and 4 KiB aligned"
            ));
        }
        let map_info = read_u32(payload, 8);
        let count = read_u32(payload, 12) as usize;
        if count > MAX_PFN_RUNS {
            return Err(format!(
                "MAP_BLOB pfn_run_count {count} exceeds limit {MAX_PFN_RUNS}"
            ));
        }
        let expected_len = 16usize
            .checked_add(count.checked_mul(16).ok_or("PFN run byte length overflow")?)
            .ok_or("MAP_BLOB payload length overflow")?;
        if payload.len() != expected_len {
            return Err(format!(
                "MAP_BLOB payload length {} != expected {expected_len}",
                payload.len()
            ));
        }
        let cache_mode = match map_info & 0x0F {
            1 => BlobCacheMode::Cached,
            2 => BlobCacheMode::Uncached,
            3 => BlobCacheMode::WriteCombining,
            other => return Err(format!("invalid virgl map_info cache mode {other}")),
        };
        let run_chunks = payload[16..].as_chunks::<16>().0;
        Ok(Self {
            mapped_size,
            cache_mode,
            run_chunks,
        })
    }

    #[inline]
    pub const fn run_count(self) -> usize {
        self.run_chunks.len()
    }

    #[inline]
    pub fn run(self, idx: usize) -> Option<PfnRun> {
        let chunk = self.run_chunks.get(idx)?;
        Some(PfnRun {
            guest_pfn: read_u64(chunk, 0),
            page_count: read_u64(chunk, 8),
        })
    }
}

/// Decoded `OP_MAP_BLOB` response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapBlobResp {
    pub mapped_size: u64,
    pub cache_mode: BlobCacheMode,
    pub pfn_runs: Vec<PfnRun>,
}

impl MapBlobResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        let borrowed = MapBlobRespRef::decode(payload)?;
        let mut pfn_runs = Vec::with_capacity(borrowed.run_chunks.len());
        for chunk in borrowed.run_chunks {
            pfn_runs.push(PfnRun {
                guest_pfn: read_u64(chunk, 0),
                page_count: read_u64(chunk, 8),
            });
        }
        Ok(Self {
            mapped_size: borrowed.mapped_size,
            cache_mode: borrowed.cache_mode,
            pfn_runs,
        })
    }
}

/// Zero-allocation borrowed view of `OP_ALLOC_HOST_SLOT` response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocHostSlotRespRef<'a> {
    pub slot_generation: u64,
    pub map: MapBlobRespRef<'a>,
}

impl<'a> AllocHostSlotRespRef<'a> {
    /// Decodes `payload` without allocating intermediate `Vec<PfnRun>`.
    pub fn decode(payload: &'a [u8]) -> Result<Self, String> {
        if payload.len() < 24 {
            return Err(format!(
                "ALLOC_HOST_SLOT response too short ({} < 24)",
                payload.len()
            ));
        }
        let slot_generation = read_u64(payload, 0);
        if slot_generation == 0 {
            return Err(String::from("ALLOC_HOST_SLOT slot_generation must be non-zero"));
        }
        let raw_map_info = read_u32(payload, 16);
        if raw_map_info != BlobCacheMode::Cached as u32 {
            return Err(format!(
                "ALLOC_HOST_SLOT requires exact WB map_info=1, got {raw_map_info:#x}"
            ));
        }
        let map = MapBlobRespRef::decode(&payload[8..])?;
        if map.cache_mode != BlobCacheMode::Cached {
            return Err(String::from("ALLOC_HOST_SLOT cache_mode must be WriteBack"));
        }
        if map.mapped_size > MAX_HOST_NVENC_SLOT_BYTES {
            return Err(format!(
                "ALLOC_HOST_SLOT mapped_size {:#x} exceeds limit {MAX_HOST_NVENC_SLOT_BYTES:#x}",
                map.mapped_size
            ));
        }
        Ok(Self {
            slot_generation,
            map,
        })
    }
}

/// Decoded `OP_ALLOC_HOST_SLOT` response payload (`u64 slot_generation` + WB `MapBlobResp`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocHostSlotResp {
    pub slot_generation: u64,
    pub map: MapBlobResp,
}

impl AllocHostSlotResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        let borrowed = AllocHostSlotRespRef::decode(payload)?;
        let mut pfn_runs = Vec::with_capacity(borrowed.map.run_chunks.len());
        for chunk in borrowed.map.run_chunks {
            pfn_runs.push(PfnRun {
                guest_pfn: read_u64(chunk, 0),
                page_count: read_u64(chunk, 8),
            });
        }
        Ok(Self {
            slot_generation: borrowed.slot_generation,
            map: MapBlobResp {
                mapped_size: borrowed.map.mapped_size,
                cache_mode: borrowed.map.cache_mode,
                pfn_runs,
            },
        })
    }
}

/// Decoded retired fence event from `OP_CREATE_FENCE` / `OP_POLL_FENCES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceEvent {
    pub ctx_id: u32,
    pub ring_idx: u32,
    pub fence_id: u64,
}

impl FenceEvent {
    pub(crate) fn validate_chunks(payload: &[u8]) -> Result<&[[u8; 16]], String> {
        let (chunks, rem) = payload.as_chunks::<16>();
        if !rem.is_empty() {
            return Err(format!(
                "fence event list length {} not multiple of 16",
                payload.len()
            ));
        }
        Ok(chunks)
    }

    pub(crate) fn from_chunk(chunk: &[u8; 16]) -> Self {
        Self {
            ctx_id: read_u32(chunk, 0),
            ring_idx: read_u32(chunk, 4),
            fence_id: read_u64(chunk, 8),
        }
    }

    /// Validates a packed list of 16-byte fence events and invokes `on_event` per entry without
    /// heap allocation.
    pub fn decode_each(
        payload: &[u8],
        mut on_event: impl FnMut(Self),
    ) -> Result<(), String> {
        for chunk in Self::validate_chunks(payload)? {
            on_event(Self::from_chunk(chunk));
        }
        Ok(())
    }

    pub fn decode_list(payload: &[u8]) -> Result<Vec<Self>, String> {
        let chunks = Self::validate_chunks(payload)?;
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            out.push(Self::from_chunk(chunk));
        }
        Ok(out)
    }
}

/// Authorized physical backing regions belonging to the GPU-service VM that may back host-visible
/// Venus blobs mapped into isolated app guests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceBackingRegions {
    /// Physical host base address of the GPU-service VM's RAM arena lease (`4 KiB` aligned).
    pub service_ram_hpa: u64,
    /// Total byte length of the GPU-service VM's RAM (`4 KiB` aligned).
    pub service_ram_bytes: u64,
    /// Optional GPU-service BAR1 prefetchable VRAM aperture `(guest_gpa_range, host_hpa_base)`.
    pub gpu_bar1: Option<(Range<u64>, u64)>,
}

fn validate_backing_regions(regions: &ServiceBackingRegions) -> Result<(), String> {
    if regions.service_ram_bytes == 0
        || !regions.service_ram_hpa.is_multiple_of(PAGE_4K)
        || !regions.service_ram_bytes.is_multiple_of(PAGE_4K)
    {
        return Err(String::from("service RAM backing region must be non-zero and 4 KiB aligned"));
    }
    let ram_hpa_end = regions
        .service_ram_hpa
        .checked_add(regions.service_ram_bytes)
        .ok_or_else(|| String::from("service RAM HPA range wraps u64"))?;
    if ram_hpa_end > MAX_PHYS_ADDR {
        return Err(String::from("service RAM HPA range exceeds 52-bit physical limit"));
    }
    if let Some((ref bar1_gpa, bar1_hpa)) = regions.gpu_bar1 {
        if bar1_gpa.start >= bar1_gpa.end
            || !bar1_gpa.start.is_multiple_of(PAGE_4K)
            || !bar1_gpa.end.is_multiple_of(PAGE_4K)
            || !bar1_hpa.is_multiple_of(PAGE_4K)
        {
            return Err(String::from("GPU BAR1 backing aperture is empty or misaligned"));
        }
        if bar1_gpa.start < regions.service_ram_bytes {
            return Err(String::from("GPU BAR1 guest aperture overlaps GPU-service RAM GPA"));
        }
        let bar1_len = bar1_gpa.end - bar1_gpa.start;
        let bar1_hpa_end = bar1_hpa
            .checked_add(bar1_len)
            .ok_or_else(|| String::from("GPU BAR1 HPA range wraps u64"))?;
        if bar1_hpa_end > MAX_PHYS_ADDR {
            return Err(String::from("GPU BAR1 HPA range exceeds 52-bit physical limit"));
        }
        if bar1_hpa < ram_hpa_end && regions.service_ram_hpa < bar1_hpa_end {
            return Err(String::from("GPU BAR1 host aperture overlaps GPU-service RAM HPA"));
        }
    }
    Ok(())
}

fn validate_pfn_iter_into(
    regions: &ServiceBackingRegions,
    app_guest_gpa: u64,
    expected_size: u64,
    cache_mode: BlobCacheMode,
    runs: impl ExactSizeIterator<Item = PfnRun>,
    spans: &mut Vec<NptSpan>,
    scratch: &mut Vec<(u64, u64)>,
) -> Result<(), String> {
    let run_count = runs.len();
    validate_backing_regions(regions)?;
    if expected_size == 0
        || !app_guest_gpa.is_multiple_of(PAGE_4K)
        || !expected_size.is_multiple_of(PAGE_4K)
    {
        return Err(String::from("invalid alignment or zero size for blob PFN translation"));
    }
    if app_guest_gpa
        .checked_add(expected_size)
        .is_none_or(|end| end > MAX_PHYS_ADDR)
    {
        return Err(String::from(
            "app guest blob range wraps or exceeds 52-bit physical limit",
        ));
    }
    if run_count == 0 || run_count > MAX_PFN_RUNS {
        return Err(format!("invalid PFN run count {run_count}"));
    }

    let memory_type = match cache_mode {
        BlobCacheMode::Cached => NptMemoryType::WriteBack,
        BlobCacheMode::Uncached => NptMemoryType::Uncached,
        BlobCacheMode::WriteCombining => NptMemoryType::WriteCombining,
    };

    spans.clear();
    if spans.capacity() < run_count {
        spans.reserve(run_count - spans.len());
    }
    let mut cur_app_gpa = app_guest_gpa;
    let mut total_bytes = 0u64;
    let mut prev_host_end = 0u64;
    let mut in_order_disjoint = true;

    for run in runs {
        if run.page_count == 0 {
            return Err(String::from("PFN run with zero page_count rejected"));
        }
        let svc_gpa = run
            .guest_pfn
            .checked_mul(PAGE_4K)
            .ok_or_else(|| String::from("PFN * 4096 overflows u64"))?;
        let run_bytes = run
            .page_count
            .checked_mul(PAGE_4K)
            .ok_or_else(|| String::from("PFN run page_count * 4096 overflows u64"))?;
        let svc_end = svc_gpa
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("GPU-service GPA run wraps u64"))?;

        let host_hpa = if svc_end <= regions.service_ram_bytes {
            regions
                .service_ram_hpa
                .checked_add(svc_gpa)
                .ok_or_else(|| String::from("service RAM HPA translation wraps u64"))?
        } else if let Some((ref bar1_gpa, bar1_hpa)) = regions.gpu_bar1
            && svc_gpa >= bar1_gpa.start
            && svc_end <= bar1_gpa.end
        {
            if cache_mode == BlobCacheMode::Cached {
                return Err(format!(
                    "BAR1 VRAM PFN run {svc_gpa:#x}..{svc_end:#x} cannot be mapped WriteBack"
                ));
            }
            bar1_hpa
                .checked_add(svc_gpa - bar1_gpa.start)
                .ok_or_else(|| String::from("GPU BAR1 HPA translation wraps u64"))?
        } else {
            return Err(format!(
                "PFN run service GPA {svc_gpa:#x}..{svc_end:#x} lies outside GPU-service RAM and BAR1"
            ));
        };

        let host_end = host_hpa
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("translated host HPA range wraps u64"))?;
        if host_end > MAX_PHYS_ADDR {
            return Err(format!(
                "translated host HPA {host_hpa:#x} + {run_bytes:#x} exceeds 52-bit limit"
            ));
        }

        if host_hpa < prev_host_end {
            in_order_disjoint = false;
        }
        prev_host_end = host_end;

        total_bytes = total_bytes
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("total PFN run bytes overflow u64"))?;
        if total_bytes > expected_size {
            return Err(format!(
                "PFN runs total {total_bytes:#x} exceeds expected blob size {expected_size:#x}"
            ));
        }

        if cur_app_gpa.is_multiple_of(PAGE_2M)
            && host_hpa.is_multiple_of(PAGE_2M)
            && run_bytes.is_multiple_of(PAGE_2M)
        {
            spans.push(NptSpan {
                guest_gpa: cur_app_gpa,
                host_hpa,
                page_size: NptPageSize::Page2M,
                page_count: run_bytes / PAGE_2M,
                memory_type,
                writable: true,
            });
        } else {
            spans.push(NptSpan {
                guest_gpa: cur_app_gpa,
                host_hpa,
                page_size: NptPageSize::Page4K,
                page_count: run.page_count,
                memory_type,
                writable: true,
            });
        }
        cur_app_gpa += run_bytes;
    }

    if total_bytes != expected_size {
        return Err(format!(
            "PFN runs covered {total_bytes:#x} bytes != expected {expected_size:#x}"
        ));
    }

    if !in_order_disjoint {
        scratch.clear();
        if scratch.capacity() < spans.len() {
            scratch.reserve(spans.len() - scratch.len());
        }
        for s in spans.iter() {
            scratch.push((s.host_hpa, s.host_hpa + s.byte_len()));
        }
        scratch.sort_unstable_by_key(|&(start, _)| start);
        for pair in scratch.windows(2) {
            let (s0, e0) = pair[0];
            let (s1, e1) = pair[1];
            if s1 < e0 {
                return Err(format!(
                    "PFN run aliases host physical pages {s1:#x}..{e1:#x} with {s0:#x}..{e0:#x}"
                ));
            }
        }
    }
    Ok(())
}

/// Translates untrusted GPU-service `MAP_BLOB` [`PfnRun`] entries into `spans_out`, reusing both
/// `spans_out` and `scratch` to avoid heap allocations in steady state.
pub fn validate_pfn_runs_into(
    regions: &ServiceBackingRegions,
    app_guest_gpa: u64,
    expected_size: u64,
    cache_mode: BlobCacheMode,
    runs: &[PfnRun],
    spans_out: &mut Vec<NptSpan>,
    scratch: &mut Vec<(u64, u64)>,
) -> Result<(), String> {
    validate_pfn_iter_into(
        regions,
        app_guest_gpa,
        expected_size,
        cache_mode,
        runs.iter().copied(),
        spans_out,
        scratch,
    )
}

/// Translates borrowed `MAP_BLOB` PFN chunks directly into `spans_out` without allocating an
/// intermediate `Vec<PfnRun>`.
pub fn validate_pfn_chunks_into(
    regions: &ServiceBackingRegions,
    app_guest_gpa: u64,
    expected_size: u64,
    resp: &MapBlobRespRef<'_>,
    spans_out: &mut Vec<NptSpan>,
    scratch: &mut Vec<(u64, u64)>,
) -> Result<(), String> {
    validate_pfn_iter_into(
        regions,
        app_guest_gpa,
        expected_size,
        resp.cache_mode,
        resp.run_chunks.iter().map(|chunk| PfnRun {
            guest_pfn: read_u64(chunk, 0),
            page_count: read_u64(chunk, 8),
        }),
        spans_out,
        scratch,
    )
}

/// Translates untrusted GPU-service `MAP_BLOB` [`PfnRun`] entries into validated app-guest
/// [`NptSpan`] entries confined strictly to `regions`.
///
/// Fails closed on empty runs, zero page counts, `u64` overflows, duplicate/overlapping host
/// physical pages within the blob, total byte mismatch against `expected_size`, or any single page
/// outside `service_ram` or `gpu_bar1`.
pub fn validate_pfn_runs_to_spans(
    regions: &ServiceBackingRegions,
    app_guest_gpa: u64,
    expected_size: u64,
    cache_mode: BlobCacheMode,
    runs: &[PfnRun],
) -> Result<Vec<NptSpan>, String> {
    let mut spans = Vec::new();
    let mut scratch = Vec::new();
    validate_pfn_runs_into(
        regions,
        app_guest_gpa,
        expected_size,
        cache_mode,
        runs,
        &mut spans,
        &mut scratch,
    )?;
    Ok(spans)
}

/// Validates borrowed `ALLOC_HOST_SLOT` PFN chunks against GPU-service RAM ONLY (`gpu_bar1 = None`)
/// without allocating intermediate `Vec<PfnRun>` or `Vec<NptSpan>`.
pub fn validate_host_slot_pfn_chunks(
    regions: &ServiceBackingRegions,
    expected_size: u64,
    resp: &AllocHostSlotRespRef<'_>,
) -> Result<Vec<Range<u64>>, String> {
    if expected_size == 0
        || expected_size > MAX_HOST_NVENC_SLOT_BYTES
        || !expected_size.is_multiple_of(PAGE_4K)
    {
        return Err(format!(
            "invalid host slot expected size {expected_size:#x}"
        ));
    }
    if resp.slot_generation == 0 {
        return Err(String::from("ALLOC_HOST_SLOT slot_generation must be non-zero"));
    }
    if resp.map.cache_mode != BlobCacheMode::Cached {
        return Err(String::from("host NVENC slot must use WriteBack cache mode"));
    }
    if resp.map.mapped_size != expected_size {
        return Err(format!(
            "host NVENC slot mapped_size {:#x} != expected {expected_size:#x}",
            resp.map.mapped_size
        ));
    }
    let ram_only = ServiceBackingRegions {
        service_ram_hpa: regions.service_ram_hpa,
        service_ram_bytes: regions.service_ram_bytes,
        gpu_bar1: None,
    };
    let mut ranges = Vec::with_capacity(resp.map.run_chunks.len());
    validate_host_slot_iter_into(
        &ram_only,
        expected_size,
        resp.map.run_chunks.len(),
        resp.map.run_chunks.iter().map(|chunk| PfnRun {
            guest_pfn: read_u64(chunk, 0),
            page_count: read_u64(chunk, 8),
        }),
        &mut ranges,
    )?;
    Ok(ranges)
}

fn validate_host_slot_iter_into(
    ram_only: &ServiceBackingRegions,
    expected_size: u64,
    run_count: usize,
    runs: impl Iterator<Item = PfnRun>,
    ranges_out: &mut Vec<Range<u64>>,
) -> Result<(), String> {
    validate_backing_regions(ram_only)?;
    if run_count == 0 || run_count > MAX_PFN_RUNS {
        return Err(format!("invalid PFN run count {run_count}"));
    }
    ranges_out.clear();
    if ranges_out.capacity() < run_count {
        ranges_out.reserve(run_count - ranges_out.len());
    }
    let mut total_bytes = 0u64;
    let mut prev_host_end = 0u64;
    let mut in_order_disjoint = true;
    for run in runs {
        if run.page_count == 0 {
            return Err(String::from("PFN run with zero page_count rejected"));
        }
        let svc_gpa = run
            .guest_pfn
            .checked_mul(PAGE_4K)
            .ok_or_else(|| String::from("PFN * 4096 overflows u64"))?;
        let run_bytes = run
            .page_count
            .checked_mul(PAGE_4K)
            .ok_or_else(|| String::from("PFN run page_count * 4096 overflows u64"))?;
        let svc_end = svc_gpa
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("GPU-service GPA run wraps u64"))?;
        if svc_end > ram_only.service_ram_bytes {
            return Err(format!(
                "PFN run service GPA {svc_gpa:#x}..{svc_end:#x} lies outside GPU-service RAM and BAR1"
            ));
        }
        let host_hpa = ram_only
            .service_ram_hpa
            .checked_add(svc_gpa)
            .ok_or_else(|| String::from("service RAM HPA translation wraps u64"))?;
        let host_end = host_hpa
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("translated host HPA range wraps u64"))?;
        if host_end > MAX_PHYS_ADDR {
            return Err(format!(
                "translated host HPA {host_hpa:#x} + {run_bytes:#x} exceeds 52-bit limit"
            ));
        }
        if host_hpa < prev_host_end {
            in_order_disjoint = false;
        }
        prev_host_end = host_end;
        total_bytes = total_bytes
            .checked_add(run_bytes)
            .ok_or_else(|| String::from("total PFN run bytes overflow u64"))?;
        if total_bytes > expected_size {
            return Err(format!(
                "PFN runs total {total_bytes:#x} exceeds expected blob size {expected_size:#x}"
            ));
        }
        ranges_out.push(host_hpa..host_end);
    }
    if total_bytes != expected_size {
        return Err(format!(
            "PFN runs covered {total_bytes:#x} bytes != expected {expected_size:#x}"
        ));
    }
    if !in_order_disjoint {
        let mut sorted: Vec<(u64, u64)> = Vec::with_capacity(ranges_out.len());
        for r in ranges_out.iter() {
            sorted.push((r.start, r.end));
        }
        sorted.sort_unstable_by_key(|&(start, _)| start);
        for pair in sorted.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(format!(
                    "PFN run aliases host physical pages {:#x}..{:#x} with {:#x}..{:#x}",
                    pair[1].0, pair[1].1, pair[0].0, pair[0].1
                ));
            }
        }
    }
    Ok(())
}

/// Validates untrusted `ALLOC_HOST_SLOT` PFN runs against GPU-service RAM ONLY (`gpu_bar1 = None`)
/// and exact `WriteBack` caching, returning logical-order host physical RAM ranges covering
/// `expected_size` bytes with zero aliasing.
pub fn validate_host_slot_pfn_runs(
    regions: &ServiceBackingRegions,
    expected_size: u64,
    resp: &AllocHostSlotResp,
) -> Result<Vec<Range<u64>>, String> {
    if expected_size == 0
        || expected_size > MAX_HOST_NVENC_SLOT_BYTES
        || !expected_size.is_multiple_of(PAGE_4K)
    {
        return Err(format!(
            "invalid host slot expected size {expected_size:#x}"
        ));
    }
    if resp.slot_generation == 0 {
        return Err(String::from("ALLOC_HOST_SLOT slot_generation must be non-zero"));
    }
    if resp.map.cache_mode != BlobCacheMode::Cached {
        return Err(String::from("host NVENC slot must use WriteBack cache mode"));
    }
    if resp.map.mapped_size != expected_size {
        return Err(format!(
            "host NVENC slot mapped_size {:#x} != expected {expected_size:#x}",
            resp.map.mapped_size
        ));
    }
    let ram_only = ServiceBackingRegions {
        service_ram_hpa: regions.service_ram_hpa,
        service_ram_bytes: regions.service_ram_bytes,
        gpu_bar1: None,
    };
    let mut ranges = Vec::with_capacity(resp.map.pfn_runs.len());
    validate_host_slot_iter_into(
        &ram_only,
        expected_size,
        resp.map.pfn_runs.len(),
        resp.map.pfn_runs.iter().copied(),
        &mut ranges,
    )?;
    Ok(ranges)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageGrantState {
    Active,
    PendingUnmapAck(RevocationId),
    Quarantined,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GrantedPageSpan {
    guest_start: u64,
    grant: ClientGrant,
    resource_id: u32,
    mapping_generation: u64,
    host_range: Range<u64>,
    state: PageGrantState,
}

/// Host-side granted physical page ledger enforcing per-allocation bounds, zero cross-client
/// physical page aliasing, and strict two-phase release only after NPT unmap + TLB flush ack.
///
/// Entries are strictly disjoint and keyed by `host_range.start` so overlap checks run in O(log n).
#[derive(Clone, Debug, Default)]
pub struct GrantedBlobPageTable {
    entries: BTreeMap<u64, GrantedPageSpan>,
}

impl GrantedBlobPageTable {
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Validates `runs` against `regions`, confines every translated host physical page strictly
    /// within `trusted_backing_bounds`, rejects any overlap with still-granted / pending-unmap /
    /// quarantined pages of ANY client, and records ownership under `(grant, resource_id,
    /// mapping_generation)`.
    #[expect(clippy::too_many_arguments)]
    pub fn grant_blob_spans(
        &mut self,
        regions: &ServiceBackingRegions,
        grant: ClientGrant,
        resource_id: u32,
        mapping_generation: u64,
        trusted_backing_bounds: Range<u64>,
        app_guest_gpa: u64,
        expected_size: u64,
        cache_mode: BlobCacheMode,
        runs: &[PfnRun],
    ) -> Result<Vec<NptSpan>, String> {
        if resource_id == 0 || mapping_generation == 0 {
            return Err(String::from(
                "blob page grant requires non-zero resource_id and mapping_generation",
            ));
        }
        if trusted_backing_bounds.start >= trusted_backing_bounds.end
            || !trusted_backing_bounds.start.is_multiple_of(PAGE_4K)
            || !trusted_backing_bounds.end.is_multiple_of(PAGE_4K)
            || trusted_backing_bounds.end > MAX_PHYS_ADDR
        {
            return Err(String::from("invalid trusted per-allocation backing range"));
        }
        let spans = validate_pfn_runs_to_spans(
            regions,
            app_guest_gpa,
            expected_size,
            cache_mode,
            runs,
        )?;
        if self.entries.len().saturating_add(spans.len()) > MAX_GRANTED_PAGE_SPANS {
            return Err(format!(
                "granted host page span table limit ({MAX_GRANTED_PAGE_SPANS}) reached"
            ));
        }
        for span in &spans {
            let host_end = span.host_hpa + span.byte_len();
            if span.host_hpa < trusted_backing_bounds.start
                || host_end > trusted_backing_bounds.end
            {
                return Err(format!(
                    "blob host range {:#x}..{host_end:#x} escapes trusted allocation bounds {:#x}..{:#x}",
                    span.host_hpa, trusted_backing_bounds.start, trusted_backing_bounds.end
                ));
            }
            if let Some((_, existing)) = self.entries.range(..host_end).next_back()
                && existing.host_range.end > span.host_hpa
            {
                return Err(format!(
                    "blob host range {:#x}..{host_end:#x} overlaps already-granted range {:#x}..{:#x}",
                    span.host_hpa, existing.host_range.start, existing.host_range.end
                ));
            }
        }
        for span in &spans {
            self.entries.insert(
                span.host_hpa,
                GrantedPageSpan {
                    guest_start: span.guest_gpa,
                    grant,
                    resource_id,
                    mapping_generation,
                    host_range: span.host_hpa..(span.host_hpa + span.byte_len()),
                    state: PageGrantState::Active,
                },
            );
        }
        Ok(spans)
    }

    /// Match both sides of one installed translation to its still-active pin.
    pub(crate) fn live_pin(&self, grant: ClientGrant, gpa: u64, hpa: u64, len: u64) -> Option<u64> {
        let (_, span) = self.entries.range(..=hpa).next_back()?;
        (span.state == PageGrantState::Active
            && span.grant == grant
            && len > 0
            && hpa.checked_add(len)? <= span.host_range.end
            && span.guest_start.checked_add(hpa - span.host_range.start)? == gpa)
            .then_some(span.mapping_generation)
    }

    /// Reserves validated host-RAM spans owned by a reserved host NVENC channel so neither a
    /// sibling host slot nor any Venus `MAP_BLOB` can alias these physical pages.
    pub fn reserve_host_spans(
        &mut self,
        grant: ClientGrant,
        slot_id: u32,
        slot_generation: u64,
        host_ranges: &[Range<u64>],
    ) -> Result<(), String> {
        let cgen = u32::try_from(grant.client_generation)
            .map_err(|_| String::from("host span grant client_generation overflows u32"))?;
        if cgen < HOST_CARD_GEN || slot_generation == 0 || host_ranges.is_empty() {
            return Err(String::from(
                "host span reservation requires reserved host generation, non-zero slot_generation, and non-empty ranges",
            ));
        }
        if self.entries.len().saturating_add(host_ranges.len()) > MAX_GRANTED_PAGE_SPANS {
            return Err(format!(
                "granted host page span table limit ({MAX_GRANTED_PAGE_SPANS}) reached"
            ));
        }
        let mut in_order_disjoint = true;
        let mut prev_end = 0u64;
        for range in host_ranges {
            if range.start >= range.end
                || !range.start.is_multiple_of(PAGE_4K)
                || !range.end.is_multiple_of(PAGE_4K)
                || range.end > MAX_PHYS_ADDR
            {
                return Err(format!(
                    "invalid host NVENC span {:#x}..{:#x}",
                    range.start, range.end
                ));
            }
            if let Some((_, existing)) = self.entries.range(..range.end).next_back()
                && existing.host_range.end > range.start
            {
                return Err(format!(
                    "host NVENC span {:#x}..{:#x} overlaps already-granted range {:#x}..{:#x}",
                    range.start, range.end, existing.host_range.start, existing.host_range.end
                ));
            }
            if range.start < prev_end {
                in_order_disjoint = false;
            }
            prev_end = range.end;
        }
        if !in_order_disjoint {
            let mut sorted: Vec<(u64, u64)> = Vec::with_capacity(host_ranges.len());
            for range in host_ranges {
                sorted.push((range.start, range.end));
            }
            sorted.sort_unstable_by_key(|&(start, _)| start);
            for pair in sorted.windows(2) {
                if pair[1].0 < pair[0].1 {
                    return Err(format!(
                        "host NVENC spans alias internally {:#x}..{:#x} and {:#x}..{:#x}",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    ));
                }
            }
        }
        let resource_id = slot_id.checked_add(1).ok_or_else(|| String::from("slot_id overflow"))?;
        for range in host_ranges {
            self.entries.insert(
                range.start,
                GrantedPageSpan {
                    guest_start: 0,
                    grant,
                    resource_id,
                    mapping_generation: slot_generation,
                    host_range: range.clone(),
                    state: PageGrantState::Active,
                },
            );
        }
        Ok(())
    }

    /// Releases reserved host-RAM spans for one host NVENC slot after `FREE_HOST_SLOT` succeeds.
    pub fn release_host_spans(
        &mut self,
        grant: ClientGrant,
        slot_id: u32,
        slot_generation: u64,
    ) -> usize {
        let Some(resource_id) = slot_id.checked_add(1) else {
            return 0;
        };
        let before = self.entries.len();
        self.entries.retain(|_, e| {
            !(e.grant == grant
                && e.resource_id == resource_id
                && e.mapping_generation == slot_generation)
        });
        before - self.entries.len()
    }

    /// Releases every reserved host NVENC span on GPU-service VM loss before memory reclamation.
    pub fn release_all_host_spans(&mut self) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, e| e.grant.client_generation < HOST_CARD_GEN as u64);
        before - self.entries.len()
    }

    pub fn host_span_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.grant.client_generation >= HOST_CARD_GEN as u64)
            .count()
    }

    /// Marks all active host ranges of `(grant, resource_id, mapping_generation)` as pending
    /// hypervisor NPT unmap + TLB flush acknowledgement. Pages remain blocked from re-granting
    /// until [`Self::confirm_unmap_ack`] runs.
    pub fn begin_unmap(
        &mut self,
        grant: ClientGrant,
        resource_id: u32,
        mapping_generation: u64,
        revocation_id: RevocationId,
    ) -> usize {
        let mut transitioned = 0usize;
        for entry in self.entries.values_mut() {
            if entry.state == PageGrantState::Active
                && entry.grant == grant
                && entry.resource_id == resource_id
                && entry.mapping_generation == mapping_generation
            {
                entry.state = PageGrantState::PendingUnmapAck(revocation_id);
                transitioned += 1;
            }
        }
        transitioned
    }

    /// Marks every active host range owned by `grant` as pending unmap acknowledgement.
    pub fn begin_revoke_grant(&mut self, grant: ClientGrant, revocation_id: RevocationId) -> usize {
        let mut transitioned = 0usize;
        for entry in self.entries.values_mut() {
            if entry.state == PageGrantState::Active && entry.grant == grant {
                entry.state = PageGrantState::PendingUnmapAck(revocation_id);
                transitioned += 1;
            }
        }
        transitioned
    }

    /// Releases host ranges bound to `revocation_id` ONLY after NPT unmap + TLB flush is confirmed.
    pub fn confirm_unmap_ack(&mut self, revocation_id: RevocationId) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, e| e.state != PageGrantState::PendingUnmapAck(revocation_id));
        before - self.entries.len()
    }

    /// Permanently quarantines host ranges whose unmap/TLB flush or worker reap could not be
    /// confirmed, blocking reuse by any client forever.
    pub fn quarantine_unmap(&mut self, revocation_id: RevocationId) -> usize {
        let mut quarantined = 0usize;
        for entry in self.entries.values_mut() {
            if entry.state == PageGrantState::PendingUnmapAck(revocation_id) {
                entry.state = PageGrantState::Quarantined;
                quarantined += 1;
            }
        }
        quarantined
    }

    pub fn active_span_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.state == PageGrantState::Active)
            .count()
    }

    pub fn pending_unmap_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.state, PageGrantState::PendingUnmapAck(_)))
            .count()
    }

    pub fn quarantined_span_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.state == PageGrantState::Quarantined)
            .count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContextSlot {
    grant: ClientGrant,
    ctx_id: u32,
    ctx_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueWatermark {
    grant: ClientGrant,
    ctx_id: u32,
    ctx_generation: u64,
    ring_idx: u32,
    last_submitted_fence: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InflightFence {
    grant: ClientGrant,
    ctx_id: u32,
    ctx_generation: u64,
    ring_idx: u32,
    guest_fence_id: u64,
    service_fence_id: u64,
    resource_id: u32,
    mapping_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompletedFence {
    ctx_id: u32,
    ctx_generation: u64,
    ring_idx: u32,
    guest_fence_id: u64,
    resource_id: u32,
    mapping_generation: u64,
}

#[derive(Clone, Debug)]
struct ClientCompletedQueue {
    grant: ClientGrant,
    entries: VecDeque<CompletedFence>,
}

/// Per-queue submission ledger binding each exact `(grant, ctx_id, ctx_generation, ring_idx,
/// guest_fence_id)` to a globally unique monotonic `service_fence_id` and the exact
/// `(resource_id, mapping_generation)` active at submit time.
///
/// Security invariants:
/// - Retains exact retired fence identities (so retiring fence 6 for resource B never authorizes
///   presenting resource B at fence 5 submitted for resource A).
/// - Allocates a unique monotonic `service_fence_id` per submission so destroying a context after
///   guest fence 10, recreating the same `ctx_id`, and reusing guest fence 1 or 10 cannot be
///   retired by a delayed wire completion for the old context's `service_fence_id`.
/// - Rejects unknown/future completions that do not match an active in-flight `service_fence_id`
///   on the current context generation (retiring nothing).
/// - Validates queue and in-flight capacity before creating any context entry so rejected
///   submissions cannot grow `contexts`.
#[derive(Clone, Debug, Default)]
pub struct FenceSubmissionLedger {
    next_ctx_generation: u64,
    next_service_fence_id: u64,
    contexts: Vec<ContextSlot>,
    watermarks: Vec<QueueWatermark>,
    inflight: Vec<InflightFence>,
    completed: Vec<ClientCompletedQueue>,
}

impl FenceSubmissionLedger {
    pub const fn new() -> Self {
        Self {
            next_ctx_generation: 1,
            next_service_fence_id: 1,
            contexts: Vec::new(),
            watermarks: Vec::new(),
            inflight: Vec::new(),
            completed: Vec::new(),
        }
    }

    fn active_ctx_generation(&self, grant: ClientGrant, ctx_id: u32) -> Option<u64> {
        self.contexts
            .iter()
            .find(|c| c.grant == grant && c.ctx_id == ctx_id)
            .map(|c| c.ctx_generation)
    }

    /// Records a newly submitted guest fence bound to `(grant, ctx_id, ring_idx, resource_id,
    /// mapping_generation)` and returns the unique monotonic `service_fence_id` to send to the
    /// GPU-service renderer in `OP_CREATE_FENCE`.
    pub fn record_submit(
        &mut self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        guest_fence_id: u64,
        resource_id: u32,
        mapping_generation: u64,
    ) -> Result<u64, String> {
        if guest_fence_id == 0 || resource_id == 0 || mapping_generation == 0 {
            return Err(String::from(
                "fence_id, resource_id, and mapping_generation must be non-zero",
            ));
        }
        let client_count = self.inflight.iter().filter(|f| f.grant == grant).count();
        if client_count >= MAX_INFLIGHT_FENCES_PER_CLIENT {
            return Err(format!(
                "client in-flight fence limit ({MAX_INFLIGHT_FENCES_PER_CLIENT}) reached"
            ));
        }

        // Check existing queue monotonicity or queue capacity BEFORE allocating any context slot
        // so rejected new ctx_id submissions leave `contexts` unchanged.
        let existing_ctx_gen = self.active_ctx_generation(grant, ctx_id);
        let mut queue_count = 0usize;
        let mut existing_wm_idx = None;
        for (idx, w) in self.watermarks.iter().enumerate() {
            if w.grant == grant {
                queue_count += 1;
                if existing_ctx_gen == Some(w.ctx_generation)
                    && w.ctx_id == ctx_id
                    && w.ring_idx == ring_idx
                {
                    existing_wm_idx = Some(idx);
                }
            }
        }
        if let Some(idx) = existing_wm_idx {
            let last = self.watermarks[idx].last_submitted_fence;
            if guest_fence_id <= last {
                return Err(format!(
                    "non-monotonic fence {guest_fence_id} <= {last} on ctx={ctx_id} ring={ring_idx}"
                ));
            }
        } else if queue_count >= MAX_QUEUES_PER_CLIENT {
            return Err(format!(
                "client fence queue limit ({MAX_QUEUES_PER_CLIENT}) reached"
            ));
        }

        let service_fence_id = self.next_service_fence_id.max(1);
        let next_svc = service_fence_id
            .checked_add(1)
            .ok_or_else(|| String::from("service fence ID space exhausted"))?;
        let ctx_generation = match existing_ctx_gen {
            Some(cg) => cg,
            None => {
                let cg = self.next_ctx_generation.max(1);
                self.next_ctx_generation = cg
                    .checked_add(1)
                    .ok_or_else(|| String::from("context generation space exhausted"))?;
                self.contexts.push(ContextSlot {
                    grant,
                    ctx_id,
                    ctx_generation: cg,
                });
                cg
            }
        };
        self.next_service_fence_id = next_svc;

        if let Some(idx) = existing_wm_idx {
            self.watermarks[idx].last_submitted_fence = guest_fence_id;
        } else {
            self.watermarks.push(QueueWatermark {
                grant,
                ctx_id,
                ctx_generation,
                ring_idx,
                last_submitted_fence: guest_fence_id,
            });
        }

        self.inflight.push(InflightFence {
            grant,
            ctx_id,
            ctx_generation,
            ring_idx,
            guest_fence_id,
            service_fence_id,
            resource_id,
            mapping_generation,
        });
        Ok(service_fence_id)
    }

    /// A rejected submission cannot retire earlier work on the same queue.
    pub fn cancel_submit(&mut self, grant: ClientGrant, service_fence_id: u64) {
        self.inflight.retain(|f| f.grant != grant || f.service_fence_id != service_fence_id);
    }

    /// Retires in-flight fences on the currently active `(grant, ctx_id, ring_idx)` with
    /// `service_fence_id <= completed_service_fence_id` ONLY when `completed_service_fence_id`
    /// exactly matches a live in-flight submission on that queue and active context generation.
    ///
    /// Unknown/future fence IDs and delayed completions from destroyed contexts (even if the new
    /// context reused the exact same `ctx_id` and `guest_fence_id`) retire `0` items.
    pub fn retire_fence(
        &mut self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        completed_service_fence_id: u64,
    ) -> usize {
        let Some(ctx_generation) = self.active_ctx_generation(grant, ctx_id) else {
            return 0;
        };
        let exact_submitted = self.inflight.iter().any(|f| {
            f.grant == grant
                && f.ctx_id == ctx_id
                && f.ctx_generation == ctx_generation
                && f.ring_idx == ring_idx
                && f.service_fence_id == completed_service_fence_id
        });
        if !exact_submitted {
            return 0;
        }

        let mut retired = 0usize;
        let mut q_idx = self.completed.iter().position(|q| q.grant == grant);
        let mut write = 0usize;
        for read in 0..self.inflight.len() {
            let item = self.inflight[read];
            if item.grant == grant
                && item.ctx_id == ctx_id
                && item.ctx_generation == ctx_generation
                && item.ring_idx == ring_idx
                && item.service_fence_id <= completed_service_fence_id
            {
                retired += 1;
                let entry = CompletedFence {
                    ctx_id: item.ctx_id,
                    ctx_generation: item.ctx_generation,
                    ring_idx: item.ring_idx,
                    guest_fence_id: item.guest_fence_id,
                    resource_id: item.resource_id,
                    mapping_generation: item.mapping_generation,
                };
                if let Some(qi) = q_idx {
                    let q = &mut self.completed[qi];
                    if q.entries.len() >= MAX_COMPLETED_FENCES_PER_CLIENT {
                        q.entries.pop_front();
                    }
                    q.entries.push_back(entry);
                } else {
                    let mut entries = VecDeque::with_capacity(MAX_COMPLETED_FENCES_PER_CLIENT);
                    entries.push_back(entry);
                    q_idx = Some(self.completed.len());
                    self.completed.push(ClientCompletedQueue {
                        grant: item.grant,
                        entries,
                    });
                }
            } else {
                self.inflight[write] = item;
                write += 1;
            }
        }
        self.inflight.truncate(write);
        retired
    }

    /// Verifies that the exact submitted identity `(grant, ctx_id, active_ctx_generation,
    /// ring_idx, guest_fence_id)` retired for the exact `(resource_id, current_mapping_generation)`.
    pub fn authorize_present(
        &self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        resource_id: u32,
        current_mapping_generation: u64,
        guest_fence_id: u64,
    ) -> Result<(), String> {
        if guest_fence_id == 0 || resource_id == 0 || current_mapping_generation == 0 {
            return Err(String::from(
                "present requires non-zero fence_id, resource_id, and mapping_generation",
            ));
        }
        let Some(ctx_generation) = self.active_ctx_generation(grant, ctx_id) else {
            return Err(format!("context {ctx_id} is not active"));
        };
        let matched = self
            .completed
            .iter()
            .find(|q| q.grant == grant)
            .is_some_and(|q| {
                q.entries.iter().rev().any(|c| {
                    c.ctx_id == ctx_id
                        && c.ctx_generation == ctx_generation
                        && c.ring_idx == ring_idx
                        && c.resource_id == resource_id
                        && c.mapping_generation == current_mapping_generation
                        && c.guest_fence_id == guest_fence_id
                })
            });
        if matched {
            Ok(())
        } else {
            Err(format!(
                "exact fence {guest_fence_id} not completed on ctx={ctx_id} ring={ring_idx} for resource {resource_id} mapping_generation {current_mapping_generation}"
            ))
        }
    }

    /// Discards all in-flight and completed authorizations for a retired
    /// `(grant, resource_id, mapping_generation)` while preserving queue monotonicity watermarks.
    pub fn invalidate_mapping(
        &mut self,
        grant: ClientGrant,
        resource_id: u32,
        mapping_generation: u64,
    ) {
        self.inflight.retain(|f| {
            !(f.grant == grant
                && f.resource_id == resource_id
                && f.mapping_generation == mapping_generation)
        });
        if let Some(q) = self.completed.iter_mut().find(|q| q.grant == grant) {
            q.entries
                .retain(|c| !(c.resource_id == resource_id && c.mapping_generation == mapping_generation));
        }
    }

    /// Destroys `(grant, ctx_id)`, purging its queues, in-flight fences, and completed identities;
    /// any subsequent reuse of `ctx_id` gets a fresh monotonic `ctx_generation` and disjoint
    /// `service_fence_id` values.
    pub fn destroy_context(&mut self, grant: ClientGrant, ctx_id: u32) {
        self.contexts
            .retain(|c| !(c.grant == grant && c.ctx_id == ctx_id));
        self.watermarks
            .retain(|w| !(w.grant == grant && w.ctx_id == ctx_id));
        self.inflight
            .retain(|f| !(f.grant == grant && f.ctx_id == ctx_id));
        if let Some(q) = self.completed.iter_mut().find(|q| q.grant == grant) {
            q.entries.retain(|c| c.ctx_id != ctx_id);
        }
    }

    /// Removes every context, queue watermark, in-flight fence, and completed identity for a
    /// closed or crashed client grant.
    pub fn revoke_grant(&mut self, grant: ClientGrant) {
        self.contexts.retain(|c| c.grant != grant);
        self.watermarks.retain(|w| w.grant != grant);
        self.inflight.retain(|f| f.grant != grant);
        self.completed.retain(|q| q.grant != grant);
    }

    pub fn inflight_count(&self, grant: ClientGrant) -> usize {
        self.inflight.iter().filter(|f| f.grant == grant).count()
    }

    pub fn active_context_count(&self, grant: ClientGrant) -> usize {
        self.contexts.iter().filter(|c| c.grant == grant).count()
    }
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
