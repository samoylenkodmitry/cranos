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

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::gpu_service::{BlobCacheMode, ClientGrant};
use crate::npt_plan::{MAX_PHYS_ADDR, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};

/// Wire magic `"CGPU"` (`0x4347_5055`).
pub const WIRE_MAGIC: u32 = 0x4347_5055;
/// Wire protocol version.
pub const WIRE_VERSION: u16 = 1;
/// Exact encoded byte length of [`FrameHeader`] (matches `struct cranos_gpu_msg_hdr`).
pub const HEADER_BYTES: usize = 32;
/// Maximum payload bytes permitted in one frame (`256 KiB`).
pub const MAX_PAYLOAD: usize = 256 * 1024;
/// Maximum UTF-8 context name length permitted in `CTX_CREATE`.
pub const MAX_CTX_NAME_BYTES: usize = 256;
/// Maximum PFN runs accepted in one `MAP_BLOB` response.
pub const MAX_PFN_RUNS: usize = 1024;
/// Maximum simultaneous in-flight fence submissions tracked per client grant.
pub const MAX_INFLIGHT_FENCES_PER_CLIENT: usize = 256;
/// Maximum distinct `(ctx_id, ring_idx)` fence queues tracked per client grant.
pub const MAX_QUEUES_PER_CLIENT: usize = 128;
/// Maximum retained completed `(ctx_id, ring_idx, resource_id, mapping_generation)` bindings
/// per client grant (oldest entry for that client is evicted when exceeded).
pub const MAX_COMPLETED_BINDINGS_PER_CLIENT: usize = 512;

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
    pub fn encode(self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        out[0..4].copy_from_slice(&WIRE_MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&(self.opcode as u16).to_le_bytes());
        out[8..12].copy_from_slice(&self.status_or_flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.client_generation.to_le_bytes());
        out[20..24].copy_from_slice(&0u32.to_le_bytes());
        out[24..32].copy_from_slice(&self.seq.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES {
            return Err(format!(
                "truncated frame header ({} < {HEADER_BYTES})",
                bytes.len()
            ));
        }
        let magic = read_u32(bytes, 0);
        if magic != WIRE_MAGIC {
            return Err(format!("invalid GPU wire magic {magic:#010x}"));
        }
        let version = read_u16(bytes, 4);
        if version != WIRE_VERSION {
            return Err(format!("unsupported GPU wire version {version}"));
        }
        let raw_op = read_u16(bytes, 6);
        let opcode = Opcode::from_u16(raw_op)
            .ok_or_else(|| format!("unknown GPU wire opcode {raw_op}"))?;
        let status_or_flags = read_u32(bytes, 8);
        let payload_len = read_u32(bytes, 12);
        if (payload_len as usize) > MAX_PAYLOAD {
            return Err(format!(
                "GPU wire payload {payload_len} exceeds limit {MAX_PAYLOAD}"
            ));
        }
        let client_generation = read_u32(bytes, 16);
        let reserved = read_u32(bytes, 20);
        if reserved != 0 {
            return Err(format!("non-zero GPU wire header reserved field {reserved:#x}"));
        }
        let seq = read_u64(bytes, 24);
        Ok(Self {
            opcode,
            status_or_flags,
            payload_len,
            client_generation,
            seq,
        })
    }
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
        if payload.len() > MAX_PAYLOAD {
            return Err(format!(
                "request payload {} exceeds limit {MAX_PAYLOAD}",
                payload.len()
            ));
        }
        Ok(Self {
            header: FrameHeader {
                opcode,
                status_or_flags: 0,
                payload_len: payload.len() as u32,
                client_generation,
                seq,
            },
            payload,
        })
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

    pub fn client_open(client_generation: u32, seq: u64) -> Result<Self, String> {
        if client_generation == 0 {
            return Err(String::from("client_generation must be non-zero"));
        }
        Self::new_request(Opcode::ClientOpen, client_generation, seq, Vec::new())
    }

    pub fn client_close(client_generation: u32, seq: u64) -> Result<Self, String> {
        if client_generation == 0 {
            return Err(String::from("client_generation must be non-zero"));
        }
        Self::new_request(Opcode::ClientClose, client_generation, seq, Vec::new())
    }

    pub fn get_capset(
        client_generation: u32,
        seq: u64,
        capset_id: u32,
        capset_version: u32,
    ) -> Result<Self, String> {
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&capset_id.to_le_bytes());
        payload.extend_from_slice(&capset_version.to_le_bytes());
        Self::new_request(Opcode::GetCapset, client_generation, seq, payload)
    }

    pub fn ctx_create(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        ctx_flags: u32,
        name: &str,
    ) -> Result<Self, String> {
        if name.len() > MAX_CTX_NAME_BYTES {
            return Err(format!(
                "context name length {} exceeds limit {MAX_CTX_NAME_BYTES}",
                name.len()
            ));
        }
        let mut payload = Vec::with_capacity(16 + name.len());
        payload.extend_from_slice(&ctx_id.to_le_bytes());
        payload.extend_from_slice(&ctx_flags.to_le_bytes());
        payload.extend_from_slice(&(name.len() as u32).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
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

    pub fn submit_cmd(
        client_generation: u32,
        seq: u64,
        ctx_id: u32,
        cmd_bytes: &[u8],
    ) -> Result<Self, String> {
        if cmd_bytes.is_empty() || !cmd_bytes.len().is_multiple_of(4) {
            return Err(format!(
                "Venus command stream length {} must be non-empty and 4-byte aligned",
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
        let mut payload = Vec::with_capacity(8 + cmd_bytes.len());
        payload.extend_from_slice(&ctx_id.to_le_bytes());
        payload.extend_from_slice(&ndw.to_le_bytes());
        payload.extend_from_slice(cmd_bytes);
        Self::new_request(Opcode::SubmitCmd, client_generation, seq, payload)
    }

    pub fn create_blob(
        client_generation: u32,
        seq: u64,
        req: CreateBlobReq,
    ) -> Result<Self, String> {
        if req.size == 0 || !req.size.is_multiple_of(PAGE_4K) {
            return Err(format!(
                "blob size {:#x} must be non-zero and 4 KiB aligned",
                req.size
            ));
        }
        let mut payload = Vec::with_capacity(32);
        payload.extend_from_slice(&req.res_handle.to_le_bytes());
        payload.extend_from_slice(&req.ctx_id.to_le_bytes());
        payload.extend_from_slice(&req.blob_mem.to_le_bytes());
        payload.extend_from_slice(&req.blob_flags.to_le_bytes());
        payload.extend_from_slice(&req.blob_id.to_le_bytes());
        payload.extend_from_slice(&req.size.to_le_bytes());
        Self::new_request(Opcode::CreateBlob, client_generation, seq, payload)
    }

    pub fn map_blob(client_generation: u32, seq: u64, res_handle: u32) -> Result<Self, String> {
        Self::new_request(
            Opcode::MapBlob,
            client_generation,
            seq,
            res_handle.to_le_bytes().to_vec(),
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
        let mut payload = Vec::with_capacity(24);
        payload.extend_from_slice(&ctx_id.to_le_bytes());
        payload.extend_from_slice(&flags.to_le_bytes());
        payload.extend_from_slice(&ring_idx.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&fence_id.to_le_bytes());
        Self::new_request(Opcode::CreateFence, client_generation, seq, payload)
    }

    pub fn poll_fences(client_generation: u32, seq: u64) -> Result<Self, String> {
        Self::new_request(Opcode::PollFences, client_generation, seq, Vec::new())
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

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self.payload.len() != self.header.payload_len as usize
            || self.payload.len() > MAX_PAYLOAD
        {
            return Err(String::from("frame header payload_len mismatch"));
        }
        let mut out = Vec::with_capacity(HEADER_BYTES + self.payload.len());
        out.extend_from_slice(&self.header.encode());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }
}

/// Incremental bounded byte-stream decoder for `virtio-console` / socket streams.
#[derive(Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Appends incoming stream bytes (rejecting overflow past 2x max frame capacity).
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<(), String> {
        let cap = (HEADER_BYTES + MAX_PAYLOAD) * 2;
        if self.buf.len().saturating_add(chunk.len()) > cap {
            self.buf.clear();
            return Err(String::from("GPU wire stream buffer overflow"));
        }
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    /// Decodes the next complete frame if buffered, returning `Ok(None)` when more bytes are needed.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, String> {
        if self.buf.len() < HEADER_BYTES {
            return Ok(None);
        }
        let header = match FrameHeader::decode(&self.buf[..HEADER_BYTES]) {
            Ok(h) => h,
            Err(err) => {
                self.buf.clear();
                return Err(err);
            }
        };
        let total = HEADER_BYTES + header.payload_len as usize;
        if self.buf.len() < total {
            return Ok(None);
        }
        let payload = self.buf[HEADER_BYTES..total].to_vec();
        self.buf.drain(..total);
        Ok(Some(Frame { header, payload }))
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

/// Decoded `OP_MAP_BLOB` response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapBlobResp {
    pub mapped_size: u64,
    pub cache_mode: BlobCacheMode,
    pub pfn_runs: Vec<PfnRun>,
}

impl MapBlobResp {
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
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
        let mut pfn_runs = Vec::with_capacity(count);
        for chunk in payload[16..].as_chunks::<16>().0 {
            pfn_runs.push(PfnRun {
                guest_pfn: read_u64(chunk, 0),
                page_count: read_u64(chunk, 8),
            });
        }
        Ok(Self {
            mapped_size,
            cache_mode,
            pfn_runs,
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
    pub fn decode_list(payload: &[u8]) -> Result<Vec<Self>, String> {
        let (chunks, rem) = payload.as_chunks::<16>();
        if !rem.is_empty() {
            return Err(format!(
                "fence event list length {} not multiple of 16",
                payload.len()
            ));
        }
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            out.push(Self {
                ctx_id: read_u32(chunk, 0),
                ring_idx: read_u32(chunk, 4),
                fence_id: read_u64(chunk, 8),
            });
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
    if runs.is_empty() || runs.len() > MAX_PFN_RUNS {
        return Err(format!("invalid PFN run count {}", runs.len()));
    }

    let memory_type = match cache_mode {
        BlobCacheMode::Cached => NptMemoryType::WriteBack,
        BlobCacheMode::Uncached => NptMemoryType::Uncached,
        BlobCacheMode::WriteCombining => NptMemoryType::WriteCombining,
    };

    let mut spans: Vec<NptSpan> = Vec::with_capacity(runs.len());
    let mut cur_app_gpa = app_guest_gpa;
    let mut total_bytes = 0u64;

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

        // Reject duplicate/overlapping host physical backing pages within one blob.
        for prev in &spans {
            let prev_end = prev.host_hpa + prev.byte_len();
            if host_hpa < prev_end && prev.host_hpa < host_end {
                return Err(format!(
                    "PFN run aliases host physical pages {host_hpa:#x}..{host_end:#x} with {:#x}..{prev_end:#x}",
                    prev.host_hpa
                ));
            }
        }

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
    Ok(spans)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueWatermark {
    grant: ClientGrant,
    ctx_id: u32,
    ring_idx: u32,
    last_submitted_fence: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InflightFence {
    grant: ClientGrant,
    ctx_id: u32,
    ring_idx: u32,
    fence_id: u64,
    resource_id: u32,
    mapping_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompletedBinding {
    grant: ClientGrant,
    ctx_id: u32,
    ring_idx: u32,
    resource_id: u32,
    mapping_generation: u64,
    highest_fence_id: u64,
}

/// Per-queue submission ledger binding `(grant, ctx_id, ring_idx, fence_id)` to the exact
/// `(resource_id, mapping_generation)` active at submit time.
///
/// Prevents a late fence completion for an earlier resource or replaced blob mapping — or a higher
/// fence ID retiring on a different ring/context — from ever authorizing a presentation of a
/// replacement mapping.
#[derive(Clone, Debug, Default)]
pub struct FenceSubmissionLedger {
    watermarks: Vec<QueueWatermark>,
    inflight: Vec<InflightFence>,
    completed: Vec<CompletedBinding>,
}

impl FenceSubmissionLedger {
    pub const fn new() -> Self {
        Self {
            watermarks: Vec::new(),
            inflight: Vec::new(),
            completed: Vec::new(),
        }
    }

    /// Records a newly submitted fence bound to `(grant, ctx_id, ring_idx, resource_id,
    /// mapping_generation)`.
    pub fn record_submit(
        &mut self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        fence_id: u64,
        resource_id: u32,
        mapping_generation: u64,
    ) -> Result<(), String> {
        if fence_id == 0 || resource_id == 0 || mapping_generation == 0 {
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

        if let Some(wm) = self
            .watermarks
            .iter_mut()
            .find(|w| w.grant == grant && w.ctx_id == ctx_id && w.ring_idx == ring_idx)
        {
            if fence_id <= wm.last_submitted_fence {
                return Err(format!(
                    "non-monotonic fence {fence_id} <= {} on ctx={ctx_id} ring={ring_idx}",
                    wm.last_submitted_fence
                ));
            }
            wm.last_submitted_fence = fence_id;
        } else {
            let queue_count = self.watermarks.iter().filter(|w| w.grant == grant).count();
            if queue_count >= MAX_QUEUES_PER_CLIENT {
                return Err(format!(
                    "client fence queue limit ({MAX_QUEUES_PER_CLIENT}) reached"
                ));
            }
            self.watermarks.push(QueueWatermark {
                grant,
                ctx_id,
                ring_idx,
                last_submitted_fence: fence_id,
            });
        }

        self.inflight.push(InflightFence {
            grant,
            ctx_id,
            ring_idx,
            fence_id,
            resource_id,
            mapping_generation,
        });
        Ok(())
    }

    /// Retires all in-flight fences on `(grant, ctx_id, ring_idx)` with `fence_id <=
    /// completed_fence_id`. Returns the number of newly retired submissions.
    pub fn retire_fence(
        &mut self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        completed_fence_id: u64,
    ) -> usize {
        let mut retired = 0usize;
        let mut remaining = Vec::with_capacity(self.inflight.len());
        for item in self.inflight.drain(..) {
            if item.grant == grant
                && item.ctx_id == ctx_id
                && item.ring_idx == ring_idx
                && item.fence_id <= completed_fence_id
            {
                retired += 1;
                if let Some(slot) = self.completed.iter_mut().find(|c| {
                    c.grant == item.grant
                        && c.ctx_id == item.ctx_id
                        && c.ring_idx == item.ring_idx
                        && c.resource_id == item.resource_id
                        && c.mapping_generation == item.mapping_generation
                }) {
                    slot.highest_fence_id = slot.highest_fence_id.max(item.fence_id);
                } else {
                    let client_completed =
                        self.completed.iter().filter(|c| c.grant == item.grant).count();
                    if client_completed >= MAX_COMPLETED_BINDINGS_PER_CLIENT
                        && let Some(oldest) =
                            self.completed.iter().position(|c| c.grant == item.grant)
                    {
                        self.completed.remove(oldest);
                    }
                    self.completed.push(CompletedBinding {
                        grant: item.grant,
                        ctx_id: item.ctx_id,
                        ring_idx: item.ring_idx,
                        resource_id: item.resource_id,
                        mapping_generation: item.mapping_generation,
                        highest_fence_id: item.fence_id,
                    });
                }
            } else {
                remaining.push(item);
            }
        }
        self.inflight = remaining;
        retired
    }

    /// Verifies that `fence_id` retired on `(grant, ctx_id, ring_idx)` for the EXACT
    /// `(resource_id, current_mapping_generation)`.
    pub fn authorize_present(
        &self,
        grant: ClientGrant,
        ctx_id: u32,
        ring_idx: u32,
        resource_id: u32,
        current_mapping_generation: u64,
        fence_id: u64,
    ) -> Result<(), String> {
        if fence_id == 0 || resource_id == 0 || current_mapping_generation == 0 {
            return Err(String::from(
                "present requires non-zero fence_id, resource_id, and mapping_generation",
            ));
        }
        let matched = self.completed.iter().any(|c| {
            c.grant == grant
                && c.ctx_id == ctx_id
                && c.ring_idx == ring_idx
                && c.resource_id == resource_id
                && c.mapping_generation == current_mapping_generation
                && c.highest_fence_id >= fence_id
        });
        if matched {
            Ok(())
        } else {
            Err(format!(
                "fence {fence_id} not completed on ctx={ctx_id} ring={ring_idx} for resource {resource_id} mapping_generation {current_mapping_generation}"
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
        self.completed.retain(|c| {
            !(c.grant == grant
                && c.resource_id == resource_id
                && c.mapping_generation == mapping_generation)
        });
    }

    /// Purges all queues, in-flight fences, and completed bindings for a destroyed Venus context.
    pub fn destroy_context(&mut self, grant: ClientGrant, ctx_id: u32) {
        self.watermarks
            .retain(|w| !(w.grant == grant && w.ctx_id == ctx_id));
        self.inflight
            .retain(|f| !(f.grant == grant && f.ctx_id == ctx_id));
        self.completed
            .retain(|c| !(c.grant == grant && c.ctx_id == ctx_id));
    }

    /// Removes every queue watermark, in-flight fence, and completed binding for a closed or
    /// crashed client grant.
    pub fn revoke_grant(&mut self, grant: ClientGrant) {
        self.watermarks.retain(|w| w.grant != grant);
        self.inflight.retain(|f| f.grant != grant);
        self.completed.retain(|c| c.grant != grant);
    }

    pub fn inflight_count(&self, grant: ClientGrant) -> usize {
        self.inflight.iter().filter(|f| f.grant == grant).count()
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
