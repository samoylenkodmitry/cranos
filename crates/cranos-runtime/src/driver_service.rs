//! Persistent Ring-3 driver service IPC mailbox and bounded restart/backoff policy
//! (Track F Stage 4h, extends #2 and #173).
//!
//! Pure `no_std + alloc` state machines shared by the kernel driver service supervisor and host
//! integration tests:
//! - [`ServiceChannel`]: bounded kernel <-> Ring-3 request/reply mailbox enforcing peek-before-commit
//!   delivery (so `EFAULT` / `ENOSPC` never drops a queued request), strict `in_flight` `req_id`
//!   verification (forged or stale replies return `EINVAL`), explicit request cancellation, and
//!   unconditional `abort_all` on termination.
//! - [`ServiceRestartPolicy`]: deterministic restart/backoff supervisor enforcing
//!   [`MAX_SERVICE_RESTARTS`] crash-loop caps, permanent fail-closed [`ServiceRunState::Quarantined`]
//!   on hardware/IOMMU quarantine, and zero automatic restarts after explicit stop.

#![forbid(unsafe_code)]

use alloc::{collections::VecDeque, string::String, vec::Vec};

use crate::notices::push_u64_dec;
use crate::worker::EINVAL;

const HEX_DECODE_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    t
};

/// Encodes arbitrary binary service IPC payload bytes as lowercase hexadecimal directly into `out`.
pub fn encode_hex_bytes_into(bytes: &[u8], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.clear();
    let needed = bytes.len().saturating_mul(2);
    if out.capacity() < needed {
        out.reserve(needed);
    }
    let mut chunk_buf = [0u8; 256];
    for chunk in bytes.chunks(128) {
        let out_len = chunk.len() * 2;
        for (i, &b) in chunk.iter().enumerate() {
            chunk_buf[i * 2] = HEX[(b >> 4) as usize];
            chunk_buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        }
        if let Ok(s) = core::str::from_utf8(&chunk_buf[..out_len]) {
            out.push_str(s);
        }
    }
}

/// Encodes arbitrary binary service IPC payload bytes as lowercase hexadecimal.
pub fn encode_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    encode_hex_bytes_into(bytes, &mut out);
    out
}

#[cold]
#[inline(never)]
fn hex_len_exceeded_err(byte_len: usize, max_bytes: usize) -> String {
    let mut s = String::with_capacity(64);
    s.push_str("hex payload length ");
    push_u64_dec(&mut s, byte_len as u64);
    s.push_str(" exceeds ");
    push_u64_dec(&mut s, max_bytes as u64);
    s.push_str("-byte limit");
    s
}

#[cold]
#[inline(never)]
fn invalid_hex_byte_err(b: u8) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(24);
    s.push_str("invalid hex byte 0x");
    s.push(HEX[(b >> 4) as usize] as char);
    s.push(HEX[(b & 0x0F) as usize] as char);
    s
}

/// Strictly decodes an even-length hexadecimal string into `out` up to `max_bytes` raw bytes,
/// performing zero heap allocations when `out` has sufficient capacity.
pub fn decode_hex_bytes_into(hex: &str, max_bytes: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(String::from("hex payload must have even length"));
    }
    let byte_len = raw.len() / 2;
    if byte_len > max_bytes {
        return Err(hex_len_exceeded_err(byte_len, max_bytes));
    }
    if out.capacity() < byte_len {
        out.reserve(byte_len);
    }
    for &[h, l] in raw.as_chunks::<2>().0 {
        let hi = HEX_DECODE_LUT[usize::from(h)];
        let lo = HEX_DECODE_LUT[usize::from(l)];
        if (hi | lo) == 0xFF {
            let bad = if hi == 0xFF { h } else { l };
            return Err(invalid_hex_byte_err(bad));
        }
        out.push((hi << 4) | lo);
    }
    Ok(())
}

/// Strictly decodes an even-length hexadecimal string into at most `max_bytes` raw bytes.
pub fn decode_hex_bytes(hex: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    decode_hex_bytes_into(hex, max_bytes, &mut out)?;
    Ok(out)
}

/// Fixed 16-byte wire header exchanged over `DRV_OP_SVC_POLL_REQ` and `DRV_OP_SVC_REPLY`.
///
/// Layout (little-endian):
/// - `0..8`: `req_id: u64` (non-zero monotonic kernel-assigned request identifier)
/// - `8..12`: `status: i32` (`0` on request; driver status code on reply)
/// - `12..16`: `payload_len: u32` (`0..=SVC_MAX_PAYLOAD_LEN`)
pub const SVC_IPC_HDR_LEN: usize = 16;
/// Maximum UTF-8 or binary payload per service IPC request or reply.
pub const SVC_MAX_PAYLOAD_LEN: usize = 4096;
/// Maximum queued waiting requests per persistent Ring-3 driver service.
pub const SVC_MAX_PENDING_REQS: usize = 8;
/// Maximum retained completed replies per service before evicting the oldest entry.
pub const SVC_MAX_COMPLETED_REPLIES: usize = 16;
/// Maximum concurrently managed persistent Ring-3 driver services.
pub const MAX_DRIVER_SERVICES: usize = 4;
/// Default maximum automatic crash restarts before transitioning to [`ServiceRunState::Faulted`].
pub const MAX_SERVICE_RESTARTS: u32 = 3;
/// Base backoff interval (100 ms) before the first automatic restart.
pub const SERVICE_BACKOFF_BASE_NS: u64 = 100_000_000;
/// Maximum backoff interval (1 s) for automatic crash restarts.
pub const SERVICE_BACKOFF_MAX_NS: u64 = 1_000_000_000;

const MAX_POOLED_PAYLOAD_BUFS: usize = SVC_MAX_PENDING_REQS + SVC_MAX_COMPLETED_REPLIES;

/// Wire header for `DRV_OP_SVC_POLL_REQ` and `DRV_OP_SVC_REPLY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceIpcHeader {
    pub req_id: u64,
    pub status: i32,
    pub payload_len: u32,
}

impl ServiceIpcHeader {
    /// Writes the 16-byte wire header into `dst` if at least [`SVC_IPC_HDR_LEN`] bytes remain.
    pub fn encode_into(self, dst: &mut [u8]) -> Option<usize> {
        if dst.len() < SVC_IPC_HDR_LEN {
            return None;
        }
        dst[0..8].copy_from_slice(&self.req_id.to_le_bytes());
        dst[8..12].copy_from_slice(&self.status.to_le_bytes());
        dst[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        Some(SVC_IPC_HDR_LEN)
    }

    pub fn encode(self) -> [u8; SVC_IPC_HDR_LEN] {
        let mut out = [0u8; SVC_IPC_HDR_LEN];
        let _ = self.encode_into(&mut out);
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < SVC_IPC_HDR_LEN {
            return None;
        }
        let req_id = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let status = i32::from_le_bytes(raw[8..12].try_into().ok()?);
        let payload_len = u32::from_le_bytes(raw[12..16].try_into().ok()?);
        if req_id == 0 || (payload_len as usize) > SVC_MAX_PAYLOAD_LEN {
            return None;
        }
        Some(Self {
            req_id,
            status,
            payload_len,
        })
    }
}

/// Completed or aborted reply stored by [`ServiceChannel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceReply {
    pub req_id: u64,
    pub instance_id: u64,
    pub ok: bool,
    pub status: i32,
    pub payload: Vec<u8>,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
struct QueuedRequest {
    req_id: u64,
    payload: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightRequest {
    req_id: u64,
    cancelled: bool,
}

/// Bounded kernel <-> Ring-3 IPC mailbox for one persistent driver service instance.
#[derive(Clone, Debug)]
pub struct ServiceChannel {
    instance_id: u64,
    pending: VecDeque<QueuedRequest>,
    in_flight: Option<InFlightRequest>,
    completed: VecDeque<ServiceReply>,
    payload_pool: Vec<Vec<u8>>,
    error_pool: Vec<String>,
    requests_handled: u64,
}

impl ServiceChannel {
    pub fn new(instance_id: u64) -> Self {
        Self {
            instance_id,
            pending: VecDeque::with_capacity(SVC_MAX_PENDING_REQS),
            in_flight: None,
            completed: VecDeque::with_capacity(SVC_MAX_COMPLETED_REPLIES),
            payload_pool: Vec::new(),
            error_pool: Vec::new(),
            requests_handled: 0,
        }
    }

    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub const fn requests_handled(&self) -> u64 {
        self.requests_handled
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Returns the `req_id` currently executing inside the Ring-3 daemon, even after caller-side
    /// cancellation, until the matching reply arrives or the daemon exits/tears down.
    pub const fn in_flight_id(&self) -> Option<u64> {
        match self.in_flight {
            Some(req) => Some(req.req_id),
            None => None,
        }
    }

    pub fn has_work(&self) -> bool {
        self.in_flight.is_some() || !self.pending.is_empty()
    }

    fn take_payload_buf(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut buf = self.payload_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(bytes);
        buf
    }

    fn recycle_payload_buf(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && self.payload_pool.len() < MAX_POOLED_PAYLOAD_BUFS {
            buf.clear();
            self.payload_pool.push(buf);
        }
    }

    fn take_error_buf(&mut self, msg: &str) -> String {
        let mut buf = self.error_pool.pop().unwrap_or_default();
        buf.clear();
        buf.push_str(msg);
        buf
    }

    fn recycle_error_buf(&mut self, mut buf: String) {
        if buf.capacity() > 0 && self.error_pool.len() < MAX_POOLED_PAYLOAD_BUFS {
            buf.clear();
            self.error_pool.push(buf);
        }
    }

    /// Returns a drained or aborted [`ServiceReply`]'s internal buffers back into this channel's
    /// pools so subsequent requests, cancellations, and aborts avoid heap allocations.
    pub fn recycle_reply(&mut self, reply: ServiceReply) {
        self.recycle_payload_buf(reply.payload);
        if let Some(err) = reply.error {
            self.recycle_error_buf(err);
        }
    }

    /// Enqueues a client request from a borrowed byte slice, reusing internal payload buffers for
    /// zero steady-state heap allocations.
    pub fn enqueue_request_slice(
        &mut self,
        req_id: u64,
        payload: &[u8],
    ) -> Result<(), &'static str> {
        if req_id == 0 {
            return Err("invalid zero service request id");
        }
        if payload.len() > SVC_MAX_PAYLOAD_LEN {
            return Err("service request payload exceeds 4096-byte limit");
        }
        if self.pending.len() >= SVC_MAX_PENDING_REQS {
            return Err("driver service request queue full");
        }
        let buf = self.take_payload_buf(payload);
        self.pending.push_back(QueuedRequest {
            req_id,
            payload: buf,
        });
        Ok(())
    }

    /// Enqueues a client request for the running Ring-3 driver service.
    pub fn enqueue_request(&mut self, req_id: u64, payload: Vec<u8>) -> Result<(), &'static str> {
        if req_id == 0 {
            return Err("invalid zero service request id");
        }
        if payload.len() > SVC_MAX_PAYLOAD_LEN {
            return Err("service request payload exceeds 4096-byte limit");
        }
        if self.pending.len() >= SVC_MAX_PENDING_REQS {
            return Err("driver service request queue full");
        }
        self.pending.push_back(QueuedRequest { req_id, payload });
        Ok(())
    }

    /// Peeks the next pending request without removing it from the queue.
    ///
    /// Returns `None` if an existing request is still physically in flight (including a cancelled
    /// request awaiting its late reply) or no requests are queued. Callers MUST validate and write
    /// the frame into Ring-3 memory before calling [`Self::commit_in_flight`], ensuring `EFAULT` /
    /// `ENOSPC` never drops a request.
    pub fn peek_next_request(&self) -> Option<(u64, &[u8])> {
        if self.in_flight.is_some() {
            return None;
        }
        self.pending
            .front()
            .map(|req| (req.req_id, req.payload.as_slice()))
    }

    /// Marks the front queued request as in flight after successful Ring-3 buffer copy.
    pub fn commit_in_flight(&mut self, req_id: u64) -> bool {
        if self.in_flight.is_some() {
            return false;
        }
        if self.pending.front().is_some_and(|r| r.req_id == req_id) {
            if let Some(req) = self.pending.pop_front() {
                self.recycle_payload_buf(req.payload);
            }
            self.in_flight = Some(InFlightRequest {
                req_id,
                cancelled: false,
            });
            true
        } else {
            false
        }
    }

    /// Records a Ring-3 reply from a borrowed byte slice, reusing internal reply buffers for zero
    /// steady-state heap allocations.
    pub fn submit_reply_slice(
        &mut self,
        req_id: u64,
        status: i32,
        payload: &[u8],
    ) -> Result<(), i64> {
        if req_id == 0 || payload.len() > SVC_MAX_PAYLOAD_LEN {
            return Err(EINVAL);
        }
        let Some(active) = self.in_flight else {
            return Err(EINVAL);
        };
        if active.req_id != req_id {
            return Err(EINVAL);
        }
        self.in_flight = None;
        if active.cancelled {
            return Ok(());
        }
        self.requests_handled = self.requests_handled.saturating_add(1);
        let buf = self.take_payload_buf(payload);
        self.push_completed(ServiceReply {
            req_id,
            instance_id: self.instance_id,
            ok: status == 0,
            status,
            payload: buf,
            error: None,
        });
        Ok(())
    }

    /// Records a Ring-3 reply for the active in-flight request.
    ///
    /// If the matching in-flight request was previously cancelled by the caller, releases physical
    /// in-flight ownership and discards the late reply with `Ok(())` without overwriting the
    /// caller's terminal cancelled reply or crashing the healthy daemon. Forged, stale, duplicate,
    /// or oversized replies fail closed with `EINVAL`.
    pub fn submit_reply(&mut self, req_id: u64, status: i32, payload: Vec<u8>) -> Result<(), i64> {
        if req_id == 0 || payload.len() > SVC_MAX_PAYLOAD_LEN {
            return Err(EINVAL);
        }
        let Some(active) = self.in_flight else {
            return Err(EINVAL);
        };
        if active.req_id != req_id {
            return Err(EINVAL);
        }
        self.in_flight = None;
        if active.cancelled {
            self.recycle_payload_buf(payload);
            return Ok(());
        }
        self.requests_handled = self.requests_handled.saturating_add(1);
        self.push_completed(ServiceReply {
            req_id,
            instance_id: self.instance_id,
            ok: status == 0,
            status,
            payload,
            error: None,
        });
        Ok(())
    }

    /// Cancels a queued or in-flight request cleanly, recording an immediate terminal cancelled
    /// reply for the caller. For an in-flight request, physical in-flight ownership is retained
    /// until the daemon finishes and submits the matching late reply (or terminates), preventing
    /// premature teardown misclassification or healthy-daemon `EINVAL` crashes.
    pub fn cancel_request(&mut self, req_id: u64) -> bool {
        if let Some(pos) = self.pending.iter().position(|r| r.req_id == req_id) {
            if let Some(removed) = self.pending.remove(pos) {
                self.recycle_payload_buf(removed.payload);
            }
            let err = self.take_error_buf("request cancelled");
            self.push_completed(ServiceReply {
                req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err),
            });
            return true;
        }
        if let Some(active) = self.in_flight.as_mut()
            && active.req_id == req_id
            && !active.cancelled
        {
            active.cancelled = true;
            let err = self.take_error_buf("request cancelled");
            self.push_completed(ServiceReply {
                req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err),
            });
            return true;
        }
        false
    }

    /// Aborts uncancelled in-flight and queued requests into `out` when the service terminates,
    /// reusing `out` capacity when provided.
    pub fn abort_all_into(&mut self, reason: &str, out: &mut Vec<ServiceReply>) {
        out.clear();
        let count = self.pending.len() + usize::from(self.in_flight.is_some_and(|r| !r.cancelled));
        if out.capacity() < count {
            out.reserve(count);
        }
        if let Some(active) = self.in_flight.take()
            && !active.cancelled
        {
            let err_completed = self.take_error_buf(reason);
            let err_out = self.take_error_buf(reason);
            self.push_completed(ServiceReply {
                req_id: active.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err_completed),
            });
            out.push(ServiceReply {
                req_id: active.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err_out),
            });
        }
        while let Some(req) = self.pending.pop_front() {
            self.recycle_payload_buf(req.payload);
            let err_completed = self.take_error_buf(reason);
            let err_out = self.take_error_buf(reason);
            self.push_completed(ServiceReply {
                req_id: req.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err_completed),
            });
            out.push(ServiceReply {
                req_id: req.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err_out),
            });
        }
    }

    /// Aborts any uncancelled in-flight request and every queued request without cloning replies
    /// into a second caller vector, returning the number of newly aborted requests.
    pub fn abort_all_discard(&mut self, reason: &str) -> usize {
        let mut count = 0usize;
        if let Some(active) = self.in_flight.take()
            && !active.cancelled
        {
            let err = self.take_error_buf(reason);
            self.push_completed(ServiceReply {
                req_id: active.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err),
            });
            count += 1;
        }
        while let Some(req) = self.pending.pop_front() {
            self.recycle_payload_buf(req.payload);
            let err = self.take_error_buf(reason);
            self.push_completed(ServiceReply {
                req_id: req.req_id,
                instance_id: self.instance_id,
                ok: false,
                status: -1,
                payload: Vec::new(),
                error: Some(err),
            });
            count += 1;
        }
        count
    }

    /// Aborts any uncancelled in-flight request and every queued request when the service exits,
    /// crashes, stops, or is uninstalled so callers never hang waiting for a dead daemon. An
    /// already-cancelled in-flight request is cleared without recording a second abort reply.
    pub fn abort_all(&mut self, reason: &str) -> Vec<ServiceReply> {
        let cap = self.pending.len() + usize::from(self.in_flight.is_some());
        let mut aborted = Vec::with_capacity(cap);
        self.abort_all_into(reason, &mut aborted);
        aborted
    }

    /// Returns whether `req_id` is still awaiting a reply from the caller's perspective.
    pub fn is_pending(&self, req_id: u64) -> bool {
        self.in_flight
            .is_some_and(|r| r.req_id == req_id && !r.cancelled)
            || self.pending.iter().any(|r| r.req_id == req_id)
    }

    /// Retrieves a completed reply without removing it (so repeated status polls stay idempotent).
    pub fn peek_reply(&self, req_id: u64) -> Option<&ServiceReply> {
        self.completed.iter().rev().find(|r| r.req_id == req_id)
    }

    /// Moves all retained completed replies into `out` without allocating when `out` has capacity.
    pub fn drain_completed_into(&mut self, out: &mut Vec<ServiceReply>) {
        out.clear();
        out.extend(self.completed.drain(..));
    }

    /// Transfers retained completed replies into an archive queue when tearing down an instance.
    pub fn drain_completed(&mut self) -> Vec<ServiceReply> {
        let mut out = Vec::with_capacity(self.completed.len());
        self.drain_completed_into(&mut out);
        out
    }

    /// Appends channel and supervisor policy state as compact JSON directly into `out` without
    /// clearing existing content.
    pub fn append_status_json_into(&self, policy: &ServiceRestartPolicy, out: &mut String) {
        out.push_str("{\"instance_id\":");
        push_u64_dec(out, self.instance_id);
        out.push_str(",\"state\":\"");
        out.push_str(policy.state.as_str());
        out.push_str("\",\"pending\":");
        push_u64_dec(out, self.pending.len() as u64);
        out.push_str(",\"in_flight\":");
        match self.in_flight {
            Some(req) => push_u64_dec(out, req.req_id),
            None => out.push_str("null"),
        }
        out.push_str(",\"completed\":");
        push_u64_dec(out, self.completed.len() as u64);
        out.push_str(",\"requests_handled\":");
        push_u64_dec(out, self.requests_handled);
        out.push_str(",\"restarts\":");
        push_u64_dec(out, u64::from(policy.restarts));
        out.push_str(",\"faults\":");
        push_u64_dec(out, u64::from(policy.faults));
        out.push('}');
    }

    /// Formats channel and supervisor policy state as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, policy: &ServiceRestartPolicy, out: &mut String) {
        out.clear();
        self.append_status_json_into(policy, out);
    }

    fn push_completed(&mut self, reply: ServiceReply) {
        while self.completed.len() >= SVC_MAX_COMPLETED_REPLIES {
            if let Some(old) = self.completed.pop_front() {
                self.recycle_reply(old);
            }
        }
        self.completed.push_back(reply);
    }
}

/// Lifecycle state of one supervised persistent Ring-3 driver service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceRunState {
    Running,
    Backoff,
    Stopped,
    Faulted,
    Quarantined,
}

impl ServiceRunState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Backoff => "backoff",
            Self::Stopped => "stopped",
            Self::Faulted => "faulted",
            Self::Quarantined => "quarantined",
        }
    }
}

/// Decision returned when a running Ring-3 service process terminates unexpectedly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestartDecision {
    ScheduleRestartAt { attempt: u32, restart_at_ns: u64 },
    GiveUpFaulted,
    QuarantineForever,
}

/// Deterministic crash-restart / backoff / quarantine state machine for a persistent service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceRestartPolicy {
    pub state: ServiceRunState,
    pub restarts: u32,
    pub max_restarts: u32,
    pub faults: u32,
    pub next_restart_ns: Option<u64>,
}

impl ServiceRestartPolicy {
    pub const fn new(max_restarts: u32) -> Self {
        Self {
            state: ServiceRunState::Stopped,
            restarts: 0,
            max_restarts,
            faults: 0,
            next_restart_ns: None,
        }
    }

    /// Marks an explicit user or boot start (rejected if permanently quarantined).
    pub fn on_manual_start(&mut self) -> Result<(), &'static str> {
        if self.state == ServiceRunState::Quarantined {
            return Err("driver service is hardware-quarantined until reboot");
        }
        self.state = ServiceRunState::Running;
        self.restarts = 0;
        self.next_restart_ns = None;
        Ok(())
    }

    /// Marks an explicit stop (user stop, upgrade, rollback, or uninstall): never auto-restarts.
    pub fn on_manual_stop(&mut self, hardware_quarantined: bool) {
        self.next_restart_ns = None;
        if hardware_quarantined {
            self.state = ServiceRunState::Quarantined;
        } else if self.state != ServiceRunState::Quarantined {
            self.state = ServiceRunState::Stopped;
        }
    }

    /// Evaluates a process exit or fault AFTER all grants have been revoked and hardware torn down.
    pub fn on_unexpected_exit(
        &mut self,
        now_ns: u64,
        hardware_quarantined: bool,
    ) -> RestartDecision {
        self.faults = self.faults.saturating_add(1);
        if hardware_quarantined {
            self.state = ServiceRunState::Quarantined;
            self.next_restart_ns = None;
            return RestartDecision::QuarantineForever;
        }
        if self.restarts >= self.max_restarts {
            self.state = ServiceRunState::Faulted;
            self.next_restart_ns = None;
            return RestartDecision::GiveUpFaulted;
        }
        self.restarts = self.restarts.saturating_add(1);
        let shift = self.restarts.saturating_sub(1).min(4);
        let delay = SERVICE_BACKOFF_BASE_NS
            .saturating_mul(1u64 << shift)
            .min(SERVICE_BACKOFF_MAX_NS);
        let restart_at_ns = now_ns.saturating_add(delay);
        self.state = ServiceRunState::Backoff;
        self.next_restart_ns = Some(restart_at_ns);
        RestartDecision::ScheduleRestartAt {
            attempt: self.restarts,
            restart_at_ns,
        }
    }

    /// Returns whether a scheduled backoff restart is now due.
    pub fn restart_due(&self, now_ns: u64) -> bool {
        self.state == ServiceRunState::Backoff
            && self.next_restart_ns.is_some_and(|due| now_ns >= due)
    }

    /// Transitions from `Backoff` to `Running` once the fresh Ring-3 instance has spawned.
    pub fn on_restart_launched(&mut self) {
        self.state = ServiceRunState::Running;
        self.next_restart_ns = None;
    }

    /// Handles a failed restart attempt (e.g. hardware unplugged or ESP read error).
    pub fn on_restart_failed(
        &mut self,
        now_ns: u64,
        hardware_quarantined: bool,
    ) -> RestartDecision {
        self.on_unexpected_exit(now_ns, hardware_quarantined)
    }
}
