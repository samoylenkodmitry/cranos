use cranos_runtime::ring3_services::{
    RING3_HTTP_MAX_HDR_BYTES, RING3_XAPIAN_MAX_LIMIT, RING3_XAPIAN_MAX_QUERY_BYTES,
    Ring3HttpParseReply, Ring3QwenPlanReply, Ring3XapianDocInput, Ring3XapianRankReply, fnv1a32,
};
use cranos_runtime::worker::EACCES;

use crate::vram_arbiter;

use super::slot::{GPU_SUBMITTER, HTTP_SVC, QWEN_SVC, ServiceCallError, XAPIAN_SVC, ring3_ready};

pub(crate) struct Ring3ParsedHttpBounds {
    pub method_len: usize,
    pub path_off: usize,
    pub path_len: usize,
    pub path_base_len: usize,
}

pub(crate) enum Ring3HttpParseErr {
    MalformedRequest,
    TraversalRejected,
    ServiceFaulted,
}

// Parses an incoming live HTTP request header in isolated Ring 3 (CPL=3) before Ring 0 routes it.
// Returns `Ok(None)` only before Ring-3 sandbox bringup or when `hdr_part` exceeds the 4 KiB IPC
// head window so oversized custom headers continue safely.
pub(crate) fn parse_http_request_ring3(
    hdr_part: &str,
) -> Result<Option<Ring3ParsedHttpBounds>, Ring3HttpParseErr> {
    if !ring3_ready() || hdr_part.is_empty() || hdr_part.len() > RING3_HTTP_MAX_HDR_BYTES {
        return Ok(None);
    }
    let res = {
        let mut slot = HTTP_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        if Ring3HttpParseReply::encode_request(hdr_part.as_bytes(), &mut req).is_err() {
            slot.req_scratch = req;
            return Ok(None);
        }
        let call = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        call
    };
    match res {
        Ok(ok) => {
            let Some(parsed) = Ring3HttpParseReply::decode(&ok.payload) else {
                return Err(Ring3HttpParseErr::MalformedRequest);
            };
            if parsed.cpl != 3 {
                return Err(Ring3HttpParseErr::ServiceFaulted);
            }
            if ok.status == EACCES as i32 || parsed.traversal_rejected() {
                return Err(Ring3HttpParseErr::TraversalRejected);
            }
            if ok.status != 0 {
                return Err(Ring3HttpParseErr::MalformedRequest);
            }
            let raw = hdr_part.as_bytes();
            let m_len = usize::from(parsed.method_len);
            let p_off = usize::from(parsed.path_off);
            let p_len = usize::from(parsed.path_len);
            let b_len = usize::from(parsed.path_base_len);
            let p_end = p_off.saturating_add(p_len);
            if m_len == 0
                || p_len == 0
                || b_len == 0
                || b_len > p_len
                || p_end > raw.len()
                || !hdr_part.is_char_boundary(m_len)
                || !hdr_part.is_char_boundary(p_off)
                || !hdr_part.is_char_boundary(p_end)
                || !hdr_part.is_char_boundary(p_off + b_len)
            {
                return Err(Ring3HttpParseErr::MalformedRequest);
            }
            if parsed.path_fnv32 != fnv1a32(&raw[p_off..p_end]) {
                return Err(Ring3HttpParseErr::ServiceFaulted);
            }
            Ok(Some(Ring3ParsedHttpBounds {
                method_len: m_len,
                path_off: p_off,
                path_len: p_len,
                path_base_len: b_len,
            }))
        }
        Err(ServiceCallError::NotReady | ServiceCallError::Oversized) => Ok(None),
        Err(ServiceCallError::SpawnFailed | ServiceCallError::Faulted { .. }) => {
            Err(Ring3HttpParseErr::ServiceFaulted)
        }
    }
}

// Ranks Xapian Glass candidate documents against an untrusted query inside isolated Ring 3
// (CPL=3, read-only workspace, zero disk/device grants).
pub(crate) fn rank_xapian_candidates_ring3(
    query: &str,
    limit: usize,
    candidates: &[Ring3XapianDocInput<'_>],
) -> Option<Ring3XapianRankReply> {
    if !ring3_ready() || candidates.is_empty() || query.len() > RING3_XAPIAN_MAX_QUERY_BYTES {
        return None;
    }
    let res = {
        let mut slot = XAPIAN_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        let fitted = Ring3XapianRankReply::encode_request(
            query.as_bytes(),
            limit.clamp(1, RING3_XAPIAN_MAX_LIMIT),
            candidates,
            &mut req,
        )
        .ok()?;
        if fitted == 0 {
            slot.req_scratch = req;
            return None;
        }
        let call = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        call
    };
    let ok = res.ok()?;
    if ok.status != 0 {
        return None;
    }
    let reply = Ring3XapianRankReply::decode(&ok.payload)?;
    if reply.cpl != 3 {
        return None;
    }
    Some(reply)
}

// Plans bounded Qwen inference chunks inside Ring 3 (CPL=3) and double-validates the returned
// chunk plan fail-closed in Ring 0 via `ChunkedGpuSubmitter`.
pub(crate) fn plan_qwen_inference_chunk(
    total_tokens: usize,
    max_batch_tokens: usize,
) -> Option<usize> {
    if !ring3_ready() || total_tokens == 0 || max_batch_tokens == 0 {
        return None;
    }
    let total_u32 = u32::try_from(total_tokens).ok()?.min(4096);
    let max_u32 = u32::try_from(max_batch_tokens)
        .ok()?
        .min(GPU_SUBMITTER.lock().policy().max_work_units_per_chunk);
    let deadline_us = vram_arbiter::chunk_deadline_us().min(u32::MAX as u64) as u32;
    let measured_us = ((vram_arbiter::measured_ms_per_token() * 1000.0) as u32).max(250);
    let comp_active = vram_arbiter::compositor_active();

    let call = {
        let mut slot = QWEN_SVC.lock();
        let mut req = core::mem::take(&mut slot.req_scratch);
        Ring3QwenPlanReply::encode_request(
            total_u32,
            max_u32,
            deadline_us,
            measured_us,
            comp_active,
            &mut req,
        );
        let out = slot.call_ring3(&req, None);
        req.clear();
        if req.capacity() <= 4096 {
            slot.req_scratch = req;
        }
        out
    }
    .ok()?;
    if call.status != 0 {
        return None;
    }
    let plan = Ring3QwenPlanReply::decode(&call.payload)?;
    if plan.cpl != 3 {
        return None;
    }
    if GPU_SUBMITTER
        .lock()
        .validate_ring3_chunk_plan(total_u32, &plan.chunks)
        .is_err()
    {
        return None;
    }
    plan.chunks.first().map(|c| c.units as usize)
}

// Cancels any active Ring-3 Qwen GPU chunk reservations on session abort/unload.
pub(crate) fn cancel_all_qwen_gpu_jobs() {
    let inst = QWEN_SVC.lock().sup.instance_id;
    if inst != 0 {
        let _ = GPU_SUBMITTER.lock().revoke_owner_instance(inst);
    }
}
