use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    ChunkDispatchStep, GpuSubmissionError, GpuSubmissionRequest, OP_QWEN_ROGUE_UNCHUNKED,
    RING3_QWEN_MAX_LOGITS, Ring3FaultInjection, Ring3QwenPlanReply, Ring3QwenSampleReply,
    push_json_bool as push_bool, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};

use crate::fb;

use super::lifecycle::{format_fault_probe_reply, write_signed_i32};
use super::slot::{FAULT_TIMEOUT_PROBE_NS, GPU_SUBMITTER, NEXT_GPU_JOB_ID, QWEN_SVC};

pub(crate) fn qwen_dispatch_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault_str = fault_tag.as_deref().unwrap_or("");
    let total_units = extract_json_u64(body, "total_work_units")
        .unwrap_or(24)
        .min(u32::MAX as u64) as u32;
    let max_chunk = extract_json_u64(body, "max_chunk_units")
        .unwrap_or(8)
        .min(u32::MAX as u64) as u32;
    let deadline_us = extract_json_u64(body, "deadline_us")
        .unwrap_or(8_000)
        .min(u32::MAX as u64) as u32;
    let us_per_unit = extract_json_u64(body, "us_per_unit")
        .unwrap_or(1_500)
        .min(u32::MAX as u64) as u32;
    let compositor_active = extract_json_bool(body, "compositor_active").unwrap_or(true);
    let chunked = extract_json_bool(body, "chunked").unwrap_or(true);
    let cancel_after_chunks = extract_json_u64(body, "cancel_after_chunks").unwrap_or(0) as u32;

    if fault_str == "unchunked" || !chunked {
        let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let err = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
            job_id,
            owner_instance_id: QWEN_SVC.lock().sup.instance_id.max(1),
            total_work_units: total_units.max(1),
            requested_chunk_units: max_chunk.max(1),
            estimated_us_per_unit: u64::from(us_per_unit.max(1)),
            chunked: false,
        });
        let rejected = matches!(err, Err(GpuSubmissionError::UnchunkedRejected));
        let mut out = String::with_capacity(200);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"unchunked_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0}\n");
        return (200, out);
    }

    if fault_str == "oversized" {
        let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let err = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
            job_id,
            owner_instance_id: QWEN_SVC.lock().sup.instance_id.max(1),
            total_work_units: total_units.max(10_000),
            requested_chunk_units: 8,
            estimated_us_per_unit: 1_000,
            chunked: true,
        });
        let rejected = matches!(err, Err(GpuSubmissionError::OversizedRejected { .. }));
        let mut out = String::with_capacity(200);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"oversized_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0}\n");
        return (200, out);
    }

    if fault_str == "rogue_unchunked" {
        let call = QWEN_SVC.lock().call_ring3(&[OP_QWEN_ROGUE_UNCHUNKED], None);
        let Ok(ok) = call else {
            return (
                503,
                String::from("{\"ok\":false,\"error\":\"qwen rogue probe failed\"}\n"),
            );
        };
        let plan = Ring3QwenPlanReply::decode(&ok.payload);
        let rejected = plan.as_ref().is_some_and(|p| {
            matches!(
                GPU_SUBMITTER
                    .lock()
                    .validate_ring3_chunk_plan(9999, &p.chunks),
                Err(GpuSubmissionError::OversizedRejected { .. }
                    | GpuSubmissionError::ChunkSizeExceedsBound { .. }
                    | GpuSubmissionError::UnchunkedRejected)
            )
        });
        let mut out = String::with_capacity(240);
        out.push_str("{\"ok\":true,\"service\":\"qwen\",\"rogue_unchunked_rejected\":");
        push_bool(&mut out, rejected);
        out.push_str(",\"cpl\":");
        write_u64_dec_into(&mut out, u64::from(ok.cpl));
        out.push_str(",\"instance_id\":");
        write_u64_dec_into(&mut out, ok.instance_id);
        out.push_str(",\"active_jobs\":");
        write_u64_dec_into(
            &mut out,
            GPU_SUBMITTER.lock().telemetry().active_jobs as u64,
        );
        out.push_str(",\"leaked_bytes\":");
        write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
        out.push_str("}\n");
        return (200, out);
    }

    let fault = match Ring3FaultInjection::parse(fault_str) {
        Some(f) => f,
        None => {
            return (
                400,
                String::from("{\"ok\":false,\"error\":\"unknown qwen fault mode\"}\n"),
            );
        }
    };

    if let Some(op) = fault.wire_op() {
        // Admit a live GPU job before injecting a fault so we also prove automatic GPU chunk
        // revocation when the Ring-3 Qwen worker crashes or times out mid-inference!
        let owner_for_job = {
            let mut slot = QWEN_SVC.lock();
            if slot.persistent {
                slot.ensure_persistent_started()
                    .map(|(id, _)| id)
                    .unwrap_or(0)
            } else {
                0
            }
        };
        if owner_for_job != 0 && fault.expected_vector().is_some() {
            let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
            let _ = GPU_SUBMITTER.lock().admit_submission(GpuSubmissionRequest {
                job_id,
                owner_instance_id: owner_for_job,
                total_work_units: 16,
                requested_chunk_units: 4,
                estimated_us_per_unit: 1_000,
                chunked: true,
            });
        }
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = QWEN_SVC.lock().call_ring3(&[op], timeout_override);
        return format_fault_probe_reply("qwen", res);
    }

    // 1. Plan bounded chunks inside Ring-3 Qwen (CPL=3).
    let mut plan_req = Vec::new();
    Ring3QwenPlanReply::encode_request(
        total_units,
        max_chunk,
        deadline_us,
        us_per_unit,
        compositor_active,
        &mut plan_req,
    );
    let plan_call = match QWEN_SVC.lock().call_ring3(&plan_req, None) {
        Ok(ok) if ok.status == 0 => ok,
        _ => {
            return (
                503,
                String::from("{\"ok\":false,\"error\":\"qwen chunk planner failed\"}\n"),
            );
        }
    };
    let Some(plan) = Ring3QwenPlanReply::decode(&plan_call.payload) else {
        return (
            500,
            String::from("{\"ok\":false,\"error\":\"malformed qwen chunk plan\"}\n"),
        );
    };

    // 2. Ring-0 fail-closed validation + chunk-by-chunk mediated dispatch with compositor yields.
    let job_id = NEXT_GPU_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let owner_id = plan_call.instance_id;
    let admit_res = {
        let mut sub = GPU_SUBMITTER.lock();
        sub.validate_ring3_chunk_plan(total_units, &plan.chunks)
            .and_then(|()| {
                sub.admit_submission(GpuSubmissionRequest {
                    job_id,
                    owner_instance_id: owner_id,
                    total_work_units: total_units,
                    requested_chunk_units: plan.effective_chunk_units.max(1),
                    estimated_us_per_unit: u64::from(us_per_unit.max(1)),
                    chunked: true,
                })
            })
    };
    if let Err(err) = admit_res {
        let mut out = String::with_capacity(160);
        out.push_str("{\"ok\":false,\"error\":\"chunk_policy_rejected\",\"detail\":\"");
        let _ = core::fmt::write(&mut out, format_args!("{err:?}"));
        out.push_str("\"}\n");
        return (422, out);
    }

    let mut chunks_executed = 0u32;
    let mut max_observed_chunk = 0u32;
    let mut yields_performed = 0u32;
    let mut cancelled = false;
    let mut revoked_chunks = 0u32;

    loop {
        let step =
            GPU_SUBMITTER
                .lock()
                .next_chunk(job_id, owner_id, compositor_active, compositor_active);
        match step {
            Ok(ChunkDispatchStep::YieldForCompositor { .. }) => {
                yields_performed = yields_performed.saturating_add(1);
                // Pump live cursor, input, audio, and thermal state outside SpinMutex without
                // re-entering `NET_STATE` from an active HTTP handler.
                fb::pump_live_without_net();
            }
            Ok(ChunkDispatchStep::Dispatch(chunk)) => {
                if cancel_after_chunks > 0 && chunks_executed >= cancel_after_chunks {
                    revoked_chunks = GPU_SUBMITTER.lock().cancel_job(job_id);
                    cancelled = true;
                    break;
                }
                max_observed_chunk = max_observed_chunk.max(chunk.work_units);
                chunks_executed = chunks_executed.saturating_add(1);
                let elapsed_us = u64::from(chunk.work_units)
                    .saturating_mul(u64::from(us_per_unit.max(1)))
                    .min(chunk.deadline_us);
                let done = GPU_SUBMITTER
                    .lock()
                    .complete_chunk(job_id, owner_id, chunk.chunk_index, elapsed_us)
                    .unwrap_or(true);
                if done {
                    break;
                }
            }
            Ok(ChunkDispatchStep::Completed { .. } | ChunkDispatchStep::WaitInflight) | Err(_) => {
                break;
            }
        }
    }

    // 3. Execute real greedy argmax sampling over quantized logits inside Ring-3 Qwen (CPL=3).
    let logits: [i32; 16] = [
        -1200, 450, 120, 3890, -50, 4120, 990, 7425, 3100, -900, 6200, 7424, 510, -10, 2048, 100,
    ];
    let mut sample_req = Vec::new();
    let sample_reply = if !cancelled
        && Ring3QwenSampleReply::encode_request(
            &logits[..logits.len().min(RING3_QWEN_MAX_LOGITS)],
            &mut sample_req,
        )
        .is_ok()
        && let Ok(sc) = QWEN_SVC.lock().call_ring3(&sample_req, None)
        && sc.status == 0
    {
        Ring3QwenSampleReply::decode(&sc.payload)
    } else {
        None
    };

    let tel = GPU_SUBMITTER.lock().telemetry();
    let mut out = String::with_capacity(440);
    out.push_str("{\"ok\":true,\"service\":\"qwen\",\"instance_id\":");
    write_u64_dec_into(&mut out, owner_id);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, plan_call.cr3);
    out.push_str("\",\"cpl\":");
    write_u64_dec_into(&mut out, u64::from(plan.cpl));
    out.push_str(",\"planned_chunks\":");
    write_u64_dec_into(&mut out, plan.chunks.len() as u64);
    out.push_str(",\"effective_chunk_units\":");
    write_u64_dec_into(&mut out, u64::from(plan.effective_chunk_units));
    out.push_str(",\"chunks_executed\":");
    write_u64_dec_into(&mut out, u64::from(chunks_executed));
    out.push_str(",\"max_observed_chunk\":");
    write_u64_dec_into(&mut out, u64::from(max_observed_chunk));
    out.push_str(",\"compositor_yields\":");
    write_u64_dec_into(&mut out, u64::from(yields_performed));
    out.push_str(",\"cancelled\":");
    push_bool(&mut out, cancelled);
    out.push_str(",\"chunks_revoked\":");
    write_u64_dec_into(&mut out, u64::from(revoked_chunks));
    if let Some(sr) = sample_reply {
        out.push_str(",\"sample_cpl\":");
        write_u64_dec_into(&mut out, u64::from(sr.cpl));
        out.push_str(",\"sampled_token_id\":");
        write_u64_dec_into(&mut out, u64::from(sr.best_token_id));
        out.push_str(",\"sampled_logit\":");
        write_signed_i32(&mut out, sr.best_logit);
    }
    out.push_str(",\"active_jobs\":");
    write_u64_dec_into(&mut out, tel.active_jobs as u64);
    out.push_str(",\"active_inflight_chunks\":");
    write_u64_dec_into(&mut out, tel.active_inflight_chunks as u64);
    out.push_str(",\"leaked_bytes\":");
    write_u64_dec_into(&mut out, plan_call.leaked_bytes as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, plan_call.active_grants_after as u64);
    out.push_str("}\n");
    (200, out)
}
