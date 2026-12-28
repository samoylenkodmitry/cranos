#![forbid(unsafe_code)]

use cranos_runtime::ring3_services::{
    CORE_SERVICE_BACKOFF_BASE_NS, CORE_SERVICE_BACKOFF_MAX_NS, ChunkDispatchStep,
    ChunkedGpuSubmitter, CoreRing3ServiceKind, CoreServiceRestartSupervisor,
    GPU_CHUNK_HARD_MAX_UNITS_PER_CHUNK, GPU_CHUNK_MAX_TOTAL_WORK_UNITS, GpuChunkPolicy,
    GpuSubmissionError, GpuSubmissionRequest, NVGPU_MAX_BOUNDED_QMD_CHAIN,
    RING3_HTTP_MAX_HDR_BYTES, RING3_QWEN_MAX_LOGITS, RING3_XAPIAN_MAX_QUERY_BYTES, RestartDecision,
    Ring3FaultInjection, Ring3HttpParseReply, Ring3QwenChunkDesc, Ring3QwenPlanReply,
    Ring3QwenSampleReply, Ring3XapianDocInput, Ring3XapianRankReply, ServiceHealthState,
    build_ring3_http_service_elf, build_ring3_qwen_service_elf, build_ring3_xapian_service_elf,
    fnv1a32, push_chunked_gpu_telemetry_json_into, push_core_service_status_json_into,
    validate_nvgpu_qmd_chain_bound,
};
use cranos_runtime::worker::{
    COMPACT_SERVICE_STACK_LEN, WORKER_IMAGE_START, compact_service_image_min_bytes, worker_image,
};

#[test]
fn all_three_ring3_service_elfs_pass_strict_wx_and_compact_budget_validation() {
    let cases = [
        (CoreRing3ServiceKind::Http, build_ring3_http_service_elf()),
        (
            CoreRing3ServiceKind::Xapian,
            build_ring3_xapian_service_elf(),
        ),
        (CoreRing3ServiceKind::Qwen, build_ring3_qwen_service_elf()),
    ];
    for (kind, elf) in cases {
        let img = worker_image(&elf).expect("ELF must satisfy strict W^X loader");
        assert_eq!(img.entry, WORKER_IMAGE_START, "{kind:?} entry VA");
        assert_eq!(img.segments.len(), 2, "{kind:?} must have RX + RW segments");
        assert!(img.segments[0].executable && !img.segments[0].writable);
        assert!(!img.segments[1].executable && img.segments[1].writable);
        // Must preserve at least 1 unmapped guard page between RX code and RW data.
        assert!(img.segments[1].start >= img.segments[0].start + img.segments[0].len as u64 + 4096);
        let budget = kind.default_budget();
        assert_eq!(budget.stack_len, COMPACT_SERVICE_STACK_LEN);
        let min_bytes = compact_service_image_min_bytes(&img, budget.stack_len)
            .expect("compact service min bytes must succeed");
        assert!(
            min_bytes < 256 * 1024,
            "{kind:?} compact footprint should stay small: {min_bytes}"
        );
        assert!(min_bytes <= budget.memory_limit);
    }
}

#[test]
fn bounded_chunked_gpu_submitter_enforces_bounds_preemption_and_fail_closed_rejections() {
    let mut sub = ChunkedGpuSubmitter::new(GpuChunkPolicy {
        max_work_units_per_chunk: 8,
        max_chunk_deadline_us: 8_000,
        max_total_work_units: 128,
        max_inflight_chunks: 1,
        interactive_yield_every_chunk: true,
    });

    // Negative proofs: unchunked, zero-work, oversized total, and oversized chunk MUST fail closed.
    assert_eq!(
        sub.admit_submission(GpuSubmissionRequest {
            job_id: 1,
            owner_instance_id: 10,
            total_work_units: 24,
            requested_chunk_units: 8,
            estimated_us_per_unit: 1_000,
            chunked: false,
        }),
        Err(GpuSubmissionError::UnchunkedRejected)
    );
    assert_eq!(
        sub.admit_submission(GpuSubmissionRequest {
            job_id: 2,
            owner_instance_id: 10,
            total_work_units: 0,
            requested_chunk_units: 4,
            estimated_us_per_unit: 1_000,
            chunked: true,
        }),
        Err(GpuSubmissionError::ZeroWorkRejected)
    );
    assert_eq!(
        sub.admit_submission(GpuSubmissionRequest {
            job_id: 3,
            owner_instance_id: 10,
            total_work_units: 129,
            requested_chunk_units: 8,
            estimated_us_per_unit: 1_000,
            chunked: true,
        }),
        Err(GpuSubmissionError::OversizedRejected {
            requested: 129,
            max_allowed: 128,
        })
    );
    assert_eq!(
        sub.admit_submission(GpuSubmissionRequest {
            job_id: 4,
            owner_instance_id: 10,
            total_work_units: 32,
            requested_chunk_units: 16,
            estimated_us_per_unit: 1_000,
            chunked: true,
        }),
        Err(GpuSubmissionError::ChunkSizeExceedsBound {
            requested: 16,
            max_allowed: 8,
        })
    );
    // Rogue Ring-3 chunk plans (oversized chunk, gap, wrong total) must fail closed in Ring 0.
    assert_eq!(
        sub.validate_ring3_chunk_plan(
            16,
            &[Ring3QwenChunkDesc {
                offset: 0,
                units: 16,
                yield_after: false,
            }]
        ),
        Err(GpuSubmissionError::ChunkSizeExceedsBound {
            requested: 16,
            max_allowed: 8,
        })
    );
    assert_eq!(
        sub.validate_ring3_chunk_plan(
            12,
            &[
                Ring3QwenChunkDesc {
                    offset: 0,
                    units: 6,
                    yield_after: true,
                },
                Ring3QwenChunkDesc {
                    offset: 7, // non-contiguous gap
                    units: 5,
                    yield_after: false,
                },
            ]
        ),
        Err(GpuSubmissionError::UnchunkedRejected)
    );
    assert_eq!(sub.telemetry().active_jobs, 0);

    // Valid chunked submission: 20 units @ 2000 us/unit with 8000 us compositor deadline -> 4/chunk = 5 chunks.
    sub.admit_submission(GpuSubmissionRequest {
        job_id: 100,
        owner_instance_id: 7,
        total_work_units: 20,
        requested_chunk_units: 8,
        estimated_us_per_unit: 2_000,
        chunked: true,
    })
    .expect("valid bounded submission admitted");

    let mut chunks = 0u32;
    let mut yields = 0u32;
    let mut total_done = 0u32;
    loop {
        match sub.next_chunk(100, 7, true, true).expect("next_chunk") {
            ChunkDispatchStep::YieldForCompositor { .. } => {
                yields += 1;
            }
            ChunkDispatchStep::Dispatch(c) => {
                assert!(c.work_units >= 1 && c.work_units <= 4, "chunk={c:?}");
                assert_eq!(c.offset, total_done);
                // Calling next_chunk while inflight must serialize cleanly.
                assert_eq!(
                    sub.next_chunk(100, 7, true, true),
                    Ok(ChunkDispatchStep::WaitInflight)
                );
                // Wrong owner instance must be rejected fail-closed.
                assert_eq!(
                    sub.complete_chunk(100, 999, c.chunk_index, 4_000),
                    Err(GpuSubmissionError::StaleOwnerInstance {
                        expected: 7,
                        got: 999,
                    })
                );
                chunks += 1;
                total_done += c.work_units;
                if sub
                    .complete_chunk(100, 7, c.chunk_index, u64::from(c.work_units) * 2_000)
                    .expect("complete_chunk")
                {
                    break;
                }
            }
            other => panic!("unexpected dispatch step: {other:?}"),
        }
    }
    assert_eq!(total_done, 20);
    assert_eq!(chunks, 5);
    assert_eq!(yields, 4);
    let tel = sub.telemetry();
    assert_eq!(tel.active_jobs, 0);
    assert_eq!(tel.active_inflight_chunks, 0);
    assert_eq!(tel.jobs_completed, 1);
    assert_eq!(tel.compositor_yields, 4);
    assert!(tel.unchunked_rejected >= 4);
    assert!(tel.oversized_rejected >= 1);
}

#[test]
fn gpu_submitter_revokes_all_chunks_on_cancel_and_ring3_owner_fault() {
    let mut sub = ChunkedGpuSubmitter::new(GpuChunkPolicy::default());
    for jid in 1..=3u64 {
        sub.admit_submission(GpuSubmissionRequest {
            job_id: jid,
            owner_instance_id: 42,
            total_work_units: 32,
            requested_chunk_units: 8,
            estimated_us_per_unit: 1_000,
            chunked: true,
        })
        .unwrap();
    }
    // Dispatch one chunk on job 1 so it is inflight when cancelled / faulted.
    let step = sub.next_chunk(1, 42, true, false).unwrap();
    assert!(matches!(step, ChunkDispatchStep::Dispatch(_)));
    assert_eq!(sub.telemetry().active_inflight_chunks, 1);

    let revoked_cancel = sub.cancel_job(1);
    assert!(revoked_cancel >= 4);
    assert_eq!(sub.telemetry().active_jobs, 2);
    assert_eq!(sub.telemetry().active_inflight_chunks, 0);

    // Owner instance 42 faults -> all remaining jobs owned by instance 42 revoked immediately.
    let revoked_fault = sub.revoke_owner_instance(42);
    assert!(revoked_fault >= 8);
    assert_eq!(sub.telemetry().active_jobs, 0);
    assert_eq!(sub.telemetry().active_inflight_chunks, 0);

    // Ring-0 QMD chain validator catches zero, unaligned, and oversized chains.
    assert!(validate_nvgpu_qmd_chain_bound(0x10_2000_0000, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN).is_ok());
    assert_eq!(
        validate_nvgpu_qmd_chain_bound(0, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN),
        Err(GpuSubmissionError::UnchunkedRejected)
    );
    assert_eq!(
        validate_nvgpu_qmd_chain_bound(0x10_2000_0010, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN),
        Err(GpuSubmissionError::UnchunkedRejected)
    );
    assert_eq!(
        validate_nvgpu_qmd_chain_bound(0x10_2000_0000, 0, NVGPU_MAX_BOUNDED_QMD_CHAIN),
        Err(GpuSubmissionError::ZeroWorkRejected)
    );
    assert_eq!(
        validate_nvgpu_qmd_chain_bound(
            0x10_2000_0000,
            NVGPU_MAX_BOUNDED_QMD_CHAIN + 1,
            NVGPU_MAX_BOUNDED_QMD_CHAIN
        ),
        Err(GpuSubmissionError::OversizedRejected {
            requested: NVGPU_MAX_BOUNDED_QMD_CHAIN + 1,
            max_allowed: NVGPU_MAX_BOUNDED_QMD_CHAIN,
        })
    );
    assert_eq!(
        GpuChunkPolicy {
            max_work_units_per_chunk: 999,
            max_chunk_deadline_us: 999_999,
            max_total_work_units: 999_999,
            max_inflight_chunks: 99,
            interactive_yield_every_chunk: true,
        }
        .clamped(),
        GpuChunkPolicy {
            max_work_units_per_chunk: GPU_CHUNK_HARD_MAX_UNITS_PER_CHUNK,
            max_chunk_deadline_us: 32_000,
            max_total_work_units: GPU_CHUNK_MAX_TOTAL_WORK_UNITS,
            max_inflight_chunks: 2,
            interactive_yield_every_chunk: true,
        }
    );
}

#[test]
fn restart_supervisor_enforces_exponential_backoff_healthy_reset_and_circuit_breaker() {
    let mut sup = CoreServiceRestartSupervisor::new(CoreRing3ServiceKind::Http);
    sup.max_consecutive_faults = 3;
    sup.on_started(1, 0x1000_0000, false);

    // 2 faults -> exponential backoff (50ms, 100ms), then healthy request resets consecutive streak.
    assert_eq!(
        sup.on_fault(1_000, 14, 0x80_0020_0000, 0, 0),
        RestartDecision::ScheduleRestart {
            backoff_ns: CORE_SERVICE_BACKOFF_BASE_NS,
            attempt: 1,
        }
    );
    assert!(!sup.can_restart_at(1_000 + CORE_SERVICE_BACKOFF_BASE_NS - 1));
    assert!(sup.can_restart_at(1_000 + CORE_SERVICE_BACKOFF_BASE_NS));
    sup.on_started(2, 0x1001_0000, true);
    assert_eq!(
        sup.on_fault(200_000_000, 0x40, 0, 0, 0),
        RestartDecision::ScheduleRestart {
            backoff_ns: CORE_SERVICE_BACKOFF_BASE_NS * 2,
            attempt: 2,
        }
    );
    sup.on_started(3, 0x1002_0000, true);
    sup.on_request_ok(3, 12_000, 57_344);
    assert!(sup.cpl_verified);
    assert_eq!(sup.consecutive_faults, 0);

    // 4 back-to-back faults trip the circuit breaker cleanly.
    for attempt in 1..=3u32 {
        let dec = sup.on_fault(1_000_000_000 * u64::from(attempt), 6, 0x1234, 0, 0);
        match dec {
            RestartDecision::ScheduleRestart {
                backoff_ns,
                attempt: got,
            } => {
                assert_eq!(got, attempt);
                assert!(backoff_ns <= CORE_SERVICE_BACKOFF_MAX_NS);
            }
            other => panic!("expected restart on attempt {attempt}, got {other:?}"),
        }
    }
    let trip = sup.on_fault(5_000_000_000, 13, 0x5678, 0, 0);
    assert!(matches!(trip, RestartDecision::TripCircuitBreaker { .. }));
    assert_eq!(sup.state, ServiceHealthState::CircuitOpen);
    assert!(!sup.can_restart_at(u64::MAX));
    assert_eq!(sup.leaked_bytes_total, 0);
    assert_eq!(sup.active_grants_after_last_teardown, 0);

    sup.reset_circuit();
    assert_eq!(sup.state, ServiceHealthState::Stopped);
    assert!(sup.can_restart_at(0));
}

#[test]
fn wire_codecs_and_adversarial_interleaving_stress() {
    // HTTP request codec limits & FNV-1a consistency.
    let mut buf = Vec::new();
    assert!(
        Ring3HttpParseReply::encode_request(&vec![b'x'; RING3_HTTP_MAX_HDR_BYTES + 1], &mut buf)
            .is_err()
    );
    Ring3HttpParseReply::encode_request(b"GET /health HTTP/1.1\r\n", &mut buf).unwrap();
    let expected_fnv = b"/health".iter().fold(0x811c_9dc5u32, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    assert_eq!(fnv1a32(b"/health"), expected_fnv);
    assert_ne!(fnv1a32(b"/health"), fnv1a32(b"/models"));

    // Qwen chunk-plan wire encode/decode round-trip.
    Ring3QwenPlanReply::encode_request(24, 8, 8_000, 2_000, true, &mut buf);
    assert_eq!(buf.len(), 20);
    let mut plan_wire = Vec::new();
    plan_wire.extend_from_slice(&3u16.to_le_bytes()); // cpl
    plan_wire.extend_from_slice(&1u16.to_le_bytes()); // chunk_count
    plan_wire.extend_from_slice(&4u32.to_le_bytes()); // effective_chunk_units
    plan_wire.extend_from_slice(&0u32.to_le_bytes()); // offset
    plan_wire.extend_from_slice(&4u32.to_le_bytes()); // units
    plan_wire.extend_from_slice(&1u32.to_le_bytes()); // yield_after
    let decoded_plan = Ring3QwenPlanReply::decode(&plan_wire).expect("decode qwen plan");
    assert_eq!(decoded_plan.cpl, 3);
    assert_eq!(decoded_plan.chunks.len(), 1);
    assert!(decoded_plan.chunks[0].yield_after);

    // Xapian request codec enforces query cap and packs bounded doc window.
    assert!(
        Ring3XapianRankReply::encode_request(
            &vec![b'q'; RING3_XAPIAN_MAX_QUERY_BYTES + 1],
            5,
            &[],
            &mut buf
        )
        .is_err()
    );
    let docs = [Ring3XapianDocInput {
        doc_id: 7,
        base_score: 50,
        path: b"A/Rust_Ring3",
    }];
    assert_eq!(
        Ring3XapianRankReply::encode_request(b"rust", 5, &docs, &mut buf).unwrap(),
        1
    );

    // Qwen logits codec enforces non-empty and <= 512 limit.
    assert!(Ring3QwenSampleReply::encode_request(&[], &mut buf).is_err());
    assert!(
        Ring3QwenSampleReply::encode_request(&vec![1; RING3_QWEN_MAX_LOGITS + 1], &mut buf)
            .is_err()
    );
    Ring3QwenSampleReply::encode_request(&[-5, 10, 42, 7], &mut buf).unwrap();

    // Fault tag parsing covers all hardware trap & containment probes.
    assert_eq!(
        Ring3FaultInjection::parse("pf").and_then(Ring3FaultInjection::expected_vector),
        Some(14)
    );
    assert_eq!(
        Ring3FaultInjection::parse("ud").and_then(Ring3FaultInjection::expected_vector),
        Some(6)
    );
    assert_eq!(
        Ring3FaultInjection::parse("gp").and_then(Ring3FaultInjection::expected_vector),
        Some(13)
    );
    assert_eq!(
        Ring3FaultInjection::parse("timeout").and_then(Ring3FaultInjection::expected_vector),
        Some(0x40)
    );

    // 1,200-step deterministic multi-actor adversarial interleaving over ChunkedGpuSubmitter.
    let mut sub = ChunkedGpuSubmitter::new(GpuChunkPolicy::default());
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let mut next_job = 1u64;
    let mut active: Vec<(u64, u64)> = Vec::new();
    for step in 0..1_200u64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        match (rng >> 32) % 6 {
            0 => {
                // Adversarial unchunked or oversized submission must never leak into active_jobs.
                let before = sub.telemetry().active_jobs;
                let _ = sub.admit_submission(GpuSubmissionRequest {
                    job_id: next_job,
                    owner_instance_id: 1,
                    total_work_units: if step % 2 == 0 { 99_999 } else { 16 },
                    requested_chunk_units: 8,
                    estimated_us_per_unit: 1_000,
                    chunked: step % 2 == 0,
                });
                next_job += 1;
                assert_eq!(sub.telemetry().active_jobs, before);
            }
            1 => {
                let owner = 1 + ((rng >> 8) % 3);
                let total = 4 + ((rng >> 16) % 28) as u32;
                let job_id = next_job;
                next_job += 1;
                if sub
                    .admit_submission(GpuSubmissionRequest {
                        job_id,
                        owner_instance_id: owner,
                        total_work_units: total,
                        requested_chunk_units: 8,
                        estimated_us_per_unit: 1_200,
                        chunked: true,
                    })
                    .is_ok()
                {
                    active.push((job_id, owner));
                }
            }
            2 | 3 => {
                if !active.is_empty() {
                    let idx = ((rng >> 12) as usize) % active.len();
                    let (jid, owner) = active[idx];
                    if let Ok(ChunkDispatchStep::Dispatch(c)) =
                        sub.next_chunk(jid, owner, true, true)
                    {
                        assert!(c.work_units <= sub.policy().max_work_units_per_chunk);
                        if sub
                            .complete_chunk(
                                jid,
                                owner,
                                c.chunk_index,
                                u64::from(c.work_units) * 1_100,
                            )
                            .unwrap_or(false)
                        {
                            active.swap_remove(idx);
                        }
                    }
                }
            }
            4 => {
                if !active.is_empty() {
                    let idx = ((rng >> 20) as usize) % active.len();
                    let (jid, _) = active.swap_remove(idx);
                    let _ = sub.cancel_job(jid);
                }
            }
            _ => {
                let owner = 1 + ((rng >> 24) % 3);
                let _ = sub.revoke_owner_instance(owner);
                active.retain(|&(_, o)| o != owner);
            }
        }
        let tel = sub.telemetry();
        assert_eq!(tel.active_jobs, active.len());
        assert!(tel.active_inflight_chunks <= usize::from(sub.policy().max_inflight_chunks));
    }
    for owner in 1..=3u64 {
        let _ = sub.revoke_owner_instance(owner);
    }
    assert_eq!(sub.telemetry().active_jobs, 0);
    assert_eq!(sub.telemetry().active_inflight_chunks, 0);

    // JSON encoders produce valid braced payloads without `format!`.
    let mut json = String::new();
    let sup = CoreServiceRestartSupervisor::new(CoreRing3ServiceKind::Qwen);
    let view = cranos_runtime::ring3_services::CoreServiceStatusView {
        kind: sup.kind,
        state: sup.state,
        persistent: false,
        instance_id: 1,
        cr3: 0x1234_5000,
        cpl_verified: true,
        memory_limit: 64 << 20,
        bytes: 0,
        peak_bytes: 57_344,
        requests_served: 5,
        faults_trapped: 1,
        timeouts_trapped: 1,
        oversized_rejected: 1,
        unauthorized_denied: 1,
        restarts_completed: 2,
        last_fault_vector: Some(14),
        leaked_bytes_total: 0,
        active_grants_after: 0,
        last_cpu_ns: 9_000,
    };
    push_core_service_status_json_into(&mut json, &view);
    assert!(json.starts_with("{\"name\":\"qwen\"") && json.ends_with('}'));
    json.clear();
    let pol = sub.policy();
    push_chunked_gpu_telemetry_json_into(&mut json, &sub.telemetry(), &pol, 4, 1);
    assert!(
        json.contains("\"nvgpu_chunks_submitted\":4")
            && json.contains("\"nvgpu_chunks_rejected\":1")
    );
}
