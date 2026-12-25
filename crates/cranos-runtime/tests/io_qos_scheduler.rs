// Host integration tests for Stream 58 (#7, #274, #1):
// NVMe & storage I/O QoS scheduler snapshot-first reserved-slot preemption, anti-starvation
// aging, adaptive sequential read-ahead (64 KiB -> 2 MiB) + random collapse + snapshot
// suppression, congestion backpressure, 100-cycle burst/drain churn, and CRNIOQ01 codec.

use cranos_runtime::io_qos_scheduler::{
    CongestionLevel, IO_QOS_POLICY_WIRE_LEN, IoOpKind, IoPriorityClass, IoQosError, IoQosPolicy,
    IoQosScheduler, IoRequest, IoRequestId, READAHEAD_MAX_BYTES, READAHEAD_MIN_BYTES, StreamKey,
    run_selftest,
};

fn req(
    id: u64,
    priority: IoPriorityClass,
    op: IoOpKind,
    stream: u64,
    lba: u64,
    blocks: u32,
    enqueue_us: u64,
) -> IoRequest {
    IoRequest {
        id: IoRequestId(id),
        priority,
        op,
        stream: StreamKey(stream),
        lba,
        blocks,
        enqueue_us,
    }
}

#[test]
fn snapshot_first_immediate_dispatch_under_100_percent_saturated_llm_and_background_load() {
    let policy = IoQosPolicy::default();
    let mut sched = IoQosScheduler::new(policy).expect("create scheduler");
    let mut inflight = Vec::new();
    let mut next_id = 1u64;

    // Fill 48 LLM streaming + 16 background maintenance pending commands (total 64 > non-reserved 56).
    for i in 0..48u64 {
        sched
            .enqueue(req(
                next_id,
                IoPriorityClass::LlmModelStreaming,
                IoOpKind::Read,
                100,
                i * 32,
                32,
                1_000,
            ))
            .unwrap();
        next_id += 1;
    }
    for i in 0..16u64 {
        sched
            .enqueue(req(
                next_id,
                IoPriorityClass::BackgroundMaintenance,
                IoOpKind::Write,
                200,
                5_000 + i,
                8,
                1_000,
            ))
            .unwrap();
        next_id += 1;
    }

    // Dispatch until lower tiers hit the reserved-slot wall (`64 - 8 = 56`).
    while let Some(d) = sched.dispatch_next(1_000) {
        assert!(!d.used_reserved_slot);
        inflight.push(d.request.id);
    }
    assert_eq!(sched.total_inflight(), 56);
    assert_eq!(sched.congestion_level(), CongestionLevel::Saturated);
    assert!(sched.should_throttle_background());

    // Even InteractiveUiAndVr cannot enter the 8 emergency snapshot slots when 56/64 are occupied.
    let ui_wait_id = IoRequestId(next_id);
    next_id += 1;
    sched
        .enqueue(req(
            ui_wait_id.0,
            IoPriorityClass::InteractiveUiAndVr,
            IoOpKind::Read,
            50,
            10,
            4,
            1_500,
        ))
        .unwrap();
    assert!(sched.dispatch_next(1_500).is_none());

    // Now inject 8 CriticalBootSnapshot page-fault reads: EVERY SINGLE ONE dispatches IMMEDIATELY
    // with 0 us queue wait via the reserved emergency snapshot slots!
    let mut snap_inflight = Vec::new();
    for i in 0..8u64 {
        let id = next_id;
        next_id += 1;
        sched
            .enqueue(req(
                id,
                IoPriorityClass::CriticalBootSnapshot,
                IoOpKind::Read,
                1,
                i,
                1,
                2_000 + i * 10,
            ))
            .unwrap();
        let d = sched
            .dispatch_next(2_000 + i * 10)
            .expect("reserved snapshot slot guarantees immediate dispatch");
        assert_eq!(d.request.priority, IoPriorityClass::CriticalBootSnapshot);
        assert!(d.used_reserved_slot);
        assert_eq!(d.wait_us, 0);
        snap_inflight.push((d.request.id, 2_000 + i * 10));
    }
    assert_eq!(sched.total_inflight(), 64);

    // Complete snapshot faults in 300 us and verify p99 stays well inside 2_000 us budget.
    for (sid, t0) in snap_inflight {
        let c = sched.complete(sid, t0 + 300).unwrap();
        assert_eq!(c.total_latency_us, 300);
    }
    let tel = sched.telemetry();
    assert_eq!(tel.reserved_slot_dispatches, 8);
    assert!(tel.snapshot_p99_within_budget);
    assert!(tel.tier_latency[0].p99_us <= policy.snapshot_p99_budget_us);

    // Drain remaining inflight + queued requests -> 0 leaked slots and Clear congestion.
    for id in inflight {
        sched.complete(id, 4_000).unwrap();
    }
    while let Some(d) = sched.dispatch_next(4_100) {
        // Completes queued UI request with 2_800 us latency and drains remaining background queue.
        sched.complete(d.request.id, 4_300).unwrap();
    }
    assert_eq!(sched.total_inflight(), 0);
    assert_eq!(sched.congestion_level(), CongestionLevel::Clear);
    assert!(!sched.should_throttle_background());

    // Confirm active latency pressure elevates congestion while I/O is inflight, then clears on drain.
    sched
        .enqueue(req(
            next_id,
            IoPriorityClass::BackgroundMaintenance,
            IoOpKind::Write,
            200,
            6_000,
            4,
            5_000,
        ))
        .unwrap();
    let bg = sched.dispatch_next(5_000).unwrap();
    assert_eq!(sched.congestion_level(), CongestionLevel::Elevated);
    assert!(sched.should_throttle_background());
    sched.complete(bg.request.id, 5_100).unwrap();
    assert_eq!(sched.congestion_level(), CongestionLevel::Clear);
}

#[test]
fn anti_starvation_aging_prevents_livelock_for_low_priority_writers() {
    let policy = IoQosPolicy {
        max_inflight_cmds: 12,
        reserved_snapshot_slots: 4,
        tier_inflight_caps: [12, 8, 8, 4],
        starvation_age_us: 10_000,
        aged_burst_limit: 2,
        ..IoQosPolicy::default()
    };

    let mut sched = IoQosScheduler::new(policy).unwrap();

    // Enqueue two BackgroundMaintenance writes at t = 1_000 us.
    sched
        .enqueue(req(
            1,
            IoPriorityClass::BackgroundMaintenance,
            IoOpKind::Write,
            20,
            0,
            4,
            1_000,
        ))
        .unwrap();
    sched
        .enqueue(req(
            2,
            IoPriorityClass::BackgroundMaintenance,
            IoOpKind::Write,
            20,
            4,
            4,
            1_000,
        ))
        .unwrap();

    // Continuously flood InteractiveUiAndVr requests so normal priority would starve background.
    for i in 0..6u64 {
        sched
            .enqueue(req(
                100 + i,
                IoPriorityClass::InteractiveUiAndVr,
                IoOpKind::Read,
                5,
                i,
                1,
                12_000,
            ))
            .unwrap();
    }

    // At t = 12_000 us (age = 11_000 >= 10_000 us), both starving background writers are promoted
    // up to aged_burst_limit (2), then interactive traffic immediately resumes!
    let d1 = sched.dispatch_next(12_000).unwrap();
    assert!(d1.aged_promotion);
    assert_eq!(d1.request.id, IoRequestId(1));

    let d2 = sched.dispatch_next(12_000).unwrap();
    assert!(d2.aged_promotion);
    assert_eq!(d2.request.id, IoRequestId(2));

    let d3 = sched.dispatch_next(12_000).unwrap();
    assert!(!d3.aged_promotion);
    assert_eq!(d3.request.priority, IoPriorityClass::InteractiveUiAndVr);

    // Even when a background write is starving, an emergency CriticalBootSnapshot STILL wins first!
    sched
        .enqueue(req(
            3,
            IoPriorityClass::BackgroundMaintenance,
            IoOpKind::Write,
            20,
            8,
            4,
            1_000,
        ))
        .unwrap();
    sched
        .enqueue(req(
            999,
            IoPriorityClass::CriticalBootSnapshot,
            IoOpKind::Read,
            1,
            0,
            1,
            25_000,
        ))
        .unwrap();
    let d4 = sched.dispatch_next(25_000).unwrap();
    assert_eq!(d4.request.id, IoRequestId(999));
    assert_eq!(d4.request.priority, IoPriorityClass::CriticalBootSnapshot);
}

#[test]
fn sequential_readahead_ramp_collapse_and_snapshot_suppression() {
    let policy = IoQosPolicy::default();
    let mut sched = IoQosScheduler::new(policy).unwrap();

    // Exact exponential progression on contiguous reads: 0 (cold) -> 64K -> 128K -> 256K -> 512K -> 1M -> 2M -> 2M.
    let expected = [
        0,
        READAHEAD_MIN_BYTES,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1024 * 1024,
        READAHEAD_MAX_BYTES,
        READAHEAD_MAX_BYTES,
    ];
    let mut lba = 0u64;
    for &want in &expected {
        let plan = sched.plan_readahead(StreamKey(77), IoPriorityClass::LlmModelStreaming, lba, 16);
        assert_eq!(plan.prefetch_bytes, want);
        assert!(!plan.suppressed_by_snapshot);
        lba += 16;
    }

    // Random 4K jump immediately collapses read-ahead window to 0.
    let rand = sched.plan_readahead(
        StreamKey(77),
        IoPriorityClass::LlmModelStreaming,
        420_000,
        1,
    );
    assert_eq!(rand.prefetch_bytes, 0);
    assert_eq!(rand.contiguous_hits, 0);

    // Re-establish sequential hit, then enqueue a CriticalBootSnapshot request: LLM prefetch is
    // immediately suppressed to 0 while CriticalBootSnapshot sequential prefetch stays enabled!
    let _ = sched.plan_readahead(
        StreamKey(77),
        IoPriorityClass::LlmModelStreaming,
        420_001,
        1,
    );
    sched
        .enqueue(req(
            1,
            IoPriorityClass::CriticalBootSnapshot,
            IoOpKind::Read,
            1,
            0,
            16,
            5_000,
        ))
        .unwrap();
    let sup = sched.plan_readahead(
        StreamKey(77),
        IoPriorityClass::LlmModelStreaming,
        420_002,
        1,
    );
    assert!(sup.suppressed_by_snapshot);
    assert_eq!(sup.prefetch_bytes, 0);

    let _ = sched.plan_readahead(StreamKey(1), IoPriorityClass::CriticalBootSnapshot, 0, 16);
    let snap_ra = sched.plan_readahead(StreamKey(1), IoPriorityClass::CriticalBootSnapshot, 16, 16);
    assert!(!snap_ra.suppressed_by_snapshot);
    assert_eq!(snap_ra.prefetch_bytes, READAHEAD_MIN_BYTES);
}

#[test]
fn hundred_cycle_burst_churn_codec_tamper_and_selftest() {
    // 1. CRNIOQ01 codec round-trip + every single bit-flip / truncation fails closed to default.
    let policy = IoQosPolicy::default();
    let raw = policy.encode().expect("encode CRNIOQ01");
    assert_eq!(raw.len(), IO_QOS_POLICY_WIRE_LEN);
    assert_eq!(IoQosPolicy::decode(&raw).unwrap(), policy);
    assert_eq!(IoQosPolicy::decode_or_default(&raw), (policy, true));

    for byte_idx in 0..raw.len() {
        let mut flipped = raw.clone();
        flipped[byte_idx] ^= 0x01;
        assert!(matches!(
            IoQosPolicy::decode(&flipped),
            Err(IoQosError::CodecError(_))
        ));
        assert_eq!(
            IoQosPolicy::decode_or_default(&flipped),
            (IoQosPolicy::default(), false)
        );
    }
    assert_eq!(
        IoQosPolicy::decode_or_default(&raw[..raw.len() - 1]),
        (IoQosPolicy::default(), false)
    );

    // 2. 100-cycle mixed burst/drain churn across all 4 tiers -> 0 leaked inflight slots.
    let mut sched = IoQosScheduler::new(policy).unwrap();
    let mut next_id = 1u64;
    let mut now_us = 1_000u64;

    for cycle in 0..100u64 {
        now_us += 1_000;
        let mut cycle_inflight = Vec::new();
        for tier in IoPriorityClass::ALL {
            for k in 0..4u64 {
                let id = next_id;
                next_id += 1;
                let op = if tier == IoPriorityClass::BackgroundMaintenance && k == 3 {
                    IoOpKind::Flush
                } else if tier == IoPriorityClass::BackgroundMaintenance {
                    IoOpKind::Write
                } else {
                    IoOpKind::Read
                };
                let blocks = if op == IoOpKind::Flush { 0 } else { 4 };
                sched
                    .enqueue(req(
                        id,
                        tier,
                        op,
                        u64::from(tier as u8) + 1,
                        cycle * 16 + k * 4,
                        blocks,
                        now_us,
                    ))
                    .unwrap();
            }
        }
        while let Some(d) = sched.dispatch_next(now_us + 20) {
            cycle_inflight.push(d.request.id);
        }
        for id in cycle_inflight {
            sched.complete(id, now_us + 250).unwrap();
        }
        assert_eq!(sched.total_inflight(), 0);
    }

    let tel = sched.telemetry();
    assert_eq!(tel.total_inflight, 0);
    assert_eq!(tel.tier_dispatched, [400, 400, 400, 400]);
    assert_eq!(tel.tier_completed, [400, 400, 400, 400]);
    assert!(tel.snapshot_p99_within_budget);

    // Unknown completion & duplicate ID fail closed.
    assert!(matches!(
        sched.complete(IoRequestId(999_999), now_us),
        Err(IoQosError::UnknownInflightRequest(_))
    ));

    // 3. Built-in kernel selftest entry point must pass all invariants.
    let report = run_selftest().expect("run_selftest passes");
    assert_eq!(report.reserved_slot_dispatches, 4);
    assert!(report.snapshot_p99_within_budget);
    assert!(report.aged_promotions >= 1);
    assert_eq!(report.peak_readahead_bytes, READAHEAD_MAX_BYTES);
    assert!(report.random_collapse_verified);
    assert!(report.suppressed_prefetches >= 1);
    assert!(report.codec_verified);
    assert_eq!(report.leaked_inflight_slots, 0);
}
