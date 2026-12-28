#![forbid(unsafe_code)]

use cranos_runtime::audio::mixer::{MAX_SLOTS as MIXER_MAX_SLOTS, Mixer, Source};
use cranos_runtime::audio::{FRAME_BYTES, PACKET_BYTES};
use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
use cranos_runtime::guest_memory::{
    Arena, MAX_DYNAMIC_SLOTS, MAX_SLOT_CHUNKS, SLOT_CHUNK_SIZE, SLOTS, slot_chunk_index,
};
use cranos_runtime::guest_memory_wait::{
    GuestMemoryWait, MemoryWaitAction, ParkedVcpuMask, SPARSE_FRAME_BYTES,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::{
    InitialVcpuState, MAX_APP_SLOTS, MAX_POOL_SLOTS, PickDecision, PoolScheduler, UEFI_SLOT,
    YieldOutcome,
};

#[test]
fn slot_chunk_index_maps_every_chunk_and_rejects_overflow() {
    assert_eq!(SLOT_CHUNK_SIZE, 32);
    assert_eq!(MAX_SLOT_CHUNKS, 16);
    assert_eq!(MAX_DYNAMIC_SLOTS, 512);
    assert_eq!(slot_chunk_index(0), Some((0, 0)));
    assert_eq!(slot_chunk_index(31), Some((0, 31)));
    assert_eq!(slot_chunk_index(32), Some((1, 0)));
    assert_eq!(slot_chunk_index(63), Some((1, 31)));
    assert_eq!(slot_chunk_index(511), Some((15, 31)));
    assert_eq!(slot_chunk_index(MAX_DYNAMIC_SLOTS), None);
    assert_eq!(slot_chunk_index(usize::MAX), None);
}

#[test]
fn arena_grows_across_chunks_reuses_lowest_slot_and_refuses_oom_without_growth() {
    const PAGE: usize = 2 << 20;
    let mut arena = Arena::new();
    assert_eq!(arena.slot_capacity(), 0);
    assert_eq!(arena.active_count(), 0);

    // 1..=32 workloads stay strictly inside Chunk 0 (32 slots).
    let cap_32 = 32 * PAGE;
    let mut leases = Vec::new();
    for i in 0..SLOT_CHUNK_SIZE {
        let lease = arena.reserve(cap_32, 0, PAGE).expect("chunk 0 reserve");
        assert_eq!(lease.slot(), i);
        leases.push(lease);
    }
    assert_eq!(arena.slot_capacity(), SLOT_CHUNK_SIZE);
    assert_eq!(arena.active_count(), 32);
    assert_eq!(arena.used(), 32 * PAGE);

    // OOM refusal when physical RAM is exhausted must not grow Chunk 1 or disturb running leases.
    assert!(arena.reserve(cap_32, 0, PAGE).is_err());
    assert_eq!(arena.slot_capacity(), SLOT_CHUNK_SIZE);
    assert_eq!(arena.active_count(), 32);
    for &lease in &leases {
        assert!(arena.accessible(lease));
    }

    // Releasing slots 5 and 19 reuses slot 5 first, then 19, staying on Chunk 0.
    let freed_5 = leases.remove(5);
    let freed_18 = leases.remove(18); // originally slot 19
    assert!(arena.release(freed_5));
    assert!(arena.release(freed_18));
    let reused_a = arena.reserve(cap_32, 0, PAGE).expect("reuse slot 5");
    assert_eq!(reused_a.slot(), 5);
    let reused_b = arena.reserve(cap_32, 0, PAGE).expect("reuse slot 19");
    assert_eq!(reused_b.slot(), 19);
    assert_eq!(arena.slot_capacity(), SLOT_CHUNK_SIZE);
    leases.push(reused_a);
    leases.push(reused_b);

    // With larger physical RAM, reserving 48 additional leases grows seamlessly across Chunk 1 & 2
    // (total 80 concurrent leases — well past the legacy 32/38 ceiling).
    let cap_128 = 128 * PAGE;
    for expected_slot in SLOT_CHUNK_SIZE..80 {
        let lease = arena.reserve(cap_128, 0, PAGE).expect("grow past 32");
        assert_eq!(lease.slot(), expected_slot);
        leases.push(lease);
    }
    assert_eq!(arena.slot_capacity(), 3 * SLOT_CHUNK_SIZE);
    assert_eq!(arena.active_count(), 80);
    assert_eq!(arena.used(), 80 * PAGE);
    // The first 32 leases packed top-down from `cap_32` to offset `0`, while leases 32..80
    // packed top-down from `cap_128` (`80 * PAGE..128 * PAGE`), so the lowest occupied byte is 0.
    assert_eq!(arena.model_limit(cap_128), 0);

    // Quarantine a slot in Chunk 1 and confirm it is never reused while surrounding slots free cleanly.
    let q_lease = leases.remove(40);
    assert!(arena.quarantine(q_lease));
    assert!(!arena.accessible(q_lease));
    assert!(!arena.release(q_lease));
    for lease in leases {
        assert!(arena.release(lease));
    }
    assert_eq!(arena.active_count(), 1); // quarantined lease remains held
    assert_eq!(arena.used(), PAGE);
    let next = arena.reserve(cap_128, 0, PAGE).expect("reuse slot 0");
    assert_eq!(next.slot(), 0);
    assert_ne!(next.slot(), q_lease.slot());
}

#[test]
fn frame_pool_contiguous_slots_grow_past_legacy_limit_with_exact_accounting() {
    let total_frames = 96usize;
    let mut pool = FramePool::new(0x1_0000_0000, total_frames * FRAME_2M);
    let mut leases = Vec::new();
    for i in 0..64 {
        let lease = pool
            .reserve_contiguous(0, FRAME_2M)
            .expect("contiguous lease past 32 and SLOTS");
        assert_eq!(lease.slot(), i);
        assert!(pool.contains_contiguous(lease));
        leases.push(lease);
    }
    assert_eq!(pool.used_bytes(), 64 * FRAME_2M);
    assert_eq!(pool.free_frames(0), total_frames - 64);

    // Sparse allocations coexist cleanly alongside >32 contiguous leases.
    let sparse_vm = SparseVmId(77);
    let sparse_hpa = pool.alloc_sparse_frame(sparse_vm, 0).expect("sparse frame");
    assert!(sparse_hpa >= 0x1_0000_0000);
    assert_eq!(pool.used_bytes(), 65 * FRAME_2M);
    assert_eq!(pool.free_frames(0), total_frames - 65);

    // Insufficient RAM refuses cleanly without stealing existing leases.
    assert!(pool.reserve_contiguous(0, 40 * FRAME_2M).is_err());
    for &lease in &leases {
        assert!(pool.accessible_contiguous(lease));
    }

    // Release middle lease and verify lowest-slot reuse.
    let mid = leases.remove(12);
    assert!(pool.release_contiguous(mid));
    let reused = pool.reserve_contiguous(0, FRAME_2M).expect("reuse slot 12");
    assert_eq!(reused.slot(), 12);
    leases.push(reused);

    for lease in leases {
        assert!(pool.release_contiguous(lease));
    }
    assert!(pool.free_sparse_frame(sparse_vm, sparse_hpa));
    assert_eq!(pool.used_bytes(), 0);
    assert_eq!(pool.free_frames(0), total_frames);
}

#[test]
fn audio_mixer_scales_past_legacy_slots_and_counts_all_underruns() {
    const { assert!(MIXER_MAX_SLOTS > SLOTS + 4) };
    let mut mixer = Mixer::new();
    let count = 64usize;
    let pkt = [0x22u8; PACKET_BYTES];

    for i in 1..=count as u64 {
        let src = Source::Guest(Binding {
            instance: i,
            surface: i,
        });
        assert!(mixer.open(src), "open audio source {i}");
        assert!(!mixer.open(src), "duplicate audio source {i} rejected");
        assert_eq!(mixer.write(1_000, src, &pkt), Some(PACKET_BYTES));
    }
    assert_eq!(mixer.active_source_count(), count);

    // Admit all 64 sources and drain them so every source experiences an underrun;
    // verify none beyond the legacy 42-slot gap snapshot cap are silently skipped.
    mixer.admit(1_000, 0);
    let frames_per_pkt = PACKET_BYTES / FRAME_BYTES;
    let mut out = vec![[0i16; 2]; frames_per_pkt];
    mixer.render(&mut out);
    assert!(out.iter().any(|&[l, r]| l != 0 || r != 0));
    mixer.render(&mut [[0i16; 2]; 1]);
    assert_eq!(mixer.underruns, count as u64);

    // Close source 10 and open source 99 cleanly.
    let closed = Source::Guest(Binding {
        instance: 10,
        surface: 10,
    });
    assert!(mixer.close(closed));
    assert_eq!(mixer.active_source_count(), count - 1);
    let fresh = Source::Guest(Binding {
        instance: 99,
        surface: 99,
    });
    assert!(mixer.open(fresh));
    assert_eq!(mixer.active_source_count(), count);
}

#[test]
fn pool_scheduler_and_memory_wait_scale_past_32_without_expanding_for_uefi() {
    assert_eq!(MAX_APP_SLOTS, MAX_DYNAMIC_SLOTS);
    assert_eq!(UEFI_SLOT, MAX_DYNAMIC_SLOTS);
    assert_eq!(MAX_POOL_SLOTS, MAX_DYNAMIC_SLOTS + 1);

    let mut sched = PoolScheduler::new(32_768);
    assert_eq!(sched.app_slot_capacity(), 0);
    let ap0 = sched.add_worker(10).unwrap();
    let ap1 = sched.add_worker(11).unwrap();

    // Registering UEFI_SLOT alone or alongside 1..=32 Linux apps keeps apps table at Chunk 0 (32).
    assert!(sched.register_vm(UEFI_SLOT, 1).is_some());
    assert_eq!(sched.app_slot_capacity(), 0);
    for slot in 0..SLOT_CHUNK_SIZE {
        assert!(sched.register_vm(slot, 1).is_some());
    }
    assert_eq!(sched.app_slot_capacity(), SLOT_CHUNK_SIZE);
    assert_eq!(sched.active_vm_count(), SLOT_CHUNK_SIZE + 1);

    // Registering slots 32..48 grows apps table to Chunk 1 (64) without colliding with UEFI_SLOT.
    for slot in SLOT_CHUNK_SIZE..47 {
        assert!(sched.register_vm(slot, 1).is_some());
    }
    let high_slot = 47usize;
    let states = [
        InitialVcpuState::Runnable,
        InitialVcpuState::Runnable,
        InitialVcpuState::WaitingSipi,
    ];
    assert!(sched.register_vm_with_states(high_slot, &states).is_some());
    assert_eq!(sched.app_slot_capacity(), 2 * SLOT_CHUNK_SIZE);
    assert_eq!(sched.active_vm_count(), 49);

    // Freeze slots 0..47 and UEFI_SLOT so pick_next runs high_slot (47) vCPUs 0 & 1 directly,
    // verifying GuestMemoryWait + ParkedVcpuMask pause/resume/cancel work cleanly past slot 32.
    for slot in 0..high_slot {
        let _ = sched.set_vm_frozen(slot, true);
    }
    let _ = sched.set_vm_frozen(UEFI_SLOT, true);

    let key0 = match sched.pick_next(ap0, 1_000) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected high_slot vCPU 0 run, got {other:?}"),
    };
    let key1 = match sched.pick_next(ap1, 1_000) {
        PickDecision::Run { key, .. } => key,
        other => panic!("expected high_slot vCPU 1 run, got {other:?}"),
    };
    assert_eq!(key0.slot as usize, high_slot);
    assert_eq!(key1.slot as usize, high_slot);

    let mut wait = GuestMemoryWait::default_linux();
    let parked = ParkedVcpuMask::new();
    assert_eq!(wait.on_oom_fault(2_000), MemoryWaitAction::EnterPause);
    parked.mark(key0.vcpu_id);
    let _ = sched.yield_vcpu(ap0, key0, YieldOutcome::Halted { deadline_tsc: None });
    let _ = sched.set_vm_frozen(high_slot, true);
    parked.mark(key1.vcpu_id);
    let _ = sched.yield_vcpu(ap1, key1, YieldOutcome::Halted { deadline_tsc: None });
    assert!(sched.is_vm_quiesced(high_slot));

    assert_eq!(
        wait.poll(12_000_000, SPARSE_FRAME_BYTES, true),
        MemoryWaitAction::Resume
    );
    let _ = sched.set_vm_frozen(high_slot, false);
    let mut wake_bits = parked.take_all();
    while wake_bits != 0 {
        let v = wake_bits.trailing_zeros() as usize;
        wake_bits &= wake_bits - 1;
        let _ = sched.wake_vcpu_at(high_slot, v, 12_000_000);
    }
    assert_eq!(sched.runnable_count(), 2);

    // Cleanly stop & unregister high_slot and UEFI_SLOT.
    let _ = sched.stop_vm(high_slot);
    assert!(sched.unregister_vm(high_slot));
    let _ = sched.stop_vm(UEFI_SLOT);
    assert!(sched.unregister_vm(UEFI_SLOT));
    assert_eq!(sched.active_vm_count(), 47);
}
