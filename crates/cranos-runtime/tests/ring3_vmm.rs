// Integration and adversarial tests for the isolated Ring-3 VMM service contract,
// strict-`W^X` ELF64 image, wire codecs, zero-page builder, and restart supervisor (#2).

#![forbid(unsafe_code)]

use cranos_runtime::ring3_services::{
    CORE_SERVICE_BACKOFF_BASE_NS, CORE_SERVICE_BACKOFF_MAX_NS, RestartDecision,
    Ring3FaultInjection, ServiceHealthState,
};
use cranos_runtime::ring3_vmm::{
    E820Entry, GVA_WALK_FLAG_LA57, GVA_WALK_FLAG_USER, GVA_WALK_FLAG_WRITE, GvaLeafPageSize,
    GvaWalkFaultReason, LINUX_BOOT_FLAG, LINUX_HDR_MAGIC, LINUX_TYPE_OF_LOADER_CUSTOM,
    OP_VMM_BUILD_BOOT_PARAMS, OP_VMM_VIRTIO_MMIO, OP_VMM_WALK_GVA, OP_VMM_WINDOW_TRANSPORT,
    RING0_RETAINED_RESPONSIBILITIES, RING3_MOVED_RESPONSIBILITIES, RING3_VMM_MAX_CMDLINE_BYTES,
    RING3_VMM_MAX_E820_ENTRIES, RING3_VMM_MAX_PT_ENTRIES, RING3_VMM_MAX_VIRTQ_DESCS,
    RING3_VMM_NO_SPAWN_DEPTH, RING3_VMM_VIRTUAL_ECAM_BASE, RING3_VMM_VIRTUAL_ECAM_SIZE,
    Ring3BootParamsReply, Ring3BootParamsReq, Ring3GvaWalkEntry, Ring3GvaWalkReply,
    Ring3VirtioMmioReply, Ring3VirtqDesc, Ring3VirtqValidateReply, Ring3VmmStatusView,
    Ring3VmmSupervisor, Ring3WindowEventReply, Ring3WindowSurfaceReply, VIRTIO_SUBOP_INIT,
    VIRTIO_SUBOP_READ32, VIRTIO_SUBOP_VALIDATE_VIRTQ, VIRTIO_SUBOP_WRITE32, VRING_DESC_F_NEXT,
    VRING_DESC_F_WRITE, WINDOW_FMT_ARGB8888, WINDOW_FMT_XRGB8888, WINDOW_SUBOP_POLL_EVENT,
    WINDOW_SUBOP_PRESENT_VALIDATE, WINDOW_SUBOP_PUSH_EVENT, boot_cmdline_fnv1a32,
    build_ring3_vmm_service_elf, default_vmm_service_budget, parse_vmm_fault_tag,
    push_ring3_vmm_status_json_into,
};
use cranos_runtime::worker::{
    COMPACT_SERVICE_STACK_LEN, EINVAL, MAX_SPAWN_DEPTH, WORKER_IMAGE_START, WORKER_PAGE,
    compact_service_image_min_bytes, worker_image,
};

#[test]
fn ring3_vmm_elf_is_strict_wx_and_guard_separated() {
    let elf = build_ring3_vmm_service_elf();
    let img = worker_image(&elf).expect("Ring-3 VMM ELF64 must pass strict W^X loader");
    assert_eq!(img.entry, WORKER_IMAGE_START);
    assert_eq!(img.segments.len(), 2);

    let rx = img.segments[0];
    let rw = img.segments[1];
    assert!(
        rx.executable && !rx.writable,
        "text segment must be strict RX"
    );
    assert!(
        rw.writable && !rw.executable,
        "data segment must be strict RW NX"
    );
    assert_eq!(rx.start, WORKER_IMAGE_START);
    assert_eq!(rx.len, 2 * WORKER_PAGE);
    // Exactly 1 unmapped guard page between text and data segments.
    assert_eq!(rw.start, rx.start + rx.len as u64 + WORKER_PAGE as u64);
    assert_eq!(rw.len, 3 * WORKER_PAGE);
    assert!(
        img.entry >= rx.start && img.entry < rx.start + rx.len as u64,
        "entry point must reside in RX text"
    );
    let budget = default_vmm_service_budget();
    let min_bytes = compact_service_image_min_bytes(&img, budget.stack_len)
        .expect("compact service min bytes must succeed");
    assert!(min_bytes < 256 * 1024);
    assert!(min_bytes <= budget.memory_limit);
}

#[test]
fn ring0_vs_ring3_boundary_and_budget_invariants() {
    assert_eq!(
        RING0_RETAINED_RESPONSIBILITIES,
        [
            "vmcb_vmrun",
            "nested_page_tables",
            "asids",
            "interrupt_injection",
            "iommu_domains",
        ]
    );
    assert_eq!(
        RING3_MOVED_RESPONSIBILITIES,
        [
            "boot_params",
            "virtio_devices",
            "gva_page_table_walk",
            "window_surface_transport",
        ]
    );
    let budget = default_vmm_service_budget();
    assert!(budget.readonly_workspace);
    assert_eq!(budget.stack_len, COMPACT_SERVICE_STACK_LEN);
    assert_eq!(RING3_VMM_NO_SPAWN_DEPTH, MAX_SPAWN_DEPTH - 1);
    assert!(budget.memory_limit >= 16 << 20 && budget.memory_limit <= 64 << 20);
    assert_eq!(
        parse_vmm_fault_tag("gp"),
        Some(Ring3FaultInjection::GeneralProtectionCli)
    );
    assert_eq!(
        parse_vmm_fault_tag("forbidden_mmio"),
        Some(Ring3FaultInjection::ForbiddenDrvOp)
    );
    assert_eq!(parse_vmm_fault_tag("unknown_tag"), None);
}

#[test]
fn boot_params_codec_zero_page_and_adversarial_bounds() {
    let mut buf = Vec::new();
    let cmd = b"console=ttyS0 root=/dev/vda1 quiet";
    let req = Ring3BootParamsReq {
        low_ram_bytes: 2u64 << 30,
        high_ram_start: 0x1_0000_0000,
        high_ram_end: 0x2_0000_0000,
        include_ecam: true,
        ramdisk_addr: 0x0400_0000,
        ramdisk_size: 0x0010_0000,
        cmdline: cmd,
    };
    req.encode_into(&mut buf).expect("valid boot params encode");
    assert_eq!(buf[0], OP_VMM_BUILD_BOOT_PARAMS);
    assert_eq!(buf[1], 1);
    assert_eq!(buf.len(), Ring3BootParamsReq::HDR_LEN + cmd.len());

    // Oversized cmdline must fail closed on encode.
    let huge = vec![b'a'; RING3_VMM_MAX_CMDLINE_BYTES + 1];
    let bad = Ring3BootParamsReq {
        cmdline: &huge,
        ..req
    };
    assert_eq!(bad.encode_into(&mut buf), Err(EINVAL as i32));

    // Synthesize a valid wire reply and verify decode + apply_to_zero_page.
    let mut raw = vec![0u8; Ring3BootParamsReply::WIRE_LEN];
    raw[0..2].copy_from_slice(&3u16.to_le_bytes());
    raw[2] = 4;
    raw[3] = LINUX_TYPE_OF_LOADER_CUSTOM;
    raw[4..6].copy_from_slice(&LINUX_BOOT_FLAG.to_le_bytes());
    raw[6..8].copy_from_slice(&(cmd.len() as u16).to_le_bytes());
    raw[8..12].copy_from_slice(&LINUX_HDR_MAGIC.to_le_bytes());
    raw[12..16].copy_from_slice(&boot_cmdline_fnv1a32(cmd).to_le_bytes());
    raw[16..20].copy_from_slice(&(0x0400_0000u32).to_le_bytes());
    raw[20..24].copy_from_slice(&(0x0010_0000u32).to_le_bytes());
    raw[24..32].copy_from_slice(&0x1_7FF9_FC00u64.to_le_bytes());
    // Stamp ECAM entry at slot 2.
    let e2 = 32 + 2 * 20;
    raw[e2..e2 + 8].copy_from_slice(&RING3_VMM_VIRTUAL_ECAM_BASE.to_le_bytes());
    raw[e2 + 8..e2 + 16].copy_from_slice(&RING3_VMM_VIRTUAL_ECAM_SIZE.to_le_bytes());
    raw[e2 + 16..e2 + 20].copy_from_slice(&2u32.to_le_bytes());

    let rep = Ring3BootParamsReply::decode(&raw).expect("valid boot params decode");
    assert_eq!(rep.cpl, 3);
    assert_eq!(rep.e820_count, 4);
    assert_eq!(rep.e820_bytes().len(), 80);
    assert_eq!(
        rep.entry(2),
        Some(E820Entry {
            addr: RING3_VMM_VIRTUAL_ECAM_BASE,
            size: RING3_VMM_VIRTUAL_ECAM_SIZE,
            entry_type: 2,
        })
    );
    assert_eq!(rep.entry(4), None);

    let mut zp = [0u8; 4096];
    rep.apply_to_zero_page(&mut zp, 0x0002_0000);
    assert_eq!(zp[0x1E8], 4);
    assert_eq!(u16::from_le_bytes([zp[0x1FE], zp[0x1FF]]), LINUX_BOOT_FLAG);
    assert_eq!(
        u32::from_le_bytes([zp[0x202], zp[0x203], zp[0x204], zp[0x205]]),
        LINUX_HDR_MAGIC
    );
    assert_eq!(zp[0x210], LINUX_TYPE_OF_LOADER_CUSTOM);
    assert_eq!(
        u32::from_le_bytes([zp[0x228], zp[0x229], zp[0x22A], zp[0x22B]]),
        0x0002_0000
    );
    assert_eq!(&zp[0x2D0..0x2D0 + 80], rep.e820_bytes());

    // Reject truncated and out-of-range e820_count replies.
    assert!(Ring3BootParamsReply::decode(&raw[..Ring3BootParamsReply::WIRE_LEN - 1]).is_none());
    raw[2] = (RING3_VMM_MAX_E820_ENTRIES + 1) as u8;
    assert!(Ring3BootParamsReply::decode(&raw).is_none());
}

#[test]
fn virtio_mmio_and_virtq_codecs_enforce_bounds() {
    let mut buf = Vec::new();
    Ring3VirtioMmioReply::encode_init(2, 0x1040, 2, 64, 0x1234_5678, &mut buf).unwrap();
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_VIRTIO_MMIO, VIRTIO_SUBOP_INIT, 24)
    );
    assert_eq!(
        Ring3VirtioMmioReply::encode_init(2, 0, 0, 64, 0, &mut buf),
        Err(EINVAL as i32)
    );
    assert_eq!(
        Ring3VirtioMmioReply::encode_init(2, 0, 4, 64, 0, &mut buf),
        Err(EINVAL as i32)
    );
    assert_eq!(
        Ring3VirtioMmioReply::encode_init(
            2,
            0,
            2,
            RING3_VMM_MAX_VIRTQ_DESCS as u32 + 1,
            0,
            &mut buf
        ),
        Err(EINVAL as i32)
    );

    Ring3VirtioMmioReply::encode_read32(0x000, &mut buf);
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_VIRTIO_MMIO, VIRTIO_SUBOP_READ32, 16)
    );
    Ring3VirtioMmioReply::encode_write32(0x050, 0, &mut buf);
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_VIRTIO_MMIO, VIRTIO_SUBOP_WRITE32, 16)
    );

    // Virtqueue descriptor chain encode bounds.
    assert_eq!(
        Ring3VirtqValidateReply::encode_request(0, 1 << 30, &[], &mut buf),
        Err(EINVAL as i32)
    );
    let too_many = vec![
        Ring3VirtqDesc {
            addr: 0x1000,
            len: 64,
            flags: 0,
            next: 0,
        };
        RING3_VMM_MAX_VIRTQ_DESCS + 1
    ];
    assert_eq!(
        Ring3VirtqValidateReply::encode_request(0, 1 << 30, &too_many, &mut buf),
        Err(EINVAL as i32)
    );

    let descs = [
        Ring3VirtqDesc {
            addr: 0x10_0000,
            len: 512,
            flags: VRING_DESC_F_NEXT,
            next: 1,
        },
        Ring3VirtqDesc {
            addr: 0x10_1000,
            len: 4096,
            flags: VRING_DESC_F_WRITE,
            next: 0,
        },
    ];
    Ring3VirtqValidateReply::encode_request(0, 1 << 30, &descs, &mut buf).unwrap();
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_VIRTIO_MMIO, VIRTIO_SUBOP_VALIDATE_VIRTQ, 24 + 32)
    );

    let mut raw_vq = [0u8; Ring3VirtqValidateReply::WIRE_LEN];
    raw_vq[0..2].copy_from_slice(&3u16.to_le_bytes());
    raw_vq[2..4].copy_from_slice(&2u16.to_le_bytes());
    raw_vq[4..8].copy_from_slice(&1u32.to_le_bytes());
    raw_vq[8..16].copy_from_slice(&512u64.to_le_bytes());
    raw_vq[16..24].copy_from_slice(&4096u64.to_le_bytes());
    let decoded = Ring3VirtqValidateReply::decode(&raw_vq).unwrap();
    assert_eq!(decoded.cpl, 3);
    assert_eq!(decoded.chain_len, 2);
    assert_eq!(decoded.readable_bytes, 512);
    assert_eq!(decoded.writable_bytes, 4096);
    assert!(Ring3VirtqValidateReply::decode(&raw_vq[..23]).is_none());
}

#[test]
fn gva_walk_and_window_transport_codecs_roundtrip() {
    let mut buf = Vec::new();
    assert_eq!(
        Ring3GvaWalkReply::encode_request(0, 0x1000, 0x2000, 1 << 30, &[], &mut buf),
        Err(EINVAL as i32)
    );
    let too_many_pts = vec![
        Ring3GvaWalkEntry {
            entry_gpa: 0x1000,
            pte_value: 0x2007,
        };
        RING3_VMM_MAX_PT_ENTRIES + 1
    ];
    assert_eq!(
        Ring3GvaWalkReply::encode_request(0, 0x1000, 0x2000, 1 << 30, &too_many_pts, &mut buf),
        Err(EINVAL as i32)
    );

    let pts = [Ring3GvaWalkEntry {
        entry_gpa: 0x1000,
        pte_value: 0x2007,
    }];
    Ring3GvaWalkReply::encode_request(
        GVA_WALK_FLAG_LA57 | GVA_WALK_FLAG_WRITE | GVA_WALK_FLAG_USER,
        0x1000,
        0xFF00_0000_0000_1234,
        1 << 30,
        &pts,
        &mut buf,
    )
    .unwrap();
    assert_eq!((buf[0], buf[2], buf.len()), (OP_VMM_WALK_GVA, 1, 48));

    let mut raw_walk = [0u8; Ring3GvaWalkReply::WIRE_LEN];
    raw_walk[0..2].copy_from_slice(&3u16.to_le_bytes());
    raw_walk[2] = 5;
    raw_walk[3] = GvaLeafPageSize::Page4KiB as u8;
    raw_walk[4] = GvaWalkFaultReason::None as u8;
    raw_walk[8..16].copy_from_slice(&0x0077_0234u64.to_le_bytes());
    raw_walk[16..24].copy_from_slice(&0x0077_0007u64.to_le_bytes());
    let w = Ring3GvaWalkReply::decode(&raw_walk).unwrap();
    assert_eq!(w.levels_walked, 5);
    assert_eq!(w.page_size.bytes(), 4096);
    assert_eq!(w.fault_reason.as_str(), "none");
    assert_eq!(w.gpa, 0x0077_0234);

    // Invalid enum tags must fail decode cleanly.
    raw_walk[3] = 99;
    assert!(Ring3GvaWalkReply::decode(&raw_walk).is_none());
    raw_walk[3] = 1;
    raw_walk[4] = 99;
    assert!(Ring3GvaWalkReply::decode(&raw_walk).is_none());

    // Window surface + event codecs.
    Ring3WindowSurfaceReply::encode_present_request(
        WINDOW_FMT_ARGB8888,
        1280,
        720,
        5120,
        0x1000_0000,
        &mut buf,
    );
    assert_eq!(
        (buf[0], buf[1], buf[2], buf.len()),
        (
            OP_VMM_WINDOW_TRANSPORT,
            WINDOW_SUBOP_PRESENT_VALIDATE,
            WINDOW_FMT_ARGB8888,
            32
        )
    );
    Ring3WindowSurfaceReply::encode_present_request(
        WINDOW_FMT_XRGB8888,
        1920,
        1080,
        7680,
        0x2000_0000,
        &mut buf,
    );
    assert_eq!(buf[2], WINDOW_FMT_XRGB8888);

    Ring3WindowEventReply::encode_push_event(0xCAFE_BABE_0001, &mut buf);
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_WINDOW_TRANSPORT, WINDOW_SUBOP_PUSH_EVENT, 16)
    );
    Ring3WindowEventReply::encode_poll_event(&mut buf);
    assert_eq!(
        (buf[0], buf[1], buf.len()),
        (OP_VMM_WINDOW_TRANSPORT, WINDOW_SUBOP_POLL_EVENT, 8)
    );
}

#[test]
fn vmm_supervisor_backoff_circuit_breaker_and_status_json() {
    let mut sup = Ring3VmmSupervisor::new();
    sup.on_started(1, 0x0020_0000, false);
    assert_eq!(sup.state, ServiceHealthState::Running { instance_id: 1 });

    sup.on_request_ok(OP_VMM_BUILD_BOOT_PARAMS, 3, 12_000, 32768);
    sup.on_request_ok(OP_VMM_VIRTIO_MMIO, 3, 9_000, 32768);
    sup.on_request_ok(OP_VMM_WALK_GVA, 3, 11_000, 32768);
    sup.on_request_ok(OP_VMM_WINDOW_TRANSPORT, 3, 8_000, 32768);
    assert_eq!(sup.requests_served, 4);
    assert!(sup.cpl_verified);

    // Exponential backoff up to max_restarts, then circuit breaker trips.
    let mut expected_backoff = CORE_SERVICE_BACKOFF_BASE_NS;
    for attempt in 1..=sup.max_consecutive_faults {
        let vec_no = if attempt % 2 == 0 { 0x40 } else { 14 };
        let dec = sup.on_fault(1_000_000 * u64::from(attempt), vec_no, 0x80_0020_0010, 0, 0);
        assert_eq!(
            dec,
            RestartDecision::ScheduleRestart {
                backoff_ns: expected_backoff,
                attempt,
            }
        );
        expected_backoff = expected_backoff
            .saturating_mul(2)
            .min(CORE_SERVICE_BACKOFF_MAX_NS);
    }
    let trip = sup.on_fault(99_000_000, 13, 0x80_0020_0020, 0, 0);
    assert_eq!(
        trip,
        RestartDecision::TripCircuitBreaker {
            total_faults: u64::from(sup.max_consecutive_faults) + 1
        }
    );
    assert_eq!(sup.state, ServiceHealthState::CircuitOpen);

    // Render status JSON and verify key fields without format!.
    let view = Ring3VmmStatusView {
        ring3_ready: true,
        persistent: true,
        state: ServiceHealthState::Running { instance_id: 2 },
        instance_id: 2,
        kernel_cr3: 0x0010_0000,
        vmm_cr3: 0x0020_0000,
        cpl_verified: true,
        memory_limit: 32 << 20,
        bytes: 40_960,
        peak_bytes: 40_960,
        ring3_allocated_bytes: 0,
        core_service_allocated_bytes: 81_920,
        requests_served: 4,
        boot_params_calls: 1,
        virtio_calls: 1,
        gva_walk_calls: 1,
        window_transport_calls: 1,
        faults_trapped: 5,
        timeouts_trapped: 4,
        oversized_rejected: 1,
        unauthorized_denied: 2,
        restarts_completed: 4,
        last_fault_vector: Some(13),
        leaked_bytes_total: 0,
        active_grants_after: 0,
        last_cpu_ns: 8_000,
    };
    let mut json = String::new();
    push_ring3_vmm_status_json_into(&mut json, &view);
    assert!(json.contains("\"distinct_cr3\":true"));
    assert!(json.contains("\"ring0_retained\":[\"vmcb_vmrun\",\"nested_page_tables\",\"asids\",\"interrupt_injection\",\"iommu_domains\"]"));
    assert!(json.contains("\"ring3_moved\":[\"boot_params\",\"virtio_devices\",\"gva_page_table_walk\",\"window_surface_transport\"]"));
    assert!(json.contains("\"leaked_bytes_total\":0"));
}

#[test]
fn adversarial_wire_fuzz_all_decoders_never_panic() {
    // Deterministic PRNG fuzz across 600 malformed/truncated/randomized payloads.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut scratch = Vec::new();
    for i in 0..600usize {
        let len = (next_u64() as usize) % 160;
        scratch.clear();
        for _ in 0..len {
            scratch.push((next_u64() & 0xFF) as u8);
        }
        let _ = Ring3BootParamsReply::decode(&scratch);
        let _ = Ring3VirtioMmioReply::decode(&scratch);
        let _ = Ring3VirtqValidateReply::decode(&scratch);
        let _ = Ring3GvaWalkReply::decode(&scratch);
        let _ = Ring3WindowSurfaceReply::decode(&scratch);
        let _ = Ring3WindowEventReply::decode(&scratch);
        if i % 50 == 0 {
            assert_eq!(GvaLeafPageSize::from_u8(0), Some(GvaLeafPageSize::None));
        }
    }
}
