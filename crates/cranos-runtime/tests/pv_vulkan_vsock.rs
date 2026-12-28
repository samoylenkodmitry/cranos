use cranos_runtime::pv_vulkan_vsock::{
    NINEP_MAX_MSIZE, NINEP_MIN_MSIZE, Overlay9pCacheConfig, PVVK_FLAG_REPLY, PVVK_FLAG_REQUEST,
    PVVK_FLAG_SHARING_YIELD, PVVK_HEADER_BYTES, PVVK_MAX_COMMANDS_PER_FRAME,
    PVVK_MAX_PAYLOAD_BYTES, PVVK_MAX_SESSIONS, PVVK_VERSION, PVVK_VSOCK_HOST_CID, PVVK_VSOCK_PORT,
    PvVkFrameHeader, PvVkSharingBudget, PvVkVsockRouter, ShmPresentRing, ShmPresentSlot,
    decode_pvvk_frame, encode_pvvk_frame, plan_overlay9p_snapshot_restore,
    run_pv_vulkan_vsock_selftest, write_pv_vulkan_selftest_json_into,
    write_pv_vulkan_status_json_into,
};
use cranos_runtime::vulkan::{
    PhysicalDeviceProperties, SwapchainSurfaceTarget, VN_CMD_FLAG_GENERATE_REPLY, VenusBackend,
    VenusCommand, VenusPresentOp, VkDeviceMemory, VkFormat, VkResult, VramSlab, VulkanDeviceState,
    decode_venus_replies, encode_venus_command,
};

struct TestSlabBackend {
    slab: VramSlab,
    next_seq: u64,
}

impl TestSlabBackend {
    fn new(cap: u64) -> Self {
        Self {
            slab: VramSlab::new(0x1000_0000, cap),
            next_seq: 1,
        }
    }
}

impl VenusBackend for TestSlabBackend {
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
        let s = self.next_seq;
        self.next_seq += 1;
        Ok(s)
    }
}

#[test]
fn pvvk_frame_roundtrip_and_malformed_rejections() {
    let payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let hdr = PvVkFrameHeader {
        version: PVVK_VERSION,
        flags: PVVK_FLAG_REQUEST,
        seq_id: 42,
        session_id: 9,
        payload_len: payload.len() as u32,
    };
    let mut wire = Vec::new();
    encode_pvvk_frame(&mut wire, hdr, &payload).expect("encode valid frame");
    assert_eq!(wire.len(), PVVK_HEADER_BYTES + payload.len());
    assert_eq!(&wire[0..4], b"PVVK");

    let (decoded, out_payload) = decode_pvvk_frame(&wire).expect("decode valid frame");
    assert_eq!(decoded, hdr);
    assert_eq!(out_payload, &payload);

    // Reject truncated header.
    assert!(decode_pvvk_frame(&wire[..PVVK_HEADER_BYTES - 1]).is_err());

    // Reject bad magic.
    let mut bad_magic = wire.clone();
    bad_magic[0] = b'X';
    assert!(decode_pvvk_frame(&bad_magic).is_err());

    // Reject unsupported version.
    let mut bad_ver = wire.clone();
    bad_ver[4] = 99;
    assert!(decode_pvvk_frame(&bad_ver).is_err());

    // Reject both REQUEST and REPLY set simultaneously.
    let both_flags = PvVkFrameHeader {
        flags: PVVK_FLAG_REQUEST | PVVK_FLAG_REPLY,
        ..hdr
    };
    assert!(encode_pvvk_frame(&mut Vec::new(), both_flags, &payload).is_err());

    // Reject unknown flag bits.
    let unknown_flags = PvVkFrameHeader {
        flags: PVVK_FLAG_REQUEST | (1 << 15),
        ..hdr
    };
    assert!(encode_pvvk_frame(&mut Vec::new(), unknown_flags, &payload).is_err());

    // Reject oversized payload_len.
    let oversized = PvVkFrameHeader {
        payload_len: (PVVK_MAX_PAYLOAD_BYTES + 4) as u32,
        ..hdr
    };
    assert!(oversized.validate().is_err());

    // Reject trailing bytes after declared payload.
    let mut trailing = wire.clone();
    trailing.push(0);
    assert!(decode_pvvk_frame(&trailing).is_err());
}

#[test]
fn multi_session_gpu_sharing_quota_and_abrupt_teardown() {
    let ui_slice = 32 * 1024 * 1024;
    let llm_reserved = 6 * 1024 * 1024 * 1024;
    let budget = PvVkSharingBudget::new(ui_slice, llm_reserved, true);
    assert_eq!(budget.max_guest_vram_bytes, 16 * 1024 * 1024);
    assert_eq!(budget.chunk_deadline_us, 4_000);

    let mut router = PvVkVsockRouter::new(budget);
    // Reject host/hypervisor CIDs and over-budget quotas.
    assert!(router.open_session(PVVK_VSOCK_HOST_CID, None).is_err());
    assert!(
        router
            .open_session(3, Some(budget.max_guest_vram_bytes + 4096))
            .is_err()
    );
    assert!(router.open_session(3, Some(0)).is_err());

    let s1 = router
        .open_session(3, Some(10 * 1024 * 1024))
        .expect("open s1");
    let s2 = router
        .open_session(4, Some(10 * 1024 * 1024))
        .expect("open s2");

    let props = PhysicalDeviceProperties::turing_tu106m(8 * 1024 * 1024 * 1024, 256 * 1024 * 1024);
    let mut state = VulkanDeviceState::new();
    let mut backend = TestSlabBackend::new(ui_slice);

    // Bind a compositor surface slot on s1 so QueuePresentKhr succeeds with a real target.
    let binding = router
        .session_mut(s1)
        .unwrap()
        .venus
        .open_surface_slot(11, SwapchainSurfaceTarget::direct(0, 0, 1920, 1080));
    router
        .session_mut(s1)
        .unwrap()
        .venus
        .bind_swapchain_surface(70, binding);

    // s1 allocates 9 MiB (fits within both its 10 MiB quota and the 16 MiB global guest cap).
    let mut cs1 = Vec::new();
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: 1 << 22,
        },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 20,
            size_bytes: 9 * 1024 * 1024,
            memory_type_index: 0,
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
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 70,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    ] {
        encode_venus_command(&mut cs1, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let mut req1 = Vec::new();
    encode_pvvk_frame(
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
    .unwrap();
    let mut rep1 = Vec::new();
    let out1 = router
        .dispatch_frame(&req1, &props, &mut state, &mut backend, &mut rep1)
        .expect("dispatch s1");
    assert!(out1.sharing_yielded);
    assert_eq!(out1.commands_executed, 6);
    let (rh1, rp1) = decode_pvvk_frame(&rep1).unwrap();
    assert_ne!(rh1.flags & PVVK_FLAG_SHARING_YIELD, 0);
    let replies1 = decode_venus_replies(rp1).unwrap();
    assert!(
        replies1
            .iter()
            .all(|&(_, r, _)| r == VkResult::Success.as_i32())
    );
    assert_eq!(router.session(s1).unwrap().presents_completed, 1);

    // s2 attempts 8 MiB: within s2's 10 MiB quota, but 9 + 8 = 17 MiB exceeds the 16 MiB global
    // guest cap protecting the compositor & Qwen4 VRAM. Must fail closed!
    let mut cs2 = Vec::new();
    encode_venus_command(
        &mut cs2,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 21,
            size_bytes: 8 * 1024 * 1024,
            memory_type_index: 0,
        },
    );
    let mut req2 = Vec::new();
    encode_pvvk_frame(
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
    .unwrap();
    let mut rep2 = Vec::new();
    router
        .dispatch_frame(&req2, &props, &mut state, &mut backend, &mut rep2)
        .expect("dispatch s2 over global cap");
    let (_, rp2) = decode_pvvk_frame(&rep2).unwrap();
    let replies2 = decode_venus_replies(rp2).unwrap();
    assert_eq!(replies2[0].1, VkResult::ErrorOutOfDeviceMemory.as_i32());
    assert_eq!(router.session(s2).unwrap().quota_denials, 1);

    // Reject batches exceeding cooperative per-frame command cap.
    let mut big_cs = Vec::new();
    for _ in 0..=PVVK_MAX_COMMANDS_PER_FRAME {
        encode_venus_command(
            &mut big_cs,
            0,
            VenusCommand::DeviceWaitIdle { device_id: 10 },
        );
    }
    let mut big_req = Vec::new();
    encode_pvvk_frame(
        &mut big_req,
        PvVkFrameHeader {
            version: PVVK_VERSION,
            flags: PVVK_FLAG_REQUEST,
            seq_id: 3,
            session_id: s1,
            payload_len: big_cs.len() as u32,
        },
        &big_cs,
    )
    .unwrap();
    assert!(
        router
            .dispatch_frame(&big_req, &props, &mut state, &mut backend, &mut rep2)
            .is_err()
    );

    // Reject unknown session IDs.
    let mut bad_sess_req = Vec::new();
    encode_pvvk_frame(
        &mut bad_sess_req,
        PvVkFrameHeader {
            version: PVVK_VERSION,
            flags: PVVK_FLAG_REQUEST,
            seq_id: 4,
            session_id: 9999,
            payload_len: cs2.len() as u32,
        },
        &cs2,
    )
    .unwrap();
    assert!(
        router
            .dispatch_frame(&bad_sess_req, &props, &mut state, &mut backend, &mut rep2)
            .is_err()
    );

    // Abruptly close s1 and s2 -> 100% VRAM and handle reclamation.
    assert!(router.close_session(s1, &mut state, &mut backend));
    assert!(router.close_session(s2, &mut state, &mut backend));
    assert!(!router.close_session(s1, &mut state, &mut backend));
    assert_eq!(router.active_session_count(), 0);
    assert_eq!(router.total_guest_vram_bytes(), 0);
    assert_eq!(backend.slab.used_bytes(), 0);
    assert_eq!(state.live_object_count(), 0);

    // Enforce max concurrent sessions cap.
    for i in 0..PVVK_MAX_SESSIONS {
        router
            .open_session(3 + i as u32, Some(64 * 1024))
            .expect("open within cap");
    }
    assert!(router.open_session(100, Some(64 * 1024)).is_err());
}

#[test]
fn shm_present_ring_wraparound_backpressure_and_geometry_bounds() {
    assert!(ShmPresentRing::new(3, 65_536).is_err());
    assert!(ShmPresentRing::new(32, 65_536).is_err());
    assert!(ShmPresentRing::new(4, 1024).is_err());

    let mut ring = ShmPresentRing::new(4, 128 * 1024).expect("valid ring");
    let base = ShmPresentSlot {
        frame_seq: 1,
        shm_offset: 0,
        width: 64,
        height: 48,
        stride_bytes: 256,
        format_fourcc: 0x3432_5241,
        flags: 0,
    };
    // Invalid geometry / bounds rejected cleanly.
    assert!(
        ring.try_enqueue(ShmPresentSlot { width: 0, ..base })
            .is_err()
    );
    assert!(
        ring.try_enqueue(ShmPresentSlot {
            stride_bytes: 255,
            ..base
        })
        .is_err()
    );
    assert!(
        ring.try_enqueue(ShmPresentSlot {
            stride_bytes: 252,
            ..base
        })
        .is_err()
    );
    assert!(
        ring.try_enqueue(ShmPresentSlot {
            shm_offset: 128 * 1024,
            ..base
        })
        .is_err()
    );

    // Multi-lap wraparound + full backpressure check.
    for lap in 0..5u64 {
        for i in 0..4u64 {
            let seq = lap * 4 + i + 1;
            ring.try_enqueue(ShmPresentSlot {
                frame_seq: seq,
                ..base
            })
            .expect("enqueue");
        }
        assert!(ring.try_enqueue(base).is_err());
        assert_eq!(ring.dropped_full(), lap + 1);
        for i in 0..4u64 {
            let expected = lap * 4 + i + 1;
            assert_eq!(ring.try_dequeue().unwrap().frame_seq, expected);
        }
        assert!(ring.is_empty());
    }
}

#[test]
fn overlay9p_snapshot_restore_plan_and_validation() {
    let base = Overlay9pCacheConfig {
        mount_tag: String::from("cranos-cache"),
        msize_bytes: 512 * 1024,
        lower_dir: String::from("/ro/toolchain"),
        cache_mount_dir: String::from("/mnt/cache"),
        merged_dir: String::from("/work"),
        post_init_snapshot_restore: true,
        snapshot_epoch: 2,
        host_cache_generation: 7,
    };
    let plan = plan_overlay9p_snapshot_restore(&base).expect("valid snapshot restore plan");
    assert!(plan.must_remount_after_restore);
    assert!(plan.must_drop_guest_dentry_cache);
    assert_eq!(plan.effective_cache_generation, 8);
    assert!(plan.ninep_mount_opts.contains("cache=none"));
    assert!(
        plan.overlay_mount_opts
            .contains("upperdir=/mnt/cache/upper")
    );

    // Cold boot without snapshot restore uses cache=loose and no forced remount.
    let cold = Overlay9pCacheConfig {
        post_init_snapshot_restore: false,
        ..base.clone()
    };
    let cold_plan = plan_overlay9p_snapshot_restore(&cold).expect("cold boot plan");
    assert!(!cold_plan.must_remount_after_restore);
    assert!(cold_plan.ninep_mount_opts.contains("cache=loose"));

    // Reject invalid tag, out-of-range msize, traversal, comma injection, and duplicate paths.
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            mount_tag: String::from("bad/tag"),
            ..base.clone()
        })
        .is_err()
    );
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            msize_bytes: NINEP_MIN_MSIZE - 1,
            ..base.clone()
        })
        .is_err()
    );
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            msize_bytes: NINEP_MAX_MSIZE + 1,
            ..base.clone()
        })
        .is_err()
    );
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            lower_dir: String::from("/ro/../etc"),
            ..base.clone()
        })
        .is_err()
    );
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            merged_dir: String::from("/work,suid"),
            ..base.clone()
        })
        .is_err()
    );
    assert!(
        plan_overlay9p_snapshot_restore(&Overlay9pCacheConfig {
            merged_dir: String::from("/mnt/cache"),
            ..base
        })
        .is_err()
    );
}

#[test]
fn selftest_and_json_formatters_pass() {
    let report = run_pv_vulkan_vsock_selftest(96 * 1024 * 1024, 5 * 1024 * 1024 * 1024, true);
    assert!(report.ok, "{report:?}");
    assert_eq!(report.vsock_port, PVVK_VSOCK_PORT);
    assert_eq!(report.sessions_opened, 2);
    assert_eq!(report.frames_dispatched, 2);
    assert_eq!(report.commands_executed, 16);
    assert_eq!(report.presents_completed, 1);
    assert_eq!(report.quota_denials, 1);
    assert!(report.vram_reclaimed_ok);
    assert_eq!(report.live_objects_after, 0);
    assert!(report.shm_ring_ok);
    assert!(report.overlay9p_ok);

    let mut json = String::new();
    write_pv_vulkan_selftest_json_into(&mut json, &report);
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"protocol\":\"PVVK\""));
    assert!(json.contains("\"vram_reclaimed_ok\":true"));

    let mut st = String::new();
    write_pv_vulkan_status_json_into(&mut st, "Shared", 96 * 1024 * 1024, true, false);
    assert!(st.contains("\"coexists_with_llm\":true"));
    assert!(st.contains("\"chunk_deadline_us\":4000"));
}
