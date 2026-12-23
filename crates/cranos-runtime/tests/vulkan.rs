use cranos_runtime::vulkan::{
    BandPresentOutcome, ClippedPresentRect, CommandBuffer, CompositeDestination, DisplayRect,
    PhysicalDeviceProperties, RecordedCmd, StereoSwapchain, SurfacePresentPlan, SurfaceSlotTable,
    SwapchainSurfaceTarget, VK_API_VERSION_1_2, VK_BUFFER_USAGE_TRANSFER_DST,
    VK_BUFFER_USAGE_TRANSFER_SRC, VK_BUFFER_USAGE_VERTEX_BUFFER, VK_IMAGE_USAGE_COLOR_ATTACHMENT,
    VK_IMAGE_USAGE_TRANSFER_SRC, VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, VN_CMD_ALLOCATE_MEMORY,
    VN_CMD_BIND_BUFFER_MEMORY, VN_CMD_CREATE_BUFFER, VN_CMD_CREATE_DEVICE, VN_CMD_CREATE_INSTANCE,
    VN_CMD_CREATE_SWAPCHAIN_KHR, VN_CMD_DESTROY_SWAPCHAIN_KHR, VN_CMD_DEVICE_WAIT_IDLE,
    VN_CMD_ENUMERATE_PHYSICAL_DEVICES, VN_CMD_FLAG_GENERATE_REPLY,
    VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES, VN_CMD_QUEUE_PRESENT_KHR, VenusBackend, VenusCommand,
    VenusPresentOp, VenusSession, VkAttachmentLoadOp, VkDeviceMemory, VkFormat, VkPipeline,
    VkPipelineBindPoint, VkResult, VramBlock, VramSlab, VramSubAllocator, VulkanDeviceState,
    compute_clipped_present_rects, decode_venus_replies, decode_venus_stream, encode_venus_command,
    encode_venus_reply, execute_direct_dma_bands, execute_venus_session, plan_composite_rects,
    plan_present_subrects, plan_surface_present, teardown_venus_session,
};

#[test]
fn vulkan_device_tracks_memory_buffers_images_and_timeline_semaphores() {
    let props = PhysicalDeviceProperties::turing_tu106m(7952 << 20, 256 << 20);
    assert_eq!(props.sm_version, 75);
    assert_eq!(props.api_version, VK_API_VERSION_1_2);

    let mut dev = VulkanDeviceState::new();
    let mem = dev.register_memory(1 << 20, 0, 0x1_0000_0000).unwrap();
    let buf = dev
        .create_buffer(4096, VK_BUFFER_USAGE_VERTEX_BUFFER | VK_BUFFER_USAGE_TRANSFER_SRC)
        .unwrap();
    let va = dev.bind_buffer_memory(buf, mem, 0x1000).unwrap();
    assert_eq!(va, 0x1_0000_1000);
    assert_eq!(dev.buffer_gpu_va(buf), Some((0x1_0000_1000, 4096)));

    // Out-of-bounds bind must fail cleanly.
    let big = dev.create_buffer(2 << 20, VK_BUFFER_USAGE_TRANSFER_DST).unwrap();
    assert_eq!(
        dev.bind_buffer_memory(big, mem, 0),
        Err(VkResult::ErrorOutOfDeviceMemory)
    );
    assert!(dev.destroy_buffer(big));

    let img = dev
        .create_image(
            256,
            256,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
        )
        .unwrap();
    let img_sz = dev.image_byte_size(img).unwrap();
    assert_eq!(img_sz, 256 * 256 * 4);
    let img_va = dev.bind_image_memory(img, mem, 0x1_0000).unwrap();
    assert_eq!(img_va, 0x1_0001_0000);

    let sem = dev.create_semaphore(0);
    dev.signal_semaphore(sem, 1).unwrap();
    dev.signal_semaphore(sem, 5).unwrap();
    assert_eq!(dev.semaphore_value(sem), Some(5));
    // Non-monotonic timeline signal must be rejected.
    assert_eq!(dev.signal_semaphore(sem, 4), Err(VkResult::ErrorDeviceLost));

    let mut cb = CommandBuffer::new();
    cb.begin();
    cb.push(RecordedCmd::BeginRenderPass {
        color_image: img,
        load_op: VkAttachmentLoadOp::Clear,
        clear_rgba: [0.06, 0.09, 0.18, 1.0],
        width: 256,
        height: 256,
        depth_image: None,
        clear_depth: None,
    })
    .unwrap();
    cb.push(RecordedCmd::BindPipeline {
        bind_point: VkPipelineBindPoint::Graphics,
        pipeline: VkPipeline(1),
    })
    .unwrap();
    cb.push(RecordedCmd::BindIndexBuffer {
        buffer: buf,
        offset: 0,
        is_u32: false,
    })
    .unwrap();
    cb.push(RecordedCmd::DrawIndexed {
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    })
    .unwrap();
    cb.push(RecordedCmd::EndRenderPass).unwrap();
    cb.end().unwrap();
    assert_eq!(cb.cmds.len(), 5);

    let sampler = dev.create_sampler(true, true);
    let ds = dev.create_descriptor_set(Some((2, buf, 0, 256)), Some((img, sampler)));
    let img2 = dev
        .create_image(
            256,
            256,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
        )
        .unwrap();
    let sc = dev
        .create_swapchain(256, 256, VkFormat::R8G8B8A8Unorm, vec![img, img2])
        .unwrap();
    let (i0, h0) = dev.acquire_next_image(sc).unwrap();
    let (i1, h1) = dev.acquire_next_image(sc).unwrap();
    let (i2, h2) = dev.acquire_next_image(sc).unwrap();
    assert_eq!((i0, h0), (0, img));
    assert_eq!((i1, h1), (1, img2));
    assert_eq!((i2, h2), (0, img));
    assert_eq!(dev.record_swapchain_present(sc, i0).unwrap(), img);
    assert_eq!(dev.record_swapchain_present(sc, i1).unwrap(), img2);
    assert_eq!(dev.swapchains.get(&sc).unwrap().presents, 2);

    assert!(dev.destroy_swapchain(sc));
    assert!(dev.destroy_descriptor_set(ds));
    assert!(dev.destroy_sampler(sampler));
    assert!(dev.destroy_semaphore(sem));
    assert!(dev.destroy_image(img2));
    assert!(dev.destroy_image(img));
    assert!(dev.destroy_buffer(buf));
    assert!(dev.free_memory(mem));
    assert_eq!(dev.live_object_count(), 0);
}

#[test]
fn venus_command_stream_and_replies_round_trip_and_reject_corrupt_streams() {
    let mut cs = Vec::new();
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: VK_API_VERSION_1_2,
        },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::EnumeratePhysicalDevices { instance_id: 1 },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 10 },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateDevice {
            phys_dev_id: 10,
            device_id: 20,
        },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AllocateMemory {
            device_id: 20,
            memory_id: 30,
            size_bytes: 65536,
            memory_type_index: 0,
        },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateBuffer {
            device_id: 20,
            buffer_id: 40,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::BindBufferMemory {
            device_id: 20,
            buffer_id: 40,
            memory_id: 30,
            offset: 0,
        },
    );
    encode_venus_command(
        &mut cs,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::DeviceWaitIdle { device_id: 20 },
    );

    let decoded = decode_venus_stream(&cs).unwrap();
    assert_eq!(decoded.len(), 8);
    assert_eq!(decoded[0].cmd_type, VN_CMD_CREATE_INSTANCE);
    assert_eq!(decoded[1].cmd_type, VN_CMD_ENUMERATE_PHYSICAL_DEVICES);
    assert_eq!(decoded[2].cmd_type, VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES);
    assert_eq!(decoded[3].cmd_type, VN_CMD_CREATE_DEVICE);
    assert_eq!(decoded[4].cmd_type, VN_CMD_ALLOCATE_MEMORY);
    assert_eq!(decoded[5].cmd_type, VN_CMD_CREATE_BUFFER);
    assert_eq!(decoded[6].cmd_type, VN_CMD_BIND_BUFFER_MEMORY);
    assert_eq!(decoded[7].cmd_type, VN_CMD_DEVICE_WAIT_IDLE);

    // Reply encoding/decoding roundtrip.
    let mut replies = Vec::new();
    encode_venus_reply(&mut replies, VN_CMD_CREATE_INSTANCE, VkResult::Success, &[]);
    encode_venus_reply(
        &mut replies,
        VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES,
        VkResult::Success,
        &[VK_API_VERSION_1_2, 0x10DE, 0x1F10, 75],
    );
    let parsed = decode_venus_replies(&replies).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0], (VN_CMD_CREATE_INSTANCE, 0, vec![]));
    assert_eq!(
        parsed[1],
        (
            VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES,
            0,
            vec![VK_API_VERSION_1_2, 0x10DE, 0x1F10, 75]
        )
    );

    // Unaligned, truncated, and unknown opcode streams must fail cleanly.
    assert!(decode_venus_stream(&cs[..cs.len() - 1]).is_err());
    assert!(decode_venus_stream(&cs[..4]).is_err());
    let mut bad = Vec::new();
    bad.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    bad.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode_venus_stream(&bad).is_err());
}

#[test]
fn vram_sub_allocator_aligns_coalesces_and_rejects_invalid_frees() {
    let cap = 256 * 1024;
    let mut vram = VramSubAllocator::new(cap);
    assert_eq!(vram.capacity(), cap);
    assert_eq!(vram.used_bytes(), 0);
    assert_eq!(vram.free_bytes(), cap);
    assert_eq!(vram.free_block_count(), 1);

    let a = vram.alloc(4096, 4096).unwrap();
    let b = vram.alloc(8192, 4096).unwrap();
    let c = vram.alloc(65536, 65536).unwrap();
    assert!(vram.alloc(0, 4096).is_none());
    let small = vram.alloc(100, 256).unwrap();
    assert_eq!(small.size, 256);
    vram.free(small).unwrap();
    assert_eq!(a.offset % 4096, 0);
    assert_eq!(b.offset % 4096, 0);
    assert_eq!(c.offset % 65536, 0);
    assert!(a.offset + a.size <= b.offset);
    assert!(b.offset + b.size <= c.offset);

    // Exhaustion returns None without perturbing existing accounting.
    let used_before_oom = vram.used_bytes();
    assert!(vram.alloc(cap, 4096).is_none());
    assert_eq!(vram.used_bytes(), used_before_oom);

    // Free in middle -> left -> right order to exercise standalone, left-merge, right-merge, and
    // two-sided coalescing back into a single full-capacity free block.
    vram.free(b).unwrap();
    assert_eq!(vram.free(b), Err(VkResult::ErrorDeviceLost));
    assert_eq!(
        vram.free(VramBlock {
            offset: b.offset + 256,
            size: 512,
        }),
        Err(VkResult::ErrorDeviceLost)
    );
    assert_eq!(
        vram.free(VramBlock { offset: 0, size: 0 }),
        Err(VkResult::ErrorOutOfDeviceMemory)
    );
    assert_eq!(
        vram.free(VramBlock {
            offset: cap,
            size: 256,
        }),
        Err(VkResult::ErrorOutOfDeviceMemory)
    );

    vram.free(a).unwrap();
    vram.free(c).unwrap();
    assert_eq!(vram.used_bytes(), 0);
    assert_eq!(vram.free_bytes(), cap);
    assert_eq!(vram.free_block_count(), 1);
    assert_eq!(vram.largest_free_block(), cap);

    // Full-capacity allocation succeeds immediately after coalescing.
    let whole = vram.alloc(cap, 4096).unwrap();
    assert_eq!(whole, VramBlock { offset: 0, size: cap });
    vram.free(whole).unwrap();
    assert_eq!(vram.used_bytes(), 0);
}

#[test]
fn padded_source_negative_origin_and_foreground_occlusion_preserve_pixels() {
    const SRC_W: u32 = 641;
    const SRC_H: u32 = 480;
    const PITCH_PX: u32 = 672;
    const PITCH_BYTES: u32 = PITCH_PX * 4;
    const DST_W: u32 = 800;
    const DST_H: u32 = 600;
    const FG_PIXEL: u32 = 0xCAFE_BABE;
    const BG_PIXEL: u32 = 0x1122_3344;
    const PAD_POISON: u32 = 0xDEAD_BEEF;

    let mut dev = VulkanDeviceState::new();
    // Reject pitches narrower than width*bpp or not pixel-aligned.
    assert_eq!(
        dev.create_image_with_pitch(
            SRC_W,
            SRC_H,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT,
            SRC_W * 4 - 4,
        ),
        Err(VkResult::ErrorFormatNotSupported)
    );
    assert_eq!(
        dev.create_image_with_pitch(
            SRC_W,
            SRC_H,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT,
            PITCH_BYTES + 2,
        ),
        Err(VkResult::ErrorFormatNotSupported)
    );

    let img = dev
        .create_image_with_pitch(
            SRC_W,
            SRC_H,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
            PITCH_BYTES,
        )
        .unwrap();
    let img_bytes = dev.image_byte_size(img).unwrap();
    assert_eq!(img_bytes, u64::from(PITCH_BYTES) * u64::from(SRC_H));
    let mem = dev.register_memory(img_bytes, 0, 0x2000_0000).unwrap();
    dev.bind_image_memory(img, mem, 0).unwrap();
    let (src_va, desc) = dev.image_gpu_va(img).unwrap();
    assert_eq!(desc.pitch_bytes, PITCH_BYTES);
    assert_eq!(desc.pitch_pixels(), Some(PITCH_PX));

    // Lower app at negative origin (-21, -13), bisected across the middle by an opaque foreground
    // window covering y in [150, 250).
    let fg_rect = DisplayRect {
        x: 0,
        y: 150,
        width: DST_W,
        height: 100,
    };
    let target = SwapchainSurfaceTarget::direct(-21, -13, DST_W, DST_H)
        .with_occluders(vec![fg_rect]);

    let present_calls = plan_present_subrects(src_va, desc, &target).unwrap();
    let composite_calls = plan_composite_rects(src_va, desc, &target).unwrap();
    assert_eq!(present_calls.len(), 2);
    assert_eq!(composite_calls.len(), 2);

    // Region 0 (above foreground): dst (0, 0, 620x150) <- src (21, 13)
    assert_eq!(present_calls[0].src_stride_bytes, PITCH_BYTES);
    assert_eq!(present_calls[0].src_x, 21);
    assert_eq!(present_calls[0].src_y, 13);
    assert_eq!(present_calls[0].dst_x, 0);
    assert_eq!(present_calls[0].dst_y, 0);
    assert_eq!(present_calls[0].width, 620);
    assert_eq!(present_calls[0].height, 150);
    assert_eq!(
        present_calls[0].sub_src_va(),
        src_va + 13 * u64::from(PITCH_BYTES) + 21 * 4
    );

    // Region 1 (below foreground): dst (0, 250, 620x217) <- src (21, 263)
    assert_eq!(present_calls[1].src_stride_bytes, PITCH_BYTES);
    assert_eq!(present_calls[1].src_x, 21);
    assert_eq!(present_calls[1].src_y, 263);
    assert_eq!(present_calls[1].dst_x, 0);
    assert_eq!(present_calls[1].dst_y, 250);
    assert_eq!(present_calls[1].width, 620);
    assert_eq!(present_calls[1].height, 217);
    assert_eq!(
        present_calls[1].sub_src_va(),
        src_va + 263 * u64::from(PITCH_BYTES) + 21 * 4
    );

    // Composite path must take pitch in pixels (672), while direct DMA takes stride in bytes (2688).
    for (p, c) in present_calls.iter().zip(composite_calls.iter()) {
        assert_eq!(c.src_pitch_px, PITCH_PX);
        assert_eq!(p.src_stride_bytes, c.src_pitch_px * 4);
        assert_eq!((c.src_x, c.src_y, c.dst_x, c.dst_y, c.width, c.height), (p.src_x, p.src_y, p.dst_x, p.dst_y, p.width, p.height));
    }

    // Build a padded source buffer with unique per-pixel tags and poison bytes in padding columns.
    let mut src_vram = vec![0u8; img_bytes as usize];
    for y in 0..SRC_H {
        for x in 0..PITCH_PX {
            let px = if x < SRC_W {
                0xFF00_0000 | ((y & 0xFFF) << 12) | (x & 0xFFF)
            } else {
                PAD_POISON
            };
            let off = (y * PITCH_BYTES + x * 4) as usize;
            src_vram[off..off + 4].copy_from_slice(&px.to_le_bytes());
        }
    }

    let make_fb = || {
        let mut fb = vec![BG_PIXEL; (DST_W * DST_H) as usize];
        for y in fg_rect.y as u32..(fg_rect.y as u32 + fg_rect.height) {
            for x in fg_rect.x as u32..(fg_rect.x as u32 + fg_rect.width) {
                fb[(y * DST_W + x) as usize] = FG_PIXEL;
            }
        }
        fb
    };

    // Execute byte-stride DMA model (`present_vram_subrect` semantics).
    let mut fb_present = make_fb();
    for call in &present_calls {
        let base_off = (call.sub_src_va() - src_va) as usize;
        for row in 0..call.height {
            let src_row = base_off + (row * call.src_stride_bytes) as usize;
            let dst_row = ((call.dst_y + row) * DST_W + call.dst_x) as usize;
            for col in 0..call.width as usize {
                let s = src_row + col * 4;
                fb_present[dst_row + col] =
                    u32::from_le_bytes([src_vram[s], src_vram[s + 1], src_vram[s + 2], src_vram[s + 3]]);
            }
        }
    }

    // Execute pixel-stride GPU composite model (`composite_vram_rect` semantics).
    let mut fb_composite = make_fb();
    for call in &composite_calls {
        for row in 0..call.height {
            let src_y = call.src_y + row;
            let dst_row = ((call.dst_y + row) * DST_W + call.dst_x) as usize;
            for col in 0..call.width {
                let src_px_idx = (src_y * call.src_pitch_px + call.src_x + col) as usize;
                let s = src_px_idx * 4;
                fb_composite[dst_row + col as usize] =
                    u32::from_le_bytes([src_vram[s], src_vram[s + 1], src_vram[s + 2], src_vram[s + 3]]);
            }
        }
    }

    assert_eq!(fb_present, fb_composite);
    for y in 0..DST_H {
        for x in 0..DST_W {
            let got = fb_present[(y * DST_W + x) as usize];
            assert_ne!(got, PAD_POISON, "padding column leaked at ({x}, {y})");
            if (150..250).contains(&y) {
                assert_eq!(got, FG_PIXEL, "foreground window overwritten at ({x}, {y})");
            } else if x < 620 && y < 467 {
                let sx = x + 21;
                let sy = y + 13;
                let want = 0xFF00_0000 | ((sy & 0xFFF) << 12) | (sx & 0xFFF);
                assert_eq!(got, want, "mismatched visible pixel at ({x}, {y})");
            } else {
                assert_eq!(got, BG_PIXEL, "background corrupted at ({x}, {y})");
            }
        }
    }

    // Interior foreground window leaves 4 non-overlapping visible regions; full cover leaves 0.
    let island = SwapchainSurfaceTarget::direct(100, 100, 1920, 1080).with_occluders(vec![
        DisplayRect {
            x: 200,
            y: 200,
            width: 100,
            height: 100,
        },
    ]);
    let island_rects = compute_clipped_present_rects(400, 300, &island);
    assert_eq!(
        island_rects,
        vec![
            ClippedPresentRect { src_x: 0, src_y: 0, dst_x: 100, dst_y: 100, width: 400, height: 100 },
            ClippedPresentRect { src_x: 0, src_y: 100, dst_x: 100, dst_y: 200, width: 100, height: 100 },
            ClippedPresentRect { src_x: 200, src_y: 100, dst_x: 300, dst_y: 200, width: 200, height: 100 },
            ClippedPresentRect { src_x: 0, src_y: 200, dst_x: 100, dst_y: 300, width: 400, height: 100 },
        ]
    );
    let fully_occluded = SwapchainSurfaceTarget::direct(100, 100, 1920, 1080).with_occluders(vec![
        DisplayRect {
            x: 50,
            y: 50,
            width: 600,
            height: 500,
        },
    ]);
    assert!(compute_clipped_present_rects(400, 300, &fully_occluded).is_empty());

    let mut hidden = SwapchainSurfaceTarget::direct(0, 0, 1920, 1080);
    hidden.visible = false;
    assert!(compute_clipped_present_rects(400, 300, &hidden).is_empty());
    let mut zero_alpha = SwapchainSurfaceTarget::direct(0, 0, 1920, 1080);
    zero_alpha.opacity = 0;
    assert!(compute_clipped_present_rects(400, 300, &zero_alpha).is_empty());
    assert!(
        compute_clipped_present_rects(400, 300, &SwapchainSurfaceTarget::direct(-500, 0, 1920, 1080))
            .is_empty()
    );

    // Non-4bpp image format cannot be presented through 32-bit scanout/composite kernels.
    let r8 = dev
        .create_image(64, 64, VkFormat::R8Unorm, VK_IMAGE_USAGE_COLOR_ATTACHMENT)
        .unwrap();
    let r8_desc = *dev.images.get(&r8).unwrap();
    assert_eq!(
        plan_present_subrects(src_va, r8_desc, &SwapchainSurfaceTarget::direct(0, 0, 800, 600)),
        Err(VkResult::ErrorFormatNotSupported)
    );
    assert_eq!(
        plan_composite_rects(src_va, r8_desc, &SwapchainSurfaceTarget::direct(0, 0, 800, 600)),
        Err(VkResult::ErrorFormatNotSupported)
    );
}

struct TestVramHost {
    props: PhysicalDeviceProperties,
    state: VulkanDeviceState,
    vram: VramSlab,
}

struct TestVenusBackend<'a> {
    vram: &'a mut VramSlab,
    presents: &'a mut Vec<VenusPresentOp>,
}

impl VenusBackend for TestVenusBackend<'_> {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        self.vram.alloc(state, size_bytes, align)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        let _ = self.vram.free(state, memory);
    }

    fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
        self.presents.push(op);
        Ok(self.presents.len() as u64)
    }
}

impl TestVramHost {
    fn new(capacity: u64) -> Self {
        Self {
            props: PhysicalDeviceProperties::turing_tu106m(capacity, 64 << 20),
            state: VulkanDeviceState::new(),
            vram: VramSlab::new(0x1_0000_0000, capacity),
        }
    }

    fn exec(
        &mut self,
        session: &mut VenusSession,
        stream: &[u8],
        presents: &mut Vec<VenusPresentOp>,
    ) -> Vec<(u32, i32, Vec<u32>)> {
        let mut backend = TestVenusBackend {
            vram: &mut self.vram,
            presents,
        };
        let (_, reply_bytes) =
            execute_venus_session(&self.props, &mut self.state, session, stream, &mut backend)
                .unwrap();
        decode_venus_replies(&reply_bytes).unwrap()
    }

    fn teardown(&mut self, session: &mut VenusSession) {
        let mut ignored = Vec::new();
        let mut backend = TestVenusBackend {
            vram: &mut self.vram,
            presents: &mut ignored,
        };
        teardown_venus_session(&mut self.state, session, &mut backend);
    }
}

#[test]
fn venus_session_close_between_acquire_and_present_and_slot_reuse_never_paint_new_window() {
    let mut host = TestVramHost::new(8 << 20);
    let mut session = VenusSession::new();
    let mut presents = Vec::new();

    // Window A opens in slot 7 with an opaque foreground bar across its middle.
    let binding_a = session.open_surface_slot(
        7,
        SwapchainSurfaceTarget::direct(40, 20, 1920, 1080).with_occluders(vec![DisplayRect {
            x: 0,
            y: 120,
            width: 1920,
            height: 60,
        }]),
    );
    session.bind_swapchain_surface(100, binding_a);

    // Batch 1: create swapchain A (2 images, 320x240), acquire image 0, present while live.
    let mut b1 = Vec::new();
    for cmd in [
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 100,
            width: 320,
            height: 240,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
        VenusCommand::AcquireNextImageKhr {
            device_id: 1,
            swapchain_id: 100,
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 100,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    ] {
        encode_venus_command(&mut b1, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let r1 = host.exec(&mut session, &b1, &mut presents);
    assert_eq!(r1[0], (VN_CMD_CREATE_SWAPCHAIN_KHR, 0, vec![2]));
    assert_eq!(r1[1], (VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, 0, vec![0]));
    assert_eq!(r1[2].0, VN_CMD_QUEUE_PRESENT_KHR);
    assert_eq!(r1[2].1, VkResult::Success.as_i32());
    assert_eq!(presents.len(), 1);
    assert_eq!(presents[0].binding, Some(binding_a));
    // Lower window (y=20..260) split by foreground bar (y=120..180) -> two visible regions!
    let SurfacePresentPlan::DirectDma(ref calls) = presents[0].plan else {
        panic!("expected DirectDma plan for opaque unswizzled surface");
    };
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].dst_y, 20);
    assert_eq!(calls[0].height, 100);
    assert_eq!(calls[1].dst_y, 180);
    assert_eq!(calls[1].height, 80);

    // Batch 2: Window A acquires image 1, THEN Window A closes before QueuePresentKhr arrives.
    let mut b2 = Vec::new();
    encode_venus_command(
        &mut b2,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AcquireNextImageKhr {
            device_id: 1,
            swapchain_id: 100,
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
    );
    let r2 = host.exec(&mut session, &b2, &mut presents);
    assert_eq!(r2[0], (VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, 0, vec![1]));

    assert!(session.close_surface_slot(7));

    // Late present on closed window A must fail cleanly with ErrorSurfaceLostKhr and ZERO DMA.
    let presents_before_close = host.state.total_presents;
    let mut b3 = Vec::new();
    encode_venus_command(
        &mut b3,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 100,
            image_index: 1,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    );
    encode_venus_command(
        &mut b3,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AcquireNextImageKhr {
            device_id: 1,
            swapchain_id: 100,
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
    );
    let r3 = host.exec(&mut session, &b3, &mut presents);
    assert_eq!(r3[0].1, VkResult::ErrorSurfaceLostKhr.as_i32());
    assert_eq!(r3[1].1, VkResult::ErrorSurfaceLostKhr.as_i32());
    assert_eq!(presents.len(), 1);
    assert_eq!(host.state.total_presents, presents_before_close);

    // Window B opens and REUSES slot 7 with a higher monotonic generation.
    let binding_b = session.open_surface_slot(7, SwapchainSurfaceTarget::direct(500, 300, 1920, 1080));
    assert_eq!(binding_b.slot_id, binding_a.slot_id);
    assert!(binding_b.generation > binding_a.generation);
    // Stale binding_a must not be able to update or close Window B's slot.
    assert!(!session.update_surface_slot(binding_a, SwapchainSurfaceTarget::direct(0, 0, 1920, 1080)));
    assert!(!session.close_surface_binding(binding_a));
    session.bind_swapchain_surface(200, binding_b);

    // Window A sends another late frame on swapchain 100 while Window B owns slot 7:
    // MUST NOT paint Window B! Then Window B creates, acquires, and presents swapchain 200.
    let mut b4 = Vec::new();
    for cmd in [
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 100,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 200,
            width: 256,
            height: 256,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
        VenusCommand::AcquireNextImageKhr {
            device_id: 1,
            swapchain_id: 200,
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 200,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    ] {
        encode_venus_command(&mut b4, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let r4 = host.exec(&mut session, &b4, &mut presents);
    assert_eq!(r4[0].1, VkResult::ErrorSurfaceLostKhr.as_i32());
    assert_eq!(r4[1], (VN_CMD_CREATE_SWAPCHAIN_KHR, 0, vec![2]));
    assert_eq!(r4[2], (VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, 0, vec![0]));
    assert_eq!(r4[3].1, VkResult::Success.as_i32());
    assert_eq!(presents.len(), 2);
    assert_eq!(presents[1].swapchain_id, 200);
    assert_eq!(presents[1].binding, Some(binding_b));
    let SurfacePresentPlan::DirectDma(ref b_calls) = presents[1].plan else {
        panic!("expected DirectDma plan for Window B");
    };
    assert_eq!(b_calls.len(), 1);
    assert_eq!(b_calls[0].dst_x, 500);
    assert_eq!(b_calls[0].dst_y, 300);

    // Explicit destroy + session teardown reclaim 100% of VRAM and handles.
    let mut b5 = Vec::new();
    encode_venus_command(
        &mut b5,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::DestroySwapchainKhr {
            device_id: 1,
            swapchain_id: 100,
        },
    );
    let r5 = host.exec(&mut session, &b5, &mut presents);
    assert_eq!(r5[0], (VN_CMD_DESTROY_SWAPCHAIN_KHR, 0, vec![]));
    host.teardown(&mut session);
    assert_eq!(host.vram.used_bytes(), 0);
    assert_eq!(host.vram.free_block_count(), 1);
    assert_eq!(host.vram.largest_free_block(), host.vram.capacity());
    assert_eq!(host.state.live_object_count(), 0);
    assert_eq!(session.live_handle_count(), 0);
}

#[test]
fn failed_third_swapchain_allocation_rolls_back_first_two_buffers() {
    // One 256x256 RGBA8 image takes 256 KiB; give slab room for 2 images + 4 KiB slack (< 3 images).
    let slab_cap = 2 * 256 * 1024 + 4096;
    let mut host = TestVramHost::new(slab_cap);
    let mut session = VenusSession::new();
    let mut presents = Vec::new();

    let mut fail_stream = Vec::new();
    encode_venus_command(
        &mut fail_stream,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 77,
            width: 256,
            height: 256,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 3,
        },
    );
    let replies = host.exec(&mut session, &fail_stream, &mut presents);
    assert_eq!(
        replies[0],
        (
            VN_CMD_CREATE_SWAPCHAIN_KHR,
            VkResult::ErrorOutOfDeviceMemory.as_i32(),
            vec![]
        )
    );
    // First two buffers must have been completely rolled back and coalesced.
    assert_eq!(host.vram.used_bytes(), 0);
    assert_eq!(host.vram.free_block_count(), 1);
    assert_eq!(host.vram.largest_free_block(), slab_cap);
    assert_eq!(host.state.live_object_count(), 0);
    assert_eq!(session.live_handle_count(), 0);

    // Immediately creating a 2-image swapchain on the same slab succeeds, proving full recovery.
    let mut ok_stream = Vec::new();
    encode_venus_command(
        &mut ok_stream,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 77,
            width: 256,
            height: 256,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
    );
    let ok_replies = host.exec(&mut session, &ok_stream, &mut presents);
    assert_eq!(ok_replies[0], (VN_CMD_CREATE_SWAPCHAIN_KHR, 0, vec![2]));
    assert_eq!(host.vram.used_bytes(), 2 * 256 * 1024);

    host.teardown(&mut session);
    assert_eq!(host.vram.used_bytes(), 0);
    assert_eq!(host.vram.free_block_count(), 1);
    assert_eq!(host.state.live_object_count(), 0);
}

#[test]
fn venus_session_timeline_wait_and_abrupt_teardown_reclaim_all_resources() {
    let mut host = TestVramHost::new(4 << 20);
    let mut session = VenusSession::new();
    let mut presents = Vec::new();

    let mut b1 = Vec::new();
    for cmd in [
        VenusCommand::AllocateMemory {
            device_id: 1,
            memory_id: 10,
            size_bytes: 65536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 1,
            buffer_id: 11,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
        VenusCommand::BindBufferMemory {
            device_id: 1,
            buffer_id: 11,
            memory_id: 10,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 1,
            semaphore_id: 20,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 1,
            fence_id: 21,
            signaled: false,
        },
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 30,
            width: 128,
            height: 128,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
        // Present before timeline semaphore reaches 3 must return NotReady without presenting.
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 30,
            image_index: 0,
            wait_semaphore_id: 20,
            wait_value: 3,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 21,
            signal_semaphore_id: 20,
            signal_value: 3,
        },
        VenusCommand::WaitForFences {
            device_id: 1,
            fence_id: 21,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 30,
            image_index: 0,
            wait_semaphore_id: 20,
            wait_value: 3,
        },
    ] {
        encode_venus_command(&mut b1, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let replies = host.exec(&mut session, &b1, &mut presents);
    assert_eq!(replies[6].1, VkResult::NotReady.as_i32());
    assert_eq!(replies[7].1, VkResult::Success.as_i32());
    assert_eq!(replies[8].1, VkResult::Success.as_i32());
    assert_eq!(replies[9].1, VkResult::Success.as_i32());
    assert_eq!(presents.len(), 1);
    assert!(host.vram.used_bytes() > 0);

    // Abrupt client disconnect (no destroy commands sent) must reclaim every handle and VRAM block.
    let mut bad_alloc = Vec::new();
    encode_venus_command(
        &mut bad_alloc,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AllocateMemory {
            device_id: 1,
            memory_id: 99,
            size_bytes: 0,
            memory_type_index: 0,
        },
    );
    encode_venus_command(
        &mut bad_alloc,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AllocateMemory {
            device_id: 1,
            memory_id: 100,
            size_bytes: 4096,
            memory_type_index: 2,
        },
    );
    let bad_replies = host.exec(&mut session, &bad_alloc, &mut presents);
    assert_eq!(bad_replies[0].1, VkResult::ErrorOutOfDeviceMemory.as_i32());
    assert_eq!(bad_replies[1].1, VkResult::ErrorOutOfDeviceMemory.as_i32());

    host.teardown(&mut session);
    assert_eq!(host.vram.used_bytes(), 0);
    assert_eq!(host.vram.free_block_count(), 1);
    assert_eq!(host.state.live_object_count(), 0);
    assert_eq!(session.live_handle_count(), 0);
}

#[test]
fn stereo_swapchain_acquires_submits_atomically_and_rejects_mismatches() {
    let mut dev = VulkanDeviceState::new();
    let make_eye = |dev: &mut VulkanDeviceState, w: u32, h: u32, bind: bool, base_va: u64| {
        let mut imgs = Vec::new();
        for i in 0..2u64 {
            let img = dev
                .create_image(
                    w,
                    h,
                    VkFormat::R8G8B8A8Unorm,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
                )
                .unwrap();
            if bind {
                let sz = dev.image_byte_size(img).unwrap();
                let mem = dev.register_memory(sz, 0, base_va + i * sz).unwrap();
                dev.bind_image_memory(img, mem, 0).unwrap();
            }
            imgs.push(img);
        }
        dev.create_swapchain(w, h, VkFormat::R8G8B8A8Unorm, imgs)
            .unwrap()
    };

    let left = make_eye(&mut dev, 256, 256, true, 0x1000_0000);
    let right = make_eye(&mut dev, 256, 256, true, 0x2000_0000);
    let mismatched = make_eye(&mut dev, 320, 256, true, 0x3000_0000);
    let unbound = make_eye(&mut dev, 256, 256, false, 0x4000_0000);

    assert_eq!(
        StereoSwapchain::new(&dev, left, left),
        Err(VkResult::ErrorInitializationFailed)
    );
    assert_eq!(
        StereoSwapchain::new(&dev, left, mismatched),
        Err(VkResult::ErrorFormatNotSupported)
    );

    let mut stereo = StereoSwapchain::new(&dev, left, right).unwrap();
    let pair = stereo.acquire_pair(&mut dev).unwrap();
    assert_eq!((pair.left_index, pair.right_index), (0, 0));
    let frame = stereo
        .submit_pair(&mut dev, pair.left_index, pair.right_index)
        .unwrap();
    assert_eq!(frame.seq, 1);
    assert_eq!(frame.left_va, 0x1000_0000);
    assert_eq!(frame.right_va, 0x2000_0000);
    assert_eq!(frame.pitch_bytes, 256 * 4);
    assert_eq!(dev.total_presents, 2);

    // Submitting against an unbound right eye must fail without advancing seq or left presents.
    let mut bad_stereo = StereoSwapchain::new(&dev, left, unbound).unwrap();
    let left_presents_before = dev.swapchains.get(&left).unwrap().presents;
    assert_eq!(
        bad_stereo.submit_pair(&mut dev, 0, 0),
        Err(VkResult::ErrorOutOfDeviceMemory)
    );
    assert_eq!(bad_stereo.next_seq, 1);
    assert_eq!(dev.swapchains.get(&left).unwrap().presents, left_presents_before);
    assert_eq!(dev.total_presents, 2);

    // Verify SurfaceSlotTable standalone lifecycle (monotonic generation across reuses).
    let mut slots = SurfaceSlotTable::new();
    let g1 = slots.open_slot(1, SwapchainSurfaceTarget::direct(0, 0, 1920, 1080));
    let g2 = slots.open_slot(1, SwapchainSurfaceTarget::direct(10, 10, 1920, 1080));
    assert!(g2.generation > g1.generation);
    assert!(slots.resolve(g1).is_none());
    assert!(slots.resolve(g2).is_some());
    assert!(!slots.close_binding(g1));
    assert!(slots.close_binding(g2));
    assert!(slots.resolve(g2).is_none());
}

#[test]
fn two_band_update_with_busy_second_band_never_records_completed_present() {
    struct BusySimBackend<'a> {
        vram: &'a mut VramSlab,
        busy_on_band: Option<usize>,
        emitted_bands: usize,
        actual_presents: u64,
        seq: u64,
    }

    impl VenusBackend for BusySimBackend<'_> {
        fn alloc_vram(
            &mut self,
            state: &mut VulkanDeviceState,
            size_bytes: u64,
            align: u64,
        ) -> Result<VkDeviceMemory, VkResult> {
            self.vram.alloc(state, size_bytes, align)
        }

        fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
            let _ = self.vram.free(state, memory);
        }

        fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
            let SurfacePresentPlan::DirectDma(calls) = op.plan else {
                return Err(VkResult::ErrorFormatNotSupported);
            };
            let mut band_idx = 0usize;
            let stats = execute_direct_dma_bands(&calls, true, self.seq, |_call, pace| {
                assert_eq!(pace, band_idx == 0);
                self.emitted_bands += 1;
                let busy = self.busy_on_band == Some(band_idx);
                band_idx += 1;
                if !busy {
                    self.seq += 1;
                }
                Ok(BandPresentOutcome {
                    elapsed_us: if busy { 0 } else { 15 },
                    skipped_busy: busy,
                    present_seq: self.seq,
                })
            })
            .map_err(|(err, _)| err)?;
            self.actual_presents += 1;
            Ok(stats.present_seq)
        }
    }

    let props = PhysicalDeviceProperties::turing_tu106m(4 << 20, 64 << 20);
    let mut state = VulkanDeviceState::new();
    let mut vram = VramSlab::new(0x1_0000_0000, 4 << 20);
    let mut session = VenusSession::new();

    // Two visible bands: lower app at (40, 20, 320x240) bisected by opaque bar (0, 120, 1920, 60).
    let bind = session.open_surface_slot(
        1,
        SwapchainSurfaceTarget::direct(40, 20, 1920, 1080).with_occluders(vec![DisplayRect {
            x: 0,
            y: 120,
            width: 1920,
            height: 60,
        }]),
    );
    session.bind_swapchain_surface(50, bind);

    let mut setup = Vec::new();
    encode_venus_command(
        &mut setup,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 50,
            width: 320,
            height: 240,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
    );
    encode_venus_command(
        &mut setup,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::AcquireNextImageKhr {
            device_id: 1,
            swapchain_id: 50,
            signal_semaphore_id: 0,
            signal_fence_id: 0,
        },
    );
    let mut backend = BusySimBackend {
        vram: &mut vram,
        busy_on_band: Some(0),
        emitted_bands: 0,
        actual_presents: 0,
        seq: 0,
    };
    let (_, setup_rep) =
        execute_venus_session(&props, &mut state, &mut session, &setup, &mut backend).unwrap();
    let setup_rep = decode_venus_replies(&setup_rep).unwrap();
    assert_eq!(setup_rep[0].1, VkResult::Success.as_i32());
    assert_eq!(setup_rep[1], (VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, 0, vec![0]));

    let mut present_stream = Vec::new();
    encode_venus_command(
        &mut present_stream,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 50,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    );

    // 1) First band busy: stops immediately without trying band 1 or recording present.
    let (_, rep0) =
        execute_venus_session(&props, &mut state, &mut session, &present_stream, &mut backend)
            .unwrap();
    let rep0 = decode_venus_replies(&rep0).unwrap();
    assert_eq!(rep0[0].1, VkResult::NotReady.as_i32());
    assert_eq!(backend.emitted_bands, 1);
    assert_eq!(backend.actual_presents, 0);
    assert_eq!(state.total_presents, 0);
    let sc_handle = session.swapchains.get(&50).unwrap().swapchain;
    assert_eq!(state.swapchains.get(&sc_handle).unwrap().presents, 0);

    // 2) Two-band update with busy second band: band 0 ran, band 1 busy -> NotReady,
    // actual_presents and record_swapchain_present must NOT advance!
    backend.busy_on_band = Some(1);
    backend.emitted_bands = 0;
    let (_, rep1) =
        execute_venus_session(&props, &mut state, &mut session, &present_stream, &mut backend)
            .unwrap();
    let rep1 = decode_venus_replies(&rep1).unwrap();
    assert_eq!(rep1[0].1, VkResult::NotReady.as_i32());
    assert_eq!(backend.emitted_bands, 2);
    assert_eq!(backend.actual_presents, 0);
    assert_eq!(state.total_presents, 0);
    assert_eq!(state.swapchains.get(&sc_handle).unwrap().presents, 0);

    // 3) Four-band island with busy second band: must abort at band 1 and never emit bands 2..3.
    let island_target =
        SwapchainSurfaceTarget::direct(40, 20, 1920, 1080).with_occluders(vec![DisplayRect {
            x: 100,
            y: 80,
            width: 80,
            height: 60,
        }]);
    assert!(session.update_surface_slot(bind, island_target));
    backend.emitted_bands = 0;
    let (_, rep_island) =
        execute_venus_session(&props, &mut state, &mut session, &present_stream, &mut backend)
            .unwrap();
    let rep_island = decode_venus_replies(&rep_island).unwrap();
    assert_eq!(rep_island[0].1, VkResult::NotReady.as_i32());
    assert_eq!(backend.emitted_bands, 2);
    assert_eq!(backend.actual_presents, 0);
    assert_eq!(state.total_presents, 0);

    // 4) Clear busy state: all 4 bands complete and present is finally recorded once.
    backend.busy_on_band = None;
    backend.emitted_bands = 0;
    let (_, rep_ok) =
        execute_venus_session(&props, &mut state, &mut session, &present_stream, &mut backend)
            .unwrap();
    let rep_ok = decode_venus_replies(&rep_ok).unwrap();
    assert_eq!(rep_ok[0].1, VkResult::Success.as_i32());
    assert_eq!(backend.emitted_bands, 4);
    assert_eq!(backend.actual_presents, 1);
    assert_eq!(state.total_presents, 1);
    assert_eq!(state.swapchains.get(&sc_handle).unwrap().presents, 1);

    teardown_venus_session(&mut state, &mut session, &mut backend);
    assert_eq!(vram.used_bytes(), 0);
    assert_eq!(state.live_object_count(), 0);
}

#[test]
fn opacity_128_foreground_with_distinct_red_and_blue_channels_routes_to_compositor() {
    const SRC_W: u32 = 641;
    const SRC_H: u32 = 120;
    const PITCH_PX: u32 = 672;
    const PITCH_BYTES: u32 = PITCH_PX * 4;
    const DST_W: u32 = 700;
    const DST_H: u32 = 200;
    const PAD_POISON: u32 = 0xDEAD_BEEF;

    // Distinct red (240) and blue (20) source foreground over blue-dominant background (20, 100, 200).
    const SRC_RGBA: [u8; 4] = [240, 40, 20, 255];
    const BG_RGBA: [u8; 4] = [20, 100, 200, 255];

    let mut dev = VulkanDeviceState::new();
    let img = dev
        .create_image_with_pitch(
            SRC_W,
            SRC_H,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
            PITCH_BYTES,
        )
        .unwrap();
    let img_bytes = dev.image_byte_size(img).unwrap();
    let mem = dev.register_memory(img_bytes, 0, 0x3000_0000).unwrap();
    dev.bind_image_memory(img, mem, 0).unwrap();
    let (src_va, desc) = dev.image_gpu_va(img).unwrap();

    // Every non-opaque, blended, RB-swizzled, or straight-alpha surface must fail plan_present_subrects
    // before any draw and route to SurfacePresentPlan::Composite instead of DirectDma.
    for (opacity, blend, swap_rb, straight_alpha) in [
        (128u8, false, false, false),
        (255u8, true, false, false),
        (255u8, false, true, false),
        (255u8, false, false, true),
        (128u8, true, true, false),
    ] {
        let mut t = SwapchainSurfaceTarget::direct(-21, -13, DST_W, DST_H);
        t.opacity = opacity;
        t.blend = blend;
        t.swap_rb = swap_rb;
        t.straight_alpha = straight_alpha;
        assert!(!t.supports_direct_dma());
        assert_eq!(
            plan_present_subrects(src_va, desc, &t),
            Err(VkResult::ErrorFormatNotSupported)
        );
        let SurfacePresentPlan::Composite(calls) = plan_surface_present(src_va, desc, &t).unwrap()
        else {
            panic!("expected Composite plan for opacity={opacity} blend={blend} swap_rb={swap_rb}");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].src_pitch_px, PITCH_PX);
        assert_eq!(calls[0].opacity, opacity);
        assert_eq!(calls[0].blend, blend);
        assert_eq!(calls[0].swap_rb, swap_rb);
    }

    // Build padded source buffer with distinct R=240, G=40, B=20 and poison in padding columns.
    let mut src_vram = vec![0u8; img_bytes as usize];
    let src_px = u32::from_le_bytes(SRC_RGBA);
    for y in 0..SRC_H {
        for x in 0..PITCH_PX {
            let px = if x < SRC_W { src_px } else { PAD_POISON };
            let off = (y * PITCH_BYTES + x * 4) as usize;
            src_vram[off..off + 4].copy_from_slice(&px.to_le_bytes());
        }
    }

    let composite_sw = |swap_rb: bool| -> Vec<[u8; 4]> {
        let mut t = SwapchainSurfaceTarget::direct(-21, -13, DST_W, DST_H);
        t.opacity = 128;
        t.blend = true;
        t.swap_rb = swap_rb;
        let SurfacePresentPlan::Composite(calls) = plan_surface_present(src_va, desc, &t).unwrap()
        else {
            panic!("expected Composite plan");
        };
        let mut fb = vec![BG_RGBA; (DST_W * DST_H) as usize];
        for call in &calls {
            for row in 0..call.height {
                for col in 0..call.width {
                    let s_idx = ((call.src_y + row) * call.src_pitch_px + call.src_x + col) as usize;
                    let s_off = s_idx * 4;
                    let raw = [
                        src_vram[s_off],
                        src_vram[s_off + 1],
                        src_vram[s_off + 2],
                        src_vram[s_off + 3],
                    ];
                    assert_ne!(u32::from_le_bytes(raw), PAD_POISON);
                    let (sr, sg, sb, sa) = if call.swap_rb {
                        (raw[2], raw[1], raw[0], raw[3])
                    } else {
                        (raw[0], raw[1], raw[2], raw[3])
                    };
                    let eff_a = (u32::from(sa) * u32::from(call.opacity) + 127) / 255;
                    let inv_a = 255 - eff_a;
                    let d_idx = ((call.dst_y + row) * DST_W + call.dst_x + col) as usize;
                    let dst = fb[d_idx];
                    fb[d_idx] = [
                        ((u32::from(sr) * eff_a + u32::from(dst[0]) * inv_a + 127) / 255) as u8,
                        ((u32::from(sg) * eff_a + u32::from(dst[1]) * inv_a + 127) / 255) as u8,
                        ((u32::from(sb) * eff_a + u32::from(dst[2]) * inv_a + 127) / 255) as u8,
                        255,
                    ];
                }
            }
        }
        fb
    };

    // Unswizzled opacity-128 foreground blends R=240 over R=20 -> 130 and B=20 over B=200 -> 110.
    let fb_no_swap = composite_sw(false);
    assert_eq!(fb_no_swap[0], [130, 70, 110, 255]);
    assert!(fb_no_swap[0][0] > fb_no_swap[0][2]);
    // Outside clipped region (620, 0) remains untouched background.
    assert_eq!(fb_no_swap[620], BG_RGBA);

    // RB-swapped opacity-128 foreground swaps R=240 <-> B=20 before blending -> R=20, B=220!
    let fb_swapped = composite_sw(true);
    assert_eq!(fb_swapped[0], [20, 70, 220, 255]);
    assert!(fb_swapped[0][2] > fb_swapped[0][0]);
    assert_ne!(fb_no_swap[0], fb_swapped[0]);

    // Verify Venus session behavior: direct-only backend rejects opacity-128 foreground before
    // drawing (0 draws, 0 recorded presents); compositor-backed backend routes to Composite.
    struct RoutingBackend<'a> {
        vram: &'a mut VramSlab,
        composite_dst: Option<CompositeDestination>,
        dma_draws: usize,
        composite_draws: usize,
        actual_presents: u64,
    }

    impl VenusBackend for RoutingBackend<'_> {
        fn alloc_vram(
            &mut self,
            state: &mut VulkanDeviceState,
            size_bytes: u64,
            align: u64,
        ) -> Result<VkDeviceMemory, VkResult> {
            self.vram.alloc(state, size_bytes, align)
        }

        fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
            let _ = self.vram.free(state, memory);
        }

        fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult> {
            match op.plan {
                SurfacePresentPlan::NoOp => Ok(self.actual_presents),
                SurfacePresentPlan::DirectDma(calls) => {
                    self.dma_draws += calls.len();
                    self.actual_presents += 1;
                    Ok(self.actual_presents)
                }
                SurfacePresentPlan::Composite(calls) => {
                    let Some(_dst) = self.composite_dst else {
                        return Err(VkResult::ErrorFormatNotSupported);
                    };
                    self.composite_draws += calls.len();
                    self.actual_presents += 1;
                    Ok(self.actual_presents)
                }
            }
        }
    }

    let props = PhysicalDeviceProperties::turing_tu106m(4 << 20, 64 << 20);
    let mut state = VulkanDeviceState::new();
    let mut vram = VramSlab::new(0x2_0000_0000, 4 << 20);
    let mut session = VenusSession::new();
    let mut fg_target = SwapchainSurfaceTarget::direct(10, 10, 800, 600);
    fg_target.opacity = 128;
    fg_target.blend = true;
    fg_target.swap_rb = true;
    let bind = session.open_surface_slot(9, fg_target);
    session.bind_swapchain_surface(90, bind);

    let mut create_and_present = Vec::new();
    encode_venus_command(
        &mut create_and_present,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateSwapchainKhr {
            device_id: 1,
            swapchain_id: 90,
            width: 256,
            height: 256,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 2,
        },
    );
    encode_venus_command(
        &mut create_and_present,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 90,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    );

    // Direct-only backend must reject with ErrorFormatNotSupported and 0 draws.
    let mut direct_backend = RoutingBackend {
        vram: &mut vram,
        composite_dst: None,
        dma_draws: 0,
        composite_draws: 0,
        actual_presents: 0,
    };
    let (_, direct_rep) = execute_venus_session(
        &props,
        &mut state,
        &mut session,
        &create_and_present,
        &mut direct_backend,
    )
    .unwrap();
    let direct_rep = decode_venus_replies(&direct_rep).unwrap();
    assert_eq!(direct_rep[0].1, VkResult::Success.as_i32());
    assert_eq!(direct_rep[1].1, VkResult::ErrorFormatNotSupported.as_i32());
    assert_eq!(direct_backend.dma_draws, 0);
    assert_eq!(direct_backend.composite_draws, 0);
    assert_eq!(direct_backend.actual_presents, 0);
    assert_eq!(state.total_presents, 0);

    // Compositor-backed backend routes the same opacity-128 swap_rb foreground to Composite.
    let mut present_only = Vec::new();
    encode_venus_command(
        &mut present_only,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 90,
            image_index: 0,
            wait_semaphore_id: 0,
            wait_value: 0,
        },
    );
    let mut comp_backend = RoutingBackend {
        vram: &mut vram,
        composite_dst: Some(CompositeDestination {
            dst_va: 0x4_0000_0000,
            dst_pitch_px: 800,
        }),
        dma_draws: 0,
        composite_draws: 0,
        actual_presents: 0,
    };
    let (_, comp_rep) = execute_venus_session(
        &props,
        &mut state,
        &mut session,
        &present_only,
        &mut comp_backend,
    )
    .unwrap();
    let comp_rep = decode_venus_replies(&comp_rep).unwrap();
    assert_eq!(comp_rep[0].1, VkResult::Success.as_i32());
    assert_eq!(comp_backend.dma_draws, 0);
    assert_eq!(comp_backend.composite_draws, 1);
    assert_eq!(comp_backend.actual_presents, 1);
    assert_eq!(state.total_presents, 1);

    teardown_venus_session(&mut state, &mut session, &mut comp_backend);
    assert_eq!(vram.used_bytes(), 0);
    assert_eq!(state.live_object_count(), 0);
}
