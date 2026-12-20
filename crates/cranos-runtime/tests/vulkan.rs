use cranos_runtime::vulkan::{
    CommandBuffer, PhysicalDeviceProperties, RecordedCmd, VK_API_VERSION_1_2,
    VK_BUFFER_USAGE_TRANSFER_DST, VK_BUFFER_USAGE_TRANSFER_SRC, VK_BUFFER_USAGE_VERTEX_BUFFER,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT, VK_IMAGE_USAGE_TRANSFER_SRC, VN_CMD_ALLOCATE_MEMORY,
    VN_CMD_BIND_BUFFER_MEMORY, VN_CMD_CREATE_BUFFER, VN_CMD_CREATE_DEVICE, VN_CMD_CREATE_INSTANCE,
    VN_CMD_DEVICE_WAIT_IDLE, VN_CMD_ENUMERATE_PHYSICAL_DEVICES, VN_CMD_FLAG_GENERATE_REPLY,
    VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES, VenusCommand, VkAttachmentLoadOp, VkFormat,
    VkPipeline, VkPipelineBindPoint, VkResult, VulkanDeviceState, decode_venus_replies,
    decode_venus_stream, encode_venus_command, encode_venus_reply,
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
