use cranos_runtime::gpu_protocol::{
    AllocHostSlotResp, Frame, FrameHeader, GrantedBlobPageTable, MAX_HOST_NVENC_SLOT_BYTES,
    MAX_PAYLOAD, NvencInitReq, Opcode, PfnRun, ServiceBackingRegions, WireStatus,
    validate_host_slot_pfn_runs,
};
use cranos_runtime::gpu_service::{
    BlobCacheMode, ClientGrant, HOST_NVENC_CHANNELS, HOST_NVENC_GEN_MIN, ShmWindow,
    host_nvenc_channel_gen, is_host_nvenc_generation,
};
use cranos_runtime::host_nvenc::{
    HOST_NVENC_SEQ_BIT, HostNvencEvent, HostNvencPool, HostPageOp, write_scatter_gather_rows,
};
use cranos_runtime::nvenc_bridge::{NVENC_FLAG_FORCE_IDR, NvencBridge};
use cranos_runtime::venus_bridge::{
    RendererDrain, VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, VenusBridge,
};

const RAM_HPA: u64 = 0x1_0000_0000;
const RAM_BYTES: u64 = 16 * 1024 * 1024;
const BAR1_GPA_START: u64 = 0x2_0000_0000;
const BAR1_GPA_END: u64 = 0x2_1000_0000;
const BAR1_HPA: u64 = 0x80_0000_0000;

fn sample_regions() -> ServiceBackingRegions {
    ServiceBackingRegions {
        service_ram_hpa: RAM_HPA,
        service_ram_bytes: RAM_BYTES,
        gpu_bar1: Some((BAR1_GPA_START..BAR1_GPA_END, BAR1_HPA)),
    }
}

fn sample_init(width: u32, height: u32, codec: u32) -> NvencInitReq {
    NvencInitReq {
        width,
        height,
        fps_num: 60,
        fps_den: 1,
        bitrate_bps: 20_000_000,
        max_bitrate_bps: 30_000_000,
        codec,
        format: 0,
    }
}

fn reply_frame(
    opcode: Opcode,
    status: WireStatus,
    client_generation: u32,
    seq: u64,
    payload: Vec<u8>,
) -> Frame {
    Frame {
        header: FrameHeader {
            opcode,
            status_or_flags: status as u32,
            payload_len: payload.len() as u32,
            client_generation,
            seq,
        },
        payload,
    }
}

fn encode_alloc_resp(
    slot_generation: u64,
    mapped_size: u64,
    map_info: u32,
    runs: &[PfnRun],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + runs.len() * 16);
    out.extend_from_slice(&slot_generation.to_le_bytes());
    out.extend_from_slice(&mapped_size.to_le_bytes());
    out.extend_from_slice(&map_info.to_le_bytes());
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    for run in runs {
        out.extend_from_slice(&run.guest_pfn.to_le_bytes());
        out.extend_from_slice(&run.page_count.to_le_bytes());
    }
    out
}

fn encode_nvenc_resp(
    frame_index: u64,
    total_bytes: u32,
    encode_us: u32,
    picture_type: u32,
    chunk: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + chunk.len());
    out.extend_from_slice(&frame_index.to_le_bytes());
    out.extend_from_slice(&total_bytes.to_le_bytes());
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&encode_us.to_le_bytes());
    out.extend_from_slice(&picture_type.to_le_bytes());
    out.extend_from_slice(chunk);
    out
}

#[test]
fn reserved_host_generations_and_wire_framing() {
    assert_eq!(HOST_NVENC_CHANNELS, 4);
    assert_eq!(HOST_NVENC_GEN_MIN, 0xFFFF_FFFC);
    assert!(!is_host_nvenc_generation(0));
    assert!(!is_host_nvenc_generation(0xFFFF_FFFB));
    for ch in 0..HOST_NVENC_CHANNELS {
        let g = host_nvenc_channel_gen(ch).unwrap();
        assert!(is_host_nvenc_generation(g));
        assert!(Frame::client_open(g, 1).is_err());
        assert!(Frame::client_close(g, 1).is_err());
        assert!(Frame::nvenc_encode_slot(g, 1, 0, 0, 1).is_err());
        assert!(Frame::nvenc_unbind_slot(g, 1, 0).is_err());
        let mut guest_nvenc = NvencBridge::new(true);
        assert!(
            guest_nvenc
                .register_client(ClientGrant {
                    service_generation: 1,
                    client_generation: u64::from(g),
                })
                .is_err()
        );
    }
    assert!(host_nvenc_channel_gen(4).is_none());

    // Host ops reject guest generations and zero seq, and encode exact wire layouts.
    assert!(Frame::nvenc_alloc_host_slot(0, 1, 0, 256).is_err());
    assert!(Frame::nvenc_alloc_host_slot(1, 1, 0, 256).is_err());
    assert!(Frame::nvenc_alloc_host_slot(HOST_NVENC_GEN_MIN, 0, 0, 256).is_err());
    assert!(Frame::nvenc_alloc_host_slot(HOST_NVENC_GEN_MIN, 1, 2, 256).is_err());
    assert!(Frame::nvenc_alloc_host_slot(HOST_NVENC_GEN_MIN, 1, 0, 254).is_err());

    let alloc_f = Frame::nvenc_alloc_host_slot(HOST_NVENC_GEN_MIN, 11, 1, 512).unwrap();
    assert_eq!(alloc_f.header.opcode, Opcode::NvencAllocHostSlot);
    assert_eq!(alloc_f.payload.len(), 8);
    assert_eq!(&alloc_f.payload[0..4], &1u32.to_le_bytes());
    assert_eq!(&alloc_f.payload[4..8], &512u32.to_le_bytes());

    let enc_f =
        Frame::nvenc_encode_host_slot(HOST_NVENC_GEN_MIN + 2, 12, 0, NVENC_FLAG_FORCE_IDR, 77, 9001)
            .unwrap();
    assert_eq!(enc_f.header.opcode, Opcode::NvencEncodeHostSlot);
    assert_eq!(enc_f.payload.len(), 24);
    assert_eq!(&enc_f.payload[0..4], &0u32.to_le_bytes());
    assert_eq!(&enc_f.payload[4..8], &NVENC_FLAG_FORCE_IDR.to_le_bytes());
    assert_eq!(&enc_f.payload[8..16], &77u64.to_le_bytes());
    assert_eq!(&enc_f.payload[16..24], &9001u64.to_le_bytes());

    let free_f = Frame::nvenc_free_host_slot(HOST_NVENC_GEN_MIN + 3, 13, 1, 9001).unwrap();
    assert_eq!(free_f.header.opcode, Opcode::NvencFreeHostSlot);
    assert_eq!(free_f.payload.len(), 16);
    assert_eq!(&free_f.payload[0..4], &1u32.to_le_bytes());
    assert_eq!(&free_f.payload[4..8], &0u32.to_le_bytes());
    assert_eq!(&free_f.payload[8..16], &9001u64.to_le_bytes());
}

#[test]
fn alloc_validation_rejects_bar1_non_wb_and_oversized() {
    let regions = sample_regions();

    // Non-WB map_info rejected (UC=2, WC=3, extra upper bits 0x11).
    for bad_info in [0u32, 2, 3, 0x11] {
        let payload = encode_alloc_resp(
            1,
            8192,
            bad_info,
            &[PfnRun {
                guest_pfn: 4,
                page_count: 2,
            }],
        );
        assert!(AllocHostSlotResp::decode(&payload).is_err());
    }

    // BAR1 PFN run must be rejected even though `regions.gpu_bar1` is populated.
    let bar1_payload = encode_alloc_resp(
        2,
        4096,
        BlobCacheMode::Cached as u32,
        &[PfnRun {
            guest_pfn: BAR1_GPA_START / 4096,
            page_count: 1,
        }],
    );
    let bar1_resp = AllocHostSlotResp::decode(&bar1_payload).unwrap();
    assert!(validate_host_slot_pfn_runs(&regions, 4096, &bar1_resp).is_err());

    // Size > 64 MiB rejected.
    let huge_payload = encode_alloc_resp(
        3,
        MAX_HOST_NVENC_SLOT_BYTES + 4096,
        BlobCacheMode::Cached as u32,
        &[PfnRun {
            guest_pfn: 0,
            page_count: (MAX_HOST_NVENC_SLOT_BYTES + 4096) / 4096,
        }],
    );
    assert!(AllocHostSlotResp::decode(&huge_payload).is_err());

    // Valid fragmented WB service-RAM PFN runs translate to logical order.
    let ok_payload = encode_alloc_resp(
        4,
        12_288,
        BlobCacheMode::Cached as u32,
        &[
            PfnRun {
                guest_pfn: 20,
                page_count: 2,
            },
            PfnRun {
                guest_pfn: 10,
                page_count: 1,
            },
        ],
    );
    let ok_resp = AllocHostSlotResp::decode(&ok_payload).unwrap();
    let ranges = validate_host_slot_pfn_runs(&regions, 12_288, &ok_resp).unwrap();
    assert_eq!(
        ranges,
        vec![
            (RAM_HPA + 20 * 4096)..(RAM_HPA + 22 * 4096),
            (RAM_HPA + 10 * 4096)..(RAM_HPA + 11 * 4096),
        ]
    );
}

#[test]
fn multi_channel_double_buffered_encode_chunk_reassembly_and_scatter_gather_write() {
    let regions = sample_regions();
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);
    let mut table = GrantedBlobPageTable::new();

    // Init channel 0 (HEVC 64x64) and channel 1 (H.264 64x32) concurrently.
    pool.init_channel(0, sample_init(64, 64, 0)).unwrap();
    pool.init_channel(1, sample_init(64, 32, 1)).unwrap();

    let f_init0 = pool.pop_service_tx_frame().unwrap();
    let f_init1 = pool.pop_service_tx_frame().unwrap();
    assert_eq!(f_init0.header.client_generation, HOST_NVENC_GEN_MIN);
    assert_eq!(f_init1.header.client_generation, HOST_NVENC_GEN_MIN + 1);
    assert_ne!(f_init0.header.seq & HOST_NVENC_SEQ_BIT, 0);

    for f in [f_init0, f_init1] {
        pool.handle_service_frame(
            reply_frame(
                Opcode::NvencInit,
                WireStatus::Ok,
                f.header.client_generation,
                f.header.seq,
                Vec::new(),
            ),
            |_| Ok(()),
        )
        .unwrap();
    }
    assert!(matches!(
        pool.pop_channel_event(0),
        Some(HostNvencEvent::Initialized { channel: 0, result: Ok(()) })
    ));
    assert!(matches!(
        pool.pop_channel_event(1),
        Some(HostNvencEvent::Initialized { channel: 1, result: Ok(()) })
    ));

    // Allocate slot 0 and slot 1 on channel 0 (pitch 256 * 64 = 16384 = 4 pages each).
    pool.alloc_slot(0, 0, 256).unwrap();
    let f_alloc0 = pool.pop_service_tx_frame().unwrap();
    let p_alloc0 = encode_alloc_resp(
        101,
        16_384,
        1,
        &[
            PfnRun { guest_pfn: 50, page_count: 2 },
            PfnRun { guest_pfn: 40, page_count: 2 },
        ],
    );
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencAllocHostSlot,
            WireStatus::Ok,
            f_alloc0.header.client_generation,
            f_alloc0.header.seq,
            p_alloc0,
        ),
        |op| match op {
            HostPageOp::Reserve {
                channel,
                slot_id,
                slot_generation,
                host_ranges,
            } => table.reserve_host_spans(
                ClientGrant {
                    service_generation: 1,
                    client_generation: u64::from(host_nvenc_channel_gen(channel).unwrap()),
                },
                slot_id,
                slot_generation,
                host_ranges,
            ),
            HostPageOp::Release { .. } => Ok(()),
        },
    )
    .unwrap();
    assert!(matches!(
        pool.pop_channel_event(0),
        Some(HostNvencEvent::SlotAllocated { channel: 0, slot_id: 0, result: Ok(_) })
    ));

    pool.alloc_slot(0, 1, 256).unwrap();
    let f_alloc1 = pool.pop_service_tx_frame().unwrap();
    let p_alloc1 = encode_alloc_resp(
        102,
        16_384,
        1,
        &[PfnRun { guest_pfn: 60, page_count: 4 }],
    );
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencAllocHostSlot,
            WireStatus::Ok,
            f_alloc1.header.client_generation,
            f_alloc1.header.seq,
            p_alloc1,
        ),
        |op| match op {
            HostPageOp::Reserve {
                channel,
                slot_id,
                slot_generation,
                host_ranges,
            } => table.reserve_host_spans(
                ClientGrant {
                    service_generation: 1,
                    client_generation: u64::from(host_nvenc_channel_gen(channel).unwrap()),
                },
                slot_id,
                slot_generation,
                host_ranges,
            ),
            HostPageOp::Release { .. } => Ok(()),
        },
    )
    .unwrap();
    assert!(pool.is_slot_ready(0, 1));
    assert!(matches!(
        pool.pop_channel_event(0),
        Some(HostNvencEvent::SlotAllocated { channel: 0, slot_id: 1, result: Ok(_) })
    ));
    assert_eq!(table.host_span_count(), 3);

    // Channel 1 tries to allocate overlapping PFN 50 -> rejected fail-closed!
    pool.alloc_slot(1, 0, 256).unwrap();
    let f_bad_overlap = pool.pop_service_tx_frame().unwrap();
    let p_overlap = encode_alloc_resp(
        103,
        8192,
        1,
        &[PfnRun { guest_pfn: 50, page_count: 2 }],
    );
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencAllocHostSlot,
            WireStatus::Ok,
            f_bad_overlap.header.client_generation,
            f_bad_overlap.header.seq,
            p_overlap,
        ),
        |_| Ok(()),
    )
    .unwrap();
    assert!(matches!(
        pool.pop_channel_event(1),
        Some(HostNvencEvent::SlotAllocated { channel: 1, slot_id: 0, result: Err(_) })
    ));
    assert!(!pool.is_slot_ready(1, 0));

    // Write packed pixels into fragmented slot 0 using scatter-gather writer.
    let mapping0 = pool.begin_slot_write(0, 0).unwrap();
    // While writer is active, both encode and free MUST refuse.
    assert!(pool.encode_slot(0, 0, 77, false).is_err());
    assert!(pool.free_slot(0, 0).is_err());

    let mut fake_ram = vec![0u8; 100 * 4096];
    let src: Vec<u8> = (0..(64 * 256)).map(|i| (i % 251) as u8).collect();
    write_scatter_gather_rows(
        &mapping0.host_ranges,
        mapping0.pitch_bytes,
        mapping0.height,
        256,
        256,
        &src,
        |phys_addr, chunk| {
            let off = (phys_addr - RAM_HPA) as usize;
            fake_ram[off..off + chunk.len()].copy_from_slice(chunk);
        },
    )
    .unwrap();
    // Verify fragmented page placement: first 8 KiB at PFN 50..52, next 8 KiB at PFN 40..42.
    assert_eq!(&fake_ram[50 * 4096..52 * 4096], &src[0..8192]);
    assert_eq!(&fake_ram[40 * 4096..42 * 4096], &src[8192..16384]);

    pool.end_slot_write(0, 0, mapping0.slot_generation);

    // Submit encode on slot 0: first frame MUST force IDR even with force_idr=false.
    pool.encode_slot(0, 0, 77, false).unwrap();
    let f_enc = pool.pop_service_tx_frame().unwrap();
    assert_eq!(f_enc.header.opcode, Opcode::NvencEncodeHostSlot);
    assert_eq!(
        u32::from_le_bytes(f_enc.payload[4..8].try_into().unwrap()),
        NVENC_FLAG_FORCE_IDR
    );

    // While slot 0 encode is in flight: rewriting or freeing slot 0 is blocked,
    // while writing double-buffered slot 1 is permitted!
    assert!(pool.begin_slot_write(0, 0).is_err());
    assert!(pool.free_slot(0, 0).is_err());
    let mapping1 = pool.begin_slot_write(0, 1).unwrap();
    pool.end_slot_write(0, 1, mapping1.slot_generation);

    // Return a 2-chunk bitstream exceeding one chunk so READ_CHUNK reassembly runs.
    let total_len = MAX_PAYLOAD + 128;
    let first_chunk = vec![0xAAu8; MAX_PAYLOAD - 24];
    let second_chunk = vec![0xBBu8; total_len - first_chunk.len()];
    let p_enc = encode_nvenc_resp(77, total_len as u32, 900, 3, &first_chunk);
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencEncodeHostSlot,
            WireStatus::Ok,
            f_enc.header.client_generation,
            f_enc.header.seq,
            p_enc,
        ),
        |_| Ok(()),
    )
    .unwrap();
    let f_chunk = pool.pop_service_tx_frame().unwrap();
    assert_eq!(f_chunk.header.opcode, Opcode::NvencReadChunk);
    assert!(pool.begin_slot_write(0, 0).is_err());
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencReadChunk,
            WireStatus::Ok,
            f_chunk.header.client_generation,
            f_chunk.header.seq,
            second_chunk.clone(),
        ),
        |_| Ok(()),
    )
    .unwrap();
    match pool.pop_channel_event(0).unwrap() {
        HostNvencEvent::Encoded {
            channel: 0,
            slot_id: 0,
            frame_index: 77,
            result: Ok(frame),
        } => {
            assert_eq!(frame.bitstream.len(), total_len);
            assert_eq!(&frame.bitstream[..first_chunk.len()], &first_chunk[..]);
            assert_eq!(&frame.bitstream[first_chunk.len()..], &second_chunk[..]);
        }
        other => panic!("unexpected encode event: {other:?}"),
    }
    assert_eq!(pool.total_completed_frames(), 1);
}

#[test]
fn orphan_pins_block_init_and_renderer_drain_and_venus_aliasing() {
    let regions = sample_regions();
    let mut bridge = VenusBridge::new(regions.clone(), 2).unwrap();
    // Complete OP_HELLO with RENDERER_DRAIN support via client open/close handshake setup.
    let hello_tx = bridge.drain_service_tx(4096);
    let hello_seq = u64::from_le_bytes(hello_tx[24..32].try_into().unwrap());
    let mut hello_payload = Vec::new();
    for v in [4u32, 1, 256, 1] {
        hello_payload.extend_from_slice(&v.to_le_bytes());
    }
    bridge
        .handle_service_frame(reply_frame(
            Opcode::Hello,
            WireStatus::Ok,
            0,
            hello_seq,
            hello_payload,
        ))
        .unwrap();

    // Open one Venus client so bridge transitions renderer_drain -> Available, then close it
    // later after checking cross-boundary page aliasing.
    let shm = ShmWindow::new(0x4_0000_0000, 64 * 1024 * 1024).unwrap();
    let grant = bridge.register_client(shm, 16 * 1024 * 1024, 1280, 720).unwrap();
    let open_tx = bridge.drain_service_tx(4096);
    let open_seq = u64::from_le_bytes(open_tx[24..32].try_into().unwrap());
    let mut open_payload = Vec::new();
    for v in [42u32, 1, 256, 1] {
        open_payload.extend_from_slice(&v.to_le_bytes());
    }
    bridge
        .handle_service_frame(reply_frame(
            Opcode::ClientOpen,
            WireStatus::Ok,
            grant.client_generation as u32,
            open_seq,
            open_payload,
        ))
        .unwrap();

    // Set up host NVENC pool and allocate slot 0 on channel 0 at PFN 10..12.
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, bridge.service_generation());
    pool.set_nvenc_available(true);
    pool.init_channel(0, sample_init(64, 32, 0)).unwrap();
    let f_init = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencInit,
            WireStatus::Ok,
            f_init.header.client_generation,
            f_init.header.seq,
            Vec::new(),
        ),
        |_| Ok(()),
    )
    .unwrap();
    pool.alloc_slot(0, 0, 256).unwrap();
    let f_alloc = pool.pop_service_tx_frame().unwrap();
    let p_alloc = encode_alloc_resp(555, 8192, 1, &[PfnRun { guest_pfn: 10, page_count: 2 }]);
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencAllocHostSlot,
            WireStatus::Ok,
            f_alloc.header.client_generation,
            f_alloc.header.seq,
            p_alloc,
        ),
        |op| match op {
            HostPageOp::Reserve {
                channel,
                slot_id,
                slot_generation,
                host_ranges,
            } => bridge.reserve_host_slot_spans(channel, slot_id, slot_generation, host_ranges),
            HostPageOp::Release {
                channel,
                slot_id,
                slot_generation,
            } => {
                bridge.release_host_slot_spans(channel, slot_id, slot_generation);
                Ok(())
            }
        },
    )
    .unwrap();
    assert_eq!(bridge.host_slot_span_count(), 1);

    // Now have the Venus app guest create + map a blob, and try to return PFN 10..12 from the
    // untrusted GPU service: VenusBridge MUST reject aliasing the pinned host NVENC slot!
    let mut ctx_req = vec![0u8; 96];
    ctx_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
    ctx_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    ctx_req[28..32].copy_from_slice(&4u32.to_le_bytes());
    bridge.submit_guest_cmd(grant, 1, &ctx_req, 64).unwrap();
    let ctx_tx = bridge.drain_service_tx(4096);
    let ctx_seq = u64::from_le_bytes(ctx_tx[24..32].try_into().unwrap());
    bridge
        .handle_service_frame(reply_frame(
            Opcode::CtxCreate,
            WireStatus::Ok,
            grant.client_generation as u32,
            ctx_seq,
            Vec::new(),
        ))
        .unwrap();

    let mut cb_req = vec![0u8; 56];
    cb_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
    cb_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    cb_req[24..28].copy_from_slice(&7u32.to_le_bytes());
    cb_req[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    cb_req[48..56].copy_from_slice(&8192u64.to_le_bytes());
    bridge.submit_guest_cmd(grant, 2, &cb_req, 64).unwrap();
    let cb_tx = bridge.drain_service_tx(4096);
    let cb_seq = u64::from_le_bytes(cb_tx[24..32].try_into().unwrap());
    bridge
        .handle_service_frame(reply_frame(
            Opcode::CreateBlob,
            WireStatus::Ok,
            grant.client_generation as u32,
            cb_seq,
            [1u32.to_le_bytes(), 0u32.to_le_bytes()].concat(),
        ))
        .unwrap();

    let mut mb_req = vec![0u8; 40];
    mb_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB.to_le_bytes());
    mb_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    mb_req[24..28].copy_from_slice(&7u32.to_le_bytes());
    bridge.submit_guest_cmd(grant, 3, &mb_req, 64).unwrap();
    let mb_tx = bridge.drain_service_tx(4096);
    let mb_seq = u64::from_le_bytes(mb_tx[24..32].try_into().unwrap());
    let mut bad_map_payload = Vec::new();
    bad_map_payload.extend_from_slice(&8192u64.to_le_bytes());
    bad_map_payload.extend_from_slice(&1u32.to_le_bytes());
    bad_map_payload.extend_from_slice(&1u32.to_le_bytes());
    bad_map_payload.extend_from_slice(&10u64.to_le_bytes());
    bad_map_payload.extend_from_slice(&2u64.to_le_bytes());
    bridge
        .handle_service_frame(reply_frame(
            Opcode::MapBlob,
            WireStatus::Ok,
            grant.client_generation as u32,
            mb_seq,
            bad_map_payload,
        ))
        .unwrap();
    // MapBlob reply fails closed (returns error to guest, installs no Venus NPT mapping).
    let comp = loop {
        let c = bridge.pop_guest_completion(grant).unwrap();
        if c.token == 3 {
            break c;
        }
    };
    assert!(comp.npt_action.is_none());

    // Close the Venus client. Now shutdown host channel 0 while slot 0 is still allocated ->
    // slot 0 becomes an Orphan pin and MUST block re-INIT and RENDERER_DRAIN!
    bridge.close_client(grant).unwrap();
    let _ = bridge.drain_service_tx(4096);

    pool.shutdown_channel(0).unwrap();
    let f_shut = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencShutdown,
            WireStatus::Ok,
            f_shut.header.client_generation,
            f_shut.header.seq,
            Vec::new(),
        ),
        |_| Ok(()),
    )
    .unwrap();
    assert!(!pool.is_channel_initialized(0));
    assert!(pool.is_slot_orphan(0, 0));
    assert!(pool.has_any_pins());
    assert!(pool.init_channel(0, sample_init(64, 32, 0)).is_err());

    // First FREE_HOST_SLOT fails with WorkerDead -> pin MUST remain Orphan.
    pool.free_slot(0, 0).unwrap();
    let f_free1 = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencFreeHostSlot,
            WireStatus::WorkerDead,
            f_free1.header.client_generation,
            f_free1.header.seq,
            Vec::new(),
        ),
        |op| {
            if let HostPageOp::Release {
                channel,
                slot_id,
                slot_generation,
            } = op
            {
                bridge.release_host_slot_spans(channel, slot_id, slot_generation);
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(pool.is_slot_orphan(0, 0));
    assert_eq!(bridge.host_slot_span_count(), 1);

    // Second FREE_HOST_SLOT succeeds -> releases pin in both pool and VenusBridge!
    pool.free_slot(0, 0).unwrap();
    let f_free2 = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencFreeHostSlot,
            WireStatus::Ok,
            f_free2.header.client_generation,
            f_free2.header.seq,
            Vec::new(),
        ),
        |op| {
            if let HostPageOp::Release {
                channel,
                slot_id,
                slot_generation,
            } = op
            {
                bridge.release_host_slot_spans(channel, slot_id, slot_generation);
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(!pool.has_any_pins());
    assert_eq!(bridge.host_slot_span_count(), 0);
    assert_eq!(bridge.active_page_span_count(), 0);

    // Now OP_RENDERER_DRAIN proceeds cleanly!
    bridge.begin_renderer_drain(1_000);
    assert!(matches!(bridge.renderer_drain(), RendererDrain::Waiting { seq: Some(_), .. }));
}

#[test]
fn cooperative_teardown_and_service_loss_invalidation() {
    let regions = sample_regions();
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);

    pool.init_channel(2, sample_init(64, 32, 0)).unwrap();
    let f_init = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencInit,
            WireStatus::Ok,
            f_init.header.client_generation,
            f_init.header.seq,
            Vec::new(),
        ),
        |_| Ok(()),
    )
    .unwrap();

    pool.alloc_slot(2, 0, 256).unwrap();
    let f_alloc = pool.pop_service_tx_frame().unwrap();
    let p_alloc = encode_alloc_resp(900, 8192, 1, &[PfnRun { guest_pfn: 20, page_count: 2 }]);
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencAllocHostSlot,
            WireStatus::Ok,
            f_alloc.header.client_generation,
            f_alloc.header.seq,
            p_alloc,
        ),
        |_| Ok(()),
    )
    .unwrap();

    // Cooperative teardown frees slot 0 (retrying once on WorkerDead!) and stops when clean.
    pool.begin_teardown_all();
    assert!(!pool.is_nvenc_available());
    let f_free_a = pool.pop_service_tx_frame().unwrap();
    assert_eq!(f_free_a.header.opcode, Opcode::NvencFreeHostSlot);
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencFreeHostSlot,
            WireStatus::WorkerDead,
            f_free_a.header.client_generation,
            f_free_a.header.seq,
            Vec::new(),
        ),
        |_| Ok(()),
    )
    .unwrap();
    // Automatic retry on the now-orphaned slot!
    let f_free_b = pool.pop_service_tx_frame().unwrap();
    assert_eq!(f_free_b.header.opcode, Opcode::NvencFreeHostSlot);
    pool.handle_service_frame(
        reply_frame(
            Opcode::NvencFreeHostSlot,
            WireStatus::Ok,
            f_free_b.header.client_generation,
            f_free_b.header.seq,
            Vec::new(),
        ),
        |_| Ok(()),
    )
    .unwrap();
    assert!(!pool.has_any_live_state());
    pool.resume_after_idle_teardown().unwrap();
    assert!(pool.is_nvenc_available());

    // Abrupt GPU-service VM loss invalidates all handles immediately.
    pool.init_channel(3, sample_init(64, 32, 1)).unwrap();
    let _ = pool.pop_service_tx_frame().unwrap();
    pool.mark_service_dead();
    assert!(!pool.is_nvenc_available());
    assert!(!pool.has_any_live_state());
    assert!(pool.begin_slot_write(3, 0).is_err());
    // Idempotent second call does not emit a duplicate ServiceLost event.
    while let Some(ev) = pool.pop_event() {
        if matches!(ev, HostNvencEvent::ServiceLost) {
            break;
        }
    }
    pool.mark_service_dead();
    assert!(pool.pop_event().is_none());
}
