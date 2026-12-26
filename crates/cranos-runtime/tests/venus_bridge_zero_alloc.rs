use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::gpu_protocol::{
    CLIENT_FLAG_EVENT_FIRST, CLIENT_FLAG_FENCE_READY, CLIENT_FLAG_RENDERER_DRAIN,
    CLIENT_FLAG_SUBMIT_FENCED, CreateBlobReq, FenceEvent, Frame, FrameDecoder, FrameHeader,
    HEADER_BYTES, MAX_PAYLOAD, NvencBindReq, NvencInitReq, Opcode, ServiceBackingRegions,
    WireStatus, write_frame_chunks, write_request_chunks,
};
use cranos_runtime::gpu_service::{ShmWindow, VIRTIO_GPU_CAPSET_VENUS};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::venus_bridge::{
    FENCE_POLL_INTERVAL_NS, GuestNptAction, VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE,
    VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, VIRTIO_GPU_CMD_CTX_CREATE,
    VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, VIRTIO_GPU_CMD_GET_DISPLAY_INFO,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_FLUSH,
    VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT_BLOB, VIRTIO_GPU_CMD_SUBMIT_3D,
    VIRTIO_GPU_FLAG_FENCE, VIRTIO_GPU_RESP_ERR_UNSPEC, VIRTIO_GPU_RESP_OK_DISPLAY_INFO,
    VIRTIO_GPU_RESP_OK_NODATA, VenusBridge,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(size: usize) {
    let _ = TRACK_ALLOCS.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + size));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn ctrl_hdr_into(buf: &mut [u8], cmd: u32, flags: u32, fence_id: u64, ctx_id: u32) {
    buf[0..4].copy_from_slice(&cmd.to_le_bytes());
    buf[4..8].copy_from_slice(&flags.to_le_bytes());
    buf[8..16].copy_from_slice(&fence_id.to_le_bytes());
    buf[16..20].copy_from_slice(&ctx_id.to_le_bytes());
    buf[20..24].fill(0);
}

fn write_reply(
    dst: &mut [u8],
    op: Opcode,
    status: WireStatus,
    client_gen: u32,
    seq: u64,
    payload: &[u8],
) -> usize {
    let hdr = FrameHeader {
        opcode: op,
        status_or_flags: status as u32,
        payload_len: payload.len() as u32,
        client_generation: client_gen,
        seq,
    }
    .encode();
    dst[..HEADER_BYTES].copy_from_slice(&hdr);
    dst[HEADER_BYTES..HEADER_BYTES + payload.len()].copy_from_slice(payload);
    HEADER_BYTES + payload.len()
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn setup_warm_bridge() -> (VenusBridge, cranos_runtime::gpu_service::ClientGrant) {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 256 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut rx = [0u8; 256];
    let mut tx = [0u8; 512];
    let mut reply_buf = [0u8; 64];

    let n = bridge.drain_service_tx_into(&mut tx);
    let seq_hello = read_u64(&tx[..n], 24);
    let mut hello_p = [0u8; 16];
    hello_p[0..4].copy_from_slice(&4u32.to_le_bytes());
    hello_p[4..8].copy_from_slice(&1u32.to_le_bytes());
    hello_p[8..12].copy_from_slice(&64u32.to_le_bytes());
    let rn = write_reply(
        &mut rx,
        Opcode::Hello,
        WireStatus::Ok,
        0,
        seq_hello,
        &hello_p,
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();

    let shm = ShmWindow::new(0x4_0000_0000, 64 << 20).unwrap();
    let grant = bridge.register_client(shm, 32 << 20, 1280, 720).unwrap();
    let n = bridge.drain_service_tx_into(&mut tx);
    let seq_open = read_u64(&tx[..n], 24);
    let mut open_p = [0u8; 16];
    open_p[0..4].copy_from_slice(&1001u32.to_le_bytes());
    open_p[4..8].copy_from_slice(&1u32.to_le_bytes());
    open_p[8..12].copy_from_slice(&64u32.to_le_bytes());
    let flags = CLIENT_FLAG_RENDERER_DRAIN
        | CLIENT_FLAG_FENCE_READY
        | CLIENT_FLAG_SUBMIT_FENCED
        | CLIENT_FLAG_EVENT_FIRST;
    open_p[12..16].copy_from_slice(&flags.to_le_bytes());
    let rn = write_reply(
        &mut rx,
        Opcode::ClientOpen,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_open,
        &open_p,
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();

    // Context 1
    let mut ctx_cmd = [0u8; 96];
    ctrl_hdr_into(&mut ctx_cmd, VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1);
    ctx_cmd[24..28].copy_from_slice(&5u32.to_le_bytes());
    ctx_cmd[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx_cmd[32..37].copy_from_slice(b"venus");
    bridge.submit_guest_cmd(grant, 1, &ctx_cmd, 64).unwrap();
    let n = bridge.drain_service_tx_into(&mut tx);
    let seq_ctx = read_u64(&tx[..n], 24);
    let rn = write_reply(
        &mut rx,
        Opcode::CtxCreate,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_ctx,
        &[],
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();

    // Shareable blob 1 (64 KiB)
    let mut blob_cmd = [0u8; 56];
    ctrl_hdr_into(&mut blob_cmd, VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1);
    blob_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
    blob_cmd[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    blob_cmd[32..36].copy_from_slice(&VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE.to_le_bytes());
    blob_cmd[40..48].copy_from_slice(&1u64.to_le_bytes());
    blob_cmd[48..56].copy_from_slice(&(16 * PAGE_4K).to_le_bytes());
    bridge.submit_guest_cmd(grant, 2, &blob_cmd, 64).unwrap();
    let n = bridge.drain_service_tx_into(&mut tx);
    let seq_blob = read_u64(&tx[..n], 24);
    let mut blob_p = [0u8; 8];
    blob_p[0..4].copy_from_slice(&1u32.to_le_bytes());
    let rn = write_reply(
        &mut rx,
        Opcode::CreateBlob,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_blob,
        &blob_p,
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();

    // Bind scanout blob for CMD_RESOURCE_FLUSH
    let mut scan_cmd = [0u8; 96];
    ctrl_hdr_into(&mut scan_cmd, VIRTIO_GPU_CMD_SET_SCANOUT_BLOB, 0, 0, 1);
    scan_cmd[32..36].copy_from_slice(&64u32.to_le_bytes());
    scan_cmd[36..40].copy_from_slice(&64u32.to_le_bytes());
    scan_cmd[44..48].copy_from_slice(&1u32.to_le_bytes());
    scan_cmd[48..52].copy_from_slice(&64u32.to_le_bytes());
    scan_cmd[52..56].copy_from_slice(&64u32.to_le_bytes());
    scan_cmd[56..60].copy_from_slice(&1u32.to_le_bytes());
    scan_cmd[64..68].copy_from_slice(&256u32.to_le_bytes());
    bridge.submit_guest_cmd(grant, 3, &scan_cmd, 64).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();

    (bridge, grant)
}

fn run_mixed_venus_cycles(
    bridge: &mut VenusBridge,
    grant: cranos_runtime::gpu_service::ClientGrant,
    cycles: usize,
    start_idx: usize,
    include_create_unref: bool,
    use_zero_alloc_pop: bool,
    invalidated_buf: &mut Vec<(cranos_runtime::gpu_service::ClientGrant, u32)>,
) {
    let mut tx = [0u8; 512];
    let mut rx = [0u8; 512];
    let mut reply_buf = [0u8; 64];

    let mut submit_fenced = [0u8; 96];
    ctrl_hdr_into(
        &mut submit_fenced,
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE,
        1,
        1,
    );
    submit_fenced[24..28].copy_from_slice(&64u32.to_le_bytes());

    let mut submit_plain = [0u8; 96];
    ctrl_hdr_into(&mut submit_plain, VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 1);
    submit_plain[24..28].copy_from_slice(&64u32.to_le_bytes());

    let mut flush_cmd = [0u8; 48];
    ctrl_hdr_into(&mut flush_cmd, VIRTIO_GPU_CMD_RESOURCE_FLUSH, 0, 0, 1);
    flush_cmd[32..36].copy_from_slice(&64u32.to_le_bytes());
    flush_cmd[36..40].copy_from_slice(&64u32.to_le_bytes());
    flush_cmd[40..44].copy_from_slice(&1u32.to_le_bytes());

    let mut attach_cmd = [0u8; 32];
    ctrl_hdr_into(&mut attach_cmd, VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, 0, 0, 1);
    attach_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());

    let mut detach_cmd = [0u8; 32];
    ctrl_hdr_into(&mut detach_cmd, VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, 0, 0, 1);
    detach_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());

    let mut create_blob2 = [0u8; 56];
    ctrl_hdr_into(
        &mut create_blob2,
        VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
        0,
        0,
        1,
    );
    create_blob2[24..28].copy_from_slice(&2u32.to_le_bytes());
    create_blob2[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    create_blob2[40..48].copy_from_slice(&2u64.to_le_bytes());
    create_blob2[48..56].copy_from_slice(&PAGE_4K.to_le_bytes());

    let mut unref_blob2 = [0u8; 32];
    ctrl_hdr_into(&mut unref_blob2, VIRTIO_GPU_CMD_RESOURCE_UNREF, 0, 0, 1);
    unref_blob2[24..28].copy_from_slice(&2u32.to_le_bytes());

    let cgen = grant.client_generation as u32;
    let mut fence_counter = (start_idx as u64) + 1;

    for i in 0..cycles {
        let now_ns = ((start_idx + i) as u64 + 1) * FENCE_POLL_INTERVAL_NS;
        match i % 6 {
            0 => {
                submit_fenced[8..16].copy_from_slice(&fence_counter.to_le_bytes());
                fence_counter += 1;
                bridge
                    .submit_guest_cmd(grant, 10, &submit_fenced, 64)
                    .unwrap();
                let n = bridge.drain_service_tx_into(&mut tx);
                let seq = read_u64(&tx[..n], 24);
                let svc_fence = read_u64(&tx[..n], HEADER_BYTES + 16);
                let mut ev = [0u8; 16];
                ev[0..4].copy_from_slice(&1u32.to_le_bytes());
                ev[8..16].copy_from_slice(&svc_fence.to_le_bytes());
                let rn = write_reply(
                    &mut rx,
                    Opcode::SubmitFenced,
                    WireStatus::Ok,
                    cgen,
                    seq,
                    &ev,
                );
                bridge.push_service_rx(&rx[..rn]).unwrap();
            }
            1 => {
                submit_fenced[8..16].copy_from_slice(&fence_counter.to_le_bytes());
                fence_counter += 1;
                bridge
                    .submit_guest_cmd(grant, 11, &submit_fenced, 64)
                    .unwrap();
                let n = bridge.drain_service_tx_into(&mut tx);
                let seq = read_u64(&tx[..n], 24);
                let svc_fence = read_u64(&tx[..n], HEADER_BYTES + 16);
                let rn = write_reply(
                    &mut rx,
                    Opcode::SubmitFenced,
                    WireStatus::Ok,
                    cgen,
                    seq,
                    &[],
                );
                bridge.push_service_rx(&rx[..rn]).unwrap();
                let _ = bridge
                    .poll_waiting_fences_paced(now_ns, FENCE_POLL_INTERVAL_NS)
                    .unwrap();
                let p1 = bridge.drain_service_tx_into(&mut tx);
                let poll_n = if p1 == 0 {
                    let _ = bridge
                        .poll_waiting_fences_paced(
                            now_ns + FENCE_POLL_INTERVAL_NS,
                            FENCE_POLL_INTERVAL_NS,
                        )
                        .unwrap();
                    bridge.drain_service_tx_into(&mut tx)
                } else {
                    p1
                };
                let pseq = read_u64(&tx[..poll_n], 24);
                let mut ev = [0u8; 16];
                ev[0..4].copy_from_slice(&1u32.to_le_bytes());
                ev[8..16].copy_from_slice(&svc_fence.to_le_bytes());
                let rn2 = write_reply(&mut rx, Opcode::PollFences, WireStatus::Ok, cgen, pseq, &ev);
                bridge.push_service_rx(&rx[..rn2]).unwrap();
            }
            2 => {
                bridge
                    .submit_guest_cmd(grant, 12, &submit_plain, 64)
                    .unwrap();
                let n = bridge.drain_service_tx_into(&mut tx);
                let seq = read_u64(&tx[..n], 24);
                let rn = write_reply(&mut rx, Opcode::SubmitCmd, WireStatus::Ok, cgen, seq, &[]);
                bridge.push_service_rx(&rx[..rn]).unwrap();
            }
            3 => {
                bridge.submit_guest_cmd(grant, 13, &flush_cmd, 64).unwrap();
                let n = bridge.drain_service_tx_into(&mut tx);
                let seq = read_u64(&tx[..n], 24);
                let rn = write_reply(&mut rx, Opcode::DisplayCopy, WireStatus::Ok, cgen, seq, &[]);
                bridge.push_service_rx(&rx[..rn]).unwrap();
            }
            4 => {
                bridge.submit_guest_cmd(grant, 14, &attach_cmd, 64).unwrap();
                let n = bridge.drain_service_tx_into(&mut tx);
                let seq = read_u64(&tx[..n], 24);
                let rn = write_reply(
                    &mut rx,
                    Opcode::CtxAttachResource,
                    WireStatus::Ok,
                    cgen,
                    seq,
                    &[],
                );
                bridge.push_service_rx(&rx[..rn]).unwrap();
                if use_zero_alloc_pop {
                    let (tok, len, action) = bridge
                        .pop_guest_completion_into(grant, &mut reply_buf)
                        .unwrap();
                    assert_eq!(tok, 14);
                    assert_eq!(len, 24);
                    assert!(action.is_none());
                    black_box(&reply_buf);
                } else {
                    let done = bridge.pop_guest_completion(grant).unwrap();
                    assert_eq!(done.token, 14);
                    black_box(done);
                }

                bridge.submit_guest_cmd(grant, 15, &detach_cmd, 64).unwrap();
                let n2 = bridge.drain_service_tx_into(&mut tx);
                let seq2 = read_u64(&tx[..n2], 24);
                let rn2 = write_reply(
                    &mut rx,
                    Opcode::CtxDetachResource,
                    WireStatus::Ok,
                    cgen,
                    seq2,
                    &[],
                );
                bridge.push_service_rx(&rx[..rn2]).unwrap();
            }
            _ => {
                if include_create_unref {
                    bridge
                        .submit_guest_cmd(grant, 16, &create_blob2, 64)
                        .unwrap();
                    let n = bridge.drain_service_tx_into(&mut tx);
                    let seq = read_u64(&tx[..n], 24);
                    let mut bp = [0u8; 8];
                    bp[0..4].copy_from_slice(&1u32.to_le_bytes());
                    let rn =
                        write_reply(&mut rx, Opcode::CreateBlob, WireStatus::Ok, cgen, seq, &bp);
                    bridge.push_service_rx(&rx[..rn]).unwrap();
                    let _ = bridge
                        .pop_guest_completion_into(grant, &mut reply_buf)
                        .unwrap();

                    bridge
                        .submit_guest_cmd(grant, 17, &unref_blob2, 64)
                        .unwrap();
                    let n2 = bridge.drain_service_tx_into(&mut tx);
                    let seq2 = read_u64(&tx[..n2], 24);
                    let rn2 = write_reply(
                        &mut rx,
                        Opcode::UnrefResource,
                        WireStatus::Ok,
                        cgen,
                        seq2,
                        &[],
                    );
                    bridge.push_service_rx(&rx[..rn2]).unwrap();
                    bridge.drain_invalidated_resources_into(invalidated_buf);
                    invalidated_buf.clear();
                } else {
                    bridge
                        .submit_guest_cmd(grant, 16, &submit_plain, 64)
                        .unwrap();
                    let n = bridge.drain_service_tx_into(&mut tx);
                    let seq = read_u64(&tx[..n], 24);
                    let rn =
                        write_reply(&mut rx, Opcode::SubmitCmd, WireStatus::Ok, cgen, seq, &[]);
                    bridge.push_service_rx(&rx[..rn]).unwrap();
                }
            }
        }

        if use_zero_alloc_pop {
            let (_tok, len, action) = bridge
                .pop_guest_completion_into(grant, &mut reply_buf)
                .unwrap();
            assert_eq!(len, 24);
            assert!(action.is_none());
            black_box(&reply_buf);
        } else {
            let done = bridge.pop_guest_completion(grant).unwrap();
            black_box(done);
        }
    }
}

#[test]
fn wire_encoding_parity_between_frame_and_zero_alloc_writers() {
    let mut dq = VecDeque::new();
    let frame = Frame::submit_cmd(3, 17, 5, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    frame.encode_into(&mut dq).unwrap();
    let deque_bytes: Vec<u8> = dq.drain(..).collect();
    assert_eq!(deque_bytes, frame.encode().unwrap());

    let cmd_words = [9u8; 16];
    let f_fenced = Frame::submit_fenced(3, 18, 5, 1, 99, &cmd_words).unwrap();
    let mut prefix = [0u8; 24];
    prefix[0..4].copy_from_slice(&5u32.to_le_bytes());
    prefix[8..12].copy_from_slice(&1u32.to_le_bytes());
    prefix[16..24].copy_from_slice(&99u64.to_le_bytes());
    write_request_chunks(&mut dq, Opcode::SubmitFenced, 3, 18, &[&prefix, &cmd_words]).unwrap();
    let chunk_bytes: Vec<u8> = dq.drain(..).collect();
    assert_eq!(chunk_bytes, f_fenced.encode().unwrap());

    write_frame_chunks(&mut dq, Opcode::ClientOpen, 0x0E, 7, 1, &[]).unwrap();
    let mut open_frame = Frame::client_open(7, 1).unwrap();
    assert_eq!(
        dq.drain(..).collect::<Vec<u8>>(),
        open_frame.encode().unwrap()
    );
    open_frame.header.payload_len = 1;
    assert!(open_frame.encode_into(&mut dq).is_err());

    // Exercise additional constructors cleanly for full wire fidelity.
    for sample in [
        Frame::hello(1),
        Frame::gpu_telemetry(2).unwrap(),
        Frame::client_close(4, 3).unwrap(),
        Frame::get_capset(4, 4, 1, 0).unwrap(),
        Frame::ctx_create(4, 5, 1, 1, "test").unwrap(),
        Frame::ctx_destroy(4, 6, 1).unwrap(),
        Frame::ctx_attach_resource(4, 7, 1, 9).unwrap(),
        Frame::ctx_detach_resource(4, 8, 1, 9).unwrap(),
        Frame::create_blob(
            4,
            9,
            CreateBlobReq {
                res_handle: 9,
                ctx_id: 1,
                blob_mem: 2,
                blob_flags: 2,
                blob_id: 42,
                size: PAGE_4K,
            },
        )
        .unwrap(),
        Frame::display_copy(4, 10, 9, 64, 64, 256, 5).unwrap(),
        Frame::map_blob(4, 11, 9, 77).unwrap(),
        Frame::confirm_revocation(4, 12, 77).unwrap(),
        Frame::unmap_blob(4, 13, 9).unwrap(),
        Frame::unref_resource(4, 14, 9).unwrap(),
        Frame::create_fence(4, 15, 1, 0, 0, 12).unwrap(),
        Frame::poll_fences(4, 16).unwrap(),
        Frame::nvenc_init(
            4,
            17,
            NvencInitReq {
                width: 1280,
                height: 720,
                fps_num: 60,
                fps_den: 1,
                bitrate_bps: 8_000_000,
                max_bitrate_bps: 12_000_000,
                codec: 1,
                format: 1,
            },
        )
        .unwrap(),
        Frame::nvenc_bind_resource(
            4,
            18,
            NvencBindReq {
                res_handle: 9,
                slot_id: 0,
                pitch: 5120,
                mem_size: 4 << 20,
                offset: 0,
            },
        )
        .unwrap(),
        Frame::nvenc_encode_slot(4, 19, 0, 0, 1).unwrap(),
    ] {
        sample.encode_into(&mut dq).unwrap();
        let via_into: Vec<u8> = dq.drain(..).collect();
        assert_eq!(via_into, sample.encode().unwrap());
    }
}

#[test]
fn frame_decoder_try_next_frame_and_fence_decode_each_edge_cases() {
    let f1 = Frame::submit_cmd(2, 10, 1, &[1, 2, 3, 4])
        .unwrap()
        .encode()
        .unwrap();
    let f2 = Frame::poll_fences(2, 11).unwrap().encode().unwrap();

    let mut combined = Vec::new();
    combined.extend_from_slice(&f1);
    combined.extend_from_slice(&f2);

    let mut dec = FrameDecoder::new();
    // Feed in fragmented 7-byte chunks to stress compaction and partial boundaries.
    let mut seen = Vec::new();
    for chunk in combined.chunks(7) {
        dec.push_bytes(chunk).unwrap();
        while let Some(()) = dec
            .try_next_frame(|f| {
                seen.push((f.header, f.payload.to_vec()));
                Ok(())
            })
            .unwrap()
        {}
    }
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].0.seq, 10);
    assert_eq!(seen[1].0.seq, 11);

    // Repeat 2,000 cycles with split chunks to verify compaction stays bounded without error.
    for seq in 1..=2_000u64 {
        let mut wire = [0u8; HEADER_BYTES + 4];
        let hdr = FrameHeader {
            opcode: Opcode::PingWorker,
            status_or_flags: 0,
            payload_len: 4,
            client_generation: 2,
            seq,
        }
        .encode();
        wire[..HEADER_BYTES].copy_from_slice(&hdr);
        wire[HEADER_BYTES..].copy_from_slice(&(seq as u32).to_le_bytes());
        dec.push_bytes(&wire[..19]).unwrap();
        assert!(dec.try_next_frame(|_| Ok(())).unwrap().is_none());
        dec.push_bytes(&wire[19..]).unwrap();
        let got_seq = dec.try_next_frame(|f| Ok(f.header.seq)).unwrap().unwrap();
        assert_eq!(got_seq, seq);
    }

    // Overflow & corrupt header reset buffer cleanly.
    let huge = vec![0u8; (HEADER_BYTES + MAX_PAYLOAD) * 2 + 1];
    assert!(dec.push_bytes(&huge).is_err());

    let mut bad = FrameHeader {
        opcode: Opcode::PingWorker,
        status_or_flags: 0,
        payload_len: 0,
        client_generation: 1,
        seq: 1,
    }
    .encode();
    bad[0] = 0xFF; // corrupt magic
    dec.push_bytes(&bad).unwrap();
    assert!(dec.try_next_frame(|_| Ok(())).is_err());

    // FenceEvent::decode_each matches decode_list & rejects misaligned bytes.
    let mut ev_bytes = Vec::new();
    for i in 1..=4u64 {
        ev_bytes.extend_from_slice(&1u32.to_le_bytes());
        ev_bytes.extend_from_slice(&(i as u32).to_le_bytes());
        ev_bytes.extend_from_slice(&(i * 10).to_le_bytes());
    }
    let mut streamed = Vec::new();
    FenceEvent::decode_each(&ev_bytes, |ev| streamed.push(ev)).unwrap();
    assert_eq!(streamed, FenceEvent::decode_list(&ev_bytes).unwrap());
    assert!(FenceEvent::decode_each(&ev_bytes[..15], |_| {}).is_err());
}

#[test]
fn pop_guest_completion_into_matches_vec_output_for_small_and_large_replies() {
    let (mut bridge_vec, grant_vec) = setup_warm_bridge();
    let (mut bridge_buf, grant_buf) = setup_warm_bridge();

    // Large 408-byte reply (GET_DISPLAY_INFO)
    let mut disp_cmd = [0u8; 24];
    ctrl_hdr_into(&mut disp_cmd, VIRTIO_GPU_CMD_GET_DISPLAY_INFO, 0, 0, 0);
    bridge_vec
        .submit_guest_cmd(grant_vec, 21, &disp_cmd, 512)
        .unwrap();
    bridge_buf
        .submit_guest_cmd(grant_buf, 21, &disp_cmd, 512)
        .unwrap();

    let comp = bridge_vec.pop_guest_completion(grant_vec).unwrap();
    let mut dst = [0u8; 512];
    let (tok, len, action) = bridge_buf
        .pop_guest_completion_into(grant_buf, &mut dst)
        .unwrap();
    assert_eq!(tok, comp.token);
    assert_eq!(len, comp.reply.len());
    assert_eq!(action, comp.npt_action);
    assert_eq!(&dst[..len], comp.reply.as_slice());
    assert_eq!(
        u32::from_le_bytes(dst[0..4].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_DISPLAY_INFO
    );

    // Truncated caller buffer clips safely without panicking.
    bridge_buf
        .submit_guest_cmd(grant_buf, 22, &disp_cmd, 512)
        .unwrap();
    let mut tiny = [0u8; 24];
    let (tok2, len2, _) = bridge_buf
        .pop_guest_completion_into(grant_buf, &mut tiny)
        .unwrap();
    assert_eq!(tok2, 22);
    assert_eq!(len2, 24);

    // Error completion matches exact bytes (<= 32 B inline path).
    let mut bad_cmd = [0u8; 24];
    ctrl_hdr_into(&mut bad_cmd, 0x9999, 0, 0, 0);
    bridge_vec
        .submit_guest_cmd(grant_vec, 23, &bad_cmd, 64)
        .unwrap();
    bridge_buf
        .submit_guest_cmd(grant_buf, 23, &bad_cmd, 64)
        .unwrap();
    let err_comp = bridge_vec.pop_guest_completion(grant_vec).unwrap();
    let (tok3, len3, action3) = bridge_buf
        .pop_guest_completion_into(grant_buf, &mut dst)
        .unwrap();
    assert_eq!(tok3, err_comp.token);
    assert_eq!(&dst[..len3], err_comp.reply.as_slice());
    assert!(action3.is_none());
    assert_eq!(
        u32::from_le_bytes(dst[0..4].try_into().unwrap()),
        VIRTIO_GPU_RESP_ERR_UNSPEC
    );
    assert_eq!(
        GuestNptAction::Unmap {
            revocation_id: cranos_runtime::gpu_service::RevocationId(1),
            guest_range: 0..4096,
        },
        GuestNptAction::Unmap {
            revocation_id: cranos_runtime::gpu_service::RevocationId(1),
            guest_range: 0..4096,
        }
    );
    let _ = VIRTIO_GPU_RESP_OK_NODATA;
}

#[test]
fn steady_state_zero_heap_allocations_across_5000_venus_cycles() {
    let (mut bridge, grant) = setup_warm_bridge();
    let mut invalidated_buf = Vec::with_capacity(8);

    // Warm up > 512 fenced completions + unref invalidations + stream buffers before counting.
    run_mixed_venus_cycles(
        &mut bridge,
        grant,
        3_600,
        0,
        true,
        true,
        &mut invalidated_buf,
    );

    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    run_mixed_venus_cycles(
        &mut bridge,
        grant,
        5_000,
        4_000,
        true,
        true,
        &mut invalidated_buf,
    );
    TRACK_ALLOCS.with(|a| a.set(false));

    let allocs = ALLOC_COUNT.with(|c| c.get());
    let bytes = ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        allocs, 0,
        "steady-state Venus draw/fence/flush/attach/unref cycles allocated {allocs} times ({bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
#[ignore = "paired --release benchmark comparing pop_guest_completion vs zero-alloc pop_guest_completion_into"]
fn bench_50k_venus_cycles_release() {
    let (mut b_vec, g_vec) = setup_warm_bridge();
    let (mut b_buf, g_buf) = setup_warm_bridge();
    let mut inv_a = Vec::with_capacity(8);
    let mut inv_b = Vec::with_capacity(8);
    run_mixed_venus_cycles(&mut b_vec, g_vec, 1_500, 0, false, false, &mut inv_a);
    run_mixed_venus_cycles(&mut b_buf, g_buf, 1_500, 0, false, true, &mut inv_b);

    for pair in 1..=2usize {
        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t0 = Instant::now();
        run_mixed_venus_cycles(
            &mut b_vec,
            g_vec,
            50_000,
            pair * 60_000,
            false,
            false,
            &mut inv_a,
        );
        let dt_vec = t0.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let alloc_vec = ALLOC_COUNT.with(|c| c.get());
        let bytes_vec = ALLOC_BYTES.with(|b| b.get());

        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t1 = Instant::now();
        run_mixed_venus_cycles(
            &mut b_buf,
            g_buf,
            50_000,
            pair * 60_000,
            false,
            true,
            &mut inv_b,
        );
        let dt_buf = t1.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let alloc_buf = ALLOC_COUNT.with(|c| c.get());
        let bytes_buf = ALLOC_BYTES.with(|b| b.get());

        println!(
            "pair={pair} legacy_pop: elapsed_ms={:.3} ns_per_cycle={:.1} cycles_per_sec={:.0} allocs={alloc_vec} bytes={bytes_vec}",
            dt_vec.as_secs_f64() * 1e3,
            dt_vec.as_secs_f64() * 1e9 / 50_000.0,
            50_000.0 / dt_vec.as_secs_f64(),
        );
        println!(
            "pair={pair} zero_alloc_pop: elapsed_ms={:.3} ns_per_cycle={:.1} cycles_per_sec={:.0} allocs={alloc_buf} bytes={bytes_buf}",
            dt_buf.as_secs_f64() * 1e3,
            dt_buf.as_secs_f64() * 1e9 / 50_000.0,
            50_000.0 / dt_buf.as_secs_f64(),
        );
    }
}
