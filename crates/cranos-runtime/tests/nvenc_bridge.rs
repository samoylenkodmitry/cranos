use std::collections::BTreeMap;

use cranos_runtime::gpu_protocol::{
    Frame, FrameHeader, MAX_NVENC_SLOTS, MAX_PAYLOAD, Opcode, WireStatus,
};
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::nvenc_bridge::{
    GUEST_NVENC_HDR_BYTES, GUEST_NVENC_MAGIC, GUEST_NVENC_VERSION, GUEST_OP_BIND_RESOURCE,
    GUEST_OP_ENCODE_SLOT, GUEST_OP_HELLO, GUEST_OP_INIT, GUEST_OP_SHUTDOWN, GUEST_OP_UNBIND_SLOT,
    GUEST_STATUS_BUSY, GUEST_STATUS_ENCODE_ERROR, GUEST_STATUS_INVALID, GUEST_STATUS_OK,
    GUEST_STATUS_STALE_SLOT, GUEST_STATUS_UNAVAILABLE, LiveResourceInfo, NVENC_FLAG_FORCE_IDR,
    NVENC_SEQ_BIT, NvencBridge,
};

fn grant(client_gen: u64) -> ClientGrant {
    ClientGrant {
        service_generation: 1,
        client_generation: client_gen,
    }
}

fn build_guest_req(opcode: u16, seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(GUEST_NVENC_HDR_BYTES + payload.len());
    out.extend_from_slice(&GUEST_NVENC_MAGIC.to_le_bytes());
    out.extend_from_slice(&GUEST_NVENC_VERSION.to_le_bytes());
    out.extend_from_slice(&opcode.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn init_payload(w: u32, h: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    for v in [w, h, 90, 1, 80_000_000, 100_000_000, 0, 0] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    p
}

fn bind_payload(res_handle: u32, slot_id: u32, pitch: u32, mem_size: u64, offset: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    p.extend_from_slice(&res_handle.to_le_bytes());
    p.extend_from_slice(&slot_id.to_le_bytes());
    p.extend_from_slice(&pitch.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&mem_size.to_le_bytes());
    p.extend_from_slice(&offset.to_le_bytes());
    p
}

fn encode_payload(slot_id: u32, flags: u32, slot_gen: u64, frame_index: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(24);
    p.extend_from_slice(&slot_id.to_le_bytes());
    p.extend_from_slice(&flags.to_le_bytes());
    p.extend_from_slice(&slot_gen.to_le_bytes());
    p.extend_from_slice(&frame_index.to_le_bytes());
    p
}

fn parse_guest_reply(bytes: &[u8]) -> (u16, u32, u64, Vec<u8>) {
    assert!(bytes.len() >= GUEST_NVENC_HDR_BYTES);
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let ver = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    assert_eq!(magic, GUEST_NVENC_MAGIC);
    assert_eq!(ver, GUEST_NVENC_VERSION);
    let op = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    let status = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let seq = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    assert_eq!(bytes.len(), GUEST_NVENC_HDR_BYTES + len);
    (op, status, seq, bytes[GUEST_NVENC_HDR_BYTES..].to_vec())
}

fn service_reply(req: &Frame, status: WireStatus, payload: Vec<u8>) -> Frame {
    Frame {
        header: FrameHeader {
            opcode: req.header.opcode,
            status_or_flags: status as u32,
            payload_len: payload.len() as u32,
            client_generation: req.header.client_generation,
            seq: req.header.seq,
        },
        payload,
    }
}

#[test]
fn nvenc_bridge_reassembles_multichunk_frame_and_forces_initial_idr() {
    let g = grant(7);
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (7, 42),
        LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    let mut bridge = NvencBridge::new(true);
    bridge.register_client(g).unwrap();

    // 1. OP_HELLO
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 1, &[]), lookup)
        .unwrap();
    let (op, st, seq, body) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!((op, st, seq), (GUEST_OP_HELLO, GUEST_STATUS_OK, 1));
    assert_eq!(
        u32::from_le_bytes(body[0..4].try_into().unwrap()),
        MAX_NVENC_SLOTS
    );
    assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), 1);

    // 2. OP_INIT
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 2, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let init_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(init_req.header.opcode, Opcode::NvencInit);
    assert_ne!(init_req.header.seq & NVENC_SEQ_BIT, 0);
    assert!(NvencBridge::is_nvenc_service_frame(
        init_req.header.opcode,
        init_req.header.seq
    ));
    bridge
        .handle_service_frame(service_reply(&init_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (op, st, seq, _) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!((op, st, seq), (GUEST_OP_INIT, GUEST_STATUS_OK, 2));

    // 3. OP_BIND_RESOURCE (tiled pitch = 0, 8 MiB slice inside 16 MiB live blob)
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                3,
                &bind_payload(42, 1, 0, 8 << 20, 0),
            ),
            lookup,
        )
        .unwrap();
    let bind_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(bind_req.header.opcode, Opcode::NvencBindResource);
    bridge
        .handle_service_frame(service_reply(&bind_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (op, st, seq, body) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!((op, st, seq), (GUEST_OP_BIND_RESOURCE, GUEST_STATUS_OK, 3));
    let slot_gen = u64::from_le_bytes(body.try_into().unwrap());
    assert_ne!(slot_gen, 0);

    // 4. OP_ENCODE_SLOT with flags=0 on first frame MUST force NVENC_FLAG_FORCE_IDR on wire
    //    and reassemble a 600 KiB keyframe across 3 chunks cleanly!
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_ENCODE_SLOT, 4, &encode_payload(1, 0, slot_gen, 99)),
            lookup,
        )
        .unwrap();
    let enc_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(enc_req.header.opcode, Opcode::NvencEncodeSlot);
    let wire_flags = u32::from_le_bytes(enc_req.payload[4..8].try_into().unwrap());
    assert_eq!(wire_flags, NVENC_FLAG_FORCE_IDR);

    let full_bs: Vec<u8> = (0..(2 * MAX_PAYLOAD + 64 * 1024))
        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
        .collect();
    let first_chunk_len = MAX_PAYLOAD - 24;
    let mut enc_resp_payload = Vec::with_capacity(24 + first_chunk_len);
    enc_resp_payload.extend_from_slice(&99u64.to_le_bytes());
    enc_resp_payload.extend_from_slice(&(full_bs.len() as u32).to_le_bytes());
    enc_resp_payload.extend_from_slice(&(first_chunk_len as u32).to_le_bytes());
    enc_resp_payload.extend_from_slice(&1450u32.to_le_bytes());
    enc_resp_payload.extend_from_slice(&3u32.to_le_bytes());
    enc_resp_payload.extend_from_slice(&full_bs[..first_chunk_len]);
    bridge
        .handle_service_frame(
            service_reply(&enc_req, WireStatus::Ok, enc_resp_payload),
            lookup,
        )
        .unwrap();
    assert!(!bridge.has_guest_tx(g));

    // Chunk 2
    let c2_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(c2_req.header.opcode, Opcode::NvencReadChunk);
    let c2_off = u32::from_le_bytes(c2_req.payload[8..12].try_into().unwrap()) as usize;
    let c2_max = u32::from_le_bytes(c2_req.payload[12..16].try_into().unwrap()) as usize;
    assert_eq!(c2_off, first_chunk_len);
    assert_eq!(c2_max, MAX_PAYLOAD);
    bridge
        .handle_service_frame(
            service_reply(
                &c2_req,
                WireStatus::Ok,
                full_bs[c2_off..c2_off + c2_max].to_vec(),
            ),
            lookup,
        )
        .unwrap();
    assert!(!bridge.has_guest_tx(g));

    // Chunk 3 (tail)
    let c3_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(c3_req.header.opcode, Opcode::NvencReadChunk);
    let c3_off = u32::from_le_bytes(c3_req.payload[8..12].try_into().unwrap()) as usize;
    let c3_max = u32::from_le_bytes(c3_req.payload[12..16].try_into().unwrap()) as usize;
    assert_eq!(c3_off + c3_max, full_bs.len());
    bridge
        .handle_service_frame(
            service_reply(&c3_req, WireStatus::Ok, full_bs[c3_off..].to_vec()),
            lookup,
        )
        .unwrap();

    // Complete guest reply arrives once all chunks are reassembled.
    let reply_bytes = bridge.drain_guest_tx(g, full_bs.len() + 64);
    let (op, st, seq, body) = parse_guest_reply(&reply_bytes);
    assert_eq!((op, st, seq), (GUEST_OP_ENCODE_SLOT, GUEST_STATUS_OK, 4));
    assert_eq!(u64::from_le_bytes(body[0..8].try_into().unwrap()), 99);
    assert_eq!(
        u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize,
        full_bs.len()
    );
    assert_eq!(&body[24..], full_bs.as_slice());

    // 5. Second frame with flags=0 preserves P-frame flags=0 (does NOT force IDR again).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_ENCODE_SLOT,
                5,
                &encode_payload(1, 0, slot_gen, 100),
            ),
            lookup,
        )
        .unwrap();
    let enc2_req = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(
        u32::from_le_bytes(enc2_req.payload[4..8].try_into().unwrap()),
        0
    );
}

#[test]
fn nvenc_bridge_enforces_ownership_bounds_incarnation_and_transparent_unbind() {
    let g1 = grant(10);
    let g2 = grant(20);
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (10, 5),
        LiveResourceInfo {
            incarnation: 1,
            size: 8 << 20,
        },
    );
    resources.insert(
        (20, 9),
        LiveResourceInfo {
            incarnation: 1,
            size: 8 << 20,
        },
    );

    let mut bridge = NvencBridge::new(true);
    bridge.register_client(g1).unwrap();
    bridge.register_client(g2).unwrap();

    // Init g1 (2048x1024 -> min 8 MiB BGRA8)
    bridge
        .push_guest_rx(
            g1,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), |gr, rh| {
            resources.get(&(gr.client_generation, rh)).copied()
        })
        .unwrap();
    let _ = bridge.drain_guest_tx(g1, 1024);

    // Cross-client resource handle (belongs to g2, not g1) -> INVALID without hitting service.
    bridge
        .push_guest_rx(
            g1,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                2,
                &bind_payload(9, 0, 0, 8 << 20, 0),
            ),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    assert!(!bridge.has_service_tx());
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g1, 1024)).1,
        GUEST_STATUS_INVALID
    );

    // Undersized / bad pitch / overflowing offset -> INVALID without hitting service.
    for bad in [
        bind_payload(5, 0, 0, 16 << 20, 0), // mem_size > live.size
        bind_payload(5, 0, 0, 4 << 20, 0),  // mem_size < 2048*1024*4
        bind_payload(5, 0, 2048 * 4 - 4, 8 << 20, 0), // pitch < width*4
        bind_payload(5, 0, 2048 * 4, 8 << 20, 4096), // offset + pitch*h > mem_size
    ] {
        bridge
            .push_guest_rx(
                g1,
                &build_guest_req(GUEST_OP_BIND_RESOURCE, 3, &bad),
                |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
            )
            .unwrap();
        assert!(!bridge.has_service_tx());
        assert_eq!(
            parse_guest_reply(&bridge.drain_guest_tx(g1, 1024)).1,
            GUEST_STATUS_INVALID
        );
    }

    // Valid bind for (g1, res 5, incarnation 1)
    bridge
        .push_guest_rx(
            g1,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                4,
                &bind_payload(5, 0, 0, 8 << 20, 0),
            ),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    let bind_f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(
            service_reply(&bind_f, WireStatus::Ok, Vec::new()),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    let (_, st, _, body) = parse_guest_reply(&bridge.drain_guest_tx(g1, 1024));
    assert_eq!(st, GUEST_STATUS_OK);
    let slot_gen = u64::from_le_bytes(body.try_into().unwrap());

    // Recreate SAME numeric res_handle 5 with incarnation 2 (without calling invalidate_resource):
    // OP_ENCODE_SLOT detects incarnation mismatch, replies STALE_SLOT, and schedules InternalUnbind.
    resources.insert(
        (10, 5),
        LiveResourceInfo {
            incarnation: 2,
            size: 8 << 20,
        },
    );
    bridge
        .push_guest_rx(
            g1,
            &build_guest_req(GUEST_OP_ENCODE_SLOT, 5, &encode_payload(0, 1, slot_gen, 0)),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g1, 1024)).1,
        GUEST_STATUS_STALE_SLOT
    );
    let unbind_f = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(unbind_f.header.opcode, Opcode::NvencUnbindSlot);

    // While InternalUnbind is in flight, a fresh guest OP_BIND_RESOURCE is buffered transparently
    // (NOT rejected with BUSY!) and dispatched as soon as InternalUnbind completes!
    bridge
        .push_guest_rx(
            g1,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                6,
                &bind_payload(5, 0, 0, 8 << 20, 0),
            ),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    assert!(!bridge.has_guest_tx(g1));
    assert!(!bridge.has_service_tx());

    bridge
        .handle_service_frame(
            service_reply(&unbind_f, WireStatus::Ok, Vec::new()),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    let rebind_f = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(rebind_f.header.opcode, Opcode::NvencBindResource);

    // Invalidate resource 5 WHILE rebind is in flight -> reply STALE_SLOT + background unbind!
    bridge.invalidate_resource(g1, 5);
    bridge
        .handle_service_frame(
            service_reply(&rebind_f, WireStatus::Ok, Vec::new()),
            |gr, rh| resources.get(&(gr.client_generation, rh)).copied(),
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g1, 1024)).1,
        GUEST_STATUS_STALE_SLOT
    );
    let cleanup_unbind = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(cleanup_unbind.header.opcode, Opcode::NvencUnbindSlot);
}

#[test]
fn nvenc_bridge_recovers_on_guest_restart_busy_bad_chunk_and_service_death() {
    let g = grant(3);
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (3, 1),
        LiveResourceInfo {
            incarnation: 1,
            size: 8 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    let mut bridge = NvencBridge::new(true);
    bridge.register_client(g).unwrap();

    // Open session
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    // Concurrent second request while OP_INIT is in flight -> BUSY.
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 2, &[]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_BUSY
    );

    let init_f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&init_f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    // Guest crashes and restarts -> sends OP_HELLO while session is open -> emits OP_NVENC_SHUTDOWN
    // first, then answers OP_HELLO cleanly!
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 3, &[]), lookup)
        .unwrap();
    let sd_f = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(sd_f.header.opcode, Opcode::NvencShutdown);
    bridge
        .handle_service_frame(service_reply(&sd_f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    // Re-init + bind + trigger zero-length chunk failure -> clears session fail-closed.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 4, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let _ = bridge.drain_guest_tx(g, 1024);

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                5,
                &bind_payload(1, 0, 0, 8 << 20, 0),
            ),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let slot_gen = u64::from_le_bytes(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024))
            .3
            .try_into()
            .unwrap(),
    );

    // Unknown encode flag rejected immediately.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_ENCODE_SLOT,
                6,
                &encode_payload(0, 0x2, slot_gen, 0),
            ),
            lookup,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_INVALID
    );

    // Encode starts multi-chunk, then service returns zero-length chunk -> ENCODE_ERROR + cleared session.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_ENCODE_SLOT, 7, &encode_payload(0, 1, slot_gen, 1)),
            lookup,
        )
        .unwrap();
    let enc_f = bridge.pop_service_tx_frame().unwrap();
    let mut part = Vec::new();
    part.extend_from_slice(&1u64.to_le_bytes());
    part.extend_from_slice(&400_000u32.to_le_bytes());
    part.extend_from_slice(&100u32.to_le_bytes());
    part.extend_from_slice(&900u32.to_le_bytes());
    part.extend_from_slice(&3u32.to_le_bytes());
    part.extend_from_slice(&[0xAA; 100]);
    bridge
        .handle_service_frame(service_reply(&enc_f, WireStatus::Ok, part), lookup)
        .unwrap();
    let chunk_f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&chunk_f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Unbind on cleared session is idempotent OK, but OP_SHUTDOWN after an unconfirmed session
    // drop MUST fail closed (never falsely confirming teardown to a caller awaiting frame release).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_UNBIND_SLOT, 8, &[0; 8]),
            lookup,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 9, &[]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Service death mid-OP_INIT fails pending guest with UNAVAILABLE, and subsequent OP_SHUTDOWN
    // returns UNAVAILABLE (never OK).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 10, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let _ = bridge.pop_service_tx_frame().unwrap();
    bridge.mark_service_dead();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_UNAVAILABLE
    );
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 11, &[]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_UNAVAILABLE
    );

    // Malformed magic taints client fail-closed.
    assert!(bridge.push_guest_rx(g, &[0xFF; 24], lookup).is_err());
    assert!(bridge.is_client_tainted(g));
}

#[test]
fn init_success_with_unexpected_payload_must_not_ack_a_missing_session() {
    let mut bridge = NvencBridge::new(true);
    let g = grant(1);
    bridge.register_client(g).unwrap();
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            |_, _| None,
        )
        .unwrap();
    let req = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&req, WireStatus::Ok, vec![1]), |_, _| None)
        .unwrap();
    let (_, status, _, _) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!(status, GUEST_STATUS_ENCODE_ERROR);
}

#[test]
fn failed_shutdown_must_not_retire_frames_and_persists_until_confirmed_reinit() {
    let mut bridge = NvencBridge::new(true);
    let g = grant(1);
    bridge.register_client(g).unwrap();
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            |_, _| None,
        )
        .unwrap();
    let req = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&req, WireStatus::Ok, Vec::new()), |_, _| None)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    // Stalled worker causes GPU-service OP_NVENC_SHUTDOWN -> WireStatus::Renderer.
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 2, &[]), |_, _| None)
        .unwrap();
    let sd = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(sd.header.opcode, Opcode::NvencShutdown);
    bridge
        .handle_service_frame(
            service_reply(&sd, WireStatus::Renderer, Vec::new()),
            |_, _| None,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // A follow-up OP_SHUTDOWN must STILL refuse OK while teardown remains unconfirmed.
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 3, &[]), |_, _| None)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Once the single-threaded worker accepts a fresh OP_INIT and confirms OP_SHUTDOWN, clean
    // idempotent shutdown succeeds again.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 4, &init_payload(2048, 1024)),
            |_, _| None,
        )
        .unwrap();
    let reinit = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(reinit.header.opcode, Opcode::NvencInit);
    bridge
        .handle_service_frame(
            service_reply(&reinit, WireStatus::Ok, Vec::new()),
            |_, _| None,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 5, &[]), |_, _| None)
        .unwrap();
    let sd_ok = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&sd_ok, WireStatus::Ok, Vec::new()), |_, _| {
            None
        })
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );
    // Cleanly shut down client now treats redundant OP_SHUTDOWN as idempotent OK.
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 6, &[]), |_, _| None)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );
}

#[test]
fn bind_unbind_and_reset_paths_reject_non_empty_ok_and_propagate_failures() {
    let mut bridge = NvencBridge::new(true);
    let g = grant(1);
    bridge.register_client(g).unwrap();
    let lookup = |gr: ClientGrant, res: u32| {
        if gr == g && res == 7 {
            Some(LiveResourceInfo {
                incarnation: 1,
                size: 2048 * 1024 * 4,
            })
        } else {
            None
        }
    };

    // Start clean session.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    // Bind reply with WireStatus::Ok + 1-byte payload must return ENCODE_ERROR and drop session.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                2,
                &bind_payload(7, 0, 2048 * 4, 2048 * 1024 * 4, 0),
            ),
            lookup,
        )
        .unwrap();
    let bf = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&bf, WireStatus::Ok, vec![0x42]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Re-init + bind cleanly, then Unbind reply with Ok + 1-byte payload must fail closed.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 3, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                4,
                &bind_payload(7, 0, 2048 * 4, 2048 * 1024 * 4, 0),
            ),
            lookup,
        )
        .unwrap();
    let bf = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&bf, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_UNBIND_SLOT, 5, &[0; 8]),
            lookup,
        )
        .unwrap();
    let uf = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&uf, WireStatus::Ok, vec![1]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Re-init, then HelloReset failing with Renderer must propagate failure (never OK).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 6, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 7, &[]), lookup)
        .unwrap();
    let hr = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(hr.header.opcode, Opcode::NvencShutdown);
    bridge
        .handle_service_frame(service_reply(&hr, WireStatus::Renderer, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Re-init, then InitReset failing with Ok + unexpected payload must propagate failure and
    // must NOT chain OP_NVENC_INIT.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 8, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 9, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let ir = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(ir.header.opcode, Opcode::NvencShutdown);
    bridge
        .handle_service_frame(service_reply(&ir, WireStatus::Ok, vec![9]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );
    assert!(bridge.pop_service_tx_frame().is_none());

    // Shutdown with Ok + unexpected payload must ALSO fail closed (never OK).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 10, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 11, &[]), lookup)
        .unwrap();
    let sf = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&sf, WireStatus::Ok, vec![1]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );
}

#[test]
fn renderer_failure_on_encode_returns_encode_error_and_blocks_subsequent_shutdown_ok() {
    let mut bridge = NvencBridge::new(true);
    let g = grant(1);
    bridge.register_client(g).unwrap();
    let lookup = |gr: ClientGrant, res: u32| {
        if gr == g && res == 9 {
            Some(LiveResourceInfo {
                incarnation: 1,
                size: 2048 * 1024 * 4,
            })
        } else {
            None
        }
    };

    // Init + bind slot 0 cleanly.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                2,
                &bind_payload(9, 0, 2048 * 4, 2048 * 1024 * 4, 0),
            ),
            lookup,
        )
        .unwrap();
    let bf = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&bf, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (_, st, _, pl) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!(st, GUEST_STATUS_OK);
    let slot_gen = u64::from_le_bytes(pl[0..8].try_into().unwrap());

    // Supervisor hits encode worker deadline -> replies WireStatus::Renderer.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_ENCODE_SLOT, 3, &encode_payload(0, 1, slot_gen, 42)),
            lookup,
        )
        .unwrap();
    let ef = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(ef.header.opcode, Opcode::NvencEncodeSlot);
    bridge
        .handle_service_frame(service_reply(&ef, WireStatus::Renderer, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );

    // Follow-up GUEST_OP_SHUTDOWN must STILL refuse OK so the guest cannot retire an unconfirmed frame.
    bridge
        .push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 4, &[]), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_ENCODE_ERROR
    );
    assert!(bridge.pop_service_tx_frame().is_none());
}

#[test]
fn unref_and_same_id_recreate_during_inflight_encode_defers_unbind_and_rebinds_cleanly() {
    use std::cell::Cell;

    let mut bridge = NvencBridge::new(true);
    let g = grant(1);
    bridge.register_client(g).unwrap();
    let live_inc = Cell::new(Some(1u64));
    let lookup = |gr: ClientGrant, res: u32| {
        if gr == g && res == 7 {
            live_inc.get().map(|incarnation| LiveResourceInfo {
                incarnation,
                size: 2048 * 1024 * 4,
            })
        } else {
            None
        }
    };

    // Init + bind res 7 (inc=1) to slot 0.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            lookup,
        )
        .unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );

    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                2,
                &bind_payload(7, 0, 2048 * 4, 2048 * 1024 * 4, 0),
            ),
            lookup,
        )
        .unwrap();
    let bf1 = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(service_reply(&bf1, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (_, st, _, pl) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!(st, GUEST_STATUS_OK);
    let slot_gen1 = u64::from_le_bytes(pl[0..8].try_into().unwrap());

    // Submit encode on slot 0 (in flight on GPU-service).
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_ENCODE_SLOT,
                3,
                &encode_payload(0, 1, slot_gen1, 10),
            ),
            lookup,
        )
        .unwrap();
    let ef1 = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(ef1.header.opcode, Opcode::NvencEncodeSlot);

    // While Encode is in flight, guest UNREFs res 7 and immediately recreates the SAME ID 7 (inc=2).
    // Deferred UNBIND must NOT be sent prematurely while Encode is still in flight.
    live_inc.set(None);
    bridge.invalidate_resource(g, 7);
    assert!(bridge.pop_service_tx_frame().is_none());
    live_inc.set(Some(2));

    // In-flight Encode reply arrives -> rejected to guest as STALE_SLOT, AND deferred InternalUnbind
    // is emitted immediately!
    let mut enc_body = Vec::new();
    enc_body.extend_from_slice(&10u64.to_le_bytes());
    enc_body.extend_from_slice(&4u32.to_le_bytes());
    enc_body.extend_from_slice(&4u32.to_le_bytes());
    enc_body.extend_from_slice(&800u32.to_le_bytes());
    enc_body.extend_from_slice(&3u32.to_le_bytes());
    enc_body.extend_from_slice(&[0, 0, 0, 1]);
    bridge
        .handle_service_frame(
            service_reply(&ef1, WireStatus::Ok, enc_body.clone()),
            lookup,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_STALE_SLOT
    );
    let unbind_f = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(unbind_f.header.opcode, Opcode::NvencUnbindSlot);

    // Guest immediately sends Bind for recreated res 7 (inc=2) while InternalUnbind is in flight;
    // bridge buffers it transparently (never BUSY) and dispatches it right after InternalUnbind acks.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_BIND_RESOURCE,
                4,
                &bind_payload(7, 0, 2048 * 4, 2048 * 1024 * 4, 0),
            ),
            lookup,
        )
        .unwrap();
    assert!(bridge.drain_guest_tx(g, 1024).is_empty());
    assert!(bridge.pop_service_tx_frame().is_none());

    bridge
        .handle_service_frame(service_reply(&unbind_f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let bf2 = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(bf2.header.opcode, Opcode::NvencBindResource);
    bridge
        .handle_service_frame(service_reply(&bf2, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (_, st2, _, pl2) = parse_guest_reply(&bridge.drain_guest_tx(g, 1024));
    assert_eq!(st2, GUEST_STATUS_OK);
    let slot_gen2 = u64::from_le_bytes(pl2[0..8].try_into().unwrap());
    assert!(slot_gen2 > slot_gen1);

    // Stale slot_gen1 is still rejected, while fresh slot_gen2 encodes cleanly.
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_ENCODE_SLOT,
                5,
                &encode_payload(0, 1, slot_gen1, 11),
            ),
            lookup,
        )
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_STALE_SLOT
    );
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(
                GUEST_OP_ENCODE_SLOT,
                6,
                &encode_payload(0, 1, slot_gen2, 12),
            ),
            lookup,
        )
        .unwrap();
    let ef2 = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(ef2.header.opcode, Opcode::NvencEncodeSlot);
    let mut enc_body2 = Vec::new();
    enc_body2.extend_from_slice(&12u64.to_le_bytes());
    enc_body2.extend_from_slice(&4u32.to_le_bytes());
    enc_body2.extend_from_slice(&4u32.to_le_bytes());
    enc_body2.extend_from_slice(&750u32.to_le_bytes());
    enc_body2.extend_from_slice(&3u32.to_le_bytes());
    enc_body2.extend_from_slice(&[0, 0, 0, 1]);
    bridge
        .handle_service_frame(service_reply(&ef2, WireStatus::Ok, enc_body2), lookup)
        .unwrap();
    assert_eq!(
        parse_guest_reply(&bridge.drain_guest_tx(g, 1024)).1,
        GUEST_STATUS_OK
    );
}

#[test]
fn taint_during_inflight_init_and_tx_overflow_release_encoder_with_no_success_reply() {
    // Part 1: guest channel fails with malformed header while OP_NVENC_INIT is in flight.
    // Late WireStatus::Ok must emit InternalShutdown and leave zero success reply on the channel.
    let mut bridge = NvencBridge::new(true);
    let g = grant(31);
    bridge.register_client(g).unwrap();
    bridge
        .push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
            |_, _| None,
        )
        .unwrap();
    let init = bridge.pop_service_tx_frame().unwrap();
    assert_eq!(init.header.opcode, Opcode::NvencInit);
    let mut broken = build_guest_req(GUEST_OP_HELLO, 2, &[]);
    broken[0] = 0;
    assert!(bridge.push_guest_rx(g, &broken, |_, _| None).is_err());
    assert!(bridge.is_client_tainted(g));
    bridge
        .handle_service_frame(service_reply(&init, WireStatus::Ok, Vec::new()), |_, _| {
            None
        })
        .unwrap();
    let sd = bridge
        .pop_service_tx_frame()
        .expect("late INIT after taint must emit OP_NVENC_SHUTDOWN");
    assert_eq!(sd.header.opcode, Opcode::NvencShutdown);
    assert!(
        bridge.drain_guest_tx(g, 1024).is_empty(),
        "tainted channel must not emit a success reply"
    );
    bridge
        .handle_service_frame(service_reply(&sd, WireStatus::Ok, Vec::new()), |_, _| None)
        .unwrap();
    assert!(!bridge.has_pending_service_ops());

    // Part 2: output buffer overflow on a live session's reply taints the channel, discards the
    // channel output, and immediately emits OP_NVENC_SHUTDOWN to release encoder ownership.
    let mut b2 = NvencBridge::new(true);
    let g2 = grant(32);
    b2.register_client(g2).unwrap();
    let lookup = |gr: ClientGrant, res: u32| {
        if gr == g2 && res == 5 {
            Some(LiveResourceInfo {
                incarnation: 1,
                size: 2048 * 1024 * 4,
            })
        } else {
            None
        }
    };
    b2.push_guest_rx(
        g2,
        &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1024)),
        lookup,
    )
    .unwrap();
    let f = b2.pop_service_tx_frame().unwrap();
    b2.handle_service_frame(service_reply(&f, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    // Leave the INIT reply unread, bind slot 0, and produce a large multi-chunk frame without
    // draining tx_buf so a second encoded frame overflows MAX_GUEST_TX_BUFFER.
    b2.push_guest_rx(
        g2,
        &build_guest_req(
            GUEST_OP_BIND_RESOURCE,
            2,
            &bind_payload(5, 0, 2048 * 4, 2048 * 1024 * 4, 0),
        ),
        lookup,
    )
    .unwrap();
    let bf = b2.pop_service_tx_frame().unwrap();
    b2.handle_service_frame(service_reply(&bf, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    // Drain just the INIT + BIND replies (56 B) to read slot_gen, then fill tx_buf near the cap
    // by encoding two 2.5 MiB frames without draining tx_buf.
    let init_and_bind = b2.drain_guest_tx(g2, 1024);
    assert_eq!(init_and_bind.len(), 24 + 32);
    let slot_gen = u64::from_le_bytes(init_and_bind[48..56].try_into().unwrap());

    let push_2_5m_frame = |bridge: &mut NvencBridge, seq: u64, fidx: u64| {
        let total_len: usize = 2_600_000;
        let first_chunk = 200_000usize;
        bridge
            .push_guest_rx(
                g2,
                &build_guest_req(
                    GUEST_OP_ENCODE_SLOT,
                    seq,
                    &encode_payload(0, 1, slot_gen, fidx),
                ),
                lookup,
            )
            .unwrap();
        let ef = bridge.pop_service_tx_frame().unwrap();
        let mut body = Vec::with_capacity(24 + first_chunk);
        body.extend_from_slice(&fidx.to_le_bytes());
        body.extend_from_slice(&(total_len as u32).to_le_bytes());
        body.extend_from_slice(&(first_chunk as u32).to_le_bytes());
        body.extend_from_slice(&1000u32.to_le_bytes());
        body.extend_from_slice(&3u32.to_le_bytes());
        body.resize(24 + first_chunk, 0x55);
        bridge
            .handle_service_frame(service_reply(&ef, WireStatus::Ok, body), lookup)
            .unwrap();
        let mut sent = first_chunk;
        while sent < total_len {
            let cf = bridge.pop_service_tx_frame().unwrap();
            assert_eq!(cf.header.opcode, Opcode::NvencReadChunk);
            let max_len = u32::from_le_bytes(cf.payload[12..16].try_into().unwrap()) as usize;
            let take = (total_len - sent).min(max_len);
            bridge
                .handle_service_frame(service_reply(&cf, WireStatus::Ok, vec![0x55; take]), lookup)
                .unwrap();
            sent += take;
        }
    };
    push_2_5m_frame(&mut b2, 3, 1);
    assert!(!b2.is_client_tainted(g2));
    // Second 2.5 MiB frame without draining tx_buf overflows MAX_GUEST_TX_BUFFER (~4 MiB).
    push_2_5m_frame(&mut b2, 4, 2);
    assert!(b2.is_client_tainted(g2));
    let sd2 = b2
        .pop_service_tx_frame()
        .expect("tx_buf overflow on live session must emit OP_NVENC_SHUTDOWN");
    assert_eq!(sd2.header.opcode, Opcode::NvencShutdown);
    assert!(
        b2.drain_guest_tx(g2, 1024).is_empty(),
        "overflow-tainted channel must clear unread output"
    );
    assert!(!b2.has_active_session(g2));
    assert!(!b2.has_any_guest_tx());
    assert_eq!(b2.total_guest_tx_bytes(), 0);
}

#[test]
fn nvenc_bridge_wakeup_predicates_track_session_tx_and_service_death() {
    let g1 = grant(41);
    let g2 = grant(42);
    let lookup = |_: ClientGrant, _: u32| None;
    let mut b = NvencBridge::new(true);
    b.register_client(g1).unwrap();
    b.register_client(g2).unwrap();

    assert!(!b.has_active_session(g1));
    assert!(!b.has_active_session(g2));
    assert!(!b.has_any_guest_tx());
    assert_eq!(b.service_tx_count(), 0);

    // INIT queues a service frame and activates the session for g1 only after reply.
    b.push_guest_rx(
        g1,
        &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1094)),
        lookup,
    )
    .unwrap();
    assert_eq!(b.service_tx_count(), 1);
    assert!(!b.has_active_session(g1));

    let init_req = b.pop_service_tx_frame().unwrap();
    assert_eq!(b.service_tx_count(), 0);
    b.handle_service_frame(service_reply(&init_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    assert!(b.has_active_session(g1));
    assert!(!b.has_active_session(g2));
    assert!(b.has_any_guest_tx());
    assert_eq!(b.total_guest_tx_bytes(), GUEST_NVENC_HDR_BYTES);

    // Draining g1's reply clears TX readiness while keeping the active VR session live.
    let _ = b.drain_guest_tx(g1, 256);
    assert!(!b.has_any_guest_tx());
    assert_eq!(b.total_guest_tx_bytes(), 0);
    assert!(b.has_active_session(g1));

    // Service death clears active sessions and enqueues error replies only for in-flight requests.
    b.mark_service_dead();
    assert!(!b.has_active_session(g1));
    assert!(!b.has_active_session(g2));
}

#[test]
fn nvenc_bridge_completed_frames_tracks_delivered_frames_and_renews_headless_vr_budget() {
    use cranos_runtime::guest::{Budget, Window};
    use cranos_runtime::surface::Binding;

    let g = grant(55);
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (55, 7),
        LiveResourceInfo {
            incarnation: 1,
            size: 16 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    let mut b = NvencBridge::new(true);
    b.register_client(g).unwrap();
    assert!(!b.has_active_session(g));
    assert_eq!(b.completed_frames(g), 0);

    let id = Binding {
        instance: 9,
        surface: 1,
    };
    // Before OP_INIT, a headless VR guest (window_presents == 0) cannot renew its budget.
    let mut budget = Budget::new(Some(Window::Application(id, None, None)), 10, 2);
    budget.exited();
    budget.suspend(8, true, b.has_active_session(g));
    assert!(budget.can_enter(1));
    assert!(!budget.can_enter(2));

    // OP_INIT activates the session: idle yields renew budget, while busy-loops still expire.
    b.push_guest_rx(
        g,
        &build_guest_req(GUEST_OP_INIT, 1, &init_payload(2048, 1094)),
        lookup,
    )
    .unwrap();
    let init_req = b.pop_service_tx_frame().unwrap();
    b.handle_service_frame(service_reply(&init_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let _ = b.drain_guest_tx(g, 256);
    assert!(b.has_active_session(g));
    assert_eq!(b.completed_frames(g), 0);

    let mut vr_budget = Budget::new(Some(Window::Application(id, None, None)), 10, 2);
    vr_budget.exited();
    // Idle yield with active NVENC session renews full allowance.
    vr_budget.suspend(8, true, b.has_active_session(g));
    assert!(vr_budget.can_enter(9));
    // Non-idle slice with no new encoded frame still drains budget (hung guest protection).
    vr_budget.suspend(8, false, b.has_active_session(g));
    assert!(vr_budget.can_enter(1));
    assert!(!vr_budget.can_enter(2));

    // Bind slot 0 and complete one single-chunk encoded frame.
    b.push_guest_rx(
        g,
        &build_guest_req(
            GUEST_OP_BIND_RESOURCE,
            2,
            &bind_payload(7, 0, 0, 12 << 20, 0),
        ),
        lookup,
    )
    .unwrap();
    let bind_req = b.pop_service_tx_frame().unwrap();
    b.handle_service_frame(service_reply(&bind_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let (_, st, _, body) = parse_guest_reply(&b.drain_guest_tx(g, 256));
    assert_eq!(st, GUEST_STATUS_OK);
    let slot_gen = u64::from_le_bytes(body.try_into().unwrap());

    let mut last_frames = b.completed_frames(g);
    b.push_guest_rx(
        g,
        &build_guest_req(GUEST_OP_ENCODE_SLOT, 3, &encode_payload(0, 0, slot_gen, 1)),
        lookup,
    )
    .unwrap();
    let enc_req = b.pop_service_tx_frame().unwrap();
    let bs1 = [0x00u8, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAA, 0xBB];
    let mut enc_resp = Vec::with_capacity(24 + bs1.len());
    enc_resp.extend_from_slice(&1u64.to_le_bytes());
    enc_resp.extend_from_slice(&(bs1.len() as u32).to_le_bytes());
    enc_resp.extend_from_slice(&(bs1.len() as u32).to_le_bytes());
    enc_resp.extend_from_slice(&900u32.to_le_bytes());
    enc_resp.extend_from_slice(&3u32.to_le_bytes());
    enc_resp.extend_from_slice(&bs1);
    b.handle_service_frame(service_reply(&enc_req, WireStatus::Ok, enc_resp), lookup)
        .unwrap();
    let _ = b.drain_guest_tx(g, 1024);
    assert_eq!(b.completed_frames(g), 1);

    // Completed hardware frame renews even a 100%-CPU VR guest without VMEXIT_HLT.
    let progressed = b.has_active_session(g) && b.completed_frames(g) > last_frames;
    assert!(progressed);
    last_frames = b.completed_frames(g);
    vr_budget.suspend(1, progressed, b.has_active_session(g));
    assert!(vr_budget.can_enter(9));

    // Multi-chunk frame advances completed_frames only after the final chunk arrives.
    b.push_guest_rx(
        g,
        &build_guest_req(GUEST_OP_ENCODE_SLOT, 4, &encode_payload(0, 0, slot_gen, 2)),
        lookup,
    )
    .unwrap();
    let enc2 = b.pop_service_tx_frame().unwrap();
    let full_bs: Vec<u8> = vec![0x5Au8; MAX_PAYLOAD + 64];
    let first_len = MAX_PAYLOAD - 24;
    let mut p1 = Vec::with_capacity(24 + first_len);
    p1.extend_from_slice(&2u64.to_le_bytes());
    p1.extend_from_slice(&(full_bs.len() as u32).to_le_bytes());
    p1.extend_from_slice(&(first_len as u32).to_le_bytes());
    p1.extend_from_slice(&1100u32.to_le_bytes());
    p1.extend_from_slice(&1u32.to_le_bytes());
    p1.extend_from_slice(&full_bs[..first_len]);
    b.handle_service_frame(service_reply(&enc2, WireStatus::Ok, p1), lookup)
        .unwrap();
    assert_eq!(b.completed_frames(g), 1);
    let chunk_req = b.pop_service_tx_frame().unwrap();
    b.handle_service_frame(
        service_reply(&chunk_req, WireStatus::Ok, full_bs[first_len..].to_vec()),
        lookup,
    )
    .unwrap();
    let _ = b.drain_guest_tx(g, full_bs.len() + 256);
    assert_eq!(b.completed_frames(g), 2);
    assert!(b.completed_frames(g) > last_frames);
    last_frames = b.completed_frames(g);

    // Invalidated in-flight encode returns STALE_SLOT and must NOT increment completed_frames.
    b.push_guest_rx(
        g,
        &build_guest_req(GUEST_OP_ENCODE_SLOT, 5, &encode_payload(0, 0, slot_gen, 3)),
        lookup,
    )
    .unwrap();
    let enc3 = b.pop_service_tx_frame().unwrap();
    b.invalidate_resource(g, 7);
    let mut enc3_resp = Vec::with_capacity(24 + bs1.len());
    enc3_resp.extend_from_slice(&3u64.to_le_bytes());
    enc3_resp.extend_from_slice(&(bs1.len() as u32).to_le_bytes());
    enc3_resp.extend_from_slice(&(bs1.len() as u32).to_le_bytes());
    enc3_resp.extend_from_slice(&800u32.to_le_bytes());
    enc3_resp.extend_from_slice(&1u32.to_le_bytes());
    enc3_resp.extend_from_slice(&bs1);
    b.handle_service_frame(service_reply(&enc3, WireStatus::Ok, enc3_resp), lookup)
        .unwrap();
    let (_, st3, _, _) = parse_guest_reply(&b.drain_guest_tx(g, 256));
    assert_eq!(st3, GUEST_STATUS_STALE_SLOT);
    assert_eq!(b.completed_frames(g), last_frames);
    // Complete the deferred internal unbind queued by invalidate_resource before OP_SHUTDOWN.
    let unbind_req = b.pop_service_tx_frame().unwrap();
    assert_eq!(unbind_req.header.opcode, Opcode::NvencUnbindSlot);
    b.handle_service_frame(
        service_reply(&unbind_req, WireStatus::Ok, Vec::new()),
        lookup,
    )
    .unwrap();

    // OP_SHUTDOWN keeps completed_frames monotonic so re-init does not fake new progress.
    b.push_guest_rx(g, &build_guest_req(GUEST_OP_SHUTDOWN, 6, &[]), lookup)
        .unwrap();
    let sd_req = b.pop_service_tx_frame().unwrap();
    assert_eq!(sd_req.header.opcode, Opcode::NvencShutdown);
    b.handle_service_frame(service_reply(&sd_req, WireStatus::Ok, Vec::new()), lookup)
        .unwrap();
    let _ = b.drain_guest_tx(g, 256);
    assert!(!b.has_active_session(g));
    assert_eq!(b.completed_frames(g), 2);

    // Tainting the client clears completed_frames to 0.
    assert!(
        b.push_guest_rx(g, &[0u8; GUEST_NVENC_HDR_BYTES], lookup)
            .is_err()
    );
    assert!(b.is_client_tainted(g));
    assert_eq!(b.completed_frames(g), 0);
}

#[test]
fn drain_guest_tx_into_handles_partial_and_wrapped_buffers() {
    let mut b = NvencBridge::new(true);
    let g = grant(42);
    b.register_client(g).unwrap();
    let lookup = |_: ClientGrant, _: u32| None;

    // Empty destination and unknown grant return 0 without draining.
    assert_eq!(b.drain_guest_tx_into(grant(99), &mut [0u8; 16]), 0);
    assert_eq!(b.drain_guest_tx_into(g, &mut []), 0);

    // Queue multiple HELLO replies with partial drains between pushes to exercise VecDeque wraparound.
    let frame_len = GUEST_NVENC_HDR_BYTES + 16;
    b.push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 1, &[]), lookup)
        .unwrap();
    let mut first_part = [0u8; 10];
    assert_eq!(b.drain_guest_tx_into(g, &mut first_part), 10);
    assert!(b.has_guest_tx(g));

    b.push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 2, &[]), lookup)
        .unwrap();
    let mut mid_part = [0u8; 45];
    assert_eq!(b.drain_guest_tx_into(g, &mut mid_part), 45);
    assert!(b.has_guest_tx(g));

    b.push_guest_rx(g, &build_guest_req(GUEST_OP_HELLO, 3, &[]), lookup)
        .unwrap();

    let mut rest = [0u8; 128];
    let n = b.drain_guest_tx_into(g, &mut rest);
    assert!(!b.has_guest_tx(g));
    assert_eq!(b.drain_guest_tx_into(g, &mut rest), 0);

    let mut full = Vec::new();
    full.extend_from_slice(&first_part);
    full.extend_from_slice(&mid_part);
    full.extend_from_slice(&rest[..n]);
    assert_eq!(full.len(), frame_len * 3);

    for (i, expected_seq) in [1u64, 2, 3].into_iter().enumerate() {
        let (op, st, seq, body) = parse_guest_reply(&full[i * frame_len..(i + 1) * frame_len]);
        assert_eq!(
            (op, st, seq, body.len()),
            (GUEST_OP_HELLO, GUEST_STATUS_OK, expected_seq, 16)
        );
    }
}

mod vr_delivery {
    use super::*;
    use cranos_runtime::nvenc_bridge::{
        GUEST_OP_ENCODE_TO_VR_BUS as VR, NVENC_FLAG_SUBMIT_VR_BUS as SUBMIT,
    };
    const EYES: [[f32; 7]; 2] = [
        [0., 0., 0., 1., -0.03, 1.7, 0.],
        [0., 0., 0., 1., 0.03, 1.7, 0.],
    ];

    fn lookup(g: ClientGrant, r: u32) -> Option<LiveResourceInfo> {
        (g == grant(7) && r == 55).then_some(LiveResourceInfo {
            incarnation: 1,
            size: 16 << 20,
        })
    }
    fn setup() -> (NvencBridge, Vec<u8>) {
        let mut b = NvencBridge::new(true);
        let g = grant(7);
        b.register_client(g).unwrap();
        b.register_client(grant(8)).unwrap();
        let mut reply = vec![];
        for (op, data) in [
            (GUEST_OP_INIT, init_payload(2048, 1094)),
            (GUEST_OP_BIND_RESOURCE, bind_payload(55, 0, 0, 12 << 20, 0)),
        ] {
            b.push_guest_rx(g, &build_guest_req(op, op as u64, &data), lookup)
                .unwrap();
            let service = b.pop_service_tx_frame().unwrap();
            b.handle_service_frame(service_reply(&service, WireStatus::Ok, vec![]), lookup)
                .unwrap();
            let (_, st, _, body) = parse_guest_reply(&b.drain_guest_tx(g, 256));
            assert_eq!(st, GUEST_STATUS_OK);
            reply = body;
        }
        let mut p = encode_payload(0, SUBMIT, u64::from_le_bytes(reply.try_into().unwrap()), 91);
        p.extend(12345678u64.to_le_bytes());
        p.extend(87654321u64.to_le_bytes());
        (b, p)
    }
    fn submit(b: &mut NvencBridge, p: &[u8]) {
        b.push_guest_rx(grant(7), &build_guest_req(VR, 43, p), lookup)
            .unwrap();
    }
    fn reply(b: &mut NvencBridge, expected: u32) -> Vec<u8> {
        let (op, st, seq, body) = parse_guest_reply(&b.drain_guest_tx(grant(7), usize::MAX));
        assert_eq!((op, st, seq), (VR, expected, 43));
        body
    }
    fn start(b: &mut NvencBridge, total: u32, chunk: &[u8]) -> u32 {
        let enc = b.pop_service_tx_frame().unwrap();
        assert_eq!(enc.header.opcode, Opcode::NvencEncodeSlot);
        let flags = u32::from_le_bytes(enc.payload[4..8].try_into().unwrap());
        let mut bytes = 91u64.to_le_bytes().to_vec();
        for v in [total, chunk.len() as u32, 853, 3] {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(chunk);
        b.handle_service_frame(service_reply(&enc, WireStatus::Ok, bytes), lookup)
            .unwrap();
        flags
    }
    fn finish(b: &mut NvencBridge, bytes: Vec<u8>) {
        let req = b.pop_service_tx_frame().unwrap();
        assert_eq!(req.header.opcode, Opcode::NvencReadChunk);
        b.handle_service_frame(service_reply(&req, WireStatus::Ok, bytes), lookup)
            .unwrap();
    }

    #[test]
    fn multichunk_frame_reaches_only_the_host_with_exact_rendered_poses() {
        let (mut b, mut p) = setup();
        let g = grant(7);
        b.set_vr_bus_enabled(g, true).unwrap();
        for f in EYES.into_iter().flatten() {
            p.extend(f.to_le_bytes());
        }
        submit(&mut b, &p);
        let total = MAX_PAYLOAD + 31;
        assert_eq!(
            start(&mut b, total as u32, &vec![7; MAX_PAYLOAD - 24]),
            NVENC_FLAG_FORCE_IDR
        );
        assert!(b.pop_vr_eye_frame(g).is_none());
        assert!(!b.has_guest_tx(g));
        finish(&mut b, vec![8; 55]);
        let ack = reply(&mut b, GUEST_STATUS_OK);
        assert_eq!(ack.len(), 24);
        assert_eq!(ack[..8], 91u64.to_le_bytes());
        assert_eq!(ack[8..12], (total as u32).to_le_bytes());
        assert!(b.pop_vr_eye_frame(grant(8)).is_none());
        assert!(
            b.pop_vr_eye_frame(ClientGrant {
                service_generation: 2,
                ..g
            })
            .is_none()
        );
        let frame = b.pop_vr_eye_frame(g).unwrap();
        assert_eq!(
            (
                frame.frame_index,
                frame.width,
                frame.height,
                frame.pose_seq,
                frame.target_display_ns
            ),
            (91, 2048, 1094, 12345678, 87654321)
        );
        assert_eq!(frame.eye_poses, Some(EYES));
        assert_eq!((frame.encode_us, frame.picture_type), (853, 3));
        assert_eq!(
            frame.bitstream,
            [vec![7; MAX_PAYLOAD - 24], vec![8; 55]].concat()
        );
        assert_eq!(b.completed_frames(g), 1);
        assert!(b.pop_vr_eye_frame(g).is_none());
    }
    #[test]
    fn grant_and_payload_checks_precede_gpu_submission() {
        let (mut b, p) = setup();
        let g = grant(7);
        assert!(
            b.set_vr_bus_enabled(
                ClientGrant {
                    service_generation: 2,
                    ..g
                },
                true
            )
            .is_err()
        );
        b.set_vr_bus_enabled(grant(8), true).unwrap();
        submit(&mut b, &p);
        reply(&mut b, GUEST_STATUS_UNAVAILABLE);
        b.set_vr_bus_enabled(g, true).unwrap();
        let mut noflag = p.clone();
        noflag[4] = 0;
        let mut nan = p.clone();
        for f in EYES.into_iter().flatten() {
            nan.extend(f.to_le_bytes());
        }
        nan[92..].copy_from_slice(&f32::NAN.to_le_bytes());
        for invalid in [&p[..24], &p[..39], &noflag, &nan, &nan[..95]] {
            submit(&mut b, invalid);
            reply(&mut b, GUEST_STATUS_INVALID);
        }
        b.push_guest_rx(
            g,
            &build_guest_req(GUEST_OP_ENCODE_SLOT, 54, &p[..24]),
            lookup,
        )
        .unwrap();
        assert_eq!(
            parse_guest_reply(&b.drain_guest_tx(g, 256)).1,
            GUEST_STATUS_INVALID
        );
        assert!(b.pop_service_tx_frame().is_none());
    }
    #[test]
    fn revocation_cancels_inflight_chunks_and_discards_completed_frames() {
        let (mut b, p) = setup();
        let g = grant(7);
        b.set_vr_bus_enabled(g, true).unwrap();
        submit(&mut b, &p);
        start(&mut b, 1, &[6]);
        reply(&mut b, GUEST_STATUS_OK);
        submit(&mut b, &p);
        assert_eq!(start(&mut b, 2, &[1]), 0);
        b.set_vr_bus_enabled(g, false).unwrap();
        b.set_vr_bus_enabled(g, true).unwrap();
        finish(&mut b, vec![2]);
        reply(&mut b, GUEST_STATUS_STALE_SLOT);
        assert!(b.pop_vr_eye_frame(g).is_none());
        submit(&mut b, &p);
        assert_eq!(start(&mut b, 2, &[2]), NVENC_FLAG_FORCE_IDR);
        finish(&mut b, vec![]);
        reply(&mut b, GUEST_STATUS_ENCODE_ERROR);
        assert!(b.pop_vr_eye_frame(g).is_none());
    }
    #[test]
    fn full_queue_refuses_submission_until_drained_and_service_death_clears_it() {
        let (mut b, p) = setup();
        let g = grant(7);
        b.set_vr_bus_enabled(g, true).unwrap();
        for n in 0..2 {
            submit(&mut b, &p);
            start(&mut b, 1, &[n]);
            assert_eq!(reply(&mut b, GUEST_STATUS_OK).len(), 24);
        }
        submit(&mut b, &p);
        reply(&mut b, GUEST_STATUS_BUSY);
        assert!(b.pop_service_tx_frame().is_none());
        let first = b.pop_vr_eye_frame(g).unwrap();
        assert_eq!(first.bitstream, vec![0]);
        assert_eq!(first.eye_poses, None);
        submit(&mut b, &p);
        assert!(b.pop_service_tx_frame().is_some());
        b.mark_service_dead();
        reply(&mut b, GUEST_STATUS_UNAVAILABLE);
        assert!(b.pop_vr_eye_frame(g).is_none());
    }
}
