use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::gpu_protocol::{
    Frame, FrameDecoder, FrameHeader, HEADER_BYTES, MAX_PAYLOAD, NvencBindReq, NvencEncodeResp,
    NvencEncodeRespRef, NvencInitReq, Opcode, PfnRun, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, HOST_NVENC_GEN_MIN, ShmWindow};
use cranos_runtime::host_nvenc::{HostNvencEvent, HostNvencPool};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::nvenc_bridge::{
    GUEST_NVENC_HDR_BYTES, GUEST_NVENC_MAGIC, GUEST_NVENC_VERSION, GUEST_OP_BIND_RESOURCE,
    GUEST_OP_ENCODE_SLOT, GUEST_OP_ENCODE_TO_VR_BUS, GUEST_OP_INIT, GUEST_OP_SHUTDOWN,
    GUEST_OP_UNBIND_SLOT, GUEST_STATUS_OK, LiveResourceInfo, NVENC_FLAG_SUBMIT_VR_BUS, NvencBridge,
};
use cranos_runtime::venus_bridge::{
    VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
    VIRTIO_GPU_CMD_SUBMIT_3D, VenusBridge,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn build_guest_req(dst: &mut [u8], opcode: u16, seq: u64, payload: &[u8]) -> usize {
    dst[0..4].copy_from_slice(&GUEST_NVENC_MAGIC.to_le_bytes());
    dst[4..6].copy_from_slice(&GUEST_NVENC_VERSION.to_le_bytes());
    dst[6..8].copy_from_slice(&opcode.to_le_bytes());
    dst[8..12].copy_from_slice(&0u32.to_le_bytes());
    dst[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    dst[16..24].copy_from_slice(&seq.to_le_bytes());
    dst[GUEST_NVENC_HDR_BYTES..GUEST_NVENC_HDR_BYTES + payload.len()].copy_from_slice(payload);
    GUEST_NVENC_HDR_BYTES + payload.len()
}

fn write_service_reply(
    dst: &mut [u8],
    opcode: Opcode,
    status: WireStatus,
    cgen: u32,
    seq: u64,
    payload: &[u8],
) -> usize {
    let hdr = FrameHeader {
        opcode,
        status_or_flags: status as u32,
        payload_len: payload.len() as u32,
        client_generation: cgen,
        seq,
    }
    .encode();
    dst[..HEADER_BYTES].copy_from_slice(&hdr);
    dst[HEADER_BYTES..HEADER_BYTES + payload.len()].copy_from_slice(payload);
    HEADER_BYTES + payload.len()
}

fn encode_nvenc_resp(dst: &mut [u8], frame_index: u64, total_bytes: u32, chunk: &[u8]) -> usize {
    dst[0..8].copy_from_slice(&frame_index.to_le_bytes());
    dst[8..12].copy_from_slice(&total_bytes.to_le_bytes());
    dst[12..16].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
    dst[16..20].copy_from_slice(&1200u32.to_le_bytes());
    dst[20..24].copy_from_slice(&0u32.to_le_bytes());
    dst[24..24 + chunk.len()].copy_from_slice(chunk);
    24 + chunk.len()
}

fn setup_guest_nvenc(
    lookup: impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo> + Copy,
) -> (NvencBridge, ClientGrant, u64) {
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 7,
    };
    let mut bridge = NvencBridge::new(true);
    bridge.register_client(grant).unwrap();
    bridge.set_vr_bus_enabled(grant, true).unwrap();

    let mut req_buf = [0u8; 128];
    let mut init_p = [0u8; 32];
    for (idx, v) in [1920u32, 1080, 120, 1, 80_000_000, 100_000_000, 1, 0]
        .into_iter()
        .enumerate()
    {
        init_p[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let n = build_guest_req(&mut req_buf, GUEST_OP_INIT, 1, &init_p);
    bridge.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(
            Frame {
                header: FrameHeader {
                    opcode: f.header.opcode,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: 0,
                    client_generation: f.header.client_generation,
                    seq: f.header.seq,
                },
                payload: Vec::new(),
            },
            lookup,
        )
        .unwrap();
    let mut tmp_rx = [0u8; 256];
    let _ = bridge.drain_guest_tx_into(grant, &mut tmp_rx);

    let mut bind_p = [0u8; 32];
    bind_p[0..4].copy_from_slice(&42u32.to_le_bytes());
    bind_p[4..8].copy_from_slice(&0u32.to_le_bytes());
    bind_p[8..12].copy_from_slice(&(1920u32 * 4).to_le_bytes());
    bind_p[16..24].copy_from_slice(&(8u64 << 20).to_le_bytes());
    let n = build_guest_req(&mut req_buf, GUEST_OP_BIND_RESOURCE, 2, &bind_p);
    bridge.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    let f = bridge.pop_service_tx_frame().unwrap();
    bridge
        .handle_service_frame(
            Frame {
                header: FrameHeader {
                    opcode: f.header.opcode,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: 0,
                    client_generation: f.header.client_generation,
                    seq: f.header.seq,
                },
                payload: Vec::new(),
            },
            lookup,
        )
        .unwrap();
    let _ = bridge.drain_guest_tx_into(grant, &mut tmp_rx);
    assert_eq!(
        u32::from_le_bytes(tmp_rx[8..12].try_into().unwrap()),
        GUEST_STATUS_OK
    );
    let slot_gen = u64::from_le_bytes(tmp_rx[24..32].try_into().unwrap());
    (bridge, grant, slot_gen)
}

fn setup_host_nvenc() -> HostNvencPool {
    let mut pool = HostNvencPool::new();
    pool.attach_backing(
        ServiceBackingRegions {
            service_ram_hpa: 0x1_0000_0000,
            service_ram_bytes: 16 << 20,
            gpu_bar1: None,
        },
        1,
    );
    pool.set_nvenc_available(true);
    pool.init_channel(
        0,
        NvencInitReq {
            width: 128,
            height: 128,
            fps_num: 120,
            fps_den: 1,
            bitrate_bps: 40_000_000,
            max_bitrate_bps: 60_000_000,
            codec: 1,
            format: 0,
        },
    )
    .unwrap();
    let fi = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencInit,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: HOST_NVENC_GEN_MIN,
                seq: fi.header.seq,
            },
            payload: Vec::new(),
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();

    for slot_id in 0..2u32 {
        pool.alloc_slot(0, slot_id, 512).unwrap();
        let fa = pool.pop_service_tx_frame().unwrap();
        let mut ap = Vec::new();
        let sg = u64::from(slot_id) + 1;
        let pfn_start = u64::from(slot_id) * 16 + 1;
        let runs = [PfnRun {
            guest_pfn: pfn_start,
            page_count: 16,
        }];
        ap.extend_from_slice(&sg.to_le_bytes());
        ap.extend_from_slice(&(16u64 * 4096).to_le_bytes());
        ap.extend_from_slice(&1u32.to_le_bytes());
        ap.extend_from_slice(&(runs.len() as u32).to_le_bytes());
        ap.extend_from_slice(&runs[0].guest_pfn.to_le_bytes());
        ap.extend_from_slice(&runs[0].page_count.to_le_bytes());
        pool.handle_service_frame(
            Frame {
                header: FrameHeader {
                    opcode: Opcode::NvencAllocHostSlot,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: ap.len() as u32,
                    client_generation: HOST_NVENC_GEN_MIN,
                    seq: fa.header.seq,
                },
                payload: ap,
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = pool.pop_event();
    }
    pool
}

#[allow(clippy::too_many_arguments)]
fn run_guest_nvenc_cycles(
    bridge: &mut NvencBridge,
    grant: ClientGrant,
    slot_gen: u64,
    lookup: impl Fn(ClientGrant, u32) -> Option<LiveResourceInfo> + Copy,
    cycles: usize,
    start_idx: usize,
    use_zero_alloc: bool,
    dec: &mut FrameDecoder,
    tx_wire: &mut [u8],
    svc_rx: &mut [u8],
    svc_resp: &mut [u8],
    reply_buf: &mut [u8],
    vr_dst: &mut Vec<u8>,
) {
    let mut req_buf = [0u8; 128];
    let mut enc_p = [0u8; 96];
    let bs_single = [0xA5u8; 2048];
    let bs_chunk1 = [0x5Au8; 4096];
    let bs_chunk2 = [0x5Bu8; 2048];

    for i in 0..cycles {
        let idx = (start_idx + i) as u64 + 1;
        let is_multichunk = i % 5 == 0;
        let use_vr = (i & 1) == 1;
        enc_p[0..4].copy_from_slice(&0u32.to_le_bytes());
        let (op, plen) = if use_vr {
            enc_p[4..8].copy_from_slice(&NVENC_FLAG_SUBMIT_VR_BUS.to_le_bytes());
            enc_p[8..16].copy_from_slice(&slot_gen.to_le_bytes());
            enc_p[16..24].copy_from_slice(&idx.to_le_bytes());
            enc_p[24..32].copy_from_slice(&idx.to_le_bytes());
            enc_p[32..40].copy_from_slice(&(idx * 1_000).to_le_bytes());
            (GUEST_OP_ENCODE_TO_VR_BUS, 40)
        } else {
            enc_p[4..8].copy_from_slice(&0u32.to_le_bytes());
            enc_p[8..16].copy_from_slice(&slot_gen.to_le_bytes());
            enc_p[16..24].copy_from_slice(&idx.to_le_bytes());
            (GUEST_OP_ENCODE_SLOT, 24)
        };
        let n = build_guest_req(&mut req_buf, op, idx, &enc_p[..plen]);
        bridge.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();

        let (cgen, seq) = if use_zero_alloc {
            let wn = bridge.drain_service_tx_into(tx_wire);
            assert!(wn >= HEADER_BYTES);
            dec.push_bytes(&tx_wire[..wn]).unwrap();
            dec.try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
                .unwrap()
                .unwrap()
        } else {
            let f = bridge.pop_service_tx_frame().unwrap();
            let wire = f.encode().unwrap();
            dec.push_bytes(&wire).unwrap();
            let f = dec.next_frame().unwrap().unwrap();
            (f.header.client_generation, f.header.seq)
        };

        if is_multichunk {
            let total = (bs_chunk1.len() + bs_chunk2.len()) as u32;
            let p1 = encode_nvenc_resp(svc_resp, idx, total, &bs_chunk1);
            let r1 = write_service_reply(
                svc_rx,
                Opcode::NvencEncodeSlot,
                WireStatus::Ok,
                cgen,
                seq,
                &svc_resp[..p1],
            );
            dec.push_bytes(&svc_rx[..r1]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| bridge.handle_service_frame_ref(rf, lookup))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                bridge.handle_service_frame(rf, lookup).unwrap();
            }

            let (rc_cgen, rc_seq) = if use_zero_alloc {
                let wn = bridge.drain_service_tx_into(tx_wire);
                assert!(wn >= HEADER_BYTES);
                dec.push_bytes(&tx_wire[..wn]).unwrap();
                dec.try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
                    .unwrap()
                    .unwrap()
            } else {
                let f = bridge.pop_service_tx_frame().unwrap();
                let wire = f.encode().unwrap();
                dec.push_bytes(&wire).unwrap();
                let f = dec.next_frame().unwrap().unwrap();
                (f.header.client_generation, f.header.seq)
            };
            let r2 = write_service_reply(
                svc_rx,
                Opcode::NvencReadChunk,
                WireStatus::Ok,
                rc_cgen,
                rc_seq,
                &bs_chunk2,
            );
            dec.push_bytes(&svc_rx[..r2]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| bridge.handle_service_frame_ref(rf, lookup))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                bridge.handle_service_frame(rf, lookup).unwrap();
            }
        } else {
            let p1 = encode_nvenc_resp(svc_resp, idx, bs_single.len() as u32, &bs_single);
            let r1 = write_service_reply(
                svc_rx,
                Opcode::NvencEncodeSlot,
                WireStatus::Ok,
                cgen,
                seq,
                &svc_resp[..p1],
            );
            dec.push_bytes(&svc_rx[..r1]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| bridge.handle_service_frame_ref(rf, lookup))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                bridge.handle_service_frame(rf, lookup).unwrap();
            }
        }

        if use_vr {
            if use_zero_alloc {
                let meta = bridge.pop_vr_eye_frame_into(grant, vr_dst).unwrap();
                assert_eq!(meta.frame_index, idx);
                black_box(vr_dst.as_slice());
            } else {
                let ef = bridge.pop_vr_eye_frame(grant).unwrap();
                assert_eq!(ef.frame_index, idx);
                black_box(ef);
            }
        } else {
            let dn = bridge.drain_guest_tx_into(grant, reply_buf);
            assert!(dn >= GUEST_NVENC_HDR_BYTES + 24);
            black_box(&reply_buf[..dn]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_host_nvenc_cycles(
    pool: &mut HostNvencPool,
    cycles: usize,
    start_idx: usize,
    use_zero_alloc: bool,
    dec: &mut FrameDecoder,
    tx_wire: &mut [u8],
    svc_rx: &mut [u8],
    svc_resp: &mut [u8],
) {
    let bs_single = [0xA5u8; 2048];
    let bs_chunk1 = [0x5Au8; 4096];
    let bs_chunk2 = [0x5Bu8; 2048];

    for i in 0..cycles {
        let idx = (start_idx + i) as u64 + 1;
        let is_multichunk = i % 5 == 0;
        let slot_id = (i & 1) as u32;
        pool.encode_slot(0, slot_id, idx, false).unwrap();

        let (cgen, seq) = if use_zero_alloc {
            let wn = pool.drain_service_tx_into(tx_wire);
            assert!(wn >= HEADER_BYTES);
            dec.push_bytes(&tx_wire[..wn]).unwrap();
            dec.try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
                .unwrap()
                .unwrap()
        } else {
            let f = pool.pop_service_tx_frame().unwrap();
            let wire = f.encode().unwrap();
            dec.push_bytes(&wire).unwrap();
            let f = dec.next_frame().unwrap().unwrap();
            (f.header.client_generation, f.header.seq)
        };

        if is_multichunk {
            let total = (bs_chunk1.len() + bs_chunk2.len()) as u32;
            let p1 = encode_nvenc_resp(svc_resp, idx, total, &bs_chunk1);
            let r1 = write_service_reply(
                svc_rx,
                Opcode::NvencEncodeHostSlot,
                WireStatus::Ok,
                cgen,
                seq,
                &svc_resp[..p1],
            );
            dec.push_bytes(&svc_rx[..r1]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| pool.handle_service_frame_ref(rf, |_| Ok(())))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                pool.handle_service_frame(rf, |_| Ok(())).unwrap();
            }

            let (rc_cgen, rc_seq) = if use_zero_alloc {
                let wn = pool.drain_service_tx_into(tx_wire);
                assert!(wn >= HEADER_BYTES);
                dec.push_bytes(&tx_wire[..wn]).unwrap();
                dec.try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
                    .unwrap()
                    .unwrap()
            } else {
                let f = pool.pop_service_tx_frame().unwrap();
                let wire = f.encode().unwrap();
                dec.push_bytes(&wire).unwrap();
                let f = dec.next_frame().unwrap().unwrap();
                (f.header.client_generation, f.header.seq)
            };
            let r2 = write_service_reply(
                svc_rx,
                Opcode::NvencReadChunk,
                WireStatus::Ok,
                rc_cgen,
                rc_seq,
                &bs_chunk2,
            );
            dec.push_bytes(&svc_rx[..r2]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| pool.handle_service_frame_ref(rf, |_| Ok(())))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                pool.handle_service_frame(rf, |_| Ok(())).unwrap();
            }
        } else {
            let p1 = encode_nvenc_resp(svc_resp, idx, bs_single.len() as u32, &bs_single);
            let r1 = write_service_reply(
                svc_rx,
                Opcode::NvencEncodeHostSlot,
                WireStatus::Ok,
                cgen,
                seq,
                &svc_resp[..p1],
            );
            dec.push_bytes(&svc_rx[..r1]).unwrap();
            if use_zero_alloc {
                dec.try_next_frame(|rf| pool.handle_service_frame_ref(rf, |_| Ok(())))
                    .unwrap()
                    .unwrap();
            } else {
                let rf = dec.next_frame().unwrap().unwrap();
                pool.handle_service_frame(rf, |_| Ok(())).unwrap();
            }
        }

        let ev = pool.pop_event().unwrap();
        if let HostNvencEvent::Encoded {
            channel,
            result: Ok(frame),
            ..
        } = ev
        {
            if use_zero_alloc {
                black_box(&frame.bitstream);
                pool.recycle_encoded_bitstream(channel, frame.bitstream);
            } else {
                black_box(frame);
            }
        } else {
            panic!("unexpected host nvenc event: {ev:?}");
        }
    }
}

#[test]
fn nvenc_wire_and_encode_resp_parity() {
    let init_req = NvencInitReq {
        width: 1920,
        height: 1080,
        fps_num: 120,
        fps_den: 1,
        bitrate_bps: 80_000_000,
        max_bitrate_bps: 100_000_000,
        codec: 1,
        format: 0,
    };

    // Exercise host NVENC wire encoding parity (`write_next_service_tx_to_deque` vs `Frame::nvenc_*`).
    let mut pool = HostNvencPool::new();
    pool.attach_backing(
        ServiceBackingRegions {
            service_ram_hpa: 0x1_0000_0000,
            service_ram_bytes: 16 << 20,
            gpu_bar1: None,
        },
        1,
    );
    pool.set_nvenc_available(true);
    pool.init_channel(0, init_req).unwrap();
    let mut dq = VecDeque::new();
    assert!(pool.write_next_service_tx_to_deque(&mut dq));
    let wire: Vec<u8> = dq.drain(..).collect();
    let expected = Frame::nvenc_init(
        HOST_NVENC_GEN_MIN,
        u64::from_le_bytes(wire[24..32].try_into().unwrap()),
        init_req,
    )
    .unwrap()
    .encode()
    .unwrap();
    assert_eq!(wire, expected);

    // Exercise guest NVENC wire encoding parity across BIND / ENCODE / UNBIND / SHUTDOWN.
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 3,
    };
    let res = LiveResourceInfo {
        incarnation: 5,
        size: 16 << 20,
    };
    let lookup = |_: ClientGrant, rh: u32| (rh == 9).then_some(res);
    let mut nb = NvencBridge::new(true);
    nb.register_client(grant).unwrap();

    let mut req_buf = [0u8; 128];
    let mut init_p = [0u8; 32];
    for (i, v) in [1920u32, 1080, 120, 1, 80_000_000, 100_000_000, 1, 0]
        .into_iter()
        .enumerate()
    {
        init_p[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let n = build_guest_req(&mut req_buf, GUEST_OP_INIT, 1, &init_p);
    nb.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    assert!(nb.write_next_service_tx_to_deque(&mut dq));
    let init_wire: Vec<u8> = dq.drain(..).collect();
    let seq = u64::from_le_bytes(init_wire[24..32].try_into().unwrap());
    assert_eq!(
        init_wire,
        Frame::nvenc_init(3, seq, init_req)
            .unwrap()
            .encode()
            .unwrap()
    );
    nb.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencInit,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: 3,
                seq,
            },
            payload: Vec::new(),
        },
        lookup,
    )
    .unwrap();
    let _ = nb.drain_guest_tx(grant, 256);

    let mut bind_p = [0u8; 32];
    bind_p[0..4].copy_from_slice(&9u32.to_le_bytes());
    bind_p[4..8].copy_from_slice(&0u32.to_le_bytes());
    bind_p[8..12].copy_from_slice(&(1920u32 * 4).to_le_bytes());
    bind_p[16..24].copy_from_slice(&(8u64 << 20).to_le_bytes());
    let n = build_guest_req(&mut req_buf, GUEST_OP_BIND_RESOURCE, 2, &bind_p);
    nb.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    let mut slice_wire = [0u8; 128];
    let wn = nb.drain_service_tx_into(&mut slice_wire);
    let seq2 = u64::from_le_bytes(slice_wire[24..32].try_into().unwrap());
    let exp_bind = Frame::nvenc_bind_resource(
        3,
        seq2,
        NvencBindReq {
            res_handle: 9,
            slot_id: 0,
            pitch: 1920 * 4,
            mem_size: 8 << 20,
            offset: 0,
        },
    )
    .unwrap()
    .encode()
    .unwrap();
    assert_eq!(&slice_wire[..wn], exp_bind.as_slice());

    // Complete bind then compare unbind + shutdown frames.
    nb.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencBindResource,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: 3,
                seq: seq2,
            },
            payload: Vec::new(),
        },
        lookup,
    )
    .unwrap();
    let _ = nb.drain_guest_tx(grant, 256);

    let unbind_p = [0u8; 8];
    let n = build_guest_req(&mut req_buf, GUEST_OP_UNBIND_SLOT, 3, &unbind_p);
    nb.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    let wn = nb.drain_service_tx_into(&mut slice_wire);
    let seq3 = u64::from_le_bytes(slice_wire[24..32].try_into().unwrap());
    assert_eq!(
        &slice_wire[..wn],
        Frame::nvenc_unbind_slot(3, seq3, 0)
            .unwrap()
            .encode()
            .unwrap()
            .as_slice()
    );
    nb.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencUnbindSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: 3,
                seq: seq3,
            },
            payload: Vec::new(),
        },
        lookup,
    )
    .unwrap();
    let _ = nb.drain_guest_tx(grant, 256);

    let n = build_guest_req(&mut req_buf, GUEST_OP_SHUTDOWN, 4, &[]);
    nb.push_guest_rx(grant, &req_buf[..n], lookup).unwrap();
    let wn = nb.drain_service_tx_into(&mut slice_wire);
    let seq4 = u64::from_le_bytes(slice_wire[24..32].try_into().unwrap());
    assert_eq!(
        &slice_wire[..wn],
        Frame::nvenc_shutdown(3, seq4)
            .unwrap()
            .encode()
            .unwrap()
            .as_slice()
    );

    // NvencEncodeRespRef vs NvencEncodeResp parity + error checks.
    let mut enc_payload = vec![0u8; 24 + 512];
    encode_nvenc_resp(&mut enc_payload, 77, 1024, &[0x3Cu8; 512]);
    let owned = NvencEncodeResp::decode(&enc_payload).unwrap();
    let borrowed = NvencEncodeRespRef::decode(&enc_payload).unwrap();
    assert_eq!(owned.frame_index, borrowed.frame_index);
    assert_eq!(owned.total_bitstream_bytes, borrowed.total_bitstream_bytes);
    assert_eq!(owned.encode_us, borrowed.encode_us);
    assert_eq!(owned.picture_type, borrowed.picture_type);
    assert_eq!(owned.chunk.as_slice(), borrowed.chunk);

    assert!(NvencEncodeRespRef::decode(&enc_payload[..23]).is_err());
    assert!(NvencEncodeRespRef::decode(&enc_payload[..24 + 500]).is_err());
}

#[test]
fn nvenc_bridge_and_host_nvenc_frame_parity_with_legacy_paths() {
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (7, 42),
        LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    let (mut b_legacy, g_l, s_l) = setup_guest_nvenc(lookup);
    let (mut b_zero, g_z, s_z) = setup_guest_nvenc(lookup);
    let mut dec_l = FrameDecoder::new();
    let mut dec_z = FrameDecoder::new();
    let mut tx_wire = [0u8; 512];
    let mut svc_rx = vec![0u8; 8192];
    let mut svc_resp = vec![0u8; 8192];
    let mut reply_l = vec![0u8; 16384];
    let mut reply_z = vec![0u8; 16384];
    let mut vr_l = Vec::new();
    let mut vr_z = Vec::new();

    run_guest_nvenc_cycles(
        &mut b_legacy,
        g_l,
        s_l,
        lookup,
        25,
        0,
        false,
        &mut dec_l,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_l,
        &mut vr_l,
    );
    run_guest_nvenc_cycles(
        &mut b_zero,
        g_z,
        s_z,
        lookup,
        25,
        0,
        true,
        &mut dec_z,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_z,
        &mut vr_z,
    );
    assert_eq!(b_legacy.completed_frames(g_l), b_zero.completed_frames(g_z));
    assert_eq!(reply_l, reply_z);
}

#[test]
fn steady_state_zero_alloc_5000_nvenc_120hz_cycles() {
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (7, 42),
        LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    // 1. NvencBridge (Guest + VR eye-bus, single-chunk & multi-chunk OP_NVENC_READ_CHUNK)
    let (mut nb, grant, slot_gen) = setup_guest_nvenc(lookup);
    let mut dec = FrameDecoder::new();
    let mut tx_wire = [0u8; 512];
    let mut svc_rx = vec![0u8; 16_384];
    let mut svc_resp = vec![0u8; 16_384];
    let mut reply_buf = vec![0u8; 16_384];
    let mut vr_dst = Vec::with_capacity(16_384);

    // Warm up internal ByteStream, BitstreamPool, and FrameDecoder capacity.
    run_guest_nvenc_cycles(
        &mut nb,
        grant,
        slot_gen,
        lookup,
        200,
        0,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_buf,
        &mut vr_dst,
    );

    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    run_guest_nvenc_cycles(
        &mut nb,
        grant,
        slot_gen,
        lookup,
        5_000,
        500,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_buf,
        &mut vr_dst,
    );
    TRACK_ALLOCS.with(|a| a.set(false));
    let nb_allocs = ALLOC_COUNT.with(|c| c.get());
    let nb_bytes = ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        nb_allocs, 0,
        "steady-state 120 Hz NvencBridge allocated {nb_allocs} times ({nb_bytes} bytes)"
    );
    assert_eq!(nb_bytes, 0);

    // 2. HostNvencPool (double-buffered slots 0/1, single-chunk & multi-chunk OP_NVENC_READ_CHUNK)
    let mut pool = setup_host_nvenc();
    run_host_nvenc_cycles(
        &mut pool,
        200,
        0,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
    );

    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    run_host_nvenc_cycles(
        &mut pool,
        5_000,
        500,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
    );
    TRACK_ALLOCS.with(|a| a.set(false));
    let hn_allocs = ALLOC_COUNT.with(|c| c.get());
    let hn_bytes = ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        hn_allocs, 0,
        "steady-state HostNvencPool allocated {hn_allocs} times ({hn_bytes} bytes)"
    );
    assert_eq!(hn_bytes, 0);

    // 3. VenusBridge::pop_guest_completion_vec zero-alloc steady state
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 256 << 20,
        gpu_bar1: None,
    };
    let mut vbridge = VenusBridge::new(regions, 2).unwrap();
    let n = vbridge.drain_service_tx_into(&mut tx_wire);
    let seq_h = u64::from_le_bytes(tx_wire[24..n.min(32)].try_into().unwrap());
    let mut hp = [0u8; 16];
    hp[0..4].copy_from_slice(&2u32.to_le_bytes());
    hp[4..8].copy_from_slice(&1u32.to_le_bytes());
    hp[8..12].copy_from_slice(&64u32.to_le_bytes());
    let rn = write_service_reply(&mut svc_rx, Opcode::Hello, WireStatus::Ok, 0, seq_h, &hp);
    vbridge.push_service_rx(&svc_rx[..rn]).unwrap();
    let shm = ShmWindow::new(0x4_0000_0000, 64 << 20).unwrap();
    let vg = vbridge.register_client(shm, 32 << 20, 1280, 720).unwrap();
    let n = vbridge.drain_service_tx_into(&mut tx_wire);
    let seq_o = u64::from_le_bytes(tx_wire[24..n.min(32)].try_into().unwrap());
    let mut op = [0u8; 16];
    op[0..4].copy_from_slice(&101u32.to_le_bytes());
    op[4..8].copy_from_slice(&1u32.to_le_bytes());
    op[8..12].copy_from_slice(&64u32.to_le_bytes());
    let rn = write_service_reply(
        &mut svc_rx,
        Opcode::ClientOpen,
        WireStatus::Ok,
        vg.client_generation as u32,
        seq_o,
        &op,
    );
    vbridge.push_service_rx(&svc_rx[..rn]).unwrap();

    let mut ctx_cmd = [0u8; 96];
    ctx_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
    ctx_cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
    vbridge.submit_guest_cmd(vg, 1, &ctx_cmd, 64).unwrap();
    let _ = vbridge.drain_service_tx_into(&mut tx_wire);
    let seq_c = u64::from_le_bytes(tx_wire[24..32].try_into().unwrap());
    let rn = write_service_reply(
        &mut svc_rx,
        Opcode::CtxCreate,
        WireStatus::Ok,
        vg.client_generation as u32,
        seq_c,
        &[],
    );
    vbridge.push_service_rx(&svc_rx[..rn]).unwrap();
    let mut v_reply_vec = Vec::with_capacity(512);
    let _ = vbridge
        .pop_guest_completion_vec(vg, &mut v_reply_vec)
        .unwrap();

    let mut submit_cmd = [0u8; 96];
    submit_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
    submit_cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
    submit_cmd[24..28].copy_from_slice(&64u32.to_le_bytes());
    let _ = (
        VIRTIO_GPU_BLOB_MEM_HOST3D,
        VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
        PAGE_4K,
        MAX_PAYLOAD,
    );

    for _ in 0..100 {
        vbridge.submit_guest_cmd(vg, 2, &submit_cmd, 64).unwrap();
        let _ = vbridge.drain_service_tx_into(&mut tx_wire);
        let seq_s = u64::from_le_bytes(tx_wire[24..32].try_into().unwrap());
        let rn = write_service_reply(
            &mut svc_rx,
            Opcode::SubmitCmd,
            WireStatus::Ok,
            vg.client_generation as u32,
            seq_s,
            &[],
        );
        vbridge.push_service_rx(&svc_rx[..rn]).unwrap();
        let _ = vbridge
            .pop_guest_completion_vec(vg, &mut v_reply_vec)
            .unwrap();
    }

    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    for i in 0..5_000usize {
        vbridge
            .submit_guest_cmd(vg, ((i & 63) + 3) as u16, &submit_cmd, 64)
            .unwrap();
        let _ = vbridge.drain_service_tx_into(&mut tx_wire);
        let seq_s = u64::from_le_bytes(tx_wire[24..32].try_into().unwrap());
        let rn = write_service_reply(
            &mut svc_rx,
            Opcode::SubmitCmd,
            WireStatus::Ok,
            vg.client_generation as u32,
            seq_s,
            &[],
        );
        vbridge.push_service_rx(&svc_rx[..rn]).unwrap();
        let (tok, _) = vbridge
            .pop_guest_completion_vec(vg, &mut v_reply_vec)
            .unwrap();
        assert_eq!(tok, ((i & 63) + 3) as u16);
        black_box(&v_reply_vec);
    }
    TRACK_ALLOCS.with(|a| a.set(false));
    assert_eq!(ALLOC_COUNT.with(|c| c.get()), 0);
    assert_eq!(ALLOC_BYTES.with(|b| b.get()), 0);
}

#[test]
#[ignore = "paired --release benchmark comparing legacy vs zero-alloc NVENC hot paths"]
fn bench_10k_nvenc_cycles_release() {
    let mut resources: BTreeMap<(u64, u32), LiveResourceInfo> = BTreeMap::new();
    resources.insert(
        (7, 42),
        LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        },
    );
    let lookup = |gr: ClientGrant, rh: u32| resources.get(&(gr.client_generation, rh)).copied();

    let (mut nb_legacy, g_l, s_l) = setup_guest_nvenc(lookup);
    let (mut nb_zero, g_z, s_z) = setup_guest_nvenc(lookup);
    let mut pool_legacy = setup_host_nvenc();
    let mut pool_zero = setup_host_nvenc();

    let mut dec = FrameDecoder::new();
    let mut tx_wire = [0u8; 512];
    let mut svc_rx = vec![0u8; 16_384];
    let mut svc_resp = vec![0u8; 16_384];
    let mut reply_buf = vec![0u8; 16_384];
    let mut vr_dst = Vec::with_capacity(16_384);

    run_guest_nvenc_cycles(
        &mut nb_legacy,
        g_l,
        s_l,
        lookup,
        500,
        0,
        false,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_buf,
        &mut vr_dst,
    );
    run_guest_nvenc_cycles(
        &mut nb_zero,
        g_z,
        s_z,
        lookup,
        500,
        0,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
        &mut reply_buf,
        &mut vr_dst,
    );
    run_host_nvenc_cycles(
        &mut pool_legacy,
        500,
        0,
        false,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
    );
    run_host_nvenc_cycles(
        &mut pool_zero,
        500,
        0,
        true,
        &mut dec,
        &mut tx_wire,
        &mut svc_rx,
        &mut svc_resp,
    );

    for pair in 1..=2usize {
        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t0 = Instant::now();
        run_guest_nvenc_cycles(
            &mut nb_legacy,
            g_l,
            s_l,
            lookup,
            10_000,
            pair * 20_000,
            false,
            &mut dec,
            &mut tx_wire,
            &mut svc_rx,
            &mut svc_resp,
            &mut reply_buf,
            &mut vr_dst,
        );
        let dt_nbl = t0.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let anbl = ALLOC_COUNT.with(|c| c.get());
        let bnbl = ALLOC_BYTES.with(|b| b.get());

        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t1 = Instant::now();
        run_guest_nvenc_cycles(
            &mut nb_zero,
            g_z,
            s_z,
            lookup,
            10_000,
            pair * 20_000,
            true,
            &mut dec,
            &mut tx_wire,
            &mut svc_rx,
            &mut svc_resp,
            &mut reply_buf,
            &mut vr_dst,
        );
        let dt_nbz = t1.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let anbz = ALLOC_COUNT.with(|c| c.get());
        let bnbz = ALLOC_BYTES.with(|b| b.get());

        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t2 = Instant::now();
        run_host_nvenc_cycles(
            &mut pool_legacy,
            10_000,
            pair * 20_000,
            false,
            &mut dec,
            &mut tx_wire,
            &mut svc_rx,
            &mut svc_resp,
        );
        let dt_hnl = t2.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let ahnl = ALLOC_COUNT.with(|c| c.get());
        let bhnl = ALLOC_BYTES.with(|b| b.get());

        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let t3 = Instant::now();
        run_host_nvenc_cycles(
            &mut pool_zero,
            10_000,
            pair * 20_000,
            true,
            &mut dec,
            &mut tx_wire,
            &mut svc_rx,
            &mut svc_resp,
        );
        let dt_hnz = t3.elapsed();
        TRACK_ALLOCS.with(|a| a.set(false));
        let ahnz = ALLOC_COUNT.with(|c| c.get());
        let bhnz = ALLOC_BYTES.with(|b| b.get());

        println!(
            "pair={pair} nvenc_bridge_legacy(10k): elapsed_ms={:.3} us_per_frame={:.3} fps={:.0} allocs={anbl} bytes={bnbl}",
            dt_nbl.as_secs_f64() * 1e3,
            dt_nbl.as_secs_f64() * 1e6 / 10_000.0,
            10_000.0 / dt_nbl.as_secs_f64(),
        );
        println!(
            "pair={pair} nvenc_bridge_zero(10k): elapsed_ms={:.3} us_per_frame={:.3} fps={:.0} allocs={anbz} bytes={bnbz}",
            dt_nbz.as_secs_f64() * 1e3,
            dt_nbz.as_secs_f64() * 1e6 / 10_000.0,
            10_000.0 / dt_nbz.as_secs_f64(),
        );
        println!(
            "pair={pair} host_nvenc_legacy(10k): elapsed_ms={:.3} us_per_frame={:.3} fps={:.0} allocs={ahnl} bytes={bhnl}",
            dt_hnl.as_secs_f64() * 1e3,
            dt_hnl.as_secs_f64() * 1e6 / 10_000.0,
            10_000.0 / dt_hnl.as_secs_f64(),
        );
        println!(
            "pair={pair} host_nvenc_zero(10k): elapsed_ms={:.3} us_per_frame={:.3} fps={:.0} allocs={ahnz} bytes={bhnz}",
            dt_hnz.as_secs_f64() * 1e3,
            dt_hnz.as_secs_f64() * 1e6 / 10_000.0,
            10_000.0 / dt_hnz.as_secs_f64(),
        );
    }
}
