use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::gpu_protocol::displays::{Connector, DisplayInventory, Mode};
use cranos_runtime::gpu_protocol::{
    AllocHostSlotResp, AllocHostSlotRespRef, FenceSubmissionLedger, Frame, FrameDecoder,
    FrameHeader, GrantedBlobPageTable, HEADER_BYTES, MapBlobResp, MapBlobRespRef, NvencInitReq,
    Opcode, PfnRun, ServiceBackingRegions, WireStatus, validate_host_slot_pfn_chunks,
    validate_host_slot_pfn_runs, validate_pfn_chunks_into, validate_pfn_runs_to_spans,
};
use cranos_runtime::gpu_service::{BlobCacheMode, ClientGrant, HOST_NVENC_GEN_MIN};
use cranos_runtime::host_nvenc::{
    HostNvencEvent, HostNvencPool, HostPageOp, write_scatter_gather_rows,
};
use cranos_runtime::iommu_domain::{
    BootDisplayEvidence, DMAR_TYPE_DRHD, DMAR_TYPE_RMRR, PciDeviceTarget, PciFuncInfo,
    PciFunctionReservationTable, PciMmioBarInfo, ReadWindow, parse_dmar,
    primary_flr_passthrough_func, primary_flr_passthrough_funcs, select_vtd_drhd_from_raw_dmar,
    select_vtd_drhd_index_for_bdf_with_bridges, validate_driver_pci_target_with_boot_display,
};
use cranos_runtime::npt_plan::{NptSpan, PAGE_4K};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                TRACK_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                TRACK_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                TRACK_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                TRACK_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let out = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    (
        out,
        TRACK_ALLOCS.with(|c| c.get()),
        TRACK_BYTES.with(|b| b.get()),
    )
}

fn encode_map_blob_payload(mapped_size: u64, map_info: u32, runs: &[PfnRun]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + runs.len() * 16);
    out.extend_from_slice(&mapped_size.to_le_bytes());
    out.extend_from_slice(&map_info.to_le_bytes());
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    for r in runs {
        out.extend_from_slice(&r.guest_pfn.to_le_bytes());
        out.extend_from_slice(&r.page_count.to_le_bytes());
    }
    out
}

fn encode_alloc_slot_payload(
    slot_gen: u64,
    mapped_size: u64,
    map_info: u32,
    runs: &[PfnRun],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + runs.len() * 16);
    out.extend_from_slice(&slot_gen.to_le_bytes());
    out.extend_from_slice(&encode_map_blob_payload(mapped_size, map_info, runs));
    out
}

fn encode_nvenc_reply_into(
    out: &mut Vec<u8>,
    client_generation: u32,
    seq: u64,
    frame_index: u64,
    bitstream_chunk: &[u8],
) {
    let payload_len = 24 + bitstream_chunk.len();
    let hdr = FrameHeader::new_request(
        Opcode::NvencEncodeHostSlot,
        client_generation,
        seq,
        payload_len,
    )
    .unwrap()
    .with_flags(WireStatus::Ok as u32);
    out.clear();
    out.reserve(HEADER_BYTES + payload_len);
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(&frame_index.to_le_bytes());
    out.extend_from_slice(&(bitstream_chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&(bitstream_chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&420u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(bitstream_chunk);
}

fn build_scope(scope_type: u8, start_bus: u8, path: &[(u8, u8)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + path.len() * 2);
    out.push(scope_type);
    out.push((6 + path.len() * 2) as u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(0);
    out.push(start_bus);
    for &(d, f) in path {
        out.push(d);
        out.push(f);
    }
    out
}

fn build_dmar_bytes(structs: Vec<Vec<u8>>) -> Vec<u8> {
    let mut tbl = vec![0u8; 48];
    tbl[0..4].copy_from_slice(b"DMAR");
    tbl[36] = 47; // 48-bit HAW
    tbl[37] = 1; // intr_remap
    for s in structs {
        tbl.extend_from_slice(&s);
    }
    let total_len = tbl.len() as u32;
    tbl[4..8].copy_from_slice(&total_len.to_le_bytes());
    let sum = tbl.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    tbl[9] = 0u8.wrapping_sub(sum);
    tbl
}

fn build_drhd(flags: u8, segment: u16, reg_base: u64, scopes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0u8; 16];
    out[0..2].copy_from_slice(&DMAR_TYPE_DRHD.to_le_bytes());
    out[4] = flags;
    out[5] = 0; // 4K
    out[6..8].copy_from_slice(&segment.to_le_bytes());
    out[8..16].copy_from_slice(&reg_base.to_le_bytes());
    for sc in scopes {
        out.extend_from_slice(sc);
    }
    let len = out.len() as u16;
    out[2..4].copy_from_slice(&len.to_le_bytes());
    out
}

fn build_rmrr(segment: u16, base: u64, limit: u64, scopes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0u8; 24];
    out[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
    out[6..8].copy_from_slice(&segment.to_le_bytes());
    out[8..16].copy_from_slice(&base.to_le_bytes());
    out[16..24].copy_from_slice(&limit.to_le_bytes());
    for sc in scopes {
        out.extend_from_slice(sc);
    }
    let len = out.len() as u16;
    out[2..4].copy_from_slice(&len.to_le_bytes());
    out
}

#[test]
fn bit_exact_parity_across_gpu_protocol_nvenc_and_iommu() {
    // 1. gpu_protocol: DisplayInventory, FrameDecoder, MapBlobRespRef, PFN validation
    let inv = DisplayInventory {
        total: 2,
        items: vec![Connector {
            id: 10,
            kind: 14,
            index: 1,
            connected: Some(true),
            crtc: 1,
            current: Some(Mode {
                width: 1920,
                height: 1080,
                millihz: 144_000,
                flags: 1,
            }),
            mode_count: 1,
            modes: vec![Mode {
                width: 1920,
                height: 1080,
                millihz: 144_000,
                flags: 1,
            }],
        }],
    };
    let mut json_buf = String::new();
    inv.write_json_into(&mut json_buf);
    assert_eq!(json_buf, inv.json());
    let mut name_buf = String::new();
    inv.items[0].write_name_into(&mut name_buf);
    assert_eq!(name_buf, inv.items[0].name());

    let frame = Frame::submit_cmd(7, 99, 1, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let mut enc_vec = Vec::new();
    frame.encode_into_vec(&mut enc_vec).unwrap();
    assert_eq!(enc_vec, frame.encode().unwrap());
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&enc_vec).unwrap();
    let mut dec_payload = Vec::new();
    let dec_hdr = dec.next_frame_into(&mut dec_payload).unwrap().unwrap();
    assert_eq!(dec_hdr, frame.header);
    assert_eq!(dec_payload, frame.payload);

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let mut spans_a = Vec::new();
    let mut scratch = Vec::new();
    // Reverse-ordered fragmented 256-run payload + ascending payload
    for runs in [
        (0..256u64)
            .map(|i| PfnRun {
                guest_pfn: i * 2 + 4,
                page_count: 1,
            })
            .collect::<Vec<_>>(),
        (0..256u64)
            .rev()
            .map(|i| PfnRun {
                guest_pfn: i * 2 + 4,
                page_count: 1,
            })
            .collect::<Vec<_>>(),
    ] {
        let total_sz = (runs.len() as u64) * PAGE_4K;
        let raw = encode_map_blob_payload(total_sz, 1, &runs);
        let parsed_own = MapBlobResp::decode(&raw).unwrap();
        let parsed_ref = MapBlobRespRef::decode(&raw).unwrap();
        assert_eq!(parsed_ref.run_count(), parsed_own.pfn_runs.len());
        assert_eq!(parsed_ref.run(0), parsed_own.pfn_runs.first().copied());
        validate_pfn_chunks_into(
            &regions,
            0x4_0000_0000,
            total_sz,
            &parsed_ref,
            &mut spans_a,
            &mut scratch,
        )
        .unwrap();
        let spans_own = validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            total_sz,
            parsed_own.cache_mode,
            &parsed_own.pfn_runs,
        )
        .unwrap();
        assert_eq!(spans_a, spans_own);
    }

    let slot_runs = [
        PfnRun {
            guest_pfn: 40,
            page_count: 2,
        },
        PfnRun {
            guest_pfn: 10,
            page_count: 2,
        },
    ];
    let slot_raw = encode_alloc_slot_payload(123, 16_384, 1, &slot_runs);
    let slot_own = AllocHostSlotResp::decode(&slot_raw).unwrap();
    let slot_ref = AllocHostSlotRespRef::decode(&slot_raw).unwrap();
    assert_eq!(
        validate_host_slot_pfn_chunks(&regions, 16_384, &slot_ref).unwrap(),
        validate_host_slot_pfn_runs(&regions, 16_384, &slot_own).unwrap()
    );

    // 2. host_nvenc: scatter-gather packed fast path vs row-by-row parity + begin_slot_write_ref
    let mut ram_packed = vec![0u8; 32 * 4096];
    let mut ram_strided = vec![0u8; 32 * 4096];
    let ranges = [
        0x2_0001_0000u64..0x2_0001_2000u64,
        0x2_0000_4000u64..0x2_0000_6000u64,
    ];
    let src: Vec<u8> = (0..16_384).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    write_scatter_gather_rows(&ranges, 256, 64, 256, 256, &src, |pa, chunk| {
        let off = (pa - 0x2_0000_0000) as usize;
        ram_packed[off..off + chunk.len()].copy_from_slice(chunk);
    })
    .unwrap();
    // Padded strided source with exact same logical row bytes -> must yield identical destination RAM.
    let mut src_padded = Vec::with_capacity(64 * 260);
    for row in 0..64 {
        src_padded.extend_from_slice(&src[row * 256..(row + 1) * 256]);
        src_padded.extend_from_slice(&[0xEE; 4]);
    }
    write_scatter_gather_rows(&ranges, 256, 64, 256, 260, &src_padded, |pa, chunk| {
        let off = (pa - 0x2_0000_0000) as usize;
        ram_strided[off..off + chunk.len()].copy_from_slice(chunk);
    })
    .unwrap();
    assert_eq!(ram_packed, ram_strided);

    // 3. iommu_domain: raw DMAR selector vs parsed DmarTable across bridges + RMRR
    let dmar_raw = build_dmar_bytes(vec![
        build_drhd(0, 0, 0xFED9_0000, &[build_scope(2, 0, &[(0x1C, 0)])]),
        build_drhd(1, 0, 0xFED9_1000, &[]),
        build_rmrr(0, 0x1000, 0x2000, &[build_scope(1, 0, &[(0x14, 0)])]),
    ]);
    let parsed_dmar = parse_dmar(&dmar_raw).unwrap();
    let bridges = |b: u8, d: u8, f: u8| match (b, d, f) {
        (0, 0x1C, 0) => Some((1, 2)),
        _ => None,
    };
    for (bus, dev, func) in [(0, 3, 0), (1, 0, 0), (2, 4, 1), (0, 0x14, 0)] {
        let res_ref = select_vtd_drhd_from_raw_dmar(&dmar_raw, bus, dev, func, bridges);
        let res_old =
            select_vtd_drhd_index_for_bdf_with_bridges(&parsed_dmar, bus, dev, func, bridges);
        assert_eq!(res_ref.map(|d| d.index), res_old);
    }

    let slot_funcs = [PciFuncInfo {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x10DE,
        device: 0x2684,
        flr_supported: true,
    }];
    assert_eq!(
        vec![primary_flr_passthrough_func(&slot_funcs).unwrap()],
        primary_flr_passthrough_funcs(&slot_funcs).unwrap()
    );
}

#[test]
fn steady_state_zero_allocations_across_gpu_protocol_nvenc_and_iommu() {
    // 1. gpu_protocol steady state: MapBlobRef validate, FenceLedger cycle, FrameDecoder, DisplayInventory
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let runs: Vec<PfnRun> = (0..128u64)
        .map(|i| PfnRun {
            guest_pfn: i * 2 + 4,
            page_count: 1,
        })
        .collect();
    let map_payload = encode_map_blob_payload(128 * PAGE_4K, 1, &runs);
    let mut spans = Vec::with_capacity(256);
    let mut scratch = Vec::with_capacity(256);

    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 7,
    };
    let mut ledger = FenceSubmissionLedger::new();
    let warm_svc = ledger.record_submit(grant, 1, 0, 1, 10, 1).unwrap();
    assert_eq!(ledger.retire_fence(grant, 1, 0, warm_svc), 1);

    let sample_frame = Frame::submit_cmd(7, 1, 1, &[1, 2, 3, 4]).unwrap();
    let wire_frame = sample_frame.encode().unwrap();
    let mut dec = FrameDecoder::new();
    let mut enc_vec = Vec::with_capacity(128);
    let mut dec_payload = Vec::with_capacity(128);
    dec.push_bytes(&wire_frame).unwrap();
    let _ = dec.next_frame_into(&mut dec_payload).unwrap();

    let inv = DisplayInventory {
        total: 1,
        items: vec![Connector {
            id: 1,
            kind: 14,
            index: 1,
            connected: Some(true),
            crtc: 1,
            current: Some(Mode {
                width: 2560,
                height: 1600,
                millihz: 165_000,
                flags: 1,
            }),
            mode_count: 1,
            modes: Vec::new(),
        }],
    };
    let mut json_out = String::with_capacity(256);

    let (gp_sum, a1, b1) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 2..1_002u64 {
            let map_ref = MapBlobRespRef::decode(&map_payload).unwrap();
            validate_pfn_chunks_into(
                &regions,
                0x4_0000_0000,
                128 * PAGE_4K,
                &map_ref,
                &mut spans,
                &mut scratch,
            )
            .unwrap();
            acc += spans.len();

            let svc = ledger.record_submit(grant, 1, 0, i, 10, 1).unwrap();
            acc += ledger.retire_fence(grant, 1, 0, svc);
            ledger.authorize_present(grant, 1, 0, 10, 1, i).unwrap();

            sample_frame.encode_into_vec(&mut enc_vec).unwrap();
            dec.push_bytes(&enc_vec).unwrap();
            let hdr = dec.next_frame_into(&mut dec_payload).unwrap().unwrap();
            acc += hdr.payload_len as usize;

            inv.write_json_into(&mut json_out);
            acc += json_out.len();
        }
        acc
    });
    assert!(gp_sum > 0);
    assert_eq!((a1, b1), (0, 0), "gpu_protocol allocated {a1}/{b1}");

    // 2. host_nvenc steady state 120 FPS encode loop (0 heap allocations!)
    let mut pool = HostNvencPool::new();
    pool.attach_backing(regions, 1);
    pool.set_nvenc_available(true);
    pool.init_channel(
        0,
        NvencInitReq {
            width: 64,
            height: 64,
            fps_num: 120,
            fps_den: 1,
            bitrate_bps: 40_000_000,
            max_bitrate_bps: 60_000_000,
            codec: 0,
            format: 0,
        },
    )
    .unwrap();
    let f_init = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencInit,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: f_init.header.client_generation,
                seq: f_init.header.seq,
            },
            payload: Vec::new(),
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();
    pool.alloc_slot(0, 0, 256).unwrap();
    let f_alloc = pool.pop_service_tx_frame().unwrap();
    let slot_raw = encode_alloc_slot_payload(
        7,
        16_384,
        1,
        &[PfnRun {
            guest_pfn: 8,
            page_count: 4,
        }],
    );
    pool.handle_service_frame(
        Frame {
            header: FrameHeader {
                opcode: Opcode::NvencAllocHostSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: slot_raw.len() as u32,
                client_generation: f_alloc.header.client_generation,
                seq: f_alloc.header.seq,
            },
            payload: slot_raw,
        },
        |_: HostPageOp<'_>| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();
    // Warm one encoded bitstream into pool's recycler.
    pool.recycle_encoded_bitstream(0, Vec::with_capacity(4096));

    let src_pixels = [0xABu8; 64 * 256];
    let mut tx_wire = [0u8; 256];
    let mut nv_dec = FrameDecoder::new();
    let reply_chunk = [0x5Au8; 1024];

    // Warm 1st cycle so VecDeque internal capacity is settled.
    let m0 = pool.begin_slot_write_ref(0, 0).unwrap();
    let sg = m0.slot_generation;
    pool.end_slot_write(0, 0, sg);
    pool.encode_slot(0, 0, 1, false).unwrap();
    let n0 = pool.drain_service_tx_into(&mut tx_wire);
    let seq0 = FrameHeader::decode(&tx_wire[..n0]).unwrap().seq;
    let mut reply_buf = Vec::with_capacity(HEADER_BYTES + 24 + reply_chunk.len());
    encode_nvenc_reply_into(&mut reply_buf, HOST_NVENC_GEN_MIN, seq0, 1, &reply_chunk);
    nv_dec.push_bytes(&reply_buf).unwrap();
    nv_dec
        .try_next_frame(|fr| pool.handle_service_frame_ref(fr, |_| Ok(())))
        .unwrap();
    if let Some(HostNvencEvent::Encoded { result: Ok(ef), .. }) = pool.pop_event() {
        pool.recycle_encoded_bitstream(0, ef.bitstream);
    }
    nv_dec.push_bytes(&reply_buf).unwrap();
    let mut sink_buf = Vec::new();
    let _ = nv_dec.next_frame_into(&mut sink_buf).unwrap();

    let mut scratch_ram = [0u8; 16];
    let (nv_sum, a2, b2) = measure_allocs(|| {
        let mut acc = 0usize;
        for fidx in 2..1_002u64 {
            let mapping = pool.begin_slot_write_ref(0, 0).unwrap();
            let slot_gen = mapping.slot_generation;
            write_scatter_gather_rows(
                mapping.host_ranges,
                mapping.pitch_bytes,
                mapping.height,
                256,
                256,
                &src_pixels,
                |_, chunk| {
                    scratch_ram[0] ^= chunk[0];
                },
            )
            .unwrap();
            pool.end_slot_write(0, 0, slot_gen);
            pool.encode_slot(0, 0, fidx, false).unwrap();
            let n = pool.drain_service_tx_into(&mut tx_wire);
            let seq = FrameHeader::decode(&tx_wire[..n]).unwrap().seq;
            encode_nvenc_reply_into(&mut reply_buf, HOST_NVENC_GEN_MIN, seq, fidx, &reply_chunk);
            nv_dec.push_bytes(&reply_buf).unwrap();
            nv_dec
                .try_next_frame(|fr| pool.handle_service_frame_ref(fr, |_| Ok(())))
                .unwrap();
            if let Some(HostNvencEvent::Encoded { result: Ok(ef), .. }) = pool.pop_event() {
                acc += ef.bitstream.len();
                pool.recycle_encoded_bitstream(0, ef.bitstream);
            }
        }
        acc
    });
    assert!(nv_sum > 0);
    assert_eq!((a2, b2), (0, 0), "host_nvenc allocated {a2}/{b2}");

    // 3. iommu_domain steady state: raw DMAR lookup, primary FLR func, boot display gate, BDF table
    let dmar_raw = build_dmar_bytes(vec![
        build_drhd(0, 0, 0xFED9_0000, &[build_scope(2, 0, &[(0x1C, 0)])]),
        build_drhd(1, 0, 0xFED9_1000, &[]),
        build_rmrr(0, 0x1000, 0x2000, &[build_scope(1, 0, &[(0x14, 0)])]),
    ]);
    let bridges = |b: u8, d: u8, f: u8| match (b, d, f) {
        (0, 0x1C, 0) => Some((1, 2)),
        _ => None,
    };
    let slot_funcs = [PciFuncInfo {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x10DE,
        device: 0x2684,
        flr_supported: true,
    }];
    let target = PciDeviceTarget {
        bus: 1,
        dev: 0,
        func: 0,
        vendor: 0x1AF4,
        device: 0x1050,
        class_code: 0x03,
        subclass: 0x80,
        prog_if: 0,
        flr_supported: true,
    };
    let boot = BootDisplayEvidence {
        gop_fb_phys: 0xE000_0000,
        gop_fb_bytes: 8 << 20,
        gop_in_ram: false,
    };
    let bars = [PciMmioBarInfo {
        bus: 0,
        dev: 2,
        func: 0,
        is_display: true,
        mem_enabled: true,
        is_64: true,
        bar_base: 0xE000_0000,
        bar_size: Some(256 << 20),
    }];
    let claimed = [(0u8, 2u8, 0u8)];
    let mut bdf_tbl = PciFunctionReservationTable::new();
    bdf_tbl.try_reserve((1, 0, 0), false).unwrap();
    bdf_tbl.release((1, 0, 0));
    let rw = ReadWindow::new(0x1_0000_0000, 16 << 20).unwrap();

    let (io_sum, a3, b3) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            let info = select_vtd_drhd_from_raw_dmar(&dmar_raw, 1, 0, 0, bridges).unwrap();
            let pf = primary_flr_passthrough_func(&slot_funcs).unwrap();
            validate_driver_pci_target_with_boot_display(target, &claimed, boot, &bars).unwrap();
            bdf_tbl.try_reserve((1, 0, 0), false).unwrap();
            bdf_tbl.release((1, 0, 0));
            acc += info.index + usize::from(pf.devid()) + rw.entries().count();
        }
        acc
    });
    assert!(io_sum > 0);
    assert_eq!((a3, b3), (0, 0), "iommu_domain allocated {a3}/{b3}");
}

#[test]
fn adversarial_malformed_inputs_never_panic() {
    // 1. FrameHeader / MapBlobRespRef / DisplayInventory malformed inputs (200 probes)
    for len in 0..64usize {
        let mut buf = vec![0xAAu8; len];
        let _ = FrameHeader::decode(&buf);
        let _ = MapBlobRespRef::decode(&buf);
        let _ = AllocHostSlotRespRef::decode(&buf);
        let _ = DisplayInventory::decode(&buf);
        if len >= HEADER_BYTES {
            buf[0..4].copy_from_slice(&0x4347_5055u32.to_le_bytes());
            buf[4..6].copy_from_slice(&1u16.to_le_bytes());
            buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // bad reserved
            assert!(FrameHeader::decode(&buf).is_err());
        }
    }

    // 2. PFN aliasing / out-of-order / escape probes (200 probes)
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 16 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let mut table = GrantedBlobPageTable::new();
    let mut spans = Vec::new();
    let mut scratch = Vec::new();
    for i in 0..100u64 {
        let alias = [
            PfnRun {
                guest_pfn: 20 + i,
                page_count: 2,
            },
            PfnRun {
                guest_pfn: 19 + i,
                page_count: 2,
            },
        ];
        assert!(
            validate_pfn_runs_to_spans(
                &regions,
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &alias
            )
            .is_err()
        );
        let raw = encode_map_blob_payload(4 * PAGE_4K, 1, &alias);
        let mr = MapBlobRespRef::decode(&raw).unwrap();
        assert!(
            validate_pfn_chunks_into(
                &regions,
                0x4_0000_0000,
                4 * PAGE_4K,
                &mr,
                &mut spans,
                &mut scratch
            )
            .is_err()
        );
        assert!(
            table
                .reserve_host_spans(
                    ClientGrant {
                        service_generation: 1,
                        client_generation: HOST_NVENC_GEN_MIN as u64,
                    },
                    0,
                    1,
                    &[0x2_0001_0000..0x2_0001_2000, 0x2_0001_1000..0x2_0001_3000]
                )
                .is_err()
        );
    }

    // 3. Corrupted ACPI DMAR + Bridge cycle probes (120 probes)
    let valid_dmar = build_dmar_bytes(vec![build_drhd(1, 0, 0xFED9_0000, &[])]);
    for i in 0..valid_dmar.len() {
        let mut corrupt = valid_dmar.clone();
        corrupt[i] ^= 0xFF;
        assert!(select_vtd_drhd_from_raw_dmar(&corrupt, 0, 3, 0, |_, _, _| None).is_err());
    }
    let bad_bridge_dmar = build_dmar_bytes(vec![build_drhd(
        0,
        0,
        0xFED9_0000,
        &[build_scope(2, 0, &[(0x1C, 0)])],
    )]);
    assert!(
        select_vtd_drhd_from_raw_dmar(&bad_bridge_dmar, 1, 0, 0, |_, _, _| Some((0, 0))).is_err()
    );
}

#[test]
fn paired_abab_release_pfn_validation_bench() {
    let iters = if cfg!(debug_assertions) { 50 } else { 2_000 };
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let runs: Vec<PfnRun> = (0..128u64)
        .map(|i| PfnRun {
            guest_pfn: i * 2 + 4,
            page_count: 1,
        })
        .collect();
    let payload = encode_map_blob_payload(128 * PAGE_4K, 1, &runs);
    let mut spans_buf: Vec<NptSpan> = Vec::with_capacity(128);
    let mut scratch: Vec<(u64, u64)> = Vec::with_capacity(128);
    let mut b_ms = [0.0f64; 4];
    let mut o_ms = [0.0f64; 4];
    let mut sink = 0usize;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                let own = MapBlobResp::decode(black_box(&payload)).unwrap();
                let sp = validate_pfn_runs_to_spans(
                    &regions,
                    0x4_0000_0000,
                    own.mapped_size,
                    own.cache_mode,
                    &own.pfn_runs,
                )
                .unwrap();
                sink ^= sp.len();
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for _ in 0..iters {
                let rf = MapBlobRespRef::decode(black_box(&payload)).unwrap();
                validate_pfn_chunks_into(
                    &regions,
                    0x4_0000_0000,
                    rf.mapped_size,
                    &rf,
                    &mut spans_buf,
                    &mut scratch,
                )
                .unwrap();
                sink ^= spans_buf.len();
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                let rf = MapBlobRespRef::decode(black_box(&payload)).unwrap();
                validate_pfn_chunks_into(
                    &regions,
                    0x4_0000_0000,
                    rf.mapped_size,
                    &rf,
                    &mut spans_buf,
                    &mut scratch,
                )
                .unwrap();
                sink ^= spans_buf.len();
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for _ in 0..iters {
                let own = MapBlobResp::decode(black_box(&payload)).unwrap();
                let sp = validate_pfn_runs_to_spans(
                    &regions,
                    0x4_0000_0000,
                    own.mapped_size,
                    own.cache_mode,
                    &own.pfn_runs,
                )
                .unwrap();
                sink ^= sp.len();
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    black_box(sink);
    b_ms.sort_by(f64::total_cmp);
    o_ms.sort_by(f64::total_cmp);
    let b_med = (b_ms[1] + b_ms[2]) * 0.5;
    let o_med = (o_ms[1] + o_ms[2]) * 0.5;
    println!(
        "BENCH gpu_protocol::map_blob_128runs iters={iters}: owned={b_med:.3} ms -> zero_alloc={o_med:.3} ms ({:.2}x)",
        b_med / o_med
    );
}
