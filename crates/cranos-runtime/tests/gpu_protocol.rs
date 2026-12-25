use cranos_runtime::gpu_protocol::{
    ClientOpenResp, CreateBlobReq, CreateBlobResp, ExportBlobResp, FenceEvent,
    FenceSubmissionLedger, Frame, FrameDecoder, GPU_TELEMETRY_BYTES, GpuTelemetry,
    GpuUtilTelemetry, GpuVramTelemetry, GrantedBlobPageTable, HEADER_BYTES, HelloResp,
    MAX_PAYLOAD, MAX_QUEUES_PER_CLIENT, MapBlobResp, NvencBindReq, NvencEncodeResp, NvencInitReq,
    Opcode, PfnRun, ServiceBackingRegions, TELEM_POWER_MW, TELEM_PSTATE, TELEM_TEMP_C, TELEM_UTIL,
    TELEM_VRAM, WIRE_MAGIC, WIRE_VERSION, WireStatus, validate_pfn_runs_to_spans,
};
use cranos_runtime::gpu_service::{BlobCacheMode, ClientGrant, RevocationId};
use cranos_runtime::npt_plan::{NptMemoryType, NptPageSize, PAGE_2M, PAGE_4K};

#[test]
fn streaming_frame_codec_matches_c_header_layout_and_rejects_corrupt_frames() {
    let frame = Frame::get_capset(42, 0x0102_0304_0506_0708, 4, 0).unwrap();
    let encoded = frame.encode().unwrap();
    assert_eq!(encoded.len(), HEADER_BYTES + 8);
    assert_eq!(u32::from_le_bytes(encoded[0..4].try_into().unwrap()), WIRE_MAGIC);
    assert_eq!(u16::from_le_bytes(encoded[4..6].try_into().unwrap()), WIRE_VERSION);
    assert_eq!(
        u16::from_le_bytes(encoded[6..8].try_into().unwrap()),
        Opcode::GetCapset as u16
    );
    assert_eq!(u32::from_le_bytes(encoded[12..16].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(encoded[16..20].try_into().unwrap()), 42);
    assert_eq!(u32::from_le_bytes(encoded[20..24].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(encoded[24..32].try_into().unwrap()),
        0x0102_0304_0506_0708
    );

    // Feed 5 bytes at a time to verify partial stream reassembly.
    let mut dec = FrameDecoder::new();
    let mut decoded = None;
    for chunk in encoded.chunks(5) {
        dec.push_bytes(chunk).unwrap();
        if let Some(f) = dec.next_frame().unwrap() {
            decoded = Some(f);
        }
    }
    assert_eq!(decoded, Some(frame));

    // Burst-decode multiple back-to-back frames split across arbitrary chunk boundaries
    // to exercise FrameDecoder cursor advancement and compaction without losing bytes.
    let mut burst = Vec::new();
    let mut expected_seqs = Vec::new();
    for seq in 1u64..=32 {
        let f = Frame::create_fence(7, seq, 1, 0, 2, seq * 10).unwrap();
        burst.extend_from_slice(&f.encode().unwrap());
        expected_seqs.push(seq);
    }
    let mut got_seqs = Vec::new();
    for chunk in burst.chunks(37) {
        dec.push_bytes(chunk).unwrap();
        while let Some(f) = dec.next_frame().unwrap() {
            got_seqs.push(f.header.seq);
        }
    }
    assert_eq!(got_seqs, expected_seqs);

    // Reject bad magic, non-zero reserved bits, and oversized payloads fail-closed.
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xFF;
    dec.push_bytes(&bad_magic).unwrap();
    assert!(dec.next_frame().is_err());

    let mut bad_reserved = encoded.clone();
    bad_reserved[20..24].copy_from_slice(&1u32.to_le_bytes());
    dec.push_bytes(&bad_reserved).unwrap();
    assert!(dec.next_frame().is_err());

    let mut huge = encoded;
    huge[12..16].copy_from_slice(&((MAX_PAYLOAD as u32) + 1).to_le_bytes());
    dec.push_bytes(&huge).unwrap();
    assert!(dec.next_frame().is_err());

    // Verify request constructors match protocol.h layouts and validation rules.
    assert!(Frame::client_open(0, 1).is_err());
    let ctx = Frame::ctx_create(7, 2, 1, 0x10, "chrome-venus").unwrap();
    assert_eq!(ctx.payload.len(), 16 + "chrome-venus".len());
    assert!(Frame::submit_cmd(7, 3, 1, &[1, 2, 3]).is_err());
    let submit = Frame::submit_cmd(7, 3, 1, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(u32::from_le_bytes(submit.payload[4..8].try_into().unwrap()), 2);
    let blob = Frame::create_blob(
        7,
        4,
        CreateBlobReq {
            res_handle: 9,
            ctx_id: 1,
            blob_mem: 2,
            blob_flags: 1,
            blob_id: 0xAA,
            size: 65536,
        },
    )
    .unwrap();
    assert_eq!(blob.payload.len(), 32);
    let fence = Frame::create_fence(7, 5, 1, 0, 2, 77).unwrap();
    assert_eq!(fence.payload.len(), 24);
    assert_eq!(u64::from_le_bytes(fence.payload[16..24].try_into().unwrap()), 77);

    // Verify response decoders.
    let mut hello_bytes = Vec::new();
    for v in [8u32, 0, 160, 1] {
        hello_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let hello = HelloResp::decode(&hello_bytes).unwrap();
    assert_eq!(hello.max_clients, 8);
    assert_eq!(hello.venus_capset_max_size, 160);
    assert!(hello.nvenc_available);
    assert_eq!(WireStatus::from_u32(5), Some(WireStatus::WorkerDead));

    let mut open_bytes = Vec::new();
    for v in [1234u32, 0, 160, 0] {
        open_bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(ClientOpenResp::decode(&open_bytes).unwrap().worker_pid, 1234);

    assert_eq!(
        CreateBlobResp::decode(&[3, 0, 0, 0, 0, 0, 0, 0]).unwrap().map_info,
        3
    );
    assert!(CreateBlobResp::decode(&[3, 0, 0, 0, 1, 0, 0, 0]).is_err());

    let exp = ExportBlobResp::decode(&[1, 0, 0, 0, 1, 0, 0, 0]).unwrap();
    assert_eq!(exp.fd_type, 1);
    assert!(exp.exportable);

    let nv_init = Frame::nvenc_init(
        7,
        6,
        NvencInitReq {
            width: 2048,
            height: 1024,
            fps_num: 90,
            fps_den: 1,
            bitrate_bps: 60_000_000,
            max_bitrate_bps: 80_000_000,
            codec: 0,
            format: 0,
        },
    )
    .unwrap();
    assert_eq!(nv_init.payload.len(), 32);
    assert!(Frame::nvenc_init(
        0,
        6,
        NvencInitReq {
            width: 2048,
            height: 1024,
            fps_num: 90,
            fps_den: 1,
            bitrate_bps: 60_000_000,
            max_bitrate_bps: 80_000_000,
            codec: 0,
            format: 0,
        }
    )
    .is_err());

    let nv_bind = Frame::nvenc_bind_resource(
        7,
        7,
        NvencBindReq {
            res_handle: 42,
            slot_id: 3,
            pitch: 0,
            mem_size: 8 << 20,
            offset: 0,
        },
    )
    .unwrap();
    assert_eq!(nv_bind.payload.len(), 32);
    assert!(Frame::nvenc_bind_resource(
        7,
        7,
        NvencBindReq {
            res_handle: 42,
            slot_id: 8,
            pitch: 0,
            mem_size: 8 << 20,
            offset: 0,
        }
    )
    .is_err());
    assert!(Frame::nvenc_bind_resource(
        7,
        7,
        NvencBindReq {
            res_handle: 42,
            slot_id: 0,
            pitch: 0,
            mem_size: 4096,
            offset: 4096,
        }
    )
    .is_err());

    assert_eq!(Frame::nvenc_encode_slot(7, 8, 3, 1, 99).unwrap().payload.len(), 16);
    assert_eq!(Frame::nvenc_unbind_slot(7, 9, 3).unwrap().payload.len(), 8);
    assert_eq!(Frame::nvenc_shutdown(7, 10).unwrap().payload.len(), 0);
    assert_eq!(Frame::nvenc_read_chunk(7, 11, 99, 1024, 4096).unwrap().payload.len(), 16);
    assert!(Frame::nvenc_read_chunk(7, 11, 99, 0, 0).is_err());

    let mut enc_resp = Vec::new();
    enc_resp.extend_from_slice(&99u64.to_le_bytes());
    enc_resp.extend_from_slice(&10u32.to_le_bytes());
    enc_resp.extend_from_slice(&4u32.to_le_bytes());
    enc_resp.extend_from_slice(&1950u32.to_le_bytes());
    enc_resp.extend_from_slice(&3u32.to_le_bytes());
    enc_resp.extend_from_slice(&[0, 0, 0, 1]);
    let decoded_enc = NvencEncodeResp::decode(&enc_resp).unwrap();
    assert_eq!(decoded_enc.frame_index, 99);
    assert_eq!(decoded_enc.total_bitstream_bytes, 10);
    assert_eq!(decoded_enc.encode_us, 1950);
    assert_eq!(decoded_enc.chunk, vec![0, 0, 0, 1]);
    assert!(NvencEncodeResp::decode(&enc_resp[..23]).is_err());
    let mut bad_chunk = enc_resp.clone();
    bad_chunk[12..16].copy_from_slice(&11u32.to_le_bytes());
    assert!(NvencEncodeResp::decode(&bad_chunk).is_err());
    let mut empty_bs = enc_resp[..24].to_vec();
    empty_bs[8..12].copy_from_slice(&0u32.to_le_bytes());
    empty_bs[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert!(NvencEncodeResp::decode(&empty_bs).is_err());

    let mut fence_bytes = Vec::new();
    fence_bytes.extend_from_slice(&1u32.to_le_bytes());
    fence_bytes.extend_from_slice(&2u32.to_le_bytes());
    fence_bytes.extend_from_slice(&99u64.to_le_bytes());
    let fences = FenceEvent::decode_list(&fence_bytes).unwrap();
    assert_eq!(fences, vec![FenceEvent { ctx_id: 1, ring_idx: 2, fence_id: 99 }]);
}

#[test]
fn untrusted_pfn_runs_confine_blobs_and_reject_aliasing_or_escapes() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20, // 512 MiB GPU-service RAM [0..0x2000_0000)
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };

    // Valid mixed RAM (2 MiB huge page) + BAR1 (4 KiB run) translation.
    let mut map_bytes = Vec::new();
    let expected = PAGE_2M + 4 * PAGE_4K;
    map_bytes.extend_from_slice(&expected.to_le_bytes());
    map_bytes.extend_from_slice(&3u32.to_le_bytes()); // WriteCombining
    map_bytes.extend_from_slice(&2u32.to_le_bytes()); // 2 runs
    // Run 0: 2 MiB aligned in service RAM at GPA 4 MiB -> HPA 0x2_0040_0000
    map_bytes.extend_from_slice(&((4u64 << 20) / PAGE_4K).to_le_bytes());
    map_bytes.extend_from_slice(&(PAGE_2M / PAGE_4K).to_le_bytes());
    // Run 1: 16 KiB in BAR1 at GPA 0xE010_0000 -> HPA 0xE010_0000
    map_bytes.extend_from_slice(&(0xE010_0000u64 / PAGE_4K).to_le_bytes());
    map_bytes.extend_from_slice(&4u64.to_le_bytes());

    let parsed = MapBlobResp::decode(&map_bytes).unwrap();
    assert_eq!(parsed.cache_mode, BlobCacheMode::WriteCombining);
    let spans = validate_pfn_runs_to_spans(
        &regions,
        0x4_0000_0000,
        parsed.mapped_size,
        parsed.cache_mode,
        &parsed.pfn_runs,
    )
    .unwrap();
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].page_size, NptPageSize::Page2M);
    assert_eq!(spans[0].host_hpa, 0x2_0040_0000);
    assert_eq!(spans[0].memory_type, NptMemoryType::WriteCombining);
    assert_eq!(spans[1].page_size, NptPageSize::Page4K);
    assert_eq!(spans[1].host_hpa, 0xE010_0000);
    assert_eq!(spans[1].page_count, 4);

    // BAR1 VRAM cannot be mapped WriteBack (must be WC or UC to prevent PAT aliasing).
    let bar1_run = [PfnRun {
        guest_pfn: 0xE010_0000 / PAGE_4K,
        page_count: 4,
    }];
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            4 * PAGE_4K,
            BlobCacheMode::Cached,
            &bar1_run
        )
        .is_err()
    );
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            4 * PAGE_4K,
            BlobCacheMode::Uncached,
            &bar1_run
        )
        .is_ok()
    );

    // Host-escape attempt: PFN pointing past service RAM into unowned GPA 0x3000_0000 -> rejected!
    let escape = [PfnRun {
        guest_pfn: 0x3000_0000 / PAGE_4K,
        page_count: 1,
    }];
    assert!(
        validate_pfn_runs_to_spans(&regions, 0x4_0000_0000, PAGE_4K, BlobCacheMode::Cached, &escape)
            .is_err()
    );

    // Straddling past end of service RAM -> rejected!
    let straddle = [PfnRun {
        guest_pfn: ((512 << 20) - PAGE_4K) / PAGE_4K,
        page_count: 2,
    }];
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            2 * PAGE_4K,
            BlobCacheMode::Cached,
            &straddle
        )
        .is_err()
    );

    // Intra-blob host physical page aliasing -> rejected!
    let aliased = [
        PfnRun { guest_pfn: 32, page_count: 2 },
        PfnRun { guest_pfn: 33, page_count: 2 },
    ];
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            4 * PAGE_4K,
            BlobCacheMode::Cached,
            &aliased
        )
        .is_err()
    );

    // Misconfigured overlapping BAR1/RAM backing region -> rejected!
    let bad_regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some((0x1000_0000..0x2000_0000, 0xE000_0000)),
    };
    let ok_run = [PfnRun { guest_pfn: 16, page_count: 1 }];
    assert!(
        validate_pfn_runs_to_spans(
            &bad_regions,
            0x4_0000_0000,
            PAGE_4K,
            BlobCacheMode::Cached,
            &ok_run
        )
        .is_err()
    );

    // Size mismatch (runs sum to 4 KiB != expected 8 KiB) -> rejected!
    assert!(
        validate_pfn_runs_to_spans(
            &regions,
            0x4_0000_0000,
            2 * PAGE_4K,
            BlobCacheMode::Cached,
            &ok_run
        )
        .is_err()
    );
}

#[test]
fn fence_ledger_binds_queue_and_mapping_generation_strictly() {
    let mut ledger = FenceSubmissionLedger::new();
    let chrome = ClientGrant {
        service_generation: 1,
        client_generation: 10,
    };
    let steam = ClientGrant {
        service_generation: 1,
        client_generation: 20,
    };

    // Chrome submits fence 5 on (ctx=1, ring=0) for (resource=7, mapping_generation=1).
    let svc5 = ledger.record_submit(chrome, 1, 0, 5, 7, 1).unwrap();
    // Duplicate/non-monotonic fence rejected.
    assert!(ledger.record_submit(chrome, 1, 0, 5, 7, 1).is_err());

    // Before fence 5 completes, resource 7 is unmapped and replaced by mapping_generation = 2.
    ledger.invalidate_mapping(chrome, 7, 1);

    // Queue watermark stays at 5 even after invalidation -> re-submitting <= 5 is rejected!
    assert!(ledger.record_submit(chrome, 1, 0, 5, 7, 2).is_err());

    // Late completion of fence 5 arrives -> retires 0 and CANNOT authorize gen 2.
    assert_eq!(ledger.retire_fence(chrome, 1, 0, svc5), 0);
    assert!(ledger.authorize_present(chrome, 1, 0, 7, 2, 5).is_err());

    // Submit fence 6 on ring 0 for gen 1 and fence 20 on ring 1 for gen 1.
    // Retiring fence 20 on ring 1 must NOT authorize pending fence 6 on ring 0!
    let svc6 = ledger.record_submit(chrome, 1, 0, 6, 7, 1).unwrap();
    let svc20 = ledger.record_submit(chrome, 1, 1, 20, 7, 1).unwrap();
    assert_eq!(ledger.retire_fence(chrome, 1, 1, svc20), 1);
    assert!(ledger.authorize_present(chrome, 1, 1, 7, 1, 20).is_ok());
    assert!(ledger.authorize_present(chrome, 1, 0, 7, 1, 6).is_err());

    // Once fence 6 retires on ring 0, gen 1 is authorized on ring 0, but gen 2 still fails.
    assert_eq!(ledger.retire_fence(chrome, 1, 0, svc6), 1);
    assert!(ledger.authorize_present(chrome, 1, 0, 7, 1, 6).is_ok());
    assert!(ledger.authorize_present(chrome, 1, 0, 7, 2, 6).is_err());
    // Monotonicity also persists after retirement (inflight is empty, watermark is still 6).
    assert!(ledger.record_submit(chrome, 1, 0, 6, 7, 2).is_err());

    // Cross-client isolation: Steam cannot use Chrome's completed fence, and revoking Chrome
    // leaves Steam's submission intact.
    let svc_steam10 = ledger.record_submit(steam, 1, 0, 10, 7, 1).unwrap();
    assert!(ledger.authorize_present(steam, 1, 0, 7, 1, 6).is_err());
    ledger.revoke_grant(chrome);
    assert!(ledger.authorize_present(chrome, 1, 0, 7, 1, 6).is_err());
    assert_eq!(ledger.inflight_count(steam), 1);
    assert_eq!(ledger.retire_fence(steam, 1, 0, svc_steam10), 1);
    assert!(ledger.authorize_present(steam, 1, 0, 7, 1, 10).is_ok());

    // Context teardown clears completed bindings for that context.
    ledger.destroy_context(steam, 1);
    assert!(ledger.authorize_present(steam, 1, 0, 7, 1, 10).is_err());

    // Exact retired identity check (Codex #49 review):
    // Submit 5 for resource A (100) and 6 for resource B (200) on the same queue.
    // Unknown future completion 999 must retire nothing.
    // Retiring 6 must authorize (A, 5) and (B, 6) ONLY — authorize_present(B, 5) MUST fail.
    let _svc_a5 = ledger.record_submit(steam, 2, 0, 5, 100, 1).unwrap();
    let svc_b6 = ledger.record_submit(steam, 2, 0, 6, 200, 1).unwrap();
    assert_eq!(ledger.retire_fence(steam, 2, 0, 999), 0);
    assert_eq!(ledger.inflight_count(steam), 2);
    assert!(ledger.authorize_present(steam, 2, 0, 100, 1, 5).is_err());
    assert!(ledger.authorize_present(steam, 2, 0, 200, 1, 6).is_err());

    assert_eq!(ledger.retire_fence(steam, 2, 0, svc_b6), 2);
    assert!(ledger.authorize_present(steam, 2, 0, 100, 1, 5).is_ok());
    assert!(ledger.authorize_present(steam, 2, 0, 200, 1, 6).is_ok());
    assert!(ledger.authorize_present(steam, 2, 0, 200, 1, 5).is_err());
    assert!(ledger.authorize_present(steam, 2, 0, 100, 1, 6).is_err());

    // Destroyed context reuse check (Codex #49 review):
    // Submit guest fence 10 on ctx 3, destroy ctx 3, recreate ctx 3 and submit BOTH guest fence 1
    // and the SAME guest fence 10. Delayed completion of old 10's service_fence_id must retire 0!
    let svc_old10 = ledger.record_submit(steam, 3, 0, 10, 300, 1).unwrap();
    ledger.destroy_context(steam, 3);
    let _svc_new1 = ledger.record_submit(steam, 3, 0, 1, 301, 1).unwrap();
    let svc_new10 = ledger.record_submit(steam, 3, 0, 10, 302, 1).unwrap();
    assert_ne!(svc_old10, svc_new10);
    assert_eq!(ledger.retire_fence(steam, 3, 0, svc_old10), 0);
    assert_eq!(ledger.inflight_count(steam), 2);
    assert!(ledger.authorize_present(steam, 3, 0, 301, 1, 1).is_err());
    assert!(ledger.authorize_present(steam, 3, 0, 302, 1, 10).is_err());
    assert_eq!(ledger.retire_fence(steam, 3, 0, svc_new10), 2);
    assert!(ledger.authorize_present(steam, 3, 0, 301, 1, 1).is_ok());
    assert!(ledger.authorize_present(steam, 3, 0, 302, 1, 10).is_ok());

    // Capacity rejection regression (Codex #49 review):
    // Rejected new ctx_id submissions past MAX_QUEUES_PER_CLIENT must NOT grow contexts.
    let mut cap_ledger = FenceSubmissionLedger::new();
    for ctx_id in 1..=(MAX_QUEUES_PER_CLIENT as u32) {
        cap_ledger.record_submit(chrome, ctx_id, 0, 1, 1, 1).unwrap();
    }
    assert_eq!(cap_ledger.active_context_count(chrome), MAX_QUEUES_PER_CLIENT);
    for extra_ctx in (MAX_QUEUES_PER_CLIENT as u32 + 1)..=(MAX_QUEUES_PER_CLIENT as u32 + 16) {
        assert!(cap_ledger.record_submit(chrome, extra_ctx, 0, 1, 1, 1).is_err());
    }
    assert_eq!(cap_ledger.active_context_count(chrome), MAX_QUEUES_PER_CLIENT);
}

#[test]
fn granted_blob_page_table_enforces_allocation_bounds_cross_client_disjointness_and_unmap_ack() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let chrome = ClientGrant {
        service_generation: 1,
        client_generation: 10,
    };
    let steam = ClientGrant {
        service_generation: 1,
        client_generation: 20,
    };

    let mut table = GrantedBlobPageTable::new();
    let chrome_runs = [PfnRun {
        guest_pfn: 0x0010_0000 / PAGE_4K,
        page_count: 4,
    }];
    let chrome_bounds = 0x2_0010_0000..0x2_0010_4000;

    // PFN run outside trusted per-allocation bounds is rejected even though inside service RAM.
    let bad_bounds = 0x2_0020_0000..0x2_0020_4000;
    assert!(
        table
            .grant_blob_spans(
                &regions,
                chrome,
                1,
                1,
                bad_bounds,
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &chrome_runs,
            )
            .is_err()
    );

    // Valid Chrome grant succeeds.
    let spans = table
        .grant_blob_spans(
            &regions,
            chrome,
            1,
            1,
            chrome_bounds.clone(),
            0x4_0000_0000,
            4 * PAGE_4K,
            BlobCacheMode::Cached,
            &chrome_runs,
        )
        .unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(table.active_span_count(), 1);

    // Sibling Steam cannot be granted overlapping host physical pages while Chrome holds them.
    let overlap_runs = [PfnRun {
        guest_pfn: 0x0010_2000 / PAGE_4K,
        page_count: 4,
    }];
    assert!(
        table
            .grant_blob_spans(
                &regions,
                steam,
                1,
                1,
                0x2_0010_2000..0x2_0010_6000,
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &overlap_runs,
            )
            .is_err()
    );

    // Starting unmap puts pages into PendingUnmapAck: Steam STILL cannot reuse them until ack!
    let rev1 = RevocationId(1);
    assert_eq!(table.begin_unmap(chrome, 1, 1, rev1), 1);
    assert_eq!(table.active_span_count(), 0);
    assert_eq!(table.pending_unmap_count(), 1);
    assert!(
        table
            .grant_blob_spans(
                &regions,
                steam,
                1,
                1,
                chrome_bounds.clone(),
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &chrome_runs,
            )
            .is_err()
    );

    // Once hypervisor confirms NPT unmap + TLB flush ack, Steam can cleanly take those pages.
    assert_eq!(table.confirm_unmap_ack(rev1), 1);
    assert_eq!(table.pending_unmap_count(), 0);
    assert!(
        table
            .grant_blob_spans(
                &regions,
                steam,
                1,
                1,
                chrome_bounds.clone(),
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &chrome_runs,
            )
            .is_ok()
    );

    // Quarantined unmap permanently locks pages from any future client reuse.
    let rev2 = RevocationId(2);
    assert_eq!(table.begin_revoke_grant(steam, rev2), 1);
    assert_eq!(table.quarantine_unmap(rev2), 1);
    assert_eq!(table.quarantined_span_count(), 1);
    assert!(
        table
            .grant_blob_spans(
                &regions,
                chrome,
                2,
                1,
                chrome_bounds,
                0x4_0000_0000,
                4 * PAGE_4K,
                BlobCacheMode::Cached,
                &chrome_runs,
            )
            .is_err()
    );
}

#[test]
fn large_fragmented_blob_32768_runs_decodes_grants_and_rejects_overlaps_and_32769() {
    use cranos_runtime::gpu_protocol::{MAX_GRANTED_PAGE_SPANS, MAX_PFN_RUNS};

    assert_eq!(MAX_PFN_RUNS, 32768);
    assert_eq!(MAX_GRANTED_PAGE_SPANS, 131072);

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 2048 << 20,
        gpu_bar1: None,
    };

    // Build 32768 non-contiguous 4 KiB PFN runs (128 MiB completely fragmented, covering 64-128 MiB
    // DXVK sysmem chunks) in reverse order to exercise the O(n log n) sort + BTreeMap overlap path.
    let n = MAX_PFN_RUNS;
    let total_bytes = (n as u64) * PAGE_4K;
    let mut payload = Vec::with_capacity(16 + n * 16);
    payload.extend_from_slice(&total_bytes.to_le_bytes());
    payload.extend_from_slice(&1u32.to_le_bytes()); // Cached (WB)
    payload.extend_from_slice(&(n as u32).to_le_bytes());
    for i in (0..n).rev() {
        let pfn = (i as u64) * 2 + 16;
        payload.extend_from_slice(&pfn.to_le_bytes());
        payload.extend_from_slice(&1u64.to_le_bytes());
    }
    let parsed = MapBlobResp::decode(&payload).unwrap();
    assert_eq!(parsed.pfn_runs.len(), MAX_PFN_RUNS);

    // 32769 runs must be rejected at decode time.
    let mut over_payload = Vec::with_capacity(16 + (n + 1) * 16);
    over_payload.extend_from_slice(&((n as u64 + 1) * PAGE_4K).to_le_bytes());
    over_payload.extend_from_slice(&1u32.to_le_bytes());
    over_payload.extend_from_slice(&((n + 1) as u32).to_le_bytes());
    for i in 0..=n {
        over_payload.extend_from_slice(&((i as u64) * 2 + 16).to_le_bytes());
        over_payload.extend_from_slice(&1u64.to_le_bytes());
    }
    assert!(MapBlobResp::decode(&over_payload).is_err());

    let mut table = GrantedBlobPageTable::new();
    let chrome = ClientGrant {
        service_generation: 1,
        client_generation: 1,
    };
    let steam = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let bounds = regions.service_ram_hpa..(regions.service_ram_hpa + regions.service_ram_bytes);
    let spans = table
        .grant_blob_spans(
            &regions,
            chrome,
            1,
            1,
            bounds.clone(),
            0x4_0000_0000,
            total_bytes,
            BlobCacheMode::Cached,
            &parsed.pfn_runs,
        )
        .unwrap();
    assert_eq!(spans.len(), MAX_PFN_RUNS);
    assert_eq!(table.active_span_count(), MAX_PFN_RUNS);

    // Multi-page range enclosing an existing single-page entry in BTreeMap must be rejected.
    let enclosing = [PfnRun {
        guest_pfn: 15,
        page_count: 3,
    }];
    assert!(
        table
            .grant_blob_spans(
                &regions,
                steam,
                1,
                1,
                bounds.clone(),
                0x4_0000_0000,
                3 * PAGE_4K,
                BlobCacheMode::Cached,
                &enclosing,
            )
            .is_err()
    );

    // Disjoint gap page (PFN 17 sits strictly between 16 and 18) must succeed.
    let gap = [PfnRun {
        guest_pfn: 17,
        page_count: 1,
    }];
    assert!(
        table
            .grant_blob_spans(
                &regions,
                steam,
                1,
                1,
                bounds,
                0x4_0000_0000,
                PAGE_4K,
                BlobCacheMode::Cached,
                &gap,
            )
            .is_ok()
    );
    assert_eq!(table.active_span_count(), MAX_PFN_RUNS + 1);

    let rev = RevocationId(99);
    assert_eq!(table.begin_unmap(chrome, 1, 1, rev), MAX_PFN_RUNS);
    assert_eq!(table.confirm_unmap_ack(rev), MAX_PFN_RUNS);
    assert_eq!(table.active_span_count(), 1);
}

#[test]
fn gpu_telemetry_codec_round_trips_and_rejects_invalid_payloads() {
    assert!(Frame::gpu_telemetry(0).is_err());
    let req = Frame::gpu_telemetry(42).unwrap();
    assert_eq!(req.header.opcode, Opcode::GpuTelemetry);
    assert_eq!(req.header.client_generation, 0);
    assert_eq!(req.header.seq, 42);
    assert!(req.payload.is_empty());
    let wire = req.encode().unwrap();
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&wire).unwrap();
    assert_eq!(dec.next_frame().unwrap(), Some(req));

    let full = GpuTelemetry {
        pstate: Some(8),
        power_mw: Some(18_820),
        temp_c: Some(82),
        util: Some(GpuUtilTelemetry {
            gpu_pct: 3,
            mem_pct: 12,
        }),
        vram: Some(GpuVramTelemetry {
            used_bytes: 145 << 20,
            free_bytes: 7824 << 20,
            total_bytes: 8192 << 20,
        }),
    };
    let encoded = full.encode().unwrap();
    assert_eq!(encoded.len(), GPU_TELEMETRY_BYTES);
    assert_eq!(
        u32::from_le_bytes(encoded[0..4].try_into().unwrap()),
        TELEM_PSTATE | TELEM_POWER_MW | TELEM_TEMP_C | TELEM_VRAM | TELEM_UTIL
    );
    assert_eq!(u32::from_le_bytes(encoded[4..8].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 18_820);
    assert_eq!(u32::from_le_bytes(encoded[12..16].try_into().unwrap()), 82);
    assert_eq!(u32::from_le_bytes(encoded[16..20].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(encoded[20..24].try_into().unwrap()), 12);
    assert_eq!(
        u64::from_le_bytes(encoded[24..32].try_into().unwrap()),
        145 << 20
    );
    assert_eq!(
        u64::from_le_bytes(encoded[32..40].try_into().unwrap()),
        7824 << 20
    );
    assert_eq!(
        u64::from_le_bytes(encoded[40..48].try_into().unwrap()),
        8192 << 20
    );
    assert_eq!(GpuTelemetry::decode(&encoded).unwrap(), full);

    let partial = GpuTelemetry {
        pstate: Some(0),
        power_mw: Some(115_000),
        temp_c: None,
        util: None,
        vram: None,
    };
    let partial_wire = partial.encode().unwrap();
    assert_eq!(GpuTelemetry::decode(&partial_wire).unwrap(), partial);

    // Reject wrong length, zero flags, unknown flags, and out-of-range fields.
    assert!(GpuTelemetry::decode(&encoded[..47]).is_err());
    let mut too_long = encoded.to_vec();
    too_long.push(0);
    assert!(GpuTelemetry::decode(&too_long).is_err());

    let mut zero_flags = encoded;
    zero_flags[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert!(GpuTelemetry::decode(&zero_flags).is_err());

    let mut unknown_flag = encoded;
    unknown_flag[0..4].copy_from_slice(&(TELEM_PSTATE | (1 << 5)).to_le_bytes());
    assert!(GpuTelemetry::decode(&unknown_flag).is_err());

    let mut bad_pstate = encoded;
    bad_pstate[4..8].copy_from_slice(&32u32.to_le_bytes());
    assert!(GpuTelemetry::decode(&bad_pstate).is_err());

    let mut bad_temp = encoded;
    bad_temp[12..16].copy_from_slice(&256u32.to_le_bytes());
    assert!(GpuTelemetry::decode(&bad_temp).is_err());

    let mut bad_util = encoded;
    bad_util[16..20].copy_from_slice(&101u32.to_le_bytes());
    assert!(GpuTelemetry::decode(&bad_util).is_err());

    let mut bad_vram = encoded;
    bad_vram[40..48].copy_from_slice(&0u64.to_le_bytes());
    assert!(GpuTelemetry::decode(&bad_vram).is_err());
}
