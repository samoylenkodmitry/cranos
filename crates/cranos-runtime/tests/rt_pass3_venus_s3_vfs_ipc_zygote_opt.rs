use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootHistoryEntry, BootHistoryRing, evaluate_boot_budget, hash_kernel_tag,
};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
};
use cranos_runtime::gpu_protocol::{
    CLIENT_FLAG_FENCE_READY, CLIENT_FLAG_RENDERER_DRAIN, Frame, FrameDecoder, FrameHeader, Opcode,
    ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow, VIRTIO_GPU_CAPSET_VENUS};
use cranos_runtime::io_qos_scheduler::{
    DispatchedIo, IO_QOS_POLICY_WIRE_LEN, IoOpKind, IoPriorityClass, IoQosError, IoQosPolicy,
    IoQosScheduler, IoRequest, IoRequestId, StreamKey,
};
use cranos_runtime::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID};
use cranos_runtime::linux_app::{Entry, parse as parse_linux_apps};
use cranos_runtime::net_driver_sdk::{
    DEFAULT_MTU, ETH_HEADER_LEN, IommuDomainToken, MIN_ETH_FRAME_BYTES, MediatedNicHost,
    NapiPollOutcome, NetDescriptor, NetPciTarget, TX_OFFLOAD_IPV4_CSUM, TX_OFFLOAD_TCP_CSUM,
    build_net_driver_manifest, build_test_ethernet_frame, build_test_ethernet_frame_into,
    run_kernel_selftest,
};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::perf_profiler_policy::{
    CandidatePerfSample, DEFAULT_FRAME_BUDGET_60HZ_US, FrameWindow, JankAttribution,
    LedgerGateVerdict, LedgerGateVerdictRef, LedgerMetric, PerfLedgerRow, PerfProfilerError,
    PerfProfilerPolicy, PerfProfilerRing, PerfSubsystem, evaluate_ledger, evaluate_ledger_ref,
    evaluate_ledger_row, evaluate_ledger_row_ref,
};
use cranos_runtime::s3_device_policy::{
    S3HistoryEntry, S3HistoryRing, S3RegressionThresholds, S3ResumeTrace, S3TargetProfile,
    S3WakeSecurity, WakePolicy, WakeSource, compare_s3_traces, compare_s3_traces_into,
    evaluate_s3_resume, evaluate_s3_resume_into,
};
use cranos_runtime::service_ipc::{
    HttpHeadersRef, HttpMethod, ServiceBroker, ServiceCapability, ServiceProvider, ServiceRequest,
    TlsHttpReply, decode_request_ref, decode_response_ref, encode_request_frame,
    encode_request_ref_vec_into, encode_response_ref_vec_into,
};
use cranos_runtime::venus_bridge::{
    VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
    VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, VIRTIO_GPU_CMD_SUBMIT_3D, VIRTIO_GPU_FLAG_FENCE, VenusBridge,
};
use cranos_runtime::vfs_bridge::{
    HostVfsTarget, VfsDirEntry, VfsDirEntryRef, pack_readdir_page, pack_readdir_page_into,
    pack_readdir_page_refs_into, unpack_readdir_page_refs_into,
};
use cranos_runtime::workspace_window_policy::{
    AppKeyHash, AppLayoutStore, LogicalRect, MonitorId, MonitorWorkArea, SnapZone, WindowId,
    WindowLayer, WindowSpec, WorkAreaInsets, WorkspaceId, WorkspaceWindowPolicy, ZOrderEntry,
};
use cranos_runtime::zygote::{
    CAP_VENUS, CAP_WAYLAND, EVT_ERROR, SavedGroup, ZYGOTE_MAGIC, ZygoteAppRecord, ZygoteEvent,
    ZygoteGroupTable, ZygoteHostCaps, decode_event, decode_event_into,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if IN_MEASURE.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if IN_MEASURE.try_with(Cell::get).unwrap_or(false) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let a0 = ALLOC_COUNT.load(Ordering::SeqCst);
    let r0 = REALLOC_COUNT.load(Ordering::SeqCst);
    let b0 = ALLOC_BYTES.load(Ordering::SeqCst);
    IN_MEASURE.with(|flag| flag.set(true));
    let out = f();
    IN_MEASURE.with(|flag| flag.set(false));
    let a1 = ALLOC_COUNT.load(Ordering::SeqCst);
    let r1 = REALLOC_COUNT.load(Ordering::SeqCst);
    let b1 = ALLOC_BYTES.load(Ordering::SeqCst);
    (
        out,
        a1.saturating_sub(a0),
        r1.saturating_sub(r0),
        b1.saturating_sub(b0),
    )
}

fn assert_canary_hook_active() {
    let (_, a, _, b) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        let sum: u64 = bx.iter().map(|&v| u64::from(v)).sum();
        drop(bx);
        sum
    });
    assert!(
        a >= 1 && b >= 64,
        "counting allocator canary failed: allocs={a} bytes={b}"
    );
}

fn sample_policy_16() -> PerfProfilerPolicy {
    let mut p = PerfProfilerPolicy {
        generation: 7,
        ..Default::default()
    };
    p.ledger_rows.clear();
    for i in 0..16u64 {
        p.ledger_rows.push(PerfLedgerRow {
            row_id: format!("layout_row_{i:02}_steady_60hz"),
            baseline_p99_us: 6_000 + i * 250,
            max_p99_budget_us: 14_000 + i * 250,
            baseline_max_us: 11_000 + i * 300,
            max_pause_budget_us: 25_000 + i * 300,
            baseline_rss_kib: 120_000 + i * 1_024,
            max_rss_budget_kib: 180_000 + i * 1_024,
            baseline_min_fps_x100: 5_950,
            min_fps_budget_x100: 5_400,
        });
    }
    p
}

fn sample_boot_trace(failing: bool) -> ColdBootTrace {
    const HZ: u64 = 3_000_000_000;
    const MS: u64 = 3_000_000;
    const US: u64 = 3_000;
    let base = 10_000_000u64;
    let ms = |m: u64| base + m * MS;
    let (uefi_ms, k_ms, smp_ms, frame_ms, dns_ms, pix_ms) = if failing {
        (950, 960, 1_300, 2_100, 2_600, 3_100)
    } else {
        (215, 220, 238, 305, 420, 1_100)
    };
    let raw = RawBootTrace {
        clock_source: String::from("CPUID"),
        tsc_hz: HZ,
        has_efi_handoff: true,
        base_tsc: base,
        kernel_entry_tsc: ms(k_ms),
        uefi_timing: Some(LoaderTiming::new(
            base,
            base + (uefi_ms * MS) / 6,
            base + (uefi_ms * MS) / 3,
            base + (uefi_ms * MS) * 2 / 3,
            base + (uefi_ms * MS) * 5 / 6,
            ms(uefi_ms),
        )),
        phases: vec![
            ("cpu", ms(k_ms) + 500 * US),
            ("memory", ms(k_ms) + 2_000 * US),
            ("nvme", ms(k_ms) + 8_000 * US),
            ("smp", ms(smp_ms)),
            ("ui", ms(frame_ms) - 10_000 * US),
            ("frame", ms(frame_ms)),
            ("usb", ms(frame_ms) + 15_000 * US),
            ("discovery", ms(frame_ms) + 30_000 * US),
            ("archives", ms(frame_ms) + 40_000 * US),
            ("ready", ms(frame_ms) + 45_000 * US),
        ],
        nic_link_tsc: Some(ms(frame_ms + 25)),
        ipv4_ready_tsc: Some(ms(frame_ms + 75)),
        dhcp_ready_tsc: Some(ms(frame_ms + 75)),
        dns_configured_tsc: Some(ms(frame_ms + 75)),
        dns_resolved_tsc: Some(ms(dns_ms)),
        snapshot_store_ready_tsc: Some(ms(frame_ms) + 5_000 * US),
        snapshot_ready_tsc: Some(ms(dns_ms + 100)),
        snapshot_label: Some(String::from("base:@linux")),
        zygote_ready_tsc: Some(ms(dns_ms + 140)),
        first_app_pixel_tsc: Some(ms(pix_ms)),
    };
    ColdBootTrace::from_raw(&raw)
}

fn sample_s3_trace(failing: bool) -> S3ResumeTrace {
    S3ResumeTrace {
        wake_source: Some(if failing {
            WakeSource::UsbMouse
        } else {
            WakeSource::PowerButton
        }),
        firmware_wake_us: if failing { 420_000 } else { 150_000 },
        platform_iommu_us: if failing { 140_000 } else { 40_000 },
        i8042_restore_us: 10_000,
        nvme_ready_us: if failing { 360_000 } else { 110_000 },
        display_cover_us: if failing { 350_000 } else { 190_000 },
        input_ready_us: 80_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: !failing,
            cover_painted_before_input_unmask: !failing,
            i8042_xlate_restored: true,
        },
    }
}

fn sample_entry() -> Entry {
    let mut entries = parse_linux_apps(
        b"ubuntu editor+web+audio+vfs=ro+home=dir:/vol0/home/work+mount=docs=/vol0/docs:ro+mount=proj=/ntfs1/projects:rw Editor\n",
    )
    .expect("valid entry line");
    entries.pop().expect("one parsed entry")
}

fn reply_frame(
    op: Opcode,
    status: WireStatus,
    client_gen: u32,
    seq: u64,
    payload: Vec<u8>,
) -> Vec<u8> {
    Frame {
        header: FrameHeader {
            opcode: op,
            status_or_flags: status as u32,
            payload_len: payload.len() as u32,
            client_generation: client_gen,
            seq,
        },
        payload,
    }
    .encode()
    .unwrap()
}

fn build_venus_ready_bridge(clients: usize) -> (VenusBridge, Vec<ClientGrant>) {
    let backing = ServiceBackingRegions {
        service_ram_hpa: 0x2000_0000,
        service_ram_bytes: 256 * 1024 * 1024,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(backing, 16).unwrap();
    let mut dec = FrameDecoder::new();
    let tx = bridge.drain_service_tx(65536);
    dec.push_bytes(&tx).unwrap();
    let mut hello_rx = Vec::new();
    while let Some(f) = dec.next_frame().unwrap() {
        let mut p = Vec::new();
        for v in [8u32, 0, 16, 1] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        hello_rx.extend_from_slice(&reply_frame(
            Opcode::Hello,
            WireStatus::Ok,
            0,
            f.header.seq,
            p,
        ));
    }
    bridge.push_service_rx(&hello_rx).unwrap();

    let mut grants = Vec::with_capacity(clients);
    for i in 0..clients {
        let g = bridge
            .register_client(
                ShmWindow {
                    guest_base: 0x4000_0000 + (i as u64) * 0x10_0000,
                    len: 0x10_0000,
                },
                64 * 1024 * 1024,
                1920,
                1080,
            )
            .unwrap();
        let req_bytes = bridge.drain_service_tx(65536);
        dec.push_bytes(&req_bytes).unwrap();
        let mut resp = Vec::new();
        while let Some(f) = dec.next_frame().unwrap() {
            let mut p = Vec::new();
            let flags =
                CLIENT_FLAG_RENDERER_DRAIN | (f.header.status_or_flags & CLIENT_FLAG_FENCE_READY);
            for v in [1000 + f.header.client_generation, 0, 16, flags] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            resp.extend_from_slice(&reply_frame(
                f.header.opcode,
                WireStatus::Ok,
                f.header.client_generation,
                f.header.seq,
                p,
            ));
        }
        bridge.push_service_rx(&resp).unwrap();

        let mut ctx_req = [0u8; 96];
        ctx_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
        ctx_req[16..20].copy_from_slice(&1u32.to_le_bytes());
        ctx_req[24..28].copy_from_slice(&5u32.to_le_bytes());
        ctx_req[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        ctx_req[32..37].copy_from_slice(b"venus");
        bridge.submit_guest_cmd(g, 1, &ctx_req, 64).unwrap();
        let req_bytes = bridge.drain_service_tx(65536);
        dec.push_bytes(&req_bytes).unwrap();
        resp.clear();
        while let Some(f) = dec.next_frame().unwrap() {
            resp.extend_from_slice(&reply_frame(
                f.header.opcode,
                WireStatus::Ok,
                f.header.client_generation,
                f.header.seq,
                Vec::new(),
            ));
        }
        bridge.push_service_rx(&resp).unwrap();
        let mut sink = [0u8; 64];
        let _ = bridge.pop_guest_completion_into(g, &mut sink);
        grants.push(g);
    }
    (bridge, grants)
}

fn laptop_edp() -> MonitorWorkArea {
    MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(0, 0, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets {
            top_system_bar: 32,
            bottom_dock: 72,
            left_inset: 0,
            right_inset: 0,
        },
        is_primary: true,
    }
}

struct ReusableTlsProvider {
    body: Vec<u8>,
}

impl ReusableTlsProvider {
    fn new(size: usize) -> Self {
        Self {
            body: vec![0x5Au8; size],
        }
    }
}

impl ServiceProvider for ReusableTlsProvider {
    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        _host: &str,
        _port: u16,
        _path: &str,
        _headers: &[(String, String)],
        _body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        Ok(TlsHttpReply {
            status_code: 200,
            headers: vec![
                (
                    String::from("content-type"),
                    String::from("application/json"),
                ),
                (String::from("cache-control"), String::from("no-store")),
            ],
            body: self.body.clone(),
        })
    }

    fn on_tls_http_into(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        _host: &str,
        _port: u16,
        _path: &str,
        _headers: HttpHeadersRef<'_>,
        _body: &[u8],
        reply_out: &mut TlsHttpReply,
    ) -> Result<(), i64> {
        reply_out.status_code = 200;
        let pairs = [
            ("content-type", "application/json"),
            ("cache-control", "no-store"),
        ];
        for (i, &(k, v)) in pairs.iter().enumerate() {
            if let Some((dk, dv)) = reply_out.headers.get_mut(i) {
                dk.clear();
                dk.push_str(k);
                dv.clear();
                dv.push_str(v);
            } else {
                reply_out.headers.push((String::from(k), String::from(v)));
            }
        }
        reply_out.headers.truncate(pairs.len());
        reply_out.body.clear();
        reply_out.body.extend_from_slice(&self.body);
        Ok(())
    }
}

struct LegacyOnlyTlsProvider {
    body: Vec<u8>,
}

impl LegacyOnlyTlsProvider {
    fn new(size: usize) -> Self {
        Self {
            body: vec![0x5Au8; size],
        }
    }
}

impl ServiceProvider for LegacyOnlyTlsProvider {
    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        _host: &str,
        _port: u16,
        _path: &str,
        _headers: &[(String, String)],
        _body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        Ok(TlsHttpReply {
            status_code: 200,
            headers: vec![
                (
                    String::from("content-type"),
                    String::from("application/json"),
                ),
                (String::from("cache-control"), String::from("no-store")),
            ],
            body: self.body.clone(),
        })
    }
}

#[test]
fn stream354_parity_across_all_10_modules() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // 1. perf_profiler_policy: decode_into, decode_or_default_into, exact error format, ledger_ref, attribute_jank_into.
    let policy = sample_policy_16();
    let blob = policy.encode().unwrap();
    let mut reused = PerfProfilerPolicy::default();
    reused.decode_into(&blob).unwrap();
    assert_eq!(reused, policy);

    let mut bad_crc = blob.clone();
    bad_crc[15] ^= 0xAA;
    let err_crc = reused.decode_into(&bad_crc).unwrap_err();
    assert_eq!(reused, policy, "decode_into must be atomic on CRC error");
    match err_crc {
        PerfProfilerError::CorruptPolicy(msg) => {
            assert!(msg.starts_with("CRC32 mismatch: expected 0x"));
            assert!(msg.contains(", got 0x"));
            assert_eq!(
                msg.len(),
                "CRC32 mismatch: expected 0x12345678, got 0x12345678".len()
            );
        }
        other => panic!("unexpected err: {other:?}"),
    }

    let mut bad_ver = blob.clone();
    bad_ver[8..10].copy_from_slice(&99u16.to_le_bytes());
    let body_len = bad_ver.len() - 4;
    let crc = crc32_ieee(&bad_ver[..body_len]);
    bad_ver[body_len..].copy_from_slice(&crc.to_le_bytes());
    let err_ver = PerfProfilerPolicy::decode(&bad_ver).unwrap_err();
    assert_eq!(
        err_ver,
        PerfProfilerError::CorruptPolicy(String::from("unsupported CRNPRF01 version 99"))
    );

    let mut fallback = policy.clone();
    assert!(fallback.decode_or_default_into(&bad_crc));
    assert_eq!(fallback, PerfProfilerPolicy::default());
    assert!(!fallback.decode_or_default_into(&blob));
    assert_eq!(fallback, policy);

    let reg_sample = CandidatePerfSample {
        p99_us: 99_999,
        max_us: 100_000,
        rss_kib: 150_000,
        min_fps_x100: 5_900,
    };
    let v_owned = evaluate_ledger(
        &policy.ledger_rows,
        &[("layout_row_15_steady_60hz", reg_sample)],
    );
    let v_ref = evaluate_ledger_ref(
        &policy.ledger_rows,
        &[("layout_row_15_steady_60hz", reg_sample)],
    );
    assert_eq!(v_ref.to_owned_verdict(), v_owned);
    assert!(matches!(
        v_ref,
        LedgerGateVerdictRef::Regressed {
            row_id: "layout_row_15_steady_60hz",
            metric: LedgerMetric::P99Us,
            ..
        }
    ));
    let miss_owned = evaluate_ledger(&policy.ledger_rows, &[("unknown_row", reg_sample)]);
    let miss_ref = evaluate_ledger_ref(&policy.ledger_rows, &[("unknown_row", reg_sample)]);
    assert_eq!(miss_ref.to_owned_verdict(), miss_owned);
    assert_eq!(
        evaluate_ledger_row_ref(&policy.ledger_rows[0], reg_sample).to_owned_verdict(),
        evaluate_ledger_row(&policy.ledger_rows[0], reg_sample)
    );

    let mut ring = PerfProfilerRing::new();
    ring.record_span(0, PerfSubsystem::GpuBridgeVenus, 0xCAFE, 10_000, 12_000);
    let mut attr = JankAttribution::default();
    ring.attribute_jank_into(
        FrameWindow {
            frame_id: 1,
            start_us: 10_000,
            end_us: 30_000,
            budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
        },
        &mut attr,
    );
    assert_eq!(attr.overlapping_spans, 1);
    assert_eq!(attr.union_attributed_us, 12_000);
    assert_eq!(attr.unexplained_residual_us, 8_000);
    assert_eq!(attr.dominant_subsystem, Some(PerfSubsystem::GpuBridgeVenus));
    assert_eq!(attr.dominant_site_hash, 0xCAFE);

    // 2. io_qos_scheduler: error strings, reset(), dispatch_batch_into(), latency ring replacement.
    assert_eq!(
        IoQosPolicy::decode(&[0u8; 12]),
        Err(IoQosError::CodecError(String::from(
            "expected 60 bytes, got 12"
        )))
    );
    let mut qos_bad_ver = IoQosPolicy::default().encode().unwrap();
    qos_bad_ver[8..12].copy_from_slice(&7u32.to_le_bytes());
    let qcrc = crc32_ieee(&qos_bad_ver[..IO_QOS_POLICY_WIRE_LEN - 4]);
    qos_bad_ver[IO_QOS_POLICY_WIRE_LEN - 4..].copy_from_slice(&qcrc.to_le_bytes());
    assert_eq!(
        IoQosPolicy::decode(&qos_bad_ver),
        Err(IoQosError::CodecError(String::from(
            "unsupported codec version 7"
        )))
    );

    let mut sched = IoQosScheduler::new(IoQosPolicy::default()).unwrap();
    let mut batch: Vec<DispatchedIo> = Vec::with_capacity(64);
    for round in 0..4u64 {
        sched.reset();
        for i in 1..=200u64 {
            let prio = match i % 4 {
                0 => IoPriorityClass::CriticalBootSnapshot,
                1 => IoPriorityClass::InteractiveUiAndVr,
                2 => IoPriorityClass::LlmModelStreaming,
                _ => IoPriorityClass::BackgroundMaintenance,
            };
            sched
                .enqueue(IoRequest {
                    id: IoRequestId(round * 1000 + i),
                    priority: prio,
                    op: IoOpKind::Read,
                    stream: StreamKey(i % 8 + 1),
                    lba: i * 8,
                    blocks: 8,
                    enqueue_us: i * 100,
                })
                .unwrap();
            let n = sched.dispatch_batch_into(i * 100 + 10, 8, &mut batch);
            assert!(n >= 1);
            for d in &batch {
                let svc = ((i.wrapping_mul(37) ^ round) % 900) + 50;
                sched.complete(d.request.id, d.dispatch_us + svc).unwrap();
            }
        }
        let tel = sched.telemetry();
        assert_eq!(tel.total_inflight, 0);
        for l in &tel.tier_latency {
            assert!(l.p50_us <= l.p95_us && l.p95_us <= l.p99_us && l.p99_us <= l.max_us);
        }
    }

    // 3. workspace_window_policy: reserve() bug fix (cap=32 -> decode 64), z-order skip-sort, single-monitor scanout.
    let mut big_store = AppLayoutStore::new();
    for i in 0..64u64 {
        big_store.remember(
            AppKeyHash::new(1000 + i * 17).unwrap(),
            MonitorId(1),
            WorkspaceId::new(((i % 4) + 1) as u8).unwrap(),
            SnapZone::Floating,
            LogicalRect::new((i as i32) * 10, 40, 800, 600),
        );
    }
    let big_wire = big_store.encode().unwrap();
    let mut small_store = AppLayoutStore::new();
    for i in 0..32u64 {
        small_store.remember(
            AppKeyHash::new(1 + i).unwrap(),
            MonitorId(1),
            WorkspaceId::ONE,
            SnapZone::Floating,
            LogicalRect::new(0, 0, 640, 480),
        );
    }
    let mut wire_reused = Vec::new();
    big_store.encode_into(&mut wire_reused).unwrap();
    assert_eq!(wire_reused, big_wire);
    small_store.decode_into(&big_wire).unwrap();
    assert_eq!(small_store, big_store);

    let mut wsp = WorkspaceWindowPolicy::new();
    wsp.add_or_reconnect_monitor(laptop_edp()).unwrap();
    for i in 0..16u64 {
        wsp.open_window(WindowSpec {
            window_id: WindowId(100 + i),
            app_key_hash: AppKeyHash::new(i + 1).unwrap(),
            monitor_id: Some(MonitorId(1)),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect::new((i as i32) * 12, 48, 800, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    }
    let mut z_out = [ZOrderEntry {
        window_id: WindowId(0),
        monitor_id: MonitorId(0),
        workspace_id: WorkspaceId::ONE,
        layer: WindowLayer::NormalWindow,
        rect: LogicalRect::new(0, 0, 1, 1),
        focused: false,
        direct_scanout: false,
    }; 32];
    let n = wsp.compute_z_order_into(MonitorId(1), &mut z_out).unwrap();
    assert_eq!(n, 16);
    assert_eq!(z_out[15].window_id, WindowId(115));
    let mut json_buf = String::from("PREFIX:");
    wsp.append_status_json_into(1, None, &mut json_buf);
    assert!(json_buf.starts_with("PREFIX:{"));

    // 4. s3_device_policy: enabled_sources_into, record parity on failing/spurious, decode_into, eval/compare_into violation reuse.
    let wp = WakePolicy::safe_default();
    let mut sources_buf = Vec::new();
    wp.enabled_sources_into(&mut sources_buf);
    assert_eq!(sources_buf, wp.enabled_sources());
    assert_eq!(sources_buf.len(), wp.enabled_count());

    let s3_ok = sample_s3_trace(false);
    let s3_fail = sample_s3_trace(true);
    let mut s3_ring = S3HistoryRing::new();
    for i in 0..24usize {
        let tr = if i % 2 == 0 { &s3_ok } else { &s3_fail };
        let recorded = *s3_ring.record(tr, S3TargetProfile::BareMetalTarget, Some(wp));
        let ref_verdict = evaluate_s3_resume(tr, S3TargetProfile::BareMetalTarget, Some(wp));
        let expected = S3HistoryEntry::from_verdict(recorded.cycle_seq, tr, &ref_verdict);
        assert_eq!(recorded, expected);
    }
    assert_eq!(s3_ring.len(), 16);
    let mut s3_wire = Vec::new();
    s3_ring.encode_into(&mut s3_wire).unwrap();
    assert_eq!(s3_wire, s3_ring.encode().unwrap());
    let mut s3_reused = S3HistoryRing::new();
    s3_reused.decode_into(&s3_wire).unwrap();
    assert_eq!(s3_reused, s3_ring);
    let mut s3_bad = s3_wire.clone();
    s3_bad[30] ^= 0xFF;
    assert!(s3_reused.decode_into(&s3_bad).is_err());
    assert_eq!(
        s3_reused, s3_ring,
        "S3HistoryRing::decode_into must be atomic"
    );
    assert!(s3_reused.decode_recover_into(&s3_bad).is_some());
    assert!(s3_reused.is_empty());

    let mut s3_v = evaluate_s3_resume(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
    evaluate_s3_resume_into(
        &s3_ok,
        S3TargetProfile::BareMetalTarget,
        Some(wp),
        &mut s3_v,
    );
    assert_eq!(
        s3_v,
        evaluate_s3_resume(&s3_ok, S3TargetProfile::BareMetalTarget, Some(wp))
    );
    evaluate_s3_resume_into(
        &s3_fail,
        S3TargetProfile::BareMetalTarget,
        Some(wp),
        &mut s3_v,
    );
    assert_eq!(
        s3_v,
        evaluate_s3_resume(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp))
    );

    let mut s3_diff = compare_s3_traces(&s3_ok, &s3_fail, S3RegressionThresholds::default());
    compare_s3_traces_into(
        &s3_ok,
        &s3_ok,
        S3RegressionThresholds::default(),
        &mut s3_diff,
    );
    assert_eq!(
        s3_diff,
        compare_s3_traces(&s3_ok, &s3_ok, S3RegressionThresholds::default())
    );
    compare_s3_traces_into(
        &s3_ok,
        &s3_fail,
        S3RegressionThresholds::default(),
        &mut s3_diff,
    );
    assert_eq!(
        s3_diff,
        compare_s3_traces(&s3_ok, &s3_fail, S3RegressionThresholds::default())
    );

    // 5. boot_budget: record parity on failing/passing, push wrap, encode_into/decode_into/decode_recover_into.
    let bt_ok = sample_boot_trace(false);
    let bt_fail = sample_boot_trace(true);
    let tag_h = hash_kernel_tag("cranos-stream354");
    let mut bt_ring = BootHistoryRing::new();
    for i in 0..24usize {
        let tr = if i % 2 == 0 { &bt_ok } else { &bt_fail };
        let rec = *bt_ring.record(tag_h, tr, BootBudgetProfile::BareMetalDailyDriver);
        let ref_v = evaluate_boot_budget(tr, BootBudgetProfile::BareMetalDailyDriver);
        let expected = BootHistoryEntry::from_verdict(rec.boot_seq, tag_h, tr, &ref_v);
        assert_eq!(rec, expected);
    }
    assert_eq!(bt_ring.len(), 16);
    let mut bt_wire = Vec::new();
    bt_ring.encode_into(&mut bt_wire).unwrap();
    assert_eq!(bt_wire, bt_ring.encode().unwrap());
    let mut bt_reused = BootHistoryRing::new();
    bt_reused.decode_into(&bt_wire).unwrap();
    assert_eq!(bt_reused, bt_ring);
    let mut bt_bad = bt_wire.clone();
    bt_bad[25] ^= 0xFF;
    assert!(bt_reused.decode_into(&bt_bad).is_err());
    assert_eq!(
        bt_reused, bt_ring,
        "BootHistoryRing::decode_into must be atomic"
    );
    assert!(bt_reused.decode_recover_into(&bt_bad).is_some());
    assert!(bt_reused.is_empty());

    // 6. zygote: copy_from_entry, saved_into, continue_from_into, decode_event_into, invalid spawn guard.
    let entry = sample_entry();
    let mut caps = ZygoteHostCaps::default();
    caps.copy_from_entry(&entry);
    assert_eq!(caps, ZygoteHostCaps::from_entry(&entry));
    assert!(caps.matches_entry(&entry));

    let mut tbl = ZygoteGroupTable::new_with_caps(
        String::from("dev"),
        String::from("ubuntu"),
        1,
        caps.clone(),
    );
    tbl.mark_ready(CAP_WAYLAND | CAP_VENUS);
    assert!(
        tbl.enqueue_spawn(
            1,
            None,
            String::from("bad/prog"),
            String::from("Bad"),
            0,
            256,
            String::new(),
            String::new(),
            String::new()
        )
        .is_err()
    );
    let id1 = tbl
        .enqueue_spawn(
            1,
            None,
            String::from("editor"),
            String::from("Editor"),
            0,
            256,
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
    assert_eq!(id1, 1, "rejected spawn must not advance next_app_id");
    let _ = tbl.pop_command();
    assert!(tbl.apply_event(&ZygoteEvent::Spawned {
        app_id: id1,
        guest_pid: 42,
        spawn_us: 12_000,
    }));
    let mut saved_buf = SavedGroup::default();
    assert!(tbl.saved_into(&mut saved_buf));
    assert_eq!(Some(saved_buf.clone()), tbl.saved());

    let mut tbl_ref = ZygoteGroupTable::new(String::from("dev"), String::from("ubuntu"), 2);
    let mut tbl_opt = ZygoteGroupTable::new(String::from("dev"), String::from("ubuntu"), 2);
    tbl_ref.on_demand = true;
    tbl_opt.on_demand = true;
    for t in [&mut tbl_ref, &mut tbl_opt] {
        let a = t
            .enqueue_spawn(
                9,
                Some(3),
                String::from("editor"),
                String::from("NewEd"),
                0,
                256,
                String::new(),
                String::new(),
                String::new(),
            )
            .unwrap();
        let b = t
            .enqueue_spawn(
                9,
                Some(4),
                String::from("browser"),
                String::from("Browser"),
                0,
                512,
                String::new(),
                String::new(),
                String::from("/grants/1/index.html"),
            )
            .unwrap();
        t.enqueue_focus(a).unwrap();
        t.enqueue_kill(b).unwrap();
    }
    let shown_ref = tbl_ref.continue_from(&saved_buf, 9, true);
    let mut app_scratch: Vec<ZygoteAppRecord> = Vec::new();
    let shown_opt = tbl_opt.continue_from_into(&saved_buf, 9, true, &mut app_scratch);
    assert_eq!(shown_opt, shown_ref);
    assert_eq!(tbl_opt.apps(), tbl_ref.apps());
    while let Some(c1) = tbl_ref.pop_command() {
        assert_eq!(tbl_opt.pop_command(), Some(c1));
    }
    assert_eq!(tbl_opt.pop_command(), None);

    let mut err_frame = Vec::new();
    err_frame.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    err_frame.extend_from_slice(&EVT_ERROR.to_le_bytes());
    err_frame.extend_from_slice(&9u16.to_le_bytes());
    err_frame.extend_from_slice(&7u32.to_le_bytes());
    err_frame.extend_from_slice(&0u32.to_le_bytes());
    err_frame.extend_from_slice(&(-13i64 as u64).to_le_bytes());
    err_frame.extend_from_slice(b"perm deny");
    let mut ev_buf = ZygoteEvent::Error {
        app_id: 0,
        errno: 0,
        message: String::with_capacity(64),
    };
    decode_event_into(&err_frame, &mut ev_buf).unwrap();
    assert_eq!(ev_buf, decode_event(&err_frame).unwrap());

    // 7. vfs_bridge: service_path_ref/into & pack_readdir_page_into/refs_into parity.
    let tgt = HostVfsTarget::Ntfs {
        path: String::from("/ntfs2/steamwin/game"),
        is_root: false,
    };
    assert_eq!(tgt.service_path_ref(), Some(("ntfs2", "steamwin/game")));
    let mut vol_buf = String::from("dirty");
    let mut rel_buf = String::from("dirty");
    assert!(tgt.service_path_into(&mut vol_buf, &mut rel_buf));
    assert_eq!(Some((vol_buf.clone(), rel_buf.clone())), tgt.service_path());
    assert!(!HostVfsTarget::VirtualRoot.service_path_into(&mut vol_buf, &mut rel_buf));
    assert_eq!(vol_buf, "ntfs2");

    let owned_entries = vec![
        VfsDirEntry {
            name: String::from("alpha.txt"),
            is_dir: false,
            size: 123,
        },
        VfsDirEntry {
            name: String::from("bad/name"),
            is_dir: false,
            size: 1,
        },
        VfsDirEntry {
            name: String::from("WIFI.KEY"),
            is_dir: false,
            size: 50,
        },
        VfsDirEntry {
            name: String::from("  wifi.bak "),
            is_dir: false,
            size: 50,
        },
        VfsDirEntry {
            name: String::from("EFI\\cranos\\token"),
            is_dir: false,
            size: 32,
        },
        VfsDirEntry {
            name: String::from("windows_notes.txt"),
            is_dir: false,
            size: 99,
        },
        VfsDirEntry {
            name: String::from("subdir"),
            is_dir: true,
            size: 0,
        },
    ];
    let ref_entries: Vec<VfsDirEntryRef<'_>> = owned_entries
        .iter()
        .map(|e| VfsDirEntryRef {
            name: e.name.as_str(),
            is_dir: e.is_dir,
            size: e.size,
        })
        .collect();
    let (p_owned, c_owned) = pack_readdir_page(&owned_entries, 0, 4096);
    let mut p_into = Vec::new();
    let c_into = pack_readdir_page_into(&owned_entries, 0, 4096, &mut p_into);
    let mut p_refs = Vec::new();
    let c_refs = pack_readdir_page_refs_into(&ref_entries, 0, 4096, &mut p_refs);
    assert_eq!((p_into, c_into), (p_owned.clone(), c_owned));
    assert_eq!((p_refs.clone(), c_refs), (p_owned, c_owned));
    let mut unpacked = Vec::new();
    unpack_readdir_page_refs_into(&p_refs, &mut unpacked).unwrap();
    assert_eq!(unpacked.len(), 3);
    assert_eq!(unpacked[0].name, "alpha.txt");
    assert_eq!(unpacked[1].name, "windows_notes.txt");
    assert_eq!(unpacked[2].name, "subdir");

    // 8. venus_bridge: waiting_fence_count O(1) parity + zero-fmt MapBlob error message parity.
    let (mut vbridge, vgrants) = build_venus_ready_bridge(2);
    let g0 = vgrants[0];
    let mut sub_req = [0u8; 32];
    sub_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
    sub_req[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
    sub_req[8..16].copy_from_slice(&77u64.to_le_bytes());
    sub_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    vbridge.submit_guest_cmd(g0, 10, &sub_req, 64).unwrap();
    let _ = vbridge.drain_service_tx(65536);
    assert_eq!(vbridge.poll_waiting_fences_paced(1_000, 0).unwrap(), 1);
    let poll_tx = vbridge.drain_service_tx(65536);
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&poll_tx).unwrap();
    let poll_frame = dec.next_frame().unwrap().expect("poll frame");
    let mut fe = Vec::with_capacity(16);
    fe.extend_from_slice(&1u32.to_le_bytes());
    fe.extend_from_slice(&0u32.to_le_bytes());
    fe.extend_from_slice(&1u64.to_le_bytes());
    let retire_resp = reply_frame(
        Opcode::PollFences,
        WireStatus::Ok,
        g0.client_generation as u32,
        poll_frame.header.seq,
        fe,
    );
    vbridge.push_service_rx(&retire_resp).unwrap();
    assert!(!vbridge.has_waiting_fences());
    assert_eq!(vbridge.poll_waiting_fences_paced(2_000, 0).unwrap(), 0);

    // Exercise MapBlob malformed payload -> zero-fmt `Err("...")` message.
    let mut cblob = [0u8; 56];
    cblob[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
    cblob[16..20].copy_from_slice(&1u32.to_le_bytes());
    cblob[24..28].copy_from_slice(&5u32.to_le_bytes());
    cblob[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    cblob[40..48].copy_from_slice(&1u64.to_le_bytes());
    cblob[48..56].copy_from_slice(&PAGE_4K.to_le_bytes());
    vbridge.submit_guest_cmd(g0, 11, &cblob, 64).unwrap();
    let tx = vbridge.drain_service_tx(65536);
    dec.push_bytes(&tx).unwrap();
    let cf = dec.next_frame().unwrap().expect("create blob frame");
    let cresp = reply_frame(
        cf.header.opcode,
        WireStatus::Ok,
        cf.header.client_generation,
        cf.header.seq,
        1u32.to_le_bytes().to_vec(),
    );
    vbridge.push_service_rx(&cresp).unwrap();
    let mut mblob = [0u8; 40];
    mblob[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB.to_le_bytes());
    mblob[24..28].copy_from_slice(&5u32.to_le_bytes());
    mblob[32..40].copy_from_slice(&0u64.to_le_bytes());
    vbridge.submit_guest_cmd(g0, 12, &mblob, 64).unwrap();
    let tx = vbridge.drain_service_tx(65536);
    dec.push_bytes(&tx).unwrap();
    let mf = dec.next_frame().unwrap().expect("map blob frame");
    let mresp = reply_frame(
        mf.header.opcode,
        WireStatus::Ok,
        mf.header.client_generation,
        mf.header.seq,
        vec![0xFFu8; 3],
    );
    vbridge.push_service_rx(&mresp).unwrap();
    let last_err = vbridge
        .take_last_error()
        .expect("expected MapBlob decode error");
    assert!(last_err.contains("MapBlob res=5 expected_size=0x1000 decode=Err(\""));

    // 9. net_driver_sdk: zero-temp-GrantTable attach_driver + selftest passes cleanly.
    let selftest = run_kernel_selftest().expect("net_driver_sdk selftest must pass");
    assert_eq!(selftest.tx_packets, 128);
    assert_eq!(selftest.rx_packets, 128);
    assert_eq!(selftest.leaked_dma_bytes, 0);
    assert_eq!(selftest.active_grants_after, 0);
    assert_eq!(selftest.active_leases_after, 0);

    // 10. service_ipc: zero-alloc TLS HTTP dispatch + pre-reserved ref vec codecs parity.
    let mut broker_ref = ServiceBroker::new();
    let mut broker_opt = ServiceBroker::new();
    for b in [&mut broker_ref, &mut broker_opt] {
        b.grant(
            7,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.example.com")],
                max_request_bytes: 4096,
                max_response_bytes: 8192,
                allow_write_methods: true,
            },
        )
        .unwrap();
    }
    let req = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Post,
        host: String::from("API.EXAMPLE.COM"),
        port: 443,
        path: String::from("/v1/ping"),
        headers: vec![(String::from("x-req"), String::from("1"))],
        body: b"hello".to_vec(),
    };
    let req_wire = encode_request_frame(42, &req).unwrap();
    let mut req_wire2 = Vec::new();
    let (_, req_ref) = decode_request_ref(&req_wire).unwrap();
    encode_request_ref_vec_into(42, &req_ref, &mut req_wire2).unwrap();
    assert_eq!(req_wire2, req_wire);

    let mut legacy_prov = LegacyOnlyTlsProvider::new(1024);
    let mut reuse_prov = ReusableTlsProvider::new(1024);
    let resp_legacy = broker_ref
        .dispatch_frame_with(7, &req_wire, &mut legacy_prov)
        .unwrap();
    let mut resp_vec = Vec::new();
    broker_opt
        .dispatch_frame_vec_into_with(7, &req_wire, &mut reuse_prov, &mut resp_vec)
        .unwrap();
    assert_eq!(resp_vec, resp_legacy);
    let mut resp_slice = vec![0u8; 4096];
    let n = broker_opt
        .dispatch_frame_into_with(7, &req_wire, &mut reuse_prov, &mut resp_slice)
        .unwrap();
    assert_eq!(&resp_slice[..n], resp_legacy.as_slice());

    let (rid, kind, op, decoded_resp) = decode_response_ref(&resp_vec).unwrap();
    let mut resp_reencoded = Vec::new();
    encode_response_ref_vec_into(rid, kind, op, &decoded_resp, &mut resp_reencoded).unwrap();
    assert_eq!(resp_reencoded, resp_vec);
}

#[test]
fn stream354_adversarial_640_probes_fail_closed() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut probes = 0usize;

    // 1. perf_profiler_policy: 80 tamper & truncation probes on decode_into.
    let valid_perf = sample_policy_16().encode().unwrap();
    let mut perf_state = sample_policy_16();
    for i in 0..80usize {
        let mut bad = valid_perf.clone();
        if i < 20 {
            bad.truncate(i * 3);
        } else {
            let idx = (i * 19) % bad.len();
            bad[idx] ^= 0x5A;
        }
        assert!(perf_state.decode_into(&bad).is_err());
        assert_eq!(perf_state.generation, 7);
        probes += 1;
    }

    // 2. io_qos_scheduler: 64 invalid wire length / CRC / version probes.
    let valid_qos = IoQosPolicy::default().encode().unwrap();
    for i in 0..64usize {
        if i < 16 {
            let raw = vec![0u8; i * 3];
            assert!(IoQosPolicy::decode(&raw).is_err());
        } else {
            let mut raw = valid_qos.clone();
            let idx = (i * 7) % raw.len();
            raw[idx] ^= 0x3C;
            assert!(IoQosPolicy::decode(&raw).is_err());
        }
        probes += 1;
    }

    // 3. workspace_window_policy: 64 tamper / truncation probes on decode_into.
    let mut store = AppLayoutStore::new();
    store.remember(
        AppKeyHash::new(1).unwrap(),
        MonitorId(1),
        WorkspaceId::ONE,
        SnapZone::Floating,
        LogicalRect::new(0, 0, 800, 600),
    );
    let valid_wsp = store.encode().unwrap();
    for i in 0..64usize {
        let mut bad = valid_wsp.clone();
        if i < 16 {
            bad.truncate(i * 2);
        } else {
            let idx = (i * 11) % bad.len();
            bad[idx] ^= 0xA5;
        }
        assert!(store.decode_into(&bad).is_err());
        assert_eq!(store.len(), 1);
        probes += 1;
    }

    // 4. s3_device_policy: 64 tamper / truncation probes on S3HistoryRing::decode_into.
    let mut s3_ring = S3HistoryRing::new();
    s3_ring.record(
        &sample_s3_trace(false),
        S3TargetProfile::BareMetalTarget,
        Some(WakePolicy::safe_default()),
    );
    let valid_s3 = s3_ring.encode().unwrap();
    for i in 0..64usize {
        let mut bad = valid_s3.clone();
        if i < 16 {
            bad.truncate(i * 3);
        } else {
            let idx = (i * 13) % bad.len();
            bad[idx] ^= 0x77;
        }
        assert!(s3_ring.decode_into(&bad).is_err());
        assert_eq!(s3_ring.len(), 1);
        probes += 1;
    }

    // 5. boot_budget: 64 tamper / truncation probes on BootHistoryRing::decode_into.
    let mut bt_ring = BootHistoryRing::new();
    bt_ring.record(
        1,
        &sample_boot_trace(false),
        BootBudgetProfile::BareMetalDailyDriver,
    );
    let valid_bt = bt_ring.encode().unwrap();
    for i in 0..64usize {
        let mut bad = valid_bt.clone();
        if i < 16 {
            bad.truncate(i * 3);
        } else {
            let idx = (i * 17) % bad.len();
            bad[idx] ^= 0x99;
        }
        assert!(bt_ring.decode_into(&bad).is_err());
        assert_eq!(bt_ring.len(), 1);
        probes += 1;
    }

    // 6. zygote: 64 invalid event / spawn probes.
    let mut ztbl = ZygoteGroupTable::new(String::from("g"), String::from("img"), 1);
    ztbl.mark_ready(CAP_WAYLAND);
    let mut ev_out = ZygoteEvent::Exited {
        app_id: 0,
        exit_code: 0,
    };
    for i in 0..64usize {
        if i % 2 == 0 {
            let mut bad = vec![0u8; (i % 20) + 1];
            bad[0] = (i as u8).wrapping_add(1);
            assert!(decode_event_into(&bad, &mut ev_out).is_err());
        } else {
            let bad_prog = format!("bad/prog_{i}");
            assert!(
                ztbl.enqueue_spawn(
                    1,
                    None,
                    bad_prog,
                    String::from("L"),
                    0,
                    128,
                    String::new(),
                    String::new(),
                    String::new()
                )
                .is_err()
            );
        }
        probes += 1;
    }

    // 7. vfs_bridge: 64 secret / traversal / slash / NUL dirent filtering probes.
    let mut out = Vec::new();
    for i in 0..64usize {
        let bad_name = match i % 4 {
            0 => "dir/sub",
            1 => "a\0b",
            2 => "..",
            _ => "WIFI.KEY",
        };
        let entries = [VfsDirEntryRef {
            name: bad_name,
            is_dir: false,
            size: 10,
        }];
        let c = pack_readdir_page_refs_into(&entries, 0, 4096, &mut out);
        assert_eq!(c, 0);
        assert!(out.is_empty());
        probes += 1;
    }

    // 8. venus_bridge: 64 invalid client / malformed fence probes.
    let (mut vb, _) = build_venus_ready_bridge(1);
    for i in 0..64u64 {
        let bad = reply_frame(
            Opcode::FenceReady,
            WireStatus::Ok,
            999 + i as u32,
            0,
            vec![0xEEu8; 5],
        );
        assert!(vb.push_service_rx(&bad).is_ok());
        assert!(!vb.has_waiting_fences());
        probes += 1;
    }

    // 9. net_driver_sdk: 64 capability/BDF/IOMMU mismatch probes on attach_driver.
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x05, 0x01];
    let mut host = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, mac).unwrap();
    let active_tok =
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, DRIVER_DMA_IOVA_BASE, 64 * 1024)
            .unwrap();
    for i in 0..64u8 {
        let mut m = DriverManifest {
            name: String::from("bad-nic"),
            abi_version: DRIVER_ABI_VERSION,
            revision: 1,
            rollback_revision: None,
            source_sha256: Some([1; 32]),
            elf_sha256: [2; 32],
            device: DeviceMatch::Pci {
                vendor_id: 0x8086,
                device_id: 0x10C9,
            },
            capabilities: match i % 4 {
                0 => vec![
                    DriverCapability::PciMmio {
                        bus: 1,
                        dev: 4,
                        func: 0,
                        bar_index: 0,
                        max_bytes: 4096,
                        allow_write: true,
                    },
                    DriverCapability::PciDma {
                        bus: 1,
                        dev: 4,
                        func: 0,
                        max_dma_bytes: 64 * 1024,
                        iommu_required: true,
                    },
                    DriverCapability::PciIrq {
                        bus: 1,
                        dev: 4,
                        func: 0,
                    },
                ],
                1 => vec![
                    DriverCapability::PciMmio {
                        bus: 0,
                        dev: 4,
                        func: 0,
                        bar_index: 0,
                        max_bytes: 4096,
                        allow_write: true,
                    },
                    DriverCapability::PciDma {
                        bus: 0,
                        dev: 4,
                        func: 0,
                        max_dma_bytes: 64 * 1024,
                        iommu_required: true,
                    },
                ],
                2 => vec![
                    DriverCapability::PciMmio {
                        bus: 0,
                        dev: 4,
                        func: 0,
                        bar_index: 0,
                        max_bytes: 4096,
                        allow_write: true,
                    },
                    DriverCapability::PciDma {
                        bus: 0,
                        dev: 4,
                        func: 0,
                        max_dma_bytes: 128 * 1024,
                        iommu_required: true,
                    },
                    DriverCapability::PciIrq {
                        bus: 0,
                        dev: 4,
                        func: 0,
                    },
                ],
                _ => vec![
                    DriverCapability::PciDma {
                        bus: 0,
                        dev: 4,
                        func: 0,
                        max_dma_bytes: 64 * 1024,
                        iommu_required: true,
                    },
                    DriverCapability::PciIrq {
                        bus: 0,
                        dev: 4,
                        func: 0,
                    },
                ],
            },
            dma_budget_bytes: if i % 4 == 2 { 128 * 1024 } else { 64 * 1024 },
            launch_mode: DriverLaunchMode::Service,
        };
        if i % 8 == 7 {
            m.capabilities.clear();
        }
        assert!(host.attach_driver(1, &m, active_tok, 1_000).is_err());
        assert_eq!(host.telemetry().active_grants, 0);
        probes += 1;
    }

    // 10. service_ipc: 64 oversized / unauthorized / invalid TLS HTTP probes.
    let mut broker = ServiceBroker::new();
    broker
        .grant(
            9,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("allowed.test")],
                max_request_bytes: 128,
                max_response_bytes: 128,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let mut prov = ReusableTlsProvider::new(64);
    let mut resp_out = Vec::with_capacity(256);
    for i in 0..64usize {
        let req = match i % 4 {
            0 => ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("evil.test"),
                port: 443,
                path: String::from("/"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            1 => ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Post,
                host: String::from("allowed.test"),
                port: 443,
                path: String::from("/"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            2 => ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("allowed.test"),
                port: 443,
                path: String::from("/../secret"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            _ => ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("allowed.test"),
                port: 0,
                path: String::from("/ok"),
                headers: Vec::new(),
                body: Vec::new(),
            },
        };
        let wire = encode_request_frame(1 + i as u64, &req).unwrap();
        broker
            .dispatch_frame_vec_into_with(9, &wire, &mut prov, &mut resp_out)
            .unwrap();
        let (_, _, _, outcome) = decode_response_ref(&resp_out).unwrap();
        assert!(outcome.is_err());
        probes += 1;
    }

    let (_, _, _, empty_outcome) = decode_response_ref(&resp_out).unwrap();
    assert!(empty_outcome.is_err());

    assert!(probes >= 640, "expected >= 640 probes, got {probes}");
}

#[test]
fn stream354_zero_alloc_steady_state_all_10_modules() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_canary_hook_active();

    // 1. perf_profiler_policy
    let perf_policy = sample_policy_16();
    let perf_wire = perf_policy.encode().unwrap();
    let mut perf_dst = PerfProfilerPolicy::default();
    perf_dst.decode_into(&perf_wire).unwrap();
    let reg_sample = CandidatePerfSample {
        p99_us: 99_000,
        max_us: 100_000,
        rss_kib: 150_000,
        min_fps_x100: 5_900,
    };
    let mut perf_ring = PerfProfilerRing::new();
    for i in 0..16u64 {
        perf_ring.record_span(
            0,
            PerfSubsystem::DesktopCompositor,
            i + 1,
            10_000 + i * 500,
            400,
        );
    }
    let mut jank_out = JankAttribution::default();
    let (_, a1, r1, b1) = measure_allocs(|| {
        for _ in 0..200 {
            perf_dst.decode_into(&perf_wire).unwrap();
            let v = evaluate_ledger_ref(
                &perf_dst.ledger_rows,
                &[("layout_row_15_steady_60hz", reg_sample)],
            );
            black_box(v);
            perf_ring.attribute_jank_into(
                FrameWindow {
                    frame_id: 1,
                    start_us: 10_000,
                    end_us: 30_000,
                    budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
                },
                &mut jank_out,
            );
            black_box(jank_out.union_attributed_us);
        }
    });
    assert_eq!((a1, r1, b1), (0, 0, 0), "perf_profiler_policy allocated");

    // 2. io_qos_scheduler
    let mut sched = IoQosScheduler::new(IoQosPolicy::default()).unwrap();
    let mut batch: Vec<DispatchedIo> = Vec::with_capacity(64);
    let (_, a2, r2, b2) = measure_allocs(|| {
        for round in 0..50u64 {
            sched.reset();
            for i in 1..=32u64 {
                sched
                    .enqueue(IoRequest {
                        id: IoRequestId(round * 100 + i),
                        priority: IoPriorityClass::ALL[(i as usize) % 4],
                        op: IoOpKind::Read,
                        stream: StreamKey(1),
                        lba: i * 16,
                        blocks: 16,
                        enqueue_us: i * 10,
                    })
                    .unwrap();
            }
            let n = sched.dispatch_batch_into(500, 32, &mut batch);
            black_box(n);
            for d in &batch {
                sched.complete(d.request.id, 600).unwrap();
            }
        }
    });
    assert_eq!((a2, r2, b2), (0, 0, 0), "io_qos_scheduler allocated");

    // 3. workspace_window_policy
    let mut wsp_store = AppLayoutStore::new();
    for i in 0..48u64 {
        wsp_store.remember(
            AppKeyHash::new(10 + i * 7).unwrap(),
            MonitorId(1),
            WorkspaceId::ONE,
            SnapZone::Floating,
            LogicalRect::new(0, 0, 800, 600),
        );
    }
    let mut wsp_wire = Vec::with_capacity(2048);
    wsp_store.encode_into(&mut wsp_wire).unwrap();
    let mut wsp_dst = AppLayoutStore::new();
    wsp_dst.decode_into(&wsp_wire).unwrap();
    let mut wsp = WorkspaceWindowPolicy::new();
    wsp.add_or_reconnect_monitor(laptop_edp()).unwrap();
    for i in 0..16u64 {
        wsp.open_window(WindowSpec {
            window_id: WindowId(1 + i),
            app_key_hash: AppKeyHash::new(i + 1).unwrap(),
            monitor_id: Some(MonitorId(1)),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect::new(0, 32, 800, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    }
    let mut z_out = [ZOrderEntry {
        window_id: WindowId(0),
        monitor_id: MonitorId(0),
        workspace_id: WorkspaceId::ONE,
        layer: WindowLayer::NormalWindow,
        rect: LogicalRect::new(0, 0, 1, 1),
        focused: false,
        direct_scanout: false,
    }; 32];
    let (_, a3, r3, b3) = measure_allocs(|| {
        for _ in 0..200 {
            wsp_store.encode_into(&mut wsp_wire).unwrap();
            wsp_dst.decode_into(&wsp_wire).unwrap();
            let n = wsp.compute_z_order_into(MonitorId(1), &mut z_out).unwrap();
            black_box((n, wsp.summary().direct_scanout_monitors));
        }
    });
    assert_eq!((a3, r3, b3), (0, 0, 0), "workspace_window_policy allocated");

    // 4. s3_device_policy
    let wp = WakePolicy::safe_default();
    let s3_ok = sample_s3_trace(false);
    let s3_fail = sample_s3_trace(true);
    let mut s3_ring = S3HistoryRing::new();
    for _ in 0..16 {
        s3_ring.record(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
    }
    let mut s3_wire = Vec::with_capacity(2048);
    s3_ring.encode_into(&mut s3_wire).unwrap();
    let mut s3_dst = S3HistoryRing::new();
    s3_dst.decode_into(&s3_wire).unwrap();
    let mut s3_verdict = evaluate_s3_resume(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
    let mut s3_diff = compare_s3_traces(&s3_ok, &s3_fail, S3RegressionThresholds::default());
    let mut s3_sources = Vec::with_capacity(8);
    let (_, a4, r4, b4) = measure_allocs(|| {
        for _ in 0..200 {
            wp.enabled_sources_into(&mut s3_sources);
            s3_ring.record(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
            s3_ring.encode_into(&mut s3_wire).unwrap();
            s3_dst.decode_into(&s3_wire).unwrap();
            evaluate_s3_resume_into(
                &s3_fail,
                S3TargetProfile::BareMetalTarget,
                Some(wp),
                &mut s3_verdict,
            );
            compare_s3_traces_into(
                &s3_ok,
                &s3_fail,
                S3RegressionThresholds::default(),
                &mut s3_diff,
            );
            black_box((s3_verdict.passed, s3_diff.passed, s3_sources.len()));
        }
    });
    assert_eq!((a4, r4, b4), (0, 0, 0), "s3_device_policy allocated");

    // 5. boot_budget
    let bt_fail = sample_boot_trace(true);
    let mut bt_ring = BootHistoryRing::new();
    for _ in 0..16 {
        bt_ring.record(42, &bt_fail, BootBudgetProfile::BareMetalDailyDriver);
    }
    let mut bt_wire = Vec::with_capacity(2048);
    bt_ring.encode_into(&mut bt_wire).unwrap();
    let mut bt_dst = BootHistoryRing::new();
    bt_dst.decode_into(&bt_wire).unwrap();
    let (_, a5, r5, b5) = measure_allocs(|| {
        for _ in 0..200 {
            bt_ring.record(42, &bt_fail, BootBudgetProfile::BareMetalDailyDriver);
            bt_ring.encode_into(&mut bt_wire).unwrap();
            bt_dst.decode_into(&bt_wire).unwrap();
            black_box(bt_dst.len());
        }
    });
    assert_eq!((a5, r5, b5), (0, 0, 0), "boot_budget allocated");

    // 6. zygote
    let entry = sample_entry();
    let mut caps = ZygoteHostCaps::from_entry(&entry);
    let mut tbl = ZygoteGroupTable::new_with_caps(
        String::from("dev"),
        String::from("ubuntu"),
        1,
        caps.clone(),
    );
    tbl.mark_ready(CAP_WAYLAND);
    for i in 0..4u32 {
        let id = tbl
            .enqueue_spawn(
                1,
                None,
                format!("app{i}"),
                format!("App {i}"),
                0,
                256,
                String::new(),
                String::new(),
                String::new(),
            )
            .unwrap();
        let _ = tbl.pop_command();
        tbl.apply_event(&ZygoteEvent::Spawned {
            app_id: id,
            guest_pid: 100 + i,
            spawn_us: 1_000,
        });
    }
    let mut saved = SavedGroup::default();
    assert!(tbl.saved_into(&mut saved));
    let mut scratch: Vec<ZygoteAppRecord> = Vec::new();
    let _ = tbl.continue_from_into(&saved, 1, false, &mut scratch);
    let _ = tbl.continue_from_into(&saved, 1, false, &mut scratch);
    let mut ev_frame = Vec::new();
    ev_frame.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    ev_frame.extend_from_slice(&EVT_ERROR.to_le_bytes());
    ev_frame.extend_from_slice(&5u16.to_le_bytes());
    ev_frame.extend_from_slice(&1u32.to_le_bytes());
    ev_frame.extend_from_slice(&0u32.to_le_bytes());
    ev_frame.extend_from_slice(&(-1i64 as u64).to_le_bytes());
    ev_frame.extend_from_slice(b"fault");
    let mut ev_buf = ZygoteEvent::Error {
        app_id: 0,
        errno: 0,
        message: String::with_capacity(32),
    };
    let (_, a6, r6, b6) = measure_allocs(|| {
        for _ in 0..200 {
            caps.copy_from_entry(&entry);
            assert!(tbl.saved_into(&mut saved));
            let shown = tbl.continue_from_into(&saved, 1, false, &mut scratch);
            decode_event_into(&ev_frame, &mut ev_buf).unwrap();
            black_box((shown, caps.mounts.len()));
        }
    });
    assert_eq!((a6, r6, b6), (0, 0, 0), "zygote allocated");

    // 7. vfs_bridge
    let tgt = HostVfsTarget::Ntfs {
        path: String::from("/ntfs2/projects/cranos"),
        is_root: false,
    };
    let mut vol_out = String::with_capacity(32);
    let mut rel_out = String::with_capacity(64);
    let refs: Vec<VfsDirEntryRef<'_>> = (0..32)
        .map(|i| VfsDirEntryRef {
            name: if i % 2 == 0 {
                "file_entry.rs"
            } else {
                "module_dir"
            },
            is_dir: i % 2 == 1,
            size: 4096,
        })
        .collect();
    let mut pack_out = Vec::with_capacity(4096);
    pack_readdir_page_refs_into(&refs, 0, 4096, &mut pack_out);
    let (_, a7, r7, b7) = measure_allocs(|| {
        for _ in 0..200 {
            assert!(tgt.service_path_into(&mut vol_out, &mut rel_out));
            let cur = pack_readdir_page_refs_into(&refs, 0, 4096, &mut pack_out);
            black_box((cur, pack_out.len(), vol_out.len()));
        }
    });
    assert_eq!((a7, r7, b7), (0, 0, 0), "vfs_bridge allocated");

    // 8. venus_bridge
    let (mut vbridge, vgrants) = build_venus_ready_bridge(8);
    let mut tx_sink = [0u8; 4096];
    let (_, a8, r8, b8) = measure_allocs(|| {
        for i in 0..500u64 {
            let n = vbridge.poll_waiting_fences_paced(i * 1_000, 500).unwrap();
            let d = vbridge.drain_service_tx_into(&mut tx_sink);
            black_box((n, d, vgrants.len()));
        }
    });
    assert_eq!((a8, r8, b8), (0, 0, 0), "venus_bridge allocated");

    // 9. net_driver_sdk
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x06, 0x01];
    let target = NetPciTarget {
        vendor_id: 0x8086,
        device_id: 0x10C9,
        bus: 0,
        dev: 4,
        func: 0,
    };
    let manifest = build_net_driver_manifest("nic-zero", 1, target, 256 * 1024);
    let mut host = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, mac).unwrap();
    let tok =
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, DRIVER_DMA_IOVA_BASE, 256 * 1024)
            .unwrap();
    let bundle = host.attach_driver(1, &manifest, tok, 1_000).unwrap();
    let (rx_lease, tx_lease) = host
        .allocate_ring_leases(1, bundle.dma_handle, 16, DEFAULT_MTU)
        .unwrap();
    host.configure_link(
        1,
        bundle.mmio_handle,
        mac,
        DEFAULT_MTU,
        TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM,
        true,
    )
    .unwrap();
    let mut pkt = Vec::with_capacity(128);
    let mut poll_out = NapiPollOutcome::default();
    poll_out.rx_packets.reserve(16);
    for i in 0..2usize {
        build_test_ethernet_frame_into(mac, mac, 0x0800, &[i as u8; 46], &mut pkt).unwrap();
        host.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(i).unwrap(),
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        host.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx_lease.slot_iova(i).unwrap(),
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            10_000,
        )
        .unwrap();
        host.poll_napi_into(
            1,
            bundle.irq_handle,
            rx_lease.id(),
            tx_lease.id(),
            64,
            11_000,
            &mut poll_out,
        )
        .unwrap();
    }
    let (_, a9, r9, b9) = measure_allocs(|| {
        for i in 0..200usize {
            let slot = i % 16;
            build_test_ethernet_frame_into(mac, mac, 0x0800, &[i as u8; 46], &mut pkt).unwrap();
            host.post_rx_descriptor(
                1,
                bundle.dma_handle,
                rx_lease.id(),
                NetDescriptor {
                    buf_iova: rx_lease.slot_iova(slot).unwrap(),
                    len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                    offload_flags: 0,
                    status_flags: 0,
                },
            )
            .unwrap();
            host.submit_tx_descriptor(
                1,
                bundle.dma_handle,
                tx_lease.id(),
                NetDescriptor {
                    buf_iova: tx_lease.slot_iova(slot).unwrap(),
                    len: pkt.len() as u16,
                    offload_flags: 0,
                    status_flags: 0,
                },
                &pkt,
                20_000 + i as u64,
            )
            .unwrap();
            host.poll_napi_into(
                1,
                bundle.irq_handle,
                rx_lease.id(),
                tx_lease.id(),
                64,
                21_000 + i as u64,
                &mut poll_out,
            )
            .unwrap();
            black_box(poll_out.rx_packets.len());
        }
    });
    assert_eq!((a9, r9, b9), (0, 0, 0), "net_driver_sdk allocated");

    // 10. service_ipc: TLS HTTP zero-alloc steady state!
    let mut broker = ServiceBroker::new();
    broker
        .grant(
            7,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.example.com")],
                max_request_bytes: 4096,
                max_response_bytes: 8192,
                allow_write_methods: true,
            },
        )
        .unwrap();
    let req = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Post,
        host: String::from("api.example.com"),
        port: 443,
        path: String::from("/v1/items"),
        headers: vec![(String::from("accept"), String::from("application/json"))],
        body: b"payload".to_vec(),
    };
    let req_wire = encode_request_frame(1, &req).unwrap();
    let mut prov = ReusableTlsProvider::new(1024);
    let mut resp_vec = Vec::with_capacity(4096);
    let mut resp_slice = vec![0u8; 4096];
    broker
        .dispatch_frame_vec_into_with(7, &req_wire, &mut prov, &mut resp_vec)
        .unwrap();
    let (_, a10, r10, b10) = measure_allocs(|| {
        for _ in 0..200 {
            broker
                .dispatch_frame_vec_into_with(7, &req_wire, &mut prov, &mut resp_vec)
                .unwrap();
            let n = broker
                .dispatch_frame_into_with(7, &req_wire, &mut prov, &mut resp_slice)
                .unwrap();
            black_box((resp_vec.len(), n));
        }
    });
    assert_eq!((a10, r10, b10), (0, 0, 0), "service_ipc TLS HTTP allocated");
}

fn abab_bench<FA, FB>(
    name: &str,
    rounds: usize,
    mut run_a: FA,
    mut run_b: FB,
) -> (u128, u128, f64, usize, usize, usize)
where
    FA: FnMut() -> u64,
    FB: FnMut() -> u64,
{
    let mut a_ns = Vec::with_capacity(rounds);
    let mut b_ns = Vec::with_capacity(rounds);
    black_box(run_a());
    black_box(run_b());
    let (res_b, b_allocs, b_reallocs, b_bytes) = measure_allocs(&mut run_b);
    black_box(res_b);

    for r in 0..rounds {
        let (chk_a, chk_b) = if r % 2 == 0 {
            let t0 = Instant::now();
            let a = run_a();
            a_ns.push(t0.elapsed().as_nanos());
            let t1 = Instant::now();
            let b = run_b();
            b_ns.push(t1.elapsed().as_nanos());
            (a, b)
        } else {
            let t1 = Instant::now();
            let b = run_b();
            b_ns.push(t1.elapsed().as_nanos());
            let t0 = Instant::now();
            let a = run_a();
            a_ns.push(t0.elapsed().as_nanos());
            (a, b)
        };
        assert_eq!(chk_a, chk_b, "checksum mismatch on {name}");
    }
    a_ns.sort_unstable();
    b_ns.sort_unstable();
    let med_a = a_ns[rounds / 2].max(1);
    let med_b = b_ns[rounds / 2].max(1);
    let speedup = med_a as f64 / med_b as f64;
    println!(
        "| `{name}` | {:.2} us | {:.2} us | **{speedup:.2}x** | ({b_allocs}, {b_reallocs}, {b_bytes}) |",
        med_a as f64 / 1_000.0,
        med_b as f64 / 1_000.0
    );
    (med_a, med_b, speedup, b_allocs, b_reallocs, b_bytes)
}

#[test]
fn stream354_abab_benchmarks_all_10_modules() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_canary_hook_active();
    println!("\n| Benchmark | Baseline (A) | Optimized (B) | Speedup | Opt Allocs (a, r, B) |");
    println!("|---|---:|---:|---:|---:|");

    let mut results = Vec::new();

    // 1. perf_profiler_policy: decode + evaluate_ledger (16 rows)
    {
        let policy = sample_policy_16();
        let blob = policy.encode().unwrap();
        let reg = CandidatePerfSample {
            p99_us: 99_000,
            max_us: 100_000,
            rss_kib: 150_000,
            min_fps_x100: 5_900,
        };
        let mut dst = PerfProfilerPolicy::default();
        dst.decode_into(&blob).unwrap();
        let (_, _, sp, a, r, b) = abab_bench(
            "perf_profiler_decode_ledger_16",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    let p = PerfProfilerPolicy::decode(black_box(&blob)).unwrap();
                    let v = evaluate_ledger(&p.ledger_rows, &[("layout_row_15_steady_60hz", reg)]);
                    if let LedgerGateVerdict::Regressed { candidate, .. } = v {
                        acc = acc.wrapping_add(candidate);
                    }
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    dst.decode_into(black_box(&blob)).unwrap();
                    let v = evaluate_ledger_ref(
                        &dst.ledger_rows,
                        &[("layout_row_15_steady_60hz", reg)],
                    );
                    if let LedgerGateVerdictRef::Regressed { candidate, .. } = v {
                        acc = acc.wrapping_add(candidate);
                    }
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("perf_profiler_decode_ledger_16", sp));
    }

    // 2. io_qos_scheduler: reset + dispatch_batch_into vs new + dispatch_next
    {
        let pol = IoQosPolicy::default();
        let mut sched = IoQosScheduler::new(pol).unwrap();
        let mut batch = Vec::with_capacity(32);
        let (_, _, sp, a, r, b) = abab_bench(
            "io_qos_reset_dispatch_32",
            4,
            || {
                let mut acc = 0u64;
                for round in 0..120u64 {
                    let mut s = IoQosScheduler::new(pol).unwrap();
                    for i in 1..=32u64 {
                        s.enqueue(IoRequest {
                            id: IoRequestId(round * 100 + i),
                            priority: IoPriorityClass::ALL[(i as usize) % 4],
                            op: IoOpKind::Read,
                            stream: StreamKey(1),
                            lba: i * 16,
                            blocks: 16,
                            enqueue_us: i * 10,
                        })
                        .unwrap();
                    }
                    let mut out = Vec::new();
                    while let Some(d) = s.dispatch_next(500) {
                        out.push(d);
                    }
                    for d in &out {
                        let c = s.complete(d.request.id, 600).unwrap();
                        acc = acc.wrapping_add(c.total_latency_us);
                    }
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for round in 0..120u64 {
                    sched.reset();
                    for i in 1..=32u64 {
                        sched
                            .enqueue(IoRequest {
                                id: IoRequestId(round * 100 + i),
                                priority: IoPriorityClass::ALL[(i as usize) % 4],
                                op: IoOpKind::Read,
                                stream: StreamKey(1),
                                lba: i * 16,
                                blocks: 16,
                                enqueue_us: i * 10,
                            })
                            .unwrap();
                    }
                    sched.dispatch_batch_into(500, 32, &mut batch);
                    for d in &batch {
                        let c = sched.complete(d.request.id, 600).unwrap();
                        acc = acc.wrapping_add(c.total_latency_us);
                    }
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("io_qos_reset_dispatch_32", sp));
    }

    // 3. workspace_window_policy: 60 Hz status_json_into + compute_z_order_into + encode/decode_into
    {
        let mut store = AppLayoutStore::new();
        for i in 0..8u64 {
            store.remember(
                AppKeyHash::new(10 + i * 7).unwrap(),
                MonitorId(1),
                WorkspaceId::ONE,
                SnapZone::Floating,
                LogicalRect::new(0, 0, 800, 600),
            );
        }
        let wire = store.encode().unwrap();
        let mut dst_store = AppLayoutStore::new();
        dst_store.decode_into(&wire).unwrap();

        let mut wsp = WorkspaceWindowPolicy::new();
        wsp.add_or_reconnect_monitor(laptop_edp()).unwrap();
        for i in 0..16u64 {
            wsp.open_window(WindowSpec {
                window_id: WindowId(1 + i),
                app_key_hash: AppKeyHash::new(i + 1).unwrap(),
                monitor_id: Some(MonitorId(1)),
                workspace_id: Some(WorkspaceId::ONE),
                layer: WindowLayer::NormalWindow,
                snap_zone: SnapZone::Floating,
                floating_rect: LogicalRect::new(0, 32, 800, 600),
                min_size: (320, 240),
                max_size: None,
                opaque: true,
                focusable: true,
                use_remembered_layout: false,
            })
            .unwrap();
        }
        let mut z_out_a = [ZOrderEntry {
            window_id: WindowId(0),
            monitor_id: MonitorId(0),
            workspace_id: WorkspaceId::ONE,
            layer: WindowLayer::NormalWindow,
            rect: LogicalRect::new(0, 0, 1, 1),
            focused: false,
            direct_scanout: false,
        }; 32];
        let mut z_out_b = z_out_a;
        let mut wire_buf = Vec::with_capacity(512);
        let mut status_buf = String::with_capacity(1024);
        store.encode_into(&mut wire_buf).unwrap();
        wsp.status_json_into(1, None, &mut status_buf);
        let (_, _, sp, a, r, b) = abab_bench(
            "workspace_codec_zorder_status",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    let enc = store.encode().unwrap();
                    let s = AppLayoutStore::decode(black_box(&enc)).unwrap();
                    let js = wsp.status_json(1, None);
                    let n = wsp
                        .compute_z_order_into(MonitorId(1), &mut z_out_a)
                        .unwrap();
                    acc = acc.wrapping_add(s.len() as u64 + js.len() as u64 + n as u64);
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    store.encode_into(&mut wire_buf).unwrap();
                    dst_store.decode_into(black_box(&wire_buf)).unwrap();
                    wsp.status_json_into(1, None, &mut status_buf);
                    let n = wsp
                        .compute_z_order_into(MonitorId(1), &mut z_out_b)
                        .unwrap();
                    acc = acc
                        .wrapping_add(dst_store.len() as u64 + status_buf.len() as u64 + n as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("workspace_codec_zorder_status", sp));
    }

    // 4. s3_device_policy: evaluate_into + compare_into + decode_into vs allocating variants
    {
        let wp = WakePolicy::safe_default();
        let s3_ok = sample_s3_trace(false);
        let s3_fail = sample_s3_trace(true);
        let mut ring = S3HistoryRing::new();
        for _ in 0..16 {
            ring.record(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
        }
        let wire = ring.encode().unwrap();
        let mut dst_ring = S3HistoryRing::new();
        dst_ring.decode_into(&wire).unwrap();
        let mut v_buf = evaluate_s3_resume(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
        let mut d_buf = compare_s3_traces(&s3_ok, &s3_fail, S3RegressionThresholds::default());
        let (_, _, sp, a, r, b) = abab_bench(
            "s3_eval_compare_decode_fail",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..300 {
                    let v =
                        evaluate_s3_resume(&s3_fail, S3TargetProfile::BareMetalTarget, Some(wp));
                    let d = compare_s3_traces(&s3_ok, &s3_fail, S3RegressionThresholds::default());
                    let r = S3HistoryRing::decode(black_box(&wire)).unwrap();
                    acc = acc.wrapping_add(
                        v.violations.len() as u64 + d.violations.len() as u64 + r.len() as u64,
                    );
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..300 {
                    evaluate_s3_resume_into(
                        &s3_fail,
                        S3TargetProfile::BareMetalTarget,
                        Some(wp),
                        &mut v_buf,
                    );
                    compare_s3_traces_into(
                        &s3_ok,
                        &s3_fail,
                        S3RegressionThresholds::default(),
                        &mut d_buf,
                    );
                    dst_ring.decode_into(black_box(&wire)).unwrap();
                    acc = acc.wrapping_add(
                        v_buf.violations.len() as u64
                            + d_buf.violations.len() as u64
                            + dst_ring.len() as u64,
                    );
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("s3_eval_compare_decode_fail", sp));
    }

    // 5. boot_budget: BootHistoryRing::record (summary) + decode_into vs evaluate + decode
    {
        let bt_fail = sample_boot_trace(true);
        let mut ring_a = BootHistoryRing::new();
        let mut ring_b = BootHistoryRing::new();
        for _ in 0..16 {
            ring_a.record(99, &bt_fail, BootBudgetProfile::BareMetalDailyDriver);
            ring_b.record(99, &bt_fail, BootBudgetProfile::BareMetalDailyDriver);
        }
        let wire = ring_a.encode().unwrap();
        let mut dst = BootHistoryRing::new();
        dst.decode_into(&wire).unwrap();
        let (_, _, sp, a, r, b) = abab_bench(
            "boot_budget_record_decode_16",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..300 {
                    let v = evaluate_boot_budget(&bt_fail, BootBudgetProfile::BareMetalDailyDriver);
                    let seq = ring_a.next_boot_seq();
                    ring_a.push(BootHistoryEntry::from_verdict(seq, 99, &bt_fail, &v));
                    let dec = BootHistoryRing::decode(black_box(&wire)).unwrap();
                    acc = acc.wrapping_add(u64::from(v.passed) + dec.len() as u64);
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..300 {
                    let e = ring_b.record(99, &bt_fail, BootBudgetProfile::BareMetalDailyDriver);
                    let passed = e.passed;
                    dst.decode_into(black_box(&wire)).unwrap();
                    acc = acc.wrapping_add(u64::from(passed) + dst.len() as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("boot_budget_record_decode_16", sp));
    }

    // 6. zygote: copy_from_entry + saved_into + continue_from_into vs allocating variants
    {
        let entry = sample_entry();
        let mut caps = ZygoteHostCaps::from_entry(&entry);
        let mut tbl_a = ZygoteGroupTable::new_with_caps(
            String::from("dev"),
            String::from("ubuntu"),
            1,
            caps.clone(),
        );
        let mut tbl_b = tbl_a.clone();
        for tbl in [&mut tbl_a, &mut tbl_b] {
            tbl.mark_ready(CAP_WAYLAND);
            for i in 0..4u32 {
                let id = tbl
                    .enqueue_spawn(
                        1,
                        None,
                        format!("app{i}"),
                        format!("App {i}"),
                        0,
                        256,
                        String::new(),
                        String::new(),
                        String::new(),
                    )
                    .unwrap();
                let _ = tbl.pop_command();
                tbl.apply_event(&ZygoteEvent::Spawned {
                    app_id: id,
                    guest_pid: 100 + i,
                    spawn_us: 1_000,
                });
            }
        }
        let mut saved = SavedGroup::default();
        assert!(tbl_b.saved_into(&mut saved));
        let mut scratch: Vec<ZygoteAppRecord> = Vec::new();
        let _ = tbl_b.continue_from_into(&saved, 1, false, &mut scratch);
        let _ = tbl_b.continue_from_into(&saved, 1, false, &mut scratch);
        let (_, _, sp, a, r, b) = abab_bench(
            "zygote_caps_saved_continue_4",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    let c = ZygoteHostCaps::from_entry(&entry);
                    let s = tbl_a.saved().unwrap();
                    let _ = tbl_a.continue_from(&s, 1, false);
                    acc = acc.wrapping_add(c.mounts.len() as u64 + s.apps.len() as u64);
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    caps.copy_from_entry(&entry);
                    assert!(tbl_b.saved_into(&mut saved));
                    let _ = tbl_b.continue_from_into(&saved, 1, false, &mut scratch);
                    acc = acc.wrapping_add(caps.mounts.len() as u64 + saved.apps.len() as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("zygote_caps_saved_continue_4", sp));
    }

    // 7. vfs_bridge: service_path_into + pack_readdir_page_refs_into vs owned equivalents
    {
        let tgt = HostVfsTarget::Ntfs {
            path: String::from("/ntfs2/projects/cranos"),
            is_root: false,
        };
        let owned: Vec<VfsDirEntry> = (0..64)
            .map(|i| VfsDirEntry {
                name: format!("source_file_{i:02}.rs"),
                is_dir: i % 5 == 0,
                size: 4096 + i * 32,
            })
            .collect();
        let refs: Vec<VfsDirEntryRef<'_>> = owned
            .iter()
            .map(|e| VfsDirEntryRef {
                name: e.name.as_str(),
                is_dir: e.is_dir,
                size: e.size,
            })
            .collect();
        let mut vol_out = String::with_capacity(32);
        let mut rel_out = String::with_capacity(64);
        let mut pack_out = Vec::with_capacity(4096);
        pack_readdir_page_refs_into(&refs, 0, 4096, &mut pack_out);
        let (_, _, sp, a, r, b) = abab_bench(
            "vfs_readdir_pack_64_and_path",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..500 {
                    let (v, p) = tgt.service_path().unwrap();
                    let (buf, cur) = pack_readdir_page(&owned, 0, 4096);
                    acc = acc.wrapping_add(
                        v.len() as u64 + p.len() as u64 + buf.len() as u64 + u64::from(cur),
                    );
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..500 {
                    assert!(tgt.service_path_into(&mut vol_out, &mut rel_out));
                    let cur = pack_readdir_page_refs_into(&refs, 0, 4096, &mut pack_out);
                    acc = acc.wrapping_add(
                        vol_out.len() as u64
                            + rel_out.len() as u64
                            + pack_out.len() as u64
                            + u64::from(cur),
                    );
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("vfs_readdir_pack_64_and_path", sp));
    }

    // 8. venus_bridge: active fenced submit + O(1) poll_waiting_fences_paced + drain_service_tx_into
    {
        let (mut vb_a, ga) = build_venus_ready_bridge(8);
        let (mut vb_b, gb) = build_venus_ready_bridge(8);
        let mut sub_req_a = [0u8; 32];
        sub_req_a[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
        sub_req_a[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
        sub_req_a[16..20].copy_from_slice(&1u32.to_le_bytes());
        let mut sub_req_b = sub_req_a;
        let mut fence_seq_a = 1u64;
        let mut fence_seq_b = 1u64;
        let mut tx_sink = [0u8; 4096];
        let mut comp_sink = [0u8; 64];
        let make_poll_reply = |cgen: u32, seq: u64, svc_fid: u64, out: &mut [u8; 48]| -> usize {
            let hdr = FrameHeader {
                opcode: Opcode::PollFences,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 16,
                client_generation: cgen,
                seq,
            };
            let hbytes = hdr.encode();
            let hlen = hbytes.len();
            out[..hlen].copy_from_slice(&hbytes);
            out[hlen..hlen + 4].copy_from_slice(&1u32.to_le_bytes());
            out[hlen + 4..hlen + 8].copy_from_slice(&0u32.to_le_bytes());
            out[hlen + 8..hlen + 16].copy_from_slice(&svc_fid.to_le_bytes());
            hlen + 16
        };
        let mut reply_buf_a = [0u8; 48];
        let mut reply_buf_b = [0u8; 48];
        let (_, _, sp, a, r, b) = abab_bench(
            "venus_fence_submit_poll_retire",
            4,
            || {
                let mut acc = 0u64;
                for i in 0..400usize {
                    let g = ga[i % 8];
                    let fid = fence_seq_a;
                    fence_seq_a += 1;
                    sub_req_a[8..16].copy_from_slice(&fid.to_le_bytes());
                    vb_a.submit_guest_cmd(g, 1, &sub_req_a, 64).unwrap();
                    let d1 = vb_a.drain_service_tx(4096);
                    let n = vb_a.poll_waiting_fences_paced(fid * 1_000, 0).unwrap();
                    let d2 = vb_a.drain_service_tx(4096);
                    let poll_hdr = FrameHeader::decode(&d2).unwrap();
                    let rlen = make_poll_reply(
                        g.client_generation as u32,
                        poll_hdr.seq,
                        fid,
                        &mut reply_buf_a,
                    );
                    vb_a.push_service_rx(&reply_buf_a[..rlen]).unwrap();
                    let comp = vb_a.pop_guest_completion(g).unwrap();
                    acc = acc.wrapping_add(
                        d1.len() as u64 + d2.len() as u64 + n as u64 + comp.reply.len() as u64,
                    );
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for i in 0..400usize {
                    let g = gb[i % 8];
                    let fid = fence_seq_b;
                    fence_seq_b += 1;
                    sub_req_b[8..16].copy_from_slice(&fid.to_le_bytes());
                    vb_b.submit_guest_cmd(g, 1, &sub_req_b, 64).unwrap();
                    let d1 = vb_b.drain_service_tx_into(&mut tx_sink);
                    let n = vb_b.poll_waiting_fences_paced(fid * 1_000, 0).unwrap();
                    let d2 = vb_b.drain_service_tx_into(&mut tx_sink);
                    let poll_hdr = FrameHeader::decode(&tx_sink[..d2]).unwrap();
                    let rlen = make_poll_reply(
                        g.client_generation as u32,
                        poll_hdr.seq,
                        fid,
                        &mut reply_buf_b,
                    );
                    vb_b.push_service_rx(&reply_buf_b[..rlen]).unwrap();
                    let (_, clen, _) = vb_b.pop_guest_completion_into(g, &mut comp_sink).unwrap();
                    acc = acc.wrapping_add(d1 as u64 + d2 as u64 + n as u64 + clen as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("venus_fence_submit_poll_retire", sp));
    }

    // 9. net_driver_sdk: build_test_ethernet_frame_into + poll_napi_into vs allocating path
    {
        let mac = [0x02, 0x43, 0x52, 0x4E, 0x07, 0x01];
        let target = NetPciTarget {
            vendor_id: 0x8086,
            device_id: 0x10C9,
            bus: 0,
            dev: 4,
            func: 0,
        };
        let manifest = build_net_driver_manifest("nic-bench", 1, target, 256 * 1024);
        let setup_host = || {
            let mut h = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, mac).unwrap();
            let tok = IommuDomainToken::bind_active(
                DRIVER_PCI_DOMID,
                0,
                4,
                0,
                DRIVER_DMA_IOVA_BASE,
                256 * 1024,
            )
            .unwrap();
            let b = h.attach_driver(1, &manifest, tok, 1_000).unwrap();
            let (rx, tx) = h
                .allocate_ring_leases(1, b.dma_handle, 16, DEFAULT_MTU)
                .unwrap();
            h.configure_link(1, b.mmio_handle, mac, DEFAULT_MTU, 0, true)
                .unwrap();
            (h, b, rx, tx)
        };
        let (mut ha, ba, rxa, txa) = setup_host();
        let (mut hb, bb, rxb, txb) = setup_host();
        let mut pkt = Vec::with_capacity(MIN_ETH_FRAME_BYTES);
        let mut poll_out = NapiPollOutcome::default();
        poll_out.rx_packets.reserve(16);
        let (_, _, sp, a, r, b) = abab_bench(
            "net_sdk_loopback_frame_napi_64",
            4,
            || {
                let mut acc = 0u64;
                for i in 0..128usize {
                    let slot = i % 16;
                    let p = build_test_ethernet_frame(mac, mac, 0x0800, &[i as u8; 46]).unwrap();
                    ha.post_rx_descriptor(
                        1,
                        ba.dma_handle,
                        rxa.id(),
                        NetDescriptor {
                            buf_iova: rxa.slot_iova(slot).unwrap(),
                            len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                    )
                    .unwrap();
                    ha.submit_tx_descriptor(
                        1,
                        ba.dma_handle,
                        txa.id(),
                        NetDescriptor {
                            buf_iova: txa.slot_iova(slot).unwrap(),
                            len: p.len() as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                        &p,
                        10_000 + i as u64,
                    )
                    .unwrap();
                    let poll = ha
                        .poll_napi(1, ba.irq_handle, rxa.id(), txa.id(), 64, 11_000 + i as u64)
                        .unwrap();
                    acc = acc.wrapping_add(poll.rx_packets[0].bytes.len() as u64);
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for i in 0..128usize {
                    let slot = i % 16;
                    build_test_ethernet_frame_into(mac, mac, 0x0800, &[i as u8; 46], &mut pkt)
                        .unwrap();
                    hb.post_rx_descriptor(
                        1,
                        bb.dma_handle,
                        rxb.id(),
                        NetDescriptor {
                            buf_iova: rxb.slot_iova(slot).unwrap(),
                            len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                    )
                    .unwrap();
                    hb.submit_tx_descriptor(
                        1,
                        bb.dma_handle,
                        txb.id(),
                        NetDescriptor {
                            buf_iova: txb.slot_iova(slot).unwrap(),
                            len: pkt.len() as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                        &pkt,
                        10_000 + i as u64,
                    )
                    .unwrap();
                    hb.poll_napi_into(
                        1,
                        bb.irq_handle,
                        rxb.id(),
                        txb.id(),
                        64,
                        11_000 + i as u64,
                        &mut poll_out,
                    )
                    .unwrap();
                    acc = acc.wrapping_add(poll_out.rx_packets[0].bytes.len() as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("net_sdk_loopback_frame_napi_64", sp));
    }

    // 10. service_ipc: zero-alloc TLS HTTP dispatch_frame_vec_into_with vs legacy dispatch_frame_with
    {
        let mut broker_a = ServiceBroker::new();
        let mut broker_b = ServiceBroker::new();
        for b in [&mut broker_a, &mut broker_b] {
            b.grant(
                7,
                ServiceCapability::TlsHttp {
                    allowed_hosts: vec![String::from("api.example.com")],
                    max_request_bytes: 4096,
                    max_response_bytes: 8192,
                    allow_write_methods: true,
                },
            )
            .unwrap();
        }
        let req = ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Post,
            host: String::from("api.example.com"),
            port: 443,
            path: String::from("/v1/items"),
            headers: vec![(String::from("accept"), String::from("application/json"))],
            body: b"payload".to_vec(),
        };
        let req_wire = encode_request_frame(1, &req).unwrap();
        let mut legacy = LegacyOnlyTlsProvider::new(1024);
        let mut reusable = ReusableTlsProvider::new(1024);
        let mut resp_vec = Vec::with_capacity(4096);
        broker_b
            .dispatch_frame_vec_into_with(7, &req_wire, &mut reusable, &mut resp_vec)
            .unwrap();
        let (_, _, sp, a, r, b) = abab_bench(
            "service_ipc_tls_http_1k_into",
            4,
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    let resp = broker_a
                        .dispatch_frame_with(7, &req_wire, &mut legacy)
                        .unwrap();
                    acc = acc.wrapping_add(resp.len() as u64);
                }
                acc
            },
            || {
                let mut acc = 0u64;
                for _ in 0..400 {
                    broker_b
                        .dispatch_frame_vec_into_with(7, &req_wire, &mut reusable, &mut resp_vec)
                        .unwrap();
                    acc = acc.wrapping_add(resp_vec.len() as u64);
                }
                acc
            },
        );
        assert_eq!((a, r, b), (0, 0, 0));
        results.push(("service_ipc_tls_http_1k_into", sp));
    }

    #[cfg(not(debug_assertions))]
    for (name, sp) in &results {
        assert!(
            *sp > 1.0,
            "expected > 1.00x speedup on {name} in --release, got {sp:.2}x"
        );
    }
    let _ = results;
}
