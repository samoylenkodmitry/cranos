use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::focus_contract::WindowKind;
use cranos_runtime::input_device_policy::{
    CapsLockMode, DeviceId, DeviceLabel, DeviceStatus, FocusTargetId, InputBus, InputClass,
    InputDevice, InputPolicyConfig, InputPolicyEngine, KeyRepeatConfig, LayoutCode, LayoutScope,
    MAX_DEVICES, PointerEventStatus, PointerProfile, RawKeyEvent, RawPointerEvent,
    SavedDeviceProfile, TouchpadPolicy, hid_usage, pointer_button,
};
use cranos_runtime::io_qos_scheduler::{
    CongestionLevel, IO_QOS_POLICY_WIRE_LEN, IoOpKind, IoPriorityClass, IoQosError, IoQosPolicy,
    IoQosScheduler, IoRequest, IoRequestId, MAX_INFLIGHT_CMDS, READAHEAD_MAX_BYTES, StreamKey,
};
use cranos_runtime::perf_profiler_policy::{
    AbabPair, AbabVerdict, FrameWindow, JankAttribution, PerfProfilerPolicy, PerfProfilerRing,
    PerfSubsystem, SPAN_RING_CAPACITY, evaluate_abab,
};
use cranos_runtime::volume_health_policy::{
    EjectPhase, FsKind, HolderId, MAX_ACTIVE_LEASES, MAX_TRACKED_VOLUMES, MountAccess,
    MountCapabilities, MountRejection, MountRequest, PolicyCodecError, ShareMode, VolumeDescriptor,
    VolumeHealth, VolumeHealthRegistry, VolumeHealthSelftestReport, VolumePolicyRule,
    VolumePolicyTable, VolumeRole,
};
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AGENT_STREAM_MAGIC, AgentFrame, AgentStreamDecoder, CAP_FRAME_REQUEST,
    FIRST_PROOF_HOST_CAPS, FrameEncoding, GuestSessionState, LaunchOutcome, MSG_WIN_FRAME_V2,
    StreamError, decode_frame_to_rgba8, decode_frame_to_rgba8_into, encode_rle_bgra,
    encode_rle_bgra_into,
};
use cranos_runtime::win_lifecycle::WindowContinuityProof;
use cranos_runtime::window_protocol_v2::{MetaOpV2, WM_V2_VERSION, WindowMetaV2};

struct CountingAlloc;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());
static TRACK_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_ZEROED_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_alloc(counter: &AtomicUsize) {
    if TRACK_ENABLED.load(Ordering::Acquire)
        && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
    {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_CALLS);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_ZEROED_CALLS);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(&REALLOC_CALLS);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TRACK_THIS_THREAD.with(|c| c.set(false));
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_ZEROED_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|c| c.set(true));
    TRACK_ENABLED.store(true, Ordering::Release);
    f();
    TRACK_ENABLED.store(false, Ordering::Release);
    TRACK_THIS_THREAD.with(|c| c.set(false));
    (
        ALLOC_CALLS.load(Ordering::Acquire),
        ALLOC_ZEROED_CALLS.load(Ordering::Acquire),
        REALLOC_CALLS.load(Ordering::Acquire),
    )
}

fn build_input_bench_engine() -> InputPolicyEngine {
    let mut eng = InputPolicyEngine::new();
    for i in 1..=3u32 {
        eng.connect_device(InputDevice::new(
            DeviceId(i),
            InputBus::UsbHid,
            InputClass::Keyboard,
            DeviceLabel::new("kb"),
            0x1234,
            i as u16,
        ))
        .unwrap();
    }
    for i in 10..=13u32 {
        eng.connect_device(InputDevice::new(
            DeviceId(i),
            InputBus::UsbHid,
            InputClass::Mouse,
            DeviceLabel::new("mouse"),
            0x046D,
            0xC090 + i as u16,
        ))
        .unwrap();
    }
    eng.connect_device(InputDevice::new(
        DeviceId(20),
        InputBus::I2cHid,
        InputClass::Touchpad,
        DeviceLabel::new("touchpad"),
        0x06CB,
        0xCD64,
    ))
    .unwrap();
    for i in 30..=33u32 {
        eng.connect_device(InputDevice::new(
            DeviceId(i),
            InputBus::VrController,
            InputClass::VrPointer,
            DeviceLabel::new("vr"),
            0x2833,
            i as u16,
        ))
        .unwrap();
    }
    eng.set_pointer_profile(
        DeviceId(13),
        PointerProfile {
            sensitivity_pct: 125,
            scroll_scale_pct: 110,
            ..PointerProfile::default()
        },
    )
    .unwrap();
    eng.set_focus_into(FocusTargetId(42), &mut |_| {});
    eng
}

fn bench_inp_events_200k() -> u64 {
    let mut eng = build_input_bench_engine();
    let t0 = Instant::now();
    let mut acc = 0i64;
    for i in 0..200_000u64 {
        match i & 7 {
            0 => {
                let k = eng.process_key_event(RawKeyEvent {
                    device_id: DeviceId(3),
                    usage: 0x04 + ((i as u8) & 15),
                    pressed: (i & 8) == 0,
                    timestamp_ms: i,
                });
                acc = acc.wrapping_add(i64::from(k.logical_usage));
            }
            1 | 2 => {
                let tp = eng.process_pointer_event(RawPointerEvent {
                    device_id: DeviceId(20),
                    dx: 3,
                    dy: -2,
                    scroll_v: 0,
                    scroll_h: 0,
                    button: None,
                    finger_count: 1,
                    is_tap: false,
                    is_three_finger_swipe: false,
                    surface_pos_pct: Some((50, 50)),
                    timestamp_ms: i,
                });
                acc = acc.wrapping_add(i64::from(tp.dx));
            }
            _ => {
                let ms = eng.process_pointer_event(RawPointerEvent {
                    device_id: DeviceId(13),
                    dx: 5,
                    dy: -3,
                    scroll_v: (i & 1) as i32,
                    scroll_h: 0,
                    button: None,
                    finger_count: 0,
                    is_tap: false,
                    is_three_finger_swipe: false,
                    surface_pos_pct: None,
                    timestamp_ms: i,
                });
                acc = acc.wrapping_add(i64::from(ms.dx - ms.dy));
            }
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_inp_status_export_2k() -> u64 {
    let eng = build_input_bench_engine();
    let t0 = Instant::now();
    let mut bytes_total = 0usize;
    for _ in 0..2_000 {
        let json = eng.status_json();
        let cfg = eng.export_config();
        let enc = cfg.encode().unwrap();
        let dec = InputPolicyConfig::decode(&enc).unwrap();
        bytes_total = bytes_total.wrapping_add(json.len() + enc.len() + dec.layouts.len());
    }
    black_box(bytes_total);
    t0.elapsed().as_nanos() as u64
}

fn bench_ioq_sched_50k() -> u64 {
    let policy = IoQosPolicy {
        max_inflight_cmds: 256,
        reserved_snapshot_slots: 16,
        tier_inflight_caps: [256, 200, 180, 64],
        ..IoQosPolicy::default()
    };
    let mut sched = IoQosScheduler::new(policy).unwrap();
    let mut active_ids = Vec::with_capacity(160);
    for i in 1..=160u64 {
        sched
            .enqueue(IoRequest {
                id: IoRequestId(i),
                priority: IoPriorityClass::LlmModelStreaming,
                op: IoOpKind::Read,
                stream: StreamKey(i & 31),
                lba: i * 16,
                blocks: 16,
                enqueue_us: i,
            })
            .unwrap();
        let d = sched.dispatch_next(i + 10).unwrap();
        active_ids.push(d.request.id);
    }

    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..50_000u64 {
        let idx = (step as usize) % active_ids.len();
        let done_id = active_ids[idx];
        let c = sched.complete(done_id, 100_000 + step).unwrap();
        acc = acc.wrapping_add(c.total_latency_us);

        let stream = StreamKey(step & 31);
        let lba = (step / 32) * 16;
        let plan = sched.plan_readahead(stream, IoPriorityClass::LlmModelStreaming, lba, 16);
        acc = acc.wrapping_add(u64::from(plan.prefetch_bytes));

        let req_id = IoRequestId(1_000 + step);
        let tier = if (step & 15) == 0 {
            IoPriorityClass::CriticalBootSnapshot
        } else if (step & 3) == 0 {
            IoPriorityClass::InteractiveUiAndVr
        } else {
            IoPriorityClass::LlmModelStreaming
        };
        sched
            .enqueue(IoRequest {
                id: req_id,
                priority: tier,
                op: IoOpKind::Read,
                stream,
                lba,
                blocks: 16,
                enqueue_us: 100_000 + step,
            })
            .unwrap();
        let d = sched.dispatch_next(100_005 + step).unwrap();
        active_ids[idx] = d.request.id;

        if (step & 3) == 0 {
            let tel = sched.telemetry();
            acc = acc.wrapping_add(u64::from(tel.tier_latency[2].p99_us));
        }
        if (step & 31) == 0 {
            let enc = policy.encode().unwrap();
            let dec = IoQosPolicy::decode(&enc).unwrap();
            acc = acc.wrapping_add(u64::from(dec.max_inflight_cmds));
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_prf_ring_jank_stats_1k() -> u64 {
    let mut ring = PerfProfilerRing::new();
    for i in 0..512u64 {
        let sub = PerfSubsystem::ALL[(i as usize) % PerfSubsystem::ALL.len()];
        ring.record_span(
            (i % 8) as u16,
            sub,
            0x1000 + (i % 128),
            10_000 + (i % 64) * 500,
            150 + (i * 17) % 2_000,
        );
    }
    let window = FrameWindow {
        frame_id: 7,
        start_us: 10_000,
        end_us: 50_000,
        budget_us: 16_667,
    };
    let pairs: Vec<AbabPair> = (0..24)
        .map(|i| AbabPair {
            baseline_a: 10_000 + i * 50,
            candidate_b: 7_000 + i * 35,
        })
        .collect();
    let policy = PerfProfilerPolicy::default();

    let t0 = Instant::now();
    let mut acc = 0u64;
    let mut jank = JankAttribution::default();
    for _ in 0..1_000 {
        let all = ring.all_subsystem_stats();
        acc = acc.wrapping_add(all[0].p99_us + all[9].max_us);
        ring.attribute_jank_into(window, &mut jank);
        acc = acc.wrapping_add(jank.union_attributed_us ^ jank.dominant_site_hash);
        let verdict = evaluate_abab(&pairs, 30_000, 10_000);
        acc = acc.wrapping_add(match verdict {
            AbabVerdict::ConfirmedImprovement { pairs_used, .. } => pairs_used as u64,
            _ => 0,
        });
        let enc = policy.encode().unwrap();
        let dec = PerfProfilerPolicy::decode(&enc).unwrap();
        acc = acc.wrapping_add(dec.generation + enc.len() as u64);
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn build_volume_bench_state() -> (
    VolumeHealthRegistry,
    VolumePolicyTable,
    VolumeHealthSelftestReport,
) {
    let mut reg = VolumeHealthRegistry::new();
    let mut rules = Vec::with_capacity(32);
    for vid in 1..=32u32 {
        let share_mode = if vid % 3 == 0 {
            ShareMode::BrokeredMultiWriter
        } else {
            ShareMode::SingleWriterMultiReader
        };
        reg.register_volume(VolumeDescriptor {
            volume_id: vid,
            label: format!("Volume_{vid}"),
            fs_kind: FsKind::CranOsNative,
            role: VolumeRole::UserData,
            health: VolumeHealth::Clean,
            share_mode,
            error_threshold: 3,
            eject_phase: EjectPhase::Mounted,
            consecutive_errors: 0,
            dirty_flush_epoch: 1,
            write_protected: false,
        })
        .unwrap();
        rules.push(VolumePolicyRule {
            volume_id: vid,
            friendly_label: format!("Friendly_{vid}"),
            fs_kind: FsKind::CranOsNative,
            auto_mount: true,
            preferred_access: MountAccess::ReadWrite,
            share_mode,
            quarantine_error_threshold: 3,
        });
    }
    for i in 0..200u32 {
        let vid = (i % 20) + 1;
        let _ = reg.acquire_lease(MountRequest {
            volume_id: vid,
            holder: HolderId::Container(i + 1),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        });
    }
    let table = VolumePolicyTable {
        generation: 7,
        rules,
    };
    let report = cranos_runtime::volume_health_policy::run_selftest();
    (reg, table, report)
}

fn bench_vol_leases_codec_50k() -> u64 {
    let (mut reg, table, report) = build_volume_bench_state();
    let t0 = Instant::now();
    let mut acc = 0usize;
    for step in 0..50_000u32 {
        let vid = 21 + (step % 12);
        let holder = HolderId::Container(10_000 + (step % 32));
        let l1 = reg
            .acquire_lease(MountRequest {
                volume_id: vid,
                holder,
                access: MountAccess::ReadOnly,
                exclusive: false,
                capabilities: MountCapabilities::default(),
            })
            .unwrap();
        let (ro, rw) = reg.lease_counts(vid);
        acc = acc.wrapping_add(ro + rw);
        reg.release_lease(l1.lease_id, holder).unwrap();
    }
    for _ in 0..1_000 {
        let enc = table.encode().unwrap();
        let dec = VolumePolicyTable::decode(&enc).unwrap();
        let j = report.to_json();
        acc = acc.wrapping_add(enc.len() + dec.rules.len() + j.len());
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_wap_frame_rgba_2k() -> u64 {
    let w = 256u32;
    let h = 128u32;
    let px_count = (w * h) as usize;
    let mut bgra = Vec::with_capacity(px_count * 4);
    for idx in 0..px_count {
        let run_band = (idx / 12) as u8;
        bgra.extend_from_slice(&[
            run_band.wrapping_mul(17),
            run_band.wrapping_mul(31),
            run_band.wrapping_mul(53),
            0xFF,
        ]);
    }
    let mut dec = AgentStreamDecoder::new_client();
    let t0 = Instant::now();
    let mut acc = 0usize;
    for i in 0..2_000u64 {
        let encoding = if (i & 1) == 0 {
            FrameEncoding::RawBgra
        } else {
            FrameEncoding::RleBgra
        };
        let payload = if encoding == FrameEncoding::RawBgra {
            bgra.clone()
        } else {
            encode_rle_bgra(&bgra)
        };
        let frame = AgentFrame::WinFrame {
            local_win_id: 1,
            host_token: 0xDEAD_BEEF,
            commit_seq: i + 1,
            width: w,
            height: h,
            encoding,
            request: (i & 3) as u32,
            data: payload,
        };
        let wire = frame.encode();
        dec.push_bytes(&wire).unwrap();
        let popped = dec.pop_frame().unwrap().unwrap();
        if let AgentFrame::WinFrame {
            width,
            height,
            encoding,
            data,
            ..
        } = popped
        {
            let rgba = decode_frame_to_rgba8(width, height, encoding, &data).unwrap();
            acc = acc.wrapping_add(rgba[0] as usize + rgba.len());
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

#[test]
fn hotpath_benchmark_suite() {
    let inp_ev = bench_inp_events_200k();
    let inp_ser = bench_inp_status_export_2k();
    let ioq = bench_ioq_sched_50k();
    let prf = bench_prf_ring_jank_stats_1k();
    let vol = bench_vol_leases_codec_50k();
    let wap = bench_wap_frame_rgba_2k();
    eprintln!(
        "BENCH_RESULT inp_events_200k_ns={inp_ev} inp_ser_2k_ns={inp_ser} ioq_50k_ns={ioq} prf_1k_ns={prf} vol_50k_ns={vol} wap_2k_ns={wap}"
    );
}

#[test]
fn win_agent_proto_parity_zero_alloc_and_adversarial() {
    let proof = WindowContinuityProof {
        hwnd: 0x7788_9900,
        pid: 1337,
        process_create_time_100ns: 9_876_543,
        win_token_prop: 0xFEED_FACE,
    };
    let mut title = [0u8; 64];
    title[..6].copy_from_slice(b"Editor");
    let mut app_id = [0u8; 48];
    app_id[..10].copy_from_slice(b"editor.exe");
    let meta = WindowMetaV2 {
        version: WM_V2_VERSION,
        op: MetaOpV2::Map as u32,
        local_win_id: 9,
        parent_local_id: 0,
        launch_id: 3,
        kind: WindowKind::Normal as u32,
        modal_scope: 0,
        flags: 0,
        min_w: 100,
        min_h: 80,
        max_w: 1920,
        max_h: 1080,
        anchor_x: 10,
        anchor_y: 20,
        anchor_w: 800,
        anchor_h: 600,
        host_token: 0x4444,
        configure_serial: 2,
        title,
        app_id,
        reserved: [0u8; 8],
    };

    let all_frames = [
        AgentFrame::Hello {
            proto_ver: AGENT_PROTO_VERSION,
            caps: FIRST_PROOF_HOST_CAPS | CAP_FRAME_REQUEST,
            win_session_id: 2,
            user_sid_hash: 0xAA55,
            agent_boot_nonce: 0x1122,
            live_windows: vec![(1, proof), (2, proof)],
            completed_receipts: vec![10, 20, 30],
        },
        AgentFrame::HelloAck {
            agent_gen: 99,
            caps: FIRST_PROOF_HOST_CAPS,
        },
        AgentFrame::SessionState {
            state: GuestSessionState::DesktopReadyUnlocked,
            win_session_id: 2,
            user_sid_hash: 0xAA55,
        },
        AgentFrame::WinMeta { meta, proof },
        AgentFrame::WinMapped {
            local_win_id: 9,
            host_id: 500,
            host_token: 0x9001,
            min_commit_seq: 42,
        },
        AgentFrame::WinFrame {
            local_win_id: 9,
            host_token: 0x9001,
            commit_seq: 1,
            width: 3,
            height: 2,
            encoding: FrameEncoding::RawBgra,
            request: 0,
            data: [1u8, 2, 3, 4].repeat(6),
        },
        AgentFrame::WinFrame {
            local_win_id: 9,
            host_token: 0x9001,
            commit_seq: 2,
            width: 3,
            height: 2,
            encoding: FrameEncoding::RleBgra,
            request: 7,
            data: vec![5, 1, 2, 3, 4],
        },
        AgentFrame::WinEvent {
            kind: 4,
            a: 11,
            b: 22,
            local_win_id: 9,
            host_token: 0x9001,
            scale_milli: 1500,
            state_flags: 0x3,
        },
        AgentFrame::LaunchApp {
            req_id: 1,
            run_id: 2,
            exe_path: String::from("notepad.exe"),
            args: vec![String::from("/A"), String::from("note.txt")],
            working_dir: String::from("C:\\Users"),
        },
        AgentFrame::LaunchResult {
            req_id: 1,
            run_id: 2,
            outcome: LaunchOutcome::Started { pid: 888 },
        },
        AgentFrame::LaunchResult {
            req_id: 2,
            run_id: 3,
            outcome: LaunchOutcome::Adopted { existing_run_id: 2 },
        },
        AgentFrame::LaunchResult {
            req_id: 3,
            run_id: 4,
            outcome: LaunchOutcome::Failed {
                code: 5,
                message: String::from("access denied"),
            },
        },
        AgentFrame::RunExited {
            run_id: 2,
            exit_code: -1,
        },
        AgentFrame::Heartbeat { millis: 12345 },
        AgentFrame::HeartbeatAck { millis: 12345 },
        AgentFrame::Look { dark: true },
    ];

    let mut wire_buf = Vec::new();
    for frame in &all_frames {
        let one = frame.encode();
        assert_eq!(one.len(), frame.encoded_len());
        frame.encode_into(&mut wire_buf);
        assert_eq!(wire_buf, one);
        if matches!(frame, AgentFrame::Look { .. }) {
            assert_eq!(
                AgentFrame::decode(one[0] as u16, &one[8..]),
                Err(StreamError::UnknownMsgType(14))
            );
            continue;
        }
        let msg_type = u16::from_le_bytes([one[0], one[1]]);
        let decoded = AgentFrame::decode(msg_type, &one[8..]).unwrap();
        assert_eq!(&decoded, frame);
    }

    // Pixel parity on odd widths/heights and mixed RLE + RawBgra runs (batch + remainder).
    let w = 37u32;
    let h = 19u32;
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for p in 0..(w * h) {
        let group = p / 19;
        if group % 3 == 0 {
            bgra.extend_from_slice(&[0x11, 0x22, 0x33, 0x00]);
        } else {
            bgra.extend_from_slice(&[(p as u8), (p * 3) as u8, (p * 7) as u8, 0xAA]);
        }
    }
    let rle = encode_rle_bgra(&bgra);
    let mut rle_into = Vec::new();
    assert!(encode_rle_bgra_into(&bgra, &mut rle_into));
    assert_eq!(rle_into, rle);

    let rgba_raw = decode_frame_to_rgba8(w, h, FrameEncoding::RawBgra, &bgra).unwrap();
    let rgba_rle = decode_frame_to_rgba8(w, h, FrameEncoding::RleBgra, &rle).unwrap();
    assert_eq!(rgba_raw, rgba_rle);
    for (dst, src) in rgba_raw
        .as_chunks::<4>()
        .0
        .iter()
        .zip(bgra.as_chunks::<4>().0.iter())
    {
        assert_eq!(dst, &[src[2], src[1], src[0], 0xFF]);
    }

    // Adversarial malformed RLE & wire payloads fail closed without corrupting reusable out buffers.
    assert!(!encode_rle_bgra_into(&[1, 2, 3], &mut rle_into));
    assert!(rle_into.is_empty());
    let mut rgba_reuse = vec![0xAAu8; 64];
    assert_eq!(
        decode_frame_to_rgba8_into(w, h, FrameEncoding::RleBgra, &[0, 1, 2, 3], &mut rgba_reuse),
        None
    );
    assert_eq!(
        decode_frame_to_rgba8_into(w, h, FrameEncoding::RawBgra, &bgra[..12], &mut rgba_reuse),
        None
    );
    assert_eq!(
        decode_frame_to_rgba8(1_000_000, 1_000_000, FrameEncoding::RawBgra, &[]),
        None
    );
    assert_eq!(rgba_reuse.len(), 64);

    // Zero-allocation steady-state WinFrame encode/decode + pixel swizzle proof.
    let mut wire_scratch = Vec::with_capacity(bgra.len() + 64);
    let mut rgba_scratch = Vec::with_capacity(bgra.len());
    let mut rle_scratch = Vec::with_capacity(bgra.len());
    let mut stream_dec = AgentStreamDecoder::new_host();
    let mut reusable_frame = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0xABCD,
        commit_seq: 1,
        width: w,
        height: h,
        encoding: FrameEncoding::RawBgra,
        request: 1,
        data: vec![0; bgra.len()],
    };
    let template = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0xABCD,
        commit_seq: 1,
        width: w,
        height: h,
        encoding: FrameEncoding::RawBgra,
        request: 1,
        data: bgra.clone(),
    };
    // Warm up decoder buffer capacity once with magic + one frame.
    stream_dec.push_bytes(&AGENT_STREAM_MAGIC).unwrap();
    template.encode_into(&mut wire_scratch);
    stream_dec.push_bytes(&wire_scratch).unwrap();
    assert!(stream_dec.pop_frame_into(&mut reusable_frame).unwrap());

    let rle_frame = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0xABCD,
        commit_seq: 2,
        width: w,
        height: h,
        encoding: FrameEncoding::RleBgra,
        request: 2,
        data: rle.clone(),
    };
    rle_frame.encode_into(&mut wire_scratch);
    stream_dec.push_bytes(&wire_scratch).unwrap();
    assert!(stream_dec.pop_frame_into(&mut reusable_frame).unwrap());

    // Now prove 0 heap allocations over 500 full RawBgra + RleBgra streaming round-trips!
    let allocs = measure_allocs(|| {
        for iter in 0..500u64 {
            let enc_kind = if iter & 1 == 0 {
                FrameEncoding::RawBgra
            } else {
                FrameEncoding::RleBgra
            };
            let src = if enc_kind == FrameEncoding::RawBgra {
                template.encode_into(&mut wire_scratch);
                &wire_scratch
            } else {
                assert!(encode_rle_bgra_into(&bgra, &mut rle_scratch));
                // Build MSG_WIN_FRAME_V2 frame directly with reusable buffer.
                rle_frame.encode_into(&mut wire_scratch);
                &wire_scratch
            };
            stream_dec.push_bytes(src).unwrap();
            assert!(stream_dec.pop_frame_into(&mut reusable_frame).unwrap());
            if let AgentFrame::WinFrame {
                width,
                height,
                encoding,
                data,
                request,
                ..
            } = &reusable_frame
            {
                assert_ne!(*request, 0);
                assert_eq!(
                    MSG_WIN_FRAME_V2,
                    u16::from_le_bytes([wire_scratch[0], wire_scratch[1]])
                );
                decode_frame_to_rgba8_into(*width, *height, *encoding, data, &mut rgba_scratch)
                    .unwrap();
            } else {
                panic!("expected WinFrame");
            }
        }
    });
    assert_eq!(allocs, (0, 0, 0));
}

#[test]
fn io_qos_hash_churn_latency_exactness_and_zero_alloc() {
    let policy = IoQosPolicy {
        max_inflight_cmds: MAX_INFLIGHT_CMDS,
        reserved_snapshot_slots: 16,
        tier_inflight_caps: [256, 240, 180, 64],
        ..IoQosPolicy::default()
    };
    let mut sched = IoQosScheduler::new(policy).unwrap();

    // Adversarial Knuth backward-shift hash-table collision & latency ring parity check across 5,000 completions.
    let mut expected_window = Vec::new();
    let mut active = Vec::new();
    let mut id_counter = 1u64;
    for i in 0..220u64 {
        let id = IoRequestId(id_counter << 32 | (i * 256 + 1)); // heavy low-bit collisions!
        id_counter += 1;
        sched
            .enqueue(IoRequest {
                id,
                priority: IoPriorityClass::InteractiveUiAndVr,
                op: IoOpKind::Read,
                stream: StreamKey(i & 63),
                lba: i * 8,
                blocks: 8,
                enqueue_us: i * 10,
            })
            .unwrap();
        let d = sched.dispatch_next(i * 10 + 1).unwrap();
        active.push(d.request);
    }

    for step in 0..4_000u64 {
        let pos = ((step * 7) as usize) % active.len();
        let req = active[pos];
        let complete_us = req.enqueue_us + 50 + ((step * 97) % 1_200);
        let lat = (complete_us - req.enqueue_us) as u32;
        sched.complete(req.id, complete_us).unwrap();
        expected_window.push(lat);
        if expected_window.len() > 128 {
            expected_window.remove(0);
        }

        let new_id = IoRequestId((id_counter << 32) | ((step & 63) * 256 + 1));
        id_counter += 1;
        sched
            .enqueue(IoRequest {
                id: new_id,
                priority: IoPriorityClass::InteractiveUiAndVr,
                op: IoOpKind::Read,
                stream: StreamKey(step & 63),
                lba: step * 8,
                blocks: 8,
                enqueue_us: 100_000 + step,
            })
            .unwrap();
        let d = sched.dispatch_next(100_001 + step).unwrap();
        active[pos] = d.request;
    }

    // Verify exact nearest-rank percentile match against independent sort!
    let mut sorted = expected_window.clone();
    sorted.sort_unstable();
    let n = sorted.len();
    let tel = sched.telemetry();
    assert_eq!(tel.tier_latency[1].p50_us, sorted[((n - 1) * 50) / 100]);
    assert_eq!(tel.tier_latency[1].p95_us, sorted[((n - 1) * 95) / 100]);
    assert_eq!(tel.tier_latency[1].p99_us, sorted[((n - 1) * 99) / 100]);

    // Check IoQosPolicy zero-alloc codec parity & invalid policy guards.
    let enc_ref = policy.encode().unwrap();
    let mut enc_buf = Vec::with_capacity(IO_QOS_POLICY_WIRE_LEN);
    policy.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, enc_ref);
    assert_eq!(
        policy.crc32().unwrap(),
        u32::from_le_bytes(enc_ref[56..60].try_into().unwrap())
    );

    assert!(matches!(
        IoQosScheduler::new(IoQosPolicy {
            max_inflight_cmds: 2,
            ..policy
        }),
        Err(IoQosError::InvalidPolicy(_))
    ));
    assert!(IoQosPolicy::decode(&enc_ref[..10]).is_err());

    // Zero-alloc steady-state loop over 5,000 full QoS ops + ReadAhead across >32 stream churn.
    let mut active_arr: [IoRequestId; 160] = core::array::from_fn(|i| active[i].id);
    let allocs = measure_allocs(|| {
        for step in 0..5_000u64 {
            let slot = (step as usize) % active_arr.len();
            let done = active_arr[slot];
            let c = sched.complete(done, 500_000 + step).unwrap();
            black_box(c.total_latency_us);

            let stream = StreamKey(step % 48); // forces stream bucket eviction + insert churn!
            let plan =
                sched.plan_readahead(stream, IoPriorityClass::LlmModelStreaming, step * 8, 8);
            black_box(plan.prefetch_bytes);

            let new_id = IoRequestId(1_000_000 + step);
            sched
                .enqueue(IoRequest {
                    id: new_id,
                    priority: IoPriorityClass::InteractiveUiAndVr,
                    op: IoOpKind::Read,
                    stream,
                    lba: step * 8,
                    blocks: 8,
                    enqueue_us: 500_000 + step,
                })
                .unwrap();
            let d = sched.dispatch_next(500_002 + step).unwrap();
            active_arr[slot] = d.request.id;

            let _ = sched.congestion_level();
            let t = sched.telemetry();
            black_box(t.tier_latency[1].p99_us);
            policy.encode_into(&mut enc_buf).unwrap();
            black_box(policy.crc32().unwrap());
        }
    });
    assert_eq!(allocs, (0, 0, 0));
    let _ = READAHEAD_MAX_BYTES;
    let _ = CongestionLevel::Clear;
}

#[test]
fn perf_profiler_tie_breaks_abab_and_zero_alloc() {
    // 1. Verify tie-break on smallest site_hash when two hashes have identical overlap.
    let mut ring = PerfProfilerRing::new();
    ring.record_span(0, PerfSubsystem::AudioMix, 0x9999, 1_000, 4_000);
    ring.record_span(1, PerfSubsystem::AudioMix, 0x2222, 1_000, 4_000);
    ring.record_span(2, PerfSubsystem::GpuBridgeVenus, 0x8888, 2_000, 2_000);
    ring.record_span(3, PerfSubsystem::GpuBridgeVenus, 0x8888, 4_500, 2_000);

    let mut jank = JankAttribution::default();
    ring.attribute_jank_into(
        FrameWindow {
            frame_id: 1,
            start_us: 0,
            end_us: 10_000,
            budget_us: 5_000,
        },
        &mut jank,
    );
    assert_eq!(jank.dominant_site_hash, 0x2222);
    assert_eq!(jank.dominant_site_overlap_us, 4_000);
    assert_eq!(jank.dominant_subsystem, Some(PerfSubsystem::AudioMix));

    // 2. Verify all_subsystem_stats matches individual subsystem_stats across wrapped 512-entry ring.
    for i in 0..700u64 {
        let sub = PerfSubsystem::ALL[(i as usize * 3) % PerfSubsystem::ALL.len()];
        ring.record_span(
            (i % 16) as u16,
            sub,
            0x100 + (i % 64),
            i * 100,
            50 + (i * 19) % 900,
        );
    }
    let all = ring.all_subsystem_stats();
    for sub in PerfSubsystem::ALL {
        assert_eq!(all[sub.index()], ring.subsystem_stats(sub));
    }

    // Verify ordered_spans_into & latest_spans_into parity against allocating wrappers.
    let mut ordered_into = Vec::with_capacity(SPAN_RING_CAPACITY);
    ring.ordered_spans_into(&mut ordered_into);
    assert_eq!(ordered_into, ring.ordered_spans());
    let mut latest_into = Vec::with_capacity(64);
    ring.latest_spans_into(64, &mut latest_into);
    assert_eq!(latest_into, ring.latest_spans(64));

    // Verify evaluate_abab on >32 pairs fallback matches stack threshold boundary.
    let pairs_40: Vec<AbabPair> = (0..40)
        .map(|i| AbabPair {
            baseline_a: 10_000 + i * 10,
            candidate_b: 8_000 + i * 8,
        })
        .collect();
    assert!(matches!(
        evaluate_abab(&pairs_40, 30_000, 10_000),
        AbabVerdict::ConfirmedImprovement { pairs_used: 40, .. }
    ));

    // Policy encode_into + crc32 parity.
    let policy = PerfProfilerPolicy::default();
    let enc_ref = policy.encode().unwrap();
    let mut enc_buf = Vec::with_capacity(policy.encoded_len());
    policy.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, enc_ref);
    assert_eq!(
        policy.crc32().unwrap(),
        u32::from_le_bytes(enc_ref[enc_ref.len() - 4..].try_into().unwrap())
    );

    let pairs_16 = &pairs_40[..16];
    let allocs = measure_allocs(|| {
        for i in 0..1_000u64 {
            ring.record_span(
                0,
                PerfSubsystem::DesktopCompositor,
                0x5000 + (i % 32),
                i * 100,
                300 + (i % 50),
            );
            let _ = ring.all_subsystem_stats();
            ring.attribute_jank_into(
                FrameWindow {
                    frame_id: i,
                    start_us: i * 100,
                    end_us: i * 100 + 2_000,
                    budget_us: 1_000,
                },
                &mut jank,
            );
            ring.ordered_spans_into(&mut ordered_into);
            ring.latest_spans_into(64, &mut latest_into);
            let _ = evaluate_abab(pairs_16, 30_000, 10_000);
            policy.encode_into(&mut enc_buf).unwrap();
            black_box(policy.crc32().unwrap());
        }
    });
    assert_eq!(allocs, (0, 0, 0));
}

#[test]
fn volume_health_256_lease_churn_codec_and_zero_alloc() {
    let (mut reg, table, report) = build_volume_bench_state();
    assert_eq!(reg.volumes().len(), MAX_TRACKED_VOLUMES);

    // Fill up to exact MAX_ACTIVE_LEASES (256), then reject 257th fail-closed!
    let mut extra = Vec::new();
    let existing = reg.active_leases().len();
    for i in existing..MAX_ACTIVE_LEASES {
        let vid = ((i % 10) + 21) as u32;
        let l = reg
            .acquire_lease(MountRequest {
                volume_id: vid,
                holder: HolderId::NativeApp(i as u32),
                access: MountAccess::ReadOnly,
                exclusive: false,
                capabilities: MountCapabilities::default(),
            })
            .unwrap();
        extra.push(l);
    }
    assert_eq!(reg.active_leases().len(), MAX_ACTIVE_LEASES);
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 21,
            holder: HolderId::Kernel,
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::LeaseCapacityExceeded)
    );

    // Release every other lease in shuffled order verifying Knuth backward-shift integrity + counts.
    for l in extra.iter().step_by(2) {
        assert_eq!(
            reg.release_lease(l.lease_id, HolderId::Container(999)),
            Err(MountRejection::UnauthorizedPrivilege)
        );
        reg.release_lease(l.lease_id, l.holder).unwrap();
    }
    for l in extra.iter().skip(1).step_by(2) {
        reg.release_lease(l.lease_id, l.holder).unwrap();
    }
    assert_eq!(
        reg.release_lease(999_999, HolderId::Kernel),
        Err(MountRejection::UnknownLease)
    );

    // Check surprise removal clears all active leases for target volume and leaves others intact.
    let before_total = reg.active_leases().len();
    let (v1_ro, v1_rw) = reg.lease_counts(1);
    assert_eq!(v1_ro + v1_rw, 10);
    let rep = reg
        .handle_surprise_removal(1, HolderId::Kernel, false)
        .unwrap();
    assert_eq!(rep.revoked_ro_leases, 10);
    assert_eq!(reg.lease_counts(1), (0, 0));
    assert_eq!(reg.active_leases().len(), before_total - 10);

    // Codec & JSON parity.
    let enc_ref = table.encode().unwrap();
    let mut enc_buf = Vec::with_capacity(table.encoded_len());
    table.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, enc_ref);
    assert_eq!(
        table.crc32().unwrap(),
        u32::from_le_bytes(enc_ref[enc_ref.len() - 4..].try_into().unwrap())
    );
    let json_ref = report.to_json();
    let mut json_buf = String::with_capacity(json_ref.len() + 64);
    report.write_json_into(&mut json_buf);
    assert_eq!(json_buf, json_ref);

    // Corrupt rule UTF-8 / truncated payload probes.
    assert_eq!(
        VolumePolicyTable::decode(&enc_ref[..8]),
        Err(PolicyCodecError::Truncated)
    );
    let mut bad_crc = enc_ref.clone();
    bad_crc[10] ^= 0x1;
    assert_eq!(
        VolumePolicyTable::decode(&bad_crc),
        Err(PolicyCodecError::CorruptCrc)
    );

    // Zero-alloc steady-state lease acquire/release/count/I/O-success + codec + JSON proof.
    let allocs = measure_allocs(|| {
        for step in 0..5_000u32 {
            let vid = 21 + (step % 12);
            let holder = HolderId::Container(50_000 + (step % 16));
            let l = reg
                .acquire_lease(MountRequest {
                    volume_id: vid,
                    holder,
                    access: MountAccess::ReadOnly,
                    exclusive: false,
                    capabilities: MountCapabilities::default(),
                })
                .unwrap();
            let _ = reg.lease_counts(vid);
            reg.record_io_success(vid).unwrap();
            reg.release_lease(l.lease_id, holder).unwrap();
            if step % 10 == 0 {
                table.encode_into(&mut enc_buf).unwrap();
                black_box(table.crc32().unwrap());
                report.write_json_into(&mut json_buf);
            }
        }
    });
    assert_eq!(allocs, (0, 0, 0));
}

#[test]
fn input_device_mask_parity_and_zero_alloc_serialization() {
    let mut eng = build_input_bench_engine();
    eng.keymap_mut()
        .set_layouts(&[LayoutCode::US, LayoutCode::RU, LayoutCode::DE])
        .unwrap();
    eng.keymap_mut().layout_scope = LayoutScope::PerWindow;
    eng.keymap_mut().caps_lock_mode = CapsLockMode::Control;
    eng.keymap_mut().swap_alt_super = true;

    // 1. Verify export_config_bytes_into == export_config().encode(), export_config_into == export_config(),
    //    InputPolicyConfig::crc32 == wire trailer, and status_json_into == status_json().
    let cfg_ref = eng.export_config();
    let cfg_bytes_ref = cfg_ref.encode().unwrap();
    let mut cfg_into = InputPolicyConfig {
        layouts: Vec::with_capacity(8),
        device_profiles: Vec::with_capacity(MAX_DEVICES),
        ..InputPolicyConfig::default()
    };
    eng.export_config_into(&mut cfg_into);
    assert_eq!(cfg_into, cfg_ref);

    let mut bytes_into = Vec::with_capacity(cfg_ref.encoded_len() + 32);
    eng.export_config_bytes_into(&mut bytes_into).unwrap();
    assert_eq!(bytes_into, cfg_bytes_ref);
    assert_eq!(
        cfg_ref.crc32().unwrap(),
        u32::from_le_bytes(cfg_bytes_ref[cfg_bytes_ref.len() - 4..].try_into().unwrap())
    );

    let json_ref = eng.status_json();
    let mut json_into = String::with_capacity(json_ref.len() + 128);
    eng.status_json_into(&mut json_into);
    assert_eq!(json_into, json_ref);

    // 2. Verify CapsLock-as-Ctrl shortcut modifier still allows touchpad DWT bypass, and disable re-enables touchpad.
    eng.process_key_event(RawKeyEvent {
        device_id: DeviceId(1),
        usage: 0x04, // 'A' triggers DWT
        pressed: true,
        timestamp_ms: 10_000,
    });
    let sup = eng.process_pointer_event(RawPointerEvent {
        device_id: DeviceId(20),
        dx: 4,
        dy: 4,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 10_050,
    });
    assert_eq!(sup.status, PointerEventStatus::SuppressedDwt);

    // Hold CapsLock (remapped to LEFT_CTRL) -> bypasses DWT!
    eng.process_key_event(RawKeyEvent {
        device_id: DeviceId(1),
        usage: hid_usage::CAPS_LOCK,
        pressed: true,
        timestamp_ms: 10_060,
    });
    assert!(eng.any_shortcut_modifier_held());
    let pass = eng.process_pointer_event(RawPointerEvent {
        device_id: DeviceId(20),
        dx: 4,
        dy: 4,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 10_070,
    });
    assert_eq!(pass.status, PointerEventStatus::Forwarded);

    // Release CapsLock & switch mouse enablement -> touchpad auto-disable tracks active_mouse_mask cleanly.
    eng.process_key_event(RawKeyEvent {
        device_id: DeviceId(1),
        usage: hid_usage::CAPS_LOCK,
        pressed: false,
        timestamp_ms: 10_080,
    });
    eng.process_key_event(RawKeyEvent {
        device_id: DeviceId(1),
        usage: 0x04,
        pressed: false,
        timestamp_ms: 10_090,
    });
    eng.set_auto_disable_touchpad_on_mouse_into(true, &mut |_| {});
    assert_eq!(
        eng.device(DeviceId(20)).unwrap().status,
        DeviceStatus::AutoDisabled
    );
    for mid in 10..=13u32 {
        eng.set_device_enabled_into(DeviceId(mid), false, &mut |_| {})
            .unwrap();
    }
    assert_eq!(
        eng.device(DeviceId(20)).unwrap().status,
        DeviceStatus::Active
    );
    eng.set_device_enabled_into(DeviceId(13), true, &mut |_| {})
        .unwrap();
    assert_eq!(
        eng.device(DeviceId(20)).unwrap().status,
        DeviceStatus::AutoDisabled
    );
    eng.set_auto_disable_touchpad_on_mouse_into(false, &mut |_| {});

    // 3. Zero-allocation steady-state events + PerWindow + export_config_bytes_into + status_json_into!
    eng.set_touchpad_policy(TouchpadPolicy::default());
    let _ = SavedDeviceProfile {
        id: DeviceId(1),
        bus: InputBus::UsbHid,
        class: InputClass::Keyboard,
        vendor_id: 1,
        product_id: 1,
        profile: PointerProfile::default(),
    };
    let _ = KeyRepeatConfig::default();

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let target = FocusTargetId((i % 8) + 1);
            let _ = eng.set_focus_into(target, &mut |_| {});
            let _ = eng.keymap_mut().next_layout(target);
            let _ = eng.process_key_event(RawKeyEvent {
                device_id: DeviceId(3),
                usage: 0x04 + (i % 16) as u8,
                pressed: true,
                timestamp_ms: 20_000 + i * 5,
            });
            let _ = eng.process_pointer_event(RawPointerEvent {
                device_id: DeviceId(13),
                dx: 4,
                dy: -2,
                scroll_v: 1,
                scroll_h: 0,
                button: Some((pointer_button::PRIMARY, true)),
                finger_count: 0,
                is_tap: false,
                is_three_finger_swipe: false,
                surface_pos_pct: None,
                timestamp_ms: 20_001 + i * 5,
            });
            let _ = eng.process_pointer_event(RawPointerEvent {
                device_id: DeviceId(20),
                dx: 2,
                dy: 2,
                scroll_v: 0,
                scroll_h: 0,
                button: None,
                finger_count: 1,
                is_tap: false,
                is_three_finger_swipe: false,
                surface_pos_pct: Some((50, 50)),
                timestamp_ms: 20_002 + i * 5,
            });
            let _ = eng.process_pointer_event(RawPointerEvent {
                device_id: DeviceId(13),
                dx: 0,
                dy: 0,
                scroll_v: 0,
                scroll_h: 0,
                button: Some((pointer_button::PRIMARY, false)),
                finger_count: 0,
                is_tap: false,
                is_three_finger_swipe: false,
                surface_pos_pct: None,
                timestamp_ms: 20_003 + i * 5,
            });
            let _ = eng.process_key_event(RawKeyEvent {
                device_id: DeviceId(3),
                usage: 0x04 + (i % 16) as u8,
                pressed: false,
                timestamp_ms: 20_004 + i * 5,
            });
            if i % 10 == 0 {
                eng.status_json_into(&mut json_into);
                eng.export_config_into(&mut cfg_into);
                eng.export_config_bytes_into(&mut bytes_into).unwrap();
                black_box(cfg_into.crc32().unwrap());
            }
        }
    });
    assert_eq!(allocs, (0, 0, 0));
}

#[test]
fn zero_alloc_apis_benchmark_suite() {
    let eng = build_input_bench_engine();
    let mut json_buf = String::with_capacity(2048);
    let mut cfg_bytes = Vec::with_capacity(512);
    eng.status_json_into(&mut json_buf);
    eng.export_config_bytes_into(&mut cfg_bytes).unwrap();
    let t0 = Instant::now();
    let mut sum = 0usize;
    for _ in 0..2_000 {
        eng.status_json_into(&mut json_buf);
        eng.export_config_bytes_into(&mut cfg_bytes).unwrap();
        let dec = InputPolicyConfig::decode(&cfg_bytes).unwrap();
        sum = sum.wrapping_add(json_buf.len() + cfg_bytes.len() + dec.layouts.len());
    }
    let inp_into_ns = t0.elapsed().as_nanos() as u64;

    let w = 256u32;
    let h = 128u32;
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for idx in 0..(w * h) {
        let b = (idx / 12) as u8;
        bgra.extend_from_slice(&[
            b.wrapping_mul(17),
            b.wrapping_mul(31),
            b.wrapping_mul(53),
            0xFF,
        ]);
    }
    let raw_tpl = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0xDEAD_BEEF,
        commit_seq: 1,
        width: w,
        height: h,
        encoding: FrameEncoding::RawBgra,
        request: 1,
        data: bgra.clone(),
    };
    let rle_tpl = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 0xDEAD_BEEF,
        commit_seq: 2,
        width: w,
        height: h,
        encoding: FrameEncoding::RleBgra,
        request: 2,
        data: encode_rle_bgra(&bgra),
    };
    let mut wire = Vec::with_capacity(bgra.len() + 64);
    let mut rgba_out = Vec::with_capacity(bgra.len());
    let mut rle_out = Vec::with_capacity(bgra.len());
    let mut dec = AgentStreamDecoder::new_client();
    let mut pop_dst = AgentFrame::WinFrame {
        local_win_id: 1,
        host_token: 1,
        commit_seq: 1,
        width: w,
        height: h,
        encoding: FrameEncoding::RawBgra,
        request: 1,
        data: vec![0; bgra.len()],
    };
    let t1 = Instant::now();
    for i in 0..2_000u64 {
        if i & 1 == 0 {
            raw_tpl.encode_into(&mut wire);
        } else {
            assert!(encode_rle_bgra_into(&bgra, &mut rle_out));
            rle_tpl.encode_into(&mut wire);
        }
        dec.push_bytes(&wire).unwrap();
        assert!(dec.pop_frame_into(&mut pop_dst).unwrap());
        if let AgentFrame::WinFrame {
            width,
            height,
            encoding,
            data,
            ..
        } = &pop_dst
        {
            decode_frame_to_rgba8_into(*width, *height, *encoding, data, &mut rgba_out).unwrap();
            sum = sum.wrapping_add(rgba_out[0] as usize + rgba_out.len());
        }
    }
    let wap_into_ns = t1.elapsed().as_nanos() as u64;
    black_box(sum);
    eprintln!(
        "BENCH_ZERO_ALLOC_INTO inp_ser_into_2k_ns={inp_into_ns} wap_into_2k_ns={wap_into_ns}"
    );
}
