use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::capture_pipeline::{
    AudioCaptureMix, CaptureEnvironment, CapturePipeline, CaptureRect, CaptureSavePolicy,
    CaptureSource, EncodedMediaChunk, MediaChunkKind, PipelineState, RecordingChunkOutcome,
    RecordingChunkStatus, RecordingStartConfig, RedactionMask, ScreenshotRequest, VideoCodec,
    VisibleSurfaceDescriptor, collect_redaction_masks, collect_redaction_masks_into, decode_ledger,
    encode_ledger_snapshot, encode_ledger_snapshot_into,
};
use cranos_runtime::flight_recorder::{
    BootHistoryLedger, BootOutcome, FLIGHT_RING_CAPACITY, FlightEvent, FlightEventKind,
    FlightRecorder, FlightSnapshot, FlightStoreIo, SafeModePolicy, commit_two_bank,
    commit_two_bank_into, restore_two_bank,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn capture_pipeline_hot_path_zero_allocs_and_ledger_parity() {
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy.clone()).unwrap();

    let clean_surfaces: [VisibleSurfaceDescriptor; 1] = [VisibleSurfaceDescriptor {
        surface_id: 10,
        bounds: CaptureRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        protected_content: false,
        lock_screen_active: false,
        on_vr_eye: true,
        display_id: Some(0),
    }];
    let protected_surfaces: [VisibleSurfaceDescriptor; 2] = [
        VisibleSurfaceDescriptor {
            surface_id: 21,
            bounds: CaptureRect {
                x: 100,
                y: 80,
                width: 400,
                height: 300,
            },
            protected_content: true,
            lock_screen_active: false,
            on_vr_eye: true,
            display_id: Some(0),
        },
        VisibleSurfaceDescriptor {
            surface_id: 22,
            bounds: CaptureRect {
                x: 600,
                y: 400,
                width: 300,
                height: 200,
            },
            protected_content: false,
            lock_screen_active: true,
            on_vr_eye: true,
            display_id: Some(0),
        },
    ];
    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &protected_surfaces,
    };

    // Seed ledger with mixed screenshots (normal + comma/space-containing custom path not possible,
    // plus percent-encodable VR/desktop entries) and validate bit-identical ledger encoding.
    for i in 0..32u64 {
        let _ = pipe
            .capture_screenshot(
                ScreenshotRequest {
                    source: CaptureSource::DesktopDisplay {
                        display_id: 0,
                        crop: Some(CaptureRect {
                            x: 0,
                            y: 0,
                            width: 640,
                            height: 360,
                        }),
                    },
                    unix_secs: 1_766_620_800 + i,
                    now_ms: 1_000 + i,
                    free_bytes_remaining: 512 * 1024 * 1024,
                    payload_bytes: b"PNG_FRAME",
                    redaction_applied: true,
                },
                &env,
            )
            .unwrap();
    }

    let direct = pipe.encode_ledger();
    let decoded = decode_ledger(&direct).unwrap();
    assert_eq!(decoded.receipts.len(), 32);
    assert_eq!(encode_ledger_snapshot(&decoded), direct);

    let mut body_scratch = String::new();
    let mut out_scratch = String::new();
    pipe.encode_ledger_into(&mut body_scratch, &mut out_scratch);
    assert_eq!(out_scratch, direct);

    let mut snap_body = String::new();
    let mut snap_out = String::new();
    encode_ledger_snapshot_into(&decoded, &mut snap_body, &mut snap_out);
    assert_eq!(snap_out, direct);

    let ledger_allocs = measure_allocs(|| {
        for _ in 0..100 {
            pipe.encode_ledger_into(&mut body_scratch, &mut out_scratch);
        }
    });
    assert_eq!(ledger_allocs, 0);
    assert_eq!(out_scratch, direct);

    // 1. 10,000 video/audio chunks on existing `push_encoded_chunk` with clean surfaces -> 0 allocs!
    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: None,
                },
                codec: VideoCodec::H264,
                fps: 120,
                bitrate_kbps: 20_000,
                audio_mix: AudioCaptureMix::SystemAndMicrophone,
                started_ms: 10_000,
                unix_secs: 1_766_621_000,
            },
            &env,
            512 * 1024 * 1024,
        )
        .unwrap();

    let allocs_clean = measure_allocs(|| {
        for i in 0..10_000u64 {
            let kind = if i % 4 == 0 {
                MediaChunkKind::AudioPacket { track_index: 1 }
            } else {
                MediaChunkKind::VideoFrame
            };
            let res = pipe
                .push_encoded_chunk(
                    EncodedMediaChunk {
                        session_id: sid,
                        kind,
                        timestamp_ms: 10_001 + i,
                        payload: b"PKT_BYTES",
                        redaction_applied: false,
                    },
                    512 * 1024 * 1024,
                    &clean_surfaces,
                )
                .unwrap();
            assert!(matches!(res, RecordingChunkOutcome::Recorded { .. }));
        }
    });
    assert_eq!(
        allocs_clean, 0,
        "push_encoded_chunk without overlapping redactions must do 0 allocations"
    );
    assert!(matches!(pipe.state(), PipelineState::Recording(_)));

    // 2. 10,000 video chunks with MULTIPLE overlapping protected/lock-screen surfaces using
    //    `push_encoded_chunk_into` + `collect_redaction_masks_into` -> 0 allocs!
    let mut masks_scratch: Vec<RedactionMask> = Vec::with_capacity(4);
    let expected_masks = collect_redaction_masks(
        CaptureSource::DesktopDisplay {
            display_id: 0,
            crop: None,
        },
        CaptureRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        &protected_surfaces,
    );
    assert_eq!(expected_masks.len(), 2);

    let allocs_protected = measure_allocs(|| {
        for i in 0..10_000u64 {
            let res = pipe
                .push_encoded_chunk_into(
                    EncodedMediaChunk {
                        session_id: sid,
                        kind: MediaChunkKind::VideoFrame,
                        timestamp_ms: 30_000 + i,
                        payload: b"VID_PROTECTED",
                        redaction_applied: true,
                    },
                    512 * 1024 * 1024,
                    &protected_surfaces,
                    &mut masks_scratch,
                )
                .unwrap();
            assert!(matches!(res, RecordingChunkStatus::Recorded(_)));
            collect_redaction_masks_into(
                CaptureSource::DesktopDisplay {
                    display_id: 0,
                    crop: None,
                },
                CaptureRect {
                    x: 0,
                    y: 0,
                    width: 1920,
                    height: 1080,
                },
                &protected_surfaces,
                &mut masks_scratch,
            );
        }
    });
    assert_eq!(
        allocs_protected, 0,
        "push_encoded_chunk_into with protected surfaces must do 0 allocations"
    );
    assert_eq!(masks_scratch, expected_masks);
    let receipt = pipe.finish_recording(sid, 50_000, b"MOOV").unwrap();
    assert_eq!(receipt.redacted_regions, 20_002);
}

struct MemIo {
    banks: core::cell::RefCell<[Option<Vec<u8>>; 2]>,
}

impl MemIo {
    const fn new() -> Self {
        Self {
            banks: core::cell::RefCell::new([None, None]),
        }
    }
}

impl FlightStoreIo for MemIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let idx = usize::from(path.ends_with("CRANFLT1.DAT"));
        Ok(self.banks.borrow()[idx].clone())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let idx = usize::from(path.ends_with("CRANFLT1.DAT"));
        self.banks.borrow_mut()[idx] = Some(data.to_vec());
        Ok(())
    }
}

#[test]
fn flight_recorder_hot_path_zero_allocs_and_snapshot_parity() {
    let policy = SafeModePolicy::default();
    let mut ledger = BootHistoryLedger::new();
    let mut rec = FlightRecorder::new(1);

    // Populate multi-boot history and wrap ring several times cleanly.
    for boot in 0..4u64 {
        let _ = ledger.begin_boot(1_000 + boot * 10, &[], policy).unwrap();
        ledger.record_boot_termination(BootOutcome::CleanShutdown, 50_000, "boot_tag_ok");
    }
    let _ = ledger.begin_boot(2_000, &[], policy).unwrap();
    ledger.record_boot_termination(BootOutcome::CleanShutdown, 100_000, "gpu_stable_v1");

    for i in 0..500u64 {
        rec.record(
            i * 10,
            (i % 4) as u16,
            FlightEventKind::BootMilestone,
            (i as u32) & 0xFFFF,
            i,
            i ^ 0x55,
        );
    }

    // Verify chronological parity for every `latest_events_into` count including boundaries & overflow.
    let all = rec.ordered_events();
    assert_eq!(all.len(), FLIGHT_RING_CAPACITY);
    let mut reused_events = Vec::with_capacity(FLIGHT_RING_CAPACITY);
    rec.ordered_events_into(&mut reused_events);
    assert_eq!(reused_events, all);

    for k in [0usize, 1, 7, 64, 255, 256, 300] {
        let expected = rec.latest_events(k);
        rec.latest_events_into(k, &mut reused_events);
        assert_eq!(
            reused_events, expected,
            "latest_events_into mismatch at k={k}"
        );
    }

    // Snapshot capture_into + encode_into parity against capture + encode.
    let mut snap_reuse = FlightSnapshot::capture(1, policy, &ledger, &rec);
    let mut encoded_reuse = Vec::with_capacity(16 * 1024);

    // Measure 10,000 zero-allocation steady-state record/latest/ordered/capture/encode cycles.
    let mut latest_scratch: Vec<FlightEvent> = Vec::with_capacity(32);
    let mut ordered_scratch: Vec<FlightEvent> = Vec::with_capacity(FLIGHT_RING_CAPACITY);
    let allocs = measure_allocs(|| {
        for i in 0..10_000u64 {
            rec.record(
                100_000 + i,
                (i % 8) as u16,
                FlightEventKind::DesktopPauseSpike,
                (i & 0xFF) as u32,
                i,
                !i,
            );
            rec.latest_events_into(16, &mut latest_scratch);
            if i % 50 == 0 || i == 9_999 {
                rec.ordered_events_into(&mut ordered_scratch);
                snap_reuse.capture_into(i + 2, policy, &ledger, &rec);
                snap_reuse.encode_into(&mut encoded_reuse).unwrap();
            }
        }
    });
    assert_eq!(
        allocs, 0,
        "flight recorder steady-state record/latest/ordered/capture_into/encode_into must do 0 allocations"
    );

    let snap_direct = FlightSnapshot::capture(snap_reuse.generation, policy, &ledger, &rec);
    assert_eq!(snap_reuse, snap_direct);
    assert_eq!(encoded_reuse, snap_direct.encode().unwrap());
    assert_eq!(FlightSnapshot::decode(&encoded_reuse).unwrap(), snap_direct);

    // Verify commit_two_bank_into + restore_two_bank parity against commit_two_bank.
    let io_a = MemIo::new();
    let io_b = MemIo::new();
    let (b1_a, g1_a) = commit_two_bank(&io_a, &snap_direct, None).unwrap();
    let mut commit_scratch = Vec::with_capacity(16 * 1024);
    let (b1_b, g1_b) = commit_two_bank_into(&io_b, &snap_reuse, None, &mut commit_scratch).unwrap();
    assert_eq!((b1_a, g1_a), (b1_b, g1_b));
    assert_eq!(
        restore_two_bank(&io_a).snapshot,
        restore_two_bank(&io_b).snapshot
    );
}
