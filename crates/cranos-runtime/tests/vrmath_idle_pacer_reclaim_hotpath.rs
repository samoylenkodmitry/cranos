use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::frame_pacer::{
    DragMotionCoalescer, GlassLodConfig, GlassLodController, PresentLatencyRing,
    TELEMETRY_WINDOW_FRAMES, run_selftest as run_frame_pacer_selftest,
};
use cranos_runtime::gpu_startup_policy::{
    GpuHostCapabilities, GpuModePreference, GpuStartupDecision, GpuStartupInputs, GpuStartupMode,
    MIN_SHARED_GPU_RAM_BYTES, ModelLoadGpuAction, ModelLoadGpuInputs, SharedServiceState,
    evaluate_gpu_startup, evaluate_model_load_gpu, select_gpu_startup_mode,
};
use cranos_runtime::model_arena_reclaim::{
    AsyncReclaimTiming, CARD_VA_ALIGN, CARD_VA_BASE, CARD_VA_LIMIT, CARD_WINDOW_VA_BASE,
    CardLeavePoll, ModelArenaReclaimCoordinator, ModelArenaReclaimState, SharedVaKind,
    SharedVaPartitionTracker, UnloadTimingBreakdown,
};
use cranos_runtime::session_idle_policy::{
    IdleError, IdlePolicyConfig, IdleStage, IdleTickInput, InhibitorHolder, InhibitorLeaseId,
    InhibitorReason, InhibitorRegistry, InhibitorScope, MAX_INHIBITOR_LEASES, PowerSource,
    SessionIdleEngine,
};
use cranos_runtime::vr_spatial_workspace::{
    ControllerHand, ControllerRay, DualControllerArbiter, EyeHeightProfile, HostTransport,
    MAX_RAY_DIST_M, SpatialPose, SpatialQuat, SpatialVec3, VrSpatialWorkspace, curved_arc_pose,
};
use cranos_runtime::vr_stream_policy::{
    AdaptiveStreamController, DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US, MTP_WINDOW_FRAMES,
    POLICY_WIRE_BYTES, PlayspaceMode, StreamFrameMetrics, TransportArbiter, TransportHealth,
    VrCodec, VrPersistedPolicy, VrRecommendedProfile, VrTransportKind, decode_policy,
    decode_policy_or_default, encode_policy, run_selftest as run_vr_stream_selftest,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.get())
}

fn validate_json_syntax(input: &str) -> Result<(), String> {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err(String::from("unexpected EOF"));
            }
            match self.b[self.pos] {
                b'{' => self.parse_obj(),
                b'[' => self.parse_arr(),
                b'"' => self.parse_str(),
                b't' => self.expect_lit(b"true"),
                b'f' => self.expect_lit(b"false"),
                b'n' => self.expect_lit(b"null"),
                b'-' | b'0'..=b'9' => self.parse_num(),
                c => Err(format!("unexpected byte {c:#x} at {}", self.pos)),
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }
        fn parse_str(&mut self) -> Result<(), String> {
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' {
                    self.pos += 1;
                    return Ok(());
                }
                if c < 0x20 {
                    return Err(format!("unescaped control {c:#x} at {}", self.pos));
                }
                if c == b'\\' {
                    self.pos += 2;
                } else {
                    self.pos += 1;
                }
            }
            Err(String::from("unterminated string"))
        }
        fn parse_num(&mut self) -> Result<(), String> {
            if self.b[self.pos] == b'-' {
                self.pos += 1;
            }
            if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
                return Err(format!("bad number at {}", self.pos));
            }
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            Ok(())
        }
        fn parse_arr(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("bad array at {}", self.pos)),
                }
            }
        }
        fn parse_obj(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                if self.b.get(self.pos) != Some(&b'"') {
                    return Err(format!("expected key at {}", self.pos));
                }
                self.parse_str()?;
                self.skip_ws();
                if self.b.get(self.pos) != Some(&b':') {
                    return Err(format!("expected colon at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("bad object at {}", self.pos)),
                }
            }
        }
    }
    let mut p = Parser {
        b: input.as_bytes(),
        pos: 0,
    };
    p.parse_value()?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(())
}

// Reference unsorted O(N^2) VA allocator mirroring legacy SharedVaPartitionTracker.
#[derive(Clone, Default)]
struct LegacyVaTracker {
    next_id: u32,
    active: Vec<(u32, SharedVaKind, u64, u64)>,
}

impl LegacyVaTracker {
    fn alloc(&mut self, kind: SharedVaKind, bytes: u64) -> Option<(u32, u64)> {
        if bytes == 0 {
            return None;
        }
        let aligned = bytes.checked_next_multiple_of(CARD_VA_ALIGN)?;
        let span = aligned.checked_add(CARD_VA_ALIGN)?;
        let (part_base, part_limit) = match kind {
            SharedVaKind::RwMemory => (CARD_VA_BASE, CARD_WINDOW_VA_BASE),
            SharedVaKind::ReadWindow => (CARD_WINDOW_VA_BASE, CARD_VA_LIMIT),
        };
        if span > part_limit.saturating_sub(part_base) {
            return None;
        }
        let mut cand = part_base;
        loop {
            if cand > part_limit - span {
                return None;
            }
            let end = cand + span;
            let mut conflict_end = 0u64;
            for &(_, _, va, sp) in &self.active {
                if cand < va + sp && end > va {
                    conflict_end = conflict_end.max(va + sp);
                }
            }
            if conflict_end == 0 {
                self.next_id = self.next_id.wrapping_add(1).max(1);
                let id = self.next_id;
                self.active.push((id, kind, cand, span));
                return Some((id, cand));
            }
            cand = conflict_end.checked_next_multiple_of(CARD_VA_ALIGN)?;
        }
    }

    fn free(&mut self, id: u32) -> bool {
        if let Some(pos) = self.active.iter().position(|e| e.0 == id) {
            self.active.remove(pos);
            true
        } else {
            false
        }
    }
}

fn build_multi_panel_workspace() -> VrSpatialWorkspace {
    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Standing).unwrap();
    let host_id = ws
        .register_host(
            "cranos-wifi",
            "CranOS",
            HostTransport::WifiLan,
            [2560, 1440],
        )
        .unwrap();
    for i in 0..7usize {
        let theta = ((i as f32) - 3.0) * 0.30;
        let pose = curved_arc_pose(theta, 2.0, 1.6, 0.0, if i % 2 == 0 { 0.45 } else { 0.0 });
        let id = ws
            .lift_window(host_id, (i as u32) + 1, None, "Panel", [1920, 1080])
            .unwrap();
        ws.reposition_panel(id, pose).unwrap();
    }
    ws
}

#[test]
fn parity_vr_math_pointer_transport_persistence_and_adaptive() {
    let mut out = String::with_capacity(512);

    // 1. vr_spatial_workspace/math.rs: Display parity + curved/flat raycast consistency.
    for (x, y, z, scale, curv) in [
        (0.0f32, 1.6, -2.0, 1.0, 0.0),
        (-1.25, 1.2, -1.75, 1.5, 0.45),
        (2.34567, 0.5, 1.87654, 0.25, 1.5),
    ] {
        let pose = SpatialPose {
            position: SpatialVec3::new(x, y, z),
            orientation: SpatialQuat::from_yaw(0.3),
            scale,
            curvature_rad: curv,
        }
        .validated()
        .unwrap();
        pose.write_display_into(&mut out);
        assert_eq!(out, format!("{pose}"));
    }

    // 2. vr_spatial_workspace/pointer.rs: dual-controller arbitration + grab + JSON status.
    let mut ws = build_multi_panel_workspace();
    let mut arb = DualControllerArbiter::new(ControllerHand::Right);
    let left_aim = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(-0.2, 1.6, 0.0),
        direction: SpatialVec3::new(-0.5, 0.0, -1.0),
        ..ControllerRay::default()
    };
    let right_aim = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(0.2, 1.6, 0.0),
        direction: SpatialVec3::new(0.3, 0.0, -1.0),
        ..ControllerRay::default()
    };
    let o0 = arb.update(&mut ws, &left_aim, &right_aim);
    assert_eq!(o0.active_hand, ControllerHand::Right);
    assert!(o0.hovered_panel.is_some());
    // Opposite hand click steals focus cleanly.
    let mut left_click = left_aim;
    left_click.trigger_pressed = true;
    let o1 = arb.update(&mut ws, &left_click, &right_aim);
    assert_eq!(o1.active_hand, ControllerHand::Left);
    assert!(o1.release.is_some());
    // Active hand misses -> fallback to opposite hand.
    let mut left_miss = left_aim;
    left_miss.direction = SpatialVec3::new(0.0, 1.0, 0.0);
    let o2 = arb.update(&mut ws, &left_miss, &right_aim);
    assert_eq!(o2.active_hand, ControllerHand::Right);
    // Grip drag start, continue, release.
    let mut right_grip = right_aim;
    right_grip.grip_pressed = true;
    let o3 = arb.update(&mut ws, &left_aim, &right_grip);
    assert!(o3.grabbed_panel.is_some());
    right_grip.direction = SpatialVec3::new(0.35, 0.05, -1.0);
    let o4 = arb.update(&mut ws, &left_aim, &right_grip);
    assert_eq!(o4.grabbed_panel, o3.grabbed_panel);
    arb.write_status_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    let o5 = arb.update(&mut ws, &left_aim, &right_aim);
    assert!(o5.grabbed_panel.is_none());

    // 3. vr_stream_policy/transport.rs: failover + status JSON.
    let mut ta = TransportArbiter::new(DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US);
    ta.update_health(TransportHealth {
        kind: VrTransportKind::UsbTunnel,
        connected: true,
        rtt_us: 1_200,
        jitter_us: 150,
        loss_ppm: 0,
        throughput_kbps: 250_000,
        last_heartbeat_us: 100_000,
    });
    ta.update_health(TransportHealth {
        kind: VrTransportKind::WifiLan,
        connected: true,
        rtt_us: 5_000,
        jitter_us: 700,
        loss_ppm: 100,
        throughput_kbps: 150_000,
        last_heartbeat_us: 100_000,
    });
    let td = ta.evaluate(100_000);
    assert_eq!(td.selected, Some(VrTransportKind::UsbTunnel));
    td.write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    ta.write_status_json_into(&mut out);
    validate_json_syntax(&out).unwrap();

    // 4. vr_stream_policy/persistence.rs: encode_array == encode_into == encode_policy.
    let mut enc_buf = Vec::with_capacity(POLICY_WIRE_BYTES);
    for pref in [
        None,
        Some(VrTransportKind::UsbTunnel),
        Some(VrTransportKind::WifiLan),
        Some(VrTransportKind::WiredEthernetBridge),
    ] {
        for codec in [VrCodec::H264, VrCodec::Hevc, VrCodec::Av1] {
            for sliced in [false, true] {
                let p = VrPersistedPolicy {
                    user_preferred_transport: pref,
                    profile: VrRecommendedProfile {
                        refresh_hz: 120,
                        resolution_scale_pct: 100,
                        codec,
                        target_bitrate_kbps: 150_000,
                        sliced_encoding: sliced,
                        safety_margin_pct: 15,
                    },
                    playspace_mode: PlayspaceMode::Seated,
                    eye_height_mm: 1200,
                    floor_y_mm: -45,
                    last_valid_standing_mm: 1650,
                    last_valid_seated_mm: 1200,
                };
                let arr = p.encode_array().unwrap();
                p.encode_into(&mut enc_buf).unwrap();
                let vec_enc = encode_policy(&p).unwrap();
                assert_eq!(arr.as_slice(), vec_enc.as_slice());
                assert_eq!(enc_buf.as_slice(), vec_enc.as_slice());
                assert_eq!(decode_policy(&arr).unwrap(), p);
            }
        }
    }
    let st_rep = run_vr_stream_selftest();
    assert!(st_rep.passed);
    st_rep.write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();

    // 5. vr_stream_policy/adaptive.rs: exact bit-for-bit percentile parity over 500 frames.
    let mut ctrl = AdaptiveStreamController::new(120, 30_000, 150_000);
    let mut ref_ring = [0u64; MTP_WINDOW_FRAMES];
    let mut ref_idx = 0usize;
    let mut ref_count = 0usize;
    let mut rng = 0x1234_5678_9abc_def0u64;
    for step in 0u64..500 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let render = if step % 37 == 0 {
            10_000
        } else if step % 13 == 0 {
            3_500
        } else {
            2_000 + ((rng >> 32) % 7_500) as u32
        };
        let m = StreamFrameMetrics {
            timestamp_us: step * 8_333,
            render_us: render,
            encode_us: 2_200,
            transport_us: 1_800 + ((rng >> 16) % 3_000) as u32,
            decode_us: 4_000,
            display_wait_us: 1_200,
            queue_depth: if step % 50 == 0 { 3 } else { 0 },
            packet_loss_ppm: if step % 50 == 0 { 10_000 } else { 0 },
            frame_dropped: false,
        };
        let snap = ctrl.observe_frame(m);
        ref_ring[ref_idx] = m.total_mtp_us();
        ref_idx = (ref_idx + 1) % MTP_WINDOW_FRAMES;
        if ref_count < MTP_WINDOW_FRAMES {
            ref_count += 1;
        }
        let mut sorted = ref_ring;
        let win = &mut sorted[..ref_count];
        win.sort_unstable();
        let ref_pct = |num: usize| {
            win[(num * ref_count)
                .div_ceil(100)
                .saturating_sub(1)
                .min(ref_count - 1)]
        };
        assert_eq!(snap.sample_count, ref_count);
        assert_eq!(snap.p50_mtp_us, ref_pct(50), "step={step}");
        assert_eq!(snap.p95_mtp_us, ref_pct(95), "step={step}");
        assert_eq!(snap.p99_mtp_us, ref_pct(99), "step={step}");
        assert_eq!(snap.max_mtp_us, win[ref_count - 1], "step={step}");
    }
    ctrl.write_status_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
}

#[test]
fn parity_idle_inhibitors_frame_pacer_gpu_startup_and_arena_reclaim() {
    let mut out = String::with_capacity(512);

    // 6 & 7. session_idle_policy/inhibitors.rs & policy.rs: bitset parity vs reference list.
    let mut reg = InhibitorRegistry::new();
    let mut ref_leases: Vec<(InhibitorLeaseId, InhibitorHolder, InhibitorScope, u64)> = Vec::new();
    let holders = [
        InhibitorHolder::HostSystem,
        InhibitorHolder::NativeApp(1),
        InhibitorHolder::NativeApp(2),
        InhibitorHolder::Container(10),
    ];
    let mut now = 100u64;
    for step in 0u64..200 {
        now += 7;
        let h = holders[(step as usize) % holders.len()];
        let scope = match step % 3 {
            0 if matches!(h, InhibitorHolder::HostSystem) => InhibitorScope::KeepVrAndDisplayAwake,
            1 => InhibitorScope::KeepDisplayAwake,
            _ => InhibitorScope::KeepSystemAwakeAllowBlank,
        };
        let ttl = 20 + ((step * 17) % 120) as u32;
        if step % 5 == 0 {
            let pruned = reg.prune_expired(now);
            let before = ref_leases.len();
            ref_leases.retain(|&(_, _, _, exp)| exp > now);
            assert_eq!(pruned, before - ref_leases.len(), "step={step}");
        } else if step % 7 == 0 && !ref_leases.is_empty() {
            let target = ref_leases[0].0;
            let _ = reg.release(InhibitorHolder::HostSystem, target);
            ref_leases.retain(|&(id, _, _, _)| id != target);
        } else if step % 11 == 0 && !ref_leases.is_empty() {
            let target = ref_leases[0].0;
            let res = reg.renew(InhibitorHolder::HostSystem, target, now, 90, 1_800);
            if let Some(entry) = ref_leases.iter_mut().find(|e| e.0 == target && e.3 > now) {
                assert!(res.is_ok());
                entry.3 = now + 90;
            } else {
                assert!(res.is_err());
            }
        } else if step % 19 == 0 {
            let target_h = InhibitorHolder::Container(10);
            let rem = reg
                .on_holder_exit(InhibitorHolder::HostSystem, target_h)
                .unwrap();
            let before = ref_leases.len();
            ref_leases.retain(|&(_, holder, _, _)| holder != target_h);
            assert_eq!(rem, before - ref_leases.len());
        } else if ref_leases.len() < MAX_INHIBITOR_LEASES {
            let res = reg.acquire(
                InhibitorHolder::HostSystem,
                h,
                scope,
                InhibitorReason::VideoPlayback,
                now,
                ttl,
                1_800,
                true,
            );
            ref_leases.retain(|&(_, _, _, exp)| exp > now);
            if let Ok(id) = res {
                ref_leases.push((id, h, scope, now + u64::from(ttl)));
            }
        }

        for host_only in [false, true] {
            let actual = reg.effective_flags(now, host_only);
            let mut disp = false;
            let mut susp = false;
            let mut cnt = 0usize;
            for &(_, holder, sc, exp) in &ref_leases {
                if exp <= now {
                    continue;
                }
                cnt += 1;
                if host_only && !matches!(holder, InhibitorHolder::HostSystem) {
                    continue;
                }
                susp = true;
                if sc.blocks_display_sleep() {
                    disp = true;
                }
            }
            assert_eq!(
                actual,
                (disp, susp, cnt),
                "step={step} host_only={host_only}"
            );
        }
    }

    let mut engine = SessionIdleEngine::new(IdlePolicyConfig::default(), 0).unwrap();
    let tick = engine.evaluate_idle_tick(IdleTickInput {
        now_secs: 10,
        power_source: PowerSource::OnBattery,
        battery_pct: 4,
    });
    assert_eq!(tick.stage, IdleStage::Active);
    assert!(tick.critical_battery_override_active);
    tick.write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    engine.write_status_json_into(&mut out);
    validate_json_syntax(&out).unwrap();

    // 8. frame_pacer/telemetry.rs: exact bit-for-bit percentiles + mean over 500 frames.
    let mut ring = PresentLatencyRing::new();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());
    let mut ref_buf = [0u64; TELEMETRY_WINDOW_FRAMES];
    let mut ref_i = 0usize;
    let mut ref_n = 0usize;
    let mut rng = 0xdead_beef_cafe_babeu64;
    for step in 0u64..500 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let lat = if step % 29 == 0 {
            12_000
        } else {
            1_000 + ((rng >> 24) % 45_000)
        };
        ring.record_present(lat, lat > 16_666);
        ref_buf[ref_i] = lat;
        ref_i = (ref_i + 1) % TELEMETRY_WINDOW_FRAMES;
        if ref_n < TELEMETRY_WINDOW_FRAMES {
            ref_n += 1;
        }
        let snap = ring.snapshot(&coalescer, &lod);
        let mut sorted = ref_buf;
        let win = &mut sorted[..ref_n];
        win.sort_unstable();
        let sum: u128 = win.iter().map(|&v| u128::from(v)).sum();
        let mean = (sum / (ref_n as u128)) as u64;
        let ref_pct =
            |num: usize| win[(num * ref_n).div_ceil(100).saturating_sub(1).min(ref_n - 1)];
        assert_eq!(snap.sample_count, ref_n);
        assert_eq!(snap.mean_us, mean, "step={step}");
        assert_eq!(snap.p50_us, ref_pct(50), "step={step}");
        assert_eq!(snap.p95_us, ref_pct(95), "step={step}");
        assert_eq!(snap.p99_us, ref_pct(99), "step={step}");
        assert_eq!(snap.max_us, win[ref_n - 1], "step={step}");
    }
    ring.snapshot(&coalescer, &lod).write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    let fp_rep = run_frame_pacer_selftest();
    assert!(fp_rep.passed);
    fp_rep.write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();

    // 9. gpu_startup_policy.rs: parse, labels, decisions, JSON.
    for (raw, expected) in [
        ("auto", Some(GpuModePreference::Auto)),
        (" AUTO ", Some(GpuModePreference::Auto)),
        ("native", Some(GpuModePreference::NativeOnly)),
        ("Native_Only", Some(GpuModePreference::NativeOnly)),
        ("linux_free", Some(GpuModePreference::NativeOnly)),
        ("", None),
        ("gpu", None),
        ("native_only_extra", None),
    ] {
        assert_eq!(GpuModePreference::parse(raw), expected);
    }
    let caps = GpuHostCapabilities {
        total_ram_bytes: MIN_SHARED_GPU_RAM_BYTES,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_service_image_available: true,
        iommu_available: true,
        lapic_timer_ready: true,
        preference: GpuModePreference::Auto,
    };
    assert_eq!(
        select_gpu_startup_mode(&caps),
        GpuStartupMode::SharedGpuService
    );
    let startup_in = GpuStartupInputs {
        capabilities: caps,
        elapsed_since_interactive_ns: 0,
        core_volumes_ready: true,
        startup_done: true,
        gsp_ready_or_initializing: false,
        user_unloaded: false,
        iommu_assigned_or_quarantined: false,
        gpu_service_active: false,
        direct_gpu_active: false,
        vr_active: false,
        model_loading: false,
        boot_autostart_gpu_pending: false,
        native_crash_mark_present: false,
        shared_service_failed: false,
    };
    let dec = evaluate_gpu_startup(&startup_in);
    assert_eq!(dec, GpuStartupDecision::StartSharedGpuService);
    assert_eq!(dec.as_str(), "start_shared_gpu_service");
    dec.write_json_into(&mut out, &caps);
    validate_json_syntax(&out).unwrap();

    let ml_in = ModelLoadGpuInputs {
        capabilities: caps,
        requested_backend: PreferredBackend::Gpu,
        compute_already_ready: false,
        native_gsp_ready: false,
        iommu_gpu_assigned: false,
        direct_gpu_active: false,
        shared_service: SharedServiceState::Ready,
        shared_card_unsupported: false,
    };
    let act = evaluate_model_load_gpu(&ml_in);
    assert_eq!(act, ModelLoadGpuAction::AttachSharedCard);
    assert_eq!(act.as_str(), "attach_shared_card");
    act.write_json_into(&mut out, &ml_in);
    validate_json_syntax(&out).unwrap();

    // 10. model_arena_reclaim.rs: exact first-fit VA parity vs legacy O(N^2) tracker + JSON.
    let mut fast_va = SharedVaPartitionTracker::with_capacity(64);
    let mut legacy_va = LegacyVaTracker::default();
    let mut live_ids: Vec<u32> = Vec::new();
    let mut prng = 0xfeed_face_1234_5678u64;
    for step in 0u64..200 {
        prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        if !live_ids.is_empty() && (prng & 3) == 0 {
            let pick = (prng as usize >> 8) % live_ids.len();
            let id = live_ids.swap_remove(pick);
            assert_eq!(fast_va.free(id), legacy_va.free(id), "free step={step}");
        } else {
            let kind = if (prng & 4) == 0 {
                SharedVaKind::RwMemory
            } else {
                SharedVaKind::ReadWindow
            };
            let bytes = ((prng >> 12) % 32 + 1) << 20;
            let got = fast_va.alloc(kind, bytes);
            let exp = legacy_va.alloc(kind, bytes);
            assert_eq!(got, exp, "alloc step={step} kind={kind:?} bytes={bytes}");
            if let Some((id, _)) = got {
                live_ids.push(id);
            }
        }
    }
    let mut ranges_buf: Vec<(SharedVaKind, Range<u64>)> = Vec::with_capacity(64);
    fast_va.active_ranges_into(&mut ranges_buf);
    assert_eq!(ranges_buf, fast_va.active_ranges());
    // Active ranges must be strictly sorted and non-overlapping.
    for pair in ranges_buf.windows(2) {
        assert!(pair[0].1.end <= pair[1].1.start);
    }

    let mut coord = ModelArenaReclaimCoordinator::new();
    coord.begin_release(16usize << 30, true, true, false);
    assert_eq!(
        coord.state(),
        ModelArenaReclaimState::DrainingGpu {
            weights_window_open: true
        }
    );
    coord.write_status_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    UnloadTimingBreakdown {
        gpu_drop_us: 300,
        win_close_us: 120,
        arena_us: 25,
        deferred: true,
    }
    .write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    AsyncReclaimTiming {
        gpu_unmap_us: 4_200,
        arena_release_us: 30,
        total_us: 4_230,
        service_confirmed: true,
        timed_out: false,
        quarantined: false,
    }
    .write_json_into(&mut out);
    validate_json_syntax(&out).unwrap();
    assert_eq!(CardLeavePoll::TimedOut.as_str(), "timed_out");
    assert_eq!(SharedVaKind::ReadWindow.as_str(), "read_window");
}

#[test]
fn adversarial_probes_650_plus_fail_closed_zero_panics() {
    let mut probes = 0usize;
    let mut out = String::with_capacity(512);

    // 1. Spatial math & pointer NaN/Inf/extreme probes (128 probes).
    let bad_floats = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-30,
        1e30,
        -1e30,
    ];
    let mut ws = build_multi_panel_workspace();
    let mut arb = DualControllerArbiter::new(ControllerHand::Left);
    for &a in &bad_floats {
        for &b in &bad_floats {
            let pose = SpatialPose {
                position: SpatialVec3::new(a, b, -2.0),
                orientation: SpatialQuat::new(a, 0.0, b, 1.0),
                scale: a,
                curvature_rad: b,
            };
            let _ = pose.validated();
            pose.write_display_into(&mut out);
            let _ = EyeHeightProfile::Custom(a).meters();
            let ray = ControllerRay {
                tracked: true,
                origin: SpatialVec3::new(a, b, 0.0),
                direction: SpatialVec3::new(b, a, -1.0),
                trigger_pressed: true,
                grip_pressed: true,
                primary_click: false,
                secondary_click: true,
                scroll_y: a,
            };
            let res = arb.update(&mut ws, &ray, &ray);
            if let Some(ev) = res.event {
                assert!(ev.scroll_y.is_finite());
            }
            probes += 2;
        }
    }

    // 2. CRNVRS01 persistence tamper / length / bit-flip probes (200+ probes).
    let valid_wire = VrPersistedPolicy::default().encode_array().unwrap();
    for len in 0usize..=64 {
        let slice = vec![0xAAu8; len];
        assert!(decode_policy(&slice).is_err());
        let (fallback, ok) = decode_policy_or_default(&slice);
        assert!(!ok && fallback == VrPersistedPolicy::default());
        probes += 1;
    }
    for byte_idx in 0..POLICY_WIRE_BYTES {
        for bit in [0u8, 3, 7] {
            let mut tampered = valid_wire;
            tampered[byte_idx] ^= 1u8 << bit;
            assert!(decode_policy(&tampered).is_err());
            probes += 1;
        }
    }

    // 3. Inhibitor registry spoofing, full table, overflow, and authorization probes (150+ probes).
    let mut reg = InhibitorRegistry::new();
    for i in 0u32..40 {
        let c = InhibitorHolder::Container(i);
        assert_eq!(
            reg.acquire(
                c,
                c,
                InhibitorScope::KeepVrAndDisplayAwake,
                InhibitorReason::VrStreaming,
                100,
                60,
                1_800,
                true,
            ),
            Err(IdleError::PrivilegedInhibitorScopeDenied)
        );
        assert_eq!(
            reg.acquire(
                c,
                InhibitorHolder::HostSystem,
                InhibitorScope::KeepDisplayAwake,
                InhibitorReason::VideoPlayback,
                100,
                60,
                1_800,
                true,
            ),
            Err(IdleError::UnauthorizedLeaseControl)
        );
        assert_eq!(
            reg.acquire(
                c,
                c,
                InhibitorScope::KeepDisplayAwake,
                InhibitorReason::VideoPlayback,
                100,
                0,
                1_800,
                true,
            ),
            Err(IdleError::InvalidTtl(0))
        );
        probes += 3;
    }
    // Fill all 32 slots, assert 33rd rejects, then expire via u64::MAX.
    for i in 0u32..32 {
        assert!(
            reg.acquire(
                InhibitorHolder::HostSystem,
                InhibitorHolder::NativeApp(i),
                InhibitorScope::KeepDisplayAwake,
                InhibitorReason::CompilerBuild,
                u64::MAX - 10,
                60,
                1_800,
                true,
            )
            .is_ok()
        );
        probes += 1;
    }
    assert_eq!(
        reg.acquire(
            InhibitorHolder::HostSystem,
            InhibitorHolder::NativeApp(99),
            InhibitorScope::KeepDisplayAwake,
            InhibitorReason::CompilerBuild,
            u64::MAX - 10,
            60,
            1_800,
            true,
        ),
        Err(IdleError::InhibitorTableFull)
    );
    assert_eq!(reg.prune_expired(u64::MAX), 32);
    assert_eq!(reg.active_count(), 0);
    probes += 2;

    // 4. Adaptive / FramePacer / Transport / GPU startup / VA tracker boundary probes (180+ probes).
    let mut adaptive = AdaptiveStreamController::new(0, 0, u32::MAX);
    let mut ring = PresentLatencyRing::new();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());
    for i in 0u64..150 {
        let extreme = if i % 2 == 0 { u32::MAX } else { 0 };
        let s = adaptive.observe_frame(StreamFrameMetrics {
            timestamp_us: u64::MAX.saturating_sub(i),
            render_us: extreme,
            encode_us: extreme,
            transport_us: extreme,
            decode_us: extreme,
            display_wait_us: extreme,
            queue_depth: u16::MAX,
            packet_loss_ppm: u32::MAX,
            frame_dropped: i % 3 == 0,
        });
        assert!(s.sample_count <= MTP_WINDOW_FRAMES);
        ring.record_present(if i % 2 == 0 { u64::MAX / 256 } else { 0 }, true);
        let st = ring.snapshot(&coalescer, &lod);
        assert!(st.sample_count <= TELEMETRY_WINDOW_FRAMES);
        probes += 1;
    }

    let mut va = SharedVaPartitionTracker::new();
    assert_eq!(va.alloc(SharedVaKind::RwMemory, 0), None);
    assert_eq!(va.alloc(SharedVaKind::RwMemory, u64::MAX), None);
    assert_eq!(va.alloc(SharedVaKind::ReadWindow, CARD_VA_LIMIT), None);
    assert!(!va.free(0));
    assert!(!va.free(999_999));
    for bad in [
        "",
        " ",
        "AUTOX",
        "native-only",
        "linux_free!",
        "🦀",
        "0123456789abcdef",
        "shared_gpu_service",
        "linux-free",
        "gpu",
    ] {
        assert_eq!(GpuModePreference::parse(bad), None);
        probes += 1;
    }

    // 5. TransportArbiter & ModelArenaReclaimCoordinator fail-closed adversarial probes (60 probes).
    let mut ta = TransportArbiter::new(DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US);
    let mut probe_json = String::with_capacity(256);
    for i in 0u64..30 {
        ta.update_health(TransportHealth {
            kind: match i % 3 {
                0 => VrTransportKind::UsbTunnel,
                1 => VrTransportKind::WiredEthernetBridge,
                _ => VrTransportKind::WifiLan,
            },
            connected: i % 5 == 0,
            rtt_us: if i % 2 == 0 { u32::MAX } else { 0 },
            jitter_us: u32::MAX,
            loss_ppm: u32::MAX,
            throughput_kbps: 0,
            last_heartbeat_us: if i % 4 == 0 { u64::MAX } else { i },
        });
        let dec = ta.evaluate(u64::MAX.saturating_sub(i * 100));
        dec.write_json_into(&mut probe_json);
        assert!(validate_json_syntax(&probe_json).is_ok());
        probes += 1;
    }

    let mut coord = ModelArenaReclaimCoordinator::new();
    for i in 0u64..30 {
        let _ = coord.finish_gpu_teardown(CardLeavePoll::Pending, false);
        if i == 10 {
            assert_eq!(
                coord.begin_release(1024, true, false, false),
                ModelArenaReclaimState::Quarantined
            );
        }
        if i >= 10 {
            assert_eq!(
                coord.finish_gpu_teardown(CardLeavePoll::Confirmed, true),
                ModelArenaReclaimState::Quarantined
            );
            assert!(coord.is_arena_pinned());
        }
        probes += 1;
    }
    probes += 5;

    assert!(
        probes >= 650,
        "expected >=650 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_canary_12000_steady_state_ops_parallel_safe() {
    let canary = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        black_box(v);
    });
    assert!(
        canary >= 1,
        "CountingAlloc canary failed to observe allocation"
    );

    let mut ws = build_multi_panel_workspace();
    let mut arb = DualControllerArbiter::new(ControllerHand::Right);
    let left_ray = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(-0.2, 1.6, 0.0),
        direction: SpatialVec3::new(-0.3, 0.0, -1.0),
        ..ControllerRay::default()
    };
    let right_ray = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(0.2, 1.6, 0.0),
        direction: SpatialVec3::new(0.2, 0.0, -1.0),
        ..ControllerRay::default()
    };
    let pose = curved_arc_pose(0.25, 2.0, 1.6, 0.0, 0.45);
    let mut ta = TransportArbiter::default();
    ta.update_health(TransportHealth {
        kind: VrTransportKind::UsbTunnel,
        connected: true,
        rtt_us: 1_200,
        jitter_us: 100,
        loss_ppm: 0,
        throughput_kbps: 240_000,
        last_heartbeat_us: 1_000_000,
    });
    let policy = VrPersistedPolicy::default();
    let mut policy_buf = Vec::with_capacity(POLICY_WIRE_BYTES);
    let mut adaptive = AdaptiveStreamController::new(120, 30_000, 150_000);
    let mut json = String::with_capacity(512);

    // Group 1: 4,000 VR math, pointer, transport, persistence, and adaptive ops.
    let allocs_g1 = measure_allocs(|| {
        for i in 0u64..4_000 {
            match i % 5 {
                0 => {
                    let o = arb.update(&mut ws, &left_ray, &right_ray);
                    arb.write_status_json_into(&mut json);
                    black_box((o, json.as_str()));
                }
                1 => {
                    pose.write_display_into(&mut json);
                    black_box(json.as_str());
                }
                2 => {
                    let td = ta.evaluate(1_000_000 + (i % 1000));
                    td.write_json_into(&mut json);
                    ta.write_status_json_into(&mut json);
                    black_box(json.as_str());
                }
                3 => {
                    let arr = policy.encode_array().unwrap();
                    policy.encode_into(&mut policy_buf).unwrap();
                    let dec = decode_policy(&arr).unwrap();
                    black_box((dec, policy_buf.as_slice()));
                }
                _ => {
                    let st = adaptive.observe_frame(StreamFrameMetrics {
                        timestamp_us: i * 8_333,
                        render_us: 3_000 + ((i % 7) as u32) * 200,
                        encode_us: 2_000,
                        transport_us: 2_100,
                        decode_us: 4_000,
                        display_wait_us: 1_200,
                        queue_depth: 0,
                        packet_loss_ppm: 0,
                        frame_dropped: false,
                    });
                    st.write_json_into(&mut json);
                    black_box(json.as_str());
                }
            }
        }
    });

    // Group 2: 4,000 session idle policy, bitset inhibitor, and frame pacer telemetry ops.
    let mut engine = SessionIdleEngine::new(IdlePolicyConfig::default(), 0).unwrap();
    let _ = engine.acquire_inhibitor(
        InhibitorHolder::HostSystem,
        InhibitorHolder::HostSystem,
        InhibitorScope::KeepVrAndDisplayAwake,
        InhibitorReason::VrStreaming,
        0,
        1_800,
    );
    let mut ring = PresentLatencyRing::new();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());

    let allocs_g2 = measure_allocs(|| {
        for i in 0u64..4_000 {
            if i % 2 == 0 {
                let tick = engine.evaluate_idle_tick(IdleTickInput {
                    now_secs: 100 + (i % 500),
                    power_source: PowerSource::OnAcPower,
                    battery_pct: 95,
                });
                tick.write_json_into(&mut json);
                engine.write_status_json_into(&mut json);
                black_box(json.as_str());
            } else {
                ring.record_present(4_000 + (i % 1000) * 10, false);
                let stats = ring.snapshot(&coalescer, &lod);
                stats.write_json_into(&mut json);
                black_box(json.as_str());
            }
        }
    });

    // Group 3: 4,000 GPU startup policy, arena reclaim coordinator, and VA tracker ops.
    let caps = GpuHostCapabilities {
        total_ram_bytes: MIN_SHARED_GPU_RAM_BYTES,
        has_supported_gpu: true,
        is_hypervisor: false,
        gpu_service_image_available: true,
        iommu_available: true,
        lapic_timer_ready: true,
        preference: GpuModePreference::Auto,
    };
    let startup_in = GpuStartupInputs {
        capabilities: caps,
        elapsed_since_interactive_ns: 0,
        core_volumes_ready: true,
        startup_done: true,
        gsp_ready_or_initializing: false,
        user_unloaded: false,
        iommu_assigned_or_quarantined: false,
        gpu_service_active: false,
        direct_gpu_active: false,
        vr_active: false,
        model_loading: false,
        boot_autostart_gpu_pending: false,
        native_crash_mark_present: false,
        shared_service_failed: false,
    };
    let ml_in = ModelLoadGpuInputs {
        capabilities: caps,
        requested_backend: PreferredBackend::Gpu,
        compute_already_ready: false,
        native_gsp_ready: false,
        iommu_gpu_assigned: false,
        direct_gpu_active: false,
        shared_service: SharedServiceState::Ready,
        shared_card_unsupported: false,
    };
    let mut coord = ModelArenaReclaimCoordinator::new();
    let mut va = SharedVaPartitionTracker::with_capacity(32);
    let mut va_ranges: Vec<(SharedVaKind, Range<u64>)> = Vec::with_capacity(32);

    let allocs_g3 = measure_allocs(|| {
        for i in 0u64..4_000 {
            match i % 4 {
                0 => {
                    let dec = evaluate_gpu_startup(&startup_in);
                    dec.write_json_into(&mut json, &caps);
                    black_box(json.as_str());
                }
                1 => {
                    let act = evaluate_model_load_gpu(&ml_in);
                    act.write_json_into(&mut json, &ml_in);
                    black_box(json.as_str());
                }
                2 => {
                    coord.begin_release(1usize << 30, true, true, false);
                    coord.finish_gpu_teardown(CardLeavePoll::Confirmed, true);
                    coord.write_status_json_into(&mut json);
                    black_box(json.as_str());
                }
                _ => {
                    let (a, _) = va.alloc(SharedVaKind::RwMemory, 4 << 20).unwrap();
                    let (b, _) = va.alloc(SharedVaKind::ReadWindow, 8 << 20).unwrap();
                    va.active_ranges_into(&mut va_ranges);
                    black_box(va_ranges.as_slice());
                    va.free(a);
                    va.free(b);
                }
            }
        }
    });

    assert_eq!(
        (allocs_g1, allocs_g2, allocs_g3),
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations over 12,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };
    let mut json = String::with_capacity(512);

    fn run_abab<A: FnMut(), B: FnMut()>(name: &str, iters: usize, mut legacy: A, mut fast: B) {
        let legacy_allocs = measure_allocs(&mut legacy);
        let fast_allocs = measure_allocs(&mut fast);

        let mut a_ns = 0u128;
        let mut b_ns = 0u128;
        for _ in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                legacy();
            }
            a_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for _ in 0..iters {
                fast();
            }
            b_ns += t1.elapsed().as_nanos();
        }
        let speedup = (a_ns as f64) / (b_ns.max(1) as f64);
        println!(
            "ABAB {name:<36} iters={:<6} legacy={:>8.2} us  fast={:>8.2} us  speedup={:>5.2}x  allocs/op: {} -> {}",
            iters * 2,
            a_ns as f64 / 1_000.0,
            b_ns as f64 / 1_000.0,
            speedup,
            legacy_allocs,
            fast_allocs,
        );
        assert_eq!(
            fast_allocs, 0,
            "{name}: fast path must do 0 steady-state allocs"
        );
    }

    // 1. 120 Hz VR dual-controller pointer update (legacy always casts both rays vs lazy active cast).
    let ws_legacy = build_multi_panel_workspace();
    let mut ws_fast = build_multi_panel_workspace();
    let mut arb = DualControllerArbiter::new(ControllerHand::Right);
    let left_ray = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(-0.2, 1.6, 0.0),
        direction: SpatialVec3::new(-0.5, 0.0, -1.0),
        ..ControllerRay::default()
    };
    let right_ray = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(0.2, 1.6, 0.0),
        direction: SpatialVec3::new(0.3, 0.0, -1.0),
        ..ControllerRay::default()
    };
    arb.update(&mut ws_fast, &left_ray, &right_ray);
    run_abab(
        "vr_pointer_dual_raycast_120hz",
        500 * scale,
        || {
            let h1 = ws_legacy.raycast_nearest(left_ray.origin, left_ray.direction, MAX_RAY_DIST_M);
            let h2 =
                ws_legacy.raycast_nearest(right_ray.origin, right_ray.direction, MAX_RAY_DIST_M);
            black_box((h1, h2));
        },
        || {
            let out = arb.update(&mut ws_fast, black_box(&left_ray), black_box(&right_ray));
            black_box(out);
        },
    );

    // 2. 120 Hz VR adaptive bitrate observe + percentile snapshot (legacy sort_unstable vs incremental O(log N) + O(1)).
    let mut ctrl = AdaptiveStreamController::new(120, 30_000, 150_000);
    let mut leg_ring = [0u64; MTP_WINDOW_FRAMES];
    let mut leg_idx = 0usize;
    for (i, slot) in leg_ring.iter_mut().enumerate() {
        let m = StreamFrameMetrics {
            timestamp_us: (i as u64) * 8_333,
            render_us: 2_500 + ((i * 73) % 4_000) as u32,
            encode_us: 2_200,
            transport_us: 2_000,
            decode_us: 4_000,
            display_wait_us: 1_200,
            queue_depth: 0,
            packet_loss_ppm: 0,
            frame_dropped: false,
        };
        ctrl.observe_frame(m);
        *slot = m.total_mtp_us();
    }
    let mut tick_a = 0u64;
    let mut tick_b = 0u64;
    run_abab(
        "vr_adaptive_120hz_observe_snapshot",
        400 * scale,
        || {
            tick_a += 1;
            let mtp = 11_000 + ((tick_a * 37) % 5_000);
            leg_ring[leg_idx] = mtp;
            leg_idx = (leg_idx + 1) % MTP_WINDOW_FRAMES;
            let mut sorted = leg_ring;
            sorted.sort_unstable();
            let p99 = sorted[126];
            let s = format!("{{\"p99_mtp_us\":{p99}}}");
            black_box(s);
        },
        || {
            tick_b += 1;
            let st = ctrl.observe_frame(StreamFrameMetrics {
                timestamp_us: tick_b * 8_333,
                render_us: 2_500 + ((tick_b * 37) % 5_000) as u32,
                encode_us: 2_200,
                transport_us: 2_000,
                decode_us: 4_000,
                display_wait_us: 1_200,
                queue_depth: 0,
                packet_loss_ppm: 0,
                frame_dropped: false,
            });
            st.write_json_into(&mut json);
            black_box(json.as_str());
        },
    );

    // 3. Frame pacer 128-frame latency ring snapshot + JSON (legacy copy+sort+sum+format! vs O(1)+stream).
    let mut ring = PresentLatencyRing::new();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());
    let mut leg_fp = [0u64; TELEMETRY_WINDOW_FRAMES];
    let mut leg_fp_i = 0usize;
    for (i, slot) in leg_fp.iter_mut().enumerate() {
        let v = 3_000 + ((i as u64 * 97) % 12_000);
        ring.record_present(v, false);
        *slot = v;
    }
    let mut fp_a = 0u64;
    let mut fp_b = 0u64;
    run_abab(
        "frame_pacer_128f_ring_and_json",
        400 * scale,
        || {
            fp_a += 1;
            let v = 3_000 + ((fp_a * 97) % 12_000);
            leg_fp[leg_fp_i] = v;
            leg_fp_i = (leg_fp_i + 1) % TELEMETRY_WINDOW_FRAMES;
            let mut sorted = leg_fp;
            sorted.sort_unstable();
            let sum: u128 = sorted.iter().map(|&x| u128::from(x)).sum();
            let mean = (sum / 128) as u64;
            let s = format!(
                "{{\"p50_us\":{},\"p95_us\":{},\"p99_us\":{},\"mean_us\":{mean}}}",
                sorted[63], sorted[121], sorted[126]
            );
            black_box(s);
        },
        || {
            fp_b += 1;
            ring.record_present(3_000 + ((fp_b * 97) % 12_000), false);
            let st = ring.snapshot(&coalescer, &lod);
            st.write_json_into(&mut json);
            black_box(json.as_str());
        },
    );

    // 4. Session idle bitset inhibitor tick + JSON (legacy 32-slot scan x2 + format! vs O(1) bitset).
    let mut engine = SessionIdleEngine::new(IdlePolicyConfig::default(), 0).unwrap();
    for i in 0u32..8 {
        let _ = engine.acquire_inhibitor(
            InhibitorHolder::HostSystem,
            InhibitorHolder::NativeApp(i),
            InhibitorScope::KeepDisplayAwake,
            InhibitorReason::VideoPlayback,
            0,
            1_800,
        );
    }
    let legacy_slots: [Option<(u64, bool, bool)>; 32] = core::array::from_fn(|idx| {
        if idx < 8 {
            Some((1_800, true, false))
        } else {
            None
        }
    });
    run_abab(
        "idle_inhibitor_bitset_and_tick",
        600 * scale,
        || {
            let now = black_box(200u64);
            let mut pruned = 0usize;
            for s in legacy_slots.iter().flatten() {
                if s.0 <= now {
                    pruned += 1;
                }
            }
            let mut disp = false;
            let mut susp = false;
            let mut cnt = 0usize;
            for s in legacy_slots.iter().flatten() {
                if s.0 > now {
                    cnt += 1;
                    susp = true;
                    if s.1 {
                        disp = true;
                    }
                }
            }
            let out = format!(
                "{{\"stage\":\"active\",\"display_inhibited\":{disp},\"suspend_inhibited\":{susp},\"active_inhibitors\":{cnt},\"expired_leases_pruned\":{pruned}}}"
            );
            black_box(out);
        },
        || {
            let tick = engine.evaluate_idle_tick(IdleTickInput {
                now_secs: black_box(200),
                power_source: PowerSource::OnAcPower,
                battery_pct: 100,
            });
            tick.write_json_into(&mut json);
            black_box(json.as_str());
        },
    );

    // 5. Partitioned VA allocator + CRNVRS01 persistence codec (legacy O(N^2) + Vec vs O(log N) + stack).
    let mut leg_va = LegacyVaTracker::default();
    let mut fast_va = SharedVaPartitionTracker::with_capacity(48);
    for _ in 0..24 {
        let _ = leg_va.alloc(SharedVaKind::RwMemory, 4 << 20);
        let _ = fast_va.alloc(SharedVaKind::RwMemory, 4 << 20);
    }
    let policy = VrPersistedPolicy::default();
    let mut va_ranges: Vec<(SharedVaKind, Range<u64>)> = Vec::with_capacity(48);
    run_abab(
        "va_partition_alloc_and_policy_codec",
        500 * scale,
        || {
            let (id, va) = leg_va.alloc(SharedVaKind::ReadWindow, 256 << 20).unwrap();
            let raw = encode_policy(black_box(&policy)).unwrap();
            let ranges: Vec<_> = leg_va
                .active
                .iter()
                .map(|e| (e.1, e.2..(e.2 + e.3)))
                .collect();
            black_box((va, raw, ranges));
            leg_va.free(id);
        },
        || {
            let (id, va) = fast_va.alloc(SharedVaKind::ReadWindow, 256 << 20).unwrap();
            let raw = policy.encode_array().unwrap();
            fast_va.active_ranges_into(&mut va_ranges);
            black_box((va, raw, va_ranges.as_slice()));
            fast_va.free(id);
        },
    );
}
