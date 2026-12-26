use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use cranos_runtime::brightness::{Answer, LOWEST, PAUSE_NS};
use cranos_runtime::controller_input_policy::{
    AppControlProfile, AppId, ButtonRemapTable, ControllerInputEngine, StickCalibration,
    run_selftest as run_controller_selftest,
};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    AppEntryJsonView, BlockBackendKind, BrightnessTickOutcome, CARD_TEST_START_IMAGE_PATH,
    ControllerPolicyView, PrintSpoolKernelView, Ps2ControllerDecoder, Ps2DecodeEvent,
    VrStreamPolicyView, apply_brightness_answer, clamp_brightness_percent,
    compute_linux_base_identity, compute_linux_base_identity_async, compute_raw_sector_read,
    is_field_reply_changed, next_brightness_poll_ns, next_terminal_overflow, parse_wake_surface_id,
    populate_linux_base_cookie, press_field_key, ps2_resume_ctrl_byte, resolve_block_target,
    sorted_keys_contains, sync_brightness_dark_mode, tail_serial_bytes,
    validate_linux_base_checkpoint, write_app_entries_list_json, write_app_entry_json,
    write_block_disk_name_into, write_card_test_cmdline_into, write_card_test_summary_into,
    write_controller_policy_json, write_controller_selftest_json, write_dnd_policy_json,
    write_dnd_selftest_json, write_icon_filename_into, write_kept_cards_text_into,
    write_missing_key_error_into, write_print_spool_policy_json, write_print_spool_selftest_json,
    write_program_icon_name_into, write_usb_net_status_json, write_vr_stream_policy_json,
    write_vr_stream_selftest_json,
};
use cranos_runtime::keyboard::{Ps2Light, ps2_usage};
use cranos_runtime::linux_base::{KEY as LINUX_BASE_KEY, ready as linux_base_ready};
use cranos_runtime::notification_dnd_policy::{
    AlertUrgency, IncomingNotification, NotificationDndEngine, NotificationOrigin,
    run_selftest as run_dnd_selftest,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_json_escape_strict};
use cranos_runtime::print_spool_policy::{
    DEFAULT_MAX_JOBS_PER_SUBMITTER, DEFAULT_MAX_PAGES_PER_JOB, DEFAULT_MAX_PAYLOAD_KIB,
    MAX_COPIES_PER_JOB, MAX_SPOOL_JOBS, PRINT_POLICY_VERSION, PrintSpoolPolicyConfig,
    PrintSpoolSelftestReport, run_selftest as run_print_selftest,
};
use cranos_runtime::text_edit::{EditKey, History, Reply, Rules, TextEdit};
use cranos_runtime::usb_ncm::UsbNetStats;
use cranos_runtime::vm_snapshot::{
    PlatformSnapshot, SNAPSHOT_COOKIE_VERSION_V2, SnapshotCookie, SnapshotManifest, VcpuSnapshot,
    VirtioDevSnapshot,
};
use cranos_runtime::vr_stream_policy::{
    AdaptiveStreamController, POLICY_WIRE_BYTES, PlayspaceMode, TARGET_120HZ_MTP_US,
    TransportArbiter, TransportHealth, VrPlayspaceCalibration, VrRecommendedProfile,
    VrTransportKind, run_selftest as run_vr_selftest,
};

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    // Pre-touch every TLS slot while tracking is off so lazy TLS initialization cannot count.
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|r| r.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

#[derive(Clone, Debug)]
enum RefJson {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    Str(String),
    Arr(Vec<RefJson>),
    Obj(BTreeMap<&'static str, RefJson>),
}

impl RefJson {
    fn encode(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::U64(n) => out.push_str(&n.to_string()),
            Self::I64(n) => out.push_str(&n.to_string()),
            Self::Str(s) => {
                out.push('"');
                push_json_escape_strict(out, s);
                out.push('"');
            }
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    item.encode(out);
                }
                out.push(']');
            }
            Self::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_json_escape_strict(out, k);
                    out.push_str("\":");
                    v.encode(out);
                }
                out.push('}');
            }
        }
    }

    fn to_line_string(&self) -> String {
        let mut s = String::new();
        self.encode(&mut s);
        s.push('\n');
        s
    }
}

fn ref_obj(pairs: impl IntoIterator<Item = (&'static str, RefJson)>) -> RefJson {
    RefJson::Obj(pairs.into_iter().collect())
}

fn drive_ready<T>(fut: impl core::future::Future<Output = T>) -> T {
    let mut fut = core::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..10_000 {
        if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return val;
        }
    }
    panic!("async future did not complete cleanly");
}

#[test]
fn bit_exact_parity_across_all_14_kernel_tail_modules() {
    // 1. notification_dnd_policy (byte-for-byte parity with BTreeMap-ordered serde_json)
    let mut dnd_eng = NotificationDndEngine::default();
    dnd_eng.context_mut().vr_streaming_active = true;
    dnd_eng.mute_sender("noisy-app").unwrap();
    let _ = dnd_eng.evaluate(&IncomingNotification {
        timestamp_us: 1_000,
        origin: NotificationOrigin::Container { container_id: 2 },
        sender_id: "chat",
        collapse_key: "c1",
        title: "Ping",
        body: "Secret",
        urgency: AlertUrgency::Normal,
    });
    let dnd_rep = run_dnd_selftest();
    let mut dnd_selftest_ref_obj = ref_obj([
        ("passed", RefJson::Bool(dnd_rep.passed)),
        (
            "vr_fullscreen_suppression_passed",
            RefJson::Bool(dnd_rep.vr_fullscreen_suppression_passed),
        ),
        (
            "spoof_guard_passed",
            RefJson::Bool(dnd_rep.spoof_guard_passed),
        ),
        ("redaction_passed", RefJson::Bool(dnd_rep.redaction_passed)),
        (
            "spam_coalesce_passed",
            RefJson::Bool(dnd_rep.spam_coalesce_passed),
        ),
        (
            "privacy_guard_passed",
            RefJson::Bool(dnd_rep.privacy_guard_passed),
        ),
        (
            "persistence_passed",
            RefJson::Bool(dnd_rep.persistence_passed),
        ),
    ]);
    let dnd_selftest_ref = ref_obj([
        ("ok", RefJson::Bool(dnd_rep.passed)),
        ("report", dnd_selftest_ref_obj.clone()),
    ])
    .to_line_string();
    let mut dnd_selftest_got = String::new();
    write_dnd_selftest_json(&mut dnd_selftest_got, &dnd_rep);
    assert_eq!(dnd_selftest_got, dnd_selftest_ref);

    let ctx = dnd_eng.context();
    let priv_snap = dnd_eng.privacy().snapshot();
    let inbox = dnd_eng.inbox_summary();
    let quota = dnd_eng.quota_config();
    let dnd_policy_ref = ref_obj([
        ("ok", RefJson::Bool(true)),
        (
            "policy_wire_bytes",
            RefJson::U64(cranos_runtime::notification_dnd_policy::DND_POLICY_WIRE_BYTES as u64),
        ),
        (
            "effective_mode",
            RefJson::Str(String::from(dnd_eng.effective_mode().as_str())),
        ),
        (
            "context",
            ref_obj([
                (
                    "manual_mode",
                    RefJson::Str(String::from(ctx.manual_mode.as_str())),
                ),
                (
                    "auto_dnd_on_vr_or_fullscreen",
                    RefJson::Bool(ctx.auto_dnd_on_vr_or_fullscreen),
                ),
                (
                    "vr_streaming_active",
                    RefJson::Bool(ctx.vr_streaming_active),
                ),
                (
                    "fullscreen_direct_scanout",
                    RefJson::Bool(ctx.fullscreen_direct_scanout),
                ),
                (
                    "screen_sharing_active",
                    RefJson::Bool(ctx.screen_sharing_active),
                ),
                ("lock_screen_active", RefJson::Bool(ctx.lock_screen_active)),
                (
                    "redact_on_lock_screen",
                    RefJson::Bool(ctx.redact_on_lock_screen),
                ),
                (
                    "redact_on_presentation",
                    RefJson::Bool(ctx.redact_on_presentation),
                ),
                (
                    "redact_during_vr_mirror",
                    RefJson::Bool(ctx.redact_during_vr_mirror),
                ),
                (
                    "quiet_hours",
                    ref_obj([
                        ("enabled", RefJson::Bool(ctx.quiet_hours.enabled)),
                        (
                            "start_minute_of_day",
                            RefJson::U64(u64::from(ctx.quiet_hours.start_minute_of_day)),
                        ),
                        (
                            "end_minute_of_day",
                            RefJson::U64(u64::from(ctx.quiet_hours.end_minute_of_day)),
                        ),
                    ]),
                ),
            ]),
        ),
        (
            "quota",
            ref_obj([
                ("burst_tokens", RefJson::U64(u64::from(quota.burst_tokens))),
                ("refill_interval_us", RefJson::U64(quota.refill_interval_us)),
            ]),
        ),
        (
            "muted_count",
            RefJson::U64(dnd_eng.muted_sender_hashes().len() as u64),
        ),
        (
            "inbox",
            ref_obj([
                ("count", RefJson::U64(inbox.count as u64)),
                ("coalesced_updates", RefJson::U64(inbox.coalesced_updates)),
                ("evicted_oldest", RefJson::U64(inbox.evicted_oldest)),
            ]),
        ),
        (
            "privacy",
            ref_obj([
                ("camera_active", RefJson::Bool(priv_snap.camera_active)),
                (
                    "microphone_active",
                    RefJson::Bool(priv_snap.microphone_active),
                ),
                (
                    "screen_capture_active",
                    RefJson::Bool(priv_snap.screen_capture_active),
                ),
                (
                    "remote_vnc_active",
                    RefJson::Bool(priv_snap.remote_vnc_active),
                ),
                (
                    "vr_mirror_active",
                    RefJson::Bool(priv_snap.vr_mirror_active),
                ),
                (
                    "active_lease_count",
                    RefJson::U64(u64::from(priv_snap.active_lease_count)),
                ),
                (
                    "unauthorized_clear_attempts",
                    RefJson::U64(priv_snap.unauthorized_clear_attempts),
                ),
            ]),
        ),
        (
            "counters",
            ref_obj([
                ("total_evaluated", RefJson::U64(dnd_eng.total_evaluated())),
                ("shown_banners", RefJson::U64(dnd_eng.shown_banners())),
                ("redacted_banners", RefJson::U64(dnd_eng.redacted_banners())),
                ("queued_silently", RefJson::U64(dnd_eng.queued_silently())),
                (
                    "dropped_rate_limited",
                    RefJson::U64(dnd_eng.dropped_rate_limited()),
                ),
                ("suppressed_muted", RefJson::U64(dnd_eng.suppressed_muted())),
                (
                    "spoof_attempts_blocked",
                    RefJson::U64(dnd_eng.spoof_attempts_blocked()),
                ),
                (
                    "critical_hardware_delivered",
                    RefJson::U64(dnd_eng.critical_hardware_delivered()),
                ),
            ]),
        ),
        ("selftest_runs", RefJson::U64(3)),
        (
            "last_selftest",
            std::mem::replace(&mut dnd_selftest_ref_obj, RefJson::Null),
        ),
    ])
    .to_line_string();
    let mut dnd_policy_got = String::new();
    write_dnd_policy_json(&mut dnd_policy_got, &dnd_eng, 3, Some(&dnd_rep));
    assert_eq!(dnd_policy_got, dnd_policy_ref);

    // 2. print_spool_policy
    let mut print_rep = run_print_selftest();
    print_rep.detail = String::from("ok \"quoted\" \\ slash\nline2");
    let print_selftest_ref = format!("{}\n", print_rep.to_json());
    let mut print_selftest_got = String::new();
    write_print_spool_selftest_json(&mut print_selftest_got, &print_rep);
    assert_eq!(print_selftest_got, print_selftest_ref);

    let print_cfg = PrintSpoolPolicyConfig {
        generation: 1,
        default_target_id: 1,
        require_confirm_for_physical_print: true,
        block_lan_on_airgap: true,
        redact_titles_on_lock: true,
        max_pages_per_job: DEFAULT_MAX_PAGES_PER_JOB,
        max_payload_kib: DEFAULT_MAX_PAYLOAD_KIB,
        max_jobs_per_submitter: DEFAULT_MAX_JOBS_PER_SUBMITTER,
        max_copies: MAX_COPIES_PER_JOB,
    };
    let print_policy_ref = ref_obj([
        ("ok", RefJson::Bool(true)),
        ("queries", RefJson::U64(7)),
        (
            "codec",
            ref_obj([
                ("magic", RefJson::Str(String::from("CRNPRN01"))),
                ("version", RefJson::U64(u64::from(PRINT_POLICY_VERSION))),
                ("generation", RefJson::U64(print_cfg.generation)),
            ]),
        ),
        (
            "policy",
            ref_obj([
                (
                    "default_target_id",
                    RefJson::U64(u64::from(print_cfg.default_target_id)),
                ),
                (
                    "require_confirm_for_physical_print",
                    RefJson::Bool(print_cfg.require_confirm_for_physical_print),
                ),
                (
                    "block_lan_on_airgap",
                    RefJson::Bool(print_cfg.block_lan_on_airgap),
                ),
                (
                    "redact_titles_on_lock",
                    RefJson::Bool(print_cfg.redact_titles_on_lock),
                ),
                (
                    "max_pages_per_job",
                    RefJson::U64(u64::from(print_cfg.max_pages_per_job)),
                ),
                (
                    "max_payload_kib",
                    RefJson::U64(u64::from(print_cfg.max_payload_kib)),
                ),
                (
                    "max_jobs_per_submitter",
                    RefJson::U64(print_cfg.max_jobs_per_submitter as u64),
                ),
                ("max_copies", RefJson::U64(u64::from(print_cfg.max_copies))),
                ("spool_ring_capacity", RefJson::U64(MAX_SPOOL_JOBS as u64)),
            ]),
        ),
        (
            "portal_guards",
            ref_obj([
                ("container_physical_confirm_mandatory", RefJson::Bool(true)),
                ("cross_container_job_isolation", RefJson::Bool(true)),
                ("offline_pdf_export_available", RefJson::Bool(true)),
                ("executable_magic_blocked", RefJson::Bool(true)),
            ]),
        ),
        (
            "live_environment",
            ref_obj([
                ("lock_screen_active", RefJson::Bool(true)),
                ("airgap_enabled", RefJson::Bool(true)),
                ("lan_ipp_blocked", RefJson::Bool(true)),
                ("physical_dispatch_paused", RefJson::Bool(true)),
                ("job_titles_redacted", RefJson::Bool(true)),
            ]),
        ),
        (
            "last_selftest",
            ref_obj([
                ("passed", RefJson::Bool(print_rep.passed)),
                (
                    "airgap_lan_block_verified",
                    RefJson::Bool(print_rep.airgap_lan_block_verified),
                ),
                (
                    "physical_confirm_and_isolation_verified",
                    RefJson::Bool(print_rep.physical_confirm_and_isolation_verified),
                ),
                (
                    "quota_and_payload_guard_verified",
                    RefJson::Bool(print_rep.quota_and_payload_guard_verified),
                ),
                (
                    "title_sanitize_and_lock_redact_verified",
                    RefJson::Bool(print_rep.title_sanitize_and_lock_redact_verified),
                ),
                (
                    "codec_crc_verified",
                    RefJson::Bool(print_rep.codec_crc_verified),
                ),
                ("detail", RefJson::Str(print_rep.detail.clone())),
            ]),
        ),
    ])
    .to_line_string();
    let mut print_policy_got = String::new();
    write_print_spool_policy_json(
        &mut print_policy_got,
        &PrintSpoolKernelView {
            queries: 7,
            policy: &print_cfg,
            lock_screen_active: true,
            airgap_enabled: true,
            last_selftest: Some(&print_rep),
        },
    );
    assert_eq!(print_policy_got, print_policy_ref);

    // 3. vr_stream_policy
    let mut vr_arb = TransportArbiter::default();
    vr_arb.update_health(TransportHealth {
        kind: VrTransportKind::UsbTunnel,
        connected: true,
        rtt_us: 1_200,
        jitter_us: 150,
        loss_ppm: 0,
        throughput_kbps: 240_000,
        last_heartbeat_us: 1_000_000,
    });
    let _ = vr_arb.evaluate(1_000_000);
    let vr_prof = VrRecommendedProfile::default();
    let vr_ctrl =
        AdaptiveStreamController::new(vr_prof.refresh_hz, 30_000, vr_prof.target_bitrate_kbps);
    let vr_ad = vr_ctrl.snapshot();
    let mut vr_cal = VrPlayspaceCalibration::default();
    let _ = vr_cal.apply_head_floor_reading(PlayspaceMode::Standing, 150, -25);
    let vr_rep = run_vr_selftest();
    let vr_rep_ref_obj = ref_obj([
        ("passed", RefJson::Bool(vr_rep.passed)),
        ("failover_passed", RefJson::Bool(vr_rep.failover_passed)),
        ("auto_tuner_passed", RefJson::Bool(vr_rep.auto_tuner_passed)),
        (
            "adaptive_120hz_passed",
            RefJson::Bool(vr_rep.adaptive_120hz_passed),
        ),
        (
            "calibration_guard_passed",
            RefJson::Bool(vr_rep.calibration_guard_passed),
        ),
        (
            "persistence_passed",
            RefJson::Bool(vr_rep.persistence_passed),
        ),
        ("p99_mtp_us", RefJson::U64(vr_rep.p99_mtp_us)),
    ]);
    let vr_selftest_ref = ref_obj([
        ("ok", RefJson::Bool(vr_rep.passed)),
        ("report", vr_rep_ref_obj.clone()),
    ])
    .to_line_string();
    let mut vr_selftest_got = String::new();
    write_vr_stream_selftest_json(&mut vr_selftest_got, &vr_rep);
    assert_eq!(vr_selftest_got, vr_selftest_ref);

    let vr_policy_ref = ref_obj([
        ("ok", RefJson::Bool(true)),
        ("policy_wire_bytes", RefJson::U64(POLICY_WIRE_BYTES as u64)),
        (
            "transport",
            ref_obj([
                (
                    "active",
                    vr_arb
                        .active_transport()
                        .map_or(RefJson::Null, |k| RefJson::Str(String::from(k.as_str()))),
                ),
                (
                    "user_preferred",
                    vr_arb
                        .user_preference()
                        .map_or(RefJson::Null, |k| RefJson::Str(String::from(k.as_str()))),
                ),
                ("failover_count", RefJson::U64(vr_arb.failover_count())),
            ]),
        ),
        (
            "recommended_profile",
            ref_obj([
                ("refresh_hz", RefJson::U64(u64::from(vr_prof.refresh_hz))),
                (
                    "resolution_scale_pct",
                    RefJson::U64(u64::from(vr_prof.resolution_scale_pct)),
                ),
                ("codec", RefJson::Str(String::from(vr_prof.codec.as_str()))),
                (
                    "target_bitrate_kbps",
                    RefJson::U64(u64::from(vr_prof.target_bitrate_kbps)),
                ),
                ("sliced_encoding", RefJson::Bool(vr_prof.sliced_encoding)),
                (
                    "safety_margin_pct",
                    RefJson::U64(u64::from(vr_prof.safety_margin_pct)),
                ),
            ]),
        ),
        (
            "adaptive",
            ref_obj([
                ("bitrate_kbps", RefJson::U64(u64::from(vr_ad.bitrate_kbps))),
                (
                    "reprojection",
                    RefJson::Str(String::from(vr_ad.reprojection.as_str())),
                ),
                ("sample_count", RefJson::U64(vr_ad.sample_count as u64)),
                ("p50_mtp_us", RefJson::U64(vr_ad.p50_mtp_us)),
                ("p95_mtp_us", RefJson::U64(vr_ad.p95_mtp_us)),
                ("p99_mtp_us", RefJson::U64(vr_ad.p99_mtp_us)),
                ("max_mtp_us", RefJson::U64(vr_ad.max_mtp_us)),
                ("mtp_budget_target_us", RefJson::U64(TARGET_120HZ_MTP_US)),
                ("mtp_budget_passed", RefJson::Bool(vr_ad.mtp_budget_passed)),
                ("backoffs", RefJson::U64(vr_ad.backoffs)),
                ("recoveries", RefJson::U64(vr_ad.recoveries)),
                ("asw_transitions", RefJson::U64(vr_ad.asw_transitions)),
            ]),
        ),
        (
            "calibration",
            ref_obj([
                ("mode", RefJson::Str(String::from(vr_cal.mode().as_str()))),
                (
                    "eye_height_mm",
                    RefJson::U64(u64::from(vr_cal.eye_height_mm())),
                ),
                ("floor_y_mm", RefJson::I64(i64::from(vr_cal.floor_y_mm()))),
                (
                    "last_valid_standing_mm",
                    RefJson::U64(u64::from(vr_cal.last_valid_standing_mm())),
                ),
                (
                    "last_valid_seated_mm",
                    RefJson::U64(u64::from(vr_cal.last_valid_seated_mm())),
                ),
                ("guard_triggers", RefJson::U64(vr_cal.guard_triggers())),
                (
                    "last_warning",
                    vr_cal
                        .last_warning()
                        .map_or(RefJson::Null, |w| RefJson::Str(String::from(w))),
                ),
            ]),
        ),
        ("last_selftest", vr_rep_ref_obj),
    ])
    .to_line_string();
    let mut vr_policy_got = String::new();
    write_vr_stream_policy_json(
        &mut vr_policy_got,
        &VrStreamPolicyView {
            active_transport: vr_arb.active_transport().map(|k| k.as_str()),
            user_preferred: vr_arb.user_preference().map(|k| k.as_str()),
            failover_count: vr_arb.failover_count(),
            profile: &vr_prof,
            adaptive: &vr_ad,
            calibration_mode: vr_cal.mode().as_str(),
            eye_height_mm: vr_cal.eye_height_mm(),
            floor_y_mm: vr_cal.floor_y_mm(),
            last_valid_standing_mm: vr_cal.last_valid_standing_mm(),
            last_valid_seated_mm: vr_cal.last_valid_seated_mm(),
            guard_triggers: vr_cal.guard_triggers(),
            last_warning: vr_cal.last_warning(),
            last_selftest: Some(&vr_rep),
        },
    );
    assert_eq!(vr_policy_got, vr_policy_ref);

    // 4. controller_input_policy
    let mut ctl_eng = ControllerInputEngine::default();
    let stick_neg = StickCalibration {
        center_bias_x: -42,
        center_bias_y: 17,
        ..Default::default()
    };
    ctl_eng.set_default_stick(stick_neg).unwrap();
    ctl_eng
        .set_app_profile(AppControlProfile {
            app_id: AppId(42),
            stick: stick_neg,
            remap: ButtonRemapTable::identity(),
        })
        .unwrap();
    let ctl_rep = run_controller_selftest();
    let ctl_rep_ref = ref_obj([
        ("passed", RefJson::Bool(ctl_rep.passed)),
        (
            "deadzone_curves_passed",
            RefJson::Bool(ctl_rep.deadzone_curves_passed),
        ),
        (
            "vr_pointer_passed",
            RefJson::Bool(ctl_rep.vr_pointer_passed),
        ),
        (
            "remap_no_stuck_passed",
            RefJson::Bool(ctl_rep.remap_no_stuck_passed),
        ),
        (
            "haptics_safety_passed",
            RefJson::Bool(ctl_rep.haptics_safety_passed),
        ),
        (
            "persistence_passed",
            RefJson::Bool(ctl_rep.persistence_passed),
        ),
    ]);
    let ctl_selftest_ref = ref_obj([
        ("ok", RefJson::Bool(ctl_rep.passed)),
        ("report", ctl_rep_ref.clone()),
    ])
    .to_line_string();
    let mut ctl_selftest_got = String::new();
    write_controller_selftest_json(&mut ctl_selftest_got, &ctl_rep);
    assert_eq!(ctl_selftest_got, ctl_selftest_ref);

    let mut profs = [None; 8];
    let prof_cnt = ctl_eng.copy_app_profiles(&mut profs);
    let stick = ctl_eng.default_stick();
    let haptics = ctl_eng.default_haptics();
    let pointer = *ctl_eng.pointer_arbitrator();
    let ctl_policy_ref = ref_obj([
        ("ok", RefJson::Bool(true)),
        (
            "policy_wire_bytes",
            RefJson::U64(
                cranos_runtime::controller_input_policy::CONTROLLER_POLICY_WIRE_BYTES as u64,
            ),
        ),
        (
            "stick_calibration",
            ref_obj([
                (
                    "inner_deadzone_permille",
                    RefJson::U64(u64::from(stick.inner_deadzone_permille)),
                ),
                (
                    "outer_saturation_permille",
                    RefJson::U64(u64::from(stick.outer_saturation_permille)),
                ),
                (
                    "center_bias_x",
                    RefJson::I64(i64::from(stick.center_bias_x)),
                ),
                (
                    "center_bias_y",
                    RefJson::I64(i64::from(stick.center_bias_y)),
                ),
                (
                    "axial_clamp_permille",
                    RefJson::U64(u64::from(stick.axial_clamp_permille)),
                ),
                ("curve", RefJson::Str(String::from(stick.curve.as_str()))),
            ]),
        ),
        (
            "vr_pointer",
            ref_obj([
                (
                    "hand_preference",
                    RefJson::Str(String::from(pointer.preference().as_str())),
                ),
                (
                    "handoff_dwell_ms",
                    RefJson::U64(u64::from(pointer.handoff_dwell_ms())),
                ),
            ]),
        ),
        (
            "haptics_safety",
            ref_obj([
                ("enabled", RefJson::Bool(haptics.enabled)),
                (
                    "max_intensity_permille",
                    RefJson::U64(u64::from(haptics.max_intensity_permille)),
                ),
                (
                    "max_pulse_ms",
                    RefJson::U64(u64::from(haptics.max_pulse_ms)),
                ),
                (
                    "duty_window_ms",
                    RefJson::U64(u64::from(haptics.duty_window_ms)),
                ),
                (
                    "max_active_ms_per_window",
                    RefJson::U64(u64::from(haptics.max_active_ms_per_window)),
                ),
                (
                    "low_battery_threshold_pct",
                    RefJson::U64(u64::from(haptics.low_battery_threshold_pct)),
                ),
            ]),
        ),
        ("app_profile_ids", RefJson::Arr(vec![RefJson::U64(42)])),
        (
            "telemetry",
            ref_obj([
                (
                    "registered_controllers",
                    RefJson::U64(ctl_eng.controller_count() as u64),
                ),
                ("frames_processed", RefJson::U64(ctl_eng.frames_processed())),
                (
                    "stuck_buttons_flushed",
                    RefJson::U64(ctl_eng.stuck_buttons_flushed()),
                ),
                (
                    "emergency_haptics_stops",
                    RefJson::U64(ctl_eng.total_emergency_haptics_stops()),
                ),
            ]),
        ),
        ("selftest_runs", RefJson::U64(9)),
        ("last_selftest", ctl_rep_ref),
    ])
    .to_line_string();
    let mut ctl_policy_got = String::new();
    write_controller_policy_json(
        &mut ctl_policy_got,
        &ControllerPolicyView {
            stick: &stick,
            hand_preference: pointer.preference().as_str(),
            handoff_dwell_ms: pointer.handoff_dwell_ms(),
            haptics: &haptics,
            app_profiles: &profs[..prof_cnt],
            registered_controllers: ctl_eng.controller_count(),
            frames_processed: ctl_eng.frames_processed(),
            stuck_buttons_flushed: ctl_eng.stuck_buttons_flushed(),
            emergency_haptics_stops: ctl_eng.total_emergency_haptics_stops(),
            selftest_runs: 9,
            last_selftest: Some(&ctl_rep),
        },
    );
    assert_eq!(ctl_policy_got, ctl_policy_ref);

    // 5. net::usb status JSON
    let usb_stats = UsbNetStats {
        link_up: true,
        vendor: 0x004A,
        product: 0xBEEF,
        mac: [0x02, 0x0F, 0xA0, 0x11, 0xFF, 0x00],
        leased: true,
        rx_frames: 123_456,
        tx_frames: 654_321,
        rx_dropped: 2,
        tx_dropped: 3,
        tx_queue_drops: 4,
        tx_peak_queued: 19,
        rx_errors: 1,
    };
    let usb_ref = format!(
        r#"{{"link_up":{},"vendor":"{:04x}","product":"{:04x}","mac":"{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}","leased":{},"rx_frames":{},"tx_frames":{},"rx_dropped":{},"tx_dropped":{},"tx_queue_drops":{},"tx_peak_queued":{},"rx_errors":{}}}"#,
        usb_stats.link_up,
        usb_stats.vendor,
        usb_stats.product,
        usb_stats.mac[0],
        usb_stats.mac[1],
        usb_stats.mac[2],
        usb_stats.mac[3],
        usb_stats.mac[4],
        usb_stats.mac[5],
        usb_stats.leased,
        usb_stats.rx_frames,
        usb_stats.tx_frames,
        usb_stats.rx_dropped,
        usb_stats.tx_dropped,
        usb_stats.tx_queue_drops,
        usb_stats.tx_peak_queued,
        usb_stats.rx_errors,
    );
    let mut usb_got = String::new();
    write_usb_net_status_json(&mut usb_got, &usb_stats);
    assert_eq!(usb_got, usb_ref);

    // 6. applications entry + list + missing key error
    let ctrls = vec![String::from("play\npause"), String::from("mute\"\\test")];
    let app_view = AppEntryJsonView {
        handle: 9,
        run: 77,
        surface: 33,
        name: "App\t\"X\"\\Y",
        kind: "linux",
        pinned: true,
        controls: &ctrls,
    };
    let loose_escape = |s: &str| {
        let mut out = String::new();
        push_json_escape_loose(&mut out, s);
        out
    };
    let app_ctrls_ref = ctrls
        .iter()
        .map(|c| format!("\"{}\"", loose_escape(c)))
        .collect::<Vec<_>>()
        .join(",");
    let app_ref = format!(
        r#"{{"handle":{},"run":{},"surface":{},"name":"{}","kind":"{}","pinned":{},"controls":[{}]}}"#,
        app_view.handle,
        app_view.run,
        app_view.surface,
        loose_escape(app_view.name),
        app_view.kind,
        app_view.pinned,
        app_ctrls_ref
    );
    let mut app_got = String::new();
    write_app_entry_json(&mut app_got, &app_view);
    assert_eq!(app_got, app_ref);
    let mut list_got = String::new();
    write_app_entries_list_json(&mut list_got, [app_view, app_view].into_iter());
    assert_eq!(list_got, format!("[{app_ref},{app_ref}]"));
    let mut err_got = String::new();
    write_missing_key_error_into("handle", &mut err_got);
    assert_eq!(err_got, "missing handle");

    // 7. kept_cards notice + wake parser
    let mut kept_out = String::new();
    assert!(!write_kept_cards_text_into(
        std::iter::empty::<&str>(),
        &mut kept_out
    ));
    assert!(write_kept_cards_text_into(
        ["Firefox", "Blender"].into_iter(),
        &mut kept_out
    ));
    assert_eq!(
        kept_out,
        "Closed programs keep the graphics card: Firefox, Blender. End them in Settings, Containers & Storage."
    );
    assert_eq!(parse_wake_surface_id("ok surface_id=912"), Some(912));
    assert_eq!(parse_wake_surface_id("err"), None);

    // 8. program_icons formatting + binary search
    let mut icon_f = String::new();
    write_icon_filename_into("editor", &mut icon_f);
    assert_eq!(icon_f, "editor.icon");
    write_program_icon_name_into("office", "editor", &mut icon_f);
    assert_eq!(icon_f, "office/editor");
    let mut sorted_keys = vec![
        (String::from("linux"), String::from("term")),
        (String::from("office"), String::from("calc")),
        (String::from("office"), String::from("editor")),
    ];
    sorted_keys.sort();
    for probe in [
        (String::from("linux"), String::from("term")),
        (String::from("office"), String::from("calc")),
        (String::from("office"), String::from("writer")),
    ] {
        assert_eq!(
            sorted_keys_contains(&sorted_keys, &probe),
            sorted_keys.contains(&probe)
        );
    }

    // 9. block routing, disk naming, sector bounds
    assert_eq!(
        resolve_block_target(0, 2, 1, 2),
        Some((BlockBackendKind::Nvme, 0))
    );
    assert_eq!(
        resolve_block_target(2, 2, 1, 2),
        Some((BlockBackendKind::Sata, 0))
    );
    assert_eq!(
        resolve_block_target(4, 2, 1, 2),
        Some((BlockBackendKind::Usb, 1))
    );
    assert_eq!(resolve_block_target(5, 2, 1, 2), None);
    let mut bname = String::new();
    write_block_disk_name_into(BlockBackendKind::Nvme, 1, &mut bname);
    assert_eq!(bname, "nvme1");
    write_block_disk_name_into(BlockBackendKind::Sata, 0, &mut bname);
    assert_eq!(bname, "sata0");
    write_block_disk_name_into(BlockBackendKind::Usb, 3, &mut bname);
    assert_eq!(bname, "usb3");
    assert_eq!(compute_raw_sector_read(10_000, 512, 10, 0), Ok(None));
    assert_eq!(
        compute_raw_sector_read(100_000, 512, 4, 20_000),
        Ok(Some((2048, 8192 * 512)))
    );

    // 10. card_test cmdline, tail slice, summary parity
    assert_eq!(CARD_TEST_START_IMAGE_PATH, "/EFI/cranos/CRANOSBL.CPO");
    let mut ct_cmd = String::new();
    write_card_test_cmdline_into("console=ttyS0", 3_600_000_000, &mut ct_cmd);
    assert_eq!(ct_cmd, "console=ttyS0 tsc_early_khz=3600000");
    assert_eq!(tail_serial_bytes(b"abcdef", 4), b"cdef");
    let raw_log = b"line1\n\xFFbad\nok";
    let res_err: Result<&str, &str> = Err("timeout");
    let ct_ref = format!(
        "{}\nThe test took 421 ms.\n{}",
        String::from_utf8_lossy(raw_log),
        res_err.map_or_else(|w| format!("no result: {w}"), String::from)
    );
    let mut ct_got = String::new();
    write_card_test_summary_into(raw_log, 421, res_err, &mut ct_got);
    assert_eq!(ct_got, ct_ref);

    // 11. fields press_field_key + flags
    let rules = Rules {
        lines: 1,
        max: 32,
        secret: false,
    };
    let mut f_txt = String::new();
    let mut f_edit = TextEdit::default();
    let mut f_hist = History::default();
    let mut ref_txt = String::new();
    let mut ref_edit = TextEdit::default();
    let mut ref_hist = History::default();
    for k in [
        Some(EditKey::Char('a')),
        Some(EditKey::Char('b')),
        None,
        Some(EditKey::Char('a')), // ctrl+a select all
        Some(EditKey::Char('c')), // ctrl+c copy
    ] {
        let is_ctrl = k == Some(EditKey::Char('a')) || k == Some(EditKey::Char('c'));
        let mut copied_got = String::new();
        let r_got = press_field_key(
            &mut f_txt,
            &mut f_edit,
            &mut f_hist,
            k,
            true,
            false,
            is_ctrl && matches!(k, Some(EditKey::Char('a' | 'c'))),
            rules,
            || None,
            |s| copied_got = String::from(s),
        );
        let is_a_or_c = matches!(k, Some(EditKey::Char('a' | 'c')));
        let r_ref = match k {
            Some(ek) => ref_hist.key(&mut ref_edit, &mut ref_txt, ek, false, is_a_or_c, rules),
            None => ref_hist.paste(&mut ref_edit, &mut ref_txt, "  ", rules),
        };
        assert_eq!(r_got, r_ref);
        assert_eq!(f_txt, ref_txt);
        assert_eq!(f_edit, ref_edit);
    }
    assert!(is_field_reply_changed(&Reply::Changed));
    assert!(!is_field_reply_changed(&Reply::Used));
    assert!(!next_terminal_overflow(true, true, &Reply::Full));
    assert!(next_terminal_overflow(false, false, &Reply::Full));

    // 12. ps2 decoder + resume byte vs legacy logic
    let mut dec = Ps2ControllerDecoder::new();
    let mut leg_mods = 0u8;
    let mut leg_ext = false;
    let mut leg_light = Ps2Light::new();
    for &(aux, b) in &[
        (true, 0x1E),
        (false, 0x2A), // LShift make
        (false, 0x1E), // 'A' make
        (false, 0x9E), // 'A' break
        (false, 0xE0), // extended prefix
        (false, 0x4D), // Right arrow
        (false, 0x00), // overflow
        (false, 0xAA), // LShift break
    ] {
        let ev = dec.process_byte(aux, b);
        let leg_ev = if aux {
            Ps2DecodeEvent::Ignored
        } else if leg_light.answer(b) {
            Ps2DecodeEvent::LightAck
        } else if b == 0x00 || b == 0xFF {
            leg_ext = false;
            Ps2DecodeEvent::KeysLost
        } else if b == 0xE0 {
            leg_ext = true;
            Ps2DecodeEvent::Ignored
        } else {
            let ext = leg_ext;
            leg_ext = false;
            let rel = (b & 0x80) != 0;
            let code = b & 0x7F;
            match ps2_usage(code, ext) {
                Some(u @ 0xE0..=0xE7) => {
                    let bit = 1 << (u - 0xE0);
                    let next = if rel { leg_mods & !bit } else { leg_mods | bit };
                    if next != leg_mods {
                        leg_mods = next;
                        Ps2DecodeEvent::Modifiers(next)
                    } else {
                        Ps2DecodeEvent::Ignored
                    }
                }
                Some(usage) => Ps2DecodeEvent::Key {
                    usage,
                    pressed: !rel,
                },
                None => Ps2DecodeEvent::Ignored,
            }
        };
        assert_eq!(ev, leg_ev);
    }
    for cmd in 0..=255u8 {
        let desired = (cmd | 0x40) & !0x10;
        let expected = (desired != cmd).then_some(desired);
        assert_eq!(ps2_resume_ctrl_byte(cmd), expected);
    }

    // 13. brightness helpers
    assert_eq!(clamp_brightness_percent(0), LOWEST);
    assert_eq!(clamp_brightness_percent(120), 100);
    assert_eq!(next_brightness_poll_ns(1_000), 1_000 + PAUSE_NS);
    let (mut rests, mut pct, mut tgt) = (false, Some(75u8), None);
    sync_brightness_dark_mode(&mut rests, true, pct, &mut tgt);
    assert_eq!((rests, tgt), (true, Some(LOWEST)));
    assert_eq!(
        apply_brightness_answer(Answer::Is(None), true, &mut pct, &mut tgt),
        BrightnessTickOutcome::Updated
    );
    assert_eq!((pct, tgt), (Some(100), Some(LOWEST)));
    assert_eq!(
        apply_brightness_answer(Answer::Silent, false, &mut pct, &mut tgt),
        BrightnessTickOutcome::GpuSilent
    );

    // 14. svm::linux_base sync vs async identity + validation + cookie population
    let big_initrd = vec![0x5Au8; (4 << 20) + 123];
    let sync_id = compute_linux_base_identity(b"kern-v1", &big_initrd, b"tools-v1");
    let async_id = drive_ready(compute_linux_base_identity_async(
        b"kern-v1",
        &big_initrd,
        b"tools-v1",
    ));
    assert_eq!(sync_id, async_id);
    let mut manifest = SnapshotManifest {
        name: LINUX_BASE_KEY.into(),
        mem_mib: 2048,
        tsc_hz: 3_000_000_000,
        vcpus: vec![VcpuSnapshot::default(); 2],
        device: Default::default(),
        chunks: vec![],
        platform: Some(PlatformSnapshot {
            app_key: LINUX_BASE_KEY.into(),
            cookie_gpa: 0x1000,
            smp_vcpus: vec![Default::default(); 2],
            image: sync_id,
            ..Default::default()
        }),
    };
    assert_eq!(
        validate_linux_base_checkpoint(
            &manifest,
            SNAPSHOT_COOKIE_VERSION_V2,
            LINUX_BASE_KEY,
            sync_id,
            2048,
            2
        ),
        linux_base_ready(&manifest, SNAPSHOT_COOKIE_VERSION_V2)
    );
    manifest.vcpus.pop();
    assert!(!validate_linux_base_checkpoint(
        &manifest,
        SNAPSHOT_COOKIE_VERSION_V2,
        LINUX_BASE_KEY,
        sync_id,
        2048,
        2
    ));
    let mut cookie = SnapshotCookie::default();
    let mut ctr = 10u64;
    populate_linux_base_cookie(&mut cookie, 4, 3, || {
        ctr += 1;
        Some(ctr)
    })
    .unwrap();
    assert_eq!(cookie.flags, 0b111);
    assert_eq!(cookie.rng64, [11, 12, 13, 14]);
}

#[test]
fn zero_alloc_steady_state_all_14_kernel_tail_helpers() {
    let mut str_buf = String::with_capacity(4096);

    // 1..4 JSON streamers
    let dnd = NotificationDndEngine::default();
    let dnd_rep = run_dnd_selftest();
    let print_cfg = PrintSpoolPolicyConfig {
        generation: 1,
        default_target_id: 1,
        require_confirm_for_physical_print: true,
        block_lan_on_airgap: true,
        redact_titles_on_lock: true,
        max_pages_per_job: DEFAULT_MAX_PAGES_PER_JOB,
        max_payload_kib: DEFAULT_MAX_PAYLOAD_KIB,
        max_jobs_per_submitter: DEFAULT_MAX_JOBS_PER_SUBMITTER,
        max_copies: MAX_COPIES_PER_JOB,
    };
    let print_rep = PrintSpoolSelftestReport {
        passed: true,
        airgap_lan_block_verified: true,
        physical_confirm_and_isolation_verified: true,
        quota_and_payload_guard_verified: true,
        title_sanitize_and_lock_redact_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok"),
    };
    let print_view = PrintSpoolKernelView {
        queries: 1,
        policy: &print_cfg,
        lock_screen_active: false,
        airgap_enabled: false,
        last_selftest: Some(&print_rep),
    };
    let vr_prof = VrRecommendedProfile::default();
    let vr_ad = AdaptiveStreamController::new(120, 30_000, 120_000).snapshot();
    let vr_rep = run_vr_selftest();
    let vr_view = VrStreamPolicyView {
        active_transport: Some("usb_ncm"),
        user_preferred: Some("usb_ncm"),
        failover_count: 1,
        profile: &vr_prof,
        adaptive: &vr_ad,
        calibration_mode: "standing",
        eye_height_mm: 1650,
        floor_y_mm: 0,
        last_valid_standing_mm: 1650,
        last_valid_seated_mm: 1200,
        guard_triggers: 0,
        last_warning: None,
        last_selftest: Some(&vr_rep),
    };
    let ctl = ControllerInputEngine::default();
    let stick = ctl.default_stick();
    let haptics = ctl.default_haptics();
    let ctl_rep = run_controller_selftest();
    let ctl_profs = [Some(AppControlProfile {
        app_id: AppId(9),
        stick,
        remap: ButtonRemapTable::identity(),
    })];
    let ctl_view = ControllerPolicyView {
        stick: &stick,
        hand_preference: "right",
        handoff_dwell_ms: 400,
        haptics: &haptics,
        app_profiles: &ctl_profs,
        registered_controllers: 1,
        frames_processed: 500,
        stuck_buttons_flushed: 0,
        emergency_haptics_stops: 0,
        selftest_runs: 2,
        last_selftest: Some(&ctl_rep),
    };
    let usb_stats = UsbNetStats {
        link_up: true,
        vendor: 0x2833,
        product: 0x0186,
        mac: [2, 1, 2, 3, 4, 5],
        leased: true,
        rx_frames: 10,
        tx_frames: 20,
        rx_dropped: 0,
        tx_dropped: 0,
        tx_queue_drops: 0,
        tx_peak_queued: 4,
        rx_errors: 0,
    };
    let ctrls = [String::from("open"), String::from("quit")];
    let app_view = AppEntryJsonView {
        handle: 1,
        run: 2,
        surface: 3,
        name: "Terminal",
        kind: "linux",
        pinned: true,
        controls: &ctrls,
    };
    let sorted_keys = [
        (String::from("linux"), String::from("calc")),
        (String::from("linux"), String::from("editor")),
        (String::from("office"), String::from("writer")),
    ];
    let probe_key = (String::from("linux"), String::from("editor"));

    let rules = Rules {
        lines: 1,
        max: 64,
        secret: false,
    };
    let mut fld_txt = String::with_capacity(64);
    fld_txt.push_str("abc");
    let mut fld_edit = TextEdit::at_end(&fld_txt);
    let mut fld_hist = History::default();
    let _ = press_field_key(
        &mut fld_txt,
        &mut fld_edit,
        &mut fld_hist,
        Some(EditKey::Left),
        false,
        false,
        false,
        rules,
        || None,
        |_| {},
    );
    let mut dec = Ps2ControllerDecoder::new();
    let mut rests = false;
    let mut pct = Some(60u8);
    let mut tgt = None;
    let mut cookie = SnapshotCookie::default();
    let mut rng_seq = 1u64;

    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..1_000usize {
            str_buf.clear();
            write_dnd_policy_json(&mut str_buf, &dnd, i as u64, Some(&dnd_rep));
            str_buf.clear();
            write_dnd_selftest_json(&mut str_buf, &dnd_rep);
            str_buf.clear();
            write_print_spool_policy_json(&mut str_buf, &print_view);
            str_buf.clear();
            write_print_spool_selftest_json(&mut str_buf, &print_rep);
            str_buf.clear();
            write_vr_stream_policy_json(&mut str_buf, &vr_view);
            str_buf.clear();
            write_vr_stream_selftest_json(&mut str_buf, &vr_rep);
            str_buf.clear();
            write_controller_policy_json(&mut str_buf, &ctl_view);
            str_buf.clear();
            write_controller_selftest_json(&mut str_buf, &ctl_rep);
            str_buf.clear();
            write_usb_net_status_json(&mut str_buf, &usb_stats);
            str_buf.clear();
            write_app_entry_json(&mut str_buf, &app_view);
            str_buf.clear();
            write_app_entries_list_json(&mut str_buf, [app_view].into_iter());
            write_missing_key_error_into("handle", &mut str_buf);
            let _ = write_kept_cards_text_into(["Chrome", "Calc"].into_iter(), &mut str_buf);
            let _ = black_box(parse_wake_surface_id("ok surface_id=77"));
            write_icon_filename_into("calc", &mut str_buf);
            write_program_icon_name_into("office", "calc", &mut str_buf);
            assert!(sorted_keys_contains(&sorted_keys, &probe_key));
            let _ = black_box(resolve_block_target(1, 2, 1, 2));
            write_block_disk_name_into(BlockBackendKind::Nvme, 0, &mut str_buf);
            let _ = black_box(compute_raw_sector_read(10_000, 512, 0, 8));
            write_card_test_cmdline_into("quiet", 3_000_000_000, &mut str_buf);
            let _ = black_box(tail_serial_bytes(b"ok", 16));
            write_card_test_summary_into(b"ready", 15, Ok("done"), &mut str_buf);

            // Cursor navigation & ignored keys exercise press_field_key without undo history growth
            let _ = press_field_key(
                &mut fld_txt,
                &mut fld_edit,
                &mut fld_hist,
                Some(EditKey::Left),
                false,
                false,
                false,
                rules,
                || None,
                |_| {},
            );
            let _ = press_field_key(
                &mut fld_txt,
                &mut fld_edit,
                &mut fld_hist,
                Some(EditKey::Right),
                false,
                false,
                false,
                rules,
                || None,
                |_| {},
            );
            let _ = is_field_reply_changed(&Reply::Changed);
            let _ = next_terminal_overflow(false, false, &Reply::Used);

            let _ = black_box(dec.process_byte(false, 0x1E));
            let _ = black_box(dec.next_led_byte(true, i as u64 * 1000));
            let _ = black_box(ps2_resume_ctrl_byte(0x10));

            sync_brightness_dark_mode(&mut rests, (i & 1) == 0, pct, &mut tgt);
            let _ = apply_brightness_answer(Answer::Done, rests, &mut pct, &mut tgt);

            populate_linux_base_cookie(&mut cookie, 2, 2, || {
                rng_seq = rng_seq.wrapping_add(1);
                Some(rng_seq)
            })
            .unwrap();
        }
    });
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations across 14,000+ ops"
    );
}

#[test]
fn adversarial_650_plus_probes_across_14_kernel_tail_modules() {
    let mut probes = 0usize;

    // 1. JSON control characters / quotes / backslashes escaping (200 probes across DND, Print, App)
    let mut buf = String::new();
    for b in 0..=127u8 {
        let mut s = String::new();
        s.push(b as char);
        s.push('"');
        s.push('\\');
        let app = AppEntryJsonView {
            handle: u64::from(b),
            run: 0,
            surface: 0,
            name: &s,
            kind: "linux",
            pinned: false,
            controls: &[s.clone()],
        };
        buf.clear();
        write_app_entry_json(&mut buf, &app);
        assert!(buf.contains(r#"\"\\"#));
        let mut pr = PrintSpoolSelftestReport {
            passed: false,
            airgap_lan_block_verified: false,
            physical_confirm_and_isolation_verified: false,
            quota_and_payload_guard_verified: false,
            title_sanitize_and_lock_redact_verified: false,
            codec_crc_verified: false,
            detail: s.clone(),
        };
        pr.passed = (b & 1) == 0;
        buf.clear();
        write_print_spool_selftest_json(&mut buf, &pr);
        assert!(buf.contains(r#"\"\\"#));
        probes += 2;
    }

    // 2. Wake parser & empty kept_cards probes (80 probes)
    for bad in [
        "",
        "surface_id=",
        "surface_id=abc",
        "surface_id=-5",
        "no_id=12",
        "x",
    ] {
        for _ in 0..10 {
            assert_eq!(parse_wake_surface_id(bad), None);
            assert!(!write_kept_cards_text_into(
                std::iter::empty::<&str>(),
                &mut buf
            ));
            probes += 2;
        }
    }

    // 3. Block bounds / LBA overflow / 4 MiB clamping (120 probes)
    for idx in 0..40usize {
        assert_eq!(resolve_block_target(10 + idx, 2, 3, 5), None);
        assert_eq!(
            compute_raw_sector_read(100, 512, 99 + idx as u64, 2),
            Err("LBA range exceeds disk size")
        );
        assert_eq!(
            compute_raw_sector_read(u64::MAX, 512, u64::MAX - 1, 8),
            Err("LBA range exceeds disk size")
        );
        probes += 3;
    }

    // 4. Card test invalid UTF-8 sequences & serial tail clamping (80 probes)
    for i in 0..40usize {
        let mut bad_bytes = vec![0xFFu8; i + 1];
        bad_bytes.push(0x80);
        write_card_test_summary_into(&bad_bytes, i as u64, Err("fault"), &mut buf);
        assert!(buf.contains('\u{FFFD}'));
        assert!(buf.contains("no result: fault"));
        assert!(tail_serial_bytes(&bad_bytes, 4).len() <= 4);
        probes += 2;
    }

    // 5. PS/2 overflow, stray AUX, unmapped extended codes (120 probes)
    let mut dec = Ps2ControllerDecoder::new();
    for i in 0..40u8 {
        assert_eq!(dec.process_byte(true, i), Ps2DecodeEvent::Ignored);
        assert_eq!(dec.process_byte(false, 0xE0), Ps2DecodeEvent::Ignored);
        assert_eq!(dec.process_byte(false, 0xFF), Ps2DecodeEvent::KeysLost);
        probes += 3;
    }

    // 6. Fields secret copy suppression & Brightness clamp (80 probes)
    let sec_rules = Rules {
        lines: 1,
        max: 8,
        secret: true,
    };
    let mut sec_txt = String::from("pw123");
    let mut sec_edit = TextEdit::at_end(&sec_txt);
    let mut sec_hist = History::default();
    for i in 0..40u8 {
        let mut copied = false;
        let _ = press_field_key(
            &mut sec_txt,
            &mut sec_edit,
            &mut sec_hist,
            Some(EditKey::Char('c')),
            false,
            false,
            true,
            sec_rules,
            || Some(String::from("override")),
            |_| copied = true,
        );
        assert!(!copied);
        assert!(clamp_brightness_percent(i) >= LOWEST);
        assert!(clamp_brightness_percent(200 + i) <= 100);
        probes += 2;
    }

    // 7. svm::linux_base fail-closed cookie & manifest guards (80 probes)
    let mut ck = SnapshotCookie::default();
    for i in 0..40u8 {
        assert!(populate_linux_base_cookie(&mut ck, 1, 1, || Some(1)).is_err());
        assert!(populate_linux_base_cookie(&mut ck, 2, 0, || Some(1)).is_err());
        assert!(populate_linux_base_cookie(&mut ck, 2, 2, || None).is_err());
        let bad_m = SnapshotManifest {
            name: LINUX_BASE_KEY.into(),
            mem_mib: 2048,
            tsc_hz: 1,
            vcpus: vec![VcpuSnapshot::default(); 2],
            device: Default::default(),
            chunks: vec![],
            platform: Some(PlatformSnapshot {
                app_key: LINUX_BASE_KEY.into(),
                cookie_gpa: 0x1000,
                smp_vcpus: vec![Default::default(); 2],
                virtio_devs: vec![VirtioDevSnapshot {
                    device_id: 2,
                    ..Default::default()
                }],
                ..Default::default()
            }),
        };
        assert!(!validate_linux_base_checkpoint(
            &bad_m,
            SNAPSHOT_COOKIE_VERSION_V2,
            LINUX_BASE_KEY,
            compute_linux_base_identity(b"k", &[i], b"t"),
            2048,
            2
        ));
        probes += 2;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

fn bench_case<R>(name: &str, iters: usize, mut f: impl FnMut(usize) -> R) {
    for i in 0..8 {
        black_box(f(i));
    }
    let t0 = Instant::now();
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..iters {
            black_box(f(i));
            acc = acc.wrapping_add(1);
        }
        acc
    });
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    println!(
        "BENCH {name}: iters={iters} ns_per_op={ns:.1} allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
}

#[test]
fn paired_abab_benchmark_all_14_kernel_tail_modules() {
    let dnd = NotificationDndEngine::default();
    let dnd_rep = run_dnd_selftest();
    let print_cfg = PrintSpoolPolicyConfig {
        generation: 1,
        default_target_id: 1,
        require_confirm_for_physical_print: true,
        block_lan_on_airgap: true,
        redact_titles_on_lock: true,
        max_pages_per_job: DEFAULT_MAX_PAGES_PER_JOB,
        max_payload_kib: DEFAULT_MAX_PAYLOAD_KIB,
        max_jobs_per_submitter: DEFAULT_MAX_JOBS_PER_SUBMITTER,
        max_copies: MAX_COPIES_PER_JOB,
    };
    let print_rep = run_print_selftest();
    let print_view = PrintSpoolKernelView {
        queries: 42,
        policy: &print_cfg,
        lock_screen_active: false,
        airgap_enabled: true,
        last_selftest: Some(&print_rep),
    };
    let usb_stats = UsbNetStats {
        link_up: true,
        vendor: 0x2833,
        product: 0x0186,
        mac: [2, 1, 2, 3, 4, 5],
        leased: true,
        rx_frames: 100,
        tx_frames: 200,
        rx_dropped: 0,
        tx_dropped: 1,
        tx_queue_drops: 0,
        tx_peak_queued: 8,
        rx_errors: 0,
    };
    let ctrls: Vec<String> = (0..4).map(|i| format!("ctrl_{i}")).collect();
    let app_entries: Vec<AppEntryJsonView<'_>> = (0..6)
        .map(|i| AppEntryJsonView {
            handle: 100 + i,
            run: 10 + i,
            surface: 20 + i,
            name: "CranApp",
            kind: "linux",
            pinned: true,
            controls: &ctrls,
        })
        .collect();
    let icon_keys: Vec<(String, String)> = (0..64)
        .map(|i| (format!("img{:02}", i / 8), format!("prog{:02}", i)))
        .collect();
    let card_pairs: Vec<(String, String)> = (0..6)
        .map(|i| (format!("Program {i}"), format!("linux/p{i}")))
        .collect();
    let raw_log = b"GPU card init...\nTesting suspend/resume...\n\xFFtail";

    let mut out = String::with_capacity(4096);

    // Pair 1: DND + Print Policy + UsbNet JSON: format!/BTreeMap allocs vs zero-alloc streamers
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_policy_usb_json_alloc_500"),
                500,
                |_| {
                    let s1 = format!(
                        r#"{{"link_up":{},"vendor":"{:04x}","product":"{:04x}","mac":"{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}","leased":{},"rx_frames":{},"tx_frames":{},"rx_dropped":{},"tx_dropped":{},"tx_queue_drops":{},"tx_peak_queued":{},"rx_errors":{}}}"#,
                        usb_stats.link_up,
                        usb_stats.vendor,
                        usb_stats.product,
                        usb_stats.mac[0],
                        usb_stats.mac[1],
                        usb_stats.mac[2],
                        usb_stats.mac[3],
                        usb_stats.mac[4],
                        usb_stats.mac[5],
                        usb_stats.leased,
                        usb_stats.rx_frames,
                        usb_stats.tx_frames,
                        usb_stats.rx_dropped,
                        usb_stats.tx_dropped,
                        usb_stats.tx_queue_drops,
                        usb_stats.tx_peak_queued,
                        usb_stats.rx_errors,
                    );
                    let s2 = format!("{}\n", print_rep.to_json());
                    let s3 = ref_obj([
                        ("ok", RefJson::Bool(dnd_rep.passed)),
                        (
                            "vr",
                            RefJson::Bool(dnd_rep.vr_fullscreen_suppression_passed),
                        ),
                        ("spoof", RefJson::Bool(dnd_rep.spoof_guard_passed)),
                        ("redact", RefJson::Bool(dnd_rep.redaction_passed)),
                    ])
                    .to_line_string();
                    black_box(s1.as_bytes()).len()
                        + black_box(s2.as_bytes()).len()
                        + black_box(s3.as_bytes()).len()
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_policy_usb_json_into_500"),
                500,
                |_| {
                    out.clear();
                    write_usb_net_status_json(&mut out, &usb_stats);
                    let l1 = black_box(out.as_bytes()).len();
                    out.clear();
                    write_print_spool_policy_json(&mut out, &print_view);
                    let l2 = black_box(out.as_bytes()).len();
                    out.clear();
                    write_dnd_policy_json(&mut out, &dnd, 1, Some(&dnd_rep));
                    l1 + l2 + black_box(out.as_bytes()).len()
                },
            ),
        }
    }

    // Pair 2: applications list JSON + kept_cards notice: per-control format!+join vs single stream
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_apps_list_kept_alloc_1000"),
                1_000,
                |_| {
                    let list_str = format!(
                        "[{}]",
                        app_entries
                            .iter()
                            .map(|e| {
                                let cs = e
                                    .controls
                                    .iter()
                                    .map(|c| {
                                        let mut esc = String::new();
                                        push_json_escape_loose(&mut esc, c);
                                        format!("\"{esc}\"")
                                    })
                                    .collect::<Vec<_>>()
                                    .join(",");
                                let mut nesc = String::new();
                                push_json_escape_loose(&mut nesc, e.name);
                                format!(
                                    r#"{{"handle":{},"run":{},"surface":{},"name":"{}","kind":"{}","pinned":{},"controls":[{}]}}"#,
                                    e.handle, e.run, e.surface, nesc, e.kind, e.pinned, cs
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                    let kept_names: Vec<_> = card_pairs.iter().map(|(n, _)| n.clone()).collect();
                    let kept_str = format!(
                        "Closed programs keep the graphics card: {}. End them in Settings, Containers & Storage.",
                        kept_names.join(", ")
                    );
                    black_box(list_str.as_bytes()).len() + black_box(kept_str.as_bytes()).len()
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_apps_list_kept_into_1000"),
                1_000,
                |_| {
                    out.clear();
                    write_app_entries_list_json(&mut out, app_entries.iter().copied());
                    let l1 = black_box(out.as_bytes()).len();
                    let _ = write_kept_cards_text_into(
                        card_pairs.iter().map(|(n, _)| n.as_str()),
                        &mut out,
                    );
                    l1 + black_box(out.as_bytes()).len()
                },
            ),
        }
    }

    // Pair 3: program_icons retain (linear .contains vs binary_search) + card_test/block formatters
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_icons_block_card_linear_500"),
                500,
                |i| {
                    let mut hits = 0usize;
                    for probe in &icon_keys {
                        if icon_keys.contains(probe) {
                            hits += 1;
                        }
                    }
                    let dname = format!("nvme{}", i & 3);
                    let cmd = format!("console=ttyS0 tsc_early_khz={}", 3_600_000);
                    let summ = format!(
                        "{}\nThe test took {} ms.\n{}",
                        String::from_utf8_lossy(raw_log),
                        250 + i,
                        "no result: timeout"
                    );
                    hits + black_box(dname.as_bytes()).len()
                        + black_box(cmd.as_bytes()).len()
                        + black_box(summ.as_bytes()).len()
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_icons_block_card_into_500"),
                500,
                |i| {
                    let mut hits = 0usize;
                    for probe in &icon_keys {
                        if sorted_keys_contains(&icon_keys, probe) {
                            hits += 1;
                        }
                    }
                    write_block_disk_name_into(BlockBackendKind::Nvme, i & 3, &mut out);
                    let l1 = black_box(out.as_bytes()).len();
                    write_card_test_cmdline_into("console=ttyS0", 3_600_000_000, &mut out);
                    let l2 = black_box(out.as_bytes()).len();
                    write_card_test_summary_into(raw_log, 250 + i as u64, Err("timeout"), &mut out);
                    hits + l1 + l2 + black_box(out.as_bytes()).len()
                },
            ),
        }
    }
}
