use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, HostedCranScriptEvaluator, read_shared_state,
};
use cranos_runtime::generated_app::{
    AppRegistry, AppRights, AppStateSnapshot, CandidateSpec, DiagnosticCode, DiagnosticPhase,
    FakeClock, InstanceControlInvoke, LiveTelemetry, OptionalTelemetrySample, PreviewInteraction,
    PreviewServices, RecordedTelemetry, RecordedTelemetryTimeline, SemanticRole, SensorMask,
    StateValue,
};
use cranos_runtime::lifecycle::{Command, InstanceId, SurfaceId};
use cranos_runtime::tasks::Sensor;

struct EmptyLiveTelemetry;

impl LiveTelemetry for EmptyLiveTelemetry {
    fn sensor(&self, _sensor: Sensor) -> Option<u32> {
        None
    }

    fn task_value(&self, _name: &str, _field: &str) -> Result<Option<u32>, &'static str> {
        Ok(None)
    }
}

const TIMER_MONITOR_SCRIPT: &str = r#"
fn sample_tick(tag) {
    let ticks = state_get("ticks", 0) + 1;
    let cpu = sensor_value("cpu_c");
    let gpu = sensor_value("gpu_c");
    let watts = sensor_value("cpu_w");
    let mhz = sensor_value("cpu_mhz");
    let cpu_hist = state_get("cpu_hist", []);
    let gpu_hist = state_get("gpu_hist", []);
    state_set("ticks", ticks);
    state_set("last_cpu", cpu);
    state_set("last_gpu", gpu);
    state_set("last_watts", watts);
    state_set("last_mhz", mhz);
    state_set("last_ts", now_ms());
    state_set("last_tag", tag);
    state_set("cpu_hist", push(cpu_hist, cpu));
    state_set("gpu_hist", push(gpu_hist, gpu));
    return ticks;
}

fn App() {
    timer_every(250, "sample_tick", "poll");
    let ticks = state_get("ticks", 0);
    let cpu = state_get("last_cpu", null);
    let gpu = state_get("last_gpu", null);
    let mhz = state_get("last_mhz", null);
    Column(|| {
        Text("ticks=" + ticks);
        Text("cpu=" + if cpu == null { "unavailable" } else { cpu });
        Text("gpu=" + if gpu == null { "unavailable" } else { gpu });
        Text("mhz=" + if mhz == null { "unavailable" } else { mhz });
        Button("Refresh", || {
            sample_tick("manual");
        });
    });
}
"#;

fn full_sensor_timer_rights() -> AppRights {
    let mut rights = AppRights::isolated();
    rights.allow_timers = true;
    rights.allow_task_queries = true;
    rights.allowed_sensors = SensorMask::ALL;
    rights
}

#[test]
fn timer_driven_action_with_fake_clock_and_optional_telemetry_preserves_none_gaps() {
    // Verify OptionalTelemetrySample::from_raw_power preserves None and treats 0 MHz as None.
    let missing_sample = OptionalTelemetrySample::from_raw_power(None, None, None, None, None, 0);
    assert_eq!(missing_sample.sensor(Sensor::Cpu), None);
    assert_eq!(missing_sample.sensor(Sensor::Gpu), None);
    assert_eq!(missing_sample.sensor(Sensor::CpuFan), None);
    assert_eq!(missing_sample.sensor(Sensor::GpuFan), None);
    assert_eq!(missing_sample.sensor(Sensor::Power), None);
    assert_eq!(missing_sample.sensor(Sensor::Clock), None);

    let partial_sample =
        OptionalTelemetrySample::from_raw_power(Some(62), None, Some(128), None, Some(45), 3500);
    assert_eq!(partial_sample.sensor(Sensor::Cpu), Some(62));
    assert_eq!(partial_sample.sensor(Sensor::Gpu), None);
    assert_eq!(partial_sample.sensor(Sensor::CpuFan), Some(50));
    assert_eq!(partial_sample.sensor(Sensor::GpuFan), None);
    assert_eq!(partial_sample.sensor(Sensor::Power), Some(45));
    assert_eq!(partial_sample.sensor(Sensor::Clock), Some(3500));

    let mut registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let rights = full_sensor_timer_rights();
    let mut stage_services = PreviewServices::new(
        rights.clone(),
        FakeClock::new(0),
        RecordedTelemetry::from_sample(partial_sample),
    );

    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "thermal_timer",
                title: "Thermal Timer",
                code: TIMER_MONITOR_SCRIPT,
                schema_version: 1,
                rights,
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut stage_services,
        )
        .expect("timer monitor should stage cleanly");

    // Preview scheduled the periodic timer and cancelled it on teardown with zero leaks.
    assert!(verified.report().timers_cancelled >= 1);
    assert_eq!(stage_services.active_timer_count(), 0);
    assert_eq!(evaluator.parse_count(), 1);

    let staged_prog = evaluator
        .cache_mut()
        .get_or_parse_staged(TIMER_MONITOR_SCRIPT, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    let receipt = registry
        .commit_candidate(verified, |_, _, _| Ok(()))
        .expect("commit should succeed");
    evaluator
        .cache_mut()
        .promote_revision(receipt.app_id, receipt.revision_id, staged_prog, true);

    let spawned = registry
        .spawn_instance("thermal_timer", Some("Thermal Timer"), true)
        .expect("spawn should succeed");
    let inst_id = InstanceId(spawned.run.unwrap());

    // Build deterministic recorded optional telemetry timeline with explicit None gaps.
    let mut timeline = RecordedTelemetryTimeline::new();
    timeline.push_sample(
        250,
        OptionalTelemetrySample::from_raw_power(Some(62), None, None, None, Some(40), 3400),
    );
    timeline.push_sample(
        500,
        OptionalTelemetrySample::from_raw_power(None, Some(59), None, None, None, 0),
    );
    timeline.push_sample(
        750,
        OptionalTelemetrySample::from_raw_power(Some(71), None, Some(153), None, Some(65), 3600),
    );
    timeline.push_sample(
        1_000,
        OptionalTelemetrySample::from_raw_power(Some(74), Some(66), None, Some(204), Some(72), 0),
    );

    let mut clock = FakeClock::new(0);
    timeline.set_clock(clock);

    // Initial render at t=0 registers timer_every(250, "sample_tick", "poll") once.
    let frame0 = registry
        .render_instance(inst_id, clock.now_ms, &mut evaluator, &timeline, None)
        .expect("initial render");
    assert!(frame0.texts.iter().any(|t| t == "ticks=0"));
    assert_eq!(
        registry
            .instance(inst_id)
            .unwrap()
            .active_periodic_timers()
            .len(),
        1
    );

    // Re-rendering does not duplicate the periodic timer on the same run.
    let _ = registry
        .render_instance(inst_id, clock.now_ms, &mut evaluator, &timeline, None)
        .expect("second render");
    assert_eq!(
        registry
            .instance(inst_id)
            .unwrap()
            .active_periodic_timers()
            .len(),
        1
    );

    // Advance to t=100ms (before 250ms deadline) -> zero timers fire.
    clock.advance(100);
    timeline.set_clock(clock);
    assert!(
        registry
            .tick_timers(clock.now_ms, &mut evaluator, &timeline, None)
            .is_empty()
    );

    // Advance through t=250, 500, 750, 1000 -> 4 deterministic periodic firings.
    let mut mid_gap_texts = Vec::new();
    for expected_tick in 1..=4i64 {
        let target = (expected_tick as u64) * 250;
        clock.advance(target - clock.now_ms);
        timeline.set_clock(clock);
        let outcomes = registry.tick_timers(clock.now_ms, &mut evaluator, &timeline, None);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].instance, inst_id);
        assert_eq!(outcomes[0].handler, "sample_tick");
        assert_eq!(outcomes[0].fired_at_ms, target);
        assert_eq!(outcomes[0].result, Ok(StateValue::Int(expected_tick)));

        if target == 500 {
            let f = registry
                .render_instance(inst_id, clock.now_ms, &mut evaluator, &timeline, None)
                .expect("render during missing-sensor gap");
            mid_gap_texts = f.texts;
        }
    }

    // At t=500ms, CPU temp and clock MHz were absent -> must render "unavailable", NEVER "0"!
    assert!(mid_gap_texts.iter().any(|t| t == "ticks=2"));
    assert!(mid_gap_texts.iter().any(|t| t == "cpu=unavailable"));
    assert!(mid_gap_texts.iter().any(|t| t == "gpu=59"));
    assert!(mid_gap_texts.iter().any(|t| t == "mhz=unavailable"));

    // Recorded history list must preserve StateValue::Null gaps verbatim with zero invented 0s.
    let inst_state = &registry.instance(inst_id).unwrap().state;
    assert_eq!(
        read_shared_state(inst_state, "cpu_hist"),
        Some(&StateValue::List(vec![
            StateValue::Int(62),
            StateValue::Null,
            StateValue::Int(71),
            StateValue::Int(74),
        ]))
    );
    assert_eq!(
        read_shared_state(inst_state, "gpu_hist"),
        Some(&StateValue::List(vec![
            StateValue::Null,
            StateValue::Int(59),
            StateValue::Null,
            StateValue::Int(66),
        ]))
    );
    assert_eq!(
        read_shared_state(inst_state, "last_mhz"),
        Some(&StateValue::Null)
    );
    assert_eq!(
        read_shared_state(inst_state, "last_ts"),
        Some(&StateValue::Int(1_000))
    );
    assert_eq!(
        evaluator.parse_count(),
        1,
        "staging + multiple renders + 4 timer ticks must reuse the single cached parse"
    );
}

#[test]
fn per_run_read_and_timer_rights_revoke_on_stop_restart_and_block_ambient_authority() {
    const SCOPED_RIGHTS_SCRIPT: &str = r#"
fn tick_ok() {
    let c = sensor_value("cpu_c");
    state_set("count", state_get("count", 0) + 1);
    state_set("cpu", c);
    return state_get("count", 0);
}

fn tick_ungranted_gpu() {
    return sensor_value("gpu_c");
}

fn tick_ambient_escape() {
    return file_write("/ram/escape", "denied");
}

fn tick_pci_escape() {
    return pci_read32(0, 0, 0, 0);
}

fn App() {
    Column(|| {
        Text("count=" + state_get("count", 0));
        Button("Ping", || { state_set("ping", 1); });
    });
}
"#;

    let mut registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();

    // Grant ONLY Sensor::Cpu + allow_timers for this app (no GPU sensor, no ambient rights).
    let mut scoped_rights = AppRights::isolated();
    scoped_rights.allow_timers = true;
    scoped_rights.allowed_sensors = SensorMask::NONE.with(Sensor::Cpu);

    let mut stage_svc = PreviewServices::new(
        scoped_rights.clone(),
        FakeClock::new(0),
        RecordedTelemetry::default(),
    );
    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "scoped_mon",
                title: "Scoped Monitor",
                code: SCOPED_RIGHTS_SCRIPT,
                schema_version: 1,
                rights: scoped_rights,
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut stage_svc,
        )
        .expect("stage scoped_mon");
    let receipt = registry
        .commit_candidate(verified, |_, _, _| Ok(()))
        .unwrap();
    let prog = evaluator
        .cache_mut()
        .get_or_parse_staged(SCOPED_RIGHTS_SCRIPT, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    evaluator
        .cache_mut()
        .promote_revision(receipt.app_id, receipt.revision_id, prog, true);

    let run1 = registry
        .spawn_instance("scoped_mon", Some("Run 1"), true)
        .expect("spawn run 1");
    let run1_id = InstanceId(run1.run.unwrap());

    // Attach 3 timers to Run 1: one allowed, one reading ungranted GPU sensor, one ambient escape.
    registry
        .schedule_instance_timer(run1_id, 100, "tick_ok", None, 0)
        .expect("timer_ok scheduled");
    registry
        .schedule_instance_timer(run1_id, 100, "tick_ungranted_gpu", None, 0)
        .expect("timer_gpu scheduled");
    registry
        .schedule_instance_timer(run1_id, 100, "tick_ambient_escape", None, 0)
        .expect("timer_escape scheduled");
    registry
        .schedule_instance_timer(run1_id, 100, "tick_pci_escape", None, 0)
        .expect("timer_pci scheduled");
    assert_eq!(registry.instance(run1_id).unwrap().active_timer_count(), 4);

    let mut timeline = RecordedTelemetryTimeline::new();
    timeline.push_sample(
        100,
        OptionalTelemetrySample::from_raw_power(Some(58), Some(73), None, None, None, 0),
    );
    timeline.set_time_ms(100);

    let outcomes = registry.tick_timers(100, &mut evaluator, &timeline, None);
    assert_eq!(outcomes.len(), 4);
    assert_eq!(outcomes[0].handler, "tick_ok");
    assert_eq!(outcomes[0].result, Ok(StateValue::Int(1)));

    assert_eq!(outcomes[1].handler, "tick_ungranted_gpu");
    let gpu_err = outcomes[1].result.as_ref().unwrap_err();
    assert_eq!(gpu_err.phase, DiagnosticPhase::Rights);

    assert_eq!(outcomes[2].handler, "tick_ambient_escape");
    let fs_err = outcomes[2].result.as_ref().unwrap_err();
    assert_eq!(fs_err.phase, DiagnosticPhase::Rights);
    assert_eq!(
        fs_err.classify_code(),
        DiagnosticCode::AmbientAuthorityDenied
    );

    assert_eq!(outcomes[3].handler, "tick_pci_escape");
    let pci_err = outcomes[3].result.as_ref().unwrap_err();
    assert_eq!(pci_err.phase, DiagnosticPhase::Rights);
    assert_eq!(
        pci_err.classify_code(),
        DiagnosticCode::AmbientAuthorityDenied
    );

    // Stop Run 1 -> ALL grants & timers revoked immediately; advancing clock fires 0 timers!
    registry.stop_instance(run1_id).expect("stop run 1");
    assert!(
        registry
            .instance_by_handle(run1.handle)
            .unwrap()
            .grants
            .is_none()
    );
    assert_eq!(
        registry
            .instance_by_handle(run1.handle)
            .unwrap()
            .active_timer_count(),
        0
    );
    assert!(
        registry
            .schedule_instance_timer(run1_id, 100, "tick_ok", None, 200)
            .is_err()
    );
    assert!(
        registry
            .tick_timers(10_000, &mut evaluator, &timeline, None)
            .is_empty(),
        "stopped run must never fire timers"
    );

    // Restarting handle starts Run 2 with a brand-new RunId and ZERO leaked Run-1 timers.
    let run2 = registry
        .dispatch_handle(run1.handle, Command::Start)
        .expect("start run 2");
    assert_ne!(run2.run, run1.run);
    assert_eq!(
        registry
            .instance_by_handle(run1.handle)
            .unwrap()
            .active_timer_count(),
        0
    );
    assert!(
        registry
            .tick_timers(20_000, &mut evaluator, &timeline, None)
            .is_empty(),
        "Run 1 timers must not leak into Run 2"
    );

    // Instance with allow_timers = false MUST fail closed on timer_every AND schedule_instance_timer.
    let no_timer_rights = AppRights::isolated().with_sensor(Sensor::Cpu);
    let mut no_timer_svc = PreviewServices::new(
        no_timer_rights.clone(),
        FakeClock::new(0),
        RecordedTelemetry::default(),
    );
    let no_timer_err = registry
        .stage_candidate(
            CandidateSpec {
                name: "no_timers_bad",
                title: "No Timers",
                code: "fn tick() { return 1; } fn App() { timer_every(100, \"tick\"); Text(\"hi\"); }",
                schema_version: 1,
                rights: no_timer_rights.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut evaluator,
            &mut no_timer_svc,
        )
        .expect_err("timer_every without timer right must fail closed");
    assert_eq!(no_timer_err.phase, DiagnosticPhase::Rights);

    let verified_nt = registry
        .stage_candidate(
            CandidateSpec {
                name: "no_timers_ok",
                title: "No Timers Passive",
                code: "fn tick() { return 1; } fn App() { Text(\"passive\"); }",
                schema_version: 1,
                rights: no_timer_rights,
                interaction: PreviewInteraction::Passive,
            },
            &mut evaluator,
            &mut no_timer_svc,
        )
        .unwrap();
    let _ = registry
        .commit_candidate(verified_nt, |_, _, _| Ok(()))
        .unwrap();
    let nt_inst = registry.spawn_instance("no_timers_ok", None, true).unwrap();
    let sched_err = registry
        .schedule_instance_timer(InstanceId(nt_inst.run.unwrap()), 100, "tick", None, 0)
        .expect_err("schedule_instance_timer must fail closed without allow_timers");
    assert_eq!(sched_err.phase, DiagnosticPhase::Rights);
}

#[test]
fn staged_candidate_verifies_first_frame_placed_semantics_interaction_and_query() {
    const RICH_UI: &str = r#"
fn App() {
    let count = remember("count", || mutable_state(0));
    let enabled = remember("enabled", || mutable_state(false));
    let note = remember_text_state("note", "hello");
    Column(|| {
        Text("Status: " + count.get());
        Row(|| {
            Button("Boost", Modifier.size(120, 36), || {
                count.set(count.get() + 5);
                query_set("boosted", count.get());
            });
            Button("Reset", Modifier.size(90, 36), || {
                count.set(0);
            });
        });
        TextField(note);
        Switch(enabled.get(), |v| { enabled.set(v); });
        Slider(0.5, |v| { query_set("slider", v); });
        Canvas(Modifier.size(200, 80), |c| {
            c.rect(0, 0, c.width(), c.height(), Color.blue);
        });
    });
}
"#;

    let registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::for_preview();
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(10),
        RecordedTelemetry::default(),
    );

    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "rich_ui",
                title: "Rich UI",
                code: RICH_UI,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Control {
                    control: String::from("Boost"),
                    input: None,
                },
            },
            &mut evaluator,
            &mut services,
        )
        .expect("rich UI should pass first frame, placed semantics, interaction, and query");

    let report = verified.report();
    assert_eq!(report.exercised_control.as_deref(), Some("Boost"));
    assert!(report.placed_semantics.len() >= 8);

    // Verify Row laid out Boost (x=0, w=120) and Reset (x=128, w=90) side-by-side cleanly!
    let boost = report.find_semantic("Boost").expect("Boost semantic node");
    let reset = report.find_semantic("Reset").expect("Reset semantic node");
    assert_eq!(boost.role, SemanticRole::Button);
    assert!(boost.clickable);
    assert_eq!(boost.bounds.width, 120.0);
    assert_eq!(boost.bounds.height, 36.0);
    assert!(boost.bounds.is_valid_placed());
    assert_eq!(reset.role, SemanticRole::Button);
    assert!(reset.bounds.x >= boost.bounds.x + boost.bounds.width);
    assert_eq!(reset.bounds.y, boost.bounds.y);
    assert!(
        report
            .queries
            .iter()
            .any(|(k, v)| k == "boosted" && *v == StateValue::Int(5))
    );

    // Degenerate zero-sized interactive control MUST fail placed-semantics verification!
    for (bad_label, bad_mod) in [
        ("Ghost", "Modifier.size(0, 0)"),
        ("Neg", "Modifier.width(-12)"),
    ] {
        let bad_code = format!(
            "fn App() {{ Column(|| {{ Text(\"ok\"); Button(\"{bad_label}\", {bad_mod}, || {{}}); }}); }}"
        );
        let mut bad_svc = PreviewServices::new(
            AppRights::standard_ui(),
            FakeClock::new(20),
            RecordedTelemetry::default(),
        );
        let err = registry
            .stage_candidate(
                CandidateSpec {
                    name: "rich_ui",
                    title: "Broken Semantics",
                    code: &bad_code,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut evaluator,
                &mut bad_svc,
            )
            .expect_err("degenerate control bounds must fail staging");
        assert_eq!(err.phase, DiagnosticPhase::FirstFrame);
        assert_eq!(err.classify_code(), DiagnosticCode::InvalidPlacedSemantics);
        assert_eq!(err.control.as_deref(), Some(bad_label));
    }
}

#[test]
fn bounded_repair_gate_returns_structured_diagnostics_and_enforces_attempt_cap() {
    let mut registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::for_preview();
    let v1_code = r#"
fn App() {
    let count = remember("count", || mutable_state(10));
    Column(|| {
        Text("v1 count=" + count.get());
        Button("Inc", || { count.set(count.get() + 1); });
    });
}
"#;

    let mut p1 = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );
    let verified_v1 = registry
        .stage_candidate(
            CandidateSpec {
                name: "repaired_app",
                title: "Live V1",
                code: v1_code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut p1,
        )
        .unwrap();
    let v1_receipt = registry
        .commit_candidate(verified_v1, |_, _, _| Ok(()))
        .unwrap();

    // Mutate V1 live state to count=42 so we verify failed repair attempts never touch it.
    let mut live_snap = AppStateSnapshot::new(1);
    live_snap.set_slot("__cell:count", StateValue::Int(42));
    live_snap.set_text("note", "v1-live");
    registry.update_live_state("repaired_app", live_snap.clone());

    // Case A: Repair succeeds on attempt 4/4 after UnknownControl -> AmbientAuthorityDenied -> InvalidPlacedSemantics.
    let mut repair_svc = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(200),
        RecordedTelemetry::default(),
    );
    let success = registry
        .stage_with_bounded_repair(
            CandidateSpec {
                name: "repaired_app",
                title: "Live V2",
                code: "fn App() { NoSuchWidget(); }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            4,
            &mut evaluator,
            &mut repair_svc,
            |diag, _prev| match diag.attempt {
                1 => {
                    assert_eq!(diag.code, DiagnosticCode::UnknownControl);
                    assert_eq!(diag.remaining_attempts(), 3);
                    assert!(diag.can_retry());
                    Some(String::from(
                        "fn App() { file_write(\"/ram/bad\", \"x\"); Text(\"ok\"); }",
                    ))
                }
                2 => {
                    assert_eq!(diag.code, DiagnosticCode::AmbientAuthorityDenied);
                    assert_eq!(diag.remaining_attempts(), 2);
                    Some(String::from(
                        "fn App() { Column(|| { Button(\"Save\", Modifier.size(0, 0), || {}); }); }",
                    ))
                }
                3 => {
                    assert_eq!(diag.code, DiagnosticCode::InvalidPlacedSemantics);
                    assert_eq!(diag.control.as_deref(), Some("Save"));
                    assert_eq!(diag.remaining_attempts(), 1);
                    Some(String::from(
                        r#"
fn App() {
    let count = remember("count", || mutable_state(10));
    Column(|| {
        Text("v2 count=" + count.get());
        Button("Add5", || { count.set(count.get() + 5); });
    });
}
"#,
                    ))
                }
                other => panic!("unexpected repair attempt {other}"),
            },
        )
        .expect("repaired candidate should pass on attempt 4");

    assert_eq!(success.attempts_used, 4);
    assert_eq!(success.max_attempts, 4);
    assert_eq!(success.prior_failures.len(), 3);
    assert_eq!(
        success
            .verified
            .pre_interaction_state()
            .slot("__cell:count"),
        Some(&StateValue::Int(42))
    );
    assert_eq!(repair_svc.active_timer_count(), 0);

    // Active V1 is STILL untouched until commit_candidate is called!
    assert_eq!(
        registry.app("repaired_app").unwrap().current.id,
        v1_receipt.revision_id
    );
    assert_eq!(registry.app("repaired_app").unwrap().live_state, live_snap);

    // Case B: Repair loop hits strict max_attempts=3 bound and aborts cleanly with zero side effects.
    let mut exhaust_svc = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(300),
        RecordedTelemetry::default(),
    );
    let failure = registry
        .stage_with_bounded_repair(
            CandidateSpec {
                name: "repaired_app",
                title: "Broken V2",
                code: "fn App( { broken syntax",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            3,
            &mut evaluator,
            &mut exhaust_svc,
            |diag, _prev| match diag.attempt {
                1 => {
                    assert_eq!(diag.code, DiagnosticCode::ParseSyntax);
                    Some(String::from(
                        "fn App() { while true { let x = 1; } Text(\"never\"); }",
                    ))
                }
                2 => {
                    assert_eq!(diag.code, DiagnosticCode::ResourceLimitExceeded);
                    Some(String::from(
                        "fn App() { timer_after(100); Column(|| { Button(\"Boom\", || { let z = 1 / 0; }); }); }",
                    ))
                }
                _ => panic!("repair callback must not be invoked after max_attempts"),
            },
        )
        .expect_err("exhausted repair loop must fail closed");

    assert_eq!(failure.code, DiagnosticCode::RepairBudgetExhausted);
    assert_eq!(failure.attempts_used, 3);
    assert_eq!(failure.max_attempts, 3);
    assert_eq!(failure.diagnostics.len(), 3);
    assert_eq!(failure.diagnostics[0].code, DiagnosticCode::ParseSyntax);
    assert_eq!(
        failure.diagnostics[1].code,
        DiagnosticCode::ResourceLimitExceeded
    );
    assert_eq!(
        failure.diagnostics[2].code,
        DiagnosticCode::InteractionFailed
    );
    assert_eq!(failure.diagnostics[2].control.as_deref(), Some("Boom"));
    assert_eq!(exhaust_svc.active_timer_count(), 0);

    // Case C: max_attempts == 0 fails closed immediately without running evaluator.
    let zero_fail = registry
        .stage_with_bounded_repair(
            CandidateSpec {
                name: "repaired_app",
                title: "Zero",
                code: v1_code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            0,
            &mut evaluator,
            &mut exhaust_svc,
            |_, _| panic!("must not call repair when max_attempts == 0"),
        )
        .expect_err("zero repair budget must fail closed");
    assert_eq!(zero_fail.code, DiagnosticCode::RepairBudgetExhausted);
    assert_eq!(zero_fail.attempts_used, 0);

    // Case D: Incompatible state schema version fails closed with IncompatibleStateSchema.
    let schema_fail = registry
        .stage_with_bounded_repair(
            CandidateSpec {
                name: "repaired_app",
                title: "Bad Schema",
                code: v1_code,
                schema_version: 2,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            2,
            &mut evaluator,
            &mut exhaust_svc,
            |_, _| None,
        )
        .expect_err("schema mismatch must fail closed");
    assert_eq!(schema_fail.code, DiagnosticCode::IncompatibleStateSchema);
    assert_eq!(schema_fail.attempts_used, 1);

    // Live V1 revision and live state MUST still be byte-for-byte identical.
    assert_eq!(
        registry.app("repaired_app").unwrap().current.id,
        v1_receipt.revision_id
    );
    assert_eq!(registry.app("repaired_app").unwrap().current.code, v1_code);
    assert_eq!(registry.app("repaired_app").unwrap().live_state, live_snap);
}

#[test]
fn atomic_code_and_state_commit_and_undo_with_real_cranscript_and_zero_reparse() {
    const V1: &str = r#"
fn App() {
    let count = remember("count", || mutable_state(10));
    let note = remember_text_state("note", "v1-init");
    Column(|| {
        Text("v1:" + count.get() + ":" + note.text());
        Button("Inc1", || { count.set(count.get() + 1); });
        TextField(note);
    });
}
"#;

    const V2: &str = r#"
fn App() {
    let count = remember("count", || mutable_state(10));
    let step = remember("step", || mutable_state(5));
    let note = remember_text_state("note", "v2-default");
    Column(|| {
        Text("v2:" + count.get() + "+" + step.get() + ":" + note.text());
        Button("IncStep", || { count.set(count.get() + step.get()); });
        TextField(note);
    });
}
"#;

    let mut registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let mut persisted_code = String::new();
    let mut persisted_count = None;

    // 1. Stage & commit V1.
    let mut s1 = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(10),
        RecordedTelemetry::default(),
    );
    let cand1 = registry
        .stage_candidate(
            CandidateSpec {
                name: "notes_app",
                title: "Notes",
                code: V1,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut s1,
        )
        .expect("stage V1");
    let p1 = evaluator
        .cache_mut()
        .get_or_parse_staged(V1, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    let r1 = registry
        .commit_candidate(cand1, |_, code, state| {
            persisted_code = String::from(code);
            persisted_count = read_shared_state(state, "count").cloned();
            Ok(())
        })
        .expect("commit V1");
    evaluator
        .cache_mut()
        .promote_revision(r1.app_id, r1.revision_id, p1, true);
    assert_eq!(evaluator.parse_count(), 1);
    assert_eq!(persisted_count, Some(StateValue::Int(10)));

    // 2. Spawn live instance on V1, click Inc1 twice (10 -> 12), and edit note text.
    let spawned = registry.spawn_instance("notes_app", None, true).unwrap();
    let inst_id = InstanceId(spawned.run.unwrap());
    let surf_id = SurfaceId(spawned.surface.unwrap());
    for i in 0..2u64 {
        let _ = registry
            .invoke_instance(
                InstanceControlInvoke {
                    instance: inst_id,
                    surface: surf_id,
                    control: "Inc1",
                    input: None,
                    now_ms: 20 + i,
                },
                &mut evaluator,
                &EmptyLiveTelemetry,
                None,
            )
            .unwrap();
    }
    let _ = registry
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_id,
                surface: surf_id,
                control: "note",
                input: Some("v1-edited"),
                now_ms: 25,
            },
            &mut evaluator,
            &EmptyLiveTelemetry,
            None,
        )
        .unwrap();
    let v1_live = registry.instance(inst_id).unwrap().state.clone();
    registry.update_live_state("notes_app", v1_live);

    // 3. Stage V2 (exercises IncStep during preview -> 17, but pre_interaction_state keeps 12 + adds step=5).
    let mut s2 = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(30),
        RecordedTelemetry::default(),
    );
    let cand2 = registry
        .stage_candidate(
            CandidateSpec {
                name: "notes_app",
                title: "Notes V2",
                code: V2,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Control {
                    control: String::from("IncStep"),
                    input: None,
                },
            },
            &mut evaluator,
            &mut s2,
        )
        .expect("stage V2");
    assert_eq!(evaluator.parse_count(), 2);
    assert_eq!(
        read_shared_state(cand2.pre_interaction_state(), "count"),
        Some(&StateValue::Int(12))
    );
    assert_eq!(
        read_shared_state(cand2.pre_interaction_state(), "step"),
        Some(&StateValue::Int(5))
    );
    assert_eq!(
        cand2.pre_interaction_state().text("note"),
        Some("v1-edited")
    );

    // Failed persist during commit rolls back atomically.
    let fail_commit = registry
        .commit_candidate(cand2.clone(), |_, _, _| Err(String::from("disk full")))
        .expect_err("failed persist must abort commit");
    assert_eq!(
        fail_commit.classify_code(),
        DiagnosticCode::CommitPersistFailed
    );
    assert_eq!(
        registry.app("notes_app").unwrap().current.id,
        r1.revision_id
    );

    // Atomic commit of V2 + retain [v2, v1] in RevisionProgramCache so undo needs 0 re-parses!
    let p2 = evaluator
        .cache_mut()
        .get_or_parse_staged(V2, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    let r2 = registry
        .commit_candidate(cand2, |_, code, state| {
            persisted_code = String::from(code);
            persisted_count = read_shared_state(state, "count").cloned();
            Ok(())
        })
        .expect("commit V2");
    assert!(r2.undo_available);
    evaluator
        .cache_mut()
        .promote_revision(r2.app_id, r2.revision_id, p2, true);
    evaluator
        .cache_mut()
        .retain_revisions(r2.app_id, &[r2.revision_id, r1.revision_id]);

    // Render and mutate V2 running instance (12 -> 17).
    let v2_after = registry
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_id,
                surface: surf_id,
                control: "IncStep",
                input: None,
                now_ms: 40,
            },
            &mut evaluator,
            &EmptyLiveTelemetry,
            None,
        )
        .expect("click IncStep on V2");
    assert!(v2_after.texts.iter().any(|t| t == "v2:17+5:v1-edited"));

    // Failed persist during undo keeps V2 intact.
    assert!(
        registry
            .undo("notes_app", |_, _, _| Err(String::from("io error")))
            .is_err()
    );
    assert_eq!(
        registry.app("notes_app").unwrap().current.id,
        r2.revision_id
    );

    // Successful undo restores BOTH V1 code AND V1 state snapshot on app + running instance!
    let undo = registry
        .undo("notes_app", |_, code, state| {
            persisted_code = String::from(code);
            persisted_count = read_shared_state(state, "count").cloned();
            Ok(())
        })
        .expect("undo should succeed");
    assert_eq!(undo.restored_revision, r1.revision_id);
    assert_eq!(persisted_code, V1);
    assert_eq!(persisted_count, Some(StateValue::Int(12)));
    assert_eq!(
        read_shared_state(&registry.app("notes_app").unwrap().live_state, "step"),
        None
    );

    // Rendering the restored V1 instance renders v1:12:v1-edited with ZERO additional parses!
    let restored_frame = registry
        .render_instance(inst_id, 50, &mut evaluator, &EmptyLiveTelemetry, None)
        .expect("render restored V1 instance");
    assert!(restored_frame.texts.iter().any(|t| t == "v1:12:v1-edited"));
    assert_eq!(
        evaluator.parse_count(),
        2,
        "V1 + V2 + commit + undo + re-render must only ever parse once per revision"
    );
}
