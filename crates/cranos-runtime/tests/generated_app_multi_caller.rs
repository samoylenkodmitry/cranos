use cranos_runtime::cranscript::HostedCranScriptEvaluator;
use cranos_runtime::generated_app::{
    ActionDispatchResult, ActionInvokeEnv, AppActionTarget, AppRegistry, AppRights, CandidateSpec,
    DiagnosticCode, DiagnosticPhase, FakeClock, InstanceControlInvoke, LiveTelemetry,
    OptionalTelemetrySample, PreviewInteraction, PreviewServices, RecordedTelemetry,
    RecordedTelemetryTimeline, StateValue,
};
use cranos_runtime::lifecycle::{InstanceId, SurfaceId};
use cranos_runtime::tasks::{Action as TaskAction, ActionCaller, Registry as TaskRegistry, Sensor};

struct StaticTelemetry {
    cpu: Option<u32>,
}

impl LiveTelemetry for StaticTelemetry {
    fn sensor(&self, sensor: Sensor) -> Option<u32> {
        match sensor {
            Sensor::Cpu => self.cpu,
            _ => None,
        }
    }

    fn task_value(&self, _name: &str, _field: &str) -> Result<Option<u32>, &'static str> {
        Ok(self.cpu)
    }
}

fn commit_app(
    reg: &mut AppRegistry,
    eval: &mut HostedCranScriptEvaluator,
    name: &str,
    title: &str,
    code: &str,
    rights: AppRights,
    interaction: PreviewInteraction,
) {
    let mut services = PreviewServices::new(
        rights.clone(),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );
    let candidate = reg
        .stage_candidate(
            CandidateSpec {
                name,
                title,
                code,
                schema_version: 1,
                rights,
                interaction,
            },
            eval,
            &mut services,
        )
        .expect("stage candidate");
    reg.commit_candidate(candidate, |_, _, _| Ok(()))
        .expect("commit candidate");
}

#[test]
fn launcher_chat_and_second_app_invoke_same_action_by_id_with_grants_and_cycle_guard() {
    let mut reg = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    let telemetry = StaticTelemetry { cpu: Some(63) };

    let target_code = r#"
fn bump(tag) {
    let count = remember("count", || mutable_state(0));
    let last = remember("last", || mutable_state("none"));
    let next = count.get() + 1;
    count.set(next);
    last.set(tag);
    next
}

fn App() {
    let count = remember("count", || mutable_state(0));
    let last = remember("last", || mutable_state("none"));
    Column(|| {
        Text("Count " + count.get() + " (" + last.get() + ")");
        Button("Local +1", || { bump("local"); });
    });
}
"#;
    commit_app(
        &mut reg,
        &mut eval,
        "counter_svc",
        "Counter Service",
        target_code,
        AppRights::standard_ui(),
        PreviewInteraction::Passive,
    );
    let svc_status = reg
        .spawn_instance("counter_svc", None, true)
        .expect("spawn target service");
    let svc_inst = svc_status.instance_id().unwrap();

    let script_action_id = reg
        .publish_action(
            "counter.bump",
            "Bump Counter",
            AppActionTarget::ScriptAction {
                app_name: String::from("counter_svc"),
                instance: Some(svc_inst),
                handler: String::from("bump"),
                arg: Some(String::from("default")),
            },
            &mut tasks,
        )
        .expect("publish script action");

    let caller_code = format!(
        r#"
fn App() {{
    Column(|| {{
        Text("Caller Deck");
        Button("Call Shared", || {{ invoke_action({}, "app2"); }});
    }});
}}
"#,
        script_action_id.0
    );
    commit_app(
        &mut reg,
        &mut eval,
        "caller_app",
        "Caller App",
        &caller_code,
        AppRights::standard_ui().with_action(script_action_id),
        PreviewInteraction::AutoFirst,
    );
    let caller_status = reg
        .spawn_instance("caller_app", None, true)
        .expect("spawn caller app");
    let caller_inst = caller_status.instance_id().unwrap();
    let caller_surf = caller_status.surface_id().unwrap();

    let untrusted_code = format!(
        r#"
fn App() {{
    Column(|| {{
        Text("Untrusted");
        Button("Probe Unauth", || {{ invoke_action({}, "evil"); }});
    }});
}}
"#,
        script_action_id.0
    );
    commit_app(
        &mut reg,
        &mut eval,
        "untrusted_app",
        "Untrusted App",
        &untrusted_code,
        AppRights::standard_ui(),
        PreviewInteraction::Passive,
    );
    let untrusted_status = reg
        .spawn_instance("untrusted_app", None, true)
        .expect("spawn untrusted app");
    let untrusted_inst = untrusted_status.instance_id().unwrap();
    let untrusted_surf = untrusted_status.surface_id().unwrap();

    let launcher_res = reg
        .invoke_action_with_arg(
            script_action_id,
            ActionCaller::Launcher,
            Some("launcher"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_000,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("launcher invoke");
    match launcher_res {
        ActionDispatchResult::ScriptAction {
            action_id,
            caller,
            instance,
            return_val,
            frame,
        } => {
            assert_eq!(action_id, script_action_id);
            assert_eq!(caller, ActionCaller::Launcher);
            assert_eq!(instance, svc_inst);
            assert_eq!(return_val, StateValue::Int(1));
            assert!(frame.texts.iter().any(|t| t == "Count 1 (launcher)"));
        }
        other => panic!("unexpected launcher dispatch: {other:?}"),
    }

    let chat_res = reg
        .invoke_action_with_arg(
            script_action_id,
            ActionCaller::Chat,
            Some("chat"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_100,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("chat invoke");
    match chat_res {
        ActionDispatchResult::ScriptAction {
            caller,
            return_val,
            frame,
            ..
        } => {
            assert_eq!(caller, ActionCaller::Chat);
            assert_eq!(return_val, StateValue::Int(2));
            assert!(frame.texts.iter().any(|t| t == "Count 2 (chat)"));
        }
        other => panic!("unexpected chat dispatch: {other:?}"),
    }

    let (_caller_frame, dispatched) = reg
        .invoke_instance_with_actions(
            InstanceControlInvoke {
                instance: caller_inst,
                surface: caller_surf,
                control: "Call Shared",
                input: None,
                now_ms: 1_200,
            },
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_200,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("second generated app invokes shared action by ID");
    assert_eq!(dispatched.len(), 1);
    match &dispatched[0] {
        ActionDispatchResult::ScriptAction {
            action_id,
            caller,
            instance,
            return_val,
            frame,
        } => {
            assert_eq!(*action_id, script_action_id);
            assert_eq!(*caller, ActionCaller::GeneratedApp(caller_inst));
            assert_ne!(caller_inst, InstanceId(0));
            assert_eq!(*instance, svc_inst);
            assert_eq!(*return_val, StateValue::Int(3));
            assert!(frame.texts.iter().any(|t| t == "Count 3 (app2)"));
        }
        other => panic!("unexpected app2 dispatch: {other:?}"),
    }

    let direct_app2 = reg
        .invoke_action_from_instance(
            caller_inst,
            script_action_id,
            Some("app2_direct"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_300,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("direct instance-scoped invocation");
    match direct_app2 {
        ActionDispatchResult::ScriptAction {
            caller,
            return_val,
            frame,
            ..
        } => {
            assert_eq!(caller, ActionCaller::GeneratedApp(caller_inst));
            assert_eq!(return_val, StateValue::Int(4));
            assert!(frame.texts.iter().any(|t| t == "Count 4 (app2_direct)"));
        }
        other => panic!("unexpected direct app2 dispatch: {other:?}"),
    }

    let unauth_click = reg
        .invoke_instance_with_actions(
            InstanceControlInvoke {
                instance: untrusted_inst,
                surface: untrusted_surf,
                control: "Probe Unauth",
                input: None,
                now_ms: 1_400,
            },
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_400,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect_err("untrusted app without grant must fail closed");
    assert_eq!(unauth_click.phase, DiagnosticPhase::Rights);

    let unauth_direct = reg
        .invoke_action_from_instance(
            untrusted_inst,
            script_action_id,
            Some("evil"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_450,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect_err("direct ungranted instance call must fail closed");
    assert_eq!(unauth_direct.phase, DiagnosticPhase::Rights);

    reg.stop_instance(caller_inst).expect("stop caller app");
    let stopped_caller = reg
        .invoke_action_from_instance(
            caller_inst,
            script_action_id,
            Some("after_stop"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_500,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect_err("stopped caller instance must fail closed");
    assert_eq!(stopped_caller.phase, DiagnosticPhase::Rights);

    let svc_frame = reg
        .render_instance(svc_inst, 1_550, &mut eval, &telemetry, None)
        .expect("render target after rejected calls");
    assert!(
        svc_frame.texts.iter().any(|t| t == "Count 4 (app2_direct)"),
        "denied callers must never mutate shared state: {:?}",
        svc_frame.texts
    );

    let hop_action_id = reg
        .publish_action(
            "relay.hop",
            "Relay Hop",
            AppActionTarget::ScriptAction {
                app_name: String::from("relay_app"),
                instance: None,
                handler: String::from("relay"),
                arg: None,
            },
            &mut tasks,
        )
        .expect("publish relay action");
    let relay_code = format!(
        r#"
fn relay(tag) {{
    invoke_action({}, tag);
    1
}}
fn App() {{ Text("Relay"); }}
"#,
        script_action_id.0
    );
    commit_app(
        &mut reg,
        &mut eval,
        "relay_app",
        "Relay App",
        &relay_code,
        AppRights::standard_ui().with_action(script_action_id),
        PreviewInteraction::Passive,
    );
    let _relay_inst = reg.spawn_instance("relay_app", None, false).unwrap();
    let _ = reg
        .invoke_action_with_arg(
            hop_action_id,
            ActionCaller::Launcher,
            Some("via_relay"),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_600,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("valid 2-hop chain succeeds");
    let after_relay = reg
        .render_instance(svc_inst, 1_650, &mut eval, &telemetry, None)
        .expect("render target after relay");
    assert!(after_relay.texts.iter().any(|t| t == "Count 5 (via_relay)"));

    let ping_id = reg
        .publish_action(
            "cycle.ping",
            "Ping",
            AppActionTarget::ScriptAction {
                app_name: String::from("ping_app"),
                instance: None,
                handler: String::from("step"),
                arg: None,
            },
            &mut tasks,
        )
        .expect("publish ping");
    let pong_id = reg
        .publish_action(
            "cycle.pong",
            "Pong",
            AppActionTarget::ScriptAction {
                app_name: String::from("pong_app"),
                instance: None,
                handler: String::from("step"),
                arg: None,
            },
            &mut tasks,
        )
        .expect("publish pong");
    let ping_code = format!(
        "fn step() {{ invoke_action({}); 1 }}\nfn App() {{ Text(\"Ping\"); }}",
        pong_id.0
    );
    let pong_code = format!(
        "fn step() {{ invoke_action({}); 1 }}\nfn App() {{ Text(\"Pong\"); }}",
        ping_id.0
    );
    commit_app(
        &mut reg,
        &mut eval,
        "ping_app",
        "Ping",
        &ping_code,
        AppRights::standard_ui().with_action(pong_id),
        PreviewInteraction::Passive,
    );
    commit_app(
        &mut reg,
        &mut eval,
        "pong_app",
        "Pong",
        &pong_code,
        AppRights::standard_ui().with_action(ping_id),
        PreviewInteraction::Passive,
    );
    let _ = reg.spawn_instance("ping_app", None, false).unwrap();
    let _ = reg.spawn_instance("pong_app", None, false).unwrap();

    let cycle_err = reg
        .invoke_action(
            ping_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_700,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect_err("cyclic cross-app action invocation must fail closed");
    assert_eq!(
        cycle_err.classify_code(),
        DiagnosticCode::ResourceLimitExceeded
    );
    assert!(
        cycle_err.message.contains("cyclic"),
        "expected cycle diagnostic, got: {}",
        cycle_err.message
    );
}

#[test]
fn two_same_title_instances_receive_independent_inputs_state_and_semantics() {
    let mut reg = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    let telemetry = StaticTelemetry { cpu: None };

    let notes_counter_code = r#"
fn add_delta(raw) {
    let count = remember("count", || mutable_state(0));
    count.set(count.get() + 10);
    count.get()
}

fn App() {
    let count = remember("count", || mutable_state(0));
    let enabled = remember("enabled", || mutable_state(false));
    let note = remember_text_state("note", "empty");
    Column(|| {
        Text("Val " + count.get());
        Text("Note: " + note.text());
        Text("Flag: " + if enabled.get() { "on" } else { "off" });
        Button("+1", || { count.set(count.get() + 1); });
        Switch(enabled.get(), |v| { enabled.set(v); });
        TextField(note);
    });
}
"#;
    let slider_app_code = r#"
fn App() {
    let gain = remember("gain", || mutable_state(0.25));
    Column(|| {
        Text("Gain " + int(gain.get() * 100) + "%");
        Slider(gain.get(), |v| { gain.set(v); }, 0.0, 1.0);
    });
}
"#;

    commit_app(
        &mut reg,
        &mut eval,
        "notes_counter",
        "Workspace",
        notes_counter_code,
        AppRights::standard_ui(),
        PreviewInteraction::AutoFirst,
    );
    commit_app(
        &mut reg,
        &mut eval,
        "gain_panel",
        "Workspace",
        slider_app_code,
        AppRights::standard_ui(),
        PreviewInteraction::AutoFirst,
    );

    let st_a = reg
        .spawn_instance("notes_counter", Some("Workspace"), true)
        .expect("spawn instance A");
    let st_b = reg
        .spawn_instance("notes_counter", Some("Workspace"), true)
        .expect("spawn instance B");
    let st_c = reg
        .spawn_instance("gain_panel", Some("Workspace"), true)
        .expect("spawn distinct app C with identical title");

    let inst_a = st_a.instance_id().unwrap();
    let surf_a = st_a.surface_id().unwrap();
    let inst_b = st_b.instance_id().unwrap();
    let surf_b = st_b.surface_id().unwrap();
    let inst_c = st_c.instance_id().unwrap();
    let surf_c = st_c.surface_id().unwrap();

    assert_ne!(inst_a, inst_b);
    assert_ne!(inst_a, inst_c);
    assert_ne!(inst_b, inst_c);
    assert_ne!(surf_a, surf_b);
    assert_ne!(surf_b, surf_c);
    assert_eq!(reg.instances_with_title("Workspace").len(), 3);

    let _ = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a,
                control: "+1",
                input: None,
                now_ms: 2_000,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("click A #1");
    let _ = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a,
                control: "+1",
                input: None,
                now_ms: 2_010,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("click A #2");
    let _ = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a,
                control: "note",
                input: Some("alpha"),
                now_ms: 2_020,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("edit text A");
    let frame_a = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a,
                control: "switch#2",
                input: None,
                now_ms: 2_030,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("toggle switch A");
    assert!(frame_a.texts.iter().any(|t| t == "Val 2"));
    assert!(frame_a.texts.iter().any(|t| t == "Note: alpha"));
    assert!(frame_a.texts.iter().any(|t| t == "Flag: on"));

    let _ = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_b,
                surface: surf_b,
                control: "+1",
                input: None,
                now_ms: 2_040,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("click B #1");
    let frame_b = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_b,
                surface: surf_b,
                control: "note",
                input: Some("beta"),
                now_ms: 2_050,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("edit text B");
    assert!(frame_b.texts.iter().any(|t| t == "Val 1"));
    assert!(frame_b.texts.iter().any(|t| t == "Note: beta"));
    assert!(frame_b.texts.iter().any(|t| t == "Flag: off"));

    let frame_c = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_c,
                surface: surf_c,
                control: "slider#1",
                input: Some("0.75"),
                now_ms: 2_060,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("set slider C");
    assert!(frame_c.texts.iter().any(|t| t == "Gain 75%"));

    let b_only_action = reg
        .publish_action(
            "workspace.b_plus10",
            "Boost B",
            AppActionTarget::ScriptAction {
                app_name: String::from("notes_counter"),
                instance: Some(inst_b),
                handler: String::from("add_delta"),
                arg: None,
            },
            &mut tasks,
        )
        .expect("publish instance-bound action for B");
    let _ = reg
        .invoke_action(
            b_only_action,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 2_070,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .expect("invoke action targeting only instance B");

    let check_a = reg
        .render_instance(inst_a, 2_080, &mut eval, &telemetry, None)
        .expect("render A");
    let check_b = reg
        .render_instance(inst_b, 2_080, &mut eval, &telemetry, None)
        .expect("render B");
    assert!(check_a.texts.iter().any(|t| t == "Val 2"));
    assert!(check_a.texts.iter().any(|t| t == "Note: alpha"));
    assert!(check_a.texts.iter().any(|t| t == "Flag: on"));
    assert!(check_b.texts.iter().any(|t| t == "Val 11"));
    assert!(check_b.texts.iter().any(|t| t == "Note: beta"));
    assert!(check_b.texts.iter().any(|t| t == "Flag: off"));

    let cross_surface_err = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_b,
                control: "+1",
                input: None,
                now_ms: 2_090,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect_err("cross-instance surface mismatch must fail closed");
    assert_eq!(cross_surface_err.phase, DiagnosticPhase::Commit);

    reg.close_surface(inst_a, surf_a).expect("close surface A");
    let closed_err = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a,
                control: "+1",
                input: None,
                now_ms: 2_100,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect_err("retired surface must reject input");
    assert_eq!(closed_err.phase, DiagnosticPhase::Commit);

    let surf_a2: SurfaceId = reg.open_surface(inst_a).expect("reopen surface A");
    assert_ne!(surf_a2, surf_a);
    let reopened_a = reg
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_a,
                surface: surf_a2,
                control: "+1",
                input: None,
                now_ms: 2_110,
            },
            &mut eval,
            &telemetry,
            None,
        )
        .expect("reopened surface accepts input cleanly");
    assert!(reopened_a.texts.iter().any(|t| t == "Val 3"));
    assert!(reopened_a.texts.iter().any(|t| t == "Note: alpha"));
}

#[test]
fn repeated_requests_reuse_existing_task_and_periodic_sampler_without_duplicates() {
    let mut reg = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut eval = HostedCranScriptEvaluator::default();
    let mut timeline = RecordedTelemetryTimeline::new();
    timeline.push_sample(
        0,
        OptionalTelemetrySample {
            cpu_c: Some(50),
            ..Default::default()
        },
    );
    timeline.push_sample(
        250,
        OptionalTelemetrySample {
            cpu_c: Some(52),
            ..Default::default()
        },
    );
    timeline.push_sample(
        500,
        OptionalTelemetrySample {
            cpu_c: None,
            ..Default::default()
        },
    );
    timeline.push_sample(
        750,
        OptionalTelemetrySample {
            cpu_c: Some(61),
            ..Default::default()
        },
    );
    timeline.push_sample(
        1_000,
        OptionalTelemetrySample {
            cpu_c: Some(64),
            ..Default::default()
        },
    );
    timeline.push_sample(
        1_850,
        OptionalTelemetrySample {
            cpu_c: Some(71),
            ..Default::default()
        },
    );

    let task_action_id = reg
        .publish_action(
            "cpu.task.primary",
            "Watch CPU Task",
            AppActionTarget::TaskSampler {
                task_name: String::from("cpu_watch"),
                source: String::from("cpu_c 500 8 4 line"),
                open_surface: false,
                share_sampler: true,
            },
            &mut tasks,
        )
        .expect("publish task sampler");
    let task_alias_id = reg
        .publish_action(
            "cpu.task.alias",
            "Watch CPU Alias",
            AppActionTarget::TaskSampler {
                task_name: String::from("cpu_watch_alias"),
                source: String::from("cpu_c 500 8 4 line"),
                open_surface: false,
                share_sampler: true,
            },
            &mut tasks,
        )
        .expect("publish compatible alias task sampler");

    let watcher_code = r#"
fn sample_temp(tag) {
    let ticks = remember("ticks", || mutable_state(0));
    let missing = remember("missing", || mutable_state(0));
    let peak = remember("peak", || mutable_state(0));
    let latest = remember("latest", || mutable_state(-1));
    ticks.set(ticks.get() + 1);
    let reading = temp_cpu();
    if reading == null {
        missing.set(missing.get() + 1);
        latest.set(-1);
    } else {
        latest.set(reading);
        if reading > peak.get() {
            peak.set(reading);
        }
    }
    ticks.get()
}

fn App() {
    let ticks = remember("ticks", || mutable_state(0));
    let missing = remember("missing", || mutable_state(0));
    let peak = remember("peak", || mutable_state(0));
    Column(|| {
        Text("Ticks " + ticks.get());
        Text("Missing " + missing.get());
        Text("Peak " + peak.get());
    });
}
"#;
    commit_app(
        &mut reg,
        &mut eval,
        "thermal_watcher",
        "Thermal Watcher",
        watcher_code,
        AppRights::standard_ui()
            .with_timers(true)
            .with_sensor(Sensor::Cpu),
        PreviewInteraction::Passive,
    );
    commit_app(
        &mut reg,
        &mut eval,
        "no_timer_app",
        "No Timers",
        "fn tick() { 1 }\nfn App() { Text(\"Static\"); }",
        AppRights::standard_ui().with_timers(false),
        PreviewInteraction::Passive,
    );

    let denied_sampler_id = reg
        .publish_action(
            "sampler.denied",
            "Denied Sampler",
            AppActionTarget::PeriodicSampler {
                app_name: String::from("no_timer_app"),
                handler: String::from("tick"),
                arg: None,
                interval_ms: 250,
                open_surface: false,
            },
            &mut tasks,
        )
        .expect("publish denied sampler target");
    let denied_err = reg
        .invoke_action(
            denied_sampler_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 0,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect_err("app without allow_timers must fail closed");
    assert_eq!(denied_err.phase, DiagnosticPhase::Rights);
    assert_eq!(reg.instances().len(), 0);

    let periodic_id = reg
        .publish_action(
            "thermal.sampler.primary",
            "Start Thermal Sampler",
            AppActionTarget::PeriodicSampler {
                app_name: String::from("thermal_watcher"),
                handler: String::from("sample_temp"),
                arg: Some(String::from("cpu")),
                interval_ms: 250,
                open_surface: false,
            },
            &mut tasks,
        )
        .expect("publish periodic sampler");
    let periodic_alias_id = reg
        .publish_action(
            "thermal.sampler.alias",
            "Reuse Thermal Sampler",
            AppActionTarget::PeriodicSampler {
                app_name: String::from("thermal_watcher"),
                handler: String::from("sample_temp"),
                arg: Some(String::from("cpu")),
                interval_ms: 250,
                open_surface: true,
            },
            &mut tasks,
        )
        .expect("publish alias periodic sampler");

    let launcher_app_code = format!(
        r#"
fn App() {{
    Column(|| {{
        Text("Companion");
        Button("Start Task", || {{ invoke_action({}); }});
        Button("Start Periodic", || {{ invoke_action({}); }});
    }});
}}
"#,
        task_action_id.0, periodic_id.0
    );
    commit_app(
        &mut reg,
        &mut eval,
        "companion_app",
        "Companion",
        &launcher_app_code,
        AppRights::standard_ui()
            .with_action(task_action_id)
            .with_action(periodic_id),
        PreviewInteraction::AutoFirst,
    );
    let comp_status = reg
        .spawn_instance("companion_app", None, true)
        .expect("spawn companion app");
    let comp_inst = comp_status.instance_id().unwrap();
    let comp_surf = comp_status.surface_id().unwrap();

    let t1 = match reg
        .invoke_action(
            task_action_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 0,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("launcher starts task sampler")
    {
        ActionDispatchResult::Task(l) => l,
        other => panic!("expected Task launch, got {other:?}"),
    };
    assert!(!t1.reused_sampler);
    assert_eq!(t1.caller, ActionCaller::Launcher);
    assert_eq!(
        tasks
            .tasks()
            .iter()
            .filter(|t| t.status().run.is_some())
            .count(),
        1
    );

    let t2 = match reg
        .invoke_action(
            task_action_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 100,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("chat reuses task sampler")
    {
        ActionDispatchResult::Task(l) => l,
        other => panic!("expected Task launch, got {other:?}"),
    };
    assert!(t2.reused_sampler);
    assert_eq!(t2.caller, ActionCaller::Chat);
    assert_eq!(t2.instance, t1.instance);

    let (_cf, app2_task_dispatches) = reg
        .invoke_instance_with_actions(
            InstanceControlInvoke {
                instance: comp_inst,
                surface: comp_surf,
                control: "Start Task",
                input: None,
                now_ms: 120,
            },
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 120,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("app2 reuses task sampler");
    assert_eq!(app2_task_dispatches.len(), 1);
    match &app2_task_dispatches[0] {
        ActionDispatchResult::Task(l) => {
            assert!(l.reused_sampler);
            assert_eq!(l.caller, ActionCaller::GeneratedApp(comp_inst));
            assert_eq!(l.instance, t1.instance);
        }
        other => panic!("expected Task reuse from app2, got {other:?}"),
    }

    let t_alias = match reg
        .invoke_action(
            task_alias_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 150,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("compatible alias reuses running task sampler")
    {
        ActionDispatchResult::Task(l) => l,
        other => panic!("expected Task alias reuse, got {other:?}"),
    };
    assert!(t_alias.reused_sampler);
    assert_eq!(t_alias.instance, t1.instance);
    assert_eq!(
        tasks
            .tasks()
            .iter()
            .filter(|t| t.status().run.is_some())
            .count(),
        1
    );

    tasks
        .apply(&t1.task_name, TaskAction::Stop, 200, |_| Ok(()))
        .expect("stop task sampler");
    let t_restart = match reg
        .invoke_action(
            task_action_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 220,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("restart stopped task sampler")
    {
        ActionDispatchResult::Task(l) => l,
        other => panic!("expected fresh Task launch, got {other:?}"),
    };
    assert!(!t_restart.reused_sampler);
    assert_ne!(t_restart.instance, t1.instance);

    let mut clock = FakeClock::new(0);
    timeline.set_time_ms(clock.now_ms);
    let (p1_inst, p1_timer) = match reg
        .invoke_action(
            periodic_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: clock.now_ms,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("launcher starts periodic sampler")
    {
        ActionDispatchResult::PeriodicSampler {
            caller,
            instance,
            surface,
            timer_id,
            reused_sampler,
            active_samplers,
            ..
        } => {
            assert_eq!(caller, ActionCaller::Launcher);
            assert!(!reused_sampler);
            assert!(surface.is_none());
            assert_eq!(active_samplers, 1);
            (instance, timer_id)
        }
        other => panic!("expected PeriodicSampler, got {other:?}"),
    };

    clock.advance(50);
    match reg
        .invoke_action(
            periodic_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: clock.now_ms,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("chat reuses periodic sampler")
    {
        ActionDispatchResult::PeriodicSampler {
            caller,
            instance,
            timer_id,
            reused_sampler,
            active_samplers,
            ..
        } => {
            assert_eq!(caller, ActionCaller::Chat);
            assert!(reused_sampler);
            assert_eq!(instance, p1_inst);
            assert_eq!(timer_id, p1_timer);
            assert_eq!(active_samplers, 1);
        }
        other => panic!("expected reused PeriodicSampler, got {other:?}"),
    }

    clock.advance(50);
    let (_cf2, app2_periodic) = reg
        .invoke_instance_with_actions(
            InstanceControlInvoke {
                instance: comp_inst,
                surface: comp_surf,
                control: "Start Periodic",
                input: None,
                now_ms: clock.now_ms,
            },
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: clock.now_ms,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("app2 reuses periodic sampler");
    assert_eq!(app2_periodic.len(), 1);
    match &app2_periodic[0] {
        ActionDispatchResult::PeriodicSampler {
            caller,
            instance,
            timer_id,
            reused_sampler,
            active_samplers,
            ..
        } => {
            assert_eq!(*caller, ActionCaller::GeneratedApp(comp_inst));
            assert!(*reused_sampler);
            assert_eq!(*instance, p1_inst);
            assert_eq!(*timer_id, p1_timer);
            assert_eq!(*active_samplers, 1);
        }
        other => panic!("expected app2 PeriodicSampler reuse, got {other:?}"),
    }

    clock.advance(50);
    match reg
        .invoke_action(
            periodic_alias_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: clock.now_ms,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("alias reuses periodic sampler and attaches surface")
    {
        ActionDispatchResult::PeriodicSampler {
            instance,
            surface,
            timer_id,
            reused_sampler,
            active_samplers,
            ..
        } => {
            assert!(reused_sampler);
            assert_eq!(instance, p1_inst);
            assert_eq!(timer_id, p1_timer);
            assert!(surface.is_some());
            assert_eq!(active_samplers, 1);
        }
        other => panic!("expected alias PeriodicSampler reuse, got {other:?}"),
    }
    assert_eq!(
        reg.active_sampler_count("thermal_watcher", "sample_temp"),
        1
    );

    let mut total_fired = 0usize;
    for target_ms in [250u64, 500, 750, 1_000] {
        clock.now_ms = target_ms;
        timeline.set_time_ms(target_ms);
        let outcomes = reg.tick_timers(clock.now_ms, &mut eval, &timeline, None);
        assert_eq!(
            outcomes.len(),
            1,
            "exactly 1 sampler must tick at {target_ms}ms without duplicates"
        );
        assert_eq!(outcomes[0].instance, p1_inst);
        assert_eq!(outcomes[0].timer_id, p1_timer);
        assert!(outcomes[0].result.is_ok());
        total_fired += outcomes.len();
    }
    assert_eq!(total_fired, 4);

    let watcher_frame = reg
        .render_instance(p1_inst, clock.now_ms, &mut eval, &timeline, None)
        .expect("render watcher after 4 ticks");
    assert!(watcher_frame.texts.iter().any(|t| t == "Ticks 4"));
    assert!(watcher_frame.texts.iter().any(|t| t == "Missing 1"));
    assert!(watcher_frame.texts.iter().any(|t| t == "Peak 64"));

    reg.stop_instance(p1_inst).expect("stop periodic sampler");
    assert_eq!(
        reg.active_sampler_count("thermal_watcher", "sample_temp"),
        0
    );
    for stopped_ms in [1_250u64, 1_500] {
        clock.now_ms = stopped_ms;
        timeline.set_time_ms(stopped_ms);
        let outcomes = reg.tick_timers(clock.now_ms, &mut eval, &timeline, None);
        assert!(outcomes.is_empty(), "stopped sampler must fire 0 ticks");
    }

    clock.now_ms = 1_600;
    timeline.set_time_ms(clock.now_ms);
    let (p2_inst, p2_timer) = match reg
        .invoke_action(
            periodic_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: clock.now_ms,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("fresh periodic sampler after stop")
    {
        ActionDispatchResult::PeriodicSampler {
            instance,
            timer_id,
            reused_sampler,
            active_samplers,
            ..
        } => {
            assert!(!reused_sampler);
            assert_ne!(instance, p1_inst);
            assert_ne!(timer_id, p1_timer);
            assert_eq!(active_samplers, 1);
            (instance, timer_id)
        }
        other => panic!("expected restarted PeriodicSampler, got {other:?}"),
    };
    clock.now_ms = 1_850;
    timeline.set_time_ms(clock.now_ms);
    let restarted_ticks = reg.tick_timers(clock.now_ms, &mut eval, &timeline, None);
    assert_eq!(restarted_ticks.len(), 1);
    assert_eq!(restarted_ticks[0].instance, p2_inst);
    assert_eq!(restarted_ticks[0].timer_id, p2_timer);

    let open_singleton_id = reg
        .publish_action(
            "singleton.open",
            "Open Singleton",
            AppActionTarget::OpenApp {
                app_name: String::from("no_timer_app"),
                singleton: true,
                open_surface: true,
            },
            &mut tasks,
        )
        .expect("publish singleton open");
    let first_open = match reg
        .invoke_action(
            open_singleton_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_900,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("first singleton open")
    {
        ActionDispatchResult::AppInstance {
            instance,
            reused_instance,
            ..
        } => {
            assert!(!reused_instance);
            instance
        }
        other => panic!("expected AppInstance, got {other:?}"),
    };
    match reg
        .invoke_action(
            open_singleton_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_910,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("second singleton open reuses")
    {
        ActionDispatchResult::AppInstance {
            instance,
            reused_instance,
            ..
        } => {
            assert!(reused_instance);
            assert_eq!(instance, first_open);
        }
        other => panic!("expected reused AppInstance, got {other:?}"),
    }
    reg.stop_instance(first_open)
        .expect("stop singleton instance");
    match reg
        .invoke_action(
            open_singleton_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 1_920,
                telemetry: &timeline,
            },
            |_| Ok(()),
        )
        .expect("reopen after stop spawns fresh singleton without panicking")
    {
        ActionDispatchResult::AppInstance {
            instance,
            reused_instance,
            ..
        } => {
            assert!(!reused_instance);
            assert_ne!(instance, first_open);
        }
        other => panic!("expected fresh AppInstance after stop, got {other:?}"),
    }
}
