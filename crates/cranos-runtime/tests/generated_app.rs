use cranos_runtime::generated_app::{
    ActionInvokeEnv, AppActionTarget, AppEvaluator, AppHost, AppRegistry, AppRights,
    AppStateSnapshot, CandidateSpec, DiagnosticPhase, EvaluatedFrame, FakeClock,
    InstanceControlInvoke, LiveActionSink, LiveTelemetry, PreviewDiagnostic, PreviewInteraction,
    PreviewServices, RecordedTelemetry, StateValue, authorize_intrinsic,
};
use cranos_runtime::lifecycle::{ActionId, Command};
use cranos_runtime::tasks::{ActionCaller, Registry as TaskRegistry, Sensor};

struct NoopTelemetry;
impl LiveTelemetry for NoopTelemetry {
    fn sensor(&self, _sensor: Sensor) -> Option<u32> {
        None
    }
    fn task_value(&self, _name: &str, _field: &str) -> Result<Option<u32>, &'static str> {
        Ok(None)
    }
}

struct RecordedLiveTelemetry<'a>(&'a RecordedTelemetry);
impl LiveTelemetry for RecordedLiveTelemetry<'_> {
    fn sensor(&self, sensor: Sensor) -> Option<u32> {
        self.0.sensor(sensor)
    }
    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        self.0.task_value(name, field)
    }
}

/// Deterministic test evaluator implementing [`AppEvaluator`] cleanly for declarative mini-scripts.
/// Supports:
/// - `NoSuchControl()` -> `DiagnosticPhase::Controls` (`unknown control 'NoSuchControl'`)
/// - `bad_first_frame()` -> `DiagnosticPhase::FirstFrame`
/// - `file_write(...)` / `mmio_write32(...)` -> `authorize_intrinsic` (`DiagnosticPhase::Rights`)
/// - `sensor(<key>)` -> reads optional sensor through `AppHost` preserving `None` as `StateValue::Null`
/// - `timer(<ms>)` -> schedules timer through `AppHost`
/// - `init(<slot>,<val>)` -> initializes state slot ONLY if absent (compatible upgrade)
/// - `step(<n>)` -> sets `step` slot
/// - `button(<label>, inc:<slot>)` / `button(<label>, crash)` / `input(<field>)` -> emits controls
/// - `text(<literal>)` / `text_slot(<slot>)` -> renders text & exposes queries
#[derive(Default)]
struct ScriptTestEvaluator;

impl ScriptTestEvaluator {
    fn statements(code: &str) -> Result<Vec<&str>, PreviewDiagnostic> {
        let trimmed = code.trim();
        let body = trimmed
            .strip_prefix("fn App(){")
            .and_then(|s| s.strip_suffix('}'))
            .or_else(|| trimmed.strip_prefix("fn App() {").and_then(|s| s.strip_suffix('}')))
            .ok_or_else(|| PreviewDiagnostic::parse("expected 'fn App() { ... }'"))?;
        Ok(body
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect())
    }
}

impl AppEvaluator for ScriptTestEvaluator {
    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        for stmt in Self::statements(code)? {
            if let Some(name) = stmt.split('(').next().map(str::trim) {
                let starts_upper = name.starts_with(|c: char| c.is_ascii_uppercase());
                if starts_upper && !matches!(name, "Text" | "Button" | "TextField" | "Column") {
                    return Err(PreviewDiagnostic::controls(format!(
                        "unknown control '{name}'"
                    )));
                }
            }
        }
        Ok(())
    }

    fn eval_frame(
        &mut self,
        code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let mut frame = EvaluatedFrame::default();
        for stmt in Self::statements(code)? {
            if let Some(call) = stmt.strip_suffix(')')
                && let Some((name, args)) = call.split_once('(')
            {
                let name = name.trim();
                let args = args.trim();
                authorize_intrinsic(name, host.rights())?;
                match name {
                    "NoSuchControl" => {
                        return Err(PreviewDiagnostic::controls(
                            "unknown control 'NoSuchControl'",
                        ));
                    }
                    "bad_first_frame" => {
                        return Err(PreviewDiagnostic::first_frame(
                            "runtime evaluation error in App()",
                        ));
                    }
                    "timer" => {
                        let ms = args
                            .parse::<u64>()
                            .map_err(|_| PreviewDiagnostic::first_frame("invalid timer duration"))?;
                        host.schedule_timer(ms)?;
                    }
                    "sensor" => {
                        let s = match args {
                            "cpu_c" => Sensor::Cpu,
                            "gpu_c" => Sensor::Gpu,
                            "cpu_fan_pct" => Sensor::CpuFan,
                            "gpu_fan_pct" => Sensor::GpuFan,
                            "cpu_w" => Sensor::Power,
                            "cpu_mhz" => Sensor::Clock,
                            other => {
                                return Err(PreviewDiagnostic::first_frame(format!(
                                    "unknown sensor '{other}'"
                                )))
                            }
                        };
                        let val = host.read_sensor(s)?;
                        let sv = StateValue::from_optional_u32(val);
                        state.set_query(format!("sensor:{args}"), sv.clone());
                        frame.queries.push((format!("sensor:{args}"), sv));
                    }
                    "task_val" => {
                        let (tname, field) = args
                            .split_once(',')
                            .ok_or_else(|| PreviewDiagnostic::first_frame("task_val(name,field)"))?;
                        let val = host.read_task_value(tname.trim(), field.trim())?;
                        let sv = StateValue::from_optional_u32(val);
                        state.set_query(format!("task:{}", field.trim()), sv.clone());
                        frame.queries.push((format!("task:{}", field.trim()), sv));
                    }
                    "init" => {
                        let (slot, raw) = args
                            .split_once(',')
                            .ok_or_else(|| PreviewDiagnostic::parse("init(slot,int)"))?;
                        let key = slot.trim();
                        if state.slot(key).is_none() {
                            let val = raw
                                .trim()
                                .parse::<i64>()
                                .map_err(|_| PreviewDiagnostic::parse("expected integer init"))?;
                            state.set_slot(key, StateValue::Int(val));
                        }
                    }
                    "Text" => {
                        frame.node_count += 1;
                        if let Some(slot_name) = args.strip_prefix('@') {
                            let rendered = match state.slot(slot_name) {
                                Some(StateValue::Int(n)) => format!("{slot_name}={n}"),
                                Some(StateValue::Str(s)) => format!("{slot_name}={s}"),
                                Some(StateValue::Null) | None => format!("{slot_name}=null"),
                                Some(other) => format!("{slot_name}={other:?}"),
                            };
                            frame.texts.push(rendered);
                        } else {
                            frame.texts.push(args.to_owned());
                        }
                    }
                    "Button" => {
                        frame.node_count += 1;
                        let label = args
                            .split(',')
                            .next()
                            .unwrap_or("Button")
                            .trim()
                            .trim_matches('"');
                        frame.interactive_controls.push(label.to_owned());
                    }
                    "TextField" => {
                        frame.node_count += 1;
                        frame
                            .interactive_controls
                            .push(args.trim().trim_matches('"').to_owned());
                    }
                    _ => {
                        return Err(PreviewDiagnostic::first_frame(format!(
                            "undefined function '{name}'"
                        )));
                    }
                }
            } else {
                return Err(PreviewDiagnostic::parse(format!(
                    "malformed statement '{stmt}'"
                )));
            }
        }
        state.set_query(
            "clock_ms",
            StateValue::Int(host.now_ms() as i64),
        );
        Ok(frame)
    }

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let mut matched = false;
        for stmt in Self::statements(code)? {
            if let Some(args) = stmt
                .strip_prefix("Button(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let mut parts = args.split(',').map(str::trim);
                let lbl = parts.next().unwrap_or("").trim_matches('"');
                if lbl == control {
                    matched = true;
                    let action = parts.next().unwrap_or("");
                    if action == "crash" {
                        return Err(PreviewDiagnostic::interaction(
                            Some(control.to_owned()),
                            "button handler trapped",
                        ));
                    } else if let Some(rest) = action.strip_prefix("inc:") {
                        let (slot, by) = rest.split_once(':').unwrap_or((rest, "1"));
                        let delta = by.parse::<i64>().unwrap_or(1);
                        let cur = match state.slot(slot) {
                            Some(StateValue::Int(v)) => *v,
                            _ => 0,
                        };
                        state.set_slot(slot, StateValue::Int(cur + delta));
                    } else if action == "write_disk" {
                        host.stage_write("/ram/escape", "denied")?;
                    } else if let Some(raw_id) = action.strip_prefix("action:") {
                        let aid = ActionId(raw_id.parse::<u64>().unwrap_or(0));
                        host.invoke_action(aid, ActionCaller::GeneratedApp(cranos_runtime::lifecycle::InstanceId(0)))?;
                    } else if let Some(ms_str) = action.strip_prefix("timer:") {
                        let ms = ms_str.parse::<u64>().unwrap_or(100);
                        host.schedule_timer(ms)?;
                    }
                    break;
                }
            } else if let Some(args) = stmt
                .strip_prefix("TextField(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let field_key = args.trim().trim_matches('"');
                if field_key == control {
                    matched = true;
                    state.set_text(field_key, input.unwrap_or("preview_text"));
                    break;
                }
            }
        }
        if !matched {
            return Err(PreviewDiagnostic::interaction(
                Some(control.to_owned()),
                format!("unknown control '{control}'"),
            ));
        }
        self.eval_frame(code, state, host)
    }

    fn query_output(
        &mut self,
        _code: &str,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        if frame.node_count == 0 && frame.queries.is_empty() && state.query_outputs.is_empty() {
            return Err(PreviewDiagnostic::query(
                "preview produced empty UI tree and no query output",
            ));
        }
        let mut out = state.query_outputs.clone();
        if !frame.texts.is_empty() {
            out.push((
                "texts".into(),
                StateValue::List(frame.texts.iter().cloned().map(StateValue::Str).collect()),
            ));
        }
        Ok(out)
    }
}

#[test]
fn fake_clock_and_optional_sensor_telemetry_preserve_none_without_inventing_zeros() {
    // 1) Task registry sample stream with missing sensor (`None`) gaps.
    let mut tasks = TaskRegistry::new();
    tasks
        .apply("thermal", cranos_runtime::tasks::Action::Run("cpu_c 250 8 2 line"), 0, |_| Ok(()))
        .unwrap();
    let readings = [(0, None), (250, Some(64)), (500, None), (750, Some(72))];
    for (ms, reading) in readings {
        tasks.tick(ms, |sensor| {
            assert_eq!(sensor, Sensor::Cpu);
            reading
        });
    }
    let thermal = tasks.get("thermal").unwrap();
    // Missing reads MUST stay None (never invented 0); moving mean(2) stays None over gaps.
    assert_eq!(thermal.latest(), Some(72));
    assert_eq!(thermal.peak(), Some(72));
    assert_eq!(thermal.series(), vec![None, None, None, None]);
    tasks.tick(1000, |_| None);
    let thermal = tasks.get("thermal").unwrap();
    assert_eq!(thermal.latest(), None);
    assert!(
        thermal
            .report()
            .contains("plotted_average=unavailable [raw] latest=unavailable peak=72")
    );

    // 2) Generated app reading optional telemetry through PreviewServices & FakeClock.
    let mut telemetry = RecordedTelemetry::default();
    telemetry.set_sensor(Sensor::Cpu, None);
    telemetry.set_sensor(Sensor::Gpu, Some(68));
    telemetry.set_task("thermal", None, Some(72));

    let rights = AppRights::isolated()
        .with_sensor(Sensor::Cpu)
        .with_sensor(Sensor::Gpu)
        .with_task_queries(true);
    let clock = FakeClock::new(1_250);
    let mut services = PreviewServices::new(rights.clone(), clock, telemetry);

    let reg = AppRegistry::new();
    let mut eval = ScriptTestEvaluator;
    let verified = reg
        .stage_candidate(
            CandidateSpec {
                name: "sensors",
                title: "Sensor Inspector",
                code: "fn App() { sensor(cpu_c); sensor(gpu_c); task_val(thermal, latest); Text(ready); }",
                schema_version: 1,
                rights,
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut services,
        )
        .unwrap();

    assert_eq!(
        verified.pre_interaction_state().query("sensor:cpu_c"),
        Some(&StateValue::Null)
    );
    assert_eq!(
        verified.pre_interaction_state().query("sensor:gpu_c"),
        Some(&StateValue::Int(68))
    );
    assert_eq!(
        verified.pre_interaction_state().query("task:latest"),
        Some(&StateValue::Null)
    );
    assert_eq!(
        verified.pre_interaction_state().query("clock_ms"),
        Some(&StateValue::Int(1_250))
    );

    // Ungranted sensor read MUST fail with Rights diagnostic rather than returning 0.
    let mut restricted_services = PreviewServices::new(
        AppRights::isolated(),
        FakeClock::new(500),
        RecordedTelemetry::default(),
    );
    let err = reg
        .stage_candidate(
            CandidateSpec {
                name: "denied_sensor",
                title: "Denied",
                code: "fn App() { sensor(cpu_c); Text(ok); }",
                schema_version: 1,
                rights: AppRights::isolated(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut restricted_services,
        )
        .unwrap_err();
    assert_eq!(err.phase, DiagnosticPhase::Rights);
}

#[test]
fn action_id_invocation_deduplicates_sampler_across_callers_and_separates_same_title_instances() {
    let mut reg = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut eval = ScriptTestEvaluator;

    // Publish a shared telemetry monitor action by stable ActionId.
    let gpu_action_id: ActionId = reg
        .publish_action(
            "gpu.monitor",
            "GPU Thermal",
            AppActionTarget::TaskSampler {
                task_name: "gpu_mon".into(),
                source: "gpu_c 250 16 1 line".into(),
                open_surface: false,
                share_sampler: true,
            },
            &mut tasks,
        )
        .unwrap();
    // Second published action bound to the exact same sampler cadence.
    let shared_alias_id: ActionId = reg
        .publish_action(
            "chat.gpu_widget",
            "GPU Widget",
            AppActionTarget::TaskSampler {
                task_name: "chat_gpu".into(),
                source: "gpu_c 250 16 1 bars".into(),
                open_surface: true,
                share_sampler: true,
            },
            &mut tasks,
        )
        .unwrap();

    let telemetry = RecordedLiveTelemetry(&RecordedTelemetry::default());
    // 1. Launcher invokes gpu.monitor -> starts ONE sampler.
    let res1 = reg
        .invoke_action(
            gpu_action_id,
            ActionCaller::Launcher,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 0,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    let first_instance = match res1 {
        cranos_runtime::generated_app::ActionDispatchResult::Task(l) => {
            assert!(!l.reused_sampler);
            assert_eq!(l.sensor, Sensor::Gpu);
            l.instance
        }
        other => panic!("unexpected dispatch: {other:?}"),
    };

    // 2. Chat invokes the SAME ActionId -> reuses running sampler (no duplicate!).
    let res2 = reg
        .invoke_action(
            gpu_action_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 100,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    match res2 {
        cranos_runtime::generated_app::ActionDispatchResult::Task(l) => {
            assert!(l.reused_sampler);
            assert_eq!(l.instance, first_instance);
        }
        other => panic!("unexpected dispatch: {other:?}"),
    }

    // 3. Another generated app invokes both gpu_action_id & compatible shared_alias_id -> STILL ONE sampler!
    let res3 = reg
        .invoke_action(
            gpu_action_id,
            ActionCaller::GeneratedApp(cranos_runtime::lifecycle::InstanceId(999)),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 150,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    let res4 = reg
        .invoke_action(
            shared_alias_id,
            ActionCaller::GeneratedApp(cranos_runtime::lifecycle::InstanceId(1000)),
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut eval,
                now_ms: 160,
                telemetry: &telemetry,
            },
            |_| Ok(()),
        )
        .unwrap();
    match (res3, res4) {
        (
            cranos_runtime::generated_app::ActionDispatchResult::Task(a),
            cranos_runtime::generated_app::ActionDispatchResult::Task(b),
        ) => {
            assert!(a.reused_sampler);
            assert_eq!(a.instance, first_instance);
            assert!(b.reused_sampler);
            assert_eq!(b.instance, first_instance);
        }
        _ => panic!("expected deduplicated task launches"),
    }
    assert_eq!(tasks.tasks().len(), 1);
    let mut read_count = 0usize;
    tasks.tick(250, |s| {
        assert_eq!(s, Sensor::Gpu);
        read_count += 1;
        Some(65)
    });
    assert_eq!(read_count, 1);

    // Now test TWO same-title running generated-app instances with independent state & input!
    let code = "fn App() { init(count,0); Button(Add, inc:count:1); TextField(note); Text(@count); }";
    let mut preview = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(0),
        RecordedTelemetry::default(),
    );
    let verified = reg
        .stage_candidate(
            CandidateSpec {
                name: "counter",
                title: "Same Window Title",
                code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut eval,
            &mut preview,
        )
        .unwrap();
    reg.commit_candidate(verified, |_, _, _| Ok(())).unwrap();

    let s1 = reg.spawn_instance("counter", Some("Inspector"), true).unwrap();
    let s2 = reg.spawn_instance("counter", Some("Inspector"), true).unwrap();
    let inst1 = s1.instance_id().unwrap();
    let surf1 = s1.surface_id().unwrap();
    let inst2 = s2.instance_id().unwrap();
    let surf2 = s2.surface_id().unwrap();
    assert_ne!(inst1, inst2);
    assert_ne!(surf1, surf2);
    assert_eq!(reg.instances_with_title("Inspector"), vec![inst1, inst2]);

    // Invoke strictly by (InstanceId, SurfaceId): inst1 gets +2 and "alpha"; inst2 stays 0 then gets "beta".
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: inst1,
            surface: surf1,
            control: "Add",
            input: None,
            now_ms: 10,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: inst1,
            surface: surf1,
            control: "Add",
            input: None,
            now_ms: 20,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: inst1,
            surface: surf1,
            control: "note",
            input: Some("alpha"),
            now_ms: 30,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: inst2,
            surface: surf2,
            control: "note",
            input: Some("beta"),
            now_ms: 40,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();

    assert_eq!(reg.instance(inst1).unwrap().state.slot("count"), Some(&StateValue::Int(2)));
    assert_eq!(reg.instance(inst1).unwrap().state.text("note"), Some("alpha"));
    assert_eq!(reg.instance(inst2).unwrap().state.slot("count"), Some(&StateValue::Int(0)));
    assert_eq!(reg.instance(inst2).unwrap().state.text("note"), Some("beta"));

    // Also verify a live button handler invoking a published ActionId via explicit grant!
    struct Sink<'a>(&'a mut TaskRegistry, &'a mut Vec<ActionId>);
    impl LiveActionSink for Sink<'_> {
        fn invoke_action(
            &mut self,
            id: ActionId,
            caller: ActionCaller,
        ) -> Result<(), PreviewDiagnostic> {
            self.0
                .invoke_action(id, caller, false, 300, |_| Ok(()))
                .map(|launch| {
                    assert!(launch.reused_sampler);
                    self.1.push(launch.action_id);
                })
                .map_err(PreviewDiagnostic::commit)
        }
    }
    let trigger_code = format!(
        "fn App() {{ Button(Launch, action:{}); Text(launcher); }}",
        gpu_action_id.0
    );
    let action_rights = AppRights::isolated().with_action(gpu_action_id);
    let mut app_prev = PreviewServices::new(
        action_rights.clone(),
        FakeClock::new(0),
        RecordedTelemetry::default(),
    );
    let verified_trigger = reg
        .stage_candidate(
            CandidateSpec {
                name: "caller_app",
                title: "Action Caller",
                code: &trigger_code,
                schema_version: 1,
                rights: action_rights,
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut app_prev,
        )
        .unwrap();
    reg.commit_candidate(verified_trigger, |_, _, _| Ok(()))
        .unwrap();
    let app_s = reg.spawn_instance("caller_app", None, true).unwrap();
    let mut seen_actions = Vec::new();
    let mut sink = Sink(&mut tasks, &mut seen_actions);
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: app_s.instance_id().unwrap(),
            surface: app_s.surface_id().unwrap(),
            control: "Launch",
            input: None,
            now_ms: 300,
        },
        &mut eval,
        &NoopTelemetry,
        Some(&mut sink),
    )
    .unwrap();
    assert_eq!(seen_actions, vec![gpu_action_id]);
    assert_eq!(tasks.tasks().len(), 1);

    // Cross-instance surface MUST fail cleanly.
    assert!(
        reg.invoke_instance(
            InstanceControlInvoke {
                instance: inst1,
                surface: surf2,
                control: "Add",
                input: None,
                now_ms: 50,
            },
            &mut eval,
            &NoopTelemetry,
            None,
        )
        .is_err()
    );
    // Detach and reattach assigns new SurfaceId; stale surface fails; Stop revokes grants.
    reg.close_surface(inst1, surf1).unwrap();
    assert!(
        reg.invoke_instance(
            InstanceControlInvoke {
                instance: inst1,
                surface: surf1,
                control: "Add",
                input: None,
                now_ms: 60,
            },
            &mut eval,
            &NoopTelemetry,
            None,
        )
        .is_err()
    );
    let surf1_new = reg.open_surface(inst1).unwrap();
    assert_ne!(surf1_new, surf1);
    reg.stop_instance(inst1).unwrap();
    assert!(reg.instance_by_handle(s1.handle).unwrap().grants.is_none());
    assert!(reg.dispatch_handle(s1.handle, Command::Stop { run: inst1.0 }).is_err());
}

#[test]
fn failed_previews_return_structured_diagnostics_and_leave_active_code_state_writes_and_timers_untouched() {
    let mut reg = AppRegistry::new();
    let mut eval = ScriptTestEvaluator;
    let mut writes = 0usize;

    let v1_code = "fn App() { init(count,5); Button(Plus, inc:count:1); Text(@count); }";
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );
    let v1 = reg
        .stage_candidate(
            CandidateSpec {
                name: "app",
                title: "Live App",
                code: v1_code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut eval,
            &mut services,
        )
        .unwrap();
    reg.commit_candidate(v1, |_, _, _| {
        writes += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(writes, 1);

    // Mutate live state so we verify failed previews never touch active state.
    let mut mutated = reg.app("app").unwrap().live_state.clone();
    mutated.set_slot("count", StateValue::Int(42));
    reg.update_live_state("app", mutated.clone());
    let v1_rev = reg.app("app").unwrap().current.id;

    // 1. Unknown control (`fn App(){NoSuchControl();}`)
    let mut s_ctrl = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(200),
        RecordedTelemetry::default(),
    );
    let err_ctrl = reg
        .stage_candidate(
            CandidateSpec {
                name: "app",
                title: "Live App",
                code: "fn App(){NoSuchControl();}",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut eval,
            &mut s_ctrl,
        )
        .unwrap_err();
    assert_eq!(err_ctrl.phase, DiagnosticPhase::Controls);
    assert!(err_ctrl.message.contains("unknown control"));
    assert_eq!(s_ctrl.active_timer_count(), 0);

    // 2. Preview starts timers AND then crashes on interaction -> ALL preview timers cancelled!
    let mut s_int = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(300),
        RecordedTelemetry::default(),
    );
    let err_int = reg
        .stage_candidate(
            CandidateSpec {
                name: "app",
                title: "Live App",
                code: "fn App() { init(count,5); timer(250); Button(Boom, crash); Text(@count); }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut eval,
            &mut s_int,
        )
        .unwrap_err();
    assert_eq!(err_int.phase, DiagnosticPhase::Interaction);
    assert_eq!(err_int.control.as_deref(), Some("Boom"));
    assert!(s_int.total_timers_scheduled() >= 1);
    assert_eq!(s_int.active_timer_count(), 0);

    // 3. Ambient storage/hardware authority call in script OR handler -> rejected in Rights phase.
    let mut s_rights = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(400),
        RecordedTelemetry::default(),
    );
    let err_rights = reg
        .stage_candidate(
            CandidateSpec {
                name: "app",
                title: "Live App",
                code: "fn App() { file_write(/ram/bad, x); Text(ok); }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut s_rights,
        )
        .unwrap_err();
    assert_eq!(err_rights.phase, DiagnosticPhase::Rights);
    assert_eq!(s_rights.staged_writes().len(), 0);
    assert_eq!(s_rights.active_timer_count(), 0);

    // 4. Empty output fails Query validation cleanly.
    let mut s_empty = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(500),
        RecordedTelemetry::default(),
    );
    let err_query = reg
        .stage_candidate(
            CandidateSpec {
                name: "app",
                title: "Live App",
                code: "fn App() { init(count,5); }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut s_empty,
        )
        .unwrap_err();
    assert_eq!(err_query.phase, DiagnosticPhase::Query);

    // Active revision, code, state, and backing store writes MUST be completely unchanged.
    let active = reg.app("app").unwrap();
    assert_eq!(active.current.id, v1_rev);
    assert_eq!(active.current.code, v1_code);
    assert_eq!(active.live_state.slot("count"), Some(&StateValue::Int(42)));
    assert_eq!(writes, 1);
}

#[test]
fn staged_preview_commits_atomically_and_undo_restores_both_code_and_prior_state_snapshot() {
    let mut reg = AppRegistry::new();
    let mut eval = ScriptTestEvaluator;
    let mut disk_code = String::new();
    let mut disk_slot = None;

    let code_v1 = "fn App() { init(count,10); TextField(title_note); Button(Plus, inc:count:1); Text(@count); }";
    let mut p1 = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(10),
        RecordedTelemetry::default(),
    );
    let v1 = reg
        .stage_candidate(
            CandidateSpec {
                name: "editor",
                title: "Code+State App",
                code: code_v1,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut eval,
            &mut p1,
        )
        .unwrap();
    let r1 = reg
        .commit_candidate(v1, |_, code, state| {
            disk_code = code.to_owned();
            disk_slot = state.slot("count").cloned();
            Ok(())
        })
        .unwrap();
    assert!(!r1.undo_available);

    // Simulate live user interactions on V1 before upgrading to V2.
    let inst = reg.spawn_instance("editor", None, true).unwrap();
    let iid = inst.instance_id().unwrap();
    let sid = inst.surface_id().unwrap();
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: iid,
            surface: sid,
            control: "Plus",
            input: None,
            now_ms: 20,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();
    reg.invoke_instance(
        InstanceControlInvoke {
            instance: iid,
            surface: sid,
            control: "Plus",
            input: None,
            now_ms: 30,
        },
        &mut eval,
        &NoopTelemetry,
        None,
    )
    .unwrap();
    let mut pre_v2_live = reg.instance(iid).unwrap().state.clone();
    pre_v2_live.set_text("title_note", "v1-saved-note");
    reg.update_live_state("editor", pre_v2_live.clone());
    reg.update_instance_state(iid, pre_v2_live);

    // Stage V2: adds `step` slot = 5 while compatibly preserving `count = 12` & `title_note`.
    // Preview exercises `Plus5` (mutating preview clone to 17), while committed pre_interaction state stays 12!
    let code_v2 = "fn App() { init(count,10); init(step,5); TextField(title_note); Button(Plus5, inc:count:5); Text(@count); }";
    let mut p2 = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(40),
        RecordedTelemetry::default(),
    );
    let verified_v2 = reg
        .stage_candidate(
            CandidateSpec {
                name: "editor",
                title: "Code+State App v2",
                code: code_v2,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Control {
                    control: "Plus5".into(),
                    input: None,
                },
            },
            &mut eval,
            &mut p2,
        )
        .unwrap();
    assert_eq!(p2.active_timer_count(), 0);
    assert_eq!(
        verified_v2.pre_interaction_state().slot("count"),
        Some(&StateValue::Int(12))
    );
    assert_eq!(
        verified_v2.pre_interaction_state().slot("step"),
        Some(&StateValue::Int(5))
    );
    assert_eq!(
        verified_v2.pre_interaction_state().text("title_note"),
        Some("v1-saved-note")
    );

    // Failed persistence during commit MUST roll back atomically leaving V1 intact.
    assert!(
        reg.commit_candidate(verified_v2.clone(), |_, _, _| Err("disk full".into()))
            .is_err()
    );
    assert_eq!(reg.app("editor").unwrap().current.id, r1.revision_id);
    assert_eq!(reg.app("editor").unwrap().current.code, code_v1);
    assert_eq!(
        reg.app("editor").unwrap().live_state.slot("step"),
        None
    );

    // Commit V2 atomically cleanly.
    let r2 = reg
        .commit_candidate(verified_v2, |_, code, state| {
            disk_code = code.to_owned();
            disk_slot = state.slot("count").cloned();
            Ok(())
        })
        .unwrap();
    assert!(r2.undo_available);
    assert_ne!(r2.revision_id, r1.revision_id);
    assert_eq!(disk_code, code_v2);
    assert_eq!(disk_slot, Some(StateValue::Int(12)));
    assert_eq!(reg.app("editor").unwrap().live_state.slot("count"), Some(&StateValue::Int(12)));
    assert_eq!(reg.app("editor").unwrap().live_state.slot("step"), Some(&StateValue::Int(5)));

    // Mutate state in V2 after commit (`count` = 17, note changed).
    let mut v2_mutated = reg.app("editor").unwrap().live_state.clone();
    v2_mutated.set_slot("count", StateValue::Int(99));
    v2_mutated.set_text("title_note", "v2-dirty-note");
    reg.update_live_state("editor", v2_mutated);

    // Undo MUST fail safely if persistence fails, keeping V2 and 99 untouched.
    assert!(reg.undo("editor", |_, _, _| Err("io error".into())).is_err());
    assert_eq!(reg.app("editor").unwrap().current.id, r2.revision_id);
    assert_eq!(reg.app("editor").unwrap().live_state.slot("count"), Some(&StateValue::Int(99)));

    // Successful Undo MUST restore BOTH Rev 1 code AND Rev 1 state snapshot (count=12, note="v1-saved-note", no `step`!).
    let undo_receipt = reg
        .undo("editor", |_, code, state| {
            disk_code = code.to_owned();
            disk_slot = state.slot("count").cloned();
            Ok(())
        })
        .unwrap();
    assert_eq!(undo_receipt.restored_revision, r1.revision_id);
    assert_eq!(undo_receipt.restored_code, code_v1);
    assert_eq!(disk_code, code_v1);
    assert_eq!(disk_slot, Some(StateValue::Int(12)));

    let restored = reg.app("editor").unwrap();
    assert_eq!(restored.current.id, r1.revision_id);
    assert_eq!(restored.current.code, code_v1);
    assert_eq!(restored.live_state.slot("count"), Some(&StateValue::Int(12)));
    assert_eq!(restored.live_state.slot("step"), None);
    assert_eq!(restored.live_state.text("title_note"), Some("v1-saved-note"));
}
