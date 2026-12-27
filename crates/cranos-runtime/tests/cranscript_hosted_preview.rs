use std::rc::Rc;

use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, EffectDispatch, HostedCranScriptEvaluator, HostedEffectProvider,
    ResourceBudget, ResourceLimits, SystemsEffectProvider, SystemsExecCtx, Val,
    exec_program_hosted, exec_program_systems, parse_program, read_shared_state,
};
use cranos_runtime::generated_app::{
    ActionDispatchResult, ActionInvokeEnv, AppActionTarget, AppEvaluator, AppRegistry, AppRights,
    AppStateSnapshot, CandidateSpec, DiagnosticPhase, FakeClock, InstanceControlInvoke,
    LiveTelemetry, PreviewInteraction, PreviewServices, RecordedTelemetry, SensorMask, StateValue,
};
use cranos_runtime::lifecycle::{InstanceId, SurfaceId};
use cranos_runtime::tasks::{ActionCaller, Registry as TaskRegistry, Sensor};

struct MockLiveTelemetry {
    cpu_c: Option<u32>,
    gpu_c: Option<u32>,
    cpu_task_latest: Option<u32>,
    reads: core::cell::Cell<usize>,
}

impl MockLiveTelemetry {
    fn new(cpu_c: Option<u32>, gpu_c: Option<u32>, cpu_task_latest: Option<u32>) -> Self {
        Self {
            cpu_c,
            gpu_c,
            cpu_task_latest,
            reads: core::cell::Cell::new(0),
        }
    }

    fn read_count(&self) -> usize {
        self.reads.get()
    }
}

impl LiveTelemetry for MockLiveTelemetry {
    fn sensor(&self, s: Sensor) -> Option<u32> {
        self.reads.set(self.reads.get() + 1);
        match s {
            Sensor::Cpu => self.cpu_c,
            Sensor::Gpu => self.gpu_c,
            _ => None,
        }
    }

    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        self.reads.set(self.reads.get() + 1);
        if name == "cpu" && field == "latest" {
            Ok(self.cpu_task_latest)
        } else {
            Err("unknown task")
        }
    }
}

const SHARED_APP_V1: &str = r#"
fn sample_cpu(tag) {
    let cur = state_get("samples", 0);
    let next = cur + 1;
    state_set("samples", next);
    state_set("last_temp", sensor_value("cpu_c"));
    state_set("gpu_temp", sensor_value("gpu_c"));
    state_set("last_tag", tag);
    state_set("last_ts", now_ms());
    return next;
}

fn App() {
    let samples = remember("samples", || mutable_state(0));
    let temp = state_get("last_temp", null);
    let gpu = state_get("gpu_temp", null);
    let tag = state_get("last_tag", "init");
    let ts = state_get("last_ts", 0);
    Column(|| {
        Text("v1 samples=" + samples.get());
        Text("temp=" + if temp == null { "unavailable" } else { temp });
        Text("gpu=" + if gpu == null { "unavailable" } else { gpu });
        Text("tag=" + tag);
        Text("ts=" + ts);
        Button("Inc", || {
            samples.set(samples.get() + 1);
        });
    });
}
"#;

const SHARED_APP_V2: &str = r#"
fn sample_cpu(tag) {
    let cur = state_get("samples", 0);
    let next = cur + 10;
    state_set("samples", next);
    state_set("last_tag", tag);
    return next;
}

fn App() {
    let samples = remember("samples", || mutable_state(0));
    let tag = state_get("last_tag", "init");
    Column(|| {
        Text("v2 samples=" + samples.get());
        Text("tag=" + tag);
        Button("Inc", || {
            samples.set(samples.get() + 1);
        });
    });
}
"#;

fn sensor_rights() -> AppRights {
    let mut rights = AppRights::standard_ui();
    rights.allowed_sensors = SensorMask::NONE.with(Sensor::Cpu).with(Sensor::Gpu);
    rights.allow_task_queries = true;
    rights
}

#[test]
fn parse_once_per_revision_across_preview_commit_actions_and_renders() {
    let mut registry = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let rights = sensor_rights();
    let mut recorded = RecordedTelemetry::default();
    recorded.set_sensor(Sensor::Cpu, Some(54));
    let mut services = PreviewServices::new(rights.clone(), FakeClock::new(1_000), recorded);

    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "thermals",
                title: "Thermals",
                code: SHARED_APP_V1,
                schema_version: 1,
                rights: rights.clone(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut services,
        )
        .expect("v1 candidate should stage cleanly");

    assert_eq!(
        evaluator.parse_count(),
        1,
        "staging (check + frame + click + frame) must parse v1 exactly once"
    );
    assert!(evaluator.cache_hits() >= 2);

    let staged_prog = evaluator
        .cache_mut()
        .get_or_parse_staged(SHARED_APP_V1, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .expect("staged program must be cached");
    assert_eq!(evaluator.parse_count(), 1);

    let receipt = registry
        .commit_candidate(verified, |_, _, _| Ok(()))
        .expect("v1 commit should succeed");
    evaluator
        .cache_mut()
        .promote_revision(receipt.app_id, receipt.revision_id, staged_prog, true);

    let spawned = registry
        .spawn_instance("thermals", Some("Thermals 1"), true)
        .expect("spawn should succeed");
    let inst_id = InstanceId(spawned.run.expect("run id"));
    let surf_id = SurfaceId(spawned.surface.expect("surface id"));

    let action_id = registry
        .publish_action(
            "thermals:sample",
            "Sample CPU",
            AppActionTarget::ScriptAction {
                app_name: String::from("thermals"),
                instance: Some(inst_id),
                handler: String::from("sample_cpu"),
                arg: Some(String::from("tick")),
            },
            &mut tasks,
        )
        .expect("publish script action");

    let live = MockLiveTelemetry::new(Some(63), None, Some(65));

    for i in 0..12u64 {
        let frame = registry
            .render_instance(inst_id, 2_000 + i, &mut evaluator, &live, None)
            .expect("render_instance should succeed");
        assert!(frame.node_count >= 6);
    }

    for i in 0..10u64 {
        let res = registry
            .invoke_action(
                action_id,
                ActionCaller::Chat,
                ActionInvokeEnv {
                    tasks: &mut tasks,
                    evaluator: &mut evaluator,
                    now_ms: 3_000 + i,
                    telemetry: &live,
                },
                |_| Ok(()),
            )
            .expect("invoke_action should succeed");
        match res {
            ActionDispatchResult::ScriptAction { return_val, .. } => {
                assert_eq!(return_val, StateValue::Int((i + 1) as i64));
            }
            other => panic!("expected ScriptAction result, got {other:?}"),
        }
    }

    for i in 0..5u64 {
        let _ = registry
            .invoke_instance(
                InstanceControlInvoke {
                    instance: inst_id,
                    surface: surf_id,
                    control: "Inc",
                    input: None,
                    now_ms: 4_000 + i,
                },
                &mut evaluator,
                &live,
                None,
            )
            .expect("control invoke should succeed");
    }

    for _ in 0..3 {
        let mut preview_svc = PreviewServices::new(
            rights.clone(),
            FakeClock::new(9_999),
            RecordedTelemetry::default(),
        );
        let _ = registry
            .preview_instance_action(
                inst_id,
                "sample_cpu",
                Some("preview"),
                &mut evaluator,
                &mut preview_svc,
            )
            .expect("preview_instance_action should succeed");
    }

    assert_eq!(
        evaluator.parse_count(),
        1,
        "all 30+ live renders, actions, clicks, and previews on rev 1 must reuse the single parse"
    );
    assert!(evaluator.cache_hits() >= 30);

    // Commit revision 2: must parse exactly once more and supersede rev 1 cleanly.
    let mut services_v2 = PreviewServices::new(
        rights.clone(),
        FakeClock::new(5_000),
        RecordedTelemetry::default(),
    );
    let verified_v2 = registry
        .stage_candidate(
            CandidateSpec {
                name: "thermals",
                title: "Thermals v2",
                code: SHARED_APP_V2,
                schema_version: 1,
                rights,
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut services_v2,
        )
        .expect("v2 should stage cleanly");
    assert_eq!(evaluator.parse_count(), 2);

    let prog_v2 = evaluator
        .cache_mut()
        .get_or_parse_staged(SHARED_APP_V2, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .expect("v2 cached");
    let receipt_v2 = registry
        .commit_candidate(verified_v2, |_, _, _| Ok(()))
        .expect("v2 commit");
    evaluator.cache_mut().promote_revision(
        receipt_v2.app_id,
        receipt_v2.revision_id,
        prog_v2,
        true,
    );
    assert_eq!(evaluator.parse_count(), 2);

    let inst_v2 = registry
        .spawn_instance("thermals", Some("Thermals v2"), true)
        .expect("spawn v2");
    let inst_v2_id = InstanceId(inst_v2.run.expect("run id"));
    let frame_v2 = registry
        .render_instance(inst_v2_id, 6_000, &mut evaluator, &live, None)
        .expect("render v2");
    assert!(frame_v2.texts.iter().any(|t| t.starts_with("v2 samples=")));
    assert_eq!(evaluator.parse_count(), 2);

    let undo = registry
        .undo("thermals", |_, _, _| Ok(()))
        .expect("undo should restore v1");
    assert_eq!(undo.restored_revision, receipt.revision_id);
}

#[test]
fn shared_state_between_generated_action_and_thin_cranscript_view_both_orders() {
    let mut registry = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let rights = sensor_rights();
    let mut services = PreviewServices::new(
        rights.clone(),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );

    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "monitor",
                title: "Monitor",
                code: SHARED_APP_V1,
                schema_version: 1,
                rights,
                interaction: PreviewInteraction::Passive,
            },
            &mut evaluator,
            &mut services,
        )
        .expect("stage monitor");
    let receipt = registry
        .commit_candidate(verified, |_, _, _| Ok(()))
        .expect("commit monitor");
    let prog = evaluator
        .cache_mut()
        .get_or_parse_staged(SHARED_APP_V1, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    evaluator
        .cache_mut()
        .promote_revision(receipt.app_id, receipt.revision_id, prog, true);

    let spawned = registry
        .spawn_instance("monitor", Some("Monitor"), true)
        .expect("spawn");
    let inst_id = InstanceId(spawned.run.unwrap());
    let surf_id = SurfaceId(spawned.surface.unwrap());

    let action_id = registry
        .publish_action(
            "monitor:sample",
            "Sample Monitor",
            AppActionTarget::ScriptAction {
                app_name: String::from("monitor"),
                instance: Some(inst_id),
                handler: String::from("sample_cpu"),
                arg: Some(String::from("boot")),
            },
            &mut tasks,
        )
        .expect("publish action");

    // Order B: Invoke the generated action FIRST before the view has ever rendered.
    // Missing GPU sensor must stay null ("unavailable"), never an invented 0.
    let live = MockLiveTelemetry::new(Some(68), None, Some(70));
    let dispatch = registry
        .invoke_action(
            action_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut evaluator,
                now_ms: 4_200,
                telemetry: &live,
            },
            |_| Ok(()),
        )
        .expect("action first should succeed");
    let ActionDispatchResult::ScriptAction {
        return_val, frame, ..
    } = dispatch
    else {
        panic!("expected ScriptAction");
    };
    assert_eq!(return_val, StateValue::Int(1));
    assert!(frame.texts.iter().any(|t| t == "v1 samples=1"));
    assert!(frame.texts.iter().any(|t| t == "temp=68"));
    assert!(frame.texts.iter().any(|t| t == "gpu=unavailable"));
    assert!(frame.texts.iter().any(|t| t == "tag=boot"));
    assert!(frame.texts.iter().any(|t| t == "ts=4200"));

    // View mutates the same reactive cell via Button("Inc").
    let after_click = registry
        .invoke_instance(
            InstanceControlInvoke {
                instance: inst_id,
                surface: surf_id,
                control: "Inc",
                input: None,
                now_ms: 4_300,
            },
            &mut evaluator,
            &live,
            None,
        )
        .expect("Inc click should succeed");
    assert!(after_click.texts.iter().any(|t| t == "v1 samples=2"));

    // Action observes the view's mutation and increments 2 -> 3 with updated telemetry.
    let live2 = MockLiveTelemetry::new(Some(74), Some(61), Some(75));
    let dispatch2 = registry
        .invoke_action(
            action_id,
            ActionCaller::Chat,
            ActionInvokeEnv {
                tasks: &mut tasks,
                evaluator: &mut evaluator,
                now_ms: 5_500,
                telemetry: &live2,
            },
            |_| Ok(()),
        )
        .expect("second action should see view state");
    let ActionDispatchResult::ScriptAction {
        return_val: ret2,
        frame: frame2,
        ..
    } = dispatch2
    else {
        panic!("expected ScriptAction");
    };
    assert_eq!(ret2, StateValue::Int(3));
    assert!(frame2.texts.iter().any(|t| t == "v1 samples=3"));
    assert!(frame2.texts.iter().any(|t| t == "temp=74"));
    assert!(frame2.texts.iter().any(|t| t == "gpu=61"));
    assert!(frame2.texts.iter().any(|t| t == "ts=5500"));
}

#[test]
fn preview_is_strictly_free_of_live_side_effects_and_tears_down_timers() {
    const PREVIEW_SCRIPT: &str = r#"
fn risky_action(arg) {
    state_set("count", 999);
    state_set("note", arg);
    state_set("temp", sensor_value("cpu_c"));
    state_set("ts", now_ms());
    timer_after(250);
    return 999;
}

fn failing_action(arg) {
    state_set("count", -1);
    timer_after(50);
    let boom = 1 / 0;
    return boom;
}

fn App() {
    let count = remember("count", || mutable_state(10));
    let note = state_get("note", "live");
    let temp = state_get("temp", null);
    let ts = state_get("ts", 0);
    Column(|| {
        Text("count=" + count.get());
        Text("note=" + note);
        Text("temp=" + if temp == null { "none" } else { temp });
        Text("ts=" + ts);
        Button("Add", || {
            count.set(count.get() + 1);
            timer_after(100);
        });
    });
}
"#;

    let mut registry = AppRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let mut rights = sensor_rights();
    rights.allow_timers = true;

    let mut stage_rec = RecordedTelemetry::default();
    stage_rec.set_sensor(Sensor::Cpu, Some(41));
    let mut stage_services = PreviewServices::new(rights.clone(), FakeClock::new(1_000), stage_rec);
    let verified = registry
        .stage_candidate(
            CandidateSpec {
                name: "isolated",
                title: "Isolated",
                code: PREVIEW_SCRIPT,
                schema_version: 1,
                rights: rights.clone(),
                interaction: PreviewInteraction::AutoFirst,
            },
            &mut evaluator,
            &mut stage_services,
        )
        .expect("stage isolated");
    assert_eq!(stage_services.active_timer_count(), 0);
    assert!(stage_services.staged_writes().is_empty());

    let receipt = registry
        .commit_candidate(verified, |_, _, _| Ok(()))
        .expect("commit");
    let prog = evaluator
        .cache_mut()
        .get_or_parse_staged(PREVIEW_SCRIPT, Some(COMPOSE_CONTROL_CONSTRUCTORS))
        .unwrap();
    evaluator
        .cache_mut()
        .promote_revision(receipt.app_id, receipt.revision_id, prog, true);

    let spawned = registry
        .spawn_instance("isolated", Some("Live Isolated"), true)
        .expect("spawn");
    let inst_id = InstanceId(spawned.run.unwrap());

    // Render once against live telemetry to seed count=10.
    let live = MockLiveTelemetry::new(Some(50), None, None);
    let initial_frame = registry
        .render_instance(inst_id, 2_000, &mut evaluator, &live, None)
        .expect("initial render");
    assert!(initial_frame.texts.iter().any(|t| t == "count=10"));
    let live_reads_before = live.read_count();
    let live_snap_before = registry
        .instances()
        .iter()
        .find(|i| i.instance_id() == Some(inst_id))
        .unwrap()
        .state
        .clone();

    // Preview an action via AppRegistry::preview_instance_action.
    let mut preview_rec = RecordedTelemetry::default();
    preview_rec.set_sensor(Sensor::Cpu, Some(77));
    let mut preview_services =
        PreviewServices::new(rights.clone(), FakeClock::new(5_000), preview_rec.clone());
    let (ret, preview_frame) = registry
        .preview_instance_action(
            inst_id,
            "risky_action",
            Some("mutated"),
            &mut evaluator,
            &mut preview_services,
        )
        .expect("preview should succeed");

    assert_eq!(ret, StateValue::Int(999));
    assert!(preview_frame.texts.iter().any(|t| t == "count=999"));
    assert!(preview_frame.texts.iter().any(|t| t == "note=mutated"));
    assert!(preview_frame.texts.iter().any(|t| t == "temp=77"));
    assert!(preview_frame.texts.iter().any(|t| t == "ts=5000"));
    assert_eq!(
        preview_services.active_timer_count(),
        0,
        "preview timers must be torn down automatically"
    );
    assert!(preview_services.staged_writes().is_empty());

    // Also verify evaluator.preview_action_and_view returns isolated mutated snapshot without touching live.
    let mut direct_services =
        PreviewServices::new(rights.clone(), FakeClock::new(5_500), preview_rec);
    let (direct_ret, _, preview_snap) = evaluator
        .preview_action_and_view(
            PREVIEW_SCRIPT,
            Some(("risky_action", Some("direct"))),
            &live_snap_before,
            &mut direct_services,
        )
        .expect("direct preview should succeed");
    assert_eq!(direct_ret, Some(StateValue::Int(999)));
    assert_eq!(
        read_shared_state(&preview_snap, "count"),
        Some(&StateValue::Int(999))
    );
    assert_eq!(direct_services.active_timer_count(), 0);

    // Preview a failing action that mutates state + schedules a timer before faulting.
    let mut fail_services =
        PreviewServices::new(rights, FakeClock::new(6_000), RecordedTelemetry::default());
    let fail_err = evaluator
        .preview_action_and_view(
            PREVIEW_SCRIPT,
            Some(("failing_action", Some("x"))),
            &live_snap_before,
            &mut fail_services,
        )
        .expect_err("failing preview action must return error");
    assert!(fail_err.message.contains("division by zero"));
    assert_eq!(
        fail_services.active_timer_count(),
        0,
        "timers scheduled before a preview fault must still be torn down"
    );

    // Live instance state and live telemetry must be completely untouched.
    let live_snap_after = &registry
        .instances()
        .iter()
        .find(|i| i.instance_id() == Some(inst_id))
        .unwrap()
        .state;
    assert_eq!(
        live_snap_after, &live_snap_before,
        "preview must never mutate live instance state"
    );
    assert_eq!(
        live.read_count(),
        live_reads_before,
        "preview must never call live telemetry"
    );
}

struct MinimalCustomProvider;

impl HostedEffectProvider for MinimalCustomProvider {
    fn resolve_global(&mut self, _name: &str) -> Option<Val> {
        None
    }

    fn call_effect(&mut self, name: &str, args: &mut Vec<Val>) -> EffectDispatch {
        if name == "custom_ping" {
            let n = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0);
            EffectDispatch::Handled(Ok(Val::Int(n + 100)))
        } else {
            EffectDispatch::NotAnEffect
        }
    }

    fn call_method(&mut self, _recv: Val, _name: &str, _args: Vec<Val>) -> Result<Val, String> {
        Err(String::from("no methods"))
    }

    fn read_field(&mut self, _recv: Val, _name: &str) -> Result<Val, String> {
        Err(String::from("no fields"))
    }
}

#[test]
fn hosted_and_preview_never_fall_through_to_systems_interpreter_adversarial() {
    const FORBIDDEN_CALLS: &[(&str, &str)] = &[
        ("file_write", "file_write(\"/ram/pwn\", \"x\")"),
        ("file_read", "file_read(\"/ram/x\")"),
        ("file_list", "file_list()"),
        ("ssd_list", "ssd_list(\"/\")"),
        ("ssd_read", "ssd_read(\"/etc/hosts\")"),
        ("ssd_read_range", "ssd_read_range(\"/etc/hosts\", 0, 16)"),
        ("block_disks", "block_disks()"),
        ("block_read", "block_read(0, 0, 512)"),
        ("usb_disks", "usb_disks()"),
        ("pci_read32", "pci_read32(0, 0, 0, 0)"),
        ("pci_write32", "pci_write32(0, 0, 0, 0, 0)"),
        ("mmio_map_uc", "mmio_map_uc(0, 4096)"),
        ("mmio_read32", "mmio_read32(0)"),
        ("mmio_write32", "mmio_write32(0, 0)"),
        ("mem_read64", "mem_read64(0)"),
        ("mem_write64", "mem_write64(0, 0)"),
        ("rdmsr", "rdmsr(0)"),
        ("wrmsr", "wrmsr(0, 0)"),
        ("io_in8", "io_in8(0x3f8)"),
        ("io_out8", "io_out8(0x3f8, 65)"),
        ("cpuid", "cpuid(0)"),
        ("exec_x86", "exec_x86(\"c3\")"),
        ("dma_alloc", "dma_alloc(4096)"),
        ("elf_run", "elf_run(\"probe\")"),
        ("fb_clear", "fb_clear(0)"),
        ("audio_beep", "audio_beep(440, 10)"),
        ("sleep_ms", "sleep_ms(1)"),
        ("wait_key", "wait_key(1)"),
        ("net_http_get", "net_http_get(\"http://127.0.0.1\")"),
        ("net_ping", "net_ping(\"127.0.0.1\")"),
        ("reboot", "reboot()"),
        ("shutdown", "shutdown()"),
        ("shell", "shell(\"id\")"),
        ("esp_write", "esp_write(\"/EFI/x\", \"y\")"),
        ("rand", "rand(100)"),
        ("kernel_escape_probe", "kernel_escape_probe()"),
    ];

    let mut registry = AppRegistry::new();
    let mut tasks = TaskRegistry::new();
    let mut evaluator = HostedCranScriptEvaluator::default();
    let live = MockLiveTelemetry::new(Some(55), Some(60), Some(58));
    let mut denied_total = 0usize;

    for (idx, (name, call_expr)) in FORBIDDEN_CALLS.iter().enumerate() {
        // 1. Direct minimal HostedEffectProvider must fail closed with zero fallthrough.
        let prog = parse_program(call_expr).expect("probe must parse");
        let budget = Rc::new(ResourceBudget::new(ResourceLimits::preview()));
        let mut minimal = MinimalCustomProvider;
        let err = exec_program_hosted(&prog, budget, &mut minimal)
            .expect_err("minimal hosted provider must deny unhandled non-pure call");
        assert!(
            err.contains("[preview:rights]") || err.contains("[hosted:effect]"),
            "unexpected error for {name}: {err}"
        );
        denied_total += 1;

        // 2. Preview first frame must deny with DiagnosticPhase::Rights.
        let view_code = format!("fn App() {{ let _ = {call_expr}; Text(\"ok\"); }}");
        let mut services = PreviewServices::new(
            AppRights::standard_ui(),
            FakeClock::new(100),
            RecordedTelemetry::default(),
        );
        let diag = registry
            .stage_candidate(
                CandidateSpec {
                    name: "probe_view",
                    title: "Probe View",
                    code: &view_code,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut evaluator,
                &mut services,
            )
            .expect_err("forbidden call in view must fail staging");
        assert_eq!(
            diag.phase,
            DiagnosticPhase::Rights,
            "expected Rights diagnostic in view for {name}, got {diag:?}"
        );
        denied_total += 1;

        // 3. Action handler + button click closure must both deny with DiagnosticPhase::Rights.
        let action_and_click_code = format!(
            "fn bad_act() {{ return {call_expr}; }}\nfn App() {{ Column(|| {{ Text(\"safe\"); Button(\"Go\", || {{ let _ = {call_expr}; }}); }}); }}"
        );
        let app_name = format!("probe_act_{idx}");
        let mut stage_svc = PreviewServices::new(
            AppRights::standard_ui(),
            FakeClock::new(100),
            RecordedTelemetry::default(),
        );
        let verified = registry
            .stage_candidate(
                CandidateSpec {
                    name: &app_name,
                    title: "Probe Action",
                    code: &action_and_click_code,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut evaluator,
                &mut stage_svc,
            )
            .expect("safe initial frame stages");
        let _ = registry
            .commit_candidate(verified, |_, _, _| Ok(()))
            .unwrap();
        let spawned = registry.spawn_instance(&app_name, None, true).unwrap();
        let inst_id = InstanceId(spawned.run.unwrap());
        let surf_id = SurfaceId(spawned.surface.unwrap());

        let act_id = registry
            .publish_action(
                &format!("probe:{idx}"),
                "Bad Action",
                AppActionTarget::ScriptAction {
                    app_name: app_name.clone(),
                    instance: Some(inst_id),
                    handler: String::from("bad_act"),
                    arg: None,
                },
                &mut tasks,
            )
            .unwrap();
        let act_diag = registry
            .invoke_action(
                act_id,
                ActionCaller::Chat,
                ActionInvokeEnv {
                    tasks: &mut tasks,
                    evaluator: &mut evaluator,
                    now_ms: 200,
                    telemetry: &live,
                },
                |_| Ok(()),
            )
            .expect_err("forbidden call in action must fail closed");
        assert_eq!(
            act_diag.phase,
            DiagnosticPhase::Rights,
            "expected Rights diagnostic in action for {name}, got {act_diag:?}"
        );
        denied_total += 1;

        let click_diag = registry
            .invoke_instance(
                InstanceControlInvoke {
                    instance: inst_id,
                    surface: surf_id,
                    control: "Go",
                    input: None,
                    now_ms: 201,
                },
                &mut evaluator,
                &live,
                None,
            )
            .expect_err("forbidden call in click closure must fail closed");
        assert_eq!(
            click_diag.phase,
            DiagnosticPhase::Rights,
            "expected Rights diagnostic in closure for {name}, got {click_diag:?}"
        );
        denied_total += 1;
    }

    assert_eq!(denied_total, FORBIDDEN_CALLS.len() * 4);

    // Explicit custom provider works while pure intrinsics work and ambient now_ms fails without provider.
    let custom_prog = parse_program("custom_ping(min(7, 12))").unwrap();
    let budget = Rc::new(ResourceBudget::new(ResourceLimits::preview()));
    let mut minimal = MinimalCustomProvider;
    assert_eq!(
        exec_program_hosted(&custom_prog, budget, &mut minimal)
            .unwrap()
            .as_i64()
            .unwrap(),
        107
    );
    let clock_prog = parse_program("now_ms()").unwrap();
    let clock_err = exec_program_hosted(
        &clock_prog,
        Rc::new(ResourceBudget::new(ResourceLimits::preview())),
        &mut minimal,
    )
    .expect_err("now_ms must not fall through when provider does not handle it");
    assert!(clock_err.contains("[hosted:effect]"));

    // Capability-gated effects fail closed when ungranted in AppRights.
    for gated_expr in [
        "temp_cpu()",
        "sensor_value(\"gpu_c\")",
        "task_value(\"cpu\", \"latest\")",
        "timer_after(10)",
        "invoke_action(1)",
    ] {
        let code = format!("fn App() {{ let _ = {gated_expr}; Text(\"ok\"); }}");
        let mut restricted_rights = AppRights::standard_ui();
        restricted_rights.allow_timers = false;
        restricted_rights.allow_task_queries = false;
        restricted_rights.allowed_sensors = SensorMask::NONE;
        restricted_rights.allowed_actions.clear();
        let mut svc = PreviewServices::new(
            restricted_rights.clone(),
            FakeClock::new(1),
            RecordedTelemetry::default(),
        );
        let err = registry
            .stage_candidate(
                CandidateSpec {
                    name: "gated_probe",
                    title: "Gated Probe",
                    code: &code,
                    schema_version: 1,
                    rights: restricted_rights,
                    interaction: PreviewInteraction::Passive,
                },
                &mut evaluator,
                &mut svc,
            )
            .expect_err("ungranted capability effect must fail closed");
        assert_eq!(
            err.phase,
            DiagnosticPhase::Rights,
            "expected Rights denial for {gated_expr}, got {err:?}"
        );
    }
}

#[test]
fn resource_limits_enforce_steps_depth_lists_strings_memory_and_output() {
    let mut evaluator = HostedCranScriptEvaluator::for_preview();
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(1),
        RecordedTelemetry::default(),
    );
    let mut snap = AppStateSnapshot::new(1);

    // 1. Step limit on infinite loop.
    let inf_err = evaluator
        .eval_frame(
            "fn App() { while true { let x = 1; } Text(\"x\"); }",
            &mut snap,
            &mut services,
        )
        .expect_err("infinite loop must hit step limit");
    assert!(
        inf_err.message.contains("step limit"),
        "unexpected infinite loop error: {}",
        inf_err.message
    );

    // 2. Direct recursion depth limit.
    let rec_err = evaluator
        .eval_frame(
            "fn r(n) { return r(n + 1); } fn App() { r(0); Text(\"x\"); }",
            &mut snap,
            &mut services,
        )
        .expect_err("direct recursion must hit call depth limit");
    assert!(
        rec_err.message.contains("recursion depth"),
        "unexpected recursion error: {}",
        rec_err.message
    );

    // 3. Cross-host closure recursion depth limit (shared ResourceBudget across invoke_closure_hosted).
    let cl_rec_err = evaluator
        .eval_frame(
            "fn nest(n) { Column(|| { nest(n + 1); }); } fn App() { nest(0); Text(\"x\"); }",
            &mut snap,
            &mut services,
        )
        .expect_err("cross-host nested closure recursion must hit shared call depth limit");
    assert!(
        cl_rec_err.message.contains("recursion depth"),
        "unexpected cross-host closure recursion error: {}",
        cl_rec_err.message
    );

    // 4. Exponential string OOM bomb.
    let str_bomb = evaluator
        .eval_frame(
            "fn App() { let s = \"abcdefgh\"; for i in 0..30 { s = s + s; } Text(s); }",
            &mut snap,
            &mut services,
        )
        .expect_err("string doubling bomb must hit resource limit");
    assert!(
        str_bomb.message.contains("[resource_limit]"),
        "unexpected string bomb error: {}",
        str_bomb.message
    );

    // 5. Exponential list OOM bomb.
    let list_bomb = evaluator
        .eval_frame(
            "fn App() { let a = zeros(64); for i in 0..20 { a = a + a; } Text(len(a)); }",
            &mut snap,
            &mut services,
        )
        .expect_err("list doubling bomb must hit resource limit");
    assert!(
        list_bomb.message.contains("[resource_limit]"),
        "unexpected list bomb error: {}",
        list_bomb.message
    );

    // 6. Oversized zeros(...) allocation.
    let zeros_bomb = evaluator
        .eval_frame(
            "fn App() { let a = zeros(50000); Text(len(a)); }",
            &mut snap,
            &mut services,
        )
        .expect_err("oversized zeros() must hit resource limit");
    assert!(
        zeros_bomb.message.contains("[resource_limit]"),
        "unexpected zeros error: {}",
        zeros_bomb.message
    );

    // 7. Parser nesting bomb (200 nested parens -> rejected cleanly without stack overflow).
    let mut deep = String::new();
    for _ in 0..200 {
        deep.push('(');
    }
    deep.push('1');
    for _ in 0..200 {
        deep.push(')');
    }
    let parse_err = parse_program(&deep).expect_err("deep nesting must fail cleanly at parse");
    assert!(
        parse_err.contains("nesting depth"),
        "unexpected parse error: {parse_err}"
    );
}

struct TestSystemsProvider {
    step_ticks: usize,
}

impl SystemsEffectProvider for TestSystemsProvider {
    fn on_step(&mut self, _step: usize) {
        self.step_ticks += 1;
    }

    fn call_system(
        &mut self,
        name: &str,
        args: &[Val],
        ctx: &mut SystemsExecCtx,
    ) -> Option<Result<Val, String>> {
        match name {
            "sys_rand" => Some(Ok(Val::Int((ctx.next_rand() % 100) as i64))),
            "sys_present" => {
                ctx.record_interactive_frame();
                Some(Ok(Val::Null))
            }
            "sys_echo" => Some(Ok(Val::Str(
                args.first().map(Val::to_display).unwrap_or_default(),
            ))),
            _ => None,
        }
    }
}

#[test]
fn systems_mode_uses_explicit_systems_provider_and_bounds_output() {
    let prog = parse_program(
        r#"
        for i in 0..200 {
            println("line-" + i + "-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx");
        }
        sys_present();
        let r = sys_rand();
        sys_echo(arg + ":" + r)
        "#,
    )
    .expect("systems program parses");
    let mut provider = TestSystemsProvider { step_ticks: 0 };
    let limits = ResourceLimits {
        max_output_bytes: 256,
        ..ResourceLimits::preview()
    };
    let out = exec_program_systems(
        &prog,
        limits,
        &[("arg", Val::Str(String::from("ok")))],
        42,
        &mut provider,
    )
    .expect("systems execution succeeds");

    assert!(out.output.len() <= 256);
    assert!(out.return_val.starts_with("ok:"));
    assert_eq!(out.interactive_frames, 1);
    assert!(provider.step_ticks > 0);
}
