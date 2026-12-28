use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use cranpose::WindowState;

use crate::applications::Entry;
use crate::cpu;
use crate::cranscript;
use cranos_runtime::compose_shell_files_hotpath::{
    push_compose_action_line, write_compose_check_ok_into, write_compose_invoke_action_result_into,
    write_compose_invoke_app_json_into, write_compose_invoke_instance_json_into,
    write_compose_query_json_into, write_compose_ram_path_into, write_compose_run_ok_into,
    write_compose_spawn_json_into, write_compose_undo_ok_into, write_quoted_field_error_into,
};
use cranos_runtime::cranscript::RevisionProgramCache;
use cranos_runtime::generated_app::{
    ActionDispatchResult, ActionInvokeEnv, AppActionTarget, AppEvaluator, AppRegistry, AppRights,
    AppStateSnapshot, CandidateSpec, EvaluatedFrame, FakeClock, InstanceControlInvoke,
    LiveTelemetry, PreviewDiagnostic, PreviewInteraction, PreviewServices, RecordedTelemetry,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    validate_compose_app_name, write_compose_app_list_into, write_compose_app_not_found_into,
    write_compose_unknown_action_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::{ActionId, Command, InstanceId};
use cranos_runtime::tasks::{ActionCaller, Sensor};

use super::evaluator::KernelComposeEvaluator;
use super::ui::{API_DOCS, STARTER_SHOWCASE};

pub(super) const APP_DIR_PREFIX: &str = "/ram/apps/";
pub(super) const APP_EXT: &str = ".cp.cs";

pub(super) struct ComposeManager {
    pub(super) registry: AppRegistry,
    pub(super) program_cache: RevisionProgramCache,
    pub(super) active_name: Option<String>,
    pub(super) state_gen: u64,
    last_evals: Vec<(String, EvaluatedFrame)>,
    pub(super) window_states: Vec<(u64, WindowState)>,
}

pub(super) static MANAGER: Mutex<ComposeManager> = Mutex::new(ComposeManager {
    registry: AppRegistry::new(),
    program_cache: RevisionProgramCache::new(),
    active_name: None,
    state_gen: 1,
    last_evals: Vec::new(),
    window_states: Vec::new(),
});
pub(super) static SOURCE_REV: AtomicU64 = AtomicU64::new(1);
pub(super) static WINDOW_REV: AtomicU64 = AtomicU64::new(0);
pub(super) static HAS_ACTIVE_ANIMS: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_PERIODIC_TIMERS: AtomicBool = AtomicBool::new(false);
pub(super) static NEEDS_RECOMPOSE: AtomicBool = AtomicBool::new(false);

pub(super) fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

pub(super) struct KernelTelemetry;

impl LiveTelemetry for KernelTelemetry {
    fn sensor(&self, s: Sensor) -> Option<u32> {
        crate::tasks::sensor_reading(s)
    }

    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        crate::tasks::value(name, field)
    }
}

pub(super) fn persist_to_ram(
    name: &str,
    code: &str,
    _state: &AppStateSnapshot,
) -> Result<(), String> {
    cranscript::ram_write(&app_ram_path(name), code)
        .map(|_| ())
        .map_err(String::from)
}

pub(super) fn persist_noop(
    _name: &str,
    _code: &str,
    _state: &AppStateSnapshot,
) -> Result<(), String> {
    Ok(())
}

/// Returns `true` when the currently displayed Cranpose script has running spring/tween motion.
pub fn has_active_animations() -> bool {
    HAS_ACTIVE_ANIMS.load(Ordering::Acquire)
}

/// Atomically takes the dirty flag raised by asynchronous interactive script callbacks,
/// advancing any active periodic timer-driven generated actions first via a lock-free fast path.
pub fn take_needs_recompose() -> bool {
    if HAS_PERIODIC_TIMERS.load(Ordering::Acquire) {
        let _ = tick_timers();
    }
    NEEDS_RECOMPOSE.swap(false, Ordering::AcqRel)
}

pub fn view_revision() -> u64 {
    WINDOW_REV.load(Ordering::Acquire)
}

/// Advances any due periodic timer-driven generated actions across active compose instances.
pub fn tick_timers() -> usize {
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    let has_timers = mgr
        .registry
        .instances()
        .iter()
        .any(|inst| inst.active_timer_count() > 0);
    if !has_timers {
        HAS_PERIODIC_TIMERS.store(false, Ordering::Release);
        return 0;
    }
    let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
    let outcomes = mgr
        .registry
        .tick_timers(now_ms(), &mut evaluator, &KernelTelemetry, None);
    let fired = outcomes.len();
    if fired > 0 {
        mgr.state_gen = mgr.state_gen.saturating_add(1);
        WINDOW_REV.fetch_add(1, Ordering::AcqRel);
        NEEDS_RECOMPOSE.store(true, Ordering::Release);
    }
    fired
}

/// Invokes a published action by stable `ActionId` from the launcher, chat, or a generated app.
pub fn invoke_action_by_id(
    id: ActionId,
    caller: ActionCaller,
    arg: Option<&str>,
) -> Result<String, String> {
    let app_action_key = {
        let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        mgr.registry
            .actions()
            .iter()
            .find(|a| a.id == id && !matches!(a.target, AppActionTarget::TaskSampler { .. }))
            .map(|a| a.key.clone())
    };
    if let Some(action_key) = app_action_key {
        let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let mgr = &mut *mgr_guard;
        let mut scratch_tasks = cranos_runtime::tasks::Registry::new();
        let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
        let res = mgr
            .registry
            .invoke_action_with_arg(
                id,
                caller,
                arg,
                ActionInvokeEnv {
                    tasks: &mut scratch_tasks,
                    evaluator: &mut evaluator,
                    now_ms: now_ms(),
                    telemetry: &KernelTelemetry,
                },
                |_| Ok(()),
            )
            .map(|dispatch| match dispatch {
                ActionDispatchResult::Task(launch) => {
                    let mut out = String::new();
                    write_compose_invoke_action_result_into(
                        launch.action_id.0,
                        &launch.task_name,
                        launch.instance.0,
                        launch.reused_sampler,
                        &mut out,
                    );
                    out
                }
                ActionDispatchResult::AppInstance {
                    handle,
                    instance,
                    surface,
                    ..
                } => {
                    let mut out = String::new();
                    write_compose_spawn_json_into(
                        handle,
                        instance.0,
                        surface.map_or(0, |s| s.0),
                        "action",
                        "action",
                        &mut out,
                    );
                    out
                }
                ActionDispatchResult::AppControl {
                    instance,
                    surface,
                    frame,
                    ..
                } => {
                    let mut out = String::new();
                    write_compose_invoke_instance_json_into(
                        instance.0,
                        surface.0,
                        frame.node_count,
                        &frame.texts,
                        &mut out,
                    );
                    out
                }
                ActionDispatchResult::ScriptAction {
                    instance, frame, ..
                } => {
                    let mut out = String::new();
                    write_compose_invoke_instance_json_into(
                        instance.0,
                        0,
                        frame.node_count,
                        &frame.texts,
                        &mut out,
                    );
                    out
                }
                ActionDispatchResult::PeriodicSampler {
                    action_id,
                    instance,
                    reused_sampler,
                    ..
                } => {
                    HAS_PERIODIC_TIMERS.store(true, Ordering::Release);
                    let mut out = String::new();
                    write_compose_invoke_action_result_into(
                        action_id.0,
                        &action_key,
                        instance.0,
                        reused_sampler,
                        &mut out,
                    );
                    out
                }
            })
            .map_err(|d| preview_diagnostic_string(&d));
        if res.is_ok() {
            mgr.state_gen = mgr.state_gen.saturating_add(1);
            SOURCE_REV.fetch_add(1, Ordering::AcqRel);
            WINDOW_REV.fetch_add(1, Ordering::AcqRel);
            NEEDS_RECOMPOSE.store(true, Ordering::Release);
        }
        return res;
    }
    match crate::tasks::invoke_action(id, caller, false) {
        Ok(launch) => {
            let mut out = String::new();
            write_compose_invoke_action_result_into(
                launch.action_id.0,
                &launch.task_name,
                launch.instance.0,
                launch.reused_sampler,
                &mut out,
            );
            Ok(out)
        }
        Err(e) => Err(String::from(e)),
    }
}

/// Returns the active script app name for window chrome telemetry.
pub fn active_app_name() -> String {
    let guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .active_name
        .clone()
        .unwrap_or_else(|| String::from("showcase"))
}

pub(super) fn sanitize_name(raw: &str) -> Result<String, String> {
    validate_compose_app_name(raw)
        .map(String::from)
        .map_err(String::from)
}

pub(super) fn app_ram_path(name: &str) -> String {
    let mut out = String::with_capacity(APP_DIR_PREFIX.len() + name.len() + APP_EXT.len());
    write_compose_ram_path_into(name, &mut out);
    out
}

/// Lists saved app names stored under `/ram/apps/*.cp.cs`.
pub fn list_saved_apps() -> Vec<String> {
    let mut names: Vec<String> = cranscript::ram_list()
        .into_iter()
        .filter_map(|(path, _)| {
            path.strip_prefix(APP_DIR_PREFIX)
                .and_then(|s| s.strip_suffix(APP_EXT))
                .map(String::from)
        })
        .collect();
    names.sort();
    names
}

pub(super) fn format_preview_err(err: String) -> PreviewDiagnostic {
    if err.contains("[preview:rights]")
        || err.contains("[hosted:effect]")
        || err.contains("permission denied:")
    {
        PreviewDiagnostic::rights(err)
    } else if err.contains("unknown control") {
        PreviewDiagnostic::controls(err)
    } else {
        PreviewDiagnostic::first_frame(err)
    }
}

pub(super) fn ensure_app_registered(
    mgr: &mut ComposeManager,
    target: &str,
) -> Result<String, String> {
    let clean = sanitize_name(target)?;
    if mgr.registry.app(&clean).is_some() {
        return Ok(clean);
    }
    let (code, persist_ram) =
        if clean == "showcase" && cranscript::ram_read(&app_ram_path("showcase")).is_none() {
            (String::from(STARTER_SHOWCASE), false)
        } else {
            let raw = cranscript::ram_read(&app_ram_path(&clean)).ok_or_else(|| {
                let mut err = String::with_capacity(24 + clean.len());
                write_compose_app_not_found_into(&mut err, &clean);
                err
            })?;
            (raw, true)
        };
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(now_ms()),
        RecordedTelemetry::default(),
    );
    let (verified, frame, last_prog) = {
        let mut evaluator = KernelComposeEvaluator::for_preview(&mut mgr.program_cache);
        let verified = mgr
            .registry
            .stage_candidate(
                CandidateSpec {
                    name: &clean,
                    title: &clean,
                    code: &code,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::AutoFirst,
                },
                &mut evaluator,
                &mut services,
            )
            .map_err(|d| preview_diagnostic_string(&d))?;
        let frame = core::mem::take(&mut evaluator.last_frame);
        let last_prog = evaluator.last_program.take();
        (verified, frame, last_prog)
    };
    let receipt = mgr
        .registry
        .commit_candidate(
            verified,
            if persist_ram {
                persist_to_ram
            } else {
                persist_noop
            },
        )
        .map_err(|d| preview_diagnostic_string(&d))?;
    if let Some(prog) = last_prog {
        mgr.program_cache
            .promote_revision(receipt.app_id, receipt.revision_id, prog, true);
    }
    mgr.set_last_eval(&clean, frame);
    Ok(clean)
}

impl ComposeManager {
    fn set_last_eval(&mut self, name: &str, frame: EvaluatedFrame) {
        if let Some((_, slot)) = self.last_evals.iter_mut().find(|(n, _)| n == name) {
            *slot = frame;
        } else {
            self.last_evals.push((String::from(name), frame));
        }
    }

    fn last_eval(&self, name: &str) -> Option<&EvaluatedFrame> {
        self.last_evals
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, f)| f)
    }
}

/// Activates the built-in showcase or a named app stored in `/ram/apps/<name>.cp.cs`.
pub fn select_app(name: &str) -> Result<(), String> {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let clean = ensure_app_registered(&mut mgr, name)?;
    mgr.active_name = Some(clean);
    mgr.state_gen = mgr.state_gen.saturating_add(1);
    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
    Ok(())
}

pub(super) fn reset_app_state(name: &str) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_live_state(name, AppStateSnapshot::new(1));
    mgr.state_gen = mgr.state_gen.saturating_add(1);
    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

pub(super) fn sync_live_snapshot(name: &str, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr.registry.update_live_state(name, snap);
}

pub(super) fn sync_instance_snapshot(instance_id: u64, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_instance_state(InstanceId(instance_id), snap);
}

pub(super) fn undo_app(name: &str) -> Result<String, String> {
    let clean = sanitize_name(name)?;
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let persist_ram =
        !(clean == "showcase" && cranscript::ram_read(&app_ram_path("showcase")).is_none());
    let receipt = mgr
        .registry
        .undo(
            &clean,
            if persist_ram {
                persist_to_ram
            } else {
                persist_noop
            },
        )
        .map_err(|d| preview_diagnostic_string(&d))?;
    mgr.active_name = Some(clean.clone());
    mgr.state_gen = mgr.state_gen.saturating_add(1);
    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
    let slots = receipt.restored_state.slots.len() + receipt.restored_state.text_fields.len();
    let mut out = String::with_capacity(48 + clean.len());
    write_compose_undo_ok_into(&clean, receipt.restored_revision.0, slots, &mut out);
    Ok(out)
}

/// Arguments accepted by the `compose_app` tool dispatcher.
#[derive(Default)]
pub struct ToolCall<'a> {
    pub action: &'a str,
    pub name: Option<&'a str>,
    pub code: Option<&'a str>,
    pub title: Option<&'a str>,
    pub control: Option<&'a str>,
    pub input: Option<&'a str>,
    pub instance: Option<u64>,
    pub surface: Option<u64>,
    pub action_id: Option<u64>,
}

/// Dispatches the `compose_app` agent tool. Returns `(result_text, should_open_window)`.
pub fn handle_tool(call: ToolCall<'_>) -> (Result<String, String>, bool) {
    let ToolCall {
        action,
        name,
        code,
        title,
        control,
        input,
        instance,
        surface,
        action_id,
    } = call;
    match action.trim() {
        "docs" => (Ok(String::from(API_DOCS)), false),
        "check" => {
            let Some(src) = code else {
                return (Err(String::from("missing 'code'")), false);
            };
            let target = name.unwrap_or("app");
            let mut services = PreviewServices::new(
                AppRights::standard_ui(),
                FakeClock::new(now_ms()),
                RecordedTelemetry::default(),
            );
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let mut evaluator = KernelComposeEvaluator::for_preview(&mut mgr.program_cache);
            let res = mgr
                .registry
                .stage_candidate(
                    CandidateSpec {
                        name: target,
                        title: title.unwrap_or(target),
                        code: src,
                        schema_version: 1,
                        rights: AppRights::standard_ui(),
                        interaction: PreviewInteraction::AutoFirst,
                    },
                    &mut evaluator,
                    &mut services,
                )
                .map(|verified| {
                    let stmts = evaluator.last_stmt_count;
                    let r = verified.report();
                    let mut out = String::with_capacity(72);
                    write_compose_check_ok_into(
                        stmts,
                        r.node_count,
                        r.interactive_controls.len(),
                        r.timers_cancelled,
                        &mut out,
                    );
                    out
                })
                .map_err(|d| preview_diagnostic_string(&d));
            (res, false)
        }
        "list" => {
            let saved = list_saved_apps();
            let active = active_app_name();
            let mut body = String::with_capacity(64 + active.len() + saved.len() * 16);
            write_compose_app_list_into(&mut body, &active, &saved);
            (Ok(body), false)
        }
        "open" => {
            let target = name.unwrap_or("showcase");
            match select_app(target) {
                Ok(()) => {
                    let mut out = String::with_capacity(24 + target.len());
                    write_quoted_field_error_into("opened compose app '", target, "'", &mut out);
                    (Ok(out), true)
                }
                Err(e) => (Err(e), false),
            }
        }
        "remove" => {
            let Some(raw) = name else {
                return (Err(String::from("missing 'name'")), false);
            };
            let clean = match sanitize_name(raw) {
                Ok(c) => c,
                Err(e) => return (Err(e), false),
            };
            let removed_ram = cranscript::ram_remove(&app_ram_path(&clean));
            let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let removed_id = mgr.registry.app(&clean).map(|a| a.id);
            let removed_reg = mgr.registry.remove_app(&clean);
            if let Some(app_id) = removed_id {
                mgr.program_cache.invalidate_app(app_id);
            }
            if removed_ram || removed_reg {
                if mgr.active_name.as_deref() == Some(clean.as_str()) {
                    mgr.active_name = None;
                    mgr.state_gen = mgr.state_gen.saturating_add(1);
                    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
                }
                WINDOW_REV.fetch_add(1, Ordering::AcqRel);
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
                let mut out = String::with_capacity(24 + clean.len());
                write_quoted_field_error_into("removed compose app '", &clean, "'", &mut out);
                (Ok(out), false)
            } else {
                let mut err = String::with_capacity(28 + clean.len());
                write_quoted_field_error_into("compose app '", &clean, "' not found", &mut err);
                (Err(err), false)
            }
        }
        "run" => {
            let Some(src) = code else {
                return (Err(String::from("missing 'code'")), false);
            };
            let clean = match sanitize_name(name.unwrap_or("app")) {
                Ok(c) => c,
                Err(e) => return (Err(e), false),
            };
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let mut services = PreviewServices::new(
                AppRights::standard_ui(),
                FakeClock::new(now_ms()),
                RecordedTelemetry::default(),
            );
            let (verified, stmts, frame, last_prog) = {
                let mut evaluator = KernelComposeEvaluator::for_preview(&mut mgr.program_cache);
                let verified = match mgr.registry.stage_candidate(
                    CandidateSpec {
                        name: &clean,
                        title: title.unwrap_or(&clean),
                        code: src,
                        schema_version: 1,
                        rights: AppRights::standard_ui(),
                        interaction: PreviewInteraction::AutoFirst,
                    },
                    &mut evaluator,
                    &mut services,
                ) {
                    Ok(v) => v,
                    Err(diag) => return (Err(preview_diagnostic_string(&diag)), false),
                };
                let stmts = evaluator.last_stmt_count;
                let frame = core::mem::take(&mut evaluator.last_frame);
                let last_prog = evaluator.last_program.take();
                (verified, stmts, frame, last_prog)
            };
            let receipt = match mgr.registry.commit_candidate(verified, persist_to_ram) {
                Ok(r) => r,
                Err(diag) => return (Err(preview_diagnostic_string(&diag)), false),
            };
            if let Some(prog) = last_prog {
                mgr.program_cache
                    .promote_revision(receipt.app_id, receipt.revision_id, prog, true);
                let prev_rev = mgr
                    .registry
                    .app_by_id(receipt.app_id)
                    .and_then(|app| app.previous.as_ref().map(|r| r.id));
                if let Some(prev) = prev_rev {
                    mgr.program_cache
                        .retain_revisions(receipt.app_id, &[receipt.revision_id, prev]);
                } else {
                    mgr.program_cache
                        .retain_revisions(receipt.app_id, &[receipt.revision_id]);
                }
            }
            let path = app_ram_path(&clean);
            mgr.set_last_eval(&clean, frame);
            mgr.active_name = Some(clean.clone());
            mgr.state_gen = mgr.state_gen.saturating_add(1);
            SOURCE_REV.fetch_add(1, Ordering::AcqRel);
            WINDOW_REV.fetch_add(1, Ordering::AcqRel);
            NEEDS_RECOMPOSE.store(true, Ordering::Release);
            let mut out = String::with_capacity(48 + clean.len() + path.len());
            write_compose_run_ok_into(&clean, stmts, &path, &mut out);
            (Ok(out), true)
        }
        "undo" => {
            let target = name.map(String::from).unwrap_or_else(active_app_name);
            (undo_app(&target), false)
        }
        "query" => {
            let target = name.map(String::from).unwrap_or_else(active_app_name);
            let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = ensure_app_registered(&mut mgr, &target) {
                return (Err(e), false);
            }
            let app = mgr.registry.app(&target).unwrap();
            let texts: &[String] = mgr.last_eval(&target).map_or(&[], |e| e.texts.as_slice());
            let slots = app.live_state.slots.len() + app.live_state.text_fields.len();
            let mut out = String::new();
            write_compose_query_json_into(
                &app.name,
                &app.title,
                app.current.id.0,
                app.previous.is_some() && app.previous_state.is_some(),
                slots,
                texts,
                &mut out,
            );
            (Ok(out), false)
        }
        "spawn" => {
            let target = name.map(String::from).unwrap_or_else(active_app_name);
            let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let clean = match ensure_app_registered(&mut mgr, &target) {
                Ok(c) => c,
                Err(e) => return (Err(e), false),
            };
            match mgr.registry.spawn_instance(&clean, title, true) {
                Ok(st) => {
                    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
                    NEEDS_RECOMPOSE.store(true, Ordering::Release);
                    let mut out = String::new();
                    write_compose_spawn_json_into(
                        st.handle,
                        st.run.unwrap_or(0),
                        st.surface.unwrap_or(0),
                        &clean,
                        title.unwrap_or(&clean),
                        &mut out,
                    );
                    (Ok(out), false)
                }
                Err(diag) => (Err(preview_diagnostic_string(&diag)), false),
            }
        }
        "invoke" => {
            let Some(ctrl) = control else {
                return (Err(String::from("missing 'control'")), false);
            };
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            if let (Some(inst), Some(surf)) = (instance, surface) {
                let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
                match mgr.registry.invoke_instance(
                    InstanceControlInvoke {
                        instance: cranos_runtime::lifecycle::InstanceId(inst),
                        surface: cranos_runtime::lifecycle::SurfaceId(surf),
                        control: ctrl,
                        input,
                        now_ms: now_ms(),
                    },
                    &mut evaluator,
                    &KernelTelemetry,
                    None,
                ) {
                    Ok(frame) => {
                        mgr.state_gen = mgr.state_gen.saturating_add(1);
                        WINDOW_REV.fetch_add(1, Ordering::AcqRel);
                        NEEDS_RECOMPOSE.store(true, Ordering::Release);
                        let mut out = String::new();
                        write_compose_invoke_instance_json_into(
                            inst,
                            surf,
                            frame.node_count,
                            &frame.texts,
                            &mut out,
                        );
                        (Ok(out), false)
                    }
                    Err(diag) => (Err(preview_diagnostic_string(&diag)), false),
                }
            } else {
                let target = name.map(String::from).unwrap_or_else(active_app_name);
                if let Err(e) = ensure_app_registered(mgr, &target) {
                    return (Err(e), false);
                }
                let (app_id, rev_id, code, mut state, rights) = {
                    let app = mgr.registry.app(&target).unwrap();
                    (
                        app.id,
                        app.current.id,
                        app.current.code.clone(),
                        app.live_state.clone(),
                        app.rights.clone(),
                    )
                };
                let mut services = PreviewServices::new(
                    rights,
                    FakeClock::new(now_ms()),
                    RecordedTelemetry::default(),
                );
                let frame = {
                    let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
                    evaluator.bind_revision(app_id, rev_id);
                    let res =
                        evaluator.invoke_control(&code, ctrl, input, &mut state, &mut services);
                    evaluator.unbind_revision();
                    match res {
                        Ok(f) => f,
                        Err(diag) => return (Err(preview_diagnostic_string(&diag)), false),
                    }
                };
                let _ = mgr.registry.update_live_state(&target, state);
                let mut out = String::with_capacity(96 + target.len() + frame.texts.len() * 24);
                write_compose_invoke_app_json_into(
                    &target,
                    frame.node_count,
                    &frame.texts,
                    &mut out,
                );
                mgr.set_last_eval(&target, frame);
                mgr.state_gen = mgr.state_gen.saturating_add(1);
                SOURCE_REV.fetch_add(1, Ordering::AcqRel);
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
                (Ok(out), false)
            }
        }
        "actions" => {
            let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = crate::tasks::handle("actions", "", "").unwrap_or_default();
            out.push('\n');
            for (idx, a) in mgr.registry.actions().iter().enumerate() {
                if idx > 0 {
                    out.push('\n');
                }
                push_compose_action_line(&mut out, a.id.0, &a.key, &a.title);
            }
            (Ok(out), false)
        }
        "invoke_action" => {
            let Some(raw_id) = action_id else {
                return (Err(String::from("missing 'action_id'")), false);
            };
            (
                invoke_action_by_id(ActionId(raw_id), ActionCaller::Chat, input),
                false,
            )
        }
        other => {
            let mut err = String::with_capacity(120 + other.len());
            write_compose_unknown_action_into(&mut err, other);
            (Err(err), false)
        }
    }
}

pub fn entries() -> Vec<Entry> {
    let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    mgr.registry
        .instances()
        .iter()
        .map(|inst| Entry {
            name: inst.title.clone(),
            status: inst.status(),
            kind: "Compose",
            pinned: false,
            controls: inst.current_revision.controls.clone(),
        })
        .collect()
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    mgr.registry.instance_by_handle(handle)?;
    if let Command::Invoke {
        run,
        surface,
        control,
        input,
    } = cmd
    {
        let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
        let res = mgr
            .registry
            .invoke_instance(
                InstanceControlInvoke {
                    instance: cranos_runtime::lifecycle::InstanceId(run),
                    surface: cranos_runtime::lifecycle::SurfaceId(surface),
                    control,
                    input,
                    now_ms: now_ms(),
                },
                &mut evaluator,
                &KernelTelemetry,
                None,
            )
            .map_err(|d| preview_diagnostic_string(&d))
            .and_then(|_| {
                mgr.registry
                    .instance_by_handle(handle)
                    .map(|inst| Entry {
                        name: inst.title.clone(),
                        status: inst.status(),
                        kind: "Compose",
                        pinned: false,
                        controls: inst.current_revision.controls.clone(),
                    })
                    .ok_or_else(|| String::from("unknown application handle"))
            });
        if res.is_ok() {
            mgr.state_gen = mgr.state_gen.saturating_add(1);
        }
        WINDOW_REV.fetch_add(1, Ordering::AcqRel);
        NEEDS_RECOMPOSE.store(true, Ordering::Release);
        return Some(res);
    }
    let res = mgr
        .registry
        .dispatch_handle(handle, cmd)
        .map_err(|d| preview_diagnostic_string(&d))
        .and_then(|_| {
            mgr.registry
                .instance_by_handle(handle)
                .map(|inst| Entry {
                    name: inst.title.clone(),
                    status: inst.status(),
                    kind: "Compose",
                    pinned: false,
                    controls: inst.current_revision.controls.clone(),
                })
                .ok_or_else(|| String::from("unknown application handle"))
        });
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
    Some(res)
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let surface = mgr.registry.instance_by_handle(handle)?.status().surface?;
    mgr.window_states
        .iter()
        .find(|&&(s, _)| s == surface)
        .map(|&(_, st)| st)
}

pub fn surface_of(state: WindowState) -> Option<u64> {
    let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    mgr.window_states
        .iter()
        .find(|&&(_, st)| st == state)
        .map(|&(s, _)| s)
}

pub(super) fn bind_window(surface: u64, state: WindowState) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = mgr.window_states.iter_mut().find(|(s, _)| *s == surface) {
        entry.1 = state;
    } else {
        mgr.window_states.push((surface, state));
    }
}
