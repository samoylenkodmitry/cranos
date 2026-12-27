//! Live Jetpack-Compose-style Cranpose UI runtime executed directly inside Cranpose's
//! `Composer`, `SlotTable`, `Modifier`, `Brush`, `DrawScope`, and `GraphicsLayer` pipeline.
//!
//! Scripts live in `/ram/apps/<name>.cp.cs` (automatically included in CranOS workspace
//! persistence) and expose stateful reactive composition with `remember`, `mutable_state`,
//! `derived_state`, `launched_effect`, `spring`, `tween`, `animate_float`, `animate_color`,
//! `animatable`, chainable `Modifier` builders, gradients, custom `Canvas` drawing, and
//! interactive controls.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use cranpose::{
    BasicTextField, CornerRadii, DrawScope, GraphicsLayer, Stroke, TextFieldState, WindowConfig,
    WindowModifierExt, WindowResizeDirection,
    prelude::*,
    rememberMutableStateOf,
    text::{FontWeight, TextUnit},
};

use crate::app_window::{AppWindow, first_place};
use crate::applications::Entry;
use crate::build_service;
use crate::cpu;
use crate::cranscript;
use crate::elf_loader;
use crate::sandbox::SandboxError;
use cranos_runtime::builder::BuildBackend;
use cranos_runtime::compose_shell_files_hotpath::{
    ComposeEasingKind, ComposeResizeDir, parse_compose_easing, parse_compose_resize_dir,
    parse_compose_sensor_key, push_compose_action_line, write_compose_cell_key_into,
    write_compose_check_ok_into, write_compose_invoke_action_result_into,
    write_compose_invoke_app_json_into, write_compose_invoke_instance_json_into,
    write_compose_query_json_into, write_compose_ram_path_into, write_compose_run_ok_into,
    write_compose_spawn_json_into, write_compose_undo_ok_into, write_prefixed_str_into,
    write_quoted_field_error_into,
};
use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, EffectDispatch, HostedEffectProvider, ResourceBudget,
    ResourceLimits, RevisionProgramCache, ScriptClosure, ScriptProgram, Val, exec_function_hosted,
    exec_program_hosted, format_cell_slot_key_stack, format_hosted_denial, invoke_closure_hosted,
    read_shared_state, write_shared_state,
};
use cranos_runtime::generated_app::{
    ActionDispatchResult, ActionInvokeEnv, AppActionTarget, AppEvaluator, AppHost, AppId,
    AppRegistry, AppRights, AppStateSnapshot, CandidateSpec, EvaluatedFrame, FakeClock,
    InstanceControlInvoke, LeafBackendKind, LeafExecError, LeafParityMismatch, LeafParityReceipt,
    LeafSandboxRunner, LiveTelemetry, MAX_LEAF_ARGS, MAX_LEAF_ELF_BYTES, PlacedSemanticNode,
    PreviewDiagnostic, PreviewInteraction, PreviewServices, RecordedTelemetry, RevisionId,
    SemanticRect, SemanticRole, StateValue, parse_leaf_args_json_into, push_sha256_hex_into,
    validate_pure_cranscript_leaf, wrap_pure_rust_leaf_source,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    ComposeSlotIndex, compose_eval_easing, compose_hsv_to_rgba, compose_ink_is_dark,
    compose_next_node_key, parse_compose_hex_color, push_i64_dec, validate_compose_app_name,
    write_compose_action_grant_err_into, write_compose_app_list_into,
    write_compose_app_not_found_into, write_compose_cannot_call_method_into,
    write_compose_cannot_read_field_into, write_compose_control_not_found_into,
    write_compose_missing_arg_into, write_compose_missing_brush_arg_into,
    write_compose_only_during_composition_into, write_compose_sensor_grant_err_into,
    write_compose_unknown_action_into, write_compose_unknown_field_into,
    write_compose_unknown_method_into, write_compose_unknown_ns_field_into,
    write_compose_unknown_ns_method_into, write_compose_unknown_sensor_into,
    write_scoped_i64_key_into,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    ComposeSnapshotHasher, collect_unique_app_tabs_into, str_slice_differs,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    compose_needs_hydrate, compose_window_initial_x, preview_diagnostic_string,
    write_compose_tab_tag_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::lifecycle::{ActionId, Command, InstanceId};
use cranos_runtime::tasks::{ActionCaller, Sensor};
use cranos_runtime::ui_frame_hotpath::{
    write_prefixed_u64_into, write_scoped_auto_key_into, write_scoped_key_into,
};
use cranos_runtime::wgsl_pipeline::json_escape_into;
use cranos_shell::controls::{Action as Click, ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{self, palette, radius, size, space, text};
use cranpose::rememberWindowStateAt;

const APP_DIR_PREFIX: &str = "/ram/apps/";
const APP_EXT: &str = ".cp.cs";
const BUILD_LEAF_SH: &[u8] = include_bytes!("../../../scripts/build_rust_app.sh");

const NS_MODIFIER: u32 = 0xFFFF_0001;
const NS_COLOR: u32 = 0xFFFF_0002;
const NS_BRUSH: u32 = 0xFFFF_0003;
const NS_ARRANGEMENT: u32 = 0xFFFF_0004;
const NS_ALIGNMENT: u32 = 0xFFFF_0005;

const TAG_MASK: u32 = 0xFF00_0000;
const IDX_MASK: u32 = 0x00FF_FFFF;
const TAG_STATE: u32 = 0x0100_0000;
const TAG_ANIM: u32 = 0x0200_0000;
const TAG_SCROLL: u32 = 0x0300_0000;
const TAG_TEXT_STATE: u32 = 0x0400_0000;
const TAG_MODIFIER: u32 = 0x1100_0000;
const TAG_COLOR: u32 = 0x1200_0000;
const TAG_BRUSH: u32 = 0x1300_0000;
const TAG_STYLE: u32 = 0x1400_0000;
const TAG_ARRANGEMENT: u32 = 0x1500_0000;
const TAG_ALIGNMENT: u32 = 0x1600_0000;
const TAG_SPEC: u32 = 0x1700_0000;
const TAG_DRAW: u32 = 0x1800_0000;

#[inline]
fn tag_id(tag: u32, idx: usize) -> Val {
    Val::Opaque(tag | ((idx as u32) & IDX_MASK))
}

#[inline]
fn color_rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
    Color::from_rgb_u8(r, g, b).with_alpha(a.clamp(0.0, 1.0))
}

#[inline]
fn rect_xywh(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_origin_size(Point::new(x, y), Size::new(w, h))
}

struct ComposeManager {
    registry: AppRegistry,
    program_cache: RevisionProgramCache,
    active_name: Option<String>,
    state_gen: u64,
    last_evals: Vec<(String, EvaluatedFrame)>,
    window_states: Vec<(u64, WindowState)>,
}

static MANAGER: Mutex<ComposeManager> = Mutex::new(ComposeManager {
    registry: AppRegistry::new(),
    program_cache: RevisionProgramCache::new(),
    active_name: None,
    state_gen: 1,
    last_evals: Vec::new(),
    window_states: Vec::new(),
});
static SOURCE_REV: AtomicU64 = AtomicU64::new(1);
static WINDOW_REV: AtomicU64 = AtomicU64::new(0);
static HAS_ACTIVE_ANIMS: AtomicBool = AtomicBool::new(false);
static HAS_PERIODIC_TIMERS: AtomicBool = AtomicBool::new(false);
static NEEDS_RECOMPOSE: AtomicBool = AtomicBool::new(false);

fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

struct KernelTelemetry;

impl LiveTelemetry for KernelTelemetry {
    fn sensor(&self, s: Sensor) -> Option<u32> {
        crate::tasks::sensor_reading(s)
    }

    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        crate::tasks::value(name, field)
    }
}

fn persist_to_ram(name: &str, code: &str, _state: &AppStateSnapshot) -> Result<(), String> {
    cranscript::ram_write(&app_ram_path(name), code)
        .map(|_| ())
        .map_err(String::from)
}

fn persist_noop(_name: &str, _code: &str, _state: &AppStateSnapshot) -> Result<(), String> {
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

fn sanitize_name(raw: &str) -> Result<String, String> {
    validate_compose_app_name(raw)
        .map(String::from)
        .map_err(String::from)
}

fn app_ram_path(name: &str) -> String {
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

fn format_preview_err(err: String) -> PreviewDiagnostic {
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

fn ensure_app_registered(mgr: &mut ComposeManager, target: &str) -> Result<String, String> {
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

fn reset_app_state(name: &str) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_live_state(name, AppStateSnapshot::new(1));
    mgr.state_gen = mgr.state_gen.saturating_add(1);
    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

fn sync_live_snapshot(name: &str, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr.registry.update_live_state(name, snap);
}

fn sync_instance_snapshot(instance_id: u64, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_instance_state(InstanceId(instance_id), snap);
}

fn undo_app(name: &str) -> Result<String, String> {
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

fn bind_window(surface: u64, state: WindowState) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = mgr.window_states.iter_mut().find(|(s, _)| *s == surface) {
        entry.1 = state;
    } else {
        mgr.window_states.push((surface, state));
    }
}

fn val_to_state(v: &Val) -> Option<StateValue> {
    match v {
        Val::Null => Some(StateValue::Null),
        Val::Bool(b) => Some(StateValue::Bool(*b)),
        Val::Int(i) => Some(StateValue::Int(*i)),
        Val::Float(f) => Some(StateValue::Float(*f)),
        Val::Str(s) => Some(StateValue::Str(s.clone())),
        Val::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(val_to_state(item)?);
            }
            Some(StateValue::List(out))
        }
        Val::Opaque(_) | Val::Closure(_) => None,
    }
}

fn state_to_val(sv: &StateValue) -> Val {
    match sv {
        StateValue::Null => Val::Null,
        StateValue::Bool(b) => Val::Bool(*b),
        StateValue::Int(i) => Val::Int(*i),
        StateValue::Float(f) => Val::Float(*f),
        StateValue::Str(s) => Val::Str(s.clone()),
        StateValue::List(items) => Val::List(items.iter().map(state_to_val).collect()),
    }
}

type EasingKind = ComposeEasingKind;

fn eval_easing(kind: EasingKind, t: f32) -> f32 {
    compose_eval_easing(kind, t)
}

#[derive(Clone, Copy)]
enum AnimSpec {
    Spring { damping_ratio: f32, stiffness: f32 },
    Tween { duration_s: f32, easing: EasingKind },
}

impl Default for AnimSpec {
    fn default() -> Self {
        Self::Spring {
            damping_ratio: 0.75,
            stiffness: 400.0,
        }
    }
}

struct AnimTrack {
    value: f32,
    velocity: f32,
    start: f32,
    target: f32,
    elapsed_s: f32,
    spec: AnimSpec,
    running: bool,
}

impl AnimTrack {
    fn new(initial: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            start: initial,
            target: initial,
            elapsed_s: 0.0,
            spec: AnimSpec::default(),
            running: false,
        }
    }

    fn snap_to(&mut self, v: f32) {
        self.value = v;
        self.velocity = 0.0;
        self.start = v;
        self.target = v;
        self.elapsed_s = 0.0;
        self.running = false;
    }

    fn animate_to(&mut self, target: f32, spec: AnimSpec) {
        if (self.target - target).abs() < 1e-4 && (self.value - target).abs() < 1e-4 {
            self.running = false;
            return;
        }
        if (self.target - target).abs() >= 1e-4 || !self.running {
            self.start = self.value;
            self.target = target;
            self.elapsed_s = 0.0;
            self.spec = spec;
            self.running = true;
        }
    }

    fn step(&mut self, dt_s: f32) -> bool {
        if !self.running {
            return false;
        }
        match self.spec {
            AnimSpec::Tween { duration_s, easing } => {
                if duration_s <= 1e-4 {
                    self.snap_to(self.target);
                    return false;
                }
                self.elapsed_s += dt_s;
                let t = (self.elapsed_s / duration_s).clamp(0.0, 1.0);
                self.value = self.start + (self.target - self.start) * eval_easing(easing, t);
                if t >= 1.0 {
                    self.snap_to(self.target);
                }
            }
            AnimSpec::Spring {
                damping_ratio,
                stiffness,
            } => {
                let k = stiffness.clamp(1.0, 10_000.0);
                let zeta = damping_ratio.clamp(0.05, 4.0);
                let c = 2.0 * zeta * libm::sqrtf(k);
                let substeps = ((dt_s / 0.004).ceil() as usize).clamp(1, 16);
                let h = dt_s / (substeps as f32);
                for _ in 0..substeps {
                    let disp = self.value - self.target;
                    let accel = -k * disp - c * self.velocity;
                    self.velocity += accel * h;
                    self.value += self.velocity * h;
                }
                if (self.value - self.target).abs() < 0.001 && self.velocity.abs() < 0.01 {
                    self.snap_to(self.target);
                }
            }
        }
        self.running
    }
}

struct PersistentStore {
    bound_name: String,
    revision: u64,
    state_gen: u64,
    program: Option<Arc<ScriptProgram>>,
    last_error: Option<String>,
    start_ns: u64,
    last_frame_ns: u64,
    frame_time_s: f32,
    remembers: Vec<(String, Val)>,
    remember_index: ComposeSlotIndex,
    effects: Vec<(String, String)>,
    effect_index: ComposeSlotIndex,
    states: Vec<Val>,
    anims: Vec<AnimTrack>,
    color_anims: Vec<(String, [AnimTrack; 4])>,
    color_anim_index: ComposeSlotIndex,
    scrolls: Vec<ScrollState>,
    text_states: Vec<TextFieldState>,
    last_synced_fingerprint: Option<u64>,
}

fn hash_val_for_snapshot(h: &mut ComposeSnapshotHasher, v: &Val) {
    match v {
        Val::Null => h.write_u64(0),
        Val::Bool(b) => {
            h.write_u64(1);
            h.write_u64(u64::from(*b));
        }
        Val::Int(i) => {
            h.write_u64(2);
            h.write_u64(*i as u64);
        }
        Val::Float(f) => {
            h.write_u64(3);
            h.write_u64(if *f == 0.0 { 0 } else { f.to_bits() });
        }
        Val::Str(s) => {
            h.write_u64(4);
            h.write_str_framed(s);
        }
        Val::List(items) => {
            h.write_u64(5);
            h.write_u64(items.len() as u64);
            for item in items {
                hash_val_for_snapshot(h, item);
            }
        }
        Val::Opaque(id) => {
            h.write_u64(6);
            h.write_u64(u64::from(*id));
        }
        Val::Closure(_) => h.write_u64(7),
    }
}

impl PersistentStore {
    fn new() -> Self {
        let now = cpu::now_nanos();
        Self {
            bound_name: String::new(),
            revision: 0,
            state_gen: 0,
            program: None,
            last_error: None,
            start_ns: now,
            last_frame_ns: now,
            frame_time_s: 0.0,
            remembers: Vec::new(),
            remember_index: ComposeSlotIndex::new(),
            effects: Vec::new(),
            effect_index: ComposeSlotIndex::new(),
            states: Vec::new(),
            anims: Vec::new(),
            color_anims: Vec::new(),
            color_anim_index: ComposeSlotIndex::new(),
            scrolls: Vec::new(),
            text_states: Vec::new(),
            last_synced_fingerprint: None,
        }
    }

    fn snapshot_fingerprint(&self, schema_version: u64) -> u64 {
        let mut h = ComposeSnapshotHasher::new();
        h.write_u64(schema_version);
        h.write_u64(self.remembers.len() as u64);
        for (key, val) in &self.remembers {
            h.write_str_framed(key);
            match val {
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_STATE => {
                    h.write_u64(10);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(cell) = self.states.get(idx) {
                        hash_val_for_snapshot(&mut h, cell);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_TEXT_STATE => {
                    h.write_u64(11);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(ts) = self.text_states.get(idx) {
                        let txt = ts.text();
                        h.write_str_framed(&txt);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_SCROLL => {
                    h.write_u64(12);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(sc) = self.scrolls.get(idx) {
                        h.write_f32(sc.value());
                    }
                }
                other => {
                    h.write_u64(13);
                    hash_val_for_snapshot(&mut h, other);
                }
            }
        }
        h.write_u64(self.effects.len() as u64);
        for (k, v) in &self.effects {
            h.write_str_framed(k);
            h.write_str_framed(v);
        }
        h.finish()
    }

    fn export_snapshot_if_dirty(&mut self, schema_version: u64) -> Option<AppStateSnapshot> {
        let fp = self.snapshot_fingerprint(schema_version);
        if self.last_synced_fingerprint == Some(fp) {
            return None;
        }
        self.last_synced_fingerprint = Some(fp);
        Some(self.export_snapshot(schema_version))
    }

    fn export_snapshot(&self, schema_version: u64) -> AppStateSnapshot {
        let mut snap = AppStateSnapshot::new(schema_version);
        for (key, val) in &self.remembers {
            match val {
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_STATE => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(cell) = self.states.get(idx).and_then(val_to_state) {
                        let mut slot_key = String::with_capacity(7 + key.len());
                        slot_key.push_str("__cell:");
                        slot_key.push_str(key);
                        snap.set_slot(slot_key, cell);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_TEXT_STATE => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(ts) = self.text_states.get(idx) {
                        snap.set_text(key.clone(), ts.text());
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_SCROLL => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(sc) = self.scrolls.get(idx) {
                        snap.set_scroll(key.clone(), sc.value());
                    }
                }
                other => {
                    if let Some(sv) = val_to_state(other) {
                        snap.set_slot(key.clone(), sv);
                    }
                }
            }
        }
        snap.effects = self.effects.clone();
        snap
    }

    fn hydrate_from(
        &mut self,
        name: &str,
        rev: u64,
        state_gen: u64,
        program: Result<Arc<ScriptProgram>, String>,
        snap: &AppStateSnapshot,
    ) {
        self.bound_name.clear();
        self.bound_name.push_str(name);
        self.revision = rev;
        self.state_gen = state_gen;
        self.remembers.clear();
        self.remembers
            .reserve(snap.slots.len() + snap.text_fields.len() + snap.scrolls.len());
        self.remember_index.clear();
        self.effects.clone_from(&snap.effects);
        self.effect_index.clear();
        for i in 0..self.effects.len() {
            let effects = &self.effects;
            self.effect_index
                .insert_index(i, |idx| effects[idx].0.as_str());
        }
        self.states.clear();
        self.anims.clear();
        self.color_anims.clear();
        self.color_anim_index.clear();
        self.scrolls.clear();
        self.scrolls.reserve(snap.scrolls.len());
        self.text_states.clear();
        self.text_states.reserve(snap.text_fields.len());
        self.last_synced_fingerprint = None;
        let now = cpu::now_nanos();
        self.start_ns = now;
        self.last_frame_ns = now;
        self.frame_time_s = 0.0;

        for (key, sv) in &snap.slots {
            if let Some(orig) = key.strip_prefix("__cell:") {
                let idx = self.states.len();
                self.states.push(state_to_val(sv));
                self.push_remember_indexed(String::from(orig), tag_id(TAG_STATE, idx));
            } else {
                self.push_remember_indexed(key.clone(), state_to_val(sv));
            }
        }
        for (key, txt) in &snap.text_fields {
            let idx = self.text_states.len();
            self.text_states.push(TextFieldState::new(txt.clone()));
            self.push_remember_indexed(key.clone(), tag_id(TAG_TEXT_STATE, idx));
        }
        for (key, off) in &snap.scrolls {
            let idx = self.scrolls.len();
            self.scrolls.push(ScrollState::new(*off));
            self.push_remember_indexed(key.clone(), tag_id(TAG_SCROLL, idx));
        }

        match program {
            Ok(prog) => {
                self.program = Some(prog);
                self.last_error = None;
            }
            Err(err) => {
                self.program = None;
                self.last_error = Some(err);
            }
        }
    }

    fn advance_clock(&mut self) -> bool {
        let now = cpu::now_nanos();
        let dt_s = ((now.saturating_sub(self.last_frame_ns)) as f32 * 1e-9).clamp(0.0, 0.05);
        self.last_frame_ns = now;
        self.frame_time_s = (now.saturating_sub(self.start_ns)) as f32 * 1e-9;
        let mut any = false;
        for a in &mut self.anims {
            if a.step(dt_s) {
                any = true;
            }
        }
        for (_, chs) in &mut self.color_anims {
            for ch in chs.iter_mut() {
                if ch.step(dt_s) {
                    any = true;
                }
            }
        }
        any
    }

    fn push_remember_indexed(&mut self, key: String, val: Val) {
        let idx = self.remembers.len();
        self.remembers.push((key, val));
        let remembers = &self.remembers;
        self.remember_index
            .insert_index(idx, |i| remembers[i].0.as_str());
    }

    fn find_remember(&self, key: &str) -> Option<Val> {
        let remembers = &self.remembers;
        self.remember_index
            .lookup(key, |i| remembers[i].0.as_str())
            .map(|i| remembers[i].1.clone())
    }

    fn put_remember(&mut self, key: String, val: Val) {
        let remembers = &self.remembers;
        if let Some(idx) = self
            .remember_index
            .lookup(&key, |i| remembers[i].0.as_str())
        {
            self.remembers[idx].1 = val;
        } else {
            self.push_remember_indexed(key, val);
        }
    }
}

#[derive(Default)]
struct FrameArena {
    modifiers: Vec<Modifier>,
    colors: Vec<Color>,
    brushes: Vec<Brush>,
    styles: Vec<TextStyle>,
    arrangements: Vec<LinearArrangement>,
    alignments: Vec<Alignment>,
    specs: Vec<AnimSpec>,
    draw_ops: Vec<ScriptDrawOp>,
    draw_size: Size,
    key_prefix: Vec<String>,
    key_seg_pool: Vec<String>,
    key_scratch: String,
    dep_scratch: String,
    slot_seq: u32,
    node_seq: u64,
    first_error: Option<String>,
}

impl FrameArena {
    fn reset_for_frame(&mut self, draw_size: Size) {
        self.modifiers.clear();
        self.colors.clear();
        self.brushes.clear();
        self.styles.clear();
        self.arrangements.clear();
        self.alignments.clear();
        self.specs.clear();
        self.draw_ops.clear();
        self.draw_size = draw_size;
        while let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
        self.slot_seq = 0;
        self.node_seq = 0;
        self.first_error = None;
    }

    fn push_key_index(&mut self, index: usize) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        cranos_runtime::openai_sse::push_u64_dec(&mut seg, index as u64);
        self.key_prefix.push(seg);
    }

    fn pop_key_seg(&mut self) {
        if let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
    }

    fn take_dep_scratch(&mut self) -> String {
        let mut out = core::mem::take(&mut self.dep_scratch);
        out.clear();
        out
    }

    fn restore_dep_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.dep_scratch.capacity() {
            buf.clear();
            self.dep_scratch = buf;
        }
    }

    fn take_auto_key_scratch(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    fn take_scoped_key_scratch(&mut self, raw: &str) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_key_into(&mut out, &self.key_prefix, raw);
        out
    }

    fn restore_key_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.key_scratch.capacity() {
            buf.clear();
            self.key_scratch = buf;
        }
    }

    fn next_auto_key(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = String::with_capacity(kind.len() + 12 + self.key_prefix.len() * 8);
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    fn push_key_str(&mut self, raw: &str) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(raw.len()));
        seg.clear();
        seg.push_str(raw);
        self.key_prefix.push(seg);
    }

    fn push_key_i64(&mut self, value: i64) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        push_i64_dec(&mut seg, value);
        self.key_prefix.push(seg);
    }

    fn take_scoped_i64_key_scratch(&mut self, value: i64) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        write_scoped_i64_key_into(&mut out, &self.key_prefix, value);
        out
    }

    fn next_node_key(&mut self) -> u64 {
        compose_next_node_key(&mut self.node_seq, &self.key_prefix)
    }

    fn push_mod(&mut self, m: Modifier) -> Val {
        let i = self.modifiers.len();
        self.modifiers.push(m);
        tag_id(TAG_MODIFIER, i)
    }

    fn push_color(&mut self, c: Color) -> Val {
        let i = self.colors.len();
        self.colors.push(c);
        tag_id(TAG_COLOR, i)
    }

    fn push_brush(&mut self, b: Brush) -> Val {
        let i = self.brushes.len();
        self.brushes.push(b);
        tag_id(TAG_BRUSH, i)
    }

    fn push_style(&mut self, s: TextStyle) -> Val {
        let i = self.styles.len();
        self.styles.push(s);
        tag_id(TAG_STYLE, i)
    }

    fn push_arr(&mut self, a: LinearArrangement) -> Val {
        let i = self.arrangements.len();
        self.arrangements.push(a);
        tag_id(TAG_ARRANGEMENT, i)
    }

    fn push_align(&mut self, a: Alignment) -> Val {
        let i = self.alignments.len();
        self.alignments.push(a);
        tag_id(TAG_ALIGNMENT, i)
    }

    fn push_spec(&mut self, s: AnimSpec) -> Val {
        let i = self.specs.len();
        self.specs.push(s);
        tag_id(TAG_SPEC, i)
    }

    fn get_mod(&self, v: &Val) -> Option<Modifier> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_MODIFIER)
            .then(|| self.modifiers.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    fn get_color(&self, v: &Val) -> Option<Color> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_COLOR)
            .then(|| self.colors.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_brush(&self, v: &Val) -> Option<Brush> {
        let id = v.as_opaque()?;
        if (id & TAG_MASK) == TAG_BRUSH {
            self.brushes.get((id & IDX_MASK) as usize).cloned()
        } else if (id & TAG_MASK) == TAG_COLOR {
            self.colors
                .get((id & IDX_MASK) as usize)
                .copied()
                .map(Brush::solid)
        } else {
            None
        }
    }

    fn get_style(&self, v: &Val) -> Option<TextStyle> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_STYLE)
            .then(|| self.styles.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    fn get_arr(&self, v: &Val) -> Option<LinearArrangement> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ARRANGEMENT)
            .then(|| self.arrangements.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_align(&self, v: &Val) -> Option<Alignment> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ALIGNMENT)
            .then(|| self.alignments.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_spec(&self, v: &Val) -> Option<AnimSpec> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_SPEC)
            .then(|| self.specs.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    fn get_color_list(&self, v: &Val) -> Result<Vec<Color>, String> {
        let Val::List(items) = v else {
            return Err(String::from("expected list of Color values"));
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(self.get_color(it).ok_or("list entry is not a Color")?);
        }
        if out.is_empty() {
            return Err(String::from("gradient color list cannot be empty"));
        }
        Ok(out)
    }

    fn record_error(&mut self, err: String) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }
}

#[derive(Clone)]
enum ScriptDrawOp {
    Content,
    Rect(Rect, Brush),
    RoundRect(Rect, f32, Brush),
    StrokeRect(Rect, f32, Brush),
    StrokeRoundRect(Rect, f32, f32, Brush),
    Circle(Point, f32, Brush),
    StrokeCircle(Point, f32, f32, Brush),
    Line(Point, Point, f32, Brush),
}

fn replay_draw_ops(ops: &mut Vec<ScriptDrawOp>, scope: &mut dyn DrawScope) {
    for op in ops.drain(..) {
        match op {
            ScriptDrawOp::Content => scope.draw_content(),
            ScriptDrawOp::Rect(r, b) => scope.draw_rect_at(r, b),
            ScriptDrawOp::RoundRect(r, rad, b) => {
                scope.draw_round_rect_at(r, b, CornerRadii::uniform(rad));
            }
            ScriptDrawOp::StrokeRect(r, w, b) => scope.draw_rect_at_stroked(r, b, Stroke::new(w)),
            ScriptDrawOp::StrokeRoundRect(r, rad, w, b) => {
                scope.draw_round_rect_at_stroked(r, b, CornerRadii::uniform(rad), Stroke::new(w));
            }
            ScriptDrawOp::Circle(c, rad, b) => scope.draw_circle(b, c, rad),
            ScriptDrawOp::StrokeCircle(c, rad, w, b) => {
                scope.draw_circle_stroked(b, c, rad, Stroke::new(w));
            }
            ScriptDrawOp::Line(a, b, w, br) => scope.draw_line(br, a, b, Stroke::new(w)),
        }
    }
}

fn val_display_str<'a>(val: &'a Val, scratch: &'a mut String) -> &'a str {
    match val {
        Val::Str(s) => s.as_str(),
        Val::Bool(b) => {
            if *b {
                "true"
            } else {
                "false"
            }
        }
        Val::Closure(_) => "<closure>",
        Val::Null => "null",
        other => {
            scratch.clear();
            other.write_display_into(scratch);
            scratch.as_str()
        }
    }
}

fn parse_hex_color(raw: &str) -> Result<Color, String> {
    let [r, g, b, a] = parse_compose_hex_color(raw).map_err(String::from)?;
    Ok(color_rgba(r, g, b, a as f32 / 255.0))
}

fn hsv_to_color(h: f32, s: f32, v: f32, a: f32) -> Color {
    let [r, g, b, al] = compose_hsv_to_rgba(h, s, v, a);
    Color::rgba(r, g, b, al)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvalPhase {
    Compose,
    Event,
    Draw,
}

struct HeadlessControl {
    label: String,
    kind: HeadlessControlKind,
}

enum HeadlessControlKind {
    Button(ScriptClosure),
    Toggle { cl: ScriptClosure, next: bool },
    Slider { cl: ScriptClosure, value: f64 },
    TextField(usize),
    Clickable(ScriptClosure),
}

struct HeadlessSession<'h> {
    snap: &'h mut AppStateSnapshot,
    host: &'h mut dyn AppHost,
    remembers: Vec<(String, Val)>,
    cells: Vec<(String, StateValue)>,
    text_keys: Vec<String>,
    scroll_keys: Vec<String>,
    anims: Vec<AnimTrack>,
    color_anims: Vec<(String, [AnimTrack; 4])>,
    node_count: usize,
    texts: Vec<String>,
    controls: Vec<HeadlessControl>,
    semantics: Vec<PlacedSemanticNode>,
    next_sem_id: u64,
    next_sem_y: f32,
    draws: Vec<(Size, ScriptClosure)>,
    shader_handles: Vec<u64>,
    dirty: u64,
    frame_time_s: f32,
}

impl<'h> HeadlessSession<'h> {
    fn new(snap: &'h mut AppStateSnapshot, host: &'h mut dyn AppHost) -> Self {
        let frame_time_s = (host.now_ms() as f32) * 1e-3;
        Self {
            snap,
            host,
            remembers: Vec::new(),
            cells: Vec::new(),
            text_keys: Vec::new(),
            scroll_keys: Vec::new(),
            anims: Vec::new(),
            color_anims: Vec::new(),
            node_count: 0,
            texts: Vec::new(),
            controls: Vec::new(),
            semantics: Vec::new(),
            next_sem_id: 1,
            next_sem_y: 0.0,
            draws: Vec::new(),
            shader_handles: Vec::new(),
            dirty: 0,
            frame_time_s,
        }
    }

    fn push_semantic(
        &mut self,
        role: SemanticRole,
        label: String,
        width: f32,
        height: f32,
        clickable: bool,
        value_text: Option<String>,
    ) {
        let id = self.next_sem_id;
        self.next_sem_id = self.next_sem_id.saturating_add(1);
        let y = self.next_sem_y;
        self.next_sem_y += height.max(0.0) + 8.0;
        self.semantics.push(PlacedSemanticNode {
            id,
            role,
            label,
            bounds: SemanticRect::new(0.0, y, width, height),
            clickable,
            value_text,
        });
    }

    fn push_control(
        &mut self,
        label: String,
        kind: HeadlessControlKind,
        role: SemanticRole,
        width: f32,
        height: f32,
        value_text: Option<String>,
    ) {
        self.push_semantic(role, label.clone(), width, height, true, value_text);
        self.controls.push(HeadlessControl { label, kind });
    }
}

fn take_val_display(val: Val) -> String {
    match val {
        Val::Str(s) => s,
        other => other.to_display(),
    }
}

fn take_arg_display(args: &mut [Val], idx: usize) -> Option<String> {
    let slot = args.get_mut(idx)?;
    Some(take_val_display(core::mem::replace(slot, Val::Null)))
}

struct LiveBackendMeta {
    rights: AppRights,
    sync_name: String,
    sync_instance: Option<u64>,
    owner_surface: Option<u64>,
    cb_arena: Rc<RefCell<FrameArena>>,
    cb_event_budget: Rc<ResourceBudget>,
    cb_draw_budget: Rc<ResourceBudget>,
    cb_in_use: Cell<bool>,
    draw_ops_scratch: Rc<RefCell<Vec<ScriptDrawOp>>>,
}

impl LiveBackendMeta {
    fn new(
        rights: AppRights,
        sync_name: String,
        sync_instance: Option<u64>,
        owner_surface: Option<u64>,
    ) -> Self {
        Self {
            rights,
            sync_name,
            sync_instance,
            owner_surface,
            cb_arena: Rc::new(RefCell::new(FrameArena::default())),
            cb_event_budget: Rc::new(ResourceBudget::new(ResourceLimits::hosted_event())),
            cb_draw_budget: Rc::new(ResourceBudget::new(ResourceLimits::hosted_draw())),
            cb_in_use: Cell::new(false),
            draw_ops_scratch: Rc::new(RefCell::new(Vec::new())),
        }
    }
}

struct CallbackArenaLease<'a>(&'a Cell<bool>);

impl Drop for CallbackArenaLease<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

type DrawCallback = Rc<dyn Fn(&mut dyn DrawScope)>;

#[derive(Clone)]
struct LiveBackend {
    store: Rc<RefCell<PersistentStore>>,
    rev_state: MutableState<u64>,
    meta: Rc<LiveBackendMeta>,
}

impl LiveBackend {
    fn sync_state(&self) {
        if let Some(snap) = self.store.borrow_mut().export_snapshot_if_dirty(1) {
            if let Some(inst) = self.meta.sync_instance {
                sync_instance_snapshot(inst, snap);
            } else if !self.meta.sync_name.is_empty() {
                sync_live_snapshot(&self.meta.sync_name, snap);
            }
        }
    }
}

enum HostBackend<'h> {
    Live(LiveBackend),
    Headless(Box<HeadlessSession<'h>>),
}

struct ComposeHost<'h> {
    backend: HostBackend<'h>,
    arena: Rc<RefCell<FrameArena>>,
    budget: Rc<ResourceBudget>,
    phase: EvalPhase,
}

fn parse_sensor_key(raw: &str) -> Option<Sensor> {
    parse_compose_sensor_key(raw)
}

impl<'h> ComposeHost<'h> {
    fn is_headless(&self) -> bool {
        matches!(self.backend, HostBackend::Headless(_))
    }

    fn live_child(&self) -> ComposeHost<'static> {
        match &self.backend {
            HostBackend::Live(live) => ComposeHost {
                backend: HostBackend::Live(live.clone()),
                arena: Rc::clone(&self.arena),
                budget: Rc::clone(&self.budget),
                phase: self.phase,
            },
            HostBackend::Headless(_) => unreachable!("live_child called on headless host"),
        }
    }

    fn bump_reactive_state(&mut self) {
        match &mut self.backend {
            HostBackend::Live(live) => {
                live.rev_state.set(live.rev_state.get().wrapping_add(1));
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
            }
            HostBackend::Headless(h) => {
                h.dirty = h.dirty.wrapping_add(1);
            }
        }
    }

    fn make_event_callback(&self, cl: ScriptClosure) -> Rc<dyn Fn(Vec<Val>)> {
        let HostBackend::Live(live) = &self.backend else {
            unreachable!("make_event_callback called on headless host");
        };
        let live = live.clone();
        Rc::new(move |args: Vec<Val>| {
            let (_lease, arena, budget) = if !live.meta.cb_in_use.replace(true) {
                (
                    Some(CallbackArenaLease(&live.meta.cb_in_use)),
                    Rc::clone(&live.meta.cb_arena),
                    Rc::clone(&live.meta.cb_event_budget),
                )
            } else {
                (
                    None,
                    Rc::new(RefCell::new(FrameArena::default())),
                    Rc::new(ResourceBudget::new(ResourceLimits::hosted_event())),
                )
            };
            arena.borrow_mut().reset_for_frame(Size::ZERO);
            budget.reset();
            let rev_state = live.rev_state;
            let store = Rc::clone(&live.store);
            let mut host = ComposeHost {
                backend: HostBackend::Live(live.clone()),
                arena: Rc::clone(&arena),
                budget: Rc::clone(&budget),
                phase: EvalPhase::Event,
            };
            if let Err(err) = invoke_closure_hosted(&cl, args, Rc::clone(&budget), &mut host) {
                store.borrow_mut().last_error = Some(err);
                rev_state.set(rev_state.get().wrapping_add(1));
                NEEDS_RECOMPOSE.store(true, Ordering::Release);
            } else {
                live.sync_state();
            }
        })
    }

    fn make_draw_callback(&self, cl: ScriptClosure) -> DrawCallback {
        let HostBackend::Live(live) = &self.backend else {
            unreachable!("make_draw_callback called on headless host");
        };
        let live = live.clone();
        Rc::new(move |scope: &mut dyn DrawScope| {
            let (_lease, arena, budget, replay_ops) = if !live.meta.cb_in_use.replace(true) {
                (
                    Some(CallbackArenaLease(&live.meta.cb_in_use)),
                    Rc::clone(&live.meta.cb_arena),
                    Rc::clone(&live.meta.cb_draw_budget),
                    Rc::clone(&live.meta.draw_ops_scratch),
                )
            } else {
                (
                    None,
                    Rc::new(RefCell::new(FrameArena::default())),
                    Rc::new(ResourceBudget::new(ResourceLimits::hosted_draw())),
                    Rc::new(RefCell::new(Vec::new())),
                )
            };
            arena.borrow_mut().reset_for_frame(scope.size());
            budget.reset();
            let mut host = ComposeHost {
                backend: HostBackend::Live(live.clone()),
                arena: Rc::clone(&arena),
                budget: Rc::clone(&budget),
                phase: EvalPhase::Draw,
            };
            let _ = invoke_closure_hosted(
                &cl,
                vec![tag_id(TAG_DRAW, 0)],
                Rc::clone(&budget),
                &mut host,
            );
            let mut ops = replay_ops.borrow_mut();
            ops.clear();
            core::mem::swap(&mut arena.borrow_mut().draw_ops, &mut *ops);
            replay_draw_ops(&mut ops, scope);
            ops.clear();
        })
    }

    fn invoke_content_closure(&self, cl: ScriptClosure) {
        let mut child = self.live_child();
        if let Err(err) =
            invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
        {
            self.arena.borrow_mut().record_error(err);
        }
    }

    fn run_headless_closure(&mut self, cl: &ScriptClosure, args: Vec<Val>) -> Result<Val, String> {
        invoke_closure_hosted(cl, args, Rc::clone(&self.budget), self)
    }

    fn read_shared_slot(&self, key: &str, default: Val) -> Val {
        match &self.backend {
            HostBackend::Live(live) => {
                let st = live.store.borrow();
                match st.find_remember(key) {
                    Some(Val::Opaque(id)) if (id & TAG_MASK) == TAG_STATE => st
                        .states
                        .get((id & IDX_MASK) as usize)
                        .cloned()
                        .unwrap_or(default),
                    Some(other) => other,
                    None => default,
                }
            }
            HostBackend::Headless(h) => read_shared_state(h.snap, key)
                .map(state_to_val)
                .unwrap_or(default),
        }
    }

    fn write_shared_slot(&mut self, key: &str, val: Val) {
        match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                match st.find_remember(key) {
                    Some(Val::Opaque(id)) if (id & TAG_MASK) == TAG_STATE => {
                        let idx = (id & IDX_MASK) as usize;
                        if let Some(slot) = st.states.get_mut(idx) {
                            *slot = val;
                        }
                    }
                    Some(_) => {
                        st.put_remember(String::from(key), val);
                    }
                    None => {
                        let idx = st.states.len();
                        st.states.push(val);
                        st.put_remember(String::from(key), tag_id(TAG_STATE, idx));
                    }
                }
            }
            HostBackend::Headless(h) => {
                let sv = val_to_state(&val).unwrap_or(StateValue::Null);
                let mut cell_k = String::with_capacity(7 + key.len());
                write_compose_cell_key_into(key, &mut cell_k);
                for (ck, cell_val) in &mut h.cells {
                    if ck == &cell_k || ck == key {
                        *cell_val = sv.clone();
                    }
                }
                write_shared_state(h.snap, key, sv);
                if h.snap.slot(&cell_k).is_none()
                    && let Some((_, slot)) = h.remembers.iter_mut().find(|(k, _)| k == key)
                {
                    *slot = val;
                }
            }
        }
        self.bump_reactive_state();
    }

    fn frame_time_s(&self) -> f32 {
        match &self.backend {
            HostBackend::Live(live) => live.store.borrow().frame_time_s,
            HostBackend::Headless(h) => h.frame_time_s,
        }
    }

    fn state_get(&self, idx: usize) -> Val {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .states
                .get(idx)
                .cloned()
                .unwrap_or(Val::Null),
            HostBackend::Headless(h) => h
                .cells
                .get(idx)
                .map(|(_, sv)| state_to_val(sv))
                .unwrap_or(Val::Null),
        }
    }

    fn state_set(&mut self, idx: usize, v: Val) {
        match &mut self.backend {
            HostBackend::Live(live) => {
                if let Some(slot) = live.store.borrow_mut().states.get_mut(idx) {
                    *slot = v;
                }
            }
            HostBackend::Headless(h) => {
                let sv = val_to_state(&v).unwrap_or(StateValue::Null);
                if let Some((slot_key, cell)) = h.cells.get_mut(idx) {
                    *cell = sv.clone();
                    if !slot_key.is_empty() {
                        let key = slot_key.clone();
                        h.snap.set_slot(key, sv);
                    }
                }
            }
        }
        self.bump_reactive_state();
    }

    fn anim_value(&self, idx: usize) -> f64 {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .map_or(0.0, |a| a.value as f64),
            HostBackend::Headless(h) => h.anims.get(idx).map_or(0.0, |a| a.value as f64),
        }
    }

    fn anim_target(&self, idx: usize) -> f64 {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .map_or(0.0, |a| a.target as f64),
            HostBackend::Headless(h) => h.anims.get(idx).map_or(0.0, |a| a.target as f64),
        }
    }

    fn anim_running(&self, idx: usize) -> bool {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .is_some_and(|a| a.running),
            HostBackend::Headless(h) => h.anims.get(idx).is_some_and(|a| a.running),
        }
    }

    fn anim_snap(&mut self, idx: usize, v: f32) {
        match &mut self.backend {
            HostBackend::Live(live) => {
                if let Some(a) = live.store.borrow_mut().anims.get_mut(idx) {
                    a.snap_to(v);
                }
            }
            HostBackend::Headless(h) => {
                if let Some(a) = h.anims.get_mut(idx) {
                    a.snap_to(v);
                }
            }
        }
        self.bump_reactive_state();
    }

    fn schedule_timer_ms(&mut self, ms: u64) -> Result<(), String> {
        match &mut self.backend {
            HostBackend::Live(live) => {
                if live.meta.rights.allow_timers {
                    Ok(())
                } else {
                    Err(preview_diagnostic_string(&PreviewDiagnostic::rights(
                        "timer permission not granted",
                    )))
                }
            }
            HostBackend::Headless(h) => h
                .host
                .schedule_timer(ms)
                .map(|_| ())
                .map_err(|d| preview_diagnostic_string(&d)),
        }
    }

    fn anim_to(&mut self, idx: usize, target: f32, spec: AnimSpec) -> Result<(), String> {
        self.schedule_timer_ms(16)?;
        match &mut self.backend {
            HostBackend::Live(live) => {
                if let Some(a) = live.store.borrow_mut().anims.get_mut(idx) {
                    a.animate_to(target, spec);
                }
                HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
            }
            HostBackend::Headless(h) => {
                if let Some(a) = h.anims.get_mut(idx) {
                    a.animate_to(target, spec);
                }
            }
        }
        self.bump_reactive_state();
        Ok(())
    }

    fn scroll_get(&self, idx: usize) -> Result<f64, String> {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .scrolls
                .get(idx)
                .map(|s| s.value() as f64)
                .ok_or_else(|| String::from("invalid ScrollState")),
            HostBackend::Headless(h) => h
                .scroll_keys
                .get(idx)
                .map(|k| h.snap.scroll(k).unwrap_or(0.0) as f64)
                .ok_or_else(|| String::from("invalid ScrollState")),
        }
    }

    fn scroll_set(&mut self, idx: usize, px: f32) -> Result<(), String> {
        match &mut self.backend {
            HostBackend::Live(live) => {
                let st = live
                    .store
                    .borrow()
                    .scrolls
                    .get(idx)
                    .cloned()
                    .ok_or("invalid ScrollState")?;
                st.scroll_to(px);
            }
            HostBackend::Headless(h) => {
                let key = h
                    .scroll_keys
                    .get(idx)
                    .cloned()
                    .ok_or("invalid ScrollState")?;
                h.snap.set_scroll(key, px);
            }
        }
        self.bump_reactive_state();
        Ok(())
    }

    fn text_get(&self, idx: usize) -> Result<String, String> {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .text_states
                .get(idx)
                .map(|t| t.text())
                .ok_or_else(|| String::from("invalid TextFieldState")),
            HostBackend::Headless(h) => h
                .text_keys
                .get(idx)
                .map(|k| String::from(h.snap.text(k).unwrap_or("")))
                .ok_or_else(|| String::from("invalid TextFieldState")),
        }
    }

    fn text_set(&mut self, idx: usize, txt: String) -> Result<(), String> {
        match &mut self.backend {
            HostBackend::Live(live) => {
                let st = live
                    .store
                    .borrow()
                    .text_states
                    .get(idx)
                    .cloned()
                    .ok_or("invalid TextFieldState")?;
                st.set_text(txt);
            }
            HostBackend::Headless(h) => {
                let key = h
                    .text_keys
                    .get(idx)
                    .cloned()
                    .ok_or("invalid TextFieldState")?;
                h.snap.set_text(key, txt);
            }
        }
        self.bump_reactive_state();
        Ok(())
    }

    fn lookup_remember(&mut self, k: &str) -> Option<Val> {
        match &mut self.backend {
            HostBackend::Live(live) => live.store.borrow().find_remember(k),
            HostBackend::Headless(h) => {
                if let Some((_, existing)) = h.remembers.iter().find(|(rk, _)| rk == k) {
                    return Some(existing.clone());
                }
                let mut stack_buf = [0u8; 96];
                let mut heap_buf = String::new();
                let cell_key_str = if let Some(s) = format_cell_slot_key_stack(k, &mut stack_buf) {
                    s
                } else {
                    write_compose_cell_key_into(k, &mut heap_buf);
                    heap_buf.as_str()
                };
                if let Some(sv) = h.snap.slot(cell_key_str).cloned() {
                    let idx = h.cells.len();
                    let cell_key = if heap_buf.is_empty() {
                        String::from(cell_key_str)
                    } else {
                        heap_buf
                    };
                    h.cells.push((cell_key, sv));
                    let handle = tag_id(TAG_STATE, idx);
                    h.remembers.push((String::from(k), handle.clone()));
                    return Some(handle);
                }
                if let Some(sv) = h.snap.slot(k) {
                    let val = state_to_val(sv);
                    h.remembers.push((String::from(k), val.clone()));
                    return Some(val);
                }
                None
            }
        }
    }

    fn store_remember(&mut self, k: String, val: Val) {
        match &mut self.backend {
            HostBackend::Live(live) => live.store.borrow_mut().put_remember(k, val),
            HostBackend::Headless(h) => {
                if let Val::Opaque(id) = val
                    && (id & TAG_MASK) == TAG_STATE
                {
                    let idx = (id & IDX_MASK) as usize;
                    let mut cell_key = String::with_capacity(7 + k.len());
                    write_compose_cell_key_into(&k, &mut cell_key);
                    let sv = h
                        .cells
                        .get(idx)
                        .map(|(_, s)| s.clone())
                        .unwrap_or(StateValue::Null);
                    if let Some(slot) = h.cells.get_mut(idx) {
                        slot.0 = cell_key.clone();
                    }
                    h.snap.set_slot(cell_key, sv);
                } else if let Some(sv) = val_to_state(&val) {
                    h.snap.set_slot(k.clone(), sv);
                }
                if let Some((_, slot)) = h.remembers.iter_mut().find(|(ek, _)| ek == &k) {
                    *slot = val;
                } else {
                    h.remembers.push((k, val));
                }
            }
        }
    }

    fn read_sensor_host(&self, sensor: Sensor) -> Result<Val, String> {
        let reading = match &self.backend {
            HostBackend::Live(live) => {
                if !live.meta.rights.allowed_sensors.contains(sensor) {
                    let mut msg = String::with_capacity(56 + sensor.key().len());
                    write_compose_sensor_grant_err_into(&mut msg, sensor.key());
                    return Err(preview_diagnostic_string(&PreviewDiagnostic::rights(msg)));
                }
                crate::tasks::sensor_reading(sensor)
            }
            HostBackend::Headless(h) => h
                .host
                .read_sensor(sensor)
                .map_err(|d| preview_diagnostic_string(&d))?,
        };
        Ok(reading.map_or(Val::Null, |v| Val::Int(v as i64)))
    }

    fn read_task_host(&self, name: &str, field: &str) -> Result<Val, String> {
        let reading = match &self.backend {
            HostBackend::Live(live) => {
                if !live.meta.rights.allow_task_queries {
                    return Err(preview_diagnostic_string(&PreviewDiagnostic::rights(
                        "task_value requires task read grant",
                    )));
                }
                crate::tasks::value(name, field).map_err(String::from)?
            }
            HostBackend::Headless(h) => h
                .host
                .read_task_value(name, field)
                .map_err(|d| preview_diagnostic_string(&d))?,
        };
        Ok(reading.map_or(Val::Null, |v| Val::Int(v as i64)))
    }

    fn now_ms_host(&self) -> i64 {
        match &self.backend {
            HostBackend::Live(_) => now_ms() as i64,
            HostBackend::Headless(h) => h.host.now_ms() as i64,
        }
    }

    fn record_headless_control(&mut self, label: String, kind: HeadlessControlKind) {
        if let HostBackend::Headless(h) = &mut self.backend {
            h.push_control(label, kind, SemanticRole::Button, 88.0, 32.0, None);
        }
    }

    fn require_compose(&self, name: &str) -> Result<(), String> {
        if self.phase == EvalPhase::Compose {
            Ok(())
        } else {
            let mut err = String::with_capacity(40 + name.len());
            write_compose_only_during_composition_into(&mut err, name);
            Err(err)
        }
    }

    fn parse_container_args(
        &self,
        args: &[Val],
    ) -> (
        Modifier,
        LinearArrangement,
        Alignment,
        Option<ScriptClosure>,
    ) {
        let a = self.arena.borrow();
        let mut modifier = Modifier::empty();
        let mut arr = LinearArrangement::Start;
        let mut align = Alignment::TOP_START;
        let mut content = None;
        for v in args {
            if let Some(m) = a.get_mod(v) {
                modifier = m;
            } else if let Some(ar) = a.get_arr(v) {
                arr = ar;
            } else if let Some(al) = a.get_align(v) {
                align = al;
            } else if let Some(c) = v.as_closure() {
                content = Some(c);
            }
        }
        (modifier, arr, align, content)
    }

    fn eval_color_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let c = match name {
            "rgb" => color_rgba(
                args.first()
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(1)
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(2)
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                1.0,
            ),
            "rgba" => color_rgba(
                args.first()
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(1)
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(2)
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(3).ok_or("Color.rgba(r,g,b,a)")?.as_f32()?,
            ),
            "hex" => {
                let first = args.first().ok_or("Color.hex(str)")?;
                if let Val::Str(s) = first {
                    parse_hex_color(s)?
                } else {
                    let mut buf = self.arena.borrow_mut().take_dep_scratch();
                    let res = parse_hex_color(val_display_str(first, &mut buf));
                    self.arena.borrow_mut().restore_dep_scratch(buf);
                    res?
                }
            }
            "hsv" => hsv_to_color(
                args.first().ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(1).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(2).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(1.0),
            ),
            "alpha" => {
                let base = self
                    .arena
                    .borrow()
                    .get_color(args.first().ok_or("Color.alpha(c,a)")?)
                    .ok_or("first arg must be Color")?;
                base.with_alpha(
                    args.get(1)
                        .ok_or("Color.alpha(c,a)")?
                        .as_f32()?
                        .clamp(0.0, 1.0),
                )
            }
            "lerp" => {
                let arena = self.arena.borrow();
                let c1 = arena
                    .get_color(args.first().ok_or("Color.lerp(a,b,t)")?)
                    .ok_or("expected Color")?;
                let c2 = arena
                    .get_color(args.get(1).ok_or("Color.lerp(a,b,t)")?)
                    .ok_or("expected Color")?;
                let t = args
                    .get(2)
                    .ok_or("Color.lerp(a,b,t)")?
                    .as_f32()?
                    .clamp(0.0, 1.0);
                Color::rgba(
                    c1.r() + (c2.r() - c1.r()) * t,
                    c1.g() + (c2.g() - c1.g()) * t,
                    c1.b() + (c2.b() - c1.b()) * t,
                    c1.a() + (c2.a() - c1.a()) * t,
                )
            }
            _ => {
                let mut err = String::with_capacity(20 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Color", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_color(c))
    }

    fn eval_brush_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let brush = match name {
            "solid" => {
                let c = self
                    .arena
                    .borrow()
                    .get_color(args.first().ok_or("Brush.solid(color)")?)
                    .ok_or("expected Color")?;
                Brush::solid(c)
            }
            "linear" => Brush::linear_gradient(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.linear(colors)")?)?,
            ),
            "linear_range" => {
                let colors = self.arena.borrow().get_color_list(
                    args.first()
                        .ok_or("Brush.linear_range(colors,x0,y0,x1,y1)")?,
                )?;
                let x0 = args.get(1).ok_or("missing x0")?.as_f32()?;
                let y0 = args.get(2).ok_or("missing y0")?.as_f32()?;
                let x1 = args.get(3).ok_or("missing x1")?.as_f32()?;
                let y1 = args.get(4).ok_or("missing y1")?.as_f32()?;
                Brush::linear_gradient_range(colors, Point::new(x0, y0), Point::new(x1, y1))
            }
            "vertical" => Brush::vertical_gradient_default(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.vertical(colors)")?)?,
            ),
            "horizontal" => Brush::horizontal_gradient_default(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.horizontal(colors)")?)?,
            ),
            "radial" => {
                let colors = self
                    .arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.radial(colors,cx,cy,r)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let r = args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(100.0);
                Brush::radial_gradient(colors, Point::new(cx, cy), r)
            }
            "sweep" => {
                let colors = self
                    .arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.sweep(colors,cx,cy)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                Brush::sweep_gradient(colors, Point::new(cx, cy))
            }
            _ => {
                let mut err = String::with_capacity(20 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Brush", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_brush(brush))
    }

    fn apply_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        mut args: Vec<Val>,
    ) -> Result<Val, String> {
        let f = |i: usize, def: f32| args.get(i).and_then(|v| v.as_f32().ok()).unwrap_or(def);
        let req_f = |i: usize| {
            args.get(i)
                .ok_or_else(|| {
                    let mut err = String::with_capacity(28 + name.len());
                    write_compose_missing_arg_into(&mut err, "Modifier", name, i);
                    err
                })?
                .as_f32()
        };
        let next = match name {
            "fill_max_size" => base.fill_max_size(),
            "fill_max_size_fraction" => base.fill_max_size_fraction(req_f(0)?),
            "fill_max_width" => base.fill_max_width(),
            "fill_max_width_fraction" => base.fill_max_width_fraction(req_f(0)?),
            "fill_max_height" => base.fill_max_height(),
            "fill_max_height_fraction" => base.fill_max_height_fraction(req_f(0)?),
            "size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.size_points(w, h)
            }
            "size_points" => base.size_points(req_f(0)?, req_f(1)?),
            "width" => base.width(req_f(0)?),
            "height" => base.height(req_f(0)?),
            "required_size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.required_size(Size::new(w, h))
            }
            "required_width" => base.required_width(req_f(0)?),
            "required_height" => base.required_height(req_f(0)?),
            "width_in" => base.width_in(req_f(0)?, req_f(1)?),
            "height_in" => base.height_in(req_f(0)?, req_f(1)?),
            "weight" => base.weight(req_f(0)?),
            "weight_fill" => {
                base.weight_with_fill(req_f(0)?, args.get(1).is_none_or(Val::is_truthy))
            }
            "padding" => match args.len() {
                1 => base.padding(req_f(0)?),
                2 => base.padding_symmetric(req_f(0)?, req_f(1)?),
                4 => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                _ => return Err(String::from("padding takes 1, 2, or 4 numbers")),
            },
            "padding_xy" | "padding_symmetric" => base.padding_symmetric(req_f(0)?, req_f(1)?),
            "padding_horizontal" => base.padding_horizontal(req_f(0)?),
            "padding_vertical" => base.padding_vertical(req_f(0)?),
            "padding_each" => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
            "offset" => base.offset(req_f(0)?, req_f(1)?),
            "background" => {
                let v = args.first().ok_or("Modifier.background(color_or_brush)")?;
                let color = self.arena.borrow().get_color(v);
                if let Some(c) = color {
                    base.background(c)
                } else if let Some(b) = self.arena.borrow().get_brush(v) {
                    base.draw_behind(move |scope| scope.draw_rect(b.clone()))
                } else {
                    return Err(String::from("background expects Color or Brush"));
                }
            }
            "background_brush" => {
                let v = args
                    .first()
                    .ok_or("Modifier.background_brush(brush, radius?)")?;
                let b = self
                    .arena
                    .borrow()
                    .get_brush(v)
                    .ok_or("expected Brush or Color")?;
                let rad = f(1, 0.0);
                base.draw_behind(move |scope| {
                    if rad > 0.0 {
                        scope.draw_round_rect(b.clone(), CornerRadii::uniform(rad));
                    } else {
                        scope.draw_rect(b.clone());
                    }
                })
            }
            "rounded_corners" => base.rounded_corners(req_f(0)?),
            "rounded_corner_shape" => base.rounded_corner_shape(RoundedCornerShape::new(
                req_f(0)?,
                req_f(1)?,
                req_f(2)?,
                req_f(3)?,
            )),
            "border" => {
                let w = req_f(0)?;
                let v = args
                    .get(1)
                    .ok_or("Modifier.border(width, color_or_brush, radius?)")?;
                let b = self
                    .arena
                    .borrow()
                    .get_brush(v)
                    .ok_or("border expects Color or Brush")?;
                let rad = f(2, 0.0);
                base.border(w, b, RoundedCornerShape::uniform(rad))
            }
            "clip_to_bounds" => base.clip_to_bounds(),
            "z_index" => base.z_index(req_f(0)?),
            "shadow" => base.shadow(req_f(0)?),
            "alpha" => base.graphics_layer_value(GraphicsLayer {
                alpha: req_f(0)?.clamp(0.0, 1.0),
                ..GraphicsLayer::default()
            }),
            "scale" => base.scale(req_f(0)?),
            "scale_xy" => base.scale_xy(req_f(0)?, req_f(1)?),
            "rotate" => base.rotate(req_f(0)?),
            "graphics_layer" => base.graphics_layer_value(GraphicsLayer {
                scale_x: f(0, 1.0),
                scale_y: f(1, 1.0),
                rotation_z: f(2, 0.0),
                translation_x: f(3, 0.0),
                translation_y: f(4, 0.0),
                alpha: f(5, 1.0).clamp(0.0, 1.0),
                shadow_elevation: f(6, 0.0),
                ..GraphicsLayer::default()
            }),
            "clickable" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable expects closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("click");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.clickable(move |_| cb(Vec::new()))
                }
            }
            "clickable_xy" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable_xy expects |x, y| closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("click_xy");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.clickable(move |pt| {
                        cb(vec![Val::Float(pt.x as f64), Val::Float(pt.y as f64)])
                    })
                }
            }
            "clickable_on_press" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable_on_press expects closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("press");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    let cb_click = args
                        .get(1)
                        .and_then(Val::as_closure)
                        .map(|c| self.make_event_callback(c));
                    base.clickable_on_press(
                        move |_| cb(Vec::new()),
                        move |_| {
                            if let Some(ref f) = cb_click {
                                f(Vec::new());
                            }
                        },
                    )
                }
            }
            "vertical_scroll" => {
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("vertical_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let idx = (id & IDX_MASK) as usize;
                match &self.backend {
                    HostBackend::Live(live) => {
                        let st = live
                            .store
                            .borrow()
                            .scrolls
                            .get(idx)
                            .cloned()
                            .ok_or("invalid ScrollState")?;
                        base.vertical_scroll(st, false)
                    }
                    HostBackend::Headless(h) => {
                        if idx >= h.scroll_keys.len() {
                            return Err(String::from("invalid ScrollState"));
                        }
                        base
                    }
                }
            }
            "horizontal_scroll" => {
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("horizontal_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let idx = (id & IDX_MASK) as usize;
                match &self.backend {
                    HostBackend::Live(live) => {
                        let st = live
                            .store
                            .borrow()
                            .scrolls
                            .get(idx)
                            .cloned()
                            .ok_or("invalid ScrollState")?;
                        base.horizontal_scroll(st, false)
                    }
                    HostBackend::Headless(h) => {
                        if idx >= h.scroll_keys.len() {
                            return Err(String::from("invalid ScrollState"));
                        }
                        base
                    }
                }
            }
            "draw_behind" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("draw_behind expects |c| closure")?;
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.draws.push((Size::new(320.0, 140.0), cl));
                    base
                } else {
                    let cb = self.make_draw_callback(cl);
                    base.draw_behind(move |scope| cb(scope))
                }
            }
            "draw_with_content" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("draw_with_content expects |c| closure")?;
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.draws.push((Size::new(320.0, 140.0), cl));
                    base
                } else {
                    let cb = self.make_draw_callback(cl);
                    base.draw_with_content(move |scope| cb(scope))
                }
            }
            "window" => {
                let w = req_f(1)?;
                let h = req_f(2)?;
                let decorated = args.get(3).is_none_or(Val::is_truthy);
                let title =
                    take_arg_display(&mut args, 0).unwrap_or_else(|| String::from("Window"));
                let cfg = if decorated {
                    WindowConfig::new(title, w, h)
                } else {
                    WindowConfig::borderless(title, w, h)
                };
                base.window(cfg)
            }
            "window_drag_area" => base.window_drag_area(|| {}, || {}),
            "window_resize_area" => {
                let parsed_dir = match args.first() {
                    Some(Val::Str(s)) => parse_compose_resize_dir(s),
                    Some(other) => {
                        let mut buf = self.arena.borrow_mut().take_dep_scratch();
                        let d = parse_compose_resize_dir(val_display_str(other, &mut buf));
                        self.arena.borrow_mut().restore_dep_scratch(buf);
                        d
                    }
                    None => parse_compose_resize_dir(""),
                };
                let dir = match parsed_dir {
                    ComposeResizeDir::North => WindowResizeDirection::North,
                    ComposeResizeDir::South => WindowResizeDirection::South,
                    ComposeResizeDir::East => WindowResizeDirection::East,
                    ComposeResizeDir::West => WindowResizeDirection::West,
                    ComposeResizeDir::NorthEast => WindowResizeDirection::NorthEast,
                    ComposeResizeDir::NorthWest => WindowResizeDirection::NorthWest,
                    ComposeResizeDir::SouthWest => WindowResizeDirection::SouthWest,
                    ComposeResizeDir::SouthEast => WindowResizeDirection::SouthEast,
                };
                base.window_resize_area(dir)
            }
            "on_hover" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("on_hover expects |hovered| closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("hover");
                    self.record_headless_control(
                        lbl,
                        HeadlessControlKind::Toggle { cl, next: true },
                    );
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.pointer_input((), move |scope| {
                        let cb = Rc::clone(&cb);
                        async move {
                            scope
                                .await_pointer_event_scope(|await_scope| async move {
                                    loop {
                                        match await_scope.await_pointer_event().await.kind {
                                            PointerEventKind::Enter => cb(vec![Val::Bool(true)]),
                                            PointerEventKind::Exit => cb(vec![Val::Bool(false)]),
                                            _ => {}
                                        }
                                    }
                                })
                                .await;
                        }
                    })
                }
            }
            "on_scroll" => {
                let _cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("on_scroll expects |dx, dy| closure")?;
                if self.is_headless() {
                    base
                } else {
                    let cb = self.make_event_callback(_cl);
                    base.pointer_input((), move |scope| {
                        let cb = Rc::clone(&cb);
                        async move {
                            scope
                                .await_pointer_event_scope(|await_scope| async move {
                                    loop {
                                        let ev = await_scope.await_pointer_event().await;
                                        if ev.kind == PointerEventKind::Scroll {
                                            cb(vec![
                                                Val::Float(ev.scroll_delta.x as f64),
                                                Val::Float(ev.scroll_delta.y as f64),
                                            ]);
                                        }
                                    }
                                })
                                .await;
                        }
                    })
                }
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Modifier", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_mod(next))
    }

    fn eval_draw_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        if self.phase != EvalPhase::Draw {
            return Err(String::from(
                "Canvas draw handle is only valid inside Canvas/draw_behind",
            ));
        }
        let req_f = |i: usize| {
            args.get(i)
                .ok_or_else(|| {
                    let mut err = String::with_capacity(28 + name.len());
                    write_compose_missing_arg_into(&mut err, "canvas", name, i);
                    err
                })?
                .as_f32()
        };
        let req_b = |i: usize| -> Result<Brush, String> {
            let v = args.get(i).ok_or_else(|| {
                let mut err = String::with_capacity(32 + name.len());
                write_compose_missing_brush_arg_into(&mut err, name);
                err
            })?;
            self.arena
                .borrow()
                .get_brush(v)
                .ok_or_else(|| String::from("expected Color or Brush"))
        };
        match name {
            "width" => return Ok(Val::Float(self.arena.borrow().draw_size.width as f64)),
            "height" => return Ok(Val::Float(self.arena.borrow().draw_size.height as f64)),
            "draw_content" => self.arena.borrow_mut().draw_ops.push(ScriptDrawOp::Content),
            "rect" => {
                let op = ScriptDrawOp::Rect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_b(4)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "round_rect" => {
                let op = ScriptDrawOp::RoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_rect" => {
                let op = ScriptDrawOp::StrokeRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_round_rect" => {
                let op = ScriptDrawOp::StrokeRoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_f(5)?,
                    req_b(6)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "circle" => {
                let op =
                    ScriptDrawOp::Circle(Point::new(req_f(0)?, req_f(1)?), req_f(2)?, req_b(3)?);
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_circle" => {
                let op = ScriptDrawOp::StrokeCircle(
                    Point::new(req_f(0)?, req_f(1)?),
                    req_f(2)?,
                    req_f(3)?,
                    req_b(4)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "line" => {
                let op = ScriptDrawOp::Line(
                    Point::new(req_f(0)?, req_f(1)?),
                    Point::new(req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "canvas", name);
                return Err(err);
            }
        }
        Ok(Val::Null)
    }

    fn key_and_rest_scratch<'a>(
        &self,
        kind: &str,
        args: &'a [Val],
        min_without_key: usize,
    ) -> (String, &'a [Val]) {
        if args.len() > min_without_key && matches!(args.first(), Some(Val::Str(_) | Val::Int(_))) {
            let k = match &args[0] {
                Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                Val::Int(i) => self.arena.borrow_mut().take_scoped_i64_key_scratch(*i),
                other => self
                    .arena
                    .borrow_mut()
                    .take_scoped_key_scratch(&other.to_display()),
            };
            (k, &args[1..])
        } else {
            (self.arena.borrow_mut().take_auto_key_scratch(kind), args)
        }
    }
}

impl HostedEffectProvider for ComposeHost<'_> {
    fn deny_unhandled(&self, name: &str) -> String {
        let rights = match &self.backend {
            HostBackend::Live(live) => &live.meta.rights,
            HostBackend::Headless(h) => h.host.rights(),
        };
        format_hosted_denial(name, rights)
    }

    fn resolve_global(&mut self, name: &str) -> Option<Val> {
        match name {
            "Modifier" => Some(Val::Opaque(NS_MODIFIER)),
            "Color" => Some(Val::Opaque(NS_COLOR)),
            "Brush" => Some(Val::Opaque(NS_BRUSH)),
            "Arrangement" => Some(Val::Opaque(NS_ARRANGEMENT)),
            "Alignment" => Some(Val::Opaque(NS_ALIGNMENT)),
            _ => None,
        }
    }

    fn read_field(&mut self, recv: Val, name: &str) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| {
            let mut err = String::with_capacity(28 + name.len());
            write_compose_cannot_read_field_into(&mut err, name);
            err
        })?;
        match id {
            NS_MODIFIER if name == "empty" => {
                Ok(self.arena.borrow_mut().push_mod(Modifier::empty()))
            }
            NS_COLOR => {
                let c = match name {
                    "white" => Color::from_rgb_u8(255, 255, 255),
                    "black" => Color::from_rgb_u8(0, 0, 0),
                    "transparent" => color_rgba(0, 0, 0, 0.0),
                    "red" => Color::from_rgb_u8(239, 68, 68),
                    "green" => Color::from_rgb_u8(34, 197, 94),
                    "blue" => Color::from_rgb_u8(59, 130, 246),
                    "cyan" => Color::from_rgb_u8(56, 189, 248),
                    "amber" => Color::from_rgb_u8(251, 191, 36),
                    "violet" => Color::from_rgb_u8(167, 139, 250),
                    "rose" => Color::from_rgb_u8(251, 113, 133),
                    "emerald" => Color::from_rgb_u8(52, 211, 153),
                    "slate" => Color::from_rgb_u8(148, 163, 184),
                    "label" => palette().label,
                    "secondary" => palette().label_secondary,
                    "card" => palette().group,
                    "line" => palette().separator,
                    "control" => palette().control,
                    "accent" => palette().accent,
                    _ => {
                        let mut err = String::with_capacity(20 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Color", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_color(c))
            }
            NS_ARRANGEMENT => {
                let arr = match name {
                    "start" | "top" => LinearArrangement::Start,
                    "end" | "bottom" => LinearArrangement::End,
                    "center" => LinearArrangement::Center,
                    "space_between" => LinearArrangement::SpaceBetween,
                    "space_around" => LinearArrangement::SpaceAround,
                    "space_evenly" => LinearArrangement::SpaceEvenly,
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Arrangement", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_arr(arr))
            }
            NS_ALIGNMENT => {
                let al = match name {
                    "top_start" => Alignment::TOP_START,
                    "top_center" => Alignment::TOP_CENTER,
                    "top_end" => Alignment::TOP_END,
                    "center_start" => Alignment::CENTER_START,
                    "center" => Alignment::CENTER,
                    "center_end" => Alignment::CENTER_END,
                    "bottom_start" => Alignment::BOTTOM_START,
                    "bottom_center" => Alignment::BOTTOM_CENTER,
                    "bottom_end" => Alignment::BOTTOM_END,
                    "start" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_horizontally" => Alignment::new(
                        HorizontalAlignment::CenterHorizontally,
                        VerticalAlignment::Top,
                    ),
                    "end" => Alignment::new(HorizontalAlignment::End, VerticalAlignment::Top),
                    "top" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_vertically" => Alignment::new(
                        HorizontalAlignment::Start,
                        VerticalAlignment::CenterVertically,
                    ),
                    "bottom" => {
                        Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Bottom)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Alignment", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_align(al))
            }
            x if (x & TAG_MASK) == TAG_STATE && name == "value" => {
                Ok(self.state_get((x & IDX_MASK) as usize))
            }
            x if (x & TAG_MASK) == TAG_ANIM && name == "value" => {
                Ok(Val::Float(self.anim_value((x & IDX_MASK) as usize)))
            }
            x if (x & TAG_MASK) == TAG_DRAW && name == "width" => {
                Ok(Val::Float(self.arena.borrow().draw_size.width as f64))
            }
            x if (x & TAG_MASK) == TAG_DRAW && name == "height" => {
                Ok(Val::Float(self.arena.borrow().draw_size.height as f64))
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_field_into(&mut err, name);
                Err(err)
            }
        }
    }

    fn call_method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| {
            let mut err = String::with_capacity(28 + name.len());
            write_compose_cannot_call_method_into(&mut err, name);
            err
        })?;
        match id {
            NS_MODIFIER => self.apply_modifier(Modifier::empty(), name, args),
            NS_COLOR => self.eval_color_method(name, args),
            NS_BRUSH => self.eval_brush_method(name, args),
            NS_ARRANGEMENT if name == "spaced_by" => {
                let dp = args.first().ok_or("Arrangement.spaced_by(dp)")?.as_f32()?;
                Ok(self
                    .arena
                    .borrow_mut()
                    .push_arr(LinearArrangement::SpacedBy(dp)))
            }
            x if (x & TAG_MASK) == TAG_MODIFIER => {
                let base = self
                    .arena
                    .borrow()
                    .get_mod(&recv)
                    .ok_or("invalid Modifier")?;
                self.apply_modifier(base, name, args)
            }
            x if (x & TAG_MASK) == TAG_COLOR && name == "alpha" => {
                let c = self
                    .arena
                    .borrow()
                    .get_color(&recv)
                    .ok_or("invalid Color")?;
                let a = args
                    .first()
                    .ok_or("color.alpha(a)")?
                    .as_f32()?
                    .clamp(0.0, 1.0);
                Ok(self.arena.borrow_mut().push_color(c.with_alpha(a)))
            }
            x if (x & TAG_MASK) == TAG_STATE => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "get" => Ok(self.state_get(idx)),
                    "set" => {
                        let v = args.into_iter().next().unwrap_or(Val::Null);
                        self.state_set(idx, v);
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(20 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "State", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_ANIM => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "value" => Ok(Val::Float(self.anim_value(idx))),
                    "target" => Ok(Val::Float(self.anim_target(idx))),
                    "is_running" => Ok(Val::Bool(self.anim_running(idx))),
                    "snap_to" => {
                        let v = args.first().ok_or("animatable.snap_to(v)")?.as_f32()?;
                        self.anim_snap(idx, v);
                        Ok(Val::Null)
                    }
                    "animate_to" => {
                        let target = args
                            .first()
                            .ok_or("animatable.animate_to(target, spec?)")?
                            .as_f32()?;
                        let spec = args
                            .get(1)
                            .and_then(|v| self.arena.borrow().get_spec(v))
                            .unwrap_or_default();
                        self.anim_to(idx, target, spec)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "Animatable", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_SCROLL => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "value" => self.scroll_get(idx).map(Val::Float),
                    "scroll_to" => {
                        let px = args.first().ok_or("scroll.scroll_to(px)")?.as_f32()?;
                        self.scroll_set(idx, px)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "ScrollState", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_TEXT_STATE => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "text" => self.text_get(idx).map(Val::Str),
                    "set" => {
                        let txt = args
                            .into_iter()
                            .next()
                            .map(take_val_display)
                            .unwrap_or_default();
                        self.text_set(idx, txt)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(28 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "TextFieldState", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_DRAW => self.eval_draw_method(name, args),
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_method_into(&mut err, name);
                Err(err)
            }
        }
    }

    fn call_effect(&mut self, name: &str, args: &mut Vec<Val>) -> EffectDispatch {
        match self.eval_effect(name, args) {
            Some(res) => EffectDispatch::Handled(res),
            None => EffectDispatch::NotAnEffect,
        }
    }
}

impl ComposeHost<'_> {
    fn eval_effect(&mut self, name: &str, args: &mut Vec<Val>) -> Option<Result<Val, String>> {
        let res = match name {
            "Modifier" => Ok(self.arena.borrow_mut().push_mod(Modifier::empty())),
            "TextStyle" => {
                let size = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(14.0);
                let color = args
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_color(v))
                    .unwrap_or(palette().label);
                let weight = args
                    .get(2)
                    .and_then(|v| v.as_i64().ok())
                    .map(|w| FontWeight::new(w.clamp(1, 1000) as u16));
                let style = TextStyle {
                    span_style: SpanStyle {
                        color: Some(color),
                        font_size: TextUnit::Sp(size),
                        font_weight: weight,
                        ..SpanStyle::default()
                    },
                    ..TextStyle::default()
                };
                Ok(self.arena.borrow_mut().push_style(style))
            }
            "frame_time_secs" => Ok(Val::Float(self.frame_time_s() as f64)),
            "now_ms" => Ok(Val::Int(self.now_ms_host())),
            "now_us" => Ok(Val::Int(self.now_ms_host().saturating_mul(1000))),
            "state_get" => match args.first() {
                Some(k) => {
                    let key = k.as_str_cow();
                    let default = args.get(1).cloned().unwrap_or(Val::Null);
                    Ok(self.read_shared_slot(&key, default))
                }
                None => Err(String::from("state_get(key[, default])")),
            },
            "state_set" => match (args.first(), args.get(1)) {
                (Some(k), Some(v)) => {
                    let key = String::from(k.as_str_cow().as_ref());
                    let val = v.clone();
                    self.write_shared_slot(&key, val);
                    Ok(Val::Null)
                }
                _ => Err(String::from("state_set(key, value)")),
            },
            "task_value" => match (args.first(), args.get(1)) {
                (Some(n_val), Some(f_val)) => {
                    let mut n_buf = String::new();
                    let mut f_buf = String::new();
                    let n = val_display_str(n_val, &mut n_buf);
                    let f = val_display_str(f_val, &mut f_buf);
                    self.read_task_host(n, f)
                }
                (None, _) => Err(String::from("task_value(name, field)")),
                (_, None) => Err(String::from("expected peak or latest")),
            },
            "sensor_value" => match args.first() {
                Some(k_val) => {
                    let mut k_buf = self.arena.borrow_mut().take_dep_scratch();
                    let k = val_display_str(k_val, &mut k_buf);
                    let res = match parse_sensor_key(k) {
                        Some(sensor) => self.read_sensor_host(sensor),
                        None => {
                            let mut err = String::with_capacity(20 + k.len());
                            write_compose_unknown_sensor_into(&mut err, k);
                            Err(err)
                        }
                    };
                    self.arena.borrow_mut().restore_dep_scratch(k_buf);
                    res
                }
                None => Err(String::from("sensor_value(key)")),
            },
            "temp_cpu" => self.read_sensor_host(Sensor::Cpu),
            "temp_gpu" => self.read_sensor_host(Sensor::Gpu),
            "fan_cpu" => self.read_sensor_host(Sensor::CpuFan),
            "fan_gpu" => self.read_sensor_host(Sensor::GpuFan),
            "cpu_mhz" => self.read_sensor_host(Sensor::Clock),
            "invoke_action" => {
                let id_res = args
                    .first()
                    .ok_or("invoke_action(action_id)")
                    .and_then(|v| {
                        v.as_i64()
                            .map_err(|_| "invoke_action expects integer ActionId")
                    });
                match id_res {
                    Ok(raw) if raw > 0 => {
                        let id = ActionId(raw as u64);
                        let arg = args.get(1).map(Val::to_display);
                        match &mut self.backend {
                            HostBackend::Headless(h) => {
                                let caller = ActionCaller::GeneratedApp(
                                    h.host.caller_instance().unwrap_or(InstanceId(0)),
                                );
                                h.host
                                    .invoke_action_with_arg(id, caller, arg.as_deref())
                                    .map(|_| Val::Bool(true))
                                    .map_err(|d| preview_diagnostic_string(&d))
                            }
                            HostBackend::Live(live) => {
                                if !live.meta.rights.allowed_actions.contains(&id) {
                                    let mut msg = String::with_capacity(64);
                                    write_compose_action_grant_err_into(&mut msg, id.0);
                                    Err(preview_diagnostic_string(&PreviewDiagnostic::rights(msg)))
                                } else {
                                    let inst = InstanceId(live.meta.sync_instance.unwrap_or(0));
                                    invoke_action_by_id(
                                        id,
                                        ActionCaller::GeneratedApp(inst),
                                        arg.as_deref(),
                                    )
                                    .map(|_| Val::Bool(true))
                                }
                            }
                        }
                    }
                    Ok(_) => Err(String::from("invoke_action expects positive ActionId")),
                    Err(e) => Err(String::from(e)),
                }
            }
            "query_set" => {
                let key = take_arg_display(args, 0).unwrap_or_default();
                let val = args
                    .get(1)
                    .and_then(val_to_state)
                    .unwrap_or(StateValue::Null);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.snap.set_query(key, val);
                }
                Ok(Val::Null)
            }
            "timer_after" => {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(16)
                    .clamp(1, 60_000) as u64;
                self.schedule_timer_ms(ms).map(|_| Val::Bool(true))
            }
            "timer_every" => match (args.first(), args.get(1)) {
                (Some(ms_v), Some(handler_v)) => {
                    let ms = ms_v.as_i64().unwrap_or(250).clamp(1, 3_600_000) as u64;
                    let handler = handler_v.as_str_cow();
                    let arg = args.get(2).map(Val::to_display);
                    match &mut self.backend {
                        HostBackend::Headless(h) => h
                            .host
                            .schedule_periodic_action(ms, &handler, arg.as_deref())
                            .map(|id| Val::Int(id as i64))
                            .map_err(|d| preview_diagnostic_string(&d)),
                        HostBackend::Live(live) => {
                            if !live.meta.rights.allow_timers {
                                Err(preview_diagnostic_string(&PreviewDiagnostic::rights(
                                    "timer permission not granted",
                                )))
                            } else if let Some(inst) = live.meta.sync_instance {
                                let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                                mgr.registry
                                    .schedule_instance_timer(
                                        InstanceId(inst),
                                        ms,
                                        &handler,
                                        arg.as_deref(),
                                        now_ms(),
                                    )
                                    .map(|id| {
                                        HAS_PERIODIC_TIMERS.store(true, Ordering::Release);
                                        Val::Int(id as i64)
                                    })
                                    .map_err(|d| preview_diagnostic_string(&d))
                            } else {
                                Ok(Val::Bool(true))
                            }
                        }
                    }
                }
                _ => Err(String::from("timer_every(interval_ms, handler[, arg])")),
            },
            "spring" => {
                let damping_ratio = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.75);
                let stiffness = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(400.0);
                Ok(self.arena.borrow_mut().push_spec(AnimSpec::Spring {
                    damping_ratio,
                    stiffness,
                }))
            }
            "tween" => {
                let duration_ms = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(300.0);
                let easing = args
                    .get(1)
                    .map(|v| match v {
                        Val::Str(s) => parse_compose_easing(s),
                        other => parse_compose_easing(&other.to_display()),
                    })
                    .unwrap_or(EasingKind::FastOutSlowIn);
                Ok(self.arena.borrow_mut().push_spec(AnimSpec::Tween {
                    duration_s: (duration_ms / 1000.0).max(0.0),
                    easing,
                }))
            }
            "mutable_state" => {
                let init = args
                    .first_mut()
                    .map(|v| core::mem::replace(v, Val::Null))
                    .unwrap_or(Val::Null);
                let handle = match &mut self.backend {
                    HostBackend::Live(live) => {
                        let mut st = live.store.borrow_mut();
                        let idx = st.states.len();
                        st.states.push(init);
                        tag_id(TAG_STATE, idx)
                    }
                    HostBackend::Headless(h) => {
                        let idx = h.cells.len();
                        h.cells.push((
                            String::new(),
                            val_to_state(&init).unwrap_or(StateValue::Null),
                        ));
                        tag_id(TAG_STATE, idx)
                    }
                };
                Ok(handle)
            }
            "animatable" => {
                let init = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let handle = match &mut self.backend {
                    HostBackend::Live(live) => {
                        let mut st = live.store.borrow_mut();
                        let idx = st.anims.len();
                        st.anims.push(AnimTrack::new(init));
                        tag_id(TAG_ANIM, idx)
                    }
                    HostBackend::Headless(h) => {
                        let idx = h.anims.len();
                        h.anims.push(AnimTrack::new(init));
                        tag_id(TAG_ANIM, idx)
                    }
                };
                Ok(handle)
            }
            "remember" => {
                let (k_buf, rest) = self.key_and_rest_scratch("rem", args, 1);
                if let Some(existing) = self.lookup_remember(&k_buf) {
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    Ok(existing)
                } else {
                    let k_owned = String::from(k_buf.as_str());
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    if let Some(cl) = rest.first().and_then(Val::as_closure) {
                        let res = if self.is_headless() {
                            self.run_headless_closure(&cl, Vec::new())
                        } else {
                            let mut child = self.live_child();
                            invoke_closure_hosted(
                                &cl,
                                Vec::new(),
                                Rc::clone(&self.budget),
                                &mut child,
                            )
                        };
                        res.inspect(|val| {
                            self.store_remember(k_owned, val.clone());
                        })
                    } else {
                        let val = rest.first().cloned().unwrap_or(Val::Null);
                        self.store_remember(k_owned, val.clone());
                        Ok(val)
                    }
                }
            }
            "derived_state" => {
                let (k_buf, rest) = self.key_and_rest_scratch("drv", args, 1);
                self.arena.borrow_mut().restore_key_scratch(k_buf);
                if let Some(cl) = rest.first().and_then(Val::as_closure) {
                    if self.is_headless() {
                        self.run_headless_closure(&cl, Vec::new())
                    } else {
                        let mut child = self.live_child();
                        invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
                    }
                } else {
                    Ok(rest.first().cloned().unwrap_or(Val::Null))
                }
            }
            "launched_effect" => {
                let mut dep_buf = self.arena.borrow_mut().take_dep_scratch();
                let (slot_k, dep_val_ref, cl_opt) = if args.len() >= 3 {
                    let k = match &args[0] {
                        Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                        Val::Int(i) => self.arena.borrow_mut().take_scoped_i64_key_scratch(*i),
                        other => self
                            .arena
                            .borrow_mut()
                            .take_scoped_key_scratch(&other.to_display()),
                    };
                    (
                        k,
                        val_display_str(&args[1], &mut dep_buf),
                        args[2].as_closure(),
                    )
                } else if args.len() == 2 {
                    (
                        self.arena.borrow_mut().take_auto_key_scratch("eff"),
                        val_display_str(&args[0], &mut dep_buf),
                        args[1].as_closure(),
                    )
                } else {
                    self.arena.borrow_mut().restore_dep_scratch(dep_buf);
                    return Some(Err(String::from("launched_effect(key, || { ... })")));
                };
                let changed = match &mut self.backend {
                    HostBackend::Live(live) => {
                        let mut st = live.store.borrow_mut();
                        let found = {
                            let effects = &st.effects;
                            st.effect_index.lookup(&slot_k, |i| effects[i].0.as_str())
                        };
                        if let Some(pos) = found {
                            let prev = &mut st.effects[pos].1;
                            if prev.as_str() != dep_val_ref {
                                prev.clear();
                                prev.push_str(dep_val_ref);
                                true
                            } else {
                                false
                            }
                        } else {
                            let idx = st.effects.len();
                            st.effects
                                .push((String::from(slot_k.as_str()), String::from(dep_val_ref)));
                            let st_ref = &mut *st;
                            let effects = &st_ref.effects;
                            st_ref
                                .effect_index
                                .insert_index(idx, |i| effects[i].0.as_str());
                            true
                        }
                    }
                    HostBackend::Headless(h) => {
                        let differs = h.snap.effect(&slot_k) != Some(dep_val_ref);
                        if differs {
                            h.snap.set_effect(
                                String::from(slot_k.as_str()),
                                String::from(dep_val_ref),
                            );
                        }
                        differs
                    }
                };
                self.arena.borrow_mut().restore_key_scratch(slot_k);
                self.arena.borrow_mut().restore_dep_scratch(dep_buf);
                if changed && let Some(cl) = cl_opt {
                    if self.is_headless() {
                        self.run_headless_closure(&cl, Vec::new())
                    } else {
                        let mut child = self.live_child();
                        invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
                    }
                } else {
                    Ok(Val::Null)
                }
            }
            "remember_scroll_state" => {
                let k_buf = match args.first() {
                    Some(Val::Str(s)) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                    Some(v) => self
                        .arena
                        .borrow_mut()
                        .take_scoped_key_scratch(&v.to_display()),
                    None => self.arena.borrow_mut().take_auto_key_scratch("scr"),
                };
                if let Some(existing) = self.lookup_remember(&k_buf) {
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    Ok(existing)
                } else {
                    let k = String::from(k_buf.as_str());
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    let handle = match &mut self.backend {
                        HostBackend::Live(live) => {
                            let s = ScrollState::new(0.0);
                            let mut st = live.store.borrow_mut();
                            let idx = st.scrolls.len();
                            st.scrolls.push(s);
                            let h = tag_id(TAG_SCROLL, idx);
                            st.put_remember(k, h.clone());
                            h
                        }
                        HostBackend::Headless(h) => {
                            if h.snap.scroll(&k).is_none() {
                                h.snap.set_scroll(k.clone(), 0.0);
                            }
                            let idx = h.scroll_keys.len();
                            h.scroll_keys.push(k.clone());
                            let handle = tag_id(TAG_SCROLL, idx);
                            h.remembers.push((k, handle.clone()));
                            handle
                        }
                    };
                    Ok(handle)
                }
            }
            "remember_text_state" => {
                let has_explicit_key = args.len() >= 2;
                let k_buf = if has_explicit_key {
                    match &args[0] {
                        Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                        other => self
                            .arena
                            .borrow_mut()
                            .take_scoped_key_scratch(&other.to_display()),
                    }
                } else {
                    self.arena.borrow_mut().take_auto_key_scratch("txt")
                };
                if let Some(existing) = self.lookup_remember(&k_buf) {
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    Ok(existing)
                } else {
                    let k = String::from(k_buf.as_str());
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    let initial =
                        take_arg_display(args, usize::from(has_explicit_key)).unwrap_or_default();
                    let handle = match &mut self.backend {
                        HostBackend::Live(live) => {
                            let ts = TextFieldState::new(initial);
                            let mut st = live.store.borrow_mut();
                            let idx = st.text_states.len();
                            st.text_states.push(ts);
                            let h = tag_id(TAG_TEXT_STATE, idx);
                            st.put_remember(k, h.clone());
                            h
                        }
                        HostBackend::Headless(h) => {
                            if h.snap.text(&k).is_none() {
                                h.snap.set_text(k.clone(), initial);
                            }
                            let idx = h.text_keys.len();
                            h.text_keys.push(k.clone());
                            let handle = tag_id(TAG_TEXT_STATE, idx);
                            h.remembers.push((k, handle.clone()));
                            handle
                        }
                    };
                    Ok(handle)
                }
            }
            "animate_float" => {
                let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
                    (
                        self.arena.borrow_mut().take_scoped_key_scratch(s),
                        &args[1..],
                    )
                } else {
                    (
                        self.arena.borrow_mut().take_auto_key_scratch("af"),
                        args.as_slice(),
                    )
                };
                let target = match rest
                    .first()
                    .ok_or_else(|| String::from("animate_float(target, spec?)"))
                    .and_then(Val::as_f32)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.arena.borrow_mut().restore_key_scratch(k_buf);
                        return Some(Err(e));
                    }
                };
                let spec = rest
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_spec(v))
                    .unwrap_or_default();
                let (val_out, started_anim) = match &mut self.backend {
                    HostBackend::Live(live) => {
                        let mut st = live.store.borrow_mut();
                        let handle = if let Some(existing) = st.find_remember(&k_buf) {
                            existing
                        } else {
                            let idx = st.anims.len();
                            st.anims.push(AnimTrack::new(target));
                            let h = tag_id(TAG_ANIM, idx);
                            st.put_remember(String::from(k_buf.as_str()), h.clone());
                            h
                        };
                        let idx = (handle.as_opaque().unwrap_or(0) & IDX_MASK) as usize;
                        let a = &mut st.anims[idx];
                        a.animate_to(target, spec);
                        (a.value, a.running)
                    }
                    HostBackend::Headless(h) => {
                        let idx = if let Some((_, existing)) =
                            h.remembers.iter().find(|(rk, _)| rk == &k_buf)
                        {
                            (existing.as_opaque().unwrap_or(0) & IDX_MASK) as usize
                        } else {
                            let idx = h.anims.len();
                            h.anims.push(AnimTrack::new(target));
                            h.remembers
                                .push((String::from(k_buf.as_str()), tag_id(TAG_ANIM, idx)));
                            idx
                        };
                        let a = &mut h.anims[idx];
                        a.animate_to(target, spec);
                        (a.value, a.running)
                    }
                };
                self.arena.borrow_mut().restore_key_scratch(k_buf);
                if started_anim {
                    if let Err(e) = self.schedule_timer_ms(16) {
                        return Some(Err(e));
                    }
                    if !self.is_headless() {
                        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                    }
                }
                Ok(Val::Float(val_out as f64))
            }
            "animate_color" => {
                let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
                    (
                        self.arena.borrow_mut().take_scoped_key_scratch(s),
                        &args[1..],
                    )
                } else {
                    (
                        self.arena.borrow_mut().take_auto_key_scratch("ac"),
                        args.as_slice(),
                    )
                };
                let Some(target) = rest.first().and_then(|v| self.arena.borrow().get_color(v))
                else {
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    return Some(Err(String::from("animate_color(color, spec?)")));
                };
                let spec = rest
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_spec(v))
                    .unwrap_or(AnimSpec::Tween {
                        duration_s: 0.28,
                        easing: EasingKind::FastOutSlowIn,
                    });
                let tg = [target.r(), target.g(), target.b(), target.a()];
                let mut started_anim = false;
                let cur = match &mut self.backend {
                    HostBackend::Live(live) => {
                        let mut st = live.store.borrow_mut();
                        let pos = {
                            let color_anims = &st.color_anims;
                            st.color_anim_index
                                .lookup(&k_buf, |i| color_anims[i].0.as_str())
                        };
                        let entry = if let Some(pos) = pos {
                            &mut st.color_anims[pos].1
                        } else {
                            let idx = st.color_anims.len();
                            st.color_anims.push((
                                String::from(k_buf.as_str()),
                                [
                                    AnimTrack::new(tg[0]),
                                    AnimTrack::new(tg[1]),
                                    AnimTrack::new(tg[2]),
                                    AnimTrack::new(tg[3]),
                                ],
                            ));
                            let st_ref = &mut *st;
                            let color_anims = &st_ref.color_anims;
                            st_ref
                                .color_anim_index
                                .insert_index(idx, |i| color_anims[i].0.as_str());
                            &mut st_ref.color_anims[idx].1
                        };
                        for i in 0..4 {
                            entry[i].animate_to(tg[i], spec);
                            started_anim |= entry[i].running;
                        }
                        Color::rgba(
                            entry[0].value.clamp(0.0, 1.0),
                            entry[1].value.clamp(0.0, 1.0),
                            entry[2].value.clamp(0.0, 1.0),
                            entry[3].value.clamp(0.0, 1.0),
                        )
                    }
                    HostBackend::Headless(h) => {
                        let entry = if let Some(pos) =
                            h.color_anims.iter().position(|(ek, _)| ek == &k_buf)
                        {
                            &mut h.color_anims[pos].1
                        } else {
                            h.color_anims.push((
                                String::from(k_buf.as_str()),
                                [
                                    AnimTrack::new(tg[0]),
                                    AnimTrack::new(tg[1]),
                                    AnimTrack::new(tg[2]),
                                    AnimTrack::new(tg[3]),
                                ],
                            ));
                            &mut h.color_anims.last_mut().unwrap().1
                        };
                        for i in 0..4 {
                            entry[i].animate_to(tg[i], spec);
                            started_anim |= entry[i].running;
                        }
                        Color::rgba(
                            entry[0].value.clamp(0.0, 1.0),
                            entry[1].value.clamp(0.0, 1.0),
                            entry[2].value.clamp(0.0, 1.0),
                            entry[3].value.clamp(0.0, 1.0),
                        )
                    }
                };
                self.arena.borrow_mut().restore_key_scratch(k_buf);
                if started_anim {
                    if let Err(e) = self.schedule_timer_ms(16) {
                        return Some(Err(e));
                    }
                    if !self.is_headless() {
                        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                    }
                }
                Ok(self.arena.borrow_mut().push_color(cur))
            }
            "key" => {
                if let Err(e) = self.require_compose("key") {
                    return Some(Err(e));
                }
                let Some(cl) = args.get(1).and_then(Val::as_closure) else {
                    return Some(Err(String::from("key(id, || { ... })")));
                };
                match args.first() {
                    Some(Val::Str(s)) => self.arena.borrow_mut().push_key_str(s),
                    Some(Val::Int(i)) => self.arena.borrow_mut().push_key_i64(*i),
                    Some(other) => {
                        let seg = other.to_display();
                        self.arena.borrow_mut().push_key_str(&seg);
                    }
                    None => self.arena.borrow_mut().push_key_str(""),
                }
                let out = if self.is_headless() {
                    self.run_headless_closure(&cl, Vec::new())
                        .map(|_| Val::Null)
                } else {
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        host.invoke_content_closure(cl.clone());
                    });
                    Ok(Val::Null)
                };
                self.arena.borrow_mut().pop_key_seg();
                out
            }
            "Column" => {
                if let Err(e) = self.require_compose("Column") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = ColumnSpec {
                        vertical_arrangement: arr,
                        horizontal_alignment: align.horizontal,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Column(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Row" => {
                if let Err(e) = self.require_compose("Row") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = RowSpec {
                        horizontal_arrangement: arr,
                        vertical_alignment: align.vertical,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Row(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Box" => {
                if let Err(e) = self.require_compose("Box") {
                    return Some(Err(e));
                }
                let (modifier, _, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = BoxSpec {
                        content_alignment: align,
                        propagate_min_constraints: false,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Box(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Card" | "Surface" => {
                if let Err(e) = self.require_compose(name) {
                    return Some(Err(e));
                }
                let (mut modifier, bg, border, radius, content) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty();
                    let mut first_col = None;
                    let mut second_col = None;
                    let mut rad = 12.0f32;
                    let mut cl = None;
                    for v in args.iter() {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            if first_col.is_none() {
                                first_col = Some(c);
                            } else if second_col.is_none() {
                                second_col = Some(c);
                            }
                        } else if let Some(c) = v.as_closure() {
                            cl = Some(c);
                        } else if let Ok(r) = v.as_f32() {
                            rad = r;
                        }
                    }
                    let bg = first_col.unwrap_or(palette().group);
                    let bd = second_col.unwrap_or(palette().separator);
                    (m, bg, bd, rad, cl)
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    modifier = modifier
                        .background(bg)
                        .rounded_corners(radius)
                        .border(1.0, border, RoundedCornerShape::uniform(radius))
                        .padding(12.0);
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Box(modifier.clone(), BoxSpec::default(), move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Spacer" => {
                if let Err(e) = self.require_compose("Spacer") {
                    return Some(Err(e));
                }
                let modifier = match args.first() {
                    Some(v) => {
                        let m = self.arena.borrow().get_mod(v);
                        match m {
                            Some(mv) => mv,
                            None => {
                                let sz = v.as_f32().unwrap_or(8.0);
                                Modifier::empty().size_points(sz, sz)
                            }
                        }
                    }
                    None => Modifier::empty().size_points(8.0, 8.0),
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                } else {
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Spacer(modifier.clone());
                    });
                }
                Ok(Val::Null)
            }
            "Divider" => {
                if let Err(e) = self.require_compose("Divider") {
                    return Some(Err(e));
                }
                let (mut modifier, color, thick) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty().fill_max_width();
                    let mut col = palette().separator;
                    let mut t = 1.0f32;
                    for v in args.iter() {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            col = c;
                        } else if let Ok(tv) = v.as_f32() {
                            t = tv;
                        }
                    }
                    (m, col, t)
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                } else {
                    modifier = modifier.height(thick).background(color);
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Spacer(modifier.clone());
                    });
                }
                Ok(Val::Null)
            }
            "Text" => {
                if let Err(e) = self.require_compose("Text") {
                    return Some(Err(e));
                }
                let Some(text) = take_arg_display(args, 0) else {
                    return Some(Err(String::from("Text(str, ...)")));
                };
                let (modifier, style) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty();
                    let mut st: Option<TextStyle> = None;
                    let mut col = palette().label;
                    let mut sz = 14.0f32;
                    for v in args.iter().skip(1) {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(sv) = a.get_style(v) {
                            st = Some(sv);
                        } else if let Some(cv) = a.get_color(v) {
                            col = cv;
                        } else if let Ok(fv) = v.as_f32() {
                            sz = fv;
                        }
                    }
                    (m, st.unwrap_or_else(|| theme::text(col, sz)))
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    let est_w = ((text.len().max(1) as f32) * 8.0).clamp(24.0, 480.0);
                    h.push_semantic(
                        SemanticRole::Text,
                        text.clone(),
                        est_w,
                        20.0,
                        false,
                        Some(text.clone()),
                    );
                    h.texts.push(text);
                } else {
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Text(text.clone(), modifier.clone(), style.clone());
                    });
                }
                Ok(Val::Null)
            }
            "Button" => {
                if let Err(e) = self.require_compose("Button") {
                    return Some(Err(e));
                }
                let mut on_click_cl: Option<ScriptClosure> = None;
                let mut content_cl: Option<ScriptClosure> = None;
                let mut label: Option<String> = None;
                let mut custom_mod: Option<Modifier> = None;
                let mut bg = palette().accent;
                let mut radius = 8.0f32;
                {
                    let a = self.arena.borrow();
                    for v in args.iter_mut() {
                        if let Some(c) = v.as_closure() {
                            if on_click_cl.is_none() {
                                on_click_cl = Some(c);
                            } else if content_cl.is_none() {
                                content_cl = Some(c);
                            }
                        } else if let Some(m) = a.get_mod(v) {
                            custom_mod = Some(m);
                        } else if let Some(c) = a.get_color(v) {
                            bg = c;
                        } else if let Val::Str(s) = v {
                            label = Some(core::mem::take(s));
                        } else if let Ok(r) = v.as_f32() {
                            radius = r;
                        }
                    }
                }
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    let ctrl_label = label.clone().unwrap_or_else(|| {
                        let mut out = String::with_capacity(16);
                        write_prefixed_u64_into(&mut out, "button#", (h.controls.len() + 1) as u64);
                        out
                    });
                    if let Some(s) = &label {
                        h.texts.push(s.clone());
                    }
                    if let Some(cl) = on_click_cl {
                        let est_w =
                            ((ctrl_label.len().max(2) as f32) * 9.0 + 24.0).clamp(56.0, 280.0);
                        h.push_control(
                            ctrl_label,
                            HeadlessControlKind::Button(cl),
                            SemanticRole::Button,
                            est_w,
                            32.0,
                            label.clone(),
                        );
                    }
                    if let Some(ref cl) = content_cl {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let on_click = on_click_cl.map(|c| self.make_event_callback(c));
                    let modifier = custom_mod.unwrap_or_else(|| {
                        Modifier::empty()
                            .background(bg)
                            .rounded_corners(radius)
                            .padding_symmetric(14.0, 8.0)
                    });
                    let ink = ink_on(bg);
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        let cb = on_click.clone();
                        let c_cl = content_cl.clone();
                        let lbl = label.clone();
                        let h = host.live_child();
                        Button(
                            modifier.clone(),
                            ButtonSpec::default(),
                            move || {
                                if let Some(ref f) = cb {
                                    f(Vec::new());
                                }
                            },
                            move || {
                                if let Some(ref cl) = c_cl {
                                    h.invoke_content_closure(cl.clone());
                                } else if let Some(ref s) = lbl {
                                    Text(s.clone(), Modifier::empty(), text(ink, size::BODY));
                                }
                            },
                        );
                    });
                    Ok(Val::Null)
                }
            }
            "TextField" => {
                if let Err(e) = self.require_compose("TextField") {
                    return Some(Err(e));
                }
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("TextField expects TextFieldState");
                let id = match id {
                    Ok(v) if (v & TAG_MASK) == TAG_TEXT_STATE => v,
                    _ => {
                        return Some(Err(String::from(
                            "TextField expects remember_text_state(...)",
                        )));
                    }
                };
                let idx = (id & IDX_MASK) as usize;
                let modifier = args
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| {
                        Modifier::empty()
                            .fill_max_width()
                            .background(palette().field)
                            .rounded_corners(8.0)
                            .border(1.0, palette().separator, RoundedCornerShape::uniform(8.0))
                            .padding_symmetric(10.0, 8.0)
                    });
                let style = args
                    .get(2)
                    .and_then(|v| self.arena.borrow().get_style(v))
                    .unwrap_or_else(|| theme::text(palette().label, size::BODY));
                match &mut self.backend {
                    HostBackend::Headless(h) => {
                        if idx >= h.text_keys.len() {
                            return Some(Err(String::from("invalid TextFieldState")));
                        }
                        h.node_count += 1;
                        let lbl = h.text_keys[idx].clone();
                        let cur = h.snap.text(&lbl).map(String::from);
                        h.push_control(
                            lbl,
                            HeadlessControlKind::TextField(idx),
                            SemanticRole::TextField,
                            200.0,
                            32.0,
                            cur,
                        );
                        Ok(Val::Null)
                    }
                    HostBackend::Live(live) => {
                        let Some(ts) = live.store.borrow().text_states.get(idx).copied() else {
                            return Some(Err(String::from("invalid TextFieldState")));
                        };
                        let nk = self.arena.borrow_mut().next_node_key();
                        cranpose::key(nk, move || {
                            BasicTextField(ts, modifier.clone(), style.clone());
                        });
                        Ok(Val::Null)
                    }
                }
            }
            "ProgressBar" => {
                if let Err(e) = self.require_compose("ProgressBar") {
                    return Some(Err(e));
                }
                let progress = args
                    .first()
                    .and_then(|v| v.as_f32().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                let (modifier, accent, track, height) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty().fill_max_width();
                    let mut first_col = None;
                    let mut second_col = None;
                    let mut h = 10.0f32;
                    for v in args.iter().skip(1) {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            if first_col.is_none() {
                                first_col = Some(c);
                            } else if second_col.is_none() {
                                second_col = Some(c);
                            }
                        } else if let Ok(fv) = v.as_f32() {
                            h = fv.clamp(2.0, 48.0);
                        }
                    }
                    (
                        m,
                        first_col.unwrap_or(palette().accent),
                        second_col.unwrap_or(palette().control),
                        h,
                    )
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                } else {
                    let rad = height * 0.5;
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Box(
                            modifier.clone().height(height).draw_behind(move |scope| {
                                let sz = scope.size();
                                scope.draw_round_rect_at(
                                    rect_xywh(0.0, 0.0, sz.width, sz.height),
                                    Brush::solid(track),
                                    CornerRadii::uniform(rad),
                                );
                                let fw = (sz.width * progress).max(if progress > 0.0 {
                                    rad
                                } else {
                                    0.0
                                });
                                if fw > 0.0 {
                                    scope.draw_round_rect_at(
                                        rect_xywh(0.0, 0.0, fw, sz.height),
                                        Brush::horizontal_gradient_default(vec![
                                            accent.with_alpha(0.8),
                                            accent,
                                        ]),
                                        CornerRadii::uniform(rad),
                                    );
                                }
                            }),
                            BoxSpec::default(),
                            || {},
                        );
                    });
                }
                Ok(Val::Null)
            }
            "Slider" => {
                if let Err(e) = self.require_compose("Slider") {
                    return Some(Err(e));
                }
                let val = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.5);
                let on_change_cl = args.iter().find_map(Val::as_closure);
                let mut nums = [0.0f32; 3];
                let mut num_len = 0usize;
                let (mut accent, track) = (palette().accent, palette().control);
                let mut custom_mod: Option<Modifier> = None;
                {
                    let a = self.arena.borrow();
                    for v in args.iter().skip(1) {
                        if let Some(m) = a.get_mod(v) {
                            custom_mod = Some(m);
                        } else if let Some(c) = a.get_color(v) {
                            accent = c;
                        } else if let Ok(n) = v.as_f32()
                            && num_len < 3
                        {
                            nums[num_len] = n;
                            num_len += 1;
                        }
                    }
                }
                let min_v = if num_len > 0 { nums[0] } else { 0.0 };
                let max_v = if num_len > 1 { nums[1] } else { 1.0 };
                let width = (if num_len > 2 { nums[2] } else { 240.0 }).max(40.0);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(cl) = on_change_cl {
                        let mut lbl = String::with_capacity(16);
                        write_prefixed_u64_into(&mut lbl, "slider#", (h.controls.len() + 1) as u64);
                        let mid = ((min_v + max_v) * 0.5) as f64;
                        h.push_control(
                            lbl,
                            HeadlessControlKind::Slider { cl, value: mid },
                            SemanticRole::Slider,
                            width,
                            28.0,
                            None,
                        );
                    }
                } else {
                    let on_change = on_change_cl.map(|c| self.make_event_callback(c));
                    let span = (max_v - min_v).abs().max(1e-5);
                    let frac = ((val - min_v) / span).clamp(0.0, 1.0);
                    let base_mod = custom_mod.unwrap_or_else(|| Modifier::empty().width(width));
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        let cb = on_change.clone();
                        Box(
                            base_mod
                                .clone()
                                .height(24.0)
                                .clickable(move |pt| {
                                    let t = (pt.x / width).clamp(0.0, 1.0);
                                    let next_val = min_v + t * (max_v - min_v);
                                    if let Some(ref f) = cb {
                                        f(vec![Val::Float(next_val as f64)]);
                                    }
                                })
                                .draw_behind(move |scope| {
                                    let sz = scope.size();
                                    let cy = sz.height * 0.5;
                                    let track_h = 6.0;
                                    scope.draw_round_rect_at(
                                        rect_xywh(0.0, cy - track_h * 0.5, sz.width, track_h),
                                        Brush::solid(track),
                                        CornerRadii::uniform(3.0),
                                    );
                                    let tx =
                                        (sz.width * frac).clamp(8.0, (sz.width - 8.0).max(8.0));
                                    scope.draw_round_rect_at(
                                        rect_xywh(0.0, cy - track_h * 0.5, tx, track_h),
                                        Brush::horizontal_gradient_default(vec![
                                            accent.with_alpha(0.75),
                                            accent,
                                        ]),
                                        CornerRadii::uniform(3.0),
                                    );
                                    scope.draw_circle(
                                        Brush::solid(Color::from_rgb_u8(248, 250, 252)),
                                        Point::new(tx, cy),
                                        8.5,
                                    );
                                    scope.draw_circle_stroked(
                                        Brush::solid(accent),
                                        Point::new(tx, cy),
                                        8.5,
                                        Stroke::new(2.0),
                                    );
                                }),
                            BoxSpec::default(),
                            || {},
                        );
                    });
                }
                Ok(Val::Null)
            }
            "Switch" => {
                if let Err(e) = self.require_compose("Switch") {
                    return Some(Err(e));
                }
                let checked = args.first().is_some_and(Val::is_truthy);
                let on_change_cl = args.iter().find_map(Val::as_closure);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(cl) = on_change_cl {
                        let mut lbl = String::with_capacity(16);
                        write_prefixed_u64_into(&mut lbl, "switch#", (h.controls.len() + 1) as u64);
                        h.push_control(
                            lbl,
                            HeadlessControlKind::Toggle { cl, next: !checked },
                            SemanticRole::Switch,
                            48.0,
                            28.0,
                            Some(String::from(if checked { "on" } else { "off" })),
                        );
                    }
                } else {
                    let on_change = on_change_cl.map(|c| self.make_event_callback(c));
                    let accent = args
                        .iter()
                        .find_map(|v| self.arena.borrow().get_color(v))
                        .unwrap_or(palette().green);
                    let extra_mod = args
                        .iter()
                        .find_map(|v| self.arena.borrow().get_mod(v))
                        .unwrap_or_else(Modifier::empty);
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        let cb = on_change.clone();
                        let bg = if checked {
                            accent
                        } else {
                            palette().control_pressed
                        };
                        let knob_x = if checked { 32.0 } else { 12.0 };
                        Box(
                            extra_mod
                                .clone()
                                .size_points(44.0, 24.0)
                                .clickable(move |_| {
                                    if let Some(ref f) = cb {
                                        f(vec![Val::Bool(!checked)]);
                                    }
                                })
                                .draw_behind(move |scope| {
                                    scope.draw_round_rect_at(
                                        rect_xywh(0.0, 0.0, 44.0, 24.0),
                                        Brush::solid(bg),
                                        CornerRadii::uniform(12.0),
                                    );
                                    scope.draw_circle(
                                        Brush::solid(Color::from_rgb_u8(248, 250, 252)),
                                        Point::new(knob_x, 12.0),
                                        9.0,
                                    );
                                }),
                            BoxSpec::default(),
                            || {},
                        );
                    });
                }
                Ok(Val::Null)
            }
            "Checkbox" => {
                if let Err(e) = self.require_compose("Checkbox") {
                    return Some(Err(e));
                }
                let checked = args.first().is_some_and(Val::is_truthy);
                let on_change_cl = args.iter().find_map(Val::as_closure);
                let label = args.iter_mut().find_map(|v| match v {
                    Val::Str(s) => Some(core::mem::take(s)),
                    _ => None,
                });
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(s) = &label {
                        h.texts.push(s.clone());
                    }
                    if let Some(cl) = on_change_cl {
                        let lbl = label.clone().unwrap_or_else(|| {
                            let mut out = String::with_capacity(20);
                            write_prefixed_u64_into(
                                &mut out,
                                "checkbox#",
                                (h.controls.len() + 1) as u64,
                            );
                            out
                        });
                        h.push_control(
                            lbl,
                            HeadlessControlKind::Toggle { cl, next: !checked },
                            SemanticRole::Checkbox,
                            120.0,
                            24.0,
                            Some(String::from(if checked { "checked" } else { "unchecked" })),
                        );
                    }
                } else {
                    let on_change = on_change_cl.map(|c| self.make_event_callback(c));
                    let accent = args
                        .iter()
                        .find_map(|v| self.arena.borrow().get_color(v))
                        .unwrap_or(palette().accent);
                    let (field, edge) = (palette().field, palette().label_tertiary);
                    let extra_mod = args
                        .iter()
                        .find_map(|v| self.arena.borrow().get_mod(v))
                        .unwrap_or_else(Modifier::empty);
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        let cb = on_change.clone();
                        let lbl = label.clone();
                        Row(
                            extra_mod.clone().clickable(move |_| {
                                if let Some(ref f) = cb {
                                    f(vec![Val::Bool(!checked)]);
                                }
                            }),
                            RowSpec {
                                horizontal_arrangement: LinearArrangement::SpacedBy(8.0),
                                vertical_alignment: VerticalAlignment::CenterVertically,
                            },
                            move || {
                                Box(
                                    Modifier::empty().size_points(20.0, 20.0).draw_behind(
                                        move |scope| {
                                            let r = rect_xywh(0.0, 0.0, 20.0, 20.0);
                                            if checked {
                                                scope.draw_round_rect_at(
                                                    r,
                                                    Brush::solid(accent),
                                                    CornerRadii::uniform(5.0),
                                                );
                                                let w = Brush::solid(ink_on(accent));
                                                scope.draw_line(
                                                    w.clone(),
                                                    Point::new(4.5, 10.5),
                                                    Point::new(8.5, 14.5),
                                                    Stroke::new(2.2),
                                                );
                                                scope.draw_line(
                                                    w,
                                                    Point::new(8.5, 14.5),
                                                    Point::new(15.5, 5.5),
                                                    Stroke::new(2.2),
                                                );
                                            } else {
                                                scope.draw_round_rect_at(
                                                    r,
                                                    Brush::solid(field),
                                                    CornerRadii::uniform(5.0),
                                                );
                                                scope.draw_round_rect_at_stroked(
                                                    r,
                                                    Brush::solid(edge),
                                                    CornerRadii::uniform(5.0),
                                                    Stroke::new(1.5),
                                                );
                                            }
                                        },
                                    ),
                                    BoxSpec::default(),
                                    || {},
                                );
                                if let Some(ref s) = lbl {
                                    Text(
                                        s.clone(),
                                        Modifier::empty(),
                                        text(palette().label, size::BODY),
                                    );
                                }
                            },
                        );
                    });
                }
                Ok(Val::Null)
            }
            "Canvas" => {
                if let Err(e) = self.require_compose("Canvas") {
                    return Some(Err(e));
                }
                let modifier = args
                    .first()
                    .and_then(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from("Canvas(modifier, |c| { ... })")));
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    h.draws.push((Size::new(320.0, 140.0), cl));
                } else {
                    let cb = self.make_draw_callback(cl);
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        let draw = cb.clone();
                        Box(
                            modifier.clone().draw_behind(move |scope| draw(scope)),
                            BoxSpec::default(),
                            || {},
                        );
                    });
                }
                Ok(Val::Null)
            }
            "ShaderRect" => {
                if let Err(e) = self.require_compose("ShaderRect") {
                    return Some(Err(e));
                }
                let (modifier, handle_arg) = if args.len() >= 2 {
                    let m = args
                        .first()
                        .and_then(|v| self.arena.borrow().get_mod(v))
                        .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
                    (m, args.get(1))
                } else {
                    (
                        Modifier::empty().fill_max_width().height(120.0),
                        args.first(),
                    )
                };
                let handle_id = match handle_arg.and_then(|v| v.as_i64().ok()) {
                    Some(v) if v > 0 => v as u64,
                    _ => {
                        return Some(Err(String::from(
                            "ShaderRect(modifier?, handle_id) requires a positive integer shader handle",
                        )));
                    }
                };
                match &mut self.backend {
                    HostBackend::Headless(h) => {
                        h.node_count += 1;
                        h.shader_handles.push(handle_id);
                        let mut label = String::with_capacity(32);
                        write_prefixed_u64_into(&mut label, "ShaderRect#", handle_id);
                        h.push_semantic(SemanticRole::Canvas, label, 160.0, 120.0, false, None);
                    }
                    HostBackend::Live(live) => {
                        let owner_surface = live.meta.owner_surface.unwrap_or(0);
                        #[cfg(feature = "wgpu-custom")]
                        {
                            match crate::wgpu_custom::render_session_shader_for_surface(
                                owner_surface,
                                handle_id,
                                64,
                                64,
                            ) {
                                Ok(rendered) => {
                                    if let Ok(img) = cranpose_ui::ImageBitmap::from_rgba8(
                                        rendered.width,
                                        rendered.height,
                                        rendered.rgba,
                                    ) {
                                        let nk = self.arena.borrow_mut().next_node_key();
                                        cranpose::key(nk, move || {
                                            let img_draw = img.clone();
                                            Box(
                                                modifier.clone().draw_behind(move |scope| {
                                                    scope.draw_image(img_draw.clone());
                                                }),
                                                BoxSpec::default(),
                                                || {},
                                            );
                                        });
                                    }
                                }
                                Err(err) => {
                                    self.arena.borrow_mut().record_error(err);
                                }
                            }
                        }
                        #[cfg(not(feature = "wgpu-custom"))]
                        {
                            let _ = (owner_surface, modifier);
                            self.arena.borrow_mut().record_error(String::from(
                                "ShaderRect requires the wgpu-custom feature",
                            ));
                        }
                    }
                }
                Ok(Val::Null)
            }
            "LazyColumn" => {
                if let Err(e) = self.require_compose("LazyColumn") {
                    return Some(Err(e));
                }
                let count = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0)
                    .clamp(0, 500) as usize;
                let modifier = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width());
                let spacing = args
                    .iter()
                    .skip(1)
                    .find_map(|v| v.as_f32().ok())
                    .unwrap_or(6.0);
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from(
                        "LazyColumn(count, modifier?, spacing?, |i| { ... })",
                    )));
                };
                let sk = self.arena.borrow_mut().take_auto_key_scratch("lazy_scr");
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if h.snap.scroll(&sk).is_none() {
                        h.snap.set_scroll(String::from(sk.as_str()), 0.0);
                    }
                    self.arena.borrow_mut().restore_key_scratch(sk);
                    let mut loop_res = Ok(Val::Null);
                    for i in 0..count.min(8) {
                        self.arena.borrow_mut().push_key_index(i);
                        let res = self.run_headless_closure(&cl, vec![Val::Int(i as i64)]);
                        self.arena.borrow_mut().pop_key_seg();
                        if let Err(err) = res {
                            loop_res = Err(err);
                            break;
                        }
                    }
                    loop_res
                } else {
                    let HostBackend::Live(live) = &self.backend else {
                        unreachable!();
                    };
                    let scroll = {
                        let mut st = live.store.borrow_mut();
                        if let Some(h) = st.find_remember(&sk).and_then(|v| v.as_opaque()) {
                            st.scrolls[(h & IDX_MASK) as usize]
                        } else {
                            let s = ScrollState::new(0.0);
                            let idx = st.scrolls.len();
                            st.scrolls.push(s);
                            st.put_remember(String::from(sk.as_str()), tag_id(TAG_SCROLL, idx));
                            s
                        }
                    };
                    self.arena.borrow_mut().restore_key_scratch(sk);
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        let cl_outer = cl.clone();
                        let h = host.live_child();
                        Column(
                            modifier.clone().vertical_scroll(scroll, false),
                            ColumnSpec {
                                vertical_arrangement: LinearArrangement::SpacedBy(spacing),
                                horizontal_alignment: HorizontalAlignment::Start,
                            },
                            move || {
                                for i in 0..count {
                                    let cl_i = cl_outer.clone();
                                    let mut hi = h.live_child();
                                    cranpose::key(i as u64, move || {
                                        hi.arena.borrow_mut().push_key_index(i);
                                        if let Err(err) = invoke_closure_hosted(
                                            &cl_i,
                                            vec![Val::Int(i as i64)],
                                            Rc::clone(&hi.budget),
                                            &mut hi,
                                        ) {
                                            hi.arena.borrow_mut().record_error(err);
                                        }
                                        hi.arena.borrow_mut().pop_key_seg();
                                    });
                                }
                            },
                        );
                    });
                    Ok(Val::Null)
                }
            }
            _ => return None,
        };
        Some(res)
    }
}

struct KernelComposeEvaluator<'c> {
    cache: &'c mut RevisionProgramCache,
    frame_limits: ResourceLimits,
    event_limits: ResourceLimits,
    draw_limits: ResourceLimits,
    bound_revision: Option<(AppId, RevisionId)>,
    last_frame: EvaluatedFrame,
    last_semantics: Vec<PlacedSemanticNode>,
    last_shader_handles: Vec<u64>,
    last_program: Option<Arc<ScriptProgram>>,
    arena: Rc<RefCell<FrameArena>>,
    last_stmt_count: usize,
}

impl<'c> KernelComposeEvaluator<'c> {
    fn for_preview(cache: &'c mut RevisionProgramCache) -> Self {
        Self {
            cache,
            frame_limits: ResourceLimits::preview(),
            event_limits: ResourceLimits::preview(),
            draw_limits: ResourceLimits::hosted_draw(),
            bound_revision: None,
            last_frame: EvaluatedFrame::default(),
            last_semantics: Vec::new(),
            last_shader_handles: Vec::new(),
            last_program: None,
            arena: Rc::new(RefCell::new(FrameArena::default())),
            last_stmt_count: 0,
        }
    }

    fn for_live(cache: &'c mut RevisionProgramCache) -> Self {
        Self {
            cache,
            frame_limits: ResourceLimits::hosted_frame(),
            event_limits: ResourceLimits::hosted_event(),
            draw_limits: ResourceLimits::hosted_draw(),
            bound_revision: None,
            last_frame: EvaluatedFrame::default(),
            last_semantics: Vec::new(),
            last_shader_handles: Vec::new(),
            last_program: None,
            arena: Rc::new(RefCell::new(FrameArena::default())),
            last_stmt_count: 0,
        }
    }

    fn resolve_program(&mut self, code: &str) -> Result<Arc<ScriptProgram>, String> {
        let prog = match self.bound_revision {
            Some((app_id, revision)) => self.cache.get_or_parse_revision(
                app_id,
                revision,
                code,
                Some(COMPOSE_CONTROL_CONSTRUCTORS),
            )?,
            None => self
                .cache
                .get_or_parse_staged(code, Some(COMPOSE_CONTROL_CONSTRUCTORS))?,
        };
        self.last_stmt_count = prog.stmt_count();
        self.last_program = Some(Arc::clone(&prog));
        Ok(prog)
    }
}

impl AppEvaluator for KernelComposeEvaluator<'_> {
    fn bind_revision(&mut self, app_id: AppId, revision: RevisionId) {
        self.bound_revision = Some((app_id, revision));
    }

    fn unbind_revision(&mut self) {
        self.bound_revision = None;
    }

    fn placed_semantics(&self) -> &[PlacedSemanticNode] {
        &self.last_semantics
    }

    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        self.resolve_program(code).map(|_| ()).map_err(|msg| {
            if msg.contains("unknown control") {
                PreviewDiagnostic::controls(msg)
            } else {
                PreviewDiagnostic::parse(msg)
            }
        })
    }

    fn eval_frame(
        &mut self,
        code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let prog = self.resolve_program(code).map_err(format_preview_err)?;
        self.arena.borrow_mut().reset_for_frame(Size::ZERO);
        let arena = Rc::clone(&self.arena);
        let budget = Rc::new(ResourceBudget::new(self.frame_limits));
        let mut compose_host = ComposeHost {
            backend: HostBackend::Headless(Box::new(HeadlessSession::new(state, host))),
            arena: Rc::clone(&arena),
            budget: Rc::clone(&budget),
            phase: EvalPhase::Compose,
        };
        exec_program_hosted(&prog, Rc::clone(&budget), &mut compose_host)
            .map_err(format_preview_err)?;

        if let Some(err) = arena.borrow_mut().first_error.take() {
            return Err(format_preview_err(err));
        }

        let draws = match &mut compose_host.backend {
            HostBackend::Headless(h) => core::mem::take(&mut h.draws),
            HostBackend::Live(_) => Vec::new(),
        };
        compose_host.phase = EvalPhase::Draw;
        let draw_budget = Rc::new(ResourceBudget::new(self.draw_limits));
        for (sz, draw_cl) in draws {
            arena.borrow_mut().draw_size = sz;
            arena.borrow_mut().draw_ops.clear();
            draw_budget.reset();
            compose_host.budget = Rc::clone(&draw_budget);
            invoke_closure_hosted(
                &draw_cl,
                vec![tag_id(TAG_DRAW, 0)],
                Rc::clone(&draw_budget),
                &mut compose_host,
            )
            .map_err(format_preview_err)?;
        }

        let (frame, semantics, shader_handles) = match &mut compose_host.backend {
            HostBackend::Headless(h) => (
                EvaluatedFrame {
                    node_count: h.node_count,
                    interactive_controls: h.controls.drain(..).map(|c| c.label).collect(),
                    texts: core::mem::take(&mut h.texts),
                    queries: h.snap.query_outputs.clone(),
                },
                core::mem::take(&mut h.semantics),
                core::mem::take(&mut h.shader_handles),
            ),
            HostBackend::Live(_) => (EvaluatedFrame::default(), Vec::new(), Vec::new()),
        };
        self.last_semantics = semantics;
        self.last_shader_handles = shader_handles;
        self.last_frame = frame.clone();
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
        let prog = self.resolve_program(code).map_err(format_preview_err)?;
        self.arena.borrow_mut().reset_for_frame(Size::ZERO);
        let arena = Rc::clone(&self.arena);
        let budget = Rc::new(ResourceBudget::new(self.frame_limits));
        let mut compose_host = ComposeHost {
            backend: HostBackend::Headless(Box::new(HeadlessSession::new(state, host))),
            arena: Rc::clone(&arena),
            budget: Rc::clone(&budget),
            phase: EvalPhase::Compose,
        };
        exec_program_hosted(&prog, Rc::clone(&budget), &mut compose_host)
            .map_err(format_preview_err)?;

        let controls = match &mut compose_host.backend {
            HostBackend::Headless(h) => core::mem::take(&mut h.controls),
            HostBackend::Live(_) => Vec::new(),
        };
        let found = controls
            .into_iter()
            .find(|c| c.label == control || c.label.eq_ignore_ascii_case(control))
            .ok_or_else(|| {
                let mut msg = String::with_capacity(20 + control.len());
                write_compose_control_not_found_into(&mut msg, control);
                PreviewDiagnostic::interaction(Some(String::from(control)), msg)
            })?;

        compose_host.phase = EvalPhase::Event;
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        compose_host.budget = Rc::clone(&event_budget);
        match found.kind {
            HeadlessControlKind::Button(cl) | HeadlessControlKind::Clickable(cl) => {
                invoke_closure_hosted(&cl, Vec::new(), event_budget, &mut compose_host)
                    .map_err(|e| map_interaction_err(control, e))?;
            }
            HeadlessControlKind::Toggle { cl, next } => {
                invoke_closure_hosted(&cl, vec![Val::Bool(next)], event_budget, &mut compose_host)
                    .map_err(|e| map_interaction_err(control, e))?;
            }
            HeadlessControlKind::Slider { cl, value } => {
                let parsed = input.and_then(|s| s.parse::<f64>().ok()).unwrap_or(value);
                invoke_closure_hosted(
                    &cl,
                    vec![Val::Float(parsed)],
                    event_budget,
                    &mut compose_host,
                )
                .map_err(|e| map_interaction_err(control, e))?;
            }
            HeadlessControlKind::TextField(idx) => {
                compose_host
                    .text_set(idx, String::from(input.unwrap_or("preview")))
                    .map_err(|e| map_interaction_err(control, e))?;
            }
        }

        let frame = match &mut compose_host.backend {
            HostBackend::Headless(h) => EvaluatedFrame {
                node_count: h.node_count,
                interactive_controls: Vec::new(),
                texts: core::mem::take(&mut h.texts),
                queries: h.snap.query_outputs.clone(),
            },
            HostBackend::Live(_) => EvaluatedFrame::default(),
        };
        Ok(frame)
    }

    fn invoke_action_handler(
        &mut self,
        code: &str,
        handler: &str,
        arg: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<StateValue, PreviewDiagnostic> {
        let prog = self.resolve_program(code).map_err(format_preview_err)?;
        self.arena.borrow_mut().reset_for_frame(Size::ZERO);
        let arena = Rc::clone(&self.arena);
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        let mut compose_host = ComposeHost {
            backend: HostBackend::Headless(Box::new(HeadlessSession::new(state, host))),
            arena,
            budget: Rc::clone(&event_budget),
            phase: EvalPhase::Event,
        };
        let call_args = match arg {
            Some(a) => vec![Val::Str(String::from(a))],
            None => Vec::new(),
        };
        let ret = exec_function_hosted(&prog, handler, call_args, event_budget, &mut compose_host)
            .map_err(|e| map_interaction_err(handler, e))?;
        Ok(val_to_state(&ret).unwrap_or(StateValue::Null))
    }

    fn invoke_leaf_function(
        &mut self,
        code: &str,
        function_name: &str,
        args: &[i64],
    ) -> Result<i64, PreviewDiagnostic> {
        let prog = self.resolve_program(code).map_err(format_preview_err)?;
        self.arena.borrow_mut().reset_for_frame(Size::ZERO);
        let mut empty_state = AppStateSnapshot::new(0);
        let mut services = PreviewServices::new(
            AppRights::default(),
            FakeClock::new(0),
            RecordedTelemetry::default(),
        );
        let arena = Rc::clone(&self.arena);
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        let mut compose_host = ComposeHost {
            backend: HostBackend::Headless(Box::new(HeadlessSession::new(
                &mut empty_state,
                &mut services,
            ))),
            arena,
            budget: Rc::clone(&event_budget),
            phase: EvalPhase::Event,
        };
        let mut call_args = Vec::with_capacity(args.len());
        for &a in args {
            call_args.push(Val::Int(a));
        }
        let ret = exec_function_hosted(
            &prog,
            function_name,
            call_args,
            event_budget,
            &mut compose_host,
        )
        .map_err(|e| map_interaction_err(function_name, e))?;
        services.teardown();
        ret.as_i64().map_err(|_| {
            PreviewDiagnostic::interaction(
                Some(String::from(function_name)),
                "pure leaf function must return an integer value",
            )
        })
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
                "app emitted no view nodes or query values",
            ));
        }
        let mut out = if state.query_outputs.is_empty() {
            frame.queries.clone()
        } else {
            state.query_outputs.clone()
        };
        if !frame.texts.is_empty() {
            out.push((
                String::from("texts"),
                StateValue::List(frame.texts.iter().cloned().map(StateValue::Str).collect()),
            ));
        }
        Ok(out)
    }
}

fn map_interaction_err(control: &str, err: String) -> PreviewDiagnostic {
    if err.contains("[preview:rights]")
        || err.contains("[hosted:effect]")
        || err.contains("permission denied:")
    {
        PreviewDiagnostic::rights(err).with_control(control)
    } else {
        PreviewDiagnostic::interaction(Some(String::from(control)), err)
    }
}

struct KernelRing3LeafRunner;

impl LeafSandboxRunner for KernelRing3LeafRunner {
    fn validate_elf(&self, elf: &[u8]) -> Result<(), LeafExecError> {
        elf_loader::parse_and_validate(elf)
            .map(|_| ())
            .map_err(LeafExecError::ElfRejected)
    }

    fn run_leaf(&mut self, elf: &[u8], args: [u64; MAX_LEAF_ARGS]) -> Result<u64, LeafExecError> {
        match elf_loader::exec_elf64(elf, args[0], args[1], args[2], args[3], 250) {
            Ok(run) => Ok(run.rax),
            Err(SandboxError::Fault(fault)) => {
                if fault.fault.vector == 0x40 {
                    Err(LeafExecError::Timeout)
                } else {
                    Err(LeafExecError::Fault {
                        vector: fault.fault.vector as u8,
                        message: String::from(fault.fault.vector_name()),
                    })
                }
            }
            Err(SandboxError::Assemble(msg)) => Err(LeafExecError::ElfRejected(msg)),
            Err(SandboxError::NotReady(msg)) => Err(LeafExecError::InvalidAbi(String::from(msg))),
        }
    }
}

/// Validated compilation payload prepared before launching the disposable or native Rust builder.
pub struct PreparedLeafBuild {
    app_name: String,
    function_name: String,
    wrapped_rust_source: String,
}

/// Validates pure-leaf eligibility, non-empty recorded samples, and safe Rust wrapper generation
/// before allocating a builder slot.
pub fn prepare_leaf_compile(
    app_name: &str,
    function_name: &str,
    rust_fn_source: &str,
    arg_count: u8,
) -> Result<PreparedLeafBuild, String> {
    let clean_app = sanitize_name(app_name)?;
    let clean_fn = function_name.trim();
    {
        let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let app = mgr.registry.app(&clean_app).ok_or_else(|| {
            let mut msg = String::with_capacity(32 + clean_app.len());
            write_compose_app_not_found_into(&mut msg, &clean_app);
            msg
        })?;
        validate_pure_cranscript_leaf(&app.current.code, clean_fn).map_err(|m| {
            let mut s = String::new();
            let _ = core::fmt::write(&mut s, format_args!("{m}"));
            s
        })?;
        if mgr.registry.leaf_samples(&clean_app, clean_fn).is_empty() {
            return Err(String::from(
                "cannot switch backend without at least one recorded baseline sample",
            ));
        }
    }
    let wrapped = wrap_pure_rust_leaf_source(rust_fn_source, arg_count).map_err(|m| {
        let mut s = String::new();
        let _ = core::fmt::write(&mut s, format_args!("{m}"));
        s
    })?;
    Ok(PreparedLeafBuild {
        app_name: clean_app,
        function_name: String::from(clean_fn),
        wrapped_rust_source: wrapped,
    })
}

fn push_u64_dec(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_leaf_receipt_json_into(receipt: &LeafParityReceipt, out: &mut String) {
    out.push_str("{\"ok\":true,\"switched\":true,\"app\":\"");
    json_escape_into(&receipt.app_name, out);
    out.push_str("\",\"func\":\"");
    json_escape_into(&receipt.function_name, out);
    out.push_str("\",\"active_backend\":\"");
    out.push_str(receipt.active_backend.as_str());
    out.push_str("\",\"build_backend\":\"");
    out.push_str(receipt.build_backend.as_str());
    out.push_str("\",\"samples_verified\":");
    push_u64_dec(out, receipt.samples_verified as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(out, receipt.elf_bytes as u64);
    out.push_str(",\"parity_passed\":");
    out.push_str(if receipt.parity_passed {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"sha256\":\"");
    push_sha256_hex_into(&receipt.artifact_sha256, out);
    out.push_str("\"}\n");
}

fn push_leaf_mismatch_json_into(
    active_backend: LeafBackendKind,
    mismatch: &LeafParityMismatch,
    out: &mut String,
) {
    let mut reason = String::new();
    let _ = core::fmt::write(&mut reason, format_args!("{mismatch}"));
    out.push_str("{\"ok\":false,\"switched\":false,\"active_backend\":\"");
    out.push_str(active_backend.as_str());
    out.push_str("\",\"code\":\"");
    out.push_str(mismatch.code());
    out.push_str("\",\"reason\":\"");
    json_escape_into(&reason, out);
    out.push('"');
    match mismatch {
        LeafParityMismatch::OutputMismatch {
            sample_index,
            expected,
            actual,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            out.push_str(",\"expected\":");
            push_i64_dec(out, *expected);
            out.push_str(",\"actual\":");
            push_i64_dec(out, *actual);
        }
        LeafParityMismatch::SandboxFault {
            sample_index,
            error,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            if let LeafExecError::Fault { vector, .. } = error {
                out.push_str(",\"fault_vector\":");
                push_u64_dec(out, u64::from(*vector));
            }
        }
        _ => {}
    }
    out.push_str("}\n");
}

fn leaf_err_json(msg: &str) -> String {
    let mut out = String::with_capacity(32 + msg.len());
    out.push_str("{\"ok\":false,\"error\":\"");
    json_escape_into(msg, &mut out);
    out.push_str("\"}\n");
    out
}

/// Compiles a prepared pure Rust leaf via the disposable Linux or native builder, verifies
/// 100% sample parity in hardware Ring-3 `W^X` isolation, and switches backends only on parity.
pub async fn compile_and_promote_leaf(
    build_id: u64,
    backend: BuildBackend,
    prepared: PreparedLeafBuild,
) -> Result<String, String> {
    let linux_files = [
        (".cmd.sh", BUILD_LEAF_SH),
        ("app.rs", prepared.wrapped_rust_source.as_bytes()),
    ];
    let native_files = [("app.rs", prepared.wrapped_rust_source.as_bytes())];
    let files: &[(&str, &[u8])] = match backend {
        BuildBackend::LinuxGuest => &linux_files,
        BuildBackend::NativeProcess => &native_files,
    };
    let exec =
        build_service::run_workspace(build_service::WorkspaceRequest::sandbox_app(backend, files))
            .await?;
    let elf = exec
        .out_files
        .into_iter()
        .find(|(name, _)| name == "app.elf")
        .map(|(_, bytes)| bytes)
        .ok_or_else(|| String::from("builder produced no app.elf"))?;
    if elf.len() > MAX_LEAF_ELF_BYTES {
        return Err(String::from("leaf ELF exceeds 128 KiB Ring-3 ceiling"));
    }
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mut runner = KernelRing3LeafRunner;
    match mgr.registry.verify_and_promote_leaf(
        &prepared.app_name,
        &prepared.function_name,
        backend,
        elf,
        &mut runner,
    ) {
        Ok(receipt) => {
            crate::kprintln!(
                "[leaf] build={} promoted {}.{} backend={} samples={} bytes={}",
                build_id,
                receipt.app_name,
                receipt.function_name,
                receipt.build_backend.as_str(),
                receipt.samples_verified,
                receipt.elf_bytes
            );
            let mut out = String::with_capacity(256);
            push_leaf_receipt_json_into(&receipt, &mut out);
            Ok(out)
        }
        Err(mismatch) => {
            let active = mgr
                .registry
                .leaf_backend_status(&prepared.app_name, &prepared.function_name)
                .map_or(LeafBackendKind::CranScript, |s| s.active_backend);
            let mut out = String::with_capacity(256);
            push_leaf_mismatch_json_into(active, &mismatch, &mut out);
            Err(out)
        }
    }
}

/// Registers and commits a CranScript app for pure-leaf baseline evaluation and parity switching.
pub fn leaf_register_json(body: &str) -> (bool, String) {
    let Some(name) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(code) = crate::tools::extract_json_str(body, "code") else {
        return (false, leaf_err_json("missing 'code'"));
    };
    let title = crate::tools::extract_json_str(body, "title");
    let clean = match sanitize_name(&name) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(now_ms()),
        RecordedTelemetry::default(),
    );
    let verified = {
        let mut evaluator = KernelComposeEvaluator::for_preview(&mut mgr.program_cache);
        match mgr.registry.stage_candidate(
            CandidateSpec {
                name: &clean,
                title: title.as_deref().unwrap_or(&clean),
                code: &code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut evaluator,
            &mut services,
        ) {
            Ok(v) => v,
            Err(diag) => return (false, leaf_err_json(&preview_diagnostic_string(&diag))),
        }
    };
    match mgr.registry.commit_candidate(verified, persist_to_ram) {
        Ok(receipt) => {
            let mut out = String::with_capacity(96 + clean.len());
            out.push_str("{\"ok\":true,\"app\":\"");
            json_escape_into(&clean, &mut out);
            out.push_str("\",\"revision\":");
            push_u64_dec(&mut out, receipt.revision_id.0);
            out.push_str("}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Evaluates a pure leaf function through the active backend (recording samples on CranScript,
/// or executing the promoted Ring-3 ELF after parity switch).
pub fn leaf_eval_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut args = [0i64; MAX_LEAF_ARGS];
    let argc = match parse_leaf_args_json_into(body, &mut args) {
        Ok(n) => n,
        Err(diag) => return (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    };
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
    let mut runner = KernelRing3LeafRunner;
    match mgr
        .registry
        .invoke_leaf(&clean, &func, &args[..argc], &mut evaluator, &mut runner)
    {
        Ok((value, backend)) => {
            let status = mgr.registry.leaf_backend_status(&clean, &func);
            let samples = status.as_ref().map_or(0, |s| s.recorded_samples);
            let mut out = String::with_capacity(192);
            out.push_str("{\"ok\":true,\"value\":");
            push_i64_dec(&mut out, value);
            out.push_str(",\"backend\":\"");
            out.push_str(backend.as_str());
            out.push_str("\",\"samples\":");
            push_u64_dec(&mut out, samples as u64);
            if let Some(sha) = status.and_then(|s| s.artifact_sha256) {
                out.push_str(",\"sha256\":\"");
                push_sha256_hex_into(&sha, &mut out);
                out.push('"');
            }
            out.push_str("}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Verifies a compiled Ring-3 ELF64 leaf across every recorded CranScript baseline sample and
/// atomically promotes it only on 100% bit-for-bit parity.
pub fn leaf_promote_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let Some(elf_hex) = crate::tools::extract_json_str(body, "elf_hex") else {
        return (false, leaf_err_json("missing 'elf_hex'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let backend_raw = crate::tools::extract_json_str(body, "backend");
    let build_backend =
        match BuildBackend::resolve(backend_raw.as_deref(), build_service::default_backend()) {
            Ok(b) => b,
            Err(e) => return (false, leaf_err_json(&e)),
        };
    let elf = match elf_loader::decode_hex(&elf_hex) {
        Ok(bytes) => bytes,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mut runner = KernelRing3LeafRunner;
    match mgr
        .registry
        .verify_and_promote_leaf(&clean, &func, build_backend, elf, &mut runner)
    {
        Ok(receipt) => {
            let mut out = String::with_capacity(256);
            push_leaf_receipt_json_into(&receipt, &mut out);
            (true, out)
        }
        Err(mismatch) => {
            let active = mgr
                .registry
                .leaf_backend_status(&clean, &func)
                .map_or(LeafBackendKind::CranScript, |s| s.active_backend);
            let mut out = String::with_capacity(256);
            push_leaf_mismatch_json_into(active, &mismatch, &mut out);
            (false, out)
        }
    }
}

/// Rolls a pure leaf computation back to the original CranScript backend.
pub fn leaf_rollback_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    match mgr.registry.rollback_leaf_backend(&clean, &func) {
        Ok(active) => {
            let mut out = String::with_capacity(96);
            out.push_str("{\"ok\":true,\"active_backend\":\"");
            out.push_str(active.as_str());
            out.push_str("\"}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Returns the active backend and parity receipt metadata for `(app, func)`.
pub fn leaf_status_json(app_raw: &str, func: &str) -> (bool, String) {
    let clean = match sanitize_name(app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = mgr.registry.leaf_backend_status(&clean, func.trim()) else {
        let mut msg = String::with_capacity(32 + clean.len());
        write_compose_app_not_found_into(&mut msg, &clean);
        return (false, leaf_err_json(&msg));
    };
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"active_backend\":\"");
    out.push_str(st.active_backend.as_str());
    out.push_str("\",\"recorded_samples\":");
    push_u64_dec(&mut out, st.recorded_samples as u64);
    out.push_str(",\"samples_verified\":");
    push_u64_dec(&mut out, st.samples_verified as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(&mut out, st.elf_bytes as u64);
    out.push_str(",\"rollback_available\":");
    out.push_str(if st.rollback_available {
        "true"
    } else {
        "false"
    });
    if let Some(b) = st.promoted_backend {
        out.push_str(",\"build_backend\":\"");
        out.push_str(b.as_str());
        out.push('"');
    }
    if let Some(sha) = st.artifact_sha256 {
        out.push_str(",\"sha256\":\"");
        push_sha256_hex_into(&sha, &mut out);
        out.push('"');
    }
    if let Some(ref mismatch) = st.last_mismatch {
        out.push_str(",\"last_mismatch\":\"");
        json_escape_into(mismatch, &mut out);
        out.push('"');
    }
    out.push_str("}\n");
    (true, out)
}

pub fn render_app_shader_json(body: &str) -> (bool, String) {
    #[cfg(not(feature = "wgpu-custom"))]
    {
        let _ = body;
        (false, leaf_err_json("built without wgpu-custom feature"))
    }
    #[cfg(feature = "wgpu-custom")]
    {
        let width = crate::tools::extract_json_u64(body, "width").unwrap_or(64) as u32;
        let height = crate::tools::extract_json_u64(body, "height").unwrap_or(64) as u32;
        let requested_instance = crate::tools::extract_json_u64(body, "instance")
            .or_else(|| crate::tools::extract_json_u64(body, "instance_id"));
        let requested_surface = crate::tools::extract_json_u64(body, "surface")
            .or_else(|| crate::tools::extract_json_u64(body, "surface_id"));
        let requested_app = crate::tools::extract_json_str(body, "app")
            .or_else(|| crate::tools::extract_json_str(body, "name"));

        let (app_name, instance_id, surface_id, shader_handles) = {
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let (app_name, app_id, rev_id, code, mut state, rights, instance_id, surface_id) =
                if let Some(inst_id) = requested_instance {
                    let Some(inst) = mgr
                        .registry
                        .instances()
                        .iter()
                        .find(|i| i.status().run == Some(inst_id))
                    else {
                        return (false, leaf_err_json("compose instance not found"));
                    };
                    let surf = inst.status().surface.unwrap_or(0);
                    if let Some(req_surf) = requested_surface
                        && req_surf != surf
                    {
                        return (
                            false,
                            leaf_err_json("surface_id does not match compose instance"),
                        );
                    }
                    (
                        inst.title.clone(),
                        inst.app_id,
                        inst.current_revision.id,
                        inst.current_revision.code.clone(),
                        inst.state.clone(),
                        inst.rights.clone(),
                        inst_id,
                        surf,
                    )
                } else if let Some(raw_app) = requested_app {
                    let clean = match sanitize_name(&raw_app) {
                        Ok(c) => c,
                        Err(e) => return (false, leaf_err_json(&e)),
                    };
                    if let Err(e) = ensure_app_registered(mgr, &clean) {
                        return (false, leaf_err_json(&e));
                    }
                    let app = mgr.registry.app(&clean).unwrap();
                    let surf = requested_surface.unwrap_or(0);
                    (
                        app.name.clone(),
                        app.id,
                        app.current.id,
                        app.current.code.clone(),
                        app.live_state.clone(),
                        app.rights.clone(),
                        0,
                        surf,
                    )
                } else {
                    return (
                        false,
                        leaf_err_json("missing 'instance' or 'app' parameter"),
                    );
                };

            let mut services = PreviewServices::new(
                rights,
                FakeClock::new(now_ms()),
                RecordedTelemetry::default(),
            );
            let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
            evaluator.bind_revision(app_id, rev_id);
            let eval_res = evaluator.eval_frame(&code, &mut state, &mut services);
            evaluator.unbind_revision();
            if let Err(diag) = eval_res {
                return (false, leaf_err_json(&preview_diagnostic_string(&diag)));
            }
            (
                app_name,
                instance_id,
                surface_id,
                evaluator.last_shader_handles,
            )
        };

        if surface_id == 0 {
            return (
                false,
                leaf_err_json("session shader render requires a non-zero surface_id"),
            );
        }
        if shader_handles.is_empty() {
            return (
                false,
                leaf_err_json("CranScript program emitted no ShaderRect nodes"),
            );
        }

        let mut last_rendered = None;
        for &hid in &shader_handles {
            match crate::wgpu_custom::render_session_shader_for_surface(
                surface_id, hid, width, height,
            ) {
                Ok(res) => last_rendered = Some(res),
                Err(err) => return (false, leaf_err_json(&err)),
            }
        }
        let Some(rendered) = last_rendered else {
            return (false, leaf_err_json("no shader rendered"));
        };
        let mut out = String::with_capacity(384);
        cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_session_shader_render_json_into(
            &mut out,
            &cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::SessionShaderRenderJsonView {
                app: &app_name,
                instance_id,
                surface_id: rendered.surface_id,
                handle_id: rendered.handle_id,
                compiler_id: rendered.compiler_id,
                sm: rendered.sm,
                crnv_bytes: rendered.crnv_bytes,
                width: rendered.width,
                height: rendered.height,
                non_blank_px: rendered.non_blank_px,
                unique_colors: rendered.unique_colors,
                corner: rendered.corner,
                center: rendered.center,
                frame_fnv1a64: rendered.frame_fnv1a64,
                hw_0xc597: rendered.hw_0xc597,
                render_passes: rendered.render_passes,
                draws: rendered.draws,
                shader_nodes: shader_handles.len(),
            },
        );
        (true, out)
    }
}

/// Renders the Cranpose Apps desktop window containing a switcher strip and live script tree.
#[composable]
pub fn ComposeAppsView(host_rev: u64) {
    let _ = host_rev;
    let store = remember(|| Rc::new(RefCell::new(PersistentStore::new()))).with(|r| Rc::clone(r));
    let frame_arena =
        remember(|| Rc::new(RefCell::new(FrameArena::default()))).with(|r| Rc::clone(r));
    let meta_cache = remember(|| Rc::new(RefCell::new(None::<(u64, u64, Rc<LiveBackendMeta>)>)))
        .with(|r| Rc::clone(r));
    let rev_state = rememberMutableStateOf(|| 0u64);
    let _rev_tick = rev_state.get();

    let (active_rev, state_gen, meta_rc, undo_ready, published_actions) = {
        let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let target = mgr.active_name.as_deref().unwrap_or("showcase");
        let (app_name, rev, undo) = match mgr.registry.app(target) {
            Some(app) => (
                app.name.as_str(),
                app.current.id.0,
                app.previous.is_some() && app.previous_state.is_some(),
            ),
            None => ("showcase", 1, false),
        };
        let sgen = mgr.state_gen;
        let mut cache = meta_cache.borrow_mut();
        let reuse = cache
            .as_ref()
            .filter(|(r, g, m)| *r == rev && *g == sgen && m.sync_name == app_name)
            .map(|(_, _, m)| Rc::clone(m));
        let meta = match reuse {
            Some(m) => m,
            None => {
                let rights = mgr
                    .registry
                    .app(target)
                    .map_or_else(AppRights::standard_ui, |app| app.rights.clone());
                let fresh = Rc::new(LiveBackendMeta::new(
                    rights,
                    String::from(app_name),
                    None,
                    None,
                ));
                *cache = Some((rev, sgen, Rc::clone(&fresh)));
                fresh
            }
        };
        let actions = if mgr.registry.actions().is_empty() {
            None
        } else {
            let mut list = Vec::with_capacity(mgr.registry.actions().len().min(8));
            for action in mgr.registry.actions().iter().take(8) {
                list.push((action.id, action.title.clone()));
            }
            Some(Rc::new(list))
        };
        (rev, sgen, meta, undo, actions)
    };
    let active_name = meta_rc.sync_name.as_str();

    let (program, parse_err, needs_hydrate) = {
        let mut st = store.borrow_mut();
        let switching_away = !st.bound_name.is_empty() && st.bound_name != active_name;
        if switching_away {
            let prev_name = st.bound_name.clone();
            let prev_snap = st.export_snapshot(1);
            drop(st);
            sync_live_snapshot(&prev_name, prev_snap);
            st = store.borrow_mut();
        }
        let hydrate = compose_needs_hydrate(
            &st.bound_name,
            active_name,
            st.revision,
            active_rev,
            st.state_gen,
            state_gen,
        );
        if hydrate {
            let (program_res, snap) = {
                let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                let mgr = &mut *mgr_guard;
                if let Some((app_id, rev_id, code, snap)) =
                    mgr.registry.app(active_name).map(|app| {
                        (
                            app.id,
                            app.current.id,
                            app.current.code.clone(),
                            app.live_state.clone(),
                        )
                    })
                {
                    let prog = mgr.program_cache.get_or_parse_revision(
                        app_id,
                        rev_id,
                        &code,
                        Some(COMPOSE_CONTROL_CONSTRUCTORS),
                    );
                    (prog, snap)
                } else {
                    let prog = mgr
                        .program_cache
                        .get_or_parse_staged(STARTER_SHOWCASE, Some(COMPOSE_CONTROL_CONSTRUCTORS));
                    (prog, AppStateSnapshot::new(1))
                }
            };
            st.hydrate_from(active_name, active_rev, state_gen, program_res, &snap);
        }
        let running = st.advance_clock();
        HAS_ACTIVE_ANIMS.store(running, Ordering::Release);
        (st.program.clone(), st.last_error.clone(), hydrate)
    };

    let tabs_cache = remember(|| {
        Rc::new(RefCell::new((
            Vec::<String>::new(),
            Rc::new(vec![String::from("showcase")]),
        )))
    })
    .with(|r| Rc::clone(r));
    let tabs = {
        let ram = cranscript::ram_list();
        let mut cache = tabs_cache.borrow_mut();
        let (ref mut scratch, ref mut published) = *cache;
        collect_unique_app_tabs_into(
            ram.iter().map(|(p, _)| p.as_str()),
            APP_DIR_PREFIX,
            APP_EXT,
            "showcase",
            scratch,
        );
        if str_slice_differs(published.as_slice(), scratch.as_slice()) {
            *published = Rc::new(scratch.clone());
        }
        Rc::clone(published)
    };
    let eval_budget = remember(|| Rc::new(ResourceBudget::new(ResourceLimits::hosted_frame())))
        .with(|r| Rc::clone(r));
    let top_err_cell = remember(|| Rc::new(RefCell::new(None::<String>))).with(|r| Rc::clone(r));
    let parse_err: Option<Rc<str>> = parse_err.map(Rc::<str>::from);

    Column(
        Modifier::empty().fill_max_size().padding(10.0),
        ColumnSpec {
            vertical_arrangement: LinearArrangement::SpacedBy(8.0),
            horizontal_alignment: HorizontalAlignment::Start,
        },
        move || {
            crate::tasks::TaskLauncher(crate::tasks::view_revision());
            crate::interactive::Launcher(crate::interactive::revision());
            if let Some(ref actions_rc) = published_actions {
                let actions_row = Rc::clone(actions_rc);
                Row(
                    Modifier::empty().fill_max_width(),
                    RowSpec {
                        horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                        vertical_alignment: VerticalAlignment::CenterVertically,
                    },
                    move || {
                        for (action_id, action_title) in actions_row.iter() {
                            let id = *action_id;
                            let mut tag = String::with_capacity(28);
                            write_prefixed_u64_into(&mut tag, "compose:action:", id.0);
                            PushButton(
                                tag,
                                action_title.clone(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    let _ = invoke_action_by_id(id, ActionCaller::Launcher, None);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                },
                            );
                        }
                    },
                );
            }
            let tabs_row = Rc::clone(&tabs);
            let meta_row = Rc::clone(&meta_rc);
            let store_reset = Rc::clone(&store);
            let meta_for_undo = Rc::clone(&meta_rc);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec {
                    horizontal_arrangement: LinearArrangement::SpaceBetween,
                    vertical_alignment: VerticalAlignment::CenterVertically,
                },
                move || {
                    let t2 = Rc::clone(&tabs_row);
                    let m2 = Rc::clone(&meta_row);
                    Row(
                        Modifier::empty(),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            for app_name in t2.iter().take(10) {
                                let is_cur = app_name.as_str() == m2.sync_name.as_str();
                                let target = app_name.clone();
                                let mut tag = String::with_capacity(12 + app_name.len());
                                write_compose_tab_tag_into(&mut tag, app_name);
                                ToggleButton(tag, app_name.clone(), is_cur, move || {
                                    let _ = select_app(&target);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                });
                            }
                        },
                    );
                    let sr = Rc::clone(&store_reset);
                    let u_meta = Rc::clone(&meta_for_undo);
                    Row(
                        Modifier::empty(),
                        RowSpec {
                            horizontal_arrangement: LinearArrangement::SpacedBy(6.0),
                            vertical_alignment: VerticalAlignment::CenterVertically,
                        },
                        move || {
                            if undo_ready {
                                let target = Rc::clone(&u_meta);
                                PushButton(
                                    "compose:undo".into(),
                                    "Undo".into(),
                                    ButtonKind::Normal,
                                    true,
                                    move || {
                                        let _ = undo_app(&target.sync_name);
                                        rev_state.set(rev_state.get().wrapping_add(1));
                                    },
                                );
                            }
                            let sr = Rc::clone(&sr);
                            let reset_meta = Rc::clone(&u_meta);
                            PushButton(
                                "compose:reset".into(),
                                "Reset State".into(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    sr.borrow_mut().revision = 0;
                                    reset_app_state(&reset_meta.sync_name);
                                    rev_state.set(rev_state.get().wrapping_add(1));
                                },
                            );
                        },
                    );
                },
            );

            let prog_box = program.clone();
            let store_box = Rc::clone(&store);
            let arena_box = Rc::clone(&frame_arena);
            let budget_box = Rc::clone(&eval_budget);
            let err_box = Rc::clone(&top_err_cell);
            let perr_box = parse_err.clone();
            let meta_box = Rc::clone(&meta_rc);
            Box(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(palette().content)
                    .rounded_corners(radius::ROW),
                BoxSpec {
                    content_alignment: Alignment::BOTTOM_CENTER,
                    propagate_min_constraints: false,
                },
                move || {
                    arena_box.borrow_mut().reset_for_frame(Size::ZERO);
                    let arena = Rc::clone(&arena_box);
                    let runtime_err = if let Some(ref prog) = prog_box {
                        budget_box.reset();
                        let budget = Rc::clone(&budget_box);
                        let prog_c = Arc::clone(prog);
                        let store_c = Rc::clone(&store_box);
                        let arena_c = Rc::clone(&arena);
                        let meta_c = Rc::clone(&meta_box);
                        let tec = Rc::clone(&err_box);
                        *tec.borrow_mut() = None;
                        cranpose::key((active_rev, state_gen), move || {
                            let mut host = ComposeHost {
                                backend: HostBackend::Live(LiveBackend {
                                    store: Rc::clone(&store_c),
                                    rev_state,
                                    meta: Rc::clone(&meta_c),
                                }),
                                arena: Rc::clone(&arena_c),
                                budget: Rc::clone(&budget),
                                phase: EvalPhase::Compose,
                            };
                            let err =
                                exec_program_hosted(&prog_c, Rc::clone(&budget), &mut host).err();
                            *tec.borrow_mut() = err;
                        });
                        if !needs_hydrate
                            && let Some(snap) = store_box.borrow_mut().export_snapshot_if_dirty(1)
                        {
                            sync_live_snapshot(&meta_box.sync_name, snap);
                        }
                        let top_err = err_box.borrow_mut().take();
                        let nested_err = arena.borrow_mut().first_error.take();
                        top_err.or(nested_err)
                    } else {
                        None
                    };

                    if let Some(err) = perr_box
                        .clone()
                        .or_else(|| runtime_err.map(Rc::<str>::from))
                    {
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .background(palette().panel)
                                .rounded_corners(radius::ROW)
                                .border(
                                    1.0,
                                    palette().red,
                                    RoundedCornerShape::uniform(radius::ROW),
                                )
                                .padding(space::M),
                            BoxSpec::default(),
                            move || {
                                let mut msg = String::with_capacity(20 + err.len());
                                write_prefixed_str_into("The program failed: ", &err, &mut msg);
                                Text(msg, Modifier::empty(), text(palette().red, size::BODY));
                            },
                        );
                    }
                },
            );
        },
    );
}

fn close_instance_surface(instance: u64, surface: u64) {
    {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let _ = mgr.registry.close_surface(
            cranos_runtime::lifecycle::InstanceId(instance),
            cranos_runtime::lifecycle::SurfaceId(surface),
        );
    }
    #[cfg(feature = "wgpu-custom")]
    {
        let _ = crate::wgpu_custom::revoke_surface_shaders(surface);
    }
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

fn stop_instance_run(instance: u64) {
    let closed_surface = {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let surf = mgr
            .registry
            .instances()
            .iter()
            .find(|inst| inst.status().run == Some(instance))
            .and_then(|inst| inst.status().surface);
        let _ = mgr
            .registry
            .stop_instance(cranos_runtime::lifecycle::InstanceId(instance));
        surf
    };
    #[cfg(feature = "wgpu-custom")]
    if let Some(surface) = closed_surface {
        let _ = crate::wgpu_custom::revoke_surface_shaders(surface);
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = closed_surface;
    WINDOW_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

/// Renders independent spawned generated-app windows keyed strictly by immutable
/// `(InstanceId, SurfaceId)` so multiple instances with identical titles never collide.
#[composable]
pub fn ComposeWindows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let (views, mgr_state_gen) = {
        let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        if mgr.registry.instances().is_empty() {
            mgr.window_states.clear();
            return;
        }
        let mut list = StackOrSpillList::<_, 8>::new();
        let mut active_surfaces = [0u64; 8];
        let mut active_len = 0usize;
        let mut active_spill = Vec::new();
        for inst in mgr.registry.instances() {
            let Some(surface) = inst.status().surface else {
                continue;
            };
            let Some(run) = inst.status().run else {
                continue;
            };
            if active_len < active_surfaces.len() {
                active_surfaces[active_len] = surface;
                active_len += 1;
            } else {
                active_spill.push(surface);
            }
            list.push((surface, run, inst.title.clone(), inst.current_revision.id.0));
        }
        mgr.window_states
            .retain(|(s, _)| active_surfaces[..active_len].contains(s) || active_spill.contains(s));
        (list, mgr.state_gen)
    };
    for (surface, run, title, rev_id) in views {
        let instance_gen = run.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mgr_state_gen;
        cranpose::key(0x434D_5053_0000_0000u64 ^ surface, move || {
            let place = first_place(compose_window_initial_x(surface), 460.0, 320.0);
            let win_state = rememberWindowStateAt(place.x, place.y, 460.0, 320.0);
            bind_window(surface, win_state);
            let store =
                remember(|| Rc::new(RefCell::new(PersistentStore::new()))).with(|r| Rc::clone(r));
            let frame_arena =
                remember(|| Rc::new(RefCell::new(FrameArena::default()))).with(|r| Rc::clone(r));
            let meta_cache =
                remember(|| Rc::new(RefCell::new(None::<(u64, u64, Rc<LiveBackendMeta>)>)))
                    .with(|r| Rc::clone(r));
            let eval_budget =
                remember(|| Rc::new(ResourceBudget::new(ResourceLimits::hosted_frame())))
                    .with(|r| Rc::clone(r));
            let rev_tick = rememberMutableStateOf(|| 0u64);
            let _t = rev_tick.get();
            let ((program, parse_err), meta_box) = {
                let mut st = store.borrow_mut();
                let mut meta_slot = meta_cache.borrow_mut();
                let need_fetch = st.revision != rev_id
                    || st.state_gen != instance_gen
                    || meta_slot
                        .as_ref()
                        .is_none_or(|(r, g, _)| *r != rev_id || *g != instance_gen);
                if need_fetch {
                    let fetched = {
                        let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                        let mgr = &mut *mgr_guard;
                        let found = mgr
                            .registry
                            .instances()
                            .iter()
                            .find(|inst| inst.status().run == Some(run))
                            .map(|inst| {
                                (
                                    inst.app_id,
                                    inst.current_revision.id,
                                    inst.current_revision.code.clone(),
                                    inst.state.clone(),
                                    inst.rights.clone(),
                                )
                            });
                        found.map(|(app_id, revision, code, snap, rights)| {
                            let prog = mgr.program_cache.get_or_parse_revision(
                                app_id,
                                revision,
                                &code,
                                Some(COMPOSE_CONTROL_CONSTRUCTORS),
                            );
                            (prog, snap, rights)
                        })
                    };
                    if let Some((prog_res, snap, rights)) = fetched {
                        if st.revision != rev_id || st.state_gen != instance_gen {
                            st.hydrate_from(&title, rev_id, instance_gen, prog_res, &snap);
                        }
                        *meta_slot = Some((
                            rev_id,
                            instance_gen,
                            Rc::new(LiveBackendMeta::new(
                                rights,
                                String::new(),
                                Some(run),
                                Some(surface),
                            )),
                        ));
                    }
                }
                let meta_rc = meta_slot
                    .as_ref()
                    .map(|(_, _, m)| Rc::clone(m))
                    .unwrap_or_else(|| {
                        Rc::new(LiveBackendMeta::new(
                            AppRights::standard_ui(),
                            String::new(),
                            Some(run),
                            Some(surface),
                        ))
                    });
                let running = st.advance_clock();
                if running {
                    HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                }
                ((st.program.clone(), st.last_error.clone()), meta_rc)
            };
            let mut win_id = String::with_capacity(28);
            write_prefixed_u64_into(&mut win_id, "compose:", surface);
            let mut detail = String::with_capacity(28);
            write_prefixed_u64_into(&mut detail, "Instance ", run);
            let window = AppWindow {
                id: win_id,
                title,
                detail,
                state: win_state,
                active: front == Some(win_state),
                limits: None,
                on_close: Click::new(move || close_instance_surface(run, surface)),
                on_resized: Rc::new(|_, _| {}),
                inset: 80.0,
            };
            let prog_box = program;
            let store_box = Rc::clone(&store);
            let arena_box = Rc::clone(&frame_arena);
            let perr_box = parse_err;
            AppWindow(
                window,
                Modifier::empty(),
                move || {
                    let mut stop_tag = String::with_capacity(32);
                    write_prefixed_u64_into(&mut stop_tag, "compose:stop:", surface);
                    PushButton(
                        stop_tag,
                        "Stop".into(),
                        ButtonKind::Normal,
                        true,
                        move || stop_instance_run(run),
                    );
                },
                move || {
                    arena_box.borrow_mut().reset_for_frame(Size::ZERO);
                    let arena = Rc::clone(&arena_box);
                    let runtime_err = if let Some(ref prog) = prog_box {
                        eval_budget.reset();
                        let budget = Rc::clone(&eval_budget);
                        let mut host = ComposeHost {
                            backend: HostBackend::Live(LiveBackend {
                                store: Rc::clone(&store_box),
                                rev_state: rev_tick,
                                meta: Rc::clone(&meta_box),
                            }),
                            arena: Rc::clone(&arena),
                            budget: Rc::clone(&budget),
                            phase: EvalPhase::Compose,
                        };
                        let top = exec_program_hosted(prog, Rc::clone(&budget), &mut host).err();
                        if let Some(snap) = store_box.borrow_mut().export_snapshot_if_dirty(1) {
                            sync_instance_snapshot(run, snap);
                        }
                        top.or_else(|| arena.borrow_mut().first_error.take())
                    } else {
                        None
                    };
                    if let Some(err) = perr_box.clone().or(runtime_err) {
                        let mut msg = String::with_capacity(20 + err.len());
                        write_prefixed_str_into("The program failed: ", &err, &mut msg);
                        Text(msg, Modifier::empty(), text(palette().red, size::BODY));
                    }
                },
            );
        });
    }
}

fn ink_on(fill: Color) -> Color {
    if compose_ink_is_dark(fill.0, fill.1, fill.2) {
        Color::BLACK
    } else {
        Color::WHITE
    }
}

const STARTER_SHOWCASE: &str = r##"
fn App() {
    let count = remember(|| mutable_state(3));
    let level = remember(|| mutable_state(0.68));
    let active = remember(|| mutable_state(true));
    let show_grid = remember(|| mutable_state(true));
    let pulse = remember(|| animatable(1.0));
    let scroll = remember_scroll_state();

    launched_effect(count.get(), || {
        pulse.snap_to(1.09);
        pulse.animate_to(1.0, spring(0.55, 360.0));
    });

    let hero_accent = animate_color(
        if active.get() { Color.hex("#38bdf8") } else { Color.hex("#a78bfa") },
        tween(280, "fast_out_slow_in"),
    );
    let smooth_level = animate_float(level.get(), spring(0.75, 280.0));

    Column(
        Modifier.fill_max_size().vertical_scroll(scroll).padding(6),
        Arrangement.spaced_by(12),
        || {
            Box(
                Modifier
                    .fill_max_width()
                    .background_brush(Brush.linear([Color.hex("#0f172a"), Color.hex("#1e3a5f"), hero_accent.alpha(0.45)]), 14)
                    .rounded_corners(14)
                    .border(1.2, hero_accent.alpha(0.75), 14)
                    .padding(16),
                || {
                    Row(Modifier.fill_max_width(), Arrangement.space_between, Alignment.center_vertically, || {
                        Column(Arrangement.spaced_by(4), || {
                            Text("A Program in One Script", TextStyle(19, Color.white, 700));
                            Text("Change it with the AI model or in Code Studio", TextStyle(12.5, Color.white.alpha(0.8)));
                        });
                        Box(
                            Modifier
                                .graphics_layer(pulse.value(), pulse.value(), 0, 0, 0, 1, 6)
                                .background(hero_accent.alpha(0.22))
                                .rounded_corners(10)
                                .border(1, hero_accent, 10)
                                .padding_xy(14, 8),
                            || {
                                Text("Count " + count.get(), TextStyle(15, Color.white, 700));
                            },
                        );
                    });
                },
            );

            Row(Modifier.fill_max_width(), Arrangement.spaced_by(10), || {
                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Buttons and Switches", TextStyle(14, Color.label, 700));
                        Row(Arrangement.spaced_by(8), || {
                            Button("-1", Color.hex("#334155"), || { count.set(count.get() - 1); });
                            Button("+1", Color.hex("#2563eb"), || { count.set(count.get() + 1); });
                            Button("Burst", Color.hex("#0d9488"), || {
                                pulse.snap_to(1.16);
                                pulse.animate_to(1.0, spring(0.42, 420.0));
                            });
                        });
                        Row(Arrangement.spaced_by(12), Alignment.center_vertically, || {
                            Switch(active.get(), |v| { active.set(v); }, hero_accent);
                            Text(if active.get() { "Cyan" } else { "Violet" }, TextStyle(12.5, Color.label));
                        });
                        Checkbox(show_grid.get(), |v| { show_grid.set(v); }, "Lines behind the bars", hero_accent);
                    });
                });

                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Level: " + int(smooth_level * 100) + "%", TextStyle(14, Color.label, 700));
                        Slider(level.get(), |v| { level.set(v); }, 0.0, 1.0, 260.0, hero_accent);
                        ProgressBar(smooth_level, hero_accent, Color.control, 12);
                        Text("Click the slider to set the height of the bars.", TextStyle(11.5, Color.secondary));
                    });
                });
            });

            Card(Modifier.fill_max_width(), Color.card, Color.line, 12, || {
                Column(Arrangement.spaced_by(8), || {
                    Text("Drawing", TextStyle(14, Color.label, 700));
                    let lv = smooth_level;
                    let cnt = count.get();
                    let grid = show_grid.get();
                    Canvas(Modifier.fill_max_width().height(130), |c| {
                        let w = c.width();
                        let h = c.height();
                        c.round_rect(0, 0, w, h, 8, Color.control);
                        if grid {
                            for g in 1..4 {
                                let gy = h * g / 4.0;
                                c.line(8, gy, w - 8, gy, 1, Color.rgba(148, 163, 184, 0.16));
                            }
                        }
                        let bars = 18;
                        let step = (w - 24) / bars;
                        for i in 0..bars {
                            let phase = i * 0.45 + cnt * 0.6;
                            let amp = (0.25 + 0.72 * lv) * (0.5 + 0.5 * sin(phase));
                            let bh = (h - 24) * amp;
                            let bx = 12 + i * step + 2;
                            let bw = step - 5;
                            let col = Color.lerp(Color.hex("#38bdf8"), Color.hex("#a78bfa"), i / 17.0);
                            c.round_rect(bx, h - 12 - bh, bw, bh, 4, col);
                        }
                    });
                });
            });
        },
    );
}
"##;

const API_DOCS: &str = r##"Use task_value("name","peak") or task_value("name","latest") to read a task (number or null).
Cranpose Live Compose Runtime (`compose_app` tool, files in `/ram/apps/<name>.cp.cs`):
Define `fn App() { ... }` using Jetpack-Compose-style declarative CranScript (supports `.` method chaining, `|| { ... }` / `|x| expr` closures, and `if cond { a } else { b }` expressions).

State & Lifecycle (keys are optional; positional Compose slot keys are assigned automatically):
- remember(|| init) / remember("key", || init)
- mutable_state(init) -> `.get()`, `.set(val)`, `.value`
- state_get("key", default?) / state_set("key", value)  // shared between generated actions and thin views
- timer_every(interval_ms, "handler", arg?)           // run-scoped periodic action timer
- derived_state(|| expr)
- launched_effect(dep, || { ... }) / launched_effect("key", dep, || { ... })
- remember_scroll_state() / remember_scroll_state("key") -> `.value()`, `.scroll_to(px)`
- remember_text_state(initial) / remember_text_state("key", initial) -> `.text()`, `.set(str)`
- key(id, || { ... }), frame_time_secs()

Animations (real damped springs & cubic-bezier tweens at ~60 Hz):
- spring(damping_ratio, stiffness)  // defaults: 0.75, 400.0
- tween(duration_ms, easing)        // easing: "linear", "ease", "ease_in", "ease_out", "ease_in_out", "fast_out_slow_in"
- animate_float(target, spec?) / animate_float("key", target, spec?)
- animate_color(color, spec?) / animate_color("key", color, spec?)
- animatable(initial) -> `.value()`, `.target()`, `.is_running()`, `.snap_to(v)`, `.animate_to(target, spec?)`

Modifier (`Modifier` or `Modifier()`, chainable):
- fill_max_size(), fill_max_size_fraction(f), fill_max_width(), fill_max_width_fraction(f), fill_max_height(), fill_max_height_fraction(f)
- size(s) / size(w, h), size_points(w, h), width(w), height(h), required_size(w, h), required_width(w), required_height(w), width_in(min, max), height_in(min, max)
- weight(w), weight_fill(w, fill)
- padding(all) / padding(h, v) / padding(l, t, r, b), padding_xy(h, v), padding_symmetric(h, v), padding_horizontal(h), padding_vertical(v), padding_each(l, t, r, b)
- offset(x, y), clip_to_bounds(), z_index(z), shadow(elevation)
- background(color_or_brush), background_brush(brush, radius?), rounded_corners(r), rounded_corner_shape(tl, tr, br, bl), border(width, color_or_brush, radius?)
- alpha(a), scale(s), scale_xy(sx, sy), rotate(deg), graphics_layer(sx, sy, rot_z, tx, ty, alpha, shadow?)
- clickable(|| { ... }), clickable_xy(|x, y| { ... }), clickable_on_press(|| { ... })
- vertical_scroll(scroll), horizontal_scroll(scroll)
- draw_behind(|c| { ... }), draw_with_content(|c| { ... })

Colors, Brushes, Layout, TextStyle:
- Color.rgb(r,g,b), Color.rgba(r,g,b,a), Color.hex("#rrggbb"|"#rrggbbaa"), Color.hsv(h,s,v,a?), Color.lerp(a,b,t), c.alpha(a)
- Color.white, black, transparent, red, green, blue, cyan, amber, violet, rose, emerald, slate
- Color.label, secondary, card, line, control, accent follow Light and Dark. The window has the background of the desktop look, so use Color.label for text
- Brush.solid(c), Brush.linear([c..]), Brush.linear_range([c..], x0, y0, x1, y1), Brush.vertical([c..]), Brush.horizontal([c..]), Brush.radial([c..], cx, cy, r), Brush.sweep([c..], cx, cy)
- Arrangement.start, end, center, space_between, space_around, space_evenly, spaced_by(dp)
- Alignment.top_start, top_center, top_end, center_start, center, center_end, bottom_start, bottom_center, bottom_end, start, center_horizontally, end, top, center_vertically, bottom
- TextStyle(size_sp, color, weight?)

Composables:
- Column(modifier?, arrangement?, alignment?, || { ... })
- Row(modifier?, arrangement?, alignment?, || { ... })
- Box(modifier?, alignment?, || { ... })
- Card / Surface(modifier?, bg_color?, border_color?, radius?, || { ... })
- Spacer(modifier_or_dp), Divider(modifier?, color?, thickness?)
- Text(str, modifier?, style_or_color?, size?)
- Button("label", modifier?, bg_color?, radius?, || on_click) or Button(modifier, || on_click, || content)
- TextField(text_state, modifier?, style?)
- ProgressBar(progress_0_to_1, modifier?, accent?, track?, height?)
- Slider(value, |v| { ... }, modifier?, min?, max?, width?, accent?)
- Switch(checked, |b| { ... }, modifier?, accent?)
- Checkbox(checked, |b| { ... }, "label"?, modifier?, accent?)
- Canvas(modifier, |c| { ... })  // c.width(), c.height(), rect(x,y,w,h,paint), round_rect(x,y,w,h,r,paint), stroke_rect(x,y,w,h,w,paint), stroke_round_rect(x,y,w,h,r,w,paint), circle(cx,cy,r,paint), stroke_circle(cx,cy,r,w,paint), line(x0,y0,x1,y1,w,paint), draw_content()
- LazyColumn(count, modifier?, spacing?, |i| { ... })
"##;
