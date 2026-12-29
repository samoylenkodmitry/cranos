use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::compose_shell_files_hotpath::{
    write_compose_invoke_action_result_into, write_compose_invoke_instance_json_into,
    write_compose_spawn_json_into,
};
use cranos_runtime::generated_app::{ActionDispatchResult, ActionInvokeEnv, AppActionTarget};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::ActionId;
use cranos_runtime::tasks::ActionCaller;

use super::super::evaluator::KernelComposeEvaluator;
use super::state::{
    HAS_PERIODIC_TIMERS, KernelTelemetry, MANAGER, NEEDS_RECOMPOSE, SOURCE_REV, WINDOW_REV, now_ms,
};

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
