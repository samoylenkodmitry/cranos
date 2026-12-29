use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranpose::WindowState;

use crate::applications::Entry;
use cranos_runtime::generated_app::InstanceControlInvoke;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::Command;

use super::super::evaluator::KernelComposeEvaluator;
use super::state::{KernelTelemetry, MANAGER, NEEDS_RECOMPOSE, WINDOW_REV, now_ms};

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

pub(in crate::compose_rt) fn bind_window(surface: u64, state: WindowState) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = mgr.window_states.iter_mut().find(|(s, _)| *s == surface) {
        entry.1 = state;
    } else {
        mgr.window_states.push((surface, state));
    }
}
