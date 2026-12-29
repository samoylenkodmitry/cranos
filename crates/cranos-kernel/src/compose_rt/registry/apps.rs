use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cranscript;
use cranos_runtime::compose_shell_files_hotpath::{
    write_compose_ram_path_into, write_compose_undo_ok_into,
};
use cranos_runtime::generated_app::{
    AppRights, AppStateSnapshot, CandidateSpec, FakeClock, PreviewDiagnostic, PreviewInteraction,
    PreviewServices, RecordedTelemetry,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    validate_compose_app_name, write_compose_app_not_found_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::InstanceId;

use super::super::evaluator::KernelComposeEvaluator;
use super::super::ui::STARTER_SHOWCASE;
use super::state::{
    APP_DIR_PREFIX, APP_EXT, ComposeManager, MANAGER, NEEDS_RECOMPOSE, SOURCE_REV, WINDOW_REV,
    now_ms, persist_noop, persist_to_ram,
};

/// Returns the active script app name for window chrome telemetry.
pub fn active_app_name() -> String {
    let guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .active_name
        .clone()
        .unwrap_or_else(|| String::from("showcase"))
}

pub(in crate::compose_rt) fn sanitize_name(raw: &str) -> Result<String, String> {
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

pub(in crate::compose_rt) fn format_preview_err(err: String) -> PreviewDiagnostic {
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

pub(in crate::compose_rt) fn ensure_app_registered(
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

pub(in crate::compose_rt) fn reset_app_state(name: &str) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_live_state(name, AppStateSnapshot::new(1));
    mgr.state_gen = mgr.state_gen.saturating_add(1);
    SOURCE_REV.fetch_add(1, Ordering::AcqRel);
    NEEDS_RECOMPOSE.store(true, Ordering::Release);
}

pub(in crate::compose_rt) fn sync_live_snapshot(name: &str, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr.registry.update_live_state(name, snap);
}

pub(in crate::compose_rt) fn sync_instance_snapshot(instance_id: u64, snap: AppStateSnapshot) {
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let _ = mgr
        .registry
        .update_instance_state(InstanceId(instance_id), snap);
}

pub(in crate::compose_rt) fn undo_app(name: &str) -> Result<String, String> {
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
