use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::cranscript;
use cranos_runtime::compose_shell_files_hotpath::{
    push_compose_action_line, write_compose_check_ok_into, write_compose_invoke_app_json_into,
    write_compose_invoke_instance_json_into, write_compose_query_json_into,
    write_compose_run_ok_into, write_compose_spawn_json_into, write_quoted_field_error_into,
};
use cranos_runtime::generated_app::{
    AppEvaluator, AppRights, CandidateSpec, FakeClock, InstanceControlInvoke, PreviewInteraction,
    PreviewServices, RecordedTelemetry,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;

use super::super::evaluator::KernelComposeEvaluator;
use super::apps::{active_app_name, app_ram_path, ensure_app_registered, sanitize_name};
use super::state::{
    KernelTelemetry, MANAGER, NEEDS_RECOMPOSE, SOURCE_REV, WINDOW_REV, now_ms, persist_to_ram,
};
use super::tool::ToolCall;

pub(super) fn handle_check(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let Some(src) = call.code else {
        return (Err(String::from("missing 'code'")), false);
    };
    let target = call.name.unwrap_or("app");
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
                title: call.title.unwrap_or(target),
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

pub(super) fn handle_remove(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let Some(raw) = call.name else {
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

pub(super) fn handle_run(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let Some(src) = call.code else {
        return (Err(String::from("missing 'code'")), false);
    };
    let clean = match sanitize_name(call.name.unwrap_or("app")) {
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
                title: call.title.unwrap_or(&clean),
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

pub(super) fn handle_query(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let target = call.name.map(String::from).unwrap_or_else(active_app_name);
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

pub(super) fn handle_spawn(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let target = call.name.map(String::from).unwrap_or_else(active_app_name);
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let clean = match ensure_app_registered(&mut mgr, &target) {
        Ok(c) => c,
        Err(e) => return (Err(e), false),
    };
    match mgr.registry.spawn_instance(&clean, call.title, true) {
        Ok(st) => {
            WINDOW_REV.fetch_add(1, Ordering::AcqRel);
            NEEDS_RECOMPOSE.store(true, Ordering::Release);
            let mut out = String::new();
            write_compose_spawn_json_into(
                st.handle,
                st.run.unwrap_or(0),
                st.surface.unwrap_or(0),
                &clean,
                call.title.unwrap_or(&clean),
                &mut out,
            );
            (Ok(out), false)
        }
        Err(diag) => (Err(preview_diagnostic_string(&diag)), false),
    }
}

pub(super) fn handle_invoke(call: &ToolCall<'_>) -> (Result<String, String>, bool) {
    let Some(ctrl) = call.control else {
        return (Err(String::from("missing 'control'")), false);
    };
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    if let (Some(inst), Some(surf)) = (call.instance, call.surface) {
        let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
        match mgr.registry.invoke_instance(
            InstanceControlInvoke {
                instance: cranos_runtime::lifecycle::InstanceId(inst),
                surface: cranos_runtime::lifecycle::SurfaceId(surf),
                control: ctrl,
                input: call.input,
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
        let target = call.name.map(String::from).unwrap_or_else(active_app_name);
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
            let res = evaluator.invoke_control(&code, ctrl, call.input, &mut state, &mut services);
            evaluator.unbind_revision();
            match res {
                Ok(f) => f,
                Err(diag) => return (Err(preview_diagnostic_string(&diag)), false),
            }
        };
        let _ = mgr.registry.update_live_state(&target, state);
        let mut out = String::with_capacity(96 + target.len() + frame.texts.len() * 24);
        write_compose_invoke_app_json_into(&target, frame.node_count, &frame.texts, &mut out);
        mgr.set_last_eval(&target, frame);
        mgr.state_gen = mgr.state_gen.saturating_add(1);
        SOURCE_REV.fetch_add(1, Ordering::AcqRel);
        NEEDS_RECOMPOSE.store(true, Ordering::Release);
        (Ok(out), false)
    }
}

pub(super) fn handle_actions() -> (Result<String, String>, bool) {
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
