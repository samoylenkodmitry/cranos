use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::Size;

use cranos_runtime::cranscript::{
    ResourceBudget, Val, exec_function_hosted, exec_program_hosted, invoke_closure_hosted,
};
use cranos_runtime::generated_app::{
    AppHost, AppRights, AppStateSnapshot, EvaluatedFrame, FakeClock, PreviewDiagnostic,
    PreviewServices, RecordedTelemetry, StateValue,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_compose_control_not_found_into;

use super::super::host_core::{
    ComposeHost, EvalPhase, HeadlessControlKind, HeadlessSession, HostBackend,
};
use super::super::registry::format_preview_err;
use super::super::store::val_to_state;
use super::state::KernelComposeEvaluator;

impl KernelComposeEvaluator<'_> {
    pub(super) fn invoke_control_impl(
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

    pub(super) fn invoke_action_handler_impl(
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

    pub(super) fn invoke_leaf_function_impl(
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
