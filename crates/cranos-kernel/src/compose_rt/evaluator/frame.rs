use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::Size;

use cranos_runtime::cranscript::{ResourceBudget, exec_program_hosted, invoke_closure_hosted};
use cranos_runtime::generated_app::{
    AppHost, AppStateSnapshot, EvaluatedFrame, PreviewDiagnostic, StateValue,
};

use super::super::host_core::{ComposeHost, EvalPhase, HeadlessSession, HostBackend};
use super::super::registry::format_preview_err;
use super::super::store::{TAG_DRAW, tag_id};
use super::state::KernelComposeEvaluator;

impl KernelComposeEvaluator<'_> {
    pub(super) fn eval_frame_impl(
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

    pub(super) fn query_output_impl(
        &mut self,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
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
