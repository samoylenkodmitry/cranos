use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::prelude::Size;

use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, ResourceBudget, ResourceLimits, RevisionProgramCache,
    ScriptProgram, Val, exec_function_hosted, exec_program_hosted, invoke_closure_hosted,
};
use cranos_runtime::generated_app::{
    AppEvaluator, AppHost, AppId, AppRights, AppStateSnapshot, EvaluatedFrame, FakeClock,
    PlacedSemanticNode, PreviewDiagnostic, PreviewServices, RecordedTelemetry, RevisionId,
    StateValue,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_compose_control_not_found_into;

use super::host_core::{ComposeHost, EvalPhase, HeadlessControlKind, HeadlessSession, HostBackend};
use super::registry::format_preview_err;
use super::store::{FrameArena, TAG_DRAW, tag_id, val_to_state};

pub(super) struct KernelComposeEvaluator<'c> {
    cache: &'c mut RevisionProgramCache,
    frame_limits: ResourceLimits,
    event_limits: ResourceLimits,
    draw_limits: ResourceLimits,
    bound_revision: Option<(AppId, RevisionId)>,
    pub(super) last_frame: EvaluatedFrame,
    last_semantics: Vec<PlacedSemanticNode>,
    pub(super) last_shader_handles: Vec<u64>,
    pub(super) last_program: Option<Arc<ScriptProgram>>,
    arena: Rc<RefCell<FrameArena>>,
    pub(super) last_stmt_count: usize,
}

impl<'c> KernelComposeEvaluator<'c> {
    pub(super) fn for_preview(cache: &'c mut RevisionProgramCache) -> Self {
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

    pub(super) fn for_live(cache: &'c mut RevisionProgramCache) -> Self {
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

pub(super) fn map_interaction_err(control: &str, err: String) -> PreviewDiagnostic {
    if err.contains("[preview:rights]")
        || err.contains("[hosted:effect]")
        || err.contains("permission denied:")
    {
        PreviewDiagnostic::rights(err).with_control(control)
    } else {
        PreviewDiagnostic::interaction(Some(String::from(control)), err)
    }
}
