use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::cranscript::{
    COMPOSE_CONTROL_CONSTRUCTORS, ResourceLimits, RevisionProgramCache, ScriptProgram,
};
use cranos_runtime::generated_app::{
    AppEvaluator, AppHost, AppId, AppStateSnapshot, EvaluatedFrame, PlacedSemanticNode,
    PreviewDiagnostic, RevisionId, StateValue,
};

use super::super::store::FrameArena;

pub(in crate::compose_rt) struct KernelComposeEvaluator<'c> {
    cache: &'c mut RevisionProgramCache,
    pub(super) frame_limits: ResourceLimits,
    pub(super) event_limits: ResourceLimits,
    pub(super) draw_limits: ResourceLimits,
    bound_revision: Option<(AppId, RevisionId)>,
    pub(in crate::compose_rt) last_frame: EvaluatedFrame,
    pub(super) last_semantics: Vec<PlacedSemanticNode>,
    pub(in crate::compose_rt) last_shader_handles: Vec<u64>,
    pub(in crate::compose_rt) last_program: Option<Arc<ScriptProgram>>,
    pub(super) arena: Rc<RefCell<FrameArena>>,
    pub(in crate::compose_rt) last_stmt_count: usize,
}

impl<'c> KernelComposeEvaluator<'c> {
    pub(in crate::compose_rt) fn for_preview(cache: &'c mut RevisionProgramCache) -> Self {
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

    pub(in crate::compose_rt) fn for_live(cache: &'c mut RevisionProgramCache) -> Self {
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

    pub(super) fn resolve_program(&mut self, code: &str) -> Result<Arc<ScriptProgram>, String> {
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
        self.eval_frame_impl(code, state, host)
    }

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        self.invoke_control_impl(code, control, input, state, host)
    }

    fn invoke_action_handler(
        &mut self,
        code: &str,
        handler: &str,
        arg: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<StateValue, PreviewDiagnostic> {
        self.invoke_action_handler_impl(code, handler, arg, state, host)
    }

    fn invoke_leaf_function(
        &mut self,
        code: &str,
        function_name: &str,
        args: &[i64],
    ) -> Result<i64, PreviewDiagnostic> {
        self.invoke_leaf_function_impl(code, function_name, args)
    }

    fn query_output(
        &mut self,
        _code: &str,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        self.query_output_impl(state, frame)
    }
}
