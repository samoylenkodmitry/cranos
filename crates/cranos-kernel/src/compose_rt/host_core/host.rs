use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::Ordering;

use cranpose::prelude::*;

use cranos_runtime::cranscript::{
    ResourceBudget, ResourceLimits, ScriptClosure, Val, invoke_closure_hosted,
};
use cranos_runtime::generated_app::{PreviewDiagnostic, SemanticRole};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_only_during_composition_into, write_compose_sensor_grant_err_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::tasks::Sensor;

use super::super::registry::{NEEDS_RECOMPOSE, now_ms};
use super::super::store::{FrameArena, TAG_DRAW, replay_draw_ops, tag_id};
use super::backend::{
    CallbackArenaLease, ComposeHost, EvalPhase, HeadlessControlKind, HostBackend,
};

type DrawCallback = Rc<dyn Fn(&mut dyn DrawScope)>;

impl<'h> ComposeHost<'h> {
    pub(in super::super) fn is_headless(&self) -> bool {
        matches!(self.backend, HostBackend::Headless(_))
    }

    pub(in super::super) fn live_child(&self) -> ComposeHost<'static> {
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

    pub(in super::super) fn bump_reactive_state(&mut self) {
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

    pub(in super::super) fn make_event_callback(&self, cl: ScriptClosure) -> Rc<dyn Fn(Vec<Val>)> {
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

    pub(in super::super) fn make_draw_callback(&self, cl: ScriptClosure) -> DrawCallback {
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

    pub(in super::super) fn invoke_content_closure(&self, cl: ScriptClosure) {
        let mut child = self.live_child();
        if let Err(err) =
            invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
        {
            self.arena.borrow_mut().record_error(err);
        }
    }

    pub(in super::super) fn run_headless_closure(
        &mut self,
        cl: &ScriptClosure,
        args: Vec<Val>,
    ) -> Result<Val, String> {
        invoke_closure_hosted(cl, args, Rc::clone(&self.budget), self)
    }

    pub(in super::super) fn read_sensor_host(&self, sensor: Sensor) -> Result<Val, String> {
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

    pub(in super::super) fn read_task_host(&self, name: &str, field: &str) -> Result<Val, String> {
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

    pub(in super::super) fn now_ms_host(&self) -> i64 {
        match &self.backend {
            HostBackend::Live(_) => now_ms() as i64,
            HostBackend::Headless(h) => h.host.now_ms() as i64,
        }
    }

    pub(in super::super) fn record_headless_control(
        &mut self,
        label: String,
        kind: HeadlessControlKind,
    ) {
        if let HostBackend::Headless(h) = &mut self.backend {
            h.push_control(label, kind, SemanticRole::Button, 88.0, 32.0, None);
        }
    }

    pub(in super::super) fn require_compose(&self, name: &str) -> Result<(), String> {
        if self.phase == EvalPhase::Compose {
            Ok(())
        } else {
            let mut err = String::with_capacity(40 + name.len());
            write_compose_only_during_composition_into(&mut err, name);
            Err(err)
        }
    }

    pub(in super::super) fn parse_container_args(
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

    pub(in super::super) fn key_and_rest_scratch<'a>(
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
