use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::sync::atomic::Ordering;

use cranpose::{CornerRadii, GraphicsLayer, WindowModifierExt, WindowResizeDirection, prelude::*};

use cranos_runtime::compose_shell_files_hotpath::{
    ComposeResizeDir, parse_compose_resize_dir, parse_compose_sensor_key,
    write_compose_cell_key_into,
};
use cranos_runtime::cranscript::{
    EffectDispatch, HostedEffectProvider, ResourceBudget, ResourceLimits, ScriptClosure, Val,
    format_cell_slot_key_stack, format_hosted_denial, invoke_closure_hosted, read_shared_state,
    write_shared_state,
};
use cranos_runtime::generated_app::{
    AppHost, AppRights, AppStateSnapshot, PlacedSemanticNode, PreviewDiagnostic, SemanticRect,
    SemanticRole, StateValue,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_cannot_call_method_into, write_compose_cannot_read_field_into,
    write_compose_missing_arg_into, write_compose_missing_brush_arg_into,
    write_compose_only_during_composition_into, write_compose_sensor_grant_err_into,
    write_compose_unknown_field_into, write_compose_unknown_method_into,
    write_compose_unknown_ns_field_into, write_compose_unknown_ns_method_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::tasks::Sensor;
use cranos_shell::theme::palette;

use super::registry::{
    HAS_ACTIVE_ANIMS, NEEDS_RECOMPOSE, now_ms, sync_instance_snapshot, sync_live_snapshot,
};
use super::store::{
    AnimSpec, AnimTrack, FrameArena, IDX_MASK, NS_ALIGNMENT, NS_ARRANGEMENT, NS_BRUSH, NS_COLOR,
    NS_MODIFIER, PersistentStore, ScriptDrawOp, TAG_ANIM, TAG_COLOR, TAG_DRAW, TAG_MASK,
    TAG_MODIFIER, TAG_SCROLL, TAG_STATE, TAG_TEXT_STATE, color_rgba, hsv_to_color, parse_hex_color,
    rect_xywh, replay_draw_ops, state_to_val, tag_id, val_display_str, val_to_state,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EvalPhase {
    Compose,
    Event,
    Draw,
}

pub(super) struct HeadlessControl {
    pub(super) label: String,
    pub(super) kind: HeadlessControlKind,
}

pub(super) enum HeadlessControlKind {
    Button(ScriptClosure),
    Toggle { cl: ScriptClosure, next: bool },
    Slider { cl: ScriptClosure, value: f64 },
    TextField(usize),
    Clickable(ScriptClosure),
}

pub(super) struct HeadlessSession<'h> {
    pub(super) snap: &'h mut AppStateSnapshot,
    pub(super) host: &'h mut dyn AppHost,
    pub(super) remembers: Vec<(String, Val)>,
    pub(super) cells: Vec<(String, StateValue)>,
    pub(super) text_keys: Vec<String>,
    pub(super) scroll_keys: Vec<String>,
    pub(super) anims: Vec<AnimTrack>,
    pub(super) color_anims: Vec<(String, [AnimTrack; 4])>,
    pub(super) node_count: usize,
    pub(super) texts: Vec<String>,
    pub(super) controls: Vec<HeadlessControl>,
    pub(super) semantics: Vec<PlacedSemanticNode>,
    pub(super) next_sem_id: u64,
    pub(super) next_sem_y: f32,
    pub(super) draws: Vec<(Size, ScriptClosure)>,
    pub(super) shader_handles: Vec<u64>,
    pub(super) dirty: u64,
    pub(super) frame_time_s: f32,
}

impl<'h> HeadlessSession<'h> {
    pub(super) fn new(snap: &'h mut AppStateSnapshot, host: &'h mut dyn AppHost) -> Self {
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

    pub(super) fn push_semantic(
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

    pub(super) fn push_control(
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

pub(super) fn take_val_display(val: Val) -> String {
    match val {
        Val::Str(s) => s,
        other => other.to_display(),
    }
}

pub(super) fn take_arg_display(args: &mut [Val], idx: usize) -> Option<String> {
    let slot = args.get_mut(idx)?;
    Some(take_val_display(core::mem::replace(slot, Val::Null)))
}

pub(super) struct LiveBackendMeta {
    pub(super) rights: AppRights,
    pub(super) sync_name: String,
    pub(super) sync_instance: Option<u64>,
    pub(super) owner_surface: Option<u64>,
    pub(super) cb_arena: Rc<RefCell<FrameArena>>,
    pub(super) cb_event_budget: Rc<ResourceBudget>,
    pub(super) cb_draw_budget: Rc<ResourceBudget>,
    pub(super) cb_in_use: Cell<bool>,
    pub(super) draw_ops_scratch: Rc<RefCell<Vec<ScriptDrawOp>>>,
}

impl LiveBackendMeta {
    pub(super) fn new(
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

pub(super) struct CallbackArenaLease<'a>(&'a Cell<bool>);

impl Drop for CallbackArenaLease<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

type DrawCallback = Rc<dyn Fn(&mut dyn DrawScope)>;

#[derive(Clone)]
pub(super) struct LiveBackend {
    pub(super) store: Rc<RefCell<PersistentStore>>,
    pub(super) rev_state: MutableState<u64>,
    pub(super) meta: Rc<LiveBackendMeta>,
}

impl LiveBackend {
    pub(super) fn sync_state(&self) {
        if let Some(snap) = self.store.borrow_mut().export_snapshot_if_dirty(1) {
            if let Some(inst) = self.meta.sync_instance {
                sync_instance_snapshot(inst, snap);
            } else if !self.meta.sync_name.is_empty() {
                sync_live_snapshot(&self.meta.sync_name, snap);
            }
        }
    }
}

pub(super) enum HostBackend<'h> {
    Live(LiveBackend),
    Headless(Box<HeadlessSession<'h>>),
}

pub(super) struct ComposeHost<'h> {
    pub(super) backend: HostBackend<'h>,
    pub(super) arena: Rc<RefCell<FrameArena>>,
    pub(super) budget: Rc<ResourceBudget>,
    pub(super) phase: EvalPhase,
}

pub(super) fn parse_sensor_key(raw: &str) -> Option<Sensor> {
    parse_compose_sensor_key(raw)
}

impl<'h> ComposeHost<'h> {
    pub(super) fn is_headless(&self) -> bool {
        matches!(self.backend, HostBackend::Headless(_))
    }

    pub(super) fn live_child(&self) -> ComposeHost<'static> {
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

    pub(super) fn bump_reactive_state(&mut self) {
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

    pub(super) fn make_event_callback(&self, cl: ScriptClosure) -> Rc<dyn Fn(Vec<Val>)> {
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

    pub(super) fn make_draw_callback(&self, cl: ScriptClosure) -> DrawCallback {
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

    pub(super) fn invoke_content_closure(&self, cl: ScriptClosure) {
        let mut child = self.live_child();
        if let Err(err) =
            invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
        {
            self.arena.borrow_mut().record_error(err);
        }
    }

    pub(super) fn run_headless_closure(
        &mut self,
        cl: &ScriptClosure,
        args: Vec<Val>,
    ) -> Result<Val, String> {
        invoke_closure_hosted(cl, args, Rc::clone(&self.budget), self)
    }

    pub(super) fn read_shared_slot(&self, key: &str, default: Val) -> Val {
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

    pub(super) fn write_shared_slot(&mut self, key: &str, val: Val) {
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

    pub(super) fn frame_time_s(&self) -> f32 {
        match &self.backend {
            HostBackend::Live(live) => live.store.borrow().frame_time_s,
            HostBackend::Headless(h) => h.frame_time_s,
        }
    }

    pub(super) fn state_get(&self, idx: usize) -> Val {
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

    pub(super) fn state_set(&mut self, idx: usize, v: Val) {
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

    pub(super) fn anim_value(&self, idx: usize) -> f64 {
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

    pub(super) fn anim_target(&self, idx: usize) -> f64 {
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

    pub(super) fn anim_running(&self, idx: usize) -> bool {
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

    pub(super) fn anim_snap(&mut self, idx: usize, v: f32) {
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

    pub(super) fn schedule_timer_ms(&mut self, ms: u64) -> Result<(), String> {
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

    pub(super) fn anim_to(
        &mut self,
        idx: usize,
        target: f32,
        spec: AnimSpec,
    ) -> Result<(), String> {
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

    pub(super) fn scroll_get(&self, idx: usize) -> Result<f64, String> {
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

    pub(super) fn scroll_set(&mut self, idx: usize, px: f32) -> Result<(), String> {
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

    pub(super) fn text_get(&self, idx: usize) -> Result<String, String> {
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

    pub(super) fn text_set(&mut self, idx: usize, txt: String) -> Result<(), String> {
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

    pub(super) fn lookup_remember(&mut self, k: &str) -> Option<Val> {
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

    pub(super) fn store_remember(&mut self, k: String, val: Val) {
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

    pub(super) fn read_sensor_host(&self, sensor: Sensor) -> Result<Val, String> {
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

    pub(super) fn read_task_host(&self, name: &str, field: &str) -> Result<Val, String> {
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

    pub(super) fn now_ms_host(&self) -> i64 {
        match &self.backend {
            HostBackend::Live(_) => now_ms() as i64,
            HostBackend::Headless(h) => h.host.now_ms() as i64,
        }
    }

    pub(super) fn record_headless_control(&mut self, label: String, kind: HeadlessControlKind) {
        if let HostBackend::Headless(h) = &mut self.backend {
            h.push_control(label, kind, SemanticRole::Button, 88.0, 32.0, None);
        }
    }

    pub(super) fn require_compose(&self, name: &str) -> Result<(), String> {
        if self.phase == EvalPhase::Compose {
            Ok(())
        } else {
            let mut err = String::with_capacity(40 + name.len());
            write_compose_only_during_composition_into(&mut err, name);
            Err(err)
        }
    }

    pub(super) fn parse_container_args(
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

    pub(super) fn eval_color_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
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

    pub(super) fn eval_brush_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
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

    pub(super) fn apply_modifier(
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

    pub(super) fn eval_draw_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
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

    pub(super) fn key_and_rest_scratch<'a>(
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
