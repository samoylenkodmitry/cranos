use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use cranpose::prelude::*;

use cranos_runtime::compose_shell_files_hotpath::parse_compose_sensor_key;
use cranos_runtime::cranscript::{ResourceBudget, ResourceLimits, ScriptClosure, Val};
use cranos_runtime::generated_app::{
    AppHost, AppRights, AppStateSnapshot, PlacedSemanticNode, SemanticRect, SemanticRole,
    StateValue,
};
use cranos_runtime::tasks::Sensor;

use super::super::registry::{sync_instance_snapshot, sync_live_snapshot};
use super::super::store::{AnimTrack, FrameArena, PersistentStore, ScriptDrawOp};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum EvalPhase {
    Compose,
    Event,
    Draw,
}

pub(in super::super) struct HeadlessControl {
    pub(in super::super) label: String,
    pub(in super::super) kind: HeadlessControlKind,
}

pub(in super::super) enum HeadlessControlKind {
    Button(ScriptClosure),
    Toggle { cl: ScriptClosure, next: bool },
    Slider { cl: ScriptClosure, value: f64 },
    TextField(usize),
    Clickable(ScriptClosure),
}

pub(in super::super) struct HeadlessSession<'h> {
    pub(in super::super) snap: &'h mut AppStateSnapshot,
    pub(in super::super) host: &'h mut dyn AppHost,
    pub(in super::super) remembers: Vec<(String, Val)>,
    pub(in super::super) cells: Vec<(String, StateValue)>,
    pub(in super::super) text_keys: Vec<String>,
    pub(in super::super) scroll_keys: Vec<String>,
    pub(in super::super) anims: Vec<AnimTrack>,
    pub(in super::super) color_anims: Vec<(String, [AnimTrack; 4])>,
    pub(in super::super) node_count: usize,
    pub(in super::super) texts: Vec<String>,
    pub(in super::super) controls: Vec<HeadlessControl>,
    pub(in super::super) semantics: Vec<PlacedSemanticNode>,
    pub(in super::super) next_sem_id: u64,
    pub(in super::super) next_sem_y: f32,
    pub(in super::super) draws: Vec<(Size, ScriptClosure)>,
    pub(in super::super) shader_handles: Vec<u64>,
    pub(in super::super) dirty: u64,
    pub(in super::super) frame_time_s: f32,
}

impl<'h> HeadlessSession<'h> {
    pub(in super::super) fn new(snap: &'h mut AppStateSnapshot, host: &'h mut dyn AppHost) -> Self {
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

    pub(in super::super) fn push_semantic(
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

    pub(in super::super) fn push_control(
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

pub(in super::super) fn take_arg_display(args: &mut [Val], idx: usize) -> Option<String> {
    let slot = args.get_mut(idx)?;
    Some(take_val_display(core::mem::replace(slot, Val::Null)))
}

pub(in super::super) struct LiveBackendMeta {
    pub(in super::super) rights: AppRights,
    pub(in super::super) sync_name: String,
    pub(in super::super) sync_instance: Option<u64>,
    pub(in super::super) owner_surface: Option<u64>,
    pub(in super::super) cb_arena: Rc<RefCell<FrameArena>>,
    pub(in super::super) cb_event_budget: Rc<ResourceBudget>,
    pub(in super::super) cb_draw_budget: Rc<ResourceBudget>,
    pub(in super::super) cb_in_use: Cell<bool>,
    pub(in super::super) draw_ops_scratch: Rc<RefCell<Vec<ScriptDrawOp>>>,
}

impl LiveBackendMeta {
    pub(in super::super) fn new(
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

pub(super) struct CallbackArenaLease<'a>(pub(super) &'a Cell<bool>);

impl Drop for CallbackArenaLease<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[derive(Clone)]
pub(in super::super) struct LiveBackend {
    pub(in super::super) store: Rc<RefCell<PersistentStore>>,
    pub(in super::super) rev_state: MutableState<u64>,
    pub(in super::super) meta: Rc<LiveBackendMeta>,
}

impl LiveBackend {
    pub(in super::super) fn sync_state(&self) {
        if let Some(snap) = self.store.borrow_mut().export_snapshot_if_dirty(1) {
            if let Some(inst) = self.meta.sync_instance {
                sync_instance_snapshot(inst, snap);
            } else if !self.meta.sync_name.is_empty() {
                sync_live_snapshot(&self.meta.sync_name, snap);
            }
        }
    }
}

pub(in super::super) enum HostBackend<'h> {
    Live(LiveBackend),
    Headless(Box<HeadlessSession<'h>>),
}

pub(in super::super) struct ComposeHost<'h> {
    pub(in super::super) backend: HostBackend<'h>,
    pub(in super::super) arena: Rc<RefCell<FrameArena>>,
    pub(in super::super) budget: Rc<ResourceBudget>,
    pub(in super::super) phase: EvalPhase,
}

pub(in super::super) fn parse_sensor_key(raw: &str) -> Option<Sensor> {
    parse_compose_sensor_key(raw)
}
