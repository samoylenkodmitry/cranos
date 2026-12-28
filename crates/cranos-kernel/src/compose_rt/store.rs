use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranpose::{CornerRadii, DrawScope, Stroke, TextFieldState, prelude::*};

use crate::cpu;
use cranos_runtime::compose_shell_files_hotpath::ComposeEasingKind;
use cranos_runtime::cranscript::{ScriptProgram, Val};
use cranos_runtime::generated_app::{AppStateSnapshot, StateValue};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    ComposeSlotIndex, compose_eval_easing, compose_hsv_to_rgba, compose_next_node_key,
    parse_compose_hex_color, push_i64_dec, write_scoped_i64_key_into,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::ComposeSnapshotHasher;
use cranos_runtime::ui_frame_hotpath::{write_scoped_auto_key_into, write_scoped_key_into};

pub(super) const NS_MODIFIER: u32 = 0xFFFF_0001;
pub(super) const NS_COLOR: u32 = 0xFFFF_0002;
pub(super) const NS_BRUSH: u32 = 0xFFFF_0003;
pub(super) const NS_ARRANGEMENT: u32 = 0xFFFF_0004;
pub(super) const NS_ALIGNMENT: u32 = 0xFFFF_0005;

pub(super) const TAG_MASK: u32 = 0xFF00_0000;
pub(super) const IDX_MASK: u32 = 0x00FF_FFFF;
pub(super) const TAG_STATE: u32 = 0x0100_0000;
pub(super) const TAG_ANIM: u32 = 0x0200_0000;
pub(super) const TAG_SCROLL: u32 = 0x0300_0000;
pub(super) const TAG_TEXT_STATE: u32 = 0x0400_0000;
pub(super) const TAG_MODIFIER: u32 = 0x1100_0000;
pub(super) const TAG_COLOR: u32 = 0x1200_0000;
pub(super) const TAG_BRUSH: u32 = 0x1300_0000;
pub(super) const TAG_STYLE: u32 = 0x1400_0000;
pub(super) const TAG_ARRANGEMENT: u32 = 0x1500_0000;
pub(super) const TAG_ALIGNMENT: u32 = 0x1600_0000;
pub(super) const TAG_SPEC: u32 = 0x1700_0000;
pub(super) const TAG_DRAW: u32 = 0x1800_0000;

#[inline]
pub(super) fn tag_id(tag: u32, idx: usize) -> Val {
    Val::Opaque(tag | ((idx as u32) & IDX_MASK))
}

#[inline]
pub(super) fn color_rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
    Color::from_rgb_u8(r, g, b).with_alpha(a.clamp(0.0, 1.0))
}

#[inline]
pub(super) fn rect_xywh(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_origin_size(Point::new(x, y), Size::new(w, h))
}

pub(super) fn val_to_state(v: &Val) -> Option<StateValue> {
    match v {
        Val::Null => Some(StateValue::Null),
        Val::Bool(b) => Some(StateValue::Bool(*b)),
        Val::Int(i) => Some(StateValue::Int(*i)),
        Val::Float(f) => Some(StateValue::Float(*f)),
        Val::Str(s) => Some(StateValue::Str(s.clone())),
        Val::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(val_to_state(item)?);
            }
            Some(StateValue::List(out))
        }
        Val::Opaque(_) | Val::Closure(_) => None,
    }
}

pub(super) fn state_to_val(sv: &StateValue) -> Val {
    match sv {
        StateValue::Null => Val::Null,
        StateValue::Bool(b) => Val::Bool(*b),
        StateValue::Int(i) => Val::Int(*i),
        StateValue::Float(f) => Val::Float(*f),
        StateValue::Str(s) => Val::Str(s.clone()),
        StateValue::List(items) => Val::List(items.iter().map(state_to_val).collect()),
    }
}

pub(super) type EasingKind = ComposeEasingKind;

pub(super) fn eval_easing(kind: EasingKind, t: f32) -> f32 {
    compose_eval_easing(kind, t)
}

#[derive(Clone, Copy)]
pub(super) enum AnimSpec {
    Spring { damping_ratio: f32, stiffness: f32 },
    Tween { duration_s: f32, easing: EasingKind },
}

impl Default for AnimSpec {
    fn default() -> Self {
        Self::Spring {
            damping_ratio: 0.75,
            stiffness: 400.0,
        }
    }
}

pub(super) struct AnimTrack {
    pub(super) value: f32,
    pub(super) velocity: f32,
    pub(super) start: f32,
    pub(super) target: f32,
    pub(super) elapsed_s: f32,
    pub(super) spec: AnimSpec,
    pub(super) running: bool,
}

impl AnimTrack {
    pub(super) fn new(initial: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            start: initial,
            target: initial,
            elapsed_s: 0.0,
            spec: AnimSpec::default(),
            running: false,
        }
    }

    pub(super) fn snap_to(&mut self, v: f32) {
        self.value = v;
        self.velocity = 0.0;
        self.start = v;
        self.target = v;
        self.elapsed_s = 0.0;
        self.running = false;
    }

    pub(super) fn animate_to(&mut self, target: f32, spec: AnimSpec) {
        if (self.target - target).abs() < 1e-4 && (self.value - target).abs() < 1e-4 {
            self.running = false;
            return;
        }
        if (self.target - target).abs() >= 1e-4 || !self.running {
            self.start = self.value;
            self.target = target;
            self.elapsed_s = 0.0;
            self.spec = spec;
            self.running = true;
        }
    }

    pub(super) fn step(&mut self, dt_s: f32) -> bool {
        if !self.running {
            return false;
        }
        match self.spec {
            AnimSpec::Tween { duration_s, easing } => {
                if duration_s <= 1e-4 {
                    self.snap_to(self.target);
                    return false;
                }
                self.elapsed_s += dt_s;
                let t = (self.elapsed_s / duration_s).clamp(0.0, 1.0);
                self.value = self.start + (self.target - self.start) * eval_easing(easing, t);
                if t >= 1.0 {
                    self.snap_to(self.target);
                }
            }
            AnimSpec::Spring {
                damping_ratio,
                stiffness,
            } => {
                let k = stiffness.clamp(1.0, 10_000.0);
                let zeta = damping_ratio.clamp(0.05, 4.0);
                let c = 2.0 * zeta * libm::sqrtf(k);
                let substeps = ((dt_s / 0.004).ceil() as usize).clamp(1, 16);
                let h = dt_s / (substeps as f32);
                for _ in 0..substeps {
                    let disp = self.value - self.target;
                    let accel = -k * disp - c * self.velocity;
                    self.velocity += accel * h;
                    self.value += self.velocity * h;
                }
                if (self.value - self.target).abs() < 0.001 && self.velocity.abs() < 0.01 {
                    self.snap_to(self.target);
                }
            }
        }
        self.running
    }
}

pub(super) struct PersistentStore {
    pub(super) bound_name: String,
    pub(super) revision: u64,
    pub(super) state_gen: u64,
    pub(super) program: Option<Arc<ScriptProgram>>,
    pub(super) last_error: Option<String>,
    pub(super) start_ns: u64,
    pub(super) last_frame_ns: u64,
    pub(super) frame_time_s: f32,
    pub(super) remembers: Vec<(String, Val)>,
    pub(super) remember_index: ComposeSlotIndex,
    pub(super) effects: Vec<(String, String)>,
    pub(super) effect_index: ComposeSlotIndex,
    pub(super) states: Vec<Val>,
    pub(super) anims: Vec<AnimTrack>,
    pub(super) color_anims: Vec<(String, [AnimTrack; 4])>,
    pub(super) color_anim_index: ComposeSlotIndex,
    pub(super) scrolls: Vec<ScrollState>,
    pub(super) text_states: Vec<TextFieldState>,
    pub(super) last_synced_fingerprint: Option<u64>,
}

pub(super) fn hash_val_for_snapshot(h: &mut ComposeSnapshotHasher, v: &Val) {
    match v {
        Val::Null => h.write_u64(0),
        Val::Bool(b) => {
            h.write_u64(1);
            h.write_u64(u64::from(*b));
        }
        Val::Int(i) => {
            h.write_u64(2);
            h.write_u64(*i as u64);
        }
        Val::Float(f) => {
            h.write_u64(3);
            h.write_u64(if *f == 0.0 { 0 } else { f.to_bits() });
        }
        Val::Str(s) => {
            h.write_u64(4);
            h.write_str_framed(s);
        }
        Val::List(items) => {
            h.write_u64(5);
            h.write_u64(items.len() as u64);
            for item in items {
                hash_val_for_snapshot(h, item);
            }
        }
        Val::Opaque(id) => {
            h.write_u64(6);
            h.write_u64(u64::from(*id));
        }
        Val::Closure(_) => h.write_u64(7),
    }
}

impl PersistentStore {
    pub(super) fn new() -> Self {
        let now = cpu::now_nanos();
        Self {
            bound_name: String::new(),
            revision: 0,
            state_gen: 0,
            program: None,
            last_error: None,
            start_ns: now,
            last_frame_ns: now,
            frame_time_s: 0.0,
            remembers: Vec::new(),
            remember_index: ComposeSlotIndex::new(),
            effects: Vec::new(),
            effect_index: ComposeSlotIndex::new(),
            states: Vec::new(),
            anims: Vec::new(),
            color_anims: Vec::new(),
            color_anim_index: ComposeSlotIndex::new(),
            scrolls: Vec::new(),
            text_states: Vec::new(),
            last_synced_fingerprint: None,
        }
    }

    pub(super) fn snapshot_fingerprint(&self, schema_version: u64) -> u64 {
        let mut h = ComposeSnapshotHasher::new();
        h.write_u64(schema_version);
        h.write_u64(self.remembers.len() as u64);
        for (key, val) in &self.remembers {
            h.write_str_framed(key);
            match val {
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_STATE => {
                    h.write_u64(10);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(cell) = self.states.get(idx) {
                        hash_val_for_snapshot(&mut h, cell);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_TEXT_STATE => {
                    h.write_u64(11);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(ts) = self.text_states.get(idx) {
                        let txt = ts.text();
                        h.write_str_framed(&txt);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_SCROLL => {
                    h.write_u64(12);
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(sc) = self.scrolls.get(idx) {
                        h.write_f32(sc.value());
                    }
                }
                other => {
                    h.write_u64(13);
                    hash_val_for_snapshot(&mut h, other);
                }
            }
        }
        h.write_u64(self.effects.len() as u64);
        for (k, v) in &self.effects {
            h.write_str_framed(k);
            h.write_str_framed(v);
        }
        h.finish()
    }

    pub(super) fn export_snapshot_if_dirty(
        &mut self,
        schema_version: u64,
    ) -> Option<AppStateSnapshot> {
        let fp = self.snapshot_fingerprint(schema_version);
        if self.last_synced_fingerprint == Some(fp) {
            return None;
        }
        self.last_synced_fingerprint = Some(fp);
        Some(self.export_snapshot(schema_version))
    }

    pub(super) fn export_snapshot(&self, schema_version: u64) -> AppStateSnapshot {
        let mut snap = AppStateSnapshot::new(schema_version);
        for (key, val) in &self.remembers {
            match val {
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_STATE => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(cell) = self.states.get(idx).and_then(val_to_state) {
                        let mut slot_key = String::with_capacity(7 + key.len());
                        slot_key.push_str("__cell:");
                        slot_key.push_str(key);
                        snap.set_slot(slot_key, cell);
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_TEXT_STATE => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(ts) = self.text_states.get(idx) {
                        snap.set_text(key.clone(), ts.text());
                    }
                }
                Val::Opaque(id) if (*id & TAG_MASK) == TAG_SCROLL => {
                    let idx = (*id & IDX_MASK) as usize;
                    if let Some(sc) = self.scrolls.get(idx) {
                        snap.set_scroll(key.clone(), sc.value());
                    }
                }
                other => {
                    if let Some(sv) = val_to_state(other) {
                        snap.set_slot(key.clone(), sv);
                    }
                }
            }
        }
        snap.effects = self.effects.clone();
        snap
    }

    pub(super) fn hydrate_from(
        &mut self,
        name: &str,
        rev: u64,
        state_gen: u64,
        program: Result<Arc<ScriptProgram>, String>,
        snap: &AppStateSnapshot,
    ) {
        self.bound_name.clear();
        self.bound_name.push_str(name);
        self.revision = rev;
        self.state_gen = state_gen;
        self.remembers.clear();
        self.remembers
            .reserve(snap.slots.len() + snap.text_fields.len() + snap.scrolls.len());
        self.remember_index.clear();
        self.effects.clone_from(&snap.effects);
        self.effect_index.clear();
        for i in 0..self.effects.len() {
            let effects = &self.effects;
            self.effect_index
                .insert_index(i, |idx| effects[idx].0.as_str());
        }
        self.states.clear();
        self.anims.clear();
        self.color_anims.clear();
        self.color_anim_index.clear();
        self.scrolls.clear();
        self.scrolls.reserve(snap.scrolls.len());
        self.text_states.clear();
        self.text_states.reserve(snap.text_fields.len());
        self.last_synced_fingerprint = None;
        let now = cpu::now_nanos();
        self.start_ns = now;
        self.last_frame_ns = now;
        self.frame_time_s = 0.0;

        for (key, sv) in &snap.slots {
            if let Some(orig) = key.strip_prefix("__cell:") {
                let idx = self.states.len();
                self.states.push(state_to_val(sv));
                self.push_remember_indexed(String::from(orig), tag_id(TAG_STATE, idx));
            } else {
                self.push_remember_indexed(key.clone(), state_to_val(sv));
            }
        }
        for (key, txt) in &snap.text_fields {
            let idx = self.text_states.len();
            self.text_states.push(TextFieldState::new(txt.clone()));
            self.push_remember_indexed(key.clone(), tag_id(TAG_TEXT_STATE, idx));
        }
        for (key, off) in &snap.scrolls {
            let idx = self.scrolls.len();
            self.scrolls.push(ScrollState::new(*off));
            self.push_remember_indexed(key.clone(), tag_id(TAG_SCROLL, idx));
        }

        match program {
            Ok(prog) => {
                self.program = Some(prog);
                self.last_error = None;
            }
            Err(err) => {
                self.program = None;
                self.last_error = Some(err);
            }
        }
    }

    pub(super) fn advance_clock(&mut self) -> bool {
        let now = cpu::now_nanos();
        let dt_s = ((now.saturating_sub(self.last_frame_ns)) as f32 * 1e-9).clamp(0.0, 0.05);
        self.last_frame_ns = now;
        self.frame_time_s = (now.saturating_sub(self.start_ns)) as f32 * 1e-9;
        let mut any = false;
        for a in &mut self.anims {
            if a.step(dt_s) {
                any = true;
            }
        }
        for (_, chs) in &mut self.color_anims {
            for ch in chs.iter_mut() {
                if ch.step(dt_s) {
                    any = true;
                }
            }
        }
        any
    }

    pub(super) fn push_remember_indexed(&mut self, key: String, val: Val) {
        let idx = self.remembers.len();
        self.remembers.push((key, val));
        let remembers = &self.remembers;
        self.remember_index
            .insert_index(idx, |i| remembers[i].0.as_str());
    }

    pub(super) fn find_remember(&self, key: &str) -> Option<Val> {
        let remembers = &self.remembers;
        self.remember_index
            .lookup(key, |i| remembers[i].0.as_str())
            .map(|i| remembers[i].1.clone())
    }

    pub(super) fn put_remember(&mut self, key: String, val: Val) {
        let remembers = &self.remembers;
        if let Some(idx) = self
            .remember_index
            .lookup(&key, |i| remembers[i].0.as_str())
        {
            self.remembers[idx].1 = val;
        } else {
            self.push_remember_indexed(key, val);
        }
    }
}

#[derive(Default)]
pub(super) struct FrameArena {
    pub(super) modifiers: Vec<Modifier>,
    pub(super) colors: Vec<Color>,
    pub(super) brushes: Vec<Brush>,
    pub(super) styles: Vec<TextStyle>,
    pub(super) arrangements: Vec<LinearArrangement>,
    pub(super) alignments: Vec<Alignment>,
    pub(super) specs: Vec<AnimSpec>,
    pub(super) draw_ops: Vec<ScriptDrawOp>,
    pub(super) draw_size: Size,
    pub(super) key_prefix: Vec<String>,
    pub(super) key_seg_pool: Vec<String>,
    pub(super) key_scratch: String,
    pub(super) dep_scratch: String,
    pub(super) slot_seq: u32,
    pub(super) node_seq: u64,
    pub(super) first_error: Option<String>,
}

impl FrameArena {
    pub(super) fn reset_for_frame(&mut self, draw_size: Size) {
        self.modifiers.clear();
        self.colors.clear();
        self.brushes.clear();
        self.styles.clear();
        self.arrangements.clear();
        self.alignments.clear();
        self.specs.clear();
        self.draw_ops.clear();
        self.draw_size = draw_size;
        while let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
        self.slot_seq = 0;
        self.node_seq = 0;
        self.first_error = None;
    }

    pub(super) fn push_key_index(&mut self, index: usize) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        cranos_runtime::openai_sse::push_u64_dec(&mut seg, index as u64);
        self.key_prefix.push(seg);
    }

    pub(super) fn pop_key_seg(&mut self) {
        if let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
    }

    pub(super) fn take_dep_scratch(&mut self) -> String {
        let mut out = core::mem::take(&mut self.dep_scratch);
        out.clear();
        out
    }

    pub(super) fn restore_dep_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.dep_scratch.capacity() {
            buf.clear();
            self.dep_scratch = buf;
        }
    }

    pub(super) fn take_auto_key_scratch(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    pub(super) fn take_scoped_key_scratch(&mut self, raw: &str) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_key_into(&mut out, &self.key_prefix, raw);
        out
    }

    pub(super) fn restore_key_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.key_scratch.capacity() {
            buf.clear();
            self.key_scratch = buf;
        }
    }

    pub(super) fn next_auto_key(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = String::with_capacity(kind.len() + 12 + self.key_prefix.len() * 8);
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    pub(super) fn push_key_str(&mut self, raw: &str) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(raw.len()));
        seg.clear();
        seg.push_str(raw);
        self.key_prefix.push(seg);
    }

    pub(super) fn push_key_i64(&mut self, value: i64) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        push_i64_dec(&mut seg, value);
        self.key_prefix.push(seg);
    }

    pub(super) fn take_scoped_i64_key_scratch(&mut self, value: i64) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        write_scoped_i64_key_into(&mut out, &self.key_prefix, value);
        out
    }

    pub(super) fn next_node_key(&mut self) -> u64 {
        compose_next_node_key(&mut self.node_seq, &self.key_prefix)
    }

    pub(super) fn push_mod(&mut self, m: Modifier) -> Val {
        let i = self.modifiers.len();
        self.modifiers.push(m);
        tag_id(TAG_MODIFIER, i)
    }

    pub(super) fn push_color(&mut self, c: Color) -> Val {
        let i = self.colors.len();
        self.colors.push(c);
        tag_id(TAG_COLOR, i)
    }

    pub(super) fn push_brush(&mut self, b: Brush) -> Val {
        let i = self.brushes.len();
        self.brushes.push(b);
        tag_id(TAG_BRUSH, i)
    }

    pub(super) fn push_style(&mut self, s: TextStyle) -> Val {
        let i = self.styles.len();
        self.styles.push(s);
        tag_id(TAG_STYLE, i)
    }

    pub(super) fn push_arr(&mut self, a: LinearArrangement) -> Val {
        let i = self.arrangements.len();
        self.arrangements.push(a);
        tag_id(TAG_ARRANGEMENT, i)
    }

    pub(super) fn push_align(&mut self, a: Alignment) -> Val {
        let i = self.alignments.len();
        self.alignments.push(a);
        tag_id(TAG_ALIGNMENT, i)
    }

    pub(super) fn push_spec(&mut self, s: AnimSpec) -> Val {
        let i = self.specs.len();
        self.specs.push(s);
        tag_id(TAG_SPEC, i)
    }

    pub(super) fn get_mod(&self, v: &Val) -> Option<Modifier> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_MODIFIER)
            .then(|| self.modifiers.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    pub(super) fn get_color(&self, v: &Val) -> Option<Color> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_COLOR)
            .then(|| self.colors.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(super) fn get_brush(&self, v: &Val) -> Option<Brush> {
        let id = v.as_opaque()?;
        if (id & TAG_MASK) == TAG_BRUSH {
            self.brushes.get((id & IDX_MASK) as usize).cloned()
        } else if (id & TAG_MASK) == TAG_COLOR {
            self.colors
                .get((id & IDX_MASK) as usize)
                .copied()
                .map(Brush::solid)
        } else {
            None
        }
    }

    pub(super) fn get_style(&self, v: &Val) -> Option<TextStyle> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_STYLE)
            .then(|| self.styles.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    pub(super) fn get_arr(&self, v: &Val) -> Option<LinearArrangement> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ARRANGEMENT)
            .then(|| self.arrangements.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(super) fn get_align(&self, v: &Val) -> Option<Alignment> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ALIGNMENT)
            .then(|| self.alignments.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(super) fn get_spec(&self, v: &Val) -> Option<AnimSpec> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_SPEC)
            .then(|| self.specs.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(super) fn get_color_list(&self, v: &Val) -> Result<Vec<Color>, String> {
        let Val::List(items) = v else {
            return Err(String::from("expected list of Color values"));
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(self.get_color(it).ok_or("list entry is not a Color")?);
        }
        if out.is_empty() {
            return Err(String::from("gradient color list cannot be empty"));
        }
        Ok(out)
    }

    pub(super) fn record_error(&mut self, err: String) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }
}

#[derive(Clone)]
pub(super) enum ScriptDrawOp {
    Content,
    Rect(Rect, Brush),
    RoundRect(Rect, f32, Brush),
    StrokeRect(Rect, f32, Brush),
    StrokeRoundRect(Rect, f32, f32, Brush),
    Circle(Point, f32, Brush),
    StrokeCircle(Point, f32, f32, Brush),
    Line(Point, Point, f32, Brush),
}

pub(super) fn replay_draw_ops(ops: &mut Vec<ScriptDrawOp>, scope: &mut dyn DrawScope) {
    for op in ops.drain(..) {
        match op {
            ScriptDrawOp::Content => scope.draw_content(),
            ScriptDrawOp::Rect(r, b) => scope.draw_rect_at(r, b),
            ScriptDrawOp::RoundRect(r, rad, b) => {
                scope.draw_round_rect_at(r, b, CornerRadii::uniform(rad));
            }
            ScriptDrawOp::StrokeRect(r, w, b) => scope.draw_rect_at_stroked(r, b, Stroke::new(w)),
            ScriptDrawOp::StrokeRoundRect(r, rad, w, b) => {
                scope.draw_round_rect_at_stroked(r, b, CornerRadii::uniform(rad), Stroke::new(w));
            }
            ScriptDrawOp::Circle(c, rad, b) => scope.draw_circle(b, c, rad),
            ScriptDrawOp::StrokeCircle(c, rad, w, b) => {
                scope.draw_circle_stroked(b, c, rad, Stroke::new(w));
            }
            ScriptDrawOp::Line(a, b, w, br) => scope.draw_line(br, a, b, Stroke::new(w)),
        }
    }
}

pub(super) fn val_display_str<'a>(val: &'a Val, scratch: &'a mut String) -> &'a str {
    match val {
        Val::Str(s) => s.as_str(),
        Val::Bool(b) => {
            if *b {
                "true"
            } else {
                "false"
            }
        }
        Val::Closure(_) => "<closure>",
        Val::Null => "null",
        other => {
            scratch.clear();
            other.write_display_into(scratch);
            scratch.as_str()
        }
    }
}

pub(super) fn parse_hex_color(raw: &str) -> Result<Color, String> {
    let [r, g, b, a] = parse_compose_hex_color(raw).map_err(String::from)?;
    Ok(color_rgba(r, g, b, a as f32 / 255.0))
}

pub(super) fn hsv_to_color(h: f32, s: f32, v: f32, a: f32) -> Color {
    let [r, g, b, al] = compose_hsv_to_rgba(h, s, v, a);
    Color::rgba(r, g, b, al)
}
