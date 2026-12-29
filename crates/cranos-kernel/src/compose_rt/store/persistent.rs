use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranpose::{TextFieldState, prelude::*};

use crate::cpu;
use cranos_runtime::cranscript::{ScriptProgram, Val};
use cranos_runtime::generated_app::AppStateSnapshot;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::ComposeSlotIndex;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::ComposeSnapshotHasher;

use super::anim::AnimTrack;
use super::values::{
    IDX_MASK, TAG_MASK, TAG_SCROLL, TAG_STATE, TAG_TEXT_STATE, state_to_val, tag_id, val_to_state,
};

pub(in crate::compose_rt) struct PersistentStore {
    pub(in crate::compose_rt) bound_name: String,
    pub(in crate::compose_rt) revision: u64,
    pub(in crate::compose_rt) state_gen: u64,
    pub(in crate::compose_rt) program: Option<Arc<ScriptProgram>>,
    pub(in crate::compose_rt) last_error: Option<String>,
    pub(in crate::compose_rt) start_ns: u64,
    pub(in crate::compose_rt) last_frame_ns: u64,
    pub(in crate::compose_rt) frame_time_s: f32,
    pub(in crate::compose_rt) remembers: Vec<(String, Val)>,
    pub(in crate::compose_rt) remember_index: ComposeSlotIndex,
    pub(in crate::compose_rt) effects: Vec<(String, String)>,
    pub(in crate::compose_rt) effect_index: ComposeSlotIndex,
    pub(in crate::compose_rt) states: Vec<Val>,
    pub(in crate::compose_rt) anims: Vec<AnimTrack>,
    pub(in crate::compose_rt) color_anims: Vec<(String, [AnimTrack; 4])>,
    pub(in crate::compose_rt) color_anim_index: ComposeSlotIndex,
    pub(in crate::compose_rt) scrolls: Vec<ScrollState>,
    pub(in crate::compose_rt) text_states: Vec<TextFieldState>,
    pub(in crate::compose_rt) last_synced_fingerprint: Option<u64>,
}

fn hash_val_for_snapshot(h: &mut ComposeSnapshotHasher, v: &Val) {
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
    pub(in crate::compose_rt) fn new() -> Self {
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

    pub(in crate::compose_rt) fn snapshot_fingerprint(&self, schema_version: u64) -> u64 {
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

    pub(in crate::compose_rt) fn export_snapshot_if_dirty(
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

    pub(in crate::compose_rt) fn export_snapshot(&self, schema_version: u64) -> AppStateSnapshot {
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

    pub(in crate::compose_rt) fn hydrate_from(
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

    pub(in crate::compose_rt) fn advance_clock(&mut self) -> bool {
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

    pub(in crate::compose_rt) fn push_remember_indexed(&mut self, key: String, val: Val) {
        let idx = self.remembers.len();
        self.remembers.push((key, val));
        let remembers = &self.remembers;
        self.remember_index
            .insert_index(idx, |i| remembers[i].0.as_str());
    }

    pub(in crate::compose_rt) fn find_remember(&self, key: &str) -> Option<Val> {
        let remembers = &self.remembers;
        self.remember_index
            .lookup(key, |i| remembers[i].0.as_str())
            .map(|i| remembers[i].1.clone())
    }

    pub(in crate::compose_rt) fn put_remember(&mut self, key: String, val: Val) {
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
