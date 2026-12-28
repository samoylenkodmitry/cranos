use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::compose_shell_files_hotpath::write_compose_cell_key_into;
use cranos_runtime::cranscript::{
    Val, format_cell_slot_key_stack, read_shared_state, write_shared_state,
};
use cranos_runtime::generated_app::{PreviewDiagnostic, StateValue};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;

use super::super::registry::HAS_ACTIVE_ANIMS;
use super::super::store::{
    AnimSpec, IDX_MASK, TAG_MASK, TAG_STATE, state_to_val, tag_id, val_to_state,
};
use super::backend::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(in super::super) fn read_shared_slot(&self, key: &str, default: Val) -> Val {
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

    pub(in super::super) fn write_shared_slot(&mut self, key: &str, val: Val) {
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

    pub(in super::super) fn frame_time_s(&self) -> f32 {
        match &self.backend {
            HostBackend::Live(live) => live.store.borrow().frame_time_s,
            HostBackend::Headless(h) => h.frame_time_s,
        }
    }

    pub(in super::super) fn state_get(&self, idx: usize) -> Val {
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

    pub(in super::super) fn state_set(&mut self, idx: usize, v: Val) {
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

    pub(in super::super) fn anim_value(&self, idx: usize) -> f64 {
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

    pub(in super::super) fn anim_target(&self, idx: usize) -> f64 {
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

    pub(in super::super) fn anim_running(&self, idx: usize) -> bool {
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

    pub(in super::super) fn anim_snap(&mut self, idx: usize, v: f32) {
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

    pub(in super::super) fn schedule_timer_ms(&mut self, ms: u64) -> Result<(), String> {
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

    pub(in super::super) fn anim_to(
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

    pub(in super::super) fn scroll_get(&self, idx: usize) -> Result<f64, String> {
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

    pub(in super::super) fn scroll_set(&mut self, idx: usize, px: f32) -> Result<(), String> {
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

    pub(in super::super) fn text_get(&self, idx: usize) -> Result<String, String> {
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

    pub(in super::super) fn text_set(&mut self, idx: usize, txt: String) -> Result<(), String> {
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

    pub(in super::super) fn lookup_remember(&mut self, k: &str) -> Option<Val> {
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

    pub(in super::super) fn store_remember(&mut self, k: String, val: Val) {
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
}
