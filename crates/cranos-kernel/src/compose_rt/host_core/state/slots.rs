use alloc::string::String;

use cranos_runtime::compose_shell_files_hotpath::write_compose_cell_key_into;
use cranos_runtime::cranscript::{Val, read_shared_state, write_shared_state};
use cranos_runtime::generated_app::StateValue;

use super::super::super::store::{
    IDX_MASK, TAG_MASK, TAG_STATE, state_to_val, tag_id, val_to_state,
};
use super::super::backend::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(in crate::compose_rt) fn read_shared_slot(&self, key: &str, default: Val) -> Val {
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

    pub(in crate::compose_rt) fn write_shared_slot(&mut self, key: &str, val: Val) {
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

    pub(in crate::compose_rt) fn frame_time_s(&self) -> f32 {
        match &self.backend {
            HostBackend::Live(live) => live.store.borrow().frame_time_s,
            HostBackend::Headless(h) => h.frame_time_s,
        }
    }

    pub(in crate::compose_rt) fn state_get(&self, idx: usize) -> Val {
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

    pub(in crate::compose_rt) fn state_set(&mut self, idx: usize, v: Val) {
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
}
