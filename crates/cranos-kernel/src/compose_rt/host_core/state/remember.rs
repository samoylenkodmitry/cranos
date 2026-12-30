use alloc::string::String;

use cranos_runtime::compose_shell_files_hotpath::write_compose_cell_key_into;
use cranos_runtime::cranscript::{Val, format_cell_slot_key_stack};
use cranos_runtime::generated_app::StateValue;

use super::super::super::store::{
    IDX_MASK, TAG_MASK, TAG_STATE, state_to_val, tag_id, val_to_state,
};
use super::super::backend::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(in crate::compose_rt) fn lookup_remember(&mut self, k: &str) -> Option<Val> {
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

    pub(in crate::compose_rt) fn store_remember(&mut self, k: String, val: Val) {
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
