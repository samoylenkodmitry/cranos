use alloc::string::String;

use cranpose::prelude::*;

use cranos_runtime::cranscript::Val;
use cranos_runtime::generated_app::StateValue;

use crate::compose_rt::host_core::{ComposeHost, HostBackend, take_arg_display};
use crate::compose_rt::store::{TAG_SCROLL, TAG_STATE, TAG_TEXT_STATE, tag_id, val_to_state};

impl ComposeHost<'_> {
    pub(in crate::compose_rt::host_builtins) fn builtin_mutable_state(
        &mut self,
        args: &mut [Val],
    ) -> Result<Val, String> {
        let init = args
            .first_mut()
            .map(|v| core::mem::replace(v, Val::Null))
            .unwrap_or(Val::Null);
        let handle = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let idx = st.states.len();
                st.states.push(init);
                tag_id(TAG_STATE, idx)
            }
            HostBackend::Headless(h) => {
                let idx = h.cells.len();
                h.cells.push((
                    String::new(),
                    val_to_state(&init).unwrap_or(StateValue::Null),
                ));
                tag_id(TAG_STATE, idx)
            }
        };
        Ok(handle)
    }

    pub(in crate::compose_rt::host_builtins) fn builtin_remember_scroll_state(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
        let k_buf = match args.first() {
            Some(Val::Str(s)) => self.arena.borrow_mut().take_scoped_key_scratch(s),
            Some(v) => self
                .arena
                .borrow_mut()
                .take_scoped_key_scratch(&v.to_display()),
            None => self.arena.borrow_mut().take_auto_key_scratch("scr"),
        };
        if let Some(existing) = self.lookup_remember(&k_buf) {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            Ok(existing)
        } else {
            let k = String::from(k_buf.as_str());
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            let handle = match &mut self.backend {
                HostBackend::Live(live) => {
                    let s = ScrollState::new(0.0);
                    let mut st = live.store.borrow_mut();
                    let idx = st.scrolls.len();
                    st.scrolls.push(s);
                    let h = tag_id(TAG_SCROLL, idx);
                    st.put_remember(k, h.clone());
                    h
                }
                HostBackend::Headless(h) => {
                    if h.snap.scroll(&k).is_none() {
                        h.snap.set_scroll(k.clone(), 0.0);
                    }
                    let idx = h.scroll_keys.len();
                    h.scroll_keys.push(k.clone());
                    let handle = tag_id(TAG_SCROLL, idx);
                    h.remembers.push((k, handle.clone()));
                    handle
                }
            };
            Ok(handle)
        }
    }

    pub(in crate::compose_rt::host_builtins) fn builtin_remember_text_state(
        &mut self,
        args: &mut [Val],
    ) -> Result<Val, String> {
        let has_explicit_key = args.len() >= 2;
        let k_buf = if has_explicit_key {
            match &args[0] {
                Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                other => self
                    .arena
                    .borrow_mut()
                    .take_scoped_key_scratch(&other.to_display()),
            }
        } else {
            self.arena.borrow_mut().take_auto_key_scratch("txt")
        };
        if let Some(existing) = self.lookup_remember(&k_buf) {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            Ok(existing)
        } else {
            let k = String::from(k_buf.as_str());
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            let initial = take_arg_display(args, usize::from(has_explicit_key)).unwrap_or_default();
            let handle = match &mut self.backend {
                HostBackend::Live(live) => {
                    let ts = TextFieldState::new(initial);
                    let mut st = live.store.borrow_mut();
                    let idx = st.text_states.len();
                    st.text_states.push(ts);
                    let h = tag_id(TAG_TEXT_STATE, idx);
                    st.put_remember(k, h.clone());
                    h
                }
                HostBackend::Headless(h) => {
                    if h.snap.text(&k).is_none() {
                        h.snap.set_text(k.clone(), initial);
                    }
                    let idx = h.text_keys.len();
                    h.text_keys.push(k.clone());
                    let handle = tag_id(TAG_TEXT_STATE, idx);
                    h.remembers.push((k, handle.clone()));
                    handle
                }
            };
            Ok(handle)
        }
    }
}
