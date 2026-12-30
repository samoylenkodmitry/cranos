use alloc::string::String;

use super::super::backend::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(in crate::compose_rt) fn scroll_get(&self, idx: usize) -> Result<f64, String> {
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

    pub(in crate::compose_rt) fn scroll_set(&mut self, idx: usize, px: f32) -> Result<(), String> {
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

    pub(in crate::compose_rt) fn text_get(&self, idx: usize) -> Result<String, String> {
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

    pub(in crate::compose_rt) fn text_set(
        &mut self,
        idx: usize,
        txt: String,
    ) -> Result<(), String> {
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
}
