use core::sync::atomic::Ordering;

use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::guest_keyboard::Event;
use cranos_runtime::linux_app;
use cranos_runtime::silence;
use cranos_runtime::surface::{Binding, FOCUS};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_numbered_label_into;
use cranos_runtime::window_protocol_v2::SCALE_1X_MILLI;

use crate::cpu;
use crate::sync::SpinMutexGuard;

use super::super::*;

pub(in crate::live_window) fn windows() -> SpinMutexGuard<'static, Windows> {
    WINDOWS.lock()
}

/// Tells before the start of a guest if its window can open now.
pub fn place_for_guest() -> Result<(), &'static str> {
    windows().place(true, false)
}

impl Window {
    pub(in crate::live_window) fn label(&self, catalog: &[linux_app::Entry]) -> String {
        if self.channel.id.instance == 0 {
            return String::from("Remote display");
        }
        self.shared_title
            .clone()
            .or_else(|| {
                self.app
                    .and_then(|idx| catalog.get(idx))
                    .map(|e| e.label.clone())
            })
            .unwrap_or_else(|| {
                let mut s = String::with_capacity(24);
                write_numbered_label_into(&mut s, "Container #", self.channel.id.surface);
                s
            })
    }

    pub(in crate::live_window) fn pictures_drawn(&self) -> u64 {
        self.channel.frames + self.pictures
    }

    pub(in crate::live_window) fn has_shown(&self) -> bool {
        self.channel.frames > 0 || self.asked_windows().next().is_some()
    }

    pub(in crate::live_window) fn is_open(&self) -> bool {
        match self.asks {
            Asks::Nothing => self.channel.frames > 0,
            Asks::EachWindow => self.asked_windows().next().is_some(),
            Asks::AllAtOnce { windows } => windows > 0,
        }
    }

    pub(in crate::live_window) fn sight(&self) -> silence::Sight {
        silence::Sight {
            counted: self.asks != Asks::Nothing,
            open: self.is_open()
                || self.bare
                || self.v2.windows().iter().any(|window| window.is_open()),
            drew: self.pictures_drawn() > 0,
            back_ns: self
                .woke_ns
                .map(|woke| cpu::now_nanos().saturating_sub(woke)),
        }
    }

    pub(in crate::live_window) fn asked_windows(&self) -> impl Iterator<Item = HostWindowId> + '_ {
        self.v2
            .windows()
            .iter()
            .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
            .map(|w| w.host_id)
    }

    pub(in crate::live_window) fn is_app_window(&self) -> bool {
        self.app.is_some() || self.shared_title.is_some()
    }

    pub(in crate::live_window) fn uses_common_window(&self, recovery: Option<Binding>) -> bool {
        let without_window =
            !self.hides_screen && !self.v2.windows().iter().any(|window| window.is_open());
        without_window || recovery == Some(self.channel.id)
    }

    pub(in crate::live_window) fn note_person(&mut self, window: Option<HostWindowId>) {
        let launch_id = window
            .and_then(|w| self.v2.by_host_id(w))
            .map_or(0, |w| w.launch_id);
        self.person_input = Some(PersonInput {
            at_ns: cpu::now_nanos(),
            launch_id,
        });
    }

    pub(in crate::live_window) fn focus(&mut self, focused: bool, now: u64) {
        if self.focused == focused {
            return;
        }
        self.focused = focused;
        if focused {
            self.show_layouts(now);
        } else {
            self.keys.blur();
            self.pressed_buttons = 0;
        }
        let id = self.channel.id;
        if id.instance != 0 {
            self.channel.push(id, FOCUS, focused as u32, 0, now);
        }
    }

    pub(in crate::live_window) fn show_layouts(&mut self, now: u64) {
        let id = self.channel.id;
        if id.instance != 0
            && let Some((kind, a, b)) = self.keys.focus(&crate::input::layouts())
        {
            self.channel.push(id, kind, a, b, now);
        }
    }

    pub(in crate::live_window) fn hold_modifiers(&mut self, pointer: bool) -> bool {
        let (id, now) = (self.channel.id, cpu::now_nanos());
        let events = self.keys.hold(crate::input::held_modifiers(), pointer);
        for &(kind, a, b) in &events {
            self.channel.push(id, kind, a, b, now);
        }
        !events.is_empty()
    }

    pub(in crate::live_window) fn push_v2_keys(
        &mut self,
        host_id: HostWindowId,
        events: impl IntoIterator<Item = Event>,
    ) {
        for (kind, a, b) in events {
            let _ = self.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, 0);
        }
    }
}

impl Windows {
    pub(in crate::live_window) fn place(
        &self,
        shares: bool,
        hidden: bool,
    ) -> Result<(), &'static str> {
        let alone = !hidden && self.items.iter().any(|w| !w.is_app_window() || !shares);
        cranos_runtime::guest_room::window_place(
            self.items.len() + self.hidden.len(),
            crate::tools::APP_SLOTS,
            alone,
        )
    }

    pub(in crate::live_window) fn publish_hidden(&self) {
        for (i, hidden) in HIDDEN.iter().enumerate() {
            hidden.store(
                self.hidden.get(i).map_or(0, |w| w.channel.id.surface),
                Ordering::Release,
            );
        }
    }

    pub(in crate::live_window) fn find(&mut self, id: Binding) -> Option<&mut Window> {
        self.items
            .iter_mut()
            .chain(&mut self.hidden)
            .find(|w| w.channel.id == id)
    }

    pub(in crate::live_window) fn focus_only(&mut self, id: Option<Binding>) {
        let now = cpu::now_nanos();
        for w in &mut self.items {
            w.focus(Some(w.channel.id) == id, now);
        }
    }

    pub(in crate::live_window) fn blur(&mut self) {
        self.focus_only(None);
    }

    pub(in crate::live_window) fn use_guest(&mut self, id: Binding) {
        if let Some(at) = self.items.iter().position(|w| w.channel.id == id) {
            let used = self.items.remove(at);
            self.items.push(used);
        }
    }

    pub(in crate::live_window) fn bring_to_front(&mut self, at: usize) {
        let mut next = self.items.remove(at);
        self.blur();
        next.leaves = false;
        next.opening = true;
        if next.uses_common_window(crate::win_agent_host::recovery_desktop_binding()) {
            self.menu = false;
        }
        self.items.push(next);
    }

    pub(in crate::live_window) fn commons(&self) -> impl DoubleEndedIterator<Item = &Window> {
        let recovery = crate::win_agent_host::recovery_desktop_binding();
        self.items
            .iter()
            .filter(move |w| w.uses_common_window(recovery) && !w.leaves)
    }

    pub(in crate::live_window) fn common(&self) -> Option<&Window> {
        self.commons().next_back()
    }

    pub(in crate::live_window) fn common_mut(&mut self) -> Option<&mut Window> {
        let id = self.common()?.channel.id;
        self.find(id)
    }

    pub(in crate::live_window) fn shown_guest(&self) -> Option<&Window> {
        self.common().filter(|_| !self.menu)
    }
}
