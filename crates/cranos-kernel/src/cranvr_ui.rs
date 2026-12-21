//! Standalone CranVR native application window (`AppId::CranVr`).
//!
//! Embeds the exact same `cranvr_menu_ui::CranvrApp` Cranpose application used by
//! macOS `cranvr-app` via a thin [`CranvrUiHost`] adapter with [`UiCapabilities::cranos()`].
//! Zero CranOS-hardcoded pages, games, settings, or widgets live here.

use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranpose::prelude::*;
use cranvr_common::menu::Request;
use cranvr_menu_ui::{ControlsChange, CranvrApp, CranvrUiHost, UiCapabilities, UiHost, UiState};

use crate::ui::{UiAction, UiShared};
use crate::vr_host::{self, LocalVrMenuSnapshot};

struct CranOsVrUiHost {
    snap: Rc<LocalVrMenuSnapshot>,
    shared: Rc<RefCell<UiShared>>,
}

impl CranvrUiHost for CranOsVrUiHost {
    fn capabilities(&self) -> UiCapabilities {
        UiCapabilities::cranos()
    }

    fn state(&self) -> UiState {
        self.snap.ui_state.clone()
    }

    fn on_request(&self, request: Request) {
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::VrMenuRequest(request));
    }

    fn on_toggle_game_options(&self, program: String) {
        vr_host::toggle_local_game_options(program);
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::RefreshVrMenu);
    }

    fn on_pairing(&self, _key: String, allow: bool) {
        if let Some(note) = vr_host::respond_local_pairing(allow) {
            let mut sh = self.shared.borrow_mut();
            sh.desktop.show_toast(note, crate::cpu::now_nanos());
        }
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::RefreshVrMenu);
    }

    fn on_open_headset_menu(&self) {
        vr_host::open_local_headset_menu();
    }

    fn on_toggle_recording(&self, _recording_microphone: bool) {
        vr_host::trigger_local_recording();
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::RefreshVrMenu);
    }

    fn on_take_screenshot(&self) {
        vr_host::trigger_local_screenshot();
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::RefreshVrMenu);
    }

    fn on_controls(&self, change: ControlsChange) {
        vr_host::apply_local_controls(change);
        self.shared
            .borrow_mut()
            .actions
            .push(UiAction::RefreshVrMenu);
    }
}

#[composable(no_skip)]
pub fn CranVrWindowView(
    snap: Rc<LocalVrMenuSnapshot>,
    _active_page_id: String,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let host = UiHost::new(CranOsVrUiHost { snap, shared });
    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding(8.0),
        ColumnSpec::default(),
        move || {
            CranvrApp(host.clone());
        },
    );
}
