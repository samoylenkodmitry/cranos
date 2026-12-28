//! Shared UI callbacks, top-level popover/banner window frames, and front-window resolution.

use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_shell::controls::panel;
use cranos_shell::edge;
use cranos_shell::menu::{Menu, MenuItem, menu_height, menu_width};
use cranos_ui_host::shell_model::place_menu_popover;
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use super::menus::window_name;
use crate::desktop::{AppId, DesktopState};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiShared};

pub type Shared = Rc<RefCell<UiShared>>;

/// Space between the menu bar and a popover, and between a popover and the screen edge.
/// Callback that closes the open menu and queues one action.
pub fn act(shared: &Shared, action: UiAction) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        s.actions.push(action.clone());
        s.notify();
    }
}

/// Callback that closes the open menu and changes the desktop state.
pub fn change(shared: &Shared, run: impl Fn(&mut DesktopState) + 'static) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        run(&mut s.desktop);
        s.notify();
    }
}

pub fn open_settings(shared: &Shared, tab: SystemTab) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        crate::system_ui::select_tab(&mut s, tab);
        s.actions.push(UiAction::WinOpen(AppId::Triage));
        s.desktop.close_popovers();
        s.notify();
    }
}

/// Window over the desktop with the shape of a panel.
#[composable]
pub fn Popover(name: &'static str, place: Rect, content: impl Fn() + 'static) {
    let level = WindowLevel::AlwaysOnTop;
    let config = WindowConfig::borderless(name, place.width, place.height)
        .with_position(place.x, place.y)
        .with_shadow(true)
        .with_level(level);
    let frame = Modifier::empty()
        .window(config)
        .size_points(place.width, place.height);
    Box(
        panel(frame, edge::corner(true, level, place.height)),
        BoxSpec::default(),
        move || content(),
    );
}

/// Panel that shows a message and never takes the keyboard.
#[composable]
pub fn Banner(name: String, place: Rect, content: impl Fn() + 'static) {
    let level = WindowLevel::Overlay;
    let config = WindowConfig::borderless(name, place.width, place.height)
        .with_position(place.x, place.y)
        .with_shadow(true)
        .with_level(level)
        .with_focus(WindowFocus::Never);
    let frame = Modifier::empty()
        .window(config)
        .size_points(place.width, place.height);
    Box(
        panel(frame, edge::corner(true, level, place.height)),
        BoxSpec::default(),
        move || content(),
    );
}

/// Menu with its left edge at `x`, inside the screen.
#[composable]
pub fn MenuPopover(name: &'static str, x: f32, y: f32, screen: Size, items: Vec<MenuItem>) {
    let p = place_menu_popover(
        x,
        y,
        screen.width,
        screen.height,
        menu_width(&items),
        menu_height(&items),
    );
    let place = Rect {
        x: p.x,
        y: p.y,
        width: p.width,
        height: p.height,
    };
    Popover(name, place, move || Menu(items.clone()));
}

pub(super) enum Front<'a> {
    Desktop,
    Builtin(AppId),
    Guest(HostWindowId, String),
    Native(&'a str),
}

impl<'a> Front<'a> {
    pub(super) fn of(s: &'a UiShared) -> Self {
        let d = &s.desktop;
        let guest = d
            .active_native_window
            .and_then(crate::live_window::v2_host_id_for_state)
            .and_then(|host| Some((host, crate::live_window::v2_app_label(host)?.0)));
        if let Some((host, label)) = guest {
            return Self::Guest(host, label);
        }
        let top_builtin = d
            .active_native_window
            .is_none_or(|state| crate::desktop_apps::builtin_app_of(state).is_some());
        match (top_builtin, d.active_native_title.as_deref(), d.focused()) {
            (false, Some(title), _) if !title.is_empty() => Self::Native(title),
            (_, _, Some(id)) => Self::Builtin(id),
            _ => Self::Desktop,
        }
    }

    pub(super) fn guest_window(&self) -> Option<HostWindowId> {
        match self {
            Self::Guest(host, _) => Some(*host),
            _ => None,
        }
    }

    pub(super) fn name_cow(&self) -> Cow<'_, str> {
        match self {
            Self::Desktop => Cow::Borrowed("Desktop"),
            Self::Builtin(AppId::Guest) => Cow::Owned(window_name(AppId::Guest)),
            Self::Builtin(id) => Cow::Borrowed(id.name()),
            Self::Guest(_, name) => Cow::Borrowed(name.as_str()),
            Self::Native(name) => Cow::Borrowed(*name),
        }
    }
}
