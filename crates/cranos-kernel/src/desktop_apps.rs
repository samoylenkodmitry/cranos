//! Windows of the built-in apps: their state, their title bar and their size.

use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_shell::chrome::{
    Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface,
};
use cranos_shell::controls::{Action, IconButton};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{canvas, palette};
use cranpose::{WindowModifierExt, key, prelude::*, rememberWindowStateAt};
use cranpose_ui::{Point, Size};

use crate::app_window::on_double_press;
use crate::desktop::{APP_COUNT, AppId, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H, TOP_BAR_H, WinRect};
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    is_guest_surface_current, logical_cursor_for_snap, titlebar_inset_for_guest, window_is_movable,
};

static BUILTIN_WINDOW_STATES: SpinMutex<[Option<cranpose::WindowState>; APP_COUNT]> =
    SpinMutex::new([None; APP_COUNT]);

pub fn bind_builtin_window_state(id: AppId, state: cranpose::WindowState) {
    BUILTIN_WINDOW_STATES.lock()[id.index()] = Some(state);
    if id == AppId::Guest {
        crate::live_window::bind_dedicated_guest_window_state(state);
    }
}

pub fn builtin_window_state(id: AppId) -> Option<cranpose::WindowState> {
    BUILTIN_WINDOW_STATES.lock()[id.index()]
}

/// The built-in app that shows a window with this state.
pub fn builtin_app_of(state: cranpose::WindowState) -> Option<AppId> {
    let states = BUILTIN_WINDOW_STATES.lock();
    crate::desktop::ALL_APPS
        .iter()
        .copied()
        .find(|id| states[id.index()] == Some(state))
}

pub fn is_builtin_window_state(id: AppId, state: cranpose::WindowState) -> bool {
    BUILTIN_WINDOW_STATES.lock()[id.index()] == Some(state)
}

fn title_drag(
    id: AppId,
    movable: bool,
    floating: bool,
    dragging: MutableState<bool>,
    current: impl Fn() -> bool + Copy + 'static,
    shared: &Rc<RefCell<UiShared>>,
) -> Modifier {
    let mut drag = Modifier::empty();
    if movable {
        let shared = Rc::clone(shared);
        drag = drag.window_drag_area(
            move || dragging.set(true),
            move || {
                dragging.set(false);
                if !current() {
                    return;
                }
                let mut s = shared.borrow_mut();
                if let Some(zone) = s.desktop.snap_preview.take() {
                    s.desktop.snap_window(id, zone);
                    s.notify();
                }
            },
        );
    }
    if floating {
        let shared = Rc::clone(shared);
        let zoom = move || {
            if current() {
                shared.borrow_mut().actions.push(UiAction::WinMaximize(id));
            }
        };
        drag = on_double_press(drag, id.index() as u64, Rc::new(zoom));
    }
    drag
}

/// Brings a window to the front when the user presses a button over it.
pub fn focus_on_press(
    key: impl PartialEq + core::hash::Hash + 'static,
    focus: impl Fn() -> bool + 'static,
) -> Modifier {
    let focus = Rc::new(focus);
    Modifier::empty().pointer_input(key, move |scope| {
        let focus = Rc::clone(&focus);
        async move {
            scope
                .await_pointer_event_scope(|events| async move {
                    loop {
                        let ev = events.await_pointer_event().await;
                        let pressed = matches!(
                            ev.kind,
                            PointerEventKind::Down | PointerEventKind::ButtonDown(_)
                        );
                        if pressed && !focus() {
                            break;
                        }
                    }
                })
                .await;
        }
    })
}

#[composable(no_skip)]
fn GuestControls(surface: Option<u64>, shared: &Rc<RefCell<UiShared>>) {
    // Another session can be active before this title bar draws again.
    let binding =
        crate::live_window::common_binding().filter(|binding| Some(binding.surface) == surface);
    if let Some(binding) = binding {
        let clip = crate::clipboard::ui_snapshot(Some(binding));
        let (needs, shown) = (clip.focused_needs_approval, clip.current_gen);
        let shared = Rc::clone(shared);
        IconButton(
            "guest:paste".into(),
            "Paste Clip".into(),
            Symbol::Clipboard,
            needs,
            true,
            move || {
                shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::ApproveClipboard(binding, shown));
            },
        );
    }
    if let Some(from) = surface
        && crate::live_window::has_common_app()
    {
        let shared = Rc::clone(shared);
        IconButton(
            "guest:apps".into(),
            "Apps".into(),
            Symbol::Grid,
            false,
            true,
            move || {
                shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::SelectGuest(from, 0));
            },
        );
    }
}

/// Window of a built-in app: surface, title bar with its controls, and the content.
#[expect(
    clippy::too_many_arguments,
    reason = "Cranpose composable parameters are called from ui.rs"
)]
#[composable(no_skip)]
pub fn WindowFrame(
    id: AppId,
    rect: WinRect,
    subtitle: String,
    focused: bool,
    floating: bool,
    maximized: bool,
    shared: Rc<RefCell<UiShared>>,
    content: impl Fn() + 'static,
) {
    let win_state = rememberWindowStateAt(rect.x, TOP_BAR_H + rect.y, rect.w, rect.h);
    bind_builtin_window_state(id, win_state);
    let layout_rev = shared.borrow().desktop.layout_rev;
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(rect.x, TOP_BAR_H + rect.y)));
        win_state.set_size(Size::new(rect.w, rect.h));
    }
    let dragging = cranpose::rememberMutableStateOf(|| false);

    let surface = (id == AppId::Guest).then(crate::live_window::common_surface);
    let current = move || is_guest_surface_current(surface, crate::live_window::common_surface());
    let page = id == AppId::Guest && crate::live_window::common_window_name().is_none();
    let close = move || {
        surface
            .filter(|_| !page)
            .map_or(UiAction::WinClose(id), UiAction::CloseGuest)
    };
    let movable = window_is_movable(floating, maximized);

    let (moved, resized, closed) = (Rc::clone(&shared), Rc::clone(&shared), Rc::clone(&shared));
    let setup = WindowSetup::new(move |config| {
        let (moved, resized, closed) = (Rc::clone(&moved), Rc::clone(&resized), Rc::clone(&closed));
        config
            .with_shadow(!maximized)
            .with_resizable(movable)
            .with_min_size(MIN_WIN_W, MIN_WIN_H)
            .on_moved(move |sx, sy| {
                if !current() {
                    return;
                }
                let mut s = moved.borrow_mut();
                // The host moves the finished picture of the window. Only a change of the snap
                // preview composes the desktop.
                let _ = s.desktop.sync_window_moved(id, sx, sy);
                if dragging.get_non_reactive() {
                    let (cx, cy) = crate::fb::live_cursor_pos();
                    let (sw, _) = crate::fb::screen_dims();
                    let (lx, ly) = logical_cursor_for_snap(cx, cy, sw, s.desktop.screen_w);
                    let zone = s.desktop.snap_zone_for(lx, ly);
                    if s.desktop.snap_preview != zone {
                        s.desktop.snap_preview = zone;
                        s.notify();
                    }
                }
            })
            .on_resized(move |w, h| {
                if current() {
                    let mut s = resized.borrow_mut();
                    if s.desktop.sync_window_resized(id, w, h) {
                        s.notify();
                    }
                }
            })
            .on_close_requested(move || closed.borrow_mut().actions.push(close()))
    });

    let push = |action: Rc<dyn Fn() -> Option<UiAction>>| {
        let shared = Rc::clone(&shared);
        Some(Action::new(move || {
            if let Some(action) = action() {
                shared.borrow_mut().actions.push(action);
            }
        }))
    };
    let active = shared.borrow().desktop.shows_active(win_state, focused);
    let bar = Some(Bar {
        title: crate::shell_ui::window_name(id),
        detail: subtitle,
        active,
        maximized,
        actions: LightActions {
            close: push(Rc::new(move || Some(close()))),
            minimize: push(Rc::new(move || {
                current().then_some(UiAction::WinMinimize(id))
            })),
            zoom: push(Rc::new(move || {
                current().then_some(UiAction::WinMaximize(id))
            })),
        },
        drag: title_drag(id, movable, floating, dragging, current, &shared),
        inset: titlebar_inset_for_guest(id == AppId::Guest),
    });
    let fill = match id {
        AppId::Guest => palette().content,
        // Its cards and texts have fixed colors for a dark background.
        AppId::CranVr => canvas(),
        _ => palette().window,
    };
    let content = Rc::new(content);
    let body = Action::new(move || {
        let focus = Rc::clone(&shared);
        let focus = focus_on_press(("win_focus", id), move || {
            if !current() {
                return false;
            }
            let mut s = focus.borrow_mut();
            if s.desktop.focus_and_dismiss_popovers(id) {
                s.notify();
            }
            true
        });
        let controls = Rc::clone(&shared);
        let content = Rc::clone(&content);
        let bar = bar.clone();
        // The common window stays when another guest takes it over. Its handlers belong to one guest.
        key(surface, move || {
            FramedBody(
                TITLE_BAR_H,
                bar,
                fill,
                focus,
                move || {
                    if id == AppId::Guest {
                        GuestControls(surface, &controls);
                    }
                },
                move || {
                    let content = Rc::clone(&content);
                    cranpose_ui::widgets::PopupHost(move || content());
                },
            );
        });
        if movable {
            ResizeEdges(win_state);
        }
    });
    WindowSurface(String::from(id.title()), win_state, setup, body);
}
