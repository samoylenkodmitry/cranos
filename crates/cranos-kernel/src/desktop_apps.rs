//! Native Cranpose application window contents for the CranOS Desktop Environment:
//! - Reusable window chrome (`WindowChrome`) & compact controls (`DeBtn`, `DeChip`, `DeInput`).
//! - `KiwixView`: offline OpenZIM archive browser, Xapian Glass search, and Markdown reader.
//! - `FilesView`: unified ext4 / NTFS / ESP / RAM explorer + RAM BM25 & trigram search.
//! - `WebView`: pure-Rust verified TLS 1.3 web search & URL Markdown reader.
//! - `TerminalView`: interactive CranScript, Ring-3 x86_64 sandbox, and tool console.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_shell::chrome::{Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface};
use cranos_shell::controls::{Action, IconButton};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::palette;
use cranpose::{
    CornerRadii, Stroke, WindowModifierExt, prelude::*, rememberWindowStateAt, text::TextUnit,
};
use cranpose_foundation::PointerButton;
use cranpose_ui::{Point, Rect, Size};

use crate::desktop::{
    APP_COUNT, AppId, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H, TOP_BAR_H, WinRect,
};
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};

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
    crate::desktop::ALL_APPS.iter().copied().find(|id| states[id.index()] == Some(state))
}

pub fn is_builtin_window_state(id: AppId, state: cranpose::WindowState) -> bool {
    BUILTIN_WINDOW_STATES.lock()[id.index()] == Some(state)
}

pub fn de_txt(color: Color, size: f32) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            ..SpanStyle::default()
        },
        ..TextStyle::default()
    }
}

#[composable]
pub fn DePill(label: String, bg: Color, fg: Color) {
    Box(
        Modifier::empty()
            .background(bg)
            .rounded_corners(99.0)
            .border(
                1.0,
                Color::from_rgb_u8(255, 255, 255).with_alpha(0.12),
                RoundedCornerShape::uniform(99.0),
            )
            .padding_symmetric(9.0, 3.0),
        BoxSpec::default(),
        move || {
            Text(label.clone(), Modifier::empty(), de_txt(fg, 11.2));
        },
    );
}

#[composable]
pub fn DeBtn(label: String, bg: Color, fg: Color, on_click: impl FnMut() + 'static) {
    DeTagBtn(String::new(), label, bg, fg, on_click);
}

/// `DeBtn` with a stable name in `GET /desktop/controls`.
#[composable]
pub fn DeTagBtn(
    tag: String,
    label: String,
    bg: Color,
    fg: Color,
    on_click: impl FnMut() + 'static,
) {
    let name = if tag.is_empty() { Modifier::empty() } else { Modifier::empty().test_tag(tag) };
    Button(
        name.background(bg)
            .rounded_corners(8.0)
            .border(
                1.0,
                Color::from_rgb_u8(255, 255, 255).with_alpha(0.14),
                RoundedCornerShape::uniform(8.0),
            )
            .padding_symmetric(10.0, 5.5),
        ButtonSpec::default(),
        on_click,
        move || {
            Text(label.clone(), Modifier::empty(), de_txt(fg, 12.0));
        },
    );
}

#[composable]
pub fn DeChip(label: String, active: bool, accent: Color, on_click: impl FnMut() + 'static) {
    let bg = if active {
        accent.with_alpha(0.24)
    } else {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.07)
    };
    let border = if active {
        accent.with_alpha(0.85)
    } else {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.14)
    };
    let fg = if active {
        Color::from_rgb_u8(245, 248, 255)
    } else {
        Color::from_rgb_u8(184, 198, 220)
    };
    Button(
        Modifier::empty()
            .background(bg)
            .rounded_corners(99.0)
            .border(1.0, border, RoundedCornerShape::uniform(99.0))
            .padding_symmetric(9.0, 4.0),
        ButtonSpec::default(),
        on_click,
        move || {
            Text(label.clone(), Modifier::empty(), de_txt(fg, 11.5));
        },
    );
}

#[composable]
pub fn DeCheckbox(
    label: String,
    checked: bool,
    accent: Color,
    on_toggle: impl FnMut() + 'static,
) {
    let bg = if checked {
        accent.with_alpha(0.16)
    } else {
        Color::from_rgb_u8(18, 27, 43)
    };
    let border = if checked {
        accent.with_alpha(0.75)
    } else {
        Color::from_rgb_u8(44, 59, 86)
    };
    let fg = if checked {
        Color::from_rgb_u8(238, 244, 252)
    } else {
        Color::from_rgb_u8(168, 184, 208)
    };
    Button(
        Modifier::empty()
            .background(bg)
            .rounded_corners(6.0)
            .border(1.0, border, RoundedCornerShape::uniform(6.0))
            .padding_symmetric(8.0, 4.5),
        ButtonSpec::default(),
        on_toggle,
        move || {
            let lbl = label.clone();
            Row(
                Modifier::empty(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Box(
                        Modifier::empty()
                            .size_points(15.0, 15.0)
                            .draw_behind(move |scope| {
                                let rect = Rect {
                                    x: 0.0,
                                    y: 0.0,
                                    width: 15.0,
                                    height: 15.0,
                                };
                                if checked {
                                    scope.draw_round_rect_at(
                                        rect,
                                        Brush::solid(accent),
                                        CornerRadii::uniform(3.5),
                                    );
                                    let mark = Brush::solid(Color::from_rgb_u8(11, 17, 29));
                                    scope.draw_line(
                                        mark.clone(),
                                        Point::new(3.2, 7.8),
                                        Point::new(6.3, 10.9),
                                        Stroke::new(2.0),
                                    );
                                    scope.draw_line(
                                        mark,
                                        Point::new(6.3, 10.9),
                                        Point::new(11.8, 4.2),
                                        Stroke::new(2.0),
                                    );
                                } else {
                                    scope.draw_round_rect_at(
                                        rect,
                                        Brush::solid(Color::from_rgb_u8(11, 17, 29)),
                                        CornerRadii::uniform(3.5),
                                    );
                                    scope.draw_round_rect_at_stroked(
                                        rect,
                                        Brush::solid(Color::from_rgb_u8(100, 116, 139)),
                                        CornerRadii::uniform(3.5),
                                        Stroke::new(1.4),
                                    );
                                }
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                    Text(lbl.clone(), Modifier::empty(), de_txt(fg, 11.5));
                },
            );
        },
    );
}

#[composable]
pub fn DeInput(
    value: String,
    placeholder: &'static str,
    focused: bool,
    caret_visible: bool,
    accent: Color,
    on_focus: impl FnMut() + 'static,
) {
    let border_col = if focused {
        accent
    } else {
        Color::from_rgb_u8(42, 56, 82)
    };
    let display = if value.is_empty() {
        if focused && caret_visible {
            format!("| {}", placeholder)
        } else {
            String::from(placeholder)
        }
    } else if focused && caret_visible {
        format!("{}|", value)
    } else {
        value.clone()
    };
    let fg = if value.is_empty() {
        Color::from_rgb_u8(118, 134, 160)
    } else {
        Color::from_rgb_u8(238, 244, 252)
    };
    Button(
        Modifier::empty()
            .fill_max_width()
            .background(Color::from_rgb_u8(9, 14, 26))
            .rounded_corners(7.0)
            .border(1.0, border_col, RoundedCornerShape::uniform(7.0))
            .padding_symmetric(11.0, 7.0),
        ButtonSpec::default(),
        on_focus,
        move || {
            let txt = display.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(txt.clone(), Modifier::empty(), de_txt(fg, 12.5));
                },
            );
        },
    );
}

#[composable]
pub fn TrafficDot(
    tag: &'static str,
    label: &'static str,
    bg: Color,
    on_click: impl FnMut() + 'static,
) {
    Button(
        Modifier::empty()
            .test_tag(tag)
            .size_points(15.0, 15.0)
            .background(bg)
            .rounded_corners(8.0)
            .border(
                0.75,
                Color::from_rgb_u8(255, 255, 255).with_alpha(0.28),
                RoundedCornerShape::uniform(8.0),
            ),
        ButtonSpec::default(),
        on_click,
        move || {
            Text(
                label,
                Modifier::empty(),
                de_txt(Color::from_rgb_u8(18, 22, 30).with_alpha(0.65), 9.0),
            );
        },
    );
}

/// Lets the bar of a built-in window move it, snap it to a screen edge and zoom it with a
/// double click.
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
        drag = drag.pointer_input(id, move |scope| {
            let shared = Rc::clone(&shared);
            async move {
                scope
                    .await_pointer_event_scope(|events| async move {
                        loop {
                            let ev = events.await_pointer_event().await;
                            if ev.kind == PointerEventKind::Down
                                && ev.buttons.contains(PointerButton::Primary)
                            {
                                if !current() {
                                    break;
                                }
                                let now = crate::cpu::now_nanos();
                                let mut s = shared.borrow_mut();
                                if s.desktop.record_title_click_is_double(id, now) {
                                    s.actions.push(UiAction::WinMaximize(id));
                                }
                            }
                        }
                    })
                    .await;
            }
        });
    }
    drag
}

/// Brings a window to the front when the user presses a button over it.
pub fn focus_on_press(key: impl PartialEq + core::hash::Hash + 'static, focus: impl Fn() -> bool + 'static) -> Modifier {
    let focus = Rc::new(focus);
    Modifier::empty().pointer_input(key, move |scope| {
        let focus = Rc::clone(&focus);
        async move {
            scope
                .await_pointer_event_scope(|events| async move {
                    loop {
                        let ev = events.await_pointer_event().await;
                        let pressed =
                            matches!(ev.kind, PointerEventKind::Down | PointerEventKind::ButtonDown(_));
                        if pressed && !focus() {
                            break;
                        }
                    }
                })
                .await;
        }
    })
}

/// Clipboard and app list of the guest window in its title bar.
#[composable(no_skip)]
fn GuestControls(surface: Option<u64>, shared: &Rc<RefCell<UiShared>>) {
    if let Some(binding) = crate::live_window::active_binding() {
        let needs = crate::clipboard::ui_snapshot(Some(binding)).focused_needs_approval;
        let shared = Rc::clone(shared);
        IconButton("guest:paste".into(), "Paste Clip".into(), Symbol::Clipboard, needs, true, move || {
            shared.borrow_mut().actions.push(UiAction::ApproveClipboard(binding));
        });
    }
    if let Some(from) = surface
        && crate::live_window::has_apps()
    {
        let shared = Rc::clone(shared);
        IconButton("guest:apps".into(), "Apps".into(), Symbol::Grid, false, true, move || {
            shared.borrow_mut().actions.push(UiAction::SelectGuest(from, 0));
        });
    }
}

/// Window of a built-in app: surface, title bar with its controls, and the content.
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
    let is_csd = id == AppId::Guest
        && floating
        && !maximized
        && crate::live_window::is_client_decorated();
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

    let surface = (id == AppId::Guest).then(crate::live_window::surface);
    let current = move || surface.is_none_or(|old| old == crate::live_window::surface());
    let close = move || surface.map_or(UiAction::WinClose(id), UiAction::CloseGuest);
    let movable = floating && !maximized;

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
                    let scale = (sw as f32 / s.desktop.screen_w).max(0.5);
                    let zone = s.desktop.snap_zone_for(cx as f32 / scale, cy as f32 / scale);
                    if s.desktop.snap_preview != zone {
                        s.desktop.snap_preview = zone;
                        s.notify();
                    }
                }
            })
            .on_resized(move |w, h| {
                if current() && resized.borrow_mut().desktop.sync_window_resized(id, w, h) {
                    resized.borrow_mut().notify();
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
    let bar = (!is_csd).then(|| Bar {
        title: String::from(id.name()),
        detail: subtitle,
        active,
        maximized,
        actions: LightActions {
            close: push(Rc::new(move || Some(close()))),
            minimize: push(Rc::new(move || current().then_some(UiAction::WinMinimize(id)))),
            zoom: push(Rc::new(move || current().then_some(UiAction::WinMaximize(id)))),
        },
        drag: title_drag(id, movable, floating, dragging, current, &shared),
        inset: if id == AppId::Guest { 96.0 } else { 80.0 },
    });
    let fill = if id == AppId::Guest { palette().content } else { palette().window };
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
        FramedBody(
            TITLE_BAR_H,
            bar.clone(),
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
        if movable {
            ResizeEdges(win_state);
        }
    });
    WindowSurface(String::from(id.title()), win_state, setup, body);
}
