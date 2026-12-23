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

use cranpose::{
    CornerRadii, Stroke, WindowConfig, WindowModifierExt, WindowResizeDirection, prelude::*,
    rememberWindowStateAt, text::TextUnit,
};
use cranpose_foundation::PointerButton;
use cranpose_ui::{Point, Rect, Size};

use crate::desktop::{
    APP_COUNT, AppId, EDITOR_TEMPLATES, EditorUiState, FilesUiState, InputTarget, KiwixUiState,
    MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H, TOP_BAR_H, TerminalUiState, WebUiState, WinRect,
};
use crate::desktop_md::{MarkdownView, code_line_color};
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

/// Renders a positioned macOS-style Liquid Glass desktop window with frosted backdrop blur,
/// specular rim border, traffic-light window controls, and clipped interior body.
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
    let (ar, ag, ab) = id.accent_rgb();
    let accent = Color::from_rgb_u8(ar, ag, ab);
    let is_csd = id == AppId::Guest
        && floating
        && !maximized
        && crate::live_window::is_client_decorated();
    let corner_r = if is_csd { 10.0 } else { 14.0 };
    let border_col = if is_csd {
        Color::from_rgb_u8(255, 255, 255).with_alpha(if focused { 0.16 } else { 0.08 })
    } else if focused {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.26)
    } else {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.12)
    };
    let title_bg = if focused {
        Color::from_rgb_u8(24, 34, 56).with_alpha(0.76)
    } else {
        Color::from_rgb_u8(16, 23, 38).with_alpha(0.68)
    };
    let body_bg = if id == AppId::Guest {
        Color::from_rgb_u8(12, 18, 30).with_alpha(0.88)
    } else {
        Color::from_rgb_u8(14, 21, 36).with_alpha(0.74)
    };

    let win_state = rememberWindowStateAt(rect.x, TOP_BAR_H + rect.y, rect.w, rect.h);
    bind_builtin_window_state(id, win_state);
    let layout_rev = shared.borrow().desktop.layout_rev;
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(rect.x, TOP_BAR_H + rect.y)));
        win_state.set_size(Size::new(rect.w, rect.h));
    }
    let cur_size = win_state.size();
    let cur_w = cur_size.width;
    let cur_h = cur_size.height;
    let drag_active = cranpose::rememberMutableStateOf(|| false);

    let surface = (id == AppId::Guest).then(crate::live_window::surface);
    let current = move || surface.is_none_or(|old| old == crate::live_window::surface());
    let close = move || surface.map_or(UiAction::WinClose(id), UiAction::CloseGuest);
    let s_min = Rc::clone(&shared);
    let s_max = Rc::clone(&shared);
    let s_cls = Rc::clone(&shared);
    let s_dbl = Rc::clone(&shared);
    let s_drop = Rc::clone(&shared);
    let s_focus = Rc::clone(&shared);
    let s_move = Rc::clone(&shared);
    let s_res = Rc::clone(&shared);
    let s_req_close = Rc::clone(&shared);
    let content_rc = Rc::new(content);
    let can_float_edit = floating && !maximized;
    let win_cfg = WindowConfig::borderless_for_state(id.title(), win_state)
        .with_transparent(true)
        .with_shadow(can_float_edit)
        .with_resizable(can_float_edit)
        .with_min_size(MIN_WIN_W, MIN_WIN_H)
        .on_moved(move |sx, sy| {
            if !current() { return; }
            let mut s = s_move.borrow_mut();
            // Record the new floating coordinates without triggering a full-desktop
            // Cranpose recomposition on every pointer move pixel: CranposeHost already
            // composites cached window surfaces with damage rects at full 60+ FPS.
            let _ = s.desktop.sync_window_moved(id, sx, sy);
            let mut preview_changed = false;
            if drag_active.get_non_reactive() {
                let (cx, cy) = crate::fb::live_cursor_pos();
                let (sw, _) = crate::fb::screen_dims();
                let scale = (sw as f32 / s.desktop.screen_w).max(0.5);
                let zone = s
                    .desktop
                    .snap_zone_for(cx as f32 / scale, cy as f32 / scale);
                if s.desktop.snap_preview != zone {
                    s.desktop.snap_preview = zone;
                    preview_changed = true;
                }
            }
            if preview_changed {
                s.notify();
            }
        })
        .on_resized(move |w, h| {
            if !current() { return; }
            let mut s = s_res.borrow_mut();
            if s.desktop.sync_window_resized(id, w, h) {
                s.notify();
            }
        })
        .on_close_requested(move || {
            s_req_close.borrow_mut().actions.push(close());
        });

    Box(
        Modifier::empty().window(win_cfg).size_points(cur_w, cur_h),
        BoxSpec::default(),
        move || {
            let s_min = Rc::clone(&s_min);
            let s_max = Rc::clone(&s_max);
            let s_cls = Rc::clone(&s_cls);
            let s_dbl = Rc::clone(&s_dbl);
            let s_drop = Rc::clone(&s_drop);
            let s_foc = Rc::clone(&s_focus);
            let sub_outer = subtitle.clone();
            let content_inner = Rc::clone(&content_rc);
            Column(
                Modifier::empty()
                    .fill_max_size()
                    .background(body_bg)
                    .rounded_corners(corner_r)
                    .border(
                        1.0,
                        border_col,
                        RoundedCornerShape::uniform(corner_r),
                    )
                    .clip_to_bounds()
                    .pointer_input(("win_focus", id), move |scope| {
                        let s_foc = Rc::clone(&s_foc);
                        async move {
                            scope
                                .await_pointer_event_scope(|await_scope| async move {
                                    loop {
                                        let ev = await_scope.await_pointer_event().await;
                                        if matches!(
                                            ev.kind,
                                            PointerEventKind::Down | PointerEventKind::ButtonDown(_)
                                        ) {
                                            if !current() { break; }
                                            let mut st = s_foc.borrow_mut();
                                            if st.desktop.focus_and_dismiss_popovers(id) {
                                                st.notify();
                                            }
                                        }
                                    }
                                })
                                .await;
                        }
                    }),
                ColumnSpec::default(),
                move || {
                    let s_min2 = Rc::clone(&s_min);
                    let s_max2 = Rc::clone(&s_max);
                    let s_cls2 = Rc::clone(&s_cls);
                    let s_dbl2 = Rc::clone(&s_dbl);
                    let s_drop2 = Rc::clone(&s_drop);
                    let sub = sub_outer.clone();
                    if !is_csd {
                        Row(
                            Modifier::empty()
                                .fill_max_width()
                                .height(TITLE_BAR_H)
                                .background(title_bg)
                                .padding_symmetric(12.0, 0.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let sub_l = sub.clone();
                            let mut drag_mod = Modifier::empty()
                                .test_tag("window:title")
                                .weight(1.0)
                                .fill_max_height();
                            if can_float_edit {
                                let s_fin = Rc::clone(&s_drop2);
                                drag_mod = drag_mod.window_drag_area(
                                    move || drag_active.set(true),
                                    move || {
                                        drag_active.set(false);
                                        if !current() { return; }
                                        let mut s = s_fin.borrow_mut();
                                        if let Some(zone) = s.desktop.snap_preview.take() {
                                            s.desktop.snap_window(id, zone);
                                            s.desktop.show_toast(
                                                format!("Snapped: {}", zone.label()),
                                                crate::cpu::now_nanos(),
                                            );
                                            s.notify();
                                        }
                                    },
                                );
                            }
                            if floating {
                                let sd = Rc::clone(&s_dbl2);
                                drag_mod = drag_mod.pointer_input(id, move |scope| {
                                    let sd = Rc::clone(&sd);
                                    async move {
                                        scope
                                            .await_pointer_event_scope(|await_scope| async move {
                                                loop {
                                                    let ev = await_scope.await_pointer_event().await;
                                                    if ev.kind == PointerEventKind::Down
                                                        && ev.buttons.contains(PointerButton::Primary)
                                                    {
                                                        if !current() { break; }
                                                        let now = crate::cpu::now_nanos();
                                                        let mut st = sd.borrow_mut();
                                                        if st.desktop.record_title_click_is_double(id, now) {
                                                            st.actions.push(UiAction::WinMaximize(id));
                                                        }
                                                    }
                                                }
                                            })
                                            .await;
                                    }
                                });
                            }
                            Row(
                                drag_mod,
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Box(
                                        Modifier::empty()
                                            .background(accent.with_alpha(0.22))
                                            .rounded_corners(5.0)
                                            .border(
                                                1.0,
                                                accent.with_alpha(0.6),
                                                RoundedCornerShape::uniform(5.0),
                                            )
                                            .padding_symmetric(6.0, 2.0),
                                        BoxSpec::default(),
                                        move || {
                                            Text(id.badge(), Modifier::empty(), de_txt(accent, 10.5));
                                        },
                                    );
                                    Text(
                                        id.title(),
                                        Modifier::empty(),
                                        de_txt(
                                            if focused {
                                                Color::from_rgb_u8(241, 245, 249)
                                            } else {
                                                Color::from_rgb_u8(164, 178, 200)
                                            },
                                            13.0,
                                        ),
                                    );
                                    if !sub_l.is_empty() {
                                        Text(
                                            sub_l.clone(),
                                            Modifier::empty(),
                                            de_txt(Color::from_rgb_u8(116, 134, 162), 11.5),
                                        );
                                    }
                                },
                            );
                            let sm = Rc::clone(&s_min2);
                            let sx = Rc::clone(&s_max2);
                            let sc = Rc::clone(&s_cls2);
                            Row(
                                Modifier::empty(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(7.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    if id == AppId::Guest
                                        && let Some(binding) = crate::live_window::active_binding()
                                    {
                                        let clip = crate::clipboard::ui_snapshot(Some(binding));
                                        let s_paste = Rc::clone(&sm);
                                        let needs = clip.focused_needs_approval;
                                        let has_clip = clip.current_gen > 0;
                                        let paste_lbl = if needs {
                                            String::from("Paste Clip *")
                                        } else {
                                            String::from("Paste Clip")
                                        };
                                        let (pbg, pfg) = if needs {
                                            (
                                                Color::from_rgb_u8(120, 72, 16),
                                                Color::from_rgb_u8(254, 240, 138),
                                            )
                                        } else if has_clip {
                                            (
                                                Color::from_rgb_u8(26, 42, 68),
                                                Color::from_rgb_u8(186, 230, 253),
                                            )
                                        } else {
                                            (
                                                Color::from_rgb_u8(20, 30, 48),
                                                Color::from_rgb_u8(116, 134, 162),
                                            )
                                        };
                                        let shown = clip.current_gen;
                                        DeBtn(paste_lbl, pbg, pfg, move || {
                                            s_paste
                                                .borrow_mut()
                                                .actions
                                                .push(UiAction::ApproveClipboard(binding, shown));
                                        });
                                        let s_pol = Rc::clone(&sm);
                                        let is_auto = clip.focused_policy
                                            == cranos_runtime::clipboard::ClipboardPolicy::Auto;
                                        DeBtn(
                                            if is_auto {
                                                String::from("Clip: Auto")
                                            } else {
                                                String::from("Clip: Manual")
                                            },
                                            if is_auto {
                                                Color::from_rgb_u8(18, 72, 48)
                                            } else {
                                                Color::from_rgb_u8(24, 34, 52)
                                            },
                                            if is_auto {
                                                Color::from_rgb_u8(134, 239, 172)
                                            } else {
                                                Color::from_rgb_u8(164, 178, 200)
                                            },
                                            move || {
                                                s_pol.borrow_mut().actions.push(
                                                    UiAction::ToggleContainerClipboardPolicy(
                                                        binding,
                                                    ),
                                                );
                                            },
                                        );
                                    }
                                    if let Some(from) = surface && crate::live_window::has_apps() {
                                        let picker = Rc::clone(&sm);
                                        DeTagBtn("guest:apps".into(), "Apps".into(), Color::from_rgb_u8(33, 88, 149),
                                            Color::from_rgb_u8(219, 236, 253), move || {
                                                picker.borrow_mut().actions.push(UiAction::SelectGuest(from, 0));
                                            });
                                    }
                                    let sm_c = Rc::clone(&sm);
                                    let sx_c = Rc::clone(&sx);
                                    let sc_c = Rc::clone(&sc);
                                    TrafficDot("window:minimize", "-", Color::from_rgb_u8(254, 188, 46), move || {
                                        if current() { sm_c.borrow_mut().actions.push(UiAction::WinMinimize(id)); }
                                    });
                                    TrafficDot(
                                        "window:zoom",
                                        if maximized { "=" } else { "+" },
                                        Color::from_rgb_u8(40, 200, 64),
                                        move || {
                                            if current() { sx_c.borrow_mut().actions.push(UiAction::WinMaximize(id)); }
                                        },
                                    );
                                    TrafficDot("window:close", "x", Color::from_rgb_u8(255, 95, 87), move || {
                                        sc_c.borrow_mut().actions.push(close());
                                    });
                                },
                            );
                        },
                        );
                    }

                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .height(1.0)
                            .background(Color::from_rgb_u8(255, 255, 255).with_alpha(0.10)),
                        BoxSpec::default(),
                        || {},
                    );

                    let body_content = Rc::clone(&content_inner);
                    Box(
                        Modifier::empty().fill_max_width().weight(1.0).clip_to_bounds(),
                        BoxSpec::default(),
                        move || {
                            let inner_body = Rc::clone(&body_content);
                            cranpose_ui::widgets::PopupHost(move || {
                                inner_body();
                            });
                            if can_float_edit {
                                let grip_col = if focused {
                                    accent.with_alpha(0.55)
                                } else {
                                    Color::from_rgb_u8(90, 108, 138).with_alpha(0.35)
                                };
                                let gw = (cur_w - 14.0).max(0.0);
                                let gh = (cur_h - TITLE_BAR_H - 14.0).max(0.0);
                                Box(
                                    Modifier::empty()
                                        .absolute_offset(gw + 6.0, gh + 9.0)
                                        .size_points(6.0, 2.0)
                                        .background(grip_col)
                                        .rounded_corners(1.0),
                                    BoxSpec::default(),
                                    || {},
                                );
                                Box(
                                    Modifier::empty()
                                        .absolute_offset(gw + 10.0, gh + 5.0)
                                        .size_points(2.0, 6.0)
                                        .background(grip_col)
                                        .rounded_corners(1.0),
                                    BoxSpec::default(),
                                    || {},
                                );
                            }
                        },
                    );
                },
            );

            if can_float_edit {
                const EDGE: f32 = 4.0;
                const CORNER: f32 = 10.0;
                const SE_CORNER: f32 = 18.0;
                let h_span = (cur_w - CORNER * 2.0).max(0.0);
                let b_span = (cur_w - CORNER - SE_CORNER).max(0.0);
                let l_span = (cur_h - CORNER * 2.0).max(0.0);
                let r_span = (cur_h - CORNER - SE_CORNER).max(0.0);
                let zones = [
                    (CORNER, 0.0, h_span, EDGE, WindowResizeDirection::North),
                    (CORNER, cur_h - EDGE, b_span, EDGE, WindowResizeDirection::South),
                    (0.0, CORNER, EDGE, l_span, WindowResizeDirection::West),
                    (cur_w - EDGE, CORNER, EDGE, r_span, WindowResizeDirection::East),
                    (0.0, 0.0, CORNER, CORNER, WindowResizeDirection::NorthWest),
                    (cur_w - 8.0, 0.0, 8.0, 8.0, WindowResizeDirection::NorthEast),
                    (0.0, cur_h - CORNER, CORNER, CORNER, WindowResizeDirection::SouthWest),
                    (
                        cur_w - SE_CORNER,
                        cur_h - SE_CORNER,
                        SE_CORNER,
                        SE_CORNER,
                        WindowResizeDirection::SouthEast,
                    ),
                ];
                for (zx, zy, zw, zh, dir) in zones {
                    if zw > 0.0 && zh > 0.0 {
                        Box(
                            Modifier::empty()
                                .absolute_offset(zx, zy)
                                .size_points(zw, zh)
                                .window_resize_area(dir),
                            BoxSpec::default(),
                            || {},
                        );
                    }
                }
            }
        },
    );
}

fn short_zim_label(filename: &str) -> String {
    let base = filename.strip_suffix(".zim").unwrap_or(filename);
    if base.len() <= 26 {
        String::from(base)
    } else {
        let mut s: String = base.chars().take(24).collect();
        s.push_str("..");
        s
    }
}

pub fn fmt_size_compact(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!(
            "{}.{}G",
            bytes / (1024 * 1024 * 1024),
            (bytes / (102 * 1024 * 1024)) % 10
        )
    } else if bytes >= 1024 * 1024 {
        format!("{}M", bytes / (1024 * 1024))
    } else if bytes >= 1024 {
        format!("{}K", bytes / 1024)
    } else {
        format!("{}B", bytes)
    }
}

/// Offline Kiwix OpenZIM library browser + Xapian Glass B-tree search + Markdown reader.
#[composable(no_skip)]
pub fn KiwixView(
    state: KiwixUiState,
    input_focused: bool,
    caret_visible: bool,
    has_model: bool,
    list_scroll: ScrollState,
    body_scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(52, 211, 153);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            // Search bar + mode buttons
            let q = state.query.clone();
            let s_in = Rc::clone(&shared);
            let s_go = Rc::clone(&shared);
            let s_re = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let q_c = q.clone();
                    let si = Rc::clone(&s_in);
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), move || {
                        let si2 = Rc::clone(&si);
                        DeInput(
                            q_c.clone(),
                            "Search offline Wikipedia, StackOverflow, ArchWiki...",
                            input_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = si2.borrow_mut();
                                sh.desktop.active_input = InputTarget::KiwixQuery;
                                sh.notify();
                            },
                        );
                    });
                    let sg = Rc::clone(&s_go);
                    DeBtn(
                        String::from("Search"),
                        Color::from_rgb_u8(13, 128, 92),
                        text_primary,
                        move || {
                            sg.borrow_mut().actions.push(UiAction::KiwixSearch);
                        },
                    );
                    let sr = Rc::clone(&s_re);
                    DeBtn(
                        String::from("Rescan"),
                        Color::from_rgb_u8(24, 34, 52),
                        text_muted,
                        move || {
                            sr.borrow_mut().actions.push(UiAction::KiwixRescan);
                        },
                    );
                },
            );

            // Search mode chips + status line
            let mode = state.mode.clone();
            let status = state.status.clone();
            let s_m = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let mode_c = mode.clone();
                    let sm = Rc::clone(&s_m);
                    Row(
                        Modifier::empty(),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            for (key, lbl) in [
                                ("auto", "Title + Xapian"),
                                ("fulltext", "Fulltext"),
                                ("prefix", "Prefix"),
                            ] {
                                let active = mode_c == key;
                                let sm_i = Rc::clone(&sm);
                                DeChip(String::from(lbl), active, accent, move || {
                                    let mut sh = sm_i.borrow_mut();
                                    sh.kiwix.mode = String::from(key);
                                    sh.notify();
                                });
                            }
                        },
                    );
                    Text(status.clone(), Modifier::empty(), de_txt(text_muted, 11.5));
                },
            );

            // Two-column split: Archives sidebar (left) + Hits / Article reader (right)
            let cat = state.catalog.clone();
            let sel = state.selected_archive.clone();
            let hits = state.hits.clone();
            let art_title = state.article_title.clone();
            let art_arch = state.article_archive.clone();
            let art_path = state.article_path.clone();
            let art_text = state.article_text.clone();
            let art_off = state.article_offset;
            let art_tot = state.article_total;
            let has_hist = !state.history.is_empty();
            let s_left = Rc::clone(&shared);
            let s_right = Rc::clone(&shared);

            Row(
                Modifier::empty().fill_max_width().weight(1.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                move || {
                    // Left archive list (235 px wide)
                    let cat_l = cat.clone();
                    let sel_l = sel.clone();
                    let sl = Rc::clone(&s_left);
                    Column(
                        Modifier::empty()
                            .width(236.0)
                            .fill_max_height()
                            .background(Color::from_rgb_u8(15, 22, 36))
                            .rounded_corners(8.0)
                            .border(1.0, Color::from_rgb_u8(30, 42, 64), RoundedCornerShape::uniform(8.0))
                            .vertical_scroll(list_scroll, false)
                            .padding(8.0),
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                        move || {
                            Text(
                                format!("ARCHIVES ({})", cat_l.len()),
                                Modifier::empty().padding_symmetric(4.0, 2.0),
                                de_txt(text_muted, 10.5),
                            );
                            let sl_all = Rc::clone(&sl);
                            let is_all = sel_l == "all";
                            DeChip(String::from("Top 5 (newest)"), is_all, accent, move || {
                                let mut sh = sl_all.borrow_mut();
                                sh.kiwix.selected_archive = String::from("all");
                                sh.notify();
                            });
                            for z in &cat_l {
                                let active = sel_l == z.filename;
                                let fname = z.filename.clone();
                                let sl_i = Rc::clone(&sl);
                                let lbl = format!(
                                    "{} ({})",
                                    short_zim_label(&z.filename),
                                    fmt_size_compact(z.size_bytes)
                                );
                                Button(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(if active {
                                            accent.with_alpha(0.20)
                                        } else {
                                            Color::from_rgb_u8(18, 27, 44)
                                        })
                                        .rounded_corners(6.0)
                                        .padding_symmetric(7.0, 5.0),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = sl_i.borrow_mut();
                                        sh.kiwix.selected_archive = fname.clone();
                                        sh.notify();
                                    },
                                    move || {
                                        let txt = lbl.clone();
                                        let col = if active { text_primary } else { text_muted };
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default(),
                                            move || {
                                                Text(txt.clone(), Modifier::empty(), de_txt(col, 11.0));
                                            },
                                        );
                                    },
                                );
                            }
                        },
                    );

                    // Right hits + Markdown article pane
                    let hits_r = hits.clone();
                    let at = art_title.clone();
                    let aa = art_arch.clone();
                    let ap = art_path.clone();
                    let ax = art_text.clone();
                    let sr = Rc::clone(&s_right);
                    Column(
                        Modifier::empty()
                            .weight(1.0)
                            .fill_max_height()
                            .background(Color::from_rgb_u8(13, 20, 33))
                            .rounded_corners(8.0)
                            .border(1.0, Color::from_rgb_u8(30, 42, 64), RoundedCornerShape::uniform(8.0))
                            .vertical_scroll(body_scroll, false)
                            .padding(12.0),
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            if !hits_r.is_empty() && ax.is_empty() {
                                for h in &hits_r {
                                    let ha = h.archive.clone();
                                    let hp = h.path.clone();
                                    let ht = h.title.clone();
                                    let hs = h.source;
                                    let sr_h = Rc::clone(&sr);
                                    Button(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(19, 29, 48))
                                            .rounded_corners(7.0)
                                            .border(
                                                1.0,
                                                Color::from_rgb_u8(34, 48, 74),
                                                RoundedCornerShape::uniform(7.0),
                                            )
                                            .padding_symmetric(10.0, 7.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sr_h.borrow_mut().actions.push(UiAction::KiwixOpen {
                                                archive: ha.clone(),
                                                path: hp.clone(),
                                                offset: 0,
                                            });
                                        },
                                        {
                                            let ha2 = h.archive.clone();
                                            let hp2 = h.path.clone();
                                            move || {
                                                let ht_row = ht.clone();
                                                let meta_row = format!("{}  |  {}  |  {}", ha2, hp2, hs);
                                                Column(
                                                    Modifier::empty().fill_max_width(),
                                                    ColumnSpec::default()
                                                        .vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                                                    move || {
                                                        Text(
                                                            ht_row.clone(),
                                                            Modifier::empty(),
                                                            de_txt(text_primary, 13.0),
                                                        );
                                                        Text(
                                                            meta_row.clone(),
                                                            Modifier::empty(),
                                                            de_txt(accent, 10.5),
                                                        );
                                                    },
                                                );
                                            }
                                        },
                                    );
                                }
                            } else if !ax.is_empty() {
                                let sr_back = Rc::clone(&sr);
                                let sr_prev = Rc::clone(&sr);
                                let sr_next = Rc::clone(&sr);
                                let sr_ai = Rc::clone(&sr);
                                let aa_p = aa.clone();
                                let ap_p = ap.clone();
                                let aa_n = aa.clone();
                                let ap_n = ap.clone();
                                let at_h = at.clone();
                                let at_ai = at.clone();
                                let ax_ai = ax.clone();
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            at_h.clone(),
                                            Modifier::empty(),
                                            de_txt(text_primary, 16.0),
                                        );
                                        let sb = Rc::clone(&sr_back);
                                        let sp = Rc::clone(&sr_prev);
                                        let sn = Rc::clone(&sr_next);
                                        let sa = Rc::clone(&sr_ai);
                                        let aap = aa_p.clone();
                                        let app = ap_p.clone();
                                        let aan = aa_n.clone();
                                        let apn = ap_n.clone();
                                        let atai = at_ai.clone();
                                        let axai = ax_ai.clone();
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                            move || {
                                                if has_hist {
                                                    let sh_bk = Rc::clone(&sb);
                                                    DeBtn(
                                                        String::from("Back"),
                                                        Color::from_rgb_u8(26, 36, 56),
                                                        accent,
                                                        move || {
                                                            sh_bk
                                                                .borrow_mut()
                                                                .actions
                                                                .push(UiAction::KiwixHistoryBack);
                                                        },
                                                    );
                                                }
                                                let sb2 = Rc::clone(&sb);
                                                DeBtn(
                                                    String::from("Results"),
                                                    Color::from_rgb_u8(26, 36, 56),
                                                    text_muted,
                                                    move || {
                                                        let mut sh = sb2.borrow_mut();
                                                        sh.kiwix.article_text.clear();
                                                        sh.notify();
                                                    },
                                                );
                                                if art_off > 0 {
                                                    let sp2 = Rc::clone(&sp);
                                                    let a = aap.clone();
                                                    let p = app.clone();
                                                    DeBtn(
                                                        String::from("Prev"),
                                                        Color::from_rgb_u8(26, 36, 56),
                                                        text_primary,
                                                        move || {
                                                            sp2.borrow_mut().actions.push(UiAction::KiwixOpen {
                                                                archive: a.clone(),
                                                                path: p.clone(),
                                                                offset: art_off.saturating_sub(6000),
                                                            });
                                                        },
                                                    );
                                                }
                                                if art_off + 6000 < art_tot {
                                                    let sn2 = Rc::clone(&sn);
                                                    let a = aan.clone();
                                                    let p = apn.clone();
                                                    DeBtn(
                                                        String::from("Next"),
                                                        Color::from_rgb_u8(26, 36, 56),
                                                        text_primary,
                                                        move || {
                                                            sn2.borrow_mut().actions.push(UiAction::KiwixOpen {
                                                                archive: a.clone(),
                                                                path: p.clone(),
                                                                offset: art_off + 6000,
                                                            });
                                                        },
                                                    );
                                                }
                                                if has_model {
                                                    let sa2 = Rc::clone(&sa);
                                                    let tt = atai.clone();
                                                    let body_ex: String = axai.chars().take(2400).collect();
                                                    DeBtn(
                                                        String::from("Ask AI"),
                                                        Color::from_rgb_u8(14, 96, 128),
                                                        text_primary,
                                                        move || {
                                                            sa2.borrow_mut().actions.push(UiAction::AskAiAbout {
                                                                title: tt.clone(),
                                                                excerpt: body_ex.clone(),
                                                            });
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    },
                                );
                                Text(
                                    format!(
                                        "{}  |  {}  |  chars {}..{} of {}",
                                        aa,
                                        ap,
                                        art_off,
                                        (art_off + ax.chars().count()).min(art_tot),
                                        art_tot
                                    ),
                                    Modifier::empty(),
                                    de_txt(accent, 11.0),
                                );
                                Box(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .height(1.0)
                                        .background(Color::from_rgb_u8(30, 42, 64)),
                                    BoxSpec::default(),
                                    || {},
                                );
                                MarkdownView(ax.clone(), accent, 13.0, Rc::clone(&sr));
                            } else {
                                Text(
                                    "Offline Knowledge Library",
                                    Modifier::empty(),
                                    de_txt(text_primary, 16.0),
                                );
                                Text(
                                    "Pick an archive on the left (or Top 5), type a query above, and press Enter. Multi-word queries use the embedded Xapian Glass B-tree directly off bare-metal storage with zero internet.",
                                    Modifier::empty(),
                                    de_txt(text_muted, 12.5),
                                );
                            }
                        },
                    );
                },
            );
        },
    );
}

/// Bare-metal File Explorer (ext4 + NTFS + ESP + /ram) + RAM BM25 / trigram search.
#[composable(no_skip)]
pub fn FilesView(
    state: FilesUiState,
    ext4_count: usize,
    ntfs_count: usize,
    esp_count: usize,
    input_focused: bool,
    caret_visible: bool,
    has_model: bool,
    list_scroll: ScrollState,
    preview_scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(251, 191, 36);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            // Volume root chips + Up + Index Folder
            let cur = state.current_path.clone();
            let s_nav = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    for vi in 0..ext4_count {
                        let root = format!("vol{}:/", vi);
                        let active = cur.starts_with(&root);
                        let sn = Rc::clone(&s_nav);
                        let r_c = root.clone();
                        DeChip(format!("ext4 vol{}", vi), active, accent, move || {
                            sn.borrow_mut().actions.push(UiAction::FilesNavigate(r_c.clone()));
                        });
                    }
                    for ni in 0..ntfs_count {
                        let root = format!("/ntfs{}/", ni);
                        let active = cur.starts_with(&root);
                        let sn = Rc::clone(&s_nav);
                        let r_c = root.clone();
                        DeChip(format!("ntfs{}", ni), active, accent, move || {
                            sn.borrow_mut().actions.push(UiAction::FilesNavigate(r_c.clone()));
                        });
                    }
                    let data_count = crate::fat32::data_count();
                    for di in 0..data_count {
                        let root = format!("/data{}/", di);
                        let active = cur.starts_with(&format!("/data{}", di))
                            || (di == 0 && (cur == "/data" || cur.starts_with("/data/")));
                        let sn = Rc::clone(&s_nav);
                        let r_c = root.clone();
                        DeChip(format!("data{}", di), active, accent, move || {
                            sn.borrow_mut().actions.push(UiAction::FilesNavigate(r_c.clone()));
                        });
                    }
                    if esp_count > 0 {
                        let active = cur.starts_with("/esp");
                        let sn = Rc::clone(&s_nav);
                        DeChip(String::from("esp0"), active, accent, move || {
                            sn.borrow_mut()
                                .actions
                                .push(UiAction::FilesNavigate(String::from("/esp0/")));
                        });
                    }
                    let sn_ram = Rc::clone(&s_nav);
                    DeChip(String::from("/ram"), cur.starts_with("/ram"), accent, move || {
                        sn_ram
                            .borrow_mut()
                            .actions
                            .push(UiAction::FilesNavigate(String::from("/ram")));
                    });
                    let sn_up = Rc::clone(&s_nav);
                    DeBtn(
                        String::from("Up"),
                        Color::from_rgb_u8(26, 36, 56),
                        text_primary,
                        move || {
                            sn_up.borrow_mut().actions.push(UiAction::FilesUp);
                        },
                    );
                    let sn_hid = Rc::clone(&s_nav);
                    let show_hidden = state.show_hidden;
                    DeChip(
                        if show_hidden {
                            String::from("Hidden: ON")
                        } else {
                            String::from("Hidden")
                        },
                        show_hidden,
                        accent,
                        move || {
                            sn_hid.borrow_mut().actions.push(UiAction::FilesToggleHidden);
                        },
                    );
                    let sn_idx = Rc::clone(&s_nav);
                    let cur_idx = cur.clone();
                    DeBtn(
                        String::from("Index Folder"),
                        Color::from_rgb_u8(78, 56, 14),
                        accent,
                        move || {
                            sn_idx
                                .borrow_mut()
                                .actions
                                .push(UiAction::FilesBuildIndex(cur_idx.clone()));
                        },
                    );
                },
            );

            // RAM BM25 / trigram search bar
            let sq = state.search_query.clone();
            let sm = state.search_mode.clone();
            let s_sq = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let sq_c = sq.clone();
                    let s1 = Rc::clone(&s_sq);
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), move || {
                        let s1b = Rc::clone(&s1);
                        DeInput(
                            sq_c.clone(),
                            "Query indexed files (microsecond BM25 or trigram substring)...",
                            input_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = s1b.borrow_mut();
                                sh.desktop.active_input = InputTarget::FilesSearch;
                                sh.notify();
                            },
                        );
                    });
                    let s_bm = Rc::clone(&s_sq);
                    DeChip(String::from("BM25"), sm == "bm25", accent, move || {
                        let mut sh = s_bm.borrow_mut();
                        sh.files.search_mode = String::from("bm25");
                        sh.notify();
                    });
                    let s_sub = Rc::clone(&s_sq);
                    DeChip(String::from("Substr"), sm == "substr", accent, move || {
                        let mut sh = s_sub.borrow_mut();
                        sh.files.search_mode = String::from("substr");
                        sh.notify();
                    });
                    let s_go = Rc::clone(&s_sq);
                    DeBtn(
                        String::from("Find"),
                        Color::from_rgb_u8(120, 82, 14),
                        text_primary,
                        move || {
                            s_go.borrow_mut().actions.push(UiAction::FilesQuery);
                        },
                    );
                },
            );

            // Breadcrumb + index summary
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::SpaceBetween),
                {
                    let path_lbl = state.current_path.clone();
                    let idx_lbl = format!("{}  |  {}", state.index_summary, state.status);
                    move || {
                        Text(path_lbl.clone(), Modifier::empty(), de_txt(accent, 11.5));
                        Text(idx_lbl.clone(), Modifier::empty(), de_txt(text_muted, 11.0));
                    }
                },
            );

            // Split pane: directory entries (left) + file preview / intent bar / index hits (right)
            const PAGE_SIZE: usize = 250;
            let total_entries = state.entries.len();
            let filtered_entries: Vec<_> = state
                .entries
                .iter()
                .filter(|e| state.show_hidden || !e.name.starts_with('.'))
                .cloned()
                .collect();
            let hidden_count = total_entries.saturating_sub(filtered_entries.len());
            let total_pages = filtered_entries.len().div_ceil(PAGE_SIZE).max(1);
            let cur_page = state.page.min(total_pages - 1);
            let page_start = cur_page * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(filtered_entries.len());
            let entries = filtered_entries[page_start..page_end].to_vec();
            let filtered_total = filtered_entries.len();
            let cur_dir = state.current_path.clone();
            let hits = state.search_hits.clone();
            let prev_path = state.preview_path.clone();
            let prev_text = state.preview_text.clone();
            let sel_path = state.selected_path.clone();
            let intent_res = state.intent_resolution.clone();
            let s_l = Rc::clone(&shared);
            let s_r = Rc::clone(&shared);

            Row(
                Modifier::empty().fill_max_width().weight(1.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                move || {
                    let ents = entries.clone();
                    let cd = cur_dir.clone();
                    let sl = Rc::clone(&s_l);
                    Column(
                        Modifier::empty()
                            .width(290.0)
                            .fill_max_height()
                            .background(Color::from_rgb_u8(15, 22, 36))
                            .rounded_corners(8.0)
                            .border(1.0, Color::from_rgb_u8(30, 42, 64), RoundedCornerShape::uniform(8.0))
                            .vertical_scroll(list_scroll, false)
                            .padding(8.0),
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(3.0)),
                        move || {
                            if total_pages > 1 {
                                let sl_p = Rc::clone(&sl);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let sl_prev = Rc::clone(&sl_p);
                                        let sl_next = Rc::clone(&sl_p);
                                        if cur_page > 0 {
                                            DeBtn(
                                                String::from("< Prev"),
                                                Color::from_rgb_u8(26, 36, 56),
                                                text_primary,
                                                move || {
                                                    sl_prev
                                                        .borrow_mut()
                                                        .actions
                                                        .push(UiAction::FilesSetPage(cur_page - 1));
                                                },
                                            );
                                        }
                                        Text(
                                            format!("{}-{} / {}", page_start + 1, page_end, filtered_total),
                                            Modifier::empty(),
                                            de_txt(text_muted, 10.5),
                                        );
                                        if cur_page + 1 < total_pages {
                                            DeBtn(
                                                String::from("Next >"),
                                                Color::from_rgb_u8(26, 36, 56),
                                                text_primary,
                                                move || {
                                                    sl_next
                                                        .borrow_mut()
                                                        .actions
                                                        .push(UiAction::FilesSetPage(cur_page + 1));
                                                },
                                            );
                                        }
                                    },
                                );
                            }
                            for e in ents.iter() {
                                let next_path = if cd.ends_with('/') {
                                    format!("{}{}", cd, e.name)
                                } else {
                                    format!("{}/{}", cd, e.name)
                                };
                                let is_dir = e.is_dir;
                                let media = if is_dir {
                                    None
                                } else {
                                    Some(cranos_runtime::intent::MediaType::detect(&e.name, None))
                                };
                                let lbl = if is_dir {
                                    format!("[D] {}/", e.name)
                                } else {
                                    format!(
                                        "{} ({} · {})",
                                        e.name,
                                        fmt_size_compact(e.size),
                                        media.map_or("File", |m| m.category())
                                    )
                                };
                                let fg = if is_dir {
                                    accent
                                } else {
                                    match media {
                                        Some(cranos_runtime::intent::MediaType::KiwixZim) => {
                                            Color::from_rgb_u8(52, 211, 153)
                                        }
                                        Some(cranos_runtime::intent::MediaType::GgufModel) => {
                                            Color::from_rgb_u8(167, 139, 250)
                                        }
                                        Some(m) if m.is_image() || m.is_video() || m.is_audio() => {
                                            Color::from_rgb_u8(56, 189, 248)
                                        }
                                        _ => text_primary,
                                    }
                                };
                                let sl_i = Rc::clone(&sl);
                                Button(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 27, 44))
                                        .rounded_corners(5.0)
                                        .padding_symmetric(7.0, 4.5),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = sl_i.borrow_mut();
                                        if is_dir {
                                            sh.actions.push(UiAction::FilesNavigate(next_path.clone()));
                                        } else {
                                            sh.actions.push(UiAction::FilesOpen(next_path.clone()));
                                        }
                                    },
                                    move || {
                                        let txt = lbl.clone();
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default(),
                                            move || {
                                                Text(txt.clone(), Modifier::empty(), de_txt(fg, 11.5));
                                            },
                                        );
                                    },
                                );
                            }
                            if ents.is_empty() {
                                let empty_lbl = if hidden_count > 0 {
                                    format!("({} hidden item(s) — click Hidden to show)", hidden_count)
                                } else {
                                    String::from("(empty directory)")
                                };
                                Text(empty_lbl, Modifier::empty(), de_txt(text_muted, 11.5));
                            } else if hidden_count > 0 {
                                Text(
                                    format!("+ {} hidden item(s)", hidden_count),
                                    Modifier::empty(),
                                    de_txt(text_muted, 10.5),
                                );
                            }
                        },
                    );

                    // Right preview / intent router / search hits pane
                    let sr = Rc::clone(&s_r);
                    let hr = hits.clone();
                    let pp = prev_path.clone();
                    let pt = prev_text.clone();
                    let sp_sel = sel_path.clone();
                    let ir_sel = intent_res.clone();
                    Column(
                        Modifier::empty()
                            .weight(1.0)
                            .fill_max_height()
                            .background(Color::from_rgb_u8(13, 20, 33))
                            .rounded_corners(8.0)
                            .border(1.0, Color::from_rgb_u8(30, 42, 64), RoundedCornerShape::uniform(8.0))
                            .vertical_scroll(preview_scroll, false)
                            .padding(12.0),
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            if let Some(res) = ir_sel.as_ref().filter(|_| !sp_sel.is_empty()) {
                                let sr_int = Rc::clone(&sr);
                                let file_path = sp_sel.clone();
                                let media = res.media;
                                let verb = res.verb;
                                let is_custom = res.is_user_override;
                                let cands = res.candidates.clone();
                                Text(
                                    format!(
                                        "Intent: {} ({})  |  verb={}  |  {}",
                                        media.mime(),
                                        media.category(),
                                        verb.as_str(),
                                        if is_custom { "custom default" } else { "system default" }
                                    ),
                                    Modifier::empty(),
                                    de_txt(Color::from_rgb_u8(56, 189, 248), 11.0),
                                );
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        for cand in cands.iter().take(4) {
                                            let s_open = Rc::clone(&sr_int);
                                            let fp = file_path.clone();
                                            let tgt = cand.target.clone();
                                            let btn_lbl = if cand.is_default {
                                                format!("Open: {} *", cand.label)
                                            } else {
                                                format!("Open: {}", cand.label)
                                            };
                                            DeChip(
                                                btn_lbl,
                                                cand.is_default,
                                                Color::from_rgb_u8(56, 189, 248),
                                                move || {
                                                    s_open.borrow_mut().actions.push(
                                                        UiAction::FilesOpenWith {
                                                            path: fp.clone(),
                                                            target: tgt.clone(),
                                                        },
                                                    );
                                                },
                                            );
                                            if !cand.is_default {
                                                let s_def = Rc::clone(&sr_int);
                                                let tgt_def = cand.target.clone();
                                                DeBtn(
                                                    String::from("Set Default"),
                                                    Color::from_rgb_u8(22, 34, 52),
                                                    accent,
                                                    move || {
                                                        s_def.borrow_mut().actions.push(
                                                            UiAction::FilesSetDefault {
                                                                media,
                                                                verb,
                                                                target: tgt_def.clone(),
                                                            },
                                                        );
                                                    },
                                                );
                                            }
                                        }
                                        if is_custom {
                                            let s_rst = Rc::clone(&sr_int);
                                            DeBtn(
                                                String::from("Reset Default"),
                                                Color::from_rgb_u8(46, 26, 36),
                                                Color::from_rgb_u8(251, 113, 133),
                                                move || {
                                                    s_rst.borrow_mut().actions.push(
                                                        UiAction::FilesClearDefault { media, verb },
                                                    );
                                                },
                                            );
                                        }
                                    },
                                );
                            }
                            if !hr.is_empty() && pt.is_empty() {
                                for h in &hr {
                                    let hp = h.path.clone();
                                    let hdr = format!("{}:{}  (score {:.2})", h.path, h.line, h.score);
                                    let sn = h.snippet.clone();
                                    let sr_h = Rc::clone(&sr);
                                    Button(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(19, 29, 48))
                                            .rounded_corners(6.0)
                                            .padding_symmetric(9.0, 6.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sr_h.borrow_mut().actions.push(UiAction::FilesOpen(hp.clone()));
                                        },
                                        move || {
                                            let hdr_row = hdr.clone();
                                            let sn_row = sn.clone();
                                            Column(
                                                Modifier::empty().fill_max_width(),
                                                ColumnSpec::default()
                                                    .vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                                                move || {
                                                    Text(hdr_row.clone(), Modifier::empty(), de_txt(accent, 11.5));
                                                    Text(sn_row.clone(), Modifier::empty(), de_txt(text_primary, 11.5));
                                                },
                                            );
                                        },
                                    );
                                }
                            } else if !pt.is_empty() {
                                let sr_clr = Rc::clone(&sr);
                                let sr_ai = Rc::clone(&sr);
                                let pp_h = pp.clone();
                                let pp_ai = pp.clone();
                                let pt_ai = pt.clone();
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(pp_h.clone(), Modifier::empty(), de_txt(accent, 12.5));
                                        let sc = Rc::clone(&sr_clr);
                                        let sa = Rc::clone(&sr_ai);
                                        let title = pp_ai.clone();
                                        let excerpt: String = pt_ai.chars().take(2400).collect();
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                            move || {
                                                let sc2 = Rc::clone(&sc);
                                                DeBtn(
                                                    String::from("Close"),
                                                    Color::from_rgb_u8(26, 36, 56),
                                                    text_muted,
                                                    move || {
                                                        let mut sh = sc2.borrow_mut();
                                                        sh.files.preview_text.clear();
                                                        sh.files.preview_path.clear();
                                                        sh.notify();
                                                    },
                                                );
                                                let se = Rc::clone(&sc);
                                                let ed_path = title.clone();
                                                let ed_body = excerpt.clone();
                                                DeBtn(
                                                    String::from("Edit in Code"),
                                                    Color::from_rgb_u8(36, 28, 52),
                                                    Color::from_rgb_u8(244, 114, 182),
                                                    move || {
                                                        let base = ed_path
                                                            .rsplit('/')
                                                            .next()
                                                            .unwrap_or("file.txt");
                                                        let is_asm = base.ends_with(".asm")
                                                            || base.ends_with(".s");
                                                        se.borrow_mut().actions.push(
                                                            UiAction::OpenSnippetInEditor {
                                                                name: String::from(base),
                                                                code: ed_body.clone(),
                                                                is_asm,
                                                            },
                                                        );
                                                    },
                                                );
                                                if has_model {
                                                    let sa2 = Rc::clone(&sa);
                                                    let t2 = title.clone();
                                                    let e2 = excerpt.clone();
                                                    DeBtn(
                                                        String::from("Ask AI"),
                                                        Color::from_rgb_u8(14, 96, 128),
                                                        text_primary,
                                                        move || {
                                                            sa2.borrow_mut().actions.push(UiAction::AskAiAbout {
                                                                title: t2.clone(),
                                                                excerpt: e2.clone(),
                                                            });
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    },
                                );
                                Text(pt.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                            } else {
                                Text(
                                    "Click any text file on the left to preview, click a `.zim` file to open it in Kiwix, or click `Index Folder` to build a RAM BM25 + trigram index.",
                                    Modifier::empty(),
                                    de_txt(text_muted, 12.0),
                                );
                            }
                        },
                    );
                },
            );
        },
    );
}

/// Verified pure-Rust TLS 1.3 Web Search & URL Markdown Reader window.
#[composable(no_skip)]
pub fn WebView(
    state: WebUiState,
    input_focused: bool,
    caret_visible: bool,
    has_model: bool,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(129, 140, 248);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            let q = state.query.clone();
            let s_in = Rc::clone(&shared);
            let s_go = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let q_c = q.clone();
                    let si = Rc::clone(&s_in);
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), move || {
                        let si2 = Rc::clone(&si);
                        DeInput(
                            q_c.clone(),
                            "Search live web or enter https://example.com ...",
                            input_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = si2.borrow_mut();
                                sh.desktop.active_input = InputTarget::WebQuery;
                                sh.notify();
                            },
                        );
                    });
                    let sg = Rc::clone(&s_go);
                    DeBtn(
                        String::from("Go"),
                        Color::from_rgb_u8(67, 56, 202),
                        text_primary,
                        move || {
                            sg.borrow_mut().actions.push(UiAction::WebGo);
                        },
                    );
                },
            );

            let eng = state.engine.clone();
            let status = state.status.clone();
            let s_e = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let ec = eng.clone();
                    let se = Rc::clone(&s_e);
                    Row(
                        Modifier::empty(),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            for (k, lbl) in [
                                ("auto", "Auto"),
                                ("wikipedia", "Wikipedia"),
                                ("github", "GitHub"),
                                ("ddg", "DuckDuckGo"),
                            ] {
                                let sei = Rc::clone(&se);
                                DeChip(String::from(lbl), ec == k, accent, move || {
                                    let mut sh = sei.borrow_mut();
                                    sh.web.engine = String::from(k);
                                    sh.notify();
                                });
                            }
                        },
                    );
                    Text(status.clone(), Modifier::empty(), de_txt(text_muted, 11.0));
                },
            );

            let res = state.results.clone();
            let purl = state.page_url.clone();
            let ptxt = state.page_text.clone();
            let sb = Rc::clone(&shared);
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(Color::from_rgb_u8(13, 20, 33))
                    .rounded_corners(8.0)
                    .border(1.0, Color::from_rgb_u8(30, 42, 64), RoundedCornerShape::uniform(8.0))
                    .vertical_scroll(scroll, false)
                    .padding(12.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                move || {
                    if !ptxt.is_empty() {
                        let s_back = Rc::clone(&sb);
                        let s_ai = Rc::clone(&sb);
                        let u_h = purl.clone();
                        let u_ai = purl.clone();
                        let t_ai = ptxt.clone();
                        Row(
                            Modifier::empty().fill_max_width(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                Text(u_h.clone(), Modifier::empty(), de_txt(accent, 12.0));
                                let sb2 = Rc::clone(&s_back);
                                let sa2 = Rc::clone(&s_ai);
                                let u2 = u_ai.clone();
                                let ex: String = t_ai.chars().take(2400).collect();
                                Row(
                                    Modifier::empty(),
                                    RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                    move || {
                                        let sbb = Rc::clone(&sb2);
                                        DeBtn(
                                            String::from("Back"),
                                            Color::from_rgb_u8(26, 36, 56),
                                            text_muted,
                                            move || {
                                                let mut sh = sbb.borrow_mut();
                                                sh.web.page_text.clear();
                                                sh.notify();
                                            },
                                        );
                                        if has_model {
                                            let saa = Rc::clone(&sa2);
                                            let ut = u2.clone();
                                            let ue = ex.clone();
                                            DeBtn(
                                                String::from("Ask AI"),
                                                Color::from_rgb_u8(14, 96, 128),
                                                text_primary,
                                                move || {
                                                    saa.borrow_mut().actions.push(UiAction::AskAiAbout {
                                                        title: ut.clone(),
                                                        excerpt: ue.clone(),
                                                    });
                                                },
                                            );
                                        }
                                    },
                                );
                            },
                        );
                        MarkdownView(ptxt.clone(), accent, 12.5, Rc::clone(&sb));
                    } else if !res.is_empty() {
                        for r in &res {
                            let ru = r.url.clone();
                            let rt = r.title.clone();
                            let rs = r.snippet.clone();
                            let s_open = Rc::clone(&sb);
                            Button(
                                Modifier::empty()
                                    .fill_max_width()
                                    .background(Color::from_rgb_u8(19, 29, 48))
                                    .rounded_corners(7.0)
                                    .padding(10.0),
                                ButtonSpec::default(),
                                move || {
                                    s_open.borrow_mut().actions.push(UiAction::WebFetch(ru.clone()));
                                },
                                {
                                    let ru2 = r.url.clone();
                                    move || {
                                        let rt_row = rt.clone();
                                        let ru_row = ru2.clone();
                                        let rs_row = rs.clone();
                                        Column(
                                            Modifier::empty().fill_max_width(),
                                            ColumnSpec::default()
                                                .vertical_arrangement(LinearArrangement::spaced_by(3.0)),
                                            move || {
                                                Text(rt_row.clone(), Modifier::empty(), de_txt(text_primary, 13.5));
                                                Text(ru_row.clone(), Modifier::empty(), de_txt(accent, 11.0));
                                                if !rs_row.is_empty() {
                                                    Text(rs_row.clone(), Modifier::empty(), de_txt(text_muted, 11.5));
                                                }
                                            },
                                        );
                                    }
                                },
                            );
                        }
                    } else {
                        Text(
                            "Live TLS 1.3 connections verify server X.509 chains against Mozilla root CAs using CMOS RTC UTC time and hardware RDRAND.",
                            Modifier::empty(),
                            de_txt(text_muted, 12.5),
                        );
                    }
                },
            );
        },
    );
}

/// Interactive bare-metal CranScript + Ring-3 x86_64 Sandbox + diagnostic Terminal window.
#[composable(no_skip)]
pub fn TerminalView(
    state: TerminalUiState,
    input_focused: bool,
    caret_visible: bool,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(45, 212, 191);
    let text_primary = Color::from_rgb_u8(226, 238, 248);
    let text_muted = Color::from_rgb_u8(130, 148, 174);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            // Quick clickable preset chips (zero command memorization needed)
            let s_pre = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                move || {
                    for (lbl, cmd) in [
                        ("Help", "help"),
                        ("Sys Info", "sys"),
                        ("Disks & SMART", "smart"),
                        ("Clear", "clear"),
                    ] {
                        let sp = Rc::clone(&s_pre);
                        DeChip(String::from(lbl), false, accent, move || {
                            sp.borrow_mut()
                                .actions
                                .push(UiAction::TerminalExec(String::from(cmd)));
                        });
                    }
                },
            );

            // Output log
            let lines = state.lines.clone();
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(Color::from_rgb_u8(7, 11, 20))
                    .rounded_corners(8.0)
                    .border(1.0, Color::from_rgb_u8(28, 40, 60), RoundedCornerShape::uniform(8.0))
                    .vertical_scroll(scroll, false)
                    .padding(10.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.5)),
                move || {
                    for ln in &lines {
                        let col = match ln.kind {
                            1 => accent,
                            2 => Color::from_rgb_u8(74, 222, 128),
                            3 => Color::from_rgb_u8(251, 113, 133),
                            _ => text_primary,
                        };
                        Text(ln.text.clone(), Modifier::empty(), de_txt(col, 12.0));
                    }
                },
            );

            // Command prompt input
            let inp = state.input.clone();
            let s_in = Rc::clone(&shared);
            let s_run = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(">", Modifier::empty(), de_txt(accent, 14.0));
                    let ic = inp.clone();
                    let si = Rc::clone(&s_in);
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), move || {
                        let si2 = Rc::clone(&si);
                        DeInput(
                            ic.clone(),
                            "help | ls / | smart | zims | asm mov rax, 42; ret | return 6*7;",
                            input_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = si2.borrow_mut();
                                sh.desktop.active_input = InputTarget::TerminalCmd;
                                sh.notify();
                            },
                        );
                    });
                    let sr = Rc::clone(&s_run);
                    DeBtn(
                        String::from("Run"),
                        Color::from_rgb_u8(15, 118, 110),
                        text_primary,
                        move || {
                            let mut s = sr.borrow_mut();
                            match s.terminal.take_submission() {
                                Some(Ok(cmd)) => s.actions.push(UiAction::TerminalExec(cmd)),
                                Some(Err(())) => s.actions.push(UiAction::TerminalOverflow),
                                None => {}
                            }
                        },
                    );
                },
            );
            let _ = text_muted;
        },
    );
}

/// Interactive bare-metal `Code Studio` scratchpad for CranScript and Ring-3 x86_64 assembly.
#[composable(no_skip)]
pub fn EditorView(
    state: EditorUiState,
    name_focused: bool,
    body_focused: bool,
    caret_visible: bool,
    has_model: bool,
    list_scroll: ScrollState,
    body_scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(244, 114, 182);
    let accent_cyan = Color::from_rgb_u8(56, 189, 248);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);
    let accent_rose = Color::from_rgb_u8(251, 113, 133);
    let text_primary = Color::from_rgb_u8(236, 242, 252);
    let text_muted = Color::from_rgb_u8(136, 152, 178);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            // Top action toolbar: filename input + mode toggle + Save + Run + AI Review/Fix
            let fname = state.filename.clone();
            let is_asm = state.is_asm;
            let dirty = state.dirty;
            let has_err = !state.last_error.is_empty();
            let s_bar = Rc::clone(&shared);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let s_nm = Rc::clone(&s_bar);
                    let fn_c = fname.clone();
                    Box(Modifier::empty().width(196.0), BoxSpec::default(), move || {
                        let s_nm2 = Rc::clone(&s_nm);
                        DeInput(
                            fn_c.clone(),
                            "scratch.cs",
                            name_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = s_nm2.borrow_mut();
                                sh.desktop.active_input = InputTarget::EditorName;
                                sh.notify();
                            },
                        );
                    });
                    let s_m1 = Rc::clone(&s_bar);
                    let s_m2 = Rc::clone(&s_bar);
                    let s_sv = Rc::clone(&s_bar);
                    let s_rn = Rc::clone(&s_bar);
                    let s_rv = Rc::clone(&s_bar);
                    let s_fx = Rc::clone(&s_bar);
                    DeChip(String::from("CranScript"), !is_asm, accent_cyan, move || {
                        let mut sh = s_m1.borrow_mut();
                        sh.editor.is_asm = false;
                        sh.editor.status = String::from("Mode: CranScript");
                        sh.notify();
                    });
                    DeChip(String::from("x86 Ring-3"), is_asm, accent, move || {
                        let mut sh = s_m2.borrow_mut();
                        sh.editor.is_asm = true;
                        sh.editor.status = String::from("Mode: x86_64 Ring-3 W^X");
                        sh.notify();
                    });
                    DeBtn(
                        if dirty {
                            String::from("Save /ram*")
                        } else {
                            String::from("Save /ram")
                        },
                        Color::from_rgb_u8(26, 38, 58),
                        if dirty { accent_amber } else { text_primary },
                        move || {
                            s_sv.borrow_mut().actions.push(UiAction::EditorSave);
                        },
                    );
                    DeBtn(
                        String::from("Run"),
                        Color::from_rgb_u8(16, 98, 72),
                        text_primary,
                        move || {
                            s_rn.borrow_mut().actions.push(UiAction::EditorRun);
                        },
                    );
                    if has_model {
                        DeBtn(
                            String::from("Ask AI Review"),
                            Color::from_rgb_u8(14, 84, 114),
                            text_primary,
                            move || {
                                s_rv.borrow_mut().actions.push(UiAction::EditorAskAi(false));
                            },
                        );
                        if has_err {
                            DeBtn(
                                String::from("Ask AI Fix"),
                                Color::from_rgb_u8(102, 28, 48),
                                text_primary,
                                move || {
                                    s_fx.borrow_mut().actions.push(UiAction::EditorAskAi(true));
                                },
                            );
                        }
                    }
                },
            );

            // Split: left sidebar (templates + /ram/ files) + right code editor & live output console
            let ram_files = state.ram_files.clone();
            let cur_name = state.filename.clone();
            let lines = state.lines.clone();
            let cur_line = state.cursor_line;
            let out_txt = state.output.clone();
            let out_ok = state.output_ok;
            let stat_txt = state.status.clone();
            let s_left = Rc::clone(&shared);
            let s_right = Rc::clone(&shared);

            Row(
                Modifier::empty().fill_max_width().weight(1.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                move || {
                    // Left sidebar (196 px)
                    let rf = ram_files.clone();
                    let cn = cur_name.clone();
                    let sl = Rc::clone(&s_left);
                    Column(
                        Modifier::empty()
                            .width(196.0)
                            .fill_max_height()
                            .background(Color::from_rgb_u8(14, 21, 35))
                            .rounded_corners(8.0)
                            .border(
                                1.0,
                                Color::from_rgb_u8(30, 42, 64),
                                RoundedCornerShape::uniform(8.0),
                            )
                            .vertical_scroll(list_scroll, false)
                            .padding(8.0),
                        ColumnSpec::default()
                            .vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                        move || {
                            let s_new = Rc::clone(&sl);
                            DeBtn(
                                String::from("+ New Blank File"),
                                Color::from_rgb_u8(28, 38, 58),
                                accent,
                                move || {
                                    s_new.borrow_mut().actions.push(UiAction::EditorNew);
                                },
                            );
                            Text(
                                "TEMPLATES",
                                Modifier::empty().padding_each(4.0, 6.0, 0.0, 1.0),
                                de_txt(text_muted, 10.0),
                            );
                            for &(tname, t_asm, tsrc) in &EDITOR_TEMPLATES {
                                let active = cn == tname;
                                let sl_t = Rc::clone(&sl);
                                let lbl = String::from(tname);
                                Button(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(if active {
                                            accent.with_alpha(0.20)
                                        } else {
                                            Color::from_rgb_u8(18, 27, 44)
                                        })
                                        .rounded_corners(5.0)
                                        .padding_symmetric(7.0, 4.5),
                                    ButtonSpec::default(),
                                    move || {
                                        sl_t.borrow_mut().actions.push(
                                            UiAction::OpenSnippetInEditor {
                                                name: String::from(tname),
                                                code: String::from(tsrc),
                                                is_asm: t_asm,
                                            },
                                        );
                                    },
                                    move || {
                                        let t = lbl.clone();
                                        let fg = if active {
                                            text_primary
                                        } else if t_asm {
                                            accent
                                        } else {
                                            accent_cyan
                                        };
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default(),
                                            move || {
                                                Text(t.clone(), Modifier::empty(), de_txt(fg, 11.0));
                                            },
                                        );
                                    },
                                );
                            }
                            Text(
                                format!("/RAM FILES ({})", rf.len()),
                                Modifier::empty().padding_each(4.0, 8.0, 0.0, 1.0),
                                de_txt(text_muted, 10.0),
                            );
                            for (path, sz) in &rf {
                                let short = path.trim_start_matches("/ram/");
                                let active = cn == short;
                                let full_p = path.clone();
                                let lbl = format!("{} ({})", short, fmt_size_compact(*sz as u64));
                                let sl_f = Rc::clone(&sl);
                                Button(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(if active {
                                            accent_green.with_alpha(0.20)
                                        } else {
                                            Color::from_rgb_u8(18, 27, 44)
                                        })
                                        .rounded_corners(5.0)
                                        .padding_symmetric(7.0, 4.5),
                                    ButtonSpec::default(),
                                    move || {
                                        sl_f.borrow_mut()
                                            .actions
                                            .push(UiAction::EditorOpen(full_p.clone()));
                                    },
                                    move || {
                                        let t = lbl.clone();
                                        let fg = if active { text_primary } else { accent_green };
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default(),
                                            move || {
                                                Text(t.clone(), Modifier::empty(), de_txt(fg, 11.0));
                                            },
                                        );
                                    },
                                );
                            }
                            if rf.is_empty() {
                                Text(
                                    "Click Save /ram to persist scripts in RAM.",
                                    Modifier::empty().padding_symmetric(4.0, 2.0),
                                    de_txt(text_muted, 10.5),
                                );
                            }
                        },
                    );

                    // Right column: line-numbered code canvas + output console
                    let lns = lines.clone();
                    let ot = out_txt.clone();
                    let st = stat_txt.clone();
                    let sr = Rc::clone(&s_right);
                    Column(
                        Modifier::empty().weight(1.0).fill_max_height(),
                        ColumnSpec::default()
                            .vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            let lns2 = lns.clone();
                            let sr_ed = Rc::clone(&sr);
                            Column(
                                Modifier::empty()
                                    .fill_max_width()
                                    .weight(1.0)
                                    .background(Color::from_rgb_u8(8, 13, 24))
                                    .rounded_corners(8.0)
                                    .border(
                                        1.0,
                                        if body_focused {
                                            accent.with_alpha(0.75)
                                        } else {
                                            Color::from_rgb_u8(34, 48, 72)
                                        },
                                        RoundedCornerShape::uniform(8.0),
                                    )
                                    .vertical_scroll(body_scroll, false)
                                    .padding(8.0),
                                ColumnSpec::default()
                                    .vertical_arrangement(LinearArrangement::spaced_by(1.5)),
                                move || {
                                    for (idx, line) in lns2.iter().enumerate() {
                                        let is_cur = idx == cur_line;
                                        let num = format!("{:>3}", idx + 1);
                                        let shown = if is_cur && body_focused && caret_visible {
                                            format!("{}|", line)
                                        } else if line.is_empty() {
                                            String::from(" ")
                                        } else {
                                            line.clone()
                                        };
                                        let lcol = code_line_color(line, is_asm);
                                        let s_ln = Rc::clone(&sr_ed);
                                        Button(
                                            Modifier::empty()
                                                .fill_max_width()
                                                .background(if is_cur {
                                                    accent.with_alpha(0.12)
                                                } else {
                                                    Color::from_rgb_u8(8, 13, 24)
                                                })
                                                .rounded_corners(3.0)
                                                .padding_symmetric(6.0, 2.0),
                                            ButtonSpec::default(),
                                            move || {
                                                let mut sh = s_ln.borrow_mut();
                                                sh.editor.cursor_line = idx;
                                                sh.desktop.active_input = InputTarget::EditorBody;
                                                sh.caret_visible = true;
                                                sh.notify();
                                            },
                                            move || {
                                                let n_s = num.clone();
                                                let tx = shown.clone();
                                                Row(
                                                    Modifier::empty().fill_max_width(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(10.0),
                                                    ),
                                                    move || {
                                                        Text(
                                                            n_s.clone(),
                                                            Modifier::empty().width(28.0),
                                                            de_txt(
                                                                if is_cur { accent } else { text_muted },
                                                                11.5,
                                                            ),
                                                        );
                                                        Text(
                                                            tx.clone(),
                                                            Modifier::empty(),
                                                            de_txt(lcol, 12.5),
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    }
                                },
                            );

                            // Bottom output console (fixed compact panel)
                            let ot2 = ot.clone();
                            let st2 = st.clone();
                            Column(
                                Modifier::empty()
                                    .fill_max_width()
                                    .height(112.0)
                                    .background(Color::from_rgb_u8(7, 11, 21))
                                    .rounded_corners(8.0)
                                    .border(
                                        1.0,
                                        if out_ok {
                                            Color::from_rgb_u8(30, 52, 60)
                                        } else {
                                            accent_rose.with_alpha(0.65)
                                        },
                                        RoundedCornerShape::uniform(8.0),
                                    )
                                    .padding(9.0),
                                ColumnSpec::default()
                                    .vertical_arrangement(LinearArrangement::spaced_by(3.0)),
                                move || {
                                    let st_hdr = st2.clone();
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default().horizontal_arrangement(
                                            LinearArrangement::SpaceBetween,
                                        ),
                                        move || {
                                            Text(
                                                "OUTPUT",
                                                Modifier::empty(),
                                                de_txt(
                                                    if out_ok { accent_green } else { accent_rose },
                                                    10.0,
                                                ),
                                            );
                                            Text(
                                                st_hdr.clone(),
                                                Modifier::empty(),
                                                de_txt(text_muted, 10.5),
                                            );
                                        },
                                    );
                                    Text(
                                        ot2.clone(),
                                        Modifier::empty(),
                                        de_txt(
                                            if out_ok { text_primary } else { accent_rose },
                                            11.5,
                                        ),
                                    );
                                },
                            );
                        },
                    );
                },
            );
        },
    );
}
