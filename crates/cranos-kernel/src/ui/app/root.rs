use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::{key, prelude::*};
use cranpose_foundation::PointerButton;

use crate::desktop::{ALL_APPS, APP_COUNT, AppId, DOCK_AREA_H, LayoutMode, TOP_BAR_H, WinRect};
use crate::shell_ui;

use super::super::fingerprint::UiFrameSnapshotCache;
use super::super::shared::UiHandle;
use super::builtin_windows::{WindowFlags, WorkspaceHandles, render_builtin_window};

#[composable]
pub fn CranosApp(handle: UiHandle) {
    let shared = handle.0;
    cranos_shell::theme::FollowLook();
    let rev = rememberMutableStateOf(|| 0u64);
    let rects_scratch =
        remember(|| Rc::new(RefCell::new(Vec::with_capacity(APP_COUNT)))).with(|r| Rc::clone(r));
    let snap_cache =
        remember(|| Rc::new(RefCell::new(UiFrameSnapshotCache::new()))).with(|c| Rc::clone(c));
    // Unconditional fixed slot order for per-window ScrollStates
    let sc0 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc1 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc2 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc3 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc4 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc5 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc6 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc7 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc8 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc9 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc10 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc_fs_prev = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let win_scrolls: [ScrollState; APP_COUNT] =
        [sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, sc8, sc9, sc10];

    {
        let mut s = shared.borrow_mut();
        if s.rev_state.is_none() {
            s.rev_state = Some(rev);
        }
        for i in 0..APP_COUNT {
            if s.win_scrolls[i].is_none() {
                s.win_scrolls[i] = Some(win_scrolls[i]);
            }
        }
        if s.files_preview_scroll.is_none() {
            s.files_preview_scroll = Some(sc_fs_prev);
        }
    }
    let _ = rev.get();
    crate::gpu_compositor::count_ui_composition();
    cranpose::remember(|| {
        crate::clipboard::install_cranpose_clipboard();
    });
    let handle = UiHandle(Rc::clone(&shared));

    // Snapshot only the workspace dimensions in the outer frame; per-window state is read
    // lazily inside the visible-window loop so closed built-in apps incur zero per-frame clones.
    let (ws_w, screen_h) = {
        let s = shared.borrow();
        (
            s.desktop.workspace_w(),
            s.desktop.workspace_h() + TOP_BAR_H + DOCK_AREA_H,
        )
    };

    Box(
        Modifier::empty().fill_max_size(),
        BoxSpec::default(),
        move || {
            shell_ui::Wallpaper(ws_w, screen_h);
            let shared = Rc::clone(&shared);
            let bar = handle.clone();
            let rects_col = Rc::clone(&rects_scratch);
            let snap_col = Rc::clone(&snap_cache);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    shell_ui::MenuBar(rev.get(), bar.clone());

                    // Workspace: windows and the launcher
                    let s_ws = Rc::clone(&shared);
                    let s_bg = Rc::clone(&s_ws);
                    let rects_ws = Rc::clone(&rects_col);
                    let snap_ws = Rc::clone(&snap_col);
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .clip_to_bounds()
                            .pointer_input((), move |scope| {
                                let s_bg = Rc::clone(&s_bg);
                                async move {
                                    scope
                                        .await_pointer_event_scope(|await_scope| async move {
                                            loop {
                                                let ev = await_scope.await_pointer_event().await;
                                                if ev.kind
                                                    == PointerEventKind::ButtonDown(
                                                        PointerButton::Secondary,
                                                    )
                                                {
                                                    let mut st = s_bg.borrow_mut();
                                                    st.desktop.open_context_menu(
                                                        ev.global_position.x,
                                                        ev.global_position.y,
                                                    );
                                                    st.notify();
                                                }
                                            }
                                        })
                                        .await;
                                }
                            }),
                        BoxSpec::default(),
                        move || {
                            // Snapshot lightweight desktop layout metadata once; heavy per-app
                            // payloads are borrowed only for windows that are actually visible.
                            let mut rects = [(
                                AppId::Chat,
                                WinRect {
                                    x: 0.0,
                                    y: 0.0,
                                    w: 0.0,
                                    h: 0.0,
                                },
                            ); APP_COUNT];
                            let (
                                rect_count,
                                focused_app,
                                floating,
                                active_input,
                                cursor,
                                win_max,
                                front,
                            ) = {
                                let s = s_ws.borrow();
                                let max_flags =
                                    ALL_APPS.map(|id| s.desktop.windows[id.index()].maximized);
                                let n = {
                                    let mut buf = rects_ws.borrow_mut();
                                    s.desktop.visible_rects_into(&mut buf);
                                    let n = buf.len().min(APP_COUNT);
                                    rects[..n].copy_from_slice(&buf[..n]);
                                    n
                                };
                                (
                                    n,
                                    s.desktop.focused(),
                                    s.desktop.layout == LayoutMode::Floating,
                                    s.desktop.active_input,
                                    s.cursor(),
                                    max_flags,
                                    s.desktop.active_native_window,
                                )
                            };
                            let guest_ends = crate::live_window::common_window_ends();
                            for &(id, rect) in &rects[..rect_count] {
                                if id == AppId::Guest && guest_ends {
                                    continue;
                                }
                                let flags = WindowFlags {
                                    focused: focused_app == Some(id),
                                    floating,
                                    maximized: win_max[id.index()],
                                    active_input,
                                    cursor,
                                };
                                let sc = win_scrolls[id.index()];
                                let handles = WorkspaceHandles {
                                    shared: Rc::clone(&s_ws),
                                    cache: Rc::clone(&snap_ws),
                                };
                                key(id.index(), || {
                                    render_builtin_window(
                                        id, rect, flags, rev, sc, sc_fs_prev, handles,
                                    );
                                });
                            }

                            crate::live_window::V2Windows(rev.get(), Rc::clone(&s_ws));
                            crate::tasks::TaskWindows(crate::tasks::view_revision(), front);
                            crate::compose_rt::ComposeWindows(
                                crate::compose_rt::view_revision(),
                                front,
                            );
                            crate::interactive::Windows(crate::interactive::revision(), front);
                            crate::native::Windows(crate::native::revision(), front);
                            crate::embedded_apps::mount_all();
                        },
                    );

                    if !crate::live_window::has_focused_fullscreen_v2_window()
                        || bar.0.borrow().desktop.has_popover()
                    {
                        crate::dock_ui::DockArea(rev.get(), bar.clone());
                    }
                },
            );
            crate::launcher::LauncherWindow(rev.get(), handle.clone());
            shell_ui::Popovers(rev.get(), handle.clone());
        },
    );
}
