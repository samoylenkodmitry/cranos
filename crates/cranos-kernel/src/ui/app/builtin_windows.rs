use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;

use crate::app_views::{ChatView, EditorView, KiwixView, ModelsView, TerminalView, WebView};
use crate::desktop::{AppId, InputTarget, WinRect};
use crate::desktop_apps::WindowFrame;

use super::super::fingerprint::UiFrameSnapshotCache;
use super::super::shared::{UiHandle, UiShared};
use super::snapshots::{
    chat_state_snapshot, editor_state_snapshot, kiwix_state_snapshot, models_state_snapshot,
    terminal_state_snapshot, web_state_snapshot, window_subtitle,
};
use super::system_props::build_system_view_props;

#[derive(Clone, Copy)]
pub(super) struct WindowFlags {
    pub(super) focused: bool,
    pub(super) floating: bool,
    pub(super) maximized: bool,
    pub(super) active_input: InputTarget,
    pub(super) cursor: TextEdit,
}

pub(super) struct WorkspaceHandles {
    pub(super) shared: Rc<RefCell<UiShared>>,
    pub(super) cache: Rc<RefCell<UiFrameSnapshotCache>>,
}

pub(super) fn render_builtin_window(
    id: AppId,
    rect: WinRect,
    flags: WindowFlags,
    rev: MutableState<u64>,
    sc: ScrollState,
    sc_fs_prev: ScrollState,
    handles: WorkspaceHandles,
) {
    let WorkspaceHandles { shared, cache } = handles;
    let is_foc = flags.focused;
    let floating = flags.floating;
    let is_max = flags.maximized;
    let active_input = flags.active_input;
    let cursor = flags.cursor;
    // Only the field that gets the keys has the text cursor.
    let typing = move |target| (is_foc && active_input == target).then_some(cursor);
    let s_win = Rc::clone(&shared);

    if id == AppId::Files {
        let (disks, subtitle) = {
            let s = shared.borrow();
            let disks = crate::files_ui::disks(&s);
            let title = crate::files_ui::title(&s.files, disks);
            (disks, title)
        };
        let sh = Rc::clone(&shared);
        WindowFrame(
            id,
            rect,
            subtitle,
            is_foc,
            floating,
            is_max,
            s_win,
            move || {
                let (fs, hm) = {
                    let s = sh.borrow();
                    (s.files.clone(), s.sys.has_model)
                };
                crate::files_ui::FilesView(
                    fs,
                    disks,
                    crate::files_ui::Cursors {
                        search: typing(InputTarget::FilesSearch),
                        name: typing(InputTarget::FilesName),
                    },
                    hm,
                    rect.w,
                    sc_fs_prev,
                    UiHandle(Rc::clone(&sh)),
                );
            },
        );
        return;
    }

    let subtitle = window_subtitle(id, &shared, &cache);
    match id {
        AppId::Guest => {
            let controls = Rc::clone(&s_win);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    crate::live_window::GuestView(rev.get(), sc, Rc::clone(&controls));
                },
            );
        }
        AppId::Chat => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let state = chat_state_snapshot(&sh, &sc_cache, typing(InputTarget::ChatDraft));
                    ChatView(state, sc, Rc::clone(&sh));
                },
            );
        }
        AppId::Kiwix => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let (kw, hm) = kiwix_state_snapshot(&sh, &sc_cache);
                    KiwixView(kw, typing(InputTarget::KiwixQuery), hm, sc, Rc::clone(&sh));
                },
            );
        }
        AppId::Files => {}
        AppId::Editor => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let (ed, caret_visible, hm) = editor_state_snapshot(&sh, &sc_cache);
                    EditorView(
                        ed,
                        typing(InputTarget::EditorName),
                        typing(InputTarget::EditorBody),
                        caret_visible,
                        hm,
                        sc,
                        Rc::clone(&sh),
                    );
                },
            );
        }
        AppId::Web => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let (wb, hm) = web_state_snapshot(&sh, &sc_cache);
                    WebView(wb, typing(InputTarget::WebQuery), hm, sc, Rc::clone(&sh));
                },
            );
        }
        AppId::Models => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let state = models_state_snapshot(&sh, &sc_cache);
                    ModelsView(state, sc, Rc::clone(&sh));
                },
            );
        }
        AppId::Triage => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let props = {
                        let sh_b = sh.borrow();
                        let mut cache = sc_cache.borrow_mut();
                        Rc::new(build_system_view_props(
                            &sh_b,
                            active_input,
                            cursor,
                            &mut cache,
                        ))
                    };
                    crate::system_ui::SystemWindowView(props, sc, Rc::clone(&sh));
                },
            );
        }
        AppId::Terminal => {
            let sh = Rc::clone(&shared);
            let sc_cache = Rc::clone(&cache);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let tm = terminal_state_snapshot(&sh, &sc_cache);
                    TerminalView(tm, typing(InputTarget::TerminalCmd), sc, Rc::clone(&sh));
                },
            );
        }
        AppId::ComposeApp => {
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    crate::compose_rt::ComposeAppsView(rev.get());
                },
            );
        }
        AppId::CranVr => {
            let sh = Rc::clone(&shared);
            WindowFrame(
                id,
                rect,
                subtitle,
                is_foc,
                floating,
                is_max,
                s_win,
                move || {
                    let (vr_snap, page_id) = {
                        let sh_b = sh.borrow();
                        (Rc::clone(&sh_b.vr_menu), sh_b.vr_page_id.clone())
                    };
                    crate::cranvr_ui::CranVrWindowView(vr_snap, page_id, sc, Rc::clone(&sh));
                },
            );
        }
    }
}
