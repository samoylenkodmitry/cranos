use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::ui_cranvr_subtitle;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{write_kiwix_subtitle_into, write_suffixed_str_into};
use cranpose::{key, prelude::*};
use cranpose_foundation::PointerButton;

use crate::app_views::{
    ChatState, ChatView, EditorView, KiwixView, ModelsState, ModelsView, TerminalView, WebView,
};
use crate::desktop::{
    ALL_APPS, APP_COUNT, AppId, DOCK_AREA_H, InputTarget, LayoutMode, TOP_BAR_H, WinRect,
};
use crate::desktop_apps::WindowFrame;
use crate::shell_ui;

use super::fingerprint::{
    UiFrameSnapshotCache, empty_audio_snapshot, empty_wifi_info, fp_chat, fp_chat_messages,
    fp_container_editor, fp_discovered_models, fp_editor, fp_kiwix, fp_models, fp_storage, fp_str,
    fp_str_slice, fp_sys, fp_terminal, fp_web,
};
use super::shared::{UiHandle, UiShared};
use super::types::WifiUiSnapshot;

fn build_system_view_props(
    sh_b: &UiShared,
    active_input: InputTarget,
    cursor: TextEdit,
    cache: &mut UiFrameSnapshotCache,
) -> crate::system_ui::SystemViewProps {
    use crate::system_ui::SystemTab;
    let tab = sh_b.system_tab;
    let needs_cfg = matches!(
        tab,
        SystemTab::General
            | SystemTab::Appearance
            | SystemTab::Apps
            | SystemTab::Storage
            | SystemTab::Keyboard
            | SystemTab::Shortcuts
            | SystemTab::Displays
    );
    let needs_storage = tab == SystemTab::Storage;
    let needs_installer = tab == SystemTab::Installer;
    let needs_triage = tab == SystemTab::Triage;
    let needs_network = tab == SystemTab::Network;
    let needs_audio = tab == SystemTab::Audio;
    let needs_displays = tab == SystemTab::Displays;
    let needs_sys = matches!(tab, SystemTab::General | SystemTab::Triage);
    let needs_hotkeys = matches!(tab, SystemTab::Keyboard | SystemTab::Shortcuts);
    crate::system_ui::SystemViewProps {
        tab,
        cfg: if needs_cfg {
            let mut h = UiFingerprintHasher::new();
            h.write_u64(crate::system_config::revision());
            cache
                .cfg
                .get_or_build(h.finish(), crate::system_config::snapshot)
        } else {
            Rc::clone(&cache.empty_cfg)
        },
        storage: if needs_storage {
            cache
                .storage
                .get_or_build(fp_storage(&sh_b.storage_snapshot), || {
                    sh_b.storage_snapshot.clone()
                })
        } else {
            Rc::clone(&cache.empty_storage)
        },
        container_editor: if needs_storage {
            sh_b.container_editor.as_ref().map(|d| {
                cache
                    .container_editor
                    .get_or_build(fp_container_editor(d), || d.clone())
            })
        } else {
            None
        },
        installer_query: if needs_installer {
            cache.installer_query.get_or_update(&sh_b.installer_query)
        } else {
            Rc::clone(&cache.empty_str)
        },
        installer: if needs_installer {
            Rc::new(crate::app_installer::snapshot())
        } else {
            Rc::clone(&cache.empty_installer)
        },
        report: if needs_triage {
            cache
                .triage_report
                .get_or_build_rc(fp_str(&sh_b.triage_report), || {
                    Rc::from(sh_b.triage_report.as_str())
                })
        } else {
            Rc::clone(&cache.empty_str)
        },
        memory: if needs_triage {
            crate::memory_check::report()
        } else {
            cranos_runtime::memory_check::Report::default()
        },
        has_model: sh_b.sys.has_model,
        sys: if needs_sys {
            cache
                .sys
                .get_or_build(fp_sys(&sh_b.sys), || sh_b.sys.clone())
        } else {
            Rc::clone(&cache.empty_sys)
        },
        power_label: if tab == SystemTab::General {
            cache.power_label.get_or_update(&sh_b.power_label)
        } else {
            Rc::clone(&cache.empty_str)
        },
        ring0_unlocked: sh_b.ring0_unlocked,
        vr_connected: needs_displays && crate::vr_runtime::is_connected(),
        display_outputs: if needs_displays {
            sh_b.display_outputs.as_ref().map(Rc::clone)
        } else {
            None
        },
        virtual_displays: Rc::clone(&sh_b.virtual_displays),
        interfaces: if needs_network {
            crate::net::interface_summaries()
        } else {
            Vec::new()
        },
        wifi_info: if needs_network {
            crate::wifi::status_info()
        } else {
            empty_wifi_info()
        },
        wifi_scans: if needs_network {
            crate::wifi::scan_results()
        } else {
            Vec::new()
        },
        wifi_saved: if needs_network {
            crate::wifi::saved_profiles()
        } else {
            Vec::new()
        },
        wifi_ui: if needs_network {
            sh_b.wifi.redacted_snapshot()
        } else {
            WifiUiSnapshot::default()
        },
        audio: if needs_audio {
            crate::audio::snapshot()
        } else {
            empty_audio_snapshot()
        },
        input: (active_input, cursor),
        hotkey_recording_id: if needs_hotkeys {
            cache
                .hotkey_recording_id
                .get_or_update_opt(sh_b.hotkey_recording_id.as_deref())
        } else {
            None
        },
    }
}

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
                                let is_foc = focused_app == Some(id);
                                // Only the field that gets the keys has the text cursor.
                                let typing = move |target| {
                                    (is_foc && active_input == target).then_some(cursor)
                                };
                                let is_max = win_max[id.index()];
                                let (files_disks, subtitle) = match id {
                                    // The toolbar of the chat names the model.
                                    AppId::Chat
                                    | AppId::Web
                                    | AppId::Models
                                    | AppId::Triage
                                    | AppId::Terminal => (None, String::new()),
                                    AppId::Kiwix => {
                                        let s = s_ws.borrow();
                                        let count = s.kiwix.catalog.len();
                                        let total_bytes: u64 =
                                            s.kiwix.catalog.iter().map(|z| z.size_bytes).sum();
                                        let mut h = UiFingerprintHasher::new();
                                        h.write_usize(count);
                                        h.write_u64(total_bytes);
                                        let mut cache = snap_ws.borrow_mut();
                                        let text =
                                            cache.kiwix_subtitle.get_or_write(h.finish(), |out| {
                                                write_kiwix_subtitle_into(out, count, total_bytes)
                                            });
                                        (None, String::from(text))
                                    }
                                    AppId::Files => {
                                        let s = s_ws.borrow();
                                        let disks = crate::files_ui::disks(&s);
                                        let title = crate::files_ui::title(&s.files, disks);
                                        (Some(disks), title)
                                    }
                                    AppId::Editor => {
                                        let s = s_ws.borrow();
                                        let mut h = UiFingerprintHasher::new();
                                        h.write_str(&s.editor.filename);
                                        h.write_bool(s.editor.dirty);
                                        let mut cache = snap_ws.borrow_mut();
                                        let title =
                                            cache.editor_subtitle.get_or_write(h.finish(), |out| {
                                                if s.editor.dirty {
                                                    write_suffixed_str_into(
                                                        out,
                                                        &s.editor.filename,
                                                        " (changed)",
                                                    );
                                                } else {
                                                    out.push_str(&s.editor.filename);
                                                }
                                            });
                                        (None, String::from(title))
                                    }
                                    AppId::Guest => (None, crate::live_window::subtitle()),
                                    AppId::ComposeApp => {
                                        (None, crate::compose_rt::active_app_name())
                                    }
                                    AppId::CranVr => (
                                        None,
                                        String::from(ui_cranvr_subtitle(
                                            crate::vr_runtime::is_connected(),
                                        )),
                                    ),
                                };

                                let s_win = Rc::clone(&s_ws);
                                let sc = win_scrolls[id.index()];
                                key(id.index(), || match id {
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
                                                crate::live_window::GuestView(
                                                    rev.get(),
                                                    sc,
                                                    Rc::clone(&controls),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Chat => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let state = {
                                                    let s = sh.borrow();
                                                    let msg_fp = fp_chat_messages(&s.messages);
                                                    let fp = fp_chat(&s, msg_fp);
                                                    let cur = typing(InputTarget::ChatDraft);
                                                    let mut cache = sc_cache.borrow_mut();
                                                    if let Some((c_fp, c_cur, ref rc)) = cache.chat
                                                        && c_fp == fp
                                                        && c_cur == cur
                                                    {
                                                        Rc::clone(rc)
                                                    } else {
                                                        let messages = cache
                                                            .chat_messages
                                                            .get_or_clone(msg_fp, &s.messages);
                                                        let draft = cache
                                                            .chat_draft
                                                            .get_or_update(&s.draft);
                                                        let scripts =
                                                            cache.ai_scripts.get_or_clone(
                                                                fp_str_slice(&s.ai_scripts),
                                                                &s.ai_scripts,
                                                            );
                                                        let sys = cache
                                                            .sys
                                                            .get_or_build(fp_sys(&s.sys), || {
                                                                s.sys.clone()
                                                            });
                                                        let built = Rc::new(ChatState {
                                                            messages,
                                                            scripts,
                                                            draft,
                                                            phase: s.phase,
                                                            thinking: s.thinking,
                                                            tools_enabled: s.tools_enabled,
                                                            loop_label: s.loopcd_label,
                                                            sys,
                                                            cursor: cur,
                                                        });
                                                        cache.chat =
                                                            Some((fp, cur, Rc::clone(&built)));
                                                        built
                                                    }
                                                };
                                                ChatView(state, sc, Rc::clone(&sh));
                                            },
                                        );
                                    }
                                    AppId::Kiwix => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (kw, hm) = {
                                                    let s = sh.borrow();
                                                    let kw =
                                                        sc_cache.borrow_mut().kiwix.get_or_build(
                                                            fp_kiwix(&s.kiwix),
                                                            || s.kiwix.clone(),
                                                        );
                                                    (kw, s.sys.has_model)
                                                };
                                                KiwixView(
                                                    kw,
                                                    typing(InputTarget::KiwixQuery),
                                                    hm,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Files => {
                                        let sh = Rc::clone(&s_ws);
                                        let disks = files_disks.expect("files disks");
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
                                    }
                                    AppId::Editor => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (ed, caret_visible, hm) = {
                                                    let s = sh.borrow();
                                                    let ed =
                                                        sc_cache.borrow_mut().editor.get_or_build(
                                                            fp_editor(&s.editor),
                                                            || s.editor.clone(),
                                                        );
                                                    (ed, s.caret_visible, s.sys.has_model)
                                                };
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
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (wb, hm) = {
                                                    let s = sh.borrow();
                                                    let wb = sc_cache
                                                        .borrow_mut()
                                                        .web
                                                        .get_or_build(fp_web(&s.web), || {
                                                            s.web.clone()
                                                        });
                                                    (wb, s.sys.has_model)
                                                };
                                                WebView(
                                                    wb,
                                                    typing(InputTarget::WebQuery),
                                                    hm,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Models => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let state = {
                                                    let s = sh.borrow();
                                                    let mut cache = sc_cache.borrow_mut();
                                                    let fp = fp_models(&s);
                                                    if cache.models.is_valid_for(fp) {
                                                        cache
                                                            .models
                                                            .get_or_build(fp, || unreachable!())
                                                    } else {
                                                        let models =
                                                            cache.discovered_models.get_or_clone(
                                                                fp_discovered_models(
                                                                    &s.discovered_models,
                                                                ),
                                                                &s.discovered_models,
                                                            );
                                                        let gpu_status = cache
                                                            .gpu_status
                                                            .get_or_update(&s.gpu_status);
                                                        cache.models.get_or_build(fp, || {
                                                            ModelsState {
                                                                models,
                                                                active: s.active_model_idx,
                                                                gpu_ready: s.gpu_ready,
                                                                gpu_status,
                                                                loading: s.loading_progress.clone(),
                                                                error: s.load_error.clone(),
                                                                scanned: s.models_scanned,
                                                            }
                                                        })
                                                    }
                                                };
                                                ModelsView(state, sc, Rc::clone(&sh));
                                            },
                                        );
                                    }
                                    AppId::Triage => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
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
                                                crate::system_ui::SystemWindowView(
                                                    props,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Terminal => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let tm = {
                                                    let s = sh.borrow();
                                                    sc_cache.borrow_mut().terminal.get_or_build(
                                                        fp_terminal(&s.terminal),
                                                        || s.terminal.clone(),
                                                    )
                                                };
                                                TerminalView(
                                                    tm,
                                                    typing(InputTarget::TerminalCmd),
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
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
                                        let sh = Rc::clone(&s_ws);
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
                                                    (
                                                        Rc::clone(&sh_b.vr_menu),
                                                        sh_b.vr_page_id.clone(),
                                                    )
                                                };
                                                crate::cranvr_ui::CranVrWindowView(
                                                    vr_snap,
                                                    page_id,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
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
