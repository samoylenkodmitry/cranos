use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::str_char_count_fast;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_article_range_into, write_counted_header_into, write_library_hit_place_into,
    write_prefixed_str_into, write_prefixed_u64_into,
};
use cranos_shell::controls::{
    ButtonKind, ContentBar, EmptyState, IconButton, PushButton, ResultRow, Segments, Separator,
    SidebarHeader, SidebarRow, StatusBar, TextField, Toolbar,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, size, space, text};
use cranpose::prelude::*;

use crate::desktop::{InputTarget, KiwixUiState};
use crate::ui::UiAction;
use crate::ui_kit::{Shared, act, edit, type_into};

use super::common::{PAGE, ask_ai_lazy, document, page, split_window};

/// Offline archives in the sidebar, with a search and a reader.
#[composable(no_skip)]
pub fn KiwixView(
    state: Rc<KiwixUiState>,
    typing: Option<TextEdit>,
    has_model: bool,
    scroll: ScrollState,
    shared: Shared,
) {
    split_window(
        state,
        shared,
        move |state, shared| archives(state, shared),
        move |state, shared| {
            let reading = !state.article_text.is_empty();
            let has_history = reading && !state.history.is_empty();
            let (st, sh) = (Rc::clone(state), Rc::clone(shared));
            Toolbar(move || {
                let sh2 = Rc::clone(&sh);
                IconButton(
                    "library:back".into(),
                    "Back".into(),
                    Symbol::Left,
                    false,
                    reading,
                    move || {
                        let mut s = sh2.borrow_mut();
                        if has_history {
                            s.actions.push(UiAction::KiwixHistoryBack);
                        } else {
                            s.kiwix.article_text.clear();
                        }
                        s.notify();
                    },
                );
                let field = Modifier::empty().weight(1.0);
                let hint = String::from("Search the offline archives");
                let focus = type_into(&sh, InputTarget::KiwixQuery);
                TextField(
                    "library:query".into(),
                    Some(Symbol::Search),
                    st.query.clone(),
                    hint,
                    typing,
                    field,
                    focus,
                );
                const MODES: [(&str, &str); 3] =
                    [("auto", "Best"), ("fulltext", "Text"), ("prefix", "Title")];
                let at = MODES
                    .iter()
                    .position(|(key, _)| *key == st.mode)
                    .unwrap_or(0);
                let sh2 = Rc::clone(&sh);
                Segments(
                    "library:mode".into(),
                    Vec::from(MODES.map(|(_, name)| String::from(name))),
                    at,
                    move |index| {
                        edit(&sh2, move |s| s.kiwix.mode = MODES[index].0.into())();
                    },
                );
                PushButton(
                    "library:search".into(),
                    "Search".into(),
                    ButtonKind::Primary,
                    true,
                    act(&sh, UiAction::KiwixSearch),
                );
            });
            let (st, sh) = (Rc::clone(state), Rc::clone(shared));
            if reading {
                article(&st, has_model, &sh);
            }
            page(
                Modifier::empty().fill_max_width().weight(1.0),
                palette().content,
                scroll,
                space::XS,
                move || {
                    if reading {
                        document(st.article_text.clone(), &sh);
                    } else if st.hits.is_empty() {
                        let help = "Choose an archive, type some words and press Return.";
                        EmptyState(Symbol::Search, "Offline Library".into(), help.into(), || {});
                    } else {
                        for (index, hit) in st.hits.iter().enumerate() {
                            let st_hit = Rc::clone(&st);
                            let open = edit(&sh, move |s| {
                                if let Some(h) = st_hit.hits.get(index) {
                                    s.actions.push(UiAction::KiwixOpen {
                                        archive: h.archive.clone(),
                                        path: h.path.clone(),
                                        offset: 0,
                                    });
                                }
                            });
                            let mut place = String::with_capacity(
                                hit.archive.len() + hit.path.len() + hit.source.len() + 6,
                            );
                            write_library_hit_place_into(
                                &mut place,
                                &hit.archive,
                                &hit.path,
                                hit.source,
                            );
                            let mut tag = String::with_capacity(20);
                            write_prefixed_u64_into(&mut tag, "library:hit:", index as u64);
                            ResultRow(
                                tag,
                                hit.title.clone(),
                                place,
                                String::new(),
                                index % 2 == 1,
                                open,
                            );
                        }
                    }
                },
            );
            StatusBar(state.status.clone());
        },
    );
}

fn archives(state: &Rc<KiwixUiState>, shared: &Shared) {
    SidebarHeader("Library".into());
    let all = state.selected_archive == "all";
    let pick_all = edit(shared, |s| {
        s.kiwix.selected_archive.clear();
        s.kiwix.selected_archive.push_str("all");
    });
    SidebarRow(
        "library:all".into(),
        Symbol::Grid,
        None,
        "Newest Archives".into(),
        all,
        pick_all,
    );
    SidebarRow(
        "library:scan".into(),
        Symbol::Restart,
        None,
        "Scan Disks".into(),
        false,
        act(shared, UiAction::KiwixRescan),
    );
    if !state.catalog.is_empty() {
        let mut hdr = String::with_capacity(20);
        write_counted_header_into(&mut hdr, "Archives", state.catalog.len());
        SidebarHeader(hdr);
    }
    for (index, archive) in state.catalog.iter().enumerate() {
        let name = archive
            .filename
            .strip_suffix(".zim")
            .unwrap_or(&archive.filename);
        let selected = state.selected_archive == archive.filename;
        let mut tag = String::with_capacity(16 + name.len());
        write_prefixed_str_into(&mut tag, "library:archive:", name);
        let st_arch = Rc::clone(state);
        let pick = edit(shared, move |s| {
            if let Some(a) = st_arch.catalog.get(index) {
                s.kiwix.selected_archive.clone_from(&a.filename);
            }
        });
        SidebarRow(tag, Symbol::Document, None, name.into(), selected, pick);
    }
}

fn article(state: &Rc<KiwixUiState>, has_model: bool, shared: &Shared) {
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    ContentBar(st.article_title.clone(), move || {
        if st.article_total > PAGE {
            let end =
                (st.article_offset + str_char_count_fast(&st.article_text)).min(st.article_total);
            let mut shown = String::with_capacity(32);
            write_article_range_into(&mut shown, st.article_offset + 1, end, st.article_total);
            Text(
                shown,
                Modifier::empty(),
                text(palette().label_secondary, size::CAPTION),
            );
            let (at, total) = (st.article_offset, st.article_total);
            let st_prev = Rc::clone(&st);
            let previous = edit(&sh, move |s| {
                s.actions.push(UiAction::KiwixOpen {
                    archive: st_prev.article_archive.clone(),
                    path: st_prev.article_path.clone(),
                    offset: at.saturating_sub(PAGE),
                });
            });
            IconButton(
                "library:previous".into(),
                "Previous part".into(),
                Symbol::Up,
                false,
                at > 0,
                previous,
            );
            let st_next = Rc::clone(&st);
            let next = edit(&sh, move |s| {
                s.actions.push(UiAction::KiwixOpen {
                    archive: st_next.article_archive.clone(),
                    path: st_next.article_path.clone(),
                    offset: at + PAGE,
                });
            });
            IconButton(
                "library:next".into(),
                "Next part".into(),
                Symbol::Down,
                false,
                at + PAGE < total,
                next,
            );
        }
        if has_model {
            let ask = ask_ai_lazy(&sh, &st, |s| (&s.article_title, &s.article_text));
            PushButton(
                "library:ask".into(),
                "Ask AI".into(),
                ButtonKind::Normal,
                true,
                ask,
            );
        }
        let results = edit(&sh, |s| s.kiwix.article_text.clear());
        PushButton(
            "library:results".into(),
            "Show Results".into(),
            ButtonKind::Normal,
            true,
            results,
        );
    });
    Separator(0.0);
}
