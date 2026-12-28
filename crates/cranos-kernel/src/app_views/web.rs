use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{
    ButtonKind, ContentBar, EmptyState, IconButton, Note, PushButton, ResultRow, Separator,
    StatusBar, TextField, Toolbar,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, space};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget, WebUiState};
use crate::ui::UiAction;
use crate::ui_kit::{NetworkHelp, PopUp, Shared, act, choice, edit, type_into};

use super::common::{ask_ai_lazy, document, page, window};

/// Web search and page reader.
#[composable(no_skip)]
pub fn WebView(
    state: Rc<WebUiState>,
    typing: Option<TextEdit>,
    has_model: bool,
    scroll: ScrollState,
    shared: Shared,
) {
    window(move || {
        let reading = !state.page_text.is_empty();
        let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
        Toolbar(move || {
            let back = edit(&sh, |s| s.web.page_text.clear());
            IconButton(
                "web:back".into(),
                "Back to the results".into(),
                Symbol::Left,
                false,
                reading,
                back,
            );
            let field = Modifier::empty().weight(1.0);
            let hint = String::from("Search or enter an address");
            let focus = type_into(&sh, InputTarget::WebQuery);
            TextField(
                "web:query".into(),
                Some(Symbol::Globe),
                st.query.clone(),
                hint,
                typing,
                field,
                focus,
            );
            let engines = [
                ("auto", "Any engine"),
                ("wikipedia", "Wikipedia"),
                ("github", "GitHub"),
                ("ddg", "DuckDuckGo"),
            ];
            let engines = engines.map(|(key, name)| {
                choice(
                    name,
                    st.engine == key,
                    edit(&sh, move |s| s.web.engine = key.into()),
                )
            });
            PopUp(&sh, "web:engine", "Search engine", engines.into());
            PushButton(
                "web:go".into(),
                "Go".into(),
                ButtonKind::Primary,
                true,
                act(&sh, UiAction::WebGo),
            );
        });
        let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
        if reading {
            let (st_bar, sh_bar) = (Rc::clone(&st), Rc::clone(&sh));
            ContentBar(st.page_url.clone(), move || {
                if has_model {
                    PushButton(
                        "web:ask".into(),
                        "Ask AI".into(),
                        ButtonKind::Normal,
                        true,
                        ask_ai_lazy(&sh_bar, &st_bar, |s| (&s.page_url, &s.page_text)),
                    );
                }
            });
            Separator(0.0);
        }
        page(
            Modifier::empty().fill_max_width().weight(1.0),
            palette().content,
            scroll,
            space::XS,
            move || {
                if reading {
                    if let Some(failure) = &st.failure {
                        Note(failure.text.into(), palette().orange);
                        NetworkHelp(&sh, "web", failure);
                    }
                    document(st.page_text.clone(), &sh);
                } else {
                    if st.results.is_empty() {
                        if let Some(failure) = &st.failure {
                            let (sh, st_fail) = (Rc::clone(&sh), Rc::clone(&st));
                            EmptyState(
                                Symbol::Globe,
                                failure.text.into(),
                                String::new(),
                                move || {
                                    if let Some(failure) = &st_fail.failure {
                                        NetworkHelp(&sh, "web", failure);
                                    }
                                },
                            );
                        } else {
                            let help = "Type some words or an address. Each page opens as text.";
                            EmptyState(Symbol::Globe, AppId::Web.name().into(), help.into(), || {});
                        }
                    } else if let Some(failure) = &st.failure {
                        Note(failure.text.into(), palette().orange);
                        NetworkHelp(&sh, "web", failure);
                    }
                    for (index, hit) in st.results.iter().enumerate() {
                        let st_hit = Rc::clone(&st);
                        let open = edit(&sh, move |s| {
                            if let Some(h) = st_hit.results.get(index) {
                                s.actions.push(UiAction::WebFetch(h.url.clone()));
                            }
                        });
                        let mut tag = String::with_capacity(16);
                        write_prefixed_u64_into(&mut tag, "web:hit:", index as u64);
                        ResultRow(
                            tag,
                            hit.title.clone(),
                            hit.url.clone(),
                            hit.snippet.clone(),
                            index % 2 == 1,
                            open,
                        );
                    }
                }
            },
        );
        StatusBar(state.status.clone());
    });
}
