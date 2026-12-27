//! Built-in apps: chat, models, offline library, web, terminal and code editor.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    app_views_chat_prompt_tag, app_views_terminal_action_tag, str_char_count_fast,
};
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_article_range_into, write_coming_back_label_into, write_counted_header_into,
    write_file_size_label_into, write_guest_action_tag_into, write_guest_session_detail_into,
    write_library_hit_place_into, write_model_detail_into, write_model_loading_speed_into,
    write_percent_label_into, write_prefixed_str_into, write_prefixed_u64_into,
    write_wrapped_str_into,
};
use cranos_shell::controls::{
    Badge, ButtonKind, ContentBar, Details, EmptyState, Group, GroupRow, IconButton, Label, Note,
    PageTitle, ProgramRow, PushButton, ResultRow, SectionTitle, Segments, Separator, Sidebar,
    SidebarHeader, SidebarRow, StatusBar, Switch, TextArea, TextField, ToggleButton, Toolbar,
};
use cranos_shell::document::{CodeActions, Document, Snippet, code_color};
use cranos_shell::files::bytes_text;
use cranos_shell::icons::Symbol;
use cranos_shell::text_page::TextPage;
use cranos_shell::theme::{code, metric, palette, radius, size, space, strong, text};
use cranpose::prelude::*;

use crate::desktop::{
    AppId, EDITOR_TEMPLATES, EditorUiState, InputTarget, KiwixUiState, TerminalUiState, WebUiState,
};
use crate::ext4::DiscoveredModel;
use crate::llm_session::SessionPhase;
use crate::ui::{ChatMessage, ModelLoadProgress, SystemSummary, UiAction, UiShared};
use crate::ui_kit::{NetworkHelp, PopUp, Shared, act, choice, edit, type_into};
use crate::vm_snapshot_host::ClosedProgram;

const PAGE: usize = 6000;
const EXCERPT: usize = 2400;

fn excerpt(value: &str) -> String {
    String::from(cranos_runtime::app_config_bridge_hotpath::excerpt_str(
        value, EXCERPT,
    ))
}

fn ask_ai_lazy<T: 'static>(
    shared: &Shared,
    state: &Rc<T>,
    fields: impl Fn(&T) -> (&str, &str) + 'static,
) -> impl Fn() + 'static {
    let st = Rc::clone(state);
    edit(shared, move |s| {
        let (title, body) = fields(&st);
        s.actions.push(UiAction::AskAiAbout {
            title: String::from(title),
            excerpt: excerpt(body),
        });
    })
}

fn window(content: impl Fn() + 'static) {
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        content,
    );
}

fn page(
    modifier: Modifier,
    fill: Color,
    scroll: ScrollState,
    gap: f32,
    content: impl Fn() + 'static,
) {
    Column(
        modifier
            .background(fill)
            .vertical_scroll(scroll, false)
            .padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(gap)),
        content,
    );
}

fn document(source: String, shared: &Shared) {
    let (run, open) = (Rc::clone(shared), Rc::clone(shared));
    let actions = CodeActions {
        run: Rc::new(move |snippet: &Snippet| {
            let mut s = run.borrow_mut();
            s.actions.push(UiAction::RunCodeSnippet {
                code: snippet.code.clone(),
                is_asm: snippet.is_asm,
            });
            s.notify();
        }),
        open: Rc::new(move |snippet: &Snippet| {
            let mut name = String::with_capacity(8 + snippet.ending.len());
            write_prefixed_str_into(&mut name, "snippet.", snippet.ending);
            let mut s = open.borrow_mut();
            s.actions.push(UiAction::OpenSnippetInEditor {
                name,
                code: snippet.code.clone(),
                is_asm: snippet.is_asm,
            });
            s.notify();
        }),
    };
    Document(source, size::BODY + 1.0, actions);
}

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

fn split_window<T: 'static>(
    state: Rc<T>,
    shared: Shared,
    left: impl Fn(&Rc<T>, &Shared) + 'static,
    right: impl Fn(&Rc<T>, &Shared) + 'static,
) {
    let (left, right) = (Rc::new(left), Rc::new(right));
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let (left, st, sh) = (Rc::clone(&left), Rc::clone(&state), Rc::clone(&shared));
            Sidebar(metric::SIDEBAR_W, move || left(&st, &sh));
            let (right, st, sh) = (Rc::clone(&right), Rc::clone(&state), Rc::clone(&shared));
            Column(
                Modifier::empty().weight(1.0).fill_max_height(),
                ColumnSpec::default(),
                move || right(&st, &sh),
            );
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

fn run_command(s: &mut UiShared) {
    match s.terminal.take_submission() {
        Some(Ok(command)) => s.actions.push(UiAction::TerminalExec(command)),
        Some(Err(())) => s.actions.push(UiAction::TerminalOverflow),
        None => {}
    }
}

/// Shell of CranOS: commands, scripts and small programs in Ring 3.
#[composable(no_skip)]
pub fn TerminalView(
    state: Rc<TerminalUiState>,
    typing: Option<TextEdit>,
    scroll: ScrollState,
    shared: Shared,
) {
    window(move || {
        let sh = Rc::clone(&shared);
        Toolbar(move || {
            for (label, command) in [
                ("Help", "help"),
                ("System", "sys"),
                ("Disk Health", "smart"),
            ] {
                let run = edit(&sh, move |s| {
                    s.actions
                        .push(UiAction::TerminalExec(String::from(command)))
                });
                let tag = match app_views_terminal_action_tag(command) {
                    Some(s) => String::from(s),
                    None => {
                        let mut tag = String::with_capacity(9 + command.len());
                        write_prefixed_str_into(&mut tag, "terminal:", command);
                        tag
                    }
                };
                PushButton(tag, label.into(), ButtonKind::Normal, true, run);
            }
            Spacer(Modifier::empty().weight(1.0));
            let clear = edit(&sh, |s| {
                s.actions
                    .push(UiAction::TerminalExec(String::from("clear")))
            });
            PushButton(
                "terminal:clear".into(),
                "Clear".into(),
                ButtonKind::Normal,
                true,
                clear,
            );
        });
        let st = Rc::clone(&state);
        page(
            Modifier::empty().fill_max_width().weight(1.0),
            palette().content,
            scroll,
            3.0,
            move || {
                let p = palette();
                for line in &st.lines {
                    let ink = [p.label, p.blue, p.green, p.red]
                        .get(usize::from(line.kind))
                        .copied()
                        .unwrap_or(p.label);
                    Text(line.text.clone(), Modifier::empty(), code(ink, size::BODY));
                }
            },
        );
        Separator(0.0);
        let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
        Row(
            Modifier::empty()
                .fill_max_width()
                .background(palette().window)
                .padding(space::S),
            RowSpec::default()
                .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                .vertical_alignment(VerticalAlignment::CenterVertically),
            move || {
                let field = Modifier::empty().weight(1.0);
                let hint = String::from("Type help, a command, asm and x86 code, or a script");
                let focus = type_into(&sh, InputTarget::TerminalCmd);
                TextField(
                    "terminal:command".into(),
                    Some(Symbol::Terminal),
                    st.input.clone(),
                    hint,
                    typing,
                    field,
                    focus,
                );
                PushButton(
                    "terminal:run".into(),
                    "Run".into(),
                    ButtonKind::Primary,
                    true,
                    edit(&sh, run_command),
                );
            },
        );
    });
}

/// Editor for scripts and x86 programs that run in Ring 3.
#[composable(no_skip)]
pub fn EditorView(
    state: Rc<EditorUiState>,
    typing_name: Option<TextEdit>,
    typing_body: Option<TextEdit>,
    caret_visible: bool,
    has_model: bool,
    scroll: ScrollState,
    shared: Shared,
) {
    split_window(
        state,
        shared,
        |state, shared| scripts(state, shared),
        move |state, shared| {
            let (st, sh) = (Rc::clone(state), Rc::clone(shared));
            Toolbar(move || {
                let field = Modifier::empty().weight(1.0);
                let focus = type_into(&sh, InputTarget::EditorName);
                let name = "Name of the file".into();
                TextField(
                    "editor:name".into(),
                    Some(Symbol::Document),
                    st.filename.clone(),
                    name,
                    typing_name,
                    field,
                    focus,
                );
                let sh2 = Rc::clone(&sh);
                let kinds = Vec::from(["Script", "x86"].map(String::from));
                Segments(
                    "editor:kind".into(),
                    kinds,
                    usize::from(st.is_asm),
                    move |index| {
                        edit(&sh2, move |s| {
                            s.editor.is_asm = index == 1;
                            let kind = if index == 1 { "x86 program" } else { "Script" };
                            s.editor.status = kind.into();
                        })();
                    },
                );
                if has_model {
                    let review = act(&sh, UiAction::EditorAskAi(false));
                    PushButton(
                        "editor:review".into(),
                        "Review".into(),
                        ButtonKind::Normal,
                        true,
                        review,
                    );
                    if !st.last_error.is_empty() {
                        let fix = act(&sh, UiAction::EditorAskAi(true));
                        PushButton(
                            "editor:fix".into(),
                            "Fix with AI".into(),
                            ButtonKind::Normal,
                            true,
                            fix,
                        );
                    }
                }
                Text(
                    "Kept until the restart",
                    Modifier::empty(),
                    text(palette().label_secondary, size::CAPTION),
                );
                let save = act(&sh, UiAction::EditorSave);
                PushButton(
                    "editor:save".into(),
                    "Save".into(),
                    ButtonKind::Normal,
                    st.dirty,
                    save,
                );
                PushButton(
                    "editor:run".into(),
                    "Run".into(),
                    ButtonKind::Primary,
                    true,
                    act(&sh, UiAction::EditorRun),
                );
            });
            let is_asm = state.is_asm;
            TextPage(
                "editor:line".into(),
                state.source.clone(),
                typing_body,
                caret_visible,
                Rc::new(move |line: &str| code_color(line, is_asm)),
                scroll,
                Modifier::empty().fill_max_width().weight(1.0),
                type_into(shared, InputTarget::EditorBody),
            );
            Separator(0.0);
            let st = Rc::clone(state);
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .height(120.0)
                    .background(palette().window)
                    .padding_symmetric(space::M, space::S),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
                move || {
                    let p = palette();
                    let st_row = Rc::clone(&st);
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default(),
                        move || {
                            Label(
                                "Output".into(),
                                strong(p.label_secondary, size::SMALL),
                                Modifier::empty().weight(1.0),
                            );
                            Text(
                                st_row.status.clone(),
                                Modifier::empty(),
                                text(p.label_secondary, size::SMALL),
                            );
                        },
                    );
                    let ink = if st.output_ok { p.label } else { p.red };
                    Text(
                        st.output.clone(),
                        Modifier::empty(),
                        code(ink, size::CAPTION),
                    );
                },
            );
        },
    );
}

fn scripts(state: &Rc<EditorUiState>, shared: &Shared) {
    SidebarRow(
        "editor:new".into(),
        Symbol::Plus,
        None,
        "New File".into(),
        false,
        act(shared, UiAction::EditorNew),
    );
    SidebarHeader("Templates".into());
    for &(name, is_asm, source) in &EDITOR_TEMPLATES {
        let open = edit(shared, move |s| {
            s.actions.push(UiAction::OpenSnippetInEditor {
                name: String::from(name),
                code: String::from(source),
                is_asm,
            });
        });
        let symbol = if is_asm {
            Symbol::Chip
        } else {
            Symbol::Document
        };
        let mut tag = String::with_capacity(16 + name.len());
        write_prefixed_str_into(&mut tag, "editor:template:", name);
        SidebarRow(tag, symbol, None, name.into(), state.filename == name, open);
    }
    SidebarHeader("Memory".into());
    for (index, (path, bytes)) in state.ram_files.iter().enumerate() {
        let name = path.trim_start_matches("/ram/");
        let mut label = String::with_capacity(name.len() + 18);
        write_file_size_label_into(&mut label, name, *bytes as u64);
        let st_row = Rc::clone(state);
        let open = edit(shared, move |s| {
            if let Some((path, _)) = st_row.ram_files.get(index) {
                s.actions.push(UiAction::EditorOpen(path.clone()));
            }
        });
        let mut tag = String::with_capacity(12 + name.len());
        write_prefixed_str_into(&mut tag, "editor:file:", name);
        SidebarRow(
            tag,
            Symbol::Document,
            None,
            label,
            state.filename == name,
            open,
        );
    }
    if state.ram_files.is_empty() {
        Note(
            "Saved files stay in memory until the restart.".into(),
            palette().label_secondary,
        );
    }
}

/// What the chat shows besides the messages.
#[derive(Clone)]
pub struct ChatState {
    pub messages: Rc<Vec<ChatMessage>>,
    pub scripts: Rc<Vec<String>>,
    pub draft: Rc<str>,
    pub phase: SessionPhase,
    pub thinking: bool,
    pub tools_enabled: bool,
    pub loop_label: &'static str,
    pub sys: Rc<SystemSummary>,
    pub cursor: Option<TextEdit>,
}

const PROMPTS: [(&str, &str); 4] = [
    (
        "Search the offline library",
        "Call zim_search on wikipedia for Turing architecture and summarize the top result.",
    ),
    (
        "Check this computer",
        "Call triage and summarize disk health, temperatures, and any warnings.",
    ),
    (
        "Run a small program",
        "Use exec_sandbox to compute 21 * 2 in x86_64 assembly.",
    ),
    (
        "Write Rust code",
        "Write a concise zero-copy power-of-two ring buffer in Rust.",
    ),
];

/// Chat with the local model.
#[composable(no_skip)]
pub fn ChatView(state: Rc<ChatState>, scroll: ScrollState, shared: Shared) {
    window(move || {
        let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
        Toolbar(move || {
            let model = if st.sys.has_model {
                st.sys.model_name.clone()
            } else {
                String::from("No Model")
            };
            Label(
                model,
                strong(palette().label, size::HEADING),
                Modifier::empty().weight(1.0),
            );
            ToggleButton(
                "chat:think".into(),
                "Think".into(),
                st.thinking,
                act(&sh, UiAction::ToggleThinking),
            );
            if st.sys.has_tools {
                ToggleButton(
                    "chat:tools".into(),
                    "Tools".into(),
                    st.tools_enabled,
                    act(&sh, UiAction::ToggleTools),
                );
            }
            if st.sys.is_looped {
                let mut label = String::with_capacity(6 + st.loop_label.len());
                write_prefixed_str_into(&mut label, "Loop: ", st.loop_label);
                ToggleButton(
                    "chat:loop".into(),
                    label,
                    st.loop_label != "OFF",
                    act(&sh, UiAction::CycleLoopCd),
                );
            }
            if st.sys.has_model && st.phase == SessionPhase::Idle {
                let bench = act(&sh, UiAction::RunBenchmark);
                PushButton(
                    "chat:benchmark".into(),
                    "Benchmark".into(),
                    ButtonKind::Normal,
                    true,
                    bench,
                );
            }
            let clear = act(&sh, UiAction::ClearChat);
            IconButton(
                "chat:clear".into(),
                "Clear the chat".into(),
                Symbol::Trash,
                false,
                !st.messages.is_empty(),
                clear,
            );
        });
        let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
        page(
            Modifier::empty().fill_max_width().weight(1.0),
            palette().content,
            scroll,
            space::M,
            move || {
                if !st.sys.has_model {
                    let sh = Rc::clone(&sh);
                    let help = "A local model answers here. It runs on this computer.";
                    EmptyState(
                        Symbol::Box,
                        "No Model Is Loaded".into(),
                        help.into(),
                        move || {
                            let models = act(&sh, UiAction::WinOpen(AppId::Models));
                            PushButton(
                                "chat:models".into(),
                                "Choose a Model".into(),
                                ButtonKind::Primary,
                                true,
                                models,
                            );
                        },
                    );
                } else if st.messages.is_empty() {
                    suggestions(&st, &sh);
                }
                for index in 0..st.messages.len() {
                    bubble(&st, index, &sh);
                }
                if !st.scripts.is_empty() {
                    saved_scripts(&st, &sh);
                }
            },
        );
        Separator(0.0);
        composer(&state, &shared);
    });
}

fn suggestions(state: &Rc<ChatState>, shared: &Shared) {
    PageTitle(state.sys.model_name.clone(), || {});
    if !state.sys.model_detail.is_empty() {
        Note(state.sys.model_detail.clone(), palette().label_secondary);
    }
    SectionTitle("Try".into());
    let sh = Rc::clone(shared);
    Group(move || {
        for (index, (name, prompt)) in PROMPTS.into_iter().enumerate() {
            if index > 0 {
                Separator(0.0);
            }
            let sh = Rc::clone(&sh);
            GroupRow(name.into(), prompt.into(), move || {
                let send = edit(&sh, move |s| {
                    s.actions.push(UiAction::SendPrompt(String::from(prompt)))
                });
                let tag = match app_views_chat_prompt_tag(index) {
                    Some(s) => String::from(s),
                    None => {
                        let mut tag = String::with_capacity(16);
                        write_prefixed_u64_into(&mut tag, "chat:prompt:", index as u64);
                        tag
                    }
                };
                PushButton(tag, "Send".into(), ButtonKind::Normal, true, send);
            });
        }
    });
}

fn bubble(state: &Rc<ChatState>, index: usize, shared: &Shared) {
    let Some(message) = state.messages.get(index) else {
        return;
    };
    let (st, sh, mine) = (Rc::clone(state), Rc::clone(shared), message.is_user);
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default().horizontal_arrangement(if mine {
            LinearArrangement::End
        } else {
            LinearArrangement::Start
        }),
        move || {
            let p = palette();
            if mine {
                Spacer(Modifier::empty().width(space::XL * 3.0));
            }
            let (st, sh) = (Rc::clone(&st), Rc::clone(&sh));
            let width = if mine {
                Modifier::empty()
            } else {
                Modifier::empty().weight(1.0)
            };
            Column(
                width
                    .background(if mine { p.accent } else { p.group })
                    .rounded_corners(radius::PANEL)
                    .padding_symmetric(space::M, space::S),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
                move || {
                    let Some(message) = st.messages.get(index) else {
                        return;
                    };
                    if mine {
                        Text(
                            message.text.clone(),
                            Modifier::empty(),
                            text(p.on_accent, size::BODY + 1.0),
                        );
                    } else {
                        document(message.text.clone(), &sh);
                    }
                    if !message.meta.is_empty() {
                        let ink = if mine { p.on_accent } else { p.label_secondary };
                        Text(
                            message.meta.clone(),
                            Modifier::empty(),
                            text(ink, size::SMALL),
                        );
                    }
                },
            );
        },
    );
}

fn saved_scripts(state: &Rc<ChatState>, shared: &Shared) {
    SectionTitle("Saved Scripts".into());
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (index, path) in st.scripts.iter().enumerate() {
            if index > 0 {
                Separator(0.0);
            }
            let (st_row, sh_row) = (Rc::clone(&st), Rc::clone(&sh));
            GroupRow(path.clone(), String::new(), move || {
                let Some(path) = st_row.scripts.get(index) else {
                    return;
                };
                let st_btn = Rc::clone(&st_row);
                let run = edit(&sh_row, move |s| {
                    if let Some(p) = st_btn.scripts.get(index) {
                        s.actions.push(UiAction::RunRamScript(p.clone()));
                    }
                });
                let mut tag = String::with_capacity(12 + path.len());
                write_prefixed_str_into(&mut tag, "chat:script:", path);
                PushButton(tag, "Run".into(), ButtonKind::Normal, true, run);
            });
        }
    });
}

fn composer(state: &Rc<ChatState>, shared: &Shared) {
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Row(
        Modifier::empty()
            .fill_max_width()
            .background(palette().window)
            .padding(space::M),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let focus = type_into(&sh, InputTarget::ChatDraft);
            let field = Modifier::empty().weight(1.0);
            TextArea(
                "chat:draft".into(),
                String::from(&*st.draft),
                "Message".into(),
                st.cursor,
                field,
                focus,
            );
            if st.phase == SessionPhase::Idle {
                let ready = !st.draft.trim().is_empty();
                let st_send = Rc::clone(&st);
                let send = edit(&sh, move |s| {
                    s.actions
                        .push(UiAction::SendPrompt(String::from(&*st_send.draft)));
                });
                PushButton(
                    "chat:send".into(),
                    "Send".into(),
                    ButtonKind::Primary,
                    ready,
                    send,
                );
            } else {
                let stop = act(&sh, UiAction::StopGeneration);
                PushButton(
                    "chat:stop".into(),
                    "Stop".into(),
                    ButtonKind::Destructive,
                    true,
                    stop,
                );
            }
        },
    );
}

/// What the Models window shows.
#[derive(Clone)]
pub struct ModelsState {
    pub models: Rc<Vec<DiscoveredModel>>,
    pub active: Option<usize>,
    pub gpu_ready: bool,
    pub gpu_status: Rc<str>,
    pub loading: Option<ModelLoadProgress>,
    pub error: Option<String>,
    pub scanned: bool,
}

/// Models on the disks. The page Diagnostics has the facts about the computer that runs them.
#[composable(no_skip)]
pub fn ModelsView(state: Rc<ModelsState>, scroll: ScrollState, shared: Shared) {
    page(
        Modifier::empty().fill_max_size(),
        palette().window,
        scroll,
        space::XS,
        move || {
            let p = palette();
            let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
            PageTitle(AppId::Models.name().into(), move || {
                if !st.models.is_empty() {
                    Badge(
                        String::from(&*st.gpu_status),
                        if st.gpu_ready {
                            palette().green
                        } else {
                            palette().gray
                        },
                    );
                    PushButton(
                        "models:scan".into(),
                        "Scan Again".into(),
                        ButtonKind::Normal,
                        true,
                        act(&sh, UiAction::RescanModels),
                    );
                }
            });
            if state.loading.is_some() {
                progress(&state);
            }
            if state.error.is_some() {
                Note("The model did not load.".into(), p.red);
                let st_err = Rc::clone(&state);
                Details("models:details".into(), move || {
                    if let Some(error) = &st_err.error {
                        Note(error.clone(), palette().label_secondary);
                    }
                });
            }
            if state.models.is_empty() {
                let (title, help, label) = if state.scanned {
                    (
                        "No Models on the Disks",
                        "Copy a model file with the ending .gguf to a disk. Then scan again.",
                        "Scan Again",
                    )
                } else {
                    (
                        "No Models Yet",
                        "CranOS did not search the disks for models.",
                        "Scan Disks",
                    )
                };
                let sh = Rc::clone(&shared);
                EmptyState(Symbol::Box, title.into(), help.into(), move || {
                    PushButton(
                        "models:scan".into(),
                        label.into(),
                        ButtonKind::Primary,
                        true,
                        act(&sh, UiAction::RescanModels),
                    );
                });
            } else {
                model_rows(&state, &shared);
            }
        },
    );
}

fn progress(state: &Rc<ModelsState>) {
    let Some(loading) = &state.loading else {
        return;
    };
    let part = (loading.done_bytes as f32 / loading.total_bytes.max(1) as f32).clamp(0.0, 1.0);
    let mut title = String::with_capacity(8 + loading.title.len());
    write_prefixed_str_into(&mut title, "Loading ", &loading.title);
    SectionTitle(title);
    let st = Rc::clone(state);
    Group(move || {
        let Some(loading) = &st.loading else {
            return;
        };
        let mut speed = String::with_capacity(48 + loading.stage.len());
        write_model_loading_speed_into(
            &mut speed,
            loading.done_bytes,
            loading.total_bytes,
            loading.mb_per_sec,
            &loading.stage,
        );
        GroupRow(loading.path.clone(), speed, move || {
            let mut pct = String::with_capacity(8);
            write_percent_label_into(&mut pct, u64::from((part * 100.0) as u32));
            Text(pct, Modifier::empty(), text(palette().label, size::BODY));
        });
        let track = Modifier::empty()
            .fill_max_width()
            .height(6.0)
            .rounded_corners(radius::PILL);
        Row(
            track
                .background(palette().control)
                .draw_behind(move |scope| {
                    let extent = scope.size();
                    let done = Rect {
                        x: 0.0,
                        y: 0.0,
                        width: extent.width * part,
                        height: extent.height,
                    };
                    scope.draw_round_rect_at(
                        done,
                        Brush::solid(palette().accent),
                        CornerRadii::uniform(extent.height * 0.5),
                    );
                }),
            RowSpec::default(),
            || {},
        );
        Spacer(Modifier::empty().height(space::M));
    });
}

fn model_rows(state: &Rc<ModelsState>, shared: &Shared) {
    let mut hdr = String::with_capacity(24);
    write_counted_header_into(&mut hdr, "On the Disks", state.models.len());
    SectionTitle(hdr);
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (index, model) in st.models.iter().enumerate() {
            if index > 0 {
                Separator(0.0);
            }
            let title = if model.title.is_empty() {
                model.filename.clone()
            } else {
                model.title.clone()
            };
            let kind = if model.arch.is_empty() {
                "unknown type"
            } else {
                &model.arch
            };
            let display_path = model.display_path();
            let mut detail = String::with_capacity(24 + kind.len() + display_path.len());
            write_model_detail_into(&mut detail, model.size_bytes, kind, &display_path);
            let (sh, active) = (Rc::clone(&sh), st.active == Some(index));
            GroupRow(title, detail, move || {
                if active {
                    Badge("Loaded".into(), palette().green);
                    let chat = act(&sh, UiAction::WinOpen(AppId::Chat));
                    PushButton(
                        "models:chat".into(),
                        "Open Chat".into(),
                        ButtonKind::Primary,
                        true,
                        chat,
                    );
                    let unload = act(&sh, UiAction::UnloadModel);
                    PushButton(
                        "models:unload".into(),
                        "Unload".into(),
                        ButtonKind::Normal,
                        true,
                        unload,
                    );
                } else {
                    let load = act(&sh, UiAction::LoadModel(index));
                    let mut tag = String::with_capacity(18);
                    write_prefixed_u64_into(&mut tag, "models:load:", index as u64);
                    PushButton(tag, "Load".into(), ButtonKind::Normal, true, load);
                }
            });
        }
    });
}

/// A Linux session that runs in the background.
#[derive(Clone)]
pub struct Session {
    /// Position of its container in the catalog.
    pub index: usize,
    /// All programs in it. "Quit" ends each of them.
    pub name: String,
    pub surface: u64,
    /// Its home stays on the disk.
    pub saved: bool,
    /// Session that this window showed before.
    pub from: u64,
}

/// A container of the catalog.
#[derive(Clone)]
pub struct Container {
    pub index: usize,
    pub name: String,
    pub key: String,
    pub at_start: bool,
    /// It has a home on a disk.
    pub saved: bool,
    pub prefer_temporary: bool,
    /// A running session writes to its home.
    pub home_taken: bool,
}

/// What the Containers window shows while no container is in front.
#[derive(Clone)]
pub struct ContainersState {
    pub busy: bool,
    /// The saved memory of the starting program comes from the disk.
    pub loaded_percent: Option<u64>,
    /// Another session can start.
    pub free: bool,
    /// Names of the whole catalog.
    pub names: Vec<String>,
    pub sessions: Vec<Session>,
    /// Closed programs that hold memory, because no disk has a place for it.
    pub closed: Vec<ClosedProgram>,
    pub containers: Vec<Container>,
}

/// Linux containers: the running sessions and the catalog.
#[composable(no_skip)]
pub fn ContainersView(state: ContainersState, scroll: ScrollState, shared: Shared) {
    let state = Rc::new(state);
    page(
        Modifier::empty().fill_max_size(),
        palette().window,
        scroll,
        space::XS,
        move || {
            if state.busy {
                let (title, help) = match state.loaded_percent {
                    Some(percent) => {
                        let mut title = String::with_capacity(24);
                        write_coming_back_label_into(&mut title, percent);
                        (
                            title,
                            "CranOS reads the memory of the application from the disk. It goes on where you closed it.",
                        )
                    }
                    None => (
                        "Starting Linux".into(),
                        "The application appears here. Close the window to cancel the start.",
                    ),
                };
                EmptyState(Symbol::Box, title, help.into(), || {});
                return;
            }
            let sh = Rc::clone(&shared);
            PageTitle("Containers".into(), move || {
                let manage = act(&sh, UiAction::OpenContainerEditor(None));
                PushButton(
                    "guest:manage".into(),
                    "Manage & Add Containers".into(),
                    ButtonKind::Normal,
                    true,
                    manage,
                );
            });
            let failed = crate::svm_uefi::last_error();
            if !failed.is_empty() {
                let mut note = String::with_capacity(18 + failed.len());
                write_prefixed_str_into(&mut note, "Windows and UEFI: ", &failed);
                Note(note, palette().orange);
            }
            if state.names.is_empty() {
                let sh = Rc::clone(&shared);
                let help = "Manage & Add Containers takes an image from /cranos. The sketch pad needs no image.";
                EmptyState(
                    Symbol::Box,
                    "No Containers".into(),
                    help.into(),
                    move || {
                        let sketch = act(&sh, UiAction::StartGuest(None, true));
                        PushButton(
                            "guest:sketch".into(),
                            "Start Linux".into(),
                            ButtonKind::Primary,
                            true,
                            sketch,
                        );
                    },
                );
                return;
            }
            if !state.sessions.is_empty() {
                sessions(&state, &shared);
            }
            if !state.closed.is_empty() {
                closed(&state, &shared);
            }
            if !state.free {
                Note(
                    "Close a container before you start another one.".into(),
                    palette().label_secondary,
                );
            }
            if !state.containers.is_empty() {
                catalog(&state, &shared);
                Note(
                "A saved container keeps its home after the close. A temporary one starts with an empty home.".into(),
                palette().label_secondary,
            );
            }
        },
    );
}

fn sessions(state: &Rc<ContainersState>, shared: &Shared) {
    SectionTitle("Running".into());
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (row, session) in st.sessions.iter().enumerate() {
            if row > 0 {
                Separator(0.0);
            }
            let name = session.name.as_str();
            let (sh, from, surface) = (Rc::clone(&sh), session.from, session.surface);
            let icon = crate::program_icons::icon(Some(session.index), name);
            let mut detail = String::with_capacity(32);
            write_guest_session_detail_into(&mut detail, session.saved, surface);
            ProgramRow(icon, name.into(), detail, move || {
                let resume = act(&sh, UiAction::SelectGuest(from, surface));
                let quit = act(&sh, UiAction::QuitGuest(surface));
                let mut quit_tag = String::with_capacity(24);
                write_prefixed_u64_into(&mut quit_tag, "guest:quit:", surface);
                PushButton(quit_tag, "Quit".into(), ButtonKind::Normal, true, quit);
                let mut tag = String::with_capacity(24);
                write_prefixed_u64_into(&mut tag, "guest:resume:", surface);
                PushButton(tag, "Show".into(), ButtonKind::Primary, true, resume);
            });
        }
    });
}

fn closed(state: &Rc<ContainersState>, shared: &Shared) {
    SectionTitle("Closed, but in the Memory".into());
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (row, program) in st.closed.iter().enumerate() {
            if row > 0 {
                Separator(0.0);
            }
            let (st_row, sh) = (Rc::clone(&st), Rc::clone(&sh));
            let icon = crate::program_icons::icon(None, &program.label);
            ProgramRow(
                icon,
                program.label.clone(),
                bytes_text(program.bytes),
                move || {
                    let st_btn = Rc::clone(&st_row);
                    let quit = edit(&sh, move |s| {
                        if let Some(p) = st_btn.closed.get(row) {
                            s.actions.push(UiAction::QuitClosed(p.key.clone()));
                        }
                    });
                    let mut tag = String::with_capacity(24);
                    write_prefixed_u64_into(&mut tag, "guest:quit-closed:", row as u64);
                    PushButton(tag, "Quit".into(), ButtonKind::Normal, true, quit);
                },
            );
        }
    });
    Note(
        "No disk has a place for the memory of these programs. Quit gives it back. The program then starts new.".into(),
        palette().label_secondary,
    );
}

fn catalog(state: &Rc<ContainersState>, shared: &Shared) {
    SectionTitle("Available".into());
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (row, container) in st.containers.iter().enumerate() {
            if row > 0 {
                Separator(0.0);
            }
            let (st_row, sh) = (Rc::clone(&st), Rc::clone(&sh));
            let detail = match (container.home_taken, container.saved) {
                (true, _) => "A running session uses the saved home",
                (false, true) => "Saved home",
                (false, false) => "Temporary",
            };
            let icon = crate::program_icons::icon(Some(container.index), &container.name);
            ProgramRow(icon, container.name.clone(), detail.into(), move || {
                let Some(c) = st_row.containers.get(row) else {
                    return;
                };
                let st_sw = Rc::clone(&st_row);
                Text(
                    "Boot on start",
                    Modifier::empty(),
                    text(palette().label_secondary, size::CAPTION),
                );
                let toggle = edit(&sh, move |s| {
                    if let Some(c) = st_sw.containers.get(row) {
                        let at_start = crate::system_config::ConfigChange::SetBootOnStart {
                            app: cranos_runtime::system_config::BootApp::Container(c.key.clone()),
                            enabled: !c.at_start,
                        };
                        s.actions.push(UiAction::UpdateConfig(at_start));
                    }
                });
                let mut boot_tag = String::with_capacity(20);
                write_prefixed_u64_into(&mut boot_tag, "guest:boot:", c.index as u64);
                let mut boot_label = String::with_capacity(18 + c.name.len());
                write_wrapped_str_into(&mut boot_label, "Start ", &c.name, " with CranOS");
                Switch(boot_tag, boot_label, c.at_start, toggle);
                let configure = act(&sh, UiAction::OpenContainerEditor(Some(c.index)));
                let mut cfg_tag = String::with_capacity(24);
                write_prefixed_u64_into(&mut cfg_tag, "guest:configure:", c.index as u64);
                PushButton(
                    cfg_tag,
                    "Configure".into(),
                    ButtonKind::Normal,
                    true,
                    configure,
                );
                let start = |temporary: bool, main: bool| {
                    let kind = if temporary { "temporary" } else { "saved" };
                    let label = match (main, temporary) {
                        (true, _) => "Open",
                        (false, true) => "Open Temporary",
                        (false, false) => "Open Saved",
                    };
                    let look = if main {
                        ButtonKind::Primary
                    } else {
                        ButtonKind::Normal
                    };
                    let open = act(&sh, UiAction::StartGuest(Some(c.index), temporary));
                    let mut tag = String::with_capacity(24);
                    write_guest_action_tag_into(&mut tag, kind, c.index);
                    PushButton(tag, label.into(), look, true, open);
                };
                match (c.home_taken, c.saved) {
                    (true, _) => start(true, false),
                    (false, true) => {
                        start(!c.prefer_temporary, false);
                        start(c.prefer_temporary, true);
                    }
                    (false, false) => start(true, true),
                }
            });
        }
    });
}
