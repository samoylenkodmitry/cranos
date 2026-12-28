use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::app_views_terminal_action_tag;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_file_size_label_into, write_prefixed_str_into,
};
use cranos_shell::controls::{
    ButtonKind, Label, Note, PushButton, Segments, Separator, SidebarHeader, SidebarRow, TextField,
    Toolbar,
};
use cranos_shell::document::code_color;
use cranos_shell::icons::Symbol;
use cranos_shell::text_page::TextPage;
use cranos_shell::theme::{code, palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::desktop::{EDITOR_TEMPLATES, EditorUiState, InputTarget, TerminalUiState};
use crate::ui::{UiAction, UiShared};
use crate::ui_kit::{Shared, act, edit, type_into};

use super::common::{page, split_window, window};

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
