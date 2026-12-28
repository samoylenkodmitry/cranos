use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::app_views_chat_prompt_tag;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{write_prefixed_str_into, write_prefixed_u64_into};
use cranos_shell::controls::{
    ButtonKind, EmptyState, Group, GroupRow, IconButton, Label, Note, PageTitle, PushButton,
    SectionTitle, Separator, TextArea, ToggleButton, Toolbar,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget};
use crate::llm_session::SessionPhase;
use crate::ui::{ChatMessage, SystemSummary, UiAction};
use crate::ui_kit::{Shared, act, edit, type_into};

use super::common::{document, page, window};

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
