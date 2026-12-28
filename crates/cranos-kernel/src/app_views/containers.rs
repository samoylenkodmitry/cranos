use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_coming_back_label_into, write_guest_action_tag_into, write_guest_session_detail_into,
    write_prefixed_str_into, write_prefixed_u64_into, write_wrapped_str_into,
};
use cranos_shell::controls::{
    ButtonKind, EmptyState, Group, Note, PageTitle, ProgramRow, PushButton, SectionTitle,
    Separator, Switch,
};
use cranos_shell::files::bytes_text;
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, size, space, text};
use cranpose::prelude::*;

use crate::ui::UiAction;
use crate::ui_kit::{Shared, act, edit};
use crate::vm_snapshot_host::ClosedProgram;

use super::common::page;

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
