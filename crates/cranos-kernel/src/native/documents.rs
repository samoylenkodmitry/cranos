//! Desktop-only selection. The process ABI cannot name a source, receiver or
//! volume. Recheck both runs and the displayed choice before applying a click.
use super::app::{App, apps, dirty};
use crate::app_window::AppWindow;
use crate::private_volume::PrivateFiles;
use cranos_runtime::kernel_session_docs_hotpath::{
    format_native_doc_access_into, format_native_doc_choice_into, format_native_doc_target_into,
    format_native_doc_title_into, format_native_doc_verified_into,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use cranos_runtime::surface::Binding;
use cranos_runtime::{files, lifecycle::allocate_id};
use cranos_shell::controls::{Action as Click, ButtonKind, PushButton};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::{prelude::*, rememberWindowStateAt};
use std::boxed::Box as Heap;
use std::rc::Rc;

type Job = core::pin::Pin<Heap<dyn Future<Output = files::Result<Reply>> + Send>>;
enum Reply {
    Names(Vec<String>),
    Verified(usize),
}
pub(super) struct Panel {
    revision: u64,
    backup: bool,
    names: Vec<String>,
    index: usize,
    job: Option<Job>,
    message: String,
}

fn files_for(app: &App) -> Option<&PrivateFiles> {
    app.process.as_ref()?.services.files.as_ref().ok()
}

impl Panel {
    fn load(files: PrivateFiles, backup: bool) -> Self {
        Self {
            revision: allocate_id(),
            backup,
            names: Vec::new(),
            index: 0,
            job: Some(Heap::pin(async move {
                files.list(backup).await.map(Reply::Names)
            })),
            message: "Reading directory...".into(),
        }
    }

    fn key(&self) -> Option<&str> {
        self.names.get(self.index).map(String::as_str)
    }
}

pub(super) fn open(id: Binding) {
    let mut list = apps();
    let Some(i) = list
        .iter()
        .position(|a| a.view.as_ref().is_some_and(|v| v.channel.id == id))
    else {
        return;
    };
    let Some(files) = files_for(&list[i]).cloned() else {
        return;
    };
    if list
        .iter()
        .any(|a| a.panel.as_ref().is_some_and(|p| p.job.is_some()))
    {
        return;
    }
    for app in &mut *list {
        app.panel = None;
    }
    list[i].panel = Some(Panel::load(files, false));
    dirty();
}

pub(super) fn poll(list: &mut [App]) {
    use core::task::{Context, Poll, Waker};
    for p in list.iter_mut().filter_map(|a| a.panel.as_mut()) {
        let Some(job) = p.job.as_mut() else { continue };
        let Poll::Ready(result) = job.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
            continue;
        };
        p.job = None;
        p.revision = allocate_id();
        match result {
            Ok(Reply::Names(names)) => {
                p.names = names;
                p.message.clear();
                if p.names.is_empty() {
                    p.message.push_str("No files on this volume");
                }
            }
            Ok(Reply::Verified(n)) => format_native_doc_verified_into(p.backup, n, &mut p.message),
            Err(err) => {
                p.message.clear();
                p.message.push_str(match err {
                    files::EXISTS => "A different file already exists. No changes made.",
                    files::UNAVAILABLE => "Volume missing or ambiguous",
                    files::FULL => "Destination is full",
                    files::DENIED => "Installation mismatch",
                    files::BUSY => "A save is active. Try again.",
                    files::MISSING => "File missing. Reopen the directory.",
                    _ => "Storage error. Check the destination before retrying.",
                });
            }
        }
        dirty();
    }
}

#[derive(Clone, Copy)]
enum Action {
    Close,
    Switch,
    Next,
    Copy,
    Share(u64),
    Revoke(u64),
}

fn act(revision: u64, action: Action) {
    let mut list = apps();
    let Some(i) = list
        .iter()
        .position(|a| a.panel.as_ref().is_some_and(|p| p.revision == revision))
    else {
        return;
    };
    let Some(files) = files_for(&list[i]).cloned() else {
        return;
    };
    let Some(mut p) = list[i].panel.take() else {
        return;
    };
    if matches!(action, Action::Close) {
        dirty();
        return;
    }
    if p.job.is_some() && !matches!(action, Action::Revoke(_)) {
        list[i].panel = Some(p);
        return;
    }
    p.revision = allocate_id();
    match action {
        Action::Close => unreachable!(),
        Action::Switch => p = Panel::load(files, !p.backup),
        Action::Next => {
            p.index = (p.index + 1) % p.names.len().max(1);
            p.message.clear();
        }
        Action::Copy => {
            if let Some(key) = p.key().map(String::from) {
                let restore = p.backup;
                p.message.clear();
                p.message.push_str("Copying and verifying...");
                p.job = Some(Heap::pin(async move {
                    files.copy(restore, &key).await.map(Reply::Verified)
                }));
            }
        }
        Action::Share(run) | Action::Revoke(run) => {
            p.message.clear();
            p.message.push_str("The other process stopped");
            if let Some(other) = list.iter_mut().find(|a| a.life.status().run == Some(run))
                && let Some(process) = other.process.as_mut()
                && process.services.files.is_ok()
            {
                p.message.clear();
                p.message
                    .push_str("The selection changed. Choose the file again.");
                let selected = &mut process.services.selected;
                if matches!(action, Action::Revoke(_)) {
                    if selected
                        .as_ref()
                        .is_some_and(|s| s.from_owner(&files.current))
                    {
                        *selected = None;
                        other.selection_changed = true;
                        format_native_doc_access_into(true, &other.file, &mut p.message);
                    }
                } else if !p.backup
                    && let Some(key) = p.key()
                    && let Ok(grant) = files::Selection::new(&files.current, key)
                {
                    *selected = Some(grant);
                    other.selection_changed = true;
                    format_native_doc_access_into(false, &other.file, &mut p.message);
                }
            }
        }
    }
    list[i].panel = Some(p);
    dirty();
}

struct DialogBody {
    message: String,
    choice: String,
    buttons: [(&'static str, Action); 3],
    button_count: usize,
    targets: SmallItemList<(String, Action), 4>,
}

struct Dialog {
    revision: u64,
    title: String,
    body: Rc<DialogBody>,
}

fn dialog() -> Option<Dialog> {
    let list = apps();
    let owner = list.iter().find(|a| a.panel.is_some())?;
    let p = owner.panel.as_ref()?;
    let files = files_for(owner)?;
    let mut buttons = [("", Action::Close); 3];
    let mut button_count = 0usize;
    let mut targets = SmallItemList::new();
    if p.job.is_none() {
        if p.names.len() > 1 {
            buttons[button_count] = ("Next file", Action::Next);
            button_count += 1;
        }
        if files.has_backup() {
            buttons[button_count] = (
                if p.backup {
                    "Show current"
                } else {
                    "Show backup"
                },
                Action::Switch,
            );
            button_count += 1;
            if p.key().is_some() {
                buttons[button_count] =
                    (if p.backup { "Restore" } else { "Back up" }, Action::Copy);
                button_count += 1;
            }
        }
    }
    for other in list.iter().filter(|a| a.file != owner.file) {
        let Some(run) = other.life.status().run else {
            continue;
        };
        let Some(process) = other.process.as_ref() else {
            continue;
        };
        if process.services.files.is_err() {
            continue;
        }
        if let Some(grant) = process
            .services
            .selected
            .as_ref()
            .filter(|s| s.from_owner(&files.current))
        {
            let mut label = String::with_capacity(28 + grant.key().len() + other.file.len());
            format_native_doc_target_into(Some(grant.key()), &other.file, &mut label);
            targets.push((label, Action::Revoke(run)));
        } else if p.job.is_none() && !p.backup && p.key().is_some() {
            let mut label = String::with_capacity(20 + other.file.len());
            format_native_doc_target_into(None, &other.file, &mut label);
            targets.push((label, Action::Share(run)));
        }
    }
    let mut title = String::with_capacity(24 + owner.file.len());
    format_native_doc_title_into(p.backup, &owner.file, &mut title);
    let mut choice = String::new();
    if let Some(k) = p.key() {
        choice.reserve(32 + k.len());
        format_native_doc_choice_into(p.index + 1, p.names.len(), k, &mut choice);
    }
    Some(Dialog {
        revision: p.revision,
        title,
        body: Rc::new(DialogBody {
            message: p.message.clone(),
            choice,
            buttons,
            button_count,
            targets,
        }),
    })
}

#[composable(no_skip)]
pub(super) fn Picker(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let Some(d) = dialog() else { return };
    let id = d.revision;
    let body = d.body;
    let state = rememberWindowStateAt(178., 120., 498., 340.);
    let window = AppWindow {
        id: "File access".into(),
        title: "File access".into(),
        detail: d.title,
        state,
        active: front == Some(state),
        limits: None,
        on_close: Click::new(move || act(id, Action::Close)),
        on_resized: Rc::new(|_, _| {}),
        inset: 80.,
    };
    AppWindow(
        window,
        Modifier::empty(),
        || {},
        move || {
            let body = Rc::clone(&body);
            Column(
                Modifier::empty().fill_max_size().padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let p = palette();
                    if !body.choice.is_empty() {
                        Text(
                            body.choice.clone(),
                            Modifier::empty(),
                            strong(p.label, size::BODY),
                        );
                    }
                    let buttons = body.buttons;
                    let button_count = body.button_count;
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                        move || {
                            for &(label, action) in &buttons[..button_count] {
                                let kind = match action {
                                    Action::Copy => ButtonKind::Primary,
                                    _ => ButtonKind::Normal,
                                };
                                PushButton(
                                    String::new(),
                                    String::from(label),
                                    kind,
                                    true,
                                    move || act(id, action),
                                );
                            }
                        },
                    );
                    if !body.message.is_empty() {
                        Text(
                            body.message.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::CAPTION),
                        );
                    }
                    for (label, action) in body.targets.iter() {
                        let action = *action;
                        let kind = match action {
                            Action::Revoke(_) => ButtonKind::Destructive,
                            _ => ButtonKind::Normal,
                        };
                        PushButton(String::new(), label.clone(), kind, true, move || {
                            act(id, action)
                        });
                    }
                },
            );
        },
    );
}
