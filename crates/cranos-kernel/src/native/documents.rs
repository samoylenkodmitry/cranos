//! Desktop-only selection. The process ABI cannot name a source, receiver or
//! volume. Recheck both runs and the displayed choice before applying a click.
use super::*;
use crate::private_volume::PrivateFiles;
use cranos_runtime::{files, lifecycle::allocate_id};
use std::boxed::Box as Heap;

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
        p.message = match result {
            Ok(Reply::Names(names)) => {
                p.names = names;
                if p.names.is_empty() {
                    "No files on this volume".into()
                } else {
                    String::new()
                }
            }
            Ok(Reply::Verified(n)) => format!(
                "{} verified ({} bytes)",
                if p.backup { "Restore" } else { "Backup" },
                n
            ),
            Err(files::EXISTS) => "A different file already exists. No changes made.".into(),
            Err(files::UNAVAILABLE) => "Volume missing or ambiguous".into(),
            Err(files::FULL) => "Destination is full".into(),
            Err(files::DENIED) => "Installation mismatch".into(),
            Err(files::BUSY) => "A save is active. Try again.".into(),
            Err(files::MISSING) => "File missing. Reopen the directory.".into(),
            Err(_) => "Storage error. Check the destination before retrying.".into(),
        };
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
                p.message = "Copying and verifying...".into();
                p.job = Some(Heap::pin(async move {
                    files.copy(restore, &key).await.map(Reply::Verified)
                }));
            }
        }
        Action::Share(run) | Action::Revoke(run) => {
            p.message = "The other process stopped".into();
            if let Some(other) = list.iter_mut().find(|a| a.life.status().run == Some(run))
                && let Some(process) = other.process.as_mut()
                && process.services.files.is_ok()
            {
                p.message = "The selection changed. Choose the file again.".into();
                let selected = &mut process.services.selected;
                if matches!(action, Action::Revoke(_)) {
                    if selected
                        .as_ref()
                        .is_some_and(|s| s.from_owner(&files.current))
                    {
                        *selected = None;
                        other.selection_changed = true;
                        p.message = format!("Access revoked for {}", other.file);
                    }
                } else if !p.backup
                    && let Some(key) = p.key()
                    && let Ok(grant) = files::Selection::new(&files.current, key)
                {
                    *selected = Some(grant);
                    other.selection_changed = true;
                    p.message = format!("Read access granted to {}", other.file);
                }
            }
        }
    }
    list[i].panel = Some(p);
    dirty();
}

#[derive(Clone)]
struct Dialog {
    revision: u64,
    title: String,
    message: String,
    choice: String,
    buttons: Vec<(String, Action)>,
    targets: Vec<(String, Action)>,
}

fn dialog() -> Option<Dialog> {
    let list = apps();
    let owner = list.iter().find(|a| a.panel.is_some())?;
    let p = owner.panel.as_ref()?;
    let files = files_for(owner)?;
    let mut buttons = Vec::new();
    let mut targets = Vec::new();
    if p.job.is_none() {
        if p.names.len() > 1 {
            buttons.push(("Next file".into(), Action::Next));
        }
        if files.has_backup() {
            buttons.push((
                if p.backup {
                    "Show current"
                } else {
                    "Show backup"
                }
                .into(),
                Action::Switch,
            ));
            if p.key().is_some() {
                buttons.push((
                    if p.backup { "Restore" } else { "Back up" }.into(),
                    Action::Copy,
                ));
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
            targets.push((
                format!("Revoke {} from {}", grant.key(), other.file),
                Action::Revoke(run),
            ));
        } else if p.job.is_none() && !p.backup && p.key().is_some() {
            targets.push((
                format!("Allow {} to read this file", other.file),
                Action::Share(run),
            ));
        }
    }
    Some(Dialog {
        revision: p.revision,
        title: format!(
            "{} files   /   {}",
            if p.backup { "Backup" } else { "Current" },
            owner.file
        ),
        message: p.message.clone(),
        choice: p
            .key()
            .map(|k| format!("{} of {}     {}", p.index + 1, p.names.len(), k))
            .unwrap_or_default(),
        buttons,
        targets,
    })
}

#[composable(no_skip)]
pub(super) fn Picker(revision: u64) {
    let _ = revision;
    let Some(d) = dialog() else { return };
    let id = d.revision;
    let state = rememberWindowStateAt(178., 120., 498., 340.);
    let close = move || act(id, Action::Close);
    let cfg = WindowConfig::borderless_for_state("File access", state)
        .with_shadow(true)
        .on_close_requested(close);
    let ink = Color::from_rgb_u8(234, 242, 255);
    let muted = Color::from_rgb_u8(173, 195, 212);
    let bg = Color::from_rgb_u8(14, 24, 41);
    Column(
        Modifier::empty()
            .window(cfg)
            .size_points(498., 340.)
            .background(bg)
            .padding(16.),
        ColumnSpec::default(),
        move || {
            let d = d.clone();
            let title = d.title;
            Row(
                Modifier::empty().size_points(466., 42.),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(
                        title.clone(),
                        Modifier::empty().weight(1.).window_drag_area(|| {}, || {}),
                        de_txt(ink, 18.),
                    );
                    DeBtn("Close".into(), Color::from_rgb_u8(59, 70, 91), ink, close);
                },
            );
            Text(d.choice, Modifier::empty().height(34.), de_txt(ink, 16.));
            Row(
                Modifier::empty().size_points(466., 42.),
                RowSpec::default(),
                move || {
                    for (label, action) in d.buttons.clone() {
                        let color = match action {
                            Action::Switch => Color::from_rgb_u8(53, 78, 110),
                            Action::Copy => Color::from_rgb_u8(40, 106, 91),
                            _ => Color::from_rgb_u8(54, 65, 97),
                        };
                        DeBtn(label, color, ink, move || act(id, action));
                    }
                },
            );
            Text(d.message, Modifier::empty().height(35.), de_txt(muted, 14.));
            for (label, action) in d.targets {
                let color = if matches!(action, Action::Revoke(_)) {
                    Color::from_rgb_u8(138, 61, 68)
                } else {
                    Color::from_rgb_u8(38, 97, 150)
                };
                DeBtn(label, color, ink, move || act(id, action));
            }
        },
    );
}
