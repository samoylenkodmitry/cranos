use super::super::app::{App, apps, dirty};
use super::panel::{Panel, Reply, files_for};
use crate::private_volume::PrivateFiles;
use cranos_runtime::kernel_session_docs_hotpath::format_native_doc_access_into;
use cranos_runtime::{files, lifecycle::allocate_id};
use std::boxed::Box as Heap;

#[derive(Clone, Copy)]
pub(super) enum Action {
    Close,
    Switch,
    Next,
    Copy,
    Share(u64),
    Revoke(u64),
}

pub(super) fn act(revision: u64, action: Action) {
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
    if p.job.is_some() && !matches!(action, Action::Close | Action::Revoke(_)) {
        list[i].panel = Some(p);
        return;
    }
    match action {
        Action::Close => {
            dirty();
            return;
        }
        Action::Switch => {
            p = Panel::load(files, !p.backup);
        }
        Action::Next => {
            p.revision = allocate_id();
            p.index = (p.index + 1) % p.names.len().max(1);
            p.message.clear();
        }
        Action::Copy => {
            p.revision = allocate_id();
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
            p.revision = allocate_id();
            apply_access(
                &mut list,
                &files,
                &mut p,
                run,
                matches!(action, Action::Revoke(_)),
            );
        }
    }
    list[i].panel = Some(p);
    dirty();
}

fn apply_access(list: &mut [App], files: &PrivateFiles, panel: &mut Panel, run: u64, revoke: bool) {
    panel.message.clear();
    panel.message.push_str("The other process stopped");
    if let Some(other) = list.iter_mut().find(|a| a.life.status().run == Some(run))
        && let Some(process) = other.process.as_mut()
        && process.services.files.is_ok()
    {
        panel.message.clear();
        panel
            .message
            .push_str("The selection changed. Choose the file again.");
        let selected = &mut process.services.selected;
        if revoke {
            if selected
                .as_ref()
                .is_some_and(|s| s.from_owner(&files.current))
            {
                *selected = None;
                other.selection_changed = true;
                format_native_doc_access_into(true, &other.file, &mut panel.message);
            }
        } else if !panel.backup
            && let Some(key) = panel.key()
            && let Ok(grant) = files::Selection::new(&files.current, key)
        {
            *selected = Some(grant);
            other.selection_changed = true;
            format_native_doc_access_into(false, &other.file, &mut panel.message);
        }
    }
}
