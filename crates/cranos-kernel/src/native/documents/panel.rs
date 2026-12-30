use super::super::app::{App, apps, dirty};
use crate::private_volume::PrivateFiles;
use cranos_runtime::kernel_session_docs_hotpath::format_native_doc_verified_into;
use cranos_runtime::surface::Binding;
use cranos_runtime::{files, lifecycle::allocate_id};
use std::boxed::Box as Heap;

pub(super) type Job = core::pin::Pin<Heap<dyn Future<Output = files::Result<Reply>> + Send>>;

pub(super) enum Reply {
    Names(Vec<String>),
    Verified(usize),
}

pub(crate) struct Panel {
    pub(super) revision: u64,
    pub(super) backup: bool,
    pub(super) names: Vec<String>,
    pub(super) index: usize,
    pub(super) job: Option<Job>,
    pub(super) message: String,
}

pub(super) fn files_for(app: &App) -> Option<&PrivateFiles> {
    app.process.as_ref()?.services.files.as_ref().ok()
}

impl Panel {
    pub(super) fn load(files: PrivateFiles, backup: bool) -> Self {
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

    pub(super) fn key(&self) -> Option<&str> {
        self.names.get(self.index).map(String::as_str)
    }
}

pub(crate) fn open(id: Binding) {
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

pub(crate) fn poll(list: &mut [App]) {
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
