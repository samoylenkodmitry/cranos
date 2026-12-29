use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;

use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;

use crate::desktop::AppId;
use crate::ext4::FsDirEntry;
use crate::intents::Preview as FilePreview;
use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::UiShared;

use super::super::state::{Bar, Step};

pub(in super::super) enum Found {
    Folder {
        path: String,
        step: Option<Step>,
        listing: Result<Vec<FsDirEntry>, Bar>,
    },
    First(Option<(String, Vec<FsDirEntry>)>),
    File {
        path: String,
        preview: Result<FilePreview, String>,
    },
}

pub(in super::super) struct Request {
    pub(in super::super) look: Look<Found>,
    since: u64,
    shown: bool,
}

pub(in super::super) static REQUEST: SpinMutex<Request> = SpinMutex::new(Request {
    look: Look::new(),
    since: 0,
    shown: false,
});
const SHOW_WAIT_NS: u64 = 300_000_000;
const WAITS: &str = "Reading the disk...";

pub(in super::super) fn ask(s: &mut UiShared, work: impl Future<Output = Found> + Send + 'static) {
    {
        let mut request = REQUEST.lock();
        request.look.start(work);
        request.since = crate::cpu::now_nanos();
        if core::mem::take(&mut request.shown) && s.files.status == WAITS {
            s.files.status.clear();
        }
    }
    poll_request(s);
}

pub(super) fn poll_request(s: &mut UiShared) -> bool {
    let found = {
        let mut request = REQUEST.lock();
        let found = request.look.poll();
        let late = crate::cpu::now_nanos().saturating_sub(request.since) >= SHOW_WAIT_NS;
        if found.is_some() {
            if core::mem::take(&mut request.shown) && s.files.status == WAITS {
                s.files.status.clear();
            }
        } else if request.look.is_running() && late && !request.shown {
            request.shown = true;
            s.files.status.clear();
            s.files.status.push_str(WAITS);
            s.notify();
        }
        if found.is_none() {
            return request.look.is_running();
        }
        found
    };
    match found {
        Some(Found::Folder {
            path,
            step: None,
            listing: Ok(entries),
        }) => {
            s.files.enter(path, entries);
            s.scroll_app_to_top(AppId::Files);
        }
        Some(Found::Folder {
            path,
            step: Some(step),
            listing: Ok(entries),
        }) => {
            if s.files.step_target(step) == Some(&path) {
                s.files.step(step, entries);
                s.scroll_app_to_top(AppId::Files);
            }
        }
        Some(Found::Folder {
            listing: Err(bar), ..
        }) => s.files.bar = Some(bar),
        Some(Found::First(Some((path, entries)))) if s.files.is_new() => {
            s.files.show(path, entries)
        }
        // Another row or no row can have the selection now.
        Some(Found::File { path, preview }) if s.files.selected_path == path => match preview {
            Ok(FilePreview { resolution, text }) => {
                s.files.intent_resolution = Some(resolution);
                match text {
                    Ok(text) => (s.files.preview_path, s.files.preview_text) = (path, text),
                    Err(e) => write_prefixed_str_into("Error: ", &e, &mut s.files.status),
                }
                if let Some(scroll) = s.files_preview_scroll {
                    scroll.scroll_to(0.0);
                }
            }
            Err(e) => write_prefixed_str_into("Error: ", &e, &mut s.files.status),
        },
        _ => {}
    }
    s.notify();
    false
}
