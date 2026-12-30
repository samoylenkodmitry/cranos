use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_tools_found_archives_into, write_tools_prefixed_status_into,
};
use cranos_runtime::kernel_apps_bridge_hotpath::{
    select_default_kiwix_archive, write_kiwix_open_status_into, write_kiwix_search_status_into,
};

use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{desktop, zim};

enum KiwixUiOutcome {
    Discover {
        list: Vec<zim::ZimArchiveInfo>,
        update_status: bool,
    },
    Search(Result<(Vec<zim::ZimSearchHit>, String, u64), String>),
    Open {
        result: Result<(zim::ZimArticle, u64), String>,
        offset: usize,
        is_back: bool,
    },
}

static KIWIX_UI: SpinMutex<Look<KiwixUiOutcome>> = SpinMutex::new(Look::new());

/// Starts an asynchronous Kiwix archive scan for the UI window.
pub fn kiwix_discover(shared: &Rc<RefCell<UiShared>>, force: bool) {
    {
        let mut s = shared.borrow_mut();
        s.kiwix.status.clear();
        s.kiwix.status.push_str("Scanning archives...");
        s.notify();
    }
    KIWIX_UI.lock().start(async move {
        let list = zim::discover_later(force).await;
        KiwixUiOutcome::Discover {
            list,
            update_status: true,
        }
    });
}

/// Starts a background boot-time Kiwix catalog scan without overwriting status text.
pub fn kiwix_discover_silent(force: bool) {
    KIWIX_UI.lock().start(async move {
        let list = zim::discover_later(force).await;
        KiwixUiOutcome::Discover {
            list,
            update_status: false,
        }
    });
}

/// Runs a Kiwix search asynchronously for the UI window.
pub fn kiwix_search(shared: &Rc<RefCell<UiShared>>, query: String, archive: String, mode: String) {
    {
        let mut s = shared.borrow_mut();
        s.kiwix.status.clear();
        s.kiwix.status.push_str("Searching...");
        s.notify();
    }
    KIWIX_UI.lock().start(async move {
        let result = zim::search_later(query, Some(archive), Some(mode), 15).await;
        KiwixUiOutcome::Search(result)
    });
}

/// Reads a Kiwix article asynchronously for the UI window.
pub fn kiwix_open(
    shared: &Rc<RefCell<UiShared>>,
    archive: String,
    path: String,
    offset: usize,
    is_back: bool,
) {
    {
        let mut s = shared.borrow_mut();
        s.kiwix.status.clear();
        s.kiwix.status.push_str("Loading article...");
        s.notify();
    }
    KIWIX_UI.lock().start(async move {
        let result = zim::read_article_later(archive, path, 6000, offset, false).await;
        KiwixUiOutcome::Open {
            result,
            offset,
            is_back,
        }
    });
}

pub(super) fn poll_kiwix(shared: &Rc<RefCell<UiShared>>) -> bool {
    let (kiwix_done, kiwix_busy) = {
        let mut look = KIWIX_UI.lock();
        (look.poll(), look.is_running())
    };
    if let Some(outcome) = kiwix_done {
        let mut s = shared.borrow_mut();
        match outcome {
            KiwixUiOutcome::Discover {
                list,
                update_status,
            } => {
                if s.kiwix.catalog.is_empty() {
                    let default =
                        select_default_kiwix_archive(list.iter().map(|z| z.filename.as_str()));
                    s.kiwix.selected_archive.clear();
                    s.kiwix.selected_archive.push_str(default);
                }
                if update_status {
                    write_tools_found_archives_into(&mut s.kiwix.status, list.len());
                }
                s.kiwix.catalog = list;
            }
            KiwixUiOutcome::Search(Ok((hits, used, us))) => {
                write_kiwix_search_status_into(&mut s.kiwix.status, hits.len(), us, &used);
                s.kiwix.hits = hits;
                s.kiwix.article_text.clear();
                s.scroll_app_to_top(desktop::AppId::Kiwix);
            }
            KiwixUiOutcome::Search(Err(e)) => {
                write_tools_prefixed_status_into(&mut s.kiwix.status, "Error: ", &e);
            }
            KiwixUiOutcome::Open {
                result: Ok((art, us)),
                offset,
                is_back,
            } => {
                if !is_back
                    && offset == 0
                    && !s.kiwix.article_path.is_empty()
                    && (s.kiwix.article_path != art.path || s.kiwix.article_archive != art.archive)
                {
                    let pa = core::mem::take(&mut s.kiwix.article_archive);
                    let pp = core::mem::take(&mut s.kiwix.article_path);
                    let pt = core::mem::take(&mut s.kiwix.article_title);
                    if s.kiwix.history.len() >= 24 {
                        s.kiwix.history.remove(0);
                    }
                    s.kiwix.history.push((pa, pp, pt));
                }
                s.kiwix.selected_archive.clear();
                s.kiwix.selected_archive.push_str(&art.archive);
                s.kiwix.article_title = art.title;
                s.kiwix.article_archive = art.archive;
                s.kiwix.article_path = art.path;
                s.kiwix.article_text = art.content;
                s.kiwix.article_offset = art.offset;
                s.kiwix.article_total = art.total_chars;
                write_kiwix_open_status_into(&mut s.kiwix.status, is_back, us, art.total_chars);
                s.scroll_app_to_top(desktop::AppId::Kiwix);
            }
            KiwixUiOutcome::Open {
                result: Err(e),
                is_back,
                ..
            } => {
                if !is_back {
                    write_tools_prefixed_status_into(&mut s.kiwix.status, "Read error: ", &e);
                }
            }
        }
        s.notify();
    }
    kiwix_busy
}
