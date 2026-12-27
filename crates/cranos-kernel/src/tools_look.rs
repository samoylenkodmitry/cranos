//! Cooperative disk work for Kiwix, file search indexing, and built-in terminal commands.
use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_tools_found_archives_into, write_tools_indexing_status_into,
    write_tools_prefixed_status_into,
};
use cranos_runtime::kernel_apps_bridge_hotpath::{
    select_default_kiwix_archive, write_json_error_strict_into, write_kiwix_open_status_into,
    write_kiwix_search_status_into, write_search_indexed_status_into,
};

use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};
use crate::{desktop, net, search_index, zim};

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

enum HttpJob {
    SearchIndex {
        conn_idx: usize,
        path: String,
        max_files: usize,
        max_mb: usize,
    },
    ZimList {
        conn_idx: usize,
        rescan: bool,
    },
    ZimSearch {
        conn_idx: usize,
        query: String,
        archive: Option<String>,
        mode: Option<String>,
        limit: usize,
    },
    ZimRead {
        conn_idx: usize,
        archive: String,
        path: String,
        max_chars: usize,
        offset: usize,
        raw: bool,
    },
}

struct HttpReply {
    conn_idx: usize,
    status: &'static str,
    content_type: Cow<'static, str>,
    body: Vec<u8>,
}

static KIWIX_UI: SpinMutex<Look<KiwixUiOutcome>> = SpinMutex::new(Look::new());
static SEARCH_UI: SpinMutex<Look<Result<search_index::IndexStats, String>>> =
    SpinMutex::new(Look::new());
// Re-run the pending Files search once the in-flight index finishes building.
static SEARCH_QUERY_AFTER: AtomicBool = AtomicBool::new(false);
static TERM_LOOK: SpinMutex<Look<(u8, String)>> = SpinMutex::new(Look::new());
static TERM_QUEUE: SpinMutex<VecDeque<String>> = SpinMutex::new(VecDeque::new());
static HTTP_LOOK: SpinMutex<Look<HttpReply>> = SpinMutex::new(Look::new());
static HTTP_QUEUE: SpinMutex<VecDeque<HttpJob>> = SpinMutex::new(VecDeque::new());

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

/// Builds the file search index asynchronously for Files.
pub fn start_search_index(shared: &Rc<RefCell<UiShared>>, path: String) {
    {
        let mut s = shared.borrow_mut();
        write_tools_indexing_status_into(&mut s.files.status, &path);
        s.files.reading = true;
        s.notify();
    }
    SEARCH_UI
        .lock()
        .start(search_index::build_index_later(path, 4000, 64));
}

pub fn is_search_indexing() -> bool {
    SEARCH_UI.lock().is_running()
}

/// Requests a `UiAction::FilesQuery` as soon as the current index build completes.
pub fn queue_search_query() {
    SEARCH_QUERY_AFTER.store(true, Ordering::Relaxed);
}

/// Enqueues a disk-reading terminal command (`ls`, `cat`, `zims`, `smart`) to run cooperatively.
pub fn terminal_exec(cmd: String) {
    let mut look = TERM_LOOK.lock();
    if look.is_running() {
        TERM_QUEUE.lock().push_back(cmd);
    } else {
        look.start(desktop::exec_terminal_later(cmd));
    }
}

fn enqueue_http(job: HttpJob) {
    let mut look = HTTP_LOOK.lock();
    if look.is_running() {
        HTTP_QUEUE.lock().push_back(job);
    } else {
        look.start(run_http_job(job));
    }
}

pub fn http_search_index(conn_idx: usize, path: String, max_files: usize, max_mb: usize) {
    enqueue_http(HttpJob::SearchIndex {
        conn_idx,
        path,
        max_files,
        max_mb,
    });
}

pub fn http_zim_list(conn_idx: usize, rescan: bool) {
    enqueue_http(HttpJob::ZimList { conn_idx, rescan });
}

pub fn http_zim_search(
    conn_idx: usize,
    query: String,
    archive: Option<String>,
    mode: Option<String>,
    limit: usize,
) {
    enqueue_http(HttpJob::ZimSearch {
        conn_idx,
        query,
        archive,
        mode,
        limit,
    });
}

pub fn http_zim_read(
    conn_idx: usize,
    archive: String,
    path: String,
    max_chars: usize,
    offset: usize,
    raw: bool,
) {
    enqueue_http(HttpJob::ZimRead {
        conn_idx,
        archive,
        path,
        max_chars,
        offset,
        raw,
    });
}

fn json_error_body(err: &str) -> String {
    let mut out = String::with_capacity(28 + err.len());
    write_json_error_strict_into(&mut out, err);
    out
}

async fn run_http_job(job: HttpJob) -> HttpReply {
    match job {
        HttpJob::SearchIndex {
            conn_idx,
            path,
            max_files,
            max_mb,
        } => {
            let (status, body) =
                match search_index::build_index_later(path, max_files, max_mb).await {
                    Ok(st) => ("200 OK", search_index::format_stats_json(&st)),
                    Err(e) => ("400 Bad Request", json_error_body(&e)),
                };
            HttpReply {
                conn_idx,
                status,
                content_type: Cow::Borrowed("application/json"),
                body: body.into_bytes(),
            }
        }
        HttpJob::ZimList { conn_idx, rescan } => {
            let list = zim::discover_later(rescan).await;
            let body = zim::format_catalog_json(&list);
            HttpReply {
                conn_idx,
                status: "200 OK",
                content_type: Cow::Borrowed("application/json"),
                body: body.into_bytes(),
            }
        }
        HttpJob::ZimSearch {
            conn_idx,
            query,
            archive,
            mode,
            limit,
        } => {
            let mode_s = mode.as_deref().unwrap_or("auto");
            let (status, body) = match zim::search_later_borrowed(
                &query,
                archive.as_deref(),
                mode.as_deref(),
                limit,
            )
            .await
            {
                Ok((hits, arch_used, us)) => (
                    "200 OK",
                    zim::format_hits_json(&query, &arch_used, mode_s, us, &hits),
                ),
                Err(e) => ("400 Bad Request", json_error_body(&e)),
            };
            HttpReply {
                conn_idx,
                status,
                content_type: Cow::Borrowed("application/json"),
                body: body.into_bytes(),
            }
        }
        HttpJob::ZimRead {
            conn_idx,
            archive,
            path,
            max_chars,
            offset,
            raw,
        } => match zim::read_article_later(archive, path, max_chars, offset, raw).await {
            Ok((art, _)) if raw => HttpReply {
                conn_idx,
                status: "200 OK",
                content_type: Cow::Owned(art.mime),
                body: art.raw_bytes,
            },
            Ok((art, us)) => HttpReply {
                conn_idx,
                status: "200 OK",
                content_type: Cow::Borrowed("application/json"),
                body: zim::format_article_json(&art, us).into_bytes(),
            },
            Err(e) => HttpReply {
                conn_idx,
                status: "404 Not Found",
                content_type: Cow::Borrowed("application/json"),
                body: json_error_body(&e).into_bytes(),
            },
        },
    }
}

/// Polls in-flight Kiwix, search-index, terminal, and HTTP disk tasks. Returns true while busy.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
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

    let (search_done, search_busy) = {
        let mut look = SEARCH_UI.lock();
        (look.poll(), look.is_running())
    };
    if let Some(result) = search_done {
        let rerun = SEARCH_QUERY_AFTER.swap(false, Ordering::Relaxed);
        let mut s = shared.borrow_mut();
        s.files.reading = false;
        match result {
            Ok(st) => {
                write_search_indexed_status_into(
                    &mut s.files.status,
                    st.docs,
                    &st.root,
                    st.elapsed_ms,
                );
                if rerun && !s.files.search_query.trim().is_empty() {
                    s.actions.push(UiAction::FilesQuery);
                }
            }
            Err(e) => {
                write_tools_prefixed_status_into(&mut s.files.status, "Index error: ", &e);
            }
        }
        s.notify();
    }

    let (term_done, mut term_busy) = {
        let mut look = TERM_LOOK.lock();
        (look.poll(), look.is_running())
    };
    if let Some((kind, out)) = term_done {
        if let Some(next_cmd) = TERM_QUEUE.lock().pop_front() {
            TERM_LOOK
                .lock()
                .start(desktop::exec_terminal_later(next_cmd));
            term_busy = true;
        }
        let mut s = shared.borrow_mut();
        if !out.is_empty() {
            s.terminal.push(kind, out);
        }
        s.scroll_app_to_end(desktop::AppId::Terminal);
        s.notify();
    }

    let (http_done, mut http_busy) = {
        let mut look = HTTP_LOOK.lock();
        (look.poll(), look.is_running())
    };
    if let Some(reply) = http_done {
        if let Some(next_job) = HTTP_QUEUE.lock().pop_front() {
            HTTP_LOOK.lock().start(run_http_job(next_job));
            http_busy = true;
        }
        net::finish_http_response(
            reply.conn_idx,
            reply.status,
            &reply.content_type,
            &reply.body,
        );
    }

    kiwix_busy || search_busy || term_busy || http_busy
}
