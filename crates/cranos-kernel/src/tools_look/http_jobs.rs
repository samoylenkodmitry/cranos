use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_apps_bridge_hotpath::write_json_error_strict_into;

use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::{net, search_index, zim};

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

static HTTP_LOOK: SpinMutex<Look<HttpReply>> = SpinMutex::new(Look::new());
static HTTP_QUEUE: SpinMutex<VecDeque<HttpJob>> = SpinMutex::new(VecDeque::new());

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

pub(super) fn poll_http() -> bool {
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
    http_busy
}
