//! Desktop-loop coordinator for non-blocking Web Reader, App Installer search,
//! and HTTP control-API network requests.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::net_tasks::{BoundedTaskQueue, NetTaskSlot};

use crate::{app_installer, cpu, desktop, net, openai, tools, ui::UiShared, ui_kit, web};

const MAX_CONCURRENT_HTTP_JOBS: usize = 8;

enum WebReaderOutcome {
    Fetch {
        started_ns: u64,
        result: Result<(u16, String, String), String>,
    },
    Search {
        started_ns: u64,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
}

struct InstallerSearchOutcome {
    search_gen: u64,
    query: String,
    hits: Vec<app_installer::PackageSearchHit>,
    errors: Vec<String>,
}

enum HttpJobOutcome {
    WebSearch {
        query: String,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
    WebFetch {
        result: Result<(u16, String, String), String>,
    },
    AppSearch {
        query: String,
        hits: Vec<app_installer::PackageSearchHit>,
        errors: Vec<String>,
    },
}

pub struct NetTasks {
    web_reader: NetTaskSlot<WebReaderOutcome>,
    installer_search: NetTaskSlot<InstallerSearchOutcome>,
    http_jobs: BoundedTaskQueue<(usize, u64), HttpJobOutcome, MAX_CONCURRENT_HTTP_JOBS>,
}

impl NetTasks {
    pub const fn new() -> Self {
        Self {
            web_reader: NetTaskSlot::new(),
            installer_search: NetTaskSlot::new(),
            http_jobs: BoundedTaskQueue::new(),
        }
    }

    pub fn start_web_fetch(&mut self, shared: &RefCell<UiShared>, url: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            s.web.status = format!("Loading {url}...");
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_fetch_markdown_async(url, 16_000).await;
            WebReaderOutcome::Fetch { started_ns, result }
        });
    }

    pub fn start_web_search(&mut self, shared: &RefCell<UiShared>, query: String, engine: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            s.web.status = format!("Searching '{query}'...");
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_search_async(query, 10, Some(engine)).await;
            WebReaderOutcome::Search { started_ns, result }
        });
    }

    pub fn start_installer_search(&mut self, shared: &RefCell<UiShared>, raw_query: &str) {
        match app_installer::begin_search(raw_query) {
            Ok(Some((search_gen, query))) => {
                shared.borrow_mut().notify();
                self.installer_search.start(async move {
                    let (hits, errors) = app_installer::fetch_packages_async(query.clone()).await;
                    InstallerSearchOutcome {
                        search_gen,
                        query,
                        hits,
                        errors,
                    }
                });
            }
            Ok(None) => {
                self.installer_search.cancel();
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    String::from("Showing featured Arch & AUR packages"),
                    cpu::now_nanos(),
                );
                s.notify();
            }
            Err(e) => {
                let mut s = shared.borrow_mut();
                s.desktop
                    .show_toast(format!("Search error: {e}"), cpu::now_nanos());
                s.notify();
            }
        }
    }

    pub fn spawn_http_web_search(
        &mut self,
        conn_idx: usize,
        query: String,
        limit: usize,
        engine: Option<String>,
    ) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let q_for_reply = query.clone();
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let result = web::web_search_async(query, limit, engine).await;
            HttpJobOutcome::WebSearch {
                query: q_for_reply,
                result,
            }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    pub fn spawn_http_web_fetch(&mut self, conn_idx: usize, url: String, max_chars: usize) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let result = web::web_fetch_markdown_async(url, max_chars).await;
            HttpJobOutcome::WebFetch { result }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    pub fn spawn_http_app_search(&mut self, conn_idx: usize, raw_query: String) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let trimmed = raw_query.trim();
        if trimmed.is_empty() {
            let body = format!("{}\n", app_installer::http_search_json("", &[], &[]));
            net::finish_http_response_for(
                conn_idx,
                token,
                "200 OK",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
        if trimmed.len() > 64 {
            let body = "{\"ok\":false,\"error\":\"Search query too long\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "400 Bad Request",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
        let query = String::from(trimmed);
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let (hits, errors) = app_installer::fetch_packages_async(query.clone()).await;
            HttpJobOutcome::AppSearch {
                query,
                hits,
                errors,
            }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    /// Advances every active network future once without blocking the desktop loop.
    pub fn poll(&mut self, shared: &RefCell<UiShared>) {
        if let Some((_, outcome)) = self.web_reader.poll() {
            match outcome {
                WebReaderOutcome::Fetch { started_ns, result } => match result {
                    Ok((code, final_url, md)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        s.web.status = format!("HTTP {} in {} ms", code, ms);
                        s.web.page_url = final_url;
                        s.web.page_text = md;
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.status = format!("Fetch error: {}", e);
                        s.notify();
                    }
                },
                WebReaderOutcome::Search { started_ns, result } => match result {
                    Ok((res, note)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        s.web.status = format!(
                            "{} in {ms} ms ({note})",
                            ui_kit::counted(res.len(), "result", "results")
                        );
                        s.web.results = res;
                        s.web.page_text.clear();
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.status = format!("Error: {}", e);
                        s.notify();
                    }
                },
            }
        }

        if let Some((_, out)) = self.installer_search.poll()
            && let Some(res) =
                app_installer::finish_search(out.search_gen, &out.query, out.hits, out.errors)
        {
            let note = match res {
                Ok(hits) => format!("Found {}", ui_kit::counted(hits.len(), "package", "packages")),
                Err(e) => format!("Search error: {e}"),
            };
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(note, cpu::now_nanos());
            s.notify();
        }

        // Prune disconnected HTTP API clients immediately so their TCP/DNS slots release.
        self.http_jobs
            .retain_keys(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));

        for ((conn_idx, token), outcome) in self.http_jobs.poll_all() {
            match outcome {
                HttpJobOutcome::WebSearch { query, result } => {
                    let (status, body) = match result {
                        Ok((results, note)) => {
                            ("200 OK", web::format_results_json(&query, &note, &results))
                        }
                        Err(e) => (
                            "502 Bad Gateway",
                            format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                openai::json_escape_strict(&e)
                            ),
                        ),
                    };
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        status,
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::WebFetch { result } => {
                    let (status, body) = match result {
                        Ok((code, final_url, md)) => (
                            "200 OK",
                            format!(
                                "{{\"ok\":true,\"status\":{},\"url\":\"{}\",\"content\":\"{}\"}}\n",
                                code,
                                openai::json_escape_strict(&final_url),
                                openai::json_escape_strict(&md),
                            ),
                        ),
                        Err(e) => (
                            "502 Bad Gateway",
                            format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                openai::json_escape_strict(&e)
                            ),
                        ),
                    };
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        status,
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::AppSearch {
                    query,
                    hits,
                    errors,
                } => {
                    if hits.is_empty() && !errors.is_empty() {
                        let msg = errors.join("; ");
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}\n",
                            tools::json_escape(&msg)
                        );
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "502 Bad Gateway",
                            "application/json",
                            body.as_bytes(),
                        );
                    } else {
                        let body = format!(
                            "{}\n",
                            app_installer::http_search_json(&query, &hits, &errors)
                        );
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                }
            }
        }
    }
}
