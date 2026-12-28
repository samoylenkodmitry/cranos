use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::borrow::Cow;
use alloc::string::String;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow};
use cranos_runtime::openai_sse::push_json_escape_strict;

impl NetStack {
    pub(super) fn try_dispatch_search_zim(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        match (method, path_base) {
            ("GET", "/search/web") => {
                let q = query_param(path, "q").unwrap_or_default();
                if q.trim().is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing ?q=\"}\n",
                    );
                    return true;
                }
                let limit = query_param(path, "n")
                    .or_else(|| query_param(path, "limit"))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(5);
                let engine = query_param(path, "engine");
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::WebSearch {
                        conn_idx,
                        query: q,
                        limit,
                        engine,
                    });
            }
            ("GET", "/search/fetch") => {
                let url = query_param(path, "url").unwrap_or_default();
                if url.trim().is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing ?url=\"}\n",
                    );
                    return true;
                }
                let max_chars = query_param(path, "max")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8000);
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions.push(PendingHttpAction::WebFetch {
                    conn_idx,
                    url,
                    max_chars,
                });
            }
            ("GET", "/search/config") | ("POST", "/search/config") => {
                if let Some(u) = query_param_cow(path, "searxng").or_else(|| {
                    crate::tools::extract_json_str(body_part, "searxng").map(Cow::Owned)
                }) {
                    crate::web::set_searxng_url(&u);
                }
                let cur = crate::web::searxng_url().unwrap_or_default();
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                body.reserve(cur.len() + 28);
                body.push_str("{\"ok\":true,\"searxng\":\"");
                push_json_escape_strict(&mut body, &cur);
                body.push_str("\"}\n");
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("POST", "/search/index") => {
                let p = query_param(path, "path")
                    .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                    .unwrap_or_else(|| String::from("/"));
                let max_files = query_param(path, "max_files")
                    .and_then(|s| s.parse::<usize>().ok())
                    .or_else(|| {
                        crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                    })
                    .unwrap_or(8000);
                let max_mb = query_param(path, "max_mb")
                    .and_then(|s| s.parse::<usize>().ok())
                    .or_else(|| {
                        crate::tools::extract_json_u64(body_part, "max_mb").map(|v| v as usize)
                    })
                    .unwrap_or(128);
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::SearchIndex {
                        conn_idx,
                        path: p,
                        max_files,
                        max_mb,
                    });
            }
            ("GET", "/search/files") => {
                let q = query_param_cow(path, "q").unwrap_or_default();
                let mode = query_param_cow(path, "mode").unwrap_or(Cow::Borrowed("bm25"));
                let limit = query_param_cow(path, "limit")
                    .or_else(|| query_param_cow(path, "n"))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(10);
                match crate::search_index::query(&q, &mode, limit) {
                    Ok((hits, us)) => {
                        let body = crate::search_index::format_hits_json(&q, &mode, us, &hits);
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                    }
                    Err(e) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(e.len() + 28);
                        body.push_str("{\"ok\":false,\"error\":\"");
                        push_json_escape_strict(&mut body, &e);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            body,
                        );
                    }
                }
            }
            ("GET", "/search/status") => {
                let body = match crate::search_index::stats() {
                    Some(s) => crate::search_index::format_stats_json(&s),
                    None => String::from("{\"ok\":true,\"docs\":0,\"indexed\":false}\n"),
                };
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/zim/browse") => {
                self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "text/html; charset=utf-8",
                    crate::zim::BROWSE_HTML,
                );
            }
            ("GET", "/zim/list") => {
                let rescan = query_param(path, "rescan")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::ZimList { conn_idx, rescan });
            }
            ("GET", "/zim/search") => {
                let query = query_param(path, "q")
                    .or_else(|| query_param(path, "query"))
                    .unwrap_or_default();
                let archive = query_param(path, "archive").filter(|s| !s.trim().is_empty());
                let mode = query_param(path, "mode").filter(|s| !s.trim().is_empty());
                let limit = query_param(path, "limit")
                    .or_else(|| query_param(path, "n"))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(10);
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::ZimSearch {
                        conn_idx,
                        query,
                        archive,
                        mode,
                        limit,
                    });
            }
            ("GET", "/zim/read") => {
                let archive = query_param(path, "archive").unwrap_or_default();
                let art_path = query_param(path, "path").unwrap_or_default();
                let max_chars = query_param(path, "max")
                    .or_else(|| query_param(path, "max_chars"))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8000);
                let offset = query_param(path, "offset")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                let raw = query_param(path, "raw")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions.push(PendingHttpAction::ZimRead {
                    conn_idx,
                    archive,
                    path: art_path,
                    max_chars,
                    offset,
                    raw,
                });
            }
            _ => return false,
        }
        true
    }
}
