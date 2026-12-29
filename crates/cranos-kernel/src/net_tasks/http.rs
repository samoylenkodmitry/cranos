use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_json_error_joined_loose_into, write_json_error_strict_into, write_web_fetch_json_into,
};
use cranos_runtime::kernel_cranpose_clip_search_hotpath::trim_string_in_place;

use crate::{app_installer, net, system_config, web};

use super::tasks::{HttpJobOutcome, NetTasks};

impl NetTasks {
    fn prune_disconnected_http_jobs(&mut self) {
        self.http_jobs
            .retain_keys(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));
    }

    fn enqueue_config_status(&mut self, conn_idx: usize, restart: bool) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let keep = |&(idx, tok): &(usize, u64)| net::http_conn_waiting(idx, tok);
        let result = if restart {
            self.config_status
                .restart_with((conn_idx, token), keep, system_config::status_reply)
        } else {
            self.config_status
                .attach_or_start((conn_idx, token), keep, system_config::status_reply)
        };
        if result.is_err() {
            let body = b"{\"ok\":false,\"error\":\"too many requests run now\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                body,
            );
        }
    }

    pub fn spawn_config_status(&mut self, conn_idx: usize) {
        self.enqueue_config_status(conn_idx, false);
    }

    pub fn refresh_config_status(&mut self, conn_idx: usize) {
        self.enqueue_config_status(conn_idx, true);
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
        self.prune_disconnected_http_jobs();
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

    /// Runs a long request while the desktop goes on. The answer is a JSON text.
    pub fn spawn_http(
        &mut self,
        conn_idx: usize,
        job: impl Future<Output = Result<String, String>> + 'static,
    ) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        self.prune_disconnected_http_jobs();
        if self
            .http_jobs
            .spawn(
                (conn_idx, token),
                async move { HttpJobOutcome::Json(job.await) },
            )
            .is_err()
        {
            let body = b"{\"ok\":false,\"error\":\"too many requests run now\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                body,
            );
        }
    }

    pub fn spawn_http_web_fetch(&mut self, conn_idx: usize, url: String, max_chars: usize) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        self.prune_disconnected_http_jobs();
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

    pub fn spawn_http_app_search(&mut self, conn_idx: usize, mut raw_query: String) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        trim_string_in_place(&mut raw_query);
        if raw_query.is_empty() {
            app_installer::answer_search(
                net::HttpClient { conn_idx, token },
                String::new(),
                Vec::new(),
                Vec::new(),
            );
            return;
        }
        if raw_query.len() > 64 {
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
        self.prune_disconnected_http_jobs();
        let query = raw_query;
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let (hits, errors) = app_installer::fetch_packages_async(&query).await;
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

    pub(super) fn poll_http(&mut self) {
        // Prune disconnected HTTP API clients immediately so their TCP/DNS slots release.
        self.prune_disconnected_http_jobs();
        self.config_status
            .retain_waiters(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));

        self.config_status.poll_into(|waiters, result| {
            let body = format_json_result(result);
            for &(conn_idx, token) in waiters {
                net::finish_http_response_for(
                    conn_idx,
                    token,
                    "200 OK",
                    "application/json",
                    body.as_bytes(),
                );
            }
        });

        self.http_jobs
            .poll_each(|(conn_idx, token), outcome| match outcome {
                HttpJobOutcome::Json(result) => {
                    let body = format_json_result(result);
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::WebSearch { query, result } => {
                    let (status, body) = match result {
                        Ok((results, note)) => {
                            ("200 OK", web::format_results_json(&query, &note, &results))
                        }
                        Err(e) => {
                            let mut buf = String::with_capacity(28 + e.len());
                            write_json_error_strict_into(&mut buf, &e);
                            ("502 Bad Gateway", buf)
                        }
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
                        Ok((code, final_url, md)) => {
                            let mut buf = String::with_capacity(48 + final_url.len() + md.len());
                            write_web_fetch_json_into(&mut buf, code, &final_url, &md);
                            ("200 OK", buf)
                        }
                        Err(e) => {
                            let mut buf = String::with_capacity(28 + e.len());
                            write_json_error_strict_into(&mut buf, &e);
                            ("502 Bad Gateway", buf)
                        }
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
                        let est: usize = errors.iter().map(|e| e.len() + 2).sum();
                        let mut body = String::with_capacity(28 + est);
                        write_json_error_joined_loose_into(&mut body, &errors);
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "502 Bad Gateway",
                            "application/json",
                            body.as_bytes(),
                        );
                    } else {
                        app_installer::answer_search(
                            net::HttpClient { conn_idx, token },
                            query,
                            hits,
                            errors,
                        );
                    }
                }
            });
    }
}

fn format_json_result(result: Result<String, String>) -> String {
    match result {
        Ok(body) => body,
        Err(why) => {
            let mut buf = String::with_capacity(28 + why.len());
            write_json_error_strict_into(&mut buf, &why);
            buf
        }
    }
}
