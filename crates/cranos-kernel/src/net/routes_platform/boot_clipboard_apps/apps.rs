use alloc::string::String;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow};
use cranos_runtime::kernel_net_process_hotpath::write_vr_game_entry_json_into;

use crate::net::api_server::PendingHttpAction;
use crate::net::listener::ApiConnState;
use crate::net::stack::NetStack;

impl NetStack {
    pub(super) fn try_dispatch_apps_and_vr_games(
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
            ("GET", "/apps/search") => {
                let query = query_param(path, "q").unwrap_or_default();
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppSearch { conn_idx, query });
            }
            ("GET", "/apps/install/status") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallStatus { conn_idx });
            }
            ("POST", "/apps/install/rescan") => {
                crate::app_installer::rescan_builder();
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallStatus { conn_idx });
            }
            ("POST", "/apps/install/cancel") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallCancel {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            ("POST", "/apps/install") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstall {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            ("GET", "/apps/catalog/policy") => {
                let body = crate::app_catalog_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/apps/catalog/selftest") => {
                match crate::app_catalog_policy::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/apps/url-router/policy") => {
                let body = crate::url_scheme_router::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/apps/url-router/selftest") => {
                match crate::url_scheme_router::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/apps/packages/catalog") => {
                let (status, body) = crate::app_installer::revisions::catalog_json();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/publish") => {
                let (status, body) = crate::app_installer::revisions::publish_json(body_part);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/rollback") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::rollback_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/mode") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let mode = query_param(path, "mode")
                    .or_else(|| crate::tools::extract_json_str(body_part, "mode"))
                    .unwrap_or_default();
                let group = query_param(path, "group")
                    .or_else(|| crate::tools::extract_json_str(body_part, "group"));
                let (status, body) = crate::app_installer::revisions::switch_mode_json(
                    &app_id,
                    &mode,
                    group.as_deref(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/remove") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::remove_app_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/home/write") => {
                let app_id = query_param(path, "app")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app"))
                    .unwrap_or_default();
                let rel_path = query_param(path, "path")
                    .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                    .unwrap_or_default();
                let content = crate::tools::extract_json_str(body_part, "content")
                    .unwrap_or_else(|| String::from(body_part));
                let (status, body) = crate::app_installer::revisions::home_write_json(
                    &app_id,
                    &rel_path,
                    content.as_bytes(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/apps/packages/home/read") => {
                let app_id = query_param(path, "app").unwrap_or_default();
                let rel_path = query_param(path, "path").unwrap_or_default();
                match crate::app_installer::revisions::home_read_bytes(&app_id, &rel_path) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            ("GET", "/apps/packages/home/list") => {
                let app_id = query_param(path, "app").unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::home_list_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vr/games") => {
                let rescan = query_param_cow(path, "rescan").as_deref() == Some("1");
                if rescan {
                    crate::vr_games::show(crate::vr_games::find());
                }
                let games = crate::vr_games::list();
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                body.reserve(64 + games.len() * 192);
                body.push_str("{\"games\":[");
                for (i, g) in games.iter().enumerate() {
                    write_vr_game_entry_json_into(
                        &mut body,
                        i,
                        &g.app_id,
                        &g.exe_rel,
                        &g.install_dir,
                        &g.library_root,
                        &g.name,
                    );
                }
                body.push_str("],\"ok\":true}");
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("POST", "/vr/games/launch") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::VrLaunchGame {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            _ => return false,
        }
        true
    }
}
