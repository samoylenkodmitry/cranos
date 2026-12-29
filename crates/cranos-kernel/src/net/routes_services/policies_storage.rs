use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use cranos_net::http::HttpRequestContext;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_storage_vfs_req;

impl NetStack {
    pub(super) fn try_dispatch_policies_storage(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/storage/snapshots/retention" {
            let body = crate::snapshot_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/snapshots/retention/selftest" {
            match crate::snapshot_retention_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "POST" && path_base == "/storage/sticks" {
            match crate::sticks::api(body_part) {
                Ok(()) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":true}\n",
                ),
                Err(why) => self.send_api_serde_err(conn_idx, "200 OK", true, &why, true),
            }
        } else if method == "POST" && path_base == "/storage/vfs" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_storage_vfs_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let action = String::from(v.action.map_or("", |x| x.resolve(&json_scratch)));
                    let path = String::from(v.path.map_or("", |x| x.resolve(&json_scratch)));
                    // The disk can be slow. The desktop goes on until the answer comes.
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions.push(if action == "write" {
                        PendingHttpAction::WriteText {
                            conn_idx,
                            path,
                            text: String::from(v.text.map_or("", |x| x.resolve(&json_scratch))),
                        }
                    } else {
                        PendingHttpAction::Files {
                            conn_idx,
                            action,
                            path,
                            dst: v.dst.map(|x| String::from(x.resolve(&json_scratch))),
                        }
                    });
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/storage/qos/status" {
            let body = crate::io_qos_scheduler::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/qos/selftest" {
            match crate::io_qos_scheduler::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/cpu/topology/policy" {
            let body = crate::cpu_topology_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/cpu/topology/selftest" {
            match crate::cpu_topology_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/memory/pressure/policy" {
            let body = crate::memory_pressure_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/memory/pressure/selftest" {
            match crate::memory_pressure_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/arbiter/policy" {
            let body = crate::gpu_queue_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/arbiter/selftest" {
            match crate::gpu_queue_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/media-engine/policy" {
            let body = crate::media_codec_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/media-engine/selftest" {
            match crate::media_codec_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/system/backup/policy" {
            let body = crate::config_backup_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/backup/selftest" {
            match crate::config_backup_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/system/maintenance/policy" {
            let body = crate::maintenance_sched_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/maintenance/selftest" {
            match crate::maintenance_sched_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/trash/policy" {
            let body = crate::trash_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/trash/selftest" {
            match crate::trash_retention_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/nvme-health/policy" {
            let body = crate::nvme_health_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/nvme-health/selftest" {
            match crate::nvme_health_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/system/quotas" {
            let body = crate::resource_quota::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/quotas/selftest" {
            match crate::resource_quota::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/system/supervisor/status" {
            let body = crate::service_supervisor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/supervisor/selftest" {
            let body = crate::service_supervisor::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/capture/pipeline/status" {
            let body = crate::capture_pipeline::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/capture/pipeline/selftest" {
            match crate::capture_pipeline::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else {
            return false;
        }
        true
    }
}
