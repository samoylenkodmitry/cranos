use super::super::stack::NetStack;
use cranos_net::http::{HttpRequestContext, query_param};

impl NetStack {
    pub(super) fn try_dispatch_runtime_security(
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
            ("GET", "/vm/window") => {
                let body = crate::live_window::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/vm/status") => {
                let mut body = crate::svm::status_json();
                crate::smp::append_core_idle_field_to_vm_status_json(&mut body);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/vm/virt/status") => {
                let body = crate::vtx::virt_status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/vmm/profiles") => {
                let body = crate::vmm_profiles::profiles_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/vmm/profiles/selftest") => {
                let body = crate::vmm_profiles::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/smp/tls_check") => {
                let body = crate::smp_selftest::tls_check_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/smp/selftest") => {
                let body = crate::smp_selftest::run_selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/worker/stats") => {
                let body = crate::worker::stats_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/worker/status") => {
                let id = query_param(path, "id")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let body = crate::worker::status_json(id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/worker/start") => match crate::worker::start_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            },
            ("POST", "/worker/cancel") => {
                let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
                let body = crate::worker::cancel_json(id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/services/ipc/status") => {
                let body = crate::services::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/services/ipc/revoke") => match crate::services::revoke_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            },
            ("POST", "/services/ipc/mic_pcm") => {
                match crate::services::push_mic_pcm_json(body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("POST", "/services/ipc/camera_frame") => {
                match crate::services::enqueue_camera_frame_json(body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("POST", "/services/ipc/tls_fixture") => {
                match crate::services::tls_fixture_json(body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/ring3_ui/status") => {
                let body = crate::ring3_ui_host::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/ring3_ui/exec_elf") => {
                let (ok, body) = crate::ring3_ui_host::exec_ring3_ui_elf_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/toolchain/differential/status") => {
                let body = crate::compiler_differential::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/toolchain/differential/selftest") => {
                let body = crate::compiler_differential::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/security/vault/policy") => {
                let body = crate::secret_vault_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/security/vault/selftest") => {
                let body = crate::secret_vault_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/security/capabilities/status") => {
                let body = crate::capability_broker::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/security/capabilities/selftest") => {
                let body = crate::capability_broker::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/security/attestation/status") => {
                let body = crate::measured_boot_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/security/attestation/selftest") => {
                match crate::measured_boot_policy::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/security/loader/policy") => {
                let body = crate::elf_loader_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/security/loader/selftest") => {
                let body = crate::elf_loader_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/packages/tx/policy") => {
                let body = crate::package_update_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/packages/tx/selftest") => {
                let body = crate::package_update_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/security/remote/policy") => {
                let body = crate::remote_access_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/security/remote/selftest") => {
                let body = crate::remote_access_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/system/app-watchdog/policy") => {
                let body = crate::app_watchdog_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/system/app-watchdog/selftest") => {
                let body = crate::app_watchdog_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/toolchain/proc-macro/policy") => {
                let body = crate::proc_macro_sandbox::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/toolchain/proc-macro/selftest") => {
                let body = crate::proc_macro_sandbox::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/services/ring3/status") => {
                let body = crate::ring3_core_services::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/services/ring3/start") => {
                let body = crate::ring3_core_services::start_persistent_services_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/services/ring3/stop") => {
                let body = crate::ring3_core_services::stop_persistent_services_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/services/ring3/http/test") => {
                let (code, body) = crate::ring3_core_services::http_test_json(body_part);
                let status = match code {
                    200 => "200 OK",
                    400 => "400 Bad Request",
                    _ => "503 Service Unavailable",
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/services/ring3/xapian/query") => {
                let (code, body) = crate::ring3_core_services::xapian_query_json(body_part);
                let status = match code {
                    200 => "200 OK",
                    400 => "400 Bad Request",
                    500 => "500 Internal Server Error",
                    _ => "503 Service Unavailable",
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/services/ring3/qwen/dispatch") => {
                let (code, body) = crate::ring3_core_services::qwen_dispatch_json(body_part);
                let status = match code {
                    200 => "200 OK",
                    400 => "400 Bad Request",
                    422 => "422 Unprocessable Entity",
                    500 => "500 Internal Server Error",
                    _ => "503 Service Unavailable",
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vmm/ring3/status") => {
                let body = crate::ring3_vmm::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/vmm/ring3/verify") => {
                let (code, body) = crate::ring3_vmm::verify_json(body_part);
                let status = match code {
                    200 => "200 OK",
                    400 => "400 Bad Request",
                    500 => "500 Internal Server Error",
                    _ => "503 Service Unavailable",
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vmm/ring3/stop") => {
                let body = crate::ring3_vmm::stop_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            _ => return false,
        }
        true
    }
}
