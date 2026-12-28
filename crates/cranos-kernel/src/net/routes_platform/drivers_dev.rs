use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use cranos_net::http::{HttpRequestContext, dev_http_status, query_param_cow};

impl NetStack {
    pub(super) fn try_dispatch_drivers_dev(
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
            ("GET", "/drivers") => {
                let body = crate::driver_host::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/receipts") => {
                let body = crate::driver_host::receipts_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/camera/status") => {
                let body = crate::driver_host::camera_status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/camera/replay") => {
                self.send_422_result_json(
                    conn_idx,
                    crate::driver_host::camera_replay_attach_json(body_part),
                );
            }
            ("POST", "/drivers/camera/replay/disconnect") => {
                self.send_422_result_json(
                    conn_idx,
                    crate::driver_host::camera_replay_disconnect_json(body_part),
                );
            }
            ("POST", "/drivers/camera/replay/reconnect") => {
                self.send_422_result_json(
                    conn_idx,
                    crate::driver_host::camera_replay_reconnect_json(body_part),
                );
            }
            ("POST", "/drivers/camera/replay/detach") => {
                let body = crate::driver_host::camera_replay_detach_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/net/status") => {
                let body = crate::net_driver_sdk::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/net/selftest") => {
                self.send_422_result_json(conn_idx, crate::net_driver_sdk::selftest_json());
            }
            ("GET", "/drivers/gpu/status") => {
                let body = crate::gpu_driver_sdk::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/gpu/probe") => {
                self.send_422_result_json(conn_idx, crate::gpu_driver_sdk::probe_json());
            }
            ("POST", "/drivers/gpu/reset") => {
                self.send_422_result_json(conn_idx, crate::gpu_driver_sdk::reset_json());
            }
            ("GET", "/drivers/serial/status") => {
                let body = crate::usb_serial::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/serial/selftest") => {
                let body = crate::usb_serial::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/storage/status") => {
                let body = crate::storage_driver_sdk::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/storage/selftest") => {
                let body = crate::storage_driver_sdk::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/policy/status") => {
                let body = crate::boot_driver_guard::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/policy/evaluate") => {
                self.send_422_result_json(
                    conn_idx,
                    crate::boot_driver_guard::evaluate_json(body_part),
                );
            }
            ("POST", "/drivers/policy/selftest") => {
                let body = crate::boot_driver_guard::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/drivers/status") => {
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let body = crate::driver_host::job_status_json(id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/trial") => {
                self.send_422_result_json(conn_idx, crate::driver_host::trial_json(body_part));
            }
            ("POST", "/drivers/cancel") => {
                let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
                let body = crate::driver_host::cancel_json(id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/install") => {
                self.send_422_result_json(conn_idx, crate::driver_host::install_json(body_part));
            }
            ("POST", "/drivers/rollback") => {
                self.send_422_result_json(conn_idx, crate::driver_host::rollback_json(body_part));
            }
            ("POST", "/drivers/uninstall") => {
                self.send_422_result_json(conn_idx, crate::driver_host::uninstall_json(body_part));
            }
            ("POST", "/drivers/fault") => {
                self.send_422_result_json(conn_idx, crate::driver_host::fault_json(body_part));
            }
            ("POST", "/drivers/service/start") => {
                self.send_422_result_json(conn_idx, crate::driver_service::start_json(body_part));
            }
            ("POST", "/drivers/service/stop") => {
                self.send_422_result_json(conn_idx, crate::driver_service::stop_json(body_part));
            }
            ("POST", "/drivers/service/call") => {
                self.send_422_result_json(conn_idx, crate::driver_service::call_json(body_part));
            }
            ("GET", "/drivers/service/reply") => {
                let name = query_param_cow(path, "name").unwrap_or_default();
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let body = crate::driver_service::reply_json(&name, id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/drivers/service/cancel_call") => {
                self.send_422_result_json(
                    conn_idx,
                    crate::driver_service::cancel_call_json(body_part),
                );
            }
            ("GET", "/dev/acceptance/status") => {
                let body = crate::dev_acceptance::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/dev/acceptance/run") => {
                self.send_422_result_json(conn_idx, crate::dev_acceptance::run_json());
            }
            ("GET", "/dev/status") => {
                let body = crate::dev_loop::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/dev/receipts") => {
                let body = crate::dev_loop::receipts_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/dev/test") => {
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let body = crate::dev_loop::test_status_json(id);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/dev/policy") => match crate::dev_loop::set_policy_user_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            },
            ("POST", "/dev/cancel") => match crate::dev_loop::cancel_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            },
            ("POST", "/dev/op") | ("POST", "/dev/llm_op") => {
                let caller = if path_base == "/dev/llm_op" {
                    cranos_runtime::dev_loop::DevCaller::Llm
                } else {
                    cranos_runtime::dev_loop::DevCaller::User
                };
                if crate::dev_loop::is_async_kernel_op(body_part) {
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions
                        .push(PendingHttpAction::DevKernelOp {
                            conn_idx,
                            caller,
                            body: String::from(body_part),
                        });
                } else {
                    match crate::dev_loop::exec_op_json(caller, body_part) {
                        Ok(body) => {
                            self.send_api_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                &body,
                            );
                        }
                        Err((code, err)) => {
                            self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err);
                        }
                    }
                }
            }
            _ => return false,
        }
        true
    }

    fn send_422_result_json(&mut self, conn_idx: usize, result: Result<String, String>) {
        match result {
            Ok(body) => self.send_api_http_response(conn_idx, "200 OK", "application/json", &body),
            Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
        }
    }
}
