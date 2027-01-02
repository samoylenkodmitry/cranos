use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::write_cranscript_ok_json_into;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_host::send_json_err;
use crate::desktop_llm::finish_tool_http;
use crate::{boot_slots, cranscript, net, smp, tools};

use super::super::super::DesktopLoop;

impl DesktopLoop {
    pub(in super::super) fn handle_http_tool(
        &mut self,
        conn_idx: usize,
        name: String,
        payload: String,
        as_llm: bool,
    ) {
        let caller = if as_llm {
            cranos_runtime::dev_loop::DevCaller::Llm
        } else {
            cranos_runtime::dev_loop::DevCaller::User
        };
        let loopcd_label = self.shared.borrow().loopcd_label;
        let (model_name, model_size_mib, kv_pos, is_looped, prefill_cores, decode_cores) =
            match self.session.as_ref() {
                Some(s) => (
                    s.model_name(),
                    s.model_size_mib(),
                    s.metrics.kv_pos,
                    s.is_looped(),
                    s.worker_count(),
                    s.decode_worker_count(),
                ),
                None => (
                    "none",
                    0,
                    0,
                    false,
                    smp::physical_cores(),
                    smp::physical_cores(),
                ),
            };
        let ctx = tools::ToolContext {
            model_name,
            model_size_mib,
            kv_pos,
            max_seq_len: self.max_seq_len,
            is_looped,
            loopcd_label,
            prefill_cores,
            decode_cores,
            caller,
        };
        let Ok(invocation) = tools::try_begin_invocation() else {
            let body =
                b"{\"ok\":false,\"error\":\"pending tool completion queue full; retry shortly\"}\n";
            net::finish_http_response(
                conn_idx,
                "503 Service Unavailable",
                "application/json",
                body,
            );
            return;
        };
        let is_boot_slots = if !name.trim().is_empty() {
            name.trim() == "boot_slots"
        } else {
            extract_json_str_cow(&payload, "name").as_deref() == Some("boot_slots")
        };
        if is_boot_slots {
            if let Some(client) = net::HttpClient::new(conn_idx) {
                boot_slots::start_tool_http(
                    client,
                    invocation,
                    String::from("boot_slots"),
                    payload,
                    caller,
                );
            } else {
                let _ = tools::commit_outcome(
                    invocation,
                    &tools::ToolOutcome::plain(
                        String::from("boot_slots"),
                        String::from("[tool boot_slots -> client disconnected]"),
                        String::from("error: client disconnected"),
                    ),
                );
            }
            return;
        }
        let mut outcome = tools::execute_tool(&name, &payload, &ctx);
        if let Some(mut ticket) = outcome.wait_for_build.take() {
            ticket.attach_invocation(invocation);
            net::await_build(conn_idx, ticket);
            return;
        }
        let _ = tools::commit_outcome(invocation, &outcome);
        finish_tool_http(&mut self.http_resp_scratch, conn_idx, &outcome);
    }

    pub(in super::super) fn handle_http_script(
        &mut self,
        conn_idx: usize,
        code: String,
        arg: Option<String>,
    ) {
        match cranscript::run_script(&code, arg.as_deref()) {
            Ok(r) => {
                write_cranscript_ok_json_into(
                    &mut self.http_resp_scratch,
                    &r.return_val,
                    &r.output,
                    r.steps as u64,
                    r.elapsed_us,
                    r.drew_canvas,
                );
                net::finish_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    self.http_resp_scratch.as_bytes(),
                );
            }
            Err(e) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "400 Bad Request",
                    &e.message,
                );
            }
        }
    }
}
