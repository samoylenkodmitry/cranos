use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::write_cranscript_ok_json_into;
use cranos_runtime::kernel_lib_spine_hotpath::{format_bare_json_error, format_pcap_headers};
#[cfg(feature = "desktop-demo")]
use cranos_runtime::kernel_lib_spine_hotpath::{
    write_demo_mode_err_json_into, write_demo_mode_ok_json_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_host::send_json_err;
#[cfg(feature = "desktop-demo")]
use crate::desktop_llm::{close_demo_session, open_demo_session};
use crate::desktop_llm::{finish_active_api, finish_tool_http, unload_active_model_async};
use crate::{boot_slots, cranscript, net, nvgpu_qwen4, remote_window, sandbox, smp, tools};

use super::super::DesktopLoop;

pub(super) fn handle_http_pcap(conn_idx: usize, duration_ms: u64) {
    match net::capture_pcap(duration_ms) {
        Ok((pcap, count)) => {
            let extra = format_pcap_headers(count);
            net::finish_http_response_extra(
                conn_idx,
                "200 OK",
                "application/vnd.tcpdump.pcap",
                &extra,
                &pcap,
            );
        }
        Err(e) => {
            let body = format_bare_json_error(e);
            net::finish_http_response(
                conn_idx,
                "500 Internal Server Error",
                "application/json",
                body.as_bytes(),
            );
        }
    }
}

pub(super) fn handle_http_sandbox(
    conn_idx: usize,
    code: String,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) {
    let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
    let status = match &res {
        Ok(_) => "200 OK",
        Err(sandbox::SandboxError::Fault(_)) => "200 OK",
        Err(sandbox::SandboxError::Assemble(_)) => "400 Bad Request",
        Err(sandbox::SandboxError::NotReady(_)) => "503 Service Unavailable",
    };
    let body = sandbox::format_result_json(&res);
    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
}

impl DesktopLoop {
    pub(super) fn handle_http_tool(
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

    pub(super) fn handle_http_script(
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

    pub(super) fn handle_http_load_model(
        &mut self,
        conn_idx: usize,
        selector: String,
        backend: Option<String>,
        fallback: Option<String>,
        open_chat: bool,
    ) {
        let mut profile = cranos_runtime::boot_profile::BootProfile::headless();
        profile.open_chat = open_chat;
        if let Some(b) = backend.as_deref() {
            match cranos_runtime::boot_profile::PreferredBackend::parse(b) {
                Ok(parsed) => profile.backend = parsed,
                Err(err) => {
                    send_json_err(
                        &mut self.http_resp_scratch,
                        conn_idx,
                        "400 Bad Request",
                        err,
                    );
                    return;
                }
            }
        }
        if let Some(f) = fallback.as_deref() {
            match cranos_runtime::boot_profile::FallbackPolicy::parse(f) {
                Ok(parsed) => profile.fallback = parsed,
                Err(err) => {
                    send_json_err(
                        &mut self.http_resp_scratch,
                        conn_idx,
                        "400 Bad Request",
                        err,
                    );
                    return;
                }
            }
        }
        if let Some(sess) = self.session.as_mut()
            && sess.is_busy()
        {
            sess.stop();
            if let Some(api) = self.active_api.take() {
                finish_active_api(api, sess);
            }
        }
        let load_ctx = nvgpu_qwen4::effective_max_seq_len(self.max_seq_len);
        self.active_model_load.start_http(
            conn_idx,
            selector,
            load_ctx,
            profile,
            &self.shared,
            &mut self.session,
        );
    }

    pub(super) fn handle_http_demo_mode(
        &mut self,
        conn_idx: usize,
        open: bool,
        tab: Option<String>,
        gpu: bool,
    ) {
        #[cfg(feature = "desktop-demo")]
        {
            if open {
                match open_demo_session(
                    self.boot_info.fb.width,
                    self.boot_info.fb.height,
                    self.ui_scale,
                    tab.as_deref(),
                    gpu,
                    &mut self.hw_fb,
                    self.cursor_x,
                    self.cursor_y,
                    self.cursor_moved,
                ) {
                    Ok(session) => {
                        let is_gpu = session.is_gpu();
                        self.demo_ui = Some(session);
                        let t_label = tab.as_deref().unwrap_or("default");
                        write_demo_mode_ok_json_into(&mut self.http_resp_scratch, is_gpu, t_label);
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            self.http_resp_scratch.as_bytes(),
                        );
                    }
                    Err(err) => {
                        write_demo_mode_err_json_into(&mut self.http_resp_scratch, &err);
                        net::finish_http_response(
                            conn_idx,
                            "500 Internal Server Error",
                            "application/json",
                            self.http_resp_scratch.as_bytes(),
                        );
                    }
                }
            } else {
                close_demo_session(
                    &mut self.demo_ui,
                    &mut self.ui,
                    &mut self.hw_fb,
                    self.cursor_moved,
                );
                net::finish_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    b"{\"ok\":true,\"active\":false}\n",
                );
            }
        }
        #[cfg(not(feature = "desktop-demo"))]
        {
            let _ = (open, tab, gpu);
            net::finish_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                b"{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features desktop-demo\"}\n",
            );
        }
    }

    pub(super) fn handle_http_remote_window(
        &mut self,
        conn_idx: usize,
        cmd: remote_window::RemoteWindowCmd,
    ) {
        match remote_window::execute(cmd) {
            Ok(body) => {
                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes())
            }
            Err(err) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "502 Bad Gateway",
                    &err,
                );
            }
        }
    }

    pub(super) fn handle_http_unload_model(&mut self, conn_idx: usize) {
        unload_active_model_async(
            "Remote HTTP",
            &mut self.gsp_autostart,
            &mut self.active_model_load,
            &mut self.session,
            &mut self.active_api,
            &self.shared,
        );
        net::finish_http_response(
            conn_idx,
            "200 OK",
            "application/json",
            b"{\"ok\":true,\"unloaded\":true}\n",
        );
    }
}
