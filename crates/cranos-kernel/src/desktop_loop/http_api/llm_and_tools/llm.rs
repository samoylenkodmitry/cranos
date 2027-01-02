use alloc::string::String;

#[cfg(feature = "desktop-demo")]
use cranos_runtime::kernel_lib_spine_hotpath::{
    write_demo_mode_err_json_into, write_demo_mode_ok_json_into,
};

use crate::desktop_host::send_json_err;
#[cfg(feature = "desktop-demo")]
use crate::desktop_llm::{close_demo_session, open_demo_session};
use crate::desktop_llm::{finish_active_api, unload_active_model_async};
use crate::{net, nvgpu_qwen4, remote_window};

use super::super::super::DesktopLoop;

impl DesktopLoop {
    pub(in super::super) fn handle_http_load_model(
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

    pub(in super::super) fn handle_http_demo_mode(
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

    pub(in super::super) fn handle_http_remote_window(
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

    pub(in super::super) fn handle_http_unload_model(&mut self, conn_idx: usize) {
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
