use alloc::string::String;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_clipboard_approve_json_into, write_net_clipboard_gen_json_into,
    write_net_clipboard_policy_json_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_clipboard_req;

use crate::net::stack::NetStack;

impl NetStack {
    pub(super) fn handle_clipboard_post(&mut self, conn_idx: usize, body_part: &str) {
        let mut body = core::mem::take(&mut self.api_body_scratch);
        let mut json_scratch = self.take_api_json_scratch();
        let body_res: Result<(), String> = (|| {
            let req = parse_net_clipboard_req(body_part, &mut json_scratch)
                .map_err(|_| String::from("invalid JSON"))?;
            if let Some(text) = req.text.map(|s| s.resolve(&json_scratch)) {
                let g = crate::clipboard::set_host_text("API", text).map_err(String::from)?;
                write_net_clipboard_gen_json_into(g, &mut body);
                return Ok(());
            }
            match req.action.map(|s| s.resolve(&json_scratch)) {
                Some("approve") => {
                    let binding = crate::live_window::active_binding()
                        .ok_or_else(|| String::from("no active container"))?;
                    let shown = req.generation;
                    let (g, label) = crate::clipboard::approve_container(binding, shown)
                        .map_err(String::from)?;
                    write_net_clipboard_approve_json_into(g, &label, &mut body);
                    Ok(())
                }
                Some("policy") => {
                    let mode = req
                        .mode
                        .map(|s| s.resolve(&json_scratch))
                        .and_then(cranos_runtime::clipboard::ClipboardPolicy::parse)
                        .ok_or_else(|| String::from("expected mode: manual or auto"))?;
                    let binding = crate::live_window::active_binding()
                        .ok_or_else(|| String::from("no active container"))?;
                    let label = crate::clipboard::set_container_policy(binding, mode)
                        .ok_or_else(|| String::from("container not registered"))?;
                    write_net_clipboard_policy_json_into(mode.as_str(), &label, &mut body);
                    Ok(())
                }
                Some("clear") => {
                    crate::clipboard::clear_history();
                    body.clear();
                    body.push_str("{\"ok\":true,\"cleared\":true}\n");
                    Ok(())
                }
                _ => Err(String::from(
                    "expected text or action (approve|policy|clear)",
                )),
            }
        })();
        self.return_api_json_scratch(json_scratch);
        match body_res {
            Ok(()) => self.finish_api_scratch(conn_idx, "200 OK", "application/json", body),
            Err(e) => {
                if body.capacity() <= 65_536 {
                    self.api_body_scratch = body;
                }
                self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e);
            }
        }
    }
}
