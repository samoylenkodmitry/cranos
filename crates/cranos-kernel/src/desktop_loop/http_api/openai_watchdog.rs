use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_core_loop_hotpath::write_input_summary_into;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::compute_sse_max_hold;
use cranos_runtime::kernel_lib_spine_hotpath::format_prefix_u64;
use cranos_runtime::session_end::{Goal, Origin};

use crate::desktop_llm::ActiveApiStream;
use crate::llm_session::LlmSession;
use crate::ui::ChatMessage;
use crate::{cpu, desktop, hda, hw_watchdog, kprintln, local_time, net, openai, session_end, xhci};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn poll_openai_and_peripherals(&mut self) {
        // Dispatch incoming bare-metal OpenAI HTTP API request when LLM is idle.
        if self.active_api.is_none()
            && self.session.as_ref().is_some_and(|s| !s.is_busy())
            && let Some((conn_idx, req)) = net::take_pending_api_prompt()
            && net::is_api_conn_alive(conn_idx)
            && let Some(sess) = self.session.as_mut()
        {
            let (default_think, default_max) = {
                let s = self.shared.borrow();
                (s.thinking, s.max_gen_tokens)
            };
            let max_tok = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
            let (prompt_tokens, cached_tokens) =
                sess.start_openai_chat(&req, default_think, max_tok);
            let preview = req
                .messages
                .into_iter()
                .rev()
                .find(|m| !m.content.is_empty())
                .map(|m| m.content)
                .unwrap_or_default();
            {
                let mut s = self.shared.borrow_mut();
                if req.clear {
                    s.messages.clear();
                }
                s.desktop.open_or_focus(desktop::AppId::Chat);
                s.messages.push(ChatMessage {
                    is_user: true,
                    text: preview,
                    meta: String::new(),
                });
                s.messages.push(ChatMessage {
                    is_user: false,
                    text: String::new(),
                    meta: String::from("prefilling..."),
                });
                s.phase = sess.phase();
                s.perf = sess.metrics;
                s.request_scroll_to_bottom(true);
                s.notify();
            }
            self.api_req_seq = self.api_req_seq.wrapping_add(1);
            let req_id = format_prefix_u64("chatcmpl-cranos-", self.api_req_seq);
            let created = local_time::unix_or_built();
            let model = String::from(sess.model_name());
            let external_tools = matches!(req.tool_mode, openai::ToolMode::External { .. });
            let stream_ok = if req.stream {
                if net::begin_api_sse(conn_idx) {
                    let role_ev = openai::format_sse_role_chunk(&req_id, created, &model);
                    net::push_api_sse_chunk(conn_idx, role_ev.as_bytes());
                    true
                } else {
                    false
                }
            } else {
                true
            };
            if stream_ok {
                let max_stop_hold = compute_sse_max_hold(&req.stop, external_tools);
                self.active_api = Some(ActiveApiStream {
                    conn_idx,
                    req_id,
                    req_seq: self.api_req_seq,
                    created,
                    model,
                    stream: req.stream,
                    include_usage: req.include_usage,
                    return_token_ids: req.return_token_ids,
                    external_tools,
                    max_stop_hold,
                    stop: req.stop,
                    prompt_tokens,
                    cached_tokens,
                    raw_text: String::new(),
                    emitted_bytes: 0,
                    tool_calls: Vec::new(),
                    sent_tc_count: 0,
                });
            } else {
                sess.stop();
            }
        }

        // Refresh UI network summary and enforce active watchdog policy (explicit ESP and/or Slot B trial).
        let now_net = cpu::now_nanos();
        if now_net.saturating_sub(self.last_net_check_ns) >= 1_000_000_000 {
            self.last_net_check_ns = now_net;
            let active_watchdog_secs = hw_watchdog::active_timeout_secs();
            if active_watchdog_secs > 0 {
                self.watchdog_activity_ns = self
                    .watchdog_activity_ns
                    .max(net::last_remote_activity_ns());
                if self.session.as_ref().is_some_and(LlmSession::is_busy)
                    || self.active_model_load.is_active()
                {
                    self.watchdog_activity_ns = now_net;
                }
                let elapsed_s =
                    (now_net.saturating_sub(self.watchdog_activity_ns) / 1_000_000_000) as u32;
                match hw_watchdog::check_elapsed(elapsed_s) {
                    cranos_boot_info::watchdog::WatchdogDeadline::Expired => {
                        if !session_end::is_active() {
                            kprintln!(
                                "[watchdog] {}s unattended timeout expired -> rebooting to default OS",
                                active_watchdog_secs
                            );
                            hda::stop();
                            let _ = session_end::request(
                                Goal::Restart { entry: None },
                                Origin::Watchdog,
                            );
                        }
                        hw_watchdog::pet();
                    }
                    cranos_boot_info::watchdog::WatchdogDeadline::Remaining(left) => {
                        net::set_watchdog_left_s(left);
                        hw_watchdog::pet();
                    }
                    cranos_boot_info::watchdog::WatchdogDeadline::Disabled => {
                        net::set_watchdog_left_s(0);
                        hw_watchdog::pet();
                    }
                }
            } else {
                net::set_watchdog_left_s(0);
                hw_watchdog::pet();
            }
            let cur_net = net::summary_line();
            let link = net::desktop_link();
            let mut s = self.shared.borrow_mut();
            if s.sys.net_summary != cur_net || s.sys.link != link {
                s.sys.net_summary = cur_net;
                s.sys.link = link;
                s.notify();
            }
        }

        // Detect USB controller completion and hot-plugged / unplugged USB HID devices.
        let cur_usb_ctrls = xhci::controller_count();
        let cur_usb_hids = xhci::hid_device_count();
        if cur_usb_ctrls != self.last_usb_ctrls || cur_usb_hids != self.last_usb_hids {
            if cur_usb_hids > self.last_usb_hids {
                self.cursor_moved = true;
                self.hw_fb
                    .draw_cursor(self.cursor_x as u32, self.cursor_y as u32);
            }
            self.last_usb_ctrls = cur_usb_ctrls;
            self.last_usb_hids = cur_usb_hids;
            let mut s = self.shared.borrow_mut();
            s.usb_hid_count = cur_usb_hids;
            write_input_summary_into(&mut s.sys.input_summary, cur_usb_ctrls, cur_usb_hids);
            s.notify();
        }
    }
}
