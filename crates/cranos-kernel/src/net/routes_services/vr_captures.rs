use super::super::api_server::{HttpClient, PendingHttpAction};
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, url_decode};

impl NetStack {
    pub(super) fn try_dispatch_vr_captures(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path = ctx.path;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/vr/captures" {
            let captures = crate::vr_captures::list_captures_json();
            self.send_api_json_line(conn_idx, "200 OK", &captures);
        } else if method == "POST" && path_base == "/vr/captures/screenshot" {
            // The answer comes when the disk has the picture.
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) =
                crate::vr_captures::capture_desktop_screenshot("cranvr-screenshot", then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/cutout" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            const CENTER_CUTOUT: [[f32; 2]; 4] =
                [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
            if let Err(err) = crate::vr_captures::capture_desktop_cutout(&CENTER_CUTOUT, then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/recording" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) = crate::vr_captures::capture_sample_mp4_recording(then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/quest_sync" {
            let kind_param = query_param_cow(path, "kind");
            let is_video = kind_param
                .as_deref()
                .is_some_and(|k| k.eq_ignore_ascii_case("video") || k.eq_ignore_ascii_case("mp4"));
            let trimmed_body = body_part.trim();
            let use_default_payload = trimmed_body.is_empty() || trimmed_body == "{}";
            let (kind, hint_name, payload) = if is_video {
                (
                    cranvr_proto::message::CaptureKind::Video,
                    "quest_clip.mp4",
                    if use_default_payload {
                        // Minimal valid ISO BMFF ftyp header payload for Quest video sync transfer.
                        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08free"
                            .to_vec()
                    } else {
                        body_part.as_bytes().to_vec()
                    },
                )
            } else {
                let png = if use_default_payload {
                    crate::fb::snapshot_shadow_bytes()
                        .and_then(|(w, h, stride, fmt, pixels)| {
                            crate::vr_captures::encode_desktop_screenshot_png(
                                w, h, stride, fmt, &pixels,
                            )
                            .ok()
                        })
                        .unwrap_or_else(|| b"\x89PNG\r\n\x1a\nQUESTSYNC".to_vec())
                } else {
                    body_part.as_bytes().to_vec()
                };
                (
                    cranvr_proto::message::CaptureKind::Screenshot,
                    "quest_shot.png",
                    png,
                )
            };
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Synced");
            if let Err(err) =
                crate::vr_captures::receive_quest_sync_capture(kind, hint_name, payload, then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/discard" {
            let name = query_param(path, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_default();
            match crate::vr_captures::discard_unsaved_capture(&name) {
                Ok(freed_bytes) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"discarded\":true,\"freed_bytes\":{freed_bytes},\"ok\":true}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => {
                    let status = if err == "capture not found" {
                        "404 Not Found"
                    } else if err == "invalid capture filename" {
                        "400 Bad Request"
                    } else {
                        "409 Conflict"
                    };
                    self.send_api_serde_err(conn_idx, status, true, err, true);
                }
            }
        } else if method == "POST" && path_base == "/vr/captures/sync" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SaveCaptures { conn_idx });
        } else if method == "GET"
            && let Some(cap_name) = path_base.strip_prefix("/vr/captures/")
        {
            let decoded = url_decode(cap_name);
            if let Some((content_type, bytes)) = crate::vr_captures::read_capture(&decoded) {
                self.send_api_http_bytes(conn_idx, "200 OK", content_type, &bytes);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"capture not found\"}\n",
                );
            }
        } else {
            return false;
        }
        true
    }
}
