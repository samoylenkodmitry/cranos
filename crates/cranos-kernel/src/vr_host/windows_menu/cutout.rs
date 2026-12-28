use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::format_debug_wrapped;
use cranvr_proto::message::{CaptureKind, CutoutImage, CutoutRequest, DESKTOP_STREAM, HostMsg};

use crate::vr_captures::{Then, cut_desktop_polygon, save_capture};

use super::super::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn handle_screen_cutout(
        &mut self,
        req: CutoutRequest,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let reply = if req.stream != DESKTOP_STREAM {
            CutoutImage {
                id: req.id,
                size_px: [0, 0],
                bounds_uv: [0.0; 4],
                png: Vec::new(),
                saved_path: None,
                error: Some(String::from("Unknown display stream.")),
            }
        } else {
            match self.snapshot_display_into_scratch(grant, 0) {
                Ok(meta) => {
                    let pixels = &self.capture_scratch[..meta.byte_len];
                    match cut_desktop_polygon(
                        meta.width,
                        meta.height,
                        meta.stride_bytes as usize,
                        meta.pixel_format,
                        pixels,
                        &req.polygon_uv,
                    ) {
                        Ok(out) => {
                            let _ = save_capture(
                                "cranvr-cutout",
                                "png",
                                "image/png",
                                "cutout",
                                out.png.clone(),
                                Then::Headset(CaptureKind::Screenshot, "Saved cutout"),
                            );
                            CutoutImage {
                                id: req.id,
                                size_px: out.size_px,
                                bounds_uv: out.bounds_uv,
                                png: out.png,
                                saved_path: None,
                                error: None,
                            }
                        }
                        Err(err) => CutoutImage {
                            id: req.id,
                            size_px: [0, 0],
                            bounds_uv: [0.0; 4],
                            png: Vec::new(),
                            saved_path: None,
                            error: Some(err),
                        },
                    }
                }
                Err(status) => CutoutImage {
                    id: req.id,
                    size_px: [0, 0],
                    bounds_uv: [0.0; 4],
                    png: Vec::new(),
                    saved_path: None,
                    error: Some(format_debug_wrapped(
                        "Display snapshot unavailable (",
                        &status,
                        ").",
                    )),
                },
            }
        };
        if self.session.is_some() {
            let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
            out_tcp.clear();
            let transport = {
                let sess = self.session.as_mut().expect("checked");
                let _ = sess
                    .core
                    .send_control(&HostMsg::ScreenCutout(reply), &mut out_tcp);
                sess.transport
            };
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
            self.reclaim_tcp_scratch(out_tcp);
        }
    }
}
