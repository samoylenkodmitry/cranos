use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::WinLinkEntry;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::encode_win_mapped_frame;
use cranos_runtime::start_record::Step;
use cranos_runtime::surface::Binding;
use cranos_runtime::win_agent_proto::{
    CAP_FRAME_REQUEST, FrameEncoding, decode_frame_to_rgba8_into,
};
use cranos_runtime::win_lifecycle::{RunId, WindowContinuityProof};
use cranos_runtime::window_protocol_v2::{
    MetaResultV2, PRESENT_FLAG_OPAQUE, PixelFormatV2, PresentV2, WM_V2_VERSION, WindowMetaV2,
};

use crate::{kprintln, live_window};

use super::super::host::WinAgentHost;

pub(super) struct WinFramePacket<'a> {
    pub(super) local_win_id: u32,
    pub(super) host_token: u64,
    pub(super) commit_seq: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) encoding: FrameEncoding,
    pub(super) request: u32,
    pub(super) data: &'a [u8],
}

impl WinAgentHost {
    pub(super) fn handle_win_meta(
        &mut self,
        meta: &WindowMetaV2,
        proof: WindowContinuityProof,
        binding: Option<Binding>,
        now_ns: u64,
    ) {
        let (Some(b), Some(sgen)) = (binding, self.active_session_gen) else {
            return;
        };
        match live_window::handle_meta_v2_result(b, meta) {
            MetaResultV2::Mapped {
                host_id,
                host_token,
            } => {
                self.start.mark(Step::Window, crate::cpu::now_nanos);
                live_window::set_v2_window_numbered_resizes(
                    b,
                    host_id,
                    (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0,
                );
                self.ctrl.register_mapped_window(
                    host_id,
                    RunId(u64::from(meta.launch_id)),
                    sgen,
                    proof,
                );
                self.local_to_host.insert_or_replace(WinLinkEntry {
                    local_win_id: meta.local_win_id,
                    host_id,
                    host_token,
                });
                let reply = encode_win_mapped_frame(meta.local_win_id, host_id.0, host_token, 0);
                let _ = self.tcp.send_urgent(&reply, now_ns);
                kprintln!(
                    "[win-agent] mapped local={} host={} launch={} kind={} modal={} title='{}'",
                    meta.local_win_id,
                    host_id.0,
                    meta.launch_id,
                    meta.kind,
                    meta.modal_scope,
                    meta.title_str()
                );
            }
            MetaResultV2::Unmapped(host_id) => {
                self.local_to_host.remove_all_by_host(host_id);
                self.ctrl.unmap_window(host_id);
                kprintln!(
                    "[win-agent] unmapped local={} host={}",
                    meta.local_win_id,
                    host_id.0
                );
            }
            MetaResultV2::Updated(_)
            | MetaResultV2::StartMove(_)
            | MetaResultV2::StartResize { .. }
            | MetaResultV2::AckedConfigure { .. }
            | MetaResultV2::Minimize(_)
            | MetaResultV2::SetMaximized { .. }
            | MetaResultV2::SetFullscreen { .. }
            | MetaResultV2::Rejected => {}
        }
    }

    pub(super) fn handle_win_frame(&mut self, pkt: WinFramePacket<'_>, binding: Option<Binding>) {
        if self.ctrl.previews_masked() {
            return;
        }
        let Some(b) = binding else {
            return;
        };
        let WinFramePacket {
            local_win_id,
            host_token,
            commit_seq,
            width,
            height,
            encoding,
            request,
            data,
        } = pkt;
        if decode_frame_to_rgba8_into(width, height, encoding, data, &mut self.frame_scratch)
            .is_none()
        {
            return;
        }
        let request = if (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0 {
            request
        } else {
            0
        };
        let desc = PresentV2 {
            version: WM_V2_VERSION,
            local_win_id,
            host_token,
            commit_seq,
            pixels_gva: 1,
            pixel_format: PixelFormatV2::Xrgb8888 as u32,
            stride_bytes: width.saturating_mul(4),
            raster_w: width,
            raster_h: height,
            logical_buffer_w: width,
            logical_buffer_h: height,
            geom_x: 0,
            geom_y: 0,
            geom_w: width,
            geom_h: height,
            opaque_flags: PRESENT_FLAG_OPAQUE,
            request,
        };
        if live_window::present_v2(b, &desc, &mut self.frame_scratch) == 0 {
            self.frames_decoded = self.frames_decoded.saturating_add(1);
            let at = *self
                .first_picture_ns
                .get_or_insert_with(crate::cpu::now_nanos);
            if self.start.mark(Step::Picture, || at) {
                for line in self.start.lines() {
                    kprintln!("[start] {line}");
                }
            }
        }
    }
}
