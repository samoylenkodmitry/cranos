use alloc::string::String;
use alloc::vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_vr_unsupported_eye_size_into;
use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{VrStreamParamsView, VrTimingView};
use cranos_runtime::vr_presentation::StreamPreferences;
use cranvr_proto::message::{
    AudioFormat, ClientCaps, HostWishes, RejectReason, StreamParams, negotiate,
};
use cranvr_proto::wire::Codec;

use super::super::state::ActiveSession;

fn bus_codec_to_wire(c: BusCodec) -> Codec {
    match c {
        BusCodec::Hevc => Codec::Hevc,
        BusCodec::H264 => Codec::H264,
    }
}

fn wire_codec_name(c: Codec) -> &'static str {
    match c {
        Codec::Hevc => "hevc",
        Codec::H264 => "h264",
        _ => "hevc",
    }
}

pub(in crate::vr_host) fn negotiate_stream(
    prefs: StreamPreferences,
    caps: &ClientCaps,
    is_cable: bool,
) -> Result<StreamParams, RejectReason> {
    let target_eye_width = prefs.target_eye_width(caps.eye_size);
    let [c0, c1] = prefs.codec_priority();
    let wishes = HostWishes {
        eye_width: target_eye_width,
        eye_width_unfoveated: target_eye_width,
        refresh_hz: prefs.refresh_hz as f32,
        bitrate_bps: prefs.effective_bitrate_bps(is_cable),
        codecs: vec![bus_codec_to_wire(c0), bus_codec_to_wire(c1)],
        foveation: None,
        full_range: true,
        slices: 1,
    };
    let mut stream = negotiate(&wishes, caps)?;
    if !cranos_runtime::vr_bus::is_valid_nvenc_eye_size(stream.eye_size) {
        let mut msg = String::with_capacity(80);
        append_vr_unsupported_eye_size_into(&mut msg, stream.eye_size[0], stream.eye_size[1]);
        return Err(RejectReason::Other(msg));
    }
    // `cranos-gpu-service` NVENC encodes upright BGRA eye surfaces; never claim flipped Y.
    stream.flip_y = false;
    stream.audio = Some(AudioFormat::HOST_CAPTURE);
    Ok(stream)
}

pub(in crate::vr_host) fn stream_params_view(p: &StreamParams) -> VrStreamParamsView<'static> {
    VrStreamParamsView {
        eye_size: p.eye_size,
        refresh_hz: p.refresh_hz,
        bitrate_mbps: p.bitrate_bps / 1_000_000,
        codec: wire_codec_name(p.codec),
        flip_y: p.flip_y,
    }
}

pub(in crate::vr_host) fn timing_view(s: &ActiveSession) -> VrTimingView {
    VrTimingView {
        samples: s.timing.samples(),
        horizon_ms: s.game_horizon.median_seconds().map(|h| h * 1000.0),
        decode_ms_mean: s.timing.mean_decode_ms(),
        pose_to_decode_ms_mean: s.timing.mean_pose_to_decode_ms(),
        pose_to_display_ms_mean: s.timing.mean_pose_to_display_ms(),
        pose_to_display_ms_min: s.timing.min_pose_to_display_ms(),
        pose_to_display_ms_max: s.timing.max_pose_to_display_ms(),
    }
}
