use alloc::string::String;

use cranvr_proto::wire::Codec;

use crate::{cpu, fb};

use super::super::media::{
    ActiveMp4Recording, RecordingTarget, cut_desktop_polygon, encode_desktop_screenshot_png,
};
use super::notify::Then;
use super::queue::save_capture;

/// Takes a picture of the desktop and gives it to the disk in the background. See [`save_capture`].
pub fn capture_desktop_screenshot(prefix: &str, then: Then) -> Result<String, String> {
    let (w, h, stride, fmt, pixels) = fb::snapshot_shadow_bytes()
        .ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let png = encode_desktop_screenshot_png(w, h, stride, fmt, &pixels)?;
    save_capture(prefix, "png", "image/png", "screenshot", png, then)
}

/// Cuts a polygon region from the live desktop framebuffer into a transparent PNG and saves it
/// under `Pictures/Screenshots` in the background.
pub fn capture_desktop_cutout(polygon_uv: &[[f32; 2]], then: Then) -> Result<String, String> {
    let (w, h, stride, fmt, pixels) = fb::snapshot_shadow_bytes()
        .ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let out = cut_desktop_polygon(w, h, stride, fmt, &pixels, polygon_uv)?;
    save_capture("cranvr-cutout", "png", "image/png", "cutout", out.png, then)
}

/// Muxes a deterministic minimal H.264 + 48 kHz stereo PCM clip through [`ActiveMp4Recording`]
/// and persists the resulting MP4 under `Videos/Recordings` in the background.
pub fn capture_sample_mp4_recording(then: Then) -> Result<String, String> {
    const H264_PARAMS: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x1F, 0xAC, 0xD9, 0x40, 0x50, 0x05, 0xBB, 0x01,
        0x10, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00, 0x03, 0x03, 0xC0, 0xF1, 0x83, 0x19, 0x60,
        0x00, 0x00, 0x00, 0x01, 0x68, 0xEE, 0x3C, 0xB0,
    ];
    const H264_IDR: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x10, 0xFF, 0xFE, 0xF6, 0xF0, 0xA5, 0x5A,
        0x80,
    ];
    let mut rec = ActiveMp4Recording::start(
        RecordingTarget::Stream(1),
        "cranvr-recording",
        320,
        180,
        60,
        Codec::H264,
    )?;
    let now = cpu::now_nanos();
    rec.push_video(now, true, H264_PARAMS, H264_IDR);
    rec.push_video(now.saturating_add(16_666_667), false, H264_PARAMS, H264_IDR);
    let silence = [0u8; 4 * 480];
    rec.push_audio(&silence);
    let _ = rec.finish_and_store(then)?;
    Ok(String::from("cranvr-recording"))
}
