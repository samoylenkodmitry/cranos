use alloc::string::String;
use alloc::vec::Vec;
use std::io::Cursor;

use cranos_runtime::capture_storage::MAX_SINGLE_CAPTURE_BYTES;
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::vr_host_hotpath::{AnnexBCodec, inspect_annex_b_bitstream};
use cranvr_host_core::{
    CutoutOutput, Mp4Summary, Mp4VideoCodec, Mp4Writer, PackedImage, PixelFormat, cut_from_packed,
};
use cranvr_proto::wire::Codec;

use super::persist::{Then, save_capture};

const fn to_core_pixel_format(fmt: DesktopPixelFormat) -> PixelFormat {
    match fmt {
        DesktopPixelFormat::Bgrx8 => PixelFormat::Bgrx8,
        DesktopPixelFormat::Rgbx8 => PixelFormat::Rgbx8,
    }
}

/// Cuts an arbitrary closed polygon (`polygon_uv`) from a packed desktop snapshot into a
/// transparent lossless RGBA8 PNG.
pub fn cut_desktop_polygon(
    width: u32,
    height: u32,
    stride: usize,
    fmt: DesktopPixelFormat,
    pixels: &[u8],
    polygon_uv: &[[f32; 2]],
) -> Result<CutoutOutput, String> {
    cut_from_packed(
        PackedImage {
            width,
            height,
            stride,
            format: to_core_pixel_format(fmt),
            pixels,
        },
        polygon_uv,
    )
}

/// Encodes a full-frame opaque lossless PNG screenshot from a packed desktop snapshot.
pub fn encode_desktop_screenshot_png(
    width: u32,
    height: u32,
    stride: usize,
    fmt: DesktopPixelFormat,
    pixels: &[u8],
) -> Result<Vec<u8>, String> {
    const FULL_RECT: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    cut_desktop_polygon(width, height, stride, fmt, pixels, &FULL_RECT).map(|out| out.png)
}

#[derive(Clone, Debug, Default)]
pub struct ParameterSets {
    bytes: Vec<u8>,
}

impl ParameterSets {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnexBInfo {
    pub keyframe: bool,
    pub params_changed: bool,
}

/// Extracts Annex-B parameter sets (VPS/SPS/PPS for HEVC; SPS/PPS for H.264) and detects IDR/CRA
/// keyframes without allocating on steady P-frames.
pub fn inspect_annex_b(
    codec: Codec,
    bitstream: &[u8],
    params: &mut ParameterSets,
    scratch: &mut Vec<u8>,
) -> AnnexBInfo {
    let mapped = match codec {
        Codec::Hevc => AnnexBCodec::Hevc,
        Codec::H264 => AnnexBCodec::H264,
        _ => {
            scratch.clear();
            return AnnexBInfo {
                keyframe: false,
                params_changed: false,
            };
        }
    };
    let scan = inspect_annex_b_bitstream(mapped, bitstream, &mut params.bytes, scratch);
    AnnexBInfo {
        keyframe: scan.keyframe,
        params_changed: scan.params_changed,
    }
}

/// Target video source tapped by an active zero-reencode MP4 recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingTarget {
    /// Taps an existing encoded stream (`0` = VR eye stream, `1` = CranOS desktop stream).
    Stream(u8),
    /// Drives dedicated Host NVENC channel 3 encoding a cropped display rectangle `[x, y, w, h]`.
    CropChannel { stream: u8, crop_px: [u32; 4] },
}

/// Active zero-reencode HEVC/H.264 + 48 kHz stereo PCM MP4 recorder backed by `Cursor<Vec<u8>>`.
pub struct ActiveMp4Recording {
    pub target: RecordingTarget,
    prefix: &'static str,
    writer: Mp4Writer<Cursor<Vec<u8>>>,
    started_ns: Option<u64>,
    got_keyframe: bool,
    approx_bytes: usize,
    full: bool,
}

impl ActiveMp4Recording {
    pub fn start(
        target: RecordingTarget,
        prefix: &'static str,
        width: u32,
        height: u32,
        fps: u32,
        codec: Codec,
    ) -> Result<Self, String> {
        let mp4_codec = match codec {
            Codec::Hevc => Mp4VideoCodec::Hevc,
            Codec::H264 => Mp4VideoCodec::H264,
            _ => return Err(String::from("MP4 recording requires HEVC or H.264.")),
        };
        let buf = Vec::with_capacity(2 * 1024 * 1024);
        let writer = Mp4Writer::new(Cursor::new(buf), width, height, fps.max(1), mp4_codec)?;
        Ok(Self {
            target,
            prefix,
            writer,
            started_ns: None,
            got_keyframe: false,
            approx_bytes: 0,
            full: false,
        })
    }

    pub fn is_full(&self) -> bool {
        self.full
    }

    pub fn elapsed_secs(&self, now_ns: u64) -> u64 {
        self.started_ns
            .map_or(0, |s| now_ns.saturating_sub(s) / 1_000_000_000)
    }

    pub fn push_video(
        &mut self,
        now_ns: u64,
        is_keyframe: bool,
        param_sets: &[u8],
        annex_b: &[u8],
    ) {
        if self.full {
            return;
        }
        if !self.got_keyframe {
            if !is_keyframe {
                return;
            }
            self.got_keyframe = true;
            self.started_ns = Some(now_ns);
            if !param_sets.is_empty() {
                let _ = self.writer.push_video_annex_b(0, param_sets);
            }
        }
        if self.approx_bytes.saturating_add(annex_b.len()) + 512 * 1024 > MAX_SINGLE_CAPTURE_BYTES {
            self.full = true;
            return;
        }
        let pts_ns = now_ns.saturating_sub(self.started_ns.unwrap_or(now_ns));
        if self.writer.push_video_annex_b(pts_ns, annex_b).is_ok() {
            self.approx_bytes = self.approx_bytes.saturating_add(annex_b.len());
        }
    }

    pub fn push_audio(&mut self, pcm_s16le_48k_stereo: &[u8]) {
        if self.full || !self.got_keyframe {
            return;
        }
        if self.approx_bytes.saturating_add(pcm_s16le_48k_stereo.len()) + 512 * 1024
            > MAX_SINGLE_CAPTURE_BYTES
        {
            self.full = true;
            return;
        }
        if self.writer.push_audio_s16le(pcm_s16le_48k_stereo).is_ok() {
            self.approx_bytes = self.approx_bytes.saturating_add(pcm_s16le_48k_stereo.len());
        }
    }

    /// Finalizes `moov` and gives the MP4 to the disk in the background. See [`save_capture`].
    pub fn finish_and_store(self, then: Then) -> Result<Mp4Summary, String> {
        let prefix = self.prefix;
        let (summary, cursor) = self.writer.finish()?;
        let bytes = cursor.into_inner();
        save_capture(prefix, "mp4", "video/mp4", "video", bytes, then)?;
        Ok(summary)
    }
}
