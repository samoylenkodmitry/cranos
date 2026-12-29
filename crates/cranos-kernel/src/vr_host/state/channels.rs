use alloc::string::String;

use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranvr_proto::message::DesktopWish;
use cranvr_proto::wire::Codec;

use crate::vr_captures::ParameterSets;

pub(in crate::vr_host) const MAX_LIFTED_SLOTS: usize = 3; // Channels 1, 2, 3 (ch 3 yields to crop recorder when active)
pub(in crate::vr_host) const CROP_RECORDER_CHANNEL: usize = 3;
pub(in crate::vr_host) const CROP_RECORDER_STREAM: u8 = 255;
pub(in crate::vr_host) const LEASE_RETRY_BACKOFF_NS: u64 = 3_000_000_000;
pub(in crate::vr_host) const DESKTOP_BITRATE_BPS: u64 = 30_000_000;
pub(in crate::vr_host) const WINDOW_BITRATE_BPS: u64 = 16_000_000;
pub(in crate::vr_host) const CROP_BITRATE_BPS: u64 = 20_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vr_host) struct ChannelConfig {
    pub(in crate::vr_host) stream: u8,
    pub(in crate::vr_host) window_id: Option<u32>,
    pub(in crate::vr_host) crop_px: Option<[u32; 4]>,
    pub(in crate::vr_host) width: u32,
    pub(in crate::vr_host) height: u32,
    pub(in crate::vr_host) points: [u32; 2],
    pub(in crate::vr_host) fps: u32,
    pub(in crate::vr_host) bitrate_bps: u32,
    pub(in crate::vr_host) codec: Codec,
    pub(in crate::vr_host) pixel_format: DesktopPixelFormat,
}

impl ChannelConfig {
    pub(in crate::vr_host) fn is_crop_recorder(self) -> bool {
        self.stream == CROP_RECORDER_STREAM
    }

    pub(in crate::vr_host) fn nvenc_codec_u32(self) -> u32 {
        match self.codec {
            Codec::Hevc => 0,
            _ => 1,
        }
    }

    pub(in crate::vr_host) fn nvenc_format_u32(self) -> u32 {
        match self.pixel_format {
            DesktopPixelFormat::Bgrx8 => 0,
            DesktopPixelFormat::Rgbx8 => 1,
        }
    }
}

pub(in crate::vr_host) enum ChannelPhase {
    Idle,
    InitPending {
        cfg: ChannelConfig,
    },
    AllocSlot {
        cfg: ChannelConfig,
        next_slot: u32,
        pitches: [u32; 2],
    },
    Ready {
        cfg: ChannelConfig,
        in_flight: [bool; 2],
        next_slot: u32,
        frame_index: u32,
        last_content_seq: u64,
        last_submit_ns: u64,
        force_idr: bool,
        params: ParameterSets,
        sent_params: bool,
    },
    Closing {
        has_slot: [bool; 2],
        in_flight: [bool; 2],
        freeing: [bool; 2],
        shutdown_sent: bool,
    },
}

impl ChannelPhase {
    pub(in crate::vr_host) fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    pub(in crate::vr_host) fn is_closing(&self) -> bool {
        matches!(self, Self::Closing { .. })
    }

    pub(in crate::vr_host) fn config(&self) -> Option<ChannelConfig> {
        match self {
            Self::InitPending { cfg } | Self::AllocSlot { cfg, .. } | Self::Ready { cfg, .. } => {
                Some(*cfg)
            }
            Self::Idle | Self::Closing { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(in crate::vr_host) struct LiftedEntry {
    pub(in crate::vr_host) slot: usize, // 0..MAX_LIFTED_SLOTS -> channel = 1 + slot, stream = WINDOW_STREAM + slot
    pub(in crate::vr_host) window_id: u32,
    pub(in crate::vr_host) layout_gen: u64,
    pub(in crate::vr_host) is_host_window: bool,
    pub(in crate::vr_host) isolated_surface: bool,
    pub(in crate::vr_host) title: String,
    pub(in crate::vr_host) bounds_uv: [f32; 4],
    pub(in crate::vr_host) size_px: [u32; 2],
    pub(in crate::vr_host) points: [u32; 2],
    pub(in crate::vr_host) wish: Option<DesktopWish>,
}
