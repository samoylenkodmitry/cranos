//! Pure-safe VR eye-view and desktop hardware media capture pipeline (`#![forbid(unsafe_code)]`).
//!
//! Binds VR-initiated screenshots and NVENC recordings explicitly to the composited HMD eye
//! view (`VrEyeView`) without silent fallback to the 2D desktop framebuffer, uses direct
//! host-owned storage writes without external permission prompts, enforces fail-closed
//! redaction gates over protected/lock-screen surfaces, finalizes recordings safely on low disk
//! headroom, and maintains a CRC32-verified capture gallery ledger (`CRNCAP01`).

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::time_zone::DateTime;

/// Maximum pixel width supported by screenshot and NVENC capture targets.
pub const MAX_CAPTURE_WIDTH: u32 = 8192;
/// Maximum pixel height supported by screenshot and NVENC capture targets.
pub const MAX_CAPTURE_HEIGHT: u32 = 4320;
/// Minimum width and height required by hardware YUV420 NVENC video encoders.
pub const MIN_VIDEO_DIM: u32 = 64;
/// Minimum supported video recording framerate (frames per second).
pub const MIN_VIDEO_FPS: u32 = 1;
/// Maximum supported video recording framerate (frames per second).
pub const MAX_VIDEO_FPS: u32 = 240;
/// Minimum supported NVENC recording target bitrate (kbps).
pub const MIN_BITRATE_KBPS: u32 = 100;
/// Maximum supported NVENC recording target bitrate (kbps).
pub const MAX_BITRATE_KBPS: u32 = 200_000;
/// Maximum size of a single captured media artifact buffered or accounted in one session (1 GiB).
pub const MAX_ARTIFACT_BYTES: u64 = 1024 * 1024 * 1024;
/// Hard ceiling for retained capture receipts in the gallery ledger ring.
pub const MAX_LEDGER_ENTRIES: usize = 256;
/// Minimum disk headroom reserved for finalizing a clean MP4 `moov`/trailer atom (1 MiB).
pub const MP4_TRAILER_RESERVE_BYTES: u64 = 1024 * 1024;
/// Minimum MP4 container header reserve checked at recording startup (4 KiB).
pub const MIN_MP4_HEADER_BYTES: u64 = 4096;
/// Default headroom preserved below writable host volume exhaustion (8 MiB).
pub const DEFAULT_MIN_FREE_RESERVE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum byte length allowed for capture root or canonical receipt paths.
pub const MAX_CAPTURE_PATH_BYTES: usize = 256;

const LEDGER_MAGIC: &str = "CRNCAP01";
const MP4_TRAILER_BYTES: &[u8] = b"CRANOS_MP4_MOOV_FINAL_V1";

/// Typed failure emitted by [`CapturePipeline`] validation, redaction gates, and codecs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapturePipelineError {
    /// Capture policy root path, mode, reserve, or ledger bound failed validation.
    InvalidSavePolicy(&'static str),
    /// Requested dimensions, crop bounds, framerate, or bitrate are invalid.
    InvalidCaptureGeometry(&'static str),
    /// VR eye-view capture was requested while no composited HMD eye buffer is active.
    VrEyeViewUnavailable,
    /// Requested desktop display ID was not present in the active topology snapshot.
    UnknownDisplay(u32),
    /// Requested individual window surface ID was not present in visible surfaces.
    UnknownSurface(u64),
    /// Protected or lock-screen surface pixels were visible without redaction applied.
    UnredactedProtectedFrame {
        /// Number of overlapping protected/lock-screen rectangles requiring redaction.
        required_regions: usize,
    },
    /// Supplied pixel buffer length did not match `width * height * 4` RGBA bytes.
    InvalidPixelBuffer,
    /// Submitted screenshot or media chunk payload was empty or exceeded artifact limits.
    InvalidPayload(&'static str),
    /// Capture timestamp could not be formatted as a valid UTC calendar date/time.
    InvalidTimestamp,
    /// Remaining disk space fell below required reserve before creating or writing an artifact.
    InsufficientDiskSpace {
        /// Free bytes reported on target host volume.
        available: u64,
        /// Required free bytes including configured reserve and write size.
        required: u64,
    },
    /// Another video recording session is already active or finalizing.
    RecordingAlreadyActive,
    /// Expected an active recording matching `session_id`.
    NoMatchingRecording,
    /// Audio chunk specified a track index disabled by the session's [`AudioCaptureMix`].
    InvalidAudioTrack {
        /// Track index attached to the submitted audio chunk.
        track: u8,
        /// Active audio track count configured for the recording.
        max_tracks: u8,
    },
    /// Frame timestamp regressed behind the previous frame in the same session.
    NonMonotonicTimestamp,
    /// Persisted `CRNCAP01` ledger failed header, CRC32 checksum, or field validation.
    CorruptLedger(&'static str),
}

impl CapturePipelineError {
    /// Appends the human-readable error message into `out` without clearing existing content or
    /// invoking `core::fmt`.
    pub fn append_display_into(&self, out: &mut String) {
        match self {
            Self::InvalidSavePolicy(reason) => {
                out.push_str("invalid save policy: ");
                out.push_str(reason);
            }
            Self::InvalidCaptureGeometry(reason) => {
                out.push_str("invalid capture geometry: ");
                out.push_str(reason);
            }
            Self::VrEyeViewUnavailable => {
                out.push_str("VR eye-view framebuffer unavailable (desktop fallback blocked)");
            }
            Self::UnknownDisplay(id) => {
                out.push_str("unknown desktop display ");
                push_u64(out, u64::from(*id));
            }
            Self::UnknownSurface(id) => {
                out.push_str("unknown capture surface ");
                push_u64(out, *id);
            }
            Self::UnredactedProtectedFrame { required_regions } => {
                out.push_str("unredacted protected frame (");
                push_u64(out, *required_regions as u64);
                out.push_str(" region(s) exposed)");
            }
            Self::InvalidPixelBuffer => out.push_str("pixel buffer length mismatch"),
            Self::InvalidPayload(reason) => {
                out.push_str("invalid capture payload: ");
                out.push_str(reason);
            }
            Self::InvalidTimestamp => out.push_str("invalid capture UTC timestamp"),
            Self::InsufficientDiskSpace {
                available,
                required,
            } => {
                out.push_str("insufficient disk space: ");
                push_u64(out, *available);
                out.push_str(" available < ");
                push_u64(out, *required);
                out.push_str(" required");
            }
            Self::RecordingAlreadyActive => out.push_str("video recording session already active"),
            Self::NoMatchingRecording => out.push_str("no matching active video recording session"),
            Self::InvalidAudioTrack { track, max_tracks } => {
                out.push_str("audio track ");
                push_u64(out, u64::from(*track));
                out.push_str(" exceeds configured mix count ");
                push_u64(out, u64::from(*max_tracks));
            }
            Self::NonMonotonicTimestamp => out.push_str("frame timestamp regressed"),
            Self::CorruptLedger(reason) => {
                out.push_str("corrupt capture ledger: ");
                out.push_str(reason);
            }
        }
    }

    /// Writes the human-readable error message into reusable buffer `out` (clearing `out` first).
    pub fn write_display_into(&self, out: &mut String) {
        out.clear();
        self.append_display_into(out);
    }
}

impl fmt::Display for CapturePipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSavePolicy(reason) => write!(f, "invalid save policy: {reason}"),
            Self::InvalidCaptureGeometry(reason) => write!(f, "invalid capture geometry: {reason}"),
            Self::VrEyeViewUnavailable => {
                write!(
                    f,
                    "VR eye-view framebuffer unavailable (desktop fallback blocked)"
                )
            }
            Self::UnknownDisplay(id) => write!(f, "unknown desktop display {id}"),
            Self::UnknownSurface(id) => write!(f, "unknown capture surface {id}"),
            Self::UnredactedProtectedFrame { required_regions } => {
                write!(
                    f,
                    "unredacted protected frame ({required_regions} region(s) exposed)"
                )
            }
            Self::InvalidPixelBuffer => write!(f, "pixel buffer length mismatch"),
            Self::InvalidPayload(reason) => write!(f, "invalid capture payload: {reason}"),
            Self::InvalidTimestamp => write!(f, "invalid capture UTC timestamp"),
            Self::InsufficientDiskSpace {
                available,
                required,
            } => {
                write!(
                    f,
                    "insufficient disk space: {available} available < {required} required"
                )
            }
            Self::RecordingAlreadyActive => write!(f, "video recording session already active"),
            Self::NoMatchingRecording => write!(f, "no matching active video recording session"),
            Self::InvalidAudioTrack { track, max_tracks } => {
                write!(
                    f,
                    "audio track {track} exceeds configured mix count {max_tracks}"
                )
            }
            Self::NonMonotonicTimestamp => write!(f, "frame timestamp regressed"),
            Self::CorruptLedger(reason) => write!(f, "corrupt capture ledger: {reason}"),
        }
    }
}

impl core::error::Error for CapturePipelineError {}

/// Composited HMD eye perspective selected for [`CaptureSource::VrEyeView`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VrEyeMode {
    /// Left eye composited texture.
    LeftEye,
    /// Right eye composited texture.
    RightEye,
    /// Side-by-side stereo pair (`width = 2 * eye_width`).
    SideBySideStereo,
    /// Centered widescreen crop inside the dominant eye texture.
    CenterCrop,
}

impl VrEyeMode {
    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LeftEye => "left_eye",
            Self::RightEye => "right_eye",
            Self::SideBySideStereo => "sbs_stereo",
            Self::CenterCrop => "center_crop",
        }
    }

    /// Parses a canonical [`VrEyeMode`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "left_eye" => Some(Self::LeftEye),
            "right_eye" => Some(Self::RightEye),
            "sbs_stereo" => Some(Self::SideBySideStereo),
            "center_crop" => Some(Self::CenterCrop),
            _ => None,
        }
    }
}

/// Rectangular region within a capture frame or display coordinate space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CaptureRect {
    /// Left pixel coordinate.
    pub x: u32,
    /// Top pixel coordinate.
    pub y: u32,
    /// Rectangle width in pixels (must be non-zero).
    pub width: u32,
    /// Rectangle height in pixels (must be non-zero).
    pub height: u32,
}

impl CaptureRect {
    /// Validates that `self` has non-zero bounds and lies completely within `(frame_w, frame_h)`.
    pub fn checked_within(self, frame_w: u32, frame_h: u32) -> Result<Self, CapturePipelineError> {
        if self.width == 0 || self.height == 0 {
            return Err(CapturePipelineError::InvalidCaptureGeometry(
                "capture rectangle must have non-zero width and height",
            ));
        }
        if frame_w == 0
            || frame_h == 0
            || frame_w > MAX_CAPTURE_WIDTH
            || frame_h > MAX_CAPTURE_HEIGHT
        {
            return Err(CapturePipelineError::InvalidCaptureGeometry(
                "target frame dimensions out of bounds",
            ));
        }
        let Some(right) = self.x.checked_add(self.width) else {
            return Err(CapturePipelineError::InvalidCaptureGeometry(
                "crop x+width overflow",
            ));
        };
        let Some(bottom) = self.y.checked_add(self.height) else {
            return Err(CapturePipelineError::InvalidCaptureGeometry(
                "crop y+height overflow",
            ));
        };
        if right > frame_w || bottom > frame_h {
            return Err(CapturePipelineError::InvalidCaptureGeometry(
                "crop rectangle exceeds target bounds",
            ));
        }
        Ok(self)
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self
            .x
            .checked_add(self.width)?
            .min(other.x.checked_add(other.width)?);
        let y1 = self
            .y
            .checked_add(self.height)?
            .min(other.y.checked_add(other.height)?);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Self {
            x: x0 - self.x,
            y: y0 - self.y,
            width: x1 - x0,
            height: y1 - y0,
        })
    }
}

/// Logical source targeted by a CranOS screenshot or NVENC recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaptureSource {
    /// Composited VR headset eye view (strictly rejects desktop fallback when absent).
    VrEyeView {
        /// Selected headset eye or stereo layout.
        eye: VrEyeMode,
        /// Whether floating spatial panels in VR space are included in the composite.
        include_spatial_panels: bool,
    },
    /// Full physical desktop display or Cranshot cropped region.
    DesktopDisplay {
        /// Physical display output identifier.
        display_id: u32,
        /// Optional sub-rectangle crop on `display_id`.
        crop: Option<CaptureRect>,
    },
    /// Isolated capture of a single logical window or container surface.
    SingleSurface {
        /// Target surface identifier.
        surface_id: u64,
    },
}

impl CaptureSource {
    /// Appends the compact canonical summary tag (`vr_eye:...`, `display:...`, `surface:...`) into
    /// caller-owned `out` without clearing existing content or allocating when `out` has capacity.
    pub fn append_summary_into(&self, out: &mut String) {
        match self {
            Self::VrEyeView { eye, .. } => {
                out.push_str("vr_eye:");
                out.push_str(eye.as_str());
            }
            Self::DesktopDisplay { display_id, crop } => {
                out.push_str("display:");
                push_u64(out, u64::from(*display_id));
                if crop.is_some() {
                    out.push_str(":crop");
                }
            }
            Self::SingleSurface { surface_id } => {
                out.push_str("surface:");
                push_u64(out, *surface_id);
            }
        }
    }

    /// Writes the compact canonical summary tag (`vr_eye:...`, `display:...`, `surface:...`) into
    /// caller-owned `out` without allocating a new `String`.
    pub fn write_summary_into(&self, out: &mut String) {
        out.clear();
        self.append_summary_into(out);
    }

    /// Formats a compact canonical summary tag (`vr_eye:...`, `display:...`, `surface:...`).
    pub fn summary(&self) -> String {
        let mut out = String::with_capacity(32);
        self.write_summary_into(&mut out);
        out
    }

    fn filename_prefix(self) -> &'static str {
        match self {
            Self::VrEyeView { .. } => "cranos-vr",
            Self::DesktopDisplay { .. } => "cranos-desktop",
            Self::SingleSurface { .. } => "cranos-surface",
        }
    }
}

/// Storage persistence mechanism used by CranOS capture destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaptureSaveMode {
    /// Writes directly to host-owned CranOS storage without external Quest/Android prompts.
    DirectHostWrite,
}

impl CaptureSaveMode {
    /// Returns `"direct_host_write"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectHostWrite => "direct_host_write",
        }
    }

    /// Always returns `false`: CranOS host writes never show external headset permission dialogs.
    pub const fn requires_external_permission(self) -> bool {
        false
    }
}

/// Encoded file format stored in the CranOS capture directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaptureArtifactKind {
    /// Lossless PNG screenshot or Cranshot cutout.
    ScreenshotPng,
    /// Hardware NVENC H.264 MP4 recording.
    VideoH264Mp4,
    /// Hardware NVENC HEVC (H.265) MP4 recording.
    VideoHevcMp4,
}

impl CaptureArtifactKind {
    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScreenshotPng => "screenshot_png",
            Self::VideoH264Mp4 => "video_h264_mp4",
            Self::VideoHevcMp4 => "video_hevc_mp4",
        }
    }

    /// Parses a canonical [`CaptureArtifactKind`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "screenshot_png" => Some(Self::ScreenshotPng),
            "video_h264_mp4" => Some(Self::VideoH264Mp4),
            "video_hevc_mp4" => Some(Self::VideoHevcMp4),
            _ => None,
        }
    }

    /// Returns the lowercase file extension without leading dot.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::ScreenshotPng => "png",
            Self::VideoH264Mp4 | Self::VideoHevcMp4 => "mp4",
        }
    }

    /// Returns the capture subdirectory under the configured root (`screenshots` or `recordings`).
    pub const fn subdir(self) -> &'static str {
        match self {
            Self::ScreenshotPng => "screenshots",
            Self::VideoH264Mp4 | Self::VideoHevcMp4 => "recordings",
        }
    }
}

/// Audio track routing policy matching macOS CranVR and desktop recording modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioCaptureMix {
    /// Video only, zero audio tracks.
    Silent,
    /// Single mixed system + VR game audio track.
    SystemAndVrGame,
    /// Single microphone capture track.
    MicrophoneOnly,
    /// Dual audio tracks: system/VR mix on track 0 plus microphone on track 1.
    SystemAndMicrophone,
}

impl AudioCaptureMix {
    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::SystemAndVrGame => "system_and_vr",
            Self::MicrophoneOnly => "mic_only",
            Self::SystemAndMicrophone => "system_and_mic",
        }
    }

    /// Parses a canonical [`AudioCaptureMix`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "silent" => Some(Self::Silent),
            "system_and_vr" => Some(Self::SystemAndVrGame),
            "mic_only" => Some(Self::MicrophoneOnly),
            "system_and_mic" => Some(Self::SystemAndMicrophone),
            _ => None,
        }
    }

    /// Number of discrete encoded audio tracks muxed into the MP4 container (`0`, `1`, or `2`).
    pub const fn track_count(self) -> u8 {
        match self {
            Self::Silent => 0,
            Self::SystemAndVrGame | Self::MicrophoneOnly => 1,
            Self::SystemAndMicrophone => 2,
        }
    }
}

/// Hardware NVENC video codec selected for MP4 recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// H.264 / AVC Annex-B + MP4.
    H264,
    /// H.265 / HEVC Annex-B + MP4.
    Hevc,
}

impl VideoCodec {
    /// Maps this video codec to its persisted [`CaptureArtifactKind`].
    pub const fn artifact_kind(self) -> CaptureArtifactKind {
        match self {
            Self::H264 => CaptureArtifactKind::VideoH264Mp4,
            Self::Hevc => CaptureArtifactKind::VideoHevcMp4,
        }
    }
}

/// Host save configuration enforcing direct canonical host writes and disk safety reserves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureSavePolicy {
    /// Canonical host base directory (for example `"/data0/Captures"`).
    pub capture_root: String,
    /// Direct write policy (`DirectHostWrite` only; zero Quest permission dialogs).
    pub save_mode: CaptureSaveMode,
    /// Minimum free bytes preserved on target volume before auto-finalizing recordings.
    pub min_free_reserve_bytes: u64,
    /// Bounded number of gallery receipts kept in the ledger (`1..=MAX_LEDGER_ENTRIES`).
    pub max_ledger_entries: usize,
}

impl CaptureSavePolicy {
    /// Constructs a validated policy with default headroom (`8 MiB`) and ledger cap (`128`).
    pub fn with_root(capture_root: &str) -> Result<Self, CapturePipelineError> {
        let policy = Self {
            capture_root: String::from(capture_root),
            save_mode: CaptureSaveMode::DirectHostWrite,
            min_free_reserve_bytes: DEFAULT_MIN_FREE_RESERVE_BYTES,
            max_ledger_entries: 128,
        };
        policy.normalized()
    }

    fn normalized(&self) -> Result<Self, CapturePipelineError> {
        let canon = canonicalize_strict_capture_path(&self.capture_root)?;
        if canon == "/" {
            return Err(CapturePipelineError::InvalidSavePolicy(
                "capture_root cannot be '/'",
            ));
        }
        if self.max_ledger_entries == 0 || self.max_ledger_entries > MAX_LEDGER_ENTRIES {
            return Err(CapturePipelineError::InvalidSavePolicy(
                "max_ledger_entries out of 1..=MAX_LEDGER_ENTRIES range",
            ));
        }
        Ok(Self {
            capture_root: canon,
            save_mode: self.save_mode,
            min_free_reserve_bytes: self.min_free_reserve_bytes,
            max_ledger_entries: self.max_ledger_entries,
        })
    }
}

/// Visible composited surface metadata evaluated by the protected-content redaction gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleSurfaceDescriptor {
    /// Logical surface identifier.
    pub surface_id: u64,
    /// Bounding rectangle inside the target display, VR eye view, or isolated surface space.
    pub bounds: CaptureRect,
    /// Whether the surface carries DRM or protected media content.
    pub protected_content: bool,
    /// Whether the surface belongs to the active system lock screen or password prompt.
    pub lock_screen_active: bool,
    /// Whether the surface is visible in the composited VR headset eye view.
    pub on_vr_eye: bool,
    /// Desktop display identifier showing this surface, if any.
    pub display_id: Option<u32>,
}

/// Reason why a visible region was masked out of capture pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RedactionReason {
    /// Protected/DRM media window.
    ProtectedContent,
    /// Active lock screen or authentication overlay.
    LockScreenActive,
}

/// Clip-adjusted rectangle redacted from a captured screenshot or encoded video frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedactionMask {
    /// Source surface ID whose pixels were redacted.
    pub surface_id: u64,
    /// Rectangle in captured output pixel coordinates.
    pub rect: CaptureRect,
    /// Protection reason that triggered redaction.
    pub reason: RedactionReason,
}

/// Live framebuffer and visible surface snapshot bound at capture time.
#[derive(Clone, Copy, Debug)]
pub struct CaptureEnvironment<'a> {
    /// Per-eye `(width, height)` when the VR headset compositor eye view is live; `None` otherwise.
    pub vr_eye_dims: Option<(u32, u32)>,
    /// Active physical desktop outputs `(display_id, width, height)`.
    pub desktop_displays: &'a [(u32, u32, u32)],
    /// Visible composited surfaces checked for bounds and protected-content redaction.
    pub surfaces: &'a [VisibleSurfaceDescriptor],
}

/// Reason a video recording session transitioned to [`PipelineState::Completed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// User or caller stopped the active recording normally.
    UserStopped,
    /// Free disk headroom dropped below [`CaptureSavePolicy::min_free_reserve_bytes`]; trailer flushed cleanly.
    LowDiskSpaceFinalized,
    /// Target capture source disappeared cleanly mid-session.
    SurfaceLostFinalized,
}

impl StopReason {
    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserStopped => "user_stopped",
            Self::LowDiskSpaceFinalized => "low_disk_space_finalized",
            Self::SurfaceLostFinalized => "surface_lost_finalized",
        }
    }

    /// Parses a canonical [`StopReason`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "user_stopped" => Some(Self::UserStopped),
            "low_disk_space_finalized" => Some(Self::LowDiskSpaceFinalized),
            "surface_lost_finalized" => Some(Self::SurfaceLostFinalized),
            _ => None,
        }
    }
}

/// Completed capture metadata recorded in the CRC32-verified capture gallery ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureReceipt {
    /// Monotonic non-zero receipt identifier.
    pub id: u64,
    /// Stored artifact format (`ScreenshotPng`, `VideoH264Mp4`, `VideoHevcMp4`).
    pub kind: CaptureArtifactKind,
    /// Compact source summary (`vr_eye:sbs_stereo`, `display:0`, etc.).
    pub source_summary: String,
    /// Canonical destination path under `<capture_root>/<subdir>/...`.
    pub canonical_path: String,
    /// Captured output width in pixels.
    pub width: u32,
    /// Captured output height in pixels.
    pub height: u32,
    /// Recording duration in milliseconds (`0` for still screenshots).
    pub duration_ms: u64,
    /// Total finalized artifact byte count.
    pub bytes: u64,
    /// Lowercase 64-character SHA-256 hex digest of the finalized artifact byte stream.
    pub sha256_hex: String,
    /// Count of protected/lock-screen regions masked during capture.
    pub redacted_regions: usize,
    /// Audio track mix for video recordings (`None` for still screenshots).
    pub audio_mix: Option<AudioCaptureMix>,
    /// Finalization stop reason for video recordings (`None` for still screenshots).
    pub stop_reason: Option<StopReason>,
}

/// Input parameters for a still PNG screenshot capture.
#[derive(Clone, Copy, Debug)]
pub struct ScreenshotRequest<'a> {
    /// Target capture source (VR eye view, desktop display, or single surface).
    pub source: CaptureSource,
    /// UTC Unix timestamp in seconds for deterministic filename formatting.
    pub unix_secs: u64,
    /// Monotonic timestamp in milliseconds.
    pub now_ms: u64,
    /// Available free bytes on the target host volume.
    pub free_bytes_remaining: u64,
    /// Finalized PNG payload bytes to hash and account.
    pub payload_bytes: &'a [u8],
    /// Must be `true` whenever protected/lock-screen regions overlap the captured source.
    pub redaction_applied: bool,
}

/// Result returned by [`CapturePipeline::capture_screenshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenshotOutcome {
    /// Persisted receipt appended to the gallery ledger.
    pub receipt: CaptureReceipt,
    /// Redaction masks triggered by protected/lock-screen surfaces within this capture.
    pub redaction_masks: Vec<RedactionMask>,
    /// Exact save policy mode (`DirectHostWrite`, zero external prompts).
    pub save_mode: CaptureSaveMode,
}

/// Input parameters for starting a hardware NVENC video recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordingStartConfig {
    /// Target capture source (`VrEyeView`, `DesktopDisplay`, or `SingleSurface`).
    pub source: CaptureSource,
    /// NVENC codec (`H264` or `Hevc`).
    pub codec: VideoCodec,
    /// Target frames per second (`1..=240`).
    pub fps: u32,
    /// Target NVENC average bitrate in kbps (`100..=200_000`).
    pub bitrate_kbps: u32,
    /// Audio mix track policy (`Silent`, single track, or dual track `SystemAndMicrophone`).
    pub audio_mix: AudioCaptureMix,
    /// Monotonic session start timestamp in milliseconds.
    pub started_ms: u64,
    /// UTC Unix timestamp in seconds for canonical MP4 filename generation.
    pub unix_secs: u64,
}

/// Kind of encoded packet submitted to an active recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaChunkKind {
    /// Encoded H.264/HEVC video frame access unit.
    VideoFrame,
    /// Encoded audio packet routed to `track_index`.
    AudioPacket {
        /// Audio track index (`0` for primary/mix, `1` for microphone on dual-track mixes).
        track_index: u8,
    },
}

/// Single encoded video or audio chunk pushed into [`CapturePipeline::push_encoded_chunk`].
#[derive(Clone, Copy, Debug)]
pub struct EncodedMediaChunk<'a> {
    /// Active session identifier returned by [`CapturePipeline::start_recording`].
    pub session_id: u64,
    /// Video frame vs indexed audio packet.
    pub kind: MediaChunkKind,
    /// Monotonic frame/packet timestamp in milliseconds (`>= started_ms`).
    pub timestamp_ms: u64,
    /// Compressed frame/audio bytes appended to the MP4 stream.
    pub payload: &'a [u8],
    /// Must be `true` when protected/lock-screen surfaces intersect the active capture region.
    pub redaction_applied: bool,
}

/// Compact zero-allocation counters returned when a chunk is recorded cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordedChunkStats {
    /// Cumulative video frames encoded so far.
    pub frames_encoded: u64,
    /// Cumulative encoded media + container header bytes written so far.
    pub bytes_written: u64,
    /// Number of redaction masks active during this chunk (`<= redaction_masks_out.len()`).
    pub redacted_regions: usize,
}

/// Zero-allocation outcome returned by [`CapturePipeline::push_encoded_chunk_into`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordingChunkStatus {
    /// Chunk was accepted cleanly; active redaction masks were written into caller's scratch slice.
    Recorded(RecordedChunkStats),
    /// Free disk headroom fell below reserve; pipeline flushed trailer and closed cleanly.
    AutoFinalized {
        /// Completed capture receipt with `LowDiskSpaceFinalized`.
        receipt: CaptureReceipt,
        /// Reason for automatic graceful termination.
        stop_reason: StopReason,
    },
}

/// Outcome returned by [`CapturePipeline::push_encoded_chunk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordingChunkOutcome {
    /// Chunk was accepted cleanly; session stays in [`PipelineState::Recording`].
    Recorded {
        /// Cumulative video frames encoded so far.
        frames_encoded: u64,
        /// Cumulative encoded media + container header bytes written so far.
        bytes_written: u64,
        /// Redaction masks active during this chunk.
        redaction_masks: Vec<RedactionMask>,
    },
    /// Free disk headroom fell below reserve; pipeline flushed trailer and closed cleanly.
    AutoFinalized {
        /// Completed capture receipt with `LowDiskSpaceFinalized`.
        receipt: CaptureReceipt,
        /// Redaction masks evaluated on the triggering frame check.
        redaction_masks: Vec<RedactionMask>,
        /// Reason for automatic graceful termination.
        stop_reason: StopReason,
    },
}

/// Public snapshot of an active recording session in [`PipelineState::Recording`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRecordingSummary {
    /// Active recording session ID.
    pub session_id: u64,
    /// Capture source bound to this recording.
    pub source: CaptureSource,
    /// Resolved output frame width.
    pub width: u32,
    /// Resolved output frame height.
    pub height: u32,
    /// Selected NVENC video codec.
    pub codec: VideoCodec,
    /// Configured recording FPS.
    pub fps: u32,
    /// Configured target bitrate in kbps.
    pub bitrate_kbps: u32,
    /// Audio track policy.
    pub audio_mix: AudioCaptureMix,
    /// Canonical destination MP4 path.
    pub canonical_path: String,
    /// Cumulative video frames encoded.
    pub frames_encoded: u64,
    /// Cumulative audio packets muxed.
    pub audio_chunks: u64,
    /// Cumulative bytes written so far.
    pub bytes_written: u64,
    /// Monotonic start time in milliseconds.
    pub started_ms: u64,
    /// Count of protected/lock-screen redactions applied.
    pub redacted_regions: usize,
}

/// Current lifecycle state of [`CapturePipeline`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineState {
    /// Pipeline is idle and ready for screenshots or recordings.
    Idle,
    /// Hardware NVENC recording session is actively encoding chunks.
    Recording(ActiveRecordingSummary),
    /// Recording trailer is flushing before entering [`PipelineState::Completed`].
    Finalizing {
        /// Session ID being finalized.
        session_id: u64,
        /// Canonical output MP4 path.
        canonical_path: String,
        /// Reason finalization began.
        stop_reason: StopReason,
    },
    /// Recording completed cleanly with a verified [`CaptureReceipt`].
    Completed {
        /// Finalized receipt stored in the ledger.
        last_receipt: CaptureReceipt,
        /// Why the session finished.
        stop_reason: StopReason,
    },
    /// Recording aborted before producing a valid finalized MP4 container.
    Aborted {
        /// Aborted session ID.
        session_id: u64,
        /// Human-readable abort reason.
        reason: String,
    },
}

/// Serialized ledger snapshot parsed by [`decode_ledger`] and recovery helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureLedgerSnapshot {
    /// Next monotonic receipt ID (`> max(receipt.id)`).
    pub next_receipt_id: u64,
    /// Validated capture receipts ordered oldest-to-newest.
    pub receipts: Vec<CaptureReceipt>,
}

/// Outcome returned by [`recover_ledger_or_reset`] when loading persisted gallery state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LedgerRecoveryOutcome {
    /// Primary `CRNCAP01` payload passed CRC32 and schema validation.
    PrimaryRecovered(CaptureLedgerSnapshot),
    /// Primary failed validation; secondary backup `CRNCAP01` passed CRC32 and schema validation.
    BackupRecovered {
        /// Validated backup ledger snapshot.
        snapshot: CaptureLedgerSnapshot,
        /// Reason the primary ledger was rejected.
        primary_error: String,
    },
    /// Neither primary nor backup passed validation; pipeline initialized cleanly with an empty ledger.
    CorruptResetEmpty {
        /// Combined diagnostic reason for the safe reset.
        reason: String,
    },
}

/// Summary produced by [`run_selftest`] exercising VR eye-view, redaction, low-disk finalize, and CRC32 ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureSelftestSummary {
    /// Verified VR headset eye-view captures completed.
    pub vr_eye_captures: u32,
    /// Verified desktop display / crop captures completed.
    pub desktop_captures: u32,
    /// Protected/lock-screen redaction masks verified across frames.
    pub redaction_masks_verified: u32,
    /// Low-disk-space graceful auto-finalizations verified.
    pub low_disk_auto_finalizations: u32,
    /// Concurrent screenshots taken during active video recordings.
    pub concurrent_recording_screenshots: u32,
    /// Verified CRC32 ledger persistence round-trips.
    pub ledger_roundtrips: u32,
    /// Always `true`: zero external headset permission prompts required.
    pub direct_host_write_only: bool,
    /// Always `true`: VR eye-view request never silently substituted 2D desktop framebuffer.
    pub vr_fallback_blocked: bool,
}

#[derive(Clone)]
struct RecordingRuntime {
    summary: ActiveRecordingSummary,
    capture_rect: CaptureRect,
    last_frame_ms: u64,
    hasher: Sha256,
}

/// Stateful VR eye-view and desktop hardware media capture pipeline.
pub struct CapturePipeline {
    policy: CaptureSavePolicy,
    state: PipelineState,
    active_recording: Option<RecordingRuntime>,
    next_session_id: u64,
    next_receipt_id: u64,
    ledger: VecDeque<CaptureReceipt>,
}

impl CapturePipeline {
    /// Creates a new capture pipeline governed by `policy`.
    pub fn new(policy: CaptureSavePolicy) -> Result<Self, CapturePipelineError> {
        let normalized = policy.normalized()?;
        Ok(Self {
            policy: normalized,
            state: PipelineState::Idle,
            active_recording: None,
            next_session_id: 1,
            next_receipt_id: 1,
            ledger: VecDeque::new(),
        })
    }

    /// Reconstructs a pipeline from a validated [`CaptureLedgerSnapshot`] recovered from disk.
    pub fn from_ledger(
        policy: CaptureSavePolicy,
        snapshot: CaptureLedgerSnapshot,
    ) -> Result<Self, CapturePipelineError> {
        let mut pipe = Self::new(policy)?;
        let cap = pipe.policy.max_ledger_entries;
        let skip = snapshot.receipts.len().saturating_sub(cap);
        for receipt in snapshot.receipts.into_iter().skip(skip) {
            pipe.ledger.push_back(receipt);
        }
        pipe.next_receipt_id = snapshot
            .next_receipt_id
            .max(pipe.ledger.back().map_or(1, |r| r.id.saturating_add(1)));
        Ok(pipe)
    }

    /// Returns the active normalized [`CaptureSavePolicy`].
    pub fn policy(&self) -> &CaptureSavePolicy {
        &self.policy
    }

    /// Returns the current [`PipelineState`].
    pub fn state(&self) -> &PipelineState {
        &self.state
    }

    /// Returns an iterator over retained [`CaptureReceipt`] entries (oldest first).
    pub fn receipts(&self) -> impl Iterator<Item = &CaptureReceipt> {
        self.ledger.iter()
    }

    /// Transitions `Completed` or `Aborted` back to [`PipelineState::Idle`].
    pub fn reset_to_idle(&mut self) -> Result<(), CapturePipelineError> {
        match self.state {
            PipelineState::Idle
            | PipelineState::Completed { .. }
            | PipelineState::Aborted { .. } => {
                self.state = PipelineState::Idle;
                Ok(())
            }
            PipelineState::Recording(_) | PipelineState::Finalizing { .. } => {
                Err(CapturePipelineError::RecordingAlreadyActive)
            }
        }
    }

    /// Captures a single PNG screenshot via `DirectHostWrite` even if a video recording is active.
    pub fn capture_screenshot(
        &mut self,
        req: ScreenshotRequest<'_>,
        env: &CaptureEnvironment<'_>,
    ) -> Result<ScreenshotOutcome, CapturePipelineError> {
        if req.payload_bytes.is_empty() {
            return Err(CapturePipelineError::InvalidPayload(
                "empty screenshot payload",
            ));
        }
        let payload_len = u64::try_from(req.payload_bytes.len())
            .map_err(|_| CapturePipelineError::InvalidPayload("payload size overflow"))?;
        if payload_len > MAX_ARTIFACT_BYTES {
            return Err(CapturePipelineError::InvalidPayload(
                "screenshot exceeds MAX_ARTIFACT_BYTES",
            ));
        }

        let target_rect = resolve_capture_rect(req.source, env, false)?;
        let redaction_masks = collect_redaction_masks(req.source, target_rect, env.surfaces);
        if !redaction_masks.is_empty() && !req.redaction_applied {
            return Err(CapturePipelineError::UnredactedProtectedFrame {
                required_regions: redaction_masks.len(),
            });
        }

        let required_bytes = self
            .policy
            .min_free_reserve_bytes
            .saturating_add(payload_len);
        if req.free_bytes_remaining < required_bytes {
            return Err(CapturePipelineError::InsufficientDiskSpace {
                available: req.free_bytes_remaining,
                required: required_bytes,
            });
        }

        let canonical_path = self.allocate_unique_path(
            CaptureArtifactKind::ScreenshotPng,
            req.source,
            req.unix_secs,
        )?;
        let receipt = CaptureReceipt {
            id: self.take_receipt_id(),
            kind: CaptureArtifactKind::ScreenshotPng,
            source_summary: req.source.summary(),
            canonical_path,
            width: target_rect.width,
            height: target_rect.height,
            duration_ms: 0,
            bytes: payload_len,
            sha256_hex: sha256_hex_slice(req.payload_bytes),
            redacted_regions: redaction_masks.len(),
            audio_mix: None,
            stop_reason: None,
        };
        self.push_receipt(receipt.clone());

        Ok(ScreenshotOutcome {
            receipt,
            redaction_masks,
            save_mode: self.policy.save_mode,
        })
    }

    /// Begins a hardware NVENC video recording session bound to `cfg.source`.
    pub fn start_recording(
        &mut self,
        cfg: RecordingStartConfig,
        env: &CaptureEnvironment<'_>,
        free_bytes_remaining: u64,
    ) -> Result<u64, CapturePipelineError> {
        if matches!(
            self.state,
            PipelineState::Recording(_) | PipelineState::Finalizing { .. }
        ) {
            return Err(CapturePipelineError::RecordingAlreadyActive);
        }
        validate_recording_params(cfg)?;

        let capture_rect = resolve_capture_rect(cfg.source, env, true)?;
        let initial_redacted_regions =
            count_redaction_masks(cfg.source, capture_rect, env.surfaces);

        let startup_needed = self
            .policy
            .min_free_reserve_bytes
            .saturating_add(MIN_MP4_HEADER_BYTES)
            .saturating_add(MP4_TRAILER_RESERVE_BYTES);
        if free_bytes_remaining < startup_needed {
            return Err(CapturePipelineError::InsufficientDiskSpace {
                available: free_bytes_remaining,
                required: startup_needed,
            });
        }

        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        let artifact_kind = cfg.codec.artifact_kind();
        let canonical_path = self.allocate_unique_path(artifact_kind, cfg.source, cfg.unix_secs)?;

        let mut hasher = Sha256::new();
        let header_bytes = hash_recording_header(
            &mut hasher,
            artifact_kind,
            capture_rect.width,
            capture_rect.height,
            cfg.fps,
            cfg.audio_mix,
        );

        let summary = ActiveRecordingSummary {
            session_id,
            source: cfg.source,
            width: capture_rect.width,
            height: capture_rect.height,
            codec: cfg.codec,
            fps: cfg.fps,
            bitrate_kbps: cfg.bitrate_kbps,
            audio_mix: cfg.audio_mix,
            canonical_path,
            frames_encoded: 0,
            audio_chunks: 0,
            bytes_written: header_bytes,
            started_ms: cfg.started_ms,
            redacted_regions: initial_redacted_regions,
        };
        self.state = PipelineState::Recording(summary.clone());
        self.active_recording = Some(RecordingRuntime {
            summary,
            capture_rect,
            last_frame_ms: cfg.started_ms,
            hasher,
        });
        Ok(session_id)
    }

    /// Feeds one encoded video frame or audio packet, enforcing redaction and low-disk finalization.
    pub fn push_encoded_chunk(
        &mut self,
        chunk: EncodedMediaChunk<'_>,
        free_bytes_remaining: u64,
        surfaces: &[VisibleSurfaceDescriptor],
    ) -> Result<RecordingChunkOutcome, CapturePipelineError> {
        let mut redaction_masks = Vec::new();
        let status = self.push_encoded_chunk_inner(
            chunk,
            free_bytes_remaining,
            surfaces,
            &mut redaction_masks,
        )?;
        Ok(match status {
            RecordingChunkStatus::Recorded(stats) => RecordingChunkOutcome::Recorded {
                frames_encoded: stats.frames_encoded,
                bytes_written: stats.bytes_written,
                redaction_masks,
            },
            RecordingChunkStatus::AutoFinalized {
                receipt,
                stop_reason,
            } => RecordingChunkOutcome::AutoFinalized {
                receipt,
                redaction_masks,
                stop_reason,
            },
        })
    }

    /// Zero-allocation steady-state variant of [`Self::push_encoded_chunk`] that clears and reuses
    /// caller-owned `redaction_masks_out` across frames.
    pub fn push_encoded_chunk_into(
        &mut self,
        chunk: EncodedMediaChunk<'_>,
        free_bytes_remaining: u64,
        surfaces: &[VisibleSurfaceDescriptor],
        redaction_masks_out: &mut Vec<RedactionMask>,
    ) -> Result<RecordingChunkStatus, CapturePipelineError> {
        self.push_encoded_chunk_inner(chunk, free_bytes_remaining, surfaces, redaction_masks_out)
    }

    fn push_encoded_chunk_inner(
        &mut self,
        chunk: EncodedMediaChunk<'_>,
        free_bytes_remaining: u64,
        surfaces: &[VisibleSurfaceDescriptor],
        redaction_masks: &mut Vec<RedactionMask>,
    ) -> Result<RecordingChunkStatus, CapturePipelineError> {
        let Some(rt) = self.active_recording.as_ref() else {
            return Err(CapturePipelineError::NoMatchingRecording);
        };
        if rt.summary.session_id != chunk.session_id {
            return Err(CapturePipelineError::NoMatchingRecording);
        }
        if chunk.payload.is_empty() {
            return Err(CapturePipelineError::InvalidPayload("empty media chunk"));
        }
        if chunk.timestamp_ms < rt.last_frame_ms {
            return Err(CapturePipelineError::NonMonotonicTimestamp);
        }
        if let MediaChunkKind::AudioPacket { track_index } = chunk.kind {
            let max_tracks = rt.summary.audio_mix.track_count();
            if track_index >= max_tracks {
                return Err(CapturePipelineError::InvalidAudioTrack {
                    track: track_index,
                    max_tracks,
                });
            }
        }

        let chunk_len = u64::try_from(chunk.payload.len())
            .map_err(|_| CapturePipelineError::InvalidPayload("chunk size overflow"))?;
        if rt.summary.bytes_written.saturating_add(chunk_len) > MAX_ARTIFACT_BYTES {
            return Err(CapturePipelineError::InvalidPayload(
                "recording exceeds MAX_ARTIFACT_BYTES",
            ));
        }

        collect_redaction_masks_into(
            rt.summary.source,
            rt.capture_rect,
            surfaces,
            redaction_masks,
        );
        if matches!(chunk.kind, MediaChunkKind::VideoFrame)
            && !redaction_masks.is_empty()
            && !chunk.redaction_applied
        {
            return Err(CapturePipelineError::UnredactedProtectedFrame {
                required_regions: redaction_masks.len(),
            });
        }

        let needed_with_reserve = self
            .policy
            .min_free_reserve_bytes
            .saturating_add(chunk_len)
            .saturating_add(MP4_TRAILER_RESERVE_BYTES);
        if free_bytes_remaining < needed_with_reserve {
            let stop_reason = StopReason::LowDiskSpaceFinalized;
            let end_ms = chunk.timestamp_ms.max(rt.last_frame_ms);
            let receipt = self.finalize_active_session(end_ms, MP4_TRAILER_BYTES, stop_reason)?;
            return Ok(RecordingChunkStatus::AutoFinalized {
                receipt,
                stop_reason,
            });
        }

        let rt = self
            .active_recording
            .as_mut()
            .ok_or(CapturePipelineError::NoMatchingRecording)?;
        rt.hasher.update(chunk.payload);
        rt.last_frame_ms = chunk.timestamp_ms;
        rt.summary.bytes_written = rt.summary.bytes_written.saturating_add(chunk_len);
        match chunk.kind {
            MediaChunkKind::VideoFrame => {
                rt.summary.frames_encoded = rt.summary.frames_encoded.saturating_add(1);
                rt.summary.redacted_regions = rt
                    .summary
                    .redacted_regions
                    .saturating_add(redaction_masks.len());
            }
            MediaChunkKind::AudioPacket { .. } => {
                rt.summary.audio_chunks = rt.summary.audio_chunks.saturating_add(1);
            }
        }
        let frames_encoded = rt.summary.frames_encoded;
        let bytes_written = rt.summary.bytes_written;
        if let PipelineState::Recording(state_summary) = &mut self.state {
            state_summary.frames_encoded = frames_encoded;
            state_summary.audio_chunks = rt.summary.audio_chunks;
            state_summary.bytes_written = bytes_written;
            state_summary.redacted_regions = rt.summary.redacted_regions;
        } else {
            self.state = PipelineState::Recording(rt.summary.clone());
        }

        Ok(RecordingChunkStatus::Recorded(RecordedChunkStats {
            frames_encoded,
            bytes_written,
            redacted_regions: redaction_masks.len(),
        }))
    }

    /// Gracefully finalizes the active recording by flushing `trailer_bytes` and issuing a receipt.
    pub fn finish_recording(
        &mut self,
        session_id: u64,
        ended_ms: u64,
        trailer_bytes: &[u8],
    ) -> Result<CaptureReceipt, CapturePipelineError> {
        let Some(rt) = self.active_recording.as_ref() else {
            return Err(CapturePipelineError::NoMatchingRecording);
        };
        if rt.summary.session_id != session_id {
            return Err(CapturePipelineError::NoMatchingRecording);
        }
        let effective_trailer = if trailer_bytes.is_empty() {
            MP4_TRAILER_BYTES
        } else {
            trailer_bytes
        };
        self.finalize_active_session(ended_ms, effective_trailer, StopReason::UserStopped)
    }

    /// Aborts the active recording without emitting an incomplete artifact receipt to the ledger.
    pub fn abort_recording(
        &mut self,
        session_id: u64,
        reason: &str,
    ) -> Result<(), CapturePipelineError> {
        let Some(rt) = self.active_recording.as_ref() else {
            return Err(CapturePipelineError::NoMatchingRecording);
        };
        if rt.summary.session_id != session_id {
            return Err(CapturePipelineError::NoMatchingRecording);
        }
        self.active_recording = None;
        self.state = PipelineState::Aborted {
            session_id,
            reason: String::from(reason),
        };
        Ok(())
    }

    fn finalize_active_session(
        &mut self,
        ended_ms: u64,
        trailer_bytes: &[u8],
        stop_reason: StopReason,
    ) -> Result<CaptureReceipt, CapturePipelineError> {
        let mut rt = self
            .active_recording
            .take()
            .ok_or(CapturePipelineError::NoMatchingRecording)?;
        let Ok(trailer_len) = u64::try_from(trailer_bytes.len()) else {
            self.state = PipelineState::Finalizing {
                session_id: rt.summary.session_id,
                canonical_path: rt.summary.canonical_path,
                stop_reason,
            };
            return Err(CapturePipelineError::InvalidPayload(
                "trailer size overflow",
            ));
        };
        rt.hasher.update(trailer_bytes);
        let total_bytes = rt.summary.bytes_written.saturating_add(trailer_len);
        let digest = rt.hasher.finalize();
        let sha256_hex = encode_hex_lower(&digest);
        let duration_ms = ended_ms
            .max(rt.last_frame_ms)
            .saturating_sub(rt.summary.started_ms);

        let receipt = CaptureReceipt {
            id: self.take_receipt_id(),
            kind: rt.summary.codec.artifact_kind(),
            source_summary: rt.summary.source.summary(),
            canonical_path: rt.summary.canonical_path,
            width: rt.summary.width,
            height: rt.summary.height,
            duration_ms,
            bytes: total_bytes,
            sha256_hex,
            redacted_regions: rt.summary.redacted_regions,
            audio_mix: Some(rt.summary.audio_mix),
            stop_reason: Some(stop_reason),
        };
        self.push_receipt(receipt.clone());
        self.state = PipelineState::Completed {
            last_receipt: receipt.clone(),
            stop_reason,
        };
        Ok(receipt)
    }

    fn take_receipt_id(&mut self) -> u64 {
        let id = self.next_receipt_id;
        self.next_receipt_id = self.next_receipt_id.saturating_add(1);
        id
    }

    fn push_receipt(&mut self, receipt: CaptureReceipt) {
        while self.ledger.len() >= self.policy.max_ledger_entries {
            self.ledger.pop_front();
        }
        self.ledger.push_back(receipt);
    }

    fn allocate_unique_path(
        &self,
        kind: CaptureArtifactKind,
        source: CaptureSource,
        unix_secs: u64,
    ) -> Result<String, CapturePipelineError> {
        let dt = parse_utc_date_time(unix_secs)?;
        let mut candidate = String::with_capacity(self.policy.capture_root.len() + 64);
        candidate.push_str(&self.policy.capture_root);
        candidate.push('/');
        candidate.push_str(kind.subdir());
        candidate.push('/');
        candidate.push_str(source.filename_prefix());
        candidate.push('-');
        push_padded_u32(&mut candidate, dt.year as u32, 4);
        push_padded_u32(&mut candidate, u32::from(dt.month), 2);
        push_padded_u32(&mut candidate, u32::from(dt.day), 2);
        candidate.push('-');
        push_padded_u32(&mut candidate, u32::from(dt.hour), 2);
        push_padded_u32(&mut candidate, u32::from(dt.minute), 2);
        push_padded_u32(&mut candidate, u32::from(dt.second), 2);
        let stem_len = candidate.len();
        let ext = kind.extension();
        candidate.push('.');
        candidate.push_str(ext);
        if !self.ledger.iter().any(|r| r.canonical_path == candidate) {
            return Ok(candidate);
        }
        for seq in 1u32..=999 {
            candidate.truncate(stem_len);
            candidate.push('-');
            push_padded_u32(&mut candidate, seq, 2);
            candidate.push('.');
            candidate.push_str(ext);
            if !self.ledger.iter().any(|r| r.canonical_path == candidate) {
                return Ok(candidate);
            }
        }
        Err(CapturePipelineError::InvalidSavePolicy(
            "capture filename collision limit exceeded",
        ))
    }

    /// Encodes the gallery ledger into a CRC32-protected `CRNCAP01` persistence document.
    pub fn encode_ledger(&self) -> String {
        let mut body = String::with_capacity(32 + self.ledger.len() * 160);
        let mut out = String::with_capacity(body.capacity() + 32);
        self.encode_ledger_into(&mut body, &mut out);
        out
    }

    /// Zero-allocation steady-state encoder that streams the gallery ledger into caller-owned
    /// `body_scratch` and `out` buffers (`0` allocations once buffers have grown).
    pub fn encode_ledger_into(&self, body_scratch: &mut String, out: &mut String) {
        write_ledger_body(self.next_receipt_id, self.ledger.iter(), body_scratch);
        finalize_ledger_envelope(body_scratch, out);
    }
}

fn count_redaction_masks(
    source: CaptureSource,
    capture_rect: CaptureRect,
    surfaces: &[VisibleSurfaceDescriptor],
) -> usize {
    let mut count = 0usize;
    for surf in surfaces {
        if !surf.lock_screen_active && !surf.protected_content {
            continue;
        }
        let visible_in_source = match source {
            CaptureSource::VrEyeView {
                include_spatial_panels,
                ..
            } => {
                surf.lock_screen_active
                    || (surf.on_vr_eye && (include_spatial_panels || surf.protected_content))
            }
            CaptureSource::DesktopDisplay { display_id, .. } => surf.display_id == Some(display_id),
            CaptureSource::SingleSurface { surface_id } => surf.surface_id == surface_id,
        };
        if visible_in_source && capture_rect.intersect(surf.bounds).is_some() {
            count += 1;
        }
    }
    count
}

/// Zero-allocation variant of [`collect_redaction_masks`] clearing and reusing caller's `out` vector.
pub fn collect_redaction_masks_into(
    source: CaptureSource,
    capture_rect: CaptureRect,
    surfaces: &[VisibleSurfaceDescriptor],
    out: &mut Vec<RedactionMask>,
) {
    out.clear();
    for surf in surfaces {
        let reason = if surf.lock_screen_active {
            RedactionReason::LockScreenActive
        } else if surf.protected_content {
            RedactionReason::ProtectedContent
        } else {
            continue;
        };

        let visible_in_source = match source {
            CaptureSource::VrEyeView {
                include_spatial_panels,
                ..
            } => {
                surf.lock_screen_active
                    || (surf.on_vr_eye && (include_spatial_panels || surf.protected_content))
            }
            CaptureSource::DesktopDisplay { display_id, .. } => surf.display_id == Some(display_id),
            CaptureSource::SingleSurface { surface_id } => surf.surface_id == surface_id,
        };
        if !visible_in_source {
            continue;
        }

        if let Some(clipped) = capture_rect.intersect(surf.bounds) {
            out.push(RedactionMask {
                surface_id: surf.surface_id,
                rect: clipped,
                reason,
            });
        }
    }
}

/// Evaluates visible protected/lock-screen surfaces intersecting `capture_rect` for `source`.
pub fn collect_redaction_masks(
    source: CaptureSource,
    capture_rect: CaptureRect,
    surfaces: &[VisibleSurfaceDescriptor],
) -> Vec<RedactionMask> {
    let mut masks = Vec::new();
    collect_redaction_masks_into(source, capture_rect, surfaces, &mut masks);
    masks
}

/// Overwrites every pixel inside `masks` within an RGBA8 framebuffer with opaque black (`0x000000FF`).
pub fn apply_redaction_masks_rgba(
    rgba_pixels: &mut [u8],
    width: u32,
    height: u32,
    masks: &[RedactionMask],
) -> Result<(), CapturePipelineError> {
    let row_bytes = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or(CapturePipelineError::InvalidPixelBuffer)?;
    let expected_len = row_bytes
        .checked_mul(usize::try_from(height).map_err(|_| CapturePipelineError::InvalidPixelBuffer)?)
        .ok_or(CapturePipelineError::InvalidPixelBuffer)?;
    if rgba_pixels.len() != expected_len {
        return Err(CapturePipelineError::InvalidPixelBuffer);
    }

    for mask in masks {
        let checked = mask.rect.checked_within(width, height)?;
        let start_y =
            usize::try_from(checked.y).map_err(|_| CapturePipelineError::InvalidPixelBuffer)?;
        let end_y = usize::try_from(checked.y + checked.height)
            .map_err(|_| CapturePipelineError::InvalidPixelBuffer)?;
        let start_x = usize::try_from(checked.x)
            .ok()
            .and_then(|x| x.checked_mul(4))
            .ok_or(CapturePipelineError::InvalidPixelBuffer)?;
        let end_x = usize::try_from(checked.x + checked.width)
            .ok()
            .and_then(|x| x.checked_mul(4))
            .ok_or(CapturePipelineError::InvalidPixelBuffer)?;

        for row in start_y..end_y {
            let row_off = row * row_bytes;
            let (pixels, _) = rgba_pixels[row_off + start_x..row_off + end_x].as_chunks_mut::<4>();
            for px in pixels {
                *px = [0, 0, 0, 255];
            }
        }
    }
    Ok(())
}

/// Encodes a [`CaptureLedgerSnapshot`] into caller-owned `body_scratch` and `out` buffers with
/// zero steady-state allocations.
pub fn encode_ledger_snapshot_into(
    snap: &CaptureLedgerSnapshot,
    body_scratch: &mut String,
    out: &mut String,
) {
    write_ledger_body(snap.next_receipt_id, snap.receipts.iter(), body_scratch);
    finalize_ledger_envelope(body_scratch, out);
}

/// Encodes a [`CaptureLedgerSnapshot`] into the CRC32-protected `CRNCAP01` text schema.
pub fn encode_ledger_snapshot(snap: &CaptureLedgerSnapshot) -> String {
    let mut body = String::with_capacity(32 + snap.receipts.len() * 160);
    let mut out = String::with_capacity(body.capacity() + 32);
    encode_ledger_snapshot_into(snap, &mut body, &mut out);
    out
}

fn write_ledger_body<'a>(
    next_receipt_id: u64,
    receipts: impl Iterator<Item = &'a CaptureReceipt>,
    body: &mut String,
) {
    body.clear();
    body.push_str("NEXT_ID ");
    push_u64(body, next_receipt_id.max(1));
    body.push('\n');
    for r in receipts {
        let audio = r.audio_mix.map_or("none", |m| m.as_str());
        let stop = r.stop_reason.map_or("none", |s| s.as_str());
        body.push_str("RECEIPT ");
        push_u64(body, r.id);
        body.push(' ');
        body.push_str(r.kind.as_str());
        body.push(' ');
        write_percent_encoded(body, &r.source_summary);
        body.push(' ');
        write_percent_encoded(body, &r.canonical_path);
        body.push(' ');
        push_u64(body, u64::from(r.width));
        body.push(' ');
        push_u64(body, u64::from(r.height));
        body.push(' ');
        push_u64(body, r.duration_ms);
        body.push(' ');
        push_u64(body, r.bytes);
        body.push(' ');
        body.push_str(&r.sha256_hex);
        body.push(' ');
        push_u64(body, r.redacted_regions as u64);
        body.push(' ');
        body.push_str(audio);
        body.push(' ');
        body.push_str(stop);
        body.push('\n');
    }
}

fn finalize_ledger_envelope(body: &str, out: &mut String) {
    let crc = crc32_ieee(body.as_bytes());
    out.clear();
    out.reserve(LEDGER_MAGIC.len() + 18 + body.len());
    out.push_str(LEDGER_MAGIC);
    out.push_str("\ncrc32=");
    push_hex8_u32(out, crc);
    out.push('\n');
    out.push_str(body);
}

/// Decodes and validates a CRC32-protected `CRNCAP01` ledger into reusable `out` without
/// reallocating `out.receipts` capacity across reloads.
pub fn decode_ledger_into(
    raw: &str,
    out: &mut CaptureLedgerSnapshot,
) -> Result<(), CapturePipelineError> {
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(CapturePipelineError::CorruptLedger("empty ledger"));
    };
    if magic != LEDGER_MAGIC {
        return Err(CapturePipelineError::CorruptLedger("bad CRNCAP01 magic"));
    }
    let Some(crc_line) = lines.next() else {
        return Err(CapturePipelineError::CorruptLedger("missing crc32 header"));
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(CapturePipelineError::CorruptLedger(
            "malformed crc32 header",
        ));
    };
    let expected_crc = u32::from_str_radix(crc_hex, 16)
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid crc32 hex"))?;
    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .unwrap_or(raw.len());
    if crc32_ieee(&raw.as_bytes()[body_start..]) != expected_crc {
        return Err(CapturePipelineError::CorruptLedger(
            "CRC32 checksum mismatch",
        ));
    }

    let Some(next_line) = lines.next() else {
        return Err(CapturePipelineError::CorruptLedger(
            "missing NEXT_ID record",
        ));
    };
    let Some(next_raw) = next_line.strip_prefix("NEXT_ID ") else {
        return Err(CapturePipelineError::CorruptLedger(
            "invalid NEXT_ID record",
        ));
    };
    let next_receipt_id = next_raw
        .parse::<u64>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid NEXT_ID integer"))?;
    if next_receipt_id == 0 {
        return Err(CapturePipelineError::CorruptLedger(
            "NEXT_ID must be non-zero",
        ));
    }

    out.next_receipt_id = next_receipt_id;
    let mut prev_id = 0u64;
    let mut written = 0usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if written >= MAX_LEDGER_ENTRIES {
            out.receipts.clear();
            return Err(CapturePipelineError::CorruptLedger(
                "receipt count exceeds MAX_LEDGER_ENTRIES",
            ));
        }
        let r_id = if let Some(slot) = out.receipts.get_mut(written) {
            match decode_receipt_line_into(line, next_receipt_id, slot) {
                Ok(()) => slot.id,
                Err(e) => {
                    out.receipts.clear();
                    return Err(e);
                }
            }
        } else {
            let mut slot = CaptureReceipt {
                id: 0,
                kind: CaptureArtifactKind::ScreenshotPng,
                source_summary: String::with_capacity(32),
                canonical_path: String::with_capacity(64),
                width: 0,
                height: 0,
                duration_ms: 0,
                bytes: 0,
                sha256_hex: String::with_capacity(64),
                redacted_regions: 0,
                audio_mix: None,
                stop_reason: None,
            };
            match decode_receipt_line_into(line, next_receipt_id, &mut slot) {
                Ok(()) => {
                    let id = slot.id;
                    out.receipts.push(slot);
                    id
                }
                Err(e) => {
                    out.receipts.clear();
                    return Err(e);
                }
            }
        };
        if r_id <= prev_id {
            out.receipts.clear();
            return Err(CapturePipelineError::CorruptLedger(
                "receipt ids must be strictly increasing",
            ));
        }
        prev_id = r_id;
        written += 1;
    }
    out.receipts.truncate(written);
    Ok(())
}

/// Parses and validates a CRC32-protected `CRNCAP01` ledger payload.
pub fn decode_ledger(raw: &str) -> Result<CaptureLedgerSnapshot, CapturePipelineError> {
    let mut snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::with_capacity((raw.len() / 160).min(MAX_LEDGER_ENTRIES)),
    };
    decode_ledger_into(raw, &mut snap)?;
    Ok(snap)
}

/// Recovers a persisted `CRNCAP01` ledger from primary or backup, resetting cleanly when corrupt.
pub fn recover_ledger_or_reset(primary: &str, backup: Option<&str>) -> LedgerRecoveryOutcome {
    match decode_ledger(primary) {
        Ok(snap) => LedgerRecoveryOutcome::PrimaryRecovered(snap),
        Err(primary_err) => {
            let mut primary_msg = String::with_capacity(64);
            primary_err.write_display_into(&mut primary_msg);
            if let Some(bak) = backup
                && let Ok(snap) = decode_ledger(bak)
            {
                return LedgerRecoveryOutcome::BackupRecovered {
                    snapshot: snap,
                    primary_error: primary_msg,
                };
            }
            LedgerRecoveryOutcome::CorruptResetEmpty {
                reason: primary_msg,
            }
        }
    }
}

/// Executes an offline self-test verifying VR eye-view capture, redaction, low-disk finalize, and CRC32 ledger.
pub fn run_selftest() -> Result<CaptureSelftestSummary, CapturePipelineError> {
    let policy = CaptureSavePolicy::with_root("/data0/Captures")?;
    let mut pipe = CapturePipeline::new(policy.clone())?;

    // 1. Verify VR eye-view request never falls back to 2D desktop when HMD eye buffer is absent.
    let desktop_only = CaptureEnvironment {
        vr_eye_dims: None,
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };
    let vr_blocked = pipe.capture_screenshot(
        ScreenshotRequest {
            source: CaptureSource::VrEyeView {
                eye: VrEyeMode::LeftEye,
                include_spatial_panels: true,
            },
            unix_secs: 1_766_620_800,
            now_ms: 100,
            free_bytes_remaining: 128 * 1024 * 1024,
            payload_bytes: b"PNG_DATA",
            redaction_applied: false,
        },
        &desktop_only,
    );
    if vr_blocked != Err(CapturePipelineError::VrEyeViewUnavailable) {
        return Err(CapturePipelineError::VrEyeViewUnavailable);
    }

    // 2. Capture VR LeftEye screenshot with lock-screen surface redacted via DirectHostWrite.
    let vr_surfaces = [VisibleSurfaceDescriptor {
        surface_id: 99,
        bounds: CaptureRect {
            x: 100,
            y: 100,
            width: 400,
            height: 200,
        },
        protected_content: false,
        lock_screen_active: true,
        on_vr_eye: true,
        display_id: Some(0),
    }];
    let vr_env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &vr_surfaces,
    };
    let shot = pipe.capture_screenshot(
        ScreenshotRequest {
            source: CaptureSource::VrEyeView {
                eye: VrEyeMode::LeftEye,
                include_spatial_panels: true,
            },
            unix_secs: 1_766_620_800,
            now_ms: 200,
            free_bytes_remaining: 128 * 1024 * 1024,
            payload_bytes: b"VR_PNG_REDACTED",
            redaction_applied: true,
        },
        &vr_env,
    )?;
    if shot.save_mode.requires_external_permission() || shot.redaction_masks.len() != 1 {
        return Err(CapturePipelineError::InvalidSavePolicy(
            "selftest redaction/save check",
        ));
    }

    // 3. Start VR SideBySideStereo recording with dual-track audio, capture concurrent desktop screenshot,
    //    then trigger low-disk-space graceful auto-finalization.
    let sid = pipe.start_recording(
        RecordingStartConfig {
            source: CaptureSource::VrEyeView {
                eye: VrEyeMode::SideBySideStereo,
                include_spatial_panels: true,
            },
            codec: VideoCodec::Hevc,
            fps: 90,
            bitrate_kbps: 24_000,
            audio_mix: AudioCaptureMix::SystemAndMicrophone,
            started_ms: 1_000,
            unix_secs: 1_766_620_805,
        },
        &vr_env,
        128 * 1024 * 1024,
    )?;
    pipe.push_encoded_chunk(
        EncodedMediaChunk {
            session_id: sid,
            kind: MediaChunkKind::VideoFrame,
            timestamp_ms: 1_011,
            payload: b"HEVC_IDR_FRAME",
            redaction_applied: true,
        },
        128 * 1024 * 1024,
        &vr_surfaces,
    )?;
    let _desktop_shot = pipe.capture_screenshot(
        ScreenshotRequest {
            source: CaptureSource::DesktopDisplay {
                display_id: 0,
                crop: Some(CaptureRect {
                    x: 0,
                    y: 0,
                    width: 640,
                    height: 360,
                }),
            },
            unix_secs: 1_766_620_806,
            now_ms: 1_015,
            free_bytes_remaining: 128 * 1024 * 1024,
            payload_bytes: b"DESKTOP_PNG",
            redaction_applied: true,
        },
        &vr_env,
    )?;
    let fin = pipe.push_encoded_chunk(
        EncodedMediaChunk {
            session_id: sid,
            kind: MediaChunkKind::VideoFrame,
            timestamp_ms: 1_022,
            payload: b"HEVC_FRAME_LOW_DISK",
            redaction_applied: true,
        },
        policy.min_free_reserve_bytes + 512,
        &vr_surfaces,
    )?;
    if !matches!(
        fin,
        RecordingChunkOutcome::AutoFinalized {
            stop_reason: StopReason::LowDiskSpaceFinalized,
            ..
        }
    ) {
        return Err(CapturePipelineError::InvalidSavePolicy(
            "expected low-disk auto-finalization",
        ));
    }

    // 4. Verify CRNCAP01 CRC32 ledger encode/decode round-trip.
    let encoded = pipe.encode_ledger();
    let decoded = decode_ledger(&encoded)?;
    let restored = CapturePipeline::from_ledger(policy, decoded)?;
    if restored.receipts().count() != 3 {
        return Err(CapturePipelineError::CorruptLedger(
            "unexpected selftest receipt count",
        ));
    }

    Ok(CaptureSelftestSummary {
        vr_eye_captures: 2,
        desktop_captures: 1,
        redaction_masks_verified: 3,
        low_disk_auto_finalizations: 1,
        concurrent_recording_screenshots: 1,
        ledger_roundtrips: 1,
        direct_host_write_only: true,
        vr_fallback_blocked: true,
    })
}

fn validate_recording_params(cfg: RecordingStartConfig) -> Result<(), CapturePipelineError> {
    if !(MIN_VIDEO_FPS..=MAX_VIDEO_FPS).contains(&cfg.fps) {
        return Err(CapturePipelineError::InvalidCaptureGeometry(
            "video fps out of 1..=240 range",
        ));
    }
    if !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&cfg.bitrate_kbps) {
        return Err(CapturePipelineError::InvalidCaptureGeometry(
            "bitrate_kbps out of 100..=200000 range",
        ));
    }
    Ok(())
}

fn resolve_capture_rect(
    source: CaptureSource,
    env: &CaptureEnvironment<'_>,
    require_nvenc_video_align: bool,
) -> Result<CaptureRect, CapturePipelineError> {
    let rect = match source {
        CaptureSource::VrEyeView { eye, .. } => {
            let Some((eye_w, eye_h)) = env.vr_eye_dims else {
                return Err(CapturePipelineError::VrEyeViewUnavailable);
            };
            if eye_w == 0 || eye_h == 0 || eye_w > MAX_CAPTURE_WIDTH || eye_h > MAX_CAPTURE_HEIGHT {
                return Err(CapturePipelineError::InvalidCaptureGeometry(
                    "invalid VR eye dimensions",
                ));
            }
            match eye {
                VrEyeMode::LeftEye | VrEyeMode::RightEye => CaptureRect {
                    x: 0,
                    y: 0,
                    width: eye_w,
                    height: eye_h,
                },
                VrEyeMode::SideBySideStereo => {
                    let total_w = eye_w.checked_mul(2).ok_or(
                        CapturePipelineError::InvalidCaptureGeometry("stereo eye width overflow"),
                    )?;
                    if total_w > MAX_CAPTURE_WIDTH {
                        return Err(CapturePipelineError::InvalidCaptureGeometry(
                            "stereo eye width exceeds MAX_CAPTURE_WIDTH",
                        ));
                    }
                    CaptureRect {
                        x: 0,
                        y: 0,
                        width: total_w,
                        height: eye_h,
                    }
                }
                VrEyeMode::CenterCrop => {
                    let cw = ((eye_w * 3) / 4) & !1;
                    let ch = ((eye_h * 3) / 4) & !1;
                    if cw == 0 || ch == 0 {
                        return Err(CapturePipelineError::InvalidCaptureGeometry(
                            "VR center crop collapsed to zero",
                        ));
                    }
                    CaptureRect {
                        x: (eye_w - cw) / 2,
                        y: (eye_h - ch) / 2,
                        width: cw,
                        height: ch,
                    }
                }
            }
        }
        CaptureSource::DesktopDisplay { display_id, crop } => {
            let Some(&(_, disp_w, disp_h)) = env
                .desktop_displays
                .iter()
                .find(|&&(id, _, _)| id == display_id)
            else {
                return Err(CapturePipelineError::UnknownDisplay(display_id));
            };
            match crop {
                Some(r) => r.checked_within(disp_w, disp_h)?,
                None => CaptureRect {
                    x: 0,
                    y: 0,
                    width: disp_w,
                    height: disp_h,
                }
                .checked_within(disp_w, disp_h)?,
            }
        }
        CaptureSource::SingleSurface { surface_id } => {
            let Some(surf) = env.surfaces.iter().find(|s| s.surface_id == surface_id) else {
                return Err(CapturePipelineError::UnknownSurface(surface_id));
            };
            if surf.bounds.width == 0
                || surf.bounds.height == 0
                || surf.bounds.width > MAX_CAPTURE_WIDTH
                || surf.bounds.height > MAX_CAPTURE_HEIGHT
            {
                return Err(CapturePipelineError::InvalidCaptureGeometry(
                    "surface dimensions out of bounds",
                ));
            }
            surf.bounds
        }
    };

    if require_nvenc_video_align
        && (rect.width < MIN_VIDEO_DIM
            || rect.height < MIN_VIDEO_DIM
            || !rect.width.is_multiple_of(2)
            || !rect.height.is_multiple_of(2))
    {
        return Err(CapturePipelineError::InvalidCaptureGeometry(
            "NVENC video requires even dimensions >= 64x64",
        ));
    }
    Ok(rect)
}

fn parse_utc_date_time(unix_secs: u64) -> Result<DateTime, CapturePipelineError> {
    let unix_i64 = i64::try_from(unix_secs).map_err(|_| CapturePipelineError::InvalidTimestamp)?;
    let dt = DateTime::from_unix(unix_i64);
    if !(1970..=9999).contains(&dt.year) {
        return Err(CapturePipelineError::InvalidTimestamp);
    }
    Ok(dt)
}

fn hash_recording_header(
    hasher: &mut Sha256,
    kind: CaptureArtifactKind,
    width: u32,
    height: u32,
    fps: u32,
    audio_mix: AudioCaptureMix,
) -> u64 {
    let mut dec = [0u8; 20];
    let w_bytes = format_u64_bytes(u64::from(width), &mut dec);
    let mut dec_h = [0u8; 20];
    let h_bytes = format_u64_bytes(u64::from(height), &mut dec_h);
    let mut dec_f = [0u8; 20];
    let fps_bytes = format_u64_bytes(u64::from(fps), &mut dec_f);
    let kind_b = kind.as_str().as_bytes();
    let mix_b = audio_mix.as_str().as_bytes();
    hasher.update(b"FTYP_CRANOS_NVENC:");
    hasher.update(kind_b);
    hasher.update(b":");
    hasher.update(w_bytes);
    hasher.update(b"x");
    hasher.update(h_bytes);
    hasher.update(b"@");
    hasher.update(fps_bytes);
    hasher.update(b"fps:");
    hasher.update(mix_b);
    (18 + kind_b.len()
        + 1
        + w_bytes.len()
        + 1
        + h_bytes.len()
        + 1
        + fps_bytes.len()
        + 4
        + mix_b.len()) as u64
}

fn format_u64_bytes(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[pos..]
}

fn push_u64(out: &mut String, n: u64) {
    let mut buf = [0u8; 20];
    let bytes = format_u64_bytes(n, &mut buf);
    if let Ok(s) = core::str::from_utf8(bytes) {
        out.push_str(s);
    }
}

fn push_padded_u32(out: &mut String, mut n: u32, width: usize) {
    let mut buf = [b'0'; 10];
    let mut pos = buf.len();
    for _ in 0..width {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    while n > 0 && pos > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex8_u32(out: &mut String, val: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 8];
    for (idx, dst) in buf.iter_mut().enumerate() {
        let shift = (7 - idx) * 4;
        *dst = HEX[((val >> shift) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn is_already_canonical_capture_path(raw: &str) -> bool {
    if raw == "/" {
        return true;
    }
    !raw.ends_with('/') && !raw.contains("//") && !raw.contains("/.")
}

fn validate_strict_capture_path_raw(raw: &str) -> Result<(), CapturePipelineError> {
    if raw.is_empty() || raw.len() > MAX_CAPTURE_PATH_BYTES || !raw.starts_with('/') {
        return Err(CapturePipelineError::InvalidSavePolicy(
            "capture path must be non-empty absolute path",
        ));
    }
    if raw
        .bytes()
        .any(|b| b == 0 || b == b'\\' || b < 0x20 || b == 0x7f)
    {
        return Err(CapturePipelineError::InvalidSavePolicy(
            "capture path contains forbidden bytes",
        ));
    }
    Ok(())
}

fn canonicalize_strict_capture_path(raw: &str) -> Result<String, CapturePipelineError> {
    validate_strict_capture_path_raw(raw)?;
    if is_already_canonical_capture_path(raw) {
        return Ok(String::from(raw));
    }
    let mut out = String::with_capacity(raw.len());
    for seg in raw.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." {
            return Err(CapturePipelineError::InvalidSavePolicy(
                "capture path contains traversal segment",
            ));
        }
        out.push('/');
        out.push_str(seg);
    }
    if out.is_empty() {
        out.push('/');
    }
    Ok(out)
}

fn canonicalize_strict_capture_path_in_place(buf: &mut String) -> Result<(), CapturePipelineError> {
    validate_strict_capture_path_raw(buf)?;
    if is_already_canonical_capture_path(buf) {
        return Ok(());
    }
    let normalized = canonicalize_strict_capture_path(buf)?;
    buf.clear();
    buf.push_str(&normalized);
    Ok(())
}

fn decode_receipt_line_into(
    line: &str,
    next_receipt_id: u64,
    out: &mut CaptureReceipt,
) -> Result<(), CapturePipelineError> {
    let mut fields = line.split(' ');
    let mut next_field = || {
        fields.next().ok_or(CapturePipelineError::CorruptLedger(
            "invalid RECEIPT record",
        ))
    };
    if next_field()? != "RECEIPT" {
        return Err(CapturePipelineError::CorruptLedger(
            "invalid RECEIPT record",
        ));
    }
    let f1 = next_field()?;
    let f2 = next_field()?;
    let f3 = next_field()?;
    let f4 = next_field()?;
    let f5 = next_field()?;
    let f6 = next_field()?;
    let f7 = next_field()?;
    let f8 = next_field()?;
    let f9 = next_field()?;
    let f10 = next_field()?;
    let f11 = next_field()?;
    let f12 = next_field()?;
    if fields.next().is_some() {
        return Err(CapturePipelineError::CorruptLedger(
            "invalid RECEIPT record",
        ));
    }

    let id = f1
        .parse::<u64>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid receipt id"))?;
    if id == 0 || id >= next_receipt_id {
        return Err(CapturePipelineError::CorruptLedger(
            "receipt id out of range",
        ));
    }
    let kind = CaptureArtifactKind::parse(f2)
        .ok_or(CapturePipelineError::CorruptLedger("unknown artifact kind"))?;
    let width = f5
        .parse::<u32>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid width"))?;
    let height = f6
        .parse::<u32>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid height"))?;
    if width == 0 || height == 0 || width > MAX_CAPTURE_WIDTH || height > MAX_CAPTURE_HEIGHT {
        return Err(CapturePipelineError::CorruptLedger(
            "receipt dimensions out of bounds",
        ));
    }
    let duration_ms = f7
        .parse::<u64>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid duration_ms"))?;
    let bytes = f8
        .parse::<u64>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid byte length"))?;
    if bytes == 0 || bytes > MAX_ARTIFACT_BYTES {
        return Err(CapturePipelineError::CorruptLedger(
            "receipt byte length out of bounds",
        ));
    }
    if f9.len() != 64 || !f9.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(CapturePipelineError::CorruptLedger("invalid sha256 hex"));
    }
    let redacted_regions = f10
        .parse::<usize>()
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid redacted_regions"))?;
    let audio_mix = if f11 == "none" {
        None
    } else {
        Some(
            AudioCaptureMix::parse(f11)
                .ok_or(CapturePipelineError::CorruptLedger("unknown audio_mix"))?,
        )
    };
    let stop_reason = if f12 == "none" {
        None
    } else {
        Some(
            StopReason::parse(f12)
                .ok_or(CapturePipelineError::CorruptLedger("unknown stop_reason"))?,
        )
    };

    percent_decode_into(f3, &mut out.source_summary)?;
    percent_decode_into(f4, &mut out.canonical_path)?;
    canonicalize_strict_capture_path_in_place(&mut out.canonical_path)?;
    if out.canonical_path == "/" {
        return Err(CapturePipelineError::CorruptLedger(
            "receipt path cannot be '/'",
        ));
    }
    out.sha256_hex.clear();
    out.sha256_hex.push_str(f9);
    out.id = id;
    out.kind = kind;
    out.width = width;
    out.height = height;
    out.duration_ms = duration_ms;
    out.bytes = bytes;
    out.redacted_regions = redacted_regions;
    out.audio_mix = audio_mix;
    out.stop_reason = stop_reason;
    Ok(())
}

fn sha256_hex_slice(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    encode_hex_lower(&hasher.finalize())
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn write_percent_encoded(out: &mut String, raw: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
}

fn percent_decode_into(raw: &str, out: &mut String) -> Result<(), CapturePipelineError> {
    out.clear();
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'%') {
        out.push_str(raw);
        return Ok(());
    }
    let mut stack = [0u8; 256];
    let mut heap: Vec<u8> = Vec::new();
    let mut stack_len = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        let byte = if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(CapturePipelineError::CorruptLedger(
                    "truncated percent escape",
                ));
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            i += 3;
            (hi << 4) | lo
        } else {
            let b = bytes[i];
            i += 1;
            b
        };
        if !heap.is_empty() {
            heap.push(byte);
        } else if stack_len < stack.len() {
            stack[stack_len] = byte;
            stack_len += 1;
        } else {
            heap.reserve(bytes.len());
            heap.extend_from_slice(&stack);
            heap.push(byte);
        }
    }
    let decoded_slice = if heap.is_empty() {
        &stack[..stack_len]
    } else {
        heap.as_slice()
    };
    let s = core::str::from_utf8(decoded_slice)
        .map_err(|_| CapturePipelineError::CorruptLedger("invalid UTF-8 escape"))?;
    out.push_str(s);
    Ok(())
}

fn hex_nibble(b: u8) -> Result<u8, CapturePipelineError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CapturePipelineError::CorruptLedger("invalid hex escape")),
    }
}
