#![forbid(unsafe_code)]
//! Mediated Ring-3 USB Video Class (UVC 1.1 / 1.5) camera driver contract, streaming payload
//! reassembler, bounded frame lease pool, recorded-transfer replay harness, and watchdog/rollback
//! supervisor (Issue #2, extends Track F Stage 4b USB mediation).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Trusted kernel `xhci.rs` owns all controller MMIO, TRB rings, and DMA pages.
//! - Isolated Ring-3 UVC drivers access cameras strictly through revocable `GrantHandle`
//!   capabilities (`DriverCapability::UsbInterface`) and validated `DRV_OP_USB_*` transfers.
//! - Completed frames are published into a bounded [`FrameLeasePool`] with generation-tagged
//!   [`FrameLease`] handles and unconditional zero-leak revocation on disconnect, client death,
//!   or driver fault/watchdog expiry.

use alloc::{collections::VecDeque, string::String, vec, vec::Vec};

use crate::driver_sdk::{
    DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest, DriverRegistry, GrantHandle,
    GrantTable, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN, UsbEndpointDesc, UsbInterfaceDesc,
    validate_usb_control_setup,
};
use crate::driver_service::{RestartDecision, ServiceRestartPolicy, ServiceRunState};
use crate::usb_generic::resolve_unique_usb_instance;
use crate::worker::{EACCES, EAGAIN, EINVAL, EIO, ENODEV, ENOENT};

/// USB Video Interface Class (`CC_VIDEO`).
pub const USB_CLASS_VIDEO: u8 = 0x0E;
/// UVC VideoControl interface subclass (`SC_VIDEOCONTROL`).
pub const UVC_SUBCLASS_CONTROL: u8 = 0x01;
/// UVC VideoStreaming interface subclass (`SC_VIDEOSTREAMING`).
pub const UVC_SUBCLASS_STREAMING: u8 = 0x02;
/// UVC 1.0 / 1.1 interface protocol.
pub const UVC_PROTO_11: u8 = 0x00;
/// UVC 1.5 interface protocol.
pub const UVC_PROTO_15: u8 = 0x01;

/// Standard USB descriptor types relevant to UVC parsing.
pub const DESC_TYPE_CONFIG: u8 = 0x02;
pub const DESC_TYPE_INTERFACE: u8 = 0x04;
pub const DESC_TYPE_ENDPOINT: u8 = 0x05;
pub const DESC_TYPE_IAD: u8 = 0x0B;
pub const DESC_TYPE_CS_INTERFACE: u8 = 0x24;

/// VideoControl class-specific interface descriptor subtypes.
pub const VC_HEADER: u8 = 0x01;
/// VideoStreaming class-specific interface descriptor subtypes.
pub const VS_INPUT_HEADER: u8 = 0x01;
pub const VS_FORMAT_UNCOMPRESSED: u8 = 0x04;
pub const VS_FRAME_UNCOMPRESSED: u8 = 0x05;
pub const VS_FORMAT_MJPEG: u8 = 0x06;
pub const VS_FRAME_MJPEG: u8 = 0x07;

/// UVC class-specific control requests (`bRequest`).
pub const UVC_REQ_SET_CUR: u8 = 0x01;
pub const UVC_REQ_GET_CUR: u8 = 0x81;
pub const UVC_REQ_GET_MIN: u8 = 0x82;
pub const UVC_REQ_GET_MAX: u8 = 0x83;
pub const UVC_REQ_GET_DEF: u8 = 0x87;

/// UVC VideoStreaming control selectors (`wValue` high byte).
pub const UVC_CS_VS_PROBE_CONTROL: u8 = 0x01;
pub const UVC_CS_VS_COMMIT_CONTROL: u8 = 0x02;

/// UVC Probe/Commit wire payload sizes per specification version.
pub const UVC_11_PROBE_COMMIT_LEN: usize = 34;
pub const UVC_15_PROBE_COMMIT_LEN: usize = 48;

/// UVC streaming payload header info bitflags (`bmHeaderInfo`).
pub const UVC_HDR_FID: u8 = 1 << 0;
pub const UVC_HDR_EOF: u8 = 1 << 1;
pub const UVC_HDR_PTS: u8 = 1 << 2;
pub const UVC_HDR_SCR: u8 = 1 << 3;
pub const UVC_HDR_RES: u8 = 1 << 4;
pub const UVC_HDR_STI: u8 = 1 << 5;
pub const UVC_HDR_ERR: u8 = 1 << 6;
pub const UVC_HDR_EOH: u8 = 1 << 7;

/// Standard UVC YUY2 uncompressed pixel format GUID (`32595559-0000-0010-8000-00AA00389B71`).
pub const UVC_GUID_YUY2: [u8; 16] = [
    0x59, 0x55, 0x59, 0x32, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Hard resource caps protecting kernel and Ring-3 memory from malformed/hostile UVC devices.
pub const UVC_MAX_CONFIG_BYTES: usize = 4096;
pub const UVC_MAX_FORMATS: usize = 8;
pub const UVC_MAX_FRAMES_PER_FORMAT: usize = 16;
pub const UVC_MAX_WIDTH: u16 = 3840;
pub const UVC_MAX_HEIGHT: u16 = 2160;
pub const UVC_MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
pub const UVC_DEFAULT_LEASE_SLOTS: usize = 4;
pub const UVC_MAX_LEASE_SLOTS: usize = 16;

/// Supported USB Video Class specification revisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvcVersion {
    V1_1,
    V1_5,
}

impl UvcVersion {
    /// Decodes a little-endian `bcdUVC` value from a `VC_HEADER` descriptor.
    pub const fn from_bcd(bcd: u16) -> Option<Self> {
        match bcd {
            0x0110 => Some(Self::V1_1),
            0x0150 => Some(Self::V1_5),
            _ => None,
        }
    }

    pub const fn bcd(self) -> u16 {
        match self {
            Self::V1_1 => 0x0110,
            Self::V1_5 => 0x0150,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1_1 => "1.1",
            Self::V1_5 => "1.5",
        }
    }

    pub const fn probe_commit_len(self) -> usize {
        match self {
            Self::V1_1 => UVC_11_PROBE_COMMIT_LEN,
            Self::V1_5 => UVC_15_PROBE_COMMIT_LEN,
        }
    }
}

/// Supported camera pixel encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvcPixelFormat {
    Yuy2,
    Mjpeg,
}

impl UvcPixelFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Yuy2 => "yuy2",
            Self::Mjpeg => "mjpeg",
        }
    }

    /// Exact byte length of one uncompressed YUY2 frame, or `None` for variable-length MJPEG.
    pub fn fixed_frame_bytes(self, width: u16, height: u16) -> Option<usize> {
        match self {
            Self::Yuy2 => usize::from(width)
                .checked_mul(usize::from(height))?
                .checked_mul(2),
            Self::Mjpeg => None,
        }
    }
}

/// USB transfer type advertised by a VideoStreaming endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvcTransferMode {
    Bulk,
    Isochronous,
}

impl UvcTransferMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bulk => "bulk",
            Self::Isochronous => "isochronous",
        }
    }
}

/// VideoStreaming Probe or Commit control selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvcVsControl {
    Probe,
    Commit,
}

impl UvcVsControl {
    pub const fn selector(self) -> u8 {
        match self {
            Self::Probe => UVC_CS_VS_PROBE_CONTROL,
            Self::Commit => UVC_CS_VS_COMMIT_CONTROL,
        }
    }
}

/// Typed fail-closed errors returned across UVC parsing, streaming, leasing, and supervision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UvcError {
    MalformedDescriptor(&'static str),
    UnsupportedVersion(u16),
    MissingStreamingEndpoint,
    NoSupportedFormats,
    UnsupportedFormat,
    InvalidControlPayload(&'static str),
    TruncatedPayloadHeader,
    PayloadHeaderLengthInvalid,
    StreamErrorBitSet,
    FrameSizeExceeded { received: usize, limit: usize },
    InvalidFramePayload(&'static str),
    FidDesync,
    DeviceDisconnected,
    TransferStalled,
    TransferTimeout,
    Unauthorized,
    LeasePoolExhausted,
    LeaseRevoked,
    WatchdogTimeout,
    DriverFault(String),
}

/// One advertised resolution/interval option inside a UVC format descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvcFrameDesc {
    pub frame_index: u8,
    pub width: u16,
    pub height: u16,
    pub default_interval_100ns: u32,
    pub max_frame_bytes: u32,
}

/// One parsed YUY2 or MJPEG format block and its child frame descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UvcFormatDesc {
    pub format_index: u8,
    pub pixel_format: UvcPixelFormat,
    pub default_frame_index: u8,
    pub frames: Vec<UvcFrameDesc>,
}

/// One VideoStreaming IN endpoint parsed from standard USB endpoint descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvcStreamEndpoint {
    pub ep_addr: u8,
    pub alt_setting: u8,
    pub mode: UvcTransferMode,
    pub max_packet_size: u16,
}

/// Complete, validated UVC 1.1 / 1.5 camera topology parsed from a USB configuration descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UvcDeviceDescriptor {
    pub version: UvcVersion,
    pub vc_interface: u8,
    pub vs_interface: u8,
    pub clock_hz: u32,
    pub input_header_ep: u8,
    pub endpoints: Vec<UvcStreamEndpoint>,
    pub formats: Vec<UvcFormatDesc>,
}

impl UvcDeviceDescriptor {
    /// Finds the exact `(format, frame)` matching `(pixel_format, width, height)`.
    pub fn find_mode(
        &self,
        pixel_format: UvcPixelFormat,
        width: u16,
        height: u16,
    ) -> Option<(&UvcFormatDesc, &UvcFrameDesc)> {
        for fmt in &self.formats {
            if fmt.pixel_format == pixel_format {
                for frame in &fmt.frames {
                    if frame.width == width && frame.height == height {
                        return Some((fmt, frame));
                    }
                }
            }
        }
        None
    }

    /// Returns the preferred Bulk IN streaming endpoint, or falls back to the first streaming IN
    /// endpoint advertised by the VideoStreaming interface.
    pub fn preferred_endpoint(&self) -> Option<UvcStreamEndpoint> {
        self.endpoints
            .iter()
            .copied()
            .find(|e| e.mode == UvcTransferMode::Bulk && e.ep_addr == self.input_header_ep)
            .or_else(|| {
                self.endpoints
                    .iter()
                    .copied()
                    .find(|e| e.mode == UvcTransferMode::Bulk)
            })
            .or_else(|| {
                self.endpoints
                    .iter()
                    .copied()
                    .find(|e| e.ep_addr == self.input_header_ep)
            })
            .or_else(|| self.endpoints.first().copied())
    }
}

/// Parses and validates a complete USB Configuration Descriptor for a UVC 1.1 or 1.5 camera.
///
/// Enforces exact `wTotalLength` bounds, VideoControl + VideoStreaming interface linkage,
/// supported `bcdUVC` (`0x0110` / `0x0150`), non-zero bounded resolutions, at least one IN
/// streaming endpoint, and at least one supported MJPEG or YUY2 format/frame pair.
pub fn parse_uvc_config(cfg: &[u8]) -> Result<UvcDeviceDescriptor, UvcError> {
    if cfg.len() < 9 || cfg.len() > UVC_MAX_CONFIG_BYTES {
        return Err(UvcError::MalformedDescriptor(
            "invalid config descriptor length",
        ));
    }
    if cfg[0] != 9 || cfg[1] != DESC_TYPE_CONFIG {
        return Err(UvcError::MalformedDescriptor(
            "missing configuration header",
        ));
    }
    let total_len = usize::from(u16::from_le_bytes([cfg[2], cfg[3]]));
    if total_len != cfg.len() {
        return Err(UvcError::MalformedDescriptor("wTotalLength mismatch"));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActiveIface {
        Other,
        Vc(u8),
        Vs { iface: u8, alt: u8 },
    }

    let mut active = ActiveIface::Other;
    let mut vc_iface: Option<u8> = None;
    let mut vc_version: Option<UvcVersion> = None;
    let mut vc_clock_hz = 0u32;
    let mut vc_linked_stack = [0u8; 32];
    let mut vc_linked_len = 0usize;
    let mut vc_linked_overflow: Vec<u8> = Vec::new();
    let mut vs_iface: Option<u8> = None;
    let mut vs_input_ep: Option<u8> = None;
    let mut endpoints: Vec<UvcStreamEndpoint> = Vec::with_capacity(2);
    let mut formats: Vec<UvcFormatDesc> = Vec::with_capacity(2);
    let mut active_format_idx: Option<usize> = None;

    let linked_contains = |stack: &[u8; 32], slen: usize, over: &[u8], iface: u8| -> bool {
        if over.is_empty() {
            stack[..slen].contains(&iface)
        } else {
            over.contains(&iface)
        }
    };
    let linked_empty = |slen: usize, over: &[u8]| -> bool { slen == 0 && over.is_empty() };

    let mut pos = 0usize;
    while pos < cfg.len() {
        if pos + 2 > cfg.len() {
            return Err(UvcError::MalformedDescriptor("truncated descriptor header"));
        }
        let len = usize::from(cfg[pos]);
        let dtype = cfg[pos + 1];
        if len < 2 || pos + len > cfg.len() {
            return Err(UvcError::MalformedDescriptor(
                "descriptor length out of bounds",
            ));
        }
        let desc = &cfg[pos..pos + len];
        match dtype {
            DESC_TYPE_INTERFACE => {
                if len < 9 {
                    return Err(UvcError::MalformedDescriptor("short interface descriptor"));
                }
                let iface_num = desc[2];
                let alt_setting = desc[3];
                let cls = desc[5];
                let sub = desc[6];
                active_format_idx = None;
                if cls == USB_CLASS_VIDEO && sub == UVC_SUBCLASS_CONTROL {
                    if vc_iface.is_none() {
                        vc_iface = Some(iface_num);
                    }
                    active = ActiveIface::Vc(iface_num);
                } else if cls == USB_CLASS_VIDEO && sub == UVC_SUBCLASS_STREAMING {
                    if vs_iface.is_none()
                        && (linked_empty(vc_linked_len, &vc_linked_overflow)
                            || linked_contains(
                                &vc_linked_stack,
                                vc_linked_len,
                                &vc_linked_overflow,
                                iface_num,
                            ))
                    {
                        vs_iface = Some(iface_num);
                    }
                    active = ActiveIface::Vs {
                        iface: iface_num,
                        alt: alt_setting,
                    };
                } else {
                    active = ActiveIface::Other;
                }
            }
            DESC_TYPE_CS_INTERFACE => {
                if len < 3 {
                    return Err(UvcError::MalformedDescriptor(
                        "short class-specific descriptor",
                    ));
                }
                let subtype = desc[2];
                match active {
                    ActiveIface::Vc(iface_num) if vc_iface == Some(iface_num) => {
                        if subtype == VC_HEADER {
                            if len < 12 {
                                return Err(UvcError::MalformedDescriptor("short VC_HEADER"));
                            }
                            let bcd = u16::from_le_bytes([desc[3], desc[4]]);
                            let ver = UvcVersion::from_bcd(bcd)
                                .ok_or(UvcError::UnsupportedVersion(bcd))?;
                            let clock = u32::from_le_bytes([desc[7], desc[8], desc[9], desc[10]]);
                            let in_collection = usize::from(desc[11]);
                            if len < 12 + in_collection {
                                return Err(UvcError::MalformedDescriptor(
                                    "truncated VC_HEADER streaming list",
                                ));
                            }
                            vc_version = Some(ver);
                            vc_clock_hz = clock;
                            let list = &desc[12..12 + in_collection];
                            vc_linked_overflow.clear();
                            if list.len() <= vc_linked_stack.len() {
                                vc_linked_stack[..list.len()].copy_from_slice(list);
                                vc_linked_len = list.len();
                            } else {
                                vc_linked_len = 0;
                                vc_linked_overflow.extend_from_slice(list);
                            }
                        }
                    }
                    ActiveIface::Vs { iface, .. } if vs_iface == Some(iface) => match subtype {
                        VS_INPUT_HEADER => {
                            if len < 13 {
                                return Err(UvcError::MalformedDescriptor("short VS_INPUT_HEADER"));
                            }
                            let ep_addr = desc[6];
                            if (ep_addr & 0x80) == 0 || (ep_addr & 0x0F) == 0 {
                                return Err(UvcError::MalformedDescriptor(
                                    "VS_INPUT_HEADER endpoint is not IN",
                                ));
                            }
                            vs_input_ep = Some(ep_addr);
                            active_format_idx = None;
                        }
                        VS_FORMAT_UNCOMPRESSED => {
                            if len < 27 {
                                return Err(UvcError::MalformedDescriptor(
                                    "short VS_FORMAT_UNCOMPRESSED",
                                ));
                            }
                            let format_index = desc[3];
                            let guid = &desc[5..21];
                            let bpp = desc[21];
                            let default_frame_index = desc[22];
                            if format_index == 0 {
                                return Err(UvcError::MalformedDescriptor("zero format index"));
                            }
                            if guid == UVC_GUID_YUY2 && bpp == 16 {
                                if formats.len() >= UVC_MAX_FORMATS
                                    || formats.iter().any(|f| f.format_index == format_index)
                                {
                                    return Err(UvcError::MalformedDescriptor(
                                        "duplicate or excessive UVC format",
                                    ));
                                }
                                formats.push(UvcFormatDesc {
                                    format_index,
                                    pixel_format: UvcPixelFormat::Yuy2,
                                    default_frame_index,
                                    frames: Vec::new(),
                                });
                                active_format_idx = Some(formats.len() - 1);
                            } else {
                                active_format_idx = None;
                            }
                        }
                        VS_FORMAT_MJPEG => {
                            if len < 11 {
                                return Err(UvcError::MalformedDescriptor("short VS_FORMAT_MJPEG"));
                            }
                            let format_index = desc[3];
                            let default_frame_index = desc[6];
                            if format_index == 0 {
                                return Err(UvcError::MalformedDescriptor("zero format index"));
                            }
                            if formats.len() >= UVC_MAX_FORMATS
                                || formats.iter().any(|f| f.format_index == format_index)
                            {
                                return Err(UvcError::MalformedDescriptor(
                                    "duplicate or excessive UVC format",
                                ));
                            }
                            formats.push(UvcFormatDesc {
                                format_index,
                                pixel_format: UvcPixelFormat::Mjpeg,
                                default_frame_index,
                                frames: Vec::new(),
                            });
                            active_format_idx = Some(formats.len() - 1);
                        }
                        VS_FRAME_UNCOMPRESSED | VS_FRAME_MJPEG => {
                            if len < 26 {
                                return Err(UvcError::MalformedDescriptor("short VS_FRAME"));
                            }
                            if let Some(fi) = active_format_idx {
                                let expected_fmt = if subtype == VS_FRAME_UNCOMPRESSED {
                                    UvcPixelFormat::Yuy2
                                } else {
                                    UvcPixelFormat::Mjpeg
                                };
                                if formats[fi].pixel_format != expected_fmt {
                                    return Err(UvcError::MalformedDescriptor(
                                        "frame subtype mismatches parent format",
                                    ));
                                }
                                let frame_index = desc[3];
                                let width = u16::from_le_bytes([desc[5], desc[6]]);
                                let height = u16::from_le_bytes([desc[7], desc[8]]);
                                let max_frame_bytes =
                                    u32::from_le_bytes([desc[17], desc[18], desc[19], desc[20]]);
                                let default_interval_100ns =
                                    u32::from_le_bytes([desc[21], desc[22], desc[23], desc[24]]);
                                if frame_index == 0
                                    || width == 0
                                    || height == 0
                                    || width > UVC_MAX_WIDTH
                                    || height > UVC_MAX_HEIGHT
                                    || max_frame_bytes == 0
                                    || (max_frame_bytes as usize) > UVC_MAX_FRAME_BYTES
                                {
                                    return Err(UvcError::MalformedDescriptor(
                                        "invalid UVC frame geometry or buffer size",
                                    ));
                                }
                                if formats[fi].frames.len() >= UVC_MAX_FRAMES_PER_FORMAT
                                    || formats[fi]
                                        .frames
                                        .iter()
                                        .any(|fr| fr.frame_index == frame_index)
                                {
                                    return Err(UvcError::MalformedDescriptor(
                                        "duplicate or excessive UVC frame",
                                    ));
                                }
                                formats[fi].frames.push(UvcFrameDesc {
                                    frame_index,
                                    width,
                                    height,
                                    default_interval_100ns,
                                    max_frame_bytes,
                                });
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            DESC_TYPE_ENDPOINT => {
                if len < 7 {
                    return Err(UvcError::MalformedDescriptor("short endpoint descriptor"));
                }
                if let ActiveIface::Vs { iface, alt } = active
                    && vs_iface == Some(iface)
                {
                    let ep_addr = desc[2];
                    let attrs = desc[3] & 0x03;
                    let raw_mps = u16::from_le_bytes([desc[4], desc[5]]);
                    let base_mps = raw_mps & 0x07FF;
                    let mult = ((raw_mps >> 11) & 0x03) + 1;
                    let mode = match attrs {
                        2 => Some(UvcTransferMode::Bulk),
                        1 => Some(UvcTransferMode::Isochronous),
                        _ => None,
                    };
                    if (ep_addr & 0x80) != 0
                        && (ep_addr & 0x0F) != 0
                        && let Some(mode) = mode
                        && base_mps > 0
                    {
                        let effective_mps = if mode == UvcTransferMode::Isochronous {
                            base_mps.saturating_mul(mult)
                        } else {
                            base_mps
                        };
                        endpoints.push(UvcStreamEndpoint {
                            ep_addr,
                            alt_setting: alt,
                            mode,
                            max_packet_size: effective_mps,
                        });
                    }
                }
            }
            _ => {}
        }
        pos += len;
    }

    let version = vc_version.ok_or(UvcError::MalformedDescriptor("missing VC_HEADER"))?;
    let vc_interface = vc_iface.ok_or(UvcError::MalformedDescriptor("missing VC interface"))?;
    let vs_interface = vs_iface.ok_or(UvcError::MalformedDescriptor("missing VS interface"))?;
    if !linked_empty(vc_linked_len, &vc_linked_overflow)
        && !linked_contains(
            &vc_linked_stack,
            vc_linked_len,
            &vc_linked_overflow,
            vs_interface,
        )
    {
        return Err(UvcError::MalformedDescriptor(
            "VS interface not listed in VC_HEADER collection",
        ));
    }
    let input_header_ep =
        vs_input_ep.ok_or(UvcError::MalformedDescriptor("missing VS_INPUT_HEADER"))?;
    if endpoints.is_empty() || !endpoints.iter().any(|e| e.ep_addr == input_header_ep) {
        return Err(UvcError::MissingStreamingEndpoint);
    }
    formats.retain(|f| !f.frames.is_empty());
    if formats.is_empty() {
        return Err(UvcError::NoSupportedFormats);
    }

    Ok(UvcDeviceDescriptor {
        version,
        vc_interface,
        vs_interface,
        clock_hz: vc_clock_hz,
        input_header_ep,
        endpoints,
        formats,
    })
}

/// UVC 1.1 (34-byte) and UVC 1.5 (48-byte) `VS_PROBE_CONTROL` / `VS_COMMIT_CONTROL` payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UvcProbeCommit {
    pub bm_hint: u16,
    pub format_index: u8,
    pub frame_index: u8,
    pub frame_interval_100ns: u32,
    pub key_frame_rate: u16,
    pub p_frame_rate: u16,
    pub comp_quality: u16,
    pub comp_window_size: u16,
    pub delay_ms: u16,
    pub max_video_frame_size: u32,
    pub max_payload_transfer_size: u32,
    pub clock_frequency: u32,
    pub framing_info: u8,
    pub preferred_version: u8,
    pub min_version: u8,
    pub max_version: u8,
    // UVC 1.5 extension fields (bytes 34..48).
    pub usage: u8,
    pub bit_depth_luma: u8,
    pub settings: u8,
    pub max_number_of_ref_frames_plus1: u8,
    pub rate_control_modes: u16,
    pub layout_per_stream: u64,
}

impl UvcProbeCommit {
    /// Builds a clean probe/commit proposal for `(format_index, frame)`.
    pub fn for_mode(
        format_index: u8,
        frame: &UvcFrameDesc,
        max_payload_transfer_size: u32,
        clock_frequency: u32,
    ) -> Self {
        Self {
            bm_hint: 0x0001, // dwFrameInterval fixed
            format_index,
            frame_index: frame.frame_index,
            frame_interval_100ns: frame.default_interval_100ns,
            max_video_frame_size: frame.max_frame_bytes,
            max_payload_transfer_size,
            clock_frequency,
            framing_info: 0x03, // FID + EOF required
            ..Self::default()
        }
    }

    /// Encodes the Probe/Commit control payload in canonical little-endian UVC wire format into
    /// `dst` and returns the written byte count (`34` for UVC 1.1, `48` for UVC 1.5).
    pub fn encode_into(
        self,
        version: UvcVersion,
        dst: &mut [u8; UVC_15_PROBE_COMMIT_LEN],
    ) -> usize {
        let len = version.probe_commit_len();
        dst[..len].fill(0);
        dst[0..2].copy_from_slice(&self.bm_hint.to_le_bytes());
        dst[2] = self.format_index;
        dst[3] = self.frame_index;
        dst[4..8].copy_from_slice(&self.frame_interval_100ns.to_le_bytes());
        dst[8..10].copy_from_slice(&self.key_frame_rate.to_le_bytes());
        dst[10..12].copy_from_slice(&self.p_frame_rate.to_le_bytes());
        dst[12..14].copy_from_slice(&self.comp_quality.to_le_bytes());
        dst[14..16].copy_from_slice(&self.comp_window_size.to_le_bytes());
        dst[16..18].copy_from_slice(&self.delay_ms.to_le_bytes());
        dst[18..22].copy_from_slice(&self.max_video_frame_size.to_le_bytes());
        dst[22..26].copy_from_slice(&self.max_payload_transfer_size.to_le_bytes());
        dst[26..30].copy_from_slice(&self.clock_frequency.to_le_bytes());
        dst[30] = self.framing_info;
        dst[31] = self.preferred_version;
        dst[32] = self.min_version;
        dst[33] = self.max_version;
        if version == UvcVersion::V1_5 {
            dst[34] = self.usage;
            dst[35] = self.bit_depth_luma;
            dst[36] = self.settings;
            dst[37] = self.max_number_of_ref_frames_plus1;
            dst[38..40].copy_from_slice(&self.rate_control_modes.to_le_bytes());
            dst[40..48].copy_from_slice(&self.layout_per_stream.to_le_bytes());
        }
        len
    }

    /// Encodes the Probe/Commit control payload in canonical little-endian UVC wire format.
    pub fn encode(self, version: UvcVersion) -> Vec<u8> {
        let mut buf = [0u8; UVC_15_PROBE_COMMIT_LEN];
        let len = self.encode_into(version, &mut buf);
        buf[..len].to_vec()
    }

    /// Decodes and validates a Probe/Commit control payload for `version`.
    pub fn decode(raw: &[u8], version: UvcVersion) -> Result<Self, UvcError> {
        let expected = version.probe_commit_len();
        if raw.len() != expected {
            return Err(UvcError::InvalidControlPayload(
                "probe/commit length mismatches UVC version",
            ));
        }
        let format_index = raw[2];
        let frame_index = raw[3];
        let max_video_frame_size = u32::from_le_bytes([raw[18], raw[19], raw[20], raw[21]]);
        if format_index == 0 || frame_index == 0 {
            return Err(UvcError::InvalidControlPayload(
                "probe/commit selected zero format or frame index",
            ));
        }
        if max_video_frame_size == 0 || (max_video_frame_size as usize) > UVC_MAX_FRAME_BYTES {
            return Err(UvcError::InvalidControlPayload(
                "probe/commit max_video_frame_size out of bounds",
            ));
        }
        let mut out = Self {
            bm_hint: u16::from_le_bytes([raw[0], raw[1]]),
            format_index,
            frame_index,
            frame_interval_100ns: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            key_frame_rate: u16::from_le_bytes([raw[8], raw[9]]),
            p_frame_rate: u16::from_le_bytes([raw[10], raw[11]]),
            comp_quality: u16::from_le_bytes([raw[12], raw[13]]),
            comp_window_size: u16::from_le_bytes([raw[14], raw[15]]),
            delay_ms: u16::from_le_bytes([raw[16], raw[17]]),
            max_video_frame_size,
            max_payload_transfer_size: u32::from_le_bytes([raw[22], raw[23], raw[24], raw[25]]),
            clock_frequency: u32::from_le_bytes([raw[26], raw[27], raw[28], raw[29]]),
            framing_info: raw[30],
            preferred_version: raw[31],
            min_version: raw[32],
            max_version: raw[33],
            ..Self::default()
        };
        if version == UvcVersion::V1_5 {
            out.usage = raw[34];
            out.bit_depth_luma = raw[35];
            out.settings = raw[36];
            out.max_number_of_ref_frames_plus1 = raw[37];
            out.rate_control_modes = u16::from_le_bytes([raw[38], raw[39]]);
            out.layout_per_stream = u64::from_le_bytes([
                raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
            ]);
        }
        Ok(out)
    }

    /// Builds the 8-byte USB EP0 `SETUP` packet for `VS_PROBE_CONTROL` / `VS_COMMIT_CONTROL`.
    pub fn setup_packet(
        control: UvcVsControl,
        b_request: u8,
        vs_interface: u8,
        version: UvcVersion,
    ) -> [u8; 8] {
        let bm_request_type = if b_request == UVC_REQ_SET_CUR {
            0x21
        } else {
            0xA1
        };
        let w_value = u16::from(control.selector()) << 8;
        let w_index = u16::from(vs_interface);
        let w_length = version.probe_commit_len() as u16;
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        let len = w_length.to_le_bytes();
        [
            bm_request_type,
            b_request,
            val[0],
            val[1],
            idx[0],
            idx[1],
            len[0],
            len[1],
        ]
    }
}

/// Decoded UVC streaming payload packet header (UVC 1.1 / 1.5 §2.4.3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvcPayloadHeader {
    pub header_len: u8,
    pub fid: bool,
    pub eof: bool,
    pub err: bool,
    pub sti: bool,
    pub eoh: bool,
    pub pts: Option<u32>,
    pub scr_stc: Option<u32>,
    pub scr_sof: Option<u16>,
}

/// Parses one UVC streaming payload packet into its validated header and payload slice.
pub fn parse_uvc_payload_packet(packet: &[u8]) -> Result<(UvcPayloadHeader, &[u8]), UvcError> {
    if packet.len() < 2 {
        return Err(UvcError::TruncatedPayloadHeader);
    }
    let header_len = usize::from(packet[0]);
    let info = packet[1];
    let has_pts = (info & UVC_HDR_PTS) != 0;
    let has_scr = (info & UVC_HDR_SCR) != 0;
    let min_len = 2 + if has_pts { 4 } else { 0 } + if has_scr { 6 } else { 0 };
    if header_len < min_len || header_len > packet.len() {
        return Err(UvcError::PayloadHeaderLengthInvalid);
    }
    let mut off = 2usize;
    let pts = if has_pts {
        let v = u32::from_le_bytes([
            packet[off],
            packet[off + 1],
            packet[off + 2],
            packet[off + 3],
        ]);
        off += 4;
        Some(v)
    } else {
        None
    };
    let (scr_stc, scr_sof) = if has_scr {
        let stc = u32::from_le_bytes([
            packet[off],
            packet[off + 1],
            packet[off + 2],
            packet[off + 3],
        ]);
        let sof = u16::from_le_bytes([packet[off + 4], packet[off + 5]]);
        (Some(stc), Some(sof))
    } else {
        (None, None)
    };
    let hdr = UvcPayloadHeader {
        header_len: packet[0],
        fid: (info & UVC_HDR_FID) != 0,
        eof: (info & UVC_HDR_EOF) != 0,
        err: (info & UVC_HDR_ERR) != 0,
        sti: (info & UVC_HDR_STI) != 0,
        eoh: (info & UVC_HDR_EOH) != 0,
        pts,
        scr_stc,
        scr_sof,
    };
    Ok((hdr, &packet[header_len..]))
}

/// One complete, validated video frame reassembled from UVC payload packets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledFrame {
    pub seq: u64,
    pub format: UvcPixelFormat,
    pub width: u16,
    pub height: u16,
    pub pts: Option<u32>,
    pub scr_stc: Option<u32>,
    pub scr_sof: Option<u16>,
    pub data: Vec<u8>,
}

/// Bounded streaming UVC frame reassembler tracking FID toggling, EOF, ERR, PTS/SCR,
/// format framing invariants, and strict per-frame byte limits.
#[derive(Clone, Debug)]
pub struct UvcFrameReassembler {
    format: UvcPixelFormat,
    width: u16,
    height: u16,
    max_frame_bytes: usize,
    current_fid: Option<bool>,
    awaiting_new_frame: bool,
    buf: Vec<u8>,
    pts: Option<u32>,
    scr_stc: Option<u32>,
    scr_sof: Option<u16>,
    pub frames_completed: u64,
    pub dropped_frames: u64,
    pub err_packets: u64,
    pub fid_desyncs: u64,
    pub oversized_drops: u64,
}

impl UvcFrameReassembler {
    pub fn new(
        format: UvcPixelFormat,
        width: u16,
        height: u16,
        max_frame_bytes: usize,
    ) -> Result<Self, UvcError> {
        if width == 0
            || height == 0
            || width > UVC_MAX_WIDTH
            || height > UVC_MAX_HEIGHT
            || max_frame_bytes == 0
            || max_frame_bytes > UVC_MAX_FRAME_BYTES
        {
            return Err(UvcError::MalformedDescriptor(
                "invalid reassembler geometry or frame cap",
            ));
        }
        if let Some(exact) = format.fixed_frame_bytes(width, height)
            && exact > max_frame_bytes
        {
            return Err(UvcError::FrameSizeExceeded {
                received: exact,
                limit: max_frame_bytes,
            });
        }
        Ok(Self {
            format,
            width,
            height,
            max_frame_bytes,
            current_fid: None,
            awaiting_new_frame: true,
            buf: Vec::new(),
            pts: None,
            scr_stc: None,
            scr_sof: None,
            frames_completed: 0,
            dropped_frames: 0,
            err_packets: 0,
            fid_desyncs: 0,
            oversized_drops: 0,
        })
    }

    pub fn reset(&mut self) {
        self.current_fid = None;
        self.awaiting_new_frame = true;
        self.clear_frame_state();
    }

    pub fn buffered_bytes(&self) -> usize {
        self.buf.len()
    }

    fn clear_frame_state(&mut self) {
        self.buf.clear();
        self.pts = None;
        self.scr_stc = None;
        self.scr_sof = None;
    }

    fn abort_partial(&mut self) {
        if !self.buf.is_empty() {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        }
        self.clear_frame_state();
    }

    /// Returns a cleared buffer into the reassembler so the next frame avoids heap reallocation.
    pub fn recycle_buffer(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        if buf.capacity() > self.buf.capacity() {
            self.buf = buf;
        }
    }

    /// Reclaims a previously assembled frame's backing buffer for reuse by subsequent frames.
    pub fn recycle_frame(&mut self, frame: AssembledFrame) {
        self.recycle_buffer(frame.data);
    }

    fn push_packet_inner(&mut self, packet: &[u8]) -> Result<bool, UvcError> {
        let (hdr, payload) = match parse_uvc_payload_packet(packet) {
            Ok(v) => v,
            Err(err) => {
                self.abort_partial();
                self.current_fid = None;
                self.awaiting_new_frame = true;
                return Err(err);
            }
        };

        if hdr.err {
            self.err_packets = self.err_packets.saturating_add(1);
            self.abort_partial();
            self.current_fid = None;
            self.awaiting_new_frame = true;
            return Err(UvcError::StreamErrorBitSet);
        }

        if self.awaiting_new_frame {
            if self.current_fid == Some(hdr.fid) {
                self.fid_desyncs = self.fid_desyncs.saturating_add(1);
                return Err(UvcError::FidDesync);
            }
            self.current_fid = Some(hdr.fid);
            self.awaiting_new_frame = false;
            self.buf.clear();
            let target_cap = self
                .format
                .fixed_frame_bytes(self.width, self.height)
                .unwrap_or_else(|| self.max_frame_bytes.min(64 * 1024))
                .min(self.max_frame_bytes);
            if self.buf.capacity() < target_cap {
                self.buf.reserve_exact(target_cap);
            }
            self.pts = hdr.pts;
            self.scr_stc = hdr.scr_stc;
            self.scr_sof = hdr.scr_sof;
        } else if self.current_fid != Some(hdr.fid) {
            // Premature FID toggle before EOF: drop partial frame and fail closed so caller/watchdog
            // observes the exact desync; reset `current_fid` so the next clean frame can resync.
            self.fid_desyncs = self.fid_desyncs.saturating_add(1);
            self.abort_partial();
            self.current_fid = None;
            self.awaiting_new_frame = true;
            return Err(UvcError::FidDesync);
        } else {
            if self.pts.is_none() {
                self.pts = hdr.pts;
            }
            if self.scr_stc.is_none() {
                self.scr_stc = hdr.scr_stc;
                self.scr_sof = hdr.scr_sof;
            }
        }

        let next_len =
            self.buf
                .len()
                .checked_add(payload.len())
                .ok_or(UvcError::FrameSizeExceeded {
                    received: usize::MAX,
                    limit: self.max_frame_bytes,
                })?;
        if next_len > self.max_frame_bytes {
            self.oversized_drops = self.oversized_drops.saturating_add(1);
            self.abort_partial();
            self.current_fid = None;
            self.awaiting_new_frame = true;
            return Err(UvcError::FrameSizeExceeded {
                received: next_len,
                limit: self.max_frame_bytes,
            });
        }
        self.buf.extend_from_slice(payload);

        if !hdr.eof {
            return Ok(false);
        }

        self.awaiting_new_frame = true;
        if self.buf.is_empty() {
            return Ok(false);
        }

        match self.format {
            UvcPixelFormat::Yuy2 => {
                let expected = self
                    .format
                    .fixed_frame_bytes(self.width, self.height)
                    .unwrap_or(0);
                if self.buf.len() != expected {
                    self.clear_frame_state();
                    self.dropped_frames = self.dropped_frames.saturating_add(1);
                    return Err(UvcError::InvalidFramePayload(
                        "YUY2 frame length mismatches negotiated width*height*2",
                    ));
                }
            }
            UvcPixelFormat::Mjpeg => {
                let len = self.buf.len();
                if len < 4
                    || self.buf[0] != 0xFF
                    || self.buf[1] != 0xD8
                    || self.buf[len - 2] != 0xFF
                    || self.buf[len - 1] != 0xD9
                {
                    self.clear_frame_state();
                    self.dropped_frames = self.dropped_frames.saturating_add(1);
                    return Err(UvcError::InvalidFramePayload(
                        "MJPEG frame missing valid SOI/EOI markers",
                    ));
                }
            }
        }

        self.frames_completed = self.frames_completed.saturating_add(1);
        Ok(true)
    }

    fn take_completed_frame(&mut self) -> AssembledFrame {
        AssembledFrame {
            seq: self.frames_completed,
            format: self.format,
            width: self.width,
            height: self.height,
            pts: self.pts.take(),
            scr_stc: self.scr_stc.take(),
            scr_sof: self.scr_sof.take(),
            data: core::mem::take(&mut self.buf),
        }
    }

    /// Consumes one UVC payload packet and emits a complete validated [`AssembledFrame`] on EOF.
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<Option<AssembledFrame>, UvcError> {
        if !self.push_packet_inner(packet)? {
            return Ok(None);
        }
        Ok(Some(self.take_completed_frame()))
    }

    /// Consumes one UVC payload packet and publishes any completed frame directly into `pool`,
    /// recycling the pool slot's previous buffer back into this reassembler for zero-alloc streaming.
    pub fn push_packet_into_pool(
        &mut self,
        packet: &[u8],
        pool: &mut FrameLeasePool,
        owner_driver_id: u64,
        owner_client_id: u64,
    ) -> Result<Option<FrameLease>, UvcError> {
        if !self.push_packet_inner(packet)? {
            return Ok(None);
        }
        if self.buf.len() > pool.max_frame_bytes {
            let received = self.buf.len();
            self.clear_frame_state();
            return Err(UvcError::FrameSizeExceeded {
                received,
                limit: pool.max_frame_bytes,
            });
        }
        if !pool.has_free_slot() {
            pool.exhaustion_drops = pool.exhaustion_drops.saturating_add(1);
            self.clear_frame_state();
            return Err(UvcError::LeasePoolExhausted);
        }
        let frame = self.take_completed_frame();
        let (lease, old_buf) =
            pool.acquire_and_publish_reusing(owner_driver_id, owner_client_id, frame)?;
        self.recycle_buffer(old_buf);
        Ok(Some(lease))
    }
}

/// Generation-tagged handle to one leased camera frame slot inside [`FrameLeasePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameLeaseId(pub u64);

impl FrameLeaseId {
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(((generation as u64) << 16) | (slot as u64))
    }

    pub const fn slot(self) -> usize {
        (self.0 & 0xFFFF) as usize
    }

    pub const fn generation(self) -> u32 {
        (self.0 >> 16) as u32
    }
}

/// Metadata attached to one leased camera frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMetadata {
    pub seq: u64,
    pub format: UvcPixelFormat,
    pub width: u16,
    pub height: u16,
    pub byte_len: usize,
    pub pts: Option<u32>,
    pub scr_stc: Option<u32>,
    pub scr_sof: Option<u16>,
    pub owner_driver_id: u64,
    pub owner_client_id: u64,
}

/// Explicit consumer lease handle returned when a camera frame is published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameLease {
    pub id: FrameLeaseId,
    pub meta: FrameMetadata,
}

#[derive(Clone, Debug)]
struct LeaseSlot {
    generation: u32,
    active: bool,
    meta: Option<FrameMetadata>,
    bytes: Vec<u8>,
}

/// Bounded zero-`unsafe` camera frame lease pool with generation-tagged handles, explicit release,
/// zero-leak accounting, and immediate revocation on USB disconnect or driver/client death.
#[derive(Clone, Debug)]
pub struct FrameLeasePool {
    slots: Vec<LeaseSlot>,
    max_frame_bytes: usize,
    next_gen: u32,
    total_published: u64,
    total_released: u64,
    total_revoked: u64,
    exhaustion_drops: u64,
}

impl FrameLeasePool {
    pub fn new(slot_count: usize, max_frame_bytes: usize) -> Result<Self, UvcError> {
        if !(1..=UVC_MAX_LEASE_SLOTS).contains(&slot_count)
            || max_frame_bytes == 0
            || max_frame_bytes > UVC_MAX_FRAME_BYTES
        {
            return Err(UvcError::MalformedDescriptor(
                "invalid camera frame lease pool configuration",
            ));
        }
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(LeaseSlot {
                generation: 0,
                active: false,
                meta: None,
                bytes: Vec::new(),
            });
        }
        Ok(Self {
            slots,
            max_frame_bytes,
            next_gen: 1,
            total_published: 0,
            total_released: 0,
            total_revoked: 0,
            exhaustion_drops: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub const fn max_frame_bytes(&self) -> usize {
        self.max_frame_bytes
    }

    pub fn active_leases(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    pub fn active_leases_for_driver(&self, driver_id: u64) -> usize {
        self.slots
            .iter()
            .filter(|s| s.active && s.meta.is_some_and(|m| m.owner_driver_id == driver_id))
            .count()
    }

    pub fn active_leases_for_client(&self, client_id: u64) -> usize {
        self.slots
            .iter()
            .filter(|s| s.active && s.meta.is_some_and(|m| m.owner_client_id == client_id))
            .count()
    }

    pub fn active_bytes(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.active)
            .map(|s| s.bytes.len())
            .sum()
    }

    pub const fn total_published(&self) -> u64 {
        self.total_published
    }

    pub const fn total_released(&self) -> u64 {
        self.total_released
    }

    pub const fn total_revoked(&self) -> u64 {
        self.total_revoked
    }

    pub const fn exhaustion_drops(&self) -> u64 {
        self.exhaustion_drops
    }

    fn has_free_slot(&self) -> bool {
        self.slots.iter().any(|s| !s.active)
    }

    /// Publishes an assembled frame into a free slot, issuing a generation-tagged [`FrameLease`]
    /// and returning the slot's previously held buffer for zero-allocation caller recycling.
    pub fn acquire_and_publish_reusing(
        &mut self,
        owner_driver_id: u64,
        owner_client_id: u64,
        frame: AssembledFrame,
    ) -> Result<(FrameLease, Vec<u8>), UvcError> {
        if frame.data.len() > self.max_frame_bytes {
            return Err(UvcError::FrameSizeExceeded {
                received: frame.data.len(),
                limit: self.max_frame_bytes,
            });
        }
        let Some((idx, slot)) = self.slots.iter_mut().enumerate().find(|(_, s)| !s.active) else {
            self.exhaustion_drops = self.exhaustion_drops.saturating_add(1);
            return Err(UvcError::LeasePoolExhausted);
        };
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let meta = FrameMetadata {
            seq: frame.seq,
            format: frame.format,
            width: frame.width,
            height: frame.height,
            byte_len: frame.data.len(),
            pts: frame.pts,
            scr_stc: frame.scr_stc,
            scr_sof: frame.scr_sof,
            owner_driver_id,
            owner_client_id,
        };
        slot.generation = generation;
        slot.active = true;
        slot.meta = Some(meta);
        let mut previous = core::mem::replace(&mut slot.bytes, frame.data);
        previous.clear();
        self.total_published = self.total_published.saturating_add(1);
        Ok((
            FrameLease {
                id: FrameLeaseId::new(idx as u16, generation),
                meta,
            },
            previous,
        ))
    }

    /// Publishes an assembled frame into a free slot and issues a generation-tagged [`FrameLease`].
    pub fn acquire_and_publish(
        &mut self,
        owner_driver_id: u64,
        owner_client_id: u64,
        frame: AssembledFrame,
    ) -> Result<FrameLease, UvcError> {
        self.acquire_and_publish_reusing(owner_driver_id, owner_client_id, frame)
            .map(|(lease, _)| lease)
    }

    /// Reads the frame metadata and payload bytes for a currently live lease handle.
    pub fn read(&self, id: FrameLeaseId) -> Result<(&FrameMetadata, &[u8]), UvcError> {
        let slot_idx = id.slot();
        let generation = id.generation();
        if generation == 0 || slot_idx >= self.slots.len() {
            return Err(UvcError::LeaseRevoked);
        }
        let slot = &self.slots[slot_idx];
        if !slot.active || slot.generation != generation {
            return Err(UvcError::LeaseRevoked);
        }
        let meta = slot.meta.as_ref().ok_or(UvcError::LeaseRevoked)?;
        Ok((meta, slot.bytes.as_slice()))
    }

    /// Explicitly releases a consumer's live lease and reclaims its buffer slot immediately.
    pub fn release(&mut self, id: FrameLeaseId) -> Result<(), UvcError> {
        let slot_idx = id.slot();
        let generation = id.generation();
        if generation == 0 || slot_idx >= self.slots.len() {
            return Err(UvcError::LeaseRevoked);
        }
        let slot = &mut self.slots[slot_idx];
        if !slot.active || slot.generation != generation {
            return Err(UvcError::LeaseRevoked);
        }
        slot.active = false;
        slot.meta = None;
        slot.bytes.clear();
        self.total_released = self.total_released.saturating_add(1);
        Ok(())
    }

    /// Revokes every lease produced by `driver_id` (called on Ring-3 driver exit/fault/watchdog).
    pub fn revoke_driver(&mut self, driver_id: u64) -> usize {
        self.revoke_where(|m| m.owner_driver_id == driver_id)
    }

    /// Revokes every lease held by `client_id` (called on consumer process exit/crash).
    pub fn revoke_client(&mut self, client_id: u64) -> usize {
        self.revoke_where(|m| m.owner_client_id == client_id)
    }

    /// Revokes every active lease in the pool (called on USB hot-disconnect).
    pub fn revoke_all(&mut self) -> usize {
        self.revoke_where(|_| true)
    }

    fn revoke_where(&mut self, predicate: impl Fn(&FrameMetadata) -> bool) -> usize {
        let mut count = 0usize;
        for slot in &mut self.slots {
            if slot.active && slot.meta.as_ref().is_some_and(&predicate) {
                slot.active = false;
                slot.meta = None;
                slot.bytes.clear();
                self.total_revoked = self.total_revoked.saturating_add(1);
                count += 1;
            }
        }
        count
    }
}

/// Mediated kernel <-> Ring-3 USB interface transport matching `DRV_OP_USB_*` syscalls.
pub trait MediatedUsbHost {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64>;
    fn usb_control(
        &mut self,
        handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64>;
    fn usb_bulk_in(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64>;
    fn usb_reset_ep(&mut self, handle: GrantHandle, ep_addr: u8) -> Result<(), i64>;
}

/// Deterministic recorded-transfer replay fixture envelope (`CRNUVC01`).
pub const UVC_REPLAY_MAGIC: &[u8; 8] = b"CRNUVC01";
pub const UVC_REPLAY_VERSION: u32 = 1;
pub const UVC_REPLAY_MAX_BYTES: usize = 512 * 1024;
pub const UVC_REPLAY_MAX_STEPS: usize = 2048;

/// Computes deterministic 64-bit FNV-1a checksum over a reassembled camera frame.
pub fn frame_fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Self-contained, CRC32-verified recorded USB-UVC transfer fixture (`CRNUVC01`) replayable
/// bit-for-bit behind trusted `xhci.rs` and isolated Ring-3 `UvcCameraDriver`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UvcReplayRecording {
    pub vendor_id: u16,
    pub product_id: u16,
    pub raw_config_desc: Vec<u8>,
    pub steps: Vec<UvcReplayStep>,
}

impl UvcReplayRecording {
    /// Encodes a validated UVC configuration descriptor and transfer sequence into `CRNUVC01`.
    pub fn encode(&self) -> Result<Vec<u8>, UvcError> {
        let _ = parse_uvc_config(&self.raw_config_desc)?;
        if self.steps.len() > UVC_REPLAY_MAX_STEPS {
            return Err(UvcError::MalformedDescriptor(
                "replay recording exceeds max steps",
            ));
        }
        let mut out = Vec::with_capacity(28 + self.raw_config_desc.len() + self.steps.len() * 16);
        out.extend_from_slice(UVC_REPLAY_MAGIC);
        out.extend_from_slice(&UVC_REPLAY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.vendor_id.to_le_bytes());
        out.extend_from_slice(&self.product_id.to_le_bytes());
        out.extend_from_slice(&(self.raw_config_desc.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.steps.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.raw_config_desc);
        for step in &self.steps {
            match step {
                UvcReplayStep::Packet(pkt) => {
                    if pkt.len() > USB_MAX_BULK_LEN {
                        return Err(UvcError::MalformedDescriptor(
                            "replay packet exceeds USB_MAX_BULK_LEN",
                        ));
                    }
                    out.push(1);
                    out.extend_from_slice(&(pkt.len() as u16).to_le_bytes());
                    out.extend_from_slice(pkt);
                }
                UvcReplayStep::Disconnect => out.push(2),
                UvcReplayStep::Stall => out.push(3),
                UvcReplayStep::Timeout => out.push(4),
                UvcReplayStep::ControlStall => out.push(5),
            }
            if out.len() + 4 > UVC_REPLAY_MAX_BYTES {
                return Err(UvcError::MalformedDescriptor(
                    "replay recording exceeds size limit",
                ));
            }
        }
        let crc = crate::block_volume::crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes and verifies a CRC32-protected `CRNUVC01` recorded-transfer fixture fail-closed.
    pub fn decode(raw: &[u8]) -> Result<Self, UvcError> {
        if raw.len() < 28 || raw.len() > UVC_REPLAY_MAX_BYTES {
            return Err(UvcError::MalformedDescriptor(
                "replay recording length out of bounds",
            ));
        }
        let body = &raw[..raw.len() - 4];
        let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crate::block_volume::crc32_ieee(body) != want_crc {
            return Err(UvcError::MalformedDescriptor(
                "replay recording CRC32 mismatch",
            ));
        }
        if &body[0..8] != UVC_REPLAY_MAGIC {
            return Err(UvcError::MalformedDescriptor(
                "replay recording magic mismatch",
            ));
        }
        let version = u32::from_le_bytes(body[8..12].try_into().unwrap());
        if version != UVC_REPLAY_VERSION {
            return Err(UvcError::MalformedDescriptor(
                "unsupported replay recording version",
            ));
        }
        let vendor_id = u16::from_le_bytes(body[12..14].try_into().unwrap());
        let product_id = u16::from_le_bytes(body[14..16].try_into().unwrap());
        let cfg_len = usize::from(u16::from_le_bytes(body[16..18].try_into().unwrap()));
        let reserved = u16::from_le_bytes(body[18..20].try_into().unwrap());
        if reserved != 0 {
            return Err(UvcError::MalformedDescriptor(
                "non-zero reserved replay header field",
            ));
        }
        let step_count = u32::from_le_bytes(body[20..24].try_into().unwrap()) as usize;
        if step_count > UVC_REPLAY_MAX_STEPS {
            return Err(UvcError::MalformedDescriptor(
                "replay recording step count exceeds limit",
            ));
        }
        let mut pos = 24usize;
        let cfg_end = pos
            .checked_add(cfg_len)
            .filter(|&e| e <= body.len())
            .ok_or(UvcError::MalformedDescriptor(
                "truncated replay config descriptor",
            ))?;
        let raw_config_desc = body[pos..cfg_end].to_vec();
        let _ = parse_uvc_config(&raw_config_desc)?;
        pos = cfg_end;

        let mut steps = Vec::with_capacity(step_count);
        for _ in 0..step_count {
            let tag = *body
                .get(pos)
                .ok_or(UvcError::MalformedDescriptor("truncated replay step tag"))?;
            pos += 1;
            match tag {
                1 => {
                    if pos + 2 > body.len() {
                        return Err(UvcError::MalformedDescriptor(
                            "truncated replay packet length",
                        ));
                    }
                    let plen = usize::from(u16::from_le_bytes([body[pos], body[pos + 1]]));
                    pos += 2;
                    if plen > USB_MAX_BULK_LEN || pos + plen > body.len() {
                        return Err(UvcError::MalformedDescriptor(
                            "invalid replay packet length",
                        ));
                    }
                    steps.push(UvcReplayStep::Packet(body[pos..pos + plen].to_vec()));
                    pos += plen;
                }
                2 => steps.push(UvcReplayStep::Disconnect),
                3 => steps.push(UvcReplayStep::Stall),
                4 => steps.push(UvcReplayStep::Timeout),
                5 => steps.push(UvcReplayStep::ControlStall),
                _ => {
                    return Err(UvcError::MalformedDescriptor("unknown replay step tag"));
                }
            }
        }
        if pos != body.len() {
            return Err(UvcError::MalformedDescriptor(
                "trailing bytes in replay recording",
            ));
        }
        Ok(Self {
            vendor_id,
            product_id,
            raw_config_desc,
            steps,
        })
    }
}

/// One deterministic step in a recorded UVC transfer replay script.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UvcReplayStep {
    Packet(Vec<u8>),
    Disconnect,
    Stall,
    Timeout,
    ControlStall,
}

/// Deterministic recorded-transfer UVC replay device enforcing the real `driver_sdk::GrantTable`
/// and `validate_usb_control_setup` security boundary.
#[derive(Clone, Debug)]
pub struct UvcReplayDevice {
    pub vendor_id: u16,
    pub product_id: u16,
    pub instance_id: u64,
    pub device_iface_count: u8,
    pub raw_config_desc: Vec<u8>,
    pub parsed_uvc: UvcDeviceDescriptor,
    pub grants: GrantTable,
    pub connected: bool,
    pub endpoint_halted: bool,
    pub negotiated_probe: Option<UvcProbeCommit>,
    pub committed: Option<UvcProbeCommit>,
    steps: VecDeque<UvcReplayStep>,
    control_stall_next: bool,
    pub control_transfers: u64,
    pub bulk_in_transfers: u64,
    pub ep_resets: u64,
    pub disconnects: u64,
    pub stalls: u64,
    pub timeouts: u64,
    pub quiesce_calls: u64,
}

impl UvcReplayDevice {
    /// Constructs a replay camera from a real USB configuration descriptor and mints an isolated
    /// `GrantTable` strictly scoped to the camera's VideoStreaming interface.
    pub fn new(
        vendor_id: u16,
        product_id: u16,
        instance_id: u64,
        raw_config_desc: Vec<u8>,
    ) -> Result<(Self, GrantHandle, DriverManifest), UvcError> {
        let parsed_uvc = parse_uvc_config(&raw_config_desc)?;
        let device_iface_count = raw_config_desc[4];
        let manifest = DriverManifest {
            name: String::from("uvc-camera"),
            abi_version: crate::driver_sdk::DRIVER_ABI_VERSION,
            revision: 1,
            rollback_revision: None,
            source_sha256: Some([0x31; 32]),
            elf_sha256: [0x42; 32],
            device: DeviceMatch::UsbInterface {
                vendor_id,
                product_id,
                interface: parsed_uvc.vs_interface,
            },
            capabilities: vec![DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface: parsed_uvc.vs_interface,
                allow_control: true,
                allow_bulk: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::Service,
        };
        let grants =
            GrantTable::from_manifest_with_usb_resolver(&manifest, false, |v, p, iface| {
                if v == vendor_id && p == product_id && iface == parsed_uvc.vs_interface {
                    resolve_unique_usb_instance([instance_id]).map_err(String::from)
                } else {
                    Ok(None)
                }
            })
            .map_err(UvcError::DriverFault)?;
        let handle = GrantHandle::new(0, 1);
        let dev = Self {
            vendor_id,
            product_id,
            instance_id,
            device_iface_count,
            raw_config_desc,
            parsed_uvc,
            grants,
            connected: true,
            endpoint_halted: false,
            negotiated_probe: None,
            committed: None,
            steps: VecDeque::new(),
            control_stall_next: false,
            control_transfers: 0,
            bulk_in_transfers: 0,
            ep_resets: 0,
            disconnects: 0,
            stalls: 0,
            timeouts: 0,
            quiesce_calls: 0,
        };
        Ok((dev, handle, manifest))
    }

    /// Builds a kernel-mediated replay camera directly from a validated [`UvcReplayRecording`].
    pub fn from_recording(instance_id: u64, rec: UvcReplayRecording) -> Result<Self, UvcError> {
        let (mut dev, _, _) = Self::new(
            rec.vendor_id,
            rec.product_id,
            instance_id,
            rec.raw_config_desc,
        )?;
        dev.enqueue_steps(rec.steps);
        Ok(dev)
    }

    pub fn enqueue_step(&mut self, step: UvcReplayStep) {
        self.steps.push_back(step);
    }

    pub fn enqueue_steps(&mut self, steps: impl IntoIterator<Item = UvcReplayStep>) {
        self.steps.extend(steps);
    }

    pub fn enqueue_packets(&mut self, packets: impl IntoIterator<Item = Vec<u8>>) {
        for pkt in packets {
            self.steps.push_back(UvcReplayStep::Packet(pkt));
        }
    }

    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    /// Quiesces the replay endpoint state without mutating caller-owned kernel grant tables.
    pub fn quiesce_endpoint(&mut self) {
        self.quiesce_calls = self.quiesce_calls.saturating_add(1);
        self.endpoint_halted = false;
        self.committed = None;
    }

    /// Re-attaches the replay camera on a fresh monotonic `instance_id` with new transfer steps.
    pub fn reconnect_with_steps(&mut self, new_instance_id: u64, steps: Vec<UvcReplayStep>) {
        self.instance_id = new_instance_id;
        self.connected = true;
        self.endpoint_halted = false;
        self.control_stall_next = false;
        self.negotiated_probe = None;
        self.committed = None;
        self.steps.clear();
        self.steps.extend(steps);
    }

    /// Returns the mediated [`UsbInterfaceDesc`] for `iface` when connected.
    pub fn desc_for_iface(&self, iface: u8) -> Result<UsbInterfaceDesc, i64> {
        if !self.connected || iface != self.parsed_uvc.vs_interface {
            return Err(ENODEV);
        }
        let mut endpoints = Vec::with_capacity(self.parsed_uvc.endpoints.len());
        for e in &self.parsed_uvc.endpoints {
            endpoints.push(UsbEndpointDesc {
                ep_addr: e.ep_addr,
                attrs: match e.mode {
                    UvcTransferMode::Bulk => 2,
                    UvcTransferMode::Isochronous => 1,
                },
                mps: e.max_packet_size,
                burst: 0,
                interval: 0,
            });
        }
        Ok(UsbInterfaceDesc {
            vendor_id: self.vendor_id,
            product_id: self.product_id,
            interface: iface,
            class: USB_CLASS_VIDEO,
            subclass: UVC_SUBCLASS_STREAMING,
            protocol: match self.parsed_uvc.version {
                UvcVersion::V1_1 => UVC_PROTO_11,
                UvcVersion::V1_5 => UVC_PROTO_15,
            },
            speed: 3, // High-Speed
            device_interface_count: self.device_iface_count,
            endpoints,
        })
    }

    /// Executes a scope-validated mediated EP0 control transfer for `iface` without requiring
    /// caller-side UVC logic duplication in `xhci.rs`.
    pub fn control_for_iface(
        &mut self,
        iface: u8,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        if !self.connected {
            return Err(ENODEV);
        }
        let mut ep_stack = [0u8; 16];
        let mut ep_overflow = Vec::new();
        let stack_len = self.collect_endpoint_addrs(&mut ep_stack, &mut ep_overflow);
        let eps: &[u8] = if ep_overflow.is_empty() {
            &ep_stack[..stack_len]
        } else {
            ep_overflow.as_slice()
        };
        let validated = validate_usb_control_setup(setup, iface, eps, self.device_iface_count)?;
        if validated.dir_in {
            if data_in.len() < validated.w_length {
                return Err(EINVAL);
            }
        } else if data_out.len() != validated.w_length {
            return Err(EINVAL);
        }
        if self.control_stall_next {
            self.control_stall_next = false;
            self.stalls = self.stalls.saturating_add(1);
            return Err(EIO);
        }
        self.control_transfers = self.control_transfers.saturating_add(1);

        let bm_req = setup[0];
        let b_req = setup[1];
        let w_val = u16::from_le_bytes([setup[2], setup[3]]);

        // Standard GET_DESCRIPTOR(CONFIGURATION)
        if bm_req == 0x80 && b_req == 6 && (w_val >> 8) == DESC_TYPE_CONFIG as u16 {
            let n = self.raw_config_desc.len().min(validated.w_length);
            data_in[..n].copy_from_slice(&self.raw_config_desc[..n]);
            return Ok(n);
        }

        // UVC Class VideoStreaming Probe/Commit controls
        let cs = (w_val >> 8) as u8;
        let version = self.parsed_uvc.version;
        if bm_req == 0x21 && b_req == UVC_REQ_SET_CUR {
            let parsed = UvcProbeCommit::decode(data_out, version).map_err(|_| EIO)?;
            let fmt = self
                .parsed_uvc
                .formats
                .iter()
                .find(|f| f.format_index == parsed.format_index)
                .ok_or(EIO)?;
            let frame = fmt
                .frames
                .iter()
                .find(|fr| fr.frame_index == parsed.frame_index)
                .ok_or(EIO)?;
            let ep = self.parsed_uvc.preferred_endpoint().ok_or(EIO)?;
            let settled = UvcProbeCommit {
                max_video_frame_size: frame.max_frame_bytes,
                max_payload_transfer_size: u32::from(ep.max_packet_size).max(
                    parsed
                        .max_payload_transfer_size
                        .min(USB_MAX_BULK_LEN as u32),
                ),
                clock_frequency: self.parsed_uvc.clock_hz,
                ..parsed
            };
            match cs {
                UVC_CS_VS_PROBE_CONTROL => {
                    self.negotiated_probe = Some(settled);
                    return Ok(data_out.len());
                }
                UVC_CS_VS_COMMIT_CONTROL => {
                    self.committed = Some(settled);
                    return Ok(data_out.len());
                }
                _ => return Err(EIO),
            }
        }
        if bm_req == 0xA1 && matches!(b_req, UVC_REQ_GET_CUR | UVC_REQ_GET_DEF) {
            let entry = match cs {
                UVC_CS_VS_PROBE_CONTROL => self.negotiated_probe.ok_or(EIO)?,
                UVC_CS_VS_COMMIT_CONTROL => self.committed.ok_or(EIO)?,
                _ => return Err(EIO),
            };
            let mut payload = [0u8; UVC_15_PROBE_COMMIT_LEN];
            let payload_len = entry.encode_into(version, &mut payload);
            let n = payload_len.min(validated.w_length);
            data_in[..n].copy_from_slice(&payload[..n]);
            return Ok(n);
        }

        Err(EIO)
    }

    /// Executes one mediated Bulk IN transfer on `(iface, ep_addr)` against recorded replay steps.
    pub fn bulk_in_for_iface(
        &mut self,
        iface: u8,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        if !self.connected || iface != self.parsed_uvc.vs_interface {
            return Err(ENODEV);
        }
        if dst.is_empty() || dst.len() > USB_MAX_BULK_LEN {
            return Err(EINVAL);
        }
        if !self
            .parsed_uvc
            .endpoints
            .iter()
            .any(|e| e.ep_addr == ep_addr)
        {
            return Err(EACCES);
        }
        if self.endpoint_halted || self.committed.is_none() {
            return Err(EIO);
        }
        self.bulk_in_transfers = self.bulk_in_transfers.saturating_add(1);
        match self.steps.pop_front() {
            Some(UvcReplayStep::Packet(pkt)) => {
                if pkt.len() > dst.len() {
                    return Err(EIO);
                }
                dst[..pkt.len()].copy_from_slice(&pkt);
                Ok(pkt.len())
            }
            Some(UvcReplayStep::Disconnect) => {
                self.connected = false;
                self.disconnects = self.disconnects.saturating_add(1);
                Err(ENODEV)
            }
            Some(UvcReplayStep::Stall) => {
                self.endpoint_halted = true;
                self.stalls = self.stalls.saturating_add(1);
                Err(EIO)
            }
            Some(UvcReplayStep::Timeout) | None => {
                self.timeouts = self.timeouts.saturating_add(1);
                Err(EAGAIN)
            }
            Some(UvcReplayStep::ControlStall) => {
                self.control_stall_next = true;
                self.timeouts = self.timeouts.saturating_add(1);
                Err(EAGAIN)
            }
        }
    }

    /// Clears a halted streaming endpoint on `(iface, ep_addr)`.
    pub fn reset_ep_for_iface(&mut self, iface: u8, ep_addr: u8) -> Result<(), i64> {
        if !self.connected || iface != self.parsed_uvc.vs_interface {
            return Err(ENODEV);
        }
        if !self
            .parsed_uvc
            .endpoints
            .iter()
            .any(|e| e.ep_addr == ep_addr)
        {
            return Err(EACCES);
        }
        self.endpoint_halted = false;
        self.ep_resets = self.ep_resets.saturating_add(1);
        Ok(())
    }

    pub fn inject_control_stall(&mut self) {
        self.control_stall_next = true;
    }

    /// Simulates physical hot-unplug of the USB camera.
    pub fn inject_disconnect(&mut self) {
        self.connected = false;
        self.disconnects = self.disconnects.saturating_add(1);
    }

    /// Quiesces the streaming endpoint and revokes every active grant on the device.
    pub fn quiesce_and_revoke(&mut self) -> usize {
        self.quiesce_calls = self.quiesce_calls.saturating_add(1);
        self.endpoint_halted = false;
        self.committed = None;
        self.grants.revoke_all()
    }

    /// Re-attaches the camera on a fresh monotonic `instance_id` and mints a fresh grant handle.
    pub fn reconnect_and_grant(&mut self, new_instance_id: u64) -> Result<GrantHandle, UvcError> {
        self.instance_id = new_instance_id;
        self.connected = true;
        self.endpoint_halted = false;
        self.control_stall_next = false;
        self.negotiated_probe = None;
        self.committed = None;
        self.steps.clear();
        let cap = DriverCapability::UsbInterface {
            vendor_id: self.vendor_id,
            product_id: self.product_id,
            interface: self.parsed_uvc.vs_interface,
            allow_control: true,
            allow_bulk: true,
        };
        self.grants
            .grant_with_instance(cap, Some(new_instance_id))
            .map_err(|_| UvcError::Unauthorized)
    }

    fn collect_endpoint_addrs(&self, stack: &mut [u8; 16], overflow: &mut Vec<u8>) -> usize {
        let eps = &self.parsed_uvc.endpoints;
        if eps.len() <= stack.len() {
            for (i, e) in eps.iter().enumerate() {
                stack[i] = e.ep_addr;
            }
            eps.len()
        } else {
            overflow.reserve(eps.len());
            for e in eps {
                overflow.push(e.ep_addr);
            }
            0
        }
    }
}

impl MediatedUsbHost for UvcReplayDevice {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64> {
        let (pinned, _vid, _pid, iface) = self.grants.check_usb_desc(handle)?;
        if pinned != Some(self.instance_id) {
            return Err(ENODEV);
        }
        let desc = self.desc_for_iface(iface)?;
        self.grants.record_granted();
        Ok(desc)
    }

    fn usb_control(
        &mut self,
        handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        let (pinned, _vid, _pid, iface) = self.grants.check_usb_control(handle)?;
        if pinned != Some(self.instance_id) {
            return Err(ENODEV);
        }
        match self.control_for_iface(iface, setup, data_out, data_in) {
            Ok(n) => {
                self.grants.record_granted();
                Ok(n)
            }
            Err(EACCES) => {
                self.grants.record_unauthorized();
                Err(EACCES)
            }
            Err(e) => Err(e),
        }
    }

    fn usb_bulk_in(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        let (pinned, _vid, _pid, iface) = self.grants.check_usb_bulk(handle)?;
        if pinned != Some(self.instance_id) {
            return Err(ENODEV);
        }
        match self.bulk_in_for_iface(iface, ep_addr, dst) {
            Ok(n) => {
                self.grants.record_granted();
                Ok(n)
            }
            Err(EACCES) => {
                self.grants.record_unauthorized();
                Err(EACCES)
            }
            Err(e) => Err(e),
        }
    }

    fn usb_reset_ep(&mut self, handle: GrantHandle, ep_addr: u8) -> Result<(), i64> {
        let (pinned, _vid, _pid, iface) = self.grants.check_usb_bulk(handle)?;
        if pinned != Some(self.instance_id) {
            return Err(ENODEV);
        }
        match self.reset_ep_for_iface(iface, ep_addr) {
            Ok(()) => {
                self.grants.record_granted();
                Ok(())
            }
            Err(EACCES) => {
                self.grants.record_unauthorized();
                Err(EACCES)
            }
            Err(e) => Err(e),
        }
    }
}

/// Active negotiated UVC stream parameters after successful Probe/Commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvcActiveStream {
    pub version: UvcVersion,
    pub vs_interface: u8,
    pub stream_ep_addr: u8,
    pub transfer_mode: UvcTransferMode,
    pub pixel_format: UvcPixelFormat,
    pub width: u16,
    pub height: u16,
    pub max_frame_bytes: usize,
    pub committed: UvcProbeCommit,
}

/// Isolated Ring-3 UVC camera driver state machine operating strictly through a revocable
/// [`GrantHandle`] and [`MediatedUsbHost`].
#[derive(Clone, Debug)]
pub struct UvcCameraDriver {
    driver_id: u64,
    handle: GrantHandle,
    active: Option<UvcActiveStream>,
    reassembler: Option<UvcFrameReassembler>,
    pkt_buf: Vec<u8>,
}

impl UvcCameraDriver {
    pub const fn new(driver_id: u64, handle: GrantHandle) -> Self {
        Self {
            driver_id,
            handle,
            active: None,
            reassembler: None,
            pkt_buf: Vec::new(),
        }
    }

    pub const fn driver_id(&self) -> u64 {
        self.driver_id
    }

    pub const fn handle(&self) -> GrantHandle {
        self.handle
    }

    pub const fn active_stream(&self) -> Option<UvcActiveStream> {
        self.active
    }

    pub fn reassembler(&self) -> Option<&UvcFrameReassembler> {
        self.reassembler.as_ref()
    }

    /// Discovers descriptors, negotiates `VS_PROBE_CONTROL`, commits `VS_COMMIT_CONTROL`, and arms
    /// the bounded [`UvcFrameReassembler`].
    pub fn start(
        &mut self,
        host: &mut impl MediatedUsbHost,
        desired_format: UvcPixelFormat,
        width: u16,
        height: u16,
    ) -> Result<UvcActiveStream, UvcError> {
        let iface_desc = host.usb_desc(self.handle).map_err(map_usb_errno)?;
        if iface_desc.class != USB_CLASS_VIDEO || iface_desc.subclass != UVC_SUBCLASS_STREAMING {
            return Err(UvcError::MalformedDescriptor(
                "granted interface is not UVC VideoStreaming",
            ));
        }

        // Two-step standard GET_DESCRIPTOR(CONFIGURATION) via mediated EP0 control.
        let mut hdr_buf = [0u8; 9];
        let hdr_setup = [0x80, 6, 0, DESC_TYPE_CONFIG, 0, 0, 9, 0];
        let got_hdr = host
            .usb_control(self.handle, hdr_setup, &[], &mut hdr_buf)
            .map_err(map_usb_errno)?;
        if got_hdr != 9 || hdr_buf[0] != 9 || hdr_buf[1] != DESC_TYPE_CONFIG {
            return Err(UvcError::MalformedDescriptor("short config header reply"));
        }
        let total_len = usize::from(u16::from_le_bytes([hdr_buf[2], hdr_buf[3]]));
        if !(9..=USB_MAX_CONTROL_LEN).contains(&total_len) {
            return Err(UvcError::MalformedDescriptor(
                "config descriptor exceeds mediated EP0 control cap",
            ));
        }
        let need_len = total_len.max(USB_MAX_BULK_LEN);
        if self.pkt_buf.len() < need_len {
            self.pkt_buf.resize(need_len, 0);
        }
        let len_le = (total_len as u16).to_le_bytes();
        let full_setup = [0x80, 6, 0, DESC_TYPE_CONFIG, 0, 0, len_le[0], len_le[1]];
        let got_full = host
            .usb_control(self.handle, full_setup, &[], &mut self.pkt_buf[..total_len])
            .map_err(map_usb_errno)?;
        if got_full != total_len {
            return Err(UvcError::MalformedDescriptor("truncated config descriptor"));
        }

        let uvc = parse_uvc_config(&self.pkt_buf[..total_len])?;
        if uvc.vs_interface != iface_desc.interface {
            return Err(UvcError::MalformedDescriptor(
                "parsed VS interface mismatches granted interface",
            ));
        }
        let (fmt, frame) = uvc
            .find_mode(desired_format, width, height)
            .ok_or(UvcError::UnsupportedFormat)?;
        let ep = uvc
            .preferred_endpoint()
            .ok_or(UvcError::MissingStreamingEndpoint)?;

        // UVC Probe/Commit negotiation (SET_CUR probe -> GET_CUR probe -> SET_CUR commit).
        let proposal = UvcProbeCommit::for_mode(
            fmt.format_index,
            frame,
            u32::from(ep.max_packet_size).min(USB_MAX_BULK_LEN as u32),
            uvc.clock_hz,
        );
        let mut ctrl_scratch = [0u8; UVC_15_PROBE_COMMIT_LEN];
        let probe_len = proposal.encode_into(uvc.version, &mut ctrl_scratch);
        let set_probe = UvcProbeCommit::setup_packet(
            UvcVsControl::Probe,
            UVC_REQ_SET_CUR,
            uvc.vs_interface,
            uvc.version,
        );
        host.usb_control(self.handle, set_probe, &ctrl_scratch[..probe_len], &mut [])
            .map_err(map_usb_errno)?;

        let get_probe = UvcProbeCommit::setup_packet(
            UvcVsControl::Probe,
            UVC_REQ_GET_CUR,
            uvc.vs_interface,
            uvc.version,
        );
        let expected_probe_len = uvc.version.probe_commit_len();
        let got_probe = host
            .usb_control(
                self.handle,
                get_probe,
                &[],
                &mut ctrl_scratch[..expected_probe_len],
            )
            .map_err(map_usb_errno)?;
        let negotiated = UvcProbeCommit::decode(&ctrl_scratch[..got_probe], uvc.version)?;

        let commit_len = negotiated.encode_into(uvc.version, &mut ctrl_scratch);
        let set_commit = UvcProbeCommit::setup_packet(
            UvcVsControl::Commit,
            UVC_REQ_SET_CUR,
            uvc.vs_interface,
            uvc.version,
        );
        host.usb_control(
            self.handle,
            set_commit,
            &ctrl_scratch[..commit_len],
            &mut [],
        )
        .map_err(map_usb_errno)?;

        let max_frame_bytes = (negotiated.max_video_frame_size as usize).min(UVC_MAX_FRAME_BYTES);
        let reassembler = UvcFrameReassembler::new(desired_format, width, height, max_frame_bytes)?;
        if self.pkt_buf.len() < USB_MAX_BULK_LEN {
            self.pkt_buf.resize(USB_MAX_BULK_LEN, 0);
        }
        let stream = UvcActiveStream {
            version: uvc.version,
            vs_interface: uvc.vs_interface,
            stream_ep_addr: ep.ep_addr,
            transfer_mode: ep.mode,
            pixel_format: desired_format,
            width,
            height,
            max_frame_bytes,
            committed: negotiated,
        };
        self.active = Some(stream);
        self.reassembler = Some(reassembler);
        Ok(stream)
    }

    /// Recovers from a transient streaming endpoint stall via mediated `DRV_OP_USB_RESET_EP`
    /// and discards any incomplete partial frame bytes.
    pub fn reset_endpoint(&mut self, host: &mut impl MediatedUsbHost) -> Result<(), UvcError> {
        let stream = self
            .active
            .ok_or(UvcError::InvalidControlPayload("stream not negotiated"))?;
        host.usb_reset_ep(self.handle, stream.stream_ep_addr)
            .map_err(map_usb_errno)?;
        if let Some(reasm) = self.reassembler.as_mut() {
            reasm.reset();
        }
        Ok(())
    }

    /// Reads up to `max_packets` streaming packets through the mediated USB grant and publishes the
    /// next completed frame into `pool`.
    pub fn poll_frame(
        &mut self,
        host: &mut impl MediatedUsbHost,
        pool: &mut FrameLeasePool,
        client_id: u64,
        max_packets: usize,
    ) -> Result<Option<FrameLease>, UvcError> {
        let stream = self
            .active
            .ok_or(UvcError::InvalidControlPayload("stream not negotiated"))?;
        let reassembler = self
            .reassembler
            .as_mut()
            .ok_or(UvcError::InvalidControlPayload("stream not negotiated"))?;
        if self.pkt_buf.len() < USB_MAX_BULK_LEN {
            self.pkt_buf.resize(USB_MAX_BULK_LEN, 0);
        }
        for _ in 0..max_packets {
            let n = host
                .usb_bulk_in(self.handle, stream.stream_ep_addr, &mut self.pkt_buf)
                .map_err(map_usb_errno)?;
            if let Some(lease) = reassembler.push_packet_into_pool(
                &self.pkt_buf[..n],
                pool,
                self.driver_id,
                client_id,
            )? {
                return Ok(Some(lease));
            }
        }
        Ok(None)
    }
}

fn map_usb_errno(errno: i64) -> UvcError {
    match errno {
        ENODEV | ENOENT => UvcError::DeviceDisconnected,
        EAGAIN => UvcError::TransferTimeout,
        EACCES => UvcError::Unauthorized,
        _ => UvcError::TransferStalled,
    }
}

/// Recovery action taken by [`UvcDriverSupervisor`] after a fault, disconnect, or watchdog expiry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WatchdogRecoveryOutcome {
    Healthy,
    RecoveredAfterFault {
        revoked_grants: usize,
        revoked_leases: usize,
        rolled_back_to_revision: Option<u32>,
        restart_decision: RestartDecision,
    },
}

/// Kernel-side watchdog, zero-leak teardown, and rollback supervisor for an isolated Ring-3 UVC
/// camera driver backed by `DriverRegistry` and `ServiceRestartPolicy`.
#[derive(Clone, Debug)]
pub struct UvcDriverSupervisor {
    pub driver_name: String,
    pub max_consecutive_timeouts: u32,
    pub consecutive_timeouts: u32,
    pub watchdog_trips: u64,
    pub clean_recoveries: u64,
    pub rollbacks: u64,
    pub policy: ServiceRestartPolicy,
    pub registry: DriverRegistry,
}

impl UvcDriverSupervisor {
    pub fn new(driver_name: &str, max_consecutive_timeouts: u32, max_restarts: u32) -> Self {
        Self {
            driver_name: String::from(driver_name),
            max_consecutive_timeouts: max_consecutive_timeouts.max(1),
            consecutive_timeouts: 0,
            watchdog_trips: 0,
            clean_recoveries: 0,
            rollbacks: 0,
            policy: ServiceRestartPolicy::new(max_restarts),
            registry: DriverRegistry::default(),
        }
    }

    pub fn on_frame_received(&mut self) {
        self.consecutive_timeouts = 0;
    }

    /// Evaluates a driver error against the watchdog threshold, enforcing unconditional grant
    /// revocation, frame lease revocation, optional rollback of a newly upgraded revision, and
    /// bounded restart scheduling.
    pub fn handle_fault(
        &mut self,
        driver_id: u64,
        err: &UvcError,
        now_ns: u64,
        rollback_on_fault: bool,
        dev: &mut UvcReplayDevice,
        pool: &mut FrameLeasePool,
    ) -> WatchdogRecoveryOutcome {
        if *err == UvcError::TransferTimeout {
            self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
            if self.consecutive_timeouts < self.max_consecutive_timeouts {
                return WatchdogRecoveryOutcome::Healthy;
            }
            self.watchdog_trips = self.watchdog_trips.saturating_add(1);
        }
        self.consecutive_timeouts = 0;
        let revoked_grants = dev.quiesce_and_revoke();
        let revoked_leases = pool.revoke_driver(driver_id);
        let rolled_back_to_revision = if rollback_on_fault {
            match self.registry.rollback(&self.driver_name) {
                Ok(restored_rev) => {
                    self.rollbacks = self.rollbacks.saturating_add(1);
                    Some(restored_rev)
                }
                Err(_) => None,
            }
        } else {
            None
        };
        let restart_decision = self.policy.on_unexpected_exit(now_ns, false);
        WatchdogRecoveryOutcome::RecoveredAfterFault {
            revoked_grants,
            revoked_leases,
            rolled_back_to_revision,
            restart_decision,
        }
    }

    /// Launches a fresh Ring-3 driver instance after a clean teardown/recovery once backoff elapses
    /// (or immediately on an explicit manual restart).
    pub fn restart_driver(
        &mut self,
        now_ns: u64,
        new_driver_id: u64,
        new_instance_id: u64,
        dev: &mut UvcReplayDevice,
    ) -> Result<UvcCameraDriver, UvcError> {
        if self.policy.state == ServiceRunState::Backoff && self.policy.restart_due(now_ns) {
            self.policy.on_restart_launched();
        } else {
            self.policy
                .on_manual_start()
                .map_err(|e| UvcError::DriverFault(String::from(e)))?;
        }
        let fresh_handle = dev.reconnect_and_grant(new_instance_id)?;
        self.clean_recoveries = self.clean_recoveries.saturating_add(1);
        Ok(UvcCameraDriver::new(new_driver_id, fresh_handle))
    }
}

/// Specification for building a standards-compliant UVC configuration descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvcConfigSpec {
    pub version: UvcVersion,
    pub vc_iface: u8,
    pub vs_iface: u8,
    pub ep_addr: u8,
    pub mode: UvcTransferMode,
    pub max_packet_size: u16,
    pub clock_hz: u32,
}

/// Builds a standards-compliant USB configuration descriptor into caller buffer `out` with zero
/// intermediate allocations (`1` exact buffer instead of `3` allocations).
pub fn build_uvc_config_descriptor_into(
    spec: &UvcConfigSpec,
    formats: &[UvcFormatDesc],
    out: &mut Vec<u8>,
) {
    let UvcConfigSpec {
        version,
        vc_iface,
        vs_iface,
        ep_addr,
        mode,
        max_packet_size,
        clock_hz,
    } = *spec;
    let proto = match version {
        UvcVersion::V1_1 => UVC_PROTO_11,
        UvcVersion::V1_5 => UVC_PROTO_15,
    };
    let cs_est: usize = formats
        .iter()
        .map(|f| {
            let hdr = match f.pixel_format {
                UvcPixelFormat::Yuy2 => 27,
                UvcPixelFormat::Mjpeg => 11,
            };
            hdr + f.frames.len() * 30
        })
        .sum();
    let in_hdr_len = 13 + formats.len();
    let est_total = 9
        + 8
        + 9
        + 13
        + 9
        + in_hdr_len
        + cs_est
        + if mode == UvcTransferMode::Isochronous {
            9
        } else {
            0
        }
        + 7;
    out.clear();
    out.reserve(est_total);

    out.extend_from_slice(&[9, DESC_TYPE_CONFIG, 0, 0, 2, 1, 0, 0x80, 250]);
    out.extend_from_slice(&[
        8,
        DESC_TYPE_IAD,
        vc_iface,
        2,
        USB_CLASS_VIDEO,
        0x03,
        proto,
        0,
    ]);
    out.extend_from_slice(&[
        9,
        DESC_TYPE_INTERFACE,
        vc_iface,
        0,
        0,
        USB_CLASS_VIDEO,
        UVC_SUBCLASS_CONTROL,
        proto,
        0,
    ]);
    let bcd = version.bcd().to_le_bytes();
    let clk = clock_hz.to_le_bytes();
    out.extend_from_slice(&[
        13,
        DESC_TYPE_CS_INTERFACE,
        VC_HEADER,
        bcd[0],
        bcd[1],
        13,
        0,
        clk[0],
        clk[1],
        clk[2],
        clk[3],
        1,
        vs_iface,
    ]);

    let alt0_eps = if mode == UvcTransferMode::Bulk { 1 } else { 0 };
    out.extend_from_slice(&[
        9,
        DESC_TYPE_INTERFACE,
        vs_iface,
        0,
        alt0_eps,
        USB_CLASS_VIDEO,
        UVC_SUBCLASS_STREAMING,
        proto,
        0,
    ]);

    let in_hdr_pos = out.len();
    out.extend_from_slice(&[
        in_hdr_len as u8,
        DESC_TYPE_CS_INTERFACE,
        VS_INPUT_HEADER,
        formats.len() as u8,
        0,
        0,
        ep_addr,
        0,
        1, // bTerminalLink
        0,
        0,
        0,
        1, // bControlSize
    ]);
    out.resize(out.len() + formats.len(), 0);

    for fmt in formats {
        match fmt.pixel_format {
            UvcPixelFormat::Yuy2 => {
                let mut d = [0u8; 27];
                d[0] = 27;
                d[1] = DESC_TYPE_CS_INTERFACE;
                d[2] = VS_FORMAT_UNCOMPRESSED;
                d[3] = fmt.format_index;
                d[4] = fmt.frames.len() as u8;
                d[5..21].copy_from_slice(&UVC_GUID_YUY2);
                d[21] = 16;
                d[22] = fmt.default_frame_index;
                out.extend_from_slice(&d);
                for fr in &fmt.frames {
                    let mut f = [0u8; 30];
                    f[0] = 30;
                    f[1] = DESC_TYPE_CS_INTERFACE;
                    f[2] = VS_FRAME_UNCOMPRESSED;
                    f[3] = fr.frame_index;
                    f[5..7].copy_from_slice(&fr.width.to_le_bytes());
                    f[7..9].copy_from_slice(&fr.height.to_le_bytes());
                    f[17..21].copy_from_slice(&fr.max_frame_bytes.to_le_bytes());
                    f[21..25].copy_from_slice(&fr.default_interval_100ns.to_le_bytes());
                    f[25] = 1;
                    f[26..30].copy_from_slice(&fr.default_interval_100ns.to_le_bytes());
                    out.extend_from_slice(&f);
                }
            }
            UvcPixelFormat::Mjpeg => {
                let mut d = [0u8; 11];
                d[0] = 11;
                d[1] = DESC_TYPE_CS_INTERFACE;
                d[2] = VS_FORMAT_MJPEG;
                d[3] = fmt.format_index;
                d[4] = fmt.frames.len() as u8;
                d[5] = 0x01;
                d[6] = fmt.default_frame_index;
                out.extend_from_slice(&d);
                for fr in &fmt.frames {
                    let mut f = [0u8; 30];
                    f[0] = 30;
                    f[1] = DESC_TYPE_CS_INTERFACE;
                    f[2] = VS_FRAME_MJPEG;
                    f[3] = fr.frame_index;
                    f[5..7].copy_from_slice(&fr.width.to_le_bytes());
                    f[7..9].copy_from_slice(&fr.height.to_le_bytes());
                    f[17..21].copy_from_slice(&fr.max_frame_bytes.to_le_bytes());
                    f[21..25].copy_from_slice(&fr.default_interval_100ns.to_le_bytes());
                    f[25] = 1;
                    f[26..30].copy_from_slice(&fr.default_interval_100ns.to_le_bytes());
                    out.extend_from_slice(&f);
                }
            }
        }
    }

    let vs_total = (out.len() - in_hdr_pos) as u16;
    out[in_hdr_pos + 4..in_hdr_pos + 6].copy_from_slice(&vs_total.to_le_bytes());

    if mode == UvcTransferMode::Isochronous {
        out.extend_from_slice(&[
            9,
            DESC_TYPE_INTERFACE,
            vs_iface,
            1,
            1,
            USB_CLASS_VIDEO,
            UVC_SUBCLASS_STREAMING,
            proto,
            0,
        ]);
    }
    let ep_attrs = match mode {
        UvcTransferMode::Bulk => 0x02,
        UvcTransferMode::Isochronous => 0x05,
    };
    let mps_le = max_packet_size.to_le_bytes();
    out.extend_from_slice(&[
        7,
        DESC_TYPE_ENDPOINT,
        ep_addr,
        ep_attrs,
        mps_le[0],
        mps_le[1],
        1,
    ]);

    let total_le = (out.len() as u16).to_le_bytes();
    out[2..4].copy_from_slice(&total_le);
}

/// Builds a standards-compliant USB configuration descriptor for a UVC 1.1 or 1.5 camera
/// advertising the given formats and streaming endpoint (useful for deterministic replay tests).
pub fn build_uvc_config_descriptor(spec: &UvcConfigSpec, formats: &[UvcFormatDesc]) -> Vec<u8> {
    let mut cfg = Vec::new();
    build_uvc_config_descriptor_into(spec, formats, &mut cfg);
    cfg
}

#[inline]
fn uvc_packet_header_template(
    fid: bool,
    pts: Option<u32>,
    scr: Option<(u32, u16)>,
) -> ([u8; 12], usize, u8) {
    let mut hdr = [0u8; 12];
    let mut info = UVC_HDR_EOH | if fid { UVC_HDR_FID } else { 0 };
    let mut len = 2usize;
    if let Some(p) = pts {
        info |= UVC_HDR_PTS;
        hdr[len..len + 4].copy_from_slice(&p.to_le_bytes());
        len += 4;
    }
    if let Some((stc, sof)) = scr {
        info |= UVC_HDR_SCR;
        hdr[len..len + 4].copy_from_slice(&stc.to_le_bytes());
        hdr[len + 4..len + 6].copy_from_slice(&sof.to_le_bytes());
        len += 6;
    }
    hdr[0] = len as u8;
    hdr[1] = info;
    (hdr, len, info)
}

/// Streams UVC payload packets for `frame_bytes` via `scratch` with zero heap allocations once
/// `scratch` is sized to `max_packet_bytes`.
#[inline]
pub fn visit_uvc_packets_with_scratch(
    frame_bytes: &[u8],
    max_packet_bytes: usize,
    fid: bool,
    pts: Option<u32>,
    scr: Option<(u32, u16)>,
    scratch: &mut Vec<u8>,
    mut on_packet: impl FnMut(&[u8]),
) -> usize {
    let (mut hdr, hdr_len, base_info) = uvc_packet_header_template(fid, pts, scr);
    let chunk_cap = max_packet_bytes.saturating_sub(hdr_len).max(1);
    if frame_bytes.is_empty() {
        hdr[1] = base_info | UVC_HDR_EOF;
        on_packet(&hdr[..hdr_len]);
        return 1;
    }
    let total_chunks = frame_bytes.len().div_ceil(chunk_cap);
    for (idx, chunk) in frame_bytes.chunks(chunk_cap).enumerate() {
        hdr[1] = if idx + 1 == total_chunks {
            base_info | UVC_HDR_EOF
        } else {
            base_info
        };
        scratch.clear();
        scratch.reserve(hdr_len + chunk.len());
        scratch.extend_from_slice(&hdr[..hdr_len]);
        scratch.extend_from_slice(chunk);
        on_packet(scratch.as_slice());
    }
    total_chunks
}

#[inline]
fn packetize_uvc_frame_core(
    frame_bytes: &[u8],
    max_packet_bytes: usize,
    fid: bool,
    pts: Option<u32>,
    scr: Option<(u32, u16)>,
    out: &mut Vec<Vec<u8>>,
    mut spare: Option<&mut Vec<Vec<u8>>>,
) {
    let (mut hdr, hdr_len, base_info) = uvc_packet_header_template(fid, pts, scr);
    let chunk_cap = max_packet_bytes.saturating_sub(hdr_len).max(1);
    if frame_bytes.is_empty() {
        hdr[1] = base_info | UVC_HDR_EOF;
        let mut pkt = spare
            .and_then(|s| s.pop())
            .unwrap_or_else(|| Vec::with_capacity(hdr_len));
        pkt.clear();
        pkt.extend_from_slice(&hdr[..hdr_len]);
        out.push(pkt);
        return;
    }
    let total_chunks = frame_bytes.len().div_ceil(chunk_cap);
    out.reserve(total_chunks);
    for (idx, chunk) in frame_bytes.chunks(chunk_cap).enumerate() {
        hdr[1] = if idx + 1 == total_chunks {
            base_info | UVC_HDR_EOF
        } else {
            base_info
        };
        let mut pkt = spare
            .as_deref_mut()
            .and_then(Vec::pop)
            .unwrap_or_else(|| Vec::with_capacity(hdr_len + chunk.len()));
        pkt.clear();
        pkt.reserve(hdr_len + chunk.len());
        pkt.extend_from_slice(&hdr[..hdr_len]);
        pkt.extend_from_slice(chunk);
        out.push(pkt);
    }
}

/// Splits one raw YUY2 or MJPEG frame into `out` while recycling packet vectors through `spare`
/// with zero heap allocations in steady state.
#[inline]
pub fn packetize_uvc_frame_into(
    frame_bytes: &[u8],
    max_packet_bytes: usize,
    fid: bool,
    pts: Option<u32>,
    scr: Option<(u32, u16)>,
    out: &mut Vec<Vec<u8>>,
    spare: &mut Vec<Vec<u8>>,
) {
    spare.append(out);
    packetize_uvc_frame_core(
        frame_bytes,
        max_packet_bytes,
        fid,
        pts,
        scr,
        out,
        Some(spare),
    );
}

/// Splits one raw YUY2 or MJPEG frame into standards-compliant UVC payload packets with optional
/// PTS/SCR timestamps, toggling FID and marking EOF on the final packet.
pub fn packetize_uvc_frame(
    frame_bytes: &[u8],
    max_packet_bytes: usize,
    fid: bool,
    pts: Option<u32>,
    scr: Option<(u32, u16)>,
) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    packetize_uvc_frame_core(
        frame_bytes,
        max_packet_bytes,
        fid,
        pts,
        scr,
        &mut packets,
        None,
    );
    packets
}
