//! Multi-Window Display Wire ABI v2 (`0xC4A0_0022..=0xC4A0_0024`) and session-scoped
//! surface registry enforcing explicit `MAP`/`UNMAP`, `host_token` anti-stale guards,
//! monotonic `commit_seq` ordering across `front` + `pending`, shadow-safe geometry crops,
//! popup clamping, and hard per-session pixel byte budgets.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::focus_contract::{HostWindowId, ModalScope, WindowKind, is_v2_focus_eligible};
use crate::surface::{BUTTON, CTL, FOCUS, KEY, KEYBOARD, MOTION, RESIZE, TICK, WHEEL};

/// Feature probe magic returned by `HC_SURFACE_META(rbx=1<<63, rcx=1)` (`"CWM\x02"`).
pub const WM_V2_MAGIC: u64 = 0x4357_4D02;
pub const WM_V2_PROBE_RBX: u64 = 1u64 << 63;
pub const WM_V2_PROBE_RCX: u64 = 1;
pub const WM_V2_VERSION: u32 = 2;

/// Hypercall numbers for Wire ABI v2 (v1 hypercalls remain untouched).
pub const HC_WINDOW_META_V2: u64 = 0xC4A0_0022;
pub const HC_WINDOW_POLL_V2: u64 = 0xC4A0_0023;
pub const HC_WINDOW_PRESENT_V2: u64 = 0xC4A0_0024;

/// Additional `POLL_V2` event kinds extending v1 `surface::MOTION..CTL`.
pub const CLOSE_REQUEST: u16 = 9;
/// Optional `a` payload flag on [`CLOSE_REQUEST`] marking a program/session-wide quit or reboot
/// so guest compositors preserve open child confirmation dialogs.
pub const CLOSE_REQUEST_SESSION: u32 = 1;
pub const POINTER_LEAVE: u16 = 10;
/// Place of a window in the work area of the desktop. See [`place_event`].
pub const PLACE: u16 = 12;
const PLACE_ZERO: i32 = 1 << 20;

/// Numbers of a [`PLACE`] event. The guest keeps the menus of the window inside of the work area.
/// The window can lie partly outside, so its place can be negative.
pub fn place_event((x, y): (i32, i32), (work_w, work_h): (u32, u32)) -> (u32, u32, u64) {
    let coordinate = |v: i32| (v.clamp(-PLACE_ZERO, PLACE_ZERO) + PLACE_ZERO) as u32;
    (
        coordinate(x),
        coordinate(y),
        u64::from(work_w.min(0xffff)) | u64::from(work_h.min(0xffff)) << 16,
    )
}
/// The display program asks each program if it still answers. See [`crate::silence`]. One window stands
/// for the whole guest.
pub const PING: u16 = 14;

/// Fixed-point 1.0× scale factor passed in `POLL_V2` register `r9`.
pub const SCALE_1X_MILLI: u64 = 1000;

/// `POLL_V2` `r10` window state flags.
pub const STATE_ACTIVATED: u64 = 1 << 0;
pub const STATE_MAXIMIZED: u64 = 1 << 1;
pub const STATE_RESIZING: u64 = 1 << 2;
pub const STATE_FULLSCREEN: u64 = 1 << 3;
/// A RESIZE event has a request number above its state flags. [`PresentV2::request`] returns it.
/// The guest also returns its first number at once, above the serial of an `AckConfigure`.
pub const REQUEST_SHIFT: u32 = 32;

/// Maximum raster dimensions accepted by `PRESENT_V2_GVA`.
pub use crate::surface::{MAX_SURFACE_H, MAX_SURFACE_W};
/// Maximum simultaneously mapped surfaces per guest session.
pub const MAX_WINDOWS_PER_SESSION: usize = 64;
/// Default hard per-session retained pixel budget (`128 MiB`, covering ~4× 4K double-buffered).
pub const DEFAULT_SESSION_BYTE_BUDGET: usize = 128 * 1024 * 1024;
/// Maximum queued `POLL_V2` events per session before coalescing/dropping stale motion.
pub const MAX_POLL_V2_QUEUE: usize = crate::surface::INPUT_LIMIT;

/// Allowed `WindowMetaV2::flags` bitmask (`bits 4..31` must be zero).
/// The picture has the title bar of Windows. A Linux program never gets this flag: the desktop draws
/// the title bar for each of them.
pub const META_FLAG_HAS_FRAME: u32 = 1 << 0;
pub const META_FLAG_RESIZABLE: u32 = 1 << 1;
pub const META_FLAG_GRAB_INPUT: u32 = 1 << 2;
pub const META_FLAG_ANCHOR_RECT: u32 = 1 << 3;
pub const META_FLAGS_MASK: u32 =
    META_FLAG_HAS_FRAME | META_FLAG_RESIZABLE | META_FLAG_GRAB_INPUT | META_FLAG_ANCHOR_RECT;

/// Allowed `PresentV2::opaque_flags` bitmask (`bits 2..31` must be zero).
pub const PRESENT_FLAG_OPAQUE: u32 = 1 << 0;
pub const PRESENT_FLAG_SHADOW_OUTER: u32 = 1 << 1;
pub const PRESENT_FLAGS_MASK: u32 = PRESENT_FLAG_OPAQUE | PRESENT_FLAG_SHADOW_OUTER;

/// Operation code carried in [`WindowMetaV2::op`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MetaOpV2 {
    Map = 1,
    Update = 2,
    Unmap = 3,
    StartMove = 4,
    StartResize = 5,
    AckConfigure = 6,
    /// The program asks for the dock. Its own title bar has this button.
    Minimize = 7,
    /// `configure_serial` is 1 to fill the desktop and 0 to return to the size before.
    SetMaximized = 8,
    /// `configure_serial` is 1 to cover the entire screen (including menu bar and dock) and 0 to return.
    SetFullscreen = 9,
}

impl MetaOpV2 {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Map),
            2 => Some(Self::Update),
            3 => Some(Self::Unmap),
            4 => Some(Self::StartMove),
            5 => Some(Self::StartResize),
            6 => Some(Self::AckConfigure),
            7 => Some(Self::Minimize),
            8 => Some(Self::SetMaximized),
            9 => Some(Self::SetFullscreen),
            _ => None,
        }
    }
}

/// Pixel format carried in [`PresentV2::pixel_format`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PixelFormatV2 {
    Xrgb8888 = 0,
    Argb8888Premul = 1,
    VenusResId = 2,
}

impl PixelFormatV2 {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Xrgb8888),
            1 => Some(Self::Argb8888Premul),
            2 => Some(Self::VenusResId),
            _ => None,
        }
    }
}

/// Exact 200-byte C-ABI descriptor passed via `HC_WINDOW_META_V2 (0xC4A0_0022)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WindowMetaV2 {
    pub version: u32,
    pub op: u32,
    pub local_win_id: u32,
    pub parent_local_id: u32,
    pub launch_id: u32,
    pub kind: u32,
    pub modal_scope: u32,
    pub flags: u32,
    pub min_w: u32,
    pub min_h: u32,
    pub max_w: u32,
    pub max_h: u32,
    pub anchor_x: i32,
    pub anchor_y: i32,
    pub anchor_w: u32,
    pub anchor_h: u32,
    pub host_token: u64,
    pub configure_serial: u64,
    pub title: [u8; 64],
    pub app_id: [u8; 48],
    pub reserved: [u8; 8],
}

impl WindowMetaV2 {
    pub const WIRE_BYTES: usize = 200;

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let raw: &[u8; Self::WIRE_BYTES] = raw.try_into().ok()?;
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let i32_at = |o: usize| i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ])
        };
        let mut title = [0u8; 64];
        title.copy_from_slice(&raw[80..144]);
        let mut app_id = [0u8; 48];
        app_id.copy_from_slice(&raw[144..192]);
        let mut reserved = [0u8; 8];
        reserved.copy_from_slice(&raw[192..200]);
        let meta = Self {
            version: u32_at(0),
            op: u32_at(4),
            local_win_id: u32_at(8),
            parent_local_id: u32_at(12),
            launch_id: u32_at(16),
            kind: u32_at(20),
            modal_scope: u32_at(24),
            flags: u32_at(28),
            min_w: u32_at(32),
            min_h: u32_at(36),
            max_w: u32_at(40),
            max_h: u32_at(44),
            anchor_x: i32_at(48),
            anchor_y: i32_at(52),
            anchor_w: u32_at(56),
            anchor_h: u32_at(60),
            host_token: u64_at(64),
            configure_serial: u64_at(72),
            title,
            app_id,
            reserved,
        };
        meta.validate().then_some(meta)
    }

    /// Writes the 200-byte C-ABI descriptor directly into caller scratch memory without allocating.
    pub fn write_bytes(&self, out: &mut [u8; Self::WIRE_BYTES]) {
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..8].copy_from_slice(&self.op.to_le_bytes());
        out[8..12].copy_from_slice(&self.local_win_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.parent_local_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.launch_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.kind.to_le_bytes());
        out[24..28].copy_from_slice(&self.modal_scope.to_le_bytes());
        out[28..32].copy_from_slice(&self.flags.to_le_bytes());
        out[32..36].copy_from_slice(&self.min_w.to_le_bytes());
        out[36..40].copy_from_slice(&self.min_h.to_le_bytes());
        out[40..44].copy_from_slice(&self.max_w.to_le_bytes());
        out[44..48].copy_from_slice(&self.max_h.to_le_bytes());
        out[48..52].copy_from_slice(&self.anchor_x.to_le_bytes());
        out[52..56].copy_from_slice(&self.anchor_y.to_le_bytes());
        out[56..60].copy_from_slice(&self.anchor_w.to_le_bytes());
        out[60..64].copy_from_slice(&self.anchor_h.to_le_bytes());
        out[64..72].copy_from_slice(&self.host_token.to_le_bytes());
        out[72..80].copy_from_slice(&self.configure_serial.to_le_bytes());
        out[80..144].copy_from_slice(&self.title);
        out[144..192].copy_from_slice(&self.app_id);
        out[192..200].copy_from_slice(&self.reserved);
    }

    pub fn to_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0u8; Self::WIRE_BYTES];
        self.write_bytes(&mut out);
        out
    }

    // A program fixes its size with the same smallest and largest size.
    fn resizable(&self) -> bool {
        let fixed = self.min_w != 0
            && self.min_h != 0
            && (self.min_w, self.min_h) == (self.max_w, self.max_h);
        self.flags & META_FLAG_RESIZABLE != 0 && !fixed
    }

    pub fn validate(&self) -> bool {
        self.version == WM_V2_VERSION
            && MetaOpV2::from_u32(self.op).is_some()
            && self.local_win_id != 0
            && self.kind <= 3
            && self.modal_scope <= 2
            && (self.flags & !META_FLAGS_MASK) == 0
            && self.reserved == [0u8; 8]
    }

    pub fn decoded_kind(&self) -> WindowKind {
        match self.kind {
            1 => WindowKind::Dialog,
            2 => WindowKind::Popup,
            3 => WindowKind::Tooltip,
            _ => WindowKind::Normal,
        }
    }

    /// Borrowed zero-allocation view of the trimmed NUL-terminated UTF-8 title.
    pub fn title_slice(&self) -> &str {
        decode_c_utf8_str(&self.title)
    }

    /// Borrowed zero-allocation view of the trimmed NUL-terminated UTF-8 application ID.
    pub fn app_id_slice(&self) -> &str {
        decode_c_utf8_str(&self.app_id)
    }

    pub fn title_str(&self) -> String {
        String::from(self.title_slice())
    }

    pub fn app_id_str(&self) -> String {
        String::from(self.app_id_slice())
    }
}

/// Exact 80-byte C-ABI frame descriptor passed via `HC_WINDOW_PRESENT_V2 (0xC4A0_0024)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PresentV2 {
    pub version: u32,
    pub local_win_id: u32,
    pub host_token: u64,
    pub commit_seq: u64,
    pub pixels_gva: u64,
    pub pixel_format: u32,
    pub stride_bytes: u32,
    pub raster_w: u32,
    pub raster_h: u32,
    pub logical_buffer_w: u32,
    pub logical_buffer_h: u32,
    pub geom_x: i32,
    pub geom_y: i32,
    pub geom_w: u32,
    pub geom_h: u32,
    pub opaque_flags: u32,
    /// Newest size request that the program had acknowledged with this picture. 0 comes from a
    /// guest without numbers, or before the first request.
    pub request: u32,
}

impl PresentV2 {
    pub const WIRE_BYTES: usize = 80;

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let raw: &[u8; Self::WIRE_BYTES] = raw.try_into().ok()?;
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let i32_at = |o: usize| i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ])
        };
        let p = Self {
            version: u32_at(0),
            local_win_id: u32_at(4),
            host_token: u64_at(8),
            commit_seq: u64_at(16),
            pixels_gva: u64_at(24),
            pixel_format: u32_at(32),
            stride_bytes: u32_at(36),
            raster_w: u32_at(40),
            raster_h: u32_at(44),
            logical_buffer_w: u32_at(48),
            logical_buffer_h: u32_at(52),
            geom_x: i32_at(56),
            geom_y: i32_at(60),
            geom_w: u32_at(64),
            geom_h: u32_at(68),
            opaque_flags: u32_at(72),
            request: u32_at(76),
        };
        p.validate().then_some(p)
    }

    /// Writes the 80-byte C-ABI present descriptor directly into caller scratch memory without allocating.
    pub fn write_bytes(&self, out: &mut [u8; Self::WIRE_BYTES]) {
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..8].copy_from_slice(&self.local_win_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.host_token.to_le_bytes());
        out[16..24].copy_from_slice(&self.commit_seq.to_le_bytes());
        out[24..32].copy_from_slice(&self.pixels_gva.to_le_bytes());
        out[32..36].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[36..40].copy_from_slice(&self.stride_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.raster_w.to_le_bytes());
        out[44..48].copy_from_slice(&self.raster_h.to_le_bytes());
        out[48..52].copy_from_slice(&self.logical_buffer_w.to_le_bytes());
        out[52..56].copy_from_slice(&self.logical_buffer_h.to_le_bytes());
        out[56..60].copy_from_slice(&self.geom_x.to_le_bytes());
        out[60..64].copy_from_slice(&self.geom_y.to_le_bytes());
        out[64..68].copy_from_slice(&self.geom_w.to_le_bytes());
        out[68..72].copy_from_slice(&self.geom_h.to_le_bytes());
        out[72..76].copy_from_slice(&self.opaque_flags.to_le_bytes());
        out[76..80].copy_from_slice(&self.request.to_le_bytes());
    }

    pub fn to_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0u8; Self::WIRE_BYTES];
        self.write_bytes(&mut out);
        out
    }

    /// Strict bounds and reserved-field check before reading any guest pixels.
    pub fn validate(&self) -> bool {
        if self.version != WM_V2_VERSION
            || self.local_win_id == 0
            || self.host_token == 0
            || self.commit_seq == 0
            || (self.opaque_flags & !PRESENT_FLAGS_MASK) != 0
        {
            return false;
        }
        let Some(fmt) = PixelFormatV2::from_u32(self.pixel_format) else {
            return false;
        };
        if self.raster_w == 0
            || self.raster_w > MAX_SURFACE_W
            || self.raster_h == 0
            || self.raster_h > MAX_SURFACE_H
            || self.logical_buffer_w == 0
            || self.logical_buffer_w > MAX_SURFACE_W
            || self.logical_buffer_h == 0
            || self.logical_buffer_h > MAX_SURFACE_H
        {
            return false;
        }
        if self.geom_x < 0 || self.geom_y < 0 || self.geom_w == 0 || self.geom_h == 0 {
            return false;
        }
        let gx = self.geom_x as u32;
        let gy = self.geom_y as u32;
        if gx.saturating_add(self.geom_w) > self.logical_buffer_w
            || gy.saturating_add(self.geom_h) > self.logical_buffer_h
        {
            return false;
        }
        if fmt != PixelFormatV2::VenusResId {
            let Some(min_stride) = self.raster_w.checked_mul(4) else {
                return false;
            };
            if self.pixels_gva == 0
                || self.stride_bytes < min_stride
                || (self.stride_bytes & 3) != 0
            {
                return false;
            }
            if (self.stride_bytes as usize)
                .checked_mul(self.raster_h as usize)
                .is_none()
            {
                return false;
            }
        }
        true
    }

    pub fn tight_pixel_bytes(&self) -> Option<usize> {
        (self.raster_w as usize)
            .checked_mul(self.raster_h as usize)?
            .checked_mul(4)
    }
}

/// Register payload returned by `HC_WINDOW_POLL_V2 (0xC4A0_0023)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollEventV2 {
    pub rax: u64,
    pub rdx: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
}

impl PollEventV2 {
    pub const EMPTY: Self = Self {
        rax: 0,
        rdx: 0,
        r8: 0,
        r9: 0,
        r10: 0,
    };

    pub fn encode(
        kind: u16,
        a: u32,
        b: u32,
        local_win_id: u32,
        host_token: u64,
        scale_milli: u64,
        state_flags: u64,
    ) -> Option<Self> {
        if kind == 0 || a > 0xFF_FFFF || b > 0xFF_FFFF || local_win_id == 0 || host_token == 0 {
            return None;
        }
        Some(Self {
            rax: ((kind as u64) << 48) | ((a as u64) << 24) | (b as u64),
            rdx: u64::from(local_win_id),
            r8: host_token,
            r9: scale_milli,
            r10: state_flags,
        })
    }

    pub const fn kind(&self) -> u16 {
        (self.rax >> 48) as u16
    }

    pub const fn a(&self) -> u32 {
        ((self.rax >> 24) & 0xFF_FFFF) as u32
    }

    pub const fn b(&self) -> u32 {
        (self.rax & 0xFF_FFFF) as u32
    }

    pub const fn local_win_id(&self) -> u32 {
        self.rdx as u32
    }
}

/// Immutable presented frame owned via `Arc` so captures (CranVR/Cranshot) stay bitwise stable
/// across subsequent window presents without blocking the compositor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameV2 {
    pub commit_seq: u64,
    pub pixel_format: PixelFormatV2,
    pub raster_w: u32,
    pub raster_h: u32,
    pub logical_buffer_w: u32,
    pub logical_buffer_h: u32,
    pub geom_x: u32,
    pub geom_y: u32,
    pub geom_w: u32,
    pub geom_h: u32,
    pub opaque_flags: u32,
    pub pixels: Vec<u8>,
}

/// The visible part of a frame. The size counts pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CroppedFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl FrameV2 {
    fn crop_layout(&self) -> Option<(u32, u32, usize, usize, usize, usize, usize)> {
        let pixels_of = |points: u32, raster: u32, logical: u32| {
            ((u64::from(points) * u64::from(raster) * 2 + u64::from(logical))
                / (u64::from(logical) * 2)) as u32
        };
        let across =
            |points| pixels_of(points, self.raster_w, self.logical_buffer_w).min(self.raster_w);
        let down =
            |points| pixels_of(points, self.raster_h, self.logical_buffer_h).min(self.raster_h);
        let (left, top) = (across(self.geom_x), down(self.geom_y));
        let width = across(self.geom_x + self.geom_w)
            .checked_sub(left)
            .filter(|&w| w > 0)?;
        let height = down(self.geom_y + self.geom_h)
            .checked_sub(top)
            .filter(|&h| h > 0)?;
        let expected = (self.raster_w as usize)
            .checked_mul(self.raster_h as usize)?
            .checked_mul(4)?;
        if self.pixels.len() != expected {
            return None;
        }
        let dst_row = (width as usize).checked_mul(4)?;
        let src_row = (self.raster_w as usize).checked_mul(4)?;
        let total = dst_row.checked_mul(height as usize)?;
        Some((
            width,
            height,
            left as usize,
            top as usize,
            src_row,
            dst_row,
            total,
        ))
    }

    /// Extracts tightly packed visible geometry pixels (`geom_x..geom_x+geom_w`,
    /// `geom_y..geom_y+geom_h`) into a caller-retained `Vec<u8>` buffer without allocating when
    /// `out` already has sufficient capacity.
    pub fn crop_visible_geometry_into(&self, out: &mut Vec<u8>) -> Option<(u32, u32)> {
        let (width, height, left, top, src_row, dst_row, total) = self.crop_layout()?;
        out.clear();
        out.reserve(total);
        if dst_row == src_row && left == 0 {
            let start = top * src_row;
            out.extend_from_slice(&self.pixels[start..start + total]);
        } else {
            for row in 0..height as usize {
                let sy = (top + row) * src_row + left * 4;
                out.extend_from_slice(&self.pixels[sy..sy + dst_row]);
            }
        }
        Some((width, height))
    }

    /// Extracts tightly packed visible geometry pixels directly into caller scratch slice `dst`
    /// with zero heap allocations, returning `(width, height, bytes_written)`.
    pub fn crop_visible_geometry_to_slice(&self, dst: &mut [u8]) -> Option<(u32, u32, usize)> {
        let (width, height, left, top, src_row, dst_row, total) = self.crop_layout()?;
        let dst = dst.get_mut(..total)?;
        if dst_row == src_row && left == 0 {
            let start = top * src_row;
            dst.copy_from_slice(&self.pixels[start..start + total]);
        } else {
            for (row, dst_slice) in dst.chunks_exact_mut(dst_row).enumerate() {
                let sy = (top + row) * src_row + left * 4;
                dst_slice.copy_from_slice(&self.pixels[sy..sy + dst_row]);
            }
        }
        Some((width, height, total))
    }

    /// Extracts tightly packed visible geometry pixels (`geom_x..geom_x+geom_w`,
    /// `geom_y..geom_y+geom_h`), excluding any client-side drop shadow margin. The geometry is in
    /// points. A program can draw more pixels than points for a large screen, so the picture has its
    /// own size in pixels.
    pub fn crop_visible_geometry(&self) -> Option<CroppedFrame> {
        let mut pixels = Vec::new();
        let (width, height) = self.crop_visible_geometry_into(&mut pixels)?;
        Some(CroppedFrame {
            width,
            height,
            pixels,
        })
    }

    pub fn retained_bytes(&self) -> usize {
        self.pixels.len()
    }
}

/// Logical geometry clamp result for a popup or tooltip relative to work area bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl LogicalRect {
    /// Clamps a popup/tooltip rect to fit inside `work_area` without drifting off-screen.
    pub fn clamp_to_work_area(self, work_area: Self) -> Self {
        let max_x = work_area.x + work_area.w as i32 - self.w as i32;
        let max_y = work_area.y + work_area.h as i32 - self.h as i32;
        let x = if max_x < work_area.x {
            work_area.x
        } else {
            self.x.clamp(work_area.x, max_x)
        };
        let y = if max_y < work_area.y {
            work_area.y
        } else {
            self.y.clamp(work_area.y, max_y)
        };
        Self {
            x,
            y,
            w: self.w,
            h: self.h,
        }
    }
}

// Sizes that the desktop asked for, and the size that the program chose itself.
//
// A late picture can have the size of an older request, also after the window went back to its
// first size. A picture thus counts as the choice of the program only when no request is open.
#[derive(Clone, Debug)]
struct WindowSizes {
    picture: (u32, u32),
    chosen: Option<(u32, u32)>,
    // Last size that went to the guest. The guest names it again at each change of the focus.
    sent: (u32, u32),
    flags: u64,
    // Numbers and sizes of the requests without an answer, the oldest first.
    open: VecDeque<(u32, (u32, u32))>,
    // The guest names the request that a picture answers.
    numbered: bool,
    // Pictures since the last request that did not change the size.
    still: u32,
}

impl WindowSizes {
    // Enough for a long drag. A program that never answers must not fill the memory.
    const MAX_OPEN: usize = 256;
    // An older Linux image sends no numbers. A program that draws so many pictures without a
    // new size there does not work at a request any more.
    const STILL_PICTURES: u32 = 30;

    fn new() -> Self {
        Self {
            picture: (0, 0),
            chosen: None,
            sent: (0, 0),
            flags: 0,
            open: VecDeque::new(),
            numbered: false,
            still: 0,
        }
    }

    // Takes a request with its number.
    fn ask(&mut self, size: (u32, u32), flags: u64, number: u32) {
        (self.sent, self.flags, self.chosen, self.still) = (size, flags, None, 0);
        if !self.open.is_empty() || size != self.picture {
            if self.open.len() == Self::MAX_OPEN {
                let _ = self.open.pop_front();
            }
            self.open.push_back((number, size));
        }
    }

    // Sets whether the guest tags frames with resize request numbers and retires any open
    // requests from a previous connection.
    fn set_numbered(&mut self, numbered: bool) {
        self.numbered = numbered;
        self.still = 0;
        self.open.clear();
    }

    // Takes a picture that answers the request with this number and all requests before it.
    fn show(&mut self, size: (u32, u32), number: u32) {
        if number != 0 {
            self.numbered = true;
        }
        let changed = core::mem::replace(&mut self.picture, size) != size;
        self.still = if changed {
            0
        } else {
            self.still.saturating_add(1)
        };
        let answered = if self.numbered {
            self.open.iter().position(|open| open.0 == number)
        } else if changed {
            self.open.iter().position(|open| open.1 == size)
        } else {
            self.open
                .len()
                .checked_sub(1)
                .filter(|_| self.still >= Self::STILL_PICTURES)
        };
        if let Some(last) = answered {
            self.open.drain(..=last);
        } else if changed && self.open.is_empty() {
            self.chosen = Some(size);
        }
    }

    // Size that the guest must hear before a change of the focus. It would name the size of the
    // last request again, and the program would go back to it.
    fn correct(&mut self) -> Option<(u32, u32)> {
        let size = self.chosen?;
        let asked = self.sent != (0, 0) && self.flags & (STATE_MAXIMIZED | STATE_FULLSCREEN) == 0;
        (asked && core::mem::replace(&mut self.sent, size) != size).then_some(size)
    }
}

// Some programs show a placeholder of a few points before their first real picture. No side is longer.
const PLACEHOLDER: u32 = 64;
/// A window with such a small picture opens after this time, because it can be a very small program.
pub const PLACEHOLDER_NS: u64 = 5_000_000_000;
/// The first picture comes shortly after the window. A window without a picture opens after this time.
pub const PICTURE_NS: u64 = 200_000_000;

/// The desktop must not ask a program to keep the size of such a picture. The program would save it as
/// the size of its window.
pub fn is_placeholder((w, h): (u32, u32)) -> bool {
    w <= PLACEHOLDER && h <= PLACEHOLDER
}

/// The size of a new window with this first picture. A program can come back with the least size that it
/// accepts, because an earlier CranOS made its window too small. Such a flat strip gets the `usual` size.
pub fn opening_size(picture: (u32, u32), least: (u32, u32), usual: (u32, u32)) -> (u32, u32) {
    let (w, h) = picture;
    let is_strip = h < 160 && w >= 3 * h;
    if is_strip && w <= least.0 && h <= least.1 {
        usual
    } else {
        picture
    }
}

/// What a window showed before it opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placeholder {
    pub size: (u32, u32),
    pub since_ns: u64,
}

/// Live mapped guest window tracked inside one [`WindowSurfaceTableV2`].
#[derive(Clone, Debug)]
pub struct MappedSurfaceV2 {
    pub host_id: HostWindowId,
    pub host_token: u64,
    pub local_win_id: u32,
    pub parent_host_id: Option<HostWindowId>,
    pub launch_id: u32,
    /// The window came back with its guest, and the person opened another program of the guest.
    pub is_behind: bool,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub has_frame: bool,
    pub resizable: bool,
    /// Smallest picture that the program accepts. 0 means that it did not say.
    pub min_size: (u32, u32),
    pub grab_input: bool,
    pub title: String,
    pub app_id: String,
    pub anchor: Option<LogicalRect>,
    pub newest_accepted_seq: u64,
    pub front: Option<Arc<FrameV2>>,
    pub pending: Option<Arc<FrameV2>>,
    pub placeholder: Option<Placeholder>,
    seen_ns: Option<u64>,
    is_open: bool,
    has_queued_resize: bool,
    has_queued_place: bool,
    sizes: WindowSizes,
}

impl MappedSurfaceV2 {
    // Returns false while the program shows only a placeholder. A window that is open stays open.
    fn opens(&mut self, now_ns: u64) -> bool {
        if !self.is_open {
            let wait_ns = match self
                .front
                .as_ref()
                .map(|frame| (frame.geom_w, frame.geom_h))
            {
                _ if matches!(self.kind, WindowKind::Popup | WindowKind::Tooltip) => 0,
                None => PICTURE_NS,
                Some(size) if is_placeholder(size) => {
                    self.placeholder.get_or_insert(Placeholder {
                        size,
                        since_ns: now_ns,
                    });
                    PLACEHOLDER_NS
                }
                Some(_) => 0,
            };
            self.is_open = now_ns.saturating_sub(*self.seen_ns.get_or_insert(now_ns)) >= wait_ns;
        }
        self.is_open
    }

    /// The answer of the last [`WindowSurfaceTableV2::opens`].
    pub fn is_open(&self) -> bool {
        self.is_open
    }

    /// Size of the newest picture when the program chose it without a request of the desktop.
    pub fn chosen_size(&self) -> Option<(u32, u32)> {
        self.sizes.chosen
    }
}

/// Outcome of submitting a `PRESENT_V2_GVA` frame to [`WindowSurfaceTableV2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentResultV2 {
    Accepted {
        host_id: HostWindowId,
        commit_seq: u64,
    },
    DroppedOutOfOrder,
    RejectedStaleToken,
    RejectedBudgetExceeded,
    RejectedInvalid,
}

/// Outcome of applying a `WindowMetaV2` operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaResultV2 {
    Mapped {
        host_id: HostWindowId,
        host_token: u64,
    },
    Updated(HostWindowId),
    Unmapped(HostWindowId),
    StartMove(HostWindowId),
    StartResize {
        host_id: HostWindowId,
        edges: u64,
    },
    AckedConfigure {
        host_id: HostWindowId,
        serial: u64,
    },
    Minimize(HostWindowId),
    SetMaximized {
        host_id: HostWindowId,
        on: bool,
    },
    SetFullscreen {
        host_id: HostWindowId,
        on: bool,
    },
    Rejected,
}

impl MetaResultV2 {
    /// The window that a program wants in the dock, large or on the whole screen.
    pub fn window(&self) -> Option<HostWindowId> {
        match *self {
            Self::Minimize(host_id)
            | Self::SetMaximized { host_id, .. }
            | Self::SetFullscreen { host_id, .. } => Some(host_id),
            _ => None,
        }
    }
}

const MAX_RECYCLED_PIXEL_BUFFERS: usize = 4;

/// Per-session Wire ABI v2 window manager backing multiple independent guest windows
/// (e.g. Chrome CSD + KeePassXC bordered + popups/dialogs) inside one container session.
pub struct WindowSurfaceTableV2 {
    next_token: u64,
    byte_budget: usize,
    retained_bytes: usize,
    windows: Vec<MappedSurfaceV2>,
    last_host_idx: usize,
    poll_queue: VecDeque<PollEventV2>,
    recycled_frames: Vec<Arc<FrameV2>>,
    recycled_shells: Vec<Arc<FrameV2>>,
    // Number of the last size request. All windows share the numbers, so a picture cannot answer
    // the request of another window.
    size_request: u32,
    // See [`Self::comes_first`].
    first: Option<u32>,
    pub dropped_events: u64,
    pub rejected_presents: u64,
}

impl WindowSurfaceTableV2 {
    pub fn new(byte_budget: usize) -> Self {
        Self {
            next_token: 1,
            byte_budget,
            retained_bytes: 0,
            windows: Vec::new(),
            last_host_idx: 0,
            poll_queue: VecDeque::new(),
            recycled_frames: Vec::new(),
            recycled_shells: Vec::new(),
            // The numbers wrap around during the first long drag, so each test passes this place.
            size_request: u32::MAX - 8,
            first: None,
            dropped_events: 0,
            rejected_presents: 0,
        }
    }

    fn recycle_frame(&mut self, mut arc: Arc<FrameV2>) {
        let Some(frame) = Arc::get_mut(&mut arc) else {
            return;
        };
        if frame.pixels.capacity() > 0 {
            if self.recycled_frames.len() < MAX_RECYCLED_PIXEL_BUFFERS {
                self.recycled_frames.push(arc);
            }
        } else if self.recycled_shells.len() < MAX_RECYCLED_PIXEL_BUFFERS {
            self.recycled_shells.push(arc);
        }
    }

    fn take_recycled_frame(&mut self, desired_bytes: usize) -> Option<Arc<FrameV2>> {
        if let Some(pos) = self
            .recycled_frames
            .iter()
            .position(|arc| arc.pixels.capacity() >= desired_bytes)
        {
            return Some(self.recycled_frames.swap_remove(pos));
        }
        self.recycled_frames
            .pop()
            .or_else(|| self.recycled_shells.pop())
    }

    /// Borrows or allocates a `Vec<u8>` sized to `exact_bytes`, preferentially reusing previously
    /// latched frame pixel storage with zero OS page faults or allocator churn at 60 Hz.
    pub fn take_pixel_buffer(&mut self, exact_bytes: usize) -> Vec<u8> {
        let picked = if let Some(pos) = self
            .recycled_frames
            .iter()
            .position(|arc| arc.pixels.capacity() >= exact_bytes)
        {
            Some(self.recycled_frames.swap_remove(pos))
        } else {
            self.recycled_frames.pop()
        };
        if let Some(mut arc) = picked
            && let Some(frame) = Arc::get_mut(&mut arc)
        {
            let mut buf = core::mem::take(&mut frame.pixels);
            if self.recycled_shells.len() < MAX_RECYCLED_PIXEL_BUFFERS {
                self.recycled_shells.push(arc);
            }
            buf.clear();
            buf.resize(exact_bytes, 0);
            return buf;
        }
        alloc::vec![0u8; exact_bytes]
    }

    /// The guest continues from its memory, because the person opened the program of this launch. The guest
    /// shows all its windows again before its next poll, in their old order. Those of the other programs
    /// are behind.
    pub fn comes_first(&mut self, launch: u32) {
        self.first = Some(launch);
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    pub fn windows(&self) -> &[MappedSurfaceV2] {
        &self.windows
    }

    pub fn has_pending_events(&self) -> bool {
        !self.poll_queue.is_empty()
    }

    pub fn by_host_id(&self, host_id: HostWindowId) -> Option<&MappedSurfaceV2> {
        if let Some(win) = self.windows.get(self.last_host_idx)
            && win.host_id == host_id
        {
            return Some(win);
        }
        self.windows.iter().find(|w| w.host_id == host_id)
    }

    fn window_index_by_host(&mut self, host_id: HostWindowId) -> Option<usize> {
        if let Some(win) = self.windows.get(self.last_host_idx)
            && win.host_id == host_id
        {
            return Some(self.last_host_idx);
        }
        let idx = self.windows.iter().position(|w| w.host_id == host_id)?;
        self.last_host_idx = idx;
        Some(idx)
    }

    fn window_index_by_local_token(&mut self, local_win_id: u32, host_token: u64) -> Option<usize> {
        if let Some(win) = self.windows.get(self.last_host_idx)
            && win.local_win_id == local_win_id
            && win.host_token == host_token
        {
            return Some(self.last_host_idx);
        }
        let idx = self
            .windows
            .iter()
            .position(|w| w.local_win_id == local_win_id && w.host_token == host_token)?;
        self.last_host_idx = idx;
        Some(idx)
    }

    pub fn by_local_id(&self, local_win_id: u32) -> Option<&MappedSurfaceV2> {
        self.windows.iter().find(|w| w.local_win_id == local_win_id)
    }

    /// Processes a validated `HC_WINDOW_META_V2` descriptor. `alloc_host_id` supplies the shell's
    /// monotonic opaque [`HostWindowId`] on `OP_MAP`.
    pub fn handle_meta<F>(&mut self, meta: &WindowMetaV2, mut alloc_host_id: F) -> MetaResultV2
    where
        F: FnMut() -> HostWindowId,
    {
        if !meta.validate() {
            return MetaResultV2::Rejected;
        }
        let Some(op) = MetaOpV2::from_u32(meta.op) else {
            return MetaResultV2::Rejected;
        };
        match op {
            MetaOpV2::Map => {
                if self.windows.len() >= MAX_WINDOWS_PER_SESSION
                    || self
                        .windows
                        .iter()
                        .any(|w| w.local_win_id == meta.local_win_id)
                {
                    return MetaResultV2::Rejected;
                }
                let parent_host_id = if meta.parent_local_id != 0 {
                    let Some(parent) = self.by_local_id(meta.parent_local_id) else {
                        return MetaResultV2::Rejected;
                    };
                    Some(parent.host_id)
                } else {
                    None
                };
                let modal_scope = match meta.modal_scope {
                    1 => match parent_host_id {
                        Some(pid) => ModalScope::Window(pid),
                        None => return MetaResultV2::Rejected,
                    },
                    2 => ModalScope::Run(crate::focus_contract::RunId(u64::from(meta.launch_id))),
                    _ => ModalScope::None,
                };
                let host_id = alloc_host_id();
                let host_token = self.next_token;
                self.next_token = self.next_token.wrapping_add(1).max(1);
                let anchor = ((meta.flags & META_FLAG_ANCHOR_RECT) != 0).then_some(LogicalRect {
                    x: meta.anchor_x,
                    y: meta.anchor_y,
                    w: meta.anchor_w,
                    h: meta.anchor_h,
                });
                self.windows.push(MappedSurfaceV2 {
                    host_id,
                    host_token,
                    local_win_id: meta.local_win_id,
                    parent_host_id,
                    launch_id: meta.launch_id,
                    is_behind: self.first.is_some_and(|first| first != meta.launch_id),
                    kind: meta.decoded_kind(),
                    modal_scope,
                    has_frame: (meta.flags & META_FLAG_HAS_FRAME) != 0,
                    resizable: meta.resizable(),
                    min_size: (meta.min_w, meta.min_h),
                    grab_input: (meta.flags & META_FLAG_GRAB_INPUT) != 0,
                    title: meta.title_str(),
                    app_id: meta.app_id_str(),
                    anchor,
                    newest_accepted_seq: 0,
                    front: None,
                    pending: None,
                    placeholder: None,
                    seen_ns: None,
                    is_open: false,
                    has_queued_resize: false,
                    has_queued_place: false,
                    sizes: WindowSizes::new(),
                });
                self.last_host_idx = self.windows.len() - 1;
                MetaResultV2::Mapped {
                    host_id,
                    host_token,
                }
            }
            MetaOpV2::Update => {
                let Some(target_idx) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                let target_host_id = self.windows[target_idx].host_id;
                let new_parent_host_id = if meta.parent_local_id != 0 {
                    let Some(parent) = self.by_local_id(meta.parent_local_id) else {
                        return MetaResultV2::Rejected;
                    };
                    if parent.host_id == target_host_id {
                        return MetaResultV2::Rejected;
                    }
                    // Reject parent updates that would introduce an ancestor cycle.
                    let mut cur = parent.parent_host_id;
                    let mut steps = 0usize;
                    while let Some(anc) = cur {
                        if anc == target_host_id || steps > self.windows.len() {
                            return MetaResultV2::Rejected;
                        }
                        cur = self.by_host_id(anc).and_then(|w| w.parent_host_id);
                        steps += 1;
                    }
                    Some(parent.host_id)
                } else {
                    None
                };
                let new_modal_scope = match meta.modal_scope {
                    1 => match new_parent_host_id {
                        Some(pid) => ModalScope::Window(pid),
                        None => return MetaResultV2::Rejected,
                    },
                    2 => ModalScope::Run(crate::focus_contract::RunId(u64::from(meta.launch_id))),
                    _ => ModalScope::None,
                };
                let win = &mut self.windows[target_idx];
                win.parent_host_id = new_parent_host_id;
                win.kind = meta.decoded_kind();
                win.modal_scope = new_modal_scope;
                let new_title = meta.title_slice();
                if !new_title.is_empty() && win.title != new_title {
                    win.title.clear();
                    win.title.push_str(new_title);
                }
                let new_app_id = meta.app_id_slice();
                if !new_app_id.is_empty() && win.app_id != new_app_id {
                    win.app_id.clear();
                    win.app_id.push_str(new_app_id);
                }
                win.has_frame = (meta.flags & META_FLAG_HAS_FRAME) != 0;
                win.resizable = meta.resizable();
                win.min_size = (meta.min_w, meta.min_h);
                win.grab_input = (meta.flags & META_FLAG_GRAB_INPUT) != 0;
                if (meta.flags & META_FLAG_ANCHOR_RECT) != 0 {
                    win.anchor = Some(LogicalRect {
                        x: meta.anchor_x,
                        y: meta.anchor_y,
                        w: meta.anchor_w,
                        h: meta.anchor_h,
                    });
                }
                MetaResultV2::Updated(win.host_id)
            }
            MetaOpV2::Unmap => {
                let Some(pos) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                let mut removed = self.windows.remove(pos);
                self.last_host_idx = 0;
                for child in &mut self.windows {
                    if child.parent_host_id == Some(removed.host_id) {
                        child.parent_host_id = None;
                    }
                    if child.modal_scope == ModalScope::Window(removed.host_id) {
                        child.modal_scope = ModalScope::None;
                    }
                }
                self.release_window_bytes(&mut removed);
                self.poll_queue.retain(|ev| {
                    !(ev.local_win_id() == removed.local_win_id && ev.r8 == removed.host_token)
                });
                MetaResultV2::Unmapped(removed.host_id)
            }
            MetaOpV2::StartMove => {
                let Some(idx) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                MetaResultV2::StartMove(self.windows[idx].host_id)
            }
            MetaOpV2::StartResize => {
                let Some(idx) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                MetaResultV2::StartResize {
                    host_id: self.windows[idx].host_id,
                    edges: meta.configure_serial,
                }
            }
            MetaOpV2::AckConfigure => {
                let Some(idx) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                let win = &mut self.windows[idx];
                win.sizes.numbered |= meta.configure_serial >> REQUEST_SHIFT != 0;
                MetaResultV2::AckedConfigure {
                    host_id: win.host_id,
                    serial: meta.configure_serial,
                }
            }
            MetaOpV2::Minimize | MetaOpV2::SetMaximized | MetaOpV2::SetFullscreen => {
                // A dialog goes to the dock with the window that it blocks. It keeps its size.
                let fits = |kind| match op {
                    MetaOpV2::Minimize => is_v2_focus_eligible(kind),
                    _ => kind == WindowKind::Normal,
                };
                let Some(idx) =
                    self.window_index_by_local_token(meta.local_win_id, meta.host_token)
                else {
                    return MetaResultV2::Rejected;
                };
                let win = &self.windows[idx];
                if !fits(win.kind) {
                    return MetaResultV2::Rejected;
                }
                match op {
                    MetaOpV2::Minimize => MetaResultV2::Minimize(win.host_id),
                    MetaOpV2::SetMaximized => MetaResultV2::SetMaximized {
                        host_id: win.host_id,
                        on: meta.configure_serial != 0,
                    },
                    _ => MetaResultV2::SetFullscreen {
                        host_id: win.host_id,
                        on: meta.configure_serial != 0,
                    },
                }
            }
        }
    }

    /// Configures whether `host_id` tags presented frames with resize request numbers, retiring
    /// any open or queued resize requests from a prior connection so the reconnected guest starts
    /// with a clean resize state.
    pub fn set_window_numbered_resizes(&mut self, host_id: HostWindowId, numbered: bool) -> bool {
        let Some(idx) = self.window_index_by_host(host_id) else {
            return false;
        };
        let win = &mut self.windows[idx];
        let (local_id, token) = (win.local_win_id, win.host_token);
        win.sizes.set_numbered(numbered);
        if win.has_queued_resize {
            win.has_queued_resize = false;
            self.poll_queue.retain(|ev| {
                !(ev.kind() == RESIZE && ev.local_win_id() == local_id && ev.r8 == token)
            });
        }
        true
    }

    /// Drops an open resize request that could not be delivered to the guest (e.g., discarded
    /// while the session was locked or TCP urgent TX was full).
    pub fn retire_resize_request(&mut self, host_id: HostWindowId, request: u32) -> bool {
        if request == 0 {
            return false;
        }
        let Some(idx) = self.window_index_by_host(host_id) else {
            return false;
        };
        let win = &mut self.windows[idx];
        let before = win.sizes.open.len();
        win.sizes.open.retain(|open| open.0 != request);
        win.sizes.open.len() != before
    }

    fn validate_present_target(
        &mut self,
        desc: &PresentV2,
        pixel_len: usize,
    ) -> Result<(PixelFormatV2, usize, usize), PresentResultV2> {
        if !desc.validate() {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(PresentResultV2::RejectedInvalid);
        }
        let Some(fmt) = PixelFormatV2::from_u32(desc.pixel_format) else {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(PresentResultV2::RejectedInvalid);
        };
        if fmt != PixelFormatV2::VenusResId {
            let Some(expected) = desc.tight_pixel_bytes() else {
                self.rejected_presents = self.rejected_presents.saturating_add(1);
                return Err(PresentResultV2::RejectedInvalid);
            };
            if pixel_len != expected {
                self.rejected_presents = self.rejected_presents.saturating_add(1);
                return Err(PresentResultV2::RejectedInvalid);
            }
        }
        let Some(idx) = self.window_index_by_local_token(desc.local_win_id, desc.host_token) else {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(PresentResultV2::RejectedStaleToken);
        };

        let win = &self.windows[idx];
        if desc.commit_seq <= win.newest_accepted_seq {
            return Err(PresentResultV2::DroppedOutOfOrder);
        }

        let old_pending_bytes = win.pending.as_ref().map_or(0, |f| f.retained_bytes());
        let projected = self
            .retained_bytes
            .saturating_sub(old_pending_bytes)
            .saturating_add(pixel_len);
        if projected > self.byte_budget {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(PresentResultV2::RejectedBudgetExceeded);
        }
        Ok((fmt, idx, projected))
    }

    #[inline]
    fn update_frame_meta(slot: &mut FrameV2, desc: &PresentV2, fmt: PixelFormatV2) {
        slot.commit_seq = desc.commit_seq;
        slot.pixel_format = fmt;
        slot.raster_w = desc.raster_w;
        slot.raster_h = desc.raster_h;
        slot.logical_buffer_w = desc.logical_buffer_w;
        slot.logical_buffer_h = desc.logical_buffer_h;
        slot.geom_x = desc.geom_x as u32;
        slot.geom_y = desc.geom_y as u32;
        slot.geom_w = desc.geom_w;
        slot.geom_h = desc.geom_h;
        slot.opaque_flags = desc.opaque_flags;
    }

    /// Commits a presented frame for `(desc.local_win_id, desc.host_token)` by copying `src_pixels`
    /// into a recycled frame/buffer from the internal pool (zero allocations / zero page faults in
    /// steady state at 60 Hz).
    pub fn present_copy(&mut self, desc: &PresentV2, src_pixels: &[u8]) -> PresentResultV2 {
        let (fmt, idx, projected) = match self.validate_present_target(desc, src_pixels.len()) {
            Ok(v) => v,
            Err(res) => return res,
        };
        let frame = if let Some(mut arc) = self.take_recycled_frame(src_pixels.len())
            && let Some(slot) = Arc::get_mut(&mut arc)
        {
            Self::update_frame_meta(slot, desc, fmt);
            slot.pixels.clear();
            slot.pixels.extend_from_slice(src_pixels);
            arc
        } else {
            Arc::new(Self::build_frame_value(desc, fmt, src_pixels.to_vec()))
        };
        self.commit_validated_arc(desc, idx, projected, frame)
    }

    /// Commits a presented frame for `(desc.local_win_id, desc.host_token)` by swapping `pixels`
    /// with a recycled frame buffer in O(1), avoiding both allocation and pixel copying in steady
    /// state. On rejection or out-of-order drop, `pixels` is left untouched.
    pub fn present_swap(&mut self, desc: &PresentV2, pixels: &mut Vec<u8>) -> PresentResultV2 {
        let (fmt, idx, projected) = match self.validate_present_target(desc, pixels.len()) {
            Ok(v) => v,
            Err(res) => return res,
        };
        let recycled = if pixels.is_empty() {
            self.recycled_shells.pop()
        } else {
            self.take_recycled_frame(pixels.len())
        };
        let frame = if let Some(mut arc) = recycled
            && let Some(slot) = Arc::get_mut(&mut arc)
        {
            Self::update_frame_meta(slot, desc, fmt);
            core::mem::swap(&mut slot.pixels, pixels);
            arc
        } else {
            Arc::new(Self::build_frame_value(desc, fmt, core::mem::take(pixels)))
        };
        self.commit_validated_arc(desc, idx, projected, frame)
    }

    #[inline]
    fn build_frame_value(desc: &PresentV2, fmt: PixelFormatV2, pixels: Vec<u8>) -> FrameV2 {
        FrameV2 {
            commit_seq: desc.commit_seq,
            pixel_format: fmt,
            raster_w: desc.raster_w,
            raster_h: desc.raster_h,
            logical_buffer_w: desc.logical_buffer_w,
            logical_buffer_h: desc.logical_buffer_h,
            geom_x: desc.geom_x as u32,
            geom_y: desc.geom_y as u32,
            geom_w: desc.geom_w,
            geom_h: desc.geom_h,
            opaque_flags: desc.opaque_flags,
            pixels,
        }
    }

    fn commit_validated_arc(
        &mut self,
        desc: &PresentV2,
        idx: usize,
        projected: usize,
        frame: Arc<FrameV2>,
    ) -> PresentResultV2 {
        let win = &mut self.windows[idx];
        win.newest_accepted_seq = desc.commit_seq;
        win.sizes.show((desc.geom_w, desc.geom_h), desc.request);
        let old_pending = win.pending.replace(frame);
        let host_id = win.host_id;
        if let Some(prev) = old_pending {
            self.recycle_frame(prev);
        }
        self.retained_bytes = projected;
        PresentResultV2::Accepted {
            host_id,
            commit_seq: desc.commit_seq,
        }
    }

    /// Commits a presented frame for `(desc.local_win_id, desc.host_token)` under the hard
    /// per-session byte budget. Drops out-of-order `commit_seq` against the newest accepted seq
    /// across both `front` and `pending`.
    pub fn present(&mut self, desc: &PresentV2, pixels: Vec<u8>) -> PresentResultV2 {
        let (fmt, idx, projected) = match self.validate_present_target(desc, pixels.len()) {
            Ok(v) => v,
            Err(res) => return res,
        };
        let frame = if let Some(mut arc) = self
            .recycled_shells
            .pop()
            .or_else(|| self.recycled_frames.pop())
            && let Some(slot) = Arc::get_mut(&mut arc)
        {
            *slot = Self::build_frame_value(desc, fmt, pixels);
            arc
        } else {
            Arc::new(Self::build_frame_value(desc, fmt, pixels))
        };
        self.commit_validated_arc(desc, idx, projected, frame)
    }

    fn latch_front_inner(&mut self, host_id: HostWindowId) -> Option<usize> {
        let idx = self.window_index_by_host(host_id)?;
        let prev_front = {
            let win = &mut self.windows[idx];
            win.pending
                .take()
                .and_then(|next_frame| win.front.replace(next_frame))
        };
        if let Some(prev_front) = prev_front {
            self.retained_bytes = self
                .retained_bytes
                .saturating_sub(prev_front.retained_bytes());
            self.recycle_frame(prev_front);
        }
        Some(idx)
    }

    /// Promotes any `pending` frame of `host_id` to `front` and borrows it without incrementing
    /// `Arc` refcounts or keeping retired buffers alive.
    pub fn latch_front_ref(&mut self, host_id: HostWindowId) -> Option<&FrameV2> {
        let idx = self.latch_front_inner(host_id)?;
        self.windows[idx].front.as_deref()
    }

    /// Promotes any `pending` frame of `host_id` to `front` and returns an immutable `Arc`
    /// snapshot safe to pass to compositing or capture without locking across presents.
    pub fn latch_front(&mut self, host_id: HostWindowId) -> Option<Arc<FrameV2>> {
        let idx = self.latch_front_inner(host_id)?;
        self.windows[idx].front.clone()
    }

    /// Returns true when the desktop should show this window.
    pub fn opens(&mut self, host_id: HostWindowId, now_ns: u64) -> bool {
        self.window_index_by_host(host_id)
            .is_some_and(|idx| self.windows[idx].opens(now_ns))
    }

    /// Enqueues a targeted `POLL_V2` event for `host_id` and keeps the total queue depth bounded.
    /// A `MOTION` replaces the last event when this is a `MOTION` of the same window token. A
    /// `RESIZE` or a `PLACE` replaces the one of the same window token at any place of the queue.
    pub fn push_event(
        &mut self,
        host_id: HostWindowId,
        kind: u16,
        a: u32,
        b: u32,
        scale_milli: u64,
        state_flags: u64,
    ) -> bool {
        let Some(idx) = self.window_index_by_host(host_id) else {
            return false;
        };
        let win = &mut self.windows[idx];
        let (id, token) = (win.local_win_id, win.host_token);
        let encode =
            |kind, (a, b), flags| PollEventV2::encode(kind, a, b, id, token, scale_milli, flags);
        let Some(mut ev) = encode(kind, (a, b), state_flags) else {
            return false;
        };
        let correction = if kind == FOCUS {
            win.sizes.correct()
        } else {
            None
        }
        .and_then(|size| encode(RESIZE, size, win.sizes.flags));
        let same = |old: &PollEventV2, kind| {
            old.kind() == kind && old.local_win_id() == ev.local_win_id() && old.r8 == ev.r8
        };
        if kind == MOTION
            && let Some(last) = self.poll_queue.back_mut()
            && same(last, MOTION)
        {
            *last = ev;
            return true;
        }
        if kind == PLACE {
            if win.has_queued_place {
                self.poll_queue.retain(|old| !same(old, PLACE));
            }
            win.has_queued_place = true;
        } else if kind == RESIZE || correction.is_some() {
            if win.has_queued_resize
                && let Some(old) = self.poll_queue.iter().position(|old| same(old, RESIZE))
                && let Some(old) = self.poll_queue.remove(old)
            {
                // The guest never sees this request, so no answer comes.
                win.sizes
                    .open
                    .retain(|open| u64::from(open.0) != old.r10 >> REQUEST_SHIFT);
            }
            win.has_queued_resize = true;
        }
        if kind == RESIZE {
            self.size_request = self.size_request.wrapping_add(1).max(1);
            win.sizes.ask((a, b), state_flags, self.size_request);
            ev.r10 |= u64::from(self.size_request) << REQUEST_SHIFT;
        }
        for ev in correction.into_iter().chain([ev]) {
            self.queue_event(ev);
        }
        true
    }

    fn clear_queued_flag(&mut self, ev: &PollEventV2) {
        let kind = ev.kind();
        if kind != RESIZE && kind != PLACE {
            return;
        }
        if let Some(w) = self
            .windows
            .iter_mut()
            .find(|w| w.local_win_id == ev.local_win_id() && w.host_token == ev.r8)
        {
            if kind == RESIZE {
                w.has_queued_resize = false;
            } else {
                w.has_queued_place = false;
            }
        }
    }

    fn queue_event(&mut self, ev: PollEventV2) {
        if self.poll_queue.len() >= MAX_POLL_V2_QUEUE {
            self.dropped_events = self.dropped_events.saturating_add(1);
            // The guest must hear each size and place. The queue has at most one of them for each window.
            let oldest =
                |lose: fn(u16) -> bool| self.poll_queue.iter().position(|e| lose(e.kind()));
            if let Some(pos) = oldest(|kind| kind == MOTION)
                .or_else(|| oldest(|kind| !matches!(kind, RESIZE | PLACE)))
                && let Some(ev) = self.poll_queue.remove(pos)
            {
                self.clear_queued_flag(&ev);
            }
        }
        self.poll_queue.push_back(ev);
    }

    /// Selects which mapped windows should receive a session/program-wide [`CLOSE_REQUEST`]
    /// during Quit or Reboot without dismissing open child/modal confirmation dialogs.
    ///
    /// Emits every mapped `Normal` window (or standalone `Dialog` with no mapped parent) that is
    /// not currently blocked by an open child dialog or run-modal dialog of the same launch.
    /// Returns the topmost preserved open child/modal dialog, if any, so the desktop can focus it.
    pub fn session_close_targets(
        &self,
        mut emit: impl FnMut(HostWindowId),
    ) -> Option<HostWindowId> {
        const { assert!(MAX_WINDOWS_PER_SESSION <= 64) };
        let len = self.windows.len();
        if len == 0 {
            return None;
        }
        let is_closeable =
            |w: &MappedSurfaceV2| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog);
        let parent_index = |w: &MappedSurfaceV2| -> Option<usize> {
            let pid = w.parent_host_id?;
            self.windows
                .iter()
                .position(|cand| cand.host_id == pid && is_closeable(cand))
        };

        // Pass 1: identify open child dialogs and mark blocked ancestors + run-modal peers in u64 bitsets.
        let mut child_dialog_mask = 0u64;
        let mut blocked_mask = 0u64;
        let mut preserved_dialog: Option<HostWindowId> = None;

        for (i, w) in self.windows.iter().enumerate() {
            if w.kind != WindowKind::Dialog {
                continue;
            }
            let Some(mut cur) = parent_index(w) else {
                continue;
            };
            // Guard against any parent cycle.
            let mut cyclic = false;
            let mut check = cur;
            for _ in 0..len {
                if check == i {
                    cyclic = true;
                    break;
                }
                let Some(next) = parent_index(&self.windows[check]) else {
                    break;
                };
                check = next;
            }
            if cyclic {
                continue;
            }
            child_dialog_mask |= 1u64 << i;
            preserved_dialog = Some(w.host_id);
            for _ in 0..len {
                blocked_mask |= 1u64 << cur;
                let Some(next) = parent_index(&self.windows[cur]) else {
                    break;
                };
                cur = next;
            }
            if matches!(w.modal_scope, ModalScope::Run(_)) && w.launch_id != 0 {
                for (k, peer) in self.windows.iter().enumerate() {
                    if k != i && is_closeable(peer) && peer.launch_id == w.launch_id {
                        blocked_mask |= 1u64 << k;
                    }
                }
            }
        }

        let skip_mask = child_dialog_mask | blocked_mask;
        for (i, w) in self.windows.iter().enumerate() {
            if !is_closeable(w) || (skip_mask & (1u64 << i)) != 0 {
                continue;
            }
            emit(w.host_id);
        }
        preserved_dialog
    }

    /// Pops the next targeted `POLL_V2` event (or [`PollEventV2::EMPTY`] when idle).
    pub fn poll_event(&mut self) -> PollEventV2 {
        if !self.windows.is_empty() {
            self.first = None;
        }
        let Some(ev) = self.poll_queue.pop_front() else {
            return PollEventV2::EMPTY;
        };
        self.clear_queued_flag(&ev);
        ev
    }

    /// Returns whether `kind` is a valid v1/v2 wire event kind.
    pub const fn is_known_event_kind(kind: u16) -> bool {
        matches!(
            kind,
            MOTION
                | BUTTON
                | KEY
                | WHEEL
                | RESIZE
                | FOCUS
                | TICK
                | CTL
                | CLOSE_REQUEST
                | POINTER_LEAVE
                | KEYBOARD
                | PLACE
                | PING
        )
    }

    fn release_window_bytes(&mut self, win: &mut MappedSurfaceV2) {
        if let Some(f) = win.front.take() {
            self.retained_bytes = self.retained_bytes.saturating_sub(f.retained_bytes());
            self.recycle_frame(f);
        }
        if let Some(f) = win.pending.take() {
            self.retained_bytes = self.retained_bytes.saturating_sub(f.retained_bytes());
            self.recycle_frame(f);
        }
    }
}

fn decode_c_utf8_str(bytes: &[u8]) -> &str {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..len]).unwrap_or("").trim()
}
