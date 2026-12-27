#![forbid(unsafe_code)]
//! Multi-monitor virtual workspace management, deterministic window tiling/snapping,
//! security-ordered compositor z-stack, fullscreen direct-scanout eligibility, monitor hotplug
//! rescue/restoration, and CRC32-authenticated persistent app layout memory (`CRNWSP01`).
//!
//! Pure `no_std + alloc` with `#![forbid(unsafe_code)]` and zero heap allocation on the
//! steady-state z-order evaluation hot path (`compute_z_order_into`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::openai_sse::{push_i32_dec, push_u64_dec};

const _: () = assert!(MAX_WINDOWS <= 256);
const _: () = assert!(MAX_MONITORS <= 8);

/// Binary magic header for the CRC32-authenticated per-app workspace layout store.
pub const WORKSPACE_LAYOUT_MAGIC: &[u8; 8] = b"CRNWSP01";
/// Current wire format version for `CRNWSP01` layout persistence.
pub const WORKSPACE_LAYOUT_VERSION: u32 = 1;
/// Minimum legal virtual workspace index (`1..=9`).
pub const MIN_WORKSPACE_INDEX: u8 = 1;
/// Maximum legal virtual workspace index (`1..=9`).
pub const MAX_WORKSPACE_INDEX: u8 = 9;
/// Maximum simultaneously attached logical monitors.
pub const MAX_MONITORS: usize = 8;
/// Maximum tracked live windows across all monitors and workspaces.
pub const MAX_WINDOWS: usize = 256;
/// Maximum remembered per-app window layout records persisted in `CRNWSP01`.
pub const MAX_REMEMBERED_APPS: usize = 128;
/// Maximum wire byte size of an encoded `CRNWSP01` blob.
pub const MAX_LAYOUT_STORE_BYTES: usize = 64 * 1024;
/// Global minimum logical window width in logical pixels.
pub const MIN_WINDOW_WIDTH: u32 = 200;
/// Global minimum logical window height in logical pixels.
pub const MIN_WINDOW_HEIGHT: u32 = 120;
/// Minimum visible titlebar grab height guaranteed inside the safe work area.
pub const TITLEBAR_VISIBLE_MIN_PX: u32 = 36;
/// Minimum valid monitor DPI scale percentage (`50%`).
pub const MIN_DPI_SCALE_PCT: u16 = 50;
/// Maximum valid monitor DPI scale percentage (`400%`).
pub const MAX_DPI_SCALE_PCT: u16 = 400;

const PIP_MIN_WIDTH: u32 = 240;
const PIP_MAX_WIDTH: u32 = 640;
const PIP_MIN_HEIGHT: u32 = 135;
const PIP_MAX_HEIGHT: u32 = 360;
const PIP_MARGIN_PX: u32 = 16;

/// Non-zero unique identifier for a logical display output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonitorId(pub u32);

impl MonitorId {
    /// Creates a validated non-zero monitor identifier.
    pub fn new(id: u32) -> Result<Self, WorkspacePolicyError> {
        if id == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("monitor_id"));
        }
        Ok(Self(id))
    }

    /// Returns the raw numeric monitor identifier.
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Non-zero unique identifier for a managed desktop window or overlay surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowId(pub u64);

impl WindowId {
    /// Creates a validated non-zero window identifier.
    pub fn new(id: u64) -> Result<Self, WorkspacePolicyError> {
        if id == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("window_id"));
        }
        Ok(Self(id))
    }

    /// Returns the raw numeric window identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Validated virtual workspace index (`1..=9`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkspaceId(u8);

impl WorkspaceId {
    /// Workspace 1 (default initial workspace).
    pub const ONE: Self = Self(1);

    /// Creates a validated workspace identifier in `1..=9`.
    pub fn new(index: u8) -> Result<Self, WorkspacePolicyError> {
        if !(MIN_WORKSPACE_INDEX..=MAX_WORKSPACE_INDEX).contains(&index) {
            return Err(WorkspacePolicyError::InvalidWorkspace(index));
        }
        Ok(Self(index))
    }

    /// Returns the 1-based workspace number (`1..=9`).
    pub const fn index(self) -> u8 {
        self.0
    }
}

/// Stable non-zero 64-bit hash identifying an application across sessions (app-agnostic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AppKeyHash(pub u64);

impl AppKeyHash {
    /// Creates a validated non-zero application key hash.
    pub fn new(hash: u64) -> Result<Self, WorkspacePolicyError> {
        if hash == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("app_key_hash"));
        }
        Ok(Self(hash))
    }

    /// Computes a deterministic non-zero FNV-1a 64-bit hash from an app identifier string.
    pub fn from_app_id(app_id: &str) -> Self {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in app_id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        if h == 0 {
            h = 1;
        }
        Self(h)
    }

    /// Returns the raw 64-bit hash value.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Axis-aligned rectangle in virtual desktop logical pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalRect {
    /// Left logical coordinate (may be negative for monitors positioned left of primary).
    pub x: i32,
    /// Top logical coordinate.
    pub y: i32,
    /// Width in logical pixels.
    pub width: u32,
    /// Height in logical pixels.
    pub height: u32,
}

impl LogicalRect {
    /// Constructs a logical rectangle.
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Exclusive right coordinate widened to `i64` to prevent overflow.
    pub const fn right(self) -> i64 {
        (self.x as i64) + (self.width as i64)
    }

    /// Exclusive bottom coordinate widened to `i64` to prevent overflow.
    pub const fn bottom(self) -> i64 {
        (self.y as i64) + (self.height as i64)
    }

    /// Returns `true` when `inner` lies completely inside `self` (both non-empty).
    pub const fn contains_rect(self, inner: Self) -> bool {
        self.width > 0
            && self.height > 0
            && inner.width > 0
            && inner.height > 0
            && (inner.x as i64) >= (self.x as i64)
            && (inner.y as i64) >= (self.y as i64)
            && inner.right() <= self.right()
            && inner.bottom() <= self.bottom()
    }

    /// Returns `true` when `self` completely covers `target`.
    pub const fn covers(self, target: Self) -> bool {
        self.contains_rect(target)
    }

    /// Returns `true` when `self` and `other` share at least one logical pixel.
    pub const fn intersects(self, other: Self) -> bool {
        self.width > 0
            && self.height > 0
            && other.width > 0
            && other.height > 0
            && (self.x as i64) < other.right()
            && (other.x as i64) < self.right()
            && (self.y as i64) < other.bottom()
            && (other.y as i64) < self.bottom()
    }
}

/// Reserved chrome insets on a monitor that tiled, snapped, and maximized windows must never cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkAreaInsets {
    /// Top system status bar height in logical pixels.
    pub top_system_bar: u32,
    /// Bottom dock height in logical pixels.
    pub bottom_dock: u32,
    /// Left edge reserved panel inset in logical pixels.
    pub left_inset: u32,
    /// Right edge reserved panel inset in logical pixels.
    pub right_inset: u32,
}

impl Default for WorkAreaInsets {
    fn default() -> Self {
        Self {
            top_system_bar: 32,
            bottom_dock: 72,
            left_inset: 0,
            right_inset: 0,
        }
    }
}

/// Logical geometry, DPI scale, and safe work-area insets of one display output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorWorkArea {
    /// Unique non-zero monitor identifier.
    pub id: MonitorId,
    /// Full logical bounds of this monitor in the virtual desktop coordinate space.
    pub bounds: LogicalRect,
    /// DPI scale percentage (`50..=400`, e.g., `100` for 1080p, `150` or `200` for 4K HiDPI).
    pub scale_pct: u16,
    /// Reserved system bar and dock insets.
    pub insets: WorkAreaInsets,
    /// Whether this monitor is the primary desktop output.
    pub is_primary: bool,
}

impl MonitorWorkArea {
    /// Computes the safe work area remaining inside system bar, dock, and side insets.
    pub fn safe_work_area(&self) -> Result<LogicalRect, WorkspacePolicyError> {
        if !(MIN_DPI_SCALE_PCT..=MAX_DPI_SCALE_PCT).contains(&self.scale_pct) {
            return Err(WorkspacePolicyError::InvalidMonitorGeometry(
                "scale_pct must be within 50..=400",
            ));
        }
        let horiz = self
            .insets
            .left_inset
            .checked_add(self.insets.right_inset)
            .ok_or(WorkspacePolicyError::InvalidMonitorGeometry(
                "horizontal inset overflow",
            ))?;
        let vert = self
            .insets
            .top_system_bar
            .checked_add(self.insets.bottom_dock)
            .ok_or(WorkspacePolicyError::InvalidMonitorGeometry(
                "vertical inset overflow",
            ))?;
        let width = self.bounds.width.checked_sub(horiz).ok_or(
            WorkspacePolicyError::InvalidMonitorGeometry("horizontal insets exceed monitor width"),
        )?;
        let height = self.bounds.height.checked_sub(vert).ok_or(
            WorkspacePolicyError::InvalidMonitorGeometry("vertical insets exceed monitor height"),
        )?;
        if width < MIN_WINDOW_WIDTH || height < MIN_WINDOW_HEIGHT {
            return Err(WorkspacePolicyError::InvalidMonitorGeometry(
                "safe work area smaller than minimum window size",
            ));
        }
        let x = self
            .bounds
            .x
            .checked_add(self.insets.left_inset as i32)
            .ok_or(WorkspacePolicyError::InvalidMonitorGeometry(
                "safe work area x overflow",
            ))?;
        let y = self
            .bounds
            .y
            .checked_add(self.insets.top_system_bar as i32)
            .ok_or(WorkspacePolicyError::InvalidMonitorGeometry(
                "safe work area y overflow",
            ))?;
        Ok(LogicalRect::new(x, y, width, height))
    }
}

/// Security-ordered compositor z-stack layer (strictly monotonic from bottom to top).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum WindowLayer {
    /// Wallpaper / background canvas.
    Background = 0,
    /// Desktop widget pinned below normal application windows.
    BottomWidget = 1,
    /// Standard application window.
    NormalWindow = 2,
    /// Floating utility or picture-in-picture window pinned above normal windows.
    AlwaysOnTop = 3,
    /// System chrome (top status bar, dock, notification overlay).
    SystemChrome = 4,
    /// Transient context or dropdown popup menu.
    PopupMenu = 5,
    /// Dedicated fullscreen OSD / compositor overlay (e.g., volume/brightness HUD).
    FullscreenOverlay = 6,
    /// Security lock screen cover; unconditionally dominates every other surface when active.
    LockScreenCover = 7,
}

impl WindowLayer {
    /// Canonical lowercase layer label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::BottomWidget => "bottom_widget",
            Self::NormalWindow => "normal_window",
            Self::AlwaysOnTop => "always_on_top",
            Self::SystemChrome => "system_chrome",
            Self::PopupMenu => "popup_menu",
            Self::FullscreenOverlay => "fullscreen_overlay",
            Self::LockScreenCover => "lock_screen_cover",
        }
    }

    /// Returns `true` if this layer is sticky across virtual workspace switches.
    pub const fn is_workspace_sticky(self) -> bool {
        matches!(
            self,
            Self::Background
                | Self::BottomWidget
                | Self::SystemChrome
                | Self::FullscreenOverlay
                | Self::LockScreenCover
        )
    }

    /// Returns `true` if a visible surface in this layer occludes unredirected fullscreen scanout.
    pub const fn occludes_direct_scanout(self) -> bool {
        matches!(
            self,
            Self::AlwaysOnTop
                | Self::SystemChrome
                | Self::PopupMenu
                | Self::FullscreenOverlay
                | Self::LockScreenCover
        )
    }
}

/// Deterministic window tiling, snapping, fullscreen, and floating placement zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SnapZone {
    /// Free-floating clamped window geometry.
    Floating = 0,
    /// Left 50% vertical tile inside safe work-area insets.
    LeftHalf = 1,
    /// Right 50% vertical tile inside safe work-area insets.
    RightHalf = 2,
    /// Top-left quadrant inside safe work-area insets.
    TopLeft = 3,
    /// Top-right quadrant inside safe work-area insets.
    TopRight = 4,
    /// Bottom-left quadrant inside safe work-area insets.
    BottomLeft = 5,
    /// Bottom-right quadrant inside safe work-area insets.
    BottomRight = 6,
    /// Maximized inside safe work-area insets (never overlaps bar or dock).
    Maximized = 7,
    /// Full monitor bounds (eligible for unredirected direct scanout when opaque & unoccluded).
    Fullscreen = 8,
    /// Compact picture-in-picture overlay anchored in the bottom-right corner of the work area.
    PictureInPicture = 9,
}

impl SnapZone {
    /// Decodes a snap zone discriminant from its wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Floating),
            1 => Some(Self::LeftHalf),
            2 => Some(Self::RightHalf),
            3 => Some(Self::TopLeft),
            4 => Some(Self::TopRight),
            5 => Some(Self::BottomLeft),
            6 => Some(Self::BottomRight),
            7 => Some(Self::Maximized),
            8 => Some(Self::Fullscreen),
            9 => Some(Self::PictureInPicture),
            _ => None,
        }
    }

    /// Canonical lowercase snap zone label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Floating => "floating",
            Self::LeftHalf => "left_half",
            Self::RightHalf => "right_half",
            Self::TopLeft => "top_left",
            Self::TopRight => "top_right",
            Self::BottomLeft => "bottom_left",
            Self::BottomRight => "bottom_right",
            Self::Maximized => "maximized",
            Self::Fullscreen => "fullscreen",
            Self::PictureInPicture => "picture_in_picture",
        }
    }
}

/// Reason why unredirected fullscreen direct scanout was denied for a monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectScanoutDenied {
    /// Security lock screen is active: direct scanout is unconditionally forbidden.
    LockScreenActive,
    /// No visible, focused fullscreen window exists on the active workspace of this monitor.
    NoFocusedFullscreenWindow,
    /// The focused fullscreen window is translucent and requires compositor blending/glass.
    SurfaceNotOpaque,
    /// The fullscreen window geometry does not cover the full monitor bounds.
    DoesNotCoverMonitor,
    /// An active higher-priority overlay layer (`SystemChrome`, `PopupMenu`, `FullscreenOverlay`,
    /// or `LockScreenCover`) is visible above the fullscreen surface.
    OccludedByLayer(WindowLayer),
}

/// Compositor direct-scanout / zero-backdrop-blur eligibility decision for a monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectScanoutDecision {
    /// Monitor may scan out the opaque fullscreen surface directly with zero glass blur overhead.
    Eligible {
        /// Target monitor identifier.
        monitor_id: MonitorId,
        /// Qualifying fullscreen window identifier.
        window_id: WindowId,
        /// Always `true`: backdrop glass blur is bypassed.
        bypass_backdrop_blur: bool,
    },
    /// Monitor must stay on the normal composited Liquid Glass pipeline.
    Denied(DirectScanoutDenied),
}

/// Request specification for opening a managed window or overlay surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSpec {
    /// Unique non-zero window identifier.
    pub window_id: WindowId,
    /// App-agnostic identifier hash used for persistent layout memory.
    pub app_key_hash: AppKeyHash,
    /// Requested target monitor (`None` selects the primary monitor).
    pub monitor_id: Option<MonitorId>,
    /// Requested virtual workspace (`None` selects the target monitor's active workspace).
    pub workspace_id: Option<WorkspaceId>,
    /// Security z-order layer.
    pub layer: WindowLayer,
    /// Initial snap or tiling zone.
    pub snap_zone: SnapZone,
    /// Requested floating geometry (clamped into the monitor work area).
    pub floating_rect: LogicalRect,
    /// Minimum logical `(width, height)` clamp.
    pub min_size: (u32, u32),
    /// Optional maximum logical `(width, height)` clamp.
    pub max_size: Option<(u32, u32)>,
    /// Whether the surface is fully opaque (required for fullscreen direct scanout).
    pub opaque: bool,
    /// Whether this window can receive keyboard focus.
    pub focusable: bool,
    /// When `true`, consults remembered `CRNWSP01` layout memory before falling back to request defaults.
    pub use_remembered_layout: bool,
}

/// Live resolved placement state of a managed window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPlacement {
    /// Unique window identifier.
    pub window_id: WindowId,
    /// Owning application key hash.
    pub app_key_hash: AppKeyHash,
    /// Current hosting monitor.
    pub monitor_id: MonitorId,
    /// Original preferred monitor remembered across hotplug unplug/reconnect events.
    pub preferred_monitor_id: MonitorId,
    /// Assigned virtual workspace (`1..=9`).
    pub workspace_id: WorkspaceId,
    /// Security z-order layer.
    pub layer: WindowLayer,
    /// Active tiling/snapping zone.
    pub snap_zone: SnapZone,
    /// Resolved logical bounds currently displayed on screen.
    pub rect: LogicalRect,
    /// Last non-tiled floating bounds preserved for un-snapping and persistence.
    pub floating_rect: LogicalRect,
    /// Minimum logical `(width, height)`.
    pub min_size: (u32, u32),
    /// Optional maximum logical `(width, height)`.
    pub max_size: Option<(u32, u32)>,
    /// Whether the window surface is fully opaque.
    pub opaque: bool,
    /// Whether the window can receive keyboard focus.
    pub focusable: bool,
    /// Whether the window is currently minimized.
    pub minimized: bool,
    /// Whether the window is visible (non-hidden).
    pub visible: bool,
    /// Monotonic MRU focus epoch (higher = more recently focused).
    pub focus_epoch: u64,
}

/// Single entry written into a caller-supplied slice by [`WorkspaceWindowPolicy::compute_z_order_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZOrderEntry {
    /// Window identifier.
    pub window_id: WindowId,
    /// Hosting monitor identifier.
    pub monitor_id: MonitorId,
    /// Window's workspace identifier.
    pub workspace_id: WorkspaceId,
    /// Security z-order layer.
    pub layer: WindowLayer,
    /// Resolved on-screen bounds.
    pub rect: LogicalRect,
    /// Whether this window currently holds focus on its monitor/workspace.
    pub focused: bool,
    /// `true` only when this surface qualifies for unredirected fullscreen direct scanout.
    pub direct_scanout: bool,
}

impl Default for ZOrderEntry {
    fn default() -> Self {
        Self {
            window_id: WindowId(0),
            monitor_id: MonitorId(0),
            workspace_id: WorkspaceId::ONE,
            layer: WindowLayer::Background,
            rect: LogicalRect::new(0, 0, 0, 0),
            focused: false,
            direct_scanout: false,
        }
    }
}

/// Report emitted when a monitor is attached or reconnected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorAttachReport {
    /// Attached or reconnected monitor identifier.
    pub monitor_id: MonitorId,
    /// Number of previously rescued windows automatically restored to this monitor.
    pub restored_windows: usize,
}

/// Report emitted when a monitor is unplugged and its windows are rescued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotplugMigrationReport {
    /// Removed monitor identifier.
    pub unplugged_monitor: MonitorId,
    /// Surviving monitor that received rescued windows.
    pub target_monitor: MonitorId,
    /// Number of live windows migrated and clamped onto `target_monitor`.
    pub rescued_windows: usize,
}

/// Remembered per-app placement record persisted inside `CRNWSP01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RememberedAppLayout {
    /// Application identifier hash.
    pub app_key_hash: AppKeyHash,
    /// Preferred monitor identifier.
    pub preferred_monitor_id: MonitorId,
    /// Remembered virtual workspace (`1..=9`).
    pub workspace_id: WorkspaceId,
    /// Remembered snap/tiling zone.
    pub snap_zone: SnapZone,
    /// Remembered floating rectangle.
    pub floating_rect: LogicalRect,
    /// Monotonic update sequence for LRU eviction when exceeding [`MAX_REMEMBERED_APPS`].
    pub last_updated_seq: u64,
}

/// Bounded CRC32-authenticated persistent store of per-app layouts (`CRNWSP01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppLayoutStore {
    generation: u64,
    next_seq: u64,
    entries: Vec<RememberedAppLayout>,
}

impl Default for AppLayoutStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AppLayoutStore {
    /// Creates an empty `CRNWSP01` layout store.
    pub const fn new() -> Self {
        Self {
            generation: 0,
            next_seq: 1,
            entries: Vec::new(),
        }
    }

    /// Returns the monotonic mutation generation.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the number of remembered app layout entries (`<= MAX_REMEMBERED_APPS`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no app layouts are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all stored entries and resets generation/sequence while retaining vector capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.generation = 0;
        self.next_seq = 1;
    }

    /// Looks up the remembered layout for `app_key_hash`.
    pub fn lookup(&self, app_key_hash: AppKeyHash) -> Option<RememberedAppLayout> {
        self.entries
            .binary_search_by_key(&app_key_hash, |e| e.app_key_hash)
            .ok()
            .map(|idx| self.entries[idx])
    }

    /// Records or updates the remembered placement for an application, evicting the oldest entry
    /// if the bounded table is full.
    pub fn remember(
        &mut self,
        app_key_hash: AppKeyHash,
        preferred_monitor_id: MonitorId,
        workspace_id: WorkspaceId,
        snap_zone: SnapZone,
        floating_rect: LogicalRect,
    ) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let rec = RememberedAppLayout {
            app_key_hash,
            preferred_monitor_id,
            workspace_id,
            snap_zone,
            floating_rect,
            last_updated_seq: seq,
        };
        match self
            .entries
            .binary_search_by_key(&app_key_hash, |e| e.app_key_hash)
        {
            Ok(idx) => self.entries[idx] = rec,
            Err(mut insert_idx) => {
                if self.entries.len() >= MAX_REMEMBERED_APPS
                    && let Some((oldest_idx, _)) = self
                        .entries
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_updated_seq)
                {
                    self.entries.remove(oldest_idx);
                    if oldest_idx < insert_idx {
                        insert_idx -= 1;
                    }
                }
                self.entries.insert(insert_idx, rec);
            }
        }
        self.generation = self.generation.saturating_add(1);
    }

    /// Zero-allocation steady-state encoder that writes a `CRNWSP01` binary blob directly into
    /// caller-owned `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), WorkspacePolicyError> {
        const HEADER_BYTES: usize = 24;
        const ENTRY_BYTES: usize = 38;
        let total = HEADER_BYTES + self.entries.len() * ENTRY_BYTES + 4;
        if total > MAX_LAYOUT_STORE_BYTES {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "encoded store exceeds MAX_LAYOUT_STORE_BYTES",
            ));
        }
        out.clear();
        out.reserve(total);
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(WORKSPACE_LAYOUT_MAGIC);
        hdr[8..12].copy_from_slice(&WORKSPACE_LAYOUT_VERSION.to_le_bytes());
        hdr[12..20].copy_from_slice(&self.generation.to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr);
        for entry in &self.entries {
            let mut rec = [0u8; ENTRY_BYTES];
            rec[0..8].copy_from_slice(&entry.app_key_hash.0.to_le_bytes());
            rec[8..12].copy_from_slice(&entry.preferred_monitor_id.0.to_le_bytes());
            rec[12] = entry.workspace_id.index();
            rec[13] = entry.snap_zone as u8;
            rec[14..18].copy_from_slice(&entry.floating_rect.x.to_le_bytes());
            rec[18..22].copy_from_slice(&entry.floating_rect.y.to_le_bytes());
            rec[22..26].copy_from_slice(&entry.floating_rect.width.to_le_bytes());
            rec[26..30].copy_from_slice(&entry.floating_rect.height.to_le_bytes());
            rec[30..38].copy_from_slice(&entry.last_updated_seq.to_le_bytes());
            out.extend_from_slice(&rec);
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the store into a CRC32-authenticated `CRNWSP01` binary blob.
    pub fn encode(&self) -> Result<Vec<u8>, WorkspacePolicyError> {
        const ENTRY_BYTES: usize = 38;
        let mut out = Vec::with_capacity(28 + self.entries.len() * ENTRY_BYTES);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    fn decode_inner(
        &mut self,
        bytes: &[u8],
        atomic_prevalidate: bool,
    ) -> Result<(), WorkspacePolicyError> {
        const HEADER_BYTES: usize = 24;
        const ENTRY_BYTES: usize = 38;
        if bytes.len() < HEADER_BYTES + 4 || bytes.len() > MAX_LAYOUT_STORE_BYTES {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "invalid CRNWSP01 blob length",
            ));
        }
        let payload = &bytes[..bytes.len() - 4];
        let stored_crc = read_u32_le(bytes, bytes.len() - 4)
            .ok_or(WorkspacePolicyError::CorruptLayoutStore("missing CRC32"))?;
        if crc32_ieee(payload) != stored_crc {
            return Err(WorkspacePolicyError::CorruptLayoutStore("CRC32 mismatch"));
        }
        if &payload[0..8] != WORKSPACE_LAYOUT_MAGIC {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "invalid CRNWSP01 magic",
            ));
        }
        let version = read_u32_le(payload, 8).ok_or(WorkspacePolicyError::CorruptLayoutStore(
            "truncated version",
        ))?;
        if version != WORKSPACE_LAYOUT_VERSION {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "unsupported CRNWSP01 version",
            ));
        }
        let generation = read_u64_le(payload, 12).ok_or(
            WorkspacePolicyError::CorruptLayoutStore("truncated generation"),
        )?;
        let count = read_u32_le(payload, 20)
            .ok_or(WorkspacePolicyError::CorruptLayoutStore("truncated count"))?
            as usize;
        if count > MAX_REMEMBERED_APPS {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "entry count exceeds MAX_REMEMBERED_APPS",
            ));
        }
        let expected_len = HEADER_BYTES + count * ENTRY_BYTES;
        if payload.len() != expected_len {
            return Err(WorkspacePolicyError::CorruptLayoutStore(
                "payload length does not match entry count",
            ));
        }

        let body = &payload[HEADER_BYTES..];
        let (chunks, _) = body.as_chunks::<ENTRY_BYTES>();
        let max_seq = if atomic_prevalidate {
            if count <= 16 {
                self.decode_chunks_atomic::<16>(chunks)?
            } else {
                self.decode_chunks_atomic::<MAX_REMEMBERED_APPS>(chunks)?
            }
        } else {
            self.entries.clear();
            self.entries.reserve(count);
            let mut max_seq = 0u64;
            for chunk in chunks {
                let rec = parse_remembered_app_chunk(chunk)?;
                max_seq = max_seq.max(rec.last_updated_seq);
                if self
                    .entries
                    .last()
                    .is_none_or(|prev| prev.app_key_hash < rec.app_key_hash)
                {
                    self.entries.push(rec);
                } else {
                    match self
                        .entries
                        .binary_search_by_key(&rec.app_key_hash, |e| e.app_key_hash)
                    {
                        Ok(pos) => self.entries[pos] = rec,
                        Err(pos) => self.entries.insert(pos, rec),
                    }
                }
            }
            max_seq
        };
        self.generation = generation;
        self.next_seq = max_seq.saturating_add(1);
        Ok(())
    }

    fn decode_chunks_atomic<const CAP: usize>(
        &mut self,
        chunks: &[[u8; 38]],
    ) -> Result<u64, WorkspacePolicyError> {
        const EMPTY: RememberedAppLayout = RememberedAppLayout {
            app_key_hash: AppKeyHash(1),
            preferred_monitor_id: MonitorId(1),
            workspace_id: WorkspaceId::ONE,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            last_updated_seq: 0,
        };
        let mut buf = [EMPTY; CAP];
        let mut len = 0usize;
        let mut max_seq = 0u64;
        for chunk in chunks {
            let rec = parse_remembered_app_chunk(chunk)?;
            max_seq = max_seq.max(rec.last_updated_seq);
            if len == 0 || buf[len - 1].app_key_hash < rec.app_key_hash {
                buf[len] = rec;
                len += 1;
            } else {
                match buf[..len].binary_search_by_key(&rec.app_key_hash, |e| e.app_key_hash) {
                    Ok(pos) => buf[pos] = rec,
                    Err(pos) => {
                        buf.copy_within(pos..len, pos + 1);
                        buf[pos] = rec;
                        len += 1;
                    }
                }
            }
        }
        self.entries.clear();
        self.entries.reserve(len);
        self.entries.extend_from_slice(&buf[..len]);
        Ok(max_seq)
    }

    /// Zero-allocation atomic decoder that validates and loads a `CRNWSP01` binary blob directly
    /// into `self`, reusing existing `Vec` capacity. On any error, leaves `self` unchanged.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), WorkspacePolicyError> {
        let atomic = !self.entries.is_empty();
        let res = self.decode_inner(bytes, atomic);
        if res.is_err() && !atomic {
            self.entries.clear();
        }
        res
    }

    /// Decodes and verifies a `CRNWSP01` binary blob, failing closed on any tamper or corruption.
    pub fn decode(bytes: &[u8]) -> Result<Self, WorkspacePolicyError> {
        let mut store = Self::new();
        store.decode_inner(bytes, false)?;
        Ok(store)
    }

    /// Reuses existing capacity to decode `bytes`, resetting `self` cleanly to empty on
    /// corruption. Returns `true` on valid decode and `false` on corruption.
    pub fn decode_or_default_into(&mut self, bytes: &[u8]) -> bool {
        if self.decode_into(bytes).is_ok() {
            true
        } else {
            self.entries.clear();
            self.generation = 0;
            self.next_seq = 1;
            false
        }
    }

    /// Decodes a `CRNWSP01` blob or falls back cleanly to an empty default store if corrupt.
    /// Returns `(store, true)` on valid decode and `(AppLayoutStore::new(), false)` on corruption.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        let mut store = Self::new();
        let valid = store.decode_or_default_into(bytes);
        (store, valid)
    }
}

/// Fail-closed error returned by [`WorkspaceWindowPolicy`] and [`AppLayoutStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspacePolicyError {
    /// A zero or reserved identifier was supplied.
    InvalidIdentifier(&'static str),
    /// Workspace index fell outside `1..=9`.
    InvalidWorkspace(u8),
    /// Monitor bounds, insets, or DPI scale violated invariants.
    InvalidMonitorGeometry(&'static str),
    /// Referenced monitor is not currently attached.
    UnknownMonitor(MonitorId),
    /// Attached monitor limit reached.
    MaxMonitorsReached {
        /// Configured cap ([`MAX_MONITORS`]).
        limit: usize,
    },
    /// Cannot unplug the final remaining display output.
    CannotRemoveLastMonitor,
    /// Referenced window does not exist.
    UnknownWindow(WindowId),
    /// Window identifier is already registered.
    DuplicateWindow(WindowId),
    /// Tracked window limit reached.
    MaxWindowsReached {
        /// Configured cap ([`MAX_WINDOWS`]).
        limit: usize,
    },
    /// Raising or focusing a non-lock-screen surface is blocked while the lock screen is active.
    BlockedByLockScreen,
    /// Caller-supplied zero-allocation z-order buffer was too small for visible surfaces.
    OutputBufferTooSmall {
        /// Visible surfaces requiring slots.
        needed: usize,
        /// Provided slice length.
        available: usize,
    },
    /// Corrupt, truncated, or tampered `CRNWSP01` layout persistence blob.
    CorruptLayoutStore(&'static str),
}

impl WorkspacePolicyError {
    /// Appends the formatted error description directly into `out`, preserving any existing
    /// prefix with zero heap allocations on reuse.
    pub fn append_display_into(&self, out: &mut String) {
        match *self {
            Self::InvalidIdentifier(field) => {
                out.push_str("InvalidIdentifier(\"");
                push_debug_escaped_str(out, field);
                out.push_str("\")");
            }
            Self::InvalidWorkspace(idx) => {
                out.push_str("InvalidWorkspace(");
                push_u64_dec(out, u64::from(idx));
                out.push(')');
            }
            Self::InvalidMonitorGeometry(msg) => {
                out.push_str("InvalidMonitorGeometry(\"");
                push_debug_escaped_str(out, msg);
                out.push_str("\")");
            }
            Self::UnknownMonitor(id) => {
                out.push_str("UnknownMonitor(MonitorId(");
                push_u64_dec(out, u64::from(id.0));
                out.push_str("))");
            }
            Self::MaxMonitorsReached { limit } => {
                out.push_str("MaxMonitorsReached { limit: ");
                push_u64_dec(out, limit as u64);
                out.push_str(" }");
            }
            Self::CannotRemoveLastMonitor => out.push_str("CannotRemoveLastMonitor"),
            Self::UnknownWindow(id) => {
                out.push_str("UnknownWindow(WindowId(");
                push_u64_dec(out, id.0);
                out.push_str("))");
            }
            Self::DuplicateWindow(id) => {
                out.push_str("DuplicateWindow(WindowId(");
                push_u64_dec(out, id.0);
                out.push_str("))");
            }
            Self::MaxWindowsReached { limit } => {
                out.push_str("MaxWindowsReached { limit: ");
                push_u64_dec(out, limit as u64);
                out.push_str(" }");
            }
            Self::BlockedByLockScreen => out.push_str("BlockedByLockScreen"),
            Self::OutputBufferTooSmall { needed, available } => {
                out.push_str("OutputBufferTooSmall { needed: ");
                push_u64_dec(out, needed as u64);
                out.push_str(", available: ");
                push_u64_dec(out, available as u64);
                out.push_str(" }");
            }
            Self::CorruptLayoutStore(msg) => {
                out.push_str("CorruptLayoutStore(\"");
                push_debug_escaped_str(out, msg);
                out.push_str("\")");
            }
        }
    }

    /// Writes the formatted error description directly into `out`, clearing `out` first and
    /// reusing its buffer capacity.
    pub fn write_display_into(&self, out: &mut String) {
        out.clear();
        self.append_display_into(out);
    }

    fn to_error_string(&self) -> String {
        let mut out = String::with_capacity(64);
        self.append_display_into(&mut out);
        out
    }
}

fn push_debug_escaped_str(out: &mut String, input: &str) {
    let bytes = input.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' || b == b'\n' || b == b'\r' || b == b'\t' {
            if start < i {
                out.push_str(&input[start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => {}
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&input[start..]);
    }
}

impl fmt::Display for WorkspacePolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Read-only diagnostic summary produced by [`WorkspaceWindowPolicy::summary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspacePolicySummary {
    /// Number of currently attached monitors.
    pub monitor_count: usize,
    /// Primary monitor identifier, if at least one monitor is attached.
    pub primary_monitor_id: Option<MonitorId>,
    /// Total live managed windows across all monitors and workspaces.
    pub window_count: usize,
    /// Whether the security lock screen cover is currently active.
    pub lock_screen_active: bool,
    /// Count of monitors currently eligible for unredirected fullscreen direct scanout.
    pub direct_scanout_monitors: usize,
    /// Cumulative windows rescued across monitor unplug events.
    pub total_hotplug_rescues: u64,
    /// Cumulative rescued windows automatically restored on monitor reconnect.
    pub total_hotplug_restores: u64,
    /// Count of per-app layouts persisted in `CRNWSP01`.
    pub remembered_app_layouts: usize,
}

/// Built-in deterministic selftest report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceSelftestReport {
    /// `true` when every policy invariant check passed.
    pub ok: bool,
    /// Number of independent verification checks passed.
    pub checks_passed: u32,
    /// Verified dual-monitor tiling + work-area inset preservation.
    pub tiling_insets_verified: bool,
    /// Verified lock-screen z-order dominance and direct-scanout security denial.
    pub z_order_security_verified: bool,
    /// Verified monitor unplug rescue (zero off-screen windows) and reconnect restoration.
    pub hotplug_rescue_verified: bool,
    /// Verified per-workspace MRU focus promotion and workspace switch restoration.
    pub mru_focus_verified: bool,
    /// Verified `CRNWSP01` encode/decode and bit-flip tamper fallback.
    pub layout_codec_verified: bool,
    /// Optional failure reason when `ok == false`.
    pub error: Option<String>,
}

impl WorkspaceSelftestReport {
    /// Appends this report as a compact JSON object without trailing newline directly into `out`,
    /// preserving any existing prefix in `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool_str(out, self.ok);
        out.push_str(",\"checks_passed\":");
        push_u64_dec(out, u64::from(self.checks_passed));
        out.push_str(",\"tiling_insets_verified\":");
        push_bool_str(out, self.tiling_insets_verified);
        out.push_str(",\"z_order_security_verified\":");
        push_bool_str(out, self.z_order_security_verified);
        out.push_str(",\"hotplug_rescue_verified\":");
        push_bool_str(out, self.hotplug_rescue_verified);
        out.push_str(",\"mru_focus_verified\":");
        push_bool_str(out, self.mru_focus_verified);
        out.push_str(",\"layout_codec_verified\":");
        push_bool_str(out, self.layout_codec_verified);
        out.push_str(",\"error\":");
        match &self.error {
            Some(e) => {
                out.push('"');
                write_json_escaped(out, e);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Writes this report as a compact JSON object without trailing newline directly into `out`,
    /// clearing `out` first and reusing its buffer capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Appends this report as a compact JSON object without trailing newline directly into `out`.
    pub fn write_json_object(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Renders this report as a compact JSON object (without trailing newline).
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(192);
        self.append_json_into(&mut out);
        out
    }
}

struct MonitorState {
    area: MonitorWorkArea,
    active_workspace: WorkspaceId,
}

/// Deterministic multi-monitor workspace, tiling/snapping, security z-order, direct-scanout,
/// hotplug-rescue, and persistent layout policy engine.
pub struct WorkspaceWindowPolicy {
    monitors: Vec<MonitorState>,
    windows: Vec<WindowPlacement>,
    layout_store: AppLayoutStore,
    lock_screen_active: bool,
    next_focus_epoch: u64,
    total_hotplug_rescues: u64,
    total_hotplug_restores: u64,
}

impl Default for WorkspaceWindowPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkspaceWindowPolicy {
    /// Creates an empty workspace & window policy engine.
    pub const fn new() -> Self {
        Self {
            monitors: Vec::new(),
            windows: Vec::new(),
            layout_store: AppLayoutStore::new(),
            lock_screen_active: false,
            next_focus_epoch: 1,
            total_hotplug_rescues: 0,
            total_hotplug_restores: 0,
        }
    }

    /// Resets all monitors, windows, layout entries, and counters while retaining existing
    /// vector capacities for zero-allocation steady-state reuse.
    pub fn reset(&mut self) {
        self.monitors.clear();
        self.windows.clear();
        self.layout_store.clear();
        self.lock_screen_active = false;
        self.next_focus_epoch = 1;
        self.total_hotplug_rescues = 0;
        self.total_hotplug_restores = 0;
    }

    fn monitor_idx(&self, monitor_id: MonitorId) -> Option<usize> {
        self.monitors
            .binary_search_by_key(&monitor_id, |m| m.area.id)
            .ok()
    }

    fn find_monitor(&self, monitor_id: MonitorId) -> Option<&MonitorState> {
        self.monitor_idx(monitor_id).map(|i| &self.monitors[i])
    }

    fn find_monitor_mut(&mut self, monitor_id: MonitorId) -> Option<&mut MonitorState> {
        self.monitor_idx(monitor_id).map(|i| &mut self.monitors[i])
    }

    fn window_pos(&self, window_id: WindowId) -> Result<usize, usize> {
        self.windows
            .binary_search_by_key(&window_id, |w| w.window_id)
    }

    fn find_window(&self, window_id: WindowId) -> Option<&WindowPlacement> {
        self.window_pos(window_id).ok().map(|i| &self.windows[i])
    }

    /// Loads a persisted `CRNWSP01` layout store (falling back cleanly to empty if corrupt).
    pub fn load_layout_store_bytes(&mut self, bytes: &[u8]) -> bool {
        self.layout_store.decode_or_default_into(bytes)
    }

    /// Returns a read-only reference to the per-app `CRNWSP01` layout store.
    pub const fn layout_store(&self) -> &AppLayoutStore {
        &self.layout_store
    }

    /// Returns `true` when the security lock screen cover is active.
    pub const fn is_lock_screen_active(&self) -> bool {
        self.lock_screen_active
    }

    /// Activates or deactivates the security lock screen cover.
    pub fn set_lock_screen_active(&mut self, active: bool) {
        self.lock_screen_active = active;
    }

    /// Returns the primary monitor identifier, if any monitor is attached.
    pub fn primary_monitor_id(&self) -> Option<MonitorId> {
        self.monitors
            .iter()
            .find(|m| m.area.is_primary)
            .or_else(|| self.monitors.first())
            .map(|m| m.area.id)
    }

    /// Returns the work-area metadata for `monitor_id`, if attached.
    pub fn monitor(&self, monitor_id: MonitorId) -> Option<MonitorWorkArea> {
        self.find_monitor(monitor_id).map(|m| m.area)
    }

    /// Returns the currently active virtual workspace on `monitor_id`.
    pub fn active_workspace(
        &self,
        monitor_id: MonitorId,
    ) -> Result<WorkspaceId, WorkspacePolicyError> {
        self.find_monitor(monitor_id)
            .map(|m| m.active_workspace)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))
    }

    /// Attaches a new monitor or reconnects/updates an existing monitor, automatically restoring
    /// any live windows previously rescued from `area.id` back onto it.
    pub fn add_or_reconnect_monitor(
        &mut self,
        mut area: MonitorWorkArea,
    ) -> Result<MonitorAttachReport, WorkspacePolicyError> {
        if area.id.0 == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("monitor_id"));
        }
        let _ = area.safe_work_area()?;

        let existing_pos = self.monitors.binary_search_by_key(&area.id, |m| m.area.id);
        if existing_pos.is_err() && self.monitors.len() >= MAX_MONITORS {
            return Err(WorkspacePolicyError::MaxMonitorsReached {
                limit: MAX_MONITORS,
            });
        }
        if self.monitors.is_empty() {
            area.is_primary = true;
        } else if area.is_primary {
            for mon in &mut self.monitors {
                if mon.area.id != area.id {
                    mon.area.is_primary = false;
                }
            }
        }

        match existing_pos {
            Ok(idx) => {
                self.monitors[idx].area = area;
            }
            Err(idx) => {
                self.monitors.insert(
                    idx,
                    MonitorState {
                        area,
                        active_workspace: WorkspaceId::ONE,
                    },
                );
            }
        }

        let mut restored_windows = 0usize;
        for win in &mut self.windows {
            if win.preferred_monitor_id == area.id && win.monitor_id != area.id {
                win.monitor_id = area.id;
                win.rect = compute_snap_rect(
                    &area,
                    win.snap_zone,
                    win.floating_rect,
                    win.min_size,
                    win.max_size,
                )?;
                restored_windows += 1;
            } else if win.monitor_id == area.id {
                // Re-clamp existing windows if monitor resolution or insets changed.
                win.rect = compute_snap_rect(
                    &area,
                    win.snap_zone,
                    win.floating_rect,
                    win.min_size,
                    win.max_size,
                )?;
            }
        }
        self.total_hotplug_restores = self
            .total_hotplug_restores
            .saturating_add(restored_windows as u64);

        Ok(MonitorAttachReport {
            monitor_id: area.id,
            restored_windows,
        })
    }

    /// Unplugs `monitor_id`, rescuing every hosted window onto the primary surviving monitor,
    /// clamping all window geometries into its safe work area, and preserving each window's
    /// `preferred_monitor_id` for automatic restoration on reconnect.
    pub fn unplug_monitor(
        &mut self,
        monitor_id: MonitorId,
    ) -> Result<HotplugMigrationReport, WorkspacePolicyError> {
        let rm_idx = self
            .monitor_idx(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?;
        if self.monitors.len() <= 1 {
            return Err(WorkspacePolicyError::CannotRemoveLastMonitor);
        }
        self.monitors.remove(rm_idx);

        // Ensure a valid primary surviving monitor exists.
        let survivor_idx = self
            .monitors
            .iter()
            .position(|m| m.area.is_primary)
            .unwrap_or(0);
        self.monitors[survivor_idx].area.is_primary = true;
        let survivor_area = self.monitors[survivor_idx].area;
        let survivor_id = survivor_area.id;

        let mut rescued_windows = 0usize;
        for win in &mut self.windows {
            if win.monitor_id == monitor_id {
                win.monitor_id = survivor_id;
                win.rect = compute_snap_rect(
                    &survivor_area,
                    win.snap_zone,
                    win.floating_rect,
                    win.min_size,
                    win.max_size,
                )?;
                rescued_windows += 1;
            }
        }
        self.total_hotplug_rescues = self
            .total_hotplug_rescues
            .saturating_add(rescued_windows as u64);

        Ok(HotplugMigrationReport {
            unplugged_monitor: monitor_id,
            target_monitor: survivor_id,
            rescued_windows,
        })
    }

    /// Opens a managed window, optionally restoring remembered `CRNWSP01` monitor/workspace/snap
    /// placement, clamping geometry into the monitor's safe work area, and updating MRU focus.
    pub fn open_window(
        &mut self,
        spec: WindowSpec,
    ) -> Result<WindowPlacement, WorkspacePolicyError> {
        if spec.window_id.0 == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("window_id"));
        }
        if spec.app_key_hash.0 == 0 {
            return Err(WorkspacePolicyError::InvalidIdentifier("app_key_hash"));
        }
        let Err(insert_pos) = self.window_pos(spec.window_id) else {
            return Err(WorkspacePolicyError::DuplicateWindow(spec.window_id));
        };
        if self.windows.len() >= MAX_WINDOWS {
            return Err(WorkspacePolicyError::MaxWindowsReached { limit: MAX_WINDOWS });
        }
        let primary_id = self
            .primary_monitor_id()
            .ok_or(WorkspacePolicyError::UnknownMonitor(
                spec.monitor_id.unwrap_or(MonitorId(1)),
            ))?;

        let remembered = if spec.use_remembered_layout {
            self.layout_store.lookup(spec.app_key_hash)
        } else {
            None
        };

        let preferred_monitor_id = remembered
            .map(|r| r.preferred_monitor_id)
            .or(spec.monitor_id)
            .unwrap_or(primary_id);
        let monitor_id = if self.monitor_idx(preferred_monitor_id).is_some() {
            preferred_monitor_id
        } else if let Some(req_mon) = spec.monitor_id {
            if self.monitor_idx(req_mon).is_some() {
                req_mon
            } else {
                primary_id
            }
        } else {
            primary_id
        };

        let monitor_state = self
            .find_monitor(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?;
        let area = monitor_state.area;
        let workspace_id = remembered
            .map(|r| r.workspace_id)
            .or(spec.workspace_id)
            .unwrap_or(monitor_state.active_workspace);
        let snap_zone = remembered.map_or(spec.snap_zone, |r| r.snap_zone);
        let floating_rect = remembered.map_or(spec.floating_rect, |r| r.floating_rect);

        let rect = compute_snap_rect(
            &area,
            snap_zone,
            floating_rect,
            spec.min_size,
            spec.max_size,
        )?;
        let clamped_floating = if snap_zone == SnapZone::Floating {
            rect
        } else {
            compute_snap_rect(
                &area,
                SnapZone::Floating,
                floating_rect,
                spec.min_size,
                spec.max_size,
            )?
        };

        let focus_epoch = if spec.focusable
            && (!self.lock_screen_active || spec.layer == WindowLayer::LockScreenCover)
        {
            self.alloc_focus_epoch()
        } else {
            0
        };

        let placement = WindowPlacement {
            window_id: spec.window_id,
            app_key_hash: spec.app_key_hash,
            monitor_id,
            preferred_monitor_id,
            workspace_id,
            layer: spec.layer,
            snap_zone,
            rect,
            floating_rect: clamped_floating,
            min_size: spec.min_size,
            max_size: spec.max_size,
            opaque: spec.opaque,
            focusable: spec.focusable,
            minimized: false,
            visible: true,
            focus_epoch,
        };
        self.windows.insert(insert_pos, placement);

        if spec.layer == WindowLayer::NormalWindow || spec.layer == WindowLayer::AlwaysOnTop {
            self.layout_store.remember(
                placement.app_key_hash,
                placement.preferred_monitor_id,
                placement.workspace_id,
                placement.snap_zone,
                placement.floating_rect,
            );
        }
        Ok(placement)
    }

    /// Returns the live placement of `window_id`, if present.
    pub fn window(&self, window_id: WindowId) -> Option<WindowPlacement> {
        self.find_window(window_id).copied()
    }

    /// Focuses and raises `window_id` within its security layer; rejects raising non-lock-screen
    /// windows while the lock screen is active.
    pub fn focus_window(
        &mut self,
        window_id: WindowId,
    ) -> Result<WindowPlacement, WorkspacePolicyError> {
        let win_idx = self
            .window_pos(window_id)
            .map_err(|_| WorkspacePolicyError::UnknownWindow(window_id))?;
        let layer = self.windows[win_idx].layer;
        if self.lock_screen_active && layer != WindowLayer::LockScreenCover {
            return Err(WorkspacePolicyError::BlockedByLockScreen);
        }
        let epoch = self.alloc_focus_epoch();
        let win = &mut self.windows[win_idx];
        win.minimized = false;
        win.visible = true;
        if win.focusable {
            win.focus_epoch = epoch;
        }
        Ok(*win)
    }

    /// Minimizes or restores `window_id`; minimizing automatically falls focus back to the
    /// previous MRU window on that monitor/workspace.
    pub fn set_minimized(
        &mut self,
        window_id: WindowId,
        minimized: bool,
    ) -> Result<Option<WindowId>, WorkspacePolicyError> {
        let win_idx = self
            .window_pos(window_id)
            .map_err(|_| WorkspacePolicyError::UnknownWindow(window_id))?;
        let (monitor_id, workspace_id, layer) = (
            self.windows[win_idx].monitor_id,
            self.windows[win_idx].workspace_id,
            self.windows[win_idx].layer,
        );
        if !minimized && self.lock_screen_active && layer != WindowLayer::LockScreenCover {
            return Err(WorkspacePolicyError::BlockedByLockScreen);
        }
        let epoch = if minimized {
            None
        } else {
            Some(self.alloc_focus_epoch())
        };
        let win = &mut self.windows[win_idx];
        win.minimized = minimized;
        if let Some(e) = epoch
            && win.focusable
        {
            win.focus_epoch = e;
        }
        Ok(self.focused_window_on(monitor_id, workspace_id))
    }

    /// Closes `window_id`, persisting its layout and returning the automatically promoted MRU
    /// focused window on that monitor/workspace (if any).
    pub fn close_window(
        &mut self,
        window_id: WindowId,
    ) -> Result<Option<WindowId>, WorkspacePolicyError> {
        let win_idx = self
            .window_pos(window_id)
            .map_err(|_| WorkspacePolicyError::UnknownWindow(window_id))?;
        let win = self.windows.remove(win_idx);
        if win.layer == WindowLayer::NormalWindow || win.layer == WindowLayer::AlwaysOnTop {
            self.layout_store.remember(
                win.app_key_hash,
                win.preferred_monitor_id,
                win.workspace_id,
                win.snap_zone,
                win.floating_rect,
            );
        }
        Ok(self.focused_window_on(win.monitor_id, win.workspace_id))
    }

    /// Snaps or moves `window_id` into `snap_zone` (with optional updated floating bounds),
    /// clamping strictly into its hosting monitor's safe work area and persisting the layout.
    pub fn set_window_snap(
        &mut self,
        window_id: WindowId,
        snap_zone: SnapZone,
        floating_override: Option<LogicalRect>,
    ) -> Result<WindowPlacement, WorkspacePolicyError> {
        let win_idx = self
            .window_pos(window_id)
            .map_err(|_| WorkspacePolicyError::UnknownWindow(window_id))?;
        let (monitor_id, cur_floating, min_size, max_size) = (
            self.windows[win_idx].monitor_id,
            self.windows[win_idx].floating_rect,
            self.windows[win_idx].min_size,
            self.windows[win_idx].max_size,
        );
        let area = self
            .find_monitor(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?
            .area;
        let next_floating = floating_override.unwrap_or(cur_floating);
        let rect = compute_snap_rect(&area, snap_zone, next_floating, min_size, max_size)?;
        let clamped_floating = if snap_zone == SnapZone::Floating {
            rect
        } else {
            compute_snap_rect(&area, SnapZone::Floating, next_floating, min_size, max_size)?
        };

        let win = &mut self.windows[win_idx];
        win.snap_zone = snap_zone;
        win.rect = rect;
        win.floating_rect = clamped_floating;
        let updated = *win;

        if updated.layer == WindowLayer::NormalWindow || updated.layer == WindowLayer::AlwaysOnTop {
            self.layout_store.remember(
                updated.app_key_hash,
                updated.preferred_monitor_id,
                updated.workspace_id,
                updated.snap_zone,
                updated.floating_rect,
            );
        }
        Ok(updated)
    }

    /// Moves `window_id` to `target_monitor` and `target_workspace`, updating its preferred monitor
    /// and clamping its bounds cleanly into the destination monitor's work area.
    pub fn move_window_to(
        &mut self,
        window_id: WindowId,
        target_monitor: MonitorId,
        target_workspace: WorkspaceId,
    ) -> Result<WindowPlacement, WorkspacePolicyError> {
        let area = self
            .find_monitor(target_monitor)
            .ok_or(WorkspacePolicyError::UnknownMonitor(target_monitor))?
            .area;
        let win_idx = self
            .window_pos(window_id)
            .map_err(|_| WorkspacePolicyError::UnknownWindow(window_id))?;
        let (snap_zone, floating_rect, min_size, max_size) = (
            self.windows[win_idx].snap_zone,
            self.windows[win_idx].floating_rect,
            self.windows[win_idx].min_size,
            self.windows[win_idx].max_size,
        );
        let rect = compute_snap_rect(&area, snap_zone, floating_rect, min_size, max_size)?;
        let clamped_floating = if snap_zone == SnapZone::Floating {
            rect
        } else {
            compute_snap_rect(&area, SnapZone::Floating, floating_rect, min_size, max_size)?
        };
        let epoch = self.alloc_focus_epoch();
        let win = &mut self.windows[win_idx];
        win.monitor_id = target_monitor;
        win.preferred_monitor_id = target_monitor;
        win.workspace_id = target_workspace;
        win.rect = rect;
        win.floating_rect = clamped_floating;
        if win.focusable && (!self.lock_screen_active || win.layer == WindowLayer::LockScreenCover)
        {
            win.focus_epoch = epoch;
        }
        let updated = *win;
        if updated.layer == WindowLayer::NormalWindow || updated.layer == WindowLayer::AlwaysOnTop {
            self.layout_store.remember(
                updated.app_key_hash,
                updated.preferred_monitor_id,
                updated.workspace_id,
                updated.snap_zone,
                updated.floating_rect,
            );
        }
        Ok(updated)
    }

    /// Switches `monitor_id` to virtual workspace `workspace_id`, returning the deterministically
    /// restored MRU focused window on that workspace (if any).
    pub fn switch_workspace(
        &mut self,
        monitor_id: MonitorId,
        workspace_id: WorkspaceId,
    ) -> Result<Option<WindowId>, WorkspacePolicyError> {
        let mon = self
            .find_monitor_mut(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?;
        mon.active_workspace = workspace_id;
        Ok(self.focused_window_on(monitor_id, workspace_id))
    }

    fn focused_candidate(
        win: &WindowPlacement,
        workspace_id: WorkspaceId,
        lock_active: bool,
    ) -> bool {
        if !win.visible || win.minimized {
            return false;
        }
        if lock_active {
            return win.layer == WindowLayer::LockScreenCover;
        }
        win.focusable
            && (win.workspace_id == workspace_id || win.layer.is_workspace_sticky())
            && !matches!(
                win.layer,
                WindowLayer::Background
                    | WindowLayer::BottomWidget
                    | WindowLayer::SystemChrome
                    | WindowLayer::LockScreenCover
            )
    }

    /// Returns the MRU focused window on `(monitor_id, workspace_id)`.
    ///
    /// When the lock screen is active, focus resolves exclusively to a visible `LockScreenCover`
    /// surface (never a regular or fullscreen application window).
    pub fn focused_window_on(
        &self,
        monitor_id: MonitorId,
        workspace_id: WorkspaceId,
    ) -> Option<WindowId> {
        if self.lock_screen_active {
            return self
                .windows
                .iter()
                .filter(|w| {
                    w.monitor_id == monitor_id && Self::focused_candidate(w, workspace_id, true)
                })
                .max_by_key(|w| (w.focus_epoch, w.window_id))
                .map(|w| w.window_id);
        }
        self.windows
            .iter()
            .filter(|w| {
                w.monitor_id == monitor_id && Self::focused_candidate(w, workspace_id, false)
            })
            .max_by_key(|w| (w.focus_epoch, w.layer, w.window_id))
            .map(|w| w.window_id)
    }

    /// Evaluates whether `monitor_id` qualifies for unredirected fullscreen direct scanout
    /// (bypassing Liquid Glass backdrop blur for zero overhead).
    pub fn direct_scanout_decision(
        &self,
        monitor_id: MonitorId,
    ) -> Result<DirectScanoutDecision, WorkspacePolicyError> {
        let mon = self
            .find_monitor(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?;
        if self.lock_screen_active {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::LockScreenActive,
            ));
        }

        let mut best_win: Option<(u64, WindowLayer, WindowId, usize)> = None;
        let mut max_occluder: Option<(WindowId, WindowLayer)> = None;
        let mut sec_occluder: Option<(WindowId, WindowLayer)> = None;

        for (idx, w) in self.windows.iter().enumerate() {
            if w.monitor_id != monitor_id {
                continue;
            }
            if Self::focused_candidate(w, mon.active_workspace, false) {
                let key = (w.focus_epoch, w.layer, w.window_id);
                if best_win.is_none_or(|b| key > (b.0, b.1, b.2)) {
                    best_win = Some((w.focus_epoch, w.layer, w.window_id, idx));
                }
            }
            if self.is_visible_on_monitor(w, monitor_id, mon.active_workspace)
                && w.layer.occludes_direct_scanout()
            {
                let cand = (w.window_id, w.layer);
                match max_occluder {
                    None => max_occluder = Some(cand),
                    Some(prev) if cand.1 >= prev.1 => {
                        sec_occluder = Some(prev);
                        max_occluder = Some(cand);
                    }
                    Some(_) if sec_occluder.is_none_or(|s| cand.1 >= s.1) => {
                        sec_occluder = Some(cand);
                    }
                    Some(_) => {}
                }
            }
        }

        let Some((_, _, _, focused_idx)) = best_win else {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::NoFocusedFullscreenWindow,
            ));
        };
        let win = &self.windows[focused_idx];
        if win.snap_zone != SnapZone::Fullscreen {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::NoFocusedFullscreenWindow,
            ));
        }
        if !win.opaque {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::SurfaceNotOpaque,
            ));
        }
        if !win.rect.covers(mon.area.bounds) {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::DoesNotCoverMonitor,
            ));
        }

        let active_occluder = match (max_occluder, sec_occluder) {
            (Some((id, layer)), _) if id != win.window_id => Some(layer),
            (Some(_), Some((_, layer))) => Some(layer),
            _ => None,
        };
        if let Some(layer) = active_occluder {
            return Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::OccludedByLayer(layer),
            ));
        }

        Ok(DirectScanoutDecision::Eligible {
            monitor_id,
            window_id: win.window_id,
            bypass_backdrop_blur: true,
        })
    }

    /// Computes the deterministic bottom-to-top visible z-order stack for `monitor_id` directly
    /// into caller-supplied slice `out` with **zero heap allocations**.
    pub fn compute_z_order_into(
        &self,
        monitor_id: MonitorId,
        out: &mut [ZOrderEntry],
    ) -> Result<usize, WorkspacePolicyError> {
        let mon = self
            .find_monitor(monitor_id)
            .ok_or(WorkspacePolicyError::UnknownMonitor(monitor_id))?;
        if self.windows.len() <= 16 {
            self.fill_z_order::<16>(monitor_id, mon, out)
        } else if self.windows.len() <= 32 {
            self.fill_z_order::<32>(monitor_id, mon, out)
        } else {
            self.fill_z_order::<MAX_WINDOWS>(monitor_id, mon, out)
        }
    }

    fn fill_z_order<const CAP: usize>(
        &self,
        monitor_id: MonitorId,
        mon: &MonitorState,
        out: &mut [ZOrderEntry],
    ) -> Result<usize, WorkspacePolicyError> {
        let active_ws = mon.active_workspace;
        let lock_active = self.lock_screen_active;

        let mut best_lock: Option<(u64, WindowId)> = None;
        let mut best_normal: Option<(u64, WindowLayer, WindowId, usize)> = None;
        let mut occluder_first: Option<WindowId> = None;
        let mut occluder_count = 0usize;

        let mut order = [(WindowLayer::Background, 0u64, WindowId(0), 0u16); CAP];
        let mut needed = 0usize;
        let mut already_sorted = true;
        let mut prev_sort_key = (WindowLayer::Background, 0u64, WindowId(0));

        for (idx, win) in self.windows.iter().enumerate() {
            if win.monitor_id != monitor_id {
                continue;
            }
            if lock_active {
                if Self::focused_candidate(win, active_ws, true) {
                    let key = (win.focus_epoch, win.window_id);
                    if best_lock.is_none_or(|b| key > b) {
                        best_lock = Some(key);
                    }
                }
            } else if Self::focused_candidate(win, active_ws, false) {
                let key = (win.focus_epoch, win.layer, win.window_id);
                if best_normal.is_none_or(|b| key > (b.0, b.1, b.2)) {
                    best_normal = Some((win.focus_epoch, win.layer, win.window_id, idx));
                }
            }

            if !self.is_visible_on_monitor(win, monitor_id, active_ws) {
                continue;
            }
            if !lock_active && win.layer.occludes_direct_scanout() {
                if occluder_first.is_none() {
                    occluder_first = Some(win.window_id);
                }
                occluder_count += 1;
            }
            if needed < order.len() {
                let sort_key = (win.layer, win.focus_epoch, win.window_id);
                if needed > 0 && sort_key < prev_sort_key {
                    already_sorted = false;
                }
                prev_sort_key = sort_key;
                order[needed] = (win.layer, win.focus_epoch, win.window_id, idx as u16);
            }
            needed += 1;
        }

        if needed > out.len() {
            return Err(WorkspacePolicyError::OutputBufferTooSmall {
                needed,
                available: out.len(),
            });
        }

        let focused_id = if lock_active {
            best_lock.map(|(_, id)| id)
        } else {
            best_normal.map(|(_, _, id, _)| id)
        };
        let scanout_win = if lock_active {
            None
        } else if let Some((_, _, fid, fidx)) = best_normal {
            let win = &self.windows[fidx];
            let occluded =
                occluder_count >= 2 || (occluder_count == 1 && occluder_first != Some(fid));
            (win.snap_zone == SnapZone::Fullscreen
                && win.opaque
                && win.rect.covers(mon.area.bounds)
                && !occluded)
                .then_some(fid)
        } else {
            None
        };

        let active = &mut order[..needed];
        if needed > 1 && !already_sorted {
            active.sort_unstable_by_key(|&(layer, epoch, wid, _)| (layer, epoch, wid));
        }
        for (slot_out, &(_, _, _, w_idx)) in out[..needed].iter_mut().zip(active.iter()) {
            let win = &self.windows[usize::from(w_idx)];
            *slot_out = ZOrderEntry {
                window_id: win.window_id,
                monitor_id: win.monitor_id,
                workspace_id: win.workspace_id,
                layer: win.layer,
                rect: win.rect,
                focused: focused_id == Some(win.window_id),
                direct_scanout: scanout_win == Some(win.window_id),
            };
        }
        Ok(needed)
    }

    fn collect_scanout_eligible_masks(&self) -> [bool; MAX_MONITORS] {
        let mut eligible = [false; MAX_MONITORS];
        if self.lock_screen_active || self.monitors.is_empty() {
            return eligible;
        }
        let m_len = self.monitors.len();
        if m_len == 1 {
            let mon = &self.monitors[0];
            let mon_id = mon.area.id;
            let active_ws = mon.active_workspace;
            let mut best_normal: Option<(u64, WindowLayer, WindowId, usize)> = None;
            let mut occluder_first: Option<WindowId> = None;
            let mut occluder_count = 0usize;
            for (w_idx, win) in self.windows.iter().enumerate() {
                if win.monitor_id != mon_id {
                    continue;
                }
                if Self::focused_candidate(win, active_ws, false) {
                    let key = (win.focus_epoch, win.layer, win.window_id);
                    if best_normal.is_none_or(|b| key > (b.0, b.1, b.2)) {
                        best_normal = Some((win.focus_epoch, win.layer, win.window_id, w_idx));
                    }
                }
                if self.is_visible_on_monitor(win, mon_id, active_ws)
                    && win.layer.occludes_direct_scanout()
                {
                    if occluder_first.is_none() {
                        occluder_first = Some(win.window_id);
                    }
                    occluder_count += 1;
                }
            }
            if let Some((_, _, fid, fidx)) = best_normal {
                let win = &self.windows[fidx];
                let occluded =
                    occluder_count >= 2 || (occluder_count == 1 && occluder_first != Some(fid));
                eligible[0] = win.snap_zone == SnapZone::Fullscreen
                    && win.opaque
                    && win.rect.covers(mon.area.bounds)
                    && !occluded;
            }
            return eligible;
        }
        let mut best_normal: [Option<(u64, WindowLayer, WindowId, usize)>; MAX_MONITORS] =
            [None; MAX_MONITORS];
        let mut occluder_first: [Option<WindowId>; MAX_MONITORS] = [None; MAX_MONITORS];
        let mut occluder_count = [0usize; MAX_MONITORS];

        for (w_idx, win) in self.windows.iter().enumerate() {
            let Some(m_idx) = self.monitor_idx(win.monitor_id) else {
                continue;
            };
            let active_ws = self.monitors[m_idx].active_workspace;
            if Self::focused_candidate(win, active_ws, false) {
                let key = (win.focus_epoch, win.layer, win.window_id);
                if best_normal[m_idx].is_none_or(|b| key > (b.0, b.1, b.2)) {
                    best_normal[m_idx] = Some((win.focus_epoch, win.layer, win.window_id, w_idx));
                }
            }
            if self.is_visible_on_monitor(win, win.monitor_id, active_ws)
                && win.layer.occludes_direct_scanout()
            {
                if occluder_first[m_idx].is_none() {
                    occluder_first[m_idx] = Some(win.window_id);
                }
                occluder_count[m_idx] += 1;
            }
        }

        for m_idx in 0..m_len {
            if let Some((_, _, fid, fidx)) = best_normal[m_idx] {
                let win = &self.windows[fidx];
                let occluded = occluder_count[m_idx] >= 2
                    || (occluder_count[m_idx] == 1 && occluder_first[m_idx] != Some(fid));
                eligible[m_idx] = win.snap_zone == SnapZone::Fullscreen
                    && win.opaque
                    && win.rect.covers(self.monitors[m_idx].area.bounds)
                    && !occluded;
            }
        }
        eligible
    }

    /// Returns a read-only summary snapshot of monitors, windows, lock state, and scanout status.
    pub fn summary(&self) -> WorkspacePolicySummary {
        let scanout_masks = self.collect_scanout_eligible_masks();
        let direct_scanout_monitors = scanout_masks[..self.monitors.len()]
            .iter()
            .filter(|&&e| e)
            .count();
        WorkspacePolicySummary {
            monitor_count: self.monitors.len(),
            primary_monitor_id: self.primary_monitor_id(),
            window_count: self.windows.len(),
            lock_screen_active: self.lock_screen_active,
            direct_scanout_monitors,
            total_hotplug_rescues: self.total_hotplug_rescues,
            total_hotplug_restores: self.total_hotplug_restores,
            remembered_app_layouts: self.layout_store.len(),
        }
    }

    /// Appends the read-only JSON status document directly into `out`, preserving any existing
    /// prefix in `out` with zero heap allocations on reuse.
    pub fn append_status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&WorkspaceSelftestReport>,
        out: &mut String,
    ) {
        let scanout_masks = self.collect_scanout_eligible_masks();
        let direct_scanout_monitors = scanout_masks[..self.monitors.len()]
            .iter()
            .filter(|&&e| e)
            .count();
        out.push_str("{\"ok\":true,\"format_magic\":\"CRNWSP01\",\"format_version\":");
        push_u64_dec(out, u64::from(WORKSPACE_LAYOUT_VERSION));
        out.push_str(",\"monitor_count\":");
        push_u64_dec(out, self.monitors.len() as u64);
        out.push_str(",\"primary_monitor_id\":");
        match self.primary_monitor_id() {
            Some(id) => push_u64_dec(out, u64::from(id.0)),
            None => out.push_str("null"),
        }
        out.push_str(",\"window_count\":");
        push_u64_dec(out, self.windows.len() as u64);
        out.push_str(",\"lock_screen_active\":");
        push_bool_str(out, self.lock_screen_active);
        out.push_str(",\"direct_scanout_monitors\":");
        push_u64_dec(out, direct_scanout_monitors as u64);
        out.push_str(",\"total_hotplug_rescues\":");
        push_u64_dec(out, self.total_hotplug_rescues);
        out.push_str(",\"total_hotplug_restores\":");
        push_u64_dec(out, self.total_hotplug_restores);
        out.push_str(",\"remembered_app_layouts\":");
        push_u64_dec(out, self.layout_store.len() as u64);
        out.push_str(",\"selftest_runs\":");
        push_u64_dec(out, selftest_runs);
        out.push_str(",\"monitors\":[");
        for (idx, mon) in self.monitors.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"monitor_id\":");
            push_u64_dec(out, u64::from(mon.area.id.0));
            out.push_str(",\"x\":");
            push_i32_dec(out, mon.area.bounds.x);
            out.push_str(",\"y\":");
            push_i32_dec(out, mon.area.bounds.y);
            out.push_str(",\"width\":");
            push_u64_dec(out, u64::from(mon.area.bounds.width));
            out.push_str(",\"height\":");
            push_u64_dec(out, u64::from(mon.area.bounds.height));
            out.push_str(",\"scale_pct\":");
            push_u64_dec(out, u64::from(mon.area.scale_pct));
            out.push_str(",\"primary\":");
            push_bool_str(out, mon.area.is_primary);
            out.push_str(",\"active_workspace\":");
            push_u64_dec(out, u64::from(mon.active_workspace.index()));
            out.push_str(",\"direct_scanout_eligible\":");
            push_bool_str(out, scanout_masks[idx]);
            out.push('}');
        }
        out.push_str("],\"last_selftest\":");
        match last_selftest {
            Some(r) => r.append_json_into(out),
            None => out.push_str("null"),
        }
        out.push_str("}\n");
    }

    /// Zero-allocation steady-state variant of [`Self::status_json`] writing JSON directly into
    /// caller-owned `out` (clearing `out` first).
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&WorkspaceSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        self.append_status_json_into(selftest_runs, last_selftest, out);
    }

    /// Renders a structured read-only JSON status document for kernel diagnostics endpoints.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&WorkspaceSelftestReport>,
    ) -> String {
        let mut out = String::with_capacity(512);
        self.append_status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }

    fn alloc_focus_epoch(&mut self) -> u64 {
        let e = self.next_focus_epoch;
        self.next_focus_epoch = self.next_focus_epoch.saturating_add(1);
        e
    }

    fn is_visible_on_monitor(
        &self,
        win: &WindowPlacement,
        monitor_id: MonitorId,
        active_workspace: WorkspaceId,
    ) -> bool {
        if win.monitor_id != monitor_id || !win.visible || win.minimized {
            return false;
        }
        if win.layer == WindowLayer::LockScreenCover {
            return self.lock_screen_active;
        }
        win.workspace_id == active_workspace || win.layer.is_workspace_sticky()
    }
}

/// Computes deterministic clamped bounds for a window in `snap_zone` on `monitor`.
///
/// All tiled, snapped, maximized, picture-in-picture, and floating placements stay strictly within
/// `monitor.safe_work_area()` (never covering the top system bar or bottom dock); only
/// [`SnapZone::Fullscreen`] spans `monitor.bounds`.
pub fn compute_snap_rect(
    monitor: &MonitorWorkArea,
    snap_zone: SnapZone,
    floating_rect: LogicalRect,
    min_size: (u32, u32),
    max_size: Option<(u32, u32)>,
) -> Result<LogicalRect, WorkspacePolicyError> {
    let safe = monitor.safe_work_area()?;
    let half_w = safe.width / 2;
    let rem_w = safe.width - half_w;
    let half_h = safe.height / 2;
    let rem_h = safe.height - half_h;

    let rect = match snap_zone {
        SnapZone::Fullscreen => monitor.bounds,
        SnapZone::Maximized => safe,
        SnapZone::LeftHalf => LogicalRect::new(safe.x, safe.y, half_w, safe.height),
        SnapZone::RightHalf => LogicalRect::new(safe.x + half_w as i32, safe.y, rem_w, safe.height),
        SnapZone::TopLeft => LogicalRect::new(safe.x, safe.y, half_w, half_h),
        SnapZone::TopRight => LogicalRect::new(safe.x + half_w as i32, safe.y, rem_w, half_h),
        SnapZone::BottomLeft => LogicalRect::new(safe.x, safe.y + half_h as i32, half_w, rem_h),
        SnapZone::BottomRight => {
            LogicalRect::new(safe.x + half_w as i32, safe.y + half_h as i32, rem_w, rem_h)
        }
        SnapZone::PictureInPicture => {
            let eff_min_w = min_size.0.max(PIP_MIN_WIDTH).min(safe.width);
            let w = (safe.width / 4)
                .clamp(eff_min_w, PIP_MAX_WIDTH.min(safe.width))
                .min(safe.width);
            let eff_min_h = min_size.1.max(PIP_MIN_HEIGHT).min(safe.height);
            let h = ((w * 9) / 16)
                .clamp(eff_min_h, PIP_MAX_HEIGHT.min(safe.height))
                .min(safe.height);
            let margin_x = PIP_MARGIN_PX.min(safe.width.saturating_sub(w));
            let margin_y = PIP_MARGIN_PX.min(safe.height.saturating_sub(h));
            let x = safe.x + (safe.width - w - margin_x) as i32;
            let y = safe.y + (safe.height - h - margin_y) as i32;
            LogicalRect::new(x, y, w, h)
        }
        SnapZone::Floating => {
            let eff_min_w = min_size.0.max(MIN_WINDOW_WIDTH).min(safe.width);
            let eff_min_h = min_size.1.max(MIN_WINDOW_HEIGHT).min(safe.height);
            let eff_max_w = max_size
                .map_or(safe.width, |(mw, _)| mw.max(eff_min_w))
                .min(safe.width);
            let eff_max_h = max_size
                .map_or(safe.height, |(_, mh)| mh.max(eff_min_h))
                .min(safe.height);
            let w = floating_rect.width.clamp(eff_min_w, eff_max_w);
            let h = floating_rect.height.clamp(eff_min_h, eff_max_h);
            let max_x = safe.x + (safe.width - w) as i32;
            let max_y = safe.y + (safe.height - h) as i32;
            let x = floating_rect.x.clamp(safe.x, max_x);
            let y = floating_rect.y.clamp(safe.y, max_y);
            LogicalRect::new(x, y, w, h)
        }
    };
    Ok(rect)
}

/// Reusable scratch buffers for zero-allocation steady-state execution of
/// [`run_selftest_with_scratch`].
#[derive(Default)]
pub struct WorkspaceSelftestScratch {
    policy: WorkspaceWindowPolicy,
    blob: Vec<u8>,
    decoded: AppLayoutStore,
}

impl WorkspaceSelftestScratch {
    /// Creates an empty selftest scratch instance.
    pub const fn new() -> Self {
        Self {
            policy: WorkspaceWindowPolicy::new(),
            blob: Vec::new(),
            decoded: AppLayoutStore::new(),
        }
    }
}

/// Runs the deterministic workspace selftest reusing `scratch` buffers with zero steady-state
/// heap allocations.
pub fn run_selftest_with_scratch(
    scratch: &mut WorkspaceSelftestScratch,
) -> WorkspaceSelftestReport {
    match run_selftest_inner(scratch) {
        Ok(report) => report,
        Err(err) => WorkspaceSelftestReport {
            ok: false,
            checks_passed: 0,
            tiling_insets_verified: false,
            z_order_security_verified: false,
            hotplug_rescue_verified: false,
            mru_focus_verified: false,
            layout_codec_verified: false,
            error: Some(err),
        },
    }
}

/// Runs a deterministic in-memory self-test exercising dual-monitor tiling/insets, z-order
/// lock-screen dominance, fullscreen direct scanout, hotplug rescue/restore, MRU focus, and
/// `CRNWSP01` CRC tamper fallback.
pub fn run_selftest() -> WorkspaceSelftestReport {
    let mut scratch = WorkspaceSelftestScratch::new();
    run_selftest_with_scratch(&mut scratch)
}

fn run_selftest_inner(
    scratch: &mut WorkspaceSelftestScratch,
) -> Result<WorkspaceSelftestReport, String> {
    scratch.policy.reset();
    let policy = &mut scratch.policy;
    let edp = MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(0, 0, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets::default(),
        is_primary: true,
    };
    let hdmi4k = MonitorWorkArea {
        id: MonitorId(2),
        bounds: LogicalRect::new(1920, 0, 3840, 2160),
        scale_pct: 150,
        insets: WorkAreaInsets::default(),
        is_primary: false,
    };
    policy
        .add_or_reconnect_monitor(edp)
        .map_err(|e| e.to_error_string())?;
    policy
        .add_or_reconnect_monitor(hdmi4k)
        .map_err(|e| e.to_error_string())?;

    // 1. Tiling respects safe work-area insets (never covers system bar or dock).
    let edp_safe = edp.safe_work_area().map_err(|e| e.to_error_string())?;
    let w1 = policy
        .open_window(WindowSpec {
            window_id: WindowId(1),
            app_key_hash: AppKeyHash::from_app_id("browser"),
            monitor_id: Some(edp.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::LeftHalf,
            floating_rect: LogicalRect::new(100, 100, 800, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .map_err(|e| e.to_error_string())?;
    if !edp_safe.contains_rect(w1.rect) || w1.rect.y != 32 {
        return Err(String::from("left half tile violated work-area insets"));
    }

    // 2. Fullscreen direct scanout + lock-screen z-order dominance.
    let w_game = policy
        .open_window(WindowSpec {
            window_id: WindowId(2),
            app_key_hash: AppKeyHash::from_app_id("fullscreen-game"),
            monitor_id: Some(hdmi4k.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Fullscreen,
            floating_rect: LogicalRect::new(2000, 100, 1280, 720),
            min_size: (640, 480),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .map_err(|e| e.to_error_string())?;
    if !matches!(
        policy.direct_scanout_decision(hdmi4k.id),
        Ok(DirectScanoutDecision::Eligible {
            window_id,
            bypass_backdrop_blur: true,
            ..
        }) if window_id == w_game.window_id
    ) {
        return Err(String::from(
            "opaque fullscreen did not qualify for direct scanout",
        ));
    }
    let _lock = policy
        .open_window(WindowSpec {
            window_id: WindowId(3),
            app_key_hash: AppKeyHash::from_app_id("lock-screen"),
            monitor_id: Some(hdmi4k.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::LockScreenCover,
            snap_zone: SnapZone::Fullscreen,
            floating_rect: hdmi4k.bounds,
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .map_err(|e| e.to_error_string())?;
    policy.set_lock_screen_active(true);
    if !matches!(
        policy.direct_scanout_decision(hdmi4k.id),
        Ok(DirectScanoutDecision::Denied(
            DirectScanoutDenied::LockScreenActive
        ))
    ) {
        return Err(String::from("lock screen failed to deny direct scanout"));
    }
    let mut zbuf = [ZOrderEntry::default(); 8];
    let zlen = policy
        .compute_z_order_into(hdmi4k.id, &mut zbuf)
        .map_err(|e| e.to_error_string())?;
    if zlen < 2 || zbuf[zlen - 1].layer != WindowLayer::LockScreenCover {
        return Err(String::from("lock screen not strictly topmost in z-order"));
    }
    policy.set_lock_screen_active(false);

    // 3. Hotplug unplug rescues w_game onto primary eDP and reconnect restores it to 4K HDMI.
    let mig = policy
        .unplug_monitor(hdmi4k.id)
        .map_err(|e| e.to_error_string())?;
    if mig.rescued_windows < 1
        || policy.window(w_game.window_id).map(|w| w.monitor_id) != Some(edp.id)
    {
        return Err(String::from(
            "unplug did not rescue window onto primary monitor",
        ));
    }
    let attach = policy
        .add_or_reconnect_monitor(hdmi4k)
        .map_err(|e| e.to_error_string())?;
    if attach.restored_windows < 1
        || policy.window(w_game.window_id).map(|w| w.monitor_id) != Some(hdmi4k.id)
    {
        return Err(String::from("reconnect did not restore rescued window"));
    }

    // 4. MRU focus fallback on close.
    let w_top = policy
        .open_window(WindowSpec {
            window_id: WindowId(4),
            app_key_hash: AppKeyHash::from_app_id("editor"),
            monitor_id: Some(edp.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::RightHalf,
            floating_rect: LogicalRect::new(200, 120, 800, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .map_err(|e| e.to_error_string())?;
    let promoted = policy
        .close_window(w_top.window_id)
        .map_err(|e| e.to_error_string())?;
    if promoted != Some(w1.window_id) {
        return Err(String::from(
            "MRU focus did not fall back to previous window",
        ));
    }

    // 5. CRNWSP01 encode/decode + CRC bit-flip fallback.
    policy
        .layout_store()
        .encode_into(&mut scratch.blob)
        .map_err(|e| e.to_error_string())?;
    let ok_valid = scratch.decoded.decode_or_default_into(&scratch.blob);
    if !ok_valid || scratch.decoded.is_empty() {
        return Err(String::from("CRNWSP01 valid roundtrip failed"));
    }
    scratch.blob[10] ^= 0xFF;
    let ok_corrupt = scratch.decoded.decode_or_default_into(&scratch.blob);
    if ok_corrupt || !scratch.decoded.is_empty() {
        return Err(String::from(
            "CRNWSP01 corrupt blob did not fall back cleanly",
        ));
    }

    Ok(WorkspaceSelftestReport {
        ok: true,
        checks_passed: 5,
        tiling_insets_verified: true,
        z_order_security_verified: true,
        hotplug_rescue_verified: true,
        mru_focus_verified: true,
        layout_codec_verified: true,
        error: None,
    })
}

#[inline]
fn parse_remembered_app_chunk(
    chunk: &[u8; 38],
) -> Result<RememberedAppLayout, WorkspacePolicyError> {
    let app_key_hash = u64::from_le_bytes([
        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
    ]);
    if app_key_hash == 0 {
        return Err(WorkspacePolicyError::InvalidIdentifier("app_key_hash"));
    }
    let mon_id = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
    if mon_id == 0 {
        return Err(WorkspacePolicyError::InvalidIdentifier("monitor_id"));
    }
    if !(MIN_WORKSPACE_INDEX..=MAX_WORKSPACE_INDEX).contains(&chunk[12]) {
        return Err(WorkspacePolicyError::InvalidWorkspace(chunk[12]));
    }
    let snap_zone = SnapZone::from_u8(chunk[13]).ok_or(
        WorkspacePolicyError::CorruptLayoutStore("invalid snap_zone"),
    )?;
    let x = i32::from_le_bytes([chunk[14], chunk[15], chunk[16], chunk[17]]);
    let y = i32::from_le_bytes([chunk[18], chunk[19], chunk[20], chunk[21]]);
    let width = u32::from_le_bytes([chunk[22], chunk[23], chunk[24], chunk[25]]);
    let height = u32::from_le_bytes([chunk[26], chunk[27], chunk[28], chunk[29]]);
    let last_updated_seq = u64::from_le_bytes([
        chunk[30], chunk[31], chunk[32], chunk[33], chunk[34], chunk[35], chunk[36], chunk[37],
    ]);
    Ok(RememberedAppLayout {
        app_key_hash: AppKeyHash(app_key_hash),
        preferred_monitor_id: MonitorId(mon_id),
        workspace_id: WorkspaceId(chunk[12]),
        snap_zone,
        floating_rect: LogicalRect::new(x, y, width, height),
        last_updated_seq,
    })
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

#[inline]
fn push_bool_str(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

fn write_json_escaped(out: &mut String, input: &str) {
    let bytes = input.as_bytes();
    let mut chunk_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' || b < 0x20 {
            if chunk_start < i {
                out.push_str(&input[chunk_start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => {}
            }
            chunk_start = i + 1;
        }
    }
    if chunk_start < bytes.len() {
        out.push_str(&input[chunk_start..]);
    }
}
