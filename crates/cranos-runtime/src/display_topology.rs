#![forbid(unsafe_code)]

//! Multi-head physical display topology, native highest-refresh mode selection, hotplug recovery,
//! and CRC32-authenticated persistent monitor layout (`CRNDSP01`).
//!
//! Pure, `no_std`-compatible runtime logic consuming live DRM display inventories from
//! [`crate::gpu_protocol::displays`] without any hardware side effects or `unsafe` code.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee_update;
use crate::gpu_protocol::displays::{Connector, DisplayInventory, Mode};

/// Minimum valid horizontal resolution in pixels.
pub const MIN_MODE_WIDTH: u32 = 320;
/// Minimum valid vertical resolution in pixels.
pub const MIN_MODE_HEIGHT: u32 = 200;
/// Maximum valid horizontal resolution in pixels (8K).
pub const MAX_MODE_WIDTH: u32 = 8192;
/// Maximum valid vertical resolution in pixels (8K).
pub const MAX_MODE_HEIGHT: u32 = 8192;
/// Minimum valid refresh rate in millihertz (20 Hz).
pub const MIN_REFRESH_MHZ: u32 = 20_000;
/// Maximum valid refresh rate in millihertz (500 Hz).
pub const MAX_REFRESH_MHZ: u32 = 500_000;
/// Minimum supported per-monitor HiDPI scale percentage (`100%`).
pub const MIN_SCALE_PCT: u16 = 100;
/// Maximum supported per-monitor HiDPI scale percentage (`300%`).
pub const MAX_SCALE_PCT: u16 = 300;
/// Default per-monitor HiDPI scale percentage (`100%`).
pub const DEFAULT_SCALE_PCT: u16 = 100;
/// Magic header identifying serialized persistent display topology records (`CRNDSP01`).
pub const CONFIG_MAGIC: &[u8; 8] = b"CRNDSP01";
/// Maximum number of saved per-monitor profiles persisted in one config record.
pub const MAX_SAVED_PROFILES: usize = 32;

const MAX_CONNECTOR_NAME_BYTES: usize = 64;
const SCANOUT_ALIGN_BYTES: u64 = 2 << 20;
const SCANOUT_BUFFERS_PER_MONITOR: u64 = 2;
const BYTES_PER_PIXEL: u64 = 4;

/// Validation or decode error returned by display topology operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyError {
    /// No connected physical output with at least one valid mode was found.
    NoConnectedDisplays,
    /// Disabling every connected monitor is forbidden.
    AtLeastOneActiveDisplayRequired,
    /// The requested connector name does not match any connected display.
    UnknownConnector,
    /// The requested `(width, height, refresh_mhz)` timing is invalid or unsupported by the connector.
    UnsupportedMode,
    /// The requested HiDPI scale percentage is outside `100..=300`.
    InvalidScale,
    /// Two enabled monitors overlap in `LayoutArrangement::Custom`.
    OverlappingCustomPlacement,
    /// Total required scanout VRAM exceeds the supplied VRAM budget.
    InsufficientScanoutVram {
        /// Minimum scanout VRAM required by the proposed topology.
        required_bytes: u64,
        /// Available VRAM budget.
        available_bytes: u64,
    },
    /// Serialized `CRNDSP01` layout buffer failed magic, bounds, or CRC32 authentication.
    CorruptConfig,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoConnectedDisplays => write!(f, "no connected displays with valid modes"),
            Self::AtLeastOneActiveDisplayRequired => {
                write!(f, "at least one connected display must remain enabled")
            }
            Self::UnknownConnector => write!(f, "unknown or disconnected display connector"),
            Self::UnsupportedMode => write!(f, "unsupported or invalid display mode"),
            Self::InvalidScale => {
                write!(
                    f,
                    "display scale must be within {MIN_SCALE_PCT}..={MAX_SCALE_PCT}%"
                )
            }
            Self::OverlappingCustomPlacement => {
                write!(f, "custom monitor placements must not overlap")
            }
            Self::InsufficientScanoutVram {
                required_bytes,
                available_bytes,
            } => write!(
                f,
                "insufficient scanout VRAM: need {} MiB, available {} MiB",
                required_bytes >> 20,
                available_bytes >> 20
            ),
            Self::CorruptConfig => write!(f, "corrupt or invalid CRNDSP01 display layout config"),
        }
    }
}

/// One advertised display mode for a physical connector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConnectorMode {
    /// Horizontal active pixels.
    pub width: u32,
    /// Vertical active pixels.
    pub height: u32,
    /// Vertical refresh rate in millihertz (e.g. `60_000` for 60.00 Hz, `144_014` for 144.01 Hz).
    pub refresh_mhz: u32,
    /// Whether DRM marked this timing as preferred.
    pub preferred: bool,
}

impl ConnectorMode {
    /// Converts a wire-protocol [`Mode`] into a [`ConnectorMode`].
    pub const fn from_protocol(mode: &Mode) -> Self {
        Self {
            width: mode.width,
            height: mode.height,
            refresh_mhz: mode.millihz,
            preferred: mode.is_preferred(),
        }
    }

    /// Returns `true` when resolution and refresh rate stay within safe physical bounds.
    pub const fn is_valid(&self) -> bool {
        self.width >= MIN_MODE_WIDTH
            && self.width <= MAX_MODE_WIDTH
            && self.height >= MIN_MODE_HEIGHT
            && self.height <= MAX_MODE_HEIGHT
            && self.refresh_mhz >= MIN_REFRESH_MHZ
            && self.refresh_mhz <= MAX_REFRESH_MHZ
    }

    /// Total active pixel area (`width * height`).
    pub const fn pixel_area(&self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }

    /// Refresh rate rounded to the nearest integer Hz.
    pub const fn hz_rounded(&self) -> u32 {
        (self.refresh_mhz + 500) / 1000
    }

    /// Minimum double-buffered 32-bit scanout VRAM footprint for this mode (2 MiB aligned).
    pub const fn min_scanout_bytes(&self) -> u64 {
        let single = (self.width as u64) * (self.height as u64) * BYTES_PER_PIXEL;
        let aligned = (single + SCANOUT_ALIGN_BYTES - 1) & !(SCANOUT_ALIGN_BYTES - 1);
        aligned * SCANOUT_BUFFERS_PER_MONITOR
    }
}

/// Selects the optimal native mode for a connector:
/// 1. Filters out invalid (`< 320x200`, `> 8192x8192`, zero, or out-of-range refresh) modes.
/// 2. If any valid mode is marked `preferred`, locks onto the highest-area preferred native
///    resolution and picks the **highest refresh rate** advertised at that native resolution
///    (guaranteeing 60 Hz+ is always chosen over 24/25/30 Hz at the same native resolution).
/// 3. If no mode carries the `preferred` flag, picks the largest pixel area, breaking ties by
///    highest refresh rate.
pub fn select_preferred_mode(modes: &[ConnectorMode]) -> Option<ConnectorMode> {
    let mut best_pref: Option<ConnectorMode> = None;
    for &m in modes {
        if !m.is_valid() || !m.preferred {
            continue;
        }
        best_pref = Some(match best_pref {
            None => m,
            Some(cur) => {
                if (m.pixel_area(), m.refresh_mhz) > (cur.pixel_area(), cur.refresh_mhz) {
                    m
                } else {
                    cur
                }
            }
        });
    }

    if let Some(pref) = best_pref {
        let mut best_at_native = pref;
        for &m in modes {
            if !m.is_valid() || m.width != pref.width || m.height != pref.height {
                continue;
            }
            if m.refresh_mhz > best_at_native.refresh_mhz
                || (m.refresh_mhz == best_at_native.refresh_mhz
                    && m.preferred
                    && !best_at_native.preferred)
            {
                best_at_native = m;
            }
        }
        return Some(best_at_native);
    }

    let mut best_any: Option<ConnectorMode> = None;
    for &m in modes {
        if !m.is_valid() {
            continue;
        }
        best_any = Some(match best_any {
            None => m,
            Some(cur) => {
                if (m.pixel_area(), m.refresh_mhz) > (cur.pixel_area(), cur.refresh_mhz) {
                    m
                } else {
                    cur
                }
            }
        });
    }
    best_any
}

/// Live connected physical output extracted from `gpu-service` DRM inventory or UEFI GOP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectedOutput {
    /// Stable DRM connector ID (or synthetic `1` for UEFI GOP fallback).
    pub connector_id: u32,
    /// Canonical DRM connector name (e.g. `"eDP-1"`, `"HDMI-A-1"`).
    pub name: String,
    /// Active CRTC ID (`0` when unattached).
    pub crtc: u32,
    /// Current active scanout mode reported by DRM/firmware, if any.
    pub current_mode: Option<ConnectorMode>,
    /// All advertised timing modes for this connector.
    pub modes: Vec<ConnectorMode>,
}

impl ConnectedOutput {
    /// Converts a protocol [`Connector`] when it is connected (or actively scanning out).
    pub fn from_protocol(connector: &Connector) -> Option<Self> {
        if connector.connected != Some(true) && connector.current.is_none() {
            return None;
        }
        let current_mode = connector.current.as_ref().map(ConnectorMode::from_protocol);
        let mut modes =
            Vec::with_capacity(connector.modes.len() + usize::from(current_mode.is_some()));
        for mode in &connector.modes {
            modes.push(ConnectorMode::from_protocol(mode));
        }
        if let Some(cur) = current_mode
            && cur.is_valid()
            && !modes.iter().any(|m| {
                m.width == cur.width && m.height == cur.height && m.refresh_mhz == cur.refresh_mhz
            })
        {
            modes.push(cur);
        }
        Some(Self {
            connector_id: connector.id,
            name: connector.name(),
            crtc: connector.crtc,
            current_mode,
            modes,
        })
    }

    /// Extracts all connected physical outputs from a [`DisplayInventory`].
    pub fn list_from_inventory(inventory: &DisplayInventory) -> Vec<Self> {
        let mut out = Vec::with_capacity(inventory.items.len());
        for item in &inventory.items {
            if let Some(conn) = Self::from_protocol(item) {
                out.push(conn);
            }
        }
        out
    }

    /// Computes a deterministic CRC32 fingerprint of the connector's valid mode table.
    pub fn mode_fingerprint(&self) -> u32 {
        const STACK_MODES: usize = 64;
        let mut stack: [(u32, u32, u32, u8); STACK_MODES] = [(0, 0, 0, 0); STACK_MODES];
        let mut stack_len = 0usize;
        let mut heap: Option<Vec<(u32, u32, u32, u8)>> = None;

        for m in &self.modes {
            if !m.is_valid() {
                continue;
            }
            let item = (m.width, m.height, m.refresh_mhz, u8::from(m.preferred));
            if let Some(vec) = &mut heap {
                vec.push(item);
            } else if stack_len < STACK_MODES {
                stack[stack_len] = item;
                stack_len += 1;
            } else {
                let mut vec = Vec::with_capacity(self.modes.len());
                vec.extend_from_slice(&stack);
                vec.push(item);
                heap = Some(vec);
            }
        }

        let mut crc = crc32_ieee_update(0, self.name.as_bytes());
        crc = crc32_ieee_update(crc, &[0u8]);

        let mut batch = [0u8; 13 * 16];
        let mut batch_len = 0usize;
        let feed_modes = |modes: &mut [(u32, u32, u32, u8)],
                          crc: &mut u32,
                          batch: &mut [u8; 13 * 16],
                          batch_len: &mut usize| {
            modes.sort_unstable();
            let mut prev: Option<(u32, u32, u32, u8)> = None;
            for &item in modes.iter() {
                if prev == Some(item) {
                    continue;
                }
                prev = Some(item);
                let (w, h, r, p) = item;
                if *batch_len + 13 > batch.len() {
                    *crc = crc32_ieee_update(*crc, &batch[..*batch_len]);
                    *batch_len = 0;
                }
                let off = *batch_len;
                batch[off..off + 4].copy_from_slice(&w.to_le_bytes());
                batch[off + 4..off + 8].copy_from_slice(&h.to_le_bytes());
                batch[off + 8..off + 12].copy_from_slice(&r.to_le_bytes());
                batch[off + 12] = p;
                *batch_len += 13;
            }
        };

        if let Some(mut vec) = heap {
            feed_modes(&mut vec, &mut crc, &mut batch, &mut batch_len);
        } else {
            feed_modes(
                &mut stack[..stack_len],
                &mut crc,
                &mut batch,
                &mut batch_len,
            );
        }
        if batch_len > 0 {
            crc = crc32_ieee_update(crc, &batch[..batch_len]);
        }
        crc
    }

    /// Returns the best matching valid mode for `(width, height)` and optional `refresh_mhz`.
    /// When `refresh_mhz` is `None`, selects the highest refresh rate at `(width, height)`.
    pub fn find_supported_mode(
        &self,
        width: u32,
        height: u32,
        refresh_mhz: Option<u32>,
    ) -> Option<ConnectorMode> {
        let mut best: Option<ConnectorMode> = None;
        for &m in &self.modes {
            if !m.is_valid() || m.width != width || m.height != height {
                continue;
            }
            if let Some(want_mhz) = refresh_mhz {
                if m.refresh_mhz == want_mhz {
                    return Some(m);
                }
            } else {
                best = Some(match best {
                    None => m,
                    Some(cur) if m.refresh_mhz > cur.refresh_mhz => m,
                    Some(cur) => cur,
                });
            }
        }
        best
    }
}

/// Multi-head spatial layout strategy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LayoutArrangement {
    /// Primary at origin, secondary displays tiled to the right.
    #[default]
    ExtendRight,
    /// Secondary displays tiled to the left of primary (normalized to `(0, 0)`).
    ExtendLeft,
    /// Secondary displays tiled above primary (normalized to `(0, 0)`).
    ExtendAbove,
    /// Secondary displays tiled below primary.
    ExtendBelow,
    /// All enabled displays mirror the same `(0, 0)` desktop origin.
    Mirror,
    /// Enable only the specified connector name.
    Single(String),
    /// Explicit per-monitor `(x, y)` coordinates validated for non-overlap.
    Custom,
}

impl LayoutArrangement {
    /// Parses a layout name (`extend_right`, `extend_left`, `extend_above`, `extend_below`,
    /// `mirror`, `custom`, or `single:<connector>`).
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("extend_right") || s.eq_ignore_ascii_case("extend") {
            Some(Self::ExtendRight)
        } else if s.eq_ignore_ascii_case("extend_left") {
            Some(Self::ExtendLeft)
        } else if s.eq_ignore_ascii_case("extend_above") {
            Some(Self::ExtendAbove)
        } else if s.eq_ignore_ascii_case("extend_below") {
            Some(Self::ExtendBelow)
        } else if s.eq_ignore_ascii_case("mirror") || s.eq_ignore_ascii_case("clone") {
            Some(Self::Mirror)
        } else if s.eq_ignore_ascii_case("custom") {
            Some(Self::Custom)
        } else if let Some(name) = s
            .strip_prefix("single:")
            .or_else(|| s.strip_prefix("SINGLE:"))
        {
            let trimmed = name.trim();
            (!trimmed.is_empty() && trimmed.len() <= MAX_CONNECTOR_NAME_BYTES)
                .then(|| Self::Single(String::from(trimmed)))
        } else {
            None
        }
    }

    /// Canonical lowercase label for serialization and JSON responses.
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::ExtendRight => "extend_right",
            Self::ExtendLeft => "extend_left",
            Self::ExtendAbove => "extend_above",
            Self::ExtendBelow => "extend_below",
            Self::Mirror => "mirror",
            Self::Single(_) => "single",
            Self::Custom => "custom",
        }
    }

    fn tag(&self) -> u8 {
        match self {
            Self::ExtendRight => 0,
            Self::ExtendLeft => 1,
            Self::ExtendAbove => 2,
            Self::ExtendBelow => 3,
            Self::Mirror => 4,
            Self::Single(_) => 5,
            Self::Custom => 6,
        }
    }
}

/// Axis-aligned monitor rectangle in either physical pixel or logical HiDPI coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayRect {
    /// Left edge coordinate.
    pub x: i32,
    /// Top edge coordinate.
    pub y: i32,
    /// Width in coordinate units.
    pub width: u32,
    /// Height in coordinate units.
    pub height: u32,
}

impl DisplayRect {
    /// Exclusive right edge (`x + width`).
    pub const fn right(&self) -> i64 {
        (self.x as i64) + (self.width as i64)
    }

    /// Exclusive bottom edge (`y + height`).
    pub const fn bottom(&self) -> i64 {
        (self.y as i64) + (self.height as i64)
    }

    /// Returns `true` when `(px, py)` falls inside `[x, x + width) x [y, y + height)`.
    pub const fn contains(&self, px: i32, py: i32) -> bool {
        let px64 = px as i64;
        let py64 = py as i64;
        px64 >= self.x as i64
            && px64 < self.right()
            && py64 >= self.y as i64
            && py64 < self.bottom()
    }

    /// Returns `true` when two non-empty rectangles share strictly positive overlap area.
    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.width == 0 || self.height == 0 || other.width == 0 || other.height == 0 {
            return false;
        }
        (self.x as i64) < other.right()
            && (other.x as i64) < self.right()
            && (self.y as i64) < other.bottom()
            && (other.y as i64) < self.bottom()
    }

    /// Clamps `(px, py)` onto the closed interior `[x, right - 1] x [y, bottom - 1]`.
    pub fn clamp_point(&self, px: i32, py: i32) -> (i32, i32) {
        if self.width == 0 || self.height == 0 {
            return (self.x, self.y);
        }
        let max_x = (self.right() - 1).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let max_y = (self.bottom() - 1).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        (px.clamp(self.x, max_x), py.clamp(self.y, max_y))
    }
}

/// Resolved runtime placement for one connected physical monitor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorPlacement {
    /// Hardware connector ID.
    pub connector_id: u32,
    /// Connector name (e.g. `"eDP-1"`, `"HDMI-A-1"`).
    pub name: String,
    /// Selected native/configured timing mode.
    pub mode: ConnectorMode,
    /// Mode-list fingerprint for hotplug profile matching.
    pub mode_fingerprint: u32,
    /// Per-monitor HiDPI scale percentage (`100..=300`).
    pub scale_pct: u16,
    /// Physical pixel rectangle inside the virtual framebuffer space.
    pub physical_rect: DisplayRect,
    /// Logical HiDPI-scaled desktop coordinate rectangle.
    pub logical_rect: DisplayRect,
    /// Whether this monitor is the primary desktop display.
    pub primary: bool,
    /// Whether scanout is enabled on this monitor.
    pub enabled: bool,
}

/// Persisted per-monitor preferences keyed by connector name and mode-list fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedMonitorProfile {
    /// Connector name (e.g. `"HDMI-A-1"`).
    pub name: String,
    /// CRC32 fingerprint of the monitor's advertised valid modes when saved.
    pub mode_fingerprint: u32,
    /// Saved mode width.
    pub width: u32,
    /// Saved mode height.
    pub height: u32,
    /// Saved refresh rate in millihertz.
    pub refresh_mhz: u32,
    /// Saved HiDPI scale percentage (`100..=300`).
    pub scale_pct: u16,
    /// Saved custom X coordinate (physical pixels).
    pub custom_x: i32,
    /// Saved custom Y coordinate (physical pixels).
    pub custom_y: i32,
    /// Whether this monitor was enabled when saved.
    pub enabled: bool,
    /// Whether this monitor was marked primary when saved.
    pub primary: bool,
}

/// Persistent display layout configuration serialized with `CRNDSP01` + IEEE CRC32.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayProfileStore {
    /// Preferred spatial arrangement.
    pub arrangement: LayoutArrangement,
    /// Preferred primary connector name, if explicitly selected.
    pub primary_connector: Option<String>,
    /// Saved per-connector profiles restored automatically on hotplug reconnect.
    pub profiles: Vec<SavedMonitorProfile>,
}

impl DisplayProfileStore {
    /// Creates an empty auto-preferred profile store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up a saved profile by connector name.
    pub fn profile_for(&self, name: &str) -> Option<&SavedMonitorProfile> {
        self.profiles.iter().find(|p| p.name == name)
    }

    /// Inserts or replaces a saved profile for `profile.name`, enforcing [`MAX_SAVED_PROFILES`].
    pub fn upsert_profile(&mut self, profile: SavedMonitorProfile) {
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.name == profile.name) {
            *existing = profile;
            return;
        }
        if self.profiles.len() >= MAX_SAVED_PROFILES {
            self.profiles.remove(0);
        }
        self.profiles.push(profile);
    }

    /// Returns the exact serialized `CRNDSP01` byte length of this store.
    pub fn encoded_len(&self) -> usize {
        let single_len = match &self.arrangement {
            LayoutArrangement::Single(name) => name.len().min(MAX_CONNECTOR_NAME_BYTES),
            _ => 0,
        };
        let primary_len = self
            .primary_connector
            .as_deref()
            .unwrap_or("")
            .len()
            .min(MAX_CONNECTOR_NAME_BYTES);
        let mut len = CONFIG_MAGIC.len() + 1 + (2 + single_len) + (2 + primary_len) + 2 + 4;
        for p in self.profiles.iter().take(MAX_SAVED_PROFILES) {
            len += 2 + p.name.len().min(MAX_CONNECTOR_NAME_BYTES) + 27;
        }
        len
    }

    /// Encodes the store directly into `out` in the CRC32-authenticated `CRNDSP01` format.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.encoded_len());
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(self.arrangement.tag());
        match &self.arrangement {
            LayoutArrangement::Single(name) => write_str(out, name),
            _ => write_str(out, ""),
        }
        write_str(out, self.primary_connector.as_deref().unwrap_or(""));
        let count = self.profiles.len().min(MAX_SAVED_PROFILES) as u16;
        out.extend_from_slice(&count.to_le_bytes());
        for p in self.profiles.iter().take(count as usize) {
            write_str(out, &p.name);
            out.extend_from_slice(&p.mode_fingerprint.to_le_bytes());
            out.extend_from_slice(&p.width.to_le_bytes());
            out.extend_from_slice(&p.height.to_le_bytes());
            out.extend_from_slice(&p.refresh_mhz.to_le_bytes());
            out.extend_from_slice(&p.scale_pct.to_le_bytes());
            out.extend_from_slice(&p.custom_x.to_le_bytes());
            out.extend_from_slice(&p.custom_y.to_le_bytes());
            let flags = u8::from(p.enabled) | (u8::from(p.primary) << 1);
            out.push(flags);
        }
        let crc = crc32_ieee_update(0, out);
        out.extend_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the store into the deterministic CRC32-authenticated `CRNDSP01` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out);
        out
    }

    /// Decodes and authenticates a `CRNDSP01` payload, failing closed on any CRC or bounds error.
    pub fn decode(raw: &[u8]) -> Result<Self, TopologyError> {
        if raw.len() < CONFIG_MAGIC.len() + 4 || !raw.starts_with(CONFIG_MAGIC) {
            return Err(TopologyError::CorruptConfig);
        }
        let body_len = raw.len() - 4;
        let expected_crc = u32::from_le_bytes([
            raw[body_len],
            raw[body_len + 1],
            raw[body_len + 2],
            raw[body_len + 3],
        ]);
        if crc32_ieee_update(0, &raw[..body_len]) != expected_crc {
            return Err(TopologyError::CorruptConfig);
        }

        let mut cur = CONFIG_MAGIC.len();
        let body = &raw[..body_len];
        let arr_tag = read_u8(body, &mut cur)?;
        let single_name = read_str_slice(body, &mut cur)?;
        let arrangement = match arr_tag {
            0 => LayoutArrangement::ExtendRight,
            1 => LayoutArrangement::ExtendLeft,
            2 => LayoutArrangement::ExtendAbove,
            3 => LayoutArrangement::ExtendBelow,
            4 => LayoutArrangement::Mirror,
            5 => {
                if single_name.is_empty() {
                    return Err(TopologyError::CorruptConfig);
                }
                LayoutArrangement::Single(String::from(single_name))
            }
            6 => LayoutArrangement::Custom,
            _ => return Err(TopologyError::CorruptConfig),
        };
        let primary_raw = read_str_slice(body, &mut cur)?;
        let primary_connector = (!primary_raw.is_empty()).then(|| String::from(primary_raw));

        let count = read_u16(body, &mut cur)? as usize;
        if count > MAX_SAVED_PROFILES {
            return Err(TopologyError::CorruptConfig);
        }
        let mut profiles = Vec::with_capacity(count);
        for _ in 0..count {
            let name_slice = read_str_slice(body, &mut cur)?;
            if name_slice.is_empty() {
                return Err(TopologyError::CorruptConfig);
            }
            let mode_fingerprint = read_u32(body, &mut cur)?;
            let width = read_u32(body, &mut cur)?;
            let height = read_u32(body, &mut cur)?;
            let refresh_mhz = read_u32(body, &mut cur)?;
            let scale_pct = read_u16(body, &mut cur)?;
            let custom_x = read_i32(body, &mut cur)?;
            let custom_y = read_i32(body, &mut cur)?;
            let flags = read_u8(body, &mut cur)?;
            if !(MIN_SCALE_PCT..=MAX_SCALE_PCT).contains(&scale_pct) || (flags & !3) != 0 {
                return Err(TopologyError::CorruptConfig);
            }
            profiles.push(SavedMonitorProfile {
                name: String::from(name_slice),
                mode_fingerprint,
                width,
                height,
                refresh_mhz,
                scale_pct,
                custom_x,
                custom_y,
                enabled: (flags & 1) != 0,
                primary: (flags & 2) != 0,
            });
        }
        if cur != body.len() {
            return Err(TopologyError::CorruptConfig);
        }
        Ok(Self {
            arrangement,
            primary_connector,
            profiles,
        })
    }

    /// Decodes a `CRNDSP01` buffer or falls back cleanly to auto-preferred defaults on corruption.
    pub fn decode_or_default(raw: &[u8]) -> Self {
        Self::decode(raw).unwrap_or_default()
    }

    /// Computes the IEEE CRC32 checksum of the serialized store without heap allocations.
    pub fn config_crc32(&self) -> u32 {
        let mut crc = crc32_ieee_update(0, CONFIG_MAGIC);
        crc = crc32_ieee_update(crc, &[self.arrangement.tag()]);
        crc = crc32_str_field(
            crc,
            match &self.arrangement {
                LayoutArrangement::Single(name) => name.as_str(),
                _ => "",
            },
        );
        crc = crc32_str_field(crc, self.primary_connector.as_deref().unwrap_or(""));
        let count = self.profiles.len().min(MAX_SAVED_PROFILES) as u16;
        crc = crc32_ieee_update(crc, &count.to_le_bytes());

        let mut tail = [0u8; 27];
        for p in self.profiles.iter().take(count as usize) {
            crc = crc32_str_field(crc, &p.name);
            tail[0..4].copy_from_slice(&p.mode_fingerprint.to_le_bytes());
            tail[4..8].copy_from_slice(&p.width.to_le_bytes());
            tail[8..12].copy_from_slice(&p.height.to_le_bytes());
            tail[12..16].copy_from_slice(&p.refresh_mhz.to_le_bytes());
            tail[16..18].copy_from_slice(&p.scale_pct.to_le_bytes());
            tail[18..22].copy_from_slice(&p.custom_x.to_le_bytes());
            tail[22..26].copy_from_slice(&p.custom_y.to_le_bytes());
            tail[26] = u8::from(p.enabled) | (u8::from(p.primary) << 1);
            crc = crc32_ieee_update(crc, &tail);
        }
        crc
    }
}

/// Incremental configuration change for one monitor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MonitorConfigPatch {
    /// Target connector name (e.g. `"HDMI-A-1"`).
    pub name: String,
    /// Optional target mode width (must be paired with `height`).
    pub width: Option<u32>,
    /// Optional target mode height (must be paired with `width`).
    pub height: Option<u32>,
    /// Optional exact refresh rate in millihertz; if omitted when `(width, height)` is set, picks
    /// the highest supported refresh rate at that resolution.
    pub refresh_mhz: Option<u32>,
    /// Optional HiDPI scale percentage (`100..=300`).
    pub scale_pct: Option<u16>,
    /// Optional custom X coordinate.
    pub x: Option<i32>,
    /// Optional custom Y coordinate.
    pub y: Option<i32>,
    /// Optional enabled toggle.
    pub enabled: Option<bool>,
    /// Optional primary designation.
    pub primary: Option<bool>,
}

/// Transactional topology update request applied via [`DisplayTopology::apply_update`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopologyUpdate {
    /// Optional new spatial arrangement.
    pub arrangement: Option<LayoutArrangement>,
    /// Optional new primary connector name.
    pub primary: Option<String>,
    /// Optional per-monitor overrides.
    pub monitors: Vec<MonitorConfigPatch>,
    /// When `true`, clears saved overrides and re-selects native highest-refresh auto defaults.
    pub reset_auto: bool,
}

/// Validated, non-overlapping multi-head display topology and coordinate-space layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayTopology {
    /// Active spatial arrangement.
    pub arrangement: LayoutArrangement,
    /// Per-connector resolved modes, scales, and coordinates.
    pub placements: Vec<MonitorPlacement>,
    /// Connector name of the active primary monitor.
    pub primary_connector: String,
    /// Bounding box width in physical pixels.
    pub virtual_physical_width: u32,
    /// Bounding box height in physical pixels.
    pub virtual_physical_height: u32,
    /// Bounding box width in logical HiDPI coordinates.
    pub virtual_logical_width: u32,
    /// Bounding box height in logical HiDPI coordinates.
    pub virtual_logical_height: u32,
    /// Minimum double-buffered 32-bit scanout VRAM bytes across all enabled displays.
    pub min_scanout_vram_bytes: u64,
}

impl DisplayTopology {
    /// Reconciles live connected hardware outputs against persisted `store` preferences,
    /// recovering cleanly from hotplug disconnect/reconnect without stranding the desktop.
    pub fn reconcile(
        outputs: &[ConnectedOutput],
        store: &DisplayProfileStore,
        available_vram_bytes: Option<u64>,
    ) -> Result<Self, TopologyError> {
        let mut out = Self {
            arrangement: LayoutArrangement::ExtendRight,
            placements: Vec::new(),
            primary_connector: String::new(),
            virtual_physical_width: 0,
            virtual_physical_height: 0,
            virtual_logical_width: 0,
            virtual_logical_height: 0,
            min_scanout_vram_bytes: 0,
        };
        Self::reconcile_into(outputs, store, available_vram_bytes, &mut out)?;
        Ok(out)
    }

    /// Reconciles live outputs directly into `out`, reusing `out.placements` and string capacity
    /// with zero heap allocations for up to 8 connected monitors in steady state.
    pub fn reconcile_into(
        outputs: &[ConnectedOutput],
        store: &DisplayProfileStore,
        available_vram_bytes: Option<u64>,
        out: &mut DisplayTopology,
    ) -> Result<(), TopologyError> {
        let Some(first) = outputs.first() else {
            return Err(TopologyError::NoConnectedDisplays);
        };
        const STACK_HEADS: usize = 8;
        let dummy = ValidOutput {
            out: first,
            preferred_mode: ConnectorMode {
                width: 0,
                height: 0,
                refresh_mhz: 0,
                preferred: false,
            },
            mode_fingerprint: 0,
        };
        let mut stack: [ValidOutput<'_>; STACK_HEADS] = [dummy; STACK_HEADS];
        let mut heap: Option<Vec<ValidOutput<'_>>> = None;
        let valid_len = collect_valid_outputs(outputs, &mut stack, &mut heap)?;
        let valid = match &heap {
            Some(v) => v.as_slice(),
            None => &stack[..valid_len],
        };
        Self::build_valid_into(valid, store, available_vram_bytes, false, out)
    }

    /// Transactionally validates and applies `update` directly into `out`, reusing `out`'s
    /// allocations and mutating `store` only on success.
    pub fn apply_update_into(
        outputs: &[ConnectedOutput],
        store: &mut DisplayProfileStore,
        update: &TopologyUpdate,
        available_vram_bytes: Option<u64>,
        out: &mut DisplayTopology,
    ) -> Result<(), TopologyError> {
        let Some(first) = outputs.first() else {
            return Err(TopologyError::NoConnectedDisplays);
        };
        const STACK_HEADS: usize = 8;
        let dummy = ValidOutput {
            out: first,
            preferred_mode: ConnectorMode {
                width: 0,
                height: 0,
                refresh_mhz: 0,
                preferred: false,
            },
            mode_fingerprint: 0,
        };
        let mut stack: [ValidOutput<'_>; STACK_HEADS] = [dummy; STACK_HEADS];
        let mut heap: Option<Vec<ValidOutput<'_>>> = None;
        let valid_len = collect_valid_outputs(outputs, &mut stack, &mut heap)?;
        let valid_outputs = match &heap {
            Some(v) => v.as_slice(),
            None => &stack[..valid_len],
        };

        let can_transact_in_place = !update.reset_auto
            && store.profiles.len() <= STACK_HEADS
            && valid_outputs
                .iter()
                .all(|v| store.profile_for(&v.out.name).is_some())
            && store
                .primary_connector
                .as_deref()
                .is_none_or(|s| s.len() <= 64)
            && match &store.arrangement {
                LayoutArrangement::Single(s) => s.len() <= 64,
                _ => true,
            };

        if can_transact_in_place {
            let mut saved_scalars = [ProfileScalars::ZERO; STACK_HEADS];
            let saved_len = store.profiles.len();
            for (dst, p) in saved_scalars[..saved_len].iter_mut().zip(&store.profiles) {
                *dst = ProfileScalars::from_profile(p);
            }
            let saved_primary = store
                .primary_connector
                .as_deref()
                .map(StackName64::from_str);
            let saved_arr = SavedArrangement::from_arrangement(&store.arrangement);

            let res = Self::apply_update_to_store(
                valid_outputs,
                store,
                update,
                available_vram_bytes,
                out,
            );
            if let Err(err) = res {
                store.profiles.truncate(saved_len);
                for (p, s) in store.profiles.iter_mut().zip(&saved_scalars[..saved_len]) {
                    s.restore(p);
                }
                match saved_primary {
                    Some(name) => assign_opt_str(&mut store.primary_connector, name.as_str()),
                    None => store.primary_connector = None,
                }
                saved_arr.restore(&mut store.arrangement);
                return Err(err);
            }
            return Ok(());
        }

        let mut candidate = if update.reset_auto {
            DisplayProfileStore::new()
        } else {
            store.clone()
        };
        Self::apply_update_to_store(
            valid_outputs,
            &mut candidate,
            update,
            available_vram_bytes,
            out,
        )?;
        *store = candidate;
        Ok(())
    }

    fn apply_update_to_store(
        valid_outputs: &[ValidOutput<'_>],
        candidate: &mut DisplayProfileStore,
        update: &TopologyUpdate,
        available_vram_bytes: Option<u64>,
        out: &mut DisplayTopology,
    ) -> Result<(), TopologyError> {
        // Ensure every currently connected monitor has a baseline saved profile before patching.
        if valid_outputs
            .iter()
            .any(|v| candidate.profile_for(&v.out.name).is_none())
        {
            Self::build_valid_into(valid_outputs, candidate, None, false, out)?;
            for p in &out.placements {
                if candidate.profile_for(&p.name).is_none() {
                    candidate.upsert_profile(SavedMonitorProfile {
                        name: p.name.clone(),
                        mode_fingerprint: p.mode_fingerprint,
                        width: p.mode.width,
                        height: p.mode.height,
                        refresh_mhz: p.mode.refresh_mhz,
                        scale_pct: p.scale_pct,
                        custom_x: p.physical_rect.x,
                        custom_y: p.physical_rect.y,
                        enabled: p.enabled,
                        primary: p.primary,
                    });
                }
            }
        }

        if let Some(arr) = &update.arrangement {
            if let LayoutArrangement::Single(target) = arr
                && !valid_outputs.iter().any(|v| v.out.name == *target)
            {
                return Err(TopologyError::UnknownConnector);
            }
            assign_arrangement(&mut candidate.arrangement, arr);
            if let LayoutArrangement::Single(target) = arr {
                for p in &mut candidate.profiles {
                    p.enabled = p.name == *target;
                    p.primary = p.name == *target;
                }
                assign_opt_str(&mut candidate.primary_connector, target);
            } else {
                // Returning from Single to a multi-monitor arrangement re-enables connected heads
                // unless the same update explicitly disables a monitor.
                for v in valid_outputs {
                    if let Some(prof) = candidate.profiles.iter_mut().find(|p| p.name == v.out.name)
                    {
                        prof.enabled = true;
                    }
                }
            }
        }

        let mut requested_primary: Option<&str> = update.primary.as_deref();
        for patch in &update.monitors {
            let Some(v) = valid_outputs.iter().find(|v| v.out.name == patch.name) else {
                return Err(TopologyError::UnknownConnector);
            };
            let conn = v.out;
            if let Some(scale) = patch.scale_pct
                && !(MIN_SCALE_PCT..=MAX_SCALE_PCT).contains(&scale)
            {
                return Err(TopologyError::InvalidScale);
            }
            let fp = v.mode_fingerprint;
            let existing_idx = candidate.profiles.iter().position(|p| p.name == conn.name);
            let (cur_w, cur_h) = match existing_idx {
                Some(idx) => (
                    candidate.profiles[idx].width,
                    candidate.profiles[idx].height,
                ),
                None => (v.preferred_mode.width, v.preferred_mode.height),
            };
            let resolved_mode = match (patch.width, patch.height, patch.refresh_mhz) {
                (Some(w), Some(h), mhz) => {
                    let Some(mode) = conn.find_supported_mode(w, h, mhz) else {
                        return Err(TopologyError::UnsupportedMode);
                    };
                    Some((mode.width, mode.height, mode.refresh_mhz))
                }
                (None, None, Some(mhz)) => {
                    let Some(mode) = conn.find_supported_mode(cur_w, cur_h, Some(mhz)) else {
                        return Err(TopologyError::UnsupportedMode);
                    };
                    Some((cur_w, cur_h, mode.refresh_mhz))
                }
                (Some(_), None, _) | (None, Some(_), _) => {
                    return Err(TopologyError::UnsupportedMode);
                }
                (None, None, None) => None,
            };

            let prof = match existing_idx {
                Some(idx) => &mut candidate.profiles[idx],
                None => {
                    candidate.profiles.push(SavedMonitorProfile {
                        name: conn.name.clone(),
                        mode_fingerprint: fp,
                        width: v.preferred_mode.width,
                        height: v.preferred_mode.height,
                        refresh_mhz: v.preferred_mode.refresh_mhz,
                        scale_pct: DEFAULT_SCALE_PCT,
                        custom_x: 0,
                        custom_y: 0,
                        enabled: true,
                        primary: false,
                    });
                    candidate.profiles.last_mut().expect("pushed profile")
                }
            };
            prof.mode_fingerprint = fp;
            if let Some((w, h, mhz)) = resolved_mode {
                prof.width = w;
                prof.height = h;
                prof.refresh_mhz = mhz;
            }
            if let Some(scale) = patch.scale_pct {
                prof.scale_pct = scale;
            }
            if let Some(x) = patch.x {
                prof.custom_x = x;
            }
            if let Some(y) = patch.y {
                prof.custom_y = y;
            }
            if let Some(enabled) = patch.enabled {
                prof.enabled = enabled;
            }
            if patch.primary == Some(true) {
                requested_primary = Some(conn.name.as_str());
            }
        }

        if let Some(primary_name) = requested_primary {
            if !valid_outputs.iter().any(|v| v.out.name == primary_name) {
                return Err(TopologyError::UnknownConnector);
            }
            if let Some(prof) = candidate.profile_for(primary_name)
                && !prof.enabled
            {
                return Err(TopologyError::AtLeastOneActiveDisplayRequired);
            }
            assign_opt_str(&mut candidate.primary_connector, primary_name);
            for prof in &mut candidate.profiles {
                prof.primary = prof.name == primary_name;
            }
        }

        // Strict check: refuse disabling every connected monitor on explicit update.
        let any_enabled = valid_outputs
            .iter()
            .any(|v| candidate.profile_for(&v.out.name).is_none_or(|p| p.enabled));
        if !any_enabled {
            return Err(TopologyError::AtLeastOneActiveDisplayRequired);
        }

        Self::build_valid_into(valid_outputs, candidate, available_vram_bytes, true, out)?;
        // Persist resolved coordinates back into candidate store in-place without cloning names.
        for p in &out.placements {
            if let Some(existing) = candidate.profiles.iter_mut().find(|s| s.name == p.name) {
                existing.mode_fingerprint = p.mode_fingerprint;
                existing.width = p.mode.width;
                existing.height = p.mode.height;
                existing.refresh_mhz = p.mode.refresh_mhz;
                existing.scale_pct = p.scale_pct;
                existing.custom_x = p.physical_rect.x;
                existing.custom_y = p.physical_rect.y;
                existing.enabled = p.enabled;
                existing.primary = p.primary;
            } else {
                candidate.profiles.push(SavedMonitorProfile {
                    name: p.name.clone(),
                    mode_fingerprint: p.mode_fingerprint,
                    width: p.mode.width,
                    height: p.mode.height,
                    refresh_mhz: p.mode.refresh_mhz,
                    scale_pct: p.scale_pct,
                    custom_x: p.physical_rect.x,
                    custom_y: p.physical_rect.y,
                    enabled: p.enabled,
                    primary: p.primary,
                });
            }
        }
        assign_opt_str(&mut candidate.primary_connector, &out.primary_connector);
        Ok(())
    }

    /// Transactionally validates and applies `update`, mutating `store` only on success.
    pub fn apply_update(
        outputs: &[ConnectedOutput],
        store: &mut DisplayProfileStore,
        update: &TopologyUpdate,
        available_vram_bytes: Option<u64>,
    ) -> Result<Self, TopologyError> {
        let mut topology = Self {
            arrangement: LayoutArrangement::ExtendRight,
            placements: Vec::new(),
            primary_connector: String::new(),
            virtual_physical_width: 0,
            virtual_physical_height: 0,
            virtual_logical_width: 0,
            virtual_logical_height: 0,
            min_scanout_vram_bytes: 0,
        };
        Self::apply_update_into(outputs, store, update, available_vram_bytes, &mut topology)?;
        Ok(topology)
    }

    fn build_valid_into(
        valid_outputs: &[ValidOutput<'_>],
        store: &DisplayProfileStore,
        available_vram_bytes: Option<u64>,
        strict_custom_overlap: bool,
        target: &mut DisplayTopology,
    ) -> Result<(), TopologyError> {
        let effective_arrangement = match &store.arrangement {
            LayoutArrangement::Single(single_name)
                if !valid_outputs.iter().any(|v| v.out.name == *single_name) =>
            {
                &LayoutArrangement::ExtendRight
            }
            other => other,
        };

        target.placements.truncate(valid_outputs.len());
        for (slot_idx, v) in valid_outputs.iter().enumerate() {
            let out = v.out;
            let fp = v.mode_fingerprint;
            let saved = store.profile_for(&out.name);
            let mode = saved
                .and_then(|prof| {
                    if prof.mode_fingerprint == fp {
                        out.find_supported_mode(prof.width, prof.height, Some(prof.refresh_mhz))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    saved.and_then(|prof| {
                        out.find_supported_mode(prof.width, prof.height, Some(prof.refresh_mhz))
                    })
                })
                .unwrap_or(v.preferred_mode);

            let scale_pct = saved
                .map(|p| p.scale_pct)
                .filter(|&s| (MIN_SCALE_PCT..=MAX_SCALE_PCT).contains(&s))
                .unwrap_or(DEFAULT_SCALE_PCT);

            let enabled = match effective_arrangement {
                LayoutArrangement::Single(single_name) => out.name == *single_name,
                _ => saved.is_none_or(|p| p.enabled),
            };

            let (cx, cy) = saved.map_or((0, 0), |p| (p.custom_x, p.custom_y));
            let physical_rect = DisplayRect {
                x: cx,
                y: cy,
                width: mode.width,
                height: mode.height,
            };
            let logical_rect = DisplayRect {
                x: 0,
                y: 0,
                width: scaled_dim(mode.width, scale_pct),
                height: scaled_dim(mode.height, scale_pct),
            };
            if let Some(existing) = target.placements.get_mut(slot_idx) {
                existing.connector_id = out.connector_id;
                existing.name.clear();
                existing.name.push_str(&out.name);
                existing.mode = mode;
                existing.mode_fingerprint = fp;
                existing.scale_pct = scale_pct;
                existing.physical_rect = physical_rect;
                existing.logical_rect = logical_rect;
                existing.primary = false;
                existing.enabled = enabled;
            } else {
                target.placements.push(MonitorPlacement {
                    connector_id: out.connector_id,
                    name: out.name.clone(),
                    mode,
                    mode_fingerprint: fp,
                    scale_pct,
                    physical_rect,
                    logical_rect,
                    primary: false,
                    enabled,
                });
            }
        }
        let placements = &mut target.placements;

        // Hotplug safeguard: if every connected monitor was marked disabled in saved state,
        // promote surviving connected monitors back to enabled so the desktop is never dark.
        if !placements.iter().any(|p| p.enabled) {
            for p in placements.iter_mut() {
                p.enabled = true;
            }
        }

        // Select primary monitor: prefer explicit primary if connected & enabled, else built-in
        // eDP panel if enabled, else first enabled monitor.
        let primary_idx = store
            .primary_connector
            .as_deref()
            .and_then(|want| placements.iter().position(|p| p.enabled && p.name == want))
            .or_else(|| {
                placements.iter().position(|p| {
                    p.enabled && store.profile_for(&p.name).is_some_and(|s| s.primary)
                })
            })
            .or_else(|| {
                placements
                    .iter()
                    .position(|p| p.enabled && p.name.starts_with("eDP-"))
            })
            .or_else(|| placements.iter().position(|p| p.enabled))
            .ok_or(TopologyError::AtLeastOneActiveDisplayRequired)?;
        placements[primary_idx].primary = true;
        target.primary_connector.clear();
        target
            .primary_connector
            .push_str(&placements[primary_idx].name);

        // Order enabled indices with primary first, followed by remaining enabled monitors.
        const STACK_ORDER: usize = 16;
        let mut stack_order = [0usize; STACK_ORDER];
        let mut heap_order: Option<Vec<usize>> = if placements.len() > STACK_ORDER {
            Some(Vec::with_capacity(placements.len()))
        } else {
            None
        };
        let mut stack_len = 0usize;
        if let Some(ref mut vec) = heap_order {
            vec.push(primary_idx);
            for (i, p) in placements.iter().enumerate() {
                if i != primary_idx && p.enabled {
                    vec.push(i);
                }
            }
        } else {
            stack_order[0] = primary_idx;
            stack_len = 1;
            for (i, p) in placements.iter().enumerate() {
                if i != primary_idx && p.enabled {
                    stack_order[stack_len] = i;
                    stack_len += 1;
                }
            }
        }
        let order = match &heap_order {
            Some(vec) => vec.as_slice(),
            None => &stack_order[..stack_len],
        };

        place_monitors(
            placements,
            order,
            effective_arrangement,
            strict_custom_overlap,
        )?;

        let mut min_scanout_vram_bytes = 0u64;
        let mut max_phys_r = 0i64;
        let mut max_phys_b = 0i64;
        let mut max_log_r = 0i64;
        let mut max_log_b = 0i64;
        for p in placements.iter() {
            if !p.enabled {
                continue;
            }
            min_scanout_vram_bytes =
                min_scanout_vram_bytes.saturating_add(p.mode.min_scanout_bytes());
            max_phys_r = max_phys_r.max(p.physical_rect.right());
            max_phys_b = max_phys_b.max(p.physical_rect.bottom());
            max_log_r = max_log_r.max(p.logical_rect.right());
            max_log_b = max_log_b.max(p.logical_rect.bottom());
        }

        if let Some(avail) = available_vram_bytes
            && min_scanout_vram_bytes > avail
        {
            return Err(TopologyError::InsufficientScanoutVram {
                required_bytes: min_scanout_vram_bytes,
                available_bytes: avail,
            });
        }

        assign_arrangement(&mut target.arrangement, effective_arrangement);
        target.virtual_physical_width = max_phys_r.clamp(0, u32::MAX as i64) as u32;
        target.virtual_physical_height = max_phys_b.clamp(0, u32::MAX as i64) as u32;
        target.virtual_logical_width = max_log_r.clamp(0, u32::MAX as i64) as u32;
        target.virtual_logical_height = max_log_b.clamp(0, u32::MAX as i64) as u32;
        target.min_scanout_vram_bytes = min_scanout_vram_bytes;
        Ok(())
    }

    /// Returns the number of currently enabled physical monitors.
    pub fn active_display_count(&self) -> usize {
        self.placements.iter().filter(|p| p.enabled).count()
    }

    /// Looks up a monitor placement by connector name.
    pub fn placement(&self, name: &str) -> Option<&MonitorPlacement> {
        self.placements.iter().find(|p| p.name == name)
    }

    /// Returns the enabled monitor containing logical desktop coordinate `(x, y)`.
    pub fn monitor_at_logical(&self, x: i32, y: i32) -> Option<&MonitorPlacement> {
        self.placements
            .iter()
            .find(|p| p.enabled && p.logical_rect.contains(x, y))
    }

    /// Returns the enabled monitor containing physical framebuffer coordinate `(x, y)`.
    pub fn monitor_at_physical(&self, x: i32, y: i32) -> Option<&MonitorPlacement> {
        self.placements
            .iter()
            .find(|p| p.enabled && p.physical_rect.contains(x, y))
    }

    /// Clamps logical pointer `(x, y)` to the nearest enabled monitor so pointers never stray
    /// into dead zones around heterogeneous monitor edges or off disconnected screens.
    pub fn clamp_logical_pointer(&self, x: i32, y: i32) -> (i32, i32) {
        let (cx, cy, _) = clamp_across_rects(&self.placements, x, y, |p| p.logical_rect);
        (cx, cy)
    }

    /// Clamps physical pointer `(x, y)` to the nearest enabled monitor.
    pub fn clamp_physical_pointer(&self, x: i32, y: i32) -> (i32, i32) {
        let (cx, cy, _) = clamp_across_rects(&self.placements, x, y, |p| p.physical_rect);
        (cx, cy)
    }

    /// Maps logical desktop coordinate `(x, y)` to `(monitor, local_phys_x, local_phys_y)` after
    /// clamping into the nearest active monitor.
    pub fn logical_to_monitor_pixel(
        &self,
        x: i32,
        y: i32,
    ) -> Option<(&MonitorPlacement, u32, u32)> {
        let (cx, cy, idx) = clamp_across_rects(&self.placements, x, y, |p| p.logical_rect);
        let mon = self
            .placements
            .get(idx?)
            .filter(|m| m.enabled && m.logical_rect.contains(cx, cy))
            .or_else(|| self.monitor_at_logical(cx, cy))?;
        let rel_lx = (cx - mon.logical_rect.x).max(0) as u64;
        let rel_ly = (cy - mon.logical_rect.y).max(0) as u64;
        let px = ((rel_lx * mon.scale_pct as u64) / 100)
            .min(mon.mode.width.saturating_sub(1) as u64) as u32;
        let py = ((rel_ly * mon.scale_pct as u64) / 100)
            .min(mon.mode.height.saturating_sub(1) as u64) as u32;
        Some((mon, px, py))
    }
}

#[derive(Clone, Copy)]
struct ValidOutput<'a> {
    out: &'a ConnectedOutput,
    preferred_mode: ConnectorMode,
    mode_fingerprint: u32,
}

fn collect_valid_outputs<'a>(
    outputs: &'a [ConnectedOutput],
    stack: &mut [ValidOutput<'a>; 8],
    heap: &mut Option<Vec<ValidOutput<'a>>>,
) -> Result<usize, TopologyError> {
    let mut len = 0usize;
    for o in outputs {
        if o.name.is_empty() {
            continue;
        }
        let Some(preferred_mode) = select_preferred_mode(&o.modes) else {
            continue;
        };
        let item = ValidOutput {
            out: o,
            preferred_mode,
            mode_fingerprint: o.mode_fingerprint(),
        };
        if let Some(vec) = heap {
            vec.push(item);
        } else if len < 8 {
            stack[len] = item;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(outputs.len());
            vec.extend_from_slice(stack);
            vec.push(item);
            *heap = Some(vec);
            len += 1;
        }
    }
    if len == 0 {
        return Err(TopologyError::NoConnectedDisplays);
    }
    Ok(len)
}

#[derive(Clone, Copy)]
struct ProfileScalars {
    mode_fingerprint: u32,
    width: u32,
    height: u32,
    refresh_mhz: u32,
    scale_pct: u16,
    custom_x: i32,
    custom_y: i32,
    enabled: bool,
    primary: bool,
}

impl ProfileScalars {
    const ZERO: Self = Self {
        mode_fingerprint: 0,
        width: 0,
        height: 0,
        refresh_mhz: 0,
        scale_pct: DEFAULT_SCALE_PCT,
        custom_x: 0,
        custom_y: 0,
        enabled: false,
        primary: false,
    };

    fn from_profile(p: &SavedMonitorProfile) -> Self {
        Self {
            mode_fingerprint: p.mode_fingerprint,
            width: p.width,
            height: p.height,
            refresh_mhz: p.refresh_mhz,
            scale_pct: p.scale_pct,
            custom_x: p.custom_x,
            custom_y: p.custom_y,
            enabled: p.enabled,
            primary: p.primary,
        }
    }

    fn restore(self, p: &mut SavedMonitorProfile) {
        p.mode_fingerprint = self.mode_fingerprint;
        p.width = self.width;
        p.height = self.height;
        p.refresh_mhz = self.refresh_mhz;
        p.scale_pct = self.scale_pct;
        p.custom_x = self.custom_x;
        p.custom_y = self.custom_y;
        p.enabled = self.enabled;
        p.primary = self.primary;
    }
}

#[derive(Clone, Copy)]
struct StackName64 {
    buf: [u8; 64],
    len: u8,
}

impl StackName64 {
    const EMPTY: Self = Self {
        buf: [0; 64],
        len: 0,
    };

    fn from_str(s: &str) -> Self {
        let mut out = Self::EMPTY;
        let bytes = s.as_bytes();
        let n = bytes.len().min(out.buf.len());
        out.buf[..n].copy_from_slice(&bytes[..n]);
        out.len = n as u8;
        out
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }
}

#[derive(Clone, Copy)]
enum ArrangementTag {
    ExtendRight,
    ExtendLeft,
    ExtendAbove,
    ExtendBelow,
    Mirror,
    Single,
    Custom,
}

#[derive(Clone, Copy)]
struct SavedArrangement {
    tag: ArrangementTag,
    single: StackName64,
}

impl SavedArrangement {
    fn from_arrangement(arr: &LayoutArrangement) -> Self {
        match arr {
            LayoutArrangement::ExtendRight => Self {
                tag: ArrangementTag::ExtendRight,
                single: StackName64::EMPTY,
            },
            LayoutArrangement::ExtendLeft => Self {
                tag: ArrangementTag::ExtendLeft,
                single: StackName64::EMPTY,
            },
            LayoutArrangement::ExtendAbove => Self {
                tag: ArrangementTag::ExtendAbove,
                single: StackName64::EMPTY,
            },
            LayoutArrangement::ExtendBelow => Self {
                tag: ArrangementTag::ExtendBelow,
                single: StackName64::EMPTY,
            },
            LayoutArrangement::Mirror => Self {
                tag: ArrangementTag::Mirror,
                single: StackName64::EMPTY,
            },
            LayoutArrangement::Single(name) => Self {
                tag: ArrangementTag::Single,
                single: StackName64::from_str(name),
            },
            LayoutArrangement::Custom => Self {
                tag: ArrangementTag::Custom,
                single: StackName64::EMPTY,
            },
        }
    }

    fn restore(&self, dst: &mut LayoutArrangement) {
        match self.tag {
            ArrangementTag::ExtendRight => *dst = LayoutArrangement::ExtendRight,
            ArrangementTag::ExtendLeft => *dst = LayoutArrangement::ExtendLeft,
            ArrangementTag::ExtendAbove => *dst = LayoutArrangement::ExtendAbove,
            ArrangementTag::ExtendBelow => *dst = LayoutArrangement::ExtendBelow,
            ArrangementTag::Mirror => *dst = LayoutArrangement::Mirror,
            ArrangementTag::Custom => *dst = LayoutArrangement::Custom,
            ArrangementTag::Single => {
                let s = self.single.as_str();
                match dst {
                    LayoutArrangement::Single(existing) => {
                        existing.clear();
                        existing.push_str(s);
                    }
                    _ => *dst = LayoutArrangement::Single(String::from(s)),
                }
            }
        }
    }
}

fn assign_opt_str(dst: &mut Option<String>, src: &str) {
    match dst.as_mut() {
        Some(existing) => {
            existing.clear();
            existing.push_str(src);
        }
        None => *dst = Some(String::from(src)),
    }
}

fn assign_arrangement(dst: &mut LayoutArrangement, src: &LayoutArrangement) {
    match (dst, src) {
        (LayoutArrangement::Single(d), LayoutArrangement::Single(s)) => {
            d.clear();
            d.push_str(s);
        }
        (dst, src) => *dst = src.clone(),
    }
}

fn scaled_dim(pixels: u32, scale_pct: u16) -> u32 {
    let num = (pixels as u64) * 100;
    let den = (scale_pct.max(MIN_SCALE_PCT)) as u64;
    num.div_ceil(den).max(1) as u32
}

fn place_monitors(
    placements: &mut [MonitorPlacement],
    order: &[usize],
    arrangement: &LayoutArrangement,
    strict_custom_overlap: bool,
) -> Result<(), TopologyError> {
    match arrangement {
        LayoutArrangement::Mirror | LayoutArrangement::Single(_) => {
            for &idx in order {
                placements[idx].physical_rect.x = 0;
                placements[idx].physical_rect.y = 0;
                placements[idx].logical_rect.x = 0;
                placements[idx].logical_rect.y = 0;
            }
        }
        LayoutArrangement::ExtendRight => tile_horizontal(placements, order, true),
        LayoutArrangement::ExtendLeft => tile_horizontal(placements, order, false),
        LayoutArrangement::ExtendBelow => tile_vertical(placements, order, true),
        LayoutArrangement::ExtendAbove => tile_vertical(placements, order, false),
        LayoutArrangement::Custom => {
            let mut has_overlap = false;
            for a in 0..order.len() {
                for b in (a + 1)..order.len() {
                    if placements[order[a]]
                        .physical_rect
                        .overlaps(&placements[order[b]].physical_rect)
                    {
                        has_overlap = true;
                        break;
                    }
                }
            }
            if has_overlap {
                if strict_custom_overlap {
                    return Err(TopologyError::OverlappingCustomPlacement);
                }
                // Deterministic hotplug recovery: pack horizontally when saved custom rects overlap.
                tile_horizontal(placements, order, true);
                return Ok(());
            }
            normalize_origin(placements, order);
            // Derive logical positions proportionally from normalized physical offsets while
            // guaranteeing non-overlap in logical space as well.
            for &idx in order {
                let px = placements[idx].physical_rect.x;
                let py = placements[idx].physical_rect.y;
                placements[idx].logical_rect.x = px;
                placements[idx].logical_rect.y = py;
            }
            let logical_overlap = (0..order.len()).any(|a| {
                ((a + 1)..order.len()).any(|b| {
                    placements[order[a]]
                        .logical_rect
                        .overlaps(&placements[order[b]].logical_rect)
                })
            });
            if logical_overlap {
                let mut lx = 0i32;
                for &idx in order {
                    placements[idx].logical_rect.x = lx;
                    placements[idx].logical_rect.y = 0;
                    lx = lx.saturating_add(placements[idx].logical_rect.width as i32);
                }
            }
        }
    }
    Ok(())
}

fn tile_horizontal(placements: &mut [MonitorPlacement], order: &[usize], rightwards: bool) {
    let mut px = 0i32;
    let mut lx = 0i32;
    for (pos, &idx) in order.iter().enumerate() {
        let pw = placements[idx].physical_rect.width as i32;
        let lw = placements[idx].logical_rect.width as i32;
        if pos == 0 {
            placements[idx].physical_rect.x = 0;
            placements[idx].physical_rect.y = 0;
            placements[idx].logical_rect.x = 0;
            placements[idx].logical_rect.y = 0;
            if rightwards {
                px = pw;
                lx = lw;
            }
        } else if rightwards {
            placements[idx].physical_rect.x = px;
            placements[idx].physical_rect.y = 0;
            placements[idx].logical_rect.x = lx;
            placements[idx].logical_rect.y = 0;
            px = px.saturating_add(pw);
            lx = lx.saturating_add(lw);
        } else {
            px = px.saturating_sub(pw);
            lx = lx.saturating_sub(lw);
            placements[idx].physical_rect.x = px;
            placements[idx].physical_rect.y = 0;
            placements[idx].logical_rect.x = lx;
            placements[idx].logical_rect.y = 0;
        }
    }
    normalize_origin(placements, order);
}

fn tile_vertical(placements: &mut [MonitorPlacement], order: &[usize], downwards: bool) {
    let mut py = 0i32;
    let mut ly = 0i32;
    for (pos, &idx) in order.iter().enumerate() {
        let ph = placements[idx].physical_rect.height as i32;
        let lh = placements[idx].logical_rect.height as i32;
        if pos == 0 {
            placements[idx].physical_rect.x = 0;
            placements[idx].physical_rect.y = 0;
            placements[idx].logical_rect.x = 0;
            placements[idx].logical_rect.y = 0;
            if downwards {
                py = ph;
                ly = lh;
            }
        } else if downwards {
            placements[idx].physical_rect.x = 0;
            placements[idx].physical_rect.y = py;
            placements[idx].logical_rect.x = 0;
            placements[idx].logical_rect.y = ly;
            py = py.saturating_add(ph);
            ly = ly.saturating_add(lh);
        } else {
            py = py.saturating_sub(ph);
            ly = ly.saturating_sub(lh);
            placements[idx].physical_rect.x = 0;
            placements[idx].physical_rect.y = py;
            placements[idx].logical_rect.x = 0;
            placements[idx].logical_rect.y = ly;
        }
    }
    normalize_origin(placements, order);
}

fn normalize_origin(placements: &mut [MonitorPlacement], order: &[usize]) {
    if order.is_empty() {
        return;
    }
    let min_px = order
        .iter()
        .map(|&i| placements[i].physical_rect.x)
        .min()
        .unwrap_or(0);
    let min_py = order
        .iter()
        .map(|&i| placements[i].physical_rect.y)
        .min()
        .unwrap_or(0);
    let min_lx = order
        .iter()
        .map(|&i| placements[i].logical_rect.x)
        .min()
        .unwrap_or(0);
    let min_ly = order
        .iter()
        .map(|&i| placements[i].logical_rect.y)
        .min()
        .unwrap_or(0);
    for &idx in order {
        placements[idx].physical_rect.x -= min_px;
        placements[idx].physical_rect.y -= min_py;
        placements[idx].logical_rect.x -= min_lx;
        placements[idx].logical_rect.y -= min_ly;
    }
}

fn clamp_across_rects(
    placements: &[MonitorPlacement],
    x: i32,
    y: i32,
    rect_of: impl Fn(&MonitorPlacement) -> DisplayRect,
) -> (i32, i32, Option<usize>) {
    let mut best: Option<(u128, bool, usize, (i32, i32))> = None;
    for (idx, p) in placements.iter().enumerate() {
        if !p.enabled {
            continue;
        }
        let r = rect_of(p);
        if r.contains(x, y) {
            return (x, y, Some(idx));
        }
        let (cx, cy) = r.clamp_point(x, y);
        let dx = (cx as i64 - x as i64).unsigned_abs() as u128;
        let dy = (cy as i64 - y as i64).unsigned_abs() as u128;
        let dist2 = dx * dx + dy * dy;
        let take = match best {
            None => true,
            Some((best_d, best_pri, _, _)) => {
                dist2 < best_d || (dist2 == best_d && p.primary && !best_pri)
            }
        };
        if take {
            best = Some((dist2, p.primary, idx, (cx, cy)));
        }
    }
    match best {
        Some((_, _, idx, pt)) => (pt.0, pt.1, Some(idx)),
        None => (0, 0, None),
    }
}

fn crc32_str_field(crc: u32, s: &str) -> u32 {
    let bytes = s.as_bytes();
    let len = bytes.len().min(MAX_CONNECTOR_NAME_BYTES) as u16;
    let crc = crc32_ieee_update(crc, &len.to_le_bytes());
    crc32_ieee_update(crc, &bytes[..len as usize])
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(MAX_CONNECTOR_NAME_BYTES) as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..len as usize]);
}

fn read_u8(buf: &[u8], cur: &mut usize) -> Result<u8, TopologyError> {
    let b = *buf.get(*cur).ok_or(TopologyError::CorruptConfig)?;
    *cur += 1;
    Ok(b)
}

fn read_u16(buf: &[u8], cur: &mut usize) -> Result<u16, TopologyError> {
    let end = cur.checked_add(2).ok_or(TopologyError::CorruptConfig)?;
    let sl = buf.get(*cur..end).ok_or(TopologyError::CorruptConfig)?;
    *cur = end;
    Ok(u16::from_le_bytes([sl[0], sl[1]]))
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32, TopologyError> {
    let end = cur.checked_add(4).ok_or(TopologyError::CorruptConfig)?;
    let sl = buf.get(*cur..end).ok_or(TopologyError::CorruptConfig)?;
    *cur = end;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn read_i32(buf: &[u8], cur: &mut usize) -> Result<i32, TopologyError> {
    let end = cur.checked_add(4).ok_or(TopologyError::CorruptConfig)?;
    let sl = buf.get(*cur..end).ok_or(TopologyError::CorruptConfig)?;
    *cur = end;
    Ok(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn read_str_slice<'a>(buf: &'a [u8], cur: &mut usize) -> Result<&'a str, TopologyError> {
    let len = read_u16(buf, cur)? as usize;
    if len > MAX_CONNECTOR_NAME_BYTES {
        return Err(TopologyError::CorruptConfig);
    }
    let end = cur.checked_add(len).ok_or(TopologyError::CorruptConfig)?;
    let sl = buf.get(*cur..end).ok_or(TopologyError::CorruptConfig)?;
    *cur = end;
    core::str::from_utf8(sl).map_err(|_| TopologyError::CorruptConfig)
}
