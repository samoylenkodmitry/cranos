#![forbid(unsafe_code)]

//! Multi-head physical display topology, native highest-refresh mode selection, hotplug recovery,
//! and CRC32-authenticated persistent monitor layout (`CRNDSP01`).
//!
//! Pure, `no_std`-compatible runtime logic consuming live DRM display inventories from
//! [`crate::gpu_protocol::displays`] without any hardware side effects or `unsafe` code.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;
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
        let mut modes: Vec<ConnectorMode> = connector
            .modes
            .iter()
            .map(ConnectorMode::from_protocol)
            .collect();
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
        inventory
            .items
            .iter()
            .filter_map(Self::from_protocol)
            .collect()
    }

    /// Computes a deterministic CRC32 fingerprint of the connector's valid mode table.
    pub fn mode_fingerprint(&self) -> u32 {
        let mut canonical: Vec<(u32, u32, u32, u8)> = self
            .modes
            .iter()
            .filter(|m| m.is_valid())
            .map(|m| (m.width, m.height, m.refresh_mhz, u8::from(m.preferred)))
            .collect();
        canonical.sort_unstable();
        canonical.dedup();
        let mut raw = Vec::with_capacity(self.name.len() + 1 + canonical.len() * 13);
        raw.extend_from_slice(self.name.as_bytes());
        raw.push(0);
        for (w, h, r, p) in canonical {
            raw.extend_from_slice(&w.to_le_bytes());
            raw.extend_from_slice(&h.to_le_bytes());
            raw.extend_from_slice(&r.to_le_bytes());
            raw.push(p);
        }
        crc32_ieee(&raw)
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
                .then(|| Self::Single(trimmed.to_string()))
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

    /// Encodes the store into the deterministic CRC32-authenticated `CRNDSP01` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(self.arrangement.tag());
        match &self.arrangement {
            LayoutArrangement::Single(name) => write_str(&mut out, name),
            _ => write_str(&mut out, ""),
        }
        write_str(&mut out, self.primary_connector.as_deref().unwrap_or(""));
        let count = self.profiles.len().min(MAX_SAVED_PROFILES) as u16;
        out.extend_from_slice(&count.to_le_bytes());
        for p in self.profiles.iter().take(count as usize) {
            write_str(&mut out, &p.name);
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
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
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
        if crc32_ieee(&raw[..body_len]) != expected_crc {
            return Err(TopologyError::CorruptConfig);
        }

        let mut cur = CONFIG_MAGIC.len();
        let body = &raw[..body_len];
        let arr_tag = read_u8(body, &mut cur)?;
        let single_name = read_str(body, &mut cur)?;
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
                LayoutArrangement::Single(single_name)
            }
            6 => LayoutArrangement::Custom,
            _ => return Err(TopologyError::CorruptConfig),
        };
        let primary_raw = read_str(body, &mut cur)?;
        let primary_connector = (!primary_raw.is_empty()).then_some(primary_raw);

        let count = read_u16(body, &mut cur)? as usize;
        if count > MAX_SAVED_PROFILES {
            return Err(TopologyError::CorruptConfig);
        }
        let mut profiles = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_str(body, &mut cur)?;
            if name.is_empty() {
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
                name,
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

    /// Computes the IEEE CRC32 checksum of the serialized store.
    pub fn config_crc32(&self) -> u32 {
        let encoded = self.encode();
        let n = encoded.len();
        u32::from_le_bytes([
            encoded[n - 4],
            encoded[n - 3],
            encoded[n - 2],
            encoded[n - 1],
        ])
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
        Self::build(outputs, store, available_vram_bytes, false)
    }

    /// Transactionally validates and applies `update`, mutating `store` only on success.
    pub fn apply_update(
        outputs: &[ConnectedOutput],
        store: &mut DisplayProfileStore,
        update: &TopologyUpdate,
        available_vram_bytes: Option<u64>,
    ) -> Result<Self, TopologyError> {
        let valid_outputs = filter_valid_outputs(outputs)?;
        let mut candidate = if update.reset_auto {
            DisplayProfileStore::new()
        } else {
            store.clone()
        };

        // Ensure every currently connected monitor has a baseline saved profile before patching.
        let current_topo = Self::reconcile(&valid_outputs, &candidate, None)?;
        for p in &current_topo.placements {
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

        if let Some(arr) = &update.arrangement {
            if let LayoutArrangement::Single(target) = arr
                && !valid_outputs.iter().any(|o| o.name == *target)
            {
                return Err(TopologyError::UnknownConnector);
            }
            candidate.arrangement = arr.clone();
            if let LayoutArrangement::Single(target) = arr {
                for p in &mut candidate.profiles {
                    p.enabled = p.name == *target;
                    p.primary = p.name == *target;
                }
                candidate.primary_connector = Some(target.clone());
            } else {
                // Returning from Single to a multi-monitor arrangement re-enables connected heads
                // unless the same update explicitly disables a monitor.
                for out in &valid_outputs {
                    if let Some(prof) = candidate.profiles.iter_mut().find(|p| p.name == out.name) {
                        prof.enabled = true;
                    }
                }
            }
        }

        let mut requested_primary = update.primary.clone();
        for patch in &update.monitors {
            let Some(out) = valid_outputs.iter().find(|o| o.name == patch.name) else {
                return Err(TopologyError::UnknownConnector);
            };
            if let Some(scale) = patch.scale_pct
                && !(MIN_SCALE_PCT..=MAX_SCALE_PCT).contains(&scale)
            {
                return Err(TopologyError::InvalidScale);
            }
            let fp = out.mode_fingerprint();
            let mut prof = candidate
                .profile_for(&out.name)
                .cloned()
                .unwrap_or_else(|| {
                    let def = select_preferred_mode(&out.modes).expect("validated output has mode");
                    SavedMonitorProfile {
                        name: out.name.clone(),
                        mode_fingerprint: fp,
                        width: def.width,
                        height: def.height,
                        refresh_mhz: def.refresh_mhz,
                        scale_pct: DEFAULT_SCALE_PCT,
                        custom_x: 0,
                        custom_y: 0,
                        enabled: true,
                        primary: false,
                    }
                });
            prof.mode_fingerprint = fp;

            match (patch.width, patch.height, patch.refresh_mhz) {
                (Some(w), Some(h), mhz) => {
                    let Some(mode) = out.find_supported_mode(w, h, mhz) else {
                        return Err(TopologyError::UnsupportedMode);
                    };
                    prof.width = mode.width;
                    prof.height = mode.height;
                    prof.refresh_mhz = mode.refresh_mhz;
                }
                (None, None, Some(mhz)) => {
                    let Some(mode) = out.find_supported_mode(prof.width, prof.height, Some(mhz))
                    else {
                        return Err(TopologyError::UnsupportedMode);
                    };
                    prof.refresh_mhz = mode.refresh_mhz;
                }
                (Some(_), None, _) | (None, Some(_), _) => {
                    return Err(TopologyError::UnsupportedMode);
                }
                (None, None, None) => {}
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
                requested_primary = Some(out.name.clone());
            }
            candidate.upsert_profile(prof);
        }

        if let Some(primary_name) = requested_primary {
            if !valid_outputs.iter().any(|o| o.name == primary_name) {
                return Err(TopologyError::UnknownConnector);
            }
            if let Some(prof) = candidate.profile_for(&primary_name)
                && !prof.enabled
            {
                return Err(TopologyError::AtLeastOneActiveDisplayRequired);
            }
            candidate.primary_connector = Some(primary_name.clone());
            for prof in &mut candidate.profiles {
                prof.primary = prof.name == primary_name;
            }
        }

        // Strict check: refuse disabling every connected monitor on explicit update.
        let any_enabled = valid_outputs
            .iter()
            .any(|out| candidate.profile_for(&out.name).is_none_or(|p| p.enabled));
        if !any_enabled {
            return Err(TopologyError::AtLeastOneActiveDisplayRequired);
        }

        let topology = Self::build(&valid_outputs, &candidate, available_vram_bytes, true)?;
        // Persist resolved coordinates back into candidate store so hotplug reconnect restores them.
        for p in &topology.placements {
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
        candidate.primary_connector = Some(topology.primary_connector.clone());
        *store = candidate;
        Ok(topology)
    }

    fn build(
        outputs: &[ConnectedOutput],
        store: &DisplayProfileStore,
        available_vram_bytes: Option<u64>,
        strict_custom_overlap: bool,
    ) -> Result<Self, TopologyError> {
        let valid_outputs = filter_valid_outputs(outputs)?;
        let mut effective_arrangement = store.arrangement.clone();

        if let LayoutArrangement::Single(ref single_name) = effective_arrangement
            && !valid_outputs.iter().any(|o| o.name == *single_name)
        {
            effective_arrangement = LayoutArrangement::ExtendRight;
        }

        let mut placements: Vec<MonitorPlacement> = Vec::with_capacity(valid_outputs.len());
        for out in &valid_outputs {
            let fp = out.mode_fingerprint();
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
                .or_else(|| select_preferred_mode(&out.modes))
                .ok_or(TopologyError::UnsupportedMode)?;

            let scale_pct = saved
                .map(|p| p.scale_pct)
                .filter(|&s| (MIN_SCALE_PCT..=MAX_SCALE_PCT).contains(&s))
                .unwrap_or(DEFAULT_SCALE_PCT);

            let enabled = match &effective_arrangement {
                LayoutArrangement::Single(single_name) => out.name == *single_name,
                _ => saved.is_none_or(|p| p.enabled),
            };

            let (cx, cy) = saved.map_or((0, 0), |p| (p.custom_x, p.custom_y));
            placements.push(MonitorPlacement {
                connector_id: out.connector_id,
                name: out.name.clone(),
                mode,
                mode_fingerprint: fp,
                scale_pct,
                physical_rect: DisplayRect {
                    x: cx,
                    y: cy,
                    width: mode.width,
                    height: mode.height,
                },
                logical_rect: DisplayRect {
                    x: 0,
                    y: 0,
                    width: scaled_dim(mode.width, scale_pct),
                    height: scaled_dim(mode.height, scale_pct),
                },
                primary: false,
                enabled,
            });
        }

        // Hotplug safeguard: if every connected monitor was marked disabled in saved state,
        // promote surviving connected monitors back to enabled so the desktop is never dark.
        if !placements.iter().any(|p| p.enabled) {
            for p in &mut placements {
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
        let primary_connector = placements[primary_idx].name.clone();

        // Order enabled indices with primary first, followed by remaining enabled monitors.
        let mut order: Vec<usize> = Vec::with_capacity(placements.len());
        order.push(primary_idx);
        for (i, p) in placements.iter().enumerate() {
            if i != primary_idx && p.enabled {
                order.push(i);
            }
        }

        place_monitors(
            &mut placements,
            &order,
            &effective_arrangement,
            strict_custom_overlap,
        )?;

        let mut min_scanout_vram_bytes = 0u64;
        let mut max_phys_r = 0i64;
        let mut max_phys_b = 0i64;
        let mut max_log_r = 0i64;
        let mut max_log_b = 0i64;
        for p in &placements {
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

        Ok(Self {
            arrangement: effective_arrangement,
            placements,
            primary_connector,
            virtual_physical_width: max_phys_r.clamp(0, u32::MAX as i64) as u32,
            virtual_physical_height: max_phys_b.clamp(0, u32::MAX as i64) as u32,
            virtual_logical_width: max_log_r.clamp(0, u32::MAX as i64) as u32,
            virtual_logical_height: max_log_b.clamp(0, u32::MAX as i64) as u32,
            min_scanout_vram_bytes,
        })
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
        clamp_across_rects(&self.placements, x, y, |p| p.logical_rect)
    }

    /// Clamps physical pointer `(x, y)` to the nearest enabled monitor.
    pub fn clamp_physical_pointer(&self, x: i32, y: i32) -> (i32, i32) {
        clamp_across_rects(&self.placements, x, y, |p| p.physical_rect)
    }

    /// Maps logical desktop coordinate `(x, y)` to `(monitor, local_phys_x, local_phys_y)` after
    /// clamping into the nearest active monitor.
    pub fn logical_to_monitor_pixel(
        &self,
        x: i32,
        y: i32,
    ) -> Option<(&MonitorPlacement, u32, u32)> {
        let (cx, cy) = self.clamp_logical_pointer(x, y);
        let mon = self.monitor_at_logical(cx, cy)?;
        let rel_lx = (cx - mon.logical_rect.x).max(0) as u64;
        let rel_ly = (cy - mon.logical_rect.y).max(0) as u64;
        let px = ((rel_lx * mon.scale_pct as u64) / 100)
            .min(mon.mode.width.saturating_sub(1) as u64) as u32;
        let py = ((rel_ly * mon.scale_pct as u64) / 100)
            .min(mon.mode.height.saturating_sub(1) as u64) as u32;
        Some((mon, px, py))
    }
}

fn filter_valid_outputs(
    outputs: &[ConnectedOutput],
) -> Result<Vec<ConnectedOutput>, TopologyError> {
    let valid: Vec<ConnectedOutput> = outputs
        .iter()
        .filter(|o| !o.name.is_empty() && select_preferred_mode(&o.modes).is_some())
        .cloned()
        .collect();
    if valid.is_empty() {
        return Err(TopologyError::NoConnectedDisplays);
    }
    Ok(valid)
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
) -> (i32, i32) {
    let mut best: Option<(u128, bool, (i32, i32))> = None;
    for p in placements {
        if !p.enabled {
            continue;
        }
        let r = rect_of(p);
        if r.contains(x, y) {
            return (x, y);
        }
        let (cx, cy) = r.clamp_point(x, y);
        let dx = (cx as i64 - x as i64).unsigned_abs() as u128;
        let dy = (cy as i64 - y as i64).unsigned_abs() as u128;
        let dist2 = dx * dx + dy * dy;
        let take = match best {
            None => true,
            Some((best_d, best_pri, _)) => {
                dist2 < best_d || (dist2 == best_d && p.primary && !best_pri)
            }
        };
        if take {
            best = Some((dist2, p.primary, (cx, cy)));
        }
    }
    best.map_or((0, 0), |(_, _, pt)| pt)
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

fn read_str(buf: &[u8], cur: &mut usize) -> Result<String, TopologyError> {
    let len = read_u16(buf, cur)? as usize;
    if len > MAX_CONNECTOR_NAME_BYTES {
        return Err(TopologyError::CorruptConfig);
    }
    let end = cur.checked_add(len).ok_or(TopologyError::CorruptConfig)?;
    let sl = buf.get(*cur..end).ok_or(TopologyError::CorruptConfig)?;
    *cur = end;
    core::str::from_utf8(sl)
        .map(String::from)
        .map_err(|_| TopologyError::CorruptConfig)
}
