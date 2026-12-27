#![forbid(unsafe_code)]
//! Read-only inventory of the GPU service's render card at startup.
//! Layout matches scripts/gpu_service/display_inventory.h. Counts include
//! connectors and modes beyond the fixed prefixes in the message.
use super::read_u32;
use alloc::{string::String, vec::Vec};
use core::fmt::Write;

pub const QUERY: &[u8; 4] = b"DSP1";
const MAX_OUTPUTS: usize = 8;
const MAX_MODES: usize = 16;
const MODE_BYTES: usize = 16;
const OUTPUT_BYTES: usize = 24 + (1 + MAX_MODES) * MODE_BYTES;
const REPORT_BYTES: usize = 8 + MAX_OUTPUTS * OUTPUT_BYTES;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayInventory {
    pub total: u32,
    pub items: Vec<Connector>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connector {
    pub id: u32,
    pub kind: u32,
    pub index: u32,
    pub connected: Option<bool>,
    pub crtc: u32,
    pub current: Option<Mode>,
    pub mode_count: u32,
    pub modes: Vec<Mode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mode {
    pub width: u32,
    pub height: u32,
    pub millihz: u32,
    pub flags: u32,
}

const CONNECTOR_TYPES: [&str; 21] = [
    "Unknown",
    "VGA",
    "DVI-I",
    "DVI-D",
    "DVI-A",
    "Composite",
    "SVIDEO",
    "LVDS",
    "Component",
    "DIN",
    "DP",
    "HDMI-A",
    "HDMI-B",
    "TV",
    "eDP",
    "Virtual",
    "DSI",
    "DPI",
    "Writeback",
    "SPI",
    "USB",
];

impl Connector {
    /// Returns the fixed DRM connector type name (no EDID text).
    pub fn kind_name(&self) -> &'static str {
        CONNECTOR_TYPES.get(self.kind as usize).copied().unwrap_or("Unknown")
    }

    /// Writes the DRM connector identifier (`eDP-1`, `HDMI-A-1`, `DP-1`, etc.) into `out` without
    /// extra allocations when `out` is reused.
    pub fn write_name_into(&self, out: &mut String) {
        out.clear();
        let kind = self.kind_name();
        out.reserve(kind.len() + 4);
        out.push_str(kind);
        out.push('-');
        let _ = write!(out, "{}", self.index);
    }

    /// Formats the DRM connector identifier (`eDP-1`, `HDMI-A-1`, `DP-1`, etc.).
    pub fn name(&self) -> String {
        let mut out = String::new();
        self.write_name_into(&mut out);
        out
    }

    /// Returns the preferred mode advertised by this connector, if present.
    pub fn preferred_mode(&self) -> Option<&Mode> {
        self.modes.iter().find(|m| m.is_preferred())
    }
}

/// Parses a DRM connector name such as `"HDMI-A-1"` or `"eDP-1"` into `(connector_type, index)`.
pub fn parse_connector_name(name: &str) -> Option<(u32, u32)> {
    let (kind_str, idx_str) = name.rsplit_once('-')?;
    let idx: u32 = idx_str.parse().ok()?;
    if idx == 0 || idx > 64 {
        return None;
    }
    let kind = CONNECTOR_TYPES
        .iter()
        .position(|&t| t == kind_str && t != "Unknown")? as u32;
    Some((kind, idx))
}

impl Mode {
    /// Returns `true` when DRM marks this mode as the connector's preferred timing.
    pub const fn is_preferred(&self) -> bool {
        (self.flags & 1) != 0
    }

    /// Returns the refresh rate rounded to the nearest integer Hz.
    pub const fn hz_rounded(&self) -> u32 {
        (self.millihz + 500) / 1000
    }
    fn decode(raw: &[u8]) -> Result<Self, String> {
        let mode = Self {
            width: read_u32(raw, 0),
            height: read_u32(raw, 4),
            millihz: read_u32(raw, 8),
            flags: read_u32(raw, 12),
        };
        if !(1..=65535).contains(&mode.width)
            || !(1..=65535).contains(&mode.height)
            || mode.flags & !3 != 0
        {
            return Err("invalid display mode".into());
        }
        Ok(mode)
    }

    fn append(&self, out: &mut String) {
        write!(
            out,
            "[{},{},{},{}]",
            self.width, self.height, self.millihz, self.flags
        )
        .unwrap();
    }
}

impl DisplayInventory {
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        if raw.len() != REPORT_BYTES || !raw.starts_with(QUERY) {
            return Err("invalid display inventory header".into());
        }
        let total = read_u32(raw, 4);
        if total > i32::MAX as u32 {
            return Err("invalid connector count".into());
        }
        let mut items = Vec::<Connector>::with_capacity((total as usize).min(MAX_OUTPUTS));
        // Fixed record boundaries cap iteration and allocation even for a
        // large untrusted total. Never use reported counts as capacities.
        for record in raw[8..]
            .as_chunks::<OUTPUT_BYTES>()
            .0
            .iter()
            .take(total as usize)
        {
            let id = read_u32(record, 0);
            if id == 0 || items.iter().any(|c| c.id == id) {
                return Err("invalid connector ID".into());
            }
            let connected = match read_u32(record, 12) {
                1 => Some(true),
                2 => Some(false),
                3 => None,
                _ => return Err("invalid connector state".into()),
            };
            let crtc = read_u32(record, 16);
            let mode_count = read_u32(record, 20);
            if mode_count > i32::MAX as u32 {
                return Err("invalid mode count".into());
            }
            let raw_mode = &record[24..40];
            let current = if raw_mode == [0; MODE_BYTES] {
                None
            } else if crtc == 0 {
                return Err("mode without display controller".into());
            } else {
                Some(Mode::decode(raw_mode)?)
            };
            let mut modes = Vec::with_capacity((mode_count as usize).min(MAX_MODES));
            for mode in record[40..]
                .as_chunks::<MODE_BYTES>()
                .0
                .iter()
                .take(mode_count as usize)
            {
                modes.push(Mode::decode(mode)?);
            }
            items.push(Connector {
                id,
                kind: read_u32(record, 4),
                index: read_u32(record, 8),
                connected,
                crtc,
                current,
                mode_count,
                modes,
            });
        }
        Ok(Self { total, items })
    }

    /// Appends display inventory JSON to `out` without clearing existing bytes.
    pub fn append_json_into(&self, out: &mut String) {
        out.reserve(64 + self.items.len() * 160);
        write!(out, r#"{{"total":{},"items":["#, self.total).unwrap();
        for (i, c) in self.items.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            let kind = c.kind_name();
            let state = match c.connected {
                Some(true) => "true",
                Some(false) => "false",
                None => "null",
            };
            write!(out, r#"{{"id":{},"type":{},"name":"{kind}-{}","connected":{state},"crtc":{},"current":"#,
                c.id, c.kind, c.index, c.crtc).unwrap();
            if let Some(mode) = &c.current {
                mode.append(out);
            } else {
                out.push_str("null");
            }
            write!(out, r#","mode_count":{},"modes":["#, c.mode_count).unwrap();
            for (j, mode) in c.modes.iter().enumerate() {
                if j != 0 {
                    out.push(',');
                }
                mode.append(out);
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }

    /// Writes display inventory JSON into `out` (clearing `out` and reusing capacity; no EDID text crosses bridge).
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Emit only numbers and fixed strings. No EDID text crosses the bridge.
    pub fn json(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }
}
