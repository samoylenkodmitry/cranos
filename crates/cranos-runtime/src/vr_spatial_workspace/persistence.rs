use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

use super::math::{EyeHeightProfile, SpatialPose, SpatialQuat, SpatialVec3};
use super::workspace::{VrSpatialWorkspace, WorkspaceError, valid_workspace_ident};

/// Header magic identifying CRC32-authenticated VR workspace layout files (`CRNVRS01`).
pub const LAYOUT_STORE_MAGIC: &str = "CRNVRS01";
/// Maximum saved panel poses retained in persisted layout stores.
pub const MAX_SAVED_PANELS: usize = 64;

/// Saved pose, scale, and curvature for one `(host_key, panel_key)` across reconnects.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedPanelLayout {
    /// Stable host identifier.
    pub host_key: String,
    /// Stable per-host panel key (`"desktop"` or `"win:<id>"`).
    pub panel_key: String,
    /// Persisted validated 3D pose.
    pub pose: SpatialPose,
}

/// Decoded layout snapshot returned by [`decode_layout`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorkspaceLayoutSnapshot {
    /// Calibrated eye-height profile.
    pub eye_profile: EyeHeightProfile,
    /// Saved panel transforms indexed by `(host_key, panel_key)`.
    pub panels: Vec<SavedPanelLayout>,
}

fn encode_eye_profile(profile: EyeHeightProfile) -> Result<String, WorkspaceError> {
    let meters = profile.meters()?;
    Ok(match profile {
        EyeHeightProfile::Seated => String::from("seated"),
        EyeHeightProfile::Standing => String::from("standing"),
        EyeHeightProfile::Custom(_) => format!("custom:{meters:.4}"),
    })
}

fn decode_eye_profile(raw: &str) -> Result<EyeHeightProfile, WorkspaceError> {
    let profile = match raw.trim() {
        "seated" => EyeHeightProfile::Seated,
        "standing" => EyeHeightProfile::Standing,
        other => {
            let Some(val) = other.strip_prefix("custom:") else {
                return Err(WorkspaceError::InvalidPersistence(
                    "unknown eye_height token",
                ));
            };
            let parsed = val.parse::<f32>().map_err(|_| {
                WorkspaceError::InvalidPersistence("invalid custom eye height float")
            })?;
            EyeHeightProfile::Custom(parsed)
        }
    };
    let _ = profile.meters()?;
    Ok(profile)
}

fn parse_f32(raw: &str) -> Result<f32, WorkspaceError> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| WorkspaceError::InvalidPersistence("malformed layout float"))?;
    if !v.is_finite() {
        return Err(WorkspaceError::InvalidPersistence(
            "non-finite layout float",
        ));
    }
    Ok(v)
}

/// Encodes `eye_profile` and saved panel layouts into a CRC32-verified `CRNVRS01` text document.
pub fn encode_layout(
    eye_profile: EyeHeightProfile,
    panels: &[SavedPanelLayout],
) -> Result<String, WorkspaceError> {
    if panels.len() > MAX_SAVED_PANELS {
        return Err(WorkspaceError::QuotaExceeded(
            "too many saved workspace panels",
        ));
    }
    let eye_str = encode_eye_profile(eye_profile)?;
    let mut body = format!("eye_height={eye_str}\n");

    for (i, entry) in panels.iter().enumerate() {
        if !valid_workspace_ident(&entry.host_key, 64)
            || !valid_workspace_ident(&entry.panel_key, 64)
        {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid saved panel identifier",
            ));
        }
        if panels[..i]
            .iter()
            .any(|p| p.host_key == entry.host_key && p.panel_key == entry.panel_key)
        {
            return Err(WorkspaceError::InvalidPersistence(
                "duplicate saved panel key",
            ));
        }
        let pose = entry.pose.validated()?;
        body.push_str(&format!(
            "panel|{}|{}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}\n",
            entry.host_key,
            entry.panel_key,
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
            pose.scale,
            pose.curvature_rad,
        ));
    }

    let crc = crc32_ieee(body.as_bytes());
    Ok(format!("{LAYOUT_STORE_MAGIC}\ncrc32={crc:08x}\n{body}"))
}

/// Decodes and fails-closed validates a `CRNVRS01` workspace layout document.
pub fn decode_layout(raw: &str) -> Result<WorkspaceLayoutSnapshot, WorkspaceError> {
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(WorkspaceError::InvalidPersistence("empty layout document"));
    };
    if magic != LAYOUT_STORE_MAGIC {
        return Err(WorkspaceError::InvalidPersistence("bad CRNVRS01 magic"));
    }
    let Some(crc_line) = lines.next() else {
        return Err(WorkspaceError::InvalidPersistence("missing layout crc32"));
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(WorkspaceError::InvalidPersistence("malformed crc32 header"));
    };
    let expected_crc = u32::from_str_radix(crc_hex, 16)
        .map_err(|_| WorkspaceError::InvalidPersistence("invalid crc32 hex"))?;

    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .ok_or(WorkspaceError::InvalidPersistence(
            "truncated layout header",
        ))?;
    let actual_crc = crc32_ieee(&raw.as_bytes()[body_start..]);
    if actual_crc != expected_crc {
        return Err(WorkspaceError::InvalidPersistence(
            "corrupted layout CRC32 checksum",
        ));
    }

    let Some(eye_line) = lines.next() else {
        return Err(WorkspaceError::InvalidPersistence(
            "missing eye_height line",
        ));
    };
    let Some(eye_raw) = eye_line.strip_prefix("eye_height=") else {
        return Err(WorkspaceError::InvalidPersistence(
            "malformed eye_height entry",
        ));
    };
    let eye_profile = decode_eye_profile(eye_raw)?;

    let mut panels = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if panels.len() >= MAX_SAVED_PANELS {
            return Err(WorkspaceError::QuotaExceeded("saved panel limit exceeded"));
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 12 || parts[0] != "panel" {
            return Err(WorkspaceError::InvalidPersistence(
                "malformed saved panel record",
            ));
        }
        let host_key = parts[1];
        let panel_key = parts[2];
        if !valid_workspace_ident(host_key, 64) || !valid_workspace_ident(panel_key, 64) {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid saved panel identifier",
            ));
        }
        if panels
            .iter()
            .any(|p: &SavedPanelLayout| p.host_key == host_key && p.panel_key == panel_key)
        {
            return Err(WorkspaceError::InvalidPersistence(
                "duplicate saved panel key",
            ));
        }
        let pose = SpatialPose {
            position: SpatialVec3::new(
                parse_f32(parts[3])?,
                parse_f32(parts[4])?,
                parse_f32(parts[5])?,
            ),
            orientation: SpatialQuat::new(
                parse_f32(parts[6])?,
                parse_f32(parts[7])?,
                parse_f32(parts[8])?,
                parse_f32(parts[9])?,
            ),
            scale: parse_f32(parts[10])?,
            curvature_rad: parse_f32(parts[11])?,
        }
        .validated()?;

        panels.push(SavedPanelLayout {
            host_key: String::from(host_key),
            panel_key: String::from(panel_key),
            pose,
        });
    }

    Ok(WorkspaceLayoutSnapshot {
        eye_profile,
        panels,
    })
}

impl VrSpatialWorkspace {
    /// Exports all current active panel poses and saved reconnect layouts as `CRNVRS01`.
    pub fn export_layout(&self) -> Result<String, WorkspaceError> {
        let mut combined: Vec<SavedPanelLayout> = self.saved_layouts().to_vec();
        for panel in self.panels() {
            if let Some(host) = self.host(panel.host_id) {
                let item = SavedPanelLayout {
                    host_key: host.host_key.clone(),
                    panel_key: panel.panel_key.clone(),
                    pose: panel.pose,
                };
                if let Some(existing) = combined
                    .iter_mut()
                    .find(|e| e.host_key == item.host_key && e.panel_key == item.panel_key)
                {
                    *existing = item;
                } else if combined.len() < MAX_SAVED_PANELS {
                    combined.push(item);
                }
            }
        }
        encode_layout(self.eye_profile(), &combined)
    }

    /// Validates, decodes, and applies a persisted `CRNVRS01` layout snapshot to live panels
    /// and future reconnecting panels.
    pub fn import_layout(&mut self, raw: &str) -> Result<(), WorkspaceError> {
        let snap = decode_layout(raw)?;
        self.apply_imported_layout(snap.eye_profile, snap.panels);
        Ok(())
    }
}
