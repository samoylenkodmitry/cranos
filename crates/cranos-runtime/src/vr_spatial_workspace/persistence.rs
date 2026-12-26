use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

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

impl WorkspaceLayoutSnapshot {
    /// Creates an empty snapshot suitable for reuse via [`Self::decode_into`].
    pub const fn empty() -> Self {
        Self {
            eye_profile: EyeHeightProfile::Standing,
            panels: Vec::new(),
        }
    }

    /// Encodes `self` into reusable `out` in CRC32-verified `CRNVRS01` format with zero steady-state
    /// heap allocations.
    pub fn encode_into(&self, out: &mut String) -> Result<(), WorkspaceError> {
        encode_layout_into_inner(
            self.eye_profile,
            self.panels
                .iter()
                .map(|p| (p.host_key.as_str(), p.panel_key.as_str(), p.pose)),
            self.panels.len(),
            out,
        )
    }

    /// Decodes a CRC32-verified `CRNVRS01` layout document into `self`, reusing `panels` and string
    /// capacities with zero steady-state allocations.
    pub fn decode_into(raw: &str, out: &mut Self) -> Result<(), WorkspaceError> {
        let res = Self::decode_into_inner(raw, out);
        if res.is_err() {
            out.panels.clear();
        }
        res
    }

    fn decode_into_inner(raw: &str, out: &mut Self) -> Result<(), WorkspaceError> {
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

        let mut count = 0usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if count >= MAX_SAVED_PANELS {
                return Err(WorkspaceError::QuotaExceeded("saved panel limit exceeded"));
            }
            let mut it = line.split('|');
            if it.next() != Some("panel") {
                return Err(WorkspaceError::InvalidPersistence(
                    "malformed saved panel record",
                ));
            }
            let (
                Some(host_key),
                Some(panel_key),
                Some(px),
                Some(py),
                Some(pz),
                Some(qx),
                Some(qy),
                Some(qz),
                Some(qw),
                Some(scale),
                Some(curv),
                None,
            ) = (
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
            )
            else {
                return Err(WorkspaceError::InvalidPersistence(
                    "malformed saved panel record",
                ));
            };
            if !valid_workspace_ident(host_key, 64) || !valid_workspace_ident(panel_key, 64) {
                return Err(WorkspaceError::InvalidIdentifier(
                    "invalid saved panel identifier",
                ));
            }
            if out.panels[..count]
                .iter()
                .any(|p| p.host_key == host_key && p.panel_key == panel_key)
            {
                return Err(WorkspaceError::InvalidPersistence(
                    "duplicate saved panel key",
                ));
            }
            let pose = SpatialPose {
                position: SpatialVec3::new(parse_f32(px)?, parse_f32(py)?, parse_f32(pz)?),
                orientation: SpatialQuat::new(
                    parse_f32(qx)?,
                    parse_f32(qy)?,
                    parse_f32(qz)?,
                    parse_f32(qw)?,
                ),
                scale: parse_f32(scale)?,
                curvature_rad: parse_f32(curv)?,
            }
            .validated()?;

            if let Some(slot) = out.panels.get_mut(count) {
                slot.host_key.clear();
                slot.host_key.push_str(host_key);
                slot.panel_key.clear();
                slot.panel_key.push_str(panel_key);
                slot.pose = pose;
            } else {
                out.panels.push(SavedPanelLayout {
                    host_key: String::from(host_key),
                    panel_key: String::from(panel_key),
                    pose,
                });
            }
            count += 1;
        }
        out.panels.truncate(count);
        out.eye_profile = eye_profile;
        Ok(())
    }
}

fn write_eye_profile(profile: EyeHeightProfile, out: &mut String) -> Result<(), WorkspaceError> {
    let meters = profile.meters()?;
    match profile {
        EyeHeightProfile::Seated => out.push_str("seated"),
        EyeHeightProfile::Standing => out.push_str("standing"),
        EyeHeightProfile::Custom(_) => {
            let _ = write!(out, "custom:{meters:.4}");
        }
    }
    Ok(())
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

fn encode_layout_into_inner<'a>(
    eye_profile: EyeHeightProfile,
    panels: impl Iterator<Item = (&'a str, &'a str, SpatialPose)> + Clone,
    panel_len: usize,
    out: &mut String,
) -> Result<(), WorkspaceError> {
    if panel_len > MAX_SAVED_PANELS {
        return Err(WorkspaceError::QuotaExceeded(
            "too many saved workspace panels",
        ));
    }
    let _ = eye_profile.meters()?;
    let mut keys_seen = [("", ""); MAX_SAVED_PANELS];
    let mut seen_len = 0usize;
    for (host_key, panel_key, pose) in panels.clone() {
        if !valid_workspace_ident(host_key, 64) || !valid_workspace_ident(panel_key, 64) {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid saved panel identifier",
            ));
        }
        if keys_seen[..seen_len]
            .iter()
            .any(|&(h, p)| h == host_key && p == panel_key)
        {
            return Err(WorkspaceError::InvalidPersistence(
                "duplicate saved panel key",
            ));
        }
        let _ = pose.validated()?;
        if seen_len < MAX_SAVED_PANELS {
            keys_seen[seen_len] = (host_key, panel_key);
            seen_len += 1;
        }
    }

    out.clear();
    let want = 48 + panel_len.saturating_mul(112);
    if out.capacity() < want {
        out.reserve(want);
    }
    out.push_str(LAYOUT_STORE_MAGIC);
    out.push_str("\ncrc32=");
    let crc_off = out.len();
    out.push_str("00000000\neye_height=");
    let body_start = crc_off + 9;
    write_eye_profile(eye_profile, out)?;
    out.push('\n');

    for (host_key, panel_key, raw_pose) in panels {
        let pose = raw_pose.validated()?;
        let _ = writeln!(
            out,
            "panel|{host_key}|{panel_key}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}",
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
            pose.scale,
            pose.curvature_rad,
        );
    }

    let crc = crc32_ieee(&out.as_bytes()[body_start..]);
    let mut raw_bytes = core::mem::take(out).into_bytes();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..8 {
        let shift = (7 - i) * 4;
        raw_bytes[crc_off + i] = HEX[((crc >> shift) & 0x0F) as usize];
    }
    *out = String::from_utf8(raw_bytes).expect("ASCII header CRC patch preserves UTF-8");
    Ok(())
}

/// Encodes `eye_profile` and saved panel layouts into a CRC32-verified `CRNVRS01` text document.
pub fn encode_layout(
    eye_profile: EyeHeightProfile,
    panels: &[SavedPanelLayout],
) -> Result<String, WorkspaceError> {
    let mut out = String::with_capacity(48 + panels.len().saturating_mul(112));
    encode_layout_into_inner(
        eye_profile,
        panels
            .iter()
            .map(|p| (p.host_key.as_str(), p.panel_key.as_str(), p.pose)),
        panels.len(),
        &mut out,
    )?;
    Ok(out)
}

/// Decodes and fails-closed validates a `CRNVRS01` workspace layout document.
pub fn decode_layout(raw: &str) -> Result<WorkspaceLayoutSnapshot, WorkspaceError> {
    let mut out = WorkspaceLayoutSnapshot::empty();
    WorkspaceLayoutSnapshot::decode_into(raw, &mut out)?;
    Ok(out)
}

impl VrSpatialWorkspace {
    /// Exports all current active panel poses and saved reconnect layouts directly into `out` in
    /// `CRNVRS01` format without intermediate `String` clones.
    pub fn export_layout_into(&self, out: &mut String) -> Result<(), WorkspaceError> {
        const EMPTY_POSE: SpatialPose = SpatialPose {
            position: SpatialVec3::ZERO,
            orientation: SpatialQuat::IDENTITY,
            scale: 1.0,
            curvature_rad: 0.0,
        };
        let mut combined = [("", "", EMPTY_POSE); MAX_SAVED_PANELS];
        let mut len = 0usize;
        for saved in self.saved_layouts() {
            if len < MAX_SAVED_PANELS {
                combined[len] = (
                    saved.host_key.as_str(),
                    saved.panel_key.as_str(),
                    saved.pose,
                );
                len += 1;
            }
        }
        for panel in self.panels() {
            if let Some(host) = self.host(panel.host_id) {
                let hk = host.host_key.as_str();
                let pk = panel.panel_key.as_str();
                if let Some(existing) = combined[..len].iter_mut().find(|e| e.0 == hk && e.1 == pk)
                {
                    existing.2 = panel.pose;
                } else if len < MAX_SAVED_PANELS {
                    combined[len] = (hk, pk, panel.pose);
                    len += 1;
                }
            }
        }
        encode_layout_into_inner(
            self.eye_profile(),
            combined[..len].iter().copied(),
            len,
            out,
        )
    }

    /// Exports all current active panel poses and saved reconnect layouts as `CRNVRS01`.
    pub fn export_layout(&self) -> Result<String, WorkspaceError> {
        let mut out = String::with_capacity(256);
        self.export_layout_into(&mut out)?;
        Ok(out)
    }

    /// Validates, decodes, and applies a persisted `CRNVRS01` layout snapshot to live panels
    /// and future reconnecting panels.
    pub fn import_layout(&mut self, raw: &str) -> Result<(), WorkspaceError> {
        let snap = decode_layout(raw)?;
        self.apply_imported_layout(snap.eye_profile, snap.panels);
        Ok(())
    }
}
