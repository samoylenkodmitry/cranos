#![forbid(unsafe_code)]
//! Persistent physical disk-identity to canonical volume-name registry (`#415` point 132).
//!
//! Binds canonical CranOS volume names (`vol0`, `ntfs0`, `exfat0`, ...) to the physical
//! disk identity (NVMe PCI/NSID/serial or SATA PCI/port/serial) and on-disk partition/volume
//! identity so probe order and late-answering disks never shift existing volume names.

use alloc::string::String;
use alloc::vec::Vec;

use crate::storage_service::FsKind;

/// Canonical path on the boot EFI System Partition storing persisted volume identity bindings.
pub const VOLUMES_MAP_PATH: &str = "/EFI/cranos/VOLUMES.MAP";
/// Maximum volume identity bindings retained in [`VolumeIdentityMap`].
pub const MAX_VOLUME_BINDINGS: usize = 128;

const FORMAT_HEADER: &str = "CRANOS-VOLUMES-V1";
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Physical identity of a storage disk exposed by NVMe, SATA AHCI, or synthetic slots.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiskIdentity {
    /// PCIe NVMe namespace identified by PCI BDF, namespace ID, and controller serial string.
    Nvme {
        pci: (u8, u8, u8),
        nsid: u32,
        serial: String,
    },
    /// SATA AHCI port identified by controller PCI BDF, port index, and ATA serial string.
    Sata {
        pci: (u8, u8, u8),
        port: u8,
        serial: String,
    },
    /// Fallback slot identity when hardware controller metadata is unavailable.
    Slot(usize),
}

impl DiskIdentity {
    /// Returns the trimmed non-empty hardware serial string when available.
    pub fn non_empty_serial(&self) -> Option<&str> {
        let raw = match self {
            Self::Nvme { serial, .. } | Self::Sata { serial, .. } => serial.trim(),
            Self::Slot(_) => "",
        };
        (!raw.is_empty()).then_some(raw)
    }

    fn same_hardware_serial(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Nvme {
                    nsid: a_ns,
                    serial: a_sn,
                    ..
                },
                Self::Nvme {
                    nsid: b_ns,
                    serial: b_sn,
                    ..
                },
            ) => a_ns == b_ns && !a_sn.trim().is_empty() && a_sn.trim() == b_sn.trim(),
            (Self::Sata { serial: a_sn, .. }, Self::Sata { serial: b_sn, .. }) => {
                !a_sn.trim().is_empty() && a_sn.trim() == b_sn.trim()
            }
            _ => false,
        }
    }

    fn same_bus_and_serial_kind(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::Nvme { .. }, Self::Nvme { .. }) | (Self::Sata { .. }, Self::Sata { .. })
        )
    }
}

/// Returns `true` when `identities[index]` carries a non-empty hardware serial string that does
/// not collide with any other disk of the same bus kind in `identities`.
pub fn disk_serial_is_unique(identities: &[DiskIdentity], index: usize) -> bool {
    let Some(target) = identities.get(index) else {
        return false;
    };
    let Some(serial) = target.non_empty_serial() else {
        return false;
    };
    identities.iter().enumerate().all(|(i, other)| {
        i == index
            || !target.same_bus_and_serial_kind(other)
            || other.non_empty_serial() != Some(serial)
    })
}

/// Stable physical + on-disk identity of one discovered volume partition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeIdentity {
    pub disk: DiskIdentity,
    pub part_num: usize,
    pub byte_start: u64,
    pub fs_kind: FsKind,
    pub volume_id: Vec<u8>,
}

/// Persistent mapping from one canonical CranOS volume name (`vol0`, `ntfs0`, ...) to its
/// physical [`VolumeIdentity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeIdentityBinding {
    pub vol_name: String,
    pub identity: VolumeIdentity,
    added_rev: u64,
}

impl VolumeIdentityBinding {
    /// Returns `true` when this binding has been loaded from or confirmed written to the ESP map.
    pub fn is_persisted(&self, persisted_rev: u64) -> bool {
        self.added_rev <= persisted_rev
    }
}

/// Deterministic, `#![no_std]`-compatible registry pinning canonical volume names to physical disk
/// and filesystem identities across probe orders and reboots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VolumeIdentityMap {
    bindings: Vec<VolumeIdentityBinding>,
    revision: u64,
    persisted_rev: u64,
}

impl VolumeIdentityMap {
    pub const fn new() -> Self {
        Self {
            bindings: Vec::new(),
            revision: 0,
            persisted_rev: 0,
        }
    }

    /// All currently tracked volume-identity bindings.
    pub fn bindings(&self) -> &[VolumeIdentityBinding] {
        &self.bindings
    }

    /// Current monotonic mutation revision.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Highest revision confirmed saved to (or loaded from) persistent storage.
    pub const fn persisted_revision(&self) -> u64 {
        self.persisted_rev
    }

    /// Returns `true` when there are bindings newer than [`Self::persisted_revision`].
    pub const fn is_dirty(&self) -> bool {
        self.revision > self.persisted_rev
    }

    /// Returns `true` when any binding reserves `vol_name`.
    pub fn reserves(&self, vol_name: &str) -> bool {
        self.bindings.iter().any(|b| b.vol_name == vol_name)
    }

    /// Returns `true` when `vol_name` has a binding confirmed persisted to non-volatile storage.
    pub fn is_persisted(&self, vol_name: &str) -> bool {
        self.bindings
            .iter()
            .any(|b| b.vol_name == vol_name && b.is_persisted(self.persisted_rev))
    }

    /// Returns `true` when `identity` already matches a persisted binding in this map.
    pub fn has_persisted_match(&self, identity: &VolumeIdentity, serial_is_unique: bool) -> bool {
        let Some(pos) = self.find_exact_binding(identity, serial_is_unique, &|_| false) else {
            return false;
        };
        self.bindings[pos].is_persisted(self.persisted_rev)
    }

    /// Records that all mutations up to `flushed_rev` were durably written to persistent storage.
    pub fn mark_persisted_through(&mut self, flushed_rev: u64) {
        let clamped = flushed_rev.min(self.revision);
        if clamped > self.persisted_rev {
            self.persisted_rev = clamped;
        }
    }

    /// Marks every current binding persisted.
    pub fn mark_all_persisted(&mut self) {
        self.persisted_rev = self.revision;
    }

    /// Resolves `identity` to its pinned canonical volume name, or allocates and binds the first
    /// unused unreserved name for `identity.fs_kind`.
    pub fn resolve_or_assign(
        &mut self,
        identity: &VolumeIdentity,
        serial_is_unique: bool,
        is_name_in_use: impl Fn(&str) -> bool,
    ) -> String {
        if let Some(pos) = self.find_exact_binding(identity, serial_is_unique, &is_name_in_use) {
            let changed = self.bindings[pos].identity != *identity;
            if changed {
                self.revision = self.revision.saturating_add(1);
                self.bindings[pos].identity = identity.clone();
                self.bindings[pos].added_rev = self.revision;
            }
            return self.bindings[pos].vol_name.clone();
        }
        if let Some(pos) = self.find_reformat_binding(identity, serial_is_unique, &is_name_in_use) {
            self.revision = self.revision.saturating_add(1);
            self.bindings[pos].identity = identity.clone();
            self.bindings[pos].added_rev = self.revision;
            return self.bindings[pos].vol_name.clone();
        }
        // Evict stale bindings at the exact same physical partition with a different FS kind.
        self.bindings.retain(|b| {
            !(b.identity.disk == identity.disk
                && b.identity.part_num == identity.part_num
                && b.identity.byte_start == identity.byte_start
                && b.identity.fs_kind != identity.fs_kind
                && !is_name_in_use(&b.vol_name))
        });
        let vol_name = self.first_free_name(identity.fs_kind, &is_name_in_use);
        if self.bindings.len() >= MAX_VOLUME_BINDINGS
            && let Some(old) = self
                .bindings
                .iter()
                .position(|b| !is_name_in_use(&b.vol_name))
        {
            self.bindings.remove(old);
        }
        self.revision = self.revision.saturating_add(1);
        let rev = self.revision;
        self.bindings.push(VolumeIdentityBinding {
            vol_name: vol_name.clone(),
            identity: identity.clone(),
            added_rev: rev,
        });
        vol_name
    }

    fn find_exact_binding(
        &self,
        identity: &VolumeIdentity,
        serial_is_unique: bool,
        is_name_in_use: &impl Fn(&str) -> bool,
    ) -> Option<usize> {
        let has_uuid = !identity.volume_id.is_empty();
        // 1. Prefer exact disk match (same bus, PCI/unit, serial).
        if let Some(pos) = self.bindings.iter().position(|b| {
            b.identity.fs_kind == identity.fs_kind
                && !is_name_in_use(&b.vol_name)
                && b.identity.disk == identity.disk
                && if has_uuid {
                    b.identity.volume_id == identity.volume_id
                } else {
                    b.identity.part_num == identity.part_num
                        && b.identity.byte_start == identity.byte_start
                }
        }) {
            return Some(pos);
        }
        // 2. Follow a drive with a unique hardware serial across PCI/SATA slot renumbering.
        if serial_is_unique {
            return self.bindings.iter().position(|b| {
                b.identity.fs_kind == identity.fs_kind
                    && !is_name_in_use(&b.vol_name)
                    && b.identity.disk.same_hardware_serial(&identity.disk)
                    && if has_uuid {
                        b.identity.volume_id == identity.volume_id
                    } else {
                        b.identity.part_num == identity.part_num
                            && b.identity.byte_start == identity.byte_start
                    }
            });
        }
        None
    }

    fn find_reformat_binding(
        &self,
        identity: &VolumeIdentity,
        serial_is_unique: bool,
        is_name_in_use: &impl Fn(&str) -> bool,
    ) -> Option<usize> {
        if let Some(pos) = self.bindings.iter().position(|b| {
            b.identity.fs_kind == identity.fs_kind
                && !is_name_in_use(&b.vol_name)
                && b.identity.disk == identity.disk
                && b.identity.part_num == identity.part_num
                && b.identity.byte_start == identity.byte_start
        }) {
            return Some(pos);
        }
        if serial_is_unique {
            return self.bindings.iter().position(|b| {
                b.identity.fs_kind == identity.fs_kind
                    && !is_name_in_use(&b.vol_name)
                    && b.identity.disk.same_hardware_serial(&identity.disk)
                    && b.identity.part_num == identity.part_num
                    && b.identity.byte_start == identity.byte_start
            });
        }
        None
    }

    fn first_free_name(&self, kind: FsKind, is_name_in_use: &impl Fn(&str) -> bool) -> String {
        let prefix = kind.vol_prefix();
        let mut stack = [0u8; 32];
        let p_len = prefix.len().min(stack.len());
        stack[..p_len].copy_from_slice(&prefix.as_bytes()[..p_len]);
        let mut num_buf = [0u8; 20];
        for number in 0.. {
            let digits = format_decimal_usize(number, &mut num_buf);
            let total = p_len + digits.len();
            if total <= stack.len() {
                stack[p_len..total].copy_from_slice(digits.as_bytes());
                if let Ok(candidate) = core::str::from_utf8(&stack[..total])
                    && !is_name_in_use(candidate)
                    && !self.reserves(candidate)
                {
                    return String::from(candidate);
                }
            }
        }
        unreachable!()
    }

    /// Encodes all bindings into the deterministic `CRANOS-VOLUMES-V1` text format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = String::with_capacity(32 + self.bindings.len() * 96);
        out.push_str(FORMAT_HEADER);
        out.push('\n');
        for b in &self.bindings {
            out.push_str(&b.vol_name);
            out.push(' ');
            out.push_str(b.identity.fs_kind.label());
            out.push(' ');
            match &b.identity.disk {
                DiskIdentity::Nvme { pci, nsid, serial } => {
                    out.push_str("nvme ");
                    push_pci(&mut out, *pci);
                    out.push(' ');
                    push_u64_dec(&mut out, u64::from(*nsid));
                    out.push(' ');
                    push_hex_or_dash(&mut out, serial.trim().as_bytes());
                }
                DiskIdentity::Sata { pci, port, serial } => {
                    out.push_str("sata ");
                    push_pci(&mut out, *pci);
                    out.push(' ');
                    push_u64_dec(&mut out, u64::from(*port));
                    out.push(' ');
                    push_hex_or_dash(&mut out, serial.trim().as_bytes());
                }
                DiskIdentity::Slot(slot) => {
                    out.push_str("slot 00:00.0 ");
                    push_u64_dec(&mut out, *slot as u64);
                    out.push_str(" -");
                }
            }
            out.push(' ');
            push_u64_dec(&mut out, b.identity.part_num as u64);
            out.push(' ');
            push_u64_dec(&mut out, b.identity.byte_start);
            out.push(' ');
            push_hex_or_dash(&mut out, &b.identity.volume_id);
            out.push('\n');
        }
        out.into_bytes()
    }

    /// Decodes a `CRANOS-VOLUMES-V1` file, ignoring malformed lines fail-closed.
    /// All decoded bindings start marked persisted at revision `0`.
    pub fn decode(bytes: &[u8]) -> Self {
        let Ok(text) = core::str::from_utf8(bytes) else {
            return Self::new();
        };
        let mut lines = text.lines();
        let Some(header) = lines.next() else {
            return Self::new();
        };
        if header.trim() != FORMAT_HEADER {
            return Self::new();
        }
        let mut map = Self::new();
        for raw in lines {
            if map.bindings.len() >= MAX_VOLUME_BINDINGS {
                break;
            }
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some(binding) = parse_binding_line(line) else {
                continue;
            };
            if map.reserves(&binding.vol_name) {
                continue;
            }
            map.bindings.push(binding);
        }
        map
    }
}

fn parse_binding_line(line: &str) -> Option<VolumeIdentityBinding> {
    let mut parts = line.split_ascii_whitespace();
    let vol_name = parts.next()?;
    let fs_str = parts.next()?;
    let bus_str = parts.next()?;
    let pci_str = parts.next()?;
    let unit_str = parts.next()?;
    let serial_hex = parts.next()?;
    let part_str = parts.next()?;
    let start_str = parts.next()?;
    let vol_id_hex = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let fs_kind = parse_fs_label(fs_str)?;
    if !valid_vol_name_for_kind(vol_name, fs_kind) {
        return None;
    }
    let pci = parse_pci(pci_str)?;
    let serial_bytes = decode_hex_or_dash(serial_hex, 64)?;
    let serial = String::from(core::str::from_utf8(&serial_bytes).ok()?.trim());
    let disk = match bus_str {
        "nvme" => DiskIdentity::Nvme {
            pci,
            nsid: unit_str.parse::<u32>().ok()?,
            serial,
        },
        "sata" => DiskIdentity::Sata {
            pci,
            port: unit_str.parse::<u8>().ok()?,
            serial,
        },
        "slot" => DiskIdentity::Slot(unit_str.parse::<usize>().ok()?),
        _ => return None,
    };
    let part_num = part_str.parse::<usize>().ok()?;
    let byte_start = start_str.parse::<u64>().ok()?;
    let volume_id = decode_hex_or_dash(vol_id_hex, 32)?;
    Some(VolumeIdentityBinding {
        vol_name: String::from(vol_name),
        identity: VolumeIdentity {
            disk,
            part_num,
            byte_start,
            fs_kind,
            volume_id,
        },
        added_rev: 0,
    })
}

fn parse_fs_label(label: &str) -> Option<FsKind> {
    match label {
        "ext4" => Some(FsKind::Ext4),
        "ntfs3" => Some(FsKind::Ntfs),
        "btrfs" => Some(FsKind::Btrfs),
        "xfs" => Some(FsKind::Xfs),
        "exfat" => Some(FsKind::Exfat),
        "vfat" => Some(FsKind::Vfat),
        "f2fs" => Some(FsKind::F2fs),
        "iso9660" => Some(FsKind::Iso9660),
        _ => None,
    }
}

fn valid_vol_name_for_kind(vol_name: &str, fs_kind: FsKind) -> bool {
    let Some(digits) = vol_name.strip_prefix(fs_kind.vol_prefix()) else {
        return false;
    };
    !digits.is_empty() && digits.len() <= 3 && digits.bytes().all(|b| b.is_ascii_digit())
}

fn push_pci(out: &mut String, (bus, dev, func): (u8, u8, u8)) {
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    out.push(HEX_LOWER[(func & 0x0F) as usize] as char);
}

fn parse_pci(s: &str) -> Option<(u8, u8, u8)> {
    let b = s.as_bytes();
    if b.len() != 7 || b[2] != b':' || b[5] != b'.' {
        return None;
    }
    let bus = (hex_val(b[0])? << 4) | hex_val(b[1])?;
    let dev = (hex_val(b[3])? << 4) | hex_val(b[4])?;
    let func = hex_val(b[6])?;
    if func > 7 {
        return None;
    }
    Some((bus, dev, func))
}

fn push_hex_u8(out: &mut String, v: u8) {
    out.push(HEX_LOWER[(v >> 4) as usize] as char);
    out.push(HEX_LOWER[(v & 0x0F) as usize] as char);
}

fn push_hex_or_dash(out: &mut String, bytes: &[u8]) {
    if bytes.is_empty() {
        out.push('-');
        return;
    }
    for &b in bytes {
        push_hex_u8(out, b);
    }
}

fn decode_hex_or_dash(s: &str, max_bytes: usize) -> Option<Vec<u8>> {
    if s == "-" {
        return Some(Vec::new());
    }
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) || b.len() / 2 > max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.as_chunks::<2>().0 {
        let hi = hex_val(pair[0])?;
        let lo = hex_val(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

#[inline]
const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn push_u64_dec(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn format_decimal_usize(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[idx..]).unwrap_or("0")
}
