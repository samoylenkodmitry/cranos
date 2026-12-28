#![forbid(unsafe_code)]

//! Zero-allocation bare-metal storage bridge, VFS-RO capability broker, and VM snapshot host
//! hot-path primitives:
//! - borrowed `HostVfsTarget` and host-path `(vol, tail)` decomposition with strict jail parity,
//! - stack-formatted volume probe names (`btrfs0..f2fs7`) eliminating temporary `String` churn,
//! - single-pass `HC_STORAGE_SVC_HELLO` feature/volume parser and `VFS2` binary reply/readdir decoders,
//! - zero-alloc snapshot cache-name matching, O(log N) chunk frame lookup, and extent translation,
//! - streaming RFC 8259 JSON writers for `/vm/snapshots`, `/storage/*`, and `storage-service` telemetry.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::block_volume::PhysicalExtent;
use crate::vfs_bridge::{
    HEADER_BYTES, HostVfsTarget, MAX_VFS_PATH_BYTES, STATUS_EACCES, STATUS_EINVAL, STATUS_ENOENT,
    ScopedTargetMeta, VFS2_MAGIC, resolve_scoped_access_into,
};
use crate::vm_snapshot::SnapshotStoreIndex;
use crate::vr_host_hotpath::write_json_str;
use crate::wifi::storage::is_restricted_secret_path;

const GUEST_BASE_FEATURE: &str = "guest-base-v1";
const FOLDER_OWNER_FEATURE: &str = "folder-owner-v1";
const HOME_MARK_FEATURE: &str = "home-mark-v1";
const HOME_SUM_FEATURE: &str = "home-sum-v1";
const REPLACE_FEATURE: &str = "replace-v1";
const VOLUME_SYNC_FEATURE: &str = "volume-sync-v1";
const OPEN_VOLUME_FEATURE: &str = "open-volume-v1";
const FILE_CLAIM_FEATURE: &str = "file-claim-v1";
const GIVE_CACHE_FEATURE: &str = "give-cache-v1";
const LIMIT_CACHE_FEATURE: &str = "limit-cache-v1";

/// Decomposes a physical-partition [`HostVfsTarget`] into borrowed `(vol_name, tail_without_leading_slash)`
/// with zero heap allocations, matching [`HostVfsTarget::service_path`].
pub fn target_vol_and_tail(host: &HostVfsTarget) -> Option<(&str, &str)> {
    match host {
        HostVfsTarget::Ext4 { path, .. } => {
            let (vol, rest) = path.split_once(':')?;
            if vol.is_empty() {
                return None;
            }
            let tail = if rest.is_empty() || rest == "/" {
                ""
            } else if let Some(s) = rest.strip_prefix('/') {
                s
            } else {
                rest
            };
            Some((vol, tail))
        }
        HostVfsTarget::Ntfs { path, .. }
        | HostVfsTarget::Btrfs { path, .. }
        | HostVfsTarget::Xfs { path, .. }
        | HostVfsTarget::Vfat { path, .. }
        | HostVfsTarget::F2fs { path, .. }
        | HostVfsTarget::Exfat { path, .. }
        | HostVfsTarget::Iso { path, .. }
        | HostVfsTarget::Usb { path, .. } => {
            let trimmed = path.trim_start_matches('/');
            let (vol, rest) = trimmed.split_once('/').unwrap_or((trimmed, ""));
            if vol.is_empty() {
                return None;
            }
            Some((vol, rest))
        }
        HostVfsTarget::VirtualRoot
        | HostVfsTarget::Esp { .. }
        | HostVfsTarget::Data { .. }
        | HostVfsTarget::Ram { .. } => None,
    }
}

/// Returns `true` when `outer_tail` (without leading `/`) contains `inner_tail`, matching
/// `GuestPath::holds` and `vfs_bridge::has_one_writer` with zero heap allocations.
pub fn service_tail_holds(outer_tail: &str, inner_tail: &str) -> bool {
    let outer = outer_tail.trim_end_matches('/');
    if outer.is_empty() {
        return true;
    }
    inner_tail
        .strip_prefix(outer)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Formats `<prefix><idx>` (e.g. `btrfs0`, `f2fs7`) into a caller stack buffer without heap
/// allocation.
pub fn format_vol_name_stack<'a>(
    prefix: &str,
    idx: usize,
    buf: &'a mut [u8; 24],
) -> Option<&'a str> {
    let pb = prefix.as_bytes();
    if pb.len() >= buf.len() {
        return None;
    }
    buf[..pb.len()].copy_from_slice(pb);
    let mut digits = [0u8; 20];
    let mut n = idx;
    let mut dlen = 0usize;
    loop {
        digits[dlen] = b'0' + (n % 10) as u8;
        dlen += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let total = pb.len().checked_add(dlen)?;
    if total > buf.len() {
        return None;
    }
    for i in 0..dlen {
        buf[pb.len() + i] = digits[dlen - 1 - i];
    }
    core::str::from_utf8(&buf[..total]).ok()
}

/// Normalizes a CranOS host path (`/vol0/bar`, `vol0:/bar`, `/ntfs/ntfs2/baz`, `/btrfs0`) for a
/// physical `storage-service` volume directly into `out` as `/{vol}` or `/{vol}/{rel}`, returning
/// `vol.len()` with zero heap allocations once `out` has capacity.
///
/// Rejects traversal (`..`), NUL/control bytes, restricted secret paths, non-service targets
/// (`/esp0`, `/data`, `/ram`), and oversized paths fail-closed.
pub fn normalize_service_host_path_into(host_path: &str, out: &mut String) -> Result<usize, i16> {
    out.clear();
    if host_path.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(STATUS_EINVAL);
    }
    let trimmed = host_path.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_VFS_PATH_BYTES {
        return Err(STATUS_EINVAL);
    }

    let mut stack_norm = [0u8; MAX_VFS_PATH_BYTES + 2];
    let candidate: &str = if let Some(rest) = trimmed.strip_prefix("/ntfs/")
        && rest.starts_with("ntfs")
    {
        &trimmed[5..]
    } else if trimmed.starts_with('/') {
        trimmed
    } else if let Some((vol, rel)) = trimmed.split_once(':') {
        if vol.is_empty() || vol.contains('/') {
            return Err(STATUS_EINVAL);
        }
        let rel = rel.trim_start_matches('/');
        let need = 1 + vol.len() + if rel.is_empty() { 0 } else { 1 + rel.len() };
        if need > stack_norm.len() {
            return Err(STATUS_EINVAL);
        }
        stack_norm[0] = b'/';
        stack_norm[1..1 + vol.len()].copy_from_slice(vol.as_bytes());
        if !rel.is_empty() {
            stack_norm[1 + vol.len()] = b'/';
            stack_norm[2 + vol.len()..need].copy_from_slice(rel.as_bytes());
        }
        core::str::from_utf8(&stack_norm[..need]).map_err(|_| STATUS_EINVAL)?
    } else {
        return Err(STATUS_EINVAL);
    };

    let meta = resolve_scoped_access_into(candidate, true, false, &[], &[], None, out)?;
    let ScopedTargetMeta::HostService { vol_len, .. } = meta.target else {
        return Err(STATUS_ENOENT);
    };
    let vol_len = vol_len as usize;
    if out.len() == 2 + vol_len && out.ends_with('/') {
        out.pop();
    }
    if 1 + vol_len > out.len() {
        return Err(STATUS_EINVAL);
    }
    Ok(vol_len)
}

/// Decomposes a normalized service path produced by [`normalize_service_host_path_into`] into
/// borrowed `(vol, tail_without_leading_slash)`.
pub fn split_normalized_service_path(buf: &str, vol_len: usize) -> Option<(&str, &str)> {
    let vol_end = 1usize.checked_add(vol_len)?;
    if !buf.starts_with('/') || vol_end > buf.len() {
        return None;
    }
    let vol = &buf[1..vol_end];
    let rest = &buf[vol_end..];
    let tail = rest.strip_prefix('/').unwrap_or(rest);
    Some((vol, tail))
}

/// Fast zero-allocation parser extracting borrowed `(vol, tail)` from clean canonical host mount
/// paths (`/vol0/dir`, `vol0:/dir`, `/ntfs2/steamwin`, `/ntfs/ntfs2/steamwin`). Returns `None`
/// for non-service paths, malformed/traversal paths, or paths needing normalization.
pub fn parse_canonical_service_vol_tail(host_path: &str) -> Option<(&str, &str)> {
    if host_path.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return None;
    }
    let trimmed = host_path.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_VFS_PATH_BYTES {
        return None;
    }
    let (vol, tail) = if let Some(rest) = trimmed.strip_prefix("/ntfs/")
        && rest.starts_with("ntfs")
    {
        rest.split_once('/').unwrap_or((rest, ""))
    } else if let Some(rest) = trimmed.strip_prefix('/') {
        rest.split_once('/').unwrap_or((rest, ""))
    } else if let Some((v, rest)) = trimmed.split_once(':') {
        (v, rest.trim_start_matches('/'))
    } else {
        return None;
    };
    if !is_service_volume_name(vol) {
        return None;
    }
    let clean_tail = tail.trim_end_matches('/');
    if !clean_tail.is_empty() {
        for seg in clean_tail.split('/') {
            if seg.is_empty() || seg == "." || seg == ".." || is_restricted_secret_path(seg) {
                return None;
            }
        }
        if is_restricted_secret_path(clean_tail) {
            return None;
        }
    }
    Some((vol, clean_tail))
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_service_volume_name(vol: &str) -> bool {
    for prefix in [
        "vol",
        "ntfs",
        "btrfs",
        "xfs",
        "vfat",
        "f2fs",
        "exfat",
        "iso",
        crate::sticks::PREFIX,
    ] {
        if let Some(num) = vol.strip_prefix(prefix)
            && is_ascii_digits(num)
        {
            return true;
        }
    }
    false
}

/// Capabilities advertised by `storage-service` in a single `HC_STORAGE_SVC_HELLO` payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageHelloFeatures {
    /// Service confines guest path traversal to the granted subtree (`guest-base-v1`).
    pub guests_stay_in_folder: bool,
    /// Service sets new file ownership from parent folder (`folder-owner-v1`).
    pub new_entries_take_owner: bool,
    /// Service supports `home-mark-v1`.
    pub marks_homes: bool,
    /// Service supports `home-sum-v1`.
    pub sums_homes: bool,
    /// Service supports atomic `OP_REPLACE` (`replace-v1`).
    pub can_replace: bool,
    /// Service supports per-volume `OP_SYNC_VOLUME` (`volume-sync-v1`).
    pub syncs_volumes: bool,
    /// Service supports late-volume `OP_OPEN_VOLUME` (`open-volume-v1`).
    pub opens_volumes: bool,
    /// Service protects claimed host files (`file-claim-v1`).
    pub protects_files: bool,
    /// Service gives its file cache back at `OP_GIVE_CACHE` (`give-cache-v1`).
    pub gives_cache: bool,
    /// Service keeps its file cache below a limit (`limit-cache-v1`).
    pub limits_cache: bool,
}

/// Parses an `HC_STORAGE_SVC_HELLO` UTF-8 report in one single forward pass with zero heap
/// allocations, invoking `on_vol(vol, rw)` for each `vol:rw|ro` record.
pub fn parse_storage_hello(
    report: &[u8],
    mut on_vol: impl FnMut(&str, bool),
) -> Option<StorageHelloFeatures> {
    let text = core::str::from_utf8(report).ok()?;
    let mut feats = StorageHelloFeatures::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((vol, mode)) = line.split_once(':') {
            on_vol(vol, mode == "rw");
            continue;
        }
        match line {
            GUEST_BASE_FEATURE => feats.guests_stay_in_folder = true,
            FOLDER_OWNER_FEATURE => feats.new_entries_take_owner = true,
            HOME_MARK_FEATURE => feats.marks_homes = true,
            HOME_SUM_FEATURE => feats.sums_homes = true,
            REPLACE_FEATURE => feats.can_replace = true,
            VOLUME_SYNC_FEATURE => feats.syncs_volumes = true,
            OPEN_VOLUME_FEATURE => feats.opens_volumes = true,
            FILE_CLAIM_FEATURE => feats.protects_files = true,
            GIVE_CACHE_FEATURE => feats.gives_cache = true,
            LIMIT_CACHE_FEATURE => feats.limits_cache = true,
            _ => {}
        }
    }
    Some(feats)
}

/// Borrowed directory entry decoded from a `VFS2` packed `OP_READDIR` reply page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaddirWireEntry<'a> {
    /// Entry filename slice borrowing directly from the wire buffer.
    pub name: &'a str,
    /// `true` when the entry is a directory.
    pub is_dir: bool,
    /// Entry byte size reported by `storage-service`.
    pub size: u64,
}

/// Zero-allocation streaming iterator over packed `VFS2` `OP_READDIR` entries.
#[derive(Clone, Debug)]
pub struct ReaddirWireIter<'a> {
    payload: &'a [u8],
    off: usize,
}

/// Creates a zero-allocation iterator over a packed `VFS2` `OP_READDIR` reply page.
pub const fn iter_readdir_page(payload: &[u8]) -> ReaddirWireIter<'_> {
    ReaddirWireIter { payload, off: 0 }
}

impl<'a> Iterator for ReaddirWireIter<'a> {
    type Item = ReaddirWireEntry<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(header) = self.payload.get(self.off..self.off.checked_add(12)?) {
            let is_dir = header[0] != 0;
            let nlen = u16::from_le_bytes([header[2], header[3]]) as usize;
            let size = u64::from_le_bytes([
                header[4], header[5], header[6], header[7], header[8], header[9], header[10],
                header[11],
            ]);
            let name_start = self.off + 12;
            let name_end = name_start.checked_add(nlen)?;
            let name_bytes = self.payload.get(name_start..name_end)?;
            self.off = name_end;
            if let Ok(name) = core::str::from_utf8(name_bytes) {
                return Some(ReaddirWireEntry { name, is_dir, size });
            }
        }
        None
    }
}

/// Decoded 32-byte `VFS2` reply header from `HC_STORAGE_SVC_SEND`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedVfs2ReplyHeader {
    /// Reply opcode.
    pub op: u16,
    /// POSIX-style status code (`0` = OK, negative on error).
    pub status: i16,
    /// Primary 64-bit return argument (file size, bytes read/written, etc.).
    pub arg0: u64,
    /// Secondary 32-bit return argument (flags, next cursor, etc.).
    pub arg1: u32,
    /// First auxiliary 32-bit word (mode, rw bit, etc.).
    pub aux0: u32,
    /// Second auxiliary 32-bit word (mtime, timestamp, etc.).
    pub aux1: u32,
}

/// Decodes and validates a 32-byte `VFS2` reply header, rejecting bad magic fail-closed.
pub fn decode_vfs2_reply_header(hdr: &[u8; HEADER_BYTES]) -> Option<DecodedVfs2ReplyHeader> {
    if hdr[..4] != VFS2_MAGIC.to_le_bytes() {
        return None;
    }
    Some(DecodedVfs2ReplyHeader {
        op: u16::from_le_bytes([hdr[4], hdr[5]]),
        status: i16::from_le_bytes([hdr[6], hdr[7]]),
        arg0: u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]),
        arg1: u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]),
        aux0: u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]),
        aux1: u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]),
    })
}

/// Checks whether a live snapshot cache name `snap_name` matches `vm_snapshot::cache_name(slot)`
/// with zero heap allocations.
#[inline]
pub fn matches_cache_name(snap_name: &str, slot: &str) -> bool {
    if slot.starts_with("base:") {
        snap_name == slot
    } else {
        snap_name.strip_prefix("app:") == Some(slot)
    }
}

/// Looks up the host physical address for `chunk_idx` in `chunk_frames` using O(log N) binary
/// search when sorted, falling back cleanly if an unsorted slice is supplied.
pub fn find_chunk_frame_hpa(chunk_frames: &[(usize, u64)], chunk_idx: usize) -> Option<u64> {
    if let Ok(pos) = chunk_frames.binary_search_by_key(&chunk_idx, |&(idx, _)| idx) {
        return Some(chunk_frames[pos].1);
    }
    chunk_frames
        .iter()
        .find(|&&(idx, _)| idx == chunk_idx)
        .map(|&(_, hpa)| hpa)
}

/// Translates a logical byte span `[offset, offset + len)` across sorted non-overlapping
/// [`PhysicalExtent`] records into `out`, returning `false` on bounds overflow, sparse gaps, or
/// out-of-range offsets. Performs zero allocations once `out` has capacity.
pub fn translate_extent_slices_into(
    extents: &[PhysicalExtent],
    capacity: u64,
    offset: u64,
    len: usize,
    out: &mut Vec<(u64, usize)>,
) -> bool {
    out.clear();
    let Some(end) = offset.checked_add(len as u64) else {
        return false;
    };
    if end > capacity {
        return false;
    }
    let mut cur = offset;
    let mut rem = len;
    let mut idx = extents.partition_point(|e| e.log_start.saturating_add(e.len) <= cur);
    while rem > 0 {
        let Some(ext) = extents.get(idx) else {
            out.clear();
            return false;
        };
        let Some(ext_end) = ext.log_start.checked_add(ext.len) else {
            out.clear();
            return false;
        };
        if cur < ext.log_start || cur >= ext_end {
            out.clear();
            return false;
        }
        let in_ext = cur - ext.log_start;
        let avail = ext.len - in_ext;
        let take = (rem as u64).min(avail) as usize;
        let Some(phys) = ext.phys_start.checked_add(in_ext) else {
            out.clear();
            return false;
        };
        if phys.checked_add(take as u64).is_none() {
            out.clear();
            return false;
        }
        out.push((phys, take));
        let Some(next_cur) = cur.checked_add(take as u64) else {
            out.clear();
            return false;
        };
        cur = next_cur;
        rem -= take;
        if in_ext + (take as u64) == ext.len {
            idx += 1;
        }
    }
    true
}

/// Borrowed partition view serialized by [`write_storage_status_json`].
#[derive(Clone, Copy, Debug)]
pub struct StoragePartitionView<'a> {
    /// Volume identifier (e.g. `"vol0"`, `"ntfs2"`).
    pub vol: &'a str,
    /// Filesystem label (e.g. `"ext4"`, `"ntfs"`).
    pub fs: &'a str,
    /// Physical disk index.
    pub disk: usize,
    /// Partition index on disk.
    pub part: usize,
    /// Partition capacity in MiB.
    pub mib: u64,
    /// `true` for EFI System Partitions.
    pub esp: bool,
    /// Ownership state string (`"storage_service"`, `"host_ro"`, etc.).
    pub owner: &'a str,
    /// `true` when mounted read-write.
    pub rw: bool,
}

/// Borrowed read-only lock status attached to `/storage/service` telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct StorageClosedView<'a> {
    /// User-facing reason why writes are closed across disks, or `None` when writes are open.
    pub reason: Option<&'a str>,
    /// `true` when explicit user confirmation can unlock healthy disks despite an unreadable disk.
    pub can_allow_writes: bool,
    /// Disk indices explicitly acknowledged as unreadable/faulted (kept read-only themselves).
    pub acknowledged_faulted_disks: &'a [usize],
}

/// Streams `storage_bridge::status_json()` directly into `out` with zero intermediate `String`
/// allocations.
#[expect(clippy::too_many_arguments)]
pub fn write_storage_status_json(
    out: &mut String,
    state: &str,
    generation: u64,
    request: &str,
    guest_folders: bool,
    file_requests_json: &str,
    saving_programs: &[String],
    partitions: &[StoragePartitionView<'_>],
) {
    write_storage_status_json_inner(
        out,
        state,
        generation,
        request,
        guest_folders,
        file_requests_json,
        saving_programs,
        partitions,
        None,
    );
}

/// Streams `storage_bridge::status_json()` with additional read-only lock and acknowledged-disk
/// status fields (`closed`, `can_allow_writes`, `acknowledged_faulted_disks`).
#[expect(clippy::too_many_arguments)]
pub fn write_storage_status_json_with_closed(
    out: &mut String,
    state: &str,
    generation: u64,
    request: &str,
    guest_folders: bool,
    file_requests_json: &str,
    saving_programs: &[String],
    partitions: &[StoragePartitionView<'_>],
    closed: StorageClosedView<'_>,
) {
    write_storage_status_json_inner(
        out,
        state,
        generation,
        request,
        guest_folders,
        file_requests_json,
        saving_programs,
        partitions,
        Some(closed),
    );
}

#[expect(clippy::too_many_arguments)]
fn write_storage_status_json_inner(
    out: &mut String,
    state: &str,
    generation: u64,
    request: &str,
    guest_folders: bool,
    file_requests_json: &str,
    saving_programs: &[String],
    partitions: &[StoragePartitionView<'_>],
    closed: Option<StorageClosedView<'_>>,
) {
    out.clear();
    out.push_str("{\"state\":");
    write_json_str(out, state);
    let _ = write!(out, ",\"generation\":{generation},\"request\":");
    write_json_str(out, request);
    let _ = write!(
        out,
        ",\"guest_folders\":{guest_folders},\"file_requests\":{file_requests_json},\"saving\":["
    );
    for (idx, prog) in saving_programs.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        write_json_str(out, prog);
    }
    out.push_str("],\"partitions\":[");
    for (idx, p) in partitions.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        out.push_str("{\"vol\":");
        write_json_str(out, p.vol);
        out.push_str(",\"fs\":");
        write_json_str(out, p.fs);
        let _ = write!(
            out,
            ",\"disk\":{},\"part\":{},\"mib\":{},\"esp\":{},\"owner\":",
            p.disk, p.part, p.mib, p.esp
        );
        write_json_str(out, p.owner);
        let _ = write!(out, ",\"rw\":{}}}", p.rw);
    }
    out.push(']');
    if let Some(c) = closed {
        out.push_str(",\"closed\":");
        match c.reason {
            Some(why) => write_json_str(out, why),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"can_allow_writes\":{},\"acknowledged_faulted_disks\":[",
            c.can_allow_writes
        );
        for (idx, &disk) in c.acknowledged_faulted_disks.iter().enumerate() {
            if idx != 0 {
                out.push(',');
            }
            let _ = write!(out, "{disk}");
        }
        out.push(']');
    }
    out.push('}');
}

/// Streams `storage_bridge::host_vfs_op("readdir")` JSON directly into `out` (alphabetical keys
/// matching `serde_json::json!`).
pub fn write_host_vfs_readdir_json<'a>(
    out: &mut String,
    vol: &str,
    rw: bool,
    entries: impl IntoIterator<Item = ReaddirWireEntry<'a>>,
) {
    out.clear();
    out.push_str("{\"entries\":[");
    for (idx, e) in entries.into_iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"is_dir\":{},\"name\":", e.is_dir);
        write_json_str(out, e.name);
        let _ = write!(out, ",\"size\":{}}}", e.size);
    }
    let _ = write!(out, "],\"ok\":true,\"rw\":{rw},\"vol\":");
    write_json_str(out, vol);
    out.push('}');
}

/// Streams `storage_bridge::host_vfs_op("read")` JSON directly into `out` (alphabetical keys
/// matching `serde_json::json!`).
pub fn write_host_vfs_read_json(out: &mut String, vol: &str, text: &str) {
    out.clear();
    let _ = write!(out, "{{\"bytes\":{},\"ok\":true,\"text\":", text.len());
    write_json_str(out, text);
    out.push_str(",\"vol\":");
    write_json_str(out, vol);
    out.push('}');
}

/// Streams `vm_snapshot_store::status_json()` directly into `out` with zero intermediate `Vec` or
/// per-slot `String` allocations.
pub fn write_snapshot_store_status_json(
    out: &mut String,
    capacity: u64,
    index: &SnapshotStoreIndex,
    wipes: bool,
    open_copies: Option<usize>,
) {
    out.clear();
    let usage = index.usage_summary();
    let _ = write!(
        out,
        "{{\"mounted\":true,\"capacity_mib\":{},\"used_mib\":{},\"base_mib\":{},\"kept_mib\":{},\"prepared_mib\":{},\"base_slots\":{},\"kept_slots\":{},\"prepared_slots\":{},\"seq\":{},\"wipes\":{wipes},\"open_copies\":",
        capacity >> 20,
        usage.total_bytes >> 20,
        usage.base_bytes >> 20,
        usage.kept_bytes >> 20,
        usage.prepared_bytes >> 20,
        usage.base_slots,
        usage.kept_slots,
        usage.prepared_slots,
        index.seq
    );
    match open_copies {
        Some(count) => {
            let _ = write!(out, "{count}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"slots\":[");
    for (idx, s) in index.slots.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        let tier = index.slot_tier(s);
        out.push_str("{\"app_key\":");
        write_json_str(out, &s.app_key);
        let _ = write!(
            out,
            ",\"tier\":\"{}\",\"prepared\":{},\"mib\":{},\"chunks\":{},\"vcpus\":{},\"image_size\":{},\"home_write_seq\":{},\"generation\":{}}}",
            tier.as_str(),
            tier == crate::vm_snapshot::SnapshotTier::Prepared,
            s.byte_len >> 20,
            s.chunk_count,
            s.vcpu_count,
            s.image_size,
            s.home_write_seq,
            s.generation
        );
    }
    out.push_str("]}");
}

/// Borrowed in-RAM snapshot telemetry entry serialized by [`write_snapshot_host_status_json`].
#[derive(Clone, Copy, Debug)]
pub struct SnapshotHostEntryView<'a> {
    /// Snapshot cache name (e.g. `"base:@linux"`, `"app:chrome"`).
    pub name: &'a str,
    /// Snapshot format version (`1` or `2`).
    pub version: u32,
    /// `true` when v2 platform state is attached.
    pub has_platform: bool,
    /// Guest physical address of the `CRNSCKY1` cookie page.
    pub cookie_gpa: u64,
    /// Configured guest RAM in MiB.
    pub ram_mib: u32,
    /// Populated 2 MiB chunk count.
    pub chunks: usize,
    /// Encoded manifest byte length.
    pub manifest_bytes: usize,
    /// Captured vCPU count.
    pub vcpus: usize,
    /// Total CoW clones forked from this snapshot.
    pub clones_spawned: u64,
    /// Total hardware CoW write faults serviced across clones.
    pub total_cow_faults: u64,
    /// Monotonic capture timestamp in milliseconds.
    pub created_ms: u64,
}

/// Borrowed in-flight disk save progress entry serialized by [`write_snapshot_host_status_json`].
#[derive(Clone, Copy, Debug)]
pub struct SnapshotSavingView<'a> {
    /// Human-readable program label being persisted.
    pub label: &'a str,
    /// MiB written so far.
    pub done_mib: u64,
    /// Total MiB to persist.
    pub total_mib: u64,
}

/// Streams `vm_snapshot_host::status_json()` directly into `out` with zero intermediate `Vec` or
/// per-entry `String` allocations.
#[expect(clippy::too_many_arguments)]
pub fn write_snapshot_host_status_json(
    out: &mut String,
    sparse_guest_ram_bytes: usize,
    vm_arena_used_bytes: usize,
    snapshot_bytes: usize,
    storage_service_bytes: usize,
    free_bytes: usize,
    snapshots: &[SnapshotHostEntryView<'_>],
    saving: &[SnapshotSavingView<'_>],
    loading_percent: Option<u64>,
    only_in_ram: &[String],
    prepare_json: &str,
    store_json: &str,
) {
    out.clear();
    let _ = write!(
        out,
        "{{\"count\":{},\"sparse_guest_ram_bytes\":{sparse_guest_ram_bytes},\"vm_arena_used_bytes\":{vm_arena_used_bytes},\"snapshot_bytes\":{snapshot_bytes},\"storage_service_bytes\":{storage_service_bytes},\"free_bytes\":{free_bytes},\"snapshots\":[",
        snapshots.len()
    );
    for (idx, s) in snapshots.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        write_json_str(out, s.name);
        let _ = write!(
            out,
            ",\"version\":{},\"has_platform\":{},\"cookie_gpa\":\"{:#x}\",\"ram_mib\":{},\"chunks\":{},\"footprint_mib\":{},\"manifest_bytes\":{},\"vcpus\":{},\"clones_spawned\":{},\"total_cow_faults\":{},\"created_ms\":{}}}",
            s.version,
            s.has_platform,
            s.cookie_gpa,
            s.ram_mib,
            s.chunks,
            s.chunks.saturating_mul(2),
            s.manifest_bytes,
            s.vcpus,
            s.clones_spawned,
            s.total_cow_faults,
            s.created_ms
        );
    }
    out.push_str("],\"saving\":[");
    for (idx, s) in saving.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        out.push_str("{\"label\":");
        write_json_str(out, s.label);
        let _ = write!(
            out,
            ",\"done_mib\":{},\"total_mib\":{}}}",
            s.done_mib, s.total_mib
        );
    }
    out.push_str("],\"loading_percent\":");
    match loading_percent {
        Some(pct) => {
            let _ = write!(out, "{pct}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"only_in_ram\":[");
    for (idx, name) in only_in_ram.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        write_json_str(out, name);
    }
    let _ = write!(out, "],\"prepare\":{prepare_json},\"store\":{store_json}}}");
}

/// Rejects an empty or malformed VFS-RO path status (helper constant re-export for validation).
pub const fn is_vfs_access_error(status: i16) -> bool {
    status == STATUS_EACCES || status == STATUS_EINVAL || status == STATUS_ENOENT
}
