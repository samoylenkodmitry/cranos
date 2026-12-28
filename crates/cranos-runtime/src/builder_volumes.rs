//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]`) contract for disposable builder guest
//! limits, persistent writable scratch/cache extent-mapped disks, optional read-only offline
//! Rust/LLVM/NAK toolchain volumes, and zero-`format!` `/build/status` telemetry.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::PhysicalExtent;
use crate::builder::{
    WORKSPACE_MAX_DEPTH, WORKSPACE_MAX_DISK_MIB, WORKSPACE_MAX_FILE_BYTES, WORKSPACE_MAX_FILES,
};
use crate::kernel_gpu_vulkan_livewin_hotpath::{push_bool, write_u64_dec_into};
use crate::wgsl_pipeline::json_escape_into;

/// VirtIO block serial string identifying the persistent writable builder scratch/cache disk.
pub const BUILDER_CACHE_SERIAL: &str = "cranos-bld-cache";
/// VirtIO block serial string identifying the optional read-only offline toolchain disk.
pub const BUILDER_TOOLCHAIN_SERIAL: &str = "cranos-bld-tc";

/// MMIO base GPA for the disposable builder persistent writable scratch/cache disk (`IRQ 3`).
pub const BUILDER_CACHE_MMIO_GPA: u64 = 0xD000_4000;
/// MMIO base GPA for the disposable builder optional read-only toolchain disk (`IRQ 3`/`GSI 7`).
pub const BUILDER_TOOLCHAIN_MMIO_GPA: u64 = 0xD000_5000;

/// Minimum usable byte size for a persistent writable builder scratch/cache ext4 image (4 MiB).
pub const BUILDER_CACHE_MIN_BYTES: u64 = 4 << 20;
/// Maximum usable byte size for a persistent writable builder scratch/cache ext4 image (64 GiB).
pub const BUILDER_CACHE_MAX_BYTES: u64 = 64u64 << 30;
/// Maximum usable byte size for an optional offline Rust/LLVM/NAK toolchain image (16 GiB).
pub const BUILDER_TOOLCHAIN_MAX_BYTES: u64 = 16u64 << 30;
/// Default dynamic tmpfs mount option for `/work` inside disposable builder guests.
pub const BUILDER_WORK_TMPFS_OPT: &str = "size=75%";

/// Ordered auto-discovery paths on Ventoy/NVMe data volumes for the persistent writable
/// builder scratch/cache image. Absence is non-fatal (falls back to dynamic tmpfs `/work`).
pub const BUILDER_CACHE_CANDIDATE_PATHS: [&str; 4] = [
    "vol0:/cranos/builder-cache.img",
    "vol1:/cranos/builder-cache.img",
    "vol0:/builder-cache.img",
    "vol1:/builder-cache.img",
];

/// Ordered auto-discovery paths on Ventoy/NVMe data volumes for the optional offline
/// Rust/LLVM/NAK toolchain image (~1-3 GiB). Absence is non-fatal so the base ISO boots
/// and runs independently.
pub const BUILDER_TOOLCHAIN_CANDIDATE_PATHS: [&str; 4] = [
    "vol0:/cranos/toolchain.img",
    "vol1:/cranos/toolchain.img",
    "vol0:/toolchain.img",
    "vol1:/toolchain.img",
];

/// Validated physical NVMe extent map backing a file-stored persistent writable builder cache.
///
/// Mirrors `guest_volume` safety invariants without requiring a `CRANVOL1` header so any
/// pre-allocated, non-sparse ext4 image on `vol0:`/`vol1:` can be mounted read-write directly
/// by disposable builder guests without mutating host ext4 metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuilderExtentMap {
    disk_idx: usize,
    sector_size: usize,
    len: u64,
    extents: Vec<PhysicalExtent>,
}

impl BuilderExtentMap {
    /// Validates that `extents` contiguously cover `[0, len)` with 4 KiB-aligned, non-empty,
    /// non-overflowing physical NVMe ranges within `[BUILDER_CACHE_MIN_BYTES, BUILDER_CACHE_MAX_BYTES]`.
    pub fn new(
        disk_idx: usize,
        sector_size: usize,
        len: u64,
        extents: Vec<PhysicalExtent>,
    ) -> Result<Self, &'static str> {
        if sector_size < 512 || !sector_size.is_power_of_two() || sector_size > 4096 {
            return Err("invalid NVMe sector size for builder cache");
        }
        if !(BUILDER_CACHE_MIN_BYTES..=BUILDER_CACHE_MAX_BYTES).contains(&len)
            || !len.is_multiple_of(4096)
        {
            return Err("builder cache image size out of bounds or unaligned");
        }
        if extents.is_empty() {
            return Err("builder cache image has no extents");
        }
        let mut cursor = 0u64;
        for ext in &extents {
            if ext.log_start != cursor || ext.len == 0 || !ext.len.is_multiple_of(4096) {
                return Err("builder cache extents are non-contiguous or unaligned");
            }
            if !ext.phys_start.is_multiple_of(4096) || ext.phys_start.checked_add(ext.len).is_none()
            {
                return Err("builder cache physical extent unaligned or overflowing");
            }
            cursor = cursor
                .checked_add(ext.len)
                .ok_or("builder cache extent length overflow")?;
        }
        if cursor != len {
            return Err("builder cache extents do not match image length");
        }
        Ok(Self {
            disk_idx,
            sector_size,
            len,
            extents,
        })
    }

    /// Backing NVMe namespace index.
    #[inline]
    pub const fn disk_idx(&self) -> usize {
        self.disk_idx
    }

    /// Physical sector size of the backing NVMe namespace.
    #[inline]
    pub const fn sector_size(&self) -> usize {
        self.sector_size
    }

    /// Total usable byte capacity (4 KiB-aligned).
    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.len
    }

    /// Number of coalesced physical extents backing this disk.
    #[inline]
    pub fn extent_count(&self) -> usize {
        self.extents.len()
    }

    /// Visits every physical `(phys_byte_offset, chunk_len)` slice covering `[offset, offset + len)`
    /// without allocating, returning `false` on out-of-bounds, unaligned I/O, or callback failure.
    pub fn visit_ranges(
        &self,
        offset: u64,
        len: usize,
        mut f: impl FnMut(u64, usize) -> bool,
    ) -> bool {
        if len == 0 {
            return offset <= self.len;
        }
        if !offset.is_multiple_of(512) || !len.is_multiple_of(512) {
            return false;
        }
        let Some(end) = offset.checked_add(len as u64) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        let start_idx = self
            .extents
            .partition_point(|e| e.log_start.saturating_add(e.len) <= offset);
        let mut cur = offset;
        let mut rem = len;
        let mut idx = start_idx;
        while rem > 0 {
            let Some(ext) = self.extents.get(idx) else {
                return false;
            };
            if cur < ext.log_start {
                return false;
            }
            let inner = cur - ext.log_start;
            let avail = ext.len.saturating_sub(inner);
            if avail == 0 {
                return false;
            }
            let take = (rem as u64).min(avail) as usize;
            let Some(phys) = ext.phys_start.checked_add(inner) else {
                return false;
            };
            if !f(phys, take) {
                return false;
            }
            cur += take as u64;
            rem -= take;
            idx += 1;
        }
        true
    }
}

/// Returns `true` when an explicit volume selector string disables auto-discovery.
#[inline]
pub fn is_disabled_volume_arg(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|s| s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off"))
}

/// Borrowed status snapshot for one optional builder block volume (`scratch_cache` or `offline_toolchain`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuilderVolumeStatusView<'a> {
    pub available: bool,
    pub path: &'a str,
    pub bytes: u64,
    pub writable: bool,
    pub extents: usize,
    pub note: &'a str,
}

/// Borrowed telemetry snapshot for `GET /build/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuilderStatusView<'a> {
    pub default_backend: &'a str,
    pub hardware_virt_backend: &'a str,
    pub base_iso_independent: bool,
    pub active_builders: usize,
    pub linux_guest_boots: u64,
    pub vm_arena_used_bytes: usize,
    pub scratch_cache: BuilderVolumeStatusView<'a>,
    pub offline_toolchain: BuilderVolumeStatusView<'a>,
}

fn push_volume_json_into(out: &mut String, v: &BuilderVolumeStatusView<'_>) {
    out.push_str("{\"available\":");
    push_bool(out, v.available);
    out.push_str(",\"path\":\"");
    json_escape_into(v.path, out);
    out.push_str("\",\"bytes\":");
    write_u64_dec_into(out, v.bytes);
    out.push_str(",\"writable\":");
    push_bool(out, v.writable);
    out.push_str(",\"read_only\":");
    push_bool(out, !v.writable);
    out.push_str(",\"extents\":");
    write_u64_dec_into(out, v.extents as u64);
    out.push_str(",\"note\":\"");
    json_escape_into(v.note, out);
    out.push_str("\"}");
}

/// Writes `GET /build/status` JSON into `out` without `format!`.
pub fn write_builder_status_json_into(out: &mut String, v: &BuilderStatusView<'_>) {
    out.clear();
    out.reserve(
        512 + v.default_backend.len()
            + v.hardware_virt_backend.len()
            + v.scratch_cache.path.len()
            + v.scratch_cache.note.len()
            + v.offline_toolchain.path.len()
            + v.offline_toolchain.note.len(),
    );
    out.push_str("{\"ok\":true,\"default_backend\":\"");
    json_escape_into(v.default_backend, out);
    out.push_str("\",\"hardware_virt_backend\":\"");
    json_escape_into(v.hardware_virt_backend, out);
    out.push_str("\",\"base_iso_independent\":");
    push_bool(out, v.base_iso_independent);
    out.push_str(",\"active_builders\":");
    write_u64_dec_into(out, v.active_builders as u64);
    out.push_str(",\"linux_guest_boots\":");
    write_u64_dec_into(out, v.linux_guest_boots);
    out.push_str(",\"vm_arena_used_bytes\":");
    write_u64_dec_into(out, v.vm_arena_used_bytes as u64);
    out.push_str(",\"limits\":{\"max_files\":");
    write_u64_dec_into(out, WORKSPACE_MAX_FILES as u64);
    out.push_str(",\"max_depth\":");
    write_u64_dec_into(out, WORKSPACE_MAX_DEPTH as u64);
    out.push_str(",\"max_file_bytes\":");
    write_u64_dec_into(out, WORKSPACE_MAX_FILE_BYTES as u64);
    out.push_str(",\"max_disk_mib\":");
    write_u64_dec_into(out, WORKSPACE_MAX_DISK_MIB as u64);
    out.push_str(",\"work_tmpfs\":\"");
    out.push_str(BUILDER_WORK_TMPFS_OPT);
    out.push_str("\"},\"scratch_cache\":");
    push_volume_json_into(out, &v.scratch_cache);
    out.push_str(",\"offline_toolchain\":");
    push_volume_json_into(out, &v.offline_toolchain);
    out.push_str("}\n");
}
