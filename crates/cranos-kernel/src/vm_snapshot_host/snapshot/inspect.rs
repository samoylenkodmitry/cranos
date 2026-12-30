use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::storage_vfs_hotpath::find_chunk_frame_hpa;
use cranos_runtime::vm_snapshot::{SnapshotManifest, cookie_version_from_header, sha256_chunk};

use super::types::LiveVmSnapshot;

impl LiveVmSnapshot {
    /// Computes the SHA-256 of each chunk in one call. Only tests use it.
    pub fn manifest_with_hashes(&self) -> SnapshotManifest {
        let mut manifest = self.manifest.clone();
        for (desc, &(_, hpa)) in manifest.chunks.iter_mut().zip(&self.chunk_frames) {
            desc.sha256 = sha256_chunk(unsafe {
                core::slice::from_raw_parts(hpa as *const u8, desc.byte_len as usize)
            });
        }
        manifest
    }

    /// Reads the guest's `CRNSCKY1` cookie protocol version directly from the captured immutable
    /// 2 MiB chunk containing `platform.cookie_gpa`. Returns `0` if this snapshot has no cookie
    /// page, the page is unmapped, or the header magic does not match.
    pub fn cookie_version(&self) -> u32 {
        let Some(platform) = self.manifest.platform.as_ref() else {
            return 0;
        };
        if platform.cookie_gpa == 0 {
            return 0;
        }
        let layout = GuestRamLayout::new(self.guest_ram_bytes);
        let Some(off) = layout.gpa_to_offset(platform.cookie_gpa, 12) else {
            return 0;
        };
        let chunk_idx = off >> 21;
        let chunk_off = off & ((PAGE_2M as usize) - 1);
        if chunk_off + 12 > PAGE_2M as usize {
            return 0;
        }
        let Some(hpa) = find_chunk_frame_hpa(&self.chunk_frames, chunk_idx) else {
            return 0;
        };
        let header =
            unsafe { core::slice::from_raw_parts((hpa as usize + chunk_off) as *const u8, 12) };
        cookie_version_from_header(header).unwrap_or(0)
    }
}
