use crate::mem;
use crate::npt::NptTable;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::disk_header_manifest_len;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_disk_chunk_bounds_err_into, write_disk_chunk_oom_err_into,
    write_snapshot_chunk_integrity_err_into, write_snapshot_oom_capture_err_into,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::storage_vfs_hotpath::find_chunk_frame_hpa;
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, DeviceSnapshot, PlatformSnapshot, SnapshotChunkDesc, SnapshotManifest,
    VcpuSnapshot, cookie_version_from_header, decode_disk_header, decode_manifest,
    encode_disk_header, encode_manifest, sha256_chunk, verify_disk_chunk,
};

/// Immutable live VM snapshot holding dedicated 2 MiB physical frames mapped read-only into
/// every CoW-forked child VM. Dropping the last `Arc<LiveVmSnapshot>` returns all snapshot
/// frames to the unified 2 MiB [`crate::mem`] `FramePool`.
pub struct LiveVmSnapshot {
    pub name: String,
    pub guest_ram_bytes: usize,
    /// The chunks have their SHA-256 only after a load from the disk.
    pub manifest: SnapshotManifest,
    pub manifest_bytes: usize,
    /// Two snapshots can use the same frame.
    pub chunk_frames: Vec<(usize, u64)>,
    pub created_ms: u64,
    /// No person used the program yet. See [`crate::prepare`].
    pub prepared: AtomicBool,
    pub clones_spawned: AtomicU64,
    pub total_cow_faults: AtomicU64,
}

impl Drop for LiveVmSnapshot {
    fn drop(&mut self) {
        mem::release_kept_guest_frames(&self.chunk_frames);
    }
}

impl LiveVmSnapshot {
    /// Captures all populated 2 MiB chunks of `npt` into dedicated immutable physical frames
    /// and validates `CRANSNP1` v1 encode/decode round-trip.
    pub fn capture_from_npt(
        name: &str,
        npt: &NptTable,
        tsc_hz: u64,
        vcpus: Vec<VcpuSnapshot>,
        device: DeviceSnapshot,
    ) -> Result<Arc<Self>, String> {
        Self::capture_from_npt_v2(name, npt, tsc_hz, vcpus, device, None, None)
    }

    /// Captures all populated 2 MiB chunks of `npt` with optional v2 [`PlatformSnapshot`]
    /// (LAPIC, PIT, TSC anchor, cookie GPA, VirtIO rings) for live 64-bit Linux restores.
    ///
    /// `ended` names the memory of a guest that never runs again. The snapshot takes it over, so
    /// nothing is copied. The caller proves that nobody writes into this memory any more:
    /// - The processors of the guest are out of it and do not enter it again.
    /// - These processors and the desktop core serve its virtio devices. No request is open.
    /// - The GPU service has no address in the memory of its clients. Its pictures are its own memory.
    /// - No passed-through device can reach the memory.
    pub fn capture_from_npt_v2(
        name: &str,
        npt: &NptTable,
        tsc_hz: u64,
        vcpus: Vec<VcpuSnapshot>,
        device: DeviceSnapshot,
        platform: Option<PlatformSnapshot>,
        ended: Option<SparseVmId>,
    ) -> Result<Arc<Self>, String> {
        let guest_ram_bytes = npt.total_ram_bytes();
        let mapped = npt.mapped_chunks();
        let mut chunks = Vec::with_capacity(mapped.len());
        for &(chunk_idx, gpa, _) in &mapped {
            chunks.push(SnapshotChunkDesc {
                chunk_idx: chunk_idx as u32,
                gpa,
                byte_len: PAGE_2M as u32,
                sha256: [0; 32],
            });
        }
        let manifest = SnapshotManifest {
            name: String::from(name),
            mem_mib: (guest_ram_bytes / (1024 * 1024)) as u32,
            tsc_hz,
            vcpus,
            device,
            chunks,
            platform,
        };
        let encoded = encode_manifest(&manifest)
            .map_err(|e| format_display_err("encode CRANSNP1 manifest failed: ", &e))?;
        let manifest = decode_manifest(&encoded)
            .map_err(|e| format_display_err("verify CRANSNP1 manifest decode failed: ", &e))?;
        let frames = if let Some(vm_id) = ended {
            let mut kept = Vec::with_capacity(mapped.len());
            for &(chunk_idx, _, hpa) in &mapped {
                kept.push((chunk_idx, hpa));
            }
            if mem::keep_guest_frames(vm_id, &kept) {
                kept
            } else {
                Self::copy_chunks(name, &mapped)?
            }
        } else {
            Self::copy_chunks(name, &mapped)?
        };
        Ok(Arc::new(Self::with_kept_frames(
            String::from(name),
            guest_ram_bytes,
            manifest,
            encoded.len(),
            frames,
        )))
    }

    fn copy_chunks(name: &str, mapped: &[(usize, u64, u64)]) -> Result<Vec<(usize, u64)>, String> {
        let sparse_vm_id = mem::next_sparse_vm_id();
        let mut chunk_frames = Vec::with_capacity(mapped.len());
        for &(chunk_idx, _, _) in mapped {
            let Some(dst_hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                let mut msg = String::with_capacity(64 + name.len());
                write_snapshot_oom_capture_err_into(&mut msg, name, chunk_idx);
                return Err(msg);
            };
            chunk_frames.push((chunk_idx, dst_hpa));
        }

        let workers = crate::smp::physical_cores()
            .clamp(1, 16)
            .min(mapped.len().max(1));
        crate::smp::parallel_run(workers, &|worker, total| {
            for (&(_, _, src_hpa), &(_, dst_hpa)) in
                mapped.iter().zip(&chunk_frames).skip(worker).step_by(total)
            {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src_hpa as *const u8,
                        dst_hpa as *mut u8,
                        PAGE_2M as usize,
                    );
                }
                crate::smp::between_pieces(worker);
            }
        });
        mem::keep_guest_frames(sparse_vm_id, &chunk_frames);
        Ok(chunk_frames)
    }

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

    /// Serializes this live snapshot into a portable, SHA-256-verified `CRANDSK2` container
    /// (4 KiB-aligned header + manifest + chunk offset table + 2 MiB chunk payloads).
    pub fn to_disk_bytes(&self) -> Result<Vec<u8>, String> {
        let manifest = self.manifest_with_hashes();
        let (mut out, offsets) = encode_disk_header(&manifest)
            .map_err(|e| format_display_err("encode CRANDSK2 header: ", &e))?;
        let total_size = offsets
            .last()
            .zip(manifest.chunks.last())
            .map_or(out.len(), |(&off, desc)| {
                (off as usize).saturating_add(desc.byte_len as usize)
            });
        out.reserve(total_size.saturating_sub(out.len()));
        for (i, (desc, &(_, hpa))) in manifest
            .chunks
            .iter()
            .zip(self.chunk_frames.iter())
            .enumerate()
        {
            let slice =
                unsafe { core::slice::from_raw_parts(hpa as *const u8, desc.byte_len as usize) };
            verify_disk_chunk(desc, slice).map_err(|e| {
                let mut msg = String::with_capacity(64 + e.len());
                write_snapshot_chunk_integrity_err_into(&mut msg, i, &e);
                msg
            })?;
            let expected_off = offsets[i] as usize;
            if out.len() < expected_off {
                out.resize(expected_off, 0);
            }
            out.extend_from_slice(slice);
            let pad = out.len().div_ceil(DISK_SNAPSHOT_ALIGN) * DISK_SNAPSHOT_ALIGN;
            out.resize(pad, 0);
        }
        Ok(out)
    }

    /// Reconstructs an immutable [`LiveVmSnapshot`] directly from an in-memory `CRANDSK2`
    /// container, verifying the header and every 2 MiB chunk's SHA-256 in parallel across
    /// physical CPU cores into dedicated `FramePool` frames.
    pub fn from_disk_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        let hdr = decode_disk_header(bytes)
            .map_err(|e| format_display_err("decode CRANDSK2 header: ", &e))?;
        let guest_ram_bytes = (hdr.manifest.mem_mib as usize) * 1024 * 1024;
        let sparse_vm_id = mem::next_sparse_vm_id();
        let n = hdr.manifest.chunks.len();
        let mut chunk_frames = Vec::with_capacity(n);
        for (i, (desc, &off)) in hdr
            .manifest
            .chunks
            .iter()
            .zip(hdr.chunk_offsets.iter())
            .enumerate()
        {
            let start = off as usize;
            let len = desc.byte_len as usize;
            if len != PAGE_2M as usize || start.saturating_add(len) > bytes.len() {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                let mut msg = String::with_capacity(80);
                write_disk_chunk_bounds_err_into(&mut msg, i, len);
                return Err(msg);
            }
            let Some(dst_hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                let mut msg = String::with_capacity(64);
                write_disk_chunk_oom_err_into(&mut msg, i);
                return Err(msg);
            };
            chunk_frames.push((desc.chunk_idx as usize, dst_hpa));
        }

        let failed = AtomicBool::new(false);
        let workers = crate::smp::physical_cores().clamp(1, 16).min(n.max(1));
        if workers >= 2 && n >= 2 {
            crate::smp::parallel_run(workers, &|worker, total| {
                let mut i = worker;
                while i < n {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let desc = &hdr.manifest.chunks[i];
                    let start = hdr.chunk_offsets[i] as usize;
                    let src = &bytes[start..start + PAGE_2M as usize];
                    if verify_disk_chunk(desc, src).is_err() {
                        failed.store(true, Ordering::Release);
                        return;
                    }
                    let (_, dst_hpa) = chunk_frames[i];
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst_hpa as *mut u8,
                            PAGE_2M as usize,
                        );
                    }
                    i += total;
                    crate::smp::between_pieces(worker);
                }
            });
        } else {
            for i in 0..n {
                let desc = &hdr.manifest.chunks[i];
                let start = hdr.chunk_offsets[i] as usize;
                let src = &bytes[start..start + PAGE_2M as usize];
                if verify_disk_chunk(desc, src).is_err() {
                    failed.store(true, Ordering::Release);
                    break;
                }
                let (_, dst_hpa) = chunk_frames[i];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        dst_hpa as *mut u8,
                        PAGE_2M as usize,
                    );
                }
            }
        }
        if failed.load(Ordering::Acquire) {
            let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
            return Err(String::from("CRANDSK2 chunk SHA-256 verification failed"));
        }
        let manifest_bytes = disk_header_manifest_len(bytes);
        Ok(Arc::new(Self::from_loaded_parts(
            hdr.manifest.name.clone(),
            guest_ram_bytes,
            hdr.manifest,
            manifest_bytes,
            sparse_vm_id,
            chunk_frames,
        )))
    }

    /// Constructs a live RAM snapshot from 2 MiB frames that came from the disk and are verified.
    pub fn from_loaded_parts(
        name: String,
        guest_ram_bytes: usize,
        manifest: SnapshotManifest,
        manifest_bytes: usize,
        sparse_vm_id: SparseVmId,
        chunk_frames: Vec<(usize, u64)>,
    ) -> Self {
        mem::keep_guest_frames(sparse_vm_id, &chunk_frames);
        Self::with_kept_frames(
            name,
            guest_ram_bytes,
            manifest,
            manifest_bytes,
            chunk_frames,
        )
    }

    fn with_kept_frames(
        name: String,
        guest_ram_bytes: usize,
        manifest: SnapshotManifest,
        manifest_bytes: usize,
        chunk_frames: Vec<(usize, u64)>,
    ) -> Self {
        Self {
            name,
            guest_ram_bytes,
            manifest,
            manifest_bytes,
            chunk_frames,
            created_ms: crate::cpu::now_nanos() / 1_000_000,
            prepared: AtomicBool::new(false),
            clones_spawned: AtomicU64::new(0),
            total_cow_faults: AtomicU64::new(0),
        }
    }

    pub fn set_prepared(&self, prepared: bool) {
        self.prepared.store(prepared, Ordering::Release);
    }

    /// CranOS prepared this program with its card. The card does not survive a loss of power, so the copy
    /// stays in the RAM only.
    pub fn is_prepared_with_card(&self) -> bool {
        self.prepared.load(Ordering::Acquire)
            && self.manifest.card(crate::svm_mmio::RENDER_BASE).is_some()
    }

    pub(super) fn store_key(&self) -> &str {
        self.name.strip_prefix("app:").unwrap_or(&self.name)
    }

    /// Creates a new isolated VM [`NptTable`] backed read-only by this snapshot's immutable
    /// 2 MiB frames (zero 2 MiB memory copies) plus a fresh [`SparseVmId`] for private CoW writes.
    pub fn fork_cow_npt(&self) -> Result<(NptTable, SparseVmId), String> {
        let npt = NptTable::new_guest_ram_cow_snapshot(self.guest_ram_bytes, &self.chunk_frames)?;
        let clone_vm_id = mem::next_sparse_vm_id();
        self.clones_spawned.fetch_add(1, Ordering::Relaxed);
        Ok((npt, clone_vm_id))
    }

    pub fn record_cow_faults(&self, count: u64) {
        if count > 0 {
            self.total_cow_faults.fetch_add(count, Ordering::Relaxed);
        }
    }
}
