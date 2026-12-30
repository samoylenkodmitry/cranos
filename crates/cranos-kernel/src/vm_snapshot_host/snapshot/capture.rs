use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_snapshot_oom_capture_err_into;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, PlatformSnapshot, SnapshotChunkDesc, SnapshotManifest, VcpuSnapshot,
    decode_manifest, encode_manifest,
};

use super::types::LiveVmSnapshot;
use crate::mem;
use crate::npt::NptTable;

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
}
