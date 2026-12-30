use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::disk_header_manifest_len;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_disk_chunk_bounds_err_into, write_disk_chunk_oom_err_into,
    write_snapshot_chunk_integrity_err_into,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, decode_disk_header, encode_disk_header, verify_disk_chunk,
};

use super::types::LiveVmSnapshot;
use crate::mem;

impl LiveVmSnapshot {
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
}
