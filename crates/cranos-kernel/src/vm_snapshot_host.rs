//! Bare-metal AMD SVM VM Snapshot (`CRANSNP1`) & Hardware NPT Copy-on-Write Fork Host (Phase 5B).
//!
//! Owns immutable 2 MiB snapshot frames under dedicated [`SparseVmId`] leases so multiple
//! isolated VMs can restore from one warm snapshot in sub-millisecond time via read-only
//! 2 MiB AMD NPT leaves (`NPT_WRITABLE = 0`). Any guest write traps `VMEXIT_NPF` (`P=1, W=1`),
//! privatizes only the mutated 2 MiB chunk, upgrades the leaf to RW, and flushes the vCPU ASID.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::mem;
use crate::npt::NptTable;
use crate::read_later::read_later;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::{Expected, save};
use cranos_runtime::npt_plan::PAGE_2M;
use crate::svm::{
    EFER_SVME, GuestRegs, MSR_EFER, MSR_VM_HSAVE_PA, SAVE_CPL, SAVE_CR0, SAVE_CR2, SAVE_CR3,
    SAVE_CR4, SAVE_CS, SAVE_CSTAR, SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS,
    SAVE_G_PAT, SAVE_GDTR, SAVE_GS, SAVE_IDTR, SAVE_KERNEL_GS_BASE, SAVE_LDTR, SAVE_LSTAR,
    SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SFMASK, SAVE_SS, SAVE_STAR, SAVE_TR,
    VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_GUEST_ASID, VMCB_INTERCEPT_EXCEPTIONS,
    VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL,
    VMEXIT_INTR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_VMMCALL, XsaveState, execute_vmrun_regs,
    get_or_alloc_pages, rd_u64, rdmsr, read_seg, require_svm_caps, wr_u8, wr_u32, wr_u64,
    write_seg, wrmsr,
};
use cranos_runtime::copy_loss::{Loss, only_in_ram as only_in_ram_text};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{GuestRamLayout, SLOTS};
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, DeviceSnapshot, MemoryNeed, PlatformSnapshot, SegmentSnapshot, SnapshotChunkDesc,
    SnapshotCookie, SnapshotImage, SnapshotManifest, VcpuSnapshot, cache_name,
    cookie_version_from_header, decode_disk_header, decode_manifest, encode_disk_header,
    encode_manifest, memory_of_closed_programs, sha256_chunk, verify_disk_chunk,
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
        let manifest = SnapshotManifest {
            name: String::from(name),
            mem_mib: (guest_ram_bytes / (1024 * 1024)) as u32,
            tsc_hz,
            vcpus,
            device,
            chunks: mapped
                .iter()
                .map(|&(chunk_idx, gpa, _)| SnapshotChunkDesc {
                    chunk_idx: chunk_idx as u32,
                    gpa,
                    byte_len: PAGE_2M as u32,
                    sha256: [0; 32],
                })
                .collect(),
            platform,
        };
        let encoded =
            encode_manifest(&manifest).map_err(|e| format!("encode CRANSNP1 manifest failed: {e}"))?;
        let manifest = decode_manifest(&encoded)
            .map_err(|e| format!("verify CRANSNP1 manifest decode failed: {e}"))?;
        let mut frames: Vec<_> = mapped.iter().map(|&(chunk_idx, _, hpa)| (chunk_idx, hpa)).collect();
        if !ended.is_some_and(|vm_id| mem::keep_guest_frames(vm_id, &frames)) {
            frames = Self::copy_chunks(name, &mapped)?;
        }
        Ok(Arc::new(Self::with_kept_frames(
            String::from(name),
            guest_ram_bytes,
            manifest,
            encoded.len(),
            frames,
        )))
    }

    /// The guest goes on, so the snapshot needs its own memory.
    fn copy_chunks(
        name: &str,
        mapped: &[(usize, u64, u64)],
    ) -> Result<Vec<(usize, u64)>, String> {
        let sparse_vm_id = mem::next_sparse_vm_id();
        let mut chunk_frames = Vec::with_capacity(mapped.len());
        for &(chunk_idx, _, _) in mapped {
            let Some(dst_hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                return Err(format!(
                    "out of 2 MiB frames while capturing snapshot '{name}' chunk {chunk_idx}"
                ));
            };
            chunk_frames.push((chunk_idx, dst_hpa));
        }

        let workers = crate::smp::physical_cores().clamp(1, 16).min(mapped.len().max(1));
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
        let Some(&(_, hpa)) = self.chunk_frames.iter().find(|&&(idx, _)| idx == chunk_idx) else {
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
        let (mut out, offsets) =
            encode_disk_header(&manifest).map_err(|e| format!("encode CRANDSK2 header: {e}"))?;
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
            verify_disk_chunk(desc, slice)
                .map_err(|e| format!("snapshot chunk {i} integrity check failed: {e}"))?;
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
        let hdr = decode_disk_header(bytes).map_err(|e| format!("decode CRANDSK2 header: {e}"))?;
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
                return Err(format!("CRANDSK2 chunk {i} out of bounds or invalid size {len}"));
            }
            let Some(dst_hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                return Err(format!("out of 2 MiB frames loading CRANDSK2 chunk {i}"));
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
        let manifest_bytes = encode_manifest(&hdr.manifest).map_or(0, |v| v.len());
        Ok(Arc::new(Self::from_loaded_parts(
            hdr.manifest.name.clone(),
            guest_ram_bytes,
            hdr.manifest,
            manifest_bytes,
            sparse_vm_id,
            chunk_frames,
        )))
    }

    /// Streams a persistent `CRANDSK2` snapshot file from ext4/NVMe straight into dedicated
    /// 2 MiB `FramePool` frames (zero intermediate heap copy of chunk payloads), verifying
    /// the container header and every chunk's SHA-256 in place.
    fn from_disk_file(
        path: &str,
        accept: impl FnOnce(&SnapshotManifest) -> bool,
    ) -> Result<Arc<Self>, String> {
        let mut file =
            crate::ext4::OpenFile::open(path).map_err(|e| format!("open snapshot '{path}': {e}"))?;
        let mut probe = [0u8; 24];
        let mut got = 0usize;
        while got < probe.len() {
            match file.read_at(got as u64, &mut probe[got..]) {
                Ok(0) | Err(_) => return Err(format!("short read on CRANDSK2 prefix '{path}'")),
                Ok(n) => got += n,
            }
        }
        let hdr_len = u32::from_le_bytes([probe[8], probe[9], probe[10], probe[11]]) as usize;
        if !(4096..=4 * 1024 * 1024).contains(&hdr_len) {
            return Err(format!("invalid CRANDSK2 header length {hdr_len}"));
        }
        let mut hdr_buf = vec![0u8; hdr_len];
        hdr_buf[..24].copy_from_slice(&probe);
        let mut pos = 24usize;
        while pos < hdr_len {
            match file.read_at(pos as u64, &mut hdr_buf[pos..]) {
                Ok(0) | Err(_) => return Err(format!("short read on CRANDSK2 header '{path}'")),
                Ok(n) => pos += n,
            }
        }
        let hdr = decode_disk_header(&hdr_buf).map_err(|e| format!("decode CRANDSK2 header: {e}"))?;
        if !accept(&hdr.manifest) {
            return Err(String::from("snapshot does not match the current guest"));
        }
        let guest_ram_bytes = (hdr.manifest.mem_mib as usize) * 1024 * 1024;
        let sparse_vm_id = mem::next_sparse_vm_id();
        let mut chunk_frames = Vec::with_capacity(hdr.manifest.chunks.len());
        for (i, (desc, &off)) in hdr
            .manifest
            .chunks
            .iter()
            .zip(hdr.chunk_offsets.iter())
            .enumerate()
        {
            if desc.byte_len as usize != PAGE_2M as usize {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                return Err(format!("unsupported CRANDSK2 chunk {i} size {}", desc.byte_len));
            }
            let Some(dst_hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                return Err(format!("out of 2 MiB frames streaming CRANDSK2 chunk {i}"));
            };
            let dst = unsafe { core::slice::from_raw_parts_mut(dst_hpa as *mut u8, PAGE_2M as usize) };
            let mut done = 0usize;
            while done < dst.len() {
                match file.read_at(off + done as u64, &mut dst[done..]) {
                    Ok(0) | Err(_) => {
                        let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                        return Err(format!("short read streaming CRANDSK2 chunk {i} from '{path}'"));
                    }
                    Ok(n) => done += n,
                }
            }
            if let Err(e) = verify_disk_chunk(desc, dst) {
                let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
                return Err(format!("CRANDSK2 chunk {i} SHA-256 mismatch: {e}"));
            }
            chunk_frames.push((desc.chunk_idx as usize, dst_hpa));
        }
        let manifest_bytes = encode_manifest(&hdr.manifest).map_or(0, |v| v.len());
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
        Self::with_kept_frames(name, guest_ram_bytes, manifest, manifest_bytes, chunk_frames)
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
            clones_spawned: AtomicU64::new(0),
            total_cow_faults: AtomicU64::new(0),
        }
    }

    /// The name of this snapshot in the store. See [`cache_name`].
    fn store_key(&self) -> &str {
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

/// Returns true if an immutable base container template (`base:<image>`) is cached in RAM or on disk.
pub fn has_base_snapshot(image: &str) -> bool {
    let key = format!("base:{image}");
    get_snapshot(&key).is_some() || crate::vm_snapshot_store::has_slot(&key)
}

/// A base template predates the app and its home volume. It belongs to one image and to the guest
/// tools of this kernel.
pub async fn load_or_get_base_snapshot_checked(
    image: &str,
    expected_image: SnapshotImage,
    mem_mib: usize,
    vcpus: u8,
) -> Option<Arc<LiveVmSnapshot>> {
    let expected = expected_image.with_tools(&crate::svm::GUEST_TOOLS);
    let slot = format!("base:{image}");
    let old = AtomicBool::new(false);
    let found = load_checked(&slot, None, expected, None, mem_mib, vcpus, &old).await;
    if found.is_none() && old.load(Ordering::Relaxed) {
        let _ = crate::vm_snapshot_store::delete_slot(&slot);
        add_old_template(image);
    }
    found
}

/// Returns true when the RAM has the template of this image for the guest tools of this kernel.
pub fn base_in_ram(image: &str, expected_image: SnapshotImage, mem_mib: usize, vcpus: u8) -> bool {
    let expected = expected_image.with_tools(&crate::svm::GUEST_TOOLS);
    let slot = format!("base:{image}");
    in_ram(&slot, |manifest| manifest.matches_guest(&slot, expected, None, mem_mib, vcpus)).is_some()
}

static OLD_TEMPLATES: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

pub fn add_old_template(image: &str) {
    let mut old = OLD_TEMPLATES.lock();
    if !old.iter().any(|name| name == image) {
        old.push(String::from(image));
    }
}

/// Returns the next image with an old template. An update of CranOS changes the guest tools, so the
/// desktop makes these templates again while no program runs.
pub fn take_old_template() -> Option<String> {
    OLD_TEMPLATES.lock().pop()
}

/// Returns the number of the home in the saved memory of a program. 0 comes from an older CranOS.
pub fn saved_home_seq(app_key: &str) -> Option<u64> {
    let Some(snap) = get_snapshot(&cache_name(app_key)) else {
        return crate::vm_snapshot_store::home_seq(app_key);
    };
    Some(snap.manifest.platform.as_ref().map_or(0, |p| p.home_write_seq))
}

pub async fn load_or_get_app_snapshot_checked(
    app_key: &str,
    program: &str,
    image: SnapshotImage,
    home: Option<u64>,
    mem_mib: usize,
    vcpus: u8,
) -> Option<Arc<LiveVmSnapshot>> {
    let had = has_app_snapshot(app_key);
    let old = AtomicBool::new(false);
    let found = load_checked(app_key, Some(program), image, home, mem_mib, vcpus, &old).await;
    if found.is_none() && had {
        let other = |now| crate::vm_snapshot_store::is_of_other(app_key, now);
        let guest = Expected { image_size: image.size, home_write_seq: 0, mem_mib, vcpus };
        let home = Expected { home_write_seq: home.unwrap_or(0), ..Expected::default() };
        let loss = if old.load(Ordering::Relaxed) || other(guest) {
            Loss::Refused
        } else if other(home) {
            Loss::HomeChanged
        } else {
            Loss::Unreadable
        };
        // The next copy of the program takes the place of this one. Until then an older CranOS could
        // still use it. A program with a home loses it at this start.
        tell_loss(app_key, loss);
    }
    found
}

/// The program has a saved memory. Nobody knows yet if it fits.
pub fn has_app_snapshot(app_key: &str) -> bool {
    get_snapshot(&cache_name(app_key)).is_some() || crate::vm_snapshot_store::has_slot(app_key)
}

/// Returns the memory of a program or template from the RAM. The name alone proves nothing.
fn in_ram(slot: &str, accept: impl Fn(&SnapshotManifest) -> bool) -> Option<Arc<LiveVmSnapshot>> {
    let snap = get_snapshot(&cache_name(slot))?;
    if accept(&snap.manifest) {
        return Some(snap);
    }
    let _ = delete_snapshot(&snap.name);
    None
}

/// Sets `old` when it meets a memory of another image or of other guest tools.
async fn load_checked(
    slot: &str,
    program: Option<&str>,
    image: SnapshotImage,
    home: Option<u64>,
    mem_mib: usize,
    vcpus: u8,
    old: &AtomicBool,
) -> Option<Arc<LiveVmSnapshot>> {
    let accept = |manifest: &SnapshotManifest| {
        if manifest.platform.as_ref().is_some_and(|p| p.image != image) {
            old.store(true, Ordering::Relaxed);
        }
        manifest.matches_guest(slot, image, home, mem_mib, vcpus)
    };
    if let Some(snap) = in_ram(slot, accept) {
        return Some(snap);
    }
    let expected =
        Expected { image_size: image.size, home_write_seq: home.unwrap_or(0), mem_mib, vcpus };
    let mut snap = match crate::vm_snapshot_store::load_snapshot(slot, expected, accept).await {
        Some(snap) => snap,
        None => {
            // Nobody deletes this file. A program with a home could continue from it again and again.
            let path = format!("vol0:/cranos/snapshots/{}.cransnp2", program.filter(|_| home.is_none())?);
            // Almost no computer has this file. It comes from a developer.
            if read_later(|| crate::ext4::OpenFile::open(&path).is_err()).await {
                return None;
            }
            LiveVmSnapshot::from_disk_file(&path, accept).ok()?
        }
    };
    if let Some(inner) = Arc::get_mut(&mut snap) {
        inner.name = cache_name(slot);
    }
    insert_snapshot(Arc::clone(&snap));
    Some(snap)
}

/// The store cannot read the memory of `slot`. The start of the program tells the person.
pub fn tell_unreadable(slot: &str) {
    crate::kprintln!("[vm-snapshot] the saved memory of '{slot}' is not readable");
}

/// The person read that the memories of these programs are gone.
static TOLD: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

/// Tells the person why a program has no saved memory any more. The first reason counts.
pub fn tell_loss(slot: &str, loss: Loss) {
    let mut told = TOLD.lock();
    if !told.iter().any(|key| key == slot)
        && let Some(label) = program_label(slot)
    {
        told.push(slot.into());
        tell(loss.text(&label));
    }
}

/// The copy of `slot` left the disk for a newer one.
pub fn tell_removed(slot: &str) {
    tell_unsaved(slot, true);
}

/// The disk has no copy of `slot`. `full`: it has no place. Otherwise it gave an error.
pub fn tell_unsaved(slot: &str, full: bool) {
    if !crate::session_end::runs(slot) {
        tell_gone(slot, if full { Loss::DiskFull } else { Loss::NotWritten });
    }
}

/// The program ended, but nobody could copy its memory. An older copy must not come back.
pub fn tell_no_copy(slot: &str) {
    let _ = delete_snapshot(&cache_name(slot));
    let _ = crate::vm_snapshot_store::forget(slot);
    tell_gone(slot, Loss::NotWritten);
}

fn tell_gone(slot: &str, loss: Loss) {
    if crate::session_end::is_active() {
        crate::reopen::note_lost(slot, loss);
    } else {
        tell_kept(slot, loss);
    }
}

/// The disk has no copy of `slot`. A copy in the RAM still exists until a restart.
pub fn tell_kept(slot: &str, loss: Loss) {
    if get_snapshot(&cache_name(slot)).is_none() {
        tell_loss(slot, loss);
    } else if let Some(label) = program_label(slot) {
        tell(only_in_ram_text(&label, matches!(loss, Loss::DiskFull)));
    }
}

fn tell(text: String) {
    crate::kprintln!("[vm-snapshot] {text}");
    crate::zygote_bridge::set_notice(text);
}

/// A start of another program waits this long for the disk copy of a closed one.
const SAVE_WAIT_NS: u64 = 5_000_000_000;
/// Running guests take this much memory in a few passes of the main loop at most.
const RESERVE: usize = 128 << 20;
static SNAPSHOTS: SpinMutex<Vec<Arc<LiveVmSnapshot>>> = SpinMutex::new(Vec::new());
static BENCH_BUSY: AtomicBool = AtomicBool::new(false);

pub fn insert_snapshot(snap: Arc<LiveVmSnapshot>) {
    let mut list = SNAPSHOTS.lock();
    list.retain(|s| s.name != snap.name);
    list.push(snap);
}

/// Keeps the memory of a program in the RAM and starts its way to the disk.
pub fn keep(copy: save::Copy) {
    TOLD.lock().retain(|key| *key != copy.key);
    insert_snapshot(Arc::clone(&copy.snap));
    save::start(copy);
}

/// Works on the copies of closed programs. Returns false when it has nothing to do.
pub fn step() -> bool {
    // A running guest takes memory when it uses it. It would end without a free block.
    if !SNAPSHOTS.lock().is_empty() && mem::free_guest_ram_bytes() < RESERVE {
        let _ = take_memory(0);
    }
    save::step()
}

/// Frees up to `need` bytes for a guest that starts now. `own` belongs to the starting program and stays.
pub async fn make_room(own: &str, need: usize) {
    let _own = get_snapshot(own);
    let limit = crate::cpu::now_nanos() + SAVE_WAIT_NS;
    while mem::free_guest_ram_bytes() < need
        && take_memory(limit.saturating_sub(crate::cpu::now_nanos()))
    {
        cranos_runtime::checkpoint().await;
    }
}

/// Takes one copy out of the RAM or waits for the disk. Returns false when no copy is there.
fn take_memory(patience_ns: u64) -> bool {
    let list = SNAPSHOTS.lock();
    // A guest uses the blocks of its copy. The removal of this copy frees nothing.
    let unused = |snap: &&Arc<LiveVmSnapshot>| {
        let saving = save::time_left_ns(snap.store_key()).is_some();
        Arc::strong_count(snap) == 1 + saving as usize
    };
    let copies: Vec<_> =
        list.iter().filter(|snap| snap.name.starts_with("app:")).filter(unused).cloned().collect();
    drop(list);
    let left = |snap: &Arc<LiveVmSnapshot>| {
        let key = snap.store_key();
        save::time_left_ns(key).map(|ns| ns.max(1)).or(save::is_saved(key).then_some(0))
    };
    let left: Vec<_> = copies.iter().map(left).collect();
    match memory_of_closed_programs(&left, patience_ns) {
        MemoryNeed::Take(index) => give_up(&copies[index]),
        MemoryNeed::Wait => {}
        MemoryNeed::Nothing => return false,
    }
    true
}

/// Takes the copy out of the RAM. Tells the person when the program cannot continue.
fn give_up(snap: &Arc<LiveVmSnapshot>) {
    let mut list = SNAPSHOTS.lock();
    let count = list.len();
    list.retain(|other| !Arc::ptr_eq(other, snap));
    let was_there = list.len() < count;
    drop(list);
    if was_there && !save::is_saved(snap.store_key()) {
        // The disk can have an older copy. The program must not go back to it.
        let _ = crate::vm_snapshot_store::forget(snap.store_key());
        tell_loss(snap.store_key(), Loss::RamFull);
    }
}

/// Names the closed programs that a restart starts new, because their copy has no place on a disk.
pub fn only_in_ram() -> Vec<String> {
    let keys: Vec<String> = SNAPSHOTS.lock().iter().map(|snap| snap.store_key().into()).collect();
    keys.iter()
        .filter(|key| !save::is_saved(key) && save::time_left_ns(key).is_none())
        .filter(|key| !crate::session_end::runs(key))
        .filter_map(|key| program_label(key))
        .collect()
}

/// The name of the program for a person. A template of a container has none.
pub fn program_label(key: &str) -> Option<String> {
    let catalog = crate::live_window::catalog();
    let entry = catalog.iter().find(|entry| {
        crate::session_end::memory_name(entry) == key || crate::session_end::temporary_memory_name(entry) == key
    })?;
    Some(entry.label.clone())
}

#[allow(dead_code)]
pub fn get_snapshot(name: &str) -> Option<Arc<LiveVmSnapshot>> {
    SNAPSHOTS.lock().iter().find(|s| s.name == name).cloned()
}

pub fn delete_snapshot(name: &str) -> bool {
    let mut list = SNAPSHOTS.lock();
    let before = list.len();
    list.retain(|s| s.name != name);
    list.len() < before
}

pub fn clear_snapshots() -> usize {
    let mut list = SNAPSHOTS.lock();
    let count = list.len();
    list.clear();
    count
}

pub fn status_json() -> String {
    let list = SNAPSHOTS.lock();
    let mut items = Vec::with_capacity(list.len());
    for s in list.iter() {
        let footprint_mib = s.chunk_frames.len() * 2;
        let has_platform = s.manifest.platform.is_some();
        let version = if has_platform { 2u32 } else { 1u32 };
        let cookie_gpa = s.manifest.platform.as_ref().map_or(0u64, |p| p.cookie_gpa);
        items.push(format!(
            "{{\"name\":{:?},\"version\":{},\"has_platform\":{},\"cookie_gpa\":\"{:#x}\",\"ram_mib\":{},\"chunks\":{},\"footprint_mib\":{},\"manifest_bytes\":{},\"vcpus\":{},\"clones_spawned\":{},\"total_cow_faults\":{},\"created_ms\":{}}}",
            s.name,
            version,
            has_platform,
            cookie_gpa,
            s.manifest.mem_mib,
            s.chunk_frames.len(),
            footprint_mib,
            s.manifest_bytes,
            s.manifest.vcpus.len(),
            s.clones_spawned.load(Ordering::Relaxed),
            s.total_cow_faults.load(Ordering::Relaxed),
            s.created_ms,
        ));
    }
    drop(list);
    let store = crate::vm_snapshot_store::status_json();
    let saving: Vec<_> = save::busy()
        .iter()
        .map(|copy| {
            let save::Saving { label, done_mib, total_mib } = copy;
            format!("{{\"label\":{label:?},\"done_mib\":{done_mib},\"total_mib\":{total_mib}}}")
        })
        .collect();
    format!(
        "{{\"count\":{},\"sparse_guest_ram_bytes\":{},\"free_bytes\":{},\"snapshots\":[{}],\"saving\":[{}],\"loading_percent\":{},\"only_in_ram\":{:?},\"store\":{}}}",
        items.len(),
        mem::sparse_guest_ram_bytes(),
        mem::free_guest_ram_bytes(),
        items.join(","),
        saving.join(","),
        crate::vm_snapshot_store::load_percent().map_or("null".into(), |percent| percent.to_string()),
        only_in_ram(),
        store,
    )
}

/// Captures the full architectural state of one running AMD SVM vCPU from its VMCB save area
/// and host-saved [`GuestRegs`]/[`XsaveState`]. Sets `rip = next_pc` and `rax = resume_rax` so
/// restored CoW clones resume immediately after `HC_SNAPSHOT_READY` with `rax = 1`.
pub(crate) unsafe fn capture_vcpu_from_vmcb(
    v: u64,
    regs: &GuestRegs,
    guest_fx: &XsaveState,
    guest_xcr0: u64,
    next_pc: u64,
    resume_rax: u64,
) -> VcpuSnapshot {
    unsafe {
        capture_vcpu_from_vmcb_id(0, v, regs, guest_fx, guest_xcr0, next_pc, resume_rax)
    }
}

pub(crate) unsafe fn capture_vcpu_from_vmcb_id(
    vcpu_id: u8,
    v: u64,
    regs: &GuestRegs,
    guest_fx: &XsaveState,
    guest_xcr0: u64,
    next_pc: u64,
    resume_rax: u64,
) -> VcpuSnapshot {
    unsafe {
        VcpuSnapshot {
            vcpu_id,
            rax: resume_rax,
            rbx: regs.rbx,
            rcx: regs.rcx,
            rdx: regs.rdx,
            rsi: regs.rsi,
            rdi: regs.rdi,
            rbp: regs.rbp,
            rsp: rd_u64(v, SAVE_RSP),
            r8: regs.r8,
            r9: regs.r9,
            r10: regs.r10,
            r11: regs.r11,
            r12: regs.r12,
            r13: regs.r13,
            r14: regs.r14,
            r15: regs.r15,
            rip: next_pc,
            rflags: rd_u64(v, SAVE_RFLAGS),
            cr0: rd_u64(v, SAVE_CR0),
            cr2: rd_u64(v, SAVE_CR2),
            cr3: rd_u64(v, SAVE_CR3),
            cr4: rd_u64(v, SAVE_CR4),
            efer: rd_u64(v, SAVE_EFER),
            g_pat: rd_u64(v, SAVE_G_PAT),
            star: rd_u64(v, SAVE_STAR),
            lstar: rd_u64(v, SAVE_LSTAR),
            cstar: rd_u64(v, SAVE_CSTAR),
            sfmask: rd_u64(v, SAVE_SFMASK),
            kernel_gs_base: rd_u64(v, SAVE_KERNEL_GS_BASE),
            dr6: rd_u64(v, SAVE_DR6),
            dr7: rd_u64(v, SAVE_DR7),
            es: read_seg(v, SAVE_ES),
            cs: read_seg(v, SAVE_CS),
            ss: read_seg(v, SAVE_SS),
            ds: read_seg(v, SAVE_DS),
            fs: read_seg(v, SAVE_FS),
            gs: read_seg(v, SAVE_GS),
            gdtr: read_seg(v, SAVE_GDTR),
            idtr: read_seg(v, SAVE_IDTR),
            ldtr: read_seg(v, SAVE_LDTR),
            tr: read_seg(v, SAVE_TR),
            xcr0: guest_xcr0,
            xsave: guest_fx.as_bytes().to_vec(),
        }
    }
}

pub(crate) unsafe fn restore_vcpu_to_vmcb(v: u64, vc: &VcpuSnapshot, regs: &mut GuestRegs) {
    regs.rbx = vc.rbx;
    regs.rcx = vc.rcx;
    regs.rdx = vc.rdx;
    regs.rsi = vc.rsi;
    regs.rdi = vc.rdi;
    regs.rbp = vc.rbp;
    regs.r8 = vc.r8;
    regs.r9 = vc.r9;
    regs.r10 = vc.r10;
    regs.r11 = vc.r11;
    regs.r12 = vc.r12;
    regs.r13 = vc.r13;
    regs.r14 = vc.r14;
    regs.r15 = vc.r15;
    let cpl = ((vc.cs.attrib >> 5) & 3) as u8;
    unsafe {
        write_seg(v, SAVE_ES, vc.es.selector, vc.es.attrib, vc.es.limit, vc.es.base);
        write_seg(v, SAVE_CS, vc.cs.selector, vc.cs.attrib, vc.cs.limit, vc.cs.base);
        write_seg(v, SAVE_SS, vc.ss.selector, vc.ss.attrib, vc.ss.limit, vc.ss.base);
        write_seg(v, SAVE_DS, vc.ds.selector, vc.ds.attrib, vc.ds.limit, vc.ds.base);
        write_seg(v, SAVE_FS, vc.fs.selector, vc.fs.attrib, vc.fs.limit, vc.fs.base);
        write_seg(v, SAVE_GS, vc.gs.selector, vc.gs.attrib, vc.gs.limit, vc.gs.base);
        write_seg(v, SAVE_GDTR, vc.gdtr.selector, vc.gdtr.attrib, vc.gdtr.limit, vc.gdtr.base);
        write_seg(v, SAVE_IDTR, vc.idtr.selector, vc.idtr.attrib, vc.idtr.limit, vc.idtr.base);
        write_seg(v, SAVE_LDTR, vc.ldtr.selector, vc.ldtr.attrib, vc.ldtr.limit, vc.ldtr.base);
        write_seg(v, SAVE_TR, vc.tr.selector, vc.tr.attrib, vc.tr.limit, vc.tr.base);
        wr_u8(v, SAVE_CPL, cpl);
        wr_u64(v, SAVE_EFER, vc.efer | EFER_SVME);
        wr_u64(v, SAVE_CR4, vc.cr4);
        wr_u64(v, SAVE_CR3, vc.cr3);
        wr_u64(v, SAVE_CR0, vc.cr0);
        wr_u64(v, SAVE_CR2, vc.cr2);
        wr_u64(v, SAVE_DR7, vc.dr7);
        wr_u64(v, SAVE_DR6, vc.dr6);
        wr_u64(v, SAVE_RFLAGS, vc.rflags);
        wr_u64(v, SAVE_RIP, vc.rip);
        wr_u64(v, SAVE_RSP, vc.rsp);
        wr_u64(v, SAVE_RAX, vc.rax);
        wr_u64(v, SAVE_G_PAT, vc.g_pat);
        wr_u64(v, SAVE_STAR, vc.star);
        wr_u64(v, SAVE_LSTAR, vc.lstar);
        wr_u64(v, SAVE_CSTAR, vc.cstar);
        wr_u64(v, SAVE_SFMASK, vc.sfmask);
        wr_u64(v, SAVE_KERNEL_GS_BASE, vc.kernel_gs_base);
    }
}

/// Restores VMCB, GPRs, XSAVE/FXSAVE state, and guest `XCR0` from `vc`.
pub(crate) unsafe fn restore_vcpu_to_vmcb_full(
    v: u64,
    vc: &VcpuSnapshot,
    regs: &mut GuestRegs,
    guest_fx: &mut XsaveState,
    guest_xcr0: &mut u64,
) {
    unsafe { restore_vcpu_to_vmcb(v, vc, regs) };
    if !vc.xsave.is_empty() {
        guest_fx.load_bytes(&vc.xsave);
    }
    *guest_xcr0 = vc.xcr0.max(1);
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Constructs a per-clone [`SnapshotCookie`] seeded with live UTC epoch seconds and fresh
/// 256-bit entropy so every CoW clone gets unique TLS/UUID/machine-id state and target URL/file.
pub(crate) fn make_fresh_cookie(
    restore_gen: u64,
    open_url: &str,
    open_file: &str,
) -> SnapshotCookie {
    let rtc = crate::power::rtc_utc();
    let epoch_secs = crate::openai::rtc_to_unix_secs(
        rtc.year,
        rtc.month,
        rtc.day,
        rtc.hour,
        rtc.minute,
        rtc.second,
    );
    let tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let mut seed = tsc
        ^ restore_gen.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ epoch_secs.wrapping_shl(17);
    let rng64 = [
        splitmix64(&mut seed),
        splitmix64(&mut seed),
        splitmix64(&mut seed),
        splitmix64(&mut seed),
    ];
    SnapshotCookie {
        flags: 0,
        restore_gen,
        epoch_secs,
        rng64,
        launch_program: String::new(),
        launch_home: String::new(),
        launch_flags: String::new(),
        open_url: String::from(open_url),
        open_file: String::from(open_file),
        launch_mounts: String::new(),
        launch_share_group: String::new(),
        zone: Some(crate::local_time::zone()),
    }
}

/// Launch payload injected into a generic `base:{image}` warm container snapshot on restore.
pub(crate) struct BaseLaunchSpec<'a> {
    pub program: &'a str,
    pub home_mode: &'a str,
    pub flags: &'a str,
    pub mounts: &'a str,
    pub share_group: &'a str,
    pub open_url: &'a str,
    pub open_file: &'a str,
}

/// Constructs a per-clone [`SnapshotCookie`] targeting a generic `base:{image}` warm container
/// snapshot, injecting the concrete app program, home mode, capability flags, host mounts, and
/// optional shared zygote group on restore.
pub(crate) fn make_base_launch_cookie(
    restore_gen: u64,
    spec: &BaseLaunchSpec<'_>,
) -> SnapshotCookie {
    let mut c = make_fresh_cookie(restore_gen, spec.open_url, spec.open_file);
    c.launch_program = String::from(spec.program);
    c.launch_home = String::from(spec.home_mode);
    c.launch_flags = String::from(spec.flags);
    c.launch_mounts = String::from(spec.mounts);
    c.launch_share_group = String::from(spec.share_group);
    c
}

/// Privatizes the 2 MiB CoW chunk containing `cookie_gpa` and writes the encoded v1 (1024 B) or
/// v2 (2048 B) `CRNSCKY1` cookie matching `guest_cookie_version` into the clone's private RAM.
pub(crate) fn inject_cookie(
    npt: &mut NptTable,
    mem_table: &GuestMemTable,
    sparse_vm_id: Option<SparseVmId>,
    cookie_gpa: u64,
    guest_cookie_version: u32,
    cookie: &SnapshotCookie,
    flush_tlb: impl FnMut(),
) -> Result<(), String> {
    if cookie_gpa == 0 {
        return Ok(());
    }
    let encoded = cookie
        .encode_for_version(guest_cookie_version)
        .map_err(|e| format!("encode snapshot cookie failed: {e}"))?;
    npt.ensure_ram_range_writable_with(
        cookie_gpa,
        encoded.len(),
        || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
        flush_tlb,
    )?;
    if !unsafe { mem_table.write_bytes(cookie_gpa, &encoded) } {
        return Err(format!("failed to inject snapshot cookie at GPA {cookie_gpa:#x}"));
    }
    Ok(())
}

struct CloneRunReport {
    fork_us: u64,
    run_us: u64,
    exit_code: u64,
    guest_eax: u32,
    expected_eax: u32,
    cow_faults: u64,
    demand_faults: u64,
    mutated_word: u32,
    snapshot_word_intact: bool,
    ok: bool,
}

fn pattern_word(chunk_idx: usize, page_in_chunk: usize, slot: u32) -> u32 {
    let base = ((chunk_idx as u32) << 16) ^ ((page_in_chunk as u32) << 4) ^ slot;
    base.wrapping_mul(0x9E37_79B1).wrapping_add(0xC4A0_0001)
}

fn expected_checksum(mutated_chunk: Option<usize>, mutated_val: u32) -> u32 {
    let mut eax = 0u32;
    for chunk_idx in 1..16usize {
        for page in 0..512usize {
            let w0 = if mutated_chunk == Some(chunk_idx) && page == 0 {
                mutated_val
            } else {
                pattern_word(chunk_idx, page, 0)
            };
            let w1 = pattern_word(chunk_idx, page, 1);
            eax ^= w0;
            eax = eax.rotate_left(5);
            eax = eax.wrapping_add(w1);
        }
    }
    eax
}

/// Runs a live bare-metal AMD SVM hardware Copy-on-Write VM snapshot proof:
/// 1. Populates a 64 MiB sparse guest (16 chunks = 32 MiB active) with a 32-bit flat guest
///    program + deterministic pattern across 7,680 4 KiB pages.
/// 2. Captures a SHA-256-verified `CRANSNP1` [`LiveVmSnapshot`] (32 MiB immutable frames).
/// 3. Forks **3 isolated CoW clones** (`CRANSNP1` decode + read-only 2 MiB NPT leaves):
///    - Clone 1 writes `0xCAFE_BABE` into Chunk 2 (`0x0040_0000`) -> 1 hardware CoW NPF.
///    - Clone 2 writes `0xDEAD_BEEF` into Chunk 3 (`0x0060_0000`) -> 1 hardware CoW NPF,
///      must NOT observe Clone 1's write.
///    - Clone 3 reads all 30 MiB with ZERO writes -> 0 CoW NPFs, 0 private frames allocated,
///      exact original checksum across all 7,680 pages.
/// 4. Drops all 3 clones and verifies every private CoW frame is returned to `FramePool`.
pub fn run_cow_snapshot_hardware_bench(keep_snapshot: bool) -> Result<String, String> {
    if BENCH_BUSY.swap(true, Ordering::AcqRel) {
        return Err(String::from("VM snapshot benchmark already running"));
    }
    struct BusyReset;
    impl Drop for BusyReset {
        fn drop(&mut self) {
            BENCH_BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = BusyReset;

    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);
    let tsc_to_us = |dt: u64| -> u64 { ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64 };

    // Remove any stale benchmark snapshot first so `sparse_before` is clean.
    let _ = delete_snapshot("bench-cow-32m");
    let sparse_before = mem::sparse_guest_ram_bytes();

    // 32-bit flat protected-mode guest at GPA 0x1000:
    //   test edi, edi        (85 FF)
    //   jz +2                (74 02)
    //   mov [edi], edx       (89 17)         <- triggers hardware AMD NPT CoW write NPF!
    //   xor eax, eax         (31 C0)
    // loop:
    //   xor eax, [esi]       (33 06)
    //   rol eax, 5           (C1 C0 05)
    //   add eax, [esi+4]     (03 46 04)
    //   add esi, 4096        (81 C6 00 10 00 00)
    //   dec ecx              (49)
    //   jnz loop             (75 EF)
    //   vmmcall              (0F 01 D9)
    //   hlt                  (F4)
    const GUEST_CODE_32: [u8; 29] = [
        0x85, 0xFF, 0x74, 0x02, 0x89, 0x17, 0x31, 0xC0, 0x33, 0x06, 0xC1, 0xC0, 0x05, 0x03, 0x46,
        0x04, 0x81, 0xC6, 0x00, 0x10, 0x00, 0x00, 0x49, 0x75, 0xEF, 0x0F, 0x01, 0xD9, 0xF4,
    ];

    const GUEST_RAM_BYTES: usize = 64 * 1024 * 1024;
    const ACTIVE_CHUNKS: usize = 16; // 32 MiB active out of 64 MiB guest RAM

    let src_vm_id = mem::next_sparse_vm_id();
    struct SparseGuard(SparseVmId);
    impl Drop for SparseGuard {
        fn drop(&mut self) {
            let _ = mem::release_all_sparse_guest_frames(self.0);
        }
    }
    let src_guard = SparseGuard(src_vm_id);
    let src_npt = NptTable::new_guest_ram_sparse(
        GUEST_RAM_BYTES,
        ACTIVE_CHUNKS * (PAGE_2M as usize),
        || mem::alloc_sparse_guest_frame(src_vm_id),
    )?;
    let src_mem = src_npt.mem_table();
    unsafe {
        let _ = src_mem.write_bytes(0x1000, &GUEST_CODE_32);
        for chunk_idx in 1..ACTIVE_CHUNKS {
            let chunk_gpa = (chunk_idx as u64) * PAGE_2M;
            for page in 0..512usize {
                let p_gpa = chunk_gpa + (page as u64) * 4096;
                let w0 = pattern_word(chunk_idx, page, 0);
                let w1 = pattern_word(chunk_idx, page, 1);
                let _ = src_mem.write_bytes(p_gpa, &w0.to_le_bytes());
                let _ = src_mem.write_bytes(p_gpa + 4, &w1.to_le_bytes());
            }
        }
    }

    let code_seg = SegmentSnapshot {
        selector: 0x08,
        attrib: 0x0C9B,
        limit: 0xFFFF_FFFF,
        base: 0,
    };
    let data_seg = SegmentSnapshot {
        selector: 0x10,
        attrib: 0x0C93,
        limit: 0xFFFF_FFFF,
        base: 0,
    };
    let table_seg = SegmentSnapshot {
        selector: 0,
        attrib: 0,
        limit: 0xFFFF,
        base: 0,
    };
    let base_vcpu = VcpuSnapshot {
        vcpu_id: 0,
        rsi: PAGE_2M,
        rcx: ((ACTIVE_CHUNKS - 1) * 512) as u64,
        rip: 0x1000,
        rsp: 0x8000,
        rflags: 0x0002,
        cr0: 0x0011, // PE=1, ET=1 (32-bit flat protected mode, PG=0)
        efer: EFER_SVME,
        g_pat: 0x0007_0406_0007_0406,
        dr6: 0xFFFF_0FF0,
        dr7: 0x0400,
        es: data_seg,
        cs: code_seg,
        ss: data_seg,
        ds: data_seg,
        fs: data_seg,
        gs: data_seg,
        gdtr: table_seg,
        idtr: table_seg,
        ..VcpuSnapshot::default()
    };

    let t_cap0 = unsafe { core::arch::x86_64::_rdtsc() };
    let snap = LiveVmSnapshot::capture_from_npt(
        "bench-cow-32m",
        &src_npt,
        tsc_hz,
        vec![base_vcpu],
        DeviceSnapshot::default(),
    )?;
    let capture_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_cap0));

    // Free source VM frames completely — proving clones depend ONLY on the immutable snapshot.
    drop(src_npt);
    drop(src_guard);

    let run_clone = |asid: u32,
                     target_chunk: Option<usize>,
                     write_val: u32|
     -> Result<CloneRunReport, String> {
        let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
        let (mut npt, clone_vm_id) = snap.fork_cow_npt()?;
        let _clone_guard = SparseGuard(clone_vm_id);
        let fork_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0));

        let target_gpa = target_chunk.map_or(0u64, |c| (c as u64) * PAGE_2M);
        let orig_snap_word = target_chunk.map(|c| pattern_word(c, 0, 0)).unwrap_or(0);
        let mut regs = GuestRegs::default();
        let v = pages.vmcb_pa;

        let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
        unsafe {
            core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
            core::ptr::write_bytes(v as *mut u8, 0, 4096);
            wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, (1 << 8) | (1 << 13) | (1 << 14));
            wr_u32(v, VMCB_INTERCEPT_MISC1, (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31));
            wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1));
            let safe_asid = asid.min(caps.nasid.saturating_sub(1)).max(1);
            wr_u32(v, VMCB_GUEST_ASID, safe_asid);
            wr_u8(v, VMCB_TLB_CONTROL, 1);
            wr_u64(v, VMCB_NP_ENABLE, 1);
            wr_u64(v, VMCB_N_CR3, npt.root_pa());
            restore_vcpu_to_vmcb(v, &snap.manifest.vcpus[0], &mut regs);
            regs.rdi = target_gpa;
            regs.rdx = write_val as u64;
        }

        let mut host_fx = XsaveState::reset_default();
        let mut guest_fx = XsaveState::reset_default();
        let orig_efer = unsafe { rdmsr(MSR_EFER) };
        unsafe {
            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
            wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        }

        let mut exit_code = 0u64;
        for _ in 0..128u32 {
            unsafe {
                execute_vmrun_regs(v, pages.host_vmcb_pa, &mut regs, &mut host_fx, &mut guest_fx);
                wr_u8(v, VMCB_TLB_CONTROL, 0);
            }
            exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
            let exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
            let exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
            match exit_code {
                VMEXIT_INTR | VMEXIT_NMI => continue,
                VMEXIT_NPF => {
                    if (exit_info1 & 0x03) == 0x03 && npt.is_cow_gpa(exit_info2) {
                        let flush_ctrl = if caps.flush_by_asid { 3u8 } else { 1u8 };
                        let handled = npt.fault_cow_write_with(
                            exit_info2,
                            || mem::alloc_sparse_guest_frame(clone_vm_id),
                            || unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) },
                        )?;
                        if handled {
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }

        unsafe {
            wrmsr(MSR_VM_HSAVE_PA, 0);
            wrmsr(MSR_EFER, orig_efer);
        }
        let run_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0));
        let guest_eax = unsafe { rd_u64(v, SAVE_RAX) } as u32;
        let cow_faults = npt.cow_fault_count();
        let demand_faults = npt.demand_fault_count();
        snap.record_cow_faults(cow_faults);

        let expected_eax = expected_checksum(target_chunk, write_val);
        let mutated_word = if let Some(c) = target_chunk {
            let mut b = [0u8; 4];
            let _ = unsafe { npt.mem_table().read_bytes((c as u64) * PAGE_2M, &mut b) };
            u32::from_le_bytes(b)
        } else {
            0
        };
        let snapshot_word_intact = if let Some(c) = target_chunk {
            snap.chunk_frames
                .iter()
                .find(|&&(idx, _)| idx == c)
                .is_some_and(|&(_, ro_hpa)| {
                    let w = unsafe { *(ro_hpa as *const u32) };
                    w == orig_snap_word
                })
        } else {
            true
        };
        let expected_cow = if target_chunk.is_some() { 1 } else { 0 };
        let ok = exit_code == VMEXIT_VMMCALL
            && guest_eax == expected_eax
            && cow_faults == expected_cow
            && demand_faults == 0
            && snapshot_word_intact
            && (target_chunk.is_none() || mutated_word == write_val);

        Ok(CloneRunReport {
            fork_us,
            run_us,
            exit_code,
            guest_eax,
            expected_eax,
            cow_faults,
            demand_faults,
            mutated_word,
            snapshot_word_intact,
            ok,
        })
    };

    let c1 = run_clone(2, Some(2), 0xCAFE_BABE)?;
    let c2 = run_clone(3, Some(3), 0xDEAD_BEEF)?;
    let c3 = run_clone(4, None, 0)?;
    let parallel_cow = verify_parallel_cow_races(&snap)?;

    let sparse_with_snap = mem::sparse_guest_ram_bytes();
    let expected_snap_bytes = ACTIVE_CHUNKS * (PAGE_2M as usize);
    let snap_frames_exact = sparse_with_snap == sparse_before + expected_snap_bytes;

    let manifest_bytes = snap.manifest_bytes;
    let chunks = snap.chunk_frames.len();
    if keep_snapshot {
        insert_snapshot(snap);
    } else {
        drop(snap);
    }
    let sparse_after = mem::sparse_guest_ram_bytes();
    let cleanup_exact = if keep_snapshot {
        sparse_after == sparse_before + expected_snap_bytes
    } else {
        sparse_after == sparse_before
    };
    let all_ok = c1.ok && c2.ok && c3.ok && parallel_cow.ok && snap_frames_exact && cleanup_exact;

    Ok(format!(
        "{{\"ok\":{},\"snapshot\":\"bench-cow-32m\",\"ram_mib\":64,\"active_mib\":32,\"chunks\":{},\"manifest_bytes\":{},\"capture_us\":{},\"flush_by_asid\":{},\"sparse_before_bytes\":{},\"sparse_with_snap_bytes\":{},\"sparse_after_bytes\":{},\"snap_frames_exact\":{},\"cleanup_exact\":{},\"parallel_cow\":{{\"workers\":{},\"barrier_timeouts\":{},\"diff_ok\":{},\"same_cow_wins\":{},\"same_cow_losses\":{},\"same_cow_exact_frame\":{},\"span_detected\":{},\"span_cleared\":{},\"span_private_kept\":{},\"same_demand_wins\":{},\"same_demand_losses\":{},\"same_demand_exact_frame\":{},\"cleanup_exact\":{},\"ok\":{}}},\"clones\":[{{\"id\":1,\"write_chunk\":2,\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}},{{\"id\":2,\"write_chunk\":3,\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}},{{\"id\":3,\"write_chunk\":null,\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}}]}}\n",
        all_ok,
        chunks,
        manifest_bytes,
        capture_us,
        caps.flush_by_asid,
        sparse_before,
        sparse_with_snap,
        sparse_after,
        snap_frames_exact,
        cleanup_exact,
        parallel_cow.workers,
        parallel_cow.barrier_timeouts,
        parallel_cow.diff_ok,
        parallel_cow.same_cow_wins,
        parallel_cow.same_cow_losses,
        parallel_cow.same_cow_exact_frame,
        parallel_cow.span_detected,
        parallel_cow.span_cleared,
        parallel_cow.span_private_kept,
        parallel_cow.same_demand_wins,
        parallel_cow.same_demand_losses,
        parallel_cow.same_demand_exact_frame,
        parallel_cow.cleanup_exact,
        parallel_cow.ok,
        c1.fork_us,
        c1.run_us,
        c1.exit_code,
        c1.guest_eax,
        c1.expected_eax,
        c1.cow_faults,
        c1.demand_faults,
        c1.mutated_word,
        c1.snapshot_word_intact,
        c1.ok,
        c2.fork_us,
        c2.run_us,
        c2.exit_code,
        c2.guest_eax,
        c2.expected_eax,
        c2.cow_faults,
        c2.demand_faults,
        c2.mutated_word,
        c2.snapshot_word_intact,
        c2.ok,
        c3.fork_us,
        c3.run_us,
        c3.exit_code,
        c3.guest_eax,
        c3.expected_eax,
        c3.cow_faults,
        c3.demand_faults,
        c3.mutated_word,
        c3.snapshot_word_intact,
        c3.ok,
    ))
}

struct ParallelCowReport {
    workers: usize,
    barrier_timeouts: u64,
    diff_ok: bool,
    same_cow_wins: u64,
    same_cow_losses: u64,
    same_cow_exact_frame: bool,
    span_detected: bool,
    span_cleared: bool,
    span_private_kept: bool,
    same_demand_wins: u64,
    same_demand_losses: u64,
    same_demand_exact_frame: bool,
    cleanup_exact: bool,
    ok: bool,
}

/// Exercises concurrent unlocked 2 MiB CoW & demand-RAM commits plus lock-free `any_in_range_mapped`
/// across physical cores: (1) distinct chunks in parallel, (2) simultaneous race on the same CoW
/// chunk returning losing frames with exactly one extra allocated 2 MiB frame, (3) a write spanning
/// a private chunk and a still-shared CoW chunk, and (4) simultaneous race on an unmapped demand chunk.
fn verify_parallel_cow_races(snap: &LiveVmSnapshot) -> Result<ParallelCowReport, String> {
    struct SparseGuard(SparseVmId);
    impl Drop for SparseGuard {
        fn drop(&mut self) {
            let _ = mem::release_all_sparse_guest_frames(self.0);
        }
    }

    let base_bytes = mem::sparse_guest_ram_bytes();
    let (npt_raw, clone_vm_id) = snap.fork_cow_npt()?;
    let guard = SparseGuard(clone_vm_id);
    let mem_table = npt_raw.mem_table();
    let cow_bm = npt_raw
        .cow_bitmap()
        .ok_or_else(|| String::from("CoW fork missing cow_bitmap"))?;
    let demand_bm = npt_raw
        .demand_bitmap()
        .ok_or_else(|| String::from("CoW fork missing demand_bitmap"))?;
    let npt = SpinMutex::new(npt_raw);
    let barrier_timeouts = AtomicU64::new(0);

    let wait_barrier = |arrived: &AtomicU64, target: u64| {
        arrived.fetch_add(1, Ordering::AcqRel);
        if target <= 1 {
            return;
        }
        let deadline = crate::cpu::now_nanos().saturating_add(500_000_000);
        while arrived.load(Ordering::Acquire) < target {
            if crate::cpu::now_nanos() >= deadline {
                barrier_timeouts.fetch_add(1, Ordering::Relaxed);
                return;
            }
            core::hint::spin_loop();
        }
    };

    // 1. Two writes to distinct CoW chunks (4 and 5) copied outside `npt.lock()`.
    let diff_wins = AtomicU64::new(0);
    let diff_errs = AtomicU64::new(0);
    let diff_bar = AtomicU64::new(0);
    let diff_workers = AtomicU64::new(0);
    let copy_and_commit_cow = |chunk_idx: usize, bar: Option<(&AtomicU64, u64)>| -> Result<bool, ()> {
        let gpa = (chunk_idx as u64) * PAGE_2M;
        let prep = (|| -> Result<u64, ()> {
            let src_hpa = npt.lock().cow_source_hpa(gpa).ok_or(())?;
            let dst_hpa = mem::alloc_sparse_guest_frame(clone_vm_id).ok_or(())?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src_hpa as *const u8,
                    dst_hpa as *mut u8,
                    PAGE_2M as usize,
                );
            }
            Ok(dst_hpa)
        })();
        if let Some((b, target)) = bar {
            wait_barrier(b, target);
        }
        let dst_hpa = prep?;
        let res = npt.lock().commit_cow_frame(gpa, dst_hpa, || {});
        match res {
            Ok(true) => Ok(true),
            Ok(false) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Ok(false)
            }
            Err(_) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Err(())
            }
        }
    };
    crate::smp::parallel_run(2, &|wid, total| {
        diff_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match copy_and_commit_cow(4 + wid, Some((&diff_bar, total as u64))) {
                Ok(true) => {
                    diff_wins.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    diff_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            for c in [4usize, 5usize] {
                match copy_and_commit_cow(c, None) {
                    Ok(true) => {
                        diff_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        diff_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let diff_bytes = mem::sparse_guest_ram_bytes();
    let snap4_hpa = snap.chunk_frames.iter().find(|&&(i, _)| i == 4).map(|&(_, h)| h);
    let snap5_hpa = snap.chunk_frames.iter().find(|&&(i, _)| i == 5).map(|&(_, h)| h);
    let diff_ok = diff_wins.load(Ordering::Relaxed) == 2
        && diff_errs.load(Ordering::Relaxed) == 0
        && diff_bytes == base_bytes + 2 * (PAGE_2M as usize)
        && npt.lock().cow_fault_count() == 2
        && !cow_bm.any_in_range_mapped(4 * PAGE_2M, 2 * (PAGE_2M as usize))
        && mem_table.chunk_hpa(4) != snap4_hpa
        && mem_table.chunk_hpa(5) != snap5_hpa;

    // 2. Simultaneous race on the SAME CoW chunk (6): losing copy returns its frame; net +1 frame.
    let same_cow_wins = AtomicU64::new(0);
    let same_cow_losses = AtomicU64::new(0);
    let same_cow_errs = AtomicU64::new(0);
    let same_cow_bar = AtomicU64::new(0);
    let same_cow_workers = AtomicU64::new(0);
    crate::smp::parallel_run(2, &|_, total| {
        same_cow_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match copy_and_commit_cow(6, Some((&same_cow_bar, total as u64))) {
                Ok(true) => {
                    same_cow_wins.fetch_add(1, Ordering::Relaxed);
                }
                Ok(false) => {
                    same_cow_losses.fetch_add(1, Ordering::Relaxed);
                }
                Err(()) => {
                    same_cow_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            let gpa = 6 * PAGE_2M;
            let Some(src_hpa) = npt.lock().cow_source_hpa(gpa) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d0) = mem::alloc_sparse_guest_frame(clone_vm_id) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d1) = mem::alloc_sparse_guest_frame(clone_vm_id) else {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, d0);
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(src_hpa as *const u8, d0 as *mut u8, PAGE_2M as usize);
                core::ptr::copy_nonoverlapping(src_hpa as *const u8, d1 as *mut u8, PAGE_2M as usize);
            }
            for d in [d0, d1] {
                match npt.lock().commit_cow_frame(gpa, d, || {}) {
                    Ok(true) => {
                        same_cow_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        let _ = mem::free_sparse_guest_frame(clone_vm_id, d);
                        same_cow_losses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        let _ = mem::free_sparse_guest_frame(clone_vm_id, d);
                        same_cow_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let after_same_cow = mem::sparse_guest_ram_bytes();
    let same_cow_w = same_cow_wins.load(Ordering::Relaxed);
    let same_cow_l = same_cow_losses.load(Ordering::Relaxed);
    let same_cow_exact_frame = same_cow_w == 1
        && same_cow_l == 1
        && same_cow_errs.load(Ordering::Relaxed) == 0
        && after_same_cow == base_bytes + 3 * (PAGE_2M as usize)
        && npt.lock().cow_fault_count() == 3
        && !cow_bm.any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize);

    // 3. Write spanning private chunk 6 and still-shared CoW chunk 7 exercises `any_in_range_mapped`.
    let span_gpa = 7 * PAGE_2M - 16;
    let span_len = 32usize;
    let chunk6_before = mem_table.chunk_hpa(6);
    let span_detected = !cow_bm.any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize)
        && cow_bm.any_in_range_mapped(span_gpa, span_len);
    let mut span_upgraded = false;
    npt.lock().ensure_ram_range_writable_with(
        span_gpa,
        span_len,
        || mem::alloc_sparse_guest_frame(clone_vm_id),
        || {
            span_upgraded = true;
        },
    )?;
    let after_span = mem::sparse_guest_ram_bytes();
    let span_cleared = span_upgraded
        && !cow_bm.any_in_range_mapped(span_gpa, span_len)
        && npt.lock().cow_fault_count() == 4
        && after_span == base_bytes + 4 * (PAGE_2M as usize);
    let span_private_kept = mem_table.chunk_hpa(6) == chunk6_before;

    // 4. Simultaneous race on the SAME unmapped sparse demand chunk (16): net +1 frame.
    let same_dem_wins = AtomicU64::new(0);
    let same_dem_losses = AtomicU64::new(0);
    let same_dem_errs = AtomicU64::new(0);
    let same_dem_bar = AtomicU64::new(0);
    let same_dem_workers = AtomicU64::new(0);
    let dem_gpa = 16 * PAGE_2M;
    let zero_and_commit_demand = |bar: Option<(&AtomicU64, u64)>| -> Result<bool, ()> {
        let prep = (|| -> Result<u64, ()> {
            let dst_hpa = mem::alloc_sparse_guest_frame(clone_vm_id).ok_or(())?;
            unsafe {
                crate::npt::zero_page_2m(dst_hpa);
            }
            Ok(dst_hpa)
        })();
        if let Some((b, target)) = bar {
            wait_barrier(b, target);
        }
        let dst_hpa = prep?;
        match npt.lock().commit_demand_frame(dem_gpa, dst_hpa) {
            Ok(true) => Ok(true),
            Ok(false) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Ok(false)
            }
            Err(_) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Err(())
            }
        }
    };
    crate::smp::parallel_run(2, &|_, total| {
        same_dem_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match zero_and_commit_demand(Some((&same_dem_bar, total as u64))) {
                Ok(true) => {
                    same_dem_wins.fetch_add(1, Ordering::Relaxed);
                }
                Ok(false) => {
                    same_dem_losses.fetch_add(1, Ordering::Relaxed);
                }
                Err(()) => {
                    same_dem_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            for _ in 0..2 {
                match zero_and_commit_demand(None) {
                    Ok(true) => {
                        same_dem_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        same_dem_losses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(()) => {
                        same_dem_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let after_same_dem = mem::sparse_guest_ram_bytes();
    let same_dem_w = same_dem_wins.load(Ordering::Relaxed);
    let same_dem_l = same_dem_losses.load(Ordering::Relaxed);
    let same_demand_exact_frame = same_dem_w == 1
        && same_dem_l == 1
        && same_dem_errs.load(Ordering::Relaxed) == 0
        && after_same_dem == base_bytes + 5 * (PAGE_2M as usize)
        && npt.lock().demand_fault_count() == 1
        && demand_bm.is_range_mapped(dem_gpa, PAGE_2M as usize);

    drop(npt);
    drop(guard);
    let cleanup_exact = mem::sparse_guest_ram_bytes() == base_bytes;
    let workers = diff_workers
        .load(Ordering::Relaxed)
        .min(same_cow_workers.load(Ordering::Relaxed))
        .min(same_dem_workers.load(Ordering::Relaxed)) as usize;
    let timeouts = barrier_timeouts.load(Ordering::Relaxed);
    let ok = timeouts == 0
        && diff_ok
        && same_cow_exact_frame
        && span_detected
        && span_cleared
        && span_private_kept
        && same_demand_exact_frame
        && cleanup_exact;
    Ok(ParallelCowReport {
        workers,
        barrier_timeouts: timeouts,
        diff_ok,
        same_cow_wins: same_cow_w,
        same_cow_losses: same_cow_l,
        same_cow_exact_frame,
        span_detected,
        span_cleared,
        span_private_kept,
        same_demand_wins: same_dem_w,
        same_demand_losses: same_dem_l,
        same_demand_exact_frame,
        cleanup_exact,
        ok,
    })
}
