//! Persistent extent-mapped NVMe store (`vol0:/cranos/snapshots.img`) for `CRANDSK2` live VM
//! snapshots across cold power-off reboots.
//!
//! Uses verified non-sparse ext4 extents directly over raw NVMe block I/O without ever mutating
//! host ext4 metadata (same safety contract as `guest_volume.rs`). Metadata lives in two
//! alternating 4 KiB `CRANIDX1` SHA-256-verified header banks at offsets `0` and `4096`; snapshot
//! payloads occupy 2 MiB-aligned spans starting at `2 MiB`.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, DiskSnapshotHeader, MAX_SNAPSHOT_STORE_SLOTS, SNAPSHOT_STORE_INDEX_BYTES,
    SnapshotManifest, SnapshotPrefetch, SnapshotStoreIndex, SnapshotStoreSlot, cache_name,
    decode_disk_header, decode_store_index, encode_disk_header, encode_store_index, sha256_chunk,
};

use crate::ext4;
use crate::mem;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

const STORE_FILE_PATH: &str = "vol0:/cranos/snapshots.img";
const MIN_STORE_BYTES: u64 = 64 * 1024 * 1024;
const BANK_A_OFF: u64 = 0;
const BANK_B_OFF: u64 = SNAPSHOT_STORE_INDEX_BYTES as u64;
const PREFETCH_CHUNKS_PER_TICK: usize = 4;
const MAX_PREFETCH_RAM_MIB: u64 = 2048;

struct PrefetchState {
    app_key: String,
    slot: SnapshotStoreSlot,
    hdr: Option<DiskSnapshotHeader>,
    guest_ram_bytes: usize,
    sparse_vm_id: SparseVmId,
    chunk_frames: Vec<(usize, u64)>,
    next_chunk: usize,
    started_ns: u64,
    committed: bool,
}

impl Drop for PrefetchState {
    fn drop(&mut self) {
        if !self.committed {
            let _ = mem::release_all_sparse_guest_frames(self.sparse_vm_id);
        }
    }
}

struct StoreBacking {
    disk: nvme::OpenDisk,
    capacity: u64,
    extents: Vec<PhysicalExtent>,
    index: SnapshotStoreIndex,
    prefetch: SnapshotPrefetch,
    legacy_claim: Option<(usize, u64, u64)>,
}

static STORE: SpinMutex<Option<StoreBacking>> = SpinMutex::new(None);
static PROBED: AtomicBool = AtomicBool::new(false);
static PREFETCH: SpinMutex<Option<PrefetchState>> = SpinMutex::new(None);
static PREFETCH_DONE: AtomicBool = AtomicBool::new(false);
static PREFETCH_BYTES_USED: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

impl StoreBacking {
    fn translate_slices(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        let end = offset.checked_add(len as u64)?;
        if end > self.capacity {
            return None;
        }
        let mut out = Vec::new();
        let mut cur = offset;
        let mut rem = len;
        let mut idx = self.extents.partition_point(|e| e.log_start.saturating_add(e.len) <= cur);
        while rem > 0 {
            let ext = self.extents.get(idx)?;
            if cur < ext.log_start || cur >= ext.log_start.saturating_add(ext.len) {
                return None;
            }
            let in_ext = cur - ext.log_start;
            let avail = (ext.len - in_ext) as usize;
            let take = rem.min(avail);
            out.push((ext.phys_start.checked_add(in_ext)?, take));
            cur = cur.checked_add(take as u64)?;
            rem -= take;
            if in_ext + (take as u64) == ext.len {
                idx += 1;
            }
        }
        Some(out)
    }

    fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, dst.len())
            .ok_or("snapshot store read out of extent bounds")?;
        let mut pos = 0usize;
        for (phys, chunk_len) in slices {
            self.disk.read(phys, &mut dst[pos..pos + chunk_len])?;
            pos += chunk_len;
        }
        Ok(())
    }

    fn read_phys(&self, offset: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, len)
            .ok_or("snapshot store phys read out of extent bounds")?;
        let mut cur_phys = dst_phys;
        for (phys, chunk_len) in slices {
            self.disk.read_phys(phys, cur_phys, chunk_len)?;
            cur_phys = cur_phys
                .checked_add(chunk_len as u64)
                .ok_or("snapshot store dst_phys overflow")?;
        }
        Ok(())
    }

    fn write_bytes_noflush(&mut self, offset: u64, src: &[u8]) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, src.len())
            .ok_or("snapshot store write out of extent bounds")?;
        let mut pos = 0usize;
        for (phys, chunk_len) in slices {
            self.disk.write(phys, &src[pos..pos + chunk_len])?;
            pos += chunk_len;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        self.disk.flush()
    }

    fn commit_index(&mut self) -> Result<(), &'static str> {
        self.index.seq = self.index.seq.saturating_add(1);
        let page = encode_store_index(&self.index)?;
        let bank_off = if (self.index.seq & 1) == 0 {
            BANK_A_OFF
        } else {
            BANK_B_OFF
        };
        self.write_bytes_noflush(bank_off, &page)?;
        self.flush()
    }
}

fn ensure_store_open<'a>(guard: &'a mut Option<StoreBacking>) -> Option<&'a mut StoreBacking> {
    // The disk was reset inside a save, or it left the slot. The store reads its index again.
    if let Some(old) = guard.take_if(|store| store.disk.check().is_err()) {
        if let Some((disk, start, len)) = old.legacy_claim {
            crate::storage_bridge::release_legacy_range(disk, start, len);
        }
        PROBED.store(false, Ordering::Release);
    }
    if guard.is_none() && !PROBED.swap(true, Ordering::AcqRel) {
        if let Ok(mut file) = ext4::OpenFile::open(STORE_FILE_PATH) {
            let cap = file.size() & !((SnapshotStoreIndex::SLOT_ALIGN) - 1);
            if cap >= MIN_STORE_BYTES
                && let Ok((disk, _sector_size, extents)) = file.verified_nvme_extents(cap)
            {
                let bounds = extents.iter().fold(None, |acc: Option<(u64, u64)>, e| {
                    let s = e.phys_start;
                    let end = e.phys_start.saturating_add(e.len);
                    Some(match acc {
                        Some((a, b)) => (a.min(s), b.max(end)),
                        None => (s, end),
                    })
                });
                let legacy_claim = bounds.and_then(|(s, e)| {
                    let len = e.saturating_sub(s);
                    crate::storage_bridge::claim_legacy_range(disk, s, len)
                        .ok()
                        .map(|()| (disk, s, len))
                });
                if legacy_claim.is_some()
                    && let Ok(disk) = nvme::OpenDisk::new(disk)
                {
                    let mut backing = StoreBacking {
                        disk,
                        capacity: cap,
                        extents,
                        index: SnapshotStoreIndex::default(),
                        prefetch: SnapshotPrefetch::default(),
                        legacy_claim,
                    };
                    let mut bank_a = [0u8; SNAPSHOT_STORE_INDEX_BYTES];
                    let mut bank_b = [0u8; SNAPSHOT_STORE_INDEX_BYTES];
                    let idx_a = backing
                        .read_bytes(BANK_A_OFF, &mut bank_a)
                        .ok()
                        .and_then(|()| decode_store_index(&bank_a).ok());
                    let idx_b = backing
                        .read_bytes(BANK_B_OFF, &mut bank_b)
                        .ok()
                        .and_then(|()| decode_store_index(&bank_b).ok());
                    backing.index = match (idx_a, idx_b) {
                        (Some(a), Some(b)) => {
                            if b.seq > a.seq {
                                b
                            } else {
                                a
                            }
                        }
                        (Some(a), None) => a,
                        (None, Some(b)) => b,
                        (None, None) => SnapshotStoreIndex::default(),
                    };
                    backing.prefetch = SnapshotPrefetch::new(&backing.index);
                    crate::kprintln!(
                        "[vm-snapshot-store] mounted {} ({} MiB, {} slot(s), seq={})",
                        STORE_FILE_PATH,
                        cap >> 20,
                        backing.index.slots.len(),
                        backing.index.seq,
                    );
                    *guard = Some(backing);
                }
            }
        }
    }
    guard.as_mut()
}

fn cancel_prefetch_for(app_key: &str) {
    let mut pf = PREFETCH.lock();
    if pf.as_ref().is_some_and(|p| p.app_key == app_key) {
        *pf = None;
    }
}

fn verify_chunks_sha256(
    descs: &[cranos_runtime::vm_snapshot::SnapshotChunkDesc],
    chunk_frames: &[(usize, u64)],
) -> bool {
    let workers = crate::smp::physical_cores()
        .clamp(1, 16)
        .min(chunk_frames.len().max(1));
    let failed = AtomicBool::new(false);
    if workers >= 2 && chunk_frames.len() >= 2 {
        crate::smp::parallel_run(workers, &|worker, total| {
            let mut i = worker;
            while i < descs.len() {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let (_, hpa) = chunk_frames[i];
                let slice = unsafe {
                    core::slice::from_raw_parts(hpa as *const u8, descs[i].byte_len as usize)
                };
                if sha256_chunk(slice) != descs[i].sha256 {
                    failed.store(true, Ordering::Relaxed);
                    break;
                }
                i += total;
            }
        });
    } else {
        for (i, desc) in descs.iter().enumerate() {
            let (_, hpa) = chunk_frames[i];
            let slice =
                unsafe { core::slice::from_raw_parts(hpa as *const u8, desc.byte_len as usize) };
            if sha256_chunk(slice) != desc.sha256 {
                failed.store(true, Ordering::Relaxed);
                break;
            }
        }
    }
    !failed.load(Ordering::Acquire)
}

fn begin_slot_load(
    store: &StoreBacking,
    slot: &SnapshotStoreSlot,
    accept: impl FnOnce(&SnapshotManifest) -> bool,
) -> Option<PrefetchState> {
    let mut prefix = [0u8; 64];
    if store.read_bytes(slot.offset, &mut prefix).is_err() {
        return None;
    }
    if &prefix[0..8] != cranos_runtime::vm_snapshot::DISK_SNAPSHOT_MAGIC {
        return None;
    }
    let header_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    if header_len < 64 || header_len > 2 * 1024 * 1024 {
        return None;
    }
    let mut hdr_buf = vec![0u8; header_len];
    if store.read_bytes(slot.offset, &mut hdr_buf).is_err() {
        return None;
    }
    let hdr = decode_disk_header(&hdr_buf).ok()?;
    if !accept(&hdr.manifest) {
        return None;
    }
    let guest_ram_bytes = (hdr.manifest.mem_mib as usize) * 1024 * 1024;
    let sparse_vm_id = mem::next_sparse_vm_id();
    let mut chunk_frames = Vec::with_capacity(hdr.manifest.chunks.len());
    for desc in &hdr.manifest.chunks {
        if desc.byte_len as u64 != PAGE_2M {
            let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
            return None;
        }
        let Some(hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
            let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
            return None;
        };
        chunk_frames.push((desc.chunk_idx as usize, hpa));
    }
    Some(PrefetchState {
        app_key: slot.app_key.clone(),
        slot: slot.clone(),
        hdr: Some(hdr),
        guest_ram_bytes,
        sparse_vm_id,
        chunk_frames,
        next_chunk: 0,
        started_ns: crate::cpu::now_nanos(),
        committed: false,
    })
}

/// Incrementally warms persisted snapshots from `vol0:/cranos/snapshots.img` into `FramePool`
/// after boot in small slices (~8 MiB / ~2.5 ms per idle tick) so even the first app click
/// after a cold power-off reboot hits RAM CoW restore (`<40–80 ms`) with zero boot delay.
pub fn step_prefetch() -> Option<String> {
    if PREFETCH_DONE.load(Ordering::Acquire) {
        return None;
    }
    let mut completed: Option<PrefetchState> = None;
    {
        let mut pf_guard = PREFETCH.lock();
        if pf_guard.is_none() {
            let mut store_guard = STORE.lock();
            let Some(store) = ensure_store_open(&mut store_guard) else {
                PREFETCH_DONE.store(true, Ordering::Release);
                return None;
            };
            let used_mib = PREFETCH_BYTES_USED.load(Ordering::Relaxed) >> 20;
            // Consume each candidate once, even if a subsequent launch rejects it.
            while let Some(slot) = store.prefetch.next_slot(&store.index) {
                if used_mib.saturating_add(slot.byte_len >> 20) > MAX_PREFETCH_RAM_MIB
                    || crate::vm_snapshot_host::get_snapshot(&cache_name(&slot.app_key)).is_some()
                {
                    continue;
                }
                // Skip old manifests before allocating frames. Launch checks the current image.
                if let Some(state) = begin_slot_load(store, &slot, |manifest| {
                    manifest.platform.as_ref().is_some_and(|p| {
                        p.app_key == slot.app_key && p.image.has_identity()
                    })
                }) {
                    *pf_guard = Some(state);
                    break;
                }
            }
            if pf_guard.is_none() {
                PREFETCH_DONE.store(true, Ordering::Release);
                return None;
            }
        }
        if let Some(state) = pf_guard.as_mut() {
            let mut store_guard = STORE.lock();
            let Some(store) = ensure_store_open(&mut store_guard) else {
                *pf_guard = None;
                PREFETCH_DONE.store(true, Ordering::Release);
                return None;
            };
            let Some(hdr) = state.hdr.as_ref() else {
                *pf_guard = None;
                return None;
            };
            let end = (state.next_chunk + PREFETCH_CHUNKS_PER_TICK).min(state.chunk_frames.len());
            for i in state.next_chunk..end {
                let (_, hpa) = state.chunk_frames[i];
                let off = state.slot.offset.saturating_add(hdr.chunk_offsets[i]);
                let len = hdr.manifest.chunks[i].byte_len as usize;
                if store.read_phys(off, hpa, len).is_err() {
                    *pf_guard = None;
                    PREFETCH_DONE.store(true, Ordering::Release);
                    return None;
                }
            }
            state.next_chunk = end;
            if state.next_chunk >= state.chunk_frames.len() {
                completed = pf_guard.take();
            }
        }
    }
    if let Some(mut state) = completed {
        let hdr = state.hdr.take()?;
        let t_hash0 = crate::cpu::now_nanos();
        if !verify_chunks_sha256(&hdr.manifest.chunks, &state.chunk_frames) {
            crate::kprintln!(
                "[vm-snapshot-store] prefetch SHA-256 mismatch for '{}'",
                state.app_key
            );
            return None;
        }
        let hash_us = crate::cpu::now_nanos().saturating_sub(t_hash0) / 1_000;
        let total_ms = crate::cpu::now_nanos().saturating_sub(state.started_ns) / 1_000_000;
        let chunks = state.chunk_frames.len();
        let vcpus = hdr.manifest.vcpus.len();
        let app_key = state.app_key.clone();
        let snap_name = cache_name(&app_key);
        state.committed = true;
        let chunk_frames = core::mem::take(&mut state.chunk_frames);
        let guest_ram_bytes = state.guest_ram_bytes;
        let sparse_vm_id = state.sparse_vm_id;
        PREFETCH_BYTES_USED.fetch_add((chunks as u64) * PAGE_2M, Ordering::Relaxed);
        let snap = Arc::new(LiveVmSnapshot::from_loaded_parts(
            snap_name,
            guest_ram_bytes,
            hdr.manifest,
            hdr.header_bytes,
            sparse_vm_id,
            chunk_frames,
        ));
        crate::vm_snapshot_host::insert_snapshot(snap);
        crate::kprintln!(
            "[vm-snapshot-store] prefetched '{}' ({} chunks = {} MiB, vcpus={}) in {} ms (sha256={} us)",
            app_key,
            chunks,
            chunks * 2,
            vcpus,
            total_ms,
            hash_us,
        );
        return Some(app_key);
    }
    None
}

/// Resets the probe flag (e.g. if `snapshots.img` becomes available after storage init).
#[allow(dead_code)]
pub fn reset_probe() {
    *PREFETCH.lock() = None;
    PREFETCH_DONE.store(false, Ordering::Release);
    PREFETCH_BYTES_USED.store(0, Ordering::Relaxed);
    let mut guard = STORE.lock();
    if let Some(old) = guard.take()
        && let Some((disk, s, len)) = old.legacy_claim
    {
        crate::storage_bridge::release_legacy_range(disk, s, len);
    }
    PROBED.store(false, Ordering::Release);
}

/// Persists `snap` into `vol0:/cranos/snapshots.img` under `app_key` with atomic A/B index flip.
pub fn save_snapshot(
    snap: &LiveVmSnapshot,
    app_key: &str,
    image_size: u64,
    home_write_seq: u64,
) -> Result<(u64, u64), String> {
    let t0 = crate::cpu::now_nanos();
    let (hdr_bytes, chunk_offsets) =
        encode_disk_header(&snap.manifest).map_err(|e| format!("encode CRANDSK2 header: {e}"))?;
    if chunk_offsets.len() != snap.chunk_frames.len() {
        return Err(String::from("snapshot chunk count mismatch"));
    }
    let total_bytes = chunk_offsets
        .last()
        .and_then(|&off| {
            let last_len = snap.manifest.chunks.last()?.byte_len as u64;
            let padded = last_len.div_ceil(DISK_SNAPSHOT_ALIGN as u64) * (DISK_SNAPSHOT_ALIGN as u64);
            off.checked_add(padded)
        })
        .unwrap_or(hdr_bytes.len() as u64);

    cancel_prefetch_for(app_key);
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return Err(format!("{STORE_FILE_PATH} unavailable"));
    };

    // Prefer a non-overlapping region for full A/B power-loss atomicity; fall back to
    // reusing the existing slot for `app_key` or evicting the oldest slot if tight on space.
    let target_off = if let Some(off) = store.index.find_free_region(store.capacity, total_bytes, None) {
        off
    } else if let Some(off) = store
        .index
        .find_free_region(store.capacity, total_bytes, Some(app_key))
    {
        off
    } else {
        // Evict oldest non-matching slots until space opens up.
        while store.index.slots.len() > 1 {
            if let Some(oldest_pos) = store
                .index
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.app_key != app_key)
                .min_by_key(|(_, s)| s.generation)
                .map(|(i, _)| i)
            {
                store.index.slots.remove(oldest_pos);
            } else {
                break;
            }
            if let Some(off) = store
                .index
                .find_free_region(store.capacity, total_bytes, Some(app_key))
            {
                // Found enough space after eviction.
                let _ = off;
                break;
            }
        }
        store
            .index
            .find_free_region(store.capacity, total_bytes, Some(app_key))
            .ok_or_else(|| {
                format!(
                    "{STORE_FILE_PATH} ({} MiB) too small for {} MiB snapshot",
                    store.capacity >> 20,
                    total_bytes.div_ceil(1 << 20)
                )
            })?
    };

    // 1. Write CRANDSK2 header + every 2 MiB chunk payload without per-write flush.
    store
        .write_bytes_noflush(target_off, &hdr_bytes)
        .map_err(|e| format!("write CRANDSK2 header: {e}"))?;
    for (i, &(_, hpa)) in snap.chunk_frames.iter().enumerate() {
        let len = snap.manifest.chunks[i].byte_len as usize;
        let slice = unsafe { core::slice::from_raw_parts(hpa as *const u8, len) };
        store
            .write_bytes_noflush(target_off + chunk_offsets[i], slice)
            .map_err(|e| format!("write CRANDSK2 chunk {i}: {e}"))?;
    }
    // 2. Barrier: flush ALL snapshot payload bytes to NVMe before flipping the A/B index!
    store
        .flush()
        .map_err(|e| format!("flush CRANDSK2 payload: {e}"))?;

    // 3. Atomically update and flush alternating CRANIDX1 bank.
    let next_gen = store
        .index
        .slots
        .iter()
        .map(|s| s.generation)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    store.index.slots.retain(|s| s.app_key != app_key);
    if store.index.slots.len() >= MAX_SNAPSHOT_STORE_SLOTS {
        if let Some(oldest) = store
            .index
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.generation)
            .map(|(i, _)| i)
        {
            store.index.slots.remove(oldest);
        }
    }
    store.index.slots.push(SnapshotStoreSlot {
        app_key: String::from(app_key),
        offset: target_off,
        byte_len: total_bytes,
        image_size,
        home_write_seq,
        generation: next_gen,
        mem_mib: snap.manifest.mem_mib,
        chunk_count: snap.chunk_frames.len() as u32,
        vcpu_count: snap.manifest.vcpus.len() as u8,
    });
    store
        .commit_index()
        .map_err(|e| format!("commit CRANIDX1 bank: {e}"))?;

    let elapsed_us = crate::cpu::now_nanos().saturating_sub(t0) / 1_000;
    crate::kprintln!(
        "[vm-snapshot-store] persisted '{}' ({} MiB, {} chunks, vcpus={}, home_seq={}) in {} us",
        app_key,
        total_bytes >> 20,
        snap.chunk_frames.len(),
        snap.manifest.vcpus.len(),
        home_write_seq,
        elapsed_us,
    );
    Ok((total_bytes, elapsed_us))
}

/// Loads and 16-core SHA-256-verifies a persisted snapshot for `app_key` from
/// `vol0:/cranos/snapshots.img`, validating `expected_image_size`, `expected_home_write_seq`,
/// and the container's current dynamic or configured RAM/vCPU topology.
pub fn load_snapshot(
    app_key: &str,
    expected_image_size: u64,
    expected_home_write_seq: u64,
    expected_mem_mib: usize,
    expected_vcpus: u8,
    accept: impl FnOnce(&SnapshotManifest) -> bool,
) -> Option<Arc<LiveVmSnapshot>> {
    let t0 = crate::cpu::now_nanos();
    // Adopt an in-progress background prefetch for `app_key` instead of re-reading already loaded chunks.
    let adopted = {
        let mut pf = PREFETCH.lock();
        if pf.as_ref().is_some_and(|p| p.app_key == app_key) {
            pf.take()
        } else {
            None
        }
    };
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard)?;
    store.prefetch.skip(app_key);
    let mut state = match adopted {
        Some(s) => {
            if !accept(&s.hdr.as_ref()?.manifest) {
                return None;
            }
            if expected_image_size != 0 && s.slot.image_size != expected_image_size {
                return None;
            }
            if expected_home_write_seq != 0 && s.slot.home_write_seq != expected_home_write_seq {
                return None;
            }
            if expected_mem_mib != 0 && s.slot.mem_mib as usize != expected_mem_mib {
                return None;
            }
            if expected_vcpus != 0 && s.slot.vcpu_count != expected_vcpus {
                return None;
            }
            s
        }
        None => {
            let slot = store
                .index
                .slots
                .iter()
                .find(|s| s.app_key == app_key)?
                .clone();
            if expected_image_size != 0 && slot.image_size != expected_image_size {
                crate::kprintln!(
                    "[vm-snapshot-store] ignoring stale '{}' (image_size {} != {})",
                    app_key,
                    slot.image_size,
                    expected_image_size
                );
                return None;
            }
            if expected_home_write_seq != 0 && slot.home_write_seq != expected_home_write_seq {
                crate::kprintln!(
                    "[vm-snapshot-store] ignoring stale '{}' (home_write_seq {} != {})",
                    app_key,
                    slot.home_write_seq,
                    expected_home_write_seq
                );
                return None;
            }
            if expected_mem_mib != 0 && slot.mem_mib as usize != expected_mem_mib {
                crate::kprintln!(
                    "[vm-snapshot-store] ignoring stale '{}' (mem_mib {} != {})",
                    app_key,
                    slot.mem_mib,
                    expected_mem_mib
                );
                return None;
            }
            if expected_vcpus != 0 && slot.vcpu_count != expected_vcpus {
                crate::kprintln!(
                    "[vm-snapshot-store] ignoring stale '{}' (vcpus {} != {})",
                    app_key,
                    slot.vcpu_count,
                    expected_vcpus
                );
                return None;
            }
            begin_slot_load(store, &slot, accept)?
        }
    };

    let hdr = state.hdr.take()?;
    // 2. Stream any remaining 2 MiB chunks directly from NVMe into their physical 2 MiB frames.
    let prefetched_chunks = state.next_chunk;
    let t_read0 = crate::cpu::now_nanos();
    for i in state.next_chunk..state.chunk_frames.len() {
        let (_, hpa) = state.chunk_frames[i];
        let off = state.slot.offset.saturating_add(hdr.chunk_offsets[i]);
        let len = hdr.manifest.chunks[i].byte_len as usize;
        if store.read_phys(off, hpa, len).is_err() {
            return None;
        }
    }
    let read_us = crate::cpu::now_nanos().saturating_sub(t_read0) / 1_000;
    drop(guard);

    // 3. Verify every 2 MiB chunk SHA-256 in parallel across all physical cores!
    let t_hash0 = crate::cpu::now_nanos();
    if !verify_chunks_sha256(&hdr.manifest.chunks, &state.chunk_frames) {
        crate::kprintln!("[vm-snapshot-store] SHA-256 mismatch loading '{}'", app_key);
        return None;
    }
    let hash_us = crate::cpu::now_nanos().saturating_sub(t_hash0) / 1_000;
    let total_us = crate::cpu::now_nanos().saturating_sub(t0) / 1_000;
    let chunks = state.chunk_frames.len();
    let vcpus = hdr.manifest.vcpus.len();
    crate::kprintln!(
        "[vm-snapshot-store] loaded '{}' ({} chunks = {} MiB, prefetched={}, vcpus={}) in {} us (nvme={} us, sha256={} us)",
        app_key,
        chunks,
        chunks * 2,
        prefetched_chunks,
        vcpus,
        total_us,
        read_us,
        hash_us,
    );

    state.committed = true;
    let chunk_frames = core::mem::take(&mut state.chunk_frames);
    Some(Arc::new(LiveVmSnapshot::from_loaded_parts(
        cache_name(app_key),
        state.guest_ram_bytes,
        hdr.manifest,
        hdr.header_bytes,
        state.sparse_vm_id,
        chunk_frames,
    )))
}

/// Removes `app_key` from `vol0:/cranos/snapshots.img` via an atomic A/B index commit.
pub fn delete_slot(app_key: &str) -> bool {
    cancel_prefetch_for(app_key);
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return false;
    };
    let before = store.index.slots.len();
    store.index.slots.retain(|s| s.app_key != app_key);
    if store.index.slots.len() != before {
        let _ = store.commit_index();
        true
    } else {
        false
    }
}

/// Clears all persisted slots from `vol0:/cranos/snapshots.img` via an atomic A/B index commit.
pub fn clear_slots() -> usize {
    *PREFETCH.lock() = None;
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return 0;
    };
    let removed = store.index.slots.len();
    if removed > 0 {
        store.index.slots.clear();
        let _ = store.commit_index();
    }
    removed
}

/// Returns whether `app_key` has a persisted slot in `vol0:/cranos/snapshots.img`.
pub fn has_slot(app_key: &str) -> bool {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return false;
    };
    store.index.slots.iter().any(|s| s.app_key == app_key)
}

/// JSON summary of persisted slots in `vol0:/cranos/snapshots.img` for `/vm/snapshots`.
pub fn status_json() -> String {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return String::from("{\"mounted\":false,\"slots\":[]}");
    };
    let mut items = Vec::with_capacity(store.index.slots.len());
    for s in &store.index.slots {
        items.push(format!(
            "{{\"app_key\":{:?},\"mib\":{},\"chunks\":{},\"vcpus\":{},\"image_size\":{},\"home_write_seq\":{},\"generation\":{}}}",
            s.app_key,
            s.byte_len >> 20,
            s.chunk_count,
            s.vcpu_count,
            s.image_size,
            s.home_write_seq,
            s.generation,
        ));
    }
    format!(
        "{{\"mounted\":true,\"capacity_mib\":{},\"seq\":{},\"slots\":[{}]}}",
        store.capacity >> 20,
        store.index.seq,
        items.join(",")
    )
}
