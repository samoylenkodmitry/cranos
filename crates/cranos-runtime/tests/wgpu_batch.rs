use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::wgpu_batch::{
    CbufBindingCache, DynOffsets, MAX_INLINE_DYN_OFFSETS, MAX_SSBO_SNAPS, PassBatchScratch,
    RenderPassStateTracker, SSBO_SNAP_BYTES, TEX_DESC_BYTES, TEX_POOL_BYTES, encode_spirv_words_le,
    encode_spirv_words_le_into, pack_pitched_bgra_to_u32, resolve_buffer_binding,
    semantic_entry_key, semantic_entry_key_into, semantic_override_default,
    stage_rgba_pitched_into, trim_scratch_if_oversized,
};

struct CountingAlloc;

static TRACKED_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);

std::thread_local! {
    static MY_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_tid() -> u64 {
    MY_TID.with(|&id| id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tid = TRACKED_TID.load(Ordering::Relaxed);
        if tid != 0 && tid == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let tid = TRACKED_TID.load(Ordering::Relaxed);
        if tid != 0 && tid == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let my_tid = current_tid();
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKED_TID.store(my_tid, Ordering::SeqCst);
    let out = f();
    TRACKED_TID.store(0, Ordering::SeqCst);
    let calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, calls, bytes)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn legacy_semantic_entry_key(entry: &str, constants: &[(&str, f64)]) -> String {
    if constants.is_empty() || entry == "fullscreen_vs" {
        return String::from(entry);
    }
    let dither_on = constants
        .iter()
        .any(|&(k, v)| k == "SHAPE_DITHER" && (v as i64) != 0);
    let mut pairs: Vec<(&str, i64)> = Vec::new();
    for &(k, v) in constants {
        let iv = v as i64;
        let keep = if k == "SHAPE_SOLID" {
            dither_on && iv != 0
        } else {
            semantic_override_default(k).is_some_and(|def| iv != def)
        };
        if keep {
            pairs.push((k, iv));
        }
    }
    if pairs.is_empty() {
        return String::from(entry);
    }
    pairs.sort_unstable_by_key(|&(k, _)| k);
    let mut out = String::from(entry);
    for (i, (k, v)) in pairs.into_iter().enumerate() {
        out.push(if i == 0 { '?' } else { '&' });
        let _ = write!(&mut out, "{k}={v}");
    }
    out
}

#[derive(Clone)]
struct SynthBindCmd {
    group: u32,
    tics: Vec<(usize, [u8; TEX_DESC_BYTES])>,
    tscs: Vec<(usize, [u8; TEX_DESC_BYTES])>,
    ssbos: Vec<(usize, u64, u32)>,
}

fn make_desc(seed: u8) -> [u8; TEX_DESC_BYTES] {
    let mut d = [0u8; TEX_DESC_BYTES];
    for (i, b) in d.iter_mut().enumerate() {
        *b = seed.wrapping_mul(31).wrapping_add(i as u8);
    }
    d
}

fn run_legacy_batch_pass(cmds: &[SynthBindCmd]) -> (u64, usize, usize) {
    let mut tic_bytes = [0u8; TEX_POOL_BYTES];
    let mut tsc_bytes = [0u8; TEX_POOL_BYTES];
    let mut cur_ssbo = [0u8; SSBO_SNAP_BYTES];
    let mut ssbo_snaps: Vec<[u8; SSBO_SNAP_BYTES]> = Vec::new();
    let mut cmd_ssbo_snap: Vec<Option<usize>> = vec![None; cmds.len()];
    let mut start = 0usize;
    let mut batches = 0usize;
    let mut uploaded_bytes = 0usize;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;

    while start < cmds.len() {
        ssbo_snaps.clear();
        let mut tic_occ = 0u64;
        let mut tsc_occ = 0u64;
        let mut tex_dirty = false;
        let mut end = start;
        while end < cmds.len() {
            let cmd = &cmds[end];
            let mut conflict = false;
            for &(binding, ref desc) in &cmd.tics {
                let slot = (cmd.group as usize) * 16 + binding;
                if slot < 64
                    && (tic_occ & (1u64 << slot)) != 0
                    && tic_bytes[slot * 32..slot * 32 + 32] != desc[..]
                {
                    conflict = true;
                }
            }
            for &(binding, ref desc) in &cmd.tscs {
                let slot = (cmd.group as usize) * 16 + binding;
                if slot < 64
                    && (tsc_occ & (1u64 << slot)) != 0
                    && tsc_bytes[slot * 32..slot * 32 + 32] != desc[..]
                {
                    conflict = true;
                }
            }
            let needs_ssbo = !cmd.ssbos.is_empty();
            if end > start && (conflict || (needs_ssbo && ssbo_snaps.len() >= MAX_SSBO_SNAPS)) {
                break;
            }
            let mut touched_ssbo = false;
            for &(binding, ref desc) in &cmd.tics {
                let slot = (cmd.group as usize) * 16 + binding;
                if slot < 64 {
                    tic_bytes[slot * 32..slot * 32 + 32].copy_from_slice(desc);
                    tic_occ |= 1u64 << slot;
                    tex_dirty = true;
                }
            }
            for &(binding, ref desc) in &cmd.tscs {
                let slot = (cmd.group as usize) * 16 + binding;
                if slot < 64 {
                    tsc_bytes[slot * 32..slot * 32 + 32].copy_from_slice(desc);
                    tsc_occ |= 1u64 << slot;
                    tex_dirty = true;
                }
            }
            for &(binding, va, sz) in &cmd.ssbos {
                let slot = (cmd.group as usize) * 8 + binding;
                if slot < 32 {
                    let off = slot * 16;
                    cur_ssbo[off..off + 8].copy_from_slice(&va.to_le_bytes());
                    cur_ssbo[off + 8..off + 12].copy_from_slice(&sz.to_le_bytes());
                    cur_ssbo[off + 12..off + 16].fill(0);
                    touched_ssbo = true;
                }
            }
            cmd_ssbo_snap[end] = if touched_ssbo && ssbo_snaps.len() < MAX_SSBO_SNAPS {
                let idx = ssbo_snaps.len();
                ssbo_snaps.push(cur_ssbo);
                Some(idx)
            } else {
                None
            };
            end += 1;
        }
        if tex_dirty {
            uploaded_bytes += tic_bytes.len() + tsc_bytes.len();
        }
        uploaded_bytes += ssbo_snaps.len() * SSBO_SNAP_BYTES;
        // Fast identical checksum over written slots, snapshots, and per-cmd SSBO bindings.
        for &(binding, _) in &cmds[start].tics {
            let off = (cmds[start].group as usize * 16 + binding) * 32;
            hash ^= u64::from_le_bytes(tic_bytes[off..off + 8].try_into().unwrap());
        }
        for &(binding, _) in &cmds[start].tscs {
            let off = (cmds[start].group as usize * 16 + binding) * 32;
            hash ^= u64::from_le_bytes(tsc_bytes[off..off + 8].try_into().unwrap()).rotate_left(7);
        }
        for snap in &ssbo_snaps {
            hash = hash.rotate_left(5) ^ u64::from_le_bytes(snap[0..8].try_into().unwrap());
        }
        for slot in &cmd_ssbo_snap[start..end] {
            hash = hash.wrapping_mul(0x100_0000_01b3) ^ slot.map_or(0xFF, |v| v as u64);
        }
        batches += 1;
        start = end;
    }
    (hash, batches, uploaded_bytes)
}

fn run_optimized_batch_pass(
    cmds: &[SynthBindCmd],
    batch: &mut PassBatchScratch,
) -> (u64, usize, usize) {
    batch.begin_pass(cmds.len());
    let mut start = 0usize;
    let mut batches = 0usize;
    let mut uploaded_bytes = 0usize;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;

    while start < cmds.len() {
        batch.begin_batch();
        let mut end = start;
        while end < cmds.len() {
            let cmd = &cmds[end];
            let mut conflict = false;
            for &(binding, ref desc) in &cmd.tics {
                let slot = (cmd.group as usize) * 16 + binding;
                if batch.has_tic_conflict(slot, desc) {
                    conflict = true;
                }
            }
            for &(binding, ref desc) in &cmd.tscs {
                let slot = (cmd.group as usize) * 16 + binding;
                if batch.has_tsc_conflict(slot, desc) {
                    conflict = true;
                }
            }
            let needs_ssbo = !cmd.ssbos.is_empty();
            if end > start && (conflict || (needs_ssbo && !batch.can_fit_ssbo_snap())) {
                break;
            }
            let mut touched_ssbo = false;
            for &(binding, ref desc) in &cmd.tics {
                let slot = (cmd.group as usize) * 16 + binding;
                batch.write_tic(slot, desc);
            }
            for &(binding, ref desc) in &cmd.tscs {
                let slot = (cmd.group as usize) * 16 + binding;
                batch.write_tsc(slot, desc);
            }
            for &(binding, va, sz) in &cmd.ssbos {
                let slot = (cmd.group as usize) * 8 + binding;
                if batch.write_ssbo_entry(slot, va, sz) {
                    touched_ssbo = true;
                }
            }
            let _ = batch.record_cmd_ssbo(end, touched_ssbo);
            end += 1;
        }
        if let Some(r) = batch.dirty_tic_range() {
            uploaded_bytes += r.len();
        }
        if let Some(r) = batch.dirty_tsc_range() {
            uploaded_bytes += r.len();
        }
        uploaded_bytes += batch.ssbo_snaps().len() * SSBO_SNAP_BYTES;
        for &(binding, _) in &cmds[start].tics {
            let off = (cmds[start].group as usize * 16 + binding) * 32;
            hash ^= u64::from_le_bytes(batch.tic_bytes()[off..off + 8].try_into().unwrap());
        }
        for &(binding, _) in &cmds[start].tscs {
            let off = (cmds[start].group as usize * 16 + binding) * 32;
            hash ^= u64::from_le_bytes(batch.tsc_bytes()[off..off + 8].try_into().unwrap())
                .rotate_left(7);
        }
        for snap in batch.ssbo_snaps() {
            hash = hash.rotate_left(5) ^ u64::from_le_bytes(snap[0..8].try_into().unwrap());
        }
        for ci in start..end {
            hash = hash.wrapping_mul(0x100_0000_01b3)
                ^ batch.cmd_ssbo_index(ci).map_or(0xFF, |v| v as u64);
        }
        batches += 1;
        start = end;
    }
    (hash, batches, uploaded_bytes)
}

#[test]
fn semantic_entry_key_bit_exact_parity_and_heap_fallback() {
    let entries = ["shape_fs", "blur_fs", "blit_fs", "fullscreen_vs", ""];
    let cases: &[&[(&str, f64)]] = &[
        &[],
        &[
            ("SHAPE_TIER", 0.0),
            ("SHAPE_BANDS", 1.0),
            ("BLUR_BLOCK", 2.0),
        ],
        &[("SHAPE_SOLID", 1.0)],
        &[("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 1.0)],
        &[("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 0.0)],
        &[
            ("VIBRANCY_MASK", 1.0),
            ("SHAPE_TIER", 2.0),
            ("BLUR_TILE_MODE", 3.0),
            ("UNKNOWN_CONST", 99.0),
            ("CONTROL_FOREGROUND", -4.0),
            ("PROJECTIVE_TEXELS", 1.0),
            ("SHAPE_BANDS", 4.0),
            ("BLUR_BLOCK", 8.0),
            ("BLIT_UNMASKED_NEAREST", 1.0),
            ("SHAPE_ROUNDED_CLIP", 1.0),
            ("SHAPE_TURNS", 2.0),
            ("SHAPE_DITHER", 1.0),
            ("SHAPE_SOLID", 1.0),
        ],
    ];
    let mut reused = String::with_capacity(256);
    for &entry in &entries {
        for &consts in cases {
            let expected = legacy_semantic_entry_key(entry, consts);
            let actual = semantic_entry_key(entry, consts);
            assert_eq!(actual, expected, "alloc mismatch for {entry}");
            semantic_entry_key_into(entry, consts, &mut reused);
            assert_eq!(reused, expected, "reused mismatch for {entry}");
        }
    }

    // Exercise >16 kept overrides (heap fallback path).
    let mut many = Vec::new();
    for i in 1..=20 {
        many.push(("SHAPE_TIER", i as f64));
    }
    let expected = legacy_semantic_entry_key("shape_fs", &many);
    let actual = semantic_entry_key("shape_fs", &many);
    assert_eq!(actual, expected);
}

#[test]
fn render_pass_state_tracker_dedup_and_adversarial_edges() {
    let mut tr = RenderPassStateTracker::new();
    assert!(tr.update_pipeline(0x1000));
    assert!(!tr.update_pipeline(0x1000));
    assert!(tr.update_pipeline(0x2000));

    // Direct DynOffsets checks (empty, inline, heap).
    assert!(DynOffsets::from_slice(&[]).is_empty());
    assert_eq!(DynOffsets::from_slice(&[16, 32]).as_slice(), &[16, 32]);

    // Bind groups: inline <= 8 offsets, heap > 8 offsets, and out-of-range group >= 4.
    let offs_inline = [0u32, 256, 512, 768, 1024, 1280, 1536, 1792];
    assert_eq!(offs_inline.len(), MAX_INLINE_DYN_OFFSETS);
    let first = tr.update_bind_group(0, 0xAAAA, &offs_inline).unwrap();
    assert_eq!(first.as_slice(), &offs_inline);
    assert!(tr.update_bind_group(0, 0xAAAA, &offs_inline).is_none());
    let mut offs_changed = offs_inline;
    offs_changed[7] = 2048;
    assert!(tr.update_bind_group(0, 0xAAAA, &offs_changed).is_some());

    let offs_heap = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let heap_dyn = tr.update_bind_group(3, 0xBBBB, &offs_heap).unwrap();
    assert_eq!(heap_dyn.len(), 10);
    assert!(!heap_dyn.is_empty());
    assert!(tr.update_bind_group(3, 0xBBBB, &offs_heap).is_none());
    // Out-of-range group passes through without panicking.
    assert!(tr.update_bind_group(4, 0xCCCC, &[64]).is_some());
    assert!(tr.update_bind_group(u32::MAX, 0xCCCC, &[]).is_some());

    // Vertex buffers (slots 0..16 dedup, slot >= 16 pass-through).
    assert!(tr.update_vertex_buffer(0, 0x4000, 128));
    assert!(!tr.update_vertex_buffer(0, 0x4000, 128));
    assert!(tr.update_vertex_buffer(0, 0x4000, 256));
    assert!(tr.update_vertex_buffer(15, 0x5000, 64));
    assert!(!tr.update_vertex_buffer(15, 0x5000, 64));
    assert!(tr.update_vertex_buffer(16, 0x6000, 64));
    assert!(tr.update_vertex_buffer(16, 0x6000, 64));

    // Index buffer dedup.
    assert!(tr.update_index_buffer(0x7000, 512, false));
    assert!(!tr.update_index_buffer(0x7000, 512, false));
    assert!(tr.update_index_buffer(0x7000, 512, true));

    // Scissor and viewport (IEEE-754 signed zero distinguishes +0.0 vs -0.0).
    assert!(tr.update_scissor(0, 0, 1920, 1080));
    assert!(!tr.update_scissor(0, 0, 1920, 1080));
    assert!(tr.update_scissor(10, 20, 300, 400));
    assert!(tr.update_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0));
    assert!(!tr.update_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0));
    assert!(tr.update_viewport(-0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0));

    tr.reset();
    assert!(tr.update_pipeline(0x2000));
    assert!(tr.update_vertex_buffer(0, 0x4000, 256));
    assert!(tr.update_index_buffer(0x7000, 512, true));
}

#[test]
fn pass_batch_scratch_matches_legacy_and_minimizes_dirty_vram_ranges() {
    let mut cmds = Vec::new();
    // Batch 1: slots 0..3 TIC, slot 1 TSC, 26 SSBO updates forcing split at 24 + TIC conflict split.
    for i in 0..30usize {
        let mut tics = Vec::new();
        let mut tscs = Vec::new();
        if i == 0 {
            tics.push((0, make_desc(1)));
            tics.push((3, make_desc(2)));
            tscs.push((1, make_desc(3)));
        } else if i == 10 {
            // Identical descriptor at same slot -> NO conflict!
            tics.push((0, make_desc(1)));
        } else if i == 25 {
            // First write to slot 0 in batch 2 (after 24-SSBO split at i=24).
            tics.push((0, make_desc(1)));
        } else if i == 27 {
            // Different descriptor at slot 0 inside batch 2 -> forces batch 3 split!
            tics.push((0, make_desc(99)));
        }
        cmds.push(SynthBindCmd {
            group: 0,
            tics,
            tscs,
            ssbos: vec![(i % 8, 0x8000_0000 + (i as u64) * 256, 512)],
        });
    }

    let (leg_hash, leg_batches, leg_bytes) = run_legacy_batch_pass(&cmds);
    let mut batch = PassBatchScratch::new();
    let (opt_hash, opt_batches, opt_bytes) = run_optimized_batch_pass(&cmds, &mut batch);
    assert_eq!(opt_hash, leg_hash);
    assert_eq!(opt_batches, leg_batches);
    assert_eq!(opt_batches, 3);
    // Dirty subrange upload must transfer strictly fewer bytes than full 4 KiB TIC+TSC pools.
    assert!(opt_bytes < leg_bytes);

    // Verify dirty range exactness on single-slot and empty batches.
    batch.begin_pass(4);
    assert_eq!(batch.dirty_tic_range(), None);
    assert_eq!(batch.dirty_tsc_range(), None);
    assert!(!batch.has_dirty_tex_pools());

    batch.write_tic(0, &make_desc(7));
    assert_eq!(batch.dirty_tic_range(), Some(0..32));
    assert_eq!(batch.dirty_tsc_range(), None);
    assert!(batch.has_dirty_tex_pools());

    batch.write_tic(5, &make_desc(8));
    assert_eq!(batch.dirty_tic_range(), Some(0..192));
    batch.write_tsc(63, &make_desc(9));
    assert_eq!(batch.dirty_tsc_range(), Some(2016..2048));

    // Adversarial out-of-range writes must be ignored cleanly without panics.
    batch.write_tic(64, &make_desc(10));
    batch.write_tic(usize::MAX, &make_desc(11));
    batch.write_tsc(64, &make_desc(12));
    assert!(!batch.has_tic_conflict(64, &make_desc(13)));
    assert!(!batch.has_tsc_conflict(64, &make_desc(14)));
    assert!(!batch.write_ssbo_entry(32, 0x1000, 64));
    assert_eq!(batch.record_cmd_ssbo(999, true), None);
    assert_eq!(batch.cmd_ssbo_index(999), None);

    // Oversized pass marks scratch non-retainable so pool memory stays bounded.
    batch.begin_pass(8192);
    assert!(!batch.should_retain());
}

#[test]
fn cbuf_cache_and_buffer_binding_edge_cases() {
    let mut cache = CbufBindingCache::new();
    assert_eq!(CbufBindingCache::canonical_size(0), 256);
    assert_eq!(CbufBindingCache::canonical_size(1), 256);
    assert_eq!(CbufBindingCache::canonical_size(256), 256);
    assert_eq!(CbufBindingCache::canonical_size(257), 512);
    assert_eq!(CbufBindingCache::canonical_size(65_536), 65_536);
    assert_eq!(CbufBindingCache::canonical_size(u32::MAX), 65_536);

    assert!(cache.bind_vs(0, 0x1000, 64));
    // 64 and 128 both canonicalize to 256 -> deduplicated.
    assert!(!cache.bind_vs(0, 0x1000, 128));
    // FS slot 0 is independent of VS slot 0.
    assert!(cache.bind_fs(0, 0x1000, 64));
    assert!(!cache.bind_fs(0, 0x1000, 256));
    // Different VA invalidates.
    assert!(cache.bind_vs(0, 0x1100, 64));
    // Out-of-range slot always fails open to emit.
    assert!(cache.bind_vs(16, 0x1000, 64));
    assert!(cache.bind_fs(99, 0x1000, 64));
    cache.reset();
    assert!(cache.bind_vs(0, 0x1100, 64));

    // resolve_buffer_binding clamping & dynamic offset cursor.
    let mut cur = 0usize;
    let (va, sz) = resolve_buffer_binding(0x1000, 0x1200, 512, true, true, &[256], &mut cur);
    assert_eq!((va, sz, cur), (0x1100, 256, 1));
    // Exhausted offset cursor leaves binding untouched.
    let (va2, sz2) = resolve_buffer_binding(0x1000, 0x1200, 512, false, true, &[256], &mut cur);
    assert_eq!((va2, sz2, cur), (0x1000, 512, 1));
}

#[test]
fn pixel_staging_packing_and_spirv_encoding_parity_and_bounds() {
    // 1. Pitched staging: unpadded returns zero-copy slice; padded zeroes trailing bytes.
    let mut stage = Vec::new();
    let rgba_unpadded: Vec<u8> = (0u8..64).collect();
    let direct = stage_rgba_pitched_into(&rgba_unpadded, 4, 4, 16, &mut stage).unwrap();
    assert_eq!(direct.as_ptr(), rgba_unpadded.as_ptr());
    assert!(stage.is_empty());

    // Pre-fill stage with garbage so we prove padding gets explicitly zeroed.
    stage.resize(128, 0xEE);
    let padded = stage_rgba_pitched_into(&rgba_unpadded, 4, 4, 32, &mut stage).unwrap();
    assert_eq!(padded.len(), 128);
    for y in 0..4 {
        assert_eq!(
            &padded[y * 32..y * 32 + 16],
            &rgba_unpadded[y * 16..y * 16 + 16]
        );
        assert!(padded[y * 32 + 16..y * 32 + 32].iter().all(|&b| b == 0));
    }

    // 2. Pitched BGRA -> u32 packing matches byte-for-byte.
    let mut packed = Vec::new();
    pack_pitched_bgra_to_u32(padded, 32, 4, 4, &mut packed).unwrap();
    assert_eq!(packed.len(), 16);
    for (i, px) in packed.iter().enumerate() {
        let off = i * 4;
        assert_eq!(
            *px,
            u32::from_le_bytes([
                rgba_unpadded[off],
                rgba_unpadded[off + 1],
                rgba_unpadded[off + 2],
                rgba_unpadded[off + 3],
            ])
        );
    }

    // Unpadded fast path.
    let mut packed_unpadded = Vec::new();
    pack_pitched_bgra_to_u32(&rgba_unpadded, 16, 4, 4, &mut packed_unpadded).unwrap();
    assert_eq!(packed_unpadded, packed);

    // 3. Adversarial overflow/truncation checks fail closed with zero panics.
    assert!(stage_rgba_pitched_into(&rgba_unpadded, u32::MAX, 2, 16, &mut stage).is_err());
    assert!(stage_rgba_pitched_into(&rgba_unpadded[..10], 4, 4, 16, &mut stage).is_err());
    assert!(stage_rgba_pitched_into(&rgba_unpadded, 4, 4, 12, &mut stage).is_err());
    assert!(pack_pitched_bgra_to_u32(&rgba_unpadded, 12, 4, 4, &mut packed).is_err());
    assert!(pack_pitched_bgra_to_u32(&rgba_unpadded[..8], 16, 4, 4, &mut packed).is_err());
    assert!(pack_pitched_bgra_to_u32(&[], usize::MAX, 1, 2, &mut packed).is_err());
    // Zero-dimension surfaces succeed cleanly.
    pack_pitched_bgra_to_u32(&[], 0, 0, 0, &mut packed).unwrap();
    assert!(packed.is_empty());

    // 4. Retention cap trimming.
    let mut big = Vec::<u8>::with_capacity(64 * 1024);
    big.extend_from_slice(&[1, 2, 3]);
    trim_scratch_if_oversized(&mut big, 4096);
    assert!(big.is_empty());
    assert!(big.capacity() <= 4096);

    // 5. SPIR-V word serialization parity.
    let words: Vec<u32> = (0..1024u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x0723_0203)
        .collect();
    let mut expected = Vec::with_capacity(words.len() * 4);
    for &w in &words {
        expected.extend_from_slice(&w.to_le_bytes());
    }
    assert_eq!(encode_spirv_words_le(&words), expected);
    let mut spv_buf = Vec::new();
    encode_spirv_words_le_into(&words, &mut spv_buf);
    assert_eq!(spv_buf, expected);
}

#[test]
fn zero_alloc_steady_state_10000_frames() {
    let mut tracker = RenderPassStateTracker::new();
    let mut batch = PassBatchScratch::new();
    let mut cbuf = CbufBindingCache::new();
    let mut key_buf = String::with_capacity(256);
    let mut stage_buf = Vec::with_capacity(64 * 256);
    let mut packed_buf = Vec::with_capacity(64 * 64);
    let mut spv_buf = Vec::with_capacity(256 * 4);

    let tic_desc = make_desc(42);
    let tsc_desc = make_desc(17);
    let rgba = vec![0x7Au8; 64 * 64 * 4];
    let raw_pitched = vec![0x55u8; 64 * 256];
    let spv_words = [0x0723_0203u32; 128];
    let overrides: &[(&str, f64)] = &[
        ("SHAPE_TIER", 2.0),
        ("SHAPE_DITHER", 1.0),
        ("SHAPE_SOLID", 1.0),
        ("VIBRANCY_MASK", 1.0),
    ];

    // Warm up once so all reusable buffers reach steady-state capacity.
    batch.begin_pass(16);
    let _ = stage_rgba_pitched_into(&rgba, 64, 64, 256, &mut stage_buf).unwrap();
    pack_pitched_bgra_to_u32(&raw_pitched, 256, 64, 64, &mut packed_buf).unwrap();
    semantic_entry_key_into("shape_fs", overrides, &mut key_buf);
    encode_spirv_words_le_into(&spv_words, &mut spv_buf);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for frame in 0..10_000u64 {
            tracker.reset();
            cbuf.reset();
            batch.begin_pass(16);
            batch.begin_batch();

            let _ = tracker.update_pipeline(0x1000);
            let _ = tracker.update_vertex_buffer(0, 0x2000, 1024);
            let _ = tracker.update_index_buffer(0x3000, 512, false);
            let _ = tracker.update_scissor(0, 0, 1920, 1080);
            let _ = tracker.update_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0);
            let dyn_offs = tracker.update_bind_group(0, 0x4000, &[(frame as u32 & 15) * 256]);
            acc = acc.wrapping_add(dyn_offs.map_or(0, |d| u64::from(d.as_slice()[0])));

            if !batch.has_tic_conflict(0, &tic_desc) {
                batch.write_tic(0, &tic_desc);
            }
            if !batch.has_tsc_conflict(1, &tsc_desc) {
                batch.write_tsc(1, &tsc_desc);
            }
            let _ = batch.write_ssbo_entry(0, 0x9000_0000, 256);
            let _ = batch.record_cmd_ssbo(0, true);
            acc = acc.wrapping_add(batch.dirty_tic_range().map_or(0, |r| r.len() as u64));

            let _ = cbuf.bind_vs(0, 0x5000, 256);
            let _ = cbuf.bind_fs(2, 0x6000, 64);

            semantic_entry_key_into("shape_fs", overrides, &mut key_buf);
            acc = acc.wrapping_add(key_buf.len() as u64);

            let staged = stage_rgba_pitched_into(&rgba, 64, 64, 256, &mut stage_buf).unwrap();
            pack_pitched_bgra_to_u32(staged, 256, 64, 64, &mut packed_buf).unwrap();
            encode_spirv_words_le_into(&spv_words, &mut spv_buf);
            acc = acc.wrapping_add(u64::from(packed_buf[0]) ^ u64::from(spv_buf[0]));
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "steady-state 10,000 frames allocated {allocs} times ({bytes} B)"
    );
    assert_eq!(
        bytes, 0,
        "steady-state 10,000 frames allocated {bytes} bytes"
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let is_release = !cfg!(debug_assertions);
    let pass_iters = if is_release { 4_000usize } else { 200usize };
    let cap_iters = if is_release { 60usize } else { 4usize };
    let key_iters = if is_release { 10_000usize } else { 500usize };

    // Workload 1: Render-pass batching (64 bind commands/pass, 4 textures, 2 samplers, 4 SSBOs).
    let mut pass_cmds = Vec::with_capacity(64);
    for i in 0..64usize {
        pass_cmds.push(SynthBindCmd {
            group: 0,
            tics: if i < 4 {
                vec![(i, make_desc((i + 1) as u8))]
            } else {
                vec![]
            },
            tscs: if i < 2 {
                vec![(i, make_desc((i + 10) as u8))]
            } else {
                vec![]
            },
            ssbos: if i % 16 == 0 {
                vec![(i / 16, 0x1_0000_0000 + (i as u64) * 256, 256)]
            } else {
                vec![]
            },
        });
    }
    let mut scratch = PassBatchScratch::new();
    let _ = run_optimized_batch_pass(&pass_cmds, &mut scratch);

    let run_pass_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        let mut bytes = 0usize;
        for _ in 0..pass_iters {
            let (rh, _, ub) = run_legacy_batch_pass(&pass_cmds);
            h ^= rh;
            bytes += ub;
        }
        (t0.elapsed().as_nanos(), h, bytes)
    };
    let run_pass_b = |sc: &mut PassBatchScratch| {
        let t0 = Instant::now();
        let mut h = 0u64;
        let mut bytes = 0usize;
        for _ in 0..pass_iters {
            let (rh, _, ub) = run_optimized_batch_pass(&pass_cmds, sc);
            h ^= rh;
            bytes += ub;
        }
        (t0.elapsed().as_nanos(), h, bytes)
    };
    let ((pa1, pah1, pab1), pa_allocs, pa_bytes) = measure_allocs(run_pass_a);
    let ((pb1, pbh1, pbb1), pb_allocs, pb_bytes) = measure_allocs(|| run_pass_b(&mut scratch));
    let (pa2, pah2, _) = run_pass_a();
    let (pb2, pbh2, _) = run_pass_b(&mut scratch);
    assert_eq!(pah1, pbh1);
    assert_eq!(pah2, pbh2);
    assert_eq!(pb_allocs, 0);
    assert_eq!(pb_bytes, 0);
    assert!(pa_allocs >= pass_iters);
    assert!(pbb1 < pab1);

    // Workload 2: 1920x1080 pitched BGRA capture readback packing.
    let cap_w = 1920usize;
    let cap_h = 1080usize;
    let cap_pitch = (cap_w * 4).div_ceil(256) * 256;
    let fake_vram: Vec<u8> = (0..cap_pitch * cap_h)
        .map(|i| (i.wrapping_mul(13) & 0xFF) as u8)
        .collect();
    let mut cap_raw = vec![0u8; cap_pitch * cap_h];
    let mut cap_packed = vec![0u32; cap_w * cap_h];

    let run_cap_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..cap_iters {
            let mut raw = vec![0u8; cap_pitch * cap_h];
            raw.copy_from_slice(&fake_vram);
            let mut pbuf = vec![0u32; cap_w * cap_h];
            let row_bytes = cap_w * 4;
            for y in 0..cap_h {
                let row_off = y * cap_pitch;
                let src_px = raw[row_off..row_off + row_bytes].as_chunks::<4>().0;
                let dst_row = &mut pbuf[y * cap_w..(y + 1) * cap_w];
                for (s, d) in src_px.iter().zip(dst_row.iter_mut()) {
                    *d = u32::from_le_bytes(*s);
                }
            }
            h ^= u64::from(pbuf[0]) ^ u64::from(pbuf[pbuf.len() - 1]);
        }
        (t0.elapsed().as_nanos(), h)
    };
    let run_cap_b = |raw: &mut Vec<u8>, pbuf: &mut Vec<u32>| {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..cap_iters {
            raw.copy_from_slice(&fake_vram);
            pack_pitched_bgra_to_u32(raw, cap_pitch, cap_w, cap_h, pbuf).unwrap();
            h ^= u64::from(pbuf[0]) ^ u64::from(pbuf[pbuf.len() - 1]);
        }
        (t0.elapsed().as_nanos(), h)
    };
    let ((ca1, cah1), ca_allocs, ca_bytes) = measure_allocs(run_cap_a);
    let ((cb1, cbh1), cb_allocs, cb_bytes) =
        measure_allocs(|| run_cap_b(&mut cap_raw, &mut cap_packed));
    let (ca2, cah2) = run_cap_a();
    let (cb2, cbh2) = run_cap_b(&mut cap_raw, &mut cap_packed);
    assert_eq!(cah1, cbh1);
    assert_eq!(cah2, cbh2);
    assert_eq!(cb_allocs, 0);
    assert_eq!(cb_bytes, 0);
    assert!(ca_allocs >= cap_iters * 2);

    // Workload 3: Semantic WGSL override key formatting (8 constants).
    let overrides: &[(&str, f64)] = &[
        ("VIBRANCY_MASK", 1.0),
        ("SHAPE_TIER", 2.0),
        ("BLUR_TILE_MODE", 1.0),
        ("SHAPE_DITHER", 1.0),
        ("SHAPE_SOLID", 1.0),
        ("SHAPE_BANDS", 3.0),
        ("BLUR_BLOCK", 4.0),
        ("SHAPE_ROUNDED_CLIP", 1.0),
    ];
    let mut key_scratch = String::with_capacity(256);
    semantic_entry_key_into("shape_fs", overrides, &mut key_scratch);

    let run_key_a = || {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..key_iters {
            let s = legacy_semantic_entry_key("shape_fs", overrides);
            h ^= fnv1a64(s.as_bytes());
        }
        (t0.elapsed().as_nanos(), h)
    };
    let run_key_b = |buf: &mut String| {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..key_iters {
            semantic_entry_key_into("shape_fs", overrides, buf);
            h ^= fnv1a64(buf.as_bytes());
        }
        (t0.elapsed().as_nanos(), h)
    };
    let ((ka1, kah1), ka_allocs, ka_bytes) = measure_allocs(run_key_a);
    let ((kb1, kbh1), kb_allocs, kb_bytes) = measure_allocs(|| run_key_b(&mut key_scratch));
    let (ka2, kah2) = run_key_a();
    let (kb2, kbh2) = run_key_b(&mut key_scratch);
    assert_eq!(kah1, kbh1);
    assert_eq!(kah2, kbh2);
    assert_eq!(kb_allocs, 0);
    assert_eq!(kb_bytes, 0);
    assert!(ka_allocs >= key_iters * 2);

    // Print concise paired ABAB report for PR evidence.
    println!(
        "ABAB_PASS_BATCH iters={pass_iters} A1_ns={pa1} B1_ns={pb1} A2_ns={pa2} B2_ns={pb2} A_allocs={pa_allocs}({pa_bytes}B) B_allocs={pb_allocs}({pb_bytes}B) A_vram_B={pab1} B_vram_B={pbb1}"
    );
    println!(
        "ABAB_CAPTURE_1080P iters={cap_iters} A1_ns={ca1} B1_ns={cb1} A2_ns={ca2} B2_ns={cb2} A_allocs={ca_allocs}({ca_bytes}B) B_allocs={cb_allocs}({cb_bytes}B)"
    );
    println!(
        "ABAB_SEMANTIC_KEY iters={key_iters} A1_ns={ka1} B1_ns={kb1} A2_ns={ka2} B2_ns={kb2} A_allocs={ka_allocs}({ka_bytes}B) B_allocs={kb_allocs}({kb_bytes}B)"
    );
}
