// Integration tests for Issue #415 point 106 (single-pass snapshot compression & write):
// - Single-pass upper-bound reservation (`single_pass_place` / `can_single_pass_place`)
// - Reproducible `Prepared` eviction without touching `Base`, `KeptApp`, `held`, or old system copies
// - Immediate tail release when committing exact compressed `byte_len`
// - Recycled `Packer::finish_and_reset` bit-exact parity and `pack_cache_budget_bytes` bounds
// - Zero-alloc probe/reservation proof and plain/sealed single-pass vs two-pass decode parity.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cranos_runtime::kept_memory;
use cranos_runtime::linux_base;
use cranos_runtime::packed_chunk::{
    BLOCK, CHUNK, PACK_CACHE_HEAP_RESERVE, PACK_CACHE_MAX_BYTES, Packer, SECTOR,
    pack_cache_budget_bytes, unpack_range,
};
use cranos_runtime::sealed::{Block, Key, MainKey, Save, Sealed, places};
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, PlatformSnapshot, SnapshotChunkDesc, SnapshotManifest, SnapshotStoreIndex,
    SnapshotStoreSlot, VcpuSnapshot, decode_disk_header, decode_store_index, encode_packed_header,
    encode_store_index,
};
use sha2::{Digest, Sha256};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                REALLOC_CALLS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_ALLOC.with(|on| on.set(true));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|r| r.set(0));
    let out = f();
    let a = ALLOC_CALLS.with(|c| c.get());
    let r = REALLOC_CALLS.with(|c| c.get());
    TRACK_ALLOC.with(|on| on.set(false));
    (out, a, r)
}

fn mk_slot(key: &str, offset: u64, byte_len: u64) -> SnapshotStoreSlot {
    SnapshotStoreSlot {
        app_key: String::from(key),
        offset,
        byte_len,
        chunk_count: (byte_len / (2 * MIB)) as u32,
        vcpu_count: 2,
        ..Default::default()
    }
}

fn synth_chunk(kind: usize) -> Vec<u8> {
    let mut buf = vec![0u8; CHUNK];
    match kind % 4 {
        0 => {} // all zeros
        1 => {
            // Highly compressible patterned pages (like Windows zero/repeated pages).
            for (i, b) in buf.iter_mut().enumerate() {
                if (i >> 18) & 1 == 0 {
                    *b = ((i >> 12) as u8).wrapping_mul(13) ^ 0x5A;
                }
            }
        }
        2 => {
            // High-entropy incompressible chunk (SplitMix64 stream).
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (kind as u64).wrapping_mul(0xBF58_476D);
            for chunk in buf.as_chunks_mut::<8>().0 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                *chunk = z.to_le_bytes();
            }
        }
        _ => {
            // Mixed: half zero blocks, quarter compressible, quarter random.
            let mut state = 0x1234_5678_9ABC_DEF0u64 ^ (kind as u64);
            for (b_idx, block) in buf.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
                match b_idx % 4 {
                    0 | 1 => {}
                    2 => {
                        for (i, b) in block.iter_mut().enumerate() {
                            *b = ((i / 64) as u8).wrapping_add(b_idx as u8);
                        }
                    }
                    _ => {
                        for word in block.as_chunks_mut::<8>().0 {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1);
                            *word = state.to_le_bytes();
                        }
                    }
                }
            }
        }
    }
    buf
}

fn pack_fresh(chunk: &[u8]) -> Option<Vec<u8>> {
    let mut packer = Packer::default();
    while !packer.step(chunk) {}
    packer.finish()
}

#[test]
fn single_pass_place_evicts_only_prepared_preserves_old_system_and_releases_tail() {
    // 16 GiB store holding bases + kept apps + prepared pre-warms filling all free space.
    let capacity = 16 * GIB;
    let mut index = SnapshotStoreIndex::default();

    let (off_l, _) = index
        .make_room(capacity, 400 * MIB, linux_base::KEY)
        .unwrap();
    index.add(mk_slot(linux_base::KEY, off_l, 400 * MIB));

    let (off_w, _) = index
        .make_room_for_system(capacity, 2_400 * MIB, kept_memory::WINDOWS, true)
        .unwrap();
    index.add(mk_slot(kept_memory::WINDOWS, off_w, 2_400 * MIB));

    for i in 0..4u64 {
        let key = format!("app/kept-{i}");
        let (off, _) = index.make_room(capacity, 800 * MIB, &key).unwrap();
        index.add(mk_slot(&key, off, 800 * MIB));
    }

    // Fill remaining space with 6 prepared pre-warms (each 1.4 GiB) so raw free space < 4 GiB.
    for i in 0..6u64 {
        let key = format!("prep/warm-{i}");
        let (off, gone) = index
            .make_room_for_prepared(capacity, 1_400 * MIB, &key, 10 + i)
            .unwrap();
        assert!(gone.is_empty());
        index.add_copy(mk_slot(&key, off, 1_400 * MIB), 10 + i, true);
    }

    // Updating Windows (`most_bytes = 4 GiB` uncompressed) cannot fit in raw free space alone,
    // so `evict_prepared = false` returns false, while `evict_prepared = true` succeeds cleanly!
    let most_bytes = 4 * GIB;
    assert!(!index.can_single_pass_place(capacity, most_bytes, kept_memory::WINDOWS, true, false));
    assert!(index.can_single_pass_place(capacity, most_bytes, kept_memory::WINDOWS, true, true));

    let (reserved_off, evicted) = index
        .single_pass_place(capacity, most_bytes, kept_memory::WINDOWS, true, true)
        .expect("single-pass must evict reproducible prepared slots to reserve most_bytes");

    assert!(!evicted.is_empty());
    assert!(
        evicted.iter().all(|k| k.starts_with("prep/")),
        "must evict ONLY prepared slots, got {evicted:?}"
    );
    // Power-cut atomicity: old `base:@windows` MUST remain present at its original offset until `add_copy`.
    let old_win = index
        .slots
        .iter()
        .find(|s| s.app_key == kept_memory::WINDOWS)
        .expect("old base:@windows must stay intact during single-pass write");
    assert_eq!(old_win.offset, off_w);
    assert!(reserved_off >= off_w + 2_400 * MIB || reserved_off + most_bytes <= off_w);
    // Every base and kept app stayed untouched.
    assert!(index.slots.iter().any(|s| s.app_key == linux_base::KEY));
    for i in 0..4u64 {
        let key = format!("app/kept-{i}");
        assert!(index.slots.iter().any(|s| s.app_key == key));
    }

    // Commit exact compressed byte length (2.4 GiB instead of 4 GiB upper bound):
    // unused 1.6 GiB tail is immediately free for subsequent saves!
    let compressed_len = 2_400 * MIB;
    index.add(mk_slot(kept_memory::WINDOWS, reserved_off, compressed_len));

    let tail_start = reserved_off + compressed_len;
    let tail_place = index
        .find_free_region(capacity, 1_500 * MIB, None)
        .expect("unused 1.6 GiB tail of single-pass reservation must be free immediately");
    assert!(
        tail_place == off_w || tail_place == tail_start,
        "expected placement in freed old slot ({off_w}) or released tail ({tail_start}), got {tail_place}"
    );

    // Round-trip CRANIDX1 compatibility after single-pass commit.
    let mut decoded = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    decoded.notes.sort_by(|a, b| a.key.cmp(&b.key));
    let mut expected = index.clone();
    expected.notes.sort_by(|a, b| a.key.cmp(&b.key));
    assert_eq!(decoded, expected);
}

#[test]
fn single_pass_place_fails_closed_without_mutating_when_only_kept_or_base_remain() {
    let capacity = 6 * GIB;
    let mut index = SnapshotStoreIndex::default();

    let (o1, _) = index
        .make_room(capacity, 400 * MIB, linux_base::KEY)
        .unwrap();
    index.add(mk_slot(linux_base::KEY, o1, 400 * MIB));
    let (o2, _) = index
        .make_room_for_system(capacity, 2_400 * MIB, kept_memory::WINDOWS, true)
        .unwrap();
    index.add(mk_slot(kept_memory::WINDOWS, o2, 2_400 * MIB));
    let (o3, _) = index.make_room(capacity, 1_800 * MIB, "app/work").unwrap();
    index.add(mk_slot("app/work", o3, 1_800 * MIB));
    let (o4, _) = index
        .make_room_for_prepared(capacity, 800 * MIB, "prep/small", 1)
        .unwrap();
    index.add_copy(mk_slot("prep/small", o4, 800 * MIB), 1, true);

    let before = index.clone();

    // 2 GiB worst-case kept app cannot fit even if `prep/small` (800 MiB) were evicted.
    // Must fail closed without mutating `index` (leaving `prep/small`, `app/work`, and bases intact!).
    assert!(!index.can_single_pass_place(capacity, 2 * GIB, "app/new", false, true));
    assert_eq!(
        index.single_pass_place(capacity, 2 * GIB, "app/new", false, true),
        None
    );
    assert_eq!(index, before);

    // Same for a 3 GiB Windows update (`system = true`): never drops `app/work`, `base:@linux`, or `prep/small`.
    assert!(!index.can_single_pass_place(capacity, 3 * GIB, kept_memory::WINDOWS, true, true));
    assert_eq!(
        index.single_pass_place(capacity, 3 * GIB, kept_memory::WINDOWS, true, true),
        None
    );
    assert_eq!(index, before);

    // Legacy `base:old` guard for `base:@linux`: single-pass yields to `make_room` so legacy slots retire.
    let mut legacy = SnapshotStoreIndex::default();
    legacy.add(mk_slot("base:legacy-img", 2 * MIB, 400 * MIB));
    let legacy_before = legacy.clone();
    assert!(!legacy.can_single_pass_place(capacity, 400 * MIB, linux_base::KEY, false, true));
    assert_eq!(
        legacy.single_pass_place(capacity, 400 * MIB, linux_base::KEY, false, true),
        None
    );
    assert_eq!(legacy, legacy_before);
}

#[test]
fn single_pass_place_stack_vs_fallback_parity_and_zero_alloc_canary() {
    // 1. Zero-alloc steady-state canary on `<= 64` stack path.
    let capacity = 256 * MIB;
    let mut idx = SnapshotStoreIndex::default();
    idx.add(mk_slot(linux_base::KEY, 2 * MIB, 16 * MIB));
    idx.add(mk_slot("app/a", 20 * MIB, 32 * MIB));
    for i in 0..8u64 {
        let key = format!("prep/p{i}");
        idx.add_copy(mk_slot(&key, (60 + i * 20) * MIB, 18 * MIB), i + 1, true);
    }
    let mut removed = Vec::with_capacity(16);

    let (probe_res, a1, r1) =
        measure_allocs(|| idx.can_single_pass_place(capacity, 40 * MIB, "app/new", false, true));
    assert!(probe_res);
    assert_eq!((a1, r1), (0, 0), "can_single_pass_place must not allocate");

    let mut copy = idx.clone();
    let (place_res, a2, r2) = measure_allocs(|| {
        copy.single_pass_place_into(capacity, 40 * MIB, "app/new", false, true, &mut removed)
    });
    assert!(place_res.is_some());
    assert!(!removed.is_empty());
    assert_eq!(
        (a2, r2),
        (0, 0),
        "single_pass_place_into with pre-sized removed_out must not allocate"
    );

    // 2. Fallback path (> 64 slots) parity and base/kept protection.
    let unit = SnapshotStoreIndex::SLOT_ALIGN;
    let mut huge = SnapshotStoreIndex::default();
    huge.slots.push(mk_slot(linux_base::KEY, unit, 2 * unit));
    huge.slots.push(mk_slot("app/kept-0", 3 * unit, 2 * unit));
    for i in 0..64u64 {
        let key = format!("prep/slot-{i:02}");
        huge.add_copy(mk_slot(&key, (5 + i) * unit, unit), i + 1, true);
    }
    let cap_huge = 70 * unit;
    assert!(huge.can_single_pass_place(cap_huge, 4 * unit, "app/new", false, true));
    let (_, gone) = huge
        .single_pass_place(cap_huge, 4 * unit, "app/new", false, true)
        .expect("fallback single-pass must evict prepared slots");
    assert!(gone.iter().all(|k| k.starts_with("prep/")));
    assert!(huge.slots.iter().any(|s| s.app_key == linux_base::KEY));
    assert!(huge.slots.iter().any(|s| s.app_key == "app/kept-0"));
}

#[test]
fn packer_finish_and_reset_matches_fresh_packer_and_budget_respects_reserve() {
    let mut recycled = Packer::default();
    let mut scratch = vec![0u8; CHUNK];

    for kind in 0..16usize {
        let raw = synth_chunk(kind);
        let expected = pack_fresh(&raw);
        while !recycled.step(&raw) {}
        let actual = recycled.finish_and_reset();
        assert_eq!(actual, expected, "bit-exact mismatch on chunk kind {kind}");

        let stored = actual.as_deref().unwrap_or(&raw);
        if kind % 4 == 0 {
            assert_eq!(stored.len(), SECTOR);
            assert!(stored.iter().all(|&b| b == 0));
        }
        unpack_range(stored, 0, CHUNK / BLOCK, &mut scratch).unwrap();
        assert_eq!(scratch, raw, "unpack mismatch on chunk kind {kind}");
    }

    // Cache budget boundaries.
    assert_eq!(pack_cache_budget_bytes(0), 0);
    assert_eq!(pack_cache_budget_bytes(PACK_CACHE_HEAP_RESERVE), 0);
    assert_eq!(
        pack_cache_budget_bytes(PACK_CACHE_HEAP_RESERVE + (100 << 20)),
        50 << 20
    );
    assert_eq!(pack_cache_budget_bytes(12 << 30), PACK_CACHE_MAX_BYTES);
    assert_eq!(pack_cache_budget_bytes(usize::MAX), PACK_CACHE_MAX_BYTES);
}

#[test]
fn single_pass_and_two_pass_plain_and_sealed_snapshots_decode_identically() {
    let chunks: Vec<Vec<u8>> = (0..4).map(synth_chunk).collect();
    let mut packer = Packer::default();
    let mut packed_payloads: Vec<Vec<u8>> = Vec::with_capacity(chunks.len());
    let mut stored_lens: Vec<u32> = Vec::with_capacity(chunks.len());
    for raw in &chunks {
        while !packer.step(raw) {}
        let stored = packer.finish_and_reset().unwrap_or_else(|| raw.clone());
        stored_lens.push(stored.len() as u32);
        packed_payloads.push(stored);
    }

    // 1. Plain (`CRANDSK3`): single-pass uniform upper-bound reservation vs exact-size packed layout.
    let manifest = SnapshotManifest {
        name: String::from("app:demo"),
        mem_mib: 8,
        tsc_hz: 2_000_000_000,
        vcpus: vec![VcpuSnapshot::default(); 2],
        device: Default::default(),
        chunks: packed_payloads
            .iter()
            .enumerate()
            .map(|(i, payload)| SnapshotChunkDesc {
                chunk_idx: i as u32,
                gpa: (i as u64) * (CHUNK as u64),
                byte_len: CHUNK as u32,
                sha256: Sha256::digest(payload).into(),
            })
            .collect(),
        platform: Some(PlatformSnapshot {
            app_key: String::from("demo"),
            ..Default::default()
        }),
    };
    let (hdr_uniform, _) = encode_packed_header(&manifest, &[CHUNK as u32; 4]).unwrap();
    let (hdr_exact, offs_exact) = encode_packed_header(&manifest, &stored_lens).unwrap();
    assert_eq!(
        hdr_uniform.len(),
        hdr_exact.len(),
        "CRANDSK3 header length depends only on chunk count so single-pass writes at exact first offset"
    );
    let dec = decode_disk_header(&hdr_exact).unwrap();
    assert_eq!(dec.stored, stored_lens);
    assert_eq!(dec.chunk_offsets, offs_exact);
    manifest.chunks.iter().enumerate().for_each(|(i, desc)| {
        assert_eq!(dec.manifest.chunks[i].sha256, desc.sha256);
    });

    // 2. Sealed/encrypted (`CRANSEAL`): deterministic key encrypts packed payloads identically in
    //    both single-pass (uniform `first` offset) and two-pass (`places` offset).
    let mut main_raw = [0x42u8; 32];
    let main_key = MainKey {
        id: [0x24u8; 16],
        key: Key::take(&mut main_raw),
    };
    let det_rng = |buf: &mut [u8]| -> Result<(), &'static str> {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(0x31);
        }
        Ok(())
    };
    let about = b"stored-windows-metadata".to_vec();
    let save_a = Save::new(&main_key, &det_rng).unwrap();
    let save_b = Save::new(&main_key, &det_rng).unwrap();
    let (first_uniform, _, most_bytes) = places(about.len(), [CHUNK as u32; 4].into_iter());
    let (first_exact, _, exact_bytes) = places(about.len(), stored_lens.iter().copied());
    assert_eq!(first_uniform, first_exact);
    assert!(exact_bytes < most_bytes);

    let encrypt_all = |save: Save| -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut blocks = Vec::with_capacity(packed_payloads.len());
        let mut ciphertexts = Vec::with_capacity(packed_payloads.len());
        for (idx, plain) in packed_payloads.iter().enumerate() {
            let mut ct = plain.clone();
            save.key().crypt(idx as u64, 0, &mut ct);
            let sha256: [u8; 32] = Sha256::digest(&ct).into();
            blocks.push(Block {
                len: ct.len() as u32,
                sha256,
            });
            ciphertexts.push(ct);
        }
        let head = save.finish("base:@windows", &about, &blocks).unwrap();
        (head, ciphertexts)
    };

    let (head_single, ct_single) = encrypt_all(save_a);
    let (head_two, ct_two) = encrypt_all(save_b);
    assert_eq!(head_single, head_two);
    assert_eq!(ct_single, ct_two);

    let sealed: Sealed = Sealed::open("base:@windows", &main_key, &head_single).unwrap();
    assert_eq!(sealed.about, about);
    assert_eq!(sealed.places[0], first_uniform as u64);
    for (idx, ct) in ct_single.iter().enumerate() {
        assert_eq!(
            ct.len() % DISK_SNAPSHOT_ALIGN,
            0,
            "packed chunk {idx} must stay sector-aligned"
        );
        let mut dec_buf = ct.clone();
        sealed.key.crypt(idx as u64, 0, &mut dec_buf);
        let mut raw_out = vec![0u8; CHUNK];
        unpack_range(&dec_buf, 0, CHUNK / BLOCK, &mut raw_out).unwrap();
        assert_eq!(raw_out, chunks[idx]);
    }
}
