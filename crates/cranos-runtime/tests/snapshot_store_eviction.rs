// Integration tests for Issue #415 point 103:
// - Snapshot store base-container protection (`base:*` never leaves for a kept program)
// - Deterministic eviction priority (`Prepared` -> oldest unheld `KeptApp` LRU; `Base` protected)
// - Growable store capacity beyond 8 GiB for stored containers + 10 kept programs
// - Backward compatibility with existing 8 GiB `CRANIDX1` headers and `/vm/snapshots` telemetry.

use cranos_runtime::container_shaders;
use cranos_runtime::kept_memory;
use cranos_runtime::linux_base;
use cranos_runtime::snapshot_store_init::{
    DEMAND_GROWTH_STEP_BYTES, MAX_AUTO_CAP_BYTES, MAX_GROWTH_CAP_BYTES, TARGET_KEPT_PROGRAMS,
    free_space_reserve, plan_demand_growth, plan_growth, plan_store_size, recommended_store_bytes,
};
use cranos_runtime::storage_vfs_hotpath::write_snapshot_store_status_json;
use cranos_runtime::vm_snapshot::{
    SnapshotStoreIndex, SnapshotStoreSlot, SnapshotStoreUsage, SnapshotTier, decode_store_index,
    encode_store_index,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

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

fn slot_keys(index: &SnapshotStoreIndex) -> Vec<&str> {
    index.slots.iter().map(|s| s.app_key.as_str()).collect()
}

fn assert_no_overlap(index: &SnapshotStoreIndex, capacity: u64) {
    let mut spans: Vec<(u64, u64, &str)> = index
        .slots
        .iter()
        .map(|s| {
            let aligned_end = s
                .offset
                .saturating_add(s.byte_len)
                .div_ceil(SnapshotStoreIndex::SLOT_ALIGN)
                * SnapshotStoreIndex::SLOT_ALIGN;
            assert!(
                s.offset >= SnapshotStoreIndex::DATA_BASE_OFFSET,
                "slot {} overlaps header",
                s.app_key
            );
            assert!(
                aligned_end <= capacity,
                "slot {} exceeds capacity {}",
                s.app_key,
                capacity
            );
            (s.offset, aligned_end, s.app_key.as_str())
        })
        .collect();
    spans.sort_unstable_by_key(|&(start, _, _)| start);
    for pair in spans.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0,
            "overlap between {} [{}, {}) and {} [{}, {})",
            pair[0].2,
            pair[0].0,
            pair[0].1,
            pair[1].2,
            pair[1].0,
            pair[1].1
        );
    }
}

#[test]
fn ten_kept_apps_under_tight_capacity_never_evict_base_containers_and_evict_lru() {
    // Tight 8 GiB store holding stored containers (`base:@linux` 390 MiB, `base:@windows` 2.4 GiB,
    // `base:@shaders` 128 MiB) plus a prepared app, followed by 14 sequential 700-900 MiB kept apps.
    let capacity = 8 * GIB;
    let mut index = SnapshotStoreIndex::default();

    for (base_key, size) in [
        (linux_base::KEY, 390 * MIB),
        (kept_memory::WINDOWS, 2_458 * MIB),
        (container_shaders::RECORD, 128 * MIB),
    ] {
        let (off, gone) = index.make_room(capacity, size, base_key).unwrap();
        assert!(gone.is_empty());
        index.add(mk_slot(base_key, off, size));
    }

    // Add two pre-warmed prepared apps: these must leave before any kept program.
    for (prep_key, version) in [("prep/calc", 10u64), ("prep/notes", 11u64)] {
        let (off, gone) = index
            .make_room_for_prepared(capacity, 600 * MIB, prep_key, version)
            .unwrap();
        assert!(gone.is_empty());
        index.add_copy(mk_slot(prep_key, off, 600 * MIB), version, true);
    }

    let mut all_evicted = Vec::new();
    for i in 0..14u64 {
        let app_key = format!("app/program-{i:02}");
        let size = (650 + (i % 4) * 80) * MIB; // 650..890 MiB (realistic 600-900 MiB range)
        let (off, gone) = index
            .make_room(capacity, size, &app_key)
            .expect("should make room by evicting prepared/oldest kept apps");

        // Every eviction must be either prepared or kept — NEVER a base container.
        for evicted in &gone {
            assert!(
                !evicted.starts_with("base:"),
                "base container {evicted} was evicted for {app_key}!"
            );
        }
        all_evicted.extend(gone);
        index.add_copy(mk_slot(&app_key, off, size), 100 + i, false);
        assert_no_overlap(&index, capacity);

        // All three stored containers must remain present after every single save.
        let present = slot_keys(&index);
        assert!(present.contains(&linux_base::KEY));
        assert!(present.contains(&kept_memory::WINDOWS));
        assert!(present.contains(&container_shaders::RECORD));
    }

    // Both prepared apps must have been evicted before any kept app left.
    assert!(all_evicted.len() >= 8, "expected evictions under 8 GiB cap");
    assert_eq!(all_evicted[0], "prep/calc");
    assert_eq!(all_evicted[1], "prep/notes");

    // Kept apps must have been evicted in strict deterministic LRU order (00, 01, 02, ...).
    let evicted_kept: Vec<&str> = all_evicted.iter().skip(2).map(String::as_str).collect();
    for (rank, key) in evicted_kept.iter().enumerate() {
        assert_eq!(
            *key,
            format!("app/program-{rank:02}"),
            "expected deterministic LRU order at eviction #{rank}, got {evicted_kept:?}"
        );
    }
}

#[test]
fn fail_closed_when_only_base_or_held_slots_remain() {
    let capacity = 4 * GIB;
    let mut index = SnapshotStoreIndex::default();

    let (off_l, _) = index
        .make_room(capacity, 400 * MIB, linux_base::KEY)
        .unwrap();
    index.add(mk_slot(linux_base::KEY, off_l, 400 * MIB));
    let (off_w, _) = index
        .make_room_for_system(capacity, 2_458 * MIB, kept_memory::WINDOWS, true)
        .unwrap();
    index.add(mk_slot(kept_memory::WINDOWS, off_w, 2_458 * MIB));
    let (off_h, _) = index.make_room(capacity, 800 * MIB, "app/locked").unwrap();
    index.add(mk_slot("app/locked", off_h, 800 * MIB));
    index.held.push(String::from("app/locked"));

    let snapshot_before = index.clone();

    // Only ~430 MiB free remains; a 700 MiB kept app must fail closed and leave every base + held slot intact.
    assert_eq!(index.make_room(capacity, 700 * MIB, "app/new"), None);
    assert_eq!(index, snapshot_before);

    // Even if an existing unheld kept app tries to grow beyond all non-base space, only its own
    // stale entry is dropped; every base and held slot remains intact.
    let (off_s, _) = index.make_room(capacity, 200 * MIB, "app/small").unwrap();
    index.add(mk_slot("app/small", off_s, 200 * MIB));
    assert_eq!(index.make_room(capacity, 900 * MIB, "app/small"), None);
    assert_eq!(
        slot_keys(&index),
        vec![linux_base::KEY, kept_memory::WINDOWS, "app/locked"]
    );
}

#[test]
fn saving_base_container_evicts_oldest_kept_apps_and_protects_sibling_bases() {
    let capacity = 8 * GIB;
    let mut index = SnapshotStoreIndex::default();

    // Start with `base:@linux` plus 8 kept apps filling almost the entire 8 GiB store.
    let (off_l, _) = index
        .make_room(capacity, 390 * MIB, linux_base::KEY)
        .unwrap();
    index.add(mk_slot(linux_base::KEY, off_l, 390 * MIB));
    for i in 0..8u64 {
        let key = format!("app/kept-{i:02}");
        let (off, gone) = index.make_room(capacity, 800 * MIB, &key).unwrap();
        assert!(gone.is_empty());
        index.add(mk_slot(&key, off, 800 * MIB));
    }

    // Saving `base:@windows` (2.4 GiB) evicts the oldest kept apps in LRU order while preserving `base:@linux`.
    let (off_w, evicted) = index
        .make_room_for_system(capacity, 2_458 * MIB, kept_memory::WINDOWS, true)
        .expect("Windows base container should evict oldest kept apps");
    assert!(!evicted.is_empty());
    assert!(evicted.iter().all(|k| !k.starts_with("base:")));
    assert_eq!(evicted[0], "app/kept-00");
    if evicted.len() >= 2 {
        assert_eq!(evicted[1], "app/kept-01");
    }
    index.add(mk_slot(kept_memory::WINDOWS, off_w, 2_458 * MIB));
    assert!(slot_keys(&index).contains(&linux_base::KEY));
    assert!(slot_keys(&index).contains(&kept_memory::WINDOWS));
    assert_no_overlap(&index, capacity);

    // Updating `base:@linux` when a tiny store only fits `base:@windows` + `base:@linux` never evicts `base:@windows`.
    let tiny_cap = 3 * GIB;
    let mut tiny = SnapshotStoreIndex::default();
    let (o1, _) = tiny
        .make_room(tiny_cap, 400 * MIB, linux_base::KEY)
        .unwrap();
    tiny.add(mk_slot(linux_base::KEY, o1, 400 * MIB));
    let (o2, _) = tiny
        .make_room_for_system(tiny_cap, 2_400 * MIB, kept_memory::WINDOWS, true)
        .unwrap();
    tiny.add(mk_slot(kept_memory::WINDOWS, o2, 2_400 * MIB));
    let before = tiny.clone();
    assert_eq!(tiny.make_room(tiny_cap, 1_000 * MIB, linux_base::KEY), None);
    assert_eq!(tiny, before);
}

#[test]
fn fallback_planner_above_stack_limit_matches_base_protection() {
    // Populate > 64 slots to exercise `make_room_fallback` and `make_room_for_system` fallback.
    let unit = SnapshotStoreIndex::SLOT_ALIGN;
    let mut index = SnapshotStoreIndex::default();
    index.slots.push(SnapshotStoreSlot {
        app_key: String::from(linux_base::KEY),
        offset: unit,
        byte_len: 2 * unit,
        generation: 1,
        ..Default::default()
    });
    for i in 0..65u64 {
        index.slots.push(SnapshotStoreSlot {
            app_key: format!("app/slot-{i:02}"),
            offset: (3 + i) * unit,
            byte_len: unit,
            generation: i + 2,
            ..Default::default()
        });
    }
    let capacity = 68 * unit;
    let mut kept_test = index.clone();
    let (_, gone) = kept_test
        .make_room(capacity, 3 * unit, "app/new")
        .expect("fallback path must evict oldest kept slots");
    assert!(gone.iter().all(|k| !k.starts_with("base:")));
    assert_eq!(gone[0], "app/slot-00");
    assert!(slot_keys(&kept_test).contains(&linux_base::KEY));

    // Requesting more than total non-base capacity must fail without evicting `base:@linux`.
    let mut base_only = SnapshotStoreIndex::default();
    for i in 0..65u64 {
        base_only.slots.push(SnapshotStoreSlot {
            app_key: format!("base:@s{i:02}"),
            offset: (1 + i) * unit,
            byte_len: unit,
            generation: i + 1,
            ..Default::default()
        });
    }
    assert_eq!(base_only.make_room(66 * unit, unit, "app/blocked"), None);
    assert_eq!(base_only.slots.len(), 65);
}

#[test]
fn legacy_8_gib_store_grows_compatibly_and_holds_bases_plus_ten_kept_programs() {
    // 1. Verify sizing math for 10 installed/kept programs + stored containers exceeds old 8 GiB cap.
    let linux_only_10 = recommended_store_bytes(false, TARGET_KEPT_PROGRAMS);
    let full_10 = recommended_store_bytes(true, TARGET_KEPT_PROGRAMS);
    assert!(linux_only_10 > 8 * GIB, "linux+10 apps = {linux_only_10}");
    assert!(full_10 > 12 * GIB && full_10 <= MAX_AUTO_CAP_BYTES);

    // 2. An existing 8 GiB store on a 64 GiB / 1 TiB host grows automatically to 16 GiB.
    let existing_cap = 8 * GIB;
    let grown_cap = plan_growth(existing_cap, 400 * GIB, 1024 * GIB, 64 * GIB)
        .expect("existing 8 GiB store should grow to 16 GiB");
    assert_eq!(grown_cap, MAX_AUTO_CAP_BYTES);

    // 3. Build an existing 8 GiB store index, serialize to CRANIDX1, decode, then keep using it at 16 GiB.
    let mut index = SnapshotStoreIndex {
        seq: 42,
        ..Default::default()
    };
    let (o_l, _) = index
        .make_room(existing_cap, 390 * MIB, linux_base::KEY)
        .unwrap();
    index.add(mk_slot(linux_base::KEY, o_l, 390 * MIB));
    let (o_w, _) = index
        .make_room_for_system(existing_cap, 2_458 * MIB, kept_memory::WINDOWS, true)
        .unwrap();
    index.add(mk_slot(kept_memory::WINDOWS, o_w, 2_458 * MIB));
    let (o_s, _) = index
        .make_room_for_system(existing_cap, 128 * MIB, container_shaders::RECORD, true)
        .unwrap();
    index.add(mk_slot(container_shaders::RECORD, o_s, 128 * MIB));
    for i in 0..4u64 {
        let key = format!("app/existing-{i:02}");
        let (off, gone) = index.make_room(existing_cap, 750 * MIB, &key).unwrap();
        assert!(gone.is_empty());
        index.add(mk_slot(&key, off, 750 * MIB));
    }

    let encoded_8g = encode_store_index(&index).expect("CRANIDX1 encode");
    let mut mounted_16g = decode_store_index(&encoded_8g).expect("CRANIDX1 decode");
    assert_eq!(mounted_16g, index);

    // After growing to 16 GiB, all 4 existing apps + 3 bases stay at their original offsets,
    // and 6 more 800-900 MiB kept programs (10 kept programs total!) fit with ZERO evictions.
    for i in 4..10u64 {
        let key = format!("app/existing-{i:02}");
        let size = (800 + (i % 2) * 100) * MIB;
        let (off, gone) = mounted_16g
            .make_room(grown_cap, size, &key)
            .expect("16 GiB store should fit bases + 10 kept apps");
        assert!(
            gone.is_empty(),
            "unexpected eviction on 16 GiB store: {gone:?}"
        );
        mounted_16g.add(mk_slot(&key, off, size));
    }
    assert_no_overlap(&mounted_16g, grown_cap);

    let encoded_16g = encode_store_index(&mounted_16g).expect("CRANIDX1 encode 16 GiB");
    let decoded_16g = decode_store_index(&encoded_16g).expect("CRANIDX1 decode 16 GiB");
    assert_eq!(decoded_16g, mounted_16g);

    let usage = decoded_16g.usage_summary();
    assert_eq!(usage.base_slots, 3);
    assert_eq!(usage.kept_slots, 10);
    assert_eq!(usage.prepared_slots, 0);
    assert_eq!(usage.base_bytes, (390 + 2_458 + 128) * MIB);
    assert_eq!(
        usage.total_bytes,
        usage.base_bytes + usage.kept_bytes + usage.prepared_bytes
    );

    // 4. Under pressure past 16 GiB, demand growth expands in 4 GiB steps up to 32 GiB while
    //    always preserving the partition safety reserve and taking at most half of usable space.
    let next_cap = plan_demand_growth(
        grown_cap,
        usage.total_bytes,
        900 * MIB,
        400 * GIB,
        1024 * GIB,
        64 * GIB,
    )
    .expect("demand growth should expand past 16 GiB");
    assert_eq!(next_cap, grown_cap + DEMAND_GROWTH_STEP_BYTES);
    assert!(next_cap <= MAX_GROWTH_CAP_BYTES);

    // Safety reserve check on tight disk (only 2.5 GiB free on 100 GiB disk -> 2 GiB reserve, 512 MiB usable, max_add 256 MiB < 512 MiB).
    let tight_free = free_space_reserve(100 * GIB) + 512 * MIB;
    assert_eq!(
        plan_demand_growth(8 * GIB, 7 * GIB, 900 * MIB, tight_free, 100 * GIB, 16 * GIB),
        None
    );

    // Baseline new-store creation on 32 GiB host with large disk gets 16 GiB.
    assert_eq!(
        plan_store_size(200 * GIB, 500 * GIB, 32 * GIB).unwrap(),
        MAX_AUTO_CAP_BYTES
    );
}

#[test]
fn status_json_reports_tier_usage_and_preserves_existing_fields() {
    let mut index = SnapshotStoreIndex {
        seq: 9,
        ..Default::default()
    };
    index.add(mk_slot(linux_base::KEY, 2 * MIB, 390 * MIB));
    index.add_copy(mk_slot("app/browser", 400 * MIB, 800 * MIB), 5, false);
    index.add_copy(mk_slot("prep/calc", 1_200 * MIB, 200 * MIB), 6, true);

    assert_eq!(index.slot_tier(&index.slots[0]), SnapshotTier::Base);
    assert_eq!(index.slot_tier(&index.slots[1]), SnapshotTier::KeptApp);
    assert_eq!(index.slot_tier(&index.slots[2]), SnapshotTier::Prepared);
    assert_eq!(
        index.usage_summary(),
        SnapshotStoreUsage {
            total_bytes: 1_390 * MIB,
            base_bytes: 390 * MIB,
            kept_bytes: 800 * MIB,
            prepared_bytes: 200 * MIB,
            base_slots: 1,
            kept_slots: 1,
            prepared_slots: 1,
        }
    );

    let mut json = String::new();
    write_snapshot_store_status_json(&mut json, 16 * GIB, &index, false, Some(1));
    assert!(json.contains("\"mounted\":true"));
    assert!(json.contains("\"capacity_mib\":16384"));
    assert!(json.contains("\"used_mib\":1390"));
    assert!(json.contains("\"base_mib\":390"));
    assert!(json.contains("\"kept_mib\":800"));
    assert!(json.contains("\"prepared_mib\":200"));
    assert!(json.contains("\"base_slots\":1"));
    assert!(json.contains("\"kept_slots\":1"));
    assert!(json.contains("\"prepared_slots\":1"));
    assert!(json.contains("\"seq\":9,\"wipes\":false,\"open_copies\":1"));
    assert!(json.contains("\"app_key\":\"base:@linux\",\"tier\":\"base\",\"prepared\":false"));
    assert!(json.contains("\"app_key\":\"app/browser\",\"tier\":\"kept\",\"prepared\":false"));
    assert!(json.contains("\"app_key\":\"prep/calc\",\"tier\":\"prepared\",\"prepared\":true"));
}
