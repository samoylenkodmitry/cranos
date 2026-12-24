//! Integration and corner-case tests for `/cranos/snapshots.img` sizing, validation, and
//! chunked zero-write planning.

use cranos_runtime::snapshot_store_init::{
    ChunkStep, MAX_AUTO_CAP_BYTES, MIN_AUTO_CAP_BYTES, MIN_FREE_RESERVE_BYTES, MIN_STORE_BYTES,
    SLOT_ALIGN, SYNC_INTERVAL_BYTES, StoreInitError, WRITE_CHUNK_BYTES, format_size_human,
    free_space_reserve, next_chunk_step, plan_store_size, validate_existing_store,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[test]
fn reserve_scales_with_partition_size_and_stays_bounded() {
    assert_eq!(free_space_reserve(512 * MIB), MIN_FREE_RESERVE_BYTES);
    assert_eq!(free_space_reserve(2 * GIB), MIN_FREE_RESERVE_BYTES);
    assert_eq!(free_space_reserve(10 * GIB), GIB);
    assert_eq!(free_space_reserve(500 * GIB), 2 * GIB);
}

#[test]
fn tight_or_full_disks_fail_with_plain_language_message() {
    // 700 MiB disk with 180 MiB free (below 256 MiB reserve + 64 MiB store).
    let err = plan_store_size(180 * MIB, 700 * MIB, 6 * GIB).unwrap_err();
    assert!(matches!(
        err,
        StoreInitError::InsufficientSpace { free_bytes, needed_free_bytes }
        if free_bytes == 180 * MIB && needed_free_bytes == 320 * MIB
    ));
    let msg = err.user_message();
    assert!(msg.contains("180 MB") && msg.contains("320 MB"), "{msg}");
    assert!(!msg.contains("vol0") && !msg.contains("ENOSPC"), "{msg}");

    // 1 TiB disk almost full (1.5 GiB free < 2 GiB reserve).
    let err = plan_store_size(1536 * MIB, 1024 * GIB, 64 * GIB).unwrap_err();
    assert!(matches!(err, StoreInitError::InsufficientSpace { .. }));
    assert!(err.user_message().contains("Not enough free space"));
}

#[test]
fn planned_size_fits_free_space_respects_reserve_and_aligns_to_2_mib() {
    // Small 1 GiB disk with 512 MiB free -> reserve 256 MiB, usable 256 MiB -> 128 MiB store.
    let size = plan_store_size(512 * MIB, GIB, 4 * GIB).unwrap();
    assert_eq!(size, 128 * MIB);
    assert_eq!(size % SLOT_ALIGN, 0);

    // Just barely enough: 320 MiB free on 1 GiB disk -> reserve 256 MiB, usable 64 MiB -> 64 MiB.
    let size = plan_store_size(320 * MIB, GIB, 4 * GIB).unwrap();
    assert_eq!(size, MIN_STORE_BYTES);

    // Non-2-MiB-aligned free space aligns down cleanly.
    let size = plan_store_size(513 * MIB + 4096, GIB, 4 * GIB).unwrap();
    assert_eq!(size % SLOT_ALIGN, 0);
    assert!(size >= MIN_STORE_BYTES);
    assert!(513 * MIB + 4096 - size >= MIN_FREE_RESERVE_BYTES);

    // 4 GiB RAM VM with 10 GiB disk (8 GiB free) caps at MIN_AUTO_CAP_BYTES (1 GiB).
    assert_eq!(plan_store_size(8 * GIB, 10 * GIB, 4 * GIB).unwrap(), MIN_AUTO_CAP_BYTES);

    // 16 GiB host with 100 GiB disk (50 GiB free) gets 4 GiB.
    assert_eq!(plan_store_size(50 * GIB, 100 * GIB, 16 * GIB).unwrap(), 4 * GIB);

    // 64 GiB host with 1 TiB disk (400 GiB free) caps at MAX_AUTO_CAP_BYTES (8 GiB).
    assert_eq!(
        plan_store_size(400 * GIB, 1024 * GIB, 64 * GIB).unwrap(),
        MAX_AUTO_CAP_BYTES
    );

    // Unknown RAM (0) defaults cleanly to 4 GiB cap.
    assert_eq!(plan_store_size(50 * GIB, 100 * GIB, 0).unwrap(), 4 * GIB);
}

#[test]
fn existing_store_validation_never_accepts_directories_links_or_tiny_files() {
    assert_eq!(validate_existing_store(false, false, 128 * MIB + 4096).unwrap(), 128 * MIB);
    let dir_err = validate_existing_store(true, false, 128 * MIB).unwrap_err();
    assert!(dir_err.user_message().contains("left it untouched"));
    let link_err = validate_existing_store(false, true, 128 * MIB).unwrap_err();
    assert!(link_err.user_message().contains("left it untouched"));
    let small_err = validate_existing_store(false, false, 16 * MIB).unwrap_err();
    assert!(small_err.user_message().contains("16 MB") && small_err.user_message().contains("left it untouched"));
}

#[test]
fn chunk_steps_write_every_byte_and_fsync_periodically_and_at_end() {
    let total = 65 * MIB;
    let mut written = 0u64;
    let mut since_sync = 0u64;
    let mut writes = 0usize;
    let mut syncs = 0usize;

    loop {
        match next_chunk_step(written, total, since_sync) {
            ChunkStep::Write { offset, len } => {
                assert_eq!(offset, written);
                assert!(len > 0 && len <= WRITE_CHUNK_BYTES);
                assert!(written + len as u64 <= total);
                written += len as u64;
                since_sync += len as u64;
                writes += 1;
            }
            ChunkStep::Sync => {
                assert!(since_sync >= SYNC_INTERVAL_BYTES || written == total);
                since_sync = 0;
                syncs += 1;
            }
            ChunkStep::Done => break,
        }
    }
    assert_eq!(written, total);
    assert_eq!(since_sync, 0);
    assert_eq!(writes, (total as usize).div_ceil(WRITE_CHUNK_BYTES));
    // 32 MiB + 32 MiB + final 1 MiB tail = 3 fsyncs.
    assert_eq!(syncs, 3);
}

#[test]
fn human_size_formatting_is_readable() {
    assert_eq!(format_size_human(0), "1 MB");
    assert_eq!(format_size_human(64 * MIB), "64 MB");
    assert_eq!(format_size_human(2 * GIB), "2 GB");
    assert_eq!(format_size_human(1536 * MIB), "1.5 GB");
}
