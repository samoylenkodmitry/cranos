use cranos_runtime::snapshot_store_init::{
    ChunkStep, CreateActivity, CreatePacer, CreateStep, DEFAULT_AUTO_CAP_BYTES, GuestSample,
    MAX_AUTO_CAP_BYTES, MAX_GROWTH_CAP_BYTES, MIN_AUTO_CAP_BYTES, MIN_FREE_RESERVE_BYTES,
    MIN_STORE_BYTES, PACED_STEP_PAUSE_NS, PACED_SYNC_INTERVAL_BYTES, PACED_WRITE_CHUNK_BYTES,
    SLOT_ALIGN, START_PAUSE_NS, STARTUP_QUIET_NS, SYNC_INTERVAL_BYTES, StoreInitError,
    StoreInitPhase, TARGET_KEPT_PROGRAMS, WRITE_CHUNK_BYTES, format_size_human, free_space_reserve,
    next_chunk_step, plan_demand_growth, plan_growth, plan_store_size, recommended_store_bytes,
    validate_existing_store,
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
    assert_eq!(
        plan_store_size(8 * GIB, 10 * GIB, 4 * GIB).unwrap(),
        MIN_AUTO_CAP_BYTES
    );

    // 16 GiB host with 100 GiB disk (50 GiB free) gets 8 GiB initially (and can grow on demand).
    assert_eq!(
        plan_store_size(50 * GIB, 100 * GIB, 16 * GIB).unwrap(),
        8 * GIB
    );

    // 32 GiB and 64 GiB hosts with plenty of free space cap at MAX_AUTO_CAP_BYTES (16 GiB),
    // which holds stored containers (~3.1 GiB) plus 10 kept programs (~6-9 GiB).
    assert_eq!(
        plan_store_size(100 * GIB, 250 * GIB, 32 * GIB).unwrap(),
        MAX_AUTO_CAP_BYTES
    );
    assert_eq!(
        plan_store_size(400 * GIB, 1024 * GIB, 64 * GIB).unwrap(),
        MAX_AUTO_CAP_BYTES
    );
    assert!(recommended_store_bytes(true, TARGET_KEPT_PROGRAMS) > 8 * GIB);
    assert!(recommended_store_bytes(true, TARGET_KEPT_PROGRAMS) < MAX_AUTO_CAP_BYTES);

    // Unknown RAM (0) defaults cleanly to DEFAULT_AUTO_CAP_BYTES (16 GiB, bounded by usable/2).
    assert_eq!(
        plan_store_size(50 * GIB, 100 * GIB, 0).unwrap(),
        DEFAULT_AUTO_CAP_BYTES
    );
}

#[test]
fn existing_store_validation_never_accepts_directories_links_or_tiny_files() {
    assert_eq!(
        validate_existing_store(false, false, 128 * MIB + 4096).unwrap(),
        128 * MIB
    );
    let dir_err = validate_existing_store(true, false, 128 * MIB).unwrap_err();
    assert!(dir_err.user_message().contains("left it untouched"));
    let link_err = validate_existing_store(false, true, 128 * MIB).unwrap_err();
    assert!(link_err.user_message().contains("left it untouched"));
    let small_err = validate_existing_store(false, false, 16 * MIB).unwrap_err();
    assert!(
        small_err.user_message().contains("16 MB")
            && small_err.user_message().contains("left it untouched")
    );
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
    assert_eq!(syncs, total.div_ceil(SYNC_INTERVAL_BYTES) as usize);
}

#[test]
fn human_size_formatting_is_readable() {
    assert_eq!(format_size_human(0), "1 MB");
    assert_eq!(format_size_human(64 * MIB), "64 MB");
    assert_eq!(format_size_human(2 * GIB), "2 GB");
    assert_eq!(format_size_human(1536 * MIB), "1.5 GB");
}

#[test]
fn pacer_defers_for_starting_programs_paces_running_ones_and_speeds_up_when_idle_or_ending() {
    let mut now = 100_000_000_000u64;
    let existing = GuestSample {
        id: (1, 1),
        open: true,
    };
    let mut pacer = CreatePacer::with_initial_guests(&[existing], now);

    // An already-open program starts directly in steady ProgramRunning mode (no 15s stall).
    assert_eq!(
        pacer.classify(&[existing], false, false, false, now),
        CreateActivity::ProgramRunning
    );
    assert_eq!(
        pacer.next_step(0, 8 * MIB, 0, CreateActivity::ProgramRunning, now),
        CreateStep::Write {
            offset: 0,
            len: PACED_WRITE_CHUNK_BYTES
        }
    );
    pacer.note_io_done(now);

    // Immediately after a paced I/O, the pacer pauses for the remaining 100 ms gap.
    now += 40_000_000;
    assert_eq!(
        pacer.next_step(
            PACED_WRITE_CHUNK_BYTES as u64,
            8 * MIB,
            PACED_WRITE_CHUNK_BYTES as u64,
            CreateActivity::ProgramRunning,
            now
        ),
        CreateStep::Pause {
            wait_ns: PACED_STEP_PAUSE_NS - 40_000_000
        }
    );

    // Once 100 ms passes, the next 128 KiB piece runs; at 2 MiB dirty it fsyncs.
    now += PACED_STEP_PAUSE_NS;
    assert_eq!(
        pacer.next_step(
            PACED_SYNC_INTERVAL_BYTES,
            8 * MIB,
            PACED_SYNC_INTERVAL_BYTES,
            CreateActivity::ProgramRunning,
            now
        ),
        CreateStep::Sync
    );

    // A newly launched program (not yet open) pauses all creation writes completely.
    let newcomer = GuestSample {
        id: (2, 1),
        open: false,
    };
    assert_eq!(
        pacer.classify(&[existing, newcomer], false, false, false, now),
        CreateActivity::ProgramStarting
    );
    assert_eq!(
        pacer.next_step(
            PACED_SYNC_INTERVAL_BYTES,
            8 * MIB,
            0,
            CreateActivity::ProgramStarting,
            now
        ),
        CreateStep::Pause {
            wait_ns: START_PAUSE_NS
        }
    );

    // Once the newcomer opens its first window, it keeps startup deferral for STARTUP_QUIET_NS.
    let newcomer_open = GuestSample {
        id: (2, 1),
        open: true,
    };
    assert_eq!(
        pacer.classify(&[existing, newcomer_open], false, false, false, now),
        CreateActivity::ProgramStarting
    );
    now += STARTUP_QUIET_NS - 1;
    assert_eq!(
        pacer.classify(&[existing, newcomer_open], false, false, false, now),
        CreateActivity::ProgramStarting
    );
    now += 1;
    assert_eq!(
        pacer.classify(&[existing, newcomer_open], false, false, false, now),
        CreateActivity::ProgramRunning
    );

    // Active file copy/move in Files also defers store creation; shutdown bypasses deferral.
    assert_eq!(
        pacer.classify(&[existing], false, true, false, now),
        CreateActivity::ProgramStarting
    );
    assert_eq!(
        pacer.classify(&[existing, newcomer], true, true, true, now),
        CreateActivity::IdleOrEnding
    );
    assert_eq!(
        pacer.next_step(0, 8 * MIB, 0, CreateActivity::IdleOrEnding, now),
        CreateStep::Write {
            offset: 0,
            len: WRITE_CHUNK_BYTES
        }
    );

    // When all programs close, creation immediately runs at full speed with zero pause.
    assert_eq!(
        pacer.classify(&[], false, false, false, now),
        CreateActivity::IdleOrEnding
    );
    pacer.note_io_done(now);
    assert_eq!(
        pacer.next_step(
            WRITE_CHUNK_BYTES as u64,
            8 * MIB,
            WRITE_CHUNK_BYTES as u64,
            CreateActivity::IdleOrEnding,
            now
        ),
        CreateStep::Write {
            offset: WRITE_CHUNK_BYTES as u64,
            len: WRITE_CHUNK_BYTES
        }
    );
}

#[test]
fn phase_details_report_progress_and_paused_state_clearly() {
    let start = StoreInitPhase::Creating {
        done_bytes: 0,
        total_bytes: 512 * MIB,
        paused: false,
    };
    assert_eq!(start.percent(), Some(0));
    assert_eq!(start.detail(), "Preparing file (0 MB of 512 MB, 0%)");

    let mid = StoreInitPhase::Creating {
        done_bytes: 256 * MIB,
        total_bytes: 512 * MIB,
        paused: true,
    };
    assert_eq!(mid.percent(), Some(50));
    assert_eq!(
        mid.detail(),
        "Paused while a program starts (256 MB of 512 MB, 50%)"
    );

    let ready = StoreInitPhase::Ready {
        capacity_bytes: 2 * GIB,
    };
    assert_eq!(ready.percent(), None);
    assert_eq!(ready.detail(), "2 GB on disk");
}

#[test]
fn an_old_store_gets_the_size_of_a_new_one() {
    // Legacy 4 GiB or 8 GiB stores on a 64 GiB host grow to MAX_AUTO_CAP_BYTES (16 GiB).
    let grown = plan_growth(4 * GIB, 1200 * GIB, 3725 * GIB, 64 * GIB);
    assert_eq!(grown, Some(MAX_AUTO_CAP_BYTES));
    assert_eq!(
        plan_growth(8 * GIB, 1200 * GIB, 3725 * GIB, 64 * GIB),
        Some(MAX_AUTO_CAP_BYTES)
    );
    assert_eq!(
        plan_growth(MAX_AUTO_CAP_BYTES, 1200 * GIB, 3725 * GIB, 64 * GIB),
        None
    );
    assert_eq!(
        plan_growth(32 * GIB, 1200 * GIB, 3725 * GIB, 64 * GIB),
        None,
        "a person made it larger"
    );
    assert_eq!(
        plan_growth(
            MAX_AUTO_CAP_BYTES - 256 * MIB,
            1200 * GIB,
            3725 * GIB,
            64 * GIB
        ),
        None,
        "not worth it"
    );

    // On-demand growth expands smoothly past 16 GiB up to MAX_GROWTH_CAP_BYTES (32 GiB) under pressure.
    let step1 = plan_demand_growth(
        16 * GIB,
        15 * GIB,
        900 * MIB,
        1200 * GIB,
        3725 * GIB,
        64 * GIB,
    );
    assert_eq!(step1, Some(20 * GIB));
    assert_eq!(
        plan_demand_growth(
            MAX_GROWTH_CAP_BYTES,
            30 * GIB,
            900 * MIB,
            1200 * GIB,
            3725 * GIB,
            64 * GIB
        ),
        None
    );

    // Half of the free space, and the result does not grow again at the next start.
    let grown = plan_growth(GIB, 7 * GIB, 100 * GIB, 64 * GIB).unwrap();
    assert_eq!(grown, 3 * GIB);
    assert_eq!(
        plan_growth(grown, 7 * GIB - (grown - GIB), 100 * GIB, 64 * GIB),
        None
    );
    assert_eq!(
        plan_growth(GIB, GIB, 100 * GIB, 64 * GIB),
        None,
        "a full disk"
    );
}
