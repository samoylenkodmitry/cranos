use cranos_runtime::model_load::{
    BACKGROUND_STEP_BUDGET_NS, DiskExtent, ExtentCursor, FOREGROUND_STEP_BUDGET_NS, StreamStep,
    UploadPriority, WINDOW_QUIET_NS,
};

#[test]
fn cursor_covers_holes_reads_and_unaligned_tail() {
    // 1024 B leading hole, 1500 B data at disk_off=4096 (unaligned tail), 700 B middle hole,
    // 600 B unwritten zero extent, 200 B trailing sparse gap => total 4024 B.
    let extents = vec![
        DiskExtent {
            file_off: 1024,
            disk_off: 4096,
            len: 1500,
            zero: false,
        },
        DiskExtent {
            file_off: 3224,
            disk_off: 0,
            len: 600,
            zero: true,
        },
    ];
    let mut cursor = ExtentCursor::new(extents, 4024, 16 * 4096, 512, 1024, 4096).unwrap();
    let mut steps = Vec::new();
    while let Some(step) = cursor.next_step() {
        steps.push(step);
    }
    assert!(cursor.is_finished());
    assert_eq!(cursor.emitted_bytes(), 4024);
    assert_eq!(
        steps,
        vec![
            StreamStep::Zero { file_off: 0, len: 1024 },
            StreamStep::Read {
                disk_off: 4096,
                read_len: 1024,
                skip: 0,
                file_off: 1024,
                copy_len: 1024,
            },
            StreamStep::Read {
                disk_off: 5120,
                read_len: 512,
                skip: 0,
                file_off: 2048,
                copy_len: 476,
            },
            StreamStep::Zero { file_off: 2524, len: 700 },
            StreamStep::Zero { file_off: 3224, len: 600 },
            StreamStep::Zero { file_off: 3824, len: 200 },
        ]
    );
}

#[test]
fn cursor_aligns_unaligned_disk_offset_and_chunks_large_zero_gap() {
    let extents = vec![DiskExtent {
        file_off: 10_000,
        disk_off: 512 + 100,
        len: 1200,
        zero: false,
    }];
    let mut cursor = ExtentCursor::new(extents, 11_200, 65_536, 512, 1024, 4096).unwrap();
    let mut covered = 0u64;
    let mut read_count = 0usize;
    let mut zero_count = 0usize;
    while let Some(step) = cursor.next_step() {
        match step {
            StreamStep::Zero { file_off, len } => {
                assert_eq!(file_off, covered);
                assert!(len <= 4096);
                covered += len as u64;
                zero_count += 1;
            }
            StreamStep::Read {
                disk_off,
                read_len,
                skip,
                file_off,
                copy_len,
            } => {
                assert_eq!(disk_off % 512, 0);
                assert_eq!(read_len % 512, 0);
                assert!(read_len <= 1024);
                assert!(skip + copy_len <= read_len);
                assert_eq!(file_off, covered);
                covered += copy_len as u64;
                read_count += 1;
            }
        }
    }
    assert_eq!(covered, 11_200);
    assert_eq!(zero_count, 3); // 4096 + 4096 + 1808
    assert_eq!(read_count, 2); // 924 + 276
}

#[test]
fn cursor_rejects_overlapping_or_out_of_bounds_extents() {
    let overlap = vec![
        DiskExtent { file_off: 0, disk_off: 0, len: 4096, zero: false },
        DiskExtent { file_off: 2048, disk_off: 4096, len: 4096, zero: false },
    ];
    assert!(ExtentCursor::new(overlap, 8192, 65536, 512, 4096, 4096).is_none());

    let oob = vec![DiskExtent { file_off: 0, disk_off: 65000, len: 4096, zero: false }];
    assert!(ExtentCursor::new(oob, 4096, 65536, 512, 4096, 4096).is_none());
}

#[test]
fn upload_priority_yields_background_to_drawing_windows_and_pause() {
    assert_eq!(UploadPriority::Foreground.step_budget_ns(), FOREGROUND_STEP_BUDGET_NS);
    assert_eq!(UploadPriority::Background.step_budget_ns(), BACKGROUND_STEP_BUDGET_NS);

    let t = 1_000_000_000;
    // Foreground never yields to background window activity.
    assert!(!UploadPriority::Foreground.should_yield(t, t - 1_000, true));

    // Background yields while paused or within WINDOW_QUIET_NS of a Venus present.
    assert!(UploadPriority::Background.should_yield(t, 0, true));
    assert!(UploadPriority::Background.should_yield(t, t - 1_000_000, false));
    assert!(UploadPriority::Background.should_yield(t, t - (WINDOW_QUIET_NS - 1), false));
    // Once windows have been quiet for WINDOW_QUIET_NS and compute is not paused, background runs.
    assert!(!UploadPriority::Background.should_yield(t, t - WINDOW_QUIET_NS, false));
    assert!(!UploadPriority::Background.should_yield(t, 0, false));
}
