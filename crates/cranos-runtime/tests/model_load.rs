use std::sync::Arc;

use cranos_runtime::model_load::{
    BACKGROUND_STEP_BUDGET_NS, DiskExtent, ExtentCursor, FOREGROUND_STEP_BUDGET_NS,
    GSP_AUTOSTART_DELAY_NS, GspAutoStartDecision, GspAutoStartInputs, StreamStep, UploadPriority,
    WINDOW_QUIET_NS, evaluate_gsp_autostart,
};
use cranos_runtime::write_queue::{Change, ChangeKind, QueuedFile, WriteQueue};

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
            StreamStep::Zero {
                file_off: 0,
                len: 1024
            },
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
            StreamStep::Zero {
                file_off: 2524,
                len: 700
            },
            StreamStep::Zero {
                file_off: 3224,
                len: 600
            },
            StreamStep::Zero {
                file_off: 3824,
                len: 200
            },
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
        DiskExtent {
            file_off: 0,
            disk_off: 0,
            len: 4096,
            zero: false,
        },
        DiskExtent {
            file_off: 2048,
            disk_off: 4096,
            len: 4096,
            zero: false,
        },
    ];
    assert!(ExtentCursor::new(overlap, 8192, 65536, 512, 4096, 4096).is_none());

    let oob = vec![DiskExtent {
        file_off: 0,
        disk_off: 65000,
        len: 4096,
        zero: false,
    }];
    assert!(ExtentCursor::new(oob, 4096, 65536, 512, 4096, 4096).is_none());
}

#[test]
fn upload_priority_yields_background_to_drawing_windows_and_pause() {
    assert_eq!(
        UploadPriority::Foreground.step_budget_ns(),
        FOREGROUND_STEP_BUDGET_NS
    );
    assert_eq!(
        UploadPriority::Background.step_budget_ns(),
        BACKGROUND_STEP_BUDGET_NS
    );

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

#[test]
fn gsp_autostart_policy_enforces_delay_and_skip_guards() {
    let base = GspAutoStartInputs {
        elapsed_since_interactive_ns: GSP_AUTOSTART_DELAY_NS,
        startup_done: true,
        has_supported_gpu: true,
        is_hypervisor: false,
        gsp_ready_or_initializing: false,
        user_unloaded: false,
        iommu_assigned_or_quarantined: false,
        gpu_service_or_direct_active: false,
        vr_active: false,
        model_loading: false,
        boot_autostart_gpu_pending: false,
        crash_mark_present: false,
    };
    assert_eq!(evaluate_gsp_autostart(&base), GspAutoStartDecision::Start);

    // Waiting guards: delay, startup, pending boot autostart apps.
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            elapsed_since_interactive_ns: GSP_AUTOSTART_DELAY_NS - 1,
            ..base
        }),
        GspAutoStartDecision::Wait
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            startup_done: false,
            ..base
        }),
        GspAutoStartDecision::Wait
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            boot_autostart_gpu_pending: true,
            ..base
        }),
        GspAutoStartDecision::Wait
    );

    // Permanent skip guards: no GPU, hypervisor, crash mark, user unload, GPU in use / VR, model loading.
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            has_supported_gpu: false,
            ..base
        }),
        GspAutoStartDecision::Skip("no_supported_gpu")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            is_hypervisor: true,
            ..base
        }),
        GspAutoStartDecision::Skip("no_supported_gpu")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            crash_mark_present: true,
            ..base
        }),
        GspAutoStartDecision::Skip("previous_crash_mark")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            user_unloaded: true,
            ..base
        }),
        GspAutoStartDecision::Skip("user_unloaded")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            vr_active: true,
            ..base
        }),
        GspAutoStartDecision::Skip("gpu_in_use")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            gpu_service_or_direct_active: true,
            ..base
        }),
        GspAutoStartDecision::Skip("gpu_in_use")
    );
    assert_eq!(
        evaluate_gsp_autostart(&GspAutoStartInputs {
            model_loading: true,
            ..base
        }),
        GspAutoStartDecision::Skip("model_loading")
    );
}

#[test]
fn write_queue_remove_hides_pending_file_and_tracks_completion() {
    let mut q = WriteQueue::new();
    q.push(Change {
        path: String::from("esp0:/EFI/cranos/GSP.TRY"),
        data: Arc::new(b"1\n".to_vec()),
        kind: ChangeKind::VerifiedReplace,
    })
    .unwrap();
    assert_eq!(
        q.newest_state("esp0:/efi/cranos/gsp.try"),
        Some(QueuedFile::Data(&Arc::new(b"1\n".to_vec())))
    );

    q.push(Change {
        path: String::from("esp0:/EFI/cranos/GSP.TRY"),
        data: Arc::new(Vec::new()),
        kind: ChangeKind::Remove,
    })
    .unwrap();
    let rm_num = q.number();
    assert_eq!(
        q.newest_state("esp0:/EFI/cranos/GSP.TRY"),
        Some(QueuedFile::Removed)
    );
    assert_eq!(q.newest("esp0:/EFI/cranos/GSP.TRY"), None);

    assert_eq!(q.begin().unwrap().kind, ChangeKind::VerifiedReplace);
    assert!(q.end(Ok(())).is_some());
    assert_eq!(q.result(rm_num), None);

    assert_eq!(q.begin().unwrap().kind, ChangeKind::Remove);
    assert!(q.end(Ok(())).is_some());
    assert_eq!(q.result(rm_num), Some(Ok(())));
    assert_eq!(q.newest_state("esp0:/EFI/cranos/GSP.TRY"), None);
}

#[test]
fn contiguous_watermark_tracks_out_of_order_and_gap_bridging_ranges() {
    use cranos_runtime::model_load::ContiguousWatermark;

    let mut wm = ContiguousWatermark::new();
    assert_eq!(wm.ready_end(), 0);
    assert_eq!(wm.mark_ready(0, 0), 0);

    // Out-of-order arrivals above offset 0 do not advance the contiguous prefix.
    assert_eq!(wm.mark_ready(1024, 512), 0);
    assert_eq!(wm.mark_ready(2048, 512), 0);
    assert_eq!(wm.mark_ready(1536, 512), 0);
    // Completing [0, 512) advances only to 512 while [512, 1024) is still missing.
    assert_eq!(wm.mark_ready(0, 512), 512);
    // Duplicate/stale completions never regress the watermark.
    assert_eq!(wm.mark_ready(0, 256), 512);
    assert_eq!(wm.mark_ready(256, 256), 512);
    // Bridging [512, 1024) unlocks all coalesced ranges through 2560 in one step.
    assert_eq!(wm.mark_ready(512, 512), 2560);
    // Subsequent in-order and overlapping completions advance monotonically.
    assert_eq!(wm.mark_ready(2560, 1024), 3584);
    assert_eq!(wm.mark_ready(3072, 1024), 4096);
    assert_eq!(wm.ready_end(), 4096);
}
