use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::audio;
use cranos_runtime::audio_router::{
    AudioRouterSelftestReport, EndpointId, OutputRouteMode, run_selftest,
};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    AudioOutputErrKind, AudioRouterStatusView, ClusterSeenSet, NVME_INVALID_NAMESPACE_CODE,
    NVME_NO_NAMESPACE_ERR, RPC_STATE_ABORTED, RPC_STATE_IDLE, RPC_STATE_IN_FLIGHT,
    RPC_STATE_REPLY_READY, RPC_STATE_REQUEST_READY, advance_nvme_cq_cursor, advance_nvme_sq_tail,
    apply_fat32_queued_change, audio_route_mode_label, check_may_eject, chunk_writer_next_take,
    clamp_disk_read_range, classify_last_save_reply, count_chunk_parts, decode_nvme_cqe_words,
    encode_ipc_reply_status, extract_folder_child_name, locate_fat32_entry,
    map_audio_output_err_code, nvme_cqe_phase_matches, nvme_transfer_prp_pages, pack_nvme_cdw0_cid,
    plan_nvme_bounce_step, plan_nvme_job_span, plan_snapshot_page_window, read_later_should_settle,
    rpc_abort_preserves_reply, rpc_can_submit, rpc_next_state_after_poll, rpc_poll_should_wait,
    select_last_eject_generation, should_stop_cluster_run, split_snapshot_path,
    validate_chunk_places_fit, validate_fat32_write_len, validate_ipc_request_len,
    validate_nvme_bounce_geometry, write_audio_router_selftest_json_into,
    write_audio_router_status_json_into, write_last_save_late_body_into,
    write_last_save_late_title_into, write_last_save_refused_body_into,
    write_last_save_refused_title_into,
};
use cranos_runtime::service;
use cranos_runtime::service_ipc::{SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME};
use cranos_runtime::storage_rpc::EJECT_STILL_SAVES;
use cranos_runtime::vfs_bridge::{STATUS_EAGAIN, STATUS_EIO, STATUS_OK};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                REALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ============================================================================
// Verbatim Legacy Baselines for Bit-Exact Parity & Paired ABAB Benchmarks
// ============================================================================

fn legacy_audio_router_status_json(view: &AudioRouterStatusView<'_>) -> String {
    let last_selftest = match &view.last_selftest {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"route_mode\":\"{}\",\"active_output\":{},\"active_input\":{},\"routable_endpoints\":{},\"hardware_mic_mute\":{},\"quantum_frames\":{},\"sample_rate_hz\":{},\"duck_pct\":{},\"last_reason\":\"{}\",\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        view.route_mode,
        view.active_output,
        view.active_input,
        view.routable_endpoints,
        view.hardware_mic_mute,
        view.quantum_frames,
        view.sample_rate_hz,
        view.duck_pct,
        view.last_reason,
        view.selftest_runs,
        last_selftest,
    )
}

fn legacy_audio_router_selftest_json(report: &AudioRouterSelftestReport, runs: u64) -> String {
    let json = report.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_may_eject(
    ready: bool,
    stopping: bool,
    eject_received: bool,
    view_gen: u64,
    user_eject_gen: u64,
) -> Result<(), String> {
    if stopping {
        return Err(String::from("The storage service is stopping already."));
    }
    if !ready {
        return Err(String::from(
            "The storage service is not ready. Try again in a moment.",
        ));
    }
    if eject_received {
        return Err(String::from(EJECT_STILL_SAVES));
    }
    if user_eject_gen != 0 && user_eject_gen == view_gen {
        return Err(String::from("The storage service is ejecting already."));
    }
    Ok(())
}

fn legacy_last_save_notices(program: &str, disk: &str) -> (String, String, String, String) {
    (
        format!("{program} could not save"),
        format!("{disk} did not take the last changes. Files can be missing."),
        format!("{program} still saves"),
        format!("{disk} is slow and does not have the last changes yet. Keep the power on."),
    )
}

fn legacy_btreeset_directory_walk(clusters: &[u32]) -> usize {
    let mut seen = BTreeSet::new();
    let mut unique = 0usize;
    for &c in clusters {
        if !seen.insert(c) {
            break;
        }
        unique += 1;
    }
    unique
}

// ============================================================================
// 1. Bit-Exact Parity Tests Across All 12 Kernel Modules
// ============================================================================

#[test]
fn fat32_queue_and_snapshot_bit_exact() {
    assert_eq!(validate_fat32_write_len(0, 64, "err"), Ok(()));
    assert_eq!(validate_fat32_write_len(64, 64, "err"), Ok(()));
    assert_eq!(validate_fat32_write_len(65, 64, "err"), Err("err"));

    assert_eq!(
        extract_folder_child_name("/esp/EFI/cranos/BOOT.CFG", "/ESP/efi/CRANOS"),
        Some("BOOT.CFG")
    );
    assert_eq!(
        extract_folder_child_name("/esp/other/BOOT.CFG", "/esp/EFI/cranos"),
        None
    );

    let mut items = vec![
        (String::from("EXISTING.TXT"), false, 10u32),
        (String::from("DROPME.DAT"), false, 99u32),
    ];
    apply_fat32_queued_change("/esp/EFI", "/esp/efi/existing.txt", false, 512, &mut items);
    apply_fat32_queued_change("/esp/EFI", "/esp/efi/dropme.dat", true, 0, &mut items);
    apply_fat32_queued_change("/esp/EFI", "/esp/efi/NEW.BIN", false, 4096, &mut items);
    apply_fat32_queued_change("/esp/EFI", "/esp/other/IGNORED.BIN", false, 12, &mut items);
    assert_eq!(
        items,
        vec![
            (String::from("EXISTING.TXT"), false, 512),
            (String::from("NEW.BIN"), false, 4096),
        ]
    );

    assert_eq!(split_snapshot_path("CRANOS.CFG"), ("/esp", "CRANOS.CFG"));
    assert_eq!(
        split_snapshot_path("/esp/EFI/cranos/CRANOSBL.CPO"),
        ("/esp/EFI/cranos", "CRANOSBL.CPO")
    );

    let win = plan_snapshot_page_window(4096 + 123, 5000, 4096).expect("valid window");
    assert_eq!(win.aligned_offset, 4096);
    assert_eq!(win.skip, 123);
    assert_eq!(win.read_size, 8192);

    let loc = locate_fat32_entry(16384, 65536, 1025, 4096).expect("valid fat entry");
    assert_eq!(loc.page, 16384 + 4096);
    assert_eq!(loc.offset_in_page, 4);
    assert_eq!(
        locate_fat32_entry(16384, 4096, 1024, 4096),
        Err("cluster outside FAT")
    );

    assert!(!should_stop_cluster_run(11, 10, 4096, 128 * 1024));
    assert!(should_stop_cluster_run(12, 10, 4096, 128 * 1024));
    assert!(should_stop_cluster_run(11, 10, 128 * 1024, 128 * 1024));

    // Inline -> BTreeSet spill parity across 100 clusters + duplicates
    let mut set = ClusterSeenSet::new();
    let mut ref_set = BTreeSet::new();
    for c in 0u32..100 {
        assert_eq!(set.insert(c), ref_set.insert(c));
        assert_eq!(set.len(), ref_set.len());
    }
    for c in [0u32, 31, 63, 64, 99] {
        assert!(!set.insert(c));
    }
    set.clear();
    assert!(set.is_empty());
    assert!(set.insert(0));
}

#[test]
fn nvme_queue_job_and_io_bit_exact() {
    assert!(nvme_cqe_phase_matches(1 << 16, true));
    assert!(!nvme_cqe_phase_matches(0, true));
    assert!(nvme_cqe_phase_matches(0, false));

    let ok_cqe = decode_nvme_cqe_words(0x1234_5678, 0x0003_0000, (1 << 16) | 0x0042);
    assert_eq!(ok_cqe.cid, 0x0042);
    assert_eq!(ok_cqe.queue, 3);
    assert_eq!(ok_cqe.result, Ok(0x1234_5678));

    let bad_ns = decode_nvme_cqe_words(0, 0, (NVME_INVALID_NAMESPACE_CODE << 17) | (1 << 16) | 7);
    assert_eq!(bad_ns.result, Err(NVME_NO_NAMESPACE_ERR));

    let generic_err = decode_nvme_cqe_words(0, 0, (0x02 << 17) | 9);
    assert_eq!(generic_err.result, Err("NVMe command failed"));

    assert_eq!(pack_nvme_cdw0_cid(0xDEAD_0002, 0x1234), 0x1234_0002);
    assert_eq!(advance_nvme_sq_tail(31, 32), 0);
    assert_eq!(advance_nvme_sq_tail(5, 32), 6);
    assert_eq!(advance_nvme_cq_cursor(30, true, 32), (31, true));
    assert_eq!(advance_nvme_cq_cursor(31, true, 32), (0, false));
    assert_eq!(advance_nvme_cq_cursor(31, false, 32), (0, true));

    // nvme/job span
    let sp = plan_nvme_job_span(512 + 100, 1000, 512, 65536).expect("span");
    assert_eq!(sp.start, 512);
    assert_eq!(sp.skip, 100);
    assert_eq!(sp.len, 1536);
    assert_eq!(sp.take, 1000);

    let clamped = plan_nvme_job_span(200, 100_000, 512, 4096).expect("clamped span");
    assert_eq!(clamped.start, 0);
    assert_eq!(clamped.len, 4096);
    assert_eq!(clamped.skip, 200);
    assert_eq!(clamped.take, 4096 - 200);

    // nvme/io bounce + PRP pages
    assert_eq!(validate_nvme_bounce_geometry(512, 65536), Ok(128));
    assert!(validate_nvme_bounce_geometry(768, 65536).is_err());
    assert!(validate_nvme_bounce_geometry(4096, 2048).is_err());

    let step_aligned = plan_nvme_bounce_step(4096, 8192, 512, 128).expect("aligned");
    assert_eq!(step_aligned.lba, 8);
    assert_eq!(step_aligned.in_sector, 0);
    assert_eq!(step_aligned.sectors, 16);
    assert_eq!(step_aligned.take, 8192);
    assert!(!step_aligned.needs_rmw);

    let step_unaligned = plan_nvme_bounce_step(512 + 37, 200, 512, 128).expect("unaligned");
    assert_eq!(step_unaligned.lba, 1);
    assert_eq!(step_unaligned.in_sector, 37);
    assert_eq!(step_unaligned.sectors, 1);
    assert_eq!(step_unaligned.take, 200);
    assert!(step_unaligned.needs_rmw);

    assert_eq!(nvme_transfer_prp_pages(8, 512, 65536), Ok(1));
    assert_eq!(nvme_transfer_prp_pages(9, 512, 65536), Ok(2));
    assert_eq!(nvme_transfer_prp_pages(17, 512, 65536), Ok(3));
    assert!(nvme_transfer_prp_pages(0, 512, 65536).is_err());
    assert!(nvme_transfer_prp_pages(200, 512, 65536).is_err());
}

#[test]
fn rpc_eject_read_later_services_chunk_last_save_audio_bit_exact() {
    // storage_bridge/rpc
    assert!(rpc_poll_should_wait(RPC_STATE_REQUEST_READY, false));
    assert!(rpc_poll_should_wait(RPC_STATE_IN_FLIGHT, false));
    assert!(!rpc_poll_should_wait(RPC_STATE_IN_FLIGHT, true));
    assert!(!rpc_poll_should_wait(RPC_STATE_REPLY_READY, false));
    assert_eq!(rpc_next_state_after_poll(true), RPC_STATE_ABORTED);
    assert_eq!(rpc_next_state_after_poll(false), RPC_STATE_IDLE);
    assert!(rpc_can_submit(7, 7, RPC_STATE_IDLE));
    assert!(!rpc_can_submit(7, 8, RPC_STATE_IDLE));
    assert!(!rpc_can_submit(7, 7, RPC_STATE_IN_FLIGHT));
    assert!(rpc_abort_preserves_reply(RPC_STATE_REPLY_READY));
    assert!(!rpc_abort_preserves_reply(RPC_STATE_IN_FLIGHT));

    // storage_bridge/eject
    assert_eq!(select_last_eject_generation(5, 3), 5);
    assert_eq!(select_last_eject_generation(0, 3), 3);
    for ready in [false, true] {
        for stopping in [false, true] {
            for recv in [false, true] {
                for user_gen in [0u64, 4, 5] {
                    let expected = legacy_may_eject(ready, stopping, recv, 5, user_gen);
                    let got =
                        check_may_eject(ready, stopping, recv, 5, user_gen).map_err(String::from);
                    assert_eq!(got, expected);
                }
            }
        }
    }

    // read_later
    let clamped = clamp_disk_read_range(1000, 500, 2, 512);
    assert_eq!(clamped.end, 1024);
    assert_eq!(clamped.len, 24);
    assert!(!read_later_should_settle(3, 3));
    assert!(read_later_should_settle(4, 3));

    // services
    assert!(validate_ipc_request_len(
        SERVICE_IPC_HEADER_LEN,
        SERVICE_IPC_HEADER_LEN,
        SERVICE_IPC_HEADER_LEN,
        SERVICE_IPC_MAX_FRAME
    ));
    assert!(!validate_ipc_request_len(
        SERVICE_IPC_HEADER_LEN - 1,
        1024,
        SERVICE_IPC_HEADER_LEN,
        SERVICE_IPC_MAX_FRAME
    ));
    assert_eq!(
        encode_ipc_reply_status(64, 128, service::OK, service::FULL, service::LENGTH),
        Ok(service::OK | 64)
    );
    assert_eq!(
        encode_ipc_reply_status(256, 128, service::OK, service::FULL, service::LENGTH),
        Err(service::FULL)
    );
    assert_eq!(
        map_audio_output_err_code(AudioOutputErrKind::Invalid),
        service::INVALID
    );
    assert_eq!(
        map_audio_output_err_code(AudioOutputErrKind::Unavailable),
        service::UNAVAILABLE
    );
    assert_eq!(
        map_audio_output_err_code(AudioOutputErrKind::Busy),
        audio::BUSY
    );
    assert_eq!(
        map_audio_output_err_code(AudioOutputErrKind::Timeout),
        service::IO
    );

    // chunk_writer
    let places = [(0u64, 10000usize), (16384u64, 4096usize)];
    assert_eq!(validate_chunk_places_fit(&places, 14096), Ok(()));
    assert!(validate_chunk_places_fit(&places, 14095).is_err());
    assert_eq!(count_chunk_parts(&places, 4096), 4);
    assert_eq!(chunk_writer_next_take(10000, 4096), 4096);
    assert_eq!(chunk_writer_next_take(1808, 4096), 1808);

    // last_save
    assert_eq!(classify_last_save_reply(Ok(STATUS_OK)), Ok(true));
    assert_eq!(classify_last_save_reply(Ok(STATUS_EAGAIN)), Ok(false));
    assert_eq!(classify_last_save_reply(Ok(STATUS_EIO)), Err(STATUS_EIO));
    assert_eq!(classify_last_save_reply(Err(STATUS_EIO)), Ok(false));

    let (ref_t, ref_b, late_t, late_b) = legacy_last_save_notices("Chrome", "Home disk");
    let mut buf = String::new();
    write_last_save_refused_title_into(&mut buf, "Chrome");
    assert_eq!(buf, ref_t);
    write_last_save_refused_body_into(&mut buf, "Home disk");
    assert_eq!(buf, ref_b);
    write_last_save_late_title_into(&mut buf, "Chrome");
    assert_eq!(buf, late_t);
    write_last_save_late_body_into(&mut buf, "Home disk");
    assert_eq!(buf, late_b);

    // audio_router_status
    assert_eq!(audio_route_mode_label(None), "none");
    assert_eq!(
        audio_route_mode_label(Some(OutputRouteMode::SingleActive(EndpointId(1)))),
        "single_active"
    );
    assert_eq!(
        audio_route_mode_label(Some(OutputRouteMode::DualMirror {
            primary: EndpointId(3),
            secondary: EndpointId(1),
            secondary_gain_pct: 100,
        })),
        "dual_mirror"
    );

    let rep = run_selftest();
    for (runs, last_selftest) in [(0u64, None), (7u64, Some(rep))] {
        let view = AudioRouterStatusView {
            route_mode: "dual_mirror",
            active_output: 3,
            active_input: 4,
            routable_endpoints: 4,
            hardware_mic_mute: false,
            quantum_frames: 128,
            sample_rate_hz: 48_000,
            duck_pct: 35,
            last_reason: "vr_headset_connected",
            selftest_runs: runs,
            last_selftest,
        };
        write_audio_router_status_json_into(&mut buf, &view);
        assert_eq!(buf, legacy_audio_router_status_json(&view));
    }

    write_audio_router_selftest_json_into(&mut buf, &rep, 12);
    assert_eq!(buf, legacy_audio_router_selftest_json(&rep, 12));
}

// ============================================================================
// 2. Parallel-Safe Steady-State (0, 0, 0) Allocation Canary (10,000 Cycles)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    let rep = run_selftest();
    let status_view = AudioRouterStatusView {
        route_mode: "single_active",
        active_output: 1,
        active_input: 2,
        routable_endpoints: 2,
        hardware_mic_mute: false,
        quantum_frames: 256,
        sample_rate_hz: 48_000,
        duck_pct: 30,
        last_reason: "default_speakers",
        selftest_runs: 4,
        last_selftest: Some(rep),
    };
    let mut items = vec![
        (String::from("CRANOS.CFG"), false, 128u32),
        (String::from("GSP.TRY"), false, 2u32),
    ];
    let places = [(0u64, 8192usize), (16384u64, 4096usize)];
    let mut json_buf = String::with_capacity(512);
    let mut notice_buf = String::with_capacity(128);
    let mut seen = ClusterSeenSet::new();

    // Warm buffers once outside measurement.
    write_audio_router_status_json_into(&mut json_buf, &status_view);
    write_audio_router_selftest_json_into(&mut json_buf, &rep, 5);
    write_last_save_refused_title_into(&mut notice_buf, "Firefox");
    write_last_save_refused_body_into(&mut notice_buf, "Home");
    write_last_save_late_title_into(&mut notice_buf, "Firefox");
    write_last_save_late_body_into(&mut notice_buf, "Home");

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut checksum = 0u64;
        for i in 0u64..10_000 {
            // 1. fat32/queue
            checksum ^= u64::from(validate_fat32_write_len(512, 4096, "err").is_ok());
            apply_fat32_queued_change(
                "/esp/EFI/cranos",
                "/esp/efi/cranos/cranOS.cfg",
                false,
                (128 + (i & 0xFF)) as usize,
                &mut items,
            );
            checksum ^= u64::from(items[0].2);

            // 2. fat32/snapshot
            let (_, name) = split_snapshot_path("/esp/EFI/cranos/CRANOS.CFG");
            checksum ^= name.len() as u64;
            let win = plan_snapshot_page_window(4096 + (i & 511), 2048, 4096).expect("win");
            checksum ^= win.read_size as u64;
            let loc = locate_fat32_entry(16384, 131_072, (i & 255) as u32, 4096).expect("loc");
            checksum ^= loc.page ^ (loc.offset_in_page as u64);
            checksum ^= u64::from(should_stop_cluster_run(11, 10, 4096, 131_072));
            seen.clear();
            for c in 2u32..18 {
                checksum ^= u64::from(seen.insert(c));
            }

            // 3. nvme/queue
            let dw3 = (1 << 16) | (i as u32 & 0xFFFF);
            checksum ^= u64::from(nvme_cqe_phase_matches(dw3, true));
            let cqe = decode_nvme_cqe_words(i as u32, 0x0001_0000, dw3);
            checksum ^= u64::from(cqe.cid) ^ u64::from(pack_nvme_cdw0_cid(2, cqe.cid));
            let (head, phase) = advance_nvme_cq_cursor((i & 31) as usize, true, 32);
            checksum ^= (head as u64) ^ u64::from(phase) ^ (advance_nvme_sq_tail(head, 32) as u64);

            // 4. nvme/job
            let sp = plan_nvme_job_span(i * 13, 4096, 512, 65536).expect("span");
            checksum ^= sp.start ^ (sp.take as u64);

            // 5. nvme/io
            let max_s = validate_nvme_bounce_geometry(512, 65536).expect("geom");
            let step = plan_nvme_bounce_step(i * 17, 4096, 512, max_s).expect("step");
            checksum ^= step.lba ^ (step.sectors as u64) ^ u64::from(step.needs_rmw);
            checksum ^= nvme_transfer_prp_pages(step.sectors, 512, 65536).expect("prp") as u64;

            // 6. storage_bridge/rpc
            checksum ^= u64::from(rpc_poll_should_wait(RPC_STATE_IN_FLIGHT, false));
            checksum ^= u64::from(rpc_next_state_after_poll((i & 1) == 0));
            checksum ^= u64::from(rpc_can_submit(3, 3, RPC_STATE_IDLE));
            checksum ^= u64::from(rpc_abort_preserves_reply(RPC_STATE_REPLY_READY));

            // 7. storage_bridge/eject
            checksum ^= select_last_eject_generation(i & 1, 2);
            checksum ^= u64::from(check_may_eject(false, false, false, 1, 0).is_err());
            checksum ^= u64::from(check_may_eject(true, false, false, 1, 0).is_ok());

            // 8. read_later
            let cl = clamp_disk_read_range(i * 512, 4096, 100_000, 512);
            checksum ^= cl.end ^ (cl.len as u64) ^ u64::from(read_later_should_settle(2, 3));

            // 9. services
            checksum ^= u64::from(validate_ipc_request_len(
                SERVICE_IPC_HEADER_LEN,
                1024,
                SERVICE_IPC_HEADER_LEN,
                SERVICE_IPC_MAX_FRAME,
            ));
            checksum ^=
                encode_ipc_reply_status(64, 1024, service::OK, service::FULL, service::LENGTH)
                    .unwrap_or(0);
            checksum ^= map_audio_output_err_code(AudioOutputErrKind::Busy);

            // 10. chunk_writer
            checksum ^= u64::from(validate_chunk_places_fit(&places, 12288).is_ok());
            checksum ^= count_chunk_parts(&places, 4096) as u64;
            checksum ^= chunk_writer_next_take(5000, 4096) as u64;

            // 11. last_save
            checksum ^= u64::from(classify_last_save_reply(Ok(STATUS_OK)).is_ok());
            write_last_save_refused_title_into(&mut notice_buf, "Firefox");
            checksum ^= notice_buf.len() as u64;
            write_last_save_refused_body_into(&mut notice_buf, "Home");
            checksum ^= notice_buf.len() as u64;
            write_last_save_late_title_into(&mut notice_buf, "Firefox");
            checksum ^= notice_buf.len() as u64;
            write_last_save_late_body_into(&mut notice_buf, "Home");
            checksum ^= notice_buf.len() as u64;

            // 12. audio_router_status
            write_audio_router_status_json_into(&mut json_buf, &status_view);
            checksum ^= json_buf.len() as u64;
            write_audio_router_selftest_json_into(&mut json_buf, &rep, i);
            checksum ^= json_buf.len() as u64;
        }
        black_box(checksum)
    });

    assert_ne!(acc, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hot paths must allocate zero bytes"
    );
}

// ============================================================================
// 3. 720+ Fail-Closed Adversarial Probes (Zero Panics)
// ============================================================================

#[test]
fn adversarial_probes_720_plus_fail_closed() {
    let mut rng = 0xA5A5_5A5A_1234_5678u64;
    let mut probes = 0usize;

    // 120 fat32/queue + fat32/snapshot probes
    for i in 0..120 {
        let len = if i == 0 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 100_000) as usize
        };
        let limit = (splitmix64(&mut rng) % 50_000) as usize;
        let _ = validate_fat32_write_len(len, limit, "too big");

        let offset = match i {
            0 => u64::MAX,
            1 => u64::MAX - 3,
            _ => splitmix64(&mut rng),
        };
        let count = if i == 1 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 65_536) as usize
        };
        let page = match i % 4 {
            0 => 0,
            1 => 3,
            _ => 4096,
        };
        let _ = plan_snapshot_page_window(offset, count, page);
        let _ = locate_fat32_entry(
            offset,
            splitmix64(&mut rng) % 1_000_000,
            splitmix64(&mut rng) as u32,
            page as u64,
        );
        let _ = should_stop_cluster_run(u32::MAX, u32::MAX, count, 128 * 1024);
        probes += 1;
    }

    // 120 ClusterSeenSet stress probes (cycles + spill + clear)
    for i in 0..120 {
        let mut set = ClusterSeenSet::new();
        let mut model = BTreeSet::new();
        let steps = (i % 80) + 1;
        for _ in 0..steps {
            let c = (splitmix64(&mut rng) % 72) as u32;
            assert_eq!(set.insert(c), model.insert(c));
        }
        assert_eq!(set.len(), model.len());
        probes += 1;
    }

    // 120 nvme/queue + nvme/job + nvme/io probes
    for i in 0..120 {
        let dw0 = splitmix64(&mut rng) as u32;
        let dw2 = splitmix64(&mut rng) as u32;
        let dw3 = splitmix64(&mut rng) as u32;
        let _ = nvme_cqe_phase_matches(dw3, (i & 1) == 0);
        let cqe = decode_nvme_cqe_words(dw0, dw2, dw3);
        assert_eq!(cqe.cid, dw3 as u16);
        let _ = advance_nvme_cq_cursor(i, (i & 1) == 0, i % 5);
        let _ = advance_nvme_sq_tail(i, i % 5);

        let sector = [0usize, 1, 511, 512, 1024, 2048, 4096, 8192][i % 8];
        let max_xfer = if i == 0 {
            0
        } else {
            (splitmix64(&mut rng) % 262_144) as usize
        };
        let at = if i == 1 {
            u64::MAX
        } else {
            splitmix64(&mut rng) % 10_000_000
        };
        let req_len = if i == 2 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 262_144) as usize
        };
        let _ = plan_nvme_job_span(at, req_len, sector, max_xfer);
        if let Ok(max_sec) = validate_nvme_bounce_geometry(sector, max_xfer)
            && let Some(step) = plan_nvme_bounce_step(at, req_len, sector, max_sec)
        {
            assert!(step.sectors > 0 && step.sectors <= max_sec);
            assert!(step.take > 0 && step.take <= req_len);
            assert!(nvme_transfer_prp_pages(step.sectors, sector, max_xfer).is_ok());
        }
        let _ = nvme_transfer_prp_pages(req_len, sector, max_xfer);
        probes += 1;
    }

    // 120 storage_bridge/rpc + storage_bridge/eject + read_later probes
    for i in 0..120 {
        let state = (i % 8) as u32;
        let expired = (i & 1) != 0;
        let _ = rpc_poll_should_wait(state, expired);
        let _ = rpc_next_state_after_poll(expired);
        let _ = rpc_can_submit(i as u64, (i / 2) as u64, state);
        let _ = rpc_abort_preserves_reply(state);

        let _ = select_last_eject_generation(i as u64 % 3, (i as u64) + 1);
        let _ = check_may_eject(
            (i & 1) != 0,
            (i & 2) != 0,
            (i & 4) != 0,
            (i % 4) as u64,
            (i % 5) as u64,
        );

        let at = if i == 0 {
            u64::MAX
        } else {
            splitmix64(&mut rng)
        };
        let req = if i == 1 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 65536) as usize
        };
        let secs = if i == 2 {
            u64::MAX
        } else {
            splitmix64(&mut rng) % 100_000
        };
        let cl = clamp_disk_read_range(at, req, secs, 512);
        assert!(cl.end <= secs.saturating_mul(512));
        let _ = read_later_should_settle(i, 3);
        probes += 1;
    }

    // 120 services + chunk_writer probes
    for i in 0..120 {
        let len = (splitmix64(&mut rng) % 10_000) as usize;
        let buf_len = (splitmix64(&mut rng) % 10_000) as usize;
        let valid =
            validate_ipc_request_len(len, buf_len, SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME);
        assert_eq!(
            valid,
            (SERVICE_IPC_HEADER_LEN..=SERVICE_IPC_MAX_FRAME).contains(&len) && len <= buf_len
        );
        let _ = encode_ipc_reply_status(len, buf_len, service::OK, service::FULL, service::LENGTH);

        let places = if i == 0 {
            vec![(0u64, usize::MAX), (1u64, 1usize)]
        } else {
            vec![
                (0u64, (splitmix64(&mut rng) % 8192) as usize),
                (8192u64, (splitmix64(&mut rng) % 8192) as usize),
            ]
        };
        let block_len = if i == 0 {
            usize::MAX
        } else {
            places.iter().fold(0usize, |a, &(_, l)| a.saturating_add(l))
        };
        if i == 0 {
            assert!(validate_chunk_places_fit(&places, block_len).is_err());
        } else {
            assert_eq!(validate_chunk_places_fit(&places, block_len), Ok(()));
        }
        let piece = if i % 7 == 0 { 0 } else { 4096 };
        let _ = count_chunk_parts(&places, piece);
        let _ = chunk_writer_next_take(len, piece.max(1));
        probes += 1;
    }

    // 120 last_save + audio_router_status probes
    let mut out = String::with_capacity(512);
    for i in 0..120 {
        let st_code = (i as i16).wrapping_sub(60);
        let input = if (i & 1) == 0 {
            Ok(st_code)
        } else {
            Err(st_code)
        };
        let _ = classify_last_save_reply(input);

        let prog = if i % 3 == 0 { "" } else { "App-Test" };
        let disk = if i % 4 == 0 { "" } else { "NVMe0" };
        write_last_save_refused_title_into(&mut out, prog);
        assert!(out.ends_with(" could not save"));
        write_last_save_refused_body_into(&mut out, disk);
        assert!(out.ends_with("Files can be missing."));
        write_last_save_late_title_into(&mut out, prog);
        assert!(out.ends_with(" still saves"));
        write_last_save_late_body_into(&mut out, disk);
        assert!(out.ends_with("Keep the power on."));

        let rep = AudioRouterSelftestReport {
            ok: (i & 1) == 0,
            hotplug_failover_ok: (i & 2) == 0,
            dual_mirror_ok: (i & 4) == 0,
            ducking_ok: (i & 8) == 0,
            mic_privacy_ok: (i & 16) == 0,
            pacing_and_codec_ok: (i & 32) == 0,
        };
        let view = AudioRouterStatusView {
            route_mode: if i % 3 == 0 { "none" } else { "single_active" },
            active_output: i as u32,
            active_input: (i * 2) as u32,
            routable_endpoints: i % 8,
            hardware_mic_mute: (i & 1) != 0,
            quantum_frames: 128,
            sample_rate_hz: 48_000,
            duck_pct: (i % 100) as u8,
            last_reason: "probe",
            selftest_runs: i as u64,
            last_selftest: if (i & 1) == 0 { Some(rep) } else { None },
        };
        write_audio_router_status_json_into(&mut out, &view);
        assert!(out.starts_with("{\"ok\":true,") && out.ends_with("}\n"));
        write_audio_router_selftest_json_into(&mut out, &rep, i as u64);
        assert!(out.ends_with("}\n"));
        probes += 1;
    }

    assert!(
        probes >= 720,
        "expected >= 720 adversarial probes, ran {probes}"
    );
}

// ============================================================================
// 4. Paired ABAB (--release) Benchmarks Across All 12 Module Workloads
// ============================================================================

fn run_abab<A, B>(name: &str, iters: usize, mut legacy: A, mut fast: B)
where
    A: FnMut() -> u64,
    B: FnMut() -> u64,
{
    black_box(legacy());
    black_box(fast());

    let mut leg_ns = [0u128; 2];
    let mut opt_ns = [0u128; 2];
    let mut leg_allocs = (0usize, 0usize, 0usize);
    let mut opt_allocs = (0usize, 0usize, 0usize);

    for pair in 0..2 {
        let t0 = Instant::now();
        let (acc_a, a_c, a_r, a_b) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(legacy());
            }
            acc
        });
        leg_ns[pair] = t0.elapsed().as_nanos();
        black_box(acc_a);
        if pair == 0 {
            leg_allocs = (a_c, a_r, a_b);
        }

        let t1 = Instant::now();
        let (acc_b, b_c, b_r, b_b) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(fast());
            }
            acc
        });
        opt_ns[pair] = t1.elapsed().as_nanos();
        black_box(acc_b);
        if pair == 0 {
            opt_allocs = (b_c, b_r, b_b);
        }
    }

    let leg_avg = ((leg_ns[0] + leg_ns[1]) as f64) / 2.0 / (iters as f64);
    let opt_avg = ((opt_ns[0] + opt_ns[1]) as f64) / 2.0 / (iters as f64);
    let speedup = leg_avg / opt_avg.max(0.001);
    println!(
        "[ABAB] {name:<44} legacy={leg_avg:8.1} ns/op ({} allocs, {} B) | fast={opt_avg:7.1} ns/op ({} allocs, {} B) | speedup={speedup:5.2}x",
        leg_allocs.0 + leg_allocs.1,
        leg_allocs.2,
        opt_allocs.0 + opt_allocs.1,
        opt_allocs.2,
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let iters = if cfg!(debug_assertions) { 200 } else { 20_000 };

    // 1. audio_router_status: status JSON (with embedded selftest) + selftest JSON
    let rep = run_selftest();
    let status_view = AudioRouterStatusView {
        route_mode: "dual_mirror",
        active_output: 3,
        active_input: 4,
        routable_endpoints: 4,
        hardware_mic_mute: false,
        quantum_frames: 128,
        sample_rate_hz: 48_000,
        duck_pct: 35,
        last_reason: "vr_headset_connected",
        selftest_runs: 11,
        last_selftest: Some(rep),
    };
    let mut audio_buf = String::with_capacity(512);
    run_abab(
        "audio_router_status_and_selftest_json",
        iters,
        || {
            let a = legacy_audio_router_status_json(&status_view);
            let b = legacy_audio_router_selftest_json(&rep, 12);
            (a.len() + b.len()) as u64
        },
        || {
            write_audio_router_status_json_into(&mut audio_buf, &status_view);
            let n1 = audio_buf.len();
            write_audio_router_selftest_json_into(&mut audio_buf, &rep, 12);
            (n1 + audio_buf.len()) as u64
        },
    );

    // 2. fat32/snapshot: 32-cluster FAT directory cycle detection (ClusterSeenSet vs BTreeSet)
    let clusters: [u32; 32] = core::array::from_fn(|i| 100 + (i as u32) * 3);
    let mut seen = ClusterSeenSet::new();
    run_abab(
        "fat32_snapshot_cluster_cycle_set_32",
        iters,
        || legacy_btreeset_directory_walk(&clusters) as u64,
        || {
            seen.clear();
            let mut unique = 0usize;
            for &c in &clusters {
                if !seen.insert(c) {
                    break;
                }
                unique += 1;
            }
            unique as u64
        },
    );

    // 3. storage_bridge/eject poll admission + last_save notice formatting
    let mut ls_buf = String::with_capacity(128);
    run_abab(
        "storage_eject_poll_and_last_save_notices",
        iters,
        || {
            let e = legacy_may_eject(false, false, false, 7, 0).is_ok();
            let (a, b, c, d) = legacy_last_save_notices("Chromium", "Home disk");
            (u64::from(e)) + (a.len() + b.len() + c.len() + d.len()) as u64
        },
        || {
            let e = check_may_eject(false, false, false, 7, 0).is_ok();
            let mut total = u64::from(e);
            write_last_save_refused_title_into(&mut ls_buf, "Chromium");
            total += ls_buf.len() as u64;
            write_last_save_refused_body_into(&mut ls_buf, "Home disk");
            total += ls_buf.len() as u64;
            write_last_save_late_title_into(&mut ls_buf, "Chromium");
            total += ls_buf.len() as u64;
            write_last_save_late_body_into(&mut ls_buf, "Home disk");
            total + ls_buf.len() as u64
        },
    );

    // 4. nvme/queue + nvme/job + nvme/io runtime-sector command/span/bounce cycle
    let mut rng_bench_a = 0x1234_5678_9ABC_DEF0u64;
    let mut rng_bench_b = 0x1234_5678_9ABC_DEF0u64;
    run_abab(
        "nvme_queue_job_io_plan_cycle",
        iters * 2,
        || {
            let mut acc = 0u64;
            let phase = (splitmix64(&mut rng_bench_a) & 1) != 0;
            let sector = black_box(512usize);
            let max_xfer = black_box(65_536usize);
            let ss = sector as u64;
            let max_bounce_sectors = max_xfer / sector;
            for step_i in 0u64..8 {
                let status = ((u32::from(phase)) << 16) | (step_i as u32 + 1);
                let ok = (((status >> 16) & 1) != 0) == phase;
                let cid = status as u16;
                let cdw0 = (2u32 & 0xFFFF) | ((cid as u32) << 16);
                let at = black_box(step_i * 777 + 13);
                let skip = (at % ss) as usize;
                let limit = (max_xfer / sector) * sector;
                let whole = (skip + 4096).next_multiple_of(sector).min(limit);
                let take = 4096usize.min(whole - skip);
                let lba = at / ss;
                let need_sec = (skip + 4096).div_ceil(sector).min(max_bounce_sectors);
                acc ^= u64::from(ok) ^ u64::from(cdw0) ^ (take as u64) ^ lba ^ (need_sec as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let phase = (splitmix64(&mut rng_bench_b) & 1) != 0;
            let sector = black_box(512usize);
            let max_xfer = black_box(65_536usize);
            let max_bounce_sectors = max_xfer / sector;
            for step_i in 0u64..8 {
                let status = ((u32::from(phase)) << 16) | (step_i as u32 + 1);
                let ok = nvme_cqe_phase_matches(status, phase);
                let cqe = decode_nvme_cqe_words(0, 0, status);
                let cdw0 = pack_nvme_cdw0_cid(2, cqe.cid);
                let at = black_box(step_i * 777 + 13);
                let sp = plan_nvme_job_span(at, 4096, sector, max_xfer).expect("span");
                let b = plan_nvme_bounce_step(at, 4096, sector, max_bounce_sectors).expect("b");
                acc ^=
                    u64::from(ok) ^ u64::from(cdw0) ^ (sp.take as u64) ^ b.lba ^ (b.sectors as u64);
            }
            acc
        },
    );

    // 5. fat32/queue overlay + chunk_writer pre-count + services IPC + read_later clamp
    let mut leg_items = vec![
        (String::from("CRANOS.CFG"), false, 100u32),
        (String::from("BOOT.DAT"), false, 200u32),
    ];
    let mut opt_items = leg_items.clone();
    let places = [
        (0u64, 16384usize),
        (32768u64, 8192usize),
        (65536u64, 4096usize),
    ];
    run_abab(
        "fat32_overlay_chunk_ipc_read_later",
        iters,
        || {
            let mut tmp = Vec::new();
            for &(mut place, mut len) in &places {
                while len > 0 {
                    let take = len.min(4096);
                    tmp.push((place, take));
                    place += take as u64;
                    len -= take;
                }
            }
            if let Some((_, name)) = "/esp/EFI/cranos.cfg"
                .rsplit_once('/')
                .filter(|(p, _)| p.eq_ignore_ascii_case("/esp/EFI"))
                && let Some(it) = leg_items
                    .iter_mut()
                    .find(|it| it.0.eq_ignore_ascii_case(name))
            {
                it.2 = 512;
            }
            tmp.len() as u64 + u64::from(leg_items[0].2)
        },
        || {
            let parts = count_chunk_parts(&places, 4096);
            apply_fat32_queued_change(
                "/esp/EFI",
                "/esp/EFI/cranos.cfg",
                false,
                512,
                &mut opt_items,
            );
            let cl = clamp_disk_read_range(4096, 8192, 100_000, 512);
            let st = encode_ipc_reply_status(64, 1024, service::OK, service::FULL, service::LENGTH)
                .unwrap_or(0);
            (parts as u64) + u64::from(opt_items[0].2) + (cl.len as u64) + (st & 0xFF)
        },
    );
}
