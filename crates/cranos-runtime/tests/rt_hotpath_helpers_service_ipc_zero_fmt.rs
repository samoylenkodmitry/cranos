use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::app_model::{ContainerProfile, DEFAULT_WIN11_IMAGE_PATH};
use cranos_runtime::container_mount_policy::{AccessOp, MountAccess, MountPolicyError};
use cranos_runtime::driver_sdk::SimFaultMode;
use cranos_runtime::driver_service::ServiceReply;
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    DesktopBridgeStatusView, IwlTlvScanError, append_desktop_bridge_status_json_into,
    probe_windows_vm_images, probe_windows_vm_images_with_scratch,
    write_desktop_bridge_status_json_into, write_iwl_tlv_scan_error_into, write_lossy_utf8_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    FaultRoundFailure, MacroWorkerExecErrView, NativeRustcUnitErrView, PciBarErrKind,
    append_fault_round_failure_into, append_macro_worker_err_into,
    append_native_rustc_unit_err_into, append_pci_bar_err_into, append_prefixed_debug_into,
    append_prefixed_display_into, format_fault_round_failure, format_macro_worker_err,
    format_native_rustc_unit_err, format_pci_bar_err, format_prefixed_debug,
    format_prefixed_display, parse_autonomy_policy_patch_json,
    parse_autonomy_policy_patch_json_with_scratch, parse_driver_trial_request,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    WgpuExtProbeJsonView, WgpuProbeJsonView, WgslHttpResponseView, append_debug_err_into,
    append_display_err_into, append_wgpu_ext_probe_json_into, append_wgpu_probe_json_into,
    append_wgsl_http_response_into, format_debug_err, format_display_err, write_stage_tag_into,
    write_wgpu_ext_probe_json_into, write_wgpu_probe_json_into, write_wgsl_http_response_into,
};
use cranos_runtime::kernel_services_hotpath::{
    DriverServiceStatusView, DriverServiceStopView, Ring0GpuReportEntry, Ring0NvidiaRegs,
    X86AsmScratch, assemble_x86_64_into, write_bootstrap_init_recovery_json,
    write_bootstrap_promote_json, write_bootstrap_receipt_json, write_bootstrap_rollback_json,
    write_bootstrap_status_json, write_bootstrap_verify_json, write_driver_service_call_ok_json,
    write_driver_service_cancel_ok_json, write_driver_service_pending_reply_json,
    write_driver_service_reply_json, write_driver_service_start_ok_json,
    write_driver_service_status_item_json, write_driver_service_stop_ok_json,
    write_driver_service_unknown_reply_json, write_mount_check_denied_json,
    write_ring0_gpu_report_into, write_task_sources_into, write_task_window_numbers_into,
    write_toolchain_record_json,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    GuestLaunchScriptBuffers, LongModeProbeJsonView, build_guest_launch_scripts,
    build_guest_launch_scripts_into, format_workspace_decode_err, write_long_mode_probe_json_into,
    write_storage_service_cmdline_into,
};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    AppEntryJsonView, BlockBackendKind, PrintSpoolKernelView, append_block_disk_name_into,
    append_program_icon_name_into, write_app_entries_list_json, write_block_disk_name_into,
    write_kept_cards_text_into, write_print_spool_policy_json, write_program_icon_name_into,
    write_usb_net_status_json,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    append_driver_iommu_quarantine_detail_into, append_driver_service_fault_detail_into,
    append_driver_service_stop_detail_into, append_fault_recovery_pass_detail_into,
    append_sanitized_log_line_into, append_service_instance_detail_into,
    append_vr_floor_offset_notice_into, apply_vr_stream_config_json,
    format_driver_iommu_quarantine_detail, format_driver_service_fault_detail,
    format_driver_service_stop_detail, format_fault_recovery_pass_detail,
    format_sanitized_log_line, format_service_instance_detail, format_vr_floor_offset_notice,
    parse_driver_fault_request, parse_driver_install_request, parse_driver_service_call_request,
    parse_driver_service_cancel_request,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::print_spool_policy::{PrintSpoolPolicyConfig, PrintSpoolSelftestReport};
use cranos_runtime::service_ipc::{
    HttpMethod, ServiceBroker, ServiceCapability, ServiceKind, ServiceProvider, ServiceRequest,
    ServiceRequestRef, ServiceResponse, ServiceResponseRef, TlsHttpReply, decode_request_ref,
    decode_response_ref, encode_request_frame, encode_request_ref_vec_into,
    encode_request_vec_into, encode_response_frame, encode_response_ref_vec_into,
    encode_response_vec_into,
};
use cranos_runtime::storage_fs_hotpath::{
    NvmeControllerHealthRef, TextPreviewWindow, write_disk_low_space_message_into,
    write_fat32_full_path_into, write_fat32_summary_line_into, write_found_programs_toast_into,
    write_ntfs_summary_line_into, write_ntfs_text_preview_into, write_numbered_text_lines_into,
    write_nvme_error_log_entries_into, write_nvme_error_log_into,
    write_nvme_self_test_log_body_into, write_nvme_smart_alert_into, write_nvme_smart_and_gpt_into,
    write_size_human_into,
};
use cranos_runtime::tasks::Sensor;
use cranos_runtime::toolchain_bootstrap::{
    BootstrapAction, BootstrapReceipt, EquivalenceVerdict, ToolchainBootstrapStore,
    ToolchainRecord, ToolchainSlot,
};
use cranos_runtime::ui_frame_hotpath::{
    ModelActivityKind, append_display_mode_into, append_drawing_stats_into, append_full_path_into,
    append_ipv4_into, append_mac_lower_into, append_model_activity_into, full_path_cow,
    write_display_mode_into, write_drawing_stats_into, write_full_path_into, write_ipv4_into,
    write_mac_lower_into, write_model_activity_into, write_scoped_auto_key_into,
    write_scoped_key_into,
};
use cranos_runtime::usb_ncm::UsbNetStats;
use cranos_runtime::vr_presentation::StreamPreferences;
use cranos_runtime::wgpu_batch::semantic_entry_key_into;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOCS.with(|a| a.set(a.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let stats = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (res, stats)
}

fn assert_canary() {
    let ((), (allocs, _, bytes)) = measure_allocs(|| {
        let bx = core::hint::black_box(Box::new([0xA5u8; 64]));
        core::hint::black_box(&bx);
        drop(core::hint::black_box(bx));
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "global allocator canary failed: allocs={allocs} bytes={bytes}"
    );
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

struct SmartSpec {
    crit: u8,
    temp_k: u16,
    spare: u8,
    spare_th: u8,
    used_pct: u8,
    read_units: u64,
    write_units: u64,
    power_cycles: u64,
    power_hrs: u64,
    unsafe_sd: u64,
    media_err: u64,
    err_logs: u64,
}

fn sample_smart_page(s: SmartSpec) -> [u8; 512] {
    let mut page = [0u8; 512];
    page[0] = s.crit;
    page[1..3].copy_from_slice(&s.temp_k.to_le_bytes());
    page[3] = s.spare;
    page[4] = s.spare_th;
    page[5] = s.used_pct;
    page[32..40].copy_from_slice(&s.read_units.to_le_bytes());
    page[48..56].copy_from_slice(&s.write_units.to_le_bytes());
    page[112..120].copy_from_slice(&s.power_cycles.to_le_bytes());
    page[128..136].copy_from_slice(&s.power_hrs.to_le_bytes());
    page[144..152].copy_from_slice(&s.unsafe_sd.to_le_bytes());
    page[160..168].copy_from_slice(&s.media_err.to_le_bytes());
    page[176..184].copy_from_slice(&s.err_logs.to_le_bytes());
    page
}

struct ErrorSlotSpec {
    err_cnt: u64,
    sqid: u16,
    cmdid: u16,
    sct: u16,
    sc: u8,
    param_loc: u16,
    lba: u64,
    nsid: u32,
}

fn sample_error_log_slot(e: ErrorSlotSpec) -> [u8; 64] {
    let mut slot = [0u8; 64];
    slot[0..8].copy_from_slice(&e.err_cnt.to_le_bytes());
    slot[8..10].copy_from_slice(&e.sqid.to_le_bytes());
    slot[10..12].copy_from_slice(&e.cmdid.to_le_bytes());
    let status = ((e.sct & 0x7) << 8) | u16::from(e.sc);
    let raw_status = status << 1;
    slot[12..14].copy_from_slice(&raw_status.to_le_bytes());
    slot[14..16].copy_from_slice(&e.param_loc.to_le_bytes());
    slot[16..24].copy_from_slice(&e.lba.to_le_bytes());
    slot[24..28].copy_from_slice(&e.nsid.to_le_bytes());
    slot
}

fn sample_toolchain_record(gen_num: u64) -> ToolchainRecord {
    ToolchainRecord {
        generation: gen_num,
        compiler_sha256: [0x11; 32],
        linker_sha256: [0x22; 32],
        sysroot_manifest_sha256: [0x33; 32],
        source_closure_sha256: [0x44; 32],
        built_artifact_sha256: [0x55; 32],
        built_kernel_sha256: Some([0x66; 32]),
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C opt-level=3 -C lto=thin"),
        provenance_hash: [0x77; 32],
        verified_equivalence: true,
        verified_differential: true,
        differential_corpus_sha256: Some([0x88; 32]),
    }
}

#[test]
fn kernel_services_hotpath_zero_fmt_parity_and_mount_errors() {
    assert_canary();

    // 1. Driver service status JSON parity (including i32::MIN & u64::MAX).
    let view = DriverServiceStatusView {
        name: "nvme\"drv\\1",
        revision: u32::MAX,
        state: "running",
        running: true,
        instance_id: u64::MAX,
        restarts: 3,
        max_restarts: 5,
        faults: 2,
        requests_handled: 99_999,
        pending_requests: 7,
        active_grants: 4,
        granted_ops: 12_345,
        unauthorized_attempts: 1,
        iommu_active: true,
        process_bytes: 1_048_576,
        cpu_ns: 987_654_321,
        slices: 42,
        last_exit_code: i32::MIN,
        last_fault_vector: Some(14),
        last_revoked: 8,
        last_leaked_bytes: 0,
        last_iommu_quarantined: false,
        last_flr_attempted: 1,
        last_flr_ok: true,
        last_error: Some("bad\n\"err\\"),
    };
    let mut got = String::new();
    write_driver_service_status_item_json(&view, &mut got);
    let expected_status = format!(
        "{{\"name\":\"nvme\\\"drv\\\\1\",\"revision\":{},\"state\":\"running\",\"running\":true,\"instance_id\":{},\"restarts\":3,\"max_restarts\":5,\"faults\":2,\"requests_handled\":99999,\"pending_requests\":7,\"active_grants\":4,\"granted_ops\":12345,\"unauthorized_attempts\":1,\"iommu_active\":true,\"process_bytes\":1048576,\"cpu_ns\":987654321,\"slices\":42,\"last_exit_code\":{},\"last_fault_vector\":14,\"last_revoked\":8,\"last_leaked_bytes\":0,\"last_iommu_quarantined\":false,\"last_flr_attempted\":1,\"last_flr_ok\":true,\"last_error\":\"bad\\n\\\"err\\\\\"}}",
        u32::MAX,
        u64::MAX,
        i32::MIN,
    );
    assert_eq!(got, expected_status);

    // 2. Service reply, pending, unknown, call, cancel, start, stop JSON.
    let rep = ServiceReply {
        req_id: 77,
        instance_id: 9,
        ok: false,
        status: -22,
        payload: vec![b'O', b'K', 0xFF, b'\n'],
        error: Some(String::from("denied\"x")),
    };
    got.clear();
    write_driver_service_reply_json("drv", &rep, &mut got);
    assert_eq!(
        got,
        "{\"ok\":false,\"pending\":false,\"name\":\"drv\",\"req_id\":77,\"instance_id\":9,\"status\":-22,\"payload\":\"OK\u{FFFD}\\n\",\"payload_hex\":\"4f4bff0a\",\"error\":\"denied\\\"x\"}\n"
    );

    got.clear();
    write_driver_service_pending_reply_json("drv", 11, 22, "starting", &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"pending\":true,\"name\":\"drv\",\"req_id\":11,\"instance_id\":22,\"state\":\"starting\"}\n"
    );

    got.clear();
    write_driver_service_unknown_reply_json("drv\"x", 33, false, &mut got);
    assert_eq!(
        got,
        "{\"ok\":false,\"pending\":false,\"error\":\"unknown driver service 'drv\\\"x'\",\"req_id\":33}\n"
    );
    got.clear();
    write_driver_service_unknown_reply_json("drv", 33, true, &mut got);
    assert_eq!(
        got,
        "{\"ok\":false,\"pending\":false,\"error\":\"unknown request id\",\"name\":\"drv\",\"req_id\":33}\n"
    );

    got.clear();
    write_driver_service_call_ok_json("drv", 5, 6, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"drv\",\"req_id\":5,\"instance_id\":6}\n"
    );
    got.clear();
    write_driver_service_cancel_ok_json("drv", 5, true, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"drv\",\"req_id\":5,\"cancelled\":true}\n"
    );
    got.clear();
    write_driver_service_start_ok_json("drv", 2, 9, 3, 4096, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"drv\",\"revision\":2,\"instance_id\":9,\"active_grants\":3,\"allocated_bytes\":4096}\n"
    );

    let stop_v = DriverServiceStopView {
        name: "drv",
        was_running: true,
        cancelled_queued: false,
        instance_id: 9,
        state: "stopped",
        exit_code: -1,
        total_revoked: 4,
        active_grants_after: 0,
        leaked_bytes: 0,
        iommu_quarantined: false,
        flr_attempted: 1,
        flr_ok: true,
        allocated_bytes: 0,
    };
    got.clear();
    write_driver_service_stop_ok_json(&stop_v, &mut got);
    assert_eq!(
        got,
        "{\"ok\":true,\"name\":\"drv\",\"was_running\":true,\"cancelled_queued\":false,\"instance_id\":9,\"state\":\"stopped\",\"exit_code\":-1,\"total_revoked\":4,\"active_grants_after\":0,\"leaked_bytes\":0,\"iommu_quarantined\":false,\"flr_attempted\":1,\"flr_ok\":true,\"allocated_bytes\":0}\n"
    );

    // 3. ALL 21 MountPolicyError variants exact parity with Display + loose JSON escaping.
    let all_mount_errs = [
        MountPolicyError::InvalidContainerId,
        MountPolicyError::InvalidVolumeId,
        MountPolicyError::InvalidSharedGroup,
        MountPolicyError::InvalidPortalId,
        MountPolicyError::InvalidPath("bad \"path\"\\x"),
        MountPolicyError::PathTraversal,
        MountPolicyError::ReservedGuestPath,
        MountPolicyError::OverlappingMount,
        MountPolicyError::TooManyMounts,
        MountPolicyError::TooManyPortals,
        MountPolicyError::UnknownContainer,
        MountPolicyError::NotMountedOrHidden,
        MountPolicyError::AccessDenied {
            required: AccessOp::Write,
            actual: MountAccess::ReadOnly,
        },
        MountPolicyError::AccessDenied {
            required: AccessOp::Create,
            actual: MountAccess::Hidden,
        },
        MountPolicyError::SymlinkEscape,
        MountPolicyError::UnknownPortal,
        MountPolicyError::PortalContainerMismatch,
        MountPolicyError::PortalRevoked,
        MountPolicyError::PortalExpired,
        MountPolicyError::OutsidePortalScope,
        MountPolicyError::InvalidPortalConfig("ttl=0"),
        MountPolicyError::MalformedPolicy("crc\nmismatch"),
    ];
    for err in &all_mount_errs {
        got.clear();
        write_mount_check_denied_json(err, &mut got);
        let disp = format!("{err}");
        let mut expected = String::from("{\"ok\":false,\"allowed\":false,\"error\":\"");
        push_json_escape_loose(&mut expected, &disp);
        expected.push_str("\"}\n");
        assert_eq!(got, expected, "MountPolicyError parity failed for {err:?}");
    }

    // 4. Toolchain bootstrap JSON writers (record, receipt, status, init, verify, promote, rollback).
    let rec = sample_toolchain_record(7);
    let rcpt = BootstrapReceipt {
        id: 1,
        action: BootstrapAction::StageCandidate,
        ok: true,
        detail: String::from("ok \"detail\""),
        compiler_sha256: Some([0xAA; 32]),
        provenance_hash: Some([0xBB; 32]),
        resulting_slot: ToolchainSlot::Stable,
        timestamp_ns: 123_456_789,
        prev_hash: [0x00; 32],
        entry_hash: [0xCC; 32],
    };
    let verdict = EquivalenceVerdict {
        stage_a_hash: [0x01; 32],
        stage_b_hash: [0x02; 32],
        stage_c_hash: [0x03; 32],
        compiler_sha256: [0x04; 32],
        linker_sha256: [0x08; 32],
        sysroot_manifest_sha256: [0x09; 32],
        source_closure_sha256: [0x0A; 32],
        built_artifact_sha256: [0x05; 32],
        built_kernel_sha256: None,
        differential_corpus_sha256: [0x06; 32],
        differential_case_count: 19,
        candidate_provenance_hash: [0x07; 32],
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C opt-level=3"),
    };
    let store = ToolchainBootstrapStore::new();
    got.clear();
    write_toolchain_record_json(&rec, &mut got);
    assert!(got.starts_with("{\"built_artifact_sha256\":\""));
    assert!(got.contains(",\"generation\":7,\"linker_sha256\":\""));
    assert!(got.ends_with(",\"verified_differential\":true,\"verified_equivalence\":true}"));

    got.clear();
    write_bootstrap_receipt_json(&rcpt, &mut got);
    assert!(got.contains(",\"id\":1,\"ok\":true,\"prev_hash\":\""));
    assert!(got.ends_with(",\"timestamp_ns\":123456789}"));

    got.clear();
    write_bootstrap_status_json(&store, Some(0), Some("io err"), &mut got);
    assert!(got.contains(",\"active_bank\":0,\"active_slot\":\""));
    assert!(got.contains(",\"store_available\":false,\"store_error\":\"io err\""));
    assert!(got.ends_with("}\n"));

    got.clear();
    write_bootstrap_init_recovery_json(&store, 1, 0, 2, &mut got);
    assert!(got.contains(
        ",\"bank\":0,\"ledger_generation\":2,\"ok\":true,\"receipt_id\":1,\"recovery\":null}\n"
    ));

    got.clear();
    write_bootstrap_verify_json(&store, &verdict, 2, 1, 3, &mut got);
    assert!(got.contains(",\"bank\":1,\"built_artifact_sha256\":\""));
    assert!(got.contains(",\"differential_case_count\":19,\"differential_corpus_sha256\":\""));
    assert!(
        got.contains(",\"ledger_generation\":3,\"ok\":true,\"receipt_id\":2,\"stage_a_hash\":\"")
    );
    assert!(got.ends_with(",\"verified_differential\":true,\"verified_equivalence\":true}\n"));

    got.clear();
    write_bootstrap_promote_json(&store, &rec, 3, 0, 4, &mut got);
    assert!(got.contains(
        ",\"bank\":0,\"ledger_generation\":4,\"ok\":true,\"previous_stable\":null,\"promoted\":{"
    ));
    assert!(got.ends_with(",\"receipt_id\":3,\"toolchain_generation\":0}\n"));

    got.clear();
    write_bootstrap_rollback_json(&store, ToolchainSlot::Recovery, 4, 1, 5, &mut got);
    assert!(got.contains(",\"active_slot\":\"recovery\",\"bank\":1,\"candidate\":null,\"ledger_generation\":5,\"ok\":true,\"receipt_id\":4,\"stable\":null}\n"));

    // 5. Tasks sources, window numbers, GPU report (exact hex formatting).
    got.clear();
    write_task_sources_into(
        [
            (Sensor::Cpu, Some(42)),
            (Sensor::Gpu, None),
            (Sensor::CpuFan, Some(65)),
            (Sensor::GpuFan, Some(100)),
            (Sensor::Power, Some(0)),
            (Sensor::Clock, Some(3800)),
        ],
        &mut got,
    );
    assert_eq!(
        got,
        "cpu_c=42 °C\ngpu_c=unavailable\ncpu_fan_pct=65 %\ngpu_fan_pct=100 %\ncpu_w=0 W\ncpu_mhz=3800 MHz"
    );

    got.clear();
    write_task_window_numbers_into(Some(55), Some(88), "C", &mut got);
    assert_eq!(got, "Raw 55 C     Peak 88 C");
    got.clear();
    write_task_window_numbers_into(Some(55), None, "C", &mut got);
    assert_eq!(got, "Raw 55 C     Peak —");

    let fw = [String::from("570.124"), String::from("575.51")];
    let gpus = [Ring0GpuReportEntry {
        bus: 0x09,
        dev: 0x00,
        func: 0,
        vendor: 0x10DE,
        device: 0x1F07,
        bar0: 0xF600_0000,
        bar1: 0xD000_0000,
        bar3: 0,
        bar0_mapped_uc: true,
        nvidia: Some(Ring0NvidiaRegs {
            boot0: Some(0x1660_00A1),
            pmc_en: 0x0000_1234,
            therm: Some(0x0000_0037),
            pfb_cstatus: 0x2000_0000,
            pfb_local: 0x0000_0108,
            pmu_ctl: 0x0000_0000,
            gsp_ctl: 0xFFFF_FFFF,
            sec2_ctl: 0x0001_0002,
            fecs_ctl: 0xCAFE_BABE,
        }),
        firmware: Some(("gpu-service.img", &fw)),
    }];
    got.clear();
    write_ring0_gpu_report_into(&gpus, &mut got);
    let expected_gpu = concat!(
        "GPUs (1):\n",
        "  09:00.0 NVIDIA 10de:1f07 BAR0=0xf6000000 (uc=true) BAR1=0xd0000000 BAR3=0x0\n",
        "    NV_PMC_BOOT_0=0x166000a1 (TU106 (Turing) chip=0x166 rev=0xa1) PMC_ENABLE=0x00001234\n",
        "    NV_THERM=0x00000037 (55 C) | VRAM~4096 MiB (PFB_CSTATUS=0x20000000 LOCAL_MEM=0x00000108)\n",
        "    Falcons CPUCTL: PMU=0x00000000 GSP=0xffffffff SEC2=0x00010002 FECS=0xcafebabe\n",
        "    Firmware in gpu-service.img: [570.124, 575.51]\n",
    );
    assert_eq!(got, expected_gpu);

    // 6. x86-64 mini assembler error messages (all 16 former format! sites).
    let mut code = Vec::new();
    let mut asm_scratch = X86AsmScratch::with_capacity(8);
    let err_cases: [(&str, &str); 16] = [
        (
            "thisinstructionistoolongtofit rax",
            "line 1: unsupported instruction 'thisinstructionistoolongtofit rax'",
        ),
        ("db xyz", "line 1: bad db byte 'xyz'"),
        ("int xyz", "line 1: bad int vector 'xyz'"),
        ("div xyz", "line 1: bad div reg"),
        ("idiv xyz", "line 1: bad idiv reg"),
        ("push xyz", "line 1: bad push reg"),
        ("pop xyz", "line 1: bad pop reg"),
        ("inc xyz", "line 1: bad reg"),
        (
            "mov [123], [456]",
            "line 1: unsupported mov 'mov [123], [456]'",
        ),
        ("add xyz, 1", "line 1: bad dst reg"),
        ("add rax, xyz", "line 1: bad operand 'xyz'"),
        ("imul xyz, rax", "line 1: bad imul dst"),
        ("imul rax, xyz", "line 1: bad imul src"),
        ("shl xyz, 1", "line 1: bad shift dst"),
        ("shl rax, xyz", "line 1: bad shift imm"),
        ("jmp missing_lbl", "undefined label 'missing_lbl'"),
    ];
    for (src, exp) in err_cases {
        let err = assemble_x86_64_into(src, &mut code, &mut asm_scratch).unwrap_err();
        assert_eq!(err, exp, "asm error mismatch for {src:?}");
    }
    assert_eq!(
        assemble_x86_64_into("   // empty", &mut code, &mut asm_scratch).unwrap_err(),
        "empty assembly program"
    );
}

#[test]
fn storage_fs_hotpath_zero_fmt_parity() {
    let mut got = String::new();
    write_fat32_full_path_into("esp", 0, "/EFI//cranos/LINUX.CFG/", &mut got);
    assert_eq!(got, "/esp0/EFI/cranos/LINUX.CFG");

    got.clear();
    write_fat32_summary_line_into(&[(0, 1)], &[(1, 2), (2, 3)], &mut got);
    assert_eq!(
        got,
        "1 FAT32 ESP(s) esp0(nvme0p1) | 2 data: data0(nvme1p2) data1(nvme2p3)"
    );

    got.clear();
    write_ntfs_summary_line_into(&[(0, 3, ""), (1, 1, "Windows")], &mut got);
    assert_eq!(
        got,
        "2 NTFS vol(s): ntfs0(nvme0p3) ntfs1('Windows',nvme1p1)"
    );

    got.clear();
    write_numbered_text_lines_into(
        "alpha\nbeta\ngamma",
        TextPreviewWindow {
            start_line: 2,
            max_lines: 10,
            max_bytes: 128,
        },
        "... [trunc]\n",
        Some("(empty)"),
        &mut got,
    );
    assert_eq!(got, "2: beta\n3: gamma\n");

    let mut scratch = String::new();
    got.clear();
    write_ntfs_text_preview_into(
        "/ntfs0/a.txt",
        12,
        b"hi\n\xffbad",
        TextPreviewWindow {
            start_line: 1,
            max_lines: 10,
            max_bytes: 512,
        },
        &mut scratch,
        &mut got,
    );
    assert_eq!(
        got,
        "NTFS file /ntfs0/a.txt (12 B):\n1: hi\n2: \u{FFFD}bad\n"
    );

    // SMART + Error Log + Self-Test Log exact formatting parity including u128 GiB & #04x sc.
    let smart_ok = sample_smart_page(SmartSpec {
        crit: 0,
        temp_k: 315,
        spare: 100,
        spare_th: 10,
        used_pct: 2,
        read_units: u64::MAX,
        write_units: 2_097_152,
        power_cycles: 40,
        power_hrs: 1200,
        unsafe_sd: 1,
        media_err: 0,
        err_logs: 0,
    });
    let smart_crit = sample_smart_page(SmartSpec {
        crit: 0x05,
        temp_k: 0,
        spare: 5,
        spare_th: 10,
        used_pct: 99,
        read_units: 100,
        write_units: 200,
        power_cycles: 9,
        power_hrs: 50,
        unsafe_sd: 3,
        media_err: 7,
        err_logs: 4,
    });
    let mut err_log = [0u8; 192];
    err_log[0..64].copy_from_slice(&sample_error_log_slot(ErrorSlotSpec {
        err_cnt: 1,
        sqid: 0,
        cmdid: 42,
        sct: 2,
        sc: 0x0A,
        param_loc: 0x10,
        lba: 0x1234,
        nsid: 1,
    }));
    err_log[64..128].copy_from_slice(&sample_error_log_slot(ErrorSlotSpec {
        err_cnt: 2,
        sqid: 1,
        cmdid: 99,
        sct: 0,
        sc: 0x00,
        param_loc: 0,
        lba: 0,
        nsid: 1,
    }));
    err_log[128..192].copy_from_slice(&sample_error_log_slot(ErrorSlotSpec {
        err_cnt: 3,
        sqid: 2,
        cmdid: 7,
        sct: 7,
        sc: 0xFF,
        param_loc: 0xFFFF,
        lba: u64::MAX,
        nsid: 2,
    }));

    let entries = [
        NvmeControllerHealthRef {
            index: 0,
            pci_loc: (0x01, 0x00, 0),
            model: "WD_BLACK",
            firmware: "FW1",
            serial: "SN1",
            unavailable_state: None,
            smart: Some(&smart_ok),
            error_log: Some(&err_log),
        },
        NvmeControllerHealthRef {
            index: 1,
            pci_loc: (0x02, 0x0A, 1),
            model: "SAMSUNG",
            firmware: "FW2",
            serial: "SN2",
            unavailable_state: None,
            smart: Some(&smart_crit),
            error_log: None,
        },
    ];
    got.clear();
    write_nvme_smart_and_gpt_into(&entries, 2, "GPT_TAIL\n", &mut got);
    let expected_read_gib = (u128::from(u64::MAX) * 512_000) / (1024 * 1024 * 1024);
    assert!(got.contains(&format!("read={expected_read_gib}GiB")));
    assert!(got.contains("temp=-273C"));
    assert!(got.contains("[nvme0] 01:00.0 'WD_BLACK' fw='FW1' sn='SN1'"));
    assert!(got.contains("[nvme1] 02:0a.1 'SAMSUNG' fw='FW2' sn='SN2'"));
    assert!(got.ends_with("GPT_TAIL\n"));

    got.clear();
    write_nvme_smart_alert_into(&entries[0], &mut got);
    assert_eq!(
        got,
        "[OK] nvme0 'WD_BLACK': healthy (temp=42C spare=100% wear=2% media_err=0)"
    );
    got.clear();
    write_nvme_smart_alert_into(&entries[1], &mut got);
    assert_eq!(
        got,
        "[CRITICAL] nvme1 'SAMSUNG': crit=0x5 media_err=7 err_log=4 spare=5% (thr 10%) wear=99% temp=-273C"
    );

    got.clear();
    write_nvme_error_log_into(&entries, &mut got);
    assert!(
        got.contains("    #0 cnt=1 ns=1 lba=0x1234 (4660) sct=2 sc=0x0a sq=0 cid=42 loc=0x10\n")
    );
    assert!(got.contains("    #1 cnt=2 ns=1 lba=0x0 (0) sct=0 sc=0x00 sq=1 cid=99 loc=0x0\n"));
    assert!(got.contains("sc=0xff"));
    assert!(got.contains("    error log page 0x01 unavailable\n"));

    let mut dst_log = [0u8; 60];
    dst_log[0] = 1;
    dst_log[1] = 45;
    dst_log[4] = (2 << 4) | 7;
    dst_log[5] = 3;
    dst_log[6] = 0x02;
    dst_log[8..16].copy_from_slice(&500u64.to_le_bytes());
    dst_log[20..28].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
    dst_log[32] = 0x0F;
    got.clear();
    write_nvme_self_test_log_body_into(&dst_log, &mut got);
    assert_eq!(
        got,
        "    current: short-running (45%)\n    rec#0: type=extended result=FAIL-SEGMENT seg=3 poh=500h fail_lba=0xdeadbeef\n"
    );

    got.clear();
    write_found_programs_toast_into(1, &mut got);
    assert_eq!(got, "Found 1 program");
    got.clear();
    write_found_programs_toast_into(5, &mut got);
    assert_eq!(got, "Found 5 programs");

    got.clear();
    write_size_human_into(0, &mut got);
    assert_eq!(got, "1 MB");
    got.clear();
    write_size_human_into(2 << 30, &mut got);
    assert_eq!(got, "2 GB");
    got.clear();
    write_disk_low_space_message_into("/data0", (3 << 30) / 2, &mut got);
    assert_eq!(
        got,
        "/data0 has 1.5 GB left. Programs cannot save on a full disk."
    );
}

#[test]
fn remaining_eight_modules_parity_prefix_and_zero_alloc_upgrades() {
    // Module 3: kernel_vr_drv_build_desk_hotpath
    let mut scratch = String::new();
    assert_eq!(
        parse_driver_service_call_request("{}", &mut scratch).unwrap_err(),
        "'name' string required"
    );
    assert_eq!(
        parse_driver_service_call_request(r#"{"name":"a","payload":123}"#, &mut scratch)
            .unwrap_err(),
        "'payload' must be a string"
    );
    assert_eq!(
        parse_driver_service_cancel_request(r#"{"name":"a","id":"bad"}"#, &mut scratch)
            .unwrap_err(),
        "'id' must be an unsigned integer"
    );
    assert_eq!(
        parse_driver_install_request(r#"{"name":"a","revision":4294967296}"#, &mut scratch)
            .unwrap_err(),
        "'revision' out of u32 range (4294967296)"
    );
    assert_eq!(
        parse_driver_fault_request(r#"{"device_id":9999999999}"#, &mut scratch).unwrap_err(),
        "'device_id' out of u32 range (9999999999)"
    );
    let mut prefs = StreamPreferences::default();
    assert_eq!(
        apply_vr_stream_config_json(r#"{"zeta":1,"alpha":2}"#, &mut scratch, &mut prefs)
            .unwrap_err(),
        "Unknown stream setting: alpha"
    );

    // Prefix preservation for all 7 new append_*_into helpers in kernel_vr_drv_build_desk_hotpath
    let mut out = String::from("PFX:");
    append_driver_service_stop_detail_into(&mut out, true, false, 3, 0, 0, "stopped");
    assert_eq!(
        out,
        format!(
            "PFX:{}",
            format_driver_service_stop_detail(true, false, 3, 0, 0, "stopped")
        )
    );
    out.truncate(4);
    append_driver_service_fault_detail_into(&mut out, "fault", 2, 1, 0, "faulted");
    assert_eq!(
        out,
        format!(
            "PFX:{}",
            format_driver_service_fault_detail("fault", 2, 1, 0, "faulted")
        )
    );
    out.truncate(4);
    append_fault_recovery_pass_detail_into(&mut out, 4, 4, 2, 1, 9);
    assert_eq!(
        out,
        format!("PFX:{}", format_fault_recovery_pass_detail(4, 4, 2, 1, 9))
    );
    out.truncate(4);
    append_driver_iommu_quarantine_detail_into(&mut out, 3, 5, 0);
    assert_eq!(
        out,
        format!("PFX:{}", format_driver_iommu_quarantine_detail(3, 5, 0))
    );
    out.truncate(4);
    append_service_instance_detail_into(&mut out, "started", 42);
    assert_eq!(
        out,
        format!("PFX:{}", format_service_instance_detail("started", 42))
    );
    out.truncate(4);
    append_sanitized_log_line_into(&mut out, "hi\t🚀world", 5);
    assert_eq!(
        out,
        format!("PFX:{}", format_sanitized_log_line("hi\t🚀world", 5))
    );
    assert_eq!(format_sanitized_log_line("hi\t🚀world", 5), "hi ");
    out.truncate(4);
    append_vr_floor_offset_notice_into(&mut out, i16::MIN);
    assert_eq!(out, "PFX:Standing floor offset: -32768 mm");
    assert_eq!(
        format_vr_floor_offset_notice(i16::MAX),
        "Standing floor offset: +32767 mm"
    );

    // Module 4: kernel_gpu_vulkan_livewin_hotpath (write_stage_tag_into zero-alloc + >128B label + append_*_into)
    let consts = [("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 1.0)];
    let mut tag = String::from("DIRTY_TAG");
    write_stage_tag_into(&mut tag, "ui_rect", "shape_fs", &consts);
    let mut expected_key = String::new();
    semantic_entry_key_into("shape_fs", &consts, &mut expected_key);
    assert_eq!(tag, format!("ui_rect:{expected_key}"));

    let long_label = "L".repeat(160);
    write_stage_tag_into(&mut tag, &long_label, "shape_fs", &consts);
    assert_eq!(tag, format!("{long_label}:{expected_key}"));

    let wgsl_v = WgslHttpResponseView {
        pack_id: 1,
        surface_id: 2,
        sm: 75,
        stage_arg: "frag",
        entry: "main",
        policy_str: "strict",
        wgsl_hash: 0xABCD,
        naga_hash: 0x1234,
        compiler_id: 0x9999,
        spirv_bytes: 512,
        crnv_bytes: 256,
    };
    let mut a = String::from("PFX:");
    append_wgsl_http_response_into(&mut a, &wgsl_v);
    let mut b = String::from("DIRTY");
    write_wgsl_http_response_into(&mut b, &wgsl_v);
    assert_eq!(a, format!("PFX:{b}"));

    let p_v = WgpuProbeJsonView {
        ok: true,
        hw_0xc597: true,
        shaded_px: 100,
        corner: [1, 2, 3, 4],
        center: [5, 6, 7, 8],
        render_passes: 1,
        draws: 2,
    };
    a.truncate(4);
    append_wgpu_probe_json_into(&mut a, &p_v);
    write_wgpu_probe_json_into(&mut b, &p_v);
    assert_eq!(a, format!("PFX:{b}"));

    let ext_v = WgpuExtProbeJsonView {
        ok: true,
        hw_0xc597: true,
        crnp_entries: 3,
        pack_hits: 9,
        nd_center: [1, 2, 3, 4],
        nd_err: "",
        green_px: 10,
        red_px: 20,
        corner: [0; 4],
        outer: [1; 4],
        center: [2; 4],
        err: "",
    };
    a.truncate(4);
    append_wgpu_ext_probe_json_into(&mut a, &ext_v);
    write_wgpu_ext_probe_json_into(&mut b, &ext_v);
    assert_eq!(a, format!("PFX:{b}"));

    a.truncate(4);
    append_debug_err_into(&mut a, "dbg: ", &42u32);
    assert_eq!(a, format!("PFX:{}", format_debug_err("dbg: ", &42u32)));
    a.truncate(4);
    append_display_err_into(&mut a, "disp: ", &"oops");
    assert_eq!(a, format!("PFX:{}", format_display_err("disp: ", &"oops")));

    // Module 5: ui_frame_hotpath
    for p in [
        "/data",
        "/data/docs/a.txt",
        "/esp",
        "/esp/EFI",
        "usb0:/photos/x.png",
        "/home/u",
        "other:/x",
    ] {
        let cow = full_path_cow(p, |v| v == "usb0");
        let mut w = String::from("DIRTY");
        write_full_path_into(&mut w, p, |v| v == "usb0");
        assert_eq!(w, cow.as_ref());
        let mut ap = String::from("PFX:");
        append_full_path_into(&mut ap, p, |v| v == "usb0");
        assert_eq!(ap, format!("PFX:{cow}"));
    }
    for ip in [
        [0, 0, 0, 0],
        [1, 9, 10, 99],
        [100, 199, 200, 255],
        [192, 168, 1, 42],
    ] {
        let mut w = String::from("DIRTY");
        write_ipv4_into(&mut w, ip);
        assert_eq!(w, format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3]));
        let mut ap = String::from("PFX:");
        append_ipv4_into(&mut ap, ip);
        assert_eq!(ap, format!("PFX:{w}"));
    }
    let mut m = String::from("DIRTY");
    write_mac_lower_into(&mut m, [0x00, 0x0A, 0x1B, 0x9F, 0xFE, 0xFF]);
    assert_eq!(m, "00:0a:1b:9f:fe:ff");
    let mut ma = String::from("PFX:");
    append_mac_lower_into(&mut ma, [0x00, 0x0A, 0x1B, 0x9F, 0xFE, 0xFF]);
    assert_eq!(ma, "PFX:00:0a:1b:9f:fe:ff");

    let mut act = String::from("PFX:");
    append_model_activity_into(
        &mut act,
        ModelActivityKind::WritingRate {
            tok_per_sec_x10: 193,
        },
    );
    assert_eq!(act, "PFX:Writing, 19.3 tok/s");
    write_model_activity_into(&mut act, ModelActivityKind::Cooling);
    assert_eq!(act, "Waiting for GPU to cool");

    let mut dm = String::from("PFX:");
    append_display_mode_into(&mut dm, 2560, 1440, 144, Some(8), true);
    assert_eq!(dm, "PFX:2560 x 1440, 144 Hz, 8 modes (best)");
    write_display_mode_into(&mut dm, 1920, 1080, 60, None, false);
    assert_eq!(dm, "1920 x 1080, 60 Hz");

    let mut ds = String::from("PFX:");
    append_drawing_stats_into(&mut ds, "GPU", 500, 400, 10, 2, 16 << 20);
    assert_eq!(
        ds,
        "PFX:GPU, last 500 us, mean 400 us, 10 copies by the GPU and 2 by the processor, 16 MiB"
    );
    write_drawing_stats_into(&mut ds, "CPU", 100, 100, 0, 1, 0);
    assert_eq!(
        ds,
        "CPU, last 100 us, mean 100 us, 0 copies by the GPU and 1 by the processor, 0 MiB"
    );
    let prefix = [String::from("root"), String::from("win")];
    write_scoped_auto_key_into(&mut ds, &prefix, "btn", 7);
    assert_eq!(ds, "root/win/btn#7");
    write_scoped_key_into(&mut ds, &prefix, "ok");
    assert_eq!(ds, "root/win/ok");

    // Module 6: service_ipc (copy_into, *_vec_into, dispatch_frame_vec_into + TLS HTTP single-call proof)
    let mut broker = ServiceBroker::new();
    let _g_pref = broker
        .grant(
            10,
            ServiceCapability::Preferences {
                namespace: String::from("app.cfg"),
                max_bytes: 4096,
                max_keys: 16,
                allow_write: true,
            },
        )
        .unwrap();
    let _g_http = broker
        .grant(
            10,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("example.com")],
                max_request_bytes: 4096,
                max_response_bytes: 8192,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let req_set = ServiceRequest::PreferencesSet {
        namespace: String::from("app.cfg"),
        key: String::from("theme"),
        value: String::from("dark"),
    };
    let mut req_buf = Vec::new();
    encode_request_vec_into(1, &req_set, &mut req_buf).unwrap();
    assert_eq!(req_buf, encode_request_frame(1, &req_set).unwrap());

    let mut resp_buf = Vec::new();
    broker
        .dispatch_frame_vec_into(10, &req_buf, &mut resp_buf)
        .unwrap();
    let (_, _, _, r_dec) = decode_response_ref(&resp_buf).unwrap();
    assert_eq!(r_dec, Ok(ServiceResponseRef::Ack));

    let req_keys = ServiceRequestRef::PreferencesKeys {
        namespace: "app.cfg",
    };
    encode_request_ref_vec_into(2, &req_keys, &mut req_buf).unwrap();
    broker
        .dispatch_frame_vec_into(10, &req_buf, &mut resp_buf)
        .unwrap();
    let (_, _, _, k_dec) = decode_response_ref(&resp_buf).unwrap();
    let ServiceResponseRef::PreferencesKeys(keys_ref) = k_dec.unwrap() else {
        panic!("expected keys");
    };
    let mut copied_keys = Vec::new();
    keys_ref.copy_into(&mut copied_keys);
    assert_eq!(copied_keys, vec![String::from("theme")]);

    struct CountingHttpProvider(usize);
    impl ServiceProvider for CountingHttpProvider {
        fn on_tls_http(
            &mut self,
            _proc_id: u64,
            _method: HttpMethod,
            _host: &str,
            _port: u16,
            _path: &str,
            _headers: &[(String, String)],
            _body: &[u8],
        ) -> Result<TlsHttpReply, i64> {
            self.0 += 1;
            Ok(TlsHttpReply {
                status_code: 200,
                headers: vec![(String::from("x-test"), String::from("ok"))],
                body: vec![b'A'; 6000],
            })
        }
    }
    let http_req = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Get,
        host: String::from("example.com"),
        port: 443,
        path: String::from("/big"),
        headers: vec![(String::from("accept"), String::from("*/*"))],
        body: Vec::new(),
    };
    encode_request_vec_into(3, &http_req, &mut req_buf).unwrap();
    let (_, dec_http_req) = decode_request_ref(&req_buf).unwrap();
    if let ServiceRequestRef::TlsHttpRequest { headers, .. } = dec_http_req {
        let mut h_out = Vec::new();
        headers.copy_into(&mut h_out);
        assert_eq!(h_out, vec![(String::from("accept"), String::from("*/*"))]);
    } else {
        panic!("expected http req");
    }
    let mut prov = CountingHttpProvider(0);
    let mut empty_resp = Vec::new();
    broker
        .dispatch_frame_vec_into_with(10, &req_buf, &mut prov, &mut empty_resp)
        .unwrap();
    assert_eq!(prov.0, 1, "TLS HTTP provider must be invoked exactly once");
    let (_, _, _, http_dec) = decode_response_ref(&empty_resp).unwrap();
    let ServiceResponseRef::TlsHttpResponse {
        status_code,
        headers,
        body,
    } = http_dec.unwrap()
    else {
        panic!("expected http resp");
    };
    assert_eq!(status_code, 200);
    assert_eq!(body.len(), 6000);
    let mut resp_hdrs = Vec::new();
    headers.copy_into(&mut resp_hdrs);
    assert_eq!(
        resp_hdrs,
        vec![(String::from("x-test"), String::from("ok"))]
    );

    let mut enc_resp_vec = Vec::new();
    let resp_ok = Ok(ServiceResponse::BytesTransferred(123));
    encode_response_vec_into(
        9,
        ServiceKind::AudioPlayback,
        2,
        &resp_ok,
        &mut enc_resp_vec,
    )
    .unwrap();
    assert_eq!(
        enc_resp_vec,
        encode_response_frame(9, ServiceKind::AudioPlayback, 2, &resp_ok).unwrap()
    );
    encode_response_ref_vec_into(
        9,
        ServiceKind::AudioPlayback,
        2,
        &Ok(ServiceResponseRef::BytesTransferred(123)),
        &mut enc_resp_vec,
    )
    .unwrap();
    assert_eq!(
        enc_resp_vec,
        encode_response_frame(9, ServiceKind::AudioPlayback, 2, &resp_ok).unwrap()
    );

    // Module 7: kernel_driver_build_intents_hotpath
    let mut p_scratch = String::new();
    let p_a = parse_autonomy_policy_patch_json(r#"{"allow_llm_rollback":true}"#).unwrap();
    let p_b = parse_autonomy_policy_patch_json_with_scratch(
        r#"{"allow_llm_rollback":true}"#,
        &mut p_scratch,
    )
    .unwrap();
    assert_eq!(p_a, p_b);
    let trial = parse_driver_trial_request(
        r#"{"name":"sim","device":{"kind":"sim"},"capabilities":[{"kind":"sim_device"}]}"#,
        1_000_000,
    )
    .unwrap();
    assert_eq!(trial.name, "sim");

    let mut d_out = String::from("PFX:");
    append_prefixed_display_into(&mut d_out, "err: ", 7u32);
    assert_eq!(
        d_out,
        format!("PFX:{}", format_prefixed_display("err: ", 7u32))
    );
    d_out.truncate(4);
    append_prefixed_debug_into(&mut d_out, "dbg: ", &Some(9u32));
    assert_eq!(
        d_out,
        format!("PFX:{}", format_prefixed_debug("dbg: ", &Some(9u32)))
    );
    d_out.truncate(4);
    let bar_k = PciBarErrKind::MapFailed {
        phys_base: 0xF600_0000,
        err: "unmapped",
    };
    append_pci_bar_err_into(&mut d_out, bar_k, 1, 2, 3, 0);
    assert_eq!(
        d_out,
        format!("PFX:{}", format_pci_bar_err(bar_k, 1, 2, 3, 0))
    );
    d_out.truncate(4);
    let fail_k = FaultRoundFailure::FaultUndetected {
        round: 2,
        mode: SimFaultMode::BusyTimeout,
    };
    append_fault_round_failure_into(&mut d_out, fail_k);
    assert_eq!(d_out, format!("PFX:{}", format_fault_round_failure(fail_k)));
    let mw_v = MacroWorkerExecErrView {
        exit_code: -1,
        unit_idx: 2,
        macro_worker: "mw",
        fault_vector: Some(6),
        include_fault: true,
        worker_allocated_after: 0,
        arena_bytes_after: 1024,
        detail: "boom",
    };
    d_out.truncate(4);
    append_macro_worker_err_into(&mut d_out, &mw_v);
    assert_eq!(d_out, format!("PFX:{}", format_macro_worker_err(&mw_v)));
    let rc_v = NativeRustcUnitErrView {
        exit_code: 1,
        unit_idx: 0,
        rustc_slices: 12,
        rustc_peak_bytes: 32 << 20,
        worker_allocated_after: 0,
        arena_bytes_after: 0,
        provenance: " prov=ok",
        detail: "err",
    };
    d_out.truncate(4);
    append_native_rustc_unit_err_into(&mut d_out, &rc_v);
    assert_eq!(
        d_out,
        format!("PFX:{}", format_native_rustc_unit_err(&rc_v))
    );

    // Module 8: kernel_svm_uefi_mmio_pass2_hotpath
    let (exp_b, exp_l, exp_c) =
        build_guest_launch_scripts("exec app\n", true, true, Some(["a", "b"]), false);
    let mut gbufs = GuestLaunchScriptBuffers::new();
    let (hl, hc) = build_guest_launch_scripts_into(
        "exec app\n",
        true,
        true,
        Some(["a", "b"]),
        false,
        &mut gbufs,
    );
    assert!((hl, hc) == (true, true));
    assert_eq!(gbufs.base, exp_b);
    assert_eq!(Some(gbufs.live), exp_l);
    assert_eq!(Some(gbufs.capture), exp_c);

    let mut pre = String::with_capacity(128);
    pre.push_str("decode err");
    let (ws_err, ws_stats) = measure_allocs(|| format_workspace_decode_err(pre, 4096, "tail"));
    assert_eq!(
        ws_stats,
        (0, 0, 0),
        "format_workspace_decode_err should mutate in place"
    );
    assert_eq!(
        ws_err,
        "decode err arena_bytes_after=4096\nserial_tail:\ntail"
    );

    let mut lm_out = String::new();
    write_long_mode_probe_json_into(
        &mut lm_out,
        &LongModeProbeJsonView {
            ok: true,
            exit_code: 0x78,
            guest_rax: 1,
            guest_rip: 0x1000,
            total_exits: 5,
            io_exits: 2,
            serial: "line1\n\"quoted\"\n🚀",
            shared_px: [1, 2, 3, 255],
            arena_mib_during: 4,
            arena_bytes_after: 0,
        },
    );
    assert!(lm_out.contains(r#""serial":"line1\n'quoted'\n🚀""#));
    let mut cmd_out = String::new();
    write_storage_service_cmdline_into(&mut cmd_out, 3_800_000, [0xD000_9000u64, 0xD000_B000]);
    assert!(cmd_out.contains("virtio_mmio.device=4K@0xd0009000:3"));

    // Module 9: kernel_tail_apps_pol_hotpath
    let mut t_out = String::new();
    write_usb_net_status_json(
        &mut t_out,
        &UsbNetStats {
            link_up: true,
            vendor: 0x0BDA,
            product: 0x8153,
            mac: [0x02, 0xAB, 0xCD, 0x00, 0x11, 0xFF],
            leased: true,
            rx_frames: 10,
            tx_frames: 20,
            rx_dropped: 0,
            tx_dropped: 0,
            tx_queue_drops: 0,
            tx_peak_queued: 4,
            rx_errors: 0,
        },
    );
    assert!(t_out.contains("\"mac\":\"02:ab:cd:00:11:ff\""));
    let mut p_out = String::new();
    let cfg = PrintSpoolPolicyConfig::default();
    let rep = PrintSpoolSelftestReport {
        passed: true,
        airgap_lan_block_verified: true,
        physical_confirm_and_isolation_verified: true,
        quota_and_payload_guard_verified: true,
        title_sanitize_and_lock_redact_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok"),
    };
    write_print_spool_policy_json(
        &mut p_out,
        &PrintSpoolKernelView {
            queries: 1,
            policy: &cfg,
            lock_screen_active: false,
            airgap_enabled: true,
            last_selftest: Some(&rep),
        },
    );
    assert!(p_out.starts_with("{\"codec\":{\"generation\":"));
    assert!(p_out.contains("\"detail\":\"ok\""));
    assert!(p_out.ends_with(",\"queries\":1}\n"));
    p_out.clear();
    let ctrls = [String::from("open")];
    let entries = [AppEntryJsonView {
        handle: 1,
        run: 2,
        surface: 3,
        name: "App",
        kind: "linux",
        pinned: true,
        controls: &ctrls,
    }];
    write_app_entries_list_json(&mut p_out, entries.into_iter());
    assert!(p_out.starts_with('[') && p_out.ends_with(']'));

    let mut b_ap = String::from("PFX:");
    append_block_disk_name_into(BlockBackendKind::Nvme, 123456, &mut b_ap);
    assert_eq!(b_ap, "PFX:nvme123456");
    write_block_disk_name_into(BlockBackendKind::Usb, 7, &mut b_ap);
    assert_eq!(b_ap, "usb7");
    let mut i_ap = String::from("PFX:");
    append_program_icon_name_into("img", "prog", &mut i_ap);
    assert_eq!(i_ap, "PFX:img/prog");
    write_program_icon_name_into("img", "prog", &mut i_ap);
    assert_eq!(i_ap, "img/prog");
    assert!(write_kept_cards_text_into(
        ["A", "B"].into_iter(),
        &mut i_ap
    ));
    assert!(i_ap.contains("A, B"));

    // Module 10: kernel_desktop_reg_wififw_hotpath
    let mut win_imgs = Vec::new();
    let (_, no_win_stats) =
        measure_allocs(|| probe_windows_vm_images(&[], |_| false, &mut win_imgs));
    assert_eq!(no_win_stats, (0, 0, 0));
    assert!(win_imgs.is_empty());

    let mut probe_scratch = String::with_capacity(64);
    let profiles = [ContainerProfile::new_default(
        String::from("win"),
        String::from("Windows 11"),
        String::from(DEFAULT_WIN11_IMAGE_PATH),
    )];
    probe_windows_vm_images_with_scratch(&profiles, |_| true, &mut probe_scratch, &mut win_imgs);
    assert_eq!(win_imgs, vec![String::from(DEFAULT_WIN11_IMAGE_PATH)]);
    let (_, reuse_probe_stats) = measure_allocs(|| {
        probe_windows_vm_images_with_scratch(
            &profiles,
            |_| true,
            &mut probe_scratch,
            &mut win_imgs,
        );
    });
    assert_eq!(reuse_probe_stats, (0, 0, 0));

    let db_v = DesktopBridgeStatusView {
        granted: true,
        grant_id: 7,
        content_seq: 8,
        cursor_seq: 9,
        windows: 3,
        snapshots_served: 10,
        snapshots_unchanged: 20,
        denied_calls: 0,
        mouse_packets: 100,
        mouse_button_downs: 5,
        mouse_button_ups: 5,
        last_buttons: 1,
    };
    let mut db_a = String::from("PFX:");
    append_desktop_bridge_status_json_into(&mut db_a, &db_v);
    let mut db_b = String::from("DIRTY");
    write_desktop_bridge_status_json_into(&mut db_b, &db_v);
    assert_eq!(db_a, format!("PFX:{db_b}"));

    write_iwl_tlv_scan_error_into(
        &mut db_b,
        IwlTlvScanError::TruncatedTlv {
            tlv_type: 19,
            tlv_len: 4096,
        },
    );
    assert_eq!(db_b, "truncated TLV type=19 len=4096");
    write_lossy_utf8_into(&mut db_b, b"ok\xFF!");
    assert_eq!(db_b, "ok\u{FFFD}!");
}

#[test]
fn adversarial_720_probes_across_all_ten_modules() {
    let mut rng = 0x5EED_3310_CAFE_BABEu64;
    let mut buf_a = String::with_capacity(512);
    let mut buf_b = String::with_capacity(512);
    let mut scratch = String::with_capacity(256);
    let mut asm_out = Vec::with_capacity(128);
    let mut asm_scratch = X86AsmScratch::with_capacity(16);
    let mut probes = 0usize;

    // 256 probes on IPV4, MAC, floor offsets, sanitized log truncation at every UTF-8 byte boundary.
    let utf8_sample = "ok\t\"a\\b\n€🚀界end";
    for i in 0..256usize {
        let r = xorshift64(&mut rng);
        let ip = [r as u8, (r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8];
        write_ipv4_into(&mut buf_a, ip);
        assert_eq!(buf_a, format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3]));

        let mac = [
            r as u8,
            (r >> 8) as u8,
            (r >> 16) as u8,
            (r >> 24) as u8,
            (r >> 32) as u8,
            (r >> 40) as u8,
        ];
        write_mac_lower_into(&mut buf_a, mac);
        assert_eq!(
            buf_a,
            format!(
                "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
            )
        );

        let mm = (r >> 48) as i16;
        buf_a.clear();
        append_vr_floor_offset_notice_into(&mut buf_a, mm);
        assert_eq!(buf_a, format!("Standing floor offset: {mm:+} mm"));

        let cap = i % (utf8_sample.len() + 3);
        let san = format_sanitized_log_line(utf8_sample, cap);
        assert!(san.len() <= cap);
        assert!(san.bytes().all(|b| (0x20..=0x7E).contains(&b)));
        probes += 1;
    }

    // 256 probes on NVMe error log / SMART hex & signed temps + human sizes.
    for i in 0..256usize {
        let r = xorshift64(&mut rng);
        let sc = (i & 0xFF) as u8;
        let sct = ((r >> 8) & 0x7) as u16;
        let loc = (r >> 16) as u16;
        let lba = r;
        let nsid = (r >> 32) as u32;
        let slot = sample_error_log_slot(ErrorSlotSpec {
            err_cnt: (i as u64) + 1,
            sqid: 3,
            cmdid: 9,
            sct,
            sc,
            param_loc: loc,
            lba,
            nsid,
        });
        buf_a.clear();
        write_nvme_error_log_entries_into(&slot, &mut buf_a);
        let expected = format!(
            "    #0 cnt={} ns={nsid} lba={lba:#x} ({lba}) sct={sct} sc={sc:#04x} sq=3 cid=9 loc={loc:#x}\n",
            i + 1
        );
        assert_eq!(buf_a, expected);

        let sz = if i == 0 {
            0
        } else if i == 1 {
            u64::MAX
        } else {
            r & ((1u64 << 42) - 1)
        };
        buf_b.clear();
        write_size_human_into(sz, &mut buf_b);
        assert!(buf_b.ends_with(" MB") || buf_b.ends_with(" GB"));
        probes += 1;
    }

    // 208 probes on malformed JSON, u32 overflow, x86 asm edge cases, stage tags, paths.
    for i in 0..208usize {
        let r = xorshift64(&mut rng);
        let over = u64::from(u32::MAX) + 1 + (r & 0xFFFF);
        let body = format!("{{\"name\":\"d\",\"revision\":{over}}}");
        let err = parse_driver_install_request(&body, &mut scratch).unwrap_err();
        assert_eq!(err, format!("'revision' out of u32 range ({over})"));

        let bad_asm = format!("mov rax, 1\nbadop_{i} rbx");
        let aerr = assemble_x86_64_into(&bad_asm, &mut asm_out, &mut asm_scratch).unwrap_err();
        assert_eq!(
            aerr,
            format!("line 2: unsupported instruction 'badop_{i} rbx'")
        );

        let consts = [("SHAPE_DITHER", f64::from((i & 1) as u32))];
        write_stage_tag_into(&mut buf_a, "lbl", "shape_fs", &consts);
        assert!(buf_a.starts_with("lbl:shape_fs"));

        write_full_path_into(&mut buf_b, "/data/sub", |_| false);
        assert_eq!(buf_b, "/data0/sub");
        probes += 1;
    }

    assert!(
        probes >= 720,
        "expected >= 720 adversarial probes, got {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_10000_ops_proof() {
    assert_canary();

    let mut out = String::with_capacity(4096);
    let mut scratch = String::with_capacity(512);
    let mut script_bufs = GuestLaunchScriptBuffers::with_capacity(512);
    let mut win_imgs = vec![String::with_capacity(64)];
    let mut req_vec = Vec::with_capacity(256);
    let mut resp_vec = Vec::with_capacity(4096);
    let mut keys_vec = vec![String::with_capacity(32)];

    let drv_view = DriverServiceStatusView {
        name: "drv0",
        revision: 3,
        state: "running",
        running: true,
        instance_id: 99,
        restarts: 0,
        max_restarts: 3,
        faults: 0,
        requests_handled: 500,
        pending_requests: 0,
        active_grants: 2,
        granted_ops: 500,
        unauthorized_attempts: 0,
        iommu_active: true,
        process_bytes: 65536,
        cpu_ns: 12345,
        slices: 7,
        last_exit_code: 0,
        last_fault_vector: None,
        last_revoked: 0,
        last_leaked_bytes: 0,
        last_iommu_quarantined: false,
        last_flr_attempted: 0,
        last_flr_ok: true,
        last_error: None,
    };
    let smart = sample_smart_page(SmartSpec {
        crit: 0,
        temp_k: 315,
        spare: 100,
        spare_th: 10,
        used_pct: 1,
        read_units: 1000,
        write_units: 2000,
        power_cycles: 10,
        power_hrs: 500,
        unsafe_sd: 0,
        media_err: 0,
        err_logs: 0,
    });
    let err_slot = sample_error_log_slot(ErrorSlotSpec {
        err_cnt: 1,
        sqid: 0,
        cmdid: 1,
        sct: 2,
        sc: 0x0A,
        param_loc: 4,
        lba: 0x100,
        nsid: 1,
    });
    let nvme_entry = NvmeControllerHealthRef {
        index: 0,
        pci_loc: (1, 0, 0),
        model: "NVME",
        firmware: "1.0",
        serial: "SN",
        unavailable_state: None,
        smart: Some(&smart),
        error_log: Some(&err_slot),
    };
    let consts = [("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 1.0)];
    let profiles = [ContainerProfile::new_default(
        String::from("win"),
        String::from("Windows 11"),
        String::from(DEFAULT_WIN11_IMAGE_PATH),
    )];
    let usb_stats = UsbNetStats {
        link_up: true,
        vendor: 0x0BDA,
        product: 0x8153,
        mac: [0x02, 0x11, 0x22, 0x33, 0x44, 0x55],
        leased: true,
        rx_frames: 1,
        tx_frames: 2,
        rx_dropped: 0,
        tx_dropped: 0,
        tx_queue_drops: 0,
        tx_peak_queued: 1,
        rx_errors: 0,
    };

    let mut broker = ServiceBroker::new();
    broker
        .grant(
            1,
            ServiceCapability::Preferences {
                namespace: String::from("ns"),
                max_bytes: 4096,
                max_keys: 8,
                allow_write: true,
            },
        )
        .unwrap();
    let set_req = ServiceRequestRef::PreferencesSet {
        namespace: "ns",
        key: "k",
        value: "v",
    };
    encode_request_ref_vec_into(1, &set_req, &mut req_vec).unwrap();
    broker
        .dispatch_frame_vec_into(1, &req_vec, &mut resp_vec)
        .unwrap();
    let keys_req = ServiceRequestRef::PreferencesKeys { namespace: "ns" };
    encode_request_ref_vec_into(2, &keys_req, &mut req_vec).unwrap();

    // Warm up every reusable buffer once.
    broker
        .dispatch_frame_vec_into(1, &req_vec, &mut resp_vec)
        .unwrap();
    probe_windows_vm_images_with_scratch(&profiles, |_| true, &mut scratch, &mut win_imgs);
    build_guest_launch_scripts_into(
        "exec app\n",
        true,
        true,
        Some(["a"]),
        false,
        &mut script_bufs,
    );

    let (checksum, stats) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..1_000 {
            // 10 ops per iteration = 10,000 ops total across all 10 modules!
            out.clear();
            write_driver_service_status_item_json(&drv_view, &mut out);
            acc = acc.wrapping_add(out.len() as u64);

            out.clear();
            write_nvme_smart_and_gpt_into(core::slice::from_ref(&nvme_entry), 1, "", &mut out);
            write_nvme_error_log_entries_into(&err_slot, &mut out);
            acc = acc.wrapping_add(out.len() as u64);

            out.clear();
            append_sanitized_log_line_into(&mut out, "hello\tworld", 11);
            acc = acc.wrapping_add(out.len() as u64);

            write_stage_tag_into(&mut out, "ui_rect", "shape_fs", &consts);
            acc = acc.wrapping_add(out.len() as u64);

            write_full_path_into(&mut out, "/data/file.txt", |_| false);
            append_ipv4_into(&mut out, [10, 0, 2, 15]);
            acc = acc.wrapping_add(out.len() as u64);

            encode_request_ref_vec_into(2, &keys_req, &mut req_vec).unwrap();
            broker
                .dispatch_frame_vec_into(1, &req_vec, &mut resp_vec)
                .unwrap();
            if let Ok((_, _, _, Ok(ServiceResponseRef::PreferencesKeys(kr)))) =
                decode_response_ref(&resp_vec)
            {
                kr.copy_into(&mut keys_vec);
            }
            acc = acc.wrapping_add(resp_vec.len() as u64);

            let _ = parse_autonomy_policy_patch_json_with_scratch(
                r#"{"allow_llm_rollback":true}"#,
                &mut scratch,
            );
            acc = acc.wrapping_add(1);

            let _ = build_guest_launch_scripts_into(
                "exec app\n",
                true,
                true,
                Some(["a"]),
                false,
                &mut script_bufs,
            );
            acc = acc.wrapping_add(script_bufs.capture.len() as u64);

            out.clear();
            write_usb_net_status_json(&mut out, &usb_stats);
            acc = acc.wrapping_add(out.len() as u64);

            probe_windows_vm_images_with_scratch(&profiles, |_| true, &mut scratch, &mut win_imgs);
            acc = acc.wrapping_add(win_imgs.len() as u64);
        }
        acc
    });
    assert_ne!(checksum, 0);
    assert_eq!(
        stats,
        (0, 0, 0),
        "10,000 steady-state ops must allocate (0, 0, 0), got {stats:?}"
    );
}

struct AbabResult {
    old_allocs: (usize, usize, usize),
    new_allocs: (usize, usize, usize),
}

fn run_abab_pair(
    name: &str,
    mut old_fn: impl FnMut() -> u64,
    mut new_fn: impl FnMut() -> u64,
) -> AbabResult {
    let mut t_old = [0u128; 2];
    let mut t_new = [0u128; 2];
    let mut hashes_old = [0u64; 2];
    let mut hashes_new = [0u64; 2];
    let mut old_allocs = (0, 0, 0);
    let mut new_allocs = (0, 0, 0);

    for round in 0..2 {
        let s0 = Instant::now();
        let (h0, a0) = measure_allocs(|| core::hint::black_box(old_fn()));
        hashes_old[round] = h0;
        t_old[round] = s0.elapsed().as_micros();
        if round == 0 {
            old_allocs = a0;
        }

        let s1 = Instant::now();
        let (h1, a1) = measure_allocs(|| core::hint::black_box(new_fn()));
        hashes_new[round] = h1;
        t_new[round] = s1.elapsed().as_micros();
        if round == 0 {
            new_allocs = a1;
        }
    }

    assert_eq!(hashes_old[0], hashes_old[1], "{name}: old hash unstable");
    assert_eq!(hashes_new[0], hashes_new[1], "{name}: new hash unstable");
    assert_eq!(
        hashes_old[0], hashes_new[0],
        "{name}: bit-exact hash mismatch old={:#x} new={:#x}",
        hashes_old[0], hashes_new[0]
    );

    let med_old = t_old[0].min(t_old[1]).max(1);
    let med_new = t_new[0].min(t_new[1]).max(1);
    let ratio = (med_old as f64) / (med_new as f64);
    println!(
        "ABAB {name:34}: old={:?}us ({}a/{}B) | new={:?}us ({}a/{}B) | speedup={ratio:.2}x | hash={:#018x}",
        t_old, old_allocs.0, old_allocs.2, t_new, new_allocs.0, new_allocs.2, hashes_new[0]
    );
    AbabResult {
        old_allocs,
        new_allocs,
    }
}

#[test]
fn abab_release_benchmarks_stream331() {
    assert_canary();

    // 1. kernel_services_hotpath: old core::fmt::write! vs new zero-fmt write_driver_service_status_item_json
    let drv = DriverServiceStatusView {
        name: "nvme_drv",
        revision: 4,
        state: "running",
        running: true,
        instance_id: 42,
        restarts: 1,
        max_restarts: 5,
        faults: 1,
        requests_handled: 123_456,
        pending_requests: 2,
        active_grants: 4,
        granted_ops: 99_999,
        unauthorized_attempts: 0,
        iommu_active: true,
        process_bytes: 262_144,
        cpu_ns: 9_876_543,
        slices: 77,
        last_exit_code: -1,
        last_fault_vector: Some(14),
        last_revoked: 3,
        last_leaked_bytes: 0,
        last_iommu_quarantined: false,
        last_flr_attempted: 1,
        last_flr_ok: true,
        last_error: Some("timeout"),
    };
    let mut b1_old = String::with_capacity(1024);
    let mut b1_new = String::with_capacity(1024);
    let r1 = run_abab_pair(
        "ksvc_driver_status_zero_fmt",
        || {
            let mut h = 0u64;
            for _ in 0..15_000 {
                b1_old.clear();
                let _ = write!(
                    b1_old,
                    "{{\"name\":\"{}\",\"revision\":{},\"state\":\"{}\",\"running\":{},\"instance_id\":{},\"restarts\":{},\"max_restarts\":{},\"faults\":{},\"requests_handled\":{},\"pending_requests\":{},\"active_grants\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"iommu_active\":{},\"process_bytes\":{},\"cpu_ns\":{},\"slices\":{},\"last_exit_code\":{},\"last_fault_vector\":{},\"last_revoked\":{},\"last_leaked_bytes\":{},\"last_iommu_quarantined\":{},\"last_flr_attempted\":{},\"last_flr_ok\":{},\"last_error\":\"{}\"}}",
                    drv.name,
                    drv.revision,
                    drv.state,
                    drv.running,
                    drv.instance_id,
                    drv.restarts,
                    drv.max_restarts,
                    drv.faults,
                    drv.requests_handled,
                    drv.pending_requests,
                    drv.active_grants,
                    drv.granted_ops,
                    drv.unauthorized_attempts,
                    drv.iommu_active,
                    drv.process_bytes,
                    drv.cpu_ns,
                    drv.slices,
                    drv.last_exit_code,
                    drv.last_fault_vector.unwrap(),
                    drv.last_revoked,
                    drv.last_leaked_bytes,
                    drv.last_iommu_quarantined,
                    drv.last_flr_attempted,
                    drv.last_flr_ok,
                    drv.last_error.unwrap(),
                );
                h = h.wrapping_add(fnv1a64(b1_old.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..15_000 {
                b1_new.clear();
                write_driver_service_status_item_json(&drv, &mut b1_new);
                h = h.wrapping_add(fnv1a64(b1_new.as_bytes()));
            }
            h
        },
    );

    // 2. storage_fs_hotpath: old core::fmt::writeln! vs new zero-fmt NVMe SMART + Error Log
    let smart = sample_smart_page(SmartSpec {
        crit: 0,
        temp_k: 315,
        spare: 100,
        spare_th: 10,
        used_pct: 3,
        read_units: 50_000,
        write_units: 25_000,
        power_cycles: 20,
        power_hrs: 800,
        unsafe_sd: 1,
        media_err: 0,
        err_logs: 2,
    });
    let err_slot = sample_error_log_slot(ErrorSlotSpec {
        err_cnt: 5,
        sqid: 1,
        cmdid: 42,
        sct: 2,
        sc: 0x0A,
        param_loc: 0x10,
        lba: 0xDEAD_BEEF,
        nsid: 1,
    });
    let nvme_entry = NvmeControllerHealthRef {
        index: 0,
        pci_loc: (0x01, 0x00, 0),
        model: "WD_BLACK",
        firmware: "FW1",
        serial: "SN1",
        unavailable_state: None,
        smart: Some(&smart),
        error_log: Some(&err_slot),
    };
    let mut b2_old = String::with_capacity(1024);
    let mut b2_new = String::with_capacity(1024);
    let r2 = run_abab_pair(
        "storage_nvme_smart_err_zero_fmt",
        || {
            let mut h = 0u64;
            for _ in 0..15_000 {
                b2_old.clear();
                let s =
                    cranos_runtime::storage_fs_hotpath::NvmeSmartDecoded::parse(&smart).unwrap();
                let _ = writeln!(b2_old, "NVMe SMART & Storage Audit (1 ctrl / 1 ns):");
                let _ = writeln!(
                    b2_old,
                    "  [nvme{}] {:02x}:{:02x}.{} '{}' fw='{}' sn='{}'",
                    nvme_entry.index,
                    nvme_entry.pci_loc.0,
                    nvme_entry.pci_loc.1,
                    nvme_entry.pci_loc.2,
                    nvme_entry.model,
                    nvme_entry.firmware,
                    nvme_entry.serial
                );
                let _ = writeln!(
                    b2_old,
                    "    SMART: crit={:#x} temp={}C spare={}% (thr {}%) wear={}% | read={}GiB written={}GiB | hrs={} cyc={} unsafe={} media_err={} err_log={}",
                    s.crit,
                    s.temp_c,
                    s.spare,
                    s.spare_th,
                    s.used_pct,
                    s.read_gib,
                    s.write_gib,
                    s.power_hrs,
                    s.power_cycles,
                    s.unsafe_sd,
                    s.media_err,
                    s.err_logs
                );
                let _ = writeln!(
                    b2_old,
                    "    #0 cnt={} ns={} lba={:#x} ({}) sct={} sc={:#04x} sq={} cid={} loc={:#x}",
                    5u64, 1u32, 0xDEAD_BEEFu64, 0xDEAD_BEEFu64, 2u16, 0x0Au8, 1u16, 42u16, 0x10u16
                );
                h = h.wrapping_add(fnv1a64(b2_old.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..15_000 {
                b2_new.clear();
                write_nvme_smart_and_gpt_into(
                    core::slice::from_ref(&nvme_entry),
                    1,
                    "",
                    &mut b2_new,
                );
                write_nvme_error_log_entries_into(&err_slot, &mut b2_new);
                h = h.wrapping_add(fnv1a64(b2_new.as_bytes()));
            }
            h
        },
    );

    // 3. kernel_gpu_vulkan_livewin_hotpath: old temp String alloc vs new zero-alloc write_stage_tag_into
    let consts = [("SHAPE_DITHER", 1.0), ("SHAPE_SOLID", 1.0)];
    let mut b3_old = String::with_capacity(128);
    let mut b3_new = String::with_capacity(128);
    let r3 = run_abab_pair(
        "gpu_stage_tag_with_consts",
        || {
            let mut h = 0u64;
            for _ in 0..40_000 {
                b3_old.clear();
                b3_old.push_str("ui_rect");
                b3_old.push(':');
                let mut key = String::with_capacity(8 + 32);
                semantic_entry_key_into("shape_fs", &consts, &mut key);
                b3_old.push_str(&key);
                h = h.wrapping_add(fnv1a64(b3_old.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..40_000 {
                write_stage_tag_into(&mut b3_new, "ui_rect", "shape_fs", &consts);
                h = h.wrapping_add(fnv1a64(b3_new.as_bytes()));
            }
            h
        },
    );

    // 4. kernel_vr_drv_build_desk_hotpath: old double-alloc sanitize vs new zero-alloc append_sanitized_log_line_into
    let raw_log = "driver fault: PCI BAR0 timeout\t0x12345678\nrecovering cleanly";
    let mut b4 = String::with_capacity(128);
    let r4 = run_abab_pair(
        "vr_sanitized_log_zero_alloc",
        || {
            let mut h = 0u64;
            for _ in 0..60_000 {
                let trunc = cranos_runtime::driver_sdk::truncate_utf8_bytes(raw_log, 48);
                let mut out = String::with_capacity(trunc.len());
                for ch in trunc.chars() {
                    out.push(if ch.is_ascii_graphic() || ch == ' ' {
                        ch
                    } else {
                        ' '
                    });
                }
                h = h.wrapping_add(fnv1a64(out.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..60_000 {
                b4.clear();
                append_sanitized_log_line_into(&mut b4, raw_log, 48);
                h = h.wrapping_add(fnv1a64(b4.as_bytes()));
            }
            h
        },
    );

    // 5. service_ipc: old owned encode_request_frame + dispatch_frame vs new encode_request_ref_vec_into + dispatch_frame_vec_into
    let make_broker = || {
        let mut br = ServiceBroker::new();
        br.grant(
            7,
            ServiceCapability::Preferences {
                namespace: String::from("app"),
                max_bytes: 4096,
                max_keys: 8,
                allow_write: true,
            },
        )
        .unwrap();
        let _ = br
            .execute(
                7,
                ServiceRequest::PreferencesSet {
                    namespace: String::from("app"),
                    key: String::from("mode"),
                    value: String::from("fast"),
                },
            )
            .unwrap();
        br
    };
    let mut broker_old = make_broker();
    let mut broker_new = make_broker();
    let owned_get = ServiceRequest::PreferencesGet {
        namespace: String::from("app"),
        key: String::from("mode"),
    };
    let ref_get = ServiceRequestRef::PreferencesGet {
        namespace: "app",
        key: "mode",
    };
    let mut req_v = Vec::with_capacity(128);
    let mut resp_v = Vec::with_capacity(4096);
    encode_request_ref_vec_into(1, &ref_get, &mut req_v).unwrap();
    broker_new
        .dispatch_frame_vec_into(7, &req_v, &mut resp_v)
        .unwrap();
    let r5 = run_abab_pair(
        "service_ipc_dispatch_vec_into",
        || {
            let mut h = 0u64;
            for id in 1..=20_000u64 {
                let req = encode_request_frame(id, &owned_get).unwrap();
                let resp = broker_old.dispatch_frame(7, &req).unwrap();
                h ^= fnv1a64(&resp);
            }
            h
        },
        || {
            let mut h = 0u64;
            for id in 1..=20_000u64 {
                encode_request_ref_vec_into(id, &ref_get, &mut req_v).unwrap();
                broker_new
                    .dispatch_frame_vec_into(7, &req_v, &mut resp_v)
                    .unwrap();
                h ^= fnv1a64(&resp_v);
            }
            h
        },
    );

    // 6. ui_frame_hotpath + desktop probe: old full_path_cow + format! IPv4 + realloc probe vs new zero-alloc
    let profiles = [ContainerProfile::new_default(
        String::from("win"),
        String::from("Windows 11"),
        String::from(DEFAULT_WIN11_IMAGE_PATH),
    )];
    let mut b6 = String::with_capacity(128);
    let mut p_scratch = String::with_capacity(64);
    let mut p_out = vec![String::with_capacity(64)];
    probe_windows_vm_images_with_scratch(&profiles, |_| true, &mut p_scratch, &mut p_out);
    let r6 = run_abab_pair(
        "ui_path_ipv4_and_win_probe",
        || {
            let mut h = 0u64;
            let mut tmp_out = Vec::new();
            for i in 0..25_000u32 {
                let p = full_path_cow("/data/docs/notes.txt", |_| false);
                let ip = format!("{}.{}.{}.{}", 192, 168, (i & 255) as u8, 42);
                tmp_out.clear();
                let mut pb = String::with_capacity(64);
                for prof in &profiles {
                    if cranos_runtime::app_model::is_windows_vm_profile(prof) {
                        cranos_runtime::app_model::normalize_windows_image_path_into(
                            &prof.image,
                            &mut pb,
                        );
                        if !tmp_out.iter().any(|k| k == &pb) {
                            tmp_out.push(String::from(pb.as_str()));
                        }
                    }
                }
                if !tmp_out.iter().any(|k| k == DEFAULT_WIN11_IMAGE_PATH) {
                    tmp_out.push(String::from(DEFAULT_WIN11_IMAGE_PATH));
                }
                h = h.wrapping_add(
                    fnv1a64(p.as_bytes()) ^ fnv1a64(ip.as_bytes()) ^ fnv1a64(tmp_out[0].as_bytes()),
                );
            }
            h
        },
        || {
            let mut h = 0u64;
            for i in 0..25_000u32 {
                write_full_path_into(&mut b6, "/data/docs/notes.txt", |_| false);
                let hp = fnv1a64(b6.as_bytes());
                write_ipv4_into(&mut b6, [192, 168, (i & 255) as u8, 42]);
                let hip = fnv1a64(b6.as_bytes());
                probe_windows_vm_images_with_scratch(
                    &profiles,
                    |_| true,
                    &mut p_scratch,
                    &mut p_out,
                );
                h = h.wrapping_add(hp ^ hip ^ fnv1a64(p_out[0].as_bytes()));
            }
            h
        },
    );

    assert_eq!(r1.new_allocs, (0, 0, 0));
    assert_eq!(r2.new_allocs, (0, 0, 0));
    assert!(r3.old_allocs.0 >= 40_000 && r3.new_allocs == (0, 0, 0));
    assert!(r4.old_allocs.0 >= 120_000 && r4.new_allocs == (0, 0, 0));
    assert!(r5.old_allocs.0 >= 60_000 && r5.new_allocs == (0, 0, 0));
    assert!(r6.old_allocs.0 >= 100_000 && r6.new_allocs == (0, 0, 0));
}
