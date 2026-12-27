use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_watchdog_policy::{
    APP_WATCHDOG_ABI_VERSION, AppWatchdogSelftestReport, DEFAULT_BG_CPU_THRESHOLD_PERMILLE,
    DEFAULT_BG_THROTTLE_CAP_PERMILLE, DEFAULT_DISK_THRASH_IOPS, DEFAULT_ENERGY_DRAIN_THRESHOLD,
    DEFAULT_EPHEMERAL_HARD_RSS_KIB, DEFAULT_HANG_THRESHOLD_MS, DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE,
    DEFAULT_RUNAWAY_DWELL_SAMPLES, MAX_WATCHED_APPS, RSS_HISTORY_WINDOW, WatchdogPolicyConfig,
    run_selftest as run_watchdog_selftest,
};
use cranos_runtime::capture_pipeline::{
    CaptureSaveMode, CaptureSelftestSummary, DEFAULT_MIN_FREE_RESERVE_BYTES, MAX_ARTIFACT_BYTES,
    MAX_CAPTURE_HEIGHT, MAX_CAPTURE_WIDTH, MAX_LEDGER_ENTRIES, MP4_TRAILER_RESERVE_BYTES,
    run_selftest as run_capture_selftest,
};
use cranos_runtime::compiler_differential::{
    COMPILER_DIFFERENTIAL_ABI_VERSION, DESKTOP_P99_BUDGET_US, DifferentialAcceptanceReport,
    MAX_CANCEL_REVOCATION_MS, MIN_CANCEL_STRESS_CYCLES, MIN_DIFFERENTIAL_PROGRAMS,
    REQUIRED_CLEAN_BUILDS, run_selftest as run_diff_selftest,
};
use cranos_runtime::dev_acceptance::{run_acceptance_suite, write_status_json_into};
use cranos_runtime::driver_sdk::MAX_DRIVER_DMA_BYTES;
use cranos_runtime::gpu_driver_sdk::GpuSdkProbeSummary;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    is_valid_blob_segment, write_blob_namespace_dir_into, write_blob_path_into,
};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    CapturePipelineStatusView, NetDriverSdkStatusView, NvmeMmioTraceView, PciFunctionBodyView,
    PciFunctionHeaderView, PciNetControllerView, RemoteAccessStatusView,
    StorageDriverSdkStatusView, WorkStateStatusView, build_blob_namespace_dir, build_blob_path,
    decode_ids_text_utf8_lossy, filter_sort_valid_blob_keys, push_capped_trace_line,
    write_app_watchdog_selftest_json_into, write_app_watchdog_status_json_into,
    write_capture_pipeline_selftest_json_into, write_capture_pipeline_status_json_into,
    write_compiler_differential_selftest_json_into, write_compiler_differential_status_json_into,
    write_gpu_probe_invariant_err_into, write_hwids_fallback_path_into,
    write_hwids_loaded_summary_into, write_hwids_not_found_into, write_hwids_source_suffix_into,
    write_hwids_vendor_prefix_into, write_net_driver_sdk_selftest_json_into,
    write_net_driver_sdk_status_json_into, write_net_route_policy_selftest_json_into,
    write_net_route_policy_status_json_into, write_no_pci_function_err_into,
    write_nvme_intx_trace_into, write_nvme_mmio_write_trace_into, write_nvme_msi_trace_into,
    write_nvme_pci_write_trace_into, write_package_update_selftest_json_into,
    write_package_update_status_json_into, write_pci_bar_io_line_into,
    write_pci_bar_mem32_line_into, write_pci_bar_mem64_line_into, write_pci_bdf_body_into,
    write_pci_bdf_header_into, write_pci_cap_item_into, write_proc_macro_selftest_json_into,
    write_proc_macro_status_json_into, write_remote_access_selftest_json_into,
    write_remote_access_status_json_into, write_secret_vault_selftest_json_into,
    write_secret_vault_status_json_into, write_storage_driver_sdk_selftest_json_into,
    write_storage_driver_sdk_status_json_into, write_unsaved_loss_body_into,
    write_unsaved_loss_title_into, write_url_router_selftest_json_into,
    write_url_router_status_json_into, write_vram_bundle_alloc_err_into,
    write_vram_llm_cap_err_into, write_vram_persistent_alloc_err_into,
    write_work_state_status_json_into,
};
use cranos_runtime::net_driver_sdk::{
    MAX_ETH_FRAME_BYTES, MAX_MTU, MAX_NAPI_POLL_BUDGET, MAX_RING_DESCRIPTORS, MIN_ETH_FRAME_BYTES,
    MIN_MTU, NET_DRIVER_SDK_VERSION, run_kernel_selftest,
};
use cranos_runtime::net_route_policy::{
    METRIC_LOOPBACK, METRIC_PHYSICAL_ETHERNET, METRIC_USB_EXPLICIT_UPLINK,
    METRIC_USB_PERIPHERAL_DIRECT, METRIC_WIFI_STATION, NET_ROUTE_POLICY_ABI_VERSION,
    NetRouteSelftestReport, run_selftest as run_net_route_selftest,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::package_update_policy::{
    DEFAULT_CACHE_QUOTA_BYTES, MAX_CONCURRENT_TXS, MAX_INSTALLED_PACKAGES, MAX_LAYERS,
    MAX_OFFLINE_CACHE_ENTRIES, PACKAGE_UPDATE_POLICY_ABI_VERSION, PackageUpdateSelftestReport,
    run_selftest as run_pkg_selftest,
};
use cranos_runtime::proc_macro_sandbox::{
    DEFAULT_MAX_CARGO_DIRECTIVES, DEFAULT_MAX_MEMORY_MIB, DEFAULT_MAX_OUTPUT_KIB,
    DEFAULT_MAX_WALL_MS, DEFAULT_SOURCE_DATE_EPOCH, MAX_EXPANSION_CACHE_ENTRIES,
    PROC_MACRO_SANDBOX_ABI_VERSION, ProcMacroSandboxConfig, ProcMacroSandboxSelftestReport,
    run_selftest as run_proc_macro_selftest,
};
use cranos_runtime::remote_access_policy::{
    DEFAULT_BASE_BACKOFF_MS, DEFAULT_MAX_BACKOFF_MS, DEFAULT_MAX_FAILED_ATTEMPTS,
    DEFAULT_SESSION_IDLE_TIMEOUT_MS, MAX_ALLOWLIST_CIDRS, PolicySnapshot,
    REMOTE_ACCESS_POLICY_ABI_VERSION, RemoteAccessSelftestReport,
    run_selftest as run_remote_selftest,
};
use cranos_runtime::secret_vault_policy::{
    DEFAULT_CLIPBOARD_TTL_MS, DEFAULT_IDLE_SEAL_TIMEOUT_MS, DEFAULT_LEASE_TTL_MS,
    DEFAULT_MAX_CONSECUTIVE_FAILURES, SECRET_VAULT_POLICY_ABI_VERSION, VaultPolicyConfig,
    VaultSelftestReport, run_selftest as run_vault_selftest,
};
use cranos_runtime::storage_driver_sdk::{
    MAX_STORAGE_DMA_BYTES, MAX_STORAGE_DMA_LEASES_PER_DRIVER, MAX_STORAGE_GRANTS_PER_DRIVER,
    MAX_STORAGE_IO_SECTORS, MAX_STORAGE_QUEUE_DEPTH, STORAGE_DRIVER_ABI_VERSION,
    STORAGE_PAGE_BYTES, STORAGE_SECTOR_BYTES, StorageSelftestReport,
    run_selftest as run_storage_selftest,
};
use cranos_runtime::url_scheme_router::{
    MAX_GROUP_NAME_BYTES, MAX_HOST_SUFFIX_BYTES, MAX_LAUNCHES_PER_WINDOW_LIMIT, MAX_ROUTE_RULES,
    MAX_SCHEME_BYTES, MAX_URL_BYTES, RATE_WINDOW_MS, UrlRouterPolicy, UrlSelftestSummary,
    run_selftest as run_url_selftest,
};
use cranos_runtime::vram_layout::VramAllocError;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static ALLOC_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = ALLOC_COUNT.try_with(|c| c.get());
    let _ = ALLOC_BYTES.try_with(|b| b.get());
    let _ = ALLOC_DEPTH.try_with(|d| d.get());
}

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let ptr = unsafe { System.alloc(layout) };
            if active && !ptr.is_null() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            if active && !out.is_null() && new_size > layout.size() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ =
                    ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size - layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    touch_tls();
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));
    let out = f();
    let count = ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let bytes = ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (count, bytes, out)
}

#[inline]
fn rot_hash(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc;
    for &b in bytes {
        h = h
            .rotate_left(7)
            .wrapping_add(u64::from(b).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA5A5_5A5A_1234_5678;
    }
    h
}

fn ref_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn ref_json_escape_loose(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn ref_net_status(v: &NetDriverSdkStatusView, nics: &[PciNetControllerView<'_>]) -> String {
    let nic_strs: Vec<String> = nics
        .iter()
        .map(|d| {
            format!(
                "{{\"bdf\":\"{:02x}:{:02x}.{:x}\",\"bus\":{},\"dev\":{},\"func\":{},\"vendor_id\":{},\"device_id\":{},\"subclass\":{},\"class_name\":\"{}\"}}",
                d.bus,
                d.dev,
                d.func,
                d.bus,
                d.dev,
                d.func,
                d.vendor_id,
                d.device_id,
                d.subclass,
                ref_json_escape_loose(d.class_name)
            )
        })
        .collect();
    let selftest_json = match v.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"tx_packets\":{},\"rx_packets\":{},\"blocked_invalid_requests\":{},\"fault_recovery_cycles\":{},\"leaked_dma_bytes\":{},\"active_grants_after\":{},\"active_leases_after\":{}}}",
            v.selftest_runs,
            s.tx_packets,
            s.rx_packets,
            s.blocked_invalid_requests,
            s.fault_recovery_cycles,
            s.leaked_dma_bytes,
            s.active_grants_after,
            s.active_leases_after
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", v.selftest_runs),
    };
    format!(
        "{{\"ok\":true,\"sdk_version\":{},\"mediated_ring3_only\":true,\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_driver_domain_active\":{},\"bounds\":{{\"max_dma_bytes\":{},\"max_ring_descriptors\":{},\"napi_poll_budget\":{},\"min_mtu\":{},\"max_mtu\":{},\"min_frame_bytes\":{},\"max_frame_bytes\":{}}},\"pci_network_controllers\":[{}],\"selftest\":{}}}\n",
        NET_DRIVER_SDK_VERSION,
        v.iommu_hw_present,
        v.iommu_pci_isolatable,
        v.iommu_driver_domain_active,
        MAX_DRIVER_DMA_BYTES,
        MAX_RING_DESCRIPTORS,
        MAX_NAPI_POLL_BUDGET,
        MIN_MTU,
        MAX_MTU,
        MIN_ETH_FRAME_BYTES,
        MAX_ETH_FRAME_BYTES,
        nic_strs.join(","),
        selftest_json,
    )
}

fn ref_diff_report(report: &DifferentialAcceptanceReport) -> String {
    let crc = report.crc32();
    let corpus_hex = ref_hex_32(&report.corpus_digest);
    let artifact_hex = ref_hex_32(&report.artifact_sha256);
    format!(
        "{{\"passed\":{},\"codec_magic\":\"CRNDIF01\",\"crc32\":\"{crc:#010x}\",\"programs_tested\":{},\"programs_matched\":{},\"compile_fail_verified\":{},\"clean_builds_verified\":{},\"worst_perf_ratio_permille\":{},\"total_network_calls\":{},\"total_linux_guest_launches\":{},\"cancel_cycles_completed\":{},\"max_revocation_ms\":{},\"leaked_pages\":{},\"leaked_grants\":{},\"leaked_fds\":{},\"leaked_handles\":{},\"latency_samples\":{},\"latency_p50_us\":{},\"latency_p95_us\":{},\"latency_p99_us\":{},\"latency_max_us\":{},\"throttle_events\":{},\"pause_events\":{},\"corpus_digest\":\"{corpus_hex}\",\"artifact_sha256\":\"{artifact_hex}\"}}",
        report.passed,
        report.programs_tested,
        report.programs_matched,
        report.compile_fail_verified,
        report.clean_builds_verified,
        report.worst_perf_ratio_permille,
        report.total_network_calls,
        report.total_linux_guest_launches,
        report.cancel_cycles_completed,
        report.max_revocation_ms,
        report.leaked_pages,
        report.leaked_grants,
        report.leaked_fds,
        report.leaked_handles,
        report.latency_samples,
        report.latency_p50_us,
        report.latency_p95_us,
        report.latency_p99_us,
        report.latency_max_us,
        report.throttle_events,
        report.pause_events,
    )
}

fn ref_diff_status(runs: u64, last: Option<&DifferentialAcceptanceReport>) -> String {
    let last_json = match last {
        Some(r) => ref_diff_report(r),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{COMPILER_DIFFERENTIAL_ABI_VERSION:#018x}\",\"report_magic\":\"CRNDIF01\",\"gates\":{{\"min_differential_programs\":{MIN_DIFFERENTIAL_PROGRAMS},\"required_clean_builds\":{REQUIRED_CLEAN_BUILDS},\"max_perf_ratio_permille\":1500,\"max_cancel_revocation_ms\":{MAX_CANCEL_REVOCATION_MS},\"min_cancel_stress_cycles\":{MIN_CANCEL_STRESS_CYCLES},\"desktop_p99_budget_us\":{DESKTOP_P99_BUDGET_US},\"max_network_calls\":0,\"max_linux_guest_launches\":0}},\"selftest_runs\":{runs},\"last_report\":{last_json}}}\n"
    )
}

#[test]
fn parity_uefi_vram_hwids_blob_match_bit_exact() {
    // 1. svm_uefi/device_events trace ring & formatting parity
    let mut ring = Vec::new();
    let mut ref_ring = Vec::new();
    for i in 0..80u64 {
        let gsi = if i & 1 == 0 { 11 } else { 10 };
        let vec = (i as u8).wrapping_mul(3);
        push_capped_trace_line(&mut ring, 64, |out| {
            write_nvme_intx_trace_into(out, i, gsi, vec);
        });
        if ref_ring.len() >= 64 {
            ref_ring.remove(0);
        }
        ref_ring.push(format!("e={i} irq_intx gsi={gsi} vec={vec:#x} lvl=1"));
    }
    assert_eq!(ring, ref_ring);

    let mut out = String::new();
    out.clear();
    write_nvme_msi_trace_into(&mut out, 42, 0x45, 7, true);
    assert_eq!(out, format!("e=42 irq_msi vec={:#x} dest=7 log=1", 0x45u8));
    out.clear();
    write_nvme_pci_write_trace_into(&mut out, 99, "cfc_nvme", 0x04, 2, 0x0007);
    assert_eq!(out, "e=99 cfc_nvme reg=0x4 w=2 val=0x7");
    out.clear();
    write_nvme_mmio_write_trace_into(
        &mut out,
        NvmeMmioTraceView {
            exits: 123,
            kind: "sq_db",
            off: 0x1000,
            val: 0x1F,
            csts: 0x1,
            intms: 0x0,
            irq_pending: false,
        },
    );
    assert_eq!(
        out,
        "e=123 sq_db off=0x1000 val=0x1f csts=0x1 intms=0x0 irqp=0"
    );

    // 2. vram_arbiter error parity
    for e in [VramAllocError::InvalidRequest, VramAllocError::OutOfSpace] {
        write_vram_persistent_alloc_err_into(&mut out, 65536, e);
        assert_eq!(
            out,
            format!("persistent UI pool alloc (65536 B) failed: {e:?}")
        );
        write_vram_bundle_alloc_err_into(&mut out, e);
        assert_eq!(out, format!("persistent UI bundle alloc failed: {e:?}"));
    }
    write_vram_llm_cap_err_into(&mut out, 8192, 64);
    assert_eq!(
        out,
        "UI VRAM request 8192 KiB exceeds persistent UI pool and opt-in pool (64 MiB) while LLM is loaded"
    );

    // 3. hwids parity
    let paths = [
        "/cranos/refs/pci.ids",
        "/usr/share/hwdata/pci.ids",
        "/usr/share/misc/pci.ids",
    ];
    write_hwids_fallback_path_into(&mut out, "exfat", 2, "/cranos/refs/", "pci.ids");
    assert_eq!(out, "/exfat2/cranos/refs/pci.ids");
    write_hwids_not_found_into(&mut out, "pci.ids", &paths);
    assert_eq!(
        out,
        format!("pci.ids not found on mounted ext4 volumes (checked {paths:?})")
    );

    out.clear();
    write_hwids_vendor_prefix_into(&mut out, 0x10de, Some(0x1f02));
    out.push_str("NVIDIA TU106");
    write_hwids_source_suffix_into(&mut out, "/cranos/refs/pci.ids");
    assert_eq!(
        out,
        "10de:1f02 = NVIDIA TU106 (source: /cranos/refs/pci.ids)"
    );

    out.clear();
    write_hwids_vendor_prefix_into(&mut out, 0x000a, None);
    assert_eq!(out, "000a = ");

    write_hwids_loaded_summary_into(&mut out, "usb.ids", "/cranos/refs/usb.ids", 1048576);
    assert_eq!(
        out,
        "usb.ids loaded from /cranos/refs/usb.ids (1048576 bytes)"
    );

    write_no_pci_function_err_into(&mut out, 0x0a, 0x00, 3);
    assert_eq!(out, "no PCI function at 0a:00.3");

    out.clear();
    write_pci_bdf_header_into(
        &mut out,
        PciFunctionHeaderView {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            vendor: 0x10de,
            device: 0x1f02,
            rev: 0xa1,
        },
    );
    out.push_str("GeForce RTX 2070");
    write_pci_bdf_body_into(
        &mut out,
        PciFunctionBodyView {
            class: 0x03,
            subclass: 0x00,
            prog_if: 0x00,
            hdr: 0,
            cmd: 0x0007,
            sts: 0x0010,
            irq_line: 11,
            irq_pin: 1,
            subsys: Some((0x1462, 0x3731)),
        },
    );
    write_pci_bar_mem32_line_into(&mut out, 0, 0xf600_0000);
    write_pci_bar_mem64_line_into(&mut out, 1, true, 0xe000_0000);
    write_pci_bar_io_line_into(&mut out, 5, 0xe000);
    write_pci_cap_item_into(&mut out, true, 0x01, "PM", 0x60);
    write_pci_cap_item_into(&mut out, false, 0x05, "MSI", 0x68);
    out.push('\n');

    let mut expected_pci = String::new();
    let _ = write!(
        expected_pci,
        "{:02x}:{:02x}.{} {:04x}:{:04x} (rev {:02x}) GeForce RTX 2070",
        1, 0, 0, 0x10de, 0x1f02, 0xa1
    );
    let _ = writeln!(
        expected_pci,
        "\n  class={:02x}.{:02x}.{:02x} hdr={} cmd={:#06x} sts={:#06x} irq_line={} irq_pin={}",
        3, 0, 0, 0, 7u16, 0x10u16, 11, 1
    );
    let _ = writeln!(expected_pci, "  subsys={:04x}:{:04x}", 0x1462, 0x3731);
    let _ = writeln!(expected_pci, "  BAR0: mem32 {:#x}", 0xf600_0000u32);
    let _ = writeln!(expected_pci, "  BAR1: mem64 prefetch {:#x}", 0xe000_0000u64);
    let _ = writeln!(expected_pci, "  BAR5: io {:#x}", 0xe000u32);
    let _ = writeln!(
        expected_pci,
        "  caps: {:#04x} PM @{:#04x}, {:#04x} MSI @{:#04x}",
        1u8, 0x60u8, 5u8, 0x68u8
    );
    assert_eq!(out, expected_pci);

    let utf8_vec = b"hello pci.ids".to_vec();
    let utf8_ptr = utf8_vec.as_ptr() as usize;
    let decoded_ok = decode_ids_text_utf8_lossy(utf8_vec);
    assert_eq!(decoded_ok.as_ptr() as usize, utf8_ptr);
    assert_eq!(decoded_ok, "hello pci.ids");
    let invalid_raw = b"bad \xff ids".to_vec();
    assert_eq!(
        decode_ids_text_utf8_lossy(invalid_raw.clone()),
        String::from_utf8_lossy(&invalid_raw).into_owned()
    );

    // 4. cranpose_platform blob path parity
    let mut old_dir = String::new();
    assert!(write_blob_namespace_dir_into(
        "/esp/blobs",
        "chat_cache",
        &mut old_dir
    ));
    assert_eq!(
        build_blob_namespace_dir("/esp/blobs", "chat_cache").unwrap(),
        old_dir
    );
    let mut old_path = String::new();
    assert!(write_blob_path_into(
        "/esp/blobs",
        "chat_cache",
        "msg_01.bin",
        &mut old_path
    ));
    assert_eq!(
        build_blob_path("/esp/blobs", "chat_cache", "msg_01.bin").unwrap(),
        old_path
    );
    assert_eq!(build_blob_path("/esp/blobs", "../bad", "ok"), Err(true));
    assert_eq!(
        build_blob_path("/esp/blobs", "good_ns", "bad/key"),
        Err(false)
    );

    let sample_entries = vec![
        (String::from("z_item"), false, 10),
        (String::from("subdir"), true, 0),
        (String::from(".."), false, 1),
        (String::from("a_item"), false, 20),
    ];
    let sorted = filter_sort_valid_blob_keys(sample_entries);
    assert_eq!(sorted, vec![String::from("a_item"), String::from("z_item")]);
    assert!(is_valid_blob_segment("a_item"));
}

#[test]
fn parity_sdk_router_acceptance_differential_policy_match_bit_exact() {
    let mut out = String::new();

    // gpu_driver_sdk invariant error
    let gpu_sum = GpuSdkProbeSummary {
        adversarial_probes: 120,
        unauthorized_blocked: 120,
        unauthorized_succeeded: 2,
        fault_recovery_cycles: 12,
        post_recovery_commands_completed: 24,
        flr_resets: 12,
        iommu_tlb_flushes: 12,
        leaked_vram_bytes: 4096,
        leaked_dma_bytes: 8192,
        leaked_handles: 3,
    };
    write_gpu_probe_invariant_err_into(&mut out, gpu_sum);
    assert_eq!(
        out,
        "gpu driver sdk probe failed invariants: escapes=2 leaked_vram=4096 leaked_dma=8192 leaked_handles=3"
    );

    // net_driver_sdk
    let net_sum = run_kernel_selftest().unwrap();
    let nics = [
        PciNetControllerView {
            bus: 0x03,
            dev: 0x00,
            func: 0,
            vendor_id: 0x10ec,
            device_id: 0x8168,
            subclass: 0x00,
            class_name: "Ethernet \"Realtek\"",
        },
        PciNetControllerView {
            bus: 0x04,
            dev: 0x00,
            func: 1,
            vendor_id: 0x8086,
            device_id: 0x2723,
            subclass: 0x80,
            class_name: "Wi-Fi\\AX200",
        },
    ];
    let net_view_none = NetDriverSdkStatusView {
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_driver_domain_active: false,
        selftest_runs: 0,
        last_summary: None,
    };
    write_net_driver_sdk_status_json_into(&mut out, &net_view_none, nics.iter().copied());
    assert_eq!(out, ref_net_status(&net_view_none, &nics));
    let net_view_some = NetDriverSdkStatusView {
        selftest_runs: 3,
        last_summary: Some(net_sum),
        ..net_view_none
    };
    write_net_driver_sdk_status_json_into(&mut out, &net_view_some, nics.iter().copied());
    assert_eq!(out, ref_net_status(&net_view_some, &nics));
    write_net_driver_sdk_selftest_json_into(&mut out, 3, net_sum);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"sdk_version\":{},\"selftest_runs\":3,\"tx_packets\":{},\"rx_packets\":{},\"blocked_invalid_requests\":{},\"fault_recovery_cycles\":{},\"leaked_dma_bytes\":{},\"active_grants_after\":{},\"active_leases_after\":{}}}\n",
            NET_DRIVER_SDK_VERSION,
            net_sum.tx_packets,
            net_sum.rx_packets,
            net_sum.blocked_invalid_requests,
            net_sum.fault_recovery_cycles,
            net_sum.leaked_dma_bytes,
            net_sum.active_grants_after,
            net_sum.active_leases_after,
        )
    );

    // storage_driver_sdk
    let stor_rep: StorageSelftestReport = run_storage_selftest();
    let stor_none = StorageDriverSdkStatusView {
        iommu_hw_present: true,
        iommu_pci_isolatable: false,
        iommu_quarantined: false,
        active_driver_domain_bdf: None,
        selftest_runs: 0,
        last_selftest: None,
    };
    write_storage_driver_sdk_status_json_into(&mut out, &stor_none);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{STORAGE_DRIVER_ABI_VERSION:#018x}\",\"iommu_mandatory\":true,\"boot_critical_denied\":true,\"iommu_hw_present\":true,\"iommu_pci_isolatable\":false,\"iommu_quarantined\":false,\"active_driver_domain_bdf\":null,\"limits\":{{\"sector_bytes\":{STORAGE_SECTOR_BYTES},\"page_bytes\":{STORAGE_PAGE_BYTES},\"max_queue_depth\":{MAX_STORAGE_QUEUE_DEPTH},\"max_io_sectors\":{MAX_STORAGE_IO_SECTORS},\"max_dma_bytes\":{MAX_STORAGE_DMA_BYTES},\"max_grants_per_driver\":{MAX_STORAGE_GRANTS_PER_DRIVER},\"max_dma_leases_per_driver\":{MAX_STORAGE_DMA_LEASES_PER_DRIVER}}},\"selftest_runs\":0,\"last_selftest\":null}}\n"
        )
    );
    let stor_some = StorageDriverSdkStatusView {
        active_driver_domain_bdf: Some((0x05, 0x00, 0)),
        selftest_runs: 2,
        last_selftest: Some(stor_rep),
        ..stor_none
    };
    write_storage_driver_sdk_status_json_into(&mut out, &stor_some);
    let stor_rep_ref = format!(
        "{{\"passed\":{},\"iommu_denials_verified\":{},\"boot_device_denials_verified\":{},\"adversarial_requests_tested\":{},\"adversarial_requests_denied\":{},\"unauthorized_accesses\":{},\"power_loss_cycles_completed\":{},\"committed_flushes_verified\":{},\"leaked_grants\":{},\"leaked_dma_leases\":{},\"leaked_dma_bytes\":{},\"leaked_queue_slots\":{},\"final_barrier_seq\":{},\"final_committed_crc32\":{}}}",
        stor_rep.passed,
        stor_rep.iommu_denials_verified,
        stor_rep.boot_device_denials_verified,
        stor_rep.adversarial_requests_tested,
        stor_rep.adversarial_requests_denied,
        stor_rep.unauthorized_accesses,
        stor_rep.power_loss_cycles_completed,
        stor_rep.committed_flushes_verified,
        stor_rep.leaked_grants,
        stor_rep.leaked_dma_leases,
        stor_rep.leaked_dma_bytes,
        stor_rep.leaked_queue_slots,
        stor_rep.final_barrier_seq,
        stor_rep.final_committed_crc32,
    );
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{STORAGE_DRIVER_ABI_VERSION:#018x}\",\"iommu_mandatory\":true,\"boot_critical_denied\":true,\"iommu_hw_present\":true,\"iommu_pci_isolatable\":false,\"iommu_quarantined\":false,\"active_driver_domain_bdf\":\"05:00.0\",\"limits\":{{\"sector_bytes\":{STORAGE_SECTOR_BYTES},\"page_bytes\":{STORAGE_PAGE_BYTES},\"max_queue_depth\":{MAX_STORAGE_QUEUE_DEPTH},\"max_io_sectors\":{MAX_STORAGE_IO_SECTORS},\"max_dma_bytes\":{MAX_STORAGE_DMA_BYTES},\"max_grants_per_driver\":{MAX_STORAGE_GRANTS_PER_DRIVER},\"max_dma_leases_per_driver\":{MAX_STORAGE_DMA_LEASES_PER_DRIVER}}},\"selftest_runs\":2,\"last_selftest\":{stor_rep_ref}}}\n"
        )
    );
    write_storage_driver_sdk_selftest_json_into(&mut out, 2, true, true, &stor_rep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":2,\"iommu_hw_present\":true,\"iommu_pci_isolatable\":true,\"report\":{stor_rep_ref}}}\n",
            stor_rep.passed
        )
    );

    // capture_pipeline
    let cap_sum: CaptureSelftestSummary = run_capture_selftest().unwrap();
    write_capture_pipeline_status_json_into(
        &mut out,
        &CapturePipelineStatusView {
            gop_width: 2560,
            gop_height: 1440,
            selftest_runs: 1,
            last_summary: Some(cap_sum),
        },
    );
    let cap_selftest_ref = format!(
        "{{\"runs\":1,\"vr_eye_captures\":{},\"desktop_captures\":{},\"redaction_masks_verified\":{},\"low_disk_auto_finalizations\":{},\"concurrent_recording_screenshots\":{},\"ledger_roundtrips\":{},\"direct_host_write_only\":{},\"vr_fallback_blocked\":{}}}",
        cap_sum.vr_eye_captures,
        cap_sum.desktop_captures,
        cap_sum.redaction_masks_verified,
        cap_sum.low_disk_auto_finalizations,
        cap_sum.concurrent_recording_screenshots,
        cap_sum.ledger_roundtrips,
        cap_sum.direct_host_write_only,
        cap_sum.vr_fallback_blocked,
    );
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"save_mode\":\"{}\",\"requires_external_permission\":{},\"vr_desktop_fallback_blocked\":true,\"ledger_format\":\"CRNCAP01\",\"gop_dims\":[2560,1440],\"bounds\":{{\"max_width\":{MAX_CAPTURE_WIDTH},\"max_height\":{MAX_CAPTURE_HEIGHT},\"max_artifact_bytes\":{MAX_ARTIFACT_BYTES},\"max_ledger_entries\":{MAX_LEDGER_ENTRIES},\"min_free_reserve_bytes\":{DEFAULT_MIN_FREE_RESERVE_BYTES},\"mp4_trailer_reserve_bytes\":{MP4_TRAILER_RESERVE_BYTES}}},\"selftest\":{cap_selftest_ref}}}\n",
            CaptureSaveMode::DirectHostWrite.as_str(),
            CaptureSaveMode::DirectHostWrite.requires_external_permission(),
        )
    );
    write_capture_pipeline_selftest_json_into(&mut out, 1, cap_sum);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"selftest_runs\":1,\"vr_eye_captures\":{},\"desktop_captures\":{},\"redaction_masks_verified\":{},\"low_disk_auto_finalizations\":{},\"concurrent_recording_screenshots\":{},\"ledger_roundtrips\":{},\"direct_host_write_only\":{},\"vr_fallback_blocked\":{}}}\n",
            cap_sum.vr_eye_captures,
            cap_sum.desktop_captures,
            cap_sum.redaction_masks_verified,
            cap_sum.low_disk_auto_finalizations,
            cap_sum.concurrent_recording_screenshots,
            cap_sum.ledger_roundtrips,
            cap_sum.direct_host_write_only,
            cap_sum.vr_fallback_blocked,
        )
    );

    // url_scheme_router
    let url_sum: UrlSelftestSummary = run_url_selftest().unwrap();
    let defaults = UrlRouterPolicy::default();
    write_url_router_status_json_into(&mut out, &defaults, 4, Some(url_sum));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"ledger_format\":\"CRNURL01\",\"blocked_schemes\":[\"javascript\",\"vbscript\",\"data\",\"blob\",\"about\",\"shell\"],\"container_file_scheme_blocked\":true,\"zero_alloc_hot_path\":true,\"defaults\":{{\"confirm_custom_schemes\":{},\"block_http_on_airgap\":{},\"block_all_while_locked\":{},\"max_launches_per_10s\":{}}},\"limits\":{{\"max_url_bytes\":{MAX_URL_BYTES},\"max_scheme_bytes\":{MAX_SCHEME_BYTES},\"max_host_suffix_bytes\":{MAX_HOST_SUFFIX_BYTES},\"max_group_name_bytes\":{MAX_GROUP_NAME_BYTES},\"max_route_rules\":{MAX_ROUTE_RULES},\"rate_window_ms\":{RATE_WINDOW_MS},\"max_launches_per_window\":{MAX_LAUNCHES_PER_WINDOW_LIMIT}}},\"selftest\":{{\"runs\":4,\"routed_count\":{},\"blocked_dangerous_and_spoofs\":{},\"blocked_gates_and_rate\":{},\"ledger_checks\":{}}}}}\n",
            defaults.confirm_custom_schemes,
            defaults.block_http_on_airgap,
            defaults.block_all_while_locked,
            defaults.max_launches_per_10s,
            url_sum.routed_count,
            url_sum.blocked_dangerous_and_spoofs,
            url_sum.blocked_gates_and_rate,
            url_sum.ledger_checks,
        )
    );
    write_url_router_selftest_json_into(&mut out, 4, url_sum);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"selftest_runs\":4,\"routed_count\":{},\"blocked_dangerous_and_spoofs\":{},\"blocked_gates_and_rate\":{},\"ledger_checks\":{}}}\n",
            url_sum.routed_count,
            url_sum.blocked_dangerous_and_spoofs,
            url_sum.blocked_gates_and_rate,
            url_sum.ledger_checks,
        )
    );

    // dev_acceptance
    let acc_rep = run_acceptance_suite();
    write_status_json_into(None, 0, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"acceptance_task_count\":10,\"offline_only\":true,\"runs\":0,\"last\":null}\n"
    );
    acc_rep.write_report_with_runs_json_into(5, &mut out);
    let legacy_acc = {
        let raw = acc_rep.to_json();
        let body = raw.trim_end();
        format!("{},\"runs\":5}}\n", body.strip_suffix('}').unwrap())
    };
    assert_eq!(out, legacy_acc);

    // compiler_differential
    let diff_rep = run_diff_selftest();
    write_compiler_differential_status_json_into(&mut out, 0, None);
    assert_eq!(out, ref_diff_status(0, None));
    write_compiler_differential_status_json_into(&mut out, 2, Some(&diff_rep));
    assert_eq!(out, ref_diff_status(2, Some(&diff_rep)));
    write_compiler_differential_selftest_json_into(&mut out, 2, &diff_rep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":2,\"report\":{}}}\n",
            diff_rep.passed,
            ref_diff_report(&diff_rep)
        )
    );

    // unsaved_files
    write_unsaved_loss_title_into(&mut out, "Code Studio");
    assert_eq!(out, "Code Studio could not save");
    write_unsaved_loss_body_into(&mut out, "main.rs", false);
    assert_eq!(
        out,
        "CranOS had to open the disk again. The last changes of main.rs can be lost."
    );
    write_unsaved_loss_body_into(&mut out, "main.rs", true);
    assert_eq!(
        out,
        "CranOS had to open the disk again. The last changes of main.rs and other files can be lost."
    );

    // work_state (exact match including NO trailing newline!)
    write_work_state_status_json_into(
        &mut out,
        &WorkStateStatusView {
            editor_state: "unsaved",
            editor_rev: 12,
            durable_rev: Some(9),
            volatile_rev: None,
            volatile_ram: true,
            captures_state: "saved",
            native_state: "unsaved",
        },
    );
    assert_eq!(
        out,
        "{\"editor\":{\"state\":\"unsaved\",\"revision\":12,\"durable_revision\":9,\"volatile_revision\":null,\"volatile_ram\":true},\"captures\":\"saved\",\"native\":\"unsaved\"}"
    );

    // 6 policy modules parity against reference format!
    let nr: NetRouteSelftestReport = run_net_route_selftest();
    let nr_rep = format!(
        "{{\"passed\":{},\"usb_before_ethernet_verified\":{},\"failover_failback_verified\":{},\"multi_peer_routing_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_hijacks\":{},\"hotplug_churn_cycles\":{},\"persistence_roundtrip_verified\":{},\"secret_redaction_verified\":{}}}",
        nr.passed,
        nr.usb_before_ethernet_verified,
        nr.failover_failback_verified,
        nr.multi_peer_routing_verified,
        nr.adversarial_probes_tested,
        nr.adversarial_probes_denied,
        nr.unauthorized_hijacks,
        nr.hotplug_churn_cycles,
        nr.persistence_roundtrip_verified,
        nr.secret_redaction_verified,
    );
    write_net_route_policy_status_json_into(&mut out, true, false, 7, Some(&nr));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{NET_ROUTE_POLICY_ABI_VERSION:#018x}\",\"profile_store_magic\":\"CRNNET01\",\"mac_binding_strict\":true,\"usb_peripheral_never_default\":true,\"primary_lan_collision_guard\":true,\"passphrases_redacted\":true,\"net_ready\":true,\"airgap_mode\":false,\"metrics\":{{\"loopback\":{METRIC_LOOPBACK},\"physical_ethernet\":{METRIC_PHYSICAL_ETHERNET},\"wifi_station\":{METRIC_WIFI_STATION},\"usb_explicit_uplink\":{METRIC_USB_EXPLICIT_UPLINK},\"usb_peripheral_direct\":{METRIC_USB_PERIPHERAL_DIRECT}}},\"selftest_runs\":7,\"last_selftest\":{nr_rep}}}\n"
        )
    );
    write_net_route_policy_selftest_json_into(&mut out, 7, true, false, &nr);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":7,\"net_ready\":true,\"airgap_mode\":false,\"report\":{nr_rep}}}\n",
            nr.passed
        )
    );

    let vrep: VaultSelftestReport = run_vault_selftest();
    let vcrc = VaultPolicyConfig::default().crc32().unwrap_or(0);
    let v_ref = format!(
        "{{\"passed\":{},\"auto_seal_verified\":{},\"lockout_backoff_verified\":{},\"sign_only_enforced\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_disclosures\":{},\"redaction_verified\":{},\"codec_roundtrip_verified\":{},\"audit_chain_verified\":{}}}",
        vrep.passed,
        vrep.auto_seal_verified,
        vrep.lockout_backoff_verified,
        vrep.sign_only_enforced,
        vrep.adversarial_probes_tested,
        vrep.adversarial_probes_denied,
        vrep.unauthorized_disclosures,
        vrep.redaction_verified,
        vrep.codec_roundtrip_verified,
        vrep.audit_chain_verified,
    );
    write_secret_vault_status_json_into(&mut out, false, vcrc, 3, Some(&vrep));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{SECRET_VAULT_POLICY_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNVLT01\",\"default_policy_crc32\":\"{vcrc:#010x}\",\"secrets_redacted\":true,\"auto_seal_on_lock_screen\":true,\"auto_seal_on_suspend\":true,\"screen_locked\":false,\"defaults\":{{\"idle_seal_timeout_ms\":{DEFAULT_IDLE_SEAL_TIMEOUT_MS},\"clipboard_ttl_ms\":{DEFAULT_CLIPBOARD_TTL_MS},\"lease_ttl_ms\":{DEFAULT_LEASE_TTL_MS},\"max_consecutive_failures\":{DEFAULT_MAX_CONSECUTIVE_FAILURES}}},\"selftest_runs\":3,\"last_selftest\":{v_ref}}}\n"
        )
    );
    write_secret_vault_selftest_json_into(&mut out, 3, true, &vrep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":3,\"screen_locked\":true,\"secrets_redacted\":true,\"report\":{v_ref}}}\n",
            vrep.passed
        )
    );

    let rrep: RemoteAccessSelftestReport = run_remote_selftest();
    let rcrc = PolicySnapshot::default().crc32().unwrap_or(0);
    let r_ref = format!(
        "{{\"passed\":{},\"modes_and_subnets_verified\":{},\"token_rotation_verified\":{},\"peer_backoff_verified\":{},\"lock_screen_curtain_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_allows\":{},\"codec_and_audit_verified\":{}}}",
        rrep.passed,
        rrep.modes_and_subnets_verified,
        rrep.token_rotation_verified,
        rrep.peer_backoff_verified,
        rrep.lock_screen_curtain_verified,
        rrep.adversarial_probes_tested,
        rrep.adversarial_probes_denied,
        rrep.unauthorized_allows,
        rrep.codec_and_audit_verified,
    );
    write_remote_access_status_json_into(
        &mut out,
        &RemoteAccessStatusView {
            screen_locked: true,
            airgap_mode: false,
            default_crc32: rcrc,
            selftest_runs: 6,
            last_selftest: Some(rrep),
        },
    );
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{REMOTE_ACCESS_POLICY_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNRMT01\",\"default_policy_crc32\":\"{rcrc:#010x}\",\"tokens_redacted\":true,\"constant_time_sha256\":true,\"lock_screen_curtain\":true,\"screen_locked\":true,\"airgap_mode\":false,\"defaults\":{{\"mode\":\"token_required_lan\",\"vnc_enabled\":false,\"session_idle_timeout_ms\":{DEFAULT_SESSION_IDLE_TIMEOUT_MS},\"max_failed_attempts\":{DEFAULT_MAX_FAILED_ATTEMPTS},\"base_backoff_ms\":{DEFAULT_BASE_BACKOFF_MS},\"max_backoff_ms\":{DEFAULT_MAX_BACKOFF_MS},\"max_allowlist_cidrs\":{MAX_ALLOWLIST_CIDRS}}},\"selftest_runs\":6,\"last_selftest\":{r_ref}}}\n"
        )
    );
    write_remote_access_selftest_json_into(&mut out, 6, false, &rrep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":6,\"screen_locked\":false,\"tokens_redacted\":true,\"report\":{r_ref}}}\n",
            rrep.passed
        )
    );

    let pmrep: ProcMacroSandboxSelftestReport = run_proc_macro_selftest();
    let pmcrc = ProcMacroSandboxConfig::default().crc32().unwrap_or(0);
    let pm_ref = format!(
        "{{\"passed\":{},\"fs_and_ring_jail_verified\":{},\"env_scrub_determinism_verified\":{},\"bomb_and_quota_reclaim_verified\":{},\"expansion_cache_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_escapes\":{},\"leaked_invocation_slots\":{},\"codec_roundtrip_verified\":{}}}",
        pmrep.passed,
        pmrep.fs_and_ring_jail_verified,
        pmrep.env_scrub_determinism_verified,
        pmrep.bomb_and_quota_reclaim_verified,
        pmrep.expansion_cache_verified,
        pmrep.adversarial_probes_tested,
        pmrep.adversarial_probes_denied,
        pmrep.unauthorized_escapes,
        pmrep.leaked_invocation_slots,
        pmrep.codec_roundtrip_verified,
    );
    write_proc_macro_status_json_into(&mut out, pmcrc, 9, Some(&pmrep));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{PROC_MACRO_SANDBOX_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNPMX01\",\"default_policy_crc32\":\"{pmcrc:#010x}\",\"ring3_only\":true,\"network_forbidden\":true,\"zero_alloc_hot_path\":true,\"expansion_cache_capacity\":{MAX_EXPANSION_CACHE_ENTRIES},\"defaults\":{{\"max_wall_ms\":{DEFAULT_MAX_WALL_MS},\"max_memory_mib\":{DEFAULT_MAX_MEMORY_MIB},\"max_output_kib\":{DEFAULT_MAX_OUTPUT_KIB},\"max_cargo_directives\":{DEFAULT_MAX_CARGO_DIRECTIVES},\"allow_build_script_subproc\":true,\"strict_env_scrubbing\":true,\"source_date_epoch\":{DEFAULT_SOURCE_DATE_EPOCH}}},\"selftest_runs\":9,\"last_selftest\":{pm_ref}}}\n"
        )
    );
    write_proc_macro_selftest_json_into(&mut out, 9, &pmrep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":9,\"ring3_only\":true,\"network_forbidden\":true,\"report\":{pm_ref}}}\n",
            pmrep.passed
        )
    );

    let pkrep: PackageUpdateSelftestReport = run_pkg_selftest();
    let pk_ref = format!(
        "{{\"passed\":{},\"atomic_tx_verified\":{},\"offline_cache_verified\":{},\"layer_ref_guard_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_mutations\":{},\"churn_cycles_completed\":{},\"leaked_staging_slots\":{},\"ledger_roundtrip_verified\":{}}}",
        pkrep.passed,
        pkrep.atomic_tx_verified,
        pkrep.offline_cache_verified,
        pkrep.layer_ref_guard_verified,
        pkrep.adversarial_probes_tested,
        pkrep.adversarial_probes_denied,
        pkrep.unauthorized_mutations,
        pkrep.churn_cycles_completed,
        pkrep.leaked_staging_slots,
        pkrep.ledger_roundtrip_verified,
    );
    write_package_update_status_json_into(&mut out, true, 5, Some(&pkrep));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{PACKAGE_UPDATE_POLICY_ABI_VERSION:#018x}\",\"ledger_magic\":\"CRNPKG01\",\"atomic_staging\":true,\"anti_downgrade_default\":true,\"layer_ref_guard\":true,\"airgap_mode\":true,\"limits\":{{\"max_installed_packages\":{MAX_INSTALLED_PACKAGES},\"max_concurrent_txs\":{MAX_CONCURRENT_TXS},\"max_offline_cache_entries\":{MAX_OFFLINE_CACHE_ENTRIES},\"default_cache_quota_bytes\":{DEFAULT_CACHE_QUOTA_BYTES},\"max_layers\":{MAX_LAYERS}}},\"selftest_runs\":5,\"last_selftest\":{pk_ref}}}\n"
        )
    );
    write_package_update_selftest_json_into(&mut out, 5, true, &pkrep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":5,\"airgap_mode\":true,\"report\":{pk_ref}}}\n",
            pkrep.passed
        )
    );

    let wdrep: AppWatchdogSelftestReport = run_watchdog_selftest();
    let wdcrc = WatchdogPolicyConfig::default().crc32().unwrap_or(0);
    let wd_ref = format!(
        "{{\"passed\":{},\"energy_scoring_verified\":{},\"app_nap_and_refocus_verified\":{},\"leak_slope_detector_verified\":{},\"safety_invariants_verified\":{},\"adversarial_probes_tested\":{},\"forbidden_containment_actions\":{},\"codec_roundtrip_verified\":{}}}",
        wdrep.passed,
        wdrep.energy_scoring_verified,
        wdrep.app_nap_and_refocus_verified,
        wdrep.leak_slope_detector_verified,
        wdrep.safety_invariants_verified,
        wdrep.adversarial_probes_tested,
        wdrep.forbidden_containment_actions,
        wdrep.codec_roundtrip_verified,
    );
    write_app_watchdog_status_json_into(&mut out, wdcrc, 4, Some(&wdrep));
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"abi_version\":\"{APP_WATCHDOG_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNWAT01\",\"default_policy_crc32\":\"{wdcrc:#010x}\",\"zero_alloc_hot_path\":true,\"max_watched_apps\":{MAX_WATCHED_APPS},\"rss_history_window\":{RSS_HISTORY_WINDOW},\"defaults\":{{\"app_nap_enabled\":true,\"battery_strict_mode\":true,\"bg_cpu_threshold_permille\":{DEFAULT_BG_CPU_THRESHOLD_PERMILLE},\"runaway_dwell_samples\":{DEFAULT_RUNAWAY_DWELL_SAMPLES},\"hang_threshold_ms\":{DEFAULT_HANG_THRESHOLD_MS},\"leak_slope_kib_per_sample\":{DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE},\"bg_throttle_cap_permille\":{DEFAULT_BG_THROTTLE_CAP_PERMILLE},\"disk_thrash_iops\":{DEFAULT_DISK_THRASH_IOPS},\"energy_drain_threshold\":{DEFAULT_ENERGY_DRAIN_THRESHOLD},\"ephemeral_hard_rss_kib\":{DEFAULT_EPHEMERAL_HARD_RSS_KIB}}},\"selftest_runs\":4,\"last_selftest\":{wd_ref}}}\n"
        )
    );
    write_app_watchdog_selftest_json_into(&mut out, 4, &wdrep);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":{},\"selftest_runs\":4,\"report\":{wd_ref}}}\n",
            wdrep.passed
        )
    );
}

#[test]
fn adversarial_probes_never_panic_and_stay_fail_closed() {
    let mut out = String::with_capacity(2048);
    let mut trace_log: Vec<String> = Vec::with_capacity(64);
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let long_seg = "a".repeat(256);
    for i in 0..800u32 {
        let r = next_u64();

        // 1. Adversarial blob path traversal / NUL / oversized segment rejection
        let bad_seg = match i % 8 {
            0 => "",
            1 => ".",
            2 => "..",
            3 => "foo/bar",
            4 => "foo\\bar",
            5 => "null\0byte",
            6 => long_seg.as_str(),
            _ => "clean_seg_01",
        };
        let ns_res = build_blob_namespace_dir("/esp/blobs/", bad_seg);
        let path_res = build_blob_path("/esp/blobs/", bad_seg, "ok_key");
        if bad_seg == "clean_seg_01" {
            assert_eq!(ns_res.unwrap(), "/esp/blobs/clean_seg_01");
            assert_eq!(path_res.unwrap(), "/esp/blobs/clean_seg_01/ok_key");
        } else {
            assert!(ns_res.is_none());
            assert_eq!(path_res, Err(true));
            assert_eq!(
                build_blob_path("/esp/blobs", "clean_ns", bad_seg),
                Err(false)
            );
        }

        // 2. Arbitrary bytes UTF-8 lossy decoder never panics
        let bytes: Vec<u8> = (0..(r % 48) as usize)
            .map(|k| ((next_u64() >> ((k % 8) * 8)) & 0xFF) as u8)
            .collect();
        let dec = decode_ids_text_utf8_lossy(bytes);
        assert!(core::str::from_utf8(dec.as_bytes()).is_ok());

        // 3. Capped trace ring at edge capacities
        push_capped_trace_line(&mut trace_log, 0, |s| s.push_str("ignored"));
        push_capped_trace_line(&mut trace_log, 64, |s| {
            write_nvme_mmio_write_trace_into(
                s,
                NvmeMmioTraceView {
                    exits: r,
                    kind: "sq_db",
                    off: r & 0x1FFF,
                    val: (r >> 16) as u32,
                    csts: u32::MAX,
                    intms: 0,
                    irq_pending: (r & 1) != 0,
                },
            );
        });
        assert!(trace_log.len() <= 64);

        // 4. Extreme PCI header/BAR/cap/network escaping values
        out.clear();
        write_pci_bdf_header_into(
            &mut out,
            PciFunctionHeaderView {
                bus: (r & 0xFF) as u8,
                dev: ((r >> 8) & 0x1F) as u8,
                func: ((r >> 16) & 0xFF) as u8,
                vendor: (r >> 24) as u16,
                device: (r >> 40) as u16,
                rev: (r >> 56) as u8,
            },
        );
        write_pci_bdf_body_into(
            &mut out,
            PciFunctionBodyView {
                class: u8::MAX,
                subclass: u8::MAX,
                prog_if: 0,
                hdr: 1,
                cmd: (r >> 8) as u16,
                sts: (r >> 24) as u16,
                irq_line: u8::MAX,
                irq_pin: 4,
                subsys: None,
            },
        );
        write_pci_bar_mem64_line_into(&mut out, 0, (r & 1) != 0, u64::MAX);
        write_work_state_status_json_into(
            &mut out,
            &WorkStateStatusView {
                editor_state: "unsaved",
                editor_rev: u64::MAX,
                durable_rev: (r & 1 == 0).then_some(r),
                volatile_rev: (r & 2 == 0).then_some(u64::MAX),
                volatile_ram: (r & 4) != 0,
                captures_state: "saved",
                native_state: "unsaved",
            },
        );
        assert!(out.starts_with('{') && out.ends_with('}'));

        let evil_class = ["\x00\x07\x1b\"\\", "PCI\nLine", "Bridge/NIC"];
        let c = evil_class[(i as usize) % evil_class.len()];
        let nic = [PciNetControllerView {
            bus: 0xff,
            dev: 0x1f,
            func: 7,
            vendor_id: u16::MAX,
            device_id: u16::MAX,
            subclass: u8::MAX,
            class_name: c,
        }];
        write_net_driver_sdk_status_json_into(
            &mut out,
            &NetDriverSdkStatusView {
                iommu_hw_present: false,
                iommu_pci_isolatable: false,
                iommu_driver_domain_active: false,
                selftest_runs: r,
                last_summary: None,
            },
            nic.into_iter(),
        );
        assert!(out.ends_with('\n'));
    }
}

#[test]
fn steady_state_zero_allocation_canary_all_hot_paths() {
    let mut out = String::with_capacity(4096);
    let mut trace_ring: Vec<String> = (0..64).map(|_| String::with_capacity(96)).collect();

    let paths = ["/cranos/refs/pci.ids", "/usr/share/pci.ids"];
    let nics = [PciNetControllerView {
        bus: 0x03,
        dev: 0x00,
        func: 0,
        vendor_id: 0x10ec,
        device_id: 0x8168,
        subclass: 0x00,
        class_name: "Ethernet controller",
    }];
    let net_sum = run_kernel_selftest().unwrap();
    let stor_rep = run_storage_selftest();
    let cap_sum = run_capture_selftest().unwrap();
    let url_sum = run_url_selftest().unwrap();
    let defaults = UrlRouterPolicy::default();
    let diff_rep = run_diff_selftest();
    let nr_rep = run_net_route_selftest();
    let vault_rep = run_vault_selftest();
    let remote_rep = run_remote_selftest();
    let pm_rep = run_proc_macro_selftest();
    let pkg_rep = run_pkg_selftest();
    let wd_rep = run_watchdog_selftest();
    let acc_rep = run_acceptance_suite();

    // Valid UTF-8 Vec<u8> move into String must allocate 0 extra bytes/calls.
    let raw_ids = b"10de  NVIDIA Corporation\n\t1f02  TU106 [GeForce RTX 2070]\n".to_vec();
    let (utf8_allocs, utf8_bytes, decoded) = measure_allocs(|| decode_ids_text_utf8_lossy(raw_ids));
    assert_eq!((utf8_allocs, utf8_bytes), (0, 0));
    assert!(!decoded.is_empty());

    // Presized blob path construction does strictly 1 allocation (zero reallocs).
    let (blob_allocs, _, built_path) = measure_allocs(|| {
        build_blob_path("/esp/blobs", "chat_ns", "conversation_0001_long_key.bin")
    });
    assert_eq!(blob_allocs, 1);
    assert!(built_path.is_ok());

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            push_capped_trace_line(&mut trace_ring, 64, |line| {
                write_nvme_mmio_write_trace_into(
                    line,
                    NvmeMmioTraceView {
                        exits: i,
                        kind: "sq_db",
                        off: 0x1000,
                        val: i as u32,
                        csts: 1,
                        intms: 0,
                        irq_pending: false,
                    },
                );
            });
            acc = rot_hash(acc, trace_ring[63].as_bytes());

            write_vram_persistent_alloc_err_into(&mut out, 4096, VramAllocError::OutOfSpace);
            write_hwids_not_found_into(&mut out, "pci.ids", &paths);
            out.clear();
            write_pci_bdf_header_into(
                &mut out,
                PciFunctionHeaderView {
                    bus: 1,
                    dev: 0,
                    func: 0,
                    vendor: 0x10de,
                    device: 0x1f02,
                    rev: 0xa1,
                },
            );
            write_pci_bdf_body_into(
                &mut out,
                PciFunctionBodyView {
                    class: 3,
                    subclass: 0,
                    prog_if: 0,
                    hdr: 0,
                    cmd: 7,
                    sts: 0x10,
                    irq_line: 11,
                    irq_pin: 1,
                    subsys: Some((0x1462, 0x3731)),
                },
            );
            acc = rot_hash(acc, out.as_bytes());

            write_net_driver_sdk_status_json_into(
                &mut out,
                &NetDriverSdkStatusView {
                    iommu_hw_present: true,
                    iommu_pci_isolatable: true,
                    iommu_driver_domain_active: true,
                    selftest_runs: i,
                    last_summary: Some(net_sum),
                },
                nics.iter().copied(),
            );
            acc = rot_hash(acc, out.as_bytes());

            write_storage_driver_sdk_status_json_into(
                &mut out,
                &StorageDriverSdkStatusView {
                    iommu_hw_present: true,
                    iommu_pci_isolatable: true,
                    iommu_quarantined: false,
                    active_driver_domain_bdf: Some((5, 0, 0)),
                    selftest_runs: i,
                    last_selftest: Some(stor_rep),
                },
            );
            write_capture_pipeline_status_json_into(
                &mut out,
                &CapturePipelineStatusView {
                    gop_width: 1920,
                    gop_height: 1080,
                    selftest_runs: i,
                    last_summary: Some(cap_sum),
                },
            );
            write_url_router_status_json_into(&mut out, &defaults, i, Some(url_sum));
            write_compiler_differential_status_json_into(&mut out, i, Some(&diff_rep));
            write_unsaved_loss_body_into(&mut out, "main.rs", (i & 1) != 0);
            write_work_state_status_json_into(
                &mut out,
                &WorkStateStatusView {
                    editor_state: "saved",
                    editor_rev: i,
                    durable_rev: Some(i),
                    volatile_rev: None,
                    volatile_ram: false,
                    captures_state: "saved",
                    native_state: "saved",
                },
            );
            write_net_route_policy_status_json_into(&mut out, true, false, i, Some(&nr_rep));
            write_secret_vault_status_json_into(&mut out, false, 0x1234_5678, i, Some(&vault_rep));
            write_remote_access_status_json_into(
                &mut out,
                &RemoteAccessStatusView {
                    screen_locked: false,
                    airgap_mode: false,
                    default_crc32: 0xDEAD_BEEF,
                    selftest_runs: i,
                    last_selftest: Some(remote_rep),
                },
            );
            write_proc_macro_status_json_into(&mut out, 0xCAFE_BABE, i, Some(&pm_rep));
            write_package_update_status_json_into(&mut out, false, i, Some(&pkg_rep));
            write_app_watchdog_status_json_into(&mut out, 0x0102_0304, i, Some(&wd_rep));
            write_status_json_into(Some(&acc_rep), i, &mut out);
            acc = rot_hash(acc, out.as_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state kernel policy/SDK/trace formatters must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_benchmarks_report_measured_gains() {
    fn run_abab<F1, F2>(name: &str, iters: usize, mut base: F1, mut opt: F2)
    where
        F1: FnMut() -> (usize, u64),
        F2: FnMut() -> (usize, u64),
    {
        let mut t_a = 0f64;
        let mut t_b = 0f64;
        let mut a_allocs = 0usize;
        let mut b_allocs = 0usize;
        let mut hash_a = 0u64;
        let mut hash_b = 0u64;
        for round in 0..2 {
            let t0 = Instant::now();
            let (ac, ha) = base();
            t_a += t0.elapsed().as_secs_f64();
            if round == 0 {
                a_allocs = ac;
                hash_a = ha;
            }
            let t1 = Instant::now();
            let (bc, hb) = opt();
            t_b += t1.elapsed().as_secs_f64();
            if round == 0 {
                b_allocs = bc;
                hash_b = hb;
            }
            assert_eq!(ha, hb, "checksum mismatch on {name}");
            assert_ne!(ha, 0);
        }
        assert_eq!(hash_a, hash_b);
        let ns_a = (t_a * 1e9) / ((iters * 2) as f64);
        let ns_b = (t_b * 1e9) / ((iters * 2) as f64);
        let speedup = ns_a / ns_b.max(1e-9);
        println!(
            "[ABAB] {name:<32} before={ns_a:8.1}ns ({a_allocs:>6} allocs) -> after={ns_b:7.1}ns ({b_allocs:>5} allocs) | {speedup:5.2}x"
        );
    }

    // 1. UEFI NVMe trace ring (64 entries, steady-state rotate vs remove(0)+format!)
    let iters_trace = 50_000usize;
    let mut ring_a: Vec<String> = (0..64).map(|_| String::with_capacity(64)).collect();
    let mut ring_b: Vec<String> = (0..64).map(|_| String::with_capacity(64)).collect();
    run_abab(
        "uefi_nvme_trace_ring",
        iters_trace,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_trace as u64 {
                    if ring_a.len() >= 64 {
                        ring_a.remove(0);
                    }
                    let line = format!(
                        "e={} sq_db off={:#x} val={:#x} csts={:#x} intms={:#x} irqp={}",
                        black_box(i),
                        0x1000u64,
                        black_box(i as u32),
                        1u32,
                        0u32,
                        u8::from((i & 1) != 0)
                    );
                    ring_a.push(line);
                    acc = rot_hash(acc, ring_a[63].as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_trace as u64 {
                    push_capped_trace_line(&mut ring_b, 64, |out| {
                        write_nvme_mmio_write_trace_into(
                            out,
                            NvmeMmioTraceView {
                                exits: black_box(i),
                                kind: "sq_db",
                                off: 0x1000,
                                val: black_box(i as u32),
                                csts: 1,
                                intms: 0,
                                irq_pending: (i & 1) != 0,
                            },
                        );
                    });
                    acc = rot_hash(acc, ring_b[63].as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 2. hwids PCI function inspect formatter
    let iters_pci = 25_000usize;
    let mut pci_buf = String::with_capacity(512);
    run_abab(
        "hwids_pci_bdf_inspect",
        iters_pci,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_pci {
                    let mut out = String::with_capacity(512);
                    let rev = (i & 0xFF) as u8;
                    let _ = write!(
                        out,
                        "{:02x}:{:02x}.{} {:04x}:{:04x} (rev {rev:02x}) NVIDIA TU106",
                        1, 0, 0, 0x10de, 0x1f02
                    );
                    let _ = writeln!(
                        out,
                        "\n  class={:02x}.{:02x}.{:02x} hdr=0 cmd={:#06x} sts={:#06x} irq_line=11 irq_pin=1",
                        3, 0, 0, 0x0007u16, 0x0010u16
                    );
                    let _ = writeln!(out, "  subsys={:04x}:{:04x}", 0x1462, 0x3731);
                    let _ = writeln!(out, "  BAR0: mem32 {:#x}", 0xf600_0000u32);
                    let _ = writeln!(out, "  BAR1: mem64 prefetch {:#x}", 0xe000_0000u64);
                    let _ = writeln!(out, "  caps: {:#04x} PM @{:#04x}, {:#04x} MSI @{:#04x}", 1u8, 0x60u8, 5u8, 0x68u8);
                    acc = rot_hash(acc, out.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_pci {
                    pci_buf.clear();
                    write_pci_bdf_header_into(
                        &mut pci_buf,
                        PciFunctionHeaderView {
                            bus: 1,
                            dev: 0,
                            func: 0,
                            vendor: 0x10de,
                            device: 0x1f02,
                            rev: (black_box(i) & 0xFF) as u8,
                        },
                    );
                    pci_buf.push_str("NVIDIA TU106");
                    write_pci_bdf_body_into(
                        &mut pci_buf,
                        PciFunctionBodyView {
                            class: 3,
                            subclass: 0,
                            prog_if: 0,
                            hdr: 0,
                            cmd: 0x0007,
                            sts: 0x0010,
                            irq_line: 11,
                            irq_pin: 1,
                            subsys: Some((0x1462, 0x3731)),
                        },
                    );
                    write_pci_bar_mem32_line_into(&mut pci_buf, 0, 0xf600_0000);
                    write_pci_bar_mem64_line_into(&mut pci_buf, 1, true, 0xe000_0000);
                    write_pci_cap_item_into(&mut pci_buf, true, 1, "PM", 0x60);
                    write_pci_cap_item_into(&mut pci_buf, false, 5, "MSI", 0x68);
                    pci_buf.push('\n');
                    acc = rot_hash(acc, pci_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 3. Net driver SDK status_json (NIC list + selftest)
    let iters_net = 25_000usize;
    let net_sum = run_kernel_selftest().unwrap();
    let nics = [
        PciNetControllerView {
            bus: 0x03,
            dev: 0x00,
            func: 0,
            vendor_id: 0x10ec,
            device_id: 0x8168,
            subclass: 0x00,
            class_name: "Ethernet controller",
        },
        PciNetControllerView {
            bus: 0x04,
            dev: 0x00,
            func: 0,
            vendor_id: 0x8086,
            device_id: 0x2723,
            subclass: 0x80,
            class_name: "Network controller",
        },
    ];
    let mut net_buf = String::with_capacity(1024);
    run_abab(
        "net_driver_sdk_status_json",
        iters_net,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_net as u64 {
                    let s = ref_net_status(
                        &NetDriverSdkStatusView {
                            iommu_hw_present: true,
                            iommu_pci_isolatable: true,
                            iommu_driver_domain_active: true,
                            selftest_runs: black_box(i),
                            last_summary: Some(net_sum),
                        },
                        black_box(&nics),
                    );
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_net as u64 {
                    write_net_driver_sdk_status_json_into(
                        &mut net_buf,
                        &NetDriverSdkStatusView {
                            iommu_hw_present: true,
                            iommu_pci_isolatable: true,
                            iommu_driver_domain_active: true,
                            selftest_runs: black_box(i),
                            last_summary: Some(net_sum),
                        },
                        black_box(&nics).iter().copied(),
                    );
                    acc = rot_hash(acc, net_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 4. compiler_differential status_json
    let iters_diff = 25_000usize;
    let diff_rep = run_diff_selftest();
    let mut diff_buf = String::with_capacity(1280);
    run_abab(
        "compiler_diff_status_json",
        iters_diff,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_diff as u64 {
                    let s = ref_diff_status(black_box(i), Some(black_box(&diff_rep)));
                    acc = rot_hash(acc, s.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_diff as u64 {
                    write_compiler_differential_status_json_into(
                        &mut diff_buf,
                        black_box(i),
                        Some(black_box(&diff_rep)),
                    );
                    acc = rot_hash(acc, diff_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 5. Kernel policy/SDK/work_state/unsaved batch status JSON formatting
    let iters_pol = 10_000usize;
    let nr_rep = run_net_route_selftest();
    let vault_rep = run_vault_selftest();
    let wd_rep = run_watchdog_selftest();
    let wdcrc = WatchdogPolicyConfig::default().crc32().unwrap_or(0);
    let vcrc = VaultPolicyConfig::default().crc32().unwrap_or(0);
    let mut pol_buf = String::with_capacity(2048);
    run_abab(
        "policy_endpoints_batch_json",
        iters_pol,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_pol as u64 {
                    let nr_j = format!(
                        "{{\"passed\":{},\"usb_before_ethernet_verified\":{},\"failover_failback_verified\":{},\"multi_peer_routing_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_hijacks\":{},\"hotplug_churn_cycles\":{},\"persistence_roundtrip_verified\":{},\"secret_redaction_verified\":{}}}",
                        nr_rep.passed,
                        nr_rep.usb_before_ethernet_verified,
                        nr_rep.failover_failback_verified,
                        nr_rep.multi_peer_routing_verified,
                        nr_rep.adversarial_probes_tested,
                        nr_rep.adversarial_probes_denied,
                        nr_rep.unauthorized_hijacks,
                        nr_rep.hotplug_churn_cycles,
                        nr_rep.persistence_roundtrip_verified,
                        nr_rep.secret_redaction_verified,
                    );
                    let nr_status = format!(
                        "{{\"ok\":true,\"abi_version\":\"{NET_ROUTE_POLICY_ABI_VERSION:#018x}\",\"profile_store_magic\":\"CRNNET01\",\"mac_binding_strict\":true,\"usb_peripheral_never_default\":true,\"primary_lan_collision_guard\":true,\"passphrases_redacted\":true,\"net_ready\":true,\"airgap_mode\":false,\"metrics\":{{\"loopback\":{METRIC_LOOPBACK},\"physical_ethernet\":{METRIC_PHYSICAL_ETHERNET},\"wifi_station\":{METRIC_WIFI_STATION},\"usb_explicit_uplink\":{METRIC_USB_EXPLICIT_UPLINK},\"usb_peripheral_direct\":{METRIC_USB_PERIPHERAL_DIRECT}}},\"selftest_runs\":{i},\"last_selftest\":{nr_j}}}\n"
                    );
                    let v_j = format!(
                        "{{\"passed\":{},\"auto_seal_verified\":{},\"lockout_backoff_verified\":{},\"sign_only_enforced\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_disclosures\":{},\"redaction_verified\":{},\"codec_roundtrip_verified\":{},\"audit_chain_verified\":{}}}",
                        vault_rep.passed,
                        vault_rep.auto_seal_verified,
                        vault_rep.lockout_backoff_verified,
                        vault_rep.sign_only_enforced,
                        vault_rep.adversarial_probes_tested,
                        vault_rep.adversarial_probes_denied,
                        vault_rep.unauthorized_disclosures,
                        vault_rep.redaction_verified,
                        vault_rep.codec_roundtrip_verified,
                        vault_rep.audit_chain_verified,
                    );
                    let v_status = format!(
                        "{{\"ok\":true,\"abi_version\":\"{SECRET_VAULT_POLICY_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNVLT01\",\"default_policy_crc32\":\"{vcrc:#010x}\",\"secrets_redacted\":true,\"auto_seal_on_lock_screen\":true,\"auto_seal_on_suspend\":true,\"screen_locked\":false,\"defaults\":{{\"idle_seal_timeout_ms\":{DEFAULT_IDLE_SEAL_TIMEOUT_MS},\"clipboard_ttl_ms\":{DEFAULT_CLIPBOARD_TTL_MS},\"lease_ttl_ms\":{DEFAULT_LEASE_TTL_MS},\"max_consecutive_failures\":{DEFAULT_MAX_CONSECUTIVE_FAILURES}}},\"selftest_runs\":{i},\"last_selftest\":{v_j}}}\n"
                    );
                    let wd_j = format!(
                        "{{\"passed\":{},\"energy_scoring_verified\":{},\"app_nap_and_refocus_verified\":{},\"leak_slope_detector_verified\":{},\"safety_invariants_verified\":{},\"adversarial_probes_tested\":{},\"forbidden_containment_actions\":{},\"codec_roundtrip_verified\":{}}}",
                        wd_rep.passed,
                        wd_rep.energy_scoring_verified,
                        wd_rep.app_nap_and_refocus_verified,
                        wd_rep.leak_slope_detector_verified,
                        wd_rep.safety_invariants_verified,
                        wd_rep.adversarial_probes_tested,
                        wd_rep.forbidden_containment_actions,
                        wd_rep.codec_roundtrip_verified,
                    );
                    let wd_status = format!(
                        "{{\"ok\":true,\"abi_version\":\"{APP_WATCHDOG_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNWAT01\",\"default_policy_crc32\":\"{wdcrc:#010x}\",\"zero_alloc_hot_path\":true,\"max_watched_apps\":{MAX_WATCHED_APPS},\"rss_history_window\":{RSS_HISTORY_WINDOW},\"defaults\":{{\"app_nap_enabled\":true,\"battery_strict_mode\":true,\"bg_cpu_threshold_permille\":{DEFAULT_BG_CPU_THRESHOLD_PERMILLE},\"runaway_dwell_samples\":{DEFAULT_RUNAWAY_DWELL_SAMPLES},\"hang_threshold_ms\":{DEFAULT_HANG_THRESHOLD_MS},\"leak_slope_kib_per_sample\":{DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE},\"bg_throttle_cap_permille\":{DEFAULT_BG_THROTTLE_CAP_PERMILLE},\"disk_thrash_iops\":{DEFAULT_DISK_THRASH_IOPS},\"energy_drain_threshold\":{DEFAULT_ENERGY_DRAIN_THRESHOLD},\"ephemeral_hard_rss_kib\":{DEFAULT_EPHEMERAL_HARD_RSS_KIB}}},\"selftest_runs\":{i},\"last_selftest\":{wd_j}}}\n"
                    );
                    let dur_s = format!("{i}");
                    let vol_s = String::from("null");
                    let ws_status = format!(
                        "{{\"editor\":{{\"state\":\"unsaved\",\"revision\":{i},\"durable_revision\":{dur_s},\"volatile_revision\":{vol_s},\"volatile_ram\":false}},\"captures\":\"saved\",\"native\":\"unsaved\"}}",
                    );
                    acc = rot_hash(acc, nr_status.as_bytes());
                    acc = rot_hash(acc, v_status.as_bytes());
                    acc = rot_hash(acc, wd_status.as_bytes());
                    acc = rot_hash(acc, ws_status.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_pol as u64 {
                    write_net_route_policy_status_json_into(
                        &mut pol_buf,
                        true,
                        false,
                        black_box(i),
                        Some(black_box(&nr_rep)),
                    );
                    acc = rot_hash(acc, pol_buf.as_bytes());
                    write_secret_vault_status_json_into(
                        &mut pol_buf,
                        false,
                        vcrc,
                        black_box(i),
                        Some(black_box(&vault_rep)),
                    );
                    acc = rot_hash(acc, pol_buf.as_bytes());
                    write_app_watchdog_status_json_into(
                        &mut pol_buf,
                        wdcrc,
                        black_box(i),
                        Some(black_box(&wd_rep)),
                    );
                    acc = rot_hash(acc, pol_buf.as_bytes());
                    write_work_state_status_json_into(
                        &mut pol_buf,
                        &WorkStateStatusView {
                            editor_state: "unsaved",
                            editor_rev: black_box(i),
                            durable_rev: Some(black_box(i)),
                            volatile_rev: None,
                            volatile_ram: false,
                            captures_state: "saved",
                            native_state: "unsaved",
                        },
                    );
                    acc = rot_hash(acc, pol_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );
}

trait PipeRes {
    fn pipe_res(self) -> (usize, u64);
}

impl PipeRes for (usize, usize, u64) {
    fn pipe_res(self) -> (usize, u64) {
        (self.0, self.2)
    }
}
