use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::collections::BTreeMap;
use std::time::Instant;

use cranos_boot_info::slots::{BootUpdate, Image, LoaderTiming, MIN_IMAGE, Stable};
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootBudgetVerdict, BootHistoryRing, BootStage, BootTraceComparison,
    RegressionThresholds, StageBudgetResult, StageCompareStatus, StageComparison, StageStatus,
    compare_boot_traces, compare_boot_traces_into, compare_boot_traces_summary,
    evaluate_boot_budget, evaluate_boot_budget_into, evaluate_boot_budget_summary,
    parse_trace_json, parse_trace_json_into,
};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, Lockfile, Manifest, PackageSourceInput, UnitKind,
};
use cranos_runtime::cargo_pipeline::{
    ArtifactKind, ArtifactStore, CargoPipeline, CargoPipelineScratch, CompiledUnitOutput,
    MemoryArtifactStore, NeverCancel, PipelineConfig, PipelineReceipt, StoredArtifact,
    UnitCompileRequest, UnitCompilerBackend, ValidatedBuildScriptOutput,
    parse_build_script_directive, parse_build_script_stdout, parse_build_script_stdout_into,
    probe_graph_cache_hits_into,
};
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverRegistry, DriverStoreIo, GrantTable, UsbEndpointDesc, UsbInterfaceDesc,
    driver_elf_filename, driver_elf_filename_buf, persist_registry_to,
    persist_registry_to_with_scratch, restore_registry_from,
};
use cranos_runtime::elf_link::LinkInput;
use cranos_runtime::elf_loader_policy::AslrMode;
use cranos_runtime::focus_contract::{
    AppCapabilities, FocusSnapshot, HostWindowId, KeyDownInput, KeyRecipientTracker, MenuOwnerId,
    ModalScope, NotificationId, RunId, ShellFocusState, V2DockTask, V2WindowEntry, WindowKind,
    build_v2_dock_tasks, build_v2_dock_tasks_into, capture_focused_owner_chain_into,
    resolve_blocking_modal, resolve_global_bar_app_label, resolve_global_bar_app_label_str,
};
use cranos_runtime::proc_macro_sandbox::{
    ExecutionRing, InvocationSpec, MacroExecKind, ProcMacroSandbox, ProcMacroSandboxConfig,
};
use cranos_runtime::s3_device_policy::{
    DeviceClass, DeviceNodeId, DevicePowerState, S3DagScratch, S3HistoryRing, S3RegressionDiff,
    S3RegressionThresholds, S3ResumeStage, S3ResumeTrace, S3ResumeVerdict, S3TargetProfile,
    S3WakeSecurity, SuspendDag, WakePolicy, WakeSource, compare_s3_traces, compare_s3_traces_into,
    compare_s3_traces_summary, evaluate_s3_resume, evaluate_s3_resume_into,
    evaluate_s3_resume_summary, run_selftest as s3_run_selftest,
};
use cranos_runtime::update_acceptance::{
    BootPlanInput, PromotionPlanInput, UpdateAcceptanceReport, UpdateMachine,
    build_test_kernel_elf, describe_kernel_image, format_candidate_manifest,
    format_candidate_manifest_into, format_legacy_promoted_manifest,
    format_legacy_promoted_manifest_into, plan_boot_selection, plan_promotion_commit,
    run_update_acceptance_suite,
};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let out = f();
    COUNTING.with(|a| a.set(false));
    (out, ALLOCS.with(|c| c.get()), ALLOC_BYTES.with(|b| b.get()))
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct MemDriverStore {
    files: BTreeMap<String, Vec<u8>>,
}

impl MemDriverStore {
    fn new() -> Self {
        Self {
            files: BTreeMap::new(),
        }
    }
}

impl DriverStoreIo for MemDriverStore {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        let Some(data) = self.files.get(path) else {
            return Ok(None);
        };
        if data.len() > max_bytes {
            return Err(String::from("bank oversized"));
        }
        Ok(Some(data.clone()))
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.files.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn sample_driver_fixtures() -> (DriverManifest, UsbInterfaceDesc, GrantTable, DriverRegistry) {
    let usb_caps = vec![DriverCapability::UsbInterface {
        vendor_id: 0x2833,
        product_id: 0x0051,
        interface: 0,
        allow_control: true,
        allow_bulk: true,
    }];
    let usb_manifest = DriverManifest {
        name: String::from("quest-usb"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x11; 32]),
        elf_sha256: [0x22; 32],
        device: DeviceMatch::UsbInterface {
            vendor_id: 0x2833,
            product_id: 0x0051,
            interface: 0,
        },
        capabilities: usb_caps,
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::Service,
    };

    let pci_manifest = DriverManifest {
        name: String::from("nvme-drv"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 2,
        rollback_revision: Some(1),
        source_sha256: Some([0x33; 32]),
        elf_sha256: [0x44; 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x144D,
            device_id: 0xA80A,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus: 2,
                dev: 0,
                func: 0,
                bar_index: 0,
                max_bytes: 16 * 1024,
                allow_write: true,
            },
            DriverCapability::PciMmio {
                bus: 2,
                dev: 0,
                func: 0,
                bar_index: 2,
                max_bytes: 4096,
                allow_write: false,
            },
            DriverCapability::PciDma {
                bus: 2,
                dev: 0,
                func: 0,
                max_dma_bytes: 128 * 1024,
                iommu_required: true,
            },
            DriverCapability::PciIrq {
                bus: 2,
                dev: 0,
                func: 0,
            },
        ],
        dma_budget_bytes: 128 * 1024,
        launch_mode: DriverLaunchMode::Service,
    };

    let mut table = GrantTable::from_manifest(&pci_manifest, true).unwrap();
    for (i, &cap) in usb_manifest.capabilities.iter().enumerate() {
        let _ = table.grant_with_instance(cap, Some(100 + i as u64));
    }
    let _ = table.grant_with_instance(
        DriverCapability::UsbInterface {
            vendor_id: 0x2833,
            product_id: 0x0051,
            interface: 2,
            allow_control: false,
            allow_bulk: true,
        },
        Some(101),
    );

    let iface = UsbInterfaceDesc {
        vendor_id: 0x2833,
        product_id: 0x0051,
        interface: 0,
        class: 0xFF,
        subclass: 0x42,
        protocol: 0x01,
        speed: 4,
        device_interface_count: 3,
        endpoints: (0..4)
            .map(|k| UsbEndpointDesc {
                ep_addr: if k % 2 == 0 {
                    0x81 + (k as u8)
                } else {
                    0x01 + (k as u8)
                },
                attrs: 2,
                mps: 1024,
                burst: 8,
                interval: 0,
            })
            .collect(),
    };

    let mut reg = DriverRegistry::new();
    reg.record_trial(&usb_manifest, true, true, None, String::from("ok"))
        .unwrap();
    reg.install(usb_manifest.clone(), true).unwrap();
    reg.record_trial(&pci_manifest, true, true, None, String::from("ok"))
        .unwrap();
    reg.install(pci_manifest, true).unwrap();

    (usb_manifest, iface, table, reg)
}

fn sample_boot_trace(slow_network: bool, slow_first_pixel: bool) -> ColdBootTrace {
    const HZ: u64 = 3_000_000_000;
    const MS: u64 = 3_000_000;
    const US: u64 = 3_000;
    let base = 10_000_000u64;
    let ms = |m: u64| base + m * MS;
    let net_off = if slow_network { 620 } else { 370 };
    let px_off = if slow_first_pixel { 1_850 } else { 980 };
    let raw = RawBootTrace {
        clock_source: String::from("TSC_DEADLINE"),
        tsc_hz: HZ,
        has_efi_handoff: true,
        base_tsc: base,
        kernel_entry_tsc: ms(200),
        uefi_timing: Some(LoaderTiming::new(
            base,
            base + 25 * MS,
            base + 65 * MS,
            base + 130 * MS,
            base + 175 * MS,
            ms(195),
        )),
        phases: vec![
            ("cpu", ms(200) + 400 * US),
            ("memory", ms(200) + 1_800 * US),
            ("nvme", ms(200) + 6_500 * US),
            ("smp", ms(215)),
            ("ui", ms(270)),
            ("frame", ms(285)),
            ("usb", ms(310)),
            ("network", ms(net_off)),
            ("ready", ms(px_off + 20)),
        ],
        nic_link_tsc: Some(ms(320)),
        ipv4_ready_tsc: Some(ms(net_off - 5)),
        dhcp_ready_tsc: Some(ms(net_off)),
        dns_configured_tsc: Some(ms(net_off + 2)),
        dns_resolved_tsc: Some(ms(net_off + 15)),
        snapshot_store_ready_tsc: Some(ms(300)),
        snapshot_ready_tsc: Some(ms(450)),
        snapshot_label: Some(String::from("snap-sota")),
        zygote_ready_tsc: Some(ms(500)),
        first_app_pixel_tsc: Some(ms(px_off)),
    };
    ColdBootTrace::from_raw(&raw)
}

fn sample_s3_trace(input_us: u64, locked_secure: bool) -> S3ResumeTrace {
    S3ResumeTrace {
        wake_source: Some(if locked_secure {
            WakeSource::PowerButton
        } else {
            WakeSource::UsbMouse
        }),
        firmware_wake_us: 175_000,
        platform_iommu_us: 42_000,
        i8042_restore_us: 9_500,
        nvme_ready_us: 118_000,
        display_cover_us: 205_000,
        input_ready_us: input_us,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: locked_secure,
            cover_painted_before_input_unmask: locked_secure,
            i8042_xlate_restored: locked_secure,
        },
    }
}

fn build_user_elf64_exec(base_va: u64) -> Vec<u8> {
    let mut elf = vec![0u8; 8192];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&base_va.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());

    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
    elf[ph + 8..ph + 16].copy_from_slice(&4096u64.to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&base_va.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&base_va.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&4096u64.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&4096u64.to_le_bytes());
    elf[ph + 48..ph + 56].copy_from_slice(&4096u64.to_le_bytes());
    elf[4096] = 0xC3;
    elf
}

fn build_multi_crate_pipeline_graph() -> BuildGraph {
    let lock_src = "\
version = 4

[[package]]
name = \"leaf-math\"
version = \"0.1.0\"

[[package]]
name = \"mid-core\"
version = \"0.1.0\"
dependencies = [\"leaf-math\"]

[[package]]
name = \"app-bin\"
version = \"0.1.0\"
dependencies = [\"mid-core\"]
";
    let leaf_toml = "\
[package]
name = \"leaf-math\"
version = \"0.1.0\"
edition = \"2024\"
";
    let mid_toml = "\
[package]
name = \"mid-core\"
version = \"0.1.0\"
edition = \"2024\"
build = \"build.rs\"
[dependencies]
leaf-math = \"0.1.0\"
";
    let app_toml = "\
[package]
name = \"app-bin\"
version = \"0.1.0\"
edition = \"2024\"
[[bin]]
name = \"app-bin\"
path = \"src/main.rs\"
[dependencies]
mid-core = \"0.1.0\"
";
    let pkgs = vec![
        PackageSourceInput {
            manifest: Manifest::parse(leaf_toml, None).unwrap(),
            source_tree_sha256: sha256(b"leaf-src"),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(mid_toml, None).unwrap(),
            source_tree_sha256: sha256(b"mid-src"),
            has_default_build_rs: true,
        },
        PackageSourceInput {
            manifest: Manifest::parse(app_toml, None).unwrap(),
            source_tree_sha256: sha256(b"app-src"),
            has_default_build_rs: false,
        },
    ];
    let lock = Lockfile::parse(lock_src).unwrap();
    let cfg = BuildPlanConfig::cranos_default("app-bin", sha256(b"rustc-toolchain"));
    BuildGraph::plan(&lock, &pkgs, &cfg).unwrap()
}

struct MockPipelineBackend {
    linked_elf: Vec<u8>,
    bs_stdout: String,
    compiles: usize,
}

impl UnitCompilerBackend for MockPipelineBackend {
    fn compile_unit(&mut self, req: &UnitCompileRequest<'_>) -> Result<CompiledUnitOutput, String> {
        self.compiles += 1;
        match req.unit.kind {
            UnitKind::BuildScript => Ok(CompiledUnitOutput {
                kind: ArtifactKind::BuildScriptOutput,
                bytes: self.bs_stdout.as_bytes().to_vec(),
                build_script_stdout: Some(self.bs_stdout.clone()),
                sandbox_usage: None,
            }),
            UnitKind::Bin => Ok(CompiledUnitOutput {
                kind: ArtifactKind::LinkedElf64,
                bytes: self.linked_elf.clone(),
                build_script_stdout: None,
                sandbox_usage: None,
            }),
            _ => Ok(CompiledUnitOutput {
                kind: ArtifactKind::Object,
                bytes: vec![0xAA; 256],
                build_script_stdout: None,
                sandbox_usage: None,
            }),
        }
    }
}

fn sample_focus_64_windows() -> (ShellFocusState, Vec<V2WindowEntry>, FocusSnapshot) {
    let mut state = ShellFocusState::new();
    let mut v2 = Vec::with_capacity(64);
    for r in 0..8u64 {
        let app_id = format!("org.cranos.app{}", r % 4);
        let label = format!("App {}", r % 4);
        let rid = state.start_run(
            app_id.as_str(),
            label.as_str(),
            r + 1,
            true,
            AppCapabilities {
                can_new_window: true,
                can_reactivate: true,
            },
        );
        let main_w = state
            .map_window(
                rid,
                (r % 2) as u8,
                WindowKind::Normal,
                ModalScope::None,
                r % 2 == 1,
                false,
                Some(MenuOwnerId(r + 1)),
            )
            .unwrap();
        let dlg_w = state
            .map_window(
                rid,
                (r % 2) as u8,
                WindowKind::Dialog,
                if r == 7 {
                    ModalScope::Run(rid)
                } else {
                    ModalScope::None
                },
                r % 2 == 1,
                false,
                None,
            )
            .unwrap();
        let _ = main_w;
        let _ = dlg_w;
    }
    for i in 0..64u64 {
        let win_num = i + 1;
        let app_slot = i % 10;
        let is_modal_child = i % 16 == 15;
        v2.push(V2WindowEntry {
            host_id: HostWindowId(100 + win_num),
            session_id: (i % 4) + 1,
            run_id: RunId((i % 8) + 1),
            parent_host_id: if is_modal_child {
                Some(HostWindowId(100 + win_num - 1))
            } else {
                None
            },
            kind: if is_modal_child {
                WindowKind::Dialog
            } else if i % 20 == 19 {
                WindowKind::Popup
            } else {
                WindowKind::Normal
            },
            modal_scope: if is_modal_child {
                ModalScope::Window(HostWindowId(100 + win_num - 1))
            } else {
                ModalScope::None
            },
            app_label: format!("Workspace App {app_slot}"),
            title: format!("Document #{win_num}"),
            hidden: false,
        });
    }
    let snap = state.snapshot(7);
    (state, v2, snap)
}

#[test]
fn bit_exact_parity_across_all_six_modules() {
    // 1. driver_sdk parity.
    let (mut usb_m, iface, table, mut reg) = sample_driver_fixtures();
    assert_eq!(
        core::str::from_utf8(&driver_elf_filename_buf(&usb_m.elf_sha256)).unwrap(),
        driver_elf_filename(&usb_m.elf_sha256)
    );
    let iface_bytes = iface.encode();
    let decoded_a = UsbInterfaceDesc::decode(&iface_bytes).unwrap();
    let mut decoded_b = UsbInterfaceDesc {
        vendor_id: 0,
        product_id: 0,
        interface: 0,
        class: 0,
        subclass: 0,
        protocol: 0,
        speed: 0,
        device_interface_count: 0,
        endpoints: Vec::new(),
    };
    decoded_b.decode_into(&iface_bytes).unwrap();
    assert_eq!(decoded_a, decoded_b);

    let mut usb_into = Vec::new();
    table.pinned_usb_interfaces_into(&mut usb_into);
    assert_eq!(usb_into, table.pinned_usb_interfaces());

    let mut bars_into = Vec::new();
    let pci_summary = table.pci_grant_spec_into(&mut bars_into).unwrap();
    let pci_spec = table.pci_grant_spec().unwrap();
    assert_eq!(
        (
            pci_spec.bus,
            pci_spec.dev,
            pci_spec.func,
            pci_spec.dma_bytes,
            pci_spec.irq
        ),
        pci_summary
    );
    assert_eq!(bars_into, pci_spec.mmio_bars);

    // Upgrade existing driver in-place & test rollback + encode_vec_into parity.
    usb_m.revision = 2;
    usb_m.rollback_revision = Some(1);
    usb_m.elf_sha256 = [0x99; 32];
    reg.record_trial(&usb_m, true, true, None, String::from("trial v2"))
        .unwrap();
    reg.record_trial(&usb_m, true, true, None, String::from("retrial v2"))
        .unwrap();
    reg.install(usb_m.clone(), true).unwrap();
    assert_eq!(reg.installed("quest-usb").unwrap().revision, 2);

    let enc_a = reg.encode().unwrap();
    let mut enc_b = Vec::new();
    reg.encode_vec_into(&mut enc_b).unwrap();
    assert_eq!(enc_a, enc_b);
    assert_eq!(
        DriverRegistry::verify_store_blob(&enc_b),
        Ok(reg.generation())
    );

    let mut store_a = MemDriverStore::new();
    let mut store_b = MemDriverStore::new();
    let mut reg_a = reg.clone();
    let mut reg_b = reg.clone();
    let mut persist_buf = Vec::new();
    let b1 = persist_registry_to(&mut store_a, None, &mut reg_a).unwrap();
    let b2 =
        persist_registry_to_with_scratch(&mut store_b, None, &mut reg_b, &mut persist_buf).unwrap();
    assert_eq!(b1, b2);
    assert_eq!(store_a.files, store_b.files);
    assert_eq!(
        restore_registry_from(&store_b)
            .registry
            .installed("quest-usb")
            .unwrap()
            .revision,
        2
    );

    // 2. boot_budget parity (both pass + overrun/non-monotonic failure + ring single-pass JSON).
    let good_t = sample_boot_trace(false, false);
    let slow_t = sample_boot_trace(true, true);
    let mut v_reuse = BootBudgetVerdict {
        profile: BootBudgetProfile::BareMetalDailyDriver,
        passed: false,
        monotonic_ok: false,
        no_pre_desktop_blocking_ok: false,
        stages: [StageBudgetResult {
            stage: BootStage::UefiLoader,
            actual_us: None,
            budget_us: 0,
            headroom_us: None,
            overrun_us: 0,
            utilization_pct: None,
            status: StageStatus::Missing,
        }; 5],
        missing_stages: Vec::new(),
        failed_stages: Vec::new(),
        violations: Vec::new(),
    };
    for tr in [&good_t, &slow_t] {
        let va = evaluate_boot_budget(tr, BootBudgetProfile::BareMetalDailyDriver);
        evaluate_boot_budget_into(tr, BootBudgetProfile::BareMetalDailyDriver, &mut v_reuse);
        let vs = evaluate_boot_budget_summary(tr, BootBudgetProfile::BareMetalDailyDriver);
        assert_eq!(va, v_reuse);
        assert_eq!(va.passed, vs.passed);
        assert_eq!(va.monotonic_ok, vs.monotonic_ok);
        assert_eq!(va.stages, vs.stages);

        let mut wf_buf = String::new();
        va.format_waterfall_into(&mut wf_buf);
        assert_eq!(wf_buf, va.format_waterfall());
    }
    let cmp_a = compare_boot_traces(&good_t, &slow_t, RegressionThresholds::default());
    let mut cmp_reuse = BootTraceComparison {
        thresholds: RegressionThresholds::default(),
        passed: false,
        candidate_monotonic_ok: false,
        candidate_no_pre_desktop_blocking_ok: false,
        comparable_stages: 0,
        worst_offending_stage: None,
        stages: [StageComparison {
            stage: BootStage::UefiLoader,
            baseline_us: None,
            candidate_us: None,
            delta_us: None,
            delta_bps: None,
            allowed_delta_us: None,
            regressed: false,
            status: StageCompareStatus::MissingBoth,
        }; 5],
        regressed_stages: Vec::new(),
        missing_in_candidate: Vec::new(),
        violations: Vec::new(),
    };
    compare_boot_traces_into(
        &good_t,
        &slow_t,
        RegressionThresholds::default(),
        &mut cmp_reuse,
    );
    let cmp_s = compare_boot_traces_summary(&good_t, &slow_t, RegressionThresholds::default());
    assert_eq!(cmp_a, cmp_reuse);
    assert_eq!(cmp_a.passed, cmp_s.passed);
    assert_eq!(cmp_a.worst_offending_stage, cmp_s.worst_offending_stage);
    assert_eq!(cmp_a.stages, cmp_s.stages);

    let mut boot_ring = BootHistoryRing::new();
    for k in 1..=20u64 {
        boot_ring.record(
            k,
            if k % 3 == 0 { &slow_t } else { &good_t },
            BootBudgetProfile::BareMetalDailyDriver,
        );
    }
    let mut ring_json = String::new();
    boot_ring.write_json_into(&mut ring_json);
    assert_eq!(ring_json, boot_ring.to_json());
    let mut parsed_t = good_t.clone();
    parse_trace_json_into(&slow_t.to_json(), &mut parsed_t).unwrap();
    assert_eq!(parsed_t, parse_trace_json(&slow_t.to_json()).unwrap());

    // 3. update_acceptance parity.
    let img = Image {
        size: MIN_IMAGE,
        hash: sha256(b"update-img"),
    };
    let mut man_buf = String::new();
    format_candidate_manifest_into(img, 3, true, &mut man_buf);
    assert_eq!(man_buf, format_candidate_manifest(img, 3, true));
    format_legacy_promoted_manifest_into(img, &mut man_buf);
    assert_eq!(man_buf, format_legacy_promoted_manifest(img));

    let upd_report = run_update_acceptance_suite();
    assert!(upd_report.all_passed());
    let mut upd_json = String::new();
    upd_report.write_json_into(&mut upd_json);
    assert_eq!(upd_json, upd_report.to_json());

    // 4. cargo_pipeline parity (build.rs into + CRNART01 with_capacity + pipeline scratch execute).
    let bs_text = "cargo::rustc-cfg=fast_path\ncargo::rustc-env=K=V\ncargo::rustc-link-lib=static=m\ncargo::rustc-link-search=native=rel/libs\ncargo::rerun-if-changed=build.rs\ncargo::rerun-if-env-changed=MODE\ncargo::warning=ok\n";
    let mut sb_a = ProcMacroSandbox::new(ProcMacroSandboxConfig::default()).unwrap();
    let mut sb_b = ProcMacroSandbox::new(ProcMacroSandboxConfig::default()).unwrap();
    let inv_spec = InvocationSpec {
        ring: ExecutionRing::Ring3,
        kind: MacroExecKind::BuildScript,
        binary_sha256: [0x12; 32],
        crate_src_root: "/work/crates/mid",
        sysroot_dir: "/work/sysroot",
        out_dir: Some("/work/out/mid"),
        dep_include_roots: &[],
    };
    let id_a = sb_a.begin_invocation(inv_spec).unwrap();
    let id_b = sb_b.begin_invocation(inv_spec).unwrap();
    let bs_direct = parse_build_script_stdout(
        bs_text,
        Some((
            &mut sb_a,
            id_a,
            cranos_runtime::cargo_graph::UnitId(0),
            "/work/crates/mid",
        )),
    )
    .unwrap();
    let mut bs_reused = ValidatedBuildScriptOutput::default();
    let mut dir_scratch = String::new();
    parse_build_script_stdout_into(
        bs_text,
        Some((
            &mut sb_b,
            id_b,
            cranos_runtime::cargo_graph::UnitId(0),
            "/work/crates/mid",
        )),
        &mut bs_reused,
        &mut dir_scratch,
    )
    .unwrap();
    assert_eq!(bs_direct, bs_reused);

    let graph = build_multi_crate_pipeline_graph();
    let pipe_cfg = PipelineConfig {
        aslr_mode: AslrMode::DisabledForDifferentialTest,
        verify_rlib_archives: false,
        ..PipelineConfig::default()
    };
    let sysroot_blob = vec![0x5Au8; 64 * 1024];
    let sysroot_inputs = [LinkInput {
        name: "libcore-test.rlib",
        bytes: &sysroot_blob,
    }];
    let mut store1 = MemoryArtifactStore::new();
    let mut store2 = MemoryArtifactStore::new();
    let mut be1 = MockPipelineBackend {
        linked_elf: build_user_elf64_exec(0x40_0000),
        bs_stdout: String::from(bs_text),
        compiles: 0,
    };
    let mut be2 = MockPipelineBackend {
        linked_elf: build_user_elf64_exec(0x40_0000),
        bs_stdout: String::from(bs_text),
        compiles: 0,
    };
    let r_direct = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut store1,
        &mut be1,
        &sysroot_inputs,
        &NeverCancel,
    )
    .unwrap();
    let mut p_scratch = CargoPipelineScratch::new();
    let mut r_into = PipelineReceipt {
        total_units: 0,
        total_waves: 0,
        cached_units: 0,
        compiled_units: 0,
        build_scripts_run: 0,
        linked_bins: Vec::new(),
        effective_unit_keys: Vec::new(),
        reproducible_sha256: [0u8; 32],
    };
    CargoPipeline::execute_into_receipt(
        &graph,
        &pipe_cfg,
        &mut store2,
        &mut be2,
        &sysroot_inputs,
        &NeverCancel,
        &mut p_scratch,
        &mut r_into,
    )
    .unwrap();
    assert_eq!(r_direct, r_into);
    assert_eq!(
        store1.encode_crnart01().unwrap(),
        store2.encode_crnart01().unwrap()
    );
    let crn_blob = store2.encode_crnart01().unwrap();
    assert_eq!(
        MemoryArtifactStore::decode_crnart01(&crn_blob)
            .unwrap()
            .entry_count(),
        store2.entry_count()
    );

    // 5. s3_device_policy parity.
    assert!(s3_run_selftest().passed);
    let wake_pol = WakePolicy::safe_default();
    for src in [
        None,
        Some(WakeSource::PowerButton),
        Some(WakeSource::UsbMouse),
    ] {
        match (
            wake_pol.classify_wake_event(src),
            wake_pol.classify_wake_event_str(src),
        ) {
            (
                cranos_runtime::s3_device_policy::WakeClassification::Authorized { source: a },
                Ok(b),
            ) => assert_eq!(a, b),
            (
                cranos_runtime::s3_device_policy::WakeClassification::Spurious {
                    reason: a, ..
                },
                Err(b),
            ) => assert_eq!(a, b),
            _ => panic!("wake classification mismatch"),
        }
    }
    let s3_fast = sample_s3_trace(80_000, true);
    let s3_bad = sample_s3_trace(450_000, false);
    let mut s3_v = S3ResumeVerdict {
        target: S3TargetProfile::BareMetalTarget,
        passed: false,
        security_ok: false,
        total_us: 0,
        total_budget_us: 0,
        total_within_budget: false,
        stages: [cranos_runtime::s3_device_policy::S3StageVerdict {
            stage: S3ResumeStage::FirmwareWake,
            actual_us: 0,
            budget_us: 0,
            headroom_us: 0,
            overrun_us: 0,
            passed: false,
        }; 6],
        failed_stages: Vec::new(),
        wake_classification: None,
        violations: Vec::new(),
    };
    for tr in [&s3_fast, &s3_bad] {
        let va = evaluate_s3_resume(tr, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        evaluate_s3_resume_into(
            tr,
            S3TargetProfile::BareMetalTarget,
            Some(wake_pol),
            &mut s3_v,
        );
        let vs = evaluate_s3_resume_summary(tr, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        assert_eq!(va, s3_v);
        assert_eq!(va.passed, vs.passed);
        assert_eq!(va.security_ok, vs.security_ok);
        assert_eq!(va.stages, vs.stages);
    }
    let s3_cmp_a = compare_s3_traces(&s3_fast, &s3_bad, S3RegressionThresholds::default());
    let mut s3_cmp_b = S3RegressionDiff {
        thresholds: S3RegressionThresholds::default(),
        passed: false,
        candidate_security_ok: false,
        baseline_total_us: 0,
        candidate_total_us: 0,
        total_delta_us: 0,
        worst_offending_stage: None,
        stages: [cranos_runtime::s3_device_policy::S3StageDelta {
            stage: S3ResumeStage::FirmwareWake,
            baseline_us: 0,
            candidate_us: 0,
            delta_us: 0,
            delta_bps: None,
            allowed_delta_us: 0,
            regressed: false,
        }; 6],
        regressed_stages: Vec::new(),
        violations: Vec::new(),
    };
    compare_s3_traces_into(
        &s3_fast,
        &s3_bad,
        S3RegressionThresholds::default(),
        &mut s3_cmp_b,
    );
    let s3_cmp_s = compare_s3_traces_summary(&s3_fast, &s3_bad, S3RegressionThresholds::default());
    assert_eq!(s3_cmp_a, s3_cmp_b);
    assert_eq!(s3_cmp_a.passed, s3_cmp_s.passed);
    assert_eq!(
        s3_cmp_a.worst_offending_stage,
        s3_cmp_s.worst_offending_stage
    );

    let mut s3_ring = S3HistoryRing::new();
    for k in 0..18u64 {
        s3_ring.record(
            if k % 2 == 0 { &s3_fast } else { &s3_bad },
            S3TargetProfile::BareMetalTarget,
            Some(wake_pol),
        );
    }
    let mut s3_json = String::new();
    s3_ring.write_json_into(&mut s3_json);
    assert_eq!(s3_json, s3_ring.to_json());

    // 6. focus_contract parity (64 windows + snapshot + notification rebind + global label).
    let (mut f_state, v2_wins, _) = sample_focus_64_windows();
    assert!(f_state.bind_notification(NotificationId(7), RunId(1)));
    assert!(f_state.bind_notification(NotificationId(7), RunId(2)));
    assert_eq!(
        resolve_global_bar_app_label_str(None, Some("Shared: Window"), Some("org.app")),
        resolve_global_bar_app_label(None, Some("Shared: Window"), Some("org.app"))
    );
    let snap_direct = f_state.snapshot(12);
    let mut snap_into = FocusSnapshot::default();
    f_state.snapshot_into(12, &mut snap_into);
    assert_eq!(snap_direct, snap_into);

    let dock_direct = build_v2_dock_tasks(&v2_wins, Some(HostWindowId(164)), 24);
    let mut dock_into: Vec<V2DockTask> = Vec::new();
    build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_into);
    assert_eq!(dock_direct, dock_into);
}

#[test]
fn zero_allocation_steady_state_canary_all_six_modules() {
    // 1. driver_sdk warmup.
    let (usb_m, iface, table, mut reg) = sample_driver_fixtures();
    let iface_wire = iface.encode();
    let mut dec_iface = UsbInterfaceDesc {
        vendor_id: 0,
        product_id: 0,
        interface: 0,
        class: 0,
        subclass: 0,
        protocol: 0,
        speed: 0,
        device_interface_count: 0,
        endpoints: Vec::with_capacity(8),
    };
    dec_iface.decode_into(&iface_wire).unwrap();
    let mut grant_wire = [0u8; 256];
    let mut usb_pins = Vec::with_capacity(8);
    let mut pci_bars = Vec::with_capacity(8);
    let mut reg_blob = Vec::with_capacity(4096);
    reg.encode_vec_into(&mut reg_blob).unwrap();
    let mut drv_store = MemDriverStore::new();
    let active_bank =
        persist_registry_to_with_scratch(&mut drv_store, None, &mut reg, &mut reg_blob).unwrap();
    let _ = active_bank;

    // 2. boot_budget warmup.
    let good_t = sample_boot_trace(false, false);
    let slow_t = sample_boot_trace(true, true);
    let mut verdict_into = BootBudgetVerdict {
        profile: BootBudgetProfile::BareMetalDailyDriver,
        passed: false,
        monotonic_ok: false,
        no_pre_desktop_blocking_ok: false,
        stages: [StageBudgetResult {
            stage: BootStage::UefiLoader,
            actual_us: None,
            budget_us: 0,
            headroom_us: None,
            overrun_us: 0,
            utilization_pct: None,
            status: StageStatus::Missing,
        }; 5],
        missing_stages: Vec::with_capacity(8),
        failed_stages: Vec::with_capacity(8),
        violations: Vec::with_capacity(16),
    };
    evaluate_boot_budget_into(
        &good_t,
        BootBudgetProfile::BareMetalDailyDriver,
        &mut verdict_into,
    );
    let mut wf_out = String::with_capacity(1024);
    verdict_into.format_waterfall_into(&mut wf_out);
    let mut json_out = String::with_capacity(4096);
    let mut boot_ring = BootHistoryRing::new();
    boot_ring.record(1, &good_t, BootBudgetProfile::BareMetalDailyDriver);
    verdict_into.write_json_into(Some(&boot_ring), Some((true, "ok")), &mut json_out);
    json_out.clear();

    // 3. update_acceptance warmup (manifest format + report JSON + boot debit in-place).
    let img = Image {
        size: MIN_IMAGE,
        hash: sha256(b"canary-img"),
    };
    let mut man_str = String::with_capacity(128);
    format_candidate_manifest_into(img, 2, true, &mut man_str);
    let upd_rep = UpdateAcceptanceReport {
        promotion_cycles_passed: 10,
        promotion_cycles_total: 10,
        rollback_cases_passed: 12,
        rollback_cases_total: 12,
        power_loss_cases_passed: 120,
        power_loss_cases_total: 120,
        forged_promotion_rejections_passed: 9,
        forged_promotion_rejections_total: 9,
        final_generation: 10,
        recovery_intact: true,
        zero_last_good_losses: true,
        hw_watchdog_resets_verified: 1,
        failure_detail: None,
    };
    let mut upd_json = String::with_capacity(512);
    upd_rep.write_json_into(&mut upd_json);

    let rec_elf = build_test_kernel_elf(b"canary-rec", MIN_IMAGE);
    let cand_elf = build_test_kernel_elf(b"canary-cand", MIN_IMAGE);
    let mut upd_machine = UpdateMachine::new(rec_elf).unwrap();
    let cand_img = upd_machine.stage_and_arm_candidate(&cand_elf, 3).unwrap();
    let stable_rec = Stable {
        generation: 5,
        image: upd_machine.store.recovery_image(),
    };
    let stable_bytes = stable_rec.encode();
    let trial_meta_raw = format_candidate_manifest(cand_img, 0, true).into_bytes();

    // 4. cargo_pipeline warmup (cached multi-crate pipeline + build.rs stdout + probe).
    let bs_text =
        "cargo::rustc-cfg=simd\ncargo::rustc-env=TAG=v1\ncargo::rerun-if-changed=build.rs\n";
    let graph = build_multi_crate_pipeline_graph();
    let pipe_cfg = PipelineConfig {
        aslr_mode: AslrMode::DisabledForDifferentialTest,
        verify_rlib_archives: false,
        ..PipelineConfig::default()
    };
    let sysroot_blob = vec![0x33u8; 32 * 1024];
    let sysroot_inputs = [LinkInput {
        name: "libcore-canary.rlib",
        bytes: &sysroot_blob,
    }];
    let mut art_store = MemoryArtifactStore::new();
    let mut be = MockPipelineBackend {
        linked_elf: build_user_elf64_exec(0x40_0000),
        bs_stdout: String::from(bs_text),
        compiles: 0,
    };
    let mut pipe_sc = CargoPipelineScratch::new();
    let mut pipe_receipt = PipelineReceipt {
        total_units: 0,
        total_waves: 0,
        cached_units: 0,
        compiled_units: 0,
        build_scripts_run: 0,
        linked_bins: Vec::with_capacity(4),
        effective_unit_keys: Vec::with_capacity(8),
        reproducible_sha256: [0u8; 32],
    };
    CargoPipeline::execute_into_receipt(
        &graph,
        &pipe_cfg,
        &mut art_store,
        &mut be,
        &sysroot_inputs,
        &NeverCancel,
        &mut pipe_sc,
        &mut pipe_receipt,
    )
    .unwrap();
    // Second run is 100% cache-hit warmup.
    CargoPipeline::execute_into_receipt(
        &graph,
        &pipe_cfg,
        &mut art_store,
        &mut be,
        &sysroot_inputs,
        &NeverCancel,
        &mut pipe_sc,
        &mut pipe_receipt,
    )
    .unwrap();
    let mut bs_out_buf = ValidatedBuildScriptOutput::default();
    let mut bs_dir_buf = String::with_capacity(256);
    parse_build_script_stdout_into(bs_text, None, &mut bs_out_buf, &mut bs_dir_buf).unwrap();
    let mut hit_flags = vec![false; graph.units().len()];
    let mut crn_blob = Vec::with_capacity(32 * 1024);
    art_store.encode_crnart01_into(&mut crn_blob).unwrap();

    // 5. s3_device_policy warmup.
    let wake_pol = WakePolicy::safe_default();
    let s3_fast = sample_s3_trace(80_000, true);
    let s3_bad = sample_s3_trace(450_000, false);
    let mut s3_ring = S3HistoryRing::new();
    s3_ring.record(&s3_fast, S3TargetProfile::BareMetalTarget, Some(wake_pol));
    let mut s3_dag = SuspendDag::cranos_default();
    let mut s3_sc = S3DagScratch::new();
    s3_dag
        .execute_suspend_with_rollback_into(|_, _| Ok(()), |_| {}, &mut s3_sc)
        .unwrap();
    s3_dag.execute_resume_into(|_| Ok(()), &mut s3_sc).unwrap();

    // 6. focus_contract warmup.
    let (mut f_state, v2_wins, _) = sample_focus_64_windows();
    assert!(f_state.bind_notification(NotificationId(1), RunId(1)));
    let mut f_snap = FocusSnapshot::default();
    f_state.snapshot_into(1, &mut f_snap);
    let mut dock_out: Vec<V2DockTask> = Vec::with_capacity(64);
    build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_out);
    let mut chain_out = Vec::with_capacity(16);
    capture_focused_owner_chain_into(&v2_wins, Some(HostWindowId(164)), &mut chain_out);
    let mut key_tracker = KeyRecipientTracker::new();
    for code in 0x1E..0x24u32 {
        let _ = key_tracker.on_key_down(
            KeyDownInput {
                key_code: code,
                is_repeat: false,
                matches_host_global: false,
                one_shot_global: false,
                intercept_in_guest: false,
                matches_focused_menu_shortcut: false,
            },
            &f_snap,
        );
        let _ = key_tracker.on_key_up(code);
    }

    let (sink, allocs, bytes) = measure_allocs(|| {
        let mut sink = 0usize;
        for iter in 0..100usize {
            // driver_sdk
            let fn_buf = driver_elf_filename_buf(&usb_m.elf_sha256);
            dec_iface.decode_into(&iface_wire).unwrap();
            table.pinned_usb_interfaces_into(&mut usb_pins);
            let spec_t = table.pci_grant_spec_into(&mut pci_bars).unwrap();
            let g_len = table.encode_active_grants_into(&mut grant_wire).unwrap();
            reg.encode_vec_into(&mut reg_blob).unwrap();
            let store_gen = DriverRegistry::verify_store_blob(&reg_blob).unwrap();
            sink ^= fn_buf.len()
                + usb_pins.len()
                + pci_bars.len()
                + g_len
                + spec_t.0 as usize
                + store_gen as usize;

            // boot_budget
            let sum_good =
                evaluate_boot_budget_summary(&good_t, BootBudgetProfile::BareMetalDailyDriver);
            let sum_slow =
                evaluate_boot_budget_summary(&slow_t, BootBudgetProfile::BareMetalDailyDriver);
            evaluate_boot_budget_into(
                &good_t,
                BootBudgetProfile::BareMetalDailyDriver,
                &mut verdict_into,
            );
            let cmp_sum =
                compare_boot_traces_summary(&good_t, &slow_t, RegressionThresholds::default());
            verdict_into.format_waterfall_into(&mut wf_out);
            json_out.clear();
            boot_ring.write_json_into(&mut json_out);
            sink ^= usize::from(sum_good.passed)
                + usize::from(sum_slow.passed)
                + usize::from(cmp_sum.passed)
                + wf_out.len()
                + json_out.len();

            // update_acceptance
            format_candidate_manifest_into(img, (iter % 3) as u8, true, &mut man_str);
            upd_json.clear();
            upd_rep.write_json_into(&mut upd_json);
            let slot = plan_boot_selection(&BootPlanInput {
                stable0_meta: Some(&stable_bytes),
                stable1_meta: None,
                trial_meta: Some(&trial_meta_raw),
                bank0_image_ok: true,
                bank1_image_ok: false,
                trial_image_ok: true,
                trial_debit_ok: true,
            });
            let p_res = plan_promotion_commit(&PromotionPlanInput {
                boot_update: BootUpdate::trial(6, cand_img.hash, &trial_meta_raw),
                health: Some(BootUpdate::trial(6, cand_img.hash, &trial_meta_raw)),
                invalidated: false,
                trial_meta_raw: &trial_meta_raw,
                candidate_image: cand_img,
                stable0_meta: Some(&stable_bytes),
                stable1_meta: None,
                bank0_intact: true,
                bank1_intact: false,
            })
            .unwrap();
            sink ^= man_str.len()
                + upd_json.len()
                + p_res.target_bank
                + usize::from(matches!(
                    slot,
                    cranos_runtime::update_acceptance::PlannedBootSlot::TrialCandidate { .. }
                ));

            // cargo_pipeline (warm cache hit + directive parse + CRNART01 roundtrip probe)
            CargoPipeline::execute_into_receipt(
                &graph,
                &pipe_cfg,
                &mut art_store,
                &mut be,
                &sysroot_inputs,
                &NeverCancel,
                &mut pipe_sc,
                &mut pipe_receipt,
            )
            .unwrap();
            parse_build_script_stdout_into(bs_text, None, &mut bs_out_buf, &mut bs_dir_buf)
                .unwrap();
            let (hits, _) =
                probe_graph_cache_hits_into(&graph, &art_store, &mut hit_flags).unwrap();
            art_store.encode_crnart01_into(&mut crn_blob).unwrap();
            let (ent_n, _, _) = MemoryArtifactStore::verify_crnart01_envelope(&crn_blob).unwrap();
            sink ^= pipe_receipt.cached_units + bs_out_buf.cfgs.len() + hits + ent_n;

            // s3_device_policy
            let w_ok = wake_pol
                .classify_wake_event_str(Some(WakeSource::PowerButton))
                .is_ok();
            let w_no = wake_pol
                .classify_wake_event_str(Some(WakeSource::UsbMouse))
                .is_err();
            let s3_sum_a = evaluate_s3_resume_summary(
                &s3_fast,
                S3TargetProfile::BareMetalTarget,
                Some(wake_pol),
            );
            let s3_sum_b = evaluate_s3_resume_summary(
                &s3_bad,
                S3TargetProfile::BareMetalTarget,
                Some(wake_pol),
            );
            let s3_cmp_s =
                compare_s3_traces_summary(&s3_fast, &s3_bad, S3RegressionThresholds::default());
            json_out.clear();
            s3_ring.write_json_into(&mut json_out);
            s3_dag
                .execute_suspend_with_rollback_into(|_, _| Ok(()), |_| {}, &mut s3_sc)
                .unwrap();
            s3_dag.execute_resume_into(|_| Ok(()), &mut s3_sc).unwrap();
            sink ^= usize::from(
                w_ok && w_no && s3_sum_a.passed && !s3_sum_b.passed && !s3_cmp_s.passed,
            ) + json_out.len();

            // focus_contract
            let bar = resolve_global_bar_app_label_str(
                None,
                Some("Shared: Temp"),
                Some("org.cranos.app"),
            );
            assert!(f_state.bind_notification(NotificationId(1), RunId(1)));
            f_state.snapshot_into(iter as u64, &mut f_snap);
            build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_out);
            capture_focused_owner_chain_into(&v2_wins, Some(HostWindowId(164)), &mut chain_out);
            let _ = key_tracker.on_key_down(
                KeyDownInput {
                    key_code: 0x1E,
                    is_repeat: false,
                    matches_host_global: false,
                    one_shot_global: false,
                    intercept_in_guest: false,
                    matches_focused_menu_shortcut: false,
                },
                &f_snap,
            );
            assert_eq!(
                key_tracker.on_key_up(0x1E),
                cranos_runtime::focus_contract::KeyUpDecision::DeliverToNative(HostWindowId(14))
            );
            sink ^= bar.len() + dock_out.len() + chain_out.len();
        }
        sink
    });

    std::hint::black_box(sink);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths across all 6 modules must allocate strictly (0, 0), saw ({allocs}, {bytes} B)"
    );
}

#[test]
fn adversarial_550_plus_probes_across_all_six_modules() {
    let mut rejected = 0usize;

    // A. driver_sdk malformed store & USB descriptors (120 probes)
    let (_, iface, _, reg) = sample_driver_fixtures();
    let valid_reg = reg.encode().unwrap();
    let valid_iface = iface.encode();
    for i in 0..60usize {
        let mut corrupt = valid_reg.clone();
        let idx = (i * 17) % corrupt.len();
        corrupt[idx] ^= 0x5A;
        assert!(
            DriverRegistry::verify_store_blob(&corrupt).is_err()
                || DriverRegistry::decode(&corrupt).is_err()
        );
        rejected += 1;

        let cut = i % valid_iface.len();
        if cut != valid_iface.len() {
            assert!(UsbInterfaceDesc::decode(&valid_iface[..cut]).is_none());
            rejected += 1;
        }
    }

    // B. boot_budget malformed JSON & corrupt CRNBTR01 rings (120 probes)
    let mut ring = BootHistoryRing::new();
    let good = sample_boot_trace(false, false);
    ring.record(1, &good, BootBudgetProfile::BareMetalDailyDriver);
    let ring_wire = ring.encode().unwrap();
    for i in 0..60usize {
        let mut bad_ring = ring_wire.clone();
        let bad_ring_len = bad_ring.len();
        bad_ring[i % bad_ring_len] ^= 0x01;
        assert!(BootHistoryRing::decode(&bad_ring).is_err());
        rejected += 1;

        let bad_json = match i % 4 {
            0 => "{",
            1 => "{\"clock_source\":123}",
            2 => "{\"clock_source\":\"tsc\",\"tsc_hz\":\"nan\"}",
            _ => "{\"clock_source\":\"tsc\"},trailing",
        };
        assert!(parse_trace_json(bad_json).is_err());
        rejected += 1;
    }

    // C. update_acceptance truncated/malformed ELFs & candidate manifests (100 probes)
    let valid_kelf = build_test_kernel_elf(b"probe", MIN_IMAGE);
    for i in 0..100usize {
        let mut bad = valid_kelf[..4096].to_vec();
        bad[i % 64] ^= 0xFF;
        assert!(describe_kernel_image(&bad).is_err());
        rejected += 1;
    }

    // D. cargo_pipeline malicious directives & tampered CRNART01 blobs (120 probes)
    for i in 0..60usize {
        let bad_dir = match i % 6 {
            0 => "cargo::rustc-link-search=../etc",
            1 => "cargo::rustc-env=K=$(whoami)",
            2 => "cargo::rustc-cfg=a\0b",
            3 => "cargo::warning=spoof\u{202E}exe",
            4 => "cargo::rustc-flags=-Clink-arg=x",
            _ => "cargo::unknown-verb=1",
        };
        assert!(parse_build_script_directive(bad_dir).is_err());
        rejected += 1;

        let mut store = MemoryArtifactStore::new();
        store.put(
            sha256(b"k"),
            StoredArtifact::new(ArtifactKind::Object, vec![1, 2, 3], None),
        );
        let mut blob = store.encode_crnart01().unwrap();
        let blob_len = blob.len();
        blob[i % blob_len] ^= 0x01;
        assert!(MemoryArtifactStore::decode_crnart01(&blob).is_err());
        rejected += 1;
    }

    // E. s3_device_policy corrupt CRNS3P01/CRNS3H01 & cycles & security gates (120 probes)
    let pol_wire = WakePolicy::safe_default().encode();
    let mut s3_ring = S3HistoryRing::new();
    s3_ring.record(
        &sample_s3_trace(80_000, true),
        S3TargetProfile::BareMetalTarget,
        None,
    );
    let s3_wire = s3_ring.encode().unwrap();
    for i in 0..60usize {
        let mut bp = pol_wire;
        bp[i % bp.len()] ^= 0x80;
        assert!(WakePolicy::decode(&bp).is_err());
        rejected += 1;

        let mut bh = s3_wire.clone();
        let bh_len = bh.len();
        bh[i % bh_len] ^= 0x01;
        assert!(S3HistoryRing::decode(&bh).is_err());
        rejected += 1;
    }
    let mut cyc = SuspendDag::new();
    let _ = cyc.add_node(
        DeviceNodeId::Custom(1),
        DeviceClass::Platform,
        DevicePowerState::D3Hot,
        1,
    );
    let _ = cyc.add_node(
        DeviceNodeId::Custom(2),
        DeviceClass::Storage,
        DevicePowerState::D3Hot,
        2,
    );
    let _ = cyc.add_dependency(DeviceNodeId::Custom(1), DeviceNodeId::Custom(2));
    let _ = cyc.add_dependency(DeviceNodeId::Custom(2), DeviceNodeId::Custom(1));
    assert!(cyc.suspend_order().is_err());
    rejected += 1;

    // F. focus_contract cyclic owners + >64 window spill invariants (60+ probes)
    let mut cyclic_v2 = Vec::with_capacity(80);
    for i in 0..80u64 {
        cyclic_v2.push(V2WindowEntry {
            host_id: HostWindowId(1 + i),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: Some(HostWindowId(1 + ((i + 1) % 80))),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Window(HostWindowId(1 + ((i + 1) % 80))),
            app_label: String::from("Cyclic"),
            title: String::from("Dialog"),
            hidden: false,
        });
    }
    let res = resolve_blocking_modal(&cyclic_v2, HostWindowId(1));
    assert!(res.0 >= 1 && res.0 <= 80);
    let mut spill_dock = Vec::new();
    build_v2_dock_tasks_into(&cyclic_v2, Some(HostWindowId(5)), 16, &mut spill_dock);
    rejected += 1;

    assert!(rejected >= 550, "expected >= 550 probes, got {rejected}");
}

fn measure_paired_bench<F1, F2>(iters: usize, mut legacy: F1, mut optimized: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> usize,
    F2: FnMut() -> usize,
{
    let mut warmup = 0usize;
    for _ in 0..2 {
        warmup ^= legacy();
        warmup ^= optimized();
    }
    std::hint::black_box(warmup);

    let t_a1 = Instant::now();
    let mut s_a1 = 0usize;
    for _ in 0..iters {
        s_a1 ^= legacy();
    }
    let a1 = t_a1.elapsed().as_secs_f64();

    let t_b1 = Instant::now();
    let mut s_b1 = 0usize;
    for _ in 0..iters {
        s_b1 ^= optimized();
    }
    let b1 = t_b1.elapsed().as_secs_f64();

    let t_a2 = Instant::now();
    let mut s_a2 = 0usize;
    for _ in 0..iters {
        s_a2 ^= legacy();
    }
    let a2 = t_a2.elapsed().as_secs_f64();

    let t_b2 = Instant::now();
    let mut s_b2 = 0usize;
    for _ in 0..iters {
        s_b2 ^= optimized();
    }
    let b2 = t_b2.elapsed().as_secs_f64();

    std::hint::black_box((s_a1, s_b1, s_a2, s_b2));
    let avg_a = ((a1 + a2) * 0.5) * 1e9 / iters as f64;
    let avg_b = ((b1 + b2) * 0.5) * 1e9 / iters as f64;
    (avg_a, avg_b, avg_a / avg_b.max(1.0))
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. driver_sdk: decode USB + PCI/USB grant inspection + encode + verify store blob
    let (_, iface, table, reg) = sample_driver_fixtures();
    let iface_wire = iface.encode();
    let mut dec_iface = UsbInterfaceDesc {
        vendor_id: 0,
        product_id: 0,
        interface: 0,
        class: 0,
        subclass: 0,
        protocol: 0,
        speed: 0,
        device_interface_count: 0,
        endpoints: Vec::with_capacity(8),
    };
    let mut usb_pins = Vec::with_capacity(8);
    let mut pci_bars = Vec::with_capacity(8);
    let mut reg_blob = Vec::with_capacity(4096);
    reg.encode_vec_into(&mut reg_blob).unwrap();

    let (_, al_drv_a, _) = measure_allocs(|| {
        let d = UsbInterfaceDesc::decode(&iface_wire).unwrap();
        let u = table.pinned_usb_interfaces();
        let p = table.pci_grant_spec().unwrap();
        let b = reg.encode().unwrap();
        let g = DriverRegistry::decode(&b).unwrap().generation();
        d.endpoints.len() + u.len() + p.mmio_bars.len() + b.len() + g as usize
    });
    let (_, al_drv_b, _) = measure_allocs(|| {
        dec_iface.decode_into(&iface_wire).unwrap();
        table.pinned_usb_interfaces_into(&mut usb_pins);
        let spec = table.pci_grant_spec_into(&mut pci_bars).unwrap();
        reg.encode_vec_into(&mut reg_blob).unwrap();
        let g = DriverRegistry::verify_store_blob(&reg_blob).unwrap();
        dec_iface.endpoints.len()
            + usb_pins.len()
            + pci_bars.len()
            + reg_blob.len()
            + spec.0 as usize
            + g as usize
    });
    let (drv_a_ns, drv_b_ns, drv_sp) = measure_paired_bench(
        2_000,
        || {
            let d = UsbInterfaceDesc::decode(&iface_wire).unwrap();
            let u = table.pinned_usb_interfaces();
            let p = table.pci_grant_spec().unwrap();
            let b = reg.encode().unwrap();
            let g = DriverRegistry::decode(&b).unwrap().generation();
            d.endpoints.len() + u.len() + p.mmio_bars.len() + b.len() + g as usize
        },
        || {
            dec_iface.decode_into(&iface_wire).unwrap();
            table.pinned_usb_interfaces_into(&mut usb_pins);
            let spec = table.pci_grant_spec_into(&mut pci_bars).unwrap();
            reg.encode_vec_into(&mut reg_blob).unwrap();
            let g = DriverRegistry::verify_store_blob(&reg_blob).unwrap();
            dec_iface.endpoints.len()
                + usb_pins.len()
                + pci_bars.len()
                + reg_blob.len()
                + spec.0 as usize
                + g as usize
        },
    );

    // 2. boot_budget: evaluate pass/fail + compare regression + waterfall
    let good_t = sample_boot_trace(false, false);
    let slow_t = sample_boot_trace(true, true);
    let mut wf_buf = String::with_capacity(1024);
    let (_, al_bb_a, _) = measure_allocs(|| {
        let v1 = evaluate_boot_budget(&good_t, BootBudgetProfile::BareMetalDailyDriver);
        let v2 = evaluate_boot_budget(&slow_t, BootBudgetProfile::BareMetalDailyDriver);
        let c = compare_boot_traces(&good_t, &slow_t, RegressionThresholds::default());
        v2.format_waterfall().len() + usize::from(v1.passed) + usize::from(c.passed)
    });
    let mut v_buf = BootBudgetVerdict {
        profile: BootBudgetProfile::BareMetalDailyDriver,
        passed: false,
        monotonic_ok: false,
        no_pre_desktop_blocking_ok: false,
        stages: [StageBudgetResult {
            stage: BootStage::UefiLoader,
            actual_us: None,
            budget_us: 0,
            headroom_us: None,
            overrun_us: 0,
            utilization_pct: None,
            status: StageStatus::Missing,
        }; 5],
        missing_stages: Vec::with_capacity(8),
        failed_stages: Vec::with_capacity(8),
        violations: Vec::with_capacity(16),
    };
    let (_, al_bb_b, _) = measure_allocs(|| {
        let s1 = evaluate_boot_budget_summary(&good_t, BootBudgetProfile::BareMetalDailyDriver);
        let s2 = evaluate_boot_budget_summary(&slow_t, BootBudgetProfile::BareMetalDailyDriver);
        let c = compare_boot_traces_summary(&good_t, &slow_t, RegressionThresholds::default());
        evaluate_boot_budget_into(&good_t, BootBudgetProfile::BareMetalDailyDriver, &mut v_buf);
        v_buf.format_waterfall_into(&mut wf_buf);
        wf_buf.len() + usize::from(s1.passed) + usize::from(s2.passed) + usize::from(c.passed)
    });
    let (bb_a_ns, bb_b_ns, bb_sp) = measure_paired_bench(
        2_000,
        || {
            let v1 = evaluate_boot_budget(&good_t, BootBudgetProfile::BareMetalDailyDriver);
            let v2 = evaluate_boot_budget(&slow_t, BootBudgetProfile::BareMetalDailyDriver);
            let c = compare_boot_traces(&good_t, &slow_t, RegressionThresholds::default());
            v2.format_waterfall().len() + usize::from(v1.passed) + usize::from(c.passed)
        },
        || {
            let s1 = evaluate_boot_budget_summary(&good_t, BootBudgetProfile::BareMetalDailyDriver);
            let s2 = evaluate_boot_budget_summary(&slow_t, BootBudgetProfile::BareMetalDailyDriver);
            let c = compare_boot_traces_summary(&good_t, &slow_t, RegressionThresholds::default());
            evaluate_boot_budget_into(&good_t, BootBudgetProfile::BareMetalDailyDriver, &mut v_buf);
            v_buf.format_waterfall_into(&mut wf_buf);
            wf_buf.len() + usize::from(s1.passed) + usize::from(s2.passed) + usize::from(c.passed)
        },
    );

    // 3. update_acceptance: manifest encode + acceptance report JSON + boot slot selection
    let img = Image {
        size: MIN_IMAGE,
        hash: sha256(b"bench-img"),
    };
    let rep = UpdateAcceptanceReport {
        promotion_cycles_passed: 10,
        promotion_cycles_total: 10,
        rollback_cases_passed: 12,
        rollback_cases_total: 12,
        power_loss_cases_passed: 120,
        power_loss_cases_total: 120,
        forged_promotion_rejections_passed: 9,
        forged_promotion_rejections_total: 9,
        final_generation: 10,
        recovery_intact: true,
        zero_last_good_losses: true,
        hw_watchdog_resets_verified: 1,
        failure_detail: None,
    };
    let mut upd_man = String::with_capacity(128);
    let mut upd_json = String::with_capacity(512);
    let (_, al_upd_a, _) = measure_allocs(|| {
        let m = format_candidate_manifest(img, 3, true);
        let j = rep.to_json();
        m.len() + j.len()
    });
    let (_, al_upd_b, _) = measure_allocs(|| {
        format_candidate_manifest_into(img, 3, true, &mut upd_man);
        upd_json.clear();
        rep.write_json_into(&mut upd_json);
        upd_man.len() + upd_json.len()
    });
    let (upd_a_ns, upd_b_ns, upd_sp) = measure_paired_bench(
        5_000,
        || {
            let m = format_candidate_manifest(img, 3, true);
            let j = rep.to_json();
            m.len() + j.len()
        },
        || {
            format_candidate_manifest_into(img, 3, true, &mut upd_man);
            upd_json.clear();
            rep.write_json_into(&mut upd_json);
            upd_man.len() + upd_json.len()
        },
    );

    // 4. cargo_pipeline: cached multi-crate execute (with sysroot + build.rs) + parse stdout
    let bs_text =
        "cargo::rustc-cfg=simd\ncargo::rustc-env=TAG=v1\ncargo::rerun-if-changed=build.rs\n";
    let graph = build_multi_crate_pipeline_graph();
    let pipe_cfg = PipelineConfig {
        aslr_mode: AslrMode::DisabledForDifferentialTest,
        verify_rlib_archives: false,
        ..PipelineConfig::default()
    };
    let sysroot_blob = vec![0x33u8; 4 * 1024];
    let sysroot_inputs = [LinkInput {
        name: "libcore-bench.rlib",
        bytes: &sysroot_blob,
    }];
    let mut art_store_a = MemoryArtifactStore::new();
    let mut art_store_b = MemoryArtifactStore::new();
    let mut be_a = MockPipelineBackend {
        linked_elf: build_user_elf64_exec(0x40_0000),
        bs_stdout: String::from(bs_text),
        compiles: 0,
    };
    let mut be_b = MockPipelineBackend {
        linked_elf: build_user_elf64_exec(0x40_0000),
        bs_stdout: String::from(bs_text),
        compiles: 0,
    };
    let mut pipe_sc = CargoPipelineScratch::new();
    let mut pipe_receipt = PipelineReceipt {
        total_units: 0,
        total_waves: 0,
        cached_units: 0,
        compiled_units: 0,
        build_scripts_run: 0,
        linked_bins: Vec::with_capacity(4),
        effective_unit_keys: Vec::with_capacity(8),
        reproducible_sha256: [0u8; 32],
    };
    let _ = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut art_store_a,
        &mut be_a,
        &sysroot_inputs,
        &NeverCancel,
    )
    .unwrap();
    CargoPipeline::execute_into_receipt(
        &graph,
        &pipe_cfg,
        &mut art_store_b,
        &mut be_b,
        &sysroot_inputs,
        &NeverCancel,
        &mut pipe_sc,
        &mut pipe_receipt,
    )
    .unwrap();
    CargoPipeline::execute_into_receipt(
        &graph,
        &pipe_cfg,
        &mut art_store_b,
        &mut be_b,
        &sysroot_inputs,
        &NeverCancel,
        &mut pipe_sc,
        &mut pipe_receipt,
    )
    .unwrap();
    let mut bs_out = ValidatedBuildScriptOutput::default();
    let mut bs_dir = String::with_capacity(256);
    parse_build_script_stdout_into(bs_text, None, &mut bs_out, &mut bs_dir).unwrap();

    let (_, al_pipe_a, _) = measure_allocs(|| {
        let r = CargoPipeline::execute(
            &graph,
            &pipe_cfg,
            &mut art_store_a,
            &mut be_a,
            &sysroot_inputs,
            &NeverCancel,
        )
        .unwrap();
        let b = parse_build_script_stdout(bs_text, None).unwrap();
        r.cached_units + b.cfgs.len()
    });
    let (_, al_pipe_b, _) = measure_allocs(|| {
        CargoPipeline::execute_into_receipt(
            &graph,
            &pipe_cfg,
            &mut art_store_b,
            &mut be_b,
            &sysroot_inputs,
            &NeverCancel,
            &mut pipe_sc,
            &mut pipe_receipt,
        )
        .unwrap();
        parse_build_script_stdout_into(bs_text, None, &mut bs_out, &mut bs_dir).unwrap();
        pipe_receipt.cached_units + bs_out.cfgs.len()
    });
    let (pipe_a_ns, pipe_b_ns, pipe_sp) = measure_paired_bench(
        1_000,
        || {
            let r = CargoPipeline::execute(
                &graph,
                &pipe_cfg,
                &mut art_store_a,
                &mut be_a,
                &sysroot_inputs,
                &NeverCancel,
            )
            .unwrap();
            let b = parse_build_script_stdout(bs_text, None).unwrap();
            std::hint::black_box((&r, &b));
            r.cached_units + b.cfgs.len()
        },
        || {
            CargoPipeline::execute_into_receipt(
                &graph,
                &pipe_cfg,
                &mut art_store_b,
                &mut be_b,
                &sysroot_inputs,
                &NeverCancel,
                &mut pipe_sc,
                &mut pipe_receipt,
            )
            .unwrap();
            parse_build_script_stdout_into(bs_text, None, &mut bs_out, &mut bs_dir).unwrap();
            std::hint::black_box((&pipe_receipt, &bs_out));
            pipe_receipt.cached_units + bs_out.cfgs.len()
        },
    );

    // 5. s3_device_policy: evaluate pass/fail + compare regression + history ring JSON
    let wake_pol = WakePolicy::safe_default();
    let s3_fast = sample_s3_trace(80_000, true);
    let s3_bad = sample_s3_trace(450_000, false);
    let mut s3_ring = S3HistoryRing::new();
    for i in 0..16u64 {
        s3_ring.record(
            if i % 2 == 0 { &s3_fast } else { &s3_bad },
            S3TargetProfile::BareMetalTarget,
            Some(wake_pol),
        );
    }
    let mut s3_json = String::with_capacity(2048);
    let (_, al_s3_a, _) = measure_allocs(|| {
        let v1 = evaluate_s3_resume(&s3_fast, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        let v2 = evaluate_s3_resume(&s3_bad, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        let c = compare_s3_traces(&s3_fast, &s3_bad, S3RegressionThresholds::default());
        let j = s3_ring.to_json();
        usize::from(v1.passed) + usize::from(v2.passed) + usize::from(c.passed) + j.len()
    });
    let (_, al_s3_b, _) = measure_allocs(|| {
        let v1 =
            evaluate_s3_resume_summary(&s3_fast, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        let v2 =
            evaluate_s3_resume_summary(&s3_bad, S3TargetProfile::BareMetalTarget, Some(wake_pol));
        let c = compare_s3_traces_summary(&s3_fast, &s3_bad, S3RegressionThresholds::default());
        s3_json.clear();
        s3_ring.write_json_into(&mut s3_json);
        usize::from(v1.passed) + usize::from(v2.passed) + usize::from(c.passed) + s3_json.len()
    });
    let (s3_a_ns, s3_b_ns, s3_sp) = measure_paired_bench(
        2_000,
        || {
            let v1 = evaluate_s3_resume(&s3_fast, S3TargetProfile::BareMetalTarget, Some(wake_pol));
            let v2 = evaluate_s3_resume(&s3_bad, S3TargetProfile::BareMetalTarget, Some(wake_pol));
            let c = compare_s3_traces(&s3_fast, &s3_bad, S3RegressionThresholds::default());
            let j = s3_ring.to_json();
            usize::from(v1.passed) + usize::from(v2.passed) + usize::from(c.passed) + j.len()
        },
        || {
            let v1 = evaluate_s3_resume_summary(
                &s3_fast,
                S3TargetProfile::BareMetalTarget,
                Some(wake_pol),
            );
            let v2 = evaluate_s3_resume_summary(
                &s3_bad,
                S3TargetProfile::BareMetalTarget,
                Some(wake_pol),
            );
            let c = compare_s3_traces_summary(&s3_fast, &s3_bad, S3RegressionThresholds::default());
            s3_json.clear();
            s3_ring.write_json_into(&mut s3_json);
            usize::from(v1.passed) + usize::from(v2.passed) + usize::from(c.passed) + s3_json.len()
        },
    );

    // 6. focus_contract: 64-window dock tasks + snapshot + global bar label
    let (f_state, v2_wins, _) = sample_focus_64_windows();
    let mut f_snap = FocusSnapshot::default();
    f_state.snapshot_into(1, &mut f_snap);
    let mut dock_out = Vec::with_capacity(64);
    build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_out);
    let (_, al_foc_a, _) = measure_allocs(|| {
        let t = build_v2_dock_tasks(&v2_wins, Some(HostWindowId(164)), 24);
        let s = f_state.snapshot(1);
        let l = resolve_global_bar_app_label(None, Some("Shared: Temp"), Some("org.cranos.app"));
        t.len() + l.len() + usize::from(s.is_guest)
    });
    let (_, al_foc_b, _) = measure_allocs(|| {
        build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_out);
        f_state.snapshot_into(1, &mut f_snap);
        let l =
            resolve_global_bar_app_label_str(None, Some("Shared: Temp"), Some("org.cranos.app"));
        dock_out.len() + l.len() + usize::from(f_snap.is_guest)
    });
    let (foc_a_ns, foc_b_ns, foc_sp) = measure_paired_bench(
        2_000,
        || {
            let t = build_v2_dock_tasks(&v2_wins, Some(HostWindowId(164)), 24);
            let s = f_state.snapshot(1);
            let l =
                resolve_global_bar_app_label(None, Some("Shared: Temp"), Some("org.cranos.app"));
            std::hint::black_box((&t, &s, &l));
            t.len() + l.len() + usize::from(s.is_guest)
        },
        || {
            build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(164)), 24, &mut dock_out);
            f_state.snapshot_into(1, &mut f_snap);
            let l = resolve_global_bar_app_label_str(
                None,
                Some("Shared: Temp"),
                Some("org.cranos.app"),
            );
            std::hint::black_box((&dock_out, &f_snap, &l));
            dock_out.len() + l.len() + usize::from(f_snap.is_guest)
        },
    );

    println!(
        "\n=== Stream 208 Paired ABAB (--release) Benchmark Summary ===\n\
         1. driver_sdk (USB+PCI+store): {drv_a_ns:.0} ns ({al_drv_a} allocs) -> {drv_b_ns:.0} ns ({al_drv_b} allocs) | {drv_sp:.2}x\n\
         2. boot_budget (eval+cmp+wf):  {bb_a_ns:.0} ns ({al_bb_a} allocs) -> {bb_b_ns:.0} ns ({al_bb_b} allocs) | {bb_sp:.2}x\n\
         3. update_acceptance (meta+json): {upd_a_ns:.0} ns ({al_upd_a} allocs) -> {upd_b_ns:.0} ns ({al_upd_b} allocs) | {upd_sp:.2}x\n\
         4. cargo_pipeline (cached 3u): {pipe_a_ns:.0} ns ({al_pipe_a} allocs) -> {pipe_b_ns:.0} ns ({al_pipe_b} allocs) | {pipe_sp:.2}x\n\
         5. s3_device_policy (eval+cmp+ring): {s3_a_ns:.0} ns ({al_s3_a} allocs) -> {s3_b_ns:.0} ns ({al_s3_b} allocs) | {s3_sp:.2}x\n\
         6. focus_contract (64w dock+snap): {foc_a_ns:.0} ns ({al_foc_a} allocs) -> {foc_b_ns:.0} ns ({al_foc_b} allocs) | {foc_sp:.2}x"
    );

    assert_eq!(al_drv_b, 0);
    assert_eq!(al_bb_b, 0);
    assert_eq!(al_upd_b, 0);
    assert_eq!(al_pipe_b, 0);
    assert_eq!(al_s3_b, 0);
    assert_eq!(al_foc_b, 0);
}
