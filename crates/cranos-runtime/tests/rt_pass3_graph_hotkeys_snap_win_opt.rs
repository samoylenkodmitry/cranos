#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_catalog_policy::{
    AppCatalog, AppDescriptorInput, AppOrigin, CanonicalAppId, CatalogPolicyError,
    CatalogRecoveryOutcome, ContainerGroup, ContainerGroupId, ContainerPlacement, LaunchPlanRef,
    RuntimeKind, decode_or_default, write_catalog_policy_error_into,
};
use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, CargoPlanScratch, Lockfile, Manifest, PackageSourceInput,
};
use cranos_runtime::focus_contract::{FocusSnapshot, HostWindowId, RunId as FocusRunId};
use cranos_runtime::generated_app::{
    AppEvaluator, AppHost, AppId, AppRegistry, AppRights, AppStateSnapshot, CandidateSpec,
    EvaluatedFrame, FakeClock, PreviewDiagnostic, PreviewInteraction, PreviewServices,
    RecordedTelemetry, RevisionId, StateValue, UndoReceipt,
};
use cranos_runtime::hotkeys::{HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers};
use cranos_runtime::program_note::ProgramNote;
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DesktopOwner, GlobalHotkeyBroker, HotkeyConflictDiagnostic,
    HotkeySnapshotEntry, UserHotkeyOverride,
};
use cranos_runtime::virtual_nvme::CowRejectReason;
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, DeviceSnapshot, SNAPSHOT_STORE_INDEX_BYTES, SnapshotChunkDesc,
    SnapshotManifest, SnapshotStoreIndex, SnapshotStoreSlot, VcpuSnapshot, decode_store_index,
    decode_store_index_into, encode_disk_snapshot, encode_disk_snapshot_into, encode_store_index,
    encode_store_index_into, encode_store_index_with_scratch, sha256_chunk,
};
use cranos_runtime::win_lifecycle::{
    AgentGen, EnvId, ReconcileSummary, RunId as WinRunId, SessionGen, WindowContinuityProof,
    WindowsEnvController, format_temp_disk_fatal_notice,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            REALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    REALLOC_CALLS.with(|r| r.set(0));
    COUNTING.with(|g| g.set(true));
    let out = f();
    COUNTING.with(|g| g.set(false));
    (
        out,
        ALLOC_CALLS.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
        REALLOC_CALLS.with(Cell::get),
    )
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn focus_host() -> FocusSnapshot {
    FocusSnapshot {
        focused_window: Some(HostWindowId(1)),
        effective_target: Some(HostWindowId(1)),
        owning_run: Some(FocusRunId(1)),
        owning_app: Some(String::from("shell")),
        focused_label: Some(String::from("shell")),
        is_guest: false,
        ..FocusSnapshot::default()
    }
}

fn focus_guest() -> FocusSnapshot {
    FocusSnapshot {
        focused_window: Some(HostWindowId(9)),
        effective_target: Some(HostWindowId(9)),
        owning_run: None,
        owning_app: Some(String::from("linux-guest")),
        focused_label: Some(String::from("linux-guest")),
        is_guest: true,
        ..FocusSnapshot::default()
    }
}

fn build_hotkey_broker(app_count: usize) -> GlobalHotkeyBroker {
    let mut broker = GlobalHotkeyBroker::default();
    let keys = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
        "s", "t", "u", "v", "w", "x", "y", "z", "0", "1", "2", "3", "4", "5",
    ];
    for idx in 0..app_count {
        let mods = HotkeyModifiers {
            ctrl: true,
            alt: (idx & 1) != 0,
            shift: (idx & 2) != 0,
            meta: false,
        };
        let key = keys[idx % keys.len()];
        let owner = DesktopOwner::NativeRun {
            app_id: format!("app_{}", idx % 8),
            run_id: FocusRunId(100 + (idx as u64 % 8)),
        };
        let req = AppHotkeyRequest {
            binding_id: format!("bind_{idx}"),
            action_id: format!("act_{idx}"),
            chord: HotkeyChord::new(mods, key).expect("valid chord"),
            intercept_in_guest: (idx % 3) == 0,
        };
        let _ = broker.register_app_hotkey(owner, req);
    }
    broker
}

fn build_store_index(slot_count: usize) -> SnapshotStoreIndex {
    let mut idx = SnapshotStoreIndex {
        seq: 42,
        wiping: true,
        clean: vec![0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
        ..SnapshotStoreIndex::default()
    };
    let mut offset = SnapshotStoreIndex::DATA_BASE_OFFSET;
    for i in 0..slot_count {
        let key = if i == 0 {
            String::from("base:linux")
        } else {
            format!("app:tool-{i:02}")
        };
        let byte_len = 2 * 1024 * 1024;
        idx.slots.push(SnapshotStoreSlot {
            app_key: key.clone(),
            offset,
            byte_len,
            image_size: 4096,
            home_write_seq: i as u64,
            generation: (i + 1) as u64,
            mem_mib: 512,
            chunk_count: 1,
            vcpu_count: 2,
        });
        idx.notes.push(ProgramNote {
            key,
            version: 1,
            mib: 2,
            prepared: (i % 2) == 1,
            holds_card: false,
            refused: 0,
            settings: 0,
            installed: true,
            used: (i as u32) + 1,
        });
        offset += 4 * 1024 * 1024;
    }
    idx.held.push(String::from("app:tool-02"));
    idx
}

fn build_snapshot_manifest(chunk_data: &[u8]) -> SnapshotManifest {
    SnapshotManifest {
        name: String::from("test-snap"),
        mem_mib: 512,
        tsc_hz: 3_000_000_000,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: vec![SnapshotChunkDesc {
            chunk_idx: 0,
            gpa: 0,
            byte_len: chunk_data.len() as u32,
            sha256: sha256_chunk(chunk_data),
        }],
        platform: None,
    }
}

fn build_cargo_fixture(crate_count: usize) -> (String, Vec<PackageSourceInput>, BuildPlanConfig) {
    let mut lock = String::from("version = 3\n\n");
    let mut pkgs = Vec::with_capacity(crate_count);
    for i in 0..crate_count {
        let name = format!("crate_{i:03}");
        lock.push_str("[[package]]\n");
        lock.push_str(&format!("name = \"{name}\"\n"));
        lock.push_str("version = \"0.1.0\"\n");
        if i > 0 {
            lock.push_str("dependencies = [\n");
            let dep_a = format!("crate_{:03}", i - 1);
            lock.push_str(&format!(" \"{dep_a} 0.1.0\",\n"));
            if i >= 2 {
                let dep_b = format!("crate_{:03}", i - 2);
                lock.push_str(&format!(" \"{dep_b} 0.1.0\",\n"));
            }
            lock.push_str("]\n");
        }
        lock.push('\n');

        let mut toml = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"
        );
        if i > 0 {
            let dep_a = format!("crate_{:03}", i - 1);
            toml.push_str(&format!("{dep_a} = \"0.1.0\"\n"));
            if i >= 2 {
                let dep_b = format!("crate_{:03}", i - 2);
                toml.push_str(&format!("{dep_b} = \"0.1.0\"\n"));
            }
        }
        let manifest = Manifest::parse(&toml, None).expect("valid manifest");
        pkgs.push(PackageSourceInput {
            manifest,
            source_tree_sha256: [i as u8; 32],
            has_default_build_rs: false,
        });
    }
    let root_name = format!("crate_{:03}", crate_count - 1);
    let config = BuildPlanConfig::cranos_default(&root_name, [0x11u8; 32]);
    (lock, pkgs, config)
}

struct DummyEvaluator;

impl AppEvaluator for DummyEvaluator {
    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        if code.is_empty() {
            return Err(PreviewDiagnostic::parse("empty code"));
        }
        Ok(())
    }

    fn eval_frame(
        &mut self,
        code: &str,
        state: &mut AppStateSnapshot,
        _host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        state.set_slot("code_len", StateValue::Int(code.len() as i64));
        Ok(EvaluatedFrame {
            node_count: 3,
            interactive_controls: vec![
                String::from("btn_inc"),
                String::from("btn_dec"),
                String::from("btn_reset"),
            ],
            texts: vec![String::from("ok")],
            queries: vec![(String::from("status"), StateValue::Str(String::from("ok")))],
        })
    }

    fn invoke_control(
        &mut self,
        _code: &str,
        _control: &str,
        _input: Option<&str>,
        _state: &mut AppStateSnapshot,
        _host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        Ok(EvaluatedFrame {
            node_count: 3,
            interactive_controls: vec![String::from("btn_inc")],
            texts: vec![String::from("clicked")],
            queries: vec![(
                String::from("status"),
                StateValue::Str(String::from("clicked")),
            )],
        })
    }

    fn query_output(
        &mut self,
        _code: &str,
        _state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        Ok(frame.queries.clone())
    }
}

#[test]
fn parity_all_six_pass3_runtime_modules() {
    // 1. system_tray/hotkeys: dispatch priority, mixed case, guest focus, conflicts_into, snapshot_into
    let mut broker = build_hotkey_broker(28);
    let ov_owner = DesktopOwner::NativeRun {
        app_id: String::from("app_0"),
        run_id: FocusRunId(100),
    };
    let _ = broker.set_user_override(UserHotkeyOverride {
        stable_owner_key: ov_owner.stable_key(),
        binding_id: String::from("bind_0"),
        chord: HotkeyChord::new(
            HotkeyModifiers {
                ctrl: true,
                alt: true,
                shift: false,
                meta: false,
            },
            "t",
        )
        .unwrap(),
        intercept_in_guest: Some(true),
    });

    let host_snap = focus_host();
    let guest_snap = focus_guest();
    let upper = broker.dispatch(
        HotkeyModifiers {
            ctrl: true,
            alt: true,
            shift: false,
            meta: false,
        },
        "T",
        &host_snap,
    );
    let lower = broker.dispatch(
        HotkeyModifiers {
            ctrl: true,
            alt: true,
            shift: false,
            meta: false,
        },
        "t",
        &host_snap,
    );
    assert_eq!(upper, lower);
    assert!(upper.is_some());
    assert!(
        broker
            .dispatch(HotkeyModifiers::none(), "a", &host_snap)
            .is_none()
    );
    let sec_chord = HotkeyChord::parse("meta+l").unwrap();
    let sec_hit = broker.dispatch(sec_chord.mods, &sec_chord.key, &guest_snap);
    assert!(sec_hit.is_some());
    let host_only = HotkeyChord::parse("alt+l").unwrap();
    assert!(
        broker
            .dispatch(host_only.mods, &host_only.key, &guest_snap)
            .is_none()
    );
    assert!(
        broker
            .dispatch(host_only.mods, &host_only.key, &host_snap)
            .is_some()
    );

    let mut snap_buf: Vec<HotkeySnapshotEntry> = Vec::new();
    let mut conf_buf: Vec<HotkeyConflictDiagnostic> = Vec::new();
    broker.snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, broker.snapshot());
    broker.conflicts_into(&mut conf_buf);
    assert_eq!(conf_buf, broker.conflicts());
    broker.reclaim_run(FocusRunId(100));
    broker.snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, broker.snapshot());
    broker.conflicts_into(&mut conf_buf);
    assert_eq!(conf_buf, broker.conflicts());

    // 2. app_catalog_policy: write_catalog_policy_error_into exact Display parity across ALL 17 variants
    let gid = ContainerGroupId::new("Work").unwrap();
    let all_errs = [
        CatalogPolicyError::InvalidAppId,
        CatalogPolicyError::InvalidGroupId,
        CatalogPolicyError::InvalidHandleId,
        CatalogPolicyError::UnsafeMetadata("bad chars"),
        CatalogPolicyError::IncompatibleOriginRuntime {
            origin_kind: "linux_aur",
            runtime: RuntimeKind::Windows11Container,
        },
        CatalogPolicyError::GroupRuntimeMismatch {
            app_runtime: RuntimeKind::LinuxContainer,
            group_runtime: RuntimeKind::Windows11Container,
        },
        CatalogPolicyError::NativeRuntimePlacementRejected,
        CatalogPolicyError::InvalidGroupRuntime,
        CatalogPolicyError::CatalogFull,
        CatalogPolicyError::TooManyGroups,
        CatalogPolicyError::UnknownApp,
        CatalogPolicyError::UnknownContainerGroup,
        CatalogPolicyError::UnknownWindow,
        CatalogPolicyError::GroupWindowLimitReached {
            group_id: gid,
            limit: 8,
        },
        CatalogPolicyError::TooManyBootAutostartApps,
        CatalogPolicyError::InvalidGroupConfig("max_concurrent_apps must be 1..=32"),
        CatalogPolicyError::CorruptLedger("crc mismatch"),
    ];
    let mut err_buf = String::from("dirty-prefix");
    for err in &all_errs {
        write_catalog_policy_error_into(err, &mut err_buf);
        assert_eq!(err_buf, format!("{err}"));
    }
    let mut cat = AppCatalog::new();
    assert!(matches!(
        decode_or_default(&mut cat, "corrupt"),
        CatalogRecoveryOutcome::ResetToDefault { .. }
    ));
    let mut auto_refs = Vec::new();
    for i in 0..5 {
        let id = format!("aur:app-{i}");
        cat.upsert_discovered(AppDescriptorInput {
            app_id: id.clone(),
            origin: AppOrigin::LinuxAurPackage,
            title: format!("App {i}"),
            version: None,
            exec_spec: format!("/bin/app-{i}"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        })
        .unwrap();
        cat.set_boot_autostart(&CanonicalAppId::new(&id).unwrap(), true)
            .unwrap();
    }
    cat.boot_autostart_queue_into(&mut auto_refs);
    let owned_queue = cat.boot_autostart_queue();
    assert_eq!(owned_queue.len(), auto_refs.len());
    for (o, r) in owned_queue.iter().zip(auto_refs.iter()) {
        assert_eq!(o, *r);
    }

    // 3. vm_snapshot: store index encode/decode reuse, disk snapshot into, and place_beside / make_room_*_into
    let idx = build_store_index(20);
    let mut notes_scratch = Vec::new();
    let bank_fast = encode_store_index_with_scratch(&idx, &mut notes_scratch).unwrap();
    let mut dirty_page = [0xEEu8; SNAPSHOT_STORE_INDEX_BYTES];
    encode_store_index_into(&idx, &mut dirty_page, &mut notes_scratch).unwrap();
    let bank_ref = encode_store_index(&idx).unwrap();
    assert_eq!(bank_fast, bank_ref);
    assert_eq!(dirty_page, bank_ref);

    let mut decoded_reuse = build_store_index(28);
    decode_store_index_into(&bank_fast, &mut decoded_reuse).unwrap();
    let decoded_ref = decode_store_index(&bank_fast).unwrap();
    assert_eq!(decoded_reuse, decoded_ref);

    let chunk_data = vec![0x5Au8; DISK_SNAPSHOT_ALIGN];
    let manifest = build_snapshot_manifest(&chunk_data);
    let mut snap_out = Vec::new();
    let mut offs_out = Vec::new();
    encode_disk_snapshot_into(&manifest, &[&chunk_data], &mut snap_out, &mut offs_out).unwrap();
    assert_eq!(
        snap_out,
        encode_disk_snapshot(&manifest, &[&chunk_data]).unwrap()
    );

    let mut idx_a = build_store_index(12);
    let mut idx_b = idx_a.clone();
    let cap = 64 * 1024 * 1024;
    let mut rem_a = Vec::new();
    let pos_a = idx_a.make_room_for_system_into(cap, 8 * 1024 * 1024, "base:win", true, &mut rem_a);
    let res_b = idx_b.make_room_for_system(cap, 8 * 1024 * 1024, "base:win", true);
    assert_eq!(pos_a.map(|p| (p, rem_a)), res_b);
    assert_eq!(idx_a, idx_b);

    let place = idx_a.place_beside(cap, 4 * 1024 * 1024, "app:tool-02");
    assert!(place.is_some());

    // 4. win_lifecycle: on_agent_reconnected_into exact parity + format_temp_disk_fatal_notice
    let mut ctrl_a = WindowsEnvController::new(EnvId(1));
    let mut ctrl_b = WindowsEnvController::new(EnvId(1));
    ctrl_a.on_agent_connected(SessionGen(1), AgentGen(1));
    ctrl_b.on_agent_connected(SessionGen(1), AgentGen(1));
    ctrl_a.on_desktop_ready(SessionGen(1), AgentGen(1), true);
    ctrl_b.on_desktop_ready(SessionGen(1), AgentGen(1), true);
    let p1 = WindowContinuityProof {
        hwnd: 0x1001,
        pid: 1001,
        process_create_time_100ns: 555,
        win_token_prop: 0xAA01,
    };
    let p2 = WindowContinuityProof {
        hwnd: 0x1002,
        pid: 1002,
        process_create_time_100ns: 666,
        win_token_prop: 0xAA02,
    };
    let _ = ctrl_a.map_window(WinRunId(1), SessionGen(1), p1);
    let _ = ctrl_a.map_window(WinRunId(2), SessionGen(1), p2);
    let _ = ctrl_b.map_window(WinRunId(1), SessionGen(1), p1);
    let _ = ctrl_b.map_window(WinRunId(2), SessionGen(1), p2);
    let mut sum_a = ReconcileSummary::default();
    ctrl_a.on_agent_reconnected_into(
        SessionGen(1),
        AgentGen(2),
        &[(WinRunId(1), p1)],
        &[],
        &mut sum_a,
    );
    let sum_b = ctrl_b.on_agent_reconnected(SessionGen(1), AgentGen(2), &[(WinRunId(1), p1)], &[]);
    assert_eq!(sum_a, sum_b);
    for reason in [
        CowRejectReason::BudgetExceeded,
        CowRejectReason::HostMemoryLow,
        CowRejectReason::AllocFailed,
        CowRejectReason::BackingReadFailed,
        CowRejectReason::InvalidRange,
    ] {
        let msg = format_temp_disk_fatal_notice("Shared Windows", reason);
        assert!(msg.starts_with("Shared Windows stopped: "));
    }

    // 5. cargo_graph: sorted/unsorted Lockfile::parse, BuildGraph::plan_into, cache_misses merge
    let (lock_src, pkgs, cfg) = build_cargo_fixture(24);
    let lock = Lockfile::parse(&lock_src).unwrap();
    let mut scratch = CargoPlanScratch::new();
    let g_ref = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut scratch).unwrap();
    let mut g_reuse = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut scratch).unwrap();
    g_reuse.plan_into(&lock, &pkgs, &cfg, &mut scratch).unwrap();
    assert_eq!(g_reuse, g_ref);

    let mut pkgs_mod = pkgs.clone();
    pkgs_mod[10].source_tree_sha256[0] ^= 0xFF;
    let g_mod = BuildGraph::plan_with_scratch(&lock, &pkgs_mod, &cfg, &mut scratch).unwrap();
    let mut misses_merge = Vec::new();
    g_mod.cache_misses_against_into(&g_ref, &mut misses_merge);
    let misses_ref: Vec<_> = (0..g_mod.wave_count())
        .flat_map(|w| g_mod.wave_slice(w).unwrap().iter().copied())
        .filter(|&uid| {
            g_ref
                .find_unit_by_key(&g_mod.unit(uid).unwrap().cache_key)
                .is_none()
        })
        .collect();
    assert_eq!(misses_merge, misses_ref);
    assert!(!misses_merge.is_empty());

    // 6. generated_app: undo_into exact parity with undo
    let mut reg_a = AppRegistry::new();
    let mut reg_b = AppRegistry::new();
    let mut eval = DummyEvaluator;
    let mut svc = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::default(),
        RecordedTelemetry::default(),
    );
    for reg in [&mut reg_a, &mut reg_b] {
        let c1 = reg
            .stage_candidate(
                CandidateSpec {
                    name: "counter",
                    title: "Counter",
                    code: "fn ui() { v1 }",
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut eval,
                &mut svc,
            )
            .unwrap();
        reg.commit_candidate(c1, |_, _, _| Ok(())).unwrap();
        let _ = reg.spawn_instance("counter", None, true).unwrap();
        let c2 = reg
            .stage_candidate(
                CandidateSpec {
                    name: "counter",
                    title: "Counter",
                    code: "fn ui() { v2_updated }",
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut eval,
                &mut svc,
            )
            .unwrap();
        reg.commit_candidate(c2, |_, _, _| Ok(())).unwrap();
    }
    let mut receipt_a = UndoReceipt {
        app_id: AppId(0),
        restored_revision: RevisionId(0),
        restored_code: String::from("dirty-old-code"),
        restored_state: AppStateSnapshot::new(99),
    };
    reg_a
        .undo_into("counter", |_, _, _| Ok(()), &mut receipt_a)
        .unwrap();
    let receipt_b = reg_b.undo("counter", |_, _, _| Ok(())).unwrap();
    assert_eq!(receipt_a.restored_revision, receipt_b.restored_revision);
    assert_eq!(receipt_a.restored_code, receipt_b.restored_code);
    assert_eq!(receipt_a.restored_state, receipt_b.restored_state);
}

#[test]
fn adversarial_probes_over_600_fail_closed() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut probes = 0usize;

    let host_snap = focus_host();
    let guest_snap = focus_guest();

    // 1. 120 hotkey adversarial probes (unmodified typing, reserved security override rejection, random dispatch)
    let mut broker = build_hotkey_broker(24);
    for i in 0..120usize {
        let r = lcg_next(&mut rng);
        match i % 4 {
            0 => {
                let owner = DesktopOwner::NativeRun {
                    app_id: String::from("bad"),
                    run_id: FocusRunId(999),
                };
                let req = AppHotkeyRequest {
                    binding_id: format!("bad_{i}"),
                    action_id: String::from("steal"),
                    chord: HotkeyChord::new(HotkeyModifiers::none(), "a").unwrap(),
                    intercept_in_guest: true,
                };
                assert!(broker.register_app_hotkey(owner, req).is_err());
            }
            1 => {
                let ov = UserHotkeyOverride {
                    stable_owner_key: String::from("native:bad"),
                    binding_id: String::from("x"),
                    chord: HotkeyChord::parse("ctrl+alt+delete").unwrap(),
                    intercept_in_guest: Some(true),
                };
                assert!(broker.set_user_override(ov).is_err());
            }
            2 => {
                let mods = HotkeyModifiers {
                    ctrl: (r & 1) != 0,
                    alt: (r & 2) != 0,
                    shift: (r & 4) != 0,
                    meta: (r & 8) != 0,
                };
                let _ = broker.dispatch_with(
                    mods,
                    if (r & 16) != 0 { "Z" } else { "f12" },
                    &guest_snap,
                    |s| s.id.len(),
                    |a| a.binding_id.len(),
                );
            }
            _ => {
                let mut custom = GlobalHotkeyBroker::new(vec![HotkeyBinding {
                    id: String::from("sys_mixed"),
                    chord: HotkeyChord {
                        mods: HotkeyModifiers {
                            ctrl: true,
                            alt: false,
                            shift: false,
                            meta: false,
                        },
                        key: String::from("K"),
                    },
                    action: HotkeyAction::Screenshot,
                    intercept_in_guest: true,
                }]);
                assert!(
                    custom
                        .dispatch(
                            HotkeyModifiers {
                                ctrl: true,
                                alt: false,
                                shift: false,
                                meta: false,
                            },
                            "k",
                            &host_snap,
                        )
                        .is_some()
                );
                custom.set_system_hotkeys(Vec::new());
                assert!(
                    custom
                        .dispatch(
                            HotkeyModifiers {
                                ctrl: true,
                                alt: false,
                                shift: false,
                                meta: false,
                            },
                            "k",
                            &host_snap,
                        )
                        .is_none()
                );
            }
        }
        probes += 1;
    }

    // 2. 120 app_catalog_policy corrupt CRNCAT01 + error formatting probes
    let mut err_buf = String::new();
    for i in 0..120usize {
        let mut cat = AppCatalog::new();
        let corrupt = format!(
            "CRNCAT01 v1 crc={:08x}\nGARBAGE_{i}\n",
            lcg_next(&mut rng) as u32
        );
        let outcome = decode_or_default(&mut cat, &corrupt);
        match outcome {
            CatalogRecoveryOutcome::ResetToDefault { reason } => {
                assert!(!reason.is_empty());
            }
            CatalogRecoveryOutcome::Recovered => panic!("corrupt CRNCAT01 must fail closed"),
        }
        let err = CatalogPolicyError::CorruptLedger("bad crc");
        write_catalog_policy_error_into(&err, &mut err_buf);
        assert_eq!(err_buf, "corrupt catalog ledger: bad crc");
        probes += 1;
    }

    // 3. 120 vm_snapshot corrupt bank bit-flip / truncation probes
    let valid_idx = build_store_index(18);
    let valid_bank = encode_store_index(&valid_idx).unwrap();
    let mut dst_idx = SnapshotStoreIndex::default();
    for i in 0..120usize {
        if i % 3 == 0 {
            let trunc_len = (lcg_next(&mut rng) as usize) % valid_bank.len();
            assert!(decode_store_index_into(&valid_bank[..trunc_len], &mut dst_idx).is_err());
        } else {
            let mut corrupted = valid_bank;
            let bit_pos = (lcg_next(&mut rng) as usize) % corrupted.len();
            corrupted[bit_pos] ^= 1 << ((i & 7) as u8);
            assert!(decode_store_index_into(&corrupted, &mut dst_idx).is_err());
        }
        probes += 1;
    }

    // 4. 100 win_lifecycle reconnect spoofing / cross-session isolation probes
    let mut summary = ReconcileSummary::default();
    for i in 0..100usize {
        let mut ctrl = WindowsEnvController::new(EnvId(i as u64 + 1));
        ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
        ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true);
        let p = WindowContinuityProof {
            hwnd: 0x2000 + i as u64,
            pid: 500 + i as u32,
            process_create_time_100ns: 1000,
            win_token_prop: 0xBEEF_0000 + i as u64,
        };
        let old_id = ctrl.map_window(WinRunId(1), SessionGen(1), p);
        if i % 2 == 0 {
            ctrl.on_agent_reconnected_into(
                SessionGen(1),
                AgentGen(2),
                &[(WinRunId(1), p), (WinRunId(2), p)],
                &[],
                &mut summary,
            );
            assert!(summary.survived_host_ids.is_empty());
            assert_eq!(summary.retired_host_ids, [old_id]);
            assert_eq!(summary.fresh_host_ids.len(), 2);
        } else {
            ctrl.on_agent_reconnected_into(
                SessionGen(2),
                AgentGen(2),
                &[(WinRunId(1), p)],
                &[],
                &mut summary,
            );
            assert!(summary.survived_host_ids.is_empty());
            assert_eq!(summary.retired_host_ids, [old_id]);
            assert_eq!(summary.fresh_host_ids.len(), 1);
        }
        probes += 1;
    }

    // 5. 100 cargo_graph lockfile duplicate (sorted & unsorted) & ordering probes
    for i in 0..100usize {
        match i % 3 {
            0 => {
                let dup = "version = 3\n[[package]]\nname = \"a\"\nversion = \"0.1.0\"\n[[package]]\nname = \"a\"\nversion = \"0.1.0\"\n";
                assert!(Lockfile::parse(dup).is_err());
            }
            1 => {
                let dup = "version = 3\n[[package]]\nname = \"z\"\nversion = \"0.1.0\"\n[[package]]\nname = \"a\"\nversion = \"0.1.0\"\n[[package]]\nname = \"z\"\nversion = \"0.1.0\"\n";
                assert!(Lockfile::parse(dup).is_err());
            }
            _ => {
                let unsorted = format!(
                    "version = 3\n[[package]]\nname = \"z_{i}\"\nversion = \"0.1.0\"\n[[package]]\nname = \"a_{i}\"\nversion = \"0.1.0\"\n"
                );
                let lf = Lockfile::parse(&unsorted).unwrap();
                assert_eq!(lf.packages()[0].name, format!("a_{i}"));
                assert_eq!(lf.packages()[1].name, format!("z_{i}"));
            }
        }
        probes += 1;
    }

    // 6. 60 generated_app fail-closed undo probes
    let mut reg = AppRegistry::new();
    let mut receipt = UndoReceipt {
        app_id: AppId(0),
        restored_revision: RevisionId(0),
        restored_code: String::new(),
        restored_state: AppStateSnapshot::new(0),
    };
    for i in 0..60usize {
        let missing = format!("missing_{i}");
        assert!(
            reg.undo_into(&missing, |_, _, _| Ok(()), &mut receipt)
                .is_err()
        );
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, got {probes}");
}

#[test]
fn steady_state_hot_loop_zero_alloc_canary_verified() {
    // Hardened 64B Box allocation canary (wrapping the Box itself in black_box).
    let (canary_byte, c_calls, c_bytes, _) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        black_box(bx[0])
    });
    assert_eq!(canary_byte, 0xA5);
    assert!(
        c_calls >= 1 && c_bytes >= 64,
        "allocation canary failed: calls={c_calls} bytes={c_bytes}"
    );

    // Pre-warm reusable buffers across ALL 6 modules.
    let broker = build_hotkey_broker(24);
    let mut hk_snap = Vec::new();
    let mut hk_conf = Vec::new();
    broker.snapshot_into(&mut hk_snap);
    broker.conflicts_into(&mut hk_conf);

    let mut cat = AppCatalog::new();
    let g_id = ContainerGroupId::new("Personal").unwrap();
    cat.upsert_group(
        ContainerGroup::new(g_id.clone(), RuntimeKind::LinuxContainer, true, 8).unwrap(),
    )
    .unwrap();
    cat.upsert_discovered(AppDescriptorInput {
        app_id: String::from("aur:editor"),
        origin: AppOrigin::LinuxAurPackage,
        title: String::from("Editor"),
        version: None,
        exec_spec: String::from("/bin/editor"),
        args: Vec::new(),
        workdir: None,
        icon_path: None,
        default_show_in_launcher: true,
    })
    .unwrap();
    let ed_id = CanonicalAppId::new("aur:editor").unwrap();
    cat.set_app_placement(&ed_id, ContainerPlacement::NamedGroup(g_id.clone()))
        .unwrap();
    cat.set_boot_autostart(&ed_id, true).unwrap();
    let mut cat_err_buf = String::with_capacity(128);
    let mut cat_auto_refs = Vec::with_capacity(16);
    let sample_err = CatalogPolicyError::GroupWindowLimitReached {
        group_id: g_id,
        limit: 8,
    };

    let store_idx = build_store_index(20);
    let mut notes_scratch = Vec::with_capacity(2048);
    let mut bank_buf = [0u8; SNAPSHOT_STORE_INDEX_BYTES];
    encode_store_index_into(&store_idx, &mut bank_buf, &mut notes_scratch).unwrap();
    let mut decoded_idx = SnapshotStoreIndex::default();
    decode_store_index_into(&bank_buf, &mut decoded_idx).unwrap();
    let chunk_data = vec![0x33u8; DISK_SNAPSHOT_ALIGN];
    let manifest = build_snapshot_manifest(&chunk_data);
    let mut disk_snap_buf = Vec::with_capacity(DISK_SNAPSHOT_ALIGN * 4);
    let mut disk_offs_buf = Vec::with_capacity(8);
    encode_disk_snapshot_into(
        &manifest,
        &[&chunk_data],
        &mut disk_snap_buf,
        &mut disk_offs_buf,
    )
    .unwrap();

    let mut win_ctrl = WindowsEnvController::new(EnvId(1));
    win_ctrl.on_agent_connected(SessionGen(1), AgentGen(1));
    win_ctrl.on_desktop_ready(SessionGen(1), AgentGen(1), true);
    let live_wins = [
        (
            WinRunId(1),
            WindowContinuityProof {
                hwnd: 0x3001,
                pid: 100,
                process_create_time_100ns: 11,
                win_token_prop: 0x1001,
            },
        ),
        (
            WinRunId(2),
            WindowContinuityProof {
                hwnd: 0x3002,
                pid: 200,
                process_create_time_100ns: 22,
                win_token_prop: 0x1002,
            },
        ),
    ];
    let mut win_summary = ReconcileSummary::default();
    win_ctrl.on_agent_reconnected_into(
        SessionGen(1),
        AgentGen(2),
        &live_wins,
        &[],
        &mut win_summary,
    );
    win_ctrl.on_agent_reconnected_into(
        SessionGen(1),
        AgentGen(3),
        &live_wins,
        &[],
        &mut win_summary,
    );

    let (lock_src, pkgs, cfg) = build_cargo_fixture(12);
    let lock = Lockfile::parse(&lock_src).unwrap();
    let mut plan_scratch = CargoPlanScratch::new();
    let mut graph = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut plan_scratch).unwrap();
    let prev_graph = graph.clone();
    let mut misses_buf = Vec::with_capacity(32);
    graph
        .plan_into(&lock, &pkgs, &cfg, &mut plan_scratch)
        .unwrap();
    graph.cache_misses_against_into(&prev_graph, &mut misses_buf);

    let mut gen_reg = AppRegistry::new();
    let mut eval = DummyEvaluator;
    let mut svc = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::default(),
        RecordedTelemetry::default(),
    );
    let c1 = gen_reg
        .stage_candidate(
            CandidateSpec {
                name: "calc",
                title: "Calc",
                code: "fn ui() { rev1_body }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap();
    gen_reg.commit_candidate(c1, |_, _, _| Ok(())).unwrap();
    let _ = gen_reg.spawn_instance("calc", None, true).unwrap();
    let c2 = gen_reg
        .stage_candidate(
            CandidateSpec {
                name: "calc",
                title: "Calc",
                code: "fn ui() { rev2_body }",
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap();
    gen_reg.commit_candidate(c2, |_, _, _| Ok(())).unwrap();
    let mut undo_receipt = UndoReceipt {
        app_id: AppId(0),
        restored_revision: RevisionId(0),
        restored_code: String::with_capacity(64),
        restored_state: AppStateSnapshot::new(1),
    };
    gen_reg
        .undo_into("calc", |_, _, _| Ok(()), &mut undo_receipt)
        .unwrap();
    gen_reg
        .undo_into("calc", |_, _, _| Ok(()), &mut undo_receipt)
        .unwrap();

    let host_snap = focus_host();
    let ctrl_mods = HotkeyModifiers {
        ctrl: true,
        alt: false,
        shift: false,
        meta: false,
    };

    let (checksum, allocs, bytes, reallocs) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..200u64 {
            // 1. Hotkeys dispatch (miss + hit) + snapshot_into + conflicts_into
            let m = broker.dispatch_with(HotkeyModifiers::none(), "e", &host_snap, |_| 1, |_| 2);
            let h = broker.dispatch_with(ctrl_mods, "a", &host_snap, |_| 1, |a| a.id.0);
            broker.snapshot_into(&mut hk_snap);
            broker.conflicts_into(&mut hk_conf);
            acc = acc.wrapping_add(
                m.unwrap_or(0) + h.unwrap_or(0) + hk_snap.len() as u64 + hk_conf.len() as u64,
            );

            // 2. App catalog error format + autostart + plan_launch_ref
            write_catalog_policy_error_into(&sample_err, &mut cat_err_buf);
            cat.boot_autostart_queue_into(&mut cat_auto_refs);
            let plan = cat.plan_launch_ref("aur:editor", true).unwrap();
            acc = acc.wrapping_add(
                cat_err_buf.len() as u64
                    + cat_auto_refs.len() as u64
                    + u64::from(matches!(plan, LaunchPlanRef::SpawnContainerAndApp { .. })),
            );

            // 3. VM snapshot store index encode/decode + disk snapshot into + can_prepare
            encode_store_index_into(&store_idx, &mut bank_buf, &mut notes_scratch).unwrap();
            decode_store_index_into(&bank_buf, &mut decoded_idx).unwrap();
            encode_disk_snapshot_into(
                &manifest,
                &[&chunk_data],
                &mut disk_snap_buf,
                &mut disk_offs_buf,
            )
            .unwrap();
            acc = acc.wrapping_add(
                decoded_idx.slots.len() as u64
                    + disk_snap_buf.len() as u64
                    + u64::from(decoded_idx.can_prepare(64 * 1024 * 1024, "app:tool-05", 1)),
            );

            // 4. Win lifecycle reconnect reconciliation
            win_ctrl.on_agent_reconnected_into(
                SessionGen(1),
                AgentGen(10 + i),
                &live_wins,
                &[],
                &mut win_summary,
            );
            acc = acc.wrapping_add(win_summary.survived_host_ids.len() as u64);

            // 5. Cargo graph plan_into + cache_misses_against_into
            graph
                .plan_into(&lock, &pkgs, &cfg, &mut plan_scratch)
                .unwrap();
            graph.cache_misses_against_into(&prev_graph, &mut misses_buf);
            acc = acc.wrapping_add(graph.units().len() as u64 + misses_buf.len() as u64);

            // 6. Generated app undo_into (swapping rev1 <-> rev2 cleanly)
            gen_reg
                .undo_into("calc", |_, _, _| Ok(()), &mut undo_receipt)
                .unwrap();
            acc = acc.wrapping_add(undo_receipt.restored_code.len() as u64);
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes, reallocs),
        (0, 0, 0),
        "steady-state hot loop across all 6 modules must perform 0 heap allocations"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    let scale = if cfg!(debug_assertions) { 1usize } else { 40 };

    fn run_abab(
        iters: usize,
        name: &str,
        mut base_fn: impl FnMut(usize) -> u64,
        mut opt_fn: impl FnMut(usize) -> u64,
    ) {
        let mut base_times = [0u128; 4];
        let mut opt_times = [0u128; 4];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
        let _ = black_box(base_fn((iters / 10).max(1)));
        let _ = black_box(opt_fn((iters / 10).max(1)));
        for round in 0..4 {
            let t0 = Instant::now();
            base_sum = black_box(base_fn(iters));
            base_times[round] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            opt_sum = black_box(opt_fn(iters));
            opt_times[round] = t1.elapsed().as_nanos();
        }
        assert_eq!(base_sum, opt_sum, "checksum mismatch in benchmark {name}");
        assert_ne!(base_sum, 0, "zero checksum in benchmark {name}");
        base_times.sort_unstable();
        opt_times.sort_unstable();
        let base_med = ((base_times[1] + base_times[2]) / 2).max(1);
        let opt_med = ((opt_times[1] + opt_times[2]) / 2).max(1);
        let speedup = (base_med as f64) / (opt_med as f64);
        println!(
            "ABAB {name}: baseline_ns={base_med} opt_ns={opt_med} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. Hotkeys typing + hit dispatch: linear 3-loop scan baseline vs O(1) mask + sorted hash index
    let broker = build_hotkey_broker(48);
    let host_snap = focus_host();
    let snap_entries = broker.snapshot();
    let typing_keys = ["a", "e", "t", "n", "s", "r", "i", "o", "space", "enter"];
    let ctrl_mods = HotkeyModifiers {
        ctrl: true,
        alt: false,
        shift: false,
        meta: false,
    };
    run_abab(
        2000 * scale,
        "hotkeys_dispatch_48_mixed",
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let (mods, key) = if (i & 7) == 0 {
                    (ctrl_mods, typing_keys[i & 7])
                } else {
                    (HotkeyModifiers::none(), typing_keys[i % typing_keys.len()])
                };
                let hit = snap_entries
                    .iter()
                    .find(|e| e.active && e.chord.matches(mods, key))
                    .map_or(0u64, |e| e.binding_id.len() as u64);
                sum = sum.wrapping_add(hit + 1);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let (mods, key) = if (i & 7) == 0 {
                    (ctrl_mods, typing_keys[i & 7])
                } else {
                    (HotkeyModifiers::none(), typing_keys[i % typing_keys.len()])
                };
                let hit = broker
                    .dispatch_with(
                        mods,
                        key,
                        &host_snap,
                        |s| s.id.len() as u64,
                        |a| a.binding_id.len() as u64,
                    )
                    .unwrap_or(0);
                sum = sum.wrapping_add(hit + 1);
            }
            sum
        },
    );

    // 2. Hotkeys snapshot_into reuse vs fresh snapshot() allocation
    let mut hk_reuse = Vec::new();
    broker.snapshot_into(&mut hk_reuse);
    run_abab(
        40 * scale,
        "hotkeys_snapshot_into_48",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let v = broker.snapshot();
                sum = sum.wrapping_add(v.len() as u64 + v[0].binding_id.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                broker.snapshot_into(&mut hk_reuse);
                sum = sum.wrapping_add(hk_reuse.len() as u64 + hk_reuse[0].binding_id.len() as u64);
            }
            sum
        },
    );

    // 3. app_catalog_policy error formatting: format!("{err}") vs write_catalog_policy_error_into
    let err = CatalogPolicyError::GroupWindowLimitReached {
        group_id: ContainerGroupId::new("Personal").unwrap(),
        limit: 8,
    };
    let mut err_buf = String::with_capacity(128);
    run_abab(
        1000 * scale,
        "catalog_policy_error_fmt",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let s = format!("{}", black_box(&err));
                sum = sum.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                write_catalog_policy_error_into(black_box(&err), &mut err_buf);
                sum = sum.wrapping_add(err_buf.len() as u64 + u64::from(err_buf.as_bytes()[0]));
            }
            sum
        },
    );

    // 4. vm_snapshot store index encode + decode: fresh alloc vs encode_store_index_into + decode_store_index_into
    #[repr(align(16))]
    struct AlignedPage([u8; SNAPSHOT_STORE_INDEX_BYTES]);
    let idx = build_store_index(20);
    let mut notes_scratch = Vec::with_capacity(2048);
    let mut bank_buf = AlignedPage([0u8; SNAPSHOT_STORE_INDEX_BYTES]);
    let mut decoded_reuse = SnapshotStoreIndex::default();
    encode_store_index_into(&idx, &mut bank_buf.0, &mut notes_scratch).unwrap();
    decode_store_index_into(&bank_buf.0, &mut decoded_reuse).unwrap();
    run_abab(
        30 * scale,
        "vm_snapshot_store_idx_roundtrip",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let bank = encode_store_index(black_box(&idx)).unwrap();
                let dec = decode_store_index(&bank).unwrap();
                sum = sum.wrapping_add(dec.slots.len() as u64 + dec.notes.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                encode_store_index_into(black_box(&idx), &mut bank_buf.0, &mut notes_scratch)
                    .unwrap();
                decode_store_index_into(&bank_buf.0, &mut decoded_reuse).unwrap();
                sum = sum.wrapping_add(
                    decoded_reuse.slots.len() as u64 + decoded_reuse.notes.len() as u64,
                );
            }
            sum
        },
    );

    // 4a. vm_snapshot decode-only: fresh SnapshotStoreIndex vs decode_store_index_into reuse
    let fixed_bank = bank_buf.0;
    run_abab(
        40 * scale,
        "vm_snapshot_decode_into_20",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let dec = decode_store_index(black_box(&fixed_bank)).unwrap();
                sum = sum.wrapping_add(dec.slots.len() as u64 + dec.notes.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                decode_store_index_into(black_box(&fixed_bank), &mut decoded_reuse).unwrap();
                sum = sum.wrapping_add(
                    decoded_reuse.slots.len() as u64 + decoded_reuse.notes.len() as u64,
                );
            }
            sum
        },
    );

    // 4b. vm_snapshot disk snapshot encode: fresh Vec allocs vs encode_disk_snapshot_into reuse
    let chunk_bench = vec![0x77u8; DISK_SNAPSHOT_ALIGN];
    let manifest_bench = build_snapshot_manifest(&chunk_bench);
    let mut disk_out = Vec::with_capacity(DISK_SNAPSHOT_ALIGN * 4);
    let mut disk_offs = Vec::with_capacity(4);
    encode_disk_snapshot_into(
        &manifest_bench,
        &[&chunk_bench],
        &mut disk_out,
        &mut disk_offs,
    )
    .unwrap();
    run_abab(
        40 * scale,
        "vm_snapshot_disk_encode_into",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let buf = encode_disk_snapshot(&manifest_bench, &[&chunk_bench]).unwrap();
                sum = sum.wrapping_add(buf.len() as u64 + u64::from(buf[0]));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                encode_disk_snapshot_into(
                    &manifest_bench,
                    &[&chunk_bench],
                    &mut disk_out,
                    &mut disk_offs,
                )
                .unwrap();
                sum = sum.wrapping_add(disk_out.len() as u64 + u64::from(disk_out[0]));
            }
            sum
        },
    );

    // 5. win_lifecycle reconnect reconciliation: allocating vs on_agent_reconnected_into
    let live_wins: Vec<(WinRunId, WindowContinuityProof)> = (0..16u32)
        .map(|i| {
            (
                WinRunId(u64::from(i + 1)),
                WindowContinuityProof {
                    hwnd: 0x4000 + u64::from(i),
                    pid: 1000 + i,
                    process_create_time_100ns: 9999,
                    win_token_prop: 0x5000 + u64::from(i),
                },
            )
        })
        .collect();
    let mut c_base = WindowsEnvController::new(EnvId(1));
    let mut c_opt = WindowsEnvController::new(EnvId(1));
    for c in [&mut c_base, &mut c_opt] {
        c.on_agent_connected(SessionGen(1), AgentGen(1));
        c.on_desktop_ready(SessionGen(1), AgentGen(1), true);
        let _ = c.on_agent_reconnected(SessionGen(1), AgentGen(2), &live_wins, &[]);
    }
    let mut sum_reuse = ReconcileSummary::default();
    c_opt.on_agent_reconnected_into(SessionGen(1), AgentGen(3), &live_wins, &[], &mut sum_reuse);
    run_abab(
        200 * scale,
        "win_lifecycle_reconnect_16",
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let s = c_base.on_agent_reconnected(
                    SessionGen(1),
                    AgentGen(10 + i as u64),
                    &live_wins,
                    &[],
                );
                sum = sum.wrapping_add(s.survived_host_ids.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                c_opt.on_agent_reconnected_into(
                    SessionGen(1),
                    AgentGen(10 + i as u64),
                    &live_wins,
                    &[],
                    &mut sum_reuse,
                );
                sum = sum.wrapping_add(sum_reuse.survived_host_ids.len() as u64);
            }
            sum
        },
    );

    // 6. cargo_graph BuildGraph::plan_into vs BuildGraph::plan_with_scratch (32 crates)
    let (lock_src, pkgs, cfg) = build_cargo_fixture(32);
    let lock = Lockfile::parse(&lock_src).unwrap();
    let mut scratch_base = CargoPlanScratch::new();
    let mut scratch_opt = CargoPlanScratch::new();
    let _ = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut scratch_base).unwrap();
    let mut g_reuse = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut scratch_opt).unwrap();
    g_reuse
        .plan_into(&lock, &pkgs, &cfg, &mut scratch_opt)
        .unwrap();
    run_abab(
        10 * scale,
        "cargo_graph_plan_into_32",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let g =
                    BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut scratch_base).unwrap();
                sum = sum.wrapping_add(g.units().len() as u64 + g.wave_count() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                g_reuse
                    .plan_into(&lock, &pkgs, &cfg, &mut scratch_opt)
                    .unwrap();
                sum = sum.wrapping_add(g_reuse.units().len() as u64 + g_reuse.wave_count() as u64);
            }
            sum
        },
    );

    // 6b. cargo_graph cache_misses_against_into: O(N log M) per-unit binary search vs O(N + M) sorted key merge
    let (lock_64, pkgs_64, cfg_64) = build_cargo_fixture(64);
    let lf_64 = Lockfile::parse(&lock_64).unwrap();
    let g_prev =
        BuildGraph::plan_with_scratch(&lf_64, &pkgs_64, &cfg_64, &mut scratch_opt).unwrap();
    let mut pkgs_64_mod = pkgs_64.clone();
    pkgs_64_mod[32].source_tree_sha256[0] ^= 0x55;
    let g_next =
        BuildGraph::plan_with_scratch(&lf_64, &pkgs_64_mod, &cfg_64, &mut scratch_opt).unwrap();
    let mut misses_base = Vec::with_capacity(64);
    let mut misses_opt = Vec::with_capacity(64);
    run_abab(
        500 * scale,
        "cargo_graph_cache_misses_64",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                misses_base.clear();
                for w in 0..g_next.wave_count() {
                    for &uid in g_next.wave_slice(w).unwrap() {
                        if g_prev
                            .find_unit_by_key(&g_next.unit(uid).unwrap().cache_key)
                            .is_none()
                        {
                            misses_base.push(uid);
                        }
                    }
                }
                sum = sum.wrapping_add(misses_base.len() as u64 + u64::from(misses_base[0].0));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                g_next.cache_misses_against_into(&g_prev, &mut misses_opt);
                sum = sum.wrapping_add(misses_opt.len() as u64 + u64::from(misses_opt[0].0));
            }
            sum
        },
    );

    // 7. generated_app undo_into vs undo
    let mut reg_base = AppRegistry::new();
    let mut reg_opt = AppRegistry::new();
    let mut eval = DummyEvaluator;
    let mut svc = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::default(),
        RecordedTelemetry::default(),
    );
    let long_code_1 = format!("fn ui() {{ /* {} */ }}", "a".repeat(256));
    let long_code_2 = format!("fn ui() {{ /* {} */ }}", "b".repeat(256));
    for reg in [&mut reg_base, &mut reg_opt] {
        let c1 = reg
            .stage_candidate(
                CandidateSpec {
                    name: "dash",
                    title: "Dash",
                    code: &long_code_1,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut eval,
                &mut svc,
            )
            .unwrap();
        reg.commit_candidate(c1, |_, _, _| Ok(())).unwrap();
        let _ = reg.spawn_instance("dash", None, true).unwrap();
        let c2 = reg
            .stage_candidate(
                CandidateSpec {
                    name: "dash",
                    title: "Dash",
                    code: &long_code_2,
                    schema_version: 1,
                    rights: AppRights::standard_ui(),
                    interaction: PreviewInteraction::Passive,
                },
                &mut eval,
                &mut svc,
            )
            .unwrap();
        reg.commit_candidate(c2, |_, _, _| Ok(())).unwrap();
    }
    let mut receipt_reuse = UndoReceipt {
        app_id: AppId(0),
        restored_revision: RevisionId(0),
        restored_code: String::with_capacity(512),
        restored_state: AppStateSnapshot::new(1),
    };
    reg_opt
        .undo_into("dash", |_, _, _| Ok(()), &mut receipt_reuse)
        .unwrap();
    reg_opt
        .undo_into("dash", |_, _, _| Ok(()), &mut receipt_reuse)
        .unwrap();
    run_abab(
        400 * scale,
        "generated_app_undo_into",
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let r = reg_base.undo("dash", |_, _, _| Ok(())).unwrap();
                sum = sum.wrapping_add(r.restored_code.len() as u64 + r.restored_revision.0);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                reg_opt
                    .undo_into("dash", |_, _, _| Ok(()), &mut receipt_reuse)
                    .unwrap();
                sum = sum.wrapping_add(
                    receipt_reuse.restored_code.len() as u64 + receipt_reuse.restored_revision.0,
                );
            }
            sum
        },
    );
}
