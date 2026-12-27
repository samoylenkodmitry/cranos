use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::ddc_bootstrap::{
    BootstrapChainLink, BootstrapChainStage, DdcCertificateLedger, DdcCorpusCase, DdcRunArtifact,
    DdcSeedToolchain, DdcStageOutput, MinimalSeedSpec, SeedIsaSubset, audit_bootstrap_chain,
    audit_minimal_seed, build_minimal_static_seed_elf, compute_seed_transcript_hash,
    run_selftest as ddc_run_selftest, sha256_bytes, verify_ddc_proof,
};
use cranos_runtime::elf;
use cranos_runtime::focus_contract::{FocusSnapshot, RunId};
use cranos_runtime::gpu_protocol::{Frame, FrameHeader, Opcode, ServiceBackingRegions, WireStatus};
use cranos_runtime::gpu_service::{
    BLOB_PAGE_SIZE, BlobCacheMode, BlobMapping, ClientGrant, ShmWindow, VIRTIO_GPU_CAPSET_VENUS,
};
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers, default_hotkeys};
use cranos_runtime::npt_plan::{NptDiff, NptPlan, PAGE_4K};
use cranos_runtime::pci_passthrough::{BarMapping, PciAddress};
use cranos_runtime::s3_device_policy::{
    DeviceClass, DeviceNodeId, DevicePowerState, S3HistoryRing, S3RegressionThresholds,
    S3ResumeTrace, S3TargetProfile, S3WakeSecurity, SuspendDag, WakePolicy, WakeSource,
    compare_s3_traces, evaluate_s3_resume, evaluate_s3_resume_summary,
    run_selftest as s3_run_selftest,
};
use cranos_runtime::service_supervisor::{
    DependencyEdge, RestartPolicy, ServiceDag, ServiceId, ServiceSpec, ServiceSupervisor,
    ServiceTier, SupervisorAction, SupervisorPolicyOverlay, canonical_cranos_services,
    run_selftest as supervisor_run_selftest,
};
use cranos_runtime::system_tray::{
    AppHotkeyRequest, GlobalHotkeyBroker, HotkeyOwner, UserHotkeyOverride,
};
use cranos_runtime::venus_bridge::{
    CTRL_HDR_BYTES, DisplayScanoutReady, VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, VenusBridge,
};

struct CountingAllocator;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01B3);
    }
    h
}

fn build_test_ddc_ledger() -> DdcCertificateLedger {
    let stage0_src = b"; cranos stage0 hex0 seed\nxor eax, eax\nret\n";
    let stage0_transcript = b"hex0-pass-1 -> static-elf64-x86_64";
    let stage0_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let stage0_src_sha = sha256_bytes(stage0_src);
    let stage0_bin_sha = sha256_bytes(&stage0_elf);
    let stage0_tx_sha = compute_seed_transcript_hash(
        stage0_src_sha,
        stage0_bin_sha,
        SeedIsaSubset::Hex0Minimal,
        stage0_transcript,
    );
    let spec = MinimalSeedSpec {
        seed_name: String::from("cranos-stage0-hex0"),
        origin_lineage: String::from("cleanroom-stage0"),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        source_sha256: stage0_src_sha,
        expected_binary_sha256: stage0_bin_sha,
        transcript_sha256: stage0_tx_sha,
        binary_bytes: stage0_elf,
    };
    let seed_audit = audit_minimal_seed(&spec, stage0_transcript).expect("seed audit");
    let s_a = sha256_bytes(b"source-closure-s_A");
    let seed_t_sha = sha256_bytes(b"seed-trusted-compiler");
    let seed_u_sha = sha256_bytes(b"seed-untrusted-compiler");
    let c_t_sha = sha256_bytes(b"stage1-t");
    let c_u_sha = sha256_bytes(b"stage1-u");
    let c2_bytes = b"CONVERGED-STAGE2-ELF";
    let c2_sha = sha256_bytes(c2_bytes);
    let corpus = vec![DdcCorpusCase {
        name: String::from("hello_elf"),
        input_sha256: sha256_bytes(b"fn main() {}"),
        output_sha256: sha256_bytes(b"hello_out"),
    }];
    let run = DdcRunArtifact {
        source_tree_sha256: s_a,
        seed_trusted: DdcSeedToolchain {
            name: String::from("cranos-stage0-cleanroom"),
            origin_lineage: String::from("cleanroom-stage0"),
            compiler_sha256: seed_t_sha,
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        seed_untrusted: DdcSeedToolchain {
            name: String::from("host-rustc-candidate"),
            origin_lineage: String::from("upstream-llvm-rustc"),
            compiler_sha256: seed_u_sha,
            target_triple: String::from("x86_64-unknown-cranos"),
        },
        stage1_trusted: DdcStageOutput {
            parent_compiler_sha256: seed_t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_t_sha,
            compiler_size_bytes: 1_000_000,
            binary_sample: b"c_t".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage1_untrusted: DdcStageOutput {
            parent_compiler_sha256: seed_u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_u_sha,
            compiler_size_bytes: 950_000,
            binary_sample: b"c_u".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_trusted: DdcStageOutput {
            parent_compiler_sha256: c_t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c2_sha,
            compiler_size_bytes: 1_048_576,
            binary_sample: c2_bytes.to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_untrusted: DdcStageOutput {
            parent_compiler_sha256: c_u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c2_sha,
            compiler_size_bytes: 1_048_576,
            binary_sample: c2_bytes.to_vec(),
            corpus_cases: corpus,
        },
    };
    let verdict = verify_ddc_proof(&run).expect("clean ddc");
    let links = [
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("stage0"),
            parent_compiler_sha256: seed_audit.transcript_sha256,
            source_sha256: seed_audit.source_sha256,
            output_compiler_sha256: seed_audit.binary_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("stage1"),
            parent_compiler_sha256: seed_audit.binary_sha256,
            source_sha256: sha256_bytes(b"s1"),
            output_compiler_sha256: seed_t_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("stage2"),
            parent_compiler_sha256: seed_t_sha,
            source_sha256: s_a,
            output_compiler_sha256: c2_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("prod"),
            parent_compiler_sha256: c2_sha,
            source_sha256: s_a,
            output_compiler_sha256: sha256_bytes(b"prod"),
        },
    ];
    let chain = audit_bootstrap_chain(&seed_audit, &verdict, &links).expect("chain");
    let mut ledger = DdcCertificateLedger::new();
    let cert_ref = ledger
        .record_verified_ref(1_234_567, &run, &verdict, &chain)
        .expect("record_verified_ref");
    assert_eq!(cert_ref.cert_seq, 1);
    ledger
}

fn baseline_ddc_status_json(
    ledger: &DdcCertificateLedger,
    selftest_runs: u64,
    last_selftest: Option<&cranos_runtime::ddc_bootstrap::DdcSelftestReport>,
) -> String {
    use core::fmt::Write as _;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"ok\":true,\"format_magic\":\"CRNDDC01\",\"format_version\":1,\"max_stage0_seed_bytes\":65536,\"ledger_capacity\":64,\"ledger_generation\":{},\"certificates_stored\":{},\"total_recorded\":{},\"selftest_runs\":{},\"latest_certificate\":",
        ledger.generation(),
        ledger.certificates().len(),
        ledger.total_recorded(),
        selftest_runs,
    );
    match ledger.latest() {
        Some(c) => {
            let hex32 = |h: &[u8; 32]| {
                let mut s = String::with_capacity(64);
                for b in h {
                    let _ = write!(s, "{b:02x}");
                }
                s
            };
            let _ = write!(
                out,
                "{{\"cert_seq\":{},\"timestamp_ns\":{},\"seed_trusted\":\"{}\",\"seed_untrusted\":\"{}\",\"stage1_diverged\":{},\"converged_compiler_sha256\":\"{}\",\"production_compiler_sha256\":\"{}\",\"proof_digest\":\"{}\",\"chain_digest\":\"{}\"}}",
                c.cert_seq,
                c.timestamp_ns,
                c.seed_trusted_name,
                c.seed_untrusted_name,
                c.stage1_diverged,
                hex32(&c.converged_compiler_sha256),
                hex32(&c.production_compiler_sha256),
                hex32(&c.proof_digest),
                hex32(&c.chain_digest),
            );
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"last_selftest\":");
    match last_selftest {
        Some(r) => {
            let mut h = String::with_capacity(64);
            for b in &r.converged_compiler_sha256 {
                let _ = write!(h, "{b:02x}");
            }
            let _ = write!(
                out,
                "{{\"ok\":{},\"checks_passed\":{},\"stage0_seed_bytes\":{},\"clean_ddc_verified\":{},\"trojan_detected\":{},\"chain_audited\":{},\"ledger_crc_verified\":{},\"converged_compiler_sha256\":\"{}\",\"error\":null}}",
                r.ok,
                r.checks_passed,
                r.stage0_seed_bytes,
                r.clean_ddc_verified,
                r.trojan_detected,
                r.chain_audited,
                r.ledger_crc_verified,
                h,
            );
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
    out
}

fn make_test_bridge() -> VenusBridge {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x1_0000_0000,
        service_ram_bytes: 256 << 20,
        gpu_bar1: None,
    };
    VenusBridge::new(regions, 4).expect("bridge")
}

fn feed_service_frame(
    bridge: &mut VenusBridge,
    opcode: Opcode,
    status: WireStatus,
    cgen: u32,
    seq: u64,
    payload: &[u8],
) {
    let frame = Frame {
        header: FrameHeader {
            opcode,
            status_or_flags: status as u32,
            client_generation: cgen,
            seq,
            payload_len: payload.len() as u32,
        },
        payload: payload.to_vec(),
    };
    let wire = frame.encode().expect("encode frame");
    bridge.push_service_rx(&wire).expect("feed frame");
}

#[test]
fn parity_all_seven_runtime_modules() {
    // 1. elf.rs: validate_summary vs parse & exact diagnostic strings
    let good_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let parsed = elf::parse(&good_elf).expect("parse good elf");
    let summary = elf::validate_summary(&good_elf).expect("summary good elf");
    assert_eq!(summary.entry, parsed.entry);
    assert_eq!(summary.dynamic, parsed.dynamic);
    assert_eq!(summary.load_segment_count, parsed.segments.len());

    let mut bad_type = good_elf.clone();
    bad_type[16..18].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_type).unwrap_err(),
        "unsupported ELF e_type=1 (want ET_EXEC/ET_DYN)"
    );
    let mut bad_mach = good_elf.clone();
    bad_mach[18..20].copy_from_slice(&183u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_mach).unwrap_err(),
        "unsupported ELF e_machine=183 (want EM_X86_64)"
    );
    let mut bad_ph = good_elf.clone();
    bad_ph[56..58].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_ph).unwrap_err(),
        "invalid program header table (phnum=0 phentsize=56)"
    );
    let mut bad_wx = good_elf.clone();
    bad_wx[68..72].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_wx).unwrap_err(),
        "PT_LOAD[0] violates W^X (both PF_W and PF_X set)"
    );
    let mut bad_filesz = good_elf.clone();
    bad_filesz[96..104].copy_from_slice(&100u64.to_le_bytes());
    bad_filesz[104..112].copy_from_slice(&10u64.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_filesz).unwrap_err(),
        "PT_LOAD[0] p_filesz > p_memsz"
    );
    let mut bad_eof = good_elf.clone();
    bad_eof[96..104].copy_from_slice(&999_999u64.to_le_bytes());
    bad_eof[104..112].copy_from_slice(&999_999u64.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_eof).unwrap_err(),
        "PT_LOAD[0] exceeds ELF image length"
    );

    // 2. npt_plan.rs: zero-format diagnostics + non-clearing append_json_into
    let bars = [
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(0),
            guest_base: 0xC000_0000,
            host_base: 0xE000_0000,
            size: 16 << 20,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: Some(0xC000_4000..0xC000_6000),
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(2),
            guest_base: 0xD000_0000,
            host_base: 0xF000_0000,
            size: 64 << 20,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
    ];
    let plan = NptPlan::from_bar_mappings(&bars).expect("valid bar plan");
    let mut embed = String::from("{\"npt\":");
    plan.append_json_into(&mut embed);
    embed.push('}');
    assert!(embed.starts_with("{\"npt\":{\"span_count\":"));
    assert!(embed.ends_with("}}"));
    let mut cleared = String::from("STALE");
    plan.write_json_into(&mut cleared);
    assert!(!cleared.contains("STALE"));
    assert_eq!(format!("{{\"npt\":{cleared}}}"), embed);

    let overlap_guest = [bars[0].clone(), bars[0].clone()];
    assert_eq!(
        NptPlan::from_bar_mappings(&overlap_guest).unwrap_err(),
        "overlapping BAR guest range 0xc0000000..0xc1000000"
    );
    let bad_blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 1,
        },
        resource_id: 1,
        guest_gpa: 0x8000_0000,
        guest_offset: 0,
        service_offset: 0x1000,
        size: 0x4000,
        cache_mode: BlobCacheMode::WriteCombining,
    };
    assert_eq!(
        NptPlan::spans_for_blob(0x1_0000_0000, 0x3000, &bad_blob).unwrap_err(),
        "blob service range 0x1000..0x5000 exceeds slab size 0x3000"
    );
    let wrap_blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 1,
        },
        resource_id: 2,
        guest_gpa: u64::MAX - 0xFFF,
        guest_offset: 0,
        service_offset: 0,
        size: PAGE_4K,
        cache_mode: BlobCacheMode::Cached,
    };
    assert_eq!(
        NptPlan::spans_for_blob(0x1_0000_0000, 0x10000, &wrap_blob).unwrap_err(),
        "blob guest range base=0xfffffffffffff000 + size=0x1000 wraps u64"
    );

    // 3. ddc_bootstrap.rs: selftest + byte-exact JSON + non-clearing append_status_json_into
    let ddc_rep = ddc_run_selftest();
    assert!(ddc_rep.ok);
    let ledger = build_test_ddc_ledger();
    let expected_json = baseline_ddc_status_json(&ledger, 3, Some(&ddc_rep));
    let actual_json = ledger.status_json(3, Some(&ddc_rep));
    assert_eq!(actual_json, expected_json);
    let mut ddc_embed = String::from("{\"ddc\":");
    ledger.append_status_json_into(3, Some(&ddc_rep), &mut ddc_embed);
    ddc_embed.push('}');
    assert_eq!(
        ddc_embed,
        format!("{{\"ddc\":{}}}", actual_json.trim_end_matches('\n'))
    );

    // 4. service_supervisor.rs: selftest + Copy slot optimization + append_status_json_into
    let sup_rep = supervisor_run_selftest();
    assert!(sup_rep.passed);
    let sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("canonical sup");
    let sup_json = sup.status_json(2, Some(&sup_rep));
    let mut sup_embed = String::from("{\"sup\":");
    sup.append_status_json_into(2, Some(&sup_rep), &mut sup_embed);
    sup_embed.push('}');
    assert_eq!(
        sup_embed,
        format!("{{\"sup\":{}}}", sup_json.trim_end_matches('\n'))
    );

    // 5. s3_device_policy.rs: selftest + byte-exact violation & DAG error strings
    let s3_rep = s3_run_selftest();
    assert!(s3_rep.passed);
    let mut cyc = SuspendDag::new();
    let _ = cyc.add_node(
        DeviceNodeId::Custom(7),
        DeviceClass::Platform,
        DevicePowerState::D3Hot,
        1,
    );
    let _ = cyc.add_node(
        DeviceNodeId::NvmeStorage,
        DeviceClass::Storage,
        DevicePowerState::D3Hot,
        2,
    );
    let _ = cyc.add_dependency(DeviceNodeId::Custom(7), DeviceNodeId::NvmeStorage);
    let _ = cyc.add_dependency(DeviceNodeId::NvmeStorage, DeviceNodeId::Custom(7));
    let raw_dag_err = cyc.suspend_order().unwrap_err();
    let abort = cyc.execute_suspend(|_, _| Ok(())).unwrap_err();
    assert_eq!(
        abort.reason,
        format!("invalid suspend dependency DAG: {raw_dag_err:?}")
    );
    let res_err = cyc.execute_resume(|_| Ok(())).unwrap_err();
    assert_eq!(
        res_err,
        format!("invalid resume dependency DAG: {raw_dag_err:?}")
    );

    let slow = S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 400_000,
        platform_iommu_us: 100_000,
        i8042_restore_us: 50_000,
        nvme_ready_us: 300_000,
        display_cover_us: 350_000,
        input_ready_us: 200_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    };
    let fast = S3ResumeTrace {
        firmware_wake_us: 100_000,
        platform_iommu_us: 20_000,
        i8042_restore_us: 5_000,
        nvme_ready_us: 80_000,
        display_cover_us: 120_000,
        input_ready_us: 40_000,
        ..slow
    };
    let verdict = evaluate_s3_resume(&slow, S3TargetProfile::BareMetalTarget, None);
    assert!(!verdict.passed);
    assert!(verdict.violations.iter().any(|v| {
        v == "total S3 resume exceeded target bare_metal_target: total=1400000us budget=1000000us"
    }));
    let diff = compare_s3_traces(&fast, &slow, S3RegressionThresholds::default());
    assert!(!diff.passed);
    assert!(diff.violations.iter().any(|v| {
        v == "firmware_wake_us regressed: baseline=100000us candidate=400000us (+300000us > allowed 10000us)"
    }));
    assert!(diff.violations.iter().any(|v| {
        v == "total S3 resume regressed: baseline=365000us candidate=1400000us (+1035000us > allowed 36500us)"
    }));

    // 6. venus_bridge.rs: type alias + append_status_json_into + zero-format errors
    let mut bridge = make_test_bridge();
    let scanout_check: Option<DisplayScanoutReady<'_>> = bridge.display_scanout_ready();
    assert!(scanout_check.is_none());
    let mut vb_embed = String::from("{\"venus\":");
    bridge.append_status_json_into(&mut vb_embed);
    vb_embed.push('}');
    assert!(vb_embed.contains("\"service_ready\":false"));
    assert!(vb_embed.contains("\"max_clients\":4"));
    assert!(vb_embed.ends_with("}}"));
    let mut vb_clear = String::from("OLD");
    bridge.write_status_json_into(&mut vb_clear);
    assert!(!vb_clear.contains("OLD"));
    assert_eq!(format!("{{\"venus\":{vb_clear}}}"), vb_embed);

    assert_eq!(
        bridge.reserve_host_slot_spans(99, 1, 1, &[]).unwrap_err(),
        "invalid host NVENC channel 99"
    );
    let seq_mode = bridge
        .request_display_set_mode(1, 0, 1920, 1080, 60_000, true, 0)
        .expect("modeset");
    feed_service_frame(
        &mut bridge,
        Opcode::DisplaySetMode,
        WireStatus::Unsupported,
        0,
        seq_mode,
        &[],
    );
    assert_eq!(
        bridge.take_display_modeset_result().unwrap().unwrap_err(),
        "GPU display modeset rejected (status Unsupported)"
    );
    // Drive client limit error
    let shm = ShmWindow {
        guest_base: 0x4_0000_0000,
        len: 64 << 20,
    };
    for _ in 0..4 {
        let _ = bridge
            .register_client(shm, 16 << 20, 1280, 720)
            .expect("reg");
    }
    assert_eq!(
        bridge
            .register_client(shm, 16 << 20, 1280, 720)
            .unwrap_err(),
        "GPU client limit (4) reached"
    );

    // Trigger MapBlob service non-OK error & decode error on a fresh bridge to verify last_error
    let mut b2 = make_test_bridge();
    let g = b2.register_client(shm, 16 << 20, 1280, 720).expect("reg");
    let cgen = g.client_generation as u32;
    // Complete ClientOpen
    feed_service_frame(
        &mut b2,
        Opcode::ClientOpen,
        WireStatus::Ok,
        cgen,
        2,
        &[0u8; 16],
    );
    // Create context 1
    let mut ctx_req = [0u8; 96];
    ctx_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
    ctx_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    ctx_req[24..28].copy_from_slice(&5u32.to_le_bytes());
    ctx_req[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx_req[32..37].copy_from_slice(b"venus");
    b2.submit_guest_cmd(g, 1, &ctx_req, CTRL_HDR_BYTES)
        .expect("ctx");
    feed_service_frame(&mut b2, Opcode::CtxCreate, WireStatus::Ok, cgen, 3, &[]);
    // CreateBlob res=7 size=4096 -> fail with Capacity
    let mut cb_req = [0u8; 56];
    cb_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
    cb_req[16..20].copy_from_slice(&1u32.to_le_bytes());
    cb_req[24..28].copy_from_slice(&7u32.to_le_bytes());
    cb_req[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    cb_req[48..56].copy_from_slice(&BLOB_PAGE_SIZE.to_le_bytes());
    b2.submit_guest_cmd(g, 2, &cb_req, CTRL_HDR_BYTES)
        .expect("create blob");
    feed_service_frame(
        &mut b2,
        Opcode::CreateBlob,
        WireStatus::Capacity,
        cgen,
        4,
        &[],
    );
    assert_eq!(
        b2.take_last_error().as_deref(),
        Some("op=CreateBlob client=1 seq=4 service status=Capacity res=7 size=0x1000")
    );
    // Now succeed CreateBlob, then trigger MapBlob decode mismatch
    b2.submit_guest_cmd(g, 3, &cb_req, CTRL_HDR_BYTES)
        .expect("create blob ok");
    feed_service_frame(&mut b2, Opcode::CreateBlob, WireStatus::Ok, cgen, 5, &[]);
    let mut mb_req = [0u8; 40];
    mb_req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB.to_le_bytes());
    mb_req[24..28].copy_from_slice(&7u32.to_le_bytes());
    b2.submit_guest_cmd(g, 4, &mb_req, 32).expect("map blob");
    let mut bad_wire = [0u8; 16];
    bad_wire[0..8].copy_from_slice(&8192u64.to_le_bytes());
    bad_wire[8..12].copy_from_slice(&3u32.to_le_bytes());
    bad_wire[12..16].copy_from_slice(&0u32.to_le_bytes());
    feed_service_frame(&mut b2, Opcode::MapBlob, WireStatus::Ok, cgen, 6, &bad_wire);
    assert_eq!(
        b2.take_last_error().as_deref(),
        Some("MapBlob res=7 expected_size=0x1000 decode=Ok((8192, 0, WriteCombining))")
    );

    // 7. system_tray/hotkeys.rs: visit_snapshot + append_snapshot_json_into + stable conflict reuse
    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    let owner_a = HotkeyOwner::NativeRun {
        run_id: RunId(1),
        app_id: String::from("app.alpha"),
    };
    let owner_b = HotkeyOwner::NativeRun {
        run_id: RunId(2),
        app_id: String::from("app.beta"),
    };
    let chord_k = HotkeyChord {
        mods: HotkeyModifiers {
            ctrl: true,
            alt: true,
            shift: false,
            meta: false,
        },
        key: String::from("k"),
    };
    let e1 = broker
        .register_app_hotkey(
            owner_a.clone(),
            AppHotkeyRequest {
                binding_id: String::from("toggle"),
                action_id: String::from("alpha.toggle"),
                chord: chord_k.clone(),
                intercept_in_guest: true,
            },
        )
        .expect("reg a");
    assert_eq!(e1.effective_chord, chord_k);
    let _ = broker
        .register_app_hotkey(
            owner_b.clone(),
            AppHotkeyRequest {
                binding_id: String::from("toggle"),
                action_id: String::from("beta.toggle"),
                chord: chord_k.clone(),
                intercept_in_guest: false,
            },
        )
        .expect("reg b conflict");
    // Re-register owner_a with updated action_id (exercises update path without extra chord clone)
    let _ = broker
        .register_app_hotkey(
            owner_a.clone(),
            AppHotkeyRequest {
                binding_id: String::from("toggle"),
                action_id: String::from("alpha.toggle.v2"),
                chord: chord_k.clone(),
                intercept_in_guest: true,
            },
        )
        .expect("update a");

    let snap = broker.snapshot();
    let mut visited = 0usize;
    broker.visit_system_snapshot(|sys, sec, blocked| {
        let s = &snap[visited];
        assert_eq!(s.kind, "system");
        assert_eq!(sys.id, s.binding_id);
        assert_eq!(sys.chord, s.chord);
        assert_eq!(sys.action.label(), s.action);
        assert_eq!(sys.intercept_in_guest, s.intercept_in_guest);
        assert_eq!(blocked.is_none(), s.active);
        assert_eq!(sec, s.security_reserved);
        assert_eq!(blocked, s.blocked_by.as_ref());
        visited += 1;
    });
    broker.visit_app_snapshot(|app, blocked| {
        let s = &snap[visited];
        assert_eq!(s.kind, "app");
        assert_eq!(app.binding_id, s.binding_id);
        assert_eq!(app.effective_chord, s.chord);
        assert_eq!(app.action_id, s.action);
        assert_eq!(app.intercept_in_guest, s.intercept_in_guest);
        assert_eq!(blocked.is_none(), s.active);
        assert!(!s.security_reserved);
        assert_eq!(blocked, s.blocked_by.as_ref());
        visited += 1;
    });
    assert_eq!(visited, snap.len());

    let mut hk_embed = String::from("{\"hotkeys\":");
    broker.append_snapshot_json_into(&mut hk_embed);
    hk_embed.push('}');
    assert!(hk_embed.starts_with("{\"hotkeys\":[{\"kind\":\"system\""));
    assert!(hk_embed.contains("\"binding_id\":\"toggle\""));
    assert!(hk_embed.ends_with("]}"));
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // Group A (160 probes): malformed ELF64 images
    let base_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    for len in 0..64usize {
        assert!(elf::validate_summary(&base_elf[..len]).is_err());
        probes += 1;
    }
    for i in 0..96usize {
        let mut mutated = base_elf.clone();
        match i % 6 {
            0 => mutated[0] = b'X',
            1 => mutated[4] = 1,
            2 => mutated[16..18].copy_from_slice(&((i as u16) + 10).to_le_bytes()),
            3 => mutated[18..20].copy_from_slice(&((i as u16) + 100).to_le_bytes()),
            4 => mutated[56..58].copy_from_slice(&((i as u16 % 40) + 17).to_le_bytes()),
            _ => mutated[68..72].copy_from_slice(&3u32.to_le_bytes()),
        }
        let r1 = elf::validate_summary(&mutated);
        let r2 = elf::parse(&mutated);
        assert!(r1.is_err());
        assert_eq!(r1.unwrap_err(), r2.unwrap_err());
        probes += 1;
    }

    // Group B (140 probes): malformed NPT BARs and blobs
    for i in 0..140u64 {
        let bad_bar = BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some((i % 6) as u8),
            guest_base: match i % 4 {
                0 => 0x1000 + (i % 7) + 1,
                1 => u64::MAX - 0xFFF,
                2 => (1u64 << 52) - 0x1000,
                _ => 0xC000_0000,
            },
            host_base: 0xE000_0000,
            size: match i % 4 {
                3 => 0,
                2 => 0x4000,
                _ => PAGE_4K,
            },
            prefetchable: (i & 1) != 0,
            is_rom: false,
            msix_trap_range: None,
        };
        assert!(NptPlan::from_bar_mappings(&[bad_bar]).is_err());
        probes += 1;
    }

    // Group C (120 probes): tampered CRNDDC01, CRNSVC01, CRNS3H01, CRNS3P01 blobs
    let ledger = build_test_ddc_ledger();
    let ddc_wire = ledger.encode().expect("ddc wire");
    let sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("sup");
    let svc_wire = sup.encode_policy();
    let pol = WakePolicy::safe_default();
    let pol_wire = pol.encode();
    let mut ring = S3HistoryRing::new();
    let fast = S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 100_000,
        platform_iommu_us: 20_000,
        i8042_restore_us: 5_000,
        nvme_ready_us: 80_000,
        display_cover_us: 120_000,
        input_ready_us: 40_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    };
    ring.record(&fast, S3TargetProfile::BareMetalTarget, Some(pol));
    let ring_wire = ring.encode().expect("ring wire");
    for i in 0..30usize {
        let mut t1 = ddc_wire.clone();
        let p1 = i % t1.len();
        t1[p1] ^= 0xFF;
        assert!(DdcCertificateLedger::decode(&t1).is_err());

        let mut t2 = svc_wire.clone();
        let p2 = i % t2.len();
        t2[p2] ^= 0x5A;
        assert!(SupervisorPolicyOverlay::decode(&t2).is_err());

        let mut t3 = pol_wire;
        let p3 = i % t3.len();
        t3[p3] ^= 0xA5;
        assert!(WakePolicy::decode(&t3).is_err());

        let mut t4 = ring_wire.clone();
        let p4 = i % t4.len();
        t4[p4] ^= 0x3C;
        assert!(S3HistoryRing::decode(&t4).is_err());
        probes += 4;
    }

    // Group D (120 probes): invalid service supervisor DAG specs & VenusBridge bounds
    for i in 0..60u16 {
        let bad_spec = ServiceSpec {
            id: ServiceId(i.saturating_add(1)),
            name: String::from("bad-svc"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(999))],
            watchdog: None,
            restart: RestartPolicy::default(),
        };
        assert!(ServiceDag::build(&[bad_spec]).is_err());
        probes += 1;
    }
    let mut bridge = make_test_bridge();
    for ch in 16..76usize {
        assert!(bridge.reserve_host_slot_spans(ch, 1, 1, &[]).is_err());
        probes += 1;
    }

    // Group E (120 probes): unsafe / reserved / malformed hotkey registrations & overrides
    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    let owner = HotkeyOwner::NativeRun {
        run_id: RunId(9),
        app_id: String::from("app.adv"),
    };
    for i in 0..120usize {
        let bad_key = match i % 4 {
            0 => "a",
            1 => "enter",
            2 => "space",
            _ => "escape",
        };
        let res = broker.register_app_hotkey(
            owner.clone(),
            AppHotkeyRequest {
                binding_id: format!("b{i}"),
                action_id: String::from("act"),
                chord: HotkeyChord {
                    mods: HotkeyModifiers::default(),
                    key: String::from(bad_key),
                },
                intercept_in_guest: false,
            },
        );
        assert!(res.is_err());
        probes += 1;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

#[test]
fn zero_alloc_steady_state_10000_ops() {
    // Canary: verify CountingAllocator detects a real heap allocation on this thread.
    let (canary, c_a, c_r, c_b) = measure_allocs(|| black_box(Box::new([0u8; 64])));
    drop(canary);
    assert_eq!((c_a, c_r, c_b), (1, 0, 64));

    // Pre-build fixtures and reusable scratch buffers outside measurement window.
    let good_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let bars = [
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(0),
            guest_base: 0xC000_0000,
            host_base: 0xE000_0000,
            size: 16 << 20,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: Some(0xC000_4000..0xC000_6000),
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(2),
            guest_base: 0xD000_0000,
            host_base: 0xF000_0000,
            size: 64 << 20,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
    ];
    let mut plan = NptPlan::from_bar_mappings(&bars).expect("plan");
    let prev_plan = plan.clone();
    let mut npt_diff = NptDiff {
        unmap_guest_ranges: Vec::with_capacity(16),
        map_spans: Vec::with_capacity(16),
    };
    let ledger = build_test_ddc_ledger();
    let ddc_rep = ddc_run_selftest();
    let mut sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("sup");
    let sup_rep = supervisor_run_selftest();
    let mut sup_actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 16];
    let mut s3_ring = S3HistoryRing::new();
    let pol = WakePolicy::safe_default();
    let trace = S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 150_000,
        platform_iommu_us: 30_000,
        i8042_restore_us: 8_000,
        nvme_ready_us: 100_000,
        display_cover_us: 180_000,
        input_ready_us: 60_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    };
    s3_ring.record(&trace, S3TargetProfile::BareMetalTarget, Some(pol));
    let mut bridge = make_test_bridge();
    let mut tx_buf = [0u8; 256];
    let _ = bridge.drain_service_tx_into(&mut tx_buf);

    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    let owner = HotkeyOwner::NativeRun {
        run_id: RunId(1),
        app_id: String::from("app.steady"),
    };
    let steady_owner_key = owner.stable_key();
    let _ = broker
        .register_app_hotkey(
            owner,
            AppHotkeyRequest {
                binding_id: String::from("cmd"),
                action_id: String::from("steady.cmd"),
                chord: HotkeyChord {
                    mods: HotkeyModifiers {
                        ctrl: true,
                        alt: true,
                        shift: false,
                        meta: false,
                    },
                    key: String::from("p"),
                },
                intercept_in_guest: true,
            },
        )
        .expect("reg");
    let _ = broker.set_user_override(UserHotkeyOverride {
        stable_owner_key: steady_owner_key,
        binding_id: String::from("cmd"),
        chord: HotkeyChord {
            mods: HotkeyModifiers {
                ctrl: true,
                alt: true,
                shift: false,
                meta: false,
            },
            key: String::from("o"),
        },
        intercept_in_guest: Some(true),
    });

    let mut json_buf = String::with_capacity(4096);
    let snap = FocusSnapshot::default();
    let mods = HotkeyModifiers {
        ctrl: true,
        alt: true,
        shift: false,
        meta: false,
    };

    let (chk, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for step in 0..1_500u64 {
            // 1. elf::validate_summary (1,500 ops)
            let s = elf::validate_summary(&good_elf).expect("elf");
            h ^= s.entry ^ (s.load_segment_count as u64);

            // 2. npt_plan from_bar_mappings_into + diff_into + append_json_into (1,500 ops)
            NptPlan::from_bar_mappings_into(&bars, &mut plan).expect("bars");
            NptPlan::diff_into(&prev_plan, &plan, &mut npt_diff);
            json_buf.clear();
            plan.append_json_into(&mut json_buf);
            h = fnv1a_step(h, json_buf.as_bytes());

            // 3. ddc_bootstrap append_status_json_into (1,500 ops)
            json_buf.clear();
            ledger.append_status_json_into(step, Some(&ddc_rep), &mut json_buf);
            h ^= json_buf.len() as u64;

            // 4. service_supervisor tick_into + append_status_json_into (1,500 ops)
            let n = sup.tick_into(step * 10, &mut sup_actions);
            json_buf.clear();
            sup.append_status_json_into(step, Some(&sup_rep), &mut json_buf);
            h ^= (n as u64) ^ (json_buf.len() as u64);

            // 5. s3_device_policy evaluate_s3_resume_summary + S3HistoryRing::write_json_into (1,500 ops)
            let sum =
                evaluate_s3_resume_summary(&trace, S3TargetProfile::BareMetalTarget, Some(pol));
            json_buf.clear();
            s3_ring.write_json_into(&mut json_buf);
            h ^= sum.total_us ^ (json_buf.len() as u64);

            // 6. venus_bridge append_status_json_into + drain_service_tx_into (1,500 ops)
            json_buf.clear();
            bridge.append_status_json_into(&mut json_buf);
            let drained = bridge.drain_service_tx_into(&mut tx_buf);
            h ^= (drained as u64) ^ (json_buf.len() as u64);

            // 7. hotkeys dispatch_with + visit_snapshot + append_snapshot_json_into (1,500 ops)
            let hit = broker
                .dispatch_with(mods, "o", &snap, |_| 1u64, |_| 2u64)
                .unwrap_or(0);
            let mut cnt = 0u64;
            broker.visit_system_snapshot(|sys, _, blocked| {
                cnt = cnt.wrapping_add((sys.id.len() as u64) + u64::from(blocked.is_none()));
            });
            broker.visit_app_snapshot(|app, blocked| {
                cnt =
                    cnt.wrapping_add((app.binding_id.len() as u64) + u64::from(blocked.is_none()));
            });
            json_buf.clear();
            broker.append_snapshot_json_into(&mut json_buf);
            h ^= hit ^ cnt ^ (json_buf.len() as u64);
        }
        h
    });

    assert_ne!(chk, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "10,500 steady-state operations across all 7 runtime modules must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_runtime_venus_npt_ddc_tray_benchmarks() {
    fn run_abab<FA, FB>(name: &str, iters: usize, mut baseline: FA, mut optimized: FB)
    where
        FA: FnMut() -> u64,
        FB: FnMut() -> u64,
    {
        let w_a = black_box(baseline());
        let w_b = black_box(optimized());
        assert_eq!(w_a, w_b, "{name}: warmup checksum mismatch");

        let mut ns_a = [0u128; 2];
        let mut ns_b = [0u128; 2];
        let mut alloc_a = 0usize;
        let mut alloc_b = 0usize;
        let mut chk_b = 0u64;

        for round in 0..2 {
            let t0 = Instant::now();
            let (ca, aa, ra, _) = measure_allocs(|| {
                let mut acc = 0xCBF2_9CE4_8422_2325u64;
                for _ in 0..iters {
                    acc = acc
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(black_box(baseline()));
                }
                acc
            });
            ns_a[round] = t0.elapsed().as_nanos();
            alloc_a = aa + ra;

            let t1 = Instant::now();
            let (cb, ab, rb, _) = measure_allocs(|| {
                let mut acc = 0xCBF2_9CE4_8422_2325u64;
                for _ in 0..iters {
                    acc = acc
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(black_box(optimized()));
                }
                acc
            });
            ns_b[round] = t1.elapsed().as_nanos();
            alloc_b = ab + rb;
            chk_b = cb;
            assert_eq!(ca, cb, "{name}: round {round} checksum mismatch");
        }

        let mean_a = (ns_a[0] + ns_a[1]) as f64 / (2.0 * iters as f64 * 1000.0);
        let mean_b = (ns_b[0] + ns_b[1]) as f64 / (2.0 * iters as f64 * 1000.0);
        let speedup = mean_a / mean_b.max(1e-9);
        println!(
            "  {name:<34} | base={mean_a:>7.3} us/op ({:>3} alloc/op) | opt={mean_b:>7.3} us/op ({:>3} alloc/op) | {speedup:>5.2}x | chk=0x{chk_b:016X}",
            alloc_a / iters,
            alloc_b / iters,
        );
    }

    println!("\n=== ABAB Paired Runtime (Venus/NPT/DDC/Supervisor/S3/ELF/Tray) Benchmarks ===");

    // Bench 1: ddc_bootstrap status JSON + 5x SHA-256 hex formatting
    let ledger = build_test_ddc_ledger();
    let ddc_rep = ddc_run_selftest();
    let mut ddc_buf = String::with_capacity(1024);
    run_abab(
        "ddc_status_json_5x_sha256_hex",
        5_000,
        || {
            let s = baseline_ddc_status_json(&ledger, 7, Some(&ddc_rep));
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
        || {
            ledger.write_status_json(7, Some(&ddc_rep), &mut ddc_buf);
            fnv1a_step(0xCBF2_9CE4_8422_2325, ddc_buf.as_bytes())
        },
    );

    // Bench 2: system_tray/hotkeys visit_snapshot vs snapshot() clone table
    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    for i in 0..8u64 {
        let owner = HotkeyOwner::NativeRun {
            run_id: RunId(i + 1),
            app_id: format!("app.bench.{i}"),
        };
        let key_ch = (b'a' + (i as u8)) as char;
        let _ = broker.register_app_hotkey(
            owner,
            AppHotkeyRequest {
                binding_id: format!("act_{i}"),
                action_id: format!("do_{i}"),
                chord: HotkeyChord {
                    mods: HotkeyModifiers {
                        ctrl: true,
                        alt: true,
                        shift: false,
                        meta: false,
                    },
                    key: key_ch.to_string(),
                },
                intercept_in_guest: true,
            },
        );
    }
    let total_entries = broker.snapshot().len() as u64;
    run_abab(
        "hotkeys_visit_snapshot_vs_clone",
        5_000,
        || {
            let snap = broker.snapshot();
            let mut h = snap.len() as u64;
            for entry in &snap {
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(entry.binding_id.len() as u64)
                    .wrapping_add(u64::from(entry.active));
            }
            h
        },
        || {
            let mut h = total_entries;
            broker.visit_system_snapshot(|sys, _, blocked| {
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(sys.id.len() as u64)
                    .wrapping_add(u64::from(blocked.is_none()));
            });
            broker.visit_app_snapshot(|app, blocked| {
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(app.binding_id.len() as u64)
                    .wrapping_add(u64::from(blocked.is_none()));
            });
            h
        },
    );

    // Bench 3: elf validate_summary (0-alloc) vs elf::parse (alloc Vec<Segment>)
    let seed_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    run_abab(
        "elf_validate_summary_vs_parse",
        20_000,
        || {
            let img = elf::parse(&seed_elf).expect("parse");
            img.entry ^ (img.segments.len() as u64) ^ u64::from(img.dynamic)
        },
        || {
            let sum = elf::validate_summary(&seed_elf).expect("summary");
            sum.entry ^ (sum.load_segment_count as u64) ^ u64::from(sum.dynamic)
        },
    );

    // Bench 4: service_supervisor embed append_status_json_into vs format! + status_json()
    let sup = ServiceSupervisor::from_specs(&canonical_cranos_services()).expect("sup");
    let sup_rep = supervisor_run_selftest();
    let mut sup_buf = String::with_capacity(512);
    run_abab(
        "service_supervisor_embed_json",
        10_000,
        || {
            let inner = sup.status_json(11, Some(&sup_rep));
            let s = format!("{{\"sup\":{}}}", inner.trim_end_matches('\n'));
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
        || {
            sup_buf.clear();
            sup_buf.push_str("{\"sup\":");
            sup.append_status_json_into(11, Some(&sup_rep), &mut sup_buf);
            sup_buf.push('}');
            fnv1a_step(0xCBF2_9CE4_8422_2325, sup_buf.as_bytes())
        },
    );

    // Bench 5: npt + venus zero-format diagnostic + status formatting
    let bad_blob = BlobMapping {
        grant: ClientGrant {
            service_generation: 1,
            client_generation: 1,
        },
        resource_id: 1,
        guest_gpa: 0x8000_0000,
        guest_offset: 0,
        service_offset: 0x1000,
        size: 0x4000,
        cache_mode: BlobCacheMode::WriteCombining,
    };
    let bridge = make_test_bridge();
    let mut vb_buf = String::with_capacity(256);
    run_abab(
        "npt_venus_diag_and_status_json",
        10_000,
        || {
            let e = format!(
                "blob service range {:#x}..{:#x} exceeds slab size {:#x}",
                bad_blob.service_offset,
                bad_blob.service_offset + bad_blob.size,
                0x3000u64,
            );
            let s = format!(
                "{{\"service_ready\":false,\"service_generation\":{},\"active_clients\":{},\"max_clients\":4,\"inflight_ops\":0,\"waiting_fences\":0,\"pending_unmaps\":0,\"tx_bytes\":{},\"display_copies\":0}}",
                bridge.service_generation(),
                bridge.active_client_count(),
                bridge.service_tx_len(),
            );
            fnv1a_step(
                fnv1a_step(0xCBF2_9CE4_8422_2325, e.as_bytes()),
                s.as_bytes(),
            )
        },
        || {
            let e = NptPlan::spans_for_blob(0x1_0000_0000, 0x3000, &bad_blob).unwrap_err();
            bridge.write_status_json_into(&mut vb_buf);
            fnv1a_step(
                fnv1a_step(0xCBF2_9CE4_8422_2325, e.as_bytes()),
                vb_buf.as_bytes(),
            )
        },
    );

    // Bench 6: s3_device_policy zero-format regression violation diagnostics vs core::fmt format!
    let slow = S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 400_000,
        platform_iommu_us: 100_000,
        i8042_restore_us: 50_000,
        nvme_ready_us: 300_000,
        display_cover_us: 350_000,
        input_ready_us: 200_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    };
    let fast = S3ResumeTrace {
        firmware_wake_us: 100_000,
        platform_iommu_us: 20_000,
        i8042_restore_us: 5_000,
        nvme_ready_us: 80_000,
        display_cover_us: 120_000,
        input_ready_us: 40_000,
        ..slow
    };
    let thr = S3RegressionThresholds::default();
    let mut s3_diff = compare_s3_traces(&fast, &slow, thr);
    run_abab(
        "s3_regression_diag_no_core_fmt",
        5_000,
        || {
            let stages = [
                ("firmware_wake_us", 100_000u64, 400_000u64, 10_000u64),
                ("platform_iommu_us", 20_000, 100_000, 5_000),
                ("i8042_restore_us", 5_000, 50_000, 5_000),
                ("nvme_ready_us", 80_000, 300_000, 8_000),
                ("display_cover_us", 120_000, 350_000, 12_000),
                ("input_ready_us", 40_000, 200_000, 5_000),
            ];
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for (name, b, c, a) in stages {
                let s = format!(
                    "{name} regressed: baseline={b}us candidate={c}us (+{}us > allowed {a}us)",
                    c - b
                );
                h = fnv1a_step(h, s.as_bytes());
            }
            let tot = format!(
                "total S3 resume regressed: baseline={}us candidate={}us (+{}us > allowed {}us)",
                365_000u64, 1_400_000u64, 1_035_000u64, 36_500u64,
            );
            fnv1a_step(h, tot.as_bytes())
        },
        || {
            cranos_runtime::s3_device_policy::compare_s3_traces_into(
                &fast,
                &slow,
                thr,
                &mut s3_diff,
            );
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for v in &s3_diff.violations {
                h = fnv1a_step(h, v.as_bytes());
            }
            h
        },
    );
}
