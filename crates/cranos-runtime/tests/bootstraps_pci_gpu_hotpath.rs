// Parity, adversarial verification, zero-allocation steady-state proofs, and `--release`
// benchmarks for `pci_passthrough`, `gpu_fault_recovery`, `toolchain_bootstrap`, and `ddc_bootstrap`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};

use cranos_runtime::ddc_bootstrap::{
    BootstrapChainLink, BootstrapChainStage, DdcCertificateLedger, DdcCorpusCase, DdcError,
    DdcRunArtifact, DdcSeedToolchain, DdcSelftestReport, DdcStageOutput, DdcVerdict,
    MinimalSeedSpec, SeedIsaSubset, audit_bootstrap_chain, audit_minimal_seed,
    build_minimal_static_seed_elf, compute_seed_transcript_hash, run_selftest as ddc_selftest,
    sha256_bytes, verify_ddc_proof,
};
use cranos_runtime::gpu_fault_recovery::{
    FaultRecoveryConfig, GpuClientRole, GpuEngine, GpuFaultController, GpuFaultKind,
};
use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasManager,
};
use cranos_runtime::iommu_domain::{PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarMapping, BarSpec, HostConfigBackend, MsiCapSpec, MsixCapSpec,
    PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PassthroughFuncSpec, PciAddress, PciPassthroughBus,
};
use cranos_runtime::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapChain, BootstrapError, BootstrapStage, BootstrapStoreIo,
    DifferentialCase, DifferentialCorpus, StageProvenance, ToolchainBootstrapStore,
    ToolchainRecord, commit_store_to, commit_store_to_with_buf, verify_bootstrap_equivalence,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn thread_is_measuring() -> bool {
    if !COUNT_ACTIVE.load(AtomicOrd::Relaxed) {
        return false;
    }
    IN_HOOK
        .try_with(|h| {
            if h.get() {
                return false;
            }
            h.set(true);
            let active = IN_MEASURE.try_with(|m| m.get()).unwrap_or(false);
            h.set(false);
            active
        })
        .unwrap_or(false)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, AtomicOrd::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_HOOK.with(|h| h.set(false));
    IN_MEASURE.with(|m| m.set(true));
    ALLOC_CALLS.store(0, AtomicOrd::SeqCst);
    ALLOC_BYTES.store(0, AtomicOrd::SeqCst);
    COUNT_ACTIVE.store(true, AtomicOrd::SeqCst);
    f();
    COUNT_ACTIVE.store(false, AtomicOrd::SeqCst);
    IN_MEASURE.with(|m| m.set(false));
    (
        ALLOC_CALLS.load(AtomicOrd::SeqCst),
        ALLOC_BYTES.load(AtomicOrd::SeqCst),
    )
}

#[derive(Default)]
struct NoAllocBackend {
    cmd_writes: u64,
    last_cmd: u16,
    resets: u64,
}

impl HostConfigBackend for NoAllocBackend {
    fn write_pci_command(&mut self, _addr: PciAddress, cmd: u16) {
        self.cmd_writes = self.cmd_writes.saturating_add(1);
        self.last_cmd = cmd;
    }

    fn reset_function(&mut self, _addr: PciAddress) -> bool {
        self.resets = self.resets.saturating_add(1);
        true
    }
}

fn build_gpu_passthrough_bus() -> PciPassthroughBus {
    let mut cfg0 = [0u8; 256];
    cfg0[0x34] = 0x60;
    cfg0[0x60] = PCI_CAP_ID_MSI;
    cfg0[0x61] = 0x80;
    cfg0[0x80] = PCI_CAP_ID_MSIX;
    cfg0[0x81] = 0x00;

    let mut cfg1 = [0u8; 256];
    cfg1[0x34] = 0x60;
    cfg1[0x60] = PCI_CAP_ID_MSI;
    cfg1[0x61] = 0x00;

    let specs = vec![
        PassthroughFuncSpec {
            guest_dev: 1,
            guest_func: 0,
            host_addr: PciAddress::new(7, 0, 0).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x2206,
            revision_id: 0xA1,
            prog_if: 0x00,
            subclass: 0x00,
            class_code: 0x03,
            subsys_vendor_id: 0x1558,
            subsys_id: 0x50F0,
            interrupt_pin: 1,
            bars: vec![
                BarSpec {
                    index: 0,
                    kind: BarKind::Mem32 {
                        prefetchable: false,
                    },
                    host_base: 0xD400_0000,
                    size: 16 << 20,
                },
                BarSpec {
                    index: 1,
                    kind: BarKind::Mem64 { prefetchable: true },
                    host_base: 0xD600_0000,
                    size: 32 << 20,
                },
                BarSpec {
                    index: 5,
                    kind: BarKind::Io,
                    host_base: 0x2000,
                    size: 128,
                },
            ],
            rom: None,
            msi: Some(MsiCapSpec {
                cap_offset: 0x60,
                is_64bit: true,
                per_vector_masking: true,
                max_vectors_log2: 0,
            }),
            msix: Some(MsixCapSpec {
                cap_offset: 0x80,
                table_size: 8,
                table_bar: 0,
                table_offset: 0x2000,
                pba_bar: 0,
                pba_offset: 0x3000,
            }),
            config_snapshot: cfg0,
        },
        PassthroughFuncSpec {
            guest_dev: 1,
            guest_func: 1,
            host_addr: PciAddress::new(7, 0, 1).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x1AE9,
            revision_id: 0xA1,
            prog_if: 0x00,
            subclass: 0x03,
            class_code: 0x04,
            subsys_vendor_id: 0x1558,
            subsys_id: 0x50F0,
            interrupt_pin: 2,
            bars: vec![BarSpec {
                index: 0,
                kind: BarKind::Mem32 {
                    prefetchable: false,
                },
                host_base: 0xD500_0000,
                size: 16 << 10,
            }],
            rom: None,
            msi: Some(MsiCapSpec {
                cap_offset: 0x60,
                is_64bit: true,
                per_vector_masking: false,
                max_vectors_log2: 0,
            }),
            msix: None,
            config_snapshot: cfg1,
        },
    ];
    let mut bus = PciPassthroughBus::new(specs, true).unwrap();
    let mut be = NoAllocBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let aud = PciAddress::new(0, 1, 1).unwrap();
    bus.config_write(
        gpu,
        0x04,
        AccessWidth::Word,
        u32::from(PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE),
        &mut be,
    );
    bus.config_write(
        aud,
        0x04,
        AccessWidth::Word,
        u32::from(PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE),
        &mut be,
    );
    // Program MSI & MSI-X entry 0 to valid LAPIC routes.
    bus.config_write(gpu, 0x64, AccessWidth::Dword, 0xFEE0_1000, &mut be);
    bus.config_write(gpu, 0x6C, AccessWidth::Dword, 0x0000_0045, &mut be);
    bus.config_write(gpu, 0x60, AccessWidth::Dword, 0x0001_0000, &mut be);
    bus.msix_table_write(gpu, 0, 0x2000, AccessWidth::Dword, 0xFEE0_2000);
    bus.msix_table_write(gpu, 0, 0x2008, AccessWidth::Dword, 0x46);
    bus.msix_table_write(gpu, 0, 0x200C, AccessWidth::Dword, 0);
    bus.config_write(gpu, 0x80, AccessWidth::Dword, 0x8000_0000, &mut be);
    bus
}

fn setup_fault_ctrl() -> (GpuVasManager, GpuFaultController, [(GpuClientId, u64); 8]) {
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0440_0000)
        .unwrap();
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();
    let mut clients = [(GpuClientId::new(1).unwrap(), 0u64); 8];
    let roles = [
        GpuClientRole::DesktopCompositor,
        GpuClientRole::VenusGuest,
        GpuClientRole::NativeShaderClient,
        GpuClientRole::LlmCompute,
    ];
    for i in 0..8usize {
        let cid = GpuClientId::new((i + 1) as u64).unwrap();
        let (vid, _) = vas.create_vas_from_pool(cid, "hot-client").unwrap();
        let span = GpuPhysSpan::new(
            GpuMemAperture::Vram,
            0x2000_0000 + (i as u64) * (2 << 20),
            64 * 1024,
        )
        .unwrap();
        let mapped = vas
            .map_auto(&GpuMapRequest {
                vas_id: vid,
                phys: span,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        clients[i] = (cid, mapped.gpu_va);
        ctrl.register_client(cid, vid, roles[i & 3], 1_000_000)
            .unwrap();
    }
    // Fault & confirm 6 temporary clients so fault ledger holds varied populated entries.
    for k in 0..6u64 {
        let fcid = GpuClientId::new(100 + k).unwrap();
        let (fvid, _) = vas.create_vas_from_pool(fcid, "fault-seed").unwrap();
        ctrl.register_client(fcid, fvid, GpuClientRole::NativeShaderClient, 1_500_000)
            .unwrap();
        let fault = match k % 3 {
            0 => GpuFaultKind::Xid31MmuPageFault {
                faulting_va: 0x10_2000_1000 + k * 4096,
                access: GpuAccessKind::Write,
                engine: GpuEngine::Graphics,
            },
            1 => GpuFaultKind::Xid13GraphicsException {
                engine: GpuEngine::Graphics,
                detail: 0xABCD,
            },
            _ => GpuFaultKind::Xid69ClassError {
                engine: GpuEngine::CopyEngine,
                class_id: 0xC5B5,
            },
        };
        let _ = ctrl
            .handle_fault_and_confirm(&mut vas, Some(fcid), fault, 2_000_000 + k * 1000)
            .unwrap();
    }
    (vas, ctrl, clients)
}

fn make_bootstrap_chain(tag: &str, seed_sha: [u8; 32]) -> BootstrapChain {
    let source = sha256_bytes(format!("source-{tag}").as_bytes());
    let linker = sha256_bytes(format!("linker-{tag}").as_bytes());
    let sysroot = sha256_bytes(format!("sysroot-{tag}").as_bytes());
    let comp = sha256_bytes(format!("compiler-{tag}").as_bytes());
    let art = sha256_bytes(format!("artifact-{tag}").as_bytes());
    let kern = sha256_bytes(format!("kernel-{tag}").as_bytes());
    let ref_rustc = sha256_bytes(b"pinned-ref-rustc");
    let flags = String::from("-C codegen-units=1 -C opt-level=3");
    let cases = (0..12usize)
        .map(|i| {
            let out_sha = sha256_bytes(format!("case-{tag}-{i}").as_bytes());
            DifferentialCase {
                name: format!("diff_case_{i:02}"),
                reference_rustc_sha256: ref_rustc,
                reference_output_sha256: out_sha,
                candidate_output_sha256: out_sha,
                reference_exit_code: 0,
                candidate_exit_code: 0,
            }
        })
        .collect();
    BootstrapChain {
        stage_a: StageProvenance {
            stage: BootstrapStage::StageA,
            compiler_sha256: seed_sha,
            parent_compiler_sha256: None,
            linker_sha256: sha256_bytes(b"seed-linker"),
            sysroot_manifest_sha256: sha256_bytes(b"seed-sysroot"),
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags.clone(),
            built_artifact_sha256: sha256_bytes(b"seed-art"),
            built_kernel_sha256: Some(sha256_bytes(b"seed-kern")),
        },
        stage_b: StageProvenance {
            stage: BootstrapStage::StageB,
            compiler_sha256: comp,
            parent_compiler_sha256: Some(seed_sha),
            linker_sha256: linker,
            sysroot_manifest_sha256: sysroot,
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags.clone(),
            built_artifact_sha256: art,
            built_kernel_sha256: Some(kern),
        },
        stage_c: StageProvenance {
            stage: BootstrapStage::StageC,
            compiler_sha256: comp,
            parent_compiler_sha256: Some(comp),
            linker_sha256: linker,
            sysroot_manifest_sha256: sysroot,
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags,
            built_artifact_sha256: art,
            built_kernel_sha256: Some(kern),
        },
        differential: DifferentialCorpus {
            reference_rustc_sha256: ref_rustc,
            cases,
        },
    }
}

fn setup_bootstrap_store() -> ToolchainBootstrapStore {
    let seed = StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: sha256_bytes(b"factory-seed"),
        parent_compiler_sha256: None,
        linker_sha256: sha256_bytes(b"factory-ld"),
        sysroot_manifest_sha256: sha256_bytes(b"factory-sys"),
        source_closure_sha256: sha256_bytes(b"factory-src"),
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C codegen-units=1"),
        built_artifact_sha256: sha256_bytes(b"factory-app"),
        built_kernel_sha256: Some(sha256_bytes(b"factory-kern")),
    };
    let rec = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(rec, 100).unwrap();
    for g in 1..=3u64 {
        let ch = make_bootstrap_chain(&format!("g{g}"), sha256_bytes(b"factory-seed"));
        let (v, _) = store.verify_and_stage_candidate(&ch, 200 + g * 10).unwrap();
        let _ = store
            .promote_candidate(v.candidate_provenance_hash, 205 + g * 10)
            .unwrap();
    }
    store
}

// Fixed slice-backed ESP mock so zero-allocation `commit_store_to_with_buf` can also be proven.
struct PreallocEspIo {
    bank0: std::cell::RefCell<Vec<u8>>,
    bank1: std::cell::RefCell<Vec<u8>>,
    has0: std::cell::Cell<bool>,
    has1: std::cell::Cell<bool>,
}

impl PreallocEspIo {
    fn new() -> Self {
        Self {
            bank0: std::cell::RefCell::new(Vec::with_capacity(8192)),
            bank1: std::cell::RefCell::new(Vec::with_capacity(8192)),
            has0: std::cell::Cell::new(false),
            has1: std::cell::Cell::new(false),
        }
    }
}

impl BootstrapStoreIo for PreallocEspIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        if path == BOOTSTRAP_STORE_BANKS[0] {
            Ok(self.has0.get().then(|| self.bank0.borrow().clone()))
        } else {
            Ok(self.has1.get().then(|| self.bank1.borrow().clone()))
        }
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        if path == BOOTSTRAP_STORE_BANKS[0] {
            let mut b = self.bank0.borrow_mut();
            b.clear();
            b.extend_from_slice(data);
            self.has0.set(true);
        } else {
            let mut b = self.bank1.borrow_mut();
            b.clear();
            b.extend_from_slice(data);
            self.has1.set(true);
        }
        Ok(())
    }
}

fn setup_ddc_fixtures() -> (
    MinimalSeedSpec,
    Vec<u8>,
    DdcRunArtifact,
    Vec<BootstrapChainLink>,
    DdcCertificateLedger,
) {
    let tx = b"stage0-clean-transcript".to_vec();
    let elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let src_sha = sha256_bytes(b"stage0-source");
    let bin_sha = sha256_bytes(&elf);
    let tx_sha = compute_seed_transcript_hash(src_sha, bin_sha, SeedIsaSubset::Hex0Minimal, &tx);
    let spec = MinimalSeedSpec {
        seed_name: String::from("cranos-stage0\"hex\\0\t"),
        origin_lineage: String::from("cleanroom-stage0"),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        source_sha256: src_sha,
        expected_binary_sha256: bin_sha,
        transcript_sha256: tx_sha,
        binary_bytes: elf,
    };

    let s_a = sha256_bytes(b"compiler-source-tree");
    let seed_t = DdcSeedToolchain {
        name: String::from("seed\"t\nline"),
        origin_lineage: String::from("lineage-a"),
        compiler_sha256: sha256_bytes(b"seed-t-bin"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let seed_u = DdcSeedToolchain {
        name: String::from("seed-u\t\\\"host"),
        origin_lineage: String::from("lineage-b"),
        compiler_sha256: sha256_bytes(b"seed-u-bin"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let c_t = sha256_bytes(b"stage1-t");
    let c_u = sha256_bytes(b"stage1-u");
    let c_conv = sha256_bytes(b"stage2-converged");
    let corpus: Vec<DdcCorpusCase> = (0..12usize)
        .map(|i| DdcCorpusCase {
            name: format!("ddc_case_{i:02}"),
            input_sha256: sha256_bytes(format!("in-{i}").as_bytes()),
            output_sha256: sha256_bytes(format!("out-{i}").as_bytes()),
        })
        .collect();
    let run = DdcRunArtifact {
        source_tree_sha256: s_a,
        seed_trusted: seed_t.clone(),
        seed_untrusted: seed_u.clone(),
        stage1_trusted: DdcStageOutput {
            parent_compiler_sha256: seed_t.compiler_sha256,
            source_tree_sha256: s_a,
            compiler_sha256: c_t,
            compiler_size_bytes: 1_000_000,
            binary_sample: b"stage1-trusted-prefix".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage1_untrusted: DdcStageOutput {
            parent_compiler_sha256: seed_u.compiler_sha256,
            source_tree_sha256: s_a,
            compiler_sha256: c_u,
            compiler_size_bytes: 950_000,
            binary_sample: b"stage1-untrusted-prefix".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_trusted: DdcStageOutput {
            parent_compiler_sha256: c_t,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv,
            compiler_size_bytes: 1_024_000,
            binary_sample: b"CRANOS-RUSTC-CONVERGED".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_untrusted: DdcStageOutput {
            parent_compiler_sha256: c_u,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv,
            compiler_size_bytes: 1_024_000,
            binary_sample: b"CRANOS-RUSTC-CONVERGED".to_vec(),
            corpus_cases: corpus,
        },
    };
    let seed_rep = audit_minimal_seed(&spec, &tx).unwrap();
    let verdict = verify_ddc_proof(&run).unwrap();
    let prod_sha = sha256_bytes(b"production-rustc");
    let links = vec![
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("stage0"),
            parent_compiler_sha256: seed_rep.transcript_sha256,
            source_sha256: seed_rep.source_sha256,
            output_compiler_sha256: seed_rep.binary_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("stage1"),
            parent_compiler_sha256: seed_rep.binary_sha256,
            source_sha256: sha256_bytes(b"stage1-src"),
            output_compiler_sha256: seed_t.compiler_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("stage2"),
            parent_compiler_sha256: seed_t.compiler_sha256,
            source_sha256: s_a,
            output_compiler_sha256: c_conv,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("prod"),
            parent_compiler_sha256: c_conv,
            source_sha256: s_a,
            output_compiler_sha256: prod_sha,
        },
    ];
    let chain = audit_bootstrap_chain(&seed_rep, &verdict, &links).unwrap();
    let mut ledger = DdcCertificateLedger::new();
    let _ = ledger
        .record_verified(999_000, &run, &verdict, &chain)
        .unwrap();
    (spec, tx, run, links, ledger)
}

#[test]
fn parity_and_adversarial_probes_bootstraps_pci_gpu() {
    // 1. PCI passthrough O(1) slot table, active_mmio_mappings_into, and 300+ boundary probes.
    let mut bus = build_gpu_passthrough_bus();
    let mut maps_into: Vec<BarMapping> = Vec::new();
    let mut claimed = Vec::new();
    bus.active_mmio_mappings_into(1024 << 20, &mut maps_into, &mut claimed);
    assert_eq!(maps_into, bus.active_mmio_mappings(1024 << 20));
    // Verify bus != 0, missing slots, host bridge, and width masking.
    assert_eq!(
        bus.config_read(
            PciAddress {
                bus: 1,
                dev: 1,
                func: 0
            },
            0x00,
            AccessWidth::Dword
        ),
        u32::MAX
    );
    assert_eq!(
        bus.config_read(
            PciAddress {
                bus: 0,
                dev: 0,
                func: 0
            },
            0x00,
            AccessWidth::Word
        ),
        0x1022
    );
    for dev in 2..32u8 {
        for func in 0..8u8 {
            let addr = PciAddress::new(0, dev, func).unwrap();
            assert_eq!(bus.config_read(addr, 0x00, AccessWidth::Dword), u32::MAX);
            assert!(bus.msi_route(addr).is_none());
            assert!(bus.msix_route(addr, 0).is_none());
        }
    }
    let mut be = NoAllocBackend::default();
    bus.set_iommu_isolated(false, &mut be);
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    assert_eq!(
        bus.config_read(gpu, 0x04, AccessWidth::Word) & u32::from(PCI_CMD_BUS_MASTER),
        0
    );
    // Recompute mappings after IOMMU revocation.
    bus.active_mmio_mappings_into(1024 << 20, &mut maps_into, &mut claimed);
    assert_eq!(maps_into, bus.active_mmio_mappings(1024 << 20));

    // 2. GPU fault recovery JSON, chronological_into, and poll_watchdog_into parity.
    let (mut vas, mut ctrl, clients) = setup_fault_ctrl();
    let mut status_buf = String::new();
    ctrl.write_status_json(3_000_000, &mut status_buf);
    assert_eq!(status_buf, ctrl.status_json(3_000_000));

    let mut rec_buf = Vec::new();
    ctrl.ledger().chronological_into(&mut rec_buf);
    assert_eq!(rec_buf, ctrl.ledger().chronological());

    // Submit 8 transactions, expire half, and verify poll_watchdog_into matches behavior.
    let sub0 = ctrl
        .submit(
            &mut vas,
            clients[0].0,
            &[(clients[0].1, 4096, GpuAccessKind::Read)],
            10_000_000,
            Some(1000),
        )
        .unwrap();
    let _sub1 = ctrl
        .submit(
            &mut vas,
            clients[1].0,
            &[(clients[1].1, 4096, GpuAccessKind::Read)],
            10_000_000,
            Some(5000),
        )
        .unwrap();
    ctrl.complete_submission(clients[0].0, sub0).unwrap();
    let mut outcomes = Vec::new();
    ctrl.poll_watchdog_into(&mut vas, 10_002_000, &mut outcomes);
    assert!(outcomes.is_empty());
    ctrl.poll_watchdog_into(&mut vas, 10_005_500, &mut outcomes);
    assert_eq!(outcomes.len(), 1);
    let _ = ctrl.confirm_fault_tlb_invalidate(&mut vas, outcomes[0].pending_tlb_tickets[0]);
    ctrl.write_status_json(10_006_000, &mut status_buf);
    assert_eq!(status_buf, ctrl.status_json(10_006_000));

    // 3. Toolchain bootstrap encode_into / verify_encoded_bytes / rollback / error Display parity.
    let store = setup_bootstrap_store();
    let mut enc_buf = Vec::new();
    store.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, store.encode().unwrap());
    let (lg, tg, rc) = ToolchainBootstrapStore::verify_encoded_bytes(&enc_buf).unwrap();
    assert_eq!(
        (lg, tg, rc),
        (
            store.ledger_generation(),
            store.toolchain_generation(),
            store.receipts().len()
        )
    );
    let io_par_a = PreallocEspIo::new();
    let io_par_b = PreallocEspIo::new();
    let mut cbuf = Vec::new();
    let (ba0, ga0) = commit_store_to(&io_par_a, &store, 0, None).unwrap();
    let (bb0, gb0) = commit_store_to_with_buf(&io_par_b, &store, 0, None, &mut cbuf).unwrap();
    assert_eq!((ba0, ga0), (bb0, gb0));
    let (ba1, ga1) = commit_store_to(&io_par_a, &store, ga0, Some(ba0)).unwrap();
    let (bb1, gb1) =
        commit_store_to_with_buf(&io_par_b, &store, gb0, Some(bb0), &mut cbuf).unwrap();
    assert_eq!((ba1, ga1), (bb1, gb1));

    let mut dup_chain = make_bootstrap_chain("dup", sha256_bytes(b"factory-seed"));
    dup_chain.differential.cases[1].name = dup_chain.differential.cases[0].name.clone();
    assert!(matches!(
        verify_bootstrap_equivalence(&dup_chain),
        Err(BootstrapError::DuplicateDifferentialCase { .. })
    ));

    // Verify 400+ bit-flip corruptions fail closed identically on decode and verify_encoded_bytes.
    let probe_limit = enc_buf.len().min(420);
    for idx in 0..probe_limit {
        let mut bad = enc_buf.clone();
        bad[idx] ^= 0x80;
        assert!(ToolchainBootstrapStore::decode(&bad).is_err());
        assert!(ToolchainBootstrapStore::verify_encoded_bytes(&bad).is_err());
    }
    // Check rollback truncation edge cases (blank, long non-ASCII, UTF-8 boundary > 128 bytes).
    let long_reason = format!("bad\n\x07_{}", "x".repeat(200));
    let mut store_a = store.clone();
    let mut store_b = store.clone();
    let (slot_a, rcpt_a) = store_a.rollback("   ", 900).unwrap();
    let (slot_b, rcpt_b) = store_b.rollback(&long_reason, 901).unwrap();
    assert_eq!(slot_a, slot_b);
    assert!(rcpt_a.detail.ends_with("operator requested rollback"));
    assert!(rcpt_b.detail.len() <= 256);
    assert!(store.verify_integrity().is_ok());

    // 4. DDC bootstrap encode_into / verify_encoded / JSON escaping / duplicate case parity.
    let (_, _, run_par, _, ledger) = setup_ddc_fixtures();
    assert!(matches!(
        verify_ddc_proof(&run_par),
        Ok(DdcVerdict::VerifiedClean { .. })
    ));
    let mut dup_run = run_par;
    dup_run.stage2_trusted.corpus_cases[1].name =
        dup_run.stage2_trusted.corpus_cases[0].name.clone();
    assert!(matches!(
        verify_ddc_proof(&dup_run),
        Err(DdcError::InvalidTestCorpus(_))
    ));
    let mut ddc_buf = Vec::new();
    ledger.encode_into(&mut ddc_buf).unwrap();
    assert_eq!(ddc_buf, ledger.encode().unwrap());
    let (dg, dtot, dcnt) = DdcCertificateLedger::verify_encoded(&ddc_buf).unwrap();
    assert_eq!(
        (dg, dtot, dcnt),
        (ledger.generation(), ledger.total_recorded(), 1)
    );

    let selftest_rep = ddc_selftest();
    assert!(selftest_rep.ok);
    let err_rep = DdcSelftestReport {
        ok: false,
        checks_passed: 0,
        stage0_seed_bytes: 0,
        clean_ddc_verified: false,
        trojan_detected: false,
        chain_audited: false,
        ledger_crc_verified: false,
        converged_compiler_sha256: [0x11; 32],
        error: Some(String::from("bad\"line\n\t\x01end\\")),
    };
    let mut json_buf = String::new();
    err_rep.write_json_object(&mut json_buf);
    assert_eq!(json_buf, err_rep.to_json_object());
    ledger.write_status_json(7, Some(&err_rep), &mut json_buf);
    assert_eq!(json_buf, ledger.status_json(7, Some(&err_rep)));

    // 400+ bit-flip corruptions fail closed on both DdcCertificateLedger::decode and verify_encoded.
    let ddc_probes = ddc_buf.len().min(420);
    for idx in 0..ddc_probes {
        let mut bad = ddc_buf.clone();
        bad[idx] ^= 0x40;
        assert!(DdcCertificateLedger::decode(&bad).is_err());
        assert!(DdcCertificateLedger::verify_encoded(&bad).is_err());
    }
    let _ = (BootstrapError::NoCandidateStaged, DdcError::EmptyTestCorpus);
}

#[test]
fn zero_alloc_hotpath_10k_bootstraps_pci_gpu() {
    // 1. 10,000 PCI passthrough ECAM/Type-1/MSI/MSI-X/BAR-mapping cycles = 0 heap allocations.
    let mut bus = build_gpu_passthrough_bus();
    let mut be = NoAllocBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let aud = PciAddress::new(0, 1, 1).unwrap();
    let mut bar_out = Vec::with_capacity(16);
    let mut bar_claimed = Vec::with_capacity(16);
    bus.active_mmio_mappings_into(1024 << 20, &mut bar_out, &mut bar_claimed);

    let (p_calls, p_bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000usize {
            let v0 = bus.config_read(gpu, 0x00, AccessWidth::Dword);
            let v1 = bus.config_read(aud, 0x10, AccessWidth::Dword);
            let _ = bus.config_write(gpu, 0x3C, AccessWidth::Byte, (i & 0xF) as u32, &mut be);
            let r_msi = bus.msi_route(gpu).unwrap();
            let r_msix = bus.msix_route(gpu, 0).unwrap();
            let mval = bus
                .msix_table_read(gpu, 0, 0x2008, AccessWidth::Dword)
                .unwrap();
            let _ = bus.msix_table_write(gpu, 0, 0x2008, AccessWidth::Dword, 0x46 + (i as u32 & 1));
            if i < 500 {
                bus.active_mmio_mappings_into(1024 << 20, &mut bar_out, &mut bar_claimed);
                acc = acc.wrapping_add(bar_out.len() as u64);
            }
            acc = acc
                .wrapping_add(u64::from(v0 ^ v1 ^ mval))
                .wrapping_add(u64::from(r_msi.vector) + u64::from(r_msix.vector));
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (p_calls, p_bytes),
        (0, 0),
        "pci_passthrough hotpath allocated {p_calls} times / {p_bytes} bytes"
    );

    // 2. 10,000 GPU fault-controller submit/complete/watchdog/JSON cycles = 0 heap allocations.
    let (mut vas, mut ctrl, clients) = setup_fault_ctrl();
    let mut watchdog_out = Vec::with_capacity(8);
    let mut status_out = String::with_capacity(4096);
    let mut ledger_out = Vec::with_capacity(64);
    ctrl.write_status_json(3_000_000, &mut status_out);
    ctrl.ledger().chronological_into(&mut ledger_out);

    let (g_calls, g_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let (cid, va) = clients[i & 7];
            let access = [(va, 4096u64, GpuAccessKind::Write)];
            let now = 3_000_000 + (i as u64) * 100;
            let sid = ctrl
                .submit(&mut vas, cid, &access, now, Some(500_000))
                .unwrap();
            ctrl.poll_watchdog_into(&mut vas, now + 10, &mut watchdog_out);
            ctrl.complete_submission(cid, sid).unwrap();
            if i < 200 {
                ctrl.ledger().chronological_into(&mut ledger_out);
                ctrl.write_status_json(now, &mut status_out);
                acc = acc.wrapping_add(status_out.len() + ledger_out.len());
            }
            acc = acc.wrapping_add(sid.raw() as usize + watchdog_out.len());
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (g_calls, g_bytes),
        (0, 0),
        "gpu_fault_recovery hotpath allocated {g_calls} times / {g_bytes} bytes"
    );

    // 3. 10,000 toolchain_bootstrap corpus verify, hash chain, encode_into, verify_encoded = 0 allocs.
    let store = setup_bootstrap_store();
    let chain = make_bootstrap_chain("steady", sha256_bytes(b"factory-seed"));
    let mut store_buf = Vec::with_capacity(8192);
    store.encode_into(&mut store_buf).unwrap();

    let (t_calls, t_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let dh = chain.differential.verify().unwrap();
            let ch = chain.chain_provenance_hash();
            let (lg, tg, rc) = ToolchainBootstrapStore::verify_encoded_bytes(&store_buf).unwrap();
            if i < 500 {
                store.encode_into(&mut store_buf).unwrap();
                store.verify_integrity().unwrap();
                acc = acc.wrapping_add(store_buf.len());
            }
            acc =
                acc.wrapping_add(dh[0] as usize + ch[0] as usize + lg as usize + tg as usize + rc);
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (t_calls, t_bytes),
        (0, 0),
        "toolchain_bootstrap hotpath allocated {t_calls} times / {t_bytes} bytes"
    );

    // 4. 10,000 ddc_bootstrap verify_ddc_proof, audit_bootstrap_chain, encode_into, verify_encoded, status JSON = 0 allocs.
    let (spec, _tx, run, links, ledger) = setup_ddc_fixtures();
    let seed_rep = audit_minimal_seed(&spec, b"stage0-clean-transcript").unwrap();
    let mut ddc_buf = Vec::with_capacity(4096);
    ledger.encode_into(&mut ddc_buf).unwrap();
    let mut ddc_json = String::with_capacity(2048);
    let rep_ok = DdcSelftestReport {
        ok: true,
        checks_passed: 5,
        stage0_seed_bytes: seed_rep.binary_bytes_len,
        clean_ddc_verified: true,
        trojan_detected: true,
        chain_audited: true,
        ledger_crc_verified: true,
        converged_compiler_sha256: run.stage2_trusted.compiler_sha256,
        error: None,
    };
    ledger.write_status_json(1, Some(&rep_ok), &mut ddc_json);

    let (d_calls, d_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let verdict = verify_ddc_proof(&run).unwrap();
            let cd = run.stage2_trusted.corpus_digest();
            let chain_res = audit_bootstrap_chain(&seed_rep, &verdict, &links).unwrap();
            if i < 500 {
                ledger.encode_into(&mut ddc_buf).unwrap();
                let (_, _, c) = DdcCertificateLedger::verify_encoded(&ddc_buf).unwrap();
                ledger.write_status_json(i as u64, Some(&rep_ok), &mut ddc_json);
                acc = acc.wrapping_add(ddc_buf.len() + ddc_json.len() + c);
            }
            acc = acc.wrapping_add(cd[0] as usize + chain_res.link_count);
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (d_calls, d_bytes),
        (0, 0),
        "ddc_bootstrap hotpath allocated {d_calls} times / {d_bytes} bytes"
    );
}

#[test]
#[ignore = "Paired --release benchmark; run explicitly with --ignored --nocapture"]
fn bench_bootstraps_pci_gpu_hotpaths() {
    use std::hint::black_box;
    use std::time::Instant;

    // 1. PCI passthrough: `active_mmio_mappings` (owned Vec allocs) vs `active_mmio_mappings_into` (0 alloc).
    let bus = build_gpu_passthrough_bus();
    let mut bar_out = Vec::with_capacity(16);
    let mut bar_claimed = Vec::with_capacity(16);
    bus.active_mmio_mappings_into(1024 << 20, &mut bar_out, &mut bar_claimed);
    let n_pci = 200_000usize;
    let mut psum = 0u64;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for _ in 0..n_pci {
                    let m = bus.active_mmio_mappings(black_box(1024 << 20));
                    psum ^= black_box(m.len() as u64);
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for _ in 0..n_pci {
                    bus.active_mmio_mappings_into(
                        black_box(1024 << 20),
                        &mut bar_out,
                        &mut bar_claimed,
                    );
                    psum ^= black_box(bar_out.len() as u64);
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "pci_active_mmio_mappings_200k[P{}]: owned={:.2} ns/iter vs into_zero_alloc={:.2} ns/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_pci as f64,
            zero_ns as f64 / n_pci as f64,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(psum);

    // 2. GPU fault controller: `status_json` + `poll_watchdog` vs `write_status_json` + `poll_watchdog_into`.
    let (mut vas, mut ctrl, _cids) = setup_fault_ctrl();
    let mut watchdog_out = Vec::with_capacity(8);
    let mut status_out = String::with_capacity(4096);
    ctrl.write_status_json(3_000_000, &mut status_out);
    let n_gpu = 100_000usize;
    let mut gsum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for i in 0..n_gpu {
                    let w = ctrl.poll_watchdog(&mut vas, black_box(3_000_000 + i as u64));
                    let s = ctrl.status_json(black_box(3_000_000 + i as u64));
                    gsum ^= black_box(w.len() + s.len());
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for i in 0..n_gpu {
                    ctrl.poll_watchdog_into(
                        &mut vas,
                        black_box(3_000_000 + i as u64),
                        &mut watchdog_out,
                    );
                    ctrl.write_status_json(black_box(3_000_000 + i as u64), &mut status_out);
                    gsum ^= black_box(watchdog_out.len() + status_out.len());
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "gpu_watchdog_and_status_100k[P{}]: owned={:.2} us/iter vs zero_alloc_into={:.2} us/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_gpu as f64 / 1000.0,
            zero_ns as f64 / n_gpu as f64 / 1000.0,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(gsum);

    // 3. Toolchain bootstrap: `encode` + `decode` vs `encode_into` + `verify_encoded_bytes`, and `commit_store_to` vs `commit_store_to_with_buf`.
    let store = setup_bootstrap_store();
    let mut store_buf = Vec::with_capacity(8192);
    store.encode_into(&mut store_buf).unwrap();
    let n_tc = 20_000usize;
    let mut tsum = 0u64;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for _ in 0..n_tc {
                    let bytes = store.encode().unwrap();
                    let dec = ToolchainBootstrapStore::decode(&bytes).unwrap();
                    tsum ^= black_box(dec.ledger_generation() + bytes.len() as u64);
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for _ in 0..n_tc {
                    store.encode_into(&mut store_buf).unwrap();
                    let (lg, _, rc) =
                        ToolchainBootstrapStore::verify_encoded_bytes(&store_buf).unwrap();
                    tsum ^= black_box(lg + rc as u64);
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "toolchain_encode_verify_20k[P{}]: owned={:.2} us/iter vs zero_alloc_into={:.2} us/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_tc as f64 / 1000.0,
            zero_ns as f64 / n_tc as f64 / 1000.0,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    let io = PreallocEspIo::new();
    let (mut active_bank, mut cur_gen) = commit_store_to(&io, &store, 0, None).unwrap();
    let mut commit_buf = Vec::with_capacity(8192);
    let mut csum = 0u64;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for _ in 0..5_000usize {
                    let (nb, ng) =
                        commit_store_to(&io, &store, cur_gen, Some(active_bank)).unwrap();
                    active_bank = nb;
                    cur_gen = ng;
                    csum ^= black_box(ng);
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for _ in 0..5_000usize {
                    let (nb, ng) = commit_store_to_with_buf(
                        &io,
                        &store,
                        cur_gen,
                        Some(active_bank),
                        &mut commit_buf,
                    )
                    .unwrap();
                    active_bank = nb;
                    cur_gen = ng;
                    csum ^= black_box(ng);
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "toolchain_commit_two_bank_5k[P{}]: owned={:.2} us/iter vs buf_reuse={:.2} us/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / 5_000.0 / 1000.0,
            zero_ns as f64 / 5_000.0 / 1000.0,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(tsum ^ csum);

    // 4. DDC certificate ledger + status JSON: owned `encode`+`decode`+`status_json` vs zero-alloc `_into`/`verify_encoded`/`write_status_json`.
    let (_, _, run, _, ledger) = setup_ddc_fixtures();
    let rep_ok = DdcSelftestReport {
        ok: true,
        checks_passed: 5,
        stage0_seed_bytes: 123,
        clean_ddc_verified: true,
        trojan_detected: true,
        chain_audited: true,
        ledger_crc_verified: true,
        converged_compiler_sha256: run.stage2_trusted.compiler_sha256,
        error: None,
    };
    let mut ddc_buf = Vec::with_capacity(4096);
    ledger.encode_into(&mut ddc_buf).unwrap();
    let mut ddc_json = String::with_capacity(2048);
    ledger.write_status_json(1, Some(&rep_ok), &mut ddc_json);
    let n_ddc = 20_000usize;
    let mut dsum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for i in 0..n_ddc {
                    let bytes = ledger.encode().unwrap();
                    let dec = DdcCertificateLedger::decode(&bytes).unwrap();
                    let js = dec.status_json(i as u64, Some(&rep_ok));
                    dsum ^= black_box(bytes.len() + js.len());
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for i in 0..n_ddc {
                    ledger.encode_into(&mut ddc_buf).unwrap();
                    let (_, _, c) = DdcCertificateLedger::verify_encoded(&ddc_buf).unwrap();
                    ledger.write_status_json(i as u64, Some(&rep_ok), &mut ddc_json);
                    dsum ^= black_box(ddc_buf.len() + c + ddc_json.len());
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "ddc_encode_verify_status_20k[P{}]: owned={:.2} us/iter vs zero_alloc_into={:.2} us/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_ddc as f64 / 1000.0,
            zero_ns as f64 / n_ddc as f64 / 1000.0,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(dsum);
}
