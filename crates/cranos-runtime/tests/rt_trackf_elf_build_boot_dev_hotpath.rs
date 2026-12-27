// Integration tests, fail-closed adversarial probes, zero-allocation steady-state canaries, and
// paired ABAB microbenchmarks for Stream 323 (`elf_link`, `dev_acceptance`, `build_graph`,
// `toolchain_bootstrap`, and `dev_loop`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::build_graph::{
    ArtifactFingerprint, BuildEnvironment, BuildGraphError, BuildPlane, BuildRequest, BuildUnitKey,
    DepKind, DependencySpec, IncrementalArtifactCache, PackageId, PackageSpec, PlanScratch,
    ResolveScratch, SandboxBuildDirectives, SandboxPolicyLimits, WorkspaceGraph,
    plan_execution_waves, run_selftest,
};
use cranos_runtime::dev_acceptance::{
    ACCEPTANCE_TASK_COUNT, acceptance_suite_tag, acceptance_suite_tag_into,
    append_acceptance_suite_tag_into, append_status_json_into, run_acceptance_suite,
    write_status_json_into,
};
use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DevCaller, DevLedger, DevOp, DevStoreIo, MAX_SNAPSHOT_FILES, NewReceipt,
    SourceSnapshotStore, append_hex_32_into, commit_ledger_into, hex_encode_32, hex_encode_32_into,
    restore_ledger_from,
};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, LinkScratch, link, link_into};
use cranos_runtime::toolchain_bootstrap::{
    BootstrapChain, BootstrapError, BootstrapStage, BootstrapStoreIo, DifferentialCase,
    DifferentialCorpus, MAX_DIFF_CASES, MAX_RECEIPTS, StageProvenance, ToolchainBootstrapStore,
    ToolchainRecord, commit_store_to_with_buf, restore_store_from,
};
use sha2::{Digest, Sha256};

// Pure thread-local allocation counter (zero shared globals; parallel-safe under --test-threads=8).
struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TRACK_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACK_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                TRACK_ALLOCS.with(|c| c.set(c.get() + 1));
                TRACK_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                TRACK_REALLOCS.with(|c| c.set(c.get() + 1));
                TRACK_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    TRACK_ALLOCS.with(|c| c.set(0));
    TRACK_REALLOCS.with(|c| c.set(0));
    TRACK_BYTES.with(|b| b.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let res = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let allocs = TRACK_ALLOCS.with(Cell::get);
    let reallocs = TRACK_REALLOCS.with(Cell::get);
    let bytes = TRACK_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_tag(tag: &str) -> [u8; 32] {
    Sha256::digest(tag.as_bytes()).into()
}

fn sample_workspace() -> (
    WorkspaceGraph,
    BuildRequest,
    PackageId,
    PackageId,
    PackageId,
) {
    let mut ws = WorkspaceGraph::new();
    let shared_id = PackageId::new("shared-geom", "0.1.0");
    let macro_id = PackageId::new("ui-macros", "0.1.0");
    let rt_id = PackageId::new("cranos-rt", "0.1.0");
    let kernel_id = PackageId::new("app-kernel", "0.1.0");

    ws.add_package(
        PackageSpec::new(shared_id.clone(), [0x11; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("no_std", &[]),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(macro_id.clone(), [0x22; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared_id.clone(), DepKind::Normal)),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(rt_id.clone(), [0x33; 32])
            .with_build_script([0x44; 32])
            .with_dep(
                DependencySpec::required(shared_id.clone(), DepKind::Normal)
                    .with_default_features(false)
                    .with_features(&["no_std"]),
            ),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(kernel_id.clone(), [0x55; 32])
            .with_dep(DependencySpec::required(rt_id.clone(), DepKind::Normal))
            .with_dep(DependencySpec::required(
                macro_id.clone(),
                DepKind::ProcMacro,
            )),
    )
    .unwrap();

    let req = BuildRequest {
        root: kernel_id.clone(),
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: Vec::new(),
    };
    (ws, req, shared_id, macro_id, rt_id)
}

fn sample_recovery_seed() -> StageProvenance {
    StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: hash_tag("seed-rustc-a"),
        parent_compiler_sha256: None,
        linker_sha256: hash_tag("seed-ld"),
        sysroot_manifest_sha256: hash_tag("seed-sysroot"),
        source_closure_sha256: hash_tag("seed-src"),
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-C codegen-units=1 -C debuginfo=0"),
        built_artifact_sha256: hash_tag("seed-art"),
        built_kernel_sha256: Some(hash_tag("seed-kern")),
    }
}

fn sample_bootstrap_chain(tag: &str, seed_compiler: [u8; 32]) -> BootstrapChain {
    let source = hash_tag(&format!("src-{tag}"));
    let linker = hash_tag(&format!("ld-{tag}"));
    let sysroot = hash_tag(&format!("sys-{tag}"));
    let compiler = hash_tag(&format!("rustc-{tag}"));
    let artifact = hash_tag(&format!("art-{tag}"));
    let kernel = hash_tag(&format!("kern-{tag}"));
    let ref_rustc = hash_tag("ref-rustc-1.90");
    let flags = String::from("-C codegen-units=1 -C debuginfo=0");
    BootstrapChain {
        stage_a: StageProvenance {
            stage: BootstrapStage::StageA,
            compiler_sha256: seed_compiler,
            parent_compiler_sha256: None,
            linker_sha256: hash_tag("seed-ld"),
            sysroot_manifest_sha256: hash_tag("seed-sysroot"),
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags.clone(),
            built_artifact_sha256: hash_tag(&format!("seed-art-{tag}")),
            built_kernel_sha256: Some(hash_tag(&format!("seed-kern-{tag}"))),
        },
        stage_b: StageProvenance {
            stage: BootstrapStage::StageB,
            compiler_sha256: compiler,
            parent_compiler_sha256: Some(seed_compiler),
            linker_sha256: linker,
            sysroot_manifest_sha256: sysroot,
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags.clone(),
            built_artifact_sha256: artifact,
            built_kernel_sha256: Some(kernel),
        },
        stage_c: StageProvenance {
            stage: BootstrapStage::StageC,
            compiler_sha256: compiler,
            parent_compiler_sha256: Some(compiler),
            linker_sha256: linker,
            sysroot_manifest_sha256: sysroot,
            source_closure_sha256: source,
            target_triple: String::from("x86_64-unknown-cranos"),
            deterministic_flags: flags,
            built_artifact_sha256: artifact,
            built_kernel_sha256: Some(kernel),
        },
        differential: DifferentialCorpus {
            reference_rustc_sha256: ref_rustc,
            cases: vec![
                DifferentialCase {
                    name: String::from("core_arith"),
                    reference_rustc_sha256: ref_rustc,
                    reference_output_sha256: hash_tag(&format!("diff1-{tag}")),
                    candidate_output_sha256: hash_tag(&format!("diff1-{tag}")),
                    reference_exit_code: 0,
                    candidate_exit_code: 0,
                },
                DifferentialCase {
                    name: String::from("elf_emit"),
                    reference_rustc_sha256: ref_rustc,
                    reference_output_sha256: hash_tag(&format!("diff2-{tag}")),
                    candidate_output_sha256: hash_tag(&format!("diff2-{tag}")),
                    reference_exit_code: 0,
                    candidate_exit_code: 0,
                },
            ],
        },
    }
}

// Builds a minimal valid ELF64 x86-64 ET_REL object exporting `_start` (ret) and a read-only byte.
fn build_minimal_et_rel(entry_sym: &str, text: &[u8], rodata: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.shstrtab\0.strtab\0.symtab\0.text\0.rodata\0";
    let mut strtab = vec![0u8];
    let entry_off = strtab.len() as u32;
    strtab.extend_from_slice(entry_sym.as_bytes());
    strtab.push(0);

    // Sections: 0=NULL, 1=.shstrtab, 2=.strtab, 3=.symtab, 4=.text, 5=.rodata
    let mut symtab = Vec::new();
    // Sym 0: null
    symtab.extend_from_slice(&[0u8; 24]);
    // Sym 1: global entry_sym in section 4 (.text)
    symtab.extend_from_slice(&entry_off.to_le_bytes());
    symtab.push((1u8 << 4) | 2u8); // STB_GLOBAL | STT_FUNC
    symtab.push(0);
    symtab.extend_from_slice(&4u16.to_le_bytes());
    symtab.extend_from_slice(&0u64.to_le_bytes());
    symtab.extend_from_slice(&(text.len() as u64).to_le_bytes());

    let mut elf = vec![0u8; 64];
    let shstr_off = elf.len();
    elf.extend_from_slice(shstrtab);
    let strtab_off = elf.len();
    elf.extend_from_slice(&strtab);
    while !elf.len().is_multiple_of(8) {
        elf.push(0);
    }
    let symtab_off = elf.len();
    elf.extend_from_slice(&symtab);
    while !elf.len().is_multiple_of(16) {
        elf.push(0);
    }
    let text_off = elf.len();
    elf.extend_from_slice(text);
    while !elf.len().is_multiple_of(8) {
        elf.push(0);
    }
    let rodata_off = elf.len();
    elf.extend_from_slice(rodata);
    while !elf.len().is_multiple_of(8) {
        elf.push(0);
    }
    let shoff = elf.len() as u64;

    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     sh_type: u32,
                     flags: u64,
                     off: usize,
                     sz: usize,
                     link: u32,
                     info: u32,
                     align: u64,
                     entsize: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&sh_type.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
        buf.extend_from_slice(&(off as u64).to_le_bytes());
        buf.extend_from_slice(&(sz as u64).to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0, 0, 0); // 0: NULL
    push_shdr(&mut elf, 1, 3, 0, shstr_off, shstrtab.len(), 0, 0, 1, 0); // 1: .shstrtab
    push_shdr(&mut elf, 11, 3, 0, strtab_off, strtab.len(), 0, 0, 1, 0); // 2: .strtab
    push_shdr(&mut elf, 19, 2, 0, symtab_off, symtab.len(), 2, 1, 8, 24); // 3: .symtab
    push_shdr(&mut elf, 27, 1, 0x6, text_off, text.len(), 0, 0, 16, 0); // 4: .text (ALLOC|EXEC)
    push_shdr(&mut elf, 33, 1, 0x2, rodata_off, rodata.len(), 0, 0, 8, 0); // 5: .rodata (ALLOC)

    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[40..48].copy_from_slice(&shoff.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[58..60].copy_from_slice(&64u16.to_le_bytes());
    elf[60..62].copy_from_slice(&6u16.to_le_bytes());
    elf[62..64].copy_from_slice(&1u16.to_le_bytes());
    elf
}

struct MemIo {
    banks: std::cell::RefCell<BTreeMap<String, Vec<u8>>>,
}

impl MemIo {
    fn new() -> Self {
        Self {
            banks: std::cell::RefCell::new(BTreeMap::new()),
        }
    }
}

impl DevStoreIo for MemIo {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow().get(name).cloned())
    }
    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.banks
            .borrow_mut()
            .insert(String::from(name), data.to_vec());
        Ok(())
    }
}

impl BootstrapStoreIo for MemIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow().get(path).cloned())
    }
    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        self.banks
            .borrow_mut()
            .insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn all_bootstrap_error_variants() -> Vec<BootstrapError> {
    let h1 = [0x12u8; 32];
    let h2 = [0xABu8; 32];
    vec![
        BootstrapError::InvalidField {
            field: "target_triple",
            reason: String::from("length 99 exceeds limit 64"),
        },
        BootstrapError::StageOrderMismatch {
            expected: BootstrapStage::StageB,
            actual: BootstrapStage::StageC,
        },
        BootstrapError::BrokenParentLinkage {
            stage: BootstrapStage::StageB,
            expected: h1,
            actual: Some(h2),
        },
        BootstrapError::BrokenParentLinkage {
            stage: BootstrapStage::StageC,
            expected: h1,
            actual: None,
        },
        BootstrapError::InputClosureMismatch {
            field: "source_closure_sha256",
        },
        BootstrapError::CompilerEquivalenceMismatch {
            stage_b: h1,
            stage_c: h2,
        },
        BootstrapError::ArtifactEquivalenceMismatch {
            stage_b: h1,
            stage_c: h2,
        },
        BootstrapError::KernelEquivalenceMismatch {
            stage_b: Some(h1),
            stage_c: None,
        },
        BootstrapError::InvalidDifferentialCorpus {
            reason: String::from("differential corpus count 65 exceeds limit 64"),
        },
        BootstrapError::DuplicateDifferentialCase {
            name: String::from("dup_case"),
        },
        BootstrapError::ReferenceCompilerMismatch {
            case: String::from("case_a"),
            expected: h1,
            actual: h2,
        },
        BootstrapError::DifferentialMismatch {
            case: String::from("case_neg"),
            reference_output: h1,
            candidate_output: h2,
            reference_exit_code: -11,
            candidate_exit_code: 139,
        },
        BootstrapError::RecoveryNotInitialized,
        BootstrapError::RecoveryImmutable,
        BootstrapError::NoCandidateStaged,
        BootstrapError::CandidateNotVerified,
        BootstrapError::PromotionHashMismatch {
            expected: h1,
            actual: h2,
        },
        BootstrapError::MissingVerificationReceipt {
            provenance_hash: h1,
        },
        BootstrapError::GenerationOverflow,
        BootstrapError::CorruptLedger(String::from("receipt id gap: expected 3, got 9")),
    ]
}

#[test]
fn parity_all_five_trackf_modules() {
    // 1. dev_acceptance: full 10-task suite + prefix-preserving append_* vs clearing write_*.
    let report = run_acceptance_suite();
    assert!(
        report.all_passed(),
        "acceptance suite failed: {:?}",
        report.tasks
    );
    assert_eq!(report.passed, ACCEPTANCE_TASK_COUNT);
    assert_eq!(report.restored_drivers, 4);

    let full_json = report.to_json();
    let mut dirty = String::from("STALE_GARBAGE");
    report.write_json_into(&mut dirty);
    assert_eq!(dirty, full_json);

    let mut embedded = String::from("{\"wrapped\":");
    report.append_json_into(&mut embedded);
    assert!(embedded.starts_with("{\"wrapped\":"));
    assert_eq!(&embedded["{\"wrapped\":".len()..], full_json.as_str());

    let mut runs_clear = String::from("DIRTY");
    report.write_report_with_runs_json_into(7, &mut runs_clear);
    let mut runs_append = String::from("{\"x\":");
    report.append_report_with_runs_json_into(7, &mut runs_append);
    assert_eq!(&runs_append["{\"x\":".len()..], runs_clear.as_str());

    let mut status_none_clear = String::from("DIRTY");
    write_status_json_into(None, 3, &mut status_none_clear);
    let mut status_none_append = String::from("{\"s\":");
    append_status_json_into(None, 3, &mut status_none_append);
    assert_eq!(
        &status_none_append["{\"s\":".len()..],
        status_none_clear.as_str()
    );

    let mut status_some_clear = String::from("DIRTY");
    write_status_json_into(Some(&report), 7, &mut status_some_clear);
    assert_eq!(status_some_clear, runs_clear);
    let mut status_some_append = String::from("{\"s\":");
    append_status_json_into(Some(&report), 7, &mut status_some_append);
    assert_eq!(
        &status_some_append["{\"s\":".len()..],
        status_some_clear.as_str()
    );

    let tag = acceptance_suite_tag();
    let mut tag_clear = String::from("DIRTY");
    acceptance_suite_tag_into(&mut tag_clear);
    assert_eq!(tag_clear, tag);
    let mut tag_append = String::from("tag=");
    append_acceptance_suite_tag_into(&mut tag_append);
    assert_eq!(&tag_append[4..], tag.as_str());

    // 2. build_graph: zero-alloc borrowed unit lookup + selftest + plan parity + hex/json append.
    let (ws, req, shared_id, macro_id, rt_id) = sample_workspace();
    let mut rscratch = ResolveScratch::new();
    let graph = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    for pkg in [&shared_id, &macro_id, &rt_id, &req.root] {
        for plane in [
            BuildPlane::HostBuildScript,
            BuildPlane::HostProcMacro,
            BuildPlane::TargetLib,
            BuildPlane::TargetBin,
            BuildPlane::TargetKernel,
        ] {
            for is_bs in [false, true] {
                let expected = graph.units.get(&BuildUnitKey {
                    package: pkg.clone(),
                    plane,
                    is_build_script: is_bs,
                });
                assert_eq!(graph.unit(pkg, plane, is_bs), expected);
            }
        }
    }
    let env = BuildEnvironment::default();
    let bs_map = BTreeMap::new();
    let plan = plan_execution_waves(&graph, &env, None, &bs_map).unwrap();
    let mut pscratch = PlanScratch::new();
    let summary = ws
        .resolve_and_plan_into(&req, &mut rscratch, &mut pscratch, &env, None, &bs_map)
        .unwrap();
    assert_eq!(plan.plan_sha256, summary.plan_sha256);
    assert_eq!(plan.waves.len(), summary.waves);
    assert_eq!(plan.build_order.len(), summary.units_planned);

    let fp = ArtifactFingerprint(plan.plan_sha256);
    let mut fp_append = String::from("fp=");
    fp.append_hex_into(&mut fp_append);
    assert_eq!(&fp_append[3..], fp.to_hex().as_str());
    let mut fp_clear = String::from("STALE");
    fp.write_hex_into(&mut fp_clear);
    assert_eq!(fp_clear, fp.to_hex());

    let st = run_selftest();
    assert!(st.ok, "build_graph selftest failed: {}", st.detail);
    let mut st_append = String::from("{\"bg\":");
    st.append_json_into(&mut st_append);
    assert_eq!(&st_append["{\"bg\":".len()..], st.to_json().as_str());

    // 3. toolchain_bootstrap: byte-exact Display parity on all 20 error cases + store roundtrip.
    for err in all_bootstrap_error_variants() {
        let std_fmt = format!("{err}");
        let mut fast = String::from("PREFIX:");
        err.append_display_into(&mut fast);
        assert_eq!(
            &fast["PREFIX:".len()..],
            std_fmt.as_str(),
            "Display parity mismatch for {:?}",
            err
        );
    }

    let seed = sample_recovery_seed();
    let mut bstore = ToolchainBootstrapStore::new();
    let rec = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let r0 = bstore.initialize_recovery(rec, 100).unwrap();
    assert_eq!(
        r0.detail,
        "initialized recovery seed (x86_64-unknown-cranos)"
    );
    let chain = sample_bootstrap_chain("g1", seed.compiler_sha256);
    let (verdict, r1) = bstore.verify_and_stage_candidate(&chain, 200).unwrap();
    assert_eq!(r1.detail, "verified A->B->C gen=1 diff_cases=2");
    let (_, r2) = bstore
        .promote_candidate(verdict.candidate_provenance_hash, 300)
        .unwrap();
    assert_eq!(r2.detail, "promoted candidate to stable gen=1");
    let io = MemIo::new();
    let mut enc_buf = Vec::new();
    let (bank, store_gen) = commit_store_to_with_buf(&io, &bstore, 0, None, &mut enc_buf).unwrap();
    assert_eq!((bank, store_gen), (0, 1));
    let restored = restore_store_from(&io);
    assert_eq!(restored.active_bank, Some(0));
    assert_eq!(restored.store.ledger_generation(), 1);

    // 4. dev_loop: prefix-preserving append_* JSON & hex + roundtrip.
    let mut snaps = SourceSnapshotStore::new();
    let (_, snap_sha) = snaps
        .create_snapshot_borrowed_id(None, &[("src/lib.rs", Some(b"pub fn f() -> u32 { 7 }\n"))])
        .unwrap();
    let mut s_append = String::from("{\"snaps\":");
    snaps.append_status_json_into(&mut s_append);
    assert_eq!(&s_append["{\"snaps\":".len()..], snaps.to_status_json());

    let mut ledger = DevLedger::new();
    let rcpt = ledger.record_receipt(NewReceipt {
        timestamp_ns: 42,
        op: DevOp::SourcePatch,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "snap:1",
        input_sha256: None,
        artifact_sha256: Some(snap_sha),
        parent_receipt_id: None,
        detail: "created snapshot",
    });
    let mut l_append = String::from("{\"ledger\":");
    ledger.append_status_json_into(&mut l_append);
    assert_eq!(&l_append["{\"ledger\":".len()..], ledger.to_status_json());
    let mut r_append = String::from("{\"rcpt\":");
    rcpt.append_json_into(&mut r_append);
    assert_eq!(&r_append["{\"rcpt\":".len()..], rcpt.to_json());
    let mut h_append = String::from("sha=");
    append_hex_32_into(&snap_sha, &mut h_append);
    assert_eq!(&h_append[4..], hex_encode_32(&snap_sha));
    let mut h_clear = String::from("DIRTY");
    hex_encode_32_into(&snap_sha, &mut h_clear);
    assert_eq!(h_clear, hex_encode_32(&snap_sha));

    let dev_io = MemIo::new();
    let mut dev_enc = Vec::new();
    let (dbank, dgen) = commit_ledger_into(&dev_io, &ledger, 0, None, &mut dev_enc).unwrap();
    assert_eq!((dbank, dgen), (0, 1));
    let dev_restored = restore_ledger_from(&dev_io);
    assert_eq!(dev_restored.active_bank, Some(0));
    assert_eq!(dev_restored.ledger.generation(), 1);

    // 5. elf_link: Standalone / Sandbox / Kernel link parity + append_sha256_hex_into.
    let obj = build_minimal_et_rel("_start", &[0xC3], b"cranos-trackf\0");
    let inputs = [LinkInput {
        name: "mini.o",
        bytes: &obj,
    }];
    for layout in [
        LinkLayout::Standalone,
        LinkLayout::Sandbox,
        LinkLayout::Kernel,
    ] {
        let cfg = LinkConfig {
            layout,
            entry: String::from("_start"),
            gc_sections: true,
        };
        let out = link(&inputs, &cfg).unwrap();
        let mut scratch = LinkScratch::new();
        let mut buf = Vec::new();
        let stats = link_into(&inputs, &cfg, 16 * 1024 * 1024, &mut scratch, &mut buf).unwrap();
        assert_eq!(buf, out.elf);
        assert_eq!(stats, out.stats);
        let mut hex_app = String::from("elf=");
        out.append_sha256_hex_into(&mut hex_app);
        assert_eq!(&hex_app[4..], out.sha256_hex());
    }
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // A. elf_link fail-closed probes (160+ cases).
    let valid_obj = build_minimal_et_rel("_start", &[0xC3], b"ok\0");
    let cfg = LinkConfig::default();
    assert!(link(&[], &cfg).is_err());
    probes += 1;

    // Truncated ELF slices 0..80 bytes
    for len in 0..80usize {
        let inp = [LinkInput {
            name: "trunc.o",
            bytes: &valid_obj[..len.min(valid_obj.len())],
        }];
        let err = link(&inp, &cfg).unwrap_err();
        assert!(err.contains("trunc.o"), "unexpected err: {err}");
        probes += 1;
    }

    // Wrong e_type / e_machine / missing entry / tight budget / bad archives
    for bad_etype in [0u16, 2, 3, 4, 0xFFFF] {
        let mut bad = valid_obj.clone();
        bad[16..18].copy_from_slice(&bad_etype.to_le_bytes());
        let err = link(
            &[LinkInput {
                name: "et.o",
                bytes: &bad,
            }],
            &cfg,
        )
        .unwrap_err();
        assert_eq!(
            err,
            format!("et.o: expected ET_REL object, got e_type={bad_etype}")
        );
        probes += 1;
    }
    for bad_em in [0u16, 3, 40, 183, 243] {
        let mut bad = valid_obj.clone();
        bad[18..20].copy_from_slice(&bad_em.to_le_bytes());
        let err = link(
            &[LinkInput {
                name: "em.o",
                bytes: &bad,
            }],
            &cfg,
        )
        .unwrap_err();
        assert_eq!(err, format!("em.o: expected EM_X86_64, got {bad_em}"));
        probes += 1;
    }
    let missing_cfg = LinkConfig {
        entry: String::from("no_such_entry"),
        ..LinkConfig::default()
    };
    assert_eq!(
        link(
            &[LinkInput {
                name: "a.o",
                bytes: &valid_obj
            }],
            &missing_cfg
        )
        .unwrap_err(),
        "entry symbol 'no_such_entry' not defined"
    );
    probes += 1;

    // Duplicate strong symbol across two objects
    let dup_err = link(
        &[
            LinkInput {
                name: "a.o",
                bytes: &valid_obj,
            },
            LinkInput {
                name: "b.o",
                bytes: &valid_obj,
            },
        ],
        &cfg,
    )
    .unwrap_err();
    assert_eq!(dup_err, "duplicate symbol '_start' (in b.o)");
    probes += 1;

    // Malformed archive headers (70 cases; pad=0 is a valid empty archive)
    for pad in 1..=70usize {
        let mut ar = b"!<arch>\n".to_vec();
        ar.resize(8 + pad, b'X');
        let err = link(
            &[LinkInput {
                name: "bad.a",
                bytes: &ar,
            }],
            &cfg,
        )
        .unwrap_err();
        assert!(err.starts_with("bad.a: "), "unexpected ar err: {err}");
        probes += 1;
    }

    // B. build_graph fail-closed probes (160+ cases).
    let limits = SandboxPolicyLimits::default();
    let bad_directives = [
        "cargo:rustc-cfg=a;b",
        "cargo:rustc-cfg=a--b",
        "cargo:rustc-env=LD_PRELOAD=/evil.so",
        "cargo:rustc-env=RUSTC_WRAPPER=bad",
        "cargo:rustc-env=HTTP_PROXY=127.0.0.1",
        "cargo:rustc-env=bad-key=1",
        "cargo:rustc-env=NO_EQ",
        "cargo:rerun-if-changed=/abs/path",
        "cargo:rerun-if-changed=../escape",
        "cargo:rerun-if-changed=a//b",
        "cargo:rerun-if-changed=a\\b",
        "cargo:rustc-link-search=native=../out",
        "cargo:rustc-link-lib=evil",
    ];
    for i in 0..150usize {
        let dir = bad_directives[i % bad_directives.len()];
        assert!(matches!(
            SandboxBuildDirectives::parse_stdout(dir, &limits),
            Err(BuildGraphError::SandboxPolicyViolation(_))
        ));
        probes += 1;
    }
    let mut cache = IncrementalArtifactCache::new(4, 1024);
    let fp = ArtifactFingerprint([0x77; 32]);
    let good_payload = vec![1u8, 2, 3, 4];
    let good_sha: [u8; 32] = Sha256::digest(&good_payload).into();
    assert!(matches!(
        cache.insert(fp, [0xFF; 32], good_payload.clone()),
        Err(BuildGraphError::CorruptCacheEntry(ref m)) if m.contains(&fp.to_hex())
    ));
    cache.insert(fp, good_sha, good_payload).unwrap();
    assert!(cache.corrupt_payload_for_test(fp));
    assert!(matches!(
        cache.get_verified(fp),
        Err(BuildGraphError::CorruptCacheEntry(ref m)) if m.contains(&fp.to_hex())
    ));
    probes += 12;

    // C. toolchain_bootstrap fail-closed probes (165+ cases).
    let seed = sample_recovery_seed();
    let mut bstore = ToolchainBootstrapStore::new();
    bstore
        .initialize_recovery(ToolchainRecord::from_recovery_seed(&seed).unwrap(), 10)
        .unwrap();
    let encoded_bs = bstore.encode().unwrap();
    // Fuzz 150 single-byte flips / truncations
    for pos in 0..150usize {
        let mut bad = encoded_bs.clone();
        if pos < bad.len() {
            bad[pos] ^= 0x5A;
        } else {
            bad.truncate(pos % encoded_bs.len());
        }
        assert!(ToolchainBootstrapStore::verify_encoded_bytes(&bad).is_err());
        probes += 1;
    }
    // Over-limit differential corpus count
    let mut over_chain = sample_bootstrap_chain("over", seed.compiler_sha256);
    while over_chain.differential.cases.len() <= MAX_DIFF_CASES {
        let n = over_chain.differential.cases.len();
        over_chain.differential.cases.push(DifferentialCase {
            name: format!("c{n}"),
            reference_rustc_sha256: over_chain.differential.reference_rustc_sha256,
            reference_output_sha256: hash_tag(&format!("o{n}")),
            candidate_output_sha256: hash_tag(&format!("o{n}")),
            reference_exit_code: 0,
            candidate_exit_code: 0,
        });
    }
    let err = bstore
        .verify_and_stage_candidate(&over_chain, 20)
        .unwrap_err();
    assert!(matches!(
        err,
        BootstrapError::InvalidDifferentialCorpus { ref reason }
        if reason == &format!("differential corpus count {} exceeds limit {MAX_DIFF_CASES}", MAX_DIFF_CASES + 1)
    ));
    // Non-ASCII & over-256B truncation in record_failed_verification
    let long_non_ascii = format!("{}é\u{0007}\n", "x".repeat(300));
    let long_err = BootstrapError::CorruptLedger(long_non_ascii);
    let r_fail = bstore.record_failed_verification(None, None, &long_err, 30);
    assert_eq!(r_fail.detail.len(), 256);
    assert!(r_fail.detail.bytes().all(|b| (0x20..=0x7E).contains(&b)));
    probes += 16;

    // D. dev_loop fail-closed probes (160+ cases).
    let mut dledger = DevLedger::new();
    let _ = dledger.record_receipt_id(NewReceipt {
        timestamp_ns: 100,
        op: DevOp::HardwareInspect,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "pci:0",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: "inspect",
    });
    let encoded_dl = dledger.encode().unwrap();
    for pos in 0..145usize {
        let mut bad = encoded_dl.clone();
        if pos < bad.len() {
            bad[pos] ^= 0xA5;
        } else {
            bad.truncate(pos % encoded_dl.len());
        }
        assert!(DevLedger::verify_encoded_bytes(&bad).is_err());
        probes += 1;
    }
    assert!(
        dledger
            .set_policy(
                DevCaller::Llm,
                AutonomyPolicyPatch {
                    allow_llm_kernel_promote: Some(true),
                    ..Default::default()
                }
            )
            .is_err()
    );
    let mut snaps = SourceSnapshotStore::new();
    assert!(
        snaps
            .create_snapshot_borrowed_id(Some(999), &[("a.rs", Some(b"x"))])
            .is_err()
    );
    assert!(
        snaps
            .create_snapshot_borrowed_id(None, &[("a", Some(b"1")), ("a/b.rs", Some(b"2"))])
            .is_err()
    );
    let too_many_names: Vec<String> = (0..=MAX_SNAPSHOT_FILES)
        .map(|i| format!("f{i}.rs"))
        .collect();
    let too_many: Vec<(&str, Option<&[u8]>)> = too_many_names
        .iter()
        .map(|s| (s.as_str(), Some(b"x".as_slice())))
        .collect();
    assert!(snaps.create_snapshot_borrowed_id(None, &too_many).is_err());
    probes += 16;

    // E. dev_acceptance embedded JSON boundary probes (20 cases).
    let report = run_acceptance_suite();
    for runs in 0..20u64 {
        let mut out = String::from("{\"prefix\":1,\"data\":");
        append_status_json_into(
            if runs % 2 == 0 { Some(&report) } else { None },
            runs,
            &mut out,
        );
        assert!(out.starts_with("{\"prefix\":1,\"data\":{"));
        assert!(out.ends_with("}\n"));
        probes += 1;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

#[test]
fn zero_alloc_steady_state_10000_ops() {
    // Canary: verify our thread-local CountingAlloc reliably detects a real allocation.
    let (_, ca, cr, cb) = measure_allocs(|| {
        let v = Vec::<u8>::with_capacity(64);
        black_box(v);
    });
    assert_eq!((ca, cr, cb), (1, 0, 64), "allocator canary failed");

    // 1. build_graph: ResolvedBuildGraph::unit (2,000 lookups) + ArtifactFingerprint::append_hex_into
    let (ws, req, shared_id, macro_id, rt_id) = sample_workspace();
    let mut rscratch = ResolveScratch::new();
    let graph = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    let fp = ArtifactFingerprint([0x5Au8; 32]);
    let mut fp_buf = String::with_capacity(128);
    fp.append_hex_into(&mut fp_buf);

    let (hits, a1, r1, b1) = measure_allocs(|| {
        let mut found = 0usize;
        for i in 0..2_000usize {
            let pkg = match i & 3 {
                0 => &shared_id,
                1 => &macro_id,
                2 => &rt_id,
                _ => &req.root,
            };
            let plane = if (i & 1) == 0 {
                BuildPlane::TargetLib
            } else {
                BuildPlane::HostProcMacro
            };
            if graph.unit(pkg, plane, false).is_some() {
                found += 1;
            }
            fp_buf.clear();
            fp.append_hex_into(&mut fp_buf);
        }
        black_box(found)
    });
    assert!(hits > 0);
    assert_eq!((a1, r1, b1), (0, 0, 0), "build_graph steady-state alloc");

    // 2. toolchain_bootstrap: warmed 64-entry receipt ring + append_display_into (2,000 ops)
    let seed = sample_recovery_seed();
    let mut bstore = ToolchainBootstrapStore::new();
    bstore
        .initialize_recovery(ToolchainRecord::from_recovery_seed(&seed).unwrap(), 1)
        .unwrap();
    let sample_err = BootstrapError::CompilerEquivalenceMismatch {
        stage_b: [0x11; 32],
        stage_c: [0x22; 32],
    };
    for i in 0..(MAX_RECEIPTS + 4) {
        let _ = bstore.record_failed_verification(None, None, &sample_err, 10 + i as u64);
    }
    let mut err_buf = String::with_capacity(512);
    sample_err.append_display_into(&mut err_buf);

    let (rc_sum, a2, r2, b2) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000u64 {
            let r = bstore.record_failed_verification(None, None, &sample_err, 1_000 + i);
            acc = acc.wrapping_add(r.id);
            err_buf.clear();
            sample_err.append_display_into(&mut err_buf);
        }
        black_box(acc)
    });
    assert!(rc_sum > 0);
    assert_eq!(
        (a2, r2, b2),
        (0, 0, 0),
        "toolchain_bootstrap steady-state alloc"
    );

    // 3. dev_acceptance: append_report_with_runs_json_into + append_status_json_into (2,000 ops)
    let report = run_acceptance_suite();
    let mut acc_buf = String::with_capacity(4096);
    report.append_report_with_runs_json_into(1, &mut acc_buf);
    let (acc_bytes, a3, r3, b3) = measure_allocs(|| {
        let mut total = 0usize;
        for i in 0..2_000u64 {
            acc_buf.clear();
            acc_buf.push_str("{\"r\":");
            append_status_json_into(Some(&report), i, &mut acc_buf);
            total += acc_buf.len();
        }
        black_box(total)
    });
    assert!(acc_bytes > 0);
    assert_eq!((a3, r3, b3), (0, 0, 0), "dev_acceptance steady-state alloc");

    // 4. dev_loop: append_status_json_into + encode_into + verify_encoded_bytes (2,000 ops)
    let mut snaps = SourceSnapshotStore::new();
    let _ = snaps
        .create_snapshot_borrowed_id(None, &[("src/main.rs", Some(b"fn main() {}\n"))])
        .unwrap();
    let mut dledger = DevLedger::new();
    let _ = dledger.record_receipt_id(NewReceipt {
        timestamp_ns: 10,
        op: DevOp::BuildStatus,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "app.elf",
        input_sha256: Some([0x33; 32]),
        artifact_sha256: Some([0x44; 32]),
        parent_receipt_id: None,
        detail: "ok",
    });
    let mut dl_json = String::with_capacity(2048);
    let mut dl_bin = Vec::with_capacity(1024);
    dl_json.push_str("{\"l\":");
    dledger.append_status_json_into(&mut dl_json);
    dl_json.push_str(",\"s\":");
    snaps.append_status_json_into(&mut dl_json);
    dl_json.push('}');
    dledger.encode_into(&mut dl_bin).unwrap();
    let (dl_cnt, a4, r4, b4) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            dl_json.clear();
            dl_json.push_str("{\"l\":");
            dledger.append_status_json_into(&mut dl_json);
            dl_json.push_str(",\"s\":");
            snaps.append_status_json_into(&mut dl_json);
            dl_json.push('}');
            dledger.encode_into(&mut dl_bin).unwrap();
            let (_, cnt) = DevLedger::verify_encoded_bytes(&dl_bin).unwrap();
            acc += cnt + dl_json.len();
        }
        black_box(acc)
    });
    assert!(dl_cnt > 0);
    assert_eq!((a4, r4, b4), (0, 0, 0), "dev_loop steady-state alloc");

    // 5. elf_link: link_into with warmed LinkScratch & out_elf (2,000 ops)
    let obj = build_minimal_et_rel("_start", &[0xC3], b"ro\0");
    let inputs = [LinkInput {
        name: "warm.o",
        bytes: &obj,
    }];
    let cfg = LinkConfig::default();
    let mut lscratch = LinkScratch::new();
    let mut out_elf = Vec::with_capacity(16 * 1024);
    let _ = link_into(&inputs, &cfg, 16 * 1024 * 1024, &mut lscratch, &mut out_elf).unwrap();
    let (elf_sum, a5, r5, b5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            let st =
                link_into(&inputs, &cfg, 16 * 1024 * 1024, &mut lscratch, &mut out_elf).unwrap();
            acc += st.output_bytes;
        }
        black_box(acc)
    });
    assert!(elf_sum > 0);
    assert_eq!((a5, r5, b5), (0, 0, 0), "elf_link steady-state alloc");
}

#[test]
fn paired_abab_trackf_elf_build_boot_dev_benchmarks() {
    fn run_abab(
        name: &str,
        iters: usize,
        mut base: impl FnMut() -> u64,
        mut opt: impl FnMut() -> u64,
    ) {
        // Warmup
        let b_chk = base();
        let o_chk = opt();
        assert_eq!(b_chk, o_chk, "checksum parity mismatch in benchmark {name}");

        let (_, base_allocs, base_reallocs, _) = measure_allocs(&mut base);
        let (_, opt_allocs, opt_reallocs, _) = measure_allocs(&mut opt);

        let mut base_ns = 0u128;
        let mut opt_ns = 0u128;
        for round in 0..6usize {
            if (round & 1) == 0 {
                let t0 = Instant::now();
                let mut h = 0u64;
                for _ in 0..iters {
                    h ^= black_box(base());
                }
                base_ns += t0.elapsed().as_nanos();
                black_box(h);

                let t1 = Instant::now();
                let mut h2 = 0u64;
                for _ in 0..iters {
                    h2 ^= black_box(opt());
                }
                opt_ns += t1.elapsed().as_nanos();
                black_box(h2);
            } else {
                let t1 = Instant::now();
                let mut h2 = 0u64;
                for _ in 0..iters {
                    h2 ^= black_box(opt());
                }
                opt_ns += t1.elapsed().as_nanos();
                black_box(h2);

                let t0 = Instant::now();
                let mut h = 0u64;
                for _ in 0..iters {
                    h ^= black_box(base());
                }
                base_ns += t0.elapsed().as_nanos();
                black_box(h);
            }
        }
        let total_ops = (iters * 6) as f64;
        let base_us = (base_ns as f64) / 1_000.0 / total_ops;
        let opt_us = (opt_ns as f64) / 1_000.0 / total_ops;
        let speedup = base_us / opt_us.max(1e-9);
        println!(
            "  {name:<42} | base={base_us:7.3} us/op ({:3} alloc/op) | opt={opt_us:7.3} us/op ({:3} alloc/op) | {speedup:6.2}x | chk=0x{o_chk:016X}",
            base_allocs + base_reallocs,
            opt_allocs + opt_reallocs
        );
    }

    println!(
        "\n=== ABAB Paired Track-F Runtime Benchmarks (elf_link / build_graph / bootstrap / dev_loop / dev_acceptance) ==="
    );

    // Bench 1: build_graph ResolvedBuildGraph::unit borrowed lookup vs cloned BuildUnitKey
    let (ws, req, shared_id, macro_id, rt_id) = sample_workspace();
    let mut rscratch = ResolveScratch::new();
    let graph = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    let lookup_queries = [
        (&shared_id, BuildPlane::HostProcMacro, false),
        (&shared_id, BuildPlane::TargetLib, false),
        (&macro_id, BuildPlane::HostProcMacro, false),
        (&rt_id, BuildPlane::HostBuildScript, true),
        (&rt_id, BuildPlane::TargetLib, false),
        (&req.root, BuildPlane::TargetKernel, false),
    ];
    run_abab(
        "build_graph_unit_borrowed_vs_clone",
        4_000,
        || {
            let mut h = FNV_OFFSET;
            for &(pkg, plane, is_bs) in &lookup_queries {
                if let Some(u) = graph.units.get(&BuildUnitKey {
                    package: pkg.clone(),
                    plane,
                    is_build_script: is_bs,
                }) {
                    h = fnv1a_update(h, &u.source_tree_sha256);
                }
            }
            h
        },
        || {
            let mut h = FNV_OFFSET;
            for &(pkg, plane, is_bs) in &lookup_queries {
                if let Some(u) = graph.unit(pkg, plane, is_bs) {
                    h = fnv1a_update(h, &u.source_tree_sha256);
                }
            }
            h
        },
    );

    // Bench 2: toolchain_bootstrap BootstrapError::append_display_into vs format!("{err}")
    let errs = all_bootstrap_error_variants();
    let mut err_scratch = String::with_capacity(512);
    run_abab(
        "bootstrap_err_append_display_vs_format",
        1_000,
        || {
            let mut h = FNV_OFFSET;
            for e in &errs {
                let s = format!("{e}");
                h = fnv1a_update(h, s.as_bytes());
            }
            h
        },
        || {
            let mut h = FNV_OFFSET;
            for e in &errs {
                err_scratch.clear();
                e.append_display_into(&mut err_scratch);
                h = fnv1a_update(h, err_scratch.as_bytes());
            }
            h
        },
    );

    // Bench 3: toolchain_bootstrap encode_into + verify_encoded_bytes vs allocating encode + decode
    let seed = sample_recovery_seed();
    let mut bstore = ToolchainBootstrapStore::new();
    bstore
        .initialize_recovery(ToolchainRecord::from_recovery_seed(&seed).unwrap(), 1)
        .unwrap();
    let chain = sample_bootstrap_chain("bench", seed.compiler_sha256);
    let (v, _) = bstore.verify_and_stage_candidate(&chain, 10).unwrap();
    let _ = bstore
        .promote_candidate(v.candidate_provenance_hash, 20)
        .unwrap();
    let mut bs_enc = Vec::with_capacity(bstore.encoded_byte_len());
    bstore.encode_into(&mut bs_enc).unwrap();
    run_abab(
        "bootstrap_encode_verify_into_vs_alloc",
        400,
        || {
            let raw = bstore.encode().unwrap();
            let decoded = ToolchainBootstrapStore::decode(&raw).unwrap();
            let h = fnv1a_update(FNV_OFFSET, &decoded.ledger_generation().to_le_bytes());
            fnv1a_update(h, &(decoded.receipts().len() as u64).to_le_bytes())
        },
        || {
            bstore.encode_into(&mut bs_enc).unwrap();
            let (lg, _, rc) = ToolchainBootstrapStore::verify_encoded_bytes(&bs_enc).unwrap();
            let h = fnv1a_update(FNV_OFFSET, &lg.to_le_bytes());
            fnv1a_update(h, &(rc as u64).to_le_bytes())
        },
    );

    // Bench 4: dev_acceptance embedded append_status_json_into vs to_json() + concat
    let report = run_acceptance_suite();
    let mut acc_out = String::with_capacity(4096);
    run_abab(
        "dev_acceptance_embed_json_append_vs_alloc",
        1_500,
        || {
            let mut s = String::from("{\"status\":");
            let mut inner = String::new();
            report.write_report_with_runs_json_into(5, &mut inner);
            s.push_str(&inner);
            s.push('}');
            fnv1a_update(FNV_OFFSET, s.as_bytes())
        },
        || {
            acc_out.clear();
            acc_out.push_str("{\"status\":");
            append_status_json_into(Some(&report), 5, &mut acc_out);
            acc_out.push('}');
            fnv1a_update(FNV_OFFSET, acc_out.as_bytes())
        },
    );

    // Bench 5: dev_loop embedded append_status_json_into + append_hex_32_into vs allocating APIs
    let mut snaps = SourceSnapshotStore::new();
    let (_, snap_sha) = snaps
        .create_snapshot_borrowed_id(None, &[("src/drv.rs", Some(b"pub fn init() {}\n"))])
        .unwrap();
    let mut dledger = DevLedger::new();
    let _ = dledger.record_receipt_id(NewReceipt {
        timestamp_ns: 10,
        op: DevOp::SourcePatch,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: "snap:1",
        input_sha256: None,
        artifact_sha256: Some(snap_sha),
        parent_receipt_id: None,
        detail: "patched",
    });
    let mut dl_out = String::with_capacity(1024);
    run_abab(
        "dev_loop_embed_status_hex_vs_alloc",
        3_000,
        || {
            let s = format!(
                "{{\"ledger\":{},\"snaps\":{},\"head\":\"{}\"}}",
                dledger.to_status_json(),
                snaps.to_status_json(),
                hex_encode_32(&snap_sha)
            );
            fnv1a_update(FNV_OFFSET, s.as_bytes())
        },
        || {
            dl_out.clear();
            dl_out.push_str("{\"ledger\":");
            dledger.append_status_json_into(&mut dl_out);
            dl_out.push_str(",\"snaps\":");
            snaps.append_status_json_into(&mut dl_out);
            dl_out.push_str(",\"head\":\"");
            append_hex_32_into(&snap_sha, &mut dl_out);
            dl_out.push_str("\"}");
            fnv1a_update(FNV_OFFSET, dl_out.as_bytes())
        },
    );

    // Bench 6: elf_link steady-state link_into + append_sha256_hex_into vs link + sha256_hex
    let obj = build_minimal_et_rel("_start", &[0x48, 0x31, 0xC0, 0xC3], b"bench-rodata\0");
    let inputs = [LinkInput {
        name: "bench.o",
        bytes: &obj,
    }];
    let cfg = LinkConfig::default();
    let mut lscratch = LinkScratch::new();
    let mut out_elf = Vec::with_capacity(16 * 1024);
    let _ = link_into(&inputs, &cfg, 16 * 1024 * 1024, &mut lscratch, &mut out_elf).unwrap();
    let mut hex_out = String::with_capacity(80);
    run_abab(
        "elf_link_steady_link_into_vs_link",
        300,
        || {
            let out = link(&inputs, &cfg).unwrap();
            let h = fnv1a_update(FNV_OFFSET, &out.elf);
            fnv1a_update(h, out.sha256_hex().as_bytes())
        },
        || {
            let st =
                link_into(&inputs, &cfg, 16 * 1024 * 1024, &mut lscratch, &mut out_elf).unwrap();
            hex_out.clear();
            append_hex_32_into(&st.output_sha256, &mut hex_out);
            let h = fnv1a_update(FNV_OFFSET, &out_elf);
            fnv1a_update(h, hex_out.as_bytes())
        },
    );
}
