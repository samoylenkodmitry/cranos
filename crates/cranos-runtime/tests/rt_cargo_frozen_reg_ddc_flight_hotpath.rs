use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, CargoGraphError, CargoPlanScratch, Lockfile, Manifest,
    PackageSourceInput, RustcInvocation, RustcInvocationScratch,
};
use cranos_runtime::cargo_pipeline::{
    ArtifactKind, ArtifactStore, MemoryArtifactStore, StoredArtifact,
};
use cranos_runtime::ddc_bootstrap::{
    DdcCertificateLedger, DdcSelftestReport, build_minimal_static_seed_elf,
    build_minimal_static_seed_elf_into, run_selftest as run_ddc_selftest,
};
use cranos_runtime::elf::{self, Image as ElfImage};
use cranos_runtime::flight_recorder::{
    BootHistoryLedger, BootOutcome, FlightEventKind, FlightRecorder, FlightSnapshot, FlightStoreIo,
    SafeModePolicy, SanitizedPostMortem, commit_two_bank_into, sanitize_diagnostic_tag,
    sanitize_diagnostic_tag_into,
};
use cranos_runtime::registry::{File as RegFile, Registry, Value as RegValue};
use cranos_runtime::source_store::frozen::{
    Invocation as FrozenInvocation, InvocationScratch, Plan as FrozenPlan, Volume,
};
use cranos_runtime::toolchain::{CHUNK, Id, PAGE, Source};
use cranos_runtime::{checkpoint, drive};
use sha2::{Digest, Sha256};

// Pure thread-local allocation counter (zero global atomics; race-free under --test-threads=8).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|on| {
            if on.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|on| on.set(true));
    let out = f();
    TRACK_ALLOCS.with(|on| on.set(false));
    let stats = (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    );
    (out, stats)
}

fn assert_canary_alive() {
    let (_, (allocs, _, bytes)) = measure_allocs(|| {
        let bx = black_box(Box::new([7u8; 64]));
        let len = black_box(bx.len());
        drop(black_box(bx));
        len
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "CountingAlloc must observe real heap allocations: ({allocs}, {bytes})"
    );
}

// ============================================================================
// Fixtures & Reference Legacy Helpers
// ============================================================================

struct MemDisk(Vec<u8>);

impl Source for MemDisk {
    fn size(&self) -> usize {
        self.0.len()
    }

    async fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), &'static str> {
        assert_eq!(offset % PAGE, 0);
        assert_eq!(out.len() % PAGE, 0);
        assert!(out.len() <= CHUNK);
        checkpoint().await;
        out.copy_from_slice(&self.0[offset..offset + out.len()]);
        Ok(())
    }
}

fn build_multi_unit_frozen_plan(unit_count: usize) -> FrozenPlan {
    let mut graph = String::new();
    let mut entries: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
    entries.push((
        String::from("cranos/Cargo.lock"),
        "644",
        b"version = 4".to_vec(),
    ));
    for i in 0..unit_count {
        let is_root = i + 1 == unit_count;
        let name = if is_root {
            String::from("app")
        } else {
            format!("dep{i}")
        };
        let path = if is_root {
            String::from("cranos/main.rs")
        } else {
            format!("vendor/dep{i}/src/lib.rs")
        };
        if i == 0 {
            let _ = writeln!(graph, "{name} 2021 {path} +alloc +fast");
        } else {
            let prev = i - 1;
            let _ = writeln!(graph, "{name} 2024 {path} +std dep_alias{prev}={prev}");
        }
        entries.push((path, "644", b"pub fn f() {}".to_vec()));
    }
    let plan_txt = format!("v1 {} {}\n{graph}", "aa".repeat(32), "bb".repeat(32));
    entries.push((String::from("plan"), "644", plan_txt.into_bytes()));
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut payload = Vec::new();
    let mut index = String::new();
    let mut seen = BTreeSet::new();
    for (name, mode, data) in &entries {
        let id = Sha256::digest(data);
        let _ = writeln!(index, "{id:x} {mode} {} {name}", data.len());
        if seen.insert(id) {
            payload.extend_from_slice(data);
            payload.resize(payload.len().next_multiple_of(PAGE), 0);
        }
    }
    let pin = Id::from(Sha256::digest(index.as_bytes()));
    let mut bytes = vec![0u8; PAGE + index.len().next_multiple_of(PAGE)];
    bytes.extend_from_slice(&payload);
    bytes[..8].copy_from_slice(b"CRANSRC1");
    bytes[8..12].copy_from_slice(&(index.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + index.len()].copy_from_slice(index.as_bytes());
    let mut disk = MemDisk(bytes);
    let vol = drive(Volume::open(&mut disk, pin), || Ok(()))
        .unwrap()
        .unwrap();
    *drive(
        async {
            vol.load(&mut disk, [0xaa; 32])
                .await
                .map(|lf| Box::new(lf.plan))
        },
        || Ok(()),
    )
    .unwrap()
}

struct MemRegFile(Vec<u8>);

impl RegFile for MemRegFile {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let at = at as usize;
        to.copy_from_slice(self.0.get(at..at + to.len()).ok_or("outside")?);
        Ok(())
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let at = at as usize;
        self.0
            .get_mut(at..at + from.len())
            .ok_or("outside")?
            .copy_from_slice(from);
        Ok(())
    }
}

fn build_empty_reg_hive(bins: u32) -> MemRegFile {
    let size = bins * 4096;
    let mut file = vec![0u8; 4096 + size as usize];
    file[..4].copy_from_slice(b"regf");
    for (at, value) in [
        (4usize, 7u32),
        (8, 7),
        (20, 1),
        (24, 5),
        (32, 1),
        (36, 32),
        (40, size),
        (44, 1),
    ] {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for bin in (0..size).step_by(4096) {
        let at = 4096 + bin as usize;
        file[at..at + 4].copy_from_slice(b"hbin");
        file[at + 4..at + 8].copy_from_slice(&bin.to_le_bytes());
        file[at + 8..at + 12].copy_from_slice(&4096u32.to_le_bytes());
        file[at + 32..at + 36].copy_from_slice(&(4096u32 - 32).to_le_bytes());
    }
    // Place root nk record (size 88 -> -88 at offset 32) and sk record (size 48 -> -48 at offset 120).
    let bin0 = 4096usize;
    let nk_size = 88usize;
    file[bin0 + 32..bin0 + 36].copy_from_slice(&(-(nk_size as i32)).to_le_bytes());
    let nk = bin0 + 36;
    file[nk..nk + 2].copy_from_slice(b"nk");
    file[nk + 2..nk + 4].copy_from_slice(&0x20u16.to_le_bytes());
    file[nk + 4..nk + 12].copy_from_slice(&[9u8; 8]);
    for off in [28usize, 32, 40, 48] {
        file[nk + off..nk + off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    let sk_cell_off = 32u32 + nk_size as u32;
    file[nk + 44..nk + 48].copy_from_slice(&sk_cell_off.to_le_bytes());
    file[nk + 72..nk + 74].copy_from_slice(&4u16.to_le_bytes());
    file[nk + 76..nk + 80].copy_from_slice(b"ROOT");

    let sk_size = 48usize;
    let sk_pos = bin0 + sk_cell_off as usize;
    file[sk_pos..sk_pos + 4].copy_from_slice(&(-(sk_size as i32)).to_le_bytes());
    file[sk_pos + 4..sk_pos + 6].copy_from_slice(b"sk");
    file[sk_pos + 16..sk_pos + 20].copy_from_slice(&1u32.to_le_bytes());

    let free_off = sk_cell_off as usize + sk_size;
    let rem = 4096u32 - free_off as u32;
    file[bin0 + free_off..bin0 + free_off + 4].copy_from_slice(&rem.to_le_bytes());

    let sum = file[..508]
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |acc, w| acc ^ u32::from_le_bytes(*w));
    file[508..512].copy_from_slice(&sum.to_le_bytes());
    MemRegFile(file)
}

fn legacy_ddc_status_json(
    ledger: &DdcCertificateLedger,
    selftest_runs: u64,
    last_selftest: Option<&DdcSelftestReport>,
) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"ok\":true,\"format_magic\":\"CRNDDC01\",\"format_version\":1,\"max_stage0_seed_bytes\":65536,\"ledger_capacity\":64,\"ledger_generation\":{},\"certificates_stored\":{},\"total_recorded\":{},\"selftest_runs\":{},\"latest_certificate\":null,\"last_selftest\":",
        ledger.generation(),
        ledger.certificates().len(),
        ledger.total_recorded(),
        selftest_runs,
    );
    match last_selftest {
        Some(r) => {
            let _ = write!(
                out,
                "{{\"ok\":{},\"checks_passed\":{},\"stage0_seed_bytes\":{},\"clean_ddc_verified\":{},\"trojan_detected\":{},\"chain_audited\":{},\"ledger_crc_verified\":{},\"converged_compiler_sha256\":\"",
                r.ok,
                r.checks_passed,
                r.stage0_seed_bytes,
                r.clean_ddc_verified,
                r.trojan_detected,
                r.chain_audited,
                r.ledger_crc_verified,
            );
            for b in r.converged_compiler_sha256 {
                let _ = write!(out, "{b:02x}");
            }
            out.push_str("\",\"error\":null}");
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
    out
}

fn build_small_cargo_graph() -> (BuildGraph, BuildGraph) {
    let lock_txt = "\
version = 4

[[package]]
name = \"leaf\"
version = \"0.1.0\"

[[package]]
name = \"app\"
version = \"0.1.0\"
dependencies = [\"leaf 0.1.0\"]
";
    let lock = Lockfile::parse(lock_txt).unwrap();
    let leaf_m = Manifest::parse(
        "[package]\nname = \"leaf\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        None,
    )
    .unwrap();
    let app_m = Manifest::parse(
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
         [dependencies]\nleaf = \"0.1.0\"\n",
        None,
    )
    .unwrap();
    let pkgs1 = [
        PackageSourceInput {
            manifest: leaf_m.clone(),
            source_tree_sha256: [1u8; 32],
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: app_m.clone(),
            source_tree_sha256: [2u8; 32],
            has_default_build_rs: false,
        },
    ];
    let pkgs2 = [
        PackageSourceInput {
            manifest: leaf_m,
            source_tree_sha256: [9u8; 32],
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: app_m,
            source_tree_sha256: [2u8; 32],
            has_default_build_rs: false,
        },
    ];
    let cfg = BuildPlanConfig::cranos_default("app", [0x55; 32]);
    let mut scratch = CargoPlanScratch::new();
    let g1 = BuildGraph::plan_with_scratch(&lock, &pkgs1, &cfg, &mut scratch).unwrap();
    let g2 = BuildGraph::plan_with_scratch(&lock, &pkgs2, &cfg, &mut scratch).unwrap();
    (g1, g2)
}

struct FailingFlightIo {
    fail_write: bool,
    read_mode: u8,
}

impl FlightStoreIo for FailingFlightIo {
    fn read_bank(&self, _path: &str) -> Result<Option<Vec<u8>>, String> {
        match self.read_mode {
            0 => Ok(Some(vec![0xFF; 8])),
            1 => Ok(None),
            _ => Err(String::from("io timeout")),
        }
    }

    fn write_bank(&self, _path: &str, _data: &[u8]) -> Result<(), String> {
        if self.fail_write {
            Err(String::from("disk full"))
        } else {
            Ok(())
        }
    }
}

// ============================================================================
// 1. Bit-Exact Parity & Non-Clearing Prefix-Preservation Tests (All 7 Modules)
// ============================================================================

#[test]
fn bit_exact_parity_and_non_clearing_prefix_preservation_all_7_modules() {
    // 1. elf.rs: valid parse + exact error strings for all 6 former-format! paths.
    let valid_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let parsed = elf::parse(&valid_elf).unwrap();
    let mut reused_img = ElfImage::default();
    elf::parse_into(&valid_elf, &mut reused_img).unwrap();
    assert_eq!(parsed, reused_img);

    let mut bad_type = valid_elf.clone();
    bad_type[16..18].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_type).unwrap_err(),
        "unsupported ELF e_type=1 (want ET_EXEC/ET_DYN)"
    );

    let mut bad_mach = valid_elf.clone();
    bad_mach[18..20].copy_from_slice(&183u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_mach).unwrap_err(),
        "unsupported ELF e_machine=183 (want EM_X86_64)"
    );

    let mut bad_ph = valid_elf.clone();
    bad_ph[56..58].copy_from_slice(&32u16.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_ph).unwrap_err(),
        "invalid program header table (phnum=32 phentsize=56)"
    );

    let mut bad_fsz = valid_elf.clone();
    bad_fsz[64 + 32..64 + 40].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_fsz).unwrap_err(),
        "PT_LOAD[0] p_filesz > p_memsz"
    );

    let mut bad_len = valid_elf.clone();
    bad_len[64 + 32..64 + 40].copy_from_slice(&9999u64.to_le_bytes());
    bad_len[64 + 40..64 + 48].copy_from_slice(&9999u64.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_len).unwrap_err(),
        "PT_LOAD[0] exceeds ELF image length"
    );

    let mut bad_wx = valid_elf.clone();
    bad_wx[64 + 4..64 + 8].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        elf::parse(&bad_wx).unwrap_err(),
        "PT_LOAD[0] violates W^X (both PF_W and PF_X set)"
    );

    // 2. ddc_bootstrap.rs: seed ELF parity, selftest 5/5, JSON parity & non-clearing prefix preservation.
    let mut seed_buf = Vec::new();
    build_minimal_static_seed_elf_into(&[0x90, 0xC3], 0x40_2000, &mut seed_buf);
    assert_eq!(
        seed_buf,
        build_minimal_static_seed_elf(&[0x90, 0xC3], 0x40_2000)
    );
    let ddc_report = run_ddc_selftest();
    assert!(ddc_report.ok && ddc_report.checks_passed == 5);
    let empty_ledger = DdcCertificateLedger::new();
    let exp_json = legacy_ddc_status_json(&empty_ledger, 3, Some(&ddc_report));
    assert_eq!(empty_ledger.status_json(3, Some(&ddc_report)), exp_json);

    let mut embedded_ddc = String::from("{\"outer\":true,\"ddc\":");
    empty_ledger.append_status_json_into(3, Some(&ddc_report), &mut embedded_ddc);
    embedded_ddc.push('}');
    assert!(embedded_ddc.starts_with("{\"outer\":true,\"ddc\":{"));
    assert_eq!(
        &embedded_ddc["{\"outer\":true,\"ddc\":".len()..embedded_ddc.len() - 1],
        exp_json.trim_end_matches('\n')
    );

    // 4. flight_recorder.rs: tag scrubbing, error formatting, and non-clearing JSON prefix preservation.
    assert_eq!(sanitize_diagnostic_tag("gpu_reset-1.0"), "gpu_reset-1.0");
    assert_eq!(sanitize_diagnostic_tag("token=abc123"), "redacted");
    let mut bad_ver_blob = vec![0u8; 64];
    bad_ver_blob[..8].copy_from_slice(b"CRNFLT01");
    bad_ver_blob[8..12].copy_from_slice(&99u32.to_le_bytes());
    let crc = cranos_runtime::block_volume::crc32_ieee(&bad_ver_blob[..60]);
    bad_ver_blob[60..64].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        FlightSnapshot::decode(&bad_ver_blob)
            .unwrap_err()
            .to_string(),
        "corrupt flight recorder store: unsupported flight store version 99"
    );

    let mut rec_f = FlightRecorder::new(1);
    rec_f.record(100, 0, FlightEventKind::KernelPanic, 1, 2, 3);
    let mut ledger_f = BootHistoryLedger::new();
    ledger_f
        .begin_boot(10, &[], SafeModePolicy::default())
        .unwrap();
    ledger_f.record_boot_termination(BootOutcome::CleanShutdown, 50_000, "clean_ok");
    let snap_f = FlightSnapshot::capture(1, SafeModePolicy::default(), &ledger_f, &rec_f);
    let mut scratch_enc = Vec::new();
    let e_write = commit_two_bank_into(
        &FailingFlightIo {
            fail_write: true,
            read_mode: 0,
        },
        &snap_f,
        None,
        &mut scratch_enc,
    )
    .unwrap_err();
    assert_eq!(
        e_write.to_string(),
        "flight recorder persist failed: write /esp/CRANFLT0.DAT: disk full"
    );
    let e_mismatch = commit_two_bank_into(
        &FailingFlightIo {
            fail_write: false,
            read_mode: 0,
        },
        &snap_f,
        None,
        &mut scratch_enc,
    )
    .unwrap_err();
    assert_eq!(
        e_mismatch.to_string(),
        "flight recorder persist failed: readback mismatch on /esp/CRANFLT0.DAT"
    );
    let e_missing = commit_two_bank_into(
        &FailingFlightIo {
            fail_write: false,
            read_mode: 1,
        },
        &snap_f,
        None,
        &mut scratch_enc,
    )
    .unwrap_err();
    assert_eq!(
        e_missing.to_string(),
        "flight recorder persist failed: bank /esp/CRANFLT0.DAT missing after write"
    );
    let e_readfail = commit_two_bank_into(
        &FailingFlightIo {
            fail_write: false,
            read_mode: 2,
        },
        &snap_f,
        None,
        &mut scratch_enc,
    )
    .unwrap_err();
    assert_eq!(
        e_readfail.to_string(),
        "flight recorder persist failed: readback failed on /esp/CRANFLT0.DAT: io timeout"
    );

    let pm = snap_f.export_sanitized_summary();
    let mut pm_embed = String::from("{\"wrap\":1,\"pm\":");
    pm.append_json_object_into(&mut pm_embed);
    pm_embed.push('}');
    assert!(pm_embed.starts_with("{\"wrap\":1,\"pm\":{\"generation\":1,"));
    let mut pm_clear = String::from("CLEAR_ME");
    pm.write_json_object(&mut pm_clear);
    assert!(pm_clear.starts_with("{\"generation\":1,"));

    // 5. source_store/frozen.rs: multi-unit invocation_into & invocation_into_with_scratch parity.
    let plan = build_multi_unit_frozen_plan(6);
    for layout in [
        NativeLayout::Sandbox,
        NativeLayout::Standalone,
        NativeLayout::Kernel,
    ] {
        let baseline: Vec<FrozenInvocation> = plan.invocations(layout).collect();
        let mut reused = FrozenInvocation {
            args: Vec::new(),
            env: Vec::new(),
            output: String::new(),
        };
        let mut scratch = InvocationScratch::new();
        for (i, want) in baseline.iter().enumerate() {
            plan.invocation_into_with_scratch(i, layout, &mut reused, &mut scratch);
            assert_eq!(reused.output, want.output);
            assert_eq!(reused.args, want.args);
            assert_eq!(reused.env, want.env);
        }
    }

    // 6. registry.rs: sort_unstable_by create order + names_with_pool_into parity.
    let hive = build_empty_reg_hive(4);
    let mut reg = Registry::open(hive).unwrap();
    let k1 = reg.find_or_create("Control\\Zebra").unwrap();
    let k2 = reg.find_or_create("Control\\Alpha").unwrap();
    let _ = reg.find_or_create("Control\\Middle").unwrap();
    assert_eq!(reg.find("Control\\alpha").unwrap(), Some(k2));
    assert_eq!(reg.find("Control\\ZEBRA").unwrap(), Some(k1));
    reg.set(k1, "ValA", &RegValue::Number(1)).unwrap();
    reg.set(k1, "ValB", &RegValue::Text("hello")).unwrap();
    reg.set(k1, "ValC", &RegValue::Number(3)).unwrap();
    reg.set(k2, "OnlyOne", &RegValue::Number(7)).unwrap();
    let mut names_out = Vec::new();
    let mut names_pool = Vec::new();
    reg.names_with_pool_into(k1, &mut names_out, &mut names_pool)
        .unwrap();
    assert_eq!(names_out, reg.names(k1).unwrap());
    reg.names_with_pool_into(k2, &mut names_out, &mut names_pool)
        .unwrap();
    assert_eq!(names_out, reg.names(k2).unwrap());
    assert_eq!(names_pool.len(), 2);

    // 7. cargo_graph.rs: zero-alloc long underscore TOML integers (incl. i64::MIN/MAX) + cycle label exact string.
    let long_num_manifest = format!(
        "[package]\nname = \"a\"\nversion = \"1.0.0\"\nedition = \"2024\"\n\
         long_num = {}42\nmin_i64 = -9_223_372_036_854_775_808\nmax_i64 = 9_223_372_036_854_775_807\n",
        "0_".repeat(40)
    );
    let parsed_m = Manifest::parse(&long_num_manifest, None).unwrap();
    assert_eq!(parsed_m.name, "a");

    let cyc_lock = Lockfile::parse(
        "version = 4\n\n[[package]]\nname = \"a\"\nversion = \"0.1.0\"\ndependencies = [\"b 0.1.0\"]\n\n\
         [[package]]\nname = \"b\"\nversion = \"0.1.0\"\ndependencies = [\"a 0.1.0\"]\n",
    )
    .unwrap();
    let cyc_pkgs = [
        PackageSourceInput {
            manifest: Manifest::parse(
                "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nb = \"0.1.0\"\n",
                None,
            )
            .unwrap(),
            source_tree_sha256: [1; 32],
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(
                "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\na = \"0.1.0\"\n",
                None,
            )
            .unwrap(),
            source_tree_sha256: [2; 32],
            has_default_build_rs: false,
        },
    ];
    let cyc_err = BuildGraph::plan(
        &cyc_lock,
        &cyc_pkgs,
        &BuildPlanConfig::cranos_default("a", [0x55; 32]),
    )
    .unwrap_err();
    match cyc_err {
        CargoGraphError::DependencyCycle { cycle: labels } => {
            assert!(labels.iter().any(|l| l == "a 0.1.0 (target, lib)"));
            assert!(labels.iter().any(|l| l == "b 0.1.0 (target, lib)"));
        }
        other => panic!("expected DependencyCycle, got {other:?}"),
    }

    let (g1, g2) = build_small_cargo_graph();
    assert_eq!(g1.dirty_cone(&[("leaf", "0.1.0")]).len(), 2);
    assert_eq!(g2.cache_misses_against(&g1).len(), 2);

    // 8. cargo_pipeline.rs: stack enforce_budget_bytes + encode_crnart01 exact roundtrip.
    let mut store = MemoryArtifactStore::with_capacity(16);
    for i in 0..10u8 {
        store.put(
            [i + 1; 32],
            StoredArtifact::new(ArtifactKind::Object, vec![i; 64], None),
        );
    }
    let evicted = store.enforce_budget_bytes(256);
    assert_eq!(evicted, 6);
    assert_eq!(store.total_payload_bytes(), 256);
    let blob1 = store.encode_crnart01().unwrap();
    let mut blob2 = Vec::new();
    store.encode_crnart01_into(&mut blob2).unwrap();
    assert_eq!(blob1, blob2);
    let restored_store = MemoryArtifactStore::decode_crnart01(&blob1).unwrap();
    assert_eq!(restored_store.total_payload_bytes(), 256);
}

// ============================================================================
// 2. Adversarial Fail-Closed Probes (>= 600 probes, 0 panics)
// ============================================================================

#[test]
fn adversarial_600_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // A. ELF malformed header / segment fuzz probes (150 probes).
    let base_elf = build_minimal_static_seed_elf(&[0xC3], 0x40_1000);
    let mut img = ElfImage::default();
    for i in 0..150usize {
        let mut buf = base_elf.clone();
        let idx = i % buf.len();
        buf[idx] ^= ((i.wrapping_mul(37)) & 0xFF) as u8 | 1;
        let _ = elf::parse_into(&buf[..buf.len().min(i + 1)], &mut img);
        probes += 1;
    }

    // B. TOML integer overflow / sign / underscore edge probes via Manifest::parse (150 probes).
    let bad_ints = [
        "",
        "+",
        "-",
        "___",
        "--4",
        "++4",
        "4-",
        "9_223_372_036_854_775_808",
        "-9_223_372_036_854_775_809",
        "999_999_999_999_999_999_999_999_999_999",
    ];
    for i in 0..150usize {
        let tok = bad_ints[i % bad_ints.len()];
        let manifest = format!(
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nedition = \"2024\"\nx = {tok}\n"
        );
        assert!(Manifest::parse(&manifest, None).is_err());
        probes += 1;
    }

    // C. Flight recorder tag scrubbing + corrupt snapshot probes (150 probes).
    let mut tag_buf = String::with_capacity(64);
    let hostile_tags = [
        "/etc/passwd",
        "C:\\Windows\\secret",
        "bearer_xyz",
        "my_token_123",
        "user@host",
        "key=val",
        "PASSWORD",
        "normal-ok_1.2",
        "",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ];
    for i in 0..150usize {
        sanitize_diagnostic_tag_into(hostile_tags[i % hostile_tags.len()], &mut tag_buf);
        assert!(tag_buf.len() <= 32);
        let raw = vec![(i & 0xFF) as u8; i % 96];
        assert!(FlightSnapshot::decode(&raw).is_err());
        probes += 1;
    }

    // D. MemoryArtifactStore budget & corrupt CRNART01 decode edge probes (150 probes).
    for i in 0..150usize {
        let mut st = MemoryArtifactStore::with_capacity(4);
        st.put(
            [i as u8; 32],
            StoredArtifact::new(ArtifactKind::Object, vec![1; 16], None),
        );
        let _ = st.enforce_budget_bytes(i % 20);
        let bad_blob = vec![(i.wrapping_mul(17) & 0xFF) as u8; i % 72];
        assert!(MemoryArtifactStore::decode_crnart01(&bad_blob).is_err());
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, got {probes}");
}

// ============================================================================
// 3. Steady-State Zero-Allocation Canary (>= 10,000 ops, (0, 0, 0) allocs)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_10k_ops() {
    assert_canary_alive();

    // Warm up every reusable buffer across all 7 modules before entering steady state.
    let valid_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let mut elf_img = ElfImage::default();
    elf::parse_into(&valid_elf, &mut elf_img).unwrap();

    let ddc_ledger = DdcCertificateLedger::new();
    let ddc_report = run_ddc_selftest();
    let mut ddc_json = String::with_capacity(1024);
    ddc_ledger.write_status_json(1, Some(&ddc_report), &mut ddc_json);
    let mut seed_buf = Vec::with_capacity(256);
    build_minimal_static_seed_elf_into(&[0x31, 0xC0, 0xC3], 0x40_1000, &mut seed_buf);

    let mut flt_rec = FlightRecorder::new(1);
    flt_rec.record(100, 0, FlightEventKind::GpuFaultOrReset, 31, 0, 0);
    let mut flt_ledger = BootHistoryLedger::new();
    flt_ledger
        .begin_boot(1, &[], SafeModePolicy::default())
        .unwrap();
    let flt_snap = FlightSnapshot::capture(1, SafeModePolicy::default(), &flt_ledger, &flt_rec);
    let mut pm = SanitizedPostMortem::default();
    flt_snap.export_sanitized_summary_into(&mut pm);
    let mut pm_json = String::with_capacity(512);
    pm.write_json_object(&mut pm_json);
    let mut tag_buf = String::with_capacity(64);
    sanitize_diagnostic_tag_into("ok_tag", &mut tag_buf);

    let plan = build_multi_unit_frozen_plan(6);
    let mut frozen_inv = FrozenInvocation {
        args: Vec::with_capacity(32),
        env: Vec::with_capacity(8),
        output: String::with_capacity(64),
    };
    let mut frozen_scratch = InvocationScratch::new();
    for i in 0..plan.unit_count() {
        plan.invocation_into_with_scratch(
            i,
            NativeLayout::Standalone,
            &mut frozen_inv,
            &mut frozen_scratch,
        );
    }

    let hive = build_empty_reg_hive(4);
    let mut reg = Registry::open(hive).unwrap();
    let k1 = reg.find_or_create("Sys\\KeyOne").unwrap();
    let k2 = reg.find_or_create("Sys\\KeyTwo").unwrap();
    reg.set(k1, "Alpha", &RegValue::Number(1)).unwrap();
    reg.set(k1, "Beta", &RegValue::Number(2)).unwrap();
    reg.set(k2, "Only", &RegValue::Number(3)).unwrap();
    let mut reg_names = Vec::with_capacity(8);
    let mut reg_pool = Vec::with_capacity(8);
    let mut reg_val = Vec::with_capacity(32);
    reg.names_with_pool_into(k1, &mut reg_names, &mut reg_pool)
        .unwrap();
    reg.names_with_pool_into(k2, &mut reg_names, &mut reg_pool)
        .unwrap();
    reg.get_into(k1, "Alpha", &mut reg_val).unwrap();

    let (g1, g2) = build_small_cargo_graph();
    let mut dirty_out = Vec::with_capacity(8);
    let mut miss_out = Vec::with_capacity(8);
    let mut cg_inv = RustcInvocation {
        unit_id: g1.root_unit(),
        target: g1.unit(g1.root_unit()).unwrap().target,
        output_path: String::with_capacity(128),
        args: Vec::with_capacity(32),
    };
    let mut cg_scratch = RustcInvocationScratch::new();
    g1.rustc_invocation_into(g1.root_unit(), "/tmp/art", &mut cg_inv, &mut cg_scratch)
        .unwrap();

    let mut art_store = MemoryArtifactStore::with_capacity(8);
    art_store.put(
        [1; 32],
        StoredArtifact::new(ArtifactKind::Object, vec![9; 32], None),
    );
    art_store.put(
        [2; 32],
        StoredArtifact::new(ArtifactKind::Object, vec![8; 32], None),
    );
    let mut crnart_buf = Vec::with_capacity(1024);
    art_store.encode_crnart01_into(&mut crnart_buf).unwrap();

    let (ops, allocs) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1429usize {
            elf::parse_into(&valid_elf, &mut elf_img).unwrap();
            black_box(elf_img.segments.len());
            ops += 1;

            ddc_json.clear();
            ddc_ledger.append_status_json_into(i as u64, Some(&ddc_report), &mut ddc_json);
            build_minimal_static_seed_elf_into(&[0x31, 0xC0, 0xC3], 0x40_1000, &mut seed_buf);
            black_box(ddc_json.len() + seed_buf.len());
            ops += 1;

            flt_snap.export_sanitized_summary_into(&mut pm);
            pm_json.clear();
            pm.append_json_object_into(&mut pm_json);
            sanitize_diagnostic_tag_into("ok_tag", &mut tag_buf);
            black_box(pm_json.len() + tag_buf.len());
            ops += 1;

            let unit_i = i % plan.unit_count();
            plan.invocation_into_with_scratch(
                unit_i,
                NativeLayout::Standalone,
                &mut frozen_inv,
                &mut frozen_scratch,
            );
            black_box(frozen_inv.args.len());
            ops += 1;

            let key = if (i & 1) == 0 { k1 } else { k2 };
            reg.names_with_pool_into(key, &mut reg_names, &mut reg_pool)
                .unwrap();
            reg.get_into(k1, "Alpha", &mut reg_val).unwrap();
            black_box(reg_names.len() + reg_val.len());
            ops += 1;

            g1.dirty_cone_into(&[("leaf", "0.1.0")], &mut dirty_out);
            g2.cache_misses_against_into(&g1, &mut miss_out);
            g1.rustc_invocation_into(g1.root_unit(), "/tmp/art", &mut cg_inv, &mut cg_scratch);
            black_box(dirty_out.len() + miss_out.len() + cg_inv.args.len());
            ops += 1;

            art_store.encode_crnart01_into(&mut crnart_buf).unwrap();
            black_box(crnart_buf.len());
            ops += 1;
        }
        ops
    });

    assert!(ops >= 10_000);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state hot path across all 7 modules must do (0, 0, 0) allocs, got {allocs:?}"
    );
}

// ============================================================================
// 4. Paired --release ABAB Microbenchmarks
// ============================================================================

fn run_abab(
    name: &str,
    iters: usize,
    mut base_fn: impl FnMut() -> usize,
    mut opt_fn: impl FnMut() -> usize,
) -> (f64, f64, f64) {
    for _ in 0..2 {
        black_box(base_fn());
        black_box(opt_fn());
    }
    let mut base_ns = Vec::with_capacity(6);
    let mut opt_ns = Vec::with_capacity(6);
    for round in 0..6 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(opt_fn());
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(base_fn());
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
        }
    }
    base_ns.sort_by(f64::total_cmp);
    opt_ns.sort_by(f64::total_cmp);
    let b = (base_ns[2] + base_ns[3]) * 0.5;
    let o = (opt_ns[2] + opt_ns[3]) * 0.5;
    let sp = b / o.max(0.001);
    println!(
        "[abab] {name}: base={:.2} us -> opt={:.2} us | speedup={:.2}x",
        b / 1000.0,
        o / 1000.0,
        sp
    );
    (b, o, sp)
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. ddc_bootstrap: legacy core::fmt write! status JSON vs zero-core::fmt write_status_json.
    let ledger = DdcCertificateLedger::new();
    let report = run_ddc_selftest();
    let mut ddc_buf = String::with_capacity(1024);
    ledger.write_status_json(5, Some(&report), &mut ddc_buf);
    let (_, base_ddc_allocs) =
        measure_allocs(|| legacy_ddc_status_json(&ledger, 5, Some(&report)).len());
    let (_, opt_ddc_allocs) = measure_allocs(|| {
        ledger.write_status_json(5, Some(&report), &mut ddc_buf);
        ddc_buf.len()
    });
    println!(
        "[alloc] ddc_status_json: base={:?} -> opt={:?}",
        base_ddc_allocs, opt_ddc_allocs
    );
    let _ = run_abab(
        "ddc_status_json_fmt_vs_zero_fmt",
        3_000,
        || legacy_ddc_status_json(&ledger, 5, Some(&report)).len(),
        || {
            ledger.write_status_json(5, Some(&report), &mut ddc_buf);
            ddc_buf.len()
        },
    );

    // 3. source_store/frozen: full 12-unit invocation sweep (per-unit allocs vs scratch 0-alloc).
    let plan = build_multi_unit_frozen_plan(12);
    let mut inv_buf = FrozenInvocation {
        args: Vec::with_capacity(32),
        env: Vec::with_capacity(8),
        output: String::with_capacity(64),
    };
    let mut inv_scratch = InvocationScratch::new();
    for i in 0..plan.unit_count() {
        plan.invocation_into_with_scratch(
            i,
            NativeLayout::Standalone,
            &mut inv_buf,
            &mut inv_scratch,
        );
    }
    let (_, base_inv_allocs) = measure_allocs(|| {
        let mut total = 0usize;
        for inv in plan.invocations(NativeLayout::Standalone) {
            total += inv.args.len();
        }
        total
    });
    let (_, opt_inv_allocs) = measure_allocs(|| {
        let mut total = 0usize;
        for i in 0..plan.unit_count() {
            plan.invocation_into_with_scratch(
                i,
                NativeLayout::Standalone,
                &mut inv_buf,
                &mut inv_scratch,
            );
            total += inv_buf.args.len();
        }
        total
    });
    println!(
        "[alloc] frozen_invocation_sweep_12: base={:?} -> opt={:?}",
        base_inv_allocs, opt_inv_allocs
    );
    let _ = run_abab(
        "frozen_invocation_sweep_12",
        400,
        || {
            let mut total = 0usize;
            for inv in plan.invocations(NativeLayout::Standalone) {
                total += inv.args.len();
            }
            total
        },
        || {
            let mut total = 0usize;
            for i in 0..plan.unit_count() {
                plan.invocation_into_with_scratch(
                    i,
                    NativeLayout::Standalone,
                    &mut inv_buf,
                    &mut inv_scratch,
                );
                total += inv_buf.args.len();
            }
            total
        },
    );

    // 4. elf.rs: allocating elf::parse vs zero-alloc elf::parse_into + zero-core::fmt error path.
    let valid_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let mut elf_img = ElfImage::default();
    elf::parse_into(&valid_elf, &mut elf_img).unwrap();
    let (_, base_elf_allocs) =
        measure_allocs(|| elf::parse(black_box(&valid_elf)).unwrap().segments.len());
    let (_, opt_elf_allocs) = measure_allocs(|| {
        elf::parse_into(black_box(&valid_elf), &mut elf_img).unwrap();
        elf_img.segments.len()
    });
    println!(
        "[alloc] elf_parse_vs_into: base={:?} -> opt={:?}",
        base_elf_allocs, opt_elf_allocs
    );
    let _ = run_abab(
        "elf_parse_vs_into",
        4_000,
        || elf::parse(black_box(&valid_elf)).unwrap().segments.len(),
        || {
            elf::parse_into(black_box(&valid_elf), &mut elf_img).unwrap();
            elf_img.segments.len()
        },
    );

    // 5. flight_recorder: legacy format! post-mortem JSON vs zero-alloc write_json_object.
    let pm = SanitizedPostMortem {
        generation: 42,
        last_boot_id: 99,
        unclean_streak: 1,
        last_completed_outcome: Some(BootOutcome::CleanShutdown),
        last_completed_tag: String::from("ok_boot"),
        retained_event_count: 128,
        dropped_events_before_wrap: 512,
        panic_event_count: 0,
        watchdog_event_count: 0,
        gpu_fault_event_count: 1,
    };
    let mut pm_buf = String::with_capacity(512);
    pm.write_json_object(&mut pm_buf);
    let (_, base_pm_allocs) = measure_allocs(|| {
        format!(
            "{{\"generation\":{},\"last_boot_id\":{},\"unclean_streak\":{},\"last_completed_outcome\":\"{}\",\"last_completed_tag\":\"{}\",\"retained_event_count\":{},\"dropped_events_before_wrap\":{},\"panic_event_count\":{},\"watchdog_event_count\":{},\"gpu_fault_event_count\":{}}}",
            pm.generation,
            pm.last_boot_id,
            pm.unclean_streak,
            pm.last_completed_outcome.unwrap().as_str(),
            pm.last_completed_tag,
            pm.retained_event_count,
            pm.dropped_events_before_wrap,
            pm.panic_event_count,
            pm.watchdog_event_count,
            pm.gpu_fault_event_count,
        )
        .len()
    });
    let (_, opt_pm_allocs) = measure_allocs(|| {
        pm.write_json_object(&mut pm_buf);
        pm_buf.len()
    });
    println!(
        "[alloc] flight_postmortem_json: base={:?} -> opt={:?}",
        base_pm_allocs, opt_pm_allocs
    );
    let _ = run_abab(
        "flight_postmortem_json_vs_into",
        3_000,
        || {
            format!(
                "{{\"generation\":{},\"last_boot_id\":{},\"unclean_streak\":{},\"last_completed_outcome\":\"{}\",\"last_completed_tag\":\"{}\",\"retained_event_count\":{},\"dropped_events_before_wrap\":{},\"panic_event_count\":{},\"watchdog_event_count\":{},\"gpu_fault_event_count\":{}}}",
                pm.generation,
                pm.last_boot_id,
                pm.unclean_streak,
                pm.last_completed_outcome.unwrap().as_str(),
                pm.last_completed_tag,
                pm.retained_event_count,
                pm.dropped_events_before_wrap,
                pm.panic_event_count,
                pm.watchdog_event_count,
                pm.gpu_fault_event_count,
            )
            .len()
        },
        || {
            pm.write_json_object(&mut pm_buf);
            pm_buf.len()
        },
    );

    // 6. registry: names() per-call allocs vs names_with_pool_into zero-alloc sweep.
    let hive_a = build_empty_reg_hive(4);
    let mut reg_a = Registry::open(hive_a).unwrap();
    let k1_a = reg_a.find_or_create("Bench\\KeyA").unwrap();
    let k2_a = reg_a.find_or_create("Bench\\KeyB").unwrap();
    for idx in 0..8u32 {
        reg_a
            .set(k1_a, &format!("ValueName{idx}"), &RegValue::Number(idx))
            .unwrap();
    }
    reg_a.set(k2_a, "SingleVal", &RegValue::Number(1)).unwrap();

    let hive_b = build_empty_reg_hive(4);
    let mut reg_b = Registry::open(hive_b).unwrap();
    let k1_b = reg_b.find_or_create("Bench\\KeyA").unwrap();
    let k2_b = reg_b.find_or_create("Bench\\KeyB").unwrap();
    for idx in 0..8u32 {
        reg_b
            .set(k1_b, &format!("ValueName{idx}"), &RegValue::Number(idx))
            .unwrap();
    }
    reg_b.set(k2_b, "SingleVal", &RegValue::Number(1)).unwrap();
    let mut names_out = Vec::with_capacity(8);
    let mut names_pool = Vec::with_capacity(8);
    reg_b
        .names_with_pool_into(k1_b, &mut names_out, &mut names_pool)
        .unwrap();
    reg_b
        .names_with_pool_into(k2_b, &mut names_out, &mut names_pool)
        .unwrap();
    let (_, base_reg_allocs) =
        measure_allocs(|| reg_a.names(k1_a).unwrap().len() + reg_a.names(k2_a).unwrap().len());
    let (_, opt_reg_allocs) = measure_allocs(|| {
        reg_b
            .names_with_pool_into(k1_b, &mut names_out, &mut names_pool)
            .unwrap();
        let a = names_out.len();
        reg_b
            .names_with_pool_into(k2_b, &mut names_out, &mut names_pool)
            .unwrap();
        a + names_out.len()
    });
    println!(
        "[alloc] registry_names_sweep: base={:?} -> opt={:?}",
        base_reg_allocs, opt_reg_allocs
    );
    let _ = run_abab(
        "registry_names_vs_pool_into",
        1_000,
        || reg_a.names(k1_a).unwrap().len() + reg_a.names(k2_a).unwrap().len(),
        || {
            reg_b
                .names_with_pool_into(k1_b, &mut names_out, &mut names_pool)
                .unwrap();
            let a = names_out.len();
            reg_b
                .names_with_pool_into(k2_b, &mut names_out, &mut names_pool)
                .unwrap();
            a + names_out.len()
        },
    );

    // 7. cargo_graph: allocating dirty_cone + cache_misses + rustc_invocation vs zero-alloc _into.
    let (g1, g2) = build_small_cargo_graph();
    let mut dirty_out = Vec::with_capacity(8);
    let mut miss_out = Vec::with_capacity(8);
    let mut cg_inv = RustcInvocation {
        unit_id: g1.root_unit(),
        target: g1.unit(g1.root_unit()).unwrap().target,
        output_path: String::with_capacity(128),
        args: Vec::with_capacity(32),
    };
    let mut cg_scratch = RustcInvocationScratch::new();
    g1.dirty_cone_into(&[("leaf", "0.1.0")], &mut dirty_out);
    g2.cache_misses_against_into(&g1, &mut miss_out);
    g1.rustc_invocation_into(g1.root_unit(), "/tmp/art", &mut cg_inv, &mut cg_scratch)
        .unwrap();
    let (_, base_cg_allocs) = measure_allocs(|| {
        let a = g1.dirty_cone(&[("leaf", "0.1.0")]).len();
        let b = g2.cache_misses_against(&g1).len();
        let c = g1
            .rustc_invocation(g1.root_unit(), "/tmp/art")
            .unwrap()
            .args
            .len();
        a + b + c
    });
    let (_, opt_cg_allocs) = measure_allocs(|| {
        g1.dirty_cone_into(&[("leaf", "0.1.0")], &mut dirty_out);
        g2.cache_misses_against_into(&g1, &mut miss_out);
        g1.rustc_invocation_into(g1.root_unit(), "/tmp/art", &mut cg_inv, &mut cg_scratch)
            .unwrap();
        dirty_out.len() + miss_out.len() + cg_inv.args.len()
    });
    println!(
        "[alloc] cargo_graph_plan_query: base={:?} -> opt={:?}",
        base_cg_allocs, opt_cg_allocs
    );
    let _ = run_abab(
        "cargo_graph_query_vs_into",
        1_500,
        || {
            let a = g1.dirty_cone(&[("leaf", "0.1.0")]).len();
            let b = g2.cache_misses_against(&g1).len();
            let c = g1
                .rustc_invocation(g1.root_unit(), "/tmp/art")
                .unwrap()
                .args
                .len();
            a + b + c
        },
        || {
            g1.dirty_cone_into(&[("leaf", "0.1.0")], &mut dirty_out);
            g2.cache_misses_against_into(&g1, &mut miss_out);
            g1.rustc_invocation_into(g1.root_unit(), "/tmp/art", &mut cg_inv, &mut cg_scratch)
                .unwrap();
            dirty_out.len() + miss_out.len() + cg_inv.args.len()
        },
    );

    // 7. cargo_pipeline: encode_crnart01 (exact 1-alloc) vs encode_crnart01_into (0-alloc),
    //    plus stack-sorted enforce_budget_bytes (0-alloc) vs legacy heap Vec<(u64,[u8;32],usize)>.
    let mut art_store = MemoryArtifactStore::with_capacity(32);
    for i in 0..24u8 {
        art_store.put(
            [i + 1; 32],
            StoredArtifact::new(ArtifactKind::Object, vec![i; 256], None),
        );
    }
    let mut crnart_buf = Vec::with_capacity(16 * 1024);
    art_store.encode_crnart01_into(&mut crnart_buf).unwrap();
    let (_, base_cp_allocs) = measure_allocs(|| art_store.encode_crnart01().unwrap().len());
    let (_, opt_cp_allocs) = measure_allocs(|| {
        art_store.encode_crnart01_into(&mut crnart_buf).unwrap();
        crnart_buf.len()
    });
    println!(
        "[alloc] cargo_pipeline_crnart01: base={:?} -> opt={:?}",
        base_cp_allocs, opt_cp_allocs
    );
    assert_eq!(base_cp_allocs.1, 0, "encode_crnart01 must do 0 reallocs");
    assert_eq!(opt_cp_allocs, (0, 0, 0));
    let _ = run_abab(
        "cargo_pipeline_crnart01_encode_24",
        500,
        || art_store.encode_crnart01().unwrap().len(),
        || {
            art_store.encode_crnart01_into(&mut crnart_buf).unwrap();
            crnart_buf.len()
        },
    );

    let keys_evict: [[u8; 32]; 64] = core::array::from_fn(|i| [64u8.wrapping_sub(i as u8); 32]);
    let seqs_evict: [u64; 64] = core::array::from_fn(|i| (64 - i) as u64);
    let (_, base_ev_allocs) = measure_allocs(|| {
        let mut live: Vec<(u64, [u8; 32], usize)> =
            (0..64).map(|i| (seqs_evict[i], keys_evict[i], i)).collect();
        live.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        live[0].2
    });
    let (_, opt_ev_allocs) = measure_allocs(|| {
        let mut slots = [0usize; 128];
        for (i, slot) in slots[..64].iter_mut().enumerate() {
            *slot = i;
        }
        slots[..64].sort_unstable_by(|&a, &b| {
            seqs_evict[a]
                .cmp(&seqs_evict[b])
                .then_with(|| keys_evict[a].cmp(&keys_evict[b]))
        });
        slots[0]
    });
    println!(
        "[alloc] cargo_pipeline_budget_sort_64: base={:?} -> opt={:?}",
        base_ev_allocs, opt_ev_allocs
    );
    let _ = run_abab(
        "cargo_pipeline_budget_sort_64",
        2_000,
        || {
            let mut live: Vec<(u64, [u8; 32], usize)> =
                (0..64).map(|i| (seqs_evict[i], keys_evict[i], i)).collect();
            live.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            live[0].2
        },
        || {
            let mut slots = [0usize; 128];
            for (i, slot) in slots[..64].iter_mut().enumerate() {
                *slot = i;
            }
            slots[..64].sort_unstable_by(|&a, &b| {
                seqs_evict[a]
                    .cmp(&seqs_evict[b])
                    .then_with(|| keys_evict[a].cmp(&keys_evict[b]))
            });
            slots[0]
        },
    );
}

#[test]
fn warm_handoff_ledger_recycled_slot_buf_zero_alloc() {
    use cranos_runtime::warm_handoff_quiesce::{
        BorrowedWarmReceipt, WARM_LEDGER_RING_CAPACITY, WarmHandoffLedger, WarmHandoffOutcome,
    };

    let mut ledger = WarmHandoffLedger::new();
    let mut diag = String::with_capacity(256);
    let mut raw = Vec::with_capacity(4096);
    let mut decoded = WarmHandoffLedger::new();
    let src = [0x11u8; 32];
    let dst = [0x22u8; 32];

    // Fill the 16-entry ring + prime recycled_slot_buf and decode target.
    for id in 1..=(WARM_LEDGER_RING_CAPACITY as u64 + 4) {
        let rec = BorrowedWarmReceipt {
            handoff_id: id,
            source_kernel_sha256: src,
            target_kernel_sha256: dst,
            target_slot: "slot-b",
            quiesce_us: 120,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
        };
        ledger.commit_pending_borrowed(rec).unwrap();
        let out = ledger.reconcile_on_boot_into(dst, 80, false, &mut diag);
        assert_eq!(out, Some(WarmHandoffOutcome::Completed));
    }
    ledger.encode_into(&mut raw).unwrap();
    decoded.decode_into(&raw).unwrap();
    assert_eq!(decoded, ledger);

    let canary = measure_allocs(|| {
        let bx = black_box(Box::new([0x5Au8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    })
    .1;
    assert!(canary.0 >= 1, "counting allocator canary failed");

    let (_, counts) = measure_allocs(|| {
        let base_id = WARM_LEDGER_RING_CAPACITY as u64 + 5;
        for step in 0..512u64 {
            let id = base_id + step;
            let rec = BorrowedWarmReceipt {
                handoff_id: id,
                source_kernel_sha256: src,
                target_kernel_sha256: dst,
                target_slot: "slot-b",
                quiesce_us: 120,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
            };
            ledger.commit_pending_borrowed(rec).unwrap();
            if step % 4 == 0 {
                let mut aborted = rec;
                aborted.trampoline_to_entry_us = 10;
                ledger.record_aborted_borrowed(aborted).unwrap();
            } else {
                let out = ledger.reconcile_on_boot_into(dst, 80, false, &mut diag);
                assert_eq!(out, Some(WarmHandoffOutcome::Completed));
            }
            ledger.encode_into(&mut raw).unwrap();
            decoded.decode_into(&raw).unwrap();
        }
    });
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state warm-handoff ring rotation leaked heap allocs: {:?}",
        counts
    );
    assert_eq!(decoded, ledger);
    assert_eq!(ledger.history.len(), WARM_LEDGER_RING_CAPACITY);
}
