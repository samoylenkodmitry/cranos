use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, Lockfile, Manifest, PackageSourceInput, UnitKind,
    parse_workspace_defaults,
};
use cranos_runtime::cargo_pipeline::{
    ArtifactKind, ArtifactStore, AtomicCancelFlag, BuildScriptDirectiveRef, CargoPipeline,
    CompiledUnitOutput, DirectiveRejectReason, MAX_BUILD_SCRIPT_DIRECTIVE_LINE_BYTES,
    MAX_BUILD_SCRIPT_DIRECTIVES, MAX_BUILD_SCRIPT_STDOUT_BYTES, MemoryArtifactStore, NeverCancel,
    PipelineConfig, PipelineError, StoredArtifact, UnitCompileRequest, UnitCompilerBackend,
    inspect_elf64_for_loader, parse_build_script_directive, parse_build_script_stdout,
    probe_graph_cache_hits_into, probe_keys_cache_hits_into,
};
use cranos_runtime::elf_archive::{ArchiveWriteMember, write_gnu_archive};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout};
use cranos_runtime::elf_loader_policy::{
    AslrMode, BinaryTrustTier, ElfLoadDeny, ElfLoaderPolicy, ElfSegmentSpec, MAX_LOAD_SEGMENTS,
    MAX_PLANNED_REGIONS, MappedRegion, RegionKind, SegmentFlags,
};
use cranos_runtime::proc_macro_sandbox::{ResourceUsageSample, SandboxDeny};
use cranos_runtime::worker::worker_image;
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    let mut d = [0u8; 32];
    d.copy_from_slice(&out);
    d
}

fn hex32(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in d {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

struct RustcToolchain {
    bin: std::ffi::OsString,
    clear_rustup_toolchain: bool,
    target: &'static str,
    rlibs: Vec<PathBuf>,
}

fn find_rustc_sysroot_rlibs() -> Option<RustcToolchain> {
    let mut candidates: Vec<(std::ffi::OsString, bool)> = Vec::new();
    if let Some(env_rustc) = std::env::var_os("RUSTC") {
        candidates.push((env_rustc, false));
    }
    candidates.push((std::ffi::OsString::from("rustc"), false));
    candidates.push((std::ffi::OsString::from("rustc"), true));

    for (bin, clear_tc) in candidates {
        let mut cmd = Command::new(&bin);
        if clear_tc {
            cmd.env_remove("RUSTUP_TOOLCHAIN");
        }
        let Ok(sysroot_out) = cmd.args(["--print", "sysroot"]).output() else {
            continue;
        };
        if !sysroot_out.status.success() {
            continue;
        }
        let sysroot = PathBuf::from(String::from_utf8_lossy(&sysroot_out.stdout).trim());
        for target in ["x86_64-unknown-none", "x86_64-unknown-linux-gnu"] {
            let lib_dir = sysroot.join("lib/rustlib").join(target).join("lib");
            let Ok(entries) = std::fs::read_dir(&lib_dir) else {
                continue;
            };
            let mut rlibs = Vec::new();
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(name) = p.file_name().and_then(|n| n.to_str())
                    && (name.starts_with("libcore-") || name.starts_with("libcompiler_builtins-"))
                    && name.ends_with(".rlib")
                {
                    rlibs.push(p);
                }
            }
            rlibs.sort();
            if rlibs.len() >= 2 {
                return Some(RustcToolchain {
                    bin,
                    clear_rustup_toolchain: clear_tc,
                    target,
                    rlibs,
                });
            }
        }
    }
    None
}

// Extracts global/weak defined ELF64 symbol names from an ET_REL object so write_gnu_archive
// builds a real GNU `ar` symbol index for demand extraction in `elf_link`.
fn extract_elf64_defined_symbols(obj: &[u8]) -> Vec<String> {
    let rd16 = |o: usize| u16::from_le_bytes(obj[o..o + 2].try_into().unwrap());
    let rd32 = |o: usize| u32::from_le_bytes(obj[o..o + 4].try_into().unwrap());
    let rd64 = |o: usize| u64::from_le_bytes(obj[o..o + 8].try_into().unwrap());

    let e_shoff = rd64(40) as usize;
    let e_shentsize = rd16(58) as usize;
    let e_shnum = rd16(60) as usize;
    let mut syms = Vec::new();
    for i in 0..e_shnum {
        let sh = e_shoff + i * e_shentsize;
        let sh_type = rd32(sh + 4);
        if sh_type != 2 {
            // SHT_SYMTAB
            continue;
        }
        let sh_offset = rd64(sh + 24) as usize;
        let sh_size = rd64(sh + 32) as usize;
        let sh_link = rd32(sh + 40) as usize;
        let sh_entsize = rd64(sh + 56) as usize;

        let str_sh = e_shoff + sh_link * e_shentsize;
        let str_off = rd64(str_sh + 24) as usize;
        let str_size = rd64(str_sh + 32) as usize;
        let strtab = &obj[str_off..str_off + str_size];

        let count = sh_size / sh_entsize;
        for s in 0..count {
            let off = sh_offset + s * sh_entsize;
            let st_name = rd32(off) as usize;
            let st_info = obj[off + 4];
            let st_shndx = rd16(off + 6);
            let bind = st_info >> 4;
            if (bind == 1 || bind == 2) && st_shndx != 0 && st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if let Ok(name) = core::str::from_utf8(&tail[..end])
                    && !name.is_empty()
                {
                    syms.push(String::from(name));
                }
            }
        }
    }
    syms.sort();
    syms.dedup();
    syms
}

struct RealRustcWorkspaceBackend {
    rustc: std::ffi::OsString,
    clear_rustup_toolchain: bool,
    target: &'static str,
    tmp_dir: PathBuf,
    sources: BTreeMap<String, String>,
    build_script_stdout: String,
    compile_log: Vec<String>,
    cancel_after_compiles: Option<(usize, &'static AtomicBool)>,
}

impl UnitCompilerBackend for RealRustcWorkspaceBackend {
    fn compile_unit(&mut self, req: &UnitCompileRequest<'_>) -> Result<CompiledUnitOutput, String> {
        let label = format!("{}:{}", req.unit.package.name, req.unit.kind.as_str());
        self.compile_log.push(label);

        if let Some((limit, flag)) = self.cancel_after_compiles
            && self.compile_log.len() >= limit
        {
            flag.store(true, Ordering::Release);
        }

        if req.unit.kind == UnitKind::BuildScript {
            return Ok(CompiledUnitOutput {
                kind: ArtifactKind::BuildScriptOutput,
                bytes: self.build_script_stdout.as_bytes().to_vec(),
                build_script_stdout: Some(self.build_script_stdout.clone()),
                sandbox_usage: Some(ResourceUsageSample {
                    elapsed_wall_ms: 12,
                    peak_memory_mib: 24,
                    output_bytes: self.build_script_stdout.len() as u64,
                }),
            });
        }

        let src_key = format!("{}/{}", req.unit.package.name, req.unit.source_path);
        let src_text = self
            .sources
            .get(&src_key)
            .ok_or_else(|| format!("missing source for {src_key}"))?;
        let unit_dir = self.tmp_dir.join(format!(
            "{}-{}",
            req.unit.crate_name,
            hex32(&req.effective_cache_key)
        ));
        std::fs::create_dir_all(&unit_dir).map_err(|e| format!("mkdir: {e}"))?;
        let src_file = unit_dir.join("input.rs");
        let obj_file = unit_dir.join(format!("{}.o", req.unit.crate_name));
        std::fs::write(&src_file, src_text).map_err(|e| format!("write src: {e}"))?;

        let mut cmd = Command::new(&self.rustc);
        if self.clear_rustup_toolchain {
            cmd.env_remove("RUSTUP_TOOLCHAIN");
        }
        cmd.args([
            "--edition",
            &req.unit.edition,
            "--crate-name",
            &req.unit.crate_name,
            "--target",
            self.target,
            "--crate-type",
            "lib",
            "--emit=obj",
            "-C",
            "panic=abort",
            "-C",
            "opt-level=2",
            "-C",
            "relocation-model=pic",
        ]);
        // Forward every validated --cfg from `req.invocation.args` (including build.rs cfgs!).
        let args = &req.invocation.args;
        let mut i = 0usize;
        while i < args.len() {
            if args[i] == "--cfg" && i + 1 < args.len() {
                cmd.arg("--cfg").arg(&args[i + 1]);
                i += 2;
            } else {
                i += 1;
            }
        }
        // Inject validated cargo::rustc-env pairs from build.rs!
        for (k, v) in req.extra_env {
            cmd.env(k, v);
        }
        cmd.arg(&src_file).arg("-o").arg(&obj_file);

        let output = cmd.output().map_err(|e| format!("spawn rustc: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "rustc failed for {}: {}",
                req.unit.crate_name,
                String::from_utf8_lossy(&output.stderr)
            ));
        }

        let obj_bytes = std::fs::read(&obj_file).map_err(|e| format!("read obj: {e}"))?;
        if req.unit.kind == UnitKind::Lib {
            let defined_syms = extract_elf64_defined_symbols(&obj_bytes);
            let sym_refs: Vec<&str> = defined_syms.iter().map(String::as_str).collect();
            let obj_member_name = format!("{}.0.rcgu.o", req.unit.crate_name);
            let rmeta = format!("cranos-rmeta:{}", req.unit.crate_name);
            let archive_bytes = write_gnu_archive(&[
                ArchiveWriteMember {
                    name: "lib.rmeta",
                    data: rmeta.as_bytes(),
                    defined_symbols: &[],
                },
                ArchiveWriteMember {
                    name: &obj_member_name,
                    data: &obj_bytes,
                    defined_symbols: &sym_refs,
                },
            ])
            .map_err(|e| format!("write_gnu_archive: {e}"))?;
            Ok(CompiledUnitOutput {
                kind: ArtifactKind::RlibArchive,
                bytes: archive_bytes,
                build_script_stdout: None,
                sandbox_usage: None,
            })
        } else {
            Ok(CompiledUnitOutput {
                kind: ArtifactKind::Object,
                bytes: obj_bytes,
                build_script_stdout: None,
                sandbox_usage: None,
            })
        }
    }
}

fn plan_three_crate_workspace(
    target: &str,
    math_src: &str,
    fmt_src: &str,
    app_src: &str,
    build_rs_src: &str,
) -> BuildGraph {
    let workspace_toml = r#"
[workspace.package]
edition = "2024"
version = "0.1.0"
"#;
    let defaults = parse_workspace_defaults(workspace_toml).unwrap();

    let lock_src = r#"
version = 4

[[package]]
name = "math-lib"
version = "0.1.0"

[[package]]
name = "format-helper"
version = "0.1.0"

[[package]]
name = "app-bin"
version = "0.1.0"
dependencies = [
 "math-lib 0.1.0",
 "format-helper 0.1.0",
]
"#;
    let lock = Lockfile::parse(lock_src).unwrap();

    let math_manifest = Manifest::parse(
        r#"
[package]
name = "math-lib"
version.workspace = true
edition.workspace = true
"#,
        Some(&defaults),
    )
    .unwrap();
    let fmt_manifest = Manifest::parse(
        r#"
[package]
name = "format-helper"
version.workspace = true
edition.workspace = true
"#,
        Some(&defaults),
    )
    .unwrap();
    let app_manifest = Manifest::parse(
        r#"
[package]
name = "app-bin"
version.workspace = true
edition.workspace = true
build = "build.rs"

[[bin]]
name = "app-bin"
path = "src/main.rs"

[dependencies]
math-lib = "0.1.0"
format-helper = "0.1.0"
"#,
        Some(&defaults),
    )
    .unwrap();

    let mut app_combined_hasher = Sha256::new();
    app_combined_hasher.update(app_src.as_bytes());
    app_combined_hasher.update(b"\0BUILD_RS\0");
    app_combined_hasher.update(build_rs_src.as_bytes());
    let mut app_sha = [0u8; 32];
    app_sha.copy_from_slice(&app_combined_hasher.finalize());

    let packages = vec![
        PackageSourceInput {
            manifest: math_manifest,
            source_tree_sha256: sha256(math_src.as_bytes()),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: fmt_manifest,
            source_tree_sha256: sha256(fmt_src.as_bytes()),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: app_manifest,
            source_tree_sha256: app_sha,
            has_default_build_rs: true,
        },
    ];

    let mut cfg = BuildPlanConfig::cranos_default("app-bin", sha256(b"rustc-1.100-nightly-cranos"));
    cfg.target_triple = String::from(target);
    cfg.root_bin = Some(String::from("app-bin"));
    BuildGraph::plan(&lock, &packages, &cfg).expect("plan 3-crate workspace")
}

#[test]
fn real_rustc_multi_crate_workspace_build_link_verify_incremental_and_determinism() {
    let Some(tc) = find_rustc_sysroot_rlibs() else {
        #[cfg(target_os = "linux")]
        panic!("expected an x86_64 ELF rustc sysroot (none/linux-gnu) on Linux");
        #[cfg(not(target_os = "linux"))]
        {
            eprintln!("skipping real rustc pipeline test: no x86_64 ELF target sysroot installed");
            return;
        }
    };
    let target = tc.target;
    let sysroot_rlib_paths = tc.rlibs;

    let sysroot_blobs: Vec<(String, Vec<u8>)> = sysroot_rlib_paths
        .iter()
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(p).unwrap(),
            )
        })
        .collect();
    let sysroot_inputs: Vec<LinkInput<'_>> = sysroot_blobs
        .iter()
        .map(|(n, b)| LinkInput { name: n, bytes: b })
        .collect();

    let math_src_v1 = r#"#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn cranos_math_fma(a: u64, b: u64, c: u64) -> u64 {
    a.wrapping_mul(b).wrapping_add(c)
}
#[unsafe(no_mangle)]
pub extern "C" fn cranos_unused_dead_fn(x: u64) -> u64 {
    x.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}
"#;
    let math_src_v2 = r#"#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn cranos_math_fma(a: u64, b: u64, c: u64) -> u64 {
    a.wrapping_mul(b).wrapping_add(c).wrapping_add(42)
}
"#;
    let fmt_src_v1 = r#"#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn cranos_tag_hash(ptr: *const u8, len: usize) -> u64 {
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in slice {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
"#;
    let app_src_v1 = r#"#![no_std]
#![no_main]

#[cfg(not(cranos_native_pipe))]
compile_error!("missing build.rs cargo::rustc-cfg=cranos_native_pipe");

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

unsafe extern "C" {
    fn cranos_math_fma(a: u64, b: u64, c: u64) -> u64;
    fn cranos_tag_hash(ptr: *const u8, len: usize) -> u64;
}

const BUILD_TAG: &str = env!("BUILD_TAG");
static mut STATE: u64 = 13;

#[unsafe(no_mangle)]
pub extern "C" fn _start(x: u64) -> u64 {
    let mut acc = unsafe { cranos_math_fma(x, 3, 7) };
    for piece in "cranos,track-f,native".split(',') {
        acc ^= piece.len() as u64;
    }
    let tag_h = unsafe { cranos_tag_hash(BUILD_TAG.as_ptr(), BUILD_TAG.len()) };
    unsafe {
        STATE = STATE.wrapping_add(acc).wrapping_add(tag_h);
        STATE
    }
}
"#;
    let app_src_v2 = app_src_v1.replace("STATE: u64 = 13;", "STATE: u64 = 99;");
    let build_rs_v1 = "cargo::rustc-cfg=cranos_native_pipe\ncargo::rustc-env=BUILD_TAG=v1\ncargo::rerun-if-changed=build.rs\n";
    let build_rs_v2 = "cargo::rustc-cfg=cranos_native_pipe\ncargo::rustc-env=BUILD_TAG=v2\ncargo::rerun-if-changed=build.rs\n";

    let tmp_dir =
        std::env::temp_dir().join(format!("cranos-cargo-pipeline-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let pipe_cfg = PipelineConfig {
        link_config: LinkConfig {
            layout: LinkLayout::Standalone,
            entry: String::from("_start"),
            gc_sections: true,
        },
        ..PipelineConfig::default()
    };

    let make_sources = |m: &str, f: &str, a: &str| {
        let mut map = BTreeMap::new();
        map.insert(String::from("math-lib/src/lib.rs"), String::from(m));
        map.insert(String::from("format-helper/src/lib.rs"), String::from(f));
        map.insert(String::from("app-bin/src/main.rs"), String::from(a));
        map
    };

    // 1. 3-Build Bit-Exact Reproducibility across fresh MemoryArtifactStores.
    let graph_v1 =
        plan_three_crate_workspace(target, math_src_v1, fmt_src_v1, app_src_v1, build_rs_v1);
    assert_eq!(graph_v1.units().len(), 4); // math-lib, format-helper, app-bin build.rs, app-bin
    assert_eq!(graph_v1.wave_count(), 2);

    let mut clean_elf_hashes = Vec::new();
    let mut clean_receipt_hashes = Vec::new();
    let mut warm_store = MemoryArtifactStore::new();
    let mut first_elf_bytes = Vec::new();
    let mut first_receipt = None;

    for run in 0..3 {
        let mut store = MemoryArtifactStore::new();
        let mut backend = RealRustcWorkspaceBackend {
            rustc: tc.bin.clone(),
            clear_rustup_toolchain: tc.clear_rustup_toolchain,
            target,
            tmp_dir: tmp_dir.join(format!("clean-{run}")),
            sources: make_sources(math_src_v1, fmt_src_v1, app_src_v1),
            build_script_stdout: String::from(build_rs_v1),
            compile_log: Vec::new(),
            cancel_after_compiles: None,
        };
        let receipt = CargoPipeline::execute(
            &graph_v1,
            &pipe_cfg,
            &mut store,
            &mut backend,
            &sysroot_inputs,
            &NeverCancel,
        )
        .expect("clean real-rustc pipeline execution must succeed");

        assert_eq!(receipt.total_units, 4);
        assert_eq!(receipt.total_waves, 2);
        assert_eq!(receipt.cached_units, 0);
        assert_eq!(receipt.compiled_units, 4);
        assert_eq!(receipt.build_scripts_run, 1);
        assert_eq!(receipt.linked_bins.len(), 1);
        let bin = &receipt.linked_bins[0];
        assert!(!bin.from_cache);
        assert_eq!(bin.crate_name, "app_bin");
        assert!(bin.loader_plan.entry_point >= 0x80_0020_0000);
        assert!(bin.loader_plan.region_count >= 10);
        let stats = bin.link_stats.as_ref().expect("fresh link stats present");
        assert!(stats.archive_members_loaded >= 2);
        assert!(stats.code_bytes > 0);

        // Also validate the emitted ELF64 directly with CranOS's standalone worker_image loader!
        let cached_elf = store
            .get_verified(&bin.cache_key)
            .unwrap()
            .expect("linked ELF stored in cache");
        let parsed_img = worker_image(&cached_elf.bytes)
            .expect("linked ELF64 must be accepted by CranOS worker_image");
        assert_eq!(parsed_img.entry, bin.loader_plan.entry_point);

        clean_elf_hashes.push(bin.elf_sha256);
        clean_receipt_hashes.push(receipt.reproducible_sha256);
        if run == 0 {
            first_elf_bytes = cached_elf.bytes.clone();
            first_receipt = Some(receipt);
            warm_store = store;
        }
    }
    assert_eq!(clean_elf_hashes[0], clean_elf_hashes[1]);
    assert_eq!(clean_elf_hashes[1], clean_elf_hashes[2]);
    assert_eq!(clean_receipt_hashes[0], clean_receipt_hashes[1]);
    assert_eq!(clean_receipt_hashes[1], clean_receipt_hashes[2]);
    let first_receipt = first_receipt.unwrap();
    println!(
        "E2E_REAL_RUSTC target={} elf_bytes={} elf_sha256={} reproducible_sha256={}",
        target,
        first_elf_bytes.len(),
        hex32(&clean_elf_hashes[0]),
        hex32(&clean_receipt_hashes[0]),
    );

    // 2. Second build on warm cache: 100% cache hits (0 compiles, 0 build.rs runs!).
    let mut hit_backend = RealRustcWorkspaceBackend {
        rustc: tc.bin.clone(),
        clear_rustup_toolchain: tc.clear_rustup_toolchain,
        target,
        tmp_dir: tmp_dir.join("hit-run"),
        sources: make_sources(math_src_v1, fmt_src_v1, app_src_v1),
        build_script_stdout: String::from(build_rs_v1),
        compile_log: Vec::new(),
        cancel_after_compiles: None,
    };
    let hit_receipt = CargoPipeline::execute(
        &graph_v1,
        &pipe_cfg,
        &mut warm_store,
        &mut hit_backend,
        &sysroot_inputs,
        &NeverCancel,
    )
    .expect("warm cached build succeeds");
    assert_eq!(hit_receipt.cached_units, 4);
    assert_eq!(hit_receipt.compiled_units, 0);
    assert_eq!(hit_receipt.build_scripts_run, 0);
    assert!(hit_backend.compile_log.is_empty());
    assert!(hit_receipt.linked_bins[0].from_cache);
    assert_eq!(hit_receipt.linked_bins[0].elf_sha256, clean_elf_hashes[0]);
    assert_eq!(hit_receipt.reproducible_sha256, clean_receipt_hashes[0]);

    // 3. Modify ONLY app-bin source: math-lib + format-helper stay cached; app-bin rebuilds.
    let graph_app_v2 =
        plan_three_crate_workspace(target, math_src_v1, fmt_src_v1, &app_src_v2, build_rs_v1);
    let mut app_backend = RealRustcWorkspaceBackend {
        rustc: tc.bin.clone(),
        clear_rustup_toolchain: tc.clear_rustup_toolchain,
        target,
        tmp_dir: tmp_dir.join("app-v2"),
        sources: make_sources(math_src_v1, fmt_src_v1, &app_src_v2),
        build_script_stdout: String::from(build_rs_v1),
        compile_log: Vec::new(),
        cancel_after_compiles: None,
    };
    let app_v2_receipt = CargoPipeline::execute(
        &graph_app_v2,
        &pipe_cfg,
        &mut warm_store,
        &mut app_backend,
        &sysroot_inputs,
        &NeverCancel,
    )
    .expect("incremental app-v2 build succeeds");
    // math-lib and format-helper are 100% cached (app-bin's package source digest changed so
    // app-bin + its build.rs re-evaluated, while both library dependencies stayed cached!).
    assert_eq!(app_v2_receipt.cached_units, 2);
    assert_eq!(app_v2_receipt.compiled_units, 2);
    assert!(
        !app_backend
            .compile_log
            .iter()
            .any(|l| l.starts_with("math-lib:"))
    );
    assert!(
        !app_backend
            .compile_log
            .iter()
            .any(|l| l.starts_with("format-helper:"))
    );
    assert_ne!(
        app_v2_receipt.linked_bins[0].elf_sha256,
        clean_elf_hashes[0]
    );

    // 4. Modify ONLY build.rs stdout (`BUILD_TAG=v1 -> v2`): changes app-bin effective key and
    //    emits distinct valid ELF64 while math-lib and format-helper remain cached!
    let graph_bs_v2 =
        plan_three_crate_workspace(target, math_src_v1, fmt_src_v1, app_src_v1, build_rs_v2);
    let mut bs_backend = RealRustcWorkspaceBackend {
        rustc: tc.bin.clone(),
        clear_rustup_toolchain: tc.clear_rustup_toolchain,
        target,
        tmp_dir: tmp_dir.join("bs-v2"),
        sources: make_sources(math_src_v1, fmt_src_v1, app_src_v1),
        build_script_stdout: String::from(build_rs_v2),
        compile_log: Vec::new(),
        cancel_after_compiles: None,
    };
    let bs_v2_receipt = CargoPipeline::execute(
        &graph_bs_v2,
        &pipe_cfg,
        &mut warm_store,
        &mut bs_backend,
        &sysroot_inputs,
        &NeverCancel,
    )
    .expect("incremental build.rs v2 build succeeds");
    assert_eq!(bs_v2_receipt.cached_units, 2);
    assert_eq!(bs_v2_receipt.build_scripts_run, 1);
    assert_ne!(bs_v2_receipt.linked_bins[0].elf_sha256, clean_elf_hashes[0]);

    // 5. Modify math-lib: dirty cone rebuilds math-lib + app-bin while format-helper + build.rs stay cached!
    let graph_math_v2 =
        plan_three_crate_workspace(target, math_src_v2, fmt_src_v1, app_src_v1, build_rs_v1);
    let mut math_backend = RealRustcWorkspaceBackend {
        rustc: tc.bin.clone(),
        clear_rustup_toolchain: tc.clear_rustup_toolchain,
        target,
        tmp_dir: tmp_dir.join("math-v2"),
        sources: make_sources(math_src_v2, fmt_src_v1, app_src_v1),
        build_script_stdout: String::from(build_rs_v1),
        compile_log: Vec::new(),
        cancel_after_compiles: None,
    };
    let math_v2_receipt = CargoPipeline::execute(
        &graph_math_v2,
        &pipe_cfg,
        &mut warm_store,
        &mut math_backend,
        &sysroot_inputs,
        &NeverCancel,
    )
    .expect("incremental math-v2 dirty-cone build succeeds");
    assert_eq!(math_v2_receipt.cached_units, 2); // format-helper + build.rs cached!
    assert_eq!(math_v2_receipt.compiled_units, 2); // math-lib + app-bin rebuilt!
    assert_eq!(math_v2_receipt.build_scripts_run, 0);
    assert!(math_backend.compile_log.iter().any(|l| l == "math-lib:lib"));
    assert!(math_backend.compile_log.iter().any(|l| l == "app-bin:bin"));
    assert!(
        !math_backend
            .compile_log
            .iter()
            .any(|l| l.starts_with("format-helper:"))
    );
    assert_ne!(
        math_v2_receipt.linked_bins[0].elf_sha256,
        clean_elf_hashes[0]
    );

    // 6. Tamper detection: flipping 1 bit in cached math-lib .rlib fails closed with ArtifactTampered!
    let math_uid = graph_v1
        .units()
        .iter()
        .find(|u| u.package.name == "math-lib")
        .unwrap()
        .id;
    let math_key = first_receipt.effective_unit_keys[math_uid.index()];
    let mut tampered_store = warm_store.clone();
    let orig_math = tampered_store
        .get_verified(&math_key)
        .unwrap()
        .unwrap()
        .clone();
    let mut bad_bytes = orig_math.bytes.clone();
    bad_bytes[0] ^= 0x01;
    tampered_store.insert_unverified(
        math_key,
        StoredArtifact {
            kind: orig_math.kind,
            bytes: bad_bytes,
            content_sha256: orig_math.content_sha256,
            build_script_output: None,
        },
    );
    let err = CargoPipeline::execute(
        &graph_v1,
        &pipe_cfg,
        &mut tampered_store,
        &mut hit_backend,
        &sysroot_inputs,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(
        matches!(err, PipelineError::ArtifactTampered { unit, .. } if unit == math_uid),
        "expected ArtifactTampered for math-lib, got {err:?}"
    );

    // 7. Cooperative cancellation mid-wave leaves cache strictly clean with zero partial writes.
    static CANCEL_FLAG: AtomicBool = AtomicBool::new(false);
    CANCEL_FLAG.store(false, Ordering::Release);
    let mut cancel_store = MemoryArtifactStore::new();
    let mut cancel_backend = RealRustcWorkspaceBackend {
        rustc: tc.bin.clone(),
        clear_rustup_toolchain: tc.clear_rustup_toolchain,
        target,
        tmp_dir: tmp_dir.join("cancelled"),
        sources: make_sources(math_src_v1, fmt_src_v1, app_src_v1),
        build_script_stdout: String::from(build_rs_v1),
        compile_log: Vec::new(),
        cancel_after_compiles: Some((2, &CANCEL_FLAG)),
    };
    let cancel_err = CargoPipeline::execute(
        &graph_v1,
        &pipe_cfg,
        &mut cancel_store,
        &mut cancel_backend,
        &sysroot_inputs,
        &AtomicCancelFlag(&CANCEL_FLAG),
    )
    .unwrap_err();
    assert!(
        matches!(
            cancel_err,
            PipelineError::Cancelled {
                wave: 0,
                completed_units: 1
            }
        ),
        "expected Cancelled after 1 unit, got {cancel_err:?}"
    );
    // Unit #2 triggered cancellation during compile_unit -> must NOT have been committed!
    assert_eq!(cancel_store.entry_count(), 1);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn adversarial_build_script_directives_sandbox_and_loader_rejections() {
    // 1. Valid modern `cargo::` and legacy `cargo:` directives parse cleanly.
    let valid_stdout = "\
plain build log line ignored\r\n\
cargo::rustc-cfg=cranos_native\n\
cargo:rustc-cfg=feature=\"simd\"\n\
cargo::rustc-env=BUILD_REV=abc_123-45\n\
cargo:rustc-link-lib=static=cranos_math\n\
cargo::rustc-link-search=native=native_libs/x86_64\n\
cargo::rerun-if-changed=build.rs\n\
cargo:rerun-if-env-changed=CRANOS_TARGET_CPU\n\
cargo::warning=deterministic offline build\n";
    let parsed = parse_build_script_stdout(valid_stdout, None).expect("valid stdout parses");
    assert_eq!(parsed.cfgs, vec!["cranos_native", "feature=\"simd\""]);
    assert_eq!(
        parsed.envs,
        vec![(String::from("BUILD_REV"), String::from("abc_123-45"))]
    );
    assert_eq!(parsed.link_libs.len(), 1);
    assert_eq!(parsed.link_search_paths.len(), 1);
    assert_eq!(parsed.rerun_if_changed, vec!["build.rs"]);
    assert_eq!(parsed.rerun_if_env_changed, vec!["CRANOS_TARGET_CPU"]);
    assert_eq!(parsed.warnings, vec!["deterministic offline build"]);

    // 2. 500+ adversarial build.rs directive inputs -> 0 panics, 100% fail-closed.
    let mut bad_cases: Vec<(&str, DirectiveRejectReason)> = vec![
        (
            "cargo::rustc-flags=-C link-arg=-evil",
            DirectiveRejectReason::ArbitraryRustcFlagForbidden,
        ),
        (
            "cargo:rustc-flags=--cfg foo",
            DirectiveRejectReason::ArbitraryRustcFlagForbidden,
        ),
        (
            "cargo::rustc-link-arg=-T/etc/passwd",
            DirectiveRejectReason::ArbitraryRustcFlagForbidden,
        ),
        (
            "cargo::rustc-link-arg-bin=app=-zexecstack",
            DirectiveRejectReason::ArbitraryRustcFlagForbidden,
        ),
        (
            "cargo::rustc-cdylib-link-arg=-Wl,--evil",
            DirectiveRejectReason::ArbitraryRustcFlagForbidden,
        ),
        (
            "cargo::rerun-if-changed=../secret",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=src/../../etc/shadow",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=/etc/passwd",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=/cranos/keys",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=/esp/EFI/boot.efi",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=a\\b",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rerun-if-changed=a//b",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rustc-link-search=native=/proc/self",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rustc-link-search=../../host",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rustc-link-lib=static=../evil",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rustc-link-lib=evil/lib",
            DirectiveRejectReason::PathTraversal,
        ),
        (
            "cargo::rustc-cfg=foo;rm -rf /",
            DirectiveRejectReason::ShellMetacharacter,
        ),
        (
            "cargo::rustc-cfg=foo|bar",
            DirectiveRejectReason::ShellMetacharacter,
        ),
        (
            "cargo::rustc-env=KEY=val$(id)",
            DirectiveRejectReason::ShellMetacharacter,
        ),
        (
            "cargo::rustc-env=KEY=`uname`",
            DirectiveRejectReason::ShellMetacharacter,
        ),
        (
            "cargo::rustc-env=KEY=a;b",
            DirectiveRejectReason::ShellMetacharacter,
        ),
        (
            "cargo::rustc-cfg=bad\0cfg",
            DirectiveRejectReason::ContainsNulOrControl,
        ),
        (
            "cargo::warning=evil\x07bell",
            DirectiveRejectReason::ContainsNulOrControl,
        ),
        (
            "cargo::warning=trojan\u{202E}txt",
            DirectiveRejectReason::ContainsNulOrControl,
        ),
        (
            "cargo::unknown-verb=123",
            DirectiveRejectReason::UnknownDirective,
        ),
        ("cargo::rustc-cfg", DirectiveRejectReason::MalformedSyntax),
        ("cargo::rustc-cfg=", DirectiveRejectReason::MalformedSyntax),
        (
            "cargo::rustc-cfg=123invalid",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rustc-cfg=k=unquoted",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rustc-env=NO_EQUALS",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rustc-env=9BAD=val",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rustc-link-lib=badkind=foo",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rustc-link-search=badkind=foo",
            DirectiveRejectReason::MalformedSyntax,
        ),
        (
            "cargo::rerun-if-env-changed=bad-ident",
            DirectiveRejectReason::MalformedSyntax,
        ),
    ];

    // Generate 500 additional synthetic adversarial fuzz-style directive lines.
    let mut dynamic_bad: Vec<String> = Vec::with_capacity(500);
    for i in 0..500usize {
        let s = match i % 10 {
            0 => format!("cargo::rerun-if-changed=dir{i}/../escape"),
            1 => format!("cargo::rustc-env=K{i}=val;echo_{i}"),
            2 => format!("cargo::rustc-flags=-L /tmp/x{i}"),
            3 => format!("cargo::rustc-link-search=/etc/dir{i}"),
            4 => format!("cargo::rustc-cfg=cfg{i}\x01bad"),
            5 => format!("cargo::rustc-link-lib=lib{i}&evil"),
            6 => format!("cargo::evil-directive-{i}=payload"),
            7 => format!("cargo::rustc-cfg={i}bad_ident"),
            8 => format!("cargo::rustc-env=BAD-KEY-{i}=1"),
            _ => format!("cargo::rustc-link-arg=-Wl,{i}"),
        };
        dynamic_bad.push(s);
    }

    for (line, expected) in bad_cases.drain(..) {
        assert_eq!(
            parse_build_script_directive(line).unwrap_err(),
            expected,
            "line: {line:?}"
        );
    }
    for line in &dynamic_bad {
        assert!(
            parse_build_script_directive(line).is_err(),
            "adversarial line must fail closed: {line:?}"
        );
    }

    // Oversized line, oversized stdout, and too-many-directives fail closed.
    let huge_line = format!(
        "cargo::warning={}",
        "a".repeat(MAX_BUILD_SCRIPT_DIRECTIVE_LINE_BYTES)
    );
    assert_eq!(
        parse_build_script_directive(&huge_line).unwrap_err(),
        DirectiveRejectReason::LineTooLong
    );
    let huge_stdout = "a".repeat(MAX_BUILD_SCRIPT_STDOUT_BYTES + 1);
    assert!(matches!(
        parse_build_script_stdout(&huge_stdout, None),
        Err(PipelineError::BuildScriptDirective {
            reason: DirectiveRejectReason::StdoutTooLarge,
            ..
        })
    ));
    let mut too_many = String::new();
    for i in 0..=MAX_BUILD_SCRIPT_DIRECTIVES {
        too_many.push_str(&format!("cargo::rustc-cfg=c_{i}\n"));
    }
    assert!(matches!(
        parse_build_script_stdout(&too_many, None),
        Err(PipelineError::BuildScriptDirective {
            reason: DirectiveRejectReason::TooManyDirectives,
            ..
        })
    ));

    // 3. Sandbox resource-bomb rejection during pipeline execution.
    struct BombBuildScriptBackend;
    impl UnitCompilerBackend for BombBuildScriptBackend {
        fn compile_unit(
            &mut self,
            req: &UnitCompileRequest<'_>,
        ) -> Result<CompiledUnitOutput, String> {
            assert_eq!(req.unit.kind, UnitKind::BuildScript);
            Ok(CompiledUnitOutput {
                kind: ArtifactKind::BuildScriptOutput,
                bytes: Vec::new(),
                build_script_stdout: Some(String::new()),
                sandbox_usage: Some(ResourceUsageSample {
                    elapsed_wall_ms: 999_999,
                    peak_memory_mib: 32,
                    output_bytes: 0,
                }),
            })
        }
    }
    let graph = plan_three_crate_workspace("x86_64-unknown-cranos", "", "", "", "");
    let mut store = MemoryArtifactStore::new();
    let err = CargoPipeline::execute(
        &graph,
        &PipelineConfig::default(),
        &mut store,
        &mut BombBuildScriptBackend,
        &[],
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        PipelineError::SandboxDenied {
            deny: SandboxDeny::WallTimeoutExceeded,
            ..
        }
    ));

    // 4. Forged W^X ELF64 binary rejected by inspect_elf64_for_loader + elf_loader_policy.
    let forged_wx = build_minimal_elf64_exec(0x80_0020_0000, 0x7); // PF_R | PF_W | PF_X!
    let mut segs = [ElfSegmentSpec {
        vaddr: 0,
        offset: 0,
        filesz: 0,
        memsz: 0,
        align: 4096,
        flags: SegmentFlags::NONE,
    }; MAX_LOAD_SEGMENTS];
    let spec = inspect_elf64_for_loader(&forged_wx, &mut segs).expect("ELF64 parses");
    let mut regions = [MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }; MAX_PLANNED_REGIONS];
    let deny = ElfLoaderPolicy::default()
        .validate_and_plan_into(
            &spec,
            BinaryTrustTier::NativeToolchainBinary,
            AslrMode::DisabledForDifferentialTest,
            &mut regions,
        )
        .unwrap_err();
    assert_eq!(deny, ElfLoadDeny::WritableAndExecutableSegment);
}

fn build_minimal_elf64_exec(base_va: u64, p_flags: u32) -> Vec<u8> {
    let mut elf = vec![0u8; 8192];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&base_va.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // One PT_LOAD segment at offset 4096, size 4096, vaddr base_va.
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&p_flags.to_le_bytes());
    elf[ph + 8..ph + 16].copy_from_slice(&4096u64.to_le_bytes()); // p_offset
    elf[ph + 16..ph + 24].copy_from_slice(&base_va.to_le_bytes()); // p_vaddr
    elf[ph + 24..ph + 32].copy_from_slice(&base_va.to_le_bytes()); // p_paddr
    elf[ph + 32..ph + 40].copy_from_slice(&4096u64.to_le_bytes()); // p_filesz
    elf[ph + 40..ph + 48].copy_from_slice(&4096u64.to_le_bytes()); // p_memsz
    elf[ph + 48..ph + 56].copy_from_slice(&4096u64.to_le_bytes()); // p_align
    elf
}

fn build_64_crate_graph() -> BuildGraph {
    let mut lock_src = String::from("version = 4\n\n");
    let mut packages = Vec::with_capacity(64);
    for i in 0..64usize {
        let name = format!("crate-{i:02}");
        lock_src.push_str(&format!(
            "[[package]]\nname = \"{name}\"\nversion = \"0.1.0\"\n"
        ));
        let mut man_src =
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n");
        if i == 63 {
            man_src.push_str("[[bin]]\nname = \"crate-63\"\npath = \"src/main.rs\"\n");
        }
        if i > 0 {
            let dep_a = i - 1;
            let dep_b = i / 2;
            lock_src.push_str("dependencies = [\n");
            lock_src.push_str(&format!(" \"crate-{dep_a:02} 0.1.0\",\n"));
            if dep_b != dep_a {
                lock_src.push_str(&format!(" \"crate-{dep_b:02} 0.1.0\",\n"));
            }
            lock_src.push_str("]\n");
            man_src.push_str("[dependencies]\n");
            man_src.push_str(&format!("crate-{dep_a:02} = \"0.1.0\"\n"));
            if dep_b != dep_a {
                man_src.push_str(&format!("crate-{dep_b:02} = \"0.1.0\"\n"));
            }
        }
        lock_src.push('\n');
        let manifest = Manifest::parse(&man_src, None).unwrap();
        packages.push(PackageSourceInput {
            manifest,
            source_tree_sha256: sha256(name.as_bytes()),
            has_default_build_rs: false,
        });
    }
    let lock = Lockfile::parse(&lock_src).unwrap();
    let mut cfg = BuildPlanConfig::cranos_default("crate-63", sha256(b"rustc-64-bench"));
    cfg.root_bin = Some(String::from("crate-63"));
    BuildGraph::plan(&lock, &packages, &cfg).expect("plan 64-crate graph")
}

#[test]
fn zero_allocation_hotpath_proofs_and_64_crate_cache_benchmark() {
    #[cfg(debug_assertions)]
    const RUNS: usize = 1;
    #[cfg(not(debug_assertions))]
    const RUNS: usize = 5;

    #[cfg(debug_assertions)]
    const DIRECTIVE_ITERS: usize = 1_000;
    #[cfg(not(debug_assertions))]
    const DIRECTIVE_ITERS: usize = 100_000;

    #[cfg(debug_assertions)]
    const PROBE_ITERS: usize = 200;
    #[cfg(not(debug_assertions))]
    const PROBE_ITERS: usize = 10_000;

    #[cfg(debug_assertions)]
    const ELF_ITERS: usize = 500;
    #[cfg(not(debug_assertions))]
    const ELF_ITERS: usize = 100_000;

    // 1. Zero-allocation proof & benchmark: parse_build_script_directive.
    let lines = [
        "cargo::rustc-cfg=cranos_native_pipe",
        "cargo::rustc-env=BUILD_TAG=v1_release",
        "cargo::rustc-link-lib=static=cranos_math",
        "cargo::rustc-link-search=native=target/native",
        "cargo::rerun-if-changed=src/lib.rs",
        "cargo::rerun-if-env-changed=CRANOS_OPT",
        "cargo::warning=all good",
        "ordinary stdout noise line without cargo prefix",
    ];
    let mut times = Vec::with_capacity(RUNS);
    let mut allocs_dir = 0;
    let mut bytes_dir = 0;
    for run in 0..RUNS {
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0usize;
            for i in 0..DIRECTIVE_ITERS {
                if let Ok(Some(d)) = parse_build_script_directive(lines[i & 7]) {
                    sum += match d {
                        BuildScriptDirectiveRef::RustcCfg(s)
                        | BuildScriptDirectiveRef::RerunIfChanged(s)
                        | BuildScriptDirectiveRef::RerunIfEnvChanged(s)
                        | BuildScriptDirectiveRef::Warning(s) => s.len(),
                        BuildScriptDirectiveRef::RustcEnv { key, value } => key.len() + value.len(),
                        BuildScriptDirectiveRef::RustcLinkLib { name, .. } => name.len(),
                        BuildScriptDirectiveRef::RustcLinkSearch { path, .. } => path.len(),
                    };
                }
            }
            sum
        });
        times.push(t0.elapsed().as_micros());
        assert_ne!(acc, 0);
        if run == 0 {
            allocs_dir = allocs;
            bytes_dir = bytes;
        }
    }
    times.sort();
    assert_eq!((allocs_dir, bytes_dir), (0, 0));
    println!(
        "BENCH directive_parse_{DIRECTIVE_ITERS} median={}us allocs={} bytes={}",
        times[RUNS / 2],
        allocs_dir,
        bytes_dir
    );

    // 2. Zero-allocation proof & benchmark: 64-crate cached pipeline probe.
    let graph64 = build_64_crate_graph();
    assert_eq!(graph64.units().len(), 64);
    let mut store = MemoryArtifactStore::new();
    let mut keys64 = Vec::with_capacity(64);
    for u in graph64.units() {
        keys64.push(u.cache_key);
        store.put(
            u.cache_key,
            StoredArtifact::new(ArtifactKind::RlibArchive, vec![0xA5u8; 64], None),
        );
    }
    let mut hit_flags = [false; 64];
    times.clear();
    let mut allocs_probe = 0;
    let mut bytes_probe = 0;
    for run in 0..RUNS {
        let t0 = Instant::now();
        let (total_hits, allocs, bytes) = measure_allocs(|| {
            let mut total = 0usize;
            for _ in 0..PROBE_ITERS {
                let (h1, m1) =
                    probe_graph_cache_hits_into(&graph64, &store, &mut hit_flags).unwrap();
                let (h2, m2) = probe_keys_cache_hits_into(&keys64, &store, &mut hit_flags).unwrap();
                total += h1 + h2 + m1 + m2;
            }
            total
        });
        times.push(t0.elapsed().as_micros());
        assert_eq!(total_hits, PROBE_ITERS * 128);
        if run == 0 {
            allocs_probe = allocs;
            bytes_probe = bytes;
        }
    }
    times.sort();
    assert_eq!((allocs_probe, bytes_probe), (0, 0));
    println!(
        "BENCH cache_probe_64crates_{} median={}us allocs={} bytes={}",
        PROBE_ITERS * 128,
        times[RUNS / 2],
        allocs_probe,
        bytes_probe
    );

    // Also prove get_verified SHA-256 verification across all 64 cached artifacts allocates 0 bytes!
    let (verified_count, ver_allocs, ver_bytes) = measure_allocs(|| {
        let mut count = 0usize;
        for u in graph64.units() {
            if store.get_verified(&u.cache_key).unwrap().is_some() {
                count += 1;
            }
        }
        count
    });
    assert_eq!(verified_count, 64);
    assert_eq!((ver_allocs, ver_bytes), (0, 0));

    // 3. Zero-allocation proof & benchmark: ELF64 inspect + elf_loader_policy validation.
    let valid_elf = build_minimal_elf64_exec(0x80_0020_0000, 0x5); // PF_R | PF_X
    let policy = ElfLoaderPolicy::default();
    let mut segs = [ElfSegmentSpec {
        vaddr: 0,
        offset: 0,
        filesz: 0,
        memsz: 0,
        align: 4096,
        flags: SegmentFlags::NONE,
    }; MAX_LOAD_SEGMENTS];
    let mut regions = [MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }; MAX_PLANNED_REGIONS];

    times.clear();
    let mut allocs_elf = 0;
    let mut bytes_elf = 0;
    for run in 0..RUNS {
        let t0 = Instant::now();
        let (acc, allocs, bytes) = measure_allocs(|| {
            let mut sum = 0u64;
            for _ in 0..ELF_ITERS {
                let spec = inspect_elf64_for_loader(&valid_elf, &mut segs).unwrap();
                let plan = policy
                    .validate_and_plan_into(
                        &spec,
                        BinaryTrustTier::NativeToolchainBinary,
                        AslrMode::DisabledForDifferentialTest,
                        &mut regions,
                    )
                    .unwrap();
                sum = sum
                    .wrapping_add(plan.entry_point)
                    .wrapping_add(plan.region_count as u64);
            }
            sum
        });
        times.push(t0.elapsed().as_micros());
        assert_ne!(acc, 0);
        if run == 0 {
            allocs_elf = allocs;
            bytes_elf = bytes;
        }
    }
    times.sort();
    assert_eq!((allocs_elf, bytes_elf), (0, 0));
    println!(
        "BENCH elf_inspect_and_policy_{ELF_ITERS} median={}us allocs={} bytes={}",
        times[RUNS / 2],
        allocs_elf,
        bytes_elf
    );
}
