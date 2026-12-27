use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_runtime::build_graph::{
    ArtifactFingerprint, BuildEnvironment, BuildGraphError, BuildGraphSelftestReport, BuildPlane,
    BuildRequest, DepKind, DependencySpec, IncrementalArtifactCache, PackageId, PackageSpec,
    PlanScratch, ResolveScratch, SandboxBuildDirectives, SandboxPolicyLimits, WorkspaceGraph,
    plan_execution_waves, run_selftest,
};
use cranos_runtime::dev_acceptance::{
    ACCEPTANCE_TASK_COUNT, AcceptanceSuiteReport, acceptance_suite_tag, acceptance_suite_tag_into,
    run_acceptance_suite, write_status_json_into,
};
use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DEV_STORE_BANKS, DevCaller, DevLedger, DevOp, DevStoreIo,
    MAX_SOURCE_SNAPSHOTS, NewReceipt, SourceSearchBuffer, SourceSnapshotStore, commit_ledger_into,
    restore_ledger_from,
};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkScratch, link, link_into};
use cranos_runtime::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapChain, BootstrapError, BootstrapStage, BootstrapStoreIo,
    DifferentialCase, DifferentialCorpus, StageProvenance, ToolchainBootstrapStore,
    ToolchainRecord, ToolchainSlot, commit_store_to_with_buf, verify_bootstrap_equivalence,
};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Race-free pure thread_local! CountingAllocator (safe under --test-threads=8)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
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
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    // Pre-touch thread-local cells before enabling tracking so TLS initialization never skews counts.
    TRACKING.with(|t| t.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let a = ALLOC_CALLS.with(Cell::get);
    let r = REALLOC_CALLS.with(Cell::get);
    let b = ALLOC_BYTES.with(Cell::get);
    (out, a, r, b)
}

// ---------------------------------------------------------------------------
// Synthetic builders for ELF64 objects, BootstrapChain, WorkspaceGraph, Banks
// ---------------------------------------------------------------------------

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_GROUP: u32 = 17;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;

const SHN_UNDEF: u16 = 0;
const SHN_COMMON: u16 = 0xfff2;

const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_PC64: u32 = 24;
const R_X86_64_GOTOFF64: u32 = 25;
const R_X86_64_GOTPC64: u32 = 29;

struct MiniSec {
    name: String,
    sh_type: u32,
    flags: u64,
    align: u64,
    size: usize,
    data: Vec<u8>,
    link: u32,
    info: u32,
    entsize: u64,
}

struct MiniSym {
    name: String,
    bind: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

struct MiniObj {
    sections: Vec<MiniSec>,
    symbols: Vec<MiniSym>,
}

impl MiniObj {
    fn new() -> Self {
        Self {
            sections: Vec::new(),
            symbols: Vec::new(),
        }
    }

    fn add_sec(&mut self, name: &str, ty: u32, flags: u64, align: u64, data: Vec<u8>) -> u16 {
        let idx = (self.sections.len() + 4) as u16;
        let size = data.len();
        self.sections.push(MiniSec {
            name: String::from(name),
            sh_type: ty,
            flags,
            align,
            size,
            data,
            link: 0,
            info: 0,
            entsize: 0,
        });
        idx
    }

    fn add_nobits(&mut self, name: &str, flags: u64, align: u64, size: usize) -> u16 {
        let idx = (self.sections.len() + 4) as u16;
        self.sections.push(MiniSec {
            name: String::from(name),
            sh_type: SHT_NOBITS,
            flags,
            align,
            size,
            data: Vec::new(),
            link: 0,
            info: 0,
            entsize: 0,
        });
        idx
    }

    fn add_comdat(&mut self, sig_sym: u32, secs: &[u16]) {
        let mut data = Vec::with_capacity(4 + secs.len() * 4);
        data.extend_from_slice(&1u32.to_le_bytes());
        for &s in secs {
            data.extend_from_slice(&u32::from(s).to_le_bytes());
        }
        let size = data.len();
        self.sections.push(MiniSec {
            name: String::from(".group"),
            sh_type: SHT_GROUP,
            flags: 0,
            align: 4,
            size,
            data,
            link: 3,
            info: sig_sym,
            entsize: 4,
        });
    }

    fn add_relas(&mut self, target_sec: u16, relas: &[(u64, u32, u32, i64)]) {
        if relas.is_empty() {
            return;
        }
        let mut data = Vec::with_capacity(relas.len() * 24);
        for &(off, sym_idx, r_type, addend) in relas {
            let info = (u64::from(sym_idx) << 32) | u64::from(r_type);
            data.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(&info.to_le_bytes());
            data.extend_from_slice(&addend.to_le_bytes());
        }
        let size = data.len();
        self.sections.push(MiniSec {
            name: format!(".rela.s{target_sec}"),
            sh_type: SHT_RELA,
            flags: 0,
            align: 8,
            size,
            data,
            link: 3,
            info: u32::from(target_sec),
            entsize: 24,
        });
    }

    fn add_sym(&mut self, name: &str, bind: u8, shndx: u16, value: u64, size: u64) -> u32 {
        let idx = (self.symbols.len() + 1) as u32;
        self.symbols.push(MiniSym {
            name: String::from(name),
            bind,
            shndx,
            value,
            size,
        });
        idx
    }

    fn finish(self) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let add_str = |tab: &mut Vec<u8>, s: &str| -> u32 {
            let off = tab.len() as u32;
            tab.extend_from_slice(s.as_bytes());
            tab.push(0);
            off
        };
        let n_shstr = add_str(&mut shstrtab, ".shstrtab");
        let n_str = add_str(&mut shstrtab, ".strtab");
        let n_sym = add_str(&mut shstrtab, ".symtab");
        let user_names: Vec<u32> = self
            .sections
            .iter()
            .map(|s| add_str(&mut shstrtab, &s.name))
            .collect();

        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24];
        for sym in &self.symbols {
            let noff = add_str(&mut strtab, &sym.name);
            let mut ent = [0u8; 24];
            ent[0..4].copy_from_slice(&noff.to_le_bytes());
            ent[4] = sym.bind << 4;
            ent[6..8].copy_from_slice(&sym.shndx.to_le_bytes());
            ent[8..16].copy_from_slice(&sym.value.to_le_bytes());
            ent[16..24].copy_from_slice(&sym.size.to_le_bytes());
            symtab.extend_from_slice(&ent);
        }

        let mut out = vec![0u8; 64];
        let mut push = |buf: &[u8]| -> (u64, u64) {
            while !out.len().is_multiple_of(8) {
                out.push(0);
            }
            let off = out.len() as u64;
            out.extend_from_slice(buf);
            (off, buf.len() as u64)
        };
        let (o_shstr, l_shstr) = push(&shstrtab);
        let (o_str, l_str) = push(&strtab);
        let (o_sym, l_sym) = push(&symtab);
        let user_offs: Vec<(u64, u64)> = self
            .sections
            .iter()
            .map(|s| {
                if s.sh_type == SHT_NOBITS {
                    (0, s.size as u64)
                } else {
                    push(&s.data)
                }
            })
            .collect();

        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
        let shoff = out.len() as u64;
        let shnum = 4 + self.sections.len();

        let mut push_sh = |name: u32,
                           ty: u32,
                           flags: u64,
                           off: u64,
                           sz: u64,
                           link: u32,
                           info: u32,
                           align: u64,
                           es: u64| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&ty.to_le_bytes());
            sh[8..16].copy_from_slice(&flags.to_le_bytes());
            sh[24..32].copy_from_slice(&off.to_le_bytes());
            sh[32..40].copy_from_slice(&sz.to_le_bytes());
            sh[40..44].copy_from_slice(&link.to_le_bytes());
            sh[44..48].copy_from_slice(&info.to_le_bytes());
            sh[48..56].copy_from_slice(&align.to_le_bytes());
            sh[56..64].copy_from_slice(&es.to_le_bytes());
            out.extend_from_slice(&sh);
        };
        push_sh(0, 0, 0, 0, 0, 0, 0, 0, 0);
        push_sh(n_shstr, SHT_STRTAB, 0, o_shstr, l_shstr, 0, 0, 1, 0);
        push_sh(n_str, SHT_STRTAB, 0, o_str, l_str, 0, 0, 1, 0);
        push_sh(n_sym, SHT_SYMTAB, 0, o_sym, l_sym, 2, 1, 8, 24);
        for ((sec, &nm), &(off, sz)) in self
            .sections
            .iter()
            .zip(user_names.iter())
            .zip(user_offs.iter())
        {
            push_sh(
                nm,
                sec.sh_type,
                sec.flags,
                off,
                sz,
                sec.link,
                sec.info,
                sec.align,
                sec.entsize,
            );
        }

        out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes());
        out[18..20].copy_from_slice(&62u16.to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&(shnum as u16).to_le_bytes());
        out[62..64].copy_from_slice(&1u16.to_le_bytes());
        out
    }
}

fn wrap_ar(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        let mut hdr = [b' '; 60];
        let mut tag = String::from(name);
        tag.push('/');
        hdr[..tag.len().min(16)].copy_from_slice(&tag.as_bytes()[..tag.len().min(16)]);
        let sz = format!("{}", data.len());
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58..60].copy_from_slice(b"`\n");
        ar.extend_from_slice(&hdr);
        ar.extend_from_slice(data);
        if data.len() & 1 != 0 {
            ar.push(b'\n');
        }
    }
    ar
}

fn build_elf_cluster(num_objs: usize, funcs_per_obj: usize) -> Vec<(String, Vec<u8>)> {
    let mut objs = Vec::with_capacity(num_objs);
    for o in 0..num_objs {
        let mut b = MiniObj::new();
        let ro = b.add_sec(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, vec![0xA5; 64]);
        let data = b.add_sec(
            ".data",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            8,
            vec![0x5A; 64],
        );
        let bss = b.add_nobits(".bss", SHF_ALLOC | SHF_WRITE, 16, 64);
        let lro = b.add_sym(&format!(".Lro_{o}"), STB_LOCAL, ro, 0, 64);
        let ldata = b.add_sym(&format!(".Ldata_{o}"), STB_LOCAL, data, 0, 64);
        let _lbss = b.add_sym(&format!(".Lbss_{o}"), STB_LOCAL, bss, 0, 64);
        let common = b.add_sym(
            &format!("common_buf_{}", o % 4),
            STB_GLOBAL,
            SHN_COMMON,
            16,
            64,
        );
        let comdat_sec = b.add_sec(
            ".text.comdat",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x90, 0x90, 0xC3, 0x90],
        );
        let comdat_sig = b.add_sym(&format!("comdat_{}", o % 2), STB_GLOBAL, comdat_sec, 0, 4);
        b.add_comdat(comdat_sig, &[comdat_sec]);

        let next_o = (o + 1) % num_objs;
        let ext_next = b.add_sym(&format!("fn_{next_o}_0"), STB_GLOBAL, SHN_UNDEF, 0, 0);

        let mut secs = Vec::with_capacity(funcs_per_obj);
        let mut syms = Vec::with_capacity(funcs_per_obj);
        for f in 0..funcs_per_obj {
            let mut code = vec![0x90u8; 64];
            code[0] = 0xE8;
            code[5..8].copy_from_slice(&[0x48, 0x8B, 0x05]);
            code[63] = 0xC3;
            let sec = b.add_sec(
                &format!(".text.f{o}_{f}"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                code,
            );
            let sym = b.add_sym(&format!("fn_{o}_{f}"), STB_GLOBAL, sec, 0, 64);
            secs.push(sec);
            syms.push(sym);
        }
        for f in 0..funcs_per_obj {
            let target = if f + 1 < funcs_per_obj {
                syms[f + 1]
            } else {
                ext_next
            };
            b.add_relas(
                secs[f],
                &[
                    (1, target, R_X86_64_PLT32, -4),
                    (8, lro, R_X86_64_GOTPCREL, -4),
                    (16, common, R_X86_64_PC32, -4),
                    (24, ldata, R_X86_64_64, 0),
                    (32, lro, R_X86_64_PC64, 0),
                    (40, ldata, R_X86_64_GOTOFF64, 0),
                    (48, comdat_sig, R_X86_64_GOTPC64, 0),
                ],
            );
        }
        if o == 0 {
            let entry = b.add_sec(
                ".text.boot",
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                vec![0xE8, 0, 0, 0, 0, 0xC3],
            );
            let _ = b.add_sym("_start", STB_GLOBAL, entry, 0, 6);
            b.add_relas(entry, &[(1, syms[0], R_X86_64_PLT32, -4)]);
        }
        objs.push((format!("obj_{o:02}.o"), b.finish()));
    }
    objs
}

fn make_bootstrap_chain(case_count: usize) -> BootstrapChain {
    let ref_rustc = [0xAA; 32];
    let stage_a_cc = [0x11; 32];
    let stage_bc_cc = [0x22; 32];
    let linker = [0x33; 32];
    let sysroot = [0x44; 32];
    let source = [0x55; 32];
    let art = [0x66; 32];
    let kern = Some([0x77; 32]);
    let target = String::from("x86_64-unknown-cranos");
    let flags = String::from("-Copt-level=3 -Cpanic=abort -Ccodegen-units=1");

    let stage_a = StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: stage_a_cc,
        parent_compiler_sha256: None,
        linker_sha256: linker,
        sysroot_manifest_sha256: sysroot,
        source_closure_sha256: source,
        target_triple: target.clone(),
        deterministic_flags: flags.clone(),
        built_artifact_sha256: [0x61; 32],
        built_kernel_sha256: Some([0x71; 32]),
    };
    let stage_b = StageProvenance {
        stage: BootstrapStage::StageB,
        compiler_sha256: stage_bc_cc,
        parent_compiler_sha256: Some(stage_a_cc),
        linker_sha256: linker,
        sysroot_manifest_sha256: sysroot,
        source_closure_sha256: source,
        target_triple: target.clone(),
        deterministic_flags: flags.clone(),
        built_artifact_sha256: art,
        built_kernel_sha256: kern,
    };
    let stage_c = StageProvenance {
        stage: BootstrapStage::StageC,
        compiler_sha256: stage_bc_cc,
        parent_compiler_sha256: Some(stage_bc_cc),
        linker_sha256: linker,
        sysroot_manifest_sha256: sysroot,
        source_closure_sha256: source,
        target_triple: target,
        deterministic_flags: flags,
        built_artifact_sha256: art,
        built_kernel_sha256: kern,
    };
    let mut cases = Vec::with_capacity(case_count);
    for i in 0..case_count {
        let mut out = [0u8; 32];
        out[0] = (i as u8).wrapping_add(1);
        out[31] = 0x5A ^ (i as u8);
        cases.push(DifferentialCase {
            name: format!("diff_case_{i:02}"),
            reference_rustc_sha256: ref_rustc,
            reference_output_sha256: out,
            candidate_output_sha256: out,
            reference_exit_code: 0,
            candidate_exit_code: 0,
        });
    }
    BootstrapChain {
        stage_a,
        stage_b,
        stage_c,
        differential: DifferentialCorpus {
            reference_rustc_sha256: ref_rustc,
            cases,
        },
    }
}

fn build_workspace(
    num_crates: usize,
) -> (
    WorkspaceGraph,
    BuildRequest,
    BTreeMap<PackageId, SandboxBuildDirectives>,
) {
    let mut ws = WorkspaceGraph::new();
    let shared = PackageId::new("shared-core", "0.1.0");
    ws.add_package(
        PackageSpec::new(shared.clone(), [0x11; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("no_std", &[])
            .with_feature("simd", &[]),
    )
    .unwrap();

    let macro_id = PackageId::new("codegen-macro", "0.1.0");
    ws.add_package(
        PackageSpec::new(macro_id.clone(), [0x22; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared.clone(), DepKind::Normal)),
    )
    .unwrap();

    let mut prev = shared.clone();
    let mut bs_outputs = BTreeMap::new();
    for i in 0..num_crates {
        let id = PackageId::new(&format!("crate-{i:02}"), "0.1.0");
        let mut sha = [0x30u8; 32];
        sha[0] = (i as u8).wrapping_add(1);
        let mut spec = PackageSpec::new(id.clone(), sha)
            .with_feature("default", &["fast"])
            .with_feature("fast", &[])
            .with_dep(
                DependencySpec::required(prev.clone(), DepKind::Normal)
                    .with_default_features(false)
                    .with_features(if i == 0 { &["no_std"] } else { &["fast"] }),
            );
        if i % 4 == 1 {
            spec = spec.with_build_script([0x44; 32]);
            let d = SandboxBuildDirectives::parse_stdout(
                "cargo:rustc-cfg=has_fast_path\ncargo:rustc-env=CRANOS_UNIT=1\ncargo:rerun-if-changed=src/lib.rs\n",
                &SandboxPolicyLimits::default(),
            )
            .unwrap();
            bs_outputs.insert(id.clone(), d);
        }
        if i % 3 == 2 {
            spec = spec.with_dep(DependencySpec::required(
                macro_id.clone(),
                DepKind::ProcMacro,
            ));
        }
        ws.add_package(spec).unwrap();
        prev = id;
    }
    let req = BuildRequest {
        root: prev,
        root_plane: BuildPlane::TargetBin,
        default_features: true,
        features: Vec::new(),
    };
    (ws, req, bs_outputs)
}

#[derive(Default)]
struct FaultyBankIo {
    banks: RefCell<[Option<Vec<u8>>; 2]>,
    fail_write_after_commit: Cell<bool>,
}

impl FaultyBankIo {
    fn slot(path: &str) -> usize {
        if path == DEV_STORE_BANKS[0] || path == BOOTSTRAP_STORE_BANKS[0] {
            0
        } else {
            1
        }
    }
}

impl DevStoreIo for FaultyBankIo {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow()[Self::slot(name)].clone())
    }

    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String> {
        self.banks.borrow_mut()[Self::slot(name)] = Some(data.to_vec());
        if self.fail_write_after_commit.get() {
            return Err(String::from("simulated post-write I/O error"));
        }
        Ok(())
    }
}

impl BootstrapStoreIo for FaultyBankIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow()[Self::slot(path)].clone())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        self.banks.borrow_mut()[Self::slot(path)] = Some(data.to_vec());
        if self.fail_write_after_commit.get() {
            return Err(String::from("simulated post-write I/O error"));
        }
        Ok(())
    }
}

fn ref_escape_json_char_by_char(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity across all 5 Track-F modules
// ---------------------------------------------------------------------------

#[test]
fn bit_exact_parity_all_five_trackf_modules() {
    // 1. elf_link: link() vs warmed link_into() across object+archive and object-only inputs
    let objs = build_elf_cluster(8, 12);
    let mut ar_obj = MiniObj::new();
    let ar_sec = ar_obj.add_sec(
        ".text.ar_helper",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
    );
    let _ = ar_obj.add_sym("ar_unused_helper", STB_GLOBAL, ar_sec, 0, 6);
    let ar_member = ar_obj.finish();
    let archive = wrap_ar(&[("helper.o", &ar_member)]);

    let inputs_objs: Vec<LinkInput<'_>> = objs
        .iter()
        .map(|(n, b)| LinkInput { name: n, bytes: b })
        .collect();
    let mut inputs_with_ar = inputs_objs.clone();
    inputs_with_ar.push(LinkInput {
        name: "libhelper.a",
        bytes: &archive,
    });

    let cfg = LinkConfig::default();
    let expected_obj = link(&inputs_objs, &cfg).expect("object link");
    let expected_ar = link(&inputs_with_ar, &cfg).expect("archive link");
    let mut link_scratch = LinkScratch::new();
    let mut elf_buf = Vec::new();
    for _ in 0..3 {
        let stats_ar = link_into(
            &inputs_with_ar,
            &cfg,
            usize::MAX,
            &mut link_scratch,
            &mut elf_buf,
        )
        .expect("link_into archive");
        assert_eq!(elf_buf, expected_ar.elf);
        assert_eq!(stats_ar, expected_ar.stats);

        let stats_obj = link_into(
            &inputs_objs,
            &cfg,
            usize::MAX,
            &mut link_scratch,
            &mut elf_buf,
        )
        .expect("link_into objects");
        assert_eq!(elf_buf, expected_obj.elf);
        assert_eq!(stats_obj, expected_obj.stats);
    }

    // 2. toolchain_bootstrap: verify_bootstrap_equivalence, encoded_byte_len, decode_into, reconcile
    let chain = make_bootstrap_chain(24);
    let verdict = verify_bootstrap_equivalence(&chain).expect("valid A->B->C chain");
    assert_eq!(
        verdict.candidate_provenance_hash,
        chain.chain_provenance_hash()
    );
    assert_eq!(
        verdict.differential_corpus_sha256,
        chain.differential.corpus_sha256()
    );
    assert_eq!(verdict.differential_case_count, 24);

    let rec = ToolchainRecord::from_recovery_seed(&chain.stage_a).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(rec, 1_000).unwrap();
    let (v, _) = store.verify_and_stage_candidate(&chain, 2_000).unwrap();
    assert_eq!(v, verdict);
    let (_, _) = store
        .promote_candidate(v.candidate_provenance_hash, 3_000)
        .unwrap();
    let (_, _) = store.verify_and_stage_candidate(&chain, 4_000).unwrap();
    let encoded = store.encode().unwrap();
    assert_eq!(encoded.len(), store.encoded_byte_len());
    let (lg, tg, rc) = ToolchainBootstrapStore::verify_encoded_bytes(&encoded).unwrap();
    assert_eq!((lg, tg, rc), (0, 1, 4));

    let decoded = ToolchainBootstrapStore::decode(&encoded).unwrap();
    let mut reused_store = ToolchainBootstrapStore::new();
    reused_store.decode_into(&encoded).unwrap();
    assert_eq!(reused_store, decoded);
    // Re-decode over already-populated store (slot + receipt buffer reuse).
    reused_store.decode_into(&encoded).unwrap();
    assert_eq!(reused_store, decoded);

    // Reconcile path after simulated post-write I/O error uses matches_with_generation cleanly.
    let bs_io = FaultyBankIo::default();
    let mut bs_buf = Vec::new();
    let (b0, g0) = commit_store_to_with_buf(&bs_io, &store, 0, None, &mut bs_buf).unwrap();
    assert_eq!((b0, g0), (0, 1));
    store.set_ledger_generation(g0);
    bs_io.fail_write_after_commit.set(true);
    let (b1, g1) = commit_store_to_with_buf(&bs_io, &store, g0, Some(b0), &mut bs_buf).unwrap();
    assert_eq!((b1, g1), (1, 2));
    assert_eq!(store.active_slot(), ToolchainSlot::Stable);

    // 3. build_graph: resolve_with_scratch + plan_execution_waves vs PlanScratch::plan_from_resolve
    let (ws, req, bs_outputs) = build_workspace(16);
    let env = BuildEnvironment::default();
    let mut r_scratch = ResolveScratch::new();
    let mut p_scratch = PlanScratch::new();
    let resolved = ws.resolve_with_scratch(&req, &mut r_scratch).unwrap();
    let plan = plan_execution_waves(&resolved, &env, None, &bs_outputs).unwrap();
    let summary = ws
        .resolve_and_plan_into(
            &req,
            &mut r_scratch,
            &mut p_scratch,
            &env,
            None,
            &bs_outputs,
        )
        .unwrap();
    assert_eq!(summary.waves, plan.waves.len());
    assert_eq!(summary.units_planned, plan.build_order.len());
    assert_eq!(summary.plan_sha256, plan.plan_sha256);
    for (a, b) in plan.build_order.iter().zip(p_scratch.planned_units()) {
        assert_eq!(a.fingerprint, b.fingerprint);
        assert_eq!(a.wave, b.wave);
        assert_eq!(
            a.fingerprint.to_hex().as_bytes(),
            &a.fingerprint.to_hex_array()
        );
    }

    let selftest = run_selftest();
    assert!(selftest.ok);
    let tricky_detail = "ok \"quoted\" \\slash\nline\t\r\x07\x7F\u{0085}café";
    let custom_rep = BuildGraphSelftestReport {
        detail: String::from(tricky_detail),
        ..selftest
    };
    let expected_bg_json = format!(
        "{{\"ok\":{},\"total_checks\":{},\"passed_checks\":{},\"waves\":{},\"units_planned\":{},\"incremental_cache_hits\":{},\"incremental_rebuilds\":{},\"rejected_invalid_cases\":{},\"detail\":\"{}\"}}\n",
        custom_rep.ok,
        custom_rep.total_checks,
        custom_rep.passed_checks,
        custom_rep.waves,
        custom_rep.units_planned,
        custom_rep.incremental_cache_hits,
        custom_rep.incremental_rebuilds,
        custom_rep.rejected_invalid_cases,
        ref_escape_json_char_by_char(tricky_detail),
    );
    assert_eq!(custom_rep.to_json(), expected_bg_json);

    // 4. dev_loop: binary-search snapshot get, verify_encoded_bytes, reconcile_after_write
    let mut snaps = SourceSnapshotStore::new();
    for i in 0..(MAX_SOURCE_SNAPSHOTS + 4) {
        let body = format!("// snap {i}\n");
        let (id, _) = snaps
            .create_snapshot_borrowed_id(None, &[("src/lib.rs", Some(body.as_bytes()))])
            .unwrap();
        assert_eq!(snaps.get(id).unwrap().id, id);
    }
    assert!(snaps.get(1).is_none());
    assert!(snaps.get(4).is_none());
    assert!(snaps.get(5).is_some());

    let mut ledger = DevLedger::new();
    ledger
        .set_policy(
            DevCaller::User,
            AutonomyPolicyPatch {
                allow_llm_driver_install: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    for i in 0..20u64 {
        let _ = ledger.record_receipt_id(NewReceipt {
            timestamp_ns: 1000 + i * 100,
            op: DevOp::TestRun,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "driver-test",
            input_sha256: Some([0x11; 32]),
            artifact_sha256: Some([0x22; 32]),
            parent_receipt_id: (i > 0).then_some(i),
            detail: "passed offline",
        });
    }
    let dev_io = FaultyBankIo::default();
    let mut dev_buf = Vec::new();
    let (db0, dg0) = commit_ledger_into(&dev_io, &ledger, 0, None, &mut dev_buf).unwrap();
    assert_eq!((db0, dg0), (0, 1));
    assert_eq!(DevLedger::verify_encoded_bytes(&dev_buf).unwrap(), (1, 20));
    ledger.set_generation(dg0);
    dev_io.fail_write_after_commit.set(true);
    let (db1, dg1) = commit_ledger_into(&dev_io, &ledger, dg0, Some(db0), &mut dev_buf).unwrap();
    assert_eq!((db1, dg1), (1, 2));
    let restored = restore_ledger_from(&dev_io);
    assert_eq!(restored.active_bank, Some(1));
    assert_eq!(restored.ledger.generation(), 2);

    // 5. dev_acceptance: full 10-task suite + bit-exact JSON parity
    let report = run_acceptance_suite();
    assert!(report.all_passed(), "acceptance failed: {report:?}");
    assert_eq!(report.passed, ACCEPTANCE_TASK_COUNT);
    assert_eq!(report.leaked_grants, 0);
    assert_eq!(report.linux_guest_launches, 0);
    assert_eq!(report.network_calls, 0);
    assert!(report.chain_verified);
    let mut tag_buf = String::new();
    acceptance_suite_tag_into(&mut tag_buf);
    assert_eq!(tag_buf, acceptance_suite_tag());

    let mut status_none = String::new();
    write_status_json_into(None, 7, &mut status_none);
    assert_eq!(
        status_none,
        format!(
            "{{\"ok\":true,\"acceptance_task_count\":{ACCEPTANCE_TASK_COUNT},\"offline_only\":true,\"runs\":7,\"last\":null}}\n"
        )
    );
    let mut rep_with_runs = String::new();
    write_status_json_into(Some(&report), 3, &mut rep_with_runs);
    let mut expected_rep = report.to_json();
    expected_rep.truncate(expected_rep.len() - 2); // strip `}\n`
    let _ = writeln!(expected_rep, ",\"runs\":3}}");
    assert_eq!(rep_with_runs, expected_rep);
}

// ---------------------------------------------------------------------------
// 2. 600+ fail-closed adversarial boundary probes (zero panics)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_fail_closed_probes_600_plus() {
    let mut probes = 0usize;

    // A. elf_link fail-closed probes (~160)
    let cfg = LinkConfig::default();
    assert!(link(&[], &cfg).is_err());
    probes += 1;
    let valid_objs = build_elf_cluster(2, 2);
    let valid_elf = &valid_objs[0].1;
    for len in 0..80 {
        let mut trunc = valid_elf[..len.min(valid_elf.len())].to_vec();
        if len >= 20 {
            trunc[len - 1] ^= 0xFF;
        }
        let _ = link(
            &[LinkInput {
                name: "bad.o",
                bytes: &trunc,
            }],
            &cfg,
        );
        probes += 1;
    }
    for byte_pos in 0..64 {
        let mut mutated = valid_elf.clone();
        mutated[byte_pos] ^= 0xA5;
        let _ = link(
            &[LinkInput {
                name: "mut.o",
                bytes: &mutated,
            }],
            &cfg,
        );
        probes += 1;
    }
    // Thin archive + malformed archives
    for bad_ar in [
        b"!<thin>\n".as_slice(),
        b"!<arch>\nshort",
        b"!<arch>\nfoo             0           0     0     644     99999999  `\n",
        b"!<arch>\nfoo             0           0     0     644     4         XXabcd",
    ] {
        assert!(
            link(
                &[LinkInput {
                    name: "bad.a",
                    bytes: bad_ar,
                }],
                &cfg,
            )
            .is_err()
        );
        probes += 1;
    }
    // Budget cap fail-closed
    let mut sc = LinkScratch::new();
    let mut buf = Vec::new();
    for budget in [0usize, 1, 63, 4095, 4096] {
        let inputs: Vec<LinkInput<'_>> = valid_objs
            .iter()
            .map(|(n, b)| LinkInput { name: n, bytes: b })
            .collect();
        assert!(link_into(&inputs, &cfg, budget, &mut sc, &mut buf).is_err());
        probes += 1;
    }

    // B. toolchain_bootstrap fail-closed probes (~160)
    let chain = make_bootstrap_chain(8);
    let rec = ToolchainRecord::from_recovery_seed(&chain.stage_a).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(rec, 100).unwrap();
    let _ = store.verify_and_stage_candidate(&chain, 200).unwrap();
    let good_bs = store.encode().unwrap();

    // Mutate chain fields
    {
        let mut bad = chain.clone();
        bad.stage_c.compiler_sha256[0] ^= 1;
        assert!(matches!(
            verify_bootstrap_equivalence(&bad),
            Err(BootstrapError::CompilerEquivalenceMismatch { .. })
        ));
        probes += 1;

        let mut bad2 = chain.clone();
        bad2.differential.cases[1].name = bad2.differential.cases[0].name.clone();
        assert!(matches!(
            verify_bootstrap_equivalence(&bad2),
            Err(BootstrapError::DuplicateDifferentialCase { .. })
        ));
        probes += 1;

        let mut bad3 = chain.clone();
        bad3.stage_b.parent_compiler_sha256 = Some([0xFF; 32]);
        assert!(matches!(
            verify_bootstrap_equivalence(&bad3),
            Err(BootstrapError::BrokenParentLinkage { .. })
        ));
        probes += 1;

        let mut bad4 = chain.clone();
        bad4.differential.cases.clear();
        assert!(matches!(
            verify_bootstrap_equivalence(&bad4),
            Err(BootstrapError::InvalidDifferentialCorpus { .. })
        ));
        probes += 1;
    }
    let mut decode_scratch = ToolchainBootstrapStore::new();
    for pos in 0..good_bs.len().min(160) {
        let mut corrupted = good_bs.clone();
        corrupted[pos] ^= 0x40;
        assert!(ToolchainBootstrapStore::verify_encoded_bytes(&corrupted).is_err());
        assert!(decode_scratch.decode_into(&corrupted).is_err());
        probes += 1;
    }

    // C. build_graph fail-closed probes (~140)
    let limits = SandboxPolicyLimits::default();
    let bad_directives = [
        "cargo:rustc-link-search=../escape",
        "cargo:rustc-link-search=/etc/passwd",
        "cargo:rustc-link-search=a//b",
        "cargo:rustc-link-search=a\\b",
        "cargo:rustc-link-search=C:foo",
        "cargo:rerun-if-changed=./x",
        "cargo:rerun-if-changed=../x",
        "cargo:rustc-env=LD_PRELOAD=/tmp/x.so",
        "cargo:rustc-env=RUSTC_WRAPPER=evil",
        "cargo:rustc-env=HTTPS_PROXY=http://x",
        "cargo:rustc-env=NO_EQUALS",
        "cargo:rustc-env=BAD-KEY=1",
        "cargo:rustc-cfg=bad;cmd",
        "cargo:rustc-cfg=bad--flag",
        "cargo:rustc-cfg=",
        "cargo:unknown-directive=1",
        "cargo:warning=has\0nul",
    ];
    for d in bad_directives {
        assert!(SandboxBuildDirectives::parse_stdout(d, &limits).is_err());
        probes += 1;
    }
    let mut dir_buf = SandboxBuildDirectives::default();
    for n in 1..=70 {
        let mut stream = String::new();
        for i in 0..n {
            let _ = writeln!(stream, "cargo:rustc-cfg=cfg_{i}");
        }
        let res = dir_buf.parse_stdout_into(&stream, &limits);
        if n > 64 {
            assert!(res.is_err());
        } else {
            assert!(res.is_ok());
        }
        probes += 1;
    }
    // Cycles of length 2..=12 + unknown features + missing packages
    for k in 2..=12usize {
        let mut cyc = WorkspaceGraph::new();
        for i in 0..k {
            let cur = PackageId::new(&format!("p{i}"), "0.1.0");
            let nxt = PackageId::new(&format!("p{}", (i + 1) % k), "0.1.0");
            cyc.add_package(
                PackageSpec::new(cur, [i as u8 + 1; 32])
                    .with_dep(DependencySpec::required(nxt, DepKind::Normal)),
            )
            .unwrap();
        }
        let res = cyc.resolve(&BuildRequest {
            root: PackageId::new("p0", "0.1.0"),
            root_plane: BuildPlane::TargetBin,
            default_features: true,
            features: Vec::new(),
        });
        assert!(matches!(res, Err(BuildGraphError::DependencyCycle(_))));
        probes += 1;
    }
    // Corrupt cache payload detection
    let mut cache = IncrementalArtifactCache::new(4, 1024);
    for i in 0..40u8 {
        let fp = ArtifactFingerprint([i.wrapping_add(1); 32]);
        let payload = vec![i; 32];
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache.insert(fp, sha, payload).unwrap();
        assert!(cache.corrupt_payload_for_test(fp));
        assert!(matches!(
            cache.get_verified(fp),
            Err(BuildGraphError::CorruptCacheEntry(_))
        ));
        probes += 1;
    }

    // D. dev_loop fail-closed probes (~210)
    let mut ledger = DevLedger::new();
    for i in 0..4u64 {
        let _ = ledger.record_receipt_id(NewReceipt {
            timestamp_ns: 100 + i,
            op: DevOp::BuildSubmit,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "probe",
            input_sha256: Some([0x33; 32]),
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: "ok",
        });
    }
    let good_dev = ledger.encode().unwrap();
    let mut dev_scratch = DevLedger::new();
    for pos in 0..good_dev.len().min(180) {
        let mut mutated = good_dev.clone();
        mutated[pos] ^= 0x80;
        assert!(DevLedger::verify_encoded_bytes(&mutated).is_err());
        assert!(dev_scratch.decode_into(&mutated).is_err());
        probes += 1;
    }
    let mut snaps = SourceSnapshotStore::new();
    for bad_path in [
        "",
        "/abs.rs",
        "../up.rs",
        "a/../b.rs",
        "a//b.rs",
        "a\\b.rs",
        "bad\0name",
        ".",
        "..",
        "dir/",
    ] {
        assert!(
            snaps
                .create_snapshot_borrowed_id(None, &[(bad_path, Some(b"x"))])
                .is_err()
        );
        probes += 1;
    }
    // Ancestor file/dir collision
    assert!(
        snaps
            .create_snapshot_borrowed_id(
                None,
                &[
                    ("code", Some(b"file")),
                    ("code-extra.rs", Some(b"ok")),
                    ("code/lib.rs", Some(b"conflict")),
                ]
            )
            .is_err()
    );
    probes += 1;
    // Truncated blobs for verify_encoded_bytes
    for len in 0..20 {
        assert!(DevLedger::verify_encoded_bytes(&good_dev[..len]).is_err());
        probes += 1;
    }

    // E. dev_acceptance JSON escape adversarial probes (~60)
    let base_rep = AcceptanceSuiteReport {
        passed: 0,
        total: ACCEPTANCE_TASK_COUNT,
        receipt_count: 0,
        chain_verified: false,
        ledger_generation: 0,
        registry_generation: 0,
        linux_guest_launches: 0,
        network_calls: 0,
        leaked_grants: 0,
        restored_drivers: 0,
        policy_denials_logged: 0,
        tasks: Vec::new(),
    };
    let mut jbuf = String::with_capacity(512);
    for r in 0..60u64 {
        write_status_json_into(
            if r % 2 == 0 { Some(&base_rep) } else { None },
            r,
            &mut jbuf,
        );
        assert!(jbuf.ends_with('\n'));
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

// ---------------------------------------------------------------------------
// 3. Steady-state (0, 0, 0) allocation canary across all 5 modules
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_alloc_canary_all_five_modules() {
    // Self-check that CountingAlloc catches real allocations.
    // The compiler may remove a box whose address nobody sees.
    let (_, probe_a, _, probe_b) =
        measure_allocs(|| drop(std::hint::black_box(Box::new(0xDEAD_BEEF_u64))));
    assert!(
        probe_a >= 1 && probe_b >= 8,
        "CountingAlloc must capture heap allocs"
    );

    // 1. Warm elf_link
    let objs = build_elf_cluster(4, 6);
    let inputs: Vec<LinkInput<'_>> = objs
        .iter()
        .map(|(n, b)| LinkInput { name: n, bytes: b })
        .collect();
    let lcfg = LinkConfig::default();
    let mut link_scratch = LinkScratch::new();
    let mut elf_buf = Vec::with_capacity(64 * 1024);
    let _ = link_into(&inputs, &lcfg, usize::MAX, &mut link_scratch, &mut elf_buf).unwrap();

    // 2. Warm toolchain_bootstrap
    let chain = make_bootstrap_chain(16);
    let rec = ToolchainRecord::from_recovery_seed(&chain.stage_a).unwrap();
    let mut bs_store = ToolchainBootstrapStore::with_recovery(rec, 1_000).unwrap();
    let (v, _) = bs_store.verify_and_stage_candidate(&chain, 2_000).unwrap();
    let (_, _) = bs_store
        .promote_candidate(v.candidate_provenance_hash, 3_000)
        .unwrap();
    let mut bs_enc = Vec::with_capacity(bs_store.encoded_byte_len());
    bs_store.encode_into(&mut bs_enc).unwrap();
    let mut bs_dec = ToolchainBootstrapStore::new();
    bs_dec.decode_into(&bs_enc).unwrap();

    // 3. Warm build_graph
    let (ws, req, bs_outputs) = build_workspace(12);
    let env = BuildEnvironment::default();
    let mut r_scratch = ResolveScratch::new();
    let mut p_scratch = PlanScratch::new();
    let _ = ws
        .resolve_and_plan_into(
            &req,
            &mut r_scratch,
            &mut p_scratch,
            &env,
            None,
            &bs_outputs,
        )
        .unwrap();
    let selftest_rep = run_selftest();
    let mut bg_json = String::with_capacity(512);
    selftest_rep.write_json_into(&mut bg_json);

    // 4. Warm dev_loop
    let mut snaps = SourceSnapshotStore::new();
    let (snap_id, _) = snaps
        .create_snapshot_borrowed_id(
            None,
            &[(
                "src/driver.rs",
                Some(b"// ZERO_ALLOC_TARGET\npub fn tick() -> u32 { 42 }\n"),
            )],
        )
        .unwrap();
    let mut search_buf = SourceSearchBuffer::with_capacity(8);
    snaps.search_buffered("ZERO_ALLOC_TARGET", Some(snap_id), 8, &mut search_buf);

    let mut ledger = DevLedger::new();
    for i in 0..16u64 {
        let _ = ledger.record_receipt_id(NewReceipt {
            timestamp_ns: 1000 + i,
            op: DevOp::TestRun,
            caller: DevCaller::Llm,
            ok: true,
            policy_denied: false,
            subject: "zero-alloc",
            input_sha256: Some([0x11; 32]),
            artifact_sha256: Some([0x22; 32]),
            parent_receipt_id: None,
            detail: "steady state",
        });
    }
    let mut dev_enc = Vec::with_capacity(ledger.encoded_byte_len());
    ledger.encode_into(&mut dev_enc).unwrap();
    let mut dev_dec = DevLedger::new();
    dev_dec.decode_into(&dev_enc).unwrap();

    // 5. Warm dev_acceptance JSON streaming
    let acc_rep = run_acceptance_suite();
    let mut acc_json = String::with_capacity(4096);
    acc_rep.write_json_into(&mut acc_json);
    let mut tag_buf = String::with_capacity(64);
    acceptance_suite_tag_into(&mut tag_buf);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for iter in 0..120u64 {
            acc = acc.rotate_left(1);
            // 1. elf_link steady-state link_into
            if iter < 20 {
                let st =
                    link_into(&inputs, &lcfg, usize::MAX, &mut link_scratch, &mut elf_buf).unwrap();
                acc ^= u64::from(st.output_sha256[0]);
            }
            // 2. toolchain_bootstrap encode_into + verify_encoded_bytes + decode_into + corpus verify
            bs_store.encode_into(&mut bs_enc).unwrap();
            let (lg, _, rc) = ToolchainBootstrapStore::verify_encoded_bytes(&bs_enc).unwrap();
            bs_dec.decode_into(&bs_enc).unwrap();
            let diff_h = chain.differential.verify().unwrap();
            acc ^= lg ^ (rc as u64) ^ u64::from(diff_h[0]);

            // 3. build_graph resolve_and_plan_into + write_json_into
            let sum = ws
                .resolve_and_plan_into(
                    &req,
                    &mut r_scratch,
                    &mut p_scratch,
                    &env,
                    None,
                    &bs_outputs,
                )
                .unwrap();
            bg_json.clear();
            selftest_rep.write_json_into(&mut bg_json);
            acc ^= u64::from(sum.plan_sha256[0]) ^ (bg_json.len() as u64);

            // 4. dev_loop encode_into + verify_encoded_bytes + decode_into + get + search_buffered
            ledger.encode_into(&mut dev_enc).unwrap();
            let (dg, drc) = DevLedger::verify_encoded_bytes(&dev_enc).unwrap();
            dev_dec.decode_into(&dev_enc).unwrap();
            let got = snaps.get(snap_id).unwrap().id;
            snaps.search_buffered("ZERO_ALLOC_TARGET", Some(snap_id), 8, &mut search_buf);
            acc ^= dg ^ (drc as u64) ^ got ^ (search_buf.len() as u64);

            // 5. dev_acceptance write_json_into + write_status_json_into + tag
            acc_rep.write_json_into(&mut acc_json);
            write_status_json_into(Some(&acc_rep), iter, &mut acc_json);
            acceptance_suite_tag_into(&mut tag_buf);
            acc ^= (acc_json.len() as u64) ^ u64::from(tag_buf.as_bytes()[0]);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state Track-F hot paths must perform zero heap allocations"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired --release ABAB microbenchmarks with rotating checksums
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut baseline: A, mut optimized: B) -> (f64, f64, f64)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    let mut base_times = [0.0f64; 3];
    let mut opt_times = [0.0f64; 3];
    let mut ck_base = 0u64;
    let mut ck_opt = 0u64;

    for pair in 0..3 {
        let mut run_a = || {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(1) ^ baseline(i);
            }
            (t0.elapsed().as_nanos() as f64 / iters as f64, acc)
        };
        let mut run_b = || {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(1) ^ optimized(i);
            }
            (t0.elapsed().as_nanos() as f64 / iters as f64, acc)
        };
        let (ta, ca, tb, cb) = if pair % 2 == 0 {
            let (ta, ca) = run_a();
            let (tb, cb) = run_b();
            (ta, ca, tb, cb)
        } else {
            let (tb, cb) = run_b();
            let (ta, ca) = run_a();
            (ta, ca, tb, cb)
        };
        assert_eq!(ca, cb, "ABAB checksum mismatch on {name} pair {pair}");
        ck_base = ca;
        ck_opt = cb;
        base_times[pair] = ta;
        opt_times[pair] = tb;
    }

    base_times.sort_by(|x, y| x.total_cmp(y));
    opt_times.sort_by(|x, y| x.total_cmp(y));
    let base_med = base_times[1];
    let opt_med = opt_times[1];
    let speedup = base_med / opt_med.max(0.001);
    assert_eq!(ck_base, ck_opt);
    println!(
        "[ABAB] {name:<40} base={base_med:10.1} ns/op | opt={opt_med:10.1} ns/op | speedup={speedup:6.2}x | ck={ck_opt:#018x}"
    );
    (base_med, opt_med, speedup)
}

#[test]
fn abab_release_trackf_benchmarks() {
    // 1. dev_loop: preflight verify_encoded_bytes vs allocating DevLedger::decode (64 receipts)
    {
        let mut ledger = DevLedger::new();
        for i in 0..64u64 {
            let _ = ledger.record_receipt_id(NewReceipt {
                timestamp_ns: 1_000_000 + i * 1_000,
                op: DevOp::TestRun,
                caller: DevCaller::Llm,
                ok: true,
                policy_denied: false,
                subject: "driver-usb-uvc",
                input_sha256: Some([0x11; 32]),
                artifact_sha256: Some([0x22; 32]),
                parent_receipt_id: (i > 0).then_some(i),
                detail: "verified UVC descriptor probe/commit + FrameLeasePool",
            });
        }
        let blob = ledger.encode().unwrap();
        let (_, base_a, _, _) = measure_allocs(|| DevLedger::decode(&blob).unwrap().generation());
        let (_, opt_a, _, _) = measure_allocs(|| DevLedger::verify_encoded_bytes(&blob).unwrap().0);
        println!(
            "[ALLOC] dev_loop_preflight_64_receipts   base_allocs={base_a} -> opt_allocs={opt_a}"
        );
        assert!(base_a >= 128 && opt_a == 0);
        run_abab(
            "dev_loop_preflight_64_receipts",
            120,
            |_| {
                let l = DevLedger::decode(std::hint::black_box(&blob)).unwrap();
                l.generation() ^ (l.receipts().len() as u64)
            },
            |_| {
                let (g, c) = DevLedger::verify_encoded_bytes(std::hint::black_box(&blob)).unwrap();
                g ^ (c as u64)
            },
        );
    }

    // 2. toolchain_bootstrap: single-pass verify_bootstrap_equivalence vs double-hashing reference
    {
        let chain = make_bootstrap_chain(32);
        run_abab(
            "bootstrap_verify_equiv_32_cases",
            100,
            |_| {
                let c = std::hint::black_box(&chain);
                // Baseline computed verify() (2 passes) + provenance_hash()x3 + chain_provenance_hash() (recomputing all 4!).
                let _d = c.differential.verify().unwrap();
                let _a = c.stage_a.provenance_hash();
                let _b = c.stage_b.provenance_hash();
                let _sc = c.stage_c.provenance_hash();
                let h = c.chain_provenance_hash();
                u64::from_le_bytes(h[..8].try_into().unwrap())
            },
            |_| {
                let v = verify_bootstrap_equivalence(std::hint::black_box(&chain)).unwrap();
                u64::from_le_bytes(v.candidate_provenance_hash[..8].try_into().unwrap())
            },
        );
    }

    // 3. toolchain_bootstrap: warmed decode_into vs allocating decode (32 receipts)
    {
        let chain = make_bootstrap_chain(8);
        let rec = ToolchainRecord::from_recovery_seed(&chain.stage_a).unwrap();
        let mut store = ToolchainBootstrapStore::with_recovery(rec, 1_000).unwrap();
        for i in 0..16u64 {
            let (v, _) = store
                .verify_and_stage_candidate(&chain, 2_000 + i * 2)
                .unwrap();
            let _ = store
                .promote_candidate(v.candidate_provenance_hash, 2_001 + i * 2)
                .unwrap();
        }
        let blob = store.encode().unwrap();
        let mut target = ToolchainBootstrapStore::new();
        target.decode_into(&blob).unwrap();
        let (_, base_a, _, _) = measure_allocs(|| ToolchainBootstrapStore::decode(&blob).unwrap());
        let (_, opt_a, _, _) = measure_allocs(|| target.decode_into(&blob).unwrap());
        println!(
            "[ALLOC] bootstrap_decode_into_33_rec     base_allocs={base_a} -> opt_allocs={opt_a}"
        );
        assert!(base_a >= 30 && opt_a == 0);
        run_abab(
            "bootstrap_decode_into_33_receipts",
            120,
            |_| {
                let s = ToolchainBootstrapStore::decode(std::hint::black_box(&blob)).unwrap();
                s.toolchain_generation() ^ (s.receipts().len() as u64)
            },
            |_| {
                target.decode_into(std::hint::black_box(&blob)).unwrap();
                target.toolchain_generation() ^ (target.receipts().len() as u64)
            },
        );
    }

    // 4. build_graph: resolve_and_plan_into (warmed PlanScratch without edge copy) vs resolve + plan_execution_waves
    {
        let (ws, req, bs_outputs) = build_workspace(24);
        let env = BuildEnvironment::default();
        let mut r_scratch = ResolveScratch::new();
        let mut p_scratch = PlanScratch::new();
        let _ = ws
            .resolve_and_plan_into(
                &req,
                &mut r_scratch,
                &mut p_scratch,
                &env,
                None,
                &bs_outputs,
            )
            .unwrap();
        run_abab(
            "build_graph_resolve_plan_24_crates",
            100,
            |_| {
                let g = ws.resolve(std::hint::black_box(&req)).unwrap();
                let p = plan_execution_waves(&g, &env, None, &bs_outputs).unwrap();
                u64::from_le_bytes(p.plan_sha256[..8].try_into().unwrap())
            },
            |_| {
                let s = ws
                    .resolve_and_plan_into(
                        std::hint::black_box(&req),
                        &mut r_scratch,
                        &mut p_scratch,
                        &env,
                        None,
                        &bs_outputs,
                    )
                    .unwrap();
                u64::from_le_bytes(s.plan_sha256[..8].try_into().unwrap())
            },
        );
    }

    // 5. elf_link: warmed link_into vs cold link across 16 objects x 16 functions (1,792 relocs)
    {
        let objs = build_elf_cluster(16, 16);
        let inputs: Vec<LinkInput<'_>> = objs
            .iter()
            .map(|(n, b)| LinkInput { name: n, bytes: b })
            .collect();
        let cfg = LinkConfig::default();
        let mut scratch = LinkScratch::new();
        let mut elf_buf = Vec::with_capacity(128 * 1024);
        let _ = link_into(&inputs, &cfg, usize::MAX, &mut scratch, &mut elf_buf).unwrap();
        let (_, base_a, _, _) = measure_allocs(|| link(&inputs, &cfg).unwrap());
        let (_, opt_a, _, _) = measure_allocs(|| {
            link_into(&inputs, &cfg, usize::MAX, &mut scratch, &mut elf_buf).unwrap()
        });
        println!(
            "[ALLOC] elf_link_16obj_1792_relocs       base_allocs={base_a} -> opt_allocs={opt_a}"
        );
        assert!(base_a >= 10 && opt_a == 0);
        run_abab(
            "elf_link_16obj_1792_relocs",
            40,
            |_| {
                let out = link(std::hint::black_box(&inputs), &cfg).unwrap();
                u64::from_le_bytes(out.stats.output_sha256[..8].try_into().unwrap())
            },
            |_| {
                let st = link_into(
                    std::hint::black_box(&inputs),
                    &cfg,
                    usize::MAX,
                    &mut scratch,
                    &mut elf_buf,
                )
                .unwrap();
                u64::from_le_bytes(st.output_sha256[..8].try_into().unwrap())
            },
        );
    }

    // 6. dev_acceptance: direct push_str/push_u64_dec + chunked escape vs core::fmt::write! JSON
    {
        let rep = run_acceptance_suite();
        let mut base_out = String::with_capacity(4096);
        let mut opt_out = String::with_capacity(4096);
        run_abab(
            "dev_acceptance_report_json_stream",
            2000,
            |_| {
                base_out.clear();
                let r = std::hint::black_box(&rep);
                let _ = write!(
                    base_out,
                    "{{\"ok\":{},\"passed\":{},\"total\":{},\"receipt_count\":{},\"chain_verified\":{},\"ledger_generation\":{},\"registry_generation\":{},\"linux_guest_launches\":{},\"network_calls\":{},\"leaked_grants\":{},\"restored_drivers\":{},\"policy_denials_logged\":{},\"tasks\":[",
                    r.all_passed(),
                    r.passed,
                    r.total,
                    r.receipt_count,
                    r.chain_verified,
                    r.ledger_generation,
                    r.registry_generation,
                    r.linux_guest_launches,
                    r.network_calls,
                    r.leaked_grants,
                    r.restored_drivers,
                    r.policy_denials_logged,
                );
                for (idx, t) in r.tasks.iter().enumerate() {
                    if idx > 0 {
                        base_out.push(',');
                    }
                    let _ = write!(
                        base_out,
                        "{{\"id\":{},\"name\":\"{}\",\"ok\":{},\"receipts_emitted\":{},\"policy_denied_count\":{},\"detail\":\"",
                        t.id, t.name, t.ok, t.receipts_emitted, t.policy_denied_count,
                    );
                    for ch in t.detail.chars() {
                        match ch {
                            '"' => base_out.push_str("\\\""),
                            '\\' => base_out.push_str("\\\\"),
                            '\n' => base_out.push_str("\\n"),
                            '\r' => base_out.push_str("\\r"),
                            '\t' => base_out.push_str("\\t"),
                            c if c.is_control() => base_out.push(' '),
                            c => base_out.push(c),
                        }
                    }
                    base_out.push_str("\"}");
                }
                base_out.push_str("]}\n");
                (base_out.len() as u64) ^ u64::from(base_out.as_bytes()[base_out.len() - 4])
            },
            |_| {
                let r = std::hint::black_box(&rep);
                r.write_json_into(&mut opt_out);
                (opt_out.len() as u64) ^ u64::from(opt_out.as_bytes()[opt_out.len() - 4])
            },
        );
        assert_eq!(base_out, opt_out);
    }
}
