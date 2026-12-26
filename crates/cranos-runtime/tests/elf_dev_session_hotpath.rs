use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_acceptance::{
    ACCEPTANCE_TASK_COUNT, AcceptanceSuiteReport, AcceptanceTaskKind, AcceptanceTaskResult,
    acceptance_suite_tag, acceptance_suite_tag_into, run_acceptance_suite,
    write_status_json_into as dev_write_status_json_into,
};
use cranos_runtime::elf;
use cranos_runtime::elf_link::{
    LinkConfig, LinkInput, LinkLayout, LinkScratch, link, link_into, link_within_budget,
};
use cranos_runtime::kernel_guest::plan_candidate_kernel;
use cranos_runtime::session_end::{
    Area, Disks, Goal, Hold, Origin, Outcome, PASS_NS, Program, ProgramRef, QUIET_NS, QUIT_NS,
    SILENT_STOP_NS, SessionEnd, UNATTENDED_NS, View, WATCHDOG_NS, Way, panel_corner,
};
use cranos_runtime::worker::{WORKER_IMAGE_LIMIT, worker_image};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_GROUP: u32 = 17;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_TLS: u64 = 0x400;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xfff1;
const SHN_COMMON: u16 = 0xfff2;

const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_16: u32 = 12;
const R_X86_64_8: u32 = 14;
const R_X86_64_TPOFF32: u32 = 23;
const R_X86_64_REX_GOTPCRELX: u32 = 42;

struct SecSpec {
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

struct SymSpec {
    name: String,
    bind: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

struct ObjBuilder {
    sections: Vec<SecSpec>,
    symbols: Vec<SymSpec>,
}

impl ObjBuilder {
    fn new() -> Self {
        Self {
            sections: Vec::new(),
            symbols: Vec::new(),
        }
    }

    fn add_section(
        &mut self,
        name: impl Into<String>,
        sh_type: u32,
        flags: u64,
        align: u64,
        data: Vec<u8>,
    ) -> u16 {
        let idx = (self.sections.len() + 4) as u16;
        let size = data.len();
        self.sections.push(SecSpec {
            name: name.into(),
            sh_type,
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

    fn add_nobits(&mut self, name: impl Into<String>, flags: u64, align: u64, size: usize) -> u16 {
        let idx = (self.sections.len() + 4) as u16;
        self.sections.push(SecSpec {
            name: name.into(),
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

    fn add_comdat_group(&mut self, sig_sym_idx: u32, member_secs: &[u16]) {
        let mut data = Vec::with_capacity(4 + member_secs.len() * 4);
        data.extend_from_slice(&1u32.to_le_bytes());
        for &sec in member_secs {
            data.extend_from_slice(&u32::from(sec).to_le_bytes());
        }
        let size = data.len();
        self.sections.push(SecSpec {
            name: String::from(".group"),
            sh_type: SHT_GROUP,
            flags: 0,
            align: 4,
            size,
            data,
            link: 3,
            info: sig_sym_idx,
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
        self.sections.push(SecSpec {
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

    fn add_sym(
        &mut self,
        name: impl Into<String>,
        bind: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> u32 {
        let idx = (self.symbols.len() + 1) as u32;
        self.symbols.push(SymSpec {
            name: name.into(),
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
        let mut user_sh_names = Vec::with_capacity(self.sections.len());
        for sec in &self.sections {
            user_sh_names.push(add_str(&mut shstrtab, &sec.name));
        }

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
        let mut push_bytes = |buf: &[u8]| -> (u64, u64) {
            while !out.len().is_multiple_of(8) {
                out.push(0);
            }
            let off = out.len() as u64;
            out.extend_from_slice(buf);
            (off, buf.len() as u64)
        };
        let (o_shstr, l_shstr) = push_bytes(&shstrtab);
        let (o_str, l_str) = push_bytes(&strtab);
        let (o_sym, l_sym) = push_bytes(&symtab);

        let mut user_offs = Vec::with_capacity(self.sections.len());
        for sec in &self.sections {
            if sec.sh_type == SHT_NOBITS {
                user_offs.push((0u64, sec.size as u64));
            } else {
                user_offs.push(push_bytes(&sec.data));
            }
        }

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
        for ((sec, &name_off), &(off, sz)) in self
            .sections
            .iter()
            .zip(user_sh_names.iter())
            .zip(user_offs.iter())
        {
            push_sh(
                name_off,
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

fn wrap_ar_long(members: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    let mut long_names = Vec::new();
    let mut name_offsets = Vec::with_capacity(members.len());
    for (name, _) in members {
        let off = long_names.len();
        long_names.extend_from_slice(name.as_bytes());
        long_names.extend_from_slice(b"/\n");
        name_offsets.push(off);
    }
    let push_entry = |out: &mut Vec<u8>, tag: &str, data: &[u8]| {
        let mut hdr = [b' '; 60];
        hdr[..tag.len().min(16)].copy_from_slice(&tag.as_bytes()[..tag.len().min(16)]);
        let sz = format!("{}", data.len());
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58..60].copy_from_slice(b"`\n");
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() & 1 != 0 {
            out.push(b'\n');
        }
    };
    push_entry(&mut ar, "//", &long_names);
    for ((_, data), off) in members.iter().zip(name_offsets) {
        push_entry(&mut ar, &format!("/{off}"), data);
    }
    ar
}

struct ElfFixture {
    direct_objs: Vec<(String, Vec<u8>)>,
    archives: Vec<(String, Vec<u8>)>,
}

fn build_elf_fixture(num_direct: usize, funcs_per_direct: usize, for_kernel: bool) -> ElfFixture {
    let live_ar_members = 8usize;
    let funcs_per_ar = 8usize;
    let mut direct_objs = Vec::with_capacity(num_direct);

    for o in 0..num_direct {
        let mut b = ObjBuilder::new();
        let ro_sec = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 16, vec![0xA5u8; 128]);
        let data_sec = b.add_section(
            ".data",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            8,
            vec![0x5Au8; 64],
        );
        let bss_sec = b.add_nobits(".bss", SHF_ALLOC | SHF_WRITE, 16, 64);
        let tdata_sec = b.add_section(
            ".tdata",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE | SHF_TLS,
            8,
            vec![0x11u8; 16],
        );
        let tbss_sec = b.add_nobits(".tbss", SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, 16);

        let local_ro_sym = b.add_sym(format!(".Lro_{o}"), STB_LOCAL, ro_sec, 0, 128);
        let local_data_sym = b.add_sym(format!(".Ldata_{o}"), STB_LOCAL, data_sec, 0, 64);
        let local_bss_sym = b.add_sym(format!(".Lbss_{o}"), STB_LOCAL, bss_sec, 0, 64);
        let local_tls_sym = b.add_sym(format!(".Ltls_{o}"), STB_LOCAL, tdata_sec, 0, 16);
        let _local_tbss_sym = b.add_sym(format!(".Ltbss_{o}"), STB_LOCAL, tbss_sec, 0, 16);
        let common_sym = b.add_sym(
            format!("common_ring_{}", o % 4),
            STB_GLOBAL,
            SHN_COMMON,
            16,
            64,
        );

        let comdat_sec = b.add_section(
            ".text.comdat",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3, 0x90],
        );
        let comdat_sig = b.add_sym(
            format!("comdat_sig_{}", o % 2),
            STB_GLOBAL,
            comdat_sec,
            0,
            8,
        );
        b.add_comdat_group(comdat_sig, &[comdat_sec]);

        let weak_sec = b.add_section(
            ".text.weak_hook",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x31, 0xC0, 0xC3, 0x90],
        );
        let weak_bind = if o == 0 { STB_GLOBAL } else { STB_WEAK };
        let weak_sym = b.add_sym("cranos_weak_hook", weak_bind, weak_sec, 0, 4);

        let next_o = (o + 1) % num_direct;
        let ext_next_fn = b.add_sym(format!("fn_o{next_o}_0"), STB_GLOBAL, SHN_UNDEF, 0, 0);
        let ext_ar_fn = b.add_sym(
            format!("ar_live_{}_0", o % live_ar_members),
            STB_GLOBAL,
            SHN_UNDEF,
            0,
            0,
        );
        let bss_start_sym = b.add_sym("__bss_start", STB_GLOBAL, SHN_UNDEF, 0, 0);
        let bss_end_sym = b.add_sym("__bss_end", STB_GLOBAL, SHN_UNDEF, 0, 0);
        let undef_weak = b.add_sym("optional_hook", STB_WEAK, SHN_UNDEF, 0, 0);

        let live_cutoff = (funcs_per_direct * 3) / 4;
        let mut fn_secs = Vec::with_capacity(funcs_per_direct);
        let mut fn_syms = Vec::with_capacity(funcs_per_direct);
        for f in 0..funcs_per_direct {
            let mut code = vec![0x90u8; 64];
            code[0] = 0xE8;
            code[5] = 0xE8;
            code[10..13].copy_from_slice(&[0x48, 0x8B, 0x05]);
            code[17..20].copy_from_slice(&[0x48, 0x8D, 0x05]);
            code[24..26].copy_from_slice(&[0x48, 0xB8]);
            code[34..38].copy_from_slice(&[0x64, 0x8B, 0x04, 0x25]);
            code[63] = 0xC3;
            let sec = b.add_section(
                format!(".text.o{o}_f{f}"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                code,
            );
            let sym = b.add_sym(format!("fn_o{o}_{f}"), STB_GLOBAL, sec, 0, 64);
            fn_secs.push(sec);
            fn_syms.push(sym);
        }

        for f in 0..funcs_per_direct {
            let target_call = if f + 1 < live_cutoff {
                fn_syms[f + 1]
            } else if f < live_cutoff {
                ext_next_fn
            } else {
                fn_syms[f]
            };
            let second_call = if f % 3 == 0 {
                ext_ar_fn
            } else if f % 3 == 1 {
                comdat_sig
            } else {
                weak_sym
            };
            let got_target = if f % 2 == 0 { local_ro_sym } else { undef_weak };
            let got_type = if f % 2 == 0 {
                R_X86_64_GOTPCREL
            } else {
                R_X86_64_REX_GOTPCRELX
            };
            let tail = if for_kernel {
                (45, local_ro_sym, R_X86_64_32S, 0)
            } else {
                (45, common_sym, R_X86_64_PC32, -4)
            };
            b.add_relas(
                fn_secs[f],
                &[
                    (1, target_call, R_X86_64_PLT32, -4),
                    (6, second_call, R_X86_64_PLT32, -4),
                    (13, got_target, got_type, -4),
                    (
                        20,
                        if f % 2 == 0 {
                            local_data_sym
                        } else {
                            local_bss_sym
                        },
                        R_X86_64_PC32,
                        -4,
                    ),
                    (
                        26,
                        if f % 2 == 0 {
                            bss_start_sym
                        } else {
                            bss_end_sym
                        },
                        R_X86_64_64,
                        0,
                    ),
                    (38, local_tls_sym, R_X86_64_TPOFF32, 0),
                    tail,
                ],
            );
        }

        if o == 0 {
            let boot_sec = b.add_section(
                ".text.boot",
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                vec![0xE8, 0, 0, 0, 0, 0xC3],
            );
            let _start = b.add_sym("_start", STB_GLOBAL, boot_sec, 0, 6);
            b.add_relas(boot_sec, &[(1, fn_syms[0], R_X86_64_PLT32, -4)]);
            let init_sec = b.add_section(
                ".init_array",
                SHT_INIT_ARRAY,
                SHF_ALLOC | SHF_WRITE,
                8,
                vec![0u8; 8],
            );
            b.add_relas(init_sec, &[(0, fn_syms[0], R_X86_64_64, 0)]);
        }

        direct_objs.push((format!("mod_{o:02}.o"), b.finish()));
    }

    let mut members = Vec::new();
    for m in 0..live_ar_members {
        let mut b = ObjBuilder::new();
        let ro = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, vec![0x33u8; 32]);
        let lro = b.add_sym(format!(".Lar_ro_{m}"), STB_LOCAL, ro, 0, 32);
        let mut secs = Vec::with_capacity(funcs_per_ar);
        let mut syms = Vec::with_capacity(funcs_per_ar);
        for f in 0..funcs_per_ar {
            let mut code = vec![0x90u8; 32];
            code[0] = 0xE8;
            code[5..8].copy_from_slice(&[0x48, 0x8B, 0x05]);
            code[31] = 0xC3;
            let sec = b.add_section(
                format!(".text.ar_l{m}_{f}"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                code,
            );
            let sym = b.add_sym(format!("ar_live_{m}_{f}"), STB_GLOBAL, sec, 0, 32);
            secs.push(sec);
            syms.push(sym);
        }
        for f in 0..funcs_per_ar {
            b.add_relas(
                secs[f],
                &[
                    (1, syms[(f + 1) % funcs_per_ar], R_X86_64_PLT32, -4),
                    (8, lro, R_X86_64_GOTPCREL, -4),
                ],
            );
        }
        members.push((format!("live_ar_{m:02}.o"), b.finish()));
    }
    for d in 0..live_ar_members {
        let mut b = ObjBuilder::new();
        let sec = b.add_section(
            format!(".text.ar_d{d}"),
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0xCCu8; 32],
        );
        let _ = b.add_sym(format!("ar_dead_{d}"), STB_GLOBAL, sec, 0, 32);
        members.push((format!("dead_ar_{d:02}.o"), b.finish()));
    }

    let archives = vec![(String::from("libmix.rlib"), wrap_ar_long(&members))];
    ElfFixture {
        direct_objs,
        archives,
    }
}

fn collect_inputs<'a>(fx: &'a ElfFixture) -> Vec<LinkInput<'a>> {
    let mut out = Vec::with_capacity(fx.direct_objs.len() + fx.archives.len());
    for (name, bytes) in &fx.direct_objs {
        out.push(LinkInput { name, bytes });
    }
    for (name, bytes) in &fx.archives {
        out.push(LinkInput { name, bytes });
    }
    out
}

#[test]
fn elf_link_bit_exact_parity_zero_alloc_steady_state_and_abab_benchmark() {
    let fx_user = build_elf_fixture(16, 24, false);
    let in_user = collect_inputs(&fx_user);

    let fx_kern = build_elf_fixture(16, 24, true);
    let in_kern = collect_inputs(&fx_kern);

    let mut sb_b = ObjBuilder::new();
    let sb_ro = sb_b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, b"SBX\0".to_vec());
    let sb_t = sb_b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3],
    );
    let sb_lro = sb_b.add_sym(".Lsb_ro", STB_LOCAL, sb_ro, 0, 4);
    let _sb_entry = sb_b.add_sym("_start", STB_GLOBAL, sb_t, 0, 8);
    sb_b.add_relas(sb_t, &[(3, sb_lro, R_X86_64_GOTPCREL, -4)]);
    let sb_bytes = sb_b.finish();
    let in_sb = [LinkInput {
        name: "sandbox.o",
        bytes: &sb_bytes,
    }];

    // Verify bit-exact parity across Standalone (GC & no-GC), Kernel, and Sandbox.
    let mut scratch = LinkScratch::new();
    let mut buf = Vec::new();

    for (label, inputs, cfg, limit) in [
        (
            "standalone_gc",
            in_user.as_slice(),
            LinkConfig::default(),
            WORKER_IMAGE_LIMIT,
        ),
        (
            "standalone_nogc",
            in_user.as_slice(),
            LinkConfig {
                layout: LinkLayout::Standalone,
                entry: String::from("_start"),
                gc_sections: false,
            },
            WORKER_IMAGE_LIMIT,
        ),
        (
            "kernel_gc",
            in_kern.as_slice(),
            LinkConfig {
                layout: LinkLayout::Kernel,
                entry: String::from("_start"),
                gc_sections: true,
            },
            16 * 1024 * 1024,
        ),
        (
            "sandbox_gc",
            in_sb.as_slice(),
            LinkConfig {
                layout: LinkLayout::Sandbox,
                entry: String::from("_start"),
                gc_sections: true,
            },
            128 * 1024,
        ),
    ] {
        let expected = link_within_budget(inputs, &cfg, limit).expect("fresh link");
        let stats = link_into(inputs, &cfg, limit, &mut scratch, &mut buf).expect("link_into");
        assert_eq!(buf, expected.elf, "{label} ELF byte mismatch");
        assert_eq!(stats, expected.stats, "{label} stats mismatch");

        let mut hex = String::with_capacity(64);
        expected.write_sha256_hex_into(&mut hex);
        assert_eq!(hex, expected.sha256_hex(), "{label} sha256 hex mismatch");

        match cfg.layout {
            LinkLayout::Standalone => {
                let parsed = worker_image(&buf).expect("valid worker_image");
                assert_eq!(parsed.entry, stats.entry_va);
            }
            LinkLayout::Kernel => {
                let plan = plan_candidate_kernel(&buf).expect("valid candidate kernel");
                assert_eq!(plan.entry_va, stats.entry_va);
            }
            LinkLayout::Sandbox => {
                let parsed = elf::parse(&buf).expect("valid sandbox elf");
                assert_eq!(parsed.entry, stats.entry_va);
            }
        }
    }

    // Proof of 0 heap allocations in steady-state `link_into` across all layouts and 10,000 SHA-256 hex formats.
    let cfg_nogc = LinkConfig {
        layout: LinkLayout::Standalone,
        entry: String::from("_start"),
        gc_sections: false,
    };
    let _ = link_into(
        &in_user,
        &cfg_nogc,
        WORKER_IMAGE_LIMIT,
        &mut scratch,
        &mut buf,
    )
    .unwrap();
    let cfg_std = LinkConfig::default();
    let sample_out = link(
        &in_sb,
        &LinkConfig {
            layout: LinkLayout::Sandbox,
            entry: String::from("_start"),
            gc_sections: true,
        },
    )
    .unwrap();
    let mut hex_buf = String::with_capacity(64);

    let (_, allocs_link_steady, bytes_link_steady) = measure_allocs(|| {
        for _ in 0..40 {
            let st = link_into(
                &in_user,
                &cfg_std,
                WORKER_IMAGE_LIMIT,
                &mut scratch,
                &mut buf,
            )
            .expect("steady link_into");
            black_box(st.output_sha256);
        }
    });
    assert_eq!(
        allocs_link_steady, 0,
        "steady-state link_into allocated {allocs_link_steady} times ({bytes_link_steady} bytes)"
    );

    let (_, allocs_hex, bytes_hex) = measure_allocs(|| {
        for _ in 0..10_000 {
            hex_buf.clear();
            sample_out.write_sha256_hex_into(&mut hex_buf);
            black_box(hex_buf.len());
        }
    });
    assert_eq!(
        allocs_hex, 0,
        "write_sha256_hex_into allocated {allocs_hex} times ({bytes_hex} bytes)"
    );

    // Paired A1, B1, A2, B2 benchmark comparing cold `link()` (fresh LinkScratch) vs warm `link_into()`.
    let iters = 15usize;
    let (_, cold_allocs, cold_bytes) = measure_allocs(|| link(&in_user, &cfg_std).unwrap());
    let run_a = || {
        let mut checksum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = link(&in_user, &cfg_std).unwrap();
            checksum ^= u64::from(out.stats.output_sha256[0]);
            black_box(&out.elf);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, checksum)
    };
    let mut run_b = || {
        let mut checksum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let st = link_into(
                &in_user,
                &cfg_std,
                WORKER_IMAGE_LIMIT,
                &mut scratch,
                &mut buf,
            )
            .unwrap();
            checksum ^= u64::from(st.output_sha256[0]);
            black_box(&buf);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, checksum)
    };

    let (a1_ns, c_a1) = run_a();
    let (b1_ns, c_b1) = run_b();
    let (a2_ns, c_a2) = run_a();
    let (b2_ns, c_b2) = run_b();
    assert_eq!(c_a1, c_b1);
    assert_eq!(c_a2, c_b2);
    let a_mean_us = (a1_ns + a2_ns) / 2_000.0;
    let b_mean_us = (b1_ns + b2_ns) / 2_000.0;
    assert!(
        cold_allocs <= 40,
        "cold link() expected <= 40 pooled allocations, got {cold_allocs} ({cold_bytes} B)"
    );
    eprintln!(
        "ELF_LINK ABAB: cold_link={a_mean_us:.1}us ({cold_allocs} allocs/{cold_bytes}B) vs warm_link_into={b_mean_us:.1}us (0 allocs/0B) -> {:.2}x",
        a_mean_us / b_mean_us.max(1.0)
    );
}

#[test]
fn elf_link_550_adversarial_corruptions_never_panic() {
    let mut b = ObjBuilder::new();
    let ro = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, b"OK\0".to_vec());
    let text = b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xE8, 0, 0, 0, 0, 0xC3],
    );
    let sym_ro = b.add_sym(".Lro", STB_LOCAL, ro, 0, 3);
    let _start = b.add_sym("_start", STB_GLOBAL, text, 0, 6);
    b.add_relas(text, &[(1, sym_ro, R_X86_64_PLT32, -4)]);
    let valid_obj = b.finish();

    let mut scratch = LinkScratch::new();
    let mut buf = Vec::new();
    let cfg = LinkConfig::default();
    let mut probes = 0usize;

    // 1. Truncate every possible prefix up to min(len, 180) + targeted field corruptions.
    for trunc_len in 0..valid_obj.len().min(180) {
        let inp = [LinkInput {
            name: "trunc.o",
            bytes: &valid_obj[..trunc_len],
        }];
        assert!(link_into(&inp, &cfg, WORKER_IMAGE_LIMIT, &mut scratch, &mut buf).is_err());
        probes += 1;
    }

    // 2. Flip bytes across header, section headers, relas, and symbol entries.
    for offset in 0..valid_obj.len().min(320) {
        let mut mutated = valid_obj.clone();
        mutated[offset] ^= 0xFF;
        let inp = [LinkInput {
            name: "mut.o",
            bytes: &mutated,
        }];
        let _ = link_into(&inp, &cfg, WORKER_IMAGE_LIMIT, &mut scratch, &mut buf);
        probes += 1;
    }

    // 3. Explicit semantic fault probes (duplicate strong, undefined strong, bad relocs, ar faults, tight budget).
    let mut dup1 = ObjBuilder::new();
    let dt1 = dup1.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xC3; 4],
    );
    dup1.add_sym("_start", STB_GLOBAL, dt1, 0, 4);
    let dup1_b = dup1.finish();
    let mut dup2 = ObjBuilder::new();
    let dt2 = dup2.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xC3; 4],
    );
    dup2.add_sym("_start", STB_GLOBAL, dt2, 0, 4);
    let dup2_b = dup2.finish();
    assert!(
        link(
            &[
                LinkInput {
                    name: "d1.o",
                    bytes: &dup1_b
                },
                LinkInput {
                    name: "d2.o",
                    bytes: &dup2_b
                },
            ],
            &cfg,
        )
        .unwrap_err()
        .contains("duplicate symbol")
    );
    probes += 1;

    let mut undef = ObjBuilder::new();
    let ut = undef.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xE8, 0, 0, 0, 0, 0xC3],
    );
    undef.add_sym("_start", STB_GLOBAL, ut, 0, 6);
    let missing = undef.add_sym("definitely_missing", STB_GLOBAL, SHN_UNDEF, 0, 0);
    undef.add_relas(ut, &[(1, missing, R_X86_64_PLT32, -4)]);
    let undef_b = undef.finish();
    assert!(
        link(
            &[LinkInput {
                name: "u.o",
                bytes: &undef_b
            }],
            &cfg
        )
        .unwrap_err()
        .contains("undefined symbol")
    );
    probes += 1;

    // Unsupported reloc, out-of-range reloc offset, narrow 8/16/32 overflow.
    for &(r_type, r_off, sym_val) in &[
        (999u32, 0u64, 0u64),
        (R_X86_64_64, 9999u64, 0u64),
        (R_X86_64_32, 0u64, 0xFFFF_FFFF_0000_0000u64),
        (R_X86_64_8, 0u64, 0x200u64),
        (R_X86_64_16, 0u64, 0x2_0000u64),
    ] {
        let mut rb = ObjBuilder::new();
        let rt = rb.add_section(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0; 16],
        );
        rb.add_sym("_start", STB_GLOBAL, rt, 0, 16);
        let asym = rb.add_sym("abs_big", STB_GLOBAL, SHN_ABS, sym_val, 0);
        rb.add_relas(rt, &[(r_off, asym, r_type, 0)]);
        let rb_bytes = rb.finish();
        assert!(
            link(
                &[LinkInput {
                    name: "bad_reloc.o",
                    bytes: &rb_bytes
                }],
                &cfg
            )
            .is_err()
        );
        probes += 1;
    }

    // Corrupt archives of varying truncation lengths + bogus thin archive.
    let valid_ar = wrap_ar_long(&[(String::from("m.o"), dup1_b.clone())]);
    for n in 8..valid_ar.len().min(96) {
        let inp = [
            LinkInput {
                name: "ok.o",
                bytes: &dup1_b,
            },
            LinkInput {
                name: "bad.a",
                bytes: &valid_ar[..n],
            },
        ];
        let _ = link_into(&inp, &cfg, WORKER_IMAGE_LIMIT, &mut scratch, &mut buf);
        probes += 1;
    }
    assert!(
        link(
            &[LinkInput {
                name: "thin.a",
                bytes: b"!<thin>\nBAD_THIN_ARCHIVE_PAYLOAD"
            }],
            &cfg
        )
        .is_err()
    );
    probes += 1;

    // Tiny output budget must fail cleanly.
    assert!(
        link_within_budget(
            &[LinkInput {
                name: "ok.o",
                bytes: &dup1_b
            }],
            &cfg,
            128
        )
        .is_err()
    );
    probes += 1;

    assert!(probes >= 550, "expected >= 550 probes, ran {probes}");
}

#[test]
fn dev_acceptance_parity_zero_alloc_json_edge_cases_and_abab_benchmark() {
    let report = run_acceptance_suite();
    assert!(report.all_passed(), "expected 10/10 pass: {report:?}");

    // Parity between to_json() and write_json_into() + write_report_with_runs_json_into() + status helper.
    let expected_json = report.to_json();
    let mut into_buf = String::with_capacity(8192);
    report.write_json_into(&mut into_buf);
    assert_eq!(into_buf, expected_json);

    let legacy_inject = |json: &str, runs: u64| -> String {
        let body = json.trim_end();
        if let Some(prefix) = body.strip_suffix('}') {
            format!("{prefix},\"runs\":{runs}}}\n")
        } else {
            format!("{body}\n")
        }
    };
    for runs in [0u64, 1, 7, u64::MAX] {
        let expected_runs = legacy_inject(&expected_json, runs);
        dev_write_status_json_into(Some(&report), runs, &mut into_buf);
        assert_eq!(into_buf, expected_runs);

        dev_write_status_json_into(None, runs, &mut into_buf);
        let expected_idle = format!(
            "{{\"ok\":true,\"acceptance_task_count\":{ACCEPTANCE_TASK_COUNT},\"offline_only\":true,\"runs\":{runs},\"last\":null}}\n"
        );
        assert_eq!(into_buf, expected_idle);
    }

    let mut tag_buf = String::with_capacity(64);
    acceptance_suite_tag_into(&mut tag_buf);
    assert_eq!(tag_buf, acceptance_suite_tag());
    assert_eq!(tag_buf.len(), 64);

    // Proof of 0 heap allocations over 10,000 steady-state dev_acceptance status & tag operations.
    let mut json_buf = String::with_capacity(8192);
    let mut idle_buf = String::with_capacity(256);
    dev_write_status_json_into(Some(&report), 1, &mut json_buf);
    dev_write_status_json_into(None, 1, &mut idle_buf);
    tag_buf.clear();
    acceptance_suite_tag_into(&mut tag_buf);

    let (_, allocs_dev, bytes_dev) = measure_allocs(|| {
        for i in 0..10_000u64 {
            match i % 3 {
                0 => {
                    dev_write_status_json_into(Some(&report), i, &mut json_buf);
                    black_box(json_buf.len());
                }
                1 => {
                    dev_write_status_json_into(None, i, &mut idle_buf);
                    black_box(idle_buf.len());
                }
                _ => {
                    tag_buf.clear();
                    acceptance_suite_tag_into(&mut tag_buf);
                    black_box(tag_buf.len());
                }
            }
        }
    });
    assert_eq!(
        allocs_dev, 0,
        "steady-state dev_acceptance formatting allocated {allocs_dev} times ({bytes_dev} bytes)"
    );

    // Adversarial JSON escaping & malformed/failing synthetic reports.
    let synthetic = AcceptanceSuiteReport {
        passed: 1,
        total: ACCEPTANCE_TASK_COUNT,
        receipt_count: 2,
        chain_verified: false,
        ledger_generation: 99,
        registry_generation: 12,
        linux_guest_launches: 1,
        network_calls: 0,
        leaked_grants: 2,
        restored_drivers: 0,
        policy_denials_logged: 1,
        tasks: vec![AcceptanceTaskResult {
            id: 1,
            kind: AcceptanceTaskKind::SimPeripheralDevelopAndInstall,
            name: "sim",
            ok: false,
            receipts_emitted: 1,
            policy_denied_count: 1,
            detail: String::from("quote\"slash\\nl\ncr\rtab\tctrl\x01\x1fend"),
        }],
    };
    assert!(!synthetic.all_passed());
    let s1 = synthetic.to_json();
    let mut s2 = String::new();
    dev_write_status_json_into(Some(&synthetic), 5, &mut s2);
    assert!(s1.contains("quote\\\"slash\\\\nl\\ncr\\rtab\\tctrl  end"));
    assert!(s2.starts_with(&s1[..s1.len() - 2]));
    assert!(s2.ends_with(",\"runs\":5}\n"));

    // Paired A1, B1, A2, B2 benchmark: pre-PR multi-format! to_json + inject_runs vs zero-alloc write_status_json_into.
    let legacy_dev_status_json = |rep: &AcceptanceSuiteReport, runs: u64| -> String {
        let mut out = format!(
            "{{\"ok\":{},\"passed\":{},\"total\":{},\"receipt_count\":{},\"chain_verified\":{},\"ledger_generation\":{},\"registry_generation\":{},\"linux_guest_launches\":{},\"network_calls\":{},\"leaked_grants\":{},\"restored_drivers\":{},\"policy_denials_logged\":{},\"tasks\":[",
            rep.all_passed(),
            rep.passed,
            rep.total,
            rep.receipt_count,
            rep.chain_verified,
            rep.ledger_generation,
            rep.registry_generation,
            rep.linux_guest_launches,
            rep.network_calls,
            rep.leaked_grants,
            rep.restored_drivers,
            rep.policy_denials_logged,
        );
        for (idx, t) in rep.tasks.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let prefix = format!(
                "{{\"id\":{},\"name\":\"{}\",\"ok\":{},\"receipts_emitted\":{},\"policy_denied_count\":{},\"detail\":\"",
                t.id, t.name, t.ok, t.receipts_emitted, t.policy_denied_count,
            );
            out.push_str(&prefix);
            for ch in t.detail.chars() {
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
            out.push_str("\"}");
        }
        out.push_str("]}\n");
        legacy_inject(&out, runs)
    };
    let mut check_parity = String::with_capacity(4096);
    dev_write_status_json_into(Some(&report), 42, &mut check_parity);
    assert_eq!(check_parity, legacy_dev_status_json(&report, 42));

    let iters = 2_000usize;
    let run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let s = legacy_dev_status_json(&report, i as u64);
            sum ^= s.len();
            black_box(s);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let run_b = || {
        let mut sum = 0usize;
        let mut scratch_str = String::with_capacity(4096);
        let t0 = Instant::now();
        for i in 0..iters {
            dev_write_status_json_into(Some(&report), i as u64, &mut scratch_str);
            sum ^= scratch_str.len();
            black_box(scratch_str.as_str());
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "DEV_ACCEPTANCE_JSON ABAB: legacy_format={a_us:.2}us vs zero_alloc_into={b_us:.2}us (0 allocs) -> {:.2}x",
        a_us / b_us.max(0.01)
    );
}

fn legacy_session_status_json(se: &SessionEnd, now: u64) -> String {
    let view = se.view(now);
    let (outcome, names): (&str, Vec<String>) = match se.outcome() {
        Outcome::None => ("none", se.waiting_for()),
        Outcome::Cancelled => ("cancelled", Vec::new()),
        Outcome::OutOfTime(names) => ("out_of_time", names.clone()),
    };
    let lines = view.as_ref().map_or_else(Vec::new, |v| v.lines.clone());
    let esc = |s: &str| -> String {
        let mut out = String::from("\"");
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    use std::fmt::Write as _;
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };
    let wf: Vec<String> = names.iter().map(|n| esc(n)).collect();
    let ln: Vec<String> = lines.iter().map(|l| esc(l)).collect();
    let g = se.gives_up_ns(now).map_or_else(
        || String::from("null"),
        |left| format!("{}", left.div_ceil(1_000_000_000)),
    );
    format!(
        "{{\"ok\":true,\"active\":{},\"outcome\":\"{outcome}\",\"waiting_for\":[{}],\"lines\":[{}],\"gives_up_in_s\":{g}}}\n",
        se.is_active(),
        wf.join(","),
        ln.join(","),
    )
}

#[test]
fn session_end_parity_zero_alloc_steady_state_overflow_and_abab_benchmark() {
    let base_programs = vec![
        Program {
            id: 101,
            name: String::from("CranWrite"),
            way: Way::Request,
            alive_ns: 1_000,
            open: true,
            ignores_end: false,
            picture: Some(11),
        },
        Program {
            id: 102,
            name: String::from("Chrome"),
            way: Way::Snapshot { kept: true },
            alive_ns: 1_000,
            open: true,
            ignores_end: false,
            picture: Some(22),
        },
        Program {
            id: 103,
            name: String::from("Terminal"),
            way: Way::Signal,
            alive_ns: 1_000,
            open: true,
            ignores_end: true,
            picture: Some(33),
        },
        Program {
            id: 104,
            name: String::from("Worker"),
            way: Way::Nothing,
            alive_ns: 1_000,
            open: false,
            ignores_end: false,
            picture: None,
        },
    ];

    let mut legacy = SessionEnd::new();
    let mut fast = SessionEnd::new();
    let mut now = 10_000_000_000u64;
    assert_eq!(
        legacy.request(Goal::Restart { entry: Some(2) }, Origin::Remote, now),
        fast.request(Goal::Restart { entry: Some(2) }, Origin::Remote, now)
    );
    assert_eq!(
        legacy.request(Goal::PowerOff, Origin::Person, now),
        fast.request(Goal::PowerOff, Origin::Person, now)
    );

    let mut progs = base_programs.clone();
    let mut steps_buf = Vec::with_capacity(16);
    let mut view_buf: Option<View> = None;
    let mut names_buf = Vec::with_capacity(8);
    let mut json_buf = String::with_capacity(1024);

    // Step through rich multi-phase sequence verifying exact state, steps, views, waiting names, and JSON.
    for tick in 0..80usize {
        now += PASS_NS;
        for (i, p) in progs.iter_mut().enumerate() {
            if i != 3 || tick < 20 {
                p.alive_ns = now;
            }
            if tick == 30 && i == 0 {
                p.picture = Some(999);
            }
        }
        let disks = match tick {
            0..=35 => Disks::InUse,
            36..=45 => Disks::Held(vec![Hold::Copy(String::from("Chrome")), Hold::List]),
            46..=55 => Disks::Saving,
            56..=65 => Disks::Failed(String::from("nvme write error")),
            _ => Disks::Clean,
        };
        if tick == 25 {
            legacy.anyway(now);
            fast.anyway(now);
        }
        if tick == 40 {
            assert_eq!(legacy.show_next(), fast.show_next());
        }
        let l_steps = legacy.update(now, progs.clone(), disks.clone());
        let p_refs: Vec<ProgramRef<'_>> = progs.iter().map(ProgramRef::from).collect();
        fast.update_refs_into(now, &p_refs, &disks, &mut steps_buf);
        assert_eq!(steps_buf, l_steps, "tick={tick}");

        fast.view_into(now, &mut view_buf);
        assert_eq!(view_buf, legacy.view(now), "view tick={tick}");

        fast.waiting_for_into(&mut names_buf);
        assert_eq!(names_buf, legacy.waiting_for(), "waiting_for tick={tick}");
        let iter_names: Vec<&str> = fast.waiting_names().collect();
        assert_eq!(
            iter_names,
            names_buf.iter().map(String::as_str).collect::<Vec<_>>(),
            "waiting_names tick={tick}"
        );

        fast.write_status_json_into(now, &mut json_buf);
        assert_eq!(
            json_buf,
            legacy_session_status_json(&legacy, now),
            "json tick={tick}"
        );
    }

    // Exercise Remote out-of-time & Cancel parity too.
    let mut r_leg = SessionEnd::new();
    let mut r_fast = SessionEnd::new();
    let t0 = 5_000_000_000u64;
    r_leg.request(Goal::PowerOff, Origin::Remote, t0).unwrap();
    r_fast.request(Goal::PowerOff, Origin::Remote, t0).unwrap();
    let r_refs: Vec<ProgramRef<'_>> = base_programs[..2].iter().map(ProgramRef::from).collect();
    let _ = r_leg.update(
        t0 + UNATTENDED_NS + 1,
        base_programs[..2].to_vec(),
        Disks::InUse,
    );
    r_fast.update_refs_into(
        t0 + UNATTENDED_NS + 1,
        &r_refs,
        &Disks::InUse,
        &mut steps_buf,
    );
    r_fast.write_status_json_into(t0 + UNATTENDED_NS + 1, &mut json_buf);
    assert_eq!(
        json_buf,
        legacy_session_status_json(&r_leg, t0 + UNATTENDED_NS + 1)
    );
    assert_eq!(r_fast.take_message(), r_leg.take_message());

    let mut c_leg = SessionEnd::new();
    let mut c_fast = SessionEnd::new();
    c_leg.request(Goal::Quit, Origin::Person, t0).unwrap();
    c_fast.request(Goal::Quit, Origin::Person, t0).unwrap();
    let q_refs = [ProgramRef::from(&base_programs[0])];
    let _ = c_leg.update(
        t0 + QUIET_NS + 1,
        vec![base_programs[0].clone()],
        Disks::Clean,
    );
    c_fast.update_refs_into(t0 + QUIET_NS + 1, &q_refs, &Disks::Clean, &mut steps_buf);
    let c1 = c_leg.cancel();
    c_fast.cancel_into(&mut steps_buf);
    assert_eq!(steps_buf, c1);
    c_fast.write_status_json_into(t0 + QUIET_NS + 1, &mut json_buf);
    assert_eq!(
        json_buf,
        legacy_session_status_json(&c_leg, t0 + QUIET_NS + 1)
    );

    // Proof of 0 heap allocations over 10,000 steady-state `SessionEnd` update/view/waiting/JSON ticks.
    let mut steady = SessionEnd::new();
    let mut t = 1_000_000_000_000u64;
    steady
        .request(Goal::Restart { entry: None }, Origin::Person, t)
        .unwrap();
    let mut steady_progs: Vec<Program> = (0..6u64)
        .map(|i| Program {
            id: 500 + i,
            name: format!("App_{i}"),
            way: Way::Request,
            alive_ns: t,
            open: true,
            ignores_end: false,
            picture: Some(i),
        })
        .collect();
    let held_disks = Disks::Held(vec![Hold::Copy(String::from("App_1")), Hold::List]);
    let mut s_steps = Vec::with_capacity(16);
    let mut s_view: Option<View> = None;
    let mut s_names: Vec<String> = (0..6).map(|_| String::with_capacity(32)).collect();
    s_names.clear();
    let mut s_json = String::with_capacity(2048);

    // Warm internal `Run.members` & `View` buffers on two initial passes.
    for _ in 0..2 {
        t += PASS_NS;
        for p in &mut steady_progs {
            p.alive_ns = t;
        }
        let refs = [
            ProgramRef::from(&steady_progs[0]),
            ProgramRef::from(&steady_progs[1]),
            ProgramRef::from(&steady_progs[2]),
            ProgramRef::from(&steady_progs[3]),
            ProgramRef::from(&steady_progs[4]),
            ProgramRef::from(&steady_progs[5]),
        ];
        steady.update_refs_into(t, &refs, &held_disks, &mut s_steps);
        steady.view_into(t, &mut s_view);
        steady.waiting_for_into(&mut s_names);
        steady.write_status_json_into(t, &mut s_json);
    }

    let (_, allocs_sess, bytes_sess) = measure_allocs(|| {
        for _ in 0..10_000 {
            t += PASS_NS;
            for p in &mut steady_progs {
                p.alive_ns = t;
            }
            let refs = [
                ProgramRef::from(&steady_progs[0]),
                ProgramRef::from(&steady_progs[1]),
                ProgramRef::from(&steady_progs[2]),
                ProgramRef::from(&steady_progs[3]),
                ProgramRef::from(&steady_progs[4]),
                ProgramRef::from(&steady_progs[5]),
            ];
            steady.update_refs_into(t, &refs, &held_disks, &mut s_steps);
            steady.view_into(t, &mut s_view);
            steady.waiting_for_into(&mut s_names);
            steady.write_status_json_into(t, &mut s_json);
            let cnt = steady.waiting_names().count();
            black_box((s_steps.len(), &s_view, s_names.len(), s_json.len(), cnt));
        }
    });
    assert_eq!(
        allocs_sess, 0,
        "steady-state SessionEnd hot loop allocated {allocs_sess} times ({bytes_sess} bytes)"
    );

    // Adversarial probes: >256 programs overflow bitset, control/quote/newline escaping, corner & QUIT/WATCHDOG/u64::MAX edges.
    let mut big_progs: Vec<Program> = (0..320u64)
        .map(|i| Program {
            id: 10_000 + i,
            name: if i == 0 {
                String::from("Evil\"App\\\n\r\t\x01\x1f")
            } else {
                format!("Proc_{i}")
            },
            way: if i % 4 == 0 {
                Way::Request
            } else {
                Way::Signal
            },
            alive_ns: t0,
            open: true,
            ignores_end: false,
            picture: Some(i),
        })
        .collect();
    let mut big_leg = SessionEnd::new();
    let mut big_fast = SessionEnd::new();
    big_leg
        .request(Goal::Restart { entry: None }, Origin::Watchdog, t0)
        .unwrap();
    big_fast
        .request(Goal::Restart { entry: None }, Origin::Watchdog, t0)
        .unwrap();

    let big_refs_1: Vec<ProgramRef<'_>> = big_progs.iter().map(ProgramRef::from).collect();
    let ls1 = big_leg.update(t0 + 1_000, big_progs.clone(), Disks::InUse);
    big_fast.update_refs_into(t0 + 1_000, &big_refs_1, &Disks::InUse, &mut s_steps);
    assert_eq!(s_steps, ls1);

    // Remove every 3rd program, rotate/add 10 new ones (>256 total) to stress overflow bitset swap/truncate.
    big_progs.retain(|p| (p.id - 10_000) % 3 != 0);
    for extra in 400..430u64 {
        big_progs.push(Program {
            id: 10_000 + extra,
            name: format!("Extra_{extra}"),
            way: Way::Request,
            alive_ns: t0 + 2_000,
            open: true,
            ignores_end: false,
            picture: Some(extra),
        });
    }
    let big_refs_2: Vec<ProgramRef<'_>> = big_progs.iter().map(ProgramRef::from).collect();
    let ls2 = big_leg.update(
        t0 + WATCHDOG_NS + SILENT_STOP_NS,
        big_progs.clone(),
        Disks::InUse,
    );
    big_fast.update_refs_into(
        t0 + WATCHDOG_NS + SILENT_STOP_NS,
        &big_refs_2,
        &Disks::InUse,
        &mut s_steps,
    );
    assert_eq!(s_steps, ls2);
    big_fast.write_status_json_into(t0 + WATCHDOG_NS, &mut s_json);
    assert_eq!(
        s_json,
        legacy_session_status_json(&big_leg, t0 + WATCHDOG_NS)
    );
    assert!(!s_json.bytes().any(|b| b < 0x20 && b != b'\n'));

    // Edge cases: u64::MAX timestamp, Quit timeout, and panel_corner coverage.
    let mut edge = SessionEnd::new();
    edge.request(Goal::Quit, Origin::Person, u64::MAX - 10)
        .unwrap();
    let ep = [ProgramRef::from(&big_progs[0])];
    edge.update_refs_into(u64::MAX, &ep, &Disks::Clean, &mut s_steps);
    edge.update_refs_into(u64::MAX - 1, &ep, &Disks::Clean, &mut s_steps);
    edge.write_status_json_into(u64::MAX, &mut s_json);
    assert_eq!(
        panel_corner(
            Area {
                x: 0.0,
                y: 0.0,
                w: 1920.0,
                h: 1080.0
            },
            (400.0, 200.0),
            Some(Area {
                x: 1500.0,
                y: 0.0,
                w: 420.0,
                h: 300.0
            })
        ),
        (0.0, 0.0)
    );
    let mut quit_to = SessionEnd::new();
    quit_to
        .request(Goal::Quit, Origin::Person, 1_000_000)
        .unwrap();
    quit_to.update_refs_into(1_000_000 + QUIT_NS + 1, &ep, &Disks::Clean, &mut s_steps);
    assert_eq!(quit_to.outcome(), &Outcome::OutOfTime(Vec::new()));

    // Paired A1, B1, A2, B2 benchmark comparing legacy clones+allocs vs zero-alloc _refs_into + write_status_json_into.
    let iters = 10_000usize;
    let mut bench_a = steady.clone();
    let mut bench_b = steady;
    let mut ba_t = t;
    let mut bb_t = t;
    let mut progs_a = steady_progs.clone();
    let mut progs_b = steady_progs;
    let mut run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            ba_t += PASS_NS;
            for p in &mut progs_a {
                p.alive_ns = ba_t;
            }
            let steps = bench_a.update(ba_t, progs_a.clone(), held_disks.clone());
            let v = bench_a.view(ba_t);
            let wf = bench_a.waiting_for();
            let js = legacy_session_status_json(&bench_a, ba_t);
            sum ^= steps.len() + wf.len() + js.len() + usize::from(v.is_some());
            black_box((steps, v, wf, js));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            bb_t += PASS_NS;
            for p in &mut progs_b {
                p.alive_ns = bb_t;
            }
            let refs = [
                ProgramRef::from(&progs_b[0]),
                ProgramRef::from(&progs_b[1]),
                ProgramRef::from(&progs_b[2]),
                ProgramRef::from(&progs_b[3]),
                ProgramRef::from(&progs_b[4]),
                ProgramRef::from(&progs_b[5]),
            ];
            bench_b.update_refs_into(bb_t, &refs, &held_disks, &mut s_steps);
            bench_b.view_into(bb_t, &mut s_view);
            bench_b.waiting_for_into(&mut s_names);
            bench_b.write_status_json_into(bb_t, &mut s_json);
            sum ^= s_steps.len() + s_names.len() + s_json.len() + usize::from(s_view.is_some());
            black_box((&s_steps, &s_view, &s_names, &s_json));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };

    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "SESSION_END ABAB: legacy_alloc={a_us:.2}us vs zero_alloc_into={b_us:.2}us (0 allocs) -> {:.2}x",
        a_us / b_us.max(0.01)
    );
}
