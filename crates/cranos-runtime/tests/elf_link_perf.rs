use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_runtime::elf;
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link};
use cranos_runtime::kernel_guest::plan_candidate_kernel;
use cranos_runtime::worker::worker_image;

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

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
const R_X86_64_32S: u32 = 11;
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

    // Section indices: [0] NULL, [1] .shstrtab, [2] .strtab, [3] .symtab, [4..] user sections.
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
        data.extend_from_slice(&1u32.to_le_bytes()); // GRP_COMDAT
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
            link: 3, // .symtab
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
            link: 3, // .symtab
            info: u32::from(target_sec),
            entsize: 24,
        });
    }

    // Symbol index 0 is reserved NULL; user symbols start at 1.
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
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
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

fn mangled(prefix: &str, obj: usize, idx: usize) -> String {
    format!("_RNvMs4_NtCs9a8b7c6d5e4f_18cranos_runtime_mod_{prefix}_o{obj:03}_f{idx:04}E")
}

struct LargeFixture {
    direct_objs: Vec<(String, Vec<u8>)>,
    archives: Vec<(String, Vec<u8>)>,
}

fn build_large_track_f_fixture(for_kernel: bool) -> LargeFixture {
    const NUM_DIRECT: usize = 32;
    const FUNCS_PER_DIRECT: usize = 48; // 1,536 direct functions + locals + dead funcs
    const LIVE_AR_MEMBERS: usize = 24;
    const DEAD_AR_MEMBERS: usize = 24;
    const FUNCS_PER_AR: usize = 24; // 1,152 archive functions

    let mut direct_objs = Vec::with_capacity(NUM_DIRECT);

    for o in 0..NUM_DIRECT {
        let mut b = ObjBuilder::new();
        let ro_sec = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 16, vec![0xA5u8; 256]);
        let data_sec = b.add_section(
            ".data",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            8,
            vec![0x5Au8; 128],
        );
        let bss_sec = b.add_nobits(".bss", SHF_ALLOC | SHF_WRITE, 16, 128);
        let tdata_sec = b.add_section(
            ".tdata",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE | SHF_TLS,
            8,
            vec![0x11u8; 32],
        );
        let tbss_sec = b.add_nobits(".tbss", SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, 32);

        let local_ro_sym = b.add_sym(format!(".Lro_{o}"), STB_LOCAL, ro_sec, 0, 256);
        let local_data_sym = b.add_sym(format!(".Ldata_{o}"), STB_LOCAL, data_sec, 0, 128);
        let local_bss_sym = b.add_sym(format!(".Lbss_{o}"), STB_LOCAL, bss_sec, 0, 128);
        let local_tls_sym = b.add_sym(format!(".Ltls_{o}"), STB_LOCAL, tdata_sec, 0, 32);
        let _local_tbss_sym = b.add_sym(format!(".Ltbss_{o}"), STB_LOCAL, tbss_sec, 0, 32);
        let _abs_sym = b.add_sym(
            format!("ABS_CONST_{o}"),
            STB_GLOBAL,
            SHN_ABS,
            0x1000 + o as u64,
            0,
        );
        let common_sym = b.add_sym(
            format!("common_ring_{}", o % 8),
            STB_GLOBAL,
            SHN_COMMON,
            16,
            64 + (o as u64 % 4) * 32,
        );

        // Shared COMDAT template duplicated across all 32 objects!
        let comdat_sec = b.add_section(
            ".text.comdat_shared",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x90, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        );
        let comdat_sig = b.add_sym(
            format!("_RNvC_comdat_template_{}", o % 4),
            STB_GLOBAL,
            comdat_sec,
            0,
            8,
        );
        b.add_comdat_group(comdat_sig, &[comdat_sec]);

        // Weak fallback symbol overridden by strong symbol in object 0.
        let weak_sec = b.add_section(
            ".text.weak_hook",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x31, 0xC0, 0xC3, 0x90],
        );
        let weak_bind = if o == 0 { STB_GLOBAL } else { STB_WEAK };
        let weak_sym = b.add_sym("cranos_weak_hook", weak_bind, weak_sec, 0, 4);

        // External symbol references into next object + live archive members + linker symbols.
        let next_o = (o + 1) % NUM_DIRECT;
        let ext_next_fn = b.add_sym(mangled("fn", next_o, 0), STB_GLOBAL, SHN_UNDEF, 0, 0);
        let ext_ar_fn = b.add_sym(
            mangled("ar_live", o % LIVE_AR_MEMBERS, 0),
            STB_GLOBAL,
            SHN_UNDEF,
            0,
            0,
        );
        let bss_start_sym = b.add_sym("__bss_start", STB_GLOBAL, SHN_UNDEF, 0, 0);
        let bss_end_sym = b.add_sym("__bss_end", STB_GLOBAL, SHN_UNDEF, 0, 0);
        let undef_weak = b.add_sym("optional_runtime_hook", STB_WEAK, SHN_UNDEF, 0, 0);

        // Build per-function .text sections chained together (first 36 live, last 12 dead for GC).
        let mut fn_secs = Vec::with_capacity(FUNCS_PER_DIRECT);
        let mut fn_syms = Vec::with_capacity(FUNCS_PER_DIRECT);
        for f in 0..FUNCS_PER_DIRECT {
            let mut code = vec![0x90u8; 64];
            code[0] = 0xE8; // call rel32 @ 1
            code[5] = 0xE8; // call rel32 @ 6
            code[10..13].copy_from_slice(&[0x48, 0x8B, 0x05]); // GOTPCREL @ 13
            code[17..20].copy_from_slice(&[0x48, 0x8D, 0x05]); // PC32 @ 20
            code[24..26].copy_from_slice(&[0x48, 0xB8]); // R_X86_64_64 @ 26
            code[34..38].copy_from_slice(&[0x64, 0x8B, 0x04, 0x25]); // TPOFF32 @ 38
            code[42..45].copy_from_slice(&[0x48, 0xC7, 0xC0]); // 32S (kernel) or PC32 @ 45
            code[63] = 0xC3;
            let sec = b.add_section(
                format!(".text.o{o}_f{f}"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                16,
                code,
            );
            let sym = b.add_sym(mangled("fn", o, f), STB_GLOBAL, sec, 0, 64);
            fn_secs.push(sec);
            fn_syms.push(sym);
        }

        for f in 0..FUNCS_PER_DIRECT {
            let target_call = if f + 1 < 36 {
                fn_syms[f + 1]
            } else if f < 36 {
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
            let abs_target = if f % 2 == 0 {
                bss_start_sym
            } else {
                bss_end_sym
            };
            let tail_reloc = if for_kernel {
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
                    (26, abs_target, R_X86_64_64, 0),
                    (38, local_tls_sym, R_X86_64_TPOFF32, 0),
                    tail_reloc,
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

        direct_objs.push((format!("crate_mod_{o:02}.o"), b.finish()));
    }

    // Build 2 archives: each has 12 live members and 12 dead members (48 members total).
    let mut archives = Vec::with_capacity(2);
    for ar_idx in 0..2 {
        let mut members = Vec::new();
        for local_m in 0..12 {
            let m = ar_idx * 12 + local_m;
            let mut b = ObjBuilder::new();
            let ro = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, vec![0x33u8; 64]);
            let lro = b.add_sym(format!(".Lar_ro_{m}"), STB_LOCAL, ro, 0, 64);
            let mut secs = Vec::with_capacity(FUNCS_PER_AR);
            let mut syms = Vec::with_capacity(FUNCS_PER_AR);
            for f in 0..FUNCS_PER_AR {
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
                let sym = b.add_sym(mangled("ar_live", m, f), STB_GLOBAL, sec, 0, 32);
                secs.push(sec);
                syms.push(sym);
            }
            for f in 0..FUNCS_PER_AR {
                let next_sym = syms[(f + 1) % FUNCS_PER_AR];
                b.add_relas(
                    secs[f],
                    &[
                        (1, next_sym, R_X86_64_PLT32, -4),
                        (8, lro, R_X86_64_GOTPCREL, -4),
                    ],
                );
            }
            members.push((format!("live_archive_member_{m:03}.rcgu.o"), b.finish()));
        }
        for local_d in 0..12 {
            let d = ar_idx * 12 + local_d;
            let mut b = ObjBuilder::new();
            for f in 0..FUNCS_PER_AR {
                let sec = b.add_section(
                    format!(".text.ar_d{d}_{f}"),
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_EXECINSTR,
                    16,
                    vec![0xCCu8; 64],
                );
                let _ = b.add_sym(mangled("ar_dead", d, f), STB_GLOBAL, sec, 0, 64);
            }
            members.push((format!("unused_archive_member_{d:03}.rcgu.o"), b.finish()));
        }
        assert_eq!(members.len(), (LIVE_AR_MEMBERS + DEAD_AR_MEMBERS) / 2);
        archives.push((
            format!("libcore_part_{ar_idx}.rlib"),
            wrap_ar_long(&members),
        ));
    }

    LargeFixture {
        direct_objs,
        archives,
    }
}

fn measure_link(
    inputs: &[LinkInput<'_>],
    cfg: &LinkConfig,
) -> (cranos_runtime::elf_link::LinkOutput, u128, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let t0 = Instant::now();
    let out = link(inputs, cfg).expect("large fixture link must succeed");
    let elapsed_us = t0.elapsed().as_micros();
    TRACK_ALLOCS.with(|t| t.set(false));
    let calls = ALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, elapsed_us, calls, bytes)
}

const GOLDEN_STANDALONE_GC_SHA256: &str =
    "24070f2125d65cbd4c1f8db908fe702c756b3dd5aac1cf49cb0baa3f7d3b9539";
const GOLDEN_STANDALONE_NOGC_SHA256: &str =
    "ddf9db0244fd0ade3aae086de6a3d1ec9e85d21c65a5fabc6d5d920d4cb95e9e";
const GOLDEN_KERNEL_GC_SHA256: &str =
    "bf8bef4b84933e2156c43f4b3bbd9af6463d6eb68ba0ab8d47bf2ae12d6eb32f";
const GOLDEN_SANDBOX_SHA256: &str =
    "ae07e7d6cce5bbb9312f72a8b4c4e271bdd1469dfa286abed60ac56efc2c849b";

fn measure_link_median(
    inputs: &[LinkInput<'_>],
    cfg: &LinkConfig,
    iters: usize,
) -> (cranos_runtime::elf_link::LinkOutput, u128, usize, usize) {
    let mut times = Vec::with_capacity(iters);
    let mut last_out = None;
    let mut last_calls = 0usize;
    let mut last_bytes = 0usize;
    for _ in 0..iters {
        let (out, us, calls, bytes) = measure_link(inputs, cfg);
        times.push(us);
        last_calls = calls;
        last_bytes = bytes;
        last_out = Some(out);
    }
    times.sort_unstable();
    let median_us = times[times.len() / 2];
    (last_out.unwrap(), median_us, last_calls, last_bytes)
}

#[test]
fn large_multi_object_archive_link_parity_and_perf() {
    let standalone_fixture = build_large_track_f_fixture(false);
    let mut standalone_inputs = Vec::new();
    for (n, b) in &standalone_fixture.direct_objs {
        standalone_inputs.push(LinkInput { name: n, bytes: b });
    }
    for (n, b) in &standalone_fixture.archives {
        standalone_inputs.push(LinkInput { name: n, bytes: b });
    }

    let cfg_gc = LinkConfig::default();
    let (out_gc, med_gc, allocs_gc, bytes_gc) = measure_link_median(&standalone_inputs, &cfg_gc, 9);
    assert_eq!(out_gc.sha256_hex(), GOLDEN_STANDALONE_GC_SHA256);
    let parsed = worker_image(&out_gc.elf).expect("valid standalone worker_image");
    assert_eq!(parsed.entry, out_gc.stats.entry_va);
    assert_eq!(out_gc.stats.input_objects, 32);
    assert_eq!(out_gc.stats.archive_members_loaded, 24);
    assert_eq!(out_gc.stats.sections_kept, 1887);
    assert_eq!(out_gc.stats.sections_discarded, 475);
    assert_eq!(out_gc.stats.got_entries, 57);
    assert_eq!(out_gc.stats.output_bytes, 116_176);
    assert!(
        allocs_gc <= 400,
        "regression: standalone_gc used {allocs_gc} allocations (budget <= 400; baseline was 5,551)"
    );

    // gc_sections = false
    let cfg_nogc = LinkConfig {
        layout: LinkLayout::Standalone,
        entry: String::from("_start"),
        gc_sections: false,
    };
    let (out_nogc, med_nogc, allocs_nogc, bytes_nogc) =
        measure_link_median(&standalone_inputs, &cfg_nogc, 9);
    assert_eq!(out_nogc.sha256_hex(), GOLDEN_STANDALONE_NOGC_SHA256);
    let _ = worker_image(&out_nogc.elf).expect("valid standalone no-gc worker_image");
    assert_eq!(out_nogc.stats.sections_kept, 2334);
    assert_eq!(out_nogc.stats.sections_discarded, 28);
    assert_eq!(out_nogc.stats.output_bytes, 140_752);

    // Higher-half Kernel layout with R_X86_64_32S
    let kernel_fixture = build_large_track_f_fixture(true);
    let mut kernel_inputs = Vec::new();
    for (n, b) in &kernel_fixture.direct_objs {
        kernel_inputs.push(LinkInput { name: n, bytes: b });
    }
    for (n, b) in &kernel_fixture.archives {
        kernel_inputs.push(LinkInput { name: n, bytes: b });
    }
    let cfg_kern = LinkConfig {
        layout: LinkLayout::Kernel,
        entry: String::from("_start"),
        gc_sections: true,
    };
    let (out_kern, med_kern, allocs_kern, bytes_kern) =
        measure_link_median(&kernel_inputs, &cfg_kern, 9);
    assert_eq!(out_kern.sha256_hex(), GOLDEN_KERNEL_GC_SHA256);
    let kplan = plan_candidate_kernel(&out_kern.elf).expect("valid candidate kernel");
    assert_eq!(kplan.entry_va, out_kern.stats.entry_va);

    // Small Sandbox layout check
    let mut sb_b = ObjBuilder::new();
    let sb_ro = sb_b.add_section(
        ".rodata",
        SHT_PROGBITS,
        SHF_ALLOC,
        8,
        b"SANDBOX_OK\0".to_vec(),
    );
    let sb_t = sb_b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3],
    );
    let sb_lro = sb_b.add_sym(".Lsb_ro", STB_LOCAL, sb_ro, 0, 11);
    let _sb_entry = sb_b.add_sym("_start", STB_GLOBAL, sb_t, 0, 8);
    sb_b.add_relas(sb_t, &[(3, sb_lro, R_X86_64_GOTPCREL, -4)]);
    let sb_obj = sb_b.finish();
    let cfg_sb = LinkConfig {
        layout: LinkLayout::Sandbox,
        entry: String::from("_start"),
        gc_sections: true,
    };
    let (out_sb, _, _, _) = measure_link(
        &[LinkInput {
            name: "sb.o",
            bytes: &sb_obj,
        }],
        &cfg_sb,
    );
    assert_eq!(out_sb.sha256_hex(), GOLDEN_SANDBOX_SHA256);
    let _ = elf::parse(&out_sb.elf).expect("valid sandbox ELF");

    eprintln!(
        "MEDIAN9 standalone_gc:   median_us={} allocs={} bytes={} sha256={}",
        med_gc,
        allocs_gc,
        bytes_gc,
        out_gc.sha256_hex(),
    );
    eprintln!(
        "MEDIAN9 standalone_nogc: median_us={} allocs={} bytes={} sha256={}",
        med_nogc,
        allocs_nogc,
        bytes_nogc,
        out_nogc.sha256_hex(),
    );
    eprintln!(
        "MEDIAN9 kernel_gc:       median_us={} allocs={} bytes={} sha256={}",
        med_kern,
        allocs_kern,
        bytes_kern,
        out_kern.sha256_hex(),
    );
}

#[test]
fn malformed_inputs_and_error_diagnostics_remain_fail_closed() {
    assert!(
        link(&[], &LinkConfig::default())
            .unwrap_err()
            .contains("no linker inputs provided")
    );
    assert!(
        link(
            &[LinkInput {
                name: "bad.o",
                bytes: b"NOT_AN_ELF",
            }],
            &LinkConfig::default(),
        )
        .unwrap_err()
        .contains("invalid ELF64 header")
    );
    assert!(
        link(
            &[LinkInput {
                name: "bad.a",
                bytes: b"!<arch>\nBROKEN_HEADER_000000000000000000000000000000000000000000000000",
            }],
            &LinkConfig::default(),
        )
        .unwrap_err()
        .contains("malformed ar member header")
    );

    // Duplicate-symbol archive chain preserves first-member-wins extraction order.
    let mut main_b = ObjBuilder::new();
    let main_t = main_b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xE8, 0, 0, 0, 0, 0xC3],
    );
    let _entry = main_b.add_sym("_start", STB_GLOBAL, main_t, 0, 6);
    let target = main_b.add_sym("dup_ar_sym", STB_GLOBAL, SHN_UNDEF, 0, 0);
    main_b.add_relas(main_t, &[(1, target, R_X86_64_PLT32, -4)]);
    let main_o = main_b.finish();

    let mut m1 = ObjBuilder::new();
    let m1_t = m1.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xB8, 0x11, 0, 0, 0, 0xC3],
    );
    let _ = m1.add_sym("dup_ar_sym", STB_GLOBAL, m1_t, 0, 6);

    let mut m2 = ObjBuilder::new();
    let m2_t = m2.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xB8, 0x22, 0, 0, 0, 0xC3],
    );
    let _ = m2.add_sym("dup_ar_sym", STB_GLOBAL, m2_t, 0, 6);

    let ar = wrap_ar_long(&[
        (String::from("first_provider.o"), m1.finish()),
        (String::from("second_provider.o"), m2.finish()),
    ]);
    let out = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_o,
            },
            LinkInput {
                name: "libdup.a",
                bytes: &ar,
            },
        ],
        &LinkConfig::default(),
    )
    .expect("first archive member resolves duplicate symbol cleanly");
    assert_eq!(out.stats.archive_members_loaded, 1);
    let parsed = worker_image(&out.elf).unwrap();
    let text =
        &out.elf[parsed.segments[0].file..parsed.segments[0].file + parsed.segments[0].file_len];
    assert!(text.windows(6).any(|w| w == [0xB8, 0x11, 0, 0, 0, 0xC3]));
    assert!(!text.windows(6).any(|w| w == [0xB8, 0x22, 0, 0, 0, 0xC3]));
}
