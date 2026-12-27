use std::path::{Path, PathBuf};
use std::process::Command;

use cranos_runtime::elf;
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link, link_within_budget};
use cranos_runtime::interactive::Program;
use cranos_runtime::kernel_guest::{plan_candidate_kernel, populate_guest_memory};
use cranos_runtime::worker::worker_image;
use sha2::{Digest, Sha256};

fn rustc_bin() -> std::ffi::OsString {
    std::env::var_os("RUSTC").unwrap_or_else(|| std::ffi::OsString::from("rustc"))
}

fn rustc_sysroot() -> Option<PathBuf> {
    let sysroot_out = Command::new(rustc_bin())
        .args(["--print", "sysroot"])
        .output()
        .ok()?;
    if !sysroot_out.status.success() {
        return None;
    }
    Some(PathBuf::from(
        String::from_utf8_lossy(&sysroot_out.stdout).trim(),
    ))
}

fn has_cranelift_backend(sysroot: &Path) -> bool {
    let Ok(targets) = std::fs::read_dir(sysroot.join("lib/rustlib")) else {
        return false;
    };
    for target in targets.flatten() {
        let Ok(backends) = std::fs::read_dir(target.path().join("codegen-backends")) else {
            continue;
        };
        if backends.flatten().any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.contains("cranelift"))
        }) {
            return true;
        }
    }
    false
}

fn find_rustc_sysroot_rlibs() -> Option<(PathBuf, &'static str, Vec<PathBuf>)> {
    let sysroot = rustc_sysroot()?;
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
            return Some((sysroot, target, rlibs));
        }
    }
    None
}

fn build_synthetic_obj(
    code: &[u8],
    rodata: &[u8],
    data: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    // Minimal ELF64 ET_REL builder:
    // [0] NULL, [1] .shstrtab, [2] .strtab, [3] .text, [4] .rodata, [5] .data, [6] .symtab, [7] .rela.text
    let mut shstrtab = vec![0u8];
    let add_str = |tab: &mut Vec<u8>, s: &str| -> u32 {
        let off = tab.len() as u32;
        tab.extend_from_slice(s.as_bytes());
        tab.push(0);
        off
    };
    let n_shstr = add_str(&mut shstrtab, ".shstrtab");
    let n_str = add_str(&mut shstrtab, ".strtab");
    let n_text = add_str(&mut shstrtab, ".text");
    let n_ro = add_str(&mut shstrtab, ".rodata");
    let n_data = add_str(&mut shstrtab, ".data");
    let n_sym = add_str(&mut shstrtab, ".symtab");
    let n_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24]; // null symbol
    for &(name, bind, shndx, val, sz) in sym_defs {
        let noff = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&noff.to_le_bytes());
        ent[4] = bind << 4;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&val.to_le_bytes());
        ent[16..24].copy_from_slice(&sz.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut rela_bytes = Vec::new();
    for &(off, sym_idx, r_type, addend) in relas {
        let mut ent = [0u8; 24];
        let info = ((sym_idx as u64) << 32) | (r_type as u64);
        ent[0..8].copy_from_slice(&off.to_le_bytes());
        ent[8..16].copy_from_slice(&info.to_le_bytes());
        ent[16..24].copy_from_slice(&addend.to_le_bytes());
        rela_bytes.extend_from_slice(&ent);
    }

    let mut out = vec![0u8; 64];
    let mut push_sec = |buf: &[u8]| -> (u64, u64) {
        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
        let off = out.len() as u64;
        out.extend_from_slice(buf);
        (off, buf.len() as u64)
    };
    let (o_shstr, l_shstr) = push_sec(&shstrtab);
    let (o_str, l_str) = push_sec(&strtab);
    let (o_text, l_text) = push_sec(code);
    let (o_ro, l_ro) = push_sec(rodata);
    let (o_data, l_data) = push_sec(data);
    let (o_sym, l_sym) = push_sec(&symtab);
    let (o_rela, l_rela) = push_sec(&rela_bytes);

    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
    let shoff = out.len() as u64;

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
    push_sh(n_shstr, 3, 0, o_shstr, l_shstr, 0, 0, 1, 0);
    push_sh(n_str, 3, 0, o_str, l_str, 0, 0, 1, 0);
    push_sh(n_text, 1, 0x6, o_text, l_text, 0, 0, 16, 0);
    push_sh(n_ro, 1, 0x2, o_ro, l_ro, 0, 0, 8, 0);
    push_sh(n_data, 1, 0x3, o_data, l_data, 0, 0, 8, 0);
    push_sh(n_sym, 2, 0, o_sym, l_sym, 2, 1, 8, 24);
    push_sh(n_rela, 4, 0, o_rela, l_rela, 6, 3, 8, 24);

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
    out[60..62].copy_from_slice(&8u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn wrap_ar(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        let mut hdr = [b' '; 60];
        let tag = format!("{name}/");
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

#[test]
fn links_relocations_got_archive_extraction_and_rejects_errors() {
    // main.o calls helper() via PLT32 and loads local .rodata symbol via GOTPCREL (Cranelift pattern).
    let main_code = [
        0xE8, 0, 0, 0, 0, // call helper (reloc @ 1, R_X86_64_PLT32, addend -4)
        0x48, 0x8B, 0x05, 0, 0, 0,
        0,    // mov rax, [rip + disp32] (reloc @ 8, R_X86_64_GOTPCREL, addend -4)
        0xC3, // ret
    ];
    let main_obj = build_synthetic_obj(
        &main_code,
        b"HELLO_CRANOS\0",
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[
            (".Lmsg", 0, 4, 0, 13),            // sym 1: local in .rodata
            ("_start", 1, 3, 0, 13),           // sym 2: global entry in .text
            ("helper", 1, 0, 0, 0),            // sym 3: undefined global
            ("common_buf", 1, 0xfff2, 16, 64), // sym 4: COMMON
        ],
        &[
            (1, 3, 4, -4), // R_X86_64_PLT32 -> helper
            (8, 1, 9, -4), // R_X86_64_GOTPCREL -> local .Lmsg
        ],
    );

    // Archive containing one needed member (helper.o) and one unused member (dead.o).
    let helper_obj = build_synthetic_obj(
        &[0xB8, 42, 0, 0, 0, 0xC3], // mov eax, 42; ret
        &[],
        &[],
        &[("helper", 1, 3, 0, 6)],
        &[],
    );
    let dead_obj =
        build_synthetic_obj(&[0xCC; 64], &[], &[], &[("never_called", 1, 3, 0, 64)], &[]);
    let archive = wrap_ar(&[("dead.o", &dead_obj), ("helper.o", &helper_obj)]);

    // Standalone W^X link.
    let inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "libtest.a",
            bytes: &archive,
        },
    ];
    let out1 = link(&inputs, &LinkConfig::default()).expect("standalone link");
    let out2 = link(&inputs, &LinkConfig::default()).expect("deterministic second link");
    assert_eq!(
        out1.elf, out2.elf,
        "linker output must be byte-for-byte deterministic"
    );
    assert_eq!(out1.stats.archive_members_loaded, 1);
    assert_eq!(out1.stats.got_entries, 1);
    let parsed = worker_image(&out1.elf).expect("valid worker_image");
    assert_eq!(parsed.entry, out1.stats.entry_va);
    assert!(
        parsed
            .segments
            .iter()
            .all(|s| !(s.executable && s.writable))
    );

    // Verify PLT32 call displacement points accurately to helper.
    let text_seg = &parsed.segments[0];
    let text_bytes = &out1.elf[text_seg.file..text_seg.file + text_seg.file_len];
    let call_disp = i32::from_le_bytes(text_bytes[1..5].try_into().unwrap());
    let helper_va = (text_seg.start as i64 + 5 + call_disp as i64) as u64;
    let helper_off = (helper_va - text_seg.start) as usize;
    assert_eq!(
        &text_bytes[helper_off..helper_off + 6],
        &[0xB8, 42, 0, 0, 0, 0xC3]
    );

    // Sandbox W^X link.
    let sb = link(
        &inputs,
        &LinkConfig {
            layout: LinkLayout::Sandbox,
            entry: String::from("_start"),
            gc_sections: true,
        },
    )
    .expect("sandbox link");
    let sb_img = elf::parse(&sb.elf).expect("valid sandbox ELF");
    assert_eq!(sb_img.entry, 0x80_0000_1010);
    assert_eq!(sb_img.segments.len(), 2);
    assert_eq!(sb_img.segments[0].start, 0x80_0000_1010);
    assert!(sb_img.segments[0].executable && !sb_img.segments[0].writable);
    assert_eq!(sb_img.segments[1].start, 0x80_0001_2000);
    assert!(sb_img.segments[1].writable && !sb_img.segments[1].executable);

    // Missing symbol fails clearly.
    let err = link(
        &[LinkInput {
            name: "main.o",
            bytes: &main_obj,
        }],
        &LinkConfig::default(),
    )
    .unwrap_err();
    assert!(err.contains("undefined symbol 'helper'"), "{err}");

    // Duplicate strong symbol fails clearly.
    let dup = link(
        &[
            LinkInput {
                name: "h1.o",
                bytes: &helper_obj,
            },
            LinkInput {
                name: "h2.o",
                bytes: &helper_obj,
            },
        ],
        &LinkConfig {
            layout: LinkLayout::Standalone,
            entry: String::from("helper"),
            gc_sections: true,
        },
    )
    .unwrap_err();
    assert!(dup.contains("duplicate symbol 'helper'"), "{dup}");
}

#[test]
fn links_higher_half_kernel_layout_with_signed_32s_and_bss_bounds() {
    // Higher-half kernel entry calling archive helper (PLT32), loading higher-half rodata
    // pointer via R_X86_64_32S (negative 2 GiB range), and storing __bss_start / __bss_end via
    // R_X86_64_64 while placing a COMMON symbol in .bss.
    // Code layout (29 bytes):
    //   [0..5]   call rel32 (PLT32 -> helper)
    //   [5..12]  mov rax, sign_ext_imm32 (48 c7 c0 <imm32>) -> R_X86_64_32S at off 8 -> msg
    //   [12..22] movabs rcx, imm64 (48 b9 <imm64>) -> R_X86_64_64 at off 14 -> __bss_start
    //   [22..32] movabs rdx, imm64 (48 ba <imm64>) -> R_X86_64_64 at off 24 -> __bss_end
    //   [32..34] cli; hlt
    let mut main_code = vec![0xE8, 0, 0, 0, 0];
    main_code.extend_from_slice(&[0x48, 0xC7, 0xC0, 0, 0, 0, 0]);
    main_code.extend_from_slice(&[0x48, 0xB9, 0, 0, 0, 0, 0, 0, 0, 0]);
    main_code.extend_from_slice(&[0x48, 0xBA, 0, 0, 0, 0, 0, 0, 0, 0]);
    main_code.extend_from_slice(&[0xFA, 0xF4]);
    let main_obj = build_synthetic_obj(
        &main_code,
        b"[CANDIDATE_GUEST_OK]\n\0",
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
        &[
            ("_start", 1, 3, 0, main_code.len() as u64),
            ("msg", 1, 4, 0, 22),
            ("helper", 1, 0, 0, 0),
            ("__bss_start", 1, 0, 0, 0),
            ("__bss_end", 1, 0, 0, 0),
            ("kscratch", 1, 0xfff2, 16, 256), // SHN_COMMON: 16-byte aligned, 256 bytes in .bss
        ],
        &[
            (1, 3, 4, -4), // R_X86_64_PLT32 -> helper
            (8, 2, 11, 0), // R_X86_64_32S -> msg (higher-half negative i32)
            (14, 4, 1, 0), // R_X86_64_64 -> __bss_start
            (24, 5, 1, 0), // R_X86_64_64 -> __bss_end
        ],
    );
    // Keep kscratch reachable via an R_X86_64_64 relocation in a helper object loaded from archive.
    let helper_code = [0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3]; // movabs rax, kscratch; ret
    let helper_obj = build_synthetic_obj(
        &helper_code,
        &[],
        &[],
        &[
            ("helper", 1, 3, 0, helper_code.len() as u64),
            ("kscratch", 1, 0, 0, 0),
        ],
        &[(2, 2, 1, 0)], // R_X86_64_64 -> kscratch
    );
    let lib_ar = wrap_ar(&[("helper.o", &helper_obj)]);

    let cfg = LinkConfig {
        layout: LinkLayout::Kernel,
        entry: String::from("_start"),
        gc_sections: true,
    };
    let inputs = [
        LinkInput {
            name: "kernel.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "libhelper.a",
            bytes: &lib_ar,
        },
    ];
    let out1 = link(&inputs, &cfg).expect("kernel link");
    let out2 = link(&inputs, &cfg).expect("deterministic second kernel link");
    assert_eq!(out1.elf, out2.elf, "kernel link must be deterministic");
    assert_eq!(out1.stats.entry_va, cranos_boot_info::KERNEL_VIRT_BASE);
    assert!(
        out1.stats.bss_bytes >= 256,
        "COMMON must contribute to .bss"
    );

    // Verify CranOS's candidate-kernel guest loader accepts and maps the linked ELF cleanly.
    let plan = plan_candidate_kernel(&out1.elf).expect("valid candidate kernel ELF");
    assert_eq!(plan.virt_base, cranos_boot_info::KERNEL_VIRT_BASE);
    assert_eq!(plan.entry_va, cranos_boot_info::KERNEL_VIRT_BASE);
    let mut ram = vec![0u8; plan.mem_mib << 20];
    populate_guest_memory(&plan, &out1.elf, &mut ram).expect("populate candidate guest RAM");

    // Inspect patched higher-half R_X86_64_32S and __bss_start/__bss_end in the loaded image.
    let kphys = plan.kernel_phys_gpa as usize;
    let msg_imm32 = i32::from_le_bytes(ram[kphys + 8..kphys + 12].try_into().unwrap());
    let msg_va = (msg_imm32 as i64) as u64;
    assert_eq!(
        msg_va,
        cranos_boot_info::KERNEL_VIRT_BASE + 0x1000,
        "R_X86_64_32S must sign-extend to higher-half .rodata page"
    );
    let bss_start = u64::from_le_bytes(ram[kphys + 14..kphys + 22].try_into().unwrap());
    let bss_end = u64::from_le_bytes(ram[kphys + 24..kphys + 32].try_into().unwrap());
    assert!(bss_start >= cranos_boot_info::KERNEL_VIRT_BASE + 0x2000);
    assert!(bss_end - bss_start >= 256);
}

#[test]
fn links_real_rustc_object_against_core_and_compiler_builtins_rlibs() {
    let Some((sysroot, target, rlibs)) = find_rustc_sysroot_rlibs() else {
        #[cfg(target_os = "linux")]
        panic!("expected an x86_64 ELF rustc sysroot (none/linux-gnu) on Linux");
        eprintln!(
            "skipping real rustc ELF link test: no x86_64 ELF target sysroot installed locally"
        );
        return;
    };
    let tmp = std::env::temp_dir().join(format!("cranos-elf-link-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    // 1. Link a real no_std app with str::split + mutable static.
    let src_path = tmp.join("app.rs");
    let obj_path = tmp.join("app.o");
    std::fs::write(
        &src_path,
        r#"#![no_std]
#![no_main]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
static mut COUNTER: u64 = 7;
#[unsafe(no_mangle)]
pub extern "C" fn _start(x: u64) -> u64 {
    let mut sum = x;
    for part in "alpha,beta,gamma".split(',') {
        sum = sum.wrapping_add(part.len() as u64);
    }
    unsafe {
        COUNTER = COUNTER.wrapping_add(sum);
        COUNTER
    }
}
"#,
    )
    .unwrap();

    // 2. Also link the generated CranOS interactive `buttons` program (matches CI high-address link gate).
    let buttons_src = tmp.join("buttons.rs");
    let buttons_obj = tmp.join("buttons.o");
    let buttons_prog = Program::parse(
        "Timer",
        "Start: running = true;\nPause: running = false;\nReset: running = false; ms = 0; count = 0;\nLap: count += 1;",
        "Laps",
    )
    .unwrap();
    std::fs::write(&buttons_src, buttons_prog.rust()).unwrap();

    let rlib_blobs: Vec<(String, Vec<u8>)> = rlibs
        .iter()
        .map(|p: &PathBuf| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(p).unwrap(),
            )
        })
        .collect();

    let backends: Vec<(&str, Vec<&str>)> = {
        let mut b: Vec<(&str, Vec<&str>)> = vec![("llvm", vec![])];
        if has_cranelift_backend(&sysroot) {
            b.push(("cranelift", vec!["-Z", "codegen-backend=cranelift"]));
        }
        b
    };

    let rustc = rustc_bin();
    for (backend_name, backend_flags) in &backends {
        for (label, src, obj) in [
            ("app", &src_path, &obj_path),
            ("buttons", &buttons_src, &buttons_obj),
        ] {
            let status = Command::new(&rustc)
                .args([
                    "--edition",
                    "2024",
                    "--target",
                    target,
                    "--crate-type",
                    "lib",
                    "--emit=obj",
                    "-C",
                    "panic=abort",
                    "-C",
                    "opt-level=2",
                    "-C",
                    "relocation-model=pic",
                ])
                .args(backend_flags)
                .arg(src)
                .arg("-o")
                .arg(obj)
                .status()
                .expect("run rustc");
            assert!(
                status.success(),
                "rustc ({backend_name}) failed compiling {label} for {target}"
            );
            let obj_bytes = std::fs::read(obj).unwrap();
            let mut inputs = vec![LinkInput {
                name: label,
                bytes: &obj_bytes,
            }];
            for (name, bytes) in &rlib_blobs {
                inputs.push(LinkInput { name, bytes });
            }

            let standalone = link(&inputs, &LinkConfig::default()).unwrap_or_else(|e| {
                panic!("link {label} ({backend_name}/{target}) standalone: {e}")
            });
            let parsed = worker_image(&standalone.elf).expect("standalone worker_image valid");
            assert!(parsed.entry >= 0x80_0020_0000);
            assert!(standalone.stats.sections_kept > 0);
            assert!(standalone.stats.code_bytes > 0);

            let sandbox = link(
                &inputs,
                &LinkConfig {
                    layout: LinkLayout::Sandbox,
                    entry: String::from("_start"),
                    gc_sections: true,
                },
            )
            .unwrap_or_else(|e| panic!("link {label} ({backend_name}/{target}) sandbox: {e}"));
            let sb = elf::parse(&sandbox.elf).expect("sandbox ELF valid");
            assert!(sb.entry >= 0x80_0000_1010 && sb.entry < 0x80_0001_1000);

            // Also verify higher-half LinkLayout::Kernel on real rustc output (LLVM code-model=kernel
            // emitting R_X86_64_32S, Cranelift code-model=large emitting R_X86_64_64).
            if label == "app" {
                let kobj = tmp.join(format!("kernel_{backend_name}.o"));
                let kmodel = if *backend_name == "llvm" {
                    "code-model=kernel"
                } else {
                    "code-model=large"
                };
                let kstatus = Command::new(&rustc)
                    .args([
                        "--edition",
                        "2024",
                        "--target",
                        target,
                        "--crate-type",
                        "lib",
                        "--emit=obj",
                        "-C",
                        "panic=abort",
                        "-C",
                        "opt-level=2",
                        "-C",
                        "relocation-model=static",
                        "-C",
                        kmodel,
                    ])
                    .args(backend_flags)
                    .arg(src)
                    .arg("-o")
                    .arg(&kobj)
                    .status()
                    .expect("run rustc kernel obj");
                assert!(
                    kstatus.success(),
                    "rustc ({backend_name}) failed compiling kernel obj ({kmodel})"
                );
                let kobj_bytes = std::fs::read(&kobj).unwrap();
                let mut kinputs = vec![LinkInput {
                    name: "kernel",
                    bytes: &kobj_bytes,
                }];
                for (name, bytes) in &rlib_blobs {
                    kinputs.push(LinkInput { name, bytes });
                }
                let kernel_out = link(
                    &kinputs,
                    &LinkConfig {
                        layout: LinkLayout::Kernel,
                        entry: String::from("_start"),
                        gc_sections: true,
                    },
                )
                .unwrap_or_else(|e| panic!("link kernel ({backend_name}/{kmodel}): {e}"));
                let plan = plan_candidate_kernel(&kernel_out.elf).expect("valid candidate kernel");
                assert!(plan.entry_va >= cranos_boot_info::KERNEL_VIRT_BASE);
            }
            eprintln!(
                "linked {label} ({backend_name}/{target}): standalone={}B (code={}B, ro={}B, data={}B, got={}, ar={}) sandbox={}B",
                standalone.elf.len(),
                standalone.stats.code_bytes,
                standalone.stats.rodata_bytes,
                standalone.stats.data_bytes,
                standalone.stats.got_entries,
                standalone.stats.archive_members_loaded,
                sandbox.elf.len(),
            );
        }
    }

    let _ = std::fs::remove_dir_all(Path::new(&tmp));
}

type ArMemberSpec<'a> = (&'a str, u64, u32, u32, u32, &'a [u8]);

fn wrap_ar_with_metadata(
    members: &[ArMemberSpec<'_>],
    include_symtab: bool,
    rmeta_bytes: Option<&[u8]>,
) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    let push_entry = |out: &mut Vec<u8>,
                      raw_name: &str,
                      mtime: u64,
                      uid: u32,
                      gid: u32,
                      mode: u32,
                      data: &[u8]| {
        let mut hdr = [b' '; 60];
        let nb = raw_name.as_bytes();
        hdr[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
        let mt = format!("{mtime}");
        hdr[16..16 + mt.len().min(12)].copy_from_slice(&mt.as_bytes()[..mt.len().min(12)]);
        let u = format!("{uid}");
        hdr[28..28 + u.len().min(6)].copy_from_slice(&u.as_bytes()[..u.len().min(6)]);
        let g = format!("{gid}");
        hdr[34..34 + g.len().min(6)].copy_from_slice(&g.as_bytes()[..g.len().min(6)]);
        let m = format!("{mode:o}");
        hdr[40..40 + m.len().min(8)].copy_from_slice(&m.as_bytes()[..m.len().min(8)]);
        let sz = format!("{}", data.len());
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58..60].copy_from_slice(b"`\n");
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() & 1 != 0 {
            out.push(b'\n');
        }
    };
    if include_symtab {
        push_entry(&mut ar, "/", 1_700_000_000, 0, 0, 0o100644, &[0, 0, 0, 0]);
    }
    if let Some(rmeta) = rmeta_bytes {
        push_entry(
            &mut ar,
            "lib.rmeta/",
            1_799_999_999,
            999,
            999,
            0o100644,
            rmeta,
        );
    }
    for &(name, mtime, uid, gid, mode, data) in members {
        let tag = format!("{name}/");
        push_entry(&mut ar, &tag, mtime, uid, gid, mode, data);
    }
    ar
}

#[test]
fn repeated_clean_links_produce_identical_sha256_despite_archive_metadata_and_order_drift() {
    // Entry object calls alpha() then beta(), loads local .rodata via GOTPCREL, and shares COMMON.
    let main_code = [
        0xE8, 0, 0, 0, 0, // call alpha (PLT32 @ 1)
        0xE8, 0, 0, 0, 0, // call beta  (PLT32 @ 6)
        0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + disp32] (GOTPCREL @ 13 -> .Lbanner)
        0xC3,
    ];
    let main_obj = build_synthetic_obj(
        &main_code,
        b"CRANOS_DETERMINISTIC_LINK\0",
        &[0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4],
        &[
            (".Lbanner", 0, 4, 0, 26),
            ("_start", 1, 3, 0, main_code.len() as u64),
            ("alpha", 1, 0, 0, 0),
            ("beta", 1, 0, 0, 0),
            ("shared_bss", 1, 0xfff2, 16, 128),
        ],
        &[
            (1, 3, 4, -4),  // PLT32 -> alpha
            (6, 4, 4, -4),  // PLT32 -> beta
            (13, 1, 9, -4), // GOTPCREL -> .Lbanner
        ],
    );
    let alpha_obj = build_synthetic_obj(
        &[0xB8, 10, 0, 0, 0, 0xC3],
        b"ALPHA\0",
        &[],
        &[("alpha", 1, 3, 0, 6)],
        &[],
    );
    let beta_obj = build_synthetic_obj(
        &[0xB8, 32, 0, 0, 0, 0xC3],
        b"BETA\0",
        &[9, 8, 7, 6],
        &[("beta", 1, 3, 0, 6)],
        &[],
    );
    let dead_obj = build_synthetic_obj(
        &[0x90; 512],
        b"DEAD_MEMBER_MUST_BE_SKIPPED\0",
        &[],
        &[("unused_symbol", 1, 3, 0, 512)],
        &[],
    );

    // Five clean link builds with varying ar timestamps, uid/gid/mode, member ordering,
    // symbol tables, and non-ELF lib.rmeta payloads must all yield byte-identical ELF SHA-256s.
    let archives = [
        wrap_ar_with_metadata(
            &[
                ("dead.o", 0, 0, 0, 0o100644, &dead_obj),
                ("alpha.o", 0, 0, 0, 0o100644, &alpha_obj),
                ("beta.o", 0, 0, 0, 0o100644, &beta_obj),
            ],
            false,
            None,
        ),
        wrap_ar_with_metadata(
            &[
                ("beta.o", 1_700_000_001, 1000, 1000, 0o100755, &beta_obj),
                ("dead.o", 1_700_000_002, 501, 20, 0o100600, &dead_obj),
                ("alpha.o", 1_700_000_003, 1000, 1000, 0o100644, &alpha_obj),
            ],
            true,
            Some(b"RMETA_BUILD_1_TIMESTAMP_1700000001"),
        ),
        wrap_ar_with_metadata(
            &[
                ("alpha.o", 1_799_999_999, 0, 0, 0o100644, &alpha_obj),
                ("beta.o", 1_799_999_998, 42, 42, 0o100644, &beta_obj),
                ("dead.o", 1_799_999_997, 7, 7, 0o100644, &dead_obj),
            ],
            true,
            Some(b"RMETA_BUILD_2_DIFFERENT_HOST_AND_CLOCK_999999"),
        ),
    ];

    for layout in [
        LinkLayout::Standalone,
        LinkLayout::Kernel,
        LinkLayout::Sandbox,
    ] {
        let cfg = LinkConfig {
            layout,
            entry: String::from("_start"),
            gc_sections: true,
        };
        let mut baseline_elf: Option<Vec<u8>> = None;
        let mut baseline_sha: Option<[u8; 32]> = None;

        for (run_idx, archive) in archives.iter().enumerate() {
            let inputs = [
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "libdeps.rlib",
                    bytes: archive,
                },
            ];
            let out = link(&inputs, &cfg)
                .unwrap_or_else(|e| panic!("layout {layout:?} run {run_idx} failed: {e}"));

            // Verify internal SHA-256 matches independent Sha256::digest over exact output bytes.
            let independent: [u8; 32] = Sha256::digest(&out.elf).into();
            assert_eq!(out.sha256(), independent);
            assert_eq!(out.sha256_hex(), format!("{:x}", Sha256::digest(&out.elf)));
            assert_eq!(out.stats.output_bytes, out.elf.len());

            // Verify archive budget accounting: only alpha.o + beta.o loaded, dead.o skipped.
            assert_eq!(out.stats.archive_members_loaded, 2);
            assert_eq!(out.stats.input_archive_bytes, archive.len());
            assert_eq!(
                out.stats.loaded_member_bytes,
                alpha_obj.len() + beta_obj.len()
            );
            assert_eq!(out.stats.skipped_member_bytes, dead_obj.len());

            match (&baseline_elf, &baseline_sha) {
                (None, None) => {
                    baseline_elf = Some(out.elf.clone());
                    baseline_sha = Some(out.sha256());
                }
                (Some(prev_elf), Some(prev_sha)) => {
                    assert_eq!(
                        &out.elf, prev_elf,
                        "layout {layout:?} run {run_idx} diverged from baseline ELF"
                    );
                    assert_eq!(
                        out.sha256(),
                        *prev_sha,
                        "layout {layout:?} run {run_idx} SHA-256 diverged"
                    );
                }
                _ => unreachable!(),
            }

            // Budget enforcement: exact size succeeds; 1 byte tighter fails closed before output.
            let exact = link_within_budget(&inputs, &cfg, out.elf.len()).unwrap();
            assert_eq!(exact.sha256(), out.sha256());
            let err = link_within_budget(&inputs, &cfg, out.elf.len() - 1).unwrap_err();
            assert!(err.contains("exceeds output budget"), "{err}");
        }
    }
}
