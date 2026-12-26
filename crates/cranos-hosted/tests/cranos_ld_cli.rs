use cranos_runtime::elf;
use cranos_runtime::elf_archive::{ArchiveWriteMember, write_gnu_archive, write_gnu_archive_64};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const R_X86_64_PLT32: u32 = 4;
const STB_GLOBAL: u8 = 1;

fn build_obj(
    text: &[u8],
    syms: &[(&str, u8, u16, u64, u64)],
    text_relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let add_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
        let off = buf.len() as u32;
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        off
    };
    let sh_shstrtab = add_str(&mut shstrtab, ".shstrtab");
    let sh_strtab = add_str(&mut shstrtab, ".strtab");
    let sh_text = add_str(&mut shstrtab, ".text");
    let sh_symtab = add_str(&mut shstrtab, ".symtab");
    let sh_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for &(name, bind, shndx, val, size) in syms {
        let n_off = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&n_off.to_le_bytes());
        ent[4] = (bind << 4) | 2;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&val.to_le_bytes());
        ent[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut rela_bytes = Vec::new();
    for &(off, sym_idx, r_type, addend) in text_relas {
        rela_bytes.extend_from_slice(&off.to_le_bytes());
        let info = ((sym_idx as u64) << 32) | (r_type as u64);
        rela_bytes.extend_from_slice(&info.to_le_bytes());
        rela_bytes.extend_from_slice(&addend.to_le_bytes());
    }

    let mut out = vec![0u8; 64];
    let push_sec = |buf: &mut Vec<u8>, payload: &[u8]| -> (u64, u64) {
        while buf.len() & 7 != 0 {
            buf.push(0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(payload);
        (off, payload.len() as u64)
    };
    let (shstr_off, shstr_sz) = push_sec(&mut out, &shstrtab);
    let (str_off, str_sz) = push_sec(&mut out, &strtab);
    let (text_off, text_sz) = push_sec(&mut out, text);
    let (sym_off, sym_sz) = push_sec(&mut out, &symtab);
    let (rela_off, rela_sz) = push_sec(&mut out, &rela_bytes);

    while out.len() & 7 != 0 {
        out.push(0);
    }
    let shoff = out.len() as u64;

    let mut push_shdr = |name: u32,
                         sh_type: u32,
                         flags: u64,
                         offset: u64,
                         size: u64,
                         link: u32,
                         info: u32,
                         align: u64,
                         entsize: u64| {
        let mut h = [0u8; 64];
        h[0..4].copy_from_slice(&name.to_le_bytes());
        h[4..8].copy_from_slice(&sh_type.to_le_bytes());
        h[8..16].copy_from_slice(&flags.to_le_bytes());
        h[24..32].copy_from_slice(&offset.to_le_bytes());
        h[32..40].copy_from_slice(&size.to_le_bytes());
        h[40..44].copy_from_slice(&link.to_le_bytes());
        h[44..48].copy_from_slice(&info.to_le_bytes());
        h[48..56].copy_from_slice(&align.to_le_bytes());
        h[56..64].copy_from_slice(&entsize.to_le_bytes());
        out.extend_from_slice(&h);
    };

    push_shdr(0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(sh_shstrtab, 3, 0, shstr_off, shstr_sz, 0, 0, 1, 0);
    push_shdr(sh_strtab, 3, 0, str_off, str_sz, 0, 0, 1, 0);
    push_shdr(sh_text, 1, 0x6, text_off, text_sz, 0, 0, 16, 0);
    push_shdr(sh_symtab, 2, 0, sym_off, sym_sz, 2, 1, 8, 24);
    push_shdr(sh_rela, 4, 0, rela_off, rela_sz, 4, 3, 8, 24);

    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes());
    out[18..20].copy_from_slice(&62u16.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&6u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn unique_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cranos_ld_cli_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cranos_ld_cli_supports_start_end_group_rustc_flags_and_rejects_malformed_groups() {
    let dir = unique_test_dir("groups");
    let main_path = dir.join("main.o");
    let lib_a_path = dir.join("liba.rlib");
    let lib_b_path = dir.join("libb.a");
    let out1_path = dir.join("out1.elf");
    let out2_path = dir.join("out2.elf");
    let out3_path = dir.join("out3.elf");

    let main_obj = build_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        &[
            ("_start", STB_GLOBAL, 3, 0, 6),
            ("a_fn", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let a_fn = build_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        &[("a_fn", STB_GLOBAL, 3, 0, 6), ("b_fn", STB_GLOBAL, 0, 0, 0)],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let a_leaf = build_obj(
        &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
        &[("a_leaf", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let b_fn = build_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        &[
            ("b_fn", STB_GLOBAL, 3, 0, 6),
            ("a_leaf", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );

    let lib_a = write_gnu_archive_64(&[
        ArchiveWriteMember {
            name: "lib.rmeta",
            data: b"RMETA_CLI_TEST",
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "crate_a-cgu.0.rcgu.o",
            data: &a_fn,
            defined_symbols: &["a_fn"],
        },
        ArchiveWriteMember {
            name: "crate_a-cgu.1.rcgu.o",
            data: &a_leaf,
            defined_symbols: &["a_leaf"],
        },
    ])
    .expect("write liba.rlib");
    let lib_b = write_gnu_archive(&[ArchiveWriteMember {
        name: "b_fn.o",
        data: &b_fn,
        defined_symbols: &["b_fn"],
    }])
    .expect("write libb.a");

    fs::write(&main_path, &main_obj).unwrap();
    fs::write(&lib_a_path, &lib_a).unwrap();
    fs::write(&lib_b_path, &lib_b).unwrap();

    let bin = env!("CARGO_BIN_EXE_cranos_ld");

    // 1. `--start-group ... --end-group` with long flags.
    let run1 = Command::new(bin)
        .args([
            "--layout=standalone",
            "--gc-sections",
            "-o",
            out1_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "--start-group",
            lib_a_path.to_str().unwrap(),
            lib_b_path.to_str().unwrap(),
            "--end-group",
        ])
        .output()
        .expect("run cranos_ld #1");
    assert!(
        run1.status.success(),
        "run1 failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let stdout1 = String::from_utf8_lossy(&run1.stdout);
    assert!(
        stdout1.contains("CRANOS_LD_OK") && stdout1.contains("ar=3"),
        "unexpected stdout1: {stdout1}"
    );

    // 2. Short `-(` ... `-)` in reversed archive order + `rustc -C linker=cranos-ld` style flags.
    let run2 = Command::new(bin)
        .args([
            "-flavor",
            "gnu",
            "-Bstatic",
            "-nostdlib",
            "--gc-sections",
            "--eh-frame-hdr",
            "--as-needed",
            "-z",
            "noexecstack",
            "-z",
            "relro",
            "-znow",
            "-L",
            dir.to_str().unwrap(),
            &format!("--output={}", out2_path.to_str().unwrap()),
            main_path.to_str().unwrap(),
            "-(",
            lib_b_path.to_str().unwrap(),
            lib_a_path.to_str().unwrap(),
            "-)",
        ])
        .output()
        .expect("run cranos_ld #2");
    assert!(
        run2.status.success(),
        "run2 failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );

    // 3. Attached `-o<path>` form.
    let run3 = Command::new(bin)
        .args([
            &format!("-o{}", out3_path.to_str().unwrap()),
            main_path.to_str().unwrap(),
            "--start-group",
            lib_a_path.to_str().unwrap(),
            lib_b_path.to_str().unwrap(),
            "--end-group",
        ])
        .output()
        .expect("run cranos_ld #3");
    assert!(
        run3.status.success(),
        "run3 failed: {}",
        String::from_utf8_lossy(&run3.stderr)
    );

    let elf1 = fs::read(&out1_path).unwrap();
    let elf2 = fs::read(&out2_path).unwrap();
    let elf3 = fs::read(&out3_path).unwrap();
    assert_eq!(elf1, elf2, "reversed --start-group must be bit-identical");
    assert_eq!(elf1, elf3, "-o<path> form must be bit-identical");
    let _ = elf::parse(&elf1).expect("linked binary must be valid ELF64");

    // 4. Fail-closed CLI rejections.
    let bad_cases: [(&str, &[&str]); 6] = [
        (
            "unclosed --start-group",
            &[
                "-o",
                out1_path.to_str().unwrap(),
                "--start-group",
                main_path.to_str().unwrap(),
            ],
        ),
        (
            "unmatched --end-group",
            &[
                "-o",
                out1_path.to_str().unwrap(),
                main_path.to_str().unwrap(),
                "--end-group",
            ],
        ),
        (
            "nested --start-group",
            &[
                "-o",
                out1_path.to_str().unwrap(),
                "--start-group",
                "-(",
                main_path.to_str().unwrap(),
                "-)",
                "--end-group",
            ],
        ),
        (
            "-z execstack",
            &[
                "-z",
                "execstack",
                "-o",
                out1_path.to_str().unwrap(),
                main_path.to_str().unwrap(),
            ],
        ),
        (
            "dynamic/shared",
            &[
                "-shared",
                "-o",
                out1_path.to_str().unwrap(),
                main_path.to_str().unwrap(),
            ],
        ),
        (
            "unknown flag",
            &[
                "--totally-bogus",
                "-o",
                out1_path.to_str().unwrap(),
                main_path.to_str().unwrap(),
            ],
        ),
    ];

    for (expected_msg, cli) in bad_cases {
        let out = Command::new(bin).args(cli).output().expect("run bad cli");
        assert!(
            !out.status.success(),
            "expected failure for case '{expected_msg}'"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_msg),
            "expected stderr containing '{expected_msg}', got: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
