use cranos_runtime::elf;
use cranos_runtime::elf_archive::{
    ARCHIVE_MAGIC, Archive, ArchiveWriteMember, MemberKind, SymbolTableFormat, THIN_ARCHIVE_MAGIC,
    write_gnu_archive, write_gnu_archive_64,
};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link};
use cranos_runtime::kernel_guest;
use cranos_runtime::worker;

const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;

fn build_elf64_obj(
    text: &[u8],
    rodata: &[u8],
    data: &[u8],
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
    let sh_rodata = add_str(&mut shstrtab, ".rodata");
    let sh_data = add_str(&mut shstrtab, ".data");
    let sh_symtab = add_str(&mut shstrtab, ".symtab");
    let sh_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    let mut first_global = 1u32;
    for &(name, bind, shndx, val, size) in syms {
        let n_off = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&n_off.to_le_bytes());
        ent[4] = (bind << 4) | 2;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&val.to_le_bytes());
        ent[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&ent);
        if bind == STB_LOCAL {
            first_global += 1;
        }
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
    let (ro_off, ro_sz) = push_sec(&mut out, rodata);
    let (data_off, data_sz) = push_sec(&mut out, data);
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
    push_shdr(sh_rodata, 1, 0x2, ro_off, ro_sz, 0, 0, 8, 0);
    push_shdr(sh_data, 1, 0x3, data_off, data_sz, 0, 0, 8, 0);
    push_shdr(sh_symtab, 2, 0, sym_off, sym_sz, 2, first_global, 8, 24);
    push_shdr(sh_rela, 4, 0, rela_off, rela_sz, 6, 3, 8, 24);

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
    out[60..62].copy_from_slice(&8u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn push_raw_ar_member(out: &mut Vec<u8>, raw_name: &str, payload: &[u8]) {
    let mut hdr = [b' '; 60];
    let nb = raw_name.as_bytes();
    hdr[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
    hdr[16] = b'0';
    hdr[28] = b'0';
    hdr[34] = b'0';
    hdr[40..46].copy_from_slice(b"100644");
    let sz = format!("{}", payload.len());
    hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
    hdr[58..60].copy_from_slice(b"`\n");
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    if payload.len() & 1 != 0 {
        out.push(b'\n');
    }
}

fn build_bsd_archive(
    use_64bit: bool,
    members: &[(&str, &[u8])],
    sym_entries: &[(&str, usize)],
) -> Vec<u8> {
    let symtab_name: &[u8] = if use_64bit {
        b"__.SYMDEF_64 SORTED\0"
    } else {
        b"__.SYMDEF SORTED\0\0\0\0"
    };
    let mut strtab = Vec::new();
    let mut str_offsets = Vec::with_capacity(sym_entries.len());
    for &(sym, _) in sym_entries {
        str_offsets.push(strtab.len());
        strtab.extend_from_slice(sym.as_bytes());
        strtab.push(0);
    }
    while strtab.len() & 7 != 0 {
        strtab.push(0);
    }

    let word = if use_64bit { 8usize } else { 4usize };
    let symtab_body_len = word + sym_entries.len() * (word * 2) + word + strtab.len();
    let symtab_total_payload = symtab_name.len() + symtab_body_len;

    let mut cur_offset =
        ARCHIVE_MAGIC.len() + 60 + symtab_total_payload + (symtab_total_payload & 1);
    let mut member_offsets = Vec::with_capacity(members.len());
    for &(name, data) in members {
        member_offsets.push(cur_offset as u64);
        let padded_name_len = (name.len() + 4) & !3;
        let payload_len = padded_name_len + data.len();
        cur_offset += 60 + payload_len + (payload_len & 1);
    }

    let mut symtab_payload = Vec::with_capacity(symtab_total_payload);
    symtab_payload.extend_from_slice(symtab_name);
    if use_64bit {
        symtab_payload.extend_from_slice(&((sym_entries.len() * 16) as u64).to_le_bytes());
        for (i, &(_, m_idx)) in sym_entries.iter().enumerate() {
            symtab_payload.extend_from_slice(&(str_offsets[i] as u64).to_le_bytes());
            symtab_payload.extend_from_slice(&member_offsets[m_idx].to_le_bytes());
        }
        symtab_payload.extend_from_slice(&(strtab.len() as u64).to_le_bytes());
    } else {
        symtab_payload.extend_from_slice(&((sym_entries.len() * 8) as u32).to_le_bytes());
        for (i, &(_, m_idx)) in sym_entries.iter().enumerate() {
            symtab_payload.extend_from_slice(&(str_offsets[i] as u32).to_le_bytes());
            symtab_payload.extend_from_slice(&(member_offsets[m_idx] as u32).to_le_bytes());
        }
        symtab_payload.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
    }
    symtab_payload.extend_from_slice(&strtab);

    let mut ar = ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(
        &mut ar,
        &format!("#1/{}", symtab_name.len()),
        &symtab_payload,
    );

    for &(name, data) in members {
        let mut padded_name = name.as_bytes().to_vec();
        padded_name.push(0);
        while padded_name.len() & 3 != 0 {
            padded_name.push(0);
        }
        let mut payload = Vec::with_capacity(padded_name.len() + data.len());
        payload.extend_from_slice(&padded_name);
        payload.extend_from_slice(data);
        push_raw_ar_member(&mut ar, &format!("#1/{}", padded_name.len()), &payload);
    }

    ar
}

fn build_no_symtab_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = ARCHIVE_MAGIC.to_vec();
    for &(name, data) in members {
        push_raw_ar_member(&mut ar, &format!("{name}/"), data);
    }
    ar
}

#[test]
fn sym64_gnu32_bsd32_bsd64_and_header_only_archives_link_to_identical_sha256() {
    let main_code = [
        0xE8, 0, 0, 0, 0, // call helper_a
        0xE8, 0, 0, 0, 0, // call helper_b
        0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + disp32] -> .Ltag
        0xC3,
    ];
    let main_obj = build_elf64_obj(
        &main_code,
        b"SYM64_UNIFIED_LINK_OK\0",
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[
            (".Ltag", STB_LOCAL, 4, 0, 22),
            ("_start", STB_GLOBAL, 3, 0, main_code.len() as u64),
            ("helper_a", STB_GLOBAL, 0, 0, 0),
            ("helper_b", STB_GLOBAL, 0, 0, 0),
        ],
        &[
            (1, 3, R_X86_64_PLT32, -4),
            (6, 4, R_X86_64_PLT32, -4),
            (13, 1, R_X86_64_GOTPCREL, -4),
        ],
    );
    let helper_a_obj = build_elf64_obj(
        &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
        b"HELPER_A\0",
        &[],
        &[("helper_a", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let helper_b_obj = build_elf64_obj(
        &[0xB8, 0x10, 0x00, 0x00, 0x00, 0xC3],
        b"HELPER_B\0",
        &[0xAA, 0xBB, 0xCC, 0xDD],
        &[("helper_b", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let dead_obj = build_elf64_obj(
        &[0x90; 1024],
        b"DEAD_SHOULD_NOT_BE_EXTRACTED\0",
        &[],
        &[("never_referenced", STB_GLOBAL, 3, 0, 1024)],
        &[],
    );

    let write_members = [
        ArchiveWriteMember {
            name: "dead.o",
            data: &dead_obj,
            defined_symbols: &["never_referenced"],
        },
        ArchiveWriteMember {
            name: "helper_a.o",
            data: &helper_a_obj,
            defined_symbols: &["helper_a"],
        },
        ArchiveWriteMember {
            name: "helper_b.o",
            data: &helper_b_obj,
            defined_symbols: &["helper_b"],
        },
    ];
    let ar_gnu32 = write_gnu_archive(&write_members).expect("write GNU / archive");
    let ar_sym64 = write_gnu_archive_64(&write_members).expect("write GNU /SYM64/ archive");
    let ar_bsd32 = build_bsd_archive(
        false,
        &[
            ("dead.o", &dead_obj),
            ("helper_a.o", &helper_a_obj),
            ("helper_b.o", &helper_b_obj),
        ],
        &[("helper_a", 1), ("helper_b", 2), ("never_referenced", 0)],
    );
    let ar_bsd64 = build_bsd_archive(
        true,
        &[
            ("dead.o", &dead_obj),
            ("helper_a.o", &helper_a_obj),
            ("helper_b.o", &helper_b_obj),
        ],
        &[("helper_a", 1), ("helper_b", 2), ("never_referenced", 0)],
    );
    let ar_plain = build_no_symtab_archive(&[
        ("dead.o", &dead_obj),
        ("helper_a.o", &helper_a_obj),
        ("helper_b.o", &helper_b_obj),
    ]);

    assert_eq!(
        Archive::parse(&ar_gnu32).unwrap().symbol_table_format(),
        SymbolTableFormat::Gnu32
    );
    assert_eq!(
        Archive::parse(&ar_sym64).unwrap().symbol_table_format(),
        SymbolTableFormat::Gnu64
    );
    assert_eq!(
        Archive::parse(&ar_bsd32).unwrap().symbol_table_format(),
        SymbolTableFormat::Bsd32
    );
    assert_eq!(
        Archive::parse(&ar_bsd64).unwrap().symbol_table_format(),
        SymbolTableFormat::Bsd64
    );
    assert_eq!(
        Archive::parse(&ar_plain).unwrap().symbol_table_format(),
        SymbolTableFormat::None
    );

    let variants: [(&str, &[u8]); 5] = [
        ("gnu32.a", &ar_gnu32),
        ("sym64.a", &ar_sym64),
        ("bsd32.a", &ar_bsd32),
        ("bsd64.a", &ar_bsd64),
        ("plain.a", &ar_plain),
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
        let mut expected_sha: Option<[u8; 32]> = None;
        for (label, bytes) in variants {
            let out = link(
                &[
                    LinkInput {
                        name: "main.o",
                        bytes: &main_obj,
                    },
                    LinkInput { name: label, bytes },
                ],
                &cfg,
            )
            .unwrap_or_else(|e| panic!("link failed for {label} ({layout:?}): {e}"));

            assert_eq!(
                out.stats.archive_members_loaded, 2,
                "{label} must extract only helper_a.o + helper_b.o"
            );
            let _ = elf::parse(&out.elf).expect("valid linked ELF64");
            match layout {
                LinkLayout::Standalone => {
                    let _ = worker::worker_image(&out.elf).expect("valid standalone worker ELF");
                }
                LinkLayout::Kernel => {
                    let _ =
                        kernel_guest::plan_candidate_kernel(&out.elf).expect("valid kernel ELF");
                }
                LinkLayout::Sandbox => {}
            }
            if let Some(prev) = expected_sha {
                assert_eq!(
                    out.stats.output_sha256, prev,
                    "{label} diverged from baseline SHA-256 on {layout:?}"
                );
            } else {
                expected_sha = Some(out.stats.output_sha256);
            }
        }
    }
}

#[test]
fn rust_rlib_with_rmeta_foreign_elf_long_cgu_names_and_odd_padding_links_cleanly() {
    let main_code = [0xE8, 0, 0, 0, 0, 0xC3]; // call rlib_add; ret
    let main_obj = build_elf64_obj(
        &main_code,
        b"RLIB_MAIN\0",
        &[],
        &[
            ("_start", STB_GLOBAL, 3, 0, main_code.len() as u64),
            ("rlib_add", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let cgu0_code = [0xE8, 0, 0, 0, 0, 0x83, 0xC0, 0x01, 0xC3]; // call rlib_scale; add eax, 1; ret
    let cgu0_obj = build_elf64_obj(
        &cgu0_code,
        b"CGU0\0",
        &[],
        &[
            ("rlib_add", STB_GLOBAL, 3, 0, cgu0_code.len() as u64),
            ("rlib_scale", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let cgu1_obj = build_elf64_obj(
        &[0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3],
        b"CGU1\0",
        &[],
        &[("rlib_scale", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let dead_cgu_obj = build_elf64_obj(
        &[0xCC; 768],
        b"DEAD_CGU\0",
        &[],
        &[("dead_cgu_fn", STB_GLOBAL, 3, 0, 768)],
        &[],
    );

    // Valid little-endian ELF64 AArch64 header (`e_machine = 183`) to verify foreign ELF skipping.
    let mut foreign_arm64 = vec![0u8; 64];
    foreign_arm64[0..4].copy_from_slice(b"\x7fELF");
    foreign_arm64[4] = 2;
    foreign_arm64[5] = 1;
    foreign_arm64[6] = 1;
    foreign_arm64[16..18].copy_from_slice(&1u16.to_le_bytes());
    foreign_arm64[18..20].copy_from_slice(&183u16.to_le_bytes());

    let rmeta_odd = b"rust\x00\x00\x00\x09RMETA_ODD_LEN_PAYLOAD!!";
    assert_eq!(rmeta_odd.len() & 1, 1);

    let rlib_members = [
        ArchiveWriteMember {
            name: "lib.rmeta",
            data: rmeta_odd,
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "notes_odd_len.txt",
            data: b"odd",
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "foreign_aarch64_object_member.o",
            data: &foreign_arm64,
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "core-5f9a8b7c6d5e4f3a.core.12345678-cgu.0.rcgu.o",
            data: &cgu0_obj,
            defined_symbols: &["rlib_add"],
        },
        ArchiveWriteMember {
            name: "core-5f9a8b7c6d5e4f3a.core.12345678-cgu.1.rcgu.o",
            data: &cgu1_obj,
            defined_symbols: &["rlib_scale"],
        },
        ArchiveWriteMember {
            name: "core-5f9a8b7c6d5e4f3a.core.12345678-cgu.2.rcgu.o",
            data: &dead_cgu_obj,
            defined_symbols: &["dead_cgu_fn"],
        },
    ];

    let rlib32 = write_gnu_archive(&rlib_members).expect("write 32-bit rlib");
    let rlib64 = write_gnu_archive_64(&rlib_members).expect("write 64-bit rlib");

    let parsed = Archive::parse(&rlib64).expect("parse 64-bit rlib");
    assert_eq!(parsed.rust_metadata(), Some(rmeta_odd.as_slice()));
    assert_eq!(
        parsed
            .find_member_by_name("foreign_aarch64_object_member.o")
            .unwrap()
            .kind,
        MemberKind::ElfOtherObject
    );

    let cfg = LinkConfig::default();
    let out32 = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "libcore-5f9a8b7c6d5e4f3a.rlib",
                bytes: &rlib32,
            },
        ],
        &cfg,
    )
    .expect("link against 32-bit rlib");
    let out64 = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "libcore-5f9a8b7c6d5e4f3a.rlib",
                bytes: &rlib64,
            },
        ],
        &cfg,
    )
    .expect("link against 64-bit rlib");

    assert_eq!(out32.stats.archive_members_loaded, 2);
    assert_eq!(out64.stats.archive_members_loaded, 2);
    assert_eq!(out32.stats.output_sha256, out64.stats.output_sha256);
    assert!(!out64.elf.windows(8).any(|w| w == b"DEAD_CGU"));
    assert!(!out64.elf.windows(10).any(|w| w == b"RMETA_ODD_"));
}

#[test]
fn bsd_sorted_symtab_duplicate_symbol_resolves_deterministically_to_lowest_member_offset() {
    let main_code = [0xE8, 0, 0, 0, 0, 0xC3];
    let main_obj = build_elf64_obj(
        &main_code,
        b"DUP_MAIN\0",
        &[],
        &[
            ("_start", STB_GLOBAL, 3, 0, main_code.len() as u64),
            ("dup_fn", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let first_winner = build_elf64_obj(
        &[0xB8, 0x11, 0x00, 0x00, 0x00, 0xC3],
        b"WINNER_FIRST\0",
        &[],
        &[("dup_fn", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let second_loser = build_elf64_obj(
        &[0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3],
        b"LOSER_SECOND\0",
        &[],
        &[("dup_fn", STB_GLOBAL, 3, 0, 6)],
        &[],
    );

    // Intentionally list the higher-offset member (index 1) BEFORE lower-offset member (index 0)
    // in `__.SYMDEF SORTED`, plus a duplicate entry for index 0.
    let bsd_ar = build_bsd_archive(
        false,
        &[
            ("first_winner_long_member_name.o", &first_winner),
            ("second_loser_long_member_name.o", &second_loser),
        ],
        &[("dup_fn", 1), ("dup_fn", 0), ("dup_fn", 0)],
    );
    let gnu_ar = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "first_winner_long_member_name.o",
            data: &first_winner,
            defined_symbols: &["dup_fn"],
        },
        ArchiveWriteMember {
            name: "second_loser_long_member_name.o",
            data: &second_loser,
            defined_symbols: &["dup_fn"],
        },
    ])
    .expect("write GNU archive");

    let cfg = LinkConfig::default();
    let out_bsd = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "libdup_bsd.a",
                bytes: &bsd_ar,
            },
        ],
        &cfg,
    )
    .expect("link BSD sorted dup archive");
    let out_gnu = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "libdup_gnu.a",
                bytes: &gnu_ar,
            },
        ],
        &cfg,
    )
    .expect("link GNU dup archive");

    assert_eq!(out_bsd.stats.archive_members_loaded, 1);
    assert_eq!(out_bsd.stats.output_sha256, out_gnu.stats.output_sha256);
    assert!(
        out_bsd
            .elf
            .windows(6)
            .any(|w| w == [0xB8, 0x11, 0x00, 0x00, 0x00, 0xC3])
    );
    assert!(
        !out_bsd
            .elf
            .windows(6)
            .any(|w| w == [0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3])
    );
}

#[test]
fn circular_archive_dependencies_resolve_to_identical_deterministic_sha256_in_any_order() {
    // Dependency cycle: main -> a_entry (libA) -> b_mid (libB) -> c_hop (libC) -> a_leaf (libA).
    let main_obj = build_elf64_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        b"CYCLE_MAIN\0",
        &[],
        &[
            ("_start", STB_GLOBAL, 3, 0, 6),
            ("a_entry", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let a_entry = build_elf64_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        b"A_ENTRY\0",
        &[],
        &[
            ("a_entry", STB_GLOBAL, 3, 0, 6),
            ("b_mid", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let b_mid = build_elf64_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        b"B_MID\0",
        &[],
        &[
            ("b_mid", STB_GLOBAL, 3, 0, 6),
            ("c_hop", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let c_hop = build_elf64_obj(
        &[0xE8, 0, 0, 0, 0, 0xC3],
        b"C_HOP\0",
        &[],
        &[
            ("c_hop", STB_GLOBAL, 3, 0, 6),
            ("a_leaf", STB_GLOBAL, 0, 0, 0),
        ],
        &[(1, 2, R_X86_64_PLT32, -4)],
    );
    let a_leaf = build_elf64_obj(
        &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
        b"A_LEAF\0",
        &[],
        &[("a_leaf", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let dead_a = build_elf64_obj(
        &[0x90; 512],
        b"DEAD_A\0",
        &[],
        &[("dead_a", STB_GLOBAL, 3, 0, 512)],
        &[],
    );
    let dead_b = build_elf64_obj(
        &[0x90; 512],
        b"DEAD_B\0",
        &[],
        &[("dead_b", STB_GLOBAL, 3, 0, 512)],
        &[],
    );
    let dead_c = build_elf64_obj(
        &[0x90; 512],
        b"DEAD_C\0",
        &[],
        &[("dead_c", STB_GLOBAL, 3, 0, 512)],
        &[],
    );

    let lib_a = write_gnu_archive_64(&[
        ArchiveWriteMember {
            name: "dead_a.o",
            data: &dead_a,
            defined_symbols: &["dead_a"],
        },
        ArchiveWriteMember {
            name: "a_entry.o",
            data: &a_entry,
            defined_symbols: &["a_entry"],
        },
        ArchiveWriteMember {
            name: "a_leaf.o",
            data: &a_leaf,
            defined_symbols: &["a_leaf"],
        },
    ])
    .expect("write libA");
    let lib_b = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "dead_b.o",
            data: &dead_b,
            defined_symbols: &["dead_b"],
        },
        ArchiveWriteMember {
            name: "b_mid.o",
            data: &b_mid,
            defined_symbols: &["b_mid"],
        },
    ])
    .expect("write libB");
    let lib_c = build_bsd_archive(
        false,
        &[("dead_c.o", &dead_c), ("c_hop.o", &c_hop)],
        &[("c_hop", 1), ("dead_c", 0)],
    );

    let permutations: [[(&str, &[u8]); 3]; 6] = [
        [("libA.a", &lib_a), ("libB.a", &lib_b), ("libC.a", &lib_c)],
        [("libA.a", &lib_a), ("libC.a", &lib_c), ("libB.a", &lib_b)],
        [("libB.a", &lib_b), ("libA.a", &lib_a), ("libC.a", &lib_c)],
        [("libB.a", &lib_b), ("libC.a", &lib_c), ("libA.a", &lib_a)],
        [("libC.a", &lib_c), ("libA.a", &lib_a), ("libB.a", &lib_b)],
        [("libC.a", &lib_c), ("libB.a", &lib_b), ("libA.a", &lib_a)],
    ];

    let cfg = LinkConfig::default();
    let mut baseline: Option<[u8; 32]> = None;
    for perm in permutations {
        let out = link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: perm[0].0,
                    bytes: perm[0].1,
                },
                LinkInput {
                    name: perm[1].0,
                    bytes: perm[1].1,
                },
                LinkInput {
                    name: perm[2].0,
                    bytes: perm[2].1,
                },
            ],
            &cfg,
        )
        .unwrap_or_else(|e| {
            panic!(
                "circular link failed for {:?}: {e}",
                [perm[0].0, perm[1].0, perm[2].0]
            )
        });

        assert_eq!(out.stats.archive_members_loaded, 4);
        assert!(
            !out.elf
                .windows(6)
                .any(|w| w == b"DEAD_A" || w == b"DEAD_B" || w == b"DEAD_C")
        );
        if let Some(prev) = baseline {
            assert_eq!(
                out.stats.output_sha256, prev,
                "circular archive permutation produced non-deterministic SHA-256"
            );
        } else {
            baseline = Some(out.stats.output_sha256);
        }
    }
}

#[test]
fn malformed_and_adversarial_archives_fail_closed_in_linker_without_panics() {
    let main_obj = build_elf64_obj(
        &[0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3],
        b"OK\0",
        &[],
        &[("_start", STB_GLOBAL, 3, 0, 6)],
        &[],
    );
    let cfg = LinkConfig::default();

    // 1. Thin archive (`!<thin>\n`) must be rejected fail-closed with a clear error.
    let mut thin = THIN_ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(&mut thin, "ext.o/", b"");
    let err = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "libthin.a",
                bytes: &thin,
            },
        ],
        &cfg,
    )
    .unwrap_err();
    assert!(
        err.contains("libthin.a") && err.contains("thin"),
        "unexpected thin archive error: {err}"
    );

    // 2. Truncated header after `!<arch>\n`.
    let err = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "trunc.a",
                bytes: b"!<arch>\nshort_header",
            },
        ],
        &cfg,
    )
    .unwrap_err();
    assert!(err.contains("trunc.a"), "unexpected error: {err}");

    // 3. Bad 60-byte header trailer preserves diagnostic text.
    let err = link(
        &[LinkInput {
            name: "bad_trailer.a",
            bytes: b"!<arch>\nBROKEN_HEADER_000000000000000000000000000000000000000000000000",
        }],
        &cfg,
    )
    .unwrap_err();
    assert!(
        err.contains("bad_trailer.a") && err.contains("malformed ar member header"),
        "unexpected error: {err}"
    );

    // 4. Dangling `/SYM64/` symbol offset pointing past EOF.
    let mut bad_sym64 = ARCHIVE_MAGIC.to_vec();
    let mut sym_body = Vec::new();
    sym_body.extend_from_slice(&1u64.to_be_bytes());
    sym_body.extend_from_slice(&0x00FF_FFFFu64.to_be_bytes());
    sym_body.extend_from_slice(b"ghost_sym\0");
    push_raw_ar_member(&mut bad_sym64, "/SYM64/", &sym_body);
    let err = link(
        &[
            LinkInput {
                name: "main.o",
                bytes: &main_obj,
            },
            LinkInput {
                name: "dangling.a",
                bytes: &bad_sym64,
            },
        ],
        &cfg,
    )
    .unwrap_err();
    assert!(err.contains("dangling.a"), "unexpected error: {err}");

    // 5. Gigantic `/SYM64/` symbol-count bomb.
    let mut bomb = ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(&mut bomb, "/SYM64/", &u64::MAX.to_be_bytes());
    assert!(
        link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "bomb.a",
                    bytes: &bomb,
                },
            ],
            &cfg,
        )
        .is_err()
    );

    // 6. Missing `//` table referenced by `/0`.
    let mut missing_long = ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(&mut missing_long, "/0", b"payload");
    assert!(
        link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "nolong.a",
                    bytes: &missing_long,
                },
            ],
            &cfg,
        )
        .is_err()
    );

    // 7. Invalid BSD `#1/999` exceeding member size.
    let mut bad_bsd = ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(&mut bad_bsd, "#1/999", b"tiny");
    assert!(
        link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "bad_bsd.a",
                    bytes: &bad_bsd,
                },
            ],
            &cfg,
        )
        .is_err()
    );

    // 8. Duplicate `/` symbol tables.
    let mut dup_sym = ARCHIVE_MAGIC.to_vec();
    push_raw_ar_member(&mut dup_sym, "/", &[0, 0, 0, 0]);
    push_raw_ar_member(&mut dup_sym, "/", &[0, 0, 0, 0]);
    assert!(
        link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "dupsym.a",
                    bytes: &dup_sym,
                },
            ],
            &cfg,
        )
        .is_err()
    );

    // 9. Deterministic mutation sweep across 256 corrupted archives (zero panics!).
    let valid_ar = write_gnu_archive_64(&[ArchiveWriteMember {
        name: "long_member_name_for_fuzzing.o",
        data: &main_obj,
        defined_symbols: &["_start"],
    }])
    .expect("valid base archive");

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rejected = 0usize;
    for case in 0..256usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut mutated = valid_ar.clone();
        match case % 4 {
            0 => {
                // Truncate at a non-empty offset inside the archive.
                let cut = 8 + ((state as usize) % (mutated.len() - 9));
                mutated.truncate(cut);
            }
            1 => {
                // Corrupt header trailer bytes in the first or second member header.
                let pos = 8 + 58;
                mutated[pos] ^= 0x55;
            }
            2 => {
                // Corrupt symbol offset / size digits inside header.
                let idx = 8 + ((state as usize) % 60);
                mutated[idx] = 0xFF;
            }
            _ => {
                // Append truncated trailing garbage after a valid archive.
                mutated.extend_from_slice(&[b'X'; 17]);
            }
        }
        let res = link(
            &[
                LinkInput {
                    name: "main.o",
                    bytes: &main_obj,
                },
                LinkInput {
                    name: "fuzz.a",
                    bytes: &mutated,
                },
            ],
            &cfg,
        );
        if res.is_err() {
            rejected += 1;
        }
    }
    assert!(
        rejected >= 220,
        "expected overwhelming majority of mutated archives to fail closed, got {rejected}/256"
    );
}
