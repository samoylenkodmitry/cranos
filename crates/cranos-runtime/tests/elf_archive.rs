use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::path::PathBuf;
use std::process::Command;

use cranos_runtime::elf_archive::{
    ARCHIVE_MAGIC, Archive, ArchiveError, ArchiveIndex, ArchiveWriteMember, GroupMode,
    MEMBER_HEADER_SIZE, MemberKind, MemberSymbolSummary, SymbolTableFormat, THIN_ARCHIVE_MAGIC,
    resolve_demand_across_archives, write_gnu_archive, write_gnu_archive_64,
};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn make_elf64_object(e_machine: u16, extra_len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + extra_len];
    buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf
}

fn push_raw_ar_member(out: &mut Vec<u8>, name_field: &str, body: &[u8]) {
    let mut hdr = [b' '; MEMBER_HEADER_SIZE];
    hdr[..name_field.len()].copy_from_slice(name_field.as_bytes());
    let size_s = format!("{}", body.len());
    hdr[16] = b'0';
    hdr[28] = b'0';
    hdr[34] = b'0';
    hdr[40..46].copy_from_slice(b"100644");
    hdr[48..48 + size_s.len()].copy_from_slice(size_s.as_bytes());
    hdr[58] = b'`';
    hdr[59] = b'\n';
    out.extend_from_slice(&hdr);
    out.extend_from_slice(body);
    if (body.len() & 1) != 0 {
        out.push(b'\n');
    }
}

#[test]
fn roundtrip_gnu_short_long_names_sym64_rlib_and_odd_padding() {
    let x86_obj_a = make_elf64_object(62, 13); // odd total 77 bytes -> tests \n padding!
    let x86_obj_b = make_elf64_object(62, 24); // even total 88 bytes
    let arm_obj = make_elf64_object(183, 5); // odd total 69 bytes -> EM_AARCH64
    let rmeta = b"rust-metadata-blob-odd!"; // 23 bytes (odd)
    let long_cgu = "core-5f9a8b7c6d5e4f3a.core.12345678-cgu.0.rcgu.o";

    let members = [
        ArchiveWriteMember {
            name: "lib.rmeta",
            data: rmeta,
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "short.o",
            data: &x86_obj_a,
            defined_symbols: &["_ZN4core3ops5indexE", "cranos_memcpy"],
        },
        ArchiveWriteMember {
            name: long_cgu,
            data: &x86_obj_b,
            defined_symbols: &["_RNvCs1234_4core3ptr4read"],
        },
        ArchiveWriteMember {
            name: "other_arch.o",
            data: &arm_obj,
            defined_symbols: &["arm64_helper"],
        },
    ];

    for (use_64, expected_fmt) in [
        (false, SymbolTableFormat::Gnu32),
        (true, SymbolTableFormat::Gnu64),
    ] {
        let bytes = if use_64 {
            write_gnu_archive_64(&members).expect("write gnu64")
        } else {
            write_gnu_archive(&members).expect("write gnu32")
        };
        let bytes2 = if use_64 {
            write_gnu_archive_64(&members).unwrap()
        } else {
            write_gnu_archive(&members).unwrap()
        };
        assert_eq!(bytes, bytes2, "archive writer must be byte-reproducible");

        let archive = Archive::parse(&bytes).expect("parse archive");
        assert_eq!(archive.symbol_table_format(), expected_fmt);
        assert_eq!(archive.member_count(), 4);
        assert_eq!(archive.symbol_count(), 4);
        assert_eq!(archive.rust_metadata(), Some(rmeta.as_slice()));

        let parsed: Vec<_> = archive.iter_members().collect();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].name, "lib.rmeta");
        assert_eq!(parsed[0].kind, MemberKind::RustMetadata);
        assert_eq!(parsed[0].data, rmeta);

        assert_eq!(parsed[1].name, "short.o");
        assert_eq!(parsed[1].kind, MemberKind::Elf64X86_64Object);
        assert_eq!(parsed[1].data, x86_obj_a.as_slice());

        assert_eq!(parsed[2].name, long_cgu);
        assert_eq!(parsed[2].kind, MemberKind::Elf64X86_64Object);
        assert_eq!(parsed[2].data, x86_obj_b.as_slice());

        assert_eq!(parsed[3].name, "other_arch.o");
        assert_eq!(parsed[3].kind, MemberKind::ElfOtherObject);
        assert_eq!(parsed[3].data, arm_obj.as_slice());

        // Verify symbol offsets resolve to exact member headers via find_member_at and ArchiveIndex.
        for (sym_name, offset) in archive.iter_symbols() {
            let member = archive
                .find_member_at(offset)
                .expect("symbol offset must resolve to member");
            if sym_name == "_RNvCs1234_4core3ptr4read" {
                assert_eq!(member.name, long_cgu);
            }
        }

        let index = ArchiveIndex::build(&archive).expect("build index");
        assert_eq!(index.unique_symbol_count(), 4);
        let (_, m) = index
            .lookup_symbol("_RNvCs1234_4core3ptr4read")
            .expect("lookup long-name member symbol");
        assert_eq!(m.name, long_cgu);
        assert_eq!(
            archive
                .find_member_by_name(long_cgu)
                .map(|x| x.header_offset),
            Some(m.header_offset)
        );
    }
}

#[test]
fn bsd_extended_filenames_and_bsd_symdef_32_and_64() {
    let long_name = "alloc-77aabbcc.alloc.998877-cgu.0.rcgu.o";
    // NUL-pad BSD #1/<len> filename to 4-byte boundary just like macOS/LLVM ar.
    let mut embedded_name = long_name.as_bytes().to_vec();
    while !embedded_name.len().is_multiple_of(4) {
        embedded_name.push(0);
    }
    let obj_payload = make_elf64_object(62, 11);
    let mut member_body = embedded_name.clone();
    member_body.extend_from_slice(&obj_payload);

    // 1. BSD 32-bit `__.SYMDEF SORTED` + `#1/<len>` member.
    let symdef_name = b"__.SYMDEF SORTED\0\0\0\0"; // 20 bytes
    let sym_strtab = b"bsd_sym_one\0bsd_sym_two\0";
    // Compute exact offset of member header:
    // magic(8) + hdr(60) + symdef_name(20) + ranlib_len(4) + 2*8 + strtab_len(4) + strtab(24) = 136
    let symdef_body_len = symdef_name.len() + 4 + 16 + 4 + sym_strtab.len();
    let member_off =
        (ARCHIVE_MAGIC.len() + MEMBER_HEADER_SIZE + symdef_body_len + (symdef_body_len & 1)) as u32;

    let mut symdef_body = Vec::new();
    symdef_body.extend_from_slice(symdef_name);
    symdef_body.extend_from_slice(&16u32.to_le_bytes()); // 2 ranlib entries
    symdef_body.extend_from_slice(&0u32.to_le_bytes());
    symdef_body.extend_from_slice(&member_off.to_le_bytes());
    symdef_body.extend_from_slice(&12u32.to_le_bytes());
    symdef_body.extend_from_slice(&member_off.to_le_bytes());
    symdef_body.extend_from_slice(&(sym_strtab.len() as u32).to_le_bytes());
    symdef_body.extend_from_slice(sym_strtab);

    let mut bsd32 = Vec::new();
    bsd32.extend_from_slice(ARCHIVE_MAGIC);
    push_raw_ar_member(
        &mut bsd32,
        &format!("#1/{}", symdef_name.len()),
        &symdef_body,
    );
    push_raw_ar_member(
        &mut bsd32,
        &format!("#1/{}", embedded_name.len()),
        &member_body,
    );

    let arch32 = Archive::parse(&bsd32).expect("parse BSD32 archive");
    assert_eq!(arch32.symbol_table_format(), SymbolTableFormat::Bsd32);
    assert_eq!(arch32.member_count(), 1);
    assert_eq!(arch32.symbol_count(), 2);
    let m32 = arch32.iter_members().next().unwrap();
    assert_eq!(m32.name, long_name);
    assert_eq!(m32.data, obj_payload.as_slice());
    assert_eq!(m32.kind, MemberKind::Elf64X86_64Object);
    let idx32 = ArchiveIndex::build(&arch32).unwrap();
    assert_eq!(
        idx32.lookup_symbol("bsd_sym_two").unwrap().1.name,
        long_name
    );

    // 2. BSD 64-bit `__.SYMDEF_64 SORTED` + `#1/<len>` member.
    let symdef64_name = b"__.SYMDEF_64 SORTED\0"; // 20 bytes
    let sym64_body_len = symdef64_name.len() + 8 + 16 + 8 + sym_strtab.len();
    let member_off64 =
        (ARCHIVE_MAGIC.len() + MEMBER_HEADER_SIZE + sym64_body_len + (sym64_body_len & 1)) as u64;

    let mut sym64_body = Vec::new();
    sym64_body.extend_from_slice(symdef64_name);
    sym64_body.extend_from_slice(&16u64.to_le_bytes()); // 1 ranlib64 entry
    sym64_body.extend_from_slice(&0u64.to_le_bytes());
    sym64_body.extend_from_slice(&member_off64.to_le_bytes());
    sym64_body.extend_from_slice(&(sym_strtab.len() as u64).to_le_bytes());
    sym64_body.extend_from_slice(sym_strtab);

    let mut bsd64 = Vec::new();
    bsd64.extend_from_slice(ARCHIVE_MAGIC);
    push_raw_ar_member(
        &mut bsd64,
        &format!("#1/{}", symdef64_name.len()),
        &sym64_body,
    );
    push_raw_ar_member(
        &mut bsd64,
        &format!("#1/{}", embedded_name.len()),
        &member_body,
    );

    let arch64 = Archive::parse(&bsd64).expect("parse BSD64 archive");
    assert_eq!(arch64.symbol_table_format(), SymbolTableFormat::Bsd64);
    assert_eq!(arch64.symbol_count(), 1);
    let idx64 = ArchiveIndex::build(&arch64).unwrap();
    assert_eq!(
        idx64.lookup_symbol("bsd_sym_one").unwrap().1.name,
        long_name
    );
}

#[test]
fn real_host_rustc_libcore_rlib_compatibility() {
    let Ok(output) = Command::new("rustc").args(["--print", "sysroot"]).output() else {
        return;
    };
    assert!(output.status.success(), "rustc --print sysroot failed");
    let sysroot = String::from_utf8(output.stdout).unwrap();
    let rustlib = PathBuf::from(sysroot.trim()).join("lib/rustlib");

    let mut found_rlib: Option<PathBuf> = None;
    if let Ok(targets) = std::fs::read_dir(&rustlib) {
        for entry in targets.flatten() {
            let lib_dir = entry.path().join("lib");
            if let Ok(files) = std::fs::read_dir(&lib_dir) {
                for f in files.flatten() {
                    let fname = f.file_name();
                    let name = fname.to_string_lossy();
                    if name.starts_with("libcore-") && name.ends_with(".rlib") {
                        found_rlib = Some(f.path());
                        break;
                    }
                }
            }
            if found_rlib.is_some() {
                break;
            }
        }
    }

    let rlib_path = found_rlib.expect("expected real libcore-*.rlib in host rustc sysroot");
    let bytes = std::fs::read(&rlib_path).expect("read libcore.rlib");

    let archive = Archive::parse(&bytes).expect("must parse real rustc libcore.rlib");
    assert!(
        archive.member_count() >= 2,
        "libcore.rlib must have lib.rmeta + objects"
    );
    assert!(
        archive.symbol_count() > 50,
        "libcore.rlib must export real symbols"
    );
    assert!(
        archive.rust_metadata().is_some_and(|m| !m.is_empty()),
        "libcore.rlib must expose non-empty lib.rmeta"
    );

    let index = ArchiveIndex::build(&archive).expect("build ArchiveIndex on real libcore.rlib");
    assert!(index.unique_symbol_count() > 50);

    // Confirm first exported symbol resolves cleanly to a real object member.
    let (first_sym, first_off) = archive.iter_symbols().next().unwrap();
    let looked = index.lookup_symbol(first_sym).unwrap().1;
    assert_eq!(looked.header_offset, first_off);
    assert!(!looked.data.is_empty());

    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let elf_count = archive
            .iter_members()
            .filter(|m| m.kind == MemberKind::Elf64X86_64Object)
            .count();
        assert!(
            elf_count >= 1,
            "Linux x86-64 libcore.rlib must contain ELF64 x86-64 objects"
        );
    }
}

#[test]
fn demand_driven_resolution_dead_elimination_transitive_circular_and_duplicates() {
    let dummy = make_elf64_object(62, 0);

    // Single archive: C precedes B precedes A; dead.o unused; dup_first.o vs dup_second.o both
    // export `dup_sym` -> lowest offset (`dup_first.o`) MUST win deterministically!
    let arch_bytes = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "c.o",
            data: &dummy,
            defined_symbols: &["sym_c"],
        },
        ArchiveWriteMember {
            name: "dead.o",
            data: &dummy,
            defined_symbols: &["unused_sym"],
        },
        ArchiveWriteMember {
            name: "b.o",
            data: &dummy,
            defined_symbols: &["sym_b"],
        },
        ArchiveWriteMember {
            name: "a.o",
            data: &dummy,
            defined_symbols: &["sym_a"],
        },
        ArchiveWriteMember {
            name: "dup_first.o",
            data: &dummy,
            defined_symbols: &["dup_sym"],
        },
        ArchiveWriteMember {
            name: "dup_second.o",
            data: &dummy,
            defined_symbols: &["dup_sym"],
        },
    ])
    .unwrap();

    let arch = Archive::parse(&arch_bytes).unwrap();
    let idx = ArchiveIndex::build(&arch).unwrap();

    let res = idx.resolve_demand(&["sym_a", "dup_sym"], |member| match member.name {
        "a.o" => MemberSymbolSummary {
            defined: vec!["sym_a"],
            undefined: vec!["sym_b"],
        },
        "b.o" => MemberSymbolSummary {
            defined: vec!["sym_b"],
            undefined: vec!["sym_c"],
        },
        "c.o" => MemberSymbolSummary {
            defined: vec!["sym_c"],
            undefined: vec!["sym_a"], // cycle back to already-defined sym_a -> must not loop!
        },
        "dup_first.o" => MemberSymbolSummary {
            defined: vec!["dup_sym"],
            undefined: vec![],
        },
        other => panic!("unexpected extraction of unused/duplicate member {other}"),
    });

    assert!(res.unresolved.is_empty());
    let extracted_names: Vec<&str> = res
        .extracted
        .iter()
        .map(|r| idx.members()[r.member_index].name)
        .collect();
    assert_eq!(extracted_names.len(), 4);
    assert!(extracted_names.contains(&"a.o"));
    assert!(extracted_names.contains(&"b.o"));
    assert!(extracted_names.contains(&"c.o"));
    assert!(extracted_names.contains(&"dup_first.o"));
    assert!(!extracted_names.contains(&"dead.o"));
    assert!(!extracted_names.contains(&"dup_second.o"));

    // Circular cross-archive dependency: libA (a1 -> b1, a2) <-> libB (b1 -> a2).
    let lib_a_bytes = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "a1.o",
            data: &dummy,
            defined_symbols: &["a1"],
        },
        ArchiveWriteMember {
            name: "a2.o",
            data: &dummy,
            defined_symbols: &["a2"],
        },
        ArchiveWriteMember {
            name: "a_unused.o",
            data: &dummy,
            defined_symbols: &["a_dead"],
        },
    ])
    .unwrap();
    let lib_b_bytes = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "b1.o",
            data: &dummy,
            defined_symbols: &["b1"],
        },
        ArchiveWriteMember {
            name: "b_unused.o",
            data: &dummy,
            defined_symbols: &["b_dead"],
        },
    ])
    .unwrap();

    let arch_a = Archive::parse(&lib_a_bytes).unwrap();
    let arch_b = Archive::parse(&lib_b_bytes).unwrap();
    let idx_a = ArchiveIndex::build(&arch_a).unwrap();
    let idx_b = ArchiveIndex::build(&arch_b).unwrap();

    let inspect_member = |_: usize, m: cranos_runtime::elf_archive::ArchiveMember<'_>| match m.name
    {
        "a1.o" => MemberSymbolSummary {
            defined: vec!["a1"],
            undefined: vec!["b1"],
        },
        "b1.o" => MemberSymbolSummary {
            defined: vec!["b1"],
            undefined: vec!["a2"],
        },
        "a2.o" => MemberSymbolSummary {
            defined: vec!["a2"],
            undefined: vec![],
        },
        other => panic!("must not extract unused member {other}"),
    };

    // Ordered left-to-right leaves backward reference `a2` unresolved (exact Unix ld behavior).
    let ordered = resolve_demand_across_archives(
        &[&idx_a, &idx_b],
        &["a1"],
        &[],
        GroupMode::Ordered,
        inspect_member,
    );
    assert_eq!(ordered.unresolved, vec!["a2"]);
    assert_eq!(ordered.extracted.len(), 2);

    // StartEndGroup resolves circular dependency completely with zero unused extractions!
    let grouped = resolve_demand_across_archives(
        &[&idx_a, &idx_b],
        &["a1"],
        &[],
        GroupMode::StartEndGroup,
        inspect_member,
    );
    assert!(grouped.unresolved.is_empty());
    assert_eq!(grouped.extracted.len(), 3);
}

#[test]
fn zero_allocation_hot_path_over_5000_archive_scans() {
    let obj_a = make_elf64_object(62, 17);
    let obj_b = make_elf64_object(62, 32);
    let rmeta = b"rmeta-hotpath-payload";
    let long_name = "std-a1b2c3d4e5f6.std.87654321-cgu.0.rcgu.o";

    let archive_bytes = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "lib.rmeta",
            data: rmeta,
            defined_symbols: &[],
        },
        ArchiveWriteMember {
            name: "fast.o",
            data: &obj_a,
            defined_symbols: &["sym_fast_1", "sym_fast_2"],
        },
        ArchiveWriteMember {
            name: long_name,
            data: &obj_b,
            defined_symbols: &["sym_long_1"],
        },
    ])
    .unwrap();

    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|a| a.set(true));

    for _ in 0..5_000 {
        let arch = Archive::parse(&archive_bytes).expect("parse");
        let mut member_bytes = 0usize;
        for m in arch.iter_members() {
            member_bytes += m.data.len();
        }
        assert_eq!(member_bytes, rmeta.len() + obj_a.len() + obj_b.len());

        let mut sym_hits = 0usize;
        for (_, off) in arch.iter_symbols() {
            assert!(arch.find_member_at(off).is_some());
            sym_hits += 1;
        }
        assert_eq!(sym_hits, 3);
        assert!(arch.find_member_by_name(long_name).is_some());
        assert_eq!(arch.rust_metadata(), Some(rmeta.as_slice()));
    }

    TRACK_THIS_THREAD.with(|a| a.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        calls, 0,
        "Archive::parse + iter_members + iter_symbols + find_member_at must perform 0 heap allocations over 5,000 scans (got {calls} calls, {bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_1000_plus_malformed_archive_probes_zero_panics() {
    let mut probes = 0usize;

    // 1. Magic & thin-archive rejections.
    assert_eq!(
        Archive::parse(THIN_ARCHIVE_MAGIC).unwrap_err(),
        ArchiveError::UnsupportedThinArchive
    );
    assert_eq!(
        Archive::parse(b"!<thin>\nfoo").unwrap_err(),
        ArchiveError::UnsupportedThinArchive
    );
    for len in 0..8 {
        assert_eq!(
            Archive::parse(&ARCHIVE_MAGIC[..len]).unwrap_err(),
            ArchiveError::TooShort
        );
        probes += 1;
    }
    for byte in 0..=255u8 {
        if byte == b'!' {
            continue;
        }
        let mut bad = *ARCHIVE_MAGIC;
        bad[0] = byte;
        assert_eq!(Archive::parse(&bad).unwrap_err(), ArchiveError::BadMagic);
        probes += 1;
    }

    // 2. Truncated headers (every length from 9..68).
    for len in 9..68 {
        let mut buf = Vec::from(ARCHIVE_MAGIC.as_slice());
        buf.resize(len, b' ');
        assert!(matches!(
            Archive::parse(&buf),
            Err(ArchiveError::TruncatedHeader { offset: 8 })
        ));
        probes += 1;
    }

    // 3. Bad trailer, negative/non-ASCII/overflowing size, MemberOutOfBounds.
    for bad_size in ["-5", "abc", "9999999999", "12 34", "          "] {
        let mut buf = Vec::from(ARCHIVE_MAGIC.as_slice());
        let mut hdr = [b' '; MEMBER_HEADER_SIZE];
        hdr[..4].copy_from_slice(b"a.o/");
        hdr[48..48 + bad_size.len()].copy_from_slice(bad_size.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        buf.extend_from_slice(&hdr);
        assert!(Archive::parse(&buf).is_err());
        probes += 1;
    }
    for bad_trailer in [b"\n\n", b"``", b"\0\n", b"`\r"] {
        let mut buf = Vec::from(ARCHIVE_MAGIC.as_slice());
        let mut hdr = [b' '; MEMBER_HEADER_SIZE];
        hdr[..4].copy_from_slice(b"a.o/");
        hdr[48] = b'0';
        hdr[58..60].copy_from_slice(bad_trailer);
        buf.extend_from_slice(&hdr);
        assert!(matches!(
            Archive::parse(&buf),
            Err(ArchiveError::BadHeaderTrailer { offset: 8 })
        ));
        probes += 1;
    }

    // 4. Missing GNU // table, out-of-bounds // offsets, invalid BSD #1/<len>.
    {
        let mut missing_ll = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut missing_ll, "/0", b"data");
        assert!(matches!(
            Archive::parse(&missing_ll),
            Err(ArchiveError::MissingLongNameTable { .. })
        ));

        let mut oob_ll = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut oob_ll, "//", b"long_name.o/\n");
        push_raw_ar_member(&mut oob_ll, "/999", b"data");
        assert!(matches!(
            Archive::parse(&oob_ll),
            Err(ArchiveError::InvalidLongNameOffset { .. })
        ));

        for bad_bsd in ["#1/0", "#1/999", "#1/abc", "#1/5"] {
            let mut bsd = Vec::from(ARCHIVE_MAGIC.as_slice());
            let body = if bad_bsd == "#1/5" {
                b"a\0b\0c" as &[u8]
            } else {
                b"abcd"
            };
            push_raw_ar_member(&mut bsd, bad_bsd, body);
            assert!(matches!(
                Archive::parse(&bsd),
                Err(ArchiveError::InvalidBsdExtendedName { .. })
            ));
            probes += 1;
        }
        probes += 2;
    }

    // 5. Duplicate symbol table and duplicate // long-name table.
    {
        let mut dup_sym = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut dup_sym, "/", &0u32.to_be_bytes());
        push_raw_ar_member(&mut dup_sym, "/", &0u32.to_be_bytes());
        assert_eq!(
            Archive::parse(&dup_sym).unwrap_err(),
            ArchiveError::DuplicateSymbolTable
        );

        let mut dup_ll = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut dup_ll, "//", b"a.o/\n");
        push_raw_ar_member(&mut dup_ll, "//", b"b.o/\n");
        assert_eq!(
            Archive::parse(&dup_ll).unwrap_err(),
            ArchiveError::DuplicateLongNameTable
        );
        probes += 2;
    }

    // 6. Gigantic symbol-count bombs (GNU32, GNU64, BSD32).
    {
        let mut bomb32 = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut bomb32, "/", &u32::MAX.to_be_bytes());
        assert!(matches!(
            Archive::parse(&bomb32),
            Err(ArchiveError::SymbolCountTooLarge(_))
        ));

        let mut bomb64 = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut bomb64, "/SYM64/", &u64::MAX.to_be_bytes());
        assert!(matches!(
            Archive::parse(&bomb64),
            Err(ArchiveError::SymbolCountTooLarge(_))
        ));

        let mut bsd_bomb = Vec::from(ARCHIVE_MAGIC.as_slice());
        let mut bad_ranlib = Vec::from(b"__.SYMDEF\0\0\0".as_slice());
        bad_ranlib.extend_from_slice(&(!7u32).to_le_bytes());
        bad_ranlib.extend_from_slice(&0u32.to_le_bytes());
        push_raw_ar_member(&mut bsd_bomb, "#1/12", &bad_ranlib);
        assert!(Archive::parse(&bsd_bomb).is_err());
        probes += 3;
    }

    // 7. Spoofed mid-member header: embed a valid-looking 60-byte header INSIDE member 1's body
    // at an even archive offset, and point GNU `/` at that forged mid-member offset!
    {
        let mut fake_payload = vec![0u8; 4]; // pad inside payload to even archive offset
        let mut fake_hdr = [b' '; MEMBER_HEADER_SIZE];
        fake_hdr[..7].copy_from_slice(b"spoof.o");
        fake_hdr[16] = b'0';
        fake_hdr[28] = b'0';
        fake_hdr[34] = b'0';
        fake_hdr[40..46].copy_from_slice(b"100644");
        fake_hdr[48] = b'4';
        fake_hdr[58] = b'`';
        fake_hdr[59] = b'\n';
        fake_payload.extend_from_slice(&fake_hdr);
        fake_payload.extend_from_slice(b"evil");

        // symtab body: count(1) + offset(4) + "evil_sym\0"(9) = 17 bytes (+1 pad = 18).
        // Real member header is at 8 + 60 + 18 = 86.
        // Forged mid-member header sits inside member body at 86 + 60 + 4 = 150 (even!).
        let forged_off = 150u32;
        let mut sym_body = Vec::new();
        sym_body.extend_from_slice(&1u32.to_be_bytes());
        sym_body.extend_from_slice(&forged_off.to_be_bytes());
        sym_body.extend_from_slice(b"evil_sym\0");

        let mut spoofed = Vec::from(ARCHIVE_MAGIC.as_slice());
        push_raw_ar_member(&mut spoofed, "/", &sym_body);
        push_raw_ar_member(&mut spoofed, "real.o/", &fake_payload);

        assert_eq!(
            Archive::parse(&spoofed).unwrap_err(),
            ArchiveError::DanglingSymbolOffset {
                symbol_index: 0,
                target_offset: u64::from(forged_off),
            }
        );
        probes += 1;
    }

    // Empty archive (`!<arch>\n` alone) is a valid 0-member archive.
    let empty = Archive::parse(ARCHIVE_MAGIC).expect("empty archive must parse");
    assert_eq!(empty.member_count(), 0);
    assert_eq!(empty.symbol_count(), 0);

    // 8. Systematic truncation and corruption sweep across valid GNU32 and GNU64 archives
    // (over 900 fuzz-style probes, verifying zero panics and fail-closed header/table integrity).
    let obj_even = make_elf64_object(62, 16);
    let valid_gnu32 = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "very_long_rust_cgu_object_file_name_01.rcgu.o",
            data: &obj_even,
            defined_symbols: &["fn_alpha", "fn_beta"],
        },
        ArchiveWriteMember {
            name: "short.o",
            data: b"even",
            defined_symbols: &["fn_gamma"],
        },
    ])
    .unwrap();
    let valid_gnu64 = write_gnu_archive_64(&[ArchiveWriteMember {
        name: "very_long_rust_cgu_object_file_name_02.rcgu.o",
        data: &obj_even,
        defined_symbols: &["fn_delta"],
    }])
    .unwrap();

    // Every non-empty strict prefix truncation (9..len) must fail cleanly without panic!
    for cut in 9..valid_gnu32.len() {
        assert!(
            Archive::parse(&valid_gnu32[..cut]).is_err(),
            "prefix truncation at {cut} must fail"
        );
        probes += 1;
    }
    for cut in 9..valid_gnu64.len() {
        assert!(
            Archive::parse(&valid_gnu64[..cut]).is_err(),
            "gnu64 prefix truncation at {cut} must fail"
        );
        probes += 1;
    }
    // Byte-flip fuzzing over headers and symbol tables (no panics!).
    for idx in 0..valid_gnu32.len().min(300) {
        let mut mutated = valid_gnu32.clone();
        mutated[idx] ^= 0xFF;
        let _ = Archive::parse(&mutated);
        probes += 1;
    }

    assert!(
        probes >= 1_200,
        "expected >= 1200 adversarial probes, got {probes}"
    );
}
