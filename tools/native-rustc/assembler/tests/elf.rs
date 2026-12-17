use cranos_asm::assemble;
use object::{Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol, SymbolKind};

#[test]
fn cranelift_inline_wrappers() {
    let mut source = String::new();
    for (id, op) in [("single", "sqrtss"), ("double", "sqrtsd")] {
        source.push_str(&format!(
            r#"
.globl {id}
.type {id},@function
.section .text.{id},"ax",@progbits
{id}:
.intel_syntax noprefix
    push rbp
    mov rbp,rsp
    push rbx
    mov rbx,rdi
    movups xmm0, [rbx+0x0]
    {op} xmm0, xmm0
    movups [rbx+0x0], xmm0
    pop rbx
    pop rbp
    ret
.att_syntax
.size {id}, .-{id}
.text
"#
        ));
    }
    let bytes = assemble(&source).unwrap();
    assert_eq!(bytes, assemble(&source).unwrap());
    let elf = object::File::parse(&*bytes).unwrap();
    assert_eq!(elf.format(), BinaryFormat::Elf);
    assert_eq!(elf.architecture(), Architecture::X86_64);
    for (id, prefix) in [("single", 0xf3), ("double", 0xf2)] {
        let section = elf.section_by_name(&format!(".text.{id}")).unwrap();
        let sym = elf.symbol_by_name(id).unwrap();
        assert_eq!(sym.scope(), object::SymbolScope::Dynamic);
        assert_eq!(sym.kind(), SymbolKind::Text);
        assert_eq!(sym.section_index(), Some(section.index()));
        assert_eq!(sym.size(), section.size());
        assert_eq!(
            section.data().unwrap(),
            &[
                0x55, 0x48, 0x89, 0xe5, 0x53, 0x48, 0x89, 0xfb, 0x0f, 0x10, 3, prefix, 0x0f, 0x51,
                0xc0, 0x0f, 0x11, 3, 0x5b, 0x5d, 0xc3
            ]
        );
    }
}

#[test]
fn shared_text_with_local_branch_and_multiple_exports() {
    let bytes = assemble(
        ".intel_syntax noprefix
.global first
first:
jmp done
pause // wrapper
done:
ret
.size first, .-first
.globl twice
twice:
mov rax,rdi
add rax,rax
ret
.att_syntax",
    )
    .unwrap();
    let elf = object::File::parse(&*bytes).unwrap();
    let code = elf.section_by_name(".text").unwrap().data().unwrap();
    assert_eq!(
        code,
        &[
            0xeb, 2, 0xf3, 0x90, 0xc3, 0x48, 0x89, 0xf8, 0x48, 1, 0xc0, 0xc3
        ]
    );
    assert_eq!(elf.symbol_by_name("first").unwrap().size(), 5);
    assert_eq!(elf.symbol_by_name("twice").unwrap().address(), 5);
    assert!(elf.symbol_by_name("done").unwrap().is_local());
}

#[test]
fn refuse_unsupported_directives_operands_and_relocations() {
    for line in [
        ".data",
        ".include \"file\"",
        ".rept 20",
        ".byte 0",
        ".space 4096",
        ".org 100",
        ".global missing",
        ".size f, .-unknown",
        ".size f, 20",
        "f:",
        "call outside",
        "mov rax, f",
        ".att_syntax\nnop",
        ".section .text.f,\"aw\",@progbits",
        "nop; ret",
        "invalid_cranos_opcode",
        "mov rax,",
        "ret\n.section .text.g,\"ax\",@progbits\ng:\ncall f",
    ] {
        let source = format!(".intel_syntax noprefix\n.global f\nf:\n{line}\nret");
        assert!(assemble(&source).is_err(), "accepted {line}");
    }
    assert!(assemble(&" ".repeat(512 * 1024 + 1)).is_err());
}

#[test]
fn vector_register_encodings() {
    let bytes = assemble(
        ".intel_syntax noprefix
f:
vfmaddsd xmm1,xmm2,xmm3,xmm4
vfmaddps ymm8,ymm9,ymm10,ymm11
vfmadd213sd xmm0,xmm1,xmm2
vfmadd213ss xmm0,xmm1,xmm2
vfnmsubss xmm1,xmm2,xmm3,xmm4
vfmsubaddpd xmm1,xmm2,xmm3,xmm4
",
    )
    .unwrap();
    let elf = object::File::parse(&*bytes).unwrap();
    let code = elf.section_by_name(".text").unwrap().data().unwrap();
    assert_eq!(
        code,
        &[
            0xc4, 0xe3, 0xe9, 0x6b, 0xcc, 0x30, 0xc4, 0x43, 0xb5, 0x68, 0xc3, 0xa0, 0xc4, 0xe2,
            0xf1, 0xa9, 0xc2, 0xc4, 0xe2, 0x71, 0xa9, 0xc2, 0xc4, 0xe3, 0xe9, 0x7e, 0xcc, 0x30,
            0xc4, 0xe3, 0xe9, 0x5f, 0xcc, 0x30
        ]
    );
    for op in [
        "vfmaddsd ymm1,ymm2,ymm3,ymm4",
        "vfmaddps xmm1,xmm2,xmm3,ymm4",
        "vfmsubpd xmm1,xmm2,xmm3,xmm16",
        "vfmaddsd xmm0,xmm1,xmm2",
        "vfmaddss xmm0,xmm1,xmm2,xmm3,xmm4",
        "vfmaddsubss xmm1,xmm2,xmm3,xmm4",
        "vfmaddsd xmm0,xmm1,[rax],xmm2",
    ] {
        assert!(
            assemble(&format!(".intel_syntax noprefix\nf:\n{op}")).is_err(),
            "{op}"
        );
    }
}

// The host assembler supplies an independent encoding reference only in this
// test. No compiler volume includes the program or its output.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn fma4_matches_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut source = String::from(".intel_syntax noprefix\nops:\n");
    for family in [
        "vfmadd",
        "vfmsub",
        "vfnmadd",
        "vfnmsub",
        "vfmaddsub",
        "vfmsubadd",
    ] {
        for suffix in ["ps", "pd", "ss", "sd"] {
            if suffix.starts_with('s') && matches!(family, "vfmaddsub" | "vfmsubadd") {
                continue;
            }
            for reg in ["xmm", "ymm"] {
                if suffix.starts_with('s') && reg == "ymm" {
                    continue;
                }
                for d in 0..16 {
                    let (a, b, c) = ((d + 3) % 16, (d + 6) % 16, (d + 9) % 16);
                    source.push_str(&format!(
                        "{family}{suffix} {reg}{d},{reg}{a},{reg}{b},{reg}{c}\n"
                    ));
                }
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("cranos-asm-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("reference.o");
    let mut child = Command::new("as")
        .args(["--64", "-o"])
        .arg(&path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
    let reference = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(dir).unwrap();
    let code = assemble(&source).unwrap();
    fn text(bytes: &[u8]) -> &[u8] {
        object::File::parse(bytes)
            .unwrap()
            .section_by_name(".text")
            .unwrap()
            .data()
            .unwrap()
    }
    assert_eq!(text(&code).len(), 512 * 6);
    assert_eq!(text(&code), text(&reference));
}
