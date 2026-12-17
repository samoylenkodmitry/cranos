use cranos_asm::assemble;
use object::{
    Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationFlags,
    RelocationTarget, SymbolKind, elf,
};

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
        "call .Lmissing",
        "jmp .Lmissing",
        "mov rax, f",
        "mov rax, outside",
        "call outside\nmov rax, outside",
        ".att_syntax\nnop",
        ".section .text.f,\"aw\",@progbits",
        "nop; .byte 0",
        "nop; .include \"x\"",
        ".global a; .global b",
        ";",
        "nop;",
        ";nop",
        "nop;;ret",
        "f: nop",
        "invalid_cranos_opcode",
        "mov rax,",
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

#[test]
fn numeric_local_labels_and_portable_atomic_patterns() {
    let source = r#"
.globl cas_loop
.type cas_loop,@function
.section .text.cas_loop,"ax",@progbits
cas_loop:
.intel_syntax noprefix
    xchg rsi, rbx
    mov rax, qword ptr [rdi]
    mov rdx, qword ptr [rdi + 8]
2:
    lock cmpxchg16b xmmword ptr [rdi]
    jne 2b
    mov rbx, rsi
    cmp r8, rax
    mov rcx, r9
    sbb rcx, rdx
    cmovl rcx, rdx
    cmovb rbx, rax
    cmovge rcx, rdx
    cmovae rbx, rax
    setne cl
    vmovdqa xmm0, xmmword ptr [rdi]
    vmovdqa xmmword ptr [rdi], xmm0
    xchg qword ptr [rdi], rcx
    lock not byte ptr [rdi]
    lock neg qword ptr [rdi]
    cpuid
    xgetbv
    ret
.att_syntax
.size cas_loop, .-cas_loop

.globl multi_reuse
.type multi_reuse,@function
.section .text.multi_reuse,"ax",@progbits
multi_reuse:
.intel_syntax noprefix
    test rdi, rdi
    je 1f
    cmp rdi, 0x2b
    je 1f
    mov r8b, 0b101
    mov r12b, 0x1f
2:
    dec rdi
    jne 2b
1:
    test rsi, rsi
    je 1f
2:
    dec rsi
    jne 2b
1:
0:
    dec rdx
    jne 0b
10:
    jmp 10f
    nop
10:
    ret
.att_syntax
.size multi_reuse, .-multi_reuse
"#;
    let bytes = assemble(source).unwrap();
    assert_eq!(bytes, assemble(source).unwrap());
    let elf = object::File::parse(&*bytes).unwrap();
    assert!(elf.symbol_by_name("cas_loop").is_some());
    assert!(elf.symbol_by_name("multi_reuse").is_some());
    for sym in elf.symbols() {
        let name = sym.name().unwrap_or("");
        assert!(
            !name.starts_with("__cranos_asm_"),
            "internal synthetic label leaked into ELF symtab: {name}"
        );
        assert!(
            !name.starts_with(|c: char| c.is_ascii_digit()),
            "numeric label leaked into ELF symtab: {name}"
        );
    }
    let cas_sec = elf.section_by_name(".text.cas_loop").unwrap();
    assert!(!cas_sec.data().unwrap().is_empty());
    assert_eq!(
        elf.symbol_by_name("cas_loop").unwrap().size(),
        cas_sec.size()
    );

    let reuse_sec = elf.section_by_name(".text.multi_reuse").unwrap();
    assert_eq!(
        elf.symbol_by_name("multi_reuse").unwrap().size(),
        reuse_sec.size()
    );

    // Exact machine-code offset verification for forward + backward + reused numeric labels.
    let exact = assemble(
        ".intel_syntax noprefix
.globl loop_pair
loop_pair:
    jmp 1f
2:
    pause
    jne 2b
1:
2:
    nop
    jne 2b
    ret
.att_syntax",
    )
    .unwrap();
    let exact_code = object::File::parse(&*exact)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    // jmp 1f (+4 -> skips 2B pause + 2B jne), 2: pause (f3 90), jne 2b (-4 = 0xfc),
    // 1: 2: nop (90), jne 2b (-3 = 0xfd), ret (c3).
    assert_eq!(
        exact_code,
        &[0xeb, 0x04, 0xf3, 0x90, 0x75, 0xfc, 0x90, 0x75, 0xfd, 0xc3]
    );
}

#[test]
fn numeric_local_labels_fail_closed() {
    for bad in [
        "jne 2b",
        "je 2f",
        "2:\nje 2f",
        "2:\nret\n.section .text.other,\"ax\",@progbits\nother:\njne 2b",
        "je 2f\nret\n.section .text.other,\"ax\",@progbits\nother:\n2:\nret",
        ".global 2\n2:\nret",
        "2:\nret\n.size 2, .-2",
        "2b:\nret",
        "__cranos_asm_num_2_1:\nret",
        "99999999999999999999:\nret",
    ] {
        let source = format!(".intel_syntax noprefix\n.global f\nf:\n{bad}\nret");
        assert!(
            assemble(&source).is_err(),
            "accepted invalid numeric label case: {bad}"
        );
    }
    // Exceeding MAX_LABELS with numeric labels must fail closed.
    let mut too_many = String::from(".intel_syntax noprefix\n.global f\nf:\n");
    for _ in 0..4096 {
        too_many.push_str("1:\n");
    }
    too_many.push_str("ret\n");
    assert!(assemble(&too_many).is_err());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn numeric_labels_and_atomics_match_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let source = r#".intel_syntax noprefix
.globl atomic_ref
atomic_ref:
    mov rax, qword ptr [rdi]
    mov rdx, qword ptr [rdi + 8]
2:
    lock cmpxchg16b xmmword ptr [rdi]
    jne 2b
    test rsi, rsi
    je 1f
2:
    dec rsi
    jne 2b
1:
    vmovdqa xmm0, xmmword ptr [rdi]
    vmovdqa xmmword ptr [rdi], xmm0
    lock not byte ptr [rdi]
    lock neg qword ptr [rdi]
    cpuid
    xgetbv
    ret
.att_syntax
"#;
    let dir = std::env::temp_dir().join(format!("cranos-asm-num-{}", std::process::id()));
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

    let code = assemble(source).unwrap();
    let got = object::File::parse(&*code)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    let expected = object::File::parse(&*reference)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    assert_eq!(got, expected);
}

#[test]
fn kernel_system_and_svm_instructions() {
    let bytes = assemble(
        ".intel_syntax noprefix
.globl sys_ops
sys_ops:
    mov rax, cr0
    mov cr0, rax
    mov r8, cr3
    mov cr4, r15
    mov rax, cr8
    mov cr8, r9
    lgdt [rdi]
    lidt [rbp]
    lidt [rsp]
    lgdt [r12 + 0x10]
    invlpg [r13 - 8]
    invlpg [r8 + 0x200]
    ltr ax
    ltr r12w
    vmrun
    vmrun rax
    vmmcall
    vmload rax
    vmsave rax
    stgi
    clgi
    retfq
.att_syntax",
    )
    .unwrap();
    let code = object::File::parse(&*bytes)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    assert_eq!(
        code,
        &[
            0x0f, 0x20, 0xc0, // mov rax, cr0
            0x0f, 0x22, 0xc0, // mov cr0, rax
            0x41, 0x0f, 0x20, 0xd8, // mov r8, cr3
            0x41, 0x0f, 0x22, 0xe7, // mov cr4, r15
            0x44, 0x0f, 0x20, 0xc0, // mov rax, cr8
            0x45, 0x0f, 0x22, 0xc1, // mov cr8, r9
            0x0f, 0x01, 0x17, // lgdt [rdi]
            0x0f, 0x01, 0x5d, 0x00, // lidt [rbp]
            0x0f, 0x01, 0x1c, 0x24, // lidt [rsp]
            0x41, 0x0f, 0x01, 0x54, 0x24, 0x10, // lgdt [r12 + 0x10]
            0x41, 0x0f, 0x01, 0x7d, 0xf8, // invlpg [r13 - 8]
            0x41, 0x0f, 0x01, 0xb8, 0x00, 0x02, 0x00, 0x00, // invlpg [r8 + 0x200]
            0x0f, 0x00, 0xd8, // ltr ax
            0x41, 0x0f, 0x00, 0xdc, // ltr r12w
            0x0f, 0x01, 0xd8, // vmrun
            0x0f, 0x01, 0xd8, // vmrun rax
            0x0f, 0x01, 0xd9, // vmmcall
            0x0f, 0x01, 0xda, // vmload rax
            0x0f, 0x01, 0xdb, // vmsave rax
            0x0f, 0x01, 0xdc, // stgi
            0x0f, 0x01, 0xdd, // clgi
            0x48, 0xcb, // retfq
        ]
    );
    for bad in [
        "retfq 8",
        "vmmcall rax",
        "stgi rax",
        "clgi rax",
        "vmrun rbx",
        "vmload rdi",
        "vmsave rcx",
        "lgdt rax",
        "lidt [eax]",
        "invlpg [rax + rbx]",
        "ltr eax",
        "ltr rax",
        "mov eax, cr0",
        "mov cr0, eax",
        "mov rax, cr1",
        "mov cr5, rax",
        "mov cr0, cr3",
    ] {
        let src = format!(".intel_syntax noprefix\n.globl f\nf:\n{bad}\nret");
        assert!(assemble(&src).is_err(), "accepted invalid system op: {bad}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn system_and_svm_instructions_match_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let regs64 = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    let regs16 = [
        "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w",
        "r13w", "r14w", "r15w",
    ];
    let mut source = String::from(".intel_syntax noprefix\nsys:\n");
    for cr in ["cr0", "cr2", "cr3", "cr4", "cr8"] {
        for r in regs64 {
            source.push_str(&format!("mov {r}, {cr}\nmov {cr}, {r}\n"));
        }
    }
    for op in ["lgdt", "lidt", "invlpg"] {
        for r in regs64 {
            source.push_str(&format!(
                "{op} [{r}]\n{op} [{r} + 16]\n{op} [{r} - 8]\n{op} [{r} + 0x200]\n"
            ));
        }
    }
    for r in regs16 {
        source.push_str(&format!("ltr {r}\n"));
    }
    source.push_str("vmrun\nvmrun rax\nvmmcall\nvmload\nvmload rax\nvmsave\nvmsave rax\nstgi\nclgi\nretfq\n.att_syntax\n");

    let dir = std::env::temp_dir().join(format!("cranos-asm-sys-{}", std::process::id()));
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
    let got = object::File::parse(&*code)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    let expected = object::File::parse(&*reference)
        .unwrap()
        .section_by_name(".text")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    assert_eq!(got, expected);
}

#[test]
fn semicolon_separated_kernel_instructions() {
    let bytes = assemble(
        ".intel_syntax noprefix
.globl irq_helpers
irq_helpers:
    cli; hlt
    sti; hlt; cli
    sti; pause; cli
    pushfq; pop rax; cli
    sti; nop; nop; cli
    nop; nop
    ret
.att_syntax",
    )
    .unwrap();
    let elf = object::File::parse(&*bytes).unwrap();
    let code = elf.section_by_name(".text").unwrap().data().unwrap();
    assert_eq!(
        code,
        &[
            0xfa, 0xf4, // cli; hlt
            0xfb, 0xf4, 0xfa, // sti; hlt; cli
            0xfb, 0xf3, 0x90, 0xfa, // sti; pause; cli
            0x9c, 0x58, 0xfa, // pushfq; pop rax; cli
            0xfb, 0x90, 0x90, 0xfa, // sti; nop; nop; cli
            0x90, 0x90, // nop; nop
            0xc3, // ret
        ]
    );
}

#[test]
fn pc_relative_external_and_cross_section_relocations() {
    let source = r#"
.globl local_callee
.type local_callee,@function
.section .text.local_callee,"ax",@progbits
local_callee:
.intel_syntax noprefix
    ret
.att_syntax
.size local_callee, .-local_callee

.globl idt_trampoline
.type idt_trampoline,@function
.section .text.idt_trampoline,"ax",@progbits
idt_trampoline:
.intel_syntax noprefix
    lea rax, [rip + 2f]
    mov [rip + RING3_RESUME_RIP], rax
    mov byte ptr [rip + RING3_SANDBOX_ACTIVE], 1
    cmp byte ptr [rip + USE_XSAVE], 0
    fxrstor64 [rip + KERNEL_FX]
    lock or dword ptr [rip + GPU_MSI_PENDING], 16
    lock or dword ptr [rip + GPU_MSI_PENDING], 0x8000
    lock inc dword ptr [rip + DRIVER_MSI_COUNT_0]
    lea rcx, [rip + RING3_RESUME_RIP + 16]
    call local_callee
    call exception_dispatch
    jne isr_lapic_eoi
    jmp common_exception_stub
2:
    iretq
.att_syntax
.size idt_trampoline, .-idt_trampoline
"#;
    let bytes = assemble(source).unwrap();
    assert_eq!(bytes, assemble(source).unwrap());
    let parsed = object::File::parse(&*bytes).unwrap();
    for sym in parsed.symbols() {
        let name = sym.name().unwrap_or("");
        assert!(
            !name.starts_with("__cranos_asm_"),
            "synthetic label leaked into ELF symtab: {name}"
        );
    }
    let sec = parsed.section_by_name(".text.idt_trampoline").unwrap();
    let mut got_relocs = Vec::new();
    for (offset, reloc) in sec.relocations() {
        let sym_name = match reloc.target() {
            RelocationTarget::Symbol(idx) => parsed
                .symbol_by_index(idx)
                .unwrap()
                .name()
                .unwrap()
                .to_owned(),
            other => panic!("unexpected relocation target: {other:?}"),
        };
        let r_type = match reloc.flags() {
            RelocationFlags::Elf { r_type } => r_type,
            other => panic!("unexpected relocation flags: {other:?}"),
        };
        got_relocs.push((offset, r_type, sym_name, reloc.addend()));
    }
    assert_eq!(got_relocs.len(), 12);
    // Verify exact relocation types and addends including trailing immediates (+1 / +4) and +16 offset.
    assert_eq!(got_relocs[0].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[0].2, "RING3_RESUME_RIP");
    assert_eq!(got_relocs[0].3, -4);

    assert_eq!(got_relocs[1].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[1].2, "RING3_SANDBOX_ACTIVE");
    assert_eq!(got_relocs[1].3, -5);

    assert_eq!(got_relocs[2].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[2].2, "USE_XSAVE");
    assert_eq!(got_relocs[2].3, -5);

    assert_eq!(got_relocs[3].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[3].2, "KERNEL_FX");
    assert_eq!(got_relocs[3].3, -4);

    assert_eq!(got_relocs[4].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[4].2, "GPU_MSI_PENDING");
    assert_eq!(got_relocs[4].3, -5);

    assert_eq!(got_relocs[5].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[5].2, "GPU_MSI_PENDING");
    assert_eq!(got_relocs[5].3, -8);

    assert_eq!(got_relocs[6].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[6].2, "DRIVER_MSI_COUNT_0");
    assert_eq!(got_relocs[6].3, -4);

    assert_eq!(got_relocs[7].1, elf::R_X86_64_PC32);
    assert_eq!(got_relocs[7].2, "RING3_RESUME_RIP");
    assert_eq!(got_relocs[7].3, 12);

    assert_eq!(got_relocs[8].1, elf::R_X86_64_PLT32);
    assert_eq!(got_relocs[8].2, "local_callee");
    assert_eq!(got_relocs[8].3, -4);

    assert_eq!(got_relocs[9].1, elf::R_X86_64_PLT32);
    assert_eq!(got_relocs[9].2, "exception_dispatch");
    assert_eq!(got_relocs[9].3, -4);

    assert_eq!(got_relocs[10].1, elf::R_X86_64_PLT32);
    assert_eq!(got_relocs[10].2, "isr_lapic_eoi");
    assert_eq!(got_relocs[10].3, -4);

    assert_eq!(got_relocs[11].1, elf::R_X86_64_PLT32);
    assert_eq!(got_relocs[11].2, "common_exception_stub");
    assert_eq!(got_relocs[11].3, -4);

    // Cross-section target `local_callee` stays defined; external symbols are undefined.
    assert!(
        parsed
            .symbol_by_name("local_callee")
            .unwrap()
            .section_index()
            .is_some()
    );
    assert!(
        parsed
            .symbol_by_name("RING3_RESUME_RIP")
            .unwrap()
            .is_undefined()
    );
    assert!(
        parsed
            .symbol_by_name("exception_dispatch")
            .unwrap()
            .is_undefined()
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn kernel_relocs_and_semicolons_match_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let source = r#".intel_syntax noprefix
.globl idt_and_svm
idt_and_svm:
    cli; hlt
    sti; hlt; cli
    sti; pause; cli
    pushfq; pop rax; cli
    lea rax, [rip + 2f]
    mov [rip + RING3_RESUME_RIP], rax
    mov byte ptr [rip + RING3_SANDBOX_ACTIVE], 1
    cmp byte ptr [rip + USE_XSAVE], 0
    fxrstor64 [rip + KERNEL_FX]
    lock or dword ptr [rip + GPU_MSI_PENDING], 16
    lock or dword ptr [rip + GPU_MSI_PENDING], 0x8000
    lock inc dword ptr [rip + DRIVER_MSI_COUNT_0]
    lea rcx, [rip + RING3_RESUME_RIP + 16]
    call exception_dispatch
    jne isr_lapic_eoi
    jmp common_exception_stub
2:
    iretq
.att_syntax
"#;

    let dir = std::env::temp_dir().join(format!("cranos-asm-reloc-{}", std::process::id()));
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

    let code = assemble(source).unwrap();
    let got_elf = object::File::parse(&*code).unwrap();
    let ref_elf = object::File::parse(&*reference).unwrap();
    let got_sec = got_elf.section_by_name(".text").unwrap();
    let ref_sec = ref_elf.section_by_name(".text").unwrap();
    assert_eq!(got_sec.data().unwrap(), ref_sec.data().unwrap());

    let collect =
        |f: &object::File<'_>, s: &object::Section<'_, '_>| -> Vec<(u64, u32, String, i64)> {
            s.relocations()
                .map(|(off, r)| {
                    let name = match r.target() {
                        RelocationTarget::Symbol(idx) => {
                            f.symbol_by_index(idx).unwrap().name().unwrap().to_owned()
                        }
                        other => panic!("unexpected target {other:?}"),
                    };
                    let ty = match r.flags() {
                        RelocationFlags::Elf { r_type } => r_type,
                        other => panic!("unexpected flags {other:?}"),
                    };
                    (off, ty, name, r.addend())
                })
                .collect()
        };
    assert_eq!(collect(&got_elf, &got_sec), collect(&ref_elf, &ref_sec));
}

#[test]
fn naked_asm_wrapper_and_cfi_directives() {
    use object::ObjectSymbol;

    let source = r#"
.intel_syntax noprefix
.pushsection .text.__rust_probestack,"ax", @progbits
.balign 4
.globl __rust_probestack
.hidden __rust_probestack
.type __rust_probestack, @function
__rust_probestack:
    .cfi_startproc
    push rbp
    .cfi_adjust_cfa_offset 8
    .cfi_offset rbp, -16
    mov rbp, rsp
    .cfi_def_cfa_register rbp
    mov r11, rax
    cmp r11, 0x1000
    jna 3f
2:
    sub rsp, 0x1000
    test qword ptr [rsp + 8], rsp
    sub r11, 0x1000
    cmp r11, 0x1000
    ja 2b
3:
    sub rsp, r11
    test qword ptr [rsp + 8], rsp
    add rsp, rax
    leave
    .cfi_def_cfa_register rsp
    .cfi_adjust_cfa_offset -8
    ret
    .cfi_endproc
.Lfunc_end___rust_probestack:
.size __rust_probestack, . - __rust_probestack
.popsection
.att_syntax

.intel_syntax noprefix
.p2align 4
.weak weak_helper
.protected weak_helper
.type weak_helper, @function
weak_helper:
    nop
.balign 8
aligned_tail:
    ret
.size weak_helper, . - weak_helper
.att_syntax
"#;
    let bytes = assemble(source).unwrap();
    let parsed = object::File::parse(&*bytes).unwrap();
    let sec = parsed.section_by_name(".text.__rust_probestack").unwrap();
    assert!(!sec.data().unwrap().is_empty());
    assert_eq!(sec.align(), 4);
    let sym = parsed.symbol_by_name("__rust_probestack").unwrap();
    assert_eq!(sym.size(), sec.size());
    assert_eq!(sym.scope(), object::SymbolScope::Linkage);
    assert!(!sym.is_weak());

    let text_sec = parsed.section_by_name(".text").unwrap();
    assert_eq!(text_sec.align(), 16);
    let weak_sym = parsed.symbol_by_name("weak_helper").unwrap();
    assert!(weak_sym.is_weak());
    assert_eq!(weak_sym.size(), text_sec.size());
    assert!(matches!(
        weak_sym.flags(),
        object::SymbolFlags::Elf { st_other, .. } if st_other == object::elf::STV_PROTECTED
    ));
    let tail_sym = parsed.symbol_by_name("aligned_tail").unwrap();
    assert_eq!(tail_sym.address(), 8);

    // Block comments (`/*eax*/`, multi-line) used as compiler barriers in crates like `zmij`.
    let commented = assemble(
        ".intel_syntax noprefix\n.globl barrier\nbarrier:\n/*eax*/\n    nop /* inline\n    comment */\n    ret\n.att_syntax\n",
    )
    .unwrap();
    let commented_elf = object::File::parse(&*commented).unwrap();
    assert_eq!(
        commented_elf
            .section_by_name(".text")
            .unwrap()
            .data()
            .unwrap(),
        &[0x90, 0xc3]
    );
    assert!(assemble(".intel_syntax noprefix\n.globl f\nf:\n/* unterminated\nret\n").is_err());

    // Segment register moves must emit `8E /r` / `8C /r` (never GPR-to-GPR `66 89`).
    let seg_obj = assemble(
        ".intel_syntax noprefix
.globl seg_moves
seg_moves:
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax
    mov ds, r8w
    mov ax, ds
    mov r8w, gs
    mov rax, cs
    ret
.att_syntax
",
    )
    .unwrap();
    let seg_elf = object::File::parse(&*seg_obj).unwrap();
    assert_eq!(
        seg_elf.section_by_name(".text").unwrap().data().unwrap(),
        &[
            0x8e, 0xd8, // mov ds, ax
            0x8e, 0xc0, // mov es, ax
            0x8e, 0xd0, // mov ss, ax
            0x8e, 0xe0, // mov fs, ax
            0x8e, 0xe8, // mov gs, ax
            0x41, 0x8e, 0xd8, // mov ds, r8w
            0x66, 0x8c, 0xd8, // mov ax, ds
            0x66, 0x41, 0x8c, 0xe8, // mov r8w, gs
            0x8c, 0xc8, // mov rax, cs
            0xc3, // ret
        ]
    );
    assert!(assemble(".intel_syntax noprefix\n.globl f\nf:\nmov cs, ax\nret\n").is_err());
    assert!(assemble(".intel_syntax noprefix\n.globl f\nf:\nmov ds, es\nret\n").is_err());

    for bad in [
        ".cfi_startproc extra",
        ".cfi_endproc extra",
        ".cfi_offset",
        ".cfi_offset rbp, (1)",
        ".cfi_startproc; nop",
        ".popsection",
        ".popsection extra",
        ".pushsection .data,\"aw\",@progbits",
        ".balign 0",
        ".balign 3",
        ".balign 8192",
        ".p2align 13",
        ".hidden f\n.protected f",
        ".weak missing_sym",
        ".hidden missing_sym",
    ] {
        let src = format!(".intel_syntax noprefix\n.globl f\nf:\n{bad}\nret");
        assert!(
            assemble(&src).is_err(),
            "accepted invalid naked/CFI directive: {bad}"
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn probestack_and_compiler_builtins_mem_match_gnu_as() {
    use object::ObjectSymbol;
    use std::io::Write;
    use std::process::{Command, Stdio};

    let source = r#".intel_syntax noprefix
.pushsection .text.__rust_probestack,"ax", @progbits
.balign 4
.globl __rust_probestack
.hidden __rust_probestack
.type __rust_probestack, @function
__rust_probestack:
    .cfi_startproc
    push rbp
    .cfi_adjust_cfa_offset 8
    .cfi_offset rbp, -16
    mov rbp, rsp
    .cfi_def_cfa_register rbp
    mov r11, rax
    cmp r11, 0x1000
    jna 3f
2:
    sub rsp, 0x1000
    test qword ptr [rsp + 8], rsp
    sub r11, 0x1000
    cmp r11, 0x1000
    ja 2b
3:
    sub rsp, r11
    test qword ptr [rsp + 8], rsp
    add rsp, rax
    leave
    .cfi_def_cfa_register rsp
    .cfi_adjust_cfa_offset -8
    ret
    .cfi_endproc
.Lfunc_end___rust_probestack:
.size __rust_probestack, . - __rust_probestack
.popsection

.globl mem_ops
mem_ops:
    std
    rep movsb
    rep movsq
    cld
    rep stosb
    rep stosq
    movdqa xmm0, [rdi]
    div rcx
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax
    mov ds, r8w
    mov ax, ds
    mov r8w, gs
    mov rax, cs
    ret
.att_syntax
"#;

    let dir = std::env::temp_dir().join(format!("cranos-asm-cfi-{}", std::process::id()));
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

    let code = assemble(source).unwrap();
    let got_elf = object::File::parse(&*code).unwrap();
    let ref_elf = object::File::parse(&*reference).unwrap();
    for sec in [".text.__rust_probestack", ".text"] {
        assert_eq!(
            got_elf.section_by_name(sec).unwrap().data().unwrap(),
            ref_elf.section_by_name(sec).unwrap().data().unwrap(),
            "byte mismatch in {sec}"
        );
    }
    let got_probe = got_elf.symbol_by_name("__rust_probestack").unwrap();
    let ref_probe = ref_elf.symbol_by_name("__rust_probestack").unwrap();
    assert_eq!(got_probe.size(), ref_probe.size());
    assert_eq!(got_probe.scope(), ref_probe.scope());
}
