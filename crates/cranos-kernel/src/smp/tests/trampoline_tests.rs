use super::*;

const PM32_OFF: u32 = 0x21;
const LM64_OFF: u32 = 0x60;
const GDT_OFF: u32 = 0x90;
const GDT_DESC_OFF: u32 = 0xB0;

#[test]
fn embedded_trampoline_offsets_are_consistent() {
    let gdt_desc_addr = u16::from_le_bytes([BYTES[0x0D], BYTES[0x0E]]);
    assert_eq!(u32::from(gdt_desc_addr), PHYS_BASE + GDT_DESC_OFF);

    let pm32_addr = u32::from_le_bytes(BYTES[0x1B..0x1F].try_into().unwrap());
    assert_eq!(pm32_addr, PHYS_BASE + PM32_OFF);

    let lm64_addr = u32::from_le_bytes(BYTES[0x5A..0x5E].try_into().unwrap());
    assert_eq!(lm64_addr, PHYS_BASE + LM64_OFF);

    let gdt_limit = u16::from_le_bytes(BYTES[0xB0..0xB2].try_into().unwrap());
    let gdt_base = u32::from_le_bytes(BYTES[0xB2..0xB6].try_into().unwrap());
    assert_eq!(gdt_limit, 31);
    assert_eq!(gdt_base, PHYS_BASE + GDT_OFF);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn trampoline_bytes_match_gnu_as() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let asm = r#".intel_syntax noprefix
.section .rodata
.global __ap_trampoline_start
.global __ap_trampoline_end
__ap_trampoline_start:
.code16
    cli
    cld
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    .byte 0x0F, 0x01, 0x16
    .word 0x8000 + (__ap_gdt_desc - __ap_trampoline_start)
    mov eax, cr0
    or eax, 1
    mov cr0, eax
    .byte 0x66, 0xEA
    .long 0x8000 + (__ap_pm32 - __ap_trampoline_start)
    .word 0x0008
.code32
__ap_pm32:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax
    mov eax, cr4
    or eax, 0x20
    mov cr4, eax
    mov eax, dword ptr [0x7000]
    mov cr3, eax
    mov ecx, 0xC0000080
    rdmsr
    or eax, 0x100
    wrmsr
    mov eax, cr0
    or eax, 0x80000000
    mov cr0, eax
    .byte 0xEA
    .long 0x8000 + (__ap_lm64 - __ap_trampoline_start)
    .word 0x0018
.code64
__ap_lm64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov rsp, qword ptr [0x7010]
    sub rsp, 8
    xor rbp, rbp
    mov edi, dword ptr [0x7018]
    mov rax, qword ptr [0x7008]
    jmp rax
.balign 8
__ap_gdt:
    .quad 0x0000000000000000
    .quad 0x00CF9A000000FFFF
    .quad 0x00CF92000000FFFF
    .quad 0x00AF9A000000FFFF
__ap_gdt_desc:
    .word 31
    .long 0x8000 + (__ap_gdt - __ap_trampoline_start)
__ap_trampoline_end:
"#;
    let dir = std::env::temp_dir().join(format!("cranos-ap-tramp-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let obj = dir.join("t.o");
    let bin = dir.join("t.bin");
    let mut child = Command::new("as")
        .args(["--64", "-o"])
        .arg(&obj)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(asm.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
    assert!(
        Command::new("objcopy")
            .args(["-O", "binary", "-j", ".rodata"])
            .arg(&obj)
            .arg(&bin)
            .status()
            .unwrap()
            .success()
    );
    let expected = std::fs::read(&bin).unwrap();
    std::fs::remove_file(&bin).unwrap();
    std::fs::remove_file(&obj).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!(&BYTES[..], &expected[..]);
}
