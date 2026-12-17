// 16-bit real mode -> 32-bit protected mode -> 64-bit long mode AP trampoline.
// Copied verbatim to physical address 0x8000 before sending INIT-SIPI-SIPI.
// Kept as an explicit byte table so Cranelift builds do not depend on a 16/32-bit
// assembler; the Linux host test below asserts byte-for-byte parity with GNU `as`.

pub(crate) const PHYS_BASE: u32 = 0x8000;

pub(crate) const BYTES: [u8; 182] = [
    // 0x00 (.code16): cli; cld; xor ax, ax; mov ds/es/ss, ax
    0xFA, 0xFC, 0x31, 0xC0, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0,
    // 0x0A: lgdt [0x80B0] (PHYS_BASE + GDT_DESC_OFF)
    0x0F, 0x01, 0x16, 0xB0, 0x80,
    // 0x0F: mov eax, cr0; or eax, 1; mov cr0, eax
    0x0F, 0x20, 0xC0, 0x66, 0x83, 0xC8, 0x01, 0x0F, 0x22, 0xC0,
    // 0x19: ljmpl 0x0008:(PHYS_BASE + PM32_OFF = 0x8021)
    0x66, 0xEA, 0x21, 0x80, 0x00, 0x00, 0x08, 0x00,
    // 0x21 (.code32): mov ax, 0x10; mov ds/es/ss/fs/gs, ax
    0x66, 0xB8, 0x10, 0x00, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, 0x8E, 0xE0, 0x8E, 0xE8,
    // 0x2F: mov eax, cr4; or eax, 0x20; mov cr4, eax (PAE)
    0x0F, 0x20, 0xE0, 0x83, 0xC8, 0x20, 0x0F, 0x22, 0xE0,
    // 0x38: mov eax, dword ptr [0x7000]; mov cr3, eax (PML4)
    0xA1, 0x00, 0x70, 0x00, 0x00, 0x0F, 0x22, 0xD8,
    // 0x40: mov ecx, 0xC0000080; rdmsr; or eax, 0x100; wrmsr (IA32_EFER.LME)
    0xB9, 0x80, 0x00, 0x00, 0xC0, 0x0F, 0x32, 0x0D, 0x00, 0x01, 0x00, 0x00, 0x0F, 0x30,
    // 0x4E: mov eax, cr0; or eax, 0x80000000; mov cr0, eax (CR0.PG)
    0x0F, 0x20, 0xC0, 0x0D, 0x00, 0x00, 0x00, 0x80, 0x0F, 0x22, 0xC0,
    // 0x59: ljmp 0x0018:(PHYS_BASE + LM64_OFF = 0x8060)
    0xEA, 0x60, 0x80, 0x00, 0x00, 0x18, 0x00,
    // 0x60 (.code64): mov ax, 0x10; mov ds/es/ss, ax
    0x66, 0xB8, 0x10, 0x00, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0,
    // 0x6A: mov rsp, qword ptr [0x7010]; sub rsp, 8; xor rbp, rbp
    0x48, 0x8B, 0x24, 0x25, 0x10, 0x70, 0x00, 0x00, 0x48, 0x83, 0xEC, 0x08, 0x48, 0x31, 0xED,
    // 0x79: mov edi, dword ptr [0x7018]; mov rax, qword ptr [0x7008]; jmp rax
    0x8B, 0x3C, 0x25, 0x18, 0x70, 0x00, 0x00, 0x48, 0x8B, 0x04, 0x25, 0x08, 0x70, 0x00, 0x00, 0xFF,
    0xE0,
    // 0x8A (.balign 8 padding)
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 0x90 (__ap_gdt): null, 32-bit code (0x08), data (0x10), 64-bit code (0x18)
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x9A, 0xCF, 0x00,
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x92, 0xCF, 0x00,
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x9A, 0xAF, 0x00,
    // 0xB0 (__ap_gdt_desc): limit=31, base=PHYS_BASE + GDT_OFF (0x8090)
    0x1F, 0x00, 0x90, 0x80, 0x00, 0x00,
];

#[cfg(test)]
mod tests {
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
}
