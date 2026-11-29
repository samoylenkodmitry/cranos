use alloc::format;
use alloc::string::String;
use core::arch::{asm, naked_asm};
use core::sync::atomic::{AtomicBool, Ordering};

use crate::gdt::KERNEL_CS;
use crate::kprintln;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_lo: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_hi: u32,
    zero: u32,
}

impl IdtEntry {
    const fn missing() -> Self {
        Self {
            offset_lo: 0,
            selector: 0,
            ist: 0,
            type_attr: 0,
            offset_mid: 0,
            offset_hi: 0,
            zero: 0,
        }
    }

    fn interrupt_gate(handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector: KERNEL_CS,
            ist,
            type_attr: 0x8E, // Present, DPL=0, 64-bit Interrupt Gate
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }
}

#[repr(C, packed)]
struct IdtPointer {
    limit: u16,
    base: u64,
}

#[repr(C)]
pub struct ExceptionFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

/// Captured CPU exception state returned cleanly to Ring-0 sandbox callers instead of rebooting.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaultInfo {
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cr2: u64,
    pub rsp: u64,
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
}

impl FaultInfo {
    pub fn vector_name(&self) -> &'static str {
        exception_name(self.vector)
    }

    pub fn format_short(&self) -> String {
        format!(
            "{} (vec={} err={:#x}) RIP={:#018x} CR2={:#018x} RAX={:#x} RDI={:#x} RSI={:#x}",
            self.vector_name(),
            self.vector,
            self.error_code,
            self.rip,
            self.cr2,
            self.rax,
            self.rdi,
            self.rsi
        )
    }
}

fn exception_name(vec: u64) -> &'static str {
    match vec {
        0 => "#DE Divide Error",
        1 => "#DB Debug",
        2 => "NMI",
        3 => "#BP Breakpoint",
        6 => "#UD Invalid Opcode",
        7 => "#NM Device Not Available",
        8 => "#DF Double Fault",
        10 => "#TS Invalid TSS",
        11 => "#NP Segment Not Present",
        12 => "#SS Stack-Segment Fault",
        13 => "#GP General Protection Fault",
        14 => "#PF Page Fault",
        16 => "#MF x87 FPU Error",
        19 => "#XM SIMD Floating-Point",
        _ => "Exception",
    }
}

static mut IDT: [IdtEntry; 256] = [IdtEntry::missing(); 256];

// Core-0-only Ring-0 fault recovery trampoline state (accessed by naked asm via RIP-relative symbols).
#[unsafe(no_mangle)]
static FAULT_RECOVERY_ACTIVE: AtomicBool = AtomicBool::new(false);
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RIP: u64 = 0;
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RSP: u64 = 0;
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RBP: u64 = 0;
static mut LAST_FAULT: FaultInfo = FaultInfo {
    vector: 0,
    error_code: 0,
    rip: 0,
    cr2: 0,
    rsp: 0,
    rax: 0,
    rbx: 0,
    rcx: 0,
    rdx: 0,
    rsi: 0,
    rdi: 0,
};

/// Executes a native Ring-0 function pointer under hardware exception trapping.
/// If the callee triggers `#DE`, `#UD`, `#GP`, `#PF`, `#SS`, `#NM`, `#BP`, `#MF`, or `#XM`,
/// the IDT captures full CPU register state and unwinds cleanly back here with `Err(FaultInfo)`
/// instead of halting or rebooting the machine.
pub unsafe fn try_call_u64(
    func: extern "sysv64" fn(u64, u64, u64, u64) -> u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> Result<u64, FaultInfo> {
    let mut out_val = 0u64;
    let faulted = unsafe {
        try_call_trampoline(func as usize as u64, a0, a1, a2, a3, &mut out_val as *mut u64)
    };
    if faulted == 0 {
        Ok(out_val)
    } else {
        Err(unsafe { *(&raw const LAST_FAULT) })
    }
}

#[unsafe(naked)]
unsafe extern "sysv64" fn try_call_trampoline(
    func: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    out_val: *mut u64,
) -> u64 {
    naked_asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "push r9",
        "mov rbp, rsp",
        "lea rax, [rip + 2f]",
        "mov [rip + {resume_rip}], rax",
        "mov [rip + {resume_rsp}], rsp",
        "mov [rip + {resume_rbp}], rbp",
        "mov byte ptr [rip + {active}], 1",
        "mov rax, rdi",
        "mov rdi, rsi",
        "mov rsi, rdx",
        "mov rdx, rcx",
        "mov rcx, r8",
        "call rax",
        "mov byte ptr [rip + {active}], 0",
        "pop r9",
        "mov [r9], rax",
        "xor eax, eax",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
        "2:",
        "pop r9",
        "mov eax, 1",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
        resume_rip = sym FAULT_RESUME_RIP,
        resume_rsp = sym FAULT_RESUME_RSP,
        resume_rbp = sym FAULT_RESUME_RBP,
        active = sym FAULT_RECOVERY_ACTIVE,
    );
}

extern "C" fn exception_dispatch(frame: &mut ExceptionFrame) -> u64 {
    let cr2: u64;
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)) };

    // Recoverable Ring-0 sandbox fault: capture diagnostics and redirect iretq to recovery pad!
    if frame.vector != 8 && FAULT_RECOVERY_ACTIVE.swap(false, Ordering::AcqRel) {
        unsafe {
            *(&raw mut LAST_FAULT) = FaultInfo {
                vector: frame.vector,
                error_code: frame.error_code,
                rip: frame.rip,
                cr2,
                rsp: frame.rsp,
                rax: frame.rax,
                rbx: frame.rbx,
                rcx: frame.rcx,
                rdx: frame.rdx,
                rsi: frame.rsi,
                rdi: frame.rdi,
            };
            frame.rip = *(&raw const FAULT_RESUME_RIP);
            frame.rsp = *(&raw const FAULT_RESUME_RSP);
            frame.rbp = *(&raw const FAULT_RESUME_RBP);
            // Guarantee IF=0 and DF=0 on resume even if sandboxed code modified flags.
            frame.rflags = (frame.rflags & !((1 << 9) | (1 << 10))) | 0x002;
        }
        return 1;
    }

    let name = exception_name(frame.vector);
    kprintln!("\n=== CPU EXCEPTION: {} (vec={}) ===", name, frame.vector);
    kprintln!(
        "  RIP={:#018x} CS={:#x} RFLAGS={:#018x} ERR={:#x}",
        frame.rip,
        frame.cs,
        frame.rflags,
        frame.error_code
    );
    kprintln!("  RSP={:#018x} RBP={:#018x} CR2={:#018x}", frame.rsp, frame.rbp, cr2);
    kprintln!(
        "  RAX={:#018x} RBX={:#018x} RCX={:#018x} RDX={:#018x}",
        frame.rax,
        frame.rbx,
        frame.rcx,
        frame.rdx
    );
    kprintln!(
        "  RSI={:#018x} RDI={:#018x} R8 ={:#018x} R9 ={:#018x}",
        frame.rsi,
        frame.rdi,
        frame.r8,
        frame.r9
    );
    crate::power::restore_auto_fans();
    let msg = format!(
        "CPU EXCEPTION: {} (VEC={})\nRIP={:#018x} ERR={:#x}\nCR2={:#018x} RSP={:#018x}\nRAX={:#x} RBX={:#x} RCX={:#x} RDX={:#x}",
        name,
        frame.vector,
        frame.rip,
        frame.error_code,
        cr2,
        frame.rsp,
        frame.rax,
        frame.rbx,
        frame.rcx,
        frame.rdx
    );
    crate::fb::diag_panic_banner(&msg);
    kprintln!("Auto-rebooting in 12s...");
    crate::cpu::busy_wait_us(12_000_000);
    crate::cpu::reboot();
}

#[unsafe(naked)]
extern "C" fn common_exception_stub() {
    naked_asm!(
        "push rax",
        "push rbx",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push rbp",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov rbx, rsp",
        "mov rdi, rsp",
        "and rsp, -16",
        "call {handler}",
        "mov rsp, rbx",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "add rsp, 16",
        "iretq",
        handler = sym exception_dispatch,
    );
}

macro_rules! exc_no_err {
    ($name:ident, $vec:literal) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            naked_asm!(
                "push 0",
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym common_exception_stub,
            );
        }
    };
}

macro_rules! exc_with_err {
    ($name:ident, $vec:literal) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            naked_asm!(
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym common_exception_stub,
            );
        }
    };
}

exc_no_err!(isr_de, 0);
exc_no_err!(isr_db, 1);
exc_no_err!(isr_nmi, 2);
exc_no_err!(isr_bp, 3);
exc_no_err!(isr_ud, 6);
exc_no_err!(isr_nm, 7);
exc_with_err!(isr_df, 8);
exc_with_err!(isr_ts, 10);
exc_with_err!(isr_np, 11);
exc_with_err!(isr_ss, 12);
exc_with_err!(isr_gp, 13);
exc_with_err!(isr_pf, 14);
exc_no_err!(isr_mf, 16);
exc_no_err!(isr_xm, 19);

#[unsafe(naked)]
extern "C" fn isr_spurious() {
    naked_asm!("iretq");
}

/// Safe LAPIC interrupt handler (timer tick vector 0x40 + stray external vectors):
/// preserves all caller-saved registers, acknowledges LAPIC EOI, and returns cleanly.
#[unsafe(naked)]
extern "C" fn isr_lapic_eoi() {
    naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "push rax",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "and rsp, -16",
        "call {eoi}",
        "lea rsp, [rbp - 72]",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "pop rbp",
        "iretq",
        eoi = sym crate::smp::lapic_eoi,
    );
}

pub fn init() {
    unsafe {
        // Mask all legacy 8259A PIC IRQs before ever enabling interrupts for HLT idle.
        crate::serial::outb(0x21, 0xFF);
        crate::serial::outb(0xA1, 0xFF);

        IDT[0] = IdtEntry::interrupt_gate(isr_de as *const () as u64, 0);
        IDT[1] = IdtEntry::interrupt_gate(isr_db as *const () as u64, 0);
        IDT[2] = IdtEntry::interrupt_gate(isr_nmi as *const () as u64, 0);
        IDT[3] = IdtEntry::interrupt_gate(isr_bp as *const () as u64, 0);
        IDT[6] = IdtEntry::interrupt_gate(isr_ud as *const () as u64, 0);
        IDT[7] = IdtEntry::interrupt_gate(isr_nm as *const () as u64, 0);
        IDT[8] = IdtEntry::interrupt_gate(isr_df as *const () as u64, 1); // IST1
        IDT[10] = IdtEntry::interrupt_gate(isr_ts as *const () as u64, 0);
        IDT[11] = IdtEntry::interrupt_gate(isr_np as *const () as u64, 0);
        IDT[12] = IdtEntry::interrupt_gate(isr_ss as *const () as u64, 0);
        IDT[13] = IdtEntry::interrupt_gate(isr_gp as *const () as u64, 0);
        IDT[14] = IdtEntry::interrupt_gate(isr_pf as *const () as u64, 0);
        IDT[16] = IdtEntry::interrupt_gate(isr_mf as *const () as u64, 0);
        IDT[19] = IdtEntry::interrupt_gate(isr_xm as *const () as u64, 0);

        let eoi_addr = isr_lapic_eoi as *const () as u64;
        for vec in 32..=254usize {
            IDT[vec] = IdtEntry::interrupt_gate(eoi_addr, 0);
        }
        IDT[0xFF] = IdtEntry::interrupt_gate(isr_spurious as *const () as u64, 0);
        load();
    }
}

pub fn load() {
    unsafe {
        let idtr = IdtPointer {
            limit: (core::mem::size_of_val(&*(&raw const IDT)) - 1) as u16,
            base: &raw const IDT as u64,
        };
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    }
}
