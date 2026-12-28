//! Pure x86-64 Interrupt Descriptor Table (IDT) gate codecs, architectural exception stack
//! frame layout, and CPU fault classification helpers.

use alloc::string::String;

use cranos_runtime::kernel_core_npt_fat32_hotpath::{FaultShortInput, format_fault_short};

/// 64-bit Present, DPL=0 Interrupt Gate type/attribute byte (`0x8E`).
pub const IDT_GATE_INTERRUPT_DPL0: u8 = 0x8E;
/// 64-bit Present, DPL=3 User-callable Interrupt Gate type/attribute byte (`0xEE`).
pub const IDT_GATE_INTERRUPT_DPL3: u8 = 0xEE;

/// Architectural 16-byte x86-64 Interrupt Descriptor Table entry.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdtEntry {
    /// Bits `[15:0]` of the handler entry-point linear address.
    pub offset_lo: u16,
    /// Code segment selector (`KERNEL_CS`).
    pub selector: u16,
    /// Interrupt Stack Table index (`0..=7`, 0 = current stack).
    pub ist: u8,
    /// Gate type, DPL, and Present bit (`0x8E` / `0xEE`).
    pub type_attr: u8,
    /// Bits `[31:16]` of the handler entry-point linear address.
    pub offset_mid: u16,
    /// Bits `[63:32]` of the handler entry-point linear address.
    pub offset_hi: u32,
    /// Reserved (must be zero).
    pub zero: u32,
}

impl IdtEntry {
    /// Creates a non-present (zeroed) IDT entry.
    pub const fn missing() -> Self {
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

    /// Creates a DPL=0 64-bit interrupt gate targeting `handler` with code `selector` and `ist`.
    pub const fn interrupt_gate(selector: u16, handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector,
            ist,
            type_attr: IDT_GATE_INTERRUPT_DPL0,
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }

    /// Creates a DPL=3 user-callable 64-bit interrupt gate targeting `handler`.
    pub const fn user_interrupt_gate(selector: u16, handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector,
            ist,
            type_attr: IDT_GATE_INTERRUPT_DPL3,
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }

    /// Reconstructs the 64-bit handler entry-point address encoded in this gate.
    pub const fn handler_addr(&self) -> u64 {
        (self.offset_lo as u64) | ((self.offset_mid as u64) << 16) | ((self.offset_hi as u64) << 32)
    }
}

/// Register frame pushed on the stack by CranOS's x86-64 exception entry stubs.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionFrame {
    /// Saved `r15`.
    pub r15: u64,
    /// Saved `r14`.
    pub r14: u64,
    /// Saved `r13`.
    pub r13: u64,
    /// Saved `r12`.
    pub r12: u64,
    /// Saved `r11`.
    pub r11: u64,
    /// Saved `r10`.
    pub r10: u64,
    /// Saved `r9`.
    pub r9: u64,
    /// Saved `r8`.
    pub r8: u64,
    /// Saved `rbp`.
    pub rbp: u64,
    /// Saved `rdi`.
    pub rdi: u64,
    /// Saved `rsi`.
    pub rsi: u64,
    /// Saved `rdx`.
    pub rdx: u64,
    /// Saved `rcx`.
    pub rcx: u64,
    /// Saved `rbx`.
    pub rbx: u64,
    /// Saved `rax`.
    pub rax: u64,
    /// Exception vector number (`0..255`).
    pub vector: u64,
    /// Architectural error code (or `0` for vectors without an error code).
    pub error_code: u64,
    /// Faulting instruction pointer pushed by the CPU.
    pub rip: u64,
    /// Code segment selector pushed by the CPU.
    pub cs: u64,
    /// `RFLAGS` pushed by the CPU.
    pub rflags: u64,
    /// Interrupted stack pointer pushed by the CPU.
    pub rsp: u64,
    /// Stack segment selector pushed by the CPU.
    pub ss: u64,
}

/// Captured CPU exception state returned cleanly to Ring-0 sandbox callers instead of rebooting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultInfo {
    /// Exception vector number.
    pub vector: u64,
    /// Hardware error code.
    pub error_code: u64,
    /// Faulting instruction pointer.
    pub rip: u64,
    /// Linear faulting address (`CR2` on `#PF`).
    pub cr2: u64,
    /// Stack pointer at fault time.
    pub rsp: u64,
    /// `RAX` register at fault time.
    pub rax: u64,
    /// `RBX` register at fault time.
    pub rbx: u64,
    /// `RCX` register at fault time.
    pub rcx: u64,
    /// `RDX` register at fault time.
    pub rdx: u64,
    /// `RSI` register at fault time.
    pub rsi: u64,
    /// `RDI` register at fault time.
    pub rdi: u64,
}

impl FaultInfo {
    /// Returns the human-readable x86-64 exception mnemonic and description.
    pub fn vector_name(&self) -> &'static str {
        exception_name(self.vector)
    }

    /// Formats a compact one-line diagnostic summary of the captured CPU fault.
    pub fn format_short(&self) -> String {
        format_fault_short(&FaultShortInput {
            vector_name: self.vector_name(),
            vector: self.vector,
            error_code: self.error_code,
            rip: self.rip,
            cr2: self.cr2,
            rax: self.rax,
            rdi: self.rdi,
            rsi: self.rsi,
        })
    }
}

/// Maps an x86-64 architectural exception vector (plus CranOS preemptive timeout `0x40`) to its label.
pub const fn exception_name(vec: u64) -> &'static str {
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
        0x40 => "#TIMEOUT Preemptive Time-Slice Limit",
        _ => "Exception",
    }
}
