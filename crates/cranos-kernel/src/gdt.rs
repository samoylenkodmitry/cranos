use core::arch::asm;

use cranos_x86::descriptors::{
    DescriptorTablePointer, GDT_KERNEL_CODE64, GDT_KERNEL_DATA64, GDT_USER_CODE64, GDT_USER_DATA64,
    TSS_SELECTOR, TaskStateSegment, aligned_stack_top, encode_tss_descriptor,
};
pub use cranos_x86::descriptors::{KERNEL_CS, KERNEL_DS, USER_CS, USER_DS};

static mut DOUBLE_FAULT_STACK: [u8; 32 * 1024] = [0; 32 * 1024];
static mut RING3_TRAP_STACK: [u8; 32 * 1024] = [0; 32 * 1024];

static mut TSS: TaskStateSegment = TaskStateSegment::empty();

// Null, Kernel Code 64, Kernel Data 64, TSS (16 bytes = 2 slots), User Data 64 (DPL=3), User Code 64 (DPL=3)
static mut GDT: [u64; 7] = [
    0,
    GDT_KERNEL_CODE64,
    GDT_KERNEL_DATA64,
    0,
    0,
    GDT_USER_DATA64,
    GDT_USER_CODE64,
];

pub fn init() {
    unsafe {
        TSS.rsp[0] = aligned_stack_top(&raw const RING3_TRAP_STACK as *const u8 as u64, 32 * 1024);
        TSS.ist[0] =
            aligned_stack_top(&raw const DOUBLE_FAULT_STACK as *const u8 as u64, 32 * 1024);

        let tss_addr = &raw const TSS as u64;
        let tss_limit = (core::mem::size_of::<TaskStateSegment>() - 1) as u64;
        let (low, high) = encode_tss_descriptor(tss_addr, tss_limit);
        GDT[3] = low;
        GDT[4] = high;

        let gdtr = DescriptorTablePointer {
            limit: (core::mem::size_of::<[u64; 7]>() - 1) as u16,
            base: &raw const GDT as u64,
        };

        asm!(
            "lgdt [{gdtr}]",
            "push {cs}",
            "lea rax, [rip + 2f]",
            "push rax",
            "retfq",
            "2:",
            "mov ax, {ds}",
            "mov ds, ax",
            "mov es, ax",
            "mov ss, ax",
            "xor ax, ax",
            "mov fs, ax",
            "mov gs, ax",
            "ltr {tss:x}",
            gdtr = in(reg) &gdtr,
            cs = const KERNEL_CS as u64,
            ds = const KERNEL_DS,
            tss = in(reg) TSS_SELECTOR,
            out("rax") _,
        );
    }
}

/// Loads the shared GDT (without TSS reload) on an Application Processor.
pub fn load_ap() {
    unsafe {
        let gdtr = DescriptorTablePointer {
            limit: (core::mem::size_of::<[u64; 7]>() - 1) as u16,
            base: &raw const GDT as u64,
        };
        asm!(
            "lgdt [{gdtr}]",
            "push {cs}",
            "lea rax, [rip + 2f]",
            "push rax",
            "retfq",
            "2:",
            "mov ax, {ds}",
            "mov ds, ax",
            "mov es, ax",
            "mov ss, ax",
            "xor ax, ax",
            "mov fs, ax",
            "mov gs, ax",
            gdtr = in(reg) &gdtr,
            cs = const KERNEL_CS as u64,
            ds = const KERNEL_DS,
            out("rax") _,
        );
    }
}
