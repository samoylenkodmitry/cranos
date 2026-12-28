//! Pure x86-64 Global Descriptor Table (GDT), Task State Segment (TSS), and segment selector
//! definitions and encoders.

/// Ring-0 64-bit code segment selector (`0x08`).
pub const KERNEL_CS: u16 = 0x08;
/// Ring-0 64-bit data/stack segment selector (`0x10`).
pub const KERNEL_DS: u16 = 0x10;
/// 64-bit Task State Segment selector (`0x18`, occupies 2 GDT slots).
pub const TSS_SELECTOR: u16 = 0x18;
/// Ring-3 64-bit data/stack segment selector (`0x28 | 3 = 0x2B`).
pub const USER_DS: u16 = 0x28 | 3;
/// Ring-3 64-bit code segment selector (`0x30 | 3 = 0x33`).
pub const USER_CS: u16 = 0x30 | 3;

/// Raw GDT entry: 64-bit kernel code (`L=1, P=1, DPL=0, S=1, Type=0xA`).
pub const GDT_KERNEL_CODE64: u64 = 0x00AF_9A00_0000_FFFF;
/// Raw GDT entry: 64-bit kernel data (`P=1, DPL=0, S=1, Type=0x2`).
pub const GDT_KERNEL_DATA64: u64 = 0x00CF_9200_0000_FFFF;
/// Raw GDT entry: 64-bit user data (`P=1, DPL=3, S=1, Type=0x2`).
pub const GDT_USER_DATA64: u64 = 0x00CF_F200_0000_FFFF;
/// Raw GDT entry: 64-bit user code (`L=1, P=1, DPL=3, S=1, Type=0xA`).
pub const GDT_USER_CODE64: u64 = 0x00AF_FA00_0000_FFFF;

/// Architectural 10-byte `LGDT`/`LIDT` pseudo-descriptor operand.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorTablePointer {
    /// Table byte limit (`size_in_bytes - 1`).
    pub limit: u16,
    /// Linear base address of the descriptor table.
    pub base: u64,
}

/// Architectural 104-byte 64-bit x86-64 Task State Segment (`TSS`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct TaskStateSegment {
    /// Reserved field (0).
    pub reserved1: u32,
    /// Privilege-level stack pointers (`RSP0`, `RSP1`, `RSP2`).
    pub rsp: [u64; 3],
    /// Reserved field (0).
    pub reserved2: u64,
    /// Interrupt Stack Table entries (`IST1..=IST7`).
    pub ist: [u64; 7],
    /// Reserved field (0).
    pub reserved3: u64,
    /// Reserved field (0).
    pub reserved4: u16,
    /// Offset from TSS base to the I/O permission bitmap.
    pub iomap_base: u16,
}

impl TaskStateSegment {
    /// Creates a zeroed 64-bit TSS with `iomap_base` pointing past the end of the TSS (no I/O bitmap).
    pub const fn empty() -> Self {
        Self {
            reserved1: 0,
            rsp: [0; 3],
            reserved2: 0,
            ist: [0; 7],
            reserved3: 0,
            reserved4: 0,
            iomap_base: core::mem::size_of::<Self>() as u16,
        }
    }
}

/// Encodes a 16-byte 64-bit available TSS descriptor (`(low_qword, high_qword)`) for `tss_addr`
/// and `tss_limit` (`size_of::<TaskStateSegment>() - 1`).
pub const fn encode_tss_descriptor(tss_addr: u64, tss_limit: u64) -> (u64, u64) {
    let low = (tss_limit & 0xFFFF)
        | ((tss_addr & 0x00FF_FFFF) << 16)
        | (0x89u64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((tss_addr >> 24) & 0xFF) << 56);
    let high = tss_addr >> 32;
    (low, high)
}

/// Builds the standard 7-slot CranOS 64-bit GDT with the TSS slots populated for `tss_addr`.
pub const fn build_standard_gdt(tss_addr: u64) -> [u64; 7] {
    let (tss_low, tss_high) = encode_tss_descriptor(
        tss_addr,
        (core::mem::size_of::<TaskStateSegment>() - 1) as u64,
    );
    [
        0,
        GDT_KERNEL_CODE64,
        GDT_KERNEL_DATA64,
        tss_low,
        tss_high,
        GDT_USER_DATA64,
        GDT_USER_CODE64,
    ]
}

/// Computes a 16-byte-aligned stack top pointer for a buffer starting at `base` of length `size`.
pub const fn aligned_stack_top(base: u64, size: u64) -> u64 {
    (base.wrapping_add(size)) & !0xFu64
}
