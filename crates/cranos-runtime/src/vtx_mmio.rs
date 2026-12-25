//! Hardware-independent Intel VT-x MMIO instruction decoder, VM-entry interrupt-window
//! injector, and CRC32-verified CoW guest snapshot / fork descriptor (`CRNVTXS1`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `#![no_std]` compatible) so every x86-64
//! `MOV`/`MOVZX` MMIO encoding, VM-entry interrupt-injection state transition, and binary
//! snapshot serialization invariant is thoroughly verified by host integration tests before
//! executing in Ring 0 (`cranos-kernel::vtx`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, GuestMode, VmcsGuestSegment, VmcsGuestState,
    VmxCapabilities, is_canonical_addr,
};

// ============================================================================
// VMX Interrupt-Window & Guest Interruptibility Architectural Constants
// ============================================================================

/// Primary processor-based VM-execution control bit 2: exit when guest becomes interruptible.
pub const PROC_INTERRUPT_WINDOW_EXITING: u32 = 1 << 2;
/// Primary processor-based VM-execution control bit 22: exit when NMI blocking clears.
pub const PROC_NMI_WINDOW_EXITING: u32 = 1 << 22;
/// Guest `RFLAGS.IF` (bit 9): maskable external interrupts enabled.
pub const RFLAGS_IF_BIT: u64 = 1 << 9;
/// VMCS guest interruptibility bit 0: blocking by `STI`.
pub const INTR_BLOCK_STI: u32 = 1 << 0;
/// VMCS guest interruptibility bit 1: blocking by `MOV SS` / `POP SS`.
pub const INTR_BLOCK_MOV_SS: u32 = 1 << 1;
/// VMCS guest interruptibility bit 3: blocking by NMI.
pub const INTR_BLOCK_NMI: u32 = 1 << 3;

// ============================================================================
// x86-64 MMIO Instruction Decoder (`decode_mmio_insn`)
// ============================================================================

/// Architectural x86-64 64-bit general-purpose register index (`0..=15`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioReg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl MmioReg {
    /// Converts a 4-bit x86-64 ModRM/REX register encoding (`0..=15`) into [`MmioReg`].
    pub const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Self::Rax),
            1 => Some(Self::Rcx),
            2 => Some(Self::Rdx),
            3 => Some(Self::Rbx),
            4 => Some(Self::Rsp),
            5 => Some(Self::Rbp),
            6 => Some(Self::Rsi),
            7 => Some(Self::Rdi),
            8 => Some(Self::R8),
            9 => Some(Self::R9),
            10 => Some(Self::R10),
            11 => Some(Self::R11),
            12 => Some(Self::R12),
            13 => Some(Self::R13),
            14 => Some(Self::R14),
            15 => Some(Self::R15),
            _ => None,
        }
    }

    /// Returns the architectural register index (`0..=15`).
    pub const fn index(self) -> usize {
        self as u8 as usize
    }
}

/// Memory operand width of a decoded MMIO load or store (`1`, `2`, `4`, or `8` bytes).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioWidth {
    Byte1 = 1,
    Word2 = 2,
    Dword4 = 4,
    Qword8 = 8,
}

impl MmioWidth {
    /// Access width in bytes.
    pub const fn bytes(self) -> u8 {
        self as u8
    }

    /// Low-bit value mask for this access width.
    pub const fn mask(self) -> u64 {
        match self {
            Self::Byte1 => 0xFF,
            Self::Word2 => 0xFFFF,
            Self::Dword4 => 0xFFFF_FFFF,
            Self::Qword8 => u64::MAX,
        }
    }
}

/// Fail-closed reason why guest instruction bytes could not be decoded as a supported MMIO `MOV`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioDecodeError {
    Empty,
    Truncated,
    TooLong,
    UnsupportedPrefix(u8),
    UnsupportedOpcode(u8),
    UnsupportedTwoByteOpcode(u8),
    RegisterOperandNotMemory,
    UnsupportedModRmExtension(u8),
    LegacyHighByteRegUnsupported,
}

/// Decoded 64-bit guest MMIO `MOV` / `MOVZX` memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmioAccess {
    /// `true` for MMIO store (`MOV [mem], reg/imm`), `false` for MMIO load (`MOV/MOVZX reg, [mem]`).
    pub is_write: bool,
    /// Memory bus access width (`1`, `2`, `4`, or `8` bytes).
    pub width: MmioWidth,
    /// Destination register write width for loads (differs from `width` on `MOVZX`).
    pub dest_width: MmioWidth,
    /// Source register (on register stores) or destination register (on loads).
    pub reg: Option<MmioReg>,
    /// Immediate value for `0xC6 /0` and `0xC7 /0` immediate MMIO stores.
    pub imm: Option<u64>,
    /// `true` for `0F B6` / `0F B7` `MOVZX` loads.
    pub zero_extend: bool,
    /// Total decoded instruction length in bytes (`1..=15`).
    pub insn_len: u8,
}

/// Decodes a 64-bit x86-64 guest MMIO load or store instruction (`MOV` `0x88`/`0x89`/`0x8A`/`0x8B`,
/// `MOV imm` `0xC6 /0`/`0xC7 /0`, and `MOVZX` `0x0F 0xB6`/`0x0F 0xB7`) with full support for
/// `0x66`, `0x67`, segment overrides, `REX.W/R/X/B`, ModRM, SIB, disp8/disp32, and RIP-relative
/// addressing. Fails closed on truncated, overlong (>15 B), register-only, or unsupported opcodes.
pub const fn decode_mmio_insn(bytes: &[u8]) -> Result<MmioAccess, MmioDecodeError> {
    if bytes.is_empty() {
        return Err(MmioDecodeError::Empty);
    }
    let limit = if bytes.len() > 15 { 15 } else { bytes.len() };
    let mut pos = 0usize;
    let mut op_size_66 = false;

    // 1. Legacy prefixes (Group 1..4). Reject LOCK (0xF0) and REP/REPNE (0xF2/0xF3).
    while pos < limit {
        match bytes[pos] {
            0x66 => {
                op_size_66 = true;
                pos += 1;
            }
            0x67 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                pos += 1;
            }
            p @ (0xF0 | 0xF2 | 0xF3) => return Err(MmioDecodeError::UnsupportedPrefix(p)),
            _ => break,
        }
    }

    // 2. Optional REX prefix (0x40..=0x4F).
    let mut rex_present = false;
    let mut rex_w = false;
    let mut rex_r = false;
    if pos < limit && (bytes[pos] & 0xF0) == 0x40 {
        let rex = bytes[pos];
        rex_present = true;
        rex_w = (rex & 0x08) != 0;
        rex_r = (rex & 0x04) != 0;
        pos += 1;
    }

    if pos >= limit {
        return Err(MmioDecodeError::Truncated);
    }
    let op = bytes[pos];
    pos += 1;

    let default_width = if rex_w {
        MmioWidth::Qword8
    } else if op_size_66 {
        MmioWidth::Word2
    } else {
        MmioWidth::Dword4
    };

    let (is_write, width, dest_width, zero_extend, imm_bytes, expects_reg_ext0, byte_reg_operand) =
        match op {
            0x88 => (
                true,
                MmioWidth::Byte1,
                MmioWidth::Byte1,
                false,
                0usize,
                false,
                true,
            ),
            0x89 => (true, default_width, default_width, false, 0, false, false),
            0x8A => (
                false,
                MmioWidth::Byte1,
                MmioWidth::Byte1,
                false,
                0,
                false,
                true,
            ),
            0x8B => (false, default_width, default_width, false, 0, false, false),
            0xC6 => (
                true,
                MmioWidth::Byte1,
                MmioWidth::Byte1,
                false,
                1,
                true,
                false,
            ),
            0xC7 => {
                let ib = if op_size_66 && !rex_w { 2 } else { 4 };
                (true, default_width, default_width, false, ib, true, false)
            }
            0x0F => {
                if pos >= limit {
                    return Err(MmioDecodeError::Truncated);
                }
                let op2 = bytes[pos];
                pos += 1;
                match op2 {
                    0xB6 => (
                        false,
                        MmioWidth::Byte1,
                        default_width,
                        true,
                        0,
                        false,
                        false,
                    ),
                    0xB7 => (
                        false,
                        MmioWidth::Word2,
                        default_width,
                        true,
                        0,
                        false,
                        false,
                    ),
                    other => return Err(MmioDecodeError::UnsupportedTwoByteOpcode(other)),
                }
            }
            other => return Err(MmioDecodeError::UnsupportedOpcode(other)),
        };

    // 3. ModRM byte.
    if pos >= limit {
        return Err(MmioDecodeError::Truncated);
    }
    let modrm = bytes[pos];
    pos += 1;
    let mod_bits = (modrm >> 6) & 0x3;
    let reg_low = (modrm >> 3) & 0x7;
    let rm_bits = modrm & 0x7;

    if mod_bits == 0x3 {
        return Err(MmioDecodeError::RegisterOperandNotMemory);
    }
    if expects_reg_ext0 && reg_low != 0 {
        return Err(MmioDecodeError::UnsupportedModRmExtension(reg_low));
    }
    if byte_reg_operand && !rex_present && reg_low >= 4 {
        return Err(MmioDecodeError::LegacyHighByteRegUnsupported);
    }

    let reg = if expects_reg_ext0 {
        None
    } else {
        let idx = reg_low | if rex_r { 8 } else { 0 };
        MmioReg::from_index(idx)
    };

    // 4. Optional SIB byte + displacement.
    let disp_bytes = if rm_bits == 4 {
        if pos >= limit {
            return Err(MmioDecodeError::Truncated);
        }
        let sib = bytes[pos];
        pos += 1;
        let sib_base = sib & 0x7;
        match mod_bits {
            0 if sib_base == 5 => 4usize,
            0 => 0,
            1 => 1,
            2 => 4,
            _ => return Err(MmioDecodeError::RegisterOperandNotMemory),
        }
    } else {
        match mod_bits {
            0 if rm_bits == 5 => 4usize, // RIP-relative disp32
            0 => 0,
            1 => 1,
            2 => 4,
            _ => return Err(MmioDecodeError::RegisterOperandNotMemory),
        }
    };

    if pos + disp_bytes > limit {
        return Err(if pos + disp_bytes > 15 {
            MmioDecodeError::TooLong
        } else {
            MmioDecodeError::Truncated
        });
    }
    pos += disp_bytes;

    // 5. Optional immediate operand (0xC6 /0 or 0xC7 /0).
    let imm = if imm_bytes == 0 {
        None
    } else {
        if pos + imm_bytes > limit {
            return Err(if pos + imm_bytes > 15 {
                MmioDecodeError::TooLong
            } else {
                MmioDecodeError::Truncated
            });
        }
        let val = match imm_bytes {
            1 => bytes[pos] as u64,
            2 => u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as u64,
            4 => {
                let raw = u32::from_le_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]);
                if rex_w {
                    // `48 C7` sign-extends imm32 to 64 bits.
                    (raw as i32 as i64) as u64
                } else {
                    raw as u64
                }
            }
            _ => return Err(MmioDecodeError::Truncated),
        };
        pos += imm_bytes;
        Some(val)
    };

    if pos > 15 {
        return Err(MmioDecodeError::TooLong);
    }

    Ok(MmioAccess {
        is_write,
        width,
        dest_width,
        reg,
        imm,
        zero_extend,
        insn_len: pos as u8,
    })
}

/// Applies a loaded MMIO bus `value` onto `old_reg` according to x86-64 architectural
/// partial-register rules (8/16-bit preserve upper bits; 32-bit zero-extends to 64 bits;
/// `MOVZX` zero-extends source `width` into `dest_width`).
pub const fn apply_mmio_load(old_reg: u64, value: u64, access: &MmioAccess) -> u64 {
    let loaded = value & access.width.mask();
    match access.dest_width {
        MmioWidth::Byte1 => (old_reg & !0xFF) | (loaded & 0xFF),
        MmioWidth::Word2 => (old_reg & !0xFFFF) | (loaded & 0xFFFF),
        MmioWidth::Dword4 => loaded & 0xFFFF_FFFF,
        MmioWidth::Qword8 => loaded,
    }
}

/// Extracts the bus write value from `reg_val` or `access.imm`, masked to `access.width`.
pub const fn extract_mmio_store(reg_val: u64, access: &MmioAccess) -> u64 {
    let raw = match access.imm {
        Some(v) => v,
        None => reg_val,
    };
    raw & access.width.mask()
}

// ============================================================================
// VM-Entry Interrupt Injection & Window State Machine
// ============================================================================

/// Errors returned when validating virtual interrupt vectors or encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxIrqError {
    /// Vectors `0..=31` are reserved for architectural CPU exceptions, not external IRQs.
    ReservedExceptionVector(u8),
}

/// Intel VM-entry interruption type (`VM_ENTRY_INTR_INFO[10:8]`, SDM Table 25-17).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmIntrType {
    ExternalInterrupt = 0,
    Nmi = 2,
    HardwareException = 3,
    SoftwareInterrupt = 4,
}

/// Typed `VMCS[VmEntryIntrInfo]` (`0x4016`) payload for injecting one virtual event on VM-entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmEntryIntrInfo {
    pub vector: u8,
    pub intr_type: VmIntrType,
    pub deliver_error_code: bool,
    pub error_code: Option<u32>,
}

impl VmEntryIntrInfo {
    /// Constructs a valid external interrupt injection descriptor for vector `32..=255`.
    pub const fn external_irq(vector: u8) -> Result<Self, VtxIrqError> {
        if vector < 32 {
            return Err(VtxIrqError::ReservedExceptionVector(vector));
        }
        Ok(Self {
            vector,
            intr_type: VmIntrType::ExternalInterrupt,
            deliver_error_code: false,
            error_code: None,
        })
    }

    /// Constructs a valid NMI injection descriptor (`vector = 2`, `type = 2`).
    pub const fn nmi() -> Self {
        Self {
            vector: 2,
            intr_type: VmIntrType::Nmi,
            deliver_error_code: false,
            error_code: None,
        }
    }

    /// Encodes this descriptor into the 32-bit `VM_ENTRY_INTR_INFO` field (`valid = bit 31`).
    pub const fn encode(self) -> u32 {
        (self.vector as u32)
            | ((self.intr_type as u32) << 8)
            | ((self.deliver_error_code as u32) << 11)
            | (1u32 << 31)
    }

    /// Decodes a raw 32-bit `VM_ENTRY_INTR_INFO` or `IDT_VECTORING_INFO` field when `valid = 1`.
    pub const fn decode(raw: u32) -> Option<Self> {
        if (raw & (1u32 << 31)) == 0 || (raw & 0x7FFF_F000) != 0 {
            return None;
        }
        let intr_type = match (raw >> 8) & 0x7 {
            0 => VmIntrType::ExternalInterrupt,
            2 => VmIntrType::Nmi,
            3 => VmIntrType::HardwareException,
            4 => VmIntrType::SoftwareInterrupt,
            _ => return None,
        };
        let deliver_error_code = (raw & (1u32 << 11)) != 0;
        Some(Self {
            vector: (raw & 0xFF) as u8,
            intr_type,
            deliver_error_code,
            error_code: None,
        })
    }
}

/// Snapshot of guest interruptibility read from VMCS before choosing an injection action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestIrqWindowState {
    pub guest_rflags: u64,
    pub interruptibility_state: u32,
    pub activity_state: u32,
}

impl GuestIrqWindowState {
    /// Returns `true` when the guest can accept a maskable external interrupt on the next VM-entry.
    pub const fn can_inject_external_irq(self) -> bool {
        (self.guest_rflags & RFLAGS_IF_BIT) != 0
            && (self.interruptibility_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
    }

    /// Returns `true` when the guest can accept an NMI on the next VM-entry.
    pub const fn can_inject_nmi(self) -> bool {
        (self.interruptibility_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS | INTR_BLOCK_NMI)) == 0
    }
}

/// Action returned by [`VtxIrqInjector::next_action`] prior to `VMLAUNCH` / `VMRESUME`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrqInjectAction {
    /// No pending virtual interrupts; clear window-exiting controls.
    None,
    /// Inject `info` via `VmcsField::VmEntryIntrInfo` (with optional window-exiting for remaining
    /// queued events via `more_pending_window_bits`).
    Inject {
        info: VmEntryIntrInfo,
        more_pending_window_bits: u32,
    },
    /// Guest cannot accept a maskable IRQ right now; enable `PROC_INTERRUPT_WINDOW_EXITING`.
    RequestInterruptWindow,
    /// Guest cannot accept an NMI right now; enable `PROC_NMI_WINDOW_EXITING`.
    RequestNmiWindow,
}

/// Allocation-free virtual interrupt queue and VM-entry injection state machine.
///
/// Delivers NMIs ahead of maskable external IRQs (`32..=255`) and drains external IRQs in
/// architectural x86 APIC priority order (highest vector first), requesting VMX interrupt-window
/// or NMI-window exits whenever the guest is temporarily non-interruptible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxIrqInjector {
    pending_irqs: [u64; 4],
    pending_nmi: bool,
}

impl VtxIrqInjector {
    /// Creates an empty virtual interrupt injector.
    pub const fn new() -> Self {
        Self {
            pending_irqs: [0; 4],
            pending_nmi: false,
        }
    }

    /// Restores an injector from raw snapshot bitmap words and NMI flag.
    pub const fn from_raw(pending_irqs: [u64; 4], pending_nmi: bool) -> Self {
        // Mask off reserved exception vectors 0..=31 in word 0.
        let mut masked = pending_irqs;
        masked[0] &= !0xFFFF_FFFFu64;
        Self {
            pending_irqs: masked,
            pending_nmi,
        }
    }

    /// Returns the raw 256-bit pending external IRQ bitmap (`vectors 32..=255`).
    pub const fn raw_pending_irqs(&self) -> [u64; 4] {
        self.pending_irqs
    }

    /// Returns `true` when an NMI is queued.
    pub const fn pending_nmi(&self) -> bool {
        self.pending_nmi
    }

    /// Queues one maskable external interrupt vector (`32..=255`).
    /// Returns `Ok(true)` if newly latched or `Ok(false)` if already pending.
    pub fn enqueue_external_irq(&mut self, vector: u8) -> Result<bool, VtxIrqError> {
        if vector < 32 {
            return Err(VtxIrqError::ReservedExceptionVector(vector));
        }
        let word = (vector >> 6) as usize;
        let bit = 1u64 << (vector & 63);
        let was_set = (self.pending_irqs[word] & bit) != 0;
        self.pending_irqs[word] |= bit;
        Ok(!was_set)
    }

    /// Queues one pending virtual NMI. Returns `true` if newly latched.
    pub fn enqueue_nmi(&mut self) -> bool {
        let was = self.pending_nmi;
        self.pending_nmi = true;
        !was
    }

    /// Re-queues an interrupted delivery captured from `VMCS[IdtVectoringInfo]`.
    pub fn requeue_aborted_injection(&mut self, info: VmEntryIntrInfo) {
        match info.intr_type {
            VmIntrType::Nmi => {
                self.pending_nmi = true;
            }
            VmIntrType::ExternalInterrupt if info.vector >= 32 => {
                let _ = self.enqueue_external_irq(info.vector);
            }
            _ => {}
        }
    }

    /// Returns `true` when any external IRQ or NMI is queued.
    pub const fn has_pending(&self) -> bool {
        self.pending_nmi
            || (self.pending_irqs[0]
                | self.pending_irqs[1]
                | self.pending_irqs[2]
                | self.pending_irqs[3])
                != 0
    }

    /// Total number of queued virtual interrupts (distinct external vectors + NMI).
    pub const fn pending_count(&self) -> usize {
        (self.pending_irqs[0].count_ones()
            + self.pending_irqs[1].count_ones()
            + self.pending_irqs[2].count_ones()
            + self.pending_irqs[3].count_ones()) as usize
            + (self.pending_nmi as usize)
    }

    /// Returns the VMX proc-based window-exiting control bits needed for any still-pending events.
    pub const fn desired_window_bits(&self) -> u32 {
        let mut bits = 0u32;
        if self.pending_nmi {
            bits |= PROC_NMI_WINDOW_EXITING;
        }
        if (self.pending_irqs[0]
            | self.pending_irqs[1]
            | self.pending_irqs[2]
            | self.pending_irqs[3])
            != 0
        {
            bits |= PROC_INTERRUPT_WINDOW_EXITING;
        }
        bits
    }

    /// Decides the next VM-entry injection or window-exiting action from `state`.
    pub fn next_action(&mut self, state: GuestIrqWindowState) -> IrqInjectAction {
        if self.pending_nmi {
            if state.can_inject_nmi() {
                self.pending_nmi = false;
                return IrqInjectAction::Inject {
                    info: VmEntryIntrInfo::nmi(),
                    more_pending_window_bits: self.desired_window_bits(),
                };
            }
            return IrqInjectAction::RequestNmiWindow;
        }

        if let Some(vec) = self.peek_highest_external_irq() {
            if state.can_inject_external_irq() {
                self.clear_external_irq(vec);
                let info = VmEntryIntrInfo {
                    vector: vec,
                    intr_type: VmIntrType::ExternalInterrupt,
                    deliver_error_code: false,
                    error_code: None,
                };
                return IrqInjectAction::Inject {
                    info,
                    more_pending_window_bits: self.desired_window_bits(),
                };
            }
            return IrqInjectAction::RequestInterruptWindow;
        }

        IrqInjectAction::None
    }

    fn peek_highest_external_irq(&self) -> Option<u8> {
        for word_idx in (0..4usize).rev() {
            let word = self.pending_irqs[word_idx];
            if word != 0 {
                let bit = 63 - word.leading_zeros() as usize;
                let vec = (word_idx * 64 + bit) as u8;
                if vec >= 32 {
                    return Some(vec);
                }
            }
        }
        None
    }

    fn clear_external_irq(&mut self, vector: u8) {
        let word = (vector >> 6) as usize;
        let bit = 1u64 << (vector & 63);
        self.pending_irqs[word] &= !bit;
    }
}

// ============================================================================
// CRC32-Verified VT-x Guest Snapshot & CoW Fork Descriptor (`CRNVTXS1`)
// ============================================================================

/// Magic header for serialized Intel VT-x guest snapshots (`CRNVTXS1`).
pub const VTX_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXS1";
/// Binary schema version for [`VtxGuestSnapshot`].
pub const VTX_SNAPSHOT_VERSION: u32 = 1;

/// Standard IEEE 802.3 CRC32 (`0xEDB8_8320`) used for [`VtxGuestSnapshot`] integrity checks.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Errors returned while decoding or validating a [`VtxGuestSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidGuestMode(u8),
    NonCanonicalAddress,
    MisalignedDirtyGpa,
    ExcessiveDirtyPageCount,
}

/// Architectural 64-bit guest general-purpose registers stored in [`VtxGuestSnapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxArchRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

/// Full architectural VMCS + GPR + virtual IRQ state captured for one paused Intel VT-x guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxSnapshotGuestState {
    pub mode: GuestMode,
    pub regs: VtxArchRegs,
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub dr7: u64,
    pub ia32_debugctl: u64,
    pub ia32_pat: u64,
    pub ia32_efer: u64,
    pub sysenter_cs: u32,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub es: VmcsGuestSegment,
    pub cs: VmcsGuestSegment,
    pub ss: VmcsGuestSegment,
    pub ds: VmcsGuestSegment,
    pub fs: VmcsGuestSegment,
    pub gs: VmcsGuestSegment,
    pub ldtr: VmcsGuestSegment,
    pub tr: VmcsGuestSegment,
    pub gdtr_base: u64,
    pub gdtr_limit: u32,
    pub idtr_base: u64,
    pub idtr_limit: u32,
    pub activity_state: u32,
    pub interruptibility_state: u32,
    pub pending_irqs: [u64; 4],
    pub pending_nmi: bool,
}

impl VtxSnapshotGuestState {
    /// Converts this captured state into a [`VmcsGuestState`] ready for VMCS validation/launch.
    pub const fn to_vmcs_guest_state(&self) -> VmcsGuestState {
        VmcsGuestState {
            mode: self.mode,
            es: self.es,
            cs: self.cs,
            ss: self.ss,
            ds: self.ds,
            fs: self.fs,
            gs: self.gs,
            ldtr: self.ldtr,
            tr: self.tr,
            gdtr_base: self.gdtr_base,
            gdtr_limit: self.gdtr_limit,
            idtr_base: self.idtr_base,
            idtr_limit: self.idtr_limit,
            cr0: self.cr0,
            cr3: self.cr3,
            cr4: self.cr4,
            dr7: self.dr7,
            rsp: self.rsp,
            rip: self.rip,
            rflags: self.rflags,
            ia32_debugctl: self.ia32_debugctl,
            ia32_pat: self.ia32_pat,
            ia32_efer: self.ia32_efer,
            sysenter_cs: self.sysenter_cs,
            sysenter_esp: self.sysenter_esp,
            sysenter_eip: self.sysenter_eip,
            activity_state: self.activity_state,
            interruptibility_state: self.interruptibility_state,
            pending_debug_exceptions: 0,
            vmcs_link_pointer: u64::MAX,
        }
    }
}

/// Dirty-page delta between a base [`VtxGuestSnapshot`] and a resumed CoW fork snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VtxSnapshotDiff {
    pub new_dirty_4k_gpas: Vec<u64>,
    pub new_dirty_2m_gpas: Vec<u64>,
}

impl VtxSnapshotDiff {
    /// Total guest bytes newly dirtied by the fork beyond the base snapshot.
    pub fn total_new_dirty_bytes(&self) -> u64 {
        (self.new_dirty_4k_gpas.len() as u64) * PAGE_4K
            + (self.new_dirty_2m_gpas.len() as u64) * PAGE_2M
    }
}

/// CRC32-protected binary snapshot of a paused Intel VT-x guest and its EPT dirty-page set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxGuestSnapshot {
    pub guest_ram_bytes: u64,
    pub state: VtxSnapshotGuestState,
    pub dirty_4k_gpas: Vec<u64>,
    pub dirty_2m_gpas: Vec<u64>,
}

const MAX_SNAPSHOT_DIRTY_ENTRIES: usize = 65_536;

impl VtxGuestSnapshot {
    /// Serializes this snapshot into the `CRNVTXS1` binary format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut payload =
            Vec::with_capacity(512 + (self.dirty_4k_gpas.len() + self.dirty_2m_gpas.len()) * 8);
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_u16 = |buf: &mut Vec<u8>, v: u16| buf.extend_from_slice(&v.to_le_bytes());
        let push_seg = |buf: &mut Vec<u8>, s: VmcsGuestSegment| {
            push_u16(buf, s.selector);
            buf.extend_from_slice(&0u16.to_le_bytes());
            push_u32(buf, s.limit);
            push_u32(buf, s.access_rights);
            push_u64(buf, s.base);
        };

        push_u64(&mut payload, self.guest_ram_bytes);
        let mode_byte = match self.state.mode {
            GuestMode::UnrestrictedBoot => 0u8,
            GuestMode::LongMode64 => 1u8,
        };
        payload.push(mode_byte);
        payload.push(u8::from(self.state.pending_nmi));
        payload.extend_from_slice(&0u16.to_le_bytes());

        let r = &self.state.regs;
        for v in [
            r.rax, r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rbp, r.r8, r.r9, r.r10, r.r11, r.r12,
            r.r13, r.r14, r.r15,
        ] {
            push_u64(&mut payload, v);
        }
        for v in [
            self.state.rip,
            self.state.rsp,
            self.state.rflags,
            self.state.cr0,
            self.state.cr3,
            self.state.cr4,
            self.state.dr7,
            self.state.ia32_debugctl,
            self.state.ia32_pat,
            self.state.ia32_efer,
            self.state.sysenter_esp,
            self.state.sysenter_eip,
            self.state.gdtr_base,
            self.state.idtr_base,
        ] {
            push_u64(&mut payload, v);
        }
        push_u32(&mut payload, self.state.sysenter_cs);
        push_u32(&mut payload, self.state.gdtr_limit);
        push_u32(&mut payload, self.state.idtr_limit);
        push_u32(&mut payload, self.state.activity_state);
        push_u32(&mut payload, self.state.interruptibility_state);
        for seg in [
            self.state.es,
            self.state.cs,
            self.state.ss,
            self.state.ds,
            self.state.fs,
            self.state.gs,
            self.state.ldtr,
            self.state.tr,
        ] {
            push_seg(&mut payload, seg);
        }
        for word in self.state.pending_irqs {
            push_u64(&mut payload, word);
        }
        push_u32(&mut payload, self.dirty_4k_gpas.len() as u32);
        push_u32(&mut payload, self.dirty_2m_gpas.len() as u32);
        for &gpa in &self.dirty_4k_gpas {
            push_u64(&mut payload, gpa);
        }
        for &gpa in &self.dirty_2m_gpas {
            push_u64(&mut payload, gpa);
        }

        let mut out = Vec::with_capacity(20 + payload.len() + 4);
        out.extend_from_slice(&VTX_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved flags
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a `CRNVTXS1` binary snapshot, rejecting any CRC32 tamper or
    /// malformed guest state fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxSnapshotError> {
        if bytes.len() < 24 {
            return Err(VtxSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_SNAPSHOT_MAGIC {
            return Err(VtxSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_SNAPSHOT_VERSION {
            return Err(VtxSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if bytes.len() != 20 + payload_len + 4 {
            return Err(VtxSnapshotError::LengthMismatch);
        }
        let expected_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        let actual_crc = crc32_ieee(&bytes[..bytes.len() - 4]);
        if expected_crc != actual_crc {
            return Err(VtxSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let p = &bytes[20..20 + payload_len];
        let mut cur = 0usize;
        let read_u64 = |cur: &mut usize| -> Result<u64, VtxSnapshotError> {
            if *cur + 8 > p.len() {
                return Err(VtxSnapshotError::LengthMismatch);
            }
            let v = u64::from_le_bytes([
                p[*cur],
                p[*cur + 1],
                p[*cur + 2],
                p[*cur + 3],
                p[*cur + 4],
                p[*cur + 5],
                p[*cur + 6],
                p[*cur + 7],
            ]);
            *cur += 8;
            Ok(v)
        };
        let read_u32 = |cur: &mut usize| -> Result<u32, VtxSnapshotError> {
            if *cur + 4 > p.len() {
                return Err(VtxSnapshotError::LengthMismatch);
            }
            let v = u32::from_le_bytes([p[*cur], p[*cur + 1], p[*cur + 2], p[*cur + 3]]);
            *cur += 4;
            Ok(v)
        };
        let read_seg = |cur: &mut usize| -> Result<VmcsGuestSegment, VtxSnapshotError> {
            if *cur + 20 > p.len() {
                return Err(VtxSnapshotError::LengthMismatch);
            }
            let selector = u16::from_le_bytes([p[*cur], p[*cur + 1]]);
            let limit = u32::from_le_bytes([p[*cur + 4], p[*cur + 5], p[*cur + 6], p[*cur + 7]]);
            let access_rights =
                u32::from_le_bytes([p[*cur + 8], p[*cur + 9], p[*cur + 10], p[*cur + 11]]);
            let base = u64::from_le_bytes([
                p[*cur + 12],
                p[*cur + 13],
                p[*cur + 14],
                p[*cur + 15],
                p[*cur + 16],
                p[*cur + 17],
                p[*cur + 18],
                p[*cur + 19],
            ]);
            *cur += 20;
            Ok(VmcsGuestSegment {
                selector,
                base,
                limit,
                access_rights,
            })
        };

        let guest_ram_bytes = read_u64(&mut cur)?;
        if cur + 4 > p.len() {
            return Err(VtxSnapshotError::LengthMismatch);
        }
        let mode = match p[cur] {
            0 => GuestMode::UnrestrictedBoot,
            1 => GuestMode::LongMode64,
            other => return Err(VtxSnapshotError::InvalidGuestMode(other)),
        };
        let pending_nmi = p[cur + 1] != 0;
        cur += 4;

        let regs = VtxArchRegs {
            rax: read_u64(&mut cur)?,
            rbx: read_u64(&mut cur)?,
            rcx: read_u64(&mut cur)?,
            rdx: read_u64(&mut cur)?,
            rsi: read_u64(&mut cur)?,
            rdi: read_u64(&mut cur)?,
            rbp: read_u64(&mut cur)?,
            r8: read_u64(&mut cur)?,
            r9: read_u64(&mut cur)?,
            r10: read_u64(&mut cur)?,
            r11: read_u64(&mut cur)?,
            r12: read_u64(&mut cur)?,
            r13: read_u64(&mut cur)?,
            r14: read_u64(&mut cur)?,
            r15: read_u64(&mut cur)?,
        };
        let rip = read_u64(&mut cur)?;
        let rsp = read_u64(&mut cur)?;
        let rflags = read_u64(&mut cur)?;
        let cr0 = read_u64(&mut cur)?;
        let cr3 = read_u64(&mut cur)?;
        let cr4 = read_u64(&mut cur)?;
        let dr7 = read_u64(&mut cur)?;
        let ia32_debugctl = read_u64(&mut cur)?;
        let ia32_pat = read_u64(&mut cur)?;
        let ia32_efer = read_u64(&mut cur)?;
        let sysenter_esp = read_u64(&mut cur)?;
        let sysenter_eip = read_u64(&mut cur)?;
        let gdtr_base = read_u64(&mut cur)?;
        let idtr_base = read_u64(&mut cur)?;
        let sysenter_cs = read_u32(&mut cur)?;
        let gdtr_limit = read_u32(&mut cur)?;
        let idtr_limit = read_u32(&mut cur)?;
        let activity_state = read_u32(&mut cur)?;
        let interruptibility_state = read_u32(&mut cur)?;
        let es = read_seg(&mut cur)?;
        let cs = read_seg(&mut cur)?;
        let ss = read_seg(&mut cur)?;
        let ds = read_seg(&mut cur)?;
        let fs = read_seg(&mut cur)?;
        let gs = read_seg(&mut cur)?;
        let ldtr = read_seg(&mut cur)?;
        let tr = read_seg(&mut cur)?;
        let pending_irqs = [
            read_u64(&mut cur)?,
            read_u64(&mut cur)?,
            read_u64(&mut cur)?,
            read_u64(&mut cur)?,
        ];

        for addr in [rip, rsp, gdtr_base, idtr_base, tr.base, fs.base, gs.base] {
            if !is_canonical_addr(addr) {
                return Err(VtxSnapshotError::NonCanonicalAddress);
            }
        }

        let n4k = read_u32(&mut cur)? as usize;
        let n2m = read_u32(&mut cur)? as usize;
        if n4k > MAX_SNAPSHOT_DIRTY_ENTRIES || n2m > MAX_SNAPSHOT_DIRTY_ENTRIES {
            return Err(VtxSnapshotError::ExcessiveDirtyPageCount);
        }
        let mut dirty_4k_gpas = Vec::with_capacity(n4k);
        for _ in 0..n4k {
            let gpa = read_u64(&mut cur)?;
            if !gpa.is_multiple_of(PAGE_4K) {
                return Err(VtxSnapshotError::MisalignedDirtyGpa);
            }
            dirty_4k_gpas.push(gpa);
        }
        let mut dirty_2m_gpas = Vec::with_capacity(n2m);
        for _ in 0..n2m {
            let gpa = read_u64(&mut cur)?;
            if !gpa.is_multiple_of(PAGE_2M) {
                return Err(VtxSnapshotError::MisalignedDirtyGpa);
            }
            dirty_2m_gpas.push(gpa);
        }
        if cur != p.len() {
            return Err(VtxSnapshotError::LengthMismatch);
        }

        Ok(Self {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode,
                regs,
                rip,
                rsp,
                rflags,
                cr0,
                cr3,
                cr4,
                dr7,
                ia32_debugctl,
                ia32_pat,
                ia32_efer,
                sysenter_cs,
                sysenter_esp,
                sysenter_eip,
                es,
                cs,
                ss,
                ds,
                fs,
                gs,
                ldtr,
                tr,
                gdtr_base,
                gdtr_limit,
                idtr_base,
                idtr_limit,
                activity_state,
                interruptibility_state,
                pending_irqs,
                pending_nmi,
            },
            dirty_4k_gpas,
            dirty_2m_gpas,
        })
    }

    /// Computes dirty GPAs newly written by `fork` relative to this base snapshot.
    pub fn diff_dirty_pages(&self, fork: &Self) -> VtxSnapshotDiff {
        let mut new_4k = Vec::new();
        for &gpa in &fork.dirty_4k_gpas {
            if !self.dirty_4k_gpas.contains(&gpa) && !new_4k.contains(&gpa) {
                new_4k.push(gpa);
            }
        }
        let mut new_2m = Vec::new();
        for &gpa in &fork.dirty_2m_gpas {
            if !self.dirty_2m_gpas.contains(&gpa) && !new_2m.contains(&gpa) {
                new_2m.push(gpa);
            }
        }
        VtxSnapshotDiff {
            new_dirty_4k_gpas: new_4k,
            new_dirty_2m_gpas: new_2m,
        }
    }
}

// ============================================================================
// Verified 64-Bit MMIO + IRQ Injection + CoW Snapshot Guest Image
// ============================================================================

/// Size of guest RAM used by `POST /vm/vtx_snapshot_probe` (2 MiB).
pub const VTX_SNAP_RAM_BYTES: usize = PAGE_2M as usize;
/// Guest PML4 GPA inside snapshot probe RAM.
pub const VTX_SNAP_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT GPA inside snapshot probe RAM.
pub const VTX_SNAP_PDPT_GPA: u64 = 0x0000_2000;
/// Base GPA of 4 guest PD pages mapping `[0, 4 GiB)` via 2 MiB identity pages.
pub const VTX_SNAP_PD_BASE_GPA: u64 = 0x0000_3000;
/// Guest 64-bit GDT GPA.
pub const VTX_SNAP_GDT_GPA: u64 = 0x0000_8000;
/// Guest 64-bit Busy TSS GPA.
pub const VTX_SNAP_TSS_GPA: u64 = 0x0000_9000;
/// Guest 64-bit IDT GPA (256 × 16-byte descriptors).
pub const VTX_SNAP_IDT_GPA: u64 = 0x0000_A000;
/// Guest CoW test scratch page GPA (`[+0]=irq_count`, `[+8]=mmio_val`, `[+16]=cow_marker`).
pub const VTX_SNAP_SCRATCH_GPA: u64 = 0x0000_B000;
/// Entry point GPA for the MMIO + IRQ + CoW guest micro-program.
pub const VTX_SNAP_CODE_GPA: u64 = 0x0001_0000;
/// Guest ISR entry point GPA for injected virtual IRQ vector `0x45`.
pub const VTX_SNAP_ISR_GPA: u64 = 0x0001_0200;
/// Initial guest stack top GPA.
pub const VTX_SNAP_STACK_TOP_GPA: u64 = 0x0002_0000;
/// Unmapped-in-EPT MMIO device window GPA exercised by guest `MOV` load/store instructions.
pub const VTX_SNAP_MMIO_GPA: u64 = 0xD000_0000;
/// Virtual IRQ vector injected via `VM_ENTRY_INTR_INFO` after `InterruptWindow` exit.
pub const VTX_SNAP_IRQ_VECTOR: u8 = 0x45;
/// 32-bit value written by the guest to `VTX_SNAP_MMIO_GPA`.
pub const VTX_SNAP_MMIO_WRITE_VAL: u32 = 0x1234_5678;
/// XOR mask applied by the host MMIO device on `VTX_SNAP_MMIO_GPA + 4` readback.
pub const VTX_SNAP_MMIO_READ_XOR: u32 = 0xA5A5_5A5A;
/// Expected 32-bit value read back by the guest from `VTX_SNAP_MMIO_GPA + 4`.
pub const VTX_SNAP_MMIO_EXPECTED_READ: u32 = VTX_SNAP_MMIO_WRITE_VAL ^ VTX_SNAP_MMIO_READ_XOR;
/// Pre-snapshot 64-bit marker stored at `VTX_SNAP_SCRATCH_GPA + 16` (must stay intact in base RAM).
pub const VTX_SNAP_BASE_MARKER: u64 = 0x1111_2222_3333_4444;
/// Post-fork 64-bit marker written to `VTX_SNAP_SCRATCH_GPA + 16` (triggers EPT CoW fault).
pub const VTX_SNAP_FORK_MARKER: u64 = 0xCAFE_BABE_DEAD_BEEF;
/// `VMCALL` number requesting deferred virtual IRQ injection while guest `IF = 0`.
pub const VTX_SNAP_VMCALL_ENQUEUE_IRQ: u64 = 10;
/// `VMCALL` number pausing the base guest to capture `CRNVTXS1` snapshot & spawn CoW fork.
pub const VTX_SNAP_VMCALL_SNAPSHOT: u64 = 20;
/// `VMCALL` number reporting final fork results (`rdi=irq_count`, `rsi=mmio_val`, `rdx=marker`).
pub const VTX_SNAP_VMCALL_REPORT: u64 = 30;

/// Verified 64-bit guest ISR installed at `VTX_SNAP_ISR_GPA` for vector `0x45`:
/// `inc qword ptr [0x0000B000]; iretq`.
pub const VTX_SNAP_ISR_CODE: &[u8] = &[
    0x48, 0xFF, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B000]
    0x48, 0xCF, // iretq
];

/// Verified 64-bit guest micro-program exercising MMIO store/load, deferred IRQ injection via
/// `InterruptWindow`, `VMCALL` snapshot pause, and post-restore CoW write fault:
/// - `mov ebx, 0xD0000000; mov eax, 0x12345678; mov [rbx], eax; mov ecx, [rbx+4]`
/// - `mov [0xB008], rcx`
/// - `mov eax, 10; mov edi, 0x45; vmcall; sti; nop; nop; cli`
/// - `mov rax, 0x1111222233334444; mov [0xB010], rax; mov eax, 20; vmcall`
/// - `mov rax, 0xCAFEBABEDEADBEEF; mov [0xB010], rax`
/// - `mov rdi, [0xB000]; mov rsi, [0xB008]; mov rdx, [0xB010]; mov eax, 30; vmcall; hlt; jmp $-3`
pub const VTX_SNAP_GUEST_CODE: &[u8] = &[
    0xBB, 0x00, 0x00, 0x00, 0xD0, // mov ebx, 0xD0000000
    0xB8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
    0x89, 0x03, // mov dword ptr [rbx], eax
    0x8B, 0x4B, 0x04, // mov ecx, dword ptr [rbx + 4]
    0x48, 0x89, 0x0C, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov qword ptr [0xB008], rcx
    0xB8, 0x0A, 0x00, 0x00, 0x00, // mov eax, 10 (ENQUEUE_IRQ)
    0xBF, 0x45, 0x00, 0x00, 0x00, // mov edi, 0x45
    0x0F, 0x01, 0xC1, // vmcall
    0xFB, // sti
    0x90, 0x90, // nop; nop (IRQ 0x45 delivered here!)
    0xFA, // cli
    0x48, 0xB8, 0x44, 0x44, 0x33, 0x33, 0x22, 0x22, 0x11, 0x11, // mov rax, BASE_MARKER
    0x48, 0x89, 0x04, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov qword ptr [0xB010], rax
    0xB8, 0x14, 0x00, 0x00, 0x00, // mov eax, 20 (SNAPSHOT)
    0x0F, 0x01, 0xC1, // vmcall
    0x48, 0xB8, 0xEF, 0xBE, 0xAD, 0xDE, 0xBE, 0xBA, 0xFE, 0xCA, // mov rax, FORK_MARKER
    0x48, 0x89, 0x04, 0x25, 0x10, 0xB0, 0x00,
    0x00, // mov qword ptr [0xB010], rax (CoW fault!)
    0x48, 0x8B, 0x3C, 0x25, 0x00, 0xB0, 0x00, 0x00, // mov rdi, qword ptr [0xB000]
    0x48, 0x8B, 0x34, 0x25, 0x08, 0xB0, 0x00, 0x00, // mov rsi, qword ptr [0xB008]
    0x48, 0x8B, 0x14, 0x25, 0x10, 0xB0, 0x00, 0x00, // mov rdx, qword ptr [0xB010]
    0xB8, 0x1E, 0x00, 0x00, 0x00, // mov eax, 30 (REPORT)
    0x0F, 0x01, 0xC1, // vmcall
    0xF4, // hlt
    0xEB, 0xFD, // jmp short -3
];

/// Populates a 2 MiB guest RAM buffer with 4-level identity page tables (`0..4 GiB` so MMIO
/// at `0xD000_0000` translates through guest CR3 into an EPT violation), 64-bit GDT + Busy TSS,
/// 64-bit IDT with vector `0x45` gate, guest ISR, and [`VTX_SNAP_GUEST_CODE`].
pub fn populate_vtx_snapshot_probe_ram(buf: &mut [u8]) -> Result<(), VtxSnapshotError> {
    if buf.len() < VTX_SNAP_RAM_BYTES {
        return Err(VtxSnapshotError::TooShort);
    }
    buf[..VTX_SNAP_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };
    let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
        let idx = off as usize;
        mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
    };

    // 4-level guest page tables identity-mapping [0, 4 GiB) via 2 MiB pages.
    write_u64(buf, VTX_SNAP_PML4_GPA, VTX_SNAP_PDPT_GPA | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = VTX_SNAP_PD_BASE_GPA + gib * PAGE_4K;
        write_u64(buf, VTX_SNAP_PDPT_GPA + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(buf, pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT: Null (0x00), Code64 (0x08), Data64 (0x10), Busy TSS64 (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((VTX_SNAP_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((VTX_SNAP_TSS_GPA >> 24) & 0xFF) << 56);
    let tss_high = VTX_SNAP_TSS_GPA >> 32;
    write_u64(buf, VTX_SNAP_GDT_GPA, 0);
    write_u64(buf, VTX_SNAP_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_SNAP_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_SNAP_GDT_GPA + 24, tss_low);
    write_u64(buf, VTX_SNAP_GDT_GPA + 32, tss_high);
    write_u16(buf, VTX_SNAP_TSS_GPA + 102, 0x0068);

    // 64-bit guest IDT: 16-byte Interrupt Gate for vector `VTX_SNAP_IRQ_VECTOR` (0x45).
    let gate_off = (VTX_SNAP_IDT_GPA as usize) + (VTX_SNAP_IRQ_VECTOR as usize) * 16;
    let isr = VTX_SNAP_ISR_GPA;
    buf[gate_off..gate_off + 2].copy_from_slice(&((isr & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 2..gate_off + 4].copy_from_slice(&0x0008u16.to_le_bytes()); // CS = 0x08
    buf[gate_off + 4] = 0; // IST = 0
    buf[gate_off + 5] = 0x8E; // Present, DPL=0, 64-bit Interrupt Gate
    buf[gate_off + 6..gate_off + 8].copy_from_slice(&(((isr >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[gate_off + 8..gate_off + 12].copy_from_slice(&((isr >> 32) as u32).to_le_bytes());

    // Copy main probe code and vector 0x45 ISR.
    let code_off = VTX_SNAP_CODE_GPA as usize;
    buf[code_off..code_off + VTX_SNAP_GUEST_CODE.len()].copy_from_slice(VTX_SNAP_GUEST_CODE);
    let isr_off = VTX_SNAP_ISR_GPA as usize;
    buf[isr_off..isr_off + VTX_SNAP_ISR_CODE.len()].copy_from_slice(VTX_SNAP_ISR_CODE);
    Ok(())
}

/// Builds the initial validated 64-bit [`VmcsGuestState`] for `POST /vm/vtx_snapshot_probe`
/// (with guest IDTR installed at `VTX_SNAP_IDT_GPA` for virtual IRQ `0x45` delivery).
pub fn snapshot_probe_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, crate::vtx_ept::VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_SNAP_PML4_GPA,
        VTX_SNAP_GDT_GPA,
        VTX_SNAP_TSS_GPA,
        VTX_SNAP_CODE_GPA,
        VTX_SNAP_STACK_TOP_GPA,
    )?;
    state.idtr_base = VTX_SNAP_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}
