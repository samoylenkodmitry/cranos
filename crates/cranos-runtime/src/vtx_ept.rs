//! Hardware-independent Intel VT-x (`VMX`) capability validation, 4-level Extended Page Table
//! (`EPT`) encoding/planning, VMCS field/control planning, and VM-exit / EPT-violation decoders.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) designed so
//! every bitmask, MSR constraint, EPT page-table entry, and VMCS layout rule is verified by
//! host integration tests before running in Ring 0 (`cranos-kernel::vtx`).
//!
//! Register layouts, MSR encodings, EPT entry formats, VMCS field encodings, and exit reasons
//! follow the Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 3C
//! (Chapters 24–31 and Appendices A–C).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::npt_plan::{MAX_PHYS_ADDR, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};

// ============================================================================
// Architectural VMX MSR Addresses (Intel SDM Vol. 3C Appendix A)
// ============================================================================

/// `IA32_FEATURE_CONTROL` MSR (lock + VMXON enable bits).
pub const MSR_IA32_FEATURE_CONTROL: u32 = 0x003A;
/// `IA32_VMX_BASIC` MSR (VMCS revision, size, memory type, TRUE-controls flag).
pub const MSR_IA32_VMX_BASIC: u32 = 0x0480;
/// Legacy pin-based VM-execution controls capability MSR.
pub const MSR_IA32_VMX_PINBASED_CTLS: u32 = 0x0481;
/// Legacy primary processor-based VM-execution controls capability MSR.
pub const MSR_IA32_VMX_PROCBASED_CTLS: u32 = 0x0482;
/// Legacy VM-exit controls capability MSR.
pub const MSR_IA32_VMX_EXIT_CTLS: u32 = 0x0483;
/// Legacy VM-entry controls capability MSR.
pub const MSR_IA32_VMX_ENTRY_CTLS: u32 = 0x0484;
/// Miscellaneous VMX capability data MSR.
pub const MSR_IA32_VMX_MISC: u32 = 0x0485;
/// Bits that must be 1 in `CR0` during VMX operation.
pub const MSR_IA32_VMX_CR0_FIXED0: u32 = 0x0486;
/// Bits that may be 1 in `CR0` during VMX operation (0 means must be 0).
pub const MSR_IA32_VMX_CR0_FIXED1: u32 = 0x0487;
/// Bits that must be 1 in `CR4` during VMX operation.
pub const MSR_IA32_VMX_CR4_FIXED0: u32 = 0x0488;
/// Bits that may be 1 in `CR4` during VMX operation (0 means must be 0).
pub const MSR_IA32_VMX_CR4_FIXED1: u32 = 0x0489;
/// Secondary processor-based VM-execution controls capability MSR.
pub const MSR_IA32_VMX_PROCBASED_CTLS2: u32 = 0x048B;
/// EPT and VPID capabilities MSR.
pub const MSR_IA32_VMX_EPT_VPID_CAP: u32 = 0x048C;
/// True pin-based VM-execution controls capability MSR (when `VMX_BASIC[55] = 1`).
pub const MSR_IA32_VMX_TRUE_PINBASED_CTLS: u32 = 0x048D;
/// True primary processor-based VM-execution controls capability MSR (when `VMX_BASIC[55] = 1`).
pub const MSR_IA32_VMX_TRUE_PROCBASED_CTLS: u32 = 0x048E;
/// True VM-exit controls capability MSR (when `VMX_BASIC[55] = 1`).
pub const MSR_IA32_VMX_TRUE_EXIT_CTLS: u32 = 0x048F;
/// True VM-entry controls capability MSR (when `VMX_BASIC[55] = 1`).
pub const MSR_IA32_VMX_TRUE_ENTRY_CTLS: u32 = 0x0490;

// `IA32_FEATURE_CONTROL` bits.
pub const FEATURE_CONTROL_LOCK: u64 = 1 << 0;
pub const FEATURE_CONTROL_VMXON_INSIDE_SMX: u64 = 1 << 1;
pub const FEATURE_CONTROL_VMXON_OUTSIDE_SMX: u64 = 1 << 2;

// `CR0` / `CR4` / `EFER` / `PAT` / `MSR` architectural constants relevant to VMX operation.
pub const CR0_PE: u64 = 1 << 0;
pub const CR0_MP: u64 = 1 << 1;
pub const CR0_ET: u64 = 1 << 4;
pub const CR0_NE: u64 = 1 << 5;
pub const CR0_WP: u64 = 1 << 16;
pub const CR0_PG: u64 = 1 << 31;
pub const CR4_PAE: u64 = 1 << 5;
pub const CR4_OSFXSR: u64 = 1 << 9;
pub const CR4_OSXMMEXCPT: u64 = 1 << 10;
pub const CR4_VMXE: u64 = 1 << 13;
pub const EFER_LME: u64 = 1 << 8;
pub const EFER_LMA: u64 = 1 << 10;
pub const EFER_NXE: u64 = 1 << 11;
pub const DEFAULT_GUEST_PAT: u64 = 0x0007_0406_0007_0406;
pub const VMCS_LINK_POINTER_NONE: u64 = u64::MAX;
pub const GUEST_CS_ACCESS_RIGHTS_64: u32 = 0xA09B;
pub const GUEST_DATA_ACCESS_RIGHTS_64: u32 = 0xC093;
pub const GUEST_CS_ACCESS_RIGHTS_REAL16: u32 = 0x009B;
pub const GUEST_DATA_ACCESS_RIGHTS_REAL16: u32 = 0x0093;
pub const GUEST_TR_ACCESS_RIGHTS_64_BUSY: u32 = 0x008B;
pub const GUEST_SEG_UNUSABLE: u32 = 1 << 16;
pub const MSR_IA32_TSC: u32 = 0x0010;
pub const MSR_IA32_APIC_BASE: u32 = 0x001B;
pub const MSR_IA32_SYSENTER_CS: u32 = 0x0174;
pub const MSR_IA32_SYSENTER_ESP: u32 = 0x0175;
pub const MSR_IA32_SYSENTER_EIP: u32 = 0x0176;
pub const MSR_IA32_MISC_ENABLE: u32 = 0x01A0;
pub const MSR_IA32_PAT: u32 = 0x0277;
pub const MSR_IA32_EFER: u32 = 0xC000_0080;
pub const MSR_IA32_STAR: u32 = 0xC000_0081;
pub const MSR_IA32_LSTAR: u32 = 0xC000_0082;
pub const MSR_IA32_CSTAR: u32 = 0xC000_0083;
pub const MSR_IA32_FMASK: u32 = 0xC000_0084;
pub const MSR_IA32_FS_BASE: u32 = 0xC000_0100;
pub const MSR_IA32_GS_BASE: u32 = 0xC000_0101;
pub const MSR_IA32_KERNEL_GS_BASE: u32 = 0xC000_0102;

// Pin-based VM-execution control bits (SDM Table 25-5).
pub const PIN_EXTERNAL_INT_EXITING: u32 = 1 << 0;
pub const PIN_NMI_EXITING: u32 = 1 << 3;
pub const PIN_VIRTUAL_NMIS: u32 = 1 << 5;
pub const PIN_VMX_PREEMPTION_TIMER: u32 = 1 << 6;

// Primary processor-based VM-execution control bits (SDM Table 25-6).
pub const PROC_HLT_EXITING: u32 = 1 << 7;
pub const PROC_INVLPG_EXITING: u32 = 1 << 9;
pub const PROC_MWAIT_EXITING: u32 = 1 << 10;
pub const PROC_RDTSC_EXITING: u32 = 1 << 12;
pub const PROC_CR3_LOAD_EXITING: u32 = 1 << 15;
pub const PROC_CR3_STORE_EXITING: u32 = 1 << 16;
pub const PROC_CR8_LOAD_EXITING: u32 = 1 << 19;
pub const PROC_CR8_STORE_EXITING: u32 = 1 << 20;
pub const PROC_USE_TPR_SHADOW: u32 = 1 << 21;
pub const PROC_MOV_DR_EXITING: u32 = 1 << 23;
pub const PROC_UNCONDITIONAL_IO_EXITING: u32 = 1 << 24;
pub const PROC_USE_IO_BITMAPS: u32 = 1 << 25;
pub const PROC_USE_MSR_BITMAPS: u32 = 1 << 28;
pub const PROC_MONITOR_EXITING: u32 = 1 << 29;
pub const PROC_PAUSE_EXITING: u32 = 1 << 30;
pub const PROC_ACTIVATE_SECONDARY_CONTROLS: u32 = 1 << 31;

// Secondary processor-based VM-execution control bits (SDM Table 25-7).
pub const PROC2_VIRTUALIZE_APIC_ACCESSES: u32 = 1 << 0;
pub const PROC2_ENABLE_EPT: u32 = 1 << 1;
pub const PROC2_DESCRIPTOR_TABLE_EXITING: u32 = 1 << 2;
pub const PROC2_ENABLE_RDTSCP: u32 = 1 << 3;
pub const PROC2_VIRTUALIZE_X2APIC_MODE: u32 = 1 << 4;
pub const PROC2_ENABLE_VPID: u32 = 1 << 5;
pub const PROC2_WBINVD_EXITING: u32 = 1 << 6;
pub const PROC2_UNRESTRICTED_GUEST: u32 = 1 << 7;
pub const PROC2_ENABLE_INVPCID: u32 = 1 << 12;
pub const PROC2_ENABLE_XSAVES: u32 = 1 << 20;

// Primary VM-exit control bits (SDM Table 25-13).
pub const EXIT_SAVE_DEBUG_CONTROLS: u32 = 1 << 2;
pub const EXIT_HOST_ADDRESS_SPACE_SIZE: u32 = 1 << 9;
pub const EXIT_LOAD_IA32_PERF_GLOBAL_CTRL: u32 = 1 << 12;
pub const EXIT_ACK_INTERRUPT_ON_EXIT: u32 = 1 << 15;
pub const EXIT_SAVE_IA32_PAT: u32 = 1 << 18;
pub const EXIT_LOAD_IA32_PAT: u32 = 1 << 19;
pub const EXIT_SAVE_IA32_EFER: u32 = 1 << 20;
pub const EXIT_LOAD_IA32_EFER: u32 = 1 << 21;
pub const EXIT_SAVE_VMX_PREEMPTION_TIMER: u32 = 1 << 22;

// VM-entry control bits (SDM Table 25-15).
pub const ENTRY_LOAD_DEBUG_CONTROLS: u32 = 1 << 2;
pub const ENTRY_IA32E_MODE_GUEST: u32 = 1 << 9;
pub const ENTRY_LOAD_IA32_PERF_GLOBAL_CTRL: u32 = 1 << 13;
pub const ENTRY_LOAD_IA32_PAT: u32 = 1 << 14;
pub const ENTRY_LOAD_IA32_EFER: u32 = 1 << 15;

// `IA32_VMX_EPT_VPID_CAP` bits (SDM Appendix A.10).
pub const EPT_CAP_EXECUTE_ONLY: u64 = 1 << 0;
pub const EPT_CAP_PAGE_WALK_4: u64 = 1 << 6;
pub const EPT_CAP_MEMORY_TYPE_UC: u64 = 1 << 8;
pub const EPT_CAP_MEMORY_TYPE_WB: u64 = 1 << 14;
pub const EPT_CAP_2M_PAGES: u64 = 1 << 16;
pub const EPT_CAP_1G_PAGES: u64 = 1 << 17;
pub const EPT_CAP_INVEPT: u64 = 1 << 20;
pub const EPT_CAP_AD_FLAGS: u64 = 1 << 21;
pub const EPT_CAP_INVEPT_SINGLE_CONTEXT: u64 = 1 << 25;
pub const EPT_CAP_INVEPT_ALL_CONTEXT: u64 = 1 << 26;
pub const EPT_CAP_INVVPID: u64 = 1 << 32;
pub const EPT_CAP_INVVPID_INDIVIDUAL_ADDR: u64 = 1 << 40;
pub const EPT_CAP_INVVPID_SINGLE_CONTEXT: u64 = 1 << 41;
pub const EPT_CAP_INVVPID_ALL_CONTEXT: u64 = 1 << 42;
pub const EPT_CAP_INVVPID_SINGLE_RETAIN_GLOBALS: u64 = 1 << 43;

/// Architectural 4-level EPT guest-physical address ceiling (`2^48` bytes).
pub const MAX_EPT_4LEVEL_GPA: u64 = 1u64 << 48;
/// Physical address bitmask for 4 KiB-aligned EPT entries (`bits 51:12`).
pub const EPT_ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;
/// Physical address bitmask for 2 MiB-aligned EPT leaf PDEs (`bits 51:21`).
pub const EPT_ADDR_MASK_2M: u64 = 0x000F_FFFF_FFE0_0000;
/// `EPTP` bit 6: enables hardware tracking of EPT Accessed and Dirty flags.
pub const EPTP_ENABLE_AD_BITS: u64 = 1 << 6;
/// EPT leaf permission mask (`R | W | X`).
pub const EPT_PRESENT_MASK: u64 = 0x7;
/// EPT 2 MiB large-page leaf indicator (`PDE` bit 7).
pub const EPT_PS_2M_BIT: u64 = 1 << 7;
/// EPT Accessed flag (`bit 8`, set by hardware when `EPTP[6] = 1`).
pub const EPT_ACCESSED_BIT: u64 = 1 << 8;
/// EPT Dirty flag (`bit 9`, set by hardware on guest writes when `EPTP[6] = 1`).
pub const EPT_DIRTY_BIT: u64 = 1 << 9;
/// Preserved EPT leaf attribute bits when splitting a 2 MiB leaf into 4 KiB PTEs.
pub const EPT_LEAF_ATTR_MASK: u64 =
    EPT_PRESENT_MASK | (0x7 << 3) | (1 << 6) | EPT_ACCESSED_BIT | EPT_DIRTY_BIT;

// ============================================================================
// VMX Capability MSR Parser & Control Adjustment
// ============================================================================

/// Raw snapshot of architectural Intel VMX MSRs read from a `GenuineIntel` CPU with VMX support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmxMsrSnapshot {
    pub feature_control: u64,
    pub vmx_basic: u64,
    pub pinbased_ctls: u64,
    pub procbased_ctls: u64,
    pub procbased_ctls2: u64,
    pub exit_ctls: u64,
    pub entry_ctls: u64,
    pub ept_vpid_cap: u64,
    pub cr0_fixed0: u64,
    pub cr0_fixed1: u64,
    pub cr4_fixed0: u64,
    pub cr4_fixed1: u64,
}

/// Which VMX control field failed capability validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmxControlKind {
    PinBased,
    ProcBased,
    ProcBased2,
    VmExit,
    VmEntry,
}

/// Fail-closed reason why Intel VT-x / EPT cannot be used on the current CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxSupportError {
    /// CPU vendor is not `GenuineIntel` or CPUID.01H:ECX.VMX[bit 5] is 0.
    NotSupported,
    /// `IA32_FEATURE_CONTROL` is locked (`bit 0 = 1`) with VMX outside SMX disabled (`bit 2 = 0`).
    DisabledByFirmware,
    /// `IA32_FEATURE_CONTROL` is unlocked and VMX outside SMX is not enabled yet.
    FeatureControlUnlockedDisabled,
    /// `IA32_VMX_BASIC` advertises an invalid VMCS revision or region size (`0` or `> 4096`).
    InvalidVmcsBasic,
    /// `IA32_VMX_BASIC` does not support Write-Back (`6`) memory type for VMCS/VMXON regions.
    UnsupportedVmcsMemoryType(u8),
    /// Secondary processor-based VM-execution controls are not available.
    MissingSecondaryControls,
    /// Intel EPT (`PROC2_ENABLE_EPT`) is not supported by this CPU.
    MissingEpt,
    /// Unrestricted Guest (`PROC2_UNRESTRICTED_GUEST`) is not supported.
    MissingUnrestrictedGuest,
    /// 4-level EPT page walk (`EPT_VPID_CAP` bit 6) is not supported.
    MissingEpt4LevelWalk,
    /// Write-Back (`WB = 6`) EPT paging-structure memory type is not supported.
    MissingEptWriteBack,
    /// `INVEPT` instruction or context invalidation is not supported.
    MissingInvept,
    /// A required VMX control bit cannot be configured under the CPU's allowed-0/allowed-1 MSR.
    ControlConstraintViolation {
        kind: VmxControlKind,
        required_1: u32,
        required_0: u32,
        allowed_0: u32,
        allowed_1: u32,
    },
    /// Guest CR0/CR4 violates VMX fixed-bit requirements or sets `PG=1` without `PE=1`.
    InvalidControlRegister,
    /// Supplied `EPTP` value violates 4-level alignment, memory-type, or reserved-bit rules.
    InvalidEptPointer,
    /// EPT leaf entry is not a valid present 2 MiB leaf eligible for 4 KiB splitting.
    InvalidEptLeaf,
    /// All non-zero 16-bit `VPID` identifiers (`1..=65535`) are currently allocated.
    VpidExhausted,
}

impl VtxSupportError {
    /// Human-readable static diagnostic label for `/vm/virt/status` and kernel logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotSupported => "Intel VMX not advertised by CPUID",
            Self::DisabledByFirmware => {
                "Intel VMX locked disabled by firmware (IA32_FEATURE_CONTROL)"
            }
            Self::FeatureControlUnlockedDisabled => {
                "IA32_FEATURE_CONTROL unlocked with VMX outside SMX disabled"
            }
            Self::InvalidVmcsBasic => "IA32_VMX_BASIC has invalid VMCS revision or region size",
            Self::UnsupportedVmcsMemoryType(_) => "VMCS memory type is not Write-Back (WB)",
            Self::MissingSecondaryControls => "VMX secondary processor-based controls unavailable",
            Self::MissingEpt => "Intel EPT unavailable",
            Self::MissingUnrestrictedGuest => "Intel Unrestricted Guest unavailable",
            Self::MissingEpt4LevelWalk => "4-level Intel EPT page walk unavailable",
            Self::MissingEptWriteBack => "Write-Back (WB) Intel EPT memory type unavailable",
            Self::MissingInvept => "INVEPT instruction unavailable",
            Self::ControlConstraintViolation { .. } => {
                "VMX control MSR rejected mandatory control bits"
            }
            Self::InvalidControlRegister => "CR0/CR4 violates VMX fixed-bit constraints",
            Self::InvalidEptPointer => {
                "EPTP value is misaligned or has invalid walk/memory-type bits"
            }
            Self::InvalidEptLeaf => "EPT entry is not a valid present 2 MiB leaf",
            Self::VpidExhausted => "All non-zero VPID identifiers are currently allocated",
        }
    }
}

/// Allowed-0 / allowed-1 control bit mask parsed from a 64-bit VMX control capability MSR.
///
/// - `allowed_0`: bits set to `1` MUST be `1` in the VMCS control field.
/// - `allowed_1`: bits set to `0` MUST be `0` in the VMCS control field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmxControlMask {
    pub allowed_0: u32,
    pub allowed_1: u32,
}

impl VmxControlMask {
    /// Decodes a 64-bit capability MSR (`low 32 = allowed_0`, `high 32 = allowed_1`).
    pub const fn from_msr(raw: u64) -> Self {
        Self {
            allowed_0: raw as u32,
            allowed_1: (raw >> 32) as u32,
        }
    }

    /// Returns `true` when bit `mask` is permitted to be set to `1`.
    pub const fn allows_one(self, mask: u32) -> bool {
        (self.allowed_1 & mask) == mask
    }

    /// Returns `true` when bit `mask` is permitted to be cleared to `0`.
    pub const fn allows_zero(self, mask: u32) -> bool {
        (self.allowed_0 & mask) == 0
    }
}

/// Computes a valid 32-bit VMCS control word from a capability MSR, desired optional bits,
/// mandatory-1 bits, and mandatory-0 bits. Fails closed if any mandatory constraint conflicts
/// with the CPU's allowed-0/allowed-1 settings.
pub const fn adjust_vmx_controls(
    kind: VmxControlKind,
    msr_raw: u64,
    desired: u32,
    required_1: u32,
    required_0: u32,
) -> Result<u32, VtxSupportError> {
    let mask = VmxControlMask::from_msr(msr_raw);
    if (required_1 & required_0) != 0
        || (required_1 & !mask.allowed_1) != 0
        || (required_0 & mask.allowed_0) != 0
    {
        return Err(VtxSupportError::ControlConstraintViolation {
            kind,
            required_1,
            required_0,
            allowed_0: mask.allowed_0,
            allowed_1: mask.allowed_1,
        });
    }
    let adjusted = (((desired | required_1) & !required_0) | mask.allowed_0) & mask.allowed_1;
    if (adjusted & required_1) != required_1 || (adjusted & required_0) != 0 {
        return Err(VtxSupportError::ControlConstraintViolation {
            kind,
            required_1,
            required_0,
            allowed_0: mask.allowed_0,
            allowed_1: mask.allowed_1,
        });
    }
    Ok(adjusted)
}

/// Applies VMX `FIXED0` / `FIXED1` constraints to a host/VMXON `CR0` or `CR4` value.
pub const fn adjust_vmx_fixed_cr(value: u64, fixed0: u64, fixed1: u64) -> u64 {
    (value | fixed0) & fixed1
}

/// Returns `true` when `value` already satisfies every mandatory-1 (`fixed0`) and mandatory-0
/// (`!fixed1`) bit for VMXON or VMCS host `CR0` / `CR4`.
pub const fn validate_vmx_fixed_cr(value: u64, fixed0: u64, fixed1: u64) -> bool {
    (value & fixed0) == fixed0 && (value & !fixed1) == 0
}

/// Adjusts a VMCS guest `CR0` value against `IA32_VMX_CR0_FIXED0/1`.
///
/// When `unrestricted_guest` is enabled (Intel SDM Vol. 3C Section 26.3.1.1), `CR0.PE` (bit 0)
/// and `CR0.PG` (bit 31) are relaxed and may remain `0`, while `PG=1` without `PE=1` is rejected.
pub const fn adjust_guest_cr0(
    value: u64,
    cr0_fixed0: u64,
    cr0_fixed1: u64,
    unrestricted_guest: bool,
) -> Result<u64, VtxSupportError> {
    if (value & CR0_PG) != 0 && (value & CR0_PE) == 0 {
        return Err(VtxSupportError::InvalidControlRegister);
    }
    let eff_fixed0 = if unrestricted_guest {
        cr0_fixed0 & !(CR0_PE | CR0_PG)
    } else {
        cr0_fixed0
    };
    let adjusted = (value | eff_fixed0) & cr0_fixed1;
    if (adjusted & CR0_PG) != 0 && (adjusted & CR0_PE) == 0 {
        return Err(VtxSupportError::InvalidControlRegister);
    }
    Ok(adjusted)
}

/// Parsed and validated Intel VT-x / EPT / VPID hardware capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmxCapabilities {
    pub feature_control_locked: bool,
    pub vmx_enabled_outside_smx: bool,
    pub vmcs_revision_id: u32,
    pub vmcs_region_bytes: u16,
    pub phys_addr_32bit_only: bool,
    pub vmcs_memory_type: u8,
    pub true_controls: bool,
    pub pinbased: VmxControlMask,
    pub procbased: VmxControlMask,
    pub procbased2: VmxControlMask,
    pub exit: VmxControlMask,
    pub entry: VmxControlMask,
    pub ept_supported: bool,
    pub unrestricted_guest: bool,
    pub ept_4level_walk: bool,
    pub ept_wb: bool,
    pub ept_uc: bool,
    pub ept_2m_pages: bool,
    pub ept_1g_pages: bool,
    pub ept_execute_only: bool,
    pub ept_ad_flags: bool,
    pub invept_supported: bool,
    pub invept_single_context: bool,
    pub invept_all_context: bool,
    pub vpid_supported: bool,
    pub invvpid_supported: bool,
    pub invvpid_single_context: bool,
    pub invvpid_all_context: bool,
    pub cr0_fixed0: u64,
    pub cr0_fixed1: u64,
    pub cr4_fixed0: u64,
    pub cr4_fixed1: u64,
    pub raw_pinbased: u64,
    pub raw_procbased: u64,
    pub raw_procbased2: u64,
    pub raw_exit: u64,
    pub raw_entry: u64,
}

impl VmxCapabilities {
    /// Decodes a raw MSR snapshot into structured capabilities without failing on missing
    /// optional features, allowing callers to inspect exact feature flags for diagnostics.
    pub const fn decode(msrs: VmxMsrSnapshot) -> Self {
        let vmcs_revision_id = (msrs.vmx_basic as u32) & 0x7FFF_FFFF;
        let vmcs_region_bytes = ((msrs.vmx_basic >> 32) & 0x1FFF) as u16;
        let phys_addr_32bit_only = ((msrs.vmx_basic >> 48) & 1) != 0;
        let vmcs_memory_type = ((msrs.vmx_basic >> 50) & 0xF) as u8;
        let true_controls = ((msrs.vmx_basic >> 55) & 1) != 0;

        let pinbased = VmxControlMask::from_msr(msrs.pinbased_ctls);
        let procbased = VmxControlMask::from_msr(msrs.procbased_ctls);
        let has_secondary = procbased.allows_one(PROC_ACTIVATE_SECONDARY_CONTROLS);
        let procbased2 = if has_secondary {
            VmxControlMask::from_msr(msrs.procbased_ctls2)
        } else {
            VmxControlMask {
                allowed_0: 0,
                allowed_1: 0,
            }
        };
        let exit = VmxControlMask::from_msr(msrs.exit_ctls);
        let entry = VmxControlMask::from_msr(msrs.entry_ctls);

        let ept_supported = has_secondary && procbased2.allows_one(PROC2_ENABLE_EPT);
        let unrestricted_guest = ept_supported && procbased2.allows_one(PROC2_UNRESTRICTED_GUEST);
        let vpid_supported = has_secondary && procbased2.allows_one(PROC2_ENABLE_VPID);
        let cap = if ept_supported || vpid_supported {
            msrs.ept_vpid_cap
        } else {
            0
        };

        Self {
            feature_control_locked: (msrs.feature_control & FEATURE_CONTROL_LOCK) != 0,
            vmx_enabled_outside_smx: (msrs.feature_control & FEATURE_CONTROL_VMXON_OUTSIDE_SMX)
                != 0,
            vmcs_revision_id,
            vmcs_region_bytes,
            phys_addr_32bit_only,
            vmcs_memory_type,
            true_controls,
            pinbased,
            procbased,
            procbased2,
            exit,
            entry,
            ept_supported,
            unrestricted_guest,
            ept_4level_walk: (cap & EPT_CAP_PAGE_WALK_4) != 0,
            ept_wb: (cap & EPT_CAP_MEMORY_TYPE_WB) != 0,
            ept_uc: (cap & EPT_CAP_MEMORY_TYPE_UC) != 0,
            ept_2m_pages: (cap & EPT_CAP_2M_PAGES) != 0,
            ept_1g_pages: (cap & EPT_CAP_1G_PAGES) != 0,
            ept_execute_only: (cap & EPT_CAP_EXECUTE_ONLY) != 0,
            ept_ad_flags: (cap & EPT_CAP_AD_FLAGS) != 0,
            invept_supported: (cap & EPT_CAP_INVEPT) != 0,
            invept_single_context: (cap & EPT_CAP_INVEPT_SINGLE_CONTEXT) != 0,
            invept_all_context: (cap & EPT_CAP_INVEPT_ALL_CONTEXT) != 0,
            vpid_supported,
            invvpid_supported: (cap & EPT_CAP_INVVPID) != 0,
            invvpid_single_context: (cap & EPT_CAP_INVVPID_SINGLE_CONTEXT) != 0,
            invvpid_all_context: (cap & EPT_CAP_INVVPID_ALL_CONTEXT) != 0,
            cr0_fixed0: msrs.cr0_fixed0,
            cr0_fixed1: msrs.cr0_fixed1,
            cr4_fixed0: msrs.cr4_fixed0,
            cr4_fixed1: msrs.cr4_fixed1,
            raw_pinbased: msrs.pinbased_ctls,
            raw_procbased: msrs.procbased_ctls,
            raw_procbased2: if has_secondary {
                msrs.procbased_ctls2
            } else {
                0
            },
            raw_exit: msrs.exit_ctls,
            raw_entry: msrs.entry_ctls,
        }
    }

    /// Validates that all requirements for CranOS's Intel VT-x/EPT hypervisor backend are met.
    pub const fn validate_for_cranos(&self) -> Result<(), VtxSupportError> {
        if self.feature_control_locked && !self.vmx_enabled_outside_smx {
            return Err(VtxSupportError::DisabledByFirmware);
        }
        if !self.feature_control_locked && !self.vmx_enabled_outside_smx {
            return Err(VtxSupportError::FeatureControlUnlockedDisabled);
        }
        if self.vmcs_revision_id == 0
            || self.vmcs_region_bytes == 0
            || self.vmcs_region_bytes > 4096
        {
            return Err(VtxSupportError::InvalidVmcsBasic);
        }
        if self.vmcs_memory_type != EptMemoryType::WriteBack as u8 {
            return Err(VtxSupportError::UnsupportedVmcsMemoryType(
                self.vmcs_memory_type,
            ));
        }
        if !self.procbased.allows_one(PROC_ACTIVATE_SECONDARY_CONTROLS) {
            return Err(VtxSupportError::MissingSecondaryControls);
        }
        if !self.ept_supported {
            return Err(VtxSupportError::MissingEpt);
        }
        if !self.unrestricted_guest {
            return Err(VtxSupportError::MissingUnrestrictedGuest);
        }
        if !self.ept_4level_walk {
            return Err(VtxSupportError::MissingEpt4LevelWalk);
        }
        if !self.ept_wb {
            return Err(VtxSupportError::MissingEptWriteBack);
        }
        if !self.invept_supported || !(self.invept_single_context || self.invept_all_context) {
            return Err(VtxSupportError::MissingInvept);
        }
        if !self.exit.allows_one(EXIT_HOST_ADDRESS_SPACE_SIZE) {
            return Err(VtxSupportError::ControlConstraintViolation {
                kind: VmxControlKind::VmExit,
                required_1: EXIT_HOST_ADDRESS_SPACE_SIZE,
                required_0: 0,
                allowed_0: self.exit.allowed_0,
                allowed_1: self.exit.allowed_1,
            });
        }
        Ok(())
    }

    /// Parses and validates a raw MSR snapshot in one step, failing closed on any missing
    /// mandatory VT-x/EPT/Unrestricted-Guest requirement.
    pub const fn from_msrs(msrs: VmxMsrSnapshot) -> Result<Self, VtxSupportError> {
        let caps = Self::decode(msrs);
        match caps.validate_for_cranos() {
            Ok(()) => Ok(caps),
            Err(err) => Err(err),
        }
    }

    /// Returns `true` when `VPID` and at least one `INVVPID` invalidation type are supported.
    pub const fn can_use_vpid(&self) -> bool {
        self.vpid_supported
            && self.invvpid_supported
            && (self.invvpid_single_context || self.invvpid_all_context)
    }
}

// ============================================================================
// 4-Level Intel EPT Encoding, EPTP Builder & Span Planner
// ============================================================================

/// Intel EPT leaf memory type field (`bits 5:3`, SDM Table 29-7).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EptMemoryType {
    Uncacheable = 0,
    WriteCombining = 1,
    WriteThrough = 4,
    WriteProtected = 5,
    WriteBack = 6,
}

impl From<NptMemoryType> for EptMemoryType {
    fn from(value: NptMemoryType) -> Self {
        match value {
            NptMemoryType::WriteBack => Self::WriteBack,
            NptMemoryType::WriteCombining => Self::WriteCombining,
            NptMemoryType::Uncached => Self::Uncacheable,
        }
    }
}

/// Intel EPT access permissions (`R`, `W`, `X`) for a leaf page mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EptPermissions {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

impl EptPermissions {
    pub const RWX: Self = Self {
        read: true,
        write: true,
        execute: true,
    };
    pub const RW: Self = Self {
        read: true,
        write: true,
        execute: false,
    };
    pub const RX: Self = Self {
        read: true,
        write: false,
        execute: true,
    };
    pub const RO: Self = Self {
        read: true,
        write: false,
        execute: false,
    };
    pub const XO: Self = Self {
        read: false,
        write: false,
        execute: true,
    };

    /// Validates EPT permission combinations (SDM Table 29-6: `W=1, R=0` is always a
    /// misconfiguration; `X=1, R=0` requires `EPT_CAP_EXECUTE_ONLY`).
    pub const fn validate(self, allow_execute_only: bool) -> Result<(), EptError> {
        if !self.read && !self.write && !self.execute {
            return Err(EptError::EmptyPermissions);
        }
        if self.write && !self.read {
            return Err(EptError::WriteWithoutRead);
        }
        if self.execute && !self.read && !allow_execute_only {
            return Err(EptError::ExecuteOnlyUnsupported);
        }
        Ok(())
    }

    /// Encodes the low 3 permission bits (`bit 0 = R`, `bit 1 = W`, `bit 2 = X`).
    pub const fn bits(self) -> u64 {
        (self.read as u64) | ((self.write as u64) << 1) | ((self.execute as u64) << 2)
    }
}

/// Page size for one Intel EPT leaf span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EptPageSize {
    Page4K,
    Page2M,
}

impl EptPageSize {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Page4K => PAGE_4K,
            Self::Page2M => PAGE_2M,
        }
    }
}

impl From<NptPageSize> for EptPageSize {
    fn from(value: NptPageSize) -> Self {
        match value {
            NptPageSize::Page4K => Self::Page4K,
            NptPageSize::Page2M => Self::Page2M,
        }
    }
}

/// Errors returned while validating EPT spans, entries, or `EPTP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EptError {
    ZeroLength,
    MisalignedAddress,
    AddressOverflow,
    GuestAddressOutOfRange,
    HostAddressOutOfRange,
    OverlappingGuestRange,
    EmptyPermissions,
    WriteWithoutRead,
    ExecuteOnlyUnsupported,
    InvalidEptpMemoryType,
    HugePage2MUnsupported,
}

/// Input range descriptor for constructing an [`EptPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EptRangeRequest {
    pub guest_gpa: u64,
    pub host_hpa: u64,
    pub size: u64,
    pub memory_type: EptMemoryType,
    pub permissions: EptPermissions,
    pub ignore_pat: bool,
}

/// One contiguous, identically-attributed run of Intel EPT leaf entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EptSpan {
    pub guest_gpa: u64,
    pub host_hpa: u64,
    pub page_size: EptPageSize,
    pub page_count: u64,
    pub memory_type: EptMemoryType,
    pub permissions: EptPermissions,
    pub ignore_pat: bool,
}

impl EptSpan {
    pub const fn byte_len(self) -> u64 {
        self.page_count * self.page_size.bytes()
    }

    pub const fn guest_end(self) -> u64 {
        self.guest_gpa + self.byte_len()
    }

    pub const fn host_end(self) -> u64 {
        self.host_hpa + self.byte_len()
    }

    /// Encodes the 64-bit Intel EPT leaf entry (4 KiB PTE or 2 MiB PDE with `PS=1`) for
    /// `page_index` within this span.
    pub const fn leaf_entry(self, page_index: u64) -> Option<u64> {
        if page_index >= self.page_count {
            return None;
        }
        let hpa = self.host_hpa + page_index * self.page_size.bytes();
        let addr_mask = match self.page_size {
            EptPageSize::Page4K => EPT_ADDR_MASK_4K,
            EptPageSize::Page2M => EPT_ADDR_MASK_2M,
        };
        if (hpa & !addr_mask) != 0 {
            return None;
        }
        let mut entry =
            (hpa & addr_mask) | self.permissions.bits() | ((self.memory_type as u64) << 3);
        if self.ignore_pat {
            entry |= 1 << 6;
        }
        if matches!(self.page_size, EptPageSize::Page2M) {
            entry |= 1 << 7;
        }
        Some(entry)
    }
}

/// Encodes a non-leaf EPT paging-structure entry (PML4E, PDPTE, or non-leaf PDE) pointing to
/// the 4 KiB-aligned physical address `child_table_pa`.
pub const fn encode_ept_table_entry(child_table_pa: u64) -> Result<u64, EptError> {
    if child_table_pa == 0 || (child_table_pa & (PAGE_4K - 1)) != 0 {
        return Err(EptError::MisalignedAddress);
    }
    if child_table_pa >= MAX_PHYS_ADDR {
        return Err(EptError::HostAddressOutOfRange);
    }
    Ok((child_table_pa & EPT_ADDR_MASK_4K) | EptPermissions::RWX.bits())
}

/// Builds the 64-bit `EPTP` value for VMCS field `0x201A` (`EptPointer`) using a 4-level EPT
/// page-walk (`bits 5:3 = 3`). Only `UC (0)` and `WB (6)` are architecturally valid for `EPTP`.
pub const fn build_eptp(
    pml4_phys: u64,
    memory_type: EptMemoryType,
    enable_ad_flags: bool,
) -> Result<u64, EptError> {
    if pml4_phys == 0 || (pml4_phys & (PAGE_4K - 1)) != 0 {
        return Err(EptError::MisalignedAddress);
    }
    if pml4_phys >= MAX_PHYS_ADDR {
        return Err(EptError::HostAddressOutOfRange);
    }
    let mt = match memory_type {
        EptMemoryType::Uncacheable => 0u64,
        EptMemoryType::WriteBack => 6u64,
        _ => return Err(EptError::InvalidEptpMemoryType),
    };
    let mut eptp = (pml4_phys & EPT_ADDR_MASK_4K) | mt | (3u64 << 3);
    if enable_ad_flags {
        eptp |= 1 << 6;
    }
    Ok(eptp)
}

/// Single encoded EPT leaf mapping produced by [`build_ept_entries`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedEptLeaf {
    pub guest_gpa: u64,
    pub page_size: EptPageSize,
    pub entry: u64,
}

/// Validated, sorted, non-overlapping 4-level Intel EPT mapping plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EptPlan {
    spans: Vec<EptSpan>,
}

impl EptPlan {
    /// Returns the sorted, non-overlapping EPT leaf spans.
    pub fn spans(&self) -> &[EptSpan] {
        &self.spans
    }

    /// Total mapped bytes across all spans.
    pub fn mapped_bytes(&self) -> u64 {
        self.spans.iter().map(|s| s.byte_len()).sum()
    }

    /// Builds a validated EPT plan from generic [`EptRangeRequest`] descriptors, decomposing
    /// aligned interiors into 2 MiB leaves when `allow_2m` is `true` and 4 KiB leaves otherwise.
    pub fn from_ranges(
        requests: &[EptRangeRequest],
        allow_2m: bool,
        allow_execute_only: bool,
    ) -> Result<Self, EptError> {
        let mut guest_ranges: Vec<Range<u64>> = Vec::with_capacity(requests.len());
        let mut spans = Vec::new();
        for req in requests {
            validate_ept_range(req.guest_gpa, req.host_hpa, req.size)?;
            req.permissions.validate(allow_execute_only)?;
            let range = req.guest_gpa..(req.guest_gpa + req.size);
            if guest_ranges
                .iter()
                .any(|prev| prev.start < range.end && range.start < prev.end)
            {
                return Err(EptError::OverlappingGuestRange);
            }
            guest_ranges.push(range);
            decompose_ept_range(*req, allow_2m, &mut spans);
        }
        spans.sort_by_key(|s| s.guest_gpa);
        for pair in spans.windows(2) {
            if pair[0].guest_end() > pair[1].guest_gpa {
                return Err(EptError::OverlappingGuestRange);
            }
        }
        Ok(Self { spans })
    }

    /// Converts validated CranOS [`NptSpan`] descriptors into an equivalent 4-level [`EptPlan`].
    pub fn from_npt_spans(npt_spans: &[NptSpan], allow_2m: bool) -> Result<Self, EptError> {
        let mut reqs = Vec::with_capacity(npt_spans.len());
        for span in npt_spans {
            if span.page_count == 0 {
                return Err(EptError::ZeroLength);
            }
            let size = span
                .page_count
                .checked_mul(span.page_size.bytes())
                .ok_or(EptError::AddressOverflow)?;
            if matches!(span.page_size, NptPageSize::Page2M) {
                if !allow_2m {
                    return Err(EptError::HugePage2MUnsupported);
                }
                if !span.guest_gpa.is_multiple_of(PAGE_2M) || !span.host_hpa.is_multiple_of(PAGE_2M)
                {
                    return Err(EptError::MisalignedAddress);
                }
            }
            let permissions = if span.writable {
                EptPermissions::RWX
            } else {
                EptPermissions::RX
            };
            reqs.push(EptRangeRequest {
                guest_gpa: span.guest_gpa,
                host_hpa: span.host_hpa,
                size,
                memory_type: EptMemoryType::from(span.memory_type),
                permissions,
                ignore_pat: false,
            });
        }
        Self::from_ranges(&reqs, allow_2m, false)
    }
}

/// Expands validated [`EptSpan`] runs into individual encoded leaf entries for programming or testing.
pub fn build_ept_entries(spans: &[EptSpan]) -> Result<Vec<EncodedEptLeaf>, EptError> {
    let mut out = Vec::new();
    for &span in spans {
        if span.page_count == 0 {
            return Err(EptError::ZeroLength);
        }
        let size = span
            .page_count
            .checked_mul(span.page_size.bytes())
            .ok_or(EptError::AddressOverflow)?;
        validate_ept_range(span.guest_gpa, span.host_hpa, size)?;
        if matches!(span.page_size, EptPageSize::Page2M)
            && (!span.guest_gpa.is_multiple_of(PAGE_2M) || !span.host_hpa.is_multiple_of(PAGE_2M))
        {
            return Err(EptError::MisalignedAddress);
        }
        for idx in 0..span.page_count {
            let entry = span.leaf_entry(idx).ok_or(EptError::MisalignedAddress)?;
            out.push(EncodedEptLeaf {
                guest_gpa: span.guest_gpa + idx * span.page_size.bytes(),
                page_size: span.page_size,
                entry,
            });
        }
    }
    Ok(out)
}

fn validate_ept_range(guest_gpa: u64, host_hpa: u64, size: u64) -> Result<(), EptError> {
    if size == 0 {
        return Err(EptError::ZeroLength);
    }
    if !guest_gpa.is_multiple_of(PAGE_4K)
        || !host_hpa.is_multiple_of(PAGE_4K)
        || !size.is_multiple_of(PAGE_4K)
    {
        return Err(EptError::MisalignedAddress);
    }
    let guest_end = guest_gpa
        .checked_add(size)
        .ok_or(EptError::AddressOverflow)?;
    let host_end = host_hpa
        .checked_add(size)
        .ok_or(EptError::AddressOverflow)?;
    if guest_end > MAX_EPT_4LEVEL_GPA {
        return Err(EptError::GuestAddressOutOfRange);
    }
    if host_end > MAX_PHYS_ADDR {
        return Err(EptError::HostAddressOutOfRange);
    }
    Ok(())
}

fn decompose_ept_range(req: EptRangeRequest, allow_2m: bool, out: &mut Vec<EptSpan>) {
    let mut guest = req.guest_gpa;
    let mut host = req.host_hpa;
    let mut rem = req.size;
    let can_use_2m = allow_2m && (guest & (PAGE_2M - 1)) == (host & (PAGE_2M - 1));
    if !can_use_2m {
        out.push(EptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: EptPageSize::Page4K,
            page_count: rem / PAGE_4K,
            memory_type: req.memory_type,
            permissions: req.permissions,
            ignore_pat: req.ignore_pat,
        });
        return;
    }

    let head_misalign = guest & (PAGE_2M - 1);
    if head_misalign != 0 {
        let head = rem.min(PAGE_2M - head_misalign);
        out.push(EptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: EptPageSize::Page4K,
            page_count: head / PAGE_4K,
            memory_type: req.memory_type,
            permissions: req.permissions,
            ignore_pat: req.ignore_pat,
        });
        guest += head;
        host += head;
        rem -= head;
    }

    let huge_pages = rem / PAGE_2M;
    if huge_pages > 0 {
        let huge_bytes = huge_pages * PAGE_2M;
        out.push(EptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: EptPageSize::Page2M,
            page_count: huge_pages,
            memory_type: req.memory_type,
            permissions: req.permissions,
            ignore_pat: req.ignore_pat,
        });
        guest += huge_bytes;
        host += huge_bytes;
        rem -= huge_bytes;
    }

    if rem > 0 {
        out.push(EptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: EptPageSize::Page4K,
            page_count: rem / PAGE_4K,
            memory_type: req.memory_type,
            permissions: req.permissions,
            ignore_pat: req.ignore_pat,
        });
    }
}

// ============================================================================
// Typed VMCS Field Encodings (Intel SDM Vol. 3C Appendix B)
// ============================================================================

/// Typed Intel VMCS field encodings passed to `VMREAD` / `VMWRITE`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmcsField {
    // 16-bit Control / Guest / Host fields
    VirtualProcessorId = 0x0000,
    GuestEsSelector = 0x0800,
    GuestCsSelector = 0x0802,
    GuestSsSelector = 0x0804,
    GuestDsSelector = 0x0806,
    GuestFsSelector = 0x0808,
    GuestGsSelector = 0x080A,
    GuestLdtrSelector = 0x080C,
    GuestTrSelector = 0x080E,
    HostEsSelector = 0x0C00,
    HostCsSelector = 0x0C02,
    HostSsSelector = 0x0C04,
    HostDsSelector = 0x0C06,
    HostFsSelector = 0x0C08,
    HostGsSelector = 0x0C0A,
    HostTrSelector = 0x0C0C,

    // 64-bit Control / Read-Only / Guest / Host fields
    IoBitmapA = 0x2000,
    IoBitmapB = 0x2002,
    MsrBitmap = 0x2004,
    TscOffset = 0x2010,
    VirtualApicPageAddr = 0x2012,
    ApicAccessAddr = 0x2014,
    EptPointer = 0x201A,
    GuestPhysicalAddress = 0x2400,
    VmcsLinkPointer = 0x2800,
    GuestIa32Debugctl = 0x2802,
    GuestIa32Pat = 0x2804,
    GuestIa32Efer = 0x2806,
    HostIa32Pat = 0x2C00,
    HostIa32Efer = 0x2C02,

    // 32-bit Control / Read-Only / Guest / Host fields
    PinBasedVmExecControls = 0x4000,
    ProcBasedVmExecControls = 0x4002,
    ExceptionBitmap = 0x4004,
    PageFaultErrorCodeMask = 0x4006,
    PageFaultErrorCodeMatch = 0x4008,
    Cr3TargetCount = 0x400A,
    VmExitControls = 0x400C,
    VmExitMsrStoreCount = 0x400E,
    VmExitMsrLoadCount = 0x4010,
    VmEntryControls = 0x4012,
    VmEntryMsrLoadCount = 0x4014,
    VmEntryIntrInfo = 0x4016,
    VmEntryExceptionErrorCode = 0x4018,
    VmEntryInstructionLen = 0x401A,
    SecondaryProcBasedVmExecControls = 0x401E,
    VmInstructionError = 0x4400,
    VmExitReason = 0x4402,
    VmExitIntrInfo = 0x4404,
    VmExitIntrErrorCode = 0x4406,
    IdtVectoringInfo = 0x4408,
    VmExitInstructionLen = 0x440C,
    VmExitInstructionInfo = 0x440E,
    GuestEsLimit = 0x4800,
    GuestCsLimit = 0x4802,
    GuestSsLimit = 0x4804,
    GuestDsLimit = 0x4806,
    GuestFsLimit = 0x4808,
    GuestGsLimit = 0x480A,
    GuestLdtrLimit = 0x480C,
    GuestTrLimit = 0x480E,
    GuestGdtrLimit = 0x4810,
    GuestIdtrLimit = 0x4812,
    GuestEsAccessRights = 0x4814,
    GuestCsAccessRights = 0x4816,
    GuestSsAccessRights = 0x4818,
    GuestDsAccessRights = 0x481A,
    GuestFsAccessRights = 0x481C,
    GuestGsAccessRights = 0x481E,
    GuestLdtrAccessRights = 0x4820,
    GuestTrAccessRights = 0x4822,
    GuestInterruptibilityState = 0x4824,
    GuestActivityState = 0x4826,
    GuestSysenterCs = 0x482A,
    VmxPreemptionTimerValue = 0x482E,
    HostIa32SysenterCs = 0x4C00,

    // Natural-width Control / Read-Only / Guest / Host fields
    Cr0GuestHostMask = 0x6000,
    Cr4GuestHostMask = 0x6002,
    Cr0ReadShadow = 0x6004,
    Cr4ReadShadow = 0x6006,
    ExitQualification = 0x6400,
    GuestLinearAddress = 0x640A,
    GuestCr0 = 0x6800,
    GuestCr3 = 0x6802,
    GuestCr4 = 0x6804,
    GuestEsBase = 0x6806,
    GuestCsBase = 0x6808,
    GuestSsBase = 0x680A,
    GuestDsBase = 0x680C,
    GuestFsBase = 0x680E,
    GuestGsBase = 0x6810,
    GuestLdtrBase = 0x6812,
    GuestTrBase = 0x6814,
    GuestGdtrBase = 0x6816,
    GuestIdtrBase = 0x6818,
    GuestDr7 = 0x681A,
    GuestRsp = 0x681C,
    GuestRip = 0x681E,
    GuestRflags = 0x6820,
    GuestPendingDebugExceptions = 0x6822,
    GuestSysenterEsp = 0x6824,
    GuestSysenterEip = 0x6826,
    HostCr0 = 0x6C00,
    HostCr3 = 0x6C02,
    HostCr4 = 0x6C04,
    HostFsBase = 0x6C06,
    HostGsBase = 0x6C08,
    HostTrBase = 0x6C0A,
    HostGdtrBase = 0x6C0C,
    HostIdtrBase = 0x6C0E,
    HostIa32SysenterEsp = 0x6C10,
    HostIa32SysenterEip = 0x6C12,
    HostRsp = 0x6C14,
    HostRip = 0x6C16,
}

impl VmcsField {
    /// Returns the raw VMCS encoding integer passed to `VMREAD`/`VMWRITE`.
    pub const fn encoding(self) -> u64 {
        self as u32 as u64
    }
}

// ============================================================================
// VM-Exit Reason & EPT Violation Qualification Decoders (SDM Appendix C & Table 28-7)
// ============================================================================

/// Decoded basic VM-exit reason (`VMCS[VmExitReason][15:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmxExitReason {
    ExceptionOrNmi,
    ExternalInterrupt,
    TripleFault,
    InitSignal,
    StartupIpi,
    InterruptWindow,
    NmiWindow,
    Cpuid,
    Hlt,
    Invd,
    Invlpg,
    Rdpmc,
    Rdtsc,
    Vmcall,
    CrAccess,
    MovDr,
    IoInstruction,
    Rdmsr,
    Wrmsr,
    VmEntryFailureGuestState,
    VmEntryFailureMsrLoading,
    Mwait,
    Monitor,
    Pause,
    EptViolation,
    EptMisconfiguration,
    VmxPreemptionTimerExpired,
    Xsetbv,
    ApicWrite,
    Unknown(u16),
}

/// Full decoded `VMCS[VmExitReason]` register including the VM-entry failure flag (`bit 31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedVmExit {
    pub reason: VmxExitReason,
    pub basic_code: u16,
    pub vm_entry_failure: bool,
}

impl VmxExitReason {
    /// Decodes a raw 32-bit `VMCS[VmExitReason]` value.
    pub const fn decode_raw(raw: u32) -> DecodedVmExit {
        let basic_code = (raw & 0xFFFF) as u16;
        let reason = match basic_code {
            0 => Self::ExceptionOrNmi,
            1 => Self::ExternalInterrupt,
            2 => Self::TripleFault,
            3 => Self::InitSignal,
            4 => Self::StartupIpi,
            7 => Self::InterruptWindow,
            8 => Self::NmiWindow,
            10 => Self::Cpuid,
            12 => Self::Hlt,
            13 => Self::Invd,
            14 => Self::Invlpg,
            15 => Self::Rdpmc,
            16 => Self::Rdtsc,
            18 => Self::Vmcall,
            28 => Self::CrAccess,
            29 => Self::MovDr,
            30 => Self::IoInstruction,
            31 => Self::Rdmsr,
            32 => Self::Wrmsr,
            33 => Self::VmEntryFailureGuestState,
            34 => Self::VmEntryFailureMsrLoading,
            36 => Self::Mwait,
            39 => Self::Monitor,
            40 => Self::Pause,
            48 => Self::EptViolation,
            49 => Self::EptMisconfiguration,
            52 => Self::VmxPreemptionTimerExpired,
            55 => Self::Xsetbv,
            56 => Self::ApicWrite,
            other => Self::Unknown(other),
        };
        DecodedVmExit {
            reason,
            basic_code,
            vm_entry_failure: (raw & (1u32 << 31)) != 0,
        }
    }
}

/// Decoded Intel EPT-violation Exit Qualification (`VMCS[ExitQualification]`, SDM Table 28-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EptViolationInfo {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
    pub gpa_readable: bool,
    pub gpa_writable: bool,
    pub gpa_executable: bool,
    pub guest_linear_valid: bool,
    pub final_translation: bool,
    pub nmi_unblocking_due_to_iret: bool,
}

impl EptViolationInfo {
    /// Decodes the 64-bit exit qualification for an `EptViolation` (`basic_code = 48`).
    pub const fn from_qualification(qual: u64) -> Self {
        Self {
            read: (qual & (1 << 0)) != 0,
            write: (qual & (1 << 1)) != 0,
            execute: (qual & (1 << 2)) != 0,
            gpa_readable: (qual & (1 << 3)) != 0,
            gpa_writable: (qual & (1 << 4)) != 0,
            gpa_executable: (qual & (1 << 5)) != 0,
            guest_linear_valid: (qual & (1 << 7)) != 0,
            final_translation: (qual & (1 << 8)) != 0,
            nmi_unblocking_due_to_iret: (qual & (1 << 12)) != 0,
        }
    }

    /// Returns `true` when the faulting GPA had no read, write, or execute EPT permissions.
    pub const fn is_not_present(self) -> bool {
        !self.gpa_readable && !self.gpa_writable && !self.gpa_executable
    }

    /// Returns `true` when a guest write hit a present read-only EPT page (Copy-on-Write fault).
    pub const fn is_write_protect(self) -> bool {
        self.write && self.gpa_readable && !self.gpa_writable
    }
}

// ============================================================================
// VMCS Guest / Host Control Planner
// ============================================================================

/// Execution mode of the guest vCPU at VM-entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestMode {
    /// 16-bit real mode or unpaged 32-bit protected mode (uses Unrestricted Guest).
    UnrestrictedBoot,
    /// 64-bit IA-32e long mode (`ENTRY_IA32E_MODE_GUEST = 1`).
    LongMode64,
}

/// Desired VMCS control and register plan for launching one Intel VT-x/EPT guest vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsGuestLayout {
    pub pin_based: u32,
    pub proc_based: u32,
    pub proc_based2: u32,
    pub vm_exit: u32,
    pub vm_entry: u32,
    pub host_cr0: u64,
    pub host_cr4: u64,
    pub guest_cr0: u64,
    pub guest_cr4: u64,
    pub ept_pointer: u64,
    pub vpid: u16,
}

/// Parameters for [`VmcsGuestLayout::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsPlanParams {
    pub guest_mode: GuestMode,
    pub ept_pointer: u64,
    pub requested_vpid: u16,
    pub use_io_bitmaps: bool,
    pub use_msr_bitmaps: bool,
    pub host_cr0: u64,
    pub host_cr4: u64,
    pub guest_cr0: u64,
    pub guest_cr4: u64,
}

impl VmcsGuestLayout {
    /// Plans and validates all VMCS control fields and fixed CR0/CR4 register values against
    /// `caps`, failing closed if any required feature or control constraint is unsupported.
    pub const fn plan(
        caps: &VmxCapabilities,
        params: VmcsPlanParams,
    ) -> Result<Self, VtxSupportError> {
        if let Err(err) = caps.validate_for_cranos() {
            return Err(err);
        }
        if !is_valid_eptp(params.ept_pointer) {
            return Err(VtxSupportError::InvalidEptPointer);
        }

        let pin_based = match adjust_vmx_controls(
            VmxControlKind::PinBased,
            caps.raw_pinbased,
            PIN_EXTERNAL_INT_EXITING | PIN_NMI_EXITING,
            PIN_EXTERNAL_INT_EXITING,
            0,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };

        let mut proc_req1 = PROC_HLT_EXITING | PROC_ACTIVATE_SECONDARY_CONTROLS;
        let mut proc_req0 = 0u32;
        if params.use_io_bitmaps {
            proc_req1 |= PROC_USE_IO_BITMAPS;
            proc_req0 |= PROC_UNCONDITIONAL_IO_EXITING;
        } else {
            proc_req1 |= PROC_UNCONDITIONAL_IO_EXITING;
            proc_req0 |= PROC_USE_IO_BITMAPS;
        }
        if params.use_msr_bitmaps {
            proc_req1 |= PROC_USE_MSR_BITMAPS;
        }
        let proc_based = match adjust_vmx_controls(
            VmxControlKind::ProcBased,
            caps.raw_procbased,
            proc_req1 | PROC_MWAIT_EXITING | PROC_MONITOR_EXITING | PROC_PAUSE_EXITING,
            proc_req1,
            proc_req0,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };

        let enable_vpid = params.requested_vpid != 0 && caps.can_use_vpid();
        let proc2_req1 = PROC2_ENABLE_EPT | PROC2_UNRESTRICTED_GUEST;
        let mut proc2_desired = proc2_req1 | PROC2_ENABLE_RDTSCP | PROC2_ENABLE_INVPCID;
        if enable_vpid {
            proc2_desired |= PROC2_ENABLE_VPID;
        }
        let proc_based2 = match adjust_vmx_controls(
            VmxControlKind::ProcBased2,
            caps.raw_procbased2,
            proc2_desired,
            proc2_req1,
            0,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        let vpid = if (proc_based2 & PROC2_ENABLE_VPID) != 0 {
            params.requested_vpid
        } else {
            0
        };

        // Keep `EXIT_ACK_INTERRUPT_ON_EXIT` clear so host IDT + LAPIC EOI handle pending IRQs
        // naturally when the exit loop briefly pulses interrupts on `ExternalInterrupt`.
        let exit_desired = EXIT_HOST_ADDRESS_SPACE_SIZE
            | EXIT_SAVE_IA32_PAT
            | EXIT_LOAD_IA32_PAT
            | EXIT_SAVE_IA32_EFER
            | EXIT_LOAD_IA32_EFER;
        let vm_exit = match adjust_vmx_controls(
            VmxControlKind::VmExit,
            caps.raw_exit,
            exit_desired,
            EXIT_HOST_ADDRESS_SPACE_SIZE,
            EXIT_ACK_INTERRUPT_ON_EXIT,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };

        let (entry_req1, entry_req0) = match params.guest_mode {
            GuestMode::LongMode64 => (ENTRY_IA32E_MODE_GUEST, 0),
            GuestMode::UnrestrictedBoot => (0, ENTRY_IA32E_MODE_GUEST),
        };
        let vm_entry = match adjust_vmx_controls(
            VmxControlKind::VmEntry,
            caps.raw_entry,
            entry_req1 | ENTRY_LOAD_IA32_PAT | ENTRY_LOAD_IA32_EFER,
            entry_req1,
            entry_req0,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };

        let host_cr0 = adjust_vmx_fixed_cr(params.host_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let host_cr4 =
            adjust_vmx_fixed_cr(params.host_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
        // SDM Vol. 3C Section 26.3.1.1: IA-32e mode guests must have CR0.PE=1 and CR0.PG=1;
        // only unrestricted boot guests may clear PE/PG.
        let relax_pe_pg = matches!(params.guest_mode, GuestMode::UnrestrictedBoot);
        let guest_cr0 = match adjust_guest_cr0(
            params.guest_cr0,
            caps.cr0_fixed0,
            caps.cr0_fixed1,
            relax_pe_pg,
        ) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        let guest_cr4 = adjust_vmx_fixed_cr(
            params.guest_cr4 | CR4_VMXE,
            caps.cr4_fixed0,
            caps.cr4_fixed1,
        );

        Ok(Self {
            pin_based,
            proc_based,
            proc_based2,
            vm_exit,
            vm_entry,
            host_cr0,
            host_cr4,
            guest_cr0,
            guest_cr4,
            ept_pointer: params.ept_pointer,
            vpid,
        })
    }
}

/// Formats a concise diagnostic summary of [`VmxCapabilities`] for logs or status reports.
pub fn format_caps_summary(caps: &VmxCapabilities) -> String {
    format!(
        "rev={:#x} vmcs={}B true_ctls={} ept={} ug={} ept2m={} ept1g={} wb={} vpid={} invept={}",
        caps.vmcs_revision_id,
        caps.vmcs_region_bytes,
        caps.true_controls,
        caps.ept_supported,
        caps.unrestricted_guest,
        caps.ept_2m_pages,
        caps.ept_1g_pages,
        caps.ept_wb,
        caps.can_use_vpid(),
        caps.invept_supported
    )
}

// ============================================================================
// VMCS Pre-Entry Validators, Host/Guest State Planners & Exit Decoders
// ============================================================================

/// Returns `true` when `addr` is a canonical 48-bit x86-64 linear address.
pub const fn is_canonical_addr(addr: u64) -> bool {
    let upper = (addr as i64) >> 47;
    upper == 0 || upper == -1
}

/// Returns `true` when `eptp` encodes a valid 4-level `EPTP` (`UC=0` or `WB=6`, non-zero
/// 4 KiB-aligned 52-bit root PA, walk length = 4, and zero reserved bits).
pub const fn is_valid_eptp(eptp: u64) -> bool {
    let mt = eptp & 0x7;
    let walk = (eptp >> 3) & 0x7;
    let reserved = eptp & (0xF80 | !0x000F_FFFF_FFFF_FFFF);
    (eptp & EPT_ADDR_MASK_4K) != 0 && walk == 3 && (mt == 0 || mt == 6) && reserved == 0
}

/// Returns `true` when every byte of an `IA32_PAT` value holds an architectural PAT type
/// (`0=UC`, `1=WC`, `4=WT`, `5=WP`, `6=WB`, `7=UC-`).
pub const fn is_valid_pat(pat: u64) -> bool {
    let mut i = 0;
    while i < 8 {
        let entry = ((pat >> (i * 8)) & 0xFF) as u8;
        if !matches!(entry, 0 | 1 | 4 | 5 | 6 | 7) {
            return false;
        }
        i += 1;
    }
    true
}

/// Advances a canonical guest `RIP` by an architectural VM-exit instruction length (`1..=15`).
pub const fn advance_guest_rip(rip: u64, instruction_len: u32) -> Option<u64> {
    if instruction_len == 0 || instruction_len > 15 {
        return None;
    }
    if !is_canonical_addr(rip) {
        return None;
    }
    let next = match rip.checked_add(instruction_len as u64) {
        Some(v) => v,
        None => return None,
    };
    if !is_canonical_addr(next) {
        return None;
    }
    Some(next)
}

/// Operand width decoded from an Intel VMX `IO_INSTRUCTION` exit qualification.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoAccessSize {
    Byte1 = 1,
    Word2 = 2,
    Dword4 = 4,
}

/// Transfer direction decoded from an Intel VMX `IO_INSTRUCTION` exit qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoDirection {
    Out,
    In,
}

/// Decoded `IO_INSTRUCTION` exit qualification (`VMCS[ExitQualification]`, SDM Table 28-5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoExitInfo {
    pub size: IoAccessSize,
    pub direction: IoDirection,
    pub is_string: bool,
    pub is_rep: bool,
    pub immediate_operand: bool,
    pub port: u16,
}

impl IoExitInfo {
    /// Decodes the 64-bit exit qualification for `VmxExitReason::IoInstruction`.
    /// Returns `None` if bits `2:0` contain a reserved access-size encoding.
    pub const fn from_qualification(qual: u64) -> Option<Self> {
        let size = match qual & 0x7 {
            0 => IoAccessSize::Byte1,
            1 => IoAccessSize::Word2,
            3 => IoAccessSize::Dword4,
            _ => return None,
        };
        let direction = if (qual & (1 << 3)) != 0 {
            IoDirection::In
        } else {
            IoDirection::Out
        };
        Some(Self {
            size,
            direction,
            is_string: (qual & (1 << 4)) != 0,
            is_rep: (qual & (1 << 5)) != 0,
            immediate_operand: (qual & (1 << 6)) != 0,
            port: ((qual >> 16) & 0xFFFF) as u16,
        })
    }
}

/// Direction of an intercepted guest MSR instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsrAccessKind {
    Rdmsr,
    Wrmsr,
}

/// Decoded guest `RDMSR` / `WRMSR` VM-exit register view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsrExitInfo {
    pub kind: MsrAccessKind,
    pub msr: u32,
    pub write_value: Option<u64>,
}

impl MsrExitInfo {
    /// Decodes `Rdmsr` / `Wrmsr` guest registers (`ecx` = MSR index, `edx:eax` = write value).
    pub const fn decode(reason: VmxExitReason, rcx: u64, rax: u64, rdx: u64) -> Option<Self> {
        let msr = rcx as u32;
        match reason {
            VmxExitReason::Rdmsr => Some(Self {
                kind: MsrAccessKind::Rdmsr,
                msr,
                write_value: None,
            }),
            VmxExitReason::Wrmsr => Some(Self {
                kind: MsrAccessKind::Wrmsr,
                msr,
                write_value: Some(((rdx & 0xFFFF_FFFF) << 32) | (rax & 0xFFFF_FFFF)),
            }),
            _ => None,
        }
    }

    /// Splits a 64-bit MSR value into `(rax_low32, rdx_high32)` for completing guest `RDMSR`.
    pub const fn split_msr_value(val: u64) -> (u64, u64) {
        (val & 0xFFFF_FFFF, val >> 32)
    }
}

/// Decoded guest `VMCALL` hypercall ABI arguments (`rax`, `rdi`, `rsi`, `rdx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcallArgs {
    pub nr: u64,
    pub arg0: u64,
    pub arg1: u64,
    pub arg2: u64,
}

impl VmcallArgs {
    /// Extracts hypercall number and 3 register arguments from guest GPRs.
    pub const fn from_regs(rax: u64, rdi: u64, rsi: u64, rdx: u64) -> Self {
        Self {
            nr: rax,
            arg0: rdi,
            arg1: rsi,
            arg2: rdx,
        }
    }
}

/// Pre-entry VMCS host/guest validation failure reason (Intel SDM Vol. 3C Ch. 27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmcsValidationError {
    NonCanonicalAddress(&'static str),
    InvalidHostSelector(&'static str),
    InvalidGuestSelector(&'static str),
    InvalidCr3(&'static str),
    InvalidHostControlRegister(&'static str),
    InvalidGuestControlRegister(&'static str),
    InvalidHostEfer,
    InvalidGuestEfer,
    InvalidPat(&'static str),
    InvalidVmcsLinkPointer,
    InvalidGuestRflags,
    InvalidGuestDr7,
    InvalidGuestCsAccessRights,
    InvalidGuestTrAccessRights,
    InvalidEptPointer,
    UnsupportedCapability(VtxSupportError),
}

/// Host Ring-0 CPU state programmed into the VMCS host-state area (SDM Section 27.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsHostState {
    pub es_selector: u16,
    pub cs_selector: u16,
    pub ss_selector: u16,
    pub ds_selector: u16,
    pub fs_selector: u16,
    pub gs_selector: u16,
    pub tr_selector: u16,
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub tr_base: u64,
    pub gdtr_base: u64,
    pub idtr_base: u64,
    pub sysenter_cs: u32,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub ia32_pat: u64,
    pub ia32_efer: u64,
    pub rsp: u64,
    pub rip: u64,
}

impl VmcsHostState {
    /// Validates every architectural VMCS host-state check (SDM Vol. 3C Section 27.2.2–27.2.4).
    pub const fn validate(&self, caps: &VmxCapabilities) -> Result<(), VmcsValidationError> {
        // Every host segment selector must have RPL = 0 and TI = 0 (low 3 bits == 0);
        // CS and TR must additionally be non-zero.
        if self.cs_selector == 0 || (self.cs_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("cs"));
        }
        if self.tr_selector == 0 || (self.tr_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("tr"));
        }
        if (self.ss_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("ss"));
        }
        if (self.ds_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("ds"));
        }
        if (self.es_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("es"));
        }
        if (self.fs_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("fs"));
        }
        if (self.gs_selector & 0x7) != 0 {
            return Err(VmcsValidationError::InvalidHostSelector("gs"));
        }

        if !validate_vmx_fixed_cr(self.cr0, caps.cr0_fixed0, caps.cr0_fixed1)
            || (self.cr0 & (CR0_PE | CR0_PG)) != (CR0_PE | CR0_PG)
        {
            return Err(VmcsValidationError::InvalidHostControlRegister("cr0"));
        }
        if !validate_vmx_fixed_cr(self.cr4, caps.cr4_fixed0, caps.cr4_fixed1)
            || (self.cr4 & (CR4_PAE | CR4_VMXE)) != (CR4_PAE | CR4_VMXE)
        {
            return Err(VmcsValidationError::InvalidHostControlRegister("cr4"));
        }
        if self.cr3 == 0 || (self.cr3 & (PAGE_4K - 1)) != 0 || self.cr3 >= MAX_PHYS_ADDR {
            return Err(VmcsValidationError::InvalidCr3("host_cr3"));
        }
        if (self.ia32_efer & (EFER_LME | EFER_LMA)) != (EFER_LME | EFER_LMA) {
            return Err(VmcsValidationError::InvalidHostEfer);
        }
        if !is_valid_pat(self.ia32_pat) {
            return Err(VmcsValidationError::InvalidPat("host_pat"));
        }

        if !is_canonical_addr(self.fs_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_fs_base"));
        }
        if !is_canonical_addr(self.gs_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_gs_base"));
        }
        if !is_canonical_addr(self.tr_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_tr_base"));
        }
        if !is_canonical_addr(self.gdtr_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_gdtr_base"));
        }
        if !is_canonical_addr(self.idtr_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_idtr_base"));
        }
        if !is_canonical_addr(self.sysenter_esp) {
            return Err(VmcsValidationError::NonCanonicalAddress(
                "host_sysenter_esp",
            ));
        }
        if !is_canonical_addr(self.sysenter_eip) {
            return Err(VmcsValidationError::NonCanonicalAddress(
                "host_sysenter_eip",
            ));
        }
        if self.rsp == 0 || !is_canonical_addr(self.rsp) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_rsp"));
        }
        if self.rip == 0 || !is_canonical_addr(self.rip) {
            return Err(VmcsValidationError::NonCanonicalAddress("host_rip"));
        }
        Ok(())
    }
}

/// Guest segment descriptor fields programmed into the VMCS guest-state area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsGuestSegment {
    pub selector: u16,
    pub base: u64,
    pub limit: u32,
    pub access_rights: u32,
}

impl VmcsGuestSegment {
    /// Flat 64-bit Ring-0 code segment (`L=1, D=0, G=1, P=1, S=1, Type=0xB`).
    pub const fn code64(selector: u16) -> Self {
        Self {
            selector,
            base: 0,
            limit: 0xFFFF_FFFF,
            access_rights: GUEST_CS_ACCESS_RIGHTS_64,
        }
    }

    /// Flat 64-bit Ring-0 data/stack segment (`G=1, D/B=1, P=1, S=1, Type=0x3`).
    pub const fn data64(selector: u16) -> Self {
        Self {
            selector,
            base: 0,
            limit: 0xFFFF_FFFF,
            access_rights: GUEST_DATA_ACCESS_RIGHTS_64,
        }
    }

    /// 64-bit Busy TSS descriptor (`P=1, S=0, G=0, Type=0xB`, required for IA-32e guests).
    pub const fn busy_tss64(selector: u16, base: u64, limit: u32) -> Self {
        Self {
            selector,
            base,
            limit,
            access_rights: GUEST_TR_ACCESS_RIGHTS_64_BUSY,
        }
    }

    /// Unusable segment descriptor (e.g. `LDTR` when no LDT is installed).
    pub const fn unusable() -> Self {
        Self {
            selector: 0,
            base: 0,
            limit: 0,
            access_rights: GUEST_SEG_UNUSABLE,
        }
    }

    /// 16-bit real-mode code segment (`base = selector << 4`, `limit = 0xFFFF`, `P=1, S=1, Type=0xB`).
    pub const fn real16_code(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u64) << 4,
            limit: 0xFFFF,
            access_rights: GUEST_CS_ACCESS_RIGHTS_REAL16,
        }
    }

    /// 16-bit real-mode data/stack segment (`base = selector << 4`, `limit = 0xFFFF`, `P=1, S=1, Type=0x3`).
    pub const fn real16_data(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u64) << 4,
            limit: 0xFFFF,
            access_rights: GUEST_DATA_ACCESS_RIGHTS_REAL16,
        }
    }
}

/// Guest CPU state programmed into the VMCS guest-state area (SDM Section 27.3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsGuestState {
    pub mode: GuestMode,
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
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub dr7: u64,
    pub rsp: u64,
    pub rip: u64,
    pub rflags: u64,
    pub ia32_debugctl: u64,
    pub ia32_pat: u64,
    pub ia32_efer: u64,
    pub sysenter_cs: u32,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub activity_state: u32,
    pub interruptibility_state: u32,
    pub pending_debug_exceptions: u64,
    pub vmcs_link_pointer: u64,
}

impl VmcsGuestState {
    /// Builds a validated 64-bit IA-32e Ring-0 guest state for an identity-paged guest.
    pub const fn identity_long_mode_64(
        caps: &VmxCapabilities,
        cr3_gpa: u64,
        gdt_gpa: u64,
        tss_gpa: u64,
        rip: u64,
        rsp: u64,
    ) -> Result<Self, VmcsValidationError> {
        let cr0 = match adjust_guest_cr0(
            CR0_PE | CR0_MP | CR0_ET | CR0_NE | CR0_WP | CR0_PG,
            caps.cr0_fixed0,
            caps.cr0_fixed1,
            false,
        ) {
            Ok(v) => v,
            Err(_) => return Err(VmcsValidationError::InvalidGuestControlRegister("cr0")),
        };
        let cr4 = adjust_vmx_fixed_cr(
            CR4_PAE | CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_VMXE,
            caps.cr4_fixed0,
            caps.cr4_fixed1,
        );
        let state = Self {
            mode: GuestMode::LongMode64,
            es: VmcsGuestSegment::data64(0x10),
            cs: VmcsGuestSegment::code64(0x08),
            ss: VmcsGuestSegment::data64(0x10),
            ds: VmcsGuestSegment::data64(0x10),
            fs: VmcsGuestSegment::data64(0x10),
            gs: VmcsGuestSegment::data64(0x10),
            ldtr: VmcsGuestSegment::unusable(),
            tr: VmcsGuestSegment::busy_tss64(0x18, tss_gpa, 0x67),
            gdtr_base: gdt_gpa,
            gdtr_limit: 0x27,
            idtr_base: 0,
            idtr_limit: 0,
            cr0,
            cr3: cr3_gpa,
            cr4,
            dr7: 0x400,
            rsp,
            rip,
            rflags: 0x2,
            ia32_debugctl: 0,
            ia32_pat: DEFAULT_GUEST_PAT,
            ia32_efer: EFER_LME | EFER_LMA,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            activity_state: 0,
            interruptibility_state: 0,
            pending_debug_exceptions: 0,
            vmcs_link_pointer: VMCS_LINK_POINTER_NONE,
        };
        match state.validate(caps) {
            Ok(()) => Ok(state),
            Err(err) => Err(err),
        }
    }

    /// Builds a validated 16-bit real-mode guest state using Intel Unrestricted Guest
    /// (`CR0.PE = 0`, `CR0.PG = 0`, `IA32_EFER = 0`).
    pub const fn unrestricted_real_mode(
        caps: &VmxCapabilities,
        cs_selector: u16,
        rip: u16,
        ss_selector: u16,
        rsp: u16,
    ) -> Result<Self, VmcsValidationError> {
        if !caps.unrestricted_guest {
            return Err(VmcsValidationError::UnsupportedCapability(
                VtxSupportError::MissingUnrestrictedGuest,
            ));
        }
        let cr0 = match adjust_guest_cr0(CR0_ET | CR0_NE, caps.cr0_fixed0, caps.cr0_fixed1, true) {
            Ok(v) => v,
            Err(_) => return Err(VmcsValidationError::InvalidGuestControlRegister("cr0")),
        };
        let cr4 = adjust_vmx_fixed_cr(CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
        let data = VmcsGuestSegment::real16_data(ss_selector);
        let state = Self {
            mode: GuestMode::UnrestrictedBoot,
            es: data,
            cs: VmcsGuestSegment::real16_code(cs_selector),
            ss: data,
            ds: data,
            fs: data,
            gs: data,
            ldtr: VmcsGuestSegment::unusable(),
            tr: VmcsGuestSegment::busy_tss64(0, 0, 0xFFFF),
            gdtr_base: 0,
            gdtr_limit: 0xFFFF,
            idtr_base: 0,
            idtr_limit: 0x03FF,
            cr0,
            cr3: 0,
            cr4,
            dr7: 0x400,
            rsp: rsp as u64,
            rip: rip as u64,
            rflags: 0x2,
            ia32_debugctl: 0,
            ia32_pat: DEFAULT_GUEST_PAT,
            ia32_efer: 0,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            activity_state: 0,
            interruptibility_state: 0,
            pending_debug_exceptions: 0,
            vmcs_link_pointer: VMCS_LINK_POINTER_NONE,
        };
        match state.validate(caps) {
            Ok(()) => Ok(state),
            Err(err) => Err(err),
        }
    }

    /// Validates VMCS guest-state invariants (SDM Vol. 3C Section 27.3.1).
    pub const fn validate(&self, caps: &VmxCapabilities) -> Result<(), VmcsValidationError> {
        let relax_pe_pg = matches!(self.mode, GuestMode::UnrestrictedBoot);
        let eff_cr0_fixed0 = if relax_pe_pg {
            caps.cr0_fixed0 & !(CR0_PE | CR0_PG)
        } else {
            caps.cr0_fixed0
        };
        if !validate_vmx_fixed_cr(self.cr0, eff_cr0_fixed0, caps.cr0_fixed1) {
            return Err(VmcsValidationError::InvalidGuestControlRegister("cr0"));
        }
        if (self.cr0 & CR0_PG) != 0 && (self.cr0 & CR0_PE) == 0 {
            return Err(VmcsValidationError::InvalidGuestControlRegister("cr0"));
        }
        if !validate_vmx_fixed_cr(self.cr4, caps.cr4_fixed0, caps.cr4_fixed1) {
            return Err(VmcsValidationError::InvalidGuestControlRegister("cr4"));
        }
        if (self.cr3 & (PAGE_4K - 1)) != 0 || self.cr3 >= MAX_PHYS_ADDR {
            return Err(VmcsValidationError::InvalidCr3("guest_cr3"));
        }
        if matches!(self.mode, GuestMode::LongMode64) {
            if (self.cr0 & (CR0_PE | CR0_PG)) != (CR0_PE | CR0_PG) {
                return Err(VmcsValidationError::InvalidGuestControlRegister("cr0"));
            }
            if (self.cr4 & CR4_PAE) == 0 {
                return Err(VmcsValidationError::InvalidGuestControlRegister("cr4"));
            }
            if (self.ia32_efer & (EFER_LME | EFER_LMA)) != (EFER_LME | EFER_LMA) {
                return Err(VmcsValidationError::InvalidGuestEfer);
            }
            // CS in IA-32e mode must be usable, present, L=1 (bit 13), D=0 (bit 14).
            let cs_ar = self.cs.access_rights;
            if (cs_ar & GUEST_SEG_UNUSABLE) != 0
                || (cs_ar & (1 << 7)) == 0
                || (cs_ar & (1 << 13)) == 0
                || (cs_ar & (1 << 14)) != 0
            {
                return Err(VmcsValidationError::InvalidGuestCsAccessRights);
            }
            // TR must be usable, present, S=0, Type=0xB (64-bit Busy TSS).
            let tr_ar = self.tr.access_rights;
            if (tr_ar & GUEST_SEG_UNUSABLE) != 0
                || (tr_ar & (1 << 7)) == 0
                || (tr_ar & (1 << 4)) != 0
                || (tr_ar & 0xF) != 0xB
            {
                return Err(VmcsValidationError::InvalidGuestTrAccessRights);
            }
        } else {
            if !caps.unrestricted_guest {
                return Err(VmcsValidationError::UnsupportedCapability(
                    VtxSupportError::MissingUnrestrictedGuest,
                ));
            }
            if (self.ia32_efer & EFER_LMA) != 0 {
                return Err(VmcsValidationError::InvalidGuestEfer);
            }
            let cs_ar = self.cs.access_rights;
            if (cs_ar & GUEST_SEG_UNUSABLE) != 0
                || (cs_ar & (1 << 7)) == 0
                || (cs_ar & (1 << 13)) != 0
            {
                return Err(VmcsValidationError::InvalidGuestCsAccessRights);
            }
            let tr_ar = self.tr.access_rights;
            let tr_ty = tr_ar & 0xF;
            if (tr_ar & GUEST_SEG_UNUSABLE) != 0
                || (tr_ar & (1 << 7)) == 0
                || (tr_ar & (1 << 4)) != 0
                || (tr_ty != 3 && tr_ty != 0xB)
            {
                return Err(VmcsValidationError::InvalidGuestTrAccessRights);
            }
        }

        // TR selector TI bit (bit 2) must always be 0; LDTR TI bit must be 0 when usable.
        if (self.tr.selector & (1 << 2)) != 0 {
            return Err(VmcsValidationError::InvalidGuestSelector("tr"));
        }
        if (self.ldtr.access_rights & GUEST_SEG_UNUSABLE) == 0
            && (self.ldtr.selector & (1 << 2)) != 0
        {
            return Err(VmcsValidationError::InvalidGuestSelector("ldtr"));
        }

        if !is_valid_pat(self.ia32_pat) {
            return Err(VmcsValidationError::InvalidPat("guest_pat"));
        }
        if self.vmcs_link_pointer != VMCS_LINK_POINTER_NONE {
            return Err(VmcsValidationError::InvalidVmcsLinkPointer);
        }
        if (self.rflags & 0x2) == 0 || (self.rflags >> 22) != 0 {
            return Err(VmcsValidationError::InvalidGuestRflags);
        }
        if (self.dr7 >> 32) != 0 {
            return Err(VmcsValidationError::InvalidGuestDr7);
        }

        if !is_canonical_addr(self.rip) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_rip"));
        }
        if !is_canonical_addr(self.rsp) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_rsp"));
        }
        if !is_canonical_addr(self.gdtr_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_gdtr_base"));
        }
        if !is_canonical_addr(self.idtr_base) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_idtr_base"));
        }
        if !is_canonical_addr(self.tr.base) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_tr_base"));
        }
        if !is_canonical_addr(self.fs.base) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_fs_base"));
        }
        if !is_canonical_addr(self.gs.base) {
            return Err(VmcsValidationError::NonCanonicalAddress("guest_gs_base"));
        }
        if !is_canonical_addr(self.sysenter_esp) {
            return Err(VmcsValidationError::NonCanonicalAddress(
                "guest_sysenter_esp",
            ));
        }
        if !is_canonical_addr(self.sysenter_eip) {
            return Err(VmcsValidationError::NonCanonicalAddress(
                "guest_sysenter_eip",
            ));
        }
        Ok(())
    }
}

/// Complete validated VMCS configuration ready to be programmed via `VMWRITE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmcsRunConfig {
    pub controls: VmcsGuestLayout,
    pub host: VmcsHostState,
    pub guest: VmcsGuestState,
}

impl VmcsRunConfig {
    /// Validates controls, host state, guest state, and `EPTP` together fail-closed.
    pub const fn build(
        caps: &VmxCapabilities,
        plan_params: VmcsPlanParams,
        host: VmcsHostState,
        guest: VmcsGuestState,
    ) -> Result<Self, VmcsValidationError> {
        if !is_valid_eptp(plan_params.ept_pointer) {
            return Err(VmcsValidationError::InvalidEptPointer);
        }
        let controls = match VmcsGuestLayout::plan(caps, plan_params) {
            Ok(c) => c,
            Err(err) => return Err(VmcsValidationError::UnsupportedCapability(err)),
        };
        if let Err(err) = host.validate(caps) {
            return Err(err);
        }
        if let Err(err) = guest.validate(caps) {
            return Err(err);
        }
        Ok(Self {
            controls,
            host,
            guest,
        })
    }

    /// Emits the complete deterministic sequence of `(VmcsField, value)` writes required to
    /// initialize a cleared VMCS prior to `VMLAUNCH`.
    pub fn field_writes(&self) -> Vec<(VmcsField, u64)> {
        let mut writes = Vec::with_capacity(80);
        // Execution, exit, and entry controls
        writes.push((
            VmcsField::PinBasedVmExecControls,
            self.controls.pin_based as u64,
        ));
        writes.push((
            VmcsField::ProcBasedVmExecControls,
            self.controls.proc_based as u64,
        ));
        writes.push((
            VmcsField::SecondaryProcBasedVmExecControls,
            self.controls.proc_based2 as u64,
        ));
        writes.push((VmcsField::VmExitControls, self.controls.vm_exit as u64));
        writes.push((VmcsField::VmEntryControls, self.controls.vm_entry as u64));
        writes.push((VmcsField::ExceptionBitmap, 0));
        writes.push((VmcsField::PageFaultErrorCodeMask, 0));
        writes.push((VmcsField::PageFaultErrorCodeMatch, 0));
        writes.push((VmcsField::Cr3TargetCount, 0));
        writes.push((VmcsField::VmExitMsrStoreCount, 0));
        writes.push((VmcsField::VmExitMsrLoadCount, 0));
        writes.push((VmcsField::VmEntryMsrLoadCount, 0));
        writes.push((VmcsField::VmEntryIntrInfo, 0));
        writes.push((VmcsField::EptPointer, self.controls.ept_pointer));
        if self.controls.vpid != 0 {
            writes.push((VmcsField::VirtualProcessorId, self.controls.vpid as u64));
        }
        writes.push((VmcsField::Cr0GuestHostMask, 0));
        writes.push((VmcsField::Cr4GuestHostMask, CR4_VMXE));
        writes.push((VmcsField::Cr0ReadShadow, self.guest.cr0));
        writes.push((VmcsField::Cr4ReadShadow, self.guest.cr4 & !CR4_VMXE));

        // Host-state area
        writes.push((VmcsField::HostEsSelector, self.host.es_selector as u64));
        writes.push((VmcsField::HostCsSelector, self.host.cs_selector as u64));
        writes.push((VmcsField::HostSsSelector, self.host.ss_selector as u64));
        writes.push((VmcsField::HostDsSelector, self.host.ds_selector as u64));
        writes.push((VmcsField::HostFsSelector, self.host.fs_selector as u64));
        writes.push((VmcsField::HostGsSelector, self.host.gs_selector as u64));
        writes.push((VmcsField::HostTrSelector, self.host.tr_selector as u64));
        writes.push((VmcsField::HostCr0, self.host.cr0));
        writes.push((VmcsField::HostCr3, self.host.cr3));
        writes.push((VmcsField::HostCr4, self.host.cr4));
        writes.push((VmcsField::HostFsBase, self.host.fs_base));
        writes.push((VmcsField::HostGsBase, self.host.gs_base));
        writes.push((VmcsField::HostTrBase, self.host.tr_base));
        writes.push((VmcsField::HostGdtrBase, self.host.gdtr_base));
        writes.push((VmcsField::HostIdtrBase, self.host.idtr_base));
        writes.push((VmcsField::HostIa32SysenterCs, self.host.sysenter_cs as u64));
        writes.push((VmcsField::HostIa32SysenterEsp, self.host.sysenter_esp));
        writes.push((VmcsField::HostIa32SysenterEip, self.host.sysenter_eip));
        if (self.controls.vm_exit & EXIT_LOAD_IA32_PAT) != 0 {
            writes.push((VmcsField::HostIa32Pat, self.host.ia32_pat));
        }
        if (self.controls.vm_exit & EXIT_LOAD_IA32_EFER) != 0 {
            writes.push((VmcsField::HostIa32Efer, self.host.ia32_efer));
        }
        writes.push((VmcsField::HostRsp, self.host.rsp));
        writes.push((VmcsField::HostRip, self.host.rip));

        // Guest-state area
        let push_seg = |out: &mut Vec<(VmcsField, u64)>,
                        seg: VmcsGuestSegment,
                        sel: VmcsField,
                        base: VmcsField,
                        lim: VmcsField,
                        ar: VmcsField| {
            out.push((sel, seg.selector as u64));
            out.push((base, seg.base));
            out.push((lim, seg.limit as u64));
            out.push((ar, seg.access_rights as u64));
        };
        push_seg(
            &mut writes,
            self.guest.es,
            VmcsField::GuestEsSelector,
            VmcsField::GuestEsBase,
            VmcsField::GuestEsLimit,
            VmcsField::GuestEsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.cs,
            VmcsField::GuestCsSelector,
            VmcsField::GuestCsBase,
            VmcsField::GuestCsLimit,
            VmcsField::GuestCsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.ss,
            VmcsField::GuestSsSelector,
            VmcsField::GuestSsBase,
            VmcsField::GuestSsLimit,
            VmcsField::GuestSsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.ds,
            VmcsField::GuestDsSelector,
            VmcsField::GuestDsBase,
            VmcsField::GuestDsLimit,
            VmcsField::GuestDsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.fs,
            VmcsField::GuestFsSelector,
            VmcsField::GuestFsBase,
            VmcsField::GuestFsLimit,
            VmcsField::GuestFsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.gs,
            VmcsField::GuestGsSelector,
            VmcsField::GuestGsBase,
            VmcsField::GuestGsLimit,
            VmcsField::GuestGsAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.ldtr,
            VmcsField::GuestLdtrSelector,
            VmcsField::GuestLdtrBase,
            VmcsField::GuestLdtrLimit,
            VmcsField::GuestLdtrAccessRights,
        );
        push_seg(
            &mut writes,
            self.guest.tr,
            VmcsField::GuestTrSelector,
            VmcsField::GuestTrBase,
            VmcsField::GuestTrLimit,
            VmcsField::GuestTrAccessRights,
        );
        writes.push((VmcsField::GuestGdtrBase, self.guest.gdtr_base));
        writes.push((VmcsField::GuestGdtrLimit, self.guest.gdtr_limit as u64));
        writes.push((VmcsField::GuestIdtrBase, self.guest.idtr_base));
        writes.push((VmcsField::GuestIdtrLimit, self.guest.idtr_limit as u64));
        writes.push((VmcsField::GuestCr0, self.guest.cr0));
        writes.push((VmcsField::GuestCr3, self.guest.cr3));
        writes.push((VmcsField::GuestCr4, self.guest.cr4));
        writes.push((VmcsField::GuestDr7, self.guest.dr7));
        writes.push((VmcsField::GuestRsp, self.guest.rsp));
        writes.push((VmcsField::GuestRip, self.guest.rip));
        writes.push((VmcsField::GuestRflags, self.guest.rflags));
        writes.push((VmcsField::GuestIa32Debugctl, self.guest.ia32_debugctl));
        if (self.controls.vm_entry & ENTRY_LOAD_IA32_PAT) != 0
            || (self.controls.vm_exit & EXIT_SAVE_IA32_PAT) != 0
        {
            writes.push((VmcsField::GuestIa32Pat, self.guest.ia32_pat));
        }
        if (self.controls.vm_entry & ENTRY_LOAD_IA32_EFER) != 0
            || (self.controls.vm_exit & EXIT_SAVE_IA32_EFER) != 0
        {
            writes.push((VmcsField::GuestIa32Efer, self.guest.ia32_efer));
        }
        writes.push((VmcsField::GuestSysenterCs, self.guest.sysenter_cs as u64));
        writes.push((VmcsField::GuestSysenterEsp, self.guest.sysenter_esp));
        writes.push((VmcsField::GuestSysenterEip, self.guest.sysenter_eip));
        writes.push((
            VmcsField::GuestActivityState,
            self.guest.activity_state as u64,
        ));
        writes.push((
            VmcsField::GuestInterruptibilityState,
            self.guest.interruptibility_state as u64,
        ));
        writes.push((
            VmcsField::GuestPendingDebugExceptions,
            self.guest.pending_debug_exceptions,
        ));
        writes.push((VmcsField::VmcsLinkPointer, self.guest.vmcs_link_pointer));
        writes
    }
}

// ============================================================================
// 64-Bit Intel VT-x Guest Micro-Program Layout (`POST /vm/vtx_probe`)
// ============================================================================

/// Size of the isolated guest RAM image used by `POST /vm/vtx_probe` (2 MiB).
pub const VTX_PROBE_RAM_BYTES: usize = PAGE_2M as usize;
/// Guest PML4 physical address inside probe RAM.
pub const VTX_PROBE_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT physical address inside probe RAM.
pub const VTX_PROBE_PDPT_GPA: u64 = 0x0000_2000;
/// Guest PD physical address inside probe RAM.
pub const VTX_PROBE_PD_GPA: u64 = 0x0000_3000;
/// Guest GDT physical address inside probe RAM.
pub const VTX_PROBE_GDT_GPA: u64 = 0x0000_4000;
/// Guest 64-bit TSS physical address inside probe RAM.
pub const VTX_PROBE_TSS_GPA: u64 = 0x0000_5000;
/// Entry point GPA for the 64-bit guest micro-program.
pub const VTX_PROBE_CODE_GPA: u64 = 0x0001_0000;
/// Initial stack top GPA for the 64-bit guest micro-program.
pub const VTX_PROBE_STACK_TOP_GPA: u64 = 0x0002_0000;
/// Expected COM1 I/O port used by the guest micro-program.
pub const VTX_PROBE_SERIAL_PORT: u16 = 0x03F8;
/// Expected `VMCALL` hypercall number (`rax`) emitted by the guest micro-program.
pub const VTX_PROBE_VMCALL_NR: u64 = 1;
/// Expected `VMCALL` result argument (`rdi`) emitted by the guest micro-program.
pub const VTX_PROBE_VMCALL_ARG: u64 = 42;
/// Expected ASCII output emitted by the guest micro-program to `VTX_PROBE_SERIAL_PORT`.
pub const VTX_PROBE_EXPECTED_IO: &str = "VTX_OK";

/// Verified 64-bit x86-64 guest micro-program executed under Intel VT-x + EPT:
/// - `xor eax, eax; cpuid`
/// - `mov dx, 0x03F8` + write `"VTX_OK"` via `out dx, al`
/// - `mov eax, 1; mov edi, 42; vmcall`
/// - `hlt; jmp short $-3`
pub const VTX_PROBE_GUEST_CODE: &[u8] = &[
    0x31, 0xC0, // xor eax, eax
    0x0F, 0xA2, // cpuid
    0x66, 0xBA, 0xF8, 0x03, // mov dx, 0x03F8
    0xB0, b'V', 0xEE, // mov al, 'V'; out dx, al
    0xB0, b'T', 0xEE, // mov al, 'T'; out dx, al
    0xB0, b'X', 0xEE, // mov al, 'X'; out dx, al
    0xB0, b'_', 0xEE, // mov al, '_'; out dx, al
    0xB0, b'O', 0xEE, // mov al, 'O'; out dx, al
    0xB0, b'K', 0xEE, // mov al, 'K'; out dx, al
    0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
    0xBF, 0x2A, 0x00, 0x00, 0x00, // mov edi, 42
    0x0F, 0x01, 0xC1, // vmcall
    0xF4, // hlt
    0xEB, 0xFD, // jmp short -3 (back to hlt)
];

/// Populates a 2 MiB guest RAM buffer with 4-level identity page tables (`0..2 MiB`),
/// 64-bit GDT + Busy TSS, and [`VTX_PROBE_GUEST_CODE`].
pub fn populate_vtx_probe_guest_ram(buf: &mut [u8]) -> Result<(), EptError> {
    if buf.len() < VTX_PROBE_RAM_BYTES {
        return Err(EptError::ZeroLength);
    }
    buf[..VTX_PROBE_RAM_BYTES].fill(0);

    let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
        let idx = off as usize;
        mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
    };

    // 4-level guest page tables identity-mapping [0, 2 MiB) via one 2 MiB leaf PDE.
    // Flags: Present (bit 0) | Writable (bit 1) = 0x3; 2 MiB leaf adds PS (bit 7) = 0x83.
    write_u64(buf, VTX_PROBE_PML4_GPA, VTX_PROBE_PDPT_GPA | 0x3);
    write_u64(buf, VTX_PROBE_PDPT_GPA, VTX_PROBE_PD_GPA | 0x3);
    write_u64(buf, VTX_PROBE_PD_GPA, 0x83);

    // 64-bit guest GDT: Null (0x00), Code64 (0x08), Data64 (0x10), 64-bit Busy TSS (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((VTX_PROBE_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40) // Present, DPL=0, 64-bit Busy TSS
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((VTX_PROBE_TSS_GPA >> 24) & 0xFF) << 56);
    let tss_high = VTX_PROBE_TSS_GPA >> 32;
    write_u64(buf, VTX_PROBE_GDT_GPA, 0);
    write_u64(buf, VTX_PROBE_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(buf, VTX_PROBE_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    write_u64(buf, VTX_PROBE_GDT_GPA + 24, tss_low);
    write_u64(buf, VTX_PROBE_GDT_GPA + 32, tss_high);

    // 64-bit guest TSS: set I/O map base offset at byte 102..104 to 0x68 (no bitmap).
    let tss_off = VTX_PROBE_TSS_GPA as usize;
    buf[tss_off + 102..tss_off + 104].copy_from_slice(&0x0068u16.to_le_bytes());

    // Copy verified 64-bit guest micro-program into code page.
    let code_off = VTX_PROBE_CODE_GPA as usize;
    buf[code_off..code_off + VTX_PROBE_GUEST_CODE.len()].copy_from_slice(VTX_PROBE_GUEST_CODE);
    Ok(())
}

/// Hardware virtualization backend selected for on-demand guest execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareVirtBackend {
    /// AMD-V Secure Virtual Machine + Nested Page Tables (`SVM` / `NPT`).
    AmdSvm,
    /// Intel Virtualization Technology + 4-level Extended Page Tables (`VT-x` / `EPT`).
    IntelVtxEpt,
    /// Neither hardware virtualization backend is available on the host CPU.
    None,
}

impl HardwareVirtBackend {
    /// Returns the wire/status identifier reported by `GET /vm/virt/status`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AmdSvm => "svm",
            Self::IntelVtxEpt => "vtx",
            Self::None => "none",
        }
    }
}

/// Selects the active hardware virtualization backend for on-demand guests.
///
/// Prefers AMD-V SVM when available, otherwise selects Intel VT-x/EPT on Intel Ventoy hosts,
/// and returns [`HardwareVirtBackend::None`] when neither is ready.
pub const fn select_ondemand_virt_backend(svm_ready: bool, vtx_ready: bool) -> HardwareVirtBackend {
    if svm_ready {
        HardwareVirtBackend::AmdSvm
    } else if vtx_ready {
        HardwareVirtBackend::IntelVtxEpt
    } else {
        HardwareVirtBackend::None
    }
}

/// Unmapped GPA accessed by [`populate_vtx_ept_fault_probe_ram`] to trigger a real hardware
/// Intel `VmxExitReason::EptViolation` outside the 2 MiB EPT-mapped guest RAM window.
pub const VTX_FAULT_PROBE_UNMAPPED_GPA: u64 = 0x0040_0000;
/// Serial prefix written to COM1 (`0x3F8`) immediately before the intentional EPT violation.
pub const VTX_FAULT_PROBE_EXPECTED_IO: &str = "FLT";

/// Minimal 64-bit guest micro-program that writes `"FLT"` to COM1 (`0x3F8`) and then writes to
/// unmapped GPA [`VTX_FAULT_PROBE_UNMAPPED_GPA`] (`0x0040_0000`) to trigger a real hardware
/// Intel EPT violation (`not_present=true`, `write=true`).
pub const VTX_EPT_FAULT_PROBE_CODE: &[u8] = &[
    0xBA, 0xF8, 0x03, 0x00, 0x00, // mov edx, 0x3f8
    0xB0, b'F', 0xEE, // mov al, 'F'; out dx, al
    0xB0, b'L', 0xEE, // mov al, 'L'; out dx, al
    0xB0, b'T', 0xEE, // mov al, 'T'; out dx, al
    0xB8, 0x00, 0x00, 0x40, 0x00, // mov eax, 0x0040_0000
    0xC7, 0x00, 0xEF, 0xBE, 0xAD, 0xDE, // mov dword ptr [rax], 0xdeadbeef
    0xF4, // hlt
    0xEB, 0xFD, // jmp short -3
];

/// Populates a 2 MiB guest RAM buffer with 4-level identity page tables covering `[0, 2 MiB)`
/// and `[4 MiB, 6 MiB)` plus [`VTX_EPT_FAULT_PROBE_CODE`].
///
/// Because the host's Intel EPT only maps `[0, 2 MiB)`, the guest's write to virtual address
/// `0x0040_0000` translates cleanly through guest paging to GPA `0x0040_0000` and triggers a
/// real hardware `VmxExitReason::EptViolation` inside Ring 0.
pub fn populate_vtx_ept_fault_probe_ram(buf: &mut [u8]) -> Result<(), EptError> {
    populate_vtx_probe_guest_ram(buf)?;
    // Identity-map [4 MiB, 6 MiB) in guest PD[2] so guest paging succeeds and hardware EPT traps.
    let pd2_off = (VTX_PROBE_PD_GPA + 16) as usize;
    let pd2_val = VTX_FAULT_PROBE_UNMAPPED_GPA | 0x83;
    buf[pd2_off..pd2_off + 8].copy_from_slice(&pd2_val.to_le_bytes());

    let code_off = VTX_PROBE_CODE_GPA as usize;
    let clear_len = VTX_PROBE_GUEST_CODE
        .len()
        .max(VTX_EPT_FAULT_PROBE_CODE.len());
    buf[code_off..code_off + clear_len].fill(0x90);
    buf[code_off..code_off + VTX_EPT_FAULT_PROBE_CODE.len()]
        .copy_from_slice(VTX_EPT_FAULT_PROBE_CODE);
    Ok(())
}

// ============================================================================
// EPT Accessed/Dirty Tracking, 2 MiB -> 4 KiB Split & Multi-vCPU VPID Allocator
// ============================================================================

/// Returns `true` when the EPT leaf Accessed flag (`bit 8`) is set.
pub const fn ept_entry_is_accessed(entry: u64) -> bool {
    (entry & EPT_ACCESSED_BIT) != 0
}

/// Returns `true` when the EPT leaf Dirty flag (`bit 9`) is set.
pub const fn ept_entry_is_dirty(entry: u64) -> bool {
    (entry & EPT_DIRTY_BIT) != 0
}

/// Returns `entry` with the EPT Dirty bit (`bit 9`) cleared.
pub const fn ept_entry_clear_dirty(entry: u64) -> u64 {
    entry & !EPT_DIRTY_BIT
}

/// Returns `entry` with both EPT Accessed (`bit 8`) and Dirty (`bit 9`) bits cleared.
pub const fn ept_entry_clear_ad(entry: u64) -> u64 {
    entry & !(EPT_ACCESSED_BIT | EPT_DIRTY_BIT)
}

/// Clears the EPT Write permission (`bit 1`) on a readable leaf for Copy-on-Write protection.
/// Returns `None` if `entry` is not present or lacks Read (`bit 0`).
pub const fn ept_entry_make_read_only(entry: u64) -> Option<u64> {
    if (entry & 1) == 0 {
        return None;
    }
    Some(entry & !(1u64 << 1))
}

/// Splits a validated 2 MiB Intel EPT leaf PDE into 512 equivalent 4 KiB PTEs, preserving
/// host physical addresses, permissions, memory type, ignore-PAT, and Accessed/Dirty bits.
pub fn split_ept_2m_leaf_into_4k(leaf_entry: u64) -> Result<[u64; 512], VtxSupportError> {
    if (leaf_entry & EPT_PRESENT_MASK) == 0 || (leaf_entry & EPT_PS_2M_BIT) == 0 {
        return Err(VtxSupportError::InvalidEptLeaf);
    }
    let reserved_low_pa = EPT_ADDR_MASK_4K ^ EPT_ADDR_MASK_2M;
    let reserved_high = !0x000F_FFFF_FFFF_FFFFu64;
    if (leaf_entry & (reserved_low_pa | reserved_high)) != 0 {
        return Err(VtxSupportError::InvalidEptLeaf);
    }
    let base_hpa = leaf_entry & EPT_ADDR_MASK_2M;
    let attrs = leaf_entry & EPT_LEAF_ATTR_MASK;
    let mut entries = [0u64; 512];
    let mut i = 0usize;
    while i < 512 {
        let hpa = base_hpa + (i as u64) * PAGE_4K;
        entries[i] = (hpa & EPT_ADDR_MASK_4K) | attrs;
        i += 1;
    }
    Ok(entries)
}

/// Aggregated EPT Accessed/Dirty harvest report across one guest address space.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EptDirtySummary {
    pub dirty_4k_gpas: Vec<u64>,
    pub dirty_2m_gpas: Vec<u64>,
    pub accessed_4k_count: usize,
    pub accessed_2m_count: usize,
}

impl EptDirtySummary {
    /// Total dirty guest memory in bytes (`4 KiB` + `2 MiB` leaves).
    pub fn dirty_bytes(&self) -> u64 {
        (self.dirty_4k_gpas.len() as u64) * PAGE_4K + (self.dirty_2m_gpas.len() as u64) * PAGE_2M
    }

    /// Total number of dirty leaf entries harvested.
    pub fn total_dirty_pages(&self) -> usize {
        self.dirty_4k_gpas.len() + self.dirty_2m_gpas.len()
    }

    /// Returns `true` when zero dirty leaves were observed.
    pub fn is_empty(&self) -> bool {
        self.dirty_4k_gpas.is_empty() && self.dirty_2m_gpas.is_empty()
    }
}

/// Deterministic non-zero 16-bit `VPID` allocator (`1..=max_vpid`, up to `65535`).
///
/// Guarantees `VPID = 0` (reserved for VMX root operation) is never issued, never hands out
/// an active `VPID` twice, advances round-robin to minimize TLB tag churn, and requires
/// explicit release after `INVVPID` invalidation.
#[derive(Clone, Debug)]
pub struct VpidAllocator {
    max_vpid: u16,
    next_cursor: u16,
    active_count: usize,
    in_use: Vec<u64>,
}

impl Default for VpidAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl VpidAllocator {
    /// Creates an allocator managing the full architectural non-zero range `1..=65535`.
    pub fn new() -> Self {
        Self::with_max_vpid(u16::MAX)
    }

    /// Creates an allocator managing non-zero VPIDs in `1..=max_vpid`.
    pub fn with_max_vpid(max_vpid: u16) -> Self {
        let slots = (max_vpid as usize) + 1;
        let words = slots.div_ceil(64);
        Self {
            max_vpid,
            next_cursor: 1,
            active_count: 0,
            in_use: alloc::vec![0u64; words],
        }
    }

    /// Maximum number of concurrently active VPIDs (`max_vpid as usize`).
    pub fn capacity(&self) -> usize {
        self.max_vpid as usize
    }

    /// Number of currently allocated VPIDs.
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Returns `true` when `vpid` is currently allocated.
    pub fn is_allocated(&self, vpid: u16) -> bool {
        if vpid == 0 || vpid > self.max_vpid {
            return false;
        }
        let idx = vpid as usize;
        (self.in_use[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Allocates the next unused non-zero `VPID`, failing closed on exhaustion.
    pub fn allocate(&mut self) -> Result<u16, VtxSupportError> {
        if self.max_vpid == 0 || self.active_count >= self.max_vpid as usize {
            return Err(VtxSupportError::VpidExhausted);
        }
        let max = self.max_vpid as usize;
        let start = (self.next_cursor as usize).clamp(1, max);
        for offset in 0..max {
            let candidate = ((start - 1 + offset) % max) + 1;
            let word = &mut self.in_use[candidate >> 6];
            let bit = 1u64 << (candidate & 63);
            if (*word & bit) == 0 {
                *word |= bit;
                self.active_count += 1;
                self.next_cursor = ((candidate % max) + 1) as u16;
                return Ok(candidate as u16);
            }
        }
        Err(VtxSupportError::VpidExhausted)
    }

    /// Releases `vpid` back to the pool **after** the caller has executed `INVVPID`.
    /// Returns `false` if `vpid` was `0`, out of range, or not currently allocated.
    pub fn release_after_invvpid(&mut self, vpid: u16) -> bool {
        if vpid == 0 || vpid > self.max_vpid {
            return false;
        }
        let idx = vpid as usize;
        let word = &mut self.in_use[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) == 0 {
            return false;
        }
        *word &= !bit;
        self.active_count -= 1;
        true
    }
}

// ============================================================================
// 64-Bit Linux `bzImage` Direct-Boot Planner (`POST /vm/vtx_boot_linux`)
// ============================================================================

/// Minimum guest RAM required for Intel VT-x Linux direct boot (64 MiB).
pub const VTX_LINUX_MIN_RAM_BYTES: usize = 64 * 1024 * 1024;
/// Maximum low-RAM identity ceiling for Intel VT-x Linux direct boot (2 GiB).
pub const VTX_LINUX_MAX_RAM_BYTES: usize = 2048 * 1024 * 1024;
/// Guest PML4 physical address for Linux direct boot.
pub const VTX_LINUX_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT physical address for Linux direct boot.
pub const VTX_LINUX_PDPT_GPA: u64 = 0x0000_2000;
/// Base physical address of 4 contiguous guest PD pages covering `[0, 4 GiB)`.
pub const VTX_LINUX_PD_BASE_GPA: u64 = 0x0000_3000;
/// Guest GDT physical address for Linux direct boot.
pub const VTX_LINUX_GDT_GPA: u64 = 0x0000_8000;
/// Guest 64-bit Busy TSS physical address for Linux direct boot.
pub const VTX_LINUX_TSS_GPA: u64 = 0x0000_9000;
/// Linux `boot_params` zero-page GPA.
pub const VTX_LINUX_BOOT_PARAMS_GPA: u64 = 0x0001_0000;
/// Linux kernel command-line buffer GPA (`1024` bytes including NUL).
pub const VTX_LINUX_CMDLINE_GPA: u64 = 0x0002_0000;
/// Maximum command-line length excluding trailing NUL terminator.
pub const VTX_LINUX_MAX_CMDLINE_BYTES: usize = 1023;
/// Initial 64-bit stack top GPA for Linux `startup_64`.
pub const VTX_LINUX_STACK_TOP_GPA: u64 = 0x0009_0000;
/// Protected-mode `bzImage` payload load GPA (`16 MiB`).
pub const VTX_LINUX_KERNEL_LOAD_GPA: u64 = 0x0100_0000;
/// Linux x86-64 `startup_64` entry GPA (`kernel_load_gpa + 0x200`).
pub const VTX_LINUX_ENTRY_GPA: u64 = VTX_LINUX_KERNEL_LOAD_GPA + 0x200;

/// Errors returned while validating or populating a [`VtxLinuxBootPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxLinuxBootError {
    InvalidBzImageHeader,
    TruncatedBzImagePayload,
    RamTooSmall,
    RamMisaligned,
    RamTooLarge,
    CommandLineTooLong,
    KernelExceedsRam,
    InitrdOverlapsKernel,
    BufferTooSmall,
}

/// One Linux x86 E820 memory map entry (`struct boot_e820_entry`, 20 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxE820Entry {
    pub addr: u64,
    pub size: u64,
    pub kind: u32,
}

/// Validated non-overlapping guest memory layout for direct 64-bit Linux `bzImage` boot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLinuxBootPlan {
    pub ram_bytes: usize,
    pub setup_sects: usize,
    pub boot_protocol: u16,
    pub hdr_copy_end: usize,
    pub payload_offset: usize,
    pub payload_len: usize,
    pub pml4_gpa: u64,
    pub pdpt_gpa: u64,
    pub pd_base_gpa: u64,
    pub gdt_gpa: u64,
    pub tss_gpa: u64,
    pub boot_params_gpa: u64,
    pub cmdline_gpa: u64,
    pub initial_rsp: u64,
    pub kernel_load_gpa: u64,
    pub entry_gpa: u64,
    pub initrd_gpa: Option<u64>,
    pub initrd_len: usize,
    pub e820: [VtxE820Entry; 3],
}

impl VtxLinuxBootPlan {
    /// Parses a Linux x86 `bzImage` header and computes a non-overlapping guest memory plan.
    pub fn plan(
        bzimage: &[u8],
        initrd_len: usize,
        cmdline: &str,
        ram_bytes: usize,
    ) -> Result<Self, VtxLinuxBootError> {
        if ram_bytes < VTX_LINUX_MIN_RAM_BYTES {
            return Err(VtxLinuxBootError::RamTooSmall);
        }
        if ram_bytes > VTX_LINUX_MAX_RAM_BYTES {
            return Err(VtxLinuxBootError::RamTooLarge);
        }
        if !(ram_bytes as u64).is_multiple_of(PAGE_2M) {
            return Err(VtxLinuxBootError::RamMisaligned);
        }
        if cmdline.len() > VTX_LINUX_MAX_CMDLINE_BYTES {
            return Err(VtxLinuxBootError::CommandLineTooLong);
        }
        if bzimage.len() < 0x1000 || &bzimage[0x202..0x206] != b"HdrS" {
            return Err(VtxLinuxBootError::InvalidBzImageHeader);
        }
        let setup_sects = if bzimage[0x1F1] == 0 {
            4
        } else {
            bzimage[0x1F1] as usize
        };
        let boot_protocol = u16::from_le_bytes([bzimage[0x206], bzimage[0x207]]);
        let initrd_addr_max = u32::from_le_bytes([
            bzimage[0x22C],
            bzimage[0x22D],
            bzimage[0x22E],
            bzimage[0x22F],
        ]) as u64;
        let payload_offset = (setup_sects + 1) * 512;
        if payload_offset + 0x200 >= bzimage.len() {
            return Err(VtxLinuxBootError::TruncatedBzImagePayload);
        }
        let payload_len = bzimage.len() - payload_offset;
        let hdr_copy_end = (0x202usize + bzimage[0x201] as usize)
            .clamp(0x268, 0x290)
            .min(bzimage.len());

        let ram_u64 = ram_bytes as u64;
        let kernel_end = VTX_LINUX_KERNEL_LOAD_GPA
            .checked_add(payload_len as u64)
            .ok_or(VtxLinuxBootError::KernelExceedsRam)?;
        if kernel_end > ram_u64 {
            return Err(VtxLinuxBootError::KernelExceedsRam);
        }
        // Page-align kernel end upwards so initrd never shares a 4 KiB page with kernel payload.
        let kernel_end_aligned = (kernel_end + (PAGE_4K - 1)) & !(PAGE_4K - 1);

        let initrd_gpa = if initrd_len == 0 {
            None
        } else {
            let cap_limit = if initrd_addr_max != 0 {
                initrd_addr_max.saturating_add(1)
            } else {
                0x3800_0000
            };
            let cap = ram_u64.min(cap_limit);
            let placed = cap
                .checked_sub(initrd_len as u64)
                .ok_or(VtxLinuxBootError::InitrdOverlapsKernel)?
                & !(PAGE_4K - 1);
            let initrd_end = placed
                .checked_add(initrd_len as u64)
                .ok_or(VtxLinuxBootError::InitrdOverlapsKernel)?;
            if placed < kernel_end_aligned || initrd_end > ram_u64 {
                return Err(VtxLinuxBootError::InitrdOverlapsKernel);
            }
            Some(placed)
        };

        let e820 = [
            VtxE820Entry {
                addr: 0,
                size: 0x0009_F000,
                kind: 1, // E820_RAM
            },
            VtxE820Entry {
                addr: 0x0009_F000,
                size: 0x0006_1000,
                kind: 2, // E820_RESERVED (EBDA + BIOS)
            },
            VtxE820Entry {
                addr: 0x0010_0000,
                size: ram_u64 - 0x0010_0000,
                kind: 1, // E820_RAM
            },
        ];

        Ok(Self {
            ram_bytes,
            setup_sects,
            boot_protocol,
            hdr_copy_end,
            payload_offset,
            payload_len,
            pml4_gpa: VTX_LINUX_PML4_GPA,
            pdpt_gpa: VTX_LINUX_PDPT_GPA,
            pd_base_gpa: VTX_LINUX_PD_BASE_GPA,
            gdt_gpa: VTX_LINUX_GDT_GPA,
            tss_gpa: VTX_LINUX_TSS_GPA,
            boot_params_gpa: VTX_LINUX_BOOT_PARAMS_GPA,
            cmdline_gpa: VTX_LINUX_CMDLINE_GPA,
            initial_rsp: VTX_LINUX_STACK_TOP_GPA,
            kernel_load_gpa: VTX_LINUX_KERNEL_LOAD_GPA,
            entry_gpa: VTX_LINUX_ENTRY_GPA,
            initrd_gpa,
            initrd_len,
            e820,
        })
    }

    /// Writes 4-level guest identity page tables (`0..4 GiB`), 64-bit GDT + Busy TSS,
    /// Linux `boot_params` zero-page + E820 table, command line, kernel payload, and optional
    /// initrd into `ram` with full bounds checking and zero `unsafe`.
    pub fn write_into_guest_ram(
        &self,
        ram: &mut [u8],
        bzimage: &[u8],
        initrd: &[u8],
        cmdline: &str,
    ) -> Result<(), VtxLinuxBootError> {
        if ram.len() < self.ram_bytes {
            return Err(VtxLinuxBootError::BufferTooSmall);
        }
        if bzimage.len() < self.payload_offset + self.payload_len
            || bzimage.len() < self.hdr_copy_end
        {
            return Err(VtxLinuxBootError::TruncatedBzImagePayload);
        }
        if initrd.len() != self.initrd_len {
            return Err(VtxLinuxBootError::BufferTooSmall);
        }
        if cmdline.len() > VTX_LINUX_MAX_CMDLINE_BYTES {
            return Err(VtxLinuxBootError::CommandLineTooLong);
        }

        // Zero low boot metadata area [0, 0x30000) before populating page tables & boot_params.
        ram[..0x0003_0000].fill(0);

        let write_u64 = |mem: &mut [u8], off: u64, val: u64| {
            let idx = off as usize;
            mem[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
        };
        let write_u32 = |mem: &mut [u8], off: u64, val: u32| {
            let idx = off as usize;
            mem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        };
        let write_u16 = |mem: &mut [u8], off: u64, val: u16| {
            let idx = off as usize;
            mem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
        };

        // 4-level guest identity page tables mapping [0, 4 GiB) via 2 MiB leaf PDEs.
        write_u64(ram, self.pml4_gpa, self.pdpt_gpa | 0x3);
        for gib in 0u64..4 {
            let pd_gpa = self.pd_base_gpa + gib * PAGE_4K;
            write_u64(ram, self.pdpt_gpa + gib * 8, pd_gpa | 0x3);
            for pde_idx in 0u64..512 {
                let phys = (gib << 30) | (pde_idx << 21);
                write_u64(ram, pd_gpa + pde_idx * 8, phys | 0x83);
            }
        }

        // 64-bit guest GDT: Null, Code64 (0x08), Data64 (0x10), 64-bit Busy TSS (0x18..0x20).
        let tss_limit = 0x67u64;
        let tss_low = (tss_limit & 0xFFFF)
            | ((self.tss_gpa & 0x00FF_FFFF) << 16)
            | (0x8Bu64 << 40)
            | (((tss_limit >> 16) & 0xF) << 48)
            | (((self.tss_gpa >> 24) & 0xFF) << 56);
        let tss_high = self.tss_gpa >> 32;
        write_u64(ram, self.gdt_gpa, 0);
        write_u64(ram, self.gdt_gpa + 8, 0x00AF_9B00_0000_FFFF);
        write_u64(ram, self.gdt_gpa + 16, 0x00CF_9300_0000_FFFF);
        write_u64(ram, self.gdt_gpa + 24, tss_low);
        write_u64(ram, self.gdt_gpa + 32, tss_high);
        write_u16(ram, self.tss_gpa + 102, 0x0068);

        // Linux `boot_params` zero-page.
        let bp = self.boot_params_gpa;
        let hdr_len = self.hdr_copy_end - 0x1F1;
        let bp_hdr_off = (bp as usize) + 0x1F1;
        ram[bp_hdr_off..bp_hdr_off + hdr_len].copy_from_slice(&bzimage[0x1F1..self.hdr_copy_end]);
        ram[(bp as usize) + 0x210] = 0xFF; // type_of_loader = undefined
        ram[(bp as usize) + 0x211] |= 0x80; // CAN_USE_HEAP
        write_u16(ram, bp + 0x224, 0xFE00); // heap_end_ptr
        write_u32(ram, bp + 0x228, self.cmdline_gpa as u32);
        ram[(bp as usize) + 0x1E8] = self.e820.len() as u8; // e820_entries
        for (i, entry) in self.e820.iter().enumerate() {
            let off = bp + 0x2D0 + (i as u64) * 20;
            write_u64(ram, off, entry.addr);
            write_u64(ram, off + 8, entry.size);
            write_u32(ram, off + 16, entry.kind);
        }

        // Command line (NUL-terminated).
        let cmd_off = self.cmdline_gpa as usize;
        ram[cmd_off..cmd_off + cmdline.len()].copy_from_slice(cmdline.as_bytes());
        ram[cmd_off + cmdline.len()] = 0;

        // Protected-mode kernel payload at `kernel_load_gpa`.
        let k_off = self.kernel_load_gpa as usize;
        ram[k_off..k_off + self.payload_len]
            .copy_from_slice(&bzimage[self.payload_offset..self.payload_offset + self.payload_len]);

        // Optional initrd.
        if let Some(initrd_gpa) = self.initrd_gpa {
            let i_off = initrd_gpa as usize;
            ram[i_off..i_off + initrd.len()].copy_from_slice(initrd);
            write_u32(ram, bp + 0x218, initrd_gpa as u32);
            write_u32(ram, bp + 0x21C, initrd.len() as u32);
            write_u32(ram, bp + 0x0C0, (initrd_gpa >> 32) as u32);
            write_u32(ram, bp + 0x0C4, (initrd.len() as u64 >> 32) as u32);
        }

        Ok(())
    }
}
