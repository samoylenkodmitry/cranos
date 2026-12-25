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

// `CR0` / `CR4` architectural bits relevant to VMX fixed-bit enforcement.
pub const CR0_PE: u64 = 1 << 0;
pub const CR0_NE: u64 = 1 << 5;
pub const CR0_PG: u64 = 1 << 31;
pub const CR4_VMXE: u64 = 1 << 13;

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
}

impl VtxSupportError {
    /// Human-readable static diagnostic label for `/vm/virt/status` and kernel logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotSupported => "Intel VMX not advertised by CPUID",
            Self::DisabledByFirmware => "Intel VMX locked disabled by firmware (IA32_FEATURE_CONTROL)",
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
            Self::ControlConstraintViolation { .. } => "VMX control MSR rejected mandatory control bits",
            Self::InvalidControlRegister => "CR0/CR4 violates VMX fixed-bit constraints",
            Self::InvalidEptPointer => "EPTP value is misaligned or has invalid walk/memory-type bits",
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
            VmxControlMask { allowed_0: 0, allowed_1: 0 }
        };
        let exit = VmxControlMask::from_msr(msrs.exit_ctls);
        let entry = VmxControlMask::from_msr(msrs.entry_ctls);

        let ept_supported = has_secondary && procbased2.allows_one(PROC2_ENABLE_EPT);
        let unrestricted_guest =
            ept_supported && procbased2.allows_one(PROC2_UNRESTRICTED_GUEST);
        let vpid_supported = has_secondary && procbased2.allows_one(PROC2_ENABLE_VPID);
        let cap = if ept_supported || vpid_supported {
            msrs.ept_vpid_cap
        } else {
            0
        };

        Self {
            feature_control_locked: (msrs.feature_control & FEATURE_CONTROL_LOCK) != 0,
            vmx_enabled_outside_smx: (msrs.feature_control & FEATURE_CONTROL_VMXON_OUTSIDE_SMX) != 0,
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
            raw_procbased2: if has_secondary { msrs.procbased_ctls2 } else { 0 },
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
            return Err(VtxSupportError::UnsupportedVmcsMemoryType(self.vmcs_memory_type));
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
    pub const RWX: Self = Self { read: true, write: true, execute: true };
    pub const RW: Self = Self { read: true, write: true, execute: false };
    pub const RX: Self = Self { read: true, write: false, execute: true };
    pub const RO: Self = Self { read: true, write: false, execute: false };
    pub const XO: Self = Self { read: false, write: false, execute: true };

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
        let mut entry = (hpa & addr_mask)
            | self.permissions.bits()
            | ((self.memory_type as u64) << 3);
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
                if !span.guest_gpa.is_multiple_of(PAGE_2M)
                    || !span.host_hpa.is_multiple_of(PAGE_2M)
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
            let entry = span
                .leaf_entry(idx)
                .ok_or(EptError::MisalignedAddress)?;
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
    VmExitControls = 0x400C,
    VmEntryControls = 0x4012,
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
        let eptp = params.ept_pointer;
        let eptp_mt = eptp & 0x7;
        let eptp_walk = (eptp >> 3) & 0x7;
        let eptp_reserved = eptp & (0xF80 | !0x000F_FFFF_FFFF_FFFF);
        if (eptp & EPT_ADDR_MASK_4K) == 0
            || eptp_walk != 3
            || (eptp_mt != 0 && eptp_mt != 6)
            || eptp_reserved != 0
        {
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

        let exit_desired = EXIT_HOST_ADDRESS_SPACE_SIZE
            | EXIT_ACK_INTERRUPT_ON_EXIT
            | EXIT_SAVE_IA32_PAT
            | EXIT_LOAD_IA32_PAT
            | EXIT_SAVE_IA32_EFER
            | EXIT_LOAD_IA32_EFER;
        let vm_exit = match adjust_vmx_controls(
            VmxControlKind::VmExit,
            caps.raw_exit,
            exit_desired,
            EXIT_HOST_ADDRESS_SPACE_SIZE,
            0,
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
        let guest_cr4 =
            adjust_vmx_fixed_cr(params.guest_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);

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
