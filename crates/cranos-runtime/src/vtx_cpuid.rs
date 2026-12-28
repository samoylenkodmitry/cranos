//! Pure `#![no_std]` Intel VT-x (`VMX`) Linux-guest `CPUID` leaf filter.
//!
//! Strips host CPU features that either raise `#UD` inside VMX non-root mode without
//! corresponding secondary execution controls / virtualized MSRs (notably `RDTSCP`,
//! `RDPID`, `WAITPKG`, `KL`, `ENQCMD`, `UINTR`, `PCONFIG`, `PKS`, `PKU`, `CET_*`,
//! `MOVDIRI`, `MOVDIR64B`, `ARCH_LBR`, `INTEL_PT`, `HLE`/`RTM`/`TSXLDTRK`, `AMX_*`,
//! `AVX10`, and `APX`), exceed the fixed 832-byte `x87 | SSE | AVX` `XSAVE` budget (all
//! `AVX-512` / `GFNI` / `VAES` / `VPCLMULQDQ` / `XSAVES` / `XFD` extensions), or break
//! the 4-level guest GVA-to-GPA MMIO walker (`LA57` and `> 48`-bit linear address widths).
//!
//! When the host supports and virtualizes 832-byte `XSAVE` (`XCR0 = x87 | SSE | AVX` = `0x7`),
//! [`filter_vtx_linux_cpuid_xstate`] exposes full `x86-64-v3` (`XSAVE`, live `OSXSAVE` from
//! `GuestCr4[18]`, `AVX`, `AVX2`, `FMA`, `F16C`, `BMI1`, `BMI2`, `MOVBE`, `LZCNT`, and
//! `CPUID(0xD, 0..=2)`) while zeroing unvirtualized PMU (`0xA`), x2APIC topology (`0xB`),
//! higher standard leaves (`0xE..0x4000_0000`, including Granite Rapids `0x1D`/`0x1E` AMX
//! and `0x24` AVX10), and extended leaves above `0x8000_0008`.

#![forbid(unsafe_code)]

use crate::svm_xstate::{
    cpuid_xsave_leaf, filter_cpuid_ext8_ebx, filter_cpuid_leaf1_ecx, filter_cpuid_leaf7_ebx,
    filter_cpuid_leaf7_edx,
};

/// CranOS hypervisor `CPUID(0x4000_0000)` signature (`"CranOSMiCroV"`).
pub const VTX_HYPERVISOR_LEAF: (u32, u32, u32, u32) =
    (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263);

/// Maximum standard `CPUID` leaf exposed when `XSAVE` virtualization is disabled (`leaf 0x0.EAX`).
pub const VTX_MAX_STD_LEAF: u32 = 0x9;

/// Maximum standard `CPUID` leaf exposed when 832-byte `XSAVE` (`x87 | SSE | AVX`) is enabled.
pub const VTX_MAX_STD_LEAF_XSAVE: u32 = 0xD;

/// Maximum extended `CPUID` leaf exposed to VT-x Linux guests (`leaf 0x8000_0000.EAX`).
pub const VTX_MAX_EXT_LEAF: u32 = 0x8000_0008;

/// Maximum guest linear address width advertised in `CPUID(0x8000_0008).EAX[15:8]`
/// (matches `LA57 = 0` and the 4-level guest page-table walker).
pub const VTX_MAX_LINEAR_BITS: u32 = 48;

/// `CPUID(1).ECX` bits hidden for VT-x Linux guests in addition to [`filter_cpuid_leaf1_ecx`]:
/// `DTES64` (2), `DS_CPL` (4), `VMX` (5), `SMX` (6), `EIST` (7), `TM2` (8), `CNXT_ID` (10),
/// `SDBG` (11), `xTPR` (14), `PDCM` (15), `PCID` (17), `DCA` (18).
pub const VTX_LEAF1_ECX_HIDE: u32 = (1 << 2)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 8)
    | (1 << 10)
    | (1 << 11)
    | (1 << 14)
    | (1 << 15)
    | (1 << 17)
    | (1 << 18);

/// `CPUID(1).EDX` bare-metal debug/thermal bits hidden for VT-x Linux guests:
/// `DS` (21), `ACPI` (22), `TM` (29), `PBE` (31).
pub const VTX_LEAF1_EDX_HIDE: u32 = (1 << 21) | (1 << 22) | (1 << 29) | (1 << 31);

/// Additional `CPUID(7, 0).EBX` bits hidden for VT-x Linux guests:
/// `SGX` (2), `HLE` (4), `INVPCID` (10), `RTM` (11), `MPX` (14), `INTEL_PT` (25).
pub const VTX_LEAF7_EBX_HIDE: u32 =
    (1 << 2) | (1 << 4) | (1 << 10) | (1 << 11) | (1 << 14) | (1 << 25);

/// `CPUID(7, 0).ECX` bits hidden for VT-x Linux guests:
/// - AVX-512 ECX extensions (`VBMI`, `VBMI2`, `VNNI`, `BITALG`, `VPOPCNTDQ`)
/// - Non-v3 vector/crypto (`GFNI`, `VAES`, `VPCLMULQDQ`)
/// - 5-level paging (`LA57`, incompatible with 4-level GVA walker) and MPX `MAWAU` (`17..=21`)
/// - `RDPID` (bit 22 — `#UD` without virtualized `IA32_TSC_AUX`)
/// - Unvirtualized VMX/MSR/accelerator extensions (`PKU`, `OSPKE`, `WAITPKG`, `CET_SS`,
///   `TME_EN`, `KL`, `BUS_LOCK_DETECT`, `MOVDIRI`, `MOVDIR64B`, `ENQCMD`, `SGX_LC`, `PKS`).
pub const VTX_LEAF7_ECX_HIDE: u32 = (1 << 1)
    | (1 << 3)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 8)
    | (1 << 9)
    | (1 << 10)
    | (1 << 11)
    | (1 << 12)
    | (1 << 13)
    | (1 << 14)
    | (1 << 16)
    | (0x1F << 17)
    | (1 << 22)
    | (1 << 23)
    | (1 << 24)
    | (1 << 27)
    | (1 << 28)
    | (1 << 29)
    | (1 << 30)
    | (1 << 31);

/// Additional `CPUID(7, 0).EDX` bits hidden for VT-x Linux guests on top of
/// [`filter_cpuid_leaf7_edx`]:
/// - AVX-512 EDX extensions (`AVX512_4VNNIW`, `AVX512_4FMAPS`, `AVX512_VP2INTERSECT`,
///   `AVX512_FP16`)
/// - AMX matrix extensions (`AMX_BF16`, `AMX_TILE`, `AMX_INT8`)
/// - Unvirtualized platform/VMX/MSR features (`UINTR`, `HYBRID`, `TSXLDTRK`, `PCONFIG`,
///   `ARCH_LBR`, `CET_IBT`).
pub const VTX_LEAF7_EDX_HIDE: u32 = (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 15)
    | (1 << 16)
    | (1 << 18)
    | (1 << 19)
    | (1 << 20)
    | (1 << 22)
    | (1 << 23)
    | (1 << 24)
    | (1 << 25);

/// `CPUID(0x8000_0001).ECX` bits hidden for VT-x Linux guests (`SVM`, `MWAITX`).
pub const VTX_EXT1_ECX_HIDE: u32 = (1 << 2) | (1 << 29);

/// `CPUID(0x8000_0001).EDX` bits hidden for VT-x Linux guests:
/// - `RDTSCP` (bit 27 — `#UD` when `PROC2_ENABLE_RDTSCP == 0` / unvirtualized `IA32_TSC_AUX`).
pub const VTX_EXT1_EDX_HIDE: u32 = 1 << 27;

/// Guest `XSAVE` / `XCR0` virtualization state passed to [`filter_vtx_linux_cpuid_xstate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxGuestXstate {
    /// Enables `x87 | SSE | AVX` (`0x7`) `XSAVE` virtualization and `x86-64-v3` features.
    pub xsave_enabled: bool,
    /// Live `VMCS[GuestCr4]` value (bit 18 `OSXSAVE` mirrors into `CPUID(1).ECX[27]`).
    pub guest_cr4: u64,
    /// Current virtualized guest `XCR0` (`0x1`, `0x3`, or `0x7`).
    pub guest_xcr0: u64,
    /// Host `CPUID(0xD, 1).EAX` so `XSAVEOPT` (bit 0) is advertised only when present.
    pub host_sub1_eax: u32,
}

impl VtxGuestXstate {
    /// Disabled `XSAVE`/`AVX` policy (`max_std_leaf = 0x9`, `CPUID(0xD)` zeroed).
    pub const fn disabled() -> Self {
        Self {
            xsave_enabled: false,
            guest_cr4: 0,
            guest_xcr0: 1,
            host_sub1_eax: 0,
        }
    }

    /// Enabled 832-byte `XSAVE` (`x87 | SSE | AVX`) policy (`max_std_leaf = 0xD`).
    pub const fn enabled(guest_cr4: u64, guest_xcr0: u64, host_sub1_eax: u32) -> Self {
        Self {
            xsave_enabled: true,
            guest_cr4,
            guest_xcr0,
            host_sub1_eax,
        }
    }
}

/// Filters a host `CPUID(leaf, subleaf)` result (`raw = (eax, ebx, ecx, edx)`) for a
/// Ring-0 Intel VT-x Linux guest using explicit `XSAVE`/`XCR0` virtualization state.
pub const fn filter_vtx_linux_cpuid_xstate(
    leaf: u32,
    subleaf: u32,
    raw: (u32, u32, u32, u32),
    xstate: VtxGuestXstate,
) -> (u32, u32, u32, u32) {
    match leaf {
        0x4000_0000 => VTX_HYPERVISOR_LEAF,
        0xD => cpuid_xsave_leaf(
            subleaf,
            xstate.guest_xcr0,
            xstate.host_sub1_eax,
            xstate.xsave_enabled,
        ),
        // Hide MONITOR/MWAIT leaf (5), Intel Arch PMU (0xA), x2APIC topology (0xB),
        // reserved (0xC), and all higher standard leaves (0xE..0x4000_0000: Intel PT,
        // Key Locker, Hybrid, AMX 0x1D/0x1E, PerfMon Ext 0x23, Granite Rapids AVX10 0x24).
        0x5 | 0xA..=0xC | 0xE..=0x3FFF_FFFF => (0, 0, 0, 0),
        // Thermal/power leaf: keep only ARAT (EAX[2], Always Running APIC Timer) and strip
        // bare-metal thermal/HWP/EPP/HFI/Thread-Director bits.
        0x6 => (raw.0 & (1 << 2), 0, 0, 0),
        0 => {
            let max_std = if xstate.xsave_enabled {
                VTX_MAX_STD_LEAF_XSAVE
            } else {
                VTX_MAX_STD_LEAF
            };
            let eax = if raw.0 > max_std { max_std } else { raw.0 };
            (eax, raw.1, raw.2, raw.3)
        }
        1 => {
            let ecx = filter_cpuid_leaf1_ecx(raw.2, xstate.guest_cr4, xstate.xsave_enabled, false)
                & !VTX_LEAF1_ECX_HIDE;
            let edx = raw.3 & !VTX_LEAF1_EDX_HIDE;
            (raw.0, raw.1, ecx, edx)
        }
        7 if subleaf == 0 => {
            let ebx =
                filter_cpuid_leaf7_ebx(raw.1, xstate.xsave_enabled, true) & !VTX_LEAF7_EBX_HIDE;
            let ecx = raw.2 & !VTX_LEAF7_ECX_HIDE;
            let edx = filter_cpuid_leaf7_edx(raw.3) & !VTX_LEAF7_EDX_HIDE;
            (0, ebx, ecx, edx)
        }
        7 => (0, 0, 0, 0),
        0x8000_0000 => {
            let eax = if raw.0 > VTX_MAX_EXT_LEAF {
                VTX_MAX_EXT_LEAF
            } else {
                raw.0
            };
            (eax, raw.1, raw.2, raw.3)
        }
        0x8000_0001 => (
            raw.0,
            raw.1,
            raw.2 & !VTX_EXT1_ECX_HIDE,
            raw.3 & !VTX_EXT1_EDX_HIDE,
        ),
        0x8000_0008 => {
            let phys_bits = raw.0 & 0xFF;
            let lin_bits = (raw.0 >> 8) & 0xFF;
            let clamped_lin = if lin_bits > VTX_MAX_LINEAR_BITS {
                VTX_MAX_LINEAR_BITS
            } else {
                lin_bits
            };
            let eax = (raw.0 & !0xFFFF) | phys_bits | (clamped_lin << 8);
            (eax, filter_cpuid_ext8_ebx(raw.1), raw.2, raw.3)
        }
        0x8000_0009..=0x8000_FFFF => (0, 0, 0, 0),
        _ => raw,
    }
}

/// Filters a host `CPUID(leaf, subleaf)` result (`raw = (eax, ebx, ecx, edx)`) for a
/// Ring-0 Intel VT-x Linux guest with `XSAVE`/`AVX` disabled (`max_std_leaf = 0x9`).
pub const fn filter_vtx_linux_cpuid(
    leaf: u32,
    subleaf: u32,
    raw: (u32, u32, u32, u32),
) -> (u32, u32, u32, u32) {
    filter_vtx_linux_cpuid_xstate(leaf, subleaf, raw, VtxGuestXstate::disabled())
}
