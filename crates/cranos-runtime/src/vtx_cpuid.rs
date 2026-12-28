//! Pure `#![no_std]` Intel VT-x (`VMX`) Linux-guest `CPUID` leaf filter.
//!
//! Strips host CPU features that either raise `#UD` inside VMX non-root mode without
//! corresponding secondary execution controls / virtualized MSRs (notably `RDTSCP`,
//! `RDPID`, `WAITPKG`, `KL`, `ENQCMD`, `UINTR`, `PCONFIG`, `PKS`, and `AMX_*`), depend on
//! disabled `XSAVE`/AVX state (`AVX`, `AVX2`, `FMA`, `F16C`, `VAES`, `VPCLMULQDQ`, all
//! `AVX-512` extensions), or break the 4-level guest GVA-to-GPA MMIO walker (`LA57`).

#![forbid(unsafe_code)]

use crate::svm_xstate::{
    filter_cpuid_ext8_ebx, filter_cpuid_leaf1_ecx, filter_cpuid_leaf7_ebx, filter_cpuid_leaf7_edx,
};

/// CranOS hypervisor `CPUID(0x4000_0000)` signature (`"CranOSMiCroV"`).
pub const VTX_HYPERVISOR_LEAF: (u32, u32, u32, u32) =
    (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263);

/// Maximum standard `CPUID` leaf exposed to VT-x Linux guests (`leaf 0x0.EAX`).
pub const VTX_MAX_STD_LEAF: u32 = 0x9;

/// Additional `CPUID(1).ECX` bits hidden for VT-x Linux guests (`VMX`, `PCID`).
pub const VTX_LEAF1_ECX_HIDE: u32 = (1 << 5) | (1 << 17);

/// Additional `CPUID(7, 0).EBX` bits hidden for VT-x Linux guests (`SGX`, `INVPCID`, `MPX`).
pub const VTX_LEAF7_EBX_HIDE: u32 = (1 << 2) | (1 << 10) | (1 << 14);

/// `CPUID(7, 0).ECX` bits hidden for VT-x Linux guests:
/// - AVX-512 ECX extensions (`VBMI`, `VBMI2`, `VNNI`, `BITALG`, `VPOPCNTDQ`)
/// - AVX-dependent crypto (`VAES`, `VPCLMULQDQ`)
/// - 5-level paging (`LA57`, incompatible with 4-level GVA walker)
/// - `RDPID` (bit 22 — `#UD` when `PROC2_ENABLE_RDTSCP == 0` / unvirtualized `TSC_AUX`)
/// - Unvirtualized VMX/MSR extensions (`PKU`, `OSPKE`, `WAITPKG`, `CET_SS`, `KL`, `ENQCMD`,
///   `SGX_LC`, `PKS`).
pub const VTX_LEAF7_ECX_HIDE: u32 = (1 << 1)
    | (1 << 3)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 9)
    | (1 << 10)
    | (1 << 11)
    | (1 << 12)
    | (1 << 14)
    | (1 << 16)
    | (1 << 22)
    | (1 << 23)
    | (1 << 29)
    | (1 << 30)
    | (1 << 31);

/// Additional `CPUID(7, 0).EDX` bits hidden for VT-x Linux guests on top of
/// [`filter_cpuid_leaf7_edx`]:
/// - AVX-512 EDX extensions (`AVX512_4VNNIW`, `AVX512_4FMAPS`, `AVX512_VP2INTERSECT`,
///   `AVX512_FP16`)
/// - AMX matrix extensions (`AMX_BF16`, `AMX_TILE`, `AMX_INT8`)
/// - Unvirtualized platform/VMX features (`UINTR`, `HYBRID`, `PCONFIG`, `CET_IBT`).
pub const VTX_LEAF7_EDX_HIDE: u32 = (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 15)
    | (1 << 18)
    | (1 << 20)
    | (1 << 22)
    | (1 << 23)
    | (1 << 24)
    | (1 << 25);

/// `CPUID(0x8000_0001).ECX` bits hidden for VT-x Linux guests (`SVM`, `MWAITX`).
pub const VTX_EXT1_ECX_HIDE: u32 = (1 << 2) | (1 << 29);

/// `CPUID(0x8000_0001).EDX` bits hidden for VT-x Linux guests:
/// - `RDTSCP` (bit 27 — `#UD` in VMX non-root mode whenever `PROC2_ENABLE_RDTSCP == 0`
///   and unvirtualized `IA32_TSC_AUX`).
pub const VTX_EXT1_EDX_HIDE: u32 = 1 << 27;

/// Filters a host `CPUID(leaf, subleaf)` result (`raw = (eax, ebx, ecx, edx)`) for a
/// Ring-0 Intel VT-x Linux guest.
///
/// For synthesized leaves (`0x4000_0000`, `0xD`, `0x8000_001F`, and `leaf == 7` with
/// `subleaf != 0`), `raw` is ignored and deterministic guest-safe values are returned.
pub const fn filter_vtx_linux_cpuid(
    leaf: u32,
    subleaf: u32,
    raw: (u32, u32, u32, u32),
) -> (u32, u32, u32, u32) {
    match leaf {
        0x4000_0000 => VTX_HYPERVISOR_LEAF,
        0xD | 0x8000_001F => (0, 0, 0, 0),
        0 => {
            let eax = if raw.0 > VTX_MAX_STD_LEAF {
                VTX_MAX_STD_LEAF
            } else {
                raw.0
            };
            (eax, raw.1, raw.2, raw.3)
        }
        1 => {
            let ecx = filter_cpuid_leaf1_ecx(raw.2, 0, false, false) & !VTX_LEAF1_ECX_HIDE;
            (raw.0, raw.1, ecx, raw.3)
        }
        7 if subleaf == 0 => {
            let ebx = filter_cpuid_leaf7_ebx(raw.1, false, true) & !VTX_LEAF7_EBX_HIDE;
            let ecx = raw.2 & !VTX_LEAF7_ECX_HIDE;
            let edx = filter_cpuid_leaf7_edx(raw.3) & !VTX_LEAF7_EDX_HIDE;
            (0, ebx, ecx, edx)
        }
        7 => (0, 0, 0, 0),
        0x8000_0001 => (
            raw.0,
            raw.1,
            raw.2 & !VTX_EXT1_ECX_HIDE,
            raw.3 & !VTX_EXT1_EDX_HIDE,
        ),
        0x8000_0008 => (raw.0, filter_cpuid_ext8_ebx(raw.1), raw.2, raw.3),
        _ => raw,
    }
}
