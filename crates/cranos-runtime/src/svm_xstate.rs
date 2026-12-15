//! Pure guest `XSAVE` / `XCR0` (`x87 | SSE | AVX`) policy helpers for AMD `SVM` guests.
//!
//! Keeps `XCR0` validation and `CPUID(0xD)` synthesis deterministic and testable outside
//! the bare-metal kernel so guests can safely run native `AVX`, `AVX2`, `FMA`, and `F16C`
//! inside the fixed 832-byte standard `XSAVE` area without ever exposing host-only states
//! (such as AVX-512, MPX, or PKRU).

/// Supported guest `XCR0` feature mask: `x87 (bit 0) | SSE (bit 1) | AVX (bit 2)`.
pub const GUEST_XCR0_SUPPORTED: u64 = 0x7;

/// Standard non-compacted `XSAVE` area size when only `x87 | SSE` are enabled in `XCR0`.
pub const XSAVE_SIZE_SSE: u32 = 576;

/// Standard non-compacted `XSAVE` area size when `x87 | SSE | AVX` are enabled in `XCR0`.
pub const XSAVE_SIZE_AVX: u32 = 832;

/// Offset and size of the `YMM_Hi128` component (`CPUID(0xD, 2)`).
pub const YMM_HI_SIZE: u32 = 256;
pub const YMM_HI_OFFSET: u32 = 576;

/// Validates a guest `XSETBV` instruction (`ECX`, `EAX`, `EDX`).
///
/// Enforces architectural x86-64 rules (`ECX == 0`, bit 0 `x87` always set, `AVX` requires
/// `SSE`, and no bits outside `supported_mask & GUEST_XCR0_SUPPORTED`) and returns the new
/// guest `XCR0` on success, or `None` if the guest request should be rejected (`#GP`).
pub const fn validate_guest_xsetbv(
    ecx: u32,
    eax: u32,
    edx: u32,
    supported_mask: u64,
) -> Option<u64> {
    if ecx != 0 {
        return None;
    }
    let val = (eax as u64) | ((edx as u64) << 32);
    let allowed = supported_mask & GUEST_XCR0_SUPPORTED;
    if (val & 1) == 0 || (val & !allowed) != 0 {
        return None;
    }
    // Architectural invariant: AVX (bit 2) cannot be enabled without SSE (bit 1).
    if (val & 0x6) == 0x4 {
        return None;
    }
    Some(val)
}

/// Filters guest `CPUID(1).ECX`, hiding `MWAIT` and `TSC_DEADLINE`, setting `HYPERVISOR`,
/// exposing `x2APIC` (bit 21) only when `x2apic_enabled`, exposing `XSAVE`/`AVX`/`FMA`/`F16C`
/// only when `xsave_enabled`, and mirroring `OSXSAVE` (bit 27) directly from guest `CR4.OSXSAVE`.
pub const fn filter_cpuid_leaf1_ecx(
    ecx: u32,
    guest_cr4: u64,
    xsave_enabled: bool,
    x2apic_enabled: bool,
) -> u32 {
    let mut hide = (1u32 << 3) | (1u32 << 21) | (1u32 << 24) | (1u32 << 27);
    if !xsave_enabled {
        hide |= (1u32 << 12) | (1u32 << 26) | (1u32 << 28) | (1u32 << 29);
    }
    let mut out = (ecx & !hide) | (1u32 << 31);
    if x2apic_enabled {
        out |= 1u32 << 21;
    }
    if xsave_enabled && (guest_cr4 & (1u64 << 18)) != 0 {
        out |= 1u32 << 27;
    }
    out
}

/// Filters guest `CPUID(7, 0).EBX`, hiding AVX-512 (and optionally RDT-M/RDT-A on SMP)
/// while exposing `AVX2` (bit 5) only when `xsave_enabled`.
pub const fn filter_cpuid_leaf7_ebx(ebx: u32, xsave_enabled: bool, hide_rdt: bool) -> u32 {
    let mut hide = (1u32 << 16)
        | (1u32 << 17)
        | (1u32 << 21)
        | (1u32 << 26)
        | (1u32 << 27)
        | (1u32 << 28)
        | (1u32 << 30)
        | (1u32 << 31);
    if hide_rdt {
        hide |= (1u32 << 12) | (1u32 << 15);
    }
    if !xsave_enabled {
        hide |= 1u32 << 5;
    }
    ebx & !hide
}

/// Filters guest `CPUID(7, 0).EDX`, hiding unemulated speculation-control MSRs
/// (`MD_CLEAR`, `IBRS`/`IBPB`, `STIBP`, `L1D_FLUSH`, `ARCH_CAPABILITIES`,
/// `CORE_CAPABILITIES`, `SSBD`) so Linux does not trap on no-op `WRMSR`s every
/// context switch.
pub const fn filter_cpuid_leaf7_edx(edx: u32) -> u32 {
    let hide = (1u32 << 10)
        | (1u32 << 26)
        | (1u32 << 27)
        | (1u32 << 28)
        | (1u32 << 29)
        | (1u32 << 30)
        | (1u32 << 31);
    edx & !hide
}

/// Filters guest `CPUID(0x8000_0008).EBX`, hiding unemulated AMD speculation-control
/// and CPPC MSR features (`IBPB`, `IBRS`, `STIBP`, `IbrsAlwaysOn`, `StibpAlwaysOn`,
/// `IbrsPreferred`, `SSBD`, `VirtSsbd`, `CPPC`, `PSFD`, `IBPB_RET`) so Linux skips
/// trapped no-op `WRMSR 0x48`/`0x49` exits on `switch_mm`.
pub const fn filter_cpuid_ext8_ebx(ebx: u32) -> u32 {
    let hide = (1u32 << 12)
        | (1u32 << 14)
        | (1u32 << 15)
        | (1u32 << 16)
        | (1u32 << 17)
        | (1u32 << 18)
        | (1u32 << 24)
        | (1u32 << 25)
        | (1u32 << 27)
        | (1u32 << 28)
        | (1u32 << 30);
    ebx & !hide
}

/// Synthesizes `CPUID(0xD, subleaf)` for a guest using the fixed 832-byte `XSAVE` area.
/// `host_sub1_eax` is the host's `CPUID(0xD, 1).EAX` so `XSAVEOPT` (bit 0) is only exposed
/// when the underlying CPU implements it.
pub const fn cpuid_xsave_leaf(
    subleaf: u32,
    guest_xcr0: u64,
    host_sub1_eax: u32,
    enabled: bool,
) -> (u32, u32, u32, u32) {
    if !enabled {
        return (0, 0, 0, 0);
    }
    match subleaf {
        0 => {
            let cur_size = if (guest_xcr0 & 0x4) != 0 {
                XSAVE_SIZE_AVX
            } else {
                XSAVE_SIZE_SSE
            };
            (GUEST_XCR0_SUPPORTED as u32, cur_size, XSAVE_SIZE_AVX, 0)
        }
        1 => (host_sub1_eax & 1, 0, 0, 0),
        2 => (YMM_HI_SIZE, YMM_HI_OFFSET, 0, 0),
        _ => (0, 0, 0, 0),
    }
}
