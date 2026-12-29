use cranos_runtime::svm_msrpm::{
    GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE, MSRPM_BYTES, allow_spec_ctrl, init_guest_msrpm,
    is_intercepted,
};
use cranos_runtime::svm_xstate::{
    GUEST_XCR0_SUPPORTED, XSAVE_SIZE_AVX, XSAVE_SIZE_SSE, YMM_HI_OFFSET, YMM_HI_SIZE,
    cpuid_xsave_leaf, filter_cpuid_ext8_ebx, filter_cpuid_leaf1_ecx, filter_cpuid_leaf7_ebx,
    filter_cpuid_leaf7_edx, validate_guest_xsetbv,
};

#[test]
fn guest_msrpm_passes_through_only_hardware_isolated_msrs() {
    let mut msrpm = [0u8; MSRPM_BYTES];
    init_guest_msrpm(&mut msrpm);

    // Read-only IA32_TSC (WRMSR must stay intercepted so guest cannot alter host TSC).
    assert_eq!(is_intercepted(&msrpm, 0x0000_0010), (false, true));

    // VMLOAD/VMSAVE and VMCB.G_PAT isolated MSRs pass through both RDMSR and WRMSR.
    for msr in [
        0x0000_0174,
        0x0000_0175,
        0x0000_0176,
        0x0000_0277,
        0xC000_0081,
        0xC000_0082,
        0xC000_0083,
        0xC000_0084,
        0xC000_0100,
        0xC000_0101,
        0xC000_0102,
    ] {
        assert_eq!(
            is_intercepted(&msrpm, msr),
            (false, false),
            "expected MSR {msr:#x} to pass through"
        );
    }

    // Privileged / virtualized host MSRs must remain fully intercepted.
    for msr in [
        0x0000_001B, // IA32_APIC_BASE
        0x0000_0048, // IA32_SPEC_CTRL (intercepted unless V_SPEC_CTRL is explicitly enabled)
        0x0000_0049, // IA32_PRED_CMD
        0x0000_06E0, // IA32_TSC_DEADLINE
        0xC000_0080, // EFER
        0xC000_0103, // TSC_AUX
        0xC001_0058, // FAM10H_MMIO_CONF_BASE
        0xC001_0114, // VM_CR
        0xC001_0117, // VM_HSAVE_PA
        0x0000_2000, // Out-of-range MSR
    ] {
        assert_eq!(
            is_intercepted(&msrpm, msr),
            (true, true),
            "expected MSR {msr:#x} to remain intercepted"
        );
    }

    // Enabling AMD V_SPEC_CTRL clears only IA32_SPEC_CTRL (0x48), leaving 0x49 intercepted.
    allow_spec_ctrl(&mut msrpm);
    assert_eq!(is_intercepted(&msrpm, 0x0000_0048), (false, false));
    assert_eq!(is_intercepted(&msrpm, 0x0000_0049), (true, true));
}

#[test]
fn guest_memory_is_cached_by_default() {
    // The guest gets the answer of CranOS and never the register of the computer.
    let mut msrpm = [0u8; MSRPM_BYTES];
    init_guest_msrpm(&mut msrpm);
    assert_eq!(is_intercepted(&msrpm, MSR_MTRR_DEF_TYPE), (true, true));

    // Linux reads the type from bits 0 to 7 and the switches from bits 10 (fixed registers) and 11 (all).
    const WRITE_BACK: u64 = 6;
    assert_eq!(GUEST_MTRR_DEF_TYPE & 0xFF, WRITE_BACK);
    assert_eq!(GUEST_MTRR_DEF_TYPE >> 10, 0b10);
}

#[test]
fn guest_xsetbv_validation_and_cpuid_leaf_d_enforce_832_byte_avx_contract() {
    assert_eq!(validate_guest_xsetbv(0, 0x1, 0, GUEST_XCR0_SUPPORTED), Some(0x1));
    assert_eq!(validate_guest_xsetbv(0, 0x3, 0, GUEST_XCR0_SUPPORTED), Some(0x3));
    assert_eq!(validate_guest_xsetbv(0, 0x7, 0, GUEST_XCR0_SUPPORTED), Some(0x7));

    // Reject non-zero XCR index, missing x87 bit, AVX without SSE, and AVX-512/high bits.
    assert_eq!(validate_guest_xsetbv(1, 0x7, 0, GUEST_XCR0_SUPPORTED), None);
    assert_eq!(validate_guest_xsetbv(0, 0x0, 0, GUEST_XCR0_SUPPORTED), None);
    assert_eq!(validate_guest_xsetbv(0, 0x5, 0, GUEST_XCR0_SUPPORTED), None);
    assert_eq!(validate_guest_xsetbv(0, 0xE7, 0, 0xE7), None);
    assert_eq!(validate_guest_xsetbv(0, 0x7, 1, GUEST_XCR0_SUPPORTED), None);

    // CPUID(0xD) reports exact enabled size (576 vs 832), max size (832), and YMM offset.
    assert_eq!(cpuid_xsave_leaf(0, 0x1, 0xF, true), (0x7, XSAVE_SIZE_SSE, XSAVE_SIZE_AVX, 0));
    assert_eq!(cpuid_xsave_leaf(0, 0x7, 0xF, true), (0x7, XSAVE_SIZE_AVX, XSAVE_SIZE_AVX, 0));
    assert_eq!(cpuid_xsave_leaf(1, 0x7, 0xF, true), (1, 0, 0, 0));
    assert_eq!(cpuid_xsave_leaf(1, 0x7, 0xE, true), (0, 0, 0, 0));
    assert_eq!(cpuid_xsave_leaf(2, 0x7, 0xF, true), (YMM_HI_SIZE, YMM_HI_OFFSET, 0, 0));
    assert_eq!(cpuid_xsave_leaf(3, 0x7, 0xF, true), (0, 0, 0, 0));
    assert_eq!(cpuid_xsave_leaf(0, 0x7, 0xF, false), (0, 0, 0, 0));

    // CPUID(1).ECX exposes XSAVE/AVX/FMA/F16C only when enabled and mirrors guest CR4.OSXSAVE.
    let all_ecx = (1u32 << 3)
        | (1 << 12)
        | (1 << 21)
        | (1 << 24)
        | (1 << 26)
        | (1 << 27)
        | (1 << 28)
        | (1 << 29);
    let no_osxsave = filter_cpuid_leaf1_ecx(all_ecx, 0, true, false);
    assert_eq!(
        no_osxsave,
        (1 << 12) | (1 << 26) | (1 << 28) | (1 << 29) | (1 << 31)
    );
    let with_osxsave = filter_cpuid_leaf1_ecx(all_ecx, 1 << 18, true, false);
    assert_eq!(with_osxsave, no_osxsave | (1 << 27));
    assert_eq!(filter_cpuid_leaf1_ecx(all_ecx, 1 << 18, false, false), 1 << 31);
    // x2APIC bit (21) is explicitly set on SMP guests even if host CPUID.1:ECX[21] was 0.
    assert_eq!(
        filter_cpuid_leaf1_ecx(0, 1 << 18, true, true),
        (1 << 21) | (1 << 27) | (1 << 31)
    );
    assert_eq!(
        filter_cpuid_leaf1_ecx(all_ecx, 1 << 18, true, true),
        with_osxsave | (1 << 21)
    );

    // CPUID(7, 0).EBX keeps AVX2 when enabled and always strips AVX-512 (and RDT on SMP).
    let all_ebx = (1u32 << 5) | (1 << 12) | (1 << 15) | (1 << 16) | (1 << 31);
    assert_eq!(filter_cpuid_leaf7_ebx(all_ebx, true, true), 1 << 5);
    assert_eq!(
        filter_cpuid_leaf7_ebx(all_ebx, true, false),
        (1 << 5) | (1 << 12) | (1 << 15)
    );
    assert_eq!(filter_cpuid_leaf7_ebx(all_ebx, false, true), 0);

    // Unemulated speculation-control MSR feature bits are stripped from CPUID(7,0).EDX and 8000_0008.EBX.
    let spec7_edx = (1u32 << 10) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29) | (1 << 30) | (1 << 31);
    assert_eq!(filter_cpuid_leaf7_edx(spec7_edx | (1 << 4)), 1 << 4);
    let ext8_ebx = (1u32 << 12) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 17) | (1 << 24) | (1 << 25) | (1 << 28) | (1 << 30);
    assert_eq!(filter_cpuid_ext8_ebx(ext8_ebx | (1 << 0) | (1 << 9)), (1 << 0) | (1 << 9));
}
