#![forbid(unsafe_code)]

use cranos_runtime::svm_xstate::{
    GUEST_XCR0_SUPPORTED, XSAVE_SIZE_AVX, XSAVE_SIZE_SSE, YMM_HI_OFFSET, YMM_HI_SIZE,
};
use cranos_runtime::vtx_cpuid::{
    VTX_EXT1_ECX_HIDE, VTX_EXT1_EDX_HIDE, VTX_HYPERVISOR_LEAF, VTX_LEAF1_ECX_HIDE,
    VTX_LEAF1_EDX_HIDE, VTX_LEAF7_EBX_HIDE, VTX_LEAF7_ECX_HIDE, VTX_LEAF7_EDX_HIDE,
    VTX_MAX_EXT_LEAF, VTX_MAX_LINEAR_BITS, VTX_MAX_STD_LEAF, VTX_MAX_STD_LEAF_XSAVE,
    VtxGuestXstate, filter_vtx_linux_cpuid, filter_vtx_linux_cpuid_xstate,
};

#[test]
fn emerald_rapids_cpuid_masks_rdtscp_rdpid_la57_amx_avx512_and_preserves_baseline() {
    // Leaf 0: caps max standard leaf to 0x9 when XSAVE is disabled while preserving vendor string.
    let (a0, b0, c0, d0) =
        filter_vtx_linux_cpuid(0, 0, (0x23, 0x756E_6547, 0x6C65_746E, 0x4965_6E69));
    assert_eq!(a0, VTX_MAX_STD_LEAF);
    assert_eq!((b0, c0, d0), (0x756E_6547, 0x6C65_746E, 0x4965_6E69));

    // Leaf 1: Emerald Rapids features (SSE3..SSE4.2, POPCNT, AES, RDRAND + VMX/PCID/XSAVE/AVX/FMA/F16C).
    let baseline_l1_ecx: u32 = (1 << 0) // SSE3
        | (1 << 1) // PCLMULQDQ
        | (1 << 9) // SSSE3
        | (1 << 13) // CMPXCHG16B
        | (1 << 19) // SSE4_1
        | (1 << 20) // SSE4_2
        | (1 << 22) // MOVBE
        | (1 << 23) // POPCNT
        | (1 << 25) // AES
        | (1 << 30); // RDRAND
    let raw_l1_ecx = baseline_l1_ecx
        | VTX_LEAF1_ECX_HIDE
        | (1 << 3) // MONITOR
        | (1 << 12) // FMA
        | (1 << 21) // x2APIC
        | (1 << 24) // TSC_DEADLINE
        | (1 << 26) // XSAVE
        | (1 << 27) // OSXSAVE
        | (1 << 28) // AVX
        | (1 << 29); // F16C
    let baseline_l1_edx: u32 = (1 << 0) | (1 << 4) | (1 << 24) | (1 << 25) | (1 << 26); // FPU, TSC, FXSR, SSE, SSE2
    let (_, _, c1, d1) = filter_vtx_linux_cpuid(
        1,
        0,
        (
            0x000C_06F2,
            0,
            raw_l1_ecx,
            baseline_l1_edx | VTX_LEAF1_EDX_HIDE,
        ),
    );
    assert_eq!(c1 & baseline_l1_ecx, baseline_l1_ecx);
    assert_ne!(c1 & (1 << 31), 0, "HYPERVISOR bit must be set");
    assert_eq!(
        c1 & (VTX_LEAF1_ECX_HIDE
            | (1 << 3)
            | (1 << 12)
            | (1 << 21)
            | (1 << 24)
            | (1 << 26)
            | (1 << 27)
            | (1 << 28)
            | (1 << 29)),
        0
    );
    assert_eq!(d1, baseline_l1_edx);

    // Leaf 7, subleaf 0: full Emerald Rapids Xeon 8573C bitmask.
    let baseline_l7_ebx: u32 = (1 << 0) // FSGSBASE
        | (1 << 3) // BMI1
        | (1 << 7) // SMEP
        | (1 << 8) // BMI2
        | (1 << 9) // ERMS
        | (1 << 18) // RDSEED
        | (1 << 19) // ADX
        | (1 << 20) // SMAP
        | (1 << 23) // CLFLUSHOPT
        | (1 << 24) // CLWB
        | (1 << 29); // SHA
    let raw_l7_ebx = baseline_l7_ebx
        | VTX_LEAF7_EBX_HIDE
        | (1 << 5) // AVX2
        | (1 << 12) // RDT-M
        | (1 << 15) // RDT-A
        | (1 << 16) // AVX512F
        | (1 << 17) // AVX512DQ
        | (1 << 21) // AVX512_IFMA
        | (1 << 28) // AVX512CD
        | (1 << 30) // AVX512BW
        | (1 << 31); // AVX512VL
    let baseline_l7_ecx: u32 = (1 << 2) | (1 << 25); // UMIP, CLDEMOTE
    let raw_l7_ecx = baseline_l7_ecx | VTX_LEAF7_ECX_HIDE;
    let baseline_l7_edx: u32 = (1 << 4) | (1 << 14); // FSRM, SERIALIZE
    let raw_l7_edx = baseline_l7_edx
        | VTX_LEAF7_EDX_HIDE
        | (1 << 10)
        | (1 << 26)
        | (1 << 27)
        | (1 << 28)
        | (1 << 29)
        | (1 << 30)
        | (1 << 31);

    let (a7, b7, c7, d7) = filter_vtx_linux_cpuid(7, 0, (2, raw_l7_ebx, raw_l7_ecx, raw_l7_edx));
    assert_eq!(a7, 0, "leaf 7 max subleaf must be clamped to 0");
    assert_eq!(b7, baseline_l7_ebx);
    assert_eq!(c7, baseline_l7_ecx);
    assert_eq!(d7, baseline_l7_edx);

    // Leaf 7, subleaf 1 & 2 (AVX-VNNI / AVX512-BF16 / FRED / AMX-FP16 / AVX10 / APX) must be zeroed.
    assert_eq!(
        filter_vtx_linux_cpuid(7, 1, (u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
        (0, 0, 0, 0)
    );
    assert_eq!(
        filter_vtx_linux_cpuid(7, 2, (u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
        (0, 0, 0, 0)
    );

    // Leaf 0x8000_0001: mask RDTSCP (EDX[27]) + SVM/MWAITX while preserving SYSCALL/NX/PDPE1GB/LM.
    let baseline_ext1_ecx: u32 = (1 << 0) | (1 << 5) | (1 << 8); // LAHF_LM, LZCNT, PREFETCHW
    let baseline_ext1_edx: u32 = (1 << 11) | (1 << 20) | (1 << 26) | (1 << 29); // SYSCALL, NX, PDPE1GB, LM
    let (_, _, ce1, de1) = filter_vtx_linux_cpuid(
        0x8000_0001,
        0,
        (
            0,
            0,
            baseline_ext1_ecx | VTX_EXT1_ECX_HIDE,
            baseline_ext1_edx | VTX_EXT1_EDX_HIDE,
        ),
    );
    assert_eq!(ce1, baseline_ext1_ecx);
    assert_eq!(de1, baseline_ext1_edx);
}

#[test]
fn granite_rapids_6975p_xsave_exposes_complete_x86_64_v3_and_blocks_avx10_amx_pmu_la57() {
    // Model a real Intel Xeon 6975P-C (Granite Rapids, Family 6 Model 0xAD):
    // - max_std_leaf = 0x24 (exposes AMX 0x1D/0x1E and AVX10.1 0x24)
    // - leaf 7 subleaf 1 exposes AVX10 (EDX[19]), APX_F (EDX[21]), AMX-FP16, FRED, AVX-VNNI
    // - leaf 7 subleaf 0 exposes AVX2, AVX-512, GFNI, MOVDIRI/64B, WAITPKG, CET, RDPID, LA57, AMX, ARCH_LBR
    // - leaf 0x8000_0008 exposes 52-bit physical / 57-bit linear address width (0x0000_3934)
    let before_osxsave = VtxGuestXstate::enabled(0, 1, 0x1F); // host has XSAVEOPT/XSAVEC/XGETBV1/XSAVES/XFD
    let after_osxsave = VtxGuestXstate::enabled(1 << 18, GUEST_XCR0_SUPPORTED, 0x1F);

    // Leaf 0: clamped to 0xD (not 0x24) when XSAVE is enabled.
    let (a0, b0, c0, d0) = filter_vtx_linux_cpuid_xstate(
        0,
        0,
        (0x24, 0x756E_6547, 0x6C65_746E, 0x4965_6E69),
        after_osxsave,
    );
    assert_eq!(a0, VTX_MAX_STD_LEAF_XSAVE);
    assert_eq!((b0, c0, d0), (0x756E_6547, 0x6C65_746E, 0x4965_6E69));

    // Leaf 1: all x86-64-v3 ECX bits (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, MOVBE,
    // XSAVE, AVX, FMA, F16C) preserved; OSXSAVE tracks live GuestCr4[18].
    let v3_l1_ecx: u32 = (1 << 0) // SSE3
        | (1 << 9) // SSSE3
        | (1 << 12) // FMA
        | (1 << 13) // CMPXCHG16B
        | (1 << 19) // SSE4_1
        | (1 << 20) // SSE4_2
        | (1 << 22) // MOVBE
        | (1 << 23) // POPCNT
        | (1 << 26) // XSAVE
        | (1 << 28) // AVX
        | (1 << 29); // F16C
    let raw_gnr_l1_ecx =
        v3_l1_ecx | VTX_LEAF1_ECX_HIDE | (1 << 3) | (1 << 21) | (1 << 24) | (1 << 27);
    let (_, _, c1_pre, _) = filter_vtx_linux_cpuid_xstate(
        1,
        0,
        (0x000A_06D1, 0, raw_gnr_l1_ecx, u32::MAX),
        before_osxsave,
    );
    assert_eq!(c1_pre & v3_l1_ecx, v3_l1_ecx);
    assert_eq!(
        c1_pre & (1 << 27),
        0,
        "OSXSAVE must stay 0 before guest sets CR4.OSXSAVE"
    );
    assert_ne!(c1_pre & (1 << 31), 0, "HYPERVISOR bit must be set");

    let (_, _, c1_post, d1_post) = filter_vtx_linux_cpuid_xstate(
        1,
        0,
        (0x000A_06D1, 0, raw_gnr_l1_ecx, u32::MAX),
        after_osxsave,
    );
    assert_eq!(c1_post & v3_l1_ecx, v3_l1_ecx);
    assert_ne!(
        c1_post & (1 << 27),
        0,
        "OSXSAVE must flip to 1 once guest sets CR4.OSXSAVE"
    );
    assert_eq!(c1_post & VTX_LEAF1_ECX_HIDE, 0);
    assert_eq!(d1_post & VTX_LEAF1_EDX_HIDE, 0);

    // Leaf 7 subleaf 0: x86-64-v3 BMI1/BMI2/AVX2 preserved; AVX-512, AMX, GFNI, MOVDIR*, CET,
    // WAITPKG, RDPID, LA57, ARCH_LBR, INTEL_PT, HLE/RTM/TSXLDTRK stripped.
    let v3_l7_ebx: u32 = (1 << 3) | (1 << 5) | (1 << 8); // BMI1 | AVX2 | BMI2
    let (a7, b7, c7, d7) =
        filter_vtx_linux_cpuid_xstate(7, 0, (2, u32::MAX, u32::MAX, u32::MAX), after_osxsave);
    assert_eq!(a7, 0);
    assert_eq!(
        b7 & v3_l7_ebx,
        v3_l7_ebx,
        "BMI1, AVX2, BMI2 required for Ubuntu 26.04 amd64v3"
    );
    assert_eq!(
        b7 & (VTX_LEAF7_EBX_HIDE
            | (1 << 16)
            | (1 << 17)
            | (1 << 21)
            | (1 << 28)
            | (1 << 30)
            | (1 << 31)),
        0
    );
    assert_eq!(c7 & VTX_LEAF7_ECX_HIDE, 0);
    assert_eq!(d7 & VTX_LEAF7_EDX_HIDE, 0);

    // Leaf 0xD: synthesizes exact 832-byte x87|SSE|AVX XSAVE area, strips XSAVEC/XSAVES/XFD/AVX-512/AMX/APX.
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(0xD, 0, (0x000E_00E7, 2688, 11008, 0), before_osxsave),
        (
            GUEST_XCR0_SUPPORTED as u32,
            XSAVE_SIZE_SSE,
            XSAVE_SIZE_AVX,
            0
        )
    );
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(0xD, 0, (0x000E_00E7, 2688, 11008, 0), after_osxsave),
        (
            GUEST_XCR0_SUPPORTED as u32,
            XSAVE_SIZE_AVX,
            XSAVE_SIZE_AVX,
            0
        )
    );
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(0xD, 1, (0x1F, 0x1000, 0x1800, 0), after_osxsave),
        (1, 0, 0, 0),
        "only XSAVEOPT (bit 0) may pass; XSAVEC/XGETBV1/XSAVES/XFD must be masked"
    );
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(0xD, 2, (0, 0, 0, 0), after_osxsave),
        (YMM_HI_SIZE, YMM_HI_OFFSET, 0, 0)
    );
    for sub in [5, 6, 7, 17, 18, 19] {
        assert_eq!(
            filter_vtx_linux_cpuid_xstate(
                0xD,
                sub,
                (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
                after_osxsave
            ),
            (0, 0, 0, 0),
            "AVX-512 / AMX / APX XSAVE subleaf {sub} must be zeroed"
        );
    }

    // Leaf 5 (MWAIT), 6 (thermal/HWP except ARAT), 0xA (Intel PMU v5), 0xB (x2APIC),
    // and all higher Granite Rapids leaves (0x14 PT, 0x19 KL, 0x1A Hybrid, 0x1D/0x1E AMX,
    // 0x23 PerfMon Ext, 0x24 AVX10.1) must be scrubbed.
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(
            0x5,
            0,
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            after_osxsave
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(
            0x6,
            0,
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            after_osxsave
        ),
        (1 << 2, 0, 0, 0),
        "leaf 6 must preserve only ARAT (EAX[2]) and drop HWP/thermal/HFI/ITD"
    );
    for leaf in [
        0xA, 0xB, 0xC, 0xE, 0x14, 0x19, 0x1A, 0x1D, 0x1E, 0x1F, 0x21, 0x23, 0x24,
    ] {
        assert_eq!(
            filter_vtx_linux_cpuid_xstate(
                leaf,
                0,
                (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
                after_osxsave
            ),
            (0, 0, 0, 0),
            "unvirtualized standard leaf {leaf:#x} must be zeroed"
        );
    }

    // Extended leaves: max extended leaf capped at 0x8000_0008, 57-bit linear clamped to 48-bit,
    // and extended leaves > 0x8000_0008 (0x8000_001F, 0x8000_0021) zeroed.
    assert_eq!(
        filter_vtx_linux_cpuid_xstate(0x8000_0000, 0, (0x8000_0021, 0, 0, 0), after_osxsave),
        (VTX_MAX_EXT_LEAF, 0, 0, 0)
    );
    let (a8, b8, _, _) =
        filter_vtx_linux_cpuid_xstate(0x8000_0008, 0, (0x0000_3934, u32::MAX, 0, 0), after_osxsave);
    assert_eq!(a8 & 0xFF, 0x34, "physical address bits preserved");
    assert_eq!(
        (a8 >> 8) & 0xFF,
        VTX_MAX_LINEAR_BITS,
        "57-bit linear clamped to 48-bit"
    );
    assert_eq!(
        b8 & ((1 << 12) | (1 << 14) | (1 << 15) | (1 << 24) | (1 << 27)),
        0
    );
    for ext_leaf in [0x8000_001F, 0x8000_0021] {
        assert_eq!(
            filter_vtx_linux_cpuid_xstate(
                ext_leaf,
                0,
                (u32::MAX, u32::MAX, u32::MAX, u32::MAX),
                after_osxsave
            ),
            (0, 0, 0, 0)
        );
    }
}

#[test]
fn synthesized_and_passthrough_leaves_behave_deterministically() {
    assert_eq!(
        filter_vtx_linux_cpuid(0x4000_0000, 0, (1, 2, 3, 4)),
        VTX_HYPERVISOR_LEAF
    );
    assert_eq!(
        filter_vtx_linux_cpuid(0xD, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
        (0, 0, 0, 0)
    );
    assert_eq!(
        filter_vtx_linux_cpuid(0x8000_001F, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
        (0, 0, 0, 0)
    );
    // Leaf 0x8000_0008 masks unemulated speculation/CPPC EBX bits while preserving 48-bit linear width.
    let (a8, b8, c8, d8) = filter_vtx_linux_cpuid(0x8000_0008, 0, (0x0000_302E, u32::MAX, 7, 0));
    assert_eq!(a8, 0x0000_302E);
    assert_eq!(c8, 7);
    assert_eq!(d8, 0);
    assert_eq!(
        b8 & ((1 << 12) | (1 << 14) | (1 << 15) | (1 << 24) | (1 << 27)),
        0
    );

    // Exhaustive all-ones fuzz: none of the forbidden VMX bits may ever survive.
    let (_, _, c1, d1) = filter_vtx_linux_cpuid(1, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX));
    assert_eq!(c1 & VTX_LEAF1_ECX_HIDE, 0);
    assert_eq!(d1 & VTX_LEAF1_EDX_HIDE, 0);
    let (a7, b7, c7, d7) = filter_vtx_linux_cpuid(7, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX));
    assert_eq!(a7, 0);
    assert_eq!(b7 & VTX_LEAF7_EBX_HIDE, 0);
    assert_eq!(c7 & VTX_LEAF7_ECX_HIDE, 0);
    assert_eq!(d7 & VTX_LEAF7_EDX_HIDE, 0);
    let (_, _, ce1, de1) =
        filter_vtx_linux_cpuid(0x8000_0001, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX));
    assert_eq!(ce1 & VTX_EXT1_ECX_HIDE, 0);
    assert_eq!(de1 & VTX_EXT1_EDX_HIDE, 0);
}
