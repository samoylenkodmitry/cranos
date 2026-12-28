#![forbid(unsafe_code)]

use cranos_runtime::vtx_cpuid::{
    VTX_EXT1_ECX_HIDE, VTX_EXT1_EDX_HIDE, VTX_HYPERVISOR_LEAF, VTX_LEAF1_ECX_HIDE,
    VTX_LEAF7_EBX_HIDE, VTX_LEAF7_ECX_HIDE, VTX_LEAF7_EDX_HIDE, VTX_MAX_STD_LEAF,
    filter_vtx_linux_cpuid,
};

#[test]
fn emerald_rapids_cpuid_masks_rdtscp_rdpid_la57_amx_avx512_and_preserves_baseline() {
    // Leaf 0: caps max standard leaf to 0x9 while preserving vendor string.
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
        | (1 << 3) // MONITOR
        | (1 << 5) // VMX
        | (1 << 12) // FMA
        | (1 << 17) // PCID
        | (1 << 21) // x2APIC
        | (1 << 24) // TSC_DEADLINE
        | (1 << 26) // XSAVE
        | (1 << 27) // OSXSAVE
        | (1 << 28) // AVX
        | (1 << 29); // F16C
    let baseline_l1_edx: u32 = (1 << 0) | (1 << 4) | (1 << 25) | (1 << 26); // FPU, TSC, SSE, SSE2
    let (_, _, c1, d1) =
        filter_vtx_linux_cpuid(1, 0, (0x000C_06F2, 0, raw_l1_ecx, baseline_l1_edx));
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
    assert_eq!(c7 & (1 << 16), 0, "LA57 must be masked");
    assert_eq!(c7 & (1 << 22), 0, "RDPID must be masked");
    assert_eq!(c7 & (1 << 23), 0, "KL must be masked");
    assert_eq!(c7 & (1 << 29), 0, "ENQCMD must be masked");
    assert_eq!(d7, baseline_l7_edx);
    assert_eq!(
        d7 & ((1 << 2)
            | (1 << 3)
            | (1 << 5)
            | (1 << 8)
            | (1 << 22)
            | (1 << 23)
            | (1 << 24)
            | (1 << 25)),
        0,
        "AVX512_4VNNIW/4FMAPS/VP2INTERSECT/FP16, UINTR, and AMX_* must be masked"
    );

    // Leaf 7, subleaf 1 & 2 (Emerald Rapids AVX-VNNI / AVX512-BF16 / FRED / AMX-FP16) must be zeroed.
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
    assert_eq!(de1 & (1 << 27), 0, "RDTSCP must be masked");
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
    // Leaf 0x8000_0008 masks unemulated speculation/CPPC EBX bits while preserving address widths.
    let (a8, b8, c8, d8) = filter_vtx_linux_cpuid(0x8000_0008, 0, (0x0000_302E, u32::MAX, 7, 0));
    assert_eq!(a8, 0x0000_302E);
    assert_eq!(c8, 7);
    assert_eq!(d8, 0);
    assert_eq!(
        b8 & ((1 << 12) | (1 << 14) | (1 << 15) | (1 << 24) | (1 << 27)),
        0
    );

    // Exhaustive all-ones fuzz: none of the forbidden VMX bits may ever survive.
    let (_, _, c1, _) = filter_vtx_linux_cpuid(1, 0, (u32::MAX, u32::MAX, u32::MAX, u32::MAX));
    assert_eq!(c1 & VTX_LEAF1_ECX_HIDE, 0);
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
