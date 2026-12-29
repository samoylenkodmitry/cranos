use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count};
use std::sync::OnceLock;

use cranos_x86::regs::{
    CpuFeatures, CpuidRaw, EFER_NXE_BIT, IA32_EFER_MSR, MSR_APERF, XCR0_X87_SSE_AVX,
    decode_cpu_features, enable_simd_cr0, enable_simd_cr4,
};

/// The core counts its cycles while it works (APERF). This number is the real clock, also after a change by the
/// heat of the processor. A virtual machine usually has no such count.
pub fn cycles() -> Option<u64> {
    static HAS_COUNT: OnceLock<bool> = OnceLock::new();
    HAS_COUNT
        .get_or_init(|| __cpuid(0).eax >= 6 && __cpuid(6).ecx & 1 != 0)
        .then(|| crate::idt::safe_rdmsr_local(MSR_APERF))
        .flatten()
}

/// The cycles since `before` on the same core.
pub fn cycles_since(before: Option<u64>) -> Option<u64> {
    let before = before?;
    Some(cycles()?.wrapping_sub(before))
}

#[inline]
fn to_cpuid_raw(r: core::arch::x86_64::CpuidResult) -> CpuidRaw {
    CpuidRaw {
        eax: r.eax,
        ebx: r.ebx,
        ecx: r.ecx,
        edx: r.edx,
    }
}

pub fn detect_features() -> CpuFeatures {
    let max_leaf = __cpuid(0).eax;
    let leaf1 = to_cpuid_raw(__cpuid(1));
    let leaf7_0 = if max_leaf >= 7 {
        to_cpuid_raw(__cpuid_count(7, 0))
    } else {
        CpuidRaw::default()
    };
    let leaf7_1 = if max_leaf >= 7 && leaf7_0.eax >= 1 {
        to_cpuid_raw(__cpuid_count(7, 1))
    } else {
        CpuidRaw::default()
    };
    let max_ext = __cpuid(0x8000_0000).eax;
    let brand_leaves = (max_ext >= 0x8000_0004).then(|| {
        [
            to_cpuid_raw(__cpuid(0x8000_0002)),
            to_cpuid_raw(__cpuid(0x8000_0003)),
            to_cpuid_raw(__cpuid(0x8000_0004)),
        ]
    });
    let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let xcr0_eax = has_osxsave.then(|| {
        let eax: u32;
        unsafe {
            asm!("xgetbv", in("ecx") 0u32, out("eax") eax, out("edx") _, options(nomem, nostack));
        }
        eax
    });

    decode_cpu_features(leaf1, leaf7_0, leaf7_1, brand_leaves, xcr0_eax)
}

/// Enables SSE/AVX/OSXSAVE on the calling CPU core (used by both BSP and APs).
pub fn enable_simd_on_current_core() {
    unsafe {
        let cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        asm!("mov cr0, {}", in(reg) enable_simd_cr0(cr0), options(nomem, nostack));

        let cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        let leaf1 = __cpuid(1);
        let has_xsave = (leaf1.ecx & (1 << 26)) != 0;
        let has_avx = (leaf1.ecx & (1 << 28)) != 0;
        asm!("mov cr4, {}", in(reg) enable_simd_cr4(cr4, has_xsave), options(nomem, nostack));

        if has_xsave && has_avx {
            let mut eax: u32;
            let mut edx: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") eax,
                out("edx") edx,
                options(nomem, nostack)
            );
            eax |= XCR0_X87_SSE_AVX;
            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") eax,
                in("edx") edx,
                options(nomem, nostack)
            );
        }
    }
}

#[inline]
pub unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub unsafe fn wrmsr(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!("wrmsr", in("ecx") msr, in("eax") lo, in("edx") hi, options(nomem, nostack));
    }
}

/// Enables hardware NX (No-Execute, IA32_EFER.NXE) on the calling core when supported.
pub fn enable_nxe_on_current_core() -> bool {
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return false;
    }
    let ext1 = __cpuid(0x8000_0001);
    if (ext1.edx & (1 << 20)) == 0 {
        return false;
    }
    unsafe {
        let efer = rdmsr(IA32_EFER_MSR);
        if (efer & EFER_NXE_BIT) == 0 {
            wrmsr(IA32_EFER_MSR, efer | EFER_NXE_BIT);
        }
    }
    true
}
