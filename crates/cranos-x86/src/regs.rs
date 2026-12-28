//! Pure x86-64 architectural MSR, CR0/CR4/XCR0/EFER/RFLAGS bit definitions and CPUID feature
//! decoding helpers.

/// `IA32_APERF` actual performance frequency clock counter MSR (`0xE8`).
pub const MSR_APERF: u32 = 0xE8;
/// `IA32_PAT` Page Attribute Table MSR (`0x277`).
pub const IA32_PAT_MSR: u32 = 0x277;
/// `IA32_EFER` Extended Feature Enable Register MSR (`0xC000_0080`).
pub const IA32_EFER_MSR: u32 = 0xC000_0080;
/// `IA32_EFER.NXE` (No-Execute Enable, bit 11).
pub const EFER_NXE_BIT: u64 = 1 << 11;

/// `CR0.MP` (Monitor Coprocessor, bit 1).
pub const CR0_MP: u64 = 1 << 1;
/// `CR0.EM` (Emulation, bit 2).
pub const CR0_EM: u64 = 1 << 2;
/// `CR0.TS` (Task Switched, bit 3).
pub const CR0_TS: u64 = 1 << 3;

/// `CR4.OSFXSR` (FXSAVE/FXRSTOR support, bit 9).
pub const CR4_OSFXSR: u64 = 1 << 9;
/// `CR4.OSXMMEXCPT` (Unmasked SIMD FP exceptions, bit 10).
pub const CR4_OSXMMEXCPT: u64 = 1 << 10;
/// `CR4.OSXSAVE` (XSAVE/XGETBV/XSETBV support, bit 18).
pub const CR4_OSXSAVE: u64 = 1 << 18;

/// `XCR0` bitmask enabling x87 (bit 0) + SSE (bit 1) + AVX (bit 2).
pub const XCR0_X87_SSE_AVX: u32 = 0x7;
/// `XCR0` bits required for OS-enabled SSE + AVX state (`0x6`).
pub const XCR0_SSE_AVX_MASK: u32 = 0x6;
/// `RFLAGS.IF` (Interrupt Flag, bit 9).
pub const RFLAGS_IF: u64 = 1 << 9;

/// Raw four-register CPUID leaf output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuidRaw {
    /// `EAX` register output.
    pub eax: u32,
    /// `EBX` register output.
    pub ebx: u32,
    /// `ECX` register output.
    pub ecx: u32,
    /// `EDX` register output.
    pub edx: u32,
}

/// Decoded x86-64 processor brand string and key SIMD/memory feature capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuFeatures {
    /// Raw 48-byte processor brand string from extended CPUID leaves `0x8000_0002..=0x8000_0004`.
    pub brand: [u8; 48],
    /// Length of the valid non-NUL prefix in `brand`.
    pub brand_len: usize,
    /// OS-enabled AVX2 support (`XCR0[2:1] == 11b` and `CPUID.7.0:EBX[5]`).
    pub avx2: bool,
    /// OS-enabled FMA3 support (`XCR0[2:1] == 11b` and `CPUID.1:ECX[12]`).
    pub fma: bool,
    /// OS-enabled F16C support (`XCR0[2:1] == 11b` and `CPUID.1:ECX[29]`).
    pub f16c: bool,
    /// OS-enabled AVX-VNNI support (`XCR0[2:1] == 11b` and `CPUID.7.1:EAX[4]`).
    pub avx_vnni: bool,
    /// Hardware Page Attribute Table (`CPUID.1:EDX[16]`) support.
    pub pat: bool,
}

impl CpuFeatures {
    /// Returns the trimmed UTF-8 processor brand string, defaulting to `"x86_64"`.
    pub fn brand_str(&self) -> &str {
        core::str::from_utf8(&self.brand[..self.brand_len])
            .unwrap_or("x86_64")
            .trim()
    }
}

/// Decodes [`CpuFeatures`] purely from captured CPUID leaf values and optional `XCR0` low 32 bits.
pub fn decode_cpu_features(
    leaf1: CpuidRaw,
    leaf7_0: CpuidRaw,
    leaf7_1: CpuidRaw,
    brand_leaves: Option<[CpuidRaw; 3]>,
    xcr0_eax: Option<u32>,
) -> CpuFeatures {
    let mut brand = [0u8; 48];
    let mut brand_len = 0usize;
    if let Some(leaves) = brand_leaves {
        for (i, r) in leaves.iter().enumerate() {
            brand[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
            brand[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
            brand[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
            brand[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
        }
        brand_len = brand.iter().position(|&b| b == 0).unwrap_or(48);
    }

    let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let xcr0_avx =
        has_osxsave && xcr0_eax.is_some_and(|v| (v & XCR0_SSE_AVX_MASK) == XCR0_SSE_AVX_MASK);

    CpuFeatures {
        brand,
        brand_len,
        avx2: xcr0_avx && ((leaf7_0.ebx & (1 << 5)) != 0),
        fma: xcr0_avx && ((leaf1.ecx & (1 << 12)) != 0),
        f16c: xcr0_avx && ((leaf1.ecx & (1 << 29)) != 0),
        avx_vnni: xcr0_avx && ((leaf7_1.eax & (1 << 4)) != 0),
        pat: (leaf1.edx & (1 << 16)) != 0,
    }
}

/// Computes the `CR0` value with native SSE/SIMD enabled (`EM=0, TS=0, MP=1`).
pub const fn enable_simd_cr0(cr0: u64) -> u64 {
    (cr0 & !(CR0_EM | CR0_TS)) | CR0_MP
}

/// Computes the `CR4` value with `OSFXSR | OSXMMEXCPT` (and `OSXSAVE` when `has_xsave`) set.
pub const fn enable_simd_cr4(cr4: u64, has_xsave: bool) -> u64 {
    let mut out = cr4 | CR4_OSFXSR | CR4_OSXMMEXCPT;
    if has_xsave {
        out |= CR4_OSXSAVE;
    }
    out
}
