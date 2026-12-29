//! AMD `SVM` MSR Permission Map (`MSRPM`) builder for isolated Linux micro-VMs.
//!
//! Starts fail-closed (`0xFF`, intercepting every MSR) and selectively clears only the
//! MSRs that AMD `SVM` hardware isolates per-guest via `VMLOAD`/`VMSAVE` or `VMCB.G_PAT`
//! (with Nested Paging enabled), plus read-only `IA32_TSC`. All privileged host MSRs
//! (`EFER`, `APIC_BASE`, `TSC` write, `TSC_AUX`, `VM_CR`, `VM_HSAVE_PA`, ECAM, etc.)
//! remain intercepted.

/// Size in bytes of an AMD `SVM` MSR Permission Map (four 2 KiB regions).
pub const MSRPM_BYTES: usize = 8192;

/// `IA32_MTRR_DEF_TYPE`, the memory type of an address without a type register of its own.
pub const MSR_MTRR_DEF_TYPE: u32 = 0x0000_02FF;

/// The answer to a Linux guest that reads [`MSR_MTRR_DEF_TYPE`]: the type registers are on (bit 11), and memory is
/// cached (type 6). After the answer 0 Linux maps everything outside of its RAM uncached. The memory that a program
/// shares with the graphics card is there.
pub const GUEST_MTRR_DEF_TYPE: u64 = 1 << 11 | 6;

const MSR_IA32_TSC: u32 = 0x0000_0010;
const MSR_IA32_SPEC_CTRL: u32 = 0x0000_0048;
const MSR_SYSENTER_CS: u32 = 0x0000_0174;
const MSR_SYSENTER_ESP: u32 = 0x0000_0175;
const MSR_SYSENTER_EIP: u32 = 0x0000_0176;
const MSR_IA32_PAT: u32 = 0x0000_0277;

const MSR_STAR: u32 = 0xC000_0081;
const MSR_LSTAR: u32 = 0xC000_0082;
const MSR_CSTAR: u32 = 0xC000_0083;
const MSR_SFMASK: u32 = 0xC000_0084;
const MSR_FS_BASE: u32 = 0xC000_0100;
const MSR_GS_BASE: u32 = 0xC000_0101;
const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;

/// Maps an MSR index into its `(byte_offset, bit_shift)` pair inside the 8 KiB `MSRPM`
/// per AMD64 APM Vol. 2, Section 15.11. Returns `None` for unmapped MSR ranges.
pub const fn msrpm_bit_pos(msr: u32) -> Option<(usize, u8)> {
    let (region_base, offset) = if msr <= 0x0000_1FFF {
        (0x0000usize, msr)
    } else if msr >= 0xC000_0000 && msr <= 0xC000_1FFF {
        (0x0800usize, msr - 0xC000_0000)
    } else if msr >= 0xC001_0000 && msr <= 0xC001_1FFF {
        (0x1000usize, msr - 0xC001_0000)
    } else {
        return None;
    };
    let byte = region_base + (offset as usize >> 2);
    let shift = ((offset & 3) as u8) * 2;
    Some((byte, shift))
}

fn allow_msr(msrpm: &mut [u8; MSRPM_BYTES], msr: u32, allow_read: bool, allow_write: bool) {
    if let Some((byte, shift)) = msrpm_bit_pos(msr) {
        let mut clear = 0u8;
        if allow_read {
            clear |= 1u8 << shift;
        }
        if allow_write {
            clear |= 1u8 << (shift + 1);
        }
        msrpm[byte] &= !clear;
    }
}

/// Returns `(rdmsr_intercepted, wrmsr_intercepted)` for `msr` in `msrpm`.
pub const fn is_intercepted(msrpm: &[u8; MSRPM_BYTES], msr: u32) -> (bool, bool) {
    match msrpm_bit_pos(msr) {
        Some((byte, shift)) => (
            (msrpm[byte] & (1u8 << shift)) != 0,
            (msrpm[byte] & (1u8 << (shift + 1))) != 0,
        ),
        None => (true, true),
    }
}

/// Initializes an 8 KiB AMD `SVM` `MSRPM` for a Nested-Paging guest whose host entry/exit
/// executes `VMLOAD`/`VMSAVE`.
pub fn init_guest_msrpm(msrpm: &mut [u8; MSRPM_BYTES]) {
    msrpm.fill(0xFF);
    allow_msr(msrpm, MSR_IA32_TSC, true, false);
    for msr in [
        MSR_SYSENTER_CS,
        MSR_SYSENTER_ESP,
        MSR_SYSENTER_EIP,
        MSR_IA32_PAT,
        MSR_STAR,
        MSR_LSTAR,
        MSR_CSTAR,
        MSR_SFMASK,
        MSR_FS_BASE,
        MSR_GS_BASE,
        MSR_KERNEL_GS_BASE,
    ] {
        allow_msr(msrpm, msr, true, true);
    }
}

/// Clears read and write intercepts for `IA32_SPEC_CTRL` (`0x48`) when the host CPU
/// supports AMD `V_SPEC_CTRL` (`CPUID 0x8000_000A` EDX bit 20), which hardware-switches
/// guest `SPEC_CTRL` via the VMCB save area (`0x6E0`) on every `VMRUN`/`VMEXIT`.
pub fn allow_spec_ctrl(msrpm: &mut [u8; MSRPM_BYTES]) {
    allow_msr(msrpm, MSR_IA32_SPEC_CTRL, true, true);
}
