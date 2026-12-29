use alloc::string::String;
use core::arch::asm;
use core::arch::x86_64::__cpuid_count;

use super::state::is_write_unlocked;
use crate::cpu;
use crate::idt;
use crate::serial::{inb, outb};

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

/// Reads `[cr0, cr2, cr3, cr4, efer, xcr0, apic_base]` on the executing CPU core.
pub fn cpu_control_regs() -> [u64; 7] {
    let (cr0, cr2, cr3, cr4): (u64, u64, u64, u64);
    unsafe {
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    }
    let efer = safe_rdmsr(0xC000_0080).unwrap_or(0);
    let xcr0 = if (cr4 & (1 << 18)) != 0 {
        let (lo, hi): (u32, u32);
        unsafe {
            asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
        }
        ((hi as u64) << 32) | (lo as u64)
    } else {
        0
    };
    let apic_base = safe_rdmsr(0x1B).unwrap_or(0);
    [cr0, cr2, cr3, cr4, efer, xcr0, apic_base]
}

pub fn cpuid_read(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
    let r = __cpuid_count(leaf, subleaf);
    (r.eax, r.ebx, r.ecx, r.edx)
}

extern "sysv64" fn helper_read32(addr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *const u32).read_volatile() as u64 }
}

extern "sysv64" fn helper_write32(addr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *mut u32).write_volatile(val as u32) };
    0
}

extern "sysv64" fn helper_read64(addr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *const u64).read_volatile() }
}

extern "sysv64" fn helper_write64(addr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *mut u64).write_volatile(val) };
    0
}

extern "sysv64" fn helper_rdmsr(msr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { cpu::rdmsr(msr as u32) }
}

extern "sysv64" fn helper_wrmsr(msr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { cpu::wrmsr(msr as u32, val) };
    0
}

extern "sysv64" fn helper_io_in(port: u64, width: u64, _: u64, _: u64) -> u64 {
    let p = port as u16;
    unsafe {
        match width {
            1 => inb(p) as u64,
            2 => inw(p) as u64,
            _ => inl(p) as u64,
        }
    }
}

extern "sysv64" fn helper_io_out(port: u64, width: u64, val: u64, _: u64) -> u64 {
    let p = port as u16;
    unsafe {
        match width {
            1 => outb(p, val as u8),
            2 => outw(p, val as u16),
            _ => outl(p, val as u32),
        }
    }
    0
}

pub fn safe_mmio_read32(phys: u64) -> Result<u32, String> {
    unsafe { idt::try_call_u64(helper_read32, phys, 0, 0, 0) }
        .map(|v| v as u32)
        .map_err(|f| f.format_short())
}

pub fn safe_mmio_write32(phys: u64, val: u32) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_write32, phys, val as u64, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_mem_read64(phys: u64) -> Result<u64, String> {
    unsafe { idt::try_call_u64(helper_read64, phys, 0, 0, 0) }.map_err(|f| f.format_short())
}

/// Reads an unaligned 1-, 2-, or 4-byte little-endian integer from normal physical memory using fault-trapped reads.
pub fn safe_mem_read_le(phys: u64, width: u8) -> Result<u64, String> {
    let aligned = phys & !7;
    let shift = ((phys & 7) * 8) as u32;
    let w_bytes = width as u64;
    let mask = match width {
        1 => 0xFFu64,
        2 => 0xFFFFu64,
        4 => 0xFFFF_FFFFu64,
        _ => return Err(String::from("width must be 1, 2, or 4")),
    };
    let lo = safe_mem_read64(aligned)?;
    if (phys & 7) + w_bytes <= 8 {
        Ok((lo >> shift) & mask)
    } else {
        let hi = safe_mem_read64(aligned.checked_add(8).ok_or("address overflow")?)?;
        Ok(((lo >> shift) | (hi << (64 - shift))) & mask)
    }
}

pub fn safe_mem_write64(phys: u64, val: u64) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_write64, phys, val, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_rdmsr(msr: u32) -> Result<u64, String> {
    unsafe { idt::try_call_u64(helper_rdmsr, msr as u64, 0, 0, 0) }.map_err(|f| f.format_short())
}

pub fn safe_wrmsr(msr: u32, val: u64) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_wrmsr, msr as u64, val, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_io_in(port: u16, width: u8) -> Result<u32, String> {
    unsafe { idt::try_call_u64(helper_io_in, port as u64, width as u64, 0, 0) }
        .map(|v| v as u32)
        .map_err(|f| f.format_short())
}

pub fn safe_io_out(port: u16, width: u8, val: u32) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_io_out, port as u64, width as u64, val as u64, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}
