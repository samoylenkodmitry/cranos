use core::arch::asm;
use core::ptr::write_volatile;

#[inline]
pub(crate) unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub(crate) unsafe fn wrmsr(msr: u32, val: u64) {
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") (val as u32),
            in("edx") ((val >> 32) as u32),
            options(nostack, preserves_flags)
        );
    }
}

#[inline]
pub(crate) unsafe fn wr_u8(base: u64, off: usize, v: u8) {
    unsafe { write_volatile((base as *mut u8).add(off), v) };
}

#[inline]
pub(crate) unsafe fn wr_u16(base: u64, off: usize, v: u16) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u16, v) };
}

#[inline]
pub(crate) unsafe fn wr_u32(base: u64, off: usize, v: u32) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u32, v) };
}

#[inline]
pub(crate) unsafe fn wr_u64(base: u64, off: usize, v: u64) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u64, v) };
}

#[inline]
pub(crate) unsafe fn rd_u8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
pub(crate) unsafe fn rd_u16(base: u64, off: usize) -> u16 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u16) }
}

#[inline]
pub(crate) unsafe fn rd_u32(base: u64, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u32) }
}

#[inline]
pub(crate) unsafe fn rd_u64(base: u64, off: usize) -> u64 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u64) }
}

pub(crate) unsafe fn read_seg(
    vmcb: u64,
    off: usize,
) -> cranos_runtime::vm_snapshot::SegmentSnapshot {
    unsafe {
        cranos_runtime::vm_snapshot::SegmentSnapshot {
            selector: rd_u16(vmcb, off),
            attrib: rd_u16(vmcb, off + 2),
            limit: rd_u32(vmcb, off + 4),
            base: rd_u64(vmcb, off + 8),
        }
    }
}

pub(crate) unsafe fn write_seg(
    vmcb: u64,
    off: usize,
    selector: u16,
    attrib: u16,
    limit: u32,
    base: u64,
) {
    unsafe {
        wr_u16(vmcb, off, selector);
        wr_u16(vmcb, off + 2, attrib);
        wr_u32(vmcb, off + 4, limit);
        wr_u64(vmcb, off + 8, base);
    }
}
