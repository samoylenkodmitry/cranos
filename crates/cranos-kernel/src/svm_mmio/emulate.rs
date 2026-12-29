use crate::svm::GuestRegs;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::Access;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    MmioInsnKind, decode_mmio_insn, mmio_extract_subword, mmio_shift_subword,
};
use cranos_runtime::pci_passthrough::AccessWidth;

use super::bus::MmioBus;

pub unsafe fn translate_gva(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::any_gpa(mem, cr3, gva) }
}

/// The returned GPA can belong to a shared aperture. Only the current
/// guest's NPT and a live grant can authorize an actual read.
pub unsafe fn user_read_gpa(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::user_gpa(mem, cr3, gva, Access::Read) }.ok()
}

/// Translates a writable user virtual address (`Present | Writable | User`) to its guest GPA.
pub unsafe fn user_write_gpa(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { cranos_runtime::guest_user::user_gpa(mem, cr3, gva, Access::Write) }.ok()
}

// Guest packet buffers must occupy one resident, writable user page. A
// single vCPU owns the page tables until the next VMRUN. No mapping lives
// across a scheduling point.
pub unsafe fn packet_page(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    if gva & 4095 != 0 {
        return None;
    }
    let gpa = unsafe { user_write_gpa(mem, cr3, gva)? };
    mem.layout().gpa_to_offset(gpa, 4096)?;
    Some(gpa)
}

unsafe fn fetch_guest_insn(mem: &GuestMemTable, cr3: u64, rip: u64) -> Option<[u8; 15]> {
    let mut buf = [0u8; 15];
    let mut copied = 0usize;
    while copied < 15 {
        let va = rip.wrapping_add(copied as u64);
        let Some(gpa) = (unsafe { translate_gva(mem, cr3, va) }) else {
            if copied > 0 {
                break;
            }
            return None;
        };
        let page_rem = (4096 - (va & 0xFFF) as usize).min(15 - copied);
        if !unsafe { mem.read_bytes(gpa, &mut buf[copied..copied + page_rem]) } {
            if copied > 0 {
                break;
            }
            return None;
        }
        copied += page_rem;
    }
    Some(buf)
}

fn read_gpr(idx: u8, rax: u64, r: &GuestRegs) -> u64 {
    match idx & 15 {
        0 => rax,
        1 => r.rcx,
        2 => r.rdx,
        3 => r.rbx,
        5 => r.rbp,
        6 => r.rsi,
        7 => r.rdi,
        8 => r.r8,
        9 => r.r9,
        10 => r.r10,
        11 => r.r11,
        12 => r.r12,
        13 => r.r13,
        14 => r.r14,
        15 => r.r15,
        _ => 0,
    }
}

fn write_gpr(idx: u8, width: u8, val: u64, rax: &mut u64, r: &mut GuestRegs) {
    let slot = match idx & 15 {
        0 => rax,
        1 => &mut r.rcx,
        2 => &mut r.rdx,
        3 => &mut r.rbx,
        5 => &mut r.rbp,
        6 => &mut r.rsi,
        7 => &mut r.rdi,
        8 => &mut r.r8,
        9 => &mut r.r9,
        10 => &mut r.r10,
        11 => &mut r.r11,
        12 => &mut r.r12,
        13 => &mut r.r13,
        14 => &mut r.r14,
        15 => &mut r.r15,
        _ => return,
    };
    *slot = match width {
        1 => (*slot & !0xFF) | (val & 0xFF),
        2 => (*slot & !0xFFFF) | (val & 0xFFFF),
        4 => val & 0xFFFF_FFFF,
        _ => val,
    };
}

/// Single MMIO trap operation dispatched by [`emulate_npf_access`].
pub enum MmioOp {
    Read(u64, AccessWidth),
    Write(u64, AccessWidth, u32),
}

/// Guest fault location and VMCB address passed to [`emulate_npf_access`].
#[derive(Clone, Copy)]
pub struct NpfInsnSite {
    pub vmcb: u64,
    pub cr3: u64,
    pub rip: u64,
    pub gpa: u64,
}

/// Decodes and emulates a trapped 64-bit guest MMIO instruction at `site.rip` targeting `site.gpa`
/// against a caller-supplied [`MmioOp`] handler (used for virtual PCIe ECAM and MSI-X traps).
/// Supports 8/16/32-bit transfers and 64-bit `REX.W` loads/stores (split into two 32-bit accesses).
pub unsafe fn emulate_npf_access(
    mem: &GuestMemTable,
    site: NpfInsnSite,
    rax: &mut u64,
    regs: &mut GuestRegs,
    mut handler: impl FnMut(MmioOp) -> Option<u32>,
) -> Option<u64> {
    let insn = unsafe { crate::svm::read_vmcb_decode_assist_insn(site.vmcb) }
        .and_then(|(buf, len)| decode_mmio_insn(&buf).filter(|d| usize::from(d.len) <= len))
        .or_else(|| {
            let code = unsafe { fetch_guest_insn(mem, site.cr3, site.rip)? };
            decode_mmio_insn(&code)
        })?;
    let gpa = site.gpa;
    match insn.kind {
        MmioInsnKind::Load {
            reg,
            access_width,
            gpr_width,
        } => {
            let v = handler(MmioOp::Read(gpa, access_width))?;
            write_gpr(reg, gpr_width, u64::from(v), rax, regs);
        }
        MmioInsnKind::LoadQword { reg } => {
            let lo = u64::from(handler(MmioOp::Read(gpa, AccessWidth::Dword))?);
            let hi = u64::from(handler(MmioOp::Read(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
            ))?);
            write_gpr(reg, 8, (hi << 32) | lo, rax, regs);
        }
        MmioInsnKind::StoreReg { reg, width } => {
            let raw = read_gpr(reg, *rax, regs);
            let v = match width {
                AccessWidth::Byte => (raw & 0xFF) as u32,
                AccessWidth::Word => (raw & 0xFFFF) as u32,
                AccessWidth::Dword => raw as u32,
            };
            handler(MmioOp::Write(gpa, width, v))?;
        }
        MmioInsnKind::StoreRegQword { reg } => {
            let v = read_gpr(reg, *rax, regs);
            handler(MmioOp::Write(gpa, AccessWidth::Dword, v as u32))?;
            handler(MmioOp::Write(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
                (v >> 32) as u32,
            ))?;
        }
        MmioInsnKind::StoreImm { width, val } => {
            handler(MmioOp::Write(gpa, width, val))?;
        }
        MmioInsnKind::StoreImmQword { val } => {
            handler(MmioOp::Write(gpa, AccessWidth::Dword, val as u32))?;
            handler(MmioOp::Write(
                gpa.checked_add(4)?,
                AccessWidth::Dword,
                (val >> 32) as u32,
            ))?;
        }
    }
    Some(u64::from(insn.len))
}

/// Emulates a trapped 64-bit guest MMIO instruction, invoking `ensure_ram(gpa, len)` before
/// host DMA reads/writes into demand-paged guest RAM so lazy NPF zeroing never clobbers DMA.
/// The callback reports whether the range is private and writable. `false` leaves a request in its queue. The caller then
/// runs the instruction again when the guest has memory.
pub unsafe fn emulate_npf_with_ram(
    bus: &mut MmioBus<'_>,
    mem: &GuestMemTable,
    site: NpfInsnSite,
    rax: &mut u64,
    regs: &mut GuestRegs,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> Option<u64> {
    if !MmioBus::handles(site.gpa) {
        return None;
    }
    unsafe {
        emulate_npf_access(mem, site, rax, regs, |op| match op {
            MmioOp::Read(addr, width) => {
                if !MmioBus::handles(addr) {
                    return None;
                }
                let raw32 = bus.read32(addr & !3);
                Some(mmio_extract_subword(raw32, addr, width))
            }
            MmioOp::Write(addr, width, val) => {
                if !MmioBus::handles(addr) {
                    return None;
                }
                let shifted = mmio_shift_subword(val, addr, width);
                bus.write32(addr & !3, shifted, mem, ensure_ram);
                Some(0)
            }
        })
    }
}
