//! Guest MMIO trap decoding (`VMEXIT_NPF = 0x400`) for AMD `SVM` micro-VMs.
//!
//! Provides a bounds-checked 4-level x86-64 guest page-table walker, minimal xAPIC,
//! I/O APIC, and AMD FCH PM stubs, and a VirtIO 1.2 `virtio-mmio` v2 register block
//! mapped at GPA `0xD000_0000` (device ID 3 = console, vendor `"CRAN"`).

use crate::svm::GuestRegs;

pub const VIRTIO_MMIO_BASE: u64 = 0xD000_0000;
const VIRTIO_MMIO_END: u64 = VIRTIO_MMIO_BASE + 0x200;
const IOAPIC_BASE: u64 = 0xFEC0_0000;
const IOAPIC_END: u64 = IOAPIC_BASE + 0x1000;
const FCH_PM_BASE: u64 = 0xFED8_0000;
const FCH_PM_END: u64 = FCH_PM_BASE + 0x1000;
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = LAPIC_BASE + 0x1000;

pub struct MmioBus {
    lapic_tpr: u32,
    lapic_svr: u32,
    lapic_lvt: [u32; 6],
    vio_dev_feat_sel: u32,
    vio_drv_feat_sel: u32,
    vio_drv_feat: [u32; 2],
    vio_queue_sel: u32,
    vio_queue_num: u32,
    vio_queue_ready: u32,
    vio_status: u32,
    vio_desc_lo: u32,
    vio_desc_hi: u32,
    vio_drv_lo: u32,
    vio_drv_hi: u32,
    vio_dev_lo: u32,
    vio_dev_hi: u32,
    pub virtio_notifies: u32,
}

impl Default for MmioBus {
    fn default() -> Self {
        Self {
            lapic_tpr: 0,
            lapic_svr: 0x0000_01FF,
            lapic_lvt: [0x0001_0000; 6],
            vio_dev_feat_sel: 0,
            vio_drv_feat_sel: 0,
            vio_drv_feat: [0; 2],
            vio_queue_sel: 0,
            vio_queue_num: 0,
            vio_queue_ready: 0,
            vio_status: 0,
            vio_desc_lo: 0,
            vio_desc_hi: 0,
            vio_drv_lo: 0,
            vio_drv_hi: 0,
            vio_dev_lo: 0,
            vio_dev_hi: 0,
            virtio_notifies: 0,
        }
    }
}

impl MmioBus {
    pub fn handles(gpa: u64) -> bool {
        (VIRTIO_MMIO_BASE..VIRTIO_MMIO_END).contains(&gpa)
            || (IOAPIC_BASE..IOAPIC_END).contains(&gpa)
            || (FCH_PM_BASE..FCH_PM_END).contains(&gpa)
            || (LAPIC_BASE..LAPIC_END).contains(&gpa)
    }

    fn read32(&self, gpa: u64) -> u32 {
        if (VIRTIO_MMIO_BASE..VIRTIO_MMIO_END).contains(&gpa) {
            return match (gpa - VIRTIO_MMIO_BASE) as u32 {
                0x000 => 0x7472_6976, // "virt"
                0x004 => 2,           // VirtIO MMIO v2 (modern)
                0x008 => 3,           // virtio-console
                0x00C => 0x4352_414E, // "CRAN"
                0x010 => u32::from(self.vio_dev_feat_sel == 1), // VIRTIO_F_VERSION_1
                0x034 => if self.vio_queue_sel < 2 { 16 } else { 0 },
                0x044 => self.vio_queue_ready,
                0x060 => 0,
                0x070 => self.vio_status,
                0x0FC => 0,
                _ => 0,
            };
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            return match off {
                0x020 => 0,
                0x030 => 0x0005_0014,
                0x080 => self.lapic_tpr,
                0x0F0 => self.lapic_svr,
                0x320..=0x370 if (off & 0xF) == 0 => self.lapic_lvt[((off - 0x320) >> 4) as usize],
                _ => 0,
            };
        }
        0
    }

    fn write32(&mut self, gpa: u64, val: u32) {
        if (VIRTIO_MMIO_BASE..VIRTIO_MMIO_END).contains(&gpa) {
            match (gpa - VIRTIO_MMIO_BASE) as u32 {
                0x014 => self.vio_dev_feat_sel = val,
                0x020 => {
                    if let Some(slot) = self.vio_drv_feat.get_mut(self.vio_drv_feat_sel as usize) {
                        *slot = val;
                    }
                }
                0x024 => self.vio_drv_feat_sel = val,
                0x030 => self.vio_queue_sel = val,
                0x038 => self.vio_queue_num = val.min(16),
                0x044 => self.vio_queue_ready = val & 1,
                0x050 => self.virtio_notifies = self.virtio_notifies.saturating_add(1),
                0x070 => {
                    if val == 0 {
                        self.vio_status = 0;
                        self.vio_queue_ready = 0;
                    } else {
                        self.vio_status = val;
                    }
                }
                0x080 => self.vio_desc_lo = val,
                0x084 => self.vio_desc_hi = val,
                0x090 => self.vio_drv_lo = val,
                0x094 => self.vio_drv_hi = val,
                0x0A0 => self.vio_dev_lo = val,
                0x0A4 => self.vio_dev_hi = val,
                _ => {}
            }
            return;
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            match off {
                0x080 => self.lapic_tpr = val,
                0x0F0 => self.lapic_svr = val,
                0x320..=0x370 if (off & 0xF) == 0 => self.lapic_lvt[((off - 0x320) >> 4) as usize] = val,
                _ => {}
            }
        }
    }

    pub fn virtio_status(&self) -> u32 {
        self.vio_status
    }
}

unsafe fn read_guest_u64(gbase: u64, ram_bytes: usize, gpa: u64) -> Option<u64> {
    if gpa.checked_add(8)? > ram_bytes as u64 {
        return None;
    }
    Some(unsafe { core::ptr::read_unaligned((gbase + gpa) as *const u64) })
}

unsafe fn translate_gva(gbase: u64, ram_bytes: usize, cr3: u64, gva: u64) -> Option<u64> {
    const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
    let pml4 = cr3 & ADDR_MASK;
    let e4 = unsafe { read_guest_u64(gbase, ram_bytes, pml4 + ((gva >> 39) & 0x1FF) * 8)? };
    if (e4 & 1) == 0 {
        return None;
    }
    let e3 = unsafe { read_guest_u64(gbase, ram_bytes, (e4 & ADDR_MASK) + ((gva >> 30) & 0x1FF) * 8)? };
    if (e3 & 1) == 0 {
        return None;
    }
    if (e3 & (1 << 7)) != 0 {
        return Some((e3 & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
    }
    let e2 = unsafe { read_guest_u64(gbase, ram_bytes, (e3 & ADDR_MASK) + ((gva >> 21) & 0x1FF) * 8)? };
    if (e2 & 1) == 0 {
        return None;
    }
    if (e2 & (1 << 7)) != 0 {
        return Some((e2 & 0x000F_FFFF_FFE0_0000) | (gva & 0x001F_FFFF));
    }
    let e1 = unsafe { read_guest_u64(gbase, ram_bytes, (e2 & ADDR_MASK) + ((gva >> 12) & 0x1FF) * 8)? };
    if (e1 & 1) == 0 {
        return None;
    }
    Some((e1 & ADDR_MASK) | (gva & 0xFFF))
}

unsafe fn fetch_guest_insn(gbase: u64, ram_bytes: usize, cr3: u64, rip: u64) -> Option<[u8; 15]> {
    let mut buf = [0u8; 15];
    for (i, slot) in buf.iter_mut().enumerate() {
        let gpa = unsafe { translate_gva(gbase, ram_bytes, cr3, rip.wrapping_add(i as u64))? };
        if gpa >= ram_bytes as u64 {
            return None;
        }
        *slot = unsafe { core::ptr::read_volatile((gbase + gpa) as *const u8) };
    }
    Some(buf)
}

fn modrm_len(code: &[u8], pos: usize) -> Option<(u8, usize)> {
    let m = *code.get(pos)?;
    let md = m >> 6;
    let reg = (m >> 3) & 7;
    let rm = m & 7;
    let mut len = 1usize;
    if md != 3 && rm == 4 {
        let sib = *code.get(pos + 1)?;
        len += 1;
        if md == 0 && (sib & 7) == 5 {
            len += 4;
        }
    } else if md == 0 && rm == 5 {
        len += 4;
    }
    len += match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (pos + len <= code.len()).then_some((reg, len))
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

/// Emulates a trapped 64-bit guest MMIO instruction at `rip` targeting `gpa`.
/// Returns the decoded instruction byte length to advance guest `RIP`.
pub unsafe fn emulate_npf(
    bus: &mut MmioBus,
    gbase: u64,
    ram_bytes: usize,
    cr3: u64,
    rip: u64,
    gpa: u64,
    rax: &mut u64,
    regs: &mut GuestRegs,
) -> Option<u64> {
    if !MmioBus::handles(gpa) {
        return None;
    }
    let code = unsafe { fetch_guest_insn(gbase, ram_bytes, cr3, rip)? };
    let mut pos = 0usize;
    let mut op16 = false;
    let mut rex = 0u8;
    while pos < 4 {
        match code[pos] {
            0x66 => {
                op16 = true;
                pos += 1;
            }
            0x2E | 0x3E | 0x64 | 0x65 => pos += 1,
            b @ 0x40..=0x4F => {
                rex = b;
                pos += 1;
                break;
            }
            _ => break,
        }
    }
    let rex_r = (rex & 0x04) << 1;
    let op = *code.get(pos)?;
    pos += 1;
    let aligned_gpa = gpa & !3;
    let byte_shift = ((gpa & 3) * 8) as u32;
    let len = match op {
        0x8A => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let v = (bus.read32(aligned_gpa) >> byte_shift) & 0xFF;
            write_gpr(reg | rex_r, 1, v as u64, rax, regs);
            pos + ml
        }
        0x8B => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let width = if op16 { 2 } else { 4 };
            let v = bus.read32(aligned_gpa) >> byte_shift;
            write_gpr(reg | rex_r, width, v as u64, rax, regs);
            pos + ml
        }
        0x88 | 0x89 => {
            let (reg, ml) = modrm_len(&code, pos)?;
            let v = read_gpr(reg | rex_r, *rax, regs) as u32;
            let shifted = if op == 0x88 { (v & 0xFF) << byte_shift } else { v };
            bus.write32(aligned_gpa, shifted);
            pos + ml
        }
        0xC7 => {
            let (_, ml) = modrm_len(&code, pos)?;
            let imm_sz = if op16 { 2 } else { 4 };
            let imm_slice = code.get(pos + ml..pos + ml + imm_sz)?;
            let val = if imm_sz == 2 {
                u16::from_le_bytes([imm_slice[0], imm_slice[1]]) as u32
            } else {
                u32::from_le_bytes([imm_slice[0], imm_slice[1], imm_slice[2], imm_slice[3]])
            };
            bus.write32(aligned_gpa, val);
            pos + ml + imm_sz
        }
        0x0F => {
            let op2 = *code.get(pos)?;
            pos += 1;
            let (reg, ml) = modrm_len(&code, pos)?;
            let mask = match op2 {
                0xB6 => 0xFFu32,
                0xB7 => 0xFFFFu32,
                _ => return None,
            };
            let v = (bus.read32(aligned_gpa) >> byte_shift) & mask;
            write_gpr(reg | rex_r, 4, v as u64, rax, regs);
            pos + ml
        }
        _ => return None,
    };
    Some(len as u64)
}
