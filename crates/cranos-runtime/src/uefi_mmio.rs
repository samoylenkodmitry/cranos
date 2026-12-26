//! Mode-aware x86 (16-bit Real / 32-bit Protected / 64-bit Long) MMIO trap instruction emulator
//! for OVMF UEFI and Windows 11 AMD SVM guests.
//!
//! Covers scalar register/immediate transfers (`MOV`, `MOVZX`, `MOVSX`, `MOV moffs`), read-modify-
//! write ALU flags (`OR`/`AND`/`XOR`), and string MMIO instructions (`STOS`, `LODS`, and `MOVS`
//! with optional `REP`, used by OVMF `SetMem` and Windows WDK `READ_REGISTER_BUFFER_*` /
//! `WRITE_REGISTER_BUFFER_*` such as `USBXHCI.SYS` reading xHCI Extended Capabilities via
//! `F3 A5` `REP MOVSD`).

use crate::pci_passthrough::AccessWidth;

/// Maximum string-MMIO iterations executed per VMEXIT before returning `Some(0)` so long `REP`
/// loops stay interruptible and yield cooperatively to CranOS desktop/network/VR loops.
pub const MAX_REP_MMIO_CHUNK: u64 = 1024;

/// Single MMIO register read or write emitted by [`emulate_uefi_mmio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UefiMmioOp {
    Read(u64, AccessWidth),
    Write(u64, AccessWidth, u32),
    Read64(u64),
    Write64(u64, u64),
}

/// Guest execution mode, faulting physical address, flags, and segment bases for an `#NPF` trap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UefiMmioContext {
    pub long_mode: bool,
    pub cs_default_32: bool,
    pub gpa: u64,
    pub is_write: bool,
    pub rflags: u64,
    pub cs_base: u64,
    pub ds_base: u64,
    pub es_base: u64,
    pub ss_base: u64,
    pub fs_base: u64,
    pub gs_base: u64,
}

/// Host MMIO & guest RAM bridge used by [`emulate_uefi_mmio`].
pub trait UefiMmioBus {
    /// Performs one MMIO register read or write at physical address `op`.
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64>;

    /// Translates a guest linear address (`gva`) into a guest physical address (`gpa`).
    fn translate_gva(&self, gva: u64) -> Option<u64>;

    /// Reads `dst.len()` bytes from guest RAM starting at linear address `gva`, handling 4 KiB
    /// page boundaries and demand-allocated sparse RAM frames.
    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool;

    /// Checks whether the entire guest RAM range `[gva, gva + len)` is backed by mapped guest
    /// virtual and physical RAM pages without performing any side effects or partial writes.
    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool;

    /// Writes `src` into guest RAM starting at linear address `gva`, handling 4 KiB page
    /// boundaries and demand-allocated sparse RAM frames atomically across split pages.
    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool;
}

fn modrm_len_mode(code: &[u8], pos: usize, addr16: bool) -> Option<(u8, usize)> {
    let m = *code.get(pos)?;
    let md = m >> 6;
    let reg = (m >> 3) & 7;
    let rm = m & 7;
    let mut len = 1usize;
    if addr16 {
        if md == 0 && rm == 6 {
            len += 2;
        } else if md == 1 {
            len += 1;
        } else if md == 2 {
            len += 2;
        }
    } else {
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
    }
    (pos + len <= code.len()).then_some((reg, len))
}

#[inline]
fn write_gpr(regs: &mut [u64; 16], idx: u8, width: u8, val: u64) {
    let slot = &mut regs[usize::from(idx & 15)];
    *slot = match width {
        1 => (*slot & !0xFF) | (val & 0xFF),
        2 => (*slot & !0xFFFF) | (val & 0xFFFF),
        4 => val & 0xFFFF_FFFF,
        _ => val,
    };
}

#[inline]
fn read_addr_reg(val: u64, addr_width: u8) -> u64 {
    match addr_width {
        2 => val & 0xFFFF,
        4 => val & 0xFFFF_FFFF,
        _ => val,
    }
}

#[inline]
fn step_addr_reg(slot: &mut u64, step: u64, dir_neg: bool, addr_width: u8) {
    *slot = match addr_width {
        2 => {
            let low = if dir_neg {
                (*slot as u16).wrapping_sub(step as u16)
            } else {
                (*slot as u16).wrapping_add(step as u16)
            };
            (*slot & !0xFFFF) | u64::from(low)
        }
        4 => {
            let low = if dir_neg {
                (*slot as u32).wrapping_sub(step as u32)
            } else {
                (*slot as u32).wrapping_add(step as u32)
            };
            u64::from(low)
        }
        _ => {
            if dir_neg {
                slot.wrapping_sub(step)
            } else {
                slot.wrapping_add(step)
            }
        }
    };
}

#[inline]
fn dec_rep_count(rcx: &mut u64, addr_width: u8) {
    step_addr_reg(rcx, 1, true, addr_width);
}

const UNSET_PAGE: u64 = 1;

#[inline]
fn rep_mmio_gpa<B: UefiMmioBus>(
    bus: &B,
    iter: u64,
    linear: u64,
    initial_gpa: u64,
    cached_va_page: &mut u64,
    cached_pa_page: &mut u64,
) -> Option<u64> {
    if iter == 0 {
        if (linear & 0xFFF) == (initial_gpa & 0xFFF) {
            *cached_va_page = linear & !0xFFF;
            *cached_pa_page = initial_gpa & !0xFFF;
        }
        return Some(initial_gpa);
    }
    let va_page = linear & !0xFFF;
    if va_page == *cached_va_page {
        return Some(*cached_pa_page | (linear & 0xFFF));
    }
    let pa = bus.translate_gva(linear)?;
    if (linear & 0xFFF) == (pa & 0xFFF) {
        *cached_va_page = va_page;
        *cached_pa_page = pa & !0xFFF;
    } else {
        *cached_va_page = UNSET_PAGE;
    }
    Some(pa)
}

#[inline]
fn step_rep_addr<const LONG_ADDR: bool>(
    slot: &mut u64,
    step: u64,
    signed_step: u64,
    dir_neg: bool,
    addr_width: u8,
) {
    if LONG_ADDR {
        *slot = slot.wrapping_add(signed_step);
    } else {
        step_addr_reg(slot, step, dir_neg, addr_width);
    }
}

#[inline]
fn dec_rep<const LONG_ADDR: bool>(rcx: &mut u64, addr_width: u8) {
    if LONG_ADDR {
        *rcx = rcx.wrapping_sub(1);
    } else {
        dec_rep_count(rcx, addr_width);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rep_movs<B: UefiMmioBus, const IS_WRITE: bool, const LONG_ADDR: bool>(
    bus: &mut B,
    ctx: &UefiMmioContext,
    regs: &mut [u64; 16],
    rep: bool,
    addr_width: u8,
    step: u8,
    seg_override: Option<u8>,
    op_len: usize,
) -> Option<u64> {
    let total = if rep {
        if LONG_ADDR {
            regs[1]
        } else {
            read_addr_reg(regs[1], addr_width)
        }
    } else {
        1
    };
    if total == 0 {
        return Some(op_len as u64);
    }
    let chunk = total.min(MAX_REP_MMIO_CHUNK);
    let dir_neg = (ctx.rflags & (1 << 10)) != 0;
    let step_u64 = u64::from(step);
    let signed_step = if dir_neg {
        step_u64.wrapping_neg()
    } else {
        step_u64
    };
    let step_len = usize::from(step);
    let src_base = resolve_src_seg_base(ctx, seg_override);
    let dst_base = resolve_es_base(ctx);
    let mut rcx = regs[1];
    let mut rsi = regs[6];
    let mut rdi = regs[7];
    let mut cached_va_page = UNSET_PAGE;
    let mut cached_pa_page = 0u64;
    let mut done = 0u64;
    let mut completed = true;

    for i in 0..chunk {
        let src_off = if LONG_ADDR {
            rsi
        } else {
            read_addr_reg(rsi, addr_width)
        };
        let dst_off = if LONG_ADDR {
            rdi
        } else {
            read_addr_reg(rdi, addr_width)
        };
        let src_linear = src_base.wrapping_add(src_off);
        let dst_linear = dst_base.wrapping_add(dst_off);
        if !IS_WRITE {
            let Some(mmio_gpa) = rep_mmio_gpa(
                bus,
                i,
                src_linear,
                ctx.gpa,
                &mut cached_va_page,
                &mut cached_pa_page,
            ) else {
                completed = false;
                break;
            };
            if !bus.can_write_ram_linear(dst_linear, step_len) {
                completed = false;
                break;
            }
            let Some(val) = read_mmio_step(bus, mmio_gpa, step) else {
                completed = false;
                break;
            };
            let raw = val.to_le_bytes();
            if !bus.write_ram_linear(dst_linear, &raw[..step_len]) {
                completed = false;
                break;
            }
        } else {
            let Some(mmio_gpa) = rep_mmio_gpa(
                bus,
                i,
                dst_linear,
                ctx.gpa,
                &mut cached_va_page,
                &mut cached_pa_page,
            ) else {
                completed = false;
                break;
            };
            let mut raw = [0u8; 8];
            if !bus.read_ram_linear(src_linear, &mut raw[..step_len]) {
                completed = false;
                break;
            }
            let val = u64::from_le_bytes(raw);
            if write_mmio_step(bus, mmio_gpa, step, val).is_none() {
                completed = false;
                break;
            }
        }
        step_rep_addr::<LONG_ADDR>(&mut rsi, step_u64, signed_step, dir_neg, addr_width);
        step_rep_addr::<LONG_ADDR>(&mut rdi, step_u64, signed_step, dir_neg, addr_width);
        if rep {
            dec_rep::<LONG_ADDR>(&mut rcx, addr_width);
        }
        done += 1;
    }
    regs[1] = rcx;
    regs[6] = rsi;
    regs[7] = rdi;
    if !completed {
        return (done > 0).then_some(0);
    }
    let rem = if LONG_ADDR {
        rcx
    } else {
        read_addr_reg(rcx, addr_width)
    };
    if rep && rem != 0 {
        return Some(0);
    }
    Some(op_len as u64)
}

#[inline]
fn read_mmio_step<B: UefiMmioBus>(bus: &mut B, gpa: u64, step: u8) -> Option<u64> {
    match step {
        1 => bus.mmio(UefiMmioOp::Read(gpa, AccessWidth::Byte)),
        2 => bus.mmio(UefiMmioOp::Read(gpa, AccessWidth::Word)),
        8 => bus.mmio(UefiMmioOp::Read64(gpa)),
        _ => bus.mmio(UefiMmioOp::Read(gpa, AccessWidth::Dword)),
    }
}

#[inline]
fn write_mmio_step<B: UefiMmioBus>(bus: &mut B, gpa: u64, step: u8, val: u64) -> Option<u64> {
    match step {
        1 => bus.mmio(UefiMmioOp::Write(
            gpa,
            AccessWidth::Byte,
            (val & 0xFF) as u32,
        )),
        2 => bus.mmio(UefiMmioOp::Write(
            gpa,
            AccessWidth::Word,
            (val & 0xFFFF) as u32,
        )),
        8 => bus.mmio(UefiMmioOp::Write64(gpa, val)),
        _ => bus.mmio(UefiMmioOp::Write(gpa, AccessWidth::Dword, val as u32)),
    }
}

fn resolve_src_seg_base(ctx: &UefiMmioContext, seg_override: Option<u8>) -> u64 {
    if ctx.long_mode {
        match seg_override {
            Some(0x64) => ctx.fs_base,
            Some(0x65) => ctx.gs_base,
            _ => 0,
        }
    } else {
        match seg_override {
            Some(0x26) => ctx.es_base,
            Some(0x2E) => ctx.cs_base,
            Some(0x36) => ctx.ss_base,
            Some(0x64) => ctx.fs_base,
            Some(0x65) => ctx.gs_base,
            _ => ctx.ds_base,
        }
    }
}

fn resolve_es_base(ctx: &UefiMmioContext) -> u64 {
    if ctx.long_mode { 0 } else { ctx.es_base }
}

/// Emulates a single x86 MMIO trap instruction on `regs` (`[RAX, RCX, RDX, RBX, RSP, RBP, RSI,
/// RDI, R8..R15]`).
///
/// Returns:
/// - `Some(len)` (`len > 0`): instruction completed; advance `RIP` by `len`.
/// - `Some(0)`: `REP` string instruction completed a bounded chunk (or stopped before an unmapped
///   page boundary) with `RSI`/`RDI`/`RCX` updated; re-enter guest at the same `RIP`.
/// - `None`: unsupported opcode or fatal fault on the very first access.
pub fn emulate_uefi_mmio<B: UefiMmioBus>(
    code: &[u8; 15],
    ctx: &UefiMmioContext,
    regs: &mut [u64; 16],
    bus: &mut B,
) -> Option<u64> {
    let mut pos = 0usize;
    let mut op_override = false;
    let mut addr_override = false;
    let mut rep = false;
    let mut seg_override: Option<u8> = None;
    let mut rex = 0u8;
    while pos < 6 {
        match code[pos] {
            0x66 => {
                op_override = true;
                pos += 1;
            }
            0x67 => {
                addr_override = true;
                pos += 1;
            }
            0xF3 => {
                rep = true;
                pos += 1;
            }
            seg @ (0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65) => {
                seg_override = Some(seg);
                pos += 1;
            }
            0xF0 | 0xF2 => pos += 1,
            b @ 0x40..=0x4F if ctx.long_mode => {
                rex = b;
                pos += 1;
                break;
            }
            _ => break,
        }
    }
    let rex_r = (rex & 0x04) << 1;
    let rex_w = ctx.long_mode && (rex & 0x08) != 0;
    let addr16 = !ctx.long_mode && (ctx.cs_default_32 == addr_override);
    let addr_width: u8 = if ctx.long_mode {
        if addr_override { 4 } else { 8 }
    } else if addr16 {
        2
    } else {
        4
    };
    let op_bytes: u8 = if rex_w {
        8
    } else if ctx.long_mode || ctx.cs_default_32 {
        if op_override { 2 } else { 4 }
    } else if op_override {
        4
    } else {
        2
    };

    let op = *code.get(pos)?;
    pos += 1;
    let len = match op {
        0x8A => {
            let (reg, ml) = modrm_len_mode(code, pos, addr16)?;
            let v = bus.mmio(UefiMmioOp::Read(ctx.gpa, AccessWidth::Byte))?;
            write_gpr(regs, reg | rex_r, 1, v);
            pos + ml
        }
        0x8B => {
            let (reg, ml) = modrm_len_mode(code, pos, addr16)?;
            let v = read_mmio_step(bus, ctx.gpa, op_bytes)?;
            write_gpr(regs, reg | rex_r, op_bytes, v);
            pos + ml
        }
        0x88 => {
            let (reg, ml) = modrm_len_mode(code, pos, addr16)?;
            let v = (regs[usize::from((reg | rex_r) & 15)] & 0xFF) as u32;
            bus.mmio(UefiMmioOp::Write(ctx.gpa, AccessWidth::Byte, v))?;
            pos + ml
        }
        0x89 => {
            let (reg, ml) = modrm_len_mode(code, pos, addr16)?;
            let v = regs[usize::from((reg | rex_r) & 15)];
            write_mmio_step(bus, ctx.gpa, op_bytes, v)?;
            pos + ml
        }
        0xA0 => {
            let moffs_len = usize::from(addr_width);
            let v = bus.mmio(UefiMmioOp::Read(ctx.gpa, AccessWidth::Byte))?;
            write_gpr(regs, 0, 1, v);
            pos + moffs_len
        }
        0xA1 => {
            let moffs_len = usize::from(addr_width);
            let v = read_mmio_step(bus, ctx.gpa, op_bytes)?;
            write_gpr(regs, 0, op_bytes, v);
            pos + moffs_len
        }
        0xA2 => {
            let moffs_len = usize::from(addr_width);
            bus.mmio(UefiMmioOp::Write(
                ctx.gpa,
                AccessWidth::Byte,
                (regs[0] & 0xFF) as u32,
            ))?;
            pos + moffs_len
        }
        0xA3 => {
            let moffs_len = usize::from(addr_width);
            write_mmio_step(bus, ctx.gpa, op_bytes, regs[0])?;
            pos + moffs_len
        }
        0xA4 | 0xA5 => {
            // MOVSB / MOVSW / MOVSD / MOVSQ (used by Windows WDK READ_REGISTER_BUFFER_* and
            // WRITE_REGISTER_BUFFER_*, e.g. `USBXHCI.SYS` `F3 A5` `REP MOVSD` on xHCI BAR0).
            let step = if op == 0xA4 { 1u8 } else { op_bytes };
            return match (ctx.is_write, addr_width == 8) {
                (false, true) => run_rep_movs::<B, false, true>(
                    bus,
                    ctx,
                    regs,
                    rep,
                    addr_width,
                    step,
                    seg_override,
                    pos,
                ),
                (false, false) => run_rep_movs::<B, false, false>(
                    bus,
                    ctx,
                    regs,
                    rep,
                    addr_width,
                    step,
                    seg_override,
                    pos,
                ),
                (true, true) => run_rep_movs::<B, true, true>(
                    bus,
                    ctx,
                    regs,
                    rep,
                    addr_width,
                    step,
                    seg_override,
                    pos,
                ),
                (true, false) => run_rep_movs::<B, true, false>(
                    bus,
                    ctx,
                    regs,
                    rep,
                    addr_width,
                    step,
                    seg_override,
                    pos,
                ),
            };
        }
        0xAA | 0xAB => {
            // STOSB / STOSW / STOSD / STOSQ (used by OVMF SetMem on MMIO/VGA regions)
            let step = if op == 0xAA { 1u8 } else { op_bytes };
            let total = if rep {
                read_addr_reg(regs[1], addr_width)
            } else {
                1
            };
            if total == 0 {
                return Some(pos as u64);
            }
            let chunk = total.min(MAX_REP_MMIO_CHUNK);
            let dir_neg = (ctx.rflags & (1 << 10)) != 0;
            let dst_base = resolve_es_base(ctx);
            let mut rcx = regs[1];
            let mut rdi = regs[7];
            let mut cached_va_page = UNSET_PAGE;
            let mut cached_pa_page = 0u64;
            let mut done = 0u64;
            let mut completed = true;

            for i in 0..chunk {
                let dst_linear = dst_base.wrapping_add(read_addr_reg(rdi, addr_width));
                let Some(mmio_gpa) = rep_mmio_gpa(
                    bus,
                    i,
                    dst_linear,
                    ctx.gpa,
                    &mut cached_va_page,
                    &mut cached_pa_page,
                ) else {
                    completed = false;
                    break;
                };
                if write_mmio_step(bus, mmio_gpa, step, regs[0]).is_none() {
                    completed = false;
                    break;
                }
                step_addr_reg(&mut rdi, u64::from(step), dir_neg, addr_width);
                if rep {
                    dec_rep_count(&mut rcx, addr_width);
                }
                done += 1;
            }
            regs[1] = rcx;
            regs[7] = rdi;
            if !completed {
                return (done > 0).then_some(0);
            }
            if rep && read_addr_reg(rcx, addr_width) != 0 {
                return Some(0);
            }
            pos
        }
        0xAC | 0xAD => {
            // LODSB / LODSW / LODSD / LODSQ
            let step = if op == 0xAC { 1u8 } else { op_bytes };
            let total = if rep {
                read_addr_reg(regs[1], addr_width)
            } else {
                1
            };
            if total == 0 {
                return Some(pos as u64);
            }
            let chunk = total.min(MAX_REP_MMIO_CHUNK);
            let dir_neg = (ctx.rflags & (1 << 10)) != 0;
            let src_base = resolve_src_seg_base(ctx, seg_override);
            let mut rcx = regs[1];
            let mut rsi = regs[6];
            let mut cached_va_page = UNSET_PAGE;
            let mut cached_pa_page = 0u64;
            let mut done = 0u64;
            let mut completed = true;

            for i in 0..chunk {
                let src_linear = src_base.wrapping_add(read_addr_reg(rsi, addr_width));
                let Some(mmio_gpa) = rep_mmio_gpa(
                    bus,
                    i,
                    src_linear,
                    ctx.gpa,
                    &mut cached_va_page,
                    &mut cached_pa_page,
                ) else {
                    completed = false;
                    break;
                };
                let Some(val) = read_mmio_step(bus, mmio_gpa, step) else {
                    completed = false;
                    break;
                };
                write_gpr(regs, 0, step, val);
                step_addr_reg(&mut rsi, u64::from(step), dir_neg, addr_width);
                if rep {
                    dec_rep_count(&mut rcx, addr_width);
                }
                done += 1;
            }
            regs[1] = rcx;
            regs[6] = rsi;
            if !completed {
                return (done > 0).then_some(0);
            }
            if rep && read_addr_reg(rcx, addr_width) != 0 {
                return Some(0);
            }
            pos
        }
        0xC6 => {
            let (_, ml) = modrm_len_mode(code, pos, addr16)?;
            let val = u32::from(*code.get(pos + ml)?);
            bus.mmio(UefiMmioOp::Write(ctx.gpa, AccessWidth::Byte, val))?;
            pos + ml + 1
        }
        0xC7 => {
            let (_, ml) = modrm_len_mode(code, pos, addr16)?;
            let imm_sz = if op_bytes == 2 { 2 } else { 4 };
            let imm_slice = code.get(pos + ml..pos + ml + imm_sz)?;
            if imm_sz == 2 {
                let val = u32::from(u16::from_le_bytes([imm_slice[0], imm_slice[1]]));
                bus.mmio(UefiMmioOp::Write(ctx.gpa, AccessWidth::Word, val))?;
            } else {
                let val =
                    u32::from_le_bytes([imm_slice[0], imm_slice[1], imm_slice[2], imm_slice[3]]);
                if op_bytes == 8 {
                    let sign_ext = (val as i32 as i64) as u64;
                    bus.mmio(UefiMmioOp::Write64(ctx.gpa, sign_ext))?;
                } else {
                    bus.mmio(UefiMmioOp::Write(ctx.gpa, AccessWidth::Dword, val))?;
                }
            }
            pos + ml + imm_sz
        }
        0x0F => {
            let op2 = *code.get(pos)?;
            pos += 1;
            let (reg, ml) = modrm_len_mode(code, pos, addr16)?;
            let (width, sign_ext) = match op2 {
                0xB6 => (AccessWidth::Byte, false),
                0xB7 => (AccessWidth::Word, false),
                0xBE => (AccessWidth::Byte, true),
                0xBF => (AccessWidth::Word, true),
                _ => return None,
            };
            let v = bus.mmio(UefiMmioOp::Read(ctx.gpa, width))? as u32;
            let val = if sign_ext {
                match width {
                    AccessWidth::Byte => (v as u8 as i8 as i64) as u64,
                    _ => (v as u16 as i16 as i64) as u64,
                }
            } else {
                u64::from(v)
            };
            let dst_w = if op_bytes == 8 {
                8
            } else if op_bytes == 2 {
                2
            } else {
                4
            };
            write_gpr(regs, reg | rex_r, dst_w, val);
            pos + ml
        }
        0x80 | 0x81 | 0x83 => {
            // Simple ALU read-modify-write (OR=1, AND=4, XOR=6) on MMIO flags.
            let (subop, ml) = modrm_len_mode(code, pos, addr16)?;
            let (width, imm_sz) = match op {
                0x80 => (AccessWidth::Byte, 1usize),
                0x83 => (
                    if op_bytes == 2 {
                        AccessWidth::Word
                    } else {
                        AccessWidth::Dword
                    },
                    1usize,
                ),
                _ => {
                    if op_bytes == 2 {
                        (AccessWidth::Word, 2usize)
                    } else {
                        (AccessWidth::Dword, 4usize)
                    }
                }
            };
            let imm_slice = code.get(pos + ml..pos + ml + imm_sz)?;
            let imm = match imm_sz {
                1 => {
                    if op == 0x83 {
                        (imm_slice[0] as i8 as i32) as u32
                    } else {
                        u32::from(imm_slice[0])
                    }
                }
                2 => u32::from(u16::from_le_bytes([imm_slice[0], imm_slice[1]])),
                _ => u32::from_le_bytes([imm_slice[0], imm_slice[1], imm_slice[2], imm_slice[3]]),
            };
            let cur = bus.mmio(UefiMmioOp::Read(ctx.gpa, width))? as u32;
            let next = match subop {
                1 => cur | imm,
                4 => cur & imm,
                6 => cur ^ imm,
                _ => return None,
            };
            bus.mmio(UefiMmioOp::Write(ctx.gpa, width, next))?;
            pos + ml + imm_sz
        }
        _ => return None,
    };
    Some(len as u64)
}
