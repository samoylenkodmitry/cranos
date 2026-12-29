use alloc::format;
use alloc::string::String;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::vtx_ept::{
    EFER_LMA, EptViolationInfo, IoAccessSize, IoDirection, IoExitInfo, VmcsField,
};

use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::vmread;
use super::super::devices::VtxOvmfDevices;
use super::super::mmio_bus::VtxOvmfMmioBus;

pub(super) struct IoStep {
    pub(super) port: u16,
    pub(super) advance_rip: bool,
}

pub(super) struct EptExitInput {
    pub(super) qual: u64,
    pub(super) guest_rip: u64,
    pub(super) exits: u32,
    pub(super) now_ns: u64,
    pub(super) now_tsc: u64,
}

pub(super) struct MmioStep {
    pub(super) gpa: u64,
    pub(super) next_rip: u64,
}

pub(super) fn handle_io_instruction(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    qual: u64,
    guest_rip: u64,
    now_ns: u64,
) -> Result<IoStep, String> {
    let Some(io) = IoExitInfo::from_qualification(qual) else {
        return Err(format!("OVMF invalid IO qual={qual:#x} rip={guest_rip:#x}"));
    };
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    let mut advance_rip = true;
    if io.is_string {
        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
        let instr_info = unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
        let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
            0 => 0xFFFF,
            1 => 0xFFFF_FFFF,
            _ => u64::MAX,
        };
        let seg_base = if (efer & EFER_LMA) != 0 {
            0
        } else if io.direction == IoDirection::In {
            unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
        } else {
            let seg_field = match (instr_info >> 15) & 0x7 {
                0 => VmcsField::GuestEsBase,
                1 => VmcsField::GuestCsBase,
                2 => VmcsField::GuestSsBase,
                4 => VmcsField::GuestFsBase,
                5 => VmcsField::GuestGsBase,
                _ => VmcsField::GuestDsBase,
            };
            unsafe { vmread(seg_field) }.unwrap_or(0)
        };
        let dir_neg = (rflags & (1 << 10)) != 0;
        let step = u64::from(width);
        let mut rem = if io.is_rep {
            vcpu.regs.rcx & addr_mask
        } else {
            1
        };
        let count = rem.min(4096);
        for _ in 0..count {
            if io.direction == IoDirection::In {
                let val = dev.pio_read(io.port, width, now_ns);
                let idx = vcpu.regs.rdi & addr_mask;
                let gva = seg_base.wrapping_add(idx);
                if let Some(gpa) = vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva) {
                    let bytes = &val.to_le_bytes()[..usize::from(width)];
                    let _ = vcpu.write_guest_gpa_slice(gpa, bytes);
                }
                let next_idx = if dir_neg {
                    idx.wrapping_sub(step)
                } else {
                    idx.wrapping_add(step)
                } & addr_mask;
                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
            } else {
                let idx = vcpu.regs.rsi & addr_mask;
                let gva = seg_base.wrapping_add(idx);
                let mut bytes = [0u8; 4];
                if let Some(gpa) = vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva) {
                    let _ = vcpu.read_guest_gpa_slice(gpa, &mut bytes[..usize::from(width)]);
                }
                let val = u32::from_le_bytes(bytes);
                dev.pio_write(io.port, width, val, vcpu);
                let next_idx = if dir_neg {
                    idx.wrapping_sub(step)
                } else {
                    idx.wrapping_add(step)
                } & addr_mask;
                vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
            }
            if io.is_rep {
                rem = rem.saturating_sub(1);
                vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
            }
        }
        if io.is_rep && rem > 0 {
            advance_rip = false;
        }
    } else if io.direction == IoDirection::In {
        let val = dev.pio_read(io.port, width, now_ns);
        vcpu.regs.rax = match io.size {
            IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
            IoAccessSize::Word2 => (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF),
            IoAccessSize::Dword4 => u64::from(val),
        };
    } else {
        let val = vcpu.regs.rax as u32;
        dev.pio_write(io.port, width, val, vcpu);
    }
    Ok(IoStep {
        port: io.port,
        advance_rip,
    })
}

pub(super) fn handle_ept_violation(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    input: EptExitInput,
) -> Result<MmioStep, String> {
    let info = EptViolationInfo::from_qualification(input.qual);
    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
    if info.execute {
        return Err(format!(
            "OVMF EPT exec fault gpa={gpa:#x} rip={:#x} exits={}",
            input.guest_rip, input.exits
        ));
    }
    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
    let code = vcpu
        .fetch_any_mode_insn(cr0, cr3, cr4, efer, cs_base, input.guest_rip)
        .ok_or_else(|| {
            format!(
                "OVMF insn fetch failed rip={:#x} cs={cs_base:#x} gpa={gpa:#x}",
                input.guest_rip
            )
        })?;
    let mmio_ctx = UefiMmioContext {
        long_mode,
        cs_default_32,
        gpa,
        is_write: info.write,
        rflags,
        cs_base,
        ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
        es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
        ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
        fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
        gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
    };
    let mut gprs = vcpu.gprs_to_array();
    let (ilen_opt, pci_changed) = {
        let mut bus = VtxOvmfMmioBus {
            vcpu,
            dev,
            cr0,
            cr3,
            cr4,
            efer,
            now_ns: input.now_ns,
            now_tsc: input.now_tsc,
            pci_bar_changed: false,
        };
        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
        (ilen, bus.pci_bar_changed)
    };
    vcpu.array_to_gprs(&gprs);
    if pci_changed {
        dev.sync_pci_device_bars(vcpu);
    }
    let ilen = ilen_opt.ok_or_else(|| {
        format!(
            "OVMF unsupported MMIO insn {:02x} {:02x} {:02x} {:02x} rip={:#x} gpa={gpa:#x} (LM={long_mode}, D32={cs_default_32})",
            code[0], code[1], code[2], code[3], input.guest_rip
        )
    })?;
    Ok(MmioStep {
        gpa,
        next_rip: input.guest_rip.wrapping_add(ilen),
    })
}
