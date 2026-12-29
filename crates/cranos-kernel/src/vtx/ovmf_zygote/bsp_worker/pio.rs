use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_IO_SIZE;
use cranos_runtime::vtx_ept::{
    EFER_LMA, EptMemoryType, EptPageSize, EptPermissions, EptSpan, IoAccessSize, IoDirection,
    IoExitInfo, VmcsField,
};
use cranos_runtime::vtx_ovmf_platform::VTX_OVMF_DEBUGCON_PORT;
use cranos_runtime::win_platform::{
    FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, VBE_DISPI_DATA_PORT,
    VBE_DISPI_INDEX_PORT,
};

use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{InveptKind, invept, vmread};
use super::types::BaseBootCtx;

fn handle_pio_out(
    ctx: &BaseBootCtx<'_>,
    dev: &mut VtxOvmfDevices,
    port: u16,
    width: u8,
    val: u32,
    sync_bars: &mut bool,
) {
    let e1000_io = dev.pci.e1000_io_bar();
    if e1000_io != 0 && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port) {
        let mut mv = ctx.guest_mem(dev.bochs_fb_gpa);
        dev.e1000.io_write32(port - e1000_io, val, &mut mv, |_| {});
        dev.apply_e1000_irq();
        return;
    }
    let pm = dev.pci.pmbase();
    let mem_view = ctx.guest_mem(dev.bochs_fb_gpa);
    match port {
        0x03F8 => {
            if (dev.uart_lcr & 0x80) == 0 {
                dev.push_debug_byte(val as u8);
            }
        }
        0x03F9 => {
            if (dev.uart_lcr & 0x80) == 0 {
                dev.uart_ier = val as u8;
            }
        }
        0x03FB => dev.uart_lcr = val as u8,
        0x03FC => dev.uart_mcr = val as u8,
        0x03FF => dev.uart_scr = val as u8,
        p if p == VTX_OVMF_DEBUGCON_PORT => dev.push_debug_byte(val as u8),
        0x0060 => {
            dev.ps2.write_data(val as u8);
            if let Some(gsi) = dev.ps2.take_pending_irq()
                && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
            {
                dev.set_irr(deliv.vector);
            }
        }
        0x0064 => {
            dev.ps2.write_cmd(val as u8);
            if let Some(gsi) = dev.ps2.take_pending_irq()
                && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
            {
                dev.set_irr(deliv.vector);
            }
        }
        0x0070 => dev.cmos.write_index(val as u8),
        0x0071 => dev.cmos.write_data(val as u8),
        0x0CF8 => dev.pci.write_cf8(val),
        0x0CFC..=0x0CFF => {
            dev.pci.write_cfc(port - 0x0CFC, width, val);
            *sync_bars = true;
        }
        p if p == VBE_DISPI_INDEX_PORT => dev.vbe.write_index(val as u16),
        p if p == VBE_DISPI_DATA_PORT => dev.vbe.write_data(val as u16),
        p if p == FW_CFG_SEL_PORT => dev.fw_cfg.write_selector(val as u16),
        p if p == FW_CFG_DMA_HI_PORT => dev.fw_cfg.write_dma_hi(val),
        p if p == FW_CFG_DMA_LO_PORT => {
            dev.fw_cfg.execute_dma(
                val,
                |gpa, dst| mem_view.read_gpa(gpa, dst),
                |gpa, src| mem_view.write_gpa(gpa, src),
            );
        }
        p if (pm..pm.saturating_add(0x40)).contains(&p) => {
            dev.acpi_pm.write_offset(p - pm, val);
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0061..=0x0063
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => dev.legacy.write_port(port, val as u8),
        p if p == ACPI_RESET_PORT => dev.legacy.write_port(p, val as u8),
        _ => {}
    }
}

fn remap_bochs_fb_after_pio(ctx: &BaseBootCtx<'_>, dev: &mut VtxOvmfDevices) {
    let new_fb = dev.pci.bochs_fb_bar();
    let ecam_hit = dev
        .pci
        .pciexbar()
        .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + ctx.fb_bytes > eb);
    if !ecam_hit
        && new_fb != dev.bochs_fb_gpa
        && new_fb != 0
        && new_fb.is_multiple_of(PAGE_2M)
        && dev.fb_frames.len() == ctx.fb_chunks
    {
        let mut ept = ctx.shared_ept.lock();
        for idx in 0..ctx.fb_chunks {
            let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
        }
        for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
            let _ = ept.map_span(EptSpan {
                guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                page_size: EptPageSize::Page2M,
                page_count: 1,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        dev.bochs_fb_gpa = new_fb;
        drop(ept);
        ctx.coord.ept_gen.fetch_add(1, Ordering::SeqCst);
        if ctx.caps.invept_single_context {
            let _ = unsafe { invept(InveptKind::SingleContext, ctx.shared_eptp) };
        }
    }
}

pub(super) fn handle_io_instruction(
    ctx: &BaseBootCtx<'_>,
    vcpu: &mut ParallelSmpCoreVcpu,
    dev: &mut VtxOvmfDevices,
    qual: u64,
    now_ns: u64,
) -> Result<bool, String> {
    let Some(io) = IoExitInfo::from_qualification(qual) else {
        return Err(format!("Phase 18 BSP invalid IO qual={qual:#x}"));
    };
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    let mut advance_rip = true;
    let mut sync_bars = false;

    if io.is_string {
        let mem_view = ctx.guest_mem(dev.bochs_fb_gpa);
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
            let sf = match (instr_info >> 15) & 0x7 {
                0 => VmcsField::GuestEsBase,
                1 => VmcsField::GuestCsBase,
                2 => VmcsField::GuestSsBase,
                4 => VmcsField::GuestFsBase,
                5 => VmcsField::GuestGsBase,
                _ => VmcsField::GuestDsBase,
            };
            unsafe { vmread(sf) }.unwrap_or(0)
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
                if let Some(gpa) =
                    mem_view.translate_gva(cr0, cr3, cr4, efer, seg_base.wrapping_add(idx))
                {
                    let _ = mem_view.write_gpa(gpa, &val.to_le_bytes()[..usize::from(width)]);
                }
                let next_idx = if dir_neg {
                    idx.wrapping_sub(step)
                } else {
                    idx.wrapping_add(step)
                } & addr_mask;
                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
            } else {
                let idx = vcpu.regs.rsi & addr_mask;
                let mut bytes = [0u8; 4];
                if let Some(gpa) =
                    mem_view.translate_gva(cr0, cr3, cr4, efer, seg_base.wrapping_add(idx))
                {
                    let _ = mem_view.read_gpa(gpa, &mut bytes[..usize::from(width)]);
                }
                handle_pio_out(
                    ctx,
                    dev,
                    io.port,
                    width,
                    u32::from_le_bytes(bytes),
                    &mut sync_bars,
                );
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
        handle_pio_out(
            ctx,
            dev,
            io.port,
            width,
            vcpu.regs.rax as u32,
            &mut sync_bars,
        );
    }

    if sync_bars {
        remap_bochs_fb_after_pio(ctx, dev);
    }
    Ok(advance_rip)
}
