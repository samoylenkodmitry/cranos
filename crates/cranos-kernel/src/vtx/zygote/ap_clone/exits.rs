use alloc::format;
use alloc::string::String;

use cranos_runtime::vtx_ept::{EptViolationInfo, VmcallArgs, VmcsField, advance_guest_rip};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, VTX_LZ2_CLONE_BLK_LBA, VTX_LZ2_VMCALL_CLONE_DONE,
    VTX_LZ2_VMCALL_CLONE_IO, VTX_LZ2_VMCALL_CONSOLE_TX, VTX_LZ2_VMCALL_PORTAL_OP,
    VTX_PORTAL_MAX_PATH,
};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn, extract_mmio_store};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxVirtualLapic};

use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{vmread, vmwrite};
use super::ept::CloneDevices;

pub(super) fn handle_ept_violation(
    vcpu: &mut VtxVcpu,
    devs: &mut CloneDevices,
    clone_id: u64,
    qual: u64,
    guest_rip: u64,
) -> Result<(), String> {
    let info = EptViolationInfo::from_qualification(qual);
    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
    if info.is_write_protect() {
        return vcpu
            .handle_ept_cow_fault(gpa)
            .map_err(|e| format!("Clone {clone_id} EPT CoW fault: {e}"));
    }
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let mut insn_buf = [0u8; 15];
    if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
        return Err(format!(
            "Clone {clone_id} failed fetching MMIO insn at rip={guest_rip:#x} gpa={gpa:#x}"
        ));
    }
    let access = decode_mmio_insn(&insn_buf).map_err(|e| {
        format!("Clone {clone_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}")
    })?;
    let width = access.width.bytes() as u8;
    if VtxVirtualLapic::contains_gpa(gpa) {
        let off = gpa - VTX_LAPIC_MMIO_BASE;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let _ = devs.lapic.mmio_write(off, written);
        } else {
            let val = u64::from(devs.lapic.mmio_read(off));
            if let Some(reg) = access.reg {
                let old = vcpu.regs.read_mmio_reg(reg);
                vcpu.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
    } else if devs.bus.handles_mmio(gpa) {
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access);
            devs.bus.mmio_write(gpa, width, written);
        } else {
            let val = devs.bus.mmio_read(gpa, width).unwrap_or(0);
            if let Some(reg) = access.reg {
                let old = vcpu.regs.read_mmio_reg(reg);
                vcpu.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
    } else if devs.blk_mmio.contains_gpa(gpa) {
        let off = gpa - devs.blk_mmio.mmio_base();
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = devs.blk_mmio.mmio_write(off, width, written);
            devs.bus.set_ioapic_irq(devs.blk_mmio.gsi(), eff.irq_level);
        } else {
            let val = u64::from(devs.blk_mmio.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = vcpu.regs.read_mmio_reg(reg);
                vcpu.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
    } else if !access.is_write
        && let Some(reg) = access.reg
    {
        let old = vcpu.regs.read_mmio_reg(reg);
        vcpu.regs
            .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
    }
    let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32) else {
        return Err(format!("Clone {clone_id} invalid MMIO len"));
    };
    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
    Ok(())
}

pub(super) fn handle_vmcall(vcpu: &mut VtxVcpu, devs: &mut CloneDevices) -> Option<VmcallArgs> {
    let args = VmcallArgs::from_regs(vcpu.regs.rax, vcpu.regs.rdi, vcpu.regs.rsi, vcpu.regs.rdx);
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    match args.nr {
        VTX_LZ2_VMCALL_CONSOLE_TX => {
            let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
            let mut buf = [0u8; 256];
            if len > 0 && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut buf[..len]) {
                let cell = core::cell::RefCell::new(vcpu);
                let mut r = |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                let mut w =
                    |g: u64, src: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true);
                let ok = devs
                    .vmod
                    .submit_console_tx_ring(&buf[..len], &mut r, &mut w)
                    .is_some();
                cell.borrow_mut().regs.rax = u64::from(ok);
            } else {
                vcpu.regs.rax = 0;
            }
            None
        }
        VTX_LZ2_VMCALL_PORTAL_OP => {
            let plen = usize::try_from(args.arg1)
                .unwrap_or(0)
                .min(VTX_PORTAL_MAX_PATH);
            let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
            if plen > 0 && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen]) {
                let mut out_buf = [0u8; 64];
                let res = {
                    let cell = core::cell::RefCell::new(&mut *vcpu);
                    let mut r = |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                    let mut w = |g: u64, src: &[u8]| {
                        cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                    };
                    devs.vmod
                        .submit_portal_read_ring(&pbuf[..plen], &mut out_buf, &mut r, &mut w)
                };
                if let Some((st, n, _)) = res {
                    if n > 0
                        && args.arg2 != 0
                        && let Some(out_gpa) = vcpu.translate_guest_gva_to_gpa(guest_cr3, args.arg2)
                    {
                        let _ = vcpu.write_guest_gpa_slice_cow(out_gpa, &out_buf[..n], true);
                    }
                    vcpu.regs.rax = (u64::from(st) << 32) | (n as u64);
                } else {
                    vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                }
            } else {
                vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
            }
            None
        }
        VTX_LZ2_VMCALL_CLONE_IO => {
            let cell = core::cell::RefCell::new(vcpu);
            let mut r = |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
            let mut w =
                |g: u64, src: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true);
            let blk_res = devs.vmod.submit_blk_write_read_ring(
                VTX_LZ2_CLONE_BLK_LBA,
                devs.expected_blk_magic,
                &mut r,
                &mut w,
            );
            let net_res = devs
                .vmod
                .submit_net_echo_ring(devs.expected_net_tag, &mut r, &mut w);
            let gpu_res = devs
                .vmod
                .submit_gpu_frame_ring(1, false, devs.gpu_color, &mut r, &mut w);
            if let (Some((bm, _)), Some((nt, _)), Some((gc, _))) = (blk_res, net_res, gpu_res) {
                devs.blk_magic = bm;
                devs.net_echo_tag = nt;
                devs.gpu_crc32 = gc;
                cell.borrow_mut().regs.rax = 1;
            } else {
                cell.borrow_mut().regs.rax = 0;
            }
            None
        }
        VTX_LZ2_VMCALL_CLONE_DONE => Some(args),
        _ => {
            vcpu.regs.rax = 0;
            None
        }
    }
}
