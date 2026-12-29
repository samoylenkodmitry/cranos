use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::vtx_ept::{
    EFER_LMA, EptMemoryType, EptPageSize, EptPermissions, EptSpan, EptViolationInfo, VmcsField,
};

use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{InveptKind, invept, vmread};
use super::super::mmio_bus::ParallelOvmfBspMmioBus;
use super::types::BaseBootCtx;

fn remap_bochs_fb_after_mmio(ctx: &BaseBootCtx<'_>, dev: &mut VtxOvmfDevices) {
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

pub(super) fn handle_ept_violation(
    ctx: &BaseBootCtx<'_>,
    vcpu: &mut ParallelSmpCoreVcpu,
    dev: &mut VtxOvmfDevices,
    qual: u64,
    guest_rip: u64,
    timing: (u64, u64),
) -> Result<u64, String> {
    let (now_ns, now_tsc) = timing;
    let info = EptViolationInfo::from_qualification(qual);
    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
    if info.execute {
        return Err(format!(
            "Phase 18 BSP EPT exec fault gpa={gpa:#x} rip={guest_rip:#x}"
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
    let mem_view = ctx.guest_mem(dev.bochs_fb_gpa);
    let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip) else {
        return Err(format!(
            "Phase 18 BSP insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
        ));
    };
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
        let mut bus = ParallelOvmfBspMmioBus {
            mem: mem_view,
            dev,
            coord: ctx.coord,
            cr0,
            cr3,
            cr4,
            efer,
            now_ns,
            now_tsc,
            pci_bar_changed: false,
        };
        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
        (ilen, bus.pci_bar_changed)
    };
    vcpu.array_to_gprs(&gprs);
    if pci_changed {
        remap_bochs_fb_after_mmio(ctx, dev);
    }
    let Some(ilen) = ilen_opt else {
        return Err(format!(
            "Phase 18 BSP unsupported MMIO {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x}",
            code[0], code[1]
        ));
    };
    Ok(guest_rip.wrapping_add(ilen))
}
