use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::vtx_ept::{EFER_LMA, EptViolationInfo, VmcsField};
use cranos_runtime::win_platform::BOCHS_FB_GPA;

use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::vmread;
use super::super::bsp_worker::BaseBootCtx;
use super::super::mmio_bus::ParallelOvmfApMmioBus;
use super::super::smp_mem::FrameBackedGuestMem;
use super::exits::{ApExitEvent, ApExitOutcome};
use super::loop_run::ApRunState;

pub(super) fn handle_ap_ept_violation(
    ctx: &BaseBootCtx<'_>,
    ap: &mut ParallelSmpCoreVcpu,
    state: &mut ApRunState,
    event: ApExitEvent,
) -> ApExitOutcome {
    let info = EptViolationInfo::from_qualification(event.qual);
    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
    let mem_view = FrameBackedGuestMem {
        frames: ctx.frames,
        ram_chunks: ctx.ram_chunks,
        fb_start: ctx.fb_start,
        fb_chunks: ctx.fb_chunks,
        bochs_fb_gpa: BOCHS_FB_GPA,
        flash_start: ctx.fw_start,
        flash_chunks: ctx.fw_chunks,
        flash_gpa: ctx.flash_gpa,
    };
    if let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, event.guest_rip) {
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
        let mut gprs = ap.gprs_to_array();
        let mut bus = ParallelOvmfApMmioBus {
            mem: mem_view,
            lapic: &mut state.lapic,
            irr: &mut state.irr,
            coord: ctx.coord,
            cr0,
            cr3,
            cr4,
            efer,
            now_tsc: event.now_tsc,
        };
        if let Some(ilen) = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus) {
            ap.array_to_gprs(&gprs);
            return ApExitOutcome {
                advance_rip: false,
                custom_next_rip: Some(event.guest_rip.wrapping_add(ilen)),
            };
        }
    }
    state.halted = true;
    ApExitOutcome {
        advance_rip: false,
        custom_next_rip: None,
    }
}
