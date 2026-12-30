use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::{APIC_BASE_EN, VirtualLapic};
use cranos_runtime::vtx_ept::{VmcsField, VmcsGuestState, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxGuestSnapshot,
};
use cranos_runtime::vtx_ovmf_platform::VtxShadowMtrrs;
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;

use crate::{cpu, idt};

use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{
    InveptKind, IrqDisableGuard, VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, invept, vmread, vmwrite, vtx_enter_guest,
};
use super::super::bsp_worker::BaseBootCtx;
use super::exits::{ApExitEvent, handle_ap_vmexit};

pub(in super::super) struct ApOut {
    pub(in super::super) host_apic: u32,
    pub(in super::super) exits: u32,
    pub(in super::super) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(in super::super) lapic_saved: Option<VtxLapicSavedState>,
    pub(in super::super) err: Option<String>,
}

pub(super) struct ApRunState {
    pub(super) lapic: VirtualLapic,
    pub(super) irr: [u64; 4],
    pub(super) apic_base: u64,
    pub(super) mtrrs: VtxShadowMtrrs,
    pub(super) host_ucode_rev: u64,
    pub(super) halted: bool,
}

pub(in super::super) fn run_ap_worker(ctx: &BaseBootCtx<'_>) {
    let BaseBootCtx {
        caps,
        ram_bytes,
        shared_eptp,
        tsc_hz,
        coord,
        ap_res,
        ..
    } = *ctx;
    let host_apic = current_lapic_id();
    let make_err = |msg: String| {
        coord.abort_barrier.store(true, Ordering::Release);
        *ap_res.lock() = Some(ApOut {
            host_apic,
            exits: 0,
            vcpu_snap: None,
            lapic_saved: None,
            err: Some(msg),
        });
    };

    if let Err(err) = ensure_current_core_tss_for_vmx() {
        make_err(err);
        return;
    }
    if let Err(err) = ensure_ap_vmx_feature_control() {
        make_err(err);
        return;
    }
    let mut ap = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize) {
        Ok(v) => v,
        Err(err) => {
            make_err(err);
            return;
        }
    };

    coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if coord.abort_barrier.load(Ordering::Acquire)
            || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
        {
            make_err(String::from("Phase 18 AP VMX barrier timeout"));
            return;
        }
        core::hint::spin_loop();
    }
    coord.both_in_vmx.store(true, Ordering::Release);

    let irq_guard = IrqDisableGuard::acquire();
    let mut state = ApRunState {
        lapic: VirtualLapic::for_pc_firmware(1, tsc_hz),
        irr: [0u64; 4],
        apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN,
        mtrrs: VtxShadowMtrrs::new(),
        host_ucode_rev: idt::safe_rdmsr_local(0x8B).unwrap_or(0),
        halted: false,
    };

    let mut seen_init = 0u32;
    let mut seen_sipi = 0u32;
    let mut seen_ept_gen = coord.ept_gen.load(Ordering::Acquire);
    let mut ap_running = false;
    let mut ever_loaded = false;
    let mut exits = 0u32;
    let mut ap_err: Option<String> = None;

    while !coord.stop_ap.load(Ordering::Acquire) {
        let cur_init = coord.ap_init_seq.load(Ordering::Acquire);
        if cur_init > seen_init {
            seen_init = cur_init;
            ap_running = false;
            state.halted = false;
        }
        let packed = coord.ap_sipi_packed.load(Ordering::Acquire);
        let cur_sipi_seq = (packed >> 8) as u32;
        let sipi_vec = (packed & 0xFF) as u8;
        if cur_sipi_seq > seen_sipi {
            seen_sipi = cur_sipi_seq;
            if !ap_running {
                let cs_sel = u16::from(sipi_vec) << 8;
                let guest = match VmcsGuestState::unrestricted_real_mode(&caps, cs_sel, 0, 0, 0) {
                    Ok(g) => g,
                    Err(err) => {
                        ap_err = Some(format!("AP real-mode VMCS failed: {err:?}"));
                        break;
                    }
                };
                ap.regs = VtxGuestRegs::default();
                if let Err(err) = ap.load_guest(guest) {
                    ap_err = Some(err);
                    break;
                }
                unsafe {
                    let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                    let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                }
                ever_loaded = true;
                ap_running = true;
                state.halted = false;
                coord.ap_sipi_wakeups.fetch_add(1, Ordering::SeqCst);
            }
        }

        if !ap_running {
            core::hint::spin_loop();
            continue;
        }

        coord.drain_ap_irr(&mut state.irr);
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        if let Some(vec) = state.lapic.poll_timer(now_tsc) {
            state.irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
        }

        if state.halted {
            if state.lapic.select_deliverable(&state.irr).is_some() {
                state.halted = false;
            } else {
                core::hint::spin_loop();
                continue;
            }
        }

        let cur_gen = coord.ept_gen.load(Ordering::Acquire);
        if cur_gen != seen_ept_gen {
            seen_ept_gen = cur_gen;
            if caps.invept_single_context {
                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
            }
        }

        let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
        if (entry_info & (1 << 31)) == 0 {
            if let Some(vec) = state.lapic.select_deliverable(&state.irr) {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                if (rflags & RFLAGS_IF_BIT) != 0
                    && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                    && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                {
                    state.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                    state.lapic.mark_in_service(vec);
                    let _ = unsafe {
                        vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                    };
                    let _ = ap.set_window_bits(0);
                } else {
                    let _ = ap.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                }
            } else {
                let _ = ap.set_window_bits(0);
            }
        }

        ap.sync_ia32e_entry();
        let status =
            unsafe { vtx_enter_guest(&mut ap.regs as *mut VtxGuestRegs, u64::from(ap.launched)) };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            ap_err = Some(format!(
                "Phase 18 AP VM-enter failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        ap.launched = true;
        ap.requeue_idt_vectoring();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            ap_err = Some(format!(
                "Phase 18 AP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            irq_guard.service_pending_interrupt();
            continue;
        }
        if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
            if ap.preempt_ticks != 0 {
                let _ = unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, ap.preempt_ticks) };
            }
            continue;
        }

        exits += 1;
        let event = ApExitEvent {
            reason: decoded.reason,
            qual,
            guest_rip,
            now_tsc,
        };
        let outcome = handle_ap_vmexit(ctx, &mut ap, &mut state, event);

        if let Some(next_rip) = outcome.custom_next_rip {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else if outcome.advance_rip
            && let Some(next_rip) = advance_guest_rip(guest_rip, inst_len)
        {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        }
    }

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let vcpu_snap = if ever_loaded {
        ap.capture_snapshot_shared(ram_bytes).ok()
    } else {
        None
    };
    let lapic_saved = Some(VtxLapicSavedState {
        apic_id: 1,
        apic_base: state.apic_base,
        irr: state.irr,
        lapic: state.lapic.snapshot_state(now_tsc),
    });
    drop(ap);

    *ap_res.lock() = Some(ApOut {
        host_apic,
        exits,
        vcpu_snap,
        lapic_saved,
        err: ap_err,
    });
}
