use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo,
};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;

use crate::{cpu, idt};

use super::super::super::ovmf_platform::{VTX_OVMF_MAX_EXITS, VTX_OVMF_WALL_TIMEOUT_NS};
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{
    IrqDisableGuard, VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, vmread, vmwrite, vtx_enter_guest,
};
use super::mmio::handle_ept_violation;
use super::msr_cr::{handle_cpuid, handle_cr_access, handle_rdmsr, handle_wrmsr};
use super::pio::handle_io_instruction;
use super::types::{BaseBootCtx, BspOut, VmcallOutcome, VmcallState};
use super::vmcall::{handle_hlt, handle_vmcall};

pub(in crate::vtx::ovmf_zygote) fn run_bsp_worker(ctx: &BaseBootCtx<'_>, wait_sibling: bool) {
    let host_apic = current_lapic_id();
    let make_err = |msg: String| {
        ctx.coord.abort_barrier.store(true, Ordering::Release);
        ctx.coord.stop_ap.store(true, Ordering::Release);
        *ctx.bsp_res.lock() = Some(BspOut {
            host_apic,
            exits: 0,
            boot_us: 0,
            agent_handshake_ok: false,
            agent_gen: 0,
            work_buf_gpa: 0,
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
    let mut vcpu =
        match ParallelSmpCoreVcpu::enter_root(ctx.caps, ctx.shared_eptp, 0, ctx.ram_bytes as usize)
        {
            Ok(v) => v,
            Err(err) => {
                make_err(err);
                return;
            }
        };
    let reset_guest = match uefi_reset_vector_guest_state(&ctx.caps) {
        Ok(g) => g,
        Err(err) => {
            make_err(format!("Phase 18 BSP reset VMCS failed: {err:?}"));
            return;
        }
    };
    if let Err(err) = vcpu.load_guest(reset_guest) {
        make_err(err);
        return;
    }
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        // Relax BSP preemption timer to ~2 ms so 2-vCPU OVMF boots at full speed.
        if vcpu.preempt_ticks != 0 {
            let relaxed = vcpu.preempt_ticks.saturating_mul(40).min(0x0FFF_FFFF);
            vcpu.preempt_ticks = relaxed;
            let _ = vmwrite(VmcsField::VmxPreemptionTimerValue, relaxed);
        }
    }

    if wait_sibling {
        ctx.coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let t0 = cpu::now_nanos();
        while ctx.coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if ctx.coord.abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(t0) > 3_000_000_000
            {
                make_err(String::from("Phase 18 BSP VMX barrier timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        ctx.coord.both_in_vmx.store(true, Ordering::Release);
    }

    let irq_guard = IrqDisableGuard::acquire();
    let mut dev = ctx.dev_box.lock();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut virt_time_bias_ns = 0u64;
    let mut virt_tsc_bias = 0u64;
    let wall_t0 = cpu::now_nanos();
    let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
    let mut vmcall_state = VmcallState {
        agent_handshake_ok: false,
        agent_gen: 0,
        work_buf_gpa: 0,
        reply_buf: Vec::with_capacity(128),
    };
    let mut hit_checkpoint = false;
    let mut loop_err: Option<String> = None;

    while exits < VTX_OVMF_MAX_EXITS {
        let wall_now = cpu::now_nanos();
        if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            loop_err = Some(format!(
                "Phase 18 2-vCPU OVMF timeout exits={exits} rip={rip:#x} ap_wakeups={} nvme_r={}",
                ctx.coord.ap_sipi_wakeups.load(Ordering::Acquire),
                dev.disk.reads()
            ));
            break;
        }
        let now_ns = wall_now.saturating_add(virt_time_bias_ns);
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

        ctx.coord.drain_bsp_irr(&mut dev.irr);
        if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
            dev.set_irr(vec);
        }
        for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
            if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                dev.set_irr(deliv.vector);
            }
        }

        let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
        if (entry_info & (1 << 31)) == 0 {
            if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                if (rflags & RFLAGS_IF_BIT) != 0
                    && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                    && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                {
                    dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                    dev.lapic.mark_in_service(vec);
                    let _ = unsafe {
                        vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                    };
                    let _ = vcpu.set_window_bits(0);
                } else {
                    let _ = vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                }
            } else {
                let _ = vcpu.set_window_bits(0);
            }
        }

        vcpu.sync_ia32e_entry();
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            loop_err = Some(format!(
                "Phase 18 BSP VM-enter failed status={status} vm_err={vm_err:?} exits={exits}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring();

        let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
            Ok(v) => v as u32,
            Err(err) => {
                loop_err = Some(format!("BSP VMREAD(VmExitReason): {err:?}"));
                break;
            }
        };
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            loop_err = Some(format!(
                "Phase 18 BSP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                loop_err = Some(String::from("Phase 18 BSP excessive interrupts"));
                break;
            }
            continue;
        }
        if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
            if vcpu.preempt_ticks != 0 {
                let _ = unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
            }
            continue;
        }

        exits += 1;
        let mut advance_rip = true;
        let mut custom_next_rip: Option<u64> = None;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                let _ = vcpu.set_window_bits(0);
                advance_rip = false;
            }
            VmxExitReason::Invd
            | VmxExitReason::Pause
            | VmxExitReason::Mwait
            | VmxExitReason::Monitor => {}
            VmxExitReason::Cpuid => handle_cpuid(&mut vcpu, ctx.vcpu_count),
            VmxExitReason::Rdmsr => handle_rdmsr(&mut vcpu, &dev, now_tsc, host_ucode_rev),
            VmxExitReason::Wrmsr => handle_wrmsr(&vcpu, &mut dev, ctx.coord, now_tsc),
            VmxExitReason::CrAccess => {
                if let Err(err) = handle_cr_access(&mut vcpu, &mut dev, &ctx.caps, qual, now_tsc) {
                    loop_err = Some(err);
                    break;
                }
            }
            VmxExitReason::IoInstruction => {
                match handle_io_instruction(ctx, &mut vcpu, &mut dev, qual, now_ns) {
                    Ok(adv) => advance_rip = adv,
                    Err(err) => {
                        loop_err = Some(err);
                        break;
                    }
                }
            }
            VmxExitReason::EptViolation => {
                match handle_ept_violation(
                    ctx,
                    &mut vcpu,
                    &mut dev,
                    qual,
                    guest_rip,
                    (now_ns, now_tsc),
                ) {
                    Ok(next_rip) => {
                        advance_rip = false;
                        custom_next_rip = Some(next_rip);
                    }
                    Err(err) => {
                        loop_err = Some(err);
                        break;
                    }
                }
            }
            VmxExitReason::Hlt => {
                handle_hlt(&dev, ctx.tsc_hz, &mut virt_time_bias_ns, &mut virt_tsc_bias);
            }
            VmxExitReason::Vmcall => {
                match handle_vmcall(ctx, &mut vcpu, &dev, &mut vmcall_state, guest_rip, inst_len) {
                    VmcallOutcome::Continue => continue,
                    VmcallOutcome::Checkpoint => {
                        hit_checkpoint = true;
                        break;
                    }
                    VmcallOutcome::Error(err) => {
                        loop_err = Some(err);
                        break;
                    }
                }
            }
            other => {
                loop_err = Some(format!(
                    "Phase 18 BSP unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
        }

        if let Some(next_rip) = custom_next_rip {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else if advance_rip {
            if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else {
                loop_err = Some(format!("Phase 18 BSP invalid insn len={inst_len}"));
                break;
            }
        }
    }

    let boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
    ctx.coord.stop_ap.store(true, Ordering::SeqCst);

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let vcpu_snap = if hit_checkpoint {
        match vcpu.capture_snapshot_shared(ctx.ram_bytes) {
            Ok(s) => Some(s),
            Err(e) => {
                loop_err = Some(e);
                None
            }
        }
    } else {
        None
    };
    let lapic_saved = Some(VtxLapicSavedState {
        apic_id: 0,
        apic_base: dev.apic_base,
        irr: dev.irr,
        lapic: dev.lapic.snapshot_state(now_tsc),
    });
    drop(dev);
    drop(vcpu);

    if loop_err.is_none() && !hit_checkpoint {
        loop_err = Some(format!(
            "Phase 18 BSP did not reach CHECKPOINT ({exits} exits)"
        ));
    }
    *ctx.bsp_res.lock() = Some(BspOut {
        host_apic,
        exits,
        boot_us,
        agent_handshake_ok: vmcall_state.agent_handshake_ok,
        agent_gen: vmcall_state.agent_gen,
        work_buf_gpa: vmcall_state.work_buf_gpa,
        vcpu_snap,
        lapic_saved,
        err: loop_err,
    });
}
