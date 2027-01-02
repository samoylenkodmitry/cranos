use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;

use crate::{cpu, idt};

use super::super::super::super::ovmf_platform::{VTX_OVMF_MAX_EXITS, VTX_OVMF_WALL_TIMEOUT_NS};
use super::super::super::super::vmx_ops::{
    IrqDisableGuard, VtxGuestRegs, current_lapic_id, vmread, vmwrite, vtx_enter_guest,
};
use super::super::types::{BaseBootCtx, BspOut, VmcallState};
use super::dispatch::{ExitAction, ExitContext, LoopTimers, dispatch_vm_exit};
use super::irq::deliver_pending_irqs;
use super::setup::{init_bsp_vcpu, publish_bsp_err};

pub(in crate::vtx::ovmf_zygote) fn run_bsp_worker(ctx: &BaseBootCtx<'_>, wait_sibling: bool) {
    let host_apic = current_lapic_id();
    let mut vcpu = match init_bsp_vcpu(ctx, wait_sibling) {
        Ok(v) => v,
        Err(err) => {
            publish_bsp_err(ctx, host_apic, err);
            return;
        }
    };

    let irq_guard = IrqDisableGuard::acquire();
    let mut dev = ctx.dev_box.lock();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut timers = LoopTimers {
        virt_time_bias_ns: 0,
        virt_tsc_bias: 0,
    };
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
        let now_ns = wall_now.saturating_add(timers.virt_time_bias_ns);
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(timers.virt_tsc_bias);

        deliver_pending_irqs(ctx, &mut vcpu, &mut dev, now_ns, now_tsc);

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
        match dispatch_vm_exit(
            ctx,
            &mut vcpu,
            &mut dev,
            &mut vmcall_state,
            &mut timers,
            ExitContext {
                reason: decoded.reason,
                basic_code: decoded.basic_code,
                qual,
                inst_len,
                guest_rip,
                now_ns,
                now_tsc,
                host_ucode_rev,
            },
        ) {
            ExitAction::Continue => {}
            ExitAction::Checkpoint => {
                hit_checkpoint = true;
                break;
            }
            ExitAction::Error(err) => {
                loop_err = Some(err);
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
