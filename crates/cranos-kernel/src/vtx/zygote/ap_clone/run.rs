use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cranos_runtime::vtx_devices::VtxDeviceBusSnapshot;
use cranos_runtime::vtx_ept::{
    IoExitInfo, MsrExitInfo, VmcallArgs, VmcsField, VmxCapabilities, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_linux_zygote::VtxLinuxZygoteMeta;
use cranos_runtime::vtx_mmio::VtxGuestSnapshot;
use cranos_runtime::vtx_virtio::VtxVirtioBlkSnapshot;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::smp_vm::filter_linux_cpuid_smp;
use super::super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, VmxRootGuard,
    VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
    vmread, vmwrite, vtx_enter_guest,
};
use super::super::smp_vcpu::syscall_msrs_from_array;
use super::ept::{CloneDevices, Phase20CloneOutcome, create_clone_vcpu, wait_vmx_barrier};
use super::exits::{handle_ept_violation, handle_vmcall};
use super::verify::verify_clone_completion;
use crate::cpu;

#[allow(clippy::too_many_arguments)]
pub(in crate::vtx) fn run_phase20_clone_on_ap(
    caps: VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
    meta: &VtxLinuxZygoteMeta,
    vcpu0_snap: &VtxGuestSnapshot,
    dev_bus_snap: &VtxDeviceBusSnapshot,
    blk_mmio_snap: &VtxVirtioBlkSnapshot,
    clone_id: u64,
    in_vmx_barrier: &AtomicU32,
    clones_simultaneous: &AtomicBool,
    abort: &AtomicBool,
    wait_after_barrier: Option<&AtomicBool>,
) -> Phase20CloneOutcome {
    let host_apic = current_lapic_id();
    let fail = |msg: String| {
        abort.store(true, Ordering::Release);
        Phase20CloneOutcome::failed(host_apic, msg)
    };
    if let Err(e) = ensure_current_core_tss_for_vmx() {
        return fail(e);
    }
    if let Err(e) = ensure_ap_vmx_feature_control() {
        return fail(e);
    }
    let ap_root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(e) => return fail(format!("Clone {clone_id} AP VMXON failed: {e}")),
    };

    let fork_t0 = cpu::now_nanos();
    let (mut vcpu, eptp) =
        match create_clone_vcpu(caps, reloaded_frames, meta, vcpu0_snap, clone_id, &ap_root) {
            Ok(v) => v,
            Err(e) => {
                drop(ap_root);
                return fail(e);
            }
        };
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    if let Err(e) = wait_vmx_barrier(
        clone_id,
        in_vmx_barrier,
        clones_simultaneous,
        abort,
        wait_after_barrier,
    ) {
        drop(vcpu);
        drop(ap_root);
        return fail(e);
    }

    let mut devs = match CloneDevices::restore(clone_id, meta, dev_bus_snap, blk_mmio_snap) {
        Ok(d) => d,
        Err(e) => {
            drop(vcpu);
            drop(ap_root);
            return fail(e);
        }
    };
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta.shadow_msrs);

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut done_args: Option<VmcallArgs> = None;
    let mut run_err: Option<String> = None;

    while exits < 60_000 {
        if abort.load(Ordering::Acquire) {
            run_err = Some(format!("Clone {clone_id} aborted by sibling"));
            break;
        }
        let now = cpu::now_nanos();
        if now.saturating_sub(exec_t0) > 6_000_000_000 {
            run_err = Some(format!("Clone {clone_id} wall timeout after {exits} exits"));
            break;
        }
        let dt = now.saturating_sub(last_ns);
        last_ns = now;
        devs.bus.poll_interrupts(dt, &mut vcpu.irq_injector);
        if let Err(e) = vcpu.prepare_irq_injection() {
            run_err = Some(e);
            break;
        }

        syscall_msrs.load_guest();
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        syscall_msrs.save_guest_and_restore_host();
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            run_err = Some(format!(
                "Clone {clone_id} VM-enter failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            run_err = Some(format!(
                "Clone {clone_id} VM-entry failure code={}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 100_000 {
                run_err = Some(format!("Clone {clone_id} excessive interrupts"));
                break;
            }
            continue;
        }

        exits += 1;
        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
            VmxExitReason::Cpuid => {
                let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                    vcpu.regs.rax as u32,
                    vcpu.regs.rcx as u32,
                    0,
                    meta.vcpu_blobs.len() as u8,
                );
                vcpu.regs.rax = eax;
                vcpu.regs.rbx = ebx;
                vcpu.regs.rcx = ecx;
                vcpu.regs.rdx = edx;
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    run_err = Some(format!("Clone {clone_id} invalid IO qual={qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut devs.bus, io);
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    run_err = Some(format!("Clone {clone_id} invalid MSR exit"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::EptViolation => {
                if let Err(e) =
                    handle_ept_violation(&mut vcpu, &mut devs, clone_id, qual, guest_rip)
                {
                    run_err = Some(e);
                    break;
                }
                continue;
            }
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut devs.bus,
                    &mut last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(e) => {
                        run_err = Some(e);
                        break;
                    }
                }
            }
            VmxExitReason::Vmcall => {
                if let Some(args) = handle_vmcall(&mut vcpu, &mut devs) {
                    done_args = Some(args);
                    break;
                }
            }
            other => {
                run_err = Some(format!(
                    "Clone {clone_id} unexpected exit {other:?} rip={guest_rip:#x}"
                ));
                break;
            }
        }

        if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            run_err = Some(format!("Clone {clone_id} invalid inst_len={inst_len}"));
            break;
        }
    }
    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

    let (portal_isolated, clone_ok) = if run_err.is_none()
        && let Some(da) = done_args
    {
        verify_clone_completion(&vcpu, &devs, meta, clone_id, da)
    } else {
        (false, false)
    };

    let console_out = String::from_utf8_lossy(devs.vmod.console.tx_bytes()).into_owned();
    let cow_4k_pages = vcpu.cow_pages.len();
    let lazy_splits = vcpu
        .ept
        .hugepage_stats(reloaded_frames.total_bytes(), cow_4k_pages)
        .lazy_splits_2m_to_4k;

    drop(vcpu);
    drop(ap_root);

    Phase20CloneOutcome {
        host_apic,
        vpid,
        eptp,
        fork_us,
        exec_us,
        exits,
        cow_4k_pages,
        lazy_splits,
        clone_ok,
        console_out,
        portal_isolated,
        blk_magic: devs.blk_magic,
        net_echo_tag: devs.net_echo_tag,
        gpu_crc32: devs.gpu_crc32,
        err: run_err,
    }
}
