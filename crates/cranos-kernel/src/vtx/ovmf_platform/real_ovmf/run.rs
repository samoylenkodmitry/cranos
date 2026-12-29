use crate::{cpu, idt, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{VmcsField, VmxCapabilities, VmxExitReason};
use cranos_runtime::win_platform::RtcUtc;

use super::super::super::vmx_ops::{
    IrqDisableGuard, VmxRootGuard, VtxGuestRegs, vmread, vtx_enter_guest,
};
use super::super::devices::{
    RealOvmfOutcome, VTX_OVMF_MAX_EXITS, VTX_OVMF_WALL_TIMEOUT_NS, VtxOvmfDevices,
    read_ovmf_firmware_from_esp,
};
use super::exits::{
    OvmfLoopState, VmExitInput, apply_rip_update, deliver_pending_irqs, dispatch_vm_exit,
};
use super::setup::{build_ovmf_devices, build_ovmf_memory, create_ovmf_vcpu};

fn finalize_outcome(out: &mut RealOvmfOutcome, dev: &VtxOvmfDevices, exits: u32, wall_t0: u64) {
    out.exits = exits;
    out.boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
    out.nvme_reads = dev.disk.reads();
    out.vbe_enabled = (dev.vbe.enable & 1) != 0;
    out.vbe_width = dev.vbe.xres;
    out.vbe_height = dev.vbe.yres;
    let log_str = String::from_utf8_lossy(&dev.debug_log);
    out.debugcon_marker_seen = log_str.contains("CRANOS_VTX_OVMF_BOOTX64_OK");
    let tail_start = log_str.len().saturating_sub(800);
    let mut s = tail_start;
    while s < log_str.len() && !log_str.is_char_boundary(s) {
        s += 1;
    }
    out.debugcon_tail = String::from(&log_str[s..]);
}

pub(in super::super) fn run_real_ovmf_stage_b(
    caps: VmxCapabilities,
    utc: RtcUtc,
) -> RealOvmfOutcome {
    let Some(fw_bytes) = read_ovmf_firmware_from_esp() else {
        return RealOvmfOutcome::absent();
    };
    let mut out = RealOvmfOutcome {
        present: true,
        bootx64_executed: false,
        fw_bytes: fw_bytes.len(),
        exits: 0,
        boot_us: 0,
        nvme_reads: 0,
        vbe_enabled: false,
        vbe_width: 0,
        vbe_height: 0,
        efi_revision: 0,
        efi_signature_ok: false,
        debugcon_marker_seen: false,
        debugcon_tail: String::new(),
        arena_bytes_after: 0,
        error: None,
    };

    let run_res: Result<(), String> = (|| {
        let mem_setup = build_ovmf_memory(caps, &fw_bytes)?;
        let frames = mem_setup.frames;
        let start_ns = cpu::now_nanos();
        let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
        let mut dev = build_ovmf_devices(mem_setup.fb_frames, utc, start_ns, tsc_hz);

        let vmx_root = VmxRootGuard::enter(caps)?;
        let mut vcpu = create_ovmf_vcpu(caps, mem_setup.ept, &vmx_root)?;

        let irq_guard = IrqDisableGuard::acquire();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
        let mut state = OvmfLoopState::new(caps, tsc_hz, host_ucode_rev);
        let wall_t0 = cpu::now_nanos();
        let mut loop_err: Option<String> = None;

        while state.exits < VTX_OVMF_MAX_EXITS {
            let wall_now = cpu::now_nanos();
            if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                loop_err = Some(format!(
                    "OVMF exceeded {} ms wall timeout exits={} rip={rip:#x} io={}(last={:#x}) mmio={}(last={:#x}) cpuid={} msr={} hlt={} nvme_r={}",
                    VTX_OVMF_WALL_TIMEOUT_NS / 1_000_000,
                    state.exits,
                    state.io_exits,
                    state.last_io_port,
                    state.mmio_exits,
                    state.last_mmio_gpa,
                    state.cpuid_exits,
                    state.msr_exits,
                    state.hlt_exits,
                    dev.disk.reads()
                ));
                break;
            }
            let now_ns = wall_now.saturating_add(state.virt_time_bias_ns);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(state.virt_tsc_bias);

            deliver_pending_irqs(&mut vcpu, &mut dev, now_ns, now_tsc)?;

            vcpu.sync_ia32e_entry_control();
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
                return Err(format!(
                    "OVMF VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={}",
                    state.exits
                ));
            }
            vcpu.launched = true;
            vcpu.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("OVMF VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                return Err(format!(
                    "OVMF VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                state.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if state.intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                    return Err(format!(
                        "OVMF excessive host interrupts ({})",
                        state.intr_exits
                    ));
                }
                continue;
            }

            state.exits += 1;
            let step = dispatch_vm_exit(
                &mut vcpu,
                &mut dev,
                &mut state,
                &mut out,
                VmExitInput {
                    decoded,
                    qual,
                    guest_rip,
                    now_ns,
                    now_tsc,
                },
            )?;
            if apply_rip_update(step, guest_rip, inst_len)? {
                break;
            }
        }

        finalize_outcome(&mut out, &dev, state.exits, wall_t0);

        drop(vcpu);
        drop(vmx_root);
        drop(frames);

        if let Some(err) = loop_err {
            return Err(err);
        }
        if !out.bootx64_executed {
            return Err(format!(
                "OVMF did not reach BOOTX64.EFI within {} exits (io={} mmio={} nvme_reads={})",
                state.exits, state.io_exits, state.mmio_exits, out.nvme_reads
            ));
        }
        Ok(())
    })();

    if let Err(err) = run_res {
        out.error = Some(err);
    }
    out.arena_bytes_after = mem::vm_arena_used_bytes();
    out
}
