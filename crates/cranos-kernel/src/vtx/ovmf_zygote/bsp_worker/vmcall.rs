use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::INTR_BLOCK_STI;
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_VMCALL_AGENT_HANDSHAKE, VTX_ZYG2_VMCALL_CHECKPOINT,
};

use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{vmread, vmwrite};
use super::types::{BaseBootCtx, VmcallOutcome, VmcallState};

pub(super) fn handle_hlt(
    dev: &VtxOvmfDevices,
    tsc_hz: u64,
    virt_time_bias_ns: &mut u64,
    virt_tsc_bias: &mut u64,
) {
    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
        let _ = unsafe {
            vmwrite(
                VmcsField::GuestInterruptibilityState,
                intr_state & !u64::from(INTR_BLOCK_STI),
            )
        };
    }
    if dev.lapic.select_deliverable(&dev.irr).is_none() {
        let step_ns = 10_000_000u64;
        *virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
        let step_tsc = ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
        *virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
    }
}

pub(super) fn handle_vmcall(
    ctx: &BaseBootCtx<'_>,
    vcpu: &mut ParallelSmpCoreVcpu,
    dev: &VtxOvmfDevices,
    state: &mut VmcallState,
    guest_rip: u64,
    inst_len: u32,
) -> VmcallOutcome {
    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
        return VmcallOutcome::Error(format!("Phase 18 BSP invalid VMCALL len={inst_len}"));
    };
    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
    let mem_view = ctx.guest_mem(dev.bochs_fb_gpa);
    match vcpu.regs.rax {
        VTX_ZYG2_VMCALL_AGENT_HANDSHAKE => {
            let wire_gpa = vcpu.regs.rdi;
            let wire_len = (vcpu.regs.rsi as usize).min(256);
            let mut wire = [0u8; 256];
            if wire_len == 0 || !mem_view.read_gpa(wire_gpa, &mut wire[..wire_len]) {
                return VmcallOutcome::Error(format!(
                    "Phase 18 failed reading Hello @ {wire_gpa:#x}"
                ));
            }
            let hs_res = ctx
                .agent_mutex
                .lock()
                .handle_guest_hello_into(&wire[..wire_len], &mut state.reply_buf);
            match hs_res {
                Ok(hs) => {
                    if !mem_view.write_gpa(wire_gpa, &state.reply_buf) {
                        return VmcallOutcome::Error(String::from(
                            "Phase 18 failed writing HelloAck",
                        ));
                    }
                    state.agent_handshake_ok = true;
                    state.agent_gen = hs.agent_gen;
                    vcpu.regs.rax = state.reply_buf.len() as u64;
                    vcpu.regs.rdx = dev.bochs_fb_gpa;
                    vcpu.regs.rsi = u64::from(dev.vbe.xres.max(1280));
                    VmcallOutcome::Continue
                }
                Err(err) => VmcallOutcome::Error(format!(
                    "Phase 18 win_agent_proto Hello rejected: {err:?}"
                )),
            }
        }
        VTX_ZYG2_VMCALL_CHECKPOINT => {
            state.work_buf_gpa = vcpu.regs.rdi;
            VmcallOutcome::Checkpoint
        }
        other => {
            vcpu.regs.rax = 0;
            let _ = other;
            VmcallOutcome::Continue
        }
    }
}
