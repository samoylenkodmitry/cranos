use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EptViolationInfo, IoDirection, IoExitInfo, VmcsField, VmxCapabilities, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_mmio::VtxGuestSnapshot;
use cranos_runtime::vtx_ovmf_platform::VTX_OVMF_DEBUGCON_PORT;
use cranos_runtime::vtx_ovmf_zygote::{VtxAgentBridge, VtxCloneAgentVerdict, VtxOvmfZygoteMeta};
use cranos_runtime::win_platform::RtcUtc;

use crate::cpu;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::vmx_ops::{
    IrqDisableGuard, VmxRootGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};
use super::super::vcpu_snap::scan_fb_banner_crc_vcpu;
use super::restore::{CloneRestoreSpec, ClonedVm, restore_clone_vm};
use super::vmcall::{CloneProbeState, VmcallFlow, handle_clone_vmcall};

pub(in super::super) struct ZygoteCloneOutcome {
    pub(in super::super) vpid: u16,
    pub(in super::super) fork_us: u64,
    pub(in super::super) exec_us: u64,
    pub(in super::super) exits: u32,
    pub(in super::super) cow_4k_pages: usize,
    pub(in super::super) lazy_splits: u64,
    pub(in super::super) agent_verdict: VtxCloneAgentVerdict,
    pub(in super::super) xhci_coords: (u16, u16, u8),
    pub(in super::super) eth_echo_tag: u32,
    pub(in super::super) nvme_readback: u64,
    pub(in super::super) gop_crc: u32,
    pub(in super::super) mutated_sentinel: u64,
    pub(in super::super) debugcon_tail: String,
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_zygote_cow_clone(
    caps: VmxCapabilities,
    vmx_root: &VmxRootGuard,
    reloaded_frames: &SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    fw_start: usize,
    fw_chunks: usize,
    flash_gpa: u64,
    meta: &VtxOvmfZygoteMeta,
    decoded_vcpu0: &VtxGuestSnapshot,
    clone_id: u64,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteCloneOutcome, String> {
    let ClonedVm {
        mut vcpu,
        mut dev,
        vpid,
        fork_us,
    } = restore_clone_vm(
        caps,
        vmx_root,
        reloaded_frames,
        meta,
        decoded_vcpu0,
        CloneRestoreSpec {
            ram_chunks,
            fb_start,
            fb_chunks,
            fw_start,
            fw_chunks,
            flash_gpa,
            clone_id,
            utc,
        },
    )?;

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut probe = CloneProbeState::new();

    while exits < 4096 {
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
                "Phase 18 Clone {clone_id} VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
            .map_err(|e| format!("Clone {clone_id} VMREAD(VmExitReason): {e:?}"))?
            as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            return Err(format!(
                "Phase 18 Clone {clone_id} VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                return Err(format!("Clone {clone_id} excessive interrupts"));
            }
            continue;
        }
        exits += 1;
        let mut advance_rip = true;

        match decoded.reason {
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    vcpu.handle_ept_cow_fault(gpa)?;
                    advance_rip = false;
                } else {
                    return Err(format!(
                        "Clone {clone_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                }
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    return Err(format!("Clone {clone_id} invalid IO qual={qual:#x}"));
                };
                if io.direction == IoDirection::Out && io.port == VTX_OVMF_DEBUGCON_PORT {
                    dev.push_debug_byte(vcpu.regs.rax as u8);
                } else if io.direction == IoDirection::In {
                    let v = dev.pio_read(io.port, 1, cpu::now_nanos());
                    vcpu.regs.rax = (vcpu.regs.rax & !0xFF) | u64::from(v & 0xFF);
                }
            }
            VmxExitReason::Vmcall => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("Clone {clone_id} bad VMCALL len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
                match handle_clone_vmcall(
                    clone_id,
                    guest_rip,
                    &mut vcpu,
                    &mut dev,
                    agent_bridge,
                    &mut probe,
                )? {
                    VmcallFlow::Continue => continue,
                    VmcallFlow::Done => break,
                }
            }
            VmxExitReason::Invd | VmxExitReason::Pause => {}
            other => {
                return Err(format!(
                    "Clone {clone_id} unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                    decoded.basic_code
                ));
            }
        }
        if advance_rip {
            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("Clone {clone_id} invalid insn len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
        }
    }

    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    let verdict = probe
        .agent_verdict
        .ok_or_else(|| format!("Clone {clone_id} did not reach CLONE_DONE"))?;
    let gop_crc = scan_fb_banner_crc_vcpu(&vcpu, meta.bochs_fb_gpa, dev.vbe.xres);
    let mut sent_bytes = [0u8; 8];
    let _ = vcpu.read_guest_gpa_slice(meta.work_buf_gpa, &mut sent_bytes);
    let mutated_sentinel = u64::from_le_bytes(sent_bytes);
    let cow_4k_pages = vcpu.cow_pages.len();
    let lazy_splits = vcpu
        .ept
        .hugepage_stats((ram_chunks as u64) * PAGE_2M, cow_4k_pages)
        .lazy_splits_2m_to_4k;
    let debugcon_tail = String::from_utf8_lossy(&dev.debug_log).into_owned();
    drop(vcpu);

    Ok(ZygoteCloneOutcome {
        vpid,
        fork_us,
        exec_us,
        exits,
        cow_4k_pages,
        lazy_splits: lazy_splits as u64,
        agent_verdict: verdict,
        xhci_coords: probe.xhci_coords,
        eth_echo_tag: probe.eth_echo_tag,
        nvme_readback: probe.nvme_readback,
        gop_crc,
        mutated_sentinel,
        debugcon_tail,
    })
}
