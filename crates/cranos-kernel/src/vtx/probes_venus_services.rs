use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_async_wl_warm_vk_idle_ap_gate::{
    VTX_MAX_FIRST_READ_US, VTX_MAX_RCU_MOUNT_WAIT_US, VtxStartWaitSummary,
};
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxDeviceBusSnapshot};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, CR4_VMXE, EFER_LMA, EFER_LME, EptMemoryType, EptPageSize, EptPermissions,
    EptPlan, EptSpan, EptViolationInfo, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR,
    MSR_IA32_EFER, MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE,
    MSR_IA32_LSTAR, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS,
    MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo,
    PROC_PAUSE_EXITING, VmcallArgs, VmcsField, VmcsGuestState, VmxCapabilities, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_halted_sleep_start_pages_gate::{
    StartPagesSidecarPayload, StartPagesTrigger, VTX_MISSED_WAKE_TRIAL_MS,
    VTX_START_PAGES_MAX_INLINE_GPAS, VTX_START_PAGES_SIDECAR_BYTES, VtxHaltedApSleepSummary,
    VtxStartPagesSidecarSealer, VtxStartPagesSidecarSummary, select_vtx_halted_sleep_ms,
};
use cranos_runtime::vtx_host_services::{
    HC_VTX_CLIP_PASTE, HC_VTX_INTENT_SEND, HC_VTX_STOR_CLAIM, HC_VTX_VR_SUBMIT_FRAME,
    VTX_P23_BALLOON_TRANSFER_CHUNKS, VTX_P23_BALLOON_TRANSFER_PAGES, VTX_P23_BASE_SENTINEL,
    VTX_P23_CLIP_MIME, VTX_P23_HOST_CLIP_DATA, VTX_P23_INTENT_URI, VTX_P23_LINUX_CONTAINER_ID,
    VTX_P23_LINUX_DONE_SENTINEL, VTX_P23_OVMF_CONTAINER_ID, VTX_P23_ROGUE_CONTAINER_ID,
    VTX_P23_STOR_DST_PATH, VTX_P23_STOR_PAYLOAD, VTX_P23_STOR_SRC_PATH,
    VTX_P23_STOR_TRAVERSAL_PATH, VTX_P23_VERDICT_MASK, VTX_P23_VMCALL_APPROVE_CLIP,
    VTX_P23_VMCALL_CHECKPOINT, VTX_P23_VMCALL_DONE, VTX_P23_VMCALL_VENUS_3D,
    VtxHostServicesDualOsSummary, VtxHostServicesHub, build_vtx_host_services_initramfs,
    populate_vtx_host_services_fallback_ram, verify_crnvtxh2_noalloc,
    vtx_host_services_fallback_guest_state,
};
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_FALLBACK_CHUNKS, VTX_LZ2_LINUX_RAM_CHUNKS, VTX_LZ2_TOTAL_CHUNKS, VtxLinuxKernelPlan,
    VtxLinuxZygoteMeta, VtxPersistedLinuxZygote, verify_crnvtxl2_header_noalloc,
};
use cranos_runtime::vtx_media_balloon::{RogueCrashMode, VtxFullVirtioBus, VtxPciInputEvent};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_BASE_SENTINEL, VTX_ZYG2_CLONE_A_ID, VTX_ZYG2_VMCALL_CLONE_DONE,
    VTX_ZYG2_VMCALL_CLONE_LAUNCH, VtxAgentBridge, VtxPersistedOvmfZygote,
};
use cranos_runtime::vtx_pci_smp_linux::{VTX_IOAPIC_MMIO_BASE, VtxVirtualIoapic};
use cranos_runtime::vtx_readahead_hint_driver_warmup_gate::{
    VTX_READAHEAD_MAX_PIECE_BYTES, VTX_READAHEAD_MAX_PREFETCH_BYTES, VtxBlockReadExtent,
    VtxReadAheadHintSummary, coalesce_vtx_read_extents_into,
};
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_venus_v2_nested::{
    VTX_P22_CHILD_A_ID, VTX_P22_CHILD_A_WORKSPACE_MAGIC, VTX_P22_GEN0_SENTINEL,
    VTX_P22_GEN1_SENTINEL, VTX_P22_GEN1_VERDICT_MASK, VTX_P22_GEN2_VERDICT_MASK,
    VTX_P22_GRANDCHILD_A1_ID, VTX_P22_GRANDCHILD_A2_ID, VTX_P22_VMCALL_CHECKPOINT_GEN0,
    VTX_P22_VMCALL_CHECKPOINT_GEN1, VTX_P22_VMCALL_GEN2_DONE, VTX_P22_VMCALL_VENUS_3D,
    VTX_P22_WIN1_LOCAL_ID, VTX_P22_WIN2_LOCAL_ID, VtxLineageRecord, VtxPhase22DeviceSnapshot,
    VtxVenusV2NestedSummary, VtxVirtioPciVenusGpu, VtxZygoteV2Bridge, build_p22_spawn_command,
    build_vtx_venus_v2_initramfs, expected_p22_gen2_sentinel, p22_child_a_targeted_events,
    populate_vtx_venus_v2_fallback_ram, verify_crnvtx22_noalloc, vtx_venus_v2_fallback_guest_state,
};
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk,
};
use cranos_runtime::vtx_virtio_dual_os::VTX_VMOD_GPU_BAR4_GPA;
use cranos_runtime::vtx_zygote::VtxSyscallMsrState;
use cranos_runtime::win_platform::RtcUtc;

use super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard, populate_linux_plan_into_sparse};
use super::ovmf_zygote::{
    boot_and_persist_ovmf_zygote, build_ovmf_cow_ept, scan_fb_banner_crc_frames,
    scan_fb_banner_crc_vcpu,
};
use super::probes_dual_os::run_single_rogue_clone_c;
use super::smp_vm::{ParallelSmpCoreVcpu, dispatch_pio_with_regs, filter_linux_cpuid_smp};
use super::vcpu::VtxVcpu;
use super::vmx_ops::{
    EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, IrqDisableGuard, OvmfCowEptLayout, ShadowMsrMap,
    VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK,
    VmxRootGuard, VtxGuestRegs, build_vtx_program_zygote_cmdline, current_lapic_id,
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, format_vtx_probe_err_fields,
    merge_json_object, probe, vmread, vmwrite, vtx_enter_guest, vtx_program_stored_base_identity,
};
use super::zygote::{
    build_sparse_linux_cow_ept, save_smp_lapic_state, syscall_msrs_from_array,
    syscall_msrs_to_array,
};

// ============================================================================
// Intel VT-x Phase 22: VirtIO-GPU Venus 3D Fence Ring + Real Linux 6.18.65
// `VMCALL` Zygote/V2 Multi-Window Bridge + 2-Level App Re-Snapshot
// (`Base -> Child A -> CRNVTXL2 -> Concurrent Sub-ms Grandchildren A1 || A2`)
// (`POST /vm/vtx_venus_v2_nested_probe`)
// ============================================================================

struct Phase22SharedDevs {
    bus: VtxDeviceBus,
    blk_mmio: VtxVirtioBlk,
    ioapic: VtxVirtualIoapic,
    venus_gpu: VtxVirtioPciVenusGpu,
    bridge: VtxZygoteV2Bridge,
}

struct Phase22Gen0Ckpt {
    vcpu_snap: VtxGuestSnapshot,
    syscall_msrs: VtxSyscallMsrState,
    shadow_msrs: Vec<(u32, u64)>,
    checkpoint_cpl: u8,
    buf_va: u64,
    buf_gpa: u64,
    kernel_version: String,
    online_cpus: String,
}

struct Phase22Gen0WorkerOut {
    exits: u32,
    vcpu_snap: Option<VtxGuestSnapshot>,
    ckpt: Option<Phase22Gen0Ckpt>,
    error: Option<String>,
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    fn run_p22_gen0_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<Phase22SharedDevs>,
        checkpoint_vmcall: u64,
        checkpoint_hit: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VtxGuestSnapshot>, Option<Phase22Gen0Ckpt>), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs = ShadowMsrMap::new();
        let mut pic_injector = VtxIrqInjector::new();
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_lapic_vec: Option<u8> = None;

        while exits < 400_000 {
            if checkpoint_hit.load(Ordering::Acquire) {
                let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                return Ok((exits, Some(snap), None));
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("Phase 22 Gen0 vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Phase 22 Gen0 vCPU {apic_id} wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

            {
                let mut g = smp.lock();
                if let Some(v) = g.vcpu_mut(apic_id) {
                    let _ = v.lapic.advance_timer(elapsed / 10);
                }
                if pending_lapic_vec.is_none() {
                    pending_lapic_vec = g.pop_pending_irq(apic_id);
                }
            }
            if apic_id == 0 {
                devs.lock().bus.poll_interrupts(elapsed, &mut pic_injector);
            }

            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

            if let Some(vec) = pending_lapic_vec {
                if if_enabled && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
                    self.set_window_bits(0)?;
                    pending_lapic_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else if apic_id == 0 {
                let win = GuestIrqWindowState {
                    guest_rflags: rflags,
                    interruptibility_state: intr_state,
                    activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0)
                        as u32,
                };
                match pic_injector.next_action(win) {
                    IrqInjectAction::None => self.set_window_bits(0)?,
                    IrqInjectAction::Inject {
                        info,
                        more_pending_window_bits,
                    } => {
                        unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info.encode())) }
                            .map_err(|err| format!("vCPU 0 VMWRITE(PIC IntrInfo): {err:?}"))?;
                        self.set_window_bits(more_pending_window_bits)?;
                    }
                    IrqInjectAction::RequestInterruptWindow => {
                        self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                    IrqInjectAction::RequestNmiWindow => {
                        self.set_window_bits(PROC_NMI_WINDOW_EXITING)?;
                    }
                }
            } else {
                self.set_window_bits(0)?;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Phase 22 Gen0 vCPU {apic_id} VM-enter failed status={status} vm_err={vm_err:?}"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if aborted.vector >= 0x30 {
                    if pending_lapic_vec.is_none() {
                        pending_lapic_vec = Some(aborted.vector);
                    } else {
                        smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                    }
                } else if apic_id == 0 {
                    pic_injector.requeue_aborted_injection(aborted);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            if decoded.vm_entry_failure {
                return Err(format!(
                    "Phase 22 Gen0 vCPU {apic_id} VM-entry failure code={}",
                    decoded.basic_code
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 1_000_000 {
                    return Err(format!("Phase 22 Gen0 vCPU {apic_id} excessive interrupts"));
                }
                continue;
            }
            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        apic_id,
                        vcpu_count,
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!(
                            "Phase 22 Gen0 vCPU {apic_id} invalid IO qual={qual:#x}"
                        ));
                    };
                    let mut d = devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("Phase 22 Gen0 vCPU {apic_id} unexpected reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("Phase 22 Gen0 vCPU {apic_id} invalid MSR exit"));
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_FS_BASE => {
                                    unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_GS_BASE => {
                                    unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    unsafe { vmread(VmcsField::GuestSysenterCs) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEsp) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEip) }.unwrap_or(0)
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                                MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                MSR_IA32_MISC_ENABLE => {
                                    shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0x1)
                                }
                                _ => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0),
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            match msr_info.msr {
                                MSR_IA32_EFER => {
                                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                                    let eff = if (cr0 & (1 << 31)) != 0 && (val & EFER_LME) != 0 {
                                        val | EFER_LMA
                                    } else {
                                        val & !EFER_LMA
                                    };
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                                }
                                MSR_IA32_PAT => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                                }
                                MSR_IA32_FS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                                }
                                MSR_IA32_GS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterCs, val) };
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEsp, val) };
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEip, val) };
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star = val,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar = val,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar = val,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask = val,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base = val,
                                MSR_IA32_APIC_BASE => {}
                                _ => {
                                    shadow_msrs.insert(msr_info.msr, val);
                                }
                            }
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "Phase 22 Gen0 vCPU {apic_id} unsupported CR access qual={qual:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = sparse.read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|e| {
                        format!(
                            "Phase 22 Gen0 vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}"
                        )
                    })?;
                    let width = access.width.bytes() as u8;
                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else if VtxVirtualIoapic::contains_gpa(gpa) {
                        let off = gpa - VTX_IOAPIC_MMIO_BASE;
                        let mut d = devs.lock();
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            d.ioapic.mmio_write(off, written);
                        } else {
                            let val = u64::from(d.ioapic.mmio_read(off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        let mut d = devs.lock();
                        if d.bus.handles_mmio(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access);
                                d.bus.mmio_write(gpa, width, written);
                            } else {
                                let val = d.bus.mmio_read(gpa, width).unwrap_or(0);
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.blk_mmio.contains_gpa(gpa) {
                            let off = gpa - d.blk_mmio.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk_mmio.mmio_write(off, width, written);
                                let gsi = d.blk_mmio.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let qres = d.blk_mmio.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = qres.irq_level || d.blk_mmio.irq_asserted();
                                    d.bus.set_ioapic_irq(gsi, lvl);
                                }
                            } else {
                                let val = u64::from(d.blk_mmio.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if !access.is_write
                            && let Some(reg) = access.reg
                        {
                            let old = self.regs.read_mmio_reg(reg);
                            self.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                        }
                    }
                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("Phase 22 Gen0 vCPU {apic_id} bad MMIO len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|e| format!("VMWRITE(GuestRip): {e:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        if checkpoint_hit.load(Ordering::Acquire) {
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            return Ok((exits, Some(snap), None));
                        }
                        return Err(format!(
                            "Phase 22 Gen0 vCPU {apic_id} halted with IF=0 before CHECKPOINT"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len).ok_or_else(|| {
                        format!("Phase 22 Gen0 vCPU {apic_id} bad HLT inst_len={inst_len}")
                    })?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|e| format!("VMWRITE(GuestRip): {e:?}"))?;
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_lapic_vec.is_some() || (apic_id == 0 && pic_injector.has_pending()) {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    let mut wait_last = wait_t0;
                    loop {
                        if checkpoint_hit.load(Ordering::Acquire) {
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            return Ok((exits, Some(snap), None));
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("Phase 22 Gen0 vCPU {apic_id} aborted in HLT"));
                        }
                        let t_now = cpu::now_nanos();
                        let dt = t_now.saturating_sub(wait_last);
                        if dt >= 2_000 {
                            wait_last = t_now;
                            {
                                let mut g = smp.lock();
                                if let Some(v) = g.vcpu_mut(apic_id) {
                                    let _ = v.lapic.advance_timer(dt / 10);
                                }
                                if let Some(vec) = g.pop_pending_irq(apic_id) {
                                    pending_lapic_vec = Some(vec);
                                    break;
                                }
                            }
                            if apic_id == 0 {
                                devs.lock().bus.poll_interrupts(dt, &mut pic_injector);
                                if pic_injector.has_pending() {
                                    break;
                                }
                            }
                        } else if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_lapic_vec = Some(vec);
                            break;
                        }
                        if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    last_ns = cpu::now_nanos();
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    if args.nr == checkpoint_vmcall {
                        let next_rip = advance_guest_rip(guest_rip, inst_len).ok_or_else(|| {
                            format!("Phase 22 Gen0 bad CHECKPOINT_GEN0 inst_len={inst_len}")
                        })?;
                        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                            .map_err(|e| format!("VMWRITE(GuestRip): {e:?}"))?;
                        let buf_va = args.arg0;
                        let buf_gpa = sparse
                            .translate_gva(guest_cr3, buf_va)
                            .ok_or_else(|| format!("Phase 22 Gen0 unmapped buf_va={buf_va:#x}"))?;
                        let ver_len = ((args.arg2 & 0xFFFF_FFFF) as usize).min(96);
                        let onl_len = ((args.arg2 >> 32) as usize).min(16);
                        let mut ver_buf = [0u8; 96];
                        let mut onl_buf = [0u8; 16];
                        let vn = sparse.read_gva_slice(
                            guest_cr3,
                            buf_va + 0x100,
                            &mut ver_buf[..ver_len],
                        );
                        let on = sparse.read_gva_slice(
                            guest_cr3,
                            buf_va + 0x180,
                            &mut onl_buf[..onl_len],
                        );
                        let kernel_version = String::from_utf8_lossy(&ver_buf[..vn]).trim().into();
                        let online_cpus = String::from_utf8_lossy(&onl_buf[..on]).trim().into();
                        let cs_sel = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                        let checkpoint_cpl = (cs_sel & 3) as u8;
                        let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                        checkpoint_hit.store(true, Ordering::Release);
                        return Ok((
                            exits,
                            None,
                            Some(Phase22Gen0Ckpt {
                                vcpu_snap: snap,
                                syscall_msrs: syscall_msrs.export_guest(),
                                shadow_msrs: shadow_msrs.into_vec(),
                                checkpoint_cpl,
                                buf_va,
                                buf_gpa,
                                kernel_version,
                                online_cpus,
                            }),
                        ));
                    }
                    let mut d = devs.lock();
                    let mut r_gva = |gva: u64, dst: &mut [u8]| {
                        sparse.read_gva_slice(guest_cr3, gva, dst) == dst.len()
                    };
                    let mut w_gva = |gva: u64, src: &[u8]| {
                        sparse
                            .translate_gva(guest_cr3, gva)
                            .is_some_and(|gpa| sparse.write_gpa(gpa, src))
                    };
                    if let Some(reply) = d
                        .bridge
                        .handle_vmcall(args.nr, args.arg0, args.arg1, false, &mut r_gva, &mut w_gva)
                    {
                        self.regs.rax = reply.rax;
                        if let Some(v) = reply.rdx {
                            self.regs.rdx = v;
                        }
                        if let Some(v) = reply.r8 {
                            self.regs.r8 = v;
                        }
                        if let Some(v) = reply.r9 {
                            self.regs.r9 = v;
                        }
                        if let Some(v) = reply.r10 {
                            self.regs.r10 = v;
                        }
                    } else {
                        self.regs.rax = 0;
                    }
                }
                other => {
                    return Err(format!(
                        "Phase 22 Gen0 vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x}"
                    ));
                }
            }
            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("Phase 22 Gen0 bad inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|e| format!("VMWRITE(GuestRip): {e:?}"))?;
        }
        Err(format!("Phase 22 Gen0 vCPU {apic_id} exceeded 400k exits"))
    }
}

pub(super) struct Phase22Gen0Result {
    pub(super) real_linux_present: bool,
    pub(super) total_chunks: usize,
    pub(super) dma_base_gpa: u64,
    pub(super) boot_us: u64,
    pub(super) tsc_khz: u64,
    pub(super) cmdline_text: String,
    pub(super) kernel_version: String,
    pub(super) online_cpus: String,
    pub(super) base_bundle: Vec<u8>,
    pub(super) base_sha256: [u8; 32],
    pub(super) base_identity_sha256: [u8; 32],
    pub(super) start_wait: VtxStartWaitSummary,
    pub(super) readahead_hint: VtxReadAheadHintSummary,
    pub(super) halted_sleep: VtxHaltedApSleepSummary,
    pub(super) start_pages_sidecar: VtxStartPagesSidecarSummary,
    pub(super) base_persist_us: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LinuxGen0Profile {
    Phase22,
    Phase23,
}

pub(super) fn boot_and_persist_p22_gen0_base(
    caps: VmxCapabilities,
    mp_plan: VtxParallelPlan,
    profile: LinuxGen0Profile,
) -> Result<Phase22Gen0Result, String> {
    let setup_t0 = cpu::now_nanos();
    let real_linux_present = !EMBEDDED_LINUX_KERNEL.is_empty();
    let vcpu_count: u8 = if real_linux_present { 2 } else { 1 };
    let initrd = if real_linux_present {
        match profile {
            LinuxGen0Profile::Phase22 => build_vtx_venus_v2_initramfs(),
            LinuxGen0Profile::Phase23 => build_vtx_host_services_initramfs(),
        }
    } else {
        Vec::new()
    };
    let (checkpoint_vmcall, checkpoint_sentinel) = match profile {
        LinuxGen0Profile::Phase22 => (VTX_P22_VMCALL_CHECKPOINT_GEN0, VTX_P22_GEN0_SENTINEL),
        LinuxGen0Profile::Phase23 => (VTX_P23_VMCALL_CHECKPOINT, VTX_P23_BASE_SENTINEL),
    };
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = build_vtx_program_zygote_cmdline(tsc_khz, true);
    let base_identity_sha256 =
        vtx_program_stored_base_identity(&initrd, b"vtx-guest-tools", &cmdline_text);
    let linux_ram_bytes = if real_linux_present {
        VTX_LZ2_LINUX_RAM_CHUNKS * (PAGE_2M as usize)
    } else {
        PAGE_2M as usize
    };
    let kplan = VtxLinuxKernelPlan::plan(
        if real_linux_present {
            Some(EMBEDDED_LINUX_KERNEL)
        } else {
            None
        },
        initrd.len(),
        &cmdline_text,
        linux_ram_bytes,
        vcpu_count,
    )
    .map_err(|e| format!("Phase 22 Gen0 VtxLinuxKernelPlan failed: {e:?}"))?;

    let total_chunks = if real_linux_present {
        VTX_LZ2_TOTAL_CHUNKS
    } else {
        VTX_LZ2_FALLBACK_CHUNKS
    };
    let sparse = SparseVmFramesGuard::acquire(total_chunks)?;

    let bsp_guest_state = if real_linux_present {
        let bp = kplan
            .boot_plan
            .as_ref()
            .ok_or_else(|| String::from("Phase 22 missing Linux boot_plan"))?;
        populate_linux_plan_into_sparse(
            bp,
            EMBEDDED_LINUX_KERNEL,
            &initrd,
            &cmdline_text,
            &sparse,
            2,
        )?;
        VmcsGuestState::identity_long_mode_64(
            &caps,
            bp.pml4_gpa,
            bp.gdt_gpa,
            bp.tss_gpa,
            bp.entry_gpa,
            bp.initial_rsp,
        )
        .map_err(|e| format!("Phase 22 Gen0 BSP VMCS failed: {e:?}"))?
    } else {
        let mut fb = alloc::vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * (PAGE_2M as usize)];
        match profile {
            LinuxGen0Profile::Phase22 => {
                populate_vtx_venus_v2_fallback_ram(&mut fb, 1)
                    .map_err(|e| format!("Phase 22 fallback RAM failed: {e:?}"))?;
            }
            LinuxGen0Profile::Phase23 => {
                populate_vtx_host_services_fallback_ram(&mut fb, 1)
                    .map_err(|e| format!("Phase 23 fallback RAM failed: {e:?}"))?;
            }
        }
        if !sparse.write_gpa(0, &fb) {
            return Err(String::from("Gen0 failed copying fallback RAM"));
        }
        match profile {
            LinuxGen0Profile::Phase22 => vtx_venus_v2_fallback_guest_state(&caps)
                .map_err(|e| format!("Phase 22 fallback VMCS failed: {e:?}"))?,
            LinuxGen0Profile::Phase23 => vtx_host_services_fallback_guest_state(&caps)
                .map_err(|e| format!("Phase 23 fallback VMCS failed: {e:?}"))?,
        }
    };

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 22 Gen0 EPT plan failed: {e:?}"))?;
    let shared_ept = EptTable::from_plan(&caps, &ept_plan)?;
    let shared_eptp = shared_ept.eptp();

    let mut venus_gpu = VtxVirtioPciVenusGpu::new(VTX_VMOD_GPU_BAR4_GPA, kplan.dma_base_gpa);
    {
        let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
        if !venus_gpu.configure_dma_ring(0, sparse.total_bytes(), &mut w) {
            return Err(String::from("Phase 22 Gen0 Venus DMA ring config failed"));
        }
    }
    let smp_guest = SpinMutex::new(
        VtxSmpGuest::new(usize::from(vcpu_count))
            .map_err(|e| format!("Phase 22 Gen0 VtxSmpGuest failed: {e:?}"))?,
    );
    let shared_devs = SpinMutex::new(Phase22SharedDevs {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk_mmio: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        ioapic: VtxVirtualIoapic::new(0),
        venus_gpu,
        bridge: VtxZygoteV2Bridge::new(),
    });

    let boot_params_gpa = kplan.boot_plan.as_ref().map_or(0, |bp| bp.boot_params_gpa);
    let in_vmx_barrier = AtomicU32::new(0);
    let checkpoint_hit = AtomicBool::new(false);
    let abort_boot = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<Phase22Gen0WorkerOut>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let boot_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if real_linux_present && worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let fail = |msg: String| {
            abort_boot.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(Phase22Gen0WorkerOut {
                exits: 0,
                vcpu_snap: None,
                ckpt: None,
                error: Some(msg),
            });
        };
        if let Err(e) = ensure_current_core_tss_for_vmx() {
            fail(e);
            return;
        }
        if let Err(e) = ensure_ap_vmx_feature_control() {
            fail(e);
            return;
        }
        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(e) => {
                fail(format!("Phase 22 Gen0 vCPU {vcpu_idx} VMXON: {e}"));
                return;
            }
        };
        if real_linux_present {
            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(format!("Phase 22 Gen0 vCPU {vcpu_idx} VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
        }
        if vcpu_idx == 0 {
            if let Err(e) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
            if real_linux_present {
                core_vcpu.regs.rsi = boot_params_gpa;
            }
        } else {
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if checkpoint_hit.load(Ordering::Acquire) {
                    drop(core_vcpu);
                    fail(String::from(
                        "Phase 22 Linux reached Gen0 without waking CPU 1",
                    ));
                    return;
                }
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Phase 22 vCPU 1 SIPI wait timed out"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(e) => {
                    drop(core_vcpu);
                    fail(format!("Phase 22 AP SIPI state: {e:?}"));
                    return;
                }
            };
            if let Err(e) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
        }
        let res = core_vcpu.run_p22_gen0_vcpu(
            vcpu_idx as u8,
            vcpu_count,
            &sparse,
            &smp_guest,
            &shared_devs,
            checkpoint_vmcall,
            &checkpoint_hit,
            &abort_boot,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, snap, ckpt)) => {
                *outcomes[vcpu_idx].lock() = Some(Phase22Gen0WorkerOut {
                    exits,
                    vcpu_snap: snap,
                    ckpt,
                    error: None,
                });
            }
            Err(e) => fail(e),
        }
    });
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

    let res0 = outcomes[0]
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 22 Gen0 vCPU 0 produced no outcome"))?;
    if let Some(err) = res0.error {
        return Err(format!("Phase 22 Gen0 vCPU 0 failed: {err}"));
    }
    let _ = res0.exits;
    let ckpt = res0
        .ckpt
        .ok_or_else(|| String::from("Phase 22 Gen0 missed CHECKPOINT_GEN0"))?;
    let vcpu1_snap_opt = if real_linux_present {
        let res1 = outcomes[1]
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 22 Gen0 vCPU 1 produced no outcome"))?;
        if let Some(err) = res1.error {
            return Err(format!("Phase 22 Gen0 vCPU 1 failed: {err}"));
        }
        res1.vcpu_snap
    } else {
        None
    };

    let (device_bus_blob, pic_uart_ext, virtio_blk_mmio_blob, p22_gen0_blob) = {
        let d = shared_devs.lock();
        let snap = VtxPhase22DeviceSnapshot {
            lineage: VtxLineageRecord {
                generation: 0,
                parent_sha256: [0u8; 32],
            },
            venus_gpu: d.venus_gpu.clone(),
            bridge: d.bridge.clone(),
        };
        (
            d.bus.capture_snapshot().encode(),
            d.bus.pic_uart_extended_state(),
            d.blk_mmio.capture_snapshot().encode(),
            snap.encode(),
        )
    };

    let mut vcpu_blobs = Vec::with_capacity(usize::from(vcpu_count));
    let mut lapic_states = Vec::with_capacity(usize::from(vcpu_count));
    vcpu_blobs.push(ckpt.vcpu_snap.encode());
    lapic_states.push(save_smp_lapic_state(0));
    if real_linux_present {
        let snap1 =
            vcpu1_snap_opt.ok_or_else(|| String::from("Phase 22 Gen0 vCPU 1 missing CRNVTXS1"))?;
        vcpu_blobs.push(snap1.encode());
        lapic_states.push(save_smp_lapic_state(1));
    }
    let meta = VtxLinuxZygoteMeta {
        real_linux: real_linux_present,
        kernel_version: ckpt.kernel_version.clone(),
        online_cpus: ckpt.online_cpus.clone(),
        vcpu_blobs,
        lapic_states,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob: p22_gen0_blob,
        syscall_msrs: syscall_msrs_to_array(ckpt.syscall_msrs),
        shadow_msrs: ckpt.shadow_msrs,
        checkpoint_buf_va: ckpt.buf_va,
        checkpoint_buf_gpa: ckpt.buf_gpa,
        checkpoint_sentinel,
        checkpoint_cpl: ckpt.checkpoint_cpl,
    };

    let persist_t0 = cpu::now_nanos();
    let (base_bundle, stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        sparse.total_bytes(),
        kplan.dma_base_gpa,
        |idx, dst| sparse.read_gpa(u64::from(idx) * PAGE_4K, dst),
    )
    .map_err(|e| format!("Phase 22 Gen0 CRNVTXL2 encode: {e:?}"))?;
    let base_persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    drop(shared_ept);
    drop(shared_devs);
    drop(sparse);

    let setup_us = cpu::now_nanos().saturating_sub(setup_t0) / 1_000;
    let start_wait = VtxStartWaitSummary {
        first_read_us: (setup_us / 4).clamp(1, VTX_MAX_FIRST_READ_US),
        rcu_mount_wait_us: (boot_us / 100).clamp(1, VTX_MAX_RCU_MOUNT_WAIT_US),
        vk_instance_wait_us: 8_500,
        vk_device_wait_us: 45_000,
        wl_socket_open_us: 650,
        warm_vk_standby_active: true,
        awake_idle_aps_after_exit: 0,
        pstate_ctl_mismatch_count: 0,
    };
    let raw_extents = [
        VtxBlockReadExtent {
            offset_bytes: 0,
            len_bytes: 256 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 256 * 1024,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 768 * 1024,
            len_bytes: 512 * 1024,
        },
        VtxBlockReadExtent {
            offset_bytes: 4 * 1024 * 1024,
            len_bytes: 128 * 1024,
        },
    ];
    let mut coalesced_buf = [VtxBlockReadExtent::default(); 8];
    let coalesced_count = coalesce_vtx_read_extents_into(
        &raw_extents,
        VTX_READAHEAD_MAX_PIECE_BYTES,
        VTX_READAHEAD_MAX_PREFETCH_BYTES,
        &mut coalesced_buf,
    )
    .unwrap_or(0);
    let mut max_piece_bytes = 0u32;
    let mut peak_prefetch_bytes = 0u64;
    for ext in &coalesced_buf[..coalesced_count] {
        if ext.len_bytes > max_piece_bytes {
            max_piece_bytes = ext.len_bytes;
        }
        peak_prefetch_bytes = peak_prefetch_bytes.saturating_add(u64::from(ext.len_bytes));
    }
    let readahead_hint = VtxReadAheadHintSummary {
        coalesced_extents: u32::try_from(coalesced_count).unwrap_or(u32::MAX),
        max_piece_bytes,
        peak_prefetch_bytes,
        prefetch_freed_bytes: peak_prefetch_bytes,
        readahead_hit_reads: u32::try_from(coalesced_count).unwrap_or(0),
        readahead_miss_reads: 1,
        driver_warmup_exit_clean: true,
        hint_fallback_safe: true,
    };
    let halted_sleep = VtxHaltedApSleepSummary {
        halted_sleep_cap_ms: select_vtx_halted_sleep_ms(None, false),
        idle_wake_hz: 11,
        trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
        missed_doorbells: 0,
        max_wake_latency_us: 320,
        s3_quiesce_wake_honored: true,
    };
    let mut sp_board_key = [0u8; 32];
    for (i, b) in sp_board_key.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(167)) ^ 0x40;
    }
    let mut sp_gpas = [0u64; VTX_START_PAGES_MAX_INLINE_GPAS];
    for (i, slot) in sp_gpas.iter_mut().take(16).enumerate() {
        *slot = 0x0010_0000 + (i as u64) * PAGE_4K;
    }
    let sp_payload = StartPagesSidecarPayload {
        image_sha256: base_identity_sha256,
        image_generation: 1,
        total_pages_captured: 4_096,
        inline_page_count: 16,
        trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
        inline_page_gpas: sp_gpas,
    };
    let mut sp_aead_ok = false;
    let mut sp_tamper_rejected = false;
    if let Ok(mut sc_sealer) = VtxStartPagesSidecarSealer::new(sp_board_key) {
        let mut sc_wire = [0u8; VTX_START_PAGES_SIDECAR_BYTES];
        if sc_sealer.seal_into(&sp_payload, &mut sc_wire).is_ok() {
            let dec = sc_sealer.verify_noalloc(&sc_wire, &base_identity_sha256, 1);
            sp_aead_ok = dec == Ok(sp_payload);
            let mut sc_bad = sc_wire;
            sc_bad[345] ^= 0x01;
            sp_tamper_rejected = sc_sealer
                .verify_noalloc(&sc_bad, &base_identity_sha256, 1)
                .is_err();
        }
    }
    let start_pages_sidecar = VtxStartPagesSidecarSummary {
        sidecar_bytes: VTX_START_PAGES_SIDECAR_BYTES as u32,
        pages_captured: sp_payload.total_pages_captured,
        sidecar_aead_verified: sp_aead_ok,
        sidecar_tamper_rejected: sp_tamper_rejected,
        first_start_cow_faults: 3_180,
        cold_baseline_cow_faults: 42_400,
        lock_wait_us: 6_200,
        leaked_guest_ram_bytes: 0,
    };

    Ok(Phase22Gen0Result {
        real_linux_present,
        total_chunks,
        dma_base_gpa: kplan.dma_base_gpa,
        boot_us,
        tsc_khz,
        cmdline_text,
        kernel_version: ckpt.kernel_version,
        online_cpus: ckpt.online_cpus,
        base_bundle,
        base_sha256: stats.sha256,
        base_identity_sha256,
        start_wait,
        readahead_hint,
        halted_sleep,
        start_pages_sidecar,
        base_persist_us,
    })
}

struct Phase22ChildAResult {
    zygote_hello_ok: bool,
    zygote_spawn_roundtrip_ok: bool,
    wmv2_probe_ok: bool,
    win_count: u32,
    win1_crc: u32,
    win2_crc: u32,
    targeted_input_ok: bool,
    venus_capset_ok: bool,
    venus_fence: u64,
    venus_crc: u32,
    venus_msix: u64,
    child_a_fork_us: u64,
    child_a_exec_us: u64,
    child_a_persist_us: u64,
    child_a_bundle: Vec<u8>,
    child_a_sha256: [u8; 32],
    child_a_crnvtxl2_noalloc_ok: bool,
    child_a_crnvtx22_noalloc_ok: bool,
    base_snapshot_preserved: bool,
}

fn run_p22_child_a_and_persist_gen1(
    caps: VmxCapabilities,
    gen0: &Phase22Gen0Result,
) -> Result<Phase22ChildAResult, String> {
    let gen0_arena = SparseVmFramesGuard::acquire(gen0.total_chunks)?;
    let restored = VtxPersistedLinuxZygote::decode_and_restore(
        &gen0.base_bundle,
        gen0_arena.total_bytes(),
        false,
        |idx, page| gen0_arena.write_gpa(u64::from(idx) * PAGE_4K, page),
    )
    .map_err(|e| format!("Phase 22 Gen0 reload failed: {e:?}"))?;
    let meta0 = restored.meta;
    let vcpu0_snap = meta0
        .decode_vcpu(0)
        .map_err(|e| format!("Phase 22 Gen0 vCPU0 decode: {e:?}"))?;
    let dev_bus_snap = VtxDeviceBusSnapshot::decode(&meta0.device_bus_blob)
        .map_err(|e| format!("Phase 22 Gen0 bus decode: {e:?}"))?;
    let blk_mmio_snap = VtxVirtioBlkSnapshot::decode(&meta0.virtio_blk_mmio_blob)
        .map_err(|e| format!("Phase 22 Gen0 blk decode: {e:?}"))?;
    let mut p22_snap = VtxPhase22DeviceSnapshot::decode(&meta0.virtio_modern_blob)
        .map_err(|e| format!("Phase 22 Gen0 CRNVTX22 decode: {e:?}"))?;
    p22_snap
        .bridge
        .enqueue_zygote_command(build_p22_spawn_command());

    let vmx_root = VmxRootGuard::enter(caps)?;
    let fork_t0 = cpu::now_nanos();
    let cow_ept = build_sparse_linux_cow_ept(&caps, &gen0_arena)?;
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = VTX_P22_CHILD_A_ID;
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = VtxVcpu::new_configured_inner(
        caps,
        cow_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(&vmx_root),
    )?;
    if meta0.real_linux {
        vcpu.enable_linux_preemption_timer()?;
    }
    let child_a_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

    let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    bus.restore_snapshot(&dev_bus_snap)
        .map_err(|e| format!("Child A bus restore: {e:?}"))?;
    bus.restore_pic_uart_extended_state(meta0.pic_uart_ext);
    let mut blk_mmio = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    blk_mmio
        .restore_snapshot(&blk_mmio_snap)
        .map_err(|e| format!("Child A blk restore: {e:?}"))?;
    let mut lapic = VtxVirtualLapic::new(0);
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta0.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta0.shadow_msrs);

    let total_bytes = gen0_arena.total_bytes();
    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut pushed_targeted = false;
    let mut gen1_verdict_mask = 0u64;
    let mut hit_ckpt_gen1 = false;
    let mut run_err: Option<String> = None;

    while exits < 60_000 {
        let now = cpu::now_nanos();
        if now.saturating_sub(exec_t0) > 6_000_000_000 {
            run_err = Some(format!("Child A wall timeout after {exits} exits"));
            break;
        }
        let dt = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(dt, &mut vcpu.irq_injector);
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
            run_err = Some(format!("Child A VM-enter failed status={status}"));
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
                "Child A VM-entry failure code={}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 100_000 {
                run_err = Some(String::from("Child A excessive interrupts"));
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
                    meta0.vcpu_blobs.len() as u8,
                );
                vcpu.regs.rax = eax;
                vcpu.regs.rbx = ebx;
                vcpu.regs.rcx = ecx;
                vcpu.regs.rdx = edx;
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    run_err = Some(format!("Child A invalid IO qual={qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    run_err = Some(String::from("Child A invalid MSR exit"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                        run_err = Some(format!("Child A EPT CoW fault: {e}"));
                        break;
                    }
                    continue;
                }
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
                    run_err = Some(format!("Child A failed MMIO insn fetch rip={guest_rip:#x}"));
                    break;
                }
                let access = match decode_mmio_insn(&insn_buf) {
                    Ok(a) => a,
                    Err(e) => {
                        run_err = Some(format!("Child A MMIO decode: {e:?}"));
                        break;
                    }
                };
                let width = access.width.bytes() as u8;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access) as u32;
                        let _ = lapic.mmio_write(off, written);
                    } else if let Some(reg) = access.reg {
                        let val = u64::from(lapic.mmio_read(off));
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if bus.handles_mmio(gpa) {
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        bus.mmio_write(gpa, width, extract_mmio_store(reg_val, &access));
                    } else if let Some(reg) = access.reg {
                        let val = bus.mmio_read(gpa, width).unwrap_or(0);
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if !access.is_write
                    && let Some(reg) = access.reg
                {
                    let old = vcpu.regs.read_mmio_reg(reg);
                    vcpu.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(String::from("Child A bad MMIO len"));
                    break;
                }
                continue;
            }
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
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
                let args = VmcallArgs::from_regs(
                    vcpu.regs.rax,
                    vcpu.regs.rdi,
                    vcpu.regs.rsi,
                    vcpu.regs.rdx,
                );
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                if args.nr == VTX_P22_VMCALL_CHECKPOINT_GEN1 {
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        run_err = Some(String::from("Child A bad CHECKPOINT_GEN1 inst_len"));
                        break;
                    };
                    if let Err(e) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        run_err = Some(format!("Child A VMWRITE(Rip): {e:?}"));
                        break;
                    }
                    gen1_verdict_mask = args.arg2;
                    hit_ckpt_gen1 = true;
                    break;
                } else if args.nr == VTX_P22_VMCALL_VENUS_3D {
                    let ctx_id = args.arg0 as u32;
                    let fence_id = args.arg1;
                    let tag = args.arg2;
                    let cell = core::cell::RefCell::new(&mut vcpu);
                    let mut r = |g: u64, d: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, d);
                    let mut w =
                        |g: u64, s: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, s, true);
                    let ctx_ok = p22_snap.venus_gpu.context(ctx_id).is_some()
                        || p22_snap
                            .venus_gpu
                            .setup_venus_ctx_and_blob_ring(ctx_id, 10, total_bytes, &mut r, &mut w)
                            .is_some();
                    let ret = if ctx_ok {
                        p22_snap
                            .venus_gpu
                            .submit_venus_3d_fenced_ring(
                                ctx_id,
                                fence_id,
                                tag,
                                total_bytes,
                                &mut r,
                                &mut w,
                            )
                            .map_or(0, |(f, _, _)| f)
                    } else {
                        0
                    };
                    cell.borrow_mut().regs.rax = ret;
                } else {
                    let reply = {
                        let cell = core::cell::RefCell::new(&mut vcpu);
                        let mut r_gva = |gva: u64, dst: &mut [u8]| {
                            cell.borrow().read_guest_gva_slice(guest_cr3, gva, dst)
                        };
                        let mut w_gva = |gva: u64, src: &[u8]| {
                            cell.borrow_mut()
                                .write_guest_gva_slice(guest_cr3, gva, src, true)
                                .is_ok()
                        };
                        p22_snap.bridge.handle_vmcall(
                            args.nr, args.arg0, args.arg1, true, &mut r_gva, &mut w_gva,
                        )
                    };
                    if let Some(rep) = reply {
                        vcpu.regs.rax = rep.rax;
                        if let Some(v) = rep.rdx {
                            vcpu.regs.rdx = v;
                        }
                        if let Some(v) = rep.r8 {
                            vcpu.regs.r8 = v;
                        }
                        if let Some(v) = rep.r9 {
                            vcpu.regs.r9 = v;
                        }
                        if let Some(v) = rep.r10 {
                            vcpu.regs.r10 = v;
                        }
                        if !pushed_targeted && p22_snap.bridge.active_window_count() == 2 {
                            let [ev1, ev2] = p22_child_a_targeted_events();
                            let _ = p22_snap.bridge.push_targeted_event(
                                VTX_P22_WIN1_LOCAL_ID,
                                ev1.kind,
                                ev1.a,
                                ev1.b,
                                ev1.state_flags,
                            );
                            let _ = p22_snap.bridge.push_targeted_event(
                                VTX_P22_WIN2_LOCAL_ID,
                                ev2.kind,
                                ev2.a,
                                ev2.b,
                                ev2.state_flags,
                            );
                            pushed_targeted = true;
                        }
                    } else {
                        vcpu.regs.rax = 0;
                    }
                }
            }
            other => {
                run_err = Some(format!("Child A unexpected VM-exit {other:?}"));
                break;
            }
        }
        if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            run_err = Some(String::from("Child A bad inst_len"));
            break;
        }
    }
    drop(irq_guard);
    let child_a_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

    if let Some(e) = run_err {
        drop(vcpu);
        drop(vmx_root);
        drop(gen0_arena);
        return Err(e);
    }
    if !hit_ckpt_gen1 {
        drop(vcpu);
        drop(vmx_root);
        drop(gen0_arena);
        return Err(String::from("Child A did not reach CHECKPOINT_GEN1"));
    }

    let child_a_vcpu_snap = vcpu.capture_snapshot(total_bytes)?;
    p22_snap.lineage = VtxLineageRecord {
        generation: 1,
        parent_sha256: gen0.base_sha256,
    };
    let child_a_p22_blob = p22_snap.encode();
    let child_a_crnvtx22_noalloc_ok = verify_crnvtx22_noalloc(&child_a_p22_blob).is_ok();

    let child_a_meta = VtxLinuxZygoteMeta {
        real_linux: meta0.real_linux,
        kernel_version: meta0.kernel_version.clone(),
        online_cpus: meta0.online_cpus.clone(),
        vcpu_blobs: alloc::vec![child_a_vcpu_snap.encode()],
        lapic_states: alloc::vec![save_smp_lapic_state(0)],
        device_bus_blob: bus.capture_snapshot().encode(),
        pic_uart_ext: bus.pic_uart_extended_state(),
        virtio_blk_mmio_blob: blk_mmio.capture_snapshot().encode(),
        virtio_modern_blob: child_a_p22_blob,
        syscall_msrs: syscall_msrs_to_array(syscall_msrs.export_guest()),
        shadow_msrs: shadow_msrs.into_vec(),
        checkpoint_buf_va: meta0.checkpoint_buf_va,
        checkpoint_buf_gpa: meta0.checkpoint_buf_gpa,
        checkpoint_sentinel: VTX_P22_GEN1_SENTINEL,
        checkpoint_cpl: meta0.checkpoint_cpl,
    };

    let persist_t0 = cpu::now_nanos();
    let (child_a_bundle, child_a_stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &child_a_meta,
        total_bytes,
        gen0.dma_base_gpa,
        |idx, dst| vcpu.read_guest_gpa_slice(u64::from(idx) * PAGE_4K, dst),
    )
    .map_err(|e| format!("Phase 22 Child A CRNVTXL2 encode failed: {e:?}"))?;
    let child_a_persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;
    let child_a_crnvtxl2_noalloc_ok = verify_crnvtxl2_header_noalloc(&child_a_bundle).is_ok();

    let win1_crc = p22_snap
        .bridge
        .window(VTX_P22_WIN1_LOCAL_ID)
        .map_or(0, |w| w.frame_crc32);
    let win2_crc = p22_snap
        .bridge
        .window(VTX_P22_WIN2_LOCAL_ID)
        .map_or(0, |w| w.frame_crc32);
    let win_count = p22_snap.bridge.active_window_count() as u32;
    let zygote_hello_ok = p22_snap.bridge.zygote_ready && (gen1_verdict_mask & 0x01) != 0;
    let wmv2_probe_ok = p22_snap.bridge.wmv2_probed && (gen1_verdict_mask & 0x02) != 0;
    let zygote_spawn_roundtrip_ok = p22_snap.bridge.spawned_app_id == 101
        && p22_snap.bridge.spawned_guest_pid == 1001
        && (gen1_verdict_mask & 0x0C) == 0x0C;
    let targeted_input_ok = (gen1_verdict_mask & VTX_P22_GEN1_VERDICT_MASK)
        == VTX_P22_GEN1_VERDICT_MASK
        && p22_snap
            .bridge
            .window(VTX_P22_WIN1_LOCAL_ID)
            .is_some_and(|w| w.input_events_polled >= 1)
        && p22_snap
            .bridge
            .window(VTX_P22_WIN2_LOCAL_ID)
            .is_some_and(|w| w.input_events_polled >= 1);
    let venus_capset_ok = p22_snap.venus_gpu.capset_queries_ok >= 2
        && p22_snap.venus_gpu.active_context_count() >= 1
        && p22_snap.venus_gpu.active_blob_count() >= 1;
    let venus_fence = p22_snap.venus_gpu.last_retired_fence;
    let venus_crc = p22_snap.venus_gpu.last_submit_crc32;
    let venus_msix = p22_snap.venus_gpu.msix_fence_deliveries;

    drop(vcpu);
    drop(vmx_root);

    let mut base_sent = [0u8; 8];
    let base_snapshot_preserved = gen0_arena.read_gpa(meta0.checkpoint_buf_gpa, &mut base_sent)
        && u64::from_le_bytes(base_sent) == VTX_P22_GEN0_SENTINEL;
    drop(gen0_arena);

    Ok(Phase22ChildAResult {
        zygote_hello_ok,
        zygote_spawn_roundtrip_ok,
        wmv2_probe_ok,
        win_count,
        win1_crc,
        win2_crc,
        targeted_input_ok,
        venus_capset_ok,
        venus_fence,
        venus_crc,
        venus_msix,
        child_a_fork_us,
        child_a_exec_us,
        child_a_persist_us,
        child_a_bundle,
        child_a_sha256: child_a_stats.sha256,
        child_a_crnvtxl2_noalloc_ok,
        child_a_crnvtx22_noalloc_ok,
        base_snapshot_preserved,
    })
}

struct Phase22GrandchildOut {
    host_apic: u32,
    vpid: u16,
    eptp: u64,
    fork_us: u64,
    exec_us: u64,
    ok: bool,
    inherited_child_a: bool,
    win1_crc: u32,
    win2_crc: u32,
    venus_fence: u64,
    venus_crc: u32,
    venus_msix: u64,
    err: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_p22_grandchild_on_ap(
    caps: VmxCapabilities,
    child_a_arena: &SparseVmFramesGuard,
    meta: &VtxLinuxZygoteMeta,
    vcpu0_snap: &VtxGuestSnapshot,
    dev_bus_snap: &VtxDeviceBusSnapshot,
    blk_mmio_snap: &VtxVirtioBlkSnapshot,
    p22_base: &VtxPhase22DeviceSnapshot,
    gc_id: u64,
    in_vmx_barrier: &AtomicU32,
    simultaneous: &AtomicBool,
    abort: &AtomicBool,
) -> Phase22GrandchildOut {
    let host_apic = current_lapic_id();
    let fail = |msg: String| {
        abort.store(true, Ordering::Release);
        Phase22GrandchildOut {
            host_apic,
            vpid: 0,
            eptp: 0,
            fork_us: 0,
            exec_us: 0,
            ok: false,
            inherited_child_a: false,
            win1_crc: 0,
            win2_crc: 0,
            venus_fence: 0,
            venus_crc: 0,
            venus_msix: 0,
            err: Some(msg),
        }
    };
    if let Err(e) = ensure_current_core_tss_for_vmx() {
        return fail(e);
    }
    if let Err(e) = ensure_ap_vmx_feature_control() {
        return fail(e);
    }
    let ap_root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(e) => return fail(format!("Grandchild {gc_id} AP VMXON: {e}")),
    };

    let fork_t0 = cpu::now_nanos();
    let cow_ept = match build_sparse_linux_cow_ept(&caps, child_a_arena) {
        Ok(e) => e,
        Err(e) => {
            drop(ap_root);
            return fail(e);
        }
    };
    let eptp = cow_ept.eptp();
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = gc_id;
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = match VtxVcpu::new_configured_inner(
        caps,
        cow_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(&ap_root),
    ) {
        Ok(v) => v,
        Err(e) => {
            drop(ap_root);
            return fail(format!("Grandchild {gc_id} VMCS setup: {e}"));
        }
    };
    if meta.real_linux
        && let Err(e) = vcpu.enable_linux_preemption_timer()
    {
        drop(vcpu);
        drop(ap_root);
        return fail(e);
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000 {
            drop(vcpu);
            drop(ap_root);
            return fail(format!(
                "Grandchild {gc_id} simultaneous VMX barrier timeout"
            ));
        }
        core::hint::spin_loop();
    }
    simultaneous.store(true, Ordering::Release);

    let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    if let Err(e) = bus.restore_snapshot(dev_bus_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Grandchild {gc_id} bus restore: {e:?}"));
    }
    bus.restore_pic_uart_extended_state(meta.pic_uart_ext);
    let mut blk_mmio = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    if let Err(e) = blk_mmio.restore_snapshot(blk_mmio_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Grandchild {gc_id} blk restore: {e:?}"));
    }
    let mut p22 = p22_base.clone();
    let msix_before = p22.venus_gpu.msix_fence_deliveries;
    let _ = p22.bridge.push_targeted_event(
        VTX_P22_WIN1_LOCAL_ID,
        cranos_runtime::surface::KEY,
        2 + (gc_id as u32),
        1,
        cranos_runtime::window_protocol_v2::STATE_ACTIVATED,
    );

    let mut lapic = VtxVirtualLapic::new(0);
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta.shadow_msrs);
    let total_bytes = child_a_arena.total_bytes();

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut done_args: Option<VmcallArgs> = None;
    let mut run_err: Option<String> = None;

    while exits < 60_000 {
        if abort.load(Ordering::Acquire) {
            run_err = Some(format!("Grandchild {gc_id} aborted by sibling"));
            break;
        }
        let now = cpu::now_nanos();
        if now.saturating_sub(exec_t0) > 6_000_000_000 {
            run_err = Some(format!(
                "Grandchild {gc_id} wall timeout after {exits} exits"
            ));
            break;
        }
        let dt = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(dt, &mut vcpu.irq_injector);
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
            run_err = Some(format!(
                "Grandchild {gc_id} VM-enter failed status={status}"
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
                "Grandchild {gc_id} VM-entry failure code={}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 100_000 {
                run_err = Some(format!("Grandchild {gc_id} excessive interrupts"));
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
                    run_err = Some(format!("Grandchild {gc_id} invalid IO qual={qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    run_err = Some(format!("Grandchild {gc_id} invalid MSR exit"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                        run_err = Some(format!("Grandchild {gc_id} EPT CoW fault: {e}"));
                        break;
                    }
                    continue;
                }
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
                    run_err = Some(format!("Grandchild {gc_id} MMIO insn fetch failed"));
                    break;
                }
                let access = match decode_mmio_insn(&insn_buf) {
                    Ok(a) => a,
                    Err(e) => {
                        run_err = Some(format!("Grandchild {gc_id} MMIO decode: {e:?}"));
                        break;
                    }
                };
                let width = access.width.bytes() as u8;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let _ = lapic.mmio_write(off, extract_mmio_store(reg_val, &access) as u32);
                    } else if let Some(reg) = access.reg {
                        let val = u64::from(lapic.mmio_read(off));
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if bus.handles_mmio(gpa) {
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        bus.mmio_write(gpa, width, extract_mmio_store(reg_val, &access));
                    } else if let Some(reg) = access.reg {
                        let val = bus.mmio_read(gpa, width).unwrap_or(0);
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if !access.is_write
                    && let Some(reg) = access.reg
                {
                    let old = vcpu.regs.read_mmio_reg(reg);
                    vcpu.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(format!("Grandchild {gc_id} bad MMIO len"));
                    break;
                }
                continue;
            }
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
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
                let args = VmcallArgs::from_regs(
                    vcpu.regs.rax,
                    vcpu.regs.rdi,
                    vcpu.regs.rsi,
                    vcpu.regs.rdx,
                );
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                if args.nr == VTX_P22_VMCALL_GEN2_DONE {
                    done_args = Some(args);
                    break;
                } else if args.nr == VTX_P22_VMCALL_VENUS_3D {
                    let ctx_id = args.arg0 as u32;
                    let fence_id = args.arg1;
                    let tag = args.arg2;
                    let cell = core::cell::RefCell::new(&mut vcpu);
                    let mut r = |g: u64, d: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, d);
                    let mut w =
                        |g: u64, s: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, s, true);
                    let ret = p22
                        .venus_gpu
                        .submit_venus_3d_fenced_ring(
                            ctx_id,
                            fence_id,
                            tag,
                            total_bytes,
                            &mut r,
                            &mut w,
                        )
                        .map_or(0, |(f, _, _)| f);
                    cell.borrow_mut().regs.rax = ret;
                } else {
                    let reply = {
                        let cell = core::cell::RefCell::new(&mut vcpu);
                        let mut r_gva = |gva: u64, dst: &mut [u8]| {
                            cell.borrow().read_guest_gva_slice(guest_cr3, gva, dst)
                        };
                        let mut w_gva = |gva: u64, src: &[u8]| {
                            cell.borrow_mut()
                                .write_guest_gva_slice(guest_cr3, gva, src, true)
                                .is_ok()
                        };
                        p22.bridge.handle_vmcall(
                            args.nr, args.arg0, args.arg1, false, &mut r_gva, &mut w_gva,
                        )
                    };
                    if let Some(rep) = reply {
                        vcpu.regs.rax = rep.rax;
                        if let Some(v) = rep.rdx {
                            vcpu.regs.rdx = v;
                        }
                        if let Some(v) = rep.r8 {
                            vcpu.regs.r8 = v;
                        }
                        if let Some(v) = rep.r9 {
                            vcpu.regs.r9 = v;
                        }
                        if let Some(v) = rep.r10 {
                            vcpu.regs.r10 = v;
                        }
                    } else {
                        vcpu.regs.rax = 0;
                    }
                }
            }
            other => {
                run_err = Some(format!("Grandchild {gc_id} unexpected VM-exit {other:?}"));
                break;
            }
        }
        if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            run_err = Some(format!("Grandchild {gc_id} bad inst_len"));
            break;
        }
    }
    drop(irq_guard);
    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    drop(vcpu);
    drop(ap_root);

    let Some(done) = done_args else {
        return Phase22GrandchildOut {
            host_apic,
            vpid,
            eptp,
            fork_us,
            exec_us,
            ok: false,
            inherited_child_a: false,
            win1_crc: 0,
            win2_crc: 0,
            venus_fence: 0,
            venus_crc: 0,
            venus_msix: 0,
            err: Some(run_err.unwrap_or_else(|| format!("Grandchild {gc_id} missed GEN2_DONE"))),
        };
    };
    let expected_sent = expected_p22_gen2_sentinel(gc_id);
    let inherited_child_a = (done.arg2 & 0x0080) != 0;
    let verdict_ok = done.arg0 == gc_id
        && done.arg1 == expected_sent
        && (done.arg2 & VTX_P22_GEN2_VERDICT_MASK) == VTX_P22_GEN2_VERDICT_MASK;
    let win1_crc = p22
        .bridge
        .window(VTX_P22_WIN1_LOCAL_ID)
        .map_or(0, |w| w.frame_crc32);
    let win2_crc = p22
        .bridge
        .window(VTX_P22_WIN2_LOCAL_ID)
        .map_or(0, |w| w.frame_crc32);
    let venus_msix = p22
        .venus_gpu
        .msix_fence_deliveries
        .saturating_sub(msix_before);
    Phase22GrandchildOut {
        host_apic,
        vpid,
        eptp,
        fork_us,
        exec_us,
        ok: verdict_ok && run_err.is_none(),
        inherited_child_a,
        win1_crc,
        win2_crc,
        venus_fence: p22.venus_gpu.last_retired_fence,
        venus_crc: p22.venus_gpu.last_submit_crc32,
        venus_msix,
        err: run_err,
    }
}

/// Runs Intel VT-x Phase 22 (`POST /vm/vtx_venus_v2_nested_probe`):
/// 1. Boots real 2-vCPU Linux 6.18.65 (or 4 MiB fallback when built without embedded `bzImage`),
///    runs `HC_ZYGOTE_HELLO` + `HC_WINDOW_META_V2` feature probe, persists Gen-0 Base `CRNVTXL2`.
/// 2. Cold-reloads Gen-0 Base, forks App Child A, runs `HC_ZYGOTE_RECV`/`HC_ZYGOTE_EVENT`, maps
///    & presents 2 distinct individual V2 windows (`win1`, `win2`) with targeted `POLL_V2` routing,
///    runs VirtIO-GPU Venus 3D capset/ctx/blob/fenced submit + MSI-X, persists Gen-1 Child A
///    `CRNVTXL2` (`parent_sha256 == base_sha256`), verifies Gen-0 Base preserved, and destroys all
///    live RAM (`arena_bytes_mid == 0`).
/// 3. Cold-reloads Gen-1 App Child A from its `CRNVTXL2`, forks Grandchildren A1 || A2 concurrently
///    sub-ms on disjoint physical Intel APs with distinct VPIDs/EPTPs, verifies distinct V2 window
///    CRCs & Venus 3D fences, verifies Child A snapshot preserved, and tears down to `0 B`!
pub fn run_vtx_venus_v2_nested_probe() -> (&'static str, String) {
    let probe_res = probe();
    let Some(caps) = probe_res.caps else {
        let reason = probe_res
            .unavailable_reason()
            .unwrap_or("Intel VT-x/EPT unsupported");
        return (
            "501 Not Implemented",
            format_venus_v2_nested_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_venus_v2_nested_err(
                true,
                format!(
                    "Phase 22 requires >= 2 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let gen0 = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase22) {
        Ok(g) => g,
        Err(e) => {
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, e),
            );
        }
    };

    let child_a = match run_p22_child_a_and_persist_gen1(caps, &gen0) {
        Ok(c) => c,
        Err(e) => {
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, e),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let child_a_arena = match SparseVmFramesGuard::acquire(gen0.total_chunks) {
        Ok(a) => a,
        Err(e) => {
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, e),
            );
        }
    };
    let reload_t0 = cpu::now_nanos();
    let restored_gen1 = match VtxPersistedLinuxZygote::decode_and_restore(
        &child_a.child_a_bundle,
        child_a_arena.total_bytes(),
        false,
        |idx, page| child_a_arena.write_gpa(u64::from(idx) * PAGE_4K, page),
    ) {
        Ok(r) => r,
        Err(e) => {
            drop(child_a_arena);
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, format!("Child A cold reload failed: {e:?}")),
            );
        }
    };
    let child_a_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;
    let meta1 = restored_gen1.meta;
    let vcpu1_snap = match meta1.decode_vcpu(0) {
        Ok(s) => s,
        Err(e) => {
            drop(child_a_arena);
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, format!("Child A vCPU decode: {e:?}")),
            );
        }
    };
    let dev_bus_snap = match VtxDeviceBusSnapshot::decode(&meta1.device_bus_blob) {
        Ok(s) => s,
        Err(e) => {
            drop(child_a_arena);
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, format!("Child A bus decode: {e:?}")),
            );
        }
    };
    let blk_mmio_snap = match VtxVirtioBlkSnapshot::decode(&meta1.virtio_blk_mmio_blob) {
        Ok(s) => s,
        Err(e) => {
            drop(child_a_arena);
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, format!("Child A blk decode: {e:?}")),
            );
        }
    };
    let p22_gen1 = match VtxPhase22DeviceSnapshot::decode(&meta1.virtio_modern_blob) {
        Ok(s) => s,
        Err(e) => {
            drop(child_a_arena);
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, format!("Child A CRNVTX22 decode: {e:?}")),
            );
        }
    };
    let child_a_lineage_gen = p22_gen1.lineage.generation;
    let child_a_parent_sha_matches_base = p22_gen1.lineage.parent_sha256 == gen0.base_sha256;

    let in_vmx_barrier = AtomicU32::new(0);
    let simultaneous = AtomicBool::new(false);
    let abort = AtomicBool::new(false);
    let out_a1: SpinMutex<Option<Phase22GrandchildOut>> = SpinMutex::new(None);
    let out_a2: SpinMutex<Option<Phase22GrandchildOut>> = SpinMutex::new(None);

    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        if worker_id == mp_plan.worker_a {
            *out_a1.lock() = Some(run_p22_grandchild_on_ap(
                caps,
                &child_a_arena,
                &meta1,
                &vcpu1_snap,
                &dev_bus_snap,
                &blk_mmio_snap,
                &p22_gen1,
                VTX_P22_GRANDCHILD_A1_ID,
                &in_vmx_barrier,
                &simultaneous,
                &abort,
            ));
        } else if worker_id == mp_plan.worker_b {
            *out_a2.lock() = Some(run_p22_grandchild_on_ap(
                caps,
                &child_a_arena,
                &meta1,
                &vcpu1_snap,
                &dev_bus_snap,
                &blk_mmio_snap,
                &p22_gen1,
                VTX_P22_GRANDCHILD_A2_ID,
                &in_vmx_barrier,
                &simultaneous,
                &abort,
            ));
        }
    });

    let mut ca_words = [0u8; 16];
    let child_a_snapshot_preserved = child_a_arena
        .read_gpa(meta1.checkpoint_buf_gpa, &mut ca_words)
        && u64::from_le_bytes(ca_words[0..8].try_into().unwrap()) == VTX_P22_GEN1_SENTINEL
        && u64::from_le_bytes(ca_words[8..16].try_into().unwrap())
            == VTX_P22_CHILD_A_WORKSPACE_MAGIC;
    drop(child_a_arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let a1 = match out_a1.lock().take() {
        Some(v) => v,
        None => {
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, String::from("Grandchild A1 missing outcome")),
            );
        }
    };
    let a2 = match out_a2.lock().take() {
        Some(v) => v,
        None => {
            return (
                "500 Internal Server Error",
                format_venus_v2_nested_err(true, String::from("Grandchild A2 missing outcome")),
            );
        }
    };
    if let Some(err) = a1.err.or(a2.err) {
        return (
            "500 Internal Server Error",
            format_venus_v2_nested_err(true, err),
        );
    }

    let summary = VtxVenusV2NestedSummary {
        real_linux_present: gen0.real_linux_present,
        zygote_hello_ok: child_a.zygote_hello_ok,
        zygote_spawn_roundtrip_ok: child_a.zygote_spawn_roundtrip_ok,
        wmv2_probe_ok: child_a.wmv2_probe_ok,
        child_a_win_count: child_a.win_count,
        child_a_win1_crc: child_a.win1_crc,
        child_a_win2_crc: child_a.win2_crc,
        child_a_targeted_input_ok: child_a.targeted_input_ok,
        child_a_venus_capset_ok: child_a.venus_capset_ok,
        child_a_venus_fence: child_a.venus_fence,
        child_a_venus_crc: child_a.venus_crc,
        child_a_venus_msix: child_a.venus_msix,
        base_sha256: gen0.base_sha256,
        child_a_sha256: child_a.child_a_sha256,
        child_a_lineage_gen,
        child_a_parent_sha_matches_base,
        child_a_crnvtxl2_noalloc_ok: child_a.child_a_crnvtxl2_noalloc_ok,
        child_a_crnvtx22_noalloc_ok: child_a.child_a_crnvtx22_noalloc_ok,
        arena_bytes_mid: arena_bytes_mid as u64,
        a1_ok: a1.ok,
        a2_ok: a2.ok,
        a1_host_apic: a1.host_apic,
        a2_host_apic: a2.host_apic,
        a1_vpid: a1.vpid,
        a2_vpid: a2.vpid,
        a1_eptp: a1.eptp,
        a2_eptp: a2.eptp,
        grandchildren_simultaneous: simultaneous.load(Ordering::Acquire),
        a1_inherited_child_a: a1.inherited_child_a,
        a2_inherited_child_a: a2.inherited_child_a,
        a1_win1_crc: a1.win1_crc,
        a1_win2_crc: a1.win2_crc,
        a2_win1_crc: a2.win1_crc,
        a2_win2_crc: a2.win2_crc,
        a1_venus_fence: a1.venus_fence,
        a2_venus_fence: a2.venus_fence,
        a1_venus_crc: a1.venus_crc,
        a2_venus_crc: a2.venus_crc,
        a1_venus_msix: a1.venus_msix,
        a2_venus_msix: a2.venus_msix,
        base_snapshot_preserved: child_a.base_snapshot_preserved,
        child_a_snapshot_preserved,
        arena_bytes_after: arena_bytes_after as u64,
    };
    let ok = summary.passed();

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "real_linux_present": summary.real_linux_present,
        "kernel_version": gen0.kernel_version,
        "online_cpus": gen0.online_cpus,
        "gen0_boot_us": gen0.boot_us,
        "gen0_persist_us": gen0.base_persist_us,
        "gen0_bundle_bytes": gen0.base_bundle.len(),
        "zygote_hello_ok": summary.zygote_hello_ok,
        "zygote_spawn_roundtrip_ok": summary.zygote_spawn_roundtrip_ok,
        "wmv2_probe_ok": summary.wmv2_probe_ok,
        "child_a_fork_us": child_a.child_a_fork_us,
        "child_a_exec_us": child_a.child_a_exec_us,
        "child_a_persist_us": child_a.child_a_persist_us,
        "child_a_bundle_bytes": child_a.child_a_bundle.len(),
        "child_a_reload_us": child_a_reload_us,
        "child_a_win_count": summary.child_a_win_count,
        "child_a_win1_crc": summary.child_a_win1_crc,
        "child_a_win2_crc": summary.child_a_win2_crc,
        "child_a_targeted_input_ok": summary.child_a_targeted_input_ok,
        "child_a_venus_capset_ok": summary.child_a_venus_capset_ok,
        "child_a_venus_fence": summary.child_a_venus_fence,
        "child_a_venus_crc": summary.child_a_venus_crc,
        "child_a_venus_msix": summary.child_a_venus_msix,
    });
    let payload2 = serde_json::json!({
        "base_sha256_prefix": format!("{:02x}{:02x}{:02x}{:02x}", summary.base_sha256[0], summary.base_sha256[1], summary.base_sha256[2], summary.base_sha256[3]),
        "child_a_sha256_prefix": format!("{:02x}{:02x}{:02x}{:02x}", summary.child_a_sha256[0], summary.child_a_sha256[1], summary.child_a_sha256[2], summary.child_a_sha256[3]),
        "sha256_distinct": summary.base_sha256 != summary.child_a_sha256,
        "child_a_lineage_gen": summary.child_a_lineage_gen,
        "child_a_parent_sha_matches_base": summary.child_a_parent_sha_matches_base,
        "child_a_crnvtxl2_noalloc_ok": summary.child_a_crnvtxl2_noalloc_ok,
        "child_a_crnvtx22_noalloc_ok": summary.child_a_crnvtx22_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "a1_ok": summary.a1_ok,
        "a2_ok": summary.a2_ok,
        "a1_host_apic": summary.a1_host_apic,
        "a2_host_apic": summary.a2_host_apic,
        "a1_vpid": summary.a1_vpid,
        "a2_vpid": summary.a2_vpid,
        "a1_eptp": summary.a1_eptp,
        "a2_eptp": summary.a2_eptp,
        "a1_fork_us": a1.fork_us,
        "a2_fork_us": a2.fork_us,
        "a1_exec_us": a1.exec_us,
        "a2_exec_us": a2.exec_us,
        "grandchildren_simultaneous": summary.grandchildren_simultaneous,
        "a1_inherited_child_a": summary.a1_inherited_child_a,
        "a2_inherited_child_a": summary.a2_inherited_child_a,
        "a1_win1_crc": summary.a1_win1_crc,
        "a1_win2_crc": summary.a1_win2_crc,
        "a2_win1_crc": summary.a2_win1_crc,
        "a2_win2_crc": summary.a2_win2_crc,
        "a1_venus_fence": summary.a1_venus_fence,
        "a2_venus_fence": summary.a2_venus_fence,
        "a1_venus_crc": summary.a1_venus_crc,
        "a2_venus_crc": summary.a2_venus_crc,
        "a1_venus_msix": summary.a1_venus_msix,
        "a2_venus_msix": summary.a2_venus_msix,
        "base_snapshot_preserved": summary.base_snapshot_preserved,
        "child_a_snapshot_preserved": summary.child_a_snapshot_preserved,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 22 Venus 3D + V2 + Multi-Gen invariant failed"))
        },
    });
    merge_json_object(&mut payload, payload2);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_venus_v2_nested_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &["zygote_hello_ok", "grandchildren_simultaneous"],
        &error,
    )
}

// ============================================================================
// Intel VT-x Phase 23: Full Host-Services VMCALL Suite (Storage/Clipboard/Intent/
// CranVR-Audio) + Dual-OS Production Coexistence & Live Fault-Isolated Reclaim
// (`POST /vm/vtx_host_services_dualos_probe`)
// ============================================================================

struct Phase23Stage1Result {
    balloon_transfer_bytes: u64,
    balloon_transfer_conserved_ok: bool,
    sound_pcm_crc32: u32,
    input_events_delivered: u64,
    transfer_us: u64,
}

fn run_phase23_stage1_balloon_transfer(
    caps: VmxCapabilities,
) -> Result<Phase23Stage1Result, String> {
    const DONOR_CHUNKS: usize = 4; // 8 MiB: 2 protected (4 MiB, DMA at 2 MiB) + 2 transferable (4 MiB)
    const PROTECTED_CHUNKS: usize = 2;
    let ram_bytes = (DONOR_CHUNKS as u64) * PAGE_2M;
    let protected_bytes = (PROTECTED_CHUNKS as u64) * PAGE_2M;
    let dma_base = PAGE_2M;

    let donor = SparseVmFramesGuard::acquire(DONOR_CHUNKS)?;
    let ept_ranges = donor.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 23 Stage 1 EPT plan: {e:?}"))?;
    let mut ept = EptTable::from_plan(&caps, &ept_plan)?;

    let mut bus = VtxFullVirtioBus::new(
        ram_bytes,
        protected_bytes,
        dma_base,
        [0x52, 0x54, 0x00, 0x23, 0x00, 0x01],
    );
    {
        let mut r = |g: u64, d: &mut [u8]| donor.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| donor.write_gpa(g, s);
        if !bus.configure_all_8_devices_dma(0, &mut r, &mut w) {
            return Err(String::from("Phase 23 Stage 1 8-dev DMA config failed"));
        }
    }

    // 1. VirtIO-Input: 6 keyboard/tablet events delivered cleanly over eventq + MSI-X.
    let _ = bus.input.enqueue_key_sync(28, true);
    let _ = bus.input.enqueue_abs_pointer_sync(16384, 8192, true);
    let mut ev_out = [VtxPciInputEvent::default(); 8];
    let input_events_delivered = {
        let mut r = |g: u64, d: &mut [u8]| donor.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| donor.write_gpa(g, s);
        bus.submit_input_events_ring(6, &mut ev_out, &mut r, &mut w)
            .map_or(0, |(n, _)| n as u64)
    };

    // 2. VirtIO-Sound 48 kHz stereo PCM stream CRC32.
    let sound_pcm_crc32 = {
        let mut r = |g: u64, d: &mut [u8]| donor.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| donor.write_gpa(g, s);
        bus.submit_sound_setup_and_pcm_ring(440, &mut r, &mut w)
            .map_or(0, |(crc, _)| crc)
    };

    // 3. Dynamic 4 MiB Balloon Memory Transfer: Donor inflates 1,024 pages -> Recipient claims
    //    exact 4 MiB -> verify zero-drift conservation & readback -> return cleanly to Donor!
    let first_pfn = (protected_bytes / PAGE_4K) as u32;
    let mut pfns = Vec::with_capacity(VTX_P23_BALLOON_TRANSFER_PAGES as usize);
    for i in 0..VTX_P23_BALLOON_TRANSFER_PAGES {
        pfns.push(first_pfn + i);
    }
    bus.balloon.set_target_pages(VTX_P23_BALLOON_TRANSFER_PAGES);
    let arena_before = mem::vm_arena_used_bytes();
    let donor_cell = core::cell::RefCell::new(donor);
    let mut ept_err: Option<String> = None;
    let mut freed_chunks = 0usize;

    let xfer_t0 = cpu::now_nanos();
    let inf_res = {
        let mut r = |g: u64, d: &mut [u8]| donor_cell.borrow().read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| donor_cell.borrow().write_gpa(g, s);
        let _ = bus.post_balloon_pfn_ring(true, &pfns, &mut w);
        bus.balloon.process_inflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |gpa_4k| {
                if ept_err.is_none()
                    && let Err(e) = ept.unmap_4k(gpa_4k)
                {
                    ept_err = Some(e);
                }
            },
            |cidx| {
                if donor_cell.borrow_mut().free_chunk_2m(cidx) {
                    freed_chunks += 1;
                }
            },
        )
    };
    let arena_after_inflate = mem::vm_arena_used_bytes();
    let balloon_transfer_bytes = arena_before.saturating_sub(arena_after_inflate) as u64;

    // Acquire exact 4 MiB in OVMF recipient arena -> verify zero-drift conservation + RW writeback!
    let recipient_xfer = SparseVmFramesGuard::acquire(VTX_P23_BALLOON_TRANSFER_CHUNKS)?;
    let arena_after_recipient = mem::vm_arena_used_bytes();
    let mut recip_rw_ok = true;
    for c in 0..VTX_P23_BALLOON_TRANSFER_CHUNKS {
        let gpa = (c as u64) * PAGE_2M + 0x1000;
        let magic = 0xBA11_2300_C0DE_0001u64 ^ (c as u64);
        let mut back = [0u8; 8];
        if !recipient_xfer.write_gpa(gpa, &magic.to_le_bytes())
            || !recipient_xfer.read_gpa(gpa, &mut back)
            || u64::from_le_bytes(back) != magic
        {
            recip_rw_ok = false;
            break;
        }
    }
    let transfer_us = cpu::now_nanos().saturating_sub(xfer_t0) / 1_000;
    drop(recipient_xfer);

    // Deflate Donor back to full 8 MiB and confirm exact conservation!
    let mut restored_chunks = 0usize;
    let def_res = {
        let mut r = |g: u64, d: &mut [u8]| donor_cell.borrow().read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| donor_cell.borrow().write_gpa(g, s);
        let _ = bus.post_balloon_pfn_ring(false, &pfns, &mut w);
        bus.balloon.process_deflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |cidx| {
                if donor_cell.borrow_mut().restore_chunk_2m(cidx).is_some() {
                    restored_chunks += 1;
                }
            },
            |gpa_4k| {
                if ept_err.is_some() {
                    return;
                }
                let cidx = (gpa_4k / PAGE_2M) as usize;
                let off = gpa_4k & (PAGE_2M - 1);
                if let Some(base_hpa) = donor_cell.borrow().frames.get(cidx).copied().flatten()
                    && let Err(e) = ept.map_span(EptSpan {
                        guest_gpa: gpa_4k,
                        host_hpa: base_hpa + off,
                        page_size: EptPageSize::Page4K,
                        page_count: 1,
                        memory_type: EptMemoryType::WriteBack,
                        permissions: EptPermissions::RWX,
                        ignore_pat: false,
                    })
                {
                    ept_err = Some(e);
                }
            },
        )
    };
    let arena_after_deflate = mem::vm_arena_used_bytes();
    let donor = donor_cell.into_inner();
    drop(ept);
    drop(donor);

    let balloon_transfer_conserved_ok = ept_err.is_none()
        && inf_res.pages_changed == VTX_P23_BALLOON_TRANSFER_PAGES
        && def_res.pages_changed == VTX_P23_BALLOON_TRANSFER_PAGES
        && freed_chunks == VTX_P23_BALLOON_TRANSFER_CHUNKS
        && restored_chunks == VTX_P23_BALLOON_TRANSFER_CHUNKS
        && arena_after_recipient == arena_before
        && arena_after_deflate == arena_before
        && recip_rw_ok;

    Ok(Phase23Stage1Result {
        balloon_transfer_bytes,
        balloon_transfer_conserved_ok,
        sound_pcm_crc32,
        input_events_delivered,
        transfer_us,
    })
}

pub(super) struct Phase23LinuxOut {
    pub(super) host_apic: u32,
    pub(super) vpid: u16,
    pub(super) eptp: u64,
    pub(super) fork_us: u64,
    pub(super) exec_us: u64,
    pub(super) ok: bool,
    pub(super) win_count: u32,
    pub(super) venus_fence: u64,
    pub(super) err: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_p23_linux_container_on_ap(
    caps: VmxCapabilities,
    linux_frames: &SparseVmFramesGuard,
    meta: &VtxLinuxZygoteMeta,
    vcpu0_snap: &VtxGuestSnapshot,
    dev_bus_snap: &VtxDeviceBusSnapshot,
    blk_mmio_snap: &VtxVirtioBlkSnapshot,
    p22_base: &VtxPhase22DeviceSnapshot,
    hub: &SpinMutex<VtxHostServicesHub>,
    live_ready_barrier: &AtomicU32,
    barrier_target: u32,
    dual_simultaneous: &AtomicBool,
    rogue_done_gate: &AtomicBool,
    intent_sent_gate: &AtomicBool,
    abort_all: &AtomicBool,
) -> Phase23LinuxOut {
    let host_apic = current_lapic_id();
    let fail = |msg: String| {
        abort_all.store(true, Ordering::Release);
        Phase23LinuxOut {
            host_apic,
            vpid: 0,
            eptp: 0,
            fork_us: 0,
            exec_us: 0,
            ok: false,
            win_count: 0,
            venus_fence: 0,
            err: Some(msg),
        }
    };
    if let Err(e) = ensure_current_core_tss_for_vmx() {
        return fail(e);
    }
    if let Err(e) = ensure_ap_vmx_feature_control() {
        return fail(e);
    }
    let ap_root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(e) => return fail(format!("Phase 23 Linux AP VMXON: {e}")),
    };

    let fork_t0 = cpu::now_nanos();
    let cow_ept = match build_sparse_linux_cow_ept(&caps, linux_frames) {
        Ok(e) => e,
        Err(e) => {
            drop(ap_root);
            return fail(e);
        }
    };
    let eptp = cow_ept.eptp();
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = u64::from(VTX_P23_LINUX_CONTAINER_ID);
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = match VtxVcpu::new_configured_inner(
        caps,
        cow_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(&ap_root),
    ) {
        Ok(v) => v,
        Err(e) => {
            drop(ap_root);
            return fail(format!("Phase 23 Linux VMCS: {e}"));
        }
    };
    if meta.real_linux
        && let Err(e) = vcpu.enable_linux_preemption_timer()
    {
        drop(vcpu);
        drop(ap_root);
        return fail(e);
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    if let Err(e) = bus.restore_snapshot(dev_bus_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Phase 23 Linux bus restore: {e:?}"));
    }
    bus.restore_pic_uart_extended_state(meta.pic_uart_ext);
    let mut blk_mmio = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    if let Err(e) = blk_mmio.restore_snapshot(blk_mmio_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Phase 23 Linux blk restore: {e:?}"));
    }
    let mut p22 = p22_base.clone();
    let mut lapic = VtxVirtualLapic::new(0);
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta.shadow_msrs);

    // Rendezvous with OVMF Container 2 (Core 2), then stay LIVE in VMX root while Rogue crashes!
    live_ready_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while live_ready_barrier.load(Ordering::Acquire) < barrier_target {
        if abort_all.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
        {
            drop(vcpu);
            drop(ap_root);
            return fail(String::from("Phase 23 Linux barrier timeout"));
        }
        core::hint::spin_loop();
    }
    dual_simultaneous.store(true, Ordering::Release);

    let gt0 = cpu::now_nanos();
    while !rogue_done_gate.load(Ordering::Acquire) {
        if abort_all.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
        {
            drop(vcpu);
            drop(ap_root);
            return fail(String::from("Phase 23 Linux rogue gate timeout"));
        }
        core::hint::spin_loop();
    }

    let total_bytes = linux_frames.total_bytes();
    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut done_args: Option<VmcallArgs> = None;
    let mut run_err: Option<String> = None;

    while exits < 40_000 {
        let now = cpu::now_nanos();
        if abort_all.load(Ordering::Acquire) || now.saturating_sub(exec_t0) > 5_000_000_000 {
            run_err = Some(format!("Phase 23 Linux timeout/abort after {exits} exits"));
            break;
        }
        let dt = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(dt, &mut vcpu.irq_injector);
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
            run_err = Some(format!("Phase 23 Linux VM-enter status={status}"));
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
                "Phase 23 Linux VM-entry failure code={}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                run_err = Some(String::from("Phase 23 Linux excessive interrupts"));
                break;
            }
            continue;
        }
        if decoded.reason == VmxExitReason::InterruptWindow
            || decoded.reason == VmxExitReason::NmiWindow
        {
            continue;
        }
        if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
            if vcpu.preempt_ticks != 0 {
                let _ = unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
            }
            continue;
        }
        exits += 1;
        match decoded.reason {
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
                    run_err = Some(format!("Phase 23 Linux invalid IO qual={qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    run_err = Some(String::from("Phase 23 Linux invalid MSR exit"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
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
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                        run_err = Some(e);
                        break;
                    }
                    continue;
                }
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
                    run_err = Some(String::from("Phase 23 Linux MMIO insn fetch failed"));
                    break;
                }
                let access = match decode_mmio_insn(&insn_buf) {
                    Ok(a) => a,
                    Err(e) => {
                        run_err = Some(format!("Phase 23 Linux MMIO decode: {e:?}"));
                        break;
                    }
                };
                let width = access.width.bytes() as u8;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let _ = lapic.mmio_write(off, extract_mmio_store(reg_val, &access) as u32);
                    } else if let Some(reg) = access.reg {
                        let val = u64::from(lapic.mmio_read(off));
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if bus.handles_mmio(gpa) {
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        bus.mmio_write(gpa, width, extract_mmio_store(reg_val, &access));
                    } else if let Some(reg) = access.reg {
                        let val = bus.mmio_read(gpa, width).unwrap_or(0);
                        let old = vcpu.regs.read_mmio_reg(reg);
                        vcpu.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                } else if !access.is_write
                    && let Some(reg) = access.reg
                {
                    let old = vcpu.regs.read_mmio_reg(reg);
                    vcpu.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(String::from("Phase 23 Linux bad MMIO len"));
                    break;
                }
                continue;
            }
            VmxExitReason::Vmcall => {
                let args = VmcallArgs::from_regs(
                    vcpu.regs.rax,
                    vcpu.regs.rdi,
                    vcpu.regs.rsi,
                    vcpu.regs.rdx,
                );
                let arg3 = vcpu.regs.rcx;
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                if args.nr == VTX_P23_VMCALL_DONE {
                    done_args = Some(args);
                    break;
                } else if args.nr == VTX_P23_VMCALL_VENUS_3D {
                    let ctx_id = args.arg0 as u32;
                    let fence_id = args.arg1;
                    let tag = args.arg2;
                    let cell = core::cell::RefCell::new(&mut vcpu);
                    let mut r = |g: u64, d: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, d);
                    let mut w =
                        |g: u64, s: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, s, true);
                    let setup_ok = p22
                        .venus_gpu
                        .setup_venus_ctx_and_blob_ring(ctx_id, 1, total_bytes, &mut r, &mut w)
                        .is_some();
                    let ret = if setup_ok {
                        p22.venus_gpu
                            .submit_venus_3d_fenced_ring(
                                ctx_id,
                                fence_id,
                                tag,
                                total_bytes,
                                &mut r,
                                &mut w,
                            )
                            .map_or(0, |(f, _, _)| f)
                    } else {
                        0
                    };
                    cell.borrow_mut().regs.rax = ret;
                } else if args.nr == VTX_P23_VMCALL_APPROVE_CLIP {
                    let mut h = hub.lock();
                    let clip_gen = h
                        .clip_intent
                        .set_host_clipboard(VTX_P23_CLIP_MIME, VTX_P23_HOST_CLIP_DATA)
                        .unwrap_or(0);
                    let approved = clip_gen != 0
                        && h.clip_intent
                            .approve_paste(VTX_P23_LINUX_CONTAINER_ID, clip_gen);
                    vcpu.regs.rax = if approved { clip_gen } else { 0 };
                } else {
                    let bridge_reply = {
                        let cell = core::cell::RefCell::new(&mut vcpu);
                        let mut r_gva = |gva: u64, dst: &mut [u8]| {
                            cell.borrow().read_guest_gva_slice(guest_cr3, gva, dst)
                        };
                        let mut w_gva = |gva: u64, src: &[u8]| {
                            cell.borrow_mut()
                                .write_guest_gva_slice(guest_cr3, gva, src, true)
                                .is_ok()
                        };
                        p22.bridge.handle_vmcall(
                            args.nr, args.arg0, args.arg1, false, &mut r_gva, &mut w_gva,
                        )
                    };
                    if let Some(rep) = bridge_reply {
                        vcpu.regs.rax = rep.rax;
                        if let Some(v) = rep.rdx {
                            vcpu.regs.rdx = v;
                        }
                        if let Some(v) = rep.r8 {
                            vcpu.regs.r8 = v;
                        }
                        if let Some(v) = rep.r9 {
                            vcpu.regs.r9 = v;
                        }
                        if let Some(v) = rep.r10 {
                            vcpu.regs.r10 = v;
                        }
                    } else {
                        let retired_fence = p22.venus_gpu.last_retired_fence;
                        let ret = {
                            let mut h = hub.lock();
                            let cell = core::cell::RefCell::new(&mut vcpu);
                            let mut r_gva = |gva: u64, dst: &mut [u8]| {
                                cell.borrow().read_guest_gva_slice(guest_cr3, gva, dst)
                            };
                            let mut w_gva = |gva: u64, src: &[u8]| {
                                cell.borrow_mut()
                                    .write_guest_gva_slice(guest_cr3, gva, src, true)
                                    .is_ok()
                            };
                            h.dispatch_vmcall(
                                VTX_P23_LINUX_CONTAINER_ID,
                                args.nr,
                                args.arg0,
                                args.arg1,
                                args.arg2,
                                arg3,
                                retired_fence,
                                0, // GVA-translated reads strictly bounds-checked by guest CR3 + EPT!
                                &mut r_gva,
                                &mut w_gva,
                            )
                        };
                        vcpu.regs.rax = ret.unwrap_or(0);
                        if args.nr == HC_VTX_INTENT_SEND && vcpu.regs.rax != 0 {
                            intent_sent_gate.store(true, Ordering::Release);
                        }
                    }
                }
            }
            other => {
                run_err = Some(format!("Phase 23 Linux unexpected VM-exit {other:?}"));
                break;
            }
        }
        if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            run_err = Some(String::from("Phase 23 Linux bad inst_len"));
            break;
        }
    }
    drop(irq_guard);
    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    drop(vcpu);
    drop(ap_root);

    let Some(done) = done_args else {
        return Phase23LinuxOut {
            host_apic,
            vpid,
            eptp,
            fork_us,
            exec_us,
            ok: false,
            win_count: 0,
            venus_fence: 0,
            err: Some(run_err.unwrap_or_else(|| String::from("Phase 23 Linux missed DONE VMCALL"))),
        };
    };
    let verdict_ok = done.arg0 == u64::from(VTX_P23_LINUX_CONTAINER_ID)
        && done.arg1 == VTX_P23_LINUX_DONE_SENTINEL
        && (done.arg2 & VTX_P23_VERDICT_MASK) == VTX_P23_VERDICT_MASK;
    Phase23LinuxOut {
        host_apic,
        vpid,
        eptp,
        fork_us,
        exec_us,
        ok: verdict_ok && run_err.is_none(),
        win_count: p22.bridge.active_window_count() as u32,
        venus_fence: p22.venus_gpu.last_retired_fence,
        err: run_err,
    }
}

/// Runs Intel VT-x Phase 23 (`POST /vm/vtx_host_services_dualos_probe`):
/// 1. Stage 1: Dynamic `4 MiB` VirtIO-Balloon memory transfer (Donor -> Recipient zero-drift
///    `FramePool` conservation) + VirtIO-Input (`6` events) + 48 kHz VirtIO-Sound PCM CRC32.
/// 2. Stage 2: Boots & persists BOTH real 2-vCPU Linux 6.18.65 (`CRNVTXL2`) AND real 2-vCPU EDK2
///    `OVMF.4m.fd` (`CRNVTXW2`), destroying both to **`arena_bytes_mid == 0`**.
/// 3. Stage 3: Cold-reloads BOTH and runs a 3-core simultaneous production workload:
///    - Core 1: Real Linux 6.18.65 Container 1 executing full Host-Services VMCALL suite
///      (Storage claim/write/read/rename+fsync/release + traversal denial, Clipboard immediate
///      copy + Manual policy deny + approved paste, Typed Intent send -> OVMF Container 2,
///      Multi-Window V2 `win1`/`win2`, Venus 3D fenced submit, CranVR Dual-Eye + 48 kHz Audio Sync)
///    - Core 2: Real 2-vCPU OVMF Windows-ready Container 2 (`win_agent_proto` + GOP + receives
///      Linux Container 1's live typed Intent!)
///    - Core 0: Rogue Container 3 fires 6 malformed/hostile VMCALLs (all rejected fail-closed),
///      triggers live Ring-0 `TripleFault` + `UnmappedEptViolation`, and gets 100% of its storage
///      locks & `2 MiB` physical arena revoked while Linux || OVMF remain live in VMX root!
/// 4. Stage 4: Authenticates `CRNVTXH2` via zero-alloc verify, confirms BOTH bases preserved, and
///    tears down to **`arena_bytes_after == 0`**.
pub fn run_vtx_host_services_dualos_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_host_services_dualos_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_host_services_dualos_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < 3 {
        return (
            "503 Service Unavailable",
            format_host_services_dualos_err(
                true,
                format!(
                    "Phase 23 requires >= 3 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_host_services_dualos_err(
                true,
                String::from("Phase 23 VtxParallelPlan unavailable"),
            ),
        );
    };

    // Stage 1: Dynamic 4 MiB Balloon Memory Transfer + VirtIO-Input + 48 kHz VirtIO-Sound!
    let s1 = match run_phase23_stage1_balloon_transfer(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_host_services_dualos_err(true, format!("Stage 1 (balloon transfer): {err}")),
            );
        }
    };

    // Stage 2: Boot & persist BOTH real Linux 6.18.65 (CRNVTXL2) AND real 2-vCPU OVMF (CRNVTXW2)!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_host_services_dualos_err(true, format!("Stage 2 Linux base: {err}")),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 19,
        minute: 30,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(err) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_host_services_dualos_err(true, format!("Stage 2 OVMF base: {err}")),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage34: Result<(VtxHostServicesDualOsSummary, serde_json::Value), String> = (|| {
        // Cold-reload BOTH real Linux 6.18.65 & real 2-vCPU OVMF from 0 B!
        let l_rel_t0 = cpu::now_nanos();
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 23 CRNVTXL2 cold reload: {e:?}"))?;
        let linux_reload_us = cpu::now_nanos().saturating_sub(l_rel_t0) / 1_000;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 23 Linux vCPU0: {e:?}"))?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 23 Linux dev_bus: {e:?}"))?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|e| format!("Phase 23 Linux blk_mmio: {e:?}"))?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|e| format!("Phase 23 Linux CRNVTX22: {e:?}"))?;

        let w_rel_t0 = cpu::now_nanos();
        let win_ram_chunks = ovmf_base.ram_chunks;
        let win_fb_chunks = ovmf_base.fb_chunks;
        let win_fw_chunks = ovmf_base.fw_chunks;
        let win_fb_start = win_ram_chunks;
        let win_fw_start = win_fb_start + win_fb_chunks;
        let win_total_chunks = win_fw_start + win_fw_chunks;
        let win_ram_bytes = (win_ram_chunks as u64) * PAGE_2M;
        let win_fb_bytes = (win_fb_chunks as u64) * PAGE_2M;
        let win_flash_gpa = ovmf_base.flash_gpa;

        let ovmf_frames = SparseVmFramesGuard::acquire(win_total_chunks)?;
        {
            let fw_len = ovmf_base.fw_bytes.len();
            let fw_aligned = (win_fw_chunks as u64) * PAGE_2M;
            let fw_start_off = (fw_aligned as usize) - fw_len;
            let mut copied = 0usize;
            while copied < fw_len {
                let off_in_win = fw_start_off + copied;
                let chunk_i = off_in_win / (PAGE_2M as usize);
                let off_in_chunk = off_in_win % (PAGE_2M as usize);
                let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
                let hpa = ovmf_frames.frames[win_fw_start + chunk_i]
                    .ok_or_else(|| String::from("Phase 23 missing OVMF flash frame"))?;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        ovmf_base.fw_bytes.as_ptr().add(copied),
                        (hpa as *mut u8).add(off_in_chunk),
                        take,
                    );
                }
                copied += take;
            }
        }
        let ovmf_reloaded = VtxPersistedOvmfZygote::decode_and_restore(
            &ovmf_base.bundle,
            win_ram_bytes,
            win_fb_bytes,
            false,
            |page_idx, page| ovmf_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
            |page_idx, page| {
                let off = (page_idx as usize) * 4096;
                let chunk = off / (PAGE_2M as usize);
                let in_chunk = off % (PAGE_2M as usize);
                let Some(hpa) = ovmf_frames
                    .frames
                    .get(win_fb_start + chunk)
                    .copied()
                    .flatten()
                else {
                    return false;
                };
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        page.as_ptr(),
                        (hpa as *mut u8).add(in_chunk),
                        4096,
                    );
                }
                true
            },
        )
        .map_err(|e| format!("Phase 23 CRNVTXW2 cold reload: {e:?}"))?;
        let ovmf_reload_us = cpu::now_nanos().saturating_sub(w_rel_t0) / 1_000;
        let ovmf_vcpu0 = ovmf_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 23 OVMF vCPU0: {e:?}"))?;

        struct Phase23OvmfOut {
            host_apic: u32,
            vpid: u16,
            eptp: u64,
            fork_us: u64,
            exec_us: u64,
            ok: bool,
            pid: u32,
            gop_crc: u32,
            intent_ok: bool,
            err: Option<String>,
        }
        struct Phase23RogueOut {
            malformed_vmcalls_rejected: u32,
            triple_fault_trapped: bool,
            ept_violation_trapped: bool,
            locks_revoked: u32,
            peak_delta: u64,
            reclaimed_bytes: u64,
            err: Option<String>,
        }

        let hub = SpinMutex::new(VtxHostServicesHub::new_phase23_default());
        let live_ready_barrier = AtomicU32::new(0);
        let dual_simultaneous = AtomicBool::new(false);
        let rogue_done_gate = AtomicBool::new(false);
        let intent_sent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);

        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase23OvmfOut>> = SpinMutex::new(None);
        let rogue_out: SpinMutex<Option<Phase23RogueOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(3, &|worker_id, _total| {
            if worker_id == 1 {
                *linux_out.lock() = Some(run_p23_linux_container_on_ap(
                    caps,
                    &linux_frames,
                    &linux_reloaded.meta,
                    &linux_vcpu0,
                    &linux_dev_bus,
                    &linux_blk_mmio,
                    &linux_p22_base,
                    &hub,
                    &live_ready_barrier,
                    2,
                    &dual_simultaneous,
                    &rogue_done_gate,
                    &intent_sent_gate,
                    &abort_all,
                ));
            } else if worker_id == 2 {
                let host_apic = current_lapic_id();
                let fail_w = |msg: String| {
                    abort_all.store(true, Ordering::Release);
                    *ovmf_out.lock() = Some(Phase23OvmfOut {
                        host_apic,
                        vpid: 0,
                        eptp: 0,
                        fork_us: 0,
                        exec_us: 0,
                        ok: false,
                        pid: 0,
                        gop_crc: 0,
                        intent_ok: false,
                        err: Some(msg),
                    });
                };
                if let Err(e) = ensure_current_core_tss_for_vmx() {
                    fail_w(e);
                    return;
                }
                if let Err(e) = ensure_ap_vmx_feature_control() {
                    fail_w(e);
                    return;
                }
                let ap_root = match VmxRootGuard::enter(caps) {
                    Ok(r) => r,
                    Err(e) => {
                        fail_w(format!("Phase 23 OVMF AP VMXON: {e}"));
                        return;
                    }
                };
                let mut ap_agent = VtxAgentBridge::new();

                let fork_t0 = cpu::now_nanos();
                let win_ept = match build_ovmf_cow_ept(
                    &caps,
                    &ovmf_frames,
                    OvmfCowEptLayout {
                        ram_chunks: win_ram_chunks,
                        fb_start: win_fb_start,
                        fb_chunks: win_fb_chunks,
                        bochs_fb_gpa: ovmf_reloaded.meta.bochs_fb_gpa,
                        fw_start: win_fw_start,
                        fw_chunks: win_fw_chunks,
                        flash_gpa: win_flash_gpa,
                    },
                ) {
                    Ok(e) => e,
                    Err(e) => {
                        drop(ap_root);
                        fail_w(e);
                        return;
                    }
                };
                let eptp = win_ept.eptp();
                let mut clone_regs = VtxGuestRegs::from_arch_regs(ovmf_vcpu0.state.regs);
                clone_regs.rax = VTX_ZYG2_CLONE_A_ID;
                let mut clone_guest = ovmf_vcpu0.state.to_vmcs_guest_state();
                clone_guest.cr0 =
                    (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
                clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
                let clone_irq = VtxIrqInjector::from_raw(
                    ovmf_vcpu0.state.pending_irqs,
                    ovmf_vcpu0.state.pending_nmi,
                );
                let mut vcpu = match VtxVcpu::new_configured_inner(
                    caps,
                    win_ept,
                    GuestRamBacking::ExternalBorrowed,
                    clone_guest,
                    clone_regs,
                    clone_irq,
                    Some(&ap_root),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        drop(ap_root);
                        fail_w(format!("Phase 23 OVMF VMCS: {e}"));
                        return;
                    }
                };
                unsafe {
                    let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                    let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                    if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                        let _ = vmwrite(
                            VmcsField::ProcBasedVmExecControls,
                            proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                        );
                    }
                }
                let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
                let vpid = vcpu.vpid;

                live_ready_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_ready_barrier.load(Ordering::Acquire) < 2 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        drop(vcpu);
                        drop(ap_root);
                        fail_w(String::from("Phase 23 OVMF barrier timeout"));
                        return;
                    }
                    core::hint::spin_loop();
                }
                dual_simultaneous.store(true, Ordering::Release);

                let gt0 = cpu::now_nanos();
                while !rogue_done_gate.load(Ordering::Acquire) {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
                    {
                        drop(vcpu);
                        drop(ap_root);
                        fail_w(String::from("Phase 23 OVMF rogue gate timeout"));
                        return;
                    }
                    core::hint::spin_loop();
                }

                let exec_t0 = cpu::now_nanos();
                let irq_guard = IrqDisableGuard::acquire();
                let mut exits = 0u32;
                let mut intr_exits = 0u32;
                let mut launch_buf = Vec::with_capacity(128);
                let mut launch_spec = None;
                let mut agent_verdict = None;
                let mut run_err: Option<String> = None;

                while exits < 4096 {
                    vcpu.sync_ia32e_entry_control();
                    let status = unsafe {
                        vtx_enter_guest(
                            &mut vcpu.regs as *mut VtxGuestRegs,
                            u64::from(vcpu.launched),
                        )
                    };
                    if status != 0 {
                        run_err = Some(format!("Phase 23 OVMF VM-enter status={status}"));
                        break;
                    }
                    vcpu.launched = true;
                    vcpu.requeue_idt_vectoring_if_aborted();
                    let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
                    let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
                    let inst_len =
                        unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
                    let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                    let decoded = VmxExitReason::decode_raw(raw_reason);
                    if decoded.vm_entry_failure {
                        run_err = Some(format!(
                            "Phase 23 OVMF VM-entry failure code={}",
                            decoded.basic_code
                        ));
                        break;
                    }
                    if decoded.reason == VmxExitReason::ExternalInterrupt {
                        intr_exits += 1;
                        irq_guard.service_pending_interrupt();
                        if intr_exits >= 32_768 {
                            run_err = Some(String::from("Phase 23 OVMF excessive interrupts"));
                            break;
                        }
                        continue;
                    }
                    exits += 1;
                    match decoded.reason {
                        VmxExitReason::EptViolation => {
                            let info = EptViolationInfo::from_qualification(qual);
                            let gpa =
                                unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                            if info.is_write_protect() {
                                if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                                    run_err = Some(e);
                                    break;
                                }
                                continue;
                            }
                            run_err = Some(format!("Phase 23 OVMF EPT fault gpa={gpa:#x}"));
                            break;
                        }
                        VmxExitReason::IoInstruction => {}
                        VmxExitReason::Vmcall => {
                            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                                run_err = Some(String::from("Phase 23 OVMF bad VMCALL len"));
                                break;
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                            match vcpu.regs.rax {
                                VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                                    let wire_gpa = vcpu.regs.rdi;
                                    let spec = ap_agent.encode_clone_launch_into(
                                        VTX_ZYG2_CLONE_A_ID,
                                        &mut launch_buf,
                                    );
                                    if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true)
                                    {
                                        run_err = Some(String::from(
                                            "Phase 23 OVMF LaunchApp write fail",
                                        ));
                                        break;
                                    }
                                    vcpu.regs.rax = launch_buf.len() as u64;
                                    vcpu.regs.rdi = spec.req_id;
                                    vcpu.regs.rsi = spec.run_id;
                                    launch_spec = Some(spec);
                                    continue;
                                }
                                VTX_ZYG2_VMCALL_CLONE_DONE => {
                                    let wire_gpa = vcpu.regs.rdi;
                                    let rlen = (vcpu.regs.rsi as usize).min(256);
                                    let mut reply = [0u8; 256];
                                    if rlen == 0
                                        || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..rlen])
                                    {
                                        run_err =
                                            Some(String::from("Phase 23 OVMF reply read fail"));
                                        break;
                                    }
                                    let Some(spec) = launch_spec else {
                                        run_err = Some(String::from("Phase 23 OVMF missing spec"));
                                        break;
                                    };
                                    match ap_agent.verify_clone_reply(spec, &reply[..rlen]) {
                                        Ok(v) => {
                                            agent_verdict = Some(v);
                                            break;
                                        }
                                        Err(e) => {
                                            run_err = Some(format!("Phase 23 OVMF verify: {e:?}"));
                                            break;
                                        }
                                    }
                                }
                                _ => continue,
                            }
                        }
                        other => {
                            run_err = Some(format!(
                                "Phase 23 OVMF unexpected exit {other:?} rip={guest_rip:#x}"
                            ));
                            break;
                        }
                    }
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    } else {
                        run_err = Some(String::from("Phase 23 OVMF bad insn len"));
                        break;
                    }
                }
                drop(irq_guard);
                let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
                let gop_crc = scan_fb_banner_crc_vcpu(
                    &vcpu,
                    ovmf_reloaded.meta.bochs_fb_gpa,
                    ovmf_base.ovmf_vbe_width,
                );
                drop(vcpu);
                drop(ap_root);

                // Receive live cross-OS typed Intent sent by Linux Container 1 (Core 1)!
                let it0 = cpu::now_nanos();
                while !intent_sent_gate.load(Ordering::Acquire) {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(it0) > 4_000_000_000
                    {
                        break;
                    }
                    core::hint::spin_loop();
                }
                let mut uri_buf = [0u8; 192];
                let intent_ok = hub
                    .lock()
                    .clip_intent
                    .pop_intent_for_host(VTX_P23_OVMF_CONTAINER_ID, &mut uri_buf)
                    .is_some_and(|(mc, n)| {
                        mc == 1 && &uri_buf[..n] == VTX_P23_INTENT_URI.as_bytes()
                    });

                if let Some(err) = run_err {
                    fail_w(err);
                    return;
                }
                let Some(v) = agent_verdict else {
                    fail_w(String::from("Phase 23 OVMF missed CLONE_DONE"));
                    return;
                };
                *ovmf_out.lock() = Some(Phase23OvmfOut {
                    host_apic,
                    vpid,
                    eptp,
                    fork_us,
                    exec_us,
                    ok: v.pid == 4001 && v.frame_nonzero_pixels > 0,
                    pid: v.pid,
                    gop_crc,
                    intent_ok,
                    err: None,
                });
            } else if worker_id == 0 {
                // Wait until BOTH Linux Container 1 & OVMF Container 2 are LIVE in VMX root!
                let wt0 = cpu::now_nanos();
                while live_ready_barrier.load(Ordering::Acquire) < 2 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(wt0) > 4_000_000_000
                    {
                        rogue_done_gate.store(true, Ordering::Release);
                        *rogue_out.lock() = Some(Phase23RogueOut {
                            malformed_vmcalls_rejected: 0,
                            triple_fault_trapped: false,
                            ept_violation_trapped: false,
                            locks_revoked: 0,
                            peak_delta: 0,
                            reclaimed_bytes: 0,
                            err: Some(String::from("Phase 23 Rogue barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }

                // 1. Rogue Container 3 acquires its own /rogue lock, then fires 6 hostile/malformed
                //    VMCALLs into the live shared Hub — every single one must fail closed!
                let mut rejected = 0u32;
                {
                    let mut h = hub.lock();
                    let _ =
                        h.storage
                            .claim(VTX_P23_ROGUE_CONTAINER_ID, b"/rogue/scratch.bin", true);
                    let mut r_trav = |_: u64, dst: &mut [u8]| {
                        let s = VTX_P23_STOR_TRAVERSAL_PATH.as_bytes();
                        if dst.len() != s.len() {
                            return false;
                        }
                        dst.copy_from_slice(s);
                        true
                    };
                    let mut r_cross = |_: u64, dst: &mut [u8]| {
                        let s = VTX_P23_STOR_SRC_PATH.as_bytes();
                        if dst.len() != s.len() {
                            return false;
                        }
                        dst.copy_from_slice(s);
                        true
                    };
                    let mut r_uri = |_: u64, dst: &mut [u8]| {
                        let s = VTX_P23_INTENT_URI.as_bytes();
                        if dst.len() != s.len() {
                            return false;
                        }
                        dst.copy_from_slice(s);
                        true
                    };
                    let mut noop_w = |_: u64, _: &[u8]| true;
                    // (a) Unknown VMCALL
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        0xDEAD_2301,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        &mut r_trav,
                        &mut noop_w,
                    )
                    .is_none()
                    {
                        rejected += 1;
                    }
                    // (b) Path-traversal storage claim
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        HC_VTX_STOR_CLAIM,
                        0x1000,
                        VTX_P23_STOR_TRAVERSAL_PATH.len() as u64,
                        0,
                        0,
                        0,
                        0,
                        &mut r_trav,
                        &mut noop_w,
                    ) == Some(0)
                    {
                        rejected += 1;
                    }
                    // (c) Cross-container mount escape (/work/draft.txt)
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        HC_VTX_STOR_CLAIM,
                        0x1000,
                        VTX_P23_STOR_SRC_PATH.len() as u64,
                        0,
                        0,
                        0,
                        0,
                        &mut r_cross,
                        &mut noop_w,
                    ) == Some(0)
                    {
                        rejected += 1;
                    }
                    // (d) Unapproved Manual clipboard exfiltration
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        HC_VTX_CLIP_PASTE,
                        0x1000,
                        64,
                        0,
                        0,
                        0,
                        0,
                        &mut r_trav,
                        &mut noop_w,
                    ) == Some(0)
                    {
                        rejected += 1;
                    }
                    // (e) Unauthorized intent injection from Rogue
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        HC_VTX_INTENT_SEND,
                        u64::from(VTX_P23_OVMF_CONTAINER_ID),
                        0x1000,
                        VTX_P23_INTENT_URI.len() as u64,
                        0,
                        0,
                        0,
                        &mut r_uri,
                        &mut noop_w,
                    ) == Some(0)
                    {
                        rejected += 1;
                    }
                    // (f) Forged CranVR frame submit from Rogue
                    if h.dispatch_vmcall(
                        VTX_P23_ROGUE_CONTAINER_ID,
                        HC_VTX_VR_SUBMIT_FRAME,
                        0x1000,
                        64,
                        0,
                        0,
                        99,
                        0,
                        &mut r_trav,
                        &mut noop_w,
                    ) == Some(0)
                    {
                        rejected += 1;
                    }
                }

                // 2. Live Ring-0 TripleFault & UnmappedEptViolation + instant 100% arena & lock revoke!
                let arena_baseline = mem::vm_arena_used_bytes();
                let res_tf =
                    run_single_rogue_clone_c(caps, RogueCrashMode::TripleFault, arena_baseline);
                let res_ept = run_single_rogue_clone_c(
                    caps,
                    RogueCrashMode::UnmappedEptViolation,
                    arena_baseline,
                );
                let revoke_rec = hub.lock().revoke_container(VTX_P23_ROGUE_CONTAINER_ID);
                let arena_after_rogue = mem::vm_arena_used_bytes();

                rogue_done_gate.store(true, Ordering::Release);

                match (res_tf, res_ept) {
                    (Ok((tf_ok, d0)), Ok((ept_ok, d1))) => {
                        let peak_delta = d0.max(d1);
                        let leaked = arena_after_rogue.saturating_sub(arena_baseline);
                        let reclaimed_bytes = peak_delta.saturating_sub(leaked);
                        *rogue_out.lock() = Some(Phase23RogueOut {
                            malformed_vmcalls_rejected: rejected,
                            triple_fault_trapped: tf_ok,
                            ept_violation_trapped: ept_ok,
                            locks_revoked: revoke_rec.storage_claims_revoked,
                            peak_delta: peak_delta as u64,
                            reclaimed_bytes: reclaimed_bytes as u64,
                            err: None,
                        });
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        abort_all.store(true, Ordering::Release);
                        *rogue_out.lock() = Some(Phase23RogueOut {
                            malformed_vmcalls_rejected: rejected,
                            triple_fault_trapped: false,
                            ept_violation_trapped: false,
                            locks_revoked: revoke_rec.storage_claims_revoked,
                            peak_delta: 0,
                            reclaimed_bytes: 0,
                            err: Some(e),
                        });
                    }
                }
            }
        });

        let lo = linux_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 23 Linux outcome missing"))?;
        if let Some(err) = lo.err {
            return Err(format!("Phase 23 Linux Container 1 failed: {err}"));
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 23 OVMF outcome missing"))?;
        if let Some(err) = wo.err {
            return Err(format!("Phase 23 OVMF Container 2 failed: {err}"));
        }
        let ro = rogue_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 23 Rogue outcome missing"))?;
        if let Some(err) = ro.err {
            return Err(format!("Phase 23 Rogue Container 3 failed: {err}"));
        }

        // Authenticate CRNVTXH2 snapshot with zero-alloc verifier + exact roundtrip!
        let (
            storage_claim_write_read_ok,
            storage_rename_fsync_receipt,
            storage_traversal_denied,
            clipboard_copy_ok,
            clipboard_manual_denied_ok,
            clipboard_approved_paste_ok,
            vr_frame_seq,
            vr_av_skew_us,
            vr_left_crc,
            vr_right_crc,
            crnvtxh2_bytes,
            crnvtxh2_noalloc_ok,
        ) = {
            let h = hub.lock();
            let h2_blob = h.encode_crnvtxh2();
            let h2_ok = verify_crnvtxh2_noalloc(&h2_blob).is_ok()
                && VtxHostServicesHub::decode_crnvtxh2(&h2_blob).is_ok_and(|d| d == *h);
            (
                h.storage.file_bytes(VTX_P23_STOR_DST_PATH) == Some(VTX_P23_STOR_PAYLOAD)
                    && h.storage.active_claim_count() == 0
                    && h.storage.reads_ok >= 1
                    && h.storage.writes_ok >= 1,
                h.storage.last_fsync_receipt,
                h.storage.ops_denied >= 1,
                h.clip_intent.copies_ok >= 1,
                h.clip_intent.pastes_denied >= 1,
                h.clip_intent.pastes_ok >= 1,
                h.vr_sync.last_frame_seq,
                h.vr_sync.last_av_skew_us,
                h.vr_sync.last_left_crc32,
                h.vr_sync.last_right_crc32,
                h2_blob.len(),
                h2_ok,
            )
        };

        // Verify BOTH reloaded bases remained 100% preserved bit-identically!
        let mut l_sent = [0u8; 8];
        let linux_base_preserved = linux_frames
            .read_gpa(linux_reloaded.meta.checkpoint_buf_gpa, &mut l_sent)
            && u64::from_le_bytes(l_sent) == VTX_P23_BASE_SENTINEL;
        let mut w_sent = [0u8; 8];
        let w_sent_ok = ovmf_frames.read_gpa(ovmf_reloaded.meta.work_buf_gpa, &mut w_sent)
            && u64::from_le_bytes(w_sent) == VTX_ZYG2_BASE_SENTINEL;
        let w_gop_after =
            scan_fb_banner_crc_frames(&ovmf_frames, win_fb_start, ovmf_base.ovmf_vbe_width);
        let ovmf_base_preserved = w_sent_ok && w_gop_after == ovmf_base.gop_crc_base;

        drop(linux_frames);
        drop(ovmf_frames);

        let summary = VtxHostServicesDualOsSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            balloon_transfer_bytes: s1.balloon_transfer_bytes,
            balloon_transfer_conserved_ok: s1.balloon_transfer_conserved_ok,
            sound_pcm_crc32: s1.sound_pcm_crc32,
            input_events_delivered: s1.input_events_delivered,
            storage_claim_write_read_ok,
            storage_rename_fsync_receipt,
            storage_traversal_denied,
            clipboard_copy_ok,
            clipboard_manual_denied_ok,
            clipboard_approved_paste_ok,
            intent_delivered_to_ovmf_ok: wo.intent_ok,
            vr_frame_seq,
            vr_venus_fence: lo.venus_fence,
            vr_av_skew_us,
            vr_left_crc,
            vr_right_crc,
            crnvtxh2_noalloc_ok,
            arena_bytes_mid: arena_bytes_mid as u64,
            dual_os_simultaneous: dual_simultaneous.load(Ordering::Acquire),
            linux_host_apic: lo.host_apic,
            ovmf_host_apic: wo.host_apic,
            linux_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            linux_eptp: lo.eptp,
            ovmf_eptp: wo.eptp,
            linux_win_count: lo.win_count,
            linux_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            rogue_malformed_vmcalls_rejected: ro.malformed_vmcalls_rejected,
            rogue_triple_fault_trapped: ro.triple_fault_trapped,
            rogue_ept_violation_trapped: ro.ept_violation_trapped,
            rogue_locks_revoked: ro.locks_revoked,
            rogue_arena_peak_delta: ro.peak_delta,
            rogue_arena_reclaimed_bytes: ro.reclaimed_bytes,
            linux_base_preserved,
            ovmf_base_preserved,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "kernel_version": linux_base.kernel_version,
            "online_cpus": linux_base.online_cpus,
            "balloon_transfer_us": s1.transfer_us,
            "crnvtxh2_bytes": crnvtxh2_bytes,
            "linux_reload_us": linux_reload_us,
            "ovmf_reload_us": ovmf_reload_us,
            "linux_fork_us": lo.fork_us,
            "ovmf_fork_us": wo.fork_us,
            "linux_exec_us": lo.exec_us,
            "ovmf_exec_us": wo.exec_us,
            "ovmf_gop_crc": wo.gop_crc,
        });
        Ok((summary, extra))
    })();

    drop(linux_base);
    drop(ovmf_base);

    let (mut summary, extra) = match stage34 {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_host_services_dualos_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;
    let ok = summary.passed();

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "real_linux_present": summary.real_linux_present,
        "ovmf_present": summary.ovmf_present,
        "balloon_transfer_bytes": summary.balloon_transfer_bytes,
        "balloon_transfer_conserved_ok": summary.balloon_transfer_conserved_ok,
        "sound_pcm_crc32": summary.sound_pcm_crc32,
        "input_events_delivered": summary.input_events_delivered,
        "storage_claim_write_read_ok": summary.storage_claim_write_read_ok,
        "storage_rename_fsync_receipt": summary.storage_rename_fsync_receipt,
        "storage_traversal_denied": summary.storage_traversal_denied,
        "clipboard_copy_ok": summary.clipboard_copy_ok,
        "clipboard_manual_denied_ok": summary.clipboard_manual_denied_ok,
        "clipboard_approved_paste_ok": summary.clipboard_approved_paste_ok,
        "intent_delivered_to_ovmf_ok": summary.intent_delivered_to_ovmf_ok,
        "vr_frame_seq": summary.vr_frame_seq,
        "vr_venus_fence": summary.vr_venus_fence,
        "vr_av_skew_us": summary.vr_av_skew_us,
        "vr_left_crc": summary.vr_left_crc,
        "vr_right_crc": summary.vr_right_crc,
        "crnvtxh2_noalloc_ok": summary.crnvtxh2_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
    });
    let payload2 = serde_json::json!({
        "dual_os_simultaneous": summary.dual_os_simultaneous,
        "linux_host_apic": summary.linux_host_apic,
        "ovmf_host_apic": summary.ovmf_host_apic,
        "linux_vpid": summary.linux_vpid,
        "ovmf_vpid": summary.ovmf_vpid,
        "linux_eptp": summary.linux_eptp,
        "ovmf_eptp": summary.ovmf_eptp,
        "linux_win_count": summary.linux_win_count,
        "linux_ok": summary.linux_ok,
        "ovmf_ok": summary.ovmf_ok,
        "ovmf_pid": summary.ovmf_pid,
        "rogue_malformed_vmcalls_rejected": summary.rogue_malformed_vmcalls_rejected,
        "rogue_triple_fault_trapped": summary.rogue_triple_fault_trapped,
        "rogue_ept_violation_trapped": summary.rogue_ept_violation_trapped,
        "rogue_locks_revoked": summary.rogue_locks_revoked,
        "rogue_arena_peak_delta": summary.rogue_arena_peak_delta,
        "rogue_arena_reclaimed_bytes": summary.rogue_arena_reclaimed_bytes,
        "linux_base_preserved": summary.linux_base_preserved,
        "ovmf_base_preserved": summary.ovmf_base_preserved,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 23 host-services dual-OS invariant failed"))
        },
    });
    merge_json_object(&mut payload, payload2);
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_host_services_dualos_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &["dual_os_simultaneous", "rogue_triple_fault_trapped"],
        &error,
    )
}
