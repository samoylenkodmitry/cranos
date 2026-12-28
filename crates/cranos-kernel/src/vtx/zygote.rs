use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxDeviceBusSnapshot};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, CR4_VMXE, EFER_LMA, EFER_LME, EptMemoryType, EptPermissions, EptPlan,
    EptRangeRequest, EptViolationInfo, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR,
    MSR_IA32_EFER, MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE,
    MSR_IA32_LSTAR, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS,
    MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo,
    VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES, VmcallArgs, VmcsField, VmcsGuestState,
    VmxCapabilities, VmxExitReason, VtxLinuxBootPlan, advance_guest_rip,
};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, PORTAL_STATUS_OK, VTX_LZ2_BASE_BLK_MAGIC, VTX_LZ2_BASE_GPU_COLOR,
    VTX_LZ2_BASE_SENTINEL, VTX_LZ2_CLONE_A_BANNER, VTX_LZ2_CLONE_A_BLK_MAGIC,
    VTX_LZ2_CLONE_A_GPU_COLOR, VTX_LZ2_CLONE_A_ID, VTX_LZ2_CLONE_A_NET_TAG,
    VTX_LZ2_CLONE_A_TOKEN_DATA, VTX_LZ2_CLONE_B_BANNER, VTX_LZ2_CLONE_B_BLK_MAGIC,
    VTX_LZ2_CLONE_B_GPU_COLOR, VTX_LZ2_CLONE_B_ID, VTX_LZ2_CLONE_B_NET_TAG,
    VTX_LZ2_CLONE_B_TOKEN_DATA, VTX_LZ2_CLONE_BLK_LBA, VTX_LZ2_FALLBACK_CHUNKS,
    VTX_LZ2_LINUX_RAM_CHUNKS, VTX_LZ2_READY_BANNER, VTX_LZ2_SHARED_WELCOME_DATA,
    VTX_LZ2_TOTAL_CHUNKS, VTX_LZ2_VMCALL_CHECKPOINT, VTX_LZ2_VMCALL_CLONE_DONE,
    VTX_LZ2_VMCALL_CLONE_IO, VTX_LZ2_VMCALL_CONSOLE_TX, VTX_LZ2_VMCALL_PORTAL_OP,
    VTX_PORTAL_MAX_PATH, VtxLinuxKernelPlan, VtxLinuxVirtioBus, VtxLinuxZygoteMeta,
    VtxLinuxZygoteSummary, VtxPersistedLinuxZygote, build_vtx_linux_zygote_initramfs,
    expected_lz2_mutated_sentinel, populate_vtx_linux_fallback_ram, verify_crnvtxl2_header_noalloc,
    vtx_linux_fallback_guest_state,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_pci_smp_linux::{VTX_IOAPIC_MMIO_BASE, VtxVirtualIoapic};
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk,
};
use cranos_runtime::vtx_virtio_dual_os::VTX_VMOD_NET_ECHO_XOR;
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_BUF_VA, VTX_ZYGOTE_CHECKPOINT_BANNER, VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID,
    VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE, VTX_ZYGOTE_VMCALL_READY, VtxSyscallMsrState,
    VtxZygoteCloneOutcome, VtxZygoteDecodedParts, VtxZygoteIsolationVerdict, VtxZygoteSnapshot,
    build_vtx_zygote_initramfs,
};

use super::ept::{
    EptTable, GuestRamBacking, SparseVmFramesGuard, VmArenaGuard, populate_linux_plan_into_sparse,
};
use super::smp_vm::{ParallelSmpCoreVcpu, dispatch_pio_with_regs, filter_linux_cpuid_smp};
use super::vcpu::{VtxVcpu, filter_linux_cpuid};
use super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, IrqDisableGuard,
    ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA,
    VTX_PROBE_LOCK, VmxRootGuard, VtxGuestRegs, ZygoteStageConfig,
    build_vtx_program_zygote_cmdline, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, format_vtx_probe_err_fields, is_canonical_addr,
    merge_json_object, probe, vmread, vmwrite, vtx_enter_guest,
};

#[derive(Default)]
pub(super) struct ZygoteStageTelemetry {
    pub(super) exits: u32,
    pub(super) intr_exits: u32,
    pub(super) cow_faults: u32,
    pub(super) stopped_at_vmcall: bool,
    pub(super) vmcall_cpl: u8,
    pub(super) vmcall_args: Option<VmcallArgs>,
    pub(super) vm_error: Option<u32>,
    pub(super) error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn handle_linux_msr_exit(
        &mut self,
        msr_info: MsrExitInfo,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
    ) {
        match msr_info.kind {
            MsrAccessKind::Rdmsr => {
                let val = match msr_info.msr {
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0),
                    MSR_IA32_FS_BASE => unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                    MSR_IA32_GS_BASE => unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    MSR_IA32_STAR => syscall_msrs.guest_star,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                    MSR_IA32_APIC_BASE => *shadow_msrs
                        .get(&MSR_IA32_APIC_BASE)
                        .unwrap_or(&0x0000_0000_FEE0_0900),
                    MSR_IA32_MISC_ENABLE => *shadow_msrs
                        .get(&MSR_IA32_MISC_ENABLE)
                        .unwrap_or(&0x0000_0000_0000_0001),
                    MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                    other => shadow_msrs.get(&other).copied().unwrap_or(0),
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                match msr_info.msr {
                    MSR_IA32_EFER => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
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
                    MSR_IA32_STAR => syscall_msrs.guest_star = val,
                    MSR_IA32_LSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_lstar = val;
                        }
                    }
                    MSR_IA32_CSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_cstar = val;
                        }
                    }
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask = val & 0xFFFF_FFFF,
                    MSR_IA32_KERNEL_GS_BASE => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_kernel_gs_base = val;
                        }
                    }
                    MSR_IA32_APIC_BASE | MSR_IA32_MISC_ENABLE => {
                        shadow_msrs.insert(msr_info.msr, val);
                    }
                    other => {
                        shadow_msrs.insert(other, val);
                    }
                }
            }
        }
    }

    pub(super) fn run_linux_zygote_stage(
        &mut self,
        bus: &mut VtxDeviceBus,
        virtio_blk: &mut VtxVirtioBlk,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        cfg: ZygoteStageConfig,
    ) -> ZygoteStageTelemetry {
        let ZygoteStageConfig {
            stop_vmcall,
            allow_cow,
            max_exits,
        } = cfg;
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ZygoteStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux zygote stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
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
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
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
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                    if bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset before zygote VMCALL"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!(
                            "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    if args.nr == stop_vmcall {
                        let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                        t.vmcall_cpl = (cs & 3) as u8;
                        t.vmcall_args = Some(args);
                        t.stopped_at_vmcall = true;
                        break;
                    }
                    self.regs.rax = 0;
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from(
                                "guest halted permanently before zygote VMCALL",
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults += 1;
                        continue;
                    }
                    match self.dispatch_virtio_mmio(virtio_blk, bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

pub(super) fn read_arena_u64(arena: &VmArenaGuard, gpa: u64) -> Option<u64> {
    let off = usize::try_from(gpa).ok()?;
    let end = off.checked_add(8)?;
    if end > arena.size_bytes {
        return None;
    }
    let ptr = (arena.phys_addr() + gpa) as *const u8;
    let mut buf = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), 8);
    }
    Some(u64::from_le_bytes(buf))
}

fn run_zygote_clone(
    caps: VmxCapabilities,
    snap: &VtxZygoteSnapshot,
    parts: &VtxZygoteDecodedParts,
    base_ram_hpa: u64,
    base_ram_bytes: usize,
    clone_id: u32,
) -> Result<VtxZygoteCloneOutcome, String> {
    let t0 = cpu::now_nanos();
    let mut clone_vcpu =
        VtxVcpu::from_snapshot_cow(caps, &parts.vcpu, base_ram_hpa, base_ram_bytes)?;
    clone_vcpu.enable_linux_preemption_timer()?;
    clone_vcpu.regs.rax = u64::from(clone_id);

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    bus.restore_snapshot(&parts.device_bus)
        .map_err(|err| format!("clone {clone_id:#x} device bus restore failed: {err:?}"))?;
    bus.restore_pic_uart_extended_state(snap.pic_uart_ext);

    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    virtio_blk
        .restore_snapshot(&parts.virtio_blk)
        .map_err(|err| format!("clone {clone_id:#x} virtio restore failed: {err:?}"))?;

    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(snap.syscall_msrs);
    let mut shadow_msrs = ShadowMsrMap::from_slice(&snap.shadow_msrs);

    let stage = clone_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_DONE,
            allow_cow: true,
            max_exits: 50_000,
        },
    );
    let resume_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let vpid = clone_vcpu.vpid();
    let cow_pages = clone_vcpu.cow_pages.len();
    let serial_out = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
    drop(clone_vcpu);

    if let Some(err) = stage.error {
        return Err(format!(
            "clone {clone_id:#x} failed ({err}); serial={serial_out:?}"
        ));
    }
    if !stage.stopped_at_vmcall {
        return Err(format!(
            "clone {clone_id:#x} did not reach DONE VMCALL in {} exits; serial={serial_out:?}",
            stage.exits
        ));
    }
    let args = stage
        .vmcall_args
        .ok_or_else(|| format!("clone {clone_id:#x} missing DONE VMCALL args"))?;

    Ok(VtxZygoteCloneOutcome {
        clone_id,
        vpid,
        done_cpl: stage.vmcall_cpl,
        reported_clone_id: args.arg0,
        reported_mutated: args.arg1,
        observed_before: args.arg2,
        resume_us,
        exits: stage.exits,
        cow_pages,
        serial_out,
    })
}

/// Runs the live Ring-3 Linux 6.18.65 zygote checkpoint -> `CRNVTXZ1` snapshot -> dual-clone
/// EPT CoW warm-resume isolation proof (`POST /vm/vtx_zygote_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_zygote_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_zygote_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_zygote_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_zygote_probe_err(true, format!("invalid zygote Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_zygote_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, format!("populate zygote Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("build zygote EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 once to Ring-3 `/init` zygote checkpoint `VMCALL`.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_READY,
            allow_cow: false,
            max_exits: 200_000,
        },
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote did not reach READY VMCALL in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(true, String::from("missing READY VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let checkpoint_buf_va = ready_args.arg0;
    let checkpoint_sentinel = ready_args.arg1;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(checkpoint_buf_gpa) =
        base_vcpu.translate_guest_gva_to_gpa(guest_cr3, checkpoint_buf_va)
    else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "failed to translate Ring-3 buf VA {checkpoint_buf_va:#x} under CR3 {guest_cr3:#x}"
                ),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    // Exit VMX cleanly on base vCPU before launching CoW clones on Core 0.
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu_snap.encode(),
        device_bus_blob: bus.capture_snapshot().encode(),
        pic_uart_ext: bus.pic_uart_extended_state(),
        virtio_blk_blob: virtio_blk.capture_snapshot().encode(),
        syscall_msrs: syscall_msrs.export_guest(),
        shadow_msrs: shadow_msrs.into_vec(),
        checkpoint_buf_va,
        checkpoint_buf_gpa,
        checkpoint_sentinel,
        checkpoint_cpl,
    };
    let encoded_snap = zygote_snap.encode();
    let decoded_snap = match VtxZygoteSnapshot::decode(&encoded_snap) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 sub-blob verify failed: {err:?}")),
            );
        }
    };
    let snapshot_crc_ok = decoded_snap == zygote_snap;
    let base_sentinel_initial = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 2: Fork & resume Clone A directly in Ring-3 Linux userspace over read-only CoW EPT.
    let clone_a = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_A_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 3: Fork & resume Clone B from the exact same untouched base snapshot & RAM.
    let clone_b = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_B_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_b = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Release 128 MiB VM arena completely before reporting `arena_bytes_after`.
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let verdict = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &clone_a,
        &clone_b,
    );
    let checkpoint_banner_seen = boot_serial.contains(VTX_ZYGOTE_CHECKPOINT_BANNER.trim_end());
    let ok = snapshot_crc_ok
        && checkpoint_cpl == 3
        && checkpoint_buf_va == VTX_ZYGOTE_BUF_VA
        && checkpoint_sentinel == VTX_ZYGOTE_SENTINEL
        && base_sentinel_initial == VTX_ZYGOTE_SENTINEL
        && checkpoint_banner_seen
        && verdict.all_passed
        && arena_bytes_after == 0;
    let error = if ok {
        None
    } else {
        Some(format!(
            "zygote isolation assertion failed: crc={snapshot_crc_ok} cpl={checkpoint_cpl} banner={checkpoint_banner_seen} verdict={verdict:?} arena_after={arena_bytes_after}"
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_exits": boot_stage.exits,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "checkpoint_cpl": checkpoint_cpl,
        "checkpoint_buf_va": checkpoint_buf_va,
        "checkpoint_buf_gpa": checkpoint_buf_gpa,
        "checkpoint_sentinel": checkpoint_sentinel,
        "checkpoint_banner_seen": checkpoint_banner_seen,
        "base_vpid": base_vpid,
        "snapshot_bytes": encoded_snap.len(),
        "snapshot_crc_ok": snapshot_crc_ok,
        "clone_a_vpid": clone_a.vpid,
        "clone_a_cpl": clone_a.done_cpl,
        "clone_a_resume_us": clone_a.resume_us,
        "clone_a_exits": clone_a.exits,
        "clone_a_cow_pages": clone_a.cow_pages,
        "clone_a_mutated": clone_a.reported_mutated,
        "clone_a_serial": clone_a.serial_out,
        "clone_b_vpid": clone_b.vpid,
        "clone_b_cpl": clone_b.done_cpl,
        "clone_b_resume_us": clone_b.resume_us,
        "clone_b_exits": clone_b.exits,
        "clone_b_cow_pages": clone_b.cow_pages,
        "clone_b_observed_before": clone_b.observed_before,
        "clone_b_mutated": clone_b.reported_mutated,
        "clone_b_serial": clone_b.serial_out,
        "base_sentinel_preserved": verdict.base_sentinel_preserved,
        "clone_b_observed_base_sentinel": verdict.clone_b_observed_base_sentinel,
        "clone_a_isolated_from_b": verdict.clone_a_isolated_from_b,
        "distinct_vpids": verdict.distinct_vpids,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    })
    .to_string();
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

fn format_zygote_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "snapshot_crc_ok",
            "base_sentinel_preserved",
            "clone_b_observed_base_sentinel",
            "clone_a_isolated_from_b",
        ],
        &error,
    )
}
// ============================================================================
// Phase 20: Real Linux 6.18 2-vCPU SMP Boot + VirtIO-Console & FS Grant Portal
//           + Persistent `CRNVTXL2` Cold-Reload + Concurrent Dual CoW Clones
// ============================================================================

struct Phase20SharedDevices {
    bus: VtxDeviceBus,
    blk_mmio: VtxVirtioBlk,
    ioapic: VtxVirtualIoapic,
    vmod: VtxLinuxVirtioBus,
}

struct Phase20BootCheckpoint {
    vcpu_snap: VtxGuestSnapshot,
    syscall_msrs: VtxSyscallMsrState,
    shadow_msrs: Vec<(u32, u64)>,
    checkpoint_cpl: u8,
    buf_va: u64,
    buf_gpa: u64,
    kernel_version: String,
    online_cpus: String,
    observed_cpu0: u16,
    observed_cpu1: u16,
    observed_cpu_back: u16,
    base_portal_ok: bool,
    base_portal_traversal_blocked: bool,
}

struct Phase20WorkerOut {
    host_apic_id: u32,
    exits: u32,
    vcpu_snap: Option<VtxGuestSnapshot>,
    ckpt: Option<Phase20BootCheckpoint>,
    error: Option<String>,
}

pub(super) fn syscall_msrs_to_array(s: VtxSyscallMsrState) -> [u64; 5] {
    [s.star, s.lstar, s.cstar, s.fmask, s.kernel_gs_base]
}

pub(super) fn syscall_msrs_from_array(a: [u64; 5]) -> VtxSyscallMsrState {
    VtxSyscallMsrState {
        star: a[0],
        lstar: a[1],
        cstar: a[2],
        fmask: a[3],
        kernel_gs_base: a[4],
    }
}

pub(super) fn save_smp_lapic_state(apic_id: u8) -> VtxLapicSavedState {
    VtxLapicSavedState {
        apic_id,
        apic_base: VTX_LAPIC_MMIO_BASE | 0x800 | if apic_id == 0 { 0x100 } else { 0 },
        irr: [0; 4],
        lapic: VirtualLapic::for_pc_firmware(apic_id, cpu::tsc_hz().max(1_000_000_000))
            .snapshot_state(unsafe { core::arch::x86_64::_rdtsc() }),
    }
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    fn run_linux_zygote_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<Phase20SharedDevices>,
        checkpoint_hit: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VtxGuestSnapshot>, Option<Phase20BootCheckpoint>), String> {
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
                return Err(format!("Phase 20 Linux vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Phase 20 Linux vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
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
                    "Phase 20 Linux vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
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

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("Phase 20 vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Phase 20 vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 1_000_000 {
                    return Err(format!("vCPU {apic_id} excessive ExternalInterrupt exits"));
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
                        return Err(format!("vCPU {apic_id} invalid IO qual={qual:#x}"));
                    };
                    let mut d = devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("vCPU {apic_id} unexpected Linux guest reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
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
                            "vCPU {apic_id} unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = sparse.read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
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
                    } else {
                        let mut d = devs.lock();
                        if d.blk_mmio.contains_gpa(gpa) {
                            let off = gpa - d.blk_mmio.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk_mmio.mmio_write(off, width, written);
                                let gsi = d.blk_mmio.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let res = d.blk_mmio.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = res.irq_level || d.blk_mmio.irq_asserted();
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
                        } else if d.vmod.contains_gpa(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                                let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                                let _ =
                                    d.vmod.mmio_write(gpa, width, written, true, &mut r, &mut w);
                            } else {
                                let val = u64::from(d.vmod.mmio_read(gpa));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if VtxVirtualIoapic::contains_gpa(gpa) {
                            let off = gpa - VTX_IOAPIC_MMIO_BASE;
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
                        } else if d.bus.handles_mmio(gpa) {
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
                        } else if !access.is_write
                            && let Some(reg) = access.reg
                        {
                            let old = self.regs.read_mmio_reg(reg);
                            self.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                        }
                    }
                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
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
                            "vCPU {apic_id} halted with IF=0 before CHECKPOINT at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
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
                            return Err(format!("vCPU {apic_id} aborted during HLT"));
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
                    match args.nr {
                        VTX_LZ2_VMCALL_CONSOLE_TX => {
                            let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
                            let mut buf = [0u8; 256];
                            let n = sparse.read_gva_slice(guest_cr3, args.arg0, &mut buf[..len]);
                            let mut d = devs.lock();
                            let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                            let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                            let ok = d
                                .vmod
                                .submit_console_tx_ring(&buf[..n], &mut r, &mut w)
                                .is_some();
                            self.regs.rax = u64::from(ok);
                        }
                        VTX_LZ2_VMCALL_PORTAL_OP => {
                            let plen = usize::try_from(args.arg1)
                                .unwrap_or(0)
                                .min(VTX_PORTAL_MAX_PATH);
                            let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
                            let pn = sparse.read_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen]);
                            let mut out_buf = [0u8; 64];
                            let res = {
                                let mut d = devs.lock();
                                let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                                let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                                d.vmod.submit_portal_read_ring(
                                    &pbuf[..pn],
                                    &mut out_buf,
                                    &mut r,
                                    &mut w,
                                )
                            };
                            if let Some((st, n, _)) = res {
                                if n > 0
                                    && args.arg2 != 0
                                    && let Some(out_gpa) =
                                        sparse.translate_gva(guest_cr3, args.arg2)
                                {
                                    let _ = sparse.write_gpa(out_gpa, &out_buf[..n]);
                                }
                                self.regs.rax = (u64::from(st) << 32) | (n as u64);
                            } else {
                                self.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                            }
                        }
                        VTX_LZ2_VMCALL_CHECKPOINT => {
                            let next_rip =
                                advance_guest_rip(guest_rip, inst_len).ok_or_else(|| {
                                    format!("vCPU {apic_id} bad CHECKPOINT inst_len={inst_len}")
                                })?;
                            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                                .map_err(|err| format!("vCPU {apic_id} VMWRITE(Rip): {err:?}"))?;
                            let buf_va = args.arg0;
                            let buf_gpa =
                                sparse.translate_gva(guest_cr3, buf_va).ok_or_else(|| {
                                    format!("failed translating Phase 20 buf_va={buf_va:#x}")
                                })?;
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
                            let kernel_version =
                                String::from_utf8_lossy(&ver_buf[..vn]).trim().into();
                            let online_cpus = String::from_utf8_lossy(&onl_buf[..on]).trim().into();

                            let mut cpu_bytes = [0u8; 6];
                            let _ =
                                sparse.read_gva_slice(guest_cr3, buf_va + 0x220, &mut cpu_bytes);
                            let observed_cpu0 = u16::from_le_bytes([cpu_bytes[0], cpu_bytes[1]]);
                            let observed_cpu1 = u16::from_le_bytes([cpu_bytes[2], cpu_bytes[3]]);
                            let observed_cpu_back =
                                u16::from_le_bytes([cpu_bytes[4], cpu_bytes[5]]);

                            let mut p_res = [0u8; 16];
                            let _ = sparse.read_gva_slice(guest_cr3, buf_va + 0x228, &mut p_res);
                            let w_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
                            let t_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
                            let mut w_data = [0u8; 32];
                            let wn = ((w_ret & 0xFFFF_FFFF) as usize).min(w_data.len());
                            let _ =
                                sparse.read_gva_slice(guest_cr3, buf_va + 0x300, &mut w_data[..wn]);
                            let base_portal_ok = (w_ret >> 32) == u64::from(PORTAL_STATUS_OK)
                                && &w_data[..wn] == VTX_LZ2_SHARED_WELCOME_DATA;
                            let base_portal_traversal_blocked =
                                (t_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

                            let cs_sel = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            let checkpoint_cpl = (cs_sel & 3) as u8;
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            checkpoint_hit.store(true, Ordering::Release);
                            return Ok((
                                exits,
                                None,
                                Some(Phase20BootCheckpoint {
                                    vcpu_snap: snap,
                                    syscall_msrs: syscall_msrs.export_guest(),
                                    shadow_msrs: shadow_msrs.into_vec(),
                                    checkpoint_cpl,
                                    buf_va,
                                    buf_gpa,
                                    kernel_version,
                                    online_cpus,
                                    observed_cpu0,
                                    observed_cpu1,
                                    observed_cpu_back,
                                    base_portal_ok,
                                    base_portal_traversal_blocked,
                                }),
                            ));
                        }
                        _ => {
                            self.regs.rax = 0;
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "Phase 20 Linux vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Phase 20 Linux vCPU {apic_id} exceeded 400k exits"))
    }
}

pub(super) struct Phase20BaseResult {
    pub(super) real_linux_present: bool,
    pub(super) vcpu_count: u8,
    pub(super) total_chunks: usize,
    pub(super) dma_base_gpa: u64,
    pub(super) vcpu0_host_apic: u32,
    pub(super) vcpu1_host_apic: u32,
    pub(super) both_boot_vcpus_in_vmx: bool,
    pub(super) boot_us: u64,
    pub(super) vcpu0_exits: u32,
    pub(super) vcpu1_exits: u32,
    pub(super) kernel_version: String,
    pub(super) online_cpus: String,
    pub(super) observed_cpu0: u16,
    pub(super) observed_cpu1: u16,
    pub(super) observed_cpu_back: u16,
    pub(super) ready_banner_seen: bool,
    pub(super) ecam_5dev_discovered: bool,
    pub(super) base_console_ok: bool,
    pub(super) base_portal_ok: bool,
    pub(super) base_portal_traversal_blocked: bool,
    pub(super) gpu_crc_base: u32,
    pub(super) console_msix_base: u64,
    pub(super) portal_msix_base: u64,
    pub(super) bundle: Vec<u8>,
    pub(super) persist_us: u64,
    pub(super) persist_compression_ratio_x100: u32,
    pub(super) persist_zero_pages_elided: u32,
    pub(super) persist_nonzero_ram_pages: u32,
}

pub(super) fn boot_and_persist_linux_zygote(
    caps: VmxCapabilities,
    mp_plan: VtxParallelPlan,
) -> Result<Phase20BaseResult, String> {
    let real_linux_present = !EMBEDDED_LINUX_KERNEL.is_empty();
    let vcpu_count: u8 = if real_linux_present { 2 } else { 1 };
    let initrd = if real_linux_present {
        build_vtx_linux_zygote_initramfs()
    } else {
        Vec::new()
    };
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = build_vtx_program_zygote_cmdline(tsc_khz, true);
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
    .map_err(|e| format!("Phase 20 VtxLinuxKernelPlan failed: {e:?}"))?;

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
            .ok_or_else(|| String::from("missing real Linux boot_plan"))?;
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
        .map_err(|e| format!("Phase 20 BSP Linux VMCS failed: {e:?}"))?
    } else {
        let mut fb = alloc::vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * (PAGE_2M as usize)];
        populate_vtx_linux_fallback_ram(&mut fb, 1)
            .map_err(|e| format!("Phase 20 fallback RAM failed: {e:?}"))?;
        if !sparse.write_gpa(0, &fb) {
            return Err(String::from("Phase 20 failed copying fallback RAM"));
        }
        vtx_linux_fallback_guest_state(&caps)
            .map_err(|e| format!("Phase 20 fallback VMCS failed: {e:?}"))?
    };

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 EPT plan failed: {e:?}"))?;
    let shared_ept = EptTable::from_plan(&caps, &ept_plan)?;
    let shared_eptp = shared_ept.eptp();

    let mut vmod = VtxLinuxVirtioBus::new(
        sparse.total_bytes(),
        kplan.dma_base_gpa,
        [0x52, 0x54, 0x00, 0x20, 0x00, 0x01],
    );
    let (ecam_5dev_discovered, gpu_crc_base) = {
        let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
        let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
        let disc = vmod.configure_all_dma_rings(0, &mut r, &mut w);
        let (crc, _) = vmod
            .submit_gpu_frame_ring(1, true, VTX_LZ2_BASE_GPU_COLOR, &mut r, &mut w)
            .ok_or_else(|| String::from("Phase 20 base VirtIO-GPU frame failed"))?;
        (disc, crc)
    };

    let smp_guest = SpinMutex::new(
        VtxSmpGuest::new(usize::from(vcpu_count))
            .map_err(|e| format!("Phase 20 VtxSmpGuest failed: {e:?}"))?,
    );
    let shared_devs = SpinMutex::new(Phase20SharedDevices {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk_mmio: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        ioapic: VtxVirtualIoapic::new(0),
        vmod,
    });

    let boot_params_gpa = kplan.boot_plan.as_ref().map_or(0, |bp| bp.boot_params_gpa);
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let checkpoint_hit = AtomicBool::new(false);
    let abort_boot = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<Phase20WorkerOut>>; 2] =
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
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_boot.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                host_apic_id,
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
                fail(format!("Phase 20 vCPU {vcpu_idx} VMXON failed: {e}"));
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
                    fail(format!("Phase 20 vCPU {vcpu_idx} VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            both_in_vmx.store(true, Ordering::Release);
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
                    *outcomes[1].lock() = Some(Phase20WorkerOut {
                        host_apic_id,
                        exits: 0,
                        vcpu_snap: None,
                        ckpt: None,
                        error: Some(String::from(
                            "Linux reached checkpoint without waking CPU 1",
                        )),
                    });
                    return;
                }
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Phase 20 vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(e) => {
                    drop(core_vcpu);
                    fail(format!("Phase 20 AP SIPI state failed: {e:?}"));
                    return;
                }
            };
            if let Err(e) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
        }

        let res = core_vcpu.run_linux_zygote_vcpu(
            vcpu_idx as u8,
            vcpu_count,
            &sparse,
            &smp_guest,
            &shared_devs,
            &checkpoint_hit,
            &abort_boot,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, snap, ckpt)) => {
                *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                    host_apic_id,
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
        .ok_or_else(|| String::from("Phase 20 vCPU 0 produced no outcome"))?;
    if let Some(err) = res0.error {
        let tail = {
            let d = shared_devs.lock();
            let s = String::from_utf8_lossy(d.bus.serial_bytes());
            String::from(&s[s.len().saturating_sub(300)..])
        };
        return Err(format!(
            "Phase 20 vCPU 0 failed: {err}; serial_tail={tail:?}"
        ));
    }
    let ckpt = res0
        .ckpt
        .ok_or_else(|| String::from("Phase 20 vCPU 0 missed CHECKPOINT VMCALL"))?;

    let (vcpu1_host_apic, vcpu1_exits, vcpu1_snap_opt) = if real_linux_present {
        let res1 = outcomes[1]
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 vCPU 1 produced no outcome"))?;
        if let Some(err) = res1.error {
            return Err(format!("Phase 20 vCPU 1 failed: {err}"));
        }
        (res1.host_apic_id, res1.exits, res1.vcpu_snap)
    } else {
        (0, 0, None)
    };

    let (
        ready_banner_seen,
        base_console_ok,
        console_msix_base,
        portal_msix_base,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob,
    ) = {
        let d = shared_devs.lock();
        let serial_str = String::from_utf8_lossy(d.bus.serial_bytes());
        let con_str = String::from_utf8_lossy(d.vmod.console.tx_bytes());
        let ready_str = core::str::from_utf8(VTX_LZ2_READY_BANNER)
            .unwrap_or("")
            .trim();
        let ready_ok = if real_linux_present {
            serial_str.contains(ready_str) && con_str.contains(ready_str)
        } else {
            con_str.contains(ready_str)
        };
        (
            ready_ok,
            con_str.contains(ready_str) && d.vmod.console_msix_deliveries >= 1,
            d.vmod.console_msix_deliveries,
            d.vmod.portal_msix_deliveries,
            d.bus.capture_snapshot().encode(),
            d.bus.pic_uart_extended_state(),
            d.blk_mmio.capture_snapshot().encode(),
            d.vmod.encode_snapshot(),
        )
    };

    let mut vcpu_blobs = Vec::with_capacity(usize::from(vcpu_count));
    let mut lapic_states = Vec::with_capacity(usize::from(vcpu_count));
    vcpu_blobs.push(ckpt.vcpu_snap.encode());
    lapic_states.push(save_smp_lapic_state(0));
    if real_linux_present {
        let snap1 = vcpu1_snap_opt
            .ok_or_else(|| String::from("Phase 20 vCPU 1 missing CRNVTXS1 snapshot"))?;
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
        virtio_modern_blob,
        syscall_msrs: syscall_msrs_to_array(ckpt.syscall_msrs),
        shadow_msrs: ckpt.shadow_msrs,
        checkpoint_buf_va: ckpt.buf_va,
        checkpoint_buf_gpa: ckpt.buf_gpa,
        checkpoint_sentinel: VTX_LZ2_BASE_SENTINEL,
        checkpoint_cpl: ckpt.checkpoint_cpl,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        sparse.total_bytes(),
        kplan.dma_base_gpa,
        |page_idx, dst| sparse.read_gpa(u64::from(page_idx) * PAGE_4K, dst),
    )
    .map_err(|e| format!("Phase 20 CRNVTXL2 encode failed: {e:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    // Destroy ALL base guest frames and EPT tables before returning (caller checks arena_bytes_mid == 0).
    drop(shared_ept);
    drop(shared_devs);
    drop(sparse);

    Ok(Phase20BaseResult {
        real_linux_present,
        vcpu_count,
        total_chunks,
        dma_base_gpa: kplan.dma_base_gpa,
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic,
        both_boot_vcpus_in_vmx: both_in_vmx.load(Ordering::Acquire),
        boot_us,
        vcpu0_exits: res0.exits,
        vcpu1_exits,
        kernel_version: ckpt.kernel_version,
        online_cpus: ckpt.online_cpus,
        observed_cpu0: ckpt.observed_cpu0,
        observed_cpu1: ckpt.observed_cpu1,
        observed_cpu_back: ckpt.observed_cpu_back,
        ready_banner_seen,
        ecam_5dev_discovered,
        base_console_ok,
        base_portal_ok: ckpt.base_portal_ok,
        base_portal_traversal_blocked: ckpt.base_portal_traversal_blocked,
        gpu_crc_base,
        console_msix_base,
        portal_msix_base,
        bundle,
        persist_us,
        persist_compression_ratio_x100: stats.compression_ratio_x100,
        persist_zero_pages_elided: stats.zero_pages_elided,
        persist_nonzero_ram_pages: stats.nonzero_ram_pages,
    })
}

pub(super) struct Phase20CloneOutcome {
    pub(super) host_apic: u32,
    pub(super) vpid: u16,
    pub(super) eptp: u64,
    pub(super) fork_us: u64,
    pub(super) exec_us: u64,
    pub(super) exits: u32,
    pub(super) cow_4k_pages: usize,
    pub(super) lazy_splits: usize,
    pub(super) clone_ok: bool,
    pub(super) console_out: String,
    pub(super) portal_isolated: bool,
    pub(super) blk_magic: u64,
    pub(super) net_echo_tag: u32,
    pub(super) gpu_crc32: u32,
    pub(super) err: Option<String>,
}

pub(super) fn build_sparse_linux_cow_ept(
    caps: &VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
) -> Result<EptTable, String> {
    let mut ranges = Vec::with_capacity(reloaded_frames.frames.len());
    for (idx, hpa_opt) in reloaded_frames.frames.iter().enumerate() {
        if let Some(hpa) = *hpa_opt {
            ranges.push(EptRangeRequest {
                guest_gpa: (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RX, // Read-only 2 MiB hugepages for lazy CoW split!
                ignore_pat: false,
            });
        }
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 CoW EPT plan failed: {e:?}"))?;
    EptTable::from_plan(caps, &plan)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_phase20_clone_on_ap(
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
        Phase20CloneOutcome {
            host_apic,
            vpid: 0,
            eptp: 0,
            fork_us: 0,
            exec_us: 0,
            exits: 0,
            cow_4k_pages: 0,
            lazy_splits: 0,
            clone_ok: false,
            console_out: String::new(),
            portal_isolated: false,
            blk_magic: 0,
            net_echo_tag: 0,
            gpu_crc32: 0,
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
        Err(e) => return fail(format!("Clone {clone_id} AP VMXON failed: {e}")),
    };

    let fork_t0 = cpu::now_nanos();
    let clone_ept = match build_sparse_linux_cow_ept(&caps, reloaded_frames) {
        Ok(e) => e,
        Err(e) => {
            drop(ap_root);
            return fail(e);
        }
    };
    let eptp = clone_ept.eptp();
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = clone_id;
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = match VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(&ap_root),
    ) {
        Ok(v) => v,
        Err(e) => {
            drop(ap_root);
            return fail(format!("Clone {clone_id} VMCS setup failed: {e}"));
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

    // Atomic VMX rendezvous: BOTH clones run simultaneously on separate physical Intel APs!
    in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000 {
            drop(vcpu);
            drop(ap_root);
            return fail(format!("Clone {clone_id} simultaneous VMX barrier timeout"));
        }
        core::hint::spin_loop();
    }
    clones_simultaneous.store(true, Ordering::Release);
    if let Some(gate) = wait_after_barrier {
        let gt0 = cpu::now_nanos();
        while !gate.load(Ordering::Acquire) {
            if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
            {
                drop(vcpu);
                drop(ap_root);
                return fail(format!("Clone {clone_id} post-barrier wait timed out"));
            }
            core::hint::spin_loop();
        }
    }

    let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    if let Err(e) = bus.restore_snapshot(dev_bus_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Clone {clone_id} device bus restore: {e:?}"));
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
        return fail(format!("Clone {clone_id} blk_mmio restore: {e:?}"));
    }
    let mut vmod = match VtxLinuxVirtioBus::decode_snapshot(&meta.virtio_modern_blob) {
        Ok(m) => m,
        Err(e) => {
            drop(vcpu);
            drop(ap_root);
            return fail(format!("Clone {clone_id} CRNVTXM2 decode: {e:?}"));
        }
    };
    vmod.console.clear_tx_buffer();
    vmod.portal.apply_clone_grants(clone_id);
    vmod.core.net.mac = if clone_id == VTX_LZ2_CLONE_A_ID {
        [0x52, 0x54, 0x00, 0x20, 0x41, 0x01]
    } else {
        [0x52, 0x54, 0x00, 0x20, 0x42, 0x02]
    };

    let mut clone_lapic = VtxVirtualLapic::new(0);
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta.shadow_msrs);

    let expected_blk_magic = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_BLK_MAGIC
    } else {
        VTX_LZ2_CLONE_B_BLK_MAGIC
    };
    let expected_net_tag = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_NET_TAG
    } else {
        VTX_LZ2_CLONE_B_NET_TAG
    };
    let clone_gpu_color = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_GPU_COLOR
    } else {
        VTX_LZ2_CLONE_B_GPU_COLOR
    };

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut done_args: Option<VmcallArgs> = None;
    let mut blk_magic = 0u64;
    let mut net_echo_tag = 0u32;
    let mut gpu_crc32 = 0u32;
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
                vcpu.dispatch_device_pio(&mut bus, io);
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
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                        run_err = Some(format!("Clone {clone_id} EPT CoW fault: {e}"));
                        break;
                    }
                    continue;
                }
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
                    run_err = Some(format!(
                        "Clone {clone_id} failed fetching MMIO insn at rip={guest_rip:#x} gpa={gpa:#x}"
                    ));
                    break;
                }
                let access = match decode_mmio_insn(&insn_buf) {
                    Ok(a) => a,
                    Err(e) => {
                        run_err = Some(format!(
                            "Clone {clone_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}"
                        ));
                        break;
                    }
                };
                let width = access.width.bytes() as u8;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access) as u32;
                        let _ = clone_lapic.mmio_write(off, written);
                    } else {
                        let val = u64::from(clone_lapic.mmio_read(off));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
                    }
                } else if bus.handles_mmio(gpa) {
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access);
                        bus.mmio_write(gpa, width, written);
                    } else {
                        let val = bus.mmio_read(gpa, width).unwrap_or(0);
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
                    }
                } else if blk_mmio.contains_gpa(gpa) {
                    let off = gpa - blk_mmio.mmio_base();
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access) as u32;
                        let eff = blk_mmio.mmio_write(off, width, written);
                        bus.set_ioapic_irq(blk_mmio.gsi(), eff.irq_level);
                    } else {
                        let val = u64::from(blk_mmio.mmio_read(off, width));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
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
                    run_err = Some(format!("Clone {clone_id} invalid MMIO len"));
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
                match args.nr {
                    VTX_LZ2_VMCALL_CONSOLE_TX => {
                        let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
                        let mut buf = [0u8; 256];
                        if len > 0
                            && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut buf[..len])
                        {
                            let cell = core::cell::RefCell::new(&mut vcpu);
                            let mut r =
                                |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                            let mut w = |g: u64, src: &[u8]| {
                                cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                            };
                            let ok = vmod
                                .submit_console_tx_ring(&buf[..len], &mut r, &mut w)
                                .is_some();
                            cell.borrow_mut().regs.rax = u64::from(ok);
                        } else {
                            vcpu.regs.rax = 0;
                        }
                    }
                    VTX_LZ2_VMCALL_PORTAL_OP => {
                        let plen = usize::try_from(args.arg1)
                            .unwrap_or(0)
                            .min(VTX_PORTAL_MAX_PATH);
                        let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
                        if plen > 0
                            && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen])
                        {
                            let mut out_buf = [0u8; 64];
                            let res = {
                                let cell = core::cell::RefCell::new(&mut vcpu);
                                let mut r = |g: u64, dst: &mut [u8]| {
                                    cell.borrow().read_guest_gpa_slice(g, dst)
                                };
                                let mut w = |g: u64, src: &[u8]| {
                                    cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                                };
                                vmod.submit_portal_read_ring(
                                    &pbuf[..plen],
                                    &mut out_buf,
                                    &mut r,
                                    &mut w,
                                )
                            };
                            if let Some((st, n, _)) = res {
                                if n > 0
                                    && args.arg2 != 0
                                    && let Some(out_gpa) =
                                        vcpu.translate_guest_gva_to_gpa(guest_cr3, args.arg2)
                                {
                                    let _ = vcpu.write_guest_gpa_slice_cow(
                                        out_gpa,
                                        &out_buf[..n],
                                        true,
                                    );
                                }
                                vcpu.regs.rax = (u64::from(st) << 32) | (n as u64);
                            } else {
                                vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                            }
                        } else {
                            vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                        }
                    }
                    VTX_LZ2_VMCALL_CLONE_IO => {
                        let cell = core::cell::RefCell::new(&mut vcpu);
                        let mut r =
                            |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                        let mut w = |g: u64, src: &[u8]| {
                            cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                        };
                        let blk_res = vmod.submit_blk_write_read_ring(
                            VTX_LZ2_CLONE_BLK_LBA,
                            expected_blk_magic,
                            &mut r,
                            &mut w,
                        );
                        let net_res = vmod.submit_net_echo_ring(expected_net_tag, &mut r, &mut w);
                        let gpu_res =
                            vmod.submit_gpu_frame_ring(1, false, clone_gpu_color, &mut r, &mut w);
                        if let (Some((bm, _)), Some((nt, _)), Some((gc, _))) =
                            (blk_res, net_res, gpu_res)
                        {
                            blk_magic = bm;
                            net_echo_tag = nt;
                            gpu_crc32 = gc;
                            cell.borrow_mut().regs.rax = 1;
                        } else {
                            cell.borrow_mut().regs.rax = 0;
                        }
                    }
                    VTX_LZ2_VMCALL_CLONE_DONE => {
                        done_args = Some(args);
                        break;
                    }
                    _ => {
                        vcpu.regs.rax = 0;
                    }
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

    let mut portal_isolated = false;
    let mut clone_ok = false;
    if run_err.is_none()
        && let Some(da) = done_args
    {
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let rw_va = da.arg2;
        let mut p_res = [0u8; 24];
        let mut tok_buf = [0u8; 32];
        let read_ok = vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x270, &mut p_res);
        let own_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
        let sib_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
        let trav_ret = u64::from_le_bytes(p_res[16..24].try_into().unwrap());
        let own_len = ((own_ret & 0xFFFF_FFFF) as usize).min(tok_buf.len());
        let tok_ok = own_len > 0
            && vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x300, &mut tok_buf[..own_len]);
        let expected_tok = if clone_id == VTX_LZ2_CLONE_A_ID {
            VTX_LZ2_CLONE_A_TOKEN_DATA
        } else {
            VTX_LZ2_CLONE_B_TOKEN_DATA
        };
        portal_isolated = read_ok
            && tok_ok
            && (own_ret >> 32) == u64::from(PORTAL_STATUS_OK)
            && &tok_buf[..own_len] == expected_tok
            && (sib_ret >> 32) == u64::from(PORTAL_STATUS_EACCES)
            && (trav_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

        let expected_banner = if clone_id == VTX_LZ2_CLONE_A_ID {
            core::str::from_utf8(VTX_LZ2_CLONE_A_BANNER)
                .unwrap_or("")
                .trim()
        } else {
            core::str::from_utf8(VTX_LZ2_CLONE_B_BANNER)
                .unwrap_or("")
                .trim()
        };
        let con_str = String::from_utf8_lossy(vmod.console.tx_bytes());
        let ser_str = String::from_utf8_lossy(bus.serial_bytes());
        let banner_ok = con_str.contains(expected_banner)
            && (!meta.real_linux || ser_str.contains(expected_banner));
        clone_ok = da.arg0 == clone_id
            && da.arg1 == expected_lz2_mutated_sentinel(clone_id)
            && banner_ok
            && portal_isolated;
    }

    let console_out = String::from_utf8_lossy(vmod.console.tx_bytes()).into_owned();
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
        blk_magic,
        net_echo_tag,
        gpu_crc32,
        err: run_err,
    }
}

/// Runs Intel VT-x Phase 20 (`POST /vm/vtx_linux_zygote_probe`):
/// 1. Boots real Linux 6.18.65 `bzImage` with 2-vCPU SMP across simultaneous physical Intel APs
///    (or deterministic fallback guest when built without an embedded `bzImage`), reads real
///    `/proc/version` + `/sys/devices/system/cpu/online`, exercises Modern VirtIO-Console
///    (`1AF4:1043`) & VirtIO-FS Grant Portal (`1AF4:105A`), and reaches Ring-3 `CHECKPOINT`.
/// 2. Persists multi-vCPU + LAPIC + legacy/VirtIO-Modern devices + sparse LZ4 RAM into `CRNVTXL2`
///    (Header CRC32 + SHA-256 + Full CRC32), destroys ALL base RAM (`arena_bytes_mid == 0`), and
///    cold-reloads from `CRNVTXL2` with zero-alloc header verification.
/// 3. Forks TWO concurrent sub-ms CoW clones on separate physical Intel APs (`clone_a || clone_b`),
///    verifying distinct EPTs/VPIDs, isolated Console/Portal/Blk/Net/GPU outputs, preserved base
///    RAM, and `arena_bytes_after == 0`.
pub fn run_vtx_linux_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_linux_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_linux_zygote_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_linux_zygote_err(
                true,
                format!(
                    "Phase 20 requires >= 2 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    // Step 1: Boot real Linux 6.18 2-vCPU SMP (or fallback) -> persist CRNVTXL2 -> destroy to 0 B!
    let base = match boot_and_persist_linux_zygote(caps, mp_plan) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_linux_zygote_err(true, err),
            );
        }
    };

    // Step 2: Verify 0 bytes retained + zero-alloc header verify + cold reload from CRNVTXL2!
    let arena_bytes_mid = mem::vm_arena_used_bytes();
    let header_verify_noalloc_ok = verify_crnvtxl2_header_noalloc(&base.bundle).is_ok();

    let stage23: Result<(VtxLinuxZygoteSummary, serde_json::Value), String> = (|| {
        let reload_t0 = cpu::now_nanos();
        let reloaded_frames = SparseVmFramesGuard::acquire(base.total_chunks)?;
        let reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &base.bundle,
            reloaded_frames.total_bytes(),
            false,
            |page_idx, page| reloaded_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 20 CRNVTXL2 cold reload failed: {e:?}"))?;
        let cold_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;

        let decoded_vcpu0 = reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 20 decode_vcpu(0) failed: {e:?}"))?;
        let dev_bus_snap = VtxDeviceBusSnapshot::decode(&reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 20 dev_bus decode failed: {e:?}"))?;
        let blk_mmio_snap = VtxVirtioBlkSnapshot::decode(&reloaded.meta.virtio_blk_mmio_blob)
            .map_err(|e| format!("Phase 20 blk_mmio decode failed: {e:?}"))?;
        let base_vmod_check = VtxLinuxVirtioBus::decode_snapshot(&reloaded.meta.virtio_modern_blob)
            .map_err(|e| format!("Phase 20 base CRNVTXM2 decode failed: {e:?}"))?;

        // Step 3: Fork TWO concurrent sub-ms CoW clones on separate physical Intel APs!
        let in_vmx_barrier = AtomicU32::new(0);
        let clones_simultaneous = AtomicBool::new(false);
        let abort_clones = AtomicBool::new(false);
        let out_a: SpinMutex<Option<Phase20CloneOutcome>> = SpinMutex::new(None);
        let out_b: SpinMutex<Option<Phase20CloneOutcome>> = SpinMutex::new(None);

        crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
            if worker_id == mp_plan.worker_a {
                *out_a.lock() = Some(run_phase20_clone_on_ap(
                    caps,
                    &reloaded_frames,
                    &reloaded.meta,
                    &decoded_vcpu0,
                    &dev_bus_snap,
                    &blk_mmio_snap,
                    VTX_LZ2_CLONE_A_ID,
                    &in_vmx_barrier,
                    &clones_simultaneous,
                    &abort_clones,
                    None,
                ));
            } else if worker_id == mp_plan.worker_b {
                *out_b.lock() = Some(run_phase20_clone_on_ap(
                    caps,
                    &reloaded_frames,
                    &reloaded.meta,
                    &decoded_vcpu0,
                    &dev_bus_snap,
                    &blk_mmio_snap,
                    VTX_LZ2_CLONE_B_ID,
                    &in_vmx_barrier,
                    &clones_simultaneous,
                    &abort_clones,
                    None,
                ));
            }
        });

        let ca = out_a
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 Clone A produced no outcome"))?;
        if let Some(err) = ca.err {
            return Err(format!("Phase 20 Clone A failed: {err}"));
        }
        let cb = out_b
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 Clone B produced no outcome"))?;
        if let Some(err) = cb.err {
            return Err(format!("Phase 20 Clone B failed: {err}"));
        }

        // Verify base sentinel in reloaded_frames + base VirtIO-Blk sector remain untouched!
        let mut base_sent = [0u8; 8];
        let base_sent_ok = reloaded_frames
            .read_gpa(reloaded.meta.checkpoint_buf_gpa, &mut base_sent)
            && u64::from_le_bytes(base_sent) == VTX_LZ2_BASE_SENTINEL;
        let base_blk_ok = base_vmod_check
            .core
            .blk
            .read_sector_u64(VTX_LZ2_CLONE_BLK_LBA)
            == Some(VTX_LZ2_BASE_BLK_MAGIC);
        let base_preserved = base_sent_ok && base_blk_ok;

        let clone_console_distinct = !ca.console_out.is_empty()
            && !cb.console_out.is_empty()
            && ca.console_out != cb.console_out;
        let clone_portal_isolated = ca.portal_isolated && cb.portal_isolated;
        let clone_blk_isolated = ca.blk_magic == VTX_LZ2_CLONE_A_BLK_MAGIC
            && cb.blk_magic == VTX_LZ2_CLONE_B_BLK_MAGIC
            && ca.blk_magic != cb.blk_magic;
        let clone_net_isolated = ca.net_echo_tag
            == (VTX_LZ2_CLONE_A_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR)
            && cb.net_echo_tag == (VTX_LZ2_CLONE_B_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR)
            && ca.net_echo_tag != cb.net_echo_tag;
        let clone_gpu_distinct = ca.gpu_crc32 != 0
            && cb.gpu_crc32 != 0
            && ca.gpu_crc32 != base.gpu_crc_base
            && cb.gpu_crc32 != base.gpu_crc_base
            && ca.gpu_crc32 != cb.gpu_crc32;

        drop(reloaded_frames);

        let summary = VtxLinuxZygoteSummary {
            real_linux_present: base.real_linux_present,
            kernel_version: base.kernel_version.clone(),
            online_cpus: base.online_cpus.clone(),
            vcpu_count: base.vcpu_count,
            vcpu0_host_apic: base.vcpu0_host_apic,
            vcpu1_host_apic: base.vcpu1_host_apic,
            both_boot_vcpus_in_vmx: base.both_boot_vcpus_in_vmx,
            observed_cpu0: base.observed_cpu0,
            observed_cpu1: base.observed_cpu1,
            observed_cpu_back: base.observed_cpu_back,
            ready_banner_seen: base.ready_banner_seen,
            ecam_5dev_discovered: base.ecam_5dev_discovered,
            base_console_ok: base.base_console_ok,
            base_portal_ok: base.base_portal_ok,
            base_portal_traversal_blocked: base.base_portal_traversal_blocked,
            persist_bundle_bytes: base.bundle.len(),
            persist_compression_ratio_x100: base.persist_compression_ratio_x100,
            header_verify_noalloc_ok,
            arena_bytes_mid,
            cold_reload_us,
            clones_in_vmx_simultaneously: clones_simultaneous.load(Ordering::Acquire),
            clone_a_host_apic: ca.host_apic,
            clone_b_host_apic: cb.host_apic,
            clone_a_vpid: ca.vpid,
            clone_b_vpid: cb.vpid,
            clone_a_eptp: ca.eptp,
            clone_b_eptp: cb.eptp,
            cow_fork_a_us: ca.fork_us,
            cow_fork_b_us: cb.fork_us,
            clone_a_ok: ca.clone_ok,
            clone_b_ok: cb.clone_ok,
            clone_console_distinct,
            clone_portal_isolated,
            clone_blk_isolated,
            clone_net_isolated,
            clone_gpu_distinct,
            base_preserved,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "boot_us": base.boot_us,
            "vcpu0_exits": base.vcpu0_exits,
            "vcpu1_exits": base.vcpu1_exits,
            "dma_base_gpa": base.dma_base_gpa,
            "console_msix_base": base.console_msix_base,
            "portal_msix_base": base.portal_msix_base,
            "persist_us": base.persist_us,
            "persist_zero_pages_elided": base.persist_zero_pages_elided,
            "persist_nonzero_ram_pages": base.persist_nonzero_ram_pages,
            "persisted_vcpus": reloaded.header.vcpu_count,
            "clone_a_exec_us": ca.exec_us,
            "clone_b_exec_us": cb.exec_us,
            "clone_a_exits": ca.exits,
            "clone_b_exits": cb.exits,
            "clone_a_cow_4k_pages": ca.cow_4k_pages,
            "clone_b_cow_4k_pages": cb.cow_4k_pages,
            "clone_a_lazy_splits": ca.lazy_splits,
            "clone_b_lazy_splits": cb.lazy_splits,
            "gpu_crc_base": base.gpu_crc_base,
            "gpu_crc_a": ca.gpu_crc32,
            "gpu_crc_b": cb.gpu_crc32,
            "clone_a_blk_magic": ca.blk_magic,
            "clone_b_blk_magic": cb.blk_magic,
            "clone_a_net_echo": ca.net_echo_tag,
            "clone_b_net_echo": cb.net_echo_tag,
        });
        Ok((summary, extra))
    })();

    drop(base);

    let (mut summary, extra) = match stage23 {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_linux_zygote_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "real_linux_present": summary.real_linux_present,
        "kernel_version": summary.kernel_version,
        "online_cpus": summary.online_cpus,
        "vcpu_count": summary.vcpu_count,
        "vcpu0_host_apic": summary.vcpu0_host_apic,
        "vcpu1_host_apic": summary.vcpu1_host_apic,
        "both_boot_vcpus_in_vmx": summary.both_boot_vcpus_in_vmx,
        "observed_cpu0": summary.observed_cpu0,
        "observed_cpu1": summary.observed_cpu1,
        "observed_cpu_back": summary.observed_cpu_back,
        "ready_banner_seen": summary.ready_banner_seen,
        "ecam_5dev_discovered": summary.ecam_5dev_discovered,
        "base_console_ok": summary.base_console_ok,
        "base_portal_ok": summary.base_portal_ok,
        "base_portal_traversal_blocked": summary.base_portal_traversal_blocked,
        "persist_bundle_bytes": summary.persist_bundle_bytes,
        "persist_compression_ratio_x100": summary.persist_compression_ratio_x100,
        "header_verify_noalloc_ok": summary.header_verify_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "cold_reload_us": summary.cold_reload_us,
        "clones_in_vmx_simultaneously": summary.clones_in_vmx_simultaneously,
        "clone_a_host_apic": summary.clone_a_host_apic,
        "clone_b_host_apic": summary.clone_b_host_apic,
        "clone_a_vpid": summary.clone_a_vpid,
        "clone_b_vpid": summary.clone_b_vpid,
        "clone_a_eptp": summary.clone_a_eptp,
        "clone_b_eptp": summary.clone_b_eptp,
        "cow_fork_a_us": summary.cow_fork_a_us,
        "cow_fork_b_us": summary.cow_fork_b_us,
        "clone_a_ok": summary.clone_a_ok,
        "clone_b_ok": summary.clone_b_ok,
        "clone_console_distinct": summary.clone_console_distinct,
        "clone_portal_isolated": summary.clone_portal_isolated,
        "clone_blk_isolated": summary.clone_blk_isolated,
        "clone_net_isolated": summary.clone_net_isolated,
        "clone_gpu_distinct": summary.clone_gpu_distinct,
        "base_preserved": summary.base_preserved,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 20 real Linux CRNVTXL2 Zygote invariant failed"))
        },
    });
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

fn format_linux_zygote_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "real_linux_present",
            "clones_in_vmx_simultaneously",
            "base_preserved",
        ],
        &error,
    )
}
