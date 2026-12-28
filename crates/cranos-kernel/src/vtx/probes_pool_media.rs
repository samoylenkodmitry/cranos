use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, EptViolationInfo, IoExitInfo,
    MsrExitInfo, VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES, VmcallArgs, VmcsField,
    VmxExitReason, VtxLinuxBootPlan, advance_guest_rip,
};
use cranos_runtime::vtx_fs_pool::{
    ContainerSlotId, VFS_STATUS_OK, VTX_FS_DEFAULT_TAG, VTX_FS_GSI, VTX_FS_MAX_IO_BYTES,
    VTX_FS_MAX_PATH_BYTES, VTX_FS_MMIO_GPA, VTX_POOL_BASE_BANNER, VTX_POOL_BASE_SENTINEL,
    VTX_POOL_RW_BASE_VA, VTX_POOL_SECRET_A, VTX_POOL_SECRET_B, VTX_POOL_VMCALL_CHECKPOINT,
    VTX_POOL_VMCALL_DONE, VTX_POOL_VMCALL_FB_PRESENT, VTX_POOL_VMCALL_FS_READ,
    VTX_POOL_VMCALL_UDP_RECV, VTX_POOL_VMCALL_UDP_SEND, VTX_POOL_VMCALL_YIELD, VtxContainerPool,
    VtxFsMountAccess, VtxPoolNatRouter, VtxPoolProbeSummary, VtxVirtioFs, VtxVirtioFsSnapshot,
    build_vtx_pool_initramfs,
};
use cranos_runtime::vtx_gpu_snap::{
    VIRTIO_GPU_CAPSET_VENUS, VIRTIO_GPU_CAPSET_VIRGL2, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
    VIRTIO_GPU_RESP_OK_NODATA, VTX_GPU_MMIO_GPA, VTX_GPU_QUEUE_CONTROL, VTX_GPU_QUEUE_CURSOR,
    VTX_GS_BASE_BANNER, VTX_GS_BASE_SENTINEL, VTX_GS_RELOAD_TAG, VTX_GS_RW_BASE_VA,
    VTX_GS_VMCALL_CHECKPOINT, VTX_GS_VMCALL_DONE, VTX_GS_VMCALL_GPU_FRAME, VtxGpuBackingEntry,
    VtxGpuRect, VtxGpuSnapProbeSummary, VtxPersistedZygote, VtxVirtioGpu, VtxVirtioGpuSnapshot,
    build_vtx_gpu_snap_initramfs,
};
use cranos_runtime::vtx_input::{VTX_CTR_UDP_FRAME_LEN, VtxContainerSession};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn, extract_mmio_store};
use cranos_runtime::vtx_net_fb::{
    FB_REG_GPA_HI, FB_REG_GPA_LO, FB_REG_HEIGHT, FB_REG_STRIDE, FB_REG_WIDTH, VTX_FB_PROBE_HEIGHT,
    VTX_FB_PROBE_WIDTH,
};
use cranos_runtime::vtx_snd_mp::{
    VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000, VIRTIO_SND_S_BAD_MSG, VIRTIO_SND_S_OK,
    VTX_MP_BASE_BANNER, VTX_MP_BASE_SENTINEL, VTX_MP_RW_BASE_VA, VTX_MP_VMCALL_CHECKPOINT,
    VTX_MP_VMCALL_DONE, VTX_MP_VMCALL_SND_TX, VTX_SND_CHANNELS, VTX_SND_GSI, VTX_SND_MMIO_GPA,
    VTX_SND_PROBE_BYTES, VTX_SND_QUEUE_CONTROL, VTX_SND_QUEUE_TX, VtxMpSndProbeSummary,
    VtxParallelPlan, VtxPcmParams, VtxPcmState, VtxVirtioSnd, VtxVirtioSndSnapshot,
    build_vtx_mp_initramfs, mix_two_virtio_snd_streams,
};
use cranos_runtime::vtx_zygote::VtxZygoteSnapshot;

use super::ept::{EptTable, GuestRamBacking, VmArenaGuard};
use super::vcpu::{VtxVcpu, filter_linux_cpuid};
use super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, IrqDisableGuard,
    ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_WALL_NS, VTX_PROBE_LOCK, VmxRootGuard,
    VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
    format_vtx_probe_err_fields, merge_json_object, probe, vmread, vmwrite, vtx_enter_guest,
};
use super::zygote::read_arena_u64;

// ============================================================================
// Live Multi-Container Concurrent Pool, VirtIO-FS & Isolated NAT Proof
// (`POST /vm/vtx_pool_probe`)
// ============================================================================

#[derive(Default)]
struct PoolQuantumTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    fs_mmio_accesses: u32,
    fb_presents: u32,
    yielded: bool,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn dispatch_virtio_fs_mmio(
        &mut self,
        fs: &mut VtxVirtioFs,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !fs.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-FS MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - fs.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = fs.mmio_write(off, width, written);
            bus.set_ioapic_irq(fs.gsi(), eff.irq_level);
            if let Some(q_idx) = eff.notify_queue {
                let res = fs.process_queue(
                    q_idx,
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(fs.gsi(), res.irq_level || fs.irq_level());
            }
        } else {
            let val = u64::from(fs.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-FS MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_pool_quantum(
        &mut self,
        slot_id: ContainerSlotId,
        session: &mut VtxContainerSession,
        fs: &mut VtxVirtioFs,
        nat: &mut VtxPoolNatRouter,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> PoolQuantumTelemetry {
        let mut t = PoolQuantumTelemetry::default();
        if let Err(err) = self.activate_vmcs() {
            t.error = Some(err);
            return t;
        }
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x pool slot {} exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    slot_id.0, t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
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
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset inside pool slot"));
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
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_POOL_VMCALL_FS_READ => {
                            let plen = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            let mut path_buf = [0u8; VTX_FS_MAX_PATH_BYTES];
                            let mut data_buf = [0u8; VTX_FS_MAX_IO_BYTES];
                            if plen <= VTX_FS_MAX_PATH_BYTES
                                && self.read_guest_gva_slice(
                                    guest_cr3,
                                    args.arg0,
                                    &mut path_buf[..plen],
                                )
                            {
                                let res = fs.read_file_into(&path_buf[..plen], 0, &mut data_buf);
                                if res.status == VFS_STATUS_OK && res.value_len > 0 {
                                    match self.write_guest_gva_slice(
                                        guest_cr3,
                                        args.arg2,
                                        &data_buf[..res.value_len as usize],
                                        allow_cow,
                                    ) {
                                        Ok(splits) => {
                                            t.cow_faults = t.cow_faults.saturating_add(splits);
                                        }
                                        Err(err) => {
                                            t.error = Some(err);
                                            break;
                                        }
                                    }
                                }
                                self.regs.rax =
                                    (u64::from(res.status) << 32) | u64::from(res.value_len);
                            } else {
                                self.regs.rax = 22u64 << 32; // EINVAL
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_UDP_SEND => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_CTR_UDP_FRAME_LEN {
                                let mut frame = [0u8; VTX_CTR_UDP_FRAME_LEN];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut frame)
                                    && nat.submit_tx(slot_id, &frame)
                                {
                                    self.regs.rax = VTX_CTR_UDP_FRAME_LEN as u64;
                                } else {
                                    self.regs.rax = u64::MAX;
                                }
                            } else {
                                self.regs.rax = u64::MAX;
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_UDP_RECV => {
                            let cap = usize::try_from(args.arg1).unwrap_or(0);
                            if let Some(reply) = nat.take_rx(slot_id)
                                && reply.len() <= cap
                            {
                                match self
                                    .write_guest_gva_slice(guest_cr3, args.arg0, &reply, allow_cow)
                                {
                                    Ok(splits) => {
                                        t.cow_faults = t.cow_faults.saturating_add(splits);
                                        self.regs.rax = reply.len() as u64;
                                    }
                                    Err(err) => {
                                        t.error = Some(err);
                                        break;
                                    }
                                }
                            } else {
                                self.regs.rax = 0;
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_FB_PRESENT => {
                            let fb_va = args.arg0;
                            let width = (args.arg1 & 0xFFFF) as u32;
                            let height = ((args.arg1 >> 16) & 0xFFFF) as u32;
                            let stride = args.arg2 as u32;
                            session.fb.mmio_write(FB_REG_WIDTH, width);
                            session.fb.mmio_write(FB_REG_HEIGHT, height);
                            session.fb.mmio_write(FB_REG_STRIDE, stride);
                            session.fb.mmio_write(FB_REG_GPA_LO, fb_va as u32);
                            session.fb.mmio_write(FB_REG_GPA_HI, (fb_va >> 32) as u32);
                            match session.fb.present(|addr, dst| {
                                self.read_guest_gva_slice(guest_cr3, addr, dst)
                            }) {
                                Ok(info) => {
                                    t.fb_presents = t.fb_presents.saturating_add(1);
                                    self.regs.rax =
                                        (u64::from(info.seq) << 32) | u64::from(info.crc32);
                                }
                                Err(err) => {
                                    t.error = Some(format!(
                                        "pool slot {} FB_PRESENT failed: {err:?}",
                                        slot_id.0
                                    ));
                                    break;
                                }
                            }
                            continue;
                        }
                        VTX_POOL_VMCALL_YIELD => {
                            self.regs.rax = 0;
                            t.yielded = true;
                            break;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("pool guest halted before DONE VMCALL"));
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
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    let mut dummy_tx = 0u32;
                    let mut dummy_rx = 0u32;
                    match self.dispatch_virtio_net_mmio(
                        &mut session.net,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                        &mut dummy_tx,
                        &mut dummy_rx,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_guest_fb_mmio(
                        &mut session.fb,
                        gpa,
                        guest_rip,
                        &mut t.fb_presents,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_input_mmio(
                        &mut session.input,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_fs_mmio(fs, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.fs_mmio_accesses = t.fs_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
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

/// Runs the live dual-container concurrent Intel VT-x pool end-to-end proof (`POST /vm/vtx_pool_probe`):
/// cold-boots Linux 6.18.65 once to Ring-3 Zygote checkpoint, forks TWO concurrent isolated CoW
/// Ring-3 containers (Container A & Container B) under one shared `VmxRootGuard`, round-robin
/// time-slices them via `VMPTRLD`, enforces per-container `VtxVirtioFs` allowlists + `EACCES`
/// cross-mount/traversal denial, isolated NAT/UDP (`FROM_A`->`ACK_A`, `FROM_B`->`ACK_B`), distinct
/// RGBA8888 framebuffers, mid-flight destruction of Container A while Container B finishes cleanly
/// (`CRANOS_VTX_POOL_DUAL_OK`), and verifies `arena_bytes_after == 0`.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_pool_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_pool_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_pool_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_pool_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_pool_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return ("422 Unprocessable Entity", format_pool_probe_err(true, err));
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
                format_pool_probe_err(true, format!("invalid pool Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return ("503 Service Unavailable", format_pool_probe_err(true, err));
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
            format_pool_probe_err(true, format!("populate pool Linux RAM failed: {err:?}")),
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
                format_pool_probe_err(true, format!("build pool EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 base once to Ring-3 CHECKPOINT VMCALL.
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
                format_pool_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_fs = VtxVirtioFs::new(VTX_FS_MMIO_GPA, VTX_FS_GSI, VTX_FS_DEFAULT_TAG);
    let mut base_nat = VtxPoolNatRouter::new();
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_pool_quantum(
        ContainerSlotId(0),
        &mut base_session,
        &mut base_fs,
        &mut base_nat,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_POOL_VMCALL_CHECKPOINT,
        false,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_fs_mmio_probed = boot_stage.fs_mmio_accesses > 0;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                format!(
                    "pool base boot failed ({err}); serial_tail={:?}",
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
            format_pool_probe_err(
                true,
                format!(
                    "pool base did not reach CHECKPOINT VMCALL in {} exits",
                    boot_stage.exits
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("missing pool CHECKPOINT VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                format!("failed translating pool state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    // Exit VMX root on base_vcpu before entering shared pooled VmxRootGuard.
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.into_vec(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_POOL_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool CRNVTXZ1 validate failed: {err:?}")),
            );
        }
    };

    // Stage 2: Enter shared VMX root guard and fork BOTH Container A & Container B concurrently!
    let root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };

    let fork_a_t0 = cpu::now_nanos();
    let mut vcpu_a = match VtxVcpu::from_snapshot_cow_pooled(
        caps,
        &decoded_parts.vcpu,
        base_ram_hpa,
        base_ram_bytes,
        &root,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    if let Err(err) = vcpu_a.enable_linux_preemption_timer() {
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    vcpu_a.regs.rax = 0; // slot_id = 0 (Container A)
    let a_fork_us = cpu::now_nanos().saturating_sub(fork_a_t0) / 1_000;
    let a_vpid = vcpu_a.vpid();

    let fork_b_t0 = cpu::now_nanos();
    let mut vcpu_b = match VtxVcpu::from_snapshot_cow_pooled(
        caps,
        &decoded_parts.vcpu,
        base_ram_hpa,
        base_ram_bytes,
        &root,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, err),
            );
        }
    };
    if let Err(err) = vcpu_b.enable_linux_preemption_timer() {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    vcpu_b.regs.rax = 1; // slot_id = 1 (Container B)
    let b_fork_us = cpu::now_nanos().saturating_sub(fork_b_t0) / 1_000;
    let b_vpid = vcpu_b.vpid();

    let mut pool = VtxContainerPool::new();
    let Some(slot_a_id) = pool.spawn_slot(a_vpid, cpu::tsc_hz()) else {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("failed spawning pool slot A")),
        );
    };
    let Some(slot_b_id) = pool.spawn_slot(b_vpid, cpu::tsc_hz()) else {
        drop(vcpu_b);
        drop(vcpu_a);
        drop(root);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, String::from("failed spawning pool slot B")),
        );
    };

    // Configure isolated device + VFS allowlist scopes for Container A and Container B.
    // Both secrets exist in the backing table so cross-mount denial proves real EACCES enforcement.
    for (slot_id, allow_prefix) in [(slot_a_id, "/slot_a"), (slot_b_id, "/slot_b")] {
        let Some(slot) = pool.slot_mut(slot_id) else {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, String::from("missing spawned pool slot")),
            );
        };
        if let Err(err) = slot.session.bus.restore_snapshot(&decoded_parts.device_bus) {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool slot bus restore failed: {err:?}")),
            );
        }
        slot.session
            .bus
            .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
        if let Err(err) = slot.session.blk.restore_snapshot(&decoded_parts.virtio_blk) {
            drop(vcpu_b);
            drop(vcpu_a);
            drop(root);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_pool_probe_err(true, format!("pool slot blk restore failed: {err:?}")),
            );
        }
        slot.fs.add_mount(allow_prefix, VtxFsMountAccess::ReadOnly);
        slot.fs.seed_file("/slot_a/secret.txt", &VTX_POOL_SECRET_A);
        slot.fs.seed_file("/slot_b/secret.txt", &VTX_POOL_SECRET_B);
    }

    let mut sys_a = GuestSyscallMsrGuard::capture_host();
    sys_a.import_guest(decoded_zygote.syscall_msrs);
    let mut sh_a = ShadowMsrMap::from_slice(&decoded_zygote.shadow_msrs);

    let mut sys_b = GuestSyscallMsrGuard::capture_host();
    sys_b.import_guest(decoded_zygote.syscall_msrs);
    let mut sh_b = ShadowMsrMap::from_slice(&decoded_zygote.shadow_msrs);

    let mut opt_vcpu_a = Some(vcpu_a);
    let mut opt_vcpu_b = Some(vcpu_b);
    let mut a_done_args: Option<VmcallArgs> = None;
    let mut b_done_args: Option<VmcallArgs> = None;
    let mut a_cpl = 0u8;
    let mut b_cpl = 0u8;
    let mut a_cow_pages = 0usize;
    let mut b_cow_pages = 0usize;
    let mut a_quanta = 0u32;
    let mut b_quanta = 0u32;
    let mut a_destroyed_while_b_active = false;
    let mut b_quanta_after_a_destroyed = 0u32;
    let mut fs_a_snapshot_crc_ok = false;
    let mut fs_b_snapshot_crc_ok = false;
    let mut fs_a_snap_bytes = 0usize;
    let mut fs_b_snap_bytes = 0usize;
    let mut b_serial = String::new();
    let mut pool_err: Option<String> = None;

    // Stage 3: Interleaved round-robin quantum scheduling across both live VMCSs!
    let mut sched_steps = 0u32;
    while let Some(active_id) = pool.next_runnable_slot() {
        sched_steps += 1;
        if sched_steps > 256 {
            pool_err = Some(String::from("pool scheduler exceeded 256 quanta"));
            break;
        }
        if active_id == slot_a_id {
            a_quanta += 1;
            let Some(vcpu) = opt_vcpu_a.as_mut() else {
                pool_err = Some(String::from("slot A scheduled after teardown"));
                break;
            };
            // Split pool borrows cleanly via raw-free helper: take slot_a temporarily or borrow nat separately?
            // Use `pool.slot_mut` + local NAT? Wait: `pool.slot_mut` and `pool.nat_mut` borrow `pool`!
            // Keep `nat` inside `pool` cleanly by swapping with `core::mem::take` for the quantum!
            let mut nat_tmp = core::mem::take(pool.nat_mut());
            let q = {
                let Some(slot) = pool.slot_mut(slot_a_id) else {
                    *pool.nat_mut() = nat_tmp;
                    pool_err = Some(String::from("slot A missing"));
                    break;
                };
                vcpu.run_linux_pool_quantum(
                    slot_a_id,
                    &mut slot.session,
                    &mut slot.fs,
                    &mut nat_tmp,
                    &mut sys_a,
                    &mut sh_a,
                    VTX_POOL_VMCALL_DONE,
                    true,
                    5_000,
                )
            };
            *pool.nat_mut() = nat_tmp;
            if let Some(err) = q.error {
                pool_err = Some(format!("Container A failed: {err}"));
                break;
            }
            if q.stopped_at_vmcall {
                a_cpl = q.vmcall_cpl;
                a_done_args = q.vmcall_args;
                a_cow_pages = vcpu.cow_pages.len();
                if let Some(slot) = pool.slot(slot_a_id) {
                    let snap = slot.fs.capture_snapshot();
                    let enc = snap.encode();
                    fs_a_snap_bytes = enc.len();
                    fs_a_snapshot_crc_ok =
                        VtxVirtioFsSnapshot::decode(&enc).is_ok_and(|dec| dec == snap);
                }
                // Destroy Container A MID-FLIGHT while Container B is still alive & scheduled!
                a_destroyed_while_b_active = opt_vcpu_b.is_some();
                drop(opt_vcpu_a.take());
                pool.destroy_slot(slot_a_id);
            }
        } else if active_id == slot_b_id {
            b_quanta += 1;
            if opt_vcpu_a.is_none() {
                b_quanta_after_a_destroyed += 1;
            }
            let Some(vcpu) = opt_vcpu_b.as_mut() else {
                pool_err = Some(String::from("slot B scheduled after teardown"));
                break;
            };
            let mut nat_tmp = core::mem::take(pool.nat_mut());
            let q = {
                let Some(slot) = pool.slot_mut(slot_b_id) else {
                    *pool.nat_mut() = nat_tmp;
                    pool_err = Some(String::from("slot B missing"));
                    break;
                };
                vcpu.run_linux_pool_quantum(
                    slot_b_id,
                    &mut slot.session,
                    &mut slot.fs,
                    &mut nat_tmp,
                    &mut sys_b,
                    &mut sh_b,
                    VTX_POOL_VMCALL_DONE,
                    true,
                    5_000,
                )
            };
            *pool.nat_mut() = nat_tmp;
            if let Some(err) = q.error {
                pool_err = Some(format!("Container B failed: {err}"));
                break;
            }
            if q.stopped_at_vmcall {
                b_cpl = q.vmcall_cpl;
                b_done_args = q.vmcall_args;
                b_cow_pages = vcpu.cow_pages.len();
                if let Some(slot) = pool.slot(slot_b_id) {
                    b_serial =
                        String::from_utf8_lossy(slot.session.bus.serial_bytes()).into_owned();
                    let snap = slot.fs.capture_snapshot();
                    let enc = snap.encode();
                    fs_b_snap_bytes = enc.len();
                    fs_b_snapshot_crc_ok =
                        VtxVirtioFsSnapshot::decode(&enc).is_ok_and(|dec| dec == snap);
                }
                drop(opt_vcpu_b.take());
                pool.destroy_slot(slot_b_id);
            }
        }
    }

    // Guaranteed clean teardown order: pooled vCPUs -> VmxRootGuard (`vmxoff`) -> VM arena!
    drop(opt_vcpu_a.take());
    drop(opt_vcpu_b.take());
    let nat_stats = pool.nat().stats();
    let active_after = pool.active_count();
    let lifecycle = pool.lifecycle_counts();
    drop(root);

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_POOL_BASE_SENTINEL
        && base_sentinel_after == VTX_POOL_BASE_SENTINEL;
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    if let Some(err) = pool_err {
        return (
            "500 Internal Server Error",
            format_pool_probe_err(true, err),
        );
    }
    let (Some(a_args), Some(b_args)) = (a_done_args, b_done_args) else {
        return (
            "500 Internal Server Error",
            format_pool_probe_err(
                true,
                String::from("pool containers did not both reach DONE"),
            ),
        );
    };

    let a_status_bits = (a_args.arg2 & 0xFFFF_FFFF) as u32;
    let b_status_bits = (b_args.arg2 & 0xFFFF_FFFF) as u32;
    let summary = VtxPoolProbeSummary {
        checkpoint_cpl,
        a_vpid,
        b_vpid,
        base_vpid,
        a_cpl,
        b_cpl,
        a_fork_us,
        b_fork_us,
        a_quanta,
        b_quanta,
        b_quanta_after_a_destroyed,
        a_destroyed_while_b_active,
        a_secret: a_args.arg0,
        b_secret: b_args.arg0,
        a_sibling_status: (a_status_bits & 0xFF) as u8,
        a_traversal_status: ((a_status_bits >> 8) & 0xFF) as u8,
        b_sibling_status: (b_status_bits & 0xFF) as u8,
        b_traversal_status: ((b_status_bits >> 8) & 0xFF) as u8,
        b_post_teardown_fs_ok: (b_status_bits & 0x1_0000) != 0,
        a_udp_ack: a_args.arg1,
        b_udp_ack: b_args.arg1,
        a_fb_crc32: (a_args.arg2 >> 32) as u32,
        b_fb_crc32: (b_args.arg2 >> 32) as u32,
        a_cow_pages,
        b_cow_pages,
        fs_a_snapshot_crc_ok,
        fs_b_snapshot_crc_ok,
        base_sentinel_preserved,
        b_serial: b_serial.clone(),
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_POOL_BASE_BANNER.trim_end());
    let ok = summary.all_passed(caps.vpid_supported)
        && state_va == VTX_POOL_RW_BASE_VA
        && base_banner_seen
        && virtio_fs_mmio_probed
        && active_after == 0
        && lifecycle == (2, 2)
        && nat_stats.tx_routed == 2
        && nat_stats.rx_delivered == 2;
    let error = if ok {
        None
    } else {
        Some(format!(
            "pool probe assertion failed: summary={summary:?} base_banner={base_banner_seen} fs_mmio={virtio_fs_mmio_probed} active_after={active_after} nat={nat_stats:?}"
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "checkpoint_cpl": checkpoint_cpl,
        "base_banner_seen": base_banner_seen,
        "virtio_fs_mmio_probed": virtio_fs_mmio_probed,
        "base_vpid": base_vpid,
        "a_vpid": a_vpid,
        "b_vpid": b_vpid,
        "a_cpl": a_cpl,
        "b_cpl": b_cpl,
        "a_fork_us": a_fork_us,
        "b_fork_us": b_fork_us,
        "a_quanta": a_quanta,
        "b_quanta": b_quanta,
        "a_destroyed_while_b_active": a_destroyed_while_b_active,
        "b_quanta_after_a_destroyed": b_quanta_after_a_destroyed,
        "b_post_teardown_fs_ok": summary.b_post_teardown_fs_ok,
        "a_secret": summary.a_secret,
        "b_secret": summary.b_secret,
        "a_sibling_status": summary.a_sibling_status,
        "a_traversal_status": summary.a_traversal_status,
        "b_sibling_status": summary.b_sibling_status,
        "b_traversal_status": summary.b_traversal_status,
        "a_udp_ack": summary.a_udp_ack,
        "b_udp_ack": summary.b_udp_ack,
        "nat_tx_routed": nat_stats.tx_routed,
        "nat_rx_delivered": nat_stats.rx_delivered,
        "a_fb_crc32": summary.a_fb_crc32,
        "b_fb_crc32": summary.b_fb_crc32,
        "a_cow_pages": a_cow_pages,
        "b_cow_pages": b_cow_pages,
        "fs_a_snapshot_bytes": fs_a_snap_bytes,
        "fs_a_snapshot_crc_ok": fs_a_snapshot_crc_ok,
        "fs_b_snapshot_bytes": fs_b_snap_bytes,
        "fs_b_snapshot_crc_ok": fs_b_snapshot_crc_ok,
        "base_sentinel_preserved": base_sentinel_preserved,
        "b_serial": b_serial,
        "active_slots_after": active_after,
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

fn format_pool_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "a_destroyed_while_b_active",
            "b_post_teardown_fs_ok",
            "fs_a_snapshot_crc_ok",
            "fs_b_snapshot_crc_ok",
            "base_sentinel_preserved",
        ],
        &error,
    )
}
#[derive(Default)]
struct MpSndStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    snd_mmio_accesses: u32,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn dispatch_virtio_snd_mmio(
        &mut self,
        snd: &mut VtxVirtioSnd,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !snd.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Snd MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - snd.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = snd.mmio_write(off, width, written);
            bus.set_ioapic_irq(snd.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_SND_QUEUE_CONTROL) => {
                    let res = snd.process_control_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(snd.gsi(), res.irq_level || snd.irq_level());
                }
                Some(VTX_SND_QUEUE_TX) => {
                    let res = snd.process_tx_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(snd.gsi(), res.irq_level || snd.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(snd.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Snd MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_mp_snd_stage(
        &mut self,
        session: &mut VtxContainerSession,
        snd: &mut VtxVirtioSnd,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> MpSndStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = MpSndStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x MP audio stage exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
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
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset in MP audio stage"));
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
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_MP_VMCALL_SND_TX => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_SND_PROBE_BYTES {
                                let mut pcm = [0u8; VTX_SND_PROBE_BYTES];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut pcm) {
                                    if snd.pcm_state() == VtxPcmState::Idle {
                                        let params = VtxPcmParams {
                                            buffer_bytes: (VTX_SND_PROBE_BYTES * 2) as u32,
                                            period_bytes: VTX_SND_PROBE_BYTES as u32,
                                            features: 0,
                                            channels: VTX_SND_CHANNELS,
                                            format: VIRTIO_SND_PCM_FMT_S16,
                                            rate: VIRTIO_SND_PCM_RATE_48000,
                                        };
                                        let _ = snd.control_pcm_set_params(0, params);
                                        let _ = snd.control_pcm_prepare(0);
                                        let _ = snd.control_pcm_start(0);
                                    }
                                    let st = snd.submit_tx_pcm(0, &pcm);
                                    self.regs.rax = (u64::from(st) << 32)
                                        | u64::from(if st == VIRTIO_SND_S_OK {
                                            snd.last_tx_crc32()
                                        } else {
                                            0
                                        });
                                } else {
                                    self.regs.rax = u64::from(VIRTIO_SND_S_BAD_MSG) << 32;
                                }
                            } else {
                                self.regs.rax = u64::from(VIRTIO_SND_S_BAD_MSG) << 32;
                            }
                            continue;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("MP guest halted before DONE VMCALL"));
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
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_snd_mmio(snd, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.snd_mmio_accesses = t.snd_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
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

struct MpParallelWorkerOutcome {
    lapic_id: u32,
    phys_slot: usize,
    vpid: u16,
    cpl: u8,
    fork_us: u64,
    exec_us: u64,
    exits: u32,
    cow_pages: usize,
    done_args: Option<VmcallArgs>,
    serial: String,
    snd: VtxVirtioSnd,
    snd_snapshot_bytes: usize,
    snd_snapshot_crc_ok: bool,
    error: Option<String>,
}

/// Runs the live multi-core AP parallel Intel VT-x + VirtIO-Snd PCM audio end-to-end proof
/// (`POST /vm/vtx_mp_snd_probe`):
/// - Cold-boots Linux 6.18.65 once on BSP to Ring-3 Zygote checkpoint.
/// - Dispatches two distinct physical Intel cores simultaneously via `smp::parallel_run` (AP Core 1
///   and AP Core 2 when `>= 3` unreserved cores are online, or BSP and AP Core 1 on 2-core hosts).
/// - Both cores independently enter Intel VMX root (`VMXON`), load disjoint VMCSs, EPT CoW roots,
///   and VPIDs, synchronize at an atomic VMX-root rendezvous proving simultaneous dual-core VMX
///   root (`lapic_id_a != lapic_id_b`), and execute Container A (444 Hz tone) and Container B
///   (889 Hz tone) in true hardware parallel.
/// - Streams both `VtxVirtioSnd` PCM buffers through CranOS's real-time `Mixer`, verifies distinct
///   `CRNVTXA1` snapshots, non-zero mixed stereo peak, zero underruns, untouched base RAM sentinel,
///   clean `VMXOFF` on every core, and `arena_bytes_after == 0`.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_mp_snd_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_mp_snd_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_mp_snd_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_mp_snd_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_mp_snd_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for multi-core parallel VT-x (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let initrd = build_vtx_mp_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_mp_snd_probe_err(true, err),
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
                format_mp_snd_probe_err(true, format!("invalid MP Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_mp_snd_probe_err(true, err),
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
            format_mp_snd_probe_err(true, format!("populate MP Linux RAM failed: {err:?}")),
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
                format_mp_snd_probe_err(true, format!("build MP EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 base once on BSP to Ring-3 CHECKPOINT VMCALL.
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
                format_mp_snd_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_snd = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_mp_snd_stage(
        &mut base_session,
        &mut base_snd,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_MP_VMCALL_CHECKPOINT,
        false,
        200_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_snd_mmio_probed = boot_stage.snd_mmio_accesses > 0;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(
                true,
                format!(
                    "MP base boot failed ({err}); serial_tail={:?}",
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
            format_mp_snd_probe_err(
                true,
                format!(
                    "MP base did not reach CHECKPOINT in {} exits",
                    boot_stage.exits
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("missing MP CHECKPOINT args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(
                true,
                format!("failed translating MP state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, err),
            );
        }
    };
    // Exit VMX root on BSP cleanly before dispatching parallel physical cores!
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.into_vec(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_MP_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, format!("MP CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_mp_snd_probe_err(true, format!("MP CRNVTXZ1 validate failed: {err:?}")),
            );
        }
    };

    // Stage 2: Execute Container A & Container B SIMULTANEOUSLY on distinct physical Intel cores!
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let abort_barrier = AtomicBool::new(false);
    let slot_results: [SpinMutex<Option<MpParallelWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let tsc_hz = cpu::tsc_hz();
    let parallel_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let slot_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };

        let lapic_id = current_lapic_id();
        let phys_slot = crate::smp::current_physical_slot();
        let mut snd = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);

        let fail = |msg: String, snd_owned: VtxVirtioSnd| {
            abort_barrier.store(true, Ordering::Release);
            *slot_results[slot_idx].lock() = Some(MpParallelWorkerOutcome {
                lapic_id,
                phys_slot,
                vpid: 0,
                cpl: 0,
                fork_us: 0,
                exec_us: 0,
                exits: 0,
                cow_pages: 0,
                done_args: None,
                serial: String::new(),
                snd: snd_owned,
                snd_snapshot_bytes: 0,
                snd_snapshot_crc_ok: false,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err, snd);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err, snd);
            return;
        }

        let fork_t0 = cpu::now_nanos();
        let mut vcpu = match VtxVcpu::from_snapshot_cow(
            caps,
            &decoded_parts.vcpu,
            base_ram_hpa,
            base_ram_bytes,
        ) {
            Ok(v) => v,
            Err(err) => {
                fail(
                    format!("core {lapic_id} CoW VMXON/VMCS init failed: {err}"),
                    snd,
                );
                return;
            }
        };
        if let Err(err) = vcpu.enable_linux_preemption_timer() {
            drop(vcpu);
            fail(err, snd);
            return;
        }
        vcpu.regs.rax = slot_idx as u64;
        let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
        let vpid = vcpu.vpid();

        // Atomic rendezvous barrier: BOTH cores are simultaneously inside hardware Intel VMX root!
        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let barrier_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(barrier_t0) > 3_000_000_000
            {
                drop(vcpu);
                fail(
                    format!("core {lapic_id} VMX rendezvous barrier timed out/aborted"),
                    snd,
                );
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        let mut session = VtxContainerSession::new(tsc_hz);
        if let Err(err) = session.bus.restore_snapshot(&decoded_parts.device_bus) {
            drop(vcpu);
            fail(format!("core {lapic_id} bus restore failed: {err:?}"), snd);
            return;
        }
        session
            .bus
            .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
        if let Err(err) = session.blk.restore_snapshot(&decoded_parts.virtio_blk) {
            drop(vcpu);
            fail(format!("core {lapic_id} blk restore failed: {err:?}"), snd);
            return;
        }
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
        let mut shadow_msrs = ShadowMsrMap::from_slice(&decoded_zygote.shadow_msrs);

        let exec_t0 = cpu::now_nanos();
        let stage = vcpu.run_linux_mp_snd_stage(
            &mut session,
            &mut snd,
            &mut syscall_msrs,
            &mut shadow_msrs,
            VTX_MP_VMCALL_DONE,
            true,
            50_000,
        );
        let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
        let cow_pages = vcpu.cow_pages.len();
        let serial = String::from_utf8_lossy(session.bus.serial_bytes()).into_owned();
        // Cleanly execute `invvpid` -> `vmclear` -> `vmxoff` on THIS physical core before returning!
        drop(vcpu);

        let snd_snap = snd.capture_snapshot();
        let encoded_snd = snd_snap.encode();
        let snd_snapshot_crc_ok =
            VtxVirtioSndSnapshot::decode(&encoded_snd).is_ok_and(|dec| dec == snd_snap);

        let error = stage.error.or_else(|| {
            (!stage.stopped_at_vmcall).then(|| {
                format!(
                    "core {lapic_id} slot {slot_idx} did not reach DONE in {} exits; serial={serial:?}",
                    stage.exits
                )
            })
        });
        *slot_results[slot_idx].lock() = Some(MpParallelWorkerOutcome {
            lapic_id,
            phys_slot,
            vpid,
            cpl: stage.vmcall_cpl,
            fork_us,
            exec_us,
            exits: stage.exits,
            cow_pages,
            done_args: stage.vmcall_args,
            serial,
            snd,
            snd_snapshot_bytes: encoded_snd.len(),
            snd_snapshot_crc_ok,
            error,
        });
    });
    let parallel_wall_us = cpu::now_nanos().saturating_sub(parallel_t0) / 1_000;

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_MP_BASE_SENTINEL
        && base_sentinel_after == VTX_MP_BASE_SENTINEL;
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let Some(mut res_a) = slot_results[0].lock().take() else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("worker A produced no outcome")),
        );
    };
    let Some(mut res_b) = slot_results[1].lock().take() else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("worker B produced no outcome")),
        );
    };
    if let Some(err) = res_a.error {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, err),
        );
    }
    if let Some(err) = res_b.error {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, err),
        );
    }
    let (Some(a_args), Some(b_args)) = (res_a.done_args, res_b.done_args) else {
        return (
            "500 Internal Server Error",
            format_mp_snd_probe_err(true, String::from("missing parallel DONE VMCALL args")),
        );
    };

    // Stage 3: Mix Container A's ~444 Hz & Container B's ~889 Hz PCM through CranOS's Mixer!
    let mix = mix_two_virtio_snd_streams(&mut res_a.snd, &mut res_b.snd, cpu::now_nanos());
    let both_in_vmx_simultaneously = both_in_vmx.load(Ordering::Acquire);

    let summary = VtxMpSndProbeSummary {
        checkpoint_cpl,
        base_vpid,
        a_vpid: res_a.vpid,
        b_vpid: res_b.vpid,
        lapic_id_a: res_a.lapic_id,
        lapic_id_b: res_b.lapic_id,
        both_in_vmx_simultaneously,
        a_cpl: res_a.cpl,
        b_cpl: res_b.cpl,
        a_mutated: a_args.arg1,
        b_mutated: b_args.arg1,
        a_cow_pages: res_a.cow_pages,
        b_cow_pages: res_b.cow_pages,
        a_snd_status: (a_args.arg2 >> 32) as u32,
        b_snd_status: (b_args.arg2 >> 32) as u32,
        a_pcm_crc32: (a_args.arg2 & 0xFFFF_FFFF) as u32,
        b_pcm_crc32: (b_args.arg2 & 0xFFFF_FFFF) as u32,
        snd_a_snapshot_crc_ok: res_a.snd_snapshot_crc_ok,
        snd_b_snapshot_crc_ok: res_b.snd_snapshot_crc_ok,
        mixed_peak: mix.mixed_peak,
        mixed_crc32: mix.mixed_crc32,
        mixer_underruns: mix.underruns,
        a_serial: res_a.serial.clone(),
        b_serial: res_b.serial.clone(),
        base_sentinel_preserved,
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_MP_BASE_BANNER.trim_end());
    let ok = summary.all_passed(caps.vpid_supported)
        && state_va == VTX_MP_RW_BASE_VA
        && base_banner_seen
        && virtio_snd_mmio_probed
        && a_args.arg0 == 0
        && b_args.arg0 == 1
        && mix.bytes_from_a == VTX_SND_PROBE_BYTES
        && mix.bytes_from_b == VTX_SND_PROBE_BYTES;
    let error = if ok {
        None
    } else {
        Some(format!(
            "MP audio probe assertion failed: summary={summary:?} base_banner={base_banner_seen} snd_mmio={virtio_snd_mmio_probed} mix={mix:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "unreserved_cores": worker_snap.unreserved_cores,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "parallel_wall_us": parallel_wall_us,
        "checkpoint_cpl": checkpoint_cpl,
        "base_banner_seen": base_banner_seen,
        "virtio_snd_mmio_probed": virtio_snd_mmio_probed,
        "base_vpid": base_vpid,
        "a_vpid": res_a.vpid,
        "b_vpid": res_b.vpid,
        "lapic_id_a": res_a.lapic_id,
        "lapic_id_b": res_b.lapic_id,
        "phys_slot_a": res_a.phys_slot,
        "phys_slot_b": res_b.phys_slot,
        "both_in_vmx_simultaneously": both_in_vmx_simultaneously,
        "a_cpl": res_a.cpl,
        "b_cpl": res_b.cpl,
        "a_fork_us": res_a.fork_us,
        "b_fork_us": res_b.fork_us,
        "a_exec_us": res_a.exec_us,
        "b_exec_us": res_b.exec_us,
    });
    let extra = serde_json::json!({
        "a_exits": res_a.exits,
        "b_exits": res_b.exits,
        "a_cow_pages": res_a.cow_pages,
        "b_cow_pages": res_b.cow_pages,
        "a_mutated": summary.a_mutated,
        "b_mutated": summary.b_mutated,
        "a_snd_status": summary.a_snd_status,
        "b_snd_status": summary.b_snd_status,
        "a_pcm_crc32": summary.a_pcm_crc32,
        "b_pcm_crc32": summary.b_pcm_crc32,
        "snd_a_snapshot_bytes": res_a.snd_snapshot_bytes,
        "snd_a_snapshot_crc_ok": res_a.snd_snapshot_crc_ok,
        "snd_b_snapshot_bytes": res_b.snd_snapshot_bytes,
        "snd_b_snapshot_crc_ok": res_b.snd_snapshot_crc_ok,
        "mixed_bytes_a": mix.bytes_from_a,
        "mixed_bytes_b": mix.bytes_from_b,
        "mixed_frames": mix.frames_rendered,
        "mixed_peak": mix.mixed_peak,
        "mixed_crc32": mix.mixed_crc32,
        "mixer_underruns": mix.underruns,
        "a_serial": res_a.serial,
        "b_serial": res_b.serial,
        "base_sentinel_preserved": base_sentinel_preserved,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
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

fn format_mp_snd_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "both_in_vmx_simultaneously",
            "snd_a_snapshot_crc_ok",
            "snd_b_snapshot_crc_ok",
            "base_sentinel_preserved",
        ],
        &error,
    )
}

// ============================================================================
// VirtIO-GPU 2D/Capset + Persistent Cold-Reload Zygote Proof (`POST /vm/vtx_gpu_snap_probe`)
// ============================================================================

const VTX_GS_PROBE_RESOURCE_ID: u32 = 100;
const VTX_GS_LINUX_GPU_IRQ: u8 = 3;

#[derive(Default)]
struct GpuSnapStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    gpu_mmio_accesses: u32,
    capsets_verified: bool,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn dispatch_virtio_gpu_mmio(
        &mut self,
        gpu: &mut VtxVirtioGpu,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !gpu.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-GPU MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - gpu.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = gpu.mmio_write(off, width, written);
            bus.set_ioapic_irq(gpu.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_GPU_QUEUE_CONTROL) => {
                    let res = gpu.process_control_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(gpu.gsi(), res.irq_level || gpu.irq_level());
                }
                Some(VTX_GPU_QUEUE_CURSOR) => {
                    let res = gpu.process_cursor_queue(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(gpu.gsi(), res.irq_level || gpu.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(gpu.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-GPU MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linux_gpu_snap_stage(
        &mut self,
        session: &mut VtxContainerSession,
        gpu: &mut VtxVirtioGpu,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        stop_vmcall: u64,
        allow_cow: bool,
        max_exits: u32,
    ) -> GpuSnapStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = GpuSnapStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x GPU cold-reload stage exceeded wall timeout exits={} last_exit={last_exit_reason:?} rip={rip:#x}",
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            session.bus.poll_interrupts(elapsed, &mut self.irq_injector);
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
                    self.dispatch_device_pio(&mut session.bus, io);
                    if session.bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset in GPU reload stage"));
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
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_GS_VMCALL_GPU_FRAME => {
                            let fb_va = args.arg0;
                            let w = (args.arg1 & 0xFFFF) as u32;
                            let h = ((args.arg1 >> 16) & 0xFFFF) as u32;
                            let stage = args.arg2;
                            let rect = VtxGpuRect {
                                x: 0,
                                y: 0,
                                width: w,
                                height: h,
                            };
                            let byte_len = w.saturating_mul(h).saturating_mul(4);
                            let mut ok = false;
                            if stage == 1 {
                                t.capsets_verified = gpu.capset_info(0)
                                    == Some((VIRTIO_GPU_CAPSET_VIRGL2, 2, 32))
                                    && gpu.capset_info(1) == Some((VIRTIO_GPU_CAPSET_VENUS, 1, 32));
                                let c0 = gpu.resource_create_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
                                    w,
                                    h,
                                );
                                let c1 = gpu.resource_attach_backing(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    &[VtxGpuBackingEntry {
                                        addr: fb_va,
                                        length: byte_len,
                                    }],
                                );
                                let c2 = gpu.set_scanout(0, VTX_GS_PROBE_RESOURCE_ID, rect);
                                let c3 = gpu.transfer_to_host_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    rect,
                                    0,
                                    |va, dst| self.read_guest_gva_slice(guest_cr3, va, dst),
                                );
                                let c4 = gpu.resource_flush(VTX_GS_PROBE_RESOURCE_ID, rect);
                                ok = c0 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c1 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c2 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c3 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c4 == VIRTIO_GPU_RESP_OK_NODATA;
                            } else if stage == 2 {
                                // Post-cold-reload: resource 100 + backing + scanout restored
                                // straight from CRNVTXG1 — zero re-create or re-attach!
                                let c3 = gpu.transfer_to_host_2d(
                                    VTX_GS_PROBE_RESOURCE_ID,
                                    rect,
                                    0,
                                    |va, dst| self.read_guest_gva_slice(guest_cr3, va, dst),
                                );
                                let c4 = gpu.resource_flush(VTX_GS_PROBE_RESOURCE_ID, rect);
                                ok = c3 == VIRTIO_GPU_RESP_OK_NODATA
                                    && c4 == VIRTIO_GPU_RESP_OK_NODATA;
                            }
                            self.regs.rax = if ok {
                                u64::from(gpu.last_flush().map_or(0, |f| f.crc32))
                            } else {
                                0
                            };
                            continue;
                        }
                        nr if nr == stop_vmcall => {
                            let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            t.vmcall_cpl = (cs & 3) as u8;
                            t.vmcall_args = Some(args);
                            t.stopped_at_vmcall = true;
                            break;
                        }
                        _ => {
                            self.regs.rax = 0;
                            continue;
                        }
                    }
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut session.bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from("GPU reload guest halted before VMCALL"));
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
                        t.cow_faults = t.cow_faults.saturating_add(1);
                        continue;
                    }
                    match self.dispatch_virtio_mmio(
                        &mut session.blk,
                        &mut session.bus,
                        gpa,
                        guest_rip,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_virtio_gpu_mmio(gpu, &mut session.bus, gpa, guest_rip) {
                        Ok(true) => {
                            t.gpu_mmio_accesses = t.gpu_mmio_accesses.saturating_add(1);
                            continue;
                        }
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut session.bus, gpa, guest_rip) {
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

/// Runs the live VirtIO-GPU 2D/Capset + persistent cold-reload Intel VT-x Zygote proof
/// (`POST /vm/vtx_gpu_snap_probe`):
/// 1. Cold-boots real Linux 6.18.65 with `VtxVirtioGpu` at `0xD000_7000` (IRQ 3), verifies Linux
///    MMIO probe + VirGL2/Venus capsets + Frame 1 (`crc_base`), and checkpoints Ring-3 state into
///    a flat compressed, SHA-256 + IEEE CRC32 authenticated `CRNVTXP1` bundle (`VtxPersistedZygote`).
/// 2. Completely destroys the original base VM and base arena, verifying **`arena_bytes_mid == 0`**
///    so zero RAM survives from the cold boot.
/// 3. Allocates a fresh arena, cold-reloads guest RAM + `CRNVTXZ1` + `CRNVTXG1` directly from the
///    persisted `CRNVTXP1` bytes, forks an isolated Ring-3 CoW container (resuming directly in
///    Ring-3 without booting Linux), submits post-reload Frame 2 (`crc_reloaded != crc_base`) on
///    restored VirtIO-GPU resource `100`, verifies `CRANOS_VTX_GPU_RELOAD_OK`, and tears down with
///    **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_gpu_snap_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_gpu_snap_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_gpu_snap_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_gpu_snap_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_gpu_snap_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_gpu_snap_probe_err(true, err),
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
                format_gpu_snap_probe_err(true, format!("invalid GPU Linux boot plan: {err:?}")),
            );
        }
    };

    let mut base_arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        base_arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(base_arena);
        return (
            "422 Unprocessable Entity",
            format_gpu_snap_probe_err(true, format!("populate GPU Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = base_arena.phys_addr();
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
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, format!("build GPU EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 + VtxVirtioGpu to Frame 1 & Ring-3 CHECKPOINT.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    let mut base_session = VtxContainerSession::new(cpu::tsc_hz());
    let mut base_gpu = VtxVirtioGpu::new(
        VTX_GPU_MMIO_GPA,
        VTX_GS_LINUX_GPU_IRQ,
        VTX_FB_PROBE_WIDTH,
        VTX_FB_PROBE_HEIGHT,
    );
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_gpu_snap_stage(
        &mut base_session,
        &mut base_gpu,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        VTX_GS_VMCALL_CHECKPOINT,
        false,
        250_000,
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(base_session.bus.serial_bytes()).into_owned();
    let virtio_gpu_mmio_probed = boot_stage.gpu_mmio_accesses > 0;
    let linux_drm_ctrlq_cmds = base_gpu.stats().commands_ok;

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "GPU base boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "GPU base did not reach CHECKPOINT in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, String::from("missing GPU CHECKPOINT args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let crc_base_guest = ckpt_args.arg1 as u32;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(base_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!("failed translating GPU state VA {state_va:#x} under CR3 {guest_cr3:#x}"),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(true, err),
            );
        }
    };
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_session.bus.capture_snapshot().encode(),
        pic_uart_ext: base_session.bus.pic_uart_extended_state(),
        virtio_blk_blob: base_session.blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.into_vec(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_GS_BASE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let base_gpu_snap = base_gpu.capture_snapshot();
    let encoded_gpu = base_gpu_snap.encode();
    let gpu_snapshot_crc_ok =
        VtxVirtioGpuSnapshot::decode(&encoded_gpu).is_ok_and(|dec| dec == base_gpu_snap);
    let crc_base_host = base_gpu.last_flush().map_or(0, |f| f.crc32);

    // Stage 2: Persist full Zygote + GPU + sparse LZ4 RAM into CRNVTXP1 and DESTROY base VM!
    let persist_t0 = cpu::now_nanos();
    let (persisted_bytes, persist_stats) = match VtxPersistedZygote::encode_from_ram(
        base_arena.as_slice(),
        &encoded_zygote,
        &encoded_gpu,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(base_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("CRNVTXP1 encode_from_ram failed: {err:?}"),
                ),
            );
        }
    };
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    // Completely destroy the original cold-boot base VM & arena before cold-reloading!
    drop(base_session);
    drop(base_gpu);
    drop(base_arena);
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Stage 3: Cold-reload into a fresh arena straight from persisted CRNVTXP1 bytes & fork Ring-3!
    let reload_t0 = cpu::now_nanos();
    let mut reload_arena = match VmArenaGuard::acquire(base_ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            drop(persisted_bytes);
            return (
                "503 Service Unavailable",
                format_gpu_snap_probe_err(true, format!("reload arena alloc: {err}")),
            );
        }
    };
    let restored = match VtxPersistedZygote::decode_and_restore_ram(
        &persisted_bytes,
        reload_arena.as_mut_slice(),
    ) {
        Ok(r) => r,
        Err(err) => {
            drop(reload_arena);
            drop(persisted_bytes);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("CRNVTXP1 decode_and_restore_ram failed: {err:?}"),
                ),
            );
        }
    };
    let cold_reload_ram_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;
    let persisted_len = persisted_bytes.len();
    drop(persisted_bytes);

    let decoded_zygote = match VtxZygoteSnapshot::decode(&restored.zygote_blob) {
        Ok(s) => s,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXZ1 decode failed: {err:?}"),
                ),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXZ1 validate failed: {err:?}"),
                ),
            );
        }
    };
    let decoded_gpu_snap = match VtxVirtioGpuSnapshot::decode(&restored.gpu_blob) {
        Ok(g) => g,
        Err(err) => {
            drop(reload_arena);
            return (
                "500 Internal Server Error",
                format_gpu_snap_probe_err(
                    true,
                    format!("reloaded CRNVTXG1 decode failed: {err:?}"),
                ),
            );
        }
    };

    let fork_t0 = cpu::now_nanos();
    let reload_ram_hpa = reload_arena.phys_addr();
    let mut reload_vcpu =
        match VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, reload_ram_hpa, base_ram_bytes)
        {
            Ok(v) => v,
            Err(err) => {
                drop(reload_arena);
                return (
                    "500 Internal Server Error",
                    format_gpu_snap_probe_err(true, format!("reload CoW VMCS init failed: {err}")),
                );
            }
        };
    if let Err(err) = reload_vcpu.enable_linux_preemption_timer() {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, err),
        );
    }
    reload_vcpu.regs.rax = u64::from(VTX_GS_RELOAD_TAG);
    let reload_vpid = reload_vcpu.vpid();

    let mut reload_session = VtxContainerSession::new(cpu::tsc_hz());
    if let Err(err) = reload_session
        .bus
        .restore_snapshot(&decoded_parts.device_bus)
    {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload bus restore failed: {err:?}")),
        );
    }
    reload_session
        .bus
        .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
    if let Err(err) = reload_session
        .blk
        .restore_snapshot(&decoded_parts.virtio_blk)
    {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload blk restore failed: {err:?}")),
        );
    }
    let mut reload_gpu = VtxVirtioGpu::new(
        VTX_GPU_MMIO_GPA,
        VTX_GS_LINUX_GPU_IRQ,
        VTX_FB_PROBE_WIDTH,
        VTX_FB_PROBE_HEIGHT,
    );
    if let Err(err) = reload_gpu.restore_snapshot(&decoded_gpu_snap) {
        drop(reload_vcpu);
        drop(reload_arena);
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reload gpu restore failed: {err:?}")),
        );
    }
    let mut reload_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    reload_syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
    let mut reload_shadow_msrs = ShadowMsrMap::from_slice(&decoded_zygote.shadow_msrs);
    let reload_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

    let exec_t0 = cpu::now_nanos();
    let reload_stage = reload_vcpu.run_linux_gpu_snap_stage(
        &mut reload_session,
        &mut reload_gpu,
        &mut reload_syscall_msrs,
        &mut reload_shadow_msrs,
        VTX_GS_VMCALL_DONE,
        true,
        50_000,
    );
    let reload_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    let reload_cow_pages = reload_vcpu.cow_pages.len();
    let reload_serial = String::from_utf8_lossy(reload_session.bus.serial_bytes()).into_owned();
    let gpu_flush_count = reload_gpu.last_flush().map_or(0, |f| f.flush_seq);
    let crc_reloaded_host = reload_gpu.last_flush().map_or(0, |f| f.crc32);
    drop(reload_vcpu);

    let reload_sentinel_after = read_arena_u64(&reload_arena, state_gpa).unwrap_or(0);
    let reload_sentinel_preserved = reload_sentinel_after == VTX_GS_BASE_SENTINEL;
    drop(reload_arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    if let Some(err) = reload_stage.error {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, format!("reloaded stage failed: {err}")),
        );
    }
    if !reload_stage.stopped_at_vmcall {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(
                true,
                format!(
                    "reloaded container did not reach DONE in {} exits; serial={reload_serial:?}",
                    reload_stage.exits
                ),
            ),
        );
    }
    let Some(done_args) = reload_stage.vmcall_args else {
        return (
            "500 Internal Server Error",
            format_gpu_snap_probe_err(true, String::from("missing reloaded DONE VMCALL args")),
        );
    };

    let summary = VtxGpuSnapProbeSummary {
        checkpoint_cpl,
        reload_cpl: reload_stage.vmcall_cpl,
        virtio_gpu_mmio_probed,
        capsets_verified: boot_stage.capsets_verified,
        crc_base: done_args.arg1 as u32,
        crc_reloaded: done_args.arg2 as u32,
        gpu_flush_count,
        gpu_snapshot_crc_ok,
        persisted_bytes: persisted_len,
        zero_pages_elided: restored.stats.zero_pages_elided,
        lz4_pages: restored.stats.lz4_pages,
        arena_bytes_mid,
        reload_mutated: done_args.arg0,
        reload_cow_pages,
        reload_serial: reload_serial.clone(),
        reload_sentinel_preserved,
        arena_bytes_after,
    };

    let base_banner_seen = boot_serial.contains(VTX_GS_BASE_BANNER.trim_end());
    let linux_drm_initialized = boot_serial.contains("Initialized virtio_gpu");
    let ok = summary.all_passed()
        && state_va == VTX_GS_RW_BASE_VA
        && base_banner_seen
        && crc_base_guest == crc_base_host
        && summary.crc_base == crc_base_host
        && summary.crc_reloaded == crc_reloaded_host
        && persist_stats.sha256 == restored.stats.sha256
        && reload_gpu.scanout_resource_id() == VTX_GS_PROBE_RESOURCE_ID;
    let error = if ok {
        None
    } else {
        Some(format!(
            "GPU cold-reload probe assertion failed: summary={summary:?} base_banner={base_banner_seen} crc_base_host={crc_base_host:#x} crc_reloaded_host={crc_reloaded_host:#x}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "persist_us": persist_us,
        "cold_reload_ram_us": cold_reload_ram_us,
        "reload_fork_us": reload_fork_us,
        "reload_exec_us": reload_exec_us,
        "checkpoint_cpl": checkpoint_cpl,
        "reload_cpl": reload_stage.vmcall_cpl,
        "base_vpid": base_vpid,
        "reload_vpid": reload_vpid,
        "base_banner_seen": base_banner_seen,
        "virtio_gpu_mmio_probed": virtio_gpu_mmio_probed,
        "linux_drm_initialized": linux_drm_initialized,
        "linux_drm_ctrlq_cmds": linux_drm_ctrlq_cmds,
        "capsets_verified": boot_stage.capsets_verified,
        "crc_base": summary.crc_base,
        "crc_reloaded": summary.crc_reloaded,
        "gpu_flush_count": gpu_flush_count,
        "gpu_snapshot_bytes": encoded_gpu.len(),
        "gpu_snapshot_crc_ok": gpu_snapshot_crc_ok,
    });
    let extra = serde_json::json!({
        "persisted_bytes": persisted_len,
        "ram_bytes": restored.stats.ram_bytes,
        "total_pages": restored.stats.total_pages,
        "nonzero_pages": restored.stats.nonzero_pages,
        "zero_pages_elided": restored.stats.zero_pages_elided,
        "lz4_pages": restored.stats.lz4_pages,
        "raw_pages": restored.stats.raw_pages,
        "arena_bytes_mid": arena_bytes_mid,
        "reload_exits": reload_stage.exits,
        "reload_cow_pages": reload_cow_pages,
        "reload_mutated": summary.reload_mutated,
        "reload_serial": reload_serial,
        "reload_sentinel_preserved": reload_sentinel_preserved,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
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

fn format_gpu_snap_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "virtio_gpu_mmio_probed": false,
        "capsets_verified": false,
        "gpu_snapshot_crc_ok": false,
        "reload_sentinel_preserved": false,
        "arena_bytes_mid": 0,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}
