use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::{
    VTX_DEV_BAR0_EXPECTED_XOR, VTX_DEV_RAM_BYTES, VTX_DEV_SCRATCH_GPA, VTX_DEV_VMCALL_REPORT,
    VTX_PCI_PROBE_BAR0_DEFAULT, VTX_PCI_PROBE_VENDOR_DEVICE, VtxDeviceBus, VtxDeviceBusSnapshot,
    device_probe_guest_state, populate_vtx_device_probe_ram,
};
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, EptViolationInfo, IoExitInfo,
    MsrExitInfo, VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES, VmcallArgs, VmcsField,
    VmxExitReason, VtxLinuxBootPlan, advance_guest_rip,
};
use cranos_runtime::vtx_input::{
    VTX_CTR_CLONE_ID, VTX_CTR_POST_FORK_EVENT, VTX_CTR_PRE_FORK_EVENTS, VTX_CTR_READY_BANNER,
    VTX_CTR_RW_BASE_VA, VTX_CTR_STATE_SENTINEL, VTX_CTR_UDP_ACK_PAYLOAD, VTX_CTR_UDP_FRAME_LEN,
    VTX_CTR_VMCALL_CHECKPOINT, VTX_CTR_VMCALL_DONE, VTX_CTR_VMCALL_FB_PRESENT,
    VTX_CTR_VMCALL_INPUT_POLL, VTX_CTR_VMCALL_NET_RECV, VTX_CTR_VMCALL_NET_SEND,
    VTX_INPUT_QUEUE_EVENT, VTX_INPUT_QUEUE_STATUS, VtxContainerProbeSummary, VtxContainerSession,
    VtxVirtioInput, VtxVirtioInputSnapshot, build_vtx_container_initramfs,
};
use cranos_runtime::vtx_mmio::{
    VTX_SNAP_BASE_MARKER, VTX_SNAP_FORK_MARKER, VTX_SNAP_IRQ_VECTOR, VTX_SNAP_MMIO_EXPECTED_READ,
    VTX_SNAP_MMIO_GPA, VTX_SNAP_MMIO_READ_XOR, VTX_SNAP_RAM_BYTES, VTX_SNAP_SCRATCH_GPA,
    VTX_SNAP_VMCALL_ENQUEUE_IRQ, VTX_SNAP_VMCALL_REPORT, VTX_SNAP_VMCALL_SNAPSHOT,
    VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
    populate_vtx_snapshot_probe_ram, snapshot_probe_guest_state,
};
use cranos_runtime::vtx_net_fb::{
    FB_REG_GPA_HI, FB_REG_GPA_LO, FB_REG_HEIGHT, FB_REG_STRIDE, FB_REG_WIDTH, VIRTIO_DEVICE_ID_NET,
    VIRTIO_NET_HDR_BYTES, VTX_FB_MAGIC, VTX_FB_MMIO_GPA, VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_WIDTH,
    VTX_NET_DEFAULT_MAC, VTX_NET_GSI, VTX_NET_MMIO_GPA, VTX_NET_QUEUE_TX, VTX_NF_RAM_BYTES,
    VTX_NF_RX_BUF_GPA, VTX_NF_SCRATCH_GPA, VTX_NF_VMCALL_REPORT, VtxFbPresentInfo,
    VtxGuestFramebuffer, VtxVirtioNet, VtxVirtioNetRxStatus, VtxVirtioNetSnapshot,
    build_expected_probe_fb_surface, build_loopback_reply_frame, build_probe_tx_eth_frame,
    net_fb_probe_guest_state, populate_vtx_net_fb_probe_ram,
};
use cranos_runtime::vtx_virtio::{
    VIRTIO_BLK_S_OK, VIRTIO_BLK_SECTOR_BYTES, VIRTIO_DEVICE_ID_BLK, VIRTIO_MMIO_MAGIC,
    VIRTIO_MMIO_VERSION_MODERN, VTX_VIO_PROBE_DISK_SECTORS, VTX_VIO_RAM_BYTES,
    VTX_VIO_READ_SEC2_BUF_GPA, VTX_VIO_SCRATCH_GPA, VTX_VIO_SECTOR0_MAGIC, VTX_VIO_VMCALL_REPORT,
    VTX_VIO_WRITE_BUF_GPA, VTX_VIO_WRITE_SIGNATURE, VTX_VIRTIO_GSI, VTX_VIRTIO_MMIO_GPA,
    VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk, populate_vtx_virtio_probe_ram,
    virtio_probe_guest_state,
};
use cranos_runtime::vtx_zygote::VtxZygoteSnapshot;

use super::ept::{EptTable, GuestRam2M, GuestRamBacking, VmArenaGuard};
use super::vcpu::{VtxVcpu, filter_linux_cpuid};
use super::vmx_ops::{
    ContainerStageConfig, DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard,
    IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_WALL_NS,
    VTX_PROBE_LOCK, VtxGuestRegs, probe, vmread, vmwrite, vtx_enter_guest,
};
use super::zygote::read_arena_u64;

// ============================================================================
// Live Intel VT-x MMIO + IRQ-Window Injection + CoW Snapshot/Restore Proof
// ============================================================================

#[derive(Default)]
struct SnapshotStageTelemetry {
    exits: u32,
    intr_exits: u32,
    mmio_writes: u32,
    mmio_reads: u32,
    mmio_reg_val: u32,
    irq_window_exits: u32,
    irqs_injected: u32,
    cow_faults: u32,
    paused_for_snapshot: bool,
    halted: bool,
    report_irq_count: Option<u64>,
    report_mmio_val: Option<u64>,
    report_fork_marker: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_snapshot_stage(
        &mut self,
        allow_cow: bool,
        stop_at_snapshot_vmcall: bool,
        mmio_state: &mut u32,
        max_exits: u32,
    ) -> SnapshotStageTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut t = SnapshotStageTelemetry {
            mmio_reg_val: *mmio_state,
            ..SnapshotStageTelemetry::default()
        };

        while t.exits < max_exits {
            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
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
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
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
                    if (VTX_SNAP_MMIO_GPA..VTX_SNAP_MMIO_GPA + PAGE_4K).contains(&gpa) {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let mut insn_buf = [0u8; 15];
                        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
                        let access = match decode_mmio_insn(&insn_buf[..n]) {
                            Ok(a) => a,
                            Err(err) => {
                                t.error = Some(format!(
                                    "MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                                ));
                                break;
                            }
                        };
                        let off = gpa - VTX_SNAP_MMIO_GPA;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            if off == 0 {
                                *mmio_state = written;
                                t.mmio_reg_val = written;
                            }
                            t.mmio_writes += 1;
                        } else {
                            let val = if off == 4 {
                                (*mmio_state ^ VTX_SNAP_MMIO_READ_XOR) as u64
                            } else {
                                *mmio_state as u64
                            };
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                            t.mmio_reads += 1;
                        }
                        let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32)
                        else {
                            t.error = Some(format!(
                                "invalid decoded MMIO insn_len={} at rip={guest_rip:#x}",
                                access.insn_len
                            ));
                            break;
                        };
                        if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                            t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                            break;
                        }
                        continue;
                    }
                    t.error = Some(format!(
                        "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                        info.read,
                        info.write,
                        info.execute,
                        info.is_not_present(),
                        info.is_write_protect()
                    ));
                    break;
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
                        t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                    self.regs.rax = 0;
                    if args.nr == VTX_SNAP_VMCALL_ENQUEUE_IRQ {
                        let vec = (args.arg0 & 0xFF) as u8;
                        if let Err(err) = self.irq_injector.enqueue_external_irq(vec) {
                            t.error = Some(format!("invalid guest IRQ vector {vec}: {err:?}"));
                            break;
                        }
                    } else if args.nr == VTX_SNAP_VMCALL_SNAPSHOT && stop_at_snapshot_vmcall {
                        t.paused_for_snapshot = true;
                        break;
                    } else if args.nr == VTX_SNAP_VMCALL_REPORT {
                        t.report_irq_count = Some(args.arg0);
                        t.report_mmio_val = Some(args.arg1);
                        t.report_fork_marker = Some(args.arg2);
                    }
                    continue;
                }
                VmxExitReason::Hlt => {
                    t.halted = true;
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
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
        }
        t
    }
}

/// Runs the end-to-end Intel VT-x MMIO decoder + IRQ-window injection + CoW snapshot/restore
/// probe (`POST /vm/vtx_snapshot_probe`), returning `(http_status, json_body)`.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_snapshot_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_snapshot_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_snapshot_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut base_ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_snapshot_probe_ram(base_ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_snapshot_probe_err(true, format!("populate snapshot RAM failed: {err:?}")),
        );
    }

    let base_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram.phys_addr(),
            size: VTX_SNAP_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("base EPT plan failed: {err:?}")),
            );
        }
    };
    let mut base_ept = match EptTable::from_plan(&caps, &base_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
    };
    let _ = base_ept.enable_ad_bits();

    let guest_state = match snapshot_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("snapshot guest state failed: {err:?}")),
            );
        }
    };

    // Phase A: run base guest through MMIO store/load + deferred IRQ 0x45 + pre-snapshot marker.
    let mut mmio_state = 0u32;
    let (base_t, base_vpid, base_snap) = {
        let mut base_vcpu = match VtxVcpu::new_configured(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        let t = base_vcpu.run_snapshot_stage(false, true, &mut mmio_state, 64);
        if let Some(err) = t.error {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
        if !t.paused_for_snapshot {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(
                    true,
                    format!(
                        "base VT-x guest did not reach snapshot VMCALL (exits={}, mmio_w={}, mmio_r={}, irq_win={}, irqs={})",
                        t.exits, t.mmio_writes, t.mmio_reads, t.irq_window_exits, t.irqs_injected
                    ),
                ),
            );
        }
        let snap = match base_vcpu.capture_snapshot(VTX_SNAP_RAM_BYTES as u64) {
            Ok(s) => s,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        (t, base_vcpu.vpid(), snap)
        // `base_vcpu` drops here (`invvpid` -> `vmclear` -> `vmxoff`) before fork enters VMXON.
    };

    // Round-trip `CRNVTXS1` binary snapshot with CRC32 integrity verification.
    let encoded_blob = base_snap.encode();
    let restored_snap = match VtxGuestSnapshot::decode(&encoded_blob) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, format!("CRNVTXS1 decode failed: {err:?}")),
            );
        }
    };
    let snapshot_crc_ok = restored_snap == base_snap;

    // Phase B: resume restored snapshot inside a fresh CoW-fork VtxVcpu (EPT read-only!).
    let (fork_t, fork_vpid, fork_snap, fork_cow_pages) = {
        let mut fork_vcpu = match VtxVcpu::from_snapshot_cow(
            caps,
            &restored_snap,
            base_ram.phys_addr(),
            VTX_SNAP_RAM_BYTES,
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        let t = fork_vcpu.run_snapshot_stage(true, false, &mut mmio_state, 64);
        if let Some(err) = t.error {
            return (
                "500 Internal Server Error",
                format_snapshot_probe_err(true, err),
            );
        }
        let snap = match fork_vcpu.capture_snapshot(VTX_SNAP_RAM_BYTES as u64) {
            Ok(s) => s,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_snapshot_probe_err(true, err),
                );
            }
        };
        (t, fork_vcpu.vpid(), snap, fork_vcpu.cow_pages.len())
        // `fork_vcpu` drops here, freeing all private CoW pages and EPT/VMX resources cleanly.
    };

    let diff = base_snap.diff_dirty_pages(&fork_snap);
    let marker_off = (VTX_SNAP_SCRATCH_GPA as usize) + 16;
    let base_marker_after = u64::from_le_bytes(
        base_ram.as_mut_slice()[marker_off..marker_off + 8]
            .try_into()
            .unwrap_or([0; 8]),
    );
    let base_marker_preserved = base_marker_after == VTX_SNAP_BASE_MARKER;
    let fork_marker_mutated = fork_t.report_fork_marker == Some(VTX_SNAP_FORK_MARKER);
    let mmio_ok = base_t.mmio_writes == 1
        && base_t.mmio_reads == 1
        && fork_t.report_mmio_val == Some(VTX_SNAP_MMIO_EXPECTED_READ as u64);
    let irq_ok = base_t.irq_window_exits >= 1
        && base_t.irqs_injected == 1
        && fork_t.report_irq_count == Some(1);
    let cow_ok = fork_t.cow_faults >= 1
        && fork_cow_pages >= 1
        && base_marker_preserved
        && fork_marker_mutated;
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = snapshot_crc_ok && mmio_ok && irq_ok && cow_ok && fork_t.halted;

    let error: Option<String> = if ok {
        None
    } else {
        Some(format!(
            "snapshot probe mismatch: crc={snapshot_crc_ok} mmio={mmio_ok} irq={irq_ok} cow={cow_ok} halted={} base_marker={base_marker_after:#x} fork_marker={:?}",
            fork_t.halted, fork_t.report_fork_marker
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "base_vpid": base_vpid,
        "fork_vpid": fork_vpid,
        "mmio_writes": base_t.mmio_writes,
        "mmio_reads": base_t.mmio_reads,
        "mmio_readback": fork_t.report_mmio_val,
        "irq_vector": VTX_SNAP_IRQ_VECTOR,
        "irq_window_exits": base_t.irq_window_exits,
        "irqs_injected": base_t.irqs_injected,
        "guest_irq_count": fork_t.report_irq_count,
        "snapshot_bytes": encoded_blob.len(),
        "snapshot_crc_ok": snapshot_crc_ok,
        "cow_faults": fork_t.cow_faults,
        "cow_private_pages": fork_cow_pages,
        "fork_new_dirty_bytes": diff.total_new_dirty_bytes(),
        "base_marker_preserved": base_marker_preserved,
        "fork_marker_mutated": fork_marker_mutated,
        "base_exits": base_t.exits,
        "fork_exits": fork_t.exits,
        "intr_exits": base_t.intr_exits + fork_t.intr_exits,
        "halted": fork_t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": fork_t.vm_error.or(base_t.vm_error),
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

fn format_snapshot_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "mmio_writes": 0,
        "mmio_reads": 0,
        "irq_window_exits": 0,
        "irqs_injected": 0,
        "snapshot_crc_ok": false,
        "cow_faults": 0,
        "base_marker_preserved": false,
        "fork_marker_mutated": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Intel VT-x Virtual Device Bus Probe (`POST /vm/vtx_device_probe`)
// ============================================================================

#[derive(Default)]
struct DeviceProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    irqs_injected: u32,
    irq_window_exits: u32,
    hlt_waits: u32,
    halted: bool,
    report_pci_irqs: Option<u64>,
    report_timer_irqs: Option<u64>,
    report_pit_irqs: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_device_probe_loop(
        &mut self,
        bus: &mut VtxDeviceBus,
        max_exits: u32,
    ) -> DeviceProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = DeviceProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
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
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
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
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_DEV_VMCALL_REPORT {
                        t.report_pci_irqs = Some(args.arg0);
                        t.report_timer_irqs = Some(args.arg1);
                        t.report_pit_irqs = Some(args.arg2);
                    }
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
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

/// Runs the end-to-end Intel VT-x multi-device bus probe (`POST /vm/vtx_device_probe`)
/// exercising PCI config (`0xCF8`/`0xCFC`), BAR0 MMIO read/write, IOAPIC GSI 11 PCI IRQ,
/// LAPIC timer IRQ, PIT channel 0 IRQ, LAPIC EOI, and `CRNVTXD1` device bus snapshot round-trip.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_device_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_device_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_device_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_device_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_device_probe_err(true, format!("populate device probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_DEV_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, format!("device probe EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, err),
            );
        }
    };
    let guest_state = match device_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_device_probe_err(true, format!("device probe guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let (t, vpid) = {
        let mut vcpu = match VtxVcpu::new_configured(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_device_probe_err(true, err),
                );
            }
        };
        let t = vcpu.run_device_probe_loop(&mut bus, 256);
        (t, vcpu.vpid())
        // `vcpu` drops here (`invvpid` -> `vmclear` -> `vmxoff`) cleanly before inspecting results.
    };

    // Verify `CRNVTXD1` device bus snapshot capture, CRC32 decode, and restore round-trip.
    let captured_snap = bus.capture_snapshot();
    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_restore_err) = match VtxDeviceBusSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored_bus = VtxDeviceBus::new(cpu::tsc_hz());
            match restored_bus.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXD1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXD1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_scratch_u64 = |off: usize| -> u64 {
        let base = (VTX_DEV_SCRATCH_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let ram_pci_irqs = read_scratch_u64(0x00);
    let ram_timer_irqs = read_scratch_u64(0x08);
    let ram_pit_irqs = read_scratch_u64(0x10);
    let discovered_vid_did = read_scratch_u64(0x18);
    let discovered_bar0 = read_scratch_u64(0x20);
    let bar0_xor_readback = read_scratch_u64(0x28);

    let stats = bus.stats();
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let pci_ok = discovered_vid_did == u64::from(VTX_PCI_PROBE_VENDOR_DEVICE)
        && discovered_bar0 == VTX_PCI_PROBE_BAR0_DEFAULT
        && bar0_xor_readback == u64::from(VTX_DEV_BAR0_EXPECTED_XOR);
    let irqs_ok = ram_pci_irqs == 1
        && ram_timer_irqs == 1
        && ram_pit_irqs == 1
        && t.report_pci_irqs == Some(1)
        && t.report_timer_irqs == Some(1)
        && t.report_pit_irqs == Some(1)
        && stats.lapic_eois >= 3
        && stats.lapic_timer_ticks >= 1
        && stats.pit_ticks >= 1;
    let ok = t.error.is_none()
        && snap_restore_err.is_none()
        && snap_crc_ok
        && pci_ok
        && irqs_ok
        && t.halted;

    let error: Option<String> = t.error.or(snap_restore_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "device probe mismatch: pci_ok={pci_ok} irqs_ok={irqs_ok} crc={snap_crc_ok} halted={} vid_did={discovered_vid_did:#x} bar0={discovered_bar0:#x} xor={bar0_xor_readback:#x} irqs=({ram_pci_irqs},{ram_timer_irqs},{ram_pit_irqs}) eois={}",
                t.halted, stats.lapic_eois
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "pci_vendor_device": discovered_vid_did,
        "pci_bar0": discovered_bar0,
        "bar0_xor_readback": bar0_xor_readback,
        "pci_irq_count": ram_pci_irqs,
        "lapic_timer_irq_count": ram_timer_irqs,
        "pit_irq_count": ram_pit_irqs,
        "irqs_injected": t.irqs_injected,
        "irq_window_exits": t.irq_window_exits,
        "hlt_waits": t.hlt_waits,
        "lapic_eois": stats.lapic_eois,
        "lapic_timer_ticks": stats.lapic_timer_ticks,
        "pit_ticks": stats.pit_ticks,
        "pci_cfg_reads": stats.pci_cfg_reads,
        "pci_cfg_writes": stats.pci_cfg_writes,
        "mmio_reads": stats.mmio_reads,
        "mmio_writes": stats.mmio_writes,
        "device_snapshot_bytes": encoded_snap.len(),
        "device_snapshot_crc_ok": snap_crc_ok,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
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

fn format_device_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "pci_vendor_device": 0,
        "pci_bar0": 0,
        "bar0_xor_readback": 0,
        "pci_irq_count": 0,
        "lapic_timer_irq_count": 0,
        "pit_irq_count": 0,
        "lapic_eois": 0,
        "device_snapshot_crc_ok": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Intel VT-x Modern `virtio-mmio` v2 Block Probe (`POST /vm/vtx_virtio_probe`)
// ============================================================================

#[derive(Default)]
struct VirtioProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    irqs_injected: u32,
    irq_window_exits: u32,
    hlt_waits: u32,
    halted: bool,
    report_irq_count: Option<u64>,
    report_sec2_sig: Option<u64>,
    report_sec0_magic: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    fn run_virtio_probe_loop(
        &mut self,
        virtio: &mut VtxVirtioBlk,
        bus: &mut VtxDeviceBus,
        max_exits: u32,
    ) -> VirtioProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = VirtioProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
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
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_mmio(virtio, bus, gpa, guest_rip) {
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
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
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
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_VIO_VMCALL_REPORT {
                        t.report_irq_count = Some(args.arg0);
                        t.report_sec2_sig = Some(args.arg1);
                        t.report_sec0_magic = Some(args.arg2);
                    }
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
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

/// Runs the end-to-end Intel VT-x modern `virtio-mmio` v2 block I/O probe
/// (`POST /vm/vtx_virtio_probe`), returning `(http_status, json_body)`.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_virtio_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_virtio_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_virtio_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_virtio_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_virtio_probe_err(true, format!("populate virtio probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_VIO_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, format!("virtio probe EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, err),
            );
        }
    };
    let guest_state = match virtio_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_probe_err(true, format!("virtio probe guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut virtio = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );

    let (t, vpid) = {
        let mut vcpu = match VtxVcpu::new_configured(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest_state,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        ) {
            Ok(v) => v,
            Err(err) => {
                return (
                    "500 Internal Server Error",
                    format_virtio_probe_err(true, err),
                );
            }
        };
        let t = vcpu.run_virtio_probe_loop(&mut virtio, &mut bus, 256);
        (t, vcpu.vpid())
    };

    // Verify `CRNVTXV1` VirtIO snapshot capture, CRC32 decode, and restore round-trip.
    let captured_snap = virtio.capture_snapshot();
    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_restore_err) = match VtxVirtioBlkSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored = VtxVirtioBlk::new(0, 0, virtio.disk().clone());
            match restored.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXV1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXV1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_scratch_u64 = |off: usize| -> u64 {
        let base = (VTX_VIO_SCRATCH_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let guest_irq_count = read_scratch_u64(0x00);
    let mmio_magic = read_scratch_u64(0x08);
    let mmio_version = read_scratch_u64(0x10);
    let mmio_device_id = read_scratch_u64(0x18);
    let capacity_sectors = read_scratch_u64(0x20);
    let write_status = read_scratch_u64(0x28);
    let read_sec2_status = read_scratch_u64(0x30);
    let read_sec0_status = read_scratch_u64(0x38);
    let read_sec2_sig = read_scratch_u64(0x40);
    let read_sec0_magic = read_scratch_u64(0x48);
    let used_idx = read_scratch_u64(0x50);

    let wr_off = VTX_VIO_WRITE_BUF_GPA as usize;
    let rd2_off = VTX_VIO_READ_SEC2_BUF_GPA as usize;
    let sector2_full_match = ram_bytes[wr_off..wr_off + VIRTIO_BLK_SECTOR_BYTES]
        == ram_bytes[rd2_off..rd2_off + VIRTIO_BLK_SECTOR_BYTES];
    let sector0_magic_match = read_sec0_magic == VTX_VIO_SECTOR0_MAGIC;

    let vstats = virtio.stats();
    let bstats = bus.stats();
    let dirty_sectors = virtio.disk().dirty_sectors().to_vec();
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let id_ok = mmio_magic == u64::from(VIRTIO_MMIO_MAGIC)
        && mmio_version == u64::from(VIRTIO_MMIO_VERSION_MODERN)
        && mmio_device_id == u64::from(VIRTIO_DEVICE_ID_BLK)
        && capacity_sectors == VTX_VIO_PROBE_DISK_SECTORS;
    let io_ok = write_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec2_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec0_status == u64::from(VIRTIO_BLK_S_OK)
        && read_sec2_sig == VTX_VIO_WRITE_SIGNATURE
        && sector2_full_match
        && sector0_magic_match
        && used_idx == 3
        && vstats.requests_ok == 3
        && vstats.requests_ioerr == 0
        && vstats.sectors_written == 1
        && vstats.sectors_read == 2
        && dirty_sectors.as_slice() == [2];
    let irq_ok = guest_irq_count == 2
        && t.report_irq_count == Some(2)
        && t.report_sec2_sig == Some(VTX_VIO_WRITE_SIGNATURE)
        && t.report_sec0_magic == Some(VTX_VIO_SECTOR0_MAGIC)
        && bstats.lapic_eois >= 2
        && vstats.irqs_raised >= 2
        && vstats.irqs_acked >= 2;
    let ok = t.error.is_none()
        && snap_restore_err.is_none()
        && snap_crc_ok
        && id_ok
        && io_ok
        && irq_ok
        && t.halted;

    let error: Option<String> = t.error.or(snap_restore_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "virtio probe mismatch: id_ok={id_ok} io_ok={io_ok} irq_ok={irq_ok} crc={snap_crc_ok} halted={} used={used_idx} irqs={guest_irq_count} eois={}",
                t.halted, bstats.lapic_eois
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "mmio_magic": mmio_magic,
        "mmio_version": mmio_version,
        "mmio_device_id": mmio_device_id,
        "capacity_sectors": capacity_sectors,
        "write_status": write_status,
        "read_sec2_status": read_sec2_status,
        "read_sec0_status": read_sec0_status,
        "sector2_full_match": sector2_full_match,
        "sector0_magic_match": sector0_magic_match,
        "used_idx": used_idx,
        "guest_irq_count": guest_irq_count,
        "irqs_injected": t.irqs_injected,
        "irq_window_exits": t.irq_window_exits,
        "hlt_waits": t.hlt_waits,
        "lapic_eois": bstats.lapic_eois,
        "requests_ok": vstats.requests_ok,
        "requests_ioerr": vstats.requests_ioerr,
        "sectors_written": vstats.sectors_written,
        "sectors_read": vstats.sectors_read,
        "dirty_sectors": dirty_sectors,
        "virtio_snapshot_bytes": encoded_snap.len(),
        "virtio_snapshot_crc_ok": snap_crc_ok,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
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

fn format_virtio_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "mmio_magic": 0,
        "mmio_version": 0,
        "mmio_device_id": 0,
        "capacity_sectors": 0,
        "sector2_full_match": false,
        "sector0_magic_match": false,
        "used_idx": 0,
        "guest_irq_count": 0,
        "virtio_snapshot_crc_ok": false,
        "halted": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}
// ============================================================================
// Live VirtIO-Net (`0xD000_2000`, GSI 6) + Guest Framebuffer (`0xD000_3000`)
// Probe (`POST /vm/vtx_net_fb_probe`)
// ============================================================================

#[derive(Default)]
struct NetFbProbeTelemetry {
    exits: u32,
    intr_exits: u32,
    hlt_waits: u32,
    irq_window_exits: u32,
    irqs_injected: u32,
    tx_echoed: u32,
    rx_delivered: u32,
    fb_presents: u32,
    halted: bool,
    vmcall_irq_count: Option<u64>,
    vmcall_fb_seq: Option<u64>,
    vmcall_fb_crc32: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn dispatch_virtio_net_mmio(
        &mut self,
        net: &mut VtxVirtioNet,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
        tx_echoed: &mut u32,
        rx_delivered: &mut u32,
    ) -> Result<bool, String> {
        if !net.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Net MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - net.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = net.mmio_write(off, width, written);
            bus.set_ioapic_irq(net.gsi(), eff.irq_level);
            if eff.notify_queue == Some(VTX_NET_QUEUE_TX) {
                let tx_res = net.process_tx_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                while let Some(tx_frame) = net.take_tx_frame() {
                    *tx_echoed = tx_echoed.saturating_add(1);
                    if let Some(reply) = build_loopback_reply_frame(&tx_frame)
                        && matches!(
                            net.inject_rx_frame(
                                &reply,
                                |g, d| self.read_guest_gpa_slice(g, d),
                                |g, s| self.write_guest_gpa_slice(g, s),
                            ),
                            VtxVirtioNetRxStatus::Delivered { .. }
                        )
                    {
                        *rx_delivered = rx_delivered.saturating_add(1);
                    }
                }
                bus.set_ioapic_irq(net.gsi(), tx_res.irq_level || net.irq_level());
            }
        } else {
            let val = u64::from(net.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Net MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(super) fn dispatch_guest_fb_mmio(
        &mut self,
        fb: &mut VtxGuestFramebuffer,
        gpa: u64,
        guest_rip: u64,
        fb_presents: &mut u32,
    ) -> Result<bool, String> {
        if !fb.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("Guest FB MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - fb.mmio_base();
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            if fb.mmio_write(off, written) {
                fb.present(|g, d| self.read_guest_gpa_slice(g, d))
                    .map_err(|err| format!("Guest FB present failed: {err:?}"))?;
                *fb_presents = fb_presents.saturating_add(1);
            }
        } else {
            let val = u64::from(fb.mmio_read(off));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded Guest FB MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn run_net_fb_probe_loop(
        &mut self,
        bus: &mut VtxDeviceBus,
        net: &mut VtxVirtioNet,
        fb: &mut VtxGuestFramebuffer,
        max_exits: u32,
    ) -> NetFbProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut last_ns = cpu::now_nanos();
        let mut t = NetFbProbeTelemetry::default();

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);

            match self.prepare_irq_injection() {
                Ok(true) => t.irqs_injected += 1,
                Ok(false) => {}
                Err(err) => {
                    t.error = Some(err);
                    break;
                }
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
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
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    t.irq_window_exits += 1;
                    continue;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_net_mmio(
                        net,
                        bus,
                        gpa,
                        guest_rip,
                        &mut t.tx_echoed,
                        &mut t.rx_delivered,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_guest_fb_mmio(fb, gpa, guest_rip, &mut t.fb_presents) {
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
                                "unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={})",
                                info.read, info.write, info.execute
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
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
                        t.error = Some(format!("VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                    self.regs.rax = 0;
                    if args.nr == VTX_NF_VMCALL_REPORT {
                        t.vmcall_irq_count = Some(args.arg0);
                        t.vmcall_fb_seq = Some(args.arg1);
                        t.vmcall_fb_crc32 = Some(args.arg2);
                    }
                    continue;
                }
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            t.halted = true;
                            break;
                        }
                        Ok(false) => {
                            t.hlt_waits += 1;
                            continue;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }
        }
        t
    }
}

/// Runs the live Intel VT-x VirtIO-Net (`0xD000_2000`, GSI 6) loopback + guest-rendered
/// `64x32` RGBA8888 framebuffer present probe (`POST /vm/vtx_net_fb_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_net_fb_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_net_fb_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_net_fb_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_net_fb_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_net_fb_probe_err(true, format!("populate net+fb probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_NF_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, format!("net+fb EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };
    let guest_state = match net_fb_probe_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, format!("net+fb guest state failed: {err:?}")),
            );
        }
    };

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut net = VtxVirtioNet::new(VTX_NET_MMIO_GPA, VTX_NET_GSI, VTX_NET_DEFAULT_MAC);
    let mut fb = VtxGuestFramebuffer::new(VTX_FB_MMIO_GPA);
    let mut vcpu = match VtxVcpu::new_configured(
        caps,
        ept,
        GuestRamBacking::ExternalBorrowed,
        guest_state,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
    ) {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_net_fb_probe_err(true, err),
            );
        }
    };

    let vpid = vcpu.vpid();
    let t = vcpu.run_net_fb_probe_loop(&mut bus, &mut net, &mut fb, 256);
    drop(vcpu);

    // Verify guest scratch results, byte-for-byte RX loopback payload, framebuffer CRC32, and
    // CRNVTXN1 snapshot round-trip.
    let ram_slice = ram.as_mut_slice();
    let rd_u64 = |gpa: u64| -> u64 {
        let off = gpa as usize;
        u64::from_le_bytes(ram_slice[off..off + 8].try_into().unwrap())
    };
    let rd_u32 = |gpa: u64| -> u32 {
        let off = gpa as usize;
        u32::from_le_bytes(ram_slice[off..off + 4].try_into().unwrap())
    };

    let guest_rx_irqs = rd_u64(VTX_NF_SCRATCH_GPA);
    let net_magic = rd_u64(VTX_NF_SCRATCH_GPA + 0x08) as u32;
    let net_version = rd_u64(VTX_NF_SCRATCH_GPA + 0x10) as u32;
    let net_device_id = rd_u64(VTX_NF_SCRATCH_GPA + 0x18) as u32;
    let mac_w0 = rd_u32(VTX_NF_SCRATCH_GPA + 0x20).to_le_bytes();
    let mac_w1 = rd_u32(VTX_NF_SCRATCH_GPA + 0x24).to_le_bytes();
    let guest_mac = [
        mac_w0[0], mac_w0[1], mac_w0[2], mac_w0[3], mac_w1[0], mac_w1[1],
    ];
    let rx_used_idx = rd_u64(VTX_NF_SCRATCH_GPA + 0x28);
    let rx_used_len = rd_u64(VTX_NF_SCRATCH_GPA + 0x30);
    let fb_magic = rd_u64(VTX_NF_SCRATCH_GPA + 0x48) as u32;
    let fb_seq_guest = rd_u64(VTX_NF_SCRATCH_GPA + 0x50) as u32;
    let fb_crc_guest = rd_u64(VTX_NF_SCRATCH_GPA + 0x58) as u32;

    let expected_tx = build_probe_tx_eth_frame(VTX_NET_DEFAULT_MAC);
    let expected_rx = build_loopback_reply_frame(&expected_tx).unwrap_or_default();
    let rx_eth_off = (VTX_NF_RX_BUF_GPA + VIRTIO_NET_HDR_BYTES as u64) as usize;
    let rx_payload_match = !expected_rx.is_empty()
        && ram_slice[rx_eth_off..rx_eth_off + expected_rx.len()] == expected_rx[..];

    let (_exp_fb_bytes, expected_fb_crc32, expected_fb_nonzero) = build_expected_probe_fb_surface();
    let fb_present = fb.last_present();
    let fb_crc32_actual = fb_present.map_or(0, |p| p.crc32);
    let fb_nonzero_actual = fb_present.map_or(0, |p| p.nonzero_pixels);
    let fb_crc32_match = fb_present.is_some_and(|p| {
        p.seq == 1
            && p.width == VTX_FB_PROBE_WIDTH
            && p.height == VTX_FB_PROBE_HEIGHT
            && p.crc32 == expected_fb_crc32
            && p.nonzero_pixels == expected_fb_nonzero
    }) && fb_magic == VTX_FB_MAGIC
        && fb_seq_guest == 1
        && fb_crc_guest == expected_fb_crc32;

    let snap = net.capture_snapshot();
    let encoded_snap = snap.encode();
    let net_snapshot_crc_ok =
        VtxVirtioNetSnapshot::decode(&encoded_snap).is_ok_and(|decoded| decoded == snap);

    drop(ram);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let stats = net.stats();
    let bus_stats = bus.stats();
    let ok = t.error.is_none()
        && t.halted
        && net_magic == VIRTIO_MMIO_MAGIC
        && net_version == VIRTIO_MMIO_VERSION_MODERN
        && net_device_id == VIRTIO_DEVICE_ID_NET
        && guest_mac == VTX_NET_DEFAULT_MAC
        && stats.tx_frames_ok == 1
        && stats.rx_frames_ok == 1
        && stats.tx_malformed == 0
        && stats.rx_malformed == 0
        && t.tx_echoed == 1
        && t.rx_delivered == 1
        && rx_used_idx == 1
        && rx_used_len == (VIRTIO_NET_HDR_BYTES + expected_rx.len()) as u64
        && rx_payload_match
        && guest_rx_irqs == 1
        && bus_stats.lapic_eois >= 1
        && t.fb_presents == 1
        && fb_crc32_match
        && t.vmcall_irq_count == Some(1)
        && t.vmcall_fb_seq == Some(1)
        && t.vmcall_fb_crc32 == Some(u64::from(expected_fb_crc32))
        && net_snapshot_crc_ok
        && arena_bytes_after == 0;

    let error = t.error.or_else(|| {
        if ok {
            None
        } else {
            Some(format!(
                "net+fb probe mismatch: halted={} tx={} rx={} rx_match={} irqs={} fb_presents={} fb_crc_match={} snap_crc={}",
                t.halted,
                stats.tx_frames_ok,
                stats.rx_frames_ok,
                rx_payload_match,
                guest_rx_irqs,
                t.fb_presents,
                fb_crc32_match,
                net_snapshot_crc_ok
            ))
        }
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "vpid": vpid,
        "exits": t.exits,
        "intr_exits": t.intr_exits,
        "hlt_waits": t.hlt_waits,
        "irqs_injected": t.irqs_injected,
        "lapic_eois": bus_stats.lapic_eois,
        "net_magic": net_magic,
        "net_version": net_version,
        "net_device_id": net_device_id,
        "guest_mac": format!(
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            guest_mac[0], guest_mac[1], guest_mac[2], guest_mac[3], guest_mac[4], guest_mac[5]
        ),
        "tx_frames": stats.tx_frames_ok,
        "rx_frames": stats.rx_frames_ok,
        "tx_bytes": stats.tx_bytes,
        "rx_bytes": stats.rx_bytes,
        "rx_used_idx": rx_used_idx,
        "rx_used_len": rx_used_len,
        "rx_payload_match": rx_payload_match,
        "guest_rx_irqs": guest_rx_irqs,
        "fb_magic": fb_magic,
        "fb_presents": t.fb_presents,
        "fb_width": VTX_FB_PROBE_WIDTH,
        "fb_height": VTX_FB_PROBE_HEIGHT,
        "fb_crc32": fb_crc32_actual,
        "fb_expected_crc32": expected_fb_crc32,
        "fb_nonzero_pixels": fb_nonzero_actual,
        "fb_crc32_match": fb_crc32_match,
        "net_snapshot_bytes": encoded_snap.len(),
        "net_snapshot_crc_ok": net_snapshot_crc_ok,
        "halted": t.halted,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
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

fn format_net_fb_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "tx_frames": 0,
        "rx_frames": 0,
        "rx_payload_match": false,
        "guest_rx_irqs": 0,
        "fb_presents": 0,
        "fb_crc32_match": false,
        "net_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}

// ============================================================================
// Live Linux 6.18.65 Multi-Plane Container Runtime & CoW Fork Probe
// (`POST /vm/vtx_container_probe`)
// ============================================================================

#[derive(Default)]
struct ContainerStageTelemetry {
    exits: u32,
    intr_exits: u32,
    cow_faults: u32,
    net_mmio_accesses: u32,
    input_mmio_accesses: u32,
    fb_presents: u32,
    last_fb_present: Option<VtxFbPresentInfo>,
    stopped_at_vmcall: bool,
    vmcall_cpl: u8,
    vmcall_args: Option<VmcallArgs>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxVcpu {
    pub(super) fn read_guest_gva_slice(&self, cr3: u64, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gva) = gva.checked_add(done as u64) else {
                return false;
            };
            let Some(cur_gpa) = self.translate_guest_gva_to_gpa(cr3, cur_gva) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            if !self.read_guest_gpa_slice(cur_gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    pub(super) fn ensure_cow_writable_gpa(&mut self, gpa: u64) -> Result<bool, String> {
        let Some((leaf, _)) = self.ept.lookup_leaf(gpa) else {
            return Err(format!("guest GPA {gpa:#x} is not mapped in EPT"));
        };
        if (leaf & 0x2) == 0 {
            self.handle_ept_cow_fault(gpa)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn write_guest_gva_slice(
        &mut self,
        cr3: u64,
        gva: u64,
        src: &[u8],
        allow_cow: bool,
    ) -> Result<u32, String> {
        let mut done = 0usize;
        let mut cow_splits = 0u32;
        while done < src.len() {
            let cur_gva = gva
                .checked_add(done as u64)
                .ok_or_else(|| format!("guest GVA overflow at {gva:#x}+{done}"))?;
            let cur_gpa = self
                .translate_guest_gva_to_gpa(cr3, cur_gva)
                .ok_or_else(|| format!("unmapped guest GVA {cur_gva:#x} under CR3 {cr3:#x}"))?;
            if allow_cow && self.ensure_cow_writable_gpa(cur_gpa)? {
                cow_splits = cow_splits.saturating_add(1);
            }
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            if !self.write_guest_gpa_slice(cur_gpa, &src[done..done + take]) {
                return Err(format!(
                    "failed writing {take} bytes to guest GPA {cur_gpa:#x}"
                ));
            }
            done += take;
        }
        Ok(cow_splits)
    }

    pub(super) fn dispatch_virtio_input_mmio(
        &mut self,
        input: &mut VtxVirtioInput,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !input.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO-Input MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - input.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = input.mmio_write(off, width, written);
            bus.set_ioapic_irq(input.gsi(), eff.irq_level);
            match eff.notify_queue {
                Some(VTX_INPUT_QUEUE_EVENT) => {
                    let res = input.deliver_pending_to_eventq(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(input.gsi(), res.irq_level || input.irq_level());
                }
                Some(VTX_INPUT_QUEUE_STATUS) => {
                    let res = input.process_statusq(
                        |g, d| self.read_guest_gpa_slice(g, d),
                        |g, s| self.write_guest_gpa_slice(g, s),
                    );
                    bus.set_ioapic_irq(input.gsi(), res.irq_level || input.irq_level());
                }
                _ => {}
            }
        } else {
            let val = u64::from(input.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO-Input MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    fn run_linux_container_stage(
        &mut self,
        session: &mut VtxContainerSession,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        cfg: ContainerStageConfig,
    ) -> ContainerStageTelemetry {
        let ContainerStageConfig {
            stop_vmcall,
            allow_cow,
            inject_pre_fork_events_on_net_recv,
            max_exits,
        } = cfg;
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ContainerStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;
        let mut pre_fork_events_injected = false;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux container stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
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
                        t.error = Some(String::from(
                            "unexpected guest reset before container VMCALL",
                        ));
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
                        VTX_CTR_VMCALL_NET_SEND => {
                            let len = usize::try_from(args.arg1).unwrap_or(usize::MAX);
                            if len == VTX_CTR_UDP_FRAME_LEN {
                                let mut frame = [0u8; VTX_CTR_UDP_FRAME_LEN];
                                if self.read_guest_gva_slice(guest_cr3, args.arg0, &mut frame) {
                                    self.regs.rax = session
                                        .submit_guest_udp_eth(&frame)
                                        .map_or(u64::MAX, |n| n as u64);
                                } else {
                                    self.regs.rax = u64::MAX;
                                }
                            } else {
                                self.regs.rax = u64::MAX;
                            }
                            continue;
                        }
                        VTX_CTR_VMCALL_NET_RECV => {
                            let cap = usize::try_from(args.arg1).unwrap_or(0);
                            if let Some(reply) = session.take_guest_udp_reply()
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
                                if inject_pre_fork_events_on_net_recv && !pre_fork_events_injected {
                                    for ev in VTX_CTR_PRE_FORK_EVENTS {
                                        let _ = session.input.push_event(ev);
                                    }
                                    pre_fork_events_injected = true;
                                }
                            } else {
                                self.regs.rax = 0;
                            }
                            continue;
                        }
                        VTX_CTR_VMCALL_INPUT_POLL => {
                            if let Some(ev) = session.input.pop_pending_event() {
                                let bytes = ev.to_le_bytes();
                                match self
                                    .write_guest_gva_slice(guest_cr3, args.arg0, &bytes, allow_cow)
                                {
                                    Ok(splits) => {
                                        t.cow_faults = t.cow_faults.saturating_add(splits);
                                        self.regs.rax = 1;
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
                        VTX_CTR_VMCALL_FB_PRESENT => {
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
                                    t.last_fb_present = Some(info);
                                    t.fb_presents = t.fb_presents.saturating_add(1);
                                    self.regs.rax =
                                        (u64::from(info.seq) << 32) | u64::from(info.crc32);
                                }
                                Err(err) => {
                                    t.error = Some(format!(
                                        "container FB_PRESENT failed for va={fb_va:#x} ({width}x{height} stride={stride}): {err:?}"
                                    ));
                                    break;
                                }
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
                            t.error = Some(String::from(
                                "guest halted permanently before container VMCALL",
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
                        Ok(true) => {
                            t.net_mmio_accesses = t.net_mmio_accesses.saturating_add(1);
                            continue;
                        }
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
                        Ok(true) => {
                            t.input_mmio_accesses = t.input_mmio_accesses.saturating_add(1);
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

/// Runs the live Linux 6.18.65 multi-plane Intel VT-x container end-to-end proof
/// (`virtio-blk` `/mnt/vda` read + IPv4/UDP network loopback + `VtxVirtioInput` host keyboard/
/// pointer delivery + `64x32` RGBA8888 framebuffer present + `CRNVTXZ1`/`CRNVTXI1`/`CRNVTXN1`
/// checkpoint + warm Ring-3 EPT CoW clone resume; `POST /vm/vtx_container_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_container_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_container_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_container_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_container_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_container_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_container_probe_err(true, err),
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
                format_container_probe_err(
                    true,
                    format!("invalid container Linux boot plan: {err:?}"),
                ),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_container_probe_err(true, err),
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
            format_container_probe_err(
                true,
                format!("populate container Linux RAM failed: {err:?}"),
            ),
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
                format_container_probe_err(
                    true,
                    format!("build container EPT plan failed: {err:?}"),
                ),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 once through all 5 container planes to CHECKPOINT VMCALL.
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
                format_container_probe_err(true, err),
            );
        }
    };
    let mut session = VtxContainerSession::new(cpu::tsc_hz());
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_container_stage(
        &mut session,
        &mut syscall_msrs,
        &mut shadow_msrs,
        ContainerStageConfig {
            stop_vmcall: VTX_CTR_VMCALL_CHECKPOINT,
            allow_cow: false,
            inject_pre_fork_events_on_net_recv: true,
            max_exits: 200_000,
        },
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(session.bus.serial_bytes()).into_owned();

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "base container boot failed ({err}); serial_tail={:?}",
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
            format_container_probe_err(
                true,
                format!(
                    "base container did not reach CHECKPOINT VMCALL in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ckpt_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, String::from("missing CHECKPOINT VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let state_va = ckpt_args.arg0;
    let block_magic = ckpt_args.arg1;
    let pre_fork_input_digest = ckpt_args.arg2;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(state_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, state_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "failed translating Ring-3 state VA {state_va:#x} under CR3 {guest_cr3:#x}"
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
                format_container_probe_err(true, err),
            );
        }
    };
    // Exit VMX on base vCPU before launching the CoW clone on Core 0.
    drop(base_vcpu);

    let base_sentinel_initial = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let udp_ack_word = read_arena_u64(&arena, state_gpa + 0x18).unwrap_or(0);
    let udp_ack_match = udp_ack_word.to_le_bytes() == VTX_CTR_UDP_ACK_PAYLOAD;
    let base_fb_info = boot_stage.last_fb_present;
    let base_fb_crc32 = base_fb_info.map_or(0, |i| i.crc32);
    let base_fb_nonzero = base_fb_info.map_or(0, |i| i.nonzero_pixels);
    let blk_requests_ok = session.blk.stats().requests_ok;

    // Stage 2: Capture & CRC32-verify CRNVTXZ1 + CRNVTXI1 + CRNVTXN1 snapshots.
    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu_snap.encode(),
        device_bus_blob: session.bus.capture_snapshot().encode(),
        pic_uart_ext: session.bus.pic_uart_extended_state(),
        virtio_blk_blob: session.blk.capture_snapshot().encode(),
        syscall_msrs: syscall_msrs.export_guest(),
        shadow_msrs: shadow_msrs.into_vec(),
        checkpoint_buf_va: state_va,
        checkpoint_buf_gpa: state_gpa,
        checkpoint_sentinel: VTX_CTR_STATE_SENTINEL,
        checkpoint_cpl,
    };
    let encoded_zygote = zygote_snap.encode();
    let decoded_zygote = match VtxZygoteSnapshot::decode(&encoded_zygote) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_zygote.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(
                    true,
                    format!("CRNVTXZ1 sub-blob verification failed: {err:?}"),
                ),
            );
        }
    };
    let zygote_snapshot_crc_ok = decoded_zygote == zygote_snap;

    let input_snap = session.input.capture_snapshot();
    let encoded_input = input_snap.encode();
    let decoded_input = match VtxVirtioInputSnapshot::decode(&encoded_input) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXI1 decode failed: {err:?}")),
            );
        }
    };
    let input_snapshot_crc_ok = decoded_input == input_snap;

    let net_snap = session.net.capture_snapshot();
    let encoded_net = net_snap.encode();
    let decoded_net = match VtxVirtioNetSnapshot::decode(&encoded_net) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_container_probe_err(true, format!("CRNVTXN1 decode failed: {err:?}")),
            );
        }
    };
    let net_snapshot_crc_ok = decoded_net == net_snap;

    // Stage 3: Fork isolated CoW clone directly in Ring-3 Linux userspace and inject KEY_ENTER.
    let clone_t0 = cpu::now_nanos();
    let mut clone_vcpu =
        match VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, base_ram_hpa, base_ram_bytes) {
            Ok(v) => v,
            Err(err) => {
                drop(arena);
                return (
                    "500 Internal Server Error",
                    format_container_probe_err(true, err),
                );
            }
        };
    if let Err(err) = clone_vcpu.enable_linux_preemption_timer() {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, err),
        );
    }
    clone_vcpu.regs.rax = u64::from(VTX_CTR_CLONE_ID);

    let mut clone_session = VtxContainerSession::new(cpu::tsc_hz());
    if let Err(err) = clone_session
        .bus
        .restore_snapshot(&decoded_parts.device_bus)
    {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone device bus restore failed: {err:?}")),
        );
    }
    clone_session
        .bus
        .restore_pic_uart_extended_state(decoded_zygote.pic_uart_ext);
    if let Err(err) = clone_session
        .blk
        .restore_snapshot(&decoded_parts.virtio_blk)
    {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone virtio-blk restore failed: {err:?}")),
        );
    }
    clone_session.net.restore_snapshot(&decoded_net);
    if let Err(err) = clone_session.input.restore_snapshot(&decoded_input) {
        drop(clone_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, format!("clone virtio-input restore failed: {err:?}")),
        );
    }
    let _ = clone_session.input.push_event(VTX_CTR_POST_FORK_EVENT);

    let mut clone_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    clone_syscall_msrs.import_guest(decoded_zygote.syscall_msrs);
    let mut clone_shadow_msrs = ShadowMsrMap::from_slice(&decoded_zygote.shadow_msrs);

    let clone_stage = clone_vcpu.run_linux_container_stage(
        &mut clone_session,
        &mut clone_syscall_msrs,
        &mut clone_shadow_msrs,
        ContainerStageConfig {
            stop_vmcall: VTX_CTR_VMCALL_DONE,
            allow_cow: true,
            inject_pre_fork_events_on_net_recv: false,
            max_exits: 50_000,
        },
    );
    let clone_resume_us = cpu::now_nanos().saturating_sub(clone_t0) / 1_000;
    let clone_vpid = clone_vcpu.vpid();
    let clone_cow_pages = clone_vcpu.cow_pages.len();
    let clone_serial = String::from_utf8_lossy(clone_session.bus.serial_bytes()).into_owned();
    drop(clone_vcpu);

    if let Some(err) = clone_stage.error {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!("container CoW clone failed ({err}); clone_serial={clone_serial:?}"),
            ),
        );
    }
    if !clone_stage.stopped_at_vmcall {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(
                true,
                format!(
                    "container CoW clone did not reach DONE VMCALL in {} exits; serial={clone_serial:?}",
                    clone_stage.exits
                ),
            ),
        );
    }
    let Some(done_args) = clone_stage.vmcall_args else {
        drop(arena);
        return (
            "500 Internal Server Error",
            format_container_probe_err(true, String::from("missing DONE VMCALL args")),
        );
    };

    let base_sentinel_after = read_arena_u64(&arena, state_gpa).unwrap_or(0);
    let base_sentinel_preserved = base_sentinel_initial == VTX_CTR_STATE_SENTINEL
        && base_sentinel_after == VTX_CTR_STATE_SENTINEL;

    // Release 128 MiB VM arena completely before reporting `arena_bytes_after`.
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxContainerProbeSummary {
        block_magic,
        udp_tx_count: session.net_udp_tx_count,
        udp_rx_count: session.net_udp_rx_count,
        udp_ack_match,
        pre_fork_input_digest,
        base_fb_crc32,
        base_fb_nonzero,
        checkpoint_cpl,
        clone_cpl: clone_stage.vmcall_cpl,
        clone_resume_us,
        clone_cow_pages,
        clone_mutated: done_args.arg1,
        clone_fb_crc32: done_args.arg2 as u32,
        base_sentinel_preserved,
        input_snapshot_crc_ok,
        net_snapshot_crc_ok,
        zygote_snapshot_crc_ok,
        clone_serial: clone_serial.clone(),
        arena_bytes_after,
    };

    let ready_banner_seen = boot_serial.contains(VTX_CTR_READY_BANNER.trim_end());
    let distinct_vpids = !caps.vpid_supported || clone_vpid != base_vpid;
    let ok = summary.all_passed(VTX_VIO_SECTOR0_MAGIC)
        && state_va == VTX_CTR_RW_BASE_VA
        && ready_banner_seen
        && distinct_vpids
        && done_args.arg0 == u64::from(VTX_CTR_CLONE_ID)
        && blk_requests_ok >= 1;
    let error = if ok {
        None
    } else {
        Some(format!(
            "container probe assertion failed: summary={summary:?} ready={ready_banner_seen} distinct_vpids={distinct_vpids} reported_clone_id={:#x} blk_reqs={blk_requests_ok}",
            done_args.arg0
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_exits": boot_stage.exits,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "base_vpid": base_vpid,
        "checkpoint_cpl": checkpoint_cpl,
        "ready_banner_seen": ready_banner_seen,
        "virtio_blk_requests_ok": blk_requests_ok,
        "block_magic": block_magic,
        "virtio_net_mmio_probed": boot_stage.net_mmio_accesses > 0,
        "virtio_input_mmio_probed": boot_stage.input_mmio_accesses > 0,
        "udp_tx_count": summary.udp_tx_count,
        "udp_rx_count": summary.udp_rx_count,
        "udp_ack_match": summary.udp_ack_match,
        "pre_fork_input_digest": summary.pre_fork_input_digest,
        "base_fb_presents": boot_stage.fb_presents,
        "base_fb_crc32": summary.base_fb_crc32,
        "base_fb_nonzero": summary.base_fb_nonzero,
        "zygote_snapshot_bytes": encoded_zygote.len(),
        "zygote_snapshot_crc_ok": summary.zygote_snapshot_crc_ok,
        "input_snapshot_bytes": encoded_input.len(),
        "input_snapshot_crc_ok": summary.input_snapshot_crc_ok,
        "net_snapshot_bytes": encoded_net.len(),
        "net_snapshot_crc_ok": summary.net_snapshot_crc_ok,
        "clone_vpid": clone_vpid,
        "distinct_vpids": distinct_vpids,
        "clone_cpl": summary.clone_cpl,
        "clone_exits": clone_stage.exits,
        "clone_resume_us": summary.clone_resume_us,
        "clone_cow_pages": summary.clone_cow_pages,
        "clone_mutated": summary.clone_mutated,
        "clone_fb_presents": clone_stage.fb_presents,
        "clone_fb_crc32": summary.clone_fb_crc32,
        "clone_serial": clone_serial,
        "base_sentinel_preserved": summary.base_sentinel_preserved,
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

fn format_container_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "udp_tx_count": 0,
        "udp_rx_count": 0,
        "udp_ack_match": false,
        "base_sentinel_preserved": false,
        "zygote_snapshot_crc_ok": false,
        "input_snapshot_crc_ok": false,
        "net_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}
