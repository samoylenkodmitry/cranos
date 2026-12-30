use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_smp::VTX_LINUX_USERSPACE_BANNER;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};

use crate::cpu;
use crate::vtx::vcpu::lifecycle::{VtxLinuxBootReport, VtxVcpu};
use crate::vtx::vcpu::xstate::VtxGuestXstateRunner;
use crate::vtx::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_LINUX_MAX_WALL_NS,
    VTX_LINUX_VIRTIO_MMIO_GPA, vmread, vmwrite,
};

use super::exits::{LinuxExitState, LinuxExitStep};

impl VtxVcpu {
    pub(in crate::vtx) fn run_linux_loop(
        &mut self,
        path: &str,
        initrd_bytes: usize,
        max_exits: u32,
    ) -> VtxLinuxBootReport {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
        // Mount at `0xD000_1000` (GSI 5) to match `guest_kernel::DEVICES` (`4K@0xd0001000:5`).
        let mut virtio_blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_exits = 0u32;
        let mut msr_exits = 0u32;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;
        let mut shadow_msrs = ShadowMsrMap::new();
        let mut xstate = VtxGuestXstateRunner::new();

        while exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                error = Some(format!(
                    "VT-x Linux guest exceeded wall timeout ({} ms) at exits={exits} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = xstate.prepare_entry_events(self) {
                error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = xstate.enter_guest(self);
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!("VMLAUNCH/VMRESUME failed (VMfailValid, err={vm_error:?})"),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    error = Some(format!(
                        "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                    break;
                }
                continue;
            }

            exits += 1;
            let mut exit_state = LinuxExitState {
                bus: &mut bus,
                virtio_blk: &mut virtio_blk,
                syscall_msrs: &mut syscall_msrs,
                shadow_msrs: &mut shadow_msrs,
                xstate: &mut xstate,
                last_ns: &mut last_ns,
                cpuid_exits: &mut cpuid_exits,
                io_exits: &mut io_exits,
                msr_exits: &mut msr_exits,
                halted: &mut halted,
                error: &mut error,
            };
            match self.dispatch_linux_exit(decoded, qual, inst_len, guest_rip, &mut exit_state) {
                LinuxExitStep::Continue => continue,
                LinuxExitStep::Break => break,
                LinuxExitStep::AdvanceRip => {}
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }

        let dirty = self.harvest_dirty_pages(true).unwrap_or_default();
        let serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
        let virtio_blk_detected = serial.contains("virtio_blk")
            || serial.contains("[vda]")
            || virtio_blk.stats().requests_ok > 0;
        let userspace_reached = serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end());
        if error.is_none() && serial.is_empty() && !halted {
            error = Some(format!(
                "VT-x Linux guest produced no serial output in {exits} exits (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }
        let ok = error.is_none() && (!serial.is_empty() || halted);
        VtxLinuxBootReport {
            supported: true,
            ok,
            path: String::from(path),
            vpid: self.vpid,
            ept_ad_enabled: self.ept.ad_enabled(),
            dirty_4k_pages: dirty.dirty_4k_gpas.len(),
            dirty_2m_pages: dirty.dirty_2m_gpas.len(),
            dirty_bytes: dirty.dirty_bytes(),
            exits,
            intr_exits,
            cpuid_exits,
            io_exits,
            msr_exits,
            initrd_bytes,
            virtio_requests_ok: virtio_blk.stats().requests_ok,
            virtio_blk_detected,
            userspace_reached,
            halted,
            serial,
            vm_error,
            error,
            arena_bytes_after: 0,
        }
    }
}
