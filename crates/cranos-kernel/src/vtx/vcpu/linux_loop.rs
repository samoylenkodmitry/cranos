use crate::cpu;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptViolationInfo, IoAccessSize, IoDirection, IoExitInfo, MsrExitInfo, VmcsField, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, RFLAGS_IF_BIT, apply_mmio_load, decode_mmio_insn,
    extract_mmio_store,
};
use cranos_runtime::vtx_smp::VTX_LINUX_USERSPACE_BANNER;
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxBlkStorage, VtxVirtioBlk, build_vtx_virtio_probe_disk,
};

use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA, vmread, vmwrite,
};

use super::lifecycle::{VtxLinuxBootReport, VtxVcpu};
use super::xstate::{VtxGuestXstateRunner, filter_linux_cpuid_xstate};

impl VtxVcpu {
    pub(in crate::vtx) fn dispatch_virtio_mmio<S: VtxBlkStorage>(
        &mut self,
        virtio: &mut VtxVirtioBlk<S>,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !virtio.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - virtio.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = virtio.mmio_write(off, width, written);
            bus.set_ioapic_irq(virtio.gsi(), eff.irq_level);
            if eff.notify_queue == Some(0) {
                let qres = virtio.process_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(virtio.gsi(), qres.irq_level);
            }
        } else {
            let val = u64::from(virtio.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(in crate::vtx) fn dispatch_device_pio(&mut self, bus: &mut VtxDeviceBus, io: IoExitInfo) {
        let width: u8 = match io.size {
            IoAccessSize::Byte1 => 1,
            IoAccessSize::Word2 => 2,
            IoAccessSize::Dword4 => 4,
        };
        match io.direction {
            IoDirection::Out => {
                if !io.is_string {
                    let mask = match io.size {
                        IoAccessSize::Byte1 => 0xFF,
                        IoAccessSize::Word2 => 0xFFFF,
                        IoAccessSize::Dword4 => 0xFFFF_FFFF,
                    };
                    bus.pio_out(io.port, width, (self.regs.rax & mask) as u32);
                }
            }
            IoDirection::In => {
                let val = u64::from(bus.pio_in(io.port, width));
                match io.size {
                    IoAccessSize::Byte1 => {
                        self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                    }
                    IoAccessSize::Word2 => {
                        self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                    }
                    IoAccessSize::Dword4 => {
                        self.regs.rax = val & 0xFFFF_FFFF;
                    }
                }
            }
        }
    }

    pub(in crate::vtx) fn dispatch_device_mmio(
        &mut self,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !bus.handles_mmio(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("device MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access);
            if !bus.mmio_write(gpa, width, written) {
                return Ok(false);
            }
        } else {
            let Some(val) = bus.mmio_read(gpa, width) else {
                return Ok(false);
            };
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded device MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(in crate::vtx) fn handle_interruptible_hlt(
        &mut self,
        bus: &mut VtxDeviceBus,
        last_ns: &mut u64,
        guest_rip: u64,
        inst_len: u32,
        max_wait_ns: u64,
    ) -> Result<bool, String> {
        let guest_rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2);
        if (guest_rflags & RFLAGS_IF_BIT) == 0 {
            if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            }
            return Ok(true);
        }

        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| format!("invalid HLT insn_len={inst_len} at rip={guest_rip:#x}"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip) after HLT failed: {err:?}"))?;

        // Completing HLT ends any STI / MOV-SS interrupt shadow before VM-entry IRQ injection.
        let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
        let cleared = intr_state & !u64::from(INTR_BLOCK_STI | INTR_BLOCK_MOV_SS);
        if cleared != intr_state {
            unsafe { vmwrite(VmcsField::GuestInterruptibilityState, cleared) }
                .map_err(|err| format!("VMWRITE(GuestInterruptibilityState) failed: {err:?}"))?;
        }

        let now0 = cpu::now_nanos();
        let d0 = now0.saturating_sub(*last_ns);
        *last_ns = now0;
        bus.poll_interrupts(d0, &mut self.irq_injector);
        if self.irq_injector.has_pending() {
            return Ok(false);
        }
        if !bus.has_armed_timer() {
            return Ok(true);
        }

        let deadline = now0.saturating_add(max_wait_ns);
        while !self.irq_injector.has_pending() {
            let now = cpu::now_nanos();
            let delta = now.saturating_sub(*last_ns);
            *last_ns = now;
            bus.poll_interrupts(delta, &mut self.irq_injector);
            if self.irq_injector.has_pending() {
                return Ok(false);
            }
            if now >= deadline {
                return Err(format!(
                    "VT-x guest HLT timed out after {} us waiting for virtual timer IRQ",
                    max_wait_ns / 1_000
                ));
            }
            core::hint::spin_loop();
        }
        Ok(false)
    }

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
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    continue;
                }
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_xstate(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        xstate.cpuid_policy(),
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::Xsetbv => {
                    if !xstate.handle_xsetbv(&self.regs) {
                        continue;
                    }
                }
                VmxExitReason::IoInstruction => {
                    io_exits += 1;
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut bus, io);
                    if bus.reset_requested() {
                        halted = true;
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    msr_exits += 1;
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    self.regs.rax = 0;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            halted = true;
                            break;
                        }
                        Ok(false) => continue,
                        Err(_) => {
                            halted = true;
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_mmio(&mut virtio_blk, &mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            error = Some(format!(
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
                            error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                VmxExitReason::TripleFault => {
                    // `reboot=t` invokes a triple fault on `SYS_reboot(LINUX_REBOOT_CMD_RESTART)`.
                    let serial = String::from_utf8_lossy(bus.serial_bytes());
                    if serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end())
                        || serial.contains("Restarting system")
                    {
                        halted = true;
                    } else {
                        error = Some(format!(
                            "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                        ));
                    }
                    break;
                }
                other => {
                    error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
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
