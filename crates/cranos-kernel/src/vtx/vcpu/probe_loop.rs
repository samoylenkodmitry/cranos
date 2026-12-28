use crate::ring0;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vtx_ept::{
    EptViolationInfo, IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_EFER, MSR_IA32_PAT,
    MsrAccessKind, MsrExitInfo, VTX_PROBE_EXPECTED_IO, VTX_PROBE_SERIAL_PORT, VTX_PROBE_VMCALL_ARG,
    VTX_PROBE_VMCALL_NR, VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};

use super::super::vmx_ops::{
    IrqDisableGuard, VTX_PROBE_MAX_IO_BYTES, VtxGuestRegs, VtxProbeReport, vmread, vmwrite,
    vtx_enter_guest,
};

use super::lifecycle::VtxVcpu;

impl VtxVcpu {
    /// Executes the loaded guest until `HLT`, error, or `max_exits`, collecting exit telemetry.
    pub fn run_probe_loop(&mut self, max_exits: u32) -> VtxProbeReport {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_bytes: Vec<u8> = Vec::with_capacity(32);
        let mut vmcall_nr: Option<u64> = None;
        let mut vmcall_arg: Option<u64> = None;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;

        while exits < max_exits {
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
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
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let leaf = self.regs.rax as u32;
                    let subleaf = self.regs.rcx as u32;
                    let (eax, ebx, mut ecx, edx) = ring0::cpuid_read(leaf, subleaf);
                    if leaf == 1 {
                        // Hide VMX from the probe guest.
                        ecx &= !(1 << 5);
                    }
                    self.regs.rax = eax as u64;
                    self.regs.rbx = ebx as u64;
                    self.regs.rcx = ecx as u64;
                    self.regs.rdx = edx as u64;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    match io.direction {
                        IoDirection::Out => {
                            if io.port == VTX_PROBE_SERIAL_PORT
                                && io.size == IoAccessSize::Byte1
                                && !io.is_string
                                && io_bytes.len() < VTX_PROBE_MAX_IO_BYTES
                            {
                                io_bytes.push((self.regs.rax & 0xFF) as u8);
                            }
                        }
                        IoDirection::In => {
                            let val: u64 = if io.port == VTX_PROBE_SERIAL_PORT + 5 {
                                0x20
                            } else {
                                0xFF
                            };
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
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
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
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            error = Some(format!(
                                "unexpected guest WRMSR to {:#x} (val={:?})",
                                msr_info.msr, msr_info.write_value
                            ));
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
                    vmcall_nr = Some(args.nr);
                    vmcall_arg = Some(args.arg0);
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    halted = true;
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    break;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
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
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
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

        if error.is_none() && !halted {
            error = Some(format!(
                "VT-x probe exceeded max_exits ({max_exits}) without HLT (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }

        let io_out = String::from_utf8_lossy(&io_bytes).into_owned();
        let ok = error.is_none()
            && halted
            && cpuid_exits >= 1
            && io_out == VTX_PROBE_EXPECTED_IO
            && vmcall_nr == Some(VTX_PROBE_VMCALL_NR)
            && vmcall_arg == Some(VTX_PROBE_VMCALL_ARG);
        if error.is_none() && !ok {
            error = Some(format!(
                "VT-x probe assertion mismatch: halted={halted} cpuid_exits={cpuid_exits} io_out={io_out:?} vmcall=({vmcall_nr:?}, {vmcall_arg:?})"
            ));
        }

        VtxProbeReport {
            supported: true,
            ok,
            exits,
            intr_exits,
            cpuid_exits,
            io_out,
            vmcall_arg,
            halted,
            vm_error,
            error,
        }
    }
}
