use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::{INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, RFLAGS_IF_BIT};

use crate::cpu;
use crate::vtx::vcpu::lifecycle::VtxVcpu;
use crate::vtx::vmx_ops::{vmread, vmwrite};

impl VtxVcpu {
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
}
