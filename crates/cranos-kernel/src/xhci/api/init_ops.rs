use cranos_runtime::xhci_init::{
    ControllerFailReason, ControllerStart, PortBatchOutcome, PortBatchStart, XhciInitOps,
};

use crate::cpu;
use crate::kprintln;

use super::super::types::{MAX_PORTS_TRACKED, ProbeOutcome};
use super::controller_setup::{begin_controller_slot, configure_and_start_slot};
use super::state::ControllerSlot;

pub(super) struct KernelXhciInitOps<'a> {
    pub(super) slots: &'a mut [ControllerSlot],
    pub(super) has_intel_ehci: bool,
    pub(super) pml4_phys: u64,
    pub(super) allow_bind: bool,
}

impl XhciInitOps for KernelXhciInitOps<'_> {
    fn begin_controller(&mut self, idx: usize) -> ControllerStart {
        begin_controller_slot(&mut self.slots[idx], self.pml4_phys)
    }

    fn poll_bios_handoff(&mut self, idx: usize) -> bool {
        let slot = &self.slots[idx];
        let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) else {
            return true;
        };
        (ctrl.rd32(ctrl.cap_base + off) & (1 << 16)) == 0
    }

    fn finish_bios_handoff(&mut self, idx: usize) {
        let slot = &mut self.slots[idx];
        slot.handoff_done_ns = cpu::now_nanos();
        if let (Some(ctrl), Some(off)) = (slot.ctrl.as_ref(), slot.bios_cap_off) {
            ctrl.clear_bios_legacy_smi(off);
        }
    }

    fn start_halt(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            let cmd = ctrl.rd32(ctrl.op_base);
            ctrl.wr32(ctrl.op_base, cmd & !1);
        }
    }

    fn is_halted(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0)
    }

    fn start_reset(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.op_base, 1 << 1);
        }
    }

    fn is_reset_done(&mut self, idx: usize) -> bool {
        self.slots[idx].ctrl.as_ref().is_some_and(|ctrl| {
            let c = ctrl.rd32(ctrl.op_base);
            let s = ctrl.rd32(ctrl.op_base + 0x04);
            (c & (1 << 1)) == 0 && (s & (1 << 11)) == 0
        })
    }

    fn configure_and_start(&mut self, idx: usize) {
        configure_and_start_slot(&self.slots[idx], self.has_intel_ehci);
    }

    fn is_running(&mut self, idx: usize) -> bool {
        self.slots[idx]
            .ctrl
            .as_ref()
            .is_some_and(|ctrl| (ctrl.rd32(ctrl.op_base + 0x04) & 1) == 0)
    }

    fn on_controller_running(&mut self, idx: usize) -> u8 {
        let slot = &mut self.slots[idx];
        slot.running_ns = cpu::now_nanos();
        let Some(ctrl) = slot.ctrl.as_ref() else {
            return 0;
        };
        kprintln!(
            "[xhci] Running {:02x}:{:02x}.{} (ports={}, slots={}, ctx={}B, scratch={})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            ctrl.max_ports,
            slot.max_slots,
            ctrl.ctx_size,
            slot.max_scratchpads
        );
        ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8)
    }

    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason) {
        let slot = &mut self.slots[idx];
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} ({})",
            slot.pci.bus,
            slot.pci.dev,
            slot.pci.func,
            reason.as_str()
        );
        slot.ctrl = None;
    }

    fn drain_events(&mut self, idx: usize) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            // Dispatch live interrupt transfers for already-bound ports and stash
            // port-status changes for runtime hotplug without running a hotplug scan.
            ctrl.poll_transfers_only();
        }
    }

    fn read_portsc(&mut self, idx: usize, port: u8) -> u32 {
        self.slots[idx]
            .ctrl
            .as_ref()
            .map_or(0, |ctrl| ctrl.rd32(ctrl.portsc_addr(port)))
    }

    fn write_portsc(&mut self, idx: usize, port: u8, val: u32) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_ref() {
            ctrl.wr32(ctrl.portsc_addr(port), val);
        }
    }

    fn address_port(&mut self, idx: usize, port: u8) {
        if let Some(ctrl) = self.slots[idx].ctrl.as_mut() {
            let t0 = cpu::now_nanos();
            let (outcome, timing) = ctrl.probe_enabled_port_timed(port);
            let elapsed_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
            if elapsed_ms >= 20 {
                kprintln!(
                    "[xhci] {:02x}:{:02x}.{} port {} probe took {}ms (addr={}ms dev={}ms cfg={}ms setcfg={}ms bind={}ms)",
                    ctrl.pci_loc.0,
                    ctrl.pci_loc.1,
                    ctrl.pci_loc.2,
                    port,
                    elapsed_ms,
                    timing.addr_ms,
                    timing.dev_ms,
                    timing.cfg_ms,
                    timing.setcfg_ms,
                    timing.bind_ms
                );
            }
            if outcome == ProbeOutcome::NonHid {
                ctrl.port_probe_attempts[port as usize] = 255;
            }
        }
    }

    fn start_port_batch(&mut self, idx: usize, ports: &[u8], now_ns: u64) -> PortBatchStart {
        let slot = &mut self.slots[idx];
        let Some(ctrl) = slot.ctrl.as_mut() else {
            return PortBatchStart::Declined;
        };
        if let Some(batch) = ctrl.start_parallel_port_batch(ports, now_ns) {
            slot.active_batch = Some(batch);
            PortBatchStart::InProgress
        } else {
            PortBatchStart::Done
        }
    }

    fn step_port_batch(&mut self, idx: usize, now_ns: u64, allow_bind: bool) -> PortBatchOutcome {
        let slot = &mut self.slots[idx];
        let (Some(ctrl), Some(batch)) = (slot.ctrl.as_mut(), slot.active_batch.as_mut()) else {
            return PortBatchOutcome::Done;
        };
        let outcome = ctrl.step_parallel_port_batch(batch, now_ns, allow_bind && self.allow_bind);
        if outcome == PortBatchOutcome::Done {
            slot.active_batch = None;
        }
        outcome
    }

    fn on_controller_ready(&mut self, idx: usize, _now_ns: u64) {
        let finish_ns = cpu::now_nanos();
        let slot = &mut self.slots[idx];
        let begin_ns = slot.begin_ns;
        let handoff_ns = slot.handoff_done_ns.max(begin_ns);
        let running_ns = slot.running_ns.max(handoff_ns);
        if let Some(ctrl) = slot.ctrl.as_mut() {
            ctrl.last_port_scan_ns = finish_ns;
            let total_ms = finish_ns.saturating_sub(begin_ns) / 1_000_000;
            let handoff_ms = handoff_ns.saturating_sub(begin_ns) / 1_000_000;
            let reset_ms = running_ns.saturating_sub(handoff_ns) / 1_000_000;
            let ports_ms = finish_ns.saturating_sub(running_ns) / 1_000_000;
            kprintln!(
                "[xhci] {:02x}:{:02x}.{} bound {} HID device(s) (total={}ms handoff={}ms reset={}ms ports={}ms)",
                ctrl.pci_loc.0,
                ctrl.pci_loc.1,
                ctrl.pci_loc.2,
                ctrl.hid_devices.len(),
                total_ms,
                handoff_ms,
                reset_ms,
                ports_ms
            );
        }
    }
}
