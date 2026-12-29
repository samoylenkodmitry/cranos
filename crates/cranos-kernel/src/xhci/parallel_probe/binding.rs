use cranos_runtime::xhci_init::PortBatchOutcome;

use crate::cpu;
use crate::kprintln;

use super::super::types::*;
use super::state::{BatchPhase, ParallelPortBatch, PortEp0Stage};

impl XhciController {
    fn step_binding_phase(
        &mut self,
        batch: &mut ParallelPortBatch,
        allow_bind: bool,
    ) -> PortBatchOutcome {
        if !allow_bind {
            return PortBatchOutcome::Waiting {
                earliest_deadline_ns: None,
            };
        }
        let BatchPhase::Binding { next_idx } = &mut batch.phase else {
            return PortBatchOutcome::Done;
        };
        while *next_idx < batch.probes.len() {
            let idx = *next_idx;
            *next_idx += 1;
            let Some(mut p) = batch.probes[idx].take() else {
                continue;
            };
            let t_bind_one = cpu::now_nanos();
            let outcome = match p.stage {
                PortEp0Stage::ReadyToBind => self.finalize_probed_device(
                    UsbRoute::root(p.port),
                    p.speed,
                    p.dev_ctx,
                    p.in_ctx,
                    p.slot_id,
                    p.ep0_ring,
                    p.desc_buf,
                    p.usb_info,
                    p.serial_str_idx,
                    p.raw_total_len,
                    p.fetch_len,
                    p.cfg_val,
                    p.got_cfg_len,
                    &mut p.timing,
                ),
                PortEp0Stage::Failed(outcome) => {
                    if p.slot_id != 0 {
                        self.disable_slot(p.slot_id);
                    }
                    outcome
                }
                _ => {
                    if p.slot_id != 0 {
                        self.disable_slot(p.slot_id);
                    }
                    ProbeOutcome::Retryable
                }
            };
            batch.bind_work_ns = batch
                .bind_work_ns
                .saturating_add(cpu::now_nanos().saturating_sub(t_bind_one));
            if outcome == ProbeOutcome::NonHid {
                self.port_probe_attempts[p.port as usize] = 255;
            }
            if *next_idx >= batch.probes.len() {
                let now_end = cpu::now_nanos();
                let addr_wall_ms = batch.addr_done_ns.saturating_sub(batch.t_addr_ns) / 1_000_000;
                let ep0_wall_ms = batch.ep0_done_ns.saturating_sub(batch.t_addr_ns) / 1_000_000;
                let bind_wall_ms = batch.bind_work_ns / 1_000_000;
                let total_wall_ms = now_end.saturating_sub(batch.t_total_ns) / 1_000_000;
                kprintln!(
                    "[xhci] {:02x}:{:02x}.{} parallel-probed {} port(s) in {}ms (addr_done={}ms addr+ep0={}ms bind={}ms)",
                    self.pci_loc.0,
                    self.pci_loc.1,
                    self.pci_loc.2,
                    batch.probes.len(),
                    total_wall_ms,
                    addr_wall_ms,
                    ep0_wall_ms,
                    bind_wall_ms
                );
                return PortBatchOutcome::Done;
            }
            return PortBatchOutcome::BoundOne;
        }
        PortBatchOutcome::Done
    }

    // Advances an in-flight `ParallelPortBatch` non-blockingly through EnableSlot, overlapped
    // AddressDevice + EP0 descriptor reads, and bounded single-port binding (`allow_bind`).
    // Binding only begins after every in-flight async command and EP0 transfer on this
    // controller has finished so synchronous `finalize_probed_device` calls cannot consume
    // another port's completion event from the shared event ring.
    pub(in crate::xhci) fn step_parallel_port_batch(
        &mut self,
        batch: &mut ParallelPortBatch,
        now_ns: u64,
        allow_bind: bool,
    ) -> PortBatchOutcome {
        match batch.phase {
            BatchPhase::Enabling { .. } => self.step_enabling_phase(batch, now_ns),
            BatchPhase::ActiveEp0 => self.step_active_ep0_phase(batch, now_ns),
            BatchPhase::Binding { .. } => self.step_binding_phase(batch, allow_bind),
        }
    }
}
