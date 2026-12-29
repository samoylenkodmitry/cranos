use cranos_runtime::xhci_init::PortBatchOutcome;

use crate::cpu;

use super::super::types::*;
use super::state::{
    AfterEval, AfterReset, BatchPhase, Ep0Op, PARALLEL_CMD_TIMEOUT_NS, ParallelPortBatch,
    ParallelPortProbe, PortEp0Stage, SET_ADDRESS_RECOVERY_NS,
};

impl XhciController {
    pub(super) fn step_active_ep0_phase(
        &mut self,
        batch: &mut ParallelPortBatch,
        now_ns: u64,
    ) -> PortBatchOutcome {
        let mut progressed = false;
        let now = now_ns.max(cpu::now_nanos());
        for p in batch.probes.iter_mut().flatten() {
            match p.stage {
                PortEp0Stage::WaitAddress { deadline_ns, .. } if now >= deadline_ns => {
                    p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    progressed = true;
                }
                PortEp0Stage::WaitAddrRecovery { until_ns } if now >= until_ns => {
                    self.start_ep0_op(p, Ep0Op::DevDesc18, now);
                    progressed = true;
                }
                PortEp0Stage::Ep0 { xfer, .. } if now >= xfer.deadline_ns => {
                    p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    progressed = true;
                }
                PortEp0Stage::EvalCtx { deadline_ns, .. }
                | PortEp0Stage::ResetEp0 { deadline_ns, .. }
                | PortEp0Stage::SetDeqEp0 { deadline_ns, .. }
                    if now >= deadline_ns =>
                {
                    p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    progressed = true;
                }
                _ => {}
            }
        }

        for _ in 0..64 {
            let Some(ev) = self.pop_event() else {
                break;
            };
            let ty = (ev.control >> 10) & 0x3F;
            let ev_now = now.max(cpu::now_nanos());
            if ty == TRB_TYPE_TRANSFER_EVENT {
                let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                if ev_dci == 1
                    && let Some((p, op, mut xfer)) =
                        batch.probes.iter_mut().flatten().find_map(|p| {
                            if p.slot_id == ev_slot
                                && let PortEp0Stage::Ep0 { op, xfer } = p.stage
                            {
                                Some((p, op, xfer))
                            } else {
                                None
                            }
                        })
                {
                    progressed = true;
                    let cc = (ev.status >> 24) & 0xFF;
                    if let Some((d_addr, d_len)) = xfer.data_trb
                        && ev.param == d_addr
                    {
                        if cc == 1 || cc == 13 {
                            let residual = (ev.status & 0x00FF_FFFF) as usize;
                            xfer.data_got = d_len.saturating_sub(residual);
                            p.stage = PortEp0Stage::Ep0 { op, xfer };
                        } else {
                            self.on_ep0_error(p, op, ev_now);
                        }
                        continue;
                    }
                    if ev.param == xfer.status_trb {
                        if cc == 1 || cc == 13 {
                            self.on_ep0_completed(p, op, xfer.data_got, ev_now);
                        } else {
                            self.on_ep0_error(p, op, ev_now);
                        }
                        continue;
                    }
                    if ev.param == xfer.setup_trb && cc != 1 && cc != 13 {
                        self.on_ep0_error(p, op, ev_now);
                        continue;
                    }
                    continue;
                }
                self.dispatch_transfer_event(ev);
            } else if ty == TRB_TYPE_CMD_COMPLETION {
                let mut handled = false;
                for p in batch.probes.iter_mut().flatten() {
                    match p.stage {
                        PortEp0Stage::WaitAddress { cmd_trb, .. } if ev.param == cmd_trb => {
                            handled = true;
                            progressed = true;
                            batch.addr_done_ns = batch.addr_done_ns.max(ev_now);
                            p.timing.addr_ms = ev_now.saturating_sub(batch.t_addr_ns) / 1_000_000;
                            let cc = (ev.status >> 24) & 0xFF;
                            if cc == 1 {
                                p.stage = PortEp0Stage::WaitAddrRecovery {
                                    until_ns: ev_now.saturating_add(SET_ADDRESS_RECOVERY_NS),
                                };
                            } else {
                                p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                            }
                            break;
                        }
                        PortEp0Stage::EvalCtx { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
                            progressed = true;
                            let next_op = match after {
                                AfterEval::DevDescReread => Ep0Op::DevDescReread,
                                AfterEval::CfgHdr9 => Ep0Op::CfgHdr9,
                            };
                            self.start_ep0_op(p, next_op, ev_now);
                            break;
                        }
                        PortEp0Stage::ResetEp0 { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
                            progressed = true;
                            let ep_ctrl = (1u32 << 16) | ((p.slot_id as u32) << 24);
                            let deq = (p.ep0_ring.phys + (p.ep0_ring.enq as u64) * 16)
                                | u64::from(p.ep0_ring.cycle);
                            let deq_trb =
                                self.cmd_ring
                                    .push(deq, 0, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
                            self.ring_doorbell(0, 0);
                            p.stage = PortEp0Stage::SetDeqEp0 {
                                cmd_trb: deq_trb,
                                after,
                                deadline_ns: ev_now.saturating_add(PARALLEL_CMD_TIMEOUT_NS),
                            };
                            break;
                        }
                        PortEp0Stage::SetDeqEp0 { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
                            progressed = true;
                            match after {
                                AfterReset::FallbackDevDesc8 => {
                                    self.start_ep0_op(p, Ep0Op::DevDesc8, ev_now);
                                }
                                AfterReset::ProceedCfgHdr9 => {
                                    self.start_ep0_op(p, Ep0Op::CfgHdr9, ev_now);
                                }
                                AfterReset::Fail(outcome) => {
                                    p.stage = PortEp0Stage::Failed(outcome);
                                }
                            }
                            break;
                        }
                        _ => {}
                    }
                }
                if !handled {
                    self.pass_on(ev);
                }
            } else {
                self.pass_on(ev);
            }
        }

        if !batch
            .probes
            .iter()
            .flatten()
            .any(ParallelPortProbe::is_active_ep0)
        {
            batch.ep0_done_ns = now.max(cpu::now_nanos());
            batch.phase = BatchPhase::Binding { next_idx: 0 };
            return PortBatchOutcome::Progressed;
        }
        if progressed {
            PortBatchOutcome::Progressed
        } else {
            let earliest = batch
                .probes
                .iter()
                .flatten()
                .filter_map(ParallelPortProbe::next_deadline_ns)
                .min();
            PortBatchOutcome::Waiting {
                earliest_deadline_ns: earliest,
            }
        }
    }
}
