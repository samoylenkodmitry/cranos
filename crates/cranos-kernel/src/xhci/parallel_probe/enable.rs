use alloc::vec::Vec;

use cranos_runtime::xhci_init::{PORTSC_CCS, PORTSC_CSC, PORTSC_PED, PortBatchOutcome};

use crate::cpu;
use crate::mem;

use super::super::probe::ProbeStageTimings;
use super::super::types::*;
use super::state::{
    BatchPhase, PARALLEL_CMD_TIMEOUT_NS, ParallelPortBatch, ParallelPortProbe, PortEp0Stage,
};

impl XhciController {
    // Starts a non-blocking parallel probe batch for one or more settled root ports on this
    // controller, queuing `EnableSlot` commands in one doorbell and returning immediately so
    // multiple xHCI controllers, desktop input/rendering, Wi-Fi, Ethernet DHCP, and background
    // boot services progress concurrently while USB hardware responds.
    pub(in crate::xhci) fn start_parallel_port_batch(
        &mut self,
        ports: &[u8],
        now_ns: u64,
    ) -> Option<ParallelPortBatch> {
        let mut probes: Vec<Option<ParallelPortProbe>> = Vec::with_capacity(ports.len());
        for &port in ports {
            let sc = self.rd32(self.portsc_addr(port));
            if (sc & PORTSC_CCS) == 0 || (sc & PORTSC_PED) == 0 || (sc & PORTSC_CSC) != 0 {
                continue;
            }
            let (Some(dev_ctx), Some(in_ctx), Some(ep0_phys), Some(desc_buf)) = (
                mem::alloc_dma_zeroed(32 * self.ctx_size, 4096),
                mem::alloc_dma_zeroed(33 * self.ctx_size, 4096),
                mem::alloc_dma_zeroed(RING_LEN * 16, 4096),
                mem::alloc_dma_zeroed(4096, 4096),
            ) else {
                continue;
            };
            let speed = (sc >> 10) & 0xF;
            probes.push(Some(ParallelPortProbe {
                port,
                speed,
                dev_ctx,
                in_ctx,
                ep0_phys,
                desc_buf,
                slot_id: 0,
                ep0_ring: TrbRing {
                    phys: ep0_phys,
                    enq: 0,
                    cycle: true,
                },
                usb_info: UsbDeviceInfo {
                    controller_pci: self.pci_loc,
                    port,
                    route: 0,
                    speed: speed as u8,
                    vendor: 0,
                    product: 0,
                    bcd_usb: 0,
                    dev_class: 0,
                    dev_subclass: 0,
                    dev_proto: 0,
                    interfaces: Vec::new(),
                    endpoints: Vec::new(),
                },
                serial_str_idx: 0,
                raw_total_len: 0,
                fetch_len: 0,
                cfg_val: 0,
                got_cfg_len: 0,
                t_dev_ns: 0,
                t_cfg_ns: 0,
                timing: ProbeStageTimings::default(),
                stage: PortEp0Stage::Failed(ProbeOutcome::Retryable),
            }));
        }
        if probes.is_empty() {
            return None;
        }

        // Phase A: Batch `EnableSlot` for every live port in one command-ring doorbell.
        let mut cmds: Vec<(usize, u64, bool)> = Vec::with_capacity(probes.len());
        for idx in 0..probes.len() {
            let cmd_trb = self.cmd_ring.push(0, 0, TRB_TYPE_ENABLE_SLOT << 10);
            cmds.push((idx, cmd_trb, false));
        }
        self.ring_doorbell(0, 0);
        let left = cmds.len();
        Some(ParallelPortBatch {
            t_total_ns: now_ns,
            t_addr_ns: now_ns,
            addr_done_ns: now_ns,
            ep0_done_ns: now_ns,
            bind_work_ns: 0,
            last_step_ns: now_ns,
            max_step_gap_ns: 0,
            probes,
            phase: BatchPhase::Enabling {
                cmds,
                left,
                deadline_ns: now_ns.saturating_add(PARALLEL_CMD_TIMEOUT_NS),
            },
        })
    }

    pub(super) fn step_enabling_phase(
        &mut self,
        batch: &mut ParallelPortBatch,
        now_ns: u64,
    ) -> PortBatchOutcome {
        let BatchPhase::Enabling {
            cmds,
            left,
            deadline_ns,
        } = &mut batch.phase
        else {
            return PortBatchOutcome::Progressed;
        };

        let mut progressed = false;
        for _ in 0..64 {
            if *left == 0 {
                break;
            }
            let Some(ev) = self.pop_event() else {
                break;
            };
            let ty = (ev.control >> 10) & 0x3F;
            if ty == TRB_TYPE_CMD_COMPLETION
                && let Some(entry) = cmds
                    .iter_mut()
                    .find(|(_, trb, done)| !*done && *trb == ev.param)
            {
                entry.2 = true;
                *left -= 1;
                progressed = true;
                let cc = (ev.status >> 24) & 0xFF;
                if cc == 1
                    && let Some(p) = batch.probes[entry.0].as_mut()
                {
                    p.slot_id = ((ev.control >> 24) & 0xFF) as u8;
                }
            } else if ty == TRB_TYPE_TRANSFER_EVENT {
                self.dispatch_transfer_event(ev);
            } else {
                self.pass_on(ev);
            }
        }
        let now = now_ns.max(cpu::now_nanos());
        if *left == 0 || now >= *deadline_ns {
            // Phase B + C (overlapped): Queue all `AddressDevice` commands onto the
            // command ring in one doorbell so each slot enters its 2 ms SetAddress
            // recovery and EP0 GET_DESCRIPTOR(Device/Config) pipeline as soon as its
            // own AddressDevice completes.
            let mut addr_queued = 0u64;
            for p in batch.probes.iter_mut().flatten() {
                if p.slot_id == 0 {
                    continue;
                }
                p.ep0_ring = self.prepare_address_device_contexts(
                    UsbRoute::root(p.port),
                    p.speed,
                    p.slot_id,
                    p.dev_ctx,
                    p.in_ctx,
                    p.ep0_phys,
                );
                let address = (TRB_TYPE_ADDRESS_DEVICE << 10) | ((p.slot_id as u32) << 24);
                let cmd_trb = self.cmd_ring.push(p.in_ctx, 0, address);
                addr_queued += 1;
                p.stage = PortEp0Stage::WaitAddress {
                    cmd_trb,
                    deadline_ns: 0,
                };
            }
            let addr_deadline = now.saturating_add(PARALLEL_CMD_TIMEOUT_NS * addr_queued.max(1));
            for p in batch.probes.iter_mut().flatten() {
                if let PortEp0Stage::WaitAddress { deadline_ns, .. } = &mut p.stage {
                    *deadline_ns = addr_deadline;
                }
            }
            if addr_queued > 0 {
                self.ring_doorbell(0, 0);
            }
            if batch
                .probes
                .iter()
                .flatten()
                .any(ParallelPortProbe::is_active_ep0)
            {
                batch.phase = BatchPhase::ActiveEp0;
            } else {
                batch.ep0_done_ns = now;
                batch.phase = BatchPhase::Binding { next_idx: 0 };
            }
            return PortBatchOutcome::Progressed;
        }
        if progressed {
            PortBatchOutcome::Progressed
        } else {
            PortBatchOutcome::Waiting {
                earliest_deadline_ns: Some(*deadline_ns),
            }
        }
    }
}
