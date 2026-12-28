use alloc::vec::Vec;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    parse_usb_config_header, parse_usb_device_descriptor,
};
use cranos_runtime::usb_generic::GENERIC_USB_MAX_CONFIG_BYTES;
use cranos_runtime::xhci_init::{
    DeviceDescriptorFollowup, PORTSC_CCS, PORTSC_CSC, PORTSC_PED, full_speed_ep0_mps_update,
    plan_device_descriptor_followup,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::probe::ProbeStageTimings;
use super::types::*;

const PARALLEL_CMD_TIMEOUT_NS: u64 = 500_000_000;
const PARALLEL_EP0_TIMEOUT_NS: u64 = 500_000_000;
// USB 2.0 §9.2.6.3 SetAddress recovery interval (2 ms).
const SET_ADDRESS_RECOVERY_NS: u64 = 2_000_000;

#[derive(Clone, Copy)]
struct InFlightEp0 {
    setup_trb: u64,
    data_trb: Option<(u64, usize)>,
    status_trb: u64,
    data_got: usize,
    deadline_ns: u64,
}

#[derive(Clone, Copy)]
enum Ep0Op {
    DevDesc18,
    DevDesc8,
    DevDescReread,
    CfgHdr9,
    CfgFull,
}

#[derive(Clone, Copy)]
enum AfterEval {
    DevDescReread,
    CfgHdr9,
}

#[derive(Clone, Copy)]
enum AfterReset {
    FallbackDevDesc8,
    ProceedCfgHdr9,
    Fail(ProbeOutcome),
}

#[derive(Clone, Copy)]
enum PortEp0Stage {
    WaitAddress {
        cmd_trb: u64,
        deadline_ns: u64,
    },
    WaitAddrRecovery {
        until_ns: u64,
    },
    Ep0 {
        op: Ep0Op,
        xfer: InFlightEp0,
    },
    EvalCtx {
        cmd_trb: u64,
        after: AfterEval,
        deadline_ns: u64,
    },
    ResetEp0 {
        cmd_trb: u64,
        after: AfterReset,
        deadline_ns: u64,
    },
    SetDeqEp0 {
        cmd_trb: u64,
        after: AfterReset,
        deadline_ns: u64,
    },
    ReadyToBind,
    Failed(ProbeOutcome),
}

struct ParallelPortProbe {
    port: u8,
    speed: u32,
    dev_ctx: u64,
    in_ctx: u64,
    ep0_phys: u64,
    desc_buf: u64,
    slot_id: u8,
    ep0_ring: TrbRing,
    usb_info: UsbDeviceInfo,
    serial_str_idx: u8,
    raw_total_len: usize,
    fetch_len: u16,
    cfg_val: u8,
    got_cfg_len: usize,
    t_dev_ns: u64,
    t_cfg_ns: u64,
    timing: ProbeStageTimings,
    stage: PortEp0Stage,
}

impl ParallelPortProbe {
    fn copy_desc(&self, len: usize) -> [u8; 18] {
        let mut buf = [0u8; 18];
        let n = len.min(buf.len());
        buf[..n]
            .copy_from_slice(unsafe { core::slice::from_raw_parts(self.desc_buf as *const u8, n) });
        buf
    }

    fn apply_dev_desc(&mut self, dd: [u8; 18]) {
        if let Some(hdr) = parse_usb_device_descriptor(&dd) {
            self.usb_info.bcd_usb = hdr.bcd_usb;
            self.usb_info.dev_class = hdr.dev_class;
            self.usb_info.dev_subclass = hdr.dev_subclass;
            self.usb_info.dev_proto = hdr.dev_proto;
            self.usb_info.vendor = hdr.vendor;
            self.usb_info.product = hdr.product;
            self.serial_str_idx = hdr.serial_str_idx;
        }
    }

    fn is_active_ep0(&self) -> bool {
        !matches!(
            self.stage,
            PortEp0Stage::ReadyToBind | PortEp0Stage::Failed(_)
        )
    }
}

impl XhciController {
    fn submit_ep0_async(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
        now_ns: u64,
    ) -> InFlightEp0 {
        let trt = match data_buf {
            None => 0u32,
            Some((_, _, true)) => 3u32,
            Some((_, _, false)) => 2u32,
        };
        let setup_trb = ep0_ring.push(
            setup_packet,
            8,
            (TRB_TYPE_SETUP << 10) | (1 << 6) | (trt << 16),
        );
        let data_trb = data_buf.map(|(buf, len, dir_in)| {
            let flags = if dir_in {
                (1u32 << 16) | (1u32 << 2)
            } else {
                0
            };
            let addr = ep0_ring.push(buf, len as u32, (TRB_TYPE_DATA << 10) | flags);
            (addr, len as usize)
        });
        let status_dir = match data_buf {
            Some((_, _, true)) => 0u32,
            _ => 1u32 << 16,
        };
        let status_trb = ep0_ring.push(0, 0, (TRB_TYPE_STATUS << 10) | (1 << 5) | status_dir);
        self.ring_doorbell(slot_id, 1);
        InFlightEp0 {
            setup_trb,
            data_trb,
            status_trb,
            data_got: data_buf.map_or(0, |(_, l, _)| l as usize),
            deadline_ns: now_ns.saturating_add(PARALLEL_EP0_TIMEOUT_NS),
        }
    }

    fn start_ep0_op(&mut self, p: &mut ParallelPortProbe, op: Ep0Op, now_ns: u64) {
        let (setup, len) = match op {
            Ep0Op::DevDesc18 => {
                p.t_dev_ns = now_ns;
                (make_setup(0x80, 6, 0x0100, 0, 18), 18u16)
            }
            Ep0Op::DevDesc8 => (make_setup(0x80, 6, 0x0100, 0, 8), 8u16),
            Ep0Op::DevDescReread => (make_setup(0x80, 6, 0x0100, 0, 18), 18u16),
            Ep0Op::CfgHdr9 => {
                p.t_cfg_ns = now_ns;
                p.timing.dev_ms = now_ns.saturating_sub(p.t_dev_ns) / 1_000_000;
                (make_setup(0x80, 6, 0x0200, 0, 9), 9u16)
            }
            Ep0Op::CfgFull => (make_setup(0x80, 6, 0x0200, 0, p.fetch_len), p.fetch_len),
        };
        let xfer = self.submit_ep0_async(
            p.slot_id,
            &mut p.ep0_ring,
            setup,
            Some((p.desc_buf, len, true)),
            now_ns,
        );
        p.stage = PortEp0Stage::Ep0 { op, xfer };
    }

    fn start_eval_ctx(&mut self, p: &mut ParallelPortProbe, mps: u32, after: AfterEval, now: u64) {
        self.prepare_eval_ep0_mps_context(p.dev_ctx, p.in_ctx, mps);
        let cmd_trb = self.cmd_ring.push(
            p.in_ctx,
            0,
            (TRB_TYPE_EVALUATE_CONTEXT << 10) | ((p.slot_id as u32) << 24),
        );
        self.ring_doorbell(0, 0);
        p.stage = PortEp0Stage::EvalCtx {
            cmd_trb,
            after,
            deadline_ns: now.saturating_add(PARALLEL_CMD_TIMEOUT_NS),
        };
    }

    fn start_ep0_reset(&mut self, p: &mut ParallelPortProbe, after: AfterReset, now: u64) {
        let ep_ctrl = (1u32 << 16) | ((p.slot_id as u32) << 24);
        let cmd_trb = self
            .cmd_ring
            .push(0, 0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl);
        self.ring_doorbell(0, 0);
        p.stage = PortEp0Stage::ResetEp0 {
            cmd_trb,
            after,
            deadline_ns: now.saturating_add(PARALLEL_CMD_TIMEOUT_NS),
        };
    }

    fn on_ep0_completed(&mut self, p: &mut ParallelPortProbe, op: Ep0Op, got: usize, now: u64) {
        match op {
            Ep0Op::DevDesc18 => {
                let buf = p.copy_desc(got);
                let len = got.min(18);
                match plan_device_descriptor_followup(p.speed, Some(&buf[..len])) {
                    DeviceDescriptorFollowup::Complete { update_ep0_mps } => {
                        p.apply_dev_desc(buf);
                        if let Some(new_mps) = update_ep0_mps {
                            self.start_eval_ctx(p, new_mps, AfterEval::CfgHdr9, now);
                        } else {
                            self.start_ep0_op(p, Ep0Op::CfgHdr9, now);
                        }
                    }
                    DeviceDescriptorFollowup::UpdateMpsAndReread { update_ep0_mps } => {
                        self.start_eval_ctx(p, update_ep0_mps, AfterEval::DevDescReread, now);
                    }
                    DeviceDescriptorFollowup::FallbackShortProbe => {
                        self.start_ep0_op(p, Ep0Op::DevDesc8, now);
                    }
                    DeviceDescriptorFollowup::Unavailable => {
                        self.start_ep0_op(p, Ep0Op::CfgHdr9, now);
                    }
                }
            }
            Ep0Op::DevDesc8 => {
                if got >= 8 {
                    let dd8 = p.copy_desc(got);
                    if let Some(new_mps) = full_speed_ep0_mps_update(p.speed, &dd8[..8]) {
                        self.start_eval_ctx(p, new_mps, AfterEval::DevDescReread, now);
                        return;
                    }
                }
                self.start_ep0_op(p, Ep0Op::DevDescReread, now);
            }
            Ep0Op::DevDescReread => {
                if got >= 18 {
                    p.apply_dev_desc(p.copy_desc(18));
                }
                self.start_ep0_op(p, Ep0Op::CfgHdr9, now);
            }
            Ep0Op::CfgHdr9 => {
                if got < 9 {
                    p.stage = PortEp0Stage::Failed(ProbeOutcome::NonHid);
                    return;
                }
                let cfg_hdr = unsafe { core::slice::from_raw_parts(p.desc_buf as *const u8, 9) };
                let Some(parsed) = parse_usb_config_header(cfg_hdr, GENERIC_USB_MAX_CONFIG_BYTES)
                else {
                    p.stage = PortEp0Stage::Failed(ProbeOutcome::NonHid);
                    return;
                };
                p.raw_total_len = parsed.raw_total_len;
                p.fetch_len = parsed.fetch_len;
                p.cfg_val = parsed.cfg_val;
                self.start_ep0_op(p, Ep0Op::CfgFull, now);
            }
            Ep0Op::CfgFull => {
                p.got_cfg_len = got;
                p.timing.cfg_ms = now.saturating_sub(p.t_cfg_ns) / 1_000_000;
                p.stage = PortEp0Stage::ReadyToBind;
            }
        }
    }

    fn on_ep0_error(&mut self, p: &mut ParallelPortProbe, op: Ep0Op, now: u64) {
        let after = match op {
            Ep0Op::DevDesc18 => match plan_device_descriptor_followup(p.speed, None) {
                DeviceDescriptorFollowup::FallbackShortProbe => AfterReset::FallbackDevDesc8,
                _ => AfterReset::ProceedCfgHdr9,
            },
            Ep0Op::DevDesc8 => AfterReset::ProceedCfgHdr9,
            Ep0Op::DevDescReread => AfterReset::ProceedCfgHdr9,
            Ep0Op::CfgHdr9 | Ep0Op::CfgFull => {
                p.timing.cfg_ms = now.saturating_sub(p.t_cfg_ns) / 1_000_000;
                AfterReset::Fail(ProbeOutcome::Retryable)
            }
        };
        self.start_ep0_reset(p, after, now);
    }

    // Probes a batch of simultaneously settled root ports on this controller by pipelining
    // EnableSlot and AddressDevice commands, overlapping each slot's EP0 descriptor pipeline
    // (GET_DESCRIPTOR(Device) + GET_DESCRIPTOR(Config)) immediately as its AddressDevice
    // finishes while remaining slots are still being addressed, and invoking `on_idle` during
    // hardware polling waits so independent boot work (e.g. Wi-Fi bringup) overlaps cleanly.
    pub(super) fn probe_enabled_ports_parallel<'a>(
        &mut self,
        ports: &[u8],
        mut on_idle: Option<&mut (dyn FnMut() + 'a)>,
    ) {
        if ports.len() < 2 {
            for &port in ports {
                let (outcome, _) = self.probe_enabled_port_timed(port);
                if outcome == ProbeOutcome::NonHid {
                    self.port_probe_attempts[port as usize] = 255;
                }
            }
            return;
        }

        let t_total = cpu::now_nanos();
        let mut probes: Vec<ParallelPortProbe> = Vec::with_capacity(ports.len());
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
            probes.push(ParallelPortProbe {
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
            });
        }
        if probes.is_empty() {
            return;
        }

        // Phase A: Batch `EnableSlot` for every live port in one command-ring doorbell.
        let t_addr = cpu::now_nanos();
        let mut enable_cmds: Vec<(usize, u64, bool)> = Vec::with_capacity(probes.len());
        for idx in 0..probes.len() {
            let cmd_trb = self.cmd_ring.push(0, 0, TRB_TYPE_ENABLE_SLOT << 10);
            enable_cmds.push((idx, cmd_trb, false));
        }
        self.ring_doorbell(0, 0);

        let enable_deadline = t_addr.saturating_add(PARALLEL_CMD_TIMEOUT_NS);
        let mut enable_left = enable_cmds.len();
        while enable_left > 0 && cpu::now_nanos() < enable_deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_CMD_COMPLETION
                    && let Some(entry) = enable_cmds
                        .iter_mut()
                        .find(|(_, trb, done)| !*done && *trb == ev.param)
                {
                    entry.2 = true;
                    enable_left -= 1;
                    let cc = (ev.status >> 24) & 0xFF;
                    if cc == 1 {
                        probes[entry.0].slot_id = ((ev.control >> 24) & 0xFF) as u8;
                    }
                } else {
                    self.pass_on(ev);
                }
            } else {
                if let Some(idle) = on_idle.as_deref_mut() {
                    idle();
                }
                core::hint::spin_loop();
            }
        }

        // Phase B + C (overlapped): Queue all `AddressDevice` commands onto the command ring
        // in one doorbell, then run ONE unified event loop so each slot enters its 2 ms
        // SetAddress recovery and EP0 GET_DESCRIPTOR(Device/Config) pipeline immediately as
        // soon as its own AddressDevice completes — without waiting for slower sibling slots
        // still queued on the xHCI command ring.
        let mut addr_queued = 0u64;
        for p in &mut probes {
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
        let addr_deadline =
            cpu::now_nanos().saturating_add(PARALLEL_CMD_TIMEOUT_NS * addr_queued.max(1));
        for p in &mut probes {
            if let PortEp0Stage::WaitAddress { deadline_ns, .. } = &mut p.stage {
                *deadline_ns = addr_deadline;
            }
        }
        if addr_queued > 0 {
            self.ring_doorbell(0, 0);
        }

        let mut addr_done_ns = t_addr;
        while probes.iter().any(ParallelPortProbe::is_active_ep0) {
            let now = cpu::now_nanos();
            // Advance slots whose SetAddress recovery expired or whose in-flight op timed out.
            for p in &mut probes {
                match p.stage {
                    PortEp0Stage::WaitAddress { deadline_ns, .. } if now >= deadline_ns => {
                        p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    }
                    PortEp0Stage::WaitAddrRecovery { until_ns } if now >= until_ns => {
                        self.start_ep0_op(p, Ep0Op::DevDesc18, now);
                    }
                    PortEp0Stage::Ep0 { xfer, .. } if now >= xfer.deadline_ns => {
                        p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    }
                    PortEp0Stage::EvalCtx { deadline_ns, .. }
                    | PortEp0Stage::ResetEp0 { deadline_ns, .. }
                    | PortEp0Stage::SetDeqEp0 { deadline_ns, .. }
                        if now >= deadline_ns =>
                    {
                        p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                    }
                    _ => {}
                }
            }

            let Some(ev) = self.pop_event() else {
                if let Some(idle) = on_idle.as_deref_mut() {
                    idle();
                }
                core::hint::spin_loop();
                continue;
            };
            let ty = (ev.control >> 10) & 0x3F;
            let now = cpu::now_nanos();
            if ty == TRB_TYPE_TRANSFER_EVENT {
                let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                if ev_dci == 1
                    && let Some(p) = probes.iter_mut().find(|p| {
                        p.slot_id == ev_slot && matches!(p.stage, PortEp0Stage::Ep0 { .. })
                    })
                {
                    let cc = (ev.status >> 24) & 0xFF;
                    let PortEp0Stage::Ep0 { op, mut xfer } = p.stage else {
                        unreachable!()
                    };
                    if let Some((d_addr, d_len)) = xfer.data_trb
                        && ev.param == d_addr
                    {
                        if cc == 1 || cc == 13 {
                            let residual = (ev.status & 0x00FF_FFFF) as usize;
                            xfer.data_got = d_len.saturating_sub(residual);
                            p.stage = PortEp0Stage::Ep0 { op, xfer };
                        } else {
                            self.on_ep0_error(p, op, now);
                        }
                        continue;
                    }
                    if ev.param == xfer.status_trb {
                        if cc == 1 || cc == 13 {
                            self.on_ep0_completed(p, op, xfer.data_got, now);
                        } else {
                            self.on_ep0_error(p, op, now);
                        }
                        continue;
                    }
                    if ev.param == xfer.setup_trb && cc != 1 && cc != 13 {
                        self.on_ep0_error(p, op, now);
                        continue;
                    }
                    continue;
                }
                self.dispatch_transfer_event(ev);
            } else if ty == TRB_TYPE_CMD_COMPLETION {
                let mut handled = false;
                for p in &mut probes {
                    match p.stage {
                        PortEp0Stage::WaitAddress { cmd_trb, .. } if ev.param == cmd_trb => {
                            handled = true;
                            addr_done_ns = addr_done_ns.max(now);
                            p.timing.addr_ms = now.saturating_sub(t_addr) / 1_000_000;
                            let cc = (ev.status >> 24) & 0xFF;
                            if cc == 1 {
                                p.stage = PortEp0Stage::WaitAddrRecovery {
                                    until_ns: now.saturating_add(SET_ADDRESS_RECOVERY_NS),
                                };
                            } else {
                                p.stage = PortEp0Stage::Failed(ProbeOutcome::Retryable);
                            }
                            break;
                        }
                        PortEp0Stage::EvalCtx { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
                            let next_op = match after {
                                AfterEval::DevDescReread => Ep0Op::DevDescReread,
                                AfterEval::CfgHdr9 => Ep0Op::CfgHdr9,
                            };
                            self.start_ep0_op(p, next_op, now);
                            break;
                        }
                        PortEp0Stage::ResetEp0 { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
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
                                deadline_ns: now.saturating_add(PARALLEL_CMD_TIMEOUT_NS),
                            };
                            break;
                        }
                        PortEp0Stage::SetDeqEp0 { cmd_trb, after, .. } if ev.param == cmd_trb => {
                            handled = true;
                            match after {
                                AfterReset::FallbackDevDesc8 => {
                                    self.start_ep0_op(p, Ep0Op::DevDesc8, now);
                                }
                                AfterReset::ProceedCfgHdr9 => {
                                    self.start_ep0_op(p, Ep0Op::CfgHdr9, now);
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

        // Phase D: Clean up failed slots and bind ready devices in ascending port order.
        let t_bind = cpu::now_nanos();
        let addr_wall_ms = addr_done_ns.saturating_sub(t_addr) / 1_000_000;
        let ep0_wall_ms = t_bind.saturating_sub(t_addr) / 1_000_000;
        let port_count = probes.len();
        for mut p in probes {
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
            if outcome == ProbeOutcome::NonHid {
                self.port_probe_attempts[p.port as usize] = 255;
            }
        }
        let now_end = cpu::now_nanos();
        let bind_wall_ms = now_end.saturating_sub(t_bind) / 1_000_000;
        let total_wall_ms = now_end.saturating_sub(t_total) / 1_000_000;
        kprintln!(
            "[xhci] {:02x}:{:02x}.{} parallel-probed {} port(s) in {}ms (addr_done={}ms addr+ep0={}ms bind={}ms)",
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            port_count,
            total_wall_ms,
            addr_wall_ms,
            ep0_wall_ms,
            bind_wall_ms
        );
    }
}
