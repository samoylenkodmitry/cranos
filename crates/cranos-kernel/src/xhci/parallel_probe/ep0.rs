use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::parse_usb_config_header;
use cranos_runtime::usb_generic::GENERIC_USB_MAX_CONFIG_BYTES;
use cranos_runtime::xhci_init::{
    DeviceDescriptorFollowup, full_speed_ep0_mps_update, plan_device_descriptor_followup,
};

use super::super::types::*;
use super::state::{
    AfterEval, AfterReset, Ep0Op, InFlightEp0, PARALLEL_CMD_TIMEOUT_NS, PARALLEL_EP0_TIMEOUT_NS,
    ParallelPortProbe, PortEp0Stage,
};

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

    pub(super) fn start_ep0_op(&mut self, p: &mut ParallelPortProbe, op: Ep0Op, now_ns: u64) {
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

    pub(super) fn on_ep0_completed(
        &mut self,
        p: &mut ParallelPortProbe,
        op: Ep0Op,
        got: usize,
        now: u64,
    ) {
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
                let cfg_hdr = p.copy_desc(9);
                let Some(parsed) =
                    parse_usb_config_header(&cfg_hdr[..9], GENERIC_USB_MAX_CONFIG_BYTES)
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

    pub(super) fn on_ep0_error(&mut self, p: &mut ParallelPortProbe, op: Ep0Op, now: u64) {
        let after = match op {
            Ep0Op::DevDesc18 => match plan_device_descriptor_followup(p.speed, None) {
                DeviceDescriptorFollowup::FallbackShortProbe => AfterReset::FallbackDevDesc8,
                _ => AfterReset::ProceedCfgHdr9,
            },
            Ep0Op::DevDesc8 | Ep0Op::DevDescReread => AfterReset::ProceedCfgHdr9,
            Ep0Op::CfgHdr9 | Ep0Op::CfgFull => {
                p.timing.cfg_ms = now.saturating_sub(p.t_cfg_ns) / 1_000_000;
                AfterReset::Fail(ProbeOutcome::Retryable)
            }
        };
        self.start_ep0_reset(p, after, now);
    }
}
