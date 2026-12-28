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
use crate::mem;

use super::super::types::*;

#[derive(Clone, Copy, Default)]
pub(in crate::xhci) struct ProbeStageTimings {
    pub(in crate::xhci) addr_ms: u64,
    pub(in crate::xhci) dev_ms: u64,
    pub(in crate::xhci) cfg_ms: u64,
    pub(in crate::xhci) setcfg_ms: u64,
    pub(in crate::xhci) bind_ms: u64,
}

impl XhciController {
    pub(in crate::xhci) fn probe_enabled_port_timed(
        &mut self,
        port: u8,
    ) -> (ProbeOutcome, ProbeStageTimings) {
        let mut timing = ProbeStageTimings::default();
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & PORTSC_CCS) == 0 {
            return (ProbeOutcome::Empty, timing);
        }
        if (sc & PORTSC_PED) == 0 || (sc & PORTSC_CSC) != 0 {
            return (ProbeOutcome::Retryable, timing);
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let speed = (sc >> 10) & 0xF;
        let t_addr = cpu::now_nanos();
        let Ok((slot_id, ep0_ring)) =
            self.address_slot(UsbRoute::root(port), speed, dev_ctx, in_ctx, ep0_phys)
        else {
            timing.addr_ms = cpu::now_nanos().saturating_sub(t_addr) / 1_000_000;
            return (ProbeOutcome::Retryable, timing);
        };
        timing.addr_ms = cpu::now_nanos().saturating_sub(t_addr) / 1_000_000;
        let outcome = self.probe_addressed_timed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            &mut timing,
        );
        (outcome, timing)
    }

    pub(in crate::xhci) fn probe_port(&mut self, port: u8) -> ProbeOutcome {
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & 1) == 0 {
            return ProbeOutcome::Empty;
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let (slot_id, speed, ep0_ring) =
            match self.setup_port_ep0(port, false, dev_ctx, in_ctx, ep0_phys) {
                Ok(v) => v,
                Err((outcome, _, _)) => return outcome,
            };
        self.probe_addressed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
        )
    }

    pub(in crate::xhci) fn probe_addressed(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        ep0_ring: TrbRing,
    ) -> ProbeOutcome {
        let mut timing = ProbeStageTimings::default();
        self.probe_addressed_timed(
            route,
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            &mut timing,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn probe_addressed_timed(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        mut ep0_ring: TrbRing,
        timing: &mut ProbeStageTimings,
    ) -> ProbeOutcome {
        let Some(desc_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        let t_dev = cpu::now_nanos();

        let copy_desc = |len: usize| {
            let mut buf = [0u8; 18];
            let n = len.min(buf.len());
            buf[..n]
                .copy_from_slice(unsafe { core::slice::from_raw_parts(desc_buf as *const u8, n) });
            buf
        };

        // Best-effort GET_DESCRIPTOR(Device=1, index=0), 18 bytes in one transfer.
        // Full-Speed (speed == 1) starts at EP0 MPS = 64 (xHCI §4.3.3), so 64B and 32B
        // devices return all 18 bytes immediately while 8B/16B devices return a short
        // packet or fail and trigger an Evaluate Context + re-read.
        let mut usb_info = UsbDeviceInfo {
            controller_pci: self.pci_loc,
            port: route.root_port,
            route: route.route_string,
            speed: speed as u8,
            vendor: 0,
            product: 0,
            bcd_usb: 0,
            dev_class: 0,
            dev_subclass: 0,
            dev_proto: 0,
            interfaces: Vec::new(),
            endpoints: Vec::new(),
        };
        let mut serial_str_idx = 0u8;
        let got_initial = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0100, 0, 18),
            Some((desc_buf, 18, true)),
        );
        let initial_bytes = got_initial.map(|got| (copy_desc(got), got.min(18)));
        let followup = plan_device_descriptor_followup(
            speed,
            initial_bytes.as_ref().map(|(buf, len)| &buf[..*len]),
        );
        let dev_desc = match followup {
            DeviceDescriptorFollowup::Complete { update_ep0_mps } => {
                if let Some(new_mps) = update_ep0_mps {
                    self.update_ep0_mps(slot_id, dev_ctx, in_ctx, new_mps);
                }
                initial_bytes.map(|(buf, _)| buf)
            }
            DeviceDescriptorFollowup::UpdateMpsAndReread { update_ep0_mps } => {
                self.update_ep0_mps(slot_id, dev_ctx, in_ctx, update_ep0_mps);
                self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x80, 6, 0x0100, 0, 18),
                    Some((desc_buf, 18, true)),
                )
                .filter(|&got| got >= 18)
                .map(|_| copy_desc(18))
            }
            DeviceDescriptorFollowup::FallbackShortProbe => {
                if let Some(got8) = self
                    .control_transfer_len(
                        slot_id,
                        &mut ep0_ring,
                        make_setup(0x80, 6, 0x0100, 0, 8),
                        Some((desc_buf, 8, true)),
                    )
                    .filter(|&got| got >= 8)
                {
                    let dd8 = copy_desc(got8);
                    if let Some(new_mps) = full_speed_ep0_mps_update(speed, &dd8[..8]) {
                        self.update_ep0_mps(slot_id, dev_ctx, in_ctx, new_mps);
                    }
                }
                self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x80, 6, 0x0100, 0, 18),
                    Some((desc_buf, 18, true)),
                )
                .filter(|&got| got >= 18)
                .map(|_| copy_desc(18))
            }
            DeviceDescriptorFollowup::Unavailable => None,
        };
        if let Some(dd) = dev_desc
            && let Some(hdr) = parse_usb_device_descriptor(&dd)
        {
            usb_info.bcd_usb = hdr.bcd_usb;
            usb_info.dev_class = hdr.dev_class;
            usb_info.dev_subclass = hdr.dev_subclass;
            usb_info.dev_proto = hdr.dev_proto;
            usb_info.vendor = hdr.vendor;
            usb_info.product = hdr.product;
            serial_str_idx = hdr.serial_str_idx;
        }

        // GET_DESCRIPTOR(Configuration=2, index=0), 9 bytes
        let t_cfg = cpu::now_nanos();
        timing.dev_ms = t_cfg.saturating_sub(t_dev) / 1_000_000;
        let Some(got_hdr) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, 9),
            Some((desc_buf, 9, true)),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        if got_hdr < 9 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let cfg_hdr = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 9) };
        let Some(parsed_cfg_hdr) = parse_usb_config_header(cfg_hdr, GENERIC_USB_MAX_CONFIG_BYTES)
        else {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        };
        let raw_total_len = parsed_cfg_hdr.raw_total_len;
        let fetch_len = parsed_cfg_hdr.fetch_len;
        let cfg_val = parsed_cfg_hdr.cfg_val;
        let Some(got_cfg_len) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, fetch_len),
            Some((desc_buf, fetch_len, true)),
        ) else {
            timing.cfg_ms = cpu::now_nanos().saturating_sub(t_cfg) / 1_000_000;
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        timing.cfg_ms = cpu::now_nanos().saturating_sub(t_cfg) / 1_000_000;

        self.finalize_probed_device(
            route,
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            desc_buf,
            usb_info,
            serial_str_idx,
            raw_total_len,
            fetch_len,
            cfg_val,
            got_cfg_len,
            timing,
        )
    }
}
