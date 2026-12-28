use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::driver_sdk::validate_usb_control_setup;
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{XhciDmaPageList, xhci_ep_dci};
use cranos_runtime::usb_generic::{
    GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_DMA_BYTES, GENERIC_USB_MAX_POLL_EVENTS,
    GenericEp0State, GenericUsbEpState, GenericUsbTransport, ParsedGenericUsb, XferEvent,
    run_bulk_in, run_bulk_out, run_ep0_control, run_quiesce_ep, run_reset_ep,
};
use cranos_runtime::usb_uvc::{UvcReplayDevice, UvcReplayRecording, parse_uvc_config};
use cranos_runtime::worker::{EACCES, EINVAL, EIO, ENOENT};

use crate::cpu;
use crate::kprintln;

use super::trb::Trb;
use super::types::*;

pub(super) static NEXT_USB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
pub(super) const MAX_UVC_REPLAY_DEVICES: usize = 2;
pub(super) static UVC_REPLAY_DEVICES: crate::sync::SpinMutex<Vec<UvcReplayDevice>> =
    crate::sync::SpinMutex::new(Vec::new());

pub(crate) fn attach_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let dev = UvcReplayDevice::from_recording(instance_id, recording)
        .map_err(|_| String::from("invalid UVC replay recording"))?;
    let summary = (
        dev.instance_id,
        dev.vendor_id,
        dev.product_id,
        dev.parsed_uvc.vs_interface,
        dev.step_count(),
    );
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == dev.vendor_id && d.product_id == dev.product_id)
    {
        *existing = dev;
    } else if slots.len() >= MAX_UVC_REPLAY_DEVICES {
        return Err(String::from("UVC replay slot limit reached"));
    } else {
        slots.push(dev);
    }
    kprintln!(
        "[xhci] Attached recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
        summary.1,
        summary.2,
        summary.0,
        summary.3,
        summary.4,
    );
    Ok(summary)
}

pub(crate) fn disconnect_uvc_replay(instance_id: Option<u64>) -> Result<u64, String> {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let target = match instance_id {
        Some(id) => slots.iter_mut().find(|d| d.instance_id == id),
        None => slots.iter_mut().find(|d| d.connected),
    }
    .ok_or_else(|| String::from("no matching connected UVC replay camera"))?;
    target.inject_disconnect();
    let id = target.instance_id;
    kprintln!(
        "[xhci] Injected mid-stream USB disconnect on UVC replay camera instance={}",
        id
    );
    Ok(id)
}

pub(crate) fn reconnect_uvc_replay(
    recording: UvcReplayRecording,
) -> Result<(u64, u16, u16, u8, usize), String> {
    let new_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(existing) = slots
        .iter_mut()
        .find(|d| d.vendor_id == recording.vendor_id && d.product_id == recording.product_id)
    {
        let _ = parse_uvc_config(&recording.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        let steps_len = recording.steps.len();
        existing.raw_config_desc = recording.raw_config_desc;
        existing.parsed_uvc = parse_uvc_config(&existing.raw_config_desc)
            .map_err(|_| String::from("invalid UVC replay config descriptor"))?;
        existing.reconnect_with_steps(new_id, recording.steps);
        let vs_iface = existing.parsed_uvc.vs_interface;
        let vid = existing.vendor_id;
        let pid = existing.product_id;
        kprintln!(
            "[xhci] Reconnected recorded UVC replay camera {:04x}:{:04x} (instance={} vs_iface={} steps={})",
            vid,
            pid,
            new_id,
            vs_iface,
            steps_len,
        );
        return Ok((new_id, vid, pid, vs_iface, steps_len));
    }
    drop(slots);
    attach_uvc_replay(recording)
}

pub(crate) fn detach_uvc_replay_all() -> usize {
    let mut slots = UVC_REPLAY_DEVICES.lock();
    let n = slots.len();
    slots.clear();
    n
}

pub(super) struct XhciGenericIo<'a> {
    pub(super) ctrl: &'a mut XhciController,
    pub(super) slot_id: u8,
    pub(super) ep0_ring: &'a mut TrbRing,
    pub(super) ep0_state: &'a mut GenericEp0State,
    pub(super) interfaces: &'a mut [GenericUsbIface],
    pub(super) target_ring: &'a mut TrbRing,
    pub(super) target_dma_phys: u64,
    pub(super) target_dci: u8,
    pub(super) target_ep_addr: u8,
    pub(super) last_xfer_trb: Option<Trb>,
}

impl GenericUsbTransport for XhciGenericIo<'_> {
    fn now_nanos(&self) -> u64 {
        cpu::now_nanos()
    }

    fn pop_event(&mut self) -> Option<Result<XferEvent, ()>> {
        self.last_xfer_trb = None;
        let ev = self.ctrl.pop_event()?;
        let ty = (ev.control >> 10) & 0x3F;
        if ty == TRB_TYPE_TRANSFER_EVENT {
            self.last_xfer_trb = Some(ev);
            Some(Ok(trb_to_xfer_event(ev)))
        } else {
            self.ctrl.pass_on(ev);
            Some(Err(()))
        }
    }

    fn idle_spin(&mut self) {
        self.ctrl.pump_ncm_tx();
        core::hint::spin_loop();
    }

    fn dispatch_other_transfer(&mut self, ev: XferEvent) {
        let trb = self
            .last_xfer_trb
            .take()
            .unwrap_or_else(|| xfer_event_to_trb(ev));
        if !complete_generic_in_on_ifaces(self.slot_id, self.interfaces, trb) {
            self.ctrl.dispatch_transfer_event(trb);
        }
    }

    fn arm_in_trb(&mut self, len: usize) -> u64 {
        let trb_addr = self.target_ring.push(
            self.target_dma_phys,
            len as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2), // IOC | ISP
        );
        self.ctrl
            .ring_doorbell(self.slot_id, self.target_dci as u32);
        trb_addr
    }

    fn arm_out_trb(&mut self, data: &[u8]) -> u64 {
        if !data.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.target_dma_phys as *mut u8,
                    data.len(),
                );
            }
        }
        let trb_addr = self.target_ring.push(
            self.target_dma_phys,
            data.len() as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5), // IOC
        );
        self.ctrl
            .ring_doorbell(self.slot_id, self.target_dci as u32);
        trb_addr
    }

    fn copy_in_dma(&self, len: usize, dst: &mut Vec<u8>) {
        let keep = len.min(GENERIC_USB_DMA_BYTES);
        if keep > 0 {
            let src =
                unsafe { core::slice::from_raw_parts(self.target_dma_phys as *const u8, keep) };
            dst.extend_from_slice(src);
        }
    }

    fn stop_and_reset_ring(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        self.ctrl.stop_and_reset_ep_ring_with(
            slot_id,
            self.target_dci,
            self.target_ring,
            timeout_ms,
            &mut extra,
        )
    }

    fn reset_halted_ring(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        self.ctrl.reset_halted_ep_ring_with(
            slot_id,
            self.target_dci,
            self.target_ring,
            timeout_ms,
            &mut extra,
        )
    }

    fn clear_feature_halt(&mut self, timeout_ms: u64) -> bool {
        let slot_id = self.slot_id;
        let interfaces = &mut *self.interfaces;
        let target_ep_addr = self.target_ep_addr;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        let mut ctx = (&mut *self.ctrl, &mut *self.ep0_ring, &mut extra);
        run_ep0_control(
            self.ep0_state,
            &mut ctx,
            |(ctrl, ep0_ring, ex)| ctrl.reset_ep0_halt_with(slot_id, ep0_ring, timeout_ms, *ex),
            |(ctrl, ep0_ring, ex)| {
                ctrl.control_transfer_len_timeout_status(
                    slot_id,
                    ep0_ring,
                    make_setup(0x02, 1, 0, target_ep_addr as u16, 0),
                    None,
                    timeout_ms,
                    timeout_ms,
                    Some(GENERIC_USB_MAX_POLL_EVENTS),
                    *ex,
                )
            },
        )
        .is_ok()
    }
}

impl XhciController {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_generic_usb(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_ring: TrbRing,
        vendor_id: u16,
        product_id: u16,
        parsed: ParsedGenericUsb,
        raw_cfg: &[u8],
    ) -> ProbeOutcome {
        let mut allocated_pages = XhciDmaPageList::new();
        let Some(ep0_dma_phys) = self.alloc_generic_dma_page() else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        allocated_pages.push(ep0_dma_phys);

        let mut interfaces = Vec::with_capacity(parsed.interfaces.len());
        let mut add_flags = 1u32;
        let mut max_entries = 1u32;
        let mut ep_total = 0usize;
        for iface in parsed.interfaces {
            let mut eps = Vec::with_capacity(iface.endpoints.len());
            for ep in iface.endpoints {
                let Some(dci) = xhci_ep_dci(ep.ep_addr) else {
                    continue;
                };
                let Some(ring_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool
                        .release(allocated_pages.as_slice(), true);
                    self.disable_slot(slot_id);
                    return ProbeOutcome::Retryable;
                };
                allocated_pages.push(ring_phys);
                let Some(dma_phys) = self.alloc_generic_dma_page() else {
                    self.generic_dma_pool
                        .release(allocated_pages.as_slice(), true);
                    self.disable_slot(slot_id);
                    return ProbeOutcome::Retryable;
                };
                allocated_pages.push(dma_phys);
                add_flags |= 1u32 << dci;
                max_entries = max_entries.max(dci as u32);
                ep_total += 1;
                eps.push(Some(GenericUsbEp {
                    attrs: ep.attrs,
                    burst: ep.burst,
                    interval: ep.interval,
                    ring: TrbRing::from_zeroed_page(ring_phys),
                    dma_phys,
                    state: GenericUsbEpState::new(ep.ep_addr, dci, ep.mps),
                }));
            }
            interfaces.push(GenericUsbIface {
                iface_num: iface.iface_num,
                class: iface.class,
                subclass: iface.subclass,
                protocol: iface.protocol,
                endpoints: eps,
            });
        }
        if ep_total == 0 {
            self.generic_dma_pool
                .release(allocated_pages.as_slice(), true);
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            for iface in &interfaces {
                for ep in iface.endpoints.iter().flatten() {
                    self.write_bulk_ep_ctx(
                        in_ctx,
                        ep.state.dci,
                        ep.state.is_in(),
                        ep.state.mps,
                        ep.burst,
                        ep.ring.phys,
                    );
                }
            }
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            let stopped = self.disable_slot_confirmed(slot_id);
            self.generic_dma_pool
                .release(allocated_pages.as_slice(), stopped);
            return ProbeOutcome::Retryable;
        }

        let uvc_camera = parse_uvc_config(raw_cfg).ok();
        let instance_id = NEXT_USB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        kprintln!(
            "[xhci] Bound mediated USB {:04x}:{:04x} (instance={}) on {:02x}:{:02x}.{} port={} (slot={} speed={} ifaces={} bulk_eps={})",
            vendor_id,
            product_id,
            instance_id,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            interfaces.len(),
            ep_total,
        );
        if let Some(ref uvc) = uvc_camera {
            kprintln!(
                "[xhci] Discovered mediated UVC {} camera {:04x}:{:04x} (instance={} vc_iface={} vs_iface={} formats={})",
                uvc.version.as_str(),
                vendor_id,
                product_id,
                instance_id,
                uvc.vc_interface,
                uvc.vs_interface,
                uvc.formats.len(),
            );
        }

        let dev = GenericUsbDevice {
            instance_id,
            port: route.root_port,
            route: route.route_string,
            slot_id,
            speed: speed as u8,
            vendor_id,
            product_id,
            total_alt0_ifaces: parsed.total_interfaces,
            ep0_ring,
            ep0_dma_phys,
            ep0_state: GenericEp0State::default(),
            interfaces,
            uvc_camera,
        };
        if let Some(empty) = self.generic_usb_devices.iter_mut().find(|s| s.is_none()) {
            *empty = Some(dev);
        } else {
            self.generic_usb_devices.push(Some(dev));
        }
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    pub(super) fn generic_usb_control_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        let device_iface_count = dev.total_alt0_ifaces;
        let iface = dev
            .interfaces
            .iter()
            .find(|i| i.iface_num == iface_num)
            .ok_or(ENOENT)?;
        let mut iface_eps = [0u8; 32];
        let mut ep_count = 0usize;
        for ep in iface.endpoints.iter().flatten() {
            if ep_count < iface_eps.len() {
                iface_eps[ep_count] = ep.state.ep_addr;
                ep_count += 1;
            }
        }
        let validated = validate_usb_control_setup(
            setup,
            iface_num,
            &iface_eps[..ep_count],
            device_iface_count,
        )?;
        if validated.dir_in {
            if data_in.len() < validated.w_length {
                return Err(EINVAL);
            }
        } else if data_out.len() != validated.w_length {
            return Err(EINVAL);
        }
        let data_arg = if validated.w_length > 0 {
            Some((
                dev.ep0_dma_phys,
                validated.w_length as u16,
                validated.dir_in,
            ))
        } else {
            None
        };
        let slot_id = dev.slot_id;
        let ep0_dma_phys = dev.ep0_dma_phys;
        let ep0_ring = &mut dev.ep0_ring;
        let ep0_state = &mut dev.ep0_state;
        let interfaces = &mut dev.interfaces;
        let mut extra = |ev: Trb| complete_generic_in_on_ifaces(slot_id, interfaces, ev);
        let mut ctx = (self, ep0_ring, &mut extra);
        let got = run_ep0_control(
            ep0_state,
            &mut ctx,
            |(ctrl, ring, ex)| {
                ctrl.reset_ep0_halt_with(slot_id, ring, GENERIC_USB_CMD_TIMEOUT_MS, *ex)
            },
            |(ctrl, ring, ex)| {
                if validated.w_length > 0 {
                    if validated.dir_in {
                        unsafe {
                            core::ptr::write_bytes(ep0_dma_phys as *mut u8, 0, validated.w_length);
                        }
                    } else {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                data_out.as_ptr(),
                                ep0_dma_phys as *mut u8,
                                validated.w_length,
                            );
                        }
                    }
                }
                ctrl.control_transfer_len_timeout_status(
                    slot_id,
                    ring,
                    validated.setup_u64,
                    data_arg,
                    timeout_ms,
                    GENERIC_USB_CMD_TIMEOUT_MS,
                    Some(GENERIC_USB_MAX_POLL_EVENTS),
                    *ex,
                )
            },
        )?;
        if validated.dir_in {
            let n = got.min(validated.w_length).min(data_in.len());
            if n > 0 {
                let src = unsafe { core::slice::from_raw_parts(ep0_dma_phys as *const u8, n) };
                data_in[..n].copy_from_slice(src);
            }
            Ok(n)
        } else {
            Ok(validated.w_length)
        }
    }

    pub(super) fn with_generic_ep<R>(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        f: impl FnOnce(u8, &mut GenericUsbEpState, &mut XhciGenericIo<'_>) -> Result<R, i64>,
    ) -> Result<R, i64> {
        let iface_idx = dev
            .interfaces
            .iter()
            .position(|i| i.iface_num == iface_num)
            .ok_or(ENOENT)?;
        let ep_idx = dev.interfaces[iface_idx]
            .endpoints
            .iter()
            .position(|e| e.as_ref().is_some_and(|ep| ep.state.ep_addr == ep_addr))
            .ok_or(EACCES)?;
        let Some(mut ep) = dev.interfaces[iface_idx].endpoints[ep_idx].take() else {
            return Err(EIO);
        };
        let slot_id = dev.slot_id;
        let res = {
            let mut io = XhciGenericIo {
                ctrl: self,
                slot_id,
                ep0_ring: &mut dev.ep0_ring,
                ep0_state: &mut dev.ep0_state,
                interfaces: &mut dev.interfaces,
                target_ring: &mut ep.ring,
                target_dma_phys: ep.dma_phys,
                target_dci: ep.state.dci,
                target_ep_addr: ep.state.ep_addr,
                last_xfer_trb: None,
            };
            f(slot_id, &mut ep.state, &mut io)
        };
        dev.interfaces[iface_idx].endpoints[ep_idx] = Some(ep);
        res
    }

    pub(super) fn generic_usb_bulk_out_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        data: &[u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |slot_id, ep, io| {
            run_bulk_out(slot_id, ep, data, timeout_ms, io)
        })
    }

    pub(super) fn generic_usb_bulk_in_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
        dst: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |slot_id, ep, io| {
            run_bulk_in(slot_id, ep, dst, timeout_ms, io)
        })
    }

    pub(super) fn generic_usb_reset_ep_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
    ) -> Result<(), i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |_slot_id, ep, io| {
            run_reset_ep(ep, io)
        })
    }

    pub(super) fn generic_usb_quiesce_iface_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
    ) {
        let Some(iface_idx) = dev.interfaces.iter().position(|i| i.iface_num == iface_num) else {
            return;
        };
        let ep_count = dev.interfaces[iface_idx].endpoints.len();
        for ep_idx in 0..ep_count {
            let Some(mut ep) = dev.interfaces[iface_idx].endpoints[ep_idx].take() else {
                continue;
            };
            {
                let mut io = XhciGenericIo {
                    ctrl: self,
                    slot_id: dev.slot_id,
                    ep0_ring: &mut dev.ep0_ring,
                    ep0_state: &mut dev.ep0_state,
                    interfaces: &mut dev.interfaces,
                    target_ring: &mut ep.ring,
                    target_dma_phys: ep.dma_phys,
                    target_dci: ep.state.dci,
                    target_ep_addr: ep.state.ep_addr,
                    last_xfer_trb: None,
                };
                run_quiesce_ep(&mut ep.state, &mut io);
            }
            dev.interfaces[iface_idx].endpoints[ep_idx] = Some(ep);
        }
    }
}
