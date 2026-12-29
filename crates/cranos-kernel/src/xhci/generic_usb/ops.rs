use cranos_runtime::driver_sdk::validate_usb_control_setup;
use cranos_runtime::usb_generic::{
    GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_MAX_POLL_EVENTS, GenericUsbEpState, run_bulk_in,
    run_bulk_out, run_ep0_control, run_quiesce_ep, run_reset_ep,
};
use cranos_runtime::worker::{EACCES, EINVAL, EIO, ENOENT};

use super::super::trb::Trb;
use super::super::types::*;
use super::transport::XhciGenericIo;

impl XhciController {
    pub(in crate::xhci) fn generic_usb_control_op(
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

    fn with_generic_ep<R>(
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

    pub(in crate::xhci) fn generic_usb_bulk_out_op(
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

    pub(in crate::xhci) fn generic_usb_bulk_in_op(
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

    pub(in crate::xhci) fn generic_usb_reset_ep_op(
        &mut self,
        dev: &mut GenericUsbDevice,
        iface_num: u8,
        ep_addr: u8,
    ) -> Result<(), i64> {
        self.with_generic_ep(dev, iface_num, ep_addr, |_slot_id, ep, io| {
            run_reset_ep(ep, io)
        })
    }

    pub(in crate::xhci) fn generic_usb_quiesce_iface_op(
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
