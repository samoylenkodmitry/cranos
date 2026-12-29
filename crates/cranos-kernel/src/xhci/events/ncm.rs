use crate::kprintln;

use super::super::types::{
    NCM_RX_SLOTS, NCM_SLOT_BYTES, NCM_TX_SLOTS, TRB_TYPE_NORMAL, XhciController,
};

impl XhciController {
    pub(super) fn dispatch_ncm_transfer(
        &mut self,
        slot_id: u8,
        dci: u8,
        cc: u32,
        residual: usize,
    ) -> bool {
        let mut ncm_requeue: Option<(u8, u8)> = None;
        if let Some(ncm) = self.ncm_device.as_mut()
            && ncm.slot_id == slot_id
        {
            if dci == ncm.in_dci {
                if ncm.in_halted {
                    return true;
                }
                let cur_buf = ncm.rx_buf_phys + (ncm.rx_head as u64) * NCM_SLOT_BYTES as u64;
                ncm.rx_head = (ncm.rx_head + 1) % NCM_RX_SLOTS;
                if cc == 1 || cc == 13 {
                    let got_len = (ncm.in_ntb_size as usize).saturating_sub(residual);
                    if got_len > 0 {
                        let data =
                            unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
                        if cranos_runtime::usb_ncm::decode_ntb16(
                            data,
                            crate::net::usb::push_from_usb,
                        )
                        .is_err()
                        {
                            crate::net::usb::note_rx_error();
                        }
                    }
                } else if !matches!(cc, 26..=28) {
                    ncm.rx_errors = ncm.rx_errors.saturating_add(1);
                    if ncm.rx_errors <= 8 {
                        kprintln!(
                            "[xhci] NCM RX port={} slot={} dci={} err cc={}",
                            ncm.port,
                            ncm.slot_id,
                            ncm.in_dci,
                            cc
                        );
                    }
                    if matches!(cc, 3 | 4 | 6) {
                        ncm.in_halted = true;
                        return true;
                    }
                }
                let next_buf = ncm.rx_buf_phys + (ncm.rx_tail as u64) * NCM_SLOT_BYTES as u64;
                ncm.rx_tail = (ncm.rx_tail + 1) % NCM_RX_SLOTS;
                ncm.in_ring.push(
                    next_buf,
                    ncm.in_ntb_size,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
                ncm_requeue = Some((ncm.slot_id, ncm.in_dci));
            } else if dci == ncm.out_dci {
                ncm.tx_in_flight = ncm.tx_in_flight.saturating_sub(1);
                if cc != 1 && cc != 13 && !matches!(cc, 26..=28) {
                    ncm.tx_errors = ncm.tx_errors.saturating_add(1);
                    if ncm.tx_errors <= 8 {
                        kprintln!(
                            "[xhci] NCM TX port={} slot={} dci={} err cc={}",
                            ncm.port,
                            ncm.slot_id,
                            ncm.out_dci,
                            cc
                        );
                    }
                    if matches!(cc, 3 | 4 | 6) {
                        ncm.out_halted = true;
                    }
                }
            }
        }
        if let Some((s, d)) = ncm_requeue {
            self.ring_doorbell(s, d as u32);
            return true;
        }
        false
    }

    pub(in crate::xhci) fn recover_halted_ncm(&mut self) {
        let needs_recovery = self
            .ncm_device
            .as_ref()
            .is_some_and(|d| d.in_halted || d.out_halted);
        if !needs_recovery {
            return;
        }
        let Some(mut ncm) = self.ncm_device.take() else {
            return;
        };
        let mut ring_in = false;
        if ncm.in_halted {
            self.clear_ep_halt(
                ncm.slot_id,
                &mut ncm.ep0_ring,
                ncm.in_dci,
                ncm.in_ep,
                &mut ncm.in_ring,
            );
            ncm.in_halted = false;
            ncm.rx_head = 0;
            ncm.rx_tail = 0;
            for slot_idx in 0..NCM_RX_SLOTS {
                let slot_buf = ncm.rx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
                ncm.in_ring.push(
                    slot_buf,
                    ncm.in_ntb_size,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
            }
            ring_in = true;
        }
        if ncm.out_halted {
            self.clear_ep_halt(
                ncm.slot_id,
                &mut ncm.ep0_ring,
                ncm.out_dci,
                ncm.out_ep,
                &mut ncm.out_ring,
            );
            ncm.out_halted = false;
            ncm.tx_tail = 0;
            ncm.tx_in_flight = 0;
        }
        let (slot_id, in_dci) = (ncm.slot_id, ncm.in_dci);
        self.ncm_device = Some(ncm);
        if ring_in {
            self.ring_doorbell(slot_id, in_dci as u32);
        }
    }

    pub(in crate::xhci) fn pump_ncm_tx(&mut self) {
        let mut ring_info: Option<(u8, u8)> = None;
        if let Some(ncm) = self.ncm_device.as_mut() {
            while !ncm.out_halted && ncm.tx_in_flight < NCM_TX_SLOTS {
                let slot_idx = ncm.tx_tail;
                let slot_phys = ncm.tx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
                let slot_slice = unsafe {
                    core::slice::from_raw_parts_mut(slot_phys as *mut u8, NCM_SLOT_BYTES)
                };
                let Some(block_len) = crate::net::usb::encode_next_ntb16(
                    ncm.tx_seq,
                    &ncm.params,
                    ncm.out_mps,
                    slot_slice,
                ) else {
                    break;
                };
                ncm.tx_seq = ncm.tx_seq.wrapping_add(1);
                ncm.out_ring.push(
                    slot_phys,
                    block_len as u32,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5),
                );
                ncm.tx_tail = (slot_idx + 1) % NCM_TX_SLOTS;
                ncm.tx_in_flight += 1;
                ring_info = Some((ncm.slot_id, ncm.out_dci));
            }
        }
        if let Some((slot_id, out_dci)) = ring_info {
            self.ring_doorbell(slot_id, out_dci as u32);
        }
    }
}
