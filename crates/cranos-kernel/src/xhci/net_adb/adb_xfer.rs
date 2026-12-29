use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_xhci_adb_err_into;

use crate::cpu;

use super::super::types::*;

impl XhciController {
    fn clear_adb_ep_halt(&mut self, adb: &mut AdbDevice, is_in: bool) {
        let (dci, ep_addr) = if is_in {
            adb.in_pending = false;
            adb.in_halted = false;
            (adb.in_dci, adb.in_ep)
        } else {
            (adb.out_dci, adb.out_ep)
        };
        let ring = if is_in {
            &mut adb.in_ring
        } else {
            &mut adb.out_ring
        };
        if let Some(ref mut ep0) = adb.ep0_ring {
            self.clear_ep_halt(adb.slot_id, ep0, dci, ep_addr, ring);
        } else if let Some(mut ncm) = self.ncm_device.take() {
            if ncm.slot_id == adb.slot_id {
                self.clear_ep_halt(adb.slot_id, &mut ncm.ep0_ring, dci, ep_addr, ring);
            }
            self.ncm_device = Some(ncm);
        } else {
            let ep_ctrl = ((dci as u32) << 16) | ((adb.slot_id as u32) << 24);
            let _ = self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl);
            let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
            let _ = self.send_command(deq, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
        }
    }

    fn adb_arm_in(&mut self, adb: &mut AdbDevice) {
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if !adb.in_pending {
            adb.in_ring.push(
                adb.in_dma_phys,
                ADB_IN_XFER_BYTES,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2), // IOC | ISP
            );
            adb.in_pending = true;
            self.ring_doorbell(adb.slot_id, adb.in_dci as u32);
        }
    }

    pub(in super::super) fn adb_bulk_in_once(
        &mut self,
        adb: &mut AdbDevice,
        dst: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, String> {
        if dst.is_empty() {
            return Ok(0);
        }
        let buffered = adb.take_buffered(dst);
        if buffered > 0 {
            return Ok(buffered);
        }
        if adb.in_zlp_seen {
            adb.in_zlp_seen = false;
            return Ok(0);
        }
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if adb.in_last_err != 0 {
            let cc = core::mem::take(&mut adb.in_last_err);
            let mut msg = String::with_capacity(48);
            write_xhci_adb_err_into(true, cc, &mut msg);
            return Err(msg);
        }
        self.adb_arm_in(adb);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        if adb.in_halted {
                            self.clear_adb_ep_halt(adb, true);
                        }
                        if adb.in_last_err != 0 {
                            let cc = core::mem::take(&mut adb.in_last_err);
                            let mut msg = String::with_capacity(48);
                            write_xhci_adb_err_into(true, cc, &mut msg);
                            return Err(msg);
                        }
                        let got = adb.take_buffered(dst);
                        if got > 0 {
                            return Ok(got);
                        }
                        if adb.in_zlp_seen {
                            adb.in_zlp_seen = false;
                            return Ok(0);
                        }
                        // Stopped transfer event (cc 26..=28): re-arm immediately.
                        self.adb_arm_in(adb);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else {
                    self.pass_on(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        // Leave the Bulk IN TRB armed so late packets arrive without STOP_EP disruption.
        Err(String::from("USB ADB IN timed out"))
    }

    pub(in super::super) fn adb_bulk_out_chunk(
        &mut self,
        adb: &mut AdbDevice,
        chunk: &[u8],
        timeout_ms: u64,
    ) -> Result<(), String> {
        let len = chunk.len();
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), adb.out_dma_phys as *mut u8, len);
            }
        }
        let _ = adb.out_ring.push(
            adb.out_dma_phys,
            len as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5), // IOC
        );
        self.ring_doorbell(adb.slot_id, adb.out_dci as u32);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.out_dci {
                        let cc = (ev.status >> 24) & 0xFF;
                        if cc == 1 || cc == 13 {
                            return Ok(());
                        }
                        if cc == 6 {
                            self.clear_adb_ep_halt(adb, false);
                        } else if matches!(cc, 3 | 4) {
                            self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
                        }
                        let mut msg = String::with_capacity(48);
                        write_xhci_adb_err_into(false, cc, &mut msg);
                        return Err(msg);
                    }
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else {
                    self.pass_on(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
        Err(String::from("USB ADB OUT timed out"))
    }
}
