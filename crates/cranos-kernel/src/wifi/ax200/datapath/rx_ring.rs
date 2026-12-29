use super::super::*;

impl Ax200Hw {
    pub fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>) {
        self.poll_hw_internal();
        while let Some(ev) = self.deferred_events.pop_front() {
            out.push(ev);
        }
    }

    pub(super) fn push_event(&mut self, ev: WifiRxEvent) {
        if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
            self.deferred_events.push_back(ev);
        }
    }

    pub(in crate::wifi::ax200) fn poll_hw_internal(&mut self) {
        let csr_int = r32(self.mmio, CSR_INT);
        if ax200_csr_int_valid(csr_int) {
            w32(self.mmio, CSR_INT, csr_int);
            if (csr_int & CSR_INT_BIT_ALIVE) != 0 {
                self.prime_rx_ring_after_alive();
            }
            if (csr_int & (CSR_INT_BIT_HW_ERR | CSR_INT_BIT_SW_ERR)) != 0 {
                kprintln!(
                    "[wifi] AX200 firmware error interrupt csr_int={:#x}",
                    csr_int
                );
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 firmware error interrupt csr_int=",
                    csr_int,
                    &mut msg,
                );
                self.push_event(WifiRxEvent::HwError(msg));
            }
            if (csr_int & CSR_INT_BIT_RF_KILL) != 0 {
                let blocked =
                    (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0;
                let view = self.irq_reg_view(false);
                self.irq.on_rfkill_changed(blocked, &view);
            }
        }
        let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
        if fh_int != 0 && fh_int != 0xFFFF_FFFF {
            w32(self.mmio, CSR_FH_INT_STATUS, fh_int);
        }

        if !self.rfh_primed {
            return;
        }

        let closed_rb = unsafe {
            let stat = &*(self.rx_stat_phys as *const RbStatus);
            u16::from_le(core::ptr::read_volatile(core::ptr::addr_of!(
                stat.closed_rb_num
            )))
        };
        // Acquire fence AFTER observing producer closed_rb_num and BEFORE reading used_desc
        // descriptors or RX buffer payloads written by RFH DMA.
        fence(Ordering::Acquire);

        let hw_idx = ((closed_rb & 0x0FFF) as usize) & (RX_RING_COUNT - 1);
        if self.rx_ring.used_cur() == hw_idx {
            return;
        }

        let used_base = self.rx_used_desc_phys as *const u32;
        let free_base = self.rx_free_desc_phys as *mut u64;
        let rx_bufs_phys = self.rx_bufs_phys;
        while let Some(rbid) = self.rx_ring.pop_used(hw_idx, |used_slot| unsafe {
            u32::from_le(used_base.add(used_slot).read_volatile())
        }) {
            self.process_rx_buffer(rbid);
            self.rx_ring.stage_repost(rbid, |free_slot, id| {
                Self::write_rx_free_desc(free_base, rx_bufs_phys, free_slot, id);
            });
        }

        self.rx_ring.publish_pending(|trg| {
            fence(Ordering::SeqCst);
            w32(self.mmio, RFH_Q0_FRBDCB_WIDX_TRG, trg);
        });
    }

    fn process_rx_buffer(&mut self, slot: usize) {
        let buf_phys = self.rx_buf_phys(slot);
        let mut payload = core::mem::take(&mut self.rx_pkt_scratch);
        if payload.len() < RX_BUF_SIZE {
            payload.resize(RX_BUF_SIZE, 0);
        }
        let mut offset = 0usize;
        while offset + 8 <= RX_BUF_SIZE {
            let (len_n_flags, code, flags, idx, qid) = unsafe {
                let p = (buf_phys as usize + offset) as *const u8;
                let lnf = u32::from_le((p as *const u32).read_volatile());
                let code = p.add(4).read_volatile();
                let flags = p.add(5).read_volatile();
                let idx = p.add(6).read_volatile();
                let qid = p.add(7).read_volatile();
                (lnf, code, flags, idx, qid)
            };

            if ((qid & !0x80) == 0 && idx == 0 && code == 0 && flags == 0)
                || len_n_flags == FH_RSCSR_FRAME_INVALID
            {
                break;
            }

            let pkt_len = (len_n_flags & FH_RSCSR_FRAME_SIZE_MSK) as usize;
            let total_len = 4 + pkt_len;
            if total_len < 8 || offset + total_len > RX_BUF_SIZE {
                break;
            }

            let payload_len = total_len - 8;
            if payload_len > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (buf_phys as usize + offset + 8) as *const u8,
                        payload.as_mut_ptr(),
                        payload_len,
                    );
                }
            }

            self.dispatch_rx_packet(qid, idx, flags, code, &payload[..payload_len]);

            let step = (total_len + (FH_RSCSR_FRAME_ALIGN - 1)) & !(FH_RSCSR_FRAME_ALIGN - 1);
            offset = offset.saturating_add(step);
        }
        self.rx_pkt_scratch = payload;
    }

    fn dispatch_rx_packet(&mut self, raw_qid: u8, idx: u8, flags: u8, code: u8, payload: &[u8]) {
        let is_unsolicited = (raw_qid & 0x80) != 0;
        let qid = raw_qid & !0x80;
        let group = flags & !CMD_FAILED_MSK;

        // Validate and reclaim Q0 host command completions strictly against live/quarantined slots.
        if !is_unsolicited && qid == CMD_QUEUE_ID {
            let wire_group = if group == LEGACY_GROUP {
                LONG_GROUP
            } else {
                group
            };
            match self.cmd_ring.complete(idx as usize, wire_group, code) {
                CmdComplete::Matched { sync } => {
                    self.txq[0].clear_desc(idx as usize);
                    if sync
                        && let Some((exp_group, exp_code, exp_idx)) = self.pending_cmd
                        && idx == exp_idx
                        && code == exp_code
                        && wire_group == exp_group
                    {
                        let failed = (flags & CMD_FAILED_MSK) != 0;
                        self.cmd_reply_scratch.clear();
                        self.cmd_reply_scratch.extend_from_slice(payload);
                        self.pending_cmd_failed = Some(failed);
                    }
                }
                CmdComplete::ReleasedQuarantined => {
                    self.txq[0].clear_desc(idx as usize);
                }
                CmdComplete::Unexpected => {}
            }
            return;
        }

        match (group, code) {
            (LEGACY_GROUP | LONG_GROUP, CMD_ALIVE) if is_unsolicited => {
                if payload.len() >= 2 {
                    let status = u16::from_le_bytes([payload[0], payload[1]]);
                    if status == ALIVE_STATUS_OK {
                        self.alive_ok = true;
                    } else {
                        kprintln!("[wifi] AX200 ALIVE reported bad status {:#x}", status);
                    }
                }
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_INIT_COMPLETE_NOTIF) if is_unsolicited => {
                self.init_complete = true;
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_SCAN_COMPLETE_UMAC | CMD_SCAN_ITER_COMPLETE_UMAC)
                if is_unsolicited =>
            {
                self.fw_scan_active = false;
                self.push_event(WifiRxEvent::ScanComplete);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_MISSED_BEACONS_NOTIF)
            | (MAC_CONF_GROUP, MAC_MISSED_BEACONS_NOTIF)
                if is_unsolicited =>
            {
                // Missed beacons notification: check consecutive missed count (>= 7 -> beacon loss).
                if payload.len() >= 12 {
                    let missed =
                        u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
                    if missed >= 7 {
                        self.push_event(WifiRxEvent::BeaconLoss);
                    }
                }
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_TX) if qid == MGMT_DATA_QUEUE_ID => {
                self.handle_tx_resp(payload);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_REPLY_RX_MPDU) if is_unsolicited => {
                self.handle_rx_mpdu(payload);
            }
            (DATA_PATH_GROUP, DP_TLC_MNG_UPDATE_NOTIF) if is_unsolicited => {
                self.handle_tlc_update_notif(payload);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_REPLY_ERROR) => {
                kprintln!("[wifi] AX200 firmware REPLY_ERROR (len={})", payload.len());
            }
            _ => {}
        }
    }

    fn handle_tx_resp(&mut self, payload: &[u8]) {
        if payload.len() < 48 {
            return;
        }
        let frame_count = payload[0];
        if frame_count != 1 {
            return;
        }
        let status = u16::from_le_bytes([payload[40], payload[41]]) & TX_STATUS_MSK;
        if status != TX_STATUS_SUCCESS && status != TX_STATUS_DIRECT_DONE {
            self.tx_errors = self.tx_errors.saturating_add(1);
        }
        let raw_ssn = u32::from_le_bytes([payload[44], payload[45], payload[46], payload[47]]);
        let txq1 = &mut self.txq[1];
        let _ = self.tx_ring.complete_to_ssn(raw_ssn, |slot| {
            txq1.clear_desc(slot);
            txq1.update_byte_cnt(slot, 0, 0);
        });
    }
}
