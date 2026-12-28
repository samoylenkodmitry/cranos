use super::*;

impl Ax200Hw {
    pub(super) fn legacy_basic_rate(&self) -> u32 {
        let is_5g = self.active_freq_mhz >= 5000;
        if self.rate_n_flags_v2 {
            if is_5g {
                RATE_MCS_ANT_A_MSK | RATE_MCS_LEGACY_OFDM_MSK_V2
            } else {
                RATE_MCS_ANT_A_MSK | RATE_MCS_CCK_MSK_V2
            }
        } else if is_5g {
            RATE_MCS_ANT_A_MSK | 0x0D // 6 Mbps OFDM PLCP
        } else {
            RATE_MCS_ANT_A_MSK | RATE_MCS_CCK_MSK_V1 | 10 // 1 Mbps CCK PLCP
        }
    }

    pub(super) fn send_80211_frame(&mut self, frame: &[u8], flags: u32, rate_n_flags: u32) -> bool {
        if !self.mgmt_txq_active || frame.len() < 24 {
            return false;
        }
        // Drain completed TX slots if ring is approaching capacity.
        if !self.tx_ring.has_space(16) {
            self.poll_hw_internal();
            if !self.tx_ring.has_space(4) {
                self.tx_errors = self.tx_errors.saturating_add(1);
                return false;
            }
        }

        let fc = u16::from_le_bytes([frame[0], frame[1]]);
        let hdr_len = if (fc & 0x000C) == FC_TYPE_DATA && (fc & FC_SUBTYPE_QOS_DATA) != 0 {
            26usize
        } else {
            24usize
        };
        if frame.len() < hdr_len {
            return false;
        }
        let pad = (4 - (hdr_len & 3)) & 3;
        let payload_len = frame.len() - hdr_len;
        let prefix_len = size_of::<CmdHeader>() + size_of::<TxCmdGen2>() + hdr_len + pad;
        if prefix_len + payload_len > TX_SLOT_SIZE {
            return false;
        }

        let Ok(idx) = self.tx_ring.enqueue() else {
            self.tx_errors = self.tx_errors.saturating_add(1);
            return false;
        };
        let slot_phys = self.txq[1].slot_phys(idx);
        let mut offload_assist = tx_cmd_offld_mh_size((hdr_len / 2) as u16);
        if pad != 0 {
            offload_assist |= TX_CMD_OFFLD_PAD;
        }

        {
            let buf = self.txq[1].slot_bytes_mut(idx);
            let cmd_hdr = CmdHeader {
                code: CMD_TX,
                flags: 0,
                idx: idx as u8,
                qid: MGMT_DATA_QUEUE_ID,
            };
            // Gen2 hardware maintains the CCMP transmit PN counter and inserts the 8-byte IV
            // internally when TX_FLAGS_ENCRYPT_DIS is clear, so pn_low/pn_high stay 0.
            let tx_cmd = TxCmdGen2 {
                len: (frame.len() as u16).to_le(),
                offload_assist: offload_assist.to_le(),
                flags: flags.to_le(),
                pn_low: 0,
                pn_high: 0,
                aux_info: 0,
                rate_n_flags: rate_n_flags.to_le(),
            };
            buf[0..4].copy_from_slice(as_bytes(&cmd_hdr));
            buf[4..24].copy_from_slice(as_bytes(&tx_cmd));
            buf[24..24 + hdr_len].copy_from_slice(&frame[..hdr_len]);
            if pad > 0 {
                buf[24 + hdr_len..prefix_len].fill(0);
            }
            if payload_len > 0 {
                buf[prefix_len..prefix_len + payload_len].copy_from_slice(&frame[hdr_len..]);
            }
        }

        let desc = self.txq[1].desc_mut(idx);
        *desc = unsafe { core::mem::zeroed() };
        desc.tbs[0] = TfhTb {
            tb_len: (FIRST_TB_SIZE as u16).to_le(),
            addr: slot_phys.to_le(),
        };
        desc.tbs[1] = TfhTb {
            tb_len: ((prefix_len - FIRST_TB_SIZE) as u16).to_le(),
            addr: (slot_phys + FIRST_TB_SIZE as u64).to_le(),
        };
        let num_tbs: u16 = if payload_len > 0 {
            desc.tbs[2] = TfhTb {
                tb_len: (payload_len as u16).to_le(),
                addr: (slot_phys + prefix_len as u64).to_le(),
            };
            3
        } else {
            2
        };
        desc.num_tbs = num_tbs.to_le();

        self.txq[1].update_byte_cnt(idx, frame.len() as u16, num_tbs);
        fence(Ordering::SeqCst);

        let wrptr = ((MGMT_DATA_QUEUE_ID as u32) << 16) | (self.tx_ring.cur() as u32);
        w32(self.mmio, HBUS_TARG_WRPTR, wrptr);
        self.tx_packets = self.tx_packets.saturating_add(1);
        true
    }

    pub fn send_mgmt(&mut self, frame: &[u8]) -> Result<(), String> {
        let rate = self.legacy_basic_rate();
        if self.send_80211_frame(frame, TX_FLAGS_CMD_RATE | TX_FLAGS_ENCRYPT_DIS, rate) {
            Ok(())
        } else {
            Err(String::from("AX200 management frame transmit failed"))
        }
    }

    pub fn send_eapol(
        &mut self,
        dst_mac: [u8; 6],
        payload: &[u8],
        protected: bool,
    ) -> Result<(), String> {
        if protected && !self.ccmp_replay.is_ptk_installed() {
            return Err(String::from("AX200 refused protected EAPOL TX without PTK"));
        }
        let seq = self.next_tx_seq();
        let mut scratch = core::mem::take(&mut self.tx_frame_scratch);
        if scratch.len() < TX_SLOT_SIZE {
            scratch.resize(TX_SLOT_SIZE, 0);
        }
        let enc_len = encap_eapol_to_80211_into(
            self.active_bssid,
            dst_mac,
            self.mac,
            payload,
            seq,
            protected,
            &mut scratch,
        );
        let res = if let Some(frame_len) = enc_len {
            let rate = self.legacy_basic_rate();
            let mut flags = TX_FLAGS_HIGH_PRI | TX_FLAGS_CMD_RATE;
            if !protected {
                flags |= TX_FLAGS_ENCRYPT_DIS;
            }
            if self.send_80211_frame(&scratch[..frame_len], flags, rate) {
                Ok(())
            } else {
                Err(String::from("AX200 EAPOL frame transmit failed"))
            }
        } else {
            Err(String::from("AX200 EAPOL 802.11 encapsulation failed"))
        };
        self.tx_frame_scratch = scratch;
        res
    }

    pub fn send_eth_frame(&mut self, eth_frame: &[u8], protected: bool) -> bool {
        if !self.associated {
            return false;
        }
        if protected && !self.ccmp_replay.is_ptk_installed() {
            return false;
        }
        let seq = self.next_tx_seq();
        let qos_tid = self.link_config.qos.then_some(0u8);
        let mut scratch = core::mem::take(&mut self.tx_frame_scratch);
        if scratch.len() < TX_SLOT_SIZE {
            scratch.resize(TX_SLOT_SIZE, 0);
        }
        let sent = if let Some(frame_len) = encap_eth_to_80211_into(
            self.active_bssid,
            eth_frame,
            seq,
            qos_tid,
            protected,
            &mut scratch,
        ) {
            let flags = if protected { 0 } else { TX_FLAGS_ENCRYPT_DIS };
            self.send_80211_frame(&scratch[..frame_len], flags, 0)
        } else {
            false
        };
        self.tx_frame_scratch = scratch;
        sent
    }

    pub(super) fn next_tx_seq(&mut self) -> u16 {
        let s = self.tx_seq;
        self.tx_seq = ax200_next_tx_seq(s);
        s
    }

    // ========================================================================
    // Hardware Polling, RX Ring Processing & Hardware CCMP Decrypt
    // ========================================================================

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

    pub(super) fn poll_hw_internal(&mut self) {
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

    pub(super) fn process_rx_buffer(&mut self, slot: usize) {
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

    pub(super) fn dispatch_rx_packet(
        &mut self,
        raw_qid: u8,
        idx: u8,
        flags: u8,
        code: u8,
        payload: &[u8],
    ) {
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

    pub(super) fn handle_tlc_update_notif(&mut self, payload: &[u8]) {
        if payload.len() < size_of::<TlcUpdateNotif>() {
            return;
        }
        let notif = unsafe { core::ptr::read_unaligned(payload.as_ptr() as *const TlcUpdateNotif) };
        if notif.sta_id != AP_STA_ID || (u32::from_le(notif.flags) & TLC_NOTIF_FLAG_RATE) == 0 {
            return;
        }
        let notif_ver = self.lookup_notif_ver(DATA_PATH_GROUP, DP_TLC_MNG_UPDATE_NOTIF);
        let is_v2 = notif_ver != FW_CMD_VER_UNKNOWN && notif_ver >= 3;
        if let Some(mbps) = decode_iwl_rate_mbps(u32::from_le(notif.rate), is_v2) {
            self.link_speed_mbps = mbps;
        }
    }

    pub(super) fn handle_tx_resp(&mut self, payload: &[u8]) {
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

    pub(super) fn handle_rx_mpdu(&mut self, payload: &[u8]) {
        let desc_len = size_of::<RxMpduDescV1>();
        if payload.len() < desc_len + 24 {
            return;
        }
        let desc = unsafe { core::ptr::read_unaligned(payload.as_ptr() as *const RxMpduDescV1) };
        let status = u32::from_le(desc.status);
        if (status & RX_MPDU_STATUS_CRC_OK) == 0 || (status & RX_MPDU_STATUS_OVERRUN_OK) == 0 {
            return;
        }
        let mpdu_len = u16::from_le(desc.mpdu_len) as usize;
        if mpdu_len < 24 || desc_len + mpdu_len > payload.len() {
            return;
        }

        let raw_mpdu = &payload[desc_len..desc_len + mpdu_len];
        let is_amsdu = (desc.mac_flags2 & RX_MPDU_MFLG2_AMSDU) != 0;
        let amsdu_subframe = is_amsdu.then_some(desc.amsdu_info & RX_MPDU_AMSDU_SUBFRAME_IDX_MASK);
        let Some(plan) = inspect_ax200_rx_mpdu(
            raw_mpdu,
            Ax200RxMpduFlags {
                has_hw_pad: (desc.mac_flags2 & RX_MPDU_MFLG2_PAD) != 0,
                sec_ccm_enc: (status & RX_MPDU_STATUS_SEC_ENC_MSK) == RX_MPDU_STATUS_SEC_CCM_ENC,
                dec_and_mic_ok: (status & (RX_MPDU_STATUS_DEC_DONE | RX_MPDU_STATUS_MIC_OK))
                    == (RX_MPDU_STATUS_DEC_DONE | RX_MPDU_STATUS_MIC_OK),
                is_amsdu,
                non_qos_tid: NON_QOS_TID,
            },
        ) else {
            return;
        };

        if plan.ftype == FC_TYPE_MGMT {
            if self.deferred_events.len() >= MAX_DEFERRED_EVENTS {
                return;
            }
            let rssi_dbm = ax200_rx_rssi_dbm(desc.energy_a, desc.energy_b);
            let freq_mhz = channel_to_freq_mhz(desc.channel).unwrap_or(self.active_freq_mhz);
            let exact_len =
                ax200_normalized_mpdu_len(raw_mpdu.len(), plan.hdr_len, plan.pad_pos, false);
            let mut mpdu = Vec::with_capacity(exact_len);
            copy_normalized_ax200_mpdu_into(raw_mpdu, plan, false, &mut mpdu);
            if plan.subtype == FC_SUBTYPE_BEACON || plan.subtype == FC_SUBTYPE_PROBE_RESP {
                self.push_event(WifiRxEvent::BeaconOrProbe {
                    frame: mpdu,
                    freq_mhz,
                    rssi_dbm,
                });
            } else {
                self.push_event(WifiRxEvent::Mgmt { frame: mpdu });
            }
            return;
        }

        // Ignore Null Data frames before any copy or allocation.
        if plan.is_null_data {
            return;
        }

        // Verify hardware CCMP-128 decryption and enforce per-key-ID, per-TID 48-bit PN replay
        // protection (allowing repeated PN strictly for verified A-MSDU continuations).
        let was_protected = plan.was_protected;
        match plan.ccmp {
            Ax200CcmpCheck::Unprotected => {
                self.ccmp_replay.break_amsdu_chain();
            }
            Ax200CcmpCheck::Error => {
                self.ccmp_replay.break_amsdu_chain();
                self.rx_ccmp_errors = self.rx_ccmp_errors.saturating_add(1);
                return;
            }
            Ax200CcmpCheck::Valid(meta) => {
                match self.ccmp_replay.check_and_advance(
                    meta.is_mcast,
                    meta.kid,
                    meta.tid,
                    meta.pn,
                    meta.seq_num,
                    amsdu_subframe,
                ) {
                    Ok(()) => {}
                    Err(CcmpReplayError::UninstalledKey) => {
                        self.rx_ccmp_errors = self.rx_ccmp_errors.saturating_add(1);
                        return;
                    }
                    Err(CcmpReplayError::Replay) => {
                        self.rx_replays = self.rx_replays.saturating_add(1);
                        if let Some((last_pn, last_seq)) =
                            self.ccmp_replay
                                .last_accepted(meta.is_mcast, meta.kid, meta.tid)
                        {
                            if meta.is_retry && meta.pn == last_pn && meta.seq_num == last_seq {
                                self.rx_duplicates = self.rx_duplicates.saturating_add(1);
                            } else if meta.pn < last_pn {
                                self.rx_replays_ooo = self.rx_replays_ooo.saturating_add(1);
                            }
                        }
                        return;
                    }
                }
            }
        }

        if ax200_mpdu_needs_normalization(plan.pad_pos, was_protected, plan.clear_amsdu_qos_bit) {
            let mut mpdu = core::mem::take(&mut self.rx_mpdu_scratch);
            copy_normalized_ax200_mpdu_into(raw_mpdu, plan, was_protected, &mut mpdu);
            self.dispatch_decap_data_mpdu(&mpdu, was_protected);
            self.rx_mpdu_scratch = mpdu;
        } else {
            self.dispatch_decap_data_mpdu(raw_mpdu, was_protected);
        }
    }

    pub(super) fn dispatch_decap_data_mpdu(&mut self, mpdu: &[u8], was_protected: bool) {
        for_each_decap_80211_eth(mpdu, |dst_mac, src_mac, type_and_payload| {
            let Some(eth_type) = ax200_rx_eth_type(type_and_payload) else {
                return;
            };
            if eth_type == ETH_TYPE_EAPOL {
                if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
                    self.push_event(WifiRxEvent::Eapol {
                        src_mac,
                        payload: type_and_payload[2..].to_vec(),
                        was_protected,
                    });
                }
            } else {
                self.rx_packets = self.rx_packets.saturating_add(1);
                if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
                    let mut frame = Vec::with_capacity(12 + type_and_payload.len());
                    ax200_build_eth_frame_into(dst_mac, src_mac, type_and_payload, &mut frame);
                    self.push_event(WifiRxEvent::EthData {
                        frame,
                        was_protected,
                    });
                }
            }
        });
    }

    // ========================================================================
    // Clean DMA Teardown for Reboot / Halt
    // ========================================================================

    pub fn shutdown_dma(&mut self) {
        let view = self.irq_reg_view(false);
        self.irq.on_suspend(&view);
        w32(self.mmio, CSR_INT_MASK, 0);
        w32(self.mmio, CSR_INT, !0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);

        if self.nic_lock() {
            self.write_prph_unlocked(RFH_RXF_DMA_CFG, 0);
            for _ in 0..1000 {
                if (self.read_prph_unlocked(RFH_GEN_STATUS) & RFH_RXF_DMA_IDLE) != 0 {
                    break;
                }
                cpu::busy_wait_us(10);
            }
            self.nic_unlock();
        }

        clr_bits(
            self.mmio,
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
        );
        self.nic_locks = 0;

        set_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_PREPARE | CSR_HW_IF_CONFIG_REG_ENABLE_PME,
        );
        cpu::busy_wait_us(1000);
        clr_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        cpu::busy_wait_us(5000);
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_STOP_MASTER);
        let _ = self.poll_bit(
            CSR_RESET,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            2000,
        );
        clr_bits(self.mmio, CSR_GP_CNTRL, CSR_GP_CNTRL_REG_FLAG_INIT_DONE);
        self.sw_reset();
        w32(self.mmio, CSR_INT_MASK, 0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);
        pci::pci_disable_bus_master(self.pci_bus, self.pci_dev, self.pci_func);
        self.rx_ring.reset_empty();
        self.cmd_ring.reset();
        self.tx_ring.reset();
        self.rfh_primed = false;
        self.alive_ok = false;
        self.init_complete = false;
        let reset_view = self.irq_reg_view(false);
        self.irq.on_reset(&reset_view);
    }
}
