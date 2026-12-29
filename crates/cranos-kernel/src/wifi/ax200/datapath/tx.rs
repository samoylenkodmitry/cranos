use super::super::*;

impl Ax200Hw {
    fn legacy_basic_rate(&self) -> u32 {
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

    fn send_80211_frame(&mut self, frame: &[u8], flags: u32, rate_n_flags: u32) -> bool {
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

    fn next_tx_seq(&mut self) -> u16 {
        let s = self.tx_seq;
        self.tx_seq = ax200_next_tx_seq(s);
        s
    }
}
