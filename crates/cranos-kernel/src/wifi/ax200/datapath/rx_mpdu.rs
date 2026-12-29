use super::super::*;

impl Ax200Hw {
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

    fn dispatch_decap_data_mpdu(&mut self, mpdu: &[u8], was_protected: bool) {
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
}
