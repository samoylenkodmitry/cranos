use super::*;

impl Ax200Hw {
    pub fn abort_scan_if_active(&mut self) {
        if !self.fw_scan_active {
            return;
        }
        let abort = [0u8; 4];
        let _ = self.send_cmd_sync(LONG_GROUP, CMD_SCAN_ABORT_UMAC, 0, &abort);
        let start = cpu::now_nanos();
        let limit = SCAN_ABORT_TIMEOUT_MS * 1_000_000;
        while self.fw_scan_active && cpu::now_nanos().saturating_sub(start) < limit {
            self.poll_hw_internal();
            cpu::busy_wait_us(200);
        }
        self.fw_scan_active = false;
    }

    pub fn start_scan(&mut self, channels: &[u8]) -> Result<(), String> {
        // Never overlap firmware UMAC scans; cleanly abort any stale/timed-out scan first.
        self.abort_scan_if_active();

        let mut cmd = unsafe { core::mem::zeroed::<ScanReqUmacV14>() };
        cmd.uid = 0;
        cmd.ooc_priority = SCAN_PRIORITY_EXT_6.to_le();

        let bgscan = self.associated;
        let gen_flags = UMAC_SCAN_GEN_V2_PASS_ALL
            | UMAC_SCAN_GEN_V2_NTFY_ITER_COMPLETE
            | UMAC_SCAN_GEN_V2_ADAPTIVE_DWELL
            | UMAC_SCAN_GEN_V2_FORCE_PASSIVE;
        cmd.general_params.flags = gen_flags.to_le();
        cmd.general_params.scan_start_mac_id = 0;
        cmd.general_params.active_dwell = [10, 10];
        cmd.general_params.passive_dwell = [120, 120];
        cmd.general_params.adwell_default_2g = 2;
        cmd.general_params.adwell_default_5g = 8;
        cmd.general_params.adwell_default_social_chn = 10;
        cmd.general_params.adwell_max_budget = if bgscan { 100u16 } else { 300u16 }.to_le();
        cmd.general_params.scan_priority = SCAN_PRIORITY_EXT_6.to_le();
        if bgscan {
            cmd.general_params.max_out_of_time = [120u32.to_le(), 120u32.to_le()];
            cmd.general_params.suspend_time = [120u32.to_le(), 120u32.to_le()];
        }

        cmd.periodic_params.schedule[0].interval = 0;
        cmd.periodic_params.schedule[0].iter_count = 1;

        self.fill_probe_req(&mut cmd.probe_params.preq);

        cmd.channel_params.flags = SCAN_CHANNEL_FLAG_ENABLE_CHAN_ORDER;
        cmd.channel_params.n_aps_override = [10, 2];
        let ext_chan = self.has_api(API_SCAN_EXT_CHAN_VER);
        let max_ch = (self.n_scan_channels as usize).min(67);
        let mut count = 0usize;
        for &ch in channels {
            if count >= max_ch {
                break;
            }
            let Some(freq) = channel_to_freq_mhz(ch) else {
                continue;
            };
            let band = if freq < 5000 { PHY_BAND_24 } else { PHY_BAND_5 };
            let entry = &mut cmd.channel_params.channel_config[count];
            // Passive scan dwell covers DFS channels (e.g., 5 GHz UNII-2e ch 100).
            entry.flags = 0;
            entry.channel_num = ch;
            if ext_chan {
                entry.band = band;
                entry.iter_count = 1;
                entry.iter_interval = 0;
            } else {
                entry.band = 1; // v1 layout puts iter_count in byte 5
                entry.iter_count = 0;
                entry.iter_interval = 0;
            }
            count += 1;
        }
        cmd.channel_params.count = count as u8;

        self.send_cmd_sync(LONG_GROUP, CMD_SCAN_REQ_UMAC, 0, as_bytes(&cmd))?;
        self.fw_scan_active = true;
        Ok(())
    }

    pub(super) fn fill_probe_req(&self, preq: &mut ScanProbeReq) {
        if let Some(segs) = ax200_build_scan_probe_req_into(
            self.mac,
            self.has_capa(CAPA_DS_PARAM_SET_IE_SUPPORT),
            &mut preq.buf,
        ) {
            preq.mac_header = ScanProbeSegment {
                offset: 0,
                len: segs.mac_header_len.to_le(),
            };
            preq.band_data[0] = ScanProbeSegment {
                offset: segs.band_2g_off.to_le(),
                len: segs.band_2g_len.to_le(),
            };
            preq.band_data[1] = ScanProbeSegment {
                offset: segs.band_5g_off.to_le(),
                len: segs.band_5g_len.to_le(),
            };
            preq.common_data = ScanProbeSegment {
                offset: segs.common_off.to_le(),
                len: 0,
            };
        }
    }

    pub(super) fn send_phy_context(
        &mut self,
        channel: u8,
        freq_mhz: u16,
        action: u32,
    ) -> Result<(), String> {
        self.send_phy_context_ex(
            channel,
            freq_mhz,
            PHY_CHANNEL_MODE20,
            PHY_VHT_CTRL_POS_1_BELOW,
            1,
            action,
        )
    }

    pub(super) fn send_phy_context_ex(
        &mut self,
        channel: u8,
        freq_mhz: u16,
        width: u8,
        ctrl_pos: u8,
        rx_chains: u8,
        action: u32,
    ) -> Result<(), String> {
        let is_2g = freq_mhz < 5000;
        let band = if is_2g { PHY_BAND_24 } else { PHY_BAND_5 };
        let lmac_id: u32 = if is_2g || !self.has_capa(CAPA_CDB_SUPPORT) {
            0
        } else {
            1
        };
        let chains = (rx_chains as u32).clamp(1, self.rx_ant.count_ones().clamp(1, 2));
        let use_rlc_v2 = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_RLC_CONFIG) == 2;
        let rxchain_info = if use_rlc_v2 {
            0
        } else {
            ((self.rx_ant as u32) << PHY_RX_CHAIN_VALID_POS)
                | (chains << PHY_RX_CHAIN_CNT_POS)
                | (chains << PHY_RX_CHAIN_MIMO_CNT_POS)
        };

        if self.has_capa(CAPA_ULTRA_HB_CHANNELS) {
            let cmd = PhyContextCmdUhb {
                id_and_color: 0,
                action: action.to_le(),
                channel: (channel as u32).to_le(),
                band,
                width,
                ctrl_pos,
                ci_reserved: 0,
                lmac_id: lmac_id.to_le(),
                rxchain_info: rxchain_info.to_le(),
                dsp_cfg_flags: 0,
                reserved: 0,
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_PHY_CONTEXT, 0, as_bytes(&cmd))?;
        } else {
            let cmd = PhyContextCmdV1Chan {
                id_and_color: 0,
                action: action.to_le(),
                band,
                channel,
                width,
                ctrl_pos,
                lmac_id: lmac_id.to_le(),
                rxchain_info: rxchain_info.to_le(),
                dsp_cfg_flags: 0,
                reserved: 0,
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_PHY_CONTEXT, 0, as_bytes(&cmd))?;
        }

        if action != FW_CTXT_ACTION_REMOVE && use_rlc_v2 {
            let rlc = RlcConfigCmd {
                phy_id: 0,
                rx_chain_info: (((self.rx_ant as u32) << PHY_RX_CHAIN_VALID_POS)
                    | (chains << PHY_RX_CHAIN_CNT_POS)
                    | (chains << PHY_RX_CHAIN_MIMO_CNT_POS))
                    .to_le(),
                rlc_reserved: 0,
                chain_a_sad_mode: 0,
                chain_b_sad_mode: 0,
                mac_id: 0,
                sad_reserved: 0,
                flags: 0,
                reserved: [0; 3],
            };
            self.send_cmd_sync(DATA_PATH_GROUP, DP_RLC_CONFIG, 2, as_bytes(&rlc))?;
        }
        Ok(())
    }

    pub(super) fn build_mac_ctx(
        &self,
        bssid: [u8; 6],
        action: u32,
        assoc: bool,
        aid: u16,
        beacon_interval: u16,
    ) -> MacCtxCmdSta {
        let mut cmd = unsafe { core::mem::zeroed::<MacCtxCmdSta>() };
        cmd.id_and_color = 0;
        cmd.action = action.to_le();
        if action == FW_CTXT_ACTION_REMOVE {
            return cmd;
        }
        cmd.mac_type = FW_MAC_TYPE_BSS_STA.to_le();
        cmd.tsf_id = 0;
        cmd.node_addr = self.mac;
        cmd.bssid_addr = bssid;
        cmd.cck_rates = if self.active_freq_mhz < 5000 {
            0x0Fu32.to_le()
        } else {
            0
        };
        cmd.ofdm_rates = 0x15u32.to_le();
        cmd.short_slot = MAC_FLG_SHORT_SLOT.to_le();
        cmd.filter_flags =
            (MAC_FILTER_ACCEPT_GRP | if !assoc { MAC_FILTER_IN_BEACON } else { 0 }).to_le();
        let mut qos_flags = 0u32;
        if assoc && self.link_config.qos {
            qos_flags |= MAC_QOS_FLG_UPDATE_EDCA;
            if self.link_config.mode != WifiMode::Legacy {
                qos_flags |= MAC_QOS_FLG_TGN;
            }
        }
        cmd.qos_flags = qos_flags.to_le();

        // Standard IEEE 802.11 EDCA parameters mapped to Gen2 FIFOs (BK=0, BE=1, VI=2, VO=3)
        let ac_params: [(u16, u16, u8, u16); 4] = [
            (15, 1023, 7, 0), // BK
            (15, 1023, 3, 0), // BE
            (7, 15, 2, 3008), // VI
            (3, 7, 2, 1504),  // VO
        ];
        for (fifo, &(cw_min, cw_max, aifsn, txop)) in ac_params.iter().enumerate() {
            cmd.ac[fifo] = AcQos {
                cw_min: cw_min.to_le(),
                cw_max: cw_max.to_le(),
                aifsn,
                fifos_mask: 1u8 << fifo,
                edca_txop: txop.to_le(),
            };
        }

        let bi = beacon_interval.max(100) as u32;
        cmd.sta = MacDataSta {
            is_assoc: (if assoc { 1u32 } else { 0u32 }).to_le(),
            dtim_time: 0,
            dtim_tsf: 0,
            bi: bi.to_le(),
            reserved1: 0,
            dtim_interval: bi.to_le(),
            data_policy: 0,
            listen_interval: 10u32.to_le(),
            assoc_id: ((aid & 0x3FFF) as u32).to_le(),
            assoc_beacon_arrive_time: 0,
        };
        cmd
    }

    pub(super) fn send_binding(&mut self, action: u32) -> Result<(), String> {
        let lmac_id: u32 = if self.active_freq_mhz < 5000 || !self.has_capa(CAPA_CDB_SUPPORT) {
            0
        } else {
            1
        };
        let cmd = BindingCmd {
            id_and_color: 0,
            action: action.to_le(),
            macs: [0, FW_CTXT_INVALID.to_le(), FW_CTXT_INVALID.to_le()],
            phy: 0,
            lmac_id: lmac_id.to_le(),
        };
        let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_BINDING_CONTEXT, 0, as_bytes(&cmd))?;
        if resp.len() >= 4 {
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if status != 0 {
                let mut msg = String::with_capacity(56);
                write_ax200_dec_status_err_into(
                    "AX200 BINDING_CONTEXT failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        Ok(())
    }

    pub(super) fn send_add_sta(
        &mut self,
        bssid: [u8; 6],
        update: bool,
        aid: u16,
        link: Option<AssocLinkConfig>,
    ) -> Result<(), String> {
        let mut cmd = unsafe { core::mem::zeroed::<AddStaCmd>() };
        cmd.sta_id = AP_STA_ID;
        cmd.station_type = STA_TYPE_LINK;
        cmd.mac_id_n_color = 0;
        if !update {
            cmd.addr = bssid;
        }
        cmd.add_modify = u8::from(update);
        cmd.assoc_id = (aid & 0x3FFF).to_le();
        let mut flg_msk = STA_FLG_FAT_EN_MSK | STA_FLG_MIMO_EN_MSK;
        let mut flg = STA_FLG_FAT_EN_20MHZ | STA_FLG_MIMO_EN_SISO;
        if let Some(link) = link
            && link.mode != WifiMode::Legacy
        {
            flg_msk |= STA_FLG_MAX_AGG_SIZE_MSK | STA_FLG_AGG_MPDU_DENS_MSK;
            if self.rx_ant.count_ones() >= 2
                && self.tx_ant.count_ones() >= 2
                && link.peer_supports_mimo2()
            {
                flg |= STA_FLG_MIMO_EN_MIMO2;
            }
            flg |= match link.width {
                ChannelWidth::Mhz80 => STA_FLG_FAT_EN_80MHZ,
                ChannelWidth::Mhz40 => STA_FLG_FAT_EN_40MHZ,
                ChannelWidth::Mhz20 => STA_FLG_FAT_EN_20MHZ,
            };
            let agg = (link.max_ampdu_exp as u32).min(7);
            flg |= agg << STA_FLG_MAX_AGG_SIZE_SHIFT;
            flg |= ((link.min_mpdu_spacing as u32) & 0x07) << STA_FLG_AGG_MPDU_DENS_SHIFT;
        }
        cmd.station_flags_msk = flg_msk.to_le();
        cmd.station_flags = flg.to_le();
        let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA, 0, as_bytes(&cmd))?;
        if resp.len() >= 4 {
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(48);
                write_ax200_hex_status_err_into("AX200 ADD_STA failed status=", status, &mut msg);
                return Err(msg);
            }
        }
        Ok(())
    }

    pub(super) fn enable_mgmt_txq(&mut self) -> Result<(), String> {
        self.txq[1].reset();
        self.tx_ring.reset();
        let scd_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG);
        let resp = if scd_ver != 0 && scd_ver != FW_CMD_VER_UNKNOWN {
            let cmd = ScdQueueCfgV3Add {
                operation: SCD_QUEUE_ADD.to_le(),
                sta_mask: (1u32 << AP_STA_ID).to_le(),
                tid: MGMT_TID,
                reserved: [0; 3],
                flags: 0,
                cb_size: (TFD_QUEUE_CB_SIZE_256 as u32).to_le(),
                bc_dram_addr: self.txq[1].bc_tbl_phys.to_le(),
                tfdq_dram_addr: self.txq[1].desc_phys.to_le(),
            };
            self.send_cmd_sync(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG, 0, as_bytes(&cmd))?
        } else {
            let cmd = TxQueueCfgV0 {
                sta_id: AP_STA_ID,
                tid: MGMT_TID,
                flags: TX_QUEUE_CFG_ENABLE_QUEUE.to_le(),
                cb_size: (TFD_QUEUE_CB_SIZE_256 as u32).to_le(),
                byte_cnt_addr: self.txq[1].bc_tbl_phys.to_le(),
                tfdq_addr: self.txq[1].desc_phys.to_le(),
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_SCD_QUEUE_CFG_LEGACY, 0, as_bytes(&cmd))?
        };
        if resp.len() >= size_of::<TxQueueCfgRsp>() {
            let fw_qid = u16::from_le_bytes([resp[0], resp[1]]);
            if fw_qid != MGMT_DATA_QUEUE_ID as u16 {
                let mut msg = String::with_capacity(64);
                write_ax200_dec_status_err_into(
                    "AX200 SCD_QUEUE_CONFIG returned unexpected qid=",
                    u32::from(fw_qid),
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.mgmt_txq_active = true;
        Ok(())
    }

    pub(super) fn disable_mgmt_txq(&mut self) {
        if !self.mgmt_txq_active {
            return;
        }
        let scd_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG);
        if scd_ver != 0 && scd_ver != FW_CMD_VER_UNKNOWN {
            let cmd = ScdQueueCfgV3Remove {
                operation: SCD_QUEUE_REMOVE.to_le(),
                sta_mask: (1u32 << AP_STA_ID).to_le(),
                tid: MGMT_TID,
                reserved: [0; 27],
            };
            let _ = self.send_cmd_sync(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG, 0, as_bytes(&cmd));
        } else {
            let cmd = TxQueueCfgV0 {
                sta_id: AP_STA_ID,
                tid: MGMT_TID,
                flags: 0,
                cb_size: 0,
                byte_cnt_addr: 0,
                tfdq_addr: 0,
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_SCD_QUEUE_CFG_LEGACY, 0, as_bytes(&cmd));
        }
        self.txq[1].reset();
        self.tx_ring.reset();
        self.mgmt_txq_active = false;
    }

    pub fn tune_and_prepare_bss(
        &mut self,
        bssid: [u8; 6],
        channel: u8,
        freq_mhz: u16,
        beacon_interval: u16,
    ) -> Result<(), String> {
        self.abort_scan_if_active();
        if self.has_active_bss() {
            self.teardown_bss();
        }
        self.active_bssid = bssid;
        self.active_channel = channel;
        self.active_freq_mhz = freq_mhz;
        self.active_beacon_interval = beacon_interval.max(100);

        let setup = (|| -> Result<(), String> {
            self.send_phy_context(channel, freq_mhz, FW_CTXT_ACTION_ADD)?;
            self.phy_active = true;

            let mac_cmd = self.build_mac_ctx(bssid, FW_CTXT_ACTION_ADD, false, 0, beacon_interval);
            self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd))?;
            self.mac_active = true;

            self.send_binding(FW_CTXT_ACTION_ADD)?;
            self.binding_active = true;

            self.send_add_sta(bssid, false, 0, None)?;
            self.sta_active = true;

            self.enable_mgmt_txq()?;

            // Protect auth/assoc/4-way handshake from firmware off-channel drift.
            let duration_tu = (self.active_beacon_interval as u32)
                .saturating_mul(9)
                .clamp(900, 3000);
            let sp = SessionProtCmd {
                id_and_color: 0,
                action: FW_CTXT_ACTION_ADD.to_le(),
                conf_id: SESSION_PROTECT_CONF_ASSOC.to_le(),
                duration_tu: duration_tu.to_le(),
                repetition_count: 0,
                interval: 0,
            };
            self.send_cmd_sync(MAC_CONF_GROUP, MAC_SESSION_PROTECTION, 0, as_bytes(&sp))?;
            self.session_prot_active = true;
            Ok(())
        })();

        if let Err(err) = setup {
            self.teardown_bss();
            return Err(err);
        }
        Ok(())
    }

    pub fn configure_associated(
        &mut self,
        bssid: [u8; 6],
        aid: u16,
        beacon_interval: u16,
        link: AssocLinkConfig,
    ) -> Result<(), String> {
        if !self.sta_active || !self.mac_active {
            return Err(String::from(
                "AX200 configure_associated called without active BSS context",
            ));
        }
        self.active_bssid = bssid;
        self.active_beacon_interval = beacon_interval.max(100);
        self.link_config = link;

        let local_mimo = self.rx_ant.count_ones() >= 2 && self.tx_ant.count_ones() >= 2;
        if link.mode != WifiMode::Legacy {
            let (phy_width, ctrl_pos) = match link.width {
                ChannelWidth::Mhz80 => (
                    PHY_CHANNEL_MODE80,
                    vht_ctrl_pos_for_center(self.active_channel, link.vht_center_chan),
                ),
                ChannelWidth::Mhz40 => (
                    PHY_CHANNEL_MODE40,
                    match link.secondary_channel {
                        SecondaryChannel::Below => PHY_VHT_CTRL_POS_1_ABOVE,
                        _ => PHY_VHT_CTRL_POS_1_BELOW,
                    },
                ),
                ChannelWidth::Mhz20 => (PHY_CHANNEL_MODE20, PHY_VHT_CTRL_POS_1_BELOW),
            };
            let rx_chains = if local_mimo { 2 } else { 1 };
            self.send_phy_context_ex(
                self.active_channel,
                self.active_freq_mhz,
                phy_width,
                ctrl_pos,
                rx_chains,
                FW_CTXT_ACTION_MODIFY,
            )?;
        }

        self.send_add_sta(bssid, true, aid, Some(link))?;

        let mac_cmd = self.build_mac_ctx(bssid, FW_CTXT_ACTION_MODIFY, true, aid, beacon_interval);
        self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd))?;

        if !self.has_api(API_SMART_FIFO_OFFLOAD) {
            let mut sf = unsafe { core::mem::zeroed::<SfCfgCmd>() };
            sf.state = SF_FULL_ON.to_le();
            sf.watermark = [SF_W_MARK_SCAN.to_le(), SF_W_MARK_LEGACY.to_le()];
            sf.long_delay_timeouts = [[SF_LONG_DELAY_AGING_TIMER.to_le(); 2]; 5];
            sf.full_on_timeouts = [
                [2016u32.to_le(), 320u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
                [10016u32.to_le(), 2016u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
            ];
            let _ = self.send_cmd_async(LEGACY_GROUP, CMD_SF_CFG, 0, as_bytes(&sf));
        }

        // Allow broadcast/multicast reception (ARP, DHCP, LAN discovery) from the AP.
        let mcast = McastFilterCmd {
            filter_own: 1,
            port_id: 0,
            count: 0,
            pass_all: 1,
            bssid,
            reserved: [0; 2],
        };
        let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MCAST_FILTER, 0, as_bytes(&mcast));

        self.send_tlc_config(link, local_mimo);
        self.link_speed_mbps = link.max_phy_mbps(self.tx_ant.count_ones().clamp(1, 2) as u8);
        self.associated = true;
        kprintln!(
            "[wifi] AX200 link configured: mode={} width={}MHz qos={} mimo={} peak={}Mbps",
            link.mode.as_str(),
            link.width.mhz(),
            link.qos,
            local_mimo && link.peer_supports_mimo2(),
            self.link_speed_mbps
        );
        Ok(())
    }

    pub(super) fn send_tlc_config(&mut self, link: AssocLinkConfig, local_mimo: bool) {
        let max_ch_width = match link.width {
            ChannelWidth::Mhz80 => TLC_MNG_CH_WIDTH_80MHZ,
            ChannelWidth::Mhz40 => TLC_MNG_CH_WIDTH_40MHZ,
            ChannelWidth::Mhz20 => TLC_MNG_CH_WIDTH_20MHZ,
        };
        let mode = match link.mode {
            WifiMode::Vht => TLC_MNG_MODE_VHT,
            WifiMode::Ht => TLC_MNG_MODE_HT,
            WifiMode::Legacy => TLC_MNG_MODE_NON_HT,
        };
        let mut chains = 0u8;
        if (self.tx_ant & 0x01) != 0 {
            chains |= TLC_MNG_CHAIN_A_MSK;
        }
        if link.mode != WifiMode::Legacy && local_mimo && (self.tx_ant & 0x02) != 0 {
            chains |= TLC_MNG_CHAIN_B_MSK;
        }
        if chains == 0 {
            chains = TLC_MNG_CHAIN_A_MSK;
        }
        let mut sgi = 0u8;
        if link.mode != WifiMode::Legacy {
            if link.sgi_20 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_20MHZ;
            }
            if link.sgi_40 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_40MHZ;
            }
            if link.sgi_80 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_80MHZ;
            }
        }
        let mut flags = 0u16;
        if self.tx_ant.count_ones() >= 2 && link.rx_stbc {
            flags |= TLC_MNG_CFG_FLAGS_STBC_MSK;
        }
        if link.mode != WifiMode::Legacy && link.rx_ldpc {
            flags |= TLC_MNG_CFG_FLAGS_LDPC_MSK;
        }
        let is_20mhz = link.width == ChannelWidth::Mhz20;
        let (nss1_rates, nss2_rates) = match link.mode {
            WifiMode::Vht => (
                vht_mcs_mask_for_nss(link.vht_rx_mcs_map, 1, is_20mhz),
                if local_mimo {
                    vht_mcs_mask_for_nss(link.vht_rx_mcs_map, 2, is_20mhz)
                } else {
                    0
                },
            ),
            WifiMode::Ht => (
                link.ht_rx_mcs[0] as u16,
                if local_mimo {
                    link.ht_rx_mcs[1] as u16
                } else {
                    0
                },
            ),
            WifiMode::Legacy => (0, 0),
        };
        let max_mpdu_len: u16 = match link.mode {
            WifiMode::Vht => 3895,
            WifiMode::Ht => 3839,
            WifiMode::Legacy => 2346,
        };
        let tlc_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG);
        if tlc_ver != FW_CMD_VER_UNKNOWN && tlc_ver < 4 {
            let mut tlc = unsafe { core::mem::zeroed::<TlcConfigCmdV3>() };
            tlc.sta_id = AP_STA_ID;
            tlc.max_ch_width = max_ch_width;
            tlc.mode = mode;
            tlc.chains = chains;
            tlc.amsdu = u8::from(link.mode != WifiMode::Legacy);
            tlc.flags = flags.to_le();
            tlc.non_ht_rates = link.non_ht_rates.to_le();
            tlc.ht_rates[0][0] = nss1_rates.to_le();
            tlc.ht_rates[1][0] = nss2_rates.to_le();
            tlc.max_mpdu_len = max_mpdu_len.to_le();
            tlc.sgi_ch_width_supp = sgi;
            let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG, 0, as_bytes(&tlc));
        } else {
            let mut tlc = unsafe { core::mem::zeroed::<TlcConfigCmdV4>() };
            tlc.sta_id = AP_STA_ID;
            tlc.max_ch_width = max_ch_width;
            tlc.mode = mode;
            tlc.chains = chains;
            tlc.sgi_ch_width_supp = sgi;
            tlc.flags = flags.to_le();
            tlc.non_ht_rates = link.non_ht_rates.to_le();
            tlc.ht_rates[0][0] = nss1_rates.to_le();
            tlc.ht_rates[1][0] = nss2_rates.to_le();
            tlc.max_mpdu_len = max_mpdu_len.to_le();
            let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG, 0, as_bytes(&tlc));
        }
    }

    pub(super) fn uses_sec_key_cmd(&self) -> bool {
        let ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SEC_KEY);
        ver != 0 && ver != FW_CMD_VER_UNKNOWN
    }

    pub fn install_pairwise_key(&mut self, tk: [u8; 16]) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from(
                "AX200 install_pairwise_key without active STA",
            ));
        }
        // On Gen2 (22000 / AX200), firmware owns TX CCMP PN incrementing and IV insertion
        // starting from tx_seq=0 (verified against OpenBSD if_iwx.c iwx_tx / Linux iwlwifi).
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = 0;
            cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (PTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 0;
            cmd.key_flags = (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP).to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("PTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (PTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_ptk();
        Ok(())
    }

    pub fn install_group_key(
        &mut self,
        key_id: u8,
        gtk: [u8; 16],
        rsc: [u8; 6],
    ) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from("AX200 install_group_key without active STA"));
        }
        let kid = key_id & 3;
        let rx_seq_u64 = u64::from_le_bytes([rsc[0], rsc[1], rsc[2], rsc[3], rsc[4], rsc[5], 0, 0]);
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = (kid as u32).to_le();
            cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            cmd.rx_seq = rx_seq_u64.to_le();
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (GTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 1;
            let kid_bits = ((kid as u16) << STA_KEY_FLG_KEYID_POS) & STA_KEY_FLG_KEYID_MSK;
            cmd.key_flags =
                (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP | STA_KEY_MULTICAST | kid_bits).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("GTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (GTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_gtk(kid, rsc);
        Ok(())
    }

    pub fn clear_keys(&mut self) {
        if self.sta_active
            && (self.ccmp_replay.is_ptk_installed() || self.ccmp_replay.is_gtk_installed())
        {
            if self.uses_sec_key_cmd() {
                if self.ccmp_replay.is_ptk_installed() {
                    let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                    cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                    cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                    cmd.key_id = 0;
                    cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
                    let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                }
                for kid in 0u8..4 {
                    if self.ccmp_replay.is_gtk_key_id_installed(kid) {
                        let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                        cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                        cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                        cmd.key_id = (kid as u32).to_le();
                        cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
                        let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                    }
                }
            } else {
                for offset in [0u8, 1u8] {
                    let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
                    cmd.sta_id = AP_STA_ID;
                    cmd.key_offset = offset;
                    cmd.key_flags =
                        (STA_KEY_NOT_VALID | STA_KEY_FLG_NO_ENC | STA_KEY_FLG_WEP_KEY_MAP).to_le();
                    let _ = self.send_cmd_async(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd));
                }
            }
        }
        self.ccmp_replay.clear();
    }

    pub fn teardown_bss(&mut self) {
        self.clear_keys();

        if self.session_prot_active {
            let sp = SessionProtCmd {
                id_and_color: 0,
                action: FW_CTXT_ACTION_REMOVE.to_le(),
                conf_id: SESSION_PROTECT_CONF_ASSOC.to_le(),
                duration_tu: 0,
                repetition_count: 0,
                interval: 0,
            };
            let _ = self.send_cmd_sync(MAC_CONF_GROUP, MAC_SESSION_PROTECTION, 0, as_bytes(&sp));
            self.session_prot_active = false;
        }

        if self.associated {
            if !self.has_api(API_SMART_FIFO_OFFLOAD) {
                let mut sf = unsafe { core::mem::zeroed::<SfCfgCmd>() };
                sf.state = SF_INIT_OFF.to_le();
                let _ = self.send_cmd_async(LEGACY_GROUP, CMD_SF_CFG, 0, as_bytes(&sf));
            }
            if self.mac_active {
                let mac_cmd = self.build_mac_ctx(
                    self.active_bssid,
                    FW_CTXT_ACTION_MODIFY,
                    false,
                    0,
                    self.active_beacon_interval,
                );
                let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd));
            }
            self.associated = false;
        }
        self.link_config = AssocLinkConfig::default();
        self.link_speed_mbps = 0;

        if self.sta_active {
            let flush = TxPathFlushCmd {
                sta_id: (AP_STA_ID as u32).to_le(),
                tid_mask: 0xFFFFu16.to_le(),
                reserved: 0,
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_TXPATH_FLUSH, 0, as_bytes(&flush));
            self.disable_mgmt_txq();

            let rm = RemoveStaCmd {
                sta_id: AP_STA_ID,
                reserved: [0; 3],
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_REMOVE_STA, 0, as_bytes(&rm));
            self.sta_active = false;
        } else if self.mgmt_txq_active {
            self.disable_mgmt_txq();
        }

        if self.binding_active {
            let _ = self.send_binding(FW_CTXT_ACTION_REMOVE);
            self.binding_active = false;
        }

        if self.mac_active {
            let mac_cmd =
                self.build_mac_ctx(self.active_bssid, FW_CTXT_ACTION_REMOVE, false, 0, 100);
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd));
            self.mac_active = false;
        }

        if self.phy_active {
            let _ = self.send_phy_context(
                self.active_channel,
                self.active_freq_mhz,
                FW_CTXT_ACTION_REMOVE,
            );
            self.phy_active = false;
        }
    }

    // ========================================================================
    // Frame Transmit Path (Management, EAPOL, and Data Frames)
    // ========================================================================
}
