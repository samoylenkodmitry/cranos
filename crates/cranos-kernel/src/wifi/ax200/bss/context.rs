use super::super::*;

impl Ax200Hw {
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
}
