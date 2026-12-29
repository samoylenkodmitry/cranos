use super::super::*;

impl Ax200Hw {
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

    fn send_tlc_config(&mut self, link: AssocLinkConfig, local_mimo: bool) {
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
}
