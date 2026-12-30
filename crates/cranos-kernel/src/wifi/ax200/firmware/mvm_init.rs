use super::super::*;

impl Ax200Hw {
    pub fn send_init_cmds(&mut self) -> Result<(), String> {
        let tx_nv = self.lookup_notif_ver(LONG_GROUP, CMD_TX);
        self.rate_n_flags_v2 = tx_nv != FW_CMD_VER_UNKNOWN && tx_nv > 6;

        // Complete MVM NVM/init handshake.
        let init_cfg = INIT_NVM_FLAG.to_le_bytes();
        self.send_cmd_sync(SYSTEM_GROUP, SYS_INIT_EXTENDED_CFG, 0, &init_cfg)?;
        let nvm_done = [0u8; 4];
        self.send_cmd_sync(
            REGULATORY_AND_NVM_GROUP,
            REG_NVM_ACCESS_COMPLETE,
            0,
            &nvm_done,
        )?;
        Ok(())
    }

    pub fn poll_init_complete_once(&mut self) -> bool {
        if !self.init_complete {
            self.poll_hw_internal();
        }
        self.init_complete
    }

    pub fn finish_mvm_init(&mut self) -> Result<(), String> {
        self.mac = self.read_csr_mac().ok_or_else(|| {
            String::from("AX200 hardware MAC address unavailable in CSR STRAP/OTP")
        })?;

        // Run MVM post-init configuration under nic_lock.
        if !self.nic_lock() {
            return Err(String::from("AX200 nic_lock failed during MVM init"));
        }
        let mvm_res = self.configure_mvm_base();
        self.nic_unlock();
        mvm_res?;

        kprintln!(
            "[wifi] Intel AX200 ALIVE & MVM ready: mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} phy_sku={:#x} tx_ant={:#x} rx_ant={:#x} cdb={} rate_v2={} sec_key_v={} scd_v={}",
            self.mac[0],
            self.mac[1],
            self.mac[2],
            self.mac[3],
            self.mac[4],
            self.mac[5],
            self.phy_sku,
            self.tx_ant,
            self.rx_ant,
            self.has_capa(CAPA_CDB_SUPPORT),
            self.rate_n_flags_v2,
            self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SEC_KEY),
            self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG)
        );
        self.enable_rx_msi();
        Ok(())
    }

    fn configure_mvm_base(&mut self) -> Result<(), String> {
        let tx_ant_cmd = (self.tx_ant as u32).to_le_bytes();
        self.send_cmd_sync(LEGACY_GROUP, CMD_TX_ANT_CONFIGURATION, 0, &tx_ant_cmd)?;

        let bt = BtCoexCmd {
            mode: BT_COEX_WIFI.to_le(),
            enabled_modules: 0,
        };
        self.send_cmd_sync(LEGACY_GROUP, CMD_BT_CONFIG, 0, as_bytes(&bt))?;

        let soc = SocConfigCmd {
            flags: SOC_CONFIG_CMD_FLAGS_DISCRETE.to_le(),
            latency: 0,
        };
        self.send_cmd_sync(SYSTEM_GROUP, SYS_SOC_CONFIGURATION, 0, as_bytes(&soc))?;

        if self.has_capa(CAPA_DQA_SUPPORT) {
            let dqa = (CMD_QUEUE_ID as u32).to_le_bytes();
            self.send_cmd_sync(DATA_PATH_GROUP, DP_DQA_ENABLE, 0, &dqa)?;
        }

        let ltr = LtrConfigCmd {
            flags: LTR_CFG_FLAG_FEATURE_ENABLE.to_le(),
            static_long: 0,
            static_short: 0,
            ltr_cfg_values: [0; 4],
            ltr_short_idle_timeout: 0,
        };
        let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_LTR_CONFIG, 0, as_bytes(&ltr));

        if self.has_capa(CAPA_CT_KILL_BY_FW) {
            let temp = TempReportThsCmd {
                num_temps: 0,
                thresholds: [0; 8],
            };
            self.send_cmd_sync(
                PHY_OPS_GROUP,
                PHY_TEMP_REPORTING_THRESHOLDS,
                0,
                as_bytes(&temp),
            )?;
        }

        // CAM (Constantly Awake Mode) for minimal latency and jitter.
        let pwr = DevicePowerCmd {
            flags: 0,
            reserved: 0,
        };
        self.send_cmd_sync(LEGACY_GROUP, CMD_POWER_TABLE, 0, as_bytes(&pwr))?;

        if self.has_capa(CAPA_LAR_SUPPORT) {
            let src = if self.has_api(API_WIFI_MCC_UPDATE) || self.has_capa(CAPA_LAR_MULTI_MCC) {
                MCC_SOURCE_GET_CURRENT
            } else {
                MCC_SOURCE_OLD_FW
            };
            let mcc = MccUpdateCmd {
                mcc: u16::from_be_bytes(*b"ZZ").to_le(),
                source_id: src,
                reserved: 0,
                key: 0,
                reserved2: [0; 5],
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MCC_UPDATE, 0, as_bytes(&mcc));
        }

        let scan_cfg_ver = self.lookup_cmd_ver(LONG_GROUP, CMD_SCAN_CFG);
        let bcast_sta_id = if scan_cfg_ver == FW_CMD_VER_UNKNOWN || scan_cfg_ver < 5 {
            0xFF
        } else {
            0
        };
        let scan_cfg = ScanConfigV5 {
            enable_cam_mode: 0,
            enable_promiscuous_mode: 0,
            bcast_sta_id,
            reserved: 0,
            tx_chains: (self.tx_ant as u32).to_le(),
            rx_chains: (self.rx_ant as u32).to_le(),
        };
        self.send_cmd_sync(LONG_GROUP, CMD_SCAN_CFG, 0, as_bytes(&scan_cfg))?;

        let bf = BeaconFilterCmd { words: [0; 15] };
        self.send_cmd_sync(LEGACY_GROUP, CMD_BEACON_FILTER, 0, as_bytes(&bf))?;
        Ok(())
    }
}
