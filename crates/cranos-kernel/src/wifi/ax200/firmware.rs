use super::*;

impl Ax200Hw {
    pub(super) fn load_fw_sections(
        sections: &[FwSection],
        target: &mut [u64; MAX_DRAM_ENTRY],
    ) -> Result<(), String> {
        if sections.len() > MAX_DRAM_ENTRY {
            let mut msg = String::with_capacity(64);
            write_ax200_fw_sections_err_into(sections.len(), MAX_DRAM_ENTRY, &mut msg);
            return Err(msg);
        }
        for (i, sec) in sections.iter().enumerate() {
            let alloc_sz = sec.data.len().max(4096);
            let phys = mem::alloc_dma_zeroed(alloc_sz, 4096)
                .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))?;
            if !sec.data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        sec.data.as_ptr(),
                        phys as *mut u8,
                        sec.data.len(),
                    );
                }
            }
            target[i] = phys.to_le();
        }
        Ok(())
    }

    pub fn start_firmware_load(&mut self, fw: &ParsedFirmware) -> Result<(), String> {
        // Keep PCI MSI disabled while firmware boots and uses CSR_INT polling bits.
        let view = self.irq_reg_view(false);
        self.irq.begin_firmware_load(&view);
        disable_pci_interrupts(self.pci_bus, self.pci_dev, self.pci_func);

        self.apm_init()?;

        // Select legacy MSI CSR status mode (PCI MSI itself remains masked for pure polling).
        if self.nic_lock() {
            self.write_prph_unlocked(UREG_CHICK, UREG_CHICK_MSI_ENABLE);
            self.nic_unlock();
        }

        if (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0 {
            return Err(String::from(
                "AX200 radio disabled by hardware RF-kill switch",
            ));
        }

        // Prepare rings & start firmware load.
        w32(self.mmio, CSR_INT, !0);
        w32(self.mmio, CSR_INT_MASK, 0);
        w32(
            self.mmio,
            CSR_UCODE_DRV_GP1_CLR,
            CSR_UCODE_SW_BIT_RFKILL | CSR_UCODE_DRV_GP1_BIT_CMD_BLOCKED,
        );
        w32(self.mmio, CSR_INT, !0);

        self.apm_init()?;
        self.nic_config();
        w8(self.mmio, CSR_INT_COALESCING, HOST_INT_TIMEOUT_DEF);
        set_bits(self.mmio, CSR_MAC_SHADOW_REG_CTRL, 0x800F_FFFF);

        self.rx_ring.reset_empty();
        self.cmd_ring.reset();
        self.tx_ring.reset();
        self.rfh_primed = false;
        self.alive_ok = false;
        self.init_complete = false;
        unsafe {
            core::ptr::write_bytes(self.rx_stat_phys as *mut u8, 0, 4096);
            core::ptr::write_bytes(self.rx_used_desc_phys as *mut u8, 0, 4096);
        }
        self.txq[0].reset();
        self.txq[1].reset();

        // Populate Gen2 ContextInfo with RX rings, TXQ0 command ring, and firmware sections.
        let mut ctxt = unsafe { core::mem::zeroed::<ContextInfo>() };
        ctxt.version = ContextInfoVersion {
            mac_id: (self.hw_rev as u16).to_le(),
            version: 0,
            size_dws: ((size_of::<ContextInfo>() / 4) as u16).to_le(),
            reserved: 0,
        };
        ctxt.control = ContextInfoControl {
            control_flags: CTXT_INFO_CONTROL_FLAGS_256_4K.to_le(),
            reserved: 0,
        };
        ctxt.rbd_cfg = ContextInfoRbdCfg {
            free_rbd_addr: self.rx_free_desc_phys.to_le(),
            used_rbd_addr: self.rx_used_desc_phys.to_le(),
            status_wr_ptr: self.rx_stat_phys.to_le(),
        };
        ctxt.hcmd_cfg = ContextInfoHcmdCfg {
            cmd_queue_addr: self.txq[0].desc_phys.to_le(),
            cmd_queue_size: TFD_QUEUE_CB_SIZE_256,
            reserved: [0; 7],
        };
        let mut lmac_img = [0u64; MAX_DRAM_ENTRY];
        let mut umac_img = [0u64; MAX_DRAM_ENTRY];
        let mut virtual_img = [0u64; MAX_DRAM_ENTRY];
        Self::load_fw_sections(&fw.lmac_sections, &mut lmac_img)?;
        Self::load_fw_sections(&fw.umac_sections, &mut umac_img)?;
        Self::load_fw_sections(&fw.paging_sections, &mut virtual_img)?;
        ctxt.dram = ContextInfoDram {
            umac_img,
            lmac_img,
            virtual_img,
        };

        unsafe {
            (self.ctxt_info_phys as *mut ContextInfo).write_volatile(ctxt);
        }
        fence(Ordering::SeqCst);

        // Enable CSR interrupt status bits (CPU IRQs stay masked in PCI config).
        w32(self.mmio, CSR_INT_MASK, CSR_INI_SET_MASK);
        w32(self.mmio, CSR_CTXT_INFO_BA, self.ctxt_info_phys as u32);
        w32(
            self.mmio,
            CSR_CTXT_INFO_BA + 4,
            (self.ctxt_info_phys >> 32) as u32,
        );

        if !self.nic_lock() {
            return Err(String::from("AX200 nic_lock failed before CPU_INIT_RUN"));
        }
        w32(self.mmio, CSR_LTR_LONG_VAL_AD, CSR_LTR_LONG_VAL_250US);
        self.write_prph_unlocked(UREG_CPU_INIT_RUN, 1);
        self.nic_unlock();
        Ok(())
    }

    pub fn poll_alive_once(&mut self) -> bool {
        if !self.alive_ok {
            self.poll_hw_internal();
        }
        self.alive_ok
    }

    pub fn alive_timeout_error(&self) -> String {
        let csr_int = r32(self.mmio, CSR_INT);
        let mut msg = String::with_capacity(96);
        write_ax200_alive_timeout_into(self.rfh_primed, csr_int, &mut msg);
        msg
    }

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

    pub(super) fn configure_mvm_base(&mut self) -> Result<(), String> {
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

    pub(super) fn send_cmd_inner(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
        wait_resp: bool,
    ) -> Result<&[u8], String> {
        let hdr_len = size_of::<CmdHeaderWide>();
        let total = hdr_len + payload.len();
        if total > TX_SLOT_SIZE {
            let mut msg = String::with_capacity(80);
            write_ax200_cmd_err_into(Ax200CmdErrKind::ExceedsSlot(total), group, opcode, &mut msg);
            return Err(msg);
        }

        // Firmware API >= 50 rejects group 0; route legacy commands via LONG_GROUP (1).
        let wire_group = if group == LEGACY_GROUP {
            LONG_GROUP
        } else {
            group
        };

        // Drain any pending completions before checking Q0 slot availability.
        if self.cmd_ring.queued() > 0 || self.cmd_ring.quarantined() > 0 {
            self.poll_hw_internal();
        }
        let idx = self
            .cmd_ring
            .alloc_slot(wire_group, opcode, wait_resp)
            .map_err(String::from)?;
        let slot_phys = self.txq[0].slot_phys(idx);
        {
            let buf = self.txq[0].slot_bytes_mut(idx);
            let hdr = CmdHeaderWide {
                opcode,
                group_id: wire_group,
                idx: idx as u8,
                qid: CMD_QUEUE_ID,
                length: (payload.len() as u16).to_le(),
                reserved: 0,
                version,
            };
            buf[..hdr_len].copy_from_slice(as_bytes(&hdr));
            buf[hdr_len..total].copy_from_slice(payload);
        }

        let desc = self.txq[0].desc_mut(idx);
        *desc = unsafe { core::mem::zeroed() };
        let tb0_len = total.min(FIRST_TB_SIZE);
        desc.tbs[0] = TfhTb {
            tb_len: (tb0_len as u16).to_le(),
            addr: slot_phys.to_le(),
        };
        if total > FIRST_TB_SIZE {
            desc.tbs[1] = TfhTb {
                tb_len: ((total - FIRST_TB_SIZE) as u16).to_le(),
                addr: (slot_phys + FIRST_TB_SIZE as u64).to_le(),
            };
            desc.num_tbs = 2u16.to_le();
        } else {
            desc.num_tbs = 1u16.to_le();
        }

        if wait_resp {
            self.pending_cmd = Some((wire_group, opcode, idx as u8));
            self.pending_cmd_failed = None;
        }

        fence(Ordering::SeqCst);
        let wrptr = ((CMD_QUEUE_ID as u32) << 16) | (self.cmd_ring.cur() as u32);
        w32(self.mmio, HBUS_TARG_WRPTR, wrptr);

        if !wait_resp {
            return Ok(&[]);
        }

        let start = cpu::now_nanos();
        let limit = CMD_TIMEOUT_MS * 1_000_000;
        loop {
            self.poll_hw_internal();
            if let Some(failed) = self.pending_cmd_failed.take() {
                self.pending_cmd = None;
                if failed {
                    let mut msg = String::with_capacity(64);
                    write_ax200_cmd_err_into(
                        Ax200CmdErrKind::Rejected,
                        wire_group,
                        opcode,
                        &mut msg,
                    );
                    return Err(msg);
                }
                return Ok(self.cmd_reply_scratch.as_slice());
            }
            if cpu::now_nanos().saturating_sub(start) >= limit {
                self.pending_cmd = None;
                // Quarantine the timed-out slot so its DMA buffer is never overwritten until
                // firmware delivers its late completion or the device resets.
                self.cmd_ring.quarantine(idx);
                let mut msg = String::with_capacity(64);
                write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, wire_group, opcode, &mut msg);
                return Err(msg);
            }
            cpu::busy_wait_us(100);
        }
    }

    pub(super) fn send_cmd_sync(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<&[u8], String> {
        self.send_cmd_inner(group, opcode, version, payload, true)
    }

    pub(super) fn send_cmd_async(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<(), String> {
        self.send_cmd_inner(group, opcode, version, payload, false)
            .map(|_| ())
    }

    // ========================================================================
    // MVM Control Operations (Scan, BSS Bringup, Keys, Teardown)
    // ========================================================================
}
