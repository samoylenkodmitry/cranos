use super::*;

impl Ax200Hw {
    pub fn from_probe_and_firmware(
        probe: Ax200PciProbe,
        fw: &ParsedFirmware,
    ) -> Result<Self, String> {
        kprintln!(
            "[wifi] Found Intel AX200 [{:04x}:{:04x}] @ {:02x}:{:02x}.{} BAR0={:#x} hw_rev={:#x} fw={} ({})",
            probe.vendor_id,
            probe.device_id,
            probe.pci_bus,
            probe.pci_dev,
            probe.pci_func,
            probe.mmio,
            probe.hw_rev,
            fw.source_name,
            fw.version_str
        );

        let ctxt_info_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 context info"))?;
        let rx_free_desc_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX free ring"))?;
        let rx_used_desc_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX used ring"))?;
        let rx_stat_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX status"))?;
        let rx_bufs_phys = mem::alloc_dma_zeroed(RX_RING_COUNT * RX_BUF_SIZE, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX buffers"))?;

        let txq0 = TxRing::alloc(CMD_QUEUE_ID)?;
        let txq1 = TxRing::alloc(MGMT_DATA_QUEUE_ID)?;

        let tx_ant = (((fw.phy_sku >> FW_PHY_CFG_TX_CHAIN_POS) & 0x0F) as u8).max(1);
        let rx_ant = (((fw.phy_sku >> FW_PHY_CFG_RX_CHAIN_POS) & 0x0F) as u8).max(1);
        let mut cmd_versions_packed = Vec::with_capacity(fw.cmd_versions.len());
        for entry in &fw.cmd_versions {
            cmd_versions_packed.push(ax200_pack_cmd_ver(
                entry.group,
                entry.cmd,
                entry.cmd_ver,
                entry.notif_ver,
            ));
        }
        ax200_sort_dedup_cmd_versions(&mut cmd_versions_packed);

        Ok(Self {
            pci_bus: probe.pci_bus,
            pci_dev: probe.pci_dev,
            pci_func: probe.pci_func,
            vendor_id: probe.vendor_id,
            device_id: probe.device_id,
            mmio: probe.mmio,
            hw_rev: probe.hw_rev,
            mac: [0; 6],

            fw_version: fw.version_str.clone(),
            phy_sku: fw.phy_sku,
            ucode_api: fw.ucode_api,
            enabled_capa: fw.enabled_capa,
            cmd_versions_packed,
            n_scan_channels: fw.n_scan_channels,
            rate_n_flags_v2: false,
            tx_ant,
            rx_ant,

            ctxt_info_phys,
            rx_free_desc_phys,
            rx_used_desc_phys,
            rx_stat_phys,
            rx_bufs_phys,
            rx_ring: RxRingState::new(),
            cmd_ring: CmdRingState::new(),
            tx_ring: TxRingState::new(),
            txq: [txq0, txq1],

            nic_locks: 0,
            alive_ok: false,
            init_complete: false,
            rfh_primed: false,
            fw_scan_active: false,

            phy_active: false,
            mac_active: false,
            binding_active: false,
            sta_active: false,
            mgmt_txq_active: false,
            session_prot_active: false,
            associated: false,

            active_channel: 0,
            active_freq_mhz: 0,
            active_bssid: [0; 6],
            active_beacon_interval: 100,
            link_config: AssocLinkConfig::default(),
            link_speed_mbps: 0,

            ccmp_replay: CcmpReplayState::new(),
            tx_seq: 1,

            pending_cmd: None,
            pending_cmd_failed: None,
            cmd_reply_scratch: Vec::with_capacity(256),
            deferred_events: VecDeque::with_capacity(MAX_DEFERRED_EVENTS),
            rx_pkt_scratch: vec![0u8; RX_BUF_SIZE],
            rx_mpdu_scratch: Vec::with_capacity(RX_BUF_SIZE),
            tx_frame_scratch: vec![0u8; TX_SLOT_SIZE],

            tx_packets: 0,
            rx_packets: 0,
            tx_errors: 0,
            rx_ccmp_errors: 0,
            rx_replays: 0,
            rx_duplicates: 0,
            rx_replays_ooo: 0,
            irq: Ax200IrqGate::new(),
        })
    }

    pub fn pci_loc(&self) -> (u8, u8, u8) {
        (self.pci_bus, self.pci_dev, self.pci_func)
    }

    pub fn pci_ids(&self) -> (u16, u16) {
        (self.vendor_id, self.device_id)
    }

    pub fn mmio_base(&self) -> u64 {
        self.mmio
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn firmware_version(&self) -> &str {
        &self.fw_version
    }

    pub fn counters(&self) -> (u64, u64) {
        (self.tx_packets, self.rx_packets)
    }

    pub(super) fn irq_reg_view(&self, sw_rx_pending: bool) -> Ax200IrqRegView {
        Ax200IrqRegView {
            mmio: self.mmio,
            rx_stat_phys: self.rx_stat_phys,
            rx_used_cur: self.rx_ring.used_cur(),
            rfh_primed: self.rfh_primed,
            sw_rx_pending: sw_rx_pending || !self.deferred_events.is_empty(),
        }
    }

    pub fn irq_stats(&self) -> NicIrqStats {
        self.irq.stats()
    }

    pub fn arm_rx_irq_for_idle(&mut self, sw_rx_pending: bool) -> ArmOutcome {
        let view = self.irq_reg_view(sw_rx_pending);
        self.irq.arm_for_idle(&view)
    }

    pub fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        let view = self.irq_reg_view(false);
        // On systems sharing NET_RX_IRQ_VECTOR across wired Ethernet and AX200, attribute an IRQ
        // wake to AX200 only when AX200 hardware actually latched an RX interrupt or RX completion.
        let ax200_woke = if irq_fired && self.irq.is_armed() {
            let csr_int = r32(self.mmio, CSR_INT);
            let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
            ax200_status_has_rx_irq(csr_int, fh_int) || view.has_pending_rx_descriptor()
        } else {
            false
        };
        self.irq.disarm_on_wake(&view, ax200_woke)
    }

    pub fn suspend_rx_irq(&mut self) {
        let view = self.irq_reg_view(false);
        self.irq.on_suspend(&view);
    }

    /// Enables PCI MSI on AX200 after firmware ALIVE & MVM initialization completes, keeping
    /// `CSR_INT_MASK = 0` during active polling and arming only for BSP idle sleeps.
    pub fn enable_rx_msi(&mut self) {
        if !self.alive_ok || !self.init_complete || !self.rfh_primed {
            return;
        }
        w32(self.mmio, CSR_INT_MASK, 0);
        let _ = r32(self.mmio, CSR_INT_MASK);
        w32(self.mmio, CSR_FH_INT_STATUS, !0);
        w32(self.mmio, CSR_INT, !0);
        w8(self.mmio, CSR_INT_COALESCING, AX200_INT_COALESCING_64US);

        let msi = pci::enable_msi(
            self.pci_bus,
            self.pci_dev,
            self.pci_func,
            crate::idt::NET_RX_IRQ_VECTOR,
            crate::smp::bsp_apic_id(),
        );
        let view = self.irq_reg_view(false);
        self.irq.on_firmware_ready(msi, &view);
        if (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0 {
            self.irq.on_rfkill_changed(true, &view);
        }
        if let Some(info) = msi {
            kprintln!(
                "[wifi] Intel AX200 MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={} coalescing_us=64)",
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
        } else {
            kprintln!("[wifi] Intel AX200: no PCI MSI capability (polling fallback)");
        }
    }

    pub fn error_counters(&self) -> (u64, u64, u64) {
        (self.tx_errors, self.rx_ccmp_errors, self.rx_replays)
    }

    pub fn replay_diagnostics(&self) -> (u64, u64) {
        (self.rx_duplicates, self.rx_replays_ooo)
    }

    pub fn link_mode(&self) -> WifiMode {
        self.link_config.mode
    }

    pub fn channel_width_mhz(&self) -> u16 {
        self.link_config.width.mhz()
    }

    pub fn link_speed_mbps(&self) -> u32 {
        if self.associated {
            self.link_speed_mbps.max(54)
        } else {
            0
        }
    }

    pub fn has_active_bss(&self) -> bool {
        self.phy_active || self.mac_active || self.binding_active || self.sta_active
    }

    pub fn is_ptk_installed(&self) -> bool {
        self.ccmp_replay.is_ptk_installed()
    }

    pub fn is_gtk_installed(&self) -> bool {
        self.ccmp_replay.is_gtk_installed()
    }

    pub(super) fn has_api(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.ucode_api.len() && (self.ucode_api[word] & (1u32 << (bit % 32))) != 0
    }

    pub(super) fn has_capa(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.enabled_capa.len() && (self.enabled_capa[word] & (1u32 << (bit % 32))) != 0
    }

    pub(super) fn lookup_cmd_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_cmd_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }

    pub(super) fn lookup_notif_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_notif_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }

    pub(super) fn poll_bit(&self, reg: usize, bits: u32, mask: u32, timeout_us: u64) -> bool {
        let start = cpu::now_nanos();
        let limit = timeout_us.saturating_mul(1000);
        loop {
            if (r32(self.mmio, reg) & mask) == (bits & mask) {
                return true;
            }
            if cpu::now_nanos().saturating_sub(start) >= limit {
                return false;
            }
            cpu::busy_wait_us(10);
        }
    }

    pub(super) fn read_prph_unlocked(&self, addr: u32) -> u32 {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_RADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        r32(self.mmio, HBUS_TARG_PRPH_RDAT)
    }

    pub(super) fn write_prph_unlocked(&self, addr: u32, val: u32) {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_WADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        w32(self.mmio, HBUS_TARG_PRPH_WDAT, val);
    }

    pub(super) fn nic_lock(&mut self) -> bool {
        if self.nic_locks > 0 {
            self.nic_locks += 1;
            return true;
        }
        set_bits(
            self.mmio,
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
        );
        cpu::busy_wait_us(2);
        let ready = CSR_GP_CNTRL_REG_VAL_MAC_ACCESS_EN;
        let mask = CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY | CSR_GP_CNTRL_REG_FLAG_GOING_TO_SLEEP;
        if self.poll_bit(CSR_GP_CNTRL, ready, mask, 150_000) {
            self.nic_locks = 1;
            true
        } else {
            false
        }
    }

    pub(super) fn nic_unlock(&mut self) {
        if self.nic_locks > 0 {
            self.nic_locks -= 1;
            if self.nic_locks == 0 {
                clr_bits(
                    self.mmio,
                    CSR_GP_CNTRL,
                    CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
                );
            }
        }
    }

    pub fn request_hw_ready(&self) {
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_BIT_NIC_READY,
        );
    }

    pub fn poll_hw_ready(&self) -> bool {
        let ready = (r32(self.mmio, CSR_HW_IF_CONFIG_REG) & CSR_HW_IF_CONFIG_REG_BIT_NIC_READY)
            == CSR_HW_IF_CONFIG_REG_BIT_NIC_READY;
        if ready {
            set_bits(self.mmio, CSR_MBOX_SET_REG, CSR_MBOX_SET_REG_OS_ALIVE);
        }
        ready
    }

    pub fn disable_link_pwr_mgmt(&self) {
        set_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
    }

    pub fn request_prepare(&self) {
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_PREPARE,
        );
    }

    pub fn start_sw_reset(&self) -> Result<(), String> {
        self.clear_persistence_bit()?;
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_SW_RESET);
        Ok(())
    }

    pub(super) fn clear_persistence_bit(&self) -> Result<(), String> {
        let hpm = self.read_prph_unlocked(HPM_DEBUG);
        if hpm != 0xA5A5_A5A0 && (hpm & PERSISTENCE_BIT) != 0 {
            let wprot = self.read_prph_unlocked(PREG_PRPH_WPROT_22000);
            if (wprot & PREG_WFPM_ACCESS) != 0 {
                return Err(String::from("AX200 persistence bit write-protected"));
            }
            self.write_prph_unlocked(HPM_DEBUG, hpm & !PERSISTENCE_BIT);
        }
        Ok(())
    }

    pub(super) fn sw_reset(&self) {
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_SW_RESET);
        cpu::busy_wait_us(5000);
    }

    pub(super) fn apm_init(&self) -> Result<(), String> {
        set_bits(
            self.mmio,
            CSR_GIO_CHICKEN_BITS,
            CSR_GIO_CHICKEN_BITS_L1A_NO_L0S_RX,
        );
        set_bits(self.mmio, CSR_DBG_HPET_MEM_REG, CSR_DBG_HPET_MEM_REG_VAL);
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_BIT_HAP_WAKE_L1A,
        );
        set_bits(self.mmio, CSR_GIO_REG, CSR_GIO_REG_VAL_L0S_DISABLED);
        set_bits(self.mmio, CSR_GP_CNTRL, CSR_GP_CNTRL_REG_FLAG_INIT_DONE);
        if !self.poll_bit(
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY,
            CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY,
            25_000,
        ) {
            return Err(String::from("AX200 APM clock stabilization timed out"));
        }
        Ok(())
    }

    pub(super) fn nic_config(&self) {
        let radio_type = (self.phy_sku >> FW_PHY_CFG_RADIO_TYPE_POS) & 0x3;
        let radio_step = (self.phy_sku >> FW_PHY_CFG_RADIO_STEP_POS) & 0x3;
        let radio_dash = (self.phy_sku >> FW_PHY_CFG_RADIO_DASH_POS) & 0x3;
        let mac_dash = self.hw_rev & 0x3;
        let mac_step = (self.hw_rev >> 2) & 0x3;

        let reg_val = (mac_step << CSR_HW_IF_CONFIG_REG_POS_MAC_STEP)
            | (mac_dash << CSR_HW_IF_CONFIG_REG_POS_MAC_DASH)
            | (radio_type << CSR_HW_IF_CONFIG_REG_POS_PHY_TYPE)
            | (radio_step << CSR_HW_IF_CONFIG_REG_POS_PHY_STEP)
            | (radio_dash << CSR_HW_IF_CONFIG_REG_POS_PHY_DASH);

        let mask = CSR_HW_IF_CONFIG_REG_MSK_MAC_DASH
            | CSR_HW_IF_CONFIG_REG_MSK_MAC_STEP
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_STEP
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_DASH
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_TYPE
            | CSR_HW_IF_CONFIG_REG_BIT_RADIO_SI
            | CSR_HW_IF_CONFIG_REG_BIT_MAC_SI;

        let cur = r32(self.mmio, CSR_HW_IF_CONFIG_REG);
        w32(self.mmio, CSR_HW_IF_CONFIG_REG, (cur & !mask) | reg_val);
    }

    pub(super) fn read_csr_mac(&self) -> Option<[u8; 6]> {
        for (reg0, reg1) in [
            (CSR_MAC_ADDR0_STRAP, CSR_MAC_ADDR1_STRAP),
            (CSR_MAC_ADDR0_OTP, CSR_MAC_ADDR1_OTP),
        ] {
            let w0 = r32(self.mmio, reg0);
            let w1 = r32(self.mmio, reg1);
            if (w0 == 0 && w1 == 0) || (w0 == 0xFFFF_FFFF && w1 == 0xFFFF_FFFF) {
                continue;
            }
            let b0 = w0.to_le_bytes();
            let b1 = w1.to_le_bytes();
            let mac = [b0[3], b0[2], b0[1], b0[0], b1[1], b1[0]];
            if mac != [0; 6] && mac != [0xFF; 6] && (mac[0] & 1) == 0 {
                return Some(mac);
            }
        }
        None
    }

    pub(super) fn rx_buf_phys(&self, idx: usize) -> u64 {
        self.rx_bufs_phys + (idx * RX_BUF_SIZE) as u64
    }

    pub(super) fn write_rx_free_desc(
        free_base: *mut u64,
        rx_bufs_phys: u64,
        free_slot: usize,
        rbid: usize,
    ) {
        let buf_phys = rx_bufs_phys + (rbid as u64) * (RX_BUF_SIZE as u64);
        unsafe {
            // Mark first packet header invalid before handing buffer back to RFH DMA.
            (buf_phys as *mut u32).write_volatile(FH_RSCSR_FRAME_INVALID.to_le());
            free_base
                .add(free_slot)
                .write_volatile((buf_phys | (rbid as u64 & 0x0FFF)).to_le());
        }
    }

    pub(super) fn prime_rx_ring_after_alive(&mut self) {
        if self.rfh_primed {
            return;
        }
        let free_base = self.rx_free_desc_phys as *mut u64;
        let rx_bufs_phys = self.rx_bufs_phys;
        let trg = self.rx_ring.prime(|free_slot, rbid| {
            Self::write_rx_free_desc(free_base, rx_bufs_phys, free_slot, rbid);
        });
        fence(Ordering::SeqCst);
        w32(self.mmio, RFH_Q0_FRBDCB_WIDX_TRG, trg);
        self.rfh_primed = true;
    }
}
