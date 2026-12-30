use super::super::*;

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

        let dma = acquire_ring_dma_pool()?;
        let ctxt_info_phys = dma.ctxt_info_phys;
        let rx_free_desc_phys = dma.rx_free_desc_phys;
        let rx_used_desc_phys = dma.rx_used_desc_phys;
        let rx_stat_phys = dma.rx_stat_phys;
        let rx_bufs_phys = dma.rx_bufs_phys;
        let [txq0, txq1] = dma.txq;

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

    pub(in crate::wifi::ax200) fn has_api(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.ucode_api.len() && (self.ucode_api[word] & (1u32 << (bit % 32))) != 0
    }

    pub(in crate::wifi::ax200) fn has_capa(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.enabled_capa.len() && (self.enabled_capa[word] & (1u32 << (bit % 32))) != 0
    }

    pub(in crate::wifi::ax200) fn lookup_cmd_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_cmd_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }

    pub(in crate::wifi::ax200) fn lookup_notif_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_notif_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }
}
