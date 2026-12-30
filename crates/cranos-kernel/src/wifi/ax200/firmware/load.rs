use super::super::*;

impl Ax200Hw {
    fn load_fw_sections(
        bank: FwSectionBank,
        sections: &[FwSection],
        target: &mut [u64; MAX_DRAM_ENTRY],
    ) -> Result<(), String> {
        if sections.len() > MAX_DRAM_ENTRY {
            let mut msg = String::with_capacity(64);
            write_ax200_fw_sections_err_into(sections.len(), MAX_DRAM_ENTRY, &mut msg);
            return Err(msg);
        }
        for (i, sec) in sections.iter().enumerate() {
            let phys = acquire_fw_section_dma(bank, i, sec.data.len())?;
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
        Self::load_fw_sections(FwSectionBank::Lmac, &fw.lmac_sections, &mut lmac_img)?;
        Self::load_fw_sections(FwSectionBank::Umac, &fw.umac_sections, &mut umac_img)?;
        Self::load_fw_sections(FwSectionBank::Paging, &fw.paging_sections, &mut virtual_img)?;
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
}
