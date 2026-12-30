use super::super::*;

impl Ax200Hw {
    pub(in crate::wifi::ax200) fn poll_bit(
        &self,
        reg: usize,
        bits: u32,
        mask: u32,
        timeout_us: u64,
    ) -> bool {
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

    pub(in crate::wifi::ax200) fn read_prph_unlocked(&self, addr: u32) -> u32 {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_RADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        r32(self.mmio, HBUS_TARG_PRPH_RDAT)
    }

    pub(in crate::wifi::ax200) fn write_prph_unlocked(&self, addr: u32, val: u32) {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_WADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        w32(self.mmio, HBUS_TARG_PRPH_WDAT, val);
    }

    pub(in crate::wifi::ax200) fn nic_lock(&mut self) -> bool {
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

    pub(in crate::wifi::ax200) fn nic_unlock(&mut self) {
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

    pub(in crate::wifi::ax200) fn clear_persistence_bit(&self) -> Result<(), String> {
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

    pub(in crate::wifi::ax200) fn sw_reset(&self) {
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_SW_RESET);
        cpu::busy_wait_us(5000);
    }

    pub(in crate::wifi::ax200) fn apm_init(&self) -> Result<(), String> {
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

    pub(in crate::wifi::ax200) fn nic_config(&self) {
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

    pub(in crate::wifi::ax200) fn read_csr_mac(&self) -> Option<[u8; 6]> {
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

    pub(in crate::wifi::ax200) fn rx_buf_phys(&self, idx: usize) -> u64 {
        self.rx_bufs_phys + (idx * RX_BUF_SIZE) as u64
    }

    pub(in crate::wifi::ax200) fn write_rx_free_desc(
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

    pub(in crate::wifi::ax200) fn prime_rx_ring_after_alive(&mut self) {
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
