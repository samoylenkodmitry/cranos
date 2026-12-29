use super::super::*;

impl Ax200Hw {
    pub fn shutdown_dma(&mut self) {
        let view = self.irq_reg_view(false);
        self.irq.on_suspend(&view);
        w32(self.mmio, CSR_INT_MASK, 0);
        w32(self.mmio, CSR_INT, !0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);

        if self.nic_lock() {
            self.write_prph_unlocked(RFH_RXF_DMA_CFG, 0);
            for _ in 0..1000 {
                if (self.read_prph_unlocked(RFH_GEN_STATUS) & RFH_RXF_DMA_IDLE) != 0 {
                    break;
                }
                cpu::busy_wait_us(10);
            }
            self.nic_unlock();
        }

        clr_bits(
            self.mmio,
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
        );
        self.nic_locks = 0;

        set_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_PREPARE | CSR_HW_IF_CONFIG_REG_ENABLE_PME,
        );
        cpu::busy_wait_us(1000);
        clr_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        cpu::busy_wait_us(5000);
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_STOP_MASTER);
        let _ = self.poll_bit(
            CSR_RESET,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            2000,
        );
        clr_bits(self.mmio, CSR_GP_CNTRL, CSR_GP_CNTRL_REG_FLAG_INIT_DONE);
        self.sw_reset();
        w32(self.mmio, CSR_INT_MASK, 0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);
        pci::pci_disable_bus_master(self.pci_bus, self.pci_dev, self.pci_func);
        self.rx_ring.reset_empty();
        self.cmd_ring.reset();
        self.tx_ring.reset();
        self.rfh_primed = false;
        self.alive_ok = false;
        self.init_complete = false;
        let reset_view = self.irq_reg_view(false);
        self.irq.on_reset(&reset_view);
    }
}
