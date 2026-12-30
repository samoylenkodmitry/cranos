use super::super::*;

impl Ax200Hw {
    pub(in crate::wifi::ax200) fn irq_reg_view(&self, sw_rx_pending: bool) -> Ax200IrqRegView {
        Ax200IrqRegView {
            mmio: self.mmio,
            rx_stat_phys: self.rx_stat_phys,
            rx_used_cur: self.rx_ring.used_cur(),
            rfh_primed: self.rfh_primed,
            sw_rx_pending: sw_rx_pending || !self.deferred_events.is_empty(),
        }
    }

    pub fn has_pending_rx_in_ram(&self) -> bool {
        self.irq_reg_view(false).has_pending_rx_descriptor()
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

    // Enables PCI MSI on AX200 after firmware ALIVE & MVM initialization completes, keeping
    // `CSR_INT_MASK = 0` during active polling and arming only for BSP idle sleeps.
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
}
