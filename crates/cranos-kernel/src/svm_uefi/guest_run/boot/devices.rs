use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::clock_rate::Moment;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::{GUEST_MAC, GuestEthBridge};
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{NvmeBackend, VirtualNvme};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, FwCfg, HyperVState, VirtualCmos, VirtualHpet, WinPointerRouter,
};

use crate::kprintln;
use crate::svm::Uart16550;

use super::super::super::api::*;
use super::super::super::platform::*;
use super::super::super::processors::*;
use super::super::super::stored;

impl Guest<'_> {
    pub(super) fn build_boot_devices(
        &mut self,
        copy: Option<&Arc<stored::StoredGuest>>,
        all: &Processors,
        start: Moment,
    ) -> Result<(Apics, Box<UefiExecBox>), String> {
        let cfg = self.cfg;
        let boot_start_ns = start.ns;
        let fw_cfg_init = if copy.is_some() {
            FwCfg::new_restored(all.count() as u8)
        } else {
            let mut fc = FwCfg::new(&self.acpi_cfg);
            // Tell OVMF to reserve a 64-bit PCI MMIO window without colliding with our RAM.
            fc.add_file("opt/ovmf/X-PciMmio64Mb", b"2048\0".to_vec());
            fc
        };
        // SAFETY: this processor holds the lock of the guest, and no processor is inside of it.
        unsafe { all.power_on() };
        let apics = Apics::new(all.count(), self.tsc_hz);
        let mut exec = Box::new(UefiExecBox {
            pci: VirtualPciBus::new(),
            vbe: BochsVbe::new(),
            nvme: if copy.is_some() {
                VirtualNvme::new(0)
            } else {
                VirtualNvme::new_namespace_specs(self.disk.namespace_specs())
            },
            xhci: VirtualXhci::new(),
            e1000: VirtualE1000::new(self.net_lease.is_some() || cfg.agent_mode),
            eth_bridge: GuestEthBridge::new(GUEST_MAC),
            pointer_route: WinPointerRouter::new(),
            ioapic: VirtualIoapic::new(0),
            hpet: VirtualHpet::new(boot_start_ns),
            acpi_pm: AcpiPm::new(boot_start_ns),
            cmos: VirtualCmos::new(self.ram_layout, all.count() as u8),
            hyperv: HyperVState::new(boot_start_ns, self.tsc_hz),
            legacy: LegacyPcState::new(),
            uart: Uart16550::default(),
            fw_cfg: fw_cfg_init,
        });
        if cfg.network == GuestNetwork::NoCard {
            exec.pci.remove_network_card();
        }
        if let Some(copy) = copy {
            copy.load_devices(&mut exec, start)?;
        }
        Ok((apics, exec))
    }

    pub(super) fn publish_boot_status(
        &self,
        exec: &UefiExecBox,
        bochs_fb_gpa: u64,
        all: &Processors,
    ) {
        let cfg = self.cfg;
        let started_from = self.started_from;
        UEFI_ACPI_POWER_BUTTON_READY.store(exec.acpi_pm.power_button_enabled(), Ordering::Release);
        if self.warm_resets.count() == 0 {
            {
                let mut st = UEFI_STATUS.lock();
                *st = UefiStatus {
                    running: true,
                    firmware: String::from(self.fw_path),
                    disk: String::from(cfg.disk_spec.as_deref().unwrap_or("")),
                    mem_mib: self.mem_mib,
                    bochs_fb_gpa,
                    nvme_bar_gpa: exec.pci.nvme_bar(),
                    xhci_bar_gpa: exec.pci.xhci_bar(),
                    e1000_bar_gpa: exec.pci.e1000_bar(),
                    e1000_io_bar: exec.pci.e1000_io_bar(),
                    e1000_link_up: exec.e1000.link_up(),
                    net_lease_active: self.net_lease.is_some(),
                    net_lease_recoveries: self.net_recovery.recoveries(),
                    cow_cap_pages: self.disk.cow_cap_pages(),
                    started_from,
                    processors: all.count(),
                    copy_refused: self.copy_refused.clone(),
                    ..UefiStatus::default()
                };
            }
            kprintln!(
                "[uefi] starting AMD SVM UEFI VM from the {started_from} (fw='{}' {} KiB [nvram={} KiB], disk='{}' {} sectors, ram={} MiB, cow_cap={} pages / {} MiB, net_lease={})",
                self.fw_path,
                self.fw_bytes.len() / 1024,
                self.fw_varstore_len / 1024,
                cfg.disk_spec.as_deref().unwrap_or("none"),
                self.disk.total_sectors(),
                self.mem_mib,
                self.disk.cow_cap_pages(),
                (self.disk.cow_cap_pages() * 4) / 1024,
                self.net_lease.is_some()
            );
        } else {
            let mut st = UEFI_STATUS.lock();
            st.bochs_fb_gpa = bochs_fb_gpa;
            st.nvme_bar_gpa = exec.pci.nvme_bar();
            st.xhci_bar_gpa = exec.pci.xhci_bar();
            st.e1000_bar_gpa = exec.pci.e1000_bar();
            st.e1000_io_bar = exec.pci.e1000_io_bar();
            st.e1000_link_up = exec.e1000.link_up();
            st.e1000_tx_frames = 0;
            st.e1000_rx_frames = 0;
            st.e1000_irqs = 0;
            st.e1000_dhcp_acks = 0;
            st.e1000_arp_replies = 0;
            st.net_lease_active = self.net_lease.is_some();
            st.net_lease_recoveries = self.net_recovery.recoveries();
            st.tablet_active = false;
            st.tablet_reports = 0;
            st.xhci_cmds = 0;
            st.xhci_ep0 = 0;
            st.xhci_port_resets = 0;
            st.vbe_enabled = false;
            st.halted = false;
            st.warm_resets = self.warm_resets.count();
            st.last_reset_source.clear();
            if let Some(src) = self.warm_resets.last_source() {
                st.last_reset_source.push_str(src.as_str());
            }
        }
    }
}
