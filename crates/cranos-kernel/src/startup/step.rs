use crate::{
    ahci, block, boot_trace::Trace, cpu, exfat, ext4, fat32, hda, iso9660, kprintln, net, ntfs,
    nvme, pci, wifi, xhci,
};
use cranos_boot_info::BootInfo;
use cranos_runtime::wifi::init::WifiInitOutcome;

use super::state::{Probe, Startup};

impl Startup {
    pub(super) fn step_with(&mut self, info: &BootInfo, trace: &mut Trace, blocking_settle: bool) {
        self.next = match self.next {
            Probe::Disks => {
                self.step_xhci_background(info);
                let first = nvme::disk_count();
                let all = nvme::add_late_disks();
                if nvme::disk_count() > first {
                    fat32::init(first);
                }
                self.step_xhci_background(info);
                if all { Probe::Sata } else { Probe::Disks }
            }
            Probe::Sata => {
                self.step_xhci_background(info);
                // NVMe (0..nvme) and SATA (nvme..nvme+sata) stay at fixed block indices;
                // USB disks append at `usb_disk_start` after xHCI finishes.
                ahci::init(info.pml4_phys_addr);
                self.step_xhci_background(info);
                trace.mark("sata");
                Probe::CoreVolumes
            }
            Probe::CoreVolumes => {
                self.step_xhci_background(info);
                let named = crate::storage_bridge::refresh_partitions();
                self.ext4 = ext4::init(named.ext4);
                self.ntfs = ntfs::init(named.ntfs);
                let _ = exfat::init(named.exfat);
                self.usb_disk_start = nvme::disk_count() + ahci::disk_count();
                self.step_xhci_background(info);
                trace.mark("core_volumes");
                Probe::Audio
            }
            Probe::Audio => {
                self.step_xhci_background(info);
                self.audio = hda::init(info.pml4_phys_addr);
                self.step_xhci_background(info);
                trace.mark("audio");
                Probe::Ethernet
            }
            Probe::Ethernet => {
                self.step_xhci_background(info);
                let wired = net::init(info.pml4_phys_addr, info);
                self.network |= wired;
                self.core_ready = true;
                self.step_xhci_background(info);
                let _ = self.step_wifi_background(info, false);
                trace.mark("ethernet");
                Probe::Usb {
                    started: self.xhci_started,
                }
            }
            Probe::Usb { started } => self.step_usb(info, trace, started, blocking_settle),
            Probe::UsbVolumes => self.step_usb_volumes(info, trace),
            Probe::Models => {
                let t0 = cpu::now_nanos();
                self.models = ext4::discover_models();
                self.models_scanned = true;
                net::record_boot_gguf_scan_us(cpu::now_nanos().saturating_sub(t0) / 1_000);
                crate::model_loader::note_models_scanned_at_boot();
                trace.mark("discovery");
                let _ = self.step_wifi_background(info, true);
                Probe::Wifi
            }
            Probe::Wifi => self.step_wifi(info, trace, blocking_settle),
            Probe::Done => return,
        };
    }

    fn step_usb(
        &mut self,
        info: &BootInfo,
        trace: &mut Trace,
        started: bool,
        blocking_settle: bool,
    ) -> Probe {
        let mut usb_done = if self.xhci_none {
            true
        } else if !started && !self.xhci_started {
            self.xhci_started = true;
            if xhci::begin_init(pci::devices()) {
                self.xhci_none = true;
                true
            } else {
                xhci::step_init(info.pml4_phys_addr, false)
            }
        } else {
            xhci::step_init(info.pml4_phys_addr, false)
        };
        if !usb_done {
            let wifi_progressed = self.step_wifi_background(info, false);
            if blocking_settle && !wifi_progressed && !self.xhci_none {
                usb_done = xhci::step_init(info.pml4_phys_addr, true);
            }
        }
        if usb_done {
            trace.mark("usb");
            Probe::UsbVolumes
        } else {
            Probe::Usb { started: true }
        }
    }

    fn step_usb_volumes(&mut self, info: &BootInfo, trace: &mut Trace) -> Probe {
        if self.waits_for_sticks() {
            return Probe::UsbVolumes;
        }
        let late = crate::storage_bridge::refresh_partitions();
        self.ext4 += ext4::add_volumes(late.ext4);
        self.ntfs += ntfs::add_volumes(late.ntfs);
        let _ = exfat::add_volumes(late.exfat);
        if block::disk_count() > self.usb_disk_start {
            if let Some(number) = crate::storage_bridge::free_ext4_number() {
                // `sticks` shows these disks to a person.
                ext4::scan_additional_disks(self.usb_disk_start, number);
            }
            let exfat_start = crate::storage_bridge::free_exfat_number()
                .unwrap_or_else(crate::storage_bridge::safe_usb_exfat_start);
            let _ = exfat::scan_additional_disks(self.usb_disk_start, exfat_start);
        }
        let exfat = exfat::volume_count();
        let iso = iso9660::init(info);
        kprintln!(
            "[storage] usb_disks={} exfat={} iso={} ventoy={}",
            xhci::attached_count(),
            exfat,
            iso,
            iso9660::ventoy_status()
        );
        trace.mark("volumes");
        if self.scan_models {
            Probe::Models
        } else {
            trace.mark("discovery");
            Probe::Wifi
        }
    }

    fn step_wifi(&mut self, info: &BootInfo, trace: &mut Trace, blocking_settle: bool) -> Probe {
        if !self.wifi_started {
            self.wifi_started = true;
            if wifi::begin_init(info.pml4_phys_addr, info.airgap_mode != 0) {
                self.wifi_done = true;
            }
        }
        if self.wifi_done {
            trace.mark("network");
            Probe::Done
        } else {
            match wifi::step_init(true, blocking_settle) {
                WifiInitOutcome::Done { ready } => {
                    self.network |= ready;
                    self.wifi_done = true;
                    trace.mark("network");
                    Probe::Done
                }
                WifiInitOutcome::Progressed | WifiInitOutcome::Waiting { .. } => Probe::Wifi,
            }
        }
    }
}
