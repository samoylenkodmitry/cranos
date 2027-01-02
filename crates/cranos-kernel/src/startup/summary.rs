use crate::{fat32, hda, nvme, xhci};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    write_startup_audio_summary_into, write_startup_input_summary_into,
    write_startup_storage_summary_into,
};

use super::state::{Probe, Startup};

impl Startup {
    pub fn input_summary(&self) -> String {
        let scanning = matches!(
            self.next,
            Probe::Disks
                | Probe::Sata
                | Probe::CoreVolumes
                | Probe::Audio
                | Probe::Ethernet
                | Probe::Usb { .. }
        );
        if scanning {
            return String::from("Scanning USB + PS/2");
        }
        let mut out = String::with_capacity(48);
        let (ctrls, hids) = (xhci::controller_count(), xhci::hid_device_count());
        write_startup_input_summary_into(false, ctrls, hids, &mut out);
        out
    }

    pub fn storage_summary(&self) -> String {
        let (nvme, esp) = (nvme::disk_count(), fat32::esp_count());
        let mut out = String::with_capacity(64);
        write_startup_storage_summary_into(
            self.pending(),
            nvme,
            self.ext4,
            self.ntfs,
            esp,
            &mut out,
        );
        out
    }

    pub fn audio_summary(&self) -> String {
        let pending = self.pending();
        if pending {
            return String::from("Checking audio");
        }
        if !self.audio {
            return String::from("No HDA audio");
        }
        let line = hda::summary_line();
        let mut out = String::with_capacity(16 + line.len());
        write_startup_audio_summary_into(false, true, &line, &mut out);
        out
    }
}
