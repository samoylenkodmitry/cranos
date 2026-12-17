//! Secondary devices run on the bootstrap CPU, with a regular desktop pass
//! between probes. A configured boot can drain the same sequence before use.

use crate::{
    ahci, boot_trace::Trace, desktop, exfat, ext4, hda, iso9660, kprintln, net, ntfs, pci,
    ui::UiShared, xhci,
};
use cranos_boot_info::BootInfo;

#[derive(Default)]
enum Probe {
    #[default]
    Sata,
    Usb {
        started: bool,
    },
    Volumes,
    Models,
    Audio,
    Network,
    Done,
}

#[derive(Default)]
pub struct Startup {
    next: Probe,
    scan_models: bool,
    pub models_scanned: bool,
    pub ext4: usize,
    pub ntfs: usize,
    pub models: Vec<ext4::DiscoveredModel>,
    pub audio: bool,
    pub network: bool,
}

impl Startup {
    pub fn new(scan_models: bool) -> Self {
        Self {
            scan_models,
            ..Self::default()
        }
    }

    pub fn pending(&self) -> bool {
        !matches!(self.next, Probe::Done)
    }

    pub fn step(&mut self, info: &BootInfo, trace: &mut Trace) {
        self.step_with(info, trace, false);
    }

    pub fn drain(&mut self, info: &BootInfo, trace: &mut Trace) {
        while self.pending() {
            self.step_with(info, trace, true);
        }
    }

    fn step_with(&mut self, info: &BootInfo, trace: &mut Trace, blocking_settle: bool) {
        self.next = match self.next {
            Probe::Sata => {
                // The block layer numbers SATA before USB. Discover every
                // controller before a filesystem retains a disk index.
                ahci::init(info.pml4_phys_addr);
                trace.mark("sata");
                Probe::Usb { started: false }
            }
            Probe::Usb { started } => {
                if !started && xhci::begin_init(pci::devices()) {
                    trace.mark("usb");
                    Probe::Volumes
                } else if xhci::step_init(info.pml4_phys_addr, blocking_settle) {
                    trace.mark("usb");
                    Probe::Volumes
                } else {
                    Probe::Usb { started: true }
                }
            }
            Probe::Volumes => {
                self.ntfs = ntfs::init();
                self.ext4 = ext4::init();
                let exfat = exfat::init();
                let iso = iso9660::init(info);
                kprintln!(
                    "[storage] usb_disks={} exfat={} iso={} ventoy={}",
                    xhci::disk_count(),
                    exfat,
                    iso,
                    iso9660::ventoy_status()
                );
                trace.mark("volumes");
                if self.scan_models {
                    Probe::Models
                } else {
                    trace.mark("discovery");
                    Probe::Audio
                }
            }
            Probe::Models => {
                self.models = ext4::discover_models();
                self.models_scanned = true;
                trace.mark("discovery");
                Probe::Audio
            }
            Probe::Audio => {
                self.audio = hda::init(info.pml4_phys_addr);
                trace.mark("audio");
                Probe::Network
            }
            Probe::Network => {
                // No remote clients see a partially mounted catalog.
                let wired = net::init(info.pml4_phys_addr, info);
                let wireless = crate::wifi::init(info.pml4_phys_addr, info.airgap_mode != 0);
                self.network = wired || wireless;
                trace.mark("network");
                Probe::Done
            }
            Probe::Done => return,
        };
    }

    pub fn input_summary(&self) -> String {
        if matches!(self.next, Probe::Sata | Probe::Usb { .. }) {
            return String::from("Scanning USB + PS/2");
        }
        format!(
            "{} xHCI ctrl / {} USB HID + PS/2",
            xhci::controller_count(),
            xhci::hid_device_count()
        )
    }

    pub fn storage_summary(&self, nvme: usize, esp: usize) -> String {
        if self.pending() {
            return format!("{nvme} NVMe / {esp} ESP / scanning volumes");
        }
        format!(
            "{nvme} NVMe / {} ext4 / {} NTFS / {esp} ESP",
            self.ext4, self.ntfs
        )
    }

    pub fn audio_summary(&self) -> String {
        if self.pending() {
            String::from("Checking audio")
        } else if self.audio {
            format!("Intel HDA ({})", hda::summary_line())
        } else {
            String::from("No HDA audio")
        }
    }

    pub fn load_root(s: &mut UiShared) {
        if s.files.current_path == "vol0:/"
            && s.files.search_query.is_empty()
            && let Ok(entries) = desktop::list_any_dir("vol0:/")
        {
            s.files.entries = entries;
            s.files.status = format!("{} item(s)", s.files.entries.len());
        }
    }
}
