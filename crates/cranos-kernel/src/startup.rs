//! Secondary devices run on the bootstrap CPU, with a regular desktop pass
//! between probes. A configured boot can drain the same sequence before use.

use crate::{
    ahci, block, boot_trace::Trace, cpu, exfat, ext4, fat32, hda, iso9660, kprintln, net, ntfs,
    nvme, pci, ui::UiShared, wifi, xhci,
};
use cranos_boot_info::BootInfo;
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    write_startup_audio_summary_into, write_startup_input_summary_into,
    write_startup_storage_summary_into,
};
use cranos_runtime::wifi::init::WifiInitOutcome;

#[derive(Default)]
enum Probe {
    #[default]
    Disks,
    Sata,
    CoreVolumes,
    Audio,
    Ethernet,
    Usb {
        started: bool,
    },
    UsbVolumes,
    Models,
    Wifi,
    Done,
}

#[derive(Default)]
pub struct Startup {
    next: Probe,
    scan_models: bool,
    core_ready: bool,
    usb_disk_start: usize,
    sticks_until: Option<u64>,
    xhci_started: bool,
    xhci_none: bool,
    wifi_started: bool,
    wifi_done: bool,
    pub models_scanned: bool,
    pub ext4: usize,
    pub ntfs: usize,
    pub models: Vec<ext4::DiscoveredModel>,
    pub audio: bool,
    pub network: bool,
}

impl Startup {
    pub fn new(scan_models: bool, xhci_none: bool) -> Self {
        Self {
            scan_models,
            xhci_started: true,
            xhci_none,
            ..Self::default()
        }
    }

    pub fn pending(&self) -> bool {
        !matches!(self.next, Probe::Done)
    }

    /// Returns `true` once core NVMe/SATA volumes, audio, and wired Ethernet are live so
    /// DHCP and `BootAutostart` (including GPU-service pre-warm) overlap with slow xHCI USB
    /// enumeration and Wi-Fi firmware load.
    pub fn core_ready(&self) -> bool {
        self.core_ready
    }

    pub fn step(&mut self, info: &BootInfo, trace: &mut Trace) {
        self.step_with(info, trace, false);
    }

    pub fn drain(&mut self, info: &BootInfo, trace: &mut Trace) {
        while self.pending() {
            self.step_with(info, trace, true);
        }
    }

    fn step_xhci_background(&mut self, info: &BootInfo) {
        if self.xhci_none {
            return;
        }
        if !self.xhci_started {
            self.xhci_started = true;
            if xhci::begin_init(pci::devices()) {
                self.xhci_none = true;
                return;
            }
        }
        let allow_wifi = self.core_ready;
        let wifi_started = &mut self.wifi_started;
        let wifi_done = &mut self.wifi_done;
        let network = &mut self.network;
        let mut on_idle = || {
            if allow_wifi {
                let _ = advance_wifi_background(info, false, wifi_started, wifi_done, network);
            }
        };
        let _ = xhci::step_init_deferred_with_idle(
            info.pml4_phys_addr,
            false,
            false,
            Some(&mut on_idle),
        );
    }

    fn step_wifi_background(&mut self, info: &BootInfo, volumes_ready: bool) -> bool {
        advance_wifi_background(
            info,
            volumes_ready,
            &mut self.wifi_started,
            &mut self.wifi_done,
            &mut self.network,
        )
    }

    fn step_with(&mut self, info: &BootInfo, trace: &mut Trace, blocking_settle: bool) {
        self.next = match self.next {
            Probe::Disks => {
                self.step_xhci_background(info);
                let first = nvme::disk_count();
                let all = nvme::add_late_disks();
                if nvme::disk_count() > first {
                    fat32::init(first);
                }
                if all { Probe::Sata } else { Probe::Disks }
            }
            Probe::Sata => {
                self.step_xhci_background(info);
                // NVMe (0..nvme) and SATA (nvme..nvme+sata) stay at fixed block indices;
                // USB disks append at `usb_disk_start` after xHCI finishes.
                ahci::init(info.pml4_phys_addr);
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
                trace.mark("core_volumes");
                Probe::Audio
            }
            Probe::Audio => {
                self.step_xhci_background(info);
                self.audio = hda::init(info.pml4_phys_addr);
                trace.mark("audio");
                Probe::Ethernet
            }
            Probe::Ethernet => {
                self.step_xhci_background(info);
                let wired = net::init(info.pml4_phys_addr, info);
                self.network |= wired;
                self.core_ready = true;
                let _ = self.step_wifi_background(info, false);
                trace.mark("ethernet");
                Probe::Usb {
                    started: self.xhci_started,
                }
            }
            Probe::Usb { started } => {
                let wifi_progressed = self.step_wifi_background(info, false);
                let xhci_sleep = blocking_settle && !wifi_progressed;
                let usb_done = if self.xhci_none {
                    true
                } else if !started && !self.xhci_started {
                    self.xhci_started = true;
                    if xhci::begin_init(pci::devices()) {
                        self.xhci_none = true;
                        true
                    } else {
                        let wifi_started = &mut self.wifi_started;
                        let wifi_done = &mut self.wifi_done;
                        let network = &mut self.network;
                        let mut on_idle = || {
                            let _ = advance_wifi_background(
                                info,
                                false,
                                wifi_started,
                                wifi_done,
                                network,
                            );
                        };
                        xhci::step_init_with_idle(info.pml4_phys_addr, xhci_sleep, &mut on_idle)
                    }
                } else {
                    let wifi_started = &mut self.wifi_started;
                    let wifi_done = &mut self.wifi_done;
                    let network = &mut self.network;
                    let mut on_idle = || {
                        let _ =
                            advance_wifi_background(info, false, wifi_started, wifi_done, network);
                    };
                    xhci::step_init_with_idle(info.pml4_phys_addr, xhci_sleep, &mut on_idle)
                };
                if usb_done {
                    trace.mark("usb");
                    Probe::UsbVolumes
                } else {
                    Probe::Usb { started: true }
                }
            }
            Probe::UsbVolumes => {
                if self.waits_for_sticks() {
                    return;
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
            Probe::Wifi => {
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
                        WifiInitOutcome::Progressed | WifiInitOutcome::Waiting { .. } => {
                            Probe::Wifi
                        }
                    }
                }
            }
            Probe::Done => return,
        };
    }

    fn waits_for_sticks(&mut self) -> bool {
        const LIMIT: u64 = 4_000_000_000;
        xhci::poll();
        let now = cpu::now_nanos();
        xhci::is_opening() && now < *self.sticks_until.get_or_insert(now + LIMIT)
    }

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

    pub fn load_root(s: &mut UiShared) {
        crate::files_ui::load_first(s);
    }
}

fn advance_wifi_background(
    info: &BootInfo,
    volumes_ready: bool,
    wifi_started: &mut bool,
    wifi_done: &mut bool,
    network: &mut bool,
) -> bool {
    if !*wifi_started {
        *wifi_started = true;
        if wifi::begin_init(info.pml4_phys_addr, info.airgap_mode != 0) {
            *wifi_done = true;
            return false;
        }
        return true;
    }
    if *wifi_done {
        return false;
    }
    match wifi::step_init(volumes_ready, false) {
        WifiInitOutcome::Done { ready } => {
            *network |= ready;
            *wifi_done = true;
            true
        }
        WifiInitOutcome::Progressed => true,
        WifiInitOutcome::Waiting { .. } => false,
    }
}
