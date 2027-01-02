use crate::{boot_trace::Trace, ext4, ui::UiShared};
use cranos_boot_info::BootInfo;

#[derive(Default)]
pub(super) enum Probe {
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
    pub(super) next: Probe,
    pub(super) scan_models: bool,
    pub(super) core_ready: bool,
    pub(super) usb_disk_start: usize,
    pub(super) sticks_until: Option<u64>,
    pub(super) xhci_started: bool,
    pub(super) xhci_none: bool,
    pub(super) wifi_started: bool,
    pub(super) wifi_done: bool,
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

    pub(crate) fn step_xhci_early(&mut self, info: &BootInfo) {
        self.step_xhci_background(info);
    }

    pub fn load_root(s: &mut UiShared) {
        crate::files_ui::load_first(s);
    }
}
