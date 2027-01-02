use crate::{cpu, pci, wifi, xhci};
use cranos_boot_info::BootInfo;
use cranos_runtime::wifi::init::WifiInitOutcome;

use super::state::Startup;

impl Startup {
    pub(super) fn step_xhci_background(&mut self, info: &BootInfo) {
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
        let _ = xhci::step_init_deferred(info.pml4_phys_addr, false, false);
    }

    pub(super) fn step_wifi_background(&mut self, info: &BootInfo, volumes_ready: bool) -> bool {
        advance_wifi_background(
            info,
            volumes_ready,
            &mut self.wifi_started,
            &mut self.wifi_done,
            &mut self.network,
        )
    }

    pub(super) fn waits_for_sticks(&mut self) -> bool {
        const LIMIT: u64 = 4_000_000_000;
        xhci::poll();
        let now = cpu::now_nanos();
        xhci::is_opening() && now < *self.sticks_until.get_or_insert(now + LIMIT)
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
