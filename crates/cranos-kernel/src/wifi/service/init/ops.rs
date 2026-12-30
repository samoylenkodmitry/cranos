use alloc::string::String;

use cranos_runtime::wifi::init::{FirmwareStep, WifiInitOps, WifiInitScheduler};

use crate::wifi::ax200::{Ax200Hw, Ax200PciProbe};
use crate::wifi::firmware::{FirmwareLoadProgress, IncrementalFirmwareLoader, ParsedFirmware};
use crate::{cpu, kprintln};

use super::super::types::WIFI_INIT_ERROR;

const FW_DECODE_BUDGET_NS: u64 = 2_000_000;

pub(in crate::wifi::service) struct KernelWifiInitOps {
    probe: Option<Ax200PciProbe>,
    loader: IncrementalFirmwareLoader,
    fw: Option<ParsedFirmware>,
    pub(in crate::wifi::service) hw: Option<Ax200Hw>,
}

impl KernelWifiInitOps {
    pub(super) fn new(probe: Ax200PciProbe) -> Self {
        Self {
            probe: Some(probe),
            loader: IncrementalFirmwareLoader::new(),
            fw: None,
            hw: None,
        }
    }
}

impl WifiInitOps for KernelWifiInitOps {
    fn step_firmware(&mut self, volumes_ready: bool) -> FirmwareStep {
        match self
            .loader
            .step(cpu::now_nanos, FW_DECODE_BUDGET_NS, volumes_ready)
        {
            Ok(FirmwareLoadProgress::Deferred) => FirmwareStep::Deferred,
            Ok(FirmwareLoadProgress::More) => FirmwareStep::More,
            Ok(FirmwareLoadProgress::Ready(fw)) => {
                let Some(probe) = self.probe.take() else {
                    return FirmwareStep::Failed(String::from("AX200 PCI probe missing"));
                };
                match Ax200Hw::from_probe_and_firmware(probe, &fw) {
                    Ok(hw) => {
                        self.hw = Some(hw);
                        self.fw = Some(fw);
                        FirmwareStep::Ready
                    }
                    Err(err) => FirmwareStep::Failed(err),
                }
            }
            Err(err) => FirmwareStep::Failed(err),
        }
    }

    fn request_hw_ready(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.request_hw_ready();
        }
    }

    fn poll_hw_ready(&mut self) -> bool {
        self.hw.as_ref().is_some_and(Ax200Hw::poll_hw_ready)
    }

    fn disable_link_pwr_mgmt(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.disable_link_pwr_mgmt();
        }
    }

    fn request_prepare(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.request_prepare();
        }
    }

    fn start_sw_reset(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_ref() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.start_sw_reset()
    }

    fn start_firmware_load(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        let Some(fw) = self.fw.take() else {
            return Err(String::from("AX200 parsed firmware missing"));
        };
        hw.start_firmware_load(&fw)
    }

    fn poll_alive(&mut self) -> Result<bool, String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        Ok(hw.poll_alive_once())
    }

    fn alive_timeout_error(&mut self) -> String {
        self.hw.as_ref().map_or_else(
            || String::from("AX200 firmware ALIVE timeout"),
            Ax200Hw::alive_timeout_error,
        )
    }

    fn send_init_cmds(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.send_init_cmds()
    }

    fn poll_init_complete(&mut self) -> Result<bool, String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        Ok(hw.poll_init_complete_once())
    }

    fn finish_mvm(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.finish_mvm_init()
    }

    fn on_failed(&mut self, err: String) {
        if let Some(mut hw) = self.hw.take() {
            hw.shutdown_dma();
        }
        self.fw = None;
        kprintln!("[wifi] AX200 initialization failed: {err}");
        *WIFI_INIT_ERROR.lock() = Some(err);
    }
}

pub(in crate::wifi::service) struct WifiInitState {
    pub(super) scheduler: WifiInitScheduler,
    pub(in crate::wifi::service) ops: KernelWifiInitOps,
}
