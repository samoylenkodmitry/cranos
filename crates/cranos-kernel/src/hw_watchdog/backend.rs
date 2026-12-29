use cranos_boot_info::watchdog::{
    I6300ESB_DEVICE_ID, I6300ESB_VENDOR_ID, WatchdogError, arm_i6300esb, clear_i6300esb_fired_flag,
    disarm_i6300esb, i6300esb_bar0_mmio_base, pet_i6300esb, probe_i6300esb,
};
use cranos_boot_info::wdat::{
    WdatTable, arm_wdat, clear_wdat_status, disarm_wdat, pet_wdat, probe_wdat,
};

use super::io::{KernelI6300Esb, KernelWdatIo};
use crate::{acpi, kprintln, pci, ring0};

#[allow(clippy::large_enum_variant)]
pub(super) enum HardwareWatchdog {
    I6300Esb(KernelI6300Esb),
    AcpiWdat(WdatTable),
}

pub(super) struct ProbeSummary {
    pub(super) armed: bool,
    pub(super) reboot_enabled: bool,
    pub(super) fired_prev: bool,
}

impl HardwareWatchdog {
    pub(super) const fn kind(&self) -> &'static str {
        match self {
            Self::I6300Esb(_) => "i6300esb",
            Self::AcpiWdat(_) => "acpi-wdat",
        }
    }

    pub(super) const fn pci_bdf(&self) -> Option<(u8, u8, u8)> {
        match self {
            Self::I6300Esb(esb) => Some((esb.bus, esb.dev, esb.func)),
            Self::AcpiWdat(table) => table.pci_bdf(),
        }
    }

    pub(super) fn probe(&mut self) -> Result<ProbeSummary, WatchdogError> {
        match self {
            Self::I6300Esb(esb) => probe_i6300esb(esb).map(|p| ProbeSummary {
                armed: p.armed,
                reboot_enabled: p.reboot_enabled,
                fired_prev: p.fired_prev,
            }),
            Self::AcpiWdat(table) => probe_wdat(table, &mut KernelWdatIo).map(|p| ProbeSummary {
                armed: p.armed,
                reboot_enabled: p.reboot_enabled,
                fired_prev: p.fired_prev,
            }),
        }
    }

    pub(super) fn arm(&mut self, timeout_secs: u32) -> Result<u32, WatchdogError> {
        match self {
            Self::I6300Esb(esb) => arm_i6300esb(esb, timeout_secs).map(|_| timeout_secs),
            Self::AcpiWdat(table) => arm_wdat(table, &mut KernelWdatIo, timeout_secs)
                .map(|info| info.actual_timeout_secs),
        }
    }

    pub(super) fn pet(&mut self, clear_fired_flag: bool) {
        match self {
            Self::I6300Esb(esb) => pet_i6300esb(esb, clear_fired_flag),
            Self::AcpiWdat(table) => pet_wdat(table, &mut KernelWdatIo, clear_fired_flag),
        }
    }

    pub(super) fn clear_fired_flag(&mut self) {
        match self {
            Self::I6300Esb(esb) => clear_i6300esb_fired_flag(esb),
            Self::AcpiWdat(table) => clear_wdat_status(table, &mut KernelWdatIo),
        }
    }

    pub(super) fn disarm(&mut self) -> Result<(), WatchdogError> {
        match self {
            Self::I6300Esb(esb) => disarm_i6300esb(esb),
            Self::AcpiWdat(table) => disarm_wdat(table, &mut KernelWdatIo),
        }
    }
}

pub(super) fn discover_device() -> Option<HardwareWatchdog> {
    if let Some(d) = pci::devices()
        .iter()
        .find(|d| d.vendor == I6300ESB_VENDOR_ID && d.device == I6300ESB_DEVICE_ID)
    {
        let bar0 = pci::pci_read32(d.bus, d.dev, d.func, 0x10);
        if let Some(mmio_base) = i6300esb_bar0_mmio_base(bar0) {
            match ring0::map_mmio_uc(mmio_base, 0x1000) {
                Ok(()) => {
                    return Some(HardwareWatchdog::I6300Esb(KernelI6300Esb {
                        bus: d.bus,
                        dev: d.dev,
                        func: d.func,
                        mmio_base,
                    }));
                }
                Err(err) => {
                    kprintln!(
                        "[watchdog] Failed to map Intel 6300ESB MMIO {:#x}: {}",
                        mmio_base,
                        err
                    );
                }
            }
        } else {
            kprintln!(
                "[watchdog] Intel 6300ESB @ {:02x}:{:02x}.{} has invalid BAR0={:#010x}; ignoring",
                d.bus,
                d.dev,
                d.func,
                bar0
            );
        }
    }

    let wdat_bytes = acpi::find_table_bytes(b"WDAT")?;
    let Some(table) = WdatTable::parse(&wdat_bytes) else {
        kprintln!("[watchdog] ACPI WDAT table rejected by validator; ignoring");
        return None;
    };
    let (pages, page_count) = table.collect_mmio_pages();
    for &page in &pages[..page_count] {
        if let Err(err) = ring0::map_mmio_uc(page, 0x1000) {
            kprintln!(
                "[watchdog] Failed to map ACPI WDAT MMIO page {:#x}: {}",
                page,
                err
            );
            return None;
        }
    }
    Some(HardwareWatchdog::AcpiWdat(table))
}
