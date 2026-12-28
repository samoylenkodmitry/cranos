use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::InlinePciAddrList;
use cranos_runtime::pci_passthrough::{
    BarSpec, HostConfigBackend, MsiCapSpec, MsixCapSpec, PciAddress,
};

use crate::pci::{pci_read32, pci_write32};

/// Guest physical base of the virtual Bus-0 PCIe ECAM window (`1 MiB` for 32 devices x 8 funcs).
pub const VIRTUAL_ECAM_BASE: u64 = 0xF800_0000;
/// Size of the virtual Bus-0 PCIe ECAM window (`1 MiB`).
pub const VIRTUAL_ECAM_SIZE: u64 = 0x0010_0000;
/// Exclusive guest physical end of the virtual ECAM window.
pub const VIRTUAL_ECAM_END: u64 = VIRTUAL_ECAM_BASE + VIRTUAL_ECAM_SIZE;
/// AMD Family 10h+ `MSR_FAM10H_MMIO_CONF_BASE` exposing virtual ECAM even under `acpi=off`.
pub const MSR_FAM10H_MMIO_CONF_BASE: u32 = 0xC001_0058;
/// Encoded value for `MSR_FAM10H_MMIO_CONF_BASE`: `Enable=1`, `BusRange=0` (`1` bus = `1 MiB`).
pub const VIRTUAL_ECAM_MSR_VALUE: u64 = VIRTUAL_ECAM_BASE | 1;

pub(super) const VIRTUAL_GPU_DEV: u8 = 1;

pub(super) static NEXT_GPU_INSTANCE: AtomicU64 = AtomicU64::new(1);
pub(super) static ACTIVE_GPU_INSTANCE: AtomicU64 = AtomicU64::new(0);

pub(super) fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    ((pci_read32(bus, dev, func, aligned) >> shift) & 0xFFFF) as u16
}

pub(super) fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    let cur = pci_read32(bus, dev, func, aligned);
    let next = (cur & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
    pci_write32(bus, dev, func, aligned, next);
}

#[derive(Clone, Debug)]
pub(super) struct HostFuncMeta {
    pub(super) guest_addr: PciAddress,
    pub(super) host_addr: PciAddress,
    pub(super) bars: [Option<BarSpec>; 6],
    pub(super) msi: Option<MsiCapSpec>,
    pub(super) msix: Option<MsixCapSpec>,
    pub(super) ecam_phys: Option<u64>,
    pub(super) msix_table_mapped: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ActiveMsixTrap {
    pub(super) guest_addr: PciAddress,
    pub(super) bar_index: u8,
    pub(super) guest_base: u64,
    pub(super) host_base: u64,
    pub(super) trap_start: u64,
    pub(super) trap_end: u64,
    pub(super) table_start_in_bar: u64,
    pub(super) table_end_in_bar: u64,
    pub(super) writable: bool,
    pub(super) host_shared_mapped: bool,
}

pub(super) enum BackendKind {
    BareMetal(BareMetalPciBackend),
    Synthetic,
}

pub(super) struct BareMetalPciBackend {
    pub(super) allowed: InlinePciAddrList<8>,
    pub(super) may_reset: bool,
}

impl HostConfigBackend for BareMetalPciBackend {
    fn write_pci_command(&mut self, addr: PciAddress, cmd: u16) {
        if self.allowed.contains(&addr) {
            pci_write16(addr.bus, addr.dev, addr.func, 0x04, cmd);
        }
    }

    fn reset_function(&mut self, addr: PciAddress) -> bool {
        if !self.may_reset || !self.allowed.contains(&addr) {
            return false;
        }
        let result = crate::iommu::pcie_flr(addr.bus, addr.dev, addr.func);
        // A card that lives has its number, its command bits and its address again.
        let now = [0x00, 0x04, 0x10].map(|at| pci_read32(addr.bus, addr.dev, addr.func, at));
        crate::kprintln!(
            "[pci-passthrough] the guest resets {addr:?}: {result:?}, id, command, BAR0: {now:x?}"
        );
        result.is_ok()
    }
}

pub(super) struct NoopPciBackend;

impl HostConfigBackend for NoopPciBackend {
    fn write_pci_command(&mut self, _addr: PciAddress, _cmd: u16) {}
}

impl BackendKind {
    pub(super) fn as_bare_metal(&self) -> bool {
        matches!(self, Self::BareMetal(_))
    }
}

pub(super) struct ActiveGpuClaim(u64);

impl ActiveGpuClaim {
    pub(super) fn acquire() -> Result<Self, String> {
        let instance_id = NEXT_GPU_INSTANCE.fetch_add(1, Ordering::AcqRel);
        if ACTIVE_GPU_INSTANCE
            .compare_exchange(0, instance_id, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(String::from(
                "bare-metal GPU passthrough runtime already active",
            ));
        }
        Ok(Self(instance_id))
    }

    pub(super) fn into_id(self) -> u64 {
        let id = self.0;
        core::mem::forget(self);
        id
    }
}

impl Drop for ActiveGpuClaim {
    fn drop(&mut self) {
        let _ =
            ACTIVE_GPU_INSTANCE.compare_exchange(self.0, 0, Ordering::AcqRel, Ordering::Acquire);
    }
}
