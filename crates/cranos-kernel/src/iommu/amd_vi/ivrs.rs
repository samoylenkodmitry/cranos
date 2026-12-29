use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_iommu_ivhd_cap_err_into, write_iommu_ivhd_vendor_err_into, write_iommu_map_err_into,
};
use cranos_x86::acpi::{IvrsIvhdHeader, parse_ivrs_first_ivhd};
use cranos_x86::iommu::{
    AMD_MMIO_CONTROL_OFFSET, AMD_MMIO_EXT_FEATURES_OFFSET, AMD_MMIO_MAP_BYTES,
    AMD_MMIO_STATUS_OFFSET, IommuInfo,
};
use cranos_x86::pci::{AMD_VENDOR_ID, PCI_CAP_ID_SECDEV};

use super::super::pci_access::discover_nvidia_slot_funcs;
use super::super::state::mmio_rd64;
use crate::acpi;
use crate::pci::pci_read32;
use crate::ring0;

pub(in super::super) fn probe_ivrs_validated() -> Result<(IvrsIvhdHeader, u64, u64, u64), String> {
    let tbl = acpi::find_table_bytes(b"IVRS")
        .ok_or_else(|| String::from("ACPI IVRS table not advertised (AMD-Vi unavailable)"))?;
    let ivhd = parse_ivrs_first_ivhd(&tbl).map_err(|err| {
        let mut msg = String::new();
        err.write_message_into(&mut msg);
        msg
    })?;
    let (bus, dev, func) = ivhd.iommu_bdf;
    let vendor = (pci_read32(bus, dev, func, 0x00) & 0xFFFF) as u16;
    if vendor != AMD_VENDOR_ID {
        let mut msg = String::new();
        write_iommu_ivhd_vendor_err_into((bus, dev, func), vendor, &mut msg);
        return Err(msg);
    }
    let cap_id = (pci_read32(bus, dev, func, ivhd.cap_off) & 0xFF) as u8;
    if cap_id != PCI_CAP_ID_SECDEV {
        let mut msg = String::new();
        write_iommu_ivhd_cap_err_into(ivhd.cap_off, cap_id, &mut msg);
        return Err(msg);
    }
    ring0::map_mmio_uc(ivhd.mmio_base, AMD_MMIO_MAP_BYTES).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map AMD-Vi MMIO ", ivhd.mmio_base, e, &mut msg);
        msg
    })?;
    let (ctrl, status, efr) = unsafe {
        (
            mmio_rd64(ivhd.mmio_base, AMD_MMIO_CONTROL_OFFSET),
            mmio_rd64(ivhd.mmio_base, AMD_MMIO_STATUS_OFFSET),
            if ivhd.efr_supported {
                mmio_rd64(ivhd.mmio_base, AMD_MMIO_EXT_FEATURES_OFFSET)
            } else {
                0
            },
        )
    };
    let qemu_amdvi_devfn_quirk = crate::power::snapshot().is_hypervisor && ivhd.qemu_ivrs_oem;
    Ok((
        IvrsIvhdHeader {
            qemu_ivrs_oem: qemu_amdvi_devfn_quirk,
            ..ivhd
        },
        ctrl,
        status,
        efr,
    ))
}

/// Probes the firmware ACPI `IVRS` table and maps the primary AMD-Vi MMIO aperture uncached.
pub fn probe_ivrs() -> Result<IommuInfo, String> {
    let (ivhd, ctrl, status, efr) = probe_ivrs_validated()?;
    Ok(IommuInfo {
        ivrs_len: ivhd.ivrs_len,
        ivhd_type: ivhd.ivhd_type,
        devid: ivhd.devid,
        cap_off: ivhd.cap_off,
        mmio_base: ivhd.mmio_base,
        va_bits: ivhd.va_bits,
        pa_bits: ivhd.pa_bits,
        efr_supported: ivhd.efr_supported,
        ctrl,
        status,
        efr,
        qemu_amdvi_devfn_quirk: ivhd.qemu_ivrs_oem,
        gpu_funcs: discover_nvidia_slot_funcs(),
    })
}
