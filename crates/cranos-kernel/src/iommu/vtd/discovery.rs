use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_iommu_map_err_into, write_iommu_vtd_unresponsive_err_into,
};
use cranos_x86::iommu::{
    DmarDrhd, DmarTable, PciDeviceTarget, VTD_REG_CAP, VTD_REG_ECAP, VTD_REG_GSTS, VTD_REG_VER,
    VtdDriverUnitConfig, VtdInfo, VtdRegSnapshot, VtdUnitInfo, parse_dmar,
    select_vtd_drhd_index_for_bdf_with_bridges, validate_vtd_unit_for_driver_isolation,
};

use crate::acpi;
use crate::ring0;

use super::super::pci_access::pci_bridge_bus_range;
use super::super::state::{mmio_rd32, mmio_rd64};

fn probe_single_drhd_regs(drhd: &DmarDrhd) -> Result<VtdRegSnapshot, String> {
    let map_len = drhd.size_bytes.clamp(4096, 64 * 1024);
    ring0::map_mmio_uc(drhd.register_base, map_len).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map Intel VT-d DRHD MMIO ", drhd.register_base, e, &mut msg);
        msg
    })?;
    let regs = unsafe {
        VtdRegSnapshot {
            ver: mmio_rd32(drhd.register_base, VTD_REG_VER),
            cap: mmio_rd64(drhd.register_base, VTD_REG_CAP),
            ecap: mmio_rd64(drhd.register_base, VTD_REG_ECAP),
            gsts: mmio_rd32(drhd.register_base, VTD_REG_GSTS),
        }
    };
    if regs.ver == 0 || regs.ver == 0xFFFF_FFFF || regs.cap == u64::MAX {
        let mut msg = String::new();
        write_iommu_vtd_unresponsive_err_into(drhd.register_base, regs.ver, regs.cap, &mut msg);
        return Err(msg);
    }
    Ok(regs)
}

fn probe_dmar_regs(table: &DmarTable, regs_out: &mut Vec<VtdRegSnapshot>) -> Result<(), String> {
    regs_out.clear();
    regs_out.reserve(table.drhds.len());
    for drhd in &table.drhds {
        regs_out.push(probe_single_drhd_regs(drhd)?);
    }
    Ok(())
}

pub(in super::super) fn check_dmar_present() -> Result<(DmarTable, Vec<VtdRegSnapshot>), String> {
    let tbl = acpi::find_table_bytes(b"DMAR")
        .ok_or_else(|| String::from("ACPI DMAR table not advertised (Intel VT-d unavailable)"))?;
    let table = parse_dmar(&tbl)?;
    let mut regs = Vec::with_capacity(table.drhds.len());
    probe_dmar_regs(&table, &mut regs)?;
    Ok((table, regs))
}

/// Probes the firmware ACPI `DMAR` table (Intel VT-d) and snapshots MMIO capabilities for every DRHD.
pub fn probe_dmar() -> Result<VtdInfo, String> {
    let (table, regs) = check_dmar_present()?;
    let mut units = Vec::with_capacity(table.drhds.len());
    for (drhd, reg) in table.drhds.iter().zip(regs) {
        units.push(VtdUnitInfo {
            drhd: drhd.clone(),
            regs: reg,
        });
    }
    Ok(VtdInfo { table, units })
}

pub(in super::super) fn check_vtd_any_isolatable() -> bool {
    let Some(tbl) = acpi::find_table_bytes(b"DMAR") else {
        return false;
    };
    let Ok(table) = parse_dmar(&tbl) else {
        return false;
    };
    let mut any_isolatable = false;
    for drhd in &table.drhds {
        let Ok(reg) = probe_single_drhd_regs(drhd) else {
            return false;
        };
        if validate_vtd_unit_for_driver_isolation(drhd, reg, table.host_addr_width).is_ok() {
            any_isolatable = true;
        }
    }
    any_isolatable
}

pub(in super::super) fn resolve_vtd_unit_for_target(
    vtd: &VtdInfo,
    target: PciDeviceTarget,
) -> Result<VtdDriverUnitConfig, String> {
    let idx = select_vtd_drhd_index_for_bdf_with_bridges(
        &vtd.table,
        target.bus,
        target.dev,
        target.func,
        pci_bridge_bus_range,
    )?;
    let unit = vtd
        .units
        .get(idx)
        .ok_or_else(|| String::from("selected Intel VT-d DRHD index out of range"))?;
    validate_vtd_unit_for_driver_isolation(&unit.drhd, unit.regs, vtd.table.host_addr_width)
}
