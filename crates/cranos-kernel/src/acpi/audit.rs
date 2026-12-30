use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::write_acpi_invalid_rsdp_into;
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    AcpiTableAuditRow, write_acpi_audit_header_into, write_acpi_audit_row_into,
    write_acpi_audit_summary_into,
};
use cranos_x86::acpi::{
    BOOT_TIMES_LEN, FirmwareBootTimes, IDENTITY_MAP_MAX, MAX_AUDIT_TABLE_LEN, MadtInfo,
    RSDP_V2_LEN, SDT_HEADER_LEN, parse_boot_times, parse_fpdt, parse_madt_bytes,
    parse_mcfg_segment0, parse_rsdp,
};

use super::tables::{
    collect_table_addrs, find_sdt, find_table_bytes, phys_slice, read_sdt_header_phys,
    read_verified_sdt_phys, rsdp_phys,
};

/// Returns the PCIe ECAM (MMCONFIG) base address for segment 0 (bus 0..N) from ACPI `MCFG`, if present.
pub fn find_mcfg_ecam_base() -> Option<(u64, u8, u8)> {
    let rsdp_addr = rsdp_phys();
    let mcfg = find_sdt(rsdp_addr, b"MCFG")?;
    let hdr = read_sdt_header_phys(mcfg)?;
    let len = hdr.length as usize;
    if !(SDT_HEADER_LEN..=MAX_AUDIT_TABLE_LEN).contains(&len) {
        return None;
    }
    let alloc = parse_mcfg_segment0(unsafe { phys_slice(mcfg, len) })?;
    Some((alloc.ecam_base, alloc.start_bus, alloc.end_bus))
}

/// When the firmware loaded the boot file and when it started it.
pub fn firmware_boot_times() -> Option<FirmwareBootTimes> {
    let address = parse_fpdt(&find_table_bytes(b"FPDT")?)?;
    if address >= IDENTITY_MAP_MAX - BOOT_TIMES_LEN as u64 {
        return None;
    }
    // The firmware reserves this memory, so nothing overwrites it.
    parse_boot_times(unsafe { phys_slice(address, BOOT_TIMES_LEN) })
}

/// Audits all ACPI firmware tables (XSDT/RSDT) directly from physical RAM, verifying
/// table signatures, OEM IDs, byte lengths, and ACPI checksums.
pub fn audit_tables_report() -> String {
    let rsdp_addr = rsdp_phys();
    if rsdp_addr == 0 {
        return String::from("ACPI RSDP not registered");
    }
    let Some(rsdp) = parse_rsdp(unsafe { phys_slice(rsdp_addr, RSDP_V2_LEN) }) else {
        let mut out = String::with_capacity(48);
        write_acpi_invalid_rsdp_into(&mut out, rsdp_addr);
        return out;
    };
    let (table_addrs, table_count) = collect_table_addrs(rsdp_addr);
    let mut out = String::with_capacity(128 + table_count * 84);
    write_acpi_audit_header_into(&mut out, rsdp.revision, &rsdp.oem_id, rsdp_addr);
    let mut bad_csum = 0usize;
    let mut ssdt_idx = 0usize;
    for &addr in table_addrs[..table_count].iter().take(64) {
        let Some(h) = read_sdt_header_phys(addr) else {
            continue;
        };
        let ok = read_verified_sdt_phys(addr, MAX_AUDIT_TABLE_LEN).is_some();
        if !ok {
            bad_csum += 1;
        }
        let row = AcpiTableAuditRow {
            signature: h.signature,
            revision: h.revision,
            length: h.length,
            phys_addr: addr,
            oem_id: h.oem_id,
            oem_table_id: h.oem_table_id,
            checksum_ok: ok,
        };
        write_acpi_audit_row_into(&mut out, &row, &mut ssdt_idx);
    }
    write_acpi_audit_summary_into(&mut out, table_count, bad_csum);
    out
}

pub fn parse_madt(rsdp_addr: u64) -> Option<MadtInfo> {
    let madt_addr = find_sdt(rsdp_addr, b"APIC")?;
    let hdr = read_sdt_header_phys(madt_addr)?;
    let total_len = hdr.length as usize;
    if !(SDT_HEADER_LEN..=MAX_AUDIT_TABLE_LEN).contains(&total_len) {
        return None;
    }
    parse_madt_bytes(unsafe { phys_slice(madt_addr, total_len) })
}
