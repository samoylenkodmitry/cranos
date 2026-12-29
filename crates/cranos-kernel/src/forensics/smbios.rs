use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    parse_smbios_tables_report_into, write_smbios_unknown_anchor_into,
};

use super::boot_inventory::smbios_phys;

/// Parses SMBIOS 3.0 or 2.1 tables from physical memory for BIOS, board, CPU, and DIMM slots.
pub fn smbios_report() -> String {
    let ep_addr = smbios_phys();
    if ep_addr == 0 {
        return String::from("SMBIOS: table pointer not provided by firmware");
    }
    let ep = unsafe { core::slice::from_raw_parts(ep_addr as *const u8, 32) };
    let (table_addr, table_len, ver_maj, ver_min) = if &ep[0..5] == b"_SM3_" {
        let maj = ep[7];
        let min = ep[8];
        let max_len = u32::from_le_bytes([ep[12], ep[13], ep[14], ep[15]]) as usize;
        let addr = u64::from_le_bytes([
            ep[16], ep[17], ep[18], ep[19], ep[20], ep[21], ep[22], ep[23],
        ]);
        (addr, max_len.min(256 * 1024), maj, min)
    } else if &ep[0..4] == b"_SM_" {
        let maj = ep[6];
        let min = ep[7];
        let len = u16::from_le_bytes([ep[22], ep[23]]) as usize;
        let addr = u32::from_le_bytes([ep[24], ep[25], ep[26], ep[27]]) as u64;
        (addr, len.min(256 * 1024), maj, min)
    } else {
        let mut msg = String::with_capacity(64);
        write_smbios_unknown_anchor_into(ep_addr, &mut msg);
        return msg;
    };

    if table_addr == 0 || table_len < 4 {
        return String::from("SMBIOS: empty structure table");
    }

    let raw = unsafe { core::slice::from_raw_parts(table_addr as *const u8, table_len) };
    let mut out = String::with_capacity(1024);
    parse_smbios_tables_report_into(ver_maj, ver_min, raw, &mut out);
    out
}
