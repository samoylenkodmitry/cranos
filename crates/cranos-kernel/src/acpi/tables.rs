use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_x86::acpi::{
    IDENTITY_MAP_MAX, MAX_ACPI_TABLE_LEN, MAX_AUDIT_TABLE_LEN, RSDP_V2_LEN, SDT_HEADER_LEN,
    SdtHeaderInfo, parse_fadt_dsdt_addr, parse_rsdp, parse_rsdt_entries, parse_sdt_header,
    parse_xsdt_entries, verify_acpi_checksum,
};

static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) unsafe fn phys_slice<'a>(addr: u64, len: usize) -> &'a [u8] {
    unsafe { core::slice::from_raw_parts(addr as *const u8, len) }
}

pub(super) fn read_sdt_header_phys(addr: u64) -> Option<SdtHeaderInfo> {
    if addr == 0 || addr >= IDENTITY_MAP_MAX {
        return None;
    }
    parse_sdt_header(unsafe { phys_slice(addr, SDT_HEADER_LEN) })
}

pub(super) fn read_verified_sdt_phys<'a>(
    addr: u64,
    max_len: usize,
) -> Option<(SdtHeaderInfo, &'a [u8])> {
    let hdr = read_sdt_header_phys(addr)?;
    let len = hdr.length as usize;
    if !(SDT_HEADER_LEN..=max_len).contains(&len) {
        return None;
    }
    let slice = unsafe { phys_slice(addr, len) };
    verify_acpi_checksum(slice).then_some((hdr, slice))
}

/// Returns the cached physical address of the firmware ACPI RSDP, or `0` if unregistered.
pub fn rsdp_phys() -> u64 {
    RSDP_PHYS.load(Ordering::Acquire)
}

/// Caches the physical RSDP address and ACPI FADT `RESET_REG` (if advertised) in lock-free
/// atomics so `cpu::reboot()` can trigger firmware-sanctioned resets with zero allocation.
pub fn register_rsdp(addr: u64) {
    RSDP_PHYS.store(addr, Ordering::Release);
    super::power::cache_fadt_reset(addr);
}

/// Returns a checksum-verified copy of the first firmware ACPI table matching `sig` (including `DSDT`).
pub fn find_table_bytes(sig: &[u8; 4]) -> Option<Vec<u8>> {
    find_table_bytes_nth(sig, 0)
}

/// Returns a checksum-verified copy of the `index`-th firmware ACPI table matching `sig` (including `DSDT`).
pub fn find_table_bytes_nth(sig: &[u8; 4], index: usize) -> Option<Vec<u8>> {
    let rsdp = RSDP_PHYS.load(Ordering::Acquire);
    let (addrs, count) = collect_table_addrs(rsdp);
    let phys = addrs[..count]
        .iter()
        .copied()
        .filter(|&addr| read_sdt_header_phys(addr).is_some_and(|h| &h.signature == sig))
        .nth(index)?;
    let (_, slice) = read_verified_sdt_phys(phys, MAX_ACPI_TABLE_LEN)?;
    Some(slice.to_vec())
}

pub(super) fn collect_table_addrs(rsdp_addr: u64) -> ([u64; 65], usize) {
    let mut addrs = [0u64; 65];
    let mut len = 0usize;
    if rsdp_addr == 0 || rsdp_addr >= IDENTITY_MAP_MAX {
        return (addrs, 0);
    }
    let Some(rsdp) = parse_rsdp(unsafe { phys_slice(rsdp_addr, RSDP_V2_LEN) }) else {
        return (addrs, 0);
    };
    if rsdp.revision >= 2
        && rsdp.xsdt_addr != 0
        && let Some(hdr) = read_sdt_header_phys(rsdp.xsdt_addr)
        && (hdr.length as usize) <= MAX_AUDIT_TABLE_LEN
    {
        let raw = unsafe { phys_slice(rsdp.xsdt_addr, hdr.length as usize) };
        for a in parse_xsdt_entries(raw, 64) {
            addrs[len] = a;
            len += 1;
        }
    }
    if len == 0
        && rsdp.rsdt_addr != 0
        && let Some(hdr) = read_sdt_header_phys(u64::from(rsdp.rsdt_addr))
        && (hdr.length as usize) <= MAX_AUDIT_TABLE_LEN
    {
        let raw = unsafe { phys_slice(u64::from(rsdp.rsdt_addr), hdr.length as usize) };
        for a in parse_rsdt_entries(raw, 64) {
            addrs[len] = a;
            len += 1;
        }
    }
    let mut dsdt_found = None;
    for &addr in &addrs[..len] {
        if let Some((hdr, slice)) = read_verified_sdt_phys(addr, MAX_AUDIT_TABLE_LEN)
            && &hdr.signature == b"FACP"
        {
            dsdt_found = parse_fadt_dsdt_addr(slice);
            break;
        }
    }
    if let Some(dsdt) = dsdt_found
        && !addrs[..len].contains(&dsdt)
        && len < addrs.len()
    {
        addrs[len] = dsdt;
        len += 1;
    }
    (addrs, len)
}

pub(super) fn find_sdt(rsdp_addr: u64, target_sig: &[u8; 4]) -> Option<u64> {
    if rsdp_addr == 0 || rsdp_addr >= IDENTITY_MAP_MAX {
        return None;
    }
    let rsdp = parse_rsdp(unsafe { phys_slice(rsdp_addr, RSDP_V2_LEN) })?;
    if rsdp.revision >= 2
        && rsdp.xsdt_addr != 0
        && let Some(hdr) = read_sdt_header_phys(rsdp.xsdt_addr)
        && (hdr.length as usize) <= MAX_AUDIT_TABLE_LEN
    {
        let raw = unsafe { phys_slice(rsdp.xsdt_addr, hdr.length as usize) };
        for addr in parse_xsdt_entries(raw, 256) {
            if read_sdt_header_phys(addr).is_some_and(|c| &c.signature == target_sig) {
                return Some(addr);
            }
        }
    }
    if rsdp.rsdt_addr != 0
        && let Some(hdr) = read_sdt_header_phys(u64::from(rsdp.rsdt_addr))
        && (hdr.length as usize) <= MAX_AUDIT_TABLE_LEN
    {
        let raw = unsafe { phys_slice(u64::from(rsdp.rsdt_addr), hdr.length as usize) };
        for addr in parse_rsdt_entries(raw, 256) {
            if read_sdt_header_phys(addr).is_some_and(|c| &c.signature == target_sig) {
                return Some(addr);
            }
        }
    }
    None
}

/// Copies of the tables with the byte code of the firmware.
pub fn code_tables() -> Vec<Vec<u8>> {
    let mut tables: Vec<Vec<u8>> = Vec::with_capacity(16);
    if let Some(dsdt) = find_table_bytes(b"DSDT") {
        tables.push(dsdt);
    }
    tables.extend((0..64).map_while(|i| find_table_bytes_nth(b"SSDT", i)));
    tables
}
