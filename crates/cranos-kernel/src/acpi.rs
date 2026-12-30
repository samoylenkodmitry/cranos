use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use cranos_runtime::kernel_audio_acpi_native_hotpath::write_acpi_invalid_rsdp_into;
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    AcpiTableAuditRow, write_acpi_audit_header_into, write_acpi_audit_row_into,
    write_acpi_audit_summary_into,
};
pub use cranos_x86::acpi::MadtInfo;
use cranos_x86::acpi::{
    ACPI_MODE, BOOT_TIMES_LEN, FACS_MIN_LEN, FACS_OSPM_FLAG_64BIT_WAKE, FACS_OSPM_FLAGS_OFFSET,
    FACS_WAKING_VECTOR_OFFSET, FACS_X_WAKING_VECTOR_OFFSET, FacsError, FacsHeader, FadtResetReg,
    FirmwareBootTimes, IDENTITY_MAP_MAX, MAX_ACPI_TABLE_LEN, MAX_AUDIT_TABLE_LEN, PowerPorts, RSDP_V2_LEN,
    SDT_HEADER_LEN, SdtHeaderInfo, SleepType, WAKE_STATUS, facs_address as parse_facs_address,
    find_s3, find_s5, parse_boot_times, parse_facs, parse_fadt_dsdt_addr, parse_fadt_reset_reg,
    parse_fpdt, parse_madt_bytes,
    parse_mcfg_segment0, parse_rsdp, parse_rsdt_entries, parse_sdt_header, parse_xsdt_entries,
    power_ports as parse_power_ports, sleep_writes, validate_waking_vector, verify_acpi_checksum,
};

use crate::kprintln;
use crate::pci::{inw, outw};
use crate::serial::outb;

static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);
static FADT_RESET_SPACE: AtomicU8 = AtomicU8::new(0xFF);
static FADT_RESET_VALUE: AtomicU8 = AtomicU8::new(0);
static FADT_RESET_ADDR: AtomicU64 = AtomicU64::new(0);

#[inline]
unsafe fn phys_slice<'a>(addr: u64, len: usize) -> &'a [u8] {
    unsafe { core::slice::from_raw_parts(addr as *const u8, len) }
}

fn read_sdt_header_phys(addr: u64) -> Option<SdtHeaderInfo> {
    if addr == 0 || addr >= IDENTITY_MAP_MAX {
        return None;
    }
    parse_sdt_header(unsafe { phys_slice(addr, SDT_HEADER_LEN) })
}

fn read_verified_sdt_phys<'a>(addr: u64, max_len: usize) -> Option<(SdtHeaderInfo, &'a [u8])> {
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
    if let Some(reg) = parse_fadt_reset(addr) {
        FADT_RESET_ADDR.store(reg.addr, Ordering::Relaxed);
        FADT_RESET_VALUE.store(reg.value, Ordering::Relaxed);
        FADT_RESET_SPACE.store(reg.space, Ordering::Release);
        kprintln!(
            "[acpi] FADT RESET_REG space={} addr={:#x} val={:#x}",
            reg.space,
            reg.addr,
            reg.value
        );
    }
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

fn collect_table_addrs(rsdp_addr: u64) -> ([u64; 65], usize) {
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

fn parse_fadt_reset(rsdp_addr: u64) -> Option<FadtResetReg> {
    let facp = find_sdt(rsdp_addr, b"FACP")?;
    let (_, slice) = read_verified_sdt_phys(facp, MAX_AUDIT_TABLE_LEN)?;
    parse_fadt_reset_reg(slice)
}

/// Returns the port of the ACPI timer.
pub fn timer_port() -> Option<u16> {
    let facp = find_sdt(RSDP_PHYS.load(Ordering::Acquire), b"FACP")?;
    let (_, table) = read_verified_sdt_phys(facp, MAX_AUDIT_TABLE_LEN)?;
    cranos_runtime::clock_rate::timer_port(table)
}

/// Returns a short diagnostic description of the cached FADT reset register when present.
pub fn fadt_reset_info() -> Option<(u8, u64, u8)> {
    let space = FADT_RESET_SPACE.load(Ordering::Acquire);
    if space == 0xFF {
        return None;
    }
    Some((
        space,
        FADT_RESET_ADDR.load(Ordering::Relaxed),
        FADT_RESET_VALUE.load(Ordering::Relaxed),
    ))
}

/// Writes `RESET_VALUE` to ACPI FADT `RESET_REG` once if advertised. Returns `true` when issued.
pub fn try_fadt_reset() -> bool {
    let Some((space, addr, value)) = fadt_reset_info() else {
        return false;
    };
    let reg = FadtResetReg { space, addr, value };
    unsafe {
        match reg.space {
            0 => (reg.addr as *mut u8).write_volatile(reg.value),
            1 => outb(reg.addr as u16, reg.value),
            2 => {
                let (dev, func, offset) = reg.decode_pci_bus0();
                let shift = ((offset & 3) as u32) * 8;
                let cur = crate::pci::pci_read32(0, dev, func, offset & 0xFC);
                let next = (cur & !(0xFFu32 << shift)) | ((reg.value as u32) << shift);
                crate::pci::pci_write32(0, dev, func, offset & 0xFC, next);
            }
            _ => return false,
        }
    }
    true
}

/// What the firmware tells about power off.
#[derive(Clone, Copy)]
pub struct PowerOff {
    ports: PowerPorts,
    sleep: SleepType,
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

/// The power registers of this computer.
pub fn power_ports() -> Option<PowerPorts> {
    parse_power_ports(&find_table_bytes(b"FACP")?)
}

/// The firmware leaves the power events to CranOS from now on. Returns false when it refuses.
pub fn enter_acpi_mode(ports: PowerPorts) -> bool {
    let is_on = || unsafe { inw(ports.control_a) } & ACPI_MODE != 0;
    if is_on() {
        return true;
    }
    let Some((port, value)) = ports.enable else {
        return false;
    };
    unsafe { outb(port, value) };
    for _ in 0..3000 {
        if is_on() {
            return true;
        }
        crate::cpu::busy_wait_us(1000);
    }
    false
}

/// Returns the physical address of the firmware ACPI `FACS` table from FADT (`X_FIRMWARE_CTRL`
/// preferred over `FIRMWARE_CTRL`), or `None` when absent, hardware-reduced, or outside the
/// identity map.
pub fn facs_address() -> Option<u64> {
    let fadt = find_table_bytes(b"FACP")?;
    let addr = parse_facs_address(&fadt)?;
    (addr < IDENTITY_MAP_MAX).then_some(addr)
}

/// Reads and validates the firmware `FACS` header from physical memory.
pub fn read_facs_header() -> Result<(u64, FacsHeader), &'static str> {
    let phys = facs_address().ok_or("ACPI FADT lacks a usable FACS address")?;
    let mut raw = [0u8; FACS_MIN_LEN];
    unsafe {
        core::ptr::copy_nonoverlapping(phys as *const u8, raw.as_mut_ptr(), FACS_MIN_LEN);
    }
    let header = parse_facs(&raw).map_err(|_| "ACPI FACS header validation failed")?;
    Ok((phys, header))
}

/// Programs `FACS.firmware_waking_vector` (or clears it to `0` on resume), zeroing
/// `X_Firmware_Waking_Vector` and clearing `OSPM_Flags.64BIT_WAKE_F` per ACPI 6.5.
pub fn write_facs_waking_vector(facs_phys: u64, vector: u32) -> Result<(), FacsError> {
    if facs_phys == 0 || facs_phys >= IDENTITY_MAP_MAX {
        return Err(FacsError::BadSignature);
    }
    if vector != 0 && validate_waking_vector(u64::from(vector)).is_none() {
        return Err(FacsError::InvalidWakingVector);
    }
    let mut raw = [0u8; FACS_MIN_LEN];
    unsafe {
        core::ptr::copy_nonoverlapping(facs_phys as *const u8, raw.as_mut_ptr(), FACS_MIN_LEN);
    }
    let _ = parse_facs(&raw)?;
    unsafe {
        core::ptr::write_volatile(
            (facs_phys as usize + FACS_WAKING_VECTOR_OFFSET) as *mut u32,
            vector,
        );
        core::ptr::write_volatile(
            (facs_phys as usize + FACS_X_WAKING_VECTOR_OFFSET) as *mut u64,
            0,
        );
        let ospm_ptr = (facs_phys as usize + FACS_OSPM_FLAGS_OFFSET) as *mut u32;
        let ospm = core::ptr::read_volatile(ospm_ptr) & !FACS_OSPM_FLAG_64BIT_WAKE;
        core::ptr::write_volatile(ospm_ptr, ospm);
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    Ok(())
}

/// Firmware ACPI S3 sleep capability parsed from FADT, FACS, and DSDT/SSDT `_S3_`.
#[derive(Clone, Copy)]
pub struct S3Plan {
    pub ports: PowerPorts,
    pub sleep: SleepType,
    pub facs_phys: u64,
    pub facs: FacsHeader,
}

/// Probes FADT PM1 ports, FACS header, and DSDT/SSDT `_S3_` package.
pub fn s3_sleep_plan() -> Result<S3Plan, &'static str> {
    let ports = power_ports().ok_or("ACPI FADT lacks usable PM1 power ports")?;
    let (facs_phys, facs) = read_facs_header()?;
    let tables = code_tables();
    let sleep = find_s3(tables.iter().map(Vec::as_slice)).map_err(|err| match err {
        cranos_runtime::acpi_sleep::SleepError::Missing => {
            "ACPI DSDT/SSDT lacks _S3_ sleep package"
        }
        cranos_runtime::acpi_sleep::SleepError::Ambiguous => {
            "ACPI DSDT/SSDT has ambiguous _S3_ sleep packages"
        }
    })?;
    Ok(S3Plan {
        ports,
        sleep,
        facs_phys,
        facs,
    })
}

/// Returns `None` when CranOS cannot turn this computer off.
pub fn power_off_plan() -> Option<PowerOff> {
    let ports = power_ports()?;
    match find_s5(code_tables().iter().map(Vec::as_slice)) {
        Ok(sleep) => Some(PowerOff { ports, sleep }),
        Err(why) => {
            kprintln!("[acpi] no power off: {why:?}");
            None
        }
    }
}

/// Turns the computer off. Returns when the computer does not react. No device may work any more.
pub fn power_off(plan: PowerOff) {
    let PowerOff { ports, sleep } = plan;
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
        enter_acpi_mode(ports);
        for status in [ports.status_a, ports.status_b].into_iter().flatten() {
            outw(status, WAKE_STATUS);
        }
        let blocks = [(Some(ports.control_a), sleep.a), (ports.control_b, sleep.b)];
        for step in 0..2 {
            for (port, kind) in blocks {
                if let Some(port) = port {
                    outw(port, sleep_writes(inw(port), kind)[step]);
                }
            }
        }
    }
    crate::cpu::busy_wait_us(3_000_000);
}

/// Returns the PCIe ECAM (MMCONFIG) base address for segment 0 (bus 0..N) from ACPI `MCFG`, if present.
pub fn find_mcfg_ecam_base() -> Option<(u64, u8, u8)> {
    let rsdp_addr = RSDP_PHYS.load(Ordering::Acquire);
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
    let rsdp_addr = RSDP_PHYS.load(Ordering::Acquire);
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

fn find_sdt(rsdp_addr: u64, target_sig: &[u8; 4]) -> Option<u64> {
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

pub fn parse_madt(rsdp_addr: u64) -> Option<MadtInfo> {
    let madt_addr = find_sdt(rsdp_addr, b"APIC")?;
    let hdr = read_sdt_header_phys(madt_addr)?;
    let total_len = hdr.length as usize;
    if !(SDT_HEADER_LEN..=MAX_AUDIT_TABLE_LEN).contains(&total_len) {
        return None;
    }
    parse_madt_bytes(unsafe { phys_slice(madt_addr, total_len) })
}
