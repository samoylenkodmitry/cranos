use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use cranos_runtime::acpi_sleep::{
    ACPI_MODE, FACS_MIN_LEN, FACS_OSPM_FLAG_64BIT_WAKE, FACS_OSPM_FLAGS_OFFSET,
    FACS_WAKING_VECTOR_OFFSET, FACS_X_WAKING_VECTOR_OFFSET, FacsError, FacsHeader, PowerPorts,
    SleepType, WAKE_STATUS, facs_address as parse_facs_address, find_s3, find_s5, parse_facs,
    sleep_writes, validate_waking_vector,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    acpi_table_checksum_valid, write_acpi_invalid_rsdp_into,
};
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    AcpiTableAuditRow, write_acpi_audit_header_into, write_acpi_audit_row_into,
    write_acpi_audit_summary_into,
};

use crate::kprintln;
use crate::pci::{inw, outw};
use crate::serial::outb;

static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);
static FADT_RESET_SPACE: AtomicU8 = AtomicU8::new(0xFF);
static FADT_RESET_VALUE: AtomicU8 = AtomicU8::new(0);
static FADT_RESET_ADDR: AtomicU64 = AtomicU64::new(0);

/// Returns the cached physical address of the firmware ACPI RSDP, or `0` if unregistered.
pub fn rsdp_phys() -> u64 {
    RSDP_PHYS.load(Ordering::Acquire)
}

/// Caches the physical RSDP address and ACPI FADT `RESET_REG` (if advertised) in lock-free
/// atomics so `cpu::reboot()` can trigger firmware-sanctioned resets with zero allocation.
pub fn register_rsdp(addr: u64) {
    RSDP_PHYS.store(addr, Ordering::Release);
    if let Some((space, reg_addr, value)) = parse_fadt_reset(addr) {
        FADT_RESET_ADDR.store(reg_addr, Ordering::Relaxed);
        FADT_RESET_VALUE.store(value, Ordering::Relaxed);
        FADT_RESET_SPACE.store(space, Ordering::Release);
        kprintln!(
            "[acpi] FADT RESET_REG space={} addr={:#x} val={:#x}",
            space,
            reg_addr,
            value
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
        .filter(|&addr| {
            let h = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
            &h.signature == sig
        })
        .nth(index)?;
    let hdr = unsafe { core::ptr::read_unaligned(phys as *const SdtHeader) };
    let len = hdr.length as usize;
    if len < core::mem::size_of::<SdtHeader>() || len > (2 << 20) || !verify_checksum(phys, len) {
        return None;
    }
    let slice = unsafe { core::slice::from_raw_parts(phys as *const u8, len) };
    Some(slice.to_vec())
}

fn fadt_dsdt_addr(facp: u64) -> Option<u64> {
    let hdr = unsafe { core::ptr::read_unaligned(facp as *const SdtHeader) };
    let len = hdr.length as usize;
    if len < 44 || !verify_checksum(facp, len) {
        return None;
    }
    let base = facp as *const u8;
    if hdr.revision >= 2 && len >= 148 {
        let x_dsdt = unsafe { core::ptr::read_unaligned(base.add(140) as *const u64) };
        if x_dsdt != 0 && x_dsdt < 0x80_0000_0000 {
            return Some(x_dsdt);
        }
    }
    let dsdt = unsafe { core::ptr::read_unaligned(base.add(40) as *const u32) } as u64;
    if dsdt != 0 { Some(dsdt) } else { None }
}

fn collect_table_addrs(rsdp_addr: u64) -> ([u64; 65], usize) {
    let mut addrs = [0u64; 65];
    let mut len = 0usize;
    if rsdp_addr == 0 {
        return (addrs, 0);
    }
    let rsdp1 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV1) };
    if &rsdp1.signature != b"RSD PTR " {
        return (addrs, 0);
    }
    let hdr_size = core::mem::size_of::<SdtHeader>();
    if rsdp1.revision >= 2 {
        let rsdp2 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV2) };
        if rsdp2.xsdt_addr != 0 {
            let hdr = unsafe { core::ptr::read_unaligned(rsdp2.xsdt_addr as *const SdtHeader) };
            if (hdr.length as usize) > hdr_size {
                let count = ((hdr.length as usize - hdr_size) / 8).min(64);
                let entries = (rsdp2.xsdt_addr as usize + hdr_size) as *const u64;
                for i in 0..count {
                    let a = unsafe { core::ptr::read_unaligned(entries.add(i)) };
                    if a != 0 {
                        addrs[len] = a;
                        len += 1;
                    }
                }
            }
        }
    }
    if len == 0 && rsdp1.rsdt_addr != 0 {
        let rsdt = rsdp1.rsdt_addr as u64;
        let hdr = unsafe { core::ptr::read_unaligned(rsdt as *const SdtHeader) };
        if (hdr.length as usize) > hdr_size {
            let count = ((hdr.length as usize - hdr_size) / 4).min(64);
            let entries = (rsdt as usize + hdr_size) as *const u32;
            for i in 0..count {
                let a = unsafe { core::ptr::read_unaligned(entries.add(i)) } as u64;
                if a != 0 {
                    addrs[len] = a;
                    len += 1;
                }
            }
        }
    }
    let mut dsdt_found = None;
    for &addr in &addrs[..len] {
        let h = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
        if &h.signature == b"FACP" {
            dsdt_found = fadt_dsdt_addr(addr);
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

fn parse_fadt_reset(rsdp_addr: u64) -> Option<(u8, u64, u8)> {
    let facp = find_sdt(rsdp_addr, b"FACP")?;
    let hdr = unsafe { core::ptr::read_unaligned(facp as *const SdtHeader) };
    let len = hdr.length as usize;
    if hdr.revision < 2 || len < 129 || !verify_checksum(facp, len) {
        return None;
    }
    let base = facp as *const u8;
    let flags = unsafe { core::ptr::read_unaligned(base.add(112) as *const u32) };
    const FADT_RESET_REG_SUP: u32 = 1 << 10;
    if (flags & FADT_RESET_REG_SUP) == 0 {
        return None;
    }
    let space = unsafe { *base.add(116) };
    let bit_width = unsafe { *base.add(117) };
    let bit_offset = unsafe { *base.add(118) };
    let addr = unsafe { core::ptr::read_unaligned(base.add(120) as *const u64) };
    let value = unsafe { *base.add(128) };
    if addr == 0 || (bit_width != 8 && bit_width != 0) || bit_offset != 0 {
        return None;
    }
    match space {
        0 if addr < 0x80_0000_0000 => Some((space, addr, value)), // System Memory (identity mapped)
        1 if addr <= 0xFFFF => Some((space, addr, value)), // System I/O port (e.g. SMI_CMD 0xB0 or 0xCF9)
        2 => Some((space, addr, value)),                   // PCI config bus 0
        _ => None,
    }
}

/// Returns the port of the ACPI timer.
pub fn timer_port() -> Option<u16> {
    let facp = find_sdt(RSDP_PHYS.load(Ordering::Acquire), b"FACP")?;
    let len = unsafe { core::ptr::read_unaligned(facp as *const SdtHeader) }.length as usize;
    if !verify_checksum(facp, len) {
        return None;
    }
    let table = unsafe { core::slice::from_raw_parts(facp as *const u8, len) };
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
    unsafe {
        match space {
            0 => (addr as *mut u8).write_volatile(value),
            1 => outb(addr as u16, value),
            2 => {
                let dev = ((addr >> 32) & 0x1F) as u8;
                let func = ((addr >> 16) & 0x07) as u8;
                let reg = (addr & 0xFF) as u8;
                let shift = ((reg & 3) as u32) * 8;
                let cur = crate::pci::pci_read32(0, dev, func, reg & 0xFC);
                let next = (cur & !(0xFFu32 << shift)) | ((value as u32) << shift);
                crate::pci::pci_write32(0, dev, func, reg & 0xFC, next);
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
    cranos_runtime::acpi_sleep::power_ports(&find_table_bytes(b"FACP")?)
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
    (addr < 0x80_0000_0000).then_some(addr)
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
    if facs_phys == 0 || facs_phys >= 0x80_0000_0000 {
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
    let hdr = unsafe { core::ptr::read_unaligned(mcfg as *const SdtHeader) };
    let hdr_len = hdr.length as usize;
    let entry_off = core::mem::size_of::<SdtHeader>() + 8; // 8-byte reserved field after header
    if hdr_len < entry_off + 16 {
        return None;
    }
    let ptr = (mcfg as usize + entry_off) as *const u8;
    let base = unsafe { core::ptr::read_unaligned(ptr as *const u64) };
    let seg = unsafe { core::ptr::read_unaligned(ptr.add(8) as *const u16) };
    let start_bus = unsafe { *ptr.add(10) };
    let end_bus = unsafe { *ptr.add(11) };
    if base == 0 || seg != 0 || end_bus < start_bus {
        return None;
    }
    Some((base, start_bus, end_bus))
}

fn verify_checksum(addr: u64, len: usize) -> bool {
    if addr == 0 || !(36..=4 * 1024 * 1024).contains(&len) {
        return false;
    }
    let slice = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    acpi_table_checksum_valid(slice)
}

/// Audits all ACPI firmware tables (XSDT/RSDT) directly from physical RAM, verifying
/// table signatures, OEM IDs, byte lengths, and ACPI checksums.
pub fn audit_tables_report() -> String {
    let rsdp_addr = RSDP_PHYS.load(Ordering::Acquire);
    if rsdp_addr == 0 {
        return String::from("ACPI RSDP not registered");
    }
    let rsdp1 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV1) };
    if &rsdp1.signature != b"RSD PTR " {
        let mut out = String::with_capacity(48);
        write_acpi_invalid_rsdp_into(&mut out, rsdp_addr);
        return out;
    }
    let (table_addrs, table_count) = collect_table_addrs(rsdp_addr);
    let mut out = String::with_capacity(128 + table_count * 84);
    write_acpi_audit_header_into(&mut out, rsdp1.revision, &rsdp1.oem_id, rsdp_addr);
    let mut bad_csum = 0usize;
    let mut ssdt_idx = 0usize;
    for &addr in table_addrs[..table_count].iter().take(64) {
        let h = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
        let ok = verify_checksum(addr, h.length as usize);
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct RsdpV1 {
    signature: [u8; 8],
    checksum: u8,
    oem_id: [u8; 6],
    revision: u8,
    rsdt_addr: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct RsdpV2 {
    v1: RsdpV1,
    length: u32,
    xsdt_addr: u64,
    extended_checksum: u8,
    reserved: [u8; 3],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct SdtHeader {
    signature: [u8; 4],
    length: u32,
    revision: u8,
    checksum: u8,
    oem_id: [u8; 6],
    oem_table_id: [u8; 8],
    oem_revision: u32,
    creator_id: u32,
    creator_revision: u32,
}

pub struct MadtInfo {
    pub lapic_addr: u64,
    pub apic_ids: Vec<u32>,
}

fn find_sdt(rsdp_addr: u64, target_sig: &[u8; 4]) -> Option<u64> {
    if rsdp_addr == 0 {
        return None;
    }
    let rsdp1 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV1) };
    if &rsdp1.signature != b"RSD PTR " {
        return None;
    }

    if rsdp1.revision >= 2 {
        let rsdp2 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV2) };
        if rsdp2.xsdt_addr != 0 {
            let hdr = unsafe { core::ptr::read_unaligned(rsdp2.xsdt_addr as *const SdtHeader) };
            let hdr_size = core::mem::size_of::<SdtHeader>();
            if (hdr.length as usize) > hdr_size {
                let count = (hdr.length as usize - hdr_size) / 8;
                let entries_ptr = (rsdp2.xsdt_addr as usize + hdr_size) as *const u64;
                for i in 0..count {
                    let addr = unsafe { core::ptr::read_unaligned(entries_ptr.add(i)) };
                    if addr == 0 {
                        continue;
                    }
                    let child = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
                    if &child.signature == target_sig {
                        return Some(addr);
                    }
                }
            }
        }
    }

    if rsdp1.rsdt_addr != 0 {
        let rsdt = rsdp1.rsdt_addr as u64;
        let hdr = unsafe { core::ptr::read_unaligned(rsdt as *const SdtHeader) };
        let hdr_size = core::mem::size_of::<SdtHeader>();
        if (hdr.length as usize) > hdr_size {
            let count = (hdr.length as usize - hdr_size) / 4;
            let entries_ptr = (rsdt as usize + hdr_size) as *const u32;
            for i in 0..count {
                let addr = unsafe { core::ptr::read_unaligned(entries_ptr.add(i)) } as u64;
                if addr == 0 {
                    continue;
                }
                let child = unsafe { core::ptr::read_unaligned(addr as *const SdtHeader) };
                if &child.signature == target_sig {
                    return Some(addr);
                }
            }
        }
    }

    None
}

pub fn parse_madt(rsdp_addr: u64) -> Option<MadtInfo> {
    let madt_addr = find_sdt(rsdp_addr, b"APIC")?;
    let hdr = unsafe { core::ptr::read_unaligned(madt_addr as *const SdtHeader) };
    let total_len = hdr.length as usize;
    let base_hdr_len = core::mem::size_of::<SdtHeader>() + 8; // + lapic_addr(4) + flags(4)
    if total_len < base_hdr_len {
        return None;
    }

    let mut lapic_addr = unsafe {
        core::ptr::read_unaligned(
            (madt_addr as usize + core::mem::size_of::<SdtHeader>()) as *const u32,
        )
    } as u64;

    let mut apic_ids = Vec::with_capacity(32);
    let mut off = base_hdr_len;
    while off + 2 <= total_len {
        let ptr = (madt_addr as usize + off) as *const u8;
        let entry_type = unsafe { *ptr };
        let entry_len = unsafe { *ptr.add(1) } as usize;
        if entry_len < 2 || off + entry_len > total_len {
            break;
        }
        match entry_type {
            // Processor Local APIC
            0 if entry_len >= 8 => {
                let apic_id = unsafe { *ptr.add(3) } as u32;
                let flags = unsafe { core::ptr::read_unaligned(ptr.add(4) as *const u32) };
                // Bit 0: Processor Enabled, Bit 1: Online Capable
                if (flags & 0x3) != 0 && !apic_ids.contains(&apic_id) {
                    apic_ids.push(apic_id);
                }
            }
            // Local APIC Address Override
            5 if entry_len >= 12 => {
                lapic_addr = unsafe { core::ptr::read_unaligned(ptr.add(4) as *const u64) };
            }
            // Processor Local x2APIC
            9 if entry_len >= 16 => {
                let x2_id = unsafe { core::ptr::read_unaligned(ptr.add(4) as *const u32) };
                let flags = unsafe { core::ptr::read_unaligned(ptr.add(8) as *const u32) };
                if (flags & 0x3) != 0 && !apic_ids.contains(&x2_id) {
                    apic_ids.push(x2_id);
                }
            }
            _ => {}
        }
        off += entry_len;
    }

    Some(MadtInfo {
        lapic_addr,
        apic_ids,
    })
}
