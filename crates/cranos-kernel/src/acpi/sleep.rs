use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_x86::acpi::{
    FACS_MIN_LEN, FACS_OSPM_FLAG_64BIT_WAKE, FACS_OSPM_FLAGS_OFFSET, FACS_WAKING_VECTOR_OFFSET,
    FACS_X_WAKING_VECTOR_OFFSET, FacsError, FacsHeader, IDENTITY_MAP_MAX, PowerPorts, SleepType,
    facs_address as parse_facs_address, find_s3, parse_facs, validate_waking_vector,
};

use super::power::power_ports;
use super::tables::{code_tables, find_table_bytes};

fn facs_address() -> Option<u64> {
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
