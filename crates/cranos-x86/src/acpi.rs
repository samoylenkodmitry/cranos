//! Pure ACPI firmware table parsers: RSDP, SDT headers, checksum verification, XSDT/RSDT
//! pointer lists, FADT (`DSDT`, `RESET_REG`, PM1/FACS), `MCFG` PCIe ECAM, `MADT` APIC discovery,
//! and re-exported `WDAT`, `DMAR`, and `IVRS` decoders.

use alloc::vec::Vec;

pub use cranos_boot_info::wdat::{
    WdatIo, WdatTable, arm_wdat, clear_wdat_status, disarm_wdat, pet_wdat, probe_wdat,
};
pub use cranos_runtime::acpi_sleep::{
    ACPI_MODE, FACS_MIN_LEN, FACS_OSPM_FLAG_64BIT_WAKE, FACS_OSPM_FLAGS_OFFSET,
    FACS_WAKING_VECTOR_OFFSET, FACS_X_WAKING_VECTOR_OFFSET, FacsError, FacsHeader, PowerPorts,
    SleepType, WAKE_STATUS, facs_address, find_s3, find_s5, parse_facs, power_ports, sleep_writes,
    validate_waking_vector,
};
pub use cranos_runtime::iommu_domain::{DmarDrhd, DmarTable, parse_dmar};
pub use cranos_runtime::kernel_audio_acpi_native_hotpath::acpi_table_checksum_valid;
pub use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{IvrsIvhdHeader, parse_ivrs_first_ivhd};

/// 8-byte ACPI RSDP signature (`"RSD PTR "`).
pub const RSDP_SIGNATURE: [u8; 8] = *b"RSD PTR ";
/// Byte length of an ACPI 1.0 RSDP structure.
pub const RSDP_V1_LEN: usize = 20;
/// Byte length of an ACPI 2.0+ RSDP structure.
pub const RSDP_V2_LEN: usize = 36;
/// Byte length of a standard ACPI System Description Table header.
pub const SDT_HEADER_LEN: usize = 36;
/// Upper bound of the kernel 512 GiB physical identity mapping used to validate ACPI pointers.
pub const IDENTITY_MAP_MAX: u64 = 0x80_0000_0000;
/// Maximum ACPI table size accepted during copy/verification (`2 MiB`).
pub const MAX_ACPI_TABLE_LEN: usize = 2 << 20;
/// Maximum ACPI table size accepted during checksum audit (`4 MiB`).
pub const MAX_AUDIT_TABLE_LEN: usize = 4 << 20;
/// FADT `flags` bit 10 indicating `RESET_REG` support.
pub const FADT_RESET_REG_SUP: u32 = 1 << 10;

/// Parsed ACPI Root System Description Pointer (v1.0 or v2.0+).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsdpInfo {
    /// OEM identifier string bytes.
    pub oem_id: [u8; 6],
    /// ACPI revision (`0` for v1.0, `>= 2` for v2.0+).
    pub revision: u8,
    /// 32-bit physical address of the RSDT.
    pub rsdt_addr: u32,
    /// 64-bit physical address of the XSDT (`0` on ACPI 1.0).
    pub xsdt_addr: u64,
}

/// Parsed 36-byte ACPI System Description Table header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdtHeaderInfo {
    /// 4-byte ASCII table signature (`"FACP"`, `"APIC"`, `"MCFG"`, `"DMAR"`, `"IVRS"`, ...).
    pub signature: [u8; 4],
    /// Total table length in bytes including the header.
    pub length: u32,
    /// Table revision number.
    pub revision: u8,
    /// Checksum byte (sum of all table bytes mod 256 must equal 0).
    pub checksum: u8,
    /// 6-byte OEM identifier.
    pub oem_id: [u8; 6],
    /// 8-byte OEM table identifier.
    pub oem_table_id: [u8; 8],
    /// OEM revision number.
    pub oem_revision: u32,
    /// ASL compiler / creator identifier.
    pub creator_id: u32,
    /// Creator revision number.
    pub creator_revision: u32,
}

/// Validated ACPI FADT `RESET_REG` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FadtResetReg {
    /// ACPI GAS address space (`0` = System Memory, `1` = System I/O, `2` = PCI Config Bus 0).
    pub space: u8,
    /// Address field from the Generic Address Structure.
    pub addr: u64,
    /// Byte value written to trigger firmware reset.
    pub value: u8,
}

impl FadtResetReg {
    /// Decodes a PCI Config Bus 0 GAS address (`space == 2`) into `(dev, func, reg_offset)`.
    pub const fn decode_pci_bus0(&self) -> (u8, u8, u8) {
        let dev = ((self.addr >> 32) & 0x1F) as u8;
        let func = ((self.addr >> 16) & 0x07) as u8;
        let reg = (self.addr & 0xFF) as u8;
        (dev, func, reg)
    }
}

/// Segment-0 PCIe ECAM (MMCONFIG) allocation parsed from ACPI `MCFG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McfgAllocation {
    /// Physical base address of the ECAM MMIO aperture.
    pub ecam_base: u64,
    /// PCI segment group number (`0`).
    pub segment: u16,
    /// First PCI bus covered by this allocation.
    pub start_bus: u8,
    /// Last PCI bus covered by this allocation (inclusive).
    pub end_bus: u8,
}

/// Local APIC base address and enabled processor APIC IDs parsed from ACPI `MADT` (`APIC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MadtInfo {
    /// Physical Local APIC MMIO base address (honoring type-5 64-bit override entries).
    pub lapic_addr: u64,
    /// Deduplicated APIC / x2APIC IDs of enabled or online-capable processors.
    pub apic_ids: Vec<u32>,
}

/// Verifies an ACPI table byte slice has valid length (`36..=4 MiB`) and zero 8-bit sum.
pub fn verify_acpi_checksum(bytes: &[u8]) -> bool {
    (SDT_HEADER_LEN..=MAX_AUDIT_TABLE_LEN).contains(&bytes.len())
        && acpi_table_checksum_valid(bytes)
}

/// Parses an ACPI RSDP byte buffer (`>= 20` bytes for v1.0, `>= 36` bytes for v2.0+).
pub fn parse_rsdp(bytes: &[u8]) -> Option<RsdpInfo> {
    if bytes.len() < RSDP_V1_LEN || bytes[..8] != RSDP_SIGNATURE {
        return None;
    }
    let mut oem_id = [0u8; 6];
    oem_id.copy_from_slice(&bytes[9..15]);
    let revision = bytes[15];
    let rsdt_addr = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let xsdt_addr = if revision >= 2 && bytes.len() >= RSDP_V2_LEN {
        u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ])
    } else {
        0
    };
    Some(RsdpInfo {
        oem_id,
        revision,
        rsdt_addr,
        xsdt_addr,
    })
}

/// Parses a 36-byte ACPI SDT header from `bytes`.
pub fn parse_sdt_header(bytes: &[u8]) -> Option<SdtHeaderInfo> {
    if bytes.len() < SDT_HEADER_LEN {
        return None;
    }
    let mut signature = [0u8; 4];
    signature.copy_from_slice(&bytes[0..4]);
    let length = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let revision = bytes[8];
    let checksum = bytes[9];
    let mut oem_id = [0u8; 6];
    oem_id.copy_from_slice(&bytes[10..16]);
    let mut oem_table_id = [0u8; 8];
    oem_table_id.copy_from_slice(&bytes[16..24]);
    let oem_revision = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let creator_id = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    let creator_revision = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
    Some(SdtHeaderInfo {
        signature,
        length,
        revision,
        checksum,
        oem_id,
        oem_table_id,
        oem_revision,
        creator_id,
        creator_revision,
    })
}

/// Extracts non-zero 64-bit child table physical addresses from a raw XSDT buffer (up to `max_entries`).
pub fn parse_xsdt_entries(xsdt: &[u8], max_entries: usize) -> Vec<u64> {
    let Some(hdr) = parse_sdt_header(xsdt) else {
        return Vec::new();
    };
    let len = (hdr.length as usize).min(xsdt.len());
    if len <= SDT_HEADER_LEN {
        return Vec::new();
    }
    let count = ((len - SDT_HEADER_LEN) / 8).min(max_entries);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = SDT_HEADER_LEN + i * 8;
        let addr = u64::from_le_bytes([
            xsdt[off],
            xsdt[off + 1],
            xsdt[off + 2],
            xsdt[off + 3],
            xsdt[off + 4],
            xsdt[off + 5],
            xsdt[off + 6],
            xsdt[off + 7],
        ]);
        if addr != 0 {
            out.push(addr);
        }
    }
    out
}

/// Extracts non-zero 32-bit child table physical addresses from a raw RSDT buffer (up to `max_entries`).
pub fn parse_rsdt_entries(rsdt: &[u8], max_entries: usize) -> Vec<u64> {
    let Some(hdr) = parse_sdt_header(rsdt) else {
        return Vec::new();
    };
    let len = (hdr.length as usize).min(rsdt.len());
    if len <= SDT_HEADER_LEN {
        return Vec::new();
    }
    let count = ((len - SDT_HEADER_LEN) / 4).min(max_entries);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = SDT_HEADER_LEN + i * 4;
        let addr = u64::from(u32::from_le_bytes([
            rsdt[off],
            rsdt[off + 1],
            rsdt[off + 2],
            rsdt[off + 3],
        ]));
        if addr != 0 {
            out.push(addr);
        }
    }
    out
}

/// Extracts the physical DSDT address (`X_DSDT` preferred over 32-bit `DSDT`) from a checksum-valid FADT.
pub fn parse_fadt_dsdt_addr(fadt: &[u8]) -> Option<u64> {
    let hdr = parse_sdt_header(fadt)?;
    let len = hdr.length as usize;
    if len < 44 || len > fadt.len() || !verify_acpi_checksum(&fadt[..len]) {
        return None;
    }
    if hdr.revision >= 2 && len >= 148 {
        let x_dsdt = u64::from_le_bytes([
            fadt[140], fadt[141], fadt[142], fadt[143], fadt[144], fadt[145], fadt[146], fadt[147],
        ]);
        if x_dsdt != 0 && x_dsdt < IDENTITY_MAP_MAX {
            return Some(x_dsdt);
        }
    }
    let dsdt = u64::from(u32::from_le_bytes([fadt[40], fadt[41], fadt[42], fadt[43]]));
    (dsdt != 0).then_some(dsdt)
}

/// Parses and validates the ACPI 2.0+ FADT `RESET_REG` descriptor from a raw FADT slice.
pub fn parse_fadt_reset_reg(fadt: &[u8]) -> Option<FadtResetReg> {
    let hdr = parse_sdt_header(fadt)?;
    let len = hdr.length as usize;
    if hdr.revision < 2 || len < 129 || len > fadt.len() || !verify_acpi_checksum(&fadt[..len]) {
        return None;
    }
    let flags = u32::from_le_bytes([fadt[112], fadt[113], fadt[114], fadt[115]]);
    if (flags & FADT_RESET_REG_SUP) == 0 {
        return None;
    }
    let space = fadt[116];
    let bit_width = fadt[117];
    let bit_offset = fadt[118];
    let addr = u64::from_le_bytes([
        fadt[120], fadt[121], fadt[122], fadt[123], fadt[124], fadt[125], fadt[126], fadt[127],
    ]);
    let value = fadt[128];
    if addr == 0 || (bit_width != 8 && bit_width != 0) || bit_offset != 0 {
        return None;
    }
    match space {
        0 if addr < IDENTITY_MAP_MAX => Some(FadtResetReg { space, addr, value }),
        1 if addr <= 0xFFFF => Some(FadtResetReg { space, addr, value }),
        2 => Some(FadtResetReg { space, addr, value }),
        _ => None,
    }
}

/// Parses the first segment-0 PCIe ECAM allocation entry from a raw ACPI `MCFG` slice.
pub fn parse_mcfg_segment0(mcfg: &[u8]) -> Option<McfgAllocation> {
    let hdr = parse_sdt_header(mcfg)?;
    let total_len = (hdr.length as usize).min(mcfg.len());
    let entry_off = SDT_HEADER_LEN + 8;
    if total_len < entry_off + 16 {
        return None;
    }
    let base = u64::from_le_bytes([
        mcfg[entry_off],
        mcfg[entry_off + 1],
        mcfg[entry_off + 2],
        mcfg[entry_off + 3],
        mcfg[entry_off + 4],
        mcfg[entry_off + 5],
        mcfg[entry_off + 6],
        mcfg[entry_off + 7],
    ]);
    let seg = u16::from_le_bytes([mcfg[entry_off + 8], mcfg[entry_off + 9]]);
    let start_bus = mcfg[entry_off + 10];
    let end_bus = mcfg[entry_off + 11];
    if base == 0 || seg != 0 || end_bus < start_bus {
        return None;
    }
    Some(McfgAllocation {
        ecam_base: base,
        segment: seg,
        start_bus,
        end_bus,
    })
}

/// Bytes of the table with the boot times that `parse_boot_times` needs. Its basic record comes first.
pub const BOOT_TIMES_LEN: usize = 256;

/// When the firmware loaded the boot file and when it started it, in nanoseconds after the reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmwareBootTimes {
    /// The firmware begins to read the boot file.
    pub load: u64,
    /// The firmware starts the first instruction of the boot file.
    pub start: u64,
}

/// The first performance record of the given kind and length. Each record names its kind and its length.
fn performance_record(mut records: &[u8], kind: u16, len: usize) -> Option<&[u8]> {
    loop {
        let size = usize::from(*records.get(2)?);
        let record = records.get(..size.max(4))?;
        if record[..2] == kind.to_le_bytes() && size >= len {
            return Some(record);
        }
        records = &records[record.len()..];
    }
}

/// The physical address of the table with the boot times, from the ACPI table `FPDT`.
pub fn parse_fpdt(fpdt: &[u8]) -> Option<u64> {
    let len = (parse_sdt_header(fpdt)?.length as usize).min(fpdt.len());
    let record = performance_record(fpdt.get(SDT_HEADER_LEN..len)?, 0, 16)?;
    let address = u64::from_le_bytes(record[8..16].try_into().ok()?);
    (address != 0).then_some(address)
}

/// The times of the boot file from the table `FBPT`. A firmware that does not record them writes zero.
pub fn parse_boot_times(fbpt: &[u8]) -> Option<FirmwareBootTimes> {
    if fbpt.get(..4)? != b"FBPT" {
        return None;
    }
    let len = u32::from_le_bytes(fbpt.get(4..8)?.try_into().ok()?) as usize;
    let record = performance_record(fbpt.get(8..len.min(fbpt.len()))?, 2, 48)?;
    let time = |at: usize| u64::from_le_bytes(record[at..at + 8].try_into().unwrap_or_default());
    let (load, start) = (time(16), time(24));
    (load != 0 && load <= start).then_some(FirmwareBootTimes { load, start })
}

/// Parses Local APIC base address and enabled APIC / x2APIC IDs from a raw ACPI `MADT` (`APIC`) buffer.
pub fn parse_madt_bytes(madt: &[u8]) -> Option<MadtInfo> {
    let hdr = parse_sdt_header(madt)?;
    let total_len = (hdr.length as usize).min(madt.len());
    let base_hdr_len = SDT_HEADER_LEN + 8;
    if total_len < base_hdr_len {
        return None;
    }
    let mut lapic_addr = u64::from(u32::from_le_bytes([
        madt[SDT_HEADER_LEN],
        madt[SDT_HEADER_LEN + 1],
        madt[SDT_HEADER_LEN + 2],
        madt[SDT_HEADER_LEN + 3],
    ]));

    let mut apic_ids = Vec::with_capacity(32);
    let mut off = base_hdr_len;
    while off + 2 <= total_len {
        let entry_type = madt[off];
        let entry_len = madt[off + 1] as usize;
        if entry_len < 2 || off + entry_len > total_len {
            break;
        }
        match entry_type {
            // Processor Local APIC
            0 if entry_len >= 8 => {
                let apic_id = u32::from(madt[off + 3]);
                let flags = u32::from_le_bytes([
                    madt[off + 4],
                    madt[off + 5],
                    madt[off + 6],
                    madt[off + 7],
                ]);
                if (flags & 0x3) != 0 && !apic_ids.contains(&apic_id) {
                    apic_ids.push(apic_id);
                }
            }
            // Local APIC Address Override
            5 if entry_len >= 12 => {
                lapic_addr = u64::from_le_bytes([
                    madt[off + 4],
                    madt[off + 5],
                    madt[off + 6],
                    madt[off + 7],
                    madt[off + 8],
                    madt[off + 9],
                    madt[off + 10],
                    madt[off + 11],
                ]);
            }
            // Processor Local x2APIC
            9 if entry_len >= 16 => {
                let x2_id = u32::from_le_bytes([
                    madt[off + 4],
                    madt[off + 5],
                    madt[off + 6],
                    madt[off + 7],
                ]);
                let flags = u32::from_le_bytes([
                    madt[off + 8],
                    madt[off + 9],
                    madt[off + 10],
                    madt[off + 11],
                ]);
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
