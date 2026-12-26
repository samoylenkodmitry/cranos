#![forbid(unsafe_code)]
//! ACPI 2.0+ table builder and QEMU `fw_cfg` table-loader generator for OVMF UEFI & Windows 11
//! AMD SVM guests (`RSDP`, `XSDT`, `FADT`, `MADT`, `MCFG`, `HPET`, `DSDT`).

use alloc::vec::Vec;

use crate::guest_memory::{GuestRamLayout, HIGH_RAM_GPA_BASE};
use crate::ioapic::IOAPIC_MMIO_BASE;
use crate::mp_table::GUEST_LAPIC_BASE;

pub const ACPI_PM1A_EVT_PORT: u16 = 0x0600;
pub const ACPI_PM1A_CNT_PORT: u16 = 0x0604;
pub const ACPI_PM_TMR_PORT: u16 = 0x0608;
pub const ACPI_RESET_PORT: u16 = 0x0CF9;
pub const ACPI_HPET_BASE: u64 = 0xFED0_0000;
pub const ACPI_ECAM_BASE: u64 = 0xE000_0000;
pub const ACPI_ECAM_SIZE: u64 = 256 << 20; // 256 MiB Q35/OVMF standard ECAM (0xE000_0000..0xF000_0000)
pub const ACPI_SCI_IRQ: u16 = 9;

/// Guest ACPI configuration describing SMP count, RAM splits, and PCIe MMIO apertures.
#[derive(Clone, Copy, Debug)]
pub struct GuestAcpiConfig {
    pub vcpu_count: u8,
    pub ram: GuestRamLayout,
    pub pci_mmio32_start: u32,
    pub pci_mmio32_end: u32,
    pub pci_mmio64_start: u64,
    pub pci_mmio64_end: u64,
}

impl GuestAcpiConfig {
    pub const fn new(vcpu_count: u8, ram: GuestRamLayout) -> Self {
        Self {
            vcpu_count,
            ram,
            pci_mmio32_start: 0xC000_0000,
            pci_mmio32_end: 0xDFFF_FFFF,
            pci_mmio64_start: 0x4_0000_0000, // 16 GiB (above 8 GiB max split guest RAM)
            pci_mmio64_end: 0x7_FFFF_FFFF,
        }
    }
}

/// Complete set of checksum-verified ACPI tables + QEMU `fw_cfg` table-loader commands
/// ready to expose to EDK2 OVMF (`etc/acpi/rsdp`, `etc/acpi/tables`, `etc/table-loader`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestAcpiBundle {
    pub rsdp: Vec<u8>,
    pub tables: Vec<u8>,
    pub table_loader: Vec<u8>,
}

#[inline]
fn acpi_checksum(bytes: &[u8]) -> u8 {
    0u8.wrapping_sub(bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)))
}

fn finalize_sdt(buf: &mut [u8]) {
    let len = buf.len() as u32;
    buf[4..8].copy_from_slice(&len.to_le_bytes());
    buf[9] = 0;
    buf[9] = acpi_checksum(buf);
}

fn begin_sdt_header(dst: &mut Vec<u8>, sig: &[u8; 4], rev: u8) -> usize {
    let start = dst.len();
    dst.resize(start + 36, 0);
    let hdr = &mut dst[start..start + 36];
    hdr[0..4].copy_from_slice(sig);
    hdr[8] = rev;
    hdr[10..16].copy_from_slice(b"CRANOS");
    hdr[16..24].copy_from_slice(b"CRANSVM ");
    hdr[24..28].copy_from_slice(&1u32.to_le_bytes());
    hdr[28..32].copy_from_slice(b"CRAN");
    hdr[32..36].copy_from_slice(&1u32.to_le_bytes());
    start
}

// Encodes an ACPI AML PkgLength (1-byte if < 64, 2-byte if < 4096, 3-byte if < 1 MiB)
// in place without intermediate allocations.
#[inline]
fn aml_begin(dst: &mut Vec<u8>, opcode: &[u8]) -> usize {
    dst.extend_from_slice(opcode);
    let len_pos = dst.len();
    dst.push(0);
    len_pos
}

fn aml_end(dst: &mut Vec<u8>, len_pos: usize) {
    let body_len = dst.len() - len_pos - 1;
    if body_len + 1 < 64 {
        dst[len_pos] = (body_len + 1) as u8;
    } else if body_len + 2 < 4096 {
        let total = body_len + 2;
        let old_end = dst.len();
        dst.push(0);
        dst.copy_within((len_pos + 1)..old_end, len_pos + 2);
        dst[len_pos] = 0x40 | ((total & 0x0F) as u8);
        dst[len_pos + 1] = (total >> 4) as u8;
    } else {
        let total = body_len + 3;
        let old_end = dst.len();
        dst.resize(old_end + 2, 0);
        dst.copy_within((len_pos + 1)..old_end, len_pos + 3);
        dst[len_pos] = 0x80 | ((total & 0x0F) as u8);
        dst[len_pos + 1] = ((total >> 4) & 0xFF) as u8;
        dst[len_pos + 2] = ((total >> 12) & 0xFF) as u8;
    }
}

#[inline]
fn write_aml_byte(dst: &mut Vec<u8>, val: u8) {
    if val <= 1 {
        dst.push(val);
    } else {
        dst.push(0x0A);
        dst.push(val);
    }
}

#[inline]
fn write_aml_dword(dst: &mut Vec<u8>, val: u32) {
    dst.push(0x0C);
    dst.extend_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_aml_name_dword(dst: &mut Vec<u8>, name: &[u8; 4], val: u32) {
    dst.push(0x08);
    dst.extend_from_slice(name);
    write_aml_dword(dst, val);
}

#[inline]
fn write_aml_name_byte(dst: &mut Vec<u8>, name: &[u8; 4], val: u8) {
    dst.push(0x08);
    dst.extend_from_slice(name);
    write_aml_byte(dst, val);
}

#[inline]
fn aml_eisa_id(id: &str) -> u32 {
    let b = id.as_bytes();
    let c0 = (b[0] - b'@') as u32;
    let c1 = (b[1] - b'@') as u32;
    let c2 = (b[2] - b'@') as u32;
    let hex = |c: u8| match c {
        b'0'..=b'9' => (c - b'0') as u32,
        b'A'..=b'F' => (c - b'A' + 10) as u32,
        _ => 0,
    };
    let v = (c0 << 26)
        | (c1 << 21)
        | (c2 << 16)
        | (hex(b[3]) << 12)
        | (hex(b[4]) << 8)
        | (hex(b[5]) << 4)
        | hex(b[6]);
    v.swap_bytes()
}

fn write_aml_buffer_with<F: FnOnce(&mut Vec<u8>)>(dst: &mut Vec<u8>, fill: F) {
    let len_pos = aml_begin(dst, &[0x11]);
    let hdr = dst.len();
    dst.extend_from_slice(&[0x0A, 0]);
    let data_start = dst.len();
    fill(dst);
    let data_len = dst.len() - data_start;
    if data_len <= 0xFF {
        dst[hdr] = 0x0A;
        dst[hdr + 1] = data_len as u8;
    } else {
        let old_end = dst.len();
        dst.push(0);
        dst.copy_within(data_start..old_end, data_start + 1);
        dst[hdr] = 0x0B;
        let le = (data_len as u16).to_le_bytes();
        dst[hdr + 1] = le[0];
        dst[hdr + 2] = le[1];
    }
    aml_end(dst, len_pos);
}

#[inline]
fn write_prt_entry(dst: &mut Vec<u8>, addr: u32, gsi: u8) {
    let pkg = aml_begin(dst, &[0x12]);
    dst.push(4);
    write_aml_dword(dst, addr);
    write_aml_byte(dst, 0);
    write_aml_byte(dst, 0);
    write_aml_byte(dst, gsi);
    aml_end(dst, pkg);
}

// Builds a minimal valid DSDT advertising `\_SB.PCI0` (PCIe host bridge with 32-bit/64-bit
// MMIO + I/O windows) and `\_S5` (clean ACPI poweroff sleep state).
fn write_dsdt(cfg: &GuestAcpiConfig, dst: &mut Vec<u8>) {
    let dsdt_start = begin_sdt_header(dst, b"DSDT", 2);
    let sb_len = aml_begin(dst, &[0x10]); // Scope("_SB_")
    dst.extend_from_slice(b"_SB_");

    let pci0_len = aml_begin(dst, &[0x5B, 0x82]); // Device("PCI0")
    dst.extend_from_slice(b"PCI0");
    write_aml_name_dword(dst, b"_HID", aml_eisa_id("PNP0A08"));
    write_aml_name_dword(dst, b"_CID", aml_eisa_id("PNP0A03"));
    write_aml_name_byte(dst, b"_UID", 0);
    write_aml_name_byte(dst, b"_BBN", 0);
    write_aml_name_byte(dst, b"_SEG", 0);

    dst.push(0x08);
    dst.extend_from_slice(b"_CRS");
    write_aml_buffer_with(dst, |crs| {
        // WordBusNumber descriptor: Bus 0..0 (length 1)
        crs.extend_from_slice(&[
            0x88, 0x0D, 0x00, 0x02, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x01, 0x00,
        ]);
        // WordIO descriptor: 0x0000..0x0CF7 (length 0x0CF8)
        crs.extend_from_slice(&[
            0x88, 0x0D, 0x00, 0x01, 0x0C, 0x03, 0x00, 0x00, 0x00, 0x00, 0xF7, 0x0C, 0x00, 0x00,
            0xF8, 0x0C,
        ]);
        // WordIO descriptor: 0x0D00..0xFFFF (length 0xF300)
        crs.extend_from_slice(&[
            0x88, 0x0D, 0x00, 0x01, 0x0C, 0x03, 0x00, 0x00, 0x00, 0x0D, 0xFF, 0xFF, 0x00, 0x00,
            0x00, 0xF3,
        ]);
        // DWordMemory descriptor: 32-bit PCI MMIO window
        let mmio32_len = cfg
            .pci_mmio32_end
            .saturating_sub(cfg.pci_mmio32_start)
            .saturating_add(1);
        crs.extend_from_slice(&[0x87, 0x17, 0x00, 0x00, 0x0C, 0x01]);
        crs.extend_from_slice(&0u32.to_le_bytes());
        crs.extend_from_slice(&cfg.pci_mmio32_start.to_le_bytes());
        crs.extend_from_slice(&cfg.pci_mmio32_end.to_le_bytes());
        crs.extend_from_slice(&0u32.to_le_bytes());
        crs.extend_from_slice(&mmio32_len.to_le_bytes());

        // QWordMemory descriptor: 64-bit PCI MMIO window
        let mmio64_len = cfg
            .pci_mmio64_end
            .saturating_sub(cfg.pci_mmio64_start)
            .saturating_add(1);
        crs.extend_from_slice(&[0x8A, 0x2B, 0x00, 0x00, 0x0C, 0x01]);
        crs.extend_from_slice(&0u64.to_le_bytes());
        crs.extend_from_slice(&cfg.pci_mmio64_start.to_le_bytes());
        crs.extend_from_slice(&cfg.pci_mmio64_end.to_le_bytes());
        crs.extend_from_slice(&0u64.to_le_bytes());
        crs.extend_from_slice(&mmio64_len.to_le_bytes());

        // EndTag
        crs.extend_from_slice(&[0x79, 0x00]);
    });

    // ACPI 6.6 §6.2.14 PCI Routing Table (`_PRT`): direct GSI routes.
    dst.push(0x08);
    dst.extend_from_slice(b"_PRT");
    let prt_pkg = aml_begin(dst, &[0x12]);
    dst.push(3);
    write_prt_entry(dst, 0x0003_FFFF, 11);
    write_prt_entry(dst, 0x0004_FFFF, 10);
    write_prt_entry(dst, 0x0005_FFFF, 16);
    aml_end(dst, prt_pkg);

    // ICH9 LPC / ISA bridge (`00:1F.0`) with PS/2 keyboard (`PNP0303`) & mouse (`PNP0F13`).
    let isa_len = aml_begin(dst, &[0x5B, 0x82]);
    dst.extend_from_slice(b"ISA_");
    write_aml_name_dword(dst, b"_ADR", 0x001F_0000);

    const KBD_CRS: [u8; 21] = [
        0x47, 0x01, 0x60, 0x00, 0x60, 0x00, 0x01, 0x01, 0x47, 0x01, 0x64, 0x00, 0x64, 0x00, 0x01,
        0x01, 0x22, 0x02, 0x00, 0x79, 0x00,
    ];
    let kbd_len = aml_begin(dst, &[0x5B, 0x82]);
    dst.extend_from_slice(b"KBD_");
    write_aml_name_dword(dst, b"_HID", aml_eisa_id("PNP0303"));
    write_aml_name_byte(dst, b"_STA", 0x0F);
    dst.push(0x08);
    dst.extend_from_slice(b"_CRS");
    write_aml_buffer_with(dst, |buf| buf.extend_from_slice(&KBD_CRS));
    aml_end(dst, kbd_len);

    const MOU_CRS: [u8; 5] = [0x22, 0x00, 0x10, 0x79, 0x00];
    let mou_len = aml_begin(dst, &[0x5B, 0x82]);
    dst.extend_from_slice(b"MOU_");
    write_aml_name_dword(dst, b"_HID", aml_eisa_id("PNP0F13"));
    write_aml_name_byte(dst, b"_STA", 0x0F);
    dst.push(0x08);
    dst.extend_from_slice(b"_CRS");
    write_aml_buffer_with(dst, |buf| buf.extend_from_slice(&MOU_CRS));
    aml_end(dst, mou_len);

    aml_end(dst, isa_len);
    aml_end(dst, pci0_len);
    aml_end(dst, sb_len);

    // Name(_S5_, Package(4) { 5, 0, 0, 0 }) for clean ACPI shutdown via PM1a_CNT SLP_TYP=5.
    const S5_PKG: [u8; 13] = [
        0x08, b'_', b'S', b'5', b'_', 0x12, 0x07, 0x04, 0x0A, 0x05, 0x00, 0x00, 0x00,
    ];
    dst.extend_from_slice(&S5_PKG);
    finalize_sdt(&mut dst[dsdt_start..]);
}

fn write_facs(dst: &mut Vec<u8>) {
    let start = dst.len();
    dst.resize(start + 64, 0);
    let facs = &mut dst[start..start + 64];
    facs[0..4].copy_from_slice(b"FACS");
    facs[4..8].copy_from_slice(&64u32.to_le_bytes());
    facs[32] = 2;
}

fn write_fadt(facs_off: u32, dsdt_off: u32, dst: &mut Vec<u8>) -> u32 {
    let start = begin_sdt_header(dst, b"FACP", 6);
    dst.resize(start + 276, 0);
    let fadt = &mut dst[start..start + 276];
    fadt[36..40].copy_from_slice(&facs_off.to_le_bytes());
    fadt[40..44].copy_from_slice(&dsdt_off.to_le_bytes());
    fadt[46..48].copy_from_slice(&ACPI_SCI_IRQ.to_le_bytes());
    fadt[56..60].copy_from_slice(&(ACPI_PM1A_EVT_PORT as u32).to_le_bytes());
    fadt[64..68].copy_from_slice(&(ACPI_PM1A_CNT_PORT as u32).to_le_bytes());
    fadt[76..80].copy_from_slice(&(ACPI_PM_TMR_PORT as u32).to_le_bytes());
    fadt[88] = 4;
    fadt[89] = 2;
    fadt[91] = 4;
    fadt[108] = 0x32;
    fadt[109..111].copy_from_slice(&0x0003u16.to_le_bytes());
    let flags: u32 = (1 << 0) | (1 << 4) | (1 << 5) | (1 << 10);
    fadt[112..116].copy_from_slice(&flags.to_le_bytes());
    fadt[116] = 1;
    fadt[117] = 8;
    fadt[119] = 1;
    fadt[120..128].copy_from_slice(&(ACPI_RESET_PORT as u64).to_le_bytes());
    fadt[128] = 0x06;
    fadt[132..140].copy_from_slice(&(facs_off as u64).to_le_bytes());
    fadt[140..148].copy_from_slice(&(dsdt_off as u64).to_le_bytes());
    let write_io_gas = |buf: &mut [u8], off: usize, bits: u8, port: u16| {
        buf[off] = 1;
        buf[off + 1] = bits;
        buf[off + 3] = if bits == 32 { 3 } else { 2 };
        buf[off + 4..off + 12].copy_from_slice(&(port as u64).to_le_bytes());
    };
    write_io_gas(fadt, 148, 32, ACPI_PM1A_EVT_PORT);
    write_io_gas(fadt, 172, 16, ACPI_PM1A_CNT_PORT);
    write_io_gas(fadt, 208, 32, ACPI_PM_TMR_PORT);
    fadt[4..8].copy_from_slice(&276u32.to_le_bytes());
    fadt[9] = 0;
    276
}

fn write_madt(vcpu_count: u8, dst: &mut Vec<u8>) {
    let start = begin_sdt_header(dst, b"APIC", 4);
    dst.extend_from_slice(&GUEST_LAPIC_BASE.to_le_bytes());
    dst.extend_from_slice(&1u32.to_le_bytes());
    for id in 0..vcpu_count.max(1) {
        dst.extend_from_slice(&[0, 8, id, id]);
        dst.extend_from_slice(&1u32.to_le_bytes());
    }
    dst.extend_from_slice(&[1, 12, 0, 0]);
    dst.extend_from_slice(&(IOAPIC_MMIO_BASE as u32).to_le_bytes());
    dst.extend_from_slice(&0u32.to_le_bytes());
    dst.extend_from_slice(&[2, 10, 0, 0]);
    dst.extend_from_slice(&2u32.to_le_bytes());
    dst.extend_from_slice(&0u16.to_le_bytes());
    dst.extend_from_slice(&[2, 10, 0, 9]);
    dst.extend_from_slice(&9u32.to_le_bytes());
    dst.extend_from_slice(&0x000Du16.to_le_bytes());
    finalize_sdt(&mut dst[start..]);
}

fn write_mcfg(dst: &mut Vec<u8>) {
    let start = begin_sdt_header(dst, b"MCFG", 1);
    dst.extend_from_slice(&0u64.to_le_bytes());
    dst.extend_from_slice(&ACPI_ECAM_BASE.to_le_bytes());
    dst.extend_from_slice(&0u16.to_le_bytes());
    dst.push(0);
    dst.push(0);
    dst.extend_from_slice(&0u32.to_le_bytes());
    finalize_sdt(&mut dst[start..]);
}

fn write_hpet(dst: &mut Vec<u8>) {
    let start = begin_sdt_header(dst, b"HPET", 1);
    let block_id: u32 = 0x8086_A201;
    dst.extend_from_slice(&block_id.to_le_bytes());
    dst.extend_from_slice(&[0, 64, 0, 0]);
    dst.extend_from_slice(&ACPI_HPET_BASE.to_le_bytes());
    dst.push(0);
    dst.extend_from_slice(&128u16.to_le_bytes());
    dst.push(0);
    finalize_sdt(&mut dst[start..]);
}

// QEMU linker/loader 128-byte command structs (`etc/table-loader`).
const LOADER_CMD_ALLOCATE: u32 = 1;
const LOADER_CMD_ADD_POINTER: u32 = 2;
const LOADER_CMD_ADD_CHECKSUM: u32 = 3;

#[inline]
fn loader_name(dst: &mut [u8], name: &str) {
    let bytes = name.as_bytes();
    let n = bytes.len().min(56);
    dst[..n].copy_from_slice(&bytes[..n]);
}

fn push_loader_allocate(dst: &mut Vec<u8>, file: &str, align: u32, zone: u8) {
    let off = dst.len();
    dst.resize(off + 128, 0);
    let cmd = &mut dst[off..off + 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ALLOCATE.to_le_bytes());
    loader_name(&mut cmd[4..60], file);
    cmd[60..64].copy_from_slice(&align.to_le_bytes());
    cmd[64] = zone;
}

fn push_loader_add_pointer(dst: &mut Vec<u8>, dest: &str, src: &str, offset: u32, size: u8) {
    let off = dst.len();
    dst.resize(off + 128, 0);
    let cmd = &mut dst[off..off + 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ADD_POINTER.to_le_bytes());
    loader_name(&mut cmd[4..60], dest);
    loader_name(&mut cmd[60..116], src);
    cmd[116..120].copy_from_slice(&offset.to_le_bytes());
    cmd[120] = size;
}

fn push_loader_add_checksum(
    dst: &mut Vec<u8>,
    file: &str,
    result_off: u32,
    start: u32,
    length: u32,
) {
    let off = dst.len();
    dst.resize(off + 128, 0);
    let cmd = &mut dst[off..off + 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ADD_CHECKSUM.to_le_bytes());
    loader_name(&mut cmd[4..60], file);
    cmd[60..64].copy_from_slice(&result_off.to_le_bytes());
    cmd[64..68].copy_from_slice(&start.to_le_bytes());
    cmd[68..72].copy_from_slice(&length.to_le_bytes());
}

#[inline]
fn align16(v: &mut Vec<u8>) {
    let rem = v.len() % 16;
    if rem != 0 {
        v.resize(v.len() + (16 - rem), 0);
    }
}

/// Generates the full ACPI 2.0+ table blob, RSDP, and QEMU `etc/table-loader` script directly
/// into reusable `out` buffers with zero intermediate table allocations.
pub fn build_guest_acpi_into(cfg: &GuestAcpiConfig, out: &mut GuestAcpiBundle) {
    let tables = &mut out.tables;
    tables.clear();
    let min_cap = 1536 + usize::from(cfg.vcpu_count) * 8;
    if tables.capacity() < min_cap {
        tables.reserve(min_cap);
    }

    // Place FACS at offset 0 so `loader_allocate("etc/acpi/tables", 64, 1)` guarantees 64-byte alignment.
    let facs_off = tables.len() as u32;
    write_facs(tables);
    align16(tables);

    let dsdt_off = tables.len() as u32;
    write_dsdt(cfg, tables);
    align16(tables);

    let fadt_off = tables.len() as u32;
    let fadt_len = write_fadt(facs_off, dsdt_off, tables);
    align16(tables);

    let madt_off = tables.len() as u32;
    write_madt(cfg.vcpu_count, tables);
    align16(tables);

    let mcfg_off = tables.len() as u32;
    write_mcfg(tables);
    align16(tables);

    let hpet_off = tables.len() as u32;
    write_hpet(tables);
    align16(tables);

    // 32-bit RSDT pointing to FADT, MADT, MCFG, HPET (required by Windows ACPI.SYS alongside XSDT).
    let rsdt_off = tables.len() as u32;
    let rsdt_start = begin_sdt_header(tables, b"RSDT", 1);
    for off in [fadt_off, madt_off, mcfg_off, hpet_off] {
        tables.extend_from_slice(&off.to_le_bytes());
    }
    let rsdt_len = (tables.len() - rsdt_start) as u32;
    tables[rsdt_start + 4..rsdt_start + 8].copy_from_slice(&rsdt_len.to_le_bytes());
    tables[rsdt_start + 9] = 0;
    align16(tables);

    // 64-bit XSDT pointing to FADT, MADT, MCFG, HPET (relative offsets patched by table-loader).
    let xsdt_off = tables.len() as u32;
    let xsdt_start = begin_sdt_header(tables, b"XSDT", 1);
    for off in [fadt_off, madt_off, mcfg_off, hpet_off] {
        tables.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let xsdt_len = (tables.len() - xsdt_start) as u32;
    tables[xsdt_start + 4..xsdt_start + 8].copy_from_slice(&xsdt_len.to_le_bytes());
    tables[xsdt_start + 9] = 0;

    // RSDP v2 (36 bytes): both RSDT (offset 16) and XSDT (offset 24) patched by table-loader.
    let rsdp = &mut out.rsdp;
    rsdp.clear();
    rsdp.resize(36, 0);
    rsdp[0..8].copy_from_slice(b"RSD PTR ");
    rsdp[9..15].copy_from_slice(b"CRANOS");
    rsdp[15] = 2;
    rsdp[16..20].copy_from_slice(&rsdt_off.to_le_bytes());
    rsdp[20..24].copy_from_slice(&36u32.to_le_bytes());
    rsdp[24..32].copy_from_slice(&(xsdt_off as u64).to_le_bytes());

    let loader = &mut out.table_loader;
    loader.clear();
    if loader.capacity() < 21 * 128 {
        loader.reserve(21 * 128);
    }
    push_loader_allocate(loader, "etc/acpi/tables", 64, 1);
    push_loader_allocate(loader, "etc/acpi/rsdp", 16, 2);
    push_loader_add_pointer(
        loader,
        "etc/acpi/tables",
        "etc/acpi/tables",
        fadt_off + 36,
        4,
    );
    push_loader_add_pointer(
        loader,
        "etc/acpi/tables",
        "etc/acpi/tables",
        fadt_off + 40,
        4,
    );
    push_loader_add_pointer(
        loader,
        "etc/acpi/tables",
        "etc/acpi/tables",
        fadt_off + 132,
        8,
    );
    push_loader_add_pointer(
        loader,
        "etc/acpi/tables",
        "etc/acpi/tables",
        fadt_off + 140,
        8,
    );
    push_loader_add_checksum(loader, "etc/acpi/tables", fadt_off + 9, fadt_off, fadt_len);
    for i in 0..4u32 {
        push_loader_add_pointer(
            loader,
            "etc/acpi/tables",
            "etc/acpi/tables",
            rsdt_off + 36 + i * 4,
            4,
        );
    }
    push_loader_add_checksum(loader, "etc/acpi/tables", rsdt_off + 9, rsdt_off, rsdt_len);
    for i in 0..4u32 {
        push_loader_add_pointer(
            loader,
            "etc/acpi/tables",
            "etc/acpi/tables",
            xsdt_off + 36 + i * 8,
            8,
        );
    }
    push_loader_add_checksum(loader, "etc/acpi/tables", xsdt_off + 9, xsdt_off, xsdt_len);
    push_loader_add_pointer(loader, "etc/acpi/rsdp", "etc/acpi/tables", 16, 4);
    push_loader_add_pointer(loader, "etc/acpi/rsdp", "etc/acpi/tables", 24, 8);
    push_loader_add_checksum(loader, "etc/acpi/rsdp", 8, 0, 20);
    push_loader_add_checksum(loader, "etc/acpi/rsdp", 32, 0, 36);
}

/// Generates the full ACPI 2.0+ table blob, RSDP, and QEMU `etc/table-loader` script for OVMF.
pub fn build_guest_acpi(cfg: &GuestAcpiConfig) -> GuestAcpiBundle {
    let mut out = GuestAcpiBundle::default();
    build_guest_acpi_into(cfg, &mut out);
    out
}

/// Writes QEMU `etc/e820` table entries (`20 bytes` each) directly into `out`, reusing its capacity.
#[inline]
pub fn build_fw_cfg_e820_into(ram: GuestRamLayout, out: &mut Vec<u8>) {
    let mut tmp = [0u8; 40];
    let mut written = 0usize;
    let low = ram.low_bytes();
    if low != 0 {
        tmp[8..16].copy_from_slice(&low.to_le_bytes());
        tmp[16..20].copy_from_slice(&1u32.to_le_bytes());
        written = 20;
    }
    if ram.has_high_ram() {
        let high = ram.high_bytes();
        if high != 0 {
            tmp[written..written + 8].copy_from_slice(&HIGH_RAM_GPA_BASE.to_le_bytes());
            tmp[written + 8..written + 16].copy_from_slice(&high.to_le_bytes());
            tmp[written + 16..written + 20].copy_from_slice(&1u32.to_le_bytes());
            written += 20;
        }
    }
    out.clear();
    out.extend_from_slice(&tmp[..written]);
}

/// Builds QEMU `etc/e820` table entries (`20 bytes` each: `addr: u64`, `len: u64`, `kind: u32`)
/// so OVMF discovers low RAM (`< 0xD000_0000`) and high RAM (`>= 4 GiB`) cleanly.
pub fn build_fw_cfg_e820(ram: GuestRamLayout) -> Vec<u8> {
    let mut out = Vec::with_capacity(40);
    build_fw_cfg_e820_into(ram, &mut out);
    out
}

#[cfg(test)]
#[path = "tests/guest_acpi_tests.rs"]
mod tests;
