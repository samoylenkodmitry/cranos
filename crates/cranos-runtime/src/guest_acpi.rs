//! ACPI 2.0+ table builder and QEMU `fw_cfg` table-loader generator for OVMF UEFI & Windows 11
//! AMD SVM guests (`RSDP`, `XSDT`, `FADT`, `MADT`, `MCFG`, `HPET`, `DSDT`).

use alloc::vec;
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
#[derive(Clone, Debug)]
pub struct GuestAcpiBundle {
    pub rsdp: Vec<u8>,
    pub tables: Vec<u8>,
    pub table_loader: Vec<u8>,
}

fn acpi_checksum(bytes: &[u8]) -> u8 {
    0u8.wrapping_sub(bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)))
}

fn finalize_sdt(buf: &mut [u8]) {
    let len = buf.len() as u32;
    buf[4..8].copy_from_slice(&len.to_le_bytes());
    buf[9] = 0;
    buf[9] = acpi_checksum(buf);
}

fn sdt_header(sig: &[u8; 4], rev: u8) -> Vec<u8> {
    let mut out = vec![0u8; 36];
    out[0..4].copy_from_slice(sig);
    out[8] = rev;
    out[10..16].copy_from_slice(b"CRANOS"); // OEM ID
    out[16..24].copy_from_slice(b"CRANSVM "); // OEM Table ID
    out[24..28].copy_from_slice(&1u32.to_le_bytes()); // OEM Revision
    out[28..32].copy_from_slice(b"CRAN"); // Creator ID
    out[32..36].copy_from_slice(&1u32.to_le_bytes()); // Creator Rev
    out
}

/// Encodes an ACPI AML PkgLength (1-byte if < 64, 2-byte if < 4096, 3-byte if < 1 MiB).
fn aml_pkg_len(body_len: usize) -> Vec<u8> {
    if body_len + 1 < 64 {
        vec![(body_len + 1) as u8]
    } else if body_len + 2 < 4096 {
        let total = body_len + 2;
        vec![0x40 | ((total & 0x0F) as u8), (total >> 4) as u8]
    } else {
        let total = body_len + 3;
        vec![
            0x80 | ((total & 0x0F) as u8),
            ((total >> 4) & 0xFF) as u8,
            ((total >> 12) & 0xFF) as u8,
        ]
    }
}

fn aml_scope(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.extend_from_slice(name);
    inner.extend_from_slice(body);
    let mut out = vec![0x10]; // ScopeOp
    out.extend_from_slice(&aml_pkg_len(inner.len()));
    out.extend_from_slice(&inner);
    out
}

fn aml_device(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.extend_from_slice(name);
    inner.extend_from_slice(body);
    let mut out = vec![0x5B, 0x82]; // ExtOp DeviceOp
    out.extend_from_slice(&aml_pkg_len(inner.len()));
    out.extend_from_slice(&inner);
    out
}

fn aml_name_dword(name: &[u8; 4], val: u32) -> Vec<u8> {
    let mut out = vec![0x08]; // NameOp
    out.extend_from_slice(name);
    out.push(0x0C); // DWordPrefix
    out.extend_from_slice(&val.to_le_bytes());
    out
}

fn aml_byte(val: u8) -> Vec<u8> {
    if val == 0 {
        vec![0x00]
    } else if val == 1 {
        vec![0x01]
    } else {
        vec![0x0A, val]
    }
}

fn aml_dword(val: u32) -> Vec<u8> {
    let mut out = vec![0x0C];
    out.extend_from_slice(&val.to_le_bytes());
    out
}

fn aml_package(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut inner = Vec::new();
    inner.push(elements.len() as u8);
    for elem in elements {
        inner.extend_from_slice(elem);
    }
    let mut out = vec![0x12]; // PackageOp
    out.extend_from_slice(&aml_pkg_len(inner.len()));
    out.extend_from_slice(&inner);
    out
}

fn aml_name_byte(name: &[u8; 4], val: u8) -> Vec<u8> {
    let mut out = vec![0x08];
    out.extend_from_slice(name);
    out.extend_from_slice(&aml_byte(val));
    out
}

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

fn aml_buffer(data: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(6 + data.len());
    if data.len() <= 0xFF {
        inner.push(0x0A);
        inner.push(data.len() as u8);
    } else {
        inner.push(0x0B);
        inner.extend_from_slice(&(data.len() as u16).to_le_bytes());
    }
    inner.extend_from_slice(data);
    let mut out = vec![0x11]; // BufferOp
    out.extend_from_slice(&aml_pkg_len(inner.len()));
    out.extend_from_slice(&inner);
    out
}

/// Builds a minimal valid DSDT advertising `\_SB.PCI0` (PCIe host bridge with 32-bit/64-bit
/// MMIO + I/O windows) and `\_S5` (clean ACPI poweroff sleep state).
fn build_dsdt(cfg: &GuestAcpiConfig) -> Vec<u8> {
    let mut crs = Vec::new();
    // WordBusNumber descriptor: Bus 0..0 (length 1)
    crs.extend_from_slice(&[
        0x88, 0x0D, 0x00, 0x02, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00,
    ]);
    // WordIO descriptor: 0x0000..0x0CF7 (length 0x0CF8)
    crs.extend_from_slice(&[
        0x88, 0x0D, 0x00, 0x01, 0x0C, 0x03, 0x00, 0x00, 0x00, 0x00, 0xF7, 0x0C, 0x00, 0x00, 0xF8,
        0x0C,
    ]);
    // WordIO descriptor: 0x0D00..0xFFFF (length 0xF300)
    crs.extend_from_slice(&[
        0x88, 0x0D, 0x00, 0x01, 0x0C, 0x03, 0x00, 0x00, 0x00, 0x0D, 0xFF, 0xFF, 0x00, 0x00, 0x00,
        0xF3,
    ]);
    // DWordMemory descriptor: 32-bit PCI MMIO window
    let mmio32_len = cfg
        .pci_mmio32_end
        .saturating_sub(cfg.pci_mmio32_start)
        .saturating_add(1);
    crs.extend_from_slice(&[0x87, 0x17, 0x00, 0x00, 0x0C, 0x01]);
    crs.extend_from_slice(&0u32.to_le_bytes()); // Granularity
    crs.extend_from_slice(&cfg.pci_mmio32_start.to_le_bytes());
    crs.extend_from_slice(&cfg.pci_mmio32_end.to_le_bytes());
    crs.extend_from_slice(&0u32.to_le_bytes()); // Translation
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

    let mut pci0_body = Vec::new();
    pci0_body.extend_from_slice(&aml_name_dword(b"_HID", aml_eisa_id("PNP0A08")));
    pci0_body.extend_from_slice(&aml_name_dword(b"_CID", aml_eisa_id("PNP0A03")));
    pci0_body.extend_from_slice(&aml_name_byte(b"_UID", 0));
    pci0_body.extend_from_slice(&aml_name_byte(b"_BBN", 0));
    pci0_body.extend_from_slice(&aml_name_byte(b"_SEG", 0));
    pci0_body.push(0x08); // Name(_CRS, Buffer(...) { ... })
    pci0_body.extend_from_slice(b"_CRS");
    pci0_body.extend_from_slice(&aml_buffer(&crs));
    // ACPI 6.6 §6.2.14 PCI Routing Table (`_PRT`): direct GSI routes for:
    // - `00:03.0` NVMe INTA (`Address = 0x0003FFFF`, `Pin = 0`, `Source = 0`, `GSI = 11`)
    // - `00:04.0` xHCI INTA (`Address = 0x0004FFFF`, `Pin = 0`, `Source = 0`, `GSI = 10`)
    // - `00:05.0` Intel 82540EM INTA (`Address = 0x0005FFFF`, `Pin = 0`, `Source = 0`, `GSI = 16`)
    // Bochs VGA (`00:02.0`) advertises Interrupt Pin = 0 and needs no `_PRT` entry.
    let prt_nvme = aml_package(&[
        aml_dword(0x0003_FFFF),
        aml_byte(0),
        aml_byte(0),
        aml_byte(11),
    ]);
    let prt_xhci = aml_package(&[
        aml_dword(0x0004_FFFF),
        aml_byte(0),
        aml_byte(0),
        aml_byte(10),
    ]);
    let prt_e1000 = aml_package(&[
        aml_dword(0x0005_FFFF),
        aml_byte(0),
        aml_byte(0),
        aml_byte(16),
    ]);
    pci0_body.push(0x08); // Name(_PRT, Package(3) { ... })
    pci0_body.extend_from_slice(b"_PRT");
    pci0_body.extend_from_slice(&aml_package(&[prt_nvme, prt_xhci, prt_e1000]));

    // ICH9 LPC / ISA bridge (`00:1F.0`) with standard PS/2 keyboard (`PNP0303`) and
    // auxiliary mouse (`PNP0F13`) so Windows 11 UEFI enumerates and loads `i8042prt.sys`.
    let kbd_crs: [u8; 21] = [
        0x47, 0x01, 0x60, 0x00, 0x60, 0x00, 0x01, 0x01, // IO(Decode16, 0x60, 0x60, 1, 1)
        0x47, 0x01, 0x64, 0x00, 0x64, 0x00, 0x01, 0x01, // IO(Decode16, 0x64, 0x64, 1, 1)
        0x22, 0x02, 0x00, // IRQNoFlags() { 1 }
        0x79, 0x00, // EndTag
    ];
    let mut kbd_body = Vec::new();
    kbd_body.extend_from_slice(&aml_name_dword(b"_HID", aml_eisa_id("PNP0303")));
    kbd_body.extend_from_slice(&aml_name_byte(b"_STA", 0x0F));
    kbd_body.push(0x08);
    kbd_body.extend_from_slice(b"_CRS");
    kbd_body.extend_from_slice(&aml_buffer(&kbd_crs));

    let mou_crs: [u8; 5] = [
        0x22, 0x00, 0x10, // IRQNoFlags() { 12 }
        0x79, 0x00, // EndTag
    ];
    let mut mou_body = Vec::new();
    mou_body.extend_from_slice(&aml_name_dword(b"_HID", aml_eisa_id("PNP0F13")));
    mou_body.extend_from_slice(&aml_name_byte(b"_STA", 0x0F));
    mou_body.push(0x08);
    mou_body.extend_from_slice(b"_CRS");
    mou_body.extend_from_slice(&aml_buffer(&mou_crs));

    let mut isa_body = Vec::new();
    isa_body.extend_from_slice(&aml_name_dword(b"_ADR", 0x001F_0000));
    isa_body.extend_from_slice(&aml_device(b"KBD_", &kbd_body));
    isa_body.extend_from_slice(&aml_device(b"MOU_", &mou_body));
    pci0_body.extend_from_slice(&aml_device(b"ISA_", &isa_body));

    // Name(_S5_, Package(4) { 5, 0, 0, 0 }) for clean ACPI shutdown via PM1a_CNT SLP_TYP=5.
    let s5_pkg: [u8; 13] = [
        0x08, b'_', b'S', b'5', b'_', // NameOp "_S5_"
        0x12, 0x07, 0x04, // PackageOp, PkgLen=7, NumElements=4
        0x0A, 0x05, // BytePrefix 5
        0x00, 0x00, 0x00,
    ];

    let pci0 = aml_device(b"PCI0", &pci0_body);
    let sb = aml_scope(b"_SB_", &pci0);

    let mut dsdt = sdt_header(b"DSDT", 2);
    dsdt.extend_from_slice(&sb);
    dsdt.extend_from_slice(&s5_pkg);
    finalize_sdt(&mut dsdt);
    dsdt
}

fn build_facs() -> Vec<u8> {
    // 64-byte Firmware ACPI Control Structure (ACPI 6.x Table 5.15, 64-byte aligned).
    let mut facs = vec![0u8; 64];
    facs[0..4].copy_from_slice(b"FACS");
    facs[4..8].copy_from_slice(&64u32.to_le_bytes()); // Length
    facs[32] = 2; // Version = 2 (ACPI 2.0+)
    facs
}

fn build_fadt() -> Vec<u8> {
    let mut fadt = sdt_header(b"FACP", 6);
    fadt.resize(276, 0);
    // SCI_INT (offset 46)
    fadt[46..48].copy_from_slice(&ACPI_SCI_IRQ.to_le_bytes());
    // PM1a_EVT_BLK (offset 56), PM1a_CNT_BLK (offset 64), PM_TMR_BLK (offset 76)
    fadt[56..60].copy_from_slice(&(ACPI_PM1A_EVT_PORT as u32).to_le_bytes());
    fadt[64..68].copy_from_slice(&(ACPI_PM1A_CNT_PORT as u32).to_le_bytes());
    fadt[76..80].copy_from_slice(&(ACPI_PM_TMR_PORT as u32).to_le_bytes());
    fadt[88] = 4; // PM1_EVT_LEN
    fadt[89] = 2; // PM1_CNT_LEN
    fadt[91] = 4; // PM_TMR_LEN
    // CENTURY (offset 108): CMOS register 0x32 holds the BCD/binary century.
    fadt[108] = 0x32;
    // IAPC_BOOT_ARCH (offset 109..111): LEGACY_DEVICES (bit 0) | 8042 (bit 1)
    fadt[109..111].copy_from_slice(&0x0003u16.to_le_bytes());
    // Flags (offset 112): WBINVD (bit 0) | PWR_BUTTON (bit 4) | SLP_BUTTON (bit 5) | RESET_REG_SUP (bit 10)
    let flags: u32 = (1 << 0) | (1 << 4) | (1 << 5) | (1 << 10);
    fadt[112..116].copy_from_slice(&flags.to_le_bytes());
    // RESET_REG GAS (offset 116..128): System I/O (1), width=8, access=1, addr=0x0CF9
    fadt[116] = 1;
    fadt[117] = 8;
    fadt[119] = 1;
    fadt[120..128].copy_from_slice(&(ACPI_RESET_PORT as u64).to_le_bytes());
    fadt[128] = 0x06; // RESET_VALUE (full reset)
    // X_PM1a_EVT_BLK (offset 148), X_PM1a_CNT_BLK (offset 172), X_PM_TMR_BLK (offset 208)
    let write_io_gas = |buf: &mut [u8], off: usize, bits: u8, port: u16| {
        buf[off] = 1; // System I/O
        buf[off + 1] = bits;
        buf[off + 3] = if bits == 32 { 3 } else { 2 };
        buf[off + 4..off + 12].copy_from_slice(&(port as u64).to_le_bytes());
    };
    write_io_gas(&mut fadt, 148, 32, ACPI_PM1A_EVT_PORT);
    write_io_gas(&mut fadt, 172, 16, ACPI_PM1A_CNT_PORT);
    write_io_gas(&mut fadt, 208, 32, ACPI_PM_TMR_PORT);
    finalize_sdt(&mut fadt);
    fadt
}

fn build_madt(vcpu_count: u8) -> Vec<u8> {
    let mut madt = sdt_header(b"APIC", 4);
    madt.extend_from_slice(&GUEST_LAPIC_BASE.to_le_bytes());
    madt.extend_from_slice(&1u32.to_le_bytes()); // PCAT_COMPAT (dual 8259 PIC present)

    // Processor Local APIC entries (type 0, len 8)
    for id in 0..vcpu_count.max(1) {
        madt.extend_from_slice(&[0, 8, id, id]);
        madt.extend_from_slice(&1u32.to_le_bytes()); // Enabled
    }
    // I/O APIC entry (type 1, len 12)
    madt.extend_from_slice(&[1, 12, 0, 0]);
    madt.extend_from_slice(&(IOAPIC_MMIO_BASE as u32).to_le_bytes());
    madt.extend_from_slice(&0u32.to_le_bytes()); // GSI base 0

    // Interrupt Source Override: ISA IRQ 0 -> GSI 2
    madt.extend_from_slice(&[2, 10, 0, 0]);
    madt.extend_from_slice(&2u32.to_le_bytes());
    madt.extend_from_slice(&0u16.to_le_bytes());
    // Interrupt Source Override: ISA IRQ 9 (SCI) -> GSI 9, Active High Level
    madt.extend_from_slice(&[2, 10, 0, 9]);
    madt.extend_from_slice(&9u32.to_le_bytes());
    madt.extend_from_slice(&0x000Du16.to_le_bytes());

    finalize_sdt(&mut madt);
    madt
}

fn build_mcfg() -> Vec<u8> {
    let mut mcfg = sdt_header(b"MCFG", 1);
    mcfg.extend_from_slice(&0u64.to_le_bytes()); // Reserved
    // Allocation entry (16 bytes): base=0xF800_0000, segment=0, start_bus=0, end_bus=0
    mcfg.extend_from_slice(&ACPI_ECAM_BASE.to_le_bytes());
    mcfg.extend_from_slice(&0u16.to_le_bytes());
    mcfg.push(0);
    mcfg.push(0);
    mcfg.extend_from_slice(&0u32.to_le_bytes());
    finalize_sdt(&mut mcfg);
    mcfg
}

fn build_hpet() -> Vec<u8> {
    let mut hpet = sdt_header(b"HPET", 1);
    // Event Timer Block ID: rev=1, 3 comparators, 64-bit counter, legacy route capable, vendor=0x8086
    let block_id: u32 = 0x8086_A201;
    hpet.extend_from_slice(&block_id.to_le_bytes());
    // Base Address GAS (Memory, 64-bit, addr=0xFED0_0000)
    hpet.extend_from_slice(&[0, 64, 0, 0]);
    hpet.extend_from_slice(&ACPI_HPET_BASE.to_le_bytes());
    hpet.push(0); // HPET number
    hpet.extend_from_slice(&128u16.to_le_bytes()); // Minimum periodic clock tick
    hpet.push(0); // Page protection
    finalize_sdt(&mut hpet);
    hpet
}

// QEMU linker/loader 128-byte command structs (`etc/table-loader`).
const LOADER_CMD_ALLOCATE: u32 = 1;
const LOADER_CMD_ADD_POINTER: u32 = 2;
const LOADER_CMD_ADD_CHECKSUM: u32 = 3;

fn loader_name(dst: &mut [u8], name: &str) {
    let bytes = name.as_bytes();
    let n = bytes.len().min(56);
    dst[..n].copy_from_slice(&bytes[..n]);
}

fn loader_allocate(file: &str, align: u32, zone: u8) -> [u8; 128] {
    let mut cmd = [0u8; 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ALLOCATE.to_le_bytes());
    loader_name(&mut cmd[4..60], file);
    cmd[60..64].copy_from_slice(&align.to_le_bytes());
    cmd[64] = zone; // 1 = High (ACPI reclaim), 2 = FSEG
    cmd
}

fn loader_add_pointer(dest: &str, src: &str, offset: u32, size: u8) -> [u8; 128] {
    let mut cmd = [0u8; 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ADD_POINTER.to_le_bytes());
    loader_name(&mut cmd[4..60], dest);
    loader_name(&mut cmd[60..116], src);
    cmd[116..120].copy_from_slice(&offset.to_le_bytes());
    cmd[120] = size;
    cmd
}

fn loader_add_checksum(file: &str, result_off: u32, start: u32, length: u32) -> [u8; 128] {
    let mut cmd = [0u8; 128];
    cmd[0..4].copy_from_slice(&LOADER_CMD_ADD_CHECKSUM.to_le_bytes());
    loader_name(&mut cmd[4..60], file);
    cmd[60..64].copy_from_slice(&result_off.to_le_bytes());
    cmd[64..68].copy_from_slice(&start.to_le_bytes());
    cmd[68..72].copy_from_slice(&length.to_le_bytes());
    cmd
}

fn align16(v: &mut Vec<u8>) {
    let rem = v.len() % 16;
    if rem != 0 {
        v.resize(v.len() + (16 - rem), 0);
    }
}

/// Generates the full ACPI 2.0+ table blob, RSDP, and QEMU `etc/table-loader` script for OVMF.
pub fn build_guest_acpi(cfg: &GuestAcpiConfig) -> GuestAcpiBundle {
    let facs = build_facs();
    let dsdt = build_dsdt(cfg);
    let mut fadt = build_fadt();
    let madt = build_madt(cfg.vcpu_count);
    let mcfg = build_mcfg();
    let hpet = build_hpet();

    let mut tables = Vec::new();
    // Place FACS at offset 0 so `loader_allocate("etc/acpi/tables", 64, 1)` guarantees 64-byte alignment.
    let facs_off = tables.len() as u32;
    tables.extend_from_slice(&facs);
    align16(&mut tables);

    let dsdt_off = tables.len() as u32;
    tables.extend_from_slice(&dsdt);
    align16(&mut tables);

    // Patch relative FACS and DSDT offsets into FADT; loader adds base address.
    fadt[36..40].copy_from_slice(&facs_off.to_le_bytes());
    fadt[40..44].copy_from_slice(&dsdt_off.to_le_bytes());
    fadt[132..140].copy_from_slice(&(facs_off as u64).to_le_bytes());
    fadt[140..148].copy_from_slice(&(dsdt_off as u64).to_le_bytes());
    fadt[9] = 0; // Checksum recomputed by table-loader after pointer relocation.
    let fadt_off = tables.len() as u32;
    let fadt_len = fadt.len() as u32;
    tables.extend_from_slice(&fadt);
    align16(&mut tables);

    let madt_off = tables.len() as u32;
    tables.extend_from_slice(&madt);
    align16(&mut tables);

    let mcfg_off = tables.len() as u32;
    tables.extend_from_slice(&mcfg);
    align16(&mut tables);

    let hpet_off = tables.len() as u32;
    tables.extend_from_slice(&hpet);
    align16(&mut tables);

    // 32-bit RSDT pointing to FADT, MADT, MCFG, HPET (required by Windows ACPI.SYS alongside XSDT).
    let mut rsdt = sdt_header(b"RSDT", 1);
    for off in [fadt_off, madt_off, mcfg_off, hpet_off] {
        rsdt.extend_from_slice(&off.to_le_bytes());
    }
    let rsdt_len = rsdt.len() as u32;
    rsdt[4..8].copy_from_slice(&rsdt_len.to_le_bytes());
    rsdt[9] = 0;
    let rsdt_off = tables.len() as u32;
    tables.extend_from_slice(&rsdt);
    align16(&mut tables);

    // 64-bit XSDT pointing to FADT, MADT, MCFG, HPET (relative offsets patched by table-loader).
    let mut xsdt = sdt_header(b"XSDT", 1);
    for off in [fadt_off, madt_off, mcfg_off, hpet_off] {
        xsdt.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let xsdt_len = xsdt.len() as u32;
    xsdt[4..8].copy_from_slice(&xsdt_len.to_le_bytes());
    xsdt[9] = 0;
    let xsdt_off = tables.len() as u32;
    tables.extend_from_slice(&xsdt);

    // RSDP v2 (36 bytes): both RSDT (offset 16) and XSDT (offset 24) patched by table-loader.
    let mut rsdp = vec![0u8; 36];
    rsdp[0..8].copy_from_slice(b"RSD PTR ");
    rsdp[9..15].copy_from_slice(b"CRANOS");
    rsdp[15] = 2; // ACPI 2.0+
    rsdp[16..20].copy_from_slice(&rsdt_off.to_le_bytes());
    rsdp[20..24].copy_from_slice(&36u32.to_le_bytes());
    rsdp[24..32].copy_from_slice(&(xsdt_off as u64).to_le_bytes());

    let mut loader = Vec::new();
    let push_cmd = |dst: &mut Vec<u8>, cmd: [u8; 128]| dst.extend_from_slice(&cmd);
    push_cmd(&mut loader, loader_allocate("etc/acpi/tables", 64, 1));
    push_cmd(&mut loader, loader_allocate("etc/acpi/rsdp", 16, 2));
    // Relocate FACS & DSDT pointers in FADT and recompute FADT checksum.
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", fadt_off + 36, 4));
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", fadt_off + 40, 4));
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", fadt_off + 132, 8));
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", fadt_off + 140, 8));
    push_cmd(&mut loader, loader_add_checksum("etc/acpi/tables", fadt_off + 9, fadt_off, fadt_len));
    // Relocate RSDT entries and recompute RSDT checksum.
    for i in 0..4u32 {
        push_cmd(
            &mut loader,
            loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", rsdt_off + 36 + i * 4, 4),
        );
    }
    push_cmd(&mut loader, loader_add_checksum("etc/acpi/tables", rsdt_off + 9, rsdt_off, rsdt_len));
    // Relocate XSDT entries and recompute XSDT checksum.
    for i in 0..4u32 {
        push_cmd(
            &mut loader,
            loader_add_pointer("etc/acpi/tables", "etc/acpi/tables", xsdt_off + 36 + i * 8, 8),
        );
    }
    push_cmd(&mut loader, loader_add_checksum("etc/acpi/tables", xsdt_off + 9, xsdt_off, xsdt_len));
    // Relocate RSDP -> RSDT & XSDT pointers and compute both RSDP v1 (20 B) and v2 (36 B) checksums.
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/rsdp", "etc/acpi/tables", 16, 4));
    push_cmd(&mut loader, loader_add_pointer("etc/acpi/rsdp", "etc/acpi/tables", 24, 8));
    push_cmd(&mut loader, loader_add_checksum("etc/acpi/rsdp", 8, 0, 20));
    push_cmd(&mut loader, loader_add_checksum("etc/acpi/rsdp", 32, 0, 36));

    GuestAcpiBundle {
        rsdp,
        tables,
        table_loader: loader,
    }
}

/// Builds QEMU `etc/e820` table entries (`20 bytes` each: `addr: u64`, `len: u64`, `kind: u32`)
/// so OVMF discovers low RAM (`< 0xD000_0000`) and high RAM (`>= 4 GiB`) cleanly.
pub fn build_fw_cfg_e820(ram: GuestRamLayout) -> Vec<u8> {
    let mut out = Vec::with_capacity(40);
    let mut push = |addr: u64, len: u64, kind: u32| {
        if len == 0 {
            return;
        }
        out.extend_from_slice(&addr.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
    };
    push(0, ram.low_bytes(), 1); // E820_RAM low
    if ram.has_high_ram() {
        push(HIGH_RAM_GPA_BASE, ram.high_bytes(), 1); // E820_RAM high
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_acpi_bundle_contains_valid_tables_and_loader_relocations() {
        let ram = GuestRamLayout::new(8192 << 20);
        let cfg = GuestAcpiConfig::new(8, ram);
        let bundle = build_guest_acpi(&cfg);
        assert_eq!(bundle.rsdp.len(), 36);
        assert_eq!(&bundle.rsdp[0..8], b"RSD PTR ");
        assert_ne!(u32::from_le_bytes(bundle.rsdp[16..20].try_into().unwrap()), 0);
        assert_ne!(u64::from_le_bytes(bundle.rsdp[24..32].try_into().unwrap()), 0);
        assert_eq!(&bundle.tables[0..4], b"FACS");
        assert!(bundle.tables.windows(4).any(|w| w == b"DSDT"));
        let fadt_pos = bundle.tables.windows(4).position(|w| w == b"FACP").unwrap();
        assert_eq!(bundle.tables[fadt_pos + 108], 0x32);
        assert!(bundle.tables.windows(4).any(|w| w == b"APIC"));
        assert!(bundle.tables.windows(4).any(|w| w == b"MCFG"));
        assert!(bundle.tables.windows(4).any(|w| w == b"HPET"));
        assert!(bundle.tables.windows(4).any(|w| w == b"RSDT"));
        assert!(bundle.tables.windows(4).any(|w| w == b"XSDT"));
        assert_eq!(bundle.table_loader.len() % 128, 0);
        assert!(bundle.table_loader.len() >= 19 * 128);

        let e820 = build_fw_cfg_e820(ram);
        assert_eq!(e820.len(), 40);
        assert_eq!(u64::from_le_bytes(e820[20..28].try_into().unwrap()), HIGH_RAM_GPA_BASE);
        assert_eq!(u64::from_le_bytes(e820[28..36].try_into().unwrap()), 5120 << 20);
    }
}
