use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::kprintln;
use crate::serial::outb;

static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);
static FADT_RESET_SPACE: AtomicU8 = AtomicU8::new(0xFF);
static FADT_RESET_VALUE: AtomicU8 = AtomicU8::new(0);
static FADT_RESET_ADDR: AtomicU64 = AtomicU64::new(0);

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

/// Returns a checksum-verified copy of the firmware ACPI table matching `sig`, if advertised.
pub fn find_table_bytes(sig: &[u8; 4]) -> Option<Vec<u8>> {
    let rsdp = RSDP_PHYS.load(Ordering::Acquire);
    let phys = find_sdt(rsdp, sig)?;
    let hdr = unsafe { core::ptr::read_unaligned(phys as *const SdtHeader) };
    let len = hdr.length as usize;
    if len < core::mem::size_of::<SdtHeader>() || len > (1 << 20) || !verify_checksum(phys, len) {
        return None;
    }
    let slice = unsafe { core::slice::from_raw_parts(phys as *const u8, len) };
    Some(slice.to_vec())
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
        1 if addr <= 0xFFFF => Some((space, addr, value)),        // System I/O port (e.g. SMI_CMD 0xB0 or 0xCF9)
        2 => Some((space, addr, value)),                          // PCI config bus 0
        _ => None,
    }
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
                let cur = crate::nvme::pci_read32(0, dev, func, reg & 0xFC);
                let next = (cur & !(0xFFu32 << shift)) | ((value as u32) << shift);
                crate::nvme::pci_write32(0, dev, func, reg & 0xFC, next);
            }
            _ => return false,
        }
    }
    true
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
    if addr == 0 || len < 36 || len > 4 * 1024 * 1024 {
        return false;
    }
    let slice = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    let mut sum = 0u8;
    for &b in slice {
        sum = sum.wrapping_add(b);
    }
    sum == 0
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
        return format!("ACPI RSDP invalid signature @ {:#x}", rsdp_addr);
    }
    let clean_ascii = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .copied()
            .filter(|&b| (0x20..=0x7E).contains(&b))
            .map(|b| b as char)
            .collect::<String>()
            .trim()
            .into()
    };
    let oem = clean_ascii(&rsdp1.oem_id);
    let mut out = format!(
        "ACPI RSDP rev={} oem='{}' @ {:#x}:\n",
        rsdp1.revision, oem, rsdp_addr
    );
    let mut table_addrs: Vec<u64> = Vec::new();
    let hdr_size = core::mem::size_of::<SdtHeader>();
    if rsdp1.revision >= 2 {
        let rsdp2 = unsafe { core::ptr::read_unaligned(rsdp_addr as *const RsdpV2) };
        let xsdt_addr = rsdp2.xsdt_addr;
        if xsdt_addr != 0 {
            let hdr = unsafe { core::ptr::read_unaligned(xsdt_addr as *const SdtHeader) };
            let hdr_len = hdr.length;
            let csum = verify_checksum(xsdt_addr, hdr_len as usize);
            out.push_str(&format!(
                "  XSDT @ {:#x} len={} csum={}\n",
                xsdt_addr,
                hdr_len,
                if csum { "OK" } else { "BAD" }
            ));
            if (hdr_len as usize) > hdr_size {
                let count = ((hdr_len as usize - hdr_size) / 8).min(64);
                let entries = (xsdt_addr as usize + hdr_size) as *const u64;
                for i in 0..count {
                    let a = unsafe { core::ptr::read_unaligned(entries.add(i)) };
                    if a != 0 {
                        table_addrs.push(a);
                    }
                }
            }
        }
    }
    if table_addrs.is_empty() && rsdp1.rsdt_addr != 0 {
        let rsdt = rsdp1.rsdt_addr as u64;
        let hdr = unsafe { core::ptr::read_unaligned(rsdt as *const SdtHeader) };
        if (hdr.length as usize) > hdr_size {
            let count = ((hdr.length as usize - hdr_size) / 4).min(64);
            let entries = (rsdt as usize + hdr_size) as *const u32;
            for i in 0..count {
                let a = unsafe { core::ptr::read_unaligned(entries.add(i)) } as u64;
                if a != 0 {
                    table_addrs.push(a);
                }
            }
        }
    }
    let mut bad_csum = 0usize;
    for addr in table_addrs.iter().take(32) {
        let h = unsafe { core::ptr::read_unaligned(*addr as *const SdtHeader) };
        let sig = clean_ascii(&h.signature);
        let t_oem = clean_ascii(&h.oem_id);
        let tid = clean_ascii(&h.oem_table_id);
        let ok = verify_checksum(*addr, h.length as usize);
        if !ok {
            bad_csum += 1;
        }
        out.push_str(&format!(
            "  {} rev={} len={:<6} @ {:#x} oem='{}/{}' csum={}\n",
            sig,
            h.revision,
            { h.length },
            addr,
            t_oem,
            tid,
            if ok { "OK" } else { "BAD" }
        ));
    }
    out.push_str(&format!(
        "  Summary: {} tables audited, {} checksum errors\n",
        table_addrs.len(),
        bad_csum
    ));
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
        core::ptr::read_unaligned((madt_addr as usize + core::mem::size_of::<SdtHeader>()) as *const u32)
    } as u64;

    let mut apic_ids = Vec::new();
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
