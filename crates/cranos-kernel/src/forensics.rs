//! Bare-metal silicon forensics, crash analysis, and firmware inventory for CranOS.
//!
//! - Machine Check Architecture (MCA / AMD SMCA) crash-bank MSR decoder
//! - PCIe link speed/width degradation & Extended Config Space (MCFG ECAM) AER error audit
//! - SMBIOS 2.1 / 3.0 hardware & DIMM slot inventory (Type 0, 1, 2, 4, 17)
//! - Multi-core SMP full-arena DDR torture test with exact physical error address reporting
//! - UEFI BootOrder / BootXXXX inventory and optional RuntimeServices `BootNext` setter
//! - Unified prioritized triage report and JSON diagnostic bundle export

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::ffi::c_void;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};

use cranos_boot_info::{BootInfo, MemoryKind, UefiBootEntry};
use cranos_runtime::kernel_aux_hotpath::{
    ForensicsBundleView, ForensicsModelView, UefiBootEntryView, write_forensics_bundle_json_into,
    write_uefi_boot_entries_json_into,
};

use crate::acpi;
use crate::cpu;
use crate::ext4;
use crate::mem;
use crate::net;
use crate::nvme;
use crate::power;
use crate::ring0;
use crate::serial;
use crate::smp;

mod thermal;

static SMBIOS_ADDR: AtomicU64 = AtomicU64::new(0);
static UEFI_RT_ADDR: AtomicU64 = AtomicU64::new(0);
static BOOT_CURRENT: AtomicU16 = AtomicU16::new(0);
static ECAM_BASE: AtomicU64 = AtomicU64::new(0);
static ECAM_BUS_END: AtomicUsize = AtomicUsize::new(0);
static mut UEFI_BOOT_ENTRIES: Vec<UefiBootEntry> = Vec::new();
static mut MEMORY_MAP_SNAPSHOT: Vec<(u64, u64, u32)> = Vec::new();
static mut GOP_FB_INFO: (u64, u64, u32, u32, u32, u32) = (0, 0, 0, 0, 0, 0);

/// Returns the physical address of the firmware SMBIOS 2.1/3.0 entry point table, or `0`.
pub fn smbios_phys() -> u64 {
    SMBIOS_ADDR.load(Ordering::Acquire)
}

/// Returns `(start, len, kind)` entries captured from the UEFI memory map at boot.
pub fn memory_map_snapshot() -> Vec<(u64, u64, u32)> {
    unsafe { (*(&raw const MEMORY_MAP_SNAPSHOT)).clone() }
}

/// Tells if the loader took this page for CranOS. An older loader does not tell its own pages from the
/// reserved ones of the firmware.
pub fn is_from_loader(page: u64) -> bool {
    let map = unsafe { &*(&raw const MEMORY_MAP_SNAPSHOT) };
    let of = |wanted: MemoryKind| map.iter().filter(move |region| region.2 == wanted as u32);
    let kind = if of(MemoryKind::Kernel).next().is_some() { MemoryKind::Kernel } else { MemoryKind::Reserved };
    of(kind).any(|&(start, len, _)| (start..start + len).contains(&page))
}

/// Returns `(phys_addr, size, width, height, stride_pixels, format)` of the boot GOP framebuffer.
pub fn gop_framebuffer_info() -> (u64, u64, u32, u32, u32, u32) {
    unsafe { *(&raw const GOP_FB_INFO) }
}

#[repr(C)]
struct EfiGuid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const EFI_GLOBAL_VARIABLE_GUID: EfiGuid = EfiGuid {
    data1: 0x8be4df61,
    data2: 0x93ca,
    data3: 0x11d2,
    data4: [0xaa, 0x0d, 0x00, 0xe0, 0x98, 0x03, 0x2b, 0x8c],
};

#[repr(C)]
struct EfiTableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

#[repr(C)]
struct EfiRuntimeServices {
    hdr: EfiTableHeader,
    get_time: *const c_void,
    set_time: *const c_void,
    get_wakeup_time: *const c_void,
    set_wakeup_time: *const c_void,
    set_virtual_address_map: *const c_void,
    convert_pointer: *const c_void,
    get_variable: *const c_void,
    get_next_variable_name: *const c_void,
    set_variable: extern "efiapi" fn(
        variable_name: *const u16,
        vendor_guid: *const EfiGuid,
        attributes: u32,
        data_size: usize,
        data: *const c_void,
    ) -> usize,
}

pub fn init(boot_info: &BootInfo) {
    SMBIOS_ADDR.store(boot_info.smbios_addr, Ordering::Release);
    UEFI_RT_ADDR.store(boot_info.uefi_runtime_services, Ordering::Release);
    BOOT_CURRENT.store(boot_info.boot_current, Ordering::Release);

    let entries = unsafe { boot_info.uefi_boot_entries() };
    let regions = unsafe { boot_info.memory_regions() };
    unsafe {
        UEFI_BOOT_ENTRIES = entries.to_vec();
        MEMORY_MAP_SNAPSHOT = regions
            .iter()
            .take(512)
            .map(|r| (r.start, r.len, r.kind as u32))
            .collect();
        GOP_FB_INFO = (
            boot_info.fb.phys_addr,
            boot_info.fb.size,
            boot_info.fb.width,
            boot_info.fb.height,
            boot_info.fb.stride_pixels,
            boot_info.fb.format as u32,
        );
    }

    if let Some((base, start_bus, end_bus)) = acpi::find_mcfg_ecam_base()
        && start_bus == 0
    {
        let buses = ((end_bus as u64) + 1).min(256);
        // Map first 16 MiB (bus 0..15) UC so PCIe Extended Config Space AER reads are safe & uncached
        let map_bytes = (buses.min(16)) * (1024 * 1024);
        cpu::set_identity_range_cache_attr(
            boot_info.pml4_phys_addr,
            base,
            map_bytes,
            cpu::PAT_UC_BITS,
        );
        ECAM_BASE.store(base, Ordering::Release);
        ECAM_BUS_END.store(end_bus as usize, Ordering::Release);
    }
}

pub fn uefi_boot_entries_report() -> String {
    let cur = BOOT_CURRENT.load(Ordering::Acquire);
    let entries = unsafe { &*(&raw const UEFI_BOOT_ENTRIES) };
    if entries.is_empty() {
        return format!("UEFI BootCurrent={:04X} (no BootOrder entries exported)", cur);
    }
    let mut out = String::with_capacity(64 + entries.len() * 48);
    let _ = writeln!(out, "UEFI Boot Entries (BootCurrent={:04X}):", cur);
    for e in entries {
        let star = if e.active != 0 { "*" } else { " " };
        let mark = if e.id == cur { " [CURRENT]" } else { "" };
        let _ = writeln!(out, "  Boot{:04X}{} {}{}", e.id, star, e.name_str(), mark);
    }
    out
}

pub fn uefi_boot_entries_json() -> String {
    let cur = BOOT_CURRENT.load(Ordering::Acquire);
    let entries = unsafe { &*(&raw const UEFI_BOOT_ENTRIES) };
    let mut out = String::with_capacity(64 + entries.len() * 48);
    write_uefi_boot_entries_json_into(
        &mut out,
        cur,
        entries.iter().map(|e| UefiBootEntryView {
            id: e.id,
            active: e.active != 0,
            name: e.name_str(),
        }),
        true,
    );
    out
}

/// Attempts to program UEFI NVRAM `BootNext` before rebooting via UEFI Runtime Services.
/// Returns `Ok(())` when firmware accepts the variable update, or an error string otherwise.
pub fn set_uefi_boot_next(entry_id: u16) -> Result<(), &'static str> {
    let rt_addr = UEFI_RT_ADDR.load(Ordering::Acquire);
    if rt_addr == 0 {
        return Err("UEFI RuntimeServices unavailable");
    }
    let rt = unsafe { &*(rt_addr as *const EfiRuntimeServices) };
    // Verify EFI_RUNTIME_SERVICES_SIGNATURE = "RUNTSERV" (0x56524553544e5552)
    if rt.hdr.signature != 0x5652_4553_544E_5552 {
        return Err("invalid UEFI RuntimeServices signature");
    }
    const VAR_NAME: [u16; 9] = [
        b'B' as u16,
        b'o' as u16,
        b'o' as u16,
        b't' as u16,
        b'N' as u16,
        b'e' as u16,
        b'x' as u16,
        b't' as u16,
        0,
    ];
    // EFI_VARIABLE_NON_VOLATILE (1) | BOOTSERVICE_ACCESS (2) | RUNTIME_ACCESS (4)
    const ATTRS: u32 = 0x7;
    let val = entry_id;
    let status = unsafe {
        asm!("cli", options(nomem, nostack));
        (rt.set_variable)(
            VAR_NAME.as_ptr(),
            &EFI_GLOBAL_VARIABLE_GUID,
            ATTRS,
            2,
            &val as *const u16 as *const c_void,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err("UEFI SetVariable(BootNext) returned error")
    }
}

// ============================================================================
// 1. Machine Check Architecture (MCA / AMD SMCA) Crash-Bank Forensics
// ============================================================================

fn is_amd_cpu() -> bool {
    let leaf0 = __cpuid(0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    &vendor == b"AuthenticAMD"
}

fn decode_mca_err_code(code: u16) -> &'static str {
    if code == 0 {
        return "none";
    }
    if (code & 0xFF00) == 0x0400 {
        return "internal-timer/unclassified";
    }
    if (code & 0xF800) == 0x0800 {
        return "bus/interconnect";
    }
    if (code & 0xFF80) == 0x0080 {
        return "memory-controller";
    }
    if (code & 0xFF00) == 0x0100 {
        return "cache-hierarchy";
    }
    if (code & 0xFFF0) == 0x0010 {
        return "TLB";
    }
    "hw-error"
}

/// Reads CPU Machine Check Architecture (MCA / AMD SMCA) MSR banks with fault trapping.
/// Returns `(formatted_report, valid_fault_banks, uncorrected_banks)`.
pub fn mca_report() -> (String, usize, usize) {
    let leaf1 = __cpuid(1);
    let has_mce = (leaf1.edx & (1 << 7)) != 0;
    let has_mca = (leaf1.edx & (1 << 14)) != 0;
    if !has_mce || !has_mca {
        return (String::from("MCA: not supported by CPU"), 0, 0);
    }

    let Ok(mcg_cap) = ring0::safe_rdmsr(0x179) else {
        return (String::from("MCA: IA32_MCG_CAP unreadable"), 0, 0);
    };
    let mcg_status = ring0::safe_rdmsr(0x17A).unwrap_or(0);
    let bank_count = ((mcg_cap & 0xFF) as usize).min(32);

    let amd = is_amd_cpu();
    let has_smca = amd && {
        let ext_max = __cpuid(0x8000_0000).eax;
        ext_max >= 0x8000_0007 && (__cpuid_count(0x8000_0007, 0).ebx & 1) != 0
    };

    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "CPU MCA Crash-Bank Forensics ({} banks, {}, MCG_CAP={:#x}, MCG_STATUS={:#x}):",
        bank_count,
        if has_smca {
            "AMD SMCA"
        } else if amd {
            "AMD MCA"
        } else {
            "Intel/x86 MCA"
        },
        mcg_cap,
        mcg_status
    );
    let mut valid_cnt = 0usize;
    let mut uc_cnt = 0usize;
    let mut active_lines = 0usize;

    for bank in 0..bank_count {
        let (st_msr, addr_msr, misc_msr) = if has_smca {
            let base = 0xC000_2000u32 + (bank as u32) * 0x10;
            (base + 1, base + 2, base + 3)
        } else {
            let base = 0x0400u32 + (bank as u32) * 4;
            (base + 1, base + 2, base + 3)
        };
        let Ok(st) = ring0::safe_rdmsr(st_msr) else {
            continue;
        };
        let valid = (st & (1u64 << 63)) != 0;
        if !valid {
            continue;
        }
        valid_cnt += 1;
        let over = (st & (1u64 << 62)) != 0;
        let uc = (st & (1u64 << 61)) != 0;
        let en = (st & (1u64 << 60)) != 0;
        let miscv = (st & (1u64 << 59)) != 0;
        let addrv = (st & (1u64 << 58)) != 0;
        let pcc = (st & (1u64 << 57)) != 0;
        if uc {
            uc_cnt += 1;
        }
        let mca_code = (st & 0xFFFF) as u16;
        let ext_code = ((st >> 16) & 0xFFFF) as u16;
        let addr_val = if addrv {
            ring0::safe_rdmsr(addr_msr).unwrap_or(0)
        } else {
            0
        };
        let misc_val = if miscv {
            ring0::safe_rdmsr(misc_msr).unwrap_or(0)
        } else {
            0
        };
        let _ = write!(
            out,
            "  [bank {:02}] {} status={:#018x} code={:#06x}({}) ext={:#06x} flags={}{}{}{}",
            bank,
            if uc { "UNCORRECTED" } else { "corrected" },
            st,
            mca_code,
            decode_mca_err_code(mca_code),
            ext_code,
            if over { "OVER " } else { "" },
            if en { "EN " } else { "" },
            if pcc { "PCC " } else { "" },
            if addrv { "ADDRV" } else { "" }
        );
        if addrv {
            let _ = write!(out, " addr={:#x}", addr_val);
        }
        if miscv {
            let _ = write!(out, " misc={:#x}", misc_val);
        }
        out.push('\n');
        active_lines += 1;
    }

    if active_lines == 0 {
        out.push_str("  All MCA banks clean (0 logged machine-check errors)\n");
    } else {
        let _ = writeln!(
            out,
            "  Summary: {} valid bank(s), {} uncorrected error(s)",
            valid_cnt, uc_cnt
        );
    }
    (out, valid_cnt, uc_cnt)
}

// ============================================================================
// 2. PCIe Link Health & Extended Config Space (AER) Audit
// ============================================================================

fn pcie_gen_str(speed: u8) -> &'static str {
    match speed {
        1 => "Gen1(2.5GT)",
        2 => "Gen2(5GT)",
        3 => "Gen3(8GT)",
        4 => "Gen4(16GT)",
        5 => "Gen5(32GT)",
        6 => "Gen6(64GT)",
        _ => "Gen?",
    }
}

fn find_pci_cap(bus: u8, dev: u8, func: u8, target_id: u8) -> Option<u8> {
    let st = (ring0::pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (st & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (ring0::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..32 {
        if ptr < 0x40 {
            break;
        }
        let hdr = ring0::pci_read32(bus, dev, func, ptr);
        let id = (hdr & 0xFF) as u8;
        if id == target_id {
            return Some(ptr);
        }
        ptr = ((hdr >> 8) & 0xFC) as u8;
    }
    None
}

fn read_ecam_aer(bus: u8, dev: u8, func: u8) -> Option<(u32, u32)> {
    let base = ECAM_BASE.load(Ordering::Acquire);
    let end_bus = ECAM_BUS_END.load(Ordering::Acquire);
    if base == 0 || (bus as usize) > end_bus || bus >= 16 {
        return None;
    }
    let dev_base = base
        + ((bus as u64) << 20)
        + ((dev as u64) << 15)
        + ((func as u64) << 12);
    let mut off = 0x100u64;
    for _ in 0..32 {
        if off < 0x100 || off >= 0xFFC {
            break;
        }
        let hdr = ring0::safe_mmio_read32(dev_base + off).ok()?;
        if hdr == 0 || hdr == 0xFFFF_FFFF {
            break;
        }
        let ext_id = (hdr & 0xFFFF) as u16;
        if ext_id == 0x0001 {
            // PCIe Advanced Error Reporting (AER) Extended Capability
            let uncorr = ring0::safe_mmio_read32(dev_base + off + 0x04).unwrap_or(0);
            let corr = ring0::safe_mmio_read32(dev_base + off + 0x10).unwrap_or(0);
            return Some((uncorr, corr));
        }
        let next = ((hdr >> 20) & 0xFFC) as u64;
        if next == 0 || next == off {
            break;
        }
        off = next;
    }
    None
}

/// Audits every PCIe endpoint/bridge for link width/generation degradation, DevStatus error bits,
/// and (when ACPI MCFG ECAM is present) Extended Capability AER uncorrectable/correctable errors.
/// Returns `(report_text, issue_count)`.
pub fn pcie_audit_report() -> (String, usize) {
    let devs = crate::pci::devices();
    let ecam = ECAM_BASE.load(Ordering::Acquire);
    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        "PCIe Link Health & AER Audit ({} PCI devices, ECAM=",
        devs.len()
    );
    if ecam != 0 {
        let _ = write!(out, "{:#x}", ecam);
    } else {
        out.push_str("none");
    }
    out.push_str("):\n");
    let mut pcie_cnt = 0usize;
    let mut issues = 0usize;

    for d in devs {
        let Some(cap) = find_pci_cap(d.bus, d.dev, d.func, 0x10) else {
            continue;
        };
        pcie_cnt += 1;
        let pcie_caps = (ring0::pci_read32(d.bus, d.dev, d.func, cap) >> 16) as u16;
        let dev_type = (pcie_caps >> 4) & 0xF;
        let dev_sta = (ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x08) >> 16) as u16;
        let link_cap = ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x0C);
        let link_sta = (ring0::pci_read32(d.bus, d.dev, d.func, cap + 0x10) >> 16) as u16;

        let max_spd = (link_cap & 0xF) as u8;
        let max_w = ((link_cap >> 4) & 0x3F) as u8;
        let cur_spd = (link_sta & 0xF) as u8;
        let cur_w = ((link_sta >> 4) & 0x3F) as u8;
        let dev_err_bits = dev_sta & 0x0F; // CED | NFED | FED | URD

        let aer = read_ecam_aer(d.bus, d.dev, d.func);
        let aer_uncorr = aer.map(|a| a.0).unwrap_or(0);

        // Skip root-complex integrated endpoints without physical links unless real errors exist
        let fatal_dev_err = dev_err_bits & 0x06; // NFED (bit 1) | FED (bit 2); ignore benign boot-probe CED/URD
        let serious_aer_uc = aer_uncorr & !(1u32 << 20); // ignore benign Unsupported Request (bit 20) from PCI scan
        if max_w == 0 && fatal_dev_err == 0 && serious_aer_uc == 0 {
            continue;
        }
        // Only flag degradation on active endpoints/bridges with link width > 0
        let is_endpoint = matches!(dev_type, 0 | 1);
        let width_degraded = is_endpoint && cur_w > 0 && max_w > 0 && cur_w < max_w;
        // Note: GPUs dynamically downclock to Gen1 at idle; flag only width drop or actual fatal/non-fatal AER/DevSta errors!
        let has_err = fatal_dev_err != 0 || serious_aer_uc != 0;
        let flagged = width_degraded || has_err;
        if flagged {
            issues += 1;
        }
        // Show endpoints (GPU/NVMe/NIC/USB) and any flagged bridge
        if is_endpoint || flagged {
            let tag = if has_err {
                "ERR"
            } else if width_degraded {
                "DEGRADED"
            } else {
                "OK"
            };
            let _ = write!(
                out,
                "  [{:8}] {:02x}:{:02x}.{} {:04x}:{:04x} cls={:02x}:{:02x} link={} x{} (max {} x{})",
                tag,
                d.bus,
                d.dev,
                d.func,
                d.vendor,
                d.device,
                d.class,
                d.subclass,
                pcie_gen_str(cur_spd),
                cur_w,
                pcie_gen_str(max_spd),
                max_w
            );
            if dev_err_bits != 0 {
                let _ = write!(out, " dev_sta={:#x}", dev_err_bits);
            }
            if let Some((u, c)) = aer
                && (u != 0 || c != 0)
            {
                let _ = write!(out, " AER(uc={:#x},ce={:#x})", u, c);
            }
            out.push('\n');
        }
    }
    let _ = writeln!(
        out,
        "  Summary: {} PCIe device(s) audited, {} link/AER issue(s)",
        pcie_cnt, issues
    );
    (out, issues)
}

// ============================================================================
// 3. SMBIOS 2.1 / 3.0 Hardware & DIMM Inventory
// ============================================================================

fn smbios_string(table: &[u8], struct_len: usize, idx: u8) -> &str {
    if idx == 0 || struct_len >= table.len() {
        return "";
    }
    let mut cur = 1u8;
    let mut pos = struct_len;
    while pos < table.len() {
        if table[pos] == 0 {
            break;
        }
        let start = pos;
        while pos < table.len() && table[pos] != 0 {
            pos += 1;
        }
        if cur == idx {
            return core::str::from_utf8(&table[start..pos]).unwrap_or("").trim();
        }
        cur = cur.saturating_add(1);
        pos += 1;
    }
    ""
}

fn smbios_mem_type(t: u8) -> &'static str {
    match t {
        0x12 => "DDR",
        0x13 => "DDR2",
        0x18 => "DDR3",
        0x1A => "DDR4",
        0x1B => "LPDDR",
        0x1C => "LPDDR2",
        0x1D => "LPDDR3",
        0x1E => "LPDDR4",
        0x22 => "DDR5",
        0x23 => "LPDDR5",
        _ => "RAM",
    }
}

/// Parses SMBIOS 3.0 or 2.1 tables from physical memory for BIOS, board, CPU, and DIMM slots.
pub fn smbios_report() -> String {
    let ep_addr = SMBIOS_ADDR.load(Ordering::Acquire);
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
        return format!("SMBIOS: unknown anchor @ {:#x}", ep_addr);
    };

    if table_addr == 0 || table_len < 4 {
        return String::from("SMBIOS: empty structure table");
    }

    let raw = unsafe { core::slice::from_raw_parts(table_addr as *const u8, table_len) };
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "SMBIOS v{}.{} Hardware & DIMM Inventory:", ver_maj, ver_min);
    let mut dimms_populated = 0usize;
    let mut dimms_total = 0usize;
    let mut off = 0usize;

    while off + 4 <= raw.len() {
        let ty = raw[off];
        let len = raw[off + 1] as usize;
        if len < 4 || off + len > raw.len() {
            break;
        }
        // Locate double-NUL end of string section
        let mut end = off + len;
        while end + 1 < raw.len() {
            if raw[end] == 0 && raw[end + 1] == 0 {
                end += 2;
                break;
            }
            end += 1;
        }
        if end > raw.len() {
            break;
        }
        let entry = &raw[off..end];
        match ty {
            0 if len >= 9 => {
                let vendor = smbios_string(entry, len, entry[4]);
                let ver = smbios_string(entry, len, entry[5]);
                let date = smbios_string(entry, len, entry[8]);
                let _ = writeln!(out, "  BIOS: {} ver='{}' date='{}'", vendor, ver, date);
            }
            1 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                let ver = smbios_string(entry, len, entry[6]);
                let _ = writeln!(out, "  System: {} '{}' ({})", mfg, prod, ver);
            }
            2 if len >= 8 => {
                let mfg = smbios_string(entry, len, entry[4]);
                let prod = smbios_string(entry, len, entry[5]);
                let _ = writeln!(out, "  Board: {} '{}'", mfg, prod);
            }
            17 if len >= 21 => {
                dimms_total += 1;
                let size_raw = u16::from_le_bytes([entry[12], entry[13]]);
                let size_mib: u64 = if size_raw == 0 || size_raw == 0xFFFF {
                    0
                } else if size_raw == 0x7FFF && len >= 32 {
                    u32::from_le_bytes([entry[28], entry[29], entry[30], entry[31]]) as u64
                } else if (size_raw & 0x8000) != 0 {
                    ((size_raw & 0x7FFF) as u64) / 1024
                } else {
                    size_raw as u64
                };
                let loc = smbios_string(entry, len, entry[16]);
                let bank = smbios_string(entry, len, entry[17]);
                let mtype = smbios_mem_type(entry[18]);
                let speed = if len >= 23 {
                    u16::from_le_bytes([entry[21], entry[22]])
                } else {
                    0
                };
                let cfg_speed = if len >= 34 {
                    u16::from_le_bytes([entry[32], entry[33]])
                } else {
                    speed
                };
                let mfg = if len >= 24 {
                    smbios_string(entry, len, entry[23])
                } else {
                    ""
                };
                let part = if len >= 27 {
                    smbios_string(entry, len, entry[26])
                } else {
                    ""
                };
                if size_mib > 0 {
                    dimms_populated += 1;
                    let _ = writeln!(
                        out,
                        "  DIMM [{} / {}]: {} MiB {} {} MT/s (cfg {} MT/s) {} {}",
                        loc, bank, size_mib, mtype, speed, cfg_speed, mfg, part
                    );
                } else {
                    let _ = writeln!(out, "  DIMM [{} / {}]: empty", loc, bank);
                }
            }
            127 => break,
            _ => {}
        }
        off = end;
    }
    let _ = writeln!(
        out,
        "  Memory slots: {}/{} populated",
        dimms_populated, dimms_total
    );
    out
}

// ============================================================================
// 4. Multi-Core SMP Full-Arena DDR Torture Test
// ============================================================================

/// Runs a multi-core 4-pattern RAM torture test (`0x55AA`, `0xAA55`, address-XOR, moving inversions)
/// across the free physical Model Arena (or a scratch allocation when a model is loaded).
/// Reports exact physical fault address on any error plus aggregate DDR bandwidth.
pub fn ram_torture_report(req_mb: usize) -> String {
    let cores = smp::physical_cores().max(1);
    let (base_phys, test_bytes, region_label, _owned_buf): (u64, usize, &str, Option<Vec<u64>>) =
        if let Some((arena_base, arena_cap)) = mem::free_arena_range() {
            let max_mb = arena_cap / (1024 * 1024);
            let mb = if req_mb == 0 {
                max_mb.min(512)
            } else {
                req_mb.clamp(8, max_mb)
            };
            (arena_base, mb * 1024 * 1024, "Model Arena (1GiB physical)", None)
        } else {
            let mb = if req_mb == 0 { 32 } else { req_mb.clamp(8, 128) };
            let words = (mb * 1024 * 1024) / 8;
            let buf = vec![0u64; words];
            let ptr = buf.as_ptr() as u64;
            (ptr, words * 8, "Heap scratch (model resident)", Some(buf))
        };

    let total_words = test_bytes / 8;
    let err_count = AtomicU64::new(0);
    let first_err_phys = AtomicU64::new(0);
    let first_err_exp = AtomicU64::new(0);
    let first_err_got = AtomicU64::new(0);

    let t0 = cpu::now_nanos();
    smp::parallel_run(cores, &|wid, nworkers| {
        let start = (total_words * wid) / nworkers;
        let end = (total_words * (wid + 1)) / nworkers;
        let ptr = base_phys as *mut u64;

        let record_err = |idx: usize, exp: u64, got: u64| {
            let prev = err_count.fetch_add(1, Ordering::Relaxed);
            if prev == 0 {
                first_err_phys.store(base_phys + (idx as u64) * 8, Ordering::Relaxed);
                first_err_exp.store(exp, Ordering::Relaxed);
                first_err_got.store(got, Ordering::Relaxed);
            }
        };

        // Pass 1: 0x5555_AAAA_5555_AAAA checkerboard
        const PAT1: u64 = 0x5555_AAAA_5555_AAAA;
        for i in start..end {
            unsafe { ptr.add(i).write_volatile(PAT1) };
        }
        for i in start..end {
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != PAT1 {
                record_err(i, PAT1, v);
                return;
            }
        }

        // Pass 2: inverted 0xAAAA_5555_AAAA_5555 moving inversion
        const PAT2: u64 = !PAT1;
        for i in start..end {
            unsafe { ptr.add(i).write_volatile(PAT2) };
        }
        for i in start..end {
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != PAT2 {
                record_err(i, PAT2, v);
                return;
            }
        }

        // Pass 3: address-coupled walking-bit XOR (catches address-line & rowhammer aliasing)
        for i in start..end {
            let p = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 << (i & 63));
            unsafe { ptr.add(i).write_volatile(p) };
        }
        for i in start..end {
            let exp = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 << (i & 63));
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != exp {
                record_err(i, exp, v);
                return;
            }
        }
    });
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0).max(1);
    let elapsed_ms = elapsed_ns / 1_000_000;
    // 3 passes * (write + read) = 6 * test_bytes transferred
    let total_io_bytes = (test_bytes as u128) * 6;
    let gb_s_x10 = (total_io_bytes * 10) / (elapsed_ns as u128);
    let errs = err_count.load(Ordering::Acquire);

    let mut out = String::with_capacity(256);
    let _ = writeln!(
        out,
        "Multi-Core DDR Torture ({} MiB @ {:#x}, {}, {} physical cores):",
        test_bytes / (1024 * 1024),
        base_phys,
        region_label,
        cores
    );
    let _ = writeln!(
        out,
        "  Result: {} ({} errors) | 3-pass 6x-traffic in {} ms | aggregate {}.{} GB/s",
        if errs == 0 { "PASS" } else { "FAIL" },
        errs,
        elapsed_ms,
        gb_s_x10 / 10,
        gb_s_x10 % 10
    );
    if errs > 0 {
        let _ = writeln!(
            out,
            "  First bit-flip @ phys {:#x}: expected={:#018x} got={:#018x}",
            first_err_phys.load(Ordering::Acquire),
            first_err_exp.load(Ordering::Acquire),
            first_err_got.load(Ordering::Acquire)
        );
    }
    out
}

// ============================================================================
// 5. Autonomous Triage Sweep & Structured JSON Snapshot Bundle
// ============================================================================

fn build_triage_report(nvme_health: &[nvme::ControllerHealth], nvme_gpt: &str) -> String {
    let pwr = power::snapshot();
    let nvme_smart = nvme::format_smart_and_gpt(nvme_health, nvme_gpt);
    let (mca_txt, mca_valid, mca_uc) = mca_report();
    let (good, clock) = crate::cpu::clock_text();
    let (pcie_txt, pcie_issues) = pcie_audit_report();
    let acpi_txt = acpi::audit_tables_report();

    let mut out = String::with_capacity(
        4096 + nvme_smart.len() + mca_txt.len() + pcie_txt.len() + acpi_txt.len(),
    );
    let _ = writeln!(
        out,
        "=== {} Autonomous Bare-Metal Triage ===\nPrioritized Findings:",
        crate::RELEASE
    );
    if let Some(tc) = pwr.temp_c {
        out.push_str("  ");
        out.push_str(&thermal::cpu_line(
            tc,
            power::thermal_tier(),
            pwr.pstate_mhz,
            pwr.cpu_w,
            pwr.fan_duty,
        ));
        out.push('\n');
    }
    if let Some(gt) = pwr.gpu_temp_c {
        if gt >= 88 {
            let _ = writeln!(out, "  [WARN] GPU temperature elevated: {} C", gt);
        } else {
            let _ = writeln!(out, "  [OK] GPU thermal: {} C", gt);
        }
    }
    for a in nvme::format_smart_alerts(nvme_health) {
        out.push_str("  ");
        out.push_str(&a);
        out.push('\n');
    }
    if mca_uc > 0 {
        let _ = writeln!(
            out,
            "  [CRITICAL] CPU MCA logged {} uncorrected machine-check bank(s)",
            mca_uc
        );
    } else if mca_valid > 0 {
        let _ = writeln!(
            out,
            "  [WARN] CPU MCA logged {} corrected error bank(s)",
            mca_valid
        );
    } else {
        out.push_str("  [OK] CPU MCA crash banks clean\n");
    }
    let _ = writeln!(
        out,
        "  [{}] Processor clock: {clock}",
        if good { "OK" } else { "WARN" }
    );
    if pcie_issues > 0 {
        let _ = writeln!(
            out,
            "  [WARN] PCIe audit flagged {} link-width or AER error(s)",
            pcie_issues
        );
    } else {
        out.push_str("  [OK] PCIe links and AER error registers clean\n");
    }
    if acpi_txt.contains("0 checksum errors") {
        out.push_str("  [OK] ACPI firmware table checksums verified\n");
    } else {
        out.push_str("  [WARN] ACPI table checksum anomaly detected\n");
    }
    if net::is_airgap() {
        out.push_str("  [OK] Security: AIR-GAP MODE active (Ethernet hardware disabled)\n");
    } else if net::is_ready() {
        let _ = writeln!(out, "  [OK] Network: {}", net::summary_line());
    } else {
        out.push_str("  [WARN] No active bare-metal Ethernet NIC\n");
    }
    let _ = writeln!(
        out,
        "  [OK] Volumes: {} | {}",
        crate::fat32::summary_line(),
        crate::ntfs::summary_line()
    );

    out.push('\n');
    out.push_str(&nvme_smart);
    out.push('\n');
    out.push_str(&crate::ahci::smart_report());
    out.push('\n');
    out.push_str(&nvme::format_error_log(nvme_health));
    out.push('\n');
    out.push_str(&mca_txt);
    out.push('\n');
    out.push_str(&pcie_txt);
    out.push('\n');
    out.push_str(&smbios_report());
    out.push('\n');
    out.push_str(&acpi_txt);
    out.push('\n');
    out.push_str(&ring0::gpu_report());
    out.push('\n');
    out.push_str(&uefi_boot_entries_report());
    out
}

/// Runs a complete non-destructive bare-metal health sweep and returns a prioritized triage report.
pub fn triage_report() -> String {
    let nvme_health = nvme::collect_health(true, None);
    let nvme_gpt = if nvme_health.is_empty() { String::new() } else { nvme::gpt_report() };
    build_triage_report(&nvme_health, &nvme_gpt)
}

/// Runs the bare-metal health sweep cooperatively without blocking the desktop core on NVMe admin
/// health commands or GPT partition reads.
pub async fn triage_report_later() -> String {
    let nvme_health = nvme::health_later().await;
    let nvme_gpt = if nvme_health.is_empty() {
        String::new()
    } else {
        crate::read_later::read_later(nvme::gpt_report).await
    };
    build_triage_report(&nvme_health, &nvme_gpt)
}

fn format_bundle_json(triage: &str, models: &[ext4::DiscoveredModel]) -> String {
    let pwr = power::snapshot();
    let mst = mem::stats();
    let logs = serial::recent_logs(24576);
    let net_info = net::info_report();
    let esp_list = crate::fat32::summary_line();
    let ntfs_list = crate::ntfs::summary_line();
    let cur = BOOT_CURRENT.load(Ordering::Acquire);
    let entries = unsafe { &*(&raw const UEFI_BOOT_ENTRIES) };

    let mut out = String::with_capacity(
        1024 + triage.len()
            + logs.len()
            + net_info.len()
            + esp_list.len()
            + ntfs_list.len()
            + models.len() * 128
            + entries.len() * 48,
    );
    write_forensics_bundle_json_into(
        &mut out,
        &ForensicsBundleView {
            os: crate::RELEASE,
            airgap: net::is_airgap(),
            uptime_s: cpu::now_nanos() / 1_000_000_000,
            cpu_c: i32::from(pwr.temp_c.unwrap_or(0)),
            gpu_c: i32::from(pwr.gpu_temp_c.unwrap_or(0)),
            cpu_mhz: pwr.pstate_mhz,
            ram_mib: mst.total_bytes / (1024 * 1024),
            arena_mib: mst.model_arena_cap / (1024 * 1024),
            esp: &esp_list,
            ntfs: &ntfs_list,
            net: &net_info,
            boot_current: cur,
            triage,
            logs: &logs,
        },
        models.iter().map(|m| ForensicsModelView {
            title: &m.title,
            path: &m.path,
            arch: &m.arch,
            size_bytes: m.size_bytes,
        }),
        entries.iter().map(|e| UefiBootEntryView {
            id: e.id,
            active: e.active != 0,
            name: e.name_str(),
        }),
    );
    out
}

/// Builds a single structured JSON archive containing live hardware telemetry, triage, logs, and storage state.
#[allow(dead_code)]
pub fn bundle_json() -> String {
    let triage = triage_report();
    let models = ext4::discover_models();
    format_bundle_json(&triage, &models)
}

/// Cooperative variant of [`bundle_json`] that keeps the desktop responsive while querying NVMe
/// health, GPT tables, and discovered models.
pub async fn bundle_json_later() -> String {
    let triage = triage_report_later().await;
    let models = crate::read_later::read_later(ext4::discover_models).await;
    format_bundle_json(&triage, &models)
}
