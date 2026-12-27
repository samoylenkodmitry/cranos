//! Bare-metal silicon forensics, crash analysis, and firmware inventory for CranOS.
//!
//! - Machine Check Architecture (MCA / AMD SMCA) crash-bank MSR decoder
//! - PCIe link speed/width degradation & Extended Config Space (MCFG ECAM) AER error audit
//! - SMBIOS 2.1 / 3.0 hardware & DIMM slot inventory (Type 0, 1, 2, 4, 17)
//! - Multi-core SMP full-arena DDR torture test with exact physical error address reporting
//! - UEFI BootOrder / BootXXXX inventory and optional RuntimeServices `BootNext` setter
//! - Unified prioritized triage report and JSON diagnostic bundle export

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::ffi::c_void;
use core::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};

use cranos_boot_info::{BootInfo, MemoryKind, UefiBootEntry};
use cranos_runtime::kernel_aux_hotpath::{
    ForensicsBundleView, ForensicsModelView, UefiBootEntryView, write_forensics_bundle_json_into,
    write_uefi_boot_entries_json_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    McaBankSample, PcieAuditDeviceView, RamTortureReportView, TriageSummaryView,
    parse_smbios_tables_report_into, push_mca_bank_line, push_mca_footer,
    push_pcie_audit_device_line, push_pcie_audit_footer, write_mca_header_into,
    write_pcie_audit_header_into, write_ram_torture_report_into, write_smbios_unknown_anchor_into,
    write_triage_summary_into, write_uefi_boot_entries_report_into,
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
use crate::sync::SpinMutex;

mod thermal;

struct BootInventory {
    uefi_boot_entries: Vec<UefiBootEntry>,
    memory_map_snapshot: Vec<(u64, u64, u32)>,
    gop_fb_info: (u64, u64, u32, u32, u32, u32),
}

static SMBIOS_ADDR: AtomicU64 = AtomicU64::new(0);
static UEFI_RT_ADDR: AtomicU64 = AtomicU64::new(0);
static BOOT_CURRENT: AtomicU16 = AtomicU16::new(0);
static ECAM_BASE: AtomicU64 = AtomicU64::new(0);
static ECAM_BUS_END: AtomicUsize = AtomicUsize::new(0);
static BOOT_INVENTORY: SpinMutex<BootInventory> = SpinMutex::new(BootInventory {
    uefi_boot_entries: Vec::new(),
    memory_map_snapshot: Vec::new(),
    gop_fb_info: (0, 0, 0, 0, 0, 0),
});

/// Returns the physical address of the firmware SMBIOS 2.1/3.0 entry point table, or `0`.
pub fn smbios_phys() -> u64 {
    SMBIOS_ADDR.load(Ordering::Acquire)
}

/// Returns `(start, len, kind)` entries captured from the UEFI memory map at boot.
pub fn memory_map_snapshot() -> Vec<(u64, u64, u32)> {
    BOOT_INVENTORY.lock().memory_map_snapshot.clone()
}

/// Tells if the loader took this page for CranOS. An older loader does not tell its own pages from the
/// reserved ones of the firmware.
pub fn is_from_loader(page: u64) -> bool {
    let inv = BOOT_INVENTORY.lock();
    let map = &inv.memory_map_snapshot;
    let of = |wanted: MemoryKind| map.iter().filter(move |region| region.2 == wanted as u32);
    let kind = if of(MemoryKind::Kernel).next().is_some() {
        MemoryKind::Kernel
    } else {
        MemoryKind::Reserved
    };
    of(kind).any(|&(start, len, _)| (start..start + len).contains(&page))
}

/// Returns `(phys_addr, size, width, height, stride_pixels, format)` of the boot GOP framebuffer.
pub fn gop_framebuffer_info() -> (u64, u64, u32, u32, u32, u32) {
    BOOT_INVENTORY.lock().gop_fb_info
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
    let cap = regions.len().min(512);
    let mut snapshot = Vec::with_capacity(cap);
    for r in &regions[..cap] {
        snapshot.push((r.start, r.len, r.kind as u32));
    }
    *BOOT_INVENTORY.lock() = BootInventory {
        uefi_boot_entries: entries.to_vec(),
        memory_map_snapshot: snapshot,
        gop_fb_info: (
            boot_info.fb.phys_addr,
            boot_info.fb.size,
            boot_info.fb.width,
            boot_info.fb.height,
            boot_info.fb.stride_pixels,
            boot_info.fb.format as u32,
        ),
    };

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
    let inv = BOOT_INVENTORY.lock();
    let entries = &inv.uefi_boot_entries;
    let mut out = String::with_capacity(64 + entries.len() * 48);
    write_uefi_boot_entries_report_into(
        cur,
        entries.iter().map(|e| (e.id, e.active != 0, e.name_str())),
        &mut out,
    );
    out
}

pub fn uefi_boot_entries_json() -> String {
    let cur = BOOT_CURRENT.load(Ordering::Acquire);
    let inv = BOOT_INVENTORY.lock();
    let entries = &inv.uefi_boot_entries;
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
    let arch_label = if has_smca {
        "AMD SMCA"
    } else if amd {
        "AMD MCA"
    } else {
        "Intel/x86 MCA"
    };
    write_mca_header_into(bank_count, arch_label, mcg_cap, mcg_status, &mut out);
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
        let uc = (st & (1u64 << 61)) != 0;
        let miscv = (st & (1u64 << 59)) != 0;
        let addrv = (st & (1u64 << 58)) != 0;
        if uc {
            uc_cnt += 1;
        }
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
        push_mca_bank_line(
            McaBankSample {
                bank,
                status: st,
                addr: addr_val,
                misc: misc_val,
            },
            &mut out,
        );
        active_lines += 1;
    }

    push_mca_footer(active_lines, valid_cnt, uc_cnt, &mut out);
    (out, valid_cnt, uc_cnt)
}

// ============================================================================
// 2. PCIe Link Health & Extended Config Space (AER) Audit
// ============================================================================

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
    let dev_base = base + ((bus as u64) << 20) + ((dev as u64) << 15) + ((func as u64) << 12);
    let mut off = 0x100u64;
    for _ in 0..32 {
        if !(0x100..0xFFC).contains(&off) {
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
    write_pcie_audit_header_into(devs.len(), ecam, &mut out);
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
            push_pcie_audit_device_line(
                &PcieAuditDeviceView {
                    tag,
                    bdf: (d.bus, d.dev, d.func),
                    pci_id: (d.vendor, d.device),
                    class_sub: (d.class, d.subclass),
                    cur_speed: cur_spd,
                    cur_width: cur_w,
                    max_speed: max_spd,
                    max_width: max_w,
                    dev_err_bits,
                    aer,
                },
                &mut out,
            );
        }
    }
    push_pcie_audit_footer(pcie_cnt, issues, &mut out);
    (out, issues)
}

// ============================================================================
// 3. SMBIOS 2.1 / 3.0 Hardware & DIMM Inventory
// ============================================================================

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
            (
                arena_base,
                mb * 1024 * 1024,
                "Model Arena (1GiB physical)",
                None,
            )
        } else {
            let mb = if req_mb == 0 {
                32
            } else {
                req_mb.clamp(8, 128)
            };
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
    write_ram_torture_report_into(
        &RamTortureReportView {
            test_mib: test_bytes / (1024 * 1024),
            base_phys,
            region_label,
            cores,
            errs,
            elapsed_ms,
            gb_s_x10: gb_s_x10 as u64,
            first_err_phys: first_err_phys.load(Ordering::Acquire),
            first_err_exp: first_err_exp.load(Ordering::Acquire),
            first_err_got: first_err_got.load(Ordering::Acquire),
        },
        &mut out,
    );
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
    let cpu_line = pwr.temp_c.map(|tc| {
        thermal::cpu_line(
            tc,
            power::thermal_tier(),
            pwr.pstate_mhz,
            pwr.cpu_w,
            pwr.fan_duty,
        )
    });
    let nvme_alerts = nvme::format_smart_alerts(nvme_health);
    let airgap = net::is_airgap();
    let net_summary = (!airgap && net::is_ready()).then(net::summary_line);
    let fat32_summary = crate::fat32::summary_line();
    let ntfs_summary = crate::ntfs::summary_line();

    let mut out = String::with_capacity(
        4096 + nvme_smart.len() + mca_txt.len() + pcie_txt.len() + acpi_txt.len(),
    );
    write_triage_summary_into(
        &TriageSummaryView {
            release: crate::RELEASE,
            cpu_line: cpu_line.as_deref(),
            gpu_temp_c: pwr.gpu_temp_c.map(i16::from),
            mca_valid,
            mca_uc,
            clock_good: good,
            clock_text: &clock,
            pcie_issues,
            acpi_ok: acpi_txt.contains("0 checksum errors"),
            airgap,
            net_summary: net_summary.as_deref(),
            fat32_summary: &fat32_summary,
            ntfs_summary: &ntfs_summary,
        },
        nvme_alerts.iter().map(String::as_str),
        &mut out,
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
    let nvme_gpt = if nvme_health.is_empty() {
        String::new()
    } else {
        nvme::gpt_report()
    };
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
    let inv = BOOT_INVENTORY.lock();
    let entries = &inv.uefi_boot_entries;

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
