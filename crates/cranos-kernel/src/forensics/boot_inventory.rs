use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::ffi::c_void;
use core::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};

use cranos_boot_info::{BootInfo, MemoryKind, UefiBootEntry};
use cranos_runtime::kernel_aux_hotpath::{UefiBootEntryView, write_uefi_boot_entries_json_into};
use cranos_runtime::stbridge_vfs_iommu_hotpath::write_uefi_boot_entries_report_into;

use crate::acpi;
use crate::cpu;
use crate::sync::SpinMutex;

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

pub(super) fn ecam_window() -> (u64, usize) {
    (
        ECAM_BASE.load(Ordering::Acquire),
        ECAM_BUS_END.load(Ordering::Acquire),
    )
}

pub(super) fn boot_current() -> u16 {
    BOOT_CURRENT.load(Ordering::Acquire)
}

pub(super) fn with_uefi_boot_entries<R>(f: impl FnOnce(&[UefiBootEntry]) -> R) -> R {
    let inv = BOOT_INVENTORY.lock();
    f(&inv.uefi_boot_entries)
}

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
    let cur = boot_current();
    with_uefi_boot_entries(|entries| {
        let mut out = String::with_capacity(64 + entries.len() * 48);
        write_uefi_boot_entries_report_into(
            cur,
            entries.iter().map(|e| (e.id, e.active != 0, e.name_str())),
            &mut out,
        );
        out
    })
}

pub fn uefi_boot_entries_json() -> String {
    let cur = boot_current();
    with_uefi_boot_entries(|entries| {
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
    })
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
