use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::slots::{BootInfoV2, BootUpdate, FirmwareRandom, HibernateLocation};
use cranos_boot_info::{
    BOOT_INFO_MAGIC, BootInfo, FramebufferInfo, MemoryKind, MemoryRegion, PixelFormat,
    UefiBootEntry,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::usable_ram_bytes_and_max_phys;
use cranos_runtime::xapian_hwid_hotpath::{WarmHandoffStatusView, write_warm_handoff_status_json};

use crate::boot_slots;
use crate::sync::SpinMutex;
use crate::{iommu, smp, store_key};

use super::execute::has_pending;

pub(super) const MAX_BOOT_REGIONS: usize = 1024;
pub(super) const MAX_BOOT_ENTRIES: usize = 32;

const ZERO_REGION: MemoryRegion = MemoryRegion {
    start: 0,
    len: 0,
    kind: MemoryKind::Reserved,
    note: 0,
};

const ZERO_BOOT_INFO: BootInfo = BootInfo {
    magic: 0,
    fb: FramebufferInfo {
        phys_addr: 0,
        size: 0,
        width: 0,
        height: 0,
        stride_pixels: 0,
        format: PixelFormat::Bgrx8,
    },
    memory_map_ptr: 0,
    memory_map_len: 0,
    acpi_rsdp_addr: 0,
    kernel_phys_base: 0,
    kernel_size: 0,
    pml4_phys_addr: 0,
    model_phys_addr: 0,
    model_size: 0,
    model_name: [0; 64],
    model_name_len: 0,
    trial_watchdog_tagged: 0,
    has_1gib_pages: 0,
    has_static_net: 0,
    airgap_mode: 0,
    active_slot: 0,
    boot_current: 0,
    vnc_disabled: 0,
    watchdog_secs: 0,
    smbios_addr: 0,
    uefi_runtime_services: 0,
    boot_entries_ptr: 0,
    boot_entries_len: 0,
    auth_token_len: 0,
    auth_token: [0; 64],
    static_ip: [0; 4],
    static_mask: [0; 4],
    static_gw: [0; 4],
    static_dns: [0; 4],
    ventoy_os_param_addr: 0,
    ventoy_os_param_len: 0,
    ventoy_img_loc_len: 0,
    ventoy_img_loc_addr: 0,
};

const ZERO_BOOT_UPDATE: BootUpdate = BootUpdate {
    generation: 0,
    active_kernel_sha256: [0; 32],
    trial_metadata_sha256: [0; 32],
    trial_boot: 0,
};

struct BootSnapshot {
    captured: bool,
    has_v2: bool,
    boot_info_phys: u64,
    boot_info: BootInfo,
    update: BootUpdate,
    esp_guid: [u8; 16],
    hibernate_location: HibernateLocation,
    firmware_random: FirmwareRandom,
    memory_map: [MemoryRegion; MAX_BOOT_REGIONS],
    memory_map_len: usize,
    boot_entries: [UefiBootEntry; MAX_BOOT_ENTRIES],
    boot_entries_len: usize,
}

impl BootSnapshot {
    const fn empty() -> Self {
        Self {
            captured: false,
            has_v2: false,
            boot_info_phys: 0,
            boot_info: ZERO_BOOT_INFO,
            update: ZERO_BOOT_UPDATE,
            esp_guid: [0; 16],
            hibernate_location: HibernateLocation::NONE,
            firmware_random: FirmwareRandom::NONE,
            memory_map: [ZERO_REGION; MAX_BOOT_REGIONS],
            memory_map_len: 0,
            boot_entries: [UefiBootEntry::ZERO; MAX_BOOT_ENTRIES],
            boot_entries_len: 0,
        }
    }
}

static ENTRY_PCI_TAG: AtomicU64 = AtomicU64::new(0);
static ENTRY_PCI_ROOTS: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT: SpinMutex<BootSnapshot> = SpinMutex::new(BootSnapshot::empty());

/// Records the raw UEFI PCI root bus registers (`R8`/`R9`) right at `_start` before `gdt::init()`
/// or TLS setup so warm handoff can pass them verbatim to the next kernel.
pub fn record_entry_pci(pci_tag: u64, pci_roots: u64) {
    ENTRY_PCI_TAG.store(pci_tag, Ordering::Relaxed);
    ENTRY_PCI_ROOTS.store(pci_roots, Ordering::Relaxed);
}

pub(super) fn entry_pci() -> (u64, u64) {
    (
        ENTRY_PCI_TAG.load(Ordering::Relaxed),
        ENTRY_PCI_ROOTS.load(Ordering::Relaxed),
    )
}

/// Snapshots the immutable UEFI `BootInfo` / `BootInfoV2`, memory map, and UEFI boot entries
/// into fixed `.bss` storage at kernel entry (before `mem::init` or `store_key::take`).
pub fn snapshot_boot_info(boot_info_ptr: u64, has_v2: bool) {
    if boot_info_ptr == 0 {
        return;
    }
    let bi = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if bi.magic != BOOT_INFO_MAGIC {
        return;
    }

    let mut snap = SNAPSHOT.lock();
    snap.captured = true;
    snap.has_v2 = has_v2;
    snap.boot_info_phys = boot_info_ptr;
    snap.boot_info = *bi;

    if has_v2 {
        let v2 = unsafe { &*(boot_info_ptr as *const BootInfoV2) };
        snap.update = v2.update;
        snap.esp_guid = v2.esp_guid;
        snap.hibernate_location = v2.hibernate_location;
        snap.firmware_random = v2.firmware_random;
    }

    let regions = unsafe { bi.memory_regions() };
    let r_len = regions.len().min(MAX_BOOT_REGIONS);
    snap.memory_map[..r_len].copy_from_slice(&regions[..r_len]);
    snap.memory_map_len = r_len;

    let entries = unsafe { bi.uefi_boot_entries() };
    let e_len = entries.len().min(MAX_BOOT_ENTRIES);
    snap.boot_entries[..e_len].copy_from_slice(&entries[..e_len]);
    snap.boot_entries_len = e_len;
}

/// Returns `GET /boot/warm-handoff/status` JSON telemetry without blocking Core 0.
pub fn status_json() -> String {
    let snap = SNAPSHOT.lock();
    let captured = snap.captured && snap.memory_map_len > 0;
    let (usable_bytes, _) =
        usable_ram_bytes_and_max_phys(&snap.memory_map[..snap.memory_map_len], 0, 0);
    let bi = snap.boot_info;
    let has_v2 = snap.has_v2;
    let map_len = snap.memory_map_len;
    let boot_info_phys = snap.boot_info_phys;
    drop(snap);

    let iommu_busy = iommu::is_busy();
    let iommu_quarantined = iommu::is_quarantined();
    let dedicated_aps_busy = smp::has_reserved_dedicated_aps();
    let pending = has_pending();
    let ready = captured && !iommu_busy && !iommu_quarantined && !dedicated_aps_busy && !pending;
    let has_pci_roots = ENTRY_PCI_TAG.load(Ordering::Relaxed) == cranos_boot_info::pci::ROOTS_V1;

    let mut out = String::with_capacity(576);
    write_warm_handoff_status_json(
        &mut out,
        &WarmHandoffStatusView {
            supported: captured,
            ready,
            active_slot: boot_slots::active_slot_label(),
            has_v2,
            boot_info_phys,
            memory_map_regions: map_len,
            usable_ram_mib: usable_bytes >> 20,
            acpi_rsdp_addr: bi.acpi_rsdp_addr,
            smbios_addr: bi.smbios_addr,
            fb_phys_addr: bi.fb.phys_addr,
            fb_width: bi.fb.width,
            fb_height: bi.fb.height,
            fb_stride: bi.fb.stride_pixels,
            kernel_phys_base: bi.kernel_phys_base,
            kernel_size: bi.kernel_size,
            has_board_key: store_key::has_board_key(),
            has_pci_roots,
            esp_mounted: boot_slots::mounted(),
            online_cores: smp::online_cores(),
            physical_cores: smp::physical_cores(),
            iommu_busy,
            iommu_quarantined,
            dedicated_aps_busy,
            pending_warm_reboot: pending,
        },
    );
    out
}

pub(super) fn check_runtime_preconditions() -> Result<(), (&'static str, String)> {
    {
        let snap = SNAPSHOT.lock();
        if !snap.captured || snap.memory_map_len == 0 {
            return Err((
                "422 Unprocessable Entity",
                String::from("immutable UEFI BootInfo/memory map snapshot unavailable"),
            ));
        }
    }
    if has_pending() {
        return Err((
            "409 Conflict",
            String::from("warm reboot is already staged and pending execution"),
        ));
    }
    if iommu::is_quarantined() {
        return Err((
            "409 Conflict",
            String::from("IOMMU is quarantined; cold hardware reboot (POST /reboot) is required"),
        ));
    }
    if iommu::is_busy() {
        return Err((
            "409 Conflict",
            String::from(
                "active IOMMU domain in use; stop isolated GPU/PCI workloads before warm reboot",
            ),
        ));
    }
    if smp::has_reserved_dedicated_aps() {
        return Err((
            "409 Conflict",
            String::from("dedicated AP cores are active; stop running VMs before warm reboot"),
        ));
    }
    Ok(())
}

pub(super) fn read_snapshot_for_plan() -> (Vec<MemoryRegion>, BootInfo, [u8; 16], HibernateLocation)
{
    let snap = SNAPSHOT.lock();
    (
        snap.memory_map[..snap.memory_map_len].to_vec(),
        snap.boot_info,
        snap.esp_guid,
        snap.hibernate_location,
    )
}

pub(super) fn copy_outgoing_tables(
    regions_phys: u64,
    boot_entries_phys: u64,
    updated_map: &[MemoryRegion],
) -> (u32, FirmwareRandom) {
    unsafe {
        let out_regions =
            core::slice::from_raw_parts_mut(regions_phys as *mut MemoryRegion, MAX_BOOT_REGIONS);
        out_regions[..updated_map.len()].copy_from_slice(updated_map);

        let out_entries = core::slice::from_raw_parts_mut(
            boot_entries_phys as *mut UefiBootEntry,
            MAX_BOOT_ENTRIES,
        );
        for slot in out_entries.iter_mut() {
            *slot = UefiBootEntry::ZERO;
        }
        let snap = SNAPSHOT.lock();
        let e_len = snap.boot_entries_len.min(MAX_BOOT_ENTRIES);
        out_entries[..e_len].copy_from_slice(&snap.boot_entries[..e_len]);
        (e_len as u32, snap.firmware_random)
    }
}
