//! Bare-metal AMD `SVM` UEFI (`OVMF.fd`) and Windows 11 guest hypervisor engine.
//!
//! Boots standard x86-64 UEFI firmware straight from the 16-bit real-mode reset vector
//! (`CS=0xF000, base=0xFFFF_0000, RIP=0xFFF0`) through 32-bit PEI into 64-bit DXE and
//! Windows 11 (`bootmgfw.efi` -> `winload.efi` -> `ntoskrnl.exe`) using:
//! - Sparse 2 MiB demand-paged AMD `NPT` (dynamic RAM + OVMF flash + 16 MiB Bochs VBE FB)
//! - Q35 virtual PCIe bus (`00:00.0` MCH, `00:02.0` Bochs VBE, `00:03.0` Virtual NVMe, `00:1F.0` LPC)
//! - Inbox-driver NVMe 1.4 controller (`NvmExpressDxe` & Windows `stornvme.sys`) with CoW protection
//! - ACPI 2.0+ (`RSDP/XSDT/FADT/MADT/MCFG/HPET/DSDT`) delivered via QEMU `fw_cfg` DMA
//! - Intel 82093AA I/O APIC, xAPIC/x2APIC, Virtual HPET, CMOS/RTC, Hyper-V enlightenments
//! - Live CranOS desktop window output via `live_window::publish_cpu_xrgb`

mod api;
mod boot;
mod device_events;
mod disks;
mod guest_exits;
mod guest_run;
mod platform;
pub mod processors;
mod settings;
pub mod stored;
pub mod windows_base;

pub use api::{
    GuestNetwork, Role, UefiVmLaunchConfig, accepts_graceful_shutdown, active_backing_mode,
    active_temp_disk_usage, active_temp_disk_warning, dismiss_temp_disk_warning, gives_memory,
    is_agent_mode_enabled, is_on_desktop_core, is_preparing, is_running, last_error, poll,
    request_graceful_shutdown, request_stop, request_store, resolve_default_firmware_path,
    resolve_managed_image_backing, save_stored_again, spawn_background, status_json,
    take_error_toast, take_temp_disk_fatal_notice, temp_disk_revision, wake, wake_for,
};
