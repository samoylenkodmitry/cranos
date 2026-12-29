//! Native ACPI S3 deep sleep and fast hardware resume for CranOS.
//!
//! - Pre-flight capability probe (FADT PM1 ports, FACS header, DSDT/SSDT `_S3_` package,
//!   `< 1 MiB` 4 KiB-aligned real-mode waking trampoline page, `< 4 GiB` PML4, and active
//!   VM / IOMMU / GSP blockers), exposed via `GET /power/sleep/status`.
//! - Fail-closed suspend quiesce order: refuses before touching hardware if S3 capability is
//!   missing or any active VM, GPU-service, or IOMMU isolation domain cannot be parked cleanly;
//!   flushes FAT32, unloads NVIDIA GSP (unlocking WPR2), quiesces Wi-Fi, NICs, HDA, xHCI,
//!   AHCI, NVMe, hardware watchdog, Clevo EC fans, and parks all AP cores (`wbinvd; cli; hlt`).
//! - Relocatable 16-bit real-mode -> 32-bit protected-mode -> 64-bit long-mode waking
//!   trampoline pointed to by `FACS.firmware_waking_vector`, saving/restoring BSP CR3, CR0,
//!   CR4, EFER, GDT, IDT, RSP, callee-saved GPRs, FS/GS/KERNEL_GS bases, PAT, XCR0, MXCSR/FCW,
//!   and LAPIC/TSC/SMP + device controllers on wake.

mod probe;
mod state;
mod suspend;
mod wake_asm;

pub use probe::{
    blockers_json, init, is_supported, preflight_check, status_json, take_resume_repaint,
};
pub use suspend::enter_s3;
