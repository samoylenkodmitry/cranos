//! Bare-metal warm kernel handoff (`kexec`-style CranOS-to-CranOS reboot skipping BIOS/UEFI POST).
//!
//! Lifecycle:
//! 1. At kernel entry (`main.rs` + `kernel_main`), snapshots the immutable UEFI `BootInfo` /
//!    `BootInfoV2`, physical memory map, GOP framebuffer, ACPI RSDP, SMBIOS, UEFI boot entries,
//!    and PCI root bus list before any runtime mutation.
//! 2. On `POST /boot/warm-reboot`, asynchronously loads the target `cranos-kernel` ELF from ESP
//!    (Slot B candidate, Stable bank, or explicit path), verifies SHA-256 and physical placement
//!    via [`cranos_runtime::warm_handoff::plan_warm_handoff`], builds fresh `< 4 GiB` page tables
//!    and a clean `BootInfoV2` + updated `MemoryRegion` table, and (for Slot B trials) durably
//!    decrements one try on ESP before answering HTTP 200.
//! 3. After a 200 ms TCP flush window, quiesces all DMA/interrupt devices (`wifi`, `net`, `hda`,
//!    `nvgpu`, `iommu`, `svm`, `xhci`, `ahci`, `nvme`), parks all AP cores into Wait-for-SIPI via
//!    `INIT` IPI, stops BSP's LAPIC timer, moves the live `BoardKey` into the outgoing `BootInfoV2`,
//!    and jumps to an identity-mapped trampoline page with interrupts disabled to copy segments,
//!    zero BSS, switch `CR3` + `RSP`, and enter the new kernel's `_start`.

mod execute;
mod page_tables;
mod plan;
mod prepare;
mod snapshot;
mod trampoline;

pub use execute::{execute_pending_if_ready, has_pending, is_ready_to_execute};
pub use prepare::{WarmRebootRequest, start_http};
pub use snapshot::{record_entry_pci, snapshot_boot_info, status_json};
