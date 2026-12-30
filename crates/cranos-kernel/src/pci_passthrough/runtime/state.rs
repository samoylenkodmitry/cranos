use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::MsiSlotBinding;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::extract_primary_bar1_spec;
use cranos_runtime::npt_plan::NptPlan;
use cranos_runtime::pci_passthrough::{BarMapping, PciPassthroughBus};

use crate::idt::{self, GPU_MSI_VECTOR_COUNT};
use crate::npt::NptTable;

use super::super::types::{
    ACTIVE_GPU_INSTANCE, ActiveMsixTrap, BackendKind, HostFuncMeta, NoopPciBackend,
};

/// Active PCIe passthrough runtime owned by one AMD `SVM` guest session.
pub struct GpuPassthroughRuntime {
    pub(in super::super) instance_id: u64,
    pub(in super::super) bus: PciPassthroughBus,
    pub(in super::super) backend: BackendKind,
    pub(in super::super) funcs: Vec<HostFuncMeta>,
    pub(super) guest_ram_bytes: u64,
    pub(super) current_plan: NptPlan,
    pub(super) next_plan_scratch: NptPlan,
    pub(super) diff_scratch: cranos_runtime::npt_plan::NptDiff,
    pub(in super::super) active_traps: Vec<ActiveMsixTrap>,
    pub(super) mappings_scratch: Vec<BarMapping>,
    pub(super) claimed_scratch: Vec<Range<u64>>,
    pub(in super::super) slot_bindings: [Option<MsiSlotBinding>; GPU_MSI_VECTOR_COUNT],
    pub(super) cached_primary_bar1: Option<(Range<u64>, u64)>,
    pub(in super::super) synthetic_pending_slots: u32,
    pub(in super::super) pending_guest_vectors: [u64; 4],
    pub(super) npt_sync_count: u32,
    pub(in super::super) msix_trap_exits: u32,
    pub(in super::super) msi_target_apic_id: u32,
    pub(in super::super) silenced: bool,
}

impl GpuPassthroughRuntime {
    /// Routes physical GPU MSI / MSI-X interrupts to a specific host Local APIC ID
    /// (for example, a dedicated AP core running the GPU-service micro-VM).
    pub fn set_msi_target_apic_id(&mut self, apic_id: u32) {
        self.msi_target_apic_id = apic_id;
    }

    /// Number of dynamic NPT diff transitions executed during this guest session.
    pub const fn npt_sync_count(&self) -> u32 {
        self.npt_sync_count
    }

    /// Number of trapped guest MMIO accesses inside MSI-X trap windows.
    pub const fn msix_trap_exits(&self) -> u32 {
        self.msix_trap_exits
    }

    /// Returns the currently active prefetchable BAR1 `(guest_gpa_range, host_hpa)` on GPU
    /// function 0 (VRAM host-visible aperture) when enabled by the GPU-service VM.
    pub fn primary_bar1_mapping(&self) -> Option<(Range<u64>, u64)> {
        self.cached_primary_bar1
            .as_ref()
            .map(|(range, host_base)| (range.start..range.end, *host_base))
    }

    /// Returns the configured prefetchable BAR1 `(initial_guest_base, host_base, size)` on GPU
    /// function 0 even before guest PCI enumeration enables `PCI_COMMAND.MEM_SPACE`.
    pub fn primary_bar1_spec(&self) -> Option<(u64, u64, u64)> {
        self.funcs
            .iter()
            .find(|f| f.guest_addr.func == 0)
            .and_then(|f| extract_primary_bar1_spec(&f.bars))
    }

    /// Revokes physical DMA (`BUS_MASTER = 0`), disables physical MSI/MSI-X, clears pending host
    /// IRQ latches, and unmaps all PCI BARs from `npt` with a TLB flush before AMD-Vi teardown.
    pub fn teardown(&mut self, npt: &mut NptTable, flush_tlb: impl FnMut()) {
        self.silence_hardware();
        self.active_traps.clear();
        self.next_plan_scratch.clear();
        NptPlan::diff_into(
            &self.current_plan,
            &self.next_plan_scratch,
            &mut self.diff_scratch,
        );
        let _ = npt.apply_diff(&self.diff_scratch, flush_tlb);
        self.current_plan.clear();
    }

    fn silence_hardware(&mut self) {
        if self.silenced {
            return;
        }
        self.silenced = true;
        self.disable_all_physical_interrupts();
        match &mut self.backend {
            BackendKind::BareMetal(b) => self.bus.set_iommu_isolated(false, b),
            BackendKind::Synthetic => self.bus.set_iommu_isolated(false, &mut NoopPciBackend),
        }
        if self.backend.as_bare_metal() {
            idt::clear_gpu_msi_pending();
            let _ = ACTIVE_GPU_INSTANCE.compare_exchange(
                self.instance_id,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        self.slot_bindings = [None; GPU_MSI_VECTOR_COUNT];
        self.synthetic_pending_slots = 0;
        self.pending_guest_vectors = [0; 4];
    }
}

impl Drop for GpuPassthroughRuntime {
    fn drop(&mut self) {
        // Cancellation-safe: even if a cooperative service-VM future is dropped mid-yield with an
        // in-flight interrupt, silence physical MSI/MSI-X and revoke BUS_MASTER before the parent
        // GpuIsolationGuard drops and runs in-domain DMA drain + FLR.
        self.silence_hardware();
    }
}
