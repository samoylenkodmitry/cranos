use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::iommu_domain::PciFuncInfo;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::InlinePciAddrList;
use cranos_runtime::npt_plan::NptPlan;
use cranos_runtime::pci_passthrough::{
    BarKind, PassthroughFuncSpec, PciAddress, PciPassthroughBus,
};

use crate::idt::{self, GPU_MSI_VECTOR_COUNT};
use crate::npt::NptTable;
use crate::ring0;
use crate::smp;

use super::super::discover::discover_gpu_slot_specs;
use super::super::types::{
    ACTIVE_GPU_INSTANCE, ActiveGpuClaim, BackendKind, BareMetalPciBackend, HostFuncMeta,
};
use super::GpuPassthroughRuntime;

impl GpuPassthroughRuntime {
    /// Attaches bare-metal host GPU functions (already isolated inside an active
    /// [`crate::iommu::GpuIsolationGuard`]) to `npt`, installing initial active BAR mappings.
    ///
    /// With `may_reset` the guest can reset its card. The memory of the card is then lost.
    pub fn attach_bare_metal(
        funcs: &[PciFuncInfo],
        may_reset: bool,
        guest_ram_bytes: u64,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<Self, String> {
        // Claim exclusive GPU ownership BEFORE probing physical BARs so a rejected second attach
        // performs zero PCI config writes on the active GPU.
        let claim = ActiveGpuClaim::acquire()?;
        let specs = discover_gpu_slot_specs(funcs)?;
        let mut allowed = InlinePciAddrList::<8>::new();
        for s in &specs {
            if !allowed.push(s.host_addr) {
                return Err(String::from("GPU passthrough slot exceeds 8 PCI functions"));
            }
        }
        let instance_id = claim.into_id();
        let mut rt = match Self::from_specs(
            instance_id,
            specs,
            BackendKind::BareMetal(BareMetalPciBackend { allowed, may_reset }),
            true,
            guest_ram_bytes,
        ) {
            Ok(rt) => rt,
            Err(err) => {
                let _ = ACTIVE_GPU_INSTANCE.compare_exchange(
                    instance_id,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return Err(err);
            }
        };
        // Ensure physical MSI/MSI-X start disabled before clearing any stale host IRQ latches
        // from a prior cancelled service instance.
        rt.disable_all_physical_interrupts();
        idt::clear_gpu_msi_pending();
        // Drop silences hardware and releases ACTIVE_GPU_INSTANCE on error.
        rt.sync_npt(npt, flush_tlb)?;
        Ok(rt)
    }

    /// Creates a synthetic passthrough runtime (no physical PCI hardware writes) for live
    /// nested-SVM / QEMU integration testing of NPT BAR mapping, ECAM, and MSI-X traps.
    pub fn new_synthetic(
        specs: Vec<PassthroughFuncSpec>,
        guest_ram_bytes: u64,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<Self, String> {
        let mut rt = Self::from_specs(0, specs, BackendKind::Synthetic, true, guest_ram_bytes)?;
        rt.sync_npt(npt, flush_tlb)?;
        Ok(rt)
    }

    fn from_specs(
        instance_id: u64,
        specs: Vec<PassthroughFuncSpec>,
        backend: BackendKind,
        iommu_isolated: bool,
        guest_ram_bytes: u64,
    ) -> Result<Self, String> {
        let bare_metal = backend.as_bare_metal();
        let mut funcs = Vec::with_capacity(specs.len());
        for s in &specs {
            let mut bars = [None; 6];
            for b in &s.bars {
                if let Some(slot) = bars.get_mut(b.index as usize) {
                    *slot = Some(*b);
                }
            }
            let ecam_phys = if bare_metal {
                ring0::map_ecam_func_uc(s.host_addr.bus, s.host_addr.dev, s.host_addr.func)
            } else {
                None
            };
            let msix_table_mapped = if !bare_metal {
                true
            } else if let Some(msix) = s.msix
                && let Some(bar) = bars
                    .get(msix.table_bar as usize)
                    .and_then(|slot| *slot)
                    .filter(|b| b.kind != BarKind::Io)
            {
                let table_pa = bar.host_base.saturating_add(msix.table_offset as u64);
                let table_bytes = (msix.table_size as u64) * 16;
                if table_pa != 0
                    && (msix.table_offset as u64).saturating_add(table_bytes) <= bar.size
                {
                    ring0::map_mmio_uc(
                        table_pa & !0xFFF,
                        ((table_pa & 0xFFF) + table_bytes + 0xFFF) & !0xFFF,
                    )
                    .is_ok()
                } else {
                    false
                }
            } else {
                false
            };
            funcs.push(HostFuncMeta {
                guest_addr: PciAddress {
                    bus: 0,
                    dev: s.guest_dev,
                    func: s.guest_func,
                },
                host_addr: s.host_addr,
                bars,
                msi: s.msi,
                msix: s.msix,
                ecam_phys,
                msix_table_mapped,
            });
        }
        let bus = PciPassthroughBus::new(specs, iommu_isolated)?;
        let mut rt = Self {
            instance_id,
            bus,
            backend,
            funcs,
            guest_ram_bytes,
            current_plan: NptPlan::default(),
            next_plan_scratch: NptPlan::default(),
            diff_scratch: cranos_runtime::npt_plan::NptDiff {
                unmap_guest_ranges: Vec::new(),
                map_spans: Vec::new(),
            },
            active_traps: Vec::with_capacity(4),
            mappings_scratch: Vec::with_capacity(16),
            claimed_scratch: Vec::with_capacity(16),
            slot_bindings: [None; GPU_MSI_VECTOR_COUNT],
            cached_primary_bar1: None,
            synthetic_pending_slots: 0,
            pending_guest_vectors: [0; 4],
            npt_sync_count: 0,
            msix_trap_exits: 0,
            msi_target_apic_id: smp::bsp_apic_id(),
            silenced: false,
        };
        rt.refresh_primary_bar1_cache();
        Ok(rt)
    }
}
