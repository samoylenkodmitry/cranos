use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_audio_session_hotpath::retain_non_ecam_bar_mappings;
use cranos_runtime::iommu_domain::PciFuncInfo;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::{InlinePciAddrList, MsiSlotBinding};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    extract_primary_bar1_mapping, extract_primary_bar1_spec, msix_trap_table_window,
};
use cranos_runtime::npt_plan::NptPlan;
use cranos_runtime::pci_passthrough::{
    BarKind, BarMapping, ConfigWriteEffect, PassthroughFuncSpec, PciAddress, PciPassthroughBus,
};

use crate::idt::{self, GPU_MSI_VECTOR_COUNT};
use crate::npt::NptTable;
use crate::ring0;
use crate::smp;

use super::discover::discover_gpu_slot_specs;
use super::types::{
    ACTIVE_GPU_INSTANCE, ActiveGpuClaim, ActiveMsixTrap, BackendKind, BareMetalPciBackend,
    HostFuncMeta, NoopPciBackend, VIRTUAL_ECAM_BASE, VIRTUAL_ECAM_END,
};

/// Active PCIe passthrough runtime owned by one AMD `SVM` guest session.
pub struct GpuPassthroughRuntime {
    pub(super) instance_id: u64,
    pub(super) bus: PciPassthroughBus,
    pub(super) backend: BackendKind,
    pub(super) funcs: Vec<HostFuncMeta>,
    guest_ram_bytes: u64,
    current_plan: NptPlan,
    next_plan_scratch: NptPlan,
    diff_scratch: cranos_runtime::npt_plan::NptDiff,
    pub(super) active_traps: Vec<ActiveMsixTrap>,
    mappings_scratch: Vec<BarMapping>,
    claimed_scratch: Vec<Range<u64>>,
    pub(super) slot_bindings: [Option<MsiSlotBinding>; GPU_MSI_VECTOR_COUNT],
    cached_primary_bar1: Option<(Range<u64>, u64)>,
    pub(super) synthetic_pending_slots: u32,
    pub(super) pending_guest_vectors: [u64; 4],
    npt_sync_count: u32,
    pub(super) msix_trap_exits: u32,
    pub(super) msi_target_apic_id: u32,
    pub(super) silenced: bool,
}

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

    fn refresh_primary_bar1_cache(&mut self) {
        self.bus.active_mmio_mappings_into(
            self.guest_ram_bytes,
            &mut self.mappings_scratch,
            &mut self.claimed_scratch,
        );
        self.cached_primary_bar1 = extract_primary_bar1_mapping(&self.mappings_scratch);
    }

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

    pub(super) fn apply_config_effect(
        &mut self,
        reg_aligned: u8,
        effect: ConfigWriteEffect,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if effect.bar_mappings_changed {
            self.sync_npt(npt, flush_tlb)?;
        } else if (0x10..=0x24).contains(&reg_aligned) {
            self.refresh_primary_bar1_cache();
        }
        if effect.msi_changed || effect.bar_mappings_changed {
            self.sync_physical_interrupts();
        }
        Ok(())
    }

    fn sync_npt(&mut self, npt: &mut NptTable, flush_tlb: impl FnMut()) -> Result<(), String> {
        self.bus.active_mmio_mappings_into(
            self.guest_ram_bytes,
            &mut self.mappings_scratch,
            &mut self.claimed_scratch,
        );
        self.cached_primary_bar1 = extract_primary_bar1_mapping(&self.mappings_scratch);
        retain_non_ecam_bar_mappings(
            &mut self.mappings_scratch,
            VIRTUAL_ECAM_BASE,
            VIRTUAL_ECAM_END,
        );
        NptPlan::from_bar_mappings_into(&self.mappings_scratch, &mut self.next_plan_scratch)?;
        NptPlan::diff_into(
            &self.current_plan,
            &self.next_plan_scratch,
            &mut self.diff_scratch,
        );
        if !self.diff_scratch.unmap_guest_ranges.is_empty()
            || !self.diff_scratch.map_spans.is_empty()
        {
            npt.apply_diff(&self.diff_scratch, flush_tlb)?;
            self.npt_sync_count = self.npt_sync_count.saturating_add(1);
        }
        rebuild_active_traps_into(
            &mut self.active_traps,
            &self.funcs,
            self.backend.as_bare_metal(),
            &self.mappings_scratch,
        );
        core::mem::swap(&mut self.current_plan, &mut self.next_plan_scratch);
        Ok(())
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

fn rebuild_active_traps_into(
    active_traps: &mut Vec<ActiveMsixTrap>,
    funcs: &[HostFuncMeta],
    bare_metal: bool,
    mappings: &[BarMapping],
) {
    active_traps.clear();
    for m in mappings {
        let (Some(bar_index), Some(trap_range)) = (m.bar_index, m.msix_trap_range.as_ref()) else {
            continue;
        };
        let meta = funcs.iter().find(|f| f.guest_addr == m.guest_addr);
        let (table_start_in_bar, table_end_in_bar) = meta
            .and_then(|f| f.msix)
            .filter(|msix| msix.table_bar == bar_index)
            .map(|msix| msix_trap_table_window(msix.table_offset, msix.table_size))
            .unwrap_or((0, 0));
        let host_shared_mapped = if bare_metal {
            meta.is_some_and(|f| f.msix_table_mapped)
        } else {
            true
        };
        active_traps.push(ActiveMsixTrap {
            guest_addr: m.guest_addr,
            bar_index,
            guest_base: m.guest_base,
            host_base: m.host_base,
            trap_start: trap_range.start,
            trap_end: trap_range.end,
            table_start_in_bar,
            table_end_in_bar,
            writable: !m.is_rom,
            host_shared_mapped,
        });
    }
}
