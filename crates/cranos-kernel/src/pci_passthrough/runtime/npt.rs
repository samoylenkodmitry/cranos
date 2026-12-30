use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_audio_session_hotpath::retain_non_ecam_bar_mappings;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    extract_primary_bar1_mapping, msix_trap_table_window,
};
use cranos_runtime::npt_plan::NptPlan;
use cranos_runtime::pci_passthrough::{BarMapping, ConfigWriteEffect};

use crate::npt::NptTable;

use super::super::types::{ActiveMsixTrap, HostFuncMeta, VIRTUAL_ECAM_BASE, VIRTUAL_ECAM_END};
use super::GpuPassthroughRuntime;

impl GpuPassthroughRuntime {
    pub(super) fn refresh_primary_bar1_cache(&mut self) {
        self.bus.active_mmio_mappings_into(
            self.guest_ram_bytes,
            &mut self.mappings_scratch,
            &mut self.claimed_scratch,
        );
        self.cached_primary_bar1 = extract_primary_bar1_mapping(&self.mappings_scratch);
    }

    pub(in super::super) fn apply_config_effect(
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

    pub(super) fn sync_npt(
        &mut self,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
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
