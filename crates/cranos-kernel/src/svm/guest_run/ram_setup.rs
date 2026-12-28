use alloc::string::String;
use alloc::sync::Arc;

use crate::mem;
use cranos_runtime::frame_pool::SparseVmId;

use super::super::hw::{ControlPagesLease, DisposableGuestRam, GuestRamBacking};
use super::super::vm_exec::PciPassthroughMode;

pub(super) struct AcquiredGuestRam {
    pub(super) use_demand_ram: bool,
    pub(super) use_sparse_ram: bool,
    pub(super) control_lease: ControlPagesLease,
    pub(super) ram: GuestRamBacking,
    pub(super) restored_npt: Option<crate::npt::NptTable>,
    pub(super) fork_us: u64,
}

pub(super) fn acquire_guest_ram(
    mem_mib: usize,
    has_gpu_iommu: bool,
    has_demand_premap: bool,
    has_snapshot_capture: bool,
    snapshot_restore: Option<&Arc<crate::vm_snapshot_host::LiveVmSnapshot>>,
) -> Result<AcquiredGuestRam, String> {
    if let Some(snap) = snapshot_restore {
        let control_lease = ControlPagesLease::acquire()?;
        let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
        let (npt, clone_vm_id) = snap.fork_cow_npt()?;
        let tsc_hz = crate::cpu::tsc_hz().max(1);
        let fork_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0) as u128)
            * 1_000_000u128
            / (tsc_hz as u128)) as u64;
        crate::kprintln!(
            "[vm-snapshot] forked '{}' ({} vcpus, cookie_v={}) in {} us",
            snap.name,
            snap.manifest.vcpus.len(),
            snap.cookie_version(),
            fork_us,
        );
        let ram = GuestRamBacking::Sparse {
            vm_id: clone_vm_id,
            size_bytes: snap.guest_ram_bytes,
        };
        Ok(AcquiredGuestRam {
            use_demand_ram: true,
            use_sparse_ram: true,
            control_lease,
            ram,
            restored_npt: Some(npt),
            fork_us,
        })
    } else {
        let bytes = (mem_mib.clamp(4, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB) << 20)
            .div_ceil(2 << 20)
            * (2 << 20);
        let use_demand_ram = !has_gpu_iommu
            && (has_demand_premap || has_snapshot_capture)
            && bytes > cranos_runtime::guest_memory::DEMAND_INIT_MAPPED_BYTES;
        let use_sparse_ram = use_demand_ram || has_snapshot_capture;
        let control_lease = ControlPagesLease::acquire()?;
        let ram = if use_sparse_ram {
            GuestRamBacking::Sparse {
                vm_id: mem::next_sparse_vm_id(),
                size_bytes: bytes,
            }
        } else {
            GuestRamBacking::Contiguous(DisposableGuestRam::allocate(bytes)?)
        };
        Ok(AcquiredGuestRam {
            use_demand_ram,
            use_sparse_ram,
            control_lease,
            ram,
            restored_npt: None,
            fork_us: 0,
        })
    }
}

pub(super) fn build_dynamic_npt(
    restored_npt: Option<crate::npt::NptTable>,
    sparse_vm_id: Option<SparseVmId>,
    ram: &GuestRamBacking,
    ram_size: usize,
    initial_scrub_bytes: usize,
    use_demand_ram: bool,
    need_dynamic_npt: bool,
) -> Result<Option<crate::npt::NptTable>, String> {
    if let Some(npt) = restored_npt {
        Ok(Some(npt))
    } else if let Some(vm_id) = sparse_vm_id {
        Ok(Some(crate::npt::NptTable::new_guest_ram_sparse(
            ram_size,
            initial_scrub_bytes,
            || mem::alloc_sparse_guest_frame(vm_id),
        )?))
    } else if use_demand_ram {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Ok(Some(crate::npt::NptTable::new_guest_ram_demand(
            phys_base,
            ram_size,
            initial_scrub_bytes,
        )?))
    } else if need_dynamic_npt {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Ok(Some(crate::npt::NptTable::new_guest_ram(
            phys_base, ram_size,
        )?))
    } else {
        Ok(None)
    }
}

pub(super) fn attach_pci_runtime(
    pci_passthrough: Option<PciPassthroughMode<'_>>,
    dynamic_npt: Option<&mut crate::npt::NptTable>,
    has_iommu_guard: bool,
    ram_size: usize,
) -> Result<Option<crate::pci_passthrough::GpuPassthroughRuntime>, String> {
    match (pci_passthrough, dynamic_npt) {
        (
            Some(
                mode @ (PciPassthroughMode::BareMetal(funcs)
                | PciPassthroughMode::BareMetalWithReset(funcs)),
            ),
            Some(npt),
        ) => {
            if !has_iommu_guard {
                return Err(String::from(
                    "bare-metal PCI passthrough requires an active AMD-Vi domain",
                ));
            }
            Ok(Some(
                crate::pci_passthrough::GpuPassthroughRuntime::attach_bare_metal(
                    funcs,
                    matches!(mode, PciPassthroughMode::BareMetalWithReset(_)),
                    ram_size as u64,
                    npt,
                    || {},
                )?,
            ))
        }
        (Some(PciPassthroughMode::Synthetic(specs)), Some(npt)) => Ok(Some(
            crate::pci_passthrough::GpuPassthroughRuntime::new_synthetic(
                specs,
                ram_size as u64,
                npt,
                || {},
            )?,
        )),
        _ => Ok(None),
    }
}
