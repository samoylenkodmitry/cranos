use alloc::string::String;

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_pci_bdf_error_into, write_pci_msix_bounds_err_into, write_pci_msix_map_err_into,
};
use cranos_x86::iommu::{
    MsiAttachError, PciInterruptCap, PciMsixCapability, attach_and_verify_pci_msi,
    attach_and_verify_pci_msix, parse_pci_interrupt_capability,
};

use crate::{idt, ring0, smp};

use super::super::domains::DriverPciIsolationGuard;
use super::super::pci_access::{
    PciFunctionLease, probe_unclaimed_pci_bar_mmio, read_pci_cfg_header, set_pci_driver_mmio_only,
};
use super::super::state::DRIVER_MSI_SLOTS;
use super::io::{BareMetalPciMsiIo, BareMetalPciMsixIo};
use super::lease::{DriverIrqMode, DriverMsiLease};

impl DriverMsiLease {
    /// Parses the leased PCI function's MSI/MSI-X state (rejecting already-enabled routes),
    /// allocates an exclusive host IDT vector slot (`0x60..=0x6F`), programs physical MSI or
    /// MSI-X vector 0 targeting the BSP LAPIC, and verifies all register readbacks before success.
    pub fn attach(
        lease: &PciFunctionLease,
        guard: &DriverPciIsolationGuard,
    ) -> Result<Self, MsiAttachError> {
        let t = lease.target();
        let bdf = (t.bus, t.dev, t.func);
        if guard.bdf() != bdf {
            let mut msg = String::with_capacity(72);
            write_pci_bdf_error_into(
                "PCI MSI attach BDF ",
                bdf,
                " does not match active IOMMU domain",
                &mut msg,
            );
            return Err(MsiAttachError::FailedClean(msg));
        }
        let cfg = read_pci_cfg_header(t.bus, t.dev, t.func);
        let parsed = parse_pci_interrupt_capability(&cfg).map_err(MsiAttachError::FailedClean)?;
        match parsed {
            PciInterruptCap::Msi(_) => {
                let mut io = BareMetalPciMsiIo { bdf };
                let mut slots = DRIVER_MSI_SLOTS.lock();
                let (cap, slot, _vector) = attach_and_verify_pci_msi(
                    &mut io,
                    &mut slots,
                    bdf,
                    &cfg,
                    smp::bsp_apic_id(),
                    idt::DRIVER_MSI_VECTOR_BASE,
                )?;
                Ok(Self {
                    bdf,
                    mode: DriverIrqMode::Msi(cap),
                    slot,
                    hw_silenced: false,
                    finished: false,
                })
            }
            PciInterruptCap::Msix(cap) => attach_msix(lease, bdf, cap),
        }
    }
}

fn attach_msix(
    lease: &PciFunctionLease,
    bdf: (u8, u8, u8),
    cap: PciMsixCapability,
) -> Result<DriverMsiLease, MsiAttachError> {
    // Probe and map the MSI-X table BAR (kernel-only UC MMIO) while MEM_SPACE is off.
    let probed =
        probe_unclaimed_pci_bar_mmio(lease, cap.table_bir).map_err(MsiAttachError::FailedClean)?;
    let table_end = u64::from(cap.table_offset)
        .checked_add(cap.table_bytes() as u64)
        .ok_or_else(|| {
            MsiAttachError::FailedClean(String::from("PCI MSI-X table offset overflow"))
        })?;
    if table_end > probed.size {
        let mut msg = String::with_capacity(88);
        write_pci_msix_bounds_err_into(
            bdf,
            "table",
            table_end,
            cap.table_bir,
            probed.size,
            &mut msg,
        );
        return Err(MsiAttachError::FailedClean(msg));
    }
    let pba_bar = if cap.pba_bir == cap.table_bir {
        probed
    } else {
        probe_unclaimed_pci_bar_mmio(lease, cap.pba_bir).map_err(MsiAttachError::FailedClean)?
    };
    let pba_end = u64::from(cap.pba_offset)
        .checked_add(cap.pba_bytes() as u64)
        .ok_or_else(|| {
            MsiAttachError::FailedClean(String::from("PCI MSI-X PBA offset overflow"))
        })?;
    if pba_end > pba_bar.size {
        let mut msg = String::with_capacity(88);
        write_pci_msix_bounds_err_into(bdf, "PBA", pba_end, cap.pba_bir, pba_bar.size, &mut msg);
        return Err(MsiAttachError::FailedClean(msg));
    }
    ring0::map_mmio_uc(probed.phys_base, probed.size).map_err(|e| {
        let mut msg = String::with_capacity(88 + e.len());
        write_pci_msix_map_err_into(bdf, cap.table_bir, probed.phys_base, e, &mut msg);
        MsiAttachError::FailedClean(msg)
    })?;
    let table_phys = probed.phys_base + u64::from(cap.table_offset);
    // Enable ONLY Memory Space (keeping Bus Master disabled and INTx disabled) so
    // MSI-X table MMIO writes reach the device safely.
    set_pci_driver_mmio_only(lease, true);
    let mut io = BareMetalPciMsixIo {
        bdf,
        table_phys,
        table_size: cap.table_size,
    };
    let mut slots = DRIVER_MSI_SLOTS.lock();
    let res = attach_and_verify_pci_msix(
        &mut io,
        &mut slots,
        bdf,
        cap,
        smp::bsp_apic_id(),
        idt::DRIVER_MSI_VECTOR_BASE,
    );
    match res {
        Ok((slot, _vector)) => Ok(DriverMsiLease {
            bdf,
            mode: DriverIrqMode::Msix { cap, table_phys },
            slot,
            hw_silenced: false,
            finished: false,
        }),
        Err(err) => {
            set_pci_driver_mmio_only(lease, false);
            Err(err)
        }
    }
}
