use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::sync::Arc;
use alloc::{string::String, vec::Vec};
use core::ptr::{null_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_runtime::driver_sdk::{
    DeviceMatch, DriverManifest, GrantTable, MappedPciBarEntry, PciBarTable, PciDmaInfo,
    PciGrantSpec, PciMmioReq,
};
use cranos_runtime::iommu_domain::{
    DRIVER_DMA_IOVA_BASE, DriverTeardownAction, PciDeviceTarget, RamDisposition, TeardownReset,
    classify_driver_drain_evidence, driver_teardown_action,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    PciBarErrKind, format_dma_alloc_err, format_pci_bar_err, format_usb_iface_claimed_err,
};
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::assign_copy_slice_reusing_capacity;
use cranos_runtime::worker::{DEFAULT_MEMORY_LIMIT, EACCES, Workspace};

use crate::ring0;
use crate::worker::{DriverRunOutcome, HeadlessProcess, WorkerConfig};
use crate::{iommu, kprintln, xhci};

use super::state::*;

/// Hardware PCI/IOMMU teardown telemetry captured when a Ring-3 driver exits or faults.
#[derive(Clone, Copy, Debug, Default)]
pub struct PciTeardownTelemetry {
    pub had_iommu: bool,
    pub evt_count: u32,
    pub io_page_fault: bool,
    pub quarantined: bool,
    pub ram_reusable: bool,
    pub cmd_restored: bool,
    pub flr_attempted: usize,
    pub flr_ok: bool,
}

pub(super) struct DriverDmaBuffer {
    pub(super) ptr: *mut u8,
    pub(super) layout: Layout,
    pub(super) bytes: usize,
    pub(super) quarantined: Arc<AtomicBool>,
}

unsafe impl Send for DriverDmaBuffer {}

impl DriverDmaBuffer {
    pub(super) fn alloc_zeroed_pages(bytes: usize) -> Result<Self, String> {
        let layout =
            Layout::from_size_align(bytes, 4096).map_err(|_| format_dma_alloc_err(true, bytes))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format_dma_alloc_err(false, bytes));
        }
        Ok(Self {
            ptr,
            layout,
            bytes,
            quarantined: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    pub(super) fn quarantine_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.quarantined)
    }

    pub(super) fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    pub(super) fn release_reusable(mut self) {
        if !self.ptr.is_null() && !self.is_quarantined() {
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = null_mut();
        }
    }

    pub(super) fn quarantine_forever(mut self) {
        // Deliberately do NOT deallocate: physical pages stay pinned so a faulting/undrained
        // PCI device can never corrupt reused kernel memory.
        self.quarantined.store(true, Ordering::Release);
        self.ptr = null_mut();
    }
}

impl Drop for DriverDmaBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && !self.is_quarantined() {
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = null_mut();
        }
    }
}

/// Kernel-owned live PCI MMIO and AMD-Vi 4 KiB isolation binding tied to one Ring-3 driver process.
///
/// Holds an exclusive [`iommu::PciFunctionLease`] acquired BEFORE any BAR sizing, `PCI_COMMAND`
/// write, or AMD-Vi attach, and unconditionally silences `PCI_COMMAND`, revokes the AMD-Vi domain
/// (with FLR when supported), and reclaims (or permanently quarantines) the DMA buffer on normal
/// exit, Ring-3 fault, timeout, or async cancellation drop.
pub struct PciDriverBinding {
    pub(super) pci_lease: iommu::PciFunctionLease,
    pub(super) target: PciDeviceTarget,
    pub(super) pcie_cap_present: bool,
    pub(super) bars: PciBarTable,
    pub(super) msix_guard: Option<iommu::PciMsixCapability>,
    pub(super) dma_buf: Option<DriverDmaBuffer>,
    pub(super) iommu_guard: Option<iommu::DriverPciIsolationGuard>,
    pub(super) msi_lease: Option<iommu::DriverMsiLease>,
    pub(super) mmio_writes: u64,
    pub(super) torn_down: bool,
}

impl PciDriverBinding {
    pub(crate) fn attach(
        manifest: &DriverManifest,
        spec: Option<PciGrantSpec>,
    ) -> Result<Option<Self>, String> {
        let Some(spec) = spec else {
            return Ok(None);
        };
        let DeviceMatch::Pci {
            vendor_id,
            device_id,
        } = manifest.device
        else {
            return Err(String::from("PCI capability requires DeviceMatch::Pci"));
        };
        let target =
            iommu::probe_unclaimed_pci_device(spec.bus, spec.dev, spec.func, vendor_id, device_id)?;
        // Reserve exclusive BDF ownership BEFORE touching PCI_COMMAND, BARs, or IOMMU.
        let mut pci_lease = iommu::PciFunctionLease::acquire(target)?;
        // Always discover any PCIe MSI-X Table/PBA BAR layout independently of `spec.irq` or MSI
        // selection so no Ring-3 PciMmio binding can ever map or touch kernel-owned MSI-X regions.
        let msix_guard = iommu::probe_pci_msix_capability(&pci_lease)?;
        let mut bars = PciBarTable::new();
        for (bar_index, max_bytes, allow_write) in spec.mmio_bars {
            let probed = iommu::probe_unclaimed_pci_bar_mmio(&pci_lease, bar_index)?;
            let bar_size = usize::try_from(probed.size).unwrap_or(usize::MAX);
            let effective_len = bar_size.min(max_bytes);
            if effective_len < 4 {
                return Err(format_pci_bar_err(
                    PciBarErrKind::TooSmall(effective_len),
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
            if let Some(msix) = msix_guard
                && msix.overlaps_bar_range(bar_index, 0, effective_len as u64)
            {
                return Err(format_pci_bar_err(
                    PciBarErrKind::MsixOverlap(effective_len),
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
            ring0::map_mmio_uc(probed.phys_base, effective_len as u64).map_err(|e| {
                format_pci_bar_err(
                    PciBarErrKind::MapFailed {
                        phys_base: probed.phys_base,
                        err: e,
                    },
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                )
            })?;
            if !bars.insert(MappedPciBarEntry {
                bar_index,
                phys_base: probed.phys_base,
                effective_len,
                allow_write,
            }) {
                return Err(format_pci_bar_err(
                    PciBarErrKind::Duplicate,
                    target.bus,
                    target.dev,
                    target.func,
                    bar_index,
                ));
            }
        }
        let (dma_buf, iommu_guard, msi_lease) = if let Some(dma_bytes) = spec.dma_bytes {
            let buf = DriverDmaBuffer::alloc_zeroed_pages(dma_bytes)?;
            let q_flag = buf.quarantine_flag();
            let mut guard = match iommu::DriverPciIsolationGuard::attach_for_driver_with_quarantine(
                &pci_lease,
                buf.phys_addr(),
                dma_bytes,
                move |_, _, _| {
                    // Marks `buf` quarantined BEFORE `Err` unwinds on `AttachRollbackFailed` so
                    // `Drop for DriverDmaBuffer` never deallocates quarantined physical pages.
                    q_flag.store(true, Ordering::Release);
                },
            ) {
                Ok(g) => g,
                Err(err) => {
                    if buf.is_quarantined() || iommu::is_quarantined() {
                        pci_lease.quarantine_forever();
                    }
                    return Err(err);
                }
            };
            let msi = if spec.irq {
                match iommu::DriverMsiLease::attach(&pci_lease, &guard) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        if err.is_quarantined() {
                            let _ = guard.quarantine_unverified_drain();
                            buf.quarantine_forever();
                            pci_lease.quarantine_forever();
                        } else {
                            let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
                            if outcome.summary.ram_disposition == RamDisposition::Reusable
                                && !iommu::is_quarantined()
                            {
                                buf.release_reusable();
                            } else {
                                buf.quarantine_forever();
                                pci_lease.quarantine_forever();
                            }
                        }
                        return Err(err.into_message());
                    }
                }
            } else {
                None
            };
            guard.enable_bus_master_no_intx();
            (Some(buf), Some(guard), msi)
        } else if spec.irq {
            let mut guard =
                match iommu::DriverPciIsolationGuard::attach_zero_dma_for_driver(&pci_lease) {
                    Ok(g) => g,
                    Err(err) => {
                        if iommu::is_quarantined() {
                            pci_lease.quarantine_forever();
                        }
                        return Err(err);
                    }
                };
            let msi = match iommu::DriverMsiLease::attach(&pci_lease, &guard) {
                Ok(m) => m,
                Err(err) => {
                    if err.is_quarantined() {
                        let _ = guard.quarantine_unverified_drain();
                        pci_lease.quarantine_forever();
                    } else {
                        let outcome = guard.release_with_reset(TeardownReset::QuiesceOnly);
                        if outcome.summary.ram_disposition != RamDisposition::Reusable
                            || iommu::is_quarantined()
                        {
                            pci_lease.quarantine_forever();
                        }
                    }
                    return Err(err.into_message());
                }
            };
            guard.enable_bus_master_no_intx();
            (None, Some(guard), Some(msi))
        } else {
            iommu::set_pci_driver_mmio_only(&pci_lease, true);
            (None, None, None)
        };
        let pcie_cap_present = iommu::pci_has_pcie_cap(&pci_lease);
        Ok(Some(Self {
            pci_lease,
            target,
            pcie_cap_present,
            bars,
            msix_guard,
            dma_buf,
            iommu_guard,
            msi_lease,
            mmio_writes: 0,
            torn_down: false,
        }))
    }

    pub(super) fn poll_pci_irq(&self, bus: u8, dev: u8, func: u8) -> Result<u32, i64> {
        if self.torn_down || self.iommu_guard.is_none() {
            return Err(EACCES);
        }
        let Some(msi) = self.msi_lease.as_ref() else {
            return Err(EACCES);
        };
        if msi.bdf() != (bus, dev, func) {
            return Err(EACCES);
        }
        Ok(msi.poll_count())
    }

    pub fn active_iommu_bdf(&self) -> Option<(u8, u8, u8)> {
        if self.torn_down || self.iommu_guard.is_none() || self.dma_buf.is_none() {
            return None;
        }
        let bdf = (self.target.bus, self.target.dev, self.target.func);
        (iommu::active_driver_domain_bdf() == Some(bdf)).then_some(bdf)
    }

    pub(crate) fn has_pending_irq(&self) -> bool {
        !self.torn_down
            && self
                .msi_lease
                .as_ref()
                .is_some_and(iommu::DriverMsiLease::has_pending)
    }

    pub(crate) fn has_active_iommu(&self) -> bool {
        !self.torn_down && self.iommu_guard.is_some()
    }

    pub(crate) fn has_iommu_fault(&self) -> bool {
        !self.torn_down
            && self
                .iommu_guard
                .as_ref()
                .is_some_and(|g| g.has_io_page_fault_for(self.target.to_func_info().devid()))
    }

    pub(super) fn cfg_read32(&self, bus: u8, dev: u8, func: u8, offset: u32) -> Result<u32, i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        GrantTable::validate_pci_cfg_offset(offset)?;
        Ok(iommu::read_leased_pci_cfg32(&self.pci_lease, offset as u8))
    }

    pub(super) fn mmio_read(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        req: PciMmioReq,
    ) -> Result<u64, i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        let addr = self.bars.validate_mmio(bar_index, req, false)?;
        if let Some(msix) = self.msix_guard
            && msix.overlaps_bar_range(bar_index, u64::from(req.offset), u64::from(req.width))
        {
            return Err(EACCES);
        }
        let val = unsafe {
            match req.width {
                1 => u64::from(read_volatile(addr as *const u8)),
                2 => u64::from(read_volatile(addr as *const u16)),
                4 => u64::from(read_volatile(addr as *const u32)),
                8 => read_volatile(addr as *const u64),
                _ => return Err(EACCES),
            }
        };
        Ok(val)
    }

    pub(super) fn mmio_write(
        &mut self,
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        req: PciMmioReq,
    ) -> Result<(), i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        let addr = self.bars.validate_mmio(bar_index, req, true)?;
        if let Some(msix) = self.msix_guard
            && msix.overlaps_bar_range(bar_index, u64::from(req.offset), u64::from(req.width))
        {
            return Err(EACCES);
        }
        self.mmio_writes = self.mmio_writes.saturating_add(1);
        fence(Ordering::SeqCst);
        unsafe {
            match req.width {
                1 => write_volatile(addr as *mut u8, req.value as u8),
                2 => write_volatile(addr as *mut u16, req.value as u16),
                4 => write_volatile(addr as *mut u32, req.value as u32),
                8 => write_volatile(addr as *mut u64, req.value),
                _ => return Err(EACCES),
            }
        }
        Ok(())
    }

    pub(super) fn dma_info(&self, bus: u8, dev: u8, func: u8) -> Result<PciDmaInfo, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_ref() else {
            return Err(EACCES);
        };
        Ok(PciDmaInfo {
            iova_base: DRIVER_DMA_IOVA_BASE,
            mapped_bytes: buf.bytes as u64,
            bdf_devid: self.target.to_func_info().devid(),
            flags: 1,
        })
    }

    pub(super) fn dma_write(
        &mut self,
        bus: u8,
        dev: u8,
        func: u8,
        offset: usize,
        data: &[u8],
    ) -> Result<usize, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_mut() else {
            return Err(EACCES);
        };
        let end = offset.checked_add(data.len()).ok_or(EACCES)?;
        if end > buf.bytes {
            return Err(EACCES);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.add(offset), data.len());
        }
        fence(Ordering::SeqCst);
        Ok(data.len())
    }

    pub(super) fn dma_read(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
        offset: usize,
        out: &mut [u8],
    ) -> Result<usize, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_ref() else {
            return Err(EACCES);
        };
        let end = offset.checked_add(out.len()).ok_or(EACCES)?;
        if end > buf.bytes {
            return Err(EACCES);
        }
        fence(Ordering::SeqCst);
        unsafe {
            core::ptr::copy_nonoverlapping(buf.ptr.add(offset), out.as_mut_ptr(), out.len());
        }
        Ok(out.len())
    }

    pub fn teardown(&mut self, abnormal_termination: bool) -> PciTeardownTelemetry {
        if self.torn_down {
            return PciTeardownTelemetry::default();
        }
        self.torn_down = true;
        // Disable PCI MSI hardware generation and verify disable/mask readbacks BEFORE quiescing
        // or detaching IOMMU; an unverified MSI disable forces full domain + slot quarantine.
        let mut msi_lease = self.msi_lease.take();
        let msi_silenced = match msi_lease.as_mut() {
            Some(msi) => msi.silence_hardware(&self.pci_lease),
            None => true,
        };
        if let Some(guard) = self.iommu_guard.take() {
            let io_page_fault = guard.has_io_page_fault_for(self.target.to_func_info().devid());
            let kernel_verified_legacy_idle = if msi_silenced
                && !self.pcie_cap_present
                && self.mmio_writes > 0
                && !abnormal_termination
            {
                let bar0 = self.bars.get(0).map(|b| (b.phys_base, b.effective_len));
                iommu::verify_legacy_pci_dma_idle(&self.pci_lease, bar0, 50)
            } else {
                false
            };
            let evidence = if !msi_silenced {
                cranos_runtime::iommu_domain::LegacyDrainEvidence::Unverified
            } else {
                classify_driver_drain_evidence(
                    self.pcie_cap_present,
                    self.mmio_writes,
                    abnormal_termination,
                    kernel_verified_legacy_idle,
                )
            };
            let outcome = match driver_teardown_action(evidence) {
                DriverTeardownAction::QuarantineUnverifiedDrain => {
                    guard.quarantine_unverified_drain()
                }
                DriverTeardownAction::QuiesceAndRelease => {
                    let reset = if self.target.flr_supported {
                        TeardownReset::FlrSupportedFuncs
                    } else {
                        TeardownReset::QuiesceOnly
                    };
                    guard.release_with_reset(reset)
                }
            };
            let reusable = outcome.summary.ram_disposition == RamDisposition::Reusable;
            if let Some(buf) = self.dma_buf.take() {
                if reusable {
                    buf.release_reusable();
                } else {
                    buf.quarantine_forever();
                }
            }
            let quarantined = !reusable || !msi_silenced || iommu::is_quarantined();
            if quarantined {
                self.pci_lease.quarantine_forever();
            }
            if let Some(msi) = msi_lease {
                let _ = msi.finish(&self.pci_lease, quarantined);
            }
            if outcome.summary.evt_count > 0 {
                kprintln!(
                    "[iommu] PCI {:02x}:{:02x}.{} teardown evt_count={} io_page_fault={} first_evt={:x?}",
                    self.target.bus,
                    self.target.dev,
                    self.target.func,
                    outcome.summary.evt_count,
                    io_page_fault,
                    outcome.summary.first_evt
                );
            }
            PciTeardownTelemetry {
                had_iommu: true,
                evt_count: outcome.summary.evt_count,
                io_page_fault,
                quarantined,
                ram_reusable: reusable,
                cmd_restored: outcome.summary.cmd_restored,
                flr_attempted: outcome.summary.flr_attempted,
                flr_ok: outcome.summary.flr_ok,
            }
        } else {
            if let Some(msi) = msi_lease {
                let _ = msi.finish(&self.pci_lease, true);
                self.pci_lease.quarantine_forever();
            }
            iommu::set_pci_driver_mmio_only(&self.pci_lease, false);
            if let Some(buf) = self.dma_buf.take() {
                buf.release_reusable();
            }
            PciTeardownTelemetry::default()
        }
    }
}

impl Drop for PciDriverBinding {
    fn drop(&mut self) {
        let _ = self.teardown(true);
    }
}

pub(crate) struct UsbInterfaceQuiesceGuard(Vec<(u64, u8)>);

impl UsbInterfaceQuiesceGuard {
    pub(crate) fn new(pinned: Vec<(u64, u8)>) -> Self {
        Self(pinned)
    }
}

impl Drop for UsbInterfaceQuiesceGuard {
    fn drop(&mut self) {
        for &(instance_id, iface) in &self.0 {
            xhci::generic_usb_quiesce_interface(instance_id, iface);
        }
    }
}

pub(super) struct TrialUsbClaimGuard(pub(super) bool);

impl TrialUsbClaimGuard {
    pub(super) fn acquire(pinned: &[(u64, u8)]) -> Self {
        if !pinned.is_empty() {
            assign_copy_slice_reusing_capacity(&mut HOST.lock().active_trial_usb, pinned);
            Self(true)
        } else {
            Self(false)
        }
    }
}

impl Drop for TrialUsbClaimGuard {
    fn drop(&mut self) {
        if self.0 {
            HOST.lock().active_trial_usb.clear();
        }
    }
}

pub(crate) fn check_trial_usb_free(requested: &[(u64, u8)]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    let host = HOST.lock();
    for &(inst, iface) in requested {
        if host.active_trial_usb.contains(&(inst, iface)) {
            return Err(format_usb_iface_claimed_err(inst, iface, None));
        }
    }
    Ok(())
}

pub(crate) fn installed_manifest_for_service(name: &str) -> Option<DriverManifest> {
    HOST.lock().registry.installed(name).cloned()
}

pub(crate) fn record_service_receipt(
    action: &str,
    manifest: &DriverManifest,
    ok: bool,
    fault_vector: Option<u64>,
    detail: String,
) {
    HOST.lock()
        .registry
        .record_runtime_receipt(action, manifest, ok, fault_vector, detail);
}

pub(super) async fn run_driver_once(
    manifest: &DriverManifest,
    elf: &[u8],
    args: Vec<String>,
    time_budget_ns: u64,
    iommu_ok: bool,
) -> Result<DriverRunOutcome, String> {
    let grants = GrantTable::from_manifest_with_usb_resolver(
        manifest,
        iommu_ok,
        xhci::resolve_unique_generic_usb,
    )?;
    let pinned_usb = grants.pinned_usb_interfaces();
    crate::driver_service::check_usb_interfaces_available(&pinned_usb)?;
    let _trial_usb_claim = TrialUsbClaimGuard::acquire(&pinned_usb);
    let pci_spec = grants.pci_grant_spec();
    let _usb_quiesce = UsbInterfaceQuiesceGuard::new(pinned_usb);
    let cfg = WorkerConfig {
        args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: DEFAULT_MEMORY_LIMIT,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns,
        depth: 0,
    };
    let mut proc = HeadlessProcess::load_with_grants(elf, cfg, grants)?;
    let pci_binding = PciDriverBinding::attach(manifest, pci_spec)?;
    proc.attach_pci_binding(pci_binding);
    crate::worker::run_loaded_driver(proc, Workspace::default()).await
}
