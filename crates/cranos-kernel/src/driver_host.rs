//! Kernel Ring-3 driver host, capability mediation, fault recovery, and persistent two-bank
//! registry (Track F Stage 4, extends #2).
//!
//! Drivers execute inside isolated Ring-3 `HeadlessProcess` address spaces with private PML4 page
//! tables and LAPIC preemption. Device authority is mediated exclusively through `INT 0x81`
//! `SYS_DRV_OP` against a kernel-owned [`GrantTable`], unconditionally revoked on exit, fault,
//! timeout, or cancellation. PCI DMA capabilities fail closed unless an active per-driver hardware
//! IOMMU isolation domain exists.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::sync::Arc;
use alloc::{
    collections::{BTreeMap, VecDeque},
    format,
    string::String,
    vec,
    vec::Vec,
};
use core::ptr::{null_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DRV_OP_DMA_REQUEST, DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL,
    DRV_OP_PCI_CFG_READ, DRV_OP_PCI_DMA_INFO, DRV_OP_PCI_DMA_READ, DRV_OP_PCI_DMA_WRITE,
    DRV_OP_PCI_MMIO_READ, DRV_OP_PCI_MMIO_WRITE, DRV_OP_REG_READ, DRV_OP_REG_WRITE,
    DRV_OP_SVC_POLL_REQ, DRV_OP_SVC_REPLY, DRV_OP_USB_BULK_IN, DRV_OP_USB_BULK_OUT,
    DRV_OP_USB_CONTROL, DRV_OP_USB_DESC, DRV_OP_USB_RESET_EP, DeviceMatch, DriverCapability,
    DriverLaunchMode, DriverManifest, DriverRegistry, DriverStoreIo, GRANT_INFO_WIRE_LEN,
    GrantHandle, GrantTable, HID_REPORT_WIRE_LEN, HidQueue, HidReport, IrqGrantTarget,
    MAX_DRIVER_GRANTS, MAX_RECEIPT_DETAIL_BYTES, MappedPciBarEntry, PCI_DMA_BUF_HDR_LEN,
    PCI_MMIO_REQ_WIRE_LEN, PciBarTable, PciDmaBufHeader, PciDmaInfo, PciGrantSpec, PciMmioReq,
    SIM_REG_COUNT, SimDevice, SimFaultMode, USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN,
    USB_EP_DESC_WIRE_LEN, USB_IFACE_DESC_HDR_LEN, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN,
    USB_MAX_IFACE_EPS, USB_MAX_SYSCALL_TIMEOUT_MS, UsbBulkReqHeader, UsbControlReqHeader,
    driver_elf_filename, hex_decode_into, hex_encode_into, persist_registry_to,
    restore_registry_from, truncate_utf8_bytes,
};
use cranos_runtime::driver_service::{
    SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, ServiceChannel, ServiceIpcHeader,
};
use cranos_runtime::iommu_domain::{
    DRIVER_DMA_IOVA_BASE, DriverTeardownAction, PciDeviceTarget, RamDisposition, TeardownReset,
    classify_driver_drain_evidence, driver_teardown_action,
};
use cranos_runtime::worker::{
    DEFAULT_MEMORY_LIMIT, EACCES, EAGAIN, EFAULT, EINVAL, ENOENT, ENOSPC, WORKER_IMAGE_LIMIT,
    Workspace,
};

use crate::process::{self, Space};
use crate::ring0;
use crate::sync::SpinMutex;
use crate::worker::{DriverRunOutcome, HeadlessProcess, WorkerConfig};
use crate::{build_service, cpu, fat32, iommu, kprintln, xhci};

pub(crate) const MAX_DRIVER_ELF_BYTES: usize = 16 << 20;
const MAX_PENDING_TRIALS: usize = 8;
const MAX_PENDING_TRIAL_BYTES: usize = 32 << 20;
const DEFAULT_DRIVER_TIME_BUDGET_NS: u64 = 15_000_000_000;
const MAX_FAULT_ROUNDS: u32 = 200;

#[derive(Clone, Debug)]
struct PendingTrial {
    manifest: DriverManifest,
    elf: Vec<u8>,
}

#[derive(Clone, Debug)]
struct BootProbeTarget {
    name: String,
    revision: u32,
    elf_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
struct BootProbeResult {
    name: String,
    revision: u32,
    elf_sha256: String,
    ok: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    granted_ops: u64,
    active_grants_after: usize,
    detail: String,
}

impl BootProbeResult {
    fn failed(manifest: &DriverManifest, elf_sha256: String, detail: String) -> Self {
        Self {
            name: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256,
            ok: false,
            exit_code: -1,
            fault_vector: None,
            granted_ops: 0,
            active_grants_after: 0,
            detail: truncate_utf8_bytes(&detail, MAX_RECEIPT_DETAIL_BYTES),
        }
    }
}

struct Fat32DriverStoreIo;

impl DriverStoreIo for Fat32DriverStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, max_bytes) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

/// RAII guard guaranteeing a fault-injected [`SimDevice`] is always reset on early error, loop
/// exit, or async cancellation drop.
struct SimFaultResetGuard {
    device_id: u32,
    armed: bool,
}

impl SimFaultResetGuard {
    fn inject(device_id: u32, mode: SimFaultMode) -> Self {
        let mut host = HOST.lock();
        host.ensure_default_sim();
        host.sim_devices
            .entry(device_id)
            .or_insert_with(|| SimDevice::new(device_id))
            .inject_fault(mode);
        Self {
            device_id,
            armed: true,
        }
    }

    fn reset_now(mut self) {
        self.do_reset();
    }

    fn do_reset(&mut self) {
        if self.armed {
            self.armed = false;
            let mut host = HOST.lock();
            if let Some(dev) = host.sim_devices.get_mut(&self.device_id) {
                dev.reset();
            }
        }
    }
}

impl Drop for SimFaultResetGuard {
    fn drop(&mut self) {
        self.do_reset();
    }
}

struct DriverHostState {
    sim_devices: BTreeMap<u32, SimDevice>,
    hid_queue: HidQueue,
    registry: DriverRegistry,
    active_bank: Option<usize>,
    pending_trials: BTreeMap<String, PendingTrial>,
    pending_trial_order: VecDeque<String>,
    pending_trial_bytes: usize,
    boot_restored: Vec<BootProbeResult>,
    boot_probe_queue: VecDeque<BootProbeTarget>,
    active_trial_usb: Vec<(u64, u8)>,
    sim_initialized: bool,
}

impl DriverHostState {
    const fn new() -> Self {
        Self {
            sim_devices: BTreeMap::new(),
            hid_queue: HidQueue::new(),
            registry: DriverRegistry::new(),
            active_bank: None,
            pending_trials: BTreeMap::new(),
            pending_trial_order: VecDeque::new(),
            pending_trial_bytes: 0,
            boot_restored: Vec::new(),
            boot_probe_queue: VecDeque::new(),
            active_trial_usb: Vec::new(),
            sim_initialized: false,
        }
    }

    fn ensure_default_sim(&mut self) {
        if !self.sim_initialized {
            self.sim_initialized = true;
            self.sim_devices
                .entry(1)
                .or_insert_with(|| SimDevice::new(1));
        }
    }

    fn remove_pending_trial(&mut self, name: &str) {
        if let Some(old) = self.pending_trials.remove(name) {
            self.pending_trial_bytes = self.pending_trial_bytes.saturating_sub(old.elf.len());
        }
        self.pending_trial_order.retain(|n| n != name);
        self.registry.clear_trial(name);
    }

    fn record_trial_outcome(
        &mut self,
        manifest: &DriverManifest,
        elf: Vec<u8>,
        iommu_ok: bool,
        passed: bool,
        fault_vector: Option<u64>,
        detail: String,
    ) {
        self.remove_pending_trial(&manifest.name);
        let accepted = self
            .registry
            .record_trial(manifest, iommu_ok, passed, fault_vector, detail)
            .is_ok()
            && passed
            && fault_vector.is_none();
        if !accepted {
            return;
        }
        if elf.len() > MAX_PENDING_TRIAL_BYTES {
            self.registry.clear_trial(&manifest.name);
            return;
        }
        while self.pending_trials.len() >= MAX_PENDING_TRIALS
            || self.pending_trial_bytes.saturating_add(elf.len()) > MAX_PENDING_TRIAL_BYTES
        {
            let Some(evicted) = self.pending_trial_order.pop_front() else {
                break;
            };
            self.remove_pending_trial(&evicted);
        }
        self.pending_trial_bytes = self.pending_trial_bytes.saturating_add(elf.len());
        self.pending_trial_order.push_back(manifest.name.clone());
        self.pending_trials.insert(
            manifest.name.clone(),
            PendingTrial {
                manifest: manifest.clone(),
                elf,
            },
        );
    }
}

#[derive(Default)]
struct DriverJobReport {
    cancelled: bool,
    error: Option<String>,
    name: String,
    revision: u32,
    elf_sha256: String,
    passed: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    fault_rip: u64,
    granted_ops: u64,
    unauthorized_attempts: u64,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    fault_rounds_completed: u32,
    crash_recoveries: u32,
    sim_resets: u64,
    stdout: String,
    stderr: String,
    cpu_ns: u64,
    syscalls: u64,
    peak_bytes: usize,
    iommu_had_domain: bool,
    iommu_evt_count: u32,
    iommu_io_page_fault: bool,
    iommu_quarantined: bool,
    iommu_ram_reusable: bool,
    iommu_cmd_restored: bool,
    iommu_flr_attempted: usize,
    iommu_flr_ok: bool,
}

impl DriverJobReport {
    fn cancelled() -> Self {
        Self {
            cancelled: true,
            exit_code: -1,
            ..Self::default()
        }
    }

    fn failed(name: String, revision: u32, elf_sha256: String, error: String) -> Self {
        Self {
            error: Some(error),
            name,
            revision,
            elf_sha256,
            exit_code: -1,
            ..Self::default()
        }
    }

    fn from_outcome(
        manifest: DriverManifest,
        elf_sha256: String,
        passed: bool,
        out: DriverRunOutcome,
        stdout: String,
    ) -> Self {
        Self {
            name: manifest.name,
            revision: manifest.revision,
            elf_sha256,
            passed,
            exit_code: out.worker.exit_code,
            fault_vector: out.worker.fault_vector,
            fault_rip: out.worker.fault_rip,
            granted_ops: out.granted_ops,
            unauthorized_attempts: out.unauthorized_attempts,
            total_revoked: out.total_revoked,
            active_grants_after: out.active_grants_after,
            leaked_bytes: out.leaked_bytes,
            stdout,
            stderr: String::from_utf8_lossy(&out.worker.stderr).into_owned(),
            cpu_ns: out.worker.cpu_ns,
            syscalls: out.worker.syscalls,
            peak_bytes: out.worker.peak_bytes,
            iommu_had_domain: out.pci_teardown.had_iommu,
            iommu_evt_count: out.pci_teardown.evt_count,
            iommu_io_page_fault: out.pci_teardown.io_page_fault,
            iommu_quarantined: out.pci_teardown.quarantined,
            iommu_ram_reusable: out.pci_teardown.ram_reusable,
            iommu_cmd_restored: out.pci_teardown.cmd_restored,
            iommu_flr_attempted: out.pci_teardown.flr_attempted,
            iommu_flr_ok: out.pci_teardown.flr_ok,
            ..Self::default()
        }
    }
}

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

struct DriverDmaBuffer {
    ptr: *mut u8,
    layout: Layout,
    bytes: usize,
    quarantined: Arc<AtomicBool>,
}

unsafe impl Send for DriverDmaBuffer {}

impl DriverDmaBuffer {
    fn alloc_zeroed_pages(bytes: usize) -> Result<Self, String> {
        let layout = Layout::from_size_align(bytes, 4096)
            .map_err(|_| format!("invalid driver DMA buffer layout ({bytes} B)"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format!("failed to allocate {bytes} B 4 KiB-aligned driver DMA buffer"));
        }
        Ok(Self {
            ptr,
            layout,
            bytes,
            quarantined: Arc::new(AtomicBool::new(false)),
        })
    }

    fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    fn quarantine_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.quarantined)
    }

    fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    fn release_reusable(mut self) {
        if !self.ptr.is_null() && !self.is_quarantined() {
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = null_mut();
        }
    }

    fn quarantine_forever(mut self) {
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
    pci_lease: iommu::PciFunctionLease,
    target: PciDeviceTarget,
    pcie_cap_present: bool,
    bars: PciBarTable,
    msix_guard: Option<iommu::PciMsixCapability>,
    dma_buf: Option<DriverDmaBuffer>,
    iommu_guard: Option<iommu::DriverPciIsolationGuard>,
    msi_lease: Option<iommu::DriverMsiLease>,
    mmio_writes: u64,
    torn_down: bool,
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
        let target = iommu::probe_unclaimed_pci_device(
            spec.bus, spec.dev, spec.func, vendor_id, device_id,
        )?;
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
                return Err(format!(
                    "PCI {:02x}:{:02x}.{} BAR{bar_index} effective length {effective_len} too small",
                    target.bus, target.dev, target.func
                ));
            }
            if let Some(msix) = msix_guard
                && msix.overlaps_bar_range(bar_index, 0, effective_len as u64)
            {
                return Err(format!(
                    "PCI {:02x}:{:02x}.{} PciMmio BAR{bar_index} ({effective_len:#x} B) overlaps kernel-managed MSI-X table/PBA",
                    target.bus, target.dev, target.func
                ));
            }
            ring0::map_mmio_uc(probed.phys_base, effective_len as u64).map_err(|e| {
                format!(
                    "map PCI {:02x}:{:02x}.{} BAR{bar_index} @{:#x}: {e}",
                    target.bus, target.dev, target.func, probed.phys_base
                )
            })?;
            if !bars.insert(MappedPciBarEntry {
                bar_index,
                phys_base: probed.phys_base,
                effective_len,
                allow_write,
            }) {
                return Err(format!(
                    "duplicate or invalid PCI {:02x}:{:02x}.{} BAR{bar_index}",
                    target.bus, target.dev, target.func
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
            let mut guard = match iommu::DriverPciIsolationGuard::attach_zero_dma_for_driver(&pci_lease)
            {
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

    fn poll_pci_irq(&self, bus: u8, dev: u8, func: u8) -> Result<u32, i64> {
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

    fn cfg_read32(&self, bus: u8, dev: u8, func: u8, offset: u32) -> Result<u32, i64> {
        if self.torn_down || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        GrantTable::validate_pci_cfg_offset(offset)?;
        Ok(iommu::read_leased_pci_cfg32(&self.pci_lease, offset as u8))
    }

    fn mmio_read(&self, bus: u8, dev: u8, func: u8, bar_index: u8, req: PciMmioReq) -> Result<u64, i64> {
        if self.torn_down || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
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

    fn mmio_write(
        &mut self,
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        req: PciMmioReq,
    ) -> Result<(), i64> {
        if self.torn_down || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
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

    fn dma_info(&self, bus: u8, dev: u8, func: u8) -> Result<PciDmaInfo, i64> {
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

    fn dma_write(&mut self, bus: u8, dev: u8, func: u8, offset: usize, data: &[u8]) -> Result<usize, i64> {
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

    fn dma_read(&self, bus: u8, dev: u8, func: u8, offset: usize, out: &mut [u8]) -> Result<usize, i64> {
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
            let kernel_verified_legacy_idle =
                if msi_silenced && !self.pcie_cap_present && self.mmio_writes > 0 && !abnormal_termination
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

/// RAII guard stopping any in-flight Bulk IN TRBs and clearing buffered RX bytes on pinned USB
/// interfaces when a Ring-3 driver exits, faults, or is cancelled mid-transfer.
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

struct TrialUsbClaimGuard(Vec<(u64, u8)>);

impl TrialUsbClaimGuard {
    fn acquire(pinned: Vec<(u64, u8)>) -> Self {
        if !pinned.is_empty() {
            HOST.lock().active_trial_usb = pinned.clone();
        }
        Self(pinned)
    }
}

impl Drop for TrialUsbClaimGuard {
    fn drop(&mut self) {
        if !self.0.is_empty() {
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
            return Err(format!(
                "USB interface (instance={inst}, iface={iface}) currently claimed by an active driver trial"
            ));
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

async fn run_driver_once(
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
    let _trial_usb_claim = TrialUsbClaimGuard::acquire(pinned_usb.clone());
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

static HOST: SpinMutex<DriverHostState> = SpinMutex::new(DriverHostState::new());
static DRIVER_SLOT: std::sync::Mutex<crate::build_job::Slot<DriverJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

fn driver_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<DriverJobReport>> {
    DRIVER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns kernel-authoritative `(revision, elf_sha256, source_sha256, is_pci)` for a passing
/// pending driver trial so `dev_loop` can enforce `AutonomyPolicy` without trusting caller JSON.
pub(crate) fn pending_trial_info(name: &str) -> Option<(u32, [u8; 32], Option<[u8; 32]>, bool)> {
    let host = HOST.lock();
    let pending = host.pending_trials.get(name)?;
    let is_pci = matches!(pending.manifest.device, DeviceMatch::Pci { .. });
    Some((
        pending.manifest.revision,
        pending.manifest.elf_sha256,
        pending.manifest.source_sha256,
        is_pci,
    ))
}

/// Returns whether an installed persistent driver with `name` targets a PCI device.
pub(crate) fn installed_driver_is_pci(name: &str) -> bool {
    let host = HOST.lock();
    host.registry
        .installed(name)
        .is_some_and(|m| matches!(m.device, DeviceMatch::Pci { .. }))
}

/// Returns `(passed, elf_sha256, detail)` once trial job `id` has finished, or `None` if still
/// running or unknown.
pub(crate) fn completed_trial_summary(id: u64) -> Option<(bool, [u8; 32], String)> {
    let slot = driver_slot();
    if slot.running_id() == Some(id) {
        return None;
    }
    let receipt = slot.lookup(id)?;
    let rep = receipt.result()?;
    let sha = hex_decode_32(&rep.elf_sha256).unwrap_or([0; 32]);
    let detail = if rep.passed {
        format!(
            "trial id={id} passed exit={} ops={} leaked={}",
            rep.exit_code, rep.granted_ops, rep.leaked_bytes
        )
    } else {
        format!(
            "trial id={id} failed exit={} fault={:?} {}",
            rep.exit_code,
            rep.fault_vector,
            rep.error.as_deref().unwrap_or("")
        )
    };
    Some((rep.passed, sha, detail))
}

/// Returns whether ACPI AMD-Vi or Intel VT-d IOMMU hardware is present and not quarantined.
pub fn iommu_hw_present() -> bool {
    iommu::hw_present()
}

/// Returns whether this host can attach a live 4 KiB per-driver hardware IOMMU isolation domain.
pub fn iommu_pci_isolatable() -> bool {
    iommu::pci_isolatable()
}

/// Returns whether a dedicated per-driver hardware IOMMU DMA isolation domain is currently active.
pub fn iommu_driver_domain_active() -> bool {
    iommu::active_driver_domain_bdf().is_some()
}

/// Enqueues a mediated nonessential USB HID report from kernel xHCI without exposing raw MMIO/DMA.
pub fn push_hid_report(report: HidReport) {
    HOST.lock().hid_queue.push(report);
}

fn write_sha256_hex(out: &mut String, digest: &[u8; 32]) {
    let mut hex = [0u8; 64];
    let _ = hex_encode_into(digest, &mut hex);
    if let Ok(s) = core::str::from_utf8(&hex) {
        out.push_str(s);
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut raw = vec![0u8; bytes.len() * 2];
    let _ = hex_encode_into(bytes, &mut raw);
    String::from_utf8(raw).unwrap_or_default()
}

fn hex_decode_32(text: &str) -> Result<[u8; 32], String> {
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        return Err(String::from("expected 64-character hex SHA-256 digest"));
    }
    let mut out = [0u8; 32];
    match hex_decode_into(trimmed, &mut out) {
        Some(32) => Ok(out),
        _ => Err(String::from("invalid hex digit in SHA-256 digest")),
    }
}

fn persist_staged_registry(
    mut staged_registry: DriverRegistry,
    clear_pending_for: Option<&str>,
) -> Result<(), String> {
    let active_bank = HOST.lock().active_bank;
    let mut io = Fat32DriverStoreIo;
    let new_bank = persist_registry_to(&mut io, active_bank, &mut staged_registry)?;
    let mut host = HOST.lock();
    host.registry = staged_registry;
    host.active_bank = Some(new_bank);
    if let Some(name) = clear_pending_for {
        host.remove_pending_trial(name);
    }
    Ok(())
}

/// Handles `INT 0x81` `SYS_DRV_OP` for an isolated Ring-3 driver process.
#[allow(clippy::too_many_arguments)]
pub fn handle_syscall(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    service_ipc: Option<&mut ServiceChannel>,
    yield_slice: &mut bool,
    space: &mut Space,
    handle_raw: u64,
    op: u64,
    arg0: u64,
    arg1: u64,
) -> i64 {
    match op {
        DRV_OP_INFO => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let mut scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
            let len = grants.encode_active_grants_into(&mut scratch).unwrap_or(0);
            crate::worker::write_sized_reply(space, &scratch[..len], arg0, arg1)
        }
        DRV_OP_REG_READ => {
            let Ok(reg) = u16::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_read(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.read_reg(reg) {
                    Ok(v) => i64::from(v),
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_REG_WRITE => {
            let (Ok(reg), Ok(val)) = (u16::try_from(arg0), u32::try_from(arg1)) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_write(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.write_reg(reg, val) {
                    Ok(()) => 0,
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_IRQ_POLL => match grants.authorize_irq_target(GrantHandle(handle_raw)) {
            Ok(IrqGrantTarget::Sim(dev_id)) => {
                let mut host = HOST.lock();
                host.ensure_default_sim();
                match host.sim_devices.get_mut(&dev_id) {
                    Some(dev) => i64::from(dev.poll_irq()),
                    None => ENOENT,
                }
            }
            Ok(IrqGrantTarget::Pci { bus, dev, func }) => {
                let Some(binding) = pci_binding.as_deref() else {
                    grants.record_unauthorized();
                    return EACCES;
                };
                match binding.poll_pci_irq(bus, dev, func) {
                    Ok(count) => i64::from(count),
                    Err(e) => {
                        grants.record_unauthorized();
                        e
                    }
                }
            }
            Err(e) => e,
        },
        DRV_OP_DMA_REQUEST => {
            let Ok(bytes) = usize::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let active_bdf = pci_binding.as_deref().and_then(PciDriverBinding::active_iommu_bdf);
            match grants.authorize_dma_for_bdf(GrantHandle(handle_raw), bytes, active_bdf) {
                Ok(_) => 0,
                Err(e) => e,
            }
        }
        DRV_OP_HID_POLL => {
            let (vid, pid, iface) = match grants.authorize_hid_poll(GrantHandle(handle_raw)) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Ok(cap) = usize::try_from(arg1) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            if cap < HID_REPORT_WIRE_LEN {
                return ENOSPC;
            }
            // Peek first so a faulting user pointer never drops a hardware report.
            let peeked = {
                let host = HOST.lock();
                host.hid_queue.peek_matching(vid, pid, iface)
            };
            let Some(rep) = peeked else {
                return 0;
            };
            if !space.write_user(arg0, &rep.encode()) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let _ = HOST.lock().hid_queue.pop_matching(vid, pid, iface);
            HID_REPORT_WIRE_LEN as i64
        }
        DRV_OP_USB_DESC => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_desc(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let Some(desc) = xhci::generic_usb_desc(instance_id, iface) else {
                return ENOENT;
            };
            let mut scratch = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
            let len = desc.encode_into(&mut scratch).unwrap_or(0);
            let reply = crate::worker::write_sized_reply(space, &scratch[..len], arg0, arg1);
            if reply >= 0 {
                grants.record_granted();
            } else if reply == EFAULT {
                grants.record_unauthorized();
            }
            reply
        }
        DRV_OP_USB_CONTROL => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_control(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Ok(req_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            if !(USB_CONTROL_HDR_LEN..=USB_CONTROL_HDR_LEN + USB_MAX_CONTROL_LEN)
                .contains(&req_len)
            {
                return EINVAL;
            }
            let Some(hdr_raw) = space.read_user(arg0, USB_CONTROL_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(hdr) = UsbControlReqHeader::decode(&hdr_raw) else {
                return EINVAL;
            };
            let w_len = usize::from(hdr.w_length());
            if w_len > USB_MAX_CONTROL_LEN || req_len != USB_CONTROL_HDR_LEN + w_len {
                return EINVAL;
            }
            let Some(data_va) = arg0.checked_add(USB_CONTROL_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let mut data_out = Vec::new();
            let mut data_in_buf = [0u8; USB_MAX_CONTROL_LEN];
            let data_in_len = if hdr.dir_in() {
                if !space.user_writable(data_va, w_len) {
                    grants.record_unauthorized();
                    return EFAULT;
                }
                w_len
            } else {
                if w_len > 0 {
                    let Some(bytes) = space.read_user(data_va, w_len) else {
                        grants.record_unauthorized();
                        return EFAULT;
                    };
                    data_out = bytes;
                }
                0
            };
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms = if hdr.timeout_ms == 0 {
                USB_MAX_SYSCALL_TIMEOUT_MS
            } else {
                hdr.timeout_ms.min(USB_MAX_SYSCALL_TIMEOUT_MS)
            } as u64;
            match xhci::generic_usb_control(
                instance_id,
                iface,
                hdr.setup,
                &data_out,
                &mut data_in_buf[..data_in_len],
                timeout_ms,
            ) {
                Ok(n) => {
                    if hdr.dir_in() && n > 0 && !space.write_user(data_va, &data_in_buf[..n]) {
                        grants.record_unauthorized();
                        return EFAULT;
                    }
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_BULK_OUT => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Ok(req_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            if !(USB_BULK_HDR_LEN..=USB_BULK_HDR_LEN + USB_MAX_BULK_LEN).contains(&req_len) {
                return EINVAL;
            }
            let Some(hdr_raw) = space.read_user(arg0, USB_BULK_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(hdr) = UsbBulkReqHeader::decode(&hdr_raw) else {
                return EINVAL;
            };
            let payload_len = req_len - USB_BULK_HDR_LEN;
            let Some(data_va) = arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let payload = if payload_len > 0 {
                let Some(bytes) = space.read_user(data_va, payload_len) else {
                    grants.record_unauthorized();
                    return EFAULT;
                };
                bytes
            } else {
                Vec::new()
            };
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms = if hdr.timeout_ms == 0 {
                20
            } else {
                hdr.timeout_ms.min(USB_MAX_SYSCALL_TIMEOUT_MS)
            } as u64;
            match xhci::generic_usb_bulk_out(instance_id, iface, hdr.ep_addr, &payload, timeout_ms)
            {
                Ok(n) => {
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_BULK_IN => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Ok(req_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            if req_len <= USB_BULK_HDR_LEN || req_len > USB_BULK_HDR_LEN + USB_MAX_BULK_LEN {
                return EINVAL;
            }
            let Some(hdr_raw) = space.read_user(arg0, USB_BULK_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(hdr) = UsbBulkReqHeader::decode(&hdr_raw) else {
                return EINVAL;
            };
            let payload_len = req_len - USB_BULK_HDR_LEN;
            let Some(data_va) = arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if !space.user_writable(data_va, payload_len) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms = hdr.timeout_ms.min(USB_MAX_SYSCALL_TIMEOUT_MS) as u64;
            let mut stack_buf = [0u8; 512];
            let mut heap_buf = Vec::new();
            let dst: &mut [u8] = if payload_len <= stack_buf.len() {
                &mut stack_buf[..payload_len]
            } else {
                heap_buf.resize(payload_len, 0);
                &mut heap_buf
            };
            match xhci::generic_usb_bulk_in(instance_id, iface, hdr.ep_addr, dst, timeout_ms) {
                Ok(n) => {
                    if n > 0 && !space.write_user(data_va, &dst[..n]) {
                        grants.record_unauthorized();
                        return EFAULT;
                    }
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_RESET_EP => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Ok(ep_addr) = u8::try_from(arg0) else {
                return EINVAL;
            };
            if arg1 != 0 {
                return EINVAL;
            }
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            match xhci::generic_usb_reset_ep(instance_id, iface, ep_addr) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_PCI_CFG_READ => {
            if arg1 != 0 {
                return EINVAL;
            }
            let Ok(offset) = u32::try_from(arg0) else {
                return EINVAL;
            };
            let (bus, dev, func) = match grants.check_pci_cfg_read(GrantHandle(handle_raw), offset)
            {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.cfg_read32(bus, dev, func, offset) {
                Ok(val) => {
                    grants.record_granted();
                    i64::from(val)
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_MMIO_READ => {
            if arg1 != PCI_MMIO_REQ_WIRE_LEN as u64 {
                return EINVAL;
            }
            let Some(raw) = space.read_user(arg0, PCI_MMIO_REQ_WIRE_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(mut req) = PciMmioReq::decode(&raw) else {
                return EINVAL;
            };
            let (bus, dev, func, bar_index) =
                match grants.check_pci_mmio_read(GrantHandle(handle_raw), req) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            let val = match pci.mmio_read(bus, dev, func, bar_index, req) {
                Ok(v) => v,
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    return e;
                }
            };
            req.value = val;
            if !space.write_user(arg0, &req.encode()) {
                grants.record_unauthorized();
                return EFAULT;
            }
            grants.record_granted();
            0
        }
        DRV_OP_PCI_MMIO_WRITE => {
            if arg1 != PCI_MMIO_REQ_WIRE_LEN as u64 {
                return EINVAL;
            }
            let Some(raw) = space.read_user(arg0, PCI_MMIO_REQ_WIRE_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(req) = PciMmioReq::decode(&raw) else {
                return EINVAL;
            };
            let (bus, dev, func, bar_index) =
                match grants.check_pci_mmio_write(GrantHandle(handle_raw), req) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.mmio_write(bus, dev, func, bar_index, req) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_DMA_INFO => {
            let active_bdf = pci_binding.as_deref().and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func, _) =
                match grants.check_pci_dma_info(GrantHandle(handle_raw), active_bdf) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            let info = match pci.dma_info(bus, dev, func) {
                Ok(v) => v,
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    return e;
                }
            };
            let encoded = info.encode();
            let reply = crate::worker::write_sized_reply(space, &encoded, arg0, arg1);
            if reply >= 0 {
                grants.record_granted();
            } else if reply == EFAULT {
                grants.record_unauthorized();
            }
            reply
        }
        DRV_OP_PCI_DMA_WRITE => {
            let Ok(req_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            let Some(hdr_raw) = space.read_user(arg0, PCI_DMA_BUF_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some((dma_offset, payload_len)) =
                PciDmaBufHeader::validate_copy_request(req_len, &hdr_raw)
            else {
                return EINVAL;
            };
            let active_bdf = pci_binding.as_deref().and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func) = match grants.check_pci_dma_copy(
                GrantHandle(handle_raw),
                dma_offset,
                payload_len,
                active_bdf,
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(data_va) = arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(payload) = space.read_user(data_va, payload_len) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.dma_write(bus, dev, func, dma_offset, &payload) {
                Ok(n) => {
                    grants.record_granted();
                    n as i64
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_DMA_READ => {
            let Ok(req_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            let Some(hdr_raw) = space.read_user(arg0, PCI_DMA_BUF_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some((dma_offset, payload_len)) =
                PciDmaBufHeader::validate_copy_request(req_len, &hdr_raw)
            else {
                return EINVAL;
            };
            let active_bdf = pci_binding.as_deref().and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func) = match grants.check_pci_dma_copy(
                GrantHandle(handle_raw),
                dma_offset,
                payload_len,
                active_bdf,
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(data_va) = arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if !space.user_writable(data_va, payload_len) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            // Stream DMA reads through a 512-byte stack scratch buffer so high-frequency Ring-3
            // virtqueue/IGB polling and sector reads execute with zero kernel heap allocations.
            let mut scratch = [0u8; 512];
            let mut copied = 0usize;
            while copied < payload_len {
                let chunk = (payload_len - copied).min(scratch.len());
                match pci.dma_read(bus, dev, func, dma_offset + copied, &mut scratch[..chunk]) {
                    Ok(n) => {
                        if !space.write_user(data_va + copied as u64, &scratch[..n]) {
                            grants.record_unauthorized();
                            return EFAULT;
                        }
                        copied += n;
                    }
                    Err(e) => {
                        if e == EACCES {
                            grants.record_unauthorized();
                        }
                        return e;
                    }
                }
            }
            grants.record_granted();
            copied as i64
        }
        DRV_OP_SVC_POLL_REQ => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let Some(ch) = service_ipc else {
                grants.record_unauthorized();
                return EACCES;
            };
            let Ok(cap) = usize::try_from(arg1) else {
                return EINVAL;
            };
            let Some((req_id, payload)) = ch.peek_next_request() else {
                *yield_slice = true;
                return EAGAIN;
            };
            let total = SVC_IPC_HDR_LEN + payload.len();
            if cap < total {
                return ENOSPC;
            }
            if !space.user_writable(arg0, total) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let hdr = ServiceIpcHeader {
                req_id,
                status: 0,
                payload_len: payload.len() as u32,
            }
            .encode();
            if !space.write_user(arg0, &hdr)
                || (!payload.is_empty()
                    && !space.write_user(arg0 + SVC_IPC_HDR_LEN as u64, payload))
            {
                grants.record_unauthorized();
                return EFAULT;
            }
            let _ = ch.commit_in_flight(req_id);
            grants.record_granted();
            total as i64
        }
        DRV_OP_SVC_REPLY => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let Some(ch) = service_ipc else {
                grants.record_unauthorized();
                return EACCES;
            };
            let Ok(frame_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            if !(SVC_IPC_HDR_LEN..=SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN).contains(&frame_len) {
                return EINVAL;
            }
            let Some(hdr_raw) = space.read_user(arg0, SVC_IPC_HDR_LEN) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let Some(hdr) = ServiceIpcHeader::decode(&hdr_raw) else {
                return EINVAL;
            };
            let payload_len = hdr.payload_len as usize;
            if frame_len != SVC_IPC_HDR_LEN + payload_len {
                return EINVAL;
            }
            let payload = if payload_len > 0 {
                let Some(data_va) = arg0.checked_add(SVC_IPC_HDR_LEN as u64) else {
                    grants.record_unauthorized();
                    return EFAULT;
                };
                let Some(bytes) = space.read_user(data_va, payload_len) else {
                    grants.record_unauthorized();
                    return EFAULT;
                };
                bytes
            } else {
                Vec::new()
            };
            match ch.submit_reply(hdr.req_id, hdr.status, payload) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(e) => e,
            }
        }
        _ => {
            grants.record_unauthorized();
            EACCES
        }
    }
}

/// Restores the persistent two-bank driver registry on boot and queues driver identities for lazy
/// post-frame launch (one-shot verification probes for `OneShot` manifests, persistent Ring-3
/// service daemons for `Service` manifests) without loading driver ELFs before the first frame.
pub fn restore() {
    let io = Fat32DriverStoreIo;
    let restored = restore_registry_from(&io);
    for warn in &restored.warnings {
        kprintln!("[driver] Store warning: {warn}");
    }
    let mut probe_targets: VecDeque<BootProbeTarget> = VecDeque::new();
    let mut service_targets: Vec<(String, u32, [u8; 32])> = Vec::new();
    for (cur, _) in restored.registry.iter_installed() {
        match cur.launch_mode {
            DriverLaunchMode::OneShot => probe_targets.push_back(BootProbeTarget {
                name: cur.name.clone(),
                revision: cur.revision,
                elf_sha256: cur.elf_sha256,
            }),
            DriverLaunchMode::Service => {
                service_targets.push((cur.name.clone(), cur.revision, cur.elf_sha256))
            }
        }
    }
    let total_installed = probe_targets.len() + service_targets.len();
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[driver] Restored {} installed driver(s) from bank {bank} gen={} ({} one-shot probe(s), {} persistent service(s) queued)",
            total_installed,
            restored.registry.generation(),
            probe_targets.len(),
            service_targets.len()
        );
    }
    crate::driver_service::queue_boot_services(service_targets);
    let mut host = HOST.lock();
    host.ensure_default_sim();
    host.registry = restored.registry;
    host.active_bank = restored.active_bank;
    host.boot_probe_queue = probe_targets;
    host.boot_restored.clear();
}

/// Polls the active driver trial/probe slot and persistent Ring-3 driver services lazily without
/// nesting `DRIVER_SLOT` and `SERVICES` locks.
pub fn poll() -> bool {
    let slot_busy = poll_trial_slot();
    let svc_busy = crate::driver_service::poll();
    slot_busy || svc_busy
}

fn poll_trial_slot() -> bool {
    let mut slot = driver_slot();
    if slot.busy() {
        slot.tick(cpu::now_nanos);
        return true;
    }

    let current_manifest = loop {
        let mut host = HOST.lock();
        let Some(target) = host.boot_probe_queue.pop_front() else {
            return false;
        };
        match host.registry.installed(&target.name) {
            Some(cur) if cur.revision == target.revision && cur.elf_sha256 == target.elf_sha256 => {
                break cur.clone();
            }
            _ => {
                // Driver was uninstalled, upgraded, or rolled back before this probe started.
                continue;
            }
        }
    };

    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let _ = slot.start(|| {
        (id, async move {
            let manifest = current_manifest;
            let iommu_ok = iommu_pci_isolatable();
            let elf_hex = hex_encode(&manifest.elf_sha256);
            let run_res: Result<DriverRunOutcome, String> = async {
                manifest
                    .validate(iommu_ok)
                    .map_err(|e| format!("policy rejected at boot: {e:?}"))?;
                let elf_path = format!(
                    "/esp/EFI/cranos/{}",
                    driver_elf_filename(&manifest.elf_sha256)
                );
                let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
                    .map_err(|e| format!("driver binary {elf_path} unreadable: {e}"))?;
                if sha256(&elf) != manifest.elf_sha256 {
                    return Err(format!("SHA-256 mismatch on {elf_path}"));
                }
                run_driver_once(
                    &manifest,
                    &elf,
                    vec![String::from("drvprobe"), String::from("autostart")],
                    DEFAULT_DRIVER_TIME_BUDGET_NS,
                    iommu_ok,
                )
                .await
            }
            .await;

            match run_res {
                Ok(out) => {
                    let ok = out.worker.exit_code == 0
                        && out.worker.fault_vector.is_none()
                        && out.active_grants_after == 0
                        && out.leaked_bytes == 0
                        && out.pci_teardown.evt_count == 0
                        && !out.pci_teardown.quarantined
                        && (!out.pci_teardown.had_iommu || out.pci_teardown.ram_reusable);
                    let stdout_raw: String =
                        String::from_utf8_lossy(&out.worker.stdout).trim().into();
                    let stdout_brief =
                        truncate_utf8_bytes(&stdout_raw, MAX_RECEIPT_DETAIL_BYTES.saturating_sub(32));
                    let detail = if ok {
                        format!("one-shot boot probe ok ({stdout_brief})")
                    } else {
                        format!(
                            "one-shot boot probe exit={} fault={:?} leaked={}",
                            out.worker.exit_code, out.worker.fault_vector, out.leaked_bytes
                        )
                    };
                    kprintln!(
                        "[driver] One-shot boot probe '{}' rev={} ok={} ops={} active_grants_after={} leaked={}",
                        manifest.name,
                        manifest.revision,
                        ok,
                        out.granted_ops,
                        out.active_grants_after,
                        out.leaked_bytes
                    );
                    let mut host = HOST.lock();
                    host.registry.record_runtime_receipt(
                        "boot_restore",
                        &manifest,
                        ok,
                        out.worker.fault_vector,
                        detail.clone(),
                    );
                    host.boot_restored.push(BootProbeResult {
                        name: manifest.name.clone(),
                        revision: manifest.revision,
                        elf_sha256: elf_hex.clone(),
                        ok,
                        exit_code: out.worker.exit_code,
                        fault_vector: out.worker.fault_vector,
                        granted_ops: out.granted_ops,
                        active_grants_after: out.active_grants_after,
                        detail: truncate_utf8_bytes(&detail, MAX_RECEIPT_DETAIL_BYTES),
                    });
                    DriverJobReport::from_outcome(manifest, elf_hex, ok, out, stdout_raw)
                }
                Err(err) => {
                    let mut host = HOST.lock();
                    host.registry.record_runtime_receipt(
                        "boot_restore",
                        &manifest,
                        false,
                        None,
                        err.clone(),
                    );
                    host.boot_restored.push(BootProbeResult::failed(
                        &manifest,
                        elf_hex.clone(),
                        err.clone(),
                    ));
                    DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
                }
            }
        })
    });
    slot.tick(cpu::now_nanos);
    true
}

// Strict checked JSON field extractors: apply defaults ONLY when a key is absent, and reject
// wrong JSON types or out-of-range integers instead of silently truncating.

pub(crate) fn req_str<'a>(val: &'a serde_json::Value, key: &str) -> Result<&'a str, String> {
    val.get(key)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("'{key}' string required"))
}

pub(crate) fn opt_str<'a>(val: &'a serde_json::Value, key: &str) -> Result<Option<&'a str>, String> {
    match val.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a string")),
    }
}

fn req_u64(val: &serde_json::Value, key: &str) -> Result<u64, String> {
    val.get(key)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("'{key}' unsigned integer required"))
}

pub(crate) fn opt_u64_absent_only(val: &serde_json::Value, key: &str) -> Result<Option<u64>, String> {
    match val.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn opt_u64_nullable(val: &serde_json::Value, key: &str) -> Result<Option<u64>, String> {
    match val.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn opt_u8(val: &serde_json::Value, key: &str, default: u8) -> Result<u8, String> {
    match opt_u64_absent_only(val, key)? {
        None => Ok(default),
        Some(n) => u8::try_from(n).map_err(|_| format!("'{key}' out of u8 range ({n})")),
    }
}

fn req_u16(val: &serde_json::Value, key: &str) -> Result<u16, String> {
    let n = req_u64(val, key)?;
    u16::try_from(n).map_err(|_| format!("'{key}' out of u16 range ({n})"))
}

fn opt_u16(val: &serde_json::Value, key: &str, default: u16) -> Result<u16, String> {
    match opt_u64_absent_only(val, key)? {
        None => Ok(default),
        Some(n) => u16::try_from(n).map_err(|_| format!("'{key}' out of u16 range ({n})")),
    }
}

fn opt_u32(val: &serde_json::Value, key: &str, default: u32) -> Result<u32, String> {
    match opt_u64_absent_only(val, key)? {
        None => Ok(default),
        Some(n) => u32::try_from(n).map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

fn opt_u32_none(val: &serde_json::Value, key: &str) -> Result<Option<u32>, String> {
    match opt_u64_nullable(val, key)? {
        None => Ok(None),
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

fn opt_usize(val: &serde_json::Value, key: &str, default: usize) -> Result<usize, String> {
    match opt_u64_absent_only(val, key)? {
        None => Ok(default),
        Some(n) => usize::try_from(n).map_err(|_| format!("'{key}' out of usize range ({n})")),
    }
}

fn opt_bool(val: &serde_json::Value, key: &str, default: bool) -> Result<bool, String> {
    match val.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

pub(crate) fn opt_string_array(val: &serde_json::Value, key: &str) -> Result<Option<Vec<String>>, String> {
    match val.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| format!("'{key}' must be an array of strings"))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("'{key}' entries must be strings"))?;
                out.push(String::from(s));
            }
            Ok(Some(out))
        }
    }
}

fn parse_device_match(val: &serde_json::Value) -> Result<DeviceMatch, String> {
    if !val.is_object() {
        return Err(String::from("'device' must be a JSON object"));
    }
    let kind = req_str(val, "kind")?;
    match kind {
        "sim" => Ok(DeviceMatch::Sim {
            device_id: opt_u32(val, "device_id", 1)?,
        }),
        "usb_hid" => Ok(DeviceMatch::UsbHid {
            vendor_id: req_u16(val, "vendor_id")?,
            product_id: req_u16(val, "product_id")?,
            interface: opt_u8(val, "interface", 0)?,
        }),
        "usb_interface" => Ok(DeviceMatch::UsbInterface {
            vendor_id: req_u16(val, "vendor_id")?,
            product_id: req_u16(val, "product_id")?,
            interface: opt_u8(val, "interface", 0)?,
        }),
        "pci" => Ok(DeviceMatch::Pci {
            vendor_id: req_u16(val, "vendor_id")?,
            device_id: req_u16(val, "device_id")?,
        }),
        _ => Err(format!("unsupported device.kind '{kind}'")),
    }
}

fn parse_capability(val: &serde_json::Value) -> Result<DriverCapability, String> {
    if !val.is_object() {
        return Err(String::from("each capability must be a JSON object"));
    }
    let kind = req_str(val, "kind")?;
    match kind {
        "sim_device" => Ok(DriverCapability::SimDevice {
            device_id: opt_u32(val, "device_id", 1)?,
            max_regs: opt_u16(val, "max_regs", SIM_REG_COUNT)?,
            allow_write: opt_bool(val, "allow_write", true)?,
        }),
        "usb_hid" => Ok(DriverCapability::UsbHid {
            vendor_id: req_u16(val, "vendor_id")?,
            product_id: req_u16(val, "product_id")?,
            interface: opt_u8(val, "interface", 0)?,
        }),
        "usb_interface" => Ok(DriverCapability::UsbInterface {
            vendor_id: req_u16(val, "vendor_id")?,
            product_id: req_u16(val, "product_id")?,
            interface: opt_u8(val, "interface", 0)?,
            allow_control: opt_bool(val, "allow_control", true)?,
            allow_bulk: opt_bool(val, "allow_bulk", true)?,
        }),
        "pci_dma" => Ok(DriverCapability::PciDma {
            bus: opt_u8(val, "bus", 0)?,
            dev: opt_u8(val, "dev", 0)?,
            func: opt_u8(val, "func", 0)?,
            max_dma_bytes: opt_usize(val, "max_dma_bytes", 4096)?,
            iommu_required: opt_bool(val, "iommu_required", true)?,
        }),
        "pci_mmio" => Ok(DriverCapability::PciMmio {
            bus: opt_u8(val, "bus", 0)?,
            dev: opt_u8(val, "dev", 0)?,
            func: opt_u8(val, "func", 0)?,
            bar_index: opt_u8(val, "bar_index", 0)?,
            max_bytes: opt_usize(val, "max_bytes", 4096)?,
            allow_write: opt_bool(val, "allow_write", false)?,
        }),
        "pci_irq" => Ok(DriverCapability::PciIrq {
            bus: opt_u8(val, "bus", 0)?,
            dev: opt_u8(val, "dev", 0)?,
            func: opt_u8(val, "func", 0)?,
        }),
        "irq_notify" => Ok(DriverCapability::IrqNotify {
            device_id: opt_u32(val, "device_id", 1)?,
        }),
        _ => Err(format!("unsupported capability.kind '{kind}'")),
    }
}

fn load_driver_elf_sync(
    elf_name: Option<&str>,
    build_id: Option<u64>,
    artifact: Option<&str>,
) -> Result<Vec<u8>, String> {
    if let Some(id) = build_id {
        let (_name, bytes) = build_service::build_output(Some(id), artifact, false)?;
        if bytes.len() > MAX_DRIVER_ELF_BYTES.min(WORKER_IMAGE_LIMIT) {
            return Err(String::from("driver ELF exceeds size limit"));
        }
        return Ok(bytes);
    }
    let name = elf_name.unwrap_or("DRVPROBE.ELF");
    if !cranos_runtime::service::valid_filename(name) {
        return Err(String::from("invalid driver ELF filename"));
    }
    let path = format!("/esp/EFI/cranos/{name}");
    fat32::read_complete(&path, MAX_DRIVER_ELF_BYTES.min(WORKER_IMAGE_LIMIT))
        .map_err(|e| format!("cannot read {path}: {e}"))
}

/// Starts an isolated Ring-3 driver trial (normal probe, 1,000-invalid-request audit, USB HID
/// mediation probe, or 100-fault detach/reset/restart recovery loop).
pub fn trial_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid driver trial JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("driver trial payload must be a JSON object"));
    }
    let name = req_str(&parsed, "name")?;
    let abi_version = opt_u64_absent_only(&parsed, "abi_version")?.unwrap_or(DRIVER_ABI_VERSION);
    let revision = opt_u32(&parsed, "revision", 1)?;
    let rollback_revision = opt_u32_none(&parsed, "rollback_revision")?;
    let device_val = parsed
        .get("device")
        .ok_or_else(|| String::from("device object required"))?;
    let device = parse_device_match(device_val)?;
    let caps_arr = parsed
        .get("capabilities")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| String::from("capabilities array required"))?;
    let mut capabilities = Vec::with_capacity(caps_arr.len());
    for item in caps_arr {
        capabilities.push(parse_capability(item)?);
    }
    let dma_budget_bytes = opt_usize(&parsed, "dma_budget_bytes", 0)?;
    let launch_mode = match opt_str(&parsed, "launch_mode")? {
        None => DriverLaunchMode::OneShot,
        Some(raw) => DriverLaunchMode::from_str(raw).ok_or_else(|| {
            format!("unsupported 'launch_mode' '{raw}' (expected 'one_shot' or 'service')")
        })?,
    };
    let elf_name = opt_str(&parsed, "elf")?;
    let build_id = opt_u64_nullable(&parsed, "build_id")?;
    let artifact = opt_str(&parsed, "artifact")?;
    let elf = load_driver_elf_sync(elf_name, build_id, artifact)?;
    let actual_elf_sha256 = sha256(&elf);
    if let Some(expected_hex) = opt_str(&parsed, "elf_sha256")? {
        let expected = hex_decode_32(expected_hex)?;
        if expected != actual_elf_sha256 {
            return Err(String::from(
                "declared elf_sha256 does not match binary bytes",
            ));
        }
    }
    let source_sha256 = opt_str(&parsed, "source_sha256")?
        .map(hex_decode_32)
        .transpose()?;
    let explicit_args = opt_string_array(&parsed, "args")?;
    let args = explicit_args
        .clone()
        .unwrap_or_else(|| vec![String::from("drvprobe"), String::from("autostart")]);
    let fault_rounds = opt_u32(&parsed, "fault_rounds", 0)?;
    if fault_rounds > MAX_FAULT_ROUNDS {
        return Err(format!(
            "'fault_rounds' ({fault_rounds}) exceeds max ({MAX_FAULT_ROUNDS})"
        ));
    }
    let time_budget_ns = match opt_u64_absent_only(&parsed, "time_budget_ms")? {
        None => DEFAULT_DRIVER_TIME_BUDGET_NS,
        Some(ms) => ms.clamp(50, 60_000) * 1_000_000,
    };

    let manifest = DriverManifest {
        name: String::from(name),
        abi_version,
        revision,
        rollback_revision,
        source_sha256,
        elf_sha256: actual_elf_sha256,
        device,
        capabilities,
        dma_budget_bytes,
        launch_mode,
    };
    let iommu_ok = iommu_pci_isolatable();
    manifest
        .validate(iommu_ok)
        .map_err(|e| format!("manifest policy rejected: {e:?}"))?;
    if fault_rounds > 0 && !matches!(manifest.device, DeviceMatch::Sim { .. }) {
        return Err(String::from(
            "fault_rounds recovery loop is only supported for simulated devices",
        ));
    }

    let mut slot = driver_slot();
    if slot.busy() {
        return Err(String::from("driver runner slot busy"));
    }
    let id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let elf_hex = hex_encode(&manifest.elf_sha256);
    let elf_hex_resp = elf_hex.clone();
    let receipt = slot
        .start(|| {
            (id, async move {
                if fault_rounds > 0 {
                    run_fault_recovery_trial(
                        manifest,
                        elf,
                        elf_hex,
                        fault_rounds,
                        explicit_args,
                        time_budget_ns,
                    )
                    .await
                } else {
                    run_single_trial(manifest, elf, elf_hex, args, time_budget_ns).await
                }
            })
        })
        .map_err(String::from)?;
    kprintln!(
        "[driver] trial queued id={} name={} rev={} elf_sha256={}",
        receipt.id,
        name,
        revision,
        &elf_hex_resp[..12]
    );
    Ok(format!(
        "{{\"ok\":true,\"id\":{},\"elf_sha256\":\"{}\",\"allocated_bytes\":{}}}\n",
        receipt.id,
        elf_hex_resp,
        process::allocated()
    ))
}

async fn run_single_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    args: Vec<String>,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_pci_isolatable();
    match run_driver_once(&manifest, &elf, args, time_budget_ns, iommu_ok).await {
        Ok(out) => {
            let passed = out.worker.exit_code == 0
                && out.worker.fault_vector.is_none()
                && out.active_grants_after == 0
                && out.leaked_bytes == 0
                && out.pci_teardown.evt_count == 0
                && !out.pci_teardown.quarantined
                && (!out.pci_teardown.had_iommu || out.pci_teardown.ram_reusable);
            let stdout = String::from_utf8_lossy(&out.worker.stdout).into_owned();
            let detail = format!(
                "exit={} fault={:?} ops={} denied={} revoked={} leaked={} iommu_evts={}",
                out.worker.exit_code,
                out.worker.fault_vector,
                out.granted_ops,
                out.unauthorized_attempts,
                out.total_revoked,
                out.leaked_bytes,
                out.pci_teardown.evt_count
            );
            let safe_out: String = truncate_utf8_bytes(stdout.trim(), 160)
                .chars()
                .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { ' ' })
                .collect();
            kprintln!(
                "[driver] trial finished name={} rev={} passed={} exit={} fault={:?} ops={} active_grants_after={} leaked={} out={}",
                manifest.name,
                manifest.revision,
                passed,
                out.worker.exit_code,
                out.worker.fault_vector,
                out.granted_ops,
                out.active_grants_after,
                out.leaked_bytes,
                safe_out,
            );
            HOST.lock().record_trial_outcome(
                &manifest,
                elf,
                iommu_ok,
                passed,
                out.worker.fault_vector,
                detail,
            );
            DriverJobReport::from_outcome(manifest, elf_hex, passed, out, stdout)
        }
        Err(err) => {
            let safe_err: String = truncate_utf8_bytes(&err, 160)
                .chars()
                .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { ' ' })
                .collect();
            kprintln!(
                "[driver] trial failed name={} rev={} err={}",
                manifest.name,
                manifest.revision,
                safe_err,
            );
            HOST.lock().record_trial_outcome(
                &manifest,
                Vec::new(),
                iommu_ok,
                false,
                None,
                err.clone(),
            );
            DriverJobReport::failed(manifest.name, manifest.revision, elf_hex, err)
        }
    }
}

async fn run_fault_recovery_trial(
    manifest: DriverManifest,
    elf: Vec<u8>,
    elf_hex: String,
    fault_rounds: u32,
    custom_fault_args: Option<Vec<String>>,
    time_budget_ns: u64,
) -> DriverJobReport {
    let iommu_ok = iommu_driver_domain_active();
    let DeviceMatch::Sim { device_id } = manifest.device else {
        return DriverJobReport::failed(
            manifest.name,
            manifest.revision,
            elf_hex,
            String::from("fault loop requires Sim device"),
        );
    };

    let modes = [
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ];
    let mut granted_ops = 0u64;
    let mut unauthorized_attempts = 0u64;
    let mut total_revoked = 0u64;
    let mut leaked_bytes = 0usize;
    let mut cpu_ns = 0u64;
    let mut syscalls = 0u64;
    let mut peak_bytes = 0usize;
    let mut completed = 0u32;
    let mut crash_recoveries = 0u32;
    let mut failure: Option<String> = None;

    for round in 0..fault_rounds {
        let mode = modes[(round as usize) % modes.len()];
        let inject_crash = round % 10 == 9;
        // RAII guard ensures `SimDevice` resets even if this future is cancelled or exits early.
        let reset_guard = SimFaultResetGuard::inject(device_id, mode);

        // 1. Run Ring-3 driver against faulted device (or crash-faulting Ring-3 driver).
        let fault_args = if let Some(ref custom) = custom_fault_args {
            custom.clone()
        } else if inject_crash {
            vec![String::from("drvprobe"), String::from("fault_crash")]
        } else {
            vec![
                String::from("drvprobe"),
                String::from("sim_probe"),
                format!("{round}"),
            ]
        };
        let fault_out =
            match run_driver_once(&manifest, &elf, fault_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format!("round {round} fault run failed: {err}"));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(fault_out.granted_ops);
        unauthorized_attempts =
            unauthorized_attempts.saturating_add(fault_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(fault_out.total_revoked);
        leaked_bytes = leaked_bytes.saturating_add(fault_out.leaked_bytes);
        cpu_ns = cpu_ns.saturating_add(fault_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(fault_out.worker.syscalls);
        peak_bytes = peak_bytes.max(fault_out.worker.peak_bytes);

        if fault_out.active_grants_after != 0 || fault_out.leaked_bytes != 0 {
            failure = Some(format!(
                "round {round} detach leak: grants={} leaked_bytes={}",
                fault_out.active_grants_after, fault_out.leaked_bytes
            ));
            break;
        }
        if inject_crash {
            if fault_out.worker.fault_vector != Some(6) {
                failure = Some(format!(
                    "round {round} expected #UD (6) crash, got {:?}",
                    fault_out.worker.fault_vector
                ));
                break;
            }
            crash_recoveries += 1;
        } else if fault_out.worker.exit_code == 0 {
            failure = Some(format!(
                "round {round} ({mode:?}) driver did not detect injected device fault"
            ));
            break;
        }

        // 2. Kernel resets the faulted device after detaching & revoking all grants.
        reset_guard.reset_now();

        // 3. Restart fresh Ring-3 driver instance with fresh capability grants and verify recovery.
        let rec_args = vec![
            String::from("drvprobe"),
            String::from("sim_probe"),
            format!("{round}"),
        ];
        let rec_out =
            match run_driver_once(&manifest, &elf, rec_args, time_budget_ns, iommu_ok).await {
                Ok(out) => out,
                Err(err) => {
                    failure = Some(format!("round {round} restart run failed: {err}"));
                    break;
                }
            };
        granted_ops = granted_ops.saturating_add(rec_out.granted_ops);
        unauthorized_attempts = unauthorized_attempts.saturating_add(rec_out.unauthorized_attempts);
        total_revoked = total_revoked.saturating_add(rec_out.total_revoked);
        leaked_bytes = leaked_bytes.saturating_add(rec_out.leaked_bytes);
        cpu_ns = cpu_ns.saturating_add(rec_out.worker.cpu_ns);
        syscalls = syscalls.saturating_add(rec_out.worker.syscalls);
        peak_bytes = peak_bytes.max(rec_out.worker.peak_bytes);

        if rec_out.worker.exit_code != 0
            || rec_out.worker.fault_vector.is_some()
            || rec_out.active_grants_after != 0
            || rec_out.leaked_bytes != 0
        {
            failure = Some(format!(
                "round {round} restart failed: rc={} fault={:?} grants={} leaked_bytes={}",
                rec_out.worker.exit_code,
                rec_out.worker.fault_vector,
                rec_out.active_grants_after,
                rec_out.leaked_bytes
            ));
            break;
        }
        completed += 1;
    }

    let sim_resets = {
        let host = HOST.lock();
        host.sim_devices.get(&device_id).map_or(0, |d| d.resets)
    };
    let passed = failure.is_none() && completed == fault_rounds && leaked_bytes == 0;
    let detail = if let Some(err) = failure.as_ref() {
        err.clone()
    } else {
        format!(
            "recovered {completed}/{fault_rounds} faults ({crash_recoveries} Ring-3 #UD crashes), resets={sim_resets}, revoked={total_revoked}"
        )
    };
    HOST.lock()
        .record_trial_outcome(&manifest, elf, iommu_ok, passed, None, detail.clone());

    DriverJobReport {
        error: failure,
        name: manifest.name,
        revision: manifest.revision,
        elf_sha256: elf_hex,
        passed,
        exit_code: if passed { 0 } else { 1 },
        granted_ops,
        unauthorized_attempts,
        total_revoked,
        leaked_bytes,
        fault_rounds_completed: completed,
        crash_recoveries,
        sim_resets,
        stdout: detail,
        cpu_ns,
        syscalls,
        peak_bytes,
        ..DriverJobReport::default()
    }
}

pub fn cancel_json(id: u64) -> String {
    let mut slot = driver_slot();
    let cancelled = slot.cancel(id, DriverJobReport::cancelled);
    format!(
        "{{\"ok\":true,\"id\":{},\"cancelled\":{},\"allocated_bytes\":{}}}\n",
        id,
        cancelled,
        process::allocated()
    )
}

/// Promotes a trial-verified driver to persistent two-bank ESP storage atomically.
pub fn install_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid install JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("install payload must be a JSON object"));
    }
    let name = req_str(&parsed, "name")?;
    let expected_rev = opt_u32_none(&parsed, "revision")?;
    let expected_sha = opt_str(&parsed, "elf_sha256")?
        .map(hex_decode_32)
        .transpose()?;
    let expected_source_sha = opt_str(&parsed, "source_sha256")?
        .map(hex_decode_32)
        .transpose()?;

    let iommu_ok = iommu_pci_isolatable();
    let (pending, mut staged_registry) = {
        let host = HOST.lock();
        let Some(pending) = host.pending_trials.get(name).cloned() else {
            return Err(format!("driver '{name}' has no passing trial receipt"));
        };
        (pending, host.registry.clone())
    };
    if let Some(rev) = expected_rev
        && pending.manifest.revision != rev
    {
        return Err(format!(
            "trial receipt revision mismatch for '{name}': passed rev {}, requested rev {rev}",
            pending.manifest.revision
        ));
    }
    if let Some(sha) = expected_sha
        && pending.manifest.elf_sha256 != sha
    {
        return Err(format!("trial receipt elf_sha256 mismatch for '{name}'"));
    }
    if let Some(src_sha) = expected_source_sha
        && pending.manifest.source_sha256 != Some(src_sha)
    {
        return Err(format!("trial receipt source_sha256 mismatch for '{name}'"));
    }

    staged_registry.install(pending.manifest.clone(), iommu_ok)?;

    // Persist verified driver ELF first so the registry never points at a missing binary.
    // Create ONLY when absent (`fat32::NOT_FOUND`); any other read error aborts fail-closed.
    let elf_name = driver_elf_filename(&pending.manifest.elf_sha256);
    let elf_path = format!("/esp/EFI/cranos/{elf_name}");
    match fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES) {
        Ok(existing) => {
            if sha256(&existing) != pending.manifest.elf_sha256 {
                return Err(format!(
                    "driver ELF filename collision at {elf_path} (refusing to overwrite)"
                ));
            }
        }
        Err(fat32::NOT_FOUND) => {
            fat32::replace_verified(&elf_path, &pending.elf, MAX_DRIVER_ELF_BYTES)
                .map_err(|e| format!("persist driver ELF {elf_path} failed: {e}"))?;
        }
        Err(err) => {
            return Err(format!("read existing driver ELF {elf_path} failed: {err}"));
        }
    }
    persist_staged_registry(staged_registry, Some(name))?;
    // Stop any running persistent service for the old revision ONLY after ESP persistence commits.
    crate::driver_service::stop_for_lifecycle_change(name, "driver upgraded");
    let elf_hex = hex_encode(&pending.manifest.elf_sha256);
    kprintln!(
        "[driver] installed name={} rev={} elf_file={} elf_sha256={}",
        pending.manifest.name,
        pending.manifest.revision,
        elf_name,
        &elf_hex[..12],
    );

    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"revision\":{},\"elf_file\":\"{}\",\"elf_sha256\":\"{}\"}}\n",
        esc(&pending.manifest.name),
        pending.manifest.revision,
        esc(&elf_name),
        elf_hex
    ))
}

/// Rolls back an installed driver to its previous revision and persists the inactive bank.
pub fn rollback_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid rollback JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("rollback payload must be a JSON object"));
    }
    let name = req_str(&parsed, "name")?;

    let mut staged_registry = HOST.lock().registry.clone();
    let rev = staged_registry.rollback(name)?;
    let restored = staged_registry
        .installed(name)
        .ok_or_else(|| String::from("missing restored driver manifest"))?
        .clone();
    restored
        .validate(iommu_pci_isolatable())
        .map_err(|e| format!("rollback manifest policy rejected: {e:?}"))?;
    let elf_path = format!(
        "/esp/EFI/cranos/{}",
        driver_elf_filename(&restored.elf_sha256)
    );
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
        .map_err(|e| format!("rollback ELF {elf_path} unreadable: {e}"))?;
    if sha256(&elf) != restored.elf_sha256 {
        return Err(format!(
            "rollback ELF {elf_path} failed SHA-256 verification"
        ));
    }

    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver rolled back");

    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\"}}\n",
        esc(name),
        rev,
        hex_encode(&restored.elf_sha256)
    ))
}

/// Removes an installed driver from the persistent two-bank registry.
pub fn uninstall_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid uninstall JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("uninstall payload must be a JSON object"));
    }
    let name = req_str(&parsed, "name")?;

    let mut staged_registry = HOST.lock().registry.clone();
    let removed = staged_registry.uninstall(name)?;
    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver uninstalled");

    let esc = crate::tools::json_escape;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"removed_revision\":{}}}\n",
        esc(name),
        removed.revision
    ))
}

/// Injects or resets a fault on a simulated peripheral.
pub fn fault_json(body: &str) -> Result<String, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid fault JSON"))?;
    if !parsed.is_object() {
        return Err(String::from("fault payload must be a JSON object"));
    }
    let device_id = opt_u32(&parsed, "device_id", 1)?;
    let action = match opt_str(&parsed, "fault_action")? {
        Some(a) => a,
        None => match opt_str(&parsed, "action")? {
            Some(a @ ("inject" | "reset")) => a,
            Some("fault") | None => "inject",
            Some(other) => return Err(format!("unknown fault action '{other}'")),
        },
    };
    let mode_str = opt_str(&parsed, "mode")?;
    let mut host = HOST.lock();
    host.ensure_default_sim();
    let dev = host
        .sim_devices
        .entry(device_id)
        .or_insert_with(|| SimDevice::new(device_id));
    match action {
        "reset" => dev.reset(),
        "inject" => {
            let mode = match mode_str.unwrap_or("busy") {
                "none" => SimFaultMode::None,
                "busy" => SimFaultMode::BusyTimeout,
                "corrupt" => SimFaultMode::CorruptStatus,
                "disconnected" => SimFaultMode::Disconnected,
                other => return Err(format!("unknown fault mode '{other}'")),
            };
            dev.inject_fault(mode);
        }
        other => return Err(format!("unknown fault action '{other}'")),
    }
    Ok(format!(
        "{{\"ok\":true,\"device_id\":{},\"fault_mode\":\"{:?}\",\"resets\":{}}}\n",
        device_id,
        dev.fault_mode(),
        dev.resets
    ))
}

pub fn job_status_json(id: u64) -> String {
    let slot = driver_slot();
    let Some(ticket) = slot.lookup(id) else {
        return format!(
            "{{\"ok\":false,\"error\":\"unknown driver job id\",\"allocated_bytes\":{}}}\n",
            process::allocated()
        );
    };
    let Some(report) = ticket.result() else {
        return format!(
            "{{\"ok\":true,\"id\":{},\"running\":true,\"polls\":{},\"longest_us\":{},\"allocated_bytes\":{}}}\n",
            id,
            slot.polls,
            slot.longest_ns / 1000,
            process::allocated()
        );
    };
    let esc = crate::tools::json_escape;
    let err_json = match report.error.as_deref() {
        Some(e) => format!("\"{}\"", esc(e)),
        None => String::from("null"),
    };
    let fault_json = report
        .fault_vector
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"ok\":{},\"id\":{},\"running\":false,\"cancelled\":{},\"passed\":{},\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"exit_code\":{},\"fault_vector\":{},\"fault_rip\":{},\"granted_ops\":{},\"unauthorized_attempts\":{},\"total_revoked\":{},\"active_grants_after\":{},\"leaked_bytes\":{},\"fault_rounds_completed\":{},\"crash_recoveries\":{},\"sim_resets\":{},\"iommu_had_domain\":{},\"iommu_evt_count\":{},\"iommu_io_page_fault\":{},\"iommu_quarantined\":{},\"iommu_ram_reusable\":{},\"iommu_cmd_restored\":{},\"iommu_flr_attempted\":{},\"iommu_flr_ok\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"error\":{},\"cpu_ns\":{},\"syscalls\":{},\"peak_bytes\":{},\"allocated_bytes\":{}}}\n",
        report.error.is_none(),
        id,
        report.cancelled,
        report.passed,
        esc(&report.name),
        report.revision,
        esc(&report.elf_sha256),
        report.exit_code,
        fault_json,
        report.fault_rip,
        report.granted_ops,
        report.unauthorized_attempts,
        report.total_revoked,
        report.active_grants_after,
        report.leaked_bytes,
        report.fault_rounds_completed,
        report.crash_recoveries,
        report.sim_resets,
        report.iommu_had_domain,
        report.iommu_evt_count,
        report.iommu_io_page_fault,
        report.iommu_quarantined,
        report.iommu_ram_reusable,
        report.iommu_cmd_restored,
        report.iommu_flr_attempted,
        report.iommu_flr_ok,
        esc(&report.stdout),
        esc(&report.stderr),
        err_json,
        report.cpu_ns,
        report.syscalls,
        report.peak_bytes,
        process::allocated()
    )
}

pub fn receipts_json() -> String {
    use core::fmt::Write as _;

    let esc = crate::tools::json_escape;
    let host = HOST.lock();
    let receipts = host.registry.receipts();
    let mut out = String::with_capacity(32 + receipts.len() * 192);
    out.push_str("{\"ok\":true,\"receipts\":[");
    for (i, r) in receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"",
            esc(&r.action),
            esc(&r.driver),
            r.revision,
        );
        write_sha256_hex(&mut out, &r.elf_sha256);
        let _ = write!(out, "\",\"ok\":{},\"fault_vector\":", r.ok);
        match r.fault_vector {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"detail\":\"{}\"}}", esc(&r.detail));
    }
    out.push_str("]}\n");
    out
}

pub fn status_json() -> String {
    use core::fmt::Write as _;

    let esc = crate::tools::json_escape;
    let slot = driver_slot();
    let busy = slot.busy();
    let running_id = slot.running_id();
    drop(slot);
    let (services_running, service_autostart_pending, services_json) =
        crate::driver_service::status_snapshot();
    let usb_hids = xhci::generic_hid_devices();
    let usb_interfaces = xhci::generic_usb_devices();
    let iommu_hw = iommu_hw_present();
    let iommu_iso = iommu_pci_isolatable();
    let iommu_dom = iommu_driver_domain_active();
    let allocated_bytes = process::allocated();

    let mut host = HOST.lock();
    host.ensure_default_sim();
    let hid_queue_len = host.hid_queue.len();
    let hid_queue_dropped = host.hid_queue.dropped;
    let autostart_pending = host.boot_probe_queue.len();
    let receipts_count = host.registry.receipts().len();
    let store_generation = host.registry.generation();
    let active_bank = host.active_bank;

    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        "{{\"ok\":true,\"abi_version\":{},\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_driver_domain_active\":{},\"busy\":{},\"running_id\":",
        DRIVER_ABI_VERSION,
        iommu_hw,
        iommu_iso,
        iommu_dom,
        busy,
    );
    match running_id {
        Some(id) => {
            let _ = write!(out, "{id}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"autostart_pending\":{},\"service_autostart_pending\":{},\"services_running\":{},\"allocated_bytes\":{},\"store_generation\":{},\"active_bank\":",
        autostart_pending,
        service_autostart_pending,
        services_running,
        allocated_bytes,
        store_generation,
    );
    match active_bank {
        Some(b) => {
            let _ = write!(out, "{b}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"hid_queue_len\":{},\"hid_queue_dropped\":{},\"sim_devices\":[",
        hid_queue_len, hid_queue_dropped,
    );
    for (i, d) in host.sim_devices.values().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"device_id\":{},\"fault_mode\":\"{:?}\",\"resets\":{},\"reads\":{},\"writes\":{}}}",
            d.device_id,
            d.fault_mode(),
            d.resets,
            d.reads,
            d.writes
        );
    }
    out.push_str("],\"usb_hid_devices\":[");
    for (i, &(vid, pid, iface, events)) in usb_hids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"vendor_id\":{vid},\"product_id\":{pid},\"vid_hex\":\"{vid:04x}\",\"pid_hex\":\"{pid:04x}\",\"interface\":{iface},\"events\":{events}}}"
        );
    }
    out.push_str("],\"usb_interface_devices\":[");
    for (i, u) in usb_interfaces.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"instance_id\":{},\"vendor_id\":{},\"product_id\":{},\"vid_hex\":\"{:04x}\",\"pid_hex\":\"{:04x}\",\"interface\":{},\"class\":{},\"subclass\":{},\"protocol\":{},\"speed\":{},\"device_interface_count\":{},\"endpoints\":[",
            u.instance_id,
            u.vendor_id,
            u.product_id,
            u.vendor_id,
            u.product_id,
            u.interface,
            u.class,
            u.subclass,
            u.protocol,
            u.speed,
            u.device_interface_count,
        );
        for (j, e) in u.endpoints.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"ep_addr\":{},\"ep_hex\":\"{:#04x}\",\"attrs\":{},\"mps\":{},\"burst\":{},\"interval\":{}}}",
                e.ep_addr, e.ep_addr, e.attrs, e.mps, e.burst, e.interval
            );
        }
        out.push_str("]}");
    }
    out.push_str("],\"installed\":[");
    for (i, (cur, prev)) in host.registry.iter_installed().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"revision\":{},\"previous_revision\":",
            esc(&cur.name),
            cur.revision,
        );
        match prev {
            Some(p) => {
                let _ = write!(out, "{}", p.revision);
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"launch_mode\":\"{}\",\"device\":\"", cur.launch_mode.as_str());
        match cur.device {
            DeviceMatch::Sim { device_id } => {
                let _ = write!(out, "sim:{device_id}");
            }
            DeviceMatch::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => {
                let _ = write!(out, "usb_hid:{vendor_id:04x}:{product_id:04x}:{interface}");
            }
            DeviceMatch::UsbInterface {
                vendor_id,
                product_id,
                interface,
            } => {
                let _ = write!(
                    out,
                    "usb_interface:{vendor_id:04x}:{product_id:04x}:{interface}"
                );
            }
            DeviceMatch::Pci {
                vendor_id,
                device_id,
            } => {
                let _ = write!(out, "pci:{vendor_id:04x}:{device_id:04x}");
            }
        }
        let _ = write!(
            out,
            "\",\"elf_file\":\"{}\",\"elf_sha256\":\"",
            esc(&driver_elf_filename(&cur.elf_sha256)),
        );
        write_sha256_hex(&mut out, &cur.elf_sha256);
        out.push_str("\",\"source_sha256\":");
        match cur.source_sha256 {
            Some(h) => {
                out.push('"');
                write_sha256_hex(&mut out, &h);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"services\":[");
    for (i, s) in services_json.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(s);
    }
    out.push_str("],\"boot_restored\":[");
    for (i, b) in host.boot_restored.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"exit_code\":{},\"fault_vector\":",
            esc(&b.name),
            b.revision,
            esc(&b.elf_sha256),
            b.ok,
            b.exit_code,
        );
        match b.fault_vector {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"granted_ops\":{},\"active_grants_after\":{},\"detail\":\"{}\"}}",
            b.granted_ops,
            b.active_grants_after,
            esc(&b.detail)
        );
    }
    drop(host);
    let _ = write!(out, "],\"receipts_count\":{receipts_count}}}\n");
    out
}

/// Read-only status snapshot of mediated USB-UVC cameras discovered behind trusted `xhci`,
/// matching isolated Ring-3 `usb_interface` drivers, and camera frame lease pool bounds.
pub fn camera_status_json() -> String {
    use core::fmt::Write as _;

    let esc = crate::tools::json_escape;
    let cameras_raw = xhci::generic_uvc_cameras();
    let (services_running, _, _) = crate::driver_service::status_snapshot();
    let mut out = String::with_capacity(512 + cameras_raw.len() * 384);
    let _ = write!(
        out,
        "{{\"ok\":true,\"mediated_ring3_only\":true,\"services_running\":{},\"lease_pool\":{{\"default_slots\":{},\"max_slots\":{},\"max_frame_bytes\":{}}},\"cameras\":[",
        services_running,
        cranos_runtime::usb_uvc::UVC_DEFAULT_LEASE_SLOTS,
        cranos_runtime::usb_uvc::UVC_MAX_LEASE_SLOTS,
        cranos_runtime::usb_uvc::UVC_MAX_FRAME_BYTES,
    );
    for (i, cam) in cameras_raw.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"instance_id\":{},\"vendor_id\":{},\"product_id\":{},\"vid_hex\":\"{:04x}\",\"pid_hex\":\"{:04x}\",\"speed\":{},\"uvc_version\":\"{}\",\"vc_interface\":{},\"vs_interface\":{},\"clock_hz\":{},\"endpoints\":[",
            cam.instance_id,
            cam.vendor_id,
            cam.product_id,
            cam.vendor_id,
            cam.product_id,
            cam.speed,
            cam.uvc.version.as_str(),
            cam.uvc.vc_interface,
            cam.uvc.vs_interface,
            cam.uvc.clock_hz,
        );
        for (j, e) in cam.uvc.endpoints.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"ep_addr\":{},\"ep_hex\":\"{:#04x}\",\"alt_setting\":{},\"mode\":\"{}\",\"max_packet_size\":{}}}",
                e.ep_addr,
                e.ep_addr,
                e.alt_setting,
                e.mode.as_str(),
                e.max_packet_size
            );
        }
        out.push_str("],\"formats\":[");
        for (j, f) in cam.uvc.formats.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"format_index\":{},\"pixel_format\":\"{}\",\"default_frame_index\":{},\"frames\":[",
                f.format_index,
                f.pixel_format.as_str(),
                f.default_frame_index,
            );
            for (k, fr) in f.frames.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"frame_index\":{},\"width\":{},\"height\":{},\"default_interval_100ns\":{},\"max_frame_bytes\":{}}}",
                    fr.frame_index,
                    fr.width,
                    fr.height,
                    fr.default_interval_100ns,
                    fr.max_frame_bytes
                );
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }
    out.push_str("],\"drivers\":[");
    let host = HOST.lock();
    let mut written_drivers = 0usize;
    for (cur, prev) in host.registry.iter_installed() {
        let DeviceMatch::UsbInterface {
            vendor_id,
            product_id,
            interface,
        } = cur.device
        else {
            continue;
        };
        let matched = cameras_raw.iter().any(|c| {
            c.vendor_id == vendor_id
                && c.product_id == product_id
                && (c.uvc.vs_interface == interface || c.uvc.vc_interface == interface)
        });
        if !matched {
            continue;
        }
        if written_drivers > 0 {
            out.push(',');
        }
        written_drivers += 1;
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"revision\":{},\"previous_revision\":",
            esc(&cur.name),
            cur.revision,
        );
        match prev {
            Some(p) => {
                let _ = write!(out, "{}", p.revision);
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"launch_mode\":\"{}\",\"vendor_id\":{},\"product_id\":{},\"interface\":{}}}",
            cur.launch_mode.as_str(),
            vendor_id,
            product_id,
            interface
        );
    }
    drop(host);
    out.push_str("]}\n");
    out
}
