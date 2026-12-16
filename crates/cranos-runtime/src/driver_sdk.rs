//! Capability-based native Ring-3 driver SDK contract, grant table, simulated fault-injectable
//! peripheral, and lifecycle/receipt registry (Track F Stage 4, extends #2).
//!
//! Drivers run as isolated Ring-3 `HeadlessProcess` workers and never receive raw physical
//! addresses, arbitrary I/O ports, or ambient kernel authority. Every device access passes through
//! a revocable kernel-issued [`GrantHandle`] validated against declared [`DriverCapability`] bounds.
//! Any PCI DMA capability strictly requires active IOMMU isolation.

use alloc::{
    collections::{BTreeMap, VecDeque},
    format,
    string::String,
    vec::Vec,
};

use crate::worker::{EACCES, EINVAL, ENOENT, ENOSPC};

/// Driver ABI version ("CRDR" v1.1).
pub const DRIVER_ABI_VERSION: u64 = 0x4352_4452_0001_0001;
/// Maximum DMA grant budget allowed for one isolated driver.
pub const MAX_DRIVER_DMA_BYTES: usize = 16 << 20;
/// Maximum concurrent capability grants per driver instance.
pub const MAX_DRIVER_GRANTS: usize = 16;
/// Maximum queued mediated HID reports per device queue.
pub const MAX_HID_QUEUE: usize = 64;

/// `INT 0x81` `SYS_DRV_OP` sub-operations (`rsi`).
pub const DRV_OP_INFO: u64 = 1;
pub const DRV_OP_REG_READ: u64 = 2;
pub const DRV_OP_REG_WRITE: u64 = 3;
pub const DRV_OP_IRQ_POLL: u64 = 4;
pub const DRV_OP_DMA_REQUEST: u64 = 5;
pub const DRV_OP_HID_POLL: u64 = 6;

/// Simulated fault-injectable peripheral register map.
pub const SIM_VENDOR_ID: u32 = 0x4352_5349; // "CRSI"
pub const SIM_REG_COUNT: u16 = 16;
pub const SIM_REG_VENDOR: u16 = 0;
pub const SIM_REG_STATUS: u16 = 1;
pub const SIM_REG_CTRL: u16 = 2;
pub const SIM_REG_CMD: u16 = 3;
pub const SIM_REG_DATA0: u16 = 4;

pub const SIM_STATUS_READY: u32 = 1 << 0;
pub const SIM_STATUS_IRQ_PENDING: u32 = 1 << 1;
pub const SIM_STATUS_FAULTED: u32 = 1 << 2;
pub const SIM_STATUS_BUSY: u32 = 1 << 3;

pub const SIM_CTRL_RESET: u32 = 1;
pub const SIM_CTRL_ARM_IRQ: u32 = 2;
pub const SIM_CMD_XOR_MASK: u32 = 0xA5A5_5A5A;

/// Opaque kernel-issued capability handle carrying a slot index and non-zero generation tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GrantHandle(pub u64);

impl GrantHandle {
    pub const fn new(slot: u16, generation: u32) -> Self {
        Self(((generation as u64) << 16) | (slot as u64))
    }

    pub const fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }

    pub const fn generation(self) -> u32 {
        (self.0 >> 16) as u32
    }
}

/// Hardware target matched by a native driver manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMatch {
    Sim { device_id: u32 },
    UsbHid { vendor_id: u16, product_id: u16, interface: u8 },
    Pci { vendor_id: u16, device_id: u16 },
}

/// Explicit capability requested by a driver manifest and enforced by the kernel grant table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverCapability {
    SimDevice {
        device_id: u32,
        max_regs: u16,
        allow_write: bool,
    },
    UsbHid {
        vendor_id: u16,
        product_id: u16,
        interface: u8,
    },
    PciDma {
        bus: u8,
        dev: u8,
        func: u8,
        max_dma_bytes: usize,
        iommu_required: bool,
    },
    IrqNotify {
        device_id: u32,
    },
}

/// Policy validation errors for [`DriverManifest::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverPolicyError {
    InvalidName,
    UnsupportedAbi(u64),
    MissingHash,
    InvalidRollbackRevision,
    NoCapabilities,
    TooManyCapabilities,
    DuplicateCapability,
    InvalidRegisterBounds,
    IommuRequiredForDma,
    DmaBudgetExceeded,
    DmaBudgetMismatch,
}

/// Declarative driver package metadata required before trial or installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverManifest {
    pub name: String,
    pub abi_version: u64,
    pub revision: u32,
    pub rollback_revision: Option<u32>,
    pub source_sha256: [u8; 32],
    pub elf_sha256: [u8; 32],
    pub device: DeviceMatch,
    pub capabilities: Vec<DriverCapability>,
    pub dma_budget_bytes: usize,
}

impl DriverManifest {
    /// Validates manifest invariants and enforces mandatory IOMMU isolation before any DMA grant.
    pub fn validate(&self, iommu_available: bool) -> Result<(), DriverPolicyError> {
        if self.name.is_empty()
            || self.name.len() > 64
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(DriverPolicyError::InvalidName);
        }
        if self.abi_version != DRIVER_ABI_VERSION {
            return Err(DriverPolicyError::UnsupportedAbi(self.abi_version));
        }
        if self.source_sha256 == [0u8; 32] || self.elf_sha256 == [0u8; 32] {
            return Err(DriverPolicyError::MissingHash);
        }
        if self.revision == 0 {
            return Err(DriverPolicyError::InvalidRollbackRevision);
        }
        if let Some(prev) = self.rollback_revision
            && prev >= self.revision
        {
            return Err(DriverPolicyError::InvalidRollbackRevision);
        }
        if self.capabilities.is_empty() {
            return Err(DriverPolicyError::NoCapabilities);
        }
        if self.capabilities.len() > MAX_DRIVER_GRANTS {
            return Err(DriverPolicyError::TooManyCapabilities);
        }
        if self.dma_budget_bytes > MAX_DRIVER_DMA_BYTES {
            return Err(DriverPolicyError::DmaBudgetExceeded);
        }

        let mut total_dma = 0usize;
        for (i, cap) in self.capabilities.iter().enumerate() {
            if self.capabilities[..i].contains(cap) {
                return Err(DriverPolicyError::DuplicateCapability);
            }
            match *cap {
                DriverCapability::SimDevice { max_regs, .. } => {
                    if max_regs == 0 || max_regs > SIM_REG_COUNT {
                        return Err(DriverPolicyError::InvalidRegisterBounds);
                    }
                }
                DriverCapability::PciDma {
                    max_dma_bytes,
                    iommu_required,
                    ..
                } => {
                    if !iommu_required || !iommu_available {
                        return Err(DriverPolicyError::IommuRequiredForDma);
                    }
                    if max_dma_bytes == 0 || max_dma_bytes > MAX_DRIVER_DMA_BYTES {
                        return Err(DriverPolicyError::DmaBudgetExceeded);
                    }
                    total_dma = total_dma
                        .checked_add(max_dma_bytes)
                        .ok_or(DriverPolicyError::DmaBudgetExceeded)?;
                }
                DriverCapability::UsbHid { .. } | DriverCapability::IrqNotify { .. } => {}
            }
        }
        if total_dma > self.dma_budget_bytes {
            return Err(DriverPolicyError::DmaBudgetMismatch);
        }
        if self.dma_budget_bytes > 0 && !iommu_available {
            return Err(DriverPolicyError::IommuRequiredForDma);
        }
        Ok(())
    }
}

/// Fault injection mode for deterministic testing of [`SimDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SimFaultMode {
    #[default]
    None,
    BusyTimeout,
    CorruptStatus,
    Disconnected,
}

/// Deterministic simulated peripheral used to validate Ring-3 driver isolation and recovery.
#[derive(Clone, Debug)]
pub struct SimDevice {
    pub device_id: u32,
    regs: [u32; SIM_REG_COUNT as usize],
    irq_armed: bool,
    irq_pending: bool,
    fault_mode: SimFaultMode,
    pub resets: u64,
    pub reads: u64,
    pub writes: u64,
}

impl SimDevice {
    pub fn new(device_id: u32) -> Self {
        let mut dev = Self {
            device_id,
            regs: [0; SIM_REG_COUNT as usize],
            irq_armed: false,
            irq_pending: false,
            fault_mode: SimFaultMode::None,
            resets: 0,
            reads: 0,
            writes: 0,
        };
        dev.init_regs();
        dev
    }

    fn init_regs(&mut self) {
        self.regs.fill(0);
        self.regs[SIM_REG_VENDOR as usize] = SIM_VENDOR_ID;
        self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_READY;
        self.irq_armed = false;
        self.irq_pending = false;
    }

    pub fn inject_fault(&mut self, mode: SimFaultMode) {
        self.fault_mode = mode;
        match mode {
            SimFaultMode::None => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_READY;
            }
            SimFaultMode::BusyTimeout => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_BUSY;
            }
            SimFaultMode::CorruptStatus => {
                self.regs[SIM_REG_STATUS as usize] = SIM_STATUS_FAULTED | 0xDEAD_0000;
            }
            SimFaultMode::Disconnected => {
                self.regs[SIM_REG_STATUS as usize] = 0;
            }
        }
    }

    pub fn fault_mode(&self) -> SimFaultMode {
        self.fault_mode
    }

    /// Resets the device back to clean operational state (called by kernel during fault recovery).
    pub fn reset(&mut self) {
        self.fault_mode = SimFaultMode::None;
        self.init_regs();
        self.resets += 1;
    }

    pub fn read_reg(&mut self, reg: u16) -> Result<u32, i64> {
        if reg >= SIM_REG_COUNT {
            return Err(EINVAL);
        }
        if self.fault_mode == SimFaultMode::Disconnected {
            return Err(ENOENT);
        }
        self.reads += 1;
        if reg == SIM_REG_STATUS {
            let mut st = self.regs[SIM_REG_STATUS as usize];
            if self.irq_pending {
                st |= SIM_STATUS_IRQ_PENDING;
            }
            return Ok(st);
        }
        Ok(self.regs[reg as usize])
    }

    pub fn write_reg(&mut self, reg: u16, value: u32) -> Result<(), i64> {
        if reg >= SIM_REG_COUNT || reg == SIM_REG_VENDOR || reg == SIM_REG_STATUS {
            return Err(EACCES);
        }
        if self.fault_mode == SimFaultMode::Disconnected {
            return Err(ENOENT);
        }
        self.writes += 1;
        match reg {
            SIM_REG_CTRL => {
                if (value & SIM_CTRL_RESET) != 0 {
                    self.init_regs();
                    self.resets += 1;
                }
                if (value & SIM_CTRL_ARM_IRQ) != 0 {
                    self.irq_armed = true;
                }
                self.regs[SIM_REG_CTRL as usize] = value;
            }
            SIM_REG_CMD => {
                self.regs[SIM_REG_CMD as usize] = value;
                if self.fault_mode == SimFaultMode::None {
                    self.regs[SIM_REG_DATA0 as usize] = value ^ SIM_CMD_XOR_MASK;
                    if self.irq_armed {
                        self.irq_pending = true;
                    }
                }
            }
            _ => {
                self.regs[reg as usize] = value;
            }
        }
        Ok(())
    }

    pub fn poll_irq(&mut self) -> bool {
        let was = self.irq_pending;
        self.irq_pending = false;
        was
    }
}

/// Fixed-size inline mediated USB HID input report delivered from kernel xHCI without exposing
/// raw controller MMIO or DMA rings to Ring-3 drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidReport {
    pub vendor_id: u16,
    pub product_id: u16,
    pub interface: u8,
    pub len: u8,
    pub bytes: [u8; 16],
}

impl HidReport {
    pub fn new(vendor_id: u16, product_id: u16, interface: u8, payload: &[u8]) -> Self {
        let mut bytes = [0u8; 16];
        let n = payload.len().min(bytes.len());
        bytes[..n].copy_from_slice(&payload[..n]);
        Self {
            vendor_id,
            product_id,
            interface,
            len: n as u8,
            bytes,
        }
    }

    /// Serializes into a compact 22-byte little-endian wire packet for `DRV_OP_HID_POLL`.
    pub fn encode(&self) -> [u8; 22] {
        let mut out = [0u8; 22];
        out[0..2].copy_from_slice(&self.vendor_id.to_le_bytes());
        out[2..4].copy_from_slice(&self.product_id.to_le_bytes());
        out[4] = self.interface;
        out[5] = self.len;
        out[6..22].copy_from_slice(&self.bytes);
        out
    }
}

/// Bounded ring of mediated USB HID reports buffered by the kernel xHCI driver.
#[derive(Clone, Debug, Default)]
pub struct HidQueue {
    reports: VecDeque<HidReport>,
    pub dropped: u64,
}

impl HidQueue {
    pub fn push(&mut self, report: HidReport) {
        if self.reports.len() >= MAX_HID_QUEUE {
            self.reports.pop_front();
            self.dropped += 1;
        }
        self.reports.push_back(report);
    }

    /// Pops the oldest report matching the granted `(vendor_id, product_id, interface)`.
    /// `0` in `vendor_id` or `product_id` acts as a wildcard only when explicitly granted.
    pub fn pop_matching(&mut self, vendor_id: u16, product_id: u16, interface: u8) -> Option<HidReport> {
        let pos = self.reports.iter().position(|r| {
            (vendor_id == 0 || r.vendor_id == vendor_id)
                && (product_id == 0 || r.product_id == product_id)
                && r.interface == interface
        })?;
        self.reports.remove(pos)
    }

    pub fn len(&self) -> usize {
        self.reports.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reports.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
struct GrantEntry {
    generation: u32,
    cap: DriverCapability,
    revoked: bool,
}

/// Kernel-owned capability table scoped to one isolated driver process.
#[derive(Clone, Debug)]
pub struct GrantTable {
    slots: [Option<GrantEntry>; MAX_DRIVER_GRANTS],
    next_gen: u32,
    pub unauthorized_attempts: u64,
    pub granted_ops: u64,
    pub total_revoked: u64,
}

impl Default for GrantTable {
    fn default() -> Self {
        Self {
            slots: [None; MAX_DRIVER_GRANTS],
            next_gen: 1,
            unauthorized_attempts: 0,
            granted_ops: 0,
            total_revoked: 0,
        }
    }
}

impl GrantTable {
    pub fn grant(&mut self, cap: DriverCapability) -> Result<GrantHandle, i64> {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_none() || slot.is_some_and(|e| e.revoked) {
                let generation = self.next_gen;
                self.next_gen = self.next_gen.wrapping_add(1).max(1);
                *slot = Some(GrantEntry {
                    generation,
                    cap,
                    revoked: false,
                });
                return Ok(GrantHandle::new(i as u16, generation));
            }
        }
        Err(ENOSPC)
    }

    pub fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.is_some_and(|e| !e.revoked))
            .count()
    }

    fn lookup(&mut self, handle: GrantHandle) -> Result<DriverCapability, i64> {
        let slot = handle.slot();
        let generation = handle.generation();
        if generation == 0 || slot >= MAX_DRIVER_GRANTS {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.slots[slot] {
            Some(entry) if !entry.revoked && entry.generation == generation => Ok(entry.cap),
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    pub fn revoke(&mut self, handle: GrantHandle) -> bool {
        let slot = handle.slot();
        let generation = handle.generation();
        if slot < MAX_DRIVER_GRANTS
            && let Some(entry) = self.slots[slot].as_mut()
            && !entry.revoked
            && entry.generation == generation
        {
            entry.revoked = true;
            self.total_revoked += 1;
            return true;
        }
        false
    }

    pub fn revoke_all(&mut self) -> usize {
        let mut count = 0usize;
        for slot in &mut self.slots {
            if let Some(entry) = slot.as_mut()
                && !entry.revoked
            {
                entry.revoked = true;
                self.total_revoked += 1;
                count += 1;
            }
        }
        count
    }

    pub fn authorize_sim_read(&mut self, handle: GrantHandle, reg: u16) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::SimDevice {
                device_id, max_regs, ..
            } if reg < max_regs => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    pub fn authorize_sim_write(&mut self, handle: GrantHandle, reg: u16) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::SimDevice {
                device_id,
                max_regs,
                allow_write: true,
            } if reg < max_regs => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    pub fn authorize_irq_poll(&mut self, handle: GrantHandle) -> Result<u32, i64> {
        match self.lookup(handle)? {
            DriverCapability::IrqNotify { device_id }
            | DriverCapability::SimDevice { device_id, .. } => {
                self.granted_ops += 1;
                Ok(device_id)
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    pub fn authorize_hid_poll(&mut self, handle: GrantHandle) -> Result<(u16, u16, u8), i64> {
        match self.lookup(handle)? {
            DriverCapability::UsbHid {
                vendor_id,
                product_id,
                interface,
            } => {
                self.granted_ops += 1;
                Ok((vendor_id, product_id, interface))
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }

    /// DMA access requires BOTH a matching `PciDma` grant with `iommu_required == true` AND an
    /// active hardware IOMMU isolation domain (`iommu_isolated == true`).
    pub fn authorize_dma(
        &mut self,
        handle: GrantHandle,
        bytes: usize,
        iommu_isolated: bool,
    ) -> Result<(), i64> {
        if !iommu_isolated || bytes == 0 {
            self.unauthorized_attempts += 1;
            return Err(EACCES);
        }
        match self.lookup(handle)? {
            DriverCapability::PciDma {
                max_dma_bytes,
                iommu_required: true,
                ..
            } if bytes <= max_dma_bytes => {
                self.granted_ops += 1;
                Ok(())
            }
            _ => {
                self.unauthorized_attempts += 1;
                Err(EACCES)
            }
        }
    }
}

/// Durable kernel-issued receipt for every driver lifecycle event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverReceipt {
    pub action: String,
    pub driver: String,
    pub revision: u32,
    pub elf_sha256: [u8; 32],
    pub ok: bool,
    pub fault_vector: Option<u64>,
    pub detail: String,
}

#[derive(Clone, Debug)]
struct InstalledDriver {
    current: DriverManifest,
    previous: Option<DriverManifest>,
}

/// Persistent driver registry supporting trial validation, promotion to installed, and rollback.
#[derive(Clone, Debug, Default)]
pub struct DriverRegistry {
    installed: BTreeMap<String, InstalledDriver>,
    trial_passed: BTreeMap<String, (u32, [u8; 32])>,
    receipts: Vec<DriverReceipt>,
}

impl DriverRegistry {
    pub fn record_trial(
        &mut self,
        manifest: &DriverManifest,
        iommu_available: bool,
        passed: bool,
        fault_vector: Option<u64>,
        detail: String,
    ) -> Result<(), DriverPolicyError> {
        manifest.validate(iommu_available)?;
        if passed && fault_vector.is_none() {
            self.trial_passed
                .insert(manifest.name.clone(), (manifest.revision, manifest.elf_sha256));
        } else {
            self.trial_passed.remove(&manifest.name);
        }
        self.receipts.push(DriverReceipt {
            action: String::from("trial"),
            driver: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok: passed && fault_vector.is_none(),
            fault_vector,
            detail,
        });
        Ok(())
    }

    /// Promotes a driver to installed ONLY if an independent trial receipt passed for the exact
    /// `(revision, elf_sha256)` pair.
    pub fn install(
        &mut self,
        manifest: DriverManifest,
        iommu_available: bool,
    ) -> Result<(), String> {
        manifest
            .validate(iommu_available)
            .map_err(|e| format!("manifest policy rejected: {e:?}"))?;
        let Some(&(rev, hash)) = self.trial_passed.get(&manifest.name) else {
            return Err(format!("driver '{}' has no passing trial receipt", manifest.name));
        };
        if rev != manifest.revision || hash != manifest.elf_sha256 {
            return Err(format!(
                "trial receipt mismatch for '{}' (expected rev {} matching elf_sha256)",
                manifest.name, manifest.revision
            ));
        }
        let prev = self.installed.get(&manifest.name).map(|e| e.current.clone());
        let receipt = DriverReceipt {
            action: String::from("install"),
            driver: manifest.name.clone(),
            revision: manifest.revision,
            elf_sha256: manifest.elf_sha256,
            ok: true,
            fault_vector: None,
            detail: String::from("promoted after verified trial"),
        };
        self.installed.insert(
            manifest.name.clone(),
            InstalledDriver {
                current: manifest,
                previous: prev,
            },
        );
        self.receipts.push(receipt);
        Ok(())
    }

    pub fn rollback(&mut self, name: &str) -> Result<u32, String> {
        let Some(entry) = self.installed.get_mut(name) else {
            return Err(format!("driver '{name}' is not installed"));
        };
        let Some(prev) = entry.previous.take() else {
            return Err(format!("driver '{name}' has no rollback revision"));
        };
        let rev = prev.revision;
        let hash = prev.elf_sha256;
        entry.current = prev;
        self.receipts.push(DriverReceipt {
            action: String::from("rollback"),
            driver: String::from(name),
            revision: rev,
            elf_sha256: hash,
            ok: true,
            fault_vector: None,
            detail: format!("restored revision {rev}"),
        });
        Ok(rev)
    }

    pub fn installed(&self, name: &str) -> Option<&DriverManifest> {
        self.installed.get(name).map(|e| &e.current)
    }

    pub fn receipts(&self) -> &[DriverReceipt] {
        &self.receipts
    }
}
