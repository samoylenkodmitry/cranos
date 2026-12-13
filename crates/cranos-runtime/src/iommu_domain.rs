//! Hardware-independent AMD-Vi domain lifecycle state machine and v1 descriptor encoders.
//!
//! Enforces strict attach and teardown ordering so PCIe GPU functions cannot issue DMA after
//! guest RAM is released or after Device Table Entries (DTEs) return to passthrough:
//! 1. Quiesce DMA (`Bus Master = 0`, `INTx Disable = 1`, `Transactions Pending = 0`) on every
//!    attached slot function before switching DTEs on attach.
//! 2. Fail closed on attach if `COMPLETION_WAIT` times out: roll back DTEs, zero IO page tables,
//!    restore AMD-Vi registers, and release the domain lock.
//! 3. On teardown or `Drop`, quiesce every function and optionally FLR all FLR-capable functions
//!    while AMD-Vi still confines DMA to the guest span, then restore passthrough DTEs, flush,
//!    zero IO page tables, restore AMD-Vi registers, and restore host `PCI_COMMAND` only when
//!    every safety check succeeded.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// 2 MiB AMD-Vi v1 leaf page size.
pub const PAGE_SIZE_2M: usize = 2 << 20;
/// Maximum number of 4 KiB IO Page Directory pages (16 * 512 * 2 MiB = 16 GiB).
pub const MAX_IOPT_PD_PAGES: usize = 16;
/// Maximum contiguous guest RAM span mapped by one 2 MiB IO page table.
pub const MAX_IOPT_BYTES: usize = MAX_IOPT_PD_PAGES * 512 * PAGE_SIZE_2M;

/// AMD-Vi passthrough domain ID assigned to host devices.
pub const PASSTHROUGH_DOMID: u64 = 0x00FF;
/// AMD-Vi isolated domain ID assigned to the GPU-service VM.
pub const GUEST_GPU_DOMID: u16 = 1;

/// PCI Command register bit 0: I/O Space Enable.
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
/// PCI Command register bit 1: Memory Space Enable.
pub const PCI_CMD_MEM_SPACE: u16 = 1 << 1;
/// PCI Command register bit 2: Bus Master Enable (controls device-initiated DMA).
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
/// PCI Command register bit 10: Legacy INTx Interrupt Disable.
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;

/// AMD-Vi DTE Valid bit.
pub const DTE_FLAG_V: u64 = 1 << 0;
/// AMD-Vi DTE Translation Valid bit.
pub const DTE_FLAG_TV: u64 = 1 << 1;
/// AMD-Vi DTE/PTE I/O Read permission bit.
pub const DTE_FLAG_IR: u64 = 1 << 61;
/// AMD-Vi DTE/PTE I/O Write permission bit.
pub const DTE_FLAG_IW: u64 = 1 << 62;
/// AMD-Vi DTE SysMgt = 11b (bits 105:104).
pub const DTE_SYSMGT_ALL: u64 = 3 << 40;
/// AMD-Vi DTE legacy interrupt pass-through flags.
pub const DTE_INT_BYPASS: u64 =
    (1 << 56) | (1 << 57) | (1 << 58) | (1 << 60) | (1 << 62) | (1 << 63);
/// 4 KiB physical address mask for AMD-Vi table pointers.
pub const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;
/// AMD-Vi v1 2 MiB leaf PDE encoding (`NextLevel = 7`, trailing ones in bits 19:12).
pub const AMDV1_LEAF_2M_MASK: u64 = 0x000F_F000;

/// Discovered PCI function on the host NVIDIA GPU slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciFuncInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub flr_supported: bool,
}

impl PciFuncInfo {
    /// Returns the 16-bit PCI requester / AMD-Vi DeviceID (`bus << 8 | dev << 3 | func`).
    pub const fn devid(self) -> u16 {
        ((self.bus as u16) << 8) | ((self.dev as u16) << 3) | (self.func as u16)
    }
}

/// Outcome of a PCIe Function-Level Reset on one PCI function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlrResult {
    pub vendor: u16,
    pub device: u16,
    pub elapsed_ms: u64,
    pub trans_pending_cleared: bool,
}

/// Reset action executed while AMD-Vi still confines the GPU slot during teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeardownReset {
    /// Silence Bus Master and drain pending transactions without issuing PCIe FLR.
    QuiesceOnly,
    /// Silence Bus Master, drain pending transactions, and FLR every FLR-capable slot function.
    FlrSupportedFuncs,
}

/// Snapshot of AMD-Vi hardware event-log entries observed during teardown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IommuEventLog {
    pub count: u32,
    pub first: Option<[u32; 4]>,
}

/// Telemetry emitted when releasing an active AMD-Vi GPU isolation domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolationSummary {
    pub domid: u16,
    pub mapped_mib: usize,
    pub devids: Vec<u16>,
    pub attach_wait_ok: bool,
    pub detach_wait_ok: bool,
    pub quiesce_ok: bool,
    pub flr_attempted: usize,
    pub flr_ok: bool,
    pub cmd_restored: bool,
    pub evt_count: u32,
    pub first_evt: Option<[u32; 4]>,
}

/// Per-function FLR outcome recorded during domain teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncFlrOutcome {
    pub func: PciFuncInfo,
    pub result: Result<FlrResult, String>,
}

/// Complete telemetry and per-function FLR results returned by domain teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeardownOutcome {
    pub summary: IsolationSummary,
    pub flr_outcomes: Vec<FuncFlrOutcome>,
}

/// Computes the DMA-silenced PCI Command value while keeping Memory/IO decode intact.
pub const fn quiesce_pci_command(current: u16) -> u16 {
    (current & !PCI_CMD_BUS_MASTER) | PCI_CMD_INTX_DISABLE
}

/// Encodes a 256-bit AMD-Vi passthrough Device Table Entry.
pub const fn passthrough_dte() -> [u64; 4] {
    [
        DTE_FLAG_V | DTE_FLAG_TV | DTE_FLAG_IR | DTE_FLAG_IW,
        PASSTHROUGH_DOMID | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

/// Encodes a 256-bit AMD-Vi v1 4-level isolated Device Table Entry.
pub const fn isolated_v1_dte(root_pml4_pa: u64, domid: u16) -> [u64; 4] {
    [
        DTE_FLAG_V
            | DTE_FLAG_TV
            | (4u64 << 9)
            | (root_pml4_pa & ADDR_MASK_4K)
            | DTE_FLAG_IR
            | DTE_FLAG_IW,
        (domid as u64) | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

/// Encodes a 2 MiB AMD-Vi v1 leaf PDE mapping one 2 MiB guest frame to `hpa`.
pub const fn leaf_2m_pde(hpa: u64) -> u64 {
    let rw_present = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    let aligned_hpa = hpa & !0x1F_FFFFu64;
    rw_present | (7u64 << 9) | aligned_hpa | AMDV1_LEAF_2M_MASK
}

/// Validates guest RAM alignment and capacity for 2 MiB AMD-Vi leaf mappings.
/// Returns the number of 2 MiB chunks to map.
pub fn validate_guest_span(guest_hpa: u64, guest_bytes: usize) -> Result<usize, String> {
    if (guest_hpa & 0x1F_FFFF) != 0
        || guest_bytes < PAGE_SIZE_2M
        || (guest_bytes & 0x1F_FFFF) != 0
    {
        return Err(format!(
            "guest RAM {guest_hpa:#x} ({guest_bytes:#x} B) must be 2 MiB aligned"
        ));
    }
    if guest_bytes > MAX_IOPT_BYTES {
        return Err(format!(
            "guest RAM {guest_bytes:#x} B exceeds AMD-Vi IO page-table limit {MAX_IOPT_BYTES:#x} B"
        ));
    }
    if guest_hpa.checked_add(guest_bytes as u64).is_none() {
        return Err(format!(
            "guest RAM {guest_hpa:#x} + {guest_bytes:#x} overflows 64-bit physical address"
        ));
    }
    Ok(guest_bytes >> 21)
}

/// Hardware operations required by [`IsolationSession`].
pub trait IommuHardware {
    /// Returns whether AMD-Vi translation is already active before attach.
    fn is_enabled(&self) -> bool;
    /// Reads the 16-bit PCI Command register for `func`.
    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16;
    /// Writes the 16-bit PCI Command register for `func`.
    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16);
    /// Clears Bus Master, disables INTx, and drains PCIe `Transactions Pending` on `func`.
    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool;
    /// Executes PCIe FLR on `func`, restoring BARs/config while leaving `PCI_COMMAND = 0x0400`.
    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String>;
    /// Builds 2 MiB IO page tables, writes DTEs, saves AMD-Vi MMIO registers, and enables AMD-Vi.
    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String>;
    /// Issues DTE + IO page invalidations and waits for `COMPLETION_WAIT`.
    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool;
    /// Restores passthrough DTEs for every device ID in `devids`.
    fn write_passthrough_dtes(&mut self, devids: &[u16]);
    /// Reads AMD-Vi event log counts and first event entry, if any.
    fn read_event_log(&self) -> IommuEventLog;
    /// Zeroes all IO page-table pages so stale guest HPA entries cannot linger.
    fn clear_io_page_tables(&mut self);
    /// Restores the pre-attach AMD-Vi MMIO control, table, and ring registers.
    fn restore_iommu_registers(&mut self);
    /// Releases the global AMD-Vi ownership lock.
    fn release_busy_lock(&mut self);
}

/// Active AMD-Vi isolation session that enforces fail-closed attach and DMA-quiesced teardown.
pub struct IsolationSession<H: IommuHardware> {
    hw: H,
    funcs: Vec<(PciFuncInfo, u16)>,
    devids: Vec<u16>,
    mapped_mib: usize,
    attach_wait_ok: bool,
    released: bool,
}

impl<H: IommuHardware> IsolationSession<H> {
    /// Attaches all `funcs` into AMD-Vi domain `1` over `[guest_hpa, guest_hpa + guest_bytes)`.
    ///
    /// Fails closed (releasing the busy lock and rolling back AMD-Vi state) if quiesce or
    /// `COMPLETION_WAIT` fails.
    pub fn attach(
        mut hw: H,
        funcs: Vec<PciFuncInfo>,
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<Self, String> {
        if funcs.is_empty() {
            hw.release_busy_lock();
            return Err(String::from("no NVIDIA PCI GPU functions found for IOMMU isolation"));
        }
        if let Err(err) = validate_guest_span(guest_hpa, guest_bytes) {
            hw.release_busy_lock();
            return Err(err);
        }
        if hw.is_enabled() {
            hw.release_busy_lock();
            return Err(String::from("AMD-Vi already active before attach"));
        }

        let mut saved_funcs = Vec::with_capacity(funcs.len());
        for func in &funcs {
            let saved_cmd = hw.read_pci_command(*func);
            if !hw.quiesce_dma(*func) {
                for &(prev_func, prev_cmd) in &saved_funcs {
                    hw.write_pci_command(prev_func, prev_cmd);
                }
                hw.release_busy_lock();
                return Err(format!(
                    "PCI {:02x}:{:02x}.{} did not drain DMA transactions before AMD-Vi attach",
                    func.bus, func.dev, func.func
                ));
            }
            saved_funcs.push((*func, saved_cmd));
        }

        if let Err(err) = hw.program_and_enable(&funcs, guest_hpa, guest_bytes) {
            for &(func, saved_cmd) in &saved_funcs {
                hw.write_pci_command(func, saved_cmd);
            }
            hw.release_busy_lock();
            return Err(err);
        }

        let devids: Vec<u16> = funcs.iter().map(|f| f.devid()).collect();
        let attach_wait_ok = hw.flush_devids_sync(&devids);
        if !attach_wait_ok {
            hw.write_passthrough_dtes(&devids);
            let rollback_ok = hw.flush_devids_sync(&devids);
            hw.clear_io_page_tables();
            hw.restore_iommu_registers();
            if rollback_ok {
                for &(func, saved_cmd) in &saved_funcs {
                    hw.write_pci_command(func, saved_cmd);
                }
            } else {
                for &(func, _) in &saved_funcs {
                    hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
                }
            }
            hw.release_busy_lock();
            return Err(String::from(
                "AMD-Vi attach COMPLETION_WAIT timed out; domain rolled back",
            ));
        }

        Ok(Self {
            hw,
            funcs: saved_funcs,
            devids,
            mapped_mib: guest_bytes >> 20,
            attach_wait_ok,
            released: false,
        })
    }

    fn teardown(&mut self, reset: TeardownReset) -> TeardownOutcome {
        // 1. Quiesce DMA across every slot function while AMD-Vi still confines them to guest RAM.
        let mut quiesce_ok = true;
        for &(func, _) in &self.funcs {
            if !self.hw.quiesce_dma(func) {
                quiesce_ok = false;
            }
        }

        // 2. Optionally run FLR on every FLR-capable slot function before switching DTEs back.
        let mut flr_outcomes = Vec::new();
        let mut flr_attempted = 0usize;
        let mut flr_ok = true;
        if reset == TeardownReset::FlrSupportedFuncs {
            for &(func, _) in &self.funcs {
                if func.flr_supported {
                    flr_attempted += 1;
                    let result = self.hw.flr_func_silenced(func);
                    if !matches!(result, Ok(r) if r.trans_pending_cleared) {
                        flr_ok = false;
                    }
                    flr_outcomes.push(FuncFlrOutcome { func, result });
                }
            }
        }

        // 3. Restore passthrough DTEs, flush IOMMU caches, snapshot events, clear IO page tables,
        //    and restore pre-attach AMD-Vi MMIO registers.
        self.hw.write_passthrough_dtes(&self.devids);
        let detach_wait_ok = self.hw.flush_devids_sync(&self.devids);
        let evts = self.hw.read_event_log();
        self.hw.clear_io_page_tables();
        self.hw.restore_iommu_registers();

        // 4. Restore host PCI_COMMAND only if every DMA-isolation invariant held cleanly.
        let cmd_restored = quiesce_ok && flr_ok && detach_wait_ok && evts.count == 0;
        if cmd_restored {
            for &(func, saved_cmd) in &self.funcs {
                self.hw.write_pci_command(func, saved_cmd);
            }
        } else {
            for &(func, _) in &self.funcs {
                self.hw.write_pci_command(func, PCI_CMD_INTX_DISABLE);
            }
        }

        self.released = true;
        self.hw.release_busy_lock();

        let summary = IsolationSummary {
            domid: GUEST_GPU_DOMID,
            mapped_mib: self.mapped_mib,
            devids: self.devids.clone(),
            attach_wait_ok: self.attach_wait_ok,
            detach_wait_ok,
            quiesce_ok,
            flr_attempted,
            flr_ok,
            cmd_restored,
            evt_count: evts.count,
            first_evt: evts.first,
        };
        TeardownOutcome { summary, flr_outcomes }
    }

    /// Quiesces DMA, runs the requested reset policy, restores AMD-Vi, and returns telemetry.
    pub fn release_with_reset(mut self, reset: TeardownReset) -> TeardownOutcome {
        self.teardown(reset)
    }

    /// Releases the isolation domain using full multi-function FLR teardown.
    pub fn release(mut self) -> IsolationSummary {
        self.teardown(TeardownReset::FlrSupportedFuncs).summary
    }
}

impl<H: IommuHardware> Drop for IsolationSession<H> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.teardown(TeardownReset::FlrSupportedFuncs);
        }
    }
}
