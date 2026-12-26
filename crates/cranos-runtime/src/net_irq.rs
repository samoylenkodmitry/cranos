//! Pure-safe PCI MSI capability math and NAPI-style wired NIC RX interrupt state machine
//! (`#415` point 139).
//!
//! Shared between CranOS's bare-metal RTL8168 / Intel E1000e kernel drivers and host integration
//! tests with `#![forbid(unsafe_code)]`:
//! - Decodes 32-bit and 64-bit PCI MSI capabilities (`cap_id = 0x05`) and computes physical-mode
//!   LAPIC MSI address/data registers targeting Core 0 (BSP) with INTx cleanly disabled,
//! - Enforces a zero-race NAPI-style idle wakeup protocol: NIC RX interrupts remain masked during
//!   active polling and packet bursts, arm immediately before BSP enters idle `HLT`/CC6 with a
//!   post-unmask RX descriptor double-check to catch arrival races, and mask again on wake,
//! - Handles ACPI S3 suspend/resume teardown and clean MSI re-programming.

#![forbid(unsafe_code)]

/// Standard PCI Capability ID for Message Signaled Interrupts (MSI).
pub const PCI_CAP_ID_MSI: u8 = 0x05;
/// Standard PCI Capability ID for MSI-X (must be disabled when enabling MSI).
pub const PCI_CAP_ID_MSIX: u8 = 0x11;

/// PCI Command bit 1: Memory Space Enable.
pub const PCI_CMD_MEM_SPACE: u16 = 1 << 1;
/// PCI Command bit 2: Bus Master Enable.
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
/// PCI Command bit 10: Legacy INTx Interrupt Disable.
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;

/// Base physical LAPIC MSI message address on x86-64 (`0xFEE0_0000`).
pub const LAPIC_MSI_BASE_ADDR: u32 = 0xFEE0_0000;

/// Realtek RTL8168/8111/8411 16-bit Interrupt Mask Register (`IntrMask`).
pub const RTL8168_REG_INTR_MASK: usize = 0x3C;
/// Realtek RTL8168/8111/8411 16-bit W1C Interrupt Status Register (`IntrStatus`).
pub const RTL8168_REG_INTR_STATUS: usize = 0x3E;
/// Realtek RTL8168/8111/8411 16-bit Interrupt Mitigation Register (`IntrMitigate`).
pub const RTL8168_REG_INTR_MITIGATE: usize = 0xE2;
/// Realtek `IntrMask` / `IntrStatus` bit 0: Receive OK (`ROK`).
pub const RTL8168_INTR_ROK: u16 = 0x0001;
/// Realtek `IntrMask` / `IntrStatus` bit 1: Receive Error (`RER`).
pub const RTL8168_INTR_RER: u16 = 0x0002;
/// Realtek `IntrMask` / `IntrStatus` bit 4: RX Descriptor Unavailable (`RDU`).
pub const RTL8168_INTR_RDU: u16 = 0x0010;
/// Realtek `IntrMask` armed while BSP is idle (`ROK | RER | RDU`).
pub const RTL8168_INTR_MASK_RX: u16 = RTL8168_INTR_ROK | RTL8168_INTR_RER | RTL8168_INTR_RDU;
/// Realtek `IntrMitigate` value (`0`) for zero artificial delay on the first idle RX packet
/// (active bursts are already interrupt-free because NAPI masks `IntrMask = 0` on wake).
pub const RTL8168_INTR_MITIGATE_IMMEDIATE: u16 = 0x0000;

/// Intel E1000/E1000e 32-bit Interrupt Cause Read (`ICR`).
pub const E1000_REG_ICR: usize = 0x00C0;
/// Intel E1000/E1000e 32-bit Interrupt Throttling Register (`ITR`, 256 ns units).
pub const E1000_REG_ITR: usize = 0x00C4;
/// Intel E1000/E1000e 32-bit Interrupt Mask Set (`IMS`).
pub const E1000_REG_IMS: usize = 0x00D0;
/// Intel E1000/E1000e 32-bit Interrupt Mask Clear (`IMC`).
pub const E1000_REG_IMC: usize = 0x00D8;
/// Intel E1000/E1000e 32-bit Receive Delay Timer (`RDTR`).
pub const E1000_REG_RDTR: usize = 0x2820;
/// Intel E1000/E1000e 32-bit Receive Absolute Delay Timer (`RADV`).
pub const E1000_REG_RADV: usize = 0x282C;
/// Intel `IMS` bit 4: Receive Descriptor Minimum Threshold (`RXDMT0`).
pub const E1000_IMS_RXDMT0: u32 = 1 << 4;
/// Intel `IMS` bit 6: Receiver Overrun (`RXO`).
pub const E1000_IMS_RXO: u32 = 1 << 6;
/// Intel `IMS` bit 7: Receiver Timer Interrupt (`RXT0`).
pub const E1000_IMS_RXT0: u32 = 1 << 7;
/// Intel `IMS` armed while BSP is idle (`RXT0 | RXDMT0 | RXO`).
pub const E1000_IMS_MASK_RX: u32 = E1000_IMS_RXT0 | E1000_IMS_RXDMT0 | E1000_IMS_RXO;
/// Intel `ITR` interval (`976 * 256 ns = 249.856 us`, capping burst MSI rate at ~4 kHz while
/// imposing zero delay on the first packet after an idle pause >= 250 us).
pub const E1000_ITR_250US: u32 = 976;

/// Intel AX200 (`8086:2723`) 8-bit CSR Interrupt Coalescing Register (32 us units).
pub const AX200_REG_CSR_INT_COALESCING: usize = 0x004;
/// Intel AX200 32-bit W1C CSR Interrupt Status Register (`CSR_INT`).
pub const AX200_REG_CSR_INT: usize = 0x008;
/// Intel AX200 32-bit CSR Interrupt Mask Register (`CSR_INT_MASK`).
pub const AX200_REG_CSR_INT_MASK: usize = 0x00C;
/// Intel AX200 32-bit W1C Flow Handler Interrupt Status Register (`CSR_FH_INT_STATUS`).
pub const AX200_REG_CSR_FH_INT_STATUS: usize = 0x010;
/// Intel AX200 `CSR_INT` bit 31: Flow Handler RX DMA completion (`CSR_INT_BIT_FH_RX`).
pub const AX200_CSR_INT_BIT_FH_RX: u32 = 1 << 31;
/// Intel AX200 `CSR_INT` bit 29: Hardware fatal error (`CSR_INT_BIT_HW_ERR`).
pub const AX200_CSR_INT_BIT_HW_ERR: u32 = 1 << 29;
/// Intel AX200 `CSR_INT` bit 28: Periodic RX timer (`CSR_INT_BIT_RX_PERIODIC`).
pub const AX200_CSR_INT_BIT_RX_PERIODIC: u32 = 1 << 28;
/// Intel AX200 `CSR_INT` bit 27: Flow Handler TX completion (`CSR_INT_BIT_FH_TX`).
pub const AX200_CSR_INT_BIT_FH_TX: u32 = 1 << 27;
/// Intel AX200 `CSR_INT` bit 25: Firmware software error (`CSR_INT_BIT_SW_ERR`).
pub const AX200_CSR_INT_BIT_SW_ERR: u32 = 1 << 25;
/// Intel AX200 `CSR_INT` bit 7: Hardware RF-kill switch change (`CSR_INT_BIT_RF_KILL`).
pub const AX200_CSR_INT_BIT_RF_KILL: u32 = 1 << 7;
/// Intel AX200 `CSR_INT` bit 3: Software RX / firmware notification (`CSR_INT_BIT_SW_RX`).
pub const AX200_CSR_INT_BIT_SW_RX: u32 = 1 << 3;
/// Intel AX200 `CSR_INT` bit 1: NIC wakeup (`CSR_INT_BIT_WAKEUP`).
pub const AX200_CSR_INT_BIT_WAKEUP: u32 = 1 << 1;
/// Intel AX200 `CSR_INT_MASK` armed during idle sleep: RX DMA + SW RX + fatal/RF-kill wakeups.
/// Excludes `FH_TX`, `RX_PERIODIC`, and `WAKEUP` to prevent spurious non-RX wakes.
pub const AX200_CSR_INT_MASK_RX: u32 = AX200_CSR_INT_BIT_FH_RX
    | AX200_CSR_INT_BIT_SW_RX
    | AX200_CSR_INT_BIT_HW_ERR
    | AX200_CSR_INT_BIT_SW_ERR
    | AX200_CSR_INT_BIT_RF_KILL;
/// Intel AX200 `CSR_INT` W1C acknowledge mask used by NAPI arm/disarm paths.
/// Preserves `HW_ERR`, `SW_ERR`, and `RF_KILL` bits so `poll_hw_internal` never misses faults.
pub const AX200_CSR_INT_ACK_RX: u32 = AX200_CSR_INT_BIT_FH_RX
    | AX200_CSR_INT_BIT_SW_RX
    | AX200_CSR_INT_BIT_RX_PERIODIC
    | AX200_CSR_INT_BIT_FH_TX
    | AX200_CSR_INT_BIT_WAKEUP;
/// Intel AX200 `CSR_INT_COALESCING` setting (`2 * 32 us = 64 us`) for crisp idle wakeup latency
/// while active bursts stay hardware-masked under NAPI.
pub const AX200_INT_COALESCING_64US: u8 = 0x02;

/// Returns `true` when raw Realtek RTL8168/8111/8125 `IntrStatus` (`0x3E`) indicates a genuine
/// hardware RX interrupt (ignoring bus-unplugged `0xFFFF` and non-RX status bits like `TOK`).
pub const fn rtl8168_status_has_rx_irq(intr_status: u16) -> bool {
    intr_status != u16::MAX && (intr_status & RTL8168_INTR_MASK_RX) != 0
}

/// Returns `true` when raw Intel E1000/E1000e `ICR` (`0x00C0`) indicates a genuine hardware RX
/// interrupt (ignoring bus-unplugged `0xFFFF_FFFF` and non-RX bits such as `TXDW`/`LSC`).
pub const fn e1000_status_has_rx_irq(icr: u32) -> bool {
    icr != u32::MAX && (icr & E1000_IMS_MASK_RX) != 0
}

/// Returns `true` when raw AX200 `CSR_INT` / `CSR_FH_INT_STATUS` readings indicate a genuine
/// hardware RX interrupt (ignoring bus-unplugged `0xFFFF_FFFF` and power-gated `0xA5A5_A5A*`
/// sentinels, and ignoring non-RX bits such as `HW_ERR` / `RF_KILL`).
pub const fn ax200_status_has_rx_irq(csr_int: u32, fh_int: u32) -> bool {
    let csr_valid = csr_int != u32::MAX && (csr_int & 0xFFFF_FFF0) != 0xA5A5_A5A0;
    let fh_valid = fh_int != u32::MAX && (fh_int & 0xFFFF_FFF0) != 0xA5A5_A5A0;
    (csr_valid && (csr_int & AX200_CSR_INT_ACK_RX) != 0) || (fh_valid && fh_int != 0)
}

/// Decoded layout of a PCI Message Signaled Interrupts (MSI) capability structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsiLayout {
    /// Byte offset of the MSI capability header in PCI configuration space (`>= 0x40`).
    pub cap_offset: u8,
    /// `true` when bit 7 (64-bit Address Capable) is set in Message Control.
    pub is_64bit: bool,
    /// `true` when bit 8 (Per-Vector Masking Capable) is set in Message Control.
    pub per_vector_masking: bool,
    /// Log2 of the device's requested multiple-message count (`bits 3:1`).
    pub multiple_msg_capable_log2: u8,
}

impl PciMsiLayout {
    /// Decodes an MSI capability at `cap_offset` from its 16-bit Message Control register.
    /// Returns `None` if `cap_offset` is invalid (below `0x40`, misaligned, or overflows 256-byte
    /// standard PCI config space).
    pub const fn decode(cap_offset: u8, msg_ctrl: u16) -> Option<Self> {
        if cap_offset < 0x40 || (cap_offset & 0x03) != 0 {
            return None;
        }
        let is_64bit = (msg_ctrl & (1 << 7)) != 0;
        let per_vector_masking = (msg_ctrl & (1 << 8)) != 0;
        let needed_bytes: u16 = match (is_64bit, per_vector_masking) {
            (false, false) => 12,
            (true, false) => 16,
            (false, true) => 20,
            (true, true) => 24,
        };
        if (cap_offset as u16) + needed_bytes > 0x100 {
            return None;
        }
        Some(Self {
            cap_offset,
            is_64bit,
            per_vector_masking,
            multiple_msg_capable_log2: ((msg_ctrl >> 1) & 0x07) as u8,
        })
    }

    /// Config-space byte offset of the 16-bit Message Control register.
    pub const fn ctrl_offset(self) -> u8 {
        self.cap_offset + 2
    }

    /// Config-space byte offset of the 32-bit Message Address (lower dword).
    pub const fn addr_lo_offset(self) -> u8 {
        self.cap_offset + 4
    }

    /// Config-space byte offset of the 32-bit Message Upper Address (64-bit MSI only).
    pub const fn addr_hi_offset(self) -> Option<u8> {
        if self.is_64bit {
            Some(self.cap_offset + 8)
        } else {
            None
        }
    }

    /// Config-space byte offset of the 16-bit Message Data register.
    pub const fn data_offset(self) -> u8 {
        if self.is_64bit {
            self.cap_offset + 12
        } else {
            self.cap_offset + 8
        }
    }

    /// Config-space byte offset of the 32-bit Mask Bits register (when per-vector masking exists).
    pub const fn mask_offset(self) -> Option<u8> {
        if !self.per_vector_masking {
            return None;
        }
        Some(if self.is_64bit {
            self.cap_offset + 16
        } else {
            self.cap_offset + 12
        })
    }

    /// Computes the Message Control value with MSI disabled (used before reprogramming registers
    /// or during S3 suspend / reboot teardown).
    pub const fn disable_ctrl(raw_ctrl: u16) -> u16 {
        raw_ctrl & !0x0001
    }

    /// Computes the Message Control value enabling a single MSI vector (`MME = 0`, `Enable = 1`).
    pub const fn enable_single_vector_ctrl(raw_ctrl: u16) -> u16 {
        (raw_ctrl & !(0x07 << 4)) | 0x0001
    }

    /// Computes the 16-bit PCI Command value required for MSI DMA operation:
    /// Memory Space Enable + Bus Master Enable + legacy INTx Disable.
    pub const fn pci_cmd_for_msi(raw_cmd: u16) -> u16 {
        raw_cmd | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE
    }

    /// Clears bit 15 (`MSI-X Enable`) in an MSI-X Message Control register so MSI and MSI-X
    /// are never enabled simultaneously on dual-capability NICs such as Intel 82574L (`e1000e`).
    pub const fn disable_msix_ctrl(raw_msix_ctrl: u16) -> u16 {
        raw_msix_ctrl & !(1 << 15)
    }
}

/// x86-64 physical-destination LAPIC MSI address/data payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsiAddrData {
    /// Lower 32 bits of the LAPIC MSI message address (`0xFEE0_0000 | (apic_id << 12)`).
    pub addr_lo: u32,
    /// Upper 32 bits of the LAPIC MSI message address (`0` for standard xAPIC physical delivery).
    pub addr_hi: u32,
    /// 16-bit MSI message data (Fixed delivery mode, Edge-triggered, vector in bits `7:0`).
    pub data: u16,
}

impl MsiAddrData {
    /// Encodes a fixed, edge-triggered physical-destination MSI targeting `bsp_apic_id` and
    /// IDT `vector`. Fails closed if `vector` is an x86 exception/spurious vector or if
    /// `bsp_apic_id` cannot be addressed in 8-bit physical MSI format without interrupt remapping.
    pub const fn for_bsp_physical(vector: u8, bsp_apic_id: u32) -> Option<Self> {
        if vector < 0x20 || vector == 0xFF || bsp_apic_id > 0xFF {
            return None;
        }
        Some(Self {
            addr_lo: LAPIC_MSI_BASE_ADDR | (bsp_apic_id << 12),
            addr_hi: 0,
            data: vector as u16,
        })
    }
}

/// Active PCI MSI configuration recorded on a wired NIC once programmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMsiInfo {
    /// PCI configuration space offset of the MSI capability.
    pub cap_offset: u8,
    /// Whether the capability uses 64-bit MSI addressing.
    pub is_64bit: bool,
    /// Whether the capability supports per-vector masking.
    pub per_vector_masking: bool,
    /// IDT vector targeted by this NIC's MSI interrupts.
    pub vector: u8,
    /// Physical LAPIC destination ID (Core 0 / BSP).
    pub dest_apic_id: u32,
}

/// Wired NIC interrupt delivery mode reported in status telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrqMode {
    /// Polling-only mode (device lacks MSI capability or MSI could not be enabled).
    #[default]
    None,
    /// PCI Message Signaled Interrupts targeting BSP LAPIC.
    Msi,
}

impl IrqMode {
    /// Returns `"msi"` or `"none"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Msi => "msi",
        }
    }
}

/// Result of attempting to arm a NIC's RX interrupt immediately before BSP enters idle sleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmOutcome {
    /// NIC RX interrupt is armed and the post-unmask RX ring check confirmed no packet is waiting.
    ArmedForIdle,
    /// A packet was already present (either before unmasking or in the unmask race window);
    /// NIC RX interrupt has been re-masked so BSP must skip `HLT` and drain RX immediately.
    RxAlreadyPending,
    /// NIC does not have hardware MSI enabled; caller proceeds with normal timer-based idle wait.
    NotCapable,
}

/// Hardware register operations implemented by each wired NIC driver (`NicHw`) and mock test NICs.
pub trait NicIrqOps {
    /// Clears any stale latched hardware interrupt status (`IntrStatus` W1C or `ICR` read).
    fn clear_hw_irq_status(&self);
    /// Masks all NIC hardware interrupts (`IntrMask = 0` or `IMC = u32::MAX`).
    fn mask_hw_rx_irq(&self);
    /// Unmasks RX interrupts (`IntrMask = 0x0013` or `IMS = 0x00D0`) and performs a PCIe readback
    /// flush so the unmask is globally visible before checking host RAM descriptors.
    fn unmask_hw_rx_irq_and_flush(&self);
    /// Non-destructively inspects the next host-RAM RX descriptor (`OWN == 0` / `DD == 1`) with
    /// zero MMIO reads, returning `true` if a completed frame is waiting to be drained.
    fn has_pending_rx_descriptor(&self) -> bool;
    /// Masks RX interrupts, inspects and clears latched hardware RX interrupt status, and returns
    /// `true` if this NIC actually triggered an RX interrupt or has a completed RX descriptor.
    ///
    /// Used by [`NicIrqState::disarm_on_shared_wake`] when multiple NICs (e.g., wired RTL8168 and
    /// Intel AX200 Wi-Fi) share the same MSI vector so only the waking NIC increments `wakes`.
    fn mask_and_check_rx_irq_cause(&self) -> bool {
        self.mask_hw_rx_irq();
        self.clear_hw_irq_status();
        true
    }
}

/// Snapshot of wired NIC RX interrupt telemetry exposed via `/health` and `/api/net`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NicIrqStats {
    /// Active interrupt delivery mode (`IrqMode::Msi` or `IrqMode::None`).
    pub mode: IrqMode,
    /// Active host IDT vector (`0` when `mode == IrqMode::None`).
    pub vector: u8,
    /// Number of times the NIC RX interrupt was armed before an idle `HLT`/CC6 sleep.
    pub arms: u64,
    /// Number of idle sleeps woken by a NIC RX interrupt.
    pub wakes: u64,
    /// Number of arm attempts aborted cleanly because an RX descriptor arrived before sleep.
    pub races_caught: u64,
}

/// NAPI-style per-NIC RX interrupt state machine enforcing zero-race arming, burst masking,
/// and S3 suspend/resume restoration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NicIrqState {
    msi: Option<PciMsiInfo>,
    armed: bool,
    arms: u64,
    wakes: u64,
    races_caught: u64,
}

impl NicIrqState {
    /// Creates a state machine for a polling-only NIC with no MSI capability.
    pub const fn disabled() -> Self {
        Self {
            msi: None,
            armed: false,
            arms: 0,
            wakes: 0,
            races_caught: 0,
        }
    }

    /// Creates a state machine for a NIC whose PCI MSI capability has been programmed.
    /// The hardware RX interrupt mask must start masked (`0`) until [`Self::arm_for_idle`] runs.
    pub const fn with_msi(msi: PciMsiInfo) -> Self {
        Self {
            msi: Some(msi),
            armed: false,
            arms: 0,
            wakes: 0,
            races_caught: 0,
        }
    }

    /// Returns `true` when PCI MSI is active on this NIC.
    pub const fn is_msi_enabled(&self) -> bool {
        self.msi.is_some()
    }

    /// Returns `true` when RX interrupts are currently unmasked for an idle wait.
    pub const fn is_armed(&self) -> bool {
        self.armed
    }

    /// Returns the active [`PciMsiInfo`], if MSI is enabled.
    pub const fn msi_info(&self) -> Option<PciMsiInfo> {
        self.msi
    }

    /// Returns a telemetry snapshot for status reporting.
    pub const fn stats(&self) -> NicIrqStats {
        match self.msi {
            Some(info) => NicIrqStats {
                mode: IrqMode::Msi,
                vector: info.vector,
                arms: self.arms,
                wakes: self.wakes,
                races_caught: self.races_caught,
            },
            None => NicIrqStats {
                mode: IrqMode::None,
                vector: 0,
                arms: self.arms,
                wakes: self.wakes,
                races_caught: self.races_caught,
            },
        }
    }

    /// Zero-race NAPI idle arm sequence:
    /// 1. Checks whether an RX frame is already waiting in host RAM before touching MMIO,
    /// 2. Clears stale hardware interrupt status,
    /// 3. Unmasks RX interrupts and flushes the PCIe posted write,
    /// 4. Re-checks the head RX descriptor AFTER unmasking; if a frame landed in the race window,
    ///    immediately re-masks and clears hardware status and returns [`ArmOutcome::RxAlreadyPending`].
    pub fn arm_for_idle(&mut self, ops: &impl NicIrqOps) -> ArmOutcome {
        if self.msi.is_none() {
            return ArmOutcome::NotCapable;
        }
        if ops.has_pending_rx_descriptor() {
            if self.armed {
                ops.mask_hw_rx_irq();
                ops.clear_hw_irq_status();
                self.armed = false;
            }
            self.races_caught = self.races_caught.saturating_add(1);
            return ArmOutcome::RxAlreadyPending;
        }

        ops.clear_hw_irq_status();
        ops.unmask_hw_rx_irq_and_flush();

        if ops.has_pending_rx_descriptor() {
            ops.mask_hw_rx_irq();
            ops.clear_hw_irq_status();
            self.armed = false;
            self.races_caught = self.races_caught.saturating_add(1);
            return ArmOutcome::RxAlreadyPending;
        }

        self.armed = true;
        self.arms = self.arms.saturating_add(1);
        ArmOutcome::ArmedForIdle
    }

    /// Disarms RX interrupts immediately after BSP wakes from idle (or on abort of an idle arm),
    /// ensuring active polling and packet bursts execute with hardware RX interrupts masked.
    /// Returns `true` when `irq_fired` indicated an actual NIC RX wakeup.
    pub fn disarm_on_wake(&mut self, ops: &impl NicIrqOps, irq_fired: bool) -> bool {
        if self.msi.is_none() {
            self.armed = false;
            return false;
        }
        if !self.armed && !irq_fired {
            return false;
        }
        ops.mask_hw_rx_irq();
        ops.clear_hw_irq_status();
        self.armed = false;
        if irq_fired {
            self.wakes = self.wakes.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Disarms RX interrupts immediately after BSP wakes from idle on a shared MSI vector,
    /// attributing the wake to this NIC only when it was armed AND its own hardware RX cause
    /// register or RX descriptor ring confirms an RX event via
    /// [`NicIrqOps::mask_and_check_rx_irq_cause`].
    pub fn disarm_on_shared_wake(&mut self, ops: &impl NicIrqOps, vector_fired: bool) -> bool {
        if self.msi.is_none() {
            self.armed = false;
            return false;
        }
        let was_armed = self.armed;
        if !was_armed && !vector_fired {
            return false;
        }
        self.armed = false;
        if vector_fired && was_armed {
            if ops.mask_and_check_rx_irq_cause() {
                self.wakes = self.wakes.saturating_add(1);
                return true;
            }
            return false;
        }
        ops.mask_hw_rx_irq();
        ops.clear_hw_irq_status();
        false
    }

    /// Quiesces interrupt state prior to ACPI S3 sleep or reboot teardown.
    pub fn on_suspend(&mut self, ops: &impl NicIrqOps) {
        if self.msi.is_some() {
            ops.mask_hw_rx_irq();
            ops.clear_hw_irq_status();
        }
        self.armed = false;
    }

    /// Updates MSI state after ACPI S3 resume and guarantees RX interrupts start cleanly masked.
    pub fn on_resume(&mut self, restored_msi: Option<PciMsiInfo>, ops: &impl NicIrqOps) {
        self.msi = restored_msi;
        self.armed = false;
        if self.msi.is_some() {
            ops.mask_hw_rx_irq();
            ops.clear_hw_irq_status();
        }
    }
}

/// Lifecycle phase gating when Intel AX200 hardware RX MSI interrupts may be armed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ax200Lifecycle {
    /// Device probed or freshly reset; firmware has not finished MVM initialization.
    #[default]
    Uninitialized,
    /// Firmware download and ALIVE / init handshake in progress (PCI MSI must stay disabled).
    FirmwareLoading,
    /// Firmware ALIVE + MVM initialized + RFH RX ring primed and radio active.
    Ready,
    /// Hardware RF-kill switch engaged; RX MSI arming is suppressed until radio resumes.
    RfKillBlocked,
    /// Device suspended for ACPI S3 or quiesced for reboot/shutdown.
    Suspended,
}

/// Lifecycle-gated NAPI RX interrupt controller for Intel AX200 (`8086:2723`) Wi-Fi.
///
/// Guarantees `CSR_INT_MASK` is never unmasked for idle wakeups during firmware load, reset,
/// RF-kill, or suspend, while preserving the exact zero-race post-unmask descriptor double-check
/// used by wired Ethernet NICs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200IrqGate {
    lifecycle: Ax200Lifecycle,
    inner: NicIrqState,
}

impl Default for Ax200IrqGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Ax200IrqGate {
    /// Creates an uninitialized AX200 IRQ gate with MSI disabled.
    pub const fn new() -> Self {
        Self {
            lifecycle: Ax200Lifecycle::Uninitialized,
            inner: NicIrqState::disabled(),
        }
    }

    /// Returns the current [`Ax200Lifecycle`] phase.
    pub const fn lifecycle(&self) -> Ax200Lifecycle {
        self.lifecycle
    }

    /// Returns `true` only when the radio is [`Ax200Lifecycle::Ready`] and PCI MSI is enabled.
    pub const fn is_ready_for_msi(&self) -> bool {
        matches!(self.lifecycle, Ax200Lifecycle::Ready) && self.inner.is_msi_enabled()
    }

    /// Returns `true` when `CSR_INT_MASK` is currently armed for an idle sleep.
    pub const fn is_armed(&self) -> bool {
        self.inner.is_armed()
    }

    /// Returns current AX200 IRQ telemetry (reports [`IrqMode::None`] while not ready/active).
    pub const fn stats(&self) -> NicIrqStats {
        let mut st = self.inner.stats();
        if !matches!(self.lifecycle, Ax200Lifecycle::Ready) {
            st.mode = IrqMode::None;
            st.vector = 0;
        }
        st
    }

    /// Marks the start of firmware load or reload, disabling MSI arming until `on_firmware_ready`.
    pub fn begin_firmware_load(&mut self, ops: &impl NicIrqOps) {
        self.inner.on_suspend(ops);
        self.inner.on_resume(None, ops);
        self.lifecycle = Ax200Lifecycle::FirmwareLoading;
    }

    /// Transitions AX200 into [`Ax200Lifecycle::Ready`] after `finish_mvm_init` and PCI MSI setup,
    /// ensuring `CSR_INT_MASK` starts cleanly masked until the first idle sleep.
    pub fn on_firmware_ready(&mut self, msi: Option<PciMsiInfo>, ops: &impl NicIrqOps) {
        self.lifecycle = Ax200Lifecycle::Ready;
        self.inner.on_resume(msi, ops);
    }

    /// Updates hardware RF-kill gating; engaging RF-kill immediately masks RX interrupts.
    pub fn on_rfkill_changed(&mut self, rfkill_blocked: bool, ops: &impl NicIrqOps) {
        if rfkill_blocked {
            self.inner.on_suspend(ops);
            self.lifecycle = Ax200Lifecycle::RfKillBlocked;
        } else if self.lifecycle == Ax200Lifecycle::RfKillBlocked {
            self.lifecycle = Ax200Lifecycle::Ready;
            if self.inner.is_msi_enabled() {
                ops.mask_hw_rx_irq();
                ops.clear_hw_irq_status();
            }
        }
    }

    /// Arms AX200 RX MSI before BSP idle sleep ONLY when [`Ax200Lifecycle::Ready`].
    pub fn arm_for_idle(&mut self, ops: &impl NicIrqOps) -> ArmOutcome {
        if self.lifecycle != Ax200Lifecycle::Ready {
            return ArmOutcome::NotCapable;
        }
        self.inner.arm_for_idle(ops)
    }

    /// Masks AX200 `CSR_INT_MASK` immediately upon waking from idle sleep.
    pub fn disarm_on_wake(&mut self, ops: &impl NicIrqOps, irq_fired: bool) -> bool {
        self.inner.disarm_on_wake(ops, irq_fired)
    }

    /// Quiesces AX200 interrupt state on S3 suspend or reboot shutdown.
    pub fn on_suspend(&mut self, ops: &impl NicIrqOps) {
        self.inner.on_suspend(ops);
        self.lifecycle = Ax200Lifecycle::Suspended;
    }

    /// Resets AX200 IRQ state back to [`Ax200Lifecycle::Uninitialized`] on hardware reset.
    pub fn on_reset(&mut self, ops: &impl NicIrqOps) {
        self.inner.on_suspend(ops);
        self.inner.on_resume(None, ops);
        self.lifecycle = Ax200Lifecycle::Uninitialized;
    }
}
