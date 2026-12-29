//! Pure per-vCPU virtual Local APIC (`xAPIC` MMIO `0xFEE0_0000..0xFEE0_1000` and
//! `x2APIC` MSRs `0x800..=0x83F`) state machine for multi-vCPU AMD `SVM` Linux micro-VMs.
//!
//! Handles ID, Version, TPR, EOI, LDR, DFR, SVR, 256-bit ISR/IRR priority resolution,
//! ICR (`INIT`, `SIPI`, `Fixed`, `SELF_IPI` with physical, flat/cluster logical, and
//! shorthand destinations), and a TSC-backed Local APIC timer (one-shot & periodic modes)
//! so each Linux vCPU runs independent high-resolution timers and low-exit SMP IPIs.

#![forbid(unsafe_code)]

/// First x2APIC MSR index (`IA32_X2APIC_APICID` is `0x802`).
pub const X2APIC_MSR_BASE: u32 = 0x800;
/// Last x2APIC MSR index (`IA32_X2APIC_SELF_IPI`).
pub const X2APIC_MSR_END: u32 = 0x83F;
/// `IA32_APIC_BASE` bit 10: x2APIC mode enable (`EXTD`).
pub const APIC_BASE_EXTD: u64 = 1 << 10;
/// `IA32_APIC_BASE` bit 11: global APIC enable (`EN`).
pub const APIC_BASE_EN: u64 = 1 << 11;

/// Target specification decoded from an APIC `ICR` write (`xAPIC` or `x2APIC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IpiDest {
    /// Physical APIC ID (`0xFF` = broadcast).
    Physical(u8),
    /// Logical destination mask (`xAPIC` flat model: `ICR_HI >> 24`).
    Logical(u8),
    /// Logical destination mask (`x2APIC` cluster model: `[31:16]` cluster, `[15:0]` bitmask).
    LogicalX2(u32),
    SelfOnly,
    AllIncludingSelf,
    AllExcludingSelf,
}

/// Side effect produced by writing the virtual LAPIC `ICR_LO` (`0x300`) register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcrAction {
    None,
    Init { dest: IpiDest },
    Sipi { dest: IpiDest, vector: u8 },
    Fixed { dest: IpiDest, vector: u8 },
    Nmi { dest: IpiDest },
}

/// Virtual LAPIC timer base bus frequency (`100 MHz` divided by `DCR`), converted
/// into host TSC ticks using the host's calibrated `tsc_hz`.
pub const VLAPIC_BUS_HZ: u64 = 100_000_000;

/// The timer rate of a guest that starts from a PC firmware. OVMF does not measure the timer. It
/// counts with this rate. With a lower rate each wait of the firmware takes longer than it asked for.
pub const PC_LAPIC_BUS_HZ: u64 = 1_000_000_000;

/// Per-vCPU virtual Local APIC registers and timer state.
#[derive(Clone, Debug)]
pub struct VirtualLapic {
    apic_id: u8,
    x2apic: bool,
    tpr: u32,
    ldr: u32,
    dfr: u32,
    svr: u32,
    icr_lo: u32,
    icr_hi: u32,
    lvt: [u32; 6],
    timer_init: u32,
    timer_dcr: u32,
    timer_deadline_tsc: Option<u64>,
    timer_period_tsc: u64,
    tsc_hz: u64,
    bus_hz: u64,
    isr: [u64; 4],
}

/// Serializable snapshot of one [`VirtualLapic`] for multi-vCPU VM snapshot/restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VlapicState {
    pub x2apic: bool,
    pub tpr: u32,
    pub ldr: u32,
    pub dfr: u32,
    pub svr: u32,
    pub icr_lo: u32,
    pub icr_hi: u32,
    pub lvt: [u32; 6],
    pub timer_init: u32,
    pub timer_dcr: u32,
    pub timer_remaining_tsc: u64,
    pub timer_period_tsc: u64,
    pub isr: [u64; 4],
}

impl VirtualLapic {
    pub fn snapshot_state(&self, now_tsc: u64) -> VlapicState {
        let rem = self
            .timer_deadline_tsc
            .map_or(0, |d| d.saturating_sub(now_tsc).max(1));
        VlapicState {
            x2apic: self.x2apic,
            tpr: self.tpr,
            ldr: self.ldr,
            dfr: self.dfr,
            svr: self.svr,
            icr_lo: self.icr_lo,
            icr_hi: self.icr_hi,
            lvt: self.lvt,
            timer_init: self.timer_init,
            timer_dcr: self.timer_dcr,
            timer_remaining_tsc: rem,
            timer_period_tsc: self.timer_period_tsc,
            isr: self.isr,
        }
    }

    pub fn restore_state(&mut self, st: &VlapicState, now_tsc: u64) {
        self.x2apic = st.x2apic;
        self.tpr = st.tpr;
        self.ldr = st.ldr;
        self.dfr = st.dfr;
        self.svr = st.svr;
        self.icr_lo = st.icr_lo;
        self.icr_hi = st.icr_hi;
        self.lvt = st.lvt;
        self.timer_init = st.timer_init;
        self.timer_dcr = st.timer_dcr;
        self.timer_period_tsc = st.timer_period_tsc;
        self.timer_deadline_tsc =
            (st.timer_remaining_tsc > 0).then(|| now_tsc.saturating_add(st.timer_remaining_tsc));
        self.isr = st.isr;
    }
    /// The LAPIC of a guest that starts from a PC firmware.
    pub fn for_pc_firmware(apic_id: u8, tsc_hz: u64) -> Self {
        Self {
            bus_hz: PC_LAPIC_BUS_HZ,
            ..Self::new(apic_id, tsc_hz)
        }
    }

    pub fn new(apic_id: u8, tsc_hz: u64) -> Self {
        Self {
            bus_hz: VLAPIC_BUS_HZ,
            apic_id,
            x2apic: false,
            tpr: 0,
            ldr: 0,
            dfr: 0xFFFF_FFFF,
            svr: 0x0000_00FF,
            icr_lo: 0,
            icr_hi: 0,
            lvt: [0x0001_0000; 6], // All LVT entries masked on reset
            timer_init: 0,
            timer_dcr: 0,
            timer_deadline_tsc: None,
            timer_period_tsc: 0,
            tsc_hz: tsc_hz.max(1),
            isr: [0; 4],
        }
    }

    pub const fn apic_id(&self) -> u8 {
        self.apic_id
    }

    pub const fn is_x2apic(&self) -> bool {
        self.x2apic
    }

    pub fn set_x2apic(&mut self, enabled: bool) {
        self.x2apic = enabled;
    }

    /// Architectural x2APIC cluster Logical Destination Register for `apic_id`.
    pub const fn x2apic_ldr(apic_id: u8) -> u32 {
        (((apic_id as u32) >> 4) << 16) | (1u32 << (apic_id & 0xF))
    }

    /// Returns `true` if `target_apic_id` belongs to the x2APIC cluster logical `dest`.
    pub const fn matches_x2apic_logical(target_apic_id: u8, dest: u32) -> bool {
        let cluster = (target_apic_id as u32) >> 4;
        let bit = 1u32 << (target_apic_id & 0xF);
        (dest >> 16) == cluster && (dest & bit) != 0
    }

    pub const fn software_enabled(&self) -> bool {
        (self.svr & (1 << 8)) != 0
    }

    pub const fn ldr(&self) -> u32 {
        self.ldr
    }

    /// Returns `true` if this vCPU matches `dest` from sender `sender_apic_id`.
    pub fn matches_dest(&self, dest: IpiDest, sender_apic_id: u8) -> bool {
        match dest {
            IpiDest::Physical(id) => id == 0xFF || id == self.apic_id,
            IpiDest::Logical(mask) => ((self.ldr >> 24) as u8 & mask) != 0,
            IpiDest::LogicalX2(mask) => Self::matches_x2apic_logical(self.apic_id, mask),
            IpiDest::SelfOnly => self.apic_id == sender_apic_id,
            IpiDest::AllIncludingSelf => true,
            IpiDest::AllExcludingSelf => self.apic_id != sender_apic_id,
        }
    }

    /// Decodes the APIC timer divide configuration register (`0x3E0`) into `1..=128`.
    pub fn timer_divisor(&self) -> u64 {
        let bits = ((self.timer_dcr & 0x8) >> 1) | (self.timer_dcr & 0x3);
        match bits {
            0b000 => 2,
            0b001 => 4,
            0b010 => 8,
            0b011 => 16,
            0b100 => 32,
            0b101 => 64,
            0b110 => 128,
            _ => 1, // 0b111
        }
    }

    fn ticks_to_tsc(&self, ticks: u64) -> u64 {
        let div = self.timer_divisor();
        let num = (ticks as u128)
            .saturating_mul(div as u128)
            .saturating_mul(self.tsc_hz as u128);
        let cycles = num / (self.bus_hz as u128);
        (cycles as u64).max(1)
    }

    fn tsc_to_ticks(&self, cycles: u64) -> u32 {
        let denom = (self.timer_divisor() as u128).saturating_mul(self.tsc_hz as u128);
        if denom == 0 {
            return 0;
        }
        let ticks = ((cycles as u128).saturating_mul(self.bus_hz as u128)) / denom;
        ticks.min(u32::MAX as u128) as u32
    }

    fn current_timer_count(&self, now_tsc: u64) -> u32 {
        let Some(deadline) = self.timer_deadline_tsc else {
            return 0;
        };
        let left = deadline.wrapping_sub(now_tsc) as i64;
        if left > 0 {
            self.tsc_to_ticks(left as u64)
        } else if self.timer_is_periodic() && self.timer_period_tsc > 0 {
            let overdue = now_tsc.wrapping_sub(deadline);
            let rem = self.timer_period_tsc - (overdue % self.timer_period_tsc);
            self.tsc_to_ticks(rem)
        } else {
            0
        }
    }

    const fn timer_is_periodic(&self) -> bool {
        ((self.lvt[0] >> 17) & 0x3) == 1
    }

    const fn timer_masked(&self) -> bool {
        (self.lvt[0] & (1 << 16)) != 0
    }

    const fn timer_vector(&self) -> u8 {
        (self.lvt[0] & 0xFF) as u8
    }

    /// Checks whether the virtual LAPIC timer deadline has expired at `now_tsc`.
    /// Advances periodic deadlines and returns `Some(vector)` when an unmasked timer
    /// interrupt should be latched into this vCPU's IRR.
    pub fn poll_timer(&mut self, now_tsc: u64) -> Option<u8> {
        let deadline = self.timer_deadline_tsc?;
        if (now_tsc.wrapping_sub(deadline) as i64) < 0 {
            return None;
        }
        if self.timer_is_periodic() && self.timer_period_tsc > 0 {
            let overdue = now_tsc.wrapping_sub(deadline);
            let rem = self.timer_period_tsc - (overdue % self.timer_period_tsc);
            self.timer_deadline_tsc = Some(now_tsc.wrapping_add(rem));
        } else {
            self.timer_deadline_tsc = None;
        }
        if !self.software_enabled() || self.timer_masked() {
            return None;
        }
        let vec = self.timer_vector();
        (vec >= 0x10).then_some(vec)
    }

    /// Returns `true` when the virtual LAPIC timer is currently due at `now_tsc`.
    pub fn timer_due(&self, now_tsc: u64) -> bool {
        self.timer_deadline_tsc
            .is_some_and(|d| (now_tsc.wrapping_sub(d) as i64) >= 0)
    }

    /// Returns the absolute host TSC deadline of the next unmasked virtual LAPIC
    /// timer interrupt, or `None` when disabled, masked, invalid vector, or disarmed.
    pub fn next_timer_deadline(&self) -> Option<u64> {
        if !self.software_enabled() || self.timer_masked() || self.timer_vector() < 0x10 {
            return None;
        }
        self.timer_deadline_tsc
    }

    /// Returns the remaining host TSC cycles until the next unmasked virtual LAPIC
    /// timer interrupt (`Some(0)` if already due), or `None` if no interrupt is armed.
    pub fn remaining_timer_cycles(&self, now_tsc: u64) -> Option<u64> {
        let deadline = self.next_timer_deadline()?;
        let left = deadline.wrapping_sub(now_tsc) as i64;
        Some(if left > 0 { left as u64 } else { 0 })
    }

    /// Reads a 32-bit virtual LAPIC MMIO register (`offset = gpa - 0xFEE0_0000`).
    pub fn read32(&self, offset: u32, now_tsc: u64, irr: &[u64; 4]) -> u32 {
        match offset {
            0x020 => (self.apic_id as u32) << 24,
            0x030 => 0x0005_0014, // Version 0x14, Max LVT = 5 (6 entries)
            0x080 => self.tpr,
            0x0A0 => (self.highest_isr().unwrap_or(0) & 0xF0) as u32,
            0x0D0 => self.ldr,
            0x0E0 => self.dfr,
            0x0F0 => self.svr,
            0x100..=0x170 if (offset & 0xF) == 0 => {
                let idx = ((offset - 0x100) >> 4) as usize;
                ((self.isr[idx >> 1] >> ((idx & 1) << 5)) & 0xFFFF_FFFF) as u32
            }
            0x200..=0x270 if (offset & 0xF) == 0 => {
                let idx = ((offset - 0x200) >> 4) as usize;
                ((irr[idx >> 1] >> ((idx & 1) << 5)) & 0xFFFF_FFFF) as u32
            }
            0x300 => self.icr_lo & !(1 << 12), // Delivery status always Idle
            0x310 => self.icr_hi,
            0x320..=0x370 if (offset & 0xF) == 0 => self.lvt[((offset - 0x320) >> 4) as usize],
            0x380 => self.timer_init,
            0x390 => self.current_timer_count(now_tsc),
            0x3E0 => self.timer_dcr,
            _ => 0,
        }
    }

    /// Writes a 32-bit virtual LAPIC MMIO register (`offset = gpa - 0xFEE0_0000`) and
    /// returns any IPI/INIT/SIPI action triggered by writing `ICR_LO` (`0x300`).
    pub fn write32(&mut self, offset: u32, val: u32, now_tsc: u64) -> IcrAction {
        match offset {
            0x080 => self.tpr = val & 0xFF,
            0x0B0 => self.eoi(),
            0x0D0 => self.ldr = val & 0xFF00_0000,
            0x0E0 => self.dfr = val | 0x0FFF_FFFF,
            0x0F0 => self.svr = val,
            0x310 => self.icr_hi = val,
            0x300 => {
                self.icr_lo = val & !(1 << 12);
                return self.decode_icr(val);
            }
            0x320..=0x370 if (offset & 0xF) == 0 => {
                self.lvt[((offset - 0x320) >> 4) as usize] = val;
            }
            0x380 => {
                self.timer_init = val;
                if val == 0 {
                    self.timer_deadline_tsc = None;
                    self.timer_period_tsc = 0;
                } else {
                    let period = self.ticks_to_tsc(val as u64);
                    self.timer_period_tsc = period;
                    self.timer_deadline_tsc = Some(now_tsc.wrapping_add(period));
                }
            }
            0x3E0 => self.timer_dcr = val,
            _ => {}
        }
        IcrAction::None
    }

    /// Reads an x2APIC MSR (`0x800..=0x83F`) when x2APIC mode is active.
    pub fn x2apic_read_msr(&self, msr: u32, now_tsc: u64, irr: &[u64; 4]) -> Option<u64> {
        if !self.x2apic {
            return None;
        }
        match msr {
            0x802 => Some(self.apic_id as u64),
            0x803 => Some(0x0005_0014),
            0x808 => Some(self.tpr as u64),
            0x80A => Some((self.highest_isr().unwrap_or(0) & 0xF0) as u64),
            0x80D => Some(Self::x2apic_ldr(self.apic_id) as u64),
            0x80F => Some(self.svr as u64),
            0x810..=0x817 | 0x820..=0x827 | 0x832..=0x837 | 0x838 | 0x839 | 0x83E => {
                Some(self.read32((msr - X2APIC_MSR_BASE) << 4, now_tsc, irr) as u64)
            }
            0x818..=0x81F | 0x828 => Some(0),
            0x830 => Some(((self.icr_hi as u64) << 32) | ((self.icr_lo & !(1 << 12)) as u64)),
            _ => None,
        }
    }

    /// Writes an x2APIC MSR (`0x800..=0x83F`) when x2APIC mode is active, returning
    /// any resulting IPI/INIT/SIPI/SELF_IPI action.
    pub fn x2apic_write_msr(&mut self, msr: u32, val: u64, now_tsc: u64) -> Option<IcrAction> {
        if !self.x2apic {
            return None;
        }
        match msr {
            0x80B => {
                self.eoi();
                Some(IcrAction::None)
            }
            0x808 => {
                self.tpr = (val as u32) & 0xFF;
                Some(IcrAction::None)
            }
            0x80F => {
                self.svr = val as u32;
                Some(IcrAction::None)
            }
            0x828 => Some(IcrAction::None),
            0x830 => {
                let icr_lo = (val as u32) & !(1 << 12);
                let icr_hi = (val >> 32) as u32;
                self.icr_lo = icr_lo;
                self.icr_hi = icr_hi;
                Some(self.decode_x2apic_icr(icr_lo, icr_hi))
            }
            0x832..=0x837 | 0x838 | 0x83E => {
                Some(self.write32((msr - X2APIC_MSR_BASE) << 4, val as u32, now_tsc))
            }
            0x83F => {
                let vector = (val & 0xFF) as u8;
                Some(if vector >= 0x10 {
                    IcrAction::Fixed {
                        dest: IpiDest::SelfOnly,
                        vector,
                    }
                } else {
                    IcrAction::None
                })
            }
            _ => None,
        }
    }

    fn decode_icr(&self, icr_lo: u32) -> IcrAction {
        let logical_dest = (icr_lo & (1 << 11)) != 0;
        let shorthand = (icr_lo >> 18) & 0x3;
        let dest_field = (self.icr_hi >> 24) as u8;

        let dest = match shorthand {
            1 => IpiDest::SelfOnly,
            2 => IpiDest::AllIncludingSelf,
            3 => IpiDest::AllExcludingSelf,
            _ if logical_dest => IpiDest::Logical(dest_field),
            _ => IpiDest::Physical(dest_field),
        };
        Self::decode_icr_common(icr_lo, dest)
    }

    fn decode_x2apic_icr(&self, icr_lo: u32, dest_field: u32) -> IcrAction {
        let logical_dest = (icr_lo & (1 << 11)) != 0;
        let shorthand = (icr_lo >> 18) & 0x3;

        let dest = match shorthand {
            1 => IpiDest::SelfOnly,
            2 => IpiDest::AllIncludingSelf,
            3 => IpiDest::AllExcludingSelf,
            _ if logical_dest => IpiDest::LogicalX2(dest_field),
            _ if dest_field == u32::MAX => IpiDest::Physical(0xFF),
            _ if dest_field < 0xFF => IpiDest::Physical(dest_field as u8),
            _ => return IcrAction::None,
        };
        Self::decode_icr_common(icr_lo, dest)
    }

    fn decode_icr_common(icr_lo: u32, dest: IpiDest) -> IcrAction {
        let vector = (icr_lo & 0xFF) as u8;
        let delivery_mode = (icr_lo >> 8) & 0x7;
        let level_assert = (icr_lo & (1 << 14)) != 0;
        let trigger_level = (icr_lo & (1 << 15)) != 0;

        match delivery_mode {
            0 if vector >= 0x10 => IcrAction::Fixed { dest, vector },
            4 => IcrAction::Nmi { dest },
            5 => {
                // Ignore INIT level-deassert synchronization writes (level=0, trigger=1).
                if trigger_level && !level_assert {
                    IcrAction::None
                } else {
                    IcrAction::Init { dest }
                }
            }
            6 => IcrAction::Sipi { dest, vector },
            _ => IcrAction::None,
        }
    }

    /// Returns the highest-priority vector currently in service (`ISR`), if any.
    #[inline]
    pub fn highest_isr(&self) -> Option<u8> {
        highest_bit(&self.isr)
    }

    /// Returns how many vectors are currently in service (`ISR`).
    #[inline]
    pub const fn isr_count(&self) -> u32 {
        self.isr[0].count_ones()
            + self.isr[1].count_ones()
            + self.isr[2].count_ones()
            + self.isr[3].count_ones()
    }

    /// Returns the priority class (`1..=15`) below which lowering `TPR` can unmask a pending
    /// vector in `irr` (accounting for software-enable and current `ISR`), or `0` when no
    /// `TPR` drop can deliver an interrupt.
    #[inline]
    pub fn tpr_drop_unmask_prio(&self, irr: &[u64; 4]) -> u8 {
        if !self.software_enabled() {
            return 0;
        }
        let Some(vec) = highest_bit(irr) else {
            return 0;
        };
        if vec < 0x10 {
            return 0;
        }
        let irr_prio = vec >> 4;
        let isr_prio = self.highest_isr().map_or(0, |v| v >> 4);
        if irr_prio > isr_prio { irr_prio } else { 0 }
    }

    /// Returns the highest-priority deliverable vector in `irr` whose priority class
    /// exceeds both `TPR` and the highest vector currently in `ISR`.
    #[inline]
    pub fn select_deliverable(&self, irr: &[u64; 4]) -> Option<u8> {
        if !self.software_enabled() {
            return None;
        }
        let vec = highest_bit(irr)?;
        if vec < 0x10 {
            return None;
        }
        let prio = vec >> 4;
        let tpr_prio = ((self.tpr & 0xFF) as u8) >> 4;
        let isr_prio = self.highest_isr().map_or(0, |v| v >> 4);
        if prio > tpr_prio && prio > isr_prio {
            Some(vec)
        } else {
            None
        }
    }

    /// Records `vector` as in-service in `ISR` right as it is injected into `VMCB_EVENTINJ`.
    #[inline]
    pub fn mark_in_service(&mut self, vector: u8) {
        let word = (vector >> 6) as usize;
        let bit = vector & 63;
        self.isr[word] |= 1u64 << bit;
    }

    /// Clears the highest-priority in-service vector on an `EOI` (`0x0B0`) write.
    #[inline]
    pub fn eoi(&mut self) {
        if let Some(vec) = self.highest_isr() {
            let word = (vec >> 6) as usize;
            let bit = vec & 63;
            self.isr[word] &= !(1u64 << bit);
        }
    }
}

#[inline]
const fn highest_bit(bits: &[u64; 4]) -> Option<u8> {
    if bits[3] != 0 {
        Some((192 + (63 - bits[3].leading_zeros())) as u8)
    } else if bits[2] != 0 {
        Some((128 + (63 - bits[2].leading_zeros())) as u8)
    } else if bits[1] != 0 {
        Some((64 + (63 - bits[1].leading_zeros())) as u8)
    } else if bits[0] != 0 {
        Some((63 - bits[0].leading_zeros()) as u8)
    } else {
        None
    }
}

/// Converts remaining virtual LAPIC timer cycles into host LAPIC one-shot ticks capped at
/// `max_horizon_ms` milliseconds.
///
/// Using a multi-millisecond horizon (e.g. `16 ms` once legacy PIT IRQ 0 is masked) avoids
/// interrupting active guest threads at `1 kHz` during `8.33 ms` 120 Hz frames while still
/// waking on the exact sub-millisecond deadline and keeping long idle sleeps bounded.
pub fn oneshot_host_lapic_ticks(
    rem_cycles: u64,
    tsc_hz: u64,
    host_ticks_per_ms: u32,
    max_horizon_ms: u32,
) -> Option<u32> {
    if tsc_hz == 0 || host_ticks_per_ms == 0 || max_horizon_ms == 0 {
        return None;
    }
    let cycles_per_ms = tsc_hz / 1000;
    if cycles_per_ms == 0 {
        return None;
    }
    let max_ticks = host_ticks_per_ms.saturating_mul(max_horizon_ms).max(1);
    let max_cycles = cycles_per_ms.saturating_mul(max_horizon_ms as u64);
    if rem_cycles >= max_cycles {
        return Some(max_ticks);
    }
    let num = (rem_cycles as u128)
        .saturating_mul(host_ticks_per_ms as u128)
        .saturating_add((cycles_per_ms - 1) as u128);
    let ticks = (num / (cycles_per_ms as u128)).min(max_ticks as u128) as u32;
    Some(ticks.clamp(1, max_ticks))
}

/// Synthesizes `CPUID(0xB, subleaf)` Extended Topology Enumeration for virtual x2APIC guests.
///
/// Subleaf 0 reports 1 thread per core (SMT level), subleaf 1 reports `vcpu_count` cores
/// in the package, and `EDX` always carries the calling vCPU's 32-bit x2APIC ID.
pub const fn cpuid_x2apic_topology_leaf(
    subleaf: u32,
    vcpu_id: u8,
    vcpu_count: u8,
) -> (u32, u32, u32, u32) {
    let id = vcpu_id as u32;
    let count = if vcpu_count == 0 {
        1
    } else {
        vcpu_count as u32
    };
    match subleaf {
        0 => (0, 1, 1 << 8, id),
        1 => (3, count, (2 << 8) | 1, id),
        _ => (0, 0, subleaf, id),
    }
}

/// Resolves a PCI MSI/MSI-X `(dest_id, logical)` route into an [`IpiDest`].
///
/// Physical destination mode (`DM = 0`) addresses physical APIC IDs directly in both
/// `xAPIC` and `x2APIC`. Logical destination mode (`DM = 1`) uses the flat `LDR` mask
/// in `xAPIC` and the cluster-0 `x2APIC` logical mask (`1 << apic_id`) in `x2APIC`.
pub const fn pci_msi_ipi_dest(dest_id: u8, logical: bool, x2apic: bool) -> IpiDest {
    if !logical {
        IpiDest::Physical(dest_id)
    } else if x2apic {
        IpiDest::LogicalX2(dest_id as u32)
    } else {
        IpiDest::Logical(dest_id)
    }
}

/// Bounded adaptive KVM-style halt-poll controller for dedicated-AP SMP vCPUs.
///
/// Short-lived `HLT` sleeps (e.g. `futex` / reschedule IPI handoffs under 120 Hz VR
/// workloads) stay warm up to `max_cycles`, waking via shared memory without entering
/// hardware C1 or requiring a cross-core physical IPI. Truly idle vCPUs decay back to
/// `0` cycles and sleep immediately in hardware C1 `HLT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HaltPollState {
    cur_cycles: u64,
    start_cycles: u64,
    max_cycles: u64,
}

impl HaltPollState {
    /// Creates an adaptive halt-poll controller for `tsc_hz`, starting at `0` (idle) and
    /// scaling between `start_us` and `max_us` microseconds on busy wakeups.
    pub const fn new(tsc_hz: u64, start_us: u64, max_us: u64) -> Self {
        let cycles_per_us = tsc_hz / 1_000_000;
        let max_cycles = cycles_per_us.saturating_mul(max_us);
        let start_cycles = cycles_per_us.saturating_mul(start_us);
        let start_cycles = if start_cycles > max_cycles {
            max_cycles
        } else {
            start_cycles
        };
        Self {
            cur_cycles: 0,
            start_cycles,
            max_cycles,
        }
    }

    /// Current spin budget in host TSC cycles before falling back to physical `HLT`.
    pub const fn poll_cycles(&self) -> u64 {
        self.cur_cycles
    }

    /// Maximum allowed spin budget in host TSC cycles.
    pub const fn max_cycles(&self) -> u64 {
        self.max_cycles
    }

    /// Records a wakeup caught inside the spin window, growing the budget up to `max_cycles`.
    pub fn record_hit(&mut self) {
        if self.max_cycles == 0 {
            self.cur_cycles = 0;
            return;
        }
        let next = if self.cur_cycles == 0 {
            self.start_cycles
        } else {
            self.cur_cycles.saturating_mul(2)
        };
        self.cur_cycles = next.min(self.max_cycles);
    }

    /// Records a spin timeout followed by physical `HLT`, shrinking back toward `0`.
    pub fn record_miss(&mut self) {
        let next = self.cur_cycles / 2;
        self.cur_cycles = if next < self.start_cycles { 0 } else { next };
    }

    /// Seeds polling when a physical `HLT` woke faster than `max_cycles`; leaves truly
    /// idle sleeps at `0` so idle vCPUs stay in hardware C1.
    pub fn record_block(&mut self, block_cycles: u64) {
        if self.max_cycles == 0 {
            self.cur_cycles = 0;
            return;
        }
        if block_cycles < self.max_cycles {
            let grown = self.cur_cycles.max(self.start_cycles).max(block_cycles);
            self.cur_cycles = grown.min(self.max_cycles);
        } else {
            self.record_miss();
        }
    }
}

/// Decision returned by [`VcpuHltController::prepare_entry`] right before `VMRUN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcpuEntryAction {
    /// Guest remains halted: do not enter `VMRUN` and do not advance guest `RIP`.
    /// Yield cooperatively until a valid wake event arrives.
    StayHalted,
    /// Enter `VMRUN` immediately.
    Run {
        /// Newly accepted interrupt vector to write into `VMCB_EVENTINJ` (already cleared
        /// from `irr` and marked in-service in LAPIC `ISR`). Always `None` when a prior
        /// `VMCB_EVENTINJ` replay is already pending.
        inject_vector: Option<u8>,
        /// Optional `(vector, ignore_tpr)` requesting `V_IRQ` + `INTERCEPT_VINTR` when
        /// delivery is blocked by `RFLAGS.IF=0`, interrupt shadow, or guest `TPR` (`CR8`).
        arm_vintr: Option<(u8, bool)>,
    },
}

/// Explicit per-vCPU `HLT` state machine and interrupt-delivery planner for cooperative
/// AMD `SVM` guests.
///
/// Preserves the architectural halted state across host yields so truly idle or masked
/// guests never execute spurious `VMRUN` slices or advance `RIP`, while immediately
/// waking within the same cooperative slice when a deliverable interrupt or pending
/// `EVENTINJ` replay is already ready.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuHltController {
    halted: bool,
    hlt_since_yield: bool,
    hlt_count: u64,
    hlt_immediate_wakes: u64,
}

impl VcpuHltController {
    /// Creates a running (non-halted) controller with zeroed counters.
    pub const fn new() -> Self {
        Self {
            halted: false,
            hlt_since_yield: false,
            hlt_count: 0,
            hlt_immediate_wakes: 0,
        }
    }

    /// Returns `true` while the vCPU is in the architectural halted state.
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Total `VMEXIT_HLT` transitions recorded for this vCPU.
    pub const fn hlt_count(&self) -> u64 {
        self.hlt_count
    }

    /// Number of `HLT` exits woken within the same cooperative slice without yielding.
    pub const fn hlt_immediate_wakes(&self) -> u64 {
        self.hlt_immediate_wakes
    }

    /// Records a `VMEXIT_HLT` after the caller has retired `HLT` (`SAVE_RIP` advanced).
    pub fn on_vmexit_hlt(&mut self) {
        self.halted = true;
        self.hlt_since_yield = true;
        self.hlt_count = self.hlt_count.saturating_add(1);
    }

    /// Marks that the cooperative slice yielded to the host scheduler.
    ///
    /// Preserves `halted` across the checkpoint while ensuring any later wakeup is
    /// not counted as an immediate same-slice wake.
    pub fn on_yield(&mut self) {
        self.hlt_since_yield = false;
    }

    /// Evaluates pending `EVENTINJ` replay and virtual LAPIC interrupt delivery right
    /// before `VMRUN`, reusing [`VirtualLapic::select_deliverable`] semantics in a single bitscan.
    pub fn prepare_entry(
        &mut self,
        lapic: &mut VirtualLapic,
        irr: &mut [u64; 4],
        rflags: u64,
        int_shadow: u64,
        eventinj_valid: bool,
    ) -> VcpuEntryAction {
        if eventinj_valid {
            self.wake_if_halted();
            return VcpuEntryAction::Run {
                inject_vector: None,
                arm_vintr: None,
            };
        }

        let top_irr = if lapic.software_enabled() {
            highest_bit(irr).filter(|&v| v >= 0x10)
        } else {
            None
        };
        if let Some(vec) = top_irr {
            let vec_prio = vec >> 4;
            let tpr_prio = ((lapic.tpr & 0xFF) as u8) >> 4;
            let isr_prio = lapic.highest_isr().map_or(0, |v| v >> 4);
            if vec_prio > tpr_prio && vec_prio > isr_prio {
                let if_enabled = (rflags & (1 << 9)) != 0;
                let shadow_clear = (int_shadow & 1) == 0;
                if if_enabled && shadow_clear {
                    let word = (vec >> 6) as usize;
                    let bit = vec & 63;
                    irr[word] &= !(1u64 << bit);
                    lapic.mark_in_service(vec);
                    self.wake_if_halted();
                    return VcpuEntryAction::Run {
                        inject_vector: Some(vec),
                        arm_vintr: None,
                    };
                }
                if self.halted {
                    return VcpuEntryAction::StayHalted;
                }
                return VcpuEntryAction::Run {
                    inject_vector: None,
                    arm_vintr: Some((vec, true)),
                };
            }
            if self.halted {
                return VcpuEntryAction::StayHalted;
            }
            if vec_prio > isr_prio {
                return VcpuEntryAction::Run {
                    inject_vector: None,
                    arm_vintr: Some((vec, false)),
                };
            }
            return VcpuEntryAction::Run {
                inject_vector: None,
                arm_vintr: None,
            };
        }

        if self.halted {
            return VcpuEntryAction::StayHalted;
        }

        VcpuEntryAction::Run {
            inject_vector: None,
            arm_vintr: None,
        }
    }

    fn wake_if_halted(&mut self) {
        if self.halted {
            self.halted = false;
            if self.hlt_since_yield {
                self.hlt_immediate_wakes = self.hlt_immediate_wakes.saturating_add(1);
                self.hlt_since_yield = false;
            }
        }
    }
}
