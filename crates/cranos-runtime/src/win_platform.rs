#![forbid(unsafe_code)]

//! Emulated PC/UEFI chipset & Hyper-V enlightenments for Windows 11 / OVMF AMD SVM guests:
//! - HPET (`0xFED0_0000`, 10 MHz 64-bit main counter + 3 comparators)
//! - ACPI PM1a (`0x0600..0x060C`, 3.579545 MHz PM timer + S5 clean shutdown detection)
//! - CMOS/RTC (`0x70`/`0x71`, UTC clock + OVMF memory & SMP discovery registers)
//! - QEMU `fw_cfg` (`0x510`/`0x511`/`0x514` DMA interface serving ACPI/E820 to unmodified OVMF)
//! - Hyper-V CPUID (`0x4000_0000..0x4000_0006`) + Synthetic MSRs (`TIME_REF_COUNT`, `VP_INDEX`, ...)
//! - Bochs VBE DISPI (`0x01CE`/`0x01CF`) linear framebuffer mode registers.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::guest_acpi::{ACPI_PM1A_EVT_PORT, GuestAcpiConfig, build_fw_cfg_e820, build_guest_acpi};
use crate::guest_memory::GuestRamLayout;
use crate::time_zone::{DateTime, Zone};
use crate::win_snapshot::bin::BinReader;

// ============================================================================
// HPET (0xFED0_0000, 10 MHz counter => 100 ns per tick = 100_000_000 fs)
// ============================================================================

pub const HPET_MMIO_BASE: u64 = 0xFED0_0000;
pub const HPET_MMIO_SIZE: u64 = 0x1000;
const HPET_PERIOD_FS: u32 = 100_000_000; // 10 MHz (100 ns / tick)

#[derive(Clone, Debug)]
pub struct VirtualHpet {
    config: u64,
    isr: u64,
    base_ns: u64,
    frozen_counter: u64,
    timer_cfg: [u64; 3],
    timer_cmp: [u64; 3],
    timer_next_match: [u64; 3],
    timer_period: [u64; 3],
    timer_armed: [bool; 3],
}

impl VirtualHpet {
    pub const fn new(now_ns: u64) -> Self {
        Self {
            config: 0,
            isr: 0,
            base_ns: now_ns,
            frozen_counter: 0,
            timer_cfg: [0x0000_FFFF_0000_0030; 3], // 64-bit, periodic capable, IRQs 0..15 routable
            timer_cmp: [0; 3],
            timer_next_match: [0; 3],
            timer_period: [0; 3],
            timer_armed: [false; 3],
        }
    }

    const fn next_full_match(now_cnt: u64, cmp_val: u64, mode32: bool) -> u64 {
        if !mode32 {
            return cmp_val;
        }
        let cmp32 = cmp_val & 0xFFFF_FFFF;
        let cand = (now_cnt & !0xFFFF_FFFF) | cmp32;
        if cand < now_cnt {
            cand.saturating_add(1u64 << 32)
        } else {
            cand
        }
    }

    pub fn main_counter(&self, now_ns: u64) -> u64 {
        if (self.config & 1) == 0 {
            self.frozen_counter
        } else {
            self.frozen_counter
                .saturating_add(now_ns.saturating_sub(self.base_ns) / 100)
        }
    }

    pub fn read64(&self, offset: u64, now_ns: u64) -> u64 {
        match offset {
            // General Capabilities & ID: period=100ns, vendor=0x8086, leg_rt=1, count_size=64bit, 3 timers
            0x000 => (u64::from(HPET_PERIOD_FS) << 32) | 0x8086_A201,
            0x010 => self.config,
            0x020 => self.isr,
            0x0F0 => self.main_counter(now_ns),
            0x100 => self.timer_cfg[0],
            0x108 => self.timer_cmp[0],
            0x120 => self.timer_cfg[1],
            0x128 => self.timer_cmp[1],
            0x140 => self.timer_cfg[2],
            0x148 => self.timer_cmp[2],
            _ => 0,
        }
    }

    pub fn write64(&mut self, offset: u64, val: u64, now_ns: u64) {
        match offset {
            0x010 => {
                let was_en = (self.config & 1) != 0;
                let now_en = (val & 1) != 0;
                if was_en && !now_en {
                    self.frozen_counter = self.main_counter(now_ns);
                } else if !was_en && now_en {
                    self.base_ns = now_ns;
                }
                self.config = val & 0x3;
            }
            0x020 => self.isr &= !val,
            0x0F0 => {
                self.frozen_counter = val;
                self.base_ns = now_ns;
                for i in 0..3 {
                    if self.timer_armed[i] {
                        let mode32 = (self.timer_cfg[i] & (1 << 8)) != 0;
                        self.timer_next_match[i] =
                            Self::next_full_match(val, self.timer_cmp[i], mode32);
                    }
                }
            }
            0x100 | 0x120 | 0x140 => {
                let idx = ((offset - 0x100) / 0x20) as usize;
                self.timer_cfg[idx] =
                    (self.timer_cfg[idx] & 0xFFFF_FFFF_0000_0030) | (val & 0x7F4E);
                if self.timer_armed[idx] {
                    let mode32 = (self.timer_cfg[idx] & (1 << 8)) != 0;
                    let now_cnt = self.main_counter(now_ns);
                    self.timer_next_match[idx] =
                        Self::next_full_match(now_cnt, self.timer_cmp[idx], mode32);
                }
            }
            0x108 | 0x128 | 0x148 => {
                let idx = ((offset - 0x108) / 0x20) as usize;
                let mode32 = (self.timer_cfg[idx] & (1 << 8)) != 0;
                let v = if mode32 { val & 0xFFFF_FFFF } else { val };
                let periodic = (self.timer_cfg[idx] & (1 << 3)) != 0;
                let val_set = (self.timer_cfg[idx] & (1 << 6)) != 0;
                let now_cnt = self.main_counter(now_ns);
                if periodic && val_set {
                    // First comparator write sets initial match value; subsequent write sets period.
                    self.timer_cmp[idx] = v;
                    self.timer_next_match[idx] = Self::next_full_match(now_cnt, v, mode32);
                    self.timer_cfg[idx] &= !(1 << 6);
                } else if periodic {
                    self.timer_period[idx] = v.max(1);
                } else {
                    self.timer_cmp[idx] = v;
                    self.timer_next_match[idx] = Self::next_full_match(now_cnt, v, mode32);
                }
                self.timer_armed[idx] = true;
            }
            _ => {}
        }
    }

    /// Handles a 32-bit MMIO write to an HPET register half (`offset` aligned to 4 bytes).
    pub fn write32(&mut self, offset: u64, val: u32, now_ns: u64) {
        let base = offset & !7;
        let is_hi = (offset & 4) != 0;
        if matches!(base, 0x108 | 0x128 | 0x148) {
            let idx = ((base - 0x108) / 0x20) as usize;
            let mode32 = (self.timer_cfg[idx] & (1 << 8)) != 0;
            if mode32 {
                if !is_hi {
                    self.write64(base, u64::from(val), now_ns);
                }
                return;
            }
            let cur = self.timer_cmp[idx];
            let next = if is_hi {
                (cur & 0xFFFF_FFFF) | (u64::from(val) << 32)
            } else {
                (cur & 0xFFFF_FFFF_0000_0000) | u64::from(val)
            };
            self.write64(base, next, now_ns);
            return;
        }
        let cur = self.read64(base, now_ns);
        let next = if is_hi {
            (cur & 0xFFFF_FFFF) | (u64::from(val) << 32)
        } else {
            (cur & 0xFFFF_FFFF_0000_0000) | u64::from(val)
        };
        self.write64(base, next, now_ns);
    }

    /// The time at which [`Self::poll_irqs`] gives the next interrupt.
    pub fn next_irq_ns(&self) -> Option<u64> {
        if (self.config & 1) == 0 {
            return None;
        }
        let with_irq =
            (0..3).filter(|&i| self.timer_armed[i] && (self.timer_cfg[i] & (1 << 2)) != 0);
        let ticks = with_irq
            .map(|i| self.timer_next_match[i])
            .min()?
            .saturating_sub(self.frozen_counter);
        Some(self.base_ns.saturating_add(ticks.saturating_mul(100)))
    }

    /// Polls all three HPET comparators at `now_ns`, returning any fired IOAPIC GSIs.
    pub fn poll_irqs(&mut self, now_ns: u64) -> [Option<u8>; 3] {
        let mut fired = [None; 3];
        if (self.config & 1) == 0 {
            return fired;
        }
        let mut min_match = u64::MAX;
        for i in 0..3 {
            if self.timer_armed[i] && self.timer_next_match[i] < min_match {
                min_match = self.timer_next_match[i];
            }
        }
        if min_match == u64::MAX {
            return fired;
        }
        if let Some(delta_ticks) = min_match.checked_sub(self.frozen_counter)
            && let Some(delta_ns) = delta_ticks.checked_mul(100)
            && now_ns.saturating_sub(self.base_ns) < delta_ns
        {
            return fired;
        }
        let now_cnt = self.main_counter(now_ns);
        let legacy_rt = (self.config & 2) != 0;
        for i in 0..3 {
            if !self.timer_armed[i] || now_cnt < self.timer_next_match[i] {
                continue;
            }
            let cfg = self.timer_cfg[i];
            let mode32 = (cfg & (1 << 8)) != 0;
            let periodic = (cfg & (1 << 3)) != 0;
            if periodic && self.timer_period[i] > 0 {
                let period = if mode32 {
                    u64::from((self.timer_period[i] as u32).max(1))
                } else {
                    self.timer_period[i]
                };
                let over = now_cnt.saturating_sub(self.timer_next_match[i]);
                let steps = (over / period).saturating_add(1);
                let next_full =
                    self.timer_next_match[i].saturating_add(steps.saturating_mul(period));
                self.timer_next_match[i] = next_full;
                self.timer_cmp[i] = if mode32 {
                    next_full & 0xFFFF_FFFF
                } else {
                    next_full
                };
            } else {
                self.timer_armed[i] = false;
            }
            if (cfg & (1 << 2)) == 0 {
                continue; // INT_ENB_CNF == 0
            }
            if (cfg & (1 << 1)) != 0 {
                self.isr |= 1u64 << i;
            }
            let gsi = if legacy_rt && i == 0 {
                2
            } else if legacy_rt && i == 1 {
                8
            } else {
                ((cfg >> 9) & 0x1F) as u8
            };
            fired[i] = Some(gsi);
        }
        fired
    }
}

// ============================================================================
// ACPI PM1a + PM_TMR (0x0600..0x060C)
// ============================================================================

#[derive(Clone, Debug)]
pub struct AcpiPm {
    pm1_sts: u16,
    pm1_en: u16,
    pm1_cnt: u16,
    start_ns: u64,
    elapsed_bias_ns: u64,
    pub shutdown_requested: bool,
}

impl AcpiPm {
    pub const fn new(start_ns: u64) -> Self {
        Self {
            pm1_sts: 0,
            pm1_en: 0,
            pm1_cnt: 1, // SCI_EN=1
            start_ns,
            elapsed_bias_ns: 0,
            shutdown_requested: false,
        }
    }

    /// Monotonic guest elapsed nanoseconds since VM boot, preserved across cold-boot restores.
    pub const fn elapsed_ns(&self, now_ns: u64) -> u64 {
        self.elapsed_bias_ns
            .saturating_add(now_ns.saturating_sub(self.start_ns))
    }

    pub fn read_offset(&self, offset: u16, now_ns: u64) -> u32 {
        match offset {
            0x00 => u32::from(self.pm1_sts),
            0x02 => u32::from(self.pm1_en),
            0x04 => u32::from(self.pm1_cnt),
            0x08 => {
                // 3.579545 MHz 24-bit monotonic ACPI PM timer.
                let elapsed = u128::from(self.elapsed_ns(now_ns));
                let ticks = (elapsed * 3_579_545) / 1_000_000_000;
                (ticks as u32) & 0x00FF_FFFF
            }
            _ => 0,
        }
    }

    pub fn write_offset(&mut self, offset: u16, val: u32) {
        match offset {
            0x00 => self.pm1_sts &= !(val as u16),
            0x02 => self.pm1_en = val as u16,
            0x04 => {
                // SMI_CMD == 0 in our FADT (always in ACPI mode), so SCI_EN stays set.
                self.pm1_cnt = (val as u16) | 1;
                let slp_en = (val & (1 << 13)) != 0;
                let slp_typ = (val >> 10) & 7;
                if slp_en && slp_typ == 5 {
                    self.shutdown_requested = true;
                }
            }
            _ => {}
        }
    }

    /// Returns whether the guest OS has enabled ACPI SCI and the fixed power-button event.
    pub fn power_button_enabled(&self) -> bool {
        const PWRBTN_BIT: u16 = 1 << 8;
        (self.pm1_en & PWRBTN_BIT) != 0 && (self.pm1_cnt & 1) != 0
    }

    /// Asserts ACPI `PWRBTN_STS` (bit 8) to request a graceful OS shutdown via SCI without
    /// forcibly terminating the VM or discarding unsaved guest RAM buffers.
    pub fn press_power_button(&mut self) -> bool {
        const PWRBTN_BIT: u16 = 1 << 8;
        self.pm1_sts |= PWRBTN_BIT;
        self.power_button_enabled()
    }

    pub fn read(&self, port: u16, now_ns: u64) -> u32 {
        match port.checked_sub(ACPI_PM1A_EVT_PORT) {
            Some(off) if off < 0x10 => self.read_offset(off, now_ns),
            _ => 0,
        }
    }

    pub fn write(&mut self, port: u16, val: u32) {
        if let Some(off) = port.checked_sub(ACPI_PM1A_EVT_PORT)
            && off < 0x10
        {
            self.write_offset(off, val);
        }
    }
}

// ============================================================================
// CMOS / RTC (0x70 / 0x71) — OVMF memory & SMP discovery + UTC wall clock
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct RtcUtc {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl RtcUtc {
    pub fn from_unix(seconds: i64) -> Self {
        Self::from_date_time(DateTime::from_unix(seconds))
    }

    /// Wall-clock fields in `zone` at Unix `seconds`, for guests whose RTC uses local time.
    pub fn from_local(seconds: i64, zone: Zone) -> Self {
        Self::from_date_time(DateTime::local(seconds, zone))
    }

    const fn from_date_time(dt: DateTime) -> Self {
        Self {
            year: dt.year as u16,
            month: dt.month,
            day: dt.day,
            hour: dt.hour,
            minute: dt.minute,
            second: dt.second,
        }
    }
}

/// The clock registers behind the ports 0x70 and 0x71. Windows and Linux guests share them. The clock
/// gives UTC with 24 hours. The guest chooses between BCD numbers, the start value, and binary numbers.
#[derive(Clone, Copy, Debug, Default)]
pub struct VirtualRtc {
    index: u8,
    binary: bool,
}

impl VirtualRtc {
    pub fn write_index(&mut self, val: u8) {
        self.index = val & 0x7F;
    }

    /// CranOS keeps its own time, so a guest cannot set the date.
    pub fn write_data(&mut self, val: u8) {
        if self.index == 0x0B {
            self.binary = val & 0x04 != 0;
        }
    }

    /// Returns `None` for a register that is no part of the clock.
    pub fn read_data(&self, utc: RtcUtc) -> Option<u8> {
        let number = |v: u8| {
            if self.binary {
                v
            } else {
                ((v / 10) << 4) | (v % 10)
            }
        };
        Some(match self.index {
            0x00 => number(utc.second),
            0x02 => number(utc.minute),
            0x04 => number(utc.hour),
            0x07 => number(utc.day),
            0x08 => number(utc.month),
            0x09 => number((utc.year % 100) as u8),
            0x0A => 0x26,                              // 32.768 kHz, UIP=0
            0x0B => 0x02 | u8::from(self.binary) << 2, // 24-hour
            0x0D => 0x80,                              // VRT=1 (battery good)
            0x32 => number((utc.year / 100) as u8),
            _ => return None,
        })
    }

    /// The answer for a guest without other registers behind these ports. `unix` is the time of CranOS
    /// in seconds. All registers are zero while CranOS does not know the time.
    pub fn answer(&self, unix: Option<i64>) -> u8 {
        unix.and_then(|now| self.read_data(RtcUtc::from_unix(now)))
            .unwrap_or(0)
    }
}

#[derive(Clone, Debug)]
pub struct VirtualCmos {
    rtc: VirtualRtc,
    ram: GuestRamLayout,
    vcpu_count: u8,
}

impl VirtualCmos {
    pub const fn new(ram: GuestRamLayout, vcpu_count: u8) -> Self {
        Self {
            rtc: VirtualRtc {
                index: 0,
                binary: false,
            },
            ram,
            vcpu_count,
        }
    }

    pub fn write_index(&mut self, val: u8) {
        self.rtc.write_index(val);
    }

    pub fn write_data(&mut self, val: u8) {
        self.rtc.write_data(val);
    }

    pub fn read_data(&self, utc: RtcUtc) -> u8 {
        self.answer(Some(utc))
    }

    /// Reads the selected CMOS register. Clock registers answer with `clock` (or 0 while CranOS
    /// does not know the time yet); memory and SMP registers always answer.
    pub fn answer(&self, clock: Option<RtcUtc>) -> u8 {
        if let Some(value) = self.rtc.read_data(clock.unwrap_or_default()) {
            return if clock.is_some() { value } else { 0 };
        }
        let low_mib = (self.ram.low_bytes() >> 20) as u32;
        let above_16m_64k = low_mib.saturating_sub(16) * 16; // 64 KiB blocks above 16 MiB
        let high_64k = self.ram.high_bytes() >> 16;
        match self.rtc.index {
            0x15 => 0x80, // Base mem low (640 KiB = 0x0280)
            0x16 => 0x02,
            0x17 | 0x30 => 0xFF, // Extended mem > 1 MiB (capped at 64 MiB in legacy reg)
            0x18 | 0x31 => 0xFF,
            0x34 => (above_16m_64k & 0xFF) as u8,
            0x35 => ((above_16m_64k >> 8) & 0xFF) as u8,
            0x5B => (high_64k & 0xFF) as u8,
            0x5C => ((high_64k >> 8) & 0xFF) as u8,
            0x5D => ((high_64k >> 16) & 0xFF) as u8,
            0x5F => self.vcpu_count.saturating_sub(1), // OVMF SMP AP count (CPUs - 1)
            _ => 0,
        }
    }
}

// ============================================================================
// QEMU fw_cfg (0x510 selector, 0x511 data, 0x514..0x51B DMA)
// ============================================================================

pub const FW_CFG_SEL_PORT: u16 = 0x0510;
pub const FW_CFG_DATA_PORT: u16 = 0x0511;
pub const FW_CFG_DMA_HI_PORT: u16 = 0x0514;
pub const FW_CFG_DMA_LO_PORT: u16 = 0x0518;

const FW_CFG_SIGNATURE: u16 = 0x0000;
const FW_CFG_ID: u16 = 0x0001;
const FW_CFG_NB_CPUS: u16 = 0x0005;
const FW_CFG_MAX_CPUS: u16 = 0x000F;
const FW_CFG_FILE_DIR: u16 = 0x0019;
const FW_CFG_FILE_FIRST: u16 = 0x0020;

#[derive(Clone, Copy)]
enum SelectedBlob<'a> {
    Bytes(&'a [u8]),
    Small([u8; 4], u8),
    Empty,
}

impl<'a> SelectedBlob<'a> {
    #[inline]
    fn byte_at(&self, offset: usize) -> u8 {
        match self {
            Self::Bytes(b) => b.get(offset).copied().unwrap_or(0),
            Self::Small(arr, n) => {
                if offset < usize::from(*n) {
                    arr[offset]
                } else {
                    0
                }
            }
            Self::Empty => 0,
        }
    }

    #[inline]
    fn as_slice<'b>(&'b self, tmp: &'b mut [u8; 4]) -> &'b [u8] {
        match self {
            Self::Bytes(b) => b,
            Self::Small(arr, n) => {
                *tmp = *arr;
                &tmp[..usize::from(*n)]
            }
            Self::Empty => &[],
        }
    }
}

#[derive(Clone, Debug)]
struct FwCfgFile {
    select: u16,
    name: String,
    data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct FwCfg {
    selector: u16,
    offset: usize,
    vcpu_count: u16,
    files: Vec<FwCfgFile>,
    file_dir_blob: Vec<u8>,
    dma_addr_hi: u32,
    dma_scratch: Vec<u8>,
}

impl FwCfg {
    pub fn new(acpi_cfg: &GuestAcpiConfig) -> Self {
        let mut fc = Self {
            selector: 0,
            offset: 0,
            vcpu_count: u16::from(acpi_cfg.vcpu_count.max(1)),
            files: Vec::with_capacity(4),
            file_dir_blob: Vec::new(),
            dma_addr_hi: 0,
            dma_scratch: Vec::new(),
        };
        let bundle = build_guest_acpi(acpi_cfg);
        fc.push_file_raw("etc/e820", build_fw_cfg_e820(acpi_cfg.ram));
        fc.push_file_raw("etc/acpi/tables", bundle.tables);
        fc.push_file_raw("etc/acpi/rsdp", bundle.rsdp);
        fc.push_file_raw("etc/table-loader", bundle.table_loader);
        fc.rebuild_dir();
        fc
    }

    /// Lightweight `fw_cfg` state for guests restored past UEFI Boot Services, avoiding
    /// upfront ACPI/E820 table generation until a warm reset boots firmware again.
    pub const fn new_restored(vcpu_count: u8) -> Self {
        let count = if vcpu_count == 0 {
            1
        } else {
            vcpu_count as u16
        };
        Self {
            selector: 0,
            offset: 0,
            vcpu_count: count,
            files: Vec::new(),
            file_dir_blob: Vec::new(),
            dma_addr_hi: 0,
            dma_scratch: Vec::new(),
        }
    }

    fn push_file_raw(&mut self, name: &str, data: Vec<u8>) {
        let select = FW_CFG_FILE_FIRST + self.files.len() as u16;
        self.files.push(FwCfgFile {
            select,
            name: String::from(name),
            data,
        });
    }

    pub fn add_file(&mut self, name: &str, data: Vec<u8>) {
        self.push_file_raw(name, data);
        self.rebuild_dir();
    }

    fn rebuild_dir(&mut self) {
        self.file_dir_blob.clear();
        self.file_dir_blob.reserve(4 + self.files.len() * 64);
        self.file_dir_blob
            .extend_from_slice(&(self.files.len() as u32).to_be_bytes());
        for f in &self.files {
            self.file_dir_blob
                .extend_from_slice(&(f.data.len() as u32).to_be_bytes());
            self.file_dir_blob
                .extend_from_slice(&f.select.to_be_bytes());
            self.file_dir_blob.extend_from_slice(&0u16.to_be_bytes());
            let mut name_buf = [0u8; 56];
            let nb = f.name.as_bytes();
            let n = nb.len().min(55);
            name_buf[..n].copy_from_slice(&nb[..n]);
            self.file_dir_blob.extend_from_slice(&name_buf);
        }
    }

    #[inline]
    pub fn write_selector(&mut self, sel: u16) {
        self.selector = sel;
        self.offset = 0;
    }

    #[inline]
    fn selected_blob_parts<'a>(
        selector: u16,
        vcpu_count: u16,
        file_dir_blob: &'a [u8],
        files: &'a [FwCfgFile],
    ) -> SelectedBlob<'a> {
        match selector {
            FW_CFG_SIGNATURE => SelectedBlob::Small(*b"QEMU", 4),
            // Bit 0 = traditional, Bit 1 = DMA interface supported.
            FW_CFG_ID => SelectedBlob::Small(0x03u32.to_le_bytes(), 4),
            FW_CFG_NB_CPUS | FW_CFG_MAX_CPUS => {
                let le = vcpu_count.to_le_bytes();
                SelectedBlob::Small([le[0], le[1], 0, 0], 2)
            }
            FW_CFG_FILE_DIR => SelectedBlob::Bytes(file_dir_blob),
            s if s >= FW_CFG_FILE_FIRST => {
                let idx = usize::from(s - FW_CFG_FILE_FIRST);
                if let Some(f) = files.get(idx) {
                    SelectedBlob::Bytes(&f.data)
                } else {
                    SelectedBlob::Empty
                }
            }
            _ => SelectedBlob::Empty,
        }
    }

    #[inline]
    fn selected_blob(&self) -> SelectedBlob<'_> {
        Self::selected_blob_parts(
            self.selector,
            self.vcpu_count,
            &self.file_dir_blob,
            &self.files,
        )
    }

    #[inline]
    pub fn read_data_byte(&mut self) -> u8 {
        let b = self.selected_blob().byte_at(self.offset);
        self.offset = self.offset.saturating_add(1);
        b
    }

    pub fn read_dma_sig(&self, port: u16) -> u32 {
        // QEMU fw_cfg DMA register is big-endian on a little-endian x86 I/O bus:
        // EDK2 checks `SwapBytes32(IoRead32(0x514)) == 0x51454D55 ("QEMU")` and
        // `SwapBytes32(IoRead32(0x518)) == 0x20434647 (" CFG")`.
        match port {
            FW_CFG_DMA_HI_PORT => u32::from_le_bytes(*b"QEMU"),
            FW_CFG_DMA_LO_PORT => u32::from_le_bytes(*b" CFG"),
            _ => 0,
        }
    }

    pub fn write_dma_hi(&mut self, val: u32) {
        self.dma_addr_hi = val.swap_bytes();
    }

    /// Executes a `FW_CFG_DMA_ACCESS` descriptor at guest physical address `desc_gpa` when the
    /// guest writes the low 32 bits to port `0x518`. `read_mem` / `write_mem` access guest RAM.
    pub fn execute_dma<R, W>(&mut self, lo_be: u32, mut read_mem: R, mut write_mem: W)
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let desc_gpa = (u64::from(self.dma_addr_hi) << 32) | u64::from(lo_be.swap_bytes());
        self.dma_addr_hi = 0;
        let mut raw = [0u8; 16];
        if !read_mem(desc_gpa, &mut raw) {
            return;
        }
        let control = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let length = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        let addr = u64::from_be_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if (control & 0x08) != 0 {
            self.write_selector((control >> 16) as u16);
        }
        let mut status = 0u32;
        if (control & 0x04) != 0 {
            self.offset = self.offset.saturating_add(length);
        } else if (control & 0x02) != 0 {
            let off = self.offset;
            self.offset = self.offset.saturating_add(length);
            let mut tmp = [0u8; 4];
            let sel = Self::selected_blob_parts(
                self.selector,
                self.vcpu_count,
                &self.file_dir_blob,
                &self.files,
            );
            let slice = sel.as_slice(&mut tmp);
            if off < slice.len() && slice.len() - off >= length {
                if !write_mem(addr, &slice[off..off + length]) {
                    status = 0x01;
                }
            } else {
                self.dma_scratch.clear();
                self.dma_scratch.resize(length, 0);
                if off < slice.len() {
                    let copy = (slice.len() - off).min(length);
                    self.dma_scratch[..copy].copy_from_slice(&slice[off..off + copy]);
                }
                if !write_mem(addr, &self.dma_scratch[..length]) {
                    status = 0x01; // ERROR
                }
            }
        }
        let _ = write_mem(desc_gpa, &status.to_be_bytes());
    }
}

// ============================================================================
// Hyper-V CPUID & Synthetic MSR Enlightenments (Windows 11 SMP performance)
// ============================================================================

/// The CPUID page with the time of CranOS. Each process of a guest can read it. The agent for Windows
/// corrects the clock of a container with it (`tools/cranos-win-agent/src/clock.rs`).
pub const CLOCK_PAGE: u32 = 0x4000_0100;

/// The registers of [`CLOCK_PAGE`]: nanoseconds since 1970 and a name. Zero says that the time is unknown.
pub const fn clock_page(unix_ns: u64) -> (u32, u32, u32, u32) {
    (
        unix_ns as u32,
        (unix_ns >> 32) as u32,
        u32::from_le_bytes(*b"Cran"),
        u32::from_le_bytes(*b"OS t"),
    )
}

pub const HV_X64_MSR_GUEST_OS_ID: u32 = 0x4000_0000;
pub const HV_X64_MSR_HYPERCALL: u32 = 0x4000_0001;
pub const HV_X64_MSR_VP_INDEX: u32 = 0x4000_0002;
pub const HV_X64_MSR_TIME_REF_COUNT: u32 = 0x4000_0020;
pub const HV_X64_MSR_REFERENCE_TSC: u32 = 0x4000_0021;
pub const HV_X64_MSR_TSC_FREQUENCY: u32 = 0x4000_0022;
pub const HV_X64_MSR_APIC_FREQUENCY: u32 = 0x4000_0023;
pub const HV_X64_MSR_EOI: u32 = 0x4000_0070;
pub const HV_X64_MSR_ICR: u32 = 0x4000_0071;
pub const HV_X64_MSR_TPR: u32 = 0x4000_0072;
pub const HV_X64_MSR_VP_ASSIST_PAGE: u32 = 0x4000_0073;

/// The registers in which Windows writes its stop error: the number and four details.
pub const HV_X64_MSR_CRASH_P0: u32 = 0x4000_0100;
pub const HV_X64_MSR_CRASH_P4: u32 = 0x4000_0104;
/// A write with [`CRASH_NOTIFY`] says that the details are complete.
pub const HV_X64_MSR_CRASH_CTL: u32 = 0x4000_0105;
pub const CRASH_NOTIFY: u64 = 1 << 63;

#[derive(Clone, Debug)]
pub struct HyperVState {
    pub guest_os_id: u64,
    pub hypercall_msr: u64,
    pub reference_tsc_msr: u64,
    pub vp_assist_page_msr: u64,
    pub start_ns: u64,
    pub elapsed_bias_ns: u64,
    pub tsc_hz: u64,
    // The stop error of the guest. A stored guest never has one.
    crash: [u64; 5],
}

impl HyperVState {
    pub const fn new(start_ns: u64, tsc_hz: u64) -> Self {
        Self {
            guest_os_id: 0,
            hypercall_msr: 0,
            reference_tsc_msr: 0,
            vp_assist_page_msr: 0,
            start_ns,
            elapsed_bias_ns: 0,
            tsc_hz,
            crash: [0; 5],
        }
    }

    /// The number and the details of the last stop error.
    pub const fn stop_error(&self) -> [u64; 5] {
        self.crash
    }

    /// Monotonic guest elapsed nanoseconds since VM boot, preserved across cold-boot restores.
    pub const fn elapsed_ns(&self, now_ns: u64) -> u64 {
        self.elapsed_bias_ns
            .saturating_add(now_ns.saturating_sub(self.start_ns))
    }

    /// Evaluates Hyper-V CPUID leaves `0x4000_0000..=0x4000_0006`. The kernel answers [`CLOCK_PAGE`].
    pub fn cpuid(&self, leaf: u32) -> Option<(u32, u32, u32, u32)> {
        match leaf {
            0x4000_0000 => Some((
                0x4000_0006,
                u32::from_le_bytes(*b"Micr"),
                u32::from_le_bytes(*b"osof"),
                u32::from_le_bytes(*b"t Hv"),
            )),
            0x4000_0001 => Some((u32::from_le_bytes(*b"Hv#1"), 0, 0, 0)),
            0x4000_0002 => Some((0, 0, 0, 0)),
            // Features: TimeRefCount (bit 1), ApicAccess (bit 4), Hypercall (bit 5), AccessVpIndex (bit 6),
            // ReferenceTsc (bit 9), AccessFrequencyMsrs (bit 11); EDX bit 8 = FrequencyRegsAvailable,
            // bit 10 = GuestCrashRegsAvailable.
            0x4000_0003 => Some((
                (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 9) | (1 << 11),
                0,
                0,
                (1 << 8) | (1 << 10),
            )),
            // Recommendations: RelaxedTiming (bit 5) + UseApicAccessMsrs (bit 3)
            0x4000_0004 => Some(((1 << 3) | (1 << 5), 0x0000_0FFF, 0, 0)),
            0x4000_0005 => Some((8, 8, 0, 0)), // Max VPs & logical processors
            0x4000_0006 => Some((0, 0, 0, 0)),
            _ => None,
        }
    }

    pub fn read_msr(&self, msr: u32, vcpu_id: u32, now_ns: u64) -> Option<u64> {
        match msr {
            HV_X64_MSR_GUEST_OS_ID => Some(self.guest_os_id),
            HV_X64_MSR_HYPERCALL => Some(self.hypercall_msr),
            HV_X64_MSR_VP_INDEX => Some(u64::from(vcpu_id)),
            // 100-nanosecond ticks since VM boot.
            HV_X64_MSR_TIME_REF_COUNT => Some(self.elapsed_ns(now_ns) / 100),
            HV_X64_MSR_REFERENCE_TSC => Some(self.reference_tsc_msr),
            HV_X64_MSR_TSC_FREQUENCY => Some(self.tsc_hz),
            HV_X64_MSR_APIC_FREQUENCY => Some(crate::vlapic::PC_LAPIC_BUS_HZ),
            HV_X64_MSR_VP_ASSIST_PAGE => Some(self.vp_assist_page_msr),
            HV_X64_MSR_CRASH_P0..=HV_X64_MSR_CRASH_P4 => {
                Some(self.crash[(msr - HV_X64_MSR_CRASH_P0) as usize])
            }
            HV_X64_MSR_CRASH_CTL => Some(CRASH_NOTIFY),
            _ => None,
        }
    }

    /// The page from which the guest computes the time of [`HV_X64_MSR_TIME_REF_COUNT`] itself. Without
    /// it, each look of a Windows program at the clock stops the guest. The page stays right in a guest
    /// from a stored copy, because its counter and its time go on from the same moment.
    pub fn reference_tsc_page(&self, now_ns: u64, guest_tsc: u64) -> [u8; 24] {
        let scale = ((10_000_000u128 << 64) / u128::from(self.tsc_hz.max(10_000_001))) as u64;
        let counted = ((u128::from(guest_tsc) * u128::from(scale)) >> 64) as u64;
        let offset = (self.elapsed_ns(now_ns) / 100).wrapping_sub(counted);
        let mut page = [0; 24];
        page[0] = 1; // The number of this version. Zero means that the page is not valid.
        page[8..16].copy_from_slice(&scale.to_le_bytes());
        page[16..].copy_from_slice(&offset.to_le_bytes());
        page
    }

    pub fn write_msr(&mut self, msr: u32, val: u64) -> bool {
        match msr {
            HV_X64_MSR_GUEST_OS_ID => {
                self.guest_os_id = val;
                true
            }
            HV_X64_MSR_HYPERCALL => {
                self.hypercall_msr = val;
                true
            }
            HV_X64_MSR_REFERENCE_TSC => {
                self.reference_tsc_msr = val;
                true
            }
            HV_X64_MSR_VP_ASSIST_PAGE => {
                self.vp_assist_page_msr = val;
                true
            }
            HV_X64_MSR_CRASH_P0..=HV_X64_MSR_CRASH_P4 => {
                self.crash[(msr - HV_X64_MSR_CRASH_P0) as usize] = val;
                true
            }
            HV_X64_MSR_CRASH_CTL => true,
            _ => false,
        }
    }
}

// ============================================================================
// Bochs VBE DISPI (`0x01CE` index / `0x01CF` data) for OVMF GOP & Win11 BasicDisplay
// ============================================================================

pub const VBE_DISPI_INDEX_PORT: u16 = 0x01CE;
pub const VBE_DISPI_DATA_PORT: u16 = 0x01CF;
pub const BOCHS_FB_GPA: u64 = 0xC000_0000;
pub const BOCHS_FB_SIZE: u64 = 16 << 20;

#[derive(Clone, Debug)]
pub struct BochsVbe {
    index: u16,
    pub xres: u16,
    pub yres: u16,
    pub bpp: u16,
    pub enable: u16,
    pub virt_width: u16,
    pub virt_height: u16,
    pub x_offset: u16,
    pub y_offset: u16,
    enable_gen: u64,
}

impl BochsVbe {
    pub const fn new() -> Self {
        Self {
            index: 0,
            xres: 1280,
            yres: 720,
            bpp: 32,
            enable: 0,
            virt_width: 1280,
            virt_height: 720,
            x_offset: 0,
            y_offset: 0,
            enable_gen: 0,
        }
    }

    pub fn write_index(&mut self, idx: u16) {
        self.index = idx;
    }

    pub fn read_data(&self) -> u16 {
        match self.index {
            0x0 => 0xB0C5, // VBE_DISPI_ID5
            0x1 => self.xres,
            0x2 => self.yres,
            0x3 => self.bpp,
            0x4 => self.enable,
            0x6 => self.virt_width,
            0x7 => self.virt_height,
            0x8 => self.x_offset,
            0x9 => self.y_offset,
            0xA => (BOCHS_FB_SIZE >> 16) as u16, // VRAM in 64 KiB blocks
            _ => 0,
        }
    }

    pub fn write_data(&mut self, val: u16) {
        match self.index {
            0x1 => self.xres = val.clamp(320, 1920),
            0x2 => self.yres = val.clamp(200, 1080),
            0x3 => self.bpp = val,
            0x4 => {
                if (self.enable & 1) != (val & 1) {
                    self.enable_gen = self.enable_gen.wrapping_add(1);
                }
                self.enable = val;
            }
            0x6 => self.virt_width = val.clamp(320, 1920),
            0x7 => self.virt_height = val.clamp(200, 2160),
            0x8 => self.x_offset = val,
            0x9 => self.y_offset = val,
            _ => {}
        }
    }
}

impl Default for BochsVbe {
    fn default() -> Self {
        Self::new()
    }
}

/// Incremental RGBA scanout buffer for [`BochsVbe`] that converts BGRX rows in place
/// and skips redundant host presents when neither pixels nor mode geometry changed.
#[derive(Clone, Debug, Default)]
pub struct BochsFbBuffer {
    rgba: Vec<u8>,
    row_buf: Vec<u8>,
    last_dims: (u32, u32),
    last_stride_px: usize,
    last_offsets: (u16, u16),
    last_enable_gen: u64,
    has_frame: bool,
}

impl BochsFbBuffer {
    /// Creates an empty scanout buffer.
    pub const fn new() -> Self {
        Self {
            rgba: Vec::new(),
            row_buf: Vec::new(),
            last_dims: (0, 0),
            last_stride_px: 0,
            last_offsets: (0, 0),
            last_enable_gen: 0,
            has_frame: false,
        }
    }

    /// Returns the most recently converted RGBA framebuffer bytes.
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Marks the last frame unpublished so the next [`Self::update`] forces a present
    /// (for example after host-window backpressure rejects a frame).
    pub fn invalidate(&mut self) {
        self.has_frame = false;
    }

    /// Reads the active 32bpp [`BochsVbe`] scanout via `read_vram(byte_offset, dst_row)`,
    /// converts BGRX pixels to opaque RGBA, and returns `Some((width, height, changed))`.
    ///
    /// Validates the full scanout rectangle (`x_offset + width <= stride_px` and last scanline
    /// within [`BOCHS_FB_SIZE`]) before mutating any cached rows, and invalidates cached state
    /// whenever the mode is disabled or out of bounds so re-enabling always presents freshly.
    pub fn update<F>(&mut self, vbe: &BochsVbe, mut read_vram: F) -> Option<(u32, u32, bool)>
    where
        F: FnMut(usize, &mut [u8]),
    {
        if (vbe.enable & 1) == 0 || vbe.bpp != 32 {
            self.invalidate();
            return None;
        }
        let w = u32::from(vbe.xres).clamp(320, 1920);
        let h = u32::from(vbe.yres).clamp(200, 1080);
        let stride_px = u32::from(vbe.virt_width.max(vbe.xres)) as usize;
        let x_off_px = usize::from(vbe.x_offset);
        let y_off_px = usize::from(vbe.y_offset);
        if x_off_px
            .checked_add(w as usize)
            .is_none_or(|end_x| end_x > stride_px)
        {
            self.invalidate();
            return None;
        }
        let row_bytes = (w as usize).checked_mul(4)?;
        let total_bytes = row_bytes.checked_mul(h as usize)?;
        let stride_bytes = stride_px.checked_mul(4)?;
        let x_off_bytes = x_off_px.checked_mul(4)?;
        let base_off = y_off_px
            .checked_mul(stride_bytes)
            .and_then(|yb| yb.checked_add(x_off_bytes));
        let last_end = y_off_px
            .checked_add((h as usize).saturating_sub(1))
            .and_then(|last_y| last_y.checked_mul(stride_bytes))
            .and_then(|yb| yb.checked_add(x_off_bytes))
            .and_then(|start| start.checked_add(row_bytes));
        let (Some(base_off), Some(last_end)) = (base_off, last_end) else {
            self.invalidate();
            return None;
        };
        if total_bytes == 0 || last_end > BOCHS_FB_SIZE as usize {
            self.invalidate();
            return None;
        }

        let mode_changed = !self.has_frame
            || self.last_enable_gen != vbe.enable_gen
            || self.last_dims != (w, h)
            || self.last_stride_px != stride_px
            || self.last_offsets != (vbe.x_offset, vbe.y_offset)
            || self.rgba.len() != total_bytes;
        if mode_changed {
            self.rgba.resize(total_bytes, 0);
        }
        self.row_buf.resize(row_bytes, 0);

        let mut changed = mode_changed;
        for y in 0..(h as usize) {
            let src_off = base_off + y * stride_bytes;
            let row = &mut self.row_buf[..row_bytes];
            read_vram(src_off, row);
            crate::surface::convert_xrgb(row);
            let dst_row = &mut self.rgba[y * row_bytes..(y + 1) * row_bytes];
            if mode_changed || dst_row != row {
                dst_row.copy_from_slice(row);
                changed = true;
            }
        }
        self.last_dims = (w, h);
        self.last_stride_px = stride_px;
        self.last_offsets = (vbe.x_offset, vbe.y_offset);
        self.last_enable_gen = vbe.enable_gen;
        self.has_frame = true;
        Some((w, h, changed))
    }
}

/// Workspace-local floating window rectangle for fixed-mode guest auto-fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedGuestRect {
    /// Horizontal offset inside the host workspace in logical pixels.
    pub x: f32,
    /// Vertical offset inside the host workspace in logical pixels.
    pub y: f32,
    /// Window width in logical pixels.
    pub w: f32,
    /// Window height (body plus top chrome) in logical pixels.
    pub h: f32,
}

/// Host desktop workspace geometry passed to [`FixedGuestFit::on_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedGuestWorkspace {
    /// Current floating rectangle of the host guest window.
    pub cur: FixedGuestRect,
    /// Height of the host title bar plus any active session strip in logical pixels.
    pub top_chrome: f32,
    /// Available host workspace width in logical pixels.
    pub ws_w: f32,
    /// Available host workspace height in logical pixels.
    pub ws_h: f32,
    /// Minimum allowed host window width in logical pixels.
    pub min_w: f32,
    /// Minimum allowed host window height in logical pixels.
    pub min_h: f32,
    /// `true` only when the host guest window is visible, floating, non-maximized, and not in menu view.
    pub floating_unmaximized: bool,
}

/// Tracks host window auto-fit geometry for fixed-mode guests (such as Bochs VBE GOP)
/// so a floating, unmaximized guest window matches `frame_w x (frame_h + top_chrome)` 1:1
/// for zero-scale fast-blit without overriding manual user resizes, tiled/maximized layouts,
/// or clipped windows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FixedGuestFit {
    last_eligible: Option<(u32, u32, u32)>,
    observed_size: Option<(f32, f32)>,
    user_resized: bool,
    // The first frame does not move the window to the middle.
    keeps_place: bool,
}

impl FixedGuestFit {
    /// Creates an uninitialized auto-fit tracker for a new fixed-mode guest session.
    pub const fn new() -> Self {
        Self {
            last_eligible: None,
            observed_size: None,
            user_resized: false,
            keeps_place: false,
        }
    }

    /// Creates a tracker for a guest that starts in the window of another guest. This window stays at
    /// its place.
    pub const fn in_place() -> Self {
        Self {
            keeps_place: true,
            ..Self::new()
        }
    }

    /// Notes that the floating window `cur` shows a frame of its own size. A later
    /// mismatch then means that the frame or the chrome changed, or that the person
    /// gave the window another size.
    pub fn settled(&mut self, frame_w: u32, frame_h: u32, ws: FixedGuestWorkspace) {
        if ws.floating_unmaximized {
            self.last_eligible = Some((frame_w, frame_h, ws.top_chrome as u32));
            self.observed_size = Some((ws.cur.w, ws.cur.h));
            self.user_resized = false;
        }
    }

    /// Evaluates whether the host guest window should resize to match the presented
    /// fixed-mode frame `(frame_w, frame_h)` plus `ws.top_chrome`.
    ///
    /// Returns `Some(rect)` only on the first eligible frame or on a guest mode or
    /// top-chrome change since the last eligible floating frame, when the window is
    /// floating, unmaximized, unclipped, not manually resized, and the exact 1:1 target
    /// fits within `[min_w..=ws_w] x [min_h..=ws_h]`.
    pub fn on_frame(
        &mut self,
        frame_w: u32,
        frame_h: u32,
        ws: FixedGuestWorkspace,
    ) -> Option<FixedGuestRect> {
        if frame_w == 0
            || frame_h == 0
            || !ws.top_chrome.is_finite()
            || ws.top_chrome < 0.0
            || ws.top_chrome > 4096.0
            || !ws.ws_w.is_finite()
            || !ws.ws_h.is_finite()
            || ws.ws_w <= 0.0
            || ws.ws_h <= 0.0
            || ws.ws_w > 65536.0
            || ws.ws_h > 65536.0
            || !ws.min_w.is_finite()
            || !ws.min_h.is_finite()
            || ws.min_w < 0.0
            || ws.min_h < 0.0
        {
            return None;
        }
        if !ws.floating_unmaximized {
            return None;
        }
        if ws.cur.w.is_finite() && ws.cur.h.is_finite() {
            if let Some((ow, oh)) = self.observed_size {
                if (ws.cur.w - ow).abs() >= 1.0 || (ws.cur.h - oh).abs() >= 1.0 {
                    self.user_resized = true;
                }
            } else {
                self.observed_size = Some((ws.cur.w, ws.cur.h));
            }
        }
        if self.user_resized {
            return None;
        }
        if !ws.cur.x.is_finite()
            || !ws.cur.y.is_finite()
            || !ws.cur.w.is_finite()
            || !ws.cur.h.is_finite()
            || ws.cur.x < 0.0
            || ws.cur.y < 0.0
            || ws.cur.x + ws.cur.w > ws.ws_w
            || ws.cur.y + ws.cur.h > ws.ws_h
        {
            if self.last_eligible.is_none() {
                self.keeps_place = true;
            }
            return None;
        }

        let top_chrome_px = ws.top_chrome as u32;
        let key = (frame_w, frame_h, top_chrome_px);
        let is_first_eligible = self.last_eligible.is_none();
        if self.last_eligible == Some(key) {
            return None;
        }
        self.last_eligible = Some(key);

        let target_w = frame_w as f32;
        let target_h = frame_h as f32 + (top_chrome_px as f32);
        if target_w < ws.min_w || target_h < ws.min_h || target_w > ws.ws_w || target_h > ws.ws_h {
            return None;
        }
        let max_x = ws.ws_w - target_w;
        let max_y = ws.ws_h - target_h;
        let (x, y) = if is_first_eligible && !self.keeps_place {
            (((max_x * 0.5) as u32) as f32, ((max_y * 0.5) as u32) as f32)
        } else {
            (
                (ws.cur.x.clamp(0.0, max_x) as u32) as f32,
                (ws.cur.y.clamp(0.0, max_y) as u32) as f32,
            )
        };
        self.observed_size = Some((target_w, target_h));
        if (x - ws.cur.x).abs() < 0.5
            && (y - ws.cur.y).abs() < 0.5
            && (target_w - ws.cur.w).abs() < 0.5
            && (target_h - ws.cur.h).abs() < 0.5
        {
            return None;
        }
        Some(FixedGuestRect {
            x,
            y,
            w: target_w,
            h: target_h,
        })
    }
}

// ============================================================================
// i8042 PS/2 Keyboard & Auxiliary IntelliMouse Controller (Ports 0x60 / 0x64)
// ============================================================================

/// Translates a Linux evdev key code (emitted by CranOS `live_window`) into an XT Set 1
/// `(needs_e0_prefix, make_scancode)` pair for the i8042 PS/2 keyboard port.
pub fn evdev_to_xt_set1(evdev_code: u32) -> Option<(bool, u8)> {
    match evdev_code {
        1..=88 => Some((false, evdev_code as u8)),
        96 => Some((true, 0x1C)),  // KEY_KPENTER
        97 => Some((true, 0x1D)),  // KEY_RIGHTCTRL
        98 => Some((true, 0x35)),  // KEY_KPSLASH
        99 => Some((true, 0x37)),  // KEY_SYSRQ / PrintScreen
        100 => Some((true, 0x38)), // KEY_RIGHTALT
        102 => Some((true, 0x47)), // KEY_HOME
        103 => Some((true, 0x48)), // KEY_UP
        104 => Some((true, 0x49)), // KEY_PAGEUP
        105 => Some((true, 0x4B)), // KEY_LEFT
        106 => Some((true, 0x4D)), // KEY_RIGHT
        107 => Some((true, 0x4F)), // KEY_END
        108 => Some((true, 0x50)), // KEY_DOWN
        109 => Some((true, 0x51)), // KEY_PAGEDOWN
        110 => Some((true, 0x52)), // KEY_INSERT
        111 => Some((true, 0x53)), // KEY_DELETE
        125 => Some((true, 0x5B)), // KEY_LEFTMETA (Windows key)
        126 => Some((true, 0x5C)), // KEY_RIGHTMETA
        127 => Some((true, 0x5D)), // KEY_COMPOSE / Menu
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ps2ByteKind {
    Keyboard,
    Aux,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingAux {
    Delta { dx: i32, dy: i32, dz: i32 },
    Buttons(u8),
}

// Maps XT Set 1 make codes `0..=88` to PS/2 Scancode Set 2 make codes when i8042 translation is off.
const SET1_TO_SET2: [u8; 89] = [
    0x00, 0x76, 0x16, 0x1E, 0x26, 0x25, 0x2E, 0x36, 0x3D, 0x3E, 0x46, 0x45, 0x4E, 0x55, 0x66, 0x0D,
    0x15, 0x1D, 0x24, 0x2D, 0x2C, 0x35, 0x3C, 0x43, 0x44, 0x4D, 0x54, 0x5B, 0x5A, 0x14, 0x1C, 0x1B,
    0x23, 0x2B, 0x34, 0x33, 0x3B, 0x42, 0x4B, 0x4C, 0x52, 0x0E, 0x12, 0x5D, 0x1A, 0x22, 0x21, 0x2A,
    0x32, 0x31, 0x3A, 0x41, 0x49, 0x4A, 0x59, 0x7C, 0x11, 0x29, 0x58, 0x05, 0x06, 0x04, 0x0C, 0x03,
    0x0B, 0x83, 0x0A, 0x01, 0x09, 0x77, 0x7E, 0x6C, 0x75, 0x7D, 0x7B, 0x6B, 0x73, 0x74, 0x79, 0x69,
    0x72, 0x7A, 0x70, 0x71, 0x00, 0x00, 0x61, 0x78, 0x07,
];

fn set1_to_set2(extended: bool, make: u8) -> u8 {
    if extended {
        match make {
            0x1C => 0x5A, // KPEnter
            0x1D => 0x14, // RCtrl
            0x35 => 0x4A, // KPSlash
            0x37 => 0x7C, // PrintScreen
            0x38 => 0x11, // RAlt
            0x47 => 0x6C, // Home
            0x48 => 0x75, // Up
            0x49 => 0x7D, // PageUp
            0x4B => 0x6B, // Left
            0x4D => 0x74, // Right
            0x4F => 0x69, // End
            0x50 => 0x72, // Down
            0x51 => 0x7A, // PageDown
            0x52 => 0x70, // Insert
            0x53 => 0x71, // Delete
            0x5B => 0x1F, // LeftMeta
            0x5C => 0x27, // RightMeta
            0x5D => 0x2F, // Menu
            _ => 0,
        }
    } else {
        SET1_TO_SET2.get(usize::from(make)).copied().unwrap_or(0)
    }
}

// Wire FIFO budget reserved for coalescible mouse motion/wheel packets (leaves 48 B for keys & buttons).
const PS2_MOTION_FIFO_CAP: usize = 64;
// Wire FIFO budget for keyboard & button events (leaves 16 B headroom for command replies).
const PS2_EVENT_FIFO_CAP: usize = 112;
const PS2_MAX_FIFO: usize = 128;
const PS2_MAX_PENDING_KBD_PRESSES: usize = 128;
const PS2_MAX_PENDING_AUX: usize = 256;

/// Hardware-accurate i8042 PS/2 keyboard & auxiliary IntelliMouse controller (`0x60`/`0x64`)
/// supporting Windows `i8042prt.sys` probe/reset commands, multi-byte IRQ 1 / IRQ 12 chaining,
/// Set 1 and raw Set 2 scancodes, lossless motion/wheel splitting, focus-loss release, and
/// pressure-safe deferred key/button delivery.
#[derive(Clone, Debug)]
pub struct Ps2Controller {
    fifo: VecDeque<(u8, Ps2ByteKind)>,
    pending_kbd: VecDeque<(bool, u8, bool)>,
    pending_aux: VecDeque<PendingAux>,
    ctrl_reply: Option<u8>,
    last_data: u8,
    pending_ctrl_cmd: u8,
    cfg: u8,
    kbd_pending_cmd: Option<u8>,
    kbd_scanning: bool,
    scancode_set: u8,
    // Bitsets of currently pressed XT Set 1 make codes (`[0]` = plain, `[1]` = `0xE0`-extended).
    held_keys: [u128; 2],
    mouse_pending_cmd: Option<u8>,
    mouse_reporting: bool,
    mouse_scaling_2_1: bool,
    mouse_resolution: u8,
    mouse_sample_rate: u8,
    mouse_rate_hist: [u8; 3],
    mouse_id: u8,
    mouse_buttons: u8,
    wire_mouse_buttons: u8,
    last_mouse_xy: Option<(i32, i32)>,
    pending_irq: Option<u8>,
    reset_requested: bool,
}

impl Ps2Controller {
    /// Creates an initialized i8042 controller with IRQ 1, IRQ 12, translation, and active reporting.
    pub fn new() -> Self {
        Self {
            fifo: VecDeque::new(),
            pending_kbd: VecDeque::new(),
            pending_aux: VecDeque::new(),
            ctrl_reply: None,
            last_data: 0,
            pending_ctrl_cmd: 0,
            cfg: 0x47, // IRQ1 + IRQ12 + system flag + Set 2->1 translation
            kbd_pending_cmd: None,
            kbd_scanning: true,
            scancode_set: 2,
            held_keys: [0; 2],
            mouse_pending_cmd: None,
            mouse_reporting: true,
            mouse_scaling_2_1: false,
            mouse_resolution: 2,
            mouse_sample_rate: 100,
            mouse_rate_hist: [0; 3],
            mouse_id: 0,
            mouse_buttons: 0,
            wire_mouse_buttons: 0,
            last_mouse_xy: None,
            pending_irq: None,
            reset_requested: false,
        }
    }

    /// Consumes a pending i8042 CPU reset pulse (`0x64` command `0xFE`), if requested.
    pub fn take_reset_request(&mut self) -> bool {
        core::mem::take(&mut self.reset_requested)
    }

    /// Returns the active PS/2 mouse device ID (`0x00` standard 3-byte, `0x03` IntelliMouse wheel).
    pub const fn mouse_id(&self) -> u8 {
        self.mouse_id
    }

    /// Consumes the pending edge-triggered ISA IRQ (`1` = keyboard, `12` = aux mouse) if any.
    pub fn take_pending_irq(&mut self) -> Option<u8> {
        self.pending_irq.take()
    }

    fn front_irq(&self) -> Option<u8> {
        if self.ctrl_reply.is_some() {
            return None;
        }
        match self.fifo.front() {
            Some((_, Ps2ByteKind::Keyboard)) if (self.cfg & 0x01) != 0 => Some(1),
            Some((_, Ps2ByteKind::Aux)) if (self.cfg & 0x02) != 0 => Some(12),
            _ => None,
        }
    }

    fn latch_front_irq(&mut self) {
        if let Some(irq) = self.front_irq() {
            self.pending_irq = Some(irq);
        }
    }

    fn enqueue_wire_bytes(&mut self, bytes: &[u8], kind: Ps2ByteKind, cap: usize) -> bool {
        if self.fifo.len().saturating_add(bytes.len()) > cap {
            return false;
        }
        let was_empty = self.fifo.is_empty();
        for &b in bytes {
            self.fifo.push_back((b, kind));
        }
        if was_empty && self.ctrl_reply.is_none() {
            self.latch_front_irq();
        }
        true
    }

    fn emit_raw_set2(&self) -> bool {
        (self.cfg & 0x40) == 0 && self.scancode_set == 2
    }

    fn encode_key_bytes(&self, extended: bool, make: u8, pressed: bool) -> ([u8; 3], usize) {
        if self.emit_raw_set2() {
            let s2 = set1_to_set2(extended, make);
            if s2 == 0 {
                return ([0; 3], 0);
            }
            match (extended, pressed) {
                (false, true) => ([s2, 0, 0], 1),
                (false, false) => ([0xF0, s2, 0], 2),
                (true, true) => ([0xE0, s2, 0], 2),
                (true, false) => ([0xE0, 0xF0, s2], 3),
            }
        } else {
            let code = if pressed { make } else { make | 0x80 };
            if extended {
                ([0xE0, code, 0], 2)
            } else {
                ([code, 0, 0], 1)
            }
        }
    }

    fn emit_aux_wire_packet(&mut self, buttons: u8, dx: i32, dy: i32, dz: i8, cap: usize) -> bool {
        // PS/2 Y axis is inverted relative to screen coordinates (positive = up).
        let dx = dx.clamp(-127, 127);
        let dy = dy.saturating_neg().clamp(-127, 127);
        let mut b0 = 0x08u8 | (buttons & 0x07);
        if dx < 0 {
            b0 |= 0x10;
        }
        if dy < 0 {
            b0 |= 0x20;
        }
        if self.mouse_id == 3 {
            let dz = dz.clamp(-8, 7) as u8;
            self.enqueue_wire_bytes(
                &[b0, dx as i8 as u8, dy as i8 as u8, dz],
                Ps2ByteKind::Aux,
                cap,
            )
        } else {
            self.enqueue_wire_bytes(&[b0, dx as i8 as u8, dy as i8 as u8], Ps2ByteKind::Aux, cap)
        }
    }

    // Moves deferred keyboard events and coalesced mouse motion/wheel/button events into the
    // hardware FIFO while preserving chronological order and reserving release/reply headroom.
    fn pump_pending(&mut self) {
        if self.kbd_scanning && (self.cfg & 0x10) == 0 {
            while let Some(&(extended, make, pressed)) = self.pending_kbd.front() {
                let (buf, len) = self.encode_key_bytes(extended, make, pressed);
                if len == 0 {
                    self.pending_kbd.pop_front();
                    continue;
                }
                if !self.enqueue_wire_bytes(&buf[..len], Ps2ByteKind::Keyboard, PS2_EVENT_FIFO_CAP)
                {
                    break;
                }
                self.pending_kbd.pop_front();
            }
        }
        if self.mouse_reporting && (self.cfg & 0x20) == 0 {
            while let Some(front) = self.pending_aux.front().copied() {
                match front {
                    PendingAux::Buttons(buttons) => {
                        if !self.emit_aux_wire_packet(buttons, 0, 0, 0, PS2_EVENT_FIFO_CAP) {
                            break;
                        }
                        self.wire_mouse_buttons = buttons;
                        self.pending_aux.pop_front();
                    }
                    PendingAux::Delta { dx, dy, dz } => {
                        let effective_dz = if self.mouse_id == 3 { dz } else { 0 };
                        if dx == 0 && dy == 0 && effective_dz == 0 {
                            self.pending_aux.pop_front();
                            continue;
                        }
                        let step_x = dx.clamp(-127, 127);
                        let step_y = dy.clamp(-127, 127);
                        let step_z = effective_dz.clamp(-7, 7) as i8;
                        if !self.emit_aux_wire_packet(
                            self.wire_mouse_buttons,
                            step_x,
                            step_y,
                            step_z,
                            PS2_MOTION_FIFO_CAP,
                        ) {
                            break;
                        }
                        let next_dx = dx - step_x;
                        let next_dy = dy - step_y;
                        let next_dz = effective_dz - i32::from(step_z);
                        if next_dx == 0 && next_dy == 0 && next_dz == 0 {
                            self.pending_aux.pop_front();
                        } else if let Some(PendingAux::Delta {
                            dx: rdx,
                            dy: rdy,
                            dz: rdz,
                        }) = self.pending_aux.front_mut()
                        {
                            *rdx = next_dx;
                            *rdy = next_dy;
                            *rdz = next_dz;
                        }
                    }
                }
            }
        }
    }

    /// Reads i8042 status port `0x64`.
    pub fn read_status(&self) -> u8 {
        let mut st = 0x14u8; // system flag + keyboard unlocked
        if self.ctrl_reply.is_some() {
            st |= 0x01; // controller output buffer full (AUXB=0)
        } else if let Some(&(_, kind)) = self.fifo.front() {
            st |= 0x01;
            if kind == Ps2ByteKind::Aux {
                st |= 0x20;
            }
        }
        st
    }

    /// Reads i8042 data port `0x60`, pumps deferred events, and arms the next IRQ if queued.
    pub fn read_data(&mut self) -> u8 {
        let byte = if let Some(b) = self.ctrl_reply.take() {
            self.last_data = b;
            b
        } else if let Some((b, _)) = self.fifo.pop_front() {
            self.last_data = b;
            b
        } else {
            self.last_data
        };
        self.pump_pending();
        self.pending_irq = self.front_irq();
        byte
    }

    /// Writes i8042 command port `0x64`.
    pub fn write_cmd(&mut self, val: u8) {
        self.pending_ctrl_cmd = 0;
        match val {
            0x20 => {
                self.ctrl_reply = Some(self.cfg);
                self.pending_irq = None;
            }
            0x60 | 0xD2 | 0xD3 | 0xD4 => self.pending_ctrl_cmd = val,
            0xA7 => self.cfg |= 0x20, // disable aux clock
            0xA8 => {
                self.cfg &= !0x20; // enable aux clock
                self.pump_pending();
            }
            0xA9 => {
                self.ctrl_reply = Some(0x00); // aux port test OK
                self.pending_irq = None;
            }
            0xAA => {
                self.ctrl_reply = Some(0x55); // controller self-test OK
                self.pending_irq = None;
            }
            0xAB => {
                self.ctrl_reply = Some(0x00); // keyboard port test OK
                self.pending_irq = None;
            }
            0xAD => self.cfg |= 0x10, // disable keyboard clock
            0xAE => {
                self.cfg &= !0x10; // enable keyboard clock
                self.pump_pending();
            }
            0xFE => self.reset_requested = true, // pulse CPU reset line
            _ => {}
        }
    }

    /// Writes i8042 data port `0x60`.
    pub fn write_data(&mut self, val: u8) {
        match self.pending_ctrl_cmd {
            0x60 => {
                self.pending_ctrl_cmd = 0;
                let old = self.cfg;
                self.cfg = val;
                if (val & 0x01) == 0 && self.pending_irq == Some(1) {
                    self.pending_irq = None;
                }
                if (val & 0x02) == 0 && self.pending_irq == Some(12) {
                    self.pending_irq = None;
                }
                self.pump_pending();
                let kbd_newly_enabled = (old & 0x01) == 0 && (val & 0x01) != 0;
                let aux_newly_enabled = (old & 0x02) == 0 && (val & 0x02) != 0;
                if self.ctrl_reply.is_none() {
                    match self.fifo.front() {
                        Some((_, Ps2ByteKind::Keyboard)) if kbd_newly_enabled => {
                            self.latch_front_irq();
                        }
                        Some((_, Ps2ByteKind::Aux)) if aux_newly_enabled => {
                            self.latch_front_irq();
                        }
                        _ => {}
                    }
                }
            }
            0xD2 => {
                self.pending_ctrl_cmd = 0;
                let _ = self.enqueue_wire_bytes(&[val], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
            0xD3 => {
                self.pending_ctrl_cmd = 0;
                let _ = self.enqueue_wire_bytes(&[val], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xD4 => {
                self.pending_ctrl_cmd = 0;
                self.cfg &= !0x20; // sending an aux command enables the aux port clock
                self.handle_mouse_cmd(val);
            }
            _ => {
                self.pending_ctrl_cmd = 0;
                self.cfg &= !0x10; // sending a keyboard command enables the keyboard port clock
                self.handle_kbd_cmd(val);
            }
        }
    }

    fn handle_kbd_cmd(&mut self, val: u8) {
        if let Some(cmd) = self.kbd_pending_cmd.take() {
            if cmd == 0xF0 {
                if val == 0x00 {
                    let reported = if (self.cfg & 0x40) != 0 {
                        match self.scancode_set {
                            1 => 0x43,
                            _ => 0x41,
                        }
                    } else {
                        self.scancode_set
                    };
                    let _ = self.enqueue_wire_bytes(
                        &[0xFA, reported],
                        Ps2ByteKind::Keyboard,
                        PS2_MAX_FIFO,
                    );
                } else {
                    if matches!(val, 1 | 2) {
                        self.scancode_set = val;
                    }
                    let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
                }
            } else {
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
            return;
        }
        match val {
            0xED | 0xF0 | 0xF3 => {
                self.kbd_pending_cmd = Some(val);
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
            0xEE => {
                let _ = self.enqueue_wire_bytes(&[0xEE], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
            0xF2 => {
                let _ = self.enqueue_wire_bytes(
                    &[0xFA, 0xAB, 0x83],
                    Ps2ByteKind::Keyboard,
                    PS2_MAX_FIFO,
                );
            }
            0xF4 => {
                self.kbd_scanning = true;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
                self.pump_pending();
            }
            0xF5 => {
                self.kbd_scanning = false;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
            0xF6 => {
                self.kbd_scanning = true;
                self.scancode_set = 2;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
                self.pump_pending();
            }
            0xFF => {
                self.kbd_scanning = true;
                self.scancode_set = 2;
                self.held_keys = [0; 2];
                self.pending_kbd.clear();
                let prev_front = self.fifo.front().map(|(_, k)| *k);
                self.fifo.retain(|(_, k)| *k != Ps2ByteKind::Keyboard);
                let _ = self.enqueue_wire_bytes(&[0xFA, 0xAA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
                if self.ctrl_reply.is_none() && prev_front != self.fifo.front().map(|(_, k)| *k) {
                    self.latch_front_irq();
                }
            }
            _ => {
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Keyboard, PS2_MAX_FIFO);
            }
        }
    }

    fn handle_mouse_cmd(&mut self, val: u8) {
        if let Some(cmd) = self.mouse_pending_cmd.take() {
            match cmd {
                0xF3 => {
                    self.mouse_sample_rate = val;
                    self.mouse_rate_hist = [self.mouse_rate_hist[1], self.mouse_rate_hist[2], val];
                    if self.mouse_rate_hist == [200, 100, 80] {
                        self.mouse_id = 3; // IntelliMouse 3-button + scroll wheel
                    }
                }
                0xE8 => {
                    self.mouse_resolution = val & 0x03;
                }
                _ => {}
            }
            let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            return;
        }
        match val {
            0xE6 => {
                self.mouse_scaling_2_1 = false;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xE7 => {
                self.mouse_scaling_2_1 = true;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xE8 | 0xF3 => {
                self.mouse_pending_cmd = Some(val);
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xE9 => {
                let status = (self.mouse_buttons & 0x07)
                    | if self.mouse_scaling_2_1 { 0x10 } else { 0 }
                    | if self.mouse_reporting { 0x20 } else { 0 };
                let _ = self.enqueue_wire_bytes(
                    &[0xFA, status, self.mouse_resolution, self.mouse_sample_rate],
                    Ps2ByteKind::Aux,
                    PS2_MAX_FIFO,
                );
            }
            0xF2 => {
                let _ =
                    self.enqueue_wire_bytes(&[0xFA, self.mouse_id], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xF4 => {
                self.mouse_reporting = true;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
                self.pump_pending();
            }
            0xF5 => {
                self.mouse_reporting = false;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xF6 => {
                self.mouse_reporting = false;
                self.mouse_scaling_2_1 = false;
                self.mouse_resolution = 2;
                self.mouse_sample_rate = 100;
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
            0xFF => {
                self.mouse_reporting = false;
                self.mouse_scaling_2_1 = false;
                self.mouse_resolution = 2;
                self.mouse_sample_rate = 100;
                self.mouse_rate_hist = [0; 3];
                self.mouse_id = 0;
                self.mouse_buttons = 0;
                self.wire_mouse_buttons = 0;
                self.last_mouse_xy = None;
                self.pending_aux.clear();
                let prev_front = self.fifo.front().map(|(_, k)| *k);
                self.fifo.retain(|(_, k)| *k != Ps2ByteKind::Aux);
                let _ =
                    self.enqueue_wire_bytes(&[0xFA, 0xAA, 0x00], Ps2ByteKind::Aux, PS2_MAX_FIFO);
                if self.ctrl_reply.is_none() && prev_front != self.fifo.front().map(|(_, k)| *k) {
                    self.latch_front_irq();
                }
            }
            _ => {
                let _ = self.enqueue_wire_bytes(&[0xFA], Ps2ByteKind::Aux, PS2_MAX_FIFO);
            }
        }
    }

    /// Injects a Linux evdev key event translated to Set 1 or raw Set 2 (matching `cfg` and `F0`).
    ///
    /// Releases for currently held keys are always retained under queue pressure (even while the
    /// keyboard clock is temporarily stopped with `0xAD`), while unmatched releases (including
    /// releases of presses dropped past capacity) are ignored to keep the queue strictly bounded.
    pub fn push_evdev_key(&mut self, evdev_code: u32, pressed: bool) {
        let Some((extended, make)) = evdev_to_xt_set1(evdev_code) else {
            return;
        };
        let bank = usize::from(extended);
        let bit = 1u128 << (make & 0x7F);
        let was_held = (self.held_keys[bank] & bit) != 0;
        if pressed {
            if !self.kbd_scanning
                || (self.cfg & 0x10) != 0
                || self.pending_kbd.len() >= PS2_MAX_PENDING_KBD_PRESSES
            {
                return;
            }
            self.held_keys[bank] |= bit;
        } else {
            if !was_held {
                return;
            }
            self.held_keys[bank] &= !bit;
        }
        self.pending_kbd.push_back((extended, make, pressed));
        self.pump_pending();
    }

    fn push_aux_delta(&mut self, dx: i32, dy: i32, dz: i32) {
        if !self.mouse_reporting || (self.cfg & 0x20) != 0 {
            return;
        }
        if dx == 0 && dy == 0 && dz == 0 {
            return;
        }
        if let Some(PendingAux::Delta {
            dx: rdx,
            dy: rdy,
            dz: rdz,
        }) = self.pending_aux.back_mut()
        {
            *rdx = rdx.saturating_add(dx);
            *rdy = rdy.saturating_add(dy);
            *rdz = rdz.saturating_add(dz);
        } else if self.pending_aux.len() < PS2_MAX_PENDING_AUX {
            self.pending_aux.push_back(PendingAux::Delta { dx, dy, dz });
        }
        self.pump_pending();
    }

    /// Injects absolute guest-window pointer coordinates as lossless split PS/2 relative packets.
    pub fn push_mouse_motion(&mut self, x: i32, y: i32) {
        let prev = self.last_mouse_xy.replace((x, y));
        let Some((px, py)) = prev else {
            return;
        };
        self.push_aux_delta(x.saturating_sub(px), y.saturating_sub(py), 0);
    }

    /// Injects a Linux evdev mouse button (`272`=Left, `273`=Right, `274`=Middle) transition.
    pub fn push_mouse_button(&mut self, linux_code: u32, pressed: bool) {
        let bit = match linux_code {
            272 => 1u8 << 0,
            273 => 1u8 << 1,
            274 => 1u8 << 2,
            _ => return,
        };
        let next = if pressed {
            self.mouse_buttons | bit
        } else {
            self.mouse_buttons & !bit
        };
        if next == self.mouse_buttons {
            return;
        }
        if pressed && (!self.mouse_reporting || (self.cfg & 0x20) != 0) {
            return;
        }
        self.mouse_buttons = next;
        if self.pending_aux.len() >= PS2_MAX_PENDING_AUX {
            if let Some(PendingAux::Buttons(last)) = self.pending_aux.back_mut() {
                *last = next;
            } else {
                self.pending_aux.push_back(PendingAux::Buttons(next));
            }
        } else {
            self.pending_aux.push_back(PendingAux::Buttons(next));
        }
        self.pump_pending();
    }

    /// Injects an X11 discrete vertical wheel event (`4`=up, `5`=down), splitting large counts
    /// across multiple IntelliMouse packets when `mouse_id == 3`.
    pub fn push_mouse_wheel(&mut self, x11_code: u32, count: u32) {
        if self.mouse_id != 3 || count == 0 {
            return;
        }
        let mag = count.min(i32::MAX as u32) as i32;
        let dz = match x11_code {
            4 => -mag, // PS/2 IntelliMouse negative Z = scroll up
            5 => mag,  // PS/2 IntelliMouse positive Z = scroll down
            _ => return,
        };
        self.push_aux_delta(0, 0, dz);
    }

    /// Releases only held PS/2 mouse buttons, clears the relative pointer anchor, and drops any
    /// unsent queued auxiliary motion/wheel entries without touching held keyboard keys (used when
    /// handing pointer input off to the USB HID tablet).
    pub fn release_mouse_only(&mut self) {
        self.last_mouse_xy = None;
        self.mouse_buttons = 0;
        self.pending_aux.clear();
        if self.wire_mouse_buttons != 0 {
            self.pending_aux.push_back(PendingAux::Buttons(0));
            self.pump_pending();
        }
    }

    /// Handles host window focus transitions (`FOCUS(0)` / `FOCUS(1)`).
    ///
    /// Always resets the pointer delta anchor so re-entering the window cannot jump from a stale
    /// coordinate, and on focus loss (`focused == false`) queues paired break scancodes and a
    /// button-release packet for every previously delivered key and button (even if the port clock
    /// is currently stopped via `0xAD`/`0xA7`, so re-enabling via `0xAE`/`0xA8` delivers them).
    pub fn on_focus_change(&mut self, focused: bool) {
        self.last_mouse_xy = None;
        if focused {
            return;
        }
        for bank in 0..2usize {
            let mut mask = self.held_keys[bank];
            self.held_keys[bank] = 0;
            while mask != 0 {
                let make = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                self.pending_kbd.push_back((bank == 1, make, false));
            }
        }
        if self.mouse_buttons != 0 {
            self.mouse_buttons = 0;
            if let Some(PendingAux::Buttons(last)) = self.pending_aux.back_mut() {
                *last = 0;
            } else {
                self.pending_aux.push_back(PendingAux::Buttons(0));
            }
        }
        self.pump_pending();
    }
}

impl Default for Ps2Controller {
    fn default() -> Self {
        Self::new()
    }
}

/// Endpoint-preserving viewport-to-guest coordinate mapper for fixed-mode guest windows (such as
/// UEFI / Windows 11). Handles `0` and `1`-pixel viewports or frames without division by zero,
/// maps exact corners `(0, 0)` and `(vw-1, vh-1)` to `(0, 0)` and `(fw-1, fh-1)`, and preserves
/// center alignment across arbitrary window resizes.
pub fn map_viewport_to_guest(
    pos_x: f32,
    pos_y: f32,
    viewport_w: u32,
    viewport_h: u32,
    frame_w: u32,
    frame_h: u32,
) -> Option<(u32, u32)> {
    if viewport_w == 0 || viewport_h == 0 || frame_w == 0 || frame_h == 0 {
        return None;
    }
    let map_axis = |pos: f32, v: u32, f: u32| -> u32 {
        if !pos.is_finite() || v <= 1 || f <= 1 {
            return 0;
        }
        let max_v = (v - 1) as f32;
        let max_f = (f - 1) as f32;
        let clamped = pos.clamp(0.0, max_v);
        if v == f {
            (clamped + 0.5) as u32
        } else {
            (((clamped * max_f) / max_v) + 0.5) as u32
        }
        .min(f - 1)
    };
    Some((
        map_axis(pos_x, viewport_w, frame_w),
        map_axis(pos_y, viewport_h, frame_h),
    ))
}

/// Maps a guest framebuffer coordinate `(x, y)` inside `frame_w x frame_h` into USB HID absolute
/// tablet coordinates `(0..=32767, 0..=32767)`.
///
/// Maps exact corners `0 -> 0` and `dim - 1 -> 32767`, handles `dim <= 1` without division by
/// zero, and centers interior pixels on `((2*c + 1) * 32767) / (2 * dim)` so Windows `win32k`
/// `MOUSE_MOVE_ABSOLUTE` reconstructs every guest pixel with zero rounding error.
pub fn map_guest_to_hid_abs(x: u32, y: u32, frame_w: u32, frame_h: u32) -> (u16, u16) {
    let map_axis = |c: u32, dim: u32| -> u16 {
        if dim <= 1 {
            return 0;
        }
        let clamped = c.min(dim - 1);
        if clamped == 0 {
            0
        } else if clamped == dim - 1 {
            32767
        } else {
            (((2 * u64::from(clamped) + 1) * 32767) / (2 * u64::from(dim))) as u16
        }
    };
    (map_axis(x, frame_w), map_axis(y, frame_h))
}

/// Coordinates exclusive pointer routing between legacy relative PS/2 mouse (`IRQ 12`) and the
/// inbox USB HID Absolute Tablet (`00:04.0` xHCI) while keeping PS/2 keyboard (`IRQ 1`) always
/// active.
///
/// Ensures a single clean button-release handoff when switching routes (never touching held
/// keyboard keys) and releases all held buttons on the active route plus all PS/2 keys on focus
/// loss (`FOCUS(0)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinPointerRouter {
    using_tablet: bool,
}

impl WinPointerRouter {
    /// Creates a router starting on the legacy PS/2 mouse until the USB HID tablet configures.
    pub const fn new() -> Self {
        Self {
            using_tablet: false,
        }
    }

    /// Returns `true` when pointer events are currently routed to the USB HID Absolute Tablet.
    pub const fn using_tablet(&self) -> bool {
        self.using_tablet
    }

    /// Synchronizes route selection with `xhci.tablet_active()`, performing a one-shot mouse
    /// release on the outgoing route whenever the active device transitions.
    pub fn sync_route(
        &mut self,
        ps2: &mut Ps2Controller,
        xhci: &mut crate::virtual_xhci::VirtualXhci,
    ) -> bool {
        let active = xhci.tablet_active();
        if active && !self.using_tablet {
            ps2.release_mouse_only();
            self.using_tablet = true;
        } else if !active && self.using_tablet {
            xhci.release_all_buttons();
            ps2.release_mouse_only();
            self.using_tablet = false;
        }
        self.using_tablet
    }

    /// Routes a guest-space pointer move event `(x, y)` inside `frame_w x frame_h`.
    pub fn push_motion(
        &mut self,
        x: u32,
        y: u32,
        frame_w: u32,
        frame_h: u32,
        ps2: &mut Ps2Controller,
        xhci: &mut crate::virtual_xhci::VirtualXhci,
    ) {
        if self.sync_route(ps2, xhci) {
            xhci.push_abs_motion(x, y, frame_w, frame_h);
        } else {
            // Keep tablet coordinate warm so first post-handoff click/wheel has exact position.
            xhci.push_abs_motion(x, y, frame_w, frame_h);
            ps2.push_mouse_motion(x as i32, y as i32);
        }
    }

    /// Routes a Linux evdev mouse button event (`272`=left, `273`=right, `274`=middle).
    pub fn push_button(
        &mut self,
        evdev_code: u32,
        pressed: bool,
        ps2: &mut Ps2Controller,
        xhci: &mut crate::virtual_xhci::VirtualXhci,
    ) {
        if self.sync_route(ps2, xhci) {
            xhci.push_button(evdev_code, pressed);
        } else {
            ps2.push_mouse_button(evdev_code, pressed);
        }
    }

    /// Routes an X11 discrete wheel event (`4`=up, `5`=down).
    pub fn push_wheel(
        &mut self,
        x11_code: u32,
        count: u32,
        ps2: &mut Ps2Controller,
        xhci: &mut crate::virtual_xhci::VirtualXhci,
    ) {
        if self.sync_route(ps2, xhci) {
            xhci.push_wheel(x11_code, count);
        } else {
            ps2.push_mouse_wheel(x11_code, count);
        }
    }

    /// Routes a host focus change: always releases held PS/2 keys (and any held PS/2 mouse
    /// buttons) via `ps2.on_focus_change`, and releases held tablet buttons when unfocused.
    pub fn on_focus_change(
        &mut self,
        focused: bool,
        ps2: &mut Ps2Controller,
        xhci: &mut crate::virtual_xhci::VirtualXhci,
    ) {
        let _ = self.sync_route(ps2, xhci);
        ps2.on_focus_change(focused);
        xhci.on_focus_change(focused);
    }
}

/// Default maximum in-place guest warm resets per UEFI VM session to prevent infinite bootloops.
pub const DEFAULT_MAX_WARM_RESETS: u32 = 4;

/// Platform port or controller mechanism that requested a guest warm reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmResetSource {
    /// PCI Reset Control register (`0xCF9`, bit 2 = `RST_CPU`).
    PciCf9,
    /// 8042 PS/2 keyboard controller command `0xFE` (CPU reset pulse).
    Ps2Fe,
    /// System Control Port A (`0x92`, bit 0 rising edge fast reset).
    Port92,
}

impl WarmResetSource {
    /// Stable machine-readable tag for logs and `/vm/uefi/status`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PciCf9 => "pci_cf9",
            Self::Ps2Fe => "ps2_fe",
            Self::Port92 => "port92",
        }
    }
}

/// Decision produced when a guest triggers a platform warm reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmResetOutcome {
    /// User stop request takes priority over guest reset.
    StopRequested,
    /// Fatal CoW overlay exhaustion takes priority over guest reset.
    FatalCow,
    /// Session wall timeout takes priority over guest reset.
    TimedOut,
    /// Reset vCPU, guest RAM, OVMF, and virtual devices in place while preserving the CoW disk.
    ResetInPlace { count: u32, source: WarmResetSource },
    /// Session warm-reset budget reached; terminate cleanly to avoid an infinite bootloop.
    LimitReached { limit: u32, source: WarmResetSource },
}

/// Bounds in-place guest warm resets across a single UEFI VM session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmResetBudget {
    max_resets: u32,
    resets: u32,
    last_source: Option<WarmResetSource>,
}

impl WarmResetBudget {
    /// Creates a warm-reset budget allowing up to `max_resets` in-place resets.
    pub const fn new(max_resets: u32) -> Self {
        Self {
            max_resets,
            resets: 0,
            last_source: None,
        }
    }

    /// Number of in-place warm resets performed so far in this session.
    pub const fn count(&self) -> u32 {
        self.resets
    }

    /// Configured maximum in-place warm resets for this session.
    pub const fn max_resets(&self) -> u32 {
        self.max_resets
    }

    /// Source of the most recent reset request, if any.
    pub const fn last_source(&self) -> Option<WarmResetSource> {
        self.last_source
    }

    /// Resolves a guest warm-reset request with strict precedence:
    /// user stop > fatal CoW exhaustion > session deadline > bounded in-place reset.
    pub fn decide(
        &mut self,
        source: WarmResetSource,
        stop_requested: bool,
        fatal_cow: bool,
        timed_out: bool,
    ) -> WarmResetOutcome {
        if stop_requested {
            return WarmResetOutcome::StopRequested;
        }
        if fatal_cow {
            return WarmResetOutcome::FatalCow;
        }
        if timed_out {
            return WarmResetOutcome::TimedOut;
        }
        self.last_source = Some(source);
        if self.resets >= self.max_resets {
            return WarmResetOutcome::LimitReached {
                limit: self.max_resets,
                source,
            };
        }
        self.resets += 1;
        WarmResetOutcome::ResetInPlace {
            count: self.resets,
            source,
        }
    }
}

// `EFI_SYSTEM_NV_DATA_FV_GUID` (`fff12b8d-7696-4c8b-a985-2747075b4f50`) in UEFI mixed-endian bytes.
const EFI_SYSTEM_NV_DATA_FV_GUID: [u8; 16] = [
    0x8d, 0x2b, 0xf1, 0xff, 0x96, 0x76, 0x8b, 0x4c, 0xa9, 0x85, 0x27, 0x47, 0x07, 0x5b, 0x4f, 0x50,
];

/// Validates an `EFI_FIRMWARE_VOLUME_HEADER` (`_FVH`) for an OVMF NVRAM variable store
/// (`EFI_SYSTEM_NV_DATA_FV_GUID` + 16-bit header checksum) and returns its declared `FvLength` in
/// bytes when well-formed.
pub fn ovmf_varstore_header_len(buf: &[u8]) -> Option<usize> {
    if buf.len() < 0x48
        || buf[0x10..0x20] != EFI_SYSTEM_NV_DATA_FV_GUID
        || buf[0x28..0x2C] != *b"_FVH"
    {
        return None;
    }
    let header_len = usize::from(u16::from_le_bytes([buf[0x30], buf[0x31]]));
    if header_len < 0x48 || !header_len.is_multiple_of(2) || header_len > buf.len() {
        return None;
    }
    let mut sum = 0u16;
    for &chunk in buf[..header_len].as_chunks::<2>().0 {
        sum = sum.wrapping_add(u16::from_le_bytes(chunk));
    }
    if sum != 0 {
        return None;
    }
    let fv_len = u64::from_le_bytes([
        buf[0x20], buf[0x21], buf[0x22], buf[0x23], buf[0x24], buf[0x25], buf[0x26], buf[0x27],
    ]);
    usize::try_from(fv_len).ok()
}

/// Parses the leading `EFI_FIRMWARE_VOLUME_HEADER` (`_FVH`) of a unified OVMF image to locate the
/// writable UEFI variable store prefix (`0..len`) so same-session NVRAM variables survive an
/// in-place warm reset while the immutable `OVMF_CODE` tail reloads pristine.
///
/// Returns `0` when the image has no valid leading firmware volume or exceeds half the image.
pub fn ovmf_varstore_len(fw: &[u8]) -> usize {
    let Some(len) = ovmf_varstore_header_len(fw) else {
        return 0;
    };
    if len >= 4096 && len <= fw.len() / 2 && len.is_multiple_of(4096) {
        len
    } else {
        0
    }
}

// ============================================================================
// Windows Base-Snapshot Device Serialization & Monotonic Clock Rebasing
// ============================================================================

impl VirtualHpet {
    /// Writes HPET state into caller buffer `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, now_ns: u64, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(123);
        out.extend_from_slice(&self.config.to_le_bytes());
        out.extend_from_slice(&self.isr.to_le_bytes());
        out.extend_from_slice(&self.main_counter(now_ns).to_le_bytes());
        for i in 0..3 {
            out.extend_from_slice(&self.timer_cfg[i].to_le_bytes());
            out.extend_from_slice(&self.timer_cmp[i].to_le_bytes());
            out.extend_from_slice(&self.timer_next_match[i].to_le_bytes());
            out.extend_from_slice(&self.timer_period[i].to_le_bytes());
            out.push(u8::from(self.timer_armed[i]));
        }
    }

    /// Captures HPET state at `now_ns`, freezing the monotonic main counter for smooth restore.
    pub fn encode_snapshot(&self, now_ns: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(123);
        self.encode_snapshot_into(now_ns, &mut out);
        out
    }

    /// Restores HPET state anchored cleanly to `restore_now_ns` with zero backward jump.
    pub fn decode_snapshot(bytes: &[u8], restore_now_ns: u64) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let config = r.take_u64()?;
        let isr = r.take_u64()?;
        let frozen_counter = r.take_u64()?;
        let mut timer_cfg = [0u64; 3];
        let mut timer_cmp = [0u64; 3];
        let mut timer_next_match = [0u64; 3];
        let mut timer_period = [0u64; 3];
        let mut timer_armed = [false; 3];
        for i in 0..3 {
            timer_cfg[i] = r.take_u64()?;
            timer_cmp[i] = r.take_u64()?;
            timer_next_match[i] = r.take_u64()?;
            timer_period[i] = r.take_u64()?;
            timer_armed[i] = r.take_bool()?;
        }
        r.finish()?;
        Ok(Self {
            config,
            isr,
            base_ns: restore_now_ns,
            frozen_counter,
            timer_cfg,
            timer_cmp,
            timer_next_match,
            timer_period,
            timer_armed,
        })
    }
}

impl AcpiPm {
    /// Writes ACPI PM1a registers into `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, now_ns: u64, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(15);
        out.extend_from_slice(&self.pm1_sts.to_le_bytes());
        out.extend_from_slice(&self.pm1_en.to_le_bytes());
        out.extend_from_slice(&self.pm1_cnt.to_le_bytes());
        out.extend_from_slice(&self.elapsed_ns(now_ns).to_le_bytes());
        out.push(u8::from(self.shutdown_requested));
    }

    /// Captures ACPI PM1a registers and monotonic elapsed nanoseconds at `now_ns`.
    pub fn encode_snapshot(&self, now_ns: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(15);
        self.encode_snapshot_into(now_ns, &mut out);
        out
    }

    /// Restores ACPI PM1a registers rebased to `restore_now_ns` (works even when
    /// `restore_now_ns < captured_elapsed_ns`, e.g. immediately after cold power-on).
    pub fn decode_snapshot(bytes: &[u8], restore_now_ns: u64) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let pm1_sts = r.take_u16()?;
        let pm1_en = r.take_u16()?;
        let pm1_cnt = r.take_u16()?;
        let elapsed_bias_ns = r.take_u64()?;
        let shutdown_requested = r.take_bool()?;
        r.finish()?;
        Ok(Self {
            pm1_sts,
            pm1_en,
            pm1_cnt,
            start_ns: restore_now_ns,
            elapsed_bias_ns,
            shutdown_requested,
        })
    }
}

impl VirtualCmos {
    /// Writes CMOS state into `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(11);
        out.push(self.rtc.index);
        out.push(u8::from(self.rtc.binary));
        out.extend_from_slice(&self.ram.total_bytes().to_le_bytes());
        out.push(self.vcpu_count);
    }

    /// Captures CMOS register selector, binary mode, RAM layout, and vCPU count (wall clock stays live).
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(11);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores CMOS selector and layout metadata (live wall clock is supplied dynamically on read).
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let index = r.take_u8()?;
        let binary = r.take_bool()?;
        let total_bytes = r.take_u64()? as usize;
        let vcpu_count = r.take_u8()?;
        r.finish()?;
        if total_bytes == 0 || vcpu_count == 0 {
            return Err("invalid CMOS RAM/vCPU layout");
        }
        Ok(Self {
            rtc: VirtualRtc { index, binary },
            ram: GuestRamLayout::new(total_bytes),
            vcpu_count,
        })
    }
}

impl HyperVState {
    /// Writes Hyper-V state into `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, now_ns: u64, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(48);
        out.extend_from_slice(&self.guest_os_id.to_le_bytes());
        out.extend_from_slice(&self.hypercall_msr.to_le_bytes());
        out.extend_from_slice(&self.reference_tsc_msr.to_le_bytes());
        out.extend_from_slice(&self.vp_assist_page_msr.to_le_bytes());
        out.extend_from_slice(&self.elapsed_ns(now_ns).to_le_bytes());
        out.extend_from_slice(&self.tsc_hz.to_le_bytes());
    }

    /// Captures Hyper-V MSRs and monotonic elapsed nanoseconds at `now_ns`.
    pub fn encode_snapshot(&self, now_ns: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(48);
        self.encode_snapshot_into(now_ns, &mut out);
        out
    }

    /// Restores Hyper-V MSRs anchored to `restore_now_ns` with monotonic `TIME_REF_COUNT`.
    pub fn decode_snapshot(
        bytes: &[u8],
        restore_now_ns: u64,
        restore_tsc_hz: u64,
    ) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let guest_os_id = r.take_u64()?;
        let hypercall_msr = r.take_u64()?;
        let reference_tsc_msr = r.take_u64()?;
        let vp_assist_page_msr = r.take_u64()?;
        let elapsed_bias_ns = r.take_u64()?;
        let _captured_tsc_hz = r.take_u64()?;
        r.finish()?;
        Ok(Self {
            guest_os_id,
            hypercall_msr,
            reference_tsc_msr,
            vp_assist_page_msr,
            start_ns: restore_now_ns,
            elapsed_bias_ns,
            tsc_hz: restore_tsc_hz,
            crash: [0; 5],
        })
    }
}

impl BochsVbe {
    /// Writes Bochs VBE DISPI state into `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(26);
        out.extend_from_slice(&self.index.to_le_bytes());
        out.extend_from_slice(&self.xres.to_le_bytes());
        out.extend_from_slice(&self.yres.to_le_bytes());
        out.extend_from_slice(&self.bpp.to_le_bytes());
        out.extend_from_slice(&self.enable.to_le_bytes());
        out.extend_from_slice(&self.virt_width.to_le_bytes());
        out.extend_from_slice(&self.virt_height.to_le_bytes());
        out.extend_from_slice(&self.x_offset.to_le_bytes());
        out.extend_from_slice(&self.y_offset.to_le_bytes());
        out.extend_from_slice(&self.enable_gen.to_le_bytes());
    }

    /// Serializes Bochs VBE DISPI mode and viewport registers.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(26);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`BochsVbe`] register state from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let out = Self {
            index: r.take_u16()?,
            xres: r.take_u16()?,
            yres: r.take_u16()?,
            bpp: r.take_u16()?,
            enable: r.take_u16()?,
            virt_width: r.take_u16()?,
            virt_height: r.take_u16()?,
            x_offset: r.take_u16()?,
            y_offset: r.take_u16()?,
            enable_gen: r.take_u64()?,
        };
        r.finish()?;
        Ok(out)
    }
}

impl Ps2Controller {
    /// Writes i8042 register state into `out` with zero heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(13);
        out.push(self.last_data);
        out.push(self.pending_ctrl_cmd);
        out.push(self.cfg);
        out.push(u8::from(self.kbd_scanning));
        out.push(self.scancode_set);
        out.push(u8::from(self.mouse_reporting));
        out.push(u8::from(self.mouse_scaling_2_1));
        out.push(self.mouse_resolution);
        out.push(self.mouse_sample_rate);
        out.extend_from_slice(&self.mouse_rate_hist);
        out.push(self.mouse_id);
    }

    /// Serializes i8042 configuration registers while clearing transient key/mouse queues so a
    /// restored clone never inherits stuck keys or buttons.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(13);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`Ps2Controller`] from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let mut ps2 = Self::new();
        ps2.last_data = r.take_u8()?;
        ps2.pending_ctrl_cmd = r.take_u8()?;
        ps2.cfg = r.take_u8()?;
        ps2.kbd_scanning = r.take_bool()?;
        ps2.scancode_set = r.take_u8()?;
        ps2.mouse_reporting = r.take_bool()?;
        ps2.mouse_scaling_2_1 = r.take_bool()?;
        ps2.mouse_resolution = r.take_u8()?;
        ps2.mouse_sample_rate = r.take_u8()?;
        ps2.mouse_rate_hist = r.take_array::<3>()?;
        ps2.mouse_id = r.take_u8()?;
        r.finish()?;
        Ok(ps2)
    }
}

impl FwCfg {
    /// Writes `fw_cfg` selector, cursor offset, and DMA high address into `out` with zero
    /// heap allocations once `out` has capacity.
    #[inline]
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(10);
        out.extend_from_slice(&self.selector.to_le_bytes());
        out.extend_from_slice(&(self.offset as u32).to_le_bytes());
        out.extend_from_slice(&self.dma_addr_hi.to_le_bytes());
    }

    /// Serializes `fw_cfg` selector, cursor offset, and DMA high address.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(10);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores `fw_cfg` selector/offset/DMA state onto an initialized [`FwCfg`].
    pub fn apply_snapshot(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let mut r = BinReader::new(bytes);
        self.selector = r.take_u16()?;
        self.offset = r.take_u32()? as usize;
        self.dma_addr_hi = r.take_u32()?;
        r.finish()
    }
}

#[cfg(test)]
#[path = "tests/win_platform_tests.rs"]
mod tests;
