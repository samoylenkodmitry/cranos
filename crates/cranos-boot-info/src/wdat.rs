//! ACPI Hardware Watchdog Action Table (`WDAT` v1.0) parser and register interpreter shared by
//! `cranos-boot` and `cranos-kernel`.
//!
//! Pure `#![no_std]`, zero-heap, zero-`unsafe` implementation matching the Microsoft / ACPI WDAT
//! v1.0 specification and Linux `wdat_wdt` instruction semantics. Supports System Memory (MMIO)
//! and System I/O (x86 ports) generic address spaces at 8-, 16-, and 32-bit widths, enabling
//! hardware-backed boot and trial recovery watchdogs on modern AMD and Intel UEFI platforms.

use crate::watchdog::{MAX_ESP_WATCHDOG_SECS, WatchdogError};

/// ACPI WDAT table signature (`"WDAT"`).
pub const WDAT_SIGNATURE: [u8; 4] = *b"WDAT";
/// Fixed byte length of `struct acpi_table_wdat` (36-byte SDT header + 32-byte WDAT header).
pub const WDAT_HEADER_SIZE: usize = 68;
/// Spec-defined value of `header_length` (bytes 36..68 inclusive).
pub const WDAT_SPEC_HEADER_LEN: u32 = 32;
/// Fixed byte length of each `struct acpi_wdat_entry`.
pub const WDAT_ENTRY_SIZE: usize = 24;
/// Maximum WDAT instruction entries stored inline without heap allocation.
pub const WDAT_MAX_ENTRIES: usize = 64;
/// Maximum distinct 4 KiB physical MMIO pages referenced by a single WDAT table.
pub const WDAT_MAX_MMIO_PAGES: usize = 16;

/// WDAT header flag: hardware watchdog is enabled and usable by the OS.
pub const WDAT_FLAG_ENABLED: u8 = 0x01;
/// WDAT header flag: hardware watchdog automatically stops counting in system sleep states.
pub const WDAT_FLAG_STOPPED_IN_SLEEP: u8 = 0x80;

/// ACPI Generic Address Structure space ID: System Memory (MMIO).
pub const GAS_SPACE_SYSTEM_MEMORY: u8 = 0x00;
/// ACPI Generic Address Structure space ID: System I/O (x86 I/O ports).
pub const GAS_SPACE_SYSTEM_IO: u8 = 0x01;

/// WDAT action: reset (pet / reload) the watchdog countdown timer.
pub const ACTION_RESET: u8 = 0x01;
/// WDAT action: read current countdown value in ticks.
pub const ACTION_GET_CURRENT_COUNTDOWN: u8 = 0x04;
/// WDAT action: read configured countdown period in ticks.
pub const ACTION_GET_COUNTDOWN: u8 = 0x05;
/// WDAT action: set countdown period in ticks.
pub const ACTION_SET_COUNTDOWN: u8 = 0x06;
/// WDAT action: read whether watchdog is running (`1` = running).
pub const ACTION_GET_RUNNING_STATE: u8 = 0x08;
/// WDAT action: start watchdog countdown.
pub const ACTION_SET_RUNNING_STATE: u8 = 0x09;
/// WDAT action: read whether watchdog is stopped (`1` = stopped).
pub const ACTION_GET_STOPPED_STATE: u8 = 0x0A;
/// WDAT action: stop watchdog countdown.
pub const ACTION_SET_STOPPED_STATE: u8 = 0x0B;
/// WDAT action: read whether watchdog timeout reboots the platform (`1` = reboot).
pub const ACTION_GET_REBOOT: u8 = 0x10;
/// WDAT action: configure watchdog timeout to reboot the platform.
pub const ACTION_SET_REBOOT: u8 = 0x11;
/// WDAT action: read whether watchdog timeout shuts down the platform (`1` = shutdown).
pub const ACTION_GET_SHUTDOWN: u8 = 0x12;
/// WDAT action: configure watchdog timeout to shut down the platform.
pub const ACTION_SET_SHUTDOWN: u8 = 0x13;
/// WDAT action: read whether the previous boot ended via watchdog expiry (`1` = fired).
pub const ACTION_GET_STATUS: u8 = 0x20;
/// WDAT action: clear sticky watchdog expiry status latch.
pub const ACTION_SET_STATUS: u8 = 0x21;

/// WDAT instruction: read register field and compare to `entry.value` (`1` if equal, `0` otherwise).
pub const INST_READ_VALUE: u8 = 0x00;
/// WDAT instruction: read register field as countdown tick value.
pub const INST_READ_COUNTDOWN: u8 = 0x01;
/// WDAT instruction: write `entry.value` to register field.
pub const INST_WRITE_VALUE: u8 = 0x02;
/// WDAT instruction: write caller-supplied countdown value to register field.
pub const INST_WRITE_COUNTDOWN: u8 = 0x03;
/// WDAT instruction modifier: read-modify-write preserving bits outside `mask << bit_offset`.
pub const INST_PRESERVE_REGISTER: u8 = 0x80;

const MAX_CANONICAL_MMIO_END: u64 = 0x0000_8000_0000_0000;

/// Supported ACPI Generic Address Structure register spaces for WDAT instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WdatSpace {
    SystemMemory,
    SystemIo,
}

/// Supported register access width for WDAT instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WdatAccessWidth {
    Bits8,
    Bits16,
    Bits32,
}

impl WdatAccessWidth {
    /// Width of a single register transfer in bytes (`1`, `2`, or `4`).
    #[inline]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Bits8 => 1,
            Self::Bits16 => 2,
            Self::Bits32 => 4,
        }
    }

    /// Width of a single register transfer in bits (`8`, `16`, or `32`).
    #[inline]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bits8 => 8,
            Self::Bits16 => 16,
            Self::Bits32 => 32,
        }
    }
}

/// Validated single instruction entry parsed from an ACPI `WDAT` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdatEntry {
    pub action: u8,
    pub instruction: u8,
    pub space: WdatSpace,
    pub width: WdatAccessWidth,
    pub bit_offset: u8,
    pub address: u64,
    pub value: u32,
    pub mask: u32,
}

impl WdatEntry {
    const EMPTY: Self = Self {
        action: 0,
        instruction: 0,
        space: WdatSpace::SystemMemory,
        width: WdatAccessWidth::Bits32,
        bit_offset: 0,
        address: 0,
        value: 0,
        mask: 0,
    };
}

/// Validated ACPI `WDAT` v1.0 hardware watchdog descriptor stored inline with zero heap usage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdatTable {
    pub pci_segment: u16,
    pub pci_bus: u8,
    pub pci_device: u8,
    pub pci_function: u8,
    pub timer_period_ms: u32,
    pub max_count: u32,
    pub min_count: u32,
    pub flags: u8,
    entries: [WdatEntry; WDAT_MAX_ENTRIES],
    entry_count: usize,
}

/// Snapshot of an ACPI `WDAT` watchdog's live hardware state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdatProbe {
    pub armed: bool,
    pub reboot_enabled: bool,
    pub fired_prev: bool,
    pub current_countdown: Option<u32>,
}

/// Verified result of arming an ACPI `WDAT` hardware watchdog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdatArmInfo {
    pub countdown_ticks: u32,
    pub actual_timeout_secs: u32,
    pub fired_prev: bool,
}

/// Low-level register I/O for executing ACPI `WDAT` instructions against MMIO or x86 I/O ports.
pub trait WdatIo {
    fn read_mem8(&mut self, addr: u64) -> u8;
    fn write_mem8(&mut self, addr: u64, val: u8);
    fn read_mem16(&mut self, addr: u64) -> u16;
    fn write_mem16(&mut self, addr: u64, val: u16);
    fn read_mem32(&mut self, addr: u64) -> u32;
    fn write_mem32(&mut self, addr: u64, val: u32);
    fn read_io8(&mut self, port: u16) -> u8;
    fn write_io8(&mut self, port: u16, val: u8);
    fn read_io16(&mut self, port: u16) -> u16;
    fn write_io16(&mut self, port: u16, val: u16);
    fn read_io32(&mut self, port: u16) -> u32;
    fn write_io32(&mut self, port: u16, val: u32);
}

#[inline]
fn read_le_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_le_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn push_unique_page(pages: &mut [u64; WDAT_MAX_MMIO_PAGES], count: &mut usize, page: u64) -> bool {
    let mut i = 0;
    while i < *count {
        if pages[i] == page {
            return true;
        }
        i += 1;
    }
    if *count >= WDAT_MAX_MMIO_PAGES {
        return false;
    }
    pages[*count] = page;
    *count += 1;
    true
}

impl WdatTable {
    /// Parses and validates a raw firmware ACPI `WDAT` table byte slice fail-closed.
    ///
    /// Verifies the `"WDAT"` signature, ACPI byte checksum, `WDAT_FLAG_ENABLED`, positive timer
    /// period, valid countdown range, GAS bounds for every instruction, MMIO page budget, and
    /// presence of the four mandatory actions (`RESET`, `SET_COUNTDOWN`, `SET_RUNNING_STATE`,
    /// `SET_STOPPED_STATE`).
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < WDAT_HEADER_SIZE {
            return None;
        }
        if bytes[0..4] != WDAT_SIGNATURE {
            return None;
        }
        let total_len = read_le_u32(bytes, 4) as usize;
        if total_len < WDAT_HEADER_SIZE || total_len > bytes.len() {
            return None;
        }
        let mut checksum = 0u8;
        for &b in &bytes[..total_len] {
            checksum = checksum.wrapping_add(b);
        }
        if checksum != 0 {
            return None;
        }

        let header_length = read_le_u32(bytes, 36);
        if header_length != WDAT_SPEC_HEADER_LEN && header_length != (WDAT_HEADER_SIZE as u32) {
            return None;
        }
        let pci_segment = read_le_u16(bytes, 40);
        let pci_bus = bytes[42];
        let pci_device = bytes[43];
        let pci_function = bytes[44];
        let timer_period_ms = read_le_u32(bytes, 48);
        let max_count = read_le_u32(bytes, 52);
        let min_count = read_le_u32(bytes, 56);
        let flags = bytes[60];
        let entry_count = read_le_u32(bytes, 64) as usize;

        if (flags & WDAT_FLAG_ENABLED) == 0 {
            return None;
        }
        if timer_period_ms == 0 || max_count == 0 || min_count > max_count {
            return None;
        }
        if entry_count == 0 || entry_count > WDAT_MAX_ENTRIES {
            return None;
        }
        let entries_bytes = entry_count.checked_mul(WDAT_ENTRY_SIZE)?;
        let entries_end = WDAT_HEADER_SIZE.checked_add(entries_bytes)?;
        if entries_end > total_len {
            return None;
        }

        let mut entries = [WdatEntry::EMPTY; WDAT_MAX_ENTRIES];
        let mut mmio_pages = [0u64; WDAT_MAX_MMIO_PAGES];
        let mut mmio_page_count = 0usize;
        let mut has_reset = false;
        let mut has_set_countdown = false;
        let mut has_set_running = false;
        let mut has_set_stopped = false;

        for (idx, slot) in entries.iter_mut().take(entry_count).enumerate() {
            let off = WDAT_HEADER_SIZE + idx * WDAT_ENTRY_SIZE;
            let action = bytes[off];
            let instruction = bytes[off + 1];
            let op = instruction & !INST_PRESERVE_REGISTER;
            if op > INST_WRITE_COUNTDOWN {
                return None;
            }
            let space_id = bytes[off + 4];
            let bit_width = bytes[off + 5];
            let bit_offset = bytes[off + 6];
            let access_width = bytes[off + 7];
            let address = read_le_u64(bytes, off + 8);
            let value = read_le_u32(bytes, off + 16);
            let mask = read_le_u32(bytes, off + 20);

            let space = match space_id {
                GAS_SPACE_SYSTEM_MEMORY => WdatSpace::SystemMemory,
                GAS_SPACE_SYSTEM_IO => WdatSpace::SystemIo,
                _ => return None,
            };
            let width = match access_width {
                1 => WdatAccessWidth::Bits8,
                2 => WdatAccessWidth::Bits16,
                3 => WdatAccessWidth::Bits32,
                0 => match bit_width {
                    1..=8 => WdatAccessWidth::Bits8,
                    9..=16 => WdatAccessWidth::Bits16,
                    17..=32 => WdatAccessWidth::Bits32,
                    _ => return None,
                },
                _ => return None,
            };
            if bit_offset >= width.bits() {
                return None;
            }
            let end = address.checked_add(width.bytes())?;
            match space {
                WdatSpace::SystemMemory => {
                    if address < 0x1000 || end > MAX_CANONICAL_MMIO_END {
                        return None;
                    }
                    let first_page = address & !0xFFF;
                    let last_page = (end - 1) & !0xFFF;
                    if !push_unique_page(&mut mmio_pages, &mut mmio_page_count, first_page) {
                        return None;
                    }
                    if last_page != first_page
                        && !push_unique_page(&mut mmio_pages, &mut mmio_page_count, last_page)
                    {
                        return None;
                    }
                }
                WdatSpace::SystemIo => {
                    if end > 0x1_0000 {
                        return None;
                    }
                }
            }

            match action {
                ACTION_RESET => has_reset = true,
                ACTION_SET_COUNTDOWN => has_set_countdown = true,
                ACTION_SET_RUNNING_STATE => has_set_running = true,
                ACTION_SET_STOPPED_STATE => has_set_stopped = true,
                _ => {}
            }

            *slot = WdatEntry {
                action,
                instruction,
                space,
                width,
                bit_offset,
                address,
                value,
                mask,
            };
        }

        if !(has_reset && has_set_countdown && has_set_running && has_set_stopped) {
            return None;
        }

        Some(Self {
            pci_segment,
            pci_bus,
            pci_device,
            pci_function,
            timer_period_ms,
            max_count,
            min_count,
            flags,
            entries,
            entry_count,
        })
    }

    /// Returns the slice of validated WDAT instruction entries in firmware order.
    #[inline]
    pub fn entries(&self) -> &[WdatEntry] {
        &self.entries[..self.entry_count]
    }

    /// Returns `true` if the table declares at least one instruction for `action`.
    #[inline]
    pub fn has_action(&self, action: u8) -> bool {
        self.entries().iter().any(|e| e.action == action)
    }

    /// Returns `true` if the firmware advertises that this watchdog stops during system sleep.
    #[inline]
    pub const fn stopped_in_sleep(&self) -> bool {
        (self.flags & WDAT_FLAG_STOPPED_IN_SLEEP) != 0
    }

    /// Returns the segment-0 PCI `(bus, device, function)` when the WDAT header binds a PCI device,
    /// or `None` for non-PCI platform MMIO/I/O watchdogs (encoded as `0xFF` in the ACPI table).
    #[inline]
    pub const fn pci_bdf(&self) -> Option<(u8, u8, u8)> {
        if self.pci_segment == 0
            && self.pci_bus != 0xFF
            && self.pci_device < 32
            && self.pci_function < 8
        {
            Some((self.pci_bus, self.pci_device, self.pci_function))
        } else {
            None
        }
    }

    /// Converts a requested timeout in seconds into clamped WDAT countdown ticks and the resulting
    /// effective hardware timeout in seconds.
    pub const fn countdown_for_secs(&self, timeout_secs: u32) -> (u32, u32) {
        let secs = if timeout_secs < 1 {
            1
        } else if timeout_secs > MAX_ESP_WATCHDOG_SECS {
            MAX_ESP_WATCHDOG_SECS
        } else {
            timeout_secs
        };
        let period = self.timer_period_ms as u64;
        let requested_ms = (secs as u64) * 1000;
        let raw_ticks = requested_ms.div_ceil(period);
        let min_ticks = if self.min_count < 1 {
            1
        } else {
            self.min_count
        };
        let clamped = if raw_ticks < (min_ticks as u64) {
            min_ticks
        } else if raw_ticks > (self.max_count as u64) {
            self.max_count
        } else {
            raw_ticks as u32
        };
        let actual_ms = (clamped as u64).saturating_mul(period);
        let actual_secs_u64 = actual_ms.div_ceil(1000);
        let actual_secs = if actual_secs_u64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            actual_secs_u64 as u32
        };
        (clamped, actual_secs)
    }

    /// Collects deduplicated 4 KiB-aligned physical page bases for every `SystemMemory` entry.
    pub fn collect_mmio_pages(&self) -> ([u64; WDAT_MAX_MMIO_PAGES], usize) {
        let mut pages = [0u64; WDAT_MAX_MMIO_PAGES];
        let mut count = 0usize;
        for e in self.entries() {
            if e.space != WdatSpace::SystemMemory {
                continue;
            }
            let first_page = e.address & !0xFFF;
            let last_page = (e.address + e.width.bytes() - 1) & !0xFFF;
            let _ = push_unique_page(&mut pages, &mut count, first_page);
            if last_page != first_page {
                let _ = push_unique_page(&mut pages, &mut count, last_page);
            }
        }
        (pages, count)
    }
}

fn read_reg<I: WdatIo>(io: &mut I, entry: &WdatEntry) -> u32 {
    match (entry.space, entry.width) {
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits8) => u32::from(io.read_mem8(entry.address)),
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits16) => {
            u32::from(io.read_mem16(entry.address))
        }
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits32) => io.read_mem32(entry.address),
        (WdatSpace::SystemIo, WdatAccessWidth::Bits8) => {
            u32::from(io.read_io8(entry.address as u16))
        }
        (WdatSpace::SystemIo, WdatAccessWidth::Bits16) => {
            u32::from(io.read_io16(entry.address as u16))
        }
        (WdatSpace::SystemIo, WdatAccessWidth::Bits32) => io.read_io32(entry.address as u16),
    }
}

fn write_reg<I: WdatIo>(io: &mut I, entry: &WdatEntry, val: u32) {
    match (entry.space, entry.width) {
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits8) => {
            io.write_mem8(entry.address, val as u8)
        }
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits16) => {
            io.write_mem16(entry.address, val as u16)
        }
        (WdatSpace::SystemMemory, WdatAccessWidth::Bits32) => io.write_mem32(entry.address, val),
        (WdatSpace::SystemIo, WdatAccessWidth::Bits8) => {
            io.write_io8(entry.address as u16, val as u8)
        }
        (WdatSpace::SystemIo, WdatAccessWidth::Bits16) => {
            io.write_io16(entry.address as u16, val as u16)
        }
        (WdatSpace::SystemIo, WdatAccessWidth::Bits32) => io.write_io32(entry.address as u16, val),
    }
}

/// Executes every instruction matching `action` in table order. Returns `Some(result)` if at least
/// one instruction executed, or `None` if `action` is absent from `table`.
pub fn run_wdat_action<I: WdatIo>(
    table: &WdatTable,
    io: &mut I,
    action: u8,
    param: u32,
) -> Option<u32> {
    let mut ran = false;
    let mut value = param;
    for entry in table.entries() {
        if entry.action != action {
            continue;
        }
        ran = true;
        let preserve = (entry.instruction & INST_PRESERVE_REGISTER) != 0;
        let op = entry.instruction & !INST_PRESERVE_REGISTER;
        let shift = u32::from(entry.bit_offset);
        match op {
            INST_READ_VALUE => {
                let x = (read_reg(io, entry) >> shift) & entry.mask;
                value = u32::from(x == entry.value);
            }
            INST_READ_COUNTDOWN => {
                value = (read_reg(io, entry) >> shift) & entry.mask;
            }
            INST_WRITE_VALUE => {
                let mut x = (entry.value & entry.mask).wrapping_shl(shift);
                if preserve {
                    let y = read_reg(io, entry) & !(entry.mask.wrapping_shl(shift));
                    x |= y;
                }
                write_reg(io, entry, x);
            }
            INST_WRITE_COUNTDOWN => {
                let mut x = (value & entry.mask).wrapping_shl(shift);
                if preserve {
                    let y = read_reg(io, entry) & !(entry.mask.wrapping_shl(shift));
                    x |= y;
                }
                write_reg(io, entry, x);
            }
            _ => {}
        }
    }
    if ran { Some(value) } else { None }
}

/// Probes current ACPI `WDAT` watchdog state without mutating registers or clearing `fired_prev`.
pub fn probe_wdat<I: WdatIo>(table: &WdatTable, io: &mut I) -> Result<WdatProbe, WatchdogError> {
    let armed = if let Some(running) = run_wdat_action(table, io, ACTION_GET_RUNNING_STATE, 0) {
        running != 0
    } else if let Some(stopped) = run_wdat_action(table, io, ACTION_GET_STOPPED_STATE, 0) {
        stopped == 0
    } else {
        false
    };
    let reboot_enabled = if let Some(reboot) = run_wdat_action(table, io, ACTION_GET_REBOOT, 0) {
        reboot != 0
    } else if let Some(shutdown) = run_wdat_action(table, io, ACTION_GET_SHUTDOWN, 0) {
        shutdown == 0
    } else {
        true
    };
    let fired_prev = run_wdat_action(table, io, ACTION_GET_STATUS, 0).is_some_and(|v| v != 0);
    let current_countdown = run_wdat_action(table, io, ACTION_GET_CURRENT_COUNTDOWN, 0);
    Ok(WdatProbe {
        armed,
        reboot_enabled,
        fired_prev,
        current_countdown,
    })
}

/// Arms the ACPI `WDAT` hardware watchdog for `timeout_secs` in platform-reset mode and verifies
/// the running state when the firmware exposes `GET_RUNNING_STATE`.
pub fn arm_wdat<I: WdatIo>(
    table: &WdatTable,
    io: &mut I,
    timeout_secs: u32,
) -> Result<WdatArmInfo, WatchdogError> {
    let fired_prev = run_wdat_action(table, io, ACTION_GET_STATUS, 0).is_some_and(|v| v != 0);
    let _ = run_wdat_action(table, io, ACTION_SET_STOPPED_STATE, 0);
    let _ = run_wdat_action(table, io, ACTION_SET_REBOOT, 0);

    let (countdown_ticks, actual_timeout_secs) = table.countdown_for_secs(timeout_secs);
    let _ = run_wdat_action(table, io, ACTION_SET_COUNTDOWN, countdown_ticks);
    let _ = run_wdat_action(table, io, ACTION_RESET, 0);
    let _ = run_wdat_action(table, io, ACTION_SET_RUNNING_STATE, 0);

    if let Some(running) = run_wdat_action(table, io, ACTION_GET_RUNNING_STATE, 0)
        && running == 0
    {
        return Err(WatchdogError::EnableVerifyFailed);
    }
    let _ = run_wdat_action(table, io, ACTION_RESET, 0);

    Ok(WdatArmInfo {
        countdown_ticks,
        actual_timeout_secs,
        fired_prev,
    })
}

/// Reloads (pets) the ACPI `WDAT` watchdog countdown, optionally clearing the sticky status latch.
#[inline]
pub fn pet_wdat<I: WdatIo>(table: &WdatTable, io: &mut I, clear_fired_flag: bool) {
    if clear_fired_flag {
        let _ = run_wdat_action(table, io, ACTION_SET_STATUS, 0);
    }
    let _ = run_wdat_action(table, io, ACTION_RESET, 0);
}

/// Clears the sticky previous-timeout status latch without starting or reloading the countdown.
#[inline]
pub fn clear_wdat_status<I: WdatIo>(table: &WdatTable, io: &mut I) {
    let _ = run_wdat_action(table, io, ACTION_SET_STATUS, 0);
}

/// Stops (disarms) the ACPI `WDAT` watchdog cleanly and verifies stopped state when readable.
pub fn disarm_wdat<I: WdatIo>(table: &WdatTable, io: &mut I) -> Result<(), WatchdogError> {
    let _ = run_wdat_action(table, io, ACTION_SET_STOPPED_STATE, 0);
    if let Some(stopped) = run_wdat_action(table, io, ACTION_GET_STOPPED_STATE, 0) {
        if stopped == 0 {
            return Err(WatchdogError::EnableVerifyFailed);
        }
    } else if let Some(running) = run_wdat_action(table, io, ACTION_GET_RUNNING_STATE, 0)
        && running != 0
    {
        return Err(WatchdogError::EnableVerifyFailed);
    }
    Ok(())
}
