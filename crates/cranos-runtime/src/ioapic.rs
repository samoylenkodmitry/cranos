//! Intel 82093AA I/O APIC emulation (`0xFEC0_0000`) for ACPI/UEFI & Windows 11 AMD SVM guests.
//!
//! Translates 24 Global System Interrupts (GSIs) through 64-bit redirection table entries into
//! LAPIC interrupt delivery descriptors (vector, destination APIC ID, delivery mode, logical/phys).

use alloc::vec::Vec;

use crate::win_snapshot::bin::BinReader;

pub const IOAPIC_MMIO_BASE: u64 = 0xFEC0_0000;
pub const IOAPIC_MMIO_SIZE: u64 = 0x1000;
pub const IOAPIC_NUM_PINS: usize = 24;
/// Serialized byte length of a [`VirtualIoapic`] snapshot (`4 + 4 + 24*8 + 4`).
pub const SNAPSHOT_BYTES: usize = 4 + 4 + IOAPIC_NUM_PINS * 8 + 4;

const REG_IOAPICID: u32 = 0x00;
const REG_IOAPICVER: u32 = 0x01;
const REG_IOAPICARB: u32 = 0x02;
const REG_REDTBL_BASE: u32 = 0x10;

const REDTBL_MASKED: u64 = 1 << 16;
const REDTBL_TRIGGER_LEVEL: u64 = 1 << 15;
const REDTBL_REMOTE_IRR: u64 = 1 << 14;
const REDTBL_DEST_LOGICAL: u64 = 1 << 11;

/// Interrupt message produced when an unmasked IOAPIC GSI asserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoapicDelivery {
    pub vector: u8,
    pub delivery_mode: u8,
    pub dest_logical: bool,
    pub dest_id: u8,
    pub level_triggered: bool,
}

#[derive(Clone, Debug)]
pub struct VirtualIoapic {
    ioregsel: u32,
    id: u32,
    redtbl: [u64; IOAPIC_NUM_PINS],
    pin_level: u32,
    // Bit `p` is set iff pin `p` is level-triggered and currently holds Remote-IRR.
    remote_irr_mask: u32,
}

impl VirtualIoapic {
    pub const fn new(ioapic_id: u8) -> Self {
        Self {
            ioregsel: 0,
            id: (ioapic_id as u32) << 24,
            // Hardware reset leaves every redirection entry masked (bit 16 = 1).
            redtbl: [REDTBL_MASKED; IOAPIC_NUM_PINS],
            pin_level: 0,
            remote_irr_mask: 0,
        }
    }

    pub fn read32(&self, offset: u64) -> u32 {
        match offset {
            0x00 => self.ioregsel,
            0x10 => self.read_reg(self.ioregsel),
            _ => 0,
        }
    }

    pub fn write32(&mut self, offset: u64, val: u32) -> Option<IoapicDelivery> {
        match offset {
            0x00 => {
                self.ioregsel = val & 0xFF;
                None
            }
            0x10 => self.write_reg(self.ioregsel, val),
            0x40 => {
                // IOAPIC EOI register (version >= 0x20): clears Remote-IRR on matching vector.
                self.eoi((val & 0xFF) as u8);
                None
            }
            _ => None,
        }
    }

    fn read_reg(&self, reg: u32) -> u32 {
        match reg {
            REG_IOAPICID => self.id,
            // Version 0x20 (supports EOI register), Max Redirection Entry = 23 (24 pins).
            REG_IOAPICVER => ((IOAPIC_NUM_PINS as u32 - 1) << 16) | 0x20,
            REG_IOAPICARB => self.id,
            r if r >= REG_REDTBL_BASE && r < REG_REDTBL_BASE + (IOAPIC_NUM_PINS as u32) * 2 => {
                let pin = ((r - REG_REDTBL_BASE) / 2) as usize;
                let entry = self.redtbl[pin];
                if (r & 1) == 0 {
                    entry as u32
                } else {
                    (entry >> 32) as u32
                }
            }
            _ => 0,
        }
    }

    fn write_reg(&mut self, reg: u32, val: u32) -> Option<IoapicDelivery> {
        match reg {
            REG_IOAPICID => {
                self.id = val & 0x0F00_0000;
                None
            }
            r if r >= REG_REDTBL_BASE && r < REG_REDTBL_BASE + (IOAPIC_NUM_PINS as u32) * 2 => {
                let pin = ((r - REG_REDTBL_BASE) / 2) as usize;
                let old = self.redtbl[pin];
                let new = if (r & 1) == 0 {
                    // Preserve RO Remote-IRR (bit 14) and Delivery Status (bit 12).
                    let ro = old & (REDTBL_REMOTE_IRR | (1 << 12));
                    let lo = (u64::from(val) & !(REDTBL_REMOTE_IRR | (1 << 12))) | ro;
                    (old & 0xFFFF_FFFF_0000_0000) | lo
                } else {
                    (old & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32)
                };
                self.redtbl[pin] = new;
                let irr_bit = u32::from(
                    (new & (REDTBL_TRIGGER_LEVEL | REDTBL_REMOTE_IRR))
                        == (REDTBL_TRIGGER_LEVEL | REDTBL_REMOTE_IRR),
                ) << pin;
                self.remote_irr_mask = (self.remote_irr_mask & !(1u32 << pin)) | irr_bit;
                // Unmasking an already-asserted level-triggered pin fires immediately.
                let is_asserted = (self.pin_level & (1u32 << pin)) != 0;
                if is_asserted && (new & REDTBL_TRIGGER_LEVEL) != 0 {
                    self.try_deliver(pin)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Sets the line state of GSI `pin` (`0..24`), returning a delivery message if triggered.
    pub fn set_irq(&mut self, pin: u8, high: bool) -> Option<IoapicDelivery> {
        let idx = usize::from(pin);
        if idx >= IOAPIC_NUM_PINS {
            return None;
        }
        let bit = 1u32 << idx;
        let was_high = (self.pin_level & bit) != 0;
        if high {
            self.pin_level |= bit;
        } else {
            self.pin_level &= !bit;
            return None;
        }
        let entry = self.redtbl[idx];
        let level = (entry & REDTBL_TRIGGER_LEVEL) != 0;
        if !level && was_high {
            // Edge-triggered requires rising edge.
            return None;
        }
        self.try_deliver(idx)
    }

    /// Pulses an edge-triggered GSI (low -> high -> low) and returns its delivery descriptor.
    pub fn pulse_irq(&mut self, pin: u8) -> Option<IoapicDelivery> {
        let _ = self.set_irq(pin, false);
        let d = self.set_irq(pin, true);
        let _ = self.set_irq(pin, false);
        d
    }

    /// Returns `true` when any level-triggered pin currently holds Remote-IRR for `vector`.
    #[inline]
    pub fn needs_eoi(&self, vector: u8) -> bool {
        let mut pending = self.remote_irr_mask;
        while pending != 0 {
            let pin = pending.trailing_zeros() as usize;
            pending &= pending - 1;
            if (self.redtbl[pin] as u8) == vector {
                return true;
            }
        }
        false
    }

    /// Broadcast EOI from a guest LAPIC: clears Remote-IRR on matching level-triggered pins and
    /// re-delivers if the line is still asserted.
    pub fn eoi(&mut self, vector: u8) -> Option<IoapicDelivery> {
        let mut pending = self.remote_irr_mask;
        if pending == 0 {
            return None;
        }
        let mut retrigger = None;
        while pending != 0 {
            let pin = pending.trailing_zeros() as usize;
            pending &= pending - 1;
            let entry = self.redtbl[pin];
            if (entry as u8) == vector {
                self.redtbl[pin] &= !REDTBL_REMOTE_IRR;
                self.remote_irr_mask &= !(1u32 << pin);
                if (self.pin_level & (1u32 << pin)) != 0 && retrigger.is_none() {
                    retrigger = self.try_deliver(pin);
                }
            }
        }
        retrigger
    }

    fn try_deliver(&mut self, pin: usize) -> Option<IoapicDelivery> {
        let entry = self.redtbl[pin];
        if (entry & REDTBL_MASKED) != 0 {
            return None;
        }
        let level = (entry & REDTBL_TRIGGER_LEVEL) != 0;
        if level && (entry & REDTBL_REMOTE_IRR) != 0 {
            return None;
        }
        let vector = (entry & 0xFF) as u8;
        let delivery_mode = ((entry >> 8) & 0x7) as u8;
        if delivery_mode == 0 && vector < 0x10 {
            return None;
        }
        if level {
            self.redtbl[pin] |= REDTBL_REMOTE_IRR;
            self.remote_irr_mask |= 1u32 << pin;
        }
        Some(IoapicDelivery {
            vector,
            delivery_mode,
            dest_logical: (entry & REDTBL_DEST_LOGICAL) != 0,
            dest_id: ((entry >> 56) & 0xFF) as u8,
            level_triggered: level,
        })
    }

    /// Encodes I/O APIC state into a stack-allocated 204-byte array with zero heap allocations.
    pub fn encode_snapshot_array(&self) -> [u8; SNAPSHOT_BYTES] {
        let mut buf = [0u8; SNAPSHOT_BYTES];
        buf[0..4].copy_from_slice(&self.ioregsel.to_le_bytes());
        buf[4..8].copy_from_slice(&self.id.to_le_bytes());
        for (idx, &entry) in self.redtbl.iter().enumerate() {
            let off = 8 + idx * 8;
            buf[off..off + 8].copy_from_slice(&entry.to_le_bytes());
        }
        buf[8 + IOAPIC_NUM_PINS * 8..SNAPSHOT_BYTES].copy_from_slice(&self.pin_level.to_le_bytes());
        buf
    }

    /// Writes I/O APIC snapshot directly into caller-provided `out`, reusing capacity cleanly.
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.encode_snapshot_array());
    }

    /// Serializes I/O APIC selector, ID, 24 redirection entries, and asserted pin levels.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`VirtualIoapic`] from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let ioregsel = r.take_u32()?;
        let id = r.take_u32()?;
        let mut redtbl = [REDTBL_MASKED; IOAPIC_NUM_PINS];
        let mut remote_irr_mask = 0u32;
        for (pin, entry) in redtbl.iter_mut().enumerate() {
            let val = r.take_u64()?;
            *entry = val;
            if (val & (REDTBL_TRIGGER_LEVEL | REDTBL_REMOTE_IRR))
                == (REDTBL_TRIGGER_LEVEL | REDTBL_REMOTE_IRR)
            {
                remote_irr_mask |= 1u32 << pin;
            }
        }
        let pin_level = r.take_u32()?;
        r.finish()?;
        Ok(Self {
            ioregsel,
            id,
            redtbl,
            pin_level,
            remote_irr_mask,
        })
    }
}

impl Default for VirtualIoapic {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
#[path = "tests/ioapic_tests.rs"]
mod tests;
