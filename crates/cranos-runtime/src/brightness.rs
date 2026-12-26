//! The brightness of a laptop display behind an NVIDIA GPU.
//!
//! The GPU has a mailbox in a vendor capability of its PCI registers. `_BCM` and `_BQC` in the
//! firmware use it. This module does the same steps with the names from the ACPI tables, so it writes
//! only what these methods write. A wrong device does not pass [`Mailbox::is_at`].

use crate::acpi_fields::{Name, Register, Space, visit_block_fields};

/// The PCI registers of one device. The firmware reads and writes single bytes, the lowest one first.
pub trait Registers {
    fn read(&mut self, offset: u8) -> u8;
    fn write(&mut self, offset: u8, value: u8);
}

#[inline]
fn read32(registers: &mut impl Registers, offset: u8) -> u32 {
    u32::from_le_bytes([
        registers.read(offset),
        registers.read(offset + 1),
        registers.read(offset + 2),
        registers.read(offset + 3),
    ])
}

#[inline]
fn write32(registers: &mut impl Registers, offset: u8, value: u32) {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    registers.write(offset, b0);
    registers.write(offset + 1, b1);
    registers.write(offset + 2, b2);
    registers.write(offset + 3, b3);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mailbox {
    capability: u8,
    kind: u8,
    command: u8,
    input: u8,
    output: u8,
    owner: u8,
}

impl Mailbox {
    pub fn find<'a>(tables: impl IntoIterator<Item = &'a [u8]>) -> Option<Self> {
        const NAMES: [&Name; 6] = [b"PBCI", b"PBCC", b"PBCN", b"PBDI", b"PBDO", b"PBMX"];
        let mut regs: [Option<Register>; 6] = [None; 6];
        let region = visit_block_fields(tables, &NAMES, |name, register| {
            for (idx, wanted) in NAMES.iter().enumerate() {
                if name == **wanted && regs[idx].is_none() {
                    regs[idx] = Some(register);
                }
            }
        })?;
        if region.space != Space::PciConfig {
            return None;
        }
        let at = |reg: Option<Register>, bits: usize| {
            let register = reg.filter(|r| r.bits == bits && r.bit % 8 == 0)?;
            let start = region.start.checked_add(register.bit as u64 / 8)?;
            // The bridge forwards only the first 256 bytes in the same way everywhere.
            (start + bits as u64 / 8 <= 0x100).then_some(start as u8)
        };
        Some(Self {
            capability: at(regs[0], 8)?,
            kind: at(regs[1], 8)?,
            command: at(regs[2], 32)?,
            input: at(regs[3], 32)?,
            output: at(regs[4], 32)?,
            owner: at(regs[5], 32)?,
        })
    }

    /// True for the device that has this mailbox. It only reads.
    pub fn is_at(&self, registers: &mut impl Registers) -> bool {
        const VENDOR_CAPABILITY: u8 = 0x09;
        const HAS_LIST: u8 = 0x10;
        const FIRST: u8 = 0x34;
        if registers.read(0x06) & HAS_LIST == 0 || registers.read(self.kind) != 1 {
            return false;
        }
        let mut at = registers.read(FIRST) & !3;
        // A broken list can be a circle.
        for _ in 0..48 {
            if at < 0x40 {
                return false;
            }
            if at == self.capability {
                return registers.read(at) == VENDOR_CAPABILITY;
            }
            at = registers.read(at + 1) & !3;
        }
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Get,
    Set,
}

/// One order to the mailbox. The desktop calls [`Work::poll`] in its loop and does not wait.
#[derive(Debug)]
pub struct Work {
    mailbox: Mailbox,
    order: Order,
    tries: u16,
}

/// The firmware waits so long between two looks at the answer.
pub const PAUSE_NS: u64 = 100_000;
const TRIES: u16 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// The brightness in percent, or `None` for a number of unknown meaning.
    Is(Option<u8>),
    Done,
    /// The GPU did not answer.
    Silent,
}

impl Work {
    pub fn get(mailbox: Mailbox, registers: &mut impl Registers) -> Self {
        Self::start(mailbox, registers, Order::Get)
    }

    pub fn set(mailbox: Mailbox, registers: &mut impl Registers, percent: u8) -> Self {
        write32(
            registers,
            mailbox.input,
            (u32::from(percent.min(100)) * 10) << 8,
        );
        Self::start(mailbox, registers, Order::Set)
    }

    fn start(mailbox: Mailbox, registers: &mut impl Registers, order: Order) -> Self {
        write32(registers, mailbox.owner, 1);
        let work = Self {
            mailbox,
            order,
            tries: 0,
        };
        work.ask(registers);
        work
    }

    fn ask(&self, registers: &mut impl Registers) {
        let command = match self.order {
            Order::Get => 0xC510_0000,
            Order::Set => 0x8610_0000,
        };
        write32(registers, self.mailbox.command, command);
    }

    /// Call it at least [`PAUSE_NS`] after the last call.
    pub fn poll(&mut self, registers: &mut impl Registers) -> Option<Answer> {
        self.tries += 1;
        let answered = registers.read(self.mailbox.command) == 1;
        if !answered && self.tries < TRIES {
            self.ask(registers);
            return None;
        }
        write32(registers, self.mailbox.command, 0);
        write32(registers, self.mailbox.owner, 0);
        Some(match self.order {
            _ if !answered => Answer::Silent,
            Order::Get => Answer::Is(percent(read32(registers, self.mailbox.output))),
            Order::Set => Answer::Done,
        })
    }
}

// `_BCM` writes tenths of a percent above the lowest byte. `_BQC` hands the number out as it is.
#[inline]
fn percent(value: u32) -> Option<u8> {
    match value {
        0..=100 => Some(value as u8),
        _ => Some(value >> 8)
            .filter(|tenths| *tenths <= 1000)
            .map(|tenths| (tenths / 10) as u8),
    }
}

/// The lowest brightness for a person. The display is black at zero.
pub const LOWEST: u8 = 5;

/// The next value for a brightness key. The steps are small in the dark.
#[inline]
pub fn step(percent: u8, up: bool) -> u8 {
    let size = if percent < 20 || percent == 20 && !up {
        5
    } else {
        10
    };
    if up {
        (percent / size * size + size).min(100)
    } else {
        percent.div_ceil(size).saturating_sub(1).max(1) * size
    }
    .max(LOWEST)
}
