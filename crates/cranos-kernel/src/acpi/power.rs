use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use cranos_x86::acpi::{
    ACPI_MODE, FadtResetReg, MAX_AUDIT_TABLE_LEN, PowerPorts, SleepType, WAKE_STATUS, find_s5,
    parse_fadt_reset_reg, power_ports as parse_power_ports, sleep_writes,
};

use super::tables::{code_tables, find_sdt, find_table_bytes, read_verified_sdt_phys, rsdp_phys};
use crate::kprintln;
use crate::pci::{inw, outw};
use crate::serial::outb;

static FADT_RESET_SPACE: AtomicU8 = AtomicU8::new(0xFF);
static FADT_RESET_VALUE: AtomicU8 = AtomicU8::new(0);
static FADT_RESET_ADDR: AtomicU64 = AtomicU64::new(0);

pub(super) fn cache_fadt_reset(rsdp_addr: u64) {
    if let Some(reg) = parse_fadt_reset(rsdp_addr) {
        FADT_RESET_ADDR.store(reg.addr, Ordering::Relaxed);
        FADT_RESET_VALUE.store(reg.value, Ordering::Relaxed);
        FADT_RESET_SPACE.store(reg.space, Ordering::Release);
        kprintln!(
            "[acpi] FADT RESET_REG space={} addr={:#x} val={:#x}",
            reg.space,
            reg.addr,
            reg.value
        );
    }
}

fn parse_fadt_reset(rsdp_addr: u64) -> Option<FadtResetReg> {
    let facp = find_sdt(rsdp_addr, b"FACP")?;
    let (_, slice) = read_verified_sdt_phys(facp, MAX_AUDIT_TABLE_LEN)?;
    parse_fadt_reset_reg(slice)
}

/// Returns the port of the ACPI timer.
pub fn timer_port() -> Option<u16> {
    let facp = find_sdt(rsdp_phys(), b"FACP")?;
    let (_, table) = read_verified_sdt_phys(facp, MAX_AUDIT_TABLE_LEN)?;
    cranos_runtime::clock_rate::timer_port(table)
}

/// Returns a short diagnostic description of the cached FADT reset register when present.
pub fn fadt_reset_info() -> Option<(u8, u64, u8)> {
    let space = FADT_RESET_SPACE.load(Ordering::Acquire);
    if space == 0xFF {
        return None;
    }
    Some((
        space,
        FADT_RESET_ADDR.load(Ordering::Relaxed),
        FADT_RESET_VALUE.load(Ordering::Relaxed),
    ))
}

/// Writes `RESET_VALUE` to ACPI FADT `RESET_REG` once if advertised. Returns `true` when issued.
pub fn try_fadt_reset() -> bool {
    let Some((space, addr, value)) = fadt_reset_info() else {
        return false;
    };
    let reg = FadtResetReg { space, addr, value };
    unsafe {
        match reg.space {
            0 => (reg.addr as *mut u8).write_volatile(reg.value),
            1 => outb(reg.addr as u16, reg.value),
            2 => {
                let (dev, func, offset) = reg.decode_pci_bus0();
                let shift = ((offset & 3) as u32) * 8;
                let cur = crate::pci::pci_read32(0, dev, func, offset & 0xFC);
                let next = (cur & !(0xFFu32 << shift)) | ((reg.value as u32) << shift);
                crate::pci::pci_write32(0, dev, func, offset & 0xFC, next);
            }
            _ => return false,
        }
    }
    true
}

/// What the firmware tells about power off.
#[derive(Clone, Copy)]
pub struct PowerOff {
    ports: PowerPorts,
    sleep: SleepType,
}

/// The power registers of this computer.
pub fn power_ports() -> Option<PowerPorts> {
    parse_power_ports(&find_table_bytes(b"FACP")?)
}

/// The firmware leaves the power events to CranOS from now on. Returns false when it refuses.
pub fn enter_acpi_mode(ports: PowerPorts) -> bool {
    let is_on = || unsafe { inw(ports.control_a) } & ACPI_MODE != 0;
    if is_on() {
        return true;
    }
    let Some((port, value)) = ports.enable else {
        return false;
    };
    unsafe { outb(port, value) };
    for _ in 0..3000 {
        if is_on() {
            return true;
        }
        crate::cpu::busy_wait_us(1000);
    }
    false
}

/// Returns `None` when CranOS cannot turn this computer off.
pub fn power_off_plan() -> Option<PowerOff> {
    let ports = power_ports()?;
    match find_s5(code_tables().iter().map(Vec::as_slice)) {
        Ok(sleep) => Some(PowerOff { ports, sleep }),
        Err(why) => {
            kprintln!("[acpi] no power off: {why:?}");
            None
        }
    }
}

/// Turns the computer off. Returns when the computer does not react. No device may work any more.
pub fn power_off(plan: PowerOff) {
    let PowerOff { ports, sleep } = plan;
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
        enter_acpi_mode(ports);
        for status in [ports.status_a, ports.status_b].into_iter().flatten() {
            outw(status, WAKE_STATUS);
        }
        let blocks = [(Some(ports.control_a), sleep.a), (ports.control_b, sleep.b)];
        for step in 0..2 {
            for (port, kind) in blocks {
                if let Some(port) = port {
                    outw(port, sleep_writes(inw(port), kind)[step]);
                }
            }
        }
    }
    crate::cpu::busy_wait_us(3_000_000);
}
