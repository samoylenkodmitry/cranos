use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::session_end::Goal;

use crate::kprintln;
use crate::serial::{inb, outb};

use super::clock::busy_wait_us;

static REBOOTING: AtomicBool = AtomicBool::new(false);

const OFF_BY_HAND: &str = "Everything is saved.\nHold the power button to turn the computer off.";

/// Restarts after a fault, or for a caller that does not wait for programs. It ejects the volumes,
/// stops all devices and resets the computer.
pub fn reboot() -> ! {
    // Guard against re-entrancy if a fault triggers reboot mid-teardown.
    if !REBOOTING.swap(true, Ordering::AcqRel) {
        crate::storage_bridge::unmount_before_restart();
        save_settings();
        stop_devices();
    }
    reset()
}

/// Restarts the computer or turns it off after [`crate::session_end`] has ended the session.
pub fn finish(goal: Goal) -> ! {
    let plan = match goal {
        Goal::Restart { entry: Some(id) } => {
            match crate::forensics::set_uefi_boot_next(id) {
                Ok(()) => kprintln!("[reboot] UEFI BootNext={id:04X} programmed"),
                Err(why) => kprintln!("[reboot] UEFI BootNext={id:04X} skipped ({why})"),
            }
            None
        }
        Goal::Restart { entry: None } | Goal::Quit => None,
        Goal::PowerOff => crate::acpi::power_off_plan(),
    };
    save_settings();
    let by_hand = goal == Goal::PowerOff && plan.is_none();
    if by_hand {
        crate::fb::diag_panic_banner(OFF_BY_HAND);
    }
    if !REBOOTING.swap(true, Ordering::AcqRel) {
        stop_devices();
    }
    if goal != Goal::PowerOff {
        reset()
    }
    if let Some(plan) = plan {
        kprintln!("[reboot] power off");
        crate::acpi::power_off(plan);
        crate::fb::diag_panic_banner(OFF_BY_HAND);
    }
    kprintln!("[reboot] {OFF_BY_HAND}");
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

fn save_settings() {
    if !crate::vr_captures::finish(30_000_000_000) {
        kprintln!("[reboot] some pictures or recordings are not on the disk");
    }
    if !crate::fat32::finish(10_000_000_000) {
        kprintln!("[reboot] some settings are not on the boot disk");
    }
}

fn stop_devices() {
    crate::wifi::shutdown_for_reboot();
    crate::net::shutdown_for_reboot();
    crate::hda::shutdown();
    crate::nvgpu::shutdown_if_active();
    crate::xhci::shutdown();
    crate::ahci::shutdown();
    crate::nvme::shutdown();
    crate::power::restore_auto_fans();
}

fn reset() -> ! {
    match crate::acpi::fadt_reset_info() {
        Some((space, addr, val)) => {
            kprintln!(
                "[reboot] DMA quiesced; reset via ACPI FADT space={space} addr={addr:#x} val={val:#x}"
            );
        }
        None => kprintln!("[reboot] DMA quiesced; reset via PCI 0xCF9"),
    }
    busy_wait_us(5_000);
    reset_now()
}

/// The reset alone. It takes no lock, so each core can do it while another one hangs.
pub fn reset_now() -> ! {
    unsafe {
        asm!("cli", options(nomem, nostack));
        // 1. Official ACPI FADT RESET_REG (matches Linux acpi_reboot(); fires vendor SMM/EC reset when present).
        for _ in 0..2 {
            if crate::acpi::try_fadt_reset() {
                busy_wait_us(50_000);
            } else {
                break;
            }
        }
        // 2. PCI Reset Control Register (0xCF9): warm reset, then full platform reset fallback.
        outb(0xCF9, 0x02);
        busy_wait_us(50);
        outb(0xCF9, 0x06);
        busy_wait_us(50_000);
        outb(0xCF9, 0x0E);
        busy_wait_us(50_000);
        // 3. Fallback: i8042 keyboard controller reset pulse.
        for _ in 0..10_000 {
            if (inb(0x64) & 0x02) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        outb(0x64, 0xFE);
        busy_wait_us(20_000);
        // 4. Final fallback: zero IDT + int3 triple fault.
        let null_idtr: [u8; 10] = [0; 10];
        asm!(
            "lidt [{}]",
            "int3",
            in(reg) null_idtr.as_ptr(),
            options(noreturn)
        );
    }
}
