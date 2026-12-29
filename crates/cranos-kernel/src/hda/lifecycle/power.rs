use core::sync::atomic::Ordering;

use cranos_runtime::audio::retry::Attempt;

use crate::cpu;
use crate::pci;

use super::super::regs::{
    ASYNC_STOP_NS, DEVICE, HDA_MIC_READY, HDA_READY, LOST, REG_CORBCTL, REG_INTCTL, REG_RIRBCTL,
    mmio_w8, mmio_w32,
};
use super::output::finish_restore;
use super::status::{claimed_pci_bdf, is_ready};

/// Stops stream, CORB, and RIRB DMA engines before ACPI S3 sleep while keeping controller
/// metadata intact so [`resume_after_s3`] can restore the codec without reallocation.
pub fn suspend_for_s3() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(mut device) = DEVICE.try_lock()
        && let Some(c) = device.as_mut()
    {
        c.stop_mic_dma();
        c.stop_stream();
        mmio_w32(c.bar0, REG_INTCTL, 0);
        mmio_w8(c.bar0, REG_CORBCTL, 0);
        mmio_w8(c.bar0, REG_RIRBCTL, 0);
    }
    pci::pci_disable_bus_master(bus, dev, func);
}

/// Restores the Intel HD Audio controller and codec verbs after ACPI S3 resume.
pub fn resume_after_s3() -> bool {
    if !is_ready() {
        return false;
    }
    if let Some(c) = DEVICE.lock().as_mut() {
        match c.restore() {
            Attempt::Restored => {
                finish_restore(c);
                return true;
            }
            other => {
                c.retry.tried(cpu::now_nanos(), other);
                LOST.store(true, Ordering::Release);
            }
        }
    }
    false
}

/// Stops stream, CORB, and RIRB DMA engines and clears PCI bus-mastering before reboot.
pub fn shutdown() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    HDA_READY.store(false, Ordering::Release);
    HDA_MIC_READY.store(false, Ordering::Release);
    // A fault can reboot the machine while this core holds the lock. The end of
    // bus mastering stops all DMA of the controller in that case.
    let deadline = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < deadline {
        if let Some(mut device) = DEVICE.try_lock() {
            if let Some(c) = device.as_mut() {
                c.stop_mic_dma();
                c.stop_stream();
                mmio_w32(c.bar0, REG_INTCTL, 0);
                mmio_w8(c.bar0, REG_CORBCTL, 0);
                mmio_w8(c.bar0, REG_RIRBCTL, 0);
            }
            break;
        }
        core::hint::spin_loop();
    }
    pci::pci_disable_bus_master(bus, dev, func);
}
