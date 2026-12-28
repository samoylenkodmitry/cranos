use crate::pci;

use super::controller_setup::halt_controller;
use super::init::{begin_init, step_init};
use super::state::{xhci_controllers, xhci_controllers_mut, xhci_init, xhci_init_mut};

static RESUME_PML4: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Kicks off non-blocking xHCI USB controller re-initialization after ACPI S3 resume so
/// USB HID/storage/NCM devices come back without delaying desktop interactivity.
pub fn resume_after_s3(pml4_phys: u64) {
    let had_any = !xhci_controllers().is_empty() || xhci_init().is_some();
    if !had_any {
        return;
    }
    xhci_controllers_mut().clear();
    *xhci_init_mut() = None;
    RESUME_PML4.store(pml4_phys, core::sync::atomic::Ordering::Release);
    if begin_init(pci::devices()) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    } else {
        let _ = step_init(pml4_phys, false);
    }
}

pub fn poll() {
    let resume_pml4 = RESUME_PML4.load(core::sync::atomic::Ordering::Acquire);
    if resume_pml4 != 0 && step_init(resume_pml4, false) {
        RESUME_PML4.store(0, core::sync::atomic::Ordering::Release);
    }
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll();
    }
    if let Some(init) = xhci_init_mut().as_mut() {
        for (idx, slot) in init.slots.iter_mut().enumerate() {
            if init.scheduler.is_controller_ready(idx)
                && let Some(ctrl) = slot.ctrl.as_mut()
            {
                ctrl.poll();
            }
        }
    }
}

/// Halts every initialized xHCI USB controller (`USBCMD.RS = 0`, wait for `HCH`)
/// and disables PCI bus-master DMA before platform reset.
pub fn shutdown() {
    for ctrl in xhci_controllers() {
        halt_controller(ctrl);
    }
    if let Some(init) = xhci_init() {
        for slot in &init.slots {
            if let Some(ctrl) = slot.ctrl.as_ref() {
                halt_controller(ctrl);
            }
        }
    }
}

/// Fast mid-inference poll that drains HID/NCM transfer events and pumps outbound NCM frames
/// without performing port hot-plug resets or delays (< 2 microseconds).
pub fn poll_transfers_only() {
    for ctrl in xhci_controllers_mut().iter_mut() {
        ctrl.poll_transfers_only();
    }
}

/// Immediately submits queued outbound USB CDC-NCM frames and drains completed transfers.
pub fn pump_usb_net() {
    poll_transfers_only();
}
