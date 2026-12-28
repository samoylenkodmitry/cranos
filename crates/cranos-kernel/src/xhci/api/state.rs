use alloc::vec::Vec;

use cranos_runtime::xhci_init::ParallelXhciInit;

use super::super::parallel_probe::ParallelPortBatch;
use super::super::types::{PciXhci, XhciController};

pub(in crate::xhci) static mut XHCI_CONTROLLERS: Vec<XhciController> = Vec::new();

pub(super) struct ControllerSlot {
    pub(super) pci: PciXhci,
    pub(super) ctrl: Option<XhciController>,
    pub(super) active_batch: Option<ParallelPortBatch>,
    pub(super) max_slots: u8,
    pub(super) max_scratchpads: usize,
    pub(super) bios_cap_off: Option<u64>,
    pub(super) erst_phys: u64,
    pub(super) evt_ring_phys: u64,
    pub(super) begin_ns: u64,
    pub(super) handoff_done_ns: u64,
    pub(super) running_ns: u64,
}

pub(super) struct XhciInit {
    pub(super) scheduler: ParallelXhciInit,
    pub(super) slots: Vec<ControllerSlot>,
    pub(super) has_intel_ehci: bool,
}

pub(super) static mut XHCI_INIT: Option<XhciInit> = None;

#[inline]
pub(super) fn xhci_controllers() -> &'static [XhciController] {
    let ptr = &raw const XHCI_CONTROLLERS;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn xhci_controllers_mut() -> &'static mut Vec<XhciController> {
    let ptr = &raw mut XHCI_CONTROLLERS;
    unsafe { &mut *ptr }
}

#[inline]
pub(super) fn xhci_init() -> &'static Option<XhciInit> {
    let ptr = &raw const XHCI_INIT;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn xhci_init_mut() -> &'static mut Option<XhciInit> {
    let ptr = &raw mut XHCI_INIT;
    unsafe { &mut *ptr }
}
