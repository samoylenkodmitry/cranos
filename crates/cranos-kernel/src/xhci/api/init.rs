use alloc::vec::Vec;

use cranos_runtime::xhci_init::{ParallelXhciInit, StepOutcome};

use crate::cpu;
use crate::kprintln;
use crate::pci;

use super::super::types::find_all_xhci_pci;
use super::init_ops::KernelXhciInitOps;
use super::inspection::{controller_count, hid_device_count};
use super::state::{ControllerSlot, XHCI_INIT, XhciInit, xhci_controllers_mut, xhci_init_mut};

fn finish_init() {
    let active = controller_count();
    let total_hid = hid_device_count();
    kprintln!(
        "[xhci] {} active controller(s), {} total HID device(s)",
        active,
        total_hid
    );
    unsafe {
        XHCI_INIT = None;
    }
}

/// Discovers PCI xHCI controllers and prepares incremental parallel startup.
/// Returns `true` immediately when no xHCI controller is present.
pub fn begin_init(devices: &[pci::Device]) -> bool {
    let (controllers, has_intel_ehci) = find_all_xhci_pci(devices);
    if controllers.is_empty() {
        kprintln!("[xhci] No xHCI controller found on PCI");
        unsafe {
            XHCI_INIT = None;
        }
        return true;
    }
    let mut slots = Vec::with_capacity(controllers.len());
    for pci in controllers {
        slots.push(ControllerSlot {
            pci,
            ctrl: None,
            active_batch: None,
            max_slots: 0,
            max_scratchpads: 0,
            bios_cap_off: None,
            erst_phys: 0,
            evt_ring_phys: 0,
            begin_ns: 0,
            handoff_done_ns: 0,
            running_ns: 0,
        });
    }
    let scheduler = ParallelXhciInit::new(slots.len());
    unsafe {
        XHCI_INIT = Some(XhciInit {
            scheduler,
            slots,
            has_intel_ehci,
        });
    }
    false
}

/// Advances parallel non-blocking xHCI startup and publishes ready controllers once all
/// controllers complete enumeration.
pub fn step_init(pml4_phys: u64, blocking_settle: bool) -> bool {
    step_init_deferred(pml4_phys, blocking_settle, true)
}

fn publish_ready_controllers(state: &mut XhciInit) {
    // Publish ready controllers in deterministic PCI discovery order.
    let ctrls = xhci_controllers_mut();
    for (idx, slot) in state.slots.iter_mut().enumerate() {
        if state.scheduler.is_controller_ready(idx)
            && let Some(ctrl) = slot.ctrl.take()
        {
            ctrls.push(ctrl);
        }
    }
}

/// Advances only non-blocking controller and port reset/settle transitions before the first
/// desktop frame is presented (never runs USB port addressing or publishes controllers).
pub fn step_init_pre_frame(pml4_phys: u64) {
    let Some(state) = xhci_init_mut().as_mut() else {
        return;
    };
    if state.scheduler.is_done() {
        return;
    }
    let now_ns = cpu::now_nanos();
    let mut ops = KernelXhciInitOps {
        slots: &mut state.slots,
        has_intel_ehci: state.has_intel_ehci,
        pml4_phys,
        allow_bind: false,
    };
    let _ = state.scheduler.step_with(now_ns, &mut ops, false);
}

/// Advances parallel non-blocking xHCI hardware startup (BIOS handoff, controller
/// reset/settle, and non-blocking parallel port enumeration), deferring device binding and
/// controller publication to `XHCI_CONTROLLERS` while `allow_publish` is `false` so early
/// boot steps overlap slow xHCI bringup without stalling core volume/Ethernet bringup or
/// shifting `block` indices.
pub fn step_init_deferred(pml4_phys: u64, blocking_settle: bool, allow_publish: bool) -> bool {
    let done = {
        let Some(state) = xhci_init_mut().as_mut() else {
            return true;
        };
        if state.scheduler.is_done() {
            if !allow_publish {
                return false;
            }
            publish_ready_controllers(state);
            true
        } else {
            let now_ns = cpu::now_nanos();
            let outcome = {
                let mut ops = KernelXhciInitOps {
                    slots: &mut state.slots,
                    has_intel_ehci: state.has_intel_ehci,
                    pml4_phys,
                    allow_bind: allow_publish,
                };
                state.scheduler.step(now_ns, &mut ops)
            };
            match outcome {
                StepOutcome::Done => {
                    if !allow_publish {
                        return false;
                    }
                    publish_ready_controllers(state);
                    true
                }
                StepOutcome::Progressed => false,
                StepOutcome::Waiting {
                    earliest_deadline_ns,
                } => {
                    if blocking_settle {
                        let wait_us = earliest_deadline_ns
                            .map(|dl| dl.saturating_sub(now_ns) / 1000)
                            .unwrap_or(50)
                            .clamp(1, 50);
                        cpu::busy_wait_us(wait_us);
                    }
                    false
                }
            }
        }
    };
    if done {
        finish_init();
    }
    done
}
