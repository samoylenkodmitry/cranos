use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::usb_storage::{Fault, PIECE};

use crate::cpu;

use super::super::api::{XHCI_CONTROLLERS, poll_transfers_only};
use super::super::types::XhciController;
use super::host::{AWAKE, Answer, NUMBERS, PATIENCE, Reply, Request, State, Waits};
use super::stick::Stick;

/// Metadata for an attached USB Mass Storage (Bulk-Only Transport) logical unit.
#[derive(Clone, Debug)]
pub struct UsbDiskInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub vendor_product: String,
    pub sector_size: usize,
    pub total_sectors: u64,
}

fn controllers() -> &'static mut Vec<XhciController> {
    // SAFETY: Only the desktop core calls the functions of this driver, and no caller keeps the
    // reference over another call.
    let ptr = &raw mut XHCI_CONTROLLERS;
    unsafe { &mut *ptr }
}

fn sticks() -> impl Iterator<Item = &'static mut Stick> {
    controllers()
        .iter_mut()
        .flat_map(|controller| controller.sticks.iter_mut())
}

/// The numbers of all USB disks of this session are below this one. [`disk_info`] knows which of
/// them are there.
pub fn disk_count() -> usize {
    NUMBERS.load(Ordering::Relaxed)
}

/// The numbers of the USB disks that are there now.
pub fn numbers() -> Vec<usize> {
    let cap: usize = controllers().iter().map(|c| c.sticks.len()).sum();
    let mut out = Vec::with_capacity(cap);
    for stick in sticks() {
        if stick.shape().is_some() {
            out.push(stick.number);
        }
    }
    out
}

/// The USB disks that are there now.
pub fn attached_count() -> usize {
    sticks().filter(|stick| stick.shape().is_some()).count()
}

/// Returns capacity and label metadata for the USB disk with this number.
pub fn disk_info(number: usize) -> Option<UsbDiskInfo> {
    controllers().iter().find_map(|controller| {
        let stick = controller
            .sticks
            .iter()
            .find(|stick| stick.number == number)?;
        let shape = stick.shape()?;
        Some(UsbDiskInfo {
            controller_pci: controller.pci_loc,
            port: stick.port,
            route: stick.route,
            vendor_product: shape.name.clone(),
            sector_size: shape.sector,
            total_sectors: shape.sectors,
        })
    })
}

/// A stick from the start of CranOS still opens.
pub fn is_opening() -> bool {
    sticks().any(|stick| {
        matches!(stick.state, State::Opens { .. }) && (stick.work.is_some() || stick.asked == 0)
    })
}

/// A stick got an order a short time ago. The desktop core does not sleep before the answer.
pub fn keeps_awake() -> bool {
    let now = cpu::now_nanos();
    sticks().any(|stick| {
        !matches!(stick.waits, Waits::Nothing) && now.saturating_sub(stick.asked) < AWAKE
    })
}

fn submit(number: usize, offset: u64, len: usize, first: bool) -> Reply {
    let (answer, reply) = Answer::new();
    let stick = sticks().find(|stick| stick.number == number && stick.shape().is_some());
    if let Some(stick) = stick.filter(|_| crate::core_tls::is_bsp()) {
        let request = Request {
            offset,
            len,
            answer,
        };
        if first {
            stick.queue.push_front(request);
        } else {
            stick.queue.push_back(request);
        }
    }
    reply
}

fn submit_checked(
    number: usize,
    offset: u64,
    len: usize,
    first: bool,
) -> Result<Reply, &'static str> {
    let stick = sticks().find(|stick| stick.number == number);
    if stick.as_ref().is_some_and(|s| s.stuck) {
        return Err("the USB disk does not answer");
    }
    let (answer, reply) = Answer::new();
    if let Some(stick) = stick
        && stick.shape().is_some()
        && crate::core_tls::is_bsp()
    {
        let request = Request {
            offset,
            len,
            answer,
        };
        if first {
            stick.queue.push_front(request);
        } else {
            stick.queue.push_back(request);
        }
    }
    Ok(reply)
}

/// Reads bytes in later turns of the desktop core.
pub fn read(number: usize, offset: u64, len: usize) -> Reply {
    submit(number, offset, len, false)
}

/// Reads bytes for a caller that cannot do other work. A stick that does not answer stops the
/// desktop core once for [`PATIENCE`].
pub fn read_bytes(number: usize, offset: u64, target: &mut [u8]) -> Result<(), &'static str> {
    const SLOW: &str = "the USB disk does not answer";
    let mut at = offset;
    for part in target.chunks_mut(PIECE) {
        let reply = submit_checked(number, at, part.len(), true)?;
        let end = cpu::now_nanos().saturating_add(PATIENCE);
        let data = loop {
            if let Some(outcome) = reply.take() {
                break outcome.map_err(Fault::text)?;
            }
            if cpu::now_nanos() >= end {
                if let Some(stick) = sticks().find(|stick| stick.number == number) {
                    stick.stuck = true;
                }
                return Err(SLOW);
            }
            poll_transfers_only();
            core::hint::spin_loop();
        };
        if data.len() != part.len() {
            return Err(Fault::Broken.text());
        }
        part.copy_from_slice(&data);
        at += part.len() as u64;
    }
    Ok(())
}

/// Streams arbitrary bytes of a USB disk into physical memory.
pub fn read_bytes_phys(
    number: usize,
    offset: u64,
    target: u64,
    len: usize,
) -> Result<(), &'static str> {
    let target = unsafe { core::slice::from_raw_parts_mut(target as *mut u8, len) };
    read_bytes(number, offset, target)
}
