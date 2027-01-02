use alloc::vec::Vec;

use cranos_runtime::nvme_recovery::{BootPollState, poll_boot_controllers};

use crate::pci::Device;
use crate::{cpu, kprintln};

use super::super::partitions::gpt_partitions;
use super::super::state::{
    MOST_NAMESPACES, NVME_CTRLS, NVME_DISKS, NvmeNamespace, PendingController, STARTING, Starting,
    disk_count, nvme_ctrls, nvme_ctrls_mut, nvme_disks_mut, nvme_starting, nvme_starting_mut, rd32,
};
use super::controller_setup::finish_nvme_setup;
use super::hardware::{NO_MEMORY, allocate_and_enable_nvme, did_not_start, prepare_nvme_disable};

/// Starts every PCIe NVMe SSD controller in the boot inventory at the same time. It returns when the disk with
/// `boot_partition` and each disk before it work. [`add_late_disks`] adds the others. A boot partition of zeros or on
/// another kind of disk waits for all of them.
pub fn init(pml4_phys: u64, all_pci: &[Device], boot_partition: [u8; 16]) {
    let mut pending = Vec::new();
    for dev in all_pci {
        if dev.class == 0x01 && dev.subclass == 0x08 && dev.prog_if == 0x02 {
            match prepare_nvme_disable(dev, pml4_phys) {
                Some(item) => pending.push(item),
                None => did_not_start((dev.bus, dev.dev, dev.func), "its registers do not answer"),
            }
        }
    }

    unsafe {
        // Each user of a disk keeps its place in memory. A late disk must not move the lists.
        NVME_CTRLS = Vec::with_capacity(pending.len());
        NVME_DISKS = Vec::with_capacity(pending.len() * MOST_NAMESPACES);
        if pending.len() > 1 && boot_partition == [0; 16] {
            kprintln!(
                "[nvme] the loader named no boot partition, so the start waits for all {} disks",
                pending.len()
            );
        }
        STARTING = Starting {
            controllers: pending,
            added: 0,
            pci_devices: all_pci.len(),
        };
    }
    let mut looked = 0;
    drive_start(|| {
        let first = core::mem::replace(&mut looked, disk_count());
        first == looked
            || boot_partition == [0; 16]
            || !gpt_partitions(first)
                .iter()
                .any(|p| p.guid == boot_partition)
    });
}

/// Adds the disks that were not ready in [`init`]. It does not wait. True: all disks are there.
pub fn add_late_disks() -> bool {
    drive_start(|| false);
    late_controllers() == 0
}

/// The controllers that still start.
pub fn late_controllers() -> usize {
    let starting = nvme_starting();
    starting.controllers.len() - starting.added
}

fn drive_start(mut waits: impl FnMut() -> bool) {
    let Starting {
        controllers,
        added,
        pci_devices,
    } = nvme_starting_mut();
    if *added == controllers.len() {
        return;
    }
    poll_boot_controllers(
        controllers,
        |p| {
            let csts = rd32(p.bar + 0x1C);
            if p.ctrl.is_some() && csts & 1 != 0 {
                p.ready.set(cpu::now_nanos());
            }
            csts
        },
        allocate_and_enable_nvme,
        cpu::now_nanos,
        |controllers, us| {
            add_ready(controllers, added);
            let waits = waits();
            if waits {
                cpu::busy_wait_us(us);
            }
            waits
        },
    );
    add_ready(controllers, added);
    if *added == controllers.len() {
        kprintln!(
            "[nvme] PCI scan: {pci_devices} devices | {} NVMe controller(s), {} namespace(s)",
            nvme_ctrls().len(),
            disk_count()
        );
    }
}

fn add_ready(controllers: &mut [(PendingController, BootPollState)], added: &mut usize) {
    let (ctrls, disks) = (nvme_ctrls_mut(), nvme_disks_mut());
    for (p, state) in &mut controllers[*added..] {
        let asked = cpu::now_nanos();
        let started = match *state {
            BootPollState::Disabling { .. } | BootPollState::Enabling { .. } => break,
            BootPollState::Ready => p.ctrl.take().ok_or(NO_MEMORY).and_then(finish_nvme_setup),
            BootPollState::EnableAllocFailed => Err(NO_MEMORY),
            BootPollState::DisableTimeout => Err("disable timeout"),
            BootPollState::ReadyTimeout => Err("ready timeout"),
            BootPollState::Fatal(csts) => {
                kprintln!("[nvme] fatal status CSTS={csts:#x}");
                Err("fatal status")
            }
        };
        *added += 1;
        match started {
            Ok(ctrl) if ctrl.namespaces.is_empty() => {}
            Ok(ctrl) => {
                let (bus, dev, func) = p.pci_loc;
                kprintln!(
                    "[nvme] {bus:02x}:{dev:02x}.{func} stopped after {} us, ready after {} us, gave its data after {} us",
                    (p.stopped - p.began) / 1000,
                    (p.ready.get() - p.stopped) / 1000,
                    (cpu::now_nanos() - asked) / 1000
                );
                for &(nsid, sector_size, total_sectors) in &ctrl.namespaces {
                    disks.push(NvmeNamespace {
                        ctrl_idx: ctrls.len(),
                        nsid,
                        sector_size,
                        total_sectors,
                    });
                }
                ctrls.push(ctrl);
            }
            Err(why) => did_not_start(p.pci_loc, why),
        }
    }
}
