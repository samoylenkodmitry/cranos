use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;

use cranos_runtime::nvme_recovery::{BootPollState, Controller, poll_boot_controllers};
use cranos_runtime::sleeping_linux::Place;

use crate::pci::{Device, pci_read32, pci_write32};
use crate::{cpu, kprintln, mem};

use super::controller::{self, NvmeController};
use super::partitions::gpt_partitions;
use super::queue::NvmeQueue;
use super::state::{
    MOST_NAMESPACES, NVME_CTRLS, NVME_DISKS, NvmeNamespace, PendingController, STARTING, Starting,
    disk_count, nvme_ctrls, nvme_ctrls_mut, nvme_disks_mut, nvme_starting, nvme_starting_mut, rd32,
    rd64, wr32,
};

const NO_MEMORY: &str = "CranOS has no memory for it";

fn did_not_start(pci: (u8, u8, u8), why: impl core::fmt::Display) {
    crate::block::did_not_start(
        Place {
            pci,
            sata_port: None,
        },
        why,
    );
}

fn prepare_nvme_disable(
    pci: &Device,
    pml4_phys: u64,
) -> Option<(PendingController, BootPollState)> {
    if pci.bar0_is_io || pci.bar0 == 0 {
        return None;
    }
    // Enable Memory Space (bit 1), Bus Master (bit 2), Interrupt Disable (bit 10)
    let cmd = pci_read32(pci.bus, pci.dev, pci.func, 0x04);
    pci_write32(pci.bus, pci.dev, pci.func, 0x04, (cmd | 0x0406) & !0x0001);

    // Map 16 KiB of NVMe MMIO BAR0 as Uncacheable (PAT UC)
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 16 * 1024, cpu::PAT_UC_BITS);
    let bar = pci.bar0;

    let cap = rd64(bar);
    if cap == 0 || cap == u64::MAX {
        return None;
    }
    let dstrd = ((cap >> 32) & 0xF) as usize;
    let db_stride = (4usize << dstrd) as u64;
    let to_ms = ((cap >> 24) & 0xFF).max(2) * 500;

    // 1. Disable controller (CC.EN = 0) so all controllers reset concurrently.
    let cc = rd32(bar + 0x14);
    if (cc & 1) != 0 {
        wr32(bar + 0x14, cc & !1);
    }
    let began = cpu::now_nanos();
    let deadline = began.saturating_add(to_ms.saturating_mul(1_000_000));
    Some((
        PendingController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            bar,
            db_stride,
            to_ms,
            ctrl: None,
            began,
            stopped: 0,
            ready: Cell::new(0),
        },
        BootPollState::Disabling { deadline },
    ))
}

fn allocate_and_enable_nvme(pending: &mut PendingController) -> Option<u64> {
    pending.stopped = cpu::now_nanos();
    // 2. Allocate Admin + I/O queues and DMA buffers
    let asq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let acq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iosq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iocq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bulk_sq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bulk_cq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let id_buf = mem::alloc_dma_zeroed(4096, 4096)?;
    let prp_list_phys = mem::alloc_dma_zeroed(4096, 4096)?;

    let bar = pending.bar;
    let db_stride = pending.db_stride;
    let admin_q = NvmeQueue::new(asq_phys, acq_phys, bar + 0x1000, bar + 0x1000 + db_stride);
    let io_q = NvmeQueue::new(
        iosq_phys,
        iocq_phys,
        bar + 0x1000 + 2 * db_stride,
        bar + 0x1000 + 3 * db_stride,
    );
    let bulk_q = NvmeQueue::new(
        bulk_sq_phys,
        bulk_cq_phys,
        bar + 0x1000 + 4 * db_stride,
        bar + 0x1000 + 5 * db_stride,
    );
    let mut ctrl = NvmeController::new(
        pending.pci_loc,
        bar,
        pending.to_ms,
        admin_q,
        io_q,
        bulk_q,
        id_buf,
        prp_list_phys,
    );

    // 3. Configure AQA, ASQ, ACQ and enable controller (CC.EN = 1, MPS=0, IOSQES=6, IOCQES=4).
    // Measure the enable deadline after `ctrl.enable()` so allocations never eat the device timeout.
    ctrl.enable();
    let deadline = cpu::now_nanos().saturating_add(pending.to_ms.saturating_mul(1_000_000));
    pending.ctrl = Some(ctrl);
    Some(deadline)
}

fn finish_nvme_setup(mut ctrl: NvmeController) -> Result<NvmeController, &'static str> {
    let (bus, dev, func) = ctrl.pci_loc;
    // 4. Identify Controller
    let identify = ctrl.setup_command(controller::IDENTIFY);
    ctrl.admin_q.submit_and_wait(identify, 3_000)?;
    (ctrl.serial, ctrl.model) = controller::identity(ctrl.admin_reply());
    let id_bytes = ctrl.admin_reply();
    let firmware = String::from(cranos_runtime::storage_fs_hotpath::trim_nvme_ascii(
        &id_bytes[64..72],
    ));
    let mdts = id_bytes[77];
    let max_xfer_bytes = if mdts > 0 {
        (4096usize << (mdts.min(8) as usize)).min(512 * 1024)
    } else {
        256 * 1024
    };
    let nn =
        u32::from_le_bytes(id_bytes[516..520].try_into().unwrap()).clamp(1, MOST_NAMESPACES as u32);
    ctrl.firmware = firmware;
    // Keep the old maximum read size when possible. A smaller allocation
    // still supports every sector size on machines with fragmented memory.
    (ctrl.max_xfer_bytes, ctrl.bounce_phys) = match mem::alloc_dma_zeroed(max_xfer_bytes, 4096) {
        Some(buffer) => (max_xfer_bytes, buffer),
        None if max_xfer_bytes > 128 * 1024 => (
            128 * 1024,
            mem::alloc_dma_zeroed(128 * 1024, 4096).ok_or(NO_MEMORY)?,
        ),
        None => return Err(NO_MEMORY),
    };

    // 5. Set the number of queues, then create the completion queue and the submission queue
    let queues = ctrl.setup_command(controller::QUEUE_COUNT);
    let count = ctrl.admin_q.submit_and_wait(queues, 2_000);
    ctrl.check_second_queue(controller::QUEUE_COUNT, count);
    for step in [controller::COMPLETION_QUEUE, controller::SUBMISSION_QUEUE] {
        let create = ctrl.setup_command(step);
        ctrl.admin_q.submit_and_wait(create, 3_000)?;
    }
    for step in [controller::BULK_COMPLETIONS, controller::BULK_SUBMISSIONS] {
        if ctrl.bulk.works {
            let create = ctrl.setup_command(step);
            let created = ctrl.admin_q.submit_and_wait(create, 3_000);
            ctrl.check_second_queue(step, created);
        }
    }

    // 6. Identify active Namespaces (1..=nn)
    let id_buf = ctrl.admin_buf_phys;
    for nsid in 1..=nn {
        ctrl.admin_q.prepare()?;
        unsafe { core::ptr::write_bytes(id_buf as *mut u8, 0, 4096) };
        let identify = ctrl.identify_namespace(nsid);
        let answer = ctrl.admin_q.submit_and_wait(identify, 2_000);
        let (sector_size, nsze) = match controller::namespace(answer, ctrl.admin_reply()) {
            Ok(Some(found)) => found,
            Ok(None) => continue,
            Err(why) => {
                did_not_start(ctrl.pci_loc, why);
                continue;
            }
        };
        let size_gib = (nsze as u128 * sector_size as u128) / (1024 * 1024 * 1024);
        kprintln!(
            "[nvme] {:02x}:{:02x}.{} '{}' NS{} ({} GiB, {}B sectors, max_xfer={}KiB)",
            bus,
            dev,
            func,
            ctrl.model,
            nsid,
            size_gib,
            sector_size,
            ctrl.max_xfer_bytes / 1024
        );
        ctrl.namespaces.push((nsid, sector_size, nsze));
    }

    Ok(ctrl)
}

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
