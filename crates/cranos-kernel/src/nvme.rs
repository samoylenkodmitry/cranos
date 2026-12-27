//! Pure bare-metal PCIe NVMe Express 1.4 driver for CranOS.
//!
//! Each NVMe controller uses polling mode for its admin and I/O queues.
//! Blocks stream through controller-owned DMA buffers. `bulk.rs` has a second
//! I/O queue for the large reads of the store.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    append_nvme_ctrl_banner_into, append_nvme_gpt_disk_header_into, append_nvme_gpt_part_line_into,
    format_nvme_bdf_tag_stack, write_nvme_self_test_started_into,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{Device, pci_disable_bus_master, pci_read32, pci_write32};
use crate::{pass_time, read_later};
pub(crate) mod background;
mod bulk;
mod controller;
mod disk;
mod io;
mod job;
mod queue;
pub use background::WAIT as RECOVERY_WAIT;
pub use bulk::{Piece, Stream, Ticket, has_lost_write};
use controller::NvmeController;
use cranos_runtime::nvme_recovery::{
    BootPollState, Controller, Event, poll_boot_controllers, shutdown_controllers_concurrent,
};
use cranos_runtime::sleeping_linux::Place;
pub use disk::{OpenDisk, is_recovering, is_silent, read_bytes, read_bytes_phys};
pub use job::{Job, Work, poll_for};
use queue::{NvmeCmd, NvmeQueue};

#[derive(Clone, Debug)]
pub struct NvmeDiskInfo {
    pub disk_idx: usize,
    pub model: String,
    pub serial: String,
    pub nsid: u32,
    pub sector_size: usize,
    pub total_sectors: u64,
    pub pci_loc: (u8, u8, u8),
}

struct NvmeNamespace {
    ctrl_idx: usize,
    nsid: u32,
    sector_size: usize,
    total_sectors: u64,
}

static mut NVME_CTRLS: Vec<NvmeController> = Vec::new();
static mut NVME_DISKS: Vec<NvmeNamespace> = Vec::new();
static mut STARTING: Starting = Starting {
    controllers: Vec::new(),
    added: 0,
    pci_devices: 0,
};

#[inline]
fn nvme_ctrls() -> &'static [NvmeController] {
    let ptr = &raw const NVME_CTRLS;
    unsafe { &*ptr }
}

#[inline]
fn nvme_ctrls_mut() -> &'static mut Vec<NvmeController> {
    let ptr = &raw mut NVME_CTRLS;
    unsafe { &mut *ptr }
}

#[inline]
fn nvme_disks() -> &'static [NvmeNamespace] {
    let ptr = &raw const NVME_DISKS;
    unsafe { &*ptr }
}

#[inline]
fn nvme_disks_mut() -> &'static mut Vec<NvmeNamespace> {
    let ptr = &raw mut NVME_DISKS;
    unsafe { &mut *ptr }
}

#[inline]
fn nvme_starting() -> &'static Starting {
    let ptr = &raw const STARTING;
    unsafe { &*ptr }
}

#[inline]
fn nvme_starting_mut() -> &'static mut Starting {
    let ptr = &raw mut STARTING;
    unsafe { &mut *ptr }
}

/// CranOS looks at this many namespaces of a controller.
pub const MOST_NAMESPACES: usize = 8;

// The controllers of [`init`] in the order of the PCI bus. The first `added` ones have an end of their start.
struct Starting {
    controllers: Vec<(PendingController, BootPollState)>,
    added: usize,
    pci_devices: usize,
}

// Reports each change in the recovery of a controller.
fn log((bus, dev, func): (u8, u8, u8), event: Event) {
    let mut tag_buf = [0u8; 16];
    let at = format_nvme_bdf_tag_stack(bus, dev, func, &mut tag_buf);
    match event {
        Event::AbortSent(cid) => kprintln!("{at} command {cid} timed out, sent an abort"),
        Event::Finished => kprintln!("{at} the lost command finished, no reset"),
        Event::ResetStarted => kprintln!("{at} controller reset"),
        Event::ResetDone => kprintln!("{at} ready after a reset"),
        Event::Failed(reason) => kprintln!("{at} failed: {reason}"),
        Event::Removed => kprintln!("{at} the disk was removed"),
        Event::Returned => kprintln!("{at} the disk returned"),
    }
}

/// Sends NVMe normal shutdown notification (`CC.SHN = 0b01`) to every active controller
/// simultaneously without heap allocation (safe on fault/reboot paths), waits bounded for
/// all to report `CSTS.SHST == 0b10`, and disables PCI bus-master DMA before reboot.
pub fn shutdown() {
    let ctrls = nvme_ctrls();
    shutdown_controllers_concurrent(
        ctrls,
        |c| rd32(c.bar0 + 0x14),
        |c, val| wr32(c.bar0 + 0x14, val),
        |c| rd32(c.bar0 + 0x1C),
        |c| pci_disable_bus_master(c.pci_loc.0, c.pci_loc.1, c.pci_loc.2),
        cpu::now_nanos,
        250_000_000,
    );
    let starting = nvme_starting();
    for (p, _) in starting.controllers.iter().skip(starting.added) {
        pci_disable_bus_master(p.pci_loc.0, p.pci_loc.1, p.pci_loc.2);
    }
}

/// Restores PCI configuration and re-enables every NVMe controller after ACPI S3 resume,
/// reusing existing queue DMA memory and namespace indices so mounted filesystems remain valid.
pub fn resume_after_s3() -> usize {
    use cranos_runtime::nvme_recovery::{READY, Setup};

    let mut resumed = 0usize;
    let ctrls = nvme_ctrls_mut();
    for ctrl in ctrls.iter_mut() {
        let (bus, dev, func) = ctrl.pci_loc;
        if !ctrl.restore() {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} PCI restore failed after S3",
                bus,
                dev,
                func
            );
            continue;
        }
        ctrl.disable();
        let disable_dl = cpu::now_nanos().saturating_add(1_500_000_000);
        while (rd32(ctrl.bar0 + 0x1C) & READY) != 0 && cpu::now_nanos() < disable_dl {
            cpu::busy_wait_us(100);
        }
        ctrl.enable();
        let ready_dl = cpu::now_nanos().saturating_add(2_000_000_000);
        let mut ready = false;
        while cpu::now_nanos() < ready_dl {
            let csts = rd32(ctrl.bar0 + 0x1C);
            if (csts & READY) != 0 && csts != u32::MAX {
                ready = true;
                break;
            }
            cpu::busy_wait_us(100);
        }
        if !ready {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} failed to become ready after S3",
                bus,
                dev,
                func
            );
            continue;
        }
        let setup_dl = cpu::now_nanos().saturating_add(3_000_000_000);
        let mut ok = false;
        while cpu::now_nanos() < setup_dl {
            match ctrl.setup() {
                Setup::Done => {
                    ok = true;
                    break;
                }
                Setup::Pending => cpu::busy_wait_us(50),
                Setup::Refused(why) => {
                    kprintln!(
                        "[nvme] {:02x}:{:02x}.{} S3 resume setup refused: {}",
                        bus,
                        dev,
                        func,
                        why
                    );
                    break;
                }
            }
        }
        if ok {
            let limit_ms = ctrl.ready_limit_ms();
            ctrl.mark_resumed(limit_ms);
            resumed += 1;
        } else {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} S3 resume setup timed out",
                bus,
                dev,
                func
            );
        }
    }
    resumed
}

#[inline]
fn rd32(addr: u64) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

#[inline]
fn wr32(addr: u64, val: u32) {
    unsafe { (addr as *mut u32).write_volatile(val) };
}

#[inline]
fn rd64(addr: u64) -> u64 {
    let lo = rd32(addr) as u64;
    let hi = rd32(addr + 4) as u64;
    lo | (hi << 32)
}

#[inline]
fn wr64(addr: u64, val: u64) {
    wr32(addr, val as u32);
    wr32(addr + 4, (val >> 32) as u32);
}

struct PendingController {
    pci_loc: (u8, u8, u8),
    bar: u64,
    db_stride: u64,
    to_ms: u64,
    ctrl: Option<NvmeController>,
    began: u64,
    stopped: u64,
    ready: Cell<u64>,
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

pub fn disk_count() -> usize {
    nvme_disks().len()
}

/// Returns PCI `(bus, dev, func)` coordinates for every kernel-claimed NVMe controller so
/// isolated Ring-3 PCI drivers can never attach to boot or host-mounted NVMe disks.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    let ctrls = nvme_ctrls();
    let starting = nvme_starting();
    let late_slice = &starting.controllers[starting.added..];
    let mut out = Vec::with_capacity(ctrls.len() + late_slice.len());
    for c in ctrls {
        out.push(c.pci_loc);
    }
    for (p, _) in late_slice {
        out.push(p.pci_loc);
    }
    out
}

pub fn disk_info(disk_idx: usize) -> Option<NvmeDiskInfo> {
    let disks = nvme_disks();
    let ctrls = nvme_ctrls();
    let d = disks.get(disk_idx)?;
    let c = ctrls.get(d.ctrl_idx)?;
    Some(NvmeDiskInfo {
        disk_idx,
        model: c.model.clone(),
        serial: c.serial.clone(),
        nsid: d.nsid,
        sector_size: d.sector_size,
        total_sectors: d.total_sectors,
        pci_loc: c.pci_loc,
    })
}

#[derive(Clone, Debug)]
pub struct GptPartition {
    pub guid: [u8; 16],
    pub disk_idx: usize,
    pub part_num: usize,
    pub kind: &'static str,
    pub start_lba: u64,
    pub sector_size: usize,
}

/// Enumerates all GPT partitions of the NVMe namespaces from `first` on.
pub fn gpt_partitions(first: usize) -> Vec<GptPartition> {
    use cranos_runtime::fs_hotpath::{parse_gpt_entry, parse_gpt_header};

    let count = disk_count();
    let mut parts = Vec::with_capacity(count.saturating_sub(first).saturating_mul(4));
    let mut stack_buf = [0u8; 4096];
    let mut heap_buf = Vec::new();
    for di in first..count {
        let Some(info) = disk_info(di) else {
            continue;
        };
        let hdr_slice = if info.sector_size <= stack_buf.len() {
            &mut stack_buf[..info.sector_size]
        } else {
            heap_buf.resize(info.sector_size, 0);
            &mut heap_buf[..info.sector_size]
        };
        if read_bytes(di, info.sector_size as u64, hdr_slice).is_err() {
            continue;
        }
        let Some(hdr) = parse_gpt_header(hdr_slice) else {
            continue;
        };
        let Some(entries_len) = hdr.num_parts.checked_mul(hdr.entry_size) else {
            continue;
        };
        let Some(entries_off) = hdr.part_lba.checked_mul(info.sector_size as u64) else {
            continue;
        };
        let entries_slice = if entries_len <= stack_buf.len() {
            &mut stack_buf[..entries_len]
        } else {
            heap_buf.resize(entries_len, 0);
            &mut heap_buf[..entries_len]
        };
        if read_bytes(di, entries_off, entries_slice).is_err() {
            continue;
        }
        for p in 0..hdr.num_parts {
            let e = &entries_slice[p * hdr.entry_size..(p + 1) * hdr.entry_size];
            let Some(parsed) = parse_gpt_entry(e) else {
                continue;
            };
            parts.push(GptPartition {
                guid: parsed.guid,
                disk_idx: di,
                part_num: p + 1,
                kind: parsed.kind,
                start_lba: parsed.start_lba,
                sector_size: info.sector_size,
            });
        }
    }
    parts
}

/// Health and error-log snapshot for one NVMe controller, shared by sync and async triage paths.
pub struct ControllerHealth {
    index: usize,
    pci_loc: (u8, u8, u8),
    model: String,
    firmware: String,
    serial: String,
    unavailable_state: Option<(&'static str, bool)>,
    smart: Option<[u8; 512]>,
    error_log: Option<Vec<u8>>,
}

impl ControllerHealth {
    fn as_ref(&self) -> cranos_runtime::storage_fs_hotpath::NvmeControllerHealthRef<'_> {
        cranos_runtime::storage_fs_hotpath::NvmeControllerHealthRef {
            index: self.index,
            pci_loc: self.pci_loc,
            model: &self.model,
            firmware: &self.firmware,
            serial: &self.serial,
            unavailable_state: self.unavailable_state,
            smart: self.smart.as_ref(),
            error_log: self.error_log.as_deref(),
        }
    }
}

// Reads one controller-level NVMe Admin `Get Log Page` directly into `dst` without heap
// allocation after preparing the queue.
fn read_sync_admin_log_into(c: &mut NvmeController, lid: u8, dst: &mut [u8]) -> bool {
    let len = dst.len();
    if !c.admin_ready() || !(4..=4096).contains(&len) || !len.is_multiple_of(4) {
        return false;
    }
    unsafe {
        core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, len);
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x02; // Admin Get Log Page
        cmd.nsid = 0xFFFF_FFFF;
        cmd.prp1 = c.admin_buf_phys;
        cmd.cdw10 = (((len / 4 - 1) as u32) << 16) | lid as u32;
        if c.admin_q.submit_and_wait(cmd, 2_000).is_ok() {
            dst.copy_from_slice(core::slice::from_raw_parts(
                c.admin_buf_phys as *const u8,
                len,
            ));
            true
        } else {
            false
        }
    }
}

// Reads one controller-level NVMe Admin `Get Log Page` synchronously after preparing the queue.
fn read_sync_admin_log(c: &mut NvmeController, lid: u8, len: usize) -> Option<Vec<u8>> {
    if len <= 1024 {
        let mut stack = [0u8; 1024];
        if read_sync_admin_log_into(c, lid, &mut stack[..len]) {
            return Some(stack[..len].to_vec());
        }
        return None;
    }
    let mut out = vec![0u8; len];
    if read_sync_admin_log_into(c, lid, &mut out) {
        Some(out)
    } else {
        None
    }
}

/// Collects NVMe SMART (`LID 0x02`) and optionally Error Information Log (`LID 0x01`) synchronously.
pub fn collect_health(
    include_error_log: bool,
    ctrl_filter: Option<usize>,
) -> Vec<ControllerHealth> {
    let ctrls = nvme_ctrls_mut();
    let cap = if ctrl_filter.is_some() {
        1
    } else {
        ctrls.len()
    };
    let mut entries = Vec::with_capacity(cap);
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        if c.prepare_sync_admin().is_err() {
            entries.push(ControllerHealth {
                index: ci,
                pci_loc: c.pci_loc,
                model: c.model.clone(),
                firmware: c.firmware.clone(),
                serial: c.serial.clone(),
                unavailable_state: Some((c.recovery.health().label(), c.recovery.is_ready())),
                smart: None,
                error_log: None,
            });
            continue;
        }
        let mut smart_buf = [0u8; 512];
        let smart = read_sync_admin_log_into(c, 0x02, &mut smart_buf).then_some(smart_buf);
        let error_log = if include_error_log {
            read_sync_admin_log(c, 0x01, 1024)
        } else {
            None
        };
        entries.push(ControllerHealth {
            index: ci,
            pci_loc: c.pci_loc,
            model: c.model.clone(),
            firmware: c.firmware.clone(),
            serial: c.serial.clone(),
            unavailable_state: None,
            smart,
            error_log,
        });
    }
    entries
}

/// Collects NVMe SMART (`LID 0x02`) and Error Information Log (`LID 0x01`) across all controllers
/// cooperatively without blocking the desktop core.
pub async fn health_later() -> Vec<ControllerHealth> {
    let count = nvme_ctrls().len();
    let mut entries = Vec::with_capacity(count);
    for ci in 0..count {
        let (pci_loc, model, firmware, serial, ready_now, state_label, can_try) = {
            let ctrls = nvme_ctrls_mut();
            let Some(c) = ctrls.get_mut(ci) else {
                continue;
            };
            let ready = c.recovery.is_ready();
            let can_try = ready
                && !c.is_recovering()
                && (c.background.has_admin() || c.admin_q.prepare().is_ok());
            (
                c.pci_loc,
                c.model.clone(),
                c.firmware.clone(),
                c.serial.clone(),
                ready,
                c.recovery.health().label(),
                can_try,
            )
        };
        if !can_try {
            entries.push(ControllerHealth {
                index: ci,
                pci_loc,
                model,
                firmware,
                serial,
                unavailable_state: Some((state_label, ready_now)),
                smart: None,
                error_log: None,
            });
            continue;
        }
        let smart = background::admin_log(ci, 0x02, 512)
            .await
            .ok()
            .and_then(|bytes| <[u8; 512]>::try_from(bytes).ok());
        let error_log = background::admin_log(ci, 0x01, 1024).await.ok();
        entries.push(ControllerHealth {
            index: ci,
            pci_loc,
            model,
            firmware,
            serial,
            unavailable_state: None,
            smart,
            error_log,
        });
    }
    entries
}

/// Reads GPT partition tables across all NVMe namespaces. Safe to run inside `read_later::read_later`.
pub fn gpt_report() -> String {
    use cranos_runtime::fs_hotpath::{parse_gpt_entry, parse_gpt_header};

    let disks = nvme_disks();
    let mut out = String::with_capacity(disks.len().saturating_mul(256));
    let mut stack_buf = [0u8; 4096];
    let mut heap_buf = Vec::new();
    for (di, d) in disks.iter().enumerate() {
        let total_gib = (d.total_sectors as u128 * d.sector_size as u128) / (1024 * 1024 * 1024);
        append_nvme_gpt_disk_header_into(
            di,
            d.ctrl_idx,
            d.nsid,
            total_gib,
            d.sector_size,
            &mut out,
        );
        let hdr_slice = if d.sector_size <= stack_buf.len() {
            &mut stack_buf[..d.sector_size]
        } else {
            heap_buf.resize(d.sector_size, 0);
            &mut heap_buf[..d.sector_size]
        };
        if read_bytes(di, d.sector_size as u64, hdr_slice).is_ok()
            && let Some(hdr) = parse_gpt_header(hdr_slice)
        {
            if let (Some(entries_len), Some(entries_off)) = (
                hdr.num_parts.checked_mul(hdr.entry_size),
                hdr.part_lba.checked_mul(d.sector_size as u64),
            ) {
                let entries_slice = if entries_len <= stack_buf.len() {
                    &mut stack_buf[..entries_len]
                } else {
                    heap_buf.resize(entries_len, 0);
                    &mut heap_buf[..entries_len]
                };
                if read_bytes(di, entries_off, entries_slice).is_ok() {
                    for p in 0..hdr.num_parts {
                        let e = &entries_slice[p * hdr.entry_size..(p + 1) * hdr.entry_size];
                        let Some(parsed) = parse_gpt_entry(e) else {
                            continue;
                        };
                        let mib = ((parsed.end_lba.saturating_sub(parsed.start_lba) + 1) as u128
                            * d.sector_size as u128)
                            / (1024 * 1024);
                        append_nvme_gpt_part_line_into(
                            p + 1,
                            parsed.kind,
                            mib,
                            parsed.start_lba,
                            parsed.end_lba,
                            e,
                            &mut out,
                        );
                    }
                }
            }
        } else {
            out.push_str("    (no GPT header at LBA 1)\n");
        }
    }
    out
}

/// Formats the NVMe SMART & Storage Audit section from a pre-fetched health snapshot and GPT text.
pub fn format_smart_and_gpt(entries: &[ControllerHealth], gpt: &str) -> String {
    use cranos_runtime::storage_fs_hotpath::write_nvme_smart_and_gpt_into;

    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let disk_count = nvme_disks().len();
    let mut out = String::with_capacity(96 + entries.len() * 256 + gpt.len());
    if entries.len() <= 16 {
        let mut stack = [entries[0].as_ref(); 16];
        for (dst, c) in stack.iter_mut().zip(entries.iter()).skip(1) {
            *dst = c.as_ref();
        }
        write_nvme_smart_and_gpt_into(&stack[..entries.len()], disk_count, gpt, &mut out);
    } else {
        let mut refs = Vec::with_capacity(entries.len());
        for c in entries {
            refs.push(c.as_ref());
        }
        write_nvme_smart_and_gpt_into(&refs, disk_count, gpt, &mut out);
    }
    out
}

/// Formats concise prioritized SMART triage alerts from a pre-fetched health snapshot.
pub fn format_smart_alerts(entries: &[ControllerHealth]) -> Vec<String> {
    use cranos_runtime::storage_fs_hotpath::write_nvme_smart_alert_into;

    let mut alerts = Vec::with_capacity(entries.len());
    for c in entries {
        let mut line = String::with_capacity(112 + c.model.len());
        write_nvme_smart_alert_into(&c.as_ref(), &mut line);
        alerts.push(line);
    }
    alerts
}

/// Formats NVMe Admin Log Page `0x01` (Error Information Log) from a pre-fetched health snapshot.
pub fn format_error_log(entries: &[ControllerHealth]) -> String {
    use cranos_runtime::storage_fs_hotpath::write_nvme_error_log_into;

    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + entries.len() * 192);
    if entries.len() <= 16 {
        let mut stack = [entries[0].as_ref(); 16];
        for (dst, c) in stack.iter_mut().zip(entries.iter()).skip(1) {
            *dst = c.as_ref();
        }
        write_nvme_error_log_into(&stack[..entries.len()], &mut out);
    } else {
        let mut refs = Vec::with_capacity(entries.len());
        for c in entries {
            refs.push(c.as_ref());
        }
        write_nvme_error_log_into(&refs, &mut out);
    }
    out
}

/// Sends NVMe Admin Command `0x02` (`Get Log Page`, LID `0x02` SMART / Health Information)
/// directly to every NVMe controller and reads GPT partition tables across all namespaces.
pub fn smart_and_gpt_report() -> String {
    let health = collect_health(false, None);
    if health.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let gpt = gpt_report();
    format_smart_and_gpt(&health, &gpt)
}

/// Reads NVMe Admin Log Page `0x01` (Error Information Log) across one or all controllers,
/// decoding exact failing LBAs, command IDs, namespaces, and NVMe status codes.
pub fn error_log_report(ctrl_filter: Option<usize>) -> String {
    use cranos_runtime::storage_fs_hotpath::write_nvme_error_log_entries_into;

    let ctrls = nvme_ctrls_mut();
    if ctrls.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + ctrls.len() * 192);
    out.push_str("NVMe Error Information Log (Admin Log Page 0x01):\n");
    let mut raw = [0u8; 1024];
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        if c.prepare_sync_admin().is_err() {
            continue;
        }
        append_nvme_ctrl_banner_into(ci, &c.model, &mut out);
        if read_sync_admin_log_into(c, 0x01, &mut raw) {
            write_nvme_error_log_entries_into(&raw, &mut out);
        } else {
            out.push_str("    error log page 0x01 unavailable\n");
        }
    }
    out
}

/// Triggers an NVMe Admin `Device Self-Test` command (`0x14`, Short=1 or Extended=2).
pub fn run_device_self_test(ctrl_idx: usize, extended: bool) -> Result<String, &'static str> {
    let ctrls = nvme_ctrls_mut();
    let c = ctrls
        .get_mut(ctrl_idx)
        .ok_or("invalid NVMe controller index")?;
    c.prepare_sync_admin()?;
    let mut cmd = NvmeCmd::ZERO;
    cmd.cdw0 = 0x14; // Device Self-Test
    cmd.nsid = 0xFFFF_FFFF;
    cmd.cdw10 = if extended { 2 } else { 1 };
    c.admin_q.submit_and_wait(cmd, 3_000)?;
    let mut msg = String::with_capacity(68 + c.model.len());
    write_nvme_self_test_started_into(extended, ctrl_idx, &c.model, &mut msg);
    Ok(msg)
}

/// Reads NVMe Admin Log Page `0x06` (Device Self-Test Log) for one or all controllers.
pub fn self_test_log_report(ctrl_filter: Option<usize>) -> String {
    use cranos_runtime::storage_fs_hotpath::write_nvme_self_test_log_body_into;

    let ctrls = nvme_ctrls_mut();
    if ctrls.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::with_capacity(64 + ctrls.len() * 192);
    out.push_str("NVMe Device Self-Test Log (Admin Log Page 0x06):\n");
    let mut b = [0u8; 564];
    for (ci, c) in ctrls.iter_mut().enumerate() {
        if let Some(f) = ctrl_filter
            && f != ci
        {
            continue;
        }
        // Device Self-Test Log is 564 bytes (141 dwords -> NUMDL = 140)
        if c.prepare_sync_admin().is_err() {
            continue;
        }
        append_nvme_ctrl_banner_into(ci, &c.model, &mut out);
        if !read_sync_admin_log_into(c, 0x06, &mut b) {
            out.push_str("    self-test log page 0x06 unsupported or unavailable\n");
            continue;
        }
        write_nvme_self_test_log_body_into(&b, &mut out);
    }
    out
}
