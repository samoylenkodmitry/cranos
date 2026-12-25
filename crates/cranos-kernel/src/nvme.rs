//! Pure bare-metal PCIe NVMe Express 1.4 driver for CranOS.
//!
//! Each NVMe controller uses polling mode for its admin and I/O queues.
//! Blocks stream through controller-owned DMA buffers. `bulk.rs` has a second
//! I/O queue for the large reads of the store.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::{pass_time, read_later};
use crate::pci::{Device, pci_disable_bus_master, pci_read32, pci_write32};
pub(crate) mod background;
mod bulk;
mod controller;
mod disk;
mod io;
mod job;
mod queue;
use controller::NvmeController;
use cranos_runtime::nvme_recovery::{
    BootPollState, Controller, Event, poll_boot_controllers, shutdown_controllers_concurrent,
};
use cranos_runtime::sleeping_linux::Place;
pub use background::WAIT as RECOVERY_WAIT;
pub use bulk::{Piece, Stream, Ticket, has_lost_write};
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

/// Reports each change in the recovery of a controller.
fn log((bus, dev, func): (u8, u8, u8), event: Event) {
    let at = format!("[nvme] {bus:02x}:{dev:02x}.{func}");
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
    unsafe {
        let ctrls = &*(&raw const NVME_CTRLS);
        shutdown_controllers_concurrent(
            ctrls,
            |c| rd32(c.bar0 + 0x14),
            |c, val| wr32(c.bar0 + 0x14, val),
            |c| rd32(c.bar0 + 0x1C),
            |c| pci_disable_bus_master(c.pci_loc.0, c.pci_loc.1, c.pci_loc.2),
            cpu::now_nanos,
            250_000_000,
        );
    }
}

/// Restores PCI configuration and re-enables every NVMe controller after ACPI S3 resume,
/// reusing existing queue DMA memory and namespace indices so mounted filesystems remain valid.
pub fn resume_after_s3() -> usize {
    use cranos_runtime::nvme_recovery::{READY, Setup};

    let mut resumed = 0usize;
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        for ctrl in ctrls.iter_mut() {
            let (bus, dev, func) = ctrl.pci_loc;
            if !ctrl.restore() {
                kprintln!("[nvme] {:02x}:{:02x}.{} PCI restore failed after S3", bus, dev, func);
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
                kprintln!("[nvme] {:02x}:{:02x}.{} failed to become ready after S3", bus, dev, func);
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
                        kprintln!("[nvme] {:02x}:{:02x}.{} S3 resume setup refused: {}", bus, dev, func, why);
                        break;
                    }
                }
            }
            if ok {
                let limit_ms = ctrl.ready_limit_ms();
                ctrl.mark_resumed(limit_ms);
                resumed += 1;
            } else {
                kprintln!("[nvme] {:02x}:{:02x}.{} S3 resume setup timed out", bus, dev, func);
            }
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
}

fn prepare_nvme_disable(pci: &Device, pml4_phys: u64) -> Option<(PendingController, BootPollState)> {
    if pci.bar0_is_io || pci.bar0 == 0 {
        return None;
    }
    // Enable Memory Space (bit 1), Bus Master (bit 2), Interrupt Disable (bit 10)
    let cmd = pci_read32(pci.bus, pci.dev, pci.func, 0x04);
    pci_write32(pci.bus, pci.dev, pci.func, 0x04, (cmd | 0x0406) & !0x0001);

    // Map 16 KiB of NVMe MMIO BAR0 as Uncacheable (PAT UC)
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 16 * 1024, cpu::PAT_UC_BITS);
    let bar = pci.bar0;

    let cap = rd64(bar + 0x00);
    if cap == 0 || cap == u64::MAX {
        return None;
    }
    let dstrd = ((cap >> 32) & 0xF) as usize;
    let db_stride = (4usize << dstrd) as u64;
    let to_ms = (((cap >> 24) & 0xFF) as u64).max(2) * 500;

    // 1. Disable controller (CC.EN = 0) so all controllers reset concurrently.
    let cc = rd32(bar + 0x14);
    if (cc & 1) != 0 {
        wr32(bar + 0x14, cc & !1);
    }
    let deadline = cpu::now_nanos().saturating_add(to_ms.saturating_mul(1_000_000));
    Some((
        PendingController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            bar,
            db_stride,
            to_ms,
            ctrl: None,
        },
        BootPollState::Disabling { deadline },
    ))
}

fn allocate_and_enable_nvme(pending: &mut PendingController) -> Option<u64> {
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

/// Returns the controller with its namespaces. It can have none.
fn finish_nvme_setup(mut ctrl: NvmeController) -> Result<NvmeController, &'static str> {
    let (bus, dev, func) = ctrl.pci_loc;
    // 4. Identify Controller
    let identify = ctrl.setup_command(controller::IDENTIFY);
    ctrl.admin_q.submit_and_wait(identify, 3_000)?;
    (ctrl.serial, ctrl.model) = controller::identity(ctrl.admin_reply());
    let id_bytes = ctrl.admin_reply();
    let firmware = String::from(core::str::from_utf8(&id_bytes[64..72]).unwrap_or("").trim());
    let mdts = id_bytes[77];
    let max_xfer_bytes = if mdts > 0 {
        (4096usize << (mdts.min(8) as usize)).min(512 * 1024)
    } else {
        256 * 1024
    };
    let nn = u32::from_le_bytes(id_bytes[516..520].try_into().unwrap()).clamp(1, 8);
    ctrl.firmware = firmware;
    // Keep the old maximum read size when possible. A smaller allocation
    // still supports every sector size on machines with fragmented memory.
    (ctrl.max_xfer_bytes, ctrl.bounce_phys) = match mem::alloc_dma_zeroed(max_xfer_bytes, 4096) {
        Some(buffer) => (max_xfer_bytes, buffer),
        None if max_xfer_bytes > 128 * 1024 => {
            (128 * 1024, mem::alloc_dma_zeroed(128 * 1024, 4096).ok_or(NO_MEMORY)?)
        }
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
    crate::block::did_not_start(Place { pci, sata_port: None }, why);
}

/// Initializes every PCIe NVMe SSD controller in the boot inventory, overlapping
/// controller disable/enable waits across multiple SSDs while preserving PCI scan order.
/// Returns the number of active NVMe disk namespaces discovered.
pub fn init(pml4_phys: u64, all_pci: &[Device]) -> usize {
    let mut pending = Vec::new();
    for dev in all_pci {
        if dev.class == 0x01 && dev.subclass == 0x08 && dev.prog_if == 0x02 {
            match prepare_nvme_disable(dev, pml4_phys) {
                Some(item) => pending.push(item),
                None => did_not_start((dev.bus, dev.dev, dev.func), "its registers do not answer"),
            }
        }
    }

    // Drive every controller concurrently through Disabling -> Enabling -> Ready so a
    // slow or failing controller never delays another controller's reset or enablement.
    poll_boot_controllers(
        &mut pending,
        |p| rd32(p.bar + 0x1C),
        allocate_and_enable_nvme,
        cpu::now_nanos,
        cpu::busy_wait_us,
    );

    let mut ctrls = Vec::new();
    let mut disks = Vec::new();
    for (p, state) in pending {
        let started = match state {
            BootPollState::Ready => p.ctrl.ok_or(NO_MEMORY).and_then(finish_nvme_setup),
            BootPollState::EnableAllocFailed => Err(NO_MEMORY),
            BootPollState::DisableTimeout => Err("disable timeout"),
            BootPollState::ReadyTimeout => Err("ready timeout"),
            BootPollState::Fatal(csts) => {
                kprintln!("[nvme] fatal status CSTS={csts:#x}");
                Err("fatal status")
            }
            BootPollState::Disabling { .. } | BootPollState::Enabling { .. } => Err("its start did not end"),
        };
        match started {
            Ok(ctrl) if ctrl.namespaces.is_empty() => {}
            Ok(ctrl) => {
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

    let disk_count = disks.len();
    kprintln!(
        "[nvme] PCI scan: {} devices | {} NVMe controller(s), {} namespace(s)",
        all_pci.len(),
        ctrls.len(),
        disk_count
    );

    unsafe {
        NVME_CTRLS = ctrls;
        NVME_DISKS = disks;
    }
    disk_count
}

pub fn disk_count() -> usize {
    unsafe { (*(&raw const NVME_DISKS)).len() }
}

/// Returns PCI `(bus, dev, func)` coordinates for every kernel-claimed NVMe controller so
/// isolated Ring-3 PCI drivers can never attach to boot or host-mounted NVMe disks.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    unsafe { (*(&raw const NVME_CTRLS)).iter().map(|c| c.pci_loc).collect() }
}

pub fn disk_info(disk_idx: usize) -> Option<NvmeDiskInfo> {
    unsafe {
        let disks = &*(&raw const NVME_DISKS);
        let ctrls = &*(&raw const NVME_CTRLS);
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

/// Enumerates all GPT partitions across every NVMe namespace.
pub fn gpt_partitions() -> Vec<GptPartition> {
    let mut parts = Vec::new();
    let count = disk_count();
    for di in 0..count {
        let Some(info) = disk_info(di) else {
            continue;
        };
        let mut hdr = vec![0u8; info.sector_size];
        if read_bytes(di, info.sector_size as u64, &mut hdr).is_err() || &hdr[0..8] != b"EFI PART" {
            continue;
        }
        let part_lba = le_u128_lo(&hdr[72..80]);
        let num_parts = u32::from_le_bytes([hdr[80], hdr[81], hdr[82], hdr[83]]).min(32) as usize;
        let entry_sz = u32::from_le_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]).clamp(128, 512) as usize;
        let mut entries = vec![0u8; num_parts * entry_sz];
        if read_bytes(di, part_lba * info.sector_size as u64, &mut entries).is_err() {
            continue;
        }
        for p in 0..num_parts {
            let e = &entries[p * entry_sz..(p + 1) * entry_sz];
            if e[0..16].iter().all(|&x| x == 0) {
                continue;
            }
            let kind = decode_gpt_type_guid(&e[0..16]);
            let start_lba = le_u128_lo(&e[32..40]);
            parts.push(GptPartition {
                guid: e[16..32].try_into().unwrap(),
                disk_idx: di,
                part_num: p + 1,
                kind,
                start_lba,
                sector_size: info.sector_size,
            });
        }
    }
    parts
}

fn le_u128_lo(bytes: &[u8]) -> u64 {
    if bytes.len() < 8 {
        return 0;
    }
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn decode_gpt_type_guid(g: &[u8]) -> &'static str {
    if g.len() < 16 {
        return "Unknown";
    }
    // Standard GPT Partition Type GUIDs (mixed-endian binary representation)
    const EFI_SYS: [u8; 16] = [
        0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
    ];
    const LINUX_FS: [u8; 16] = [
        0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
    ];
    const LINUX_SWAP: [u8; 16] = [
        0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F, 0x4F,
    ];
    const MS_BASIC: [u8; 16] = [
        0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
    ];
    const MS_RES: [u8; 16] = [
        0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02, 0x15, 0xAE,
    ];
    const MS_RECOV: [u8; 16] = [
        0xA4, 0xBB, 0x94, 0xDE, 0xD1, 0x06, 0x40, 0x4D, 0xA1, 0x6A, 0xBF, 0xD5, 0x01, 0x79, 0xD6, 0xAC,
    ];
    if g == EFI_SYS {
        "EFI System"
    } else if g == LINUX_FS {
        "Linux Data"
    } else if g == LINUX_SWAP {
        "Linux Swap"
    } else if g == MS_BASIC {
        "Windows/NTFS"
    } else if g == MS_RES {
        "MS Reserved"
    } else if g == MS_RECOV {
        "Win Recovery"
    } else {
        "GPT Part"
    }
}

/// Health and error-log snapshot for one NVMe controller, shared by sync and async triage paths.
pub struct ControllerHealth {
    index: usize,
    pci_loc: (u8, u8, u8),
    model: String,
    firmware: String,
    serial: String,
    /// `Some((state_label, recovery_is_ready))` when the controller could not accept admin commands.
    unavailable_state: Option<(&'static str, bool)>,
    smart: Option<[u8; 512]>,
    error_log: Option<Vec<u8>>,
}

/// Reads one controller-level NVMe Admin `Get Log Page` synchronously after preparing the queue.
fn read_sync_admin_log(c: &mut NvmeController, lid: u8, len: usize) -> Option<Vec<u8>> {
    if !c.admin_ready() {
        return None;
    }
    unsafe {
        core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, len);
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x02; // Admin Get Log Page
        cmd.nsid = 0xFFFF_FFFF;
        cmd.prp1 = c.admin_buf_phys;
        cmd.cdw10 = (((len / 4 - 1) as u32) << 16) | lid as u32;
        if c.admin_q.submit_and_wait(cmd, 2_000).is_ok() {
            Some(core::slice::from_raw_parts(c.admin_buf_phys as *const u8, len).to_vec())
        } else {
            None
        }
    }
}

/// Collects NVMe SMART (`LID 0x02`) and optionally Error Information Log (`LID 0x01`) synchronously.
pub fn collect_health(include_error_log: bool, ctrl_filter: Option<usize>) -> Vec<ControllerHealth> {
    let mut entries = Vec::new();
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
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
            let smart = read_sync_admin_log(c, 0x02, 512)
                .and_then(|bytes| <[u8; 512]>::try_from(bytes).ok());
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
    }
    entries
}

/// Collects NVMe SMART (`LID 0x02`) and Error Information Log (`LID 0x01`) across all controllers
/// cooperatively without blocking the desktop core.
pub async fn health_later() -> Vec<ControllerHealth> {
    let count = unsafe { (*(&raw const NVME_CTRLS)).len() };
    let mut entries = Vec::with_capacity(count);
    for ci in 0..count {
        let (pci_loc, model, firmware, serial, ready_now, state_label, can_try) = unsafe {
            let ctrls = &mut *(&raw mut NVME_CTRLS);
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
    let mut out = String::new();
    let disks = unsafe { &*(&raw const NVME_DISKS) };
    for (di, d) in disks.iter().enumerate() {
        let total_gib = (d.total_sectors as u128 * d.sector_size as u128) / (1024 * 1024 * 1024);
        out.push_str(&format!(
            "  Disk {} (nvme{}n{}, {} GiB, {}B/sec):\n",
            di, d.ctrl_idx, d.nsid, total_gib, d.sector_size
        ));
        let mut hdr = vec![0u8; d.sector_size];
        if read_bytes(di, d.sector_size as u64, &mut hdr).is_ok() && &hdr[0..8] == b"EFI PART" {
            let part_lba = le_u128_lo(&hdr[72..80]);
            let num_parts = u32::from_le_bytes([hdr[80], hdr[81], hdr[82], hdr[83]]).min(32) as usize;
            let entry_sz = u32::from_le_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]).clamp(128, 512) as usize;
            let mut entries = vec![0u8; num_parts * entry_sz];
            if read_bytes(di, part_lba * d.sector_size as u64, &mut entries).is_ok() {
                for p in 0..num_parts {
                    let e = &entries[p * entry_sz..(p + 1) * entry_sz];
                    if e[0..16].iter().all(|&x| x == 0) {
                        continue;
                    }
                    let kind = decode_gpt_type_guid(&e[0..16]);
                    let s_lba = le_u128_lo(&e[32..40]);
                    let e_lba = le_u128_lo(&e[40..48]);
                    let mib = ((e_lba.saturating_sub(s_lba) + 1) as u128 * d.sector_size as u128) / (1024 * 1024);
                    let mut name = String::new();
                    for ch_i in 0..36 {
                        let off = 56 + ch_i * 2;
                        if off + 1 >= e.len() {
                            break;
                        }
                        let code = u16::from_le_bytes([e[off], e[off + 1]]);
                        if code == 0 {
                            break;
                        }
                        if (0x20..=0x7E).contains(&code) {
                            name.push(code as u8 as char);
                        }
                    }
                    out.push_str(&format!(
                        "    p{}: {:12} {:>7} MiB (LBA {}..{}) '{}'\n",
                        p + 1,
                        kind,
                        mib,
                        s_lba,
                        e_lba,
                        name
                    ));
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
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let disk_count = unsafe { (*(&raw const NVME_DISKS)).len() };
    let mut out = format!("NVMe SMART & Storage Audit ({} ctrl / {} ns):\n", entries.len(), disk_count);
    for c in entries {
        if let Some((state, _)) = c.unavailable_state {
            out.push_str(&format!("  [nvme{}] '{}' sn='{}' state={state}\n", c.index, c.model, c.serial));
            continue;
        }
        out.push_str(&format!(
            "  [nvme{}] {:02x}:{:02x}.{} '{}' fw='{}' sn='{}'\n",
            c.index, c.pci_loc.0, c.pci_loc.1, c.pci_loc.2, c.model, c.firmware, c.serial
        ));
        if let Some(b) = &c.smart {
            let crit = b[0];
            let temp_k = u16::from_le_bytes([b[1], b[2]]);
            let temp_c = (temp_k as i32) - 273;
            let spare = b[3];
            let spare_th = b[4];
            let used_pct = b[5];
            // NVMe Data Units = 512,000 bytes per unit -> GiB = units * 512000 / 1073741824
            let read_gib = (le_u128_lo(&b[32..48]) as u128 * 512_000) / (1024 * 1024 * 1024);
            let write_gib = (le_u128_lo(&b[48..64]) as u128 * 512_000) / (1024 * 1024 * 1024);
            let power_cycles = le_u128_lo(&b[112..128]);
            let power_hrs = le_u128_lo(&b[128..144]);
            let unsafe_sd = le_u128_lo(&b[144..160]);
            let media_err = le_u128_lo(&b[160..176]);
            let err_logs = le_u128_lo(&b[176..192]);
            out.push_str(&format!(
                "    SMART: crit={:#x} temp={}C spare={}% (thr {}%) wear={}% | read={}GiB written={}GiB | hrs={} cyc={} unsafe={} media_err={} err_log={}\n",
                crit, temp_c, spare, spare_th, used_pct, read_gib, write_gib, power_hrs, power_cycles, unsafe_sd, media_err, err_logs
            ));
        } else {
            out.push_str("    SMART: unavailable\n");
        }
    }
    out.push_str(gpt);
    out
}

/// Formats concise prioritized SMART triage alerts from a pre-fetched health snapshot.
pub fn format_smart_alerts(entries: &[ControllerHealth]) -> Vec<String> {
    let mut alerts = Vec::with_capacity(entries.len());
    for c in entries {
        if let Some((state, ready)) = c.unavailable_state {
            let level = if ready { "WARN" } else { "CRITICAL" };
            alerts.push(format!("[{level}] nvme{} '{}': state={state}, no SMART log", c.index, c.model));
            continue;
        }
        let Some(b) = &c.smart else {
            alerts.push(format!("[WARN] nvme{} '{}': SMART log unavailable", c.index, c.model));
            continue;
        };
        let crit = b[0];
        let temp_c = (u16::from_le_bytes([b[1], b[2]]) as i32) - 273;
        let spare = b[3];
        let spare_th = b[4];
        let wear = b[5];
        let media_err = le_u128_lo(&b[160..176]);
        let err_logs = le_u128_lo(&b[176..192]);
        if crit != 0 || media_err > 0 || (spare_th > 0 && spare <= spare_th) {
            alerts.push(format!(
                "[CRITICAL] nvme{} '{}': crit={:#x} media_err={} err_log={} spare={}% (thr {}%) wear={}% temp={}C",
                c.index, c.model, crit, media_err, err_logs, spare, spare_th, wear, temp_c
            ));
        } else if err_logs > 0 || temp_c >= 70 || wear >= 80 {
            alerts.push(format!(
                "[WARN] nvme{} '{}': err_log={} wear={}% temp={}C spare={}%",
                c.index, c.model, err_logs, wear, temp_c, spare
            ));
        } else {
            alerts.push(format!(
                "[OK] nvme{} '{}': healthy (temp={}C spare={}% wear={}% media_err=0)",
                c.index, c.model, temp_c, spare, wear
            ));
        }
    }
    alerts
}

/// Formats NVMe Admin Log Page `0x01` (Error Information Log) from a pre-fetched health snapshot.
pub fn format_error_log(entries: &[ControllerHealth]) -> String {
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::from("NVMe Error Information Log (Admin Log Page 0x01):\n");
    for c in entries {
        if c.unavailable_state.is_some() {
            continue;
        }
        out.push_str(&format!("  [nvme{}] '{}':\n", c.index, c.model));
        let Some(raw) = &c.error_log else {
            out.push_str("    error log page 0x01 unavailable\n");
            continue;
        };
        let mut shown = 0usize;
        for idx in 0..16usize {
            let e = &raw[idx * 64..(idx + 1) * 64];
            let err_cnt = le_u128_lo(&e[0..8]);
            if err_cnt == 0 {
                continue;
            }
            let sqid = u16::from_le_bytes([e[8], e[9]]);
            let cmdid = u16::from_le_bytes([e[10], e[11]]);
            let status = u16::from_le_bytes([e[12], e[13]]) >> 1; // strip phase bit
            let sc = status & 0xFF;
            let sct = (status >> 8) & 0x7;
            let param_loc = u16::from_le_bytes([e[14], e[15]]);
            let lba = le_u128_lo(&e[16..24]);
            let nsid = u32::from_le_bytes([e[24], e[25], e[26], e[27]]);
            out.push_str(&format!(
                "    #{} cnt={} ns={} lba={:#x} ({}) sct={} sc={:#04x} sq={} cid={} loc={:#x}\n",
                idx, err_cnt, nsid, lba, lba, sct, sc, sqid, cmdid, param_loc
            ));
            shown += 1;
        }
        if shown == 0 {
            out.push_str("    0 logged error entries\n");
        }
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
    if unsafe { (*(&raw const NVME_CTRLS)).is_empty() } {
        return String::from("no NVMe controllers present");
    }
    let mut entries = Vec::new();
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        for (ci, c) in ctrls.iter_mut().enumerate() {
            if let Some(f) = ctrl_filter
                && f != ci
            {
                continue;
            }
            if c.prepare_sync_admin().is_err() {
                continue;
            }
            let error_log = read_sync_admin_log(c, 0x01, 1024);
            entries.push(ControllerHealth {
                index: ci,
                pci_loc: c.pci_loc,
                model: c.model.clone(),
                firmware: c.firmware.clone(),
                serial: c.serial.clone(),
                unavailable_state: None,
                smart: None,
                error_log,
            });
        }
    }
    if entries.is_empty() {
        return String::from("NVMe Error Information Log (Admin Log Page 0x01):\n");
    }
    format_error_log(&entries)
}

/// Triggers an NVMe Admin `Device Self-Test` command (`0x14`, Short=1 or Extended=2).
pub fn run_device_self_test(ctrl_idx: usize, extended: bool) -> Result<String, &'static str> {
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        let c = ctrls.get_mut(ctrl_idx).ok_or("invalid NVMe controller index")?;
        c.prepare_sync_admin()?;
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x14; // Device Self-Test
        cmd.nsid = 0xFFFF_FFFF;
        cmd.cdw10 = if extended { 2 } else { 1 };
        c.admin_q.submit_and_wait(cmd, 3_000)?;
        Ok(format!(
            "started {} NVMe Device Self-Test on nvme{} '{}' (poll with self_test_log)",
            if extended { "Extended" } else { "Short" },
            ctrl_idx,
            c.model
        ))
    }
}

/// Reads NVMe Admin Log Page `0x06` (Device Self-Test Log) for one or all controllers.
pub fn self_test_log_report(ctrl_filter: Option<usize>) -> String {
    let mut out = String::from("NVMe Device Self-Test Log (Admin Log Page 0x06):\n");
    unsafe {
        let ctrls = &mut *(&raw mut NVME_CTRLS);
        if ctrls.is_empty() {
            return String::from("no NVMe controllers present");
        }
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
            out.push_str(&format!("  [nvme{}] '{}':\n", ci, c.model));
            let Some(b) = read_sync_admin_log(c, 0x06, 564) else {
                out.push_str("    self-test log page 0x06 unsupported or unavailable\n");
                continue;
            };
            let cur_op = b[0] & 0x0F;
            let cur_pct = b[1] & 0x7F;
            let op_s = match cur_op {
                0 => "idle",
                1 => "short-running",
                2 => "extended-running",
                _ => "other",
            };
            out.push_str(&format!("    current: {} ({}%)\n", op_s, cur_pct));
            let mut recs = 0usize;
            for r in 0..8usize {
                let off = 4 + r * 28;
                let st = b[off];
                let res = st & 0x0F;
                if res == 0x0F {
                    continue; // unused slot
                }
                let code = (st >> 4) & 0x0F;
                let seg = b[off + 1];
                let valid = b[off + 2];
                let poh = le_u128_lo(&b[off + 4..off + 12]);
                let flba = le_u128_lo(&b[off + 16..off + 24]);
                let res_s = match res {
                    0 => "PASS",
                    1 => "ABORTED",
                    2 => "ABORTED-RESET",
                    3 => "ABORTED-NS-REMOVED",
                    4 => "FAIL-UNKNOWN-SEG",
                    5 => "FAIL-KNOWN-SEG",
                    6 => "FAIL-ABORT-OTHER",
                    7 => "FAIL-SEGMENT",
                    _ => "OTHER",
                };
                out.push_str(&format!(
                    "    rec#{}: type={} result={} seg={} poh={}h",
                    r,
                    if code == 1 { "short" } else if code == 2 { "extended" } else { "vendor" },
                    res_s,
                    seg,
                    poh
                ));
                if (valid & 0x02) != 0 {
                    out.push_str(&format!(" fail_lba={:#x}", flba));
                }
                out.push('\n');
                recs += 1;
            }
            if recs == 0 {
                out.push_str("    no completed self-test records yet\n");
            }
        }
    }
    out
}
