//! Runs the kernel driver against a model of a controller. The model does everything that a broken
//! controller may do. It writes the memory of a lost command as late as the rules allow.
extern crate alloc;

use cranos_runtime::block_volume::{Id, PhysicalExtent, VolumeBacking, VolumeRange};
use cranos_runtime::nvme_recovery::{Event, Health};
use std::pin::{Pin, pin};
use std::sync::{Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};

#[path = "../../cranos-kernel/src/nvme/background/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod background;
#[path = "../../cranos-kernel/src/blk_channel.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod blk_channel;
#[path = "../../cranos-kernel/src/nvme/bulk/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod bulk;
#[path = "../../cranos-kernel/src/nvme/controller/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod controller;
#[path = "../../cranos-kernel/src/nvme/disk.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod disk;
#[path = "../../cranos-kernel/src/guest_volume/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod guest_volume;
#[path = "../../cranos-kernel/src/nvme/io.rs"]
mod io;
#[path = "../../cranos-kernel/src/nvme/job.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod job;
#[path = "../../cranos-kernel/src/nvme/queue.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod queue;
#[path = "../../cranos-kernel/src/sync.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod sync;
use blk_channel::{ApBlkChannel, Request};
use bulk::{PLACES, PLACES_LATER, Piece, Stream, Ticket};
use controller::NvmeController;
use disk::{OpenDisk, read_bytes, read_bytes_phys};
use guest_volume::Volume;
use job::Job;
use queue::{NvmeCmd, NvmeQueue, Q_DEPTH};
use svm_mmio::GuestDiskFile;

const LOCATION: (u8, u8, u8) = (1, 0, 0);
const BOUNCE: usize = 128 * 1024;
const SECTORS: usize = 4096;
const MS: u64 = 1_000_000;

mod cpu {
    /// Each look at the clock takes 100 us or `look`. The device works in this time.
    pub fn now_nanos() -> u64 {
        let device = super::device();
        device.now += device.look;
        device.tick();
        device.now
    }
}

macro_rules! kprintln {
    ($($text:tt)*) => { println!($($text)*) };
}
use kprintln;

/// The parts of the kernel around a guest volume. No test has a volume in a file.
mod nvme {
    pub use super::background::WAIT as RECOVERY_WAIT;
    pub use super::disk::{OpenDisk, read_bytes};
    pub use super::job::{Job, Work};
    pub struct Info {
        pub sector_size: usize,
        pub total_sectors: u64,
    }
    pub fn disk_count() -> usize {
        0
    }
    pub fn disk_info(_: usize) -> Option<Info> {
        None
    }
}
#[allow(dead_code)]
mod ext4 {
    use super::PhysicalExtent;
    type Result<T> = core::result::Result<T, &'static str>;
    pub struct Entry {
        pub name: String,
        pub is_dir: bool,
    }
    pub struct OpenFile;
    pub fn nvme_vol_indices() -> Vec<usize> {
        Vec::new()
    }
    pub fn list_dir(_: &str) -> Result<Vec<Entry>> {
        Err("path not found")
    }
    impl OpenFile {
        pub fn open(_: &str) -> Result<Self> {
            Err("path not found")
        }
        pub fn size(&self) -> u64 {
            0
        }
        pub fn read_at(&mut self, _: u64, _: &mut [u8]) -> Result<usize> {
            Err("path not found")
        }
        pub fn verified_nvme_extents(&self, _: u64) -> Result<(usize, usize, Vec<PhysicalExtent>)> {
            Err("path not found")
        }
    }
}
mod smp {
    pub fn wake_bsp() {}
}
mod start_reads {
    pub use cranos_runtime::start_reads::Bytes;
}
mod svm_mmio {
    /// The image starts at the first byte of the disk.
    pub struct GuestDiskFile;
    impl GuestDiskFile {
        pub fn is_recovering(&self) -> bool {
            super::disk::is_recovering(0)
        }
        pub fn read_later(
            &self,
            at: u64,
            len: usize,
        ) -> super::job::Work<Result<super::start_reads::Bytes, &'static str>> {
            super::job::Work::new(async move {
                let mut data = Vec::new();
                super::OpenDisk::new(0)?
                    .append_later(at, len, &mut data)
                    .await?;
                Ok(data.into())
            })
        }
    }
}
mod file_claim {
    use super::PhysicalExtent;
    pub const LATER: &str = "later";
    pub const NEEDS_SERVICE: &str = "needs the storage service";
    pub struct FileClaim {
        pub disk: usize,
        pub extents: Vec<PhysicalExtent>,
    }
    impl FileClaim {
        pub async fn take(_: &str, _: u64) -> Result<Self, &'static str> {
            Err("path not found")
        }
    }
}
mod mem {
    /// Memory for the driver. The kernel never frees it.
    pub fn alloc_dma_zeroed(size: usize, align: usize) -> Option<u64> {
        let layout = std::alloc::Layout::from_size_align(size, align).ok()?;
        Some(unsafe { std::alloc::alloc_zeroed(layout) } as u64)
    }
}
mod pass_time {
    pub fn disk_wait() {}
}
/// No reader runs beside the desktop here.
mod read_later {
    pub fn read<'a>(
        _: usize,
        _: u64,
        _: impl FnOnce() -> &'a mut [u8],
    ) -> Option<Result<(), &'static str>> {
        None
    }
    pub fn failures() -> Option<usize> {
        None
    }
    pub async fn read_later<T>(mut reader: impl FnMut() -> T) -> T {
        reader()
    }
}
mod storage_bridge {
    pub async fn ensure_service_ready() -> Result<(), String> {
        Ok(())
    }
    pub fn claim_legacy_range(_: usize, _: u64, _: u64) -> Result<(), &'static str> {
        Ok(())
    }
    pub fn release_legacy_range(_: usize, _: u64, _: u64) {}
}

struct NvmeNamespace {
    ctrl_idx: usize,
    nsid: u32,
    sector_size: usize,
    total_sectors: u64,
}
static mut NVME_CTRLS: Vec<NvmeController> = Vec::new();
static mut NVME_DISKS: Vec<NvmeNamespace> = Vec::new();
static mut DEVICE: Option<Box<Device>> = None;
/// The driver has global state. One test uses it at a time.
static LOCK: Mutex<()> = Mutex::new(());

fn device() -> &'static mut Device {
    unsafe { (&raw mut DEVICE).as_mut().unwrap().as_mut().unwrap() }
}

fn controller() -> &'static mut NvmeController {
    unsafe { &mut (&raw mut NVME_CTRLS).as_mut().unwrap()[0] }
}

fn rd32(addr: u64) -> u32 {
    device().tick();
    unsafe { (addr as *const u32).read_volatile() }
}
fn wr32(addr: u64, value: u32) {
    if device().mapped() {
        unsafe { (addr as *mut u32).write_volatile(value) };
    }
    device().tick();
}
fn wr64(addr: u64, value: u64) {
    wr32(addr, value as u32);
    wr32(addr + 4, (value >> 32) as u32);
}
fn pci_read32(bus: u8, dev: u8, func: u8, at: u8) -> u32 {
    assert_eq!((bus, dev, func), LOCATION);
    let device = device();
    if device.present {
        device.config[at as usize / 4]
    } else {
        u32::MAX
    }
}
fn pci_write32(_: u8, _: u8, _: u8, at: u8, value: u32) {
    let device = device();
    if !device.present {
        return;
    }
    let slot = &mut device.config[at as usize / 4];
    // The upper half of the command register holds the status.
    *slot = if at == 4 {
        *slot & 0xFFFF_0000 | value & 0xFFFF
    } else {
        value
    };
    device.tick();
}
fn log(at: (u8, u8, u8), event: Event) {
    assert_eq!(at, LOCATION);
    device().events.push(event);
}

struct Held {
    queue: usize,
    cmd: NvmeCmd,
    /// The transfer buffer at the time of the command. The driver must not change it.
    memory: Vec<u8>,
}

/// The driver uses contiguous memory for each transfer. A flush has none.
fn buffer(cmd: &NvmeCmd) -> &'static [u8] {
    if cmd.cdw0 & 0xFF == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(cmd.prp1 as *const u8, (cmd.cdw12 as usize + 1) * 512) }
}

fn admin_buffer(cmd: &NvmeCmd) -> &'static [u8] {
    if cmd.cdw0 & 0xFF != 2 {
        return &[];
    }
    let len = (((cmd.cdw10 >> 16) as usize) + 1) * 4;
    unsafe { std::slice::from_raw_parts(cmd.prp1 as *const u8, len) }
}

struct Device {
    now: u64,
    look: u64,
    bar: Vec<u32>,
    config: [u32; 64],
    present: bool,
    /// The value of a register read without a device.
    gone: u32,
    /// The registers have an address.
    visible: bool,
    enabled: bool,
    rings: [(u64, u64); 3],
    head: [usize; 3],
    tail: [usize; 3],
    phase: [bool; 3],
    /// The controller has no second I/O queue.
    one_queue: bool,
    /// The commands of the second queue wait for `answer`.
    collect: bool,
    waiting: Vec<Held>,
    /// The next answer in the second queue has a wrong number or names another queue.
    wrong_number: bool,
    wrong_queue: bool,
    disk: Vec<u8>,
    /// Written data without a flush.
    cache: Vec<(usize, Vec<u8>)>,
    serial: &'static [u8; 20],
    /// The next command with this opcode never finishes.
    hold: Option<u32>,
    held: Option<Held>,
    /// A slow device finishes the held command at this time.
    held_until: u64,
    /// The next admin command with this opcode never finishes until `held_admin_until`.
    hold_admin: Option<u32>,
    held_admin: Option<Held>,
    held_admin_until: u64,
    smart_log: [u8; 512],
    error_log: [u8; 1024],
    abort_works: bool,
    stops: bool,
    commands: Vec<u32>,
    resets: usize,
    events: Vec<Event>,
    check_ticks: u32,
}

impl Device {
    fn config(bar: u32) -> [u32; 64] {
        let mut config = [0; 64];
        config[0] = 0x5007_144D;
        config[1] = 1 << 20;
        config[4] = bar | 4;
        config[5] = 0;
        config[13] = 0x40;
        config[16] = 0x5001;
        config[20] = 0x0002_0010;
        config[22] = 0x2000;
        config
    }

    fn mapped(&self) -> bool {
        self.present && self.config[1] & 2 != 0 && self.config[4] == 0x8000_0004
    }

    fn unplug(&mut self) {
        self.check_buffers();
        self.present = false;
        self.enabled = false;
        self.held = None;
        self.held_admin = None;
        self.waiting.clear();
        self.cache.clear();
        self.tick();
    }

    fn plug(&mut self) {
        self.present = true;
        self.config = Self::config(0);
    }

    fn bus_master(&self) -> bool {
        self.config[1] & 4 != 0
    }

    fn check_buffers(&self) {
        if let Some(held) = &self.held {
            assert!(
                buffer(&held.cmd) == held.memory,
                "the driver reuses memory of a lost command"
            );
        }
        if let Some(held) = &self.held_admin {
            assert!(
                admin_buffer(&held.cmd) == held.memory,
                "the driver reuses memory of a lost admin command"
            );
        }
        for held in &self.waiting {
            assert!(
                buffer(&held.cmd) == held.memory,
                "the driver reuses memory of a waiting command"
            );
        }
    }

    fn tick(&mut self) {
        if !self.mapped() {
            self.bar.fill(self.gone);
            self.visible = false;
            return;
        }
        if !self.visible {
            self.bar.fill(0);
            self.visible = true;
        }
        // Check all in-flight DMA buffers on every lifecycle event (`answer`, `finish_held`,
        // `unplug`, reset disable, `pass`/`wait_until` end) and periodically during busy-waits,
        // avoiding O(N_ticks * 2 MiB) full-buffer memcmps on idle timer polls while preserving
        // exact buffer-reuse detection.
        self.check_ticks = self.check_ticks.wrapping_add(1);
        if self.check_ticks.is_multiple_of(256) {
            self.check_buffers();
        }
        if self.now >= self.held_until {
            self.finish_held(0);
        }
        if self.now >= self.held_admin_until {
            self.finish_held_admin(0);
        }
        let enable = self.bar[5] & 1 != 0;
        if self.enabled && !enable && self.stops {
            self.check_buffers();
            // The controller finishes its transfers before it reports the stop.
            self.finish_held(0);
            self.finish_held_admin(0);
            while !self.waiting.is_empty() {
                self.answer(0, 0);
            }
            self.enabled = false;
            self.bar[7] = 0;
            self.cache.clear();
            self.bar[0x400..0x406].fill(0);
        } else if !self.enabled && enable && self.bar[7] == 0 {
            let address = |at: usize| self.bar[at] as u64 | (self.bar[at + 1] as u64) << 32;
            self.rings = [(address(10), address(12)), (0, 0), (0, 0)];
            (self.head, self.tail, self.phase) = ([0; 3], [0; 3], [true; 3]);
            self.enabled = true;
            self.resets += 1;
            self.bar[7] = 1;
        }
        if !self.enabled || self.bar[7] & 2 != 0 {
            return;
        }
        for queue in 0..3 {
            while self.head[queue] != self.bar[0x400 + queue * 2] as usize {
                if !self.bus_master() {
                    self.bar[7] |= 2;
                    return;
                }
                assert!(
                    queue != 1 || self.held.is_none(),
                    "a second command during a lost one"
                );
                assert!(
                    queue != 0 || self.held_admin.is_none(),
                    "a second admin command during a lost one"
                );
                let at = self.rings[queue].0 as *const NvmeCmd;
                let cmd = unsafe { at.add(self.head[queue]).read_volatile() };
                self.head[queue] = (self.head[queue] + 1) % Q_DEPTH;
                self.run(queue, cmd);
            }
        }
    }

    fn run(&mut self, queue: usize, cmd: NvmeCmd) {
        let opcode = cmd.cdw0 & 0xFF;
        if queue == 0 {
            if self.hold_admin == Some(opcode) {
                self.hold_admin = None;
                self.held_admin = Some(Held {
                    queue: 0,
                    cmd,
                    memory: admin_buffer(&cmd).to_vec(),
                });
                return;
            }
            let status = self.admin_transfer(&cmd);
            self.complete(0, cmd, status);
            return;
        }
        if queue == 2 {
            let len = (cmd.cdw12 as usize + 1) * 512;
            let pages = len.div_ceil(4096) as u64;
            let page = |i: u64| {
                if pages == 2 {
                    cmd.prp2
                } else {
                    unsafe { *(cmd.prp2 as *const u64).add(i as usize - 1) }
                }
            };
            assert!(
                (1..pages).all(|i| page(i) == cmd.prp1 + i * 4096),
                "the list names other pages"
            );
            let end = cmd.prp1 + len as u64;
            for held in &self.waiting {
                let hlen = (held.cmd.cdw12 as usize + 1) as u64 * 512;
                assert!(
                    end <= held.cmd.prp1 || held.cmd.prp1 + hlen <= cmd.prp1,
                    "the driver reuses memory of a waiting command"
                );
            }
            self.waiting.push(Held {
                queue,
                cmd,
                memory: buffer(&cmd).to_vec(),
            });
            if !self.collect {
                self.answer(0, 0);
            }
            return;
        }
        self.commands.push(opcode);
        if self.hold == Some(opcode) {
            self.hold = None;
            self.held = Some(Held {
                queue,
                cmd,
                memory: buffer(&cmd).to_vec(),
            });
            return;
        }
        self.transfer(&cmd);
        self.complete(queue, cmd, 0);
    }

    /// Ends a waiting command of the second queue.
    fn answer(&mut self, at: usize, status: u32) {
        let held = self.waiting.remove(at);
        assert!(
            buffer(&held.cmd) == held.memory,
            "the driver reuses memory of a waiting command"
        );
        if status == 0 {
            self.transfer(&held.cmd);
        }
        self.complete(held.queue, held.cmd, status);
    }

    fn transfer(&mut self, cmd: &NvmeCmd) {
        let (at, len) = (cmd.cdw10 as usize * 512, (cmd.cdw12 as usize + 1) * 512);
        let memory = cmd.prp1 as *mut u8;
        match cmd.cdw0 & 0xFF {
            0 => {
                for (at, data) in std::mem::take(&mut self.cache) {
                    self.disk[at..at + data.len()].copy_from_slice(&data);
                }
            }
            1 => self.cache.push((at, buffer(cmd).to_vec())),
            2 => {
                let mut data = self.disk[at..at + len].to_vec();
                let end = at + len;
                for (start, written) in &self.cache {
                    let lo = at.max(*start);
                    let hi = end.min(start + written.len());
                    if lo < hi {
                        data[lo - at..hi - at].copy_from_slice(&written[lo - start..hi - start]);
                    }
                }
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), memory, len) };
            }
            other => panic!("opcode {other}"),
        }
    }

    fn admin_transfer(&mut self, cmd: &NvmeCmd) -> u32 {
        match cmd.cdw0 & 0xFF {
            1 | 5 => {
                let (number, creates_completions) =
                    (cmd.cdw10 as u16 as usize, cmd.cdw0 & 0xFF == 5);
                if number == 2 && self.one_queue {
                    return 0x101;
                }
                let ring = &mut self.rings[number];
                *(if creates_completions {
                    &mut ring.1
                } else {
                    &mut ring.0
                }) = cmd.prp1;
                0
            }
            2 => {
                let lid = (cmd.cdw10 & 0xFF) as u8;
                let len = (((cmd.cdw10 >> 16) as usize) + 1) * 4;
                let src: &[u8] = match lid {
                    0x02 => &self.smart_log,
                    0x01 => &self.error_log,
                    _ => return 2,
                };
                if len > src.len() {
                    return 2;
                }
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), cmd.prp1 as *mut u8, len) };
                0
            }
            6 => {
                let page = self.identify(cmd.cdw10 == 1);
                unsafe { (cmd.prp1 as *mut [u8; 4096]).write(page) };
                0
            }
            8 => {
                let (number, queue) = (cmd.cdw10 >> 16, cmd.cdw10 as u16);
                let lost = self.held.as_ref().map(|held| held.cmd.cdw0 >> 16);
                if self.abort_works && queue == 1 && lost == Some(number) {
                    self.finish_held(7);
                }
                let lost = self
                    .waiting
                    .iter()
                    .position(|held| held.cmd.cdw0 >> 16 == number);
                if let Some(at) = lost.filter(|_| self.abort_works && queue == 2) {
                    self.answer(at, 7);
                }
                0
            }
            _ => 0,
        }
    }

    /// The device still transfers the data of the lost command, then it completes it.
    fn finish_held(&mut self, status: u32) {
        if let Some(held) = self.held.take() {
            assert!(
                buffer(&held.cmd) == held.memory,
                "the driver reuses memory of a lost command"
            );
            if status == 0 {
                self.transfer(&held.cmd);
            }
            self.complete(held.queue, held.cmd, status);
        }
    }

    fn finish_held_admin(&mut self, status: u32) {
        if let Some(held) = self.held_admin.take() {
            assert!(
                admin_buffer(&held.cmd) == held.memory,
                "the driver reuses memory of a lost admin command"
            );
            let final_status = if status == 0 {
                self.admin_transfer(&held.cmd)
            } else {
                status
            };
            self.complete(held.queue, held.cmd, final_status);
        }
    }

    fn complete(&mut self, queue: usize, cmd: NvmeCmd, status: u32) {
        let mut number = cmd.cdw0 >> 16;
        let mut from = queue as u32;
        if queue == 2 {
            number ^= std::mem::take(&mut self.wrong_number) as u32 * 0x4000;
            from ^= std::mem::take(&mut self.wrong_queue) as u32;
        }
        // The answer to the question for the number of the queues.
        let value = if queue == 0 && cmd.cdw0 & 0xFF == 9 && !self.one_queue {
            cmd.cdw11
        } else {
            0
        };
        let entry = [
            value,
            0,
            from << 16,
            number | status << 17 | (self.phase[queue] as u32) << 16,
        ];
        let ring = self.rings[queue].1 as *mut [u32; 4];
        unsafe { ring.add(self.tail[queue]).write_volatile(entry) };
        self.tail[queue] = (self.tail[queue] + 1) % Q_DEPTH;
        self.phase[queue] ^= self.tail[queue] == 0;
    }

    fn identify(&self, controller: bool) -> [u8; 4096] {
        let mut page = [0; 4096];
        if controller {
            page[4..24].copy_from_slice(self.serial);
            page[24..64].fill(b' ');
            page[24..34].copy_from_slice(b"Model disk");
        } else {
            page[..8].copy_from_slice(&(SECTORS as u64).to_le_bytes());
            page[130] = 9;
        }
        page
    }
}

/// Memory for the rings and the buffers of the driver.
#[repr(align(4096))]
struct Memory([u8; 8 * 4096 + BOUNCE]);

struct Machine {
    _memory: Box<Memory>,
    _lock: MutexGuard<'static, ()>,
}

fn boot() -> Machine {
    boot_with(false)
}

fn boot_with(one_queue: bool) -> Machine {
    let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut memory: Box<Memory> = Box::new(Memory([0; 8 * 4096 + BOUNCE]));
    let page = memory.0.as_mut_ptr() as u64;
    let mut config = Device::config(0x8000_0000);
    config[1] |= 0x0406;
    // The firmware set a larger payload than the default of the device.
    config[22] = 0x2850;
    unsafe {
        DEVICE = Some(Box::new(Device {
            now: 0,
            look: 100_000,
            bar: vec![0; 0x406],
            config,
            present: true,
            gone: u32::MAX,
            visible: true,
            enabled: false,
            rings: [(0, 0); 3],
            head: [0; 3],
            tail: [0; 3],
            phase: [true; 3],
            one_queue,
            collect: false,
            waiting: Vec::new(),
            wrong_number: false,
            wrong_queue: false,
            disk: vec![0; SECTORS * 512],
            cache: Vec::new(),
            serial: b"SERIAL-1            ",
            hold: None,
            held: None,
            held_until: u64::MAX,
            hold_admin: None,
            held_admin: None,
            held_admin_until: u64::MAX,
            smart_log: [0; 512],
            error_log: [0; 1024],
            abort_works: false,
            stops: true,
            commands: Vec::new(),
            resets: 0,
            events: Vec::new(),
            check_ticks: 0,
        }));
        NVME_DISKS = vec![NvmeNamespace {
            ctrl_idx: 0,
            nsid: 1,
            sector_size: 512,
            total_sectors: SECTORS as u64,
        }];
    }
    let bar = device().bar.as_ptr() as u64;
    let queue = |n: u64| {
        NvmeQueue::new(
            page + n * 8192,
            page + n * 8192 + 4096,
            bar + 0x1000 + n * 8,
            bar + 0x1004 + n * 8,
        )
    };
    let mut ctrl = NvmeController::new(
        LOCATION,
        bar,
        1_000,
        queue(0),
        queue(1),
        queue(2),
        page + 6 * 4096,
        page + 7 * 4096,
    );
    (ctrl.bounce_phys, ctrl.max_xfer_bytes) = (page + 8 * 4096, BOUNCE);
    (ctrl.serial, ctrl.model) = ("SERIAL-1".into(), "Model disk".into());
    ctrl.namespaces = vec![(1, 512, SECTORS as u64)];
    unsafe { NVME_CTRLS = vec![ctrl] };
    // The first start uses the same steps as a recovery.
    controller().io_q.retire();
    background::wake();
    wait_until(Health::Ready, 1_000);
    let device = device();
    device.events.clear();
    (device.resets, device.enabled) = (0, true);
    for (i, byte) in device.disk.iter_mut().enumerate() {
        *byte = (i / 4096 % 200) as u8 + 1;
    }
    Machine {
        _memory: memory,
        _lock: lock,
    }
}

/// Polls like the desktop. Each poll must be short.
fn wait_until(health: Health, limit_ms: u64) -> u64 {
    let start = device().now;
    loop {
        let before = device().now;
        background::poll();
        assert!(
            device().now - before <= 2 * MS,
            "a poll waits for the device"
        );
        if controller().recovery.health() == health && controller().io_q.fault().is_none()
            || controller().recovery.health() == health && health != Health::Ready
        {
            device().check_buffers();
            return (device().now - start) / MS;
        }
        assert!(
            device().now - start < limit_ms * MS,
            "no change to {health:?}: {:?}",
            device().events
        );
        // The desktop draws a frame.
        device().now += MS;
        device().tick();
    }
}

/// Runs one request to its end and returns the time in milliseconds.
fn transfer(
    disk: &OpenDisk,
    at: usize,
    data: &mut [u8],
    write: bool,
) -> (Result<(), &'static str>, u64) {
    let start = device().now;
    let mut cx = Context::from_waker(Waker::noop());
    let mut request = pin!(background::transfer(disk, at, data, write));
    loop {
        if let Poll::Ready(result) = request.as_mut().poll(&mut cx) {
            return (result, (device().now - start) / MS);
        }
        background::poll();
        device().now += MS / 4;
    }
}

fn write_bytes(index: usize, offset: u64, data: &[u8]) -> Result<(), &'static str> {
    let mut disk = OpenDisk::new(index)?;
    disk.write(offset, data)?;
    disk.flush()
}

/// A write of a page and its flush.
async fn save(page: usize, value: u8) -> Result<(), &'static str> {
    background::transfer(&OpenDisk::new(0)?, page * 4096, &mut [value; 4096], true).await
}

fn poll<T>(request: &mut Pin<&mut impl Future<Output = T>>) -> Poll<T> {
    request
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
}

fn read_page(page: usize) -> Result<u8, &'static str> {
    let mut data = [0; 4096];
    transfer(&OpenDisk::new(0)?, page * 4096, &mut data, false).0?;
    assert!(data.iter().all(|byte| *byte == data[0]));
    Ok(data[0])
}

fn save_page(page: usize, value: u8) -> Result<(), &'static str> {
    let result = transfer(&OpenDisk::new(0)?, page * 4096, &mut [value; 4096], true).0;
    if result.is_ok() {
        assert_eq!(device().disk[page * 4096], value, "saved without a flush");
    }
    result
}

fn works_again() {
    assert_eq!(read_page(3), Ok(4));
    assert_eq!(save_page(5, 0x77), Ok(()));
    assert_eq!(read_page(5), Ok(0x77));
}

#[test]
fn a_command_without_an_answer_ends_in_a_reset() {
    for opcode in [2, 1, 0] {
        let _machine = boot();
        device().hold = Some(opcode);
        let disk = OpenDisk::new(0).unwrap();
        let (result, waited) = transfer(&disk, 0, &mut [0x55; 4096], opcode != 2);
        assert_eq!(result, Err("NVMe command timeout"));
        let limit = if opcode == 0 { 10_000 } else { 5_000 };
        assert!(
            (limit..limit + 100).contains(&waited),
            "opcode {opcode}: {waited} ms"
        );
        assert!(device().held.is_some());
        // A synchronous request fails at once. It leaves the memory of the lost command alone.
        let start = device().now;
        assert!(read_bytes(0, 0, &mut [0; 512]).is_err());
        assert!(write_bytes(0, 0, &[9; 512]).is_err());
        assert!(device().now - start < 2 * MS);
        assert!(wait_until(Health::Ready, 26_000) >= 24_000);
        assert_eq!(
            device().events[1..],
            [Event::ResetStarted, Event::ResetDone]
        );
        assert!(matches!(device().events[0], Event::AbortSent(_)));
        works_again();
    }
}

#[test]
fn an_abort_that_works_needs_no_reset() {
    let _machine = boot();
    (device().hold, device().abort_works) = (Some(2), true);
    assert_eq!(read_page(0), Err("NVMe command timeout"));
    assert!(wait_until(Health::Ready, 100) < 10);
    assert_eq!(
        (device().resets, device().events.last()),
        (0, Some(&Event::Finished))
    );
    works_again();
}

#[test]
fn a_request_waits_for_a_short_recovery() {
    let _machine = boot();
    (device().hold, device().held_until) = (Some(2), device().now + 8_000 * MS);
    assert!(read_page(0).is_err());
    let mut data = [0; 4096];
    let (result, waited) = transfer(&OpenDisk::new(0).unwrap(), 4096, &mut data, false);
    assert_eq!((result, data[0]), (Ok(()), 2));
    assert!((2_900..3_100).contains(&waited), "{waited} ms");
}

/// The desktop works for this time and looks at the disk in each frame. Returns when the disk was silent first.
fn silent_after(ms: u64) -> Option<u64> {
    let start = device().now;
    let mut found = None;
    while device().now < start + ms * MS {
        background::poll();
        if disk::is_silent(0) {
            found.get_or_insert((device().now - start) / MS);
        } else {
            assert_eq!(found, None, "the disk gave no answer in this time");
        }
        device().now += MS;
        device().tick();
    }
    found
}

#[test]
fn a_disk_that_owes_an_answer_for_two_seconds_is_silent() {
    let _machine = boot();
    works_again();
    assert_eq!(silent_after(10_000), None, "a disk without work");
    // The silence starts with the command. It goes on after the limit of the command and during the abort.
    device().hold = Some(2);
    let mut read = Box::pin(async {
        background::transfer(&OpenDisk::new(0)?, 0, &mut [0; 4096], false).await
    });
    assert!(
        read.as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    let first = silent_after(29_000).unwrap();
    assert!((1_990..2_010).contains(&first), "{first} ms");
    assert_eq!(
        read.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Err("NVMe command timeout"))
    );
    wait_until(Health::Ready, 5_000);
    assert!(!disk::is_silent(0));
    works_again();

    // A slow answer ends the silence.
    (device().hold, device().held_until) = (Some(2), device().now + 3_000 * MS);
    assert_eq!(read_page(3), Ok(4));
    assert!(!disk::is_silent(0));
    // A removed disk is silent until it comes back.
    device().unplug();
    wait_until(Health::Removed, 3_000);
    assert!(silent_after(3_000).is_some());
    device().plug();
    wait_until(Health::Ready, 5_000);
    assert!(!disk::is_silent(0));
}

#[test]
fn a_slow_command_of_a_healthy_disk_causes_no_reset() {
    for (opcode, abort_works) in [(2, false), (2, true), (1, false), (0, false)] {
        let _machine = boot();
        let mut other = OpenDisk::new(0).unwrap();
        other.write(8192, &[7; 512]).unwrap();
        (device().hold, device().abort_works) = (Some(opcode), abort_works);
        device().held_until = device().now + 28_000 * MS;
        let (result, waited) = transfer(
            &OpenDisk::new(0).unwrap(),
            0,
            &mut [0x55; 4096],
            opcode != 2,
        );
        assert_eq!(result, Err("NVMe command timeout"));
        assert!(waited < 10_100, "{waited} ms");
        let waited = wait_until(Health::Ready, 26_000);
        assert_eq!(waited < 100, abort_works, "{waited} ms");
        assert!(matches!(
            device().events[..],
            [Event::AbortSent(_), Event::Finished]
        ));
        assert_eq!(device().resets, 0);
        // The early abort changes nothing for a guest with a write in the cache of the drive.
        other.flush().unwrap();
        assert_eq!(device().disk[8192], 7);
        works_again();
    }
}

#[test]
fn a_slow_flush_saves_the_data() {
    let _machine = boot();
    (device().hold, device().held_until) = (Some(0), device().now + 8_000 * MS);
    let mut saves = pin!(save(0, 0x55));
    assert!(poll(&mut saves).is_pending());
    // Another user waits on the desktop core, but not for the whole flush.
    let start = device().now;
    assert_eq!(
        read_bytes(0, 4096, &mut [0; 512]),
        Err("the NVMe disk is busy")
    );
    assert!(device().now - start < 5_100 * MS);
    let start = device().now;
    assert_eq!(
        read_bytes(0, 4096, &mut [0; 512]),
        Err("the NVMe disk is busy")
    );
    assert!(
        device().now - start < MS,
        "the desktop waits twice for one command"
    );
    let result = loop {
        if let Poll::Ready(result) = poll(&mut saves) {
            break result;
        }
        background::poll();
        device().now += MS;
    };
    assert_eq!((result, device().disk[0]), (Ok(()), 0x55));
    assert!(
        device().events.is_empty(),
        "the driver stops a healthy disk"
    );
    works_again();
    // The desktop core waits for its own flush too.
    (device().hold, device().held_until) = (Some(0), device().now + 4_000 * MS);
    write_bytes(0, 0, &[7; 512]).unwrap();
    assert!(device().disk[..512] == [7; 512] && device().events.is_empty());
}

#[test]
fn a_controller_that_never_stops_keeps_the_memory() {
    let _machine = boot();
    (device().hold, device().stops) = (Some(2), false);
    assert!(read_page(0).is_err());
    let (result, waited) = transfer(&OpenDisk::new(0).unwrap(), 0, &mut [0; 4096], false);
    assert!(
        result.is_err() && waited < 5_100,
        "{result:?} after {waited} ms"
    );
    wait_until(Health::Failed, 26_000);
    assert!(!device().bus_master() && device().resets == 0);
    let (result, waited) = transfer(&OpenDisk::new(0).unwrap(), 0, &mut [0; 4096], false);
    assert_eq!((result, waited), (Err("the NVMe controller failed"), 0));
    // The driver tries again later.
    device().stops = true;
    wait_until(Health::Ready, 20_000);
    works_again();
}

#[test]
fn a_fatal_status_ends_the_request_early() {
    let _machine = boot();
    // The controller cannot read its queue. It reports a fatal error.
    device().config[1] &= !4;
    let (result, waited) = transfer(&OpenDisk::new(0).unwrap(), 0, &mut [0; 4096], false);
    assert_eq!(result, Err("the NVMe controller stopped"));
    assert!(waited < 30, "{waited} ms");
    wait_until(Health::Ready, 100);
    assert_eq!(device().events, [Event::ResetStarted, Event::ResetDone]);
    works_again();
}

#[test]
fn an_idle_controller_with_a_fatal_status_recovers_before_the_next_request() {
    let _machine = boot();
    device().bar[7] |= 2;
    let start = device().now;
    while device().events.is_empty() {
        background::poll();
        device().now += MS;
    }
    assert!(device().now - start < 1_100 * MS);
    wait_until(Health::Ready, 100);
    works_again();
}

#[test]
fn a_removed_disk_fails_requests_and_returns() {
    for (gone, during) in [(u32::MAX, true), (0, true), (u32::MAX, false), (0, false)] {
        let _machine = boot();
        let mut old = OpenDisk::new(0).unwrap();
        old.write(0, &[1; 512]).unwrap();
        old.flush().unwrap();
        device().gone = gone;
        if during {
            device().hold = Some(1);
            let mut data = [0x55; 4096];
            let mut request = pin!(background::transfer(&old, 0, &mut data, true));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(request.as_mut().poll(&mut cx).is_pending());
            device().tick();
            assert!(device().held.is_some());
            device().unplug();
            let start = device().now;
            while request.as_mut().poll(&mut cx).is_pending() {
                background::poll();
            }
            assert!(device().now - start < 30 * MS);
        } else {
            device().unplug();
            let (result, waited) = transfer(&old, 0, &mut [0; 4096], false);
            assert!(
                result.is_err() && waited < 30,
                "{result:?} after {waited} ms"
            );
        }
        wait_until(Health::Removed, 100);
        assert_eq!(read_page(0), Err("the NVMe disk was removed"));
        assert!(read_bytes(0, 0, &mut [0; 512]).is_err());
        device().plug();
        wait_until(Health::Ready, 2_000);
        assert_eq!(
            device().events,
            [Event::Removed, Event::Returned, Event::ResetDone]
        );
        assert_eq!(
            device().config[22],
            0x2850,
            "the payload size limits are lost"
        );
        // An old mount must not write to the disk. Its view may be wrong.
        assert_eq!(old.write(0, &[1; 512]), Err("the disk was removed"));
        assert_eq!(old.read(0, &mut [0; 512]), Err("the disk was removed"));
        assert!(transfer(&old, 0, &mut [2; 4096], true).0.is_err());
        works_again();
    }
}

#[test]
fn a_disk_can_change_its_place_between_two_looks() {
    let _machine = boot();
    device().unplug();
    device().plug();
    // The new device has no address. The driver sees an old address without a device.
    assert!(read_page(0).is_err());
    wait_until(Health::Ready, 2_000);
    assert_eq!(
        device().events,
        [Event::Removed, Event::Returned, Event::ResetDone]
    );
    works_again();
}

#[test]
fn another_disk_in_the_slot_gets_no_request() {
    let _machine = boot();
    device().unplug();
    wait_until(Health::Removed, 2_000);
    device().serial = b"SERIAL-2            ";
    device().plug();
    device().commands.clear();
    wait_until(Health::Failed, 2_000);
    assert_eq!(
        device().events.last(),
        Some(&Event::Failed("another disk is in the slot"))
    );
    assert!(!device().bus_master());
    assert!(read_page(0).is_err() && write_bytes(0, 0, &[1; 512]).is_err());
    assert!(device().commands.is_empty());
}

#[test]
fn a_reset_between_a_write_and_its_flush_is_no_save() {
    let _machine = boot();
    let mut disk = OpenDisk::new(0).unwrap();
    let mut other = OpenDisk::new(0).unwrap();
    other.write(8192, &[7; 512]).unwrap();
    other.flush().unwrap();
    disk.write(0, &[9; 512]).unwrap();
    device().hold = Some(2);
    assert!(read_page(1).is_err());
    wait_until(Health::Ready, 26_000);
    // The reset dropped the write cache.
    assert_eq!(device().disk[0], 1);
    let lost = Err("a reset came between a write and its flush");
    assert_eq!(disk.flush(), lost);
    assert_eq!(disk.write(0, &[9; 512]), lost);
    assert_eq!(
        disk.flush(),
        lost,
        "the error stays until the disk is opened again"
    );
    // A user without open writes continues.
    other.write(8192, &[8; 512]).unwrap();
    other.flush().unwrap();
    assert_eq!(device().disk[8192], 8);
}

#[test]
fn synchronous_requests_have_a_bound_and_recover() {
    let _machine = boot();
    let mut sector = [0; 512];
    device().hold = Some(2);
    let start = device().now;
    assert_eq!(read_bytes(0, 0, &mut sector), Err("NVMe command timeout"));
    assert!(device().now - start < 5_010 * MS);
    assert!(read_bytes(0, 0, &mut sector).is_err());
    wait_until(Health::Ready, 26_000);
    read_bytes(0, 0, &mut sector).unwrap();
    assert_eq!(sector, [1; 512]);
    // A stopped controller ends the wait early.
    device().config[1] &= !4;
    let start = device().now;
    assert_eq!(
        write_bytes(0, 0, &[3; 512]),
        Err("the NVMe controller stopped")
    );
    assert!(device().now - start < 30 * MS);
    wait_until(Health::Ready, 2_000);
    write_bytes(0, 0, &[3; 512]).unwrap();
    assert_eq!(device().disk[..513], [&[3; 512][..], &[1]].concat());
}

#[test]
fn a_cancelled_request_keeps_its_memory_until_the_answer() {
    let _machine = boot();
    device().hold = Some(2);
    let mut cx = Context::from_waker(Waker::noop());
    let disk = OpenDisk::new(0).unwrap();
    {
        let mut data = [0; 4096];
        let mut request = pin!(background::transfer(&disk, 0, &mut data, false));
        assert!(request.as_mut().poll(&mut cx).is_pending());
    }
    // The next request waits for the command of the dropped one.
    let mut data = [6; 4096];
    let mut request = pin!(background::transfer(&disk, 4096, &mut data, true));
    assert!(request.as_mut().poll(&mut cx).is_pending());
    background::poll();
    assert!(request.as_mut().poll(&mut cx).is_pending());
    device().finish_held(0);
    assert!(background::poll());
    assert!(request.as_mut().poll(&mut cx).is_pending());
    while request.as_mut().poll(&mut cx).is_pending() {
        background::ready_before_idle();
    }
    assert_eq!(device().commands, [2, 1, 0]);
    assert_eq!(device().disk[4096], 6);
    assert!(device().events.is_empty());
}

/// The queue of the disk sends no interrupt, so the desktop core can sleep only when no answer comes soon.
#[test]
fn the_desktop_core_sleeps_only_without_an_answer() {
    let _machine = boot();
    device().look = 10_000;
    let disk = OpenDisk::new(0).unwrap();
    let mut sleeps = Vec::new();
    // An answer after 0.2 ms, an answer while other work runs, and one after 2 ms.
    for (wait, works) in [(200_000, false), (200_000, true), (2 * MS, false)] {
        let mut data = [0; 4096];
        let mut request = pin!(background::transfer(&disk, 3 * 4096, &mut data, false));
        (device().hold, device().held_until) = (Some(2), device().now + wait);
        assert!(poll(&mut request).is_pending());
        let mut slept = 0;
        if works {
            while !background::poll() {}
        }
        loop {
            if !background::ready_before_idle() {
                // The timer tick ends the sleep.
                device().now += 4 * MS;
                background::poll();
                slept += 1;
            }
            if let Poll::Ready(result) = poll(&mut request) {
                break result.unwrap();
            }
        }
        sleeps.push(slept);
        // The core looks one more time at most. Then it can rest.
        background::ready_before_idle();
        assert!(!background::ready_before_idle());
    }
    assert_eq!(sleeps, [0, 0, 1]);
}

/// Polls a job like the desktop. Each poll must be short.
fn finish(mut job: Job) -> (OpenDisk, Result<Vec<u8>, &'static str>, u64) {
    let start = device().now;
    loop {
        let before = device().now;
        let done = job.poll();
        assert!(
            device().now - before <= 2 * MS,
            "a guest request blocks the desktop"
        );
        if let Some((disk, result)) = done {
            return (disk, result, (device().now - start) / MS);
        }
        background::poll();
        device().now += MS;
        device().tick();
    }
}

#[test]
fn a_job_copies_any_range_in_several_commands() {
    let _machine = boot();
    let disk = OpenDisk::new(0).unwrap();
    // The first range is longer than one command. The second range has partial sectors.
    let ranges = vec![(4096, BOUNCE + 4096), (300, 1000)];
    let data: Vec<u8> = (0..BOUNCE + 5096).map(|i| (i % 251) as u8).collect();
    let before = device().disk.clone();
    let (disk, result, _) = finish(Job::write(disk, ranges.clone(), data.clone()));
    assert_eq!(result, Ok(vec![]));
    assert_eq!(device().commands, [1, 1, 2, 1]);
    assert!(device().disk == before, "the write needs no flush");
    let (disk, result, _) = finish(Job::flush(disk));
    assert_eq!(result, Ok(vec![]));
    let mut expected = before;
    expected[4096..8192 + BOUNCE].copy_from_slice(&data[..BOUNCE + 4096]);
    expected[300..1300].copy_from_slice(&data[BOUNCE + 4096..]);
    assert!(device().disk == expected);
    assert!(finish(Job::read(disk, ranges)).1 == Ok(data));
    // A range past the end of the disk fails without a command.
    device().commands.clear();
    assert!(
        finish(Job::read(disk, vec![(SECTORS as u64 * 512 - 1, 2)]))
            .1
            .is_err()
    );
    assert!(device().commands.is_empty());
}

#[test]
fn a_lost_command_of_a_guest_never_blocks_the_desktop() {
    for opcode in [2, 1, 0] {
        let _machine = boot();
        let disk = OpenDisk::new(0).unwrap();
        device().hold = Some(opcode);
        let job = match opcode {
            2 => Job::read(disk, vec![(0, 4096)]),
            1 => Job::write(disk, vec![(0, 4096)], vec![9; 4096]),
            _ => Job::flush(disk),
        };
        let (_, result, waited) = finish(job);
        assert_eq!(result, Err("NVMe command timeout"));
        let limit = if opcode == 0 { 10_000 } else { 5_000 };
        assert!(
            (limit..limit + 100).contains(&waited),
            "opcode {opcode}: {waited} ms"
        );
        // The next request gets an error too. It does not block the desktop.
        let read = || Job::read(OpenDisk::new(0).unwrap(), vec![(4096, 512)]);
        let (_, result, waited) = finish(read());
        assert_eq!(result, Err("the NVMe controller is in recovery"));
        assert!((4_900..5_100).contains(&waited), "{waited} ms");
        wait_until(Health::Ready, 26_000);
        assert_eq!(finish(read()).1, Ok(vec![2; 512]));
    }
}

#[test]
fn a_job_without_a_wait_takes_no_time_of_any_turn() {
    let _machine = boot();
    device().hold = Some(1);
    device().look = 1_000;
    let time = |mut job: Job| {
        [0; 3].map(|_| {
            let before = device().now;
            assert!(job.poll().is_none());
            device().now - before
        })
    };
    let write = || Job::write(OpenDisk::new(0).unwrap(), vec![(0, 4096)], vec![9; 4096]);
    assert!(
        time(write().without_wait())
            .iter()
            .all(|turn| *turn < 10_000)
    );
    assert!(time(write()).iter().all(|turn| *turn >= 50_000));
}

#[test]
fn a_stopped_guest_leaves_its_write_to_the_driver() {
    let _machine = boot();
    device().hold = Some(1);
    let mut job = Job::write(OpenDisk::new(0).unwrap(), vec![(0, 4096)], vec![9; 4096]);
    assert!(job.poll().is_none());
    drop(job);
    // The next guest waits. The model checks the memory of the first write in this time.
    let mut next = Job::write(OpenDisk::new(0).unwrap(), vec![(4096, 4096)], vec![7; 4096]);
    assert!(next.poll().is_none());
    device().finish_held(0);
    let (disk, result, _) = finish(next);
    assert_eq!(result, Ok(vec![]));
    finish(Job::flush(disk)).1.unwrap();
    assert_eq!((device().disk[0], device().disk[4096]), (9, 7));
}

#[test]
fn a_reset_after_the_write_of_a_guest_fails_its_flush() {
    let _machine = boot();
    let mut job = Job::write(OpenDisk::new(0).unwrap(), vec![(0, 512)], vec![9; 512]);
    let (disk, result) = job.poll().unwrap();
    assert_eq!(result, Ok(vec![]));
    device().bar[7] |= 2;
    assert!(read_page(1).is_err());
    wait_until(Health::Ready, 2_000);
    assert_eq!(
        finish(Job::flush(disk)).1,
        Err("a reset came between a write and its flush")
    );
    assert_eq!(device().disk[0], 1);
}

#[test]
fn a_reset_before_the_guest_sees_the_end_of_its_write_fails_its_flush() {
    let _machine = boot();
    let mut job = Job::write(OpenDisk::new(0).unwrap(), vec![(0, 512)], vec![9; 512]);
    // The device holds the write until the desktop looks away.
    device().hold = Some(1);
    assert!(job.poll().is_none());
    device().finish_held(0);
    assert!(background::poll());
    device().bar[7] |= 2;
    background::wake();
    while device().resets == 0 {
        background::poll();
        device().now += MS;
    }
    wait_until(Health::Ready, 2_000);
    let (disk, result, _) = finish(job);
    assert_eq!(result, Ok(vec![]));
    assert_eq!(
        finish(Job::flush(disk)).1,
        Err("a reset came between a write and its flush")
    );
}

/// The desktop works on a read of the image until the guest gets the reply. Returns the reply, its
/// time and the longest turn of the desktop in milliseconds.
fn read_image(channel: &ApBlkChannel) -> (blk_channel::Reply, u64, u64) {
    let (start, mut longest) = (device().now, 0);
    channel.submit(Request::Read(4096, 512));
    loop {
        let before = device().now;
        channel.service_once(&mut GuestDiskFile);
        longest = longest.max((device().now - before) / MS);
        if let Some(reply) = channel.take_reply() {
            return (reply, (device().now - start) / MS, longest);
        }
        background::poll();
        device().now += MS;
        device().tick();
    }
}

#[test]
fn a_read_of_the_guest_image_waits_for_a_short_recovery() {
    // The first read meets the stopped controller, or it comes during the recovery.
    for during in [false, true] {
        let _machine = boot();
        let channel = ApBlkChannel::new();
        device().config[1] &= !4;
        if during {
            assert!(read_bytes(0, 0, &mut [0; 512]).is_err());
        }
        let (reply, waited, longest) = read_image(&channel);
        assert_eq!(reply, Ok(vec![2; 512].into()));
        assert!(waited < 200 && longest < 30, "{waited} ms, {longest} ms");
        assert_eq!(device().events, [Event::ResetStarted, Event::ResetDone]);
    }
}

#[test]
fn a_read_of_the_guest_image_has_a_bound() {
    let _machine = boot();
    let channel = ApBlkChannel::new();
    // The drive never answers this read. The driver waits 25 s after the abort.
    (device().hold, device().abort_works) = (Some(2), false);
    let (reply, waited, longest) = read_image(&channel);
    assert_eq!(reply, Err(()));
    assert!((10_000..10_100).contains(&waited), "{waited} ms");
    // A turn of the desktop waits 1 ms.
    assert!(longest <= 2, "{longest} ms");
    // The next read has its own limit.
    let (reply, waited, longest) = read_image(&channel);
    assert_eq!(reply, Err(()));
    assert!(
        (5_000..5_100).contains(&waited) && longest <= 2,
        "{waited} ms, {longest} ms"
    );
    wait_until(Health::Ready, 26_000);
    assert_eq!(read_image(&channel).0, Ok(vec![2; 512].into()));
}

#[test]
fn a_closed_guest_leaves_no_read_of_its_image() {
    let _machine = boot();
    let channel = ApBlkChannel::new();
    device().config[1] &= !4;
    channel.submit(Request::Read(4096, 512));
    assert!(!channel.service_once(&mut GuestDiskFile));
    // The guest closes while its read waits. A new guest gets the channel during the recovery.
    channel.abort();
    assert_eq!(channel.take_reply(), Some(Err(())));
    channel.reset();
    assert!(!channel.service_once(&mut GuestDiskFile) && !channel.has_reply());
    channel.submit(Request::Read(8192, 512));
    while !channel.service_once(&mut GuestDiskFile) {
        background::poll();
        device().now += MS;
        device().tick();
    }
    assert_eq!(channel.take_reply(), Some(Ok(vec![3; 512].into())));
    // The drive got only the read of the new guest.
    assert_eq!(device().commands, [2]);
}

#[test]
fn only_a_read_of_the_image_runs_again() {
    for request in [|| Request::Write(0, vec![9; 4096]), || Request::Flush] {
        let _machine = boot();
        let channel = ApBlkChannel::new();
        let mut volume = home().unwrap();
        // The image accepts no change, also during a recovery.
        device().config[1] &= !4;
        assert!(read_bytes(0, 0, &mut [0; 512]).is_err());
        channel.submit(request());
        assert!(channel.service_once(&mut GuestDiskFile));
        assert_eq!(channel.take_reply(), Some(Err(())));
        wait_until(Health::Ready, 200);
        // The home loses its request with the controller.
        device().config[1] &= !4;
        channel.submit(request());
        while !channel.service_volume_once(&mut volume) {
            background::poll();
            device().now += MS;
            device().tick();
        }
        assert_eq!(channel.take_reply(), Some(Err(())));
        wait_until(Health::Ready, 200);
        assert!(!channel.service_volume_once(&mut volume) && volume.failed());
        assert_eq!((device().commands.len(), device().disk[DATA]), (0, 3));
        let _ = close(volume);
    }
}

fn id() -> Id {
    Id::parse("07070707070707070707070707070707").unwrap()
}

/// The volume starts at the second page of the disk. A page with its header lies before the data.
fn home() -> Result<Volume, &'static str> {
    Volume::new(
        id(),
        VolumeBacking::Range(VolumeRange {
            disk: 0,
            base_byte: 4096,
            len: 64 * 1024,
        }),
    )
}
const DATA: usize = 8192;

/// The desktop runs a request of the guest to its end.
fn guest_request(home: &mut Volume, request: Request) {
    let (disk, result, _) = finish(home.start(request).unwrap());
    home.finish(disk, result.is_ok());
    result.unwrap();
}

/// Closes the volume and starts the program again. Each turn of the desktop must be short. Returns
/// the time from the close to the free volume and the error of the new start.
fn close(home_volume: Volume) -> (u64, Result<(), &'static str>) {
    let start = device().now;
    drop(home_volume);
    assert!(
        device().now - start <= 2 * MS,
        "the close waits for the disk"
    );
    let mut next = pin!(guest_volume::closed(id()));
    let mut answer = None;
    loop {
        if answer.is_none()
            && let Poll::Ready(result) = next.as_mut().poll(&mut Context::from_waker(Waker::noop()))
        {
            answer = Some(result);
        }
        match home() {
            Ok(_) => return ((device().now - start) / MS, answer.unwrap_or(Ok(()))),
            Err(error) => assert_eq!(error, "Linux home already in use"),
        }
        assert_ne!(
            answer,
            Some(Ok(())),
            "the new start does not wait for the last flush"
        );
        assert!(
            device().now - start < 60_000 * MS,
            "the volume stays closed"
        );
        let before = device().now;
        background::poll();
        guest_volume::poll_closing();
        assert!(
            device().now - before <= 4 * MS,
            "the last flush blocks the desktop"
        );
        device().now += MS;
        device().tick();
    }
}

#[test]
fn a_closed_volume_writes_its_data_before_a_new_program_gets_it() {
    let _machine = boot();
    let mut volume = home().unwrap();
    guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
    assert_eq!(device().disk[DATA], 3);
    // The drive takes 40 ms for the flush.
    (device().hold, device().held_until) = (Some(0), device().now + 40 * MS);
    let (waited, answer) = close(volume);
    assert!((40..60).contains(&waited), "{waited} ms");
    assert_eq!(answer, Ok(()));
    assert_eq!(device().disk[DATA], 9);
    assert_eq!(device().commands, [1, 0]);
}

#[test]
fn a_volume_without_new_data_needs_no_flush() {
    let _machine = boot();
    let mut volume = home().unwrap();
    guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
    guest_request(&mut volume, Request::Flush);
    assert_eq!(close(volume), (0, Ok(())));
    assert_eq!(device().commands, [1, 0]);
    // The start of a program reads the volume and closes it again.
    let mut volume = home().unwrap();
    volume.superblock_fingerprint();
    drop(volume);
    drop(home().unwrap());
    assert_eq!(device().commands, [1, 0, 2]);
}

#[test]
fn a_volume_closes_during_a_lost_request() {
    for (opcode, earlier) in [(2, true), (1, true), (0, true), (1, false)] {
        let _machine = boot();
        let mut volume = home().unwrap();
        if earlier {
            guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
        }
        device().hold = Some(opcode);
        let request = match opcode {
            2 => Request::Read(8192, 4096),
            1 => Request::Write(4096, vec![8; 4096]),
            _ => Request::Flush,
        };
        let mut job = volume.start(request).unwrap();
        assert!(job.poll().is_none());
        drop(job);
        // The reset drops the cache of the drive. The volume is free after that.
        let (waited, answer) = close(volume);
        assert!(
            (27_900..36_000).contains(&waited),
            "opcode {opcode}: {waited} ms"
        );
        assert_eq!(
            answer,
            Err("the last program still saves its files to this Linux home")
        );
        assert_eq!(device().resets, 1);
        wait_until(Health::Ready, 2_000);
        let mut volume = home().unwrap();
        guest_request(&mut volume, Request::Write(0, vec![5; 4096]));
        assert_eq!(close(volume).1, Ok(()));
        assert_eq!(device().disk[DATA], 5);
    }
}

#[test]
fn a_volume_closes_during_a_slow_request() {
    for opcode in [2, 1, 0] {
        for seconds in [1, 8, 20] {
            let _machine = boot();
            let mut volume = home().unwrap();
            guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
            (device().hold, device().held_until) =
                (Some(opcode), device().now + seconds * 1000 * MS);
            let request = match opcode {
                2 => Request::Read(8192, 4096),
                1 => Request::Write(4096, vec![8; 4096]),
                _ => Request::Flush,
            };
            let mut job = volume.start(request).unwrap();
            assert!(job.poll().is_none());
            drop(job);
            let (waited, answer) = close(volume);
            assert!(
                (seconds * 1000 - 5..seconds * 1000 + 50).contains(&waited),
                "{waited} ms"
            );
            assert_eq!(answer.is_ok(), seconds < 10);
            assert_eq!(
                (device().resets, device().disk[DATA]),
                (0, 9),
                "opcode {opcode}"
            );
        }
    }
}

#[test]
fn a_snapshot_saves_the_volume_without_blocking_the_desktop() {
    for lost in [false, true] {
        let _machine = boot();
        let mut volume = home().unwrap();
        guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
        let until = if lost {
            u64::MAX
        } else {
            device().now + 40 * MS
        };
        (device().hold, device().held_until) = (Some(0), until);
        let mut save = Box::pin(volume.save());
        let fingerprint = loop {
            let before = device().now;
            let done = save.as_mut().poll(&mut Context::from_waker(Waker::noop()));
            assert!(
                device().now - before <= 2 * MS,
                "a snapshot blocks the desktop"
            );
            if let Poll::Ready(fingerprint) = done {
                break fingerprint;
            }
            background::poll();
            device().now += MS;
            device().tick();
        };
        drop(save);
        assert_eq!(fingerprint.is_none(), lost);
        assert_eq!(device().disk[DATA], if lost { 3 } else { 9 });
        let _ = close(volume);
    }
}

#[test]
fn a_program_that_closes_during_the_save_gets_no_snapshot() {
    for closes in [false, true] {
        let _machine = boot();
        let mut volume = home().unwrap();
        guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
        // The flush takes 40 ms. The program closes after 20 ms.
        let start = device().now;
        (device().hold, device().held_until) = (Some(0), start + 40 * MS);
        let mut save =
            Box::pin(volume.save_for_snapshot(|| closes && device().now >= start + 20 * MS));
        let fingerprint = loop {
            if let Poll::Ready(found) = save.as_mut().poll(&mut Context::from_waker(Waker::noop()))
            {
                break found;
            }
            background::poll();
            device().now += MS;
            device().tick();
        };
        drop(save);
        assert_eq!(fingerprint.is_none(), closes);
        // The data is safe in both cases.
        assert_eq!(device().disk[DATA], 9);
        let _ = close(volume);
    }
}

#[test]
fn a_removed_disk_closes_its_volume() {
    let _machine = boot();
    let mut volume = home().unwrap();
    guest_request(&mut volume, Request::Write(0, vec![9; 4096]));
    device().unplug();
    let (waited, answer) = close(volume);
    assert!(waited < 2_000, "{waited} ms");
    assert_eq!(answer, Ok(()));
}

#[test]
fn a_read_never_gives_the_device_the_buffer_of_the_caller() {
    let _machine = boot();
    #[repr(align(4096))]
    struct Page([u8; 4096]);
    let mut page = Page([0; 4096]);
    device().hold = Some(2);
    let target = page.0.as_mut_ptr() as u64;
    assert!(read_bytes_phys(0, 0, target, 4096).is_err());
    let held = device().held.as_ref().unwrap();
    assert_eq!(held.cmd.prp1, controller().bounce_phys);
    wait_until(Health::Ready, 26_000);
    assert_eq!(page.0, [0; 4096], "the late data reached the caller");
}

#[test]
fn an_unaligned_write_keeps_both_edges() {
    let _machine = boot();
    write_bytes(0, 511, &[0x33; 2]).unwrap();
    assert_eq!(device().disk[510..514], [1, 0x33, 0x33, 1]);
    assert_eq!(device().commands, [2, 1, 0]);
}

#[test]
fn the_page_list_covers_the_last_page_within_the_transfer_limit() {
    let _machine = boot();
    let ctrl = controller();
    let bounce = ctrl.bounce_phys;
    let cmd = ctrl.transfer_command(1, 512, 0, 9, false).unwrap();
    assert_eq!(cmd.prp2, bounce + 4096);
    let cmd = ctrl.transfer_command(1, 512, 1 << 32, 17, false).unwrap();
    assert_eq!((cmd.cdw10, cmd.cdw11, cmd.cdw12), (0, 1, 16));
    assert_eq!(cmd.prp2, ctrl.prp_list_phys);
    let list = unsafe { std::slice::from_raw_parts(ctrl.prp_list_phys as *const u64, 3) };
    assert_eq!(list, [bounce + 4096, bounce + 8192, 0]);
    assert!(ctrl.transfer_command(1, 4096, 0, 33, false).is_err());
    assert!(ctrl.transfer_command(1, 4096, 0, 0, false).is_err());
}

/// Polls one cooperative admin Get Log Page command to completion. Every desktop poll must be short.
fn run_admin_log(lid: u8, len: usize) -> (Result<Vec<u8>, &'static str>, u64) {
    let start = device().now;
    let mut cx = Context::from_waker(Waker::noop());
    let mut req = pin!(background::admin_log(0, lid, len));
    loop {
        let before = device().now;
        let done = req.as_mut().poll(&mut cx);
        assert!(
            device().now - before <= 2 * MS,
            "an admin log poll blocks the desktop"
        );
        if let Poll::Ready(result) = done {
            return (result, (device().now - start) / MS);
        }
        background::poll();
        device().now += MS;
        device().tick();
    }
}

fn fill_sample_logs() {
    let d = device();
    d.smart_log = [0; 512];
    let temp_k = (273u16 + 42).to_le_bytes();
    d.smart_log[1..3].copy_from_slice(&temp_k);
    d.smart_log[3] = 100; // spare
    d.smart_log[4] = 10; // threshold
    d.smart_log[5] = 3; // wear
    d.error_log = [0; 1024];
    d.error_log[0..8].copy_from_slice(&1u64.to_le_bytes()); // error count
    d.error_log[16..24].copy_from_slice(&0x1234u64.to_le_bytes()); // failing LBA
}

#[test]
fn admin_log_reads_smart_and_error_log_without_blocking() {
    let _machine = boot();
    fill_sample_logs();
    let expected_smart = device().smart_log.to_vec();
    let expected_err = device().error_log.to_vec();
    let start = device().now;
    (device().hold_admin, device().held_admin_until) = (Some(2), start + 600 * MS);
    let mut cx = Context::from_waker(Waker::noop());
    let mut smart_fut = pin!(background::admin_log(0, 0x02, 512));
    assert!(smart_fut.as_mut().poll(&mut cx).is_pending());
    assert!(device().now - start <= 2 * MS);
    // Normal disk I/O completes immediately while the slow admin log is in flight.
    assert_eq!(read_page(2), Ok(3));
    assert_eq!(save_page(4, 0x6A), Ok(()));
    assert_eq!(read_page(4), Ok(0x6A));
    assert!(device().now - start < 100 * MS);
    let smart = loop {
        let before = device().now;
        if let Poll::Ready(res) = smart_fut.as_mut().poll(&mut cx) {
            break res;
        }
        assert!(device().now - before <= 2 * MS);
        background::poll();
        device().now += MS;
        device().tick();
    };
    assert_eq!(smart, Ok(expected_smart));
    assert!(((device().now - start) / MS) >= 595);
    assert_eq!(run_admin_log(0x01, 1024).0, Ok(expected_err));
    assert_eq!(device().resets, 0);
}

#[test]
fn a_lost_admin_command_times_out_keeps_dma_safe_and_heals_late() {
    let _machine = boot();
    fill_sample_logs();
    let expected_smart = device().smart_log.to_vec();
    let start = device().now;
    (device().hold_admin, device().held_admin_until) = (Some(2), start + 5_000 * MS);
    let (res, waited) = run_admin_log(0x02, 512);
    assert_eq!(res, Err("NVMe command timeout"));
    assert!((2_000..2_100).contains(&waited), "{waited} ms");
    assert_eq!(device().resets, 0);
    // I/O keeps working while the admin queue has an abandoned command.
    works_again();
    // Another admin log fails immediately without reusing admin DMA memory.
    let (res2, waited2) = run_admin_log(0x01, 1024);
    assert_eq!(res2, Err("the NVMe controller accepts no admin command"));
    assert!(waited2 < 5, "{waited2} ms");
    // Once the late admin completion arrives, the admin queue heals without a reset.
    device().now = start + 5_050 * MS;
    device().tick();
    assert_eq!(run_admin_log(0x02, 512).0, Ok(expected_smart));
    assert_eq!(device().resets, 0);
}

#[test]
fn a_cancelled_admin_log_keeps_its_buffer_until_completion() {
    let _machine = boot();
    fill_sample_logs();
    let expected_err = device().error_log.to_vec();
    device().hold_admin = Some(2);
    let mut cx = Context::from_waker(Waker::noop());
    {
        let mut req = pin!(background::admin_log(0, 0x02, 512));
        assert!(req.as_mut().poll(&mut cx).is_pending());
    }
    // A second admin log waits for the dropped command instead of reusing its buffer.
    let mut next = pin!(background::admin_log(0, 0x01, 1024));
    assert!(next.as_mut().poll(&mut cx).is_pending());
    background::poll();
    assert!(next.as_mut().poll(&mut cx).is_pending());
    device().finish_held_admin(0);
    assert!(background::poll());
    let done = loop {
        if let Poll::Ready(res) = next.as_mut().poll(&mut cx) {
            break res;
        }
        background::poll();
        device().now += MS;
        device().tick();
    };
    assert_eq!(done, Ok(expected_err));
    assert!(device().events.is_empty());
}

#[test]
fn an_admin_log_defers_while_an_io_command_is_slow() {
    // Subcase A: I/O takes 1.5 s (slow but healthy) — admin_log defers until I/O finishes, then succeeds.
    {
        let _machine = boot();
        fill_sample_logs();
        let expected_smart = device().smart_log.to_vec();
        let start = device().now;
        (device().hold, device().held_until) = (Some(2), start + 1_500 * MS);
        let disk = OpenDisk::new(0).unwrap();
        let mut buf = [0u8; 4096];
        let mut cx = Context::from_waker(Waker::noop());
        let mut io_req = pin!(background::transfer(&disk, 0, &mut buf, false));
        assert!(io_req.as_mut().poll(&mut cx).is_pending());
        // Advance past SLOW_IO_LIMIT (500 ms) and try to start an admin log.
        device().now = start + 600 * MS;
        device().tick();
        device().hold_admin = Some(2);
        let mut admin_req = pin!(background::admin_log(0, 0x02, 512));
        assert!(admin_req.as_mut().poll(&mut cx).is_pending());
        device().tick();
        assert!(
            device().held_admin.is_none(),
            "admin command started while I/O was slow"
        );
        device().hold_admin = None;
        // Once the slow I/O finishes at +1500 ms, admin_log submits and completes cleanly.
        let mut io_done = None;
        let mut admin_done = None;
        while io_done.is_none() || admin_done.is_none() {
            background::poll();
            if io_done.is_none()
                && let Poll::Ready(res) = io_req.as_mut().poll(&mut cx)
            {
                io_done = Some(res);
            }
            if admin_done.is_none()
                && let Poll::Ready(res) = admin_req.as_mut().poll(&mut cx)
            {
                admin_done = Some(res);
            }
            device().now += MS;
            device().tick();
        }
        assert_eq!(io_done, Some(Ok(())));
        assert_eq!(admin_done, Some(Ok(expected_smart)));
    }
    // Subcase B: I/O is lost (times out at +5000 ms) — deferred admin_log never starts or delays recovery.
    {
        let _machine = boot();
        fill_sample_logs();
        let start = device().now;
        device().hold = Some(2);
        let disk = OpenDisk::new(0).unwrap();
        let mut buf = [0u8; 4096];
        let mut cx = Context::from_waker(Waker::noop());
        let mut io_req = pin!(background::transfer(&disk, 0, &mut buf, false));
        assert!(io_req.as_mut().poll(&mut cx).is_pending());
        device().now = start + 600 * MS;
        device().tick();
        device().hold_admin = Some(2);
        let mut admin_req = pin!(background::admin_log(0, 0x02, 512));
        assert!(admin_req.as_mut().poll(&mut cx).is_pending());
        device().tick();
        assert!(
            device().held_admin.is_none(),
            "admin command started while I/O was slow"
        );
        let mut io_done = None;
        let mut admin_done = None;
        while io_done.is_none() || admin_done.is_none() {
            background::poll();
            if io_done.is_none()
                && let Poll::Ready(res) = io_req.as_mut().poll(&mut cx)
            {
                io_done = Some(res);
            }
            if admin_done.is_none()
                && let Poll::Ready(res) = admin_req.as_mut().poll(&mut cx)
            {
                admin_done = Some(res);
            }
            device().now += MS;
            device().tick();
        }
        assert_eq!(io_done, Some(Err("NVMe command timeout")));
        assert_eq!(
            admin_done,
            Some(Err("the NVMe controller accepts no admin command"))
        );
        assert!(device().held_admin.is_none());
        assert_eq!(device().hold_admin, Some(2));
        device().hold_admin = None;
        wait_until(Health::Ready, 26_000);
        assert!(matches!(device().events[0], Event::AbortSent(_)));
        assert_eq!(
            device().events[1..],
            [Event::ResetStarted, Event::ResetDone]
        );
        works_again();
    }
}

#[test]
fn a_lost_admin_command_during_io_fault_lets_recovery_reset() {
    let _machine = boot();
    fill_sample_logs();
    let expected_smart = device().smart_log.to_vec();
    let start = device().now;
    // Start both a lost I/O read and a lost admin log while I/O has just started (< SLOW_IO_LIMIT).
    device().hold = Some(2);
    device().hold_admin = Some(2);
    let disk = OpenDisk::new(0).unwrap();
    let mut buf = [0u8; 4096];
    let mut cx = Context::from_waker(Waker::noop());
    let mut io_req = pin!(background::transfer(&disk, 0, &mut buf, false));
    assert!(io_req.as_mut().poll(&mut cx).is_pending());
    let mut admin_req = pin!(background::admin_log(0, 0x02, 512));
    assert!(admin_req.as_mut().poll(&mut cx).is_pending());
    device().tick();
    assert!(device().held.is_some() && device().held_admin.is_some());
    let mut io_done = None;
    let mut admin_done = None;
    while io_done.is_none() || admin_done.is_none() {
        background::poll();
        if io_done.is_none()
            && let Poll::Ready(res) = io_req.as_mut().poll(&mut cx)
        {
            io_done = Some(res);
        }
        if admin_done.is_none()
            && let Poll::Ready(res) = admin_req.as_mut().poll(&mut cx)
        {
            admin_done = Some(res);
        }
        device().now += MS;
        device().tick();
    }
    assert_eq!(admin_done, Some(Err("NVMe command timeout")));
    assert_eq!(io_done, Some(Err("NVMe command timeout")));
    assert!((device().now - start) / MS < 5_100);
    // Because admin_q is already abandoned, abort() returns false and recovery resets the controller.
    wait_until(Health::Ready, 26_000);
    assert_eq!(device().events, [Event::ResetStarted, Event::ResetDone]);
    assert_eq!(run_admin_log(0x02, 512).0, Ok(expected_smart));
    works_again();
}

#[test]
fn a_stopped_controller_ends_admin_log_early() {
    // Case 1: controller reports fatal status while an admin log is submitted.
    {
        let _machine = boot();
        fill_sample_logs();
        let expected_smart = device().smart_log.to_vec();
        device().config[1] &= !4;
        let (res, waited) = run_admin_log(0x02, 512);
        assert_eq!(res, Err("the NVMe controller stopped"));
        assert!(waited < 30, "{waited} ms");
        wait_until(Health::Ready, 200);
        assert_eq!(device().events, [Event::ResetStarted, Event::ResetDone]);
        assert_eq!(run_admin_log(0x02, 512).0, Ok(expected_smart));
        works_again();
    }
    // Case 2: disk is unplugged while an admin log is in flight.
    {
        let _machine = boot();
        fill_sample_logs();
        let expected_smart = device().smart_log.to_vec();
        device().hold_admin = Some(2);
        let mut cx = Context::from_waker(Waker::noop());
        let mut req = pin!(background::admin_log(0, 0x02, 512));
        assert!(req.as_mut().poll(&mut cx).is_pending());
        device().tick();
        assert!(device().held_admin.is_some());
        device().unplug();
        let start = device().now;
        let res = loop {
            if let Poll::Ready(res) = req.as_mut().poll(&mut cx) {
                break res;
            }
            background::poll();
            device().now += MS;
            device().tick();
        };
        assert_eq!(res, Err("the NVMe controller stopped"));
        assert!(
            device().now - start < 30 * MS,
            "{} ms",
            (device().now - start) / MS
        );
        wait_until(Health::Removed, 200);
        device().plug();
        wait_until(Health::Ready, 2_000);
        assert_eq!(
            device().events,
            [Event::Removed, Event::Returned, Event::ResetDone]
        );
        assert_eq!(run_admin_log(0x02, 512).0, Ok(expected_smart));
        works_again();
    }
}

/// The bytes of a piece of the disk after the start. [`works_again`] changes the piece 0.
fn is_piece(answer: &Piece, piece: usize) -> bool {
    let first = piece * BOUNCE / 4096;
    answer.bytes().len() == BOUNCE
        && answer
            .bytes()
            .iter()
            .enumerate()
            .all(|(i, byte)| *byte == ((first + i / 4096) % 200) as u8 + 1)
}

const PIECES: usize = SECTORS * 512 / BOUNCE;

fn stream() -> Stream {
    Stream::new(OpenDisk::new(0).unwrap())
}

/// The piece of read `i` in [`send`].
fn piece_of(i: usize) -> usize {
    1 + i % (PIECES - 1)
}

/// Sends as many reads as the driver takes now.
fn send(stream: &mut Stream, urgent: bool) -> Vec<Ticket> {
    let mut tickets = Vec::new();
    while let Some(ticket) = stream
        .read((piece_of(tickets.len()) * BOUNCE) as u64, BOUNCE, urgent)
        .unwrap()
    {
        tickets.push(ticket);
        assert!(
            tickets.len() <= 32,
            "the driver takes requests without an end"
        );
    }
    // The device sees the last command.
    device().tick();
    tickets
}

/// The time goes on, and the desktop polls the driver.
fn pass(ms: u64) {
    let end = device().now + ms * MS;
    while device().now < end {
        background::poll();
        device().now += MS;
        device().tick();
    }
    background::poll();
    device().check_buffers();
}

fn all_failed(tickets: &mut [Ticket], error: &str) {
    for ticket in tickets {
        assert_eq!(
            ticket.poll().map(|answer| answer.map(|_| ())),
            Some(Err(error))
        );
        assert!(ticket.poll().is_none(), "a ticket gives two answers");
    }
}

fn bulk_works() {
    device().collect = false;
    let mut stream = stream();
    let mut ticket = stream
        .read(BOUNCE as u64, BOUNCE, true)
        .unwrap()
        .expect("no place is free");
    pass(20);
    assert!(is_piece(&ticket.poll().unwrap().unwrap(), 1));
    works_again();
}

#[test]
fn many_reads_run_at_one_time_and_end_in_any_order() {
    let _machine = boot();
    device().collect = true;
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    assert_eq!(
        (tickets.len(), device().waiting.len(), stream.most()),
        (PLACES, PLACES, PLACES)
    );
    // A guest does not wait for them.
    works_again();
    assert!(tickets.iter_mut().all(|ticket| ticket.poll().is_none()));
    for at in [15, 0, 7, 7, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] {
        device().answer(at, 0);
    }
    background::poll();
    for (i, ticket) in tickets.iter_mut().enumerate() {
        assert!(
            is_piece(&ticket.poll().unwrap().unwrap(), piece_of(i)),
            "read {i}"
        );
    }
    assert_eq!((device().resets, device().events.len()), (0, 0));
    drop(tickets);
    bulk_works();
}

#[test]
fn a_short_read_uses_one_or_two_pages() {
    let _machine = boot();
    let mut stream = stream();
    for len in [512, 4096, 6 * 512, 8192, 12288] {
        let mut ticket = stream.read(8192, len, true).unwrap().unwrap();
        background::poll();
        let answer = ticket.poll().unwrap().unwrap();
        assert_eq!(answer.bytes().len(), len);
        assert!(
            answer
                .bytes()
                .iter()
                .enumerate()
                .all(|(i, byte)| *byte == (2 + i / 4096) as u8 + 1)
        );
    }
    for (at, len) in [
        (100, 512),
        (0, 100),
        (0, 0),
        (0, BOUNCE + 512),
        ((SECTORS * 512) as u64, 512),
    ] {
        assert!(stream.read(at, len, true).is_err(), "{at} {len}");
    }
}

#[test]
fn a_failed_read_leaves_the_other_ones() {
    let _machine = boot();
    device().collect = true;
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    device().answer(4, 2);
    device().answer(4, 0);
    background::poll();
    assert_eq!(
        tickets[4].poll().unwrap().map(|_| ()),
        Err("NVMe command failed")
    );
    assert!(is_piece(&tickets[5].poll().unwrap().unwrap(), piece_of(5)));
    assert!(tickets[6].poll().is_none());
    assert_eq!(device().events, []);
}

/// A core copies the answer while the drive works on other commands.
#[test]
fn a_core_that_reads_an_answer_keeps_its_buffer() {
    let _machine = boot();
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    background::poll();
    let mut answers: Vec<Piece> = tickets
        .iter_mut()
        .map(|ticket| ticket.poll().unwrap().unwrap())
        .collect();
    drop(tickets);
    assert!(
        send(&mut stream, true).is_empty(),
        "the driver uses a buffer of another core"
    );
    // The load ends, and its last core still reads one answer. A reset comes, then the next load.
    let kept = answers.swap_remove(3);
    drop(answers);
    device().collect = true;
    let lost = send(&mut stream, true);
    assert_eq!(lost.len(), PLACES - 1);
    drop(lost);
    controller().io_q.retire();
    background::wake();
    wait_until(Health::Ready, 1_000);
    assert_eq!(device().resets, 1);
    device().disk.fill(0xEE);
    let next = send(&mut self::stream(), true);
    assert_eq!(next.len(), PLACES - 1);
    pass(3);
    while !device().waiting.is_empty() {
        device().answer(0, 0);
    }
    pass(3);
    assert!(
        is_piece(&kept, piece_of(3)),
        "a later read writes into the buffer of an answer"
    );
    drop((kept, next));
    background::poll();
    assert_eq!(send(&mut self::stream(), true).len(), PLACES);
}

#[test]
fn a_cancelled_load_leaves_its_buffers_to_the_drive() {
    let _machine = boot();
    device().collect = true;
    drop(send(&mut stream(), true));
    pass(10);
    let mut next = stream();
    assert!(
        send(&mut next, true).is_empty(),
        "the driver uses a buffer of the drive"
    );
    device().answer(9, 0);
    background::poll();
    let mut tickets = send(&mut next, true);
    assert_eq!(tickets.len(), 1);
    while !device().waiting.is_empty() {
        device().answer(0, 0);
    }
    background::poll();
    assert!(
        is_piece(&tickets[0].poll().unwrap().unwrap(), piece_of(0)),
        "a late answer reaches another load"
    );
    assert_eq!((device().resets, device().events.len()), (0, 0));
}

#[test]
fn a_stall_of_many_reads_is_one_fault() {
    let _machine = boot();
    device().collect = true;
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    pass(4_900);
    assert!(tickets.iter_mut().all(|ticket| ticket.poll().is_none()));
    pass(200);
    all_failed(&mut tickets, "NVMe command timeout");
    assert_eq!(device().events.len(), 1, "{:?}", device().events);
    assert!(matches!(device().events[0], Event::AbortSent(_)));
    // The recovery has a bound for the next user.
    assert!(stream.read(0, BOUNCE, true).unwrap().is_none());
    // The drive goes on. No reset is necessary.
    pass(3_000);
    while !device().waiting.is_empty() {
        assert_eq!(controller().recovery.health(), Health::Recovering);
        device().answer(0, 0);
        pass(1);
    }
    pass(1);
    assert_eq!(device().events.last(), Some(&Event::Finished));
    assert_eq!(device().resets, 0);
    bulk_works();
}

#[test]
fn an_abort_ends_one_lost_read_of_many() {
    let _machine = boot();
    (device().collect, device().abort_works) = (true, true);
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    while device().waiting.len() > 1 {
        device().answer(1, 0);
        pass(300);
    }
    pass(600);
    // Each answer of an older command starts the time again. The first one was the oldest all the time.
    all_failed(&mut tickets[..1], "NVMe command timeout");
    pass(10);
    assert_eq!((device().waiting.len(), device().resets), (0, 0));
    assert_eq!(device().events.last(), Some(&Event::Finished));
    bulk_works();
}

#[test]
fn a_reset_with_many_reads_ends_them_and_makes_both_queues_again() {
    let _machine = boot();
    device().collect = true;
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    pass(5_100);
    all_failed(&mut tickets, "NVMe command timeout");
    drop(tickets);
    // The device still writes into the old buffers directly before it stops. `tick` checks that nobody else did.
    device().stops = false;
    pass(26_000);
    assert!(
        device().events.contains(&Event::ResetStarted),
        "{:?}",
        device().events
    );
    assert_eq!((device().resets, device().waiting.len()), (0, PLACES));
    assert!(
        controller().bulk.is_busy(),
        "a buffer went back before the reset was done"
    );
    device().stops = true;
    wait_until(Health::Ready, 80_000);
    assert_eq!((device().resets, device().waiting.len()), (1, 0));
    bulk_works();
}

#[test]
fn a_lost_command_of_a_guest_ends_the_reads_at_the_reset() {
    let _machine = boot();
    device().hold = Some(2);
    let mut page = [0; 4096];
    assert_eq!(
        transfer(&OpenDisk::new(0).unwrap(), 0, &mut page, false).0,
        Err("NVMe command timeout")
    );
    pass(25_500);
    assert_eq!(device().resets, 1);

    device().collect = true;
    let mut tickets = send(&mut stream(), true);
    controller().io_q.retire();
    background::wake();
    pass(3);
    all_failed(&mut tickets, "the NVMe controller stopped");
    wait_until(Health::Ready, 1_000);
    bulk_works();
}

#[test]
fn a_removed_disk_ends_all_reads() {
    let _machine = boot();
    device().collect = true;
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    device().unplug();
    pass(30);
    all_failed(&mut tickets, "the NVMe controller stopped");
    assert_eq!(controller().recovery.health(), Health::Removed);
    assert!(
        controller().bulk.is_busy(),
        "the driver cannot know that the drive is idle"
    );
    assert_eq!(
        stream.read(0, BOUNCE, true).map(|_| ()),
        Err("the NVMe disk was removed")
    );
    device().plug();
    wait_until(Health::Ready, 5_000);
    assert_eq!(
        stream.read(0, BOUNCE, true).map(|_| ()),
        Err("the disk was removed")
    );
    bulk_works();
}

#[test]
fn a_wrong_answer_leads_to_a_reset_and_two_end_the_second_queue() {
    let _machine = boot();
    for round in 1..=2 {
        device().collect = true;
        let mut tickets = send(&mut stream(), true);
        (device().wrong_number, device().wrong_queue) = (round == 1, round == 2);
        device().answer(0, 0);
        background::poll();
        all_failed(&mut tickets, "unexpected NVMe completion");
        device().collect = false;
        wait_until(Health::Ready, 1_000);
        assert_eq!(device().resets, round);
        assert_eq!(controller().bulk.works, round == 1);
        if round == 1 {
            bulk_works();
        }
    }
    one_after_the_other();
}

/// The store works without the second queue, with one request at a time.
fn one_after_the_other() {
    let mut stream = stream();
    let mut tickets = send(&mut stream, true);
    assert_eq!((tickets.len(), stream.most()), (1, 1));
    for _ in 0..20 {
        assert!(
            device().waiting.is_empty(),
            "a controller without a second queue got a command in it"
        );
        background::poll();
        if let Some(answer) = tickets[0].poll() {
            assert!(is_piece(&answer.unwrap(), piece_of(0)));
            drop(tickets);
            assert_eq!(send(&mut stream, true).len(), 1);
            return works_again();
        }
    }
    panic!("no answer in the first queue");
}

#[test]
fn a_controller_with_one_queue_does_one_read_after_the_other() {
    let _machine = boot_with(true);
    assert!(!controller().bulk.works);
    one_after_the_other();
    // A reset asks again. The controller still has one queue.
    controller().io_q.retire();
    background::wake();
    wait_until(Health::Ready, 1_000);
    one_after_the_other();
}

#[test]
fn a_prefetch_leaves_the_drive_to_a_guest_but_never_stops() {
    let _machine = boot();
    device().collect = true;
    pass(10);
    let mut prefetch = stream();
    let few = send(&mut prefetch, false);
    assert_eq!(few.len(), PLACES_LATER);
    assert_eq!(send(&mut stream(), true).len(), PLACES - PLACES_LATER);
    drop(few);
    while !device().waiting.is_empty() {
        device().answer(0, 0);
    }
    background::poll();
    // A guest that reads all the time leaves one place.
    for _ in 0..20 {
        assert_eq!(read_page(3), Ok(4));
        let mut one = send(&mut prefetch, false);
        assert_eq!(one.len(), 1);
        assert_eq!(read_page(3), Ok(4));
        device().answer(0, 0);
        background::poll();
        assert!(is_piece(&one[0].poll().unwrap().unwrap(), piece_of(0)));
    }
}

#[test]
fn no_two_commands_have_the_same_number() {
    let _machine = boot();
    (device().collect, device().look) = (true, 1);
    let mut stream = stream();
    let mut oldest = stream.read(BOUNCE as u64, BOUNCE, true).unwrap().unwrap();
    for i in 0..66_000 {
        let page = i % 200;
        let mut ticket = stream.read(page as u64 * 4096, 512, true).unwrap().unwrap();
        device().tick();
        let numbers: Vec<u32> = device()
            .waiting
            .iter()
            .map(|held| held.cmd.cdw0 >> 16)
            .collect();
        assert!(
            numbers.len() == 2 && numbers[0] != numbers[1],
            "{numbers:?}"
        );
        device().answer(1, 0);
        background::poll();
        assert_eq!(ticket.poll().unwrap().unwrap().bytes()[0], page as u8 + 1);
    }
    device().answer(0, 0);
    background::poll();
    assert!(is_piece(&oldest.poll().unwrap().unwrap(), 1));
}

/// The disk place of write `i`.
fn place(i: usize) -> usize {
    (1 + i) * BOUNCE
}

fn try_write(stream: &mut Stream, i: usize, fill: u8) -> Result<Option<Ticket>, &'static str> {
    let Some(blank) = stream.blank()? else {
        return Ok(None);
    };
    let piece = blank.fill(&[fill; BOUNCE]);
    let ticket = stream.write(place(i) as u64, &piece, false);
    if device().present {
        device().tick();
    }
    ticket
}

/// Sends as many writes as the driver takes now.
fn send_writes(stream: &mut Stream, fill: u8) -> Vec<Ticket> {
    (0..PLACES)
        .map_while(|i| try_write(stream, i, fill).unwrap())
        .collect()
}

fn answer_all() {
    while !device().waiting.is_empty() {
        let last = device().waiting.len() - 1;
        device().answer(last, 0);
    }
    background::poll();
}

fn is_on_the_disk(i: usize, fill: u8) -> bool {
    device().disk[place(i)..place(i + 1)]
        .iter()
        .all(|byte| *byte == fill)
}

fn flush(stream: &mut Stream) -> Result<(), &'static str> {
    let mut cx = Context::from_waker(Waker::noop());
    let mut flush = pin!(stream.flush());
    loop {
        if let Poll::Ready(result) = flush.as_mut().poll(&mut cx) {
            return result;
        }
        pass(1);
    }
}

#[test]
fn some_writes_run_at_one_time_and_a_flush_brings_them_to_the_disk() {
    let _machine = boot();
    device().collect = true;
    pass(10);
    let mut stream = stream();
    let mut tickets = send_writes(&mut stream, 0xA5);
    let write_limit = PLACES_LATER.min(PLACES / 2);
    assert_eq!(
        (tickets.len(), device().waiting.len(), stream.most()),
        (write_limit, write_limit, write_limit)
    );
    assert!(tickets.iter_mut().all(|ticket| ticket.poll().is_none()));
    answer_all();
    assert!(
        tickets
            .iter_mut()
            .all(|ticket| ticket.poll().unwrap().is_ok())
    );
    assert!(!is_on_the_disk(0, 0xA5), "the test has no write cache");
    assert_eq!(flush(&mut stream), Ok(()));
    assert!(
        (0..write_limit).all(|i| is_on_the_disk(i, 0xA5)) && !is_on_the_disk(write_limit, 0xA5)
    );
    drop(tickets);
    device().collect = false;
    let mut short = stream.blank().unwrap().unwrap().fill(&[7; 1024]);
    let mut ticket = stream.write(4096, &short, true).unwrap().unwrap();
    pass(1);
    assert!(ticket.poll().unwrap().is_ok());
    assert_eq!(flush(&mut stream), Ok(()));
    assert!(device().disk[4096..5120] == [7; 1024] && device().disk[5120] == 2);
    short = stream.blank().unwrap().unwrap().fill(&[7; 100]);
    assert!(
        stream.write(4096, &short, true).is_err(),
        "a write of a part of a sector"
    );
}

/// A save ends, and the next one takes the same place on the disk. An old write must not come later.
#[test]
fn no_write_starts_before_the_end_of_a_lost_one() {
    let _machine = boot();
    device().collect = true;
    pass(10);
    let mut old = stream();
    let ticket = try_write(&mut old, 0, 1)
        .unwrap()
        .expect("no place is free");
    assert_eq!(bulk::has_lost_write(OpenDisk::new(0).unwrap()), Ok(false));
    drop((ticket, old));
    assert_eq!(bulk::has_lost_write(OpenDisk::new(0).unwrap()), Ok(true));
    let mut next = stream();
    pass(50);
    assert!(
        try_write(&mut next, 0, 2).unwrap().is_none(),
        "the drive can still do the old write later"
    );
    // A load does not wait for it.
    let mut load = next
        .read(place(5) as u64, BOUNCE, true)
        .unwrap()
        .expect("no place is free");
    device().tick();
    device().answer(1, 0);
    background::poll();
    assert!(load.poll().unwrap().is_ok());
    answer_all();
    assert_eq!(bulk::has_lost_write(OpenDisk::new(0).unwrap()), Ok(false));
    let mut ticket = try_write(&mut next, 0, 2)
        .unwrap()
        .expect("no place is free");
    answer_all();
    assert!(ticket.poll().unwrap().is_ok());
    assert_eq!(flush(&mut next), Ok(()));
    assert!(is_on_the_disk(0, 2));
}

#[test]
fn a_write_without_an_answer_blocks_the_next_one_until_the_reset() {
    let _machine = boot();
    device().collect = true;
    pass(10);
    let mut stream = stream();
    let mut tickets = send_writes(&mut stream, 1);
    pass(5_100);
    all_failed(&mut tickets, "NVMe command timeout");
    device().stops = false;
    for _ in 0..26 {
        pass(1_000);
        let answer = try_write(&mut stream, 0, 2).map(|ticket| ticket.is_some());
        let failed = controller().recovery.health() == Health::Failed;
        assert_eq!(
            answer,
            if failed {
                Err("the NVMe controller failed")
            } else {
                Ok(false)
            }
        );
    }
    assert_eq!(controller().recovery.health(), Health::Failed);
    assert!(
        controller().bulk.is_busy(),
        "a buffer went back before the reset was done"
    );
    (device().stops, device().collect) = (true, false);
    wait_until(Health::Ready, 80_000);
    assert_eq!(device().resets, 1);
    // The store has to begin again.
    assert!(try_write(&mut stream, 0, 2).is_err());
    let mut next = self::stream();
    let mut ticket = try_write(&mut next, 0, 2)
        .unwrap()
        .expect("no place is free");
    pass(1);
    assert!(ticket.poll().unwrap().is_ok());
    assert_eq!(flush(&mut next), Ok(()));
    assert!(is_on_the_disk(0, 2));
}

#[test]
fn nobody_waits_for_a_lost_write_of_a_removed_disk() {
    let _machine = boot();
    device().collect = true;
    pass(10);
    let mut stream = stream();
    drop(
        try_write(&mut stream, 0, 1)
            .unwrap()
            .expect("no place is free"),
    );
    let piece = stream.blank().unwrap().unwrap().fill(&[2; BOUNCE]);
    let disk = OpenDisk::new(0).unwrap();
    assert_eq!(bulk::has_lost_write(disk), Ok(true));
    device().unplug();
    pass(30);
    assert_eq!(controller().recovery.health(), Health::Removed);
    assert!(controller().bulk.is_busy());
    assert_eq!(bulk::has_lost_write(disk), Err("the NVMe disk was removed"));
    assert_eq!(
        stream.write(place(0) as u64, &piece, false).map(|_| ()),
        Err("the NVMe disk was removed")
    );
}

/// The drive answered the write, and the reset emptied its cache.
#[test]
fn a_flush_after_a_reset_does_not_confirm_the_earlier_writes() {
    let _machine = boot();
    let mut stream = stream();
    let mut ticket = try_write(&mut stream, 0, 1)
        .unwrap()
        .expect("no place is free");
    pass(1);
    assert!(ticket.poll().unwrap().is_ok());
    controller().io_q.retire();
    background::wake();
    wait_until(Health::Ready, 1_000);
    assert!(!is_on_the_disk(0, 1));
    assert_eq!(
        flush(&mut stream),
        Err("a reset came between a write and its flush")
    );
}

#[test]
fn a_save_leaves_half_of_the_buffers_to_the_loads() {
    let _machine = boot();
    device().collect = true;
    let mut save = stream();
    let blanks: Vec<_> = (0..=PLACES).map_while(|_| save.blank().unwrap()).collect();
    assert_eq!(blanks.len(), PLACES / 2);
    assert_eq!(send(&mut stream(), true).len(), PLACES / 2);
    drop(blanks);
    assert!(
        save.blank().unwrap().is_none(),
        "the load has the other half"
    );
}

#[test]
fn a_controller_with_one_queue_does_one_write_after_the_other() {
    let _machine = boot_with(true);
    let mut stream = stream();
    let mut tickets = send_writes(&mut stream, 9);
    assert_eq!((tickets.len(), stream.most()), (1, 1));
    pass(5);
    assert!((0..20).any(|_| {
        pass(1);
        tickets[0].poll().is_some_and(|answer| answer.is_ok())
    }));
    drop(tickets);
    assert_eq!(send_writes(&mut stream, 9).len(), 1);
    pass(5);
    assert_eq!(flush(&mut stream), Ok(()));
    assert!(is_on_the_disk(0, 9));
}

#[test]
fn only_a_namespace_that_cannot_be_read_counts_as_a_disk_that_did_not_start() {
    let mut reply = [0; 4096];
    let ok = Ok(0);
    // Many drives name more namespaces than they have.
    assert_eq!(controller::namespace(ok, &reply), Ok(None));
    assert_eq!(
        controller::namespace(Err(queue::NO_NAMESPACE), &reply),
        Ok(None)
    );
    assert_eq!(
        controller::namespace(Err("NVMe command timeout"), &reply),
        Err("NVMe command timeout")
    );
    reply[0] = 100;
    reply[130] = 12;
    assert_eq!(controller::namespace(ok, &reply), Ok(Some((4096, 100))));
    reply[130] = 13;
    assert!(
        controller::namespace(ok, &reply).is_err(),
        "nobody can look at sectors of 8 KiB"
    );
}
