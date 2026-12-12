//! Private page tables for one native program. The CPU activates these
//! mappings only for one bounded entry. All allocations belong to the run.
use crate::{cpu, idt, private_volume::PrivateFiles, sandbox, smp};
use alloc::alloc::{alloc_zeroed, dealloc};
use core::alloc::Layout;
use core::arch::asm;
use cranos_runtime::files;
use cranos_runtime::process::{self as abi, BASE, FRAME_CAP};

use core::sync::atomic::{AtomicUsize, Ordering};

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

pub fn allocated() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

const PAGE: usize = 4096;
const STACK: u64 = BASE + (66 << 20);
const STACK_LEN: usize = 2 << 20;
const EXCHANGE: u64 = BASE + (70 << 20);
const EXIT: u64 = BASE + PAGE as u64;
const USER: u64 = 4;
const WRITE: u64 = 2;
const PRESENT: u64 = 1;
const NX: u64 = 1 << 63;
const TABLE: u64 = PRESENT | USER | WRITE;
const MASK: u64 = 0x000f_ffff_ffff_f000;

struct Pages {
    address: usize,
    len: usize,
}

impl Pages {
    fn new(bytes: usize) -> Result<Self, String> {
        let len = bytes.next_multiple_of(PAGE);
        let layout = Layout::from_size_align(len, PAGE).map_err(|_| "invalid page count")?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("insufficient process memory".into());
        }
        ALLOCATED.fetch_add(len, Ordering::Relaxed);
        Ok(Self {
            address: ptr as usize,
            len,
        })
    }
    fn bytes(&mut self) -> &mut [u8] {
        // The allocator returns page-aligned identity-mapped kernel memory.
        // A user entry never runs while a slice into these pages is live.
        unsafe { core::slice::from_raw_parts_mut(self.address as *mut u8, self.len) }
    }
    fn page(&mut self) -> &mut [u64; 512] {
        debug_assert_eq!(self.len, PAGE);
        unsafe { &mut *(self.address as *mut [u64; 512]) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe {
            let layout = Layout::from_size_align_unchecked(self.len, PAGE);
            dealloc(self.address as *mut u8, layout);
            ALLOCATED.fetch_sub(self.len, Ordering::Relaxed);
        }
    }
}

struct Space {
    root: Pages,
    _directory: Pages,
    middle: Pages,
    tables: Vec<Pages>,
    regions: Vec<Pages>,
}

fn current_root() -> u64 {
    let root: u64;
    unsafe {
        asm!("mov {}, cr3",out(reg) root,options(nostack,preserves_flags));
    }
    root
}

impl Space {
    fn new() -> Result<Self, String> {
        let mut root = Pages::new(PAGE)?;
        let mut directory = Pages::new(PAGE)?;
        let middle = Pages::new(PAGE)?;
        // Share supervisor mappings only. The process cannot address the
        // bootstrap sandbox or any other process.
        let host = (current_root() & MASK) as *const u64;
        for (i, entry) in root.page().iter_mut().enumerate() {
            *entry = unsafe { host.add(i).read_volatile() } & !USER;
        }
        root.page()[1] = directory.address as u64 | TABLE;
        directory.page()[0] = middle.address as u64 | TABLE;
        Ok(Self {
            root,
            _directory: directory,
            middle,
            tables: Vec::new(),
            regions: Vec::new(),
        })
    }

    fn map(&mut self, va: u64, len: usize, flags: u64) -> Result<usize, String> {
        let region = Pages::new(len)?;
        for offset in (0..region.len).step_by(PAGE) {
            let addr = (va - BASE) as usize + offset;
            let index = addr >> 21;
            if index >= 512 {
                return Err("outside application region".into());
            }
            let link = &mut self.middle.page()[index];
            if *link == 0 {
                let table = Pages::new(PAGE)?;
                *link = table.address as u64 | TABLE;
                self.tables.push(table);
            }
            // Only this root's private tables are reachable through middle.
            let slot = unsafe { &mut *((*link & MASK) as *mut u64).add((addr >> 12) & 511) };
            if *slot != 0 {
                return Err("duplicate application mapping".into());
            }
            *slot = (region.address + offset) as u64 | flags | PRESENT | USER;
        }
        self.regions.push(region);
        Ok(self.regions.len() - 1)
    }
    fn bytes(&self) -> usize {
        (self.tables.len() + 3) * PAGE + self.regions.iter().map(|p| p.len).sum::<usize>()
    }
}

pub struct Process {
    space: Space,
    entry: u64,
    stack: usize,
    output: usize,
    first: bool,
    files: files::Result<PrivateFiles>,
}

impl Process {
    pub fn load(file: &str, bytes: &[u8]) -> Result<Self, String> {
        if !smp::lapic_timer_ready() || !sandbox::process_ready() {
            return Err("process requires NX and the preemption timer".into());
        }
        let image = abi::image(bytes)?;
        let mut space = Space::new()?;
        let exit = space.map(EXIT, PAGE, 0)?;
        space.regions[exit].bytes()[..4].copy_from_slice(&[0xcd, 0x80, 0x0f, 0x0b]);
        for s in &image.segments {
            let protection = if s.executable {
                0
            } else if s.writable {
                WRITE | NX
            } else {
                NX
            };
            let i = space.map(s.start, s.len, protection)?;
            space.regions[i].bytes()[..s.file_len]
                .copy_from_slice(&bytes[s.file..s.file + s.file_len]);
        }
        let stack = space.map(STACK, STACK_LEN, WRITE | NX)?;
        let output = space.map(EXCHANGE, FRAME_CAP, WRITE | NX)?;
        Ok(Self {
            space,
            entry: image.entry,
            stack,
            output,
            first: true,
            files: PrivateFiles::open(file, bytes),
        })
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes()
    }

    pub fn frame(&mut self, mut event: u64) -> Result<(u32, u32, Vec<u8>), String> {
        let _owner = sandbox::Invocation::acquire().map_err(|_| "runner unavailable")?;
        let mut budget: u64 = if self.first { 350_000_000 } else { 50_000_000 };
        for request in 0..=files::MAX_REQUESTS {
            if budget == 0 {
                return Err("user time exhausted".into());
            }
            let stack = self.space.regions[self.stack].bytes();
            stack[STACK_LEN - 8..].copy_from_slice(&EXIT.to_ne_bytes());
            let now = cpu::now_nanos();
            let root = current_root();
            let timeout = budget.div_ceil(1_000_000);
            // The private root retains the host stack, kernel and interrupt
            // mappings. Restore CR3 before processing any result or dropping pages.
            let result = unsafe {
                asm!("mov cr3, {}",in(reg) self.space.root.address,options(nostack,preserves_flags));
                let result = idt::try_call_ring3(
                    self.entry,
                    STACK + STACK_LEN as u64 - 8,
                    abi::VERSION,
                    now,
                    event,
                    self.first as u64,
                    EXCHANGE,
                    FRAME_CAP as u64,
                    timeout,
                );
                asm!("mov cr3, {}",in(reg) root,options(nostack,preserves_flags));
                result
            };
            let reply = result.map_err(|f| format!("user fault {} at {:#x}", f.vector, f.rip))?;
            budget = budget.saturating_sub(cpu::now_nanos().saturating_sub(now));
            self.first = false;
            let op = reply & !files::LENGTH;
            let buffer = self.space.regions[self.output].bytes();
            if !matches!(op, files::READ | files::WRITE) {
                let (w, h, n) = abi::frame_size(reply).ok_or("invalid user frame")?;
                return Ok((w, h, buffer[..n].to_vec()));
            }
            // Only time in the user entry consumes its CPU budget. The device
            // uses synchronous I/O and can still delay the host independently.
            if request == files::MAX_REQUESTS {
                break;
            }
            let len = (reply & files::LENGTH) as usize;
            event = match &mut self.files {
                Ok(files) => files
                    .request(op, len, &mut buffer[..files::FRAME])
                    .unwrap_or_else(|error| error),
                Err(error) => *error,
            };
        }
        Err("too many service requests in one frame".into())
    }
}
