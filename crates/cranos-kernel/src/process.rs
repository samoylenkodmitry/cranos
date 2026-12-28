//! Private page tables for one native program. The CPU activates these
//! mappings only for one bounded entry. All allocations belong to the run.
use crate::{cpu, idt, sandbox, services::Services, smp};
use alloc::alloc::{alloc_zeroed, dealloc};
use core::alloc::Layout;
use core::arch::asm;
use cranos_runtime::kernel_net_process_hotpath::{
    check_dynamic_map_budget, compute_pte_indices, copy_frame_slice_into, user_range_covered_with,
    write_budget_fault_error_into, write_user_fault_error_into,
};
use cranos_runtime::process::{self as abi, BASE, FRAME_CAP};
use cranos_runtime::{audio, files, service, service_ipc};

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static CORE_SERVICE_ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static PAGE_ALLOCS: AtomicU64 = AtomicU64::new(0);

pub fn allocated() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

pub fn core_service_allocated() -> usize {
    CORE_SERVICE_ALLOCATED.load(Ordering::Relaxed)
}

pub fn page_alloc_count() -> u64 {
    PAGE_ALLOCS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagePool {
    User,
    CoreService,
}

pub(crate) const PAGE: usize = 4096;
const STACK: u64 = BASE + (66 << 20);
const STACK_LEN: usize = 2 << 20;
const EXCHANGE: u64 = BASE + (70 << 20);
const EXIT: u64 = BASE + PAGE as u64;
const USER: u64 = 4;
pub(crate) const WRITE: u64 = 2;
const PRESENT: u64 = 1;
pub(crate) const NX: u64 = 1 << 63;
const TABLE: u64 = PRESENT | USER | WRITE;
const MASK: u64 = 0x000f_ffff_ffff_f000;

pub(crate) struct Pages {
    address: usize,
    len: usize,
    pool: PagePool,
}

impl Pages {
    fn new_in(bytes: usize, pool: PagePool) -> Result<Self, String> {
        let len = bytes.next_multiple_of(PAGE);
        let layout = Layout::from_size_align(len, PAGE).map_err(|_| "invalid page count")?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("insufficient process memory".into());
        }
        match pool {
            PagePool::User => {
                ALLOCATED.fetch_add(len, Ordering::Relaxed);
                PAGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
            PagePool::CoreService => {
                CORE_SERVICE_ALLOCATED.fetch_add(len, Ordering::Relaxed);
            }
        }
        Ok(Self {
            address: ptr as usize,
            len,
            pool,
        })
    }
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        // The allocator returns page-aligned identity-mapped kernel memory.
        // A user entry never runs while a slice into these pages is live.
        unsafe { core::slice::from_raw_parts_mut(self.address as *mut u8, self.len) }
    }
    fn bytes_ref(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.address as *const u8, self.len) }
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
        }
        match self.pool {
            PagePool::User => {
                ALLOCATED.fetch_sub(self.len, Ordering::Relaxed);
            }
            PagePool::CoreService => {
                CORE_SERVICE_ALLOCATED.fetch_sub(self.len, Ordering::Relaxed);
            }
        }
    }
}

struct Region {
    va: u64,
    writable: bool,
    dynamic: bool,
    pages: Pages,
}

pub(crate) struct Space {
    pool: PagePool,
    root: Pages,
    directory: Pages,
    pds: Vec<Pages>,
    tables: Vec<Pages>,
    regions: Vec<Region>,
    region_bytes: usize,
}

pub(crate) fn current_root() -> u64 {
    let root: u64;
    unsafe {
        asm!("mov {}, cr3",out(reg) root,options(nostack,preserves_flags));
    }
    root
}

impl Space {
    #[inline]
    pub(crate) fn root_cr3(&self) -> u64 {
        self.root.address as u64
    }

    #[inline]
    pub(crate) fn pool(&self) -> PagePool {
        self.pool
    }

    pub(crate) fn new() -> Result<Self, String> {
        Self::new_in(PagePool::User)
    }

    pub(crate) fn new_core_service() -> Result<Self, String> {
        Self::new_in(PagePool::CoreService)
    }

    fn new_in(pool: PagePool) -> Result<Self, String> {
        let mut root = Pages::new_in(PAGE, pool)?;
        let mut directory = Pages::new_in(PAGE, pool)?;
        let pd0 = Pages::new_in(PAGE, pool)?;
        // Share supervisor mappings only. The process cannot address the
        // bootstrap sandbox or any other process.
        let host = (current_root() & MASK) as *const u64;
        for (i, entry) in root.page().iter_mut().enumerate() {
            *entry = unsafe { host.add(i).read_volatile() } & !USER;
        }
        root.page()[1] = directory.address as u64 | TABLE;
        directory.page()[0] = pd0.address as u64 | TABLE;
        Ok(Self {
            pool,
            root,
            directory,
            pds: alloc::vec![pd0],
            tables: Vec::with_capacity(4),
            regions: Vec::with_capacity(8),
            region_bytes: 0,
        })
    }

    pub(crate) fn root_address(&self) -> usize {
        self.root.address
    }

    fn pte_slot(&mut self, va: u64, allocate: bool) -> Result<Option<*mut u64>, String> {
        let Some(indices) = compute_pte_indices(va) else {
            return Err("outside application region".into());
        };
        let pdpt_idx = indices.pdpt_idx;
        let pd_idx = indices.pd_idx;
        let pt_idx = indices.pt_idx;
        let pd_entry = &mut self.directory.page()[pdpt_idx];
        if *pd_entry == 0 {
            if !allocate {
                return Ok(None);
            }
            let pd = Pages::new_in(PAGE, self.pool)?;
            *pd_entry = pd.address as u64 | TABLE;
            self.pds.push(pd);
        }
        // Only this root's private page directories are reachable through directory.
        let pd_link = unsafe { &mut *((*pd_entry & MASK) as *mut u64).add(pd_idx) };
        if *pd_link == 0 {
            if !allocate {
                return Ok(None);
            }
            let table = Pages::new_in(PAGE, self.pool)?;
            *pd_link = table.address as u64 | TABLE;
            self.tables.push(table);
        }
        let pt_slot = unsafe { ((*pd_link & MASK) as *mut u64).add(pt_idx) };
        Ok(Some(pt_slot))
    }

    pub(crate) fn map(&mut self, va: u64, len: usize, flags: u64) -> Result<usize, String> {
        self.map_inner(va, len, flags, false)
    }

    fn map_inner(
        &mut self,
        va: u64,
        len: usize,
        flags: u64,
        dynamic: bool,
    ) -> Result<usize, String> {
        if !va.is_multiple_of(PAGE as u64) || len == 0 {
            return Err("invalid mapping alignment or length".into());
        }
        let region = Pages::new_in(len, self.pool)?;
        // Validate the entire range is free before installing any PTEs so partial failures never leak mappings.
        for offset in (0..region.len).step_by(PAGE) {
            let page_va = va
                .checked_add(offset as u64)
                .ok_or_else(|| String::from("application address overflow"))?;
            if let Some(slot) = self.pte_slot(page_va, false)?
                && unsafe { *slot } != 0
            {
                return Err("duplicate application mapping".into());
            }
        }
        for offset in (0..region.len).step_by(PAGE) {
            let page_va = va + offset as u64;
            let slot = match self.pte_slot(page_va, true) {
                Ok(Some(slot)) => slot,
                err => {
                    // Roll back any PTEs already installed for this region before dropping `region`.
                    for undo in (0..offset).step_by(PAGE) {
                        if let Ok(Some(prev)) = self.pte_slot(va + undo as u64, false) {
                            unsafe {
                                *prev = 0;
                            }
                        }
                    }
                    return Err(err
                        .err()
                        .unwrap_or_else(|| String::from("allocated PTE slot")));
                }
            };
            unsafe {
                *slot = (region.address + offset) as u64 | flags | PRESENT | USER;
            }
        }
        let region_len = region.len;
        self.regions.push(Region {
            va,
            writable: flags & WRITE != 0,
            dynamic,
            pages: region,
        });
        self.region_bytes += region_len;
        Ok(self.regions.len() - 1)
    }

    pub(crate) fn region_bytes_mut(&mut self, index: usize) -> &mut [u8] {
        self.regions[index].pages.bytes()
    }

    pub(crate) fn map_dynamic(
        &mut self,
        va: u64,
        pages: usize,
        memory_limit: usize,
    ) -> Result<(), String> {
        let len = check_dynamic_map_budget(self.bytes(), pages, PAGE, memory_limit)?;
        self.map_inner(va, len, WRITE | NX, true)?;
        Ok(())
    }

    pub(crate) fn unmap_dynamic(&mut self, va: u64, pages: usize) -> Result<(), ()> {
        let len = pages.checked_mul(PAGE).filter(|&n| n > 0).ok_or(())?;
        let Some(pos) = self
            .regions
            .iter()
            .position(|r| r.dynamic && r.va == va && r.pages.len == len)
        else {
            return Err(());
        };
        for offset in (0..len).step_by(PAGE) {
            if let Ok(Some(slot)) = self.pte_slot(va + offset as u64, false) {
                unsafe {
                    *slot = 0;
                }
            }
        }
        self.regions.swap_remove(pos);
        self.region_bytes = self.region_bytes.saturating_sub(len);
        Ok(())
    }

    pub(crate) fn read_user_into(&self, va: u64, len: usize, out: &mut Vec<u8>) -> bool {
        out.clear();
        if len == 0 {
            return true;
        }
        let Some(end) = va.checked_add(len as u64) else {
            return false;
        };
        if out.capacity() < len && out.try_reserve_exact(len).is_err() {
            return false;
        }
        let mut cur = va;
        while cur < end {
            let Some(region) = self
                .regions
                .iter()
                .find(|r| cur >= r.va && cur < r.va + r.pages.len as u64)
            else {
                out.clear();
                return false;
            };
            let reg_off = (cur - region.va) as usize;
            let avail = region.pages.len - reg_off;
            let take = avail.min((end - cur) as usize);
            out.extend_from_slice(&region.pages.bytes_ref()[reg_off..reg_off + take]);
            cur += take as u64;
        }
        true
    }

    pub(crate) fn read_user(&self, va: u64, len: usize) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.read_user_into(va, len, &mut out).then_some(out)
    }

    pub(crate) fn user_writable(&self, va: u64, len: usize) -> bool {
        user_range_covered_with(va, len, |cur| {
            self.regions
                .iter()
                .find(|r| r.writable && cur >= r.va && cur < r.va + r.pages.len as u64)
                .map(|r| (r.va, r.pages.len))
        })
    }

    pub(crate) fn write_user(&mut self, va: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        let Some(end) = va.checked_add(src.len() as u64) else {
            return false;
        };
        if let Some(region) = self
            .regions
            .iter_mut()
            .find(|r| r.writable && va >= r.va && end <= r.va.saturating_add(r.pages.len as u64))
        {
            let reg_off = (va - region.va) as usize;
            region.pages.bytes()[reg_off..reg_off + src.len()].copy_from_slice(src);
            return true;
        }
        if !self.user_writable(va, src.len()) {
            return false;
        }
        let mut cur = va;
        let mut off = 0usize;
        while cur < end {
            let idx = self
                .regions
                .iter()
                .position(|r| r.writable && cur >= r.va && cur < r.va + r.pages.len as u64)
                .expect("validated writable region");
            let reg_off = (cur - self.regions[idx].va) as usize;
            let avail = self.regions[idx].pages.len - reg_off;
            let take = avail.min(src.len() - off);
            self.regions[idx].pages.bytes()[reg_off..reg_off + take]
                .copy_from_slice(&src[off..off + take]);
            cur += take as u64;
            off += take;
        }
        true
    }

    pub(crate) fn bytes(&self) -> usize {
        (self.tables.len() + self.pds.len() + 2) * PAGE + self.region_bytes
    }
}

use cranos_runtime::scheduler::Budget;
struct Work {
    budget: Budget,
    event: u64,
    context: Option<Box<idt::UserContext>>,
    io: Option<(u64, crate::private_volume::Request)>,
}

#[derive(Default)]
pub struct Stats {
    pub turns: u64,
    /// Start times of user CPU slices on the shared monotonic clock.
    /// Both stay zero until the process first runs.
    pub first_turn_ns: u64,
    pub last_turn_ns: u64,
    pub frames: u64,
    pub yields: u64,
    pub cpu_ns: u64,
    pub longest_ns: u64,
    pub service_ns: u64,
    pub io_ns: u64,
    pub io_polls: u64,
}

pub struct Process {
    pub adaptive: bool,
    pub animate: bool,
    pub stats: Stats,
    work: Option<Work>,
    spare_context: Option<Box<idt::UserContext>>,
    space: Space,
    entry: u64,
    stack: usize,
    output: usize,
    first: bool,
    pub(crate) services: Services,
    /// The end of the process drops a save that still runs.
    pub save: files::Save,
}

impl Process {
    /// Each attempt reads a consistent group of files. A concurrent save
    /// invalidates the snapshot. Limit retries so writes cannot pin a launch.
    pub async fn launch(file: String) -> Result<Self, String> {
        use crate::fat32;
        for attempt in 0..3 {
            let revision = fat32::settled().await;
            let result = async {
                let mut directory = fat32::Snapshot::open("/esp/EFI/cranos").await?;
                let data = directory.file(&file, abi::IMAGE_LIMIT).await?;
                let files = directory.file("DATA.CFG", 4096).await.unwrap_or_default();
                let audio = directory.file("AUDIO.CFG", 4096).await.unwrap_or_default();
                let backup = directory.file("BACKUP.ID", 64).await.unwrap_or_default();
                Ok::<_, &'static str>((data, files, audio, backup))
            }
            .await;
            if revision != fat32::revision() {
                crate::kprintln!(
                    "[process] {} invalidated launch attempt={}",
                    file,
                    attempt + 1
                );
                continue;
            }
            let (data, files, audio, backup) = result?;
            let process = Self::load(&file, &data, &files, &audio, &backup)?;
            crate::kprintln!(
                "[process] {} loaded bytes={} private={}",
                file,
                data.len(),
                process.bytes()
            );
            return Ok(process);
        }
        Err("installation changed repeatedly during launch".into())
    }

    fn load(
        file: &str,
        bytes: &[u8],
        data_policy: &[u8],
        audio_policy: &[u8],
        backup: &[u8],
    ) -> Result<Self, String> {
        if !smp::lapic_timer_ready() || !sandbox::process_ready() {
            return Err("process requires NX and the preemption timer".into());
        }
        let image = abi::image(bytes)?;
        let mut space = Space::new()?;
        let exit = space.map(EXIT, PAGE, 0)?;
        space.region_bytes_mut(exit)[..4].copy_from_slice(&[0xcd, 0x80, 0x0f, 0x0b]);
        for s in &image.segments {
            let protection = if s.executable {
                0
            } else if s.writable {
                WRITE | NX
            } else {
                NX
            };
            let i = space.map(s.start, s.len, protection)?;
            space.region_bytes_mut(i)[..s.file_len]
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
            services: Services::open(file, bytes, data_policy, audio_policy, backup),
            save: files::Save::None,
            work: None,
            spare_context: None,
            stats: Stats::default(),
            adaptive: false,
            animate: false,
        })
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes()
    }

    pub fn busy(&self) -> bool {
        self.work.is_some()
    }

    pub fn waiting_for_io(&self) -> bool {
        self.work.as_ref().is_some_and(|work| work.io.is_some())
    }

    pub fn submit(&mut self, event: u64) {
        debug_assert!(!self.busy());
        self.work = Some(Work {
            budget: Budget::new(self.first),
            event,
            context: None,
            io: None,
        });
    }

    /// One dispatch runs up to the next eligible timer tick, the end of the
    /// frame, or a service request. The next dispatch can select another app.
    pub fn advance(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let mut frame = Vec::new();
        Ok(self.advance_into(&mut frame)?.map(|(w, h)| (w, h, frame)))
    }

    /// Zero-allocation variant of [`Self::advance`] that writes rendered frame bytes into reusable `frame_out`.
    pub fn advance_into(&mut self, frame_out: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        let work = self.work.as_mut().ok_or("process has no pending frame")?;
        if let Some((started, request)) = work.io.as_mut() {
            use core::task::{Context, Poll, Waker};
            let start = cpu::now_nanos();
            let result = request
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()));
            let end = cpu::now_nanos();
            self.stats.io_polls += 1;
            self.stats.service_ns = self
                .stats
                .service_ns
                .saturating_add(end.saturating_sub(start));
            if let Poll::Ready(reply) = result {
                self.stats.io_ns = self
                    .stats
                    .io_ns
                    .saturating_add(end.saturating_sub(*started));
                work.io = None;
                work.event = match reply {
                    Ok((event, data)) => {
                        self.space.region_bytes_mut(self.output)[..files::FRAME]
                            .copy_from_slice(&data);
                        event
                    }
                    Err(error) => error,
                };
            }
            return Ok(None);
        }
        let _owner = sandbox::Invocation::acquire().map_err(|_| "runner unavailable")?;
        let context = work.context.get_or_insert_with(|| {
            let stack = self.space.region_bytes_mut(self.stack);
            stack[STACK_LEN - 8..].copy_from_slice(&EXIT.to_ne_bytes());
            let fresh = idt::UserContext::new(
                self.entry,
                STACK + STACK_LEN as u64 - 8,
                [
                    abi::VERSION,
                    cpu::now_nanos(),
                    work.event,
                    self.first as u64,
                    EXCHANGE,
                    FRAME_CAP as u64,
                ],
            );
            if let Some(mut ctx) = self.spare_context.take() {
                *ctx = fresh;
                ctx
            } else {
                Box::new(fresh)
            }
        });
        self.first = false;
        let root = current_root();
        let start = cpu::now_nanos();
        // No Rust reference into the exchange is live across a dispatch.
        // A paused process never leaves its page table installed.
        let result = unsafe {
            asm!("mov cr3, {}",in(reg) self.space.root.address,options(nostack,preserves_flags));
            let result = context.slice();
            asm!("mov cr3, {}",in(reg) root,options(nostack,preserves_flags));
            result
        };
        let elapsed = cpu::now_nanos().saturating_sub(start);
        if self.stats.turns == 0 {
            self.stats.first_turn_ns = start;
        }
        self.stats.last_turn_ns = start;
        self.stats.turns += 1;
        self.stats.longest_ns = self.stats.longest_ns.max(elapsed);
        self.stats.cpu_ns = self.stats.cpu_ns.saturating_add(elapsed);
        let result = result.map_err(|f| {
            let mut msg = String::with_capacity(40);
            write_user_fault_error_into(&mut msg, f.vector, f.rip);
            msg
        })?;
        if !work.budget.charge(elapsed) {
            let mut msg = String::with_capacity(96);
            write_budget_fault_error_into(
                &mut msg,
                context.instruction(),
                u64::from(work.budget.yields),
                work.budget.charged_ns,
                work.budget.longest_ns,
            );
            return Err(msg);
        }
        let Some(reply) = result else {
            self.stats.yields += 1;
            work.budget.yields += 1;
            return Ok(None);
        };
        self.spare_context = work.context.take();
        let op = reply & !service::LENGTH;
        let buffer = self.space.region_bytes_mut(self.output);
        if matches!(
            op,
            files::READ
                | files::WRITE
                | files::WRITE_LATER
                | files::DELETE
                | files::READ_SELECTED
                | audio::PLAY
                | audio::STREAM
                | audio::STOP
                | service_ipc::EXCHANGE_CALL
        ) {
            if !work.budget.request() {
                return Err("too many service requests in one frame".into());
            }
            let start = cpu::now_nanos();
            let len = (reply & service::LENGTH) as usize;
            let is_file = matches!(
                op,
                files::READ
                    | files::WRITE
                    | files::WRITE_LATER
                    | files::DELETE
                    | files::READ_SELECTED
            );
            if is_file && !self.save.is_none() {
                work.event = files::BUSY;
            } else if op == files::WRITE_LATER {
                work.event = match self.services.file_request(files::WRITE, len, buffer) {
                    Ok(request) => {
                        self.save = files::Save::Runs(request);
                        files::OK
                    }
                    Err(error) => error,
                };
            } else if is_file {
                match self.services.file_request(op, len, buffer) {
                    Ok(request) => work.io = Some((start, request)),
                    Err(error) => work.event = error,
                }
            } else if op == service_ipc::EXCHANGE_CALL {
                work.event = self.services.ipc_request(len, buffer);
            } else {
                work.event = self.services.audio_request(op, len, buffer);
            }
            self.stats.service_ns = self
                .stats
                .service_ns
                .saturating_add(cpu::now_nanos().saturating_sub(start));
            return Ok(None);
        }
        let (w, h, n, adaptive) = abi::window_size(reply).ok_or("invalid user frame")?;
        if self.stats.frames != 0 && self.adaptive != adaptive {
            return Err("changed window protocol during a run".into());
        }
        copy_frame_slice_into(&buffer[..n], frame_out);
        self.adaptive = adaptive;
        self.animate = abi::requests_frame(reply);
        self.stats.frames += 1;
        self.work = None;
        Ok(Some((w, h)))
    }
}
