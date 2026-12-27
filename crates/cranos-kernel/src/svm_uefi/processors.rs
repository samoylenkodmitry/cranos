//! The processors of a UEFI guest (#415 point 133).
//!
//! The pool runs each processor on a core of its own, and one lock covers everything else of the guest: its
//! memory, its devices and its interrupt controllers. A processor holds the lock between two runs of the guest
//! and never inside the guest. So a processor inside the guest always leaves, also while another one holds the
//! lock and waits for that.
//!
//! The holder of the lock can call the desktop core, see [`own_core::on_desktop`]. The desktop core never takes
//! this lock while the pool has the guest.

use core::fmt;
use core::sync::atomic::AtomicU32;

use cranos_runtime::kernel_cfg_winbase_hotpath::{
    InlineSmallText, UefiProcessorsStatusView, format_too_few_cores_reason,
    windows_processor_count_for_cores, write_uefi_processors_status_json_fmt,
};
use cranos_runtime::page_change::{Changes, Inside};
use cranos_runtime::windows_container::MOST_PROCESSORS;

use super::*;

/// The control blocks of the other processors. Only one UEFI guest runs at a time.
static MORE_BLOCKS: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());

/// How often a processor waited for the lock of the guest.
pub(super) static LOCK_WAITS: AtomicU64 = AtomicU64::new(0);
pub(super) static LOCK_WAIT_TICKS: AtomicU64 = AtomicU64::new(0);
pub(super) static LONGEST_LOCK_WAIT_TICKS: AtomicU64 = AtomicU64::new(0);

/// The processors of the one stored Windows for all programs.
pub struct Setting {
    /// The choice of the person.
    pub wanted: usize,
    /// What the next Windows gets.
    pub next: usize,
    pub stored: Option<usize>,
    /// Why the next Windows gets fewer than the wanted ones.
    pub too_few: Option<String>,
}

pub fn setting() -> Setting {
    let wanted = crate::system_config::windows_processors();
    let aps = crate::smp::guest_aps();
    let next = windows_processor_count_for_cores(wanted, aps);
    let too_few = format_too_few_cores_reason(wanted, aps);
    Setting { wanted, next, stored: stored::processors(), too_few }
}

/// Lock-free / zero-alloc processor core policy probe for periodic polling ticks.
#[inline]
pub(super) fn poll_core_policy() -> (usize, usize, usize) {
    let wanted = crate::system_config::windows_processors();
    let aps = crate::smp::guest_aps();
    (wanted, aps, windows_processor_count_for_cores(wanted, aps))
}

/// The number of processors for a guest that starts its firmware. A test asks for a number of its own, also on a
/// computer with too few cores.
pub(super) fn count_for_firmware(own: Option<usize>) -> usize {
    own.map_or_else(|| poll_core_policy().2, |count| count.clamp(1, MOST_PROCESSORS))
}

/// Zero-DOM display wrapper streaming `/vm/uefi/status` `processors` JSON with canonical sorted keys.
pub(super) struct ProcessorsStatusJson {
    count: Option<usize>,
    stored: Option<usize>,
    setting: usize,
    next: usize,
    guest_aps: usize,
    preparation: InlineSmallText<128>,
    lock_waits: u64,
    lock_wait_us: u64,
    longest_lock_wait_us: u64,
}

impl fmt::Display for ProcessorsStatusJson {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_uefi_processors_status_json_fmt(
            f,
            &UefiProcessorsStatusView {
                count: self.count,
                stored: self.stored,
                setting: self.setting,
                next: self.next,
                guest_aps: self.guest_aps,
                preparation: self.preparation.as_str(),
                lock_waits: self.lock_waits,
                lock_wait_us: self.lock_wait_us,
                longest_lock_wait_us: self.longest_lock_wait_us,
            },
        )
    }
}

/// `running`: the number of the guest that runs now.
pub(super) fn status_json(running: Option<usize>) -> ProcessorsStatusJson {
    let us = |ticks: &AtomicU64| ticks.load(Ordering::Relaxed) / (cpu::tsc_hz() / 1_000_000).max(1);
    let (setting, guest_aps, next) = poll_core_policy();
    let stored = stored::processors();
    let preparation = windows_base::with_last_end(InlineSmallText::from_str_slice);
    ProcessorsStatusJson {
        count: running,
        stored,
        setting,
        next,
        guest_aps,
        preparation,
        lock_waits: LOCK_WAITS.load(Ordering::Relaxed),
        lock_wait_us: us(&LOCK_WAIT_TICKS),
        longest_lock_wait_us: us(&LONGEST_LOCK_WAIT_TICKS),
    }
}

/// The part of a guest that belongs to one processor. Its core uses it, or the holder of the lock while the
/// processor is outside of the guest.
///
/// `XSAVEOPT64` and `XSAVE64` need an address on a line of 64 bytes.
#[repr(C, align(64))]
pub(super) struct Processor {
    pub(super) id: usize,
    /// The last core and the number of the address space there.
    place: Option<(u32, u32)>,
    pub(super) host_xs: XsaveState,
    pub(super) guest_xs: XsaveState,
    pub(super) regs: GuestRegs,
    pub(super) vmcb: u64,
    pub(super) mtrrs: ShadowMtrrs,
    pub(super) xcr0: u64,
    pub(super) tsc_aux: u64,
    pub(super) spec_ctrl: u64,
    pub(super) hlt: VcpuHltController,
    /// The page of Hyper-V for this processor. The first processor has it in [`HyperVState`].
    pub(super) assist_page: u64,
    /// The moves of guest memory after which this processor forgot its old addresses.
    pub(super) flushed_moves: u64,
    /// The last change of the page table for which this processor forgot its old addresses.
    known_change: u64,
    pub(super) slice_exits: u32,
    pub(super) slice_start_ns: u64,
    /// The guest waits for something that another processor must do first.
    pub(super) gives_way: bool,
    /// All wakes before the last look at the events.
    pub(super) wakes: u64,
    /// The time at which [`LONGEST_REST_NS`] ends the last rest, when the rest has no earlier end of its own.
    pub(super) long_rest: Option<u64>,
    /// Such a rest took the whole time without a wake. An interrupt in the next step is then an unseen event.
    pub(super) overslept: bool,
}

impl Processor {
    fn new(id: usize, vmcb: u64) -> Self {
        Self {
            id,
            place: None,
            host_xs: XsaveState::reset_default(),
            guest_xs: XsaveState::reset_default(),
            regs: GuestRegs::default(),
            vmcb,
            mtrrs: ShadowMtrrs::new(),
            xcr0: 1,
            tsc_aux: 0,
            spec_ctrl: 0,
            hlt: VcpuHltController::new(),
            assist_page: 0,
            flushed_moves: 0,
            known_change: 0,
            slice_exits: 0,
            slice_start_ns: cpu::now_nanos(),
            gives_way: false,
            wakes: 0,
            long_rest: None,
            overslept: false,
        }
    }

    /// The core can still have addresses from an earlier turn, and they can be old.
    unsafe fn come_to(&mut self, core: &mut Turn) {
        let place = Some((core.apic_id, core.asid));
        if core::mem::take(&mut core.flush) || self.place != place {
            unsafe {
                wr_u32(self.vmcb, VMCB_GUEST_ASID, core.asid);
                wr_u8(self.vmcb, VMCB_TLB_CONTROL, 1);
            }
            self.place = place;
        }
    }

    /// The state after a reset: 16 bit code from `base` + `rip`.
    ///
    /// # Safety
    /// The processor is outside of the guest.
    pub(super) unsafe fn stand_at(&mut self, selector: u16, base: u64, rip: u64) {
        let vmcb = self.vmcb;
        self.regs = GuestRegs { rdx: 0x0000_0600, ..Default::default() };
        self.hlt = VcpuHltController::new();
        unsafe {
            wr_u64(vmcb, VMCB_EVENTINJ, 0);
            wr_u64(vmcb, VMCB_INT_SHADOW, 0);
            write_seg(vmcb, SAVE_CS, selector, 0x009B, 0xFFFF, base);
            for segment in [SAVE_DS, SAVE_ES, SAVE_FS, SAVE_GS, SAVE_SS] {
                write_seg(vmcb, segment, 0, 0x0093, 0xFFFF, 0);
            }
            write_seg(vmcb, SAVE_LDTR, 0, 0x0082, 0xFFFF, 0);
            write_seg(vmcb, SAVE_TR, 0, 0x008B, 0xFFFF, 0);
            write_seg(vmcb, SAVE_GDTR, 0, 0, 0xFFFF, 0);
            write_seg(vmcb, SAVE_IDTR, 0, 0, 0xFFFF, 0);
            wr_u8(vmcb, SAVE_CPL, 0);
            wr_u64(vmcb, SAVE_EFER, EFER_SVME);
            wr_u64(vmcb, SAVE_CR0, 0x0000_0010); // ET=1 (cached WB for fast SEC/PEI)
            wr_u64(vmcb, SAVE_CR3, 0);
            wr_u64(vmcb, SAVE_CR4, 0);
            wr_u64(vmcb, SAVE_DR6, 0xFFFF_0FF0);
            wr_u64(vmcb, SAVE_DR7, 0x0400);
            wr_u64(vmcb, SAVE_RFLAGS, 0x2);
            wr_u64(vmcb, SAVE_RIP, rip);
            wr_u64(vmcb, SAVE_RSP, 0);
            wr_u64(vmcb, SAVE_RAX, 0);
        }
    }

    /// Another processor sent the start message with the number of a page.
    ///
    /// # Safety
    /// See [`Self::stand_at`].
    pub(super) unsafe fn start_at(&mut self, page: u8, base_int_ctl: u32) {
        unsafe {
            self.stand_at(u16::from(page) << 8, u64::from(page) << 12, 0);
            wr_u32(self.vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
            wr_u32(self.vmcb, VMCB_INT_CTL, base_int_ctl);
        }
    }
}

/// Knows which processors are inside the guest.
struct InGuest {
    changes: Changes,
    places: Vec<(Inside, AtomicU32)>,
}

impl InGuest {
    /// Returns when no processor is inside the guest. The caller is outside and holds the lock of the guest, so
    /// nobody goes in before it gives the lock back. Each processor then forgets its old addresses first.
    fn leave(&self) {
        self.changes.leave_old(self.places.iter().map(|(inside, _)| inside), |id| {
            crate::smp::wake_ap(self.places[id].1.load(Ordering::Acquire));
        });
    }
}

/// All processors of one guest.
pub(super) struct Processors {
    all: Vec<UnsafeCell<Box<Processor>>>,
    in_guest: Arc<InGuest>,
}

// SAFETY: see the comment of `Processor`.
unsafe impl Send for Processors {}
unsafe impl Sync for Processors {}

impl Processors {
    pub(super) fn new(count: usize, first_block: u64) -> Result<Self, String> {
        let mut more = MORE_BLOCKS.lock();
        while more.len() + 1 < count {
            let block = mem::alloc_dma_zeroed(4096, 4096).ok_or("no memory for another processor of the guest")?;
            more.push(block);
        }
        let blocks = core::iter::once(first_block).chain(more.iter().copied()).take(count);
        let mut all = Vec::with_capacity(count);
        for (id, block) in blocks.enumerate() {
            all.push(UnsafeCell::new(Box::new(Processor::new(id, block))));
        }
        let places = (0..all.len()).map(|_| (Inside::new(), AtomicU32::new(u32::MAX))).collect();
        Ok(Self { all, in_guest: Arc::new(InGuest { changes: Changes::new(), places }) })
    }

    pub(super) fn count(&self) -> usize {
        self.all.len()
    }

    /// # Safety
    /// The caller holds the lock of the guest, and this processor is outside of it. Or the caller is the core of
    /// this processor and runs it. The caller has no other reference to this processor.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn at(&self, id: usize) -> &mut Processor {
        unsafe { &mut *self.all[id].get() }
    }

    /// See [`InGuest::leave`].
    pub(super) fn others_leave(&self) {
        if self.count() > 1 {
            self.in_guest.leave();
        }
    }

    /// The memory of the guest calls this before a page gets another place.
    pub(super) fn guard(&self, npt: NptTable) -> NptTable {
        if self.count() == 1 {
            return npt;
        }
        let in_guest = self.in_guest.clone();
        npt.with_others(move || in_guest.leave())
    }

    /// All processors before the first instruction after the power-on. Nobody is inside the guest.
    pub(super) unsafe fn power_on(&self) {
        for id in 0..self.count() {
            let p = unsafe { self.at(id) };
            // The number of the last change goes on, because `changes` does.
            *p = Processor { known_change: p.known_change, ..Processor::new(id, p.vmcb) };
        }
    }

    /// The processor goes into the guest as its next step. `true`: it must forget its old addresses first.
    pub(super) fn enters(&self, p: &mut Processor, core: &Turn) -> bool {
        let (inside, apic_id) = &self.in_guest.places[p.id];
        apic_id.store(core.apic_id, Ordering::Release);
        inside.enter(&self.in_guest.changes, &mut p.known_change)
    }

    fn left(&self, id: usize) {
        self.in_guest.places[id].0.leave();
    }
}

/// What a processor did before it took the lock of its guest.
#[derive(Clone, Copy)]
enum CameFrom {
    /// It just got its core.
    Outside,
    /// It ran the guest in the start with this number.
    Guest(u64),
    /// It read blocks of an image, see [`super::Fetch`].
    Disk,
}

/// The whole life of a guest, from the first start to the end after its last reset.
pub(super) struct Run<'a> {
    pub(super) guest: Guest<'a>,
    pub(super) copy: Option<Arc<stored::StoredGuest>>,
    pub(super) now: Option<Boot>,
    /// Counts the starts. A processor that ran the guest in an earlier start forgets what the guest wanted.
    pub(super) starts: u64,
    pub(super) result: Option<Result<String, String>>,
}

impl Run<'_> {
    /// Goes on with one processor up to its entry into the guest (`None`) or to the end of its turn. `came` tells
    /// what it did before. A core of the guest also starts and closes it, because this takes
    /// long. [`Slice::Ended`] comes with the result.
    fn go_on(&mut self, all: &Processors, id: usize, core: &mut Turn, came: CameFrom) -> Option<Slice> {
        if self.result.is_some() {
            return Some(Slice::Ended);
        }
        if matches!(came, CameFrom::Guest(start) if start != self.starts || self.now.is_none()) {
            return Some(Slice::Preempted);
        }
        let result = match self.try_go_on(all, id, core, came) {
            Ok(Some(Slice::Ended)) => {
                all.others_leave();
                let boot = self.now.as_mut().expect("the end follows a start");
                // SAFETY: this processor has the lock and nobody is inside the guest.
                let first = unsafe { all.at(0) };
                if let Some(source) = boot.reset_req {
                    self.guest.reset(boot, first, source);
                    // The next start takes the same amount of memory, so this one gives it back before.
                    self.now = None;
                    self.guest.yielded_ns = Some(cpu::now_nanos());
                    return Some(Slice::Preempted);
                }
                Ok(self.guest.end(boot, first))
            }
            Ok(slice) => return slice,
            Err(why) => {
                all.others_leave();
                Err(why)
            }
        };
        self.now = None;
        self.result = Some(result);
        Some(Slice::Ended)
    }

    fn try_go_on(&mut self, all: &Processors, id: usize, core: &mut Turn, came: CameFrom) -> Result<Option<Slice>, String> {
        if self.now.is_none() {
            // A container of a stored guest goes on from the copy. A reset inside it starts the firmware.
            self.now = Some(self.guest.start(self.copy.take(), all)?);
            self.starts += 1;
        }
        let boot = self.now.as_mut().expect("the guest has a start");
        boot.apics.set_holder(id);
        // SAFETY: this core runs the processor.
        let p = unsafe { all.at(id) };
        match came {
            // INIT came while the processor was inside the guest. Then its last step does not count.
            CameFrom::Guest(_) if boot.apics[id].start == Start::Runs => {
                if let Some(slice) = self.guest.after(boot, p, core)? {
                    return Ok(Some(slice));
                }
            }
            CameFrom::Guest(_) | CameFrom::Disk => {}
            CameFrom::Outside => self.guest.go_on(p),
        }
        if self.guest.disk.arrived
            && let Some(slice) = self.guest.go_on_with_disk(boot, p)?
        {
            return Ok(Some(slice));
        }
        if self.guest.disk.wants_blocks() {
            return Ok(Some(Slice::Preempted));
        }
        unsafe { p.come_to(core) };
        self.guest.before(boot, all, p, core)
    }
}

/// A guest with its processors, for the pool or for the desktop core.
pub(super) struct PooledRun<'a> {
    run: SpinMutex<Run<'a>>,
    all: Processors,
    host_xsave: Option<HostXsaveCaps>,
    stop: AtomicBool,
    pub(super) ended: AtomicBool,
}

// SAFETY: the pool runs one processor on one core at a time, and the lock covers the rest.
unsafe impl Sync for PooledRun<'_> {}

impl<'a> PooledRun<'a> {
    pub(super) fn new(run: Run<'a>, all: Processors) -> Self {
        for count in [&LOCK_WAITS, &LOCK_WAIT_TICKS, &LONGEST_LOCK_WAIT_TICKS] {
            count.store(0, Ordering::Relaxed);
        }
        Self {
            host_xsave: run.guest.host_xsave,
            run: SpinMutex::new(run),
            all,
            stop: AtomicBool::new(false),
            ended: AtomicBool::new(false),
        }
    }

    pub(super) fn count(&self) -> usize {
        self.all.count()
    }

    pub(super) fn into_result(self) -> Result<String, String> {
        self.run.into_inner().result.expect("the guest ends with a result")
    }

    fn lock(&self) -> crate::sync::SpinMutexGuard<'_, Run<'a>> {
        if let Some(run) = self.run.try_lock() {
            return run;
        }
        let since = unsafe { _rdtsc() };
        let run = self.run.lock();
        let ticks = unsafe { _rdtsc() }.saturating_sub(since);
        LOCK_WAITS.fetch_add(1, Ordering::Relaxed);
        LOCK_WAIT_TICKS.fetch_add(ticks, Ordering::Relaxed);
        LONGEST_LOCK_WAIT_TICKS.fetch_max(ticks, Ordering::Relaxed);
        run
    }

    /// Runs one processor until it rests, until other work must have a turn or until the end of the guest.
    pub(super) fn step(&self, id: usize, core: &mut Turn) -> Slice {
        let mut came = CameFrom::Outside;
        loop {
            let mut run = self.lock();
            let slice = run.go_on(&self.all, id, core, came);
            came = CameFrom::Guest(run.starts);
            let wakes = run.now.as_mut().map(|boot| boot.apics.take_wakes()).into_iter().flatten();
            // The other processors look at this number under the lock.
            wakes.clone().for_each(|other| {
                UEFI_WAKES[other].fetch_add(1, Ordering::AcqRel);
            });
            // This processor is outside the guest, so nobody waits for it during the read.
            let fetch = matches!(slice, Some(Slice::Preempted)).then(|| run.guest.disk.take_fetch()).flatten();
            drop(run);
            for other in wakes {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some(mut fetch) = fetch {
                fetch.read();
                self.lock().guest.disk.bring(fetch);
                came = CameFrom::Disk;
                continue;
            }
            if let Some(slice) = slice {
                return slice;
            }
            // SAFETY: this core runs the processor, and `before` made it ready.
            unsafe {
                let p = self.all.at(id);
                run_vmrun_with_state(
                    p.vmcb,
                    core.host_vmcb_pa,
                    &mut p.regs,
                    &mut p.host_xs,
                    &mut p.guest_xs,
                    self.host_xsave,
                    p.xcr0,
                );
                wr_u8(p.vmcb, VMCB_TLB_CONTROL, 0);
            }
            self.all.left(id);
        }
    }
}

impl PooledGuest for PooledRun<'_> {
    fn run(&self, id: usize, turn: &mut Turn) -> YieldOutcome {
        while !self.stop.load(Ordering::Acquire) {
            match self.step(id, turn) {
                Slice::Preempted if turn.must_leave(u64::MAX) => {
                    // A preparation has a time limit. The time without a core does not count.
                    if id == 0 {
                        self.lock().guest.stood_ns = Some(cpu::now_nanos());
                    }
                    return YieldOutcome::Preempted;
                }
                Slice::Preempted => {}
                Slice::Rest { until_ns } => {
                    let rest_ns = until_ns.saturating_sub(cpu::now_nanos()).min(LONGEST_REST_NS);
                    let ticks = (u128::from(rest_ns) * u128::from(cpu::tsc_hz()) / 1_000_000_000) as u64;
                    return YieldOutcome::Halted { deadline_tsc: Some(unsafe { _rdtsc() }.saturating_add(ticks)) };
                }
                Slice::Ended => {
                    self.ended.store(true, Ordering::Release);
                    crate::smp::wake_bsp();
                    break;
                }
            }
        }
        YieldOutcome::Exited
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}
