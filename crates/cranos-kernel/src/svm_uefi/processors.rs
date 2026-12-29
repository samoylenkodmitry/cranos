//! The processors of a UEFI guest (#415 point 133).
//!
//! The pool runs each processor on a core of its own, and one lock covers everything else of the guest: its
//! memory, its devices and its interrupt controllers. A processor holds the lock between two runs of the guest
//! and never inside the guest. So a processor inside the guest always leaves, also while another one holds the
//! lock and waits for that.
//!
//! The holder of the lock can call the desktop core, see [`own_core::on_desktop`]. The desktop core never takes
//! this lock while the pool has the guest.

use core::sync::atomic::AtomicU32;

use cranos_runtime::kernel_cfg_winbase_hotpath::{
    UefiProcessorsStatusView, format_too_few_cores_reason, windows_processor_count_for_cores,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::format_uefi_processors_status_json_into_stack;
use cranos_runtime::page_change::{Changes, Inside};
use cranos_runtime::windows_container::MOST_PROCESSORS;

use super::api::*;
use super::platform::*;
use super::stored;
use super::windows_base;
use crate::cpu;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::EFER_SVME;
use crate::svm::GuestRegs;
use crate::svm::HostXsaveCaps;
use crate::svm::SAVE_CPL;
use crate::svm::SAVE_CR0;
use crate::svm::SAVE_CR3;
use crate::svm::SAVE_CR4;
use crate::svm::SAVE_CS;
use crate::svm::SAVE_DR6;
use crate::svm::SAVE_DR7;
use crate::svm::SAVE_DS;
use crate::svm::SAVE_EFER;
use crate::svm::SAVE_ES;
use crate::svm::SAVE_FS;
use crate::svm::SAVE_GDTR;
use crate::svm::SAVE_GS;
use crate::svm::SAVE_IDTR;
use crate::svm::SAVE_LDTR;
use crate::svm::SAVE_RAX;
use crate::svm::SAVE_RFLAGS;
use crate::svm::SAVE_RIP;
use crate::svm::SAVE_RSP;
use crate::svm::SAVE_SPEC_CTRL;
use crate::svm::SAVE_SS;
use crate::svm::SAVE_TR;
use crate::svm::VMCB_CLEAN;
use crate::svm::VMCB_CLEAN_ALL;
use crate::svm::VMCB_EVENTINJ;
use crate::svm::VMCB_EXITCODE;
use crate::svm::VMCB_EXITINFO1;
use crate::svm::VMCB_EXITINFO2;
use crate::svm::VMCB_EXITINTINFO;
use crate::svm::VMCB_GUEST_ASID;
use crate::svm::VMCB_INT_CTL;
use crate::svm::VMCB_INT_SHADOW;
use crate::svm::VMCB_INTERCEPT_MISC1;
use crate::svm::VMCB_NEXT_RIP;
use crate::svm::VMCB_TLB_CONTROL;
use crate::svm::VMEXIT_INTR;
use crate::svm::VMEXIT_MSR;
use crate::svm::VMEXIT_NMI;
use crate::svm::VMEXIT_PAUSE;
use crate::svm::XsaveState;
use crate::svm::rd_u64;
use crate::svm::run_vmrun_with_state;
use crate::svm::wr_u8;
use crate::svm::wr_u32;
use crate::svm::wr_u64;
use crate::svm::write_seg;
use crate::svm_smp;
use crate::svm_smp::PooledGuest;
use crate::svm_smp::Turn;
use crate::sync::SpinMutex;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::x86_64::_rdtsc;
use core::cell::UnsafeCell;
use core::sync::atomic::AtomicBool;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_apics::Start;
use cranos_runtime::start_record::Part;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::start_record::Step;
use cranos_runtime::start_record::Stop;
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::vcpu_sched::YieldOutcome;
use cranos_runtime::vlapic::VcpuHltController;

static MORE_BLOCKS: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());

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
    Setting {
        wanted,
        next,
        stored: stored::processors(),
        too_few,
    }
}

#[inline]
pub(super) fn poll_core_policy() -> (usize, usize, usize) {
    let wanted = crate::system_config::windows_processors();
    let aps = crate::smp::guest_aps();
    (wanted, aps, windows_processor_count_for_cores(wanted, aps))
}

pub(super) fn count_for_firmware(own: Option<usize>) -> usize {
    own.map_or_else(
        || poll_core_policy().2,
        |count| count.clamp(1, MOST_PROCESSORS),
    )
}

pub(super) fn with_status_json<R>(running: Option<usize>, f: impl FnOnce(&str) -> R) -> R {
    let ticks_per_us = (cpu::tsc_hz() / 1_000_000).max(1);
    let (setting, guest_aps, next) = poll_core_policy();
    let stored = stored::processors();
    let lock_waits = LOCK_WAITS.load(Ordering::Relaxed);
    let lock_wait_us = LOCK_WAIT_TICKS.load(Ordering::Relaxed) / ticks_per_us;
    let longest_lock_wait_us = LONGEST_LOCK_WAIT_TICKS.load(Ordering::Relaxed) / ticks_per_us;
    let mut buf = [0u8; 384];
    let res = windows_base::with_last_end(|preparation| {
        format_uefi_processors_status_json_into_stack(
            &mut buf,
            &UefiProcessorsStatusView {
                count: running,
                stored,
                setting,
                next,
                guest_aps,
                preparation,
                lock_waits,
                lock_wait_us,
                longest_lock_wait_us,
            },
        )
    });
    match res {
        Ok(len) => f(core::str::from_utf8(&buf[..len]).unwrap_or("")),
        Err(heap) => f(&heap),
    }
}

#[repr(C, align(64))]
pub(super) struct Processor {
    pub(super) id: usize,
    place: Option<(u32, u32)>,
    pub(super) host_xs: XsaveState,
    pub(super) guest_xs: XsaveState,
    pub(super) regs: GuestRegs,
    pub(super) vmcb: u64,
    pub(super) vmcb_clean: u32,
    pub(super) mtrrs: ShadowMtrrs,
    pub(super) xcr0: u64,
    pub(super) tsc_aux: u64,
    pub(super) spec_ctrl: u64,
    pub(super) hlt: VcpuHltController,
    pub(super) assist_page: u64,
    pub(super) lazy_eoi_active: bool,
    pub(super) flushed_moves: u64,
    known_change: u64,
    pub(super) slice_exits: u32,
    pub(super) fast_exits: u64,
    pub(super) slice_start_ns: u64,
    pub(super) gives_way: bool,
    pub(super) wakes: u64,
    pub(super) long_rest: Option<u64>,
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
            vmcb_clean: 0,
            mtrrs: ShadowMtrrs::new(),
            xcr0: 1,
            tsc_aux: 0,
            spec_ctrl: 0,
            hlt: VcpuHltController::new(),
            assist_page: 0,
            lazy_eoi_active: false,
            flushed_moves: 0,
            known_change: 0,
            slice_exits: 0,
            fast_exits: 0,
            slice_start_ns: cpu::now_nanos(),
            gives_way: false,
            wakes: 0,
            long_rest: None,
            overslept: false,
        }
    }

    unsafe fn come_to(&mut self, core: &mut Turn, flush_tlb_ctrl: u8) {
        let place = Some((core.apic_id, core.asid));
        let full_flush = core::mem::take(&mut core.flush);
        if full_flush || self.place != place {
            unsafe {
                wr_u32(self.vmcb, VMCB_GUEST_ASID, core.asid);
                wr_u8(
                    self.vmcb,
                    VMCB_TLB_CONTROL,
                    if full_flush { 1 } else { flush_tlb_ctrl },
                );
            }
            self.vmcb_clean = 0;
            self.place = place;
        }
    }

    pub(super) unsafe fn stand_at(&mut self, selector: u16, base: u64, rip: u64) {
        let vmcb = self.vmcb;
        self.regs = GuestRegs {
            rdx: 0x0000_0600,
            ..Default::default()
        };
        self.hlt = VcpuHltController::new();
        self.lazy_eoi_active = false;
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
            wr_u64(vmcb, SAVE_SPEC_CTRL, 0);
        }
        self.spec_ctrl = 0;
        self.vmcb_clean = 0;
    }

    pub(super) unsafe fn start_at(&mut self, page: u8, base_int_ctl: u32) {
        unsafe {
            self.stand_at(u16::from(page) << 8, u64::from(page) << 12, 0);
            wr_u32(self.vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
            wr_u32(self.vmcb, VMCB_INT_CTL, base_int_ctl);
        }
        self.vmcb_clean = 0;
    }
}

struct InGuest {
    changes: Changes,
    places: Vec<(Inside, AtomicU32)>,
}

impl InGuest {
    fn leave(&self) {
        self.changes
            .leave_old(self.places.iter().map(|(inside, _)| inside), |id| {
                crate::smp::wake_ap(self.places[id].1.load(Ordering::Acquire));
            });
    }
}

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
            let block = mem::alloc_dma_zeroed(4096, 4096)
                .ok_or("no memory for another processor of the guest")?;
            more.push(block);
        }
        let blocks = core::iter::once(first_block)
            .chain(more.iter().copied())
            .take(count);
        let mut all = Vec::with_capacity(count);
        for (id, block) in blocks.enumerate() {
            all.push(UnsafeCell::new(Box::new(Processor::new(id, block))));
        }
        let mut places = Vec::with_capacity(all.len());
        for _ in 0..all.len() {
            places.push((Inside::new(), AtomicU32::new(u32::MAX)));
        }
        Ok(Self {
            all,
            in_guest: Arc::new(InGuest {
                changes: Changes::new(),
                places,
            }),
        })
    }

    pub(super) fn count(&self) -> usize {
        self.all.len()
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn at(&self, id: usize) -> &mut Processor {
        unsafe { &mut *self.all[id].get() }
    }

    pub(super) fn others_leave(&self) {
        if self.count() > 1 {
            self.in_guest.leave();
        }
    }

    pub(super) fn guard(&self, npt: NptTable) -> NptTable {
        if self.count() == 1 {
            return npt;
        }
        let in_guest = self.in_guest.clone();
        npt.with_others(move || in_guest.leave())
    }

    pub(super) unsafe fn power_on(&self) {
        for id in 0..self.count() {
            let p = unsafe { self.at(id) };
            // The number of the last change goes on, because `changes` does.
            *p = Processor {
                known_change: p.known_change,
                ..Processor::new(id, p.vmcb)
            };
        }
    }

    pub(super) fn enters(&self, p: &mut Processor, core: &Turn) -> bool {
        let (inside, apic_id) = &self.in_guest.places[p.id];
        apic_id.store(core.apic_id, Ordering::Release);
        inside.enter(&self.in_guest.changes, &mut p.known_change)
    }

    #[inline]
    pub(super) fn has_no_pending_change(&self, p: &Processor) -> bool {
        self.in_guest.changes.newest() == p.known_change
    }

    fn left(&self, id: usize) {
        self.in_guest.places[id].0.leave();
    }
}

#[derive(Clone, Copy)]
enum CameFrom {
    Outside,
    Guest(u64),
    Disk,
}

pub(super) struct Run<'a> {
    pub(super) guest: Guest<'a>,
    pub(super) copy: Option<Arc<stored::StoredGuest>>,
    pub(super) now: Option<Boot>,
    pub(super) starts: u64,
    pub(super) result: Option<Result<String, String>>,
}

impl Run<'_> {
    fn go_on(
        &mut self,
        all: &Processors,
        id: usize,
        core: &mut Turn,
        came: CameFrom,
    ) -> Option<Slice> {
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

    fn try_go_on(
        &mut self,
        all: &Processors,
        id: usize,
        core: &mut Turn,
        came: CameFrom,
    ) -> Result<Option<Slice>, String> {
        if self.now.is_none() {
            // A container of a stored guest goes on from the copy. A reset inside it starts the firmware.
            self.now = Some(self.guest.start(self.copy.take(), all)?);
            self.starts += 1;
        }
        let boot = self.now.as_mut().expect("the guest has a start");
        boot.apics.set_holder(id);
        // SAFETY: this core runs the processor.
        let p = unsafe { all.at(id) };
        if p.fast_exits > 0 {
            self.guest.exits = self
                .guest
                .exits
                .saturating_add(core::mem::take(&mut p.fast_exits));
            boot.draws = true;
        }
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
        unsafe { p.come_to(core, self.guest.flush_tlb_ctrl) };
        self.guest.before(boot, all, p, core)
    }
}

#[inline]
fn service_host_interrupt() {
    let host_if: u64;
    unsafe {
        core::arch::asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
        if (host_if & 0x200) == 0 {
            core::arch::asm!("sti; nop; nop; cli", options(nomem, nostack));
        } else {
            core::arch::asm!("nop; nop", options(nomem, nostack));
        }
    }
}

pub(super) struct PooledRun<'a> {
    run: SpinMutex<Run<'a>>,
    all: Processors,
    host_xsave: Option<HostXsaveCaps>,
    vmcb_clean_supported: bool,
    host_ucode_rev: u64,
    tsc_hz: u64,
    start: Arc<StartRecord>,
    stop: AtomicBool,
    pub(super) ended: AtomicBool,
}

// SAFETY: the pool runs one processor on one core at a time, and the lock covers the rest.
unsafe impl Sync for PooledRun<'_> {}

impl<'a> PooledRun<'a> {
    pub(super) fn new(run: Run<'a>, all: Processors, start: Arc<StartRecord>) -> Self {
        for count in [&LOCK_WAITS, &LOCK_WAIT_TICKS, &LONGEST_LOCK_WAIT_TICKS] {
            count.store(0, Ordering::Relaxed);
        }
        Self {
            host_xsave: run.guest.host_xsave,
            vmcb_clean_supported: run.guest.vmcb_clean_supported,
            host_ucode_rev: run.guest.host_ucode_rev,
            tsc_hz: run.guest.tsc_hz,
            start,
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
        self.run
            .into_inner()
            .result
            .expect("the guest ends with a result")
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
        self.start.part(Part::Lock, || self.ns(ticks));
        run
    }

    fn ns(&self, ticks: u64) -> u64 {
        ticks.saturating_mul(1000) / (self.tsc_hz / 1_000_000).max(1)
    }

    fn ns_since(&self, began: u64) -> u64 {
        // SAFETY: the instruction only reads the clock of this processor.
        self.ns(unsafe { _rdtsc() }.saturating_sub(began))
    }

    pub(super) fn step(&self, id: usize, core: &mut Turn) -> Slice {
        // SAFETY: see above.
        let began = unsafe { _rdtsc() };
        let cycles = self.start.cycles(cpu::cycles);
        self.start.wants(svm_smp::wanted_clock);
        let slice = self.work(id, core);
        self.start
            .ran(self.ns_since(began), cpu::cycles_since(cycles));
        if matches!(slice, Slice::Rest { .. }) {
            self.start.sleeps(id as u8, || false, cpu::now_nanos);
        }
        slice
    }

    // Handles processor-private MSRs and `PAUSE` without leaving `in_guest` or taking `self.run`.
    fn try_handle_fast_in_guest_exit(&self, p: &mut Processor, code: u64) -> bool {
        match code {
            VMEXIT_PAUSE => true,
            VMEXIT_MSR => {
                let vmcb = p.vmcb;
                let is_write = (unsafe { rd_u64(vmcb, VMCB_EXITINFO1) } & 1) != 0;
                let msr = p.regs.rcx as u32;
                if is_write {
                    let val = (unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF)
                        | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        0x0048 => p.spec_ctrl = val & 0x7,
                        0x0049 => {}
                        0xC000_0103 => p.tsc_aux = val & 0xFFFF_FFFF,
                        _ => return false,
                    }
                } else {
                    let val = match msr {
                        0x0048 => p.spec_ctrl,
                        0x0049 => 0,
                        0xC000_0103 => p.tsc_aux,
                        0x008B => self.host_ucode_rev,
                        0xC001_0114 => 0x0000_0010,
                        0x01A0 => 0x0000_0001,
                        _ => return false,
                    };
                    unsafe { wr_u64(vmcb, SAVE_RAX, val & 0xFFFF_FFFF) };
                    p.regs.rdx = val >> 32;
                }
                unsafe {
                    let rip = rd_u64(vmcb, SAVE_RIP);
                    let next_rip = rd_u64(vmcb, VMCB_NEXT_RIP);
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(2)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
                true
            }
            _ => false,
        }
    }

    fn work(&self, id: usize, core: &mut Turn) -> Slice {
        let mut came = CameFrom::Outside;
        let mut stopped: Option<(Stop, u64)> = None;
        let answered = |stopped: &mut Option<(Stop, u64)>| {
            if let Some((stop, left)) = stopped.take() {
                self.start.answered(stop, self.ns_since(left));
            }
        };
        loop {
            let mut run = self.lock();
            let slice = run.go_on(&self.all, id, core, came);
            came = CameFrom::Guest(run.starts);
            let wakes = run
                .now
                .as_mut()
                .map(|boot| boot.apics.take_wakes())
                .into_iter()
                .flatten();
            // The other processors look at this number under the lock.
            wakes.clone().for_each(|other| {
                UEFI_WAKES[other].fetch_add(1, Ordering::AcqRel);
            });
            // Record any NVMe reads served directly from RAM via `StartReads` without hitting BSP.
            run.guest.disk.drain_prefetched_reads(|bytes, ns| {
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start.read(bytes, ns);
            });
            // Compute the earliest timer/peripheral/slice deadline before releasing `self.run`
            // so processor-private MSR exits (`0x48`/`0x49`/`0xC000_0103`), `PAUSE`, and
            // unrelated physical `INTR` exits can loop lock-free inside `in_guest`, and so
            // dedicated AP cores arm dynamic oneshot LAPIC timers instead of a 1 kHz periodic tick.
            let (fast_deadline_tsc, host_timer_deadline_tsc, host_timer_cap_ms) =
                if slice.is_none() && core.worker.is_some() {
                    run.now.as_ref().map_or((0, None, 4u32), |boot| {
                        let p_ref = unsafe { self.all.at(id) };
                        let now_ns = cpu::now_nanos();
                        let slice_rem_ns = SLICE_BUDGET_NS
                            .saturating_sub(now_ns.saturating_sub(p_ref.slice_start_ns));
                        let hpet_rem_ns = boot
                            .exec
                            .hpet
                            .next_irq_ns()
                            .map_or(u64::MAX, |due| due.saturating_sub(now_ns));
                        let e1000_rem_ns = boot
                            .exec
                            .e1000
                            .irq_due_ns()
                            .map_or(u64::MAX, |due| due.saturating_sub(now_ns));
                        let deadline_rem_ns = run
                            .guest
                            .deadline_ns
                            .map_or(u64::MAX, |dl| dl.saturating_sub(now_ns));
                        let need_periph_poll = id == 0 || (boot.halted & 1) != 0;
                        let host_cap_ms = if need_periph_poll
                            && (boot.exec.e1000.link_up()
                                || run.guest.window_sess.is_some()
                                || run.guest.cfg.role == Role::Preparation)
                        {
                            2
                        } else {
                            4
                        };
                        let hw_cap_ns = slice_rem_ns
                            .min(hpet_rem_ns)
                            .min(e1000_rem_ns)
                            .min(deadline_rem_ns);
                        let now_tsc = unsafe { _rdtsc() };
                        let lapic_due = boot.apics[id]
                            .lapic
                            .next_timer_deadline()
                            .unwrap_or(u64::MAX);
                        let to_tsc = |ns: u64| {
                            now_tsc.saturating_add(
                                (u128::from(ns) * u128::from(self.tsc_hz) / 1_000_000_000) as u64,
                            )
                        };
                        let hw_dl = Some(to_tsc(hw_cap_ns).min(lapic_due));
                        let fast_dl = if boot.wants_still
                            || boot.periph_dirty
                            || run.guest.cfg.role == Role::Preparation
                            || boot.exec.eth_bridge.has_local_rx()
                            || UEFI_STORE_REQ.load(Ordering::Acquire)
                        {
                            0
                        } else {
                            let periph_rem_ns = if need_periph_poll {
                                PERIPH_POLL_INTERVAL_NS
                                    .saturating_sub(now_ns.saturating_sub(boot.last_periph_poll_ns))
                            } else {
                                u64::MAX
                            };
                            let cap_ns = hw_cap_ns.min(periph_rem_ns);
                            if cap_ns == 0 {
                                0
                            } else {
                                to_tsc(cap_ns).min(lapic_due)
                            }
                        };
                        (fast_dl, hw_dl, host_cap_ms)
                    })
                } else {
                    (0, None, 4u32)
                };
            // This processor is outside the guest, so nobody waits for it during the read.
            let fetch = matches!(slice, Some(Slice::Preempted))
                .then(|| run.guest.disk.take_fetch())
                .flatten();
            drop(run);
            for other in wakes {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some(mut fetch) = fetch {
                answered(&mut stopped);
                fetch.read();
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start
                    .read(fetch.piece.bytes.len() as u64, fetch.took_ns);
                self.lock().guest.disk.bring(fetch);
                came = CameFrom::Disk;
                continue;
            }
            answered(&mut stopped);
            if let Some(slice) = slice {
                return slice;
            }
            // SAFETY: this core runs the processor, and `before` made it ready inside `in_guest`.
            let p = unsafe { self.all.at(id) };
            let mut fast_burst = 0u32;
            if core.worker.is_some() {
                core.sync_oneshot_timer(
                    unsafe { _rdtsc() },
                    host_timer_deadline_tsc,
                    self.tsc_hz,
                    host_timer_cap_ms,
                );
            }
            let (code, timing, intr_serviced) = loop {
                let entered = unsafe {
                    if fast_burst == 0 {
                        let event = || {
                            Some(rd_u64(p.vmcb, VMCB_EVENTINJ))
                                .filter(|event| event & (1 << 31) != 0)
                                .map(|event| event as u8)
                        };
                        self.start.mark(Step::Runs, cpu::now_nanos);
                        self.start.works(id as u8, event, cpu::now_nanos);
                    }
                    let entered = _rdtsc();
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
                    if core.worker.is_some() {
                        p.vmcb_clean = VMCB_CLEAN_ALL;
                    }
                    entered
                };
                // SAFETY: the memory of the processor stays until the end of the guest.
                let code = unsafe { rd_u64(p.vmcb, VMCB_EXITCODE) };
                let record_start = !self.start.is_over();
                let is_fast_kind = matches!(code, VMEXIT_MSR | VMEXIT_PAUSE | VMEXIT_INTR);
                let now_tsc = if record_start || (is_fast_kind && fast_deadline_tsc != 0) {
                    unsafe { _rdtsc() }
                } else {
                    0
                };
                let mut intr_serviced = false;
                let fast_eligible = is_fast_kind
                    && fast_deadline_tsc != 0
                    && fast_burst < 64
                    && now_tsc < fast_deadline_tsc
                    && p.slice_exits.saturating_add(1) < SLICE_MAX_EXITS
                    && self.all.has_no_pending_change(p)
                    && !self.stop.load(Ordering::Relaxed)
                    && !UEFI_STOP_REQ.load(Ordering::Relaxed)
                    && !UEFI_GIVES_MEMORY.load(Ordering::Relaxed)
                    && !UEFI_STORE_REQ.load(Ordering::Relaxed)
                    && UEFI_WAKES[id].load(Ordering::Acquire) == p.wakes
                    && unsafe { (rd_u64(p.vmcb, VMCB_EXITINTINFO) & (1 << 31)) == 0 };
                let handled_fast = if !fast_eligible {
                    false
                } else if code == VMEXIT_INTR {
                    core.note_intr_exit();
                    service_host_interrupt();
                    intr_serviced = true;
                    let after_irq_tsc = unsafe { _rdtsc() };
                    let stay_fast = after_irq_tsc < fast_deadline_tsc
                        && self.all.has_no_pending_change(p)
                        && !self.stop.load(Ordering::Relaxed)
                        && !UEFI_STOP_REQ.load(Ordering::Relaxed)
                        && !UEFI_GIVES_MEMORY.load(Ordering::Relaxed)
                        && !UEFI_STORE_REQ.load(Ordering::Relaxed)
                        && UEFI_WAKES[id].load(Ordering::Acquire) == p.wakes;
                    if stay_fast && core.worker.is_some() {
                        core.sync_oneshot_timer(
                            after_irq_tsc,
                            host_timer_deadline_tsc,
                            self.tsc_hz,
                            host_timer_cap_ms,
                        );
                    }
                    stay_fast
                } else {
                    self.try_handle_fast_in_guest_exit(p, code)
                };
                if handled_fast {
                    p.slice_exits = p.slice_exits.saturating_add(1);
                    p.fast_exits = p.fast_exits.saturating_add(1);
                    fast_burst += 1;
                    if record_start {
                        let msr = p.regs.rcx as u32;
                        self.start
                            .part(Part::Inside, || self.ns(now_tsc.saturating_sub(entered)));
                        let done_tsc = unsafe { _rdtsc() };
                        self.start.answered(
                            Stop::of(code, 0, msr),
                            self.ns(done_tsc.saturating_sub(now_tsc)),
                        );
                    }
                    unsafe {
                        wr_u64(p.vmcb, VMCB_EVENTINJ, 0);
                        wr_u32(
                            p.vmcb,
                            VMCB_CLEAN,
                            if self.vmcb_clean_supported {
                                VMCB_CLEAN_ALL
                            } else {
                                0
                            },
                        );
                    }
                    continue;
                }
                self.all.left(id);
                break (
                    code,
                    record_start.then_some((entered, now_tsc)),
                    intr_serviced,
                );
            };
            if matches!(code, VMEXIT_INTR | VMEXIT_NMI) && !intr_serviced {
                core.note_intr_exit();
                // Open the host interrupt window OUTSIDE `self.run` so physical LAPIC timer,
                // IPI, and device IRQ handlers run lock-free without stalling sibling vCPUs.
                service_host_interrupt();
            }
            if let Some((entered, left)) = timing {
                let address = unsafe { rd_u64(p.vmcb, VMCB_EXITINFO2) };
                self.start
                    .part(Part::Inside, || self.ns(left.saturating_sub(entered)));
                stopped = Some((Stop::of(code, address, p.regs.rcx as u32), left));
            }
        }
    }
}

impl PooledGuest for PooledRun<'_> {
    fn run(&self, id: usize, turn: &mut Turn) -> YieldOutcome {
        while !self.stop.load(Ordering::Acquire) {
            turn.sync_clock();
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
                    let rest_ns = until_ns
                        .saturating_sub(cpu::now_nanos())
                        .min(LONGEST_REST_NS);
                    let ticks =
                        (u128::from(rest_ns) * u128::from(cpu::tsc_hz()) / 1_000_000_000) as u64;
                    return YieldOutcome::Halted {
                        deadline_tsc: Some(unsafe { _rdtsc() }.saturating_add(ticks)),
                    };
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
