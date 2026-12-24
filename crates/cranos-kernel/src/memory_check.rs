//! The check of the free memory after the start. The desktop loop gives one block at a time to a core
//! that sleeps, directly before its own sleep. So the check stands still while the desktop, a guest,
//! a disk or the sound has work. The logic is in [`cranos_runtime::memory_check`].

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use cranos_boot_info::bad_memory::{self, Added, BadPages, MAX_BYTES};
use cranos_runtime::memory_check::{Found, Memory, NOTICE, NOTICE_IN_USE, Report, Round, check};

use crate::desktop::AppId;
use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, fat32, forensics, hda, kprintln, mem, nvme, smp, svm_smp, vr_runtime};

/// The start of the desktop and of its programs comes first.
const REST_AFTER_START_NS: u64 = 10_000_000_000;
/// The time from one block to the next one. A block needs about 2 ms of one core.
const PAUSE_NS: u64 = 8_000_000;
/// A core that did not take its block until then has other work.
const TAKE_NS: u64 = 50_000_000;
/// Each file write holds the desktop loop, so many finds share one.
const SAVE_NS: u64 = 5_000_000_000;

/// The core that gets a block and all users of memory share this word. Only the desktop core starts a
/// block.
static STATE: AtomicU8 = AtomicU8::new(EMPTY);
const EMPTY: u8 = 0;
/// The block waits for its core.
const READY: u8 = 1;
const RUNS: u8 = 2;
/// Somebody needs the memory. The core has not left it yet.
const STOPS: u8 = 3;
/// The core has left the block and there is no result.
const STOPPED: u8 = 4;
const DONE: u8 = 5;

static CORE: AtomicUsize = AtomicUsize::new(0);
static START: AtomicU64 = AtomicU64::new(0);
static END: AtomicU64 = AtomicU64::new(0);
static LISTED: AtomicBool = AtomicBool::new(false);

struct Answer(UnsafeCell<Option<Found>>);
// SAFETY: The core of the block writes it in `RUNS`. The desktop core reads it in `DONE`.
unsafe impl Sync for Answer {}
static ANSWER: Answer = Answer(UnsafeCell::new(None));

/// Ends the check of the block when it overlaps `start..end`. The caller gives this memory to a new
/// owner and holds the lock of its allocator. The wait ends after one step of the check.
#[inline]
pub fn take_back(start: u64, end: u64) {
    if matches!(STATE.load(Ordering::SeqCst), READY | RUNS | STOPS)
        && start < END.load(Ordering::Acquire)
        && START.load(Ordering::Acquire) < end
    {
        stop();
    }
}

/// Ends the check of a block from the list of returned memory.
#[inline]
pub fn take_back_listed() {
    if matches!(STATE.load(Ordering::SeqCst), READY | RUNS | STOPS) && LISTED.load(Ordering::Acquire) {
        stop();
    }
}

#[cold]
fn stop() {
    loop {
        let change = |from, to| STATE.compare_exchange(from, to, Ordering::SeqCst, Ordering::SeqCst);
        match STATE.load(Ordering::SeqCst) {
            READY => _ = change(READY, STOPPED),
            RUNS => _ = change(RUNS, STOPS),
            STOPS => smp::cpu_relax(),
            _ => return,
        }
    }
}

struct Module;

impl Memory for Module {
    #[inline(always)]
    fn write(&mut self, address: u64, value: u64) {
        // Past the cache, so the later read has to ask the memory module.
        unsafe { core::arch::x86_64::_mm_stream_si64(address as *mut i64, value as i64) }
    }

    fn settle(&mut self) {
        unsafe { core::arch::x86_64::_mm_mfence() }
    }

    #[inline(always)]
    fn read(&mut self, address: u64) -> u64 {
        unsafe { (address as *const u64).read_volatile() }
    }
}

/// A sleeping core must stay awake for its block.
#[inline]
pub fn waits_for(core: usize) -> bool {
    STATE.load(Ordering::SeqCst) == READY && CORE.load(Ordering::Acquire) == core
}

/// Checks the block of this core. The core leaves it when `is_free` returns `false`.
pub fn run(core: usize, mut is_free: impl FnMut() -> bool) {
    if !waits_for(core) || STATE.compare_exchange(READY, RUNS, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return;
    }
    let (start, end) = (START.load(Ordering::Acquire), END.load(Ordering::Acquire));
    let found = check(&mut Module, start, end, || STATE.load(Ordering::SeqCst) == RUNS && is_free());
    let result = if found.is_some() { DONE } else { STOPPED };
    unsafe { *ANSWER.0.get() = found };
    STATE.store(result, Ordering::SeqCst);
}

struct Progress {
    round: Round,
    runs: bool,
    first_turn: u64,
    /// The start of the last block.
    last: u64,
    began: u64,
    list: BadPages,
    list_is_known: bool,
    /// The bad pages that the firmware or CranOS still uses.
    in_use: Vec<u64>,
    unsaved: bool,
    saved: u64,
    notice: Option<&'static str>,
    /// The text on the Diagnostics page is not up to date.
    changed: bool,
}

static PROGRESS: SpinMutex<Option<Progress>> = SpinMutex::new(None);

impl Progress {
    fn new(now: u64) -> Self {
        Self {
            round: Round::new(mem::check_areas()),
            runs: true,
            first_turn: now,
            last: 0,
            began: 0,
            list: BadPages::new(unsafe { bad_memory::modules(forensics::smbios_phys()) }),
            list_is_known: false,
            in_use: Vec::new(),
            unsaved: false,
            saved: 0,
            notice: None,
            changed: true,
        }
    }

    /// Takes the list of the last start. A loader from an older installation did not read it, so the
    /// pages can be in use now.
    fn read_list(&mut self) {
        self.list_is_known = true;
        let raw = match fat32::read_file(&path(), MAX_BYTES + 1) {
            Ok(raw) if !raw.is_empty() => raw,
            _ => return,
        };
        let Some(list) = BadPages::decode(&raw).filter(|list| list.modules() == self.list.modules()) else {
            kprintln!("[memory] the list of bad pages is damaged or belongs to other modules, so it starts again");
            return;
        };
        let held = mem::held_bad_pages();
        let mut late = 0;
        for page in pages(&list).filter(|&page| !held.contains(page)) {
            if mem::retire_page(page) {
                late += 1;
            } else {
                kprintln!("[memory] bad page {:#x} from the list is in use or not in the memory of CranOS", page);
                self.in_use.push(page);
            }
        }
        kprintln!("[memory] {} bad pages on the list, {} held by the loader, {} taken out now",
            list.pages(), held.pages(), late);
        self.list = list;
        if !self.in_use.is_empty() {
            self.notice = Some(NOTICE_IN_USE);
        }
        self.changed = true;
    }

    /// Writes the list. The loader reads it at the next start.
    fn save(&mut self, now: u64) {
        if !self.unsaved || (self.runs && self.saved != 0 && now - self.saved < SAVE_NS) {
            return;
        }
        (self.unsaved, self.saved) = (false, now);
        let mut raw = [0; MAX_BYTES];
        let len = self.list.encode(&mut raw);
        match fat32::write_file_safe(&path(), &raw[..len]) {
            Ok(_) => kprintln!("[memory] saved {} bad pages for the next start", self.list.pages()),
            Err(error) => kprintln!("[memory] cannot save the bad pages: {}", error),
        }
    }

    fn collect(&mut self, state: u8) {
        let block = (START.load(Ordering::Acquire), END.load(Ordering::Acquire));
        let found = if state == DONE { unsafe { (*ANSWER.0.get()).take() } } else { None };
        STATE.store(EMPTY, Ordering::SeqCst);
        let Some(found) = found else {
            self.round.stopped();
            return;
        };
        let gib = |round: &Round| round.checked() >> 30;
        let before = gib(&self.round);
        self.round.done(Some(block));
        self.changed |= gib(&self.round) != before;
        if let Some(wrong) = found.first {
            kprintln!("[memory] wrong word at {:#x}: wrote {:#018x}, read {:#018x}", wrong.address, wrong.wrote, wrong.read);
        }
        for page in found.doubtful() {
            mem::retire_page(page);
            kprintln!("[memory] page {:#x} was wrong one time, so it is out of use until the next start", page);
        }
        for page in found.bad() {
            let free = mem::retire_page(page);
            let added = self.list.add(page);
            kprintln!("[memory] page {:#x} is bad, {}, {:?}", page, if free { "out of use now" } else { "in use" }, added);
            self.in_use.retain(|&used| used != page);
            if !free {
                self.in_use.push(page);
            }
            if added != Added::Known && self.list.pages() == 1 {
                self.notice = Some(if free { NOTICE } else { NOTICE_IN_USE });
            }
            self.unsaved |= added == Added::New;
            self.changed = true;
        }
    }

    fn turn(&mut self, now: u64) {
        match STATE.load(Ordering::SeqCst) {
            EMPTY => {}
            state @ (STOPPED | DONE) => self.collect(state),
            READY if now - self.last > TAKE_NS => stop(),
            _ => return,
        }
        self.save(now);
        let rests = now - self.first_turn < REST_AFTER_START_NS || now - self.last < PAUSE_NS;
        if !self.runs || rests || others_work() || on_battery() {
            return;
        }
        if STATE.load(Ordering::SeqCst) != EMPTY {
            return;
        }
        if !self.list_is_known {
            self.read_list();
        }
        if self.began == 0 {
            self.began = now;
        }
        let Some(core) = smp::sleeping_core() else { return };
        // The search in memory that is in use costs little, but not nothing.
        for _ in 0..8 {
            let Some((start, end)) = self.round.next() else {
                return self.finish(now);
            };
            let claimed = mem::claim_free(start, end, |start, end, listed| {
                START.store(start, Ordering::Release);
                END.store(end, Ordering::Release);
                LISTED.store(listed, Ordering::Release);
                CORE.store(core, Ordering::Release);
                STATE.store(READY, Ordering::SeqCst);
            });
            if claimed.is_some() {
                self.last = now;
                smp::wake_sleeping_core(core);
                return;
            }
            self.round.done(None);
        }
    }

    fn finish(&mut self, now: u64) {
        self.runs = false;
        self.changed = true;
        self.save(now);
        kprintln!("[memory] {} in {} s", self.report().line(), (now - self.began) / 1_000_000_000);
    }

    fn report(&self) -> Report {
        Report::new(&self.round, self.runs, &self.list, self.in_use.len() as u32)
    }
}

fn path() -> String {
    alloc::format!("/esp/{}", bad_memory::FILE)
}

fn pages(list: &BadPages) -> impl Iterator<Item = u64> {
    list.ranges().iter().flat_map(|range| (range.start()..range.end()).step_by(bad_memory::PAGE as usize))
}

/// A guest, a disk, the sound or a game uses the memory now. A guest without work does not count.
fn others_work() -> bool {
    svm_smp::guests_run() || nvme::background::is_busy() || hda::state() == "playing" || vr_runtime::is_game_running()
}

/// The check can wait for the power supply. It takes energy.
fn on_battery() -> bool {
    crate::battery::supply().is_some_and(|supply| !supply.plugged)
}

/// One turn of the desktop loop, directly before its sleep.
pub fn turn() {
    let now = cpu::now_nanos();
    let mut progress = PROGRESS.lock();
    progress.get_or_insert_with(|| Progress::new(now)).turn(now);
}

/// Starts a new round. The bad pages stay out of use.
pub fn again() {
    let round = Round::new(mem::check_areas());
    if let Some(progress) = PROGRESS.lock().as_mut().filter(|progress| !progress.runs) {
        (progress.round, progress.runs, progress.began, progress.changed) = (round, true, 0, true);
    }
}

pub fn report() -> Report {
    PROGRESS.lock().as_ref().map_or_else(|| Report { runs: true, ..Report::default() }, Progress::report)
}

/// Shows the notice at the first find and new numbers on an open Diagnostics page.
pub fn tell(shared: &Shared) {
    let (notice, changed) = match PROGRESS.lock().as_mut() {
        Some(progress) => (progress.notice.take(), core::mem::take(&mut progress.changed)),
        None => return,
    };
    if let Some(notice) = notice {
        // Three sentences need more time than a usual notice.
        shared.borrow_mut().desktop.show_toast(notice.into(), cpu::now_nanos() + 12_000_000_000);
    }
    if notice.is_some() || (changed && shared.borrow().desktop.is_visible(AppId::Triage)) {
        shared.borrow_mut().notify();
    }
}
