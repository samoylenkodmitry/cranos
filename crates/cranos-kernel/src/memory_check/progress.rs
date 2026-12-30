use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_boot_info::bad_memory::{self, Added, BadPages};
use cranos_runtime::memory_check::{Notices, Report, Round};

use crate::read_later::{Look, read_later};
use crate::{forensics, hda, kprintln, mem, nvme, smp, svm_smp, vr_runtime};

use super::api::READING_LIST;
use super::persistence::{TOLD, pages, pages_of, read_raw, write_pages};
use super::worker::{self, DONE, EMPTY, READY, STOPPED};

const REST_AFTER_START_NS: u64 = 10_000_000_000;
const PAUSE_NS: u64 = 8_000_000;
const TAKE_NS: u64 = 50_000_000;
const SAVE_NS: u64 = 5_000_000_000;

type PageListPair = (Option<Vec<u8>>, Option<Vec<u8>>);

pub(super) struct Progress {
    pub(super) round: Round,
    pub(super) runs: bool,
    first_turn: u64,
    last: u64,
    pub(super) began: u64,
    list: BadPages,
    list_is_known: bool,
    pub(super) reading: Look<PageListPair>,
    in_use: Vec<u64>,
    pub(super) notices: Notices,
    unsaved: bool,
    saved: u64,
    pub(super) notice: Option<&'static str>,
    pub(super) changed: bool,
}

impl Progress {
    pub(super) fn new(now: u64) -> Self {
        let list = BadPages::new(unsafe { bad_memory::modules(forensics::smbios_phys()) });
        Self {
            round: Round::new(mem::check_areas()),
            runs: true,
            first_turn: now,
            last: 0,
            began: 0,
            list,
            list_is_known: false,
            reading: Look::new(),
            in_use: Vec::new(),
            notices: Notices::new(list),
            unsaved: false,
            saved: 0,
            notice: None,
            changed: true,
        }
    }

    pub(super) fn take_list(&mut self, list: Option<Vec<u8>>, told: Option<Vec<u8>>) {
        self.list_is_known = true;
        let Some(list) = pages_of(list, self.list.modules()) else {
            return;
        };
        if let Some(told) = pages_of(told, list.modules()) {
            self.notices = Notices::new(told);
        }
        let held = mem::held_bad_pages();
        let mut late = 0;
        for page in pages(&list).filter(|&page| !held.contains(page)) {
            if mem::retire_page(page) {
                late += 1;
            } else if mem::may_use(page) {
                kprintln!("[memory] bad page {:#x} from the list is in use", page);
                self.in_use.push(page);
            } else {
                kprintln!(
                    "[memory] bad page {:#x} from the list belongs to the firmware",
                    page
                );
            }
        }
        kprintln!(
            "[memory] {} bad pages on the list, {} held by the loader, {} taken out now",
            list.pages(),
            held.pages(),
            late
        );
        self.list = list;
        self.changed = true;
        self.tell(false);
    }

    fn tell(&mut self, new_page: bool) {
        let told = self.notices.in_use.pages();
        if let Some(notice) = self.notices.next(new_page, &self.in_use) {
            kprintln!("[memory] notice: {}", notice);
            self.notice = Some(notice);
        }
        if self.notices.in_use.pages() != told {
            write_pages(TOLD, &self.notices.in_use);
        }
    }

    fn save(&mut self, now: u64) {
        if !self.unsaved || (self.runs && self.saved != 0 && now - self.saved < SAVE_NS) {
            return;
        }
        (self.unsaved, self.saved) = (false, now);
        write_pages(bad_memory::FILE, &self.list);
    }

    fn collect(&mut self, state: u8) {
        let (block, found) = worker::take_result(state);
        let Some(found) = found else {
            self.round.stopped();
            return;
        };
        let gib = |round: &Round| round.checked() >> 30;
        let before = gib(&self.round);
        self.round.done(Some(block));
        self.changed |= gib(&self.round) != before;
        if let Some(wrong) = found.first {
            kprintln!(
                "[memory] wrong word at {:#x}: wrote {:#018x}, read {:#018x}",
                wrong.address,
                wrong.wrote,
                wrong.read
            );
        }
        for page in found.doubtful() {
            mem::retire_page(page);
            kprintln!(
                "[memory] page {:#x} was wrong one time, so it is out of use until the next start",
                page
            );
        }
        for page in found.bad() {
            let free = mem::retire_page(page);
            let added = self.list.add(page);
            kprintln!(
                "[memory] page {:#x} is bad, {}, {:?}",
                page,
                if free { "out of use now" } else { "in use" },
                added
            );
            self.in_use.retain(|&used| used != page);
            if !free {
                self.in_use.push(page);
            }
            self.unsaved |= added == Added::New;
            self.changed = true;
            self.tell(added != Added::Known);
        }
    }

    pub(super) fn turn(&mut self, now: u64) {
        match worker::state() {
            EMPTY => {}
            state @ (STOPPED | DONE) => self.collect(state),
            READY if now - self.last > TAKE_NS => worker::stop(),
            _ => return,
        }
        self.save(now);
        let rests = now - self.first_turn < REST_AFTER_START_NS || now - self.last < PAUSE_NS;
        if !self.runs || rests || others_work() || on_battery() {
            return;
        }
        if worker::state() != EMPTY {
            return;
        }
        if !self.list_is_known {
            // The disk can be slow. `poll` takes the answer.
            if !self.reading.is_running() {
                self.reading
                    .start(read_later(|| (read_raw(bad_memory::FILE), read_raw(TOLD))));
                READING_LIST.store(true, Ordering::Release);
            }
            return;
        }
        if self.began == 0 {
            self.began = now;
        }
        let Some(core) = smp::sleeping_core() else {
            return;
        };
        // The search in memory that is in use costs little, but not nothing.
        for _ in 0..8 {
            let Some((start, end)) = self.round.next() else {
                return self.finish(now);
            };
            let claimed = mem::claim_free(start, end, |start, end, listed| {
                worker::arm(core, start, end, listed);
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
        kprintln!(
            "[memory] {} in {} s",
            self.report().line(),
            (now - self.began) / 1_000_000_000
        );
    }

    pub(super) fn report(&self) -> Report {
        Report::new(&self.round, self.runs, &self.list, self.in_use.len() as u32)
    }
}

fn others_work() -> bool {
    svm_smp::guests_run()
        || nvme::background::is_busy()
        || hda::state() == "playing"
        || vr_runtime::is_game_running()
}

fn on_battery() -> bool {
    crate::battery::supply().is_some_and(|supply| !supply.plugged)
}
