//! CranOS starts a program before a person needs it and keeps its memory. The first click then
//! continues the program. The work goes on only while nobody needs the computer.

use crate::program_note::ProgramNote;
use alloc::string::String;
use alloc::vec::Vec;

const SECOND: u64 = 1_000_000_000;
/// The person did nothing for this time before CranOS prepares a program.
pub const QUIET_NS: u64 = 10 * SECOND;
/// A program that draws nothing for this time waits for the person.
pub const REST_NS: u64 = 3 * SECOND / 2;
/// A program can load something for its next picture. It then uses a processor for most of the time. After
/// this time it waits, and its processor time has another reason.
pub const WORK_NS: u64 = 3 * REST_NS;
/// Some programs draw without an end, for example a cursor that blinks. This time after the first
/// picture is enough.
pub const LATEST_NS: u64 = 15 * SECOND;
/// A program without a picture after this time never shows one.
pub const FIRST_NS: u64 = 120 * SECOND;
/// The most time that one look adds. A desktop that stands still says nothing about the program.
const PASS_NS: u64 = SECOND / 4;

/// The state of a program in its preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The program still draws.
    Works,
    /// The first picture is complete.
    Complete,
    /// The program shows nothing.
    NoPicture,
}

/// Watches the pictures of one program until the first one is complete.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pictures {
    seen: u64,
    looked_ns: u64,
    /// The work time since the start or since the first picture.
    age_ns: u64,
    /// The time since the last picture, and the part of it with work on a processor.
    rest_ns: u64,
    work_ns: u64,
}

impl Pictures {
    /// `count`: the number of pictures until now. `works`: a processor of the guest works now. `still`: the
    /// guest stood still since the last look.
    pub fn look(&mut self, count: u64, works: bool, now_ns: u64, still: bool) -> Look {
        let passed = now_ns.saturating_sub(self.looked_ns).min(PASS_NS);
        let passed = if self.looked_ns == 0 || still { 0 } else { passed };
        self.looked_ns = now_ns;
        self.age_ns += passed;
        self.rest_ns += passed;
        self.work_ns += if works { passed } else { 0 };
        if count != self.seen {
            if self.seen == 0 {
                self.age_ns = 0;
            }
            self.seen = count;
            (self.rest_ns, self.work_ns) = (0, 0);
        }
        let rests = self.rest_ns >= WORK_NS || (self.rest_ns >= REST_NS && self.work_ns <= self.rest_ns / 2);
        match self.seen {
            0 if self.age_ns >= FIRST_NS => Look::NoPicture,
            0 => Look::Works,
            _ if rests || self.age_ns >= LATEST_NS => Look::Complete,
            _ => Look::Works,
        }
    }
}

/// What the computer does now.
#[derive(Clone, Copy, Debug)]
pub struct Computer {
    /// The time since the last input of the person.
    pub quiet_ns: u64,
    /// A program fills the screen, or a headset shows one.
    pub full_screen: bool,
    /// An install, a build, a start, a restart or a load of saved memory runs.
    pub works: bool,
    pub hot: bool,
    pub free_bytes: u64,
    pub free_places: usize,
}

/// A program can need this much while it starts. The person gets the same again.
const START_BYTES: u64 = 2 << 30;
const START_PLACES: usize = 2;

impl Computer {
    /// CranOS can start the preparation of a program.
    pub fn has_time(&self) -> bool {
        self.quiet_ns >= QUIET_NS
            && self.goes_on()
            && self.free_bytes >= 2 * START_BYTES
            && self.free_places >= START_PLACES
    }

    /// A preparation that runs can go on. A person can move the pointer during it.
    pub fn goes_on(&self) -> bool {
        !self.full_screen && !self.works && !self.hot
    }
}

/// Puts the programs into the order of their preparation: the last used one first, then the order of
/// the list. Programs that CranOS cannot keep in this version are missing.
pub fn order(programs: &[(String, u64)], notes: &[ProgramNote]) -> Vec<usize> {
    let note = |at: usize| notes.iter().find(|note| note.key == programs[at].0);
    let mut order: Vec<_> =
        (0..programs.len()).filter(|&at| !note(at).is_some_and(|note| note.refuses(programs[at].1))).collect();
    order.sort_by_key(|&at| core::cmp::Reverse(note(at).map_or(0, |note| note.used)));
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: u64 = SECOND / 10;

    fn run(pictures: &mut Pictures, now: &mut u64, seconds: u64, mut count: impl FnMut(u64) -> u64) -> Option<Look> {
        for step in 0..seconds * 10 {
            *now += STEP;
            match pictures.look(count(step), false, *now, false) {
                Look::Works => {}
                look => return Some(look),
            }
        }
        None
    }

    #[test]
    fn a_picture_is_complete_when_the_program_rests() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(run(&mut pictures, &mut now, 20, |_| 0), None);
        // The first window comes empty. The program draws its content for 5 s.
        assert_eq!(run(&mut pictures, &mut now, 5, |step| 1 + step), None);
        let began = now;
        assert_eq!(run(&mut pictures, &mut now, 5, |_| 50), Some(Look::Complete));
        assert!((REST_NS..REST_NS + 2 * STEP).contains(&(now - began)));
    }

    #[test]
    fn a_program_that_loads_is_not_ready() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        // A picture with its name, then 3 s of work without a picture.
        for _ in 0..30 {
            now += STEP;
            assert_eq!(pictures.look(1, true, now, false), Look::Works);
        }
        assert_eq!(pictures.look(2, true, now + STEP, false), Look::Works);
        assert_eq!(run(&mut pictures, &mut now, 1, |_| 2), None);
        assert_eq!(run(&mut pictures, &mut now, 1, |_| 2), Some(Look::Complete));
        // A program can use a processor for ever.
        let (mut pictures, began) = (Pictures::default(), now);
        while pictures.look(1, true, now, false) == Look::Works {
            now += STEP;
        }
        assert!((WORK_NS..WORK_NS + 2 * STEP).contains(&(now - began)));
    }

    #[test]
    fn a_program_that_always_draws_gets_a_limit() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(run(&mut pictures, &mut now, 30, |step| 1 + step), Some(Look::Complete));
        assert!((LATEST_NS..LATEST_NS + 3 * STEP).contains(&(now - SECOND)));
    }

    #[test]
    fn a_program_without_a_picture_ends() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(run(&mut pictures, &mut now, 119, |_| 0), None);
        assert_eq!(run(&mut pictures, &mut now, 3, |_| 0), Some(Look::NoPicture));
    }

    #[test]
    fn time_counts_only_while_the_program_works() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(pictures.look(1, true, now, false), Look::Works);
        for _ in 0..1000 {
            now += STEP;
            assert_eq!(pictures.look(1, true, now, true), Look::Works);
        }
        // One long pass of the desktop is not a rest of the program.
        now += 60 * SECOND;
        assert_eq!(pictures.look(1, true, now, false), Look::Works);
        assert_eq!(run(&mut pictures, &mut now, 2, |_| 1), Some(Look::Complete));
    }

    #[test]
    fn a_person_goes_first() {
        let rests = Computer {
            quiet_ns: QUIET_NS,
            full_screen: false,
            works: false,
            hot: false,
            free_bytes: 8 << 30,
            free_places: 3,
        };
        assert!(rests.has_time());
        for busy in [
            Computer { quiet_ns: QUIET_NS - 1, ..rests },
            Computer { full_screen: true, ..rests },
            Computer { works: true, ..rests },
            Computer { hot: true, ..rests },
            Computer { free_bytes: 3 << 30, ..rests },
            Computer { free_places: 1, ..rests },
        ] {
            assert!(!busy.has_time(), "{busy:?}");
        }
        assert!(Computer { quiet_ns: 0, free_places: 0, ..rests }.goes_on());
        assert!(!Computer { full_screen: true, ..rests }.goes_on());
    }

    #[test]
    fn the_last_used_program_comes_first() {
        let programs: Vec<_> = ["a", "b", "c", "d"].map(|key| (String::from(key), 7)).into();
        let note = |key: &str, used, refused| ProgramNote {
            key: key.into(),
            version: 7,
            used,
            refused,
            ..ProgramNote::default()
        };
        assert_eq!(order(&programs, &[]), [0, 1, 2, 3]);
        assert_eq!(order(&programs, &[note("c", 5, false), note("b", 9, false)]), [1, 2, 0, 3]);
        // One try for each version. An update of the image is another version.
        let mut notes = [note("a", 3, true), note("b", 9, true)];
        assert_eq!(order(&programs, &notes), [2, 3]);
        notes[1].version = 6;
        assert_eq!(order(&programs, &notes), [1, 2, 3]);
    }
}
