//! CranOS starts a program before a person needs it and keeps its memory. The first click then
//! continues the program. The work goes on only while nobody needs the computer.

use crate::linux_app::Entry;
use crate::program_note::ProgramNote;
use crate::render::Backend;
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
/// A program that asks the network gets no answer before the click. A lookup of a name gives up after 10 s
/// and leaves an error in the window. The copy is made before, and the lookup goes on after the click.
pub const ONLINE_NS: u64 = 5 * SECOND;
/// The clock of a program goes on while it stands still. A lookup then fails too.
pub const STILL_NS: u64 = 3 * SECOND;
/// A program without a picture after this time never shows one.
pub const FIRST_NS: u64 = 120 * SECOND;
const PASS_NS: u64 = SECOND / 4;

/// A start of this program with an empty home leaves files for the starts of its other containers, see
/// [`crate::container_shaders::clean_name`].
pub fn can_start_clean(entry: &Entry) -> bool {
    entry.render == Some(Backend::Venus) && entry.program() != "zygote" && !entry.vrbus && entry.vr_grant.is_none()
}

/// A Temporary start of the program. Its home is new and lies in the memory of the guest.
pub fn temporary_entry(entry: &Entry) -> Entry {
    let mut temporary = entry.clone();
    (temporary.home, temporary.home_dir) = (None, None);
    temporary
}

/// The program without anything of the person. It runs alone, without a home, a folder or a shared container.
pub fn clean_entry(entry: &Entry) -> Entry {
    let mut clean = temporary_entry(entry);
    clean.share_group = None;
    (clean.vfs_ro, clean.allow_grants) = (false, false);
    clean.clipboard_policy = Default::default();
    clean.mounts.clear();
    clean
}

/// The state of a program in its preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The program still draws.
    Works,
    /// The first picture is complete.
    Complete,
    /// The program shows nothing.
    NoPicture,
    /// The program stood still while it waited for the network. The next try starts it again.
    Again,
}

/// What the guest of the program did since the last look.
#[derive(Clone, Copy, Debug, Default)]
pub struct Signs {
    /// The number of pictures since the start.
    pub pictures: u64,
    /// A processor of the guest works now.
    pub works: bool,
    /// The program asked the network at least one time.
    pub online: bool,
    /// The guest stood still.
    pub still: bool,
}

/// Watches the pictures of one program until the first one is complete.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pictures {
    seen: u64,
    looked_ns: u64,
    age_ns: u64,
    rest_ns: u64,
    work_ns: u64,
    still_ns: u64,
}

impl Pictures {
    pub fn look(&mut self, signs: Signs, now_ns: u64) -> Look {
        let passed = if self.looked_ns == 0 {
            0
        } else {
            now_ns.saturating_sub(self.looked_ns)
        };
        self.looked_ns = now_ns;
        self.still_ns += if signs.still { passed } else { 0 };
        let passed = if signs.still { 0 } else { passed.min(PASS_NS) };
        self.age_ns += passed;
        self.rest_ns += passed;
        self.work_ns += if signs.works { passed } else { 0 };
        if signs.pictures != self.seen {
            if self.seen == 0 {
                self.age_ns = 0;
            }
            self.seen = signs.pictures;
            (self.rest_ns, self.work_ns) = (0, 0);
        }
        let rests = self.rest_ns >= WORK_NS
            || (self.rest_ns >= REST_NS && self.work_ns <= self.rest_ns / 2);
        let latest = if signs.online { ONLINE_NS } else { LATEST_NS };
        match self.seen {
            _ if signs.online && self.still_ns >= STILL_NS => Look::Again,
            0 if self.age_ns >= FIRST_NS => Look::NoPicture,
            0 => Look::Works,
            _ if rests || self.age_ns >= latest => Look::Complete,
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

const START_BYTES: u64 = 2 << 30;
pub const START_PLACES: usize = 2;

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
/// the list. Programs that nobody installed or opened are missing. Programs that this `build` of CranOS
/// cannot keep in this version are missing too.
pub fn order(programs: &[(String, u64)], notes: &[ProgramNote], build: u32) -> Vec<usize> {
    let mut order = Vec::with_capacity(programs.len());
    for (at, (key, version)) in programs.iter().enumerate() {
        if notes
            .iter()
            .find(|note| note.key == *key)
            .is_some_and(|note| note.is_wanted() && !note.refuses(*version, build))
        {
            order.push(at);
        }
    }
    order.sort_by_key(|&at| {
        core::cmp::Reverse(
            notes
                .iter()
                .find(|note| note.key == programs[at].0)
                .map_or(0, |note| note.used),
        )
    });
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: u64 = SECOND / 10;

    fn run(
        pictures: &mut Pictures,
        now: &mut u64,
        seconds: u64,
        mut count: impl FnMut(u64) -> u64,
    ) -> Option<Look> {
        for step in 0..seconds * 10 {
            *now += STEP;
            match pictures.look(
                Signs {
                    pictures: count(step),
                    ..Signs::default()
                },
                *now,
            ) {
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
        assert_eq!(
            run(&mut pictures, &mut now, 5, |_| 50),
            Some(Look::Complete)
        );
        assert!((REST_NS..REST_NS + 2 * STEP).contains(&(now - began)));
    }

    #[test]
    fn a_program_that_loads_is_not_ready() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        // A picture with its name, then 3 s of work without a picture.
        for _ in 0..30 {
            now += STEP;
            assert_eq!(
                pictures.look(
                    Signs {
                        pictures: 1,
                        works: true,
                        ..Signs::default()
                    },
                    now
                ),
                Look::Works
            );
        }
        assert_eq!(
            pictures.look(
                Signs {
                    pictures: 2,
                    works: true,
                    ..Signs::default()
                },
                now + STEP
            ),
            Look::Works
        );
        assert_eq!(run(&mut pictures, &mut now, 1, |_| 2), None);
        assert_eq!(run(&mut pictures, &mut now, 1, |_| 2), Some(Look::Complete));
        // A program can use a processor for ever.
        let (mut pictures, began) = (Pictures::default(), now);
        while pictures.look(
            Signs {
                pictures: 1,
                works: true,
                ..Signs::default()
            },
            now,
        ) == Look::Works
        {
            now += STEP;
        }
        assert!((WORK_NS..WORK_NS + 2 * STEP).contains(&(now - began)));
    }

    #[test]
    fn a_program_that_asks_the_network_is_kept_before_its_error() {
        let signs = |pictures| Signs {
            pictures,
            online: true,
            ..Signs::default()
        };
        let (mut pictures, mut now, began) = (Pictures::default(), SECOND, SECOND);
        // A wheel turns in the window until the lookup ends.
        let mut count = 1;
        while pictures.look(signs(count), now) == Look::Works {
            now += STEP;
            count += 1;
        }
        assert!((ONLINE_NS..ONLINE_NS + 2 * STEP).contains(&(now - began)));
        // Its lookup fails while the guest stands still.
        let mut pictures = Pictures::default();
        assert_eq!(pictures.look(signs(1), now), Look::Works);
        let still = Signs {
            still: true,
            ..signs(1)
        };
        assert_eq!(pictures.look(still, now + STILL_NS / 2), Look::Works);
        assert_eq!(pictures.look(still, now + STILL_NS), Look::Again);
    }

    #[test]
    fn a_program_that_always_draws_gets_a_limit() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(
            run(&mut pictures, &mut now, 30, |step| 1 + step),
            Some(Look::Complete)
        );
        assert!((LATEST_NS..LATEST_NS + 3 * STEP).contains(&(now - SECOND)));
    }

    #[test]
    fn a_program_without_a_picture_ends() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(run(&mut pictures, &mut now, 119, |_| 0), None);
        assert_eq!(
            run(&mut pictures, &mut now, 3, |_| 0),
            Some(Look::NoPicture)
        );
    }

    #[test]
    fn time_counts_only_while_the_program_works() {
        let (mut pictures, mut now) = (Pictures::default(), SECOND);
        assert_eq!(
            pictures.look(
                Signs {
                    pictures: 1,
                    works: true,
                    ..Signs::default()
                },
                now
            ),
            Look::Works
        );
        for _ in 0..1000 {
            now += STEP;
            assert_eq!(
                pictures.look(
                    Signs {
                        pictures: 1,
                        works: true,
                        still: true,
                        ..Signs::default()
                    },
                    now
                ),
                Look::Works
            );
        }
        // One long pass of the desktop is not a rest of the program.
        now += 60 * SECOND;
        assert_eq!(
            pictures.look(
                Signs {
                    pictures: 1,
                    works: true,
                    ..Signs::default()
                },
                now
            ),
            Look::Works
        );
        assert_eq!(run(&mut pictures, &mut now, 2, |_| 1), Some(Look::Complete));
    }

    #[test]
    fn a_temporary_start_has_no_home_and_all_other_settings() {
        let text = "image program+web+render=venus+vcpus=3+home=dir:/vol0/homes/one A program\nimage other Another\n";
        let entries = crate::linux_app::parse(text.as_bytes()).unwrap();
        let temporary = temporary_entry(&entries[0]);
        assert!(!temporary.has_persistent_home() && entries[0].has_persistent_home());
        assert!(temporary.web && temporary.vcpus == 3 && temporary.render == entries[0].render);
        // Without a home nothing changes.
        assert!(temporary_entry(&entries[1]) == entries[1]);
        // The start of the program and the preparation use one name for the copy.
        use crate::system_config::container_key;
        assert_eq!(container_key(&temporary), container_key(&entries[0]));
    }

    #[test]
    fn a_clean_start_has_nothing_of_the_person() {
        let text = "image program+web+render=venus+vfs=ro+share=group+home=dir:/vol0/homes/one+mount=music=/vol0/music:ro \
                    A program\nimage other+web Another program\nimage zygote+render=venus A group\n";
        let entries = crate::linux_app::parse(text.as_bytes()).unwrap();
        let clean = clean_entry(&entries[0]);
        assert_eq!((clean.home, &clean.home_dir, &clean.share_group), (None, &None, &None));
        assert!(clean.mounts.is_empty() && !clean.vfs_ro && !clean.allow_grants);
        assert_eq!((clean.image(), clean.program(), clean.render), ("image", "program", entries[0].render));
        // Its files belong to each container of this program.
        use crate::system_config::container_key;
        assert_eq!(container_key(&clean), container_key(&entries[0]));
        // Only a program with the card of the graphics service leaves files there.
        assert_eq!(entries.iter().map(can_start_clean).collect::<Vec<_>>(), [true, false, false]);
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
            Computer {
                quiet_ns: QUIET_NS - 1,
                ..rests
            },
            Computer {
                full_screen: true,
                ..rests
            },
            Computer {
                works: true,
                ..rests
            },
            Computer { hot: true, ..rests },
            Computer {
                free_bytes: 3 << 30,
                ..rests
            },
            Computer {
                free_places: 1,
                ..rests
            },
        ] {
            assert!(!busy.has_time(), "{busy:?}");
        }
        assert!(
            Computer {
                quiet_ns: 0,
                free_places: 0,
                ..rests
            }
            .goes_on()
        );
        assert!(
            !Computer {
                full_screen: true,
                ..rests
            }
            .goes_on()
        );
    }

    #[test]
    fn the_last_used_program_comes_first() {
        let programs: Vec<_> = ["a", "b", "c", "d"]
            .map(|key| (String::from(key), 7))
            .into();
        let note = |key: &str, used, refused| ProgramNote {
            key: key.into(),
            version: 7,
            used,
            refused,
            installed: true,
            ..ProgramNote::default()
        };
        let mut notes = [
            note("a", 0, 0),
            note("b", 9, 0),
            note("c", 5, 0),
            note("d", 0, 0),
        ];
        assert_eq!(order(&programs, &notes, 1), [1, 2, 0, 3]);
        // One try for each version. An update of the image is another version.
        notes = [
            note("a", 3, 1),
            note("b", 9, 1),
            note("c", 0, 0),
            note("d", 0, 0),
        ];
        assert_eq!(order(&programs, &notes, 1), [2, 3]);
        // Another build of CranOS tries again.
        assert_eq!(order(&programs, &notes, 2), [1, 0, 2, 3]);
        notes[1].version = 6;
        assert_eq!(order(&programs, &notes, 1), [1, 2, 3]);
    }

    #[test]
    fn a_program_that_nobody_chose_never_starts() {
        let programs: Vec<_> = ["found", "opened", "installed"]
            .map(|key| (String::from(key), 7))
            .into();
        assert!(order(&programs, &[], 1).is_empty());
        let note = |key: &str, used, installed| ProgramNote {
            key: key.into(),
            used,
            installed,
            ..Default::default()
        };
        // CranOS can know the size of a copy or a refusal without a choice of a person.
        let mut notes = [
            note("found", 0, false),
            note("opened", 1, false),
            note("installed", 0, true),
        ];
        notes[0].mib = 400;
        assert_eq!(order(&programs, &notes, 1), [1, 2]);
        notes[0].used = 2;
        assert_eq!(order(&programs, &notes, 1), [0, 1, 2]);
    }
}
