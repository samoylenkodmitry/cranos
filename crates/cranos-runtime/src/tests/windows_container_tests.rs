use super::*;

#[test]
fn windows_starts_the_service_of_the_current_settings() {
    let mut file = crate::registry::tests::empty();
    let mut system = Registry::open(&mut file).unwrap();
    assert!(set_clock(&mut system, 'Z').is_err());
    let select = system.find_or_create("Select").unwrap();
    system.set(select, "Current", &Value::Number(12)).unwrap();
    assert!(set_clock(&mut system, 'Z').is_err());
    system.find_or_create(r"ControlSet012\Services").unwrap();
    set_clock(&mut system, 'Z').unwrap();
    let key = system
        .find(r"ControlSet012\Services\CranOS")
        .unwrap()
        .unwrap();
    let command: Vec<u8> = "Z:\\CRANOS.EXE --service\0"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(system.get(key, "ImagePath"), Ok(Some((2, command))));
    assert_eq!(system.get(key, "Start"), Ok(Some((4, vec![2, 0, 0, 0]))));
    let key = system
        .find(r"ControlSet012\Control\TimeZoneInformation")
        .unwrap()
        .unwrap();
    assert_eq!(
        system.get(key, "RealTimeIsUniversal"),
        Ok(Some((4, vec![1, 0, 0, 0])))
    );
}

#[test]
fn set_programs_disables_auto_update_and_maintenance() {
    let mut file = crate::registry::tests::empty();
    let mut software = Registry::open(&mut file).unwrap();
    software
        .find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon")
        .unwrap();
    set_programs(&mut software, 'Z').unwrap();
    let au = software
        .find(r"Policies\Microsoft\Windows\WindowsUpdate\AU")
        .unwrap()
        .unwrap();
    assert_eq!(
        software.get(au, "NoAutoUpdate"),
        Ok(Some((4, vec![1, 0, 0, 0])))
    );
    let maint = software
        .find(r"Microsoft\Windows NT\CurrentVersion\Schedule\Maintenance")
        .unwrap()
        .unwrap();
    assert_eq!(
        software.get(maint, "MaintenanceDisabled"),
        Ok(Some((4, vec![1, 0, 0, 0])))
    );
}

#[test]
fn windows_gets_one_processor_on_a_computer_with_few_cores() {
    for cores in 0..9 {
        assert_eq!(too_few_cores(1, cores), None);
        for wanted in [2, 3, 4] {
            assert_eq!(
                too_few_cores(wanted, cores).is_some(),
                cores < 4,
                "{wanted}/{cores}"
            );
        }
    }
    for wanted in [2, 4] {
        for (cores, few) in [(0, "no core"), (1, "one core"), (3, "3 cores")] {
            let why = format!(
                "this computer has {few} for containers, so Windows gets one processor and not {wanted}"
            );
            assert_eq!(too_few_cores(wanted, cores).unwrap(), why);
        }
    }
}

#[test]
fn the_disk_holds_the_agent() {
    for len in [0, 1, 512, 700_001, 3 << 20] {
        let agent: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let disk = agent_disk(&agent);
        let read = |at: u64, to: &mut [u8; SECTOR]| {
            to.copy_from_slice(&disk[at as usize * SECTOR..][..SECTOR]);
            true
        };
        assert_eq!(partitions(read), Ok(vec![START as u64 * 512]));
        let back = &disk[disk.len() - SECTOR..];
        assert_eq!(&back[..8], b"EFI PART");
        let volume = &disk[START * SECTOR..];
        let half = |at: usize| usize::from(u16::from_le_bytes([volume[at], volume[at + 1]]));
        let (fat, folder) = (half(22), half(14) + 2 * half(22));
        let blocks = u32::from_le_bytes(volume[32..36].try_into().unwrap()) as usize - folder - 32;
        assert!(
            (4085..65_525).contains(&blocks) && fat * 256 >= blocks + 2,
            "{blocks} blocks"
        );
        let entry = &volume[folder * SECTOR + 32..][..32];
        assert_eq!(&entry[..11], FILE);
        let mut block = usize::from(u16::from_le_bytes([entry[26], entry[27]]));
        let mut found = Vec::new();
        while (2..0xFFF8).contains(&block) {
            found.extend_from_slice(&volume[(folder + 32 + block - 2) * SECTOR..][..SECTOR]);
            block = half(SECTOR + block * 2);
        }
        found.truncate(u32::from_le_bytes(entry[28..32].try_into().unwrap()) as usize);
        assert!(found == agent, "the file of {len} bytes is wrong");
    }
}

const SECOND: u64 = 1_000_000_000;

fn did(requests: u64, halts: u64) -> Work {
    Work { requests, halts, all_rest: halts }
}

// The answers of each half second. `work`: is the agent there, the requests and the halts in a second.
fn answers(work: &[(u64, bool, u64, u64)]) -> (Next, u64) {
    let mut preparation = Preparation::new(0);
    let (mut now, mut requests, mut halts) = (0, 0, 0);
    for &(seconds, ready, new_requests, new_halts) in work {
        for _ in 0..2 * seconds {
            (now, requests, halts) = (
                now + SECOND / 2,
                requests + new_requests / 2,
                halts + new_halts / 2,
            );
            let next = preparation.look(now, ready, now, false, did(requests, halts));
            if next != Next::Wait {
                return (next, now / SECOND);
            }
        }
    }
    (Next::Wait, now / SECOND)
}

#[test]
fn a_started_windows_is_stored_when_its_work_ends() {
    // It halts and reads nothing before the sign-in, but no program can open there.
    assert_eq!(
        answers(&[(60, false, 0, 64), (30, true, 900, 0), (20, true, 10, 64)]),
        (Next::Store { quiet: true }, 95)
    );
    // Work on the processor without the disk, and work on the disk between halts.
    assert_eq!(
        answers(&[(50, true, 0, 0), (50, true, 500, 64)]).0,
        Next::Wait
    );
    // The agent goes away for a moment, so the count of the quiet looks starts again.
    let gap = [(4, true, 0, 64), (1, false, 0, 64), (4, true, 0, 64)];
    assert_eq!(answers(&gap).0, Next::Wait);
}

#[test]
fn windows_with_two_processors_is_quiet_when_both_rest() {
    let look = |ready: bool, all_rest: u64| {
        let mut preparation = Preparation::new(0);
        (1..=100).map(|second| {
            let work = Work { requests: 0, halts: 64 * second, all_rest: all_rest * second };
            preparation.look(second * SECOND, ready, second * SECOND, false, work)
        }).find(|next| *next != Next::Wait)
    };
    assert_eq!(look(true, 64), Some(Next::Store { quiet: true }));
    // One processor halts, and the other one works. Before the sign-in this is no fault.
    assert_eq!(look(true, 0), None);
    assert_eq!(look(false, 0), None);
}

#[test]
fn a_preparation_names_the_time_of_its_next_look() {
    let mut preparation = Preparation::new(3 * SECOND);
    for second in 4..100 {
        assert_eq!(preparation.next_look_ns(), second * SECOND);
        let _ = preparation.look(second * SECOND - 1, true, second * SECOND, false, did(0, 0));
        assert_eq!(preparation.next_look_ns(), second * SECOND, "a look before this time changes nothing");
        let _ = preparation.look(second * SECOND, true, second * SECOND, false, did(0, 0));
    }
}

#[test]
fn a_waiting_program_gets_its_windows_after_the_sign_in() {
    let mut preparation = Preparation::new(0);
    assert_eq!(
        preparation.look(60 * SECOND, false, 60 * SECOND, true, did(0, 0)),
        Next::Wait
    );
    assert_eq!(
        preparation.look(60 * SECOND + 1, true, 60 * SECOND, true, did(9000, 0)),
        Next::Store { quiet: false }
    );
}

#[test]
fn a_copy_has_the_clock_service_when_windows_starts_it() {
    for wanted in [true, false] {
        let mut preparation = Preparation::new(0);
        // The service worked before Windows restarted itself, and it starts again after the sign-in.
        for second in 1..=40 {
            let next = preparation.look(
                second * SECOND,
                second > 20,
                second.min(12) * SECOND,
                wanted,
                did(0, 64 * second),
            );
            assert_eq!(next, Next::Wait, "{second}");
        }
        assert_eq!(
            preparation.look(41 * SECOND, true, 41 * SECOND, wanted, did(0, 64 * 41)),
            Next::Store { quiet: !wanted }
        );
        // Windows refuses the service.
        let mut preparation = Preparation::new(0);
        let limit = Preparation::LONGEST_CLOCK_NS / SECOND;
        let stored = (1..).find(|&second| {
            preparation.look(second * SECOND, true, 0, wanted, did(0, 64 * second))
                == Next::Store { quiet: !wanted }
        });
        assert_eq!(stored, Some(limit + 2));
    }
}

#[test]
fn a_windows_that_stands_still_does_not_hold_the_waiting_program() {
    // It stops before the sign-in, or after it, when the agent does not answer any more.
    assert_eq!(
        answers(&[(30, false, 900, 0), (100, false, 0, 0)]),
        (Next::StandsStill, 91)
    );
    assert_eq!(
        answers(&[(30, true, 900, 0), (100, false, 0, 0)]),
        (Next::StandsStill, 91)
    );
    // Work on the processor alone is no fault while the agent answers.
    assert_eq!(answers(&[(300, true, 0, 0)]).0, Next::Wait);
    assert_eq!(answers(&[(300, false, 0, 64)]).0, Next::Wait);
    assert_eq!(answers(&[(300, false, 2, 0)]).0, Next::Wait);
}

#[test]
fn a_program_that_starts_goes_first_for_a_limited_time() {
    let mut give_way = GiveWay::default();
    assert!(!give_way.waits(SECOND, false));
    assert!(give_way.waits(2 * SECOND, true));
    assert!(give_way.waits(31 * SECOND, true));
    // This program never shows a window.
    assert!(!give_way.waits(32 * SECOND, true));
    assert!(!give_way.waits(90 * SECOND, true));
    // The next program goes first again.
    assert!(!give_way.waits(91 * SECOND, false));
    assert!(give_way.waits(92 * SECOND, true));
}

#[test]
fn the_time_without_work_counts_for_no_limit() {
    // Windows stands still between two looks for longer than each limit.
    let pause = 2 * Preparation::LONGEST_START_NS;
    for ready in [false, true] {
        let mut preparation = Preparation::new(0);
        assert_eq!(
            preparation.look(10 * SECOND, ready, 0, false, did(900, 0)),
            Next::Wait
        );
        preparation.stood_still(pause);
        assert_eq!(
            preparation.look(pause + 11 * SECOND, ready, 0, false, did(900, 0)),
            Next::Wait
        );
    }
    // The clock service asks again after the pause, so its old question does not count.
    let mut preparation = Preparation::new(0);
    assert_eq!(
        preparation.look(60 * SECOND, true, 60 * SECOND, false, did(0, 64)),
        Next::Wait
    );
    preparation.stood_still(10 * SECOND);
    assert!(!preparation.clock_works(70 * SECOND, 60 * SECOND));
    assert!(preparation.clock_works(71 * SECOND, 71 * SECOND));
}

#[test]
fn a_windows_that_never_rests_or_never_signs_in_has_a_limit() {
    let (next, at) = answers(&[(10, false, 0, 0), (1000, true, 900, 0)]);
    // A later copy would not be better.
    assert_eq!(next, Next::Store { quiet: true });
    assert!((910..=915).contains(&at), "{at}");
    let (next, at) = answers(&[(5000, false, 0, 64)]);
    assert_eq!(next, Next::GiveUp);
    assert!((1200..=1202).contains(&at), "{at}");
}
