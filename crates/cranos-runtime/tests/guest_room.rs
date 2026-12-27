use cranos_runtime::guest_room::{
    LINUX_GROWTH, LINUX_START, Memory, Need, Reserves, TAKES_ALL, TOO_MANY, window_place,
};
use cranos_runtime::user_message::app_launch_failure;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn open_all(total: u64, each: u64, places: usize) -> (usize, u64) {
    // The desktop and its services take this much before the first program.
    let mut free = total - GIB;
    let mut reserves = Reserves::new();
    for id in 0..places as u64 {
        if reserves
            .claim(
                id,
                Need::LINUX,
                Memory {
                    free,
                    saved_copies: 0,
                },
            )
            .is_err()
        {
            return (id as usize, free);
        }
        free -= each;
        reserves.started(id);
    }
    (places, free)
}

#[test]
fn no_running_program_loses_memory_for_a_new_one() {
    for total in [8 * GIB, 16 * GIB, 64 * GIB] {
        for each in [100 * MIB, 344 * MIB, LINUX_START] {
            let (programs, free) = open_all(total, each, 1000);
            // All programs grow at the same time, also the last one.
            assert!(
                free >= programs as u64 * LINUX_GROWTH,
                "{total} {each}: {programs} programs"
            );
        }
    }
}

#[test]
fn a_computer_opens_as_many_programs_as_its_memory_holds() {
    let small = |total| open_all(total, 344 * MIB, 32).0;
    assert_eq!(
        (small(8 * GIB), small(16 * GIB), small(64 * GIB)),
        (9, 20, 32)
    );
}

#[test]
fn a_refusal_changes_nothing_and_a_closed_program_makes_place() {
    let mut reserves = Reserves::new();
    let memory = |free| Memory {
        free,
        saved_copies: 0,
    };
    reserves.claim(1, Need::LINUX, memory(2 * GIB)).unwrap();
    reserves.started(1);
    let held = reserves.held();
    let free = Need::LINUX.total() + LINUX_GROWTH - 100 * MIB;
    assert_eq!(reserves.claim(2, Need::LINUX, memory(free)), Err(100 * MIB));
    assert_eq!(reserves.held(), held);
    reserves.release(1);
    assert_eq!(reserves.claim(2, Need::LINUX, memory(free)), Ok(()));
}

#[test]
fn growth_inside_the_reserve_changes_nothing_for_the_next_start() {
    let mut reserves = Reserves::new();
    let memory = |free| Memory {
        free,
        saved_copies: 0,
    };
    reserves.claim(1, Need::LINUX, memory(2 * GIB)).unwrap();
    reserves.started(1);
    let missing = |reserves: &Reserves, grown| reserves.missing(Need::LINUX, memory(GIB - grown));
    let before = missing(&reserves, 0);
    for grown in [100 * MIB, LINUX_GROWTH] {
        reserves.set_grown(1, grown);
        assert_eq!(missing(&reserves, grown), before);
    }
    // More than the reserve takes free memory. The guest can also give memory back.
    reserves.set_grown(1, LINUX_GROWTH + 100 * MIB);
    assert_eq!(
        (
            reserves.held(),
            missing(&reserves, LINUX_GROWTH + 100 * MIB)
        ),
        (0, before + 100 * MIB)
    );
    reserves.set_grown(1, 0);
    assert_eq!(reserves.held(), LINUX_GROWTH);
}

#[test]
fn two_starts_at_the_same_time_do_not_get_the_same_memory() {
    let mut reserves = Reserves::new();
    let memory = Memory {
        free: Need::LINUX.total(),
        saved_copies: 0,
    };
    assert_eq!(reserves.claim(1, Need::LINUX, memory), Ok(()));
    // The first one did not take its memory yet.
    assert_eq!(
        reserves.claim(2, Need::LINUX, memory),
        Err(Need::LINUX.total())
    );
}

#[test]
fn a_start_that_fails_gives_its_whole_reserve_back() {
    let mut reserves = Reserves::new();
    let memory = Memory {
        free: 2 * Need::LINUX.total(),
        saved_copies: 0,
    };
    reserves.claim(1, Need::LINUX, memory).unwrap();
    let held = reserves.held();
    // The guest ends before its first picture. It never told that it has its memory.
    reserves.claim(2, Need::LINUX, memory).unwrap();
    assert_eq!(reserves.held(), 2 * held);
    reserves.release(2);
    assert_eq!(reserves.held(), held);
    // Late news from the ended guest changes nothing for the others.
    reserves.started(2);
    reserves.set_grown(2, GIB);
    reserves.set_programs(2, 5);
    assert_eq!(reserves.held(), held);
    assert_eq!(reserves.claim(3, Need::LINUX, memory), Ok(()));
}

#[test]
fn only_a_copy_with_its_place_on_a_disk_is_free_memory() {
    let mut reserves = Reserves::new();
    let free = Need::LINUX.total() - 200 * MIB;
    assert_eq!(
        reserves.claim(
            1,
            Need::LINUX,
            Memory {
                free,
                saved_copies: 0
            }
        ),
        Err(200 * MIB)
    );
    assert_eq!(
        reserves.claim(
            1,
            Need::LINUX,
            Memory {
                free,
                saved_copies: 200 * MIB
            }
        ),
        Ok(())
    );
}

#[test]
fn each_program_of_a_shared_guest_and_a_large_guest_hold_their_own_reserve() {
    let mut reserves = Reserves::new();
    let memory = Memory {
        free: 64 * GIB,
        saved_copies: 0,
    };
    reserves.claim(1, Need::LINUX, memory).unwrap();
    reserves.started(1);
    reserves.set_programs(1, 3);
    assert_eq!(reserves.held(), 3 * LINUX_GROWTH);
    // One more program in the guest needs its own growth too.
    let free = |free| Memory {
        free,
        saved_copies: 0,
    };
    assert_eq!(
        reserves.missing(Need::LINUX, free(3 * LINUX_GROWTH + LINUX_START)),
        LINUX_GROWTH
    );
    assert_eq!(
        reserves.missing(Need::LINUX, free(4 * LINUX_GROWTH + LINUX_START)),
        0
    );
    // The guest stays for a moment after its last program.
    reserves.set_programs(1, 0);
    assert_eq!(reserves.held(), LINUX_GROWTH);
    reserves
        .claim(
            2,
            Need {
                start: 8 * GIB,
                growth: 2 * GIB,
            },
            memory,
        )
        .unwrap();
    assert_eq!(reserves.held(), LINUX_GROWTH + 10 * GIB);
    reserves.started(2);
    assert_eq!(reserves.held(), LINUX_GROWTH + 2 * GIB);
}

#[test]
fn each_guest_without_a_place_for_its_window_gets_a_reason() {
    assert_eq!(window_place(0, 32, false), Ok(()));
    assert_eq!(window_place(31, 32, false), Ok(()));
    assert_eq!(window_place(32, 32, false), Err(TOO_MANY));
    assert_eq!(window_place(1, 32, true), Err(TAKES_ALL));

    // The text is the same for each system and each program.
    for name in ["Notes", "Windows 11"] {
        let text =
            |open, alone| app_launch_failure(name, window_place(open, 32, alone).unwrap_err());
        assert_eq!(
            text(32, false),
            format!(
                "{name} cannot start: too many programs are open. Close another program and retry."
            )
        );
        assert_eq!(
            text(1, true),
            format!(
                "{name} cannot start: the window of a build or of another computer is open. Close it first."
            )
        );
    }
}
