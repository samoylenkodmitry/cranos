use cranos_runtime::start_reads::{Ahead, Answer, LEAST_ROOM, Lists, PIECE, Reads, end_of_start};

const KIB: u64 = 1 << 10;

fn reads(parts: &[(u64, usize)]) -> Reads {
    let mut reads = Reads::default();
    for &(at, len) in parts {
        reads.add(at, len);
    }
    reads
}

fn disk(at: u64, len: usize) -> Vec<u8> {
    (at..at + len as u64).map(|at| (at / 4096) as u8).collect()
}

fn answer(ahead: &mut Ahead) -> bool {
    let next = ahead.next();
    if let Some((at, len)) = next {
        ahead.came(at, Some(disk(at, len)));
    }
    next.is_some()
}

#[test]
fn near_parts_join() {
    let list = reads(&[
        (0, 4096),
        (900 * KIB, 4096),
        (4096, 8192),
        (40 * KIB, 4096),
        (8192, 4096),
    ]);
    assert_eq!(list.parts(), [0..44 * KIB, 900 * KIB..904 * KIB]);
    assert_eq!(list.bytes(), 48 * KIB);
}

#[test]
fn a_part_between_two_joins_both() {
    let list = reads(&[(0, 4096), (100 * KIB, 4096), (32 * KIB, 40 << 10)]);
    assert_eq!(list.parts(), std::slice::from_ref(&(0..104 * KIB)));
    assert_eq!(list.bytes(), 104 * KIB);
}

#[test]
fn no_part_is_larger_than_a_piece() {
    let step = 256 * KIB;
    let list = reads(
        &(0..10)
            .map(|n| (n * step, step as usize))
            .collect::<Vec<_>>(),
    );
    assert!(
        list.parts()
            .iter()
            .all(|part| part.end - part.start <= PIECE)
    );
    assert_eq!(list.bytes(), 10 * step);
}

#[test]
fn a_list_has_limits() {
    let mut list = Reads::default();
    for n in 0..10_000 {
        list.add(n * PIECE, 4096);
    }
    assert_eq!(list.parts().len(), 4096);
    let mut list = Reads::default();
    for n in 0..2000 {
        list.add(n * 2 * PIECE, PIECE as usize);
    }
    assert_eq!(list.bytes(), 1 << 30);
    list.add(u64::MAX - 10, 4096);
    assert_eq!(list.bytes(), 1 << 30);
}

#[test]
fn a_small_change_is_no_reason_for_a_write() {
    let old = reads(&(0..100).map(|n| (n * PIECE, 100 << 10)).collect::<Vec<_>>());
    let mut new = old.clone();
    assert!(!new.differs(&old));
    new.add(500 * PIECE, 100 << 10);
    assert!(!new.differs(&old));
    for n in 0..5 {
        new.add((600 + n) * PIECE, 100 << 10);
    }
    assert!(new.differs(&old));
    let half = reads(&(0..50).map(|n| (n * PIECE, 100 << 10)).collect::<Vec<_>>());
    assert!(half.differs(&old));
    assert!(old.differs(&Reads::default()));
}

#[test]
fn lists_survive_the_disk() {
    let mut lists = Lists::default();
    for program in 0..10 {
        lists.put(
            program,
            reads(&[(program * PIECE, 4096), ((program + 50) * PIECE, 8192)]),
        );
    }
    // The first two left, because an image keeps eight lists.
    assert!(lists.get(1).is_none());
    lists.put(2, reads(&[(0, 4096)]));
    let read = Lists::from_text(&lists.text()).unwrap();
    assert_eq!(read, lists);
    assert_eq!(
        read.get(2).unwrap().parts(),
        std::slice::from_ref(&(0..4096))
    );
    assert_eq!(read.get(9).unwrap().bytes(), 12288);
}

#[test]
fn a_broken_file_gives_no_list() {
    let mut lists = Lists::default();
    lists.put(7, reads(&[(0, 4096)]));
    let good = lists.text();
    assert!(Lists::from_text(&good).is_some());
    for bad in [
        "",
        "\n",
        "another file\n",
        &good[..good.len() - 1],
        &good.replace("program 7", "0 1000"),
        &good.replace("program 7", "program x"),
        &format!("{good}0 0\n"),
        &format!("{good}0 100001\n"),
        &format!("{good}ffffffffffffffff 1000\n"),
        &format!("{good}nonsense\n"),
        &format!("{good}{}", "program 1\n".repeat(8)),
    ] {
        assert!(Lists::from_text(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn the_program_gets_its_data_from_the_memory() {
    let list = reads(&[(0, 64 << 10), (4 * PIECE, 128 << 10)]);
    let mut ahead = Ahead::new(&list, 8 * PIECE);
    assert!(answer(&mut ahead) && answer(&mut ahead) && !answer(&mut ahead));
    assert!(ahead.is_done());
    for (at, len) in [
        (4 * PIECE + 4096, 8192),
        (0, 64 << 10),
        (4 * PIECE, 4096),
        (4 * PIECE + 12288, 116 << 10),
    ] {
        assert_eq!(ahead.read(at, len), Answer::Data(disk(at, len).into()));
    }
    // Each byte left the memory after its read.
    assert_eq!(ahead.read(0, 4096), Answer::None);
    assert_eq!(ahead.given(), (4, 192 << 10));
}

#[test]
fn a_read_waits_for_its_piece() {
    let list = reads(&(0..8).map(|n| (2 * n * PIECE, 4096)).collect::<Vec<_>>());
    let piece = |n: u64| 2 * n * PIECE;
    let mut ahead = Ahead::new(&list, 20 * PIECE);
    // Four pieces are on their way at one time.
    for n in 0..4 {
        assert_eq!(ahead.next(), Some((piece(n), 4096)));
    }
    assert_eq!(ahead.next(), None);
    assert_eq!(ahead.read(piece(1), 4096), Answer::Soon);
    // The program needs the last part first.
    assert_eq!(ahead.read(piece(7), 4096), Answer::Soon);
    // The disk answers in another order.
    ahead.came(piece(2), Some(disk(piece(2), 4096)));
    assert_eq!(
        ahead.read(piece(2), 4096),
        Answer::Data(disk(piece(2), 4096).into())
    );
    assert_eq!(ahead.next(), Some((piece(7), 4096)));
    assert_eq!(ahead.next(), None);
    ahead.came(piece(7), Some(disk(piece(7), 4096)));
    assert_eq!(
        ahead.read(piece(7), 4096),
        Answer::Data(disk(piece(7), 4096).into())
    );
    assert_eq!(ahead.next(), Some((piece(4), 4096)));
    // No part of the list has these bytes.
    assert_eq!(ahead.read(PIECE, 4096), Answer::None);
    assert_eq!(ahead.read(0, 8192), Answer::None);
    assert_eq!(ahead.read(u64::MAX, 4096), Answer::None);
}

#[test]
fn an_error_ends_the_list() {
    let list = reads(&(0..6).map(|n| (2 * n * PIECE, 4096)).collect::<Vec<_>>());
    for bad in [None, Some(vec![0; 100])] {
        let mut ahead = Ahead::new(&list, 20 * PIECE);
        while ahead.next().is_some() {}
        ahead.came(0, bad);
        assert_eq!(ahead.next(), None);
        assert_eq!(ahead.read(0, 4096), Answer::None);
        assert_eq!(ahead.read(10 * PIECE, 4096), Answer::None);
        // The other pieces were on their way before the error.
        assert!(!ahead.is_done());
        for at in [2 * PIECE, 4 * PIECE, 6 * PIECE] {
            ahead.came(at, Some(disk(at, 4096)));
            assert_eq!(ahead.read(at, 4096), Answer::Data(disk(at, 4096).into()));
        }
        assert!(ahead.is_done());
    }
}

#[test]
fn a_smaller_image_gets_no_read_past_its_end() {
    let list = reads(&[(0, 4096), (2 * PIECE, 4096)]);
    let mut ahead = Ahead::new(&list, 2 * PIECE);
    assert_eq!(ahead.next(), Some((0, 4096)));
    assert_eq!(ahead.next(), None);
}

#[test]
fn the_memory_has_a_limit() {
    let list = reads(
        &(0..100)
            .map(|n| (2 * n * PIECE, PIECE as usize))
            .collect::<Vec<_>>(),
    );
    let mut ahead = Ahead::new(&list, 1000 * PIECE);
    let piece = |n: u64| 2 * n * PIECE;
    let fill = |ahead: &mut Ahead| core::iter::from_fn(|| answer(ahead).then_some(())).count();
    assert_eq!(fill(&mut ahead), 64);

    // The program reads three whole pieces, almost all of another one, and a small part of one more. The fifth
    // one stays, because the program still reads it.
    for n in 0..3 {
        assert_eq!(
            ahead.read(piece(n), PIECE as usize),
            Answer::Data(disk(piece(n), PIECE as usize).into())
        );
    }
    assert_eq!(
        ahead.read(piece(3), 1000 << 10),
        Answer::Data(disk(piece(3), 1000 << 10).into())
    );
    assert_eq!(
        ahead.read(piece(4), 4096),
        Answer::Data(disk(piece(4), 4096).into())
    );
    assert_eq!(fill(&mut ahead), 4);
    assert_eq!(ahead.read(piece(3), 4096), Answer::None);
    assert_eq!(
        ahead.read(piece(4), 4096),
        Answer::Data(disk(piece(4), 4096).into())
    );

    // Pieces on their way take their place in the memory too.
    let mut waiting = Ahead::new(&list, 1000 * PIECE);
    assert_eq!(
        core::iter::repeat_with(|| waiting.next())
            .take(9)
            .flatten()
            .count(),
        4
    );

    // The program waits for a later piece. The oldest one in use leaves for it.
    assert_eq!(ahead.read(piece(90), 4096), Answer::Soon);
    assert!(answer(&mut ahead));
    assert_eq!(
        ahead.read(piece(90), 4096),
        Answer::Data(disk(piece(90), 4096).into())
    );
    assert_eq!(ahead.read(piece(4), 4096), Answer::None);
    assert_eq!(
        ahead.read(piece(5), 4096),
        Answer::Data(disk(piece(5), 4096).into())
    );
}

#[test]
fn a_long_start_gets_all_its_data_from_the_memory() {
    let list = reads(
        &(0..200)
            .map(|n| (2 * n * PIECE, 900 << 10))
            .collect::<Vec<_>>(),
    );
    let mut ahead = Ahead::new(&list, 1000 * PIECE);
    // The program reads two pieces in turn and leaves the last blocks of each one out.
    for pair in 0..100 {
        for step in 0..7 {
            for n in [2 * pair, 2 * pair + 1] {
                while answer(&mut ahead) {}
                let at = 2 * n * PIECE + step * (128 << 10);
                assert_eq!(
                    ahead.read(at, 124 << 10),
                    Answer::Data(disk(at, 124 << 10).into())
                );
            }
        }
    }
    assert_eq!(ahead.given().0, 1400);
}

#[test]
fn a_start_ends_also_without_a_picture() {
    const SECOND: u64 = 1_000_000_000;
    assert_eq!(end_of_start(SECOND, Some(5 * SECOND)), 6 * SECOND);
    assert_eq!(end_of_start(SECOND, None), 31 * SECOND);
    assert_eq!(end_of_start(SECOND, Some(40 * SECOND)), 31 * SECOND);
}

#[test]
fn a_read_takes_its_data_from_several_pieces() {
    // A long read of the last start has pieces of 1 MiB. The next start can cut its reads at other places.
    let list = reads(
        &(0..4)
            .map(|n| (n * PIECE, PIECE as usize))
            .collect::<Vec<_>>(),
    );
    assert_eq!(list.parts().len(), 4);
    let mut ahead = Ahead::new(&list, 5 * PIECE);
    assert!(answer(&mut ahead) && answer(&mut ahead));
    let (half, whole) = (PIECE / 2, PIECE as usize);
    let Answer::Data(data) = ahead.read(half, whole) else {
        panic!("both pieces are in the memory");
    };
    assert_eq!(
        data.slices().map(<[u8]>::len).collect::<Vec<_>>(),
        [whole / 2; 2]
    );
    assert_eq!(data, disk(half, whole).into());
    assert_ne!(data, disk(half + 4096, whole).into());
    assert_eq!(ahead.given(), (1, PIECE));
    // The next read needs a piece on its way or a later one.
    assert_eq!(ahead.next(), Some((2 * PIECE, whole)));
    assert_eq!(ahead.read(PIECE + half, whole), Answer::Soon);
    ahead.came(2 * PIECE, Some(disk(2 * PIECE, whole)));
    assert_eq!(
        ahead.read(PIECE + half, whole),
        Answer::Data(disk(PIECE + half, whole).into())
    );
    assert_eq!(ahead.read(2 * PIECE + half, whole), Answer::Soon);
    assert!(answer(&mut ahead));
    assert_eq!(
        ahead.read(2 * PIECE + half, whole),
        Answer::Data(disk(2 * PIECE + half, whole).into())
    );
    // The list ends in the middle of this read, so the program reads it itself.
    assert_eq!(ahead.read(3 * PIECE + half, whole), Answer::None);
    // The middle pieces left the memory after their last byte.
    assert_eq!(ahead.read(PIECE, 4096), Answer::None);
    assert_eq!(ahead.read(2 * PIECE, 4096), Answer::None);
    assert_eq!(ahead.read(0, 4096), Answer::Data(disk(0, 4096).into()));
}

#[test]
fn a_read_of_two_later_pieces_brings_both_forward() {
    let mut parts: Vec<_> = (0..6).map(|n| (4 * n * PIECE, 4096)).collect();
    parts.extend([(40 * PIECE, PIECE as usize), (41 * PIECE, PIECE as usize)]);
    let mut ahead = Ahead::new(&reads(&parts), 50 * PIECE);
    assert_eq!(ahead.next(), Some((0, 4096)));
    assert_eq!(ahead.read(41 * PIECE - 4096, 8192), Answer::Soon);
    assert_eq!(ahead.next(), Some((40 * PIECE, PIECE as usize)));
    assert_eq!(ahead.next(), Some((41 * PIECE, PIECE as usize)));
    assert_eq!(ahead.next(), Some((4 * PIECE, 4096)));
    // A read with unknown bytes changes nothing.
    assert_eq!(ahead.read(20 * PIECE, 8192), Answer::None);
    ahead.came(0, Some(disk(0, 4096)));
    assert_eq!(ahead.next(), Some((8 * PIECE, 4096)));
}

#[test]
fn a_computer_with_free_memory_holds_the_whole_list() {
    let list = reads(
        &(0..100)
            .map(|n| (2 * n * PIECE, PIECE as usize))
            .collect::<Vec<_>>(),
    );
    let count = |room: usize| {
        let mut ahead = Ahead::new(&list, 1000 * PIECE).with_room(room);
        core::iter::from_fn(|| answer(&mut ahead).then_some(())).count()
    };
    assert_eq!(count(0), LEAST_ROOM / PIECE as usize);
    assert_eq!(count(90 * PIECE as usize), 90);
    assert_eq!(count(usize::MAX), 100);
}

#[test]
fn deeper_prefetch_queue_depth_scales_and_clamps() {
    let parts: Vec<_> = (0..24).map(|n| (2 * n * PIECE, 4096)).collect();
    let list = reads(&parts);

    let mut deep = Ahead::new(&list, 100 * PIECE).with_most_asked(12);
    assert_eq!(
        core::iter::repeat_with(|| deep.next())
            .take(20)
            .flatten()
            .count(),
        12
    );

    let mut clamped_low = Ahead::new(&list, 100 * PIECE).with_most_asked(0);
    assert_eq!(
        core::iter::repeat_with(|| clamped_low.next())
            .take(4)
            .flatten()
            .count(),
        1
    );

    let mut clamped_high = Ahead::new(&list, 100 * PIECE).with_most_asked(64);
    assert_eq!(
        core::iter::repeat_with(|| clamped_high.next())
            .take(24)
            .flatten()
            .count(),
        cranos_runtime::start_reads::MAX_ASKED
    );
}
