use cranos_runtime::read_later::{
    Answers, BLOCK, Kept, NOT_HERE, Parts, Question, Range, Request, TOO_MUCH,
};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::vfs_bridge::{OP_READ, OP_STAT, STATUS_EIO, STATUS_ENOENT};

fn block(next: u64) -> Vec<u8> {
    let mut block = vec![0; BLOCK];
    block[..8].copy_from_slice(&next.to_le_bytes());
    block
}

fn lengths(answers: &mut Answers, starts: &[u64]) -> Vec<Option<usize>> {
    let mut length = |start: u64| {
        let (mut at, mut count) = (start, 0);
        while at != 0 {
            let mut data = [0; BLOCK];
            answers.read(0, at * BLOCK as u64, &mut data).ok()?;
            at = u64::from_le_bytes(data[..8].try_into().unwrap());
            count += 1;
        }
        Some(count)
    };
    starts.iter().map(|start| length(*start)).collect()
}

fn run<T>(
    mut reader: impl FnMut(&mut Answers) -> T,
    mut disk: impl FnMut(Range) -> Result<Vec<u8>, &'static str>,
) -> (T, usize, usize) {
    let (mut answers, mut runs, mut requests) = (Answers::default(), 0, 0);
    loop {
        let result = reader(&mut answers);
        runs += 1;
        let open = answers.take_open();
        if open.is_empty() {
            return (result, runs, requests);
        }
        for question in open {
            requests += 1;
            let Question::Disk(range) = question else {
                panic!("{question:?}")
            };
            answers.put_disk(range, disk(range));
        }
    }
}

#[test]
fn a_reader_gets_all_data_after_some_runs() {
    // Two lists: 1 to 4 and 10 to 11.
    let disk = |range: Range| {
        assert_eq!((range.disk, range.len), (0, BLOCK));
        Ok(block(match range.at / BLOCK as u64 {
            4 | 11 => 0,
            at => at + 1,
        }))
    };
    let (result, runs, requests) = run(|answers| lengths(answers, &[1, 10]), disk);
    assert_eq!(result, [Some(4), Some(2)]);
    // One run finds the next question of each list. No block comes from the disk twice.
    assert_eq!((runs, requests), (5, 6));
}

#[test]
fn a_reader_sees_the_error_of_a_disk() {
    let disk = |range: Range| {
        if range.at == 2 * BLOCK as u64 {
            Err("medium error")
        } else {
            Ok(block(range.at / BLOCK as u64 + 1))
        }
    };
    let reader = |answers: &mut Answers| {
        let mut data = [0; BLOCK];
        answers.read(0, BLOCK as u64, &mut data)?;
        answers.read(0, 2 * BLOCK as u64, &mut data)
    };
    assert_eq!(run(reader, disk).0, Err("medium error"));
    // The disk ends in the first block.
    let mut data = [0; 200];
    assert_eq!(
        run(
            |answers| answers.read(0, 0, &mut data[..100]),
            |_| Ok(vec![0; 100])
        )
        .0,
        Ok(())
    );
    assert_eq!(
        run(
            |answers| answers.read(0, 0, &mut data),
            |_| Ok(vec![0; 100])
        )
        .0,
        Err("the disk ends before this place")
    );
}

#[test]
fn small_records_share_a_request() {
    const RECORDS: usize = 400;
    let sum = |answers: &mut Answers| {
        let mut record = [0; 256];
        (0..RECORDS)
            .map(|index| {
                answers
                    .read(0, 1000 + index as u64 * 256, &mut record)
                    .map_or(0, |()| usize::from(record[3]))
            })
            .sum()
    };
    let data = |range: Range| {
        Ok((range.at..range.at + range.len as u64)
            .map(|at| (at % 251) as u8)
            .collect::<Vec<_>>())
    };
    let expected = (0..RECORDS)
        .map(|index| (1003 + index * 256) % 251)
        .sum::<usize>();
    assert_eq!(run(sum, data), (expected, 2, 1));
    // A bad block hides only its own records.
    let bad = 5;
    let mut failed = 0;
    let (some, runs, requests) = run(sum, |range| {
        if (range.at..range.at + range.len as u64).contains(&(bad * BLOCK as u64)) {
            failed += 1;
            return Err("medium error");
        }
        data(range)
    });
    let hidden = |index: &usize| {
        let at = 1000 + index * 256;
        (at / BLOCK..=(at + 255) / BLOCK).contains(&(bad as usize))
    };
    assert_eq!(
        some,
        expected
            - (0..RECORDS)
                .filter(hidden)
                .map(|index| (1003 + index * 256) % 251)
                .sum::<usize>()
    );
    assert_eq!((runs, requests, failed), (3, 1 + 26, 2));
}

#[test]
fn a_question_stays_until_it_has_an_answer() {
    let mut answers = Answers::default();
    let mut data = [7; BLOCK];
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    let range = Range {
        disk: 3,
        at: 0,
        len: BLOCK,
    };
    assert_eq!(answers.take_open(), [Question::Disk(range)]);
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.take_open(), [Question::Disk(range)]);
    assert_eq!(data, [7; BLOCK]);
    answers.put_disk(range, Ok(block(5)));
    assert_eq!(answers.read(3, 0, &mut data), Ok(()));
    assert_eq!(data[0], 5);
    assert_eq!(answers.read(3, 9, &mut data[..100]), Ok(()));
    // Another disk or the next block is another question.
    assert_eq!(answers.read(4, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.read(3, 9, &mut data), Err(NOT_HERE));
    assert_eq!(
        answers.take_open(),
        [
            Question::Disk(Range {
                disk: 3,
                at: BLOCK as u64,
                len: BLOCK
            }),
            Question::Disk(Range { disk: 4, ..range })
        ]
    );
}

#[test]
fn a_reader_of_too_much_data_ends() {
    let mut large = vec![0; 1 << 20];
    let mut reader = |answers: &mut Answers| -> Result<u64, &'static str> {
        for at in 0.. {
            answers.read(0, at << 20, &mut large)?;
        }
        unreachable!()
    };
    let (result, _, requests) = run(&mut reader, |range| Ok(vec![0; range.len]));
    assert_eq!(result, Err(TOO_MUCH));
    // Each request has 256 KiB.
    assert!((60 * 4..=64 * 4).contains(&requests), "{requests}");
}

#[test]
fn the_storage_service_answers_too() {
    let request = |op, arg0| Request {
        vol: "vol0".into(),
        op,
        arg0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: b"/vol0/a".to_vec(),
    };
    let reply = VfsMessage {
        status: 0,
        arg0: 3,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: b"abc".to_vec(),
    };
    let mut answers = Answers::default();
    assert_eq!(answers.ask(request(OP_STAT, 0)), Err(STATUS_EIO));
    assert_eq!(answers.ask(request(OP_READ, 0)), Err(STATUS_EIO));
    assert_eq!(
        answers.take_open(),
        [
            Question::Service(request(OP_STAT, 0)),
            Question::Service(request(OP_READ, 0))
        ]
    );
    answers.put_service(request(OP_READ, 0), Ok(reply.clone()));
    answers.put_service(request(OP_STAT, 0), Err(STATUS_ENOENT));
    assert_eq!(answers.ask(request(OP_READ, 0)), Ok(reply));
    assert_eq!(answers.ask(request(OP_STAT, 0)), Err(STATUS_ENOENT));
    assert!(answers.take_open().is_empty());
    assert_eq!(answers.ask(request(OP_READ, 3)), Err(STATUS_EIO));
}

#[test]
fn a_result_is_complete_only_without_a_new_error() {
    // The reader looks at two disks. One of them is broken.
    let mut complete = Vec::new();
    let (results, runs, _) = run(
        |answers| {
            complete.push([1, 2].map(|disk| {
                let before = answers.failures();
                let mut data = [0; BLOCK];
                for at in [0, 1] {
                    // It goes on after an error.
                    let _ = answers.read(disk, at * BLOCK as u64, &mut data);
                }
                answers.failures() == before
            }));
            complete.len()
        },
        |range| if range.disk == 1 { Ok(vec![1; range.len]) } else { Err("no answer") },
    );
    assert_eq!(results, runs);
    assert_eq!(complete[0], [false, false], "the first run has no data yet");
    assert_eq!(complete.last(), Some(&[true, false]));

    let mut answers = Answers::default();
    let request = Request { vol: "vol0".into(), op: OP_STAT, arg0: 0, arg1: 0, aux0: 0, aux1: 0, payload: vec![] };
    assert!(answers.ask(request.clone()).is_err());
    assert_eq!(answers.failures(), 1);
    answers.put_service(request.clone(), Err(STATUS_ENOENT));
    assert!(answers.ask(request).is_err());
    assert_eq!(answers.failures(), 2);
}

#[test]
fn a_changed_file_is_read_again() {
    let mut kept = Kept::new();
    kept.put("a.img", (1, [0; 4]), "old");
    assert_eq!(kept.get("a.img", &(1, [0; 4])), Some(&"old"));
    // Another time of the file, other bytes in it, and another file.
    for (path, mark) in [("a.img", (2, [0; 4])), ("a.img", (1, [9; 4])), ("b.img", (1, [0; 4]))] {
        assert_eq!(kept.get(path, &mark), None);
    }
    kept.put("a.img", (2, [0; 4]), "new");
    assert_eq!(kept.get("a.img", &(1, [0; 4])), None, "the old content is gone");
    assert_eq!(kept.get("a.img", &(2, [0; 4])), Some(&"new"));
    kept.clear();
    assert_eq!(kept.get("a.img", &(2, [0; 4])), None);
}

#[test]
fn the_file_with_the_longest_wait_goes_first() {
    let mut kept = Kept::new();
    let name = |index: usize| format!("{index}.img");
    for index in 0..Kept::<u8, usize>::MOST {
        kept.put(&name(index), 0u8, index);
    }
    assert_eq!(kept.get("0.img", &0), Some(&0));
    kept.put("one more.img", 0, 99);
    assert_eq!(kept.get("1.img", &0), None);
    for path in ["0.img", "2.img", "one more.img"] {
        assert!(kept.get(path, &0).is_some(), "{path}");
    }
}

#[test]
fn a_file_comes_in_parts() {
    const PART: usize = 512 * 1024;
    let len = 2 * PART + 31;
    let mut parts = Parts::new(len as u64, len).unwrap();
    let mut places = Vec::new();
    while let Some((at, part)) = parts.next_part() {
        places.push(at as usize);
        part.fill(places.len() as u8);
        let read = part.len();
        parts.took(read).unwrap();
    }
    assert_eq!(places, [0, PART, 2 * PART]);
    assert_eq!(parts.bytes.len(), len);
    assert!(
        parts
            .bytes
            .chunks(PART)
            .zip(1..)
            .all(|(part, value)| part.iter().all(|byte| *byte == value))
    );
    assert!(Parts::new(0, len).unwrap().next_part().is_none());
}

#[test]
fn a_short_or_large_file_gives_an_error() {
    let mut parts = Parts::new(48, 48).unwrap();
    assert_eq!(parts.next_part().unwrap().1.len(), 48);
    assert_eq!(parts.took(47), Err("the file is shorter than its size"));
    assert_eq!(Parts::new(49, 48).err(), Some("the file is too large"));
    assert_eq!(
        Parts::new(u64::MAX, 48).err(),
        Some("the file is too large")
    );
}
