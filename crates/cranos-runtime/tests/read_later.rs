use cranos_runtime::read_later::{Answers, NOT_HERE, Question, Range, Request, TOO_MUCH};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::vfs_bridge::{OP_READ, OP_STAT, STATUS_EIO, STATUS_ENOENT};

const BLOCK: usize = 512;

/// A disk with lists. Each block holds the number of the next one. 0 ends a list.
fn block(next: u64) -> Vec<u8> {
    let mut block = vec![0; BLOCK];
    block[..8].copy_from_slice(&next.to_le_bytes());
    block
}

/// A reader as the file systems have it: plain calls, and an error ends one list.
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

/// Runs the reader until it has all answers. Returns its result, the runs and the requests.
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
            let Question::Disk(range) = question else { panic!("{question:?}") };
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
    let disk = |range: Range| if range.at == 2 * BLOCK as u64 { Err("medium error") } else { Ok(block(range.at / BLOCK as u64 + 1)) };
    let reader = |answers: &mut Answers| {
        let mut data = [0; BLOCK];
        answers.read(0, BLOCK as u64, &mut data)?;
        answers.read(0, 2 * BLOCK as u64, &mut data)
    };
    assert_eq!(run(reader, disk).0, Err("medium error"));
    // A driver never gives half of a block to a reader.
    assert_eq!(run(reader, |_| Ok(vec![0; 100])).0, Err("short read"));
}

#[test]
fn a_question_stays_until_it_has_an_answer() {
    let mut answers = Answers::default();
    let mut data = [7; BLOCK];
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    let range = Range { disk: 3, at: 0, len: BLOCK };
    assert_eq!(answers.take_open(), [Question::Disk(range)]);
    assert_eq!(answers.read(3, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.take_open(), [Question::Disk(range)]);
    assert_eq!(data, [7; BLOCK]);
    answers.put_disk(range, Ok(block(5)));
    assert_eq!(answers.read(3, 0, &mut data), Ok(()));
    assert_eq!(data[0], 5);
    // Another disk or another length is another question.
    assert_eq!(answers.read(4, 0, &mut data), Err(NOT_HERE));
    assert_eq!(answers.read(3, 0, &mut data[..100]), Err(NOT_HERE));
    assert_eq!(answers.take_open().len(), 2);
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
    assert!((60..=64).contains(&requests), "{requests}");
}

#[test]
fn the_storage_service_answers_too() {
    let request = |op, arg0| Request { vol: "vol0".into(), op, arg0, arg1: 0, aux0: 0, aux1: 0, payload: b"/vol0/a".to_vec() };
    let reply = VfsMessage { status: 0, arg0: 3, arg1: 0, aux0: 0, aux1: 0, payload: b"abc".to_vec() };
    let mut answers = Answers::default();
    assert_eq!(answers.ask(request(OP_STAT, 0)), Err(STATUS_EIO));
    assert_eq!(answers.ask(request(OP_READ, 0)), Err(STATUS_EIO));
    assert_eq!(answers.take_open(), [Question::Service(request(OP_STAT, 0)), Question::Service(request(OP_READ, 0))]);
    answers.put_service(request(OP_READ, 0), Ok(reply.clone()));
    answers.put_service(request(OP_STAT, 0), Err(STATUS_ENOENT));
    assert_eq!(answers.ask(request(OP_READ, 0)), Ok(reply));
    assert_eq!(answers.ask(request(OP_STAT, 0)), Err(STATUS_ENOENT));
    assert!(answers.take_open().is_empty());
    assert_eq!(answers.ask(request(OP_READ, 3)), Err(STATUS_EIO));
}
