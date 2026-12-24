//! A stick in memory answers the requests of [`cranos_runtime::usb_storage`] with the bytes of the
//! Bulk-Only Transport.
use cranos_runtime::usb_storage::{Broken, Fault, Moved, PIECE, Shape, Wire, flush, is_locked, open, read, stop, write};
use std::collections::VecDeque;
use std::future::Future;
use std::task::{Context, Poll, Waker};

/// Each step of the stick ends at once.
fn now<T>(job: impl Future<Output = T>) -> T {
    match std::pin::pin!(job).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("the stick waits"),
    }
}

/// What goes wrong with the next command.
#[derive(Clone, Copy, PartialEq)]
enum Trouble {
    /// The command ends with this error report.
    Sense(u8, u8),
    /// The stick stalls before the data. Its report has a medium error.
    Stall,
    /// An empty packet comes before the status.
    EmptyPacket,
    /// The status belongs to another command.
    OldStatus,
    /// The stick sends less data and says so.
    Short,
    /// No answer comes to the command.
    Silence,
    /// The stick takes half of the data and says so.
    TakesHalf,
}

struct Stick {
    /// The bytes from the sector `base` on.
    disk: Vec<u8>,
    base: u64,
    sector: usize,
    /// The size in the answer of the stick.
    sectors: u64,
    trouble: VecDeque<Trouble>,
    /// The stick goes away before this step.
    leaves: Option<usize>,
    steps: usize,
    replies: VecDeque<Vec<u8>>,
    sense: (u8, u8),
    tag: u32,
    commands: Vec<u8>,
    resets: usize,
    /// The stick does not come back from a reset.
    wedged: bool,
    /// The bytes of the next output belong to this command. The status follows them.
    takes: Option<(u64, usize, Vec<u8>)>,
    /// The bytes that are in the memory of the stick. `flash` has the ones that are safe.
    flash: Vec<u8>,
    locked: bool,
}

impl Stick {
    fn new(sectors: usize, sector: usize) -> Self {
        let disk: Vec<u8> = (0..sectors * sector).map(|at| (at / 7 + at / sector) as u8).collect();
        Self {
            takes: None,
            flash: disk.clone(),
            locked: false,
            disk,
            base: 0,
            sector,
            sectors: sectors as u64,
            trouble: VecDeque::new(),
            leaves: None,
            steps: 0,
            replies: VecDeque::new(),
            sense: (0, 0),
            tag: 0,
            commands: Vec::new(),
            resets: 0,
            wedged: false,
        }
    }

    fn with(trouble: &[Trouble]) -> Self {
        Self { trouble: trouble.iter().copied().collect(), ..Self::new(4096, 512) }
    }

    fn step(&mut self) -> Moved<()> {
        self.steps += 1;
        if self.leaves.is_some_and(|last| self.steps > last) { Err(Broken::Gone) } else { Ok(()) }
    }

    fn data(&self, block: &[u8]) -> Vec<u8> {
        let number = |from: usize, len: usize| block[from..from + len].iter().fold(0u64, |n, &b| n << 8 | u64::from(b));
        let sectors = |first: u64, count: u64| {
            let (first, count) = ((first - self.base) as usize * self.sector, count as usize * self.sector);
            self.disk[first..first + count].to_vec()
        };
        let last = self.sectors - 1;
        match block[0] {
            0x00 => Vec::new(),
            0x03 => {
                let mut report = vec![0; 18];
                (report[0], report[2], report[12]) = (0x70, self.sense.0, self.sense.1);
                report
            }
            0x12 => {
                let mut about = vec![0; 36];
                about[8..32].copy_from_slice(b"Maker   Fast  Stick\0    ");
                about
            }
            0x25 => [u32::try_from(last).unwrap_or(u32::MAX).to_be_bytes(), (self.sector as u32).to_be_bytes()].concat(),
            0x9E => {
                let mut size = [last.to_be_bytes().as_slice(), &(self.sector as u32).to_be_bytes()].concat();
                size.resize(32, 0);
                size
            }
            0x28 => sectors(number(2, 4), number(7, 2)),
            0x88 => sectors(number(2, 8), number(10, 4)),
            0x1A => vec![3, 0, u8::from(self.locked) << 7, 0],
            0x1B | 0x35 => Vec::new(),
            other => panic!("unknown command {other:#x}"),
        }
    }
}

impl Wire for Stick {
    async fn output(&mut self, data: &[u8], _: u64) -> Moved<usize> {
        self.step()?;
        if let Some((at, len, status)) = self.takes.take() {
            assert_eq!(data.len(), len, "the length of the data and in the command");
            if status.is_empty() {
                // The stick takes the data and says nothing.
                return Ok(len);
            }
            let taken = if status[8] != 0 || status[9] != 0 { len / 2 } else { len };
            let at = at as usize;
            self.disk[at..at + taken].copy_from_slice(&data[..taken]);
            self.replies.push_back(status);
            return Ok(taken);
        }
        assert_eq!((data.len(), &data[..4]), (31, b"USBC".as_slice()), "a command block");
        assert!(self.replies.is_empty(), "the last command did not end");
        let len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let block = &data[15..15 + data[14] as usize];
        self.commands.push(block[0]);
        // The report about an error has no error of its own.
        let trouble = if block[0] == 0x03 { None } else { self.trouble.pop_front() };
        let place = match block[0] {
            0x2A => Some(u64::from(u32::from_be_bytes(block[2..6].try_into().unwrap()))),
            0x8A => Some(u64::from_be_bytes(block[2..10].try_into().unwrap())),
            _ => None,
        };
        assert_eq!(data[12] == 0x80, len != 0 && place.is_none(), "the direction");
        if let Some(first) = place {
            let mut status = [b"USBS".as_slice(), &data[4..8], &[0; 5]].concat();
            match trouble {
                Some(Trouble::Silence) => status.clear(),
                Some(Trouble::Sense(key, code)) => (self.sense, status[12]) = ((key, code), 1),
                Some(Trouble::OldStatus) => status[4] ^= 1,
                Some(Trouble::TakesHalf) => status[8..12].copy_from_slice(&((len / 2) as u32).to_le_bytes()),
                None => {}
                _ => panic!("no trouble of a write"),
            }
            self.takes = Some(((first - self.base) * self.sector as u64, len, status));
            return Ok(31);
        }
        if block[0] == 0x35 && trouble.is_none() {
            self.flash = self.disk.clone();
        }
        let mut answer = self.data(block);
        assert!(answer.len() == len || block[0] == 0x1A, "the length in the block and in the command");
        let mut status = [b"USBS".as_slice(), &data[4..8], &[0; 5]].concat();
        match trouble {
            Some(Trouble::Silence) => return Ok(31),
            Some(Trouble::Sense(key, code)) => {
                self.sense = (key, code);
                status[12] = 1;
            }
            Some(Trouble::Stall) => {
                self.sense = (3, 0x11);
                status[12] = 1;
                answer.clear();
            }
            Some(Trouble::OldStatus) => status[4] ^= 1,
            Some(Trouble::Short) => {
                answer.truncate(len / 2);
                status[8..12].copy_from_slice(&((len - len / 2) as u32).to_le_bytes());
            }
            _ => {}
        }
        if len != 0 {
            self.replies.push_back(answer);
        }
        if trouble == Some(Trouble::EmptyPacket) {
            self.replies.push_back(Vec::new());
        }
        self.replies.push_back(status);
        Ok(31)
    }

    async fn input(&mut self, len: usize, _: u64) -> Moved<Vec<u8>> {
        self.step()?;
        let reply = self.replies.pop_front().ok_or(Broken::Failed)?;
        assert!(reply.len() <= len, "more bytes than the buffer holds");
        Ok(reply)
    }

    async fn reset(&mut self) -> Moved<()> {
        self.step()?;
        self.resets += 1;
        self.replies.clear();
        self.takes = None;
        if self.wedged { Err(Broken::Failed) } else { Ok(()) }
    }

    async fn pause(&mut self, _: u64) {}

    fn tag(&mut self) -> u32 {
        self.tag += 1;
        self.tag
    }
}

const SMALL: Shape = Shape { name: String::new(), sector: 512, sectors: 4096 };

#[test]
fn a_new_stick_tells_its_name_and_its_size() {
    let shape = now(open(&mut Stick::new(4096, 512))).unwrap();
    assert_eq!(shape, Shape { name: "Maker Fast Stick".into(), sector: 512, sectors: 4096 });
    let mut large = Stick::new(64, 4096);
    large.sectors = 1 << 33;
    assert_eq!(now(open(&mut large)).unwrap().sectors, 1 << 33);
    // The largest size of the short answer means: ask the long question.
    let mut edge = Stick::new(64, 512);
    edge.sectors = u64::from(u32::MAX);
    assert_eq!(now(open(&mut edge)).unwrap().sectors, u64::from(u32::MAX));
    assert!(!edge.commands.contains(&0x9E));
}

#[test]
fn a_stick_that_starts_slowly_opens() {
    let starts = [Trouble::Sense(6, 0x29), Trouble::Sense(2, 4), Trouble::Sense(2, 4), Trouble::Sense(6, 0x28)];
    let mut stick = Stick::with(&starts);
    assert_eq!(now(open(&mut stick)).unwrap().sectors, 4096);
    assert_eq!(stick.resets, 0);
}

#[test]
fn a_reader_without_a_card_has_no_disk() {
    // The question about the name works also without a card.
    let mut stick = Stick::with(&[Trouble::EmptyPacket, Trouble::Sense(2, 0x3A)]);
    assert_eq!(now(open(&mut stick)), Err(Fault::Changed));
}

#[test]
fn any_bytes_come_back() {
    for sector in [512, 4096] {
        let mut stick = Stick::new(4096 * 512 / sector, sector);
        let shape = Shape { name: String::new(), sector, sectors: stick.sectors };
        let end = stick.disk.len();
        for (at, len) in [(0, 1), (511, 2), (4095, 4098), (1000, 3 * PIECE), (end - 5, 5), (end - PIECE, PIECE), (7, 0)] {
            assert_eq!(now(read(&mut stick, &shape, at as u64, len)).unwrap(), stick.disk[at..at + len]);
        }
        assert_eq!(now(read(&mut stick, &shape, end as u64 - 4, 5)), Err(Fault::Bounds));
        assert_eq!(now(read(&mut stick, &shape, u64::MAX, 2)), Err(Fault::Bounds));
    }
}

#[test]
fn a_place_past_2_tib_needs_the_long_command() {
    let mut stick = Stick::new(4096, 512);
    stick.base = u64::from(u32::MAX) - 1000;
    let shape = Shape { sectors: 1 << 40, ..SMALL };
    let start = stick.base * 512;
    assert_eq!(now(read(&mut stick, &shape, start + 9, 2000 * 512)).unwrap(), stick.disk[9..9 + 2000 * 512]);
    assert_eq!((stick.commands[0], stick.commands.last()), (0x28, Some(&0x88)));
}

#[test]
fn a_short_trouble_does_not_change_the_bytes() {
    let troubles = [
        Trouble::Sense(3, 0x11),
        Trouble::Sense(6, 0x29),
        Trouble::Stall,
        Trouble::EmptyPacket,
        Trouble::OldStatus,
        Trouble::Silence,
    ];
    for trouble in troubles {
        let mut stick = Stick::with(&[trouble]);
        assert_eq!(now(read(&mut stick, &SMALL, 1000, PIECE)).unwrap(), stick.disk[1000..1000 + PIECE]);
        let expected = usize::from(matches!(trouble, Trouble::OldStatus | Trouble::Silence));
        assert_eq!(stick.resets, expected, "resets");
    }
}

#[test]
fn an_error_that_stays_ends_the_read() {
    for trouble in [Trouble::Sense(3, 0x11), Trouble::Stall, Trouble::Silence, Trouble::OldStatus] {
        let mut stick = Stick::with(&[trouble; 3]);
        assert_eq!(now(read(&mut stick, &SMALL, 0, 512)), Err(Fault::Broken));
        // The next request works again.
        assert_eq!(now(read(&mut stick, &SMALL, 0, 512)).unwrap(), stick.disk[..512]);
    }
}

#[test]
fn a_reader_never_gets_less_than_it_asked_for() {
    assert_eq!(now(read(&mut Stick::with(&[Trouble::Short; 3]), &SMALL, 0, 4096)), Err(Fault::Broken));
}

#[test]
fn another_card_ends_each_request() {
    for (key, code) in [(6, 0x28), (2, 0x3A), (6, 0x3A)] {
        let mut stick = Stick::with(&[Trouble::Sense(key, code)]);
        assert_eq!(now(read(&mut stick, &SMALL, 0, 512)), Err(Fault::Changed));
    }
}

#[test]
fn a_stick_can_go_away_at_each_step() {
    let len = 3 * PIECE;
    let mut whole = Stick::new(4096, 512);
    now(read(&mut whole, &SMALL, 0, len)).unwrap();
    for last in 0..whole.steps {
        let mut stick = Stick::new(4096, 512);
        stick.leaves = Some(last);
        assert_eq!(now(read(&mut stick, &SMALL, 0, len)), Err(Fault::Gone), "after {last} steps");
        assert_eq!(stick.steps, last + 1, "no step after the end");
    }
}

#[test]
fn a_stick_that_does_not_come_back_ends_the_read() {
    let mut stick = Stick::with(&[Trouble::Silence; 9]);
    stick.wedged = true;
    assert_eq!(now(read(&mut stick, &SMALL, 0, 512)), Err(Fault::Broken));
    assert_eq!(stick.resets, 3);
}

fn text(len: usize) -> Vec<u8> {
    (0..len).map(|at| (at / 3 + at / 512 * 5) as u8 | 1).collect()
}

#[test]
fn written_bytes_come_back() {
    for sector in [512, 4096] {
        let mut stick = Stick::new(4096 * 512 / sector, sector);
        let shape = Shape { name: String::new(), sector, sectors: stick.sectors };
        let mut expected = stick.disk.clone();
        let end = expected.len();
        for (at, len) in [(0, sector), (3 * sector, 2 * PIECE + sector), (end - PIECE, PIECE), (sector, 0)] {
            let data = text(len);
            now(write(&mut stick, &shape, at as u64, &data)).unwrap();
            expected[at..at + len].copy_from_slice(&data);
            assert!(stick.disk == expected, "{at} {len}");
            assert_eq!(now(read(&mut stick, &shape, at as u64, len)).unwrap(), data);
        }
        for (at, len) in [(1, sector), (0, sector - 1), (end, sector), (end - sector, 2 * sector)] {
            assert_eq!(now(write(&mut stick, &shape, at as u64, &text(len))), Err(Fault::Bounds));
        }
        assert!(stick.disk[..end - sector] == expected[..end - sector], "a wrong request changes nothing");
        // A stick can lose its memory until the flush.
        assert!(stick.flash != stick.disk);
        now(flush(&mut stick)).unwrap();
        assert!(stick.flash == stick.disk);
    }
}

#[test]
fn a_write_past_2_tib_needs_the_long_command() {
    let mut stick = Stick::new(4096, 512);
    stick.base = u64::from(u32::MAX) - 1000;
    let shape = Shape { sectors: 1 << 40, ..SMALL };
    let start = stick.base * 512;
    now(write(&mut stick, &shape, start, &text(2000 * 512))).unwrap();
    assert!(stick.disk[..2000 * 512] == text(2000 * 512));
    assert_eq!((stick.commands[0], stick.commands.last()), (0x2A, Some(&0x8A)));
}

#[test]
fn a_write_is_complete_or_an_error() {
    let troubles = [
        Trouble::Sense(3, 0x0C),
        Trouble::Sense(6, 0x29),
        Trouble::OldStatus,
        Trouble::Silence,
        Trouble::TakesHalf,
    ];
    for trouble in troubles {
        let data = text(2 * PIECE);
        let mut stick = Stick::with(&[trouble]);
        now(write(&mut stick, &SMALL, 1024, &data)).unwrap();
        assert!(stick.disk[1024..1024 + data.len()] == data, "after one error");
        let mut stick = Stick::with(&[trouble; 60]);
        assert_eq!(now(write(&mut stick, &SMALL, 1024, &data)), Err(Fault::Broken));
        stick.trouble.clear();
        now(write(&mut stick, &SMALL, 1024, &data)).unwrap();
        assert!(stick.disk[1024..1024 + data.len()] == data, "the next request works");
    }
}

#[test]
fn a_locked_stick_takes_no_change() {
    let mut stick = Stick::with(&[Trouble::Sense(7, 0x27)]);
    assert_eq!(now(write(&mut stick, &SMALL, 0, &text(512))), Err(Fault::Locked));
    assert_eq!(stick.commands, [0x2A, 0x03], "no second try");
    for locked in [false, true] {
        let mut stick = Stick { locked, ..Stick::new(8, 512) };
        assert_eq!(now(is_locked(&mut stick)), Ok(locked));
    }
    // This stick does not know the question.
    assert_eq!(now(is_locked(&mut Stick::with(&[Trouble::Sense(5, 0x20)]))), Ok(false));
    assert_eq!(now(is_locked(&mut Stick::with(&[Trouble::Silence; 3]))), Ok(false));
}

#[test]
fn a_flush_reports_its_error() {
    assert_eq!(now(flush(&mut Stick::with(&[Trouble::Sense(3, 0x0C); 3]))), Err(Fault::Broken));
    assert_eq!(now(flush(&mut Stick::with(&[Trouble::Silence; 3]))), Err(Fault::Broken));
    // Many sticks have no memory to flush and do not know the command.
    assert_eq!(now(flush(&mut Stick::with(&[Trouble::Sense(5, 0x20)]))), Ok(()));
    assert_eq!(now(stop(&mut Stick::with(&[Trouble::Sense(5, 0x24)]))), Ok(()));
}

#[test]
fn a_stick_can_go_away_at_each_step_of_a_write() {
    let data = text(3 * PIECE);
    let work = async |stick: &mut Stick| {
        write(stick, &SMALL, 0, &data).await?;
        flush(stick).await
    };
    let mut whole = Stick::new(4096, 512);
    now(work(&mut whole)).unwrap();
    for last in 0..whole.steps {
        let mut stick = Stick::new(4096, 512);
        stick.leaves = Some(last);
        assert_eq!(now(work(&mut stick)), Err(Fault::Gone), "after {last} steps");
        assert_eq!(stick.steps, last + 1, "no step after the end");
    }
}
