use cranos_runtime::brightness::{Answer, LOWEST, Mailbox, Registers, Work, step};

fn table(space: u8) -> Vec<u8> {
    let mut fields = b"GPPB\x11".to_vec();
    for (name, bits) in [
        ("PBCI", 8),
        ("PBNP", 8),
        ("PBLS", 8),
        ("PBCC", 8),
        ("PBCN", 32),
        ("PBDI", 32),
        ("PBDO", 32),
        ("PBMX", 32),
    ] {
        fields.extend(name.as_bytes());
        fields.push(bits);
    }
    let head = [
        &[0; 36][..],
        b"\x5b\x80GPPB",
        &[
            space,
            0x0A,
            0xB4,
            0x0A,
            0x14,
            0x5b,
            0x81,
            fields.len() as u8 + 1,
        ],
    ]
    .concat();
    [head, fields].concat()
}

struct Gpu {
    bytes: [u8; 256],
    slow: u32,
    orders: Vec<u32>,
}

impl Gpu {
    fn new(slow: u32) -> Self {
        let mut bytes = [0; 256];
        bytes[0x06] = 0x10;
        bytes[0x34] = 0x60;
        bytes[0x60..0x62].copy_from_slice(&[0x01, 0xB4]);
        bytes[0xB4..0xB8].copy_from_slice(&[0x09, 0x00, 0x14, 0x01]);
        Self {
            bytes,
            slow,
            orders: Vec::new(),
        }
    }

    fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap())
    }
}

impl Registers for Gpu {
    fn read(&mut self, offset: u8) -> u8 {
        self.bytes[usize::from(offset)]
    }

    fn write(&mut self, offset: u8, value: u8) {
        self.bytes[usize::from(offset)] = value;
        // The last byte of a command starts it.
        if offset != 0xBB || value == 0 {
            return;
        }
        assert_eq!(self.word(0xC4), 1, "a command without the mailbox");
        self.orders.push(self.word(0xB8));
        if self.slow > 0 {
            self.slow -= 1;
            return;
        }
        if self.word(0xB8) == 0xC510_0000 {
            let now = self.word(0xBC).to_le_bytes();
            self.bytes[0xC0..0xC4].copy_from_slice(&now);
        }
        self.bytes[0xB8] = 1;
    }
}

fn mailbox() -> Mailbox {
    Mailbox::find([&table(2)[..]]).expect("the table has the mailbox")
}

fn run(gpu: &mut Gpu, mut work: Work) -> Answer {
    let answer = (0..2000)
        .find_map(|_| work.poll(gpu))
        .expect("the work ends");
    assert_eq!(
        (gpu.word(0xB8), gpu.word(0xC4)),
        (0, 0),
        "the mailbox is free again"
    );
    answer
}

#[test]
fn does_the_steps_of_the_firmware() {
    let mut gpu = Gpu::new(3);
    assert!(mailbox().is_at(&mut gpu));
    let work = Work::set(mailbox(), &mut gpu, 70);
    assert_eq!(run(&mut gpu, work), Answer::Done);
    assert_eq!(gpu.word(0xBC), 700 << 8);
    assert_eq!(gpu.orders, [0x8610_0000; 4]);
    let work = Work::get(mailbox(), &mut gpu);
    assert_eq!(run(&mut gpu, work), Answer::Is(Some(70)));
}

#[test]
fn gives_up_without_an_answer() {
    let mut gpu = Gpu::new(u32::MAX);
    let work = Work::get(mailbox(), &mut gpu);
    assert_eq!(run(&mut gpu, work), Answer::Silent);
    assert_eq!(gpu.orders.len(), 1000);
}

#[test]
fn leaves_other_devices_alone() {
    assert_eq!(Mailbox::find([&table(0)[..]]), None, "a region in memory");
    for (at, value) in [(0x06, 0), (0xB4, 0x05), (0xB7, 0), (0x34, 0), (0x61, 0x60)] {
        let mut gpu = Gpu::new(0);
        gpu.bytes[at] = value;
        assert!(!mailbox().is_at(&mut gpu), "{at:#x}");
        assert!(gpu.orders.is_empty());
    }
}

#[test]
fn a_key_changes_the_brightness_in_steps() {
    let walk = |up: bool, start: u8| {
        let mut all = vec![start];
        while all.len() < 2 || all[all.len() - 1] != all[all.len() - 2] {
            all.push(step(all[all.len() - 1], up));
        }
        all.pop();
        all
    };
    assert_eq!(
        walk(true, 0),
        [0, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    );
    assert_eq!(
        walk(false, 100),
        [100, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 5]
    );
    assert_eq!(
        (step(33, true), step(33, false), step(12, false)),
        (40, 30, 10)
    );
    assert_eq!(step(0, false), LOWEST);
}
