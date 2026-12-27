use cranos_runtime::acpi_fields::{Region, Space, find_block};
use cranos_runtime::battery::{Battery, Flow, Registers, Supply, Watch, describe, json};

const START: u64 = 0xFE50_0100;

fn length(value: usize) -> Vec<u8> {
    match value {
        0..0x40 => vec![value as u8],
        0x40..0x1000 => vec![0x40 | (value & 15) as u8, (value >> 4) as u8],
        _ => panic!("too long"),
    }
}

fn region(name: &[u8], space: u8, start: u32, len: u16) -> Vec<u8> {
    [
        &[0x5B, 0x80][..],
        name,
        &[space, 0x0C],
        &start.to_le_bytes(),
        &[0x0B],
        &len.to_le_bytes(),
    ]
    .concat()
}

fn fields(region: &[u8], list: &[(&str, usize)]) -> Vec<u8> {
    let mut body = [region, &[0x11]].concat();
    for (name, bits) in list {
        body.extend(if name.is_empty() {
            &[0][..]
        } else {
            name.as_bytes()
        });
        body.extend(length(*bits));
    }
    // The length counts its own bytes.
    let own = if body.len() + 1 < 0x40 { 1 } else { 2 };
    [&[0x5B, 0x81][..], &length(body.len() + own), &body].concat()
}

fn table(parts: &[Vec<u8>]) -> Vec<u8> {
    [vec![0; 36], parts.concat()].concat()
}

const LAYOUT: [(&str, usize); 16] = [
    ("", 0x10 * 8),
    ("ADP_", 1),
    ("AFLT", 1),
    ("BAT0", 1),
    ("BAT1", 1),
    ("", 12),
    ("BPU0", 32),
    ("BDC0", 32),
    ("BFC0", 32),
    ("BTC0", 32),
    ("BDV0", 32),
    ("BST0", 32),
    ("BPR0", 32),
    ("BRC0", 32),
    ("BIF0", 64),
    ("BSN0", 32),
];

fn laptop() -> Vec<u8> {
    table(&[
        // Another device has a region and a register with the same names.
        region(b"RAM_", 1, 0x70, 2),
        fields(b"RAM_", &[("BAT0", 8)]),
        b"\x10\x20\\_SB_".to_vec(),
        region(b"RAM_", 0, START as u32, 0x400),
        fields(b"RAM_", &LAYOUT),
    ])
}

fn window(bits: u8, state: u32, rate: u32, left: u32) -> Vec<u8> {
    let mut window = vec![0; 0x36];
    window[0x10] = bits;
    for (at, value) in [
        (0x16, 5700),
        (0x1A, 2500),
        (0x26, state),
        (0x2A, rate),
        (0x2E, left),
    ] {
        window[at..at + 4].copy_from_slice(&u32::to_le_bytes(value));
    }
    window
}

fn read(bits: u8, state: u32, rate: u32, left: u32) -> Supply {
    let table = laptop();
    let registers = Registers::find([&table[..]]).expect("the table has the registers");
    assert_eq!((registers.address(), registers.window()), (START, 0x32));
    registers.read(&window(bits, state, rate, left)).unwrap()
}

const PLUGGED: u8 = 1;
const PRESENT: u8 = 4;

#[test]
fn finds_the_registers_by_their_names() {
    let table = laptop();
    let block = find_block([&b"short"[..], &table[..]], &[b"BFC0", b"ADP_"]).unwrap();
    assert_eq!(
        block.region,
        Region {
            space: Space::Memory,
            start: START,
            len: 0x400
        }
    );
    let at = |name| block.register(name).map(|r| (r.bit, r.bits));
    assert_eq!(at(b"ADP_"), Some((0x80, 1)));
    assert_eq!(at(b"BFC0"), Some((0x1A * 8, 32)));
    // The length of a field can take two bytes.
    assert_eq!(at(b"BSN0"), Some(((0x32 + 8) * 8, 32)));
    assert_eq!(at(b"NONE"), None);
    assert!(find_block([&table[..]], &[b"BFC0", b"NONE"]).is_none());
}

#[test]
fn refuses_a_table_that_it_cannot_use() {
    let names = |space, len| {
        table(&[
            region(b"RAM_", space, START as u32, len),
            fields(b"RAM_", &LAYOUT),
        ])
    };
    assert!(Registers::find([&names(0, 0x400)[..]]).is_some());
    // CranOS reads no ports and nothing behind the end of the region.
    assert!(Registers::find([&names(1, 0x400)[..]]).is_none());
    assert!(Registers::find([&names(0, 0x20)[..]]).is_none());
    assert!(Registers::find([&table(&[fields(b"RAM_", &LAYOUT)])[..]]).is_none());
    let whole = laptop();
    for end in 0..whole.len() {
        let _ = Registers::find([&whole[..end]]);
    }
    for at in 36..whole.len() {
        for value in [0, 0x40, 0xFF] {
            let mut broken = whole.clone();
            broken[at] = value;
            if let Some(registers) = Registers::find([&broken[..]]) {
                registers.read(&window(5, 0, 0, 0));
            }
        }
    }
    let registers = Registers::find([&whole[..]]).unwrap();
    assert!(registers.read(&[0; 0x31]).is_none());
}

#[test]
fn reads_each_state() {
    let battery = |supply: Supply| supply.battery.unwrap();
    let out = read(PRESENT, 1, 1000, 1250);
    assert_eq!(
        out,
        Supply {
            plugged: false,
            battery: Some(Battery {
                percent: 50,
                flow: Flow::Out,
                minutes: Some(75),
                health_percent: Some(43)
            }),
        }
    );
    assert_eq!(describe(out), "1:15 left");
    let text = r#"{"plugged":false,"percent":50,"flow":"out","minutes":75,"health_percent":43}"#;
    assert_eq!(json(out), text);
    // The controller counts the current out of the battery below zero.
    assert_eq!(read(PRESENT, 1, 0x1_0000 - 1001, 1250), out);
    let charging = read(PRESENT | PLUGGED, 2, 1000, 1250);
    assert_eq!(
        (battery(charging).flow, describe(charging).as_str()),
        (Flow::Charging, "Charging, 1:15 until full")
    );
    let full = read(PRESENT | PLUGGED, 0, 0, 2500);
    assert_eq!(
        (battery(full).percent, describe(full).as_str()),
        (100, "Full")
    );
    assert_eq!(
        describe(read(PRESENT | PLUGGED, 0, 0, 1250)),
        "Power supply, not charging"
    );
    assert_eq!(describe(read(PRESENT, 1, 0, 1250)), "Runs from the battery");
    // A new battery can have more than its last full charge.
    assert_eq!(battery(read(PRESENT, 1, 10, 2600)).percent, 100);
}

#[test]
fn an_unknown_number_is_no_empty_battery() {
    assert_eq!(
        read(PLUGGED, 0, 0, 0),
        Supply {
            plugged: true,
            battery: None
        }
    );
    assert_eq!(describe(read(PLUGGED, 0, 0, 0)), "Power supply, no battery");
    let text =
        r#"{"plugged":true,"percent":null,"flow":null,"minutes":null,"health_percent":null}"#;
    assert_eq!(json(read(PLUGGED, 0, 0, 0)), text);
    assert_eq!(read(PRESENT, 1, 10, 0xFFFF).battery, None);
}

#[test]
fn warns_once_for_each_level() {
    let mut watch = Watch::new();
    assert_eq!(watch.supply(), None);
    let mut warnings =
        |percent: u32, bits| watch.update(read(bits, 1, 500, percent * 25)).is_some();
    assert!(!warnings(11, PRESENT));
    assert!(warnings(10, PRESENT));
    assert!(!warnings(10, PRESENT) && !warnings(6, PRESENT));
    // The value can go up and down between two readings.
    assert!(!warnings(7, PRESENT) && !warnings(6, PRESENT));
    assert!(warnings(5, PRESENT));
    assert!(!warnings(9, PRESENT) && !warnings(4, PRESENT));
    // The power supply came and went.
    assert!(!warnings(4, PRESENT | PLUGGED));
    assert!(warnings(4, PRESENT));
}

#[test]
fn the_time_follows_the_load_slowly() {
    let mut watch = Watch::new();
    let minutes = |watch: &Watch| watch.supply().unwrap().battery.unwrap().minutes;
    watch.update(read(PRESENT, 1, 1000, 1250));
    assert_eq!(minutes(&watch), Some(75));
    watch.update(read(PRESENT, 1, 5000, 1250));
    assert_eq!(minutes(&watch), Some(67));
    // The old time says nothing about the way back.
    watch.update(read(PRESENT | PLUGGED, 2, 5000, 1250));
    assert_eq!(minutes(&watch), Some(15));
}
