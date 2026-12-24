use cranos_runtime::idle::{Idle, IdleConfig};
use cranos_runtime::lid::{Change, Lid, Sensor};

const REGION: [u8; 14] = *b"\x5B\x80RAM_\x00\x0C\x00\x01\x50\xFE\x0A\x40";

fn sized(op: &[u8], body: &[u8]) -> Vec<u8> {
    let total = body.len() + 2;
    assert!(total < 0x1000);
    [op, &[0x40 | (total & 15) as u8, (total >> 4) as u8], body].concat()
}

/// `OperationRegion (RAM, space, 0xFE500100, 0x40)` and a field with `LSTE` in bit 1 of byte 3.
fn registers(space: u8, bits: u8) -> Vec<u8> {
    let mut region = REGION;
    region[6] = space;
    let fields = [b"RAM_\x11MODE".as_slice(), &[25], b"LSTE", &[bits], b"LSW0\x01"].concat();
    [region.to_vec(), sized(&[0x5B, 0x81], &fields)].concat()
}

/// `If (\_SB.EC0.ECOK) { Return (\_SB.EC0.LSTE) } Else { Return (One) }`
fn lid(answer: &[u8]) -> Vec<u8> {
    let test = b"\\\x2F\x03_SB_EC0_ECOK";
    let yes = sized(&[0xA0], &[test, &[0xA4][..], answer].concat());
    let method = sized(&[0x14], &[b"_LID\x00", &yes[..], &sized(&[0xA1], &[0xA4, 1])].concat());
    // Another method of the device also returns a register.
    let wake = sized(&[0x14], b"_PRW\x00\xA4LSW0");
    sized(&[0x5B, 0x82], &[b"LID0\x08_HID\x0C\x41\xD0\x0C\x0D", &wake[..], &method].concat())
}

fn table(parts: &[Vec<u8>]) -> Vec<u8> {
    [vec![0; 36], parts.concat()].concat()
}

const NAMED: &[u8] = b"\\\x2F\x03_SB_EC0_LSTE";

#[test]
fn the_firmware_names_the_register() {
    // The lid and the registers are in two tables.
    let (dsdt, ssdt) = (table(&[lid(NAMED)]), table(&[registers(0, 1)]));
    let sensor = Sensor::find(&[&dsdt, &ssdt]).unwrap();
    assert_eq!(sensor.address(), 0xFE50_0103);
    assert!(sensor.is_open(0b0010) && !sensor.is_open(0b1101));
}

#[test]
fn an_unknown_answer_gives_no_register() {
    let find = |parts: &[Vec<u8>]| Sensor::find(&[&table(parts)]);
    assert_eq!(find(&[lid(&[0x01]), registers(0, 1)]), None, "a constant");
    assert_eq!(find(&[lid(NAMED)]), None, "no field with this name");
    assert_eq!(find(&[lid(NAMED), registers(3, 1)]), None, "a register behind the ports of the controller");
    assert_eq!(find(&[lid(NAMED), registers(0, 2)]), None, "two bits");
    assert_eq!(find(&[registers(0, 1)]), None, "no lid");
}

#[test]
fn a_broken_table_ends_nothing() {
    let all = table(&[registers(0, 1), lid(NAMED)]);
    assert!(Sensor::find(&[&all]).is_some());
    for end in 0..all.len() {
        assert_eq!(Sensor::find(&[&all[..end]]), None, "{end}");
    }
}

#[test]
fn a_lid_that_is_closed_at_the_start_does_nothing() {
    let mut lid = Lid::new();
    assert_eq!([lid.read(false), lid.read(false)], [None, None]);
    assert_eq!(lid.read(true), None, "the display is on already");
    assert_eq!(lid.read(false), Some(Change::Closed));
    assert_eq!(lid.read(false), None);
    assert_eq!(lid.read(true), Some(Change::Opened));
}

#[test]
fn a_lid_turns_the_display_off_and_a_key_turns_it_on() {
    let mut idle = Idle::new();
    // The person never set a time for the display.
    let never = IdleConfig { display_minutes: None, lock: true };
    idle.rest();
    assert!(idle.is_dark() && !idle.poll(1, never, true) && idle.is_dark());
    assert_eq!(Lid::event(idle.is_dark()), Change::Opened);
    assert!(idle.used(2), "the key only turns the display on");
    assert!(!idle.is_dark());
    assert_eq!(Lid::event(idle.is_dark()), Change::Closed);
}
