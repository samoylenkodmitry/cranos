use cranos_runtime::acpi_events::{Event, Events};

fn sized(op: &[u8], body: &[u8]) -> Vec<u8> {
    let total = body.len() + 2;
    assert!(total < 0x1000);
    [op, &[0x40 | (total & 15) as u8, (total >> 4) as u8], body].concat()
}

fn device(name: &str, id: u16, rest: &[u8]) -> Vec<u8> {
    let [high, low] = id.to_be_bytes();
    let head = [name.as_bytes(), b"\x08_HID\x0C\x41\xD0", &[high, low]].concat();
    sized(&[0x5B, 0x82], &[&head[..], rest].concat())
}

fn query(name: &str, notes: &[(&str, u8)]) -> Vec<u8> {
    let mut body = [name.as_bytes(), &[0]].concat();
    // `\_SB.S80H (0x11)` stands before the note.
    body.extend(b"\\\x2E_SB_S80H\x0A\x11");
    for (target, value) in notes {
        body.extend([0x86, b'\\', 0x2E]);
        body.extend(b"_SB_");
        body.extend(target.as_bytes());
        body.extend([0x0A, *value]);
    }
    sized(&[0x14], &body)
}

const PORTS: &[u8] = &[0x47, 1, 0x62, 0, 0x62, 0, 0, 1, 0x47, 1, 0x66, 0, 0x66, 0, 0, 1];

fn laptop(ports: &[u8]) -> Vec<u8> {
    let queries = [
        query("_Q11", &[("DSP1", 0x87)]),
        query("_Q12", &[("DSP1", 0x86)]),
        query("_Q15", &[("SLPB", 0x80)]),
        query("_Q17", &[("BAT0", 0x81)]),
        query("_Q1B", &[("LID0", 0x80)]),
        query("_Q1D", &[("PWRB", 0x80)]),
        // A key of another device with the value of a display.
        query("_Q42", &[("WMI0", 0x86)]),
    ];
    let parts = [
        vec![0; 36],
        device("PWRB", 0x0C0C, &[]),
        device("LID0", 0x0C0D, &[]),
        device("SLPB", 0x0C0E, &[]),
        // A mutex stands before the identity.
        sized(&[0x5B, 0x82], &[b"EC__\x5B\x01PATM\x00\x08_HID\x0C\x41\xD0\x0C\x09", ports, &queries.concat()].concat()),
    ];
    parts.concat()
}

#[test]
fn the_firmware_names_the_keys() {
    let events = Events::find(&[&[0; 36], &laptop(PORTS)]);
    let all: Vec<_> = (0..=255).filter_map(|query| Some((query, events.of(query)?))).collect();
    assert_eq!(all, [
        (0x11, Event::Darker),
        (0x12, Event::Brighter),
        (0x15, Event::SleepButton),
        (0x1B, Event::Lid),
        (0x1D, Event::PowerButton),
    ]);
}

#[test]
fn a_controller_at_other_ports_has_no_events() {
    assert!(Events::find(&[&laptop(&PORTS[..8])]).is_empty());
    assert!(Events::find(&[&[0; 36]]).is_empty());
}

#[test]
fn a_broken_table_ends_nothing() {
    let table = laptop(PORTS);
    for end in 36..table.len() {
        let _ = Events::find(&[&table[..end]]);
    }
}
