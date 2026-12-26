extern crate std;
use super::*;
use std::vec::Vec;

const REGION: MemoryRegion = MemoryRegion {
    start: 0,
    len: 0,
    kind: MemoryKind::Usable,
    note: 0,
};

fn file(list: &BadPages) -> Vec<u8> {
    let mut out = [0; MAX_BYTES];
    let len = list.encode(&mut out);
    out[..len].to_vec()
}

fn pages(list: &BadPages) -> Vec<(u64, u32)> {
    list.ranges()
        .iter()
        .map(|range| (range.first, range.pages))
        .collect()
}

#[test]
fn neighbors_become_one_range_and_the_order_stays() {
    let mut list = BadPages::new(7);
    for page in [9, 3, 5, 4, 20] {
        assert_eq!(list.add(page * PAGE + 0x748), Added::New);
    }
    assert_eq!(list.add(4 * PAGE), Added::Known);
    assert_eq!(pages(&list), [(3, 3), (9, 1), (20, 1)]);
    assert_eq!(list.add(8 * PAGE), Added::New);
    assert_eq!(list.add(10 * PAGE), Added::New);
    assert_eq!(pages(&list), [(3, 3), (8, 3), (20, 1)]);
    assert_eq!(list.pages(), 7);
    assert!(list.contains(5 * PAGE + 4095) && !list.contains(6 * PAGE));
    assert_eq!(BadPages::decode(&file(&list)), Some(list));
    assert_eq!(
        BadPages::decode(&file(&BadPages::new(0))),
        Some(BadPages::new(0))
    );
}

#[test]
fn a_full_list_takes_no_more_and_still_loads() {
    let mut list = BadPages::new(1);
    for index in 0..MAX_RANGES as u64 {
        assert_eq!(list.add(index * 2 * PAGE), Added::New);
    }
    assert_eq!(list.add(1000 * PAGE), Added::Full);
    // A page between two ranges makes one of them, so it still fits.
    assert_eq!(list.add(PAGE), Added::New);
    assert_eq!(list.add(1000 * PAGE), Added::New);
    assert_eq!(list.ranges().len(), MAX_RANGES);
    assert_eq!(file(&list).len(), MAX_BYTES);
    assert_eq!(BadPages::decode(&file(&list)), Some(list));

    let mut wide = BadPages::new(1);
    for page in 0..u64::from(MAX_PAGES) {
        assert_eq!(wide.add(page * PAGE), Added::New);
    }
    assert_eq!(wide.add(u64::from(MAX_PAGES) * PAGE), Added::Full);
    assert_eq!(BadPages::decode(&file(&wide)), Some(wide));
}

#[test]
fn a_damaged_list_gives_no_list() {
    let mut list = BadPages::new(3);
    list.add(0x1234_5000);
    list.add(0x9_8765_4000);
    let good = file(&list);
    for len in 0..good.len() {
        assert_eq!(BadPages::decode(&good[..len]), None);
    }
    for bit in 0..good.len() * 8 {
        let mut bad = good.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(BadPages::decode(&bad), None, "bit {bit}");
    }
    assert_eq!(
        BadPages::decode(&[good.clone(), Vec::from([0])].concat()),
        None
    );
    assert_eq!(BadPages::decode(&[0xff; 4096]), None);
}

// The sum is right in each of these files. Only the numbers do not fit.
#[test]
fn a_list_with_wrong_numbers_gives_no_list() {
    let raw = |count: u64, entries: &[(u64, u64)]| {
        let mut raw = Vec::from(*MAGIC);
        raw.extend(5u64.to_le_bytes());
        raw.extend(count.to_le_bytes());
        for (first, pages) in entries {
            raw.extend(first.to_le_bytes());
            raw.extend(pages.to_le_bytes());
        }
        let sum = sha256(&raw);
        raw.extend(sum);
        raw
    };
    assert!(BadPages::decode(&raw(2, &[(5, 1), (7, 1)])).is_some());
    for entries in [
        [(5, 1), (5, 1)].as_slice(),
        &[(5, 1), (6, 1)],
        &[(9, 1), (5, 1)],
        &[(5, 0)],
        &[(5, 4097)],
        &[(5, 4000), (9000, 97)],
        &[(5, u64::MAX)],
        &[(u64::MAX, 2)],
        &[(PAGE_LIMIT, 1)],
    ] {
        assert_eq!(
            BadPages::decode(&raw(entries.len() as u64, entries)),
            None,
            "{entries:?}"
        );
    }
    assert_eq!(BadPages::decode(&raw(u64::MAX, &[])), None);
    let many: Vec<_> = (0..65).map(|index| (index * 2, 1)).collect();
    assert_eq!(BadPages::decode(&raw(65, &many)), None);
}

#[test]
fn a_page_gets_its_own_region_in_the_map() {
    let own = |first, pages| Range { first, pages };
    let mut map = [REGION; 8];
    map[0] = MemoryRegion {
        start: 0,
        len: 0x10_0000,
        ..REGION
    };
    map[1] = MemoryRegion {
        start: 0x10_0000,
        len: 0x5000,
        kind: MemoryKind::Kernel,
        ..REGION
    };
    map[2] = MemoryRegion {
        start: 0x10_5000,
        len: 0x1000,
        ..REGION
    };
    // A page in the middle, a page at the end, and a page that the loader does not hold.
    let count = mark(&mut map, 3, &[own(0x101, 1), own(0x104, 1), own(0x105, 1)]);
    let view: Vec<_> = map[..count]
        .iter()
        .map(|r| (r.start, r.len, r.kind, r.note))
        .collect();
    assert_eq!(
        view,
        [
            (0, 0x10_0000, MemoryKind::Usable, 0),
            (0x10_0000, 0x1000, MemoryKind::Kernel, 0),
            (0x10_1000, 0x1000, MemoryKind::Kernel, NOTE),
            (0x10_2000, 0x2000, MemoryKind::Kernel, 0),
            (0x10_4000, 0x1000, MemoryKind::Kernel, NOTE),
            (0x10_5000, 0x1000, MemoryKind::Usable, 0),
        ]
    );
    // A full map loses the mark. Nobody gets the page.
    let mut small = [MemoryRegion {
        start: 0,
        len: 0x5000,
        kind: MemoryKind::Kernel,
        ..REGION
    }; 1];
    assert_eq!(mark(&mut small, 1, &[own(2, 1)]), 1);
    assert_eq!((small[0].len, small[0].note), (0x5000, 0));
    assert_eq!(mark(&mut small, 1, &[own(0, 5)]), 1);
    assert_eq!(small[0].note, NOTE);
}

#[test]
fn a_range_over_memory_of_the_firmware_changes_no_region() {
    let mut map = [REGION; 8];
    map[0] = MemoryRegion {
        start: 0,
        len: 0x10_0000,
        ..REGION
    };
    map[1] = MemoryRegion {
        start: 0x10_0000,
        len: 0x2000,
        kind: MemoryKind::AcpiReclaimable,
        ..REGION
    };
    map[2] = MemoryRegion {
        start: 0x10_2000,
        len: 0x2000,
        kind: MemoryKind::Reserved,
        ..REGION
    };
    map[3] = MemoryRegion {
        start: 0x10_4000,
        len: 0x1000,
        kind: MemoryKind::Mmio,
        ..REGION
    };
    let before: Vec<_> = map
        .iter()
        .map(|r| (r.start, r.len, r.kind, r.note))
        .collect();
    // Free and firmware memory, two kinds of the firmware, firmware only, and no memory at all.
    let ranges = [
        (0xff, 2),
        (0x101, 2),
        (0x103, 2),
        (0x100, 1),
        (0x104, 1),
        (0x900, 1),
    ];
    assert_eq!(
        mark(
            &mut map,
            4,
            &ranges.map(|(first, pages)| Range { first, pages })
        ),
        4
    );
    assert!(
        before.iter().eq(map
            .iter()
            .map(|r| (r.start, r.len, r.kind, r.note))
            .collect::<Vec<_>>()
            .iter())
    );
}

fn device(size: u16, texts: &str) -> Vec<u8> {
    let mut entry = Vec::from([0; 40]);
    entry[..2].copy_from_slice(&[17, 40]);
    entry[12..14].copy_from_slice(&size.to_le_bytes());
    entry.extend(
        texts
            .bytes()
            .map(|byte| if byte == b'|' { 0 } else { byte }),
    );
    entry.extend([0, 0]);
    entry
}

#[test]
fn other_modules_have_another_mark() {
    let bios = Vec::from([0, 5, 0, 0, 9, 0, 0]);
    let end = Vec::from([127, 4, 0, 0, 0, 0]);
    let table = |serial: &str, size| {
        [
            bios.clone(),
            device(size, "DIMM_A|Maker|S1"),
            device(size, serial),
            end.clone(),
        ]
        .concat()
    };
    let first = modules_in(&table("DIMM_B|Maker|S2", 0x4000));
    assert_eq!(first, modules_in(&table("DIMM_B|Maker|S2", 0x4000)));
    assert_ne!(first, modules_in(&table("DIMM_B|Maker|S3", 0x4000)));
    assert_ne!(first, modules_in(&table("DIMM_B|Maker|S2", 0x2000)));
    let whole = table("DIMM_B|Maker|S2", 0x4000);
    for len in 0..whole.len() {
        modules_in(&whole[..len]);
    }
    modules_in(&[17; 300]);

    let mut head = [0; 32];
    assert_eq!(super::table(&head), None);
    head[..5].copy_from_slice(b"_SM3_");
    head[12..16].copy_from_slice(&900u32.to_le_bytes());
    assert_eq!(super::table(&head), None);
    head[16..24].copy_from_slice(&0x7f00_1000u64.to_le_bytes());
    assert_eq!(super::table(&head), Some((0x7f00_1000, 900)));
    assert_eq!(unsafe { modules(0) }, 0);
}
