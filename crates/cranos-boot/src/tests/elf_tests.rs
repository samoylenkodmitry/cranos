use super::*;

fn fixture() -> Vec<u8> {
    let mut elf = vec![0u8; 256];
    elf[..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 2;
    elf[18] = 0x3e;
    elf[24..32].copy_from_slice(&0x2003u64.to_le_bytes());
    elf[32] = 64;
    elf[54] = 56;
    elf[56] = 3;
    for (i, (address, len)) in [(0x2003u64, 3u8), (0x2080, 0), (0x3000, 2)]
        .into_iter()
        .enumerate()
    {
        let start = 64 + 56 * i;
        elf[start] = 1;
        elf[start + 8] = 240 + i as u8;
        elf[start + 16..start + 24].copy_from_slice(&address.to_le_bytes());
        elf[start + 32] = len;
        elf[start + 40] = 16;
    }
    elf[240..244].copy_from_slice(b"abcd");
    elf
}

fn check_copy(elf: &[u8], ordered: bool) {
    let image = Image::parse(elf).unwrap();
    assert_eq!(
        (image.base, image.size, image.ordered),
        (0x2000, 8192, ordered)
    );
    let mut ram = vec![0xa5; image.size + 2];
    unsafe { image.populate(ram.as_mut_ptr().add(1)) };
    let mut expected = vec![0; image.size + 2];
    expected[0] = 0xa5;
    expected[image.size + 1] = 0xa5;
    expected[4..7].copy_from_slice(b"abc");
    expected[4097..4099].copy_from_slice(b"cd");
    assert_eq!(ram, expected);
}

#[test]
fn ordered_segments_clear_padding_holes_and_bss() {
    check_copy(&fixture(), true);
}

#[test]
fn reversed_headers_preserve_the_same_image() {
    let mut elf = fixture();
    elf[64..232].rotate_left(56);
    check_copy(&elf, false);
}

#[test]
fn overlapping_headers_preserve_copy_order() {
    let mut elf = fixture();
    elf[176 + 16..176 + 24].copy_from_slice(&0x2004u64.to_le_bytes());
    let image = Image::parse(&elf).unwrap();
    assert!(!image.ordered);
    let mut ram = vec![0xaa; image.size];
    unsafe { image.populate(ram.as_mut_ptr()) };
    assert_eq!(&ram[2..7], b"\0acd\0");
    assert!(ram[7..].iter().all(|&b| b == 0));
}

#[test]
fn rejects_invalid_ranges_before_allocation() {
    for (index, byte) in [(54, 1), (32, 250), (64 + 40, 1), (64 + 8, 255), (24, 47)] {
        let mut elf = fixture();
        elf[index] = byte;
        assert!(Image::parse(&elf).is_err(), "at byte {index}");
    }
    let mut elf = fixture();
    elf[176 + 16..176 + 24].copy_from_slice(&(u64::MAX - 128).to_le_bytes());
    assert!(Image::parse(&elf).is_err());
    for n in 0..244 {
        assert!(Image::parse(&fixture()[..n]).is_err());
    }
}

/// A file whose parts lie in the memory as on the disk. The last part has empty memory after the end of the file.
fn flat() -> Vec<u8> {
    let mut elf = vec![0u8; 0x2204];
    elf[..256].copy_from_slice(&fixture());
    for (i, (offset, filesz, memsz)) in [(0x1000u64, 0x20u64, 0x20u64), (0x2200, 4, 4), (0x2210, 0, 0x2000)]
        .into_iter()
        .enumerate()
    {
        let start = 64 + 56 * i;
        for (at, value) in [(8, offset), (16, offset + 0x1000), (32, filesz), (40, memsz)] {
            elf[start + at..start + at + 8].copy_from_slice(&value.to_le_bytes());
        }
    }
    elf[0x1000..0x1020].fill(0x11);
    elf[0x2200..].copy_from_slice(b"last");
    elf[24..32].copy_from_slice(&0x2003u64.to_le_bytes());
    elf
}

#[test]
fn a_packed_kernel_gets_the_same_memory_as_a_plain_one() {
    let elf = flat();
    let image = Image::parse_head(&elf[..0x1000], elf.len()).unwrap();
    let (mut plain, mut packed) = (vec![0xa5; image.size], vec![0xa5; image.size]);
    unsafe { Image::parse(&elf).unwrap().populate(plain.as_mut_ptr()) };
    let done = image.fill(&mut packed, 0x1000, elf.len(), |out| {
        out.copy_from_slice(&elf[0x1000..]);
        Some(())
    });
    assert_eq!((done, packed), (Ok(()), plain));
}

#[test]
fn a_packed_kernel_needs_the_layout_of_the_memory() {
    let try_fill = |elf: &[u8], head: usize, ram: usize| {
        let image = Image::parse_head(&elf[..0x1000], elf.len()).unwrap();
        image.fill(&mut vec![0; ram.min(image.size)], head, elf.len(), |_| Some(()))
    };
    let good = flat();
    assert!(try_fill(&good, 0x1000, usize::MAX).is_ok());
    // Another start, too little memory, a moved part and empty memory in the middle of the file.
    assert!(try_fill(&good, 0x800, usize::MAX).is_err());
    assert!(try_fill(&good, 0x1000, 0x1200).is_err());
    for (place, value) in [(120 + 16, 0x3300u64), (64 + 40, 0x40)] {
        let mut elf = flat();
        elf[place..place + 8].copy_from_slice(&value.to_le_bytes());
        assert!(try_fill(&elf, 0x1000, usize::MAX).is_err(), "at byte {place}");
    }
    let image = Image::parse_head(&good[..0x1000], good.len()).unwrap();
    let damaged = image.fill(&mut vec![0; image.size], 0x1000, good.len(), |_| None);
    assert_eq!(damaged, Err("the packed kernel is damaged"));
}
