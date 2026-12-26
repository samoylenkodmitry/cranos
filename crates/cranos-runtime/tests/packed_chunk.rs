use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer, unpack, unpack_range};

const BLOCKS: usize = CHUNK / BLOCK;
const TABLE: usize = BLOCKS * 4;
const SECTOR: usize = 4096;
const LONGEST: usize = CHUNK - CHUNK / 16;

/// Memory of a program: text, empty pages and numbers without a pattern.
fn memory(seed: u64, empty: usize, noise: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let page = |kind: usize, next: &mut dyn FnMut() -> u64| -> Vec<u8> {
        match kind {
            0 => vec![0; 4096],
            1 => (0..512).flat_map(|_| next().to_le_bytes()).collect(),
            _ => (0..512)
                .flat_map(|i| (0x7f00_0000_0000 + (next() % 64) * 16 + i).to_le_bytes())
                .collect(),
        }
    };
    (0..CHUNK / 4096)
        .flat_map(|_| {
            let part = (next() >> 32) as usize % 100;
            let kind = if part < empty {
                0
            } else if part < empty + noise {
                1
            } else {
                2
            };
            page(kind, &mut next)
        })
        .collect()
}

fn pack(chunk: &[u8]) -> Option<Vec<u8>> {
    let mut packer = Packer::default();
    while !packer.step(chunk) {}
    packer.finish()
}

/// Exact pre-optimization packed format oracle for bit-for-bit byte parity checks.
fn pack_reference(chunk: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = vec![0u8; TABLE];
    let mut next = 0usize;
    while next < BLOCKS && bytes.len() <= LONGEST {
        let raw = &chunk[next * BLOCK..][..BLOCK];
        let at = bytes.len();
        let len = if raw.iter().all(|&b| b == 0) {
            0
        } else {
            bytes.resize(at + lz4_flex::block::get_maximum_output_size(BLOCK), 0);
            match lz4_flex::block::compress_into(raw, &mut bytes[at..]) {
                Ok(len) if len < BLOCK => len,
                _ => {
                    bytes[at..at + BLOCK].copy_from_slice(raw);
                    BLOCK
                }
            }
        };
        bytes.truncate(at + len);
        bytes[next * 4..][..4].copy_from_slice(&(len as u32).to_le_bytes());
        next += 1;
    }
    bytes.resize(bytes.len().next_multiple_of(SECTOR), 0);
    (next == BLOCKS && bytes.len() <= LONGEST).then_some(bytes)
}

fn unpack_all(stored: &[u8]) -> Result<Vec<u8>, &'static str> {
    // The memory for a guest can hold old data.
    let mut raw = vec![0xa5; CHUNK];
    raw.chunks_mut(BLOCK)
        .enumerate()
        .try_for_each(|(i, block)| unpack(stored, i, block))?;
    Ok(raw)
}

#[test]
fn batched_unpack_range_matches_single_block_unpack() {
    for seed in [1, 3, 5, 9] {
        let chunk = memory(seed, 35, 35);
        let stored = pack(&chunk).unwrap_or_else(|| chunk.clone());
        let mut batched = vec![0x5Au8; CHUNK];
        unpack_range(&stored, 0, 4, &mut batched[..4 * BLOCK]).unwrap();
        unpack_range(&stored, 4, 4, &mut batched[4 * BLOCK..]).unwrap();
        assert_eq!(batched, chunk);
    }
}

#[test]
fn a_chunk_comes_back_as_it_was() {
    for (seed, empty, noise) in [(1, 0, 0), (2, 30, 10), (3, 90, 0), (4, 0, 60), (5, 50, 50)] {
        let chunk = memory(seed, empty, noise);
        let packed = pack(&chunk).unwrap();
        assert!(
            packed.len() < CHUNK && packed.len().is_multiple_of(4096),
            "{}",
            packed.len()
        );
        assert!(unpack_all(&packed).unwrap() == chunk, "{seed}");
    }
}

#[test]
fn empty_memory_takes_one_sector() {
    assert_eq!(pack(&vec![0; CHUNK]).unwrap().len(), 4096);
    // One byte is enough.
    for at in [0, BLOCK - 1, CHUNK / 2 + 77, CHUNK - 1] {
        let mut chunk = vec![0; CHUNK];
        chunk[at] = 1;
        assert!(unpack_all(&pack(&chunk).unwrap()).unwrap() == chunk, "{at}");
    }
}

#[test]
fn memory_without_a_pattern_stays_as_it_is() {
    let chunk = memory(9, 0, 100);
    assert!(pack(&chunk).is_none());
    assert!(unpack_all(&chunk).unwrap() == chunk);
}

#[test]
fn a_damaged_chunk_never_leaves_its_memory() {
    let good = pack(&memory(7, 20, 20)).unwrap();
    for len in [0, 31, 32, good.len() / 2] {
        assert!(unpack_all(&good[..len]).is_err(), "{len}");
    }
    let mut state = 77u32;
    for _ in 0..200 {
        let mut bad = good.clone();
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let at = if state.is_multiple_of(2) {
            state as usize / 2 % 32
        } else {
            state as usize % bad.len()
        };
        bad[at] ^= 1 << (state >> 29);
        // The hash of the store finds the damage before. Here only the bounds count.
        let _ = unpack_all(&bad);
    }
}

#[test]
fn packed_bytes_match_reference_bit_for_bit() {
    let zero = vec![0u8; CHUNK];
    assert_eq!(pack(&zero), pack_reference(&zero));

    // Sparse tail blocks exercise both `next < 4` and `next >= 4` reserve calculations.
    for first_nonempty_block in 0..BLOCKS {
        let mut sparse = vec![0u8; CHUNK];
        let src = memory(10 + first_nonempty_block as u64, 0, 100);
        let offset = first_nonempty_block * BLOCK;
        sparse[offset..offset + BLOCK].copy_from_slice(&src[..BLOCK]);
        let actual = pack(&sparse);
        let expected = pack_reference(&sparse);
        assert_eq!(actual, expected, "tail block {first_nonempty_block}");
        assert_eq!(unpack_all(actual.as_ref().unwrap()).unwrap(), sparse);
    }

    // Diverse density/entropy profiles + alternating empty and incompressible blocks.
    for (seed, empty, noise) in [
        (11, 85, 5),
        (12, 10, 10),
        (13, 0, 60),
        (14, 0, 75),
        (15, 0, 100),
        (16, 40, 40),
    ] {
        let chunk = memory(seed, empty, noise);
        assert_eq!(pack(&chunk), pack_reference(&chunk), "seed={seed}");
    }

    // Alternating raw + zero + compressible blocks across the 1 MiB and LONGEST boundaries.
    let raw_chunk = memory(99, 0, 100);
    let comp_chunk = memory(77, 0, 0);
    let mut mixed_blocks = vec![0u8; CHUNK];
    for b in [0, 2, 4, 5, 6] {
        mixed_blocks[b * BLOCK..(b + 1) * BLOCK]
            .copy_from_slice(&raw_chunk[b * BLOCK..(b + 1) * BLOCK]);
    }
    mixed_blocks[7 * BLOCK..8 * BLOCK].copy_from_slice(&comp_chunk[7 * BLOCK..8 * BLOCK]);
    let actual = pack(&mixed_blocks);
    assert_eq!(actual, pack_reference(&mixed_blocks));
    let stored = actual.unwrap_or_else(|| mixed_blocks.clone());
    assert_eq!(unpack_all(&stored).unwrap(), mixed_blocks);

    // 7 raw blocks + 1 compressible block just under LONGEST -> both return identical Some(..).
    let mut under_longest = raw_chunk.clone();
    under_longest[7 * BLOCK..7 * BLOCK + 140_000].fill(0x3C);
    let actual_under = pack(&under_longest);
    assert!(actual_under.is_some());
    assert_eq!(actual_under, pack_reference(&under_longest));
    assert_eq!(
        unpack_all(actual_under.as_ref().unwrap()).unwrap(),
        under_longest
    );

    // 7 raw blocks + 1 block compressing < BLOCK yet > LONGEST -> both return None.
    let mut over_longest = raw_chunk;
    over_longest[7 * BLOCK..7 * BLOCK + 100_000].fill(0x3C);
    assert_eq!(pack(&over_longest), None);
    assert_eq!(pack_reference(&over_longest), None);
}

#[test]
fn unpack_range_handles_boundary_and_error_cases() {
    let chunk = memory(42, 30, 30);
    let packed = pack(&chunk).unwrap();

    // Unpacking a sub-range starting at block 3 matches the source slice.
    let mut slice_out = vec![0xEE; 5 * BLOCK];
    unpack_range(&packed, 3, 5, &mut slice_out).unwrap();
    assert_eq!(&slice_out[..], &chunk[3 * BLOCK..8 * BLOCK]);

    // Zero-count range succeeds on valid chunk and still rejects truncated header.
    unpack_range(&packed, 5, 0, &mut []).unwrap();
    assert!(unpack_range(&packed[..TABLE - 1], 0, 0, &mut []).is_err());

    // Uncompressed CHUNK-length passthrough.
    let mut raw_slice = vec![0; 3 * BLOCK];
    unpack_range(&chunk, 2, 3, &mut raw_slice).unwrap();
    assert_eq!(&raw_slice[..], &chunk[2 * BLOCK..5 * BLOCK]);

    // Invalid range coordinates or mismatched buffer lengths fail cleanly.
    assert!(unpack_range(&packed, BLOCKS, 1, &mut vec![0; BLOCK]).is_err());
    assert!(unpack_range(&packed, 7, 2, &mut vec![0; 2 * BLOCK]).is_err());
    assert!(unpack_range(&packed, usize::MAX, 1, &mut vec![0; BLOCK]).is_err());
    assert!(unpack_range(&packed, 0, 2, &mut vec![0; BLOCK]).is_err());

    // Table entry overflow or length beyond stored buffer is rejected.
    let mut bad_table = packed.clone();
    bad_table[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(unpack_range(&bad_table, 0, 1, &mut vec![0; BLOCK]).is_err());
    assert!(unpack_range(&bad_table, 1, 1, &mut vec![0; BLOCK]).is_err());

    let mut bad_len = packed;
    bad_len[0..4].copy_from_slice(&((BLOCK as u32) + 1).to_le_bytes());
    assert!(unpack_range(&bad_len, 0, 1, &mut vec![0; BLOCK]).is_err());

    // Corrupted compressed payload (invalid zero match offset) reports a damaged block cleanly.
    let mut bad_lz4 = vec![0u8; SECTOR];
    bad_lz4[0..4].copy_from_slice(&4u32.to_le_bytes());
    bad_lz4[TABLE..TABLE + 4].copy_from_slice(&[0x10, 0xAA, 0x00, 0x00]);
    assert_eq!(
        unpack_range(&bad_lz4, 0, 1, &mut vec![0; BLOCK]),
        Err("damaged packed block")
    );
}
