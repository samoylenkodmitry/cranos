use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer, unpack, unpack_range};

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
            _ => (0..512).flat_map(|i| (0x7f00_0000_0000 + (next() % 64) * 16 + i).to_le_bytes()).collect(),
        }
    };
    (0..CHUNK / 4096)
        .flat_map(|_| {
            let part = (next() >> 32) as usize % 100;
            let kind = if part < empty { 0 } else if part < empty + noise { 1 } else { 2 };
            page(kind, &mut next)
        })
        .collect()
}

fn pack(chunk: &[u8]) -> Option<Vec<u8>> {
    let mut packer = Packer::default();
    while !packer.step(chunk) {}
    packer.finish()
}

fn unpack_all(stored: &[u8]) -> Result<Vec<u8>, &'static str> {
    // The memory for a guest can hold old data.
    let mut raw = vec![0xa5; CHUNK];
    raw.chunks_mut(BLOCK).enumerate().try_for_each(|(i, block)| unpack(stored, i, block))?;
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
        assert!(packed.len() < CHUNK && packed.len().is_multiple_of(4096), "{}", packed.len());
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
        let at = if state % 2 == 0 { state as usize / 2 % 32 } else { state as usize % bad.len() };
        bad[at] ^= 1 << (state >> 29);
        // The hash of the store finds the damage before. Here only the bounds count.
        let _ = unpack_all(&bad);
    }
}
