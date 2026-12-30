//! pack_kernel KERNEL OUT: pack the kernel for the EFI. `scripts/build.sh` runs it on the build computer.
//!
//! The encoder looks for the longest match at each place and then takes the cheapest way through each block. LZ4 has
//! the same price for each distance, so this gives the smallest result. The unpacking stays as fast as before.
#[allow(dead_code, reason = "the boot program uses the rest")]
#[path = "../src/packed.rs"]
mod packed;

use packed::{BLOCK, MAGIC, Packed};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The headers of the kernel lie in the first page. The loader needs them before it can choose the place of the kernel.
const HEAD: usize = 4096;
const SHORTEST: usize = 4;
const FARTHEST: usize = 65535;
/// The format wants no match in the last 5 bytes and no start of a match in the last 12 bytes.
const PLAIN_END: usize = 5;
const LAST_START: usize = 12;
/// Places to compare for each byte.
const TRIES: usize = 256;

/// The longest match for each place: its length and its distance. A length of 0 means none.
fn matches(data: &[u8]) -> Vec<(u32, u16)> {
    let mut found = vec![(0, 0); data.len()];
    let Some(starts) = data.len().checked_sub(LAST_START) else {
        return found;
    };
    let end = data.len() - PLAIN_END;
    let mut newest = vec![u32::MAX; 1 << 17];
    let mut older = vec![u32::MAX; data.len()];
    for at in 0..=starts {
        let word = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let slot = (word.wrapping_mul(2_654_435_761) >> 15) as usize;
        let mut place = std::mem::replace(&mut newest[slot], at as u32);
        older[at] = place;
        let (mut length, mut distance) = (SHORTEST - 1, 0);
        // The rest of a long match is good enough. This keeps long runs of one byte fast.
        if at > 0 && found[at - 1].0 > 1024 {
            found[at] = (found[at - 1].0 - 1, found[at - 1].1);
            continue;
        }
        for _ in 0..TRIES {
            if place == u32::MAX || at - place as usize > FARTHEST {
                break;
            }
            let from = place as usize;
            if at + length < end && data[from + length] == data[at + length] {
                let same = data[from..].iter().zip(&data[at..end]).take_while(|(a, b)| a == b).count();
                if same > length {
                    (length, distance) = (same, at - from);
                }
            }
            place = older[from];
        }
        if distance != 0 {
            found[at] = (length as u32, distance as u16);
        }
    }
    found
}

/// Bytes after the token for a length. `short` is the largest value that the token holds alone.
fn extra(length: usize, short: usize) -> usize {
    if length < short { 0 } else { (length - short) / 255 + 1 }
}

fn write_length(out: &mut Vec<u8>, length: usize, short: usize) {
    if length >= short {
        let rest = length - short;
        out.extend(std::iter::repeat_n(255, rest / 255));
        out.push((rest % 255) as u8);
    }
}

fn pack(data: &[u8]) -> Vec<u8> {
    let found = matches(data);
    // The price of the rest of the block from each place, and the length of the match that starts there.
    let mut price = vec![0u32; data.len() + 1];
    let mut take = vec![0u32; data.len()];
    for at in (0..data.len()).rev() {
        let mut best = (price[at + 1] + 1, 0);
        let longest = found[at].0 as usize;
        let mut consider = |length: usize| {
            let cost = 3 + extra(length - SHORTEST, 15) as u32 + price[at + length];
            if cost < best.0 {
                best = (cost, length as u32);
            }
        };
        if longest >= SHORTEST {
            (SHORTEST..=longest.min(64)).for_each(&mut consider);
            consider(longest);
        }
        (price[at], take[at]) = best;
    }
    let mut out = Vec::with_capacity(price[0] as usize + 1024);
    let (mut at, mut plain) = (0, 0);
    while at < data.len() {
        let length = take[at] as usize;
        if length == 0 {
            at += 1;
            continue;
        }
        let more = length - SHORTEST;
        out.push(((at - plain).min(15) << 4 | more.min(15)) as u8);
        write_length(&mut out, at - plain, 15);
        out.extend(&data[plain..at]);
        out.extend(found[at].1.to_le_bytes());
        write_length(&mut out, more, 15);
        at += length;
        plain = at;
    }
    out.push(((at - plain).min(15) << 4) as u8);
    write_length(&mut out, at - plain, 15);
    out.extend(&data[plain..]);
    out
}

fn pack_file(file: &[u8]) -> Vec<u8> {
    let (head, body) = file.split_at(HEAD.min(file.len()));
    let blocks: Vec<_> = body.chunks(BLOCK).collect();
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(blocks.len());
    let mut done: Vec<(usize, Vec<u8>)> = std::thread::scope(|scope| {
        let work = || {
            let turn = || Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&n| n < blocks.len());
            std::iter::from_fn(turn).map(|n| (n, pack(blocks[n]))).collect::<Vec<_>>()
        };
        let threads: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    });
    done.sort();
    let mut out = MAGIC.to_vec();
    for number in [head.len(), file.len()] {
        out.extend(u32::try_from(number).expect("the kernel is too large").to_le_bytes());
    }
    out.extend(head);
    done.iter().for_each(|(_, block)| out.extend((block.len() as u32).to_le_bytes()));
    done.iter().for_each(|(_, block)| out.extend(block));
    out
}

/// The loader unpacks the kernel to its final place. So each part must have the same distance from the first one in the
/// file and in the memory, and empty memory must come after the end of the file.
fn lies_as_in_memory(kernel: &[u8]) -> bool {
    let number = |at: usize, len: usize| {
        let mut bytes = [0; 8];
        bytes[..len].copy_from_slice(&kernel[at..at + len]);
        u64::from_le_bytes(bytes)
    };
    let (table, count) = (number(32, 8) as usize, number(56, 2) as usize);
    if table + 56 * count > HEAD {
        return false;
    }
    // The place in the file, the address, the length in the file and the length in the memory of each loaded part.
    let parts: Vec<_> = (0..count)
        .map(|n| table + 56 * n)
        .filter(|&at| number(at, 4) == 1 && number(at + 40, 8) != 0)
        .map(|at| [8, 16, 32, 40].map(|field| number(at + field, 8)))
        .collect();
    let base = parts.iter().map(|part| part[1]).min().unwrap_or(0) & !0xfff;
    let end = (kernel.len() - HEAD) as u64;
    parts.iter().all(|&[offset, address, file, memory]| {
        let place = address - base;
        (file == 0 || offset == place + HEAD as u64) && (memory == file || place + file >= end)
    })
}

fn unpack_file(bytes: &[u8]) -> Option<Vec<u8>> {
    let packed = Packed::parse(bytes)?;
    let mut file = packed.head.to_vec();
    file.resize(packed.len, 0);
    packed.unpack(&mut file[packed.head.len()..])?;
    Some(file)
}

fn main() {
    let [_, source, target] = &std::env::args().collect::<Vec<_>>()[..] else {
        panic!("pack_kernel KERNEL OUT");
    };
    let kernel = std::fs::read(source).unwrap();
    assert!(kernel.len() > HEAD && lies_as_in_memory(&kernel), "the loader needs another layout of the kernel");
    let packed = pack_file(&kernel);
    assert!(unpack_file(&packed).is_some_and(|file| file == kernel), "the packed kernel is damaged");
    // Cargo looks at the date of this file.
    if !std::fs::read(target).is_ok_and(|old| old == packed) {
        std::fs::write(target, &packed).unwrap();
    }
    println!("{target}: {} of {} bytes", packed.len(), kernel.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes with short and long repeats, a long run of one byte and a part without any repeat.
    fn sample(len: usize) -> Vec<u8> {
        let mut state = 7u32;
        let mut random = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as u8
        };
        (0..len)
            .map(|at| match at % 5000 {
                0..1000 => random(),
                1000..2500 => 0,
                2500..4000 => (at % 37) as u8,
                _ => random() & 3,
            })
            .collect()
    }

    #[test]
    fn each_length_comes_back() {
        for len in (0..40).chain([255, 270, 271, 272, 526, 70_000, HEAD, HEAD + 1, HEAD + BLOCK, HEAD + BLOCK + 13]) {
            let file = sample(len);
            let packed = pack_file(&file);
            assert!(unpack_file(&packed).is_some_and(|back| back == file), "{len} bytes");
        }
        assert!(pack_file(&sample(HEAD + 100_000)).len() < 50_000);
    }

    #[test]
    fn only_a_kernel_with_the_layout_of_the_memory_passes() {
        let kernel = |parts: [[u64; 4]; 3]| {
            let mut file = vec![0; HEAD + 0x1204];
            file[32] = 64;
            file[56] = 3;
            for (n, [offset, address, len, memory]) in parts.into_iter().enumerate() {
                file[64 + 56 * n] = 1;
                for (field, value) in [(8, offset), (16, address), (32, len), (40, memory)] {
                    file[64 + 56 * n + field..][..8].copy_from_slice(&value.to_le_bytes());
                }
            }
            lies_as_in_memory(&file)
        };
        let good = [[0x1000, 0x80000, 0x20, 0x20], [0x2200, 0x81200, 4, 4], [0x2210, 0x81210, 0, 0x2000]];
        assert!(kernel(good));
        for (part, field, value) in [(1, 0, 0x2100), (1, 1, 0x82200), (0, 3, 0x40), (2, 1, 0x80100)] {
            let mut bad = good;
            bad[part][field] = value;
            assert!(!kernel(bad), "part {part}, field {field}");
        }
    }

    #[test]
    fn a_damaged_file_is_no_kernel() {
        let file = sample(HEAD + BLOCK + 30_000);
        let packed = pack_file(&file);
        for len in [0, 7, 8, 15, 16, HEAD, 16 + HEAD, 23 + HEAD, 24 + HEAD, packed.len() / 2, packed.len() - 1] {
            assert!(unpack_file(&packed[..len]).is_none(), "cut after {len} bytes");
        }
        assert!(unpack_file(&[&packed[..], b"x"].concat()).is_none(), "one byte too much");
        // A changed byte must not write outside of the kernel. The magic and the lengths have their own check.
        for at in [0, 9, 13, 17 + HEAD, 21 + HEAD] {
            let mut bad = packed.clone();
            bad[at] ^= 0x40;
            assert!(unpack_file(&bad).is_none(), "changed byte {at}");
        }
        for at in (24 + HEAD..packed.len()).step_by(997) {
            let mut bad = packed.clone();
            bad[at] ^= 0x40;
            let _ = unpack_file(&bad);
        }
    }
}
