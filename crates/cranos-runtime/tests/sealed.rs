use std::cell::Cell;
use std::collections::HashSet;

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use cranos_runtime::sealed::{Block, Key, MainKey, PREFIX, Save, Sealed, Wrong, head_len, places};
use cranos_runtime::win_snapshot::win_block_nonce;

fn random(start: u64) -> impl Fn(&mut [u8]) -> Result<(), &'static str> {
    let next = Cell::new(start);
    move |out| {
        for part in out.chunks_mut(8) {
            next.set(
                next.get()
                    .wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(0x1405_7B7E_F767_814F),
            );
            part.copy_from_slice(&(next.get() ^ next.get() >> 29).to_le_bytes()[..part.len()]);
        }
        Ok(())
    }
}

fn main_key(id: u8) -> MainKey {
    MainKey {
        id: [id; 16],
        key: Key::take(&mut [id; 32]),
    }
}

const NAME: &str = "base:@system";

fn blocks(count: u8) -> Vec<Block> {
    (0..count)
        .map(|n| Block {
            len: u32::from(n) * 5000 + 1,
            sha256: [n; 32],
        })
        .collect()
}

#[test]
fn a_copy_opens_with_its_main_key() {
    let (main, random) = (main_key(1), random(7));
    let save = Save::new(&main, &random).unwrap();
    let text: Vec<u8> = (0..5000u32).map(|n| (n * 7) as u8).collect();
    let mut block = text.clone();
    save.key().crypt(3, 0, &mut block);
    assert_ne!(block, text);
    let about = vec![0x41; 9000];
    let head = save.finish(NAME, &about, &blocks(9)).unwrap();
    assert_eq!(head_len(&head[..PREFIX]), Some(head.len()));
    assert!(
        !head.windows(8).any(|part| part == [0x41; 8]),
        "the list is readable"
    );

    let copy = Sealed::open(NAME, &main, &head).unwrap();
    assert_eq!((&copy.about, &copy.blocks), (&about, &blocks(9)));
    let (len, wanted, end) = places(about.len(), blocks(9).iter().map(|block| block.len));
    assert_eq!((len, &wanted), (head.len(), &copy.places));
    assert_eq!(copy.places[0], head.len() as u64);
    for (at, (block, next)) in copy
        .places
        .iter()
        .zip(blocks(9).iter().zip(copy.places[1..].iter().chain([&end])))
    {
        assert!(at % 4096 == 0 && at + u64::from(block.len) <= *next);
    }
    // The parts of a block come in any order.
    for (at, end) in [(4096, 5000), (0, 16), (16, 4096)] {
        copy.key.crypt(3, at, &mut block[at..end]);
    }
    assert_eq!(block, text);

    let wrong = |main: MainKey| Sealed::open(NAME, &main, &head).err();
    assert_eq!(wrong(main_key(2)), Some(Wrong::Key));
    assert_eq!(
        wrong(MainKey {
            id: [1; 16],
            key: Key::take(&mut [2; 32])
        }),
        Some(Wrong::Key)
    );
    assert_eq!(
        Sealed::open("base:@other", &main, &head).err(),
        Some(Wrong::Data)
    );
}

#[test]
fn a_changed_head_does_not_open() {
    let (main, random) = (main_key(1), random(7));
    let head = Save::new(&main, &random)
        .unwrap()
        .finish(NAME, &[5; 300], &blocks(3))
        .unwrap();
    let used = 141 + 8 + 300 + 3 * 36;
    for at in 0..used {
        let mut changed = head.clone();
        changed[at] ^= 1;
        assert!(Sealed::open(NAME, &main, &changed).is_err(), "byte {at}");
    }
    for len in [0, 1, 16, 141, 4095] {
        assert!(head_len(&head[..len.min(8)]).is_none());
        assert!(Sealed::open(NAME, &main, &head[..len]).is_err());
    }
    let mut long = head.clone();
    long[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(head_len(&long), None);
}

#[test]
fn the_blocks_use_the_standard_cipher() {
    let (main, random) = (main_key(1), |out: &mut [u8]| {
        out.fill(9);
        Ok(())
    });
    let save = Save::new(&main, &random).unwrap();
    let text = [0x5A; 100];
    let nonce = win_block_nonce(2, 0x0102_0304_0506);
    let wanted = Aes256Gcm::new((&[9; 32]).into())
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &text,
                aad: &[],
            },
        )
        .unwrap();
    let mut block = text;
    save.key().crypt(0x0102_0304_0506, 32, &mut block);
    assert_eq!(block, wanted[..100]);
}

#[test]
fn no_save_and_no_block_uses_the_bytes_of_another_one() {
    let (main, random) = (main_key(1), random(7));
    let mut seen = HashSet::new();
    // The same memory is saved again and again.
    for _ in 0..50 {
        let save = Save::new(&main, &random).unwrap();
        for (number, at) in [(0, 0), (0, 16), (1, 0), (1 << 32, 0), (u64::MAX, 0)] {
            let mut block = [0; 16];
            save.key().crypt(number, at, &mut block);
            assert!(seen.insert(block.to_vec()));
        }
        let head = save.finish(NAME, &[0; 64], &[]).unwrap();
        // The closed key, the nonce above it and the closed list.
        for part in [16 + 61..16 + 77, 16 + 49..16 + 61, 141..157] {
            assert!(seen.insert(head[part].to_vec()));
        }
    }
}

#[test]
fn bad_random_bytes_make_no_key() {
    let bad = |out: &mut [u8]| {
        out.fill(1);
        Err("the source repeats itself")
    };
    assert!(Save::new(&main_key(1), &bad).is_err());
    assert!(Key::random(&bad).is_err());
}
