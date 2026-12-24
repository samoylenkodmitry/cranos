use std::cell::Cell;
use std::collections::HashSet;

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use cranos_runtime::sealed::{Key, MainKey, SaveKey};
use cranos_runtime::win_snapshot::{WinStoreKeyHeader, win_block_nonce};

/// Gives other bytes at each call.
fn random(start: u64) -> impl Fn(&mut [u8]) -> Result<(), &'static str> {
    let next = Cell::new(start);
    move |out| {
        for part in out.chunks_mut(8) {
            next.set(next.get().wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F));
            part.copy_from_slice(&(next.get() ^ next.get() >> 29).to_le_bytes()[..part.len()]);
        }
        Ok(())
    }
}

fn main_key(id: u8) -> MainKey {
    MainKey { id: [id; 16], key: Key::take(&mut [id; 32]) }
}

#[test]
fn only_the_main_key_opens_a_copy() {
    let (main, random) = (main_key(1), random(7));
    let (key, header) = SaveKey::new(&main, &random).unwrap();
    assert!(header.is_encrypted() && header.validate().is_ok());
    let text: Vec<u8> = (0..5000u32).map(|n| (n * 7) as u8).collect();
    let mut block = text.clone();
    key.crypt(3, 0, &mut block);
    assert_ne!(block, text);

    let again = SaveKey::open(&main, &header).unwrap();
    // The parts of a block come in any order.
    for (at, end) in [(4096, 5000), (0, 16), (16, 4096)] {
        again.crypt(3, at, &mut block[at..end]);
    }
    assert_eq!(block, text);

    assert!(SaveKey::open(&main_key(2), &header).is_none());
    assert!(SaveKey::open(&MainKey { id: [1; 16], key: Key::take(&mut [2; 32]) }, &header).is_none());
    assert!(SaveKey::open(&main, &WinStoreKeyHeader::plaintext()).is_none());
    for change in 0..48 {
        let mut header = header;
        header.wrapped_key[change] ^= 1;
        assert!(SaveKey::open(&main, &header).is_none());
    }
    let mut other = header;
    other.wrap_nonce[0] ^= 1;
    assert!(SaveKey::open(&main, &other).is_none());
}

#[test]
fn a_changed_list_does_not_open() {
    let (main, random) = (main_key(1), random(7));
    let (key, _) = SaveKey::new(&main, &random).unwrap();
    let (head, text) = (b"the readable head", b"the list of the blocks".to_vec());
    let mut list = text.clone();
    let tag = key.seal_list(head, &mut list);
    assert_ne!(list, text);
    let mut open = list.clone();
    assert!(key.open_list(head, &mut open, &tag) && open == text);
    assert!(!key.open_list(b"the readable heap", &mut list.clone(), &tag));
    assert!(!key.open_list(head, &mut list.clone(), &[0; 16]));
    list[4] ^= 1;
    assert!(!key.open_list(head, &mut list, &tag));
}

/// GCM encrypts with the same counter mode, but its text begins at the second counter.
#[test]
fn the_blocks_use_the_standard_cipher() {
    let (main, random) = (main_key(1), |out: &mut [u8]| {
        out.fill(9);
        Ok(())
    });
    let (key, _) = SaveKey::new(&main, &random).unwrap();
    let text = [0x5A; 100];
    let nonce = win_block_nonce(2, 0x0102_0304_0506);
    let wanted = Aes256Gcm::new((&[9; 32]).into())
        .encrypt(Nonce::from_slice(&nonce), Payload { msg: &text, aad: &[] })
        .unwrap();
    let mut block = text;
    key.crypt(0x0102_0304_0506, 32, &mut block);
    assert_eq!(block, wanted[..100]);
}

#[test]
fn no_save_and_no_block_uses_the_bytes_of_another_one() {
    let (main, random) = (main_key(1), random(7));
    let mut seen = HashSet::new();
    // The same memory is saved again and again.
    for _ in 0..50 {
        let (key, header) = SaveKey::new(&main, &random).unwrap();
        assert!(seen.insert(header.wrapped_key[..16].to_vec()) && seen.insert(header.wrap_nonce.to_vec()));
        for (number, at) in [(0, 0), (0, 16), (1, 0), (1 << 32, 0), (u64::MAX, 0)] {
            let mut block = [0; 16];
            key.crypt(number, at, &mut block);
            assert!(seen.insert(block.to_vec()));
        }
        let mut list = vec![0; 16];
        key.seal_list(&[], &mut list);
        assert!(seen.insert(list));
    }
}

#[test]
fn bad_random_bytes_make_no_key() {
    let bad = |out: &mut [u8]| {
        out.fill(1);
        Err("the source repeats itself")
    };
    assert!(SaveKey::new(&main_key(1), &bad).is_err());
    assert!(Key::random(&bad).is_err());
}
