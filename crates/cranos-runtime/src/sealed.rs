//! Encrypted memory of programs in the store.
//!
//! A main key belongs to the computer or to the password of a person, see [`crate::store_key`]. Each save
//! takes a random key of its own. The main key closes this key, and the header of the copy holds the result.
//!
//! The blocks of the memory use AES-256 in counter mode. The list of the blocks has the SHA-256 of each
//! encrypted block. AES-256-GCM closes the list. So a reader first opens the list, then compares the hash of
//! a block, and then decrypts the block. Changed or exchanged blocks never reach a guest.
//!
//! Counter mode needs one rule: a key never closes two different contents under one number. A save that
//! starts again therefore takes a new key. [`SaveKey`] has no copy, and only [`SaveKey::new`] makes one for a
//! save.

use aes::Aes256;
use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use alloc::vec::Vec;
use ctr::cipher::{InnerIvInit, StreamCipher, StreamCipherSeek};
use cranos_boot_info::board_key::wipe;

use crate::win_snapshot::{WinStoreCipher, WinStoreKeyHeader, win_block_nonce};

type Stream<'a> = ctr::Ctr32BE<&'a Aes256>;

pub const TAG: usize = 16;
/// The number of the closed list in a copy.
const LIST: u32 = 1;
/// The numbers of the blocks in a copy.
const BLOCK: u32 = 2;
/// The start of the text that belongs to a closed key.
const KEY_LABEL: &[u8] = b"CranOS key of a saved copy";

/// Fills a buffer with bytes that are good enough for a key on a disk.
pub type Random<'a> = &'a dyn Fn(&mut [u8]) -> Result<(), &'static str>;

/// A secret of 32 bytes. It has no `Debug` and no copy, and its memory is overwritten at the end.
pub struct Key([u8; 32]);

impl Drop for Key {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

impl Key {
    /// Moves the secret and overwrites its old place.
    pub fn take(bytes: &mut [u8; 32]) -> Self {
        let key = Self(*bytes);
        wipe(bytes);
        key
    }

    pub fn random(random: Random) -> Result<Self, &'static str> {
        let mut key = Self([0; 32]);
        random(&mut key.0).map(|()| key)
    }

    /// Closes another key. `about` must be the same when it opens again. A nonce never comes twice.
    pub fn wrap(&self, key: &Self, nonce: &[u8; 12], about: &[&[u8]]) -> [u8; 48] {
        let mut out = [0; 48];
        out[..32].copy_from_slice(&key.0);
        let tag = Aes256Gcm::new((&self.0).into())
            .encrypt_in_place_detached(Nonce::from_slice(nonce), &about.concat(), &mut out[..32])
            .expect("a key is shorter than the limit of the cipher");
        out[32..].copy_from_slice(&tag);
        out
    }

    /// `None`: this is not the key that closed it, or somebody changed it.
    pub fn unwrap(&self, wrapped: &[u8; 48], nonce: &[u8; 12], about: &[&[u8]]) -> Option<Self> {
        let mut key = Self([0; 32]);
        key.0.copy_from_slice(&wrapped[..32]);
        Aes256Gcm::new((&self.0).into())
            .decrypt_in_place_detached(Nonce::from_slice(nonce), &about.concat(), &mut key.0, Tag::from_slice(&wrapped[32..]))
            .ok()
            .map(|()| key)
    }
}

/// The key above the keys of all copies of one kind.
pub struct MainKey {
    pub id: [u8; 16],
    pub key: Key,
}

/// The key of one save.
pub struct SaveKey {
    key: Key,
    blocks: Aes256,
}

impl SaveKey {
    fn with(key: Key) -> Self {
        let blocks = Aes256::new((&key.0).into());
        Self { key, blocks }
    }

    /// The key for one save. A save that starts again calls this again.
    pub fn new(main: &MainKey, random: Random) -> Result<(Self, WinStoreKeyHeader), &'static str> {
        let key = Key::random(random)?;
        let mut wrap_nonce = [0; 12];
        random(&mut wrap_nonce)?;
        let wrapped_key = main.key.wrap(&key, &wrap_nonce, &[KEY_LABEL, &main.id]);
        let header = WinStoreKeyHeader {
            cipher: WinStoreCipher::Aes256GcmKeyWrap,
            key_id: main.id,
            reserved: [0; 32],
            wrap_nonce,
            wrapped_key,
        };
        Ok((Self::with(key), header))
    }

    /// The key of a copy on the disk. `None`: another main key closed it.
    pub fn open(main: &MainKey, header: &WinStoreKeyHeader) -> Option<Self> {
        if !header.is_encrypted() || header.key_id != main.id {
            return None;
        }
        main.key.unwrap(&header.wrapped_key, &header.wrap_nonce, &[KEY_LABEL, &main.id]).map(Self::with)
    }

    /// Closes the list of the blocks. `head` stays readable, and nobody can change it. A save closes one list.
    pub fn seal_list(&self, head: &[u8], list: &mut Vec<u8>) -> [u8; TAG] {
        let cipher = Aes256Gcm::new((&self.key.0).into());
        let nonce = win_block_nonce(LIST, 0);
        let tag = cipher.encrypt_in_place_detached(Nonce::from_slice(&nonce), head, list);
        tag.expect("a list is shorter than the limit of the cipher").into()
    }

    /// Opens the list. Returns false when somebody changed it, its head or its tag.
    pub fn open_list(&self, head: &[u8], list: &mut [u8], tag: &[u8; TAG]) -> bool {
        let cipher = Aes256Gcm::new((&self.key.0).into());
        let nonce = win_block_nonce(LIST, 0);
        cipher.decrypt_in_place_detached(Nonce::from_slice(&nonce), head, list, Tag::from_slice(tag)).is_ok()
    }

    /// Encrypts or decrypts a part of block `number`. The part starts at byte `at` of the block.
    pub fn crypt(&self, number: u64, at: usize, bytes: &mut [u8]) {
        let nonce = win_block_nonce(BLOCK, number);
        let mut counter = [0; 16];
        counter[..12].copy_from_slice(&nonce);
        let core = ctr::CtrCore::inner_iv_init(&self.blocks, (&counter).into());
        let mut stream = Stream::from_core(core);
        stream.seek(at as u64);
        stream.apply_keystream(bytes);
    }
}
