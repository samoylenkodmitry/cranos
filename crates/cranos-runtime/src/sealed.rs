//! Encrypted memory of a started system in the store.
//!
//! The main key belongs to the computer, see [`cranos_boot_info::board_key`]. Each save takes a random key
//! of its own. The main key closes this key, and the header of the copy holds the result.
//!
//! The blocks of the memory use AES-256 in counter mode. The list of the blocks has the SHA-256 of each
//! encrypted block. AES-256-GCM closes the list. So a reader first opens the list, then compares the hash of
//! a block, and then decrypts the block. Changed or exchanged blocks never reach a guest.
//!
//! Counter mode needs one rule: a key never closes two different contents under one number. A save that
//! starts again therefore takes a new key. Only [`Save::new`] makes a key for a save, and [`Save::finish`]
//! ends the save.
//!
//! A copy starts with a head. Its first bytes are readable: the lengths and the closed key. The closed list
//! follows with everything that its owner wants to know about the copy. The blocks stand behind the head.

use aes::Aes256;
use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use alloc::sync::Arc;
use alloc::vec::Vec;
use ctr::cipher::{InnerIvInit, StreamCipher, StreamCipherSeek};
use cranos_boot_info::board_key::wipe;

use crate::win_snapshot::{BinReader, BinWriter, WinStoreCipher, WinStoreKeyHeader, win_block_nonce};

type Stream<'a> = ctr::Ctr32BE<&'a Aes256>;

const TAG: usize = 16;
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

    /// Moves the secret bytes out for warm kernel handoff and overwrites `self`.
    pub fn take_raw(&mut self) -> [u8; 32] {
        let bytes = self.0;
        wipe(&mut self.0);
        bytes
    }

    pub fn random(random: Random) -> Result<Self, &'static str> {
        let mut key = Self([0; 32]);
        random(&mut key.0).map(|()| key)
    }

    /// Only for a key that lies on the disk without a password.
    pub(crate) fn bytes(&self) -> &[u8; 32] {
        &self.0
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
    /// A random number. It says nothing about the key, so everybody may read it.
    pub id: [u8; 16],
    pub key: Key,
}

impl MainKey {
    pub fn random(random: Random) -> Result<Self, &'static str> {
        let mut id = [0; 16];
        random(&mut id)?;
        Key::random(random).map(|key| Self { id, key })
    }
}

/// The key of the blocks and of the list of one copy.
pub struct SaveKey {
    key: Key,
    blocks: Aes256,
}

impl SaveKey {
    fn with(key: Key) -> Self {
        let blocks = Aes256::new((&key.0).into());
        Self { key, blocks }
    }

    /// The key of a copy on the disk. `None`: another main key closed it.
    fn open(main: &MainKey, header: &WinStoreKeyHeader) -> Option<Self> {
        if !header.is_encrypted() || header.key_id != main.id {
            return None;
        }
        main.key.unwrap(&header.wrapped_key, &header.wrap_nonce, &[KEY_LABEL, &main.id]).map(Self::with)
    }

    /// Closes the list of the blocks. `head` stays readable, and nobody can change it.
    fn seal_list(&self, head: &[u8], list: &mut Vec<u8>) -> [u8; TAG] {
        let cipher = Aes256Gcm::new((&self.key.0).into());
        let nonce = win_block_nonce(LIST, 0);
        let tag = cipher.encrypt_in_place_detached(Nonce::from_slice(&nonce), head, list);
        tag.expect("a list is shorter than the limit of the cipher").into()
    }

    /// Opens the list. Returns false when somebody changed it, its head or its tag.
    fn open_list(&self, head: &[u8], list: &mut [u8], tag: &[u8; TAG]) -> bool {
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

/// One save. It has a key of its own.
pub struct Save {
    key: Arc<SaveKey>,
    header: WinStoreKeyHeader,
}

/// A block on the disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub len: u32,
    /// The hash of the encrypted bytes.
    pub sha256: [u8; 32],
}

/// A copy from the disk after the check of its head.
pub struct Sealed {
    pub key: Arc<SaveKey>,
    pub about: Vec<u8>,
    pub blocks: Vec<Block>,
    /// The place of each block behind the start of the copy.
    pub places: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrong {
    /// Another key closed the copy. Nobody can open it here.
    Key,
    Data,
}

const MAGIC: &[u8; 8] = b"CRANSEAL";
/// The mark, the length of the head and the length of the list.
const LENGTHS: usize = 8 + 4 + 4;
const KEY_HEADER: usize = 1 + 16 + 32 + 12 + 48;
const LIST_AT: usize = LENGTHS + KEY_HEADER + TAG;
/// The head and each block start here or at a multiple of it.
const ALIGN: usize = 4096;
/// The start of a head with its length.
pub const PREFIX: usize = ALIGN;
pub const MAX_HEAD: usize = 32 << 20;
const MAX_BLOCKS: usize = 1 << 16;
/// The length of the block and its hash.
const ROW: usize = 4 + 32;

/// Returns the length of the head, the place of each block and the length of the copy.
pub fn places(about: usize, blocks: impl ExactSizeIterator<Item = u32>) -> (usize, Vec<u64>, u64) {
    let head = (LIST_AT + 8 + about + blocks.len() * ROW).next_multiple_of(ALIGN);
    let mut at = head as u64;
    let mut places = Vec::with_capacity(blocks.len());
    for len in blocks {
        places.push(at);
        at += u64::from(len).next_multiple_of(ALIGN as u64);
    }
    (head, places, at)
}

/// Reads the length of the whole head from its start.
pub fn head_len(start: &[u8]) -> Option<usize> {
    let len = start.strip_prefix(MAGIC)?.first_chunk()?;
    Some(u32::from_le_bytes(*len) as usize).filter(|len| (PREFIX..=MAX_HEAD).contains(len) && len.is_multiple_of(ALIGN))
}

/// Reads the number of the main key from the start of a copy. `None`: this is no encrypted copy.
pub fn key_id(start: &[u8]) -> Option<[u8; 16]> {
    head_len(start)?;
    let header = WinStoreKeyHeader::read_from(&mut BinReader::new(start.get(LENGTHS..)?)).ok()?;
    header.is_encrypted().then_some(header.key_id)
}

impl Save {
    /// A save that starts again calls this again.
    pub fn new(main: &MainKey, random: Random) -> Result<Self, &'static str> {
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
        Ok(Self { key: Arc::new(SaveKey::with(key)), header })
    }

    /// The key for the blocks. The save gives each number to one block.
    pub fn key(&self) -> &Arc<SaveKey> {
        &self.key
    }

    /// Makes the head of the copy. `name`: the copy opens only under this name.
    pub fn finish(self, name: &str, about: &[u8], blocks: &[Block]) -> Result<Vec<u8>, &'static str> {
        let (len, ..) = places(about.len(), blocks.iter().map(|block| block.len));
        if len > MAX_HEAD || blocks.len() > MAX_BLOCKS {
            return Err("the head of the copy is too long");
        }
        let mut list = BinWriter::with_capacity(8 + about.len() + blocks.len() * ROW + TAG);
        list.put_bytes(about);
        list.put_u32(blocks.len() as u32);
        for block in blocks {
            list.put_u32(block.len);
            list.put_raw(&block.sha256);
        }
        let mut list = list.into_vec();
        let mut out = BinWriter::with_capacity(len);
        out.put_raw(MAGIC);
        out.put_u32(len as u32);
        out.put_u32(list.len() as u32);
        self.header.write_to(&mut out);
        let mut out = out.into_vec();
        let tag = self.key.seal_list(&[&out, name.as_bytes()].concat(), &mut list);
        out.extend_from_slice(&tag);
        out.append(&mut list);
        out.resize(len, 0);
        Ok(out)
    }
}

impl Sealed {
    /// Opens the head of a copy.
    pub fn open(name: &str, main: &MainKey, head: &[u8]) -> Result<Self, Wrong> {
        if head_len(head) != Some(head.len()) {
            return Err(Wrong::Data);
        }
        let mut reader = BinReader::new(&head[LENGTHS - 4..]);
        let list_len = reader.take_u32().map_err(|_| Wrong::Data)? as usize;
        let header = WinStoreKeyHeader::read_from(&mut reader).map_err(|_| Wrong::Data)?;
        let tag = reader.take_array().map_err(|_| Wrong::Data)?;
        let mut list = reader.take_slice(list_len).map_err(|_| Wrong::Data)?.to_vec();
        let key = SaveKey::open(main, &header).ok_or(Wrong::Key)?;
        if !key.open_list(&[&head[..LIST_AT - TAG], name.as_bytes()].concat(), &mut list, &tag) {
            return Err(Wrong::Data);
        }
        let (about, blocks) = read_list(&list).map_err(|_| Wrong::Data)?;
        let (len, places, _) = places(about.len(), blocks.iter().map(|block| block.len));
        if len != head.len() {
            return Err(Wrong::Data);
        }
        Ok(Self { key: Arc::new(key), about, blocks, places })
    }
}

fn read_list(list: &[u8]) -> Result<(Vec<u8>, Vec<Block>), &'static str> {
    let mut reader = BinReader::new(list);
    let about = reader.take_bytes(MAX_HEAD)?;
    let count = reader.take_u32()? as usize;
    if count > MAX_BLOCKS {
        return Err("too many blocks");
    }
    let mut blocks = Vec::with_capacity(count);
    for _ in 0..count {
        blocks.push(Block { len: reader.take_u32()?, sha256: reader.take_array()? });
    }
    reader.finish()?;
    Ok((about, blocks))
}
