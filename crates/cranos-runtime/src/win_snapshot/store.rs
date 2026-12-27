#![forbid(unsafe_code)]

//! Atomic dual-bank ping-pong persistent store for `CRANWIN1` Windows base snapshots.
//!
//! Layout on a dedicated extent-mapped NVMe file (`vol0:/cranos/win_snapshots.img`) or host-test
//! block device:
//! - Offset `0..4096`: Index Bank A (`CRANWIDX`, SHA-256 verified, cleartext carrying
//!   [`WinStoreKeyHeader`])
//! - Offset `4096..8192`: Index Bank B (`CRANWIDX`, SHA-256 verified, cleartext)
//! - Offset `2 MiB..`: two disjoint ping-pong payload halves (`half_bytes = align_down((cap - 2 MiB) / 2, 4 KiB)`)
//!   carrying `CRANWDSK` header + encoded manifest + RAM chunks + FB chunks + frozen CoW pages.
//!   Writing a replacement snapshot ALWAYS writes into the inactive half while the active half and
//!   active index bank remain completely untouched until durable flush + index commit. Cancelling
//!   or failing a write at any point leaves the previous valid base snapshot intact.
//!
//! Point-110 encryption contract (implemented in `sealed.rs`, no cipher code here):
//! - `WinStoreKeyHeader` carries the exact 109-byte envelope (`cipher`, `key_id`, 32 zero
//!   `reserved` bytes, 12-byte `wrap_nonce`, 48-byte `wrapped_key`).
//! - Per-block nonces are never stored; they are formatted as big-endian `(kind: u32, index: u64)`
//!   via [`win_block_nonce`] using `WIN_NONCE_KIND_*` (`1` = manifest index `0`, `2` = RAM,
//!   `3` = framebuffer, `4` = CoW disk layer).
//! - Each save (including retries after cancel or error) MUST generate a fresh per-snapshot DEK so
//!   `(key, kind, index)` never encrypts two distinct blocks.
//! - The open-store [`WinSnapshotStore`] methods below strictly refuse
//!   [`crate::win_snapshot::TemplateOrigin::OwnerPersonalWindows`] and any encrypted slot with
//!   [`WinSnapshotError::EncryptionRequired`]; personal signed-in Windows snapshots stay RAM-only
//!   without a password and go to disk exclusively through `sealed.rs`.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use super::bin::{BinReader, BinWriter};
use super::manifest::{
    MAX_WIN_COW_PAGES, MAX_WIN_MANIFEST_BYTES, WIN_DISK_SNAPSHOT_MAGIC, WIN_STORE_DATA_OFFSET,
    WIN_STORE_INDEX_BYTES, WIN_STORE_INDEX_MAGIC, WinCloneAllocator, WinCloneIdentity,
    WinCowPageDesc, WinSnapshotError, WinSnapshotManifest, WinSourceFingerprint, decode_manifest,
    encode_manifest, sha256_bytes,
};
use crate::virtual_nvme::{COW_PAGE_BYTES, CowOverlay, CowRun, FrozenCowLayer};

static ZERO_COW_PAGE: [u8; COW_PAGE_BYTES] = [0u8; COW_PAGE_BYTES];

struct FixedWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> FixedWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn put_u8(&mut self, v: u8) {
        self.buf[self.pos] = v;
        self.pos += 1;
    }

    fn put_u32(&mut self, v: u32) {
        self.put_raw(&v.to_le_bytes());
    }

    fn put_u64(&mut self, v: u64) {
        self.put_raw(&v.to_le_bytes());
    }

    fn put_raw(&mut self, src: &[u8]) {
        self.buf[self.pos..self.pos + src.len()].copy_from_slice(src);
        self.pos += src.len();
    }
}

fn sha256_reset(hasher: &mut Sha256, bytes: &[u8]) -> [u8; 32] {
    hasher.update(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize_reset());
    out
}

const BANK_A_OFFSET: u64 = 0;
const BANK_B_OFFSET: u64 = WIN_STORE_INDEX_BYTES as u64;
const DISK_HEADER_ALIGN: u64 = 4096;
const WIN_STORE_INDEX_VERSION: u32 = 1;
const KEY_HEADER_BYTES: usize = 1 + 16 + 32 + 12 + 48; // 109 bytes

/// Fixed byte length of the `CRANWDSK` prefix preceding the encoded manifest (`165` bytes).
pub const WIN_DISK_HEADER_BYTES: usize = 56 + KEY_HEADER_BYTES;

/// Point-110 AEAD block-nonce kind for the encrypted `CRANWIN1` manifest (index `0`).
pub const WIN_NONCE_KIND_MANIFEST: u32 = 1;
/// Point-110 AEAD block-nonce kind for guest RAM chunks (index = position in `manifest.ram_chunks`).
pub const WIN_NONCE_KIND_RAM: u32 = 2;
/// Point-110 AEAD block-nonce kind for framebuffer chunks (index = position in `manifest.fb_chunks`).
pub const WIN_NONCE_KIND_FB: u32 = 3;
/// Point-110 AEAD block-nonce kind for frozen CoW disk pages (index = position in `manifest.cow_pages`).
pub const WIN_NONCE_KIND_COW: u32 = 4;

/// Formats the 12-byte big-endian per-block AEAD nonce (`kind: u32 || index: u64`) shared by
/// `CRANWDSK` and point-110 `sealed.rs` encryption.
pub fn win_block_nonce(kind: u32, index: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[..4].copy_from_slice(&kind.to_be_bytes());
    nonce[4..12].copy_from_slice(&index.to_be_bytes());
    nonce
}

/// Cryptographic protection scheme for a persisted Windows base-snapshot slot (point 110).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WinStoreCipher {
    /// Unencrypted payload (permitted only for [`crate::win_snapshot::TemplateOrigin::CleanManagedImage`]).
    #[default]
    None = 0,
    /// Authenticated encryption at rest (`sealed.rs`): per-snapshot 32-byte random DEK + 16-byte
    /// GCM tag wrapped under the main key named by `key_id` (`EFI/cranos/STORE.KEY`).
    Aes256GcmKeyWrap = 1,
}

impl WinStoreCipher {
    fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Aes256GcmKeyWrap),
            _ => Err("unknown Windows snapshot store cipher"),
        }
    }
}

/// 109-byte key-wrap header carried in BOTH `CRANWIDX` (`WinStoreSlot`) and `CRANWDSK` headers so
/// point-110 encryption (`sealed.rs`) plugs into v1 storage without any format migration.
///
/// Never holds plaintext key material: `wrapped_key` holds the encrypted per-snapshot DEK (32
/// bytes + 16-byte GCM tag) sealed by the main key in `EFI/cranos/STORE.KEY` under `wrap_nonce`
/// with AAD = header magic + `key_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinStoreKeyHeader {
    pub cipher: WinStoreCipher,
    /// Identifier of the main key in `EFI/cranos/STORE.KEY`.
    pub key_id: [u8; 16],
    /// Reserved bytes; MUST be all-zero in v1 (salt/KDF rounds live only in `STORE.KEY`).
    pub reserved: [u8; 32],
    /// 12-byte GCM nonce used to wrap `wrapped_key` under the main key.
    pub wrap_nonce: [u8; 12],
    /// Wrapped per-snapshot data encryption key (32-byte random DEK + 16-byte GCM tag).
    pub wrapped_key: [u8; 48],
}

impl Default for WinStoreKeyHeader {
    fn default() -> Self {
        Self::plaintext()
    }
}

impl WinStoreKeyHeader {
    /// Unencrypted key header (valid only for clean non-personal managed images).
    pub const fn plaintext() -> Self {
        Self {
            cipher: WinStoreCipher::None,
            key_id: [0; 16],
            reserved: [0; 32],
            wrap_nonce: [0; 12],
            wrapped_key: [0; 48],
        }
    }

    /// Returns `true` when this header configures authenticated encryption at rest with a non-empty
    /// wrapped DEK.
    pub fn is_encrypted(&self) -> bool {
        self.cipher != WinStoreCipher::None && self.wrapped_key != [0u8; 48]
    }

    /// Validates wire-level invariants (`reserved` always all-zero; plaintext fields zeroed;
    /// encrypted `wrapped_key` non-zero).
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.reserved != [0u8; 32] {
            return Err("non-zero reserved bytes in Windows store key header");
        }
        match self.cipher {
            WinStoreCipher::None => {
                if self.key_id != [0; 16]
                    || self.wrap_nonce != [0; 12]
                    || self.wrapped_key != [0; 48]
                {
                    return Err("plaintext Windows store header must have zeroed crypto fields");
                }
                Ok(())
            }
            WinStoreCipher::Aes256GcmKeyWrap => {
                if self.wrapped_key == [0u8; 48] {
                    return Err("encrypted Windows store header missing wrapped key");
                }
                Ok(())
            }
        }
    }

    pub(crate) fn write_to_slice(&self, dst: &mut [u8; KEY_HEADER_BYTES]) {
        let mut w = FixedWriter::new(dst);
        w.put_u8(self.cipher as u8);
        w.put_raw(&self.key_id);
        w.put_raw(&self.reserved);
        w.put_raw(&self.wrap_nonce);
        w.put_raw(&self.wrapped_key);
    }

    pub(crate) fn write_to(&self, w: &mut BinWriter) {
        let mut buf = [0u8; KEY_HEADER_BYTES];
        self.write_to_slice(&mut buf);
        w.put_raw(&buf);
    }

    pub(crate) fn read_from(r: &mut BinReader<'_>) -> Result<Self, &'static str> {
        let hdr = Self {
            cipher: WinStoreCipher::from_u8(r.take_u8()?)?,
            key_id: r.take_array::<16>()?,
            reserved: r.take_array::<32>()?,
            wrap_nonce: r.take_array::<12>()?,
            wrapped_key: r.take_array::<48>()?,
        };
        hdr.validate()?;
        Ok(hdr)
    }
}

/// Abstract 4 KiB-aligned raw block store backing a persistent Windows base snapshot volume.
///
/// Every `read_at` and `write_at` issued by [`WinSnapshotStore`] uses a 4 KiB-aligned offset and
/// 4 KiB-aligned slice length. Block devices see only raw stored bytes (ciphertext in an encrypted
/// point-110 store) and hold no keys; whole-block decryption runs above this layer on free cores.
pub trait WinSnapshotBlockDevice {
    fn capacity_bytes(&self) -> u64;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str>;
    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), &'static str>;
    fn flush(&mut self) -> Result<(), &'static str>;
}

/// Active payload region recorded inside a `CRANWIDX` index bank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinStoreSlot {
    /// Ping-pong half (`0` or `1`).
    pub half: u8,
    /// Byte offset where the `CRANWDSK` header begins.
    pub offset: u64,
    /// Total byte length of header + RAM chunks + FB chunks + CoW pages.
    pub byte_len: u64,
    /// SHA-256 of the encoded `CRANWIN1` manifest in an open store, or the 16-byte GCM tag in
    /// `[0..16]` followed by 16 zero bytes when encrypted (`sealed.rs`).
    pub manifest_sha256: [u8; 32],
    /// 109-byte key-wrap header governing payload blocks in this slot (point 110).
    pub key_header: WinStoreKeyHeader,
}

/// Parsed 165-byte `CRANWDSK` prefix preceding the encoded (or encrypted) `CRANWIN1` manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinDiskHeader {
    pub version: u32,
    pub manifest_len: u32,
    /// SHA-256 of the encoded manifest in an open store, or 16-byte GCM tag + 16 zero bytes when
    /// encrypted.
    pub manifest_sha256: [u8; 32],
    pub total_len: u64,
    pub key_header: WinStoreKeyHeader,
}

/// Encodes a [`WinDiskHeader`] into its exact 165-byte `CRANWDSK` prefix.
pub fn encode_disk_header(
    hdr: &WinDiskHeader,
) -> Result<[u8; WIN_DISK_HEADER_BYTES], WinSnapshotError> {
    if hdr.version != WIN_STORE_INDEX_VERSION {
        return Err(WinSnapshotError::Codec("unsupported CRANWDSK version"));
    }
    hdr.key_header.validate().map_err(WinSnapshotError::Codec)?;
    let mut out = [0u8; WIN_DISK_HEADER_BYTES];
    let mut w = FixedWriter::new(&mut out);
    w.put_raw(WIN_DISK_SNAPSHOT_MAGIC);
    w.put_u32(hdr.version);
    w.put_u32(hdr.manifest_len);
    w.put_raw(&hdr.manifest_sha256);
    w.put_u64(hdr.total_len);
    let mut key_buf = [0u8; KEY_HEADER_BYTES];
    hdr.key_header.write_to_slice(&mut key_buf);
    w.put_raw(&key_buf);
    Ok(out)
}

/// Decodes and validates a 165-byte `CRANWDSK` prefix.
pub fn decode_disk_header(bytes: &[u8]) -> Result<WinDiskHeader, WinSnapshotError> {
    if bytes.len() < WIN_DISK_HEADER_BYTES {
        return Err(WinSnapshotError::Codec("truncated CRANWDSK header"));
    }
    let mut pr = BinReader::new(&bytes[..WIN_DISK_HEADER_BYTES]);
    let magic = pr.take_array::<8>().map_err(WinSnapshotError::Codec)?;
    if &magic != WIN_DISK_SNAPSHOT_MAGIC {
        return Err(WinSnapshotError::Codec("invalid CRANWDSK header magic"));
    }
    let version = pr.take_u32().map_err(WinSnapshotError::Codec)?;
    if version != WIN_STORE_INDEX_VERSION {
        return Err(WinSnapshotError::Codec("unsupported CRANWDSK version"));
    }
    let manifest_len = pr.take_u32().map_err(WinSnapshotError::Codec)?;
    let manifest_sha256 = pr.take_array::<32>().map_err(WinSnapshotError::Codec)?;
    let total_len = pr.take_u64().map_err(WinSnapshotError::Codec)?;
    let key_header = WinStoreKeyHeader::read_from(&mut pr).map_err(WinSnapshotError::Codec)?;
    pr.finish().map_err(WinSnapshotError::Codec)?;
    Ok(WinDiskHeader {
        version,
        manifest_len,
        manifest_sha256,
        total_len,
        key_header,
    })
}

/// One 4 KiB SHA-256-verified atomic index bank (`CRANWIDX`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinStoreIndex {
    pub generation: u64,
    pub active: Option<WinStoreSlot>,
}

/// Encodes a [`WinStoreIndex`] into a 4 KiB bank with trailing SHA-256 digest.
pub fn encode_store_index(idx: &WinStoreIndex) -> [u8; WIN_STORE_INDEX_BYTES] {
    let mut bank = [0u8; WIN_STORE_INDEX_BYTES];
    let mut key_buf = [0u8; KEY_HEADER_BYTES];
    {
        let mut w = FixedWriter::new(&mut bank[..WIN_STORE_INDEX_BYTES - 32]);
        w.put_raw(WIN_STORE_INDEX_MAGIC);
        w.put_u32(WIN_STORE_INDEX_VERSION);
        w.put_u64(idx.generation);
        match idx.active {
            None => {
                w.put_u8(0);
                w.put_u8(0);
                w.put_u64(0);
                w.put_u64(0);
                w.put_raw(&[0u8; 32]);
                WinStoreKeyHeader::plaintext().write_to_slice(&mut key_buf);
            }
            Some(slot) => {
                w.put_u8(1);
                w.put_u8(slot.half);
                w.put_u64(slot.offset);
                w.put_u64(slot.byte_len);
                w.put_raw(&slot.manifest_sha256);
                slot.key_header.write_to_slice(&mut key_buf);
            }
        }
        w.put_raw(&key_buf);
    }
    let digest = sha256_bytes(&bank[..WIN_STORE_INDEX_BYTES - 32]);
    bank[WIN_STORE_INDEX_BYTES - 32..].copy_from_slice(&digest);
    bank
}

/// Decodes and SHA-256-verifies a 4 KiB `CRANWIDX` index bank.
pub fn decode_store_index(
    bank: &[u8; WIN_STORE_INDEX_BYTES],
) -> Result<WinStoreIndex, WinSnapshotError> {
    let expected = sha256_bytes(&bank[..WIN_STORE_INDEX_BYTES - 32]);
    if bank[WIN_STORE_INDEX_BYTES - 32..] != expected {
        return Err(WinSnapshotError::ChecksumMismatch("index bank"));
    }
    let mut r = BinReader::new(&bank[..WIN_STORE_INDEX_BYTES - 32]);
    let magic = r.take_array::<8>().map_err(WinSnapshotError::Codec)?;
    if &magic != WIN_STORE_INDEX_MAGIC {
        return Err(WinSnapshotError::Codec("invalid CRANWIDX magic"));
    }
    let ver = r.take_u32().map_err(WinSnapshotError::Codec)?;
    if ver != WIN_STORE_INDEX_VERSION {
        return Err(WinSnapshotError::Codec("unsupported CRANWIDX version"));
    }
    let generation = r.take_u64().map_err(WinSnapshotError::Codec)?;
    let present = r.take_u8().map_err(WinSnapshotError::Codec)?;
    let half = r.take_u8().map_err(WinSnapshotError::Codec)?;
    let offset = r.take_u64().map_err(WinSnapshotError::Codec)?;
    let byte_len = r.take_u64().map_err(WinSnapshotError::Codec)?;
    let manifest_sha256 = r.take_array::<32>().map_err(WinSnapshotError::Codec)?;
    let key_header = WinStoreKeyHeader::read_from(&mut r).map_err(WinSnapshotError::Codec)?;
    let active = match present {
        0 => None,
        1 => {
            if half > 1 {
                return Err(WinSnapshotError::Codec("invalid ping-pong half"));
            }
            Some(WinStoreSlot {
                half,
                offset,
                byte_len,
                manifest_sha256,
                key_header,
            })
        }
        _ => return Err(WinSnapshotError::Codec("invalid active flag in CRANWIDX")),
    };
    Ok(WinStoreIndex { generation, active })
}

/// Picks the newest valid `CRANWIDX` bank out of Bank A and Bank B.
pub fn newest_store_index(
    bank_a: &[u8; WIN_STORE_INDEX_BYTES],
    bank_b: &[u8; WIN_STORE_INDEX_BYTES],
) -> Option<(u8, WinStoreIndex)> {
    match (
        decode_store_index(bank_a).ok(),
        decode_store_index(bank_b).ok(),
    ) {
        (Some(a), Some(b)) => {
            if b.generation > a.generation {
                Some((1, b))
            } else {
                Some((0, a))
            }
        }
        (Some(a), None) => Some((0, a)),
        (None, Some(b)) => Some((1, b)),
        (None, None) => None,
    }
}

/// Complete in-memory payload ready to be written into a [`WinSnapshotStore`].
///
/// Shares frozen CoW layers zero-copy via `Arc<FrozenCowLayer>` (no giant flat page-vector copy).
#[derive(Clone, Debug)]
pub struct WinSnapshotPayload {
    pub manifest: WinSnapshotManifest,
    /// Raw bytes for each entry in `manifest.ram_chunks` (same order and length).
    pub ram_chunks: Vec<Vec<u8>>,
    /// Raw bytes for each entry in `manifest.fb_chunks` (same order and length).
    pub fb_chunks: Vec<Vec<u8>>,
    /// Immutable slab-backed frozen base boot CoW layers keyed by NVMe NSID (`1`-based).
    pub base_cow_layers: BTreeMap<u32, Arc<FrozenCowLayer>>,
}

impl WinSnapshotPayload {
    /// Populates SHA-256 digests on every RAM chunk, FB chunk, and frozen CoW page in
    /// `self.manifest`, deriving deterministic `(nsid, page_idx)` descriptors directly from
    /// `self.base_cow_layers`.
    pub fn seal_digests(&mut self) -> Result<(), WinSnapshotError> {
        if self.ram_chunks.len() != self.manifest.ram_chunks.len() {
            return Err(WinSnapshotError::Codec("ram_chunks count mismatch"));
        }
        if self.fb_chunks.len() != self.manifest.fb_chunks.len() {
            return Err(WinSnapshotError::Codec("fb_chunks count mismatch"));
        }
        let mut hasher = Sha256::new();
        for (desc, raw) in self.manifest.ram_chunks.iter_mut().zip(&self.ram_chunks) {
            if raw.len() != desc.byte_len as usize {
                return Err(WinSnapshotError::Codec("ram chunk byte_len mismatch"));
            }
            desc.sha256 = sha256_reset(&mut hasher, raw);
        }
        for (desc, raw) in self.manifest.fb_chunks.iter_mut().zip(&self.fb_chunks) {
            if raw.len() != desc.byte_len as usize {
                return Err(WinSnapshotError::Codec("fb chunk byte_len mismatch"));
            }
            desc.sha256 = sha256_reset(&mut hasher, raw);
        }

        let mut total_cow = 0usize;
        for (&nsid, layer) in &self.base_cow_layers {
            if nsid == 0 {
                return Err(WinSnapshotError::Codec("invalid NVMe NSID 0 in CoW layer"));
            }
            total_cow = total_cow.saturating_add(layer.page_count());
        }
        if total_cow > MAX_WIN_COW_PAGES {
            return Err(WinSnapshotError::Codec("too many frozen Windows CoW pages"));
        }
        self.manifest.cow_pages.clear();
        self.manifest.cow_pages.reserve(total_cow);
        for (&nsid, layer) in &self.base_cow_layers {
            for (page_idx, page) in layer.pages() {
                self.manifest.cow_pages.push(WinCowPageDesc {
                    nsid,
                    page_idx,
                    sha256: sha256_reset(&mut hasher, page),
                });
            }
        }
        Ok(())
    }
}

/// Verified Windows base snapshot restored from a [`WinSnapshotBlockDevice`] along with a fresh
/// unique clone identity.
///
/// Intentionally not `Clone` so callers cannot accidentally deep-copy multi-GiB RAM/FB vectors;
/// bare-metal kernel W1b decodes once into shared immutable 2 MiB NPT CoW frames (via
/// `ChunkReader` + `decode_manifest`) and calls [`WinCloneAllocator::allocate`] per launch.
#[derive(Debug)]
pub struct RestoredWinBase {
    pub manifest: WinSnapshotManifest,
    pub ram_chunks: Vec<(u32, u64, Vec<u8>)>,
    pub fb_chunks: Vec<(u32, u64, Vec<u8>)>,
    /// Immutable slab-backed frozen base boot CoW layers keyed by NVMe NSID (`1`-based).
    pub base_cow_layers: BTreeMap<u32, Arc<FrozenCowLayer>>,
    pub identity: WinCloneIdentity,
    /// Key header authenticated on the restored slot.
    pub key_header: WinStoreKeyHeader,
}

fn align_up(val: u64, align: u64) -> u64 {
    val.div_ceil(align) * align
}

fn align_down(val: u64, align: u64) -> u64 {
    (val / align) * align
}

fn half_geometry(capacity: u64) -> Result<(u64, u64, u64), WinSnapshotError> {
    if capacity <= WIN_STORE_DATA_OFFSET {
        return Err(WinSnapshotError::InsufficientStoreSpace);
    }
    let usable = capacity - WIN_STORE_DATA_OFFSET;
    let half_bytes = align_down(usable / 2, DISK_HEADER_ALIGN);
    if half_bytes < DISK_HEADER_ALIGN * 4 {
        return Err(WinSnapshotError::InsufficientStoreSpace);
    }
    let half0 = WIN_STORE_DATA_OFFSET;
    let half1 = WIN_STORE_DATA_OFFSET + half_bytes;
    Ok((half0, half1, half_bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteStep {
    Header,
    RamChunk(usize),
    FbChunk(usize),
    CowPage(usize),
    Commit,
    Done,
    Cancelled,
    Failed,
}

struct CowLayerStream {
    layer: Arc<FrozenCowLayer>,
    runs: Vec<CowRun>,
    places: Vec<u32>,
    run_idx: usize,
    run_page: u32,
    place_idx: usize,
}

impl CowLayerStream {
    fn new(layer: Arc<FrozenCowLayer>) -> Self {
        let places = layer.places();
        let runs = if places.len() == layer.page_count() {
            Vec::new()
        } else {
            layer.runs()
        };
        Self {
            layer,
            runs,
            places,
            run_idx: 0,
            run_page: 0,
            place_idx: 0,
        }
    }

    fn peek_page(&self) -> Option<&[u8; COW_PAGE_BYTES]> {
        if self.runs.is_empty() {
            let place = *self.places.get(self.place_idx)?;
            return Some(self.layer.page_at(place));
        }
        let run = self.runs.get(self.run_idx)?;
        if run.dropped {
            Some(&ZERO_COW_PAGE)
        } else {
            let place = *self.places.get(self.place_idx)?;
            Some(self.layer.page_at(place))
        }
    }

    fn advance(&mut self) -> bool {
        if self.runs.is_empty() {
            self.place_idx += 1;
            return self.place_idx < self.places.len();
        }
        let Some(run) = self.runs.get(self.run_idx) else {
            return false;
        };
        if !run.dropped {
            self.place_idx += 1;
        }
        self.run_page += 1;
        if self.run_page >= run.pages {
            self.run_idx += 1;
            self.run_page = 0;
        }
        self.run_idx < self.runs.len()
    }
}

/// Cooperative, cancellable streaming write job targeting the inactive ping-pong store half.
pub struct WinStoreWriteJob {
    target_half: u8,
    base_offset: u64,
    next_offset: u64,
    total_len: u64,
    manifest_bytes: Vec<u8>,
    manifest_sha256: [u8; 32],
    key_header: WinStoreKeyHeader,
    ram_chunks: Vec<Vec<u8>>,
    fb_chunks: Vec<Vec<u8>>,
    cow_layers: Vec<CowLayerStream>,
    cow_layer_idx: usize,
    next_generation: u64,
    target_bank: u8,
    step: WriteStep,
}

impl WinStoreWriteJob {
    /// Returns `true` when all chunks and the atomic index bank have been flushed cleanly.
    pub const fn is_done(&self) -> bool {
        matches!(self.step, WriteStep::Done)
    }

    /// Cancels this write before index commit. The previously active ping-pong half and index bank
    /// remain completely untouched.
    pub fn cancel(&mut self) {
        if !matches!(self.step, WriteStep::Done | WriteStep::Failed) {
            self.step = WriteStep::Cancelled;
        }
    }

    fn write_or_fail<D: WinSnapshotBlockDevice>(
        &mut self,
        dev: &mut D,
        offset: u64,
        src: &[u8],
    ) -> Result<(), WinSnapshotError> {
        dev.write_at(offset, src).map_err(|e| {
            self.step = WriteStep::Failed;
            WinSnapshotError::BlockIo(e)
        })
    }

    fn flush_or_fail<D: WinSnapshotBlockDevice>(
        &mut self,
        dev: &mut D,
    ) -> Result<(), WinSnapshotError> {
        dev.flush().map_err(|e| {
            self.step = WriteStep::Failed;
            WinSnapshotError::BlockIo(e)
        })
    }

    /// Advances the streaming write by one unit (header, one RAM chunk, one FB chunk, one CoW
    /// page, or final flush + atomic index bank commit). Returns `Ok(true)` once committed.
    pub fn step<D: WinSnapshotBlockDevice>(
        &mut self,
        dev: &mut D,
    ) -> Result<bool, WinSnapshotError> {
        match self.step {
            WriteStep::Done => Ok(true),
            WriteStep::Cancelled => Err(WinSnapshotError::Cancelled),
            WriteStep::Failed => Err(WinSnapshotError::BlockIo("write job previously failed")),
            WriteStep::Header => {
                let prefix = encode_disk_header(&WinDiskHeader {
                    version: WIN_STORE_INDEX_VERSION,
                    manifest_len: self.manifest_bytes.len() as u32,
                    manifest_sha256: self.manifest_sha256,
                    total_len: self.total_len,
                    key_header: self.key_header,
                })?;
                let unpadded = WIN_DISK_HEADER_BYTES + self.manifest_bytes.len();
                let padded_len = align_up(unpadded as u64, DISK_HEADER_ALIGN) as usize;
                let mut raw = Vec::with_capacity(padded_len);
                raw.extend_from_slice(&prefix);
                raw.extend_from_slice(&self.manifest_bytes);
                raw.resize(padded_len, 0);
                self.write_or_fail(dev, self.base_offset, &raw)?;
                self.manifest_bytes = Vec::new();
                self.next_offset = self.base_offset + padded_len as u64;
                self.step = if !self.ram_chunks.is_empty() {
                    WriteStep::RamChunk(0)
                } else if !self.fb_chunks.is_empty() {
                    WriteStep::FbChunk(0)
                } else if self.cow_layer_idx < self.cow_layers.len() {
                    WriteStep::CowPage(0)
                } else {
                    WriteStep::Commit
                };
                Ok(false)
            }
            WriteStep::RamChunk(i) => {
                let off = self.next_offset;
                let len = self.ram_chunks[i].len();
                dev.write_at(off, &self.ram_chunks[i]).map_err(|e| {
                    self.step = WriteStep::Failed;
                    WinSnapshotError::BlockIo(e)
                })?;
                self.next_offset += align_up(len as u64, DISK_HEADER_ALIGN);
                self.step = if i + 1 < self.ram_chunks.len() {
                    WriteStep::RamChunk(i + 1)
                } else if !self.fb_chunks.is_empty() {
                    WriteStep::FbChunk(0)
                } else if self.cow_layer_idx < self.cow_layers.len() {
                    WriteStep::CowPage(0)
                } else {
                    WriteStep::Commit
                };
                Ok(false)
            }
            WriteStep::FbChunk(i) => {
                let off = self.next_offset;
                let len = self.fb_chunks[i].len();
                dev.write_at(off, &self.fb_chunks[i]).map_err(|e| {
                    self.step = WriteStep::Failed;
                    WinSnapshotError::BlockIo(e)
                })?;
                self.next_offset += align_up(len as u64, DISK_HEADER_ALIGN);
                self.step = if i + 1 < self.fb_chunks.len() {
                    WriteStep::FbChunk(i + 1)
                } else if self.cow_layer_idx < self.cow_layers.len() {
                    WriteStep::CowPage(0)
                } else {
                    WriteStep::Commit
                };
                Ok(false)
            }
            WriteStep::CowPage(i) => {
                let off = self.next_offset;
                let Some(page) = self
                    .cow_layers
                    .get(self.cow_layer_idx)
                    .and_then(CowLayerStream::peek_page)
                else {
                    self.step = WriteStep::Failed;
                    return Err(WinSnapshotError::Codec(
                        "missing frozen CoW page during write",
                    ));
                };
                if let Err(e) = dev.write_at(off, page) {
                    self.step = WriteStep::Failed;
                    return Err(WinSnapshotError::BlockIo(e));
                }
                if !self.cow_layers[self.cow_layer_idx].advance() {
                    self.cow_layer_idx += 1;
                }
                self.next_offset += COW_PAGE_BYTES as u64;
                self.step = if self.cow_layer_idx < self.cow_layers.len() {
                    WriteStep::CowPage(i + 1)
                } else {
                    WriteStep::Commit
                };
                Ok(false)
            }
            WriteStep::Commit => {
                // Flush payload to durable storage BEFORE updating the alternate index bank.
                self.flush_or_fail(dev)?;
                let idx = WinStoreIndex {
                    generation: self.next_generation,
                    active: Some(WinStoreSlot {
                        half: self.target_half,
                        offset: self.base_offset,
                        byte_len: self.total_len,
                        manifest_sha256: self.manifest_sha256,
                        key_header: self.key_header,
                    }),
                };
                let bank = encode_store_index(&idx);
                let bank_off = if self.target_bank == 0 {
                    BANK_A_OFFSET
                } else {
                    BANK_B_OFFSET
                };
                self.write_or_fail(dev, bank_off, &bank)?;
                self.flush_or_fail(dev)?;
                self.step = WriteStep::Done;
                Ok(true)
            }
        }
    }
}

/// High-level dual-bank atomic Windows base-snapshot store operating over any
/// [`WinSnapshotBlockDevice`] for unencrypted (`CleanManagedImage`) snapshots.
///
/// Encrypted `OwnerPersonalWindows` snapshots are rejected fail-closed here with
/// [`WinSnapshotError::EncryptionRequired`] and go through point-110 `sealed.rs`.
pub struct WinSnapshotStore;

impl WinSnapshotStore {
    /// Reads both `CRANWIDX` banks and returns `(active_bank_idx, newest_index)`.
    pub fn read_index<D: WinSnapshotBlockDevice>(
        dev: &D,
    ) -> Result<Option<(u8, WinStoreIndex)>, WinSnapshotError> {
        let mut a = [0u8; WIN_STORE_INDEX_BYTES];
        let mut b = [0u8; WIN_STORE_INDEX_BYTES];
        dev.read_at(BANK_A_OFFSET, &mut a)
            .map_err(WinSnapshotError::BlockIo)?;
        dev.read_at(BANK_B_OFFSET, &mut b)
            .map_err(WinSnapshotError::BlockIo)?;
        Ok(newest_store_index(&a, &b))
    }

    /// Starts a cancellable unencrypted streaming write of `payload` into the inactive ping-pong
    /// half. Fails closed with [`WinSnapshotError::EncryptionRequired`] for any snapshot whose
    /// provenance requires encryption at rest (`OwnerPersonalWindows`).
    pub fn begin_write<D: WinSnapshotBlockDevice>(
        dev: &D,
        mut payload: WinSnapshotPayload,
    ) -> Result<WinStoreWriteJob, WinSnapshotError> {
        if payload.manifest.source.origin.requires_encryption_at_rest() {
            return Err(WinSnapshotError::EncryptionRequired);
        }
        payload.seal_digests()?;
        let manifest_bytes = encode_manifest(&payload.manifest)?;
        if manifest_bytes.len() > MAX_WIN_MANIFEST_BYTES {
            return Err(WinSnapshotError::Codec("encoded manifest exceeds limit"));
        }
        let manifest_sha256 = sha256_bytes(&manifest_bytes);

        let header_padded = align_up(
            (WIN_DISK_HEADER_BYTES + manifest_bytes.len()) as u64,
            DISK_HEADER_ALIGN,
        );
        let mut total_len = header_padded;
        for c in &payload.ram_chunks {
            total_len = total_len
                .checked_add(align_up(c.len() as u64, DISK_HEADER_ALIGN))
                .ok_or(WinSnapshotError::InsufficientStoreSpace)?;
        }
        for c in &payload.fb_chunks {
            total_len = total_len
                .checked_add(align_up(c.len() as u64, DISK_HEADER_ALIGN))
                .ok_or(WinSnapshotError::InsufficientStoreSpace)?;
        }
        total_len = total_len
            .checked_add(
                (payload.manifest.cow_pages.len() as u64).saturating_mul(COW_PAGE_BYTES as u64),
            )
            .ok_or(WinSnapshotError::InsufficientStoreSpace)?;

        let (half0, half1, half_bytes) = half_geometry(dev.capacity_bytes())?;
        if total_len > half_bytes {
            return Err(WinSnapshotError::InsufficientStoreSpace);
        }

        let current = Self::read_index(dev)?;
        let (target_bank, target_half, next_generation) = match current {
            None => (0u8, 0u8, 1u64),
            Some((cur_bank, cur_idx)) => {
                let next_half = match cur_idx.active {
                    Some(slot) if slot.half == 0 => 1u8,
                    _ => 0u8,
                };
                (
                    1u8 - cur_bank,
                    next_half,
                    cur_idx.generation.saturating_add(1),
                )
            }
        };
        let base_offset = if target_half == 0 { half0 } else { half1 };

        let mut cow_layers = Vec::with_capacity(payload.base_cow_layers.len());
        for layer in payload.base_cow_layers.into_values() {
            if layer.page_count() > 0 {
                cow_layers.push(CowLayerStream::new(layer));
            }
        }

        Ok(WinStoreWriteJob {
            target_half,
            base_offset,
            next_offset: base_offset,
            total_len,
            manifest_bytes,
            manifest_sha256,
            key_header: WinStoreKeyHeader::plaintext(),
            ram_chunks: payload.ram_chunks,
            fb_chunks: payload.fb_chunks,
            cow_layers,
            cow_layer_idx: 0,
            next_generation,
            target_bank,
            step: WriteStep::Header,
        })
    }

    /// Writes `payload` to completion in one call.
    pub fn write_all<D: WinSnapshotBlockDevice>(
        dev: &mut D,
        payload: WinSnapshotPayload,
    ) -> Result<(), WinSnapshotError> {
        let mut job = Self::begin_write(dev, payload)?;
        while !job.step(dev)? {}
        Ok(())
    }

    /// Reads, verifies (unencrypted header check, source compatibility, provenance policy, and
    /// every SHA-256 digest), and prepares an isolated clone base with a fresh [`WinCloneIdentity`]
    /// from the active store slot, streaming frozen CoW pages directly into 1 MiB slabs.
    ///
    /// Fails closed with [`WinSnapshotError::EncryptionRequired`] if the slot is encrypted (must
    /// be restored via point-110 `sealed.rs`) or holds an unencrypted `OwnerPersonalWindows` image.
    pub fn restore_clone<D: WinSnapshotBlockDevice>(
        dev: &D,
        expected_source: &WinSourceFingerprint,
        require_shareable_template: bool,
        clone_alloc: &mut WinCloneAllocator,
    ) -> Result<RestoredWinBase, WinSnapshotError> {
        let Some((_, idx)) = Self::read_index(dev)? else {
            return Err(WinSnapshotError::NoValidSnapshot);
        };
        let Some(slot) = idx.active else {
            return Err(WinSnapshotError::NoValidSnapshot);
        };
        slot.key_header
            .validate()
            .map_err(WinSnapshotError::Codec)?;
        if slot.key_header.is_encrypted() {
            return Err(WinSnapshotError::EncryptionRequired);
        }

        let (half0, half1, half_bytes) = half_geometry(dev.capacity_bytes())?;
        let expected_base = if slot.half == 0 { half0 } else { half1 };
        if slot.offset != expected_base
            || slot.byte_len > half_bytes
            || slot.byte_len < DISK_HEADER_ALIGN
            || !slot.byte_len.is_multiple_of(DISK_HEADER_ALIGN)
        {
            return Err(WinSnapshotError::Codec("active slot bounds out of range"));
        }

        let mut first_block = [0u8; DISK_HEADER_ALIGN as usize];
        dev.read_at(slot.offset, &mut first_block)
            .map_err(WinSnapshotError::BlockIo)?;
        let hdr = decode_disk_header(&first_block)?;
        if hdr.manifest_sha256 != slot.manifest_sha256
            || hdr.total_len != slot.byte_len
            || hdr.key_header != slot.key_header
        {
            return Err(WinSnapshotError::ChecksumMismatch("disk header"));
        }
        let manifest_len = hdr.manifest_len as usize;
        if manifest_len == 0 || manifest_len > MAX_WIN_MANIFEST_BYTES {
            return Err(WinSnapshotError::Codec("manifest length out of bounds"));
        }
        let header_padded = align_up(
            (WIN_DISK_HEADER_BYTES + manifest_len) as u64,
            DISK_HEADER_ALIGN,
        );
        if header_padded > slot.byte_len {
            return Err(WinSnapshotError::Codec("manifest extends past slot"));
        }

        let mut header_extra = Vec::new();
        let manifest_bytes: &[u8] = if header_padded == DISK_HEADER_ALIGN {
            &first_block[WIN_DISK_HEADER_BYTES..WIN_DISK_HEADER_BYTES + manifest_len]
        } else {
            header_extra.resize(header_padded as usize, 0);
            header_extra[..DISK_HEADER_ALIGN as usize].copy_from_slice(&first_block);
            dev.read_at(
                slot.offset + DISK_HEADER_ALIGN,
                &mut header_extra[DISK_HEADER_ALIGN as usize..],
            )
            .map_err(WinSnapshotError::BlockIo)?;
            &header_extra[WIN_DISK_HEADER_BYTES..WIN_DISK_HEADER_BYTES + manifest_len]
        };
        let mut hasher = Sha256::new();
        if sha256_reset(&mut hasher, manifest_bytes) != slot.manifest_sha256 {
            return Err(WinSnapshotError::ChecksumMismatch("manifest"));
        }
        let manifest = decode_manifest(manifest_bytes)?;
        drop(header_extra);
        if manifest.source.origin.requires_encryption_at_rest() {
            return Err(WinSnapshotError::EncryptionRequired);
        }
        manifest
            .source
            .validate_for_restore(expected_source, require_shareable_template)?;

        let mut cursor = slot.offset + header_padded;
        let slot_end = slot.offset + slot.byte_len;

        let mut ram_chunks = Vec::with_capacity(manifest.ram_chunks.len());
        for desc in &manifest.ram_chunks {
            let aligned = align_up(u64::from(desc.byte_len), DISK_HEADER_ALIGN);
            if cursor.saturating_add(aligned) > slot_end {
                return Err(WinSnapshotError::Codec("RAM chunk extends past slot"));
            }
            let mut raw = vec![0u8; desc.byte_len as usize];
            dev.read_at(cursor, &mut raw)
                .map_err(WinSnapshotError::BlockIo)?;
            if sha256_reset(&mut hasher, &raw) != desc.sha256 {
                return Err(WinSnapshotError::ChecksumMismatch("RAM chunk"));
            }
            cursor += aligned;
            ram_chunks.push((desc.chunk_idx, desc.gpa, raw));
        }

        let mut fb_chunks = Vec::with_capacity(manifest.fb_chunks.len());
        for desc in &manifest.fb_chunks {
            let aligned = align_up(u64::from(desc.byte_len), DISK_HEADER_ALIGN);
            if cursor.saturating_add(aligned) > slot_end {
                return Err(WinSnapshotError::Codec("FB chunk extends past slot"));
            }
            let mut raw = vec![0u8; desc.byte_len as usize];
            dev.read_at(cursor, &mut raw)
                .map_err(WinSnapshotError::BlockIo)?;
            if sha256_reset(&mut hasher, &raw) != desc.sha256 {
                return Err(WinSnapshotError::ChecksumMismatch("framebuffer chunk"));
            }
            cursor += aligned;
            fb_chunks.push((desc.chunk_idx, desc.gpa, raw));
        }

        let mut by_nsid: Vec<(u32, CowOverlay)> = Vec::new();
        let mut page = [0u8; COW_PAGE_BYTES];
        for desc in &manifest.cow_pages {
            if cursor.saturating_add(COW_PAGE_BYTES as u64) > slot_end {
                return Err(WinSnapshotError::Codec("CoW page extends past slot"));
            }
            dev.read_at(cursor, &mut page)
                .map_err(WinSnapshotError::BlockIo)?;
            if sha256_reset(&mut hasher, &page) != desc.sha256 {
                return Err(WinSnapshotError::ChecksumMismatch("frozen CoW page"));
            }
            cursor += COW_PAGE_BYTES as u64;
            let overlay = match by_nsid.iter().position(|(n, _)| *n == desc.nsid) {
                Some(idx) => &mut by_nsid[idx].1,
                None => {
                    by_nsid.push((desc.nsid, CowOverlay::new(usize::MAX)));
                    &mut by_nsid.last_mut().expect("just pushed").1
                }
            };
            if !overlay.push_page(desc.page_idx, &page) {
                return Err(WinSnapshotError::BlockIo(
                    "failed to allocate frozen CoW slab",
                ));
            }
        }
        if cursor != slot_end {
            return Err(WinSnapshotError::Codec(
                "trailing unverified bytes in snapshot slot",
            ));
        }
        let mut base_cow_layers = BTreeMap::new();
        for (nsid, overlay) in by_nsid {
            base_cow_layers.insert(nsid, Arc::new(overlay.into_frozen()));
        }

        let Some(identity) = clone_alloc.try_allocate() else {
            return Err(WinSnapshotError::Codec(
                "Windows clone identity allocator exhausted",
            ));
        };
        Ok(RestoredWinBase {
            manifest,
            ram_chunks,
            fb_chunks,
            base_cow_layers,
            identity,
            key_header: slot.key_header,
        })
    }
}
